//! NemoChonk M3-Core test suite:
//! - Structural `params.json` detection (zero name matching, zero variant allowlists)
//! - Exact Nano & Flash config parsing and consolidated sublayer-to-block key coverage
//! - Ask #301 Core View (`original` BF16 ignoring `qscale_weight` vs opt-in `fp8-compact` on Nano, fail-closed on Flash)
//! - Exact RFC §4.2B DSA KV/indexer and Rank-3 GDP state/replay arithmetic
//! - Full-scale `BudgetedPlanInput` (<30s CPU) solver tests across Nano (`1xRTX`, `2xRTX`, BF16 & `fp8-compact`)
//!   and Flash (`1xRTX+2Sparks`, `1xRTX+3Sparks`, `2xRTX+4Sparks`) at `CONCURRENCY=16 & 64` and `DECODE_ROWS=64 & 128`
//! - Real-snapshot header binding audits on `Nano@734979ee` (`60,861` keys, `58.938 GiB`)
//!   and `Flash@418b84aa` (`77,432` keys, `240.521 GiB`).
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;
#[cfg(test)]
use std::time::Duration;

#[cfg(test)]
use cuteafd_core::memory_layout::Category;
#[cfg(test)]
use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout};
#[cfg(test)]
use cuteafd_loader_placement::family_options::NemoChonkKvFormats;
use cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES;
#[cfg(test)]
use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
use cuteafd_loader_plan::plan::layout::LayoutOptions;
#[cfg(test)]
use cuteafd_loader_plan::plan::testing::BudgetedPlanInput;
use cuteafd_loader_plan::plan::testing::{mxfp4, t, write_safetensors, SimulatedHost, Tensor};
#[cfg(test)]
use cuteafd_loader_plan::plan::{Family, PlanReport};
use cuteafd_loader_plan::plan::{ExpertPlacement, MediaMode, PlanOptions};
use serde_json::{json, Value};

#[cfg(test)]
use super::NEMOCHONK;
#[cfg(test)]
use crate::families::nemochonk::{
    cache::{self, DsaPages, GdpLayout, MtpPages, PAGE_ROWS},
    config::{is_nemochonk_config, is_nemochonk_mxfp8_core_config, CoreNumericsMode, RouterBiasSpace},
    weights,
};
use crate::families::nemochonk::config::{BlockFfn, BlockMixer, NemoChonkConfig};

#[cfg(test)]
const CPU_30S: Duration = Duration::from_secs(30);
const TARGET_2M: u64 = 2 << 20;
#[cfg(test)]
const GIB: f64 = (1u64 << 30) as f64;

#[cfg(test)]
const REAL_NANO_SNAPSHOT: &str =
    "/mnt/sparknest/hf-home/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2";
#[cfg(test)]
const REAL_FLASH_SNAPSHOT: &str =
    "/mnt/sparknest/hf-home/hub/models--mistralai--NemoChonk-Flash-422B-A24B-Preview/snapshots/418b84aa0a1f4c912fe220f544f515a44b259389";

/// Exact `params.json` of `mistralai/NemoChonk-Nano-95B-A7B-Preview @ 734979ee`.
pub fn nano_params_json() -> Value {
    json!({
        "dim": 3072,
        "n_layers": 72,
        "head_dim": 256,
        "hidden_dim": 12288,
        "n_heads": 16,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": false,
        "max_position_embeddings": 1048576,
        "ragged_attention": null,
        "nope": "nope",
        "dsa": {
            "topk": 2048,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": true,
            "ssmax_scaling": false,
            "norm_eps": 1e-6,
            "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off",
            "fp8_indexer": true,
            "fp8_kv_cache": true
        },
        "moe": {
            "expert_parallel": 1,
            "expert_model_parallel": 1,
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 4096,
            "num_shared_experts": 1,
            "expert_latent_dim": 768,
            "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true,
            "router_bias_space": "score"
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 6144,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "hidden_size": 2048,
            "num_channels": 3,
            "image_size": 1540,
            "max_image_size": 1540,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": true,
            "adapter_bias": false,
            "projector_gelu_tanh_approximate": true
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "ragged_attention": null,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "dspark": null,
            "is_moe": true,
            "nope": "nope",
            "shortcut_moe": true,
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": true,
                "ssmax_scaling": false,
                "norm_eps": 1e-6,
                "sharing": null,
                "fp8_indexer": true,
                "fp8_kv_cache": false
            }
        },
        "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": true,
        "gdp": {
            "n_qk_heads": 24,
            "n_v_heads": 24,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": { "activation": "softplus", "lower_bound": null },
            "num_householder": 3
        },
        "residual": {
            "residual_discount": null,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": false,
                "write_init_scale": 0.01,
                "retention": { "init": 0.999, "max_forget": 0.1 }
            }
        },
        "quantization": {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": true,
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": true,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": false,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": true,
            "quantize_indexer_q_projection": true
        },
        "converted": { "PackMxfp4RoutedExperts": true }
    })
}

/// Exact `params.json` of `mistralai/NemoChonk-Flash-422B-A24B-Preview @ 418b84aa`.
pub fn flash_params_json() -> Value {
    json!({
        "dim": 5632,
        "n_layers": 92,
        "head_dim": 256,
        "hidden_dim": 22528,
        "n_heads": 32,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": false,
        "max_position_embeddings": 1048576,
        "ragged_attention": null,
        "nope": "nope",
        "dsa": {
            "topk": 2048,
            "n_heads": 8,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": true,
            "ssmax_scaling": false,
            "norm_eps": 1e-6,
            "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off",
            "fp8_indexer": true,
            "fp8_kv_cache": true
        },
        "moe": {
            "expert_parallel": 1,
            "expert_model_parallel": 1,
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 7168,
            "num_shared_experts": 1,
            "expert_latent_dim": 1536,
            "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true,
            "router_bias_space": "logit"
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 6144,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "hidden_size": 2048,
            "num_channels": 3,
            "image_size": 1540,
            "max_image_size": 1540,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": true,
            "adapter_bias": false,
            "projector_gelu_tanh_approximate": true
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "ragged_attention": null,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "dspark": null,
            "is_moe": true,
            "nope": "nope",
            "dsa": {
                "topk": 2048,
                "n_heads": 8,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": true,
                "ssmax_scaling": false,
                "norm_eps": 1e-6,
                "sharing": null,
                "fp8_indexer": true,
                "fp8_kv_cache": false
            }
        },
        "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": true,
        "gdp": {
            "n_qk_heads": 40,
            "n_v_heads": 40,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": { "activation": "softplus", "lower_bound": -20.0 },
            "num_householder": 3
        },
        "residual": {
            "residual_discount": null,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": false,
                "write_init_scale": 0.01,
                "retention": { "init": 0.999, "max_forget": 0.1 }
            }
        },
        "converted": { "PackMxfp4RoutedExperts": true }
    })
}

/// Compact 6-sublayer / 4-block NemoChonk fixture (`M-M*EM`) for fast concurrency matrix tests.
pub fn tiny_params_json() -> Value {
    json!({
        "dim": 512,
        "n_layers": 6,
        "head_dim": 256,
        "hidden_dim": 1024,
        "n_heads": 4,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 4096,
        "tied_embeddings": false,
        "max_position_embeddings": 65536,
        "nope": "nope",
        "dsa": {
            "topk": 512,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": true,
            "ssmax_scaling": false,
            "norm_eps": 1e-6,
            "sharing": "off,off,off,full,off,off",
            "fp8_indexer": true,
            "fp8_kv_cache": true
        },
        "moe": {
            "expert_parallel": 1,
            "expert_model_parallel": 1,
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 512,
            "num_shared_experts": 1,
            "expert_latent_dim": 256,
            "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true,
            "router_bias_space": "score"
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "is_moe": true,
            "nope": "nope",
            "shortcut_moe": true,
            "dsa": {
                "topk": 512,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": true,
                "ssmax_scaling": false,
                "norm_eps": 1e-6,
                "sharing": null,
                "fp8_indexer": true,
                "fp8_kv_cache": false
            }
        },
        "hybrid_layer_pattern": "M-M*EM",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": true,
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": { "activation": "softplus", "lower_bound": null },
            "num_householder": 3
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": false,
                "write_init_scale": 0.01,
                "retention": { "init": 0.999, "max_forget": 0.1 }
            }
        },
        "converted": { "PackMxfp4RoutedExperts": true }
    })
}

/// Build the complete header tensor list for any parsed `NemoChonkConfig` (exact shapes & dtypes).
pub fn tensors_for_config(cfg: &NemoChonkConfig) -> Vec<Tensor> {
    let mut out = Vec::new();
    let d = cfg.dim;
    let v = cfg.vocab_size;
    let wr = cfg.wide_residual.num_residuals;
    let q_dim = cfg.n_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let has_qscale = cfg.supports_mxfp8_core();
    let quant_attn = cfg
        .quantization
        .as_ref()
        .is_some_and(|q| q.supports_mxfp8_core() && q.quantize_attn_projections);
    let quant_idx_q = cfg
        .quantization
        .as_ref()
        .is_some_and(|q| q.supports_mxfp8_core() && q.quantize_indexer_q_projection);

    let push_lin = |out: &mut Vec<Tensor>, stem: String, n: usize, k: usize, qscale: bool| {
        out.push(t(format!("{stem}.weight"), "BF16", &[n, k]));
        if qscale {
            out.push(t(format!("{stem}.qscale_weight"), "F32", &[n, k / 32]));
        }
    };
    let push_conn = |out: &mut Vec<Tensor>, prefix: &str| {
        out.push(t(format!("{prefix}.reader.read_logit"), "BF16", &[wr]));
        out.push(t(format!("{prefix}.writer.write_logit"), "BF16", &[wr]));
        out.push(t(format!("{prefix}.writer.discount.retention_logit"), "BF16", &[wr]));
    };

    out.push(t("tok_embeddings.weight", "BF16", &[v, d]));
    out.push(t("output.weight", "BF16", &[v, d]));
    out.push(t("norm.weight", "BF16", &[d]));
    out.push(t("wide_residual_readout.read_logit", "BF16", &[wr]));

    for block in &cfg.blocks {
        let m = block.mixer_sublayer;
        out.push(t(format!("layers.{m}.attention_norm.weight"), "BF16", &[d]));
        push_conn(&mut out, &format!("layers.{m}.attention_connection"));
        match block.mixer {
            BlockMixer::Gdp => {
                let g = &cfg.gdp;
                out.push(t(format!("layers.{m}.attention.decay.A_log"), "BF16", &[g.n_qk_heads]));
                out.push(t(format!("layers.{m}.attention.decay.dt_bias"), "BF16", &[g.n_qk_heads]));
                out.push(t(format!("layers.{m}.attention.q_conv1d.weight"), "BF16", &[g.q_dim(), g.conv_kernel_size]));
                out.push(t(format!("layers.{m}.attention.k_conv1d.weight"), "BF16", &[g.k_dim(), g.conv_kernel_size]));
                out.push(t(format!("layers.{m}.attention.v_conv1d.weight"), "BF16", &[g.v_dim(), g.conv_kernel_size]));
                out.push(t(format!("layers.{m}.attention.o_norm.weight"), "BF16", &[g.out_dim()]));
                out.push(t(format!("layers.{m}.attention.w_beta.weight"), "BF16", &[g.num_householder * g.n_qk_heads, d]));
                out.push(t(format!("layers.{m}.attention.w_decay.weight"), "BF16", &[g.n_qk_heads, d]));
                out.push(t(format!("layers.{m}.attention.wq.weight"), "BF16", &[g.q_dim(), d]));
                out.push(t(format!("layers.{m}.attention.wk.weight"), "BF16", &[g.k_dim(), d]));
                out.push(t(format!("layers.{m}.attention.wv.weight"), "BF16", &[g.v_dim(), d]));
                out.push(t(format!("layers.{m}.attention.wo.weight"), "BF16", &[d, g.out_dim()]));
                out.push(t(format!("layers.{m}.attention.wo_gate.weight"), "BF16", &[g.out_dim(), d]));
            }
            BlockMixer::Dsa { has_indexer, .. } => {
                push_lin(&mut out, format!("layers.{m}.attention.wq"), q_dim, d, quant_attn);
                push_lin(&mut out, format!("layers.{m}.attention.wk"), kv_dim, d, quant_attn);
                push_lin(&mut out, format!("layers.{m}.attention.wv"), kv_dim, d, quant_attn);
                push_lin(&mut out, format!("layers.{m}.attention.wo"), d, q_dim, quant_attn);
                if has_indexer {
                    let idx = &cfg.dsa;
                    out.push(t(format!("layers.{m}.attention.indexer.k_norm.weight"), "BF16", &[idx.head_dim]));
                    out.push(t(format!("layers.{m}.attention.indexer.k_norm.bias"), "BF16", &[idx.head_dim]));
                    out.push(t(format!("layers.{m}.attention.indexer.q_input_norm.weight"), "BF16", &[d]));
                    out.push(t(format!("layers.{m}.attention.indexer.q_input_norm.bias"), "BF16", &[d]));
                    out.push(t(format!("layers.{m}.attention.indexer.weights_proj.weight"), "BF16", &[idx.n_heads, d]));
                    out.push(t(format!("layers.{m}.attention.indexer.wk.weight"), "BF16", &[idx.head_dim, d]));
                    push_lin(
                        &mut out,
                        format!("layers.{m}.attention.indexer.wq_b"),
                        idx.n_heads * idx.head_dim,
                        d,
                        quant_idx_q,
                    );
                }
            }
        }
        match block.ffn {
            BlockFfn::None => {}
            BlockFfn::Dense { sublayer } => {
                out.push(t(format!("layers.{sublayer}.ffn_norm.weight"), "BF16", &[d]));
                push_conn(&mut out, &format!("layers.{sublayer}.ffn_connection"));
                push_lin(&mut out, format!("layers.{sublayer}.ffn.ffn.w1"), cfg.hidden_dim, d, has_qscale);
                push_lin(&mut out, format!("layers.{sublayer}.ffn.ffn.w2"), d, cfg.hidden_dim, has_qscale);
            }
            BlockFfn::Moe { sublayer } => {
                let moe = &cfg.moe;
                out.push(t(format!("layers.{sublayer}.ffn_norm.weight"), "BF16", &[d]));
                push_conn(&mut out, &format!("layers.{sublayer}.ffn_connection"));
                out.push(t(format!("layers.{sublayer}.gate.weight"), "BF16", &[moe.num_experts, d]));
                if moe.use_load_balancing_bias {
                    out.push(t(format!("layers.{sublayer}.router_biases"), "F32", &[moe.num_experts]));
                }
                out.push(t(format!("layers.{sublayer}.routed_expert_down_proj.weight"), "BF16", &[moe.expert_latent_dim, d]));
                if moe.expert_latent_rms_norm {
                    out.push(t(format!("layers.{sublayer}.routed_expert_norm.weight"), "BF16", &[moe.expert_latent_dim]));
                }
                out.push(t(format!("layers.{sublayer}.routed_expert_up_proj.weight"), "BF16", &[d, moe.expert_latent_dim]));
                if moe.shortcut_moe_pos1 {
                    out.push(t(format!("layers.{sublayer}.shortcut_moe_pre_norm.weight"), "BF16", &[d]));
                    out.push(t(format!("layers.{sublayer}.shortcut_moe_reader.read_logit"), "BF16", &[wr]));
                }
                let shared_w = moe.expert_hidden_dim * moe.num_shared_experts;
                push_lin(&mut out, format!("layers.{sublayer}.shared_experts.w1"), shared_w, d, has_qscale);
                push_lin(&mut out, format!("layers.{sublayer}.shared_experts.w2"), d, shared_w, has_qscale);
                for e in 0..moe.num_experts {
                    out.extend(mxfp4(
                        &format!("layers.{sublayer}.experts.{e}.w1"),
                        moe.expert_hidden_dim,
                        moe.expert_latent_dim,
                    ));
                    out.extend(mxfp4(
                        &format!("layers.{sublayer}.experts.{e}.w2"),
                        moe.expert_latent_dim,
                        moe.expert_hidden_dim,
                    ));
                }
            }
        }
    }

    if let Some(mtp) = &cfg.mtp {
        let idx = &mtp.dsa;
        push_lin(&mut out, "mtp_linear".into(), d, 2 * d, has_qscale);
        out.push(t("mtp_norm.weight", "BF16", &[d]));
        out.push(t("mtp_norm_e.weight", "BF16", &[d]));
        out.push(t("mtp_norm_h.weight", "BF16", &[d]));
        out.push(t("mtp_layers.0.attention_norm.weight", "BF16", &[d]));
        push_lin(&mut out, "mtp_layers.0.attention.wq".into(), q_dim, d, quant_attn);
        push_lin(&mut out, "mtp_layers.0.attention.wk".into(), kv_dim, d, quant_attn);
        push_lin(&mut out, "mtp_layers.0.attention.wv".into(), kv_dim, d, quant_attn);
        push_lin(&mut out, "mtp_layers.0.attention.wo".into(), d, q_dim, quant_attn);
        out.push(t("mtp_layers.0.attention.indexer.k_norm.weight", "BF16", &[idx.head_dim]));
        out.push(t("mtp_layers.0.attention.indexer.k_norm.bias", "BF16", &[idx.head_dim]));
        out.push(t("mtp_layers.0.attention.indexer.q_input_norm.weight", "BF16", &[d]));
        out.push(t("mtp_layers.0.attention.indexer.q_input_norm.bias", "BF16", &[d]));
        out.push(t("mtp_layers.0.attention.indexer.weights_proj.weight", "BF16", &[idx.n_heads, d]));
        out.push(t("mtp_layers.0.attention.indexer.wk.weight", "BF16", &[idx.head_dim, d]));
        push_lin(
            &mut out,
            "mtp_layers.0.attention.indexer.wq_b".into(),
            idx.n_heads * idx.head_dim,
            d,
            quant_idx_q,
        );
        out.push(t("mtp_layers.0.ffn_norm.weight", "BF16", &[d]));
        if mtp.is_moe {
            let moe = &cfg.moe;
            out.push(t("mtp_layers.0.gate.weight", "BF16", &[moe.num_experts, d]));
            if moe.use_load_balancing_bias {
                out.push(t("mtp_layers.0.router_biases", "F32", &[moe.num_experts]));
            }
            out.push(t("mtp_layers.0.routed_expert_down_proj.weight", "BF16", &[moe.expert_latent_dim, d]));
            if moe.expert_latent_rms_norm {
                out.push(t("mtp_layers.0.routed_expert_norm.weight", "BF16", &[moe.expert_latent_dim]));
            }
            out.push(t("mtp_layers.0.routed_expert_up_proj.weight", "BF16", &[d, moe.expert_latent_dim]));
            if mtp.shortcut_moe {
                out.push(t("mtp_layers.0.shortcut_moe_pre_norm.weight", "BF16", &[d]));
            }
            let shared_w = moe.expert_hidden_dim * moe.num_shared_experts;
            push_lin(&mut out, "mtp_layers.0.shared_experts.w1".into(), shared_w, d, has_qscale);
            push_lin(&mut out, "mtp_layers.0.shared_experts.w2".into(), d, shared_w, has_qscale);
            for e in 0..moe.num_experts {
                out.extend(mxfp4(
                    &format!("mtp_layers.0.experts.{e}.w1"),
                    moe.expert_hidden_dim,
                    moe.expert_latent_dim,
                ));
                out.extend(mxfp4(
                    &format!("mtp_layers.0.experts.{e}.w2"),
                    moe.expert_latent_dim,
                    moe.expert_hidden_dim,
                ));
            }
        }
    }

    if let Some(vis) = &cfg.vision {
        let vh = vis.hidden_size;
        let vi = vis.intermediate_size;
        let merged = vh * vis.spatial_merge_size * vis.spatial_merge_size;
        out.push(t("vision_encoder.patch_conv.weight", "BF16", &[vh, vis.num_channels, vis.patch_size, vis.patch_size]));
        out.push(t("vision_encoder.ln_pre.weight", "BF16", &[vh]));
        for i in 0..vis.num_hidden_layers {
            let p = format!("vision_encoder.transformer.layers.{i}");
            for proj in ["wq", "wk", "wv", "wo"] {
                out.push(t(format!("{p}.attention.{proj}.weight"), "BF16", &[vh, vh]));
            }
            out.push(t(format!("{p}.attention_norm.weight"), "BF16", &[vh]));
            out.push(t(format!("{p}.ffn_norm.weight"), "BF16", &[vh]));
            out.push(t(format!("{p}.feed_forward.w1.weight"), "BF16", &[vi, vh]));
            out.push(t(format!("{p}.feed_forward.w2.weight"), "BF16", &[vh, vi]));
            out.push(t(format!("{p}.feed_forward.w3.weight"), "BF16", &[vi, vh]));
        }
        if vis.add_pre_mm_projector_layer_norm {
            out.push(t("pre_mm_projector_norm.weight", "BF16", &[vh]));
        }
        out.push(t("patch_merger.merging_layer.weight", "BF16", &[vh, merged]));
        out.push(t("vision_language_adapter.w_in.weight", "BF16", &[d, vh]));
        out.push(t("vision_language_adapter.w_out.weight", "BF16", &[d, d]));
    }
    out
}

/// Write a consolidated NemoChonk snapshot (`params.json` + `consolidated.safetensors.index.json` + sparse shards).
pub fn write_consolidated_snapshot(dir: &Path, params: &Value) {
    let cfg = NemoChonkConfig::from_params(params).expect("valid NemoChonk params.json");
    let tensors = tensors_for_config(&cfg);
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("params.json"), serde_json::to_vec(params).unwrap()).unwrap();
    let shard_count = if tensors.len() > 20_000 { 4 } else { 1 };
    let chunk_len = tensors.len().div_ceil(shard_count);
    let mut weight_map = serde_json::Map::new();
    for (idx, chunk) in tensors.chunks(chunk_len).enumerate() {
        let shard = format!("consolidated-{:05}-of-{:05}.safetensors", idx + 1, shard_count);
        write_safetensors(&dir.join(&shard), chunk);
        for (name, ..) in chunk {
            weight_map.insert(name.clone(), json!(shard));
        }
    }
    let index = json!({ "weight_map": weight_map });
    std::fs::write(
        dir.join("consolidated.safetensors.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();
}

/// Write a tiny consolidated NemoChonk snapshot for inventory and geometry tests.
pub fn write_tiny_nemochonk_snapshot(dir: &Path) {
    write_consolidated_snapshot(dir, &tiny_params_json());
}

/// Fixture and base options for `cuteafd-loader`'s `boot_concurrency_full_plan_matrix`.
pub fn concurrency_matrix_case() -> (tempfile::TempDir, PlanOptions) {
    let dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir.path(), &nano_params_json());
    let mut opts = plan_options(1, 0, 16, 64);
    opts.attention_placement = None;
    opts.vision = MediaMode::Off;
    if let Some(layout) = &mut opts.layout {
        layout.context_tokens = 65_536;
        layout.target_pool_tokens = Some(65_536);
        layout.prefix_slots = Some(0);
        layout.host_cache_bytes = Some(0);
    }
    (dir, opts)
}

fn plan_options(gpus: usize, sparks: usize, concurrency: u64, decode_rows: u32) -> PlanOptions {
    let host = SimulatedHost::raptor();
    let mut layout = LayoutOptions {
        rtx_bytes: vec![PRO_TOTAL_BYTES; gpus],
        spark_rank_bytes: cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes()
            .into_iter()
            .take(sparks.max(1))
            .collect(),
        host_memory: Some(host.host_ram),
        concurrency,
        decode_rows,
        target_pool_tokens: Some(TARGET_2M),
        ..Default::default()
    };
    if sparks == 0 {
        layout.spark_rank_bytes.clear();
    }
    PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(sparks),
        vision: MediaMode::Auto,
        audio: MediaMode::Off,
        decode_rows: Some(decode_rows),
        layout: Some(layout),
        ..Default::default()
    }
}

#[cfg(test)]
fn assert_device_owners_zero_other(report: &PlanReport, label: &str) {
    let mem = report
        .memory_layout
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: missing memory_layout"));
    for device in &mem.devices {
        let other: u64 = device
            .items
            .iter()
            .filter(|i| i.group.trim().is_empty() || i.group.eq_ignore_ascii_case("other"))
            .map(|i| i.bytes)
            .sum();
        assert_eq!(
            other, 0,
            "{label} {}: non-zero unnamed/'other' bytes ({other})",
            device.name()
        );
        let weights: u64 = device
            .items
            .iter()
            .filter(|i| matches!(i.category, Category::Weights | Category::Experts | Category::Drafter))
            .map(|i| i.bytes)
            .sum();
        assert!(
            weights > 0,
            "{label} {}: device has zero charged weight/expert/drafter bytes",
            device.name()
        );
        assert!(
            device.used_bytes() <= device.capacity_bytes,
            "{label} {}: used {} > cap {}",
            device.name(),
            device.used_bytes(),
            device.capacity_bytes
        );
    }
}

#[cfg(test)]
fn assert_named_owners_zero_other(report: &PlanReport, label: &str) {
    assert_device_owners_zero_other(report, label);
    let ledger = report
        .phase_ledger
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: missing SolvedPhaseLedger"));
    assert!(
        !ledger.budgets.is_empty(),
        "{label}: phase ledger has no budgets"
    );
}

#[test]
fn structural_detection_rejects_name_matching_and_incomplete_configs() {
    let nano = nano_params_json();
    let flash = flash_params_json();
    assert!(is_nemochonk_config(&nano));
    assert!(is_nemochonk_config(&flash));
    assert!(is_nemochonk_mxfp8_core_config(&nano));
    assert!(!is_nemochonk_mxfp8_core_config(&flash));
    assert!(nano.get("model_type").is_none());
    assert!(flash.get("architectures").is_none());

    // Name-only configs without structural fields MUST NOT match.
    let spoof = json!({
        "model_type": "nemochonk",
        "architectures": ["NemoChonkForCausalLM"]
    });
    assert!(!is_nemochonk_config(&spoof));

    // Removing any single structural field breaks detection cleanly.
    for key in ["hybrid_layer_pattern", "gdp", "residual", "moe"] {
        let mut broken = nano.clone();
        broken.as_object_mut().unwrap().remove(key);
        assert!(!is_nemochonk_config(&broken), "removing {key} must fail detection");
    }
    let mut no_latent = nano.clone();
    no_latent["moe"].as_object_mut().unwrap().remove("expert_latent_dim");
    assert!(!is_nemochonk_config(&no_latent));
}

#[test]
fn params_parser_captures_all_nano_and_flash_deltas() {
    let nano = NemoChonkConfig::from_params(&nano_params_json()).unwrap();
    assert_eq!(nano.dim, 3072);
    assert_eq!(nano.n_layers, 72);
    assert_eq!(nano.blocks.len(), 40);
    assert_eq!(nano.gdp_blocks().len(), 32);
    assert_eq!(nano.dsa_blocks().len(), 8);
    assert_eq!(nano.moe_blocks().len(), 28);
    assert_eq!(nano.dense_ffn_blocks().len(), 4);
    assert_eq!(nano.bare_blocks().len(), 8);
    assert_eq!(nano.gdp.n_qk_heads, 24);
    assert_eq!(nano.gdp.decay_lower_bound, None);
    assert_eq!(nano.moe.router_bias_space, RouterBiasSpace::Score);
    assert_eq!(nano.moe.expert_latent_dim, 768);
    assert_eq!(nano.moe.expert_hidden_dim, 4096);
    assert_eq!(nano.mtp.as_ref().unwrap().shortcut_moe, true);
    assert!(nano.supports_mxfp8_core());
    assert_eq!(nano.vision.as_ref().unwrap().num_hidden_layers, 30);
    assert_eq!(nano.expected_tensor_contract().len(), 60_861);

    let flash = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
    assert_eq!(flash.dim, 5632);
    assert_eq!(flash.n_layers, 92);
    assert_eq!(flash.blocks.len(), 52);
    assert_eq!(flash.gdp_blocks().len(), 40);
    assert_eq!(flash.dsa_blocks().len(), 12);
    assert_eq!(flash.moe_blocks().len(), 36);
    assert_eq!(flash.dense_ffn_blocks().len(), 4);
    assert_eq!(flash.bare_blocks().len(), 12);
    assert_eq!(flash.gdp.n_qk_heads, 40);
    assert_eq!(flash.gdp.decay_lower_bound, Some(-20.0));
    assert_eq!(flash.moe.router_bias_space, RouterBiasSpace::Logit);
    assert_eq!(flash.moe.expert_latent_dim, 1536);
    assert_eq!(flash.moe.expert_hidden_dim, 7168);
    assert_eq!(flash.mtp.as_ref().unwrap().shortcut_moe, false);
    assert!(!flash.supports_mxfp8_core());
    assert_eq!(flash.vision.as_ref().unwrap().num_hidden_layers, 30);
    assert_eq!(flash.expected_tensor_contract().len(), 77_432);

    // Invalid leading `shared` DSA must fail closed.
    let mut bad = tiny_params_json();
    bad["dsa"]["sharing"] = json!("off,off,off,shared,off,off");
    assert!(NemoChonkConfig::from_params(&bad).is_err());
}

#[test]
fn bms_target_charges_only_owned_layers_and_keeps_native_mtp_separate() {
    let cfg = NemoChonkConfig::from_params(&nano_params_json()).unwrap();
    for (dsa, channels) in [(GqaRowServingLayout::I4m, 512), (GqaRowServingLayout::I8I4m, 256)] {
        let kv = NemoChonkKvFormats { dsa, ..NemoChonkKvFormats::DEFAULT };
        let page = cuteafd_core::BmsPageLayout::gqa_rows(dsa.bms_layout().unwrap(), 1, 256, 256, 64);
        let mut total = 0;
        for rank in 0..2 {
            let pages = DsaPages::new(&cfg, rank, 2, dsa).unwrap();
            assert_eq!(pages.page_bytes(), 4 * (page.stride() as u64 + 132 * PAGE_ROWS));
            let staging = pages.staging(3, 64).unwrap().unwrap();
            assert_eq!(staging.bytes().unwrap(), 3 * 4 * PAGE_ROWS * channels * 2);
            assert!(pages.staging(u64::MAX, 64).is_err());
            let geom = cache::rank_geometry(&cfg, rank, 2, kv, true, 64).unwrap();
            let slot = GdpLayout::new(&cfg, 2).unwrap().slot_bytes().unwrap() + 4 * PAGE_ROWS * channels * 2;
            assert_eq!(geom.active_state_per_sequence_bytes, slot);
            assert_eq!(geom.retained_mark_bytes, slot);
            total += geom.persistent_unit_bytes;
        }
        let draft = MtpPages::new(&cfg, kv.draft).unwrap().unwrap();
        assert_eq!(total, 8 * (page.stride() as u64 + 132 * PAGE_ROWS) + draft.page_bytes());
    }
}

#[test]
fn dsa_layers_move_from_card_1_to_card_0_only_where_asked() {
    for (params, blocks) in [(nano_params_json(), 8usize), (flash_params_json(), 12)] {
        let cfg = NemoChonkConfig::from_params(&params).unwrap();
        let owners = |cfg: &NemoChonkConfig, ranks| -> Vec<usize> {
            (0..cfg.blocks.len()).filter_map(|b| cache::dsa_owner(cfg, b, ranks)).collect()
        };
        assert_eq!(cache::dsa_splits(&cfg, false), [cfg.clone()], "nothing moves unless it may");
        let balanced: Vec<usize> = (0..blocks).map(|i| i % 2).collect();
        assert_eq!(owners(&cfg, 2), balanced);
        let splits = cache::dsa_splits(&cfg, true);
        assert_eq!(splits.len(), blocks / 2, "card 1 keeps one layer");
        let total = |cfg: &NemoChonkConfig| (0..2).map(|rank| DsaPages::new(cfg, rank, 2, GqaRowServingLayout::Fp8).unwrap().page_bytes()).sum::<u64>();
        for (moved, split) in splits.iter().enumerate() {
            assert_eq!(split.dsa_moved, moved);
            assert_eq!(cache::dsa_layers_per_card(split), [blocks / 2 + moved, blocks / 2 - moved]);
            let expected: Vec<usize> = (0..blocks).map(|i| usize::from(i % 2 == 1 && i / 2 >= moved)).collect();
            assert_eq!(owners(split, 2), expected);
            assert_eq!(owners(split, 1), vec![0; blocks]);
            assert_eq!(total(split), total(&cfg));
        }
    }
}

#[test]
fn placement_picks_the_dsa_split_with_the_largest_pool() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_real_package_ragged_nemochonk_snapshot(
        dir.path(), &nano_params_json(), &|_, e, full| if e % 2 == 0 { full - 1 } else { full }, true, true, false, &|_| {},
    );
    let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let core = crate::families::nemochonk::fitq2::Fitq2Catalog::open(&cfg, &view, 2).unwrap().core_mode;
    let inventory = |mtp, gpus| super::placement::header_inventory_for(&cfg, &input, core, mtp, gpus, 0).unwrap();
    assert!(inventory(false, 2).moved_targets.is_empty(), "no drafter, no move");
    assert!(inventory(true, 1).moved_targets.is_empty(), "one card, no move");
    let inv = inventory(true, 2);
    assert_eq!(inv.moved_targets.len(), 3);
    let bytes = |targets: &[cuteafd_loader_placement::serving_capacity::WeightArenaLayout]| [targets[0].bytes(), targets[1].bytes()];
    let mut before = bytes(&inv.targets);
    for targets in &inv.moved_targets {
        let now = bytes(targets);
        assert!(now[0] > before[0] && now[1] < before[1], "a moved layer takes its weights along: {before:?} -> {now:?}");
        before = now;
    }
    let choose = |results: [Result<(bool, u64), &'static str>; 4]| {
        crate::placement::families::nemochonk::place_dsa(&cfg, &inv, |cfg, seen| {
            let expected = if cfg.dsa_moved == 0 { &inv.targets } else { &inv.moved_targets[cfg.dsa_moved - 1] };
            assert_eq!(&seen.targets, expected);
            results[cfg.dsa_moved]
        }, |&key| key).map(|(cfg, _, key)| (cfg.dsa_moved, key))
    };
    let at = |pool| Ok((false, pool));
    assert_eq!(choose([at(5), at(7), at(9), at(8)]), Ok((2, (false, 9))));
    assert_eq!(choose([at(7), at(7), at(7), at(7)]), Ok((0, (false, 7))), "a tie moves nothing");
    assert_eq!(choose([Err("full"), Err("full"), at(7), at(7)]), Ok((2, (false, 7))), "only as many as fit needs");
    assert_eq!(choose([Err("balanced"), Err("1"), Err("2"), Err("3")]), Err("balanced"));
    assert_eq!(choose([Ok((true, 5)), Ok((true, 6)), at(9), at(9)]), Ok((1, (true, 6))), "images before pool");
}

#[test]
fn exact_rfc_42b_kv_indexer_and_gdp_state_math() {
    let nano = NemoChonkConfig::from_params(&nano_params_json()).unwrap();
    let flash = NemoChonkConfig::from_params(&flash_params_json()).unwrap();

    // Per-token DSA KV records across all supported modes.
    assert_eq!(cache::dsa_kv_record_bytes(GqaRowServingLayout::Fp8, 1, 256).unwrap(), 528);
    assert_eq!(cache::dsa_kv_record_bytes(GqaRowServingLayout::Bf16, 1, 256).unwrap(), 1024);
    assert_eq!(cache::dsa_kv_record_bytes(GqaRowServingLayout::I8, 1, 256).unwrap(), 544);
    assert_eq!(cache::dsa_kv_record_bytes(GqaRowServingLayout::I8I4, 1, 256).unwrap(), 416);
    assert_eq!(cache::dsa_kv_record_bytes(GqaRowServingLayout::I4, 1, 256).unwrap(), 288);
    assert_eq!(cache::mtp_kv_record_bytes(GqaPlaneKvLayout::Bf16, 1, 256).unwrap(), 1024);
    assert_eq!(cache::mtp_kv_record_bytes(GqaPlaneKvLayout::Fp8, 1, 256).unwrap(), 528);
    assert_eq!(cache::mtp_kv_record_bytes(GqaPlaneKvLayout::I8, 1, 256).unwrap(), 544);
    assert_eq!(cache::indexer_record_bytes(&nano.dsa).unwrap(), 132);

    // Default FP8 trunk + BF16 MTP total bytes/tok and 2M pool totals (RFC §4.2B).
    let default_kv = NemoChonkKvFormats::DEFAULT;
    assert_eq!(cache::total_kv_bytes_per_token(&nano, default_kv, true).unwrap(), 6_436);
    assert_eq!(cache::total_kv_bytes_per_token(&flash, default_kv, true).unwrap(), 9_076);
    assert_eq!(6_436u64 * TARGET_2M, 13_497_270_272);
    assert_eq!(9_076u64 * TARGET_2M, 19_033_751_552);

    // TP2 layer-owned MQA KV: 4/4 Nano, 6/6 Flash (zero replicated KV!).
    for (cfg, expected_per_gpu) in [(&nano, 4u64), (&flash, 6u64)] {
        let g0 = DsaPages::new(cfg, 0, 2, GqaRowServingLayout::Fp8).unwrap();
        let g1 = DsaPages::new(cfg, 1, 2, GqaRowServingLayout::Fp8).unwrap();
        assert_eq!((g0.layers, g1.layers), (expected_per_gpu, expected_per_gpu));
        assert_eq!((g0.indexer_layers, g1.indexer_layers), (expected_per_gpu, expected_per_gpu));
        let whole = DsaPages::new(cfg, 0, 1, GqaRowServingLayout::Fp8).unwrap();
        assert_eq!(g0.page_bytes() + g1.page_bytes(), whole.page_bytes());
    }
    let mtp_nano = MtpPages::new(&nano, GqaPlaneKvLayout::Bf16).unwrap().unwrap();
    assert_eq!(mtp_nano.bytes_per_token(), 1_156);
    assert_eq!(mtp_nano.sidecar_bytes, 6_144);
    assert_eq!(mtp_nano.page_bytes(), 1_156 * PAGE_ROWS + 6_144);

    // Rank-3 GDP recurrent + conv + verify replay scratch (RFC §4.2B).
    let gdp_nano_1 = GdpLayout::new(&nano, 1).unwrap();
    assert_eq!(gdp_nano_1.conv_dim_per_head(), 704);
    assert_eq!(gdp_nano_1.recurrent_slot_bytes().unwrap(), 25_165_824); // 24.00 MiB
    assert_eq!(gdp_nano_1.conv_slot_bytes().unwrap(), 3_244_032);       // 3.09375 MiB
    assert_eq!(gdp_nano_1.slot_bytes().unwrap(), 28_409_856);           // 27.09375 MiB
    assert_eq!(gdp_nano_1.replay_bytes(128).unwrap(), 366_477_312);     // 349.50 MiB
    assert_eq!(gdp_nano_1.replay_bytes(64).unwrap(), 183_238_656);      // 174.75 MiB

    let gdp_flash_1 = GdpLayout::new(&flash, 1).unwrap();
    assert_eq!(gdp_flash_1.recurrent_slot_bytes().unwrap(), 52_428_800); // 50.00 MiB
    assert_eq!(gdp_flash_1.conv_slot_bytes().unwrap(), 6_758_400);       // 6.4453125 MiB
    assert_eq!(gdp_flash_1.slot_bytes().unwrap(), 59_187_200);           // 56.4453125 MiB
    assert_eq!(gdp_flash_1.replay_bytes(128).unwrap(), 763_494_400);     // 728.125 MiB
    assert_eq!(gdp_flash_1.replay_bytes(64).unwrap(), 381_747_200);      // 364.0625 MiB

    // TP2 head-split halves GDP slots and replay exactly per GPU.
    let gdp_nano_2 = GdpLayout::new(&nano, 2).unwrap();
    let gdp_flash_2 = GdpLayout::new(&flash, 2).unwrap();
    assert_eq!(gdp_nano_2.slot_bytes().unwrap() * 2, gdp_nano_1.slot_bytes().unwrap());
    assert_eq!(gdp_nano_2.replay_bytes(128).unwrap() * 2, gdp_nano_1.replay_bytes(128).unwrap());
    assert_eq!(gdp_flash_2.slot_bytes().unwrap() * 2, gdp_flash_1.slot_bytes().unwrap());
    assert_eq!(gdp_flash_2.replay_bytes(128).unwrap() * 2, gdp_flash_1.replay_bytes(128).unwrap());

    // #970 narrow-head fused decode indexer scratch (4.0 MiB) vs Sparse MQA decode scratch & tiled fallback:
    // Nano (H_idx=4, H_q=16) and Flash (H_idx=8, H_q=32) at m64/m128 decode use compact 4,196,352 / 4,198,400 B
    // indexer scratch, so decode attention_scratch is bounded by Sparse MQA (8/16/32 MiB) rather than 11/22 MiB tiled.
    use crate::families::nemochonk::workspace::{Phase, RankStep};
    let nano_step = RankStep {
        cfg: &nano,
        gdp: gdp_nano_1,
        ranks: 1,
        has_dsa: true,
        context: 1_048_576,
        drafter: true,
    };
    assert_eq!(nano_step.attention_scratch(Phase::Decode, 64).unwrap(), 8_421_376);
    assert_eq!(nano_step.attention_scratch(Phase::Decode, 128).unwrap(), 16_842_752);
    assert_eq!(nano_step.attention_scratch(Phase::Prefill, 4096).unwrap(), 742_556_672);

    let flash_step = RankStep {
        cfg: &flash,
        gdp: gdp_flash_1,
        ranks: 1,
        has_dsa: true,
        context: 1_048_576,
        drafter: true,
    };
    assert_eq!(flash_step.attention_scratch(Phase::Decode, 64).unwrap(), 16_842_752);
    assert_eq!(flash_step.attention_scratch(Phase::Decode, 128).unwrap(), 33_685_504);
    assert_eq!(flash_step.attention_scratch(Phase::Prefill, 4096).unwrap(), 742_556_672);

    // Wide-head indexer (>8 heads) falls back to tiled decode scratch (11,537,408 B > 8,421,376 B Nano MQA m64).
    let mut wide_nano = nano.clone();
    wide_nano.dsa.n_heads = 16;
    let wide_step = RankStep {
        cfg: &wide_nano,
        gdp: gdp_nano_1,
        ranks: 1,
        has_dsa: true,
        context: 1_048_576,
        drafter: true,
    };
    assert_eq!(wide_step.attention_scratch(Phase::Decode, 64).unwrap(), 11_537_408);
    assert_eq!(wide_step.attention_scratch(Phase::Decode, 128).unwrap(), 23_071_744);
}

#[test]
fn ask_301_core_view_bf16_default_and_fp8_compact_opt_in_fail_closed_on_flash() {
    let nano_dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(nano_dir.path(), &nano_params_json());
    let flash_dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(flash_dir.path(), &flash_params_json());

    // Nano original (BF16 default) vs fp8-compact (opt-in MXFP8 core).
    let view_bf16 = CheckpointView::select(nano_dir.path(), CoreView::Original).unwrap();
    let view_fp8 = CheckpointView::select(nano_dir.path(), CoreView::Fp8Compact).unwrap();
    assert_ne!(view_bf16.fingerprint(), view_fp8.fingerprint());
    assert_eq!(view_fp8.fp8_tensors().len(), 112);

    let cp_bf16 = Checkpoint::open_view(&view_bf16).unwrap();
    let cp_fp8 = Checkpoint::open_view(&view_fp8).unwrap();
    let cfg_nano = NemoChonkConfig::from_params(&cp_bf16.config).unwrap();
    let t_bf16: Vec<_> = cp_bf16
        .tensors
        .iter()
        .map(|t| (t.meta.name.clone(), t.meta.shape.clone(), t.meta.byte_length))
        .collect();
    let t_fp8: Vec<_> = cp_fp8
        .tensors
        .iter()
        .map(|t| (t.meta.name.clone(), t.meta.shape.clone(), t.meta.byte_length))
        .collect();

    let trunk_bf16: u64 = weights::trunk_core_regions(&cfg_nano, &t_bf16, CoreNumericsMode::Bf16, 0, 1)
        .unwrap()
        .iter()
        .map(|(_, b)| *b as u64)
        .sum();
    let trunk_fp8: u64 = weights::trunk_core_regions(&cfg_nano, &t_fp8, CoreNumericsMode::Mxfp8W8A8, 0, 1)
        .unwrap()
        .iter()
        .map(|(_, b)| *b as u64)
        .sum();
    let mtp_bf16: u64 = weights::mtp_core_regions(&cfg_nano, &t_bf16, CoreNumericsMode::Bf16)
        .unwrap()
        .iter()
        .map(|(_, b)| *b as u64)
        .sum();
    let mtp_fp8: u64 = weights::mtp_core_regions(&cfg_nano, &t_fp8, CoreNumericsMode::Mxfp8W8A8)
        .unwrap()
        .iter()
        .map(|(_, b)| *b as u64)
        .sum();

    // Ask #301: BF16 default ignores all 112 qscale_weight tensors (0 B resident).
    // GDP conv_w + decay.{A_log, dt_bias} widen BF16->FP32 (+4,328,448 B across 32 GDP layers).
    assert_eq!(trunk_bf16, 9_996_280_254 + 4_328_448);
    assert_eq!(mtp_bf16, 158_150_656);
    // Opt-in fp8-compact saves exact 1,264,680,960 B (~1.178 GiB) across trunk + MTP!
    let saved = (trunk_bf16 + mtp_bf16) - (trunk_fp8 + mtp_fp8);
    assert_eq!(saved, 1_264_680_960);

    // Flash has NO qscale_weight: CoreView::Original succeeds, CoreView::Fp8Compact FAILS CLOSED!
    assert!(CheckpointView::select(flash_dir.path(), CoreView::Original).is_ok());
    let err = CheckpointView::select(flash_dir.path(), CoreView::Fp8Compact).unwrap_err();
    assert!(
        err.to_string().contains("fp8-compact") && err.to_string().contains("qscale_weight"),
        "unexpected Flash fp8-compact refusal: {err:#}"
    );
}

#[cfg(test)]
fn assert_serving_refused(report: &PlanReport) {
    assert!(!report.fits && !report.placement_supported, "{:?}", report.hints);
    assert!(!report.native_serving_admitted && !report.executable() && !report.wip_launchable());
}

#[cfg(test)]
fn assert_inventory_only(input: &BudgetedPlanInput, sparks: usize) {
    use cuteafd_loader_plan::plan::RuntimeStatus;

    let mut opts = plan_options(1, sparks, 16, 64);
    opts.vision = MediaMode::Off;
    opts.layout.as_mut().unwrap().inventory = true;
    for layout in [opts.layout.take(), None] {
        opts.layout = layout;
        let report = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
        assert_eq!(report.runtime, Some(RuntimeStatus::Planned));
        assert_serving_refused(&report);
    }
}

#[test]
fn nemochonk_mxfp4_release_cards_require_admitted_layout() {
    use cuteafd_loader_plan::plan::{deployment::{DeploymentOptions, DeploymentSpec}, RuntimeStatus};

    for (family, params, sparks, cards) in [
        ("nano", nano_params_json(), 0, &[("min", 1, 16, 64), ("max", 1, 64, 128), ("2rtx", 2, 16, 64)][..]),
        ("flash", flash_params_json(), 2, &[("min", 1, 16, 64), ("max", 2, 64, 128)][..]),
    ] {
        let dir = tempfile::tempdir().unwrap();
        write_consolidated_snapshot(dir.path(), &params);
        let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        for &(size, gpus, concurrency, rows) in cards {
            let card = format!("nemochonk-{family}-mxfp4-{size}");
            let mut opts = plan_options(gpus, sparks, concurrency, rows);
            opts.vision = MediaMode::Off;
            let report = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
            assert_eq!(report.runtime, Some(RuntimeStatus::Serving), "{card}");
            assert!(report.native_serving_admitted && report.executable(), "{card}: {:?}", report.hints);
            assert!(report.hints.is_empty(), "{card}: {:?}", report.hints);
            let dep_opts = DeploymentOptions {
                rtx_gpus: gpus,
                peers: (0..sparks).map(|rank| format!("192.0.2.{}:9100", rank + 1)).collect(),
                speculator: "auto".into(),
                ..Default::default()
            };
            let deployment = DeploymentSpec::from_report(&report, &dep_opts).unwrap();
            assert!(deployment.executable, "{card}");
            assert_eq!(deployment.spark_roles.len(), sparks, "{card}");
            for note in &deployment.memory_layout.notes {
                assert!(!note.contains("Sizing only") && !note.contains("Planned"), "{card}: {note}");
            }
        }
        assert_inventory_only(&input, sparks);
    }
}

#[test]
fn budgeted_plan_input_nano_1x_and_2x_rtx_c16_c64_rows64_128_bf16_and_fp8() {
    let dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir.path(), &nano_params_json());

    for view_mode in [CoreView::Original, CoreView::Fp8Compact] {
        let view = CheckpointView::select(dir.path(), view_mode).unwrap();
        let input = BudgetedPlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
        for gpus in [1usize, 2] {
            // At C16 with MTP depth 3, max boot verify demand is 16*(3+1)=64, so R128 must be refused cleanly.
            let refused = input
                .plan_with_cpu_limit(&plan_options(gpus, 0, 16, 128), CPU_30S)
                .unwrap_err();
            assert!(
                refused.to_string().contains("--decode-rows") && refused.to_string().contains("64"),
                "Nano {} {gpus}xRTX C16 R128 must refuse above boot verify demand 64: {refused}",
                view_mode.name()
            );
            for (concurrency, decode_rows) in [(16u64, 64u32), (64, 64), (64, 128)] {
                let label = format!("Nano {} {}xRTX C{concurrency} R{decode_rows}", view_mode.name(), gpus);
                let opts = plan_options(gpus, 0, concurrency, decode_rows);
                let report = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
                assert!(
                    report.fits && report.placement_supported && report.sizing_admitted,
                    "{label} refused: {:?}",
                    report.hints
                );
                assert!(report.unclassified.is_empty(), "{label} unclassified: {:?}", report.unclassified);
                assert!(
                    report.components.iter().all(|c| c.rejected == 0),
                    "{label} rejected: {:?}",
                    report.components
                );
                let pool = report.memory_layout.as_ref().unwrap().pool_tokens;
                assert!(pool >= TARGET_2M, "{label}: pool {pool} < 2M");
                assert_eq!(report.onboard_layers, Some(28), "{label}: 0-Spark Nano holds all 28 MoE blocks");
                assert!(!report.unqualified_work_warnings.is_empty(), "{label}: must warn unmeasured cell");
                let warning = report.unqualified_work_warnings.iter()
                    .find(|w| w.area == "prefix_cache").unwrap();
                for key in ["checkpoint=mxfp4", "decode-graphs=on", "prefill-replies=off", "decode-replies=off"] {
                    assert!(warning.cell.split('/').any(|field| field == key), "{}", warning.cell);
                }
                assert_named_owners_zero_other(&report, &label);

                let mem = report.memory_layout.as_ref().unwrap();
                let rtx_used: Vec<String> = mem
                    .devices
                    .iter()
                    .map(|d| format!("{}={:.2}GiB/{:.2}GiB", d.name(), d.used_bytes() as f64 / GIB, d.capacity_bytes as f64 / GIB))
                    .collect();
                eprintln!(
                    "PLAN {label}: pool={pool} onboard={:?} {}",
                    report.onboard_layers,
                    rtx_used.join(" ")
                );
            }
            let mut served_opts = plan_options(gpus, 0, 16, 64);
            served_opts.vision = MediaMode::Off;
            served_opts.layout.as_mut().unwrap().host_cache_bytes = Some(0);
            served_opts.layout.as_mut().unwrap().decode_graphs = false;
            let served_report = input.plan_with_cpu_limit(&served_opts, CPU_30S).unwrap();
            assert!(
                served_report.native_serving_admitted,
                "Nano {} {gpus}xRTX (vision off, HOST_CACHE_BYTES=0) must be native_serving_admitted: {:?}",
                view_mode.name(),
                served_report.hints
            );
            // The plan names an attention split only where one may be chosen: two cards and MTP on, not a drafter that is off (#1634).
            for mtp in [3, 0] {
                served_opts.layout.as_mut().unwrap().native_mtp_layers = mtp;
                let report = input.plan_with_cpu_limit(&served_opts, CPU_30S).unwrap();
                let split: Vec<_> = report.memory_layout.as_ref().unwrap().notes.iter().filter(|n| n.starts_with("DSA attention layers")).collect();
                assert_eq!(split.len(), usize::from(gpus == 2 && mtp > 0), "{gpus}xRTX MTP {mtp}: {split:?}");
            }
        }
    }
}

#[test]
fn budgeted_plan_input_flash_1x_2s_1x_3s_2x_4s_c16_c64_rows64_128() {
    let dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir.path(), &flash_params_json());
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();

    for (gpus, sparks) in [(1usize, 2usize), (1, 3), (2, 4)] {
        let refused = input
            .plan_with_cpu_limit(&plan_options(gpus, sparks, 16, 128), CPU_30S)
            .unwrap_err();
        assert!(
            refused.to_string().contains("--decode-rows") && refused.to_string().contains("64"),
            "Flash {gpus}xRTX+{sparks}Sparks C16 R128 must refuse above boot verify demand 64: {refused}"
        );
        for (concurrency, decode_rows) in [(16u64, 64u32), (64, 64), (64, 128)] {
            let label = format!("Flash {gpus}xRTX+{sparks}Sparks C{concurrency} R{decode_rows}");
            let opts = plan_options(gpus, sparks, concurrency, decode_rows);
            let report = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
            assert!(
                report.fits && report.placement_supported && report.sizing_admitted,
                "{label} refused: {:?}",
                report.hints
            );
            assert!(report.unclassified.is_empty(), "{label} unclassified: {:?}", report.unclassified);
            assert!(
                report.components.iter().all(|c| c.rejected == 0),
                "{label} rejected: {:?}",
                report.components
            );
            let pool = report.memory_layout.as_ref().unwrap().pool_tokens;
            assert!(pool >= TARGET_2M, "{label}: pool {pool} < 2M");
            let onboard = report.onboard_layers.expect("solved onboard_layers");
            assert!(
                onboard > 0 && onboard < 36,
                "{label}: solver Onboard::Auto should onboard >0 and <36 layers dynamically, got {onboard}"
            );
            // VISION=auto must place Pixtral 30L on Spark 0 when Sparks serve!
            assert!(
                matches!(
                    report.encoder.as_ref().map(|e| &e.kind),
                    Some(cuteafd_loader_plan::plan::encoder::EncoderKind::Spark { rank: 0 })
                ),
                "{label}: VISION=auto must place Pixtral on Spark 0, got {:?}",
                report.encoder
            );
            assert!(!report.unqualified_work_warnings.is_empty(), "{label}: must warn unmeasured cell");
            assert_named_owners_zero_other(&report, &label);

            let mem = report.memory_layout.as_ref().unwrap();
            let devs: Vec<String> = mem
                .devices
                .iter()
                .map(|d| format!("{}={:.2}GiB/{:.2}GiB", d.name(), d.used_bytes() as f64 / GIB, d.capacity_bytes as f64 / GIB))
                .collect();
            eprintln!(
                "PLAN {label}: pool={pool} onboard={onboard}/36 no_onboard={:?} {}",
                report.max_pool_tokens_no_onboard,
                devs.join(" ")
            );
        }
    }

    // Verify native_serving_admitted enables both 1x RTX + 2 Sparks and 2x RTX + 2 Sparks (with vision off).
    for gpus in [1usize, 2] {
        let mut opts = plan_options(gpus, 2, 16, 64);
        opts.vision = MediaMode::Off;
        opts.layout.as_mut().unwrap().host_cache_bytes = Some(0);
        opts.layout.as_mut().unwrap().decode_graphs = false;
        let report = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
        assert!(
            report.native_serving_admitted,
            "Flash {gpus}xRTX+2Sparks (vision off, HOST_CACHE_BYTES=0) must be native_serving_admitted: {:?}",
            report.hints
        );
        if gpus == 2 {
            assert!(
                report.onboard_layers.unwrap_or(0) >= 18,
                "Flash 2xRTX+2Sparks should onboard >=18 routed layers across 2xRTX, got {:?}",
                report.onboard_layers
            );
        }
    }
}

#[test]
fn real_snapshot_audit_nano_and_flash_100_percent_keys_and_exact_bytes() {
    for (name, path, expected_keys, expected_bytes, expect_mxfp8) in [
        ("Nano@734979ee", REAL_NANO_SNAPSHOT, 60_861usize, 63_283_851_710u64, true),
        ("Flash@418b84aa", REAL_FLASH_SNAPSHOT, 77_432usize, 258_257_436_246u64, false),
    ] {
        let snap = PathBuf::from(path);
        if !snap.join("params.json").is_file() {
            eprintln!("skipping real-snapshot audit for {name}: {} not mounted", snap.display());
            continue;
        }
        let cp = Checkpoint::open(&snap).unwrap();
        assert!(NEMOCHONK.detect(&cp), "{name}: structural detection failed");
        assert_eq!(cp.tensors.len(), expected_keys, "{name}: tensor count mismatch");
        let total_bytes: u64 = cp.tensors.iter().map(|t| t.meta.byte_length).sum();
        assert_eq!(total_bytes, expected_bytes, "{name}: total byte length mismatch");

        let cfg = NemoChonkConfig::from_params(&cp.config).unwrap();
        let expected_contract = cfg.expected_tensor_contract();
        let actual_keys: std::collections::BTreeSet<String> =
            cp.tensors.iter().map(|t| t.meta.name.clone()).collect();
        assert_eq!(
            actual_keys.difference(&expected_contract).take(5).collect::<Vec<_>>(),
            Vec::<&String>::new(),
            "{name}: unexpected extra keys in real snapshot"
        );
        assert_eq!(
            expected_contract.difference(&actual_keys).take(5).collect::<Vec<_>>(),
            Vec::<&String>::new(),
            "{name}: missing keys from real snapshot"
        );

        let input = BudgetedPlanInput::open_with_families(&snap, crate::FAMILIES).unwrap();
        let (gpus, sparks) = if expect_mxfp8 { (1, 0) } else { (1, 2) };
        let report = input
            .plan_with_cpu_limit(&plan_options(gpus, sparks, 16, 64), CPU_30S)
            .unwrap();
        assert!(report.fits && report.placement_supported && report.sizing_admitted, "{name}: {:?}", report.hints);
        assert!(report.unclassified.is_empty(), "{name}: unclassified {:?}", report.unclassified);
        assert!(report.components.iter().all(|c| c.rejected == 0), "{name}: rejected {:?}", report.components);
        assert_named_owners_zero_other(&report, name);

        if expect_mxfp8 {
            let fp8_view = CheckpointView::select(&snap, CoreView::Fp8Compact).unwrap();
            let fp8_input = BudgetedPlanInput::open_view_with_families(&fp8_view, crate::FAMILIES).unwrap();
            let fp8_report = fp8_input
                .plan_with_cpu_limit(&plan_options(1, 0, 16, 64), CPU_30S)
                .unwrap();
            assert!(fp8_report.fits && fp8_report.placement_supported, "{name} fp8-compact: {:?}", fp8_report.hints);
            let bf16_core = report.bytes_by_owner["coordinator trunk core arenas"]
                + report.bytes_by_owner["MTP core arena"];
            let fp8_core = fp8_report.bytes_by_owner["coordinator trunk core arenas"]
                + fp8_report.bytes_by_owner["MTP core arena"];
            assert!(
                bf16_core > fp8_core && (bf16_core - fp8_core) > (1 << 30),
                "{name}: fp8-compact must save >1 GiB core arena (bf16={bf16_core}, fp8={fp8_core})"
            );
        } else {
            assert!(
                CheckpointView::select(&snap, CoreView::Fp8Compact).is_err(),
                "{name}: Flash must fail closed on CORE_VIEW=fp8-compact"
            );
        }
    }
}

#[test]
fn mtp_workspace_uses_mtp_dsa_topk_and_fails_closed_without_mtp_config() {
    use crate::families::nemochonk::workspace;
    let mut base = NemoChonkConfig::from_params(&nano_params_json()).unwrap();
    let mut larger_mtp_topk = base.clone();
    larger_mtp_topk.mtp.as_mut().unwrap().dsa.topk = 8192;
    let mut larger_trunk_topk = base.clone();
    larger_trunk_topk.dsa.topk = 16384;

    let decode_rows = 64u64;
    let prefill_span = 4096u64;
    let context = 65_536u64;

    let ws_base = workspace::mtp_bytes(&base, decode_rows, prefill_span, context).unwrap();
    let ws_mtp_bigger = workspace::mtp_bytes(&larger_mtp_topk, decode_rows, prefill_span, context).unwrap();
    let ws_trunk_bigger = workspace::mtp_bytes(&larger_trunk_topk, decode_rows, prefill_span, context).unwrap();

    // Changing trunk dsa.topk must NOT change MTP scratch; changing mtp.dsa.topk must scale it exactly.
    assert_eq!(ws_trunk_bigger, ws_base);
    let expected_delta = cache::checked_align(decode_rows * 8192 * 4).unwrap()
        - cache::checked_align(decode_rows * 2048 * 4).unwrap();
    assert_eq!(ws_mtp_bigger - ws_base, expected_delta);

    // Absent MTP config must fail closed instead of falling back to trunk dsa.topk.
    base.mtp = None;
    let err = workspace::mtp_bytes(&base, decode_rows, prefill_span, context).unwrap_err();
    assert!(
        err.to_string().contains("mtp config"),
        "missing mtp config should fail closed cleanly: {err:#}"
    );
}

#[test]
fn cache_and_workspace_geometry_return_err_on_oversized_config_overflow() {
    use crate::families::nemochonk::workspace::{self, Phase, RankStep};

    // Oversized kv_heads / head_dim must return Err (never panic or wrap) across BF16, FP8, and integer layouts.
    let huge_heads = usize::MAX / 16;
    let huge_dim = (usize::MAX / 4) & !127usize;
    for layout in [
        GqaRowServingLayout::Bf16,
        GqaRowServingLayout::Fp8,
        GqaRowServingLayout::I8,
        GqaRowServingLayout::I8I4,
        GqaRowServingLayout::I4,
    ] {
        assert!(
            cache::dsa_kv_record_bytes(layout, huge_heads, 256).is_err(),
            "{layout:?} huge kv_heads must fail closed"
        );
        assert!(
            cache::dsa_kv_record_bytes(layout, 256, huge_dim).is_err(),
            "{layout:?} huge head_dim must fail closed"
        );
        assert!(
            cache::dsa_kv_record_bytes(layout, 0, 256).is_err(),
            "{layout:?} zero kv_heads must fail closed"
        );
    }
    for draft in [GqaPlaneKvLayout::Bf16, GqaPlaneKvLayout::Fp8, GqaPlaneKvLayout::I8] {
        assert!(
            cache::mtp_kv_record_bytes(draft, huge_heads, 256).is_err(),
            "MTP {draft:?} huge kv_heads must fail closed"
        );
        assert!(
            cache::mtp_kv_record_bytes(draft, 1, 64).is_err(),
            "MTP {draft:?} non-128-multiple head_dim must fail closed"
        );
    }

    // Oversized config passed into DsaPages, MtpPages, GdpLayout, rank_geometry, and workspace.
    let mut huge_dsa_cfg = NemoChonkConfig::from_params(&tiny_params_json()).unwrap();
    huge_dsa_cfg.n_kv_heads = huge_heads;
    huge_dsa_cfg.head_dim = 256;
    assert!(DsaPages::new(&huge_dsa_cfg, 0, 1, GqaRowServingLayout::Fp8).is_err());
    assert!(DsaPages::new(&huge_dsa_cfg, 0, 1, GqaRowServingLayout::I8).is_err());
    assert!(MtpPages::new(&huge_dsa_cfg, GqaPlaneKvLayout::I8).is_err());
    assert!(
        cache::rank_geometry(&huge_dsa_cfg, 0, 1, NemoChonkKvFormats::DEFAULT, true, 64).is_err()
    );

    // Oversized DsaPages product across layers * record_bytes * PAGE_ROWS.
    let mut huge_page_cfg = NemoChonkConfig::from_params(&nano_params_json()).unwrap();
    huge_page_cfg.n_kv_heads = (u64::MAX / (8 * 528 * 4)) as usize;
    assert!(DsaPages::new(&huge_page_cfg, 0, 1, GqaRowServingLayout::Fp8).is_err());

    // Oversized indexer head_dim.
    let mut huge_idx_cfg = NemoChonkConfig::from_params(&tiny_params_json()).unwrap();
    huge_idx_cfg.dsa.head_dim = usize::MAX;
    assert!(cache::indexer_record_bytes(&huge_idx_cfg.dsa).is_err());
    assert!(DsaPages::new(&huge_idx_cfg, 0, 1, GqaRowServingLayout::Fp8).is_err());

    // Oversized GDP dimensions must fail closed in GdpLayout::new.
    let mut huge_gdp_cfg = NemoChonkConfig::from_params(&tiny_params_json()).unwrap();
    huge_gdp_cfg.gdp.n_qk_heads = usize::MAX / 4;
    huge_gdp_cfg.gdp.n_v_heads = usize::MAX / 4;
    assert!(GdpLayout::new(&huge_gdp_cfg, 1).is_err());

    // Oversized workspace dimensions must return Err cleanly.
    let mut huge_ws_cfg = NemoChonkConfig::from_params(&tiny_params_json()).unwrap();
    let valid_gdp = GdpLayout::new(&huge_ws_cfg, 1).unwrap();
    huge_ws_cfg.dim = usize::MAX / 2;
    let step = RankStep {
        cfg: &huge_ws_cfg,
        gdp: valid_gdp,
        ranks: 1,
        has_dsa: true,
        context: 65_536,
        drafter: true,
    };
    assert!(step.decode_bytes(64).is_err());
    assert!(step.unit_bytes(4096).is_err());
    assert!(step.projection_scratch(Phase::Prefill).is_err());
    assert!(workspace::mtp_bytes(&huge_ws_cfg, 64, 4096, 65_536).is_err());
    assert!(workspace::pixtral_vision_scratch_bytes(u64::MAX, 3072).is_err());
    huge_ws_cfg.moe.expert_latent_dim = usize::MAX / 2;
    assert!(workspace::rtx_mxfp4_workspace(&huge_ws_cfg, 4096, 64).is_err());
    let exec = crate::placement::families::nemochonk::spark_executions(64, 2752, 3).unwrap();
    assert!(workspace::spark_mxfp4_workspace(&huge_ws_cfg, &[3584], &exec).is_err());
    assert!(workspace::spark_wire_request_bytes(&huge_ws_cfg, 2752, 3).is_err());
}

#[test]
fn indexer_bias_contract_and_full_classify_accepts_census_on_real_nano_and_flash() {
    use cuteafd_loader_placement::plan::format::{self, Encoding, QuantOperand};
    use cuteafd_loader_plan::plan::{Component, TensorRole};
    use std::collections::{BTreeMap, HashMap};

    let run_full_census = |label: &str, cp: &Checkpoint, expected_dsa_blocks: usize| {
        let model = NEMOCHONK.open(cp).unwrap_or_else(|e| panic!("{label}: open failed: {e:#}"));
        let spec = model.spec();

        let mut unclassified = Vec::new();
        let mut by_component: BTreeMap<Component, Vec<&cuteafd_loader_placement::plan::checkpoint::CheckpointTensor>> =
            BTreeMap::new();
        let mut roles: HashMap<String, TensorRole> = HashMap::new();
        for tensor in &cp.tensors {
            match NEMOCHONK.classify(spec, &tensor.meta.name) {
                Some(role) => {
                    let (stem, _) = format::split_stem(&tensor.meta.name);
                    roles.insert(stem.to_owned(), role.clone());
                    by_component.entry(role.component).or_default().push(tensor);
                }
                None => unclassified.push(tensor.meta.name.clone()),
            }
        }
        assert!(
            unclassified.is_empty(),
            "{label}: unclassified tensors: {:?}",
            &unclassified[..unclassified.len().min(10)]
        );

        let mut indexer_bias_seen = 0usize;
        let mut mtp_indexer_bias_seen = 0usize;
        for tensor in &cp.tensors {
            if tensor.meta.name.ends_with(".attention.indexer.k_norm.bias")
                || tensor.meta.name.ends_with(".attention.indexer.q_input_norm.bias")
            {
                if tensor.meta.name.starts_with("mtp_layers.0.") {
                    mtp_indexer_bias_seen += 1;
                } else {
                    indexer_bias_seen += 1;
                }
            }
        }
        assert_eq!(
            indexer_bias_seen,
            expected_dsa_blocks * 2,
            "{label}: expected 2 indexer biases per DSA block"
        );
        assert_eq!(mtp_indexer_bias_seen, 2, "{label}: expected 2 MTP indexer biases");

        for (component, tensors) in &by_component {
            let groups = format::group_tensor_refs(tensors.iter().copied());
            for (stem, members) in &groups {
                let role = roles
                    .get(stem)
                    .cloned()
                    .unwrap_or_else(|| TensorRole::new(*component));
                let mut operand = format::detect(members)
                    .unwrap_or_else(|e| panic!("{label} {component:?} {stem}: malformed: {e}"));
                model
                    .accepts(&role, stem, &mut operand)
                    .unwrap_or_else(|e| panic!("{label} {component:?} {stem}: rejected: {e}"));
            }
        }
        model
    };

    // 1. Direct bias contract checks on synthetic fixture (including missing/wrong bias fail-closed checks).
    let tiny_dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(tiny_dir.path(), &tiny_params_json());
    let tiny_cp = Checkpoint::open(tiny_dir.path()).unwrap();
    let tiny_model = run_full_census("tiny", &tiny_cp, 1);

    let plain_bf16 = |shape: Vec<usize>, companions: Vec<String>| QuantOperand {
        encoding: Encoding::Bf16,
        container: "bf16".into(),
        logical: shape.clone(),
        stored: shape,
        scale: None,
        global_scale: None,
        input_scale: None,
        companions,
        expert_scale: None,
    };
    let idx_role = TensorRole::layer(Component::Indexer, 2);
    let mtp_role = TensorRole::layer(Component::Speculator, 4);

    // Direct .bias stems for trunk & MTP indexer norms must be accepted with exact BF16 shapes.
    assert!(tiny_model
        .accepts(&idx_role, "layers.3.attention.indexer.k_norm.bias", &mut plain_bf16(vec![128], vec![]))
        .is_ok());
    assert!(tiny_model
        .accepts(&idx_role, "layers.3.attention.indexer.q_input_norm.bias", &mut plain_bf16(vec![512], vec![]))
        .is_ok());
    assert!(tiny_model
        .accepts(&mtp_role, "mtp_layers.0.attention.indexer.k_norm.bias", &mut plain_bf16(vec![128], vec![]))
        .is_ok());
    assert!(tiny_model
        .accepts(&mtp_role, "mtp_layers.0.attention.indexer.q_input_norm.bias", &mut plain_bf16(vec![512], vec![]))
        .is_ok());

    // Wrong shape, wrong dtype, missing bias companion, or stray bias on non-indexer norm must be rejected.
    assert!(tiny_model
        .accepts(&idx_role, "layers.3.attention.indexer.k_norm.bias", &mut plain_bf16(vec![64], vec![]))
        .is_err());
    let mut f32_bias = plain_bf16(vec![128], vec![]);
    f32_bias.encoding = Encoding::F32;
    assert!(tiny_model
        .accepts(&idx_role, "layers.3.attention.indexer.k_norm.bias", &mut f32_bias)
        .is_err());
    assert!(tiny_model
        .accepts(&idx_role, "layers.3.attention.indexer.k_norm", &mut plain_bf16(vec![128], vec![]))
        .is_err());
    assert!(tiny_model
        .accepts(&TensorRole::layer(Component::Norm, 0), "layers.0.attention_norm.bias", &mut plain_bf16(vec![512], vec![]))
        .is_err());
    assert!(tiny_model
        .accepts(&TensorRole::layer(Component::Norm, 0), "layers.0.attention_norm", &mut plain_bf16(vec![512], vec!["bias".into()]))
        .is_err());

    // Omitting k_norm.bias or giving it F32 dtype must fail closed in NEMOCHONK.open.
    let cfg = NemoChonkConfig::from_params(&tiny_params_json()).unwrap();
    for (label, mutate) in [
        ("missing k_norm.bias", Box::new(|ts: &mut Vec<Tensor>| ts.retain(|(n, ..)| n != "layers.3.attention.indexer.k_norm.bias")) as Box<dyn Fn(&mut Vec<Tensor>)>),
        ("missing q_input_norm.bias", Box::new(|ts: &mut Vec<Tensor>| ts.retain(|(n, ..)| n != "layers.3.attention.indexer.q_input_norm.bias"))),
        ("wrong dtype k_norm.bias", Box::new(|ts: &mut Vec<Tensor>| {
            for (n, dtype, ..) in ts.iter_mut() {
                if n == "layers.3.attention.indexer.k_norm.bias" {
                    *dtype = "F32";
                }
            }
        })),
        ("wrong dtype decay.A_log", Box::new(|ts: &mut Vec<Tensor>| {
            for (n, dtype, ..) in ts.iter_mut() {
                if n == "layers.0.attention.decay.A_log" {
                    *dtype = "F32";
                }
            }
        })),
        ("wrong dtype q_conv1d.weight", Box::new(|ts: &mut Vec<Tensor>| {
            for (n, dtype, ..) in ts.iter_mut() {
                if n == "layers.0.attention.q_conv1d.weight" {
                    *dtype = "F32";
                }
            }
        })),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut tensors = tensors_for_config(&cfg);
        mutate(&mut tensors);
        std::fs::write(dir.path().join("params.json"), serde_json::to_vec(&tiny_params_json()).unwrap()).unwrap();
        write_safetensors(&dir.path().join("consolidated.safetensors"), &tensors);
        let cp = Checkpoint::open(dir.path()).unwrap();
        assert!(NEMOCHONK.open(&cp).is_err(), "{label}: open must fail closed");
    }

    // 2. Full classify + detect + accepts zero-rejection audit on real Nano (60,861 keys) and Flash (77,432 keys).
    for (name, path, expected_keys, expected_dsa_blocks) in [
        ("Nano@734979ee", REAL_NANO_SNAPSHOT, 60_861usize, 8usize),
        ("Flash@418b84aa", REAL_FLASH_SNAPSHOT, 77_432usize, 12usize),
    ] {
        let snap = PathBuf::from(path);
        if !snap.join("params.json").is_file() {
            eprintln!("skipping real-snapshot classify+accepts audit for {name}: {} not mounted", snap.display());
            continue;
        }
        let cp = Checkpoint::open(&snap).unwrap();
        assert_eq!(cp.tensors.len(), expected_keys, "{name}: key count mismatch");
        run_full_census(name, &cp, expected_dsa_blocks);
    }
}

#[test]
fn sm121_spark_mxfp4_workspace_matches_manifest_capacities_and_live_tp2_receipts() {
    use cuteafd_core::spark_executions::{
        mxfp8_act_row_bytes, segment_scratch_bytes, SegmentArithmetic,
    };
    use cuteafd_loader_plan::plan::PlanInput;
    use super::{header_inventory_for, spark_package_key};
    use crate::families::nemochonk::workspace;
    use crate::placement::families::nemochonk as recipe;

    let flash = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
    let nano = NemoChonkConfig::from_params(&nano_params_json()).unwrap();

    // All 14 SM121 manifest scratch_bytes (7 Flash TP2 slice=3584 + 7 Nano TP2 slice=2048).
    let flash_act = mxfp8_act_row_bytes(3584).unwrap();
    for (cap, expected) in [
        (1u32, 5_243_904u64),
        (16, 77_140_992),
        (80, 248_007_680),
        (128, 250_903_552),
        (256, 259_576_832),
        (1024, 311_616_512),
        (4096, 519_776_256),
    ] {
        let got = segment_scratch_bytes(
            1536,
            512,
            10,
            SegmentArithmetic::Stream { act_row_bytes: flash_act },
            cap,
            cap,
        )
        .unwrap();
        assert_eq!(got, expected, "Flash SM121 manifest scratch mismatch at cap={cap}");
    }

    let nano_act = mxfp8_act_row_bytes(2048).unwrap();
    for (cap, expected) in [
        (1u32, 2_998_272u64),
        (16, 44_049_408),
        (80, 141_550_592),
        (128, 143_100_928),
        (256, 147_780_608),
        (1024, 175_858_688),
        (4096, 288_172_032),
    ] {
        let got = segment_scratch_bytes(
            768,
            512,
            10,
            SegmentArithmetic::Stream { act_row_bytes: nano_act },
            cap,
            cap,
        )
        .unwrap();
        assert_eq!(got, expected, "Nano SM121 manifest scratch mismatch at cap={cap}");
    }

    // Exact live Flash TP2 (decode=64 -> compiled=80, prefill unit=2752 waves=3 -> seg=5504, staged=8256).
    let exec = recipe::spark_executions(64, 2752, 3).unwrap();
    let flash_sublayers: Vec<usize> = flash
        .moe_blocks()
        .iter()
        .map(|&b| flash.blocks[b].mixer_sublayer)
        .collect();
    for rank in 0..2 {
        let widths = recipe::spark_rank_widths(&flash, &flash_sublayers, 2, rank).unwrap();
        assert_eq!(widths, vec![3584]);
        let ws = workspace::spark_mxfp4_workspace(&flash, &widths, &exec).unwrap();
        assert_eq!(ws.device_bytes, 885_774_336);
        assert_eq!(ws.pinned_bytes, 797_696);
    }

    // Uneven TP3 rotates 2368/2400 slices across sublayers: a single rank can hold 2 distinct
    // widths on a multi-sublayer suffix vs 1 width on the final 1-sublayer suffix.
    let tp3_full = recipe::spark_rank_widths(&flash, &flash_sublayers, 3, 0).unwrap();
    let tp3_single =
        recipe::spark_rank_widths(&flash, &flash_sublayers[flash_sublayers.len() - 1..], 3, 0)
            .unwrap();
    assert_eq!(tp3_full.len(), 2, "TP3 full suffix must carry 2 distinct rotated widths");
    assert_eq!(tp3_single.len(), 1, "TP3 single-sublayer suffix carries 1 width");
    let ws_two = workspace::spark_mxfp4_workspace(&flash, &tp3_full, &exec).unwrap();
    let ws_one = workspace::spark_mxfp4_workspace(&flash, &tp3_single, &exec).unwrap();
    assert!(
        ws_two.device_bytes > ws_one.device_bytes && ws_two.pinned_bytes > ws_one.pinned_bytes,
        "2 distinct rank widths must charge both groups' I/O and pinned staging"
    );

    // Solve Flash 1x RTX + 2 Sparks and verify spark_execution_owners + spark_wire_request_owner.
    let dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir.path(), &flash_params_json());
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let inv = header_inventory_for(&flash, &input, CoreNumericsMode::Bf16, true, 1, 2).unwrap();
    let settings = recipe::Settings {
        context: cuteafd_loader_placement::placement::planner::Context::resolve(262_144, Some(262_144)),
        pool: Some(262_144),
        target: None,
        slots: 16,
        marks: 2,
        decode_rows: 64,
        device_sampling: true,
        prefill: cuteafd_loader_placement::placement::planner::PrefillShape { rows: 2752, waves: 3 },
        kv: NemoChonkKvFormats::DEFAULT,
        onboard: cuteafd_loader_placement::placement::planner::Pin::Exact(8),
        mtp: true,
        vision: MediaMode::Off,
        vision_replicas: 1,
        vision_peer_ranks: None,
        media_cache_bytes: 0,
        graphs: false,
        host_prefix: None,
        replies: Default::default(),
        weight_limit: None,
        peer_diagnostics: false,
        rtx_expert_workspace: None,
        mtp_expert_workspace: None,
        fitq_prefill: Default::default(),
        fitq_decode: Default::default(),
        trellis_scratch: None,
        head_trellis_scratch: None,
        mtp_trellis_scratch: None,
        spark_exl3_workspaces: None,
        partial_expert_cache: None,
        dmabuf_kv: false,
        kv_tier_host: None,
    };
    let budgets = vec![
        recipe::planned_budget(0, PRO_TOTAL_BYTES),
        recipe::spark_budget(0, 115 << 30),
        recipe::spark_budget(1, 115 << 30),
        cuteafd_loader_placement::placement::planner::Budget {
            id: "host".into(),
            locations: vec![
                cuteafd_loader_placement::placement::planner::Location::HOST,
                cuteafd_loader_placement::placement::planner::Location::PINNED,
            ],
            physical_bytes: 256 << 30,
            logical_bytes: 256 << 30,
            headroom: 26 << 30,
            baseline: cuteafd_loader_placement::placement::planner::Baseline::Sampled {
                free: 200 << 30,
                phase: cuteafd_loader_placement::placement::planner::Phase::Load,
                source: "test".into(),
            },
        },
    ];
    let (solved, _, encoder) = recipe::solve(&flash, &inv, &settings, budgets).unwrap();
    assert!(encoder.is_none());
    let owners = recipe::spark_execution_owners(&solved, 2, 8).unwrap();
    assert_eq!(owners.len(), 2);
    for ws in &owners {
        assert_eq!(ws.device_bytes, 885_774_336);
        assert_eq!(ws.pinned_bytes, 797_696);
    }
    assert!(
        recipe::spark_execution_owners(&solved, 2, 0).is_err(),
        "unselected onboarding count must not resolve Spark execution owners"
    );
    let wire = recipe::spark_wire_request_owner(&solved).unwrap();
    assert_eq!(wire, workspace::spark_wire_request_bytes(&flash, 2752, 3).unwrap());
    assert!(wire >= 3 * 2752 * (1536 + 1536 / 32));
    assert_eq!(spark_package_key(&nano), Some("nemochonk_nano:mxfp4"));
}

#[test]
fn prefix_quota_is_admitted_once_and_invalid_tiers_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir.path(), &nano_params_json());
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let input = BudgetedPlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
    let mut opts = plan_options(1, 0, 16, 64);
    opts.vision = MediaMode::Off;
    opts.layout.as_mut().unwrap().decode_graphs = false;
    opts.layout.as_mut().unwrap().host_cache_bytes = Some(2 << 30);
    let report = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
    assert!(report.fits && report.placement_supported);
    assert!(report.native_serving_admitted, "{:?}", report.hints);
    assert_eq!(report.host_budget_bytes, 2 << 30);
    let ledger = report.host_ledger.as_ref().unwrap();
    assert_eq!(ledger.host_budget_bytes, report.host_budget_bytes);
    assert!(ledger.items.iter().all(|item| item.category != Category::Prefix));
    opts.layout.as_mut().unwrap().prefix_slots = Some(1);
    let refused = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
    assert!(!refused.fits && !refused.placement_supported);
    assert!(refused.hints.iter().any(|h| h.what.contains("device staging marks")));
    opts.layout.as_mut().unwrap().prefix_slots = None;
    opts.layout.as_mut().unwrap().mimo_prefix_entries = 0;
    let off = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
    assert_eq!(off.host_budget_bytes, 0);
    assert!(off.native_serving_admitted, "{:?}", off.hints);
    opts.layout.as_mut().unwrap().host_cache_placement =
        cuteafd_core::remote_arena::HostCachePlacementMode::Spark;
    let refused = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
    assert!(!refused.fits && !refused.placement_supported);
    assert!(refused.hints.iter().any(|h| h.what.contains("auto or local only")));
}

#[test]
fn planner_and_shared_capability_check_refuse_every_unsupported_option_fail_closed() {
    use cuteafd_core::spark_reply::{SparkReplyFormat, SparkReplyFormats};
    use crate::placement::families::nemochonk as recipe;

    let dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir.path(), &flash_params_json());
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();

    let serveable_opts = || {
        let mut opts = plan_options(1, 2, 16, 64);
        opts.vision = MediaMode::Off;
        let layout = opts.layout.as_mut().unwrap();
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.spark_reply_formats = SparkReplyFormats::default();
        layout.nemochonk_kv = NemoChonkKvFormats::DEFAULT;
        opts
    };

    // Baseline 1x RTX + 2 Sparks text with HOST_CACHE_BYTES=0, DECODE_GRAPHS=off, FP8/BF16 KV,
    // and uncompressed Spark replies is both sizing-admitted and release-executable.
    let ok = input.plan_with_cpu_limit(&serveable_opts(), CPU_30S).unwrap();
    assert!(
        ok.sizing_admitted && ok.native_serving_admitted && ok.executable(),
        "supported baseline must be launchable: hints={:?}",
        ok.hints
    );

    for (dsa, draft) in [
        (GqaRowServingLayout::I8, GqaPlaneKvLayout::Bf16),
        (GqaRowServingLayout::Fp8, GqaPlaneKvLayout::I8),
        (GqaRowServingLayout::I8, GqaPlaneKvLayout::I8),
        (GqaRowServingLayout::I8I4, GqaPlaneKvLayout::I8),
        (GqaRowServingLayout::I4, GqaPlaneKvLayout::I8),
    ] {
        let mut opts = serveable_opts();
        let layout = opts.layout.as_mut().unwrap();
        layout.native_mtp_layers = 3;
        layout.nemochonk_kv = NemoChonkKvFormats { dsa, draft };
        let report = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
        assert!(report.native_serving_admitted && report.executable(), "{:?}", report.hints);
        assert_named_owners_zero_other(&report, "Flash K1");
        for area in ["fidelity", "prefix_cache", "lossless_speculation"] {
            let cell = &report.unqualified_work_warnings.iter().find(|w| w.area == area).unwrap().cell;
            for key in [format!("kv={}", dsa.label()), format!("draft-kv={}", draft.label())] {
                assert!(cell.split('/').any(|field| field == key), "missing {key} in {cell}");
            }
        }
    }

    let nano_dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(nano_dir.path(), &nano_params_json());
    let nano = BudgetedPlanInput::open_with_families(nano_dir.path(), crate::FAMILIES).unwrap();
    // Nano MXFP4 uses the shared combined-reply producer. Each phase can
    // independently request compression, including short decode waves.
    for (prefill, decode) in [
        (Some(SparkReplyFormat::Fp8), None),
        (None, Some(SparkReplyFormat::Nvfp4)),
        (Some(SparkReplyFormat::Nvfp4), Some(SparkReplyFormat::Fp8)),
    ] {
        let mut opts = serveable_opts();
        opts.layout.as_mut().unwrap().spark_reply_formats = SparkReplyFormats { prefill, decode };
        let report = nano.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
        assert!(report.native_serving_admitted && report.executable(), "{prefill:?}/{decode:?}: {:?}", report.hints);
        let flash = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
        assert_serving_refused(&flash);
        assert!(flash.hints.iter().any(|h| h.what.contains("Nano MXFP4 package")), "{:?}", flash.hints);
    }

    // Unsupported capabilities must refuse both release and WIP launches.
    let cases: Vec<(&str, Box<dyn FnOnce(&mut PlanOptions)>)> = vec![
        (
            "compressed Spark prefill reply",
            Box::new(|o| {
                o.layout.as_mut().unwrap().spark_reply_formats.prefill = Some(SparkReplyFormat::I8);
            }),
        ),
        (
            "compressed Spark decode reply",
            Box::new(|o| {
                o.layout.as_mut().unwrap().spark_reply_formats.decode = Some(SparkReplyFormat::I6);
            }),
        ),
        (
            "BMS DSA KV i4m",
            Box::new(|o| {
                o.layout.as_mut().unwrap().nemochonk_kv.dsa = GqaRowServingLayout::I4m;
            }),
        ),
    ];

    for budget in [None, Some(768 << 20)] {
        let mut opts = serveable_opts();
        opts.layout.as_mut().unwrap().host_cache_bytes = budget;
        let report = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
        assert!(report.native_serving_admitted && report.executable(), "{:?}", report.hints);
        assert!(report.host_budget_bytes > 0);
        if let Some(bytes) = budget {
            assert_eq!(report.host_budget_bytes, bytes);
        }
    }

    // Decode graphs enabled (`DECODE_GRAPHS=on`) is now uniformly admitted and release-executable.
    let mut graph_opts = serveable_opts();
    graph_opts.layout.as_mut().unwrap().decode_graphs = true;
    let graph_ok = input.plan_with_cpu_limit(&graph_opts, CPU_30S).unwrap();
    assert!(
        graph_ok.sizing_admitted && graph_ok.native_serving_admitted && graph_ok.executable(),
        "Flash 1x RTX + 2 Sparks with decode_graphs=true must be launchable: hints={:?}",
        graph_ok.hints
    );

    // 2x RTX TP2 + 2 Sparks text with HOST_CACHE_BYTES=0 and decode_graphs=true is admitted.
    let mut tp2_opts = serveable_opts();
    tp2_opts.layout.as_mut().unwrap().rtx_bytes = vec![PRO_TOTAL_BYTES; 2];
    tp2_opts.layout.as_mut().unwrap().decode_graphs = true;
    let tp2_ok = input.plan_with_cpu_limit(&tp2_opts, CPU_30S).unwrap();
    assert!(
        tp2_ok.sizing_admitted && tp2_ok.native_serving_admitted && tp2_ok.executable(),
        "Flash 2x RTX + 2 Sparks must be launchable: hints={:?}",
        tp2_ok.hints
    );
    // Out-of-range coordinator GPU counts (0 or >2) still fail closed via shared capability check.
    for bad_gpus in [0usize, 3] {
        assert_eq!(
            recipe::check_serving_capabilities(&recipe::ServingRequest {
                gpus: bad_gpus,
                sparks: 0,
                has_vision: false,
                kv: NemoChonkKvFormats::DEFAULT,
                decode_rows: 64,
                decode_graphs: false,
                spark_replies: Default::default(),
                prefill_waves: 1,
            }),
            Err(recipe::ServingRefusal::SplitDevice { gpus: bad_gpus })
        );
    }

    for (label, mutate) in cases {
        let mut opts = serveable_opts();
        mutate(&mut opts);
        let model = if opts.layout.as_ref().unwrap().spark_reply_formats.can_compress() {
            &nano
        } else {
            &input
        };
        let report = model.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
        assert_serving_refused(&report);
        assert!(
            report
                .hints
                .iter()
                .any(|h| h.what.contains("NemoChonk serving capability refusal")),
            "{label}: expected explicit capability refusal hint, got {:?}",
            report.hints
        );
    }

    use cuteafd_loader_placement::serving_capacity::prefill_waves::{
        prefill_shape, PrefillError, PrefillOverrides,
    };
    let limits = super::prefill_limits();
    assert_eq!(prefill_shape(2, limits, PrefillOverrides::default()).unwrap().waves, 3);
    assert!(matches!(
        prefill_shape(2, limits, PrefillOverrides { waves: Some(4), ..Default::default() }),
        Err(PrefillError::ExecutorCapacity { max_waves: 3, .. })
    ));

    // Direct check_serving_capabilities coverage for >8 Sparks, >3 waves, and decode_rows != 64|128.
    let base = recipe::ServingRequest {
        gpus: 1,
        sparks: 2,
        has_vision: false,
        kv: NemoChonkKvFormats::DEFAULT,
        decode_rows: 64,
        decode_graphs: false,
        spark_replies: SparkReplyFormats::default(),
        prefill_waves: 3,
    };
    assert_eq!(recipe::check_serving_capabilities(&base), Ok(()));
    assert_eq!(
        recipe::check_serving_capabilities(&recipe::ServingRequest { decode_rows: 128, ..base }),
        Ok(())
    );
    for bad_rows in [0u64, 16, 32, 96, 256] {
        assert_eq!(
            recipe::check_serving_capabilities(&recipe::ServingRequest {
                decode_rows: bad_rows,
                ..base
            }),
            Err(recipe::ServingRefusal::UnsupportedDecodeRows { decode_rows: bad_rows })
        );
    }
    assert_eq!(
        recipe::check_serving_capabilities(&recipe::ServingRequest { sparks: 9, ..base }),
        Err(recipe::ServingRefusal::TooManySparks { sparks: 9 })
    );
    assert_eq!(
        recipe::check_serving_capabilities(&recipe::ServingRequest { prefill_waves: 4, ..base }),
        Err(recipe::ServingRefusal::PrefillWaves { waves: 4 })
    );
}

#[test]
fn planner_refuses_unsupported_decode_rows_on_fitting_nano_single_rtx_plan() {
    use cuteafd_core::spark_reply::SparkReplyFormats;
    use cuteafd_loader_plan::plan::PlanError;

    let dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir.path(), &nano_params_json());
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();

    let nano_serveable_opts = |concurrency: u64, decode_rows: u32| {
        let mut opts = plan_options(1, 0, concurrency, decode_rows);
        opts.vision = MediaMode::Off;
        let layout = opts.layout.as_mut().unwrap();
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.spark_reply_formats = SparkReplyFormats::default();
        layout.nemochonk_kv = NemoChonkKvFormats::DEFAULT;
        opts
    };

    // Baseline fitting Nano 1x RTX plans at supported DECODE_ROWS=64 and DECODE_ROWS=128 are launchable.
    for (concurrency, decode_rows) in [(16u64, 64u32), (32, 128)] {
        let ok = input
            .plan_with_cpu_limit(&nano_serveable_opts(concurrency, decode_rows), CPU_30S)
            .unwrap();
        assert!(
            ok.fits && ok.placement_supported && ok.sizing_admitted && ok.native_serving_admitted && ok.executable(),
            "Nano 1x RTX C{concurrency} R{decode_rows} must be launchable: hints={:?}",
            ok.hints
        );
        assert_eq!(ok.decode_rows, decode_rows);
    }

    // Unsupported DECODE_ROWS values (including Review #3383 DECODE_ROWS=32 CONCURRENCY=16) fit
    // sizing on 1x RTX Nano yet MUST fail native serving admission via the shared capability check.
    for (concurrency, decode_rows) in [(16u64, 32u32), (16, 16), (32, 96)] {
        let report = input
            .plan_with_cpu_limit(&nano_serveable_opts(concurrency, decode_rows), CPU_30S)
            .unwrap();
        assert_eq!(report.decode_rows, decode_rows);
        assert!(
            report.sizing_admitted,
            "Nano 1x RTX C{concurrency} R{decode_rows} should fit sizing before capability refusal: hints={:?}",
            report.hints
        );
        assert_serving_refused(&report);
        let expected_fragment = format!("DECODE_ROWS 64 and 128, not {decode_rows}");
        assert!(
            report.hints.iter().any(|h| {
                h.what.contains("NemoChonk serving capability refusal")
                    && h.what.contains(&expected_fragment)
            }),
            "Nano 1x RTX C{concurrency} R{decode_rows}: expected refusal hint containing {expected_fragment:?}, got {:?}",
            report.hints
        );
    }

    // Above compiled capacity (DECODE_ROWS=256) fails closed in shared decode_rows resolution.
    let err = input
        .plan_with_cpu_limit(&nano_serveable_opts(64, 256), CPU_30S)
        .unwrap_err();
    assert!(
        matches!(err, PlanError::UnsupportedDecodeRows { value: 256, capacity: 128, .. }),
        "expected UnsupportedDecodeRows(256, capacity=128), got {err:?}"
    );
}

#[test]
fn unknown_spark_expert_geometry_fails_closed() {
    use cuteafd_loader_placement::plan::format::{
        BlockScale, Encoding, QuantOperand, RowTiling, ScaleDirection, ScaleEncoding,
    };
    use super::spark_package_key;
    use crate::placement::families::nemochonk as recipe;

    let tiny = NemoChonkConfig::from_params(&tiny_params_json()).unwrap();
    let nano = NemoChonkConfig::from_params(&nano_params_json()).unwrap();
    let flash = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
    assert_eq!(spark_package_key(&nano), Some("nemochonk_nano:mxfp4"));
    assert_eq!(spark_package_key(&flash), Some("nemochonk_flash:mxfp4"));
    assert_eq!(spark_package_key(&tiny), None);

    // Mutating Nano intermediate dim breaks exact ExpertGeometry match -> None (no silent fallback!).
    let mut odd = nano.clone();
    odd.moe.expert_hidden_dim = 3072;
    assert_eq!(spark_package_key(&odd), None);

    let tiny_dir = tempfile::tempdir().unwrap();
    write_tiny_nemochonk_snapshot(tiny_dir.path());
    let input = BudgetedPlanInput::open_with_families(tiny_dir.path(), crate::FAMILIES).unwrap();
    let mut opts = plan_options(1, 0, 16, 64);
    opts.vision = MediaMode::Off;
    let refused = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
    assert_serving_refused(&refused);
    assert!(refused.hints.iter().any(|h| h.what.contains("no registered AOT package")));
    let cp = Checkpoint::open(tiny_dir.path()).unwrap();
    let model = NEMOCHONK.open(&cp).unwrap();
    let mxfp4 = QuantOperand {
        encoding: Encoding::E2m1,
        container: "u8".into(),
        logical: vec![512, 256],
        stored: vec![512, 128],
        scale: Some(BlockScale {
            tensor: "weight_scale_inv".into(),
            encoding: ScaleEncoding::Ue8m0,
            direction: ScaleDirection::Multiply,
            rows: RowTiling::Uniform { rows: 1 },
            cols: 32,
            grid: vec![512, 8],
        }),
        global_scale: None,
        input_scale: None,
        companions: vec![],
        expert_scale: None,
    };
    assert!(
        model.experts(&mxfp4).is_none(),
        "unknown NemoChonk geometry must not fabricate a Spark expert contract"
    );
    assert!(
        recipe::spark_rank_widths(&tiny, &[0], 2, 0).is_err(),
        "unknown NemoChonk geometry must fail closed in spark_rank_widths"
    );
}

#[test]
fn rtx_and_mtp_expert_workspaces_charge_separate_scratch_and_output_granularity() {
    use super::header_inventory_for;
    use crate::families::nemochonk::workspace::RtxExpertWorkspace;
    use crate::placement::families::nemochonk as recipe;
    use cuteafd_loader_placement::placement::planner as p;
    use cuteafd_loader_plan::plan::PlanInput;

    let dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir.path(), &flash_params_json());
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let cfg = NemoChonkConfig::from_params(&input.checkpoint().config).unwrap();
    let inv = header_inventory_for(&cfg, &input, CoreNumericsMode::Bf16, true, 2, 2).unwrap();

    // Exact Flash TP2 Fp8MoeTp2::plan(max_rows=2752): scratch=526,264,320 B (tail=178,176 B)
    // and output=8,454,144 B (tail=2,031,616 B). Separate owners charge 2,209,792 B of SM120
    // 2 MiB granularity tail (+2 MiB vs merging into 1x 534,718,464 B owner with 112,640 B tail).
    let settings = recipe::Settings {
        context: p::Context::resolve(262_144, Some(262_144)),
        pool: Some(262_144),
        target: None,
        slots: 8,
        marks: 2,
        decode_rows: 64,
        device_sampling: true,
        prefill: p::PrefillShape { rows: 2752, waves: 3 },
        kv: NemoChonkKvFormats::DEFAULT,
        onboard: p::Pin::Exact(19),
        mtp: true,
        vision: MediaMode::Off,
        vision_replicas: 1,
        vision_peer_ranks: None,
        media_cache_bytes: 0,
        graphs: false,
        host_prefix: None,
        replies: Default::default(),
        weight_limit: None,
        peer_diagnostics: false,
        rtx_expert_workspace: Some(RtxExpertWorkspace {
            scratch: 526_264_320,
            output: 8_454_144,
        }),
        mtp_expert_workspace: Some(RtxExpertWorkspace {
            scratch: 50_000_000,
            output: 196_608,
        }),
        fitq_prefill: Default::default(),
        fitq_decode: Default::default(),
        trellis_scratch: None,
        head_trellis_scratch: None,
        mtp_trellis_scratch: None,
        spark_exl3_workspaces: None,
        partial_expert_cache: None,
        dmabuf_kv: false,
        kv_tier_host: None,
    };
    let budgets = vec![
        recipe::planned_budget(0, PRO_TOTAL_BYTES),
        recipe::planned_budget(1, PRO_TOTAL_BYTES),
        recipe::spark_budget(0, 115u64 << 30),
        recipe::spark_budget(1, 115u64 << 30),
        p::Budget {
            id: "host".into(),
            locations: vec![p::Location::HOST, p::Location::PINNED],
            physical_bytes: 256u64 << 30,
            logical_bytes: 256u64 << 30,
            headroom: 26u64 << 30,
            baseline: p::Baseline::Sampled {
                free: 200u64 << 30,
                phase: p::Phase::Load,
                source: "test".into(),
            },
        },
    ];
    let (solved, _, _) = recipe::solve(&cfg, &inv, &settings, budgets.clone()).unwrap();
    for gpu in 0..2 {
        let scratch = solved
            .facts
            .allocations
            .iter()
            .find(|a| a.id == format!("nemochonk.r{gpu}.experts.19.scratch"))
            .expect("missing trunk expert scratch owner");
        let output = solved
            .facts
            .allocations
            .iter()
            .find(|a| a.id == format!("nemochonk.r{gpu}.experts.19.output"))
            .expect("missing trunk expert output owner");
        assert_eq!(scratch.bytes, 526_264_320);
        assert_eq!(output.bytes, 8_454_144);
        // Both large backings appear individually in SM120 granularity accounting.
        let gran_ids: Vec<&str> = solved
            .facts
            .allocation_granularity
            .iter()
            .flat_map(|g| g.backings.iter().map(|b| b.backing.as_str()))
            .collect();
        assert!(gran_ids.contains(&format!("nemochonk.r{gpu}.experts.19.scratch").as_str()));
        assert!(gran_ids.contains(&format!("nemochonk.r{gpu}.experts.19.output").as_str()));
    }
    assert!(solved.facts.allocations.iter().any(|a| a.id == "nemochonk.mtp.experts.scratch" && a.bytes == 50_000_000));
    assert!(solved.facts.allocations.iter().any(|a| a.id == "nemochonk.mtp.experts.output" && a.bytes == 196_608));

    // Native FITQ uses the same two physical owners, with an FP32 output plane.
    use sha2::{Digest, Sha256};
    use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
    let fitq_dir = tempfile::tempdir().unwrap();
    let cfg = write_fitq2_nemochonk_snapshot_with_sha(
        fitq_dir.path(), &flash_params_json(), &Fitq2FixtureOpts::default(),
        &|bytes| format!("{:x}", Sha256::digest(bytes)),
    );
    let view = CheckpointView::select(fitq_dir.path(), CoreView::Original).unwrap();
    let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
    let inv = super::header_inventory(&cfg, &input, true, 2, 2).unwrap();
    assert!(inv.routed_backend.is_exl3() && inv.mtp_expert_backend.is_exl3());
    let mut settings = settings;
    let output = 2752 * cfg.moe.expert_latent_dim as u64 * 4;
    let mtp_output = 64 * cfg.moe.expert_latent_dim as u64 * 4;
    settings.rtx_expert_workspace.as_mut().unwrap().output = output;
    settings.mtp_expert_workspace.as_mut().unwrap().output = mtp_output;
    let (fitq, _, _) = recipe::solve(&cfg, &inv, &settings, budgets).unwrap();
    for (prefix, scratch, out) in [
        ("nemochonk.r0.experts.19", 526_264_320, output),
        ("nemochonk.r1.experts.19", 526_264_320, output),
        ("nemochonk.mtp.experts", 50_000_000, mtp_output),
    ] {
        let owners: Vec<_> = fitq.facts.allocations.iter()
            .filter(|a| a.id == format!("{prefix}.workspace")).collect();
        assert!(owners.is_empty());
        for (suffix, bytes) in [("scratch", scratch), ("output", out)] {
            let id = format!("{prefix}.{suffix}");
            let alloc = fitq.facts.allocations.iter().find(|a| a.id == id).unwrap();
            assert_eq!(alloc.bytes, bytes);
            if bytes > 1 << 20 {
                let backing = fitq.facts.allocation_granularity.iter()
                    .flat_map(|g| &g.backings).find(|b| b.backing == id).unwrap();
                assert_eq!(backing.requests, [bytes]);
            }
        }
    }

}

#[test]
fn pixtral_vision_places_spark_first_on_flash_and_rtx_on_nano_with_zero_other_bytes() {
    use cuteafd_core::spark_reply::SparkReplyFormats;
    use cuteafd_loader_io::media::vision_contracts::pixtral;
    use cuteafd_loader_plan::plan::encoder::EncoderKind;

    let nano_dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(nano_dir.path(), &nano_params_json());
    let nano_input = BudgetedPlanInput::open_with_families(nano_dir.path(), crate::FAMILIES).unwrap();
    let nano_contract = pixtral::NemoChonkPixtralContract::from_params(&nano_params_json()).unwrap();

    let mut nano_opts = plan_options(1, 0, 16, 64);
    nano_opts.vision = MediaMode::Auto;
    {
        let layout = nano_opts.layout.as_mut().unwrap();
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.spark_reply_formats = SparkReplyFormats::default();
        layout.nemochonk_kv = NemoChonkKvFormats::DEFAULT;
    }
    let nano_report = nano_input.plan_with_cpu_limit(&nano_opts, CPU_30S).unwrap();
    assert!(
        nano_report.fits && nano_report.native_serving_admitted && nano_report.executable(),
        "Nano 1xRTX VISION=auto must be launchable: hints={:?}",
        nano_report.hints
    );
    assert_eq!(nano_report.max_image_tokens, Some(3080));
    let nano_enc = nano_report.encoder.as_ref().expect("Nano encoder placed");
    assert_eq!(nano_enc.kind, EncoderKind::Rtx { gpu: 0 });
    assert_eq!(nano_enc.weights, nano_contract.resident_weight_bytes());
    assert_eq!(nano_enc.scratch, pixtral::scratch_bytes(3025, 3072).unwrap());
    for dev in &nano_report.memory_layout.as_ref().unwrap().devices {
        assert!(
            dev.items.iter().all(|i| !i.group.is_empty() && i.group != "other"),
            "Nano device {} has unnamed/other item: {:?}",
            dev.name(),
            dev.items
        );
    }

    // Explicit VISION=off removes the vision arena and scratch cleanly.
    let mut nano_off = nano_opts.clone();
    nano_off.vision = MediaMode::Off;
    let nano_off_report = nano_input.plan_with_cpu_limit(&nano_off, CPU_30S).unwrap();
    assert!(nano_off_report.encoder.is_none());
    assert!(nano_off_report.native_serving_admitted);

    // Flash 1xRTX + 2 Sparks: VISION=auto places Pixtral 30L on Spark 0 first!
    let flash_dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(flash_dir.path(), &flash_params_json());
    let flash_input = BudgetedPlanInput::open_with_families(flash_dir.path(), crate::FAMILIES).unwrap();
    let flash_contract = pixtral::NemoChonkPixtralContract::from_params(&flash_params_json()).unwrap();

    let mut flash_opts = plan_options(1, 2, 16, 64);
    flash_opts.vision = MediaMode::Auto;
    {
        let layout = flash_opts.layout.as_mut().unwrap();
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.spark_reply_formats = SparkReplyFormats::default();
        layout.nemochonk_kv = NemoChonkKvFormats::DEFAULT;
    }
    let flash_report = flash_input.plan_with_cpu_limit(&flash_opts, CPU_30S).unwrap();
    assert!(
        flash_report.fits && flash_report.native_serving_admitted && flash_report.executable(),
        "Flash 1xRTX+2Sparks VISION=auto must be launchable: hints={:?}",
        flash_report.hints
    );
    assert_eq!(flash_report.max_image_tokens, Some(3080));
    let flash_enc = flash_report.encoder.as_ref().expect("Flash encoder placed");
    assert_eq!(flash_enc.kind, EncoderKind::Spark { rank: 0 });
    assert_eq!(flash_enc.weights, flash_contract.resident_weight_bytes());
    assert_eq!(flash_enc.scratch, pixtral::scratch_bytes(3025, 5632).unwrap());
    for dev in &flash_report.memory_layout.as_ref().unwrap().devices {
        assert!(
            dev.items.iter().all(|i| !i.group.is_empty() && i.group != "other"),
            "Flash device {} has unnamed/other item: {:?}",
            dev.name(),
            dev.items
        );
    }

    // Flash explicit VISION=rtx:0 overrides Spark-first and places Pixtral on GPU 0.
    let mut flash_rtx = flash_opts.clone();
    flash_rtx.vision = MediaMode::Rtx(Some(0));
    let flash_rtx_report = flash_input.plan_with_cpu_limit(&flash_rtx, CPU_30S).unwrap();
    assert!(flash_rtx_report.fits && flash_rtx_report.native_serving_admitted);
    assert_eq!(
        flash_rtx_report.encoder.as_ref().unwrap().kind,
        EncoderKind::Rtx { gpu: 0 }
    );
}

#[test]
fn spark_vision_replica_charges_sm121_blas_on_tight_budget_and_deduplicates_per_worker() {
    use cuteafd_loader_placement::placement::{
        self,
        planner::{self as p, Device, Domain, Location, Phase, Refusal},
    };
    use cuteafd_loader_plan::plan::{encoder::EncoderKind, PlanInput};
    use crate::placement::families::nemochonk as recipe;
    use super::header_inventory_for;

    const SM121_HANDLE: u64 = 67_508_224;
    const SM121_FIRST_USE: u64 = 158_674_944;
    const SM121_BLAS_TOTAL: u64 = SM121_HANDLE + SM121_FIRST_USE;

    let dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir.path(), &flash_params_json());
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let flash = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
    let inv = header_inventory_for(&flash, &input, CoreNumericsMode::Bf16, true, 1, 2).unwrap();
    let vision_inv = inv.vision.as_ref().expect("Flash has bundled Pixtral vision");
    let vision_bytes = vision_inv.arena.bytes() as u64 + vision_inv.scratch;
    let vision_page_tables =
        cuteafd_core::memory_layout::DriverPageTableModel::Sm121Arena.bytes(vision_inv.arena.bytes() as u64)
            + cuteafd_core::memory_layout::DriverPageTableModel::Sm121Arena.bytes(vision_inv.scratch);

    let make_settings = |vision: MediaMode, replicas: usize| recipe::Settings {
        context: p::Context::resolve(262_144, Some(262_144)),
        pool: Some(262_144),
        target: None,
        slots: 16,
        marks: 2,
        decode_rows: 64,
        device_sampling: true,
        prefill: p::PrefillShape { rows: 2752, waves: 3 },
        kv: NemoChonkKvFormats::DEFAULT,
        onboard: p::Pin::Exact(8),
        mtp: true,
        vision,
        vision_replicas: replicas,
        vision_peer_ranks: None,
        media_cache_bytes: 0,
        graphs: false,
        host_prefix: None,
        replies: Default::default(),
        weight_limit: None,
        peer_diagnostics: false,
        rtx_expert_workspace: None,
        mtp_expert_workspace: None,
        fitq_prefill: Default::default(),
        fitq_decode: Default::default(),
        trellis_scratch: None,
        head_trellis_scratch: None,
        mtp_trellis_scratch: None,
        spark_exl3_workspaces: None,
        partial_expert_cache: None,
        dmabuf_kv: false,
        kv_tier_host: None,
    };
    let make_budgets = |spark0_bytes: u64, spark1_bytes: u64| {
        vec![
            recipe::planned_budget(0, PRO_TOTAL_BYTES),
            recipe::spark_budget(0, spark0_bytes),
            recipe::spark_budget(1, spark1_bytes),
            p::Budget {
                id: "host".into(),
                locations: vec![Location::HOST, Location::PINNED],
                physical_bytes: 256u64 << 30,
                logical_bytes: 256u64 << 30,
                headroom: 26u64 << 30,
                baseline: p::Baseline::Sampled {
                    free: 200u64 << 30,
                    phase: Phase::Load,
                    source: "test".into(),
                },
            },
        ]
    };

    // Baseline VISION=off peak occupancy on spark0 (fixed onboard=8).
    let (base_plan, _, _) =
        recipe::solve(&flash, &inv, &make_settings(MediaMode::Off, 1), make_budgets(115 << 30, 115 << 30))
            .unwrap();
    let spark0_base = base_plan
        .phases
        .iter()
        .filter(|ph| ph.budget == "spark0")
        .map(|ph| ph.owned + ph.opaque)
        .max()
        .unwrap();
    let headroom = placement::reserve::spark();
    let exact_with_blas = spark0_base + headroom + vision_bytes + vision_page_tables + SM121_BLAS_TOTAL;

    // 1. Tight budget: fits weights + scratch + page tables + 226,183,167 B (1 byte short of SM121 BLAS) -> REFUSED!
    let refused = recipe::solve(
        &flash,
        &inv,
        &make_settings(MediaMode::Spark(Some(0)), 1),
        make_budgets(exact_with_blas - 1, 115 << 30),
    )
    .unwrap_err();
    assert!(
        matches!(refused, Refusal::Capacity { ref budget, .. } if budget == "spark0"),
        "expected spark0 capacity refusal 1 B below SM121 BLAS headroom, got {refused:?}"
    );
    // Under VISION=auto, spark0 cannot fit BLAS so the solver skips spark0 and places on spark1.
    let (_, _, auto_enc) = recipe::solve(
        &flash,
        &inv,
        &make_settings(MediaMode::Auto, 1),
        make_budgets(exact_with_blas - 1, 115 << 30),
    )
    .unwrap();
    assert_eq!(auto_enc.unwrap().kind, EncoderKind::Spark { rank: 1 });

    // 2. Exact SM121 BLAS + Sm121Arena page-table headroom -> ADMITTED on spark0, with handle + first-use charged once per worker!
    let (admitted, _, enc0) = recipe::solve(
        &flash,
        &inv,
        &make_settings(MediaMode::Spark(Some(0)), 1),
        make_budgets(exact_with_blas, 115 << 30),
    )
    .unwrap();
    assert_eq!(enc0.unwrap().kind, EncoderKind::Spark { rank: 0 });
    let spark0_peak = admitted
        .phases
        .iter()
        .filter(|ph| ph.budget == "spark0")
        .map(|ph| ph.owned + ph.opaque)
        .max()
        .unwrap();
    assert_eq!(spark0_peak, spark0_base + vision_bytes + vision_page_tables + SM121_BLAS_TOTAL);

    let spark0_loc = Location { device: Device::Spark(0), domain: Domain::Managed };
    let spark0_vision_dpt: u64 = admitted
        .facts
        .driver_page_tables
        .iter()
        .filter(|row| row.location == spark0_loc && row.backing.starts_with(vision_inv.arena.id()))
        .map(|row| row.bytes())
        .sum();
    assert_eq!(spark0_vision_dpt, vision_page_tables);
    let spark0_ready_handles: Vec<_> = admitted
        .facts
        .allowances
        .iter()
        .filter(|a| {
            a.location == spark0_loc
                && a.lifetime.first == Phase::Ready
                && a.source.starts_with(p::serving::CUBLAS_HANDLE_OWNER)
        })
        .collect();
    let spark0_ready_init: Vec<_> = admitted
        .facts
        .allowances
        .iter()
        .filter(|a| {
            a.location == spark0_loc
                && a.lifetime.first == Phase::Ready
                && a.source.starts_with("cuBLAS first use")
        })
        .collect();
    assert_eq!(spark0_ready_handles.len(), 1);
    assert_eq!(spark0_ready_handles[0].bytes, SM121_HANDLE);
    assert_eq!(spark0_ready_init.len(), 1);
    assert_eq!(spark0_ready_init[0].bytes, SM121_FIRST_USE);

    // 3. 2 replicas charge SM121 handle + first-use on BOTH spark0 and spark1, deduplicated per worker.
    let (two_rep, _, enc2) = recipe::solve(
        &flash,
        &inv,
        &make_settings(MediaMode::Spark(Some(0)), 2),
        make_budgets(115 << 30, 115 << 30),
    )
    .unwrap();
    assert_eq!(enc2.unwrap().spark_ranks(), vec![0, 1]);
    for rank in [0u8, 1u8] {
        let loc = Location { device: Device::Spark(rank), domain: Domain::Managed };
        let h_count = two_rep
            .facts
            .allowances
            .iter()
            .filter(|a| {
                a.location == loc
                    && a.lifetime.first == Phase::Ready
                    && a.source.starts_with(p::serving::CUBLAS_HANDLE_OWNER)
                    && a.bytes == SM121_HANDLE
            })
            .count();
        let i_count = two_rep
            .facts
            .allowances
            .iter()
            .filter(|a| {
                a.location == loc
                    && a.lifetime.first == Phase::Ready
                    && a.source.starts_with("cuBLAS first use")
                    && a.bytes == SM121_FIRST_USE
            })
            .count();
        assert_eq!((h_count, i_count), (1, 1), "spark{rank} must carry deduplicated SM121 BLAS");
    }
}

#[test]
fn pinned_vision_peer_ranks_constrain_3_spark_solve_and_refuse_drift() {
    use cuteafd_loader_placement::placement::{
        self,
        planner::{self as p, Device, Domain, Location, Phase, Refusal},
    };
    use cuteafd_loader_plan::plan::PlanInput;
    use crate::placement::families::nemochonk as recipe;
    use super::header_inventory_for;

    let dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir.path(), &flash_params_json());
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let flash = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
    let inv = header_inventory_for(&flash, &input, CoreNumericsMode::Bf16, true, 1, 3).unwrap();
    let vision_inv = inv.vision.as_ref().expect("Flash has bundled Pixtral vision");
    let vision_bytes = vision_inv.arena.bytes() as u64 + vision_inv.scratch;
    let vision_page_tables =
        cuteafd_core::memory_layout::DriverPageTableModel::Sm121Arena.bytes(vision_inv.arena.bytes() as u64)
            + cuteafd_core::memory_layout::DriverPageTableModel::Sm121Arena.bytes(vision_inv.scratch);
    let sm121_blas = 67_508_224u64 + 158_674_944u64;

    let make_settings = |pinned: Option<Vec<usize>>| recipe::Settings {
        context: p::Context::resolve(262_144, Some(262_144)),
        pool: Some(262_144),
        target: None,
        slots: 16,
        marks: 2,
        decode_rows: 64,
        device_sampling: true,
        prefill: p::PrefillShape { rows: 2752, waves: 3 },
        kv: NemoChonkKvFormats::DEFAULT,
        onboard: p::Pin::Exact(8),
        mtp: true,
        vision: MediaMode::Spark(Some(0)),
        vision_replicas: 2,
        vision_peer_ranks: pinned,
        media_cache_bytes: 0,
        graphs: false,
        host_prefix: None,
        replies: Default::default(),
        weight_limit: None,
        peer_diagnostics: false,
        rtx_expert_workspace: None,
        mtp_expert_workspace: None,
        fitq_prefill: Default::default(),
        fitq_decode: Default::default(),
        trellis_scratch: None,
        head_trellis_scratch: None,
        mtp_trellis_scratch: None,
        spark_exl3_workspaces: None,
        partial_expert_cache: None,
        dmabuf_kv: false,
        kv_tier_host: None,
    };
    let make_budgets = |s0: u64, s1: u64, s2: u64| {
        vec![
            recipe::planned_budget(0, PRO_TOTAL_BYTES),
            recipe::spark_budget(0, s0),
            recipe::spark_budget(1, s1),
            recipe::spark_budget(2, s2),
            p::Budget {
                id: "host".into(),
                locations: vec![Location::HOST, Location::PINNED],
                physical_bytes: 256u64 << 30,
                logical_bytes: 256u64 << 30,
                headroom: 26u64 << 30,
                baseline: p::Baseline::Sampled {
                    free: 200u64 << 30,
                    phase: Phase::Load,
                    source: "test".into(),
                },
            },
        ]
    };

    // With spark2 having MORE free memory than spark1, an unconstrained solve chooses [0, 2].
    let (_, _, free_enc) = recipe::solve(
        &flash,
        &inv,
        &make_settings(None),
        make_budgets(115 << 30, 100 << 30, 118 << 30),
    )
    .unwrap();
    assert_eq!(free_enc.unwrap().spark_ranks(), vec![0, 2]);

    // Constraining --vision-peer-ranks [0, 1] forces [0, 1] and charges spark1 (NOT spark2).
    let (pinned_plan, _, pinned_enc) = recipe::solve(
        &flash,
        &inv,
        &make_settings(Some(vec![0, 1])),
        make_budgets(115 << 30, 100 << 30, 118 << 30),
    )
    .unwrap();
    assert_eq!(pinned_enc.unwrap().spark_ranks(), vec![0, 1]);
    let spark1_loc = Location { device: Device::Spark(1), domain: Domain::Managed };
    let spark2_loc = Location { device: Device::Spark(2), domain: Domain::Managed };
    assert!(pinned_plan.facts.allocations.iter().any(|a| a.location == spark1_loc && a.group == "vision scratch"));
    assert!(!pinned_plan.facts.allocations.iter().any(|a| a.location == spark2_loc && a.group == "vision scratch"));
    assert!(!pinned_plan.facts.allowances.iter().any(|a| a.location == spark2_loc && a.source.starts_with(p::serving::CUBLAS_HANDLE_OWNER)));

    // If spark1 lacks vision+BLAS headroom while spark2 has plenty, pinned [0, 1] MUST refuse
    // instead of silently shifting to [0, 2]!
    let mut off_settings = make_settings(None);
    off_settings.vision = MediaMode::Off;
    off_settings.vision_replicas = 1;
    let (base_plan, _, _) =
        recipe::solve(&flash, &inv, &off_settings, make_budgets(115 << 30, 115 << 30, 118 << 30)).unwrap();
    let spark1_base = base_plan
        .phases
        .iter()
        .filter(|ph| ph.budget == "spark1")
        .map(|ph| ph.owned + ph.opaque)
        .max()
        .unwrap();
    let tight_s1 = spark1_base + placement::reserve::spark() + vision_bytes + vision_page_tables + sm121_blas - 1;
    let err = recipe::solve(
        &flash,
        &inv,
        &make_settings(Some(vec![0, 1])),
        make_budgets(115 << 30, tight_s1, 118 << 30),
    )
    .unwrap_err();
    assert!(
        matches!(err, Refusal::Capacity { ref budget, .. } if budget == "spark1"),
        "pinned [0, 1] must fail closed on spark1 rather than drifting to [0, 2]: got {err:?}"
    );
}

#[test]
fn vision_auto_replicas_falls_back_to_single_rtx_and_explicit_rtx_replicas_refuses() {
    use cuteafd_core::spark_reply::SparkReplyFormats;
    use cuteafd_loader_plan::plan::encoder::EncoderKind;

    let nano_dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(nano_dir.path(), &nano_params_json());
    let nano_input = BudgetedPlanInput::open_with_families(nano_dir.path(), crate::FAMILIES).unwrap();

    // Finding #3: Nano 1xRTX / 0 Sparks with VISION=auto + VISION_REPLICAS=2 falls back cleanly
    // to a single local RTX replica (launcher normalizes --vision-replicas 2 -> 1).
    let mut auto_rep2 = plan_options(1, 0, 16, 64);
    auto_rep2.vision = MediaMode::Auto;
    {
        let layout = auto_rep2.layout.as_mut().unwrap();
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.spark_reply_formats = SparkReplyFormats::default();
        layout.nemochonk_kv = NemoChonkKvFormats::DEFAULT;
        layout.vision_replicas = 2;
    }
    let report = nano_input.plan_with_cpu_limit(&auto_rep2, CPU_30S).unwrap();
    assert!(
        report.fits && report.native_serving_admitted && report.executable(),
        "Nano VISION=auto VISION_REPLICAS=2 must fall back to rtx:0 cleanly: hints={:?}",
        report.hints
    );
    let enc = report.encoder.as_ref().expect("Nano RTX fallback encoder");
    assert_eq!(enc.kind, EncoderKind::Rtx { gpu: 0 });
    assert!(enc.replicas.is_empty());

    // Explicit VISION=rtx:0 + VISION_REPLICAS=2 is rejected at planning time (matching options.rs).
    let mut rtx_rep2 = auto_rep2.clone();
    rtx_rep2.vision = MediaMode::Rtx(Some(0));
    let refused = nano_input.plan_with_cpu_limit(&rtx_rep2, CPU_30S).unwrap();
    assert!(!refused.fits || !refused.placement_supported);
    assert!(
        refused.hints.iter().any(|h| h.what.contains("single coordinator replica")),
        "expected explicit VISION=rtx:0 VISION_REPLICAS=2 refusal, got {:?}",
        refused.hints
    );
}

#[test]
fn pixtral_420px_and_1536px_planner_matches_contract_merged_edge() {
    use cuteafd_core::spark_reply::SparkReplyFormats;
    use cuteafd_loader_io::media::vision_contracts::pixtral;

    // 420px Nano: merged_edge=15, max_merged=225, span=240.
    let mut p420 = nano_params_json();
    p420["vision_encoder"]["image_size"] = json!(420);
    p420["vision_encoder"]["max_image_size"] = json!(420);
    let cfg420 = NemoChonkConfig::from_params(&p420).unwrap();
    let contract420 = pixtral::NemoChonkPixtralContract::from_params(&p420).unwrap();
    assert_eq!(cfg420.vision.as_ref().unwrap().merged_edge(), contract420.merged_edge());
    assert_eq!(cfg420.vision.as_ref().unwrap().max_merged_tokens(), 225);

    let dir420 = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir420.path(), &p420);
    let input420 = BudgetedPlanInput::open_with_families(dir420.path(), crate::FAMILIES).unwrap();
    let mut opts420 = plan_options(1, 0, 16, 64);
    opts420.vision = MediaMode::Auto;
    {
        let layout = opts420.layout.as_mut().unwrap();
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.spark_reply_formats = SparkReplyFormats::default();
        layout.nemochonk_kv = NemoChonkKvFormats::DEFAULT;
    }
    let r420 = input420.plan_with_cpu_limit(&opts420, CPU_30S).unwrap();
    assert!(r420.fits && r420.native_serving_admitted, "hints={:?}", r420.hints);
    assert_eq!(r420.max_image_tokens, Some(240));
    assert_eq!(r420.encoder.as_ref().unwrap().scratch, pixtral::scratch_bytes(225, 3072).unwrap());

    // 1536px Flash: ceil(1536/28)=55 (NOT floor 54!), max_merged=3025, span=3080.
    let mut p1536 = flash_params_json();
    p1536["vision_encoder"]["image_size"] = json!(1536);
    p1536["vision_encoder"]["max_image_size"] = json!(1536);
    let cfg1536 = NemoChonkConfig::from_params(&p1536).unwrap();
    let contract1536 = pixtral::NemoChonkPixtralContract::from_params(&p1536).unwrap();
    assert_eq!(cfg1536.vision.as_ref().unwrap().merged_edge(), 55);
    assert_eq!(cfg1536.vision.as_ref().unwrap().merged_edge(), contract1536.merged_edge());
    assert_eq!(cfg1536.vision.as_ref().unwrap().max_merged_tokens(), 3025);

    let dir1536 = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir1536.path(), &p1536);
    let input1536 = BudgetedPlanInput::open_with_families(dir1536.path(), crate::FAMILIES).unwrap();
    let mut opts1536 = plan_options(1, 2, 16, 64);
    opts1536.vision = MediaMode::Auto;
    {
        let layout = opts1536.layout.as_mut().unwrap();
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.spark_reply_formats = SparkReplyFormats::default();
        layout.nemochonk_kv = NemoChonkKvFormats::DEFAULT;
    }
    let r1536 = input1536.plan_with_cpu_limit(&opts1536, CPU_30S).unwrap();
    assert!(r1536.fits && r1536.native_serving_admitted, "hints={:?}", r1536.hints);
    assert_eq!(r1536.max_image_tokens, Some(3080));
    assert_eq!(r1536.encoder.as_ref().unwrap().scratch, pixtral::scratch_bytes(3025, 5632).unwrap());
}

/// NemoChonk MC MUL1 K2 routed experts with hybrid original/FP8 MXFP4 MTP experts,
/// compact EXL3 MTP experts, and optional `reply_ref` sidecar.
#[cfg(any(test, feature = "test-support"))]
pub fn write_mc_mul1_snapshot_with_sha(
    dir: &Path,
    base_params: &Value,
    reply_ref_layers: Option<&[usize]>,
    sha256_hex: &dyn Fn(&[u8]) -> String,
) -> NemoChonkConfig {
    write_mc_mul1_snapshot_with_mtp_linear(
        dir,
        base_params,
        reply_ref_layers,
        sha256_hex,
        crate::families::nemochonk::core::MtpLinear::Bf16,
    )
}

/// [`write_mc_mul1_snapshot_with_sha`] with the MTP envelope `mtp_linear` in a chosen form: plain
/// BF16 (every package before #1079) or on the core keep-list (trellis in the compact views).
#[cfg(any(test, feature = "test-support"))]
pub fn write_mc_mul1_snapshot_with_mtp_linear(
    dir: &Path,
    base_params: &Value,
    reply_ref_layers: Option<&[usize]>,
    sha256_hex: &dyn Fn(&[u8]) -> String,
    mtp_linear: crate::families::nemochonk::core::MtpLinear,
) -> NemoChonkConfig {
    write_mc_mul1_snapshot_with_widths(dir, base_params, reply_ref_layers, sha256_hex, mtp_linear, &[2])
}

/// Distribute the requested routed widths across the experts of each trunk layer.
#[cfg(any(test, feature = "test-support"))]
pub fn write_mc_mul1_snapshot_with_widths(
    dir: &Path,
    base_params: &Value,
    reply_ref_layers: Option<&[usize]>,
    sha256_hex: &dyn Fn(&[u8]) -> String,
    mtp_linear: crate::families::nemochonk::core::MtpLinear,
    widths: &[usize],
) -> NemoChonkConfig {
    use std::collections::{BTreeMap, BTreeSet};
    use cuteafd_loader_placement::plan::testing::{exl3_manifest, exl3_mul1};
    let storage_entry = |stem: &str, bits: usize, k: usize, n: usize| {
        exl3_manifest(&json!({"codebook": "mul1"}), &[(stem.to_owned(), bits, k, n)])
            ["tensor_storage"][stem].take()
    };
    use cuteafd_loader_placement::plan::checkpoint::mc::{
        MC_MANIFEST, REPLY_REF_FILE, REPLY_REF_METHOD, REPLY_REF_SCHEMA,
    };
    use crate::families::nemochonk::core as nemochonk_core;


    let mut params = base_params.clone();
    params.as_object_mut().unwrap().remove("quantization");
    params.as_object_mut().unwrap().remove("converted");
    let cfg = NemoChonkConfig::from_params(&params).unwrap();
    std::fs::create_dir_all(dir).unwrap();

    let keep_list = nemochonk_core::expected(&cfg, cfg.mtp.is_some().then_some(mtp_linear));
    let keep_names: BTreeSet<String> = keep_list.keys().cloned().collect();

    let mut shared_tensors: Vec<Tensor> = Vec::new();
    let mut shared_storage = serde_json::Map::new();
    let mut original_mtp_experts: Vec<Tensor> = Vec::new();
    for tensor in tensors_for_config(&cfg) {
        let name = &tensor.0;
        if keep_names.contains(name) {
            continue;
        }
        if name.starts_with("layers.") && name.contains(".experts.") {
            continue;
        }
        if name.starts_with("mtp_layers.0.experts.") {
            original_mtp_experts.push(tensor);
            continue;
        }
        shared_tensors.push(tensor);
    }

    let moe = &cfg.moe;
    for &b in &cfg.moe_blocks() {
        let sub = cfg.blocks[b].mixer_sublayer;
        for e in 0..moe.num_experts {
            let bits_key = widths[e % widths.len()];
            let w1 = format!("layers.{sub}.experts.{e}.w1");
            shared_tensors.extend(exl3_mul1(
                &w1,
                moe.expert_hidden_dim,
                moe.expert_latent_dim,
                bits_key,
            ));
            shared_storage.insert(
                w1.clone(),
                storage_entry(&w1, bits_key, moe.expert_latent_dim, moe.expert_hidden_dim),
            );
            let w2 = format!("layers.{sub}.experts.{e}.w2");
            shared_tensors.extend(exl3_mul1(
                &w2,
                moe.expert_latent_dim,
                moe.expert_hidden_dim,
                bits_key,
            ));
            shared_storage.insert(
                w2.clone(),
                storage_entry(&w2, bits_key, moe.expert_hidden_dim, moe.expert_latent_dim),
            );
        }
    }

    let shared_shard = "shared-experts.safetensors";
    write_safetensors(&dir.join(shared_shard), &shared_tensors);
    let shared_names: BTreeSet<&str> = shared_tensors.iter().map(|t| t.0.as_str()).collect();
    let mut shared_buf = Vec::new();
    for name in &shared_names {
        shared_buf.extend_from_slice(format!("{name}\0{shared_shard}\n").as_bytes());
    }
    let shared_digest = sha256_hex(&shared_buf);

    let mut compact_mtp_experts: Vec<Tensor> = Vec::new();
    let mut compact_mtp_storage = serde_json::Map::new();
    if cfg.mtp.as_ref().is_some_and(|m| m.is_moe) {
        for e in 0..moe.num_experts {
            let bits_key = 2;
            let w1 = format!("mtp_layers.0.experts.{e}.w1");
            compact_mtp_experts.extend(exl3_mul1(
                &w1,
                moe.expert_hidden_dim,
                moe.expert_latent_dim,
                bits_key,
            ));
            compact_mtp_storage.insert(
                w1.clone(),
                storage_entry(&w1, bits_key, moe.expert_latent_dim, moe.expert_hidden_dim),
            );
            let w2 = format!("mtp_layers.0.experts.{e}.w2");
            compact_mtp_experts.extend(exl3_mul1(
                &w2,
                moe.expert_latent_dim,
                moe.expert_hidden_dim,
                bits_key,
            ));
            compact_mtp_storage.insert(
                w2.clone(),
                storage_entry(&w2, bits_key, moe.expert_hidden_dim, moe.expert_latent_dim),
            );
        }
        write_safetensors(&dir.join("compact-mtp-experts.safetensors"), &compact_mtp_experts);
    }

    let mut variants = Vec::new();
    for (view, core_bits, core_key, suffix) in [
        ("original", 16usize, 0usize, ""),
        ("k8-compact", 8usize, 8usize, ".k8"),
        ("k6-compact", 6usize, 6, ".k6"),
    ] {
        let index_name = format!("model{suffix}.safetensors.index.json");
        let config_name = format!("config{suffix}.json");
        let quant_name = format!("quantize_config{suffix}.json");
        let core_shard = format!("core{suffix}.safetensors");

        let mut core_tensors: Vec<Tensor> = Vec::new();
        let mut core_names: Vec<String> = Vec::new();
        let mut storage = shared_storage.clone();
        let mut weight_map: BTreeMap<String, String> = shared_names
            .iter()
            .map(|&n| (n.to_owned(), shared_shard.to_owned()))
            .collect();

        if core_bits == 16 {
            for (name, shape) in &keep_list {
                core_tensors.push(t(name.clone(), "BF16", shape));
                core_names.push(name.clone());
                weight_map.insert(name.clone(), core_shard.clone());
            }
            for mtp_t in &original_mtp_experts {
                core_names.push(mtp_t.0.clone());
                weight_map.insert(mtp_t.0.clone(), core_shard.clone());
                core_tensors.push(mtp_t.clone());
            }
        } else {
            for (name, shape) in &keep_list {
                let stem = name.strip_suffix(".weight").unwrap();
                for tensor in exl3_mul1(stem, shape[0], shape[1], core_key) {
                    core_names.push(tensor.0.clone());
                    weight_map.insert(tensor.0.clone(), core_shard.clone());
                    core_tensors.push(tensor);
                }
                storage.insert(
                    stem.to_owned(),
                    storage_entry(stem, core_key, shape[1], shape[0]),
                );
            }
            for mtp_t in &compact_mtp_experts {
                core_names.push(mtp_t.0.clone());
                weight_map.insert(mtp_t.0.clone(), "compact-mtp-experts.safetensors".into());
            }
            storage.extend(compact_mtp_storage.clone());
        }

        write_safetensors(&dir.join(&core_shard), &core_tensors);
        let mut qcfg = json!({
            "quant_method": "exl3",
            "format": "exl3",
            "checkpoint_format": "exl3",
            "method": "exl3",
            "codebook": "mul1",
            "bits": 2,
            "desc_act": false,
            "group_size": -1,
            "out_scales": "auto",
            "pack_dtype": "int32",
            "per_module_metadata": format!("{quant_name}:tensor_storage")
        });
        if core_bits != 16 {
            qcfg["core_bits"] = json!(core_bits);
            qcfg["head_bits"] = json!(core_bits);
            qcfg["mtp_bits"] = json!(core_bits);
        }
        let mut view_cfg = params.clone();
        view_cfg["quantization_config"] = qcfg.clone();
        view_cfg["transformers_weights"] = json!(index_name);
        let mut quant_doc = qcfg.clone();
        quant_doc["tensor_storage"] = Value::Object(storage);

        let mut hashes = BTreeMap::new();
        for (fname, doc) in [
            (&config_name, view_cfg),
            (&quant_name, quant_doc),
            (&index_name, json!({ "weight_map": weight_map })),
        ] {
            let bytes = serde_json::to_vec(&doc).unwrap();
            hashes.insert(fname.clone(), sha256_hex(&bytes));
            std::fs::write(dir.join(fname), bytes).unwrap();
        }
        core_names.sort();
        let mut vbuf = Vec::new();
        vbuf.extend_from_slice(format!("cuteafd-mc-view-v1\0{view}\0{shared_digest}\0").as_bytes());
        for (fname, digest) in &hashes {
            vbuf.extend_from_slice(format!("{fname}\0{digest}\n").as_bytes());
        }
        variants.push(json!({
            "name": view,
            "index": index_name,
            "config": config_name,
            "quantize": quant_name,
            "core_bits": core_bits,
            "core_tensors": core_names,
            "metadata_sha256": hashes,
            "fingerprint": sha256_hex(&vbuf),
        }));
    }

    let mut mc_doc = json!({
        "schema": "cuteafd-mc-v1",
        "exl3_codebook": {"name": "mul1", "multiplier": 0x83DC_D12Du64},
        "source": {
            "repo": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
            "revision": "418b84aa0a1f4c912fe220f544f515a44b259389"
        },
        "original_core_dtype": "BF16",
        "shared_inventory_sha256": shared_digest,
        "variants": variants,
    });

    if let Some(layers) = reply_ref_layers {
        let mut sidecar = Vec::with_capacity(layers.len() * 2);
        for &layer in layers {
            let (mean_name, rows_name) =
                cuteafd_loader_placement::plan::checkpoint::mc::ReplyRef::tensor_names(layer);
            sidecar.push(t(mean_name, "F32", &[moe.num_experts, moe.expert_hidden_dim]));
            sidecar.push(t(rows_name, "I32", &[moe.num_experts]));
        }
        let sidecar_path = dir.join(REPLY_REF_FILE);
        write_safetensors(&sidecar_path, &sidecar);
        let sidecar_bytes = std::fs::read(&sidecar_path).unwrap();
        let sidecar_sha = sha256_hex(&sidecar_bytes);
        mc_doc["reply_ref"] = json!({
            "schema": REPLY_REF_SCHEMA,
            "file": REPLY_REF_FILE,
            "sha256": sidecar_sha,
            "source": {
                "repo": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
                "revision": "418b84aa0a1f4c912fe220f544f515a44b259389"
            },
            "layers": layers,
            "experts": moe.num_experts,
            "intermediate": moe.expert_hidden_dim,
            "dtype": "F32",
            "min_rows": 64,
            "calibration": {
                "dataset": {
                    "repo_id": "test/calibration",
                    "revision": "0123456789012345678901234567890123456789",
                    "sha256sums_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                },
                "tokens": 65536,
                "method": REPLY_REF_METHOD,
                "producer": { "commit": "0123456789abcdef0123456789abcdef01234567" }
            }
        });
    }

    std::fs::write(dir.join(MC_MANIFEST), serde_json::to_vec(&mc_doc).unwrap()).unwrap();
    cfg
}

/// Write a synthetic SM121 NemoChonk MUL1 package, or with a `fitq_abi` the FITQ 2.0 slot package
/// whose class menu is `tiers`, beside an empty synthetic `PROGRAMS.json`.
/// Returns `(programs_json_path, package_root_dir)`.
#[cfg(any(test, feature = "test-support"))]
pub fn write_synthetic_nemochonk_sm121_exl3_package(
    kit_root: &Path,
    cfg: &NemoChonkConfig,
    tiers: &[usize],
    sparks: usize,
    compact: bool,
) -> (std::path::PathBuf, std::path::PathBuf) {
    write_synthetic_nemochonk_sm121_exl3_package_with_abi(kit_root, cfg, tiers, sparks, compact, None)
}

#[cfg(any(test, feature = "test-support"))]
pub fn write_synthetic_nemochonk_sm121_exl3_package_with_abi(
    kit_root: &Path,
    cfg: &NemoChonkConfig,
    tiers: &[usize],
    sparks: usize,
    compact: bool,
    fitq_abi: Option<u64>,
) -> (std::path::PathBuf, std::path::PathBuf) {
    let geometry = crate::placement::families::nemochonk::geometry(cfg);
    let family = geometry.family().expect("NemoChonk geometry family");
    let tag = cuteafd_loader_io::formats::exl3_storage::tier_tag(tiers);
    let codebook = if fitq_abi.is_some() { "fitq" } else { "mul1" };
    let stem = format!("exl3-{family}-k{tag}-{codebook}");
    let share = kit_root.join("share");
    let pkg_root = share.join("exl3").join(&stem);
    std::fs::create_dir_all(&share).unwrap();
    let programs_json = share.join("PROGRAMS.json");
    std::fs::write(
        &programs_json,
        serde_json::to_vec_pretty(&json!({ "programs": [] })).unwrap(),
    )
    .unwrap();

    let hidden = cfg.moe.expert_latent_dim;
    let inter = cfg.moe.expert_hidden_dim;
    let experts = cfg.moe.num_experts;
    let topk = cfg.moe.num_experts_per_tok;
    let width = inter / sparks;
    assert_eq!(inter % sparks, 0, "synthetic even EXL3 Spark split");

    for rank in 0..sparks {
        let layout = if compact {
            format!("tp{sparks}-compact-rank{rank}")
        } else {
            format!("tp{sparks}-rank{rank}")
        };
        for &cap in &cuteafd_core::EXL3_CAPACITIES {
            let cap_usize = cap as usize;
            let routed = cap_usize * topk;
            let dir = pkg_root.join(&layout).join(format!("m{cap}"));
            std::fs::create_dir_all(&dir).unwrap();
            let mut manifest = json!({
                "schema": "cuteafd.v41-exl3-aot.v1",
                "compute": [12, 1],
                "sms": 48,
                "physical_sms": 48,
                "capacity": cap,
                "decode_capacity": cap <= 128,
                "hidden": hidden,
                "intermediate": width,
                "experts": experts,
                "top_k": topk,
                "output_dtype": "bf16",
                "input_format": "bf16",
                "activation": "clamped_relu2",
                "codebook": codebook,
                "bits": tiers,
                "swiglu_limit": 16.0,
                "sparkinfer_revision": "test",
                "direct": false,
                "descriptor_rows": if compact { 7 } else { 3 },
                "row_addresses": false,
                "tile": [64, 256, 64, 256],
                "blocks_per_sm": 1,
                "trellis_lut": { "file": "trellis_lut.bin", "bytes": 4096 },
                "buffers": {
                    "rotation_gate": {
                        "shape": [routed, hidden],
                        "dtype": "torch.float16",
                        "bytes": routed * hidden * 2,
                        "allocation": "rotation_gate",
                        "zero_on_create": false
                    },
                    "rotation_up": {
                        "shape": [routed, hidden],
                        "dtype": "torch.float16",
                        "bytes": routed * hidden * 2,
                        "allocation": "rotation_gate",
                        "zero_on_create": false
                    },
                    "fc1": {
                        "shape": [routed, width],
                        "dtype": "torch.float16",
                        "bytes": routed * width * 2,
                        "allocation": "fc1",
                        "zero_on_create": false
                    },
                    "activated": {
                        "shape": [routed, width],
                        "dtype": "torch.float16",
                        "bytes": routed * width * 2,
                        "allocation": "activated",
                        "zero_on_create": false
                    },
                    "fc2": {
                        "shape": [routed, hidden],
                        "dtype": "torch.float16",
                        "bytes": routed * hidden * 2,
                        "allocation": "rotation_gate",
                        "zero_on_create": false
                    },
                    "output": {
                        "shape": [cap_usize, hidden],
                        "dtype": "torch.bfloat16",
                        "bytes": cap_usize * hidden * 2,
                        "allocation": "output",
                        "zero_on_create": false
                    },
                    "fc1_scratch": {
                        "shape": [131072],
                        "dtype": "torch.float32",
                        "bytes": 524288,
                        "allocation": "fc1_scratch",
                        "zero_on_create": false
                    },
                    "fc2_scratch": {
                        "shape": [262144],
                        "dtype": "torch.float32",
                        "bytes": 1048576,
                        "allocation": "fc2_scratch",
                        "zero_on_create": false
                    },
                    "workspace": {
                        "shape": [194],
                        "dtype": "torch.int32",
                        "bytes": 776,
                        "allocation": "workspace",
                        "zero_on_create": true
                    }
                }
            });
            if let Some(bytes) = fitq_abi {
                manifest["fitq_abi"] = json!(bytes);
            }
            if fitq_abi == Some(1) {
                manifest["fitq2_routed_layout"] = json!("option_c_input_major");
            }
            if fitq_abi.is_some() {
                let class = cuteafd_loader_io::formats::fitq2::slots::SlotClass::ALL.into_iter()
                    .find(|class| class.menu() == tiers).expect("a slot class menu");
                manifest["native_info_version"] = json!(4);
                manifest["fitq2_slots"] = slot_record(class, a16_slot_kernel(cap), "input_major");
            }
            std::fs::write(
                dir.join("v41_exl3.json"),
                serde_json::to_vec_pretty(&manifest).unwrap(),
            )
            .unwrap();
        }
    }
    (programs_json, pkg_root)
}

#[cfg(test)]
mod mc_mul1_tests {
    use super::*;
    use std::collections::BTreeMap;

    use cuteafd_core::spark_reply::SparkReplyFormats;
    use cuteafd_loader_io::Exl3Codebook;
    use cuteafd_loader_placement::plan::fitq_prefill;
    use sha2::{Digest, Sha256};

    use crate::families::nemochonk::{reply_ref, weights::RoutedBackend, workspace};
    use crate::placement::families::nemochonk as recipe;
    use cuteafd_loader_plan::plan::PlanInput;

    fn write_mc_mul1_snapshot(
        dir: &Path,
        base_params: &Value,
        reply_ref_layers: Option<&[usize]>,
    ) -> NemoChonkConfig {
        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        write_mc_mul1_snapshot_with_sha(dir, base_params, reply_ref_layers, &sha)
    }

    #[test]
    fn spark_exl3_bf16_owners_use_shared_singleton_package_computation_and_fail_closed() {
        let ckpt = tempfile::tempdir().unwrap();
        let flash_cfg = write_mc_mul1_snapshot(ckpt.path(), &flash_params_json(), None);
        let view = CheckpointView::select(ckpt.path(), CoreView::Original).unwrap();
        let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
        let catalog = input.expert_catalog().unwrap();
        let tiers = catalog.exl3().unwrap().decoder_tiers();
        let kit = tempfile::tempdir().unwrap();
        let (programs_json, pkg_root) =
            write_synthetic_nemochonk_sm121_exl3_package(kit.path(), &flash_cfg, tiers, 2, false);

        let backend = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::Mul1,
            tiers: tiers.to_vec(),
        };
        recipe::check_spark_reply_backend(&flash_cfg, &backend, SparkReplyFormats::default()).unwrap();
        for replies in [
            SparkReplyFormats { prefill: Some(cuteafd_core::SparkReplyFormat::Fp8), decode: None },
            SparkReplyFormats { prefill: None, decode: Some(cuteafd_core::SparkReplyFormat::Nvfp4) },
        ] {
            assert_eq!(
                recipe::check_spark_reply_backend(&flash_cfg, &backend, replies),
                Err(recipe::ServingRefusal::Exl3SparkReplies)
            );
        }
        let executions = recipe::spark_executions_for(&flash_cfg, &backend, 64, 2752, 3, fitq_prefill::Policy::Exact).unwrap();
        let geometry = recipe::geometry(&flash_cfg);
        assert!(geometry.exl3_bf16_input());
        assert!(!cuteafd_loader_plan::plan::layout::spark_slots::exl3_has_segments(
            geometry, 3584, None, 2
        ));

        // 1. Package-derived catalog computation equals direct manifest computation byte-for-byte.
        let (cat_ws, policy) = workspace::spark_exl3_workspace_from_catalog(
            catalog,
            &flash_cfg,
            2,
            0,
            &executions,
            fitq_prefill::Request::Auto,
            Some(&programs_json),
        )
        .unwrap();
        assert_eq!(policy, fitq_prefill::Policy::Exact);
        let manifests: Vec<Value> = cuteafd_core::EXL3_CAPACITIES
            .iter()
            .map(|&cap| {
                serde_json::from_slice(
                    &std::fs::read(pkg_root.join(format!("tp2-rank0/m{cap}/v41_exl3.json"))).unwrap(),
                )
                .unwrap()
            })
            .collect();
        let from_manifests = workspace::spark_exl3_workspace_from_manifests(
            &flash_cfg, &manifests, 3584, 2, false, &executions,
            fitq_prefill::Policy::Exact,
        )
        .unwrap();
        assert_eq!(cat_ws, from_manifests);

        // Exact singleton math: package layout scratch + ONE BF16 input buffer + routes (zero segments, zero extra LUT).
        let expected_exact = executions
            .workspace_bytes(|extent| {
                let caps = cuteafd_core::Exl3RowPolicy::for_geometry(geometry)
                    .capacities(extent.capacity as usize)
                    .unwrap();
                let selected: Vec<Value> = caps
                    .iter()
                    .map(|&c| {
                        manifests
                            .iter()
                            .find(|m| m["capacity"].as_u64() == Some(u64::from(c)))
                            .unwrap()
                            .clone()
                    })
                    .collect();
                let scratch = cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_manifests(
                    &selected,
                    false,
                    cuteafd_loader_placement::serving_capacity::Exl3Epilogue::Sum,
                )
                .unwrap()
                .bytes()
                .unwrap();
                let io = u64::from(extent.capacity) * (1536 * 2 + 10 * 8);
                let pinned_staging = u64::from(extent.staging_rows) * 10 * 8;
                Ok::<_, anyhow::Error>(cuteafd_core::OwnerBytes { scratch, io, pinned_staging })
            })
            .unwrap()
            .unwrap();
        assert_eq!(cat_ws, expected_exact);

        // 2. Offline pre-export fallback also skips segments and charges ONE BF16 input buffer + routes.
        let offline = workspace::spark_exl3_workspace(&flash_cfg, 3584, &executions, &backend, cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms::from(fitq_prefill::Policy::Exact)).unwrap();
        assert_eq!(offline.pinned_bytes, expected_exact.pinned_bytes);

        // 3. BudgetedPlanInput with workspace_manifest uses the exact package owners in placement.
        let budgeted = BudgetedPlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
        let mut opts = plan_options(1, 2, 16, 64);
        opts.vision = MediaMode::Off;
        let layout = opts.layout.as_mut().unwrap();
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.prefill_rows = 2752;
        layout.prefill_waves = 3;
        layout.workspace_manifest = Some(programs_json.clone());
        let report = budgeted.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
        assert!(report.sizing_admitted, "hints={:?}", report.hints);
        assert_serving_refused(&report);
        let mem = report.memory_layout.as_ref().unwrap();
        let spark0 = mem.devices.iter().find(|d| d.name() == "spark0").unwrap();
        let exec_total: u64 = spark0
            .items
            .iter()
            .filter(|i| i.group == "NemoChonk SM121 Spark EXL3/FITQ execution workspace and route staging")
            .map(|i| i.bytes)
            .sum();
        assert_eq!(exec_total, cat_ws.device_bytes + cat_ws.pinned_bytes);

        // 4. Malformed SM121 manifest (e.g. row_addresses=true or wrong activation) fails closed.
        let bad_path = pkg_root.join("tp2-rank0/m1/v41_exl3.json");
        let mut bad_doc: Value = serde_json::from_slice(&std::fs::read(&bad_path).unwrap()).unwrap();
        bad_doc["row_addresses"] = json!(true);
        std::fs::write(&bad_path, serde_json::to_vec_pretty(&bad_doc).unwrap()).unwrap();
        assert!(
            workspace::spark_exl3_workspace_from_catalog(
                catalog,
                &flash_cfg,
                2,
                0,
                &executions,
                fitq_prefill::Request::Auto,
                Some(&programs_json),
            )
            .is_err(),
            "malformed SM121 manifest must fail closed"
        );
    }

    #[test]
    fn native_exl3_unexported_nemochonk_menus_are_sizing_only() {
        for (nano, params) in [(true, nano_params_json()), (false, flash_params_json())] {
            let dir = tempfile::tempdir().unwrap();
            let cfg = NemoChonkConfig::from_params(&params).unwrap();
            write_mc_mul1_snapshot_with_widths(
                dir.path(), &params, Some(&cfg.moe_blocks()), &|bytes| format!("{:x}", Sha256::digest(bytes)),
                crate::families::nemochonk::core::MtpLinear::Bf16, &[2, 3, 4],
            );
            let manifest = dir.path().join("PROGRAMS.json");
            std::fs::write(&manifest, r#"{"programs":[]}"#).unwrap();
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let input = BudgetedPlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
            assert_eq!(input.expert_catalog().unwrap().exl3().unwrap().decoder_tiers(), &[2, 25, 3, 4, 5, 6]);
            assert_inventory_only(&input, 2);
            for (rtx, sparks) in [(1, 0), (1, 2), (2, 2), (1, 4)] {
                let mut opts = plan_options(rtx, sparks, 16, 64);
                opts.vision = MediaMode::Off;
                let layout = opts.layout.as_mut().unwrap();
                layout.native_mtp_layers = 0;
                layout.decode_graphs = false;
                layout.host_cache_bytes = Some(0);
                layout.spark_reply_formats = SparkReplyFormats::default();
                layout.nemochonk_kv = NemoChonkKvFormats::DEFAULT;
                layout.workspace_manifest = Some(manifest.clone());
                let report = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
                assert_serving_refused(&report);
                if nano || sparks > 0 {
                    assert!(report.sizing_admitted, "{rtx} RTX, {sparks} Sparks: {:?}", report.hints);
                    assert!(report.hints.iter().any(|h| h.what.contains("not yet exported")
                        && h.what.contains("k22p53456-mul1")), "{rtx} RTX, {sparks} Sparks: {:?}", report.hints);
                }
            }
        }
    }

    #[test]
    fn mc_mul1_k2_four_views_open_plan_and_exact_memory_admission() {
        let dir = tempfile::tempdir().unwrap();
        let flash_cfg = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
        let moe_blocks = flash_cfg.moe_blocks();
        let _cfg = write_mc_mul1_snapshot(dir.path(), &flash_params_json(), Some(&moe_blocks));

        let mut core_bytes_by_view = BTreeMap::new();
        for (view_mode, expected_core_mode, expected_draft_stages) in [
            (CoreView::Original, CoreNumericsMode::Bf16, 0usize),
            (CoreView::Fp8Compact, CoreNumericsMode::Fp8Block128, 0usize),
            (CoreView::K8Compact, CoreNumericsMode::Exl3Compact { bits: 8 }, 1usize),
            (CoreView::K6Compact, CoreNumericsMode::Exl3Compact { bits: 6 }, 1usize),
        ] {
            let view = CheckpointView::select(dir.path(), view_mode)
                .unwrap_or_else(|e| panic!("select {view_mode:?}: {e:#}"));
            let input = BudgetedPlanInput::open_view_with_families(&view, crate::FAMILIES)
                .unwrap_or_else(|e| panic!("open {view_mode:?}: {e:#}"));

            let catalog = input.expert_catalog().expect("EXL3 MUL1 catalog");
            let exl3 = catalog.exl3().expect("EXL3 manifest");
            assert_eq!(exl3.codebook(), Exl3Codebook::Mul1);
            assert_eq!(exl3.decoder_tiers(), &[2, 3]);
            assert_eq!(catalog.routed_experts().draft_stages, expected_draft_stages);

            // Verify CoreNumericsMode resolution.
            assert_eq!(
                CoreNumericsMode::from_checkpoint(&flash_cfg, true, view_mode).unwrap(),
                expected_core_mode
            );

            // Full-scale Flash MC MUL1 K2 fits 1x RTX + 2 Sparks on all 4 views with
            // exact owner accounting (`other_bytes == 0`), both with MTP on and SPECULATOR=off!
            for mtp_on in [true, false] {
                let mut opts = plan_options(1, 2, 16, 64);
                opts.vision = MediaMode::Off;
                let layout = opts.layout.as_mut().unwrap();
                layout.native_mtp_layers = if mtp_on { 3 } else { 0 };
                layout.decode_graphs = false;
                layout.host_cache_bytes = Some(0);
                layout.spark_reply_formats = SparkReplyFormats::default();
                layout.nemochonk_kv = NemoChonkKvFormats::DEFAULT;

                if view_mode == CoreView::Original && !mtp_on {
                    let mut compressed = opts.clone();
                    compressed.layout.as_mut().unwrap().spark_reply_formats.decode =
                        Some(cuteafd_core::SparkReplyFormat::Fp8);
                    let refused = input.plan_with_cpu_limit(&compressed, CPU_30S).unwrap();
                    assert_serving_refused(&refused);
                    assert!(
                        refused.hints.iter().any(|h| h.what.contains("EXL3/FITQ Spark experts require BF16")),
                        "{:?}", refused.hints
                    );
                }
                let label = format!("Flash MC {} mtp={mtp_on}", view_mode.name());
                let report = input
                    .plan_with_cpu_limit(&opts, CPU_30S)
                    .unwrap_or_else(|e| panic!("plan {label}: {e:#}"));
                assert!(
                    report.sizing_admitted,
                    "{label} must fit 1xRTX+2Sparks: hints={:?}",
                    report.hints
                );
                let warnings = &report.unqualified_work_warnings;
                assert_eq!(warnings.iter().any(|w| w.area == "lossless_speculation"), mtp_on);
                let cell = &warnings.iter().find(|w| w.area == "prefix_cache").unwrap().cell;
                for key in [
                    "checkpoint=mul1-k2", "host-prefix=off", "vision=off", "decode-graphs=off",
                    "prefill-replies=bf16", "decode-replies=bf16", "exl3-decode=exact",
                    if mtp_on { "mtp-depth=3" } else { "mtp-depth=0" },
                    if mtp_on { "draft-kv=bf16" } else { "draft-kv=off" },
                ] {
                    assert!(cell.split('/').any(|field| field == key), "{label}: missing {key} in {cell}");
                }
                // Ungated MUL1 routed package is not yet exported in PROGRAMS.json (SparkInfer #923),
                // so native_serving_admitted stays fail-closed false until exported.
                assert_serving_refused(&report);
                assert_named_owners_zero_other(&report, &label);
                let mem = report.memory_layout.as_ref().expect("memory_layout");
                let rtx0 = mem
                    .devices
                    .iter()
                    .find(|d| d.name() == "rtx0" || d.name().starts_with("gpu") || d.name().starts_with("rtx"))
                    .expect("rtx0 device");
                if expected_core_mode.is_trellis() {
                    assert!(
                        rtx0.items.iter().any(|o| o.group == "dense EXL3/FITQ core projection scratch"),
                        "missing body trellis scratch owner on {label}: {:?}",
                        rtx0.items.iter().map(|i| &i.group).collect::<Vec<_>>()
                    );
                    assert!(
                        rtx0.items.iter().any(|o| o.group == "dense EXL3/FITQ vocabulary head projection scratch"),
                        "missing head trellis scratch owner on {label}"
                    );
                    let has_mtp_scratch = rtx0
                        .items
                        .iter()
                        .any(|o| o.group == "MTP dense EXL3/FITQ core projection scratch");
                    assert_eq!(
                        has_mtp_scratch, mtp_on,
                        "MTP trellis scratch presence must match mtp_on on {label}"
                    );
                }
                if mtp_on {
                    let w = *report
                        .bytes_by_owner
                        .get("coordinator trunk core arenas")
                        .expect("coordinator trunk core arenas");
                    core_bytes_by_view.insert(view_mode.name(), w);
                }
            }

        }

        // Strict core footprint ordering: k6-compact < k8-compact < fp8-compact < original!
        let orig = core_bytes_by_view["original"];
        let fp8 = core_bytes_by_view["fp8-compact"];
        let k8 = core_bytes_by_view["k8-compact"];
        let k6 = core_bytes_by_view["k6-compact"];
        eprintln!(
            "MC MUL1 K2 trunk core arena bytes: original={orig} ({:.2} GiB), fp8-compact={fp8} ({:.2} GiB), k8-compact={k8} ({:.2} GiB), k6-compact={k6} ({:.2} GiB)",
            orig as f64 / GIB,
            fp8 as f64 / GIB,
            k8 as f64 / GIB,
            k6 as f64 / GIB,
        );
        assert!(
            k6 < fp8 && k6 < k8 && fp8 < orig && k8 < orig,
            "expected compact core footprint order k6 ({k6}) < fp8 ({fp8}), k8 ({k8}) < original ({orig})"
        );
    }

    #[test]
    fn spark_a16_auto_and_forced_a8_refusal_contract_31367() {
        let mul1 = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::Mul1,
            tiers: vec![2, 3],
        };
        assert_eq!(
            recipe::check_exl3_prefill(fitq_prefill::Request::Auto, &mul1).unwrap(),
            fitq_prefill::Policy::Exact
        );
        assert_eq!(
            recipe::check_exl3_prefill(fitq_prefill::Request::Exact, &mul1).unwrap(),
            fitq_prefill::Policy::Exact
        );
        let err = recipe::check_exl3_prefill(fitq_prefill::Request::Int8, &mul1).unwrap_err();
        assert!(
            err.to_string().contains("int8") || err.to_string().contains("A8"),
            "unexpected forced-A8 refusal message: {err}"
        );

        // Also check through full BudgetedPlanInput with `--exl3-prefill int8`.
        let dir = tempfile::tempdir().unwrap();
        let flash_cfg = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
        let _ = write_mc_mul1_snapshot(dir.path(), &flash_params_json(), Some(&flash_cfg.moe_blocks()));
        let view = CheckpointView::select(dir.path(), CoreView::K6Compact).unwrap();
        let input = BudgetedPlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
        let mut opts = plan_options(1, 2, 16, 64);
        opts.vision = MediaMode::Off;
        opts.fitq_prefill = fitq_prefill::Request::Int8;
        let layout = opts.layout.as_mut().unwrap();
        layout.fitq_prefill = fitq_prefill::Request::Int8;
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        let report = input.plan_with_cpu_limit(&opts, CPU_30S).unwrap();
        assert!(
            !report.native_serving_admitted && !report.placement_supported,
            "EXL3_PREFILL=int8 must be refused on NemoChonk MUL1 K2: hints={:?}",
            report.hints
        );
    }

    #[test]
    fn reply_ref_block_idx_contract_31478_accepts_moe_blocks_and_refuses_sublayers_or_mtp() {
        let flash_cfg = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
        let moe_blocks = flash_cfg.moe_blocks();
        assert_eq!(flash_cfg.blocks.len(), 52);
        assert_eq!(*moe_blocks.first().unwrap(), 3);
        assert_eq!(*moe_blocks.last().unwrap(), 49);

        // 1. Valid decoder block_idx keying (0..51, excluding MTP) succeeds end-to-end.
        let ok_dir = tempfile::tempdir().unwrap();
        write_mc_mul1_snapshot(ok_dir.path(), &flash_params_json(), Some(&moe_blocks));
        let view = CheckpointView::select(ok_dir.path(), CoreView::Original).unwrap();
        let rr = view.reply_ref().expect("reply_ref manifest entry");
        let entries = reply_ref::validate_sidecar_headers(&flash_cfg, rr, ok_dir.path()).unwrap();
        assert_eq!(entries.len(), moe_blocks.len());
        assert_eq!(entries[0].block_idx, 3);
        assert_eq!(entries[0].mixer_sublayer, flash_cfg.blocks[3].mixer_sublayer);
        assert!(reply_ref::covers_block(&flash_cfg, rr, 3));
        assert!(!reply_ref::covers_block(&flash_cfg, rr, 0));
        assert!(!reply_ref::covers_block(&flash_cfg, rr, flash_cfg.blocks.len()));
        assert!(reply_ref::tensor_names_for_block(&flash_cfg, flash_cfg.blocks.len()).is_err());

        // 2. Consolidated mixer_sublayer indexing (e.g., 6..88) fails closed in NEMOCHONK.open!
        let sublayers: Vec<usize> = moe_blocks
            .iter()
            .map(|&b| flash_cfg.blocks[b].mixer_sublayer)
            .collect();
        let bad_sub_dir = tempfile::tempdir().unwrap();
        write_mc_mul1_snapshot(bad_sub_dir.path(), &flash_params_json(), Some(&sublayers));
        let bad_sub_view = CheckpointView::select(bad_sub_dir.path(), CoreView::Original).unwrap();
        let bad_sub_cp = Checkpoint::open_view(&bad_sub_view).unwrap();
        let err = NEMOCHONK
            .open(&bad_sub_cp)
            .err()
            .expect("sublayer-indexed reply_ref must fail in NEMOCHONK.open");
        assert!(
            err.to_string().contains("block_idx"),
            "sublayer-indexed reply_ref must fail citing block_idx, got: {err:#}"
        );

        // 3. Including MTP block (`cfg.blocks.len() == 52`) fails closed in NEMOCHONK.open!
        let mut with_mtp = moe_blocks.clone();
        with_mtp.push(flash_cfg.blocks.len());
        let bad_mtp_dir = tempfile::tempdir().unwrap();
        write_mc_mul1_snapshot(bad_mtp_dir.path(), &flash_params_json(), Some(&with_mtp));
        let bad_mtp_view = CheckpointView::select(bad_mtp_dir.path(), CoreView::Original).unwrap();
        let bad_mtp_cp = Checkpoint::open_view(&bad_mtp_view).unwrap();
        let mtp_err = NEMOCHONK
            .open(&bad_mtp_cp)
            .err()
            .expect("MTP-inclusive reply_ref must fail in NEMOCHONK.open");
        assert!(
            mtp_err.to_string().contains("MTP"),
            "MTP-inclusive reply_ref must fail citing MTP, got: {mtp_err:#}"
        );
    }
}

/// Configuration for synthetic native FITQ 2.0 NemoChonk checkpoints (`#993` / `#1030`).
#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Clone)]
pub struct Fitq2FixtureOpts {
    /// Core code for every keep-list projection (`"fq6"` default or `"plain8"`).
    pub core_code: &'static str,
    /// Optional per-stem core code override (e.g. mixed core refusal tests).
    pub core_code_overrides: Vec<(String, &'static str)>,
    /// Optional core keep-list stem forced to `Kind::Exact` BF16 (zero-fallback refusal test).
    pub exact_core_stem: Option<String>,
    /// Routed expert code list assigned round-robin across experts (e.g. `vec!["fq2p5", "fq3p5"]`).
    pub routed_codes: Vec<&'static str>,
    /// Per record layer (`fitq_manifest.json` `layer`, the MTP unit at `n_layers`) code lists
    /// replacing `routed_codes` there (`#1053` slot packages whose layers use different code sets).
    pub layer_routed_codes: Vec<(usize, Vec<&'static str>)>,
    /// Each expert's `w2` code is the one `down_code_shift` places after its `w1` code in its
    /// sublayer's list (0: `w2` shares the `w1` code).
    pub down_code_shift: usize,
    /// Optional routed expert tensor (`layers.X.experts.E.w1.weight`) forced to `Kind::Exact` BF16.
    pub exact_routed_name: Option<String>,
    /// Whether MTP routed experts use FITQ 2.0 (`true`) or native MXFP4 `Kind::Exact` (`false`).
    pub mtp_routed_fitq2: bool,
    /// Whether to emit MTP tensors (requires `params` to define `mtp`).
    pub include_mtp: bool,
    /// Whether the MTP envelope `mtp_linear` is a core linear at `core_code` (#1079 encodes) or
    /// plain BF16 `Kind::Exact` (`false`, every package before them).
    pub quantized_mtp_linear: bool,
    /// Whether stock `fitq` extra MTP linears (`mtp_layers.0.attention.indexer.{wk,wq_b}` and
    /// `mtp_layers.0.routed_expert_{down_proj,up_proj}`) are emitted as quantized core linears
    /// at `core_code` (or per-stem `core_code_overrides`) alongside `mtp_linear`.
    pub quantize_extra_mtp: bool,
    /// Whether trunk MoE latent projections (`layers.{sub}.routed_expert_{down_proj,up_proj}`)
    /// are emitted as quantized core linears at `core_code` (or per-stem `core_code_overrides`,
    /// where `"exact"` keeps a specific stem as native BF16).
    pub quantize_trunk_routed_proj: bool,
    /// Whether to emit bundled Pixtral vision tensors (requires `params` to define `vision_encoder`).
    pub include_vision: bool,
    /// Three-state `meta.a8_block_size`: `None` (omitted -> Default), `Some(None)` (`null` -> WholeToken), `Some(Some(n))` (`Block(n)`).
    pub a8_block_size: Option<Option<u64>>,
    /// Optional `reply_ref` layers in `cuteafd.json` (+ sidecar safetensors file).
    pub reply_ref_layers: Option<Vec<usize>>,
    /// Optional extra stray `Kind::Exact` record in `fitq_manifest.json`.
    pub extra_stray_record: Option<String>,
    /// Optional extra non-spec key injected into `config.json` `quantization_config`
    /// (strict 4-key refusal test).
    pub extra_quantization_config_key: Option<(&'static str, Value)>,
    /// Optional `(rot_in, rot_out)` override on the first core linear record (default `(128, 128)`).
    pub record_rotation_override: Option<(u64, u64)>,
    /// Populate deterministic non-zero binary payloads (including negative finite normal FP32 `s_row`)
    /// into the shard files for pure-CPU staging tests.
    pub populate_payloads: bool,
}

#[cfg(any(test, feature = "test-support"))]
impl Default for Fitq2FixtureOpts {
    fn default() -> Self {
        Self {
            core_code: "fq6",
            core_code_overrides: Vec::new(),
            exact_core_stem: None,
            routed_codes: vec!["fq2p5", "fq3p5"],
            layer_routed_codes: Vec::new(),
            down_code_shift: 0,
            exact_routed_name: None,
            mtp_routed_fitq2: true,
            include_mtp: true,
            quantized_mtp_linear: false,
            quantize_extra_mtp: false,
            quantize_trunk_routed_proj: false,
            include_vision: false,
            a8_block_size: None,
            reply_ref_layers: None,
            extra_stray_record: None,
            extra_quantization_config_key: None,
            record_rotation_override: None,
            populate_payloads: false,
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
fn fitq2_code_meta(code: &str) -> (usize, u32) {
    match code {
        // Units from `cuteafd_loader_io::formats::fitq2` (SparkInfer `FITQ2_LOW_CODES`).
        "fq0p5" => (4, 0x3f40_bff2),
        "fq0p75" => (6, 0x3fa4_3882),
        "fq1" => (8, 0x3e56_958a),
        "fq1p25" => (10, 0x3e18_ad25),
        "fq1p5" => (12, 0x3e19_eed5),
        "fq1p75" => (14, 0x3e24_ed9b),
        "fq2" => (16, 0x3e00_4030),
        "fq2p5" => (20, 0x3e05_617a),
        "fq3" => (24, 0x3e18_a01c),
        "fq3p5" => (28, 0x3e14_f4b8),
        "fq4" => (32, 0x3df6_2acf),
        "fq4p5" => (36, 0x3dfc_e181),
        "fq5" => (40, 0x3d07_3d59),
        "fq5p5" => (44, 0x3d1d_dc2b),
        "fq6" => (48, 0x3d11_6618),
        other => panic!("unknown FITQ 2.0 packed code {other}"),
    }
}

#[cfg(any(test, feature = "test-support"))]
fn fitq2_item_bytes(dtype: &str) -> u64 {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "U32" | "I32" | "F32" => 4,
        "U64" | "I64" | "F64" => 8,
        other => panic!("unsupported FITQ 2.0 dtype {other}"),
    }
}

/// Map a logical NemoChonk tensor name to its FITQ 2.0 `record.layer` using the exact rule of
/// `quantization/mcq/adapters/nemochonk.py` (`NemoChonkAdapter.record_layer`):
/// - Every backbone decoder block tensor (`layers.{sub}.*`, including dense FFN sublayers)
///   carries its owning block's consolidated `mixer_sublayer`.
/// - Every MTP unit tensor (`mtp_layers.0.*`, `mtp_norm.weight` and the envelope `mtp_linear`,
///   `mtp_norm_e`, `mtp_norm_h`) carries `cfg.n_layers`.
/// - Outer tensors (`embed`, `head`, `output.weight`, vision) carry `-1`.
#[cfg(any(test, feature = "test-support"))]
fn fitq2_record_layer(cfg: &NemoChonkConfig, name: &str) -> i64 {
    // The MTP unit owns its envelope (`mtp_linear`, `mtp_norm_e`, `mtp_norm_h`; #1079), block and `mtp_norm`.
    if name.starts_with("mtp_") {
        return cfg.n_layers as i64;
    }
    if let Some(rest) = name.strip_prefix("layers.") {
        let sub: usize = rest
            .split('.')
            .next()
            .expect("layers.<sublayer> prefix")
            .parse()
            .expect("numeric sublayer index");
        if let Some(block) = cfg.blocks.iter().find(|b| {
            b.mixer_sublayer == sub
                || matches!(
                    b.ffn,
                    crate::families::nemochonk::config::BlockFfn::Dense { sublayer }
                        | crate::families::nemochonk::config::BlockFfn::Moe { sublayer }
                        if sublayer == sub
                )
        }) {
            return block.mixer_sublayer as i64;
        }
    }
    -1
}

/// Materialize the checked-in tiny mixed `fq2p5+fq3p5` + `fq6` NemoChonk FITQ 2.0 snapshot
/// produced by the REAL `quantization/mcq/fitq2.py` + `NemoChonkAdapter` writer (kept in
/// byte-for-byte sync by `quantization/tests/test_mcq_nemochonk.py::test_fitq2_writer_tiny_rust_fixture_is_in_sync`).
///
/// Copies `config.json`, `fitq_manifest.json`, `model.safetensors.index.json`, and `cuteafd.json`
/// verbatim and builds each shard file with the real writer's exact safetensors header bytes and
/// 16 KiB-aligned size. When `populate_payloads` is true, populates every non-pad tensor extent
/// with deterministic finite/normal values so live loaders (`mount_fitq2_layers`,
/// `SparkAdmission::plan_fitq2`) can stream real bytes without checking in binary blobs.
#[cfg(any(test, feature = "test-support"))]
pub fn materialize_real_writer_fitq2_tiny(dir: &Path, populate_payloads: bool) -> NemoChonkConfig {
    use std::io::{Seek, SeekFrom, Write};

    const CONFIG_JSON: &[u8] =
        include_bytes!("../../../../tests/fixtures/fitq2_writer_tiny/config.json");
    const MANIFEST_JSON: &[u8] =
        include_bytes!("../../../../tests/fixtures/fitq2_writer_tiny/fitq_manifest.json");
    const INDEX_JSON: &[u8] =
        include_bytes!("../../../../tests/fixtures/fitq2_writer_tiny/model.safetensors.index.json");
    const CUTEAFD_JSON: &[u8] =
        include_bytes!("../../../../tests/fixtures/fitq2_writer_tiny/cuteafd.json");
    const SHARD_HEADERS_JSON: &[u8] =
        include_bytes!("../../../../tests/fixtures/fitq2_writer_tiny/shard_headers.json");

    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), CONFIG_JSON).unwrap();
    std::fs::write(dir.join("fitq_manifest.json"), MANIFEST_JSON).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), INDEX_JSON).unwrap();
    std::fs::write(dir.join("cuteafd.json"), CUTEAFD_JSON).unwrap();

    let shard_headers: Value = serde_json::from_slice(SHARD_HEADERS_JSON).unwrap();
    for (file_name, spec) in shard_headers.as_object().unwrap() {
        let total_bytes = spec["bytes"].as_u64().unwrap();
        let data_offset = spec["data_offset"].as_u64().unwrap();
        let header_str = spec["header"].as_str().unwrap();
        let header_bytes = header_str.as_bytes();
        assert_eq!(8 + header_bytes.len() as u64, data_offset);

        let mut f = std::fs::File::create(dir.join(file_name)).unwrap();
        f.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header_bytes).unwrap();
        f.set_len(total_bytes).unwrap();

        if populate_payloads {
            let parsed_hdr: Value = serde_json::from_str(header_str.trim()).unwrap();
            for (idx, (tensor_name, entry)) in parsed_hdr.as_object().unwrap().iter().enumerate() {
                if tensor_name == "__metadata__" || tensor_name.starts_with("__fitq_") {
                    continue;
                }
                let offsets = entry["data_offsets"].as_array().unwrap();
                let start = offsets[0].as_u64().unwrap();
                let end = offsets[1].as_u64().unwrap();
                let len = (end - start) as usize;
                let dtype = entry["dtype"].as_str().unwrap();
                let mut buf = vec![0u8; len];
                let tag = (idx as u32).wrapping_add(1);
                if tensor_name.ends_with(".s_row") {
                    for i in 0..(len / 4) {
                        let mag = ((i + idx) % 29 + 1) as f32 * 0.0625;
                        buf[i * 4..i * 4 + 4].copy_from_slice(&mag.to_le_bytes());
                    }
                } else if tensor_name.ends_with(".signs") || tensor_name.ends_with(".out_signs") {
                    for w in 0..(len / 4) {
                        let v = 0xA55A_3C3Cu32
                            ^ tag.wrapping_mul(0x9E37_79B9)
                            ^ (w as u32).wrapping_mul(0x0101_0101);
                        buf[w * 4..w * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                } else if tensor_name.ends_with(".streams") {
                    for w in 0..(len / 4) {
                        let v = 0x1357_9BDFu32
                            .wrapping_add(tag.wrapping_mul(17))
                            .wrapping_add((w as u32).wrapping_mul(31));
                        buf[w * 4..w * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                } else {
                    match dtype {
                        "F32" => {
                            for i in 0..(len / 4) {
                                let val = ((i % 19) as f32 + 1.0) * 0.125;
                                buf[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                            }
                        }
                        "BF16" => {
                            for i in 0..(len / 2) {
                                let bits = 0x3F80u16 | (((i + idx) as u16 & 0x0F) << 3);
                                buf[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                            }
                        }
                        _ => {
                            for (i, b) in buf.iter_mut().enumerate() {
                                *b = 1 + ((i + idx) % 251) as u8;
                            }
                        }
                    }
                }
                f.seek(SeekFrom::Start(data_offset + start)).unwrap();
                f.write_all(&buf).unwrap();
            }
        }
    }

    let cfg_json: Value = serde_json::from_slice(CONFIG_JSON).unwrap();
    NemoChonkConfig::from_params(&cfg_json).expect("valid real-writer NemoChonk FITQ 2.0 config")
}

/// Write a complete synthetic native FITQ 2.0 NemoChonk checkpoint (`config.json`,
/// `fitq_manifest.json`, `model.safetensors.index.json`, 16 KiB-aligned sparse/populated
/// safetensors shards, `cuteafd.json`, and optional `reply-ref` sidecar).
#[cfg(any(test, feature = "test-support"))]
pub fn write_fitq2_nemochonk_snapshot_with_sha(
    dir: &Path,
    base_params: &Value,
    opts: &Fitq2FixtureOpts,
    sha256_hex: &dyn Fn(&[u8]) -> String,
) -> NemoChonkConfig {
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::{Seek, SeekFrom, Write};

    std::fs::create_dir_all(dir).unwrap();
    let mut cfg_json = base_params.clone();
    if let Some(obj) = cfg_json.as_object_mut() {
        obj.remove("quantization");
        obj.remove("converted");
        if !opts.include_mtp {
            obj.remove("mtp");
        }
        if !opts.include_vision {
            obj.remove("vision_encoder");
        }
    }
    let mut qcfg = json!({
        "quant_method": "fitq",
        "version": "2.0-dev",
        "tile_order": "input_major",
        "manifest": "fitq_manifest.json",
    });
    if let Some((key, val)) = &opts.extra_quantization_config_key {
        qcfg[*key] = val.clone();
    }
    cfg_json["quantization_config"] = qcfg;
    let cfg = NemoChonkConfig::from_params(&cfg_json).expect("valid NemoChonk FITQ 2.0 config");
    // Packages carry the release's params.json beside config.json; the tower reads only that one.
    std::fs::write(dir.join("params.json"), serde_json::to_vec(base_params).unwrap()).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&cfg_json).unwrap(),
    )
    .unwrap();

    let mtp_linear = if opts.quantized_mtp_linear {
        crate::families::nemochonk::core::MtpLinear::Quantized
    } else {
        crate::families::nemochonk::core::MtpLinear::Bf16
    };
    let keep_list =
        crate::families::nemochonk::core::expected(&cfg, opts.include_mtp.then_some(mtp_linear));
    let mut keep_names: BTreeSet<String> = keep_list.keys().cloned().collect();
    if opts.include_mtp && opts.quantize_extra_mtp {
        keep_names.insert("mtp_layers.0.attention.indexer.wk.weight".to_owned());
        keep_names.insert("mtp_layers.0.attention.indexer.wq_b.weight".to_owned());
        if cfg.mtp.as_ref().is_some_and(|m| m.is_moe) {
            keep_names.insert("mtp_layers.0.routed_expert_down_proj.weight".to_owned());
            keep_names.insert("mtp_layers.0.routed_expert_up_proj.weight".to_owned());
        }
    }
    if opts.quantize_trunk_routed_proj {
        for block in &cfg.blocks {
            if let crate::families::nemochonk::config::BlockFfn::Moe { sublayer } = block.ffn {
                keep_names.insert(format!("layers.{sublayer}.routed_expert_down_proj.weight"));
                keep_names.insert(format!("layers.{sublayer}.routed_expert_up_proj.weight"));
            }
        }
    }
    let all_tensors = tensors_for_config(&cfg);

    #[derive(Clone)]
    struct PlannedPart {
        key: String,
        field: &'static str,
        dtype: &'static str,
        shape: Vec<usize>,
        len: u64,
        part_id: u32,
    }
    struct PlannedRec {
        name: String,
        json_base: Value,
        parts: Vec<PlannedPart>,
    }

    let mut recs: Vec<PlannedRec> = Vec::new();
    let mut next_part_id: u32 = 0;
    let mut next_part = |field: &'static str, dtype: &'static str, shape: Vec<usize>| -> PlannedPart {
        let id = next_part_id;
        next_part_id += 1;
        let elems: u64 = shape.iter().map(|&d| d as u64).product();
        let len = elems * fitq2_item_bytes(dtype);
        PlannedPart {
            key: format!("p{id}"),
            field,
            dtype,
            shape,
            len,
            part_id: id,
        }
    };

    let mut sign_groups: BTreeMap<(i64, String, usize), String> = BTreeMap::new();
    let mut ensure_sign_group = |recs: &mut Vec<PlannedRec>,
                                 next_part: &mut dyn FnMut(&'static str, &'static str, Vec<usize>) -> PlannedPart,
                                 layer: i64,
                                 stack: &str,
                                 k: usize|
     -> String {
        let key = (layer, stack.to_owned(), k);
        if let Some(existing) = sign_groups.get(&key) {
            return existing.clone();
        }
        let sign_name = if layer >= 0 {
            format!("L{layer}.in.{stack}.k{k}")
        } else {
            format!("outer.in.{stack}.k{k}")
        };
        let bits_part = next_part("bits", "U32", vec![k / 32]);
        let parts_map = json!({ "bits": bits_part.key });
        let json_base = json!({
            "kind": "signs",
            "n": k,
            "block": 128,
            "shape": [k],
            "layer": layer,
            "role": "signs",
            "parts": parts_map,
        });
        recs.push(PlannedRec {
            name: sign_name.clone(),
            json_base,
            parts: vec![bits_part],
        });
        sign_groups.insert(key, sign_name.clone());
        sign_name
    };

    let push_linear = |recs: &mut Vec<PlannedRec>,
                           next_part: &mut dyn FnMut(&'static str, &'static str, Vec<usize>) -> PlannedPart,
                           name: String,
                           layer: i64,
                           role: &str,
                           code: &str,
                           shape: [usize; 2],
                           sign_in: String,
                           rot: (u64, u64)| {
        let [n, k] = shape;
        let s_row = next_part("s_row", "F32", vec![n]);
        let out_signs = next_part("out_signs", "U32", vec![n / 32]);
        if code == "plain8" {
            let u8_part = next_part("u8", "U8", vec![n, k]);
            let json_base = json!({
                "kind": "plain8",
                "shape": [n, k],
                "layer": layer,
                "role": role,
                "rot_in": rot.0,
                "rot_out": rot.1,
                "sign_in": sign_in,
                "parts": {
                    "u8": u8_part.key,
                    "s_row": s_row.key,
                    "out_signs": out_signs.key,
                },
            });
            recs.push(PlannedRec {
                name,
                json_base,
                parts: vec![u8_part, s_row, out_signs],
            });
        } else {
            let (words, unit_bits) = fitq2_code_meta(code);
            let streams = next_part("streams", "U32", vec![k / 16, n / 16, words]);
            let json_base = json!({
                "kind": "packed",
                "shape": [n, k],
                "layer": layer,
                "role": role,
                "rot_in": rot.0,
                "rot_out": rot.1,
                "sign_in": sign_in,
                "tile_order": "input_major",
                "effort": "default",
                "code": code,
                "unit": f32::from_bits(unit_bits) as f64,
                "parts": {
                    "streams": streams.key,
                    "s_row": s_row.key,
                    "out_signs": out_signs.key,
                },
            });
            recs.push(PlannedRec {
                name,
                json_base,
                parts: vec![streams, s_row, out_signs],
            });
        }
    };

    let mut applied_rot_override = false;
    let mut routed_seen: BTreeSet<String> = BTreeSet::new();

    for (name, dtype, shape) in &all_tensors {
        if name.ends_with(".qscale_weight") {
            continue;
        }
        let is_mtp_routed = name.starts_with("mtp_layers.0.experts.");
        let is_trunk_routed = name.starts_with("layers.") && name.contains(".experts.");
        if is_trunk_routed || (is_mtp_routed && opts.mtp_routed_fitq2) {
            // Skip `.weight_scale` of MXFP4 fixture; emit one FITQ 2.0 linear per `.weight`.
            if name.ends_with(".weight_scale") {
                continue;
            }
            if !routed_seen.insert(name.clone()) {
                continue;
            }
            let layer_id = fitq2_record_layer(&cfg, name);
            let (expert_idx, proj) = if is_mtp_routed {
                let tail = name.strip_prefix("mtp_layers.0.experts.").unwrap();
                let (e_str, rest) = tail.split_once('.').unwrap();
                (e_str.parse::<usize>().unwrap(), rest.strip_suffix(".weight").unwrap())
            } else {
                let tail = name.strip_prefix("layers.").unwrap();
                let (_, rest) = tail.split_once(".experts.").unwrap();
                let (e_str, tail2) = rest.split_once('.').unwrap();
                (e_str.parse::<usize>().unwrap(), tail2.strip_suffix(".weight").unwrap())
            };
            let moe = &cfg.moe;
            let [n, k] = if proj == "w1" {
                [moe.expert_hidden_dim, moe.expert_latent_dim]
            } else {
                [moe.expert_latent_dim, moe.expert_hidden_dim]
            };
            if opts.exact_routed_name.as_deref() == Some(name.as_str()) {
                let data = next_part("data", "BF16", vec![n, k]);
                let json_base = json!({
                    "kind": "exact",
                    "dtype": "BF16",
                    "shape": [n, k],
                    "layer": layer_id,
                    "role": "expert",
                    "parts": { "data": data.key },
                });
                recs.push(PlannedRec {
                    name: name.clone(),
                    json_base,
                    parts: vec![data],
                });
                continue;
            }
            let codes = opts
                .layer_routed_codes
                .iter()
                .find(|(layer, _)| *layer as i64 == layer_id)
                .map_or(&opts.routed_codes, |(_, codes)| codes);
            let shift = if proj == "w2" { opts.down_code_shift } else { 0 };
            let code = codes[(expert_idx + shift) % codes.len()];
            let stack = if is_mtp_routed { "mtp" } else { "experts" };
            let sign_in = ensure_sign_group(&mut recs, &mut next_part, layer_id, stack, k);
            push_linear(
                &mut recs,
                &mut next_part,
                name.clone(),
                layer_id,
                "expert",
                code,
                [n, k],
                sign_in,
                (128, 128),
            );
            continue;
        }

        if keep_names.contains(name.as_str()) {
            let stem = name.strip_suffix(".weight").unwrap();
            let layer_id = fitq2_record_layer(&cfg, name);
            let role = if name == "output.weight" { "head" } else { "core" };
            let code = opts
                .core_code_overrides
                .iter()
                .find(|(s, _)| s == stem)
                .map(|(_, c)| *c)
                .unwrap_or(opts.core_code);
            if opts.exact_core_stem.as_deref() == Some(stem) || code == "exact" {
                let data = next_part("data", "BF16", shape.clone());
                let json_base = json!({
                    "kind": "exact",
                    "dtype": "BF16",
                    "shape": shape,
                    "layer": layer_id,
                    "role": role,
                    "parts": { "data": data.key },
                });
                recs.push(PlannedRec {
                    name: name.clone(),
                    json_base,
                    parts: vec![data],
                });
                continue;
            }
            let rot = if !applied_rot_override {
                applied_rot_override = true;
                opts.record_rotation_override.unwrap_or((128, 128))
            } else {
                (128, 128)
            };
            let stack = if name.starts_with("mtp_layers.0.") {
                "mtp"
            } else if name.ends_with(".routed_expert_down_proj.weight") {
                "routed_down"
            } else if name.ends_with(".routed_expert_up_proj.weight") {
                "routed_up"
            } else {
                "core"
            };
            let sign_in = ensure_sign_group(&mut recs, &mut next_part, layer_id, stack, shape[1]);
            push_linear(
                &mut recs,
                &mut next_part,
                name.clone(),
                layer_id,
                role,
                code,
                [shape[0], shape[1]],
                sign_in,
                rot,
            );
            continue;
        }

        // Exact tensor (native BF16/F32/U8, vision, or hybrid MXFP4 MTP experts).
        let dtype_static: &'static str = match &**dtype {
            "BF16" => "BF16",
            "F32" => "F32",
            "F16" => "F16",
            "U8" => "U8",
            "I32" => "I32",
            "U32" => "U32",
            other => panic!("unexpected fixture exact dtype {other}"),
        };
        let layer_id = fitq2_record_layer(&cfg, name);
        let data = next_part("data", dtype_static, shape.clone());
        let json_base = json!({
            "kind": "exact",
            "dtype": dtype_static,
            "shape": shape,
            "layer": layer_id,
            "role": "native",
            "parts": { "data": data.key },
        });
        recs.push(PlannedRec {
            name: name.clone(),
            json_base,
            parts: vec![data],
        });
    }

    if let Some(stray) = &opts.extra_stray_record {
        let data = next_part("data", "BF16", vec![cfg.dim]);
        let json_base = json!({
            "kind": "exact",
            "dtype": "BF16",
            "shape": [cfg.dim],
            "layer": 0,
            "role": "stray",
            "parts": { "data": data.key },
        });
        recs.push(PlannedRec {
            name: stray.clone(),
            json_base,
            parts: vec![data],
        });
    }

    // Partition records across 1 or 8 shards so even full-scale Flash keeps shard JSON compact.
    let shard_count = if recs.len() > 4000 { 8 } else { 1 };
    let chunk_len = recs.len().div_ceil(shard_count);
    let mut shards_meta = Vec::with_capacity(shard_count);
    let mut weight_map = serde_json::Map::new();
    let mut tensors_manifest = serde_json::Map::new();

    for (shard_idx, chunk) in recs.chunks(chunk_len).enumerate() {
        let file_name = if shard_count == 1 {
            "model.safetensors".to_owned()
        } else {
            format!("model-{:05}-of-{:05}.safetensors", shard_idx + 1, shard_count)
        };
        let mut header_map = serde_json::Map::new();
        header_map.insert(
            "__metadata__".into(),
            json!({
                "format": "fitq",
                "version": "2.0-dev",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json",
            }),
        );
        let mut cursor = 0u64;
        let mut pad_idx = 0usize;
        let mut placements: Vec<(u64, &PlannedPart)> = Vec::new();
        for rec in chunk {
            let mut rec_json = rec.json_base.clone();
            rec_json["shard"] = json!(shard_idx);
            tensors_manifest.insert(rec.name.clone(), rec_json);
            for part in &rec.parts {
                let needs_align =
                    part.len >= 256 || matches!(part.field, "streams" | "u8" | "s_row");
                if needs_align && cursor % 256 != 0 {
                    let pad_len = 256 - (cursor % 256);
                    header_map.insert(
                        format!("__fitq_pad_{pad_idx}"),
                        json!({
                            "dtype": "U8",
                            "shape": [pad_len],
                            "data_offsets": [cursor, cursor + pad_len],
                        }),
                    );
                    pad_idx += 1;
                    cursor += pad_len;
                }
                let start = cursor;
                let end = cursor + part.len;
                header_map.insert(
                    part.key.clone(),
                    json!({
                        "dtype": part.dtype,
                        "shape": part.shape,
                        "data_offsets": [start, end],
                    }),
                );
                weight_map.insert(part.key.clone(), json!(file_name));
                if opts.populate_payloads {
                    placements.push((start, part));
                }
                cursor = end;
            }
        }

        let base_json = serde_json::to_vec(&header_map).unwrap();
        let mut offset = ((base_json.len() + 8) as u64).next_multiple_of(256);
        let (final_raw, total_bytes) = loop {
            let total = (cursor + offset).next_multiple_of(16384);
            let pad_len = total - offset - cursor;
            let mut raw = if pad_len > 0 {
                let mut v = Vec::with_capacity(base_json.len() + 96);
                v.extend_from_slice(&base_json[..base_json.len() - 1]);
                let suffix = format!(
                    ",\"__fitq_shard_pad\":{{\"data_offsets\":[{cursor},{}],\"dtype\":\"U8\",\"shape\":[{pad_len}]}}}}",
                    cursor + pad_len
                );
                v.extend_from_slice(suffix.as_bytes());
                v
            } else {
                base_json.clone()
            };
            let needed = ((raw.len() + 8) as u64).next_multiple_of(256);
            if needed == offset {
                raw.resize((offset - 8) as usize, b' ');
                break (raw, total);
            }
            offset = needed;
        };

        let mut f = std::fs::File::create(dir.join(&file_name)).unwrap();
        f.write_all(&(final_raw.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&final_raw).unwrap();
        f.set_len(total_bytes).unwrap();
        if opts.populate_payloads {
            for (start, part) in placements {
                f.seek(SeekFrom::Start(offset + start)).unwrap();
                let mut buf = vec![0u8; part.len as usize];
                match part.field {
                    "s_row" => {
                        let count = part.shape[0];
                        for i in 0..count {
                            let sign = if i % 3 == 0 { -1.0f32 } else { 1.0f32 };
                            let mag = ((i + part.part_id as usize) % 29 + 1) as f32 * 0.0625;
                            let val = sign * mag;
                            buf[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                        }
                    }
                    "bits" | "out_signs" => {
                        let words = (part.len as usize) / 4;
                        for w in 0..words {
                            let v = 0xA55A_3C3Cu32
                                ^ part.part_id.wrapping_mul(0x9E37_79B9)
                                ^ (w as u32).wrapping_mul(0x0101_0101);
                            buf[w * 4..w * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    "streams" => {
                        let words = (part.len as usize) / 4;
                        for w in 0..words {
                            let v = 0x1357_9BDFu32
                                .wrapping_add(part.part_id.wrapping_mul(17))
                                .wrapping_add((w as u32).wrapping_mul(31));
                            buf[w * 4..w * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    "u8" => {
                        for (i, b) in buf.iter_mut().enumerate() {
                            *b = 1 + ((i.wrapping_mul(13) + part.part_id as usize * 7) % 251) as u8;
                        }
                    }
                    _ => {
                        // Exact BF16 / F32 / U8 payload: deterministic non-zero finite values.
                        match part.dtype {
                            "F32" => {
                                for i in 0..(part.len as usize / 4) {
                                    let val = ((i % 19) as f32 + 1.0) * 0.125;
                                    buf[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                                }
                            }
                            "BF16" => {
                                for i in 0..(part.len as usize / 2) {
                                    // Normal finite BF16 around 1.0..1.9375 (0x3F80..0x3FF8).
                                    let bits = 0x3F80u16 | (((i + part.part_id as usize) as u16 & 0x0F) << 3);
                                    buf[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                                }
                            }
                            _ => {
                                for (i, b) in buf.iter_mut().enumerate() {
                                    *b = 1 + ((i + part.part_id as usize) % 251) as u8;
                                }
                            }
                        }
                    }
                }
                f.write_all(&buf).unwrap();
            }
        }
        shards_meta.push(json!({
            "file": file_name,
            "bytes": total_bytes,
            "data_offset": offset,
            "sha256": "0".repeat(64),
        }));
    }

    let weights_sha256 = "fixture-nemochonk-fitq2-identity";
    let mut meta = json!({
        "snapshot": "2.0-dev",
        "partial": null,
        "names": {
            "embedding": "tok_embeddings.weight",
            "experts": "experts",
            "head": "output.weight",
            "layers": "layers.",
        },
        "shards": shards_meta,
        "weights_sha256": weights_sha256,
    });
    if let Some(a8) = opts.a8_block_size {
        meta["a8_block_size"] = match a8 {
            None => Value::Null,
            Some(n) => json!(n),
        };
    }
    let manifest_root = json!({
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": meta,
        "tensors": tensors_manifest,
    });
    std::fs::write(
        dir.join("fitq_manifest.json"),
        serde_json::to_vec(&manifest_root).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({ "metadata": {}, "weight_map": weight_map })).unwrap(),
    )
    .unwrap();

    // `cuteafd.json` (`cuteafd-fitq-v1`) with optional `reply_ref` keyed by trunk `block_idx`.
    let source = json!({
        "repo": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
        "revision": "418b84aa0a1f4c912fe220f544f515a44b259389",
    });
    let mut addendum = json!({
        "schema": "cuteafd-fitq-v1",
        "base": { "weights_sha256": weights_sha256 },
        "source": source,
        "reply_ref": null,
    });
    if let Some(layers) = &opts.reply_ref_layers {
        let mut sidecar = Vec::with_capacity(layers.len() * 2);
        for &layer in layers {
            let (mean_name, rows_name) =
                cuteafd_loader_placement::plan::checkpoint::mc::ReplyRef::tensor_names(layer);
            sidecar.push(t(mean_name, "F32", &[cfg.moe.num_experts, cfg.moe.expert_hidden_dim]));
            sidecar.push(t(rows_name, "I32", &[cfg.moe.num_experts]));
        }
        let sidecar_file = cuteafd_loader_placement::plan::checkpoint::mc::REPLY_REF_FILE;
        let sidecar_path = dir.join(sidecar_file);
        write_safetensors(&sidecar_path, &sidecar);
        let sidecar_sha = sha256_hex(&std::fs::read(&sidecar_path).unwrap());
        addendum["reply_ref"] = json!({
            "schema": cuteafd_loader_placement::plan::checkpoint::mc::REPLY_REF_SCHEMA,
            "file": sidecar_file,
            "sha256": sidecar_sha,
            "source": source,
            "layers": layers,
            "experts": cfg.moe.num_experts,
            "intermediate": cfg.moe.expert_hidden_dim,
            "dtype": "F32",
            "min_rows": 64,
            "calibration": {
                "dataset": {
                    "repo_id": "test/calibration",
                    "revision": "0123456789012345678901234567890123456789",
                    "sha256sums_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                },
                "tokens": 65536,
                "method": cuteafd_loader_placement::plan::checkpoint::mc::REPLY_REF_METHOD,
                "producer": { "commit": "0123456789abcdef0123456789abcdef01234567" }
            }
        });
    }
    std::fs::write(
        dir.join("cuteafd.json"),
        serde_json::to_vec(&addendum).unwrap(),
    )
    .unwrap();
    cfg
}

/// Options controlling a synthetic NemoChonk FITQ 2.0 AOT program bank (`PROGRAMS.json` +
/// adjacent `exl3/exl3-nemochonk_{nano,flash}-k<tiers>-fitq/` RTX and Spark manifests).
#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Clone)]
pub struct Fitq2BankFixtureOpts {
    pub rtx_worlds: Vec<usize>,
    pub spark_worlds: Vec<usize>,
    pub include_mtp: bool,
    /// `families.dense_trellis_k6.fitq_abi` (`Some(1)` for the fixed ABI, `Some(2)` or `None` for a mismatched or missing version).
    pub dense_family_abi: Option<u64>,
    /// Per-program `geometry.fitq_abi` on native dense programs.
    pub dense_program_abi: Option<u64>,
    /// `fitq_abi` on routed `v41_exl3.json` manifests (`Some(1)` for the fixed ABI, `Some(2)` or `None` for a mismatched or missing version).
    pub routed_abi: Option<u64>,
    /// Option-C `fitq2_routed_layout` tag on routed `v41_exl3.json` manifests
    /// (`Some("option_c_input_major")` or `Some("option_c_n64_major")`, `None` for pre-C6).
    pub routed_layout: Option<&'static str>,
    /// Whether to emit `-ragged` sibling exports (`m{cap}-ragged`) on RTX layouts (`None` follows
    /// `catalog.has_ragged_trunk_layers()`, `Some(false)` tests fail-closed missing ragged bank).
    pub include_ragged: Option<bool>,
}

#[cfg(any(test, feature = "test-support"))]
impl Default for Fitq2BankFixtureOpts {
    fn default() -> Self {
        Self {
            rtx_worlds: vec![1],
            spark_worlds: Vec::new(),
            include_mtp: true,
            dense_family_abi: Some(1),
            dense_program_abi: Some(1),
            routed_abi: Some(1),
            routed_layout: Some("option_c_input_major"),
            include_ragged: None,
        }
    }
}

/// Runtime host ELF64 `e_machine` constant (`62 = EM_X86_64`, `183 = EM_AARCH64`).
#[cfg(any(test, feature = "test-support"))]
pub const HOST_ELF_MACHINE: u16 = {
    #[cfg(target_arch = "x86_64")]
    {
        62
    }
    #[cfg(target_arch = "aarch64")]
    {
        183
    }
};

/// Build a minimal structurally valid Linux ELF64 little-endian `ET_DYN` shared object
/// (64-byte `Elf64_Ehdr` + 56-byte `PT_LOAD` `Elf64_Phdr` covering bytes `0..192` +
/// 56-byte `PT_DYNAMIC` `Elf64_Phdr` pointing to a 16-byte `DT_NULL` entry at `176..192`)
/// for `e_machine` (`62 = EM_X86_64`, `183 = EM_AARCH64`).
#[cfg(any(test, feature = "test-support"))]
pub fn synthetic_elf64_shared_object(e_machine: u16) -> Vec<u8> {
    let mut bytes = vec![0u8; 192];
    // e_ident: \x7fELF, ELFCLASS64 (2), ELFDATA2LSB (1), EV_CURRENT (1)
    bytes[0..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
    bytes[4] = 2;
    bytes[5] = 1;
    bytes[6] = 1;
    // e_type = ET_DYN (3), e_machine, e_version = EV_CURRENT (1)
    bytes[16..18].copy_from_slice(&3u16.to_le_bytes());
    bytes[18..20].copy_from_slice(&e_machine.to_le_bytes());
    bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
    // e_phoff = 64, e_shoff = 0, e_ehsize = 64, e_phentsize = 56, e_phnum = 2
    bytes[32..40].copy_from_slice(&64u64.to_le_bytes());
    bytes[52..54].copy_from_slice(&64u16.to_le_bytes());
    bytes[54..56].copy_from_slice(&56u16.to_le_bytes());
    bytes[56..58].copy_from_slice(&2u16.to_le_bytes());
    // Program header 0 at 64..120: PT_LOAD (1), PF_R|PF_X (5), p_offset=0, p_filesz=192, p_memsz=192, p_align=4096
    bytes[64..68].copy_from_slice(&1u32.to_le_bytes());
    bytes[68..72].copy_from_slice(&5u32.to_le_bytes());
    bytes[96..104].copy_from_slice(&192u64.to_le_bytes());
    bytes[104..112].copy_from_slice(&192u64.to_le_bytes());
    bytes[112..120].copy_from_slice(&4096u64.to_le_bytes());
    // Program header 1 at 120..176: PT_DYNAMIC (2), PF_R|PF_W (6), p_offset=176, p_vaddr=176,
    // p_paddr=176, p_filesz=16, p_memsz=16, p_align=8 (pointing to 16-byte DT_NULL at 176..192)
    bytes[120..124].copy_from_slice(&2u32.to_le_bytes());
    bytes[124..128].copy_from_slice(&6u32.to_le_bytes());
    bytes[128..136].copy_from_slice(&176u64.to_le_bytes());
    bytes[136..144].copy_from_slice(&176u64.to_le_bytes());
    bytes[144..152].copy_from_slice(&176u64.to_le_bytes());
    bytes[152..160].copy_from_slice(&16u64.to_le_bytes());
    bytes[160..168].copy_from_slice(&16u64.to_le_bytes());
    bytes[168..176].copy_from_slice(&8u64.to_le_bytes());
    bytes
}

/// Extend one test-bank policy with the fused dense prefill ABI used by the exporter.
#[cfg(any(test, feature = "test-support"))]
pub fn dense_prefill_entry(policy: &mut serde_json::Value) -> serde_json::Value {
    use serde_json::json;
    let name = format!("{}_a8", policy["native_program"].as_str().unwrap());
    policy["a8_program"] = json!(name);
    let k = policy["input_features"].as_u64().unwrap() as usize;
    let cap = crate::families::nemochonk::workspace::A8_PREFILL_ROWS;
    let pointers = ["x", "suh", "payload", "scratch", "output"].map(|name| json!({"name": name}));
    json!({
        "name": format!("dense_trellis_k6_{name}"), "capacity_rows": cap,
        "pointers": pointers,
        "scalars": [{"type": "int32"}, {"type": "int32"}],
        "scratch_bytes_at_capacity": {"scratch": cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(cap, k).unwrap()},
        "geometry": {
            "abi_version": 1, "fitq_abi": 1, "input_features": k, "output_features": policy["output_features"],
            "bits": policy["bits"], "codebook": policy["codebook"], "sharded_side": policy["sharded_side"],
            "rotation_count": 1, "max_rows": cap, "exact_row_cap": cap, "input_dtype": "bf16",
            "activation_precision": "int8_k128", "fused_h128_ingress": true
        }
    })
}

/// Write a complete synthetic NemoChonk FITQ 2.0 AOT program bank (`share/PROGRAMS.json` +
/// `share/exl3/exl3-nemochonk_{nano,flash}-k<tiers>-fitq/{rtx-tp*,tp*-rank*}/m*/v41_exl3.json`)
/// for testing C5/C6 bank verification and pre-C5/C6 fail-closed refusal.
#[cfg(any(test, feature = "test-support"))]
pub fn write_synthetic_nemochonk_fitq2_program_bank(
    kit_root: &Path,
    cfg: &NemoChonkConfig,
    catalog: &crate::families::nemochonk::fitq2::Fitq2Catalog,
    opts: &Fitq2BankFixtureOpts,
) -> std::path::PathBuf {
    use cuteafd_loader_io::formats::{
        dense_trellis::TrellisSide, exl3_storage::Exl3Codebook, fitq2::slots::SlotClass,
    };
    use std::collections::BTreeSet;

    let share = kit_root.join("share");
    std::fs::create_dir_all(&share).unwrap();

    // 1. Collect every unique dense core projection geometry across requested RTX TP worlds.
    let mut dense_shapes = BTreeSet::<(usize, usize, usize, usize, &'static str, bool)>::new();
    for &ranks in &opts.rtx_worlds {
        let head_gpu = crate::families::nemochonk::weights::head_rank(ranks);
        for rank in 0..ranks {
            for (stem, proj) in &catalog.core_projections {
                let Some(p) =
                    crate::families::nemochonk::weights::part(cfg, &format!("{stem}.weight"))
                else {
                    continue;
                };
                let is_mtp = p == crate::families::nemochonk::weights::Part::MtpCore;
                let is_head = stem == "output";
                if is_mtp && (!opts.include_mtp || !catalog.has_mtp) {
                    continue;
                }
                if !is_mtp && !crate::families::nemochonk::weights::is_trunk_core(p) {
                    continue;
                }
                if is_mtp && rank != head_gpu {
                    continue;
                }
                let (k, n, side) = if is_mtp {
                    (proj.shape[1], proj.stored_outputs, 1usize)
                } else {
                    let Some(sh) = crate::families::nemochonk::weights::share_for_mode(
                        cfg,
                        p,
                        ranks,
                        catalog.core_mode,
                    ) else {
                        continue;
                    };
                    match sh {
                        crate::families::nemochonk::weights::Share::Whole(owner)
                            if owner != rank =>
                        {
                            continue;
                        }
                        crate::families::nemochonk::weights::Share::Whole(_)
                        | crate::families::nemochonk::weights::Share::Replicated => {
                            (proj.shape[1], proj.stored_outputs, 1usize)
                        }
                        crate::families::nemochonk::weights::Share::Split => {
                            let wl = crate::families::nemochonk::core::weight_layout(
                                proj, rank, ranks,
                            )
                            .unwrap();
                            let side = if wl.side == TrellisSide::Input { 2 } else { 1 };
                            (wl.shape[1], wl.shape[0], side)
                        }
                    }
                };
                let width = proj.width();
                let book = proj.codebook.native_name(proj.bits);
                dense_shapes.insert((k, n, side, width, book, is_head));
            }
        }
    }

    let mut row_policies = Vec::new();
    let mut programs = Vec::new();
    let mut seen_programs = BTreeSet::new();
    let mut push_program = |name: String, cap: usize, srow: Option<u64>, k_order: Option<&str>| {
        if seen_programs.insert(name.clone()) {
            let mut geom = serde_json::Map::new();
            if let Some(bytes) = srow {
                geom.insert("fitq_abi".into(), json!(bytes));
            }
            if let Some(order) = k_order {
                geom.insert("k_order".into(), json!(order));
            }
            programs.push(json!({
                "name": name,
                "capacity_rows": cap,
                "pointers": [{"name": "a"}],
                "scalars": [{"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": Value::Object(geom),
            }));
        }
    };
    for &(k, n, side, width, book, is_head) in &dense_shapes {
        let out_dt = if is_head { "f32" } else { "bf16" };
        let is_fitq = book.starts_with("fitq_");
        let native = format!("trellis_nemochonk_k{k}_n{n}_s{side}_{book}");
        let native_input = if is_fitq {
            format!("trellis_input_k{k}_bf16_fitq2")
        } else {
            format!("trellis_input_k{k}_bf16")
        };
        let output_program = format!("trellis_output_n{n}_{out_dt}");
        row_policies.push(json!({
            "shape": format!("nemochonk_k{k}_n{n}_s{side}"),
            "input_features": k,
            "output_features": n,
            "sharded_side": side,
            "bits": width,
            "codebook": book,
            "native_program": native,
            "native_input": native_input,
            "output_program": output_program,
        }));
        push_program(
            format!("dense_trellis_k6_{native}"),
            4096,
            opts.dense_program_abi,
            None,
        );
        push_program(
            format!("dense_trellis_k6_{native_input}"),
            4096,
            None,
            is_fitq.then_some("fitq2"),
        );
        push_program(format!("dense_trellis_k6_{output_program}"), 4096, None, None);
    }

    for policy in &mut row_policies {
        if policy["output_program"].as_str().unwrap().ends_with("_bf16") {
            programs.push(dense_prefill_entry(policy));
        }
    }
    let mut dense_family = serde_json::Map::new();
    dense_family.insert("abi_version".into(), json!(1));
    if let Some(bytes) = opts.dense_family_abi {
        dense_family.insert("fitq_abi".into(), json!(bytes));
    }
    dense_family.insert("row_policies".into(), Value::Array(row_policies));
    let programs_json = share.join("PROGRAMS.json");
    std::fs::write(
        &programs_json,
        serde_json::to_vec_pretty(&json!({
            "families": {
                "dense_trellis_k6": Value::Object(dense_family),
            },
            "programs": programs,
        }))
        .unwrap(),
    )
    .unwrap();

    // 2. Write routed ungated clamped_relu2 `v41_exl3.json` manifests + runtime-required
    //    artifacts (`libcuteafd_exl3.so`, `trellis_lut.bin`, `routes/v41_exl3_routes.json`,
    //    `routes/libv41_exl3_routes.so`) for RTX, MTP, and Spark exports.
    let family = super::exl3_package_family(cfg).expect("Nano or Flash geometry for bank fixture");
    let hidden = cfg.moe.expert_latent_dim;
    let inter = cfg.moe.expert_hidden_dim;
    let experts = cfg.moe.num_experts;
    let topk = cfg.moe.num_experts_per_tok;
    let lut_bytes = vec![0xA5u8; 4096];
    let lut_sha256 = cuteafd_core::reply_ref_table::table_sha256_hex(&lut_bytes);

    // The exports are `#1053` slot-class binaries (native info version 4).
    let emit_ragged = opts
        .include_ragged
        .unwrap_or_else(|| catalog.has_ragged_trunk_layers());
    let write_routed_layout = |class: SlotClass, layout_name: &str, width: usize, compiled_experts: usize, compute: [u64; 2], with_ragged: bool| {
        let pkg_tiers = class.menu();
        let pkg_name = Exl3Codebook::FitqF32.package_name(family, pkg_tiers);
        let pkg_root = share.join("exl3").join(&pkg_name);
        let elf_bytes =
            synthetic_elf64_shared_object(if compute == [12, 1] { 183 } else { HOST_ELF_MACHINE });
        let ragged_modes: &[bool] = if with_ragged { &[false, true] } else { &[false] };
        for &is_ragged in ragged_modes {
        for &cap in &cuteafd_core::EXL3_CAPACITIES {
            let cap_usize = cap as usize;
            let routed = cap_usize * topk;
            let export_name = if is_ragged { format!("m{cap}-ragged") } else { format!("m{cap}") };
            let dir = pkg_root.join(layout_name).join(export_name);
            let routes_dir = dir.join("routes");
            std::fs::create_dir_all(&routes_dir).unwrap();
            std::fs::write(dir.join("libcuteafd_exl3.so"), &elf_bytes).unwrap();
            std::fs::write(dir.join("trellis_lut.bin"), &lut_bytes).unwrap();
            let route_manifest_bytes = serde_json::to_vec_pretty(&json!({
                "schema": "cuteafd.v41-exl3-routes.v1",
                "capacity": cap,
            }))
            .unwrap();
            let route_sha256 =
                cuteafd_core::reply_ref_table::table_sha256_hex(&route_manifest_bytes);
            std::fs::write(routes_dir.join("v41_exl3_routes.json"), &route_manifest_bytes)
                .unwrap();
            std::fs::write(routes_dir.join("libv41_exl3_routes.so"), &elf_bytes).unwrap();
            let is_rtx = compute == [12, 0];
            let (out_dtype, out_torch_dtype, out_elem_bytes) = if is_rtx {
                ("fp32", "torch.float32", 4usize)
            } else {
                ("bf16", "torch.bfloat16", 2usize)
            };
            let mut doc = json!({
                "schema": "cuteafd.v41-exl3-aot.v1",
                "compute": compute,
                "sms": if compute == [12, 1] { 48 } else { 188 },
                "physical_sms": if compute == [12, 1] { 48 } else { 188 },
                "capacity": cap,
                "decode_capacity": cap <= 128,
                "hidden": hidden,
                "intermediate": width,
                "experts": compiled_experts,
                "top_k": topk,
                "output_dtype": out_dtype,
                "input_format": "bf16",
                "activation": "clamped_relu2",
                "codebook": "fitq",
                "bits": pkg_tiers,
                "swiglu_limit": cfg.squared_relu_tanh_clamp_scale,
                "sparkinfer_revision": "test",
                "direct": false,
                "route_block": 8,
                "warp_specialized": false,
                "descriptor_rows": 3,
                "row_addresses": false,
                "tile": [64, 256, 64, 256],
                "blocks_per_sm": 1,
                "trellis_lut": {
                    "file": "trellis_lut.bin",
                    "bytes": lut_bytes.len(),
                    "sha256": lut_sha256,
                },
                "route_preparation": {
                    "manifest": "routes/v41_exl3_routes.json",
                    "sha256": route_sha256,
                },
                "objects": [
                    {
                        "label": "v41_exl3_core",
                        "pointer_slots": ["up_suh_ptr"],
                        "scalar_slots": ["active_m"]
                    },
                    {
                        "label": "v41_exl3_sum",
                        "pointer_slots": ["fc2_ptr", "output_ptr"],
                        "scalar_slots": ["active_m"]
                    }
                ],
                "buffers": {
                    "rotation_gate": {
                        "shape": [routed, hidden],
                        "dtype": "torch.float16",
                        "bytes": routed * hidden * 2,
                        "allocation": "rotation_gate",
                        "zero_on_create": false
                    },
                    "rotation_up": {
                        "shape": [routed, hidden],
                        "dtype": "torch.float16",
                        "bytes": routed * hidden * 2,
                        "allocation": "rotation_gate",
                        "zero_on_create": false
                    },
                    "fc1": {
                        "shape": [routed, width],
                        "dtype": "torch.float16",
                        "bytes": routed * width * 2,
                        "allocation": "fc1",
                        "zero_on_create": false
                    },
                    "activated": {
                        "shape": [routed, width],
                        "dtype": "torch.float16",
                        "bytes": routed * width * 2,
                        "allocation": "activated",
                        "zero_on_create": false
                    },
                    "fc2": {
                        "shape": [routed, hidden],
                        "dtype": "torch.float16",
                        "bytes": routed * hidden * 2,
                        "allocation": "rotation_gate",
                        "zero_on_create": false
                    },
                    "output": {
                        "shape": [cap_usize, hidden],
                        "dtype": out_torch_dtype,
                        "bytes": cap_usize * hidden * out_elem_bytes,
                        "allocation": "output",
                        "zero_on_create": false
                    },
                    "workspace": {
                        "shape": [194],
                        "dtype": "torch.int32",
                        "bytes": 776,
                        "allocation": "workspace",
                        "zero_on_create": true
                    }
                }
            });
            if let Some(bytes) = opts.routed_abi {
                doc["fitq_abi"] = json!(bytes);
            }
            if let Some(layout) = opts.routed_layout {
                doc["fitq2_routed_layout"] = json!(layout);
            }
            let mut pointers: Vec<String> =
                ["rotation_input_ptr", "rotation_gate", "rotation_up"].map(Into::into).into();
            for slot in 0..4 {
                for field in ["w13", "w2", "w13_scales", "w2_scales", "w13_global", "w2_global"] {
                    pointers.push(format!("t{slot}_{field}_ptr"));
                }
            }
            pointers.extend(["fc1", "activated", "fc2", "packed_route_indices", "raw_topk_ids",
                "block_expert_ids", "packed_route_count", "descriptor_map_ptr", "global_to_combined_ptr",
                "topk_weights_ptr", "fc1_scratch", "fc2_scratch", "workspace", "intermediate_rotations_ptr",
                "gate_suh_ptr", "up_suh_ptr", "trellis_lut_ptr"].map(String::from));
            let mut scalars: Vec<String> = ["total_experts", "active_m", "grid_x"].map(Into::into).into();
            for name in ["code", "gate_experts", "up_experts", "fc2_experts"] {
                scalars.extend((0..4).map(|slot| format!("tier{slot}_{name}")));
            }
            scalars.push("route_num_experts".into());
            let tile_order = if is_ragged {
                "input_major"
            } else {
                match opts.routed_layout {
                    Some("option_c_n64_major") => "n64_major",
                    _ => "input_major",
                }
            };
            if is_ragged {
                doc["ragged"] = json!(true);
                doc["fitq2_routed_layout"] = json!("option_c_input_major");
                if cap <= 128 {
                    doc["tile"] = json!([64, 128, 64, 128]);
                }
                pointers.push("ragged_map_ptr".into());
            }
            doc["route_block"] = json!(if cap > 128 { 64 } else { 8 });
            doc["warp_specialized"] = json!(cap > 128);
            doc["native_info_version"] = json!(4);
            doc["fitq2_slots"] = slot_record(class, a16_slot_kernel(cap), tile_order);
            doc["objects"][0]["pointer_slots"] = json!(pointers);
            doc["objects"][0]["scalar_slots"] = json!(scalars);
            std::fs::write(
                dir.join("v41_exl3.json"),
                serde_json::to_vec_pretty(&doc).unwrap(),
            )
            .unwrap();
        }
        }
    };

    let trunk = catalog.routed.class;
    for &rtx in &opts.rtx_worlds {
        write_routed_layout(trunk, &format!("rtx-tp{rtx}"), inter / rtx, experts, [12, 0], emit_ragged);
    }
    if opts.include_mtp && catalog.has_mtp && catalog.mtp_routed_is_fitq2 {
        write_routed_layout(draft_slot_class(catalog), "rtx-tp1", inter, experts, [12, 0], catalog.mtp_is_ragged);
    }
    for &sparks in &opts.spark_worlds {
        if sparks == 0 {
            continue;
        }
        let split = cuteafd_core::tp_units::fitq_spark_split(sparks, inter)
            .expect("synthetic bank requires 1..=8 Spark world");
        let compiled_experts =
            cuteafd_core::tp_units::fitq_ep_compiled_experts(experts, split.ep)
                .expect("synthetic bank EP compiled experts");
        for rank in 0..sparks {
            write_routed_layout(
                trunk,
                &format!("tp{sparks}-rank{rank}"),
                split.width,
                compiled_experts,
                [12, 1],
                emit_ragged,
            );
        }
    }

    programs_json
}

/// Add synthetic slot `m{1,16,64}-a8-decode` routed exports to every installed layout of the trunk's and the
/// drafter's packages, the cards' and the Sparks' (`activations = "a8"`, `a8_decode = true`, the INT8 decode
/// kernel's `fitq2_slots` record, no `route_block`, plus ELF64 libraries, LUT, and route manifests)
/// alongside an existing synthetic FITQ 2.0 bank written by
/// [`write_synthetic_nemochonk_fitq2_program_bank`].
#[cfg(any(test, feature = "test-support"))]
pub fn add_synthetic_nemochonk_fitq2_a8_decode_exports(
    kit_root: &Path,
    cfg: &NemoChonkConfig,
    catalog: &crate::families::nemochonk::fitq2::Fitq2Catalog,
) {
    use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotKernel};
    use cuteafd_loader_io::Exl3Codebook;
    use cuteafd_loader_placement::plan::fitq_decode;

    let share = kit_root.join("share");
    let family = super::exl3_package_family(cfg).expect("Nano or Flash geometry for bank fixture");
    let hidden = cfg.moe.expert_latent_dim;
    let topk = cfg.moe.num_experts_per_tok;

    let add_layout = |class: SlotClass, layout_dir: &Path| {
        let layout_name = layout_dir.file_name().unwrap().to_str().unwrap();
        let base_dir = layout_dir.join("m1");
        let base_doc: Value = serde_json::from_slice(
            &std::fs::read(base_dir.join("v41_exl3.json")).expect("base m1 manifest"),
        )
        .unwrap();
        let width = base_doc["intermediate"].as_u64().unwrap() as usize;
        let elf_bytes = std::fs::read(base_dir.join("libcuteafd_exl3.so")).unwrap();
        let lut_bytes = std::fs::read(base_dir.join("trellis_lut.bin")).unwrap();
        let route_elf_bytes = std::fs::read(base_dir.join("routes/libv41_exl3_routes.so")).unwrap();

        let modes: &[bool] = if layout_dir.join("m1-ragged").is_dir() { &[false, true] } else { &[false] };
        for &is_ragged in modes {
        for cap in fitq_decode::ROUTED_CAPACITIES {
            let cap_usize = cap as usize;
            let routed = cap_usize * topk;
            let dir = layout_dir.join(if is_ragged {
                format!("m{cap}-a8-decode-ragged")
            } else {
                format!("m{cap}-a8-decode")
            });
            let routes_dir = dir.join("routes");
            std::fs::create_dir_all(&routes_dir).unwrap();
            std::fs::write(dir.join("libcuteafd_exl3.so"), &elf_bytes).unwrap();
            std::fs::write(dir.join("trellis_lut.bin"), &lut_bytes).unwrap();
            let route_manifest_bytes = serde_json::to_vec_pretty(&json!({
                "schema": "cuteafd.v41-exl3-routes.v1",
                "capacity": cap,
            }))
            .unwrap();
            let route_sha256 =
                cuteafd_core::reply_ref_table::table_sha256_hex(&route_manifest_bytes);
            std::fs::write(
                routes_dir.join("v41_exl3_routes.json"),
                &route_manifest_bytes,
            )
            .unwrap();
            std::fs::write(routes_dir.join("libv41_exl3_routes.so"), &route_elf_bytes).unwrap();

            let mut doc = base_doc.clone();
            doc["capacity"] = json!(cap);
            doc["decode_capacity"] = json!(true);
            doc["activations"] = json!("a8");
            doc["a8_decode"] = json!(true);
            let tile_order = if is_ragged {
                "input_major".to_owned()
            } else {
                doc["fitq2_slots"]["tile_order"].as_str().unwrap().to_owned()
            };
            if is_ragged {
                doc["ragged"] = json!(true);
                doc["fitq2_routed_layout"] = json!("option_c_input_major");
                doc["objects"][0]["pointer_slots"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!("ragged_map_ptr"));
            }
            doc["fitq2_slots"] = slot_record(class, SlotKernel::A8Decode, &tile_order);
            doc.as_object_mut().unwrap().remove("route_block");
            doc["route_preparation"]["sha256"] = json!(route_sha256);
            for (name, cols, elem_bytes, shape_rows) in [
                ("rotation_gate", hidden, 2usize, routed),
                ("rotation_up", hidden, 2usize, routed),
                ("fc1", width, 2usize, routed),
                ("activated", width, 2usize, routed),
                ("fc2", hidden, 2usize, routed),
                ("output", hidden, if layout_name.starts_with("rtx-") { 4 } else { 2 }, cap_usize),
            ] {
                doc["buffers"][name]["shape"] = json!([shape_rows, cols]);
                doc["buffers"][name]["bytes"] = json!(shape_rows * cols * elem_bytes);
            }
            std::fs::write(
                dir.join("v41_exl3.json"),
                serde_json::to_vec_pretty(&doc).unwrap(),
            )
            .unwrap();
        }
        }
    };

    let mut classes = vec![catalog.routed.class];
    if catalog.has_mtp && catalog.mtp_routed_is_fitq2 && draft_slot_class(catalog) != catalog.routed.class {
        classes.push(draft_slot_class(catalog));
    }
    for class in classes {
        let pkg = share.join("exl3").join(Exl3Codebook::FitqF32.package_name(family, class.menu()));
        let Ok(layouts) = std::fs::read_dir(&pkg) else { continue };
        for layout in layouts {
            add_layout(class, &layout.unwrap().path());
        }
    }
}

/// Add the INT8 prefill exports (`m<capacity>-a8` above 128 rows) to every layout of a bank that
/// [`write_synthetic_nemochonk_fitq2_program_bank`] wrote: the 16-bit export of the capacity with INT8 activations,
/// the INT8 prefill kernel's `fitq2_slots` record, its buffers and its `fitq_ws_a8` record.
#[cfg(any(test, feature = "test-support"))]
pub fn add_synthetic_nemochonk_fitq2_a8_prefill_exports(
    kit_root: &Path,
    cfg: &NemoChonkConfig,
    catalog: &crate::families::nemochonk::fitq2::Fitq2Catalog,
) {
    use cuteafd_loader_io::formats::fitq2::slots::SlotKernel;
    use cuteafd_loader_io::Exl3Codebook;

    let family = super::exl3_package_family(cfg).expect("Nano or Flash geometry for bank fixture");
    let mut classes = vec![catalog.routed.class];
    if catalog.has_mtp && catalog.mtp_routed_is_fitq2 && draft_slot_class(catalog) != catalog.routed.class {
        classes.push(draft_slot_class(catalog));
    }
    for class in classes {
        let pkg = kit_root.join("share/exl3").join(Exl3Codebook::FitqF32.package_name(family, class.menu()));
        let Ok(layouts) = std::fs::read_dir(&pkg) else { continue };
        for layout in layouts {
            let layout = layout.unwrap().path();
            let spark = !layout.file_name().unwrap().to_str().unwrap().starts_with("rtx-");
            let modes: &[bool] = if layout.join("m1-ragged").is_dir() { &[false, true] } else { &[false] };
            for &is_ragged in modes {
            for capacity in cuteafd_core::EXL3_CAPACITIES.into_iter().filter(|&capacity| capacity > 128) {
                let (base, dir) = (
                    layout.join(format!("m{capacity}")),
                    layout.join(if is_ragged {
                        format!("m{capacity}-a8-ragged")
                    } else {
                        format!("m{capacity}-a8")
                    }),
                );
                std::fs::create_dir_all(dir.join("routes")).unwrap();
                for file in ["libcuteafd_exl3.so", "trellis_lut.bin", "routes/v41_exl3_routes.json", "routes/libv41_exl3_routes.so"] {
                    std::fs::copy(base.join(file), dir.join(file)).unwrap();
                }
                let mut doc: Value = serde_json::from_slice(&std::fs::read(base.join("v41_exl3.json")).unwrap()).unwrap();
                let width = doc["intermediate"].as_u64().unwrap();
                let tile_order = if is_ragged {
                    "input_major".to_owned()
                } else {
                    doc["fitq2_slots"]["tile_order"].as_str().unwrap().to_owned()
                };
                doc["activations"] = json!("a8");
                doc["fitq2_slots"] = slot_record(class, SlotKernel::A8Prefill, &tile_order);
                let [buffers, contract] =
                    crate::families::nemochonk::workspace::a8_prefill_export_records(cfg, width, capacity, spark).unwrap();
                doc["buffers"] = buffers;
                doc["fitq_ws_a8"] = contract;
                if is_ragged {
                    doc["ragged"] = json!(true);
                    doc["fitq2_routed_layout"] = json!("option_c_input_major");
                }
                // The core writes the token sums itself, with the layer's `down_svh` and the certified shift.
                let core = &mut doc["objects"][0];
                core["pointer_slots"].as_array_mut().unwrap().extend([json!("down_svh_ptr"), json!("output_ptr")]);
                if is_ragged {
                    core["pointer_slots"].as_array_mut().unwrap().push(json!("ragged_map_ptr"));
                }
                core["scalar_slots"].as_array_mut().unwrap().push(json!("accum_shift"));
                std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
            }
            }
        }
    }
}

/// The slot class of the MTP drafter's package (the trunk's unless its codes need another).
#[cfg(any(test, feature = "test-support"))]
fn draft_slot_class(
    catalog: &crate::families::nemochonk::fitq2::Fitq2Catalog,
) -> cuteafd_loader_io::formats::fitq2::slots::SlotClass {
    let tiers = catalog.routed_manifest.draft_decoder_tiers();
    cuteafd_loader_io::formats::fitq2::slots::SlotClass::ALL.into_iter().find(|class| class.menu() == tiers)
        .expect("a slot class menu")
}

#[cfg(test)]
fn slots(class: cuteafd_loader_io::formats::fitq2::slots::SlotClass) -> cuteafd_loader_io::formats::fitq2::slots::SlotPrograms {
    // C6 has no ungated body.
    cuteafd_loader_io::formats::fitq2::slots::SlotPrograms { class, c6_decode: false }
}

/// A two-tier MUL1 package of NemoChonk, whose programs have no absent-slot guard.
#[cfg(test)]
fn two_tier_backend() -> crate::families::nemochonk::weights::RoutedBackend {
    crate::families::nemochonk::weights::RoutedBackend::Exl3 {
        codebook: cuteafd_loader_io::Exl3Codebook::Mul1,
        tiers: vec![4, 5],
    }
}

#[cfg(test)]
fn class_m_backend() -> crate::families::nemochonk::weights::RoutedBackend {
    crate::families::nemochonk::weights::RoutedBackend::Exl3 {
        codebook: cuteafd_loader_io::Exl3Codebook::FitqF32,
        tiers: cuteafd_loader_io::formats::fitq2::slots::SlotClass::M.menu().to_vec(),
    }
}

/// The 16-bit slot kernel of an export of `capacity` rows.
#[cfg(any(test, feature = "test-support"))]
fn a16_slot_kernel(capacity: u32) -> cuteafd_loader_io::formats::fitq2::slots::SlotKernel {
    use cuteafd_loader_io::formats::fitq2::slots::SlotKernel;
    if capacity > 128 { SlotKernel::A16Prefill } else { SlotKernel::A16Decode }
}

/// The exporter's `fitq2_slots` record of the `kernel` program.
#[cfg(any(test, feature = "test-support"))]
fn slot_record(class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
    kernel: cuteafd_loader_io::formats::fitq2::slots::SlotKernel, tile_order: &str) -> Value {
    let mut record = json!({"abi_version": 1, "slot_count": 4, "slot_class": class.name(), "menu": kernel.menu(class),
        "fitq_code_menu": kernel.menu_mask(class), "tile_order": tile_order, "path": kernel.path()});
    if let Some(name) = kernel.kernel() { record["kernel"] = json!(name); }
    record
}

#[cfg(any(test, feature = "test-support"))]
pub fn augment_dense_a8(manifest_path: &Path, cfg: &NemoChonkConfig, worlds: &[usize]) {
    use crate::families::nemochonk::fitq2::gdp_stack_key;
    use cuteafd_ffi::dense_trellis::{
        fitq_a8_decode_core_scratch_bytes, fitq_a8_decode_scratch_bytes,
        FITQ_A8_DECODE_MAX_ROWS,
    };
    use std::collections::{BTreeMap, BTreeSet};

    let mut doc: Value = serde_json::from_slice(&std::fs::read(manifest_path).unwrap()).unwrap();
    let mut k_owners = BTreeMap::<usize, usize>::new();
    for row in doc["families"]["dense_trellis_k6"]["row_policies"].as_array().unwrap() {
        let out_prog = row["output_program"].as_str().unwrap();
        if out_prog.ends_with("_f32") {
            continue;
        }
        let k = row["input_features"].as_u64().unwrap() as usize;
        let n = row["output_features"].as_u64().unwrap() as usize;
        k_owners.entry(k).and_modify(|v| *v = (*v).max(n)).or_insert(n);
    }
    let mut extra_progs = Vec::new();
    let mut seen: BTreeSet<String> = doc["programs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["name"].as_str().unwrap().to_owned())
        .collect();
    let mut push = |spec: Value| {
        let name = spec["name"].as_str().unwrap().to_owned();
        if seen.insert(name) {
            extra_progs.push(spec);
        }
    };
    let mut core_books = BTreeSet::new();
    for row in doc["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap() {
        let out_prog = row["output_program"].as_str().unwrap();
        if out_prog.ends_with("_f32") {
            continue;
        }
        let k = row["input_features"].as_u64().unwrap() as usize;
        let n = row["output_features"].as_u64().unwrap() as usize;
        let side = row["sharded_side"].as_u64().unwrap() as usize;
        let bits = row.get("bits").and_then(Value::as_u64).unwrap_or(6) as usize;
        let book = row["codebook"].as_str().unwrap().to_owned();
        core_books.insert((bits, book.clone()));
        let owner = k_owners[&k];
        let a8_in = format!("trellis_input_k{k}_{book}_a8_decode");
        let a8_core = format!("{}_a8_decode", row["native_program"].as_str().unwrap());
        row["a8_decode_input"] = json!(a8_in);
        row["a8_decode_program"] = json!(a8_core);
        let cap = FITQ_A8_DECODE_MAX_ROWS;
        let in_scratch = fitq_a8_decode_scratch_bytes(cap, k, owner).unwrap();
        let counter_owner = owner == n;
        let core_scratch = fitq_a8_decode_core_scratch_bytes(cap, k, n, counter_owner).unwrap();
        push(json!({
            "name": format!("dense_trellis_k6_{a8_in}"),
            "capacity_rows": cap,
            "pointers": [{"name": "x"}, {"name": "suh"}, {"name": "scratch"}],
            "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {"scratch": in_scratch},
            "geometry": {
                "input_features": k, "output_features": owner, "codebook": book,
                "max_rows": cap, "exact_row_cap": cap, "activation_precision": "int8_k128",
            },
        }));
        push(json!({
            "name": format!("dense_trellis_k6_{a8_core}"),
            "capacity_rows": cap,
            "pointers": [{"name": "payload"}, {"name": "scratch"}, {"name": "output"}],
            "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {"scratch": core_scratch},
            "geometry": {
                "abi_version": 1, "fitq_abi": 1, "input_features": k, "output_features": n,
                "bits": bits, "codebook": book, "sharded_side": side,
                "rotation_count": 1, "max_rows": cap, "exact_row_cap": cap,
                "input_dtype": "bf16", "activation_precision": "int8_k128",
                "prequant_input": true, "counter_owner": counter_owner,
            },
        }));
    }
    let mut stacks = Vec::new();
    for (bits, book) in core_books {
        for &ranks in worlds {
            let Some(sk) = gdp_stack_key(cfg, ranks, bits, &book) else { continue };
            let k = sk.input();
            let widths = sk.widths();
            let total_n = sk.output();
            let cap = FITQ_A8_DECODE_MAX_ROWS;
            let s_in = format!("trellis_input_nemochonk_gdp_k{k}_n{total_n}_{book}_a8_decode");
            let s_core = format!("trellis_nemochonk_gdp_k{k}_n{total_n}_{book}_a8_decode");
            let s_out = format!("trellis_output_nemochonk_gdp_n{total_n}");
            let s_scratch = fitq_a8_decode_scratch_bytes(cap, k, total_n).unwrap();
            stacks.push(json!({
                "stack": format!("nemochonk_gdp_k{k}_n{total_n}"),
                "input_features": k, "output_widths": widths, "bits": bits, "codebook": book,
                "input_program": s_in, "input_owner": total_n,
                "core_program": s_core, "output_program": s_out,
            }));
            push(json!({
                "name": format!("dense_trellis_k6_{s_in}"),
                "capacity_rows": cap,
                "pointers": [{"name": "x"}, {"name": "suh"}, {"name": "scratch"}],
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"scratch": s_scratch},
                "geometry": {
                    "input_features": k, "output_features": total_n, "codebook": book,
                    "max_rows": cap, "exact_row_cap": cap, "activation_precision": "int8_k128",
                },
            }));
            let mut core_ptrs: Vec<_> = (0..widths.len())
                .map(|i| json!({"name": format!("payload_{i}")}))
                .collect();
            core_ptrs.push(json!({"name": "scratch"}));
            core_ptrs.push(json!({"name": "output"}));
            push(json!({
                "name": format!("dense_trellis_k6_{s_core}"),
                "capacity_rows": cap,
                "pointers": core_ptrs,
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"scratch": s_scratch},
                "geometry": {
                    "abi_version": 1, "fitq_abi": 1, "input_features": k,
                    "output_features": total_n, "output_widths": widths,
                    "bits": bits, "codebook": book, "sharded_side": 1,
                    "rotation_count": 1, "max_rows": cap, "exact_row_cap": cap,
                    "input_dtype": "bf16", "activation_precision": "int8_k128",
                    "prequant_input": true, "counter_owner": true,
                },
            }));
            let mut out_ptrs = vec![json!({"name": "input"})];
            for i in 0..widths.len() {
                out_ptrs.push(json!({"name": format!("svh_{i}")}));
            }
            out_ptrs.push(json!({"name": "output"}));
            push(json!({
                "name": format!("dense_trellis_k6_{s_out}"),
                "capacity_rows": cap,
                "pointers": out_ptrs,
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": {
                    "features": total_n, "widths": widths,
                    "output_dtype": "bf16", "max_rows": cap, "exact_row_cap": cap,
                },
            }));
        }
    }
    doc["families"]["dense_trellis_k6"]["a8_decode_stacks"] = json!(stacks);
    doc["programs"].as_array_mut().unwrap().extend(extra_progs);
    std::fs::write(manifest_path, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
}

#[cfg(test)]
mod fitq2_native_tests {
    use super::*;
    use cuteafd_loader_io::formats::{
        exl3_storage::{
            Exl3Codebook, FITQ_FQ2, FITQ_Q3K2P5, FITQ_Q3K4P5, FITQ_Q4K6,
        },
        fitq2::{slots::SlotClass, A8Block},
        exl3_storage::{FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75},
    };
    use cuteafd_loader_placement::{
        formats::{
            fitq2::ExpertTileOrder,
            trellis_core::{CoreSplit, CoreWeightLayout},
        },
        plan::fitq_prefill,
    };
    use cuteafd_loader_plan::plan::PlanInput;
    use sha2::{Digest, Sha256};

    use crate::families::nemochonk::{
        config::is_nemochonk_fitq2_config,
        fitq2::{self, Fitq2Catalog},
        weights::RoutedBackend,
        workspace,
    };
    use crate::placement::families::nemochonk as recipe;

    fn sha(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    fn write_fitq2(dir: &Path, params: &Value, opts: &Fitq2FixtureOpts) -> NemoChonkConfig {
        write_fitq2_nemochonk_snapshot_with_sha(dir, params, opts, &sha)
    }

    fn solve_fitq2_contract(
        cfg: &NemoChonkConfig,
        view: &CheckpointView,
        rtx_gpus: usize,
        sparks: usize,
        mtp: bool,
        workspace_manifest: Option<PathBuf>,
    ) -> anyhow::Result<(cuteafd_loader_placement::placement::planner::ResolvedPlan, u64)> {
        use cuteafd_loader_placement::placement::planner as p;

        let fitq_decode = cuteafd_loader_placement::plan::fitq_decode::Decode::EXACT;
        let mut opts = plan_options(rtx_gpus, sparks, 16, 64);
        opts.vision = MediaMode::Off;
        let layout = opts.layout.as_mut().unwrap();
        layout.native_mtp_layers = if mtp { 3 } else { 0 };
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.workspace_manifest = workspace_manifest;

        let input = PlanInput::open_view_with_families(view, crate::FAMILIES)
            .expect("PlanInput::open_view_with_families");
        let inv = super::super::header_inventory(cfg, &input, mtp, rtx_gpus, sparks)?;
        let prefill_rows = if layout.prefill_rows == 0 {
            if sparks > 0 { 2752 } else { 4096 }
        } else {
            layout.prefill_rows
        };
        let prefill_waves = if layout.prefill_waves == 0 {
            if sparks > 0 { 3 } else { 1 }
        } else {
            layout.prefill_waves
        };
        let spark_exl3_workspaces = if sparks > 0 {
            if let Some(mpath) = layout.workspace_manifest.as_deref() {
                let executions = recipe::spark_executions_for(
                    cfg,
                    &inv.routed_backend,
                    64,
                    prefill_rows,
                    prefill_waves,
                    fitq_decode.routed,
                )?;
                let RoutedBackend::Exl3 { codebook, tiers } = &inv.routed_backend else {
                    unreachable!("FITQ 2.0 routed backend");
                };
                workspace::spark_exl3_workspaces_from_fitq2_if_installed(
                    cfg,
                    *codebook,
                    tiers,
                    sparks,
                    &executions,
                    opts.fitq_prefill,
                    fitq_decode,
                    inv.a8_block,
                    Some(mpath),
                )
                .expect("installed SM121 FITQ 2.0 workspaces")
            } else {
                None
            }
        } else {
            None
        };
        let settings = recipe::Settings {
            context: p::Context::resolve(262_144, Some(262_144)),
            pool: Some(262_144),
            target: None,
            slots: 16,
            marks: 2,
            decode_rows: 64,
            device_sampling: true,
            prefill: p::PrefillShape {
                rows: prefill_rows,
                waves: prefill_waves,
            },
            kv: NemoChonkKvFormats::DEFAULT,
            onboard: p::Pin::Auto,
            mtp,
            vision: MediaMode::Off,
            vision_replicas: 1,
            vision_peer_ranks: None,
            media_cache_bytes: 0,
            graphs: false,
            host_prefix: None,
            replies: Default::default(),
            weight_limit: None,
            peer_diagnostics: false,
            rtx_expert_workspace: None,
            mtp_expert_workspace: None,
            fitq_prefill: opts.fitq_prefill,
            fitq_decode,
            trellis_scratch: None,
            head_trellis_scratch: None,
            mtp_trellis_scratch: None,
            spark_exl3_workspaces,
            partial_expert_cache: None,
            dmabuf_kv: false,
            kv_tier_host: None,
        };
        let mut budgets = Vec::new();
        for g in 0..rtx_gpus {
            budgets.push(recipe::planned_budget(g as u8, PRO_TOTAL_BYTES));
        }
        for s in 0..sparks {
            budgets.push(recipe::spark_budget(s as u8, 115u64 << 30));
        }
        budgets.push(p::Budget {
            id: "host".into(),
            locations: vec![p::Location::HOST, p::Location::PINNED],
            physical_bytes: 256u64 << 30,
            logical_bytes: 256u64 << 30,
            headroom: 26u64 << 30,
            baseline: p::Baseline::Sampled {
                free: 200u64 << 30,
                phase: p::Phase::Load,
                source: "test".into(),
            },
        });
        let (plan, _, _) = recipe::solve(cfg, &inv, &settings, budgets)
            .map_err(|r| anyhow::anyhow!("{r}"))?;
        let _exec = recipe::execution(cfg, &inv, &settings, &plan, None);
        let core_bytes = inv.targets[0].bytes() as u64;
        Ok((plan, core_bytes))
    }

    fn assert_plan_zero_other(
        plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
        rtx_gpus: usize,
        sparks: usize,
        label: &str,
    ) {
        use cuteafd_loader_placement::placement::planner as p;
        for g in 0..rtx_gpus {
            let items = plan.items(p::Location::coordinator(g as u8)).unwrap();
            assert!(
                !items.iter().any(|i| i.group.eq_ignore_ascii_case("other")),
                "{label}: rtx{g} has forbidden \"other\" arena bytes"
            );
        }
        for s in 0..sparks {
            let items = plan
                .items(p::Location {
                    device: p::Device::Spark(s as u8),
                    domain: p::Domain::Managed,
                })
                .unwrap();
            assert!(
                !items.iter().any(|i| i.group.eq_ignore_ascii_case("other")),
                "{label}: spark{s} has forbidden \"other\" arena bytes"
            );
        }
    }

    #[test]
    fn fitq2_native_nano_and_flash_catalog_views_and_dense_slices() {
        for (label, params, core_code, expected_bits, mtp_fitq2, with_vision) in [
            ("Nano fq6 + MTP FITQ2 + vision", nano_params_json(), "fq6", 6u8, true, true),
            ("Flash fq6 + MTP FITQ2 + vision", flash_params_json(), "fq6", 6u8, true, true),
            ("Nano plain8 + MTP MXFP4", nano_params_json(), "plain8", 8u8, false, false),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let base_cfg = NemoChonkConfig::from_params(&params).unwrap();
            let reply_layers = if label.starts_with("Flash") {
                Some(base_cfg.moe_blocks())
            } else {
                None
            };
            let opts = Fitq2FixtureOpts {
                core_code,
                mtp_routed_fitq2: mtp_fitq2,
                include_mtp: true,
                include_vision: with_vision,
                reply_ref_layers: reply_layers,
                ..Default::default()
            };
            let cfg = write_fitq2(dir.path(), &params, &opts);

            let view = CheckpointView::select(dir.path(), CoreView::Original)
                .unwrap_or_else(|e| panic!("{label}: select Original failed: {e:#}"));
            assert!(view.fitq2().is_some(), "{label}: expected FITQ 2.0 view");
            assert!(!view.is_mc(), "{label}: FITQ 2.0 must not be MC");

            // Non-default CORE_VIEW values MUST be refused on native FITQ 2.0 (single quantized core).
            for forbidden in [CoreView::K6Compact, CoreView::K8Compact, CoreView::Fp8Compact] {
                let err = CheckpointView::select(dir.path(), forbidden)
                    .err()
                    .unwrap_or_else(|| panic!("{label}: {forbidden:?} must be refused"));
                assert!(
                    err.to_string().contains("one quantized core")
                        || err.to_string().contains("CORE_VIEW"),
                    "{label} {forbidden:?}: unexpected error: {err:#}"
                );
            }

            let checkpoint = Checkpoint::open_view(&view).unwrap();
            assert!(is_nemochonk_fitq2_config(&checkpoint.config));
            assert_eq!(
                CoreNumericsMode::from_checkpoint_view(&cfg, &view, CoreView::Original).unwrap(),
                CoreNumericsMode::Fitq2Native { uniform_width: Some(expected_bits as usize) }
            );
            assert!(
                CoreNumericsMode::from_checkpoint_view(&cfg, &view, CoreView::K6Compact).is_err(),
                "{label}: from_checkpoint_view must refuse K6Compact"
            );

            // Fitq2Catalog validates all records exhaustively, core code, routed codes, MTP, and vision.
            let cat = Fitq2Catalog::open(&cfg, &view, 1)
                .unwrap_or_else(|e| panic!("{label}: Fitq2Catalog::open failed: {e:#}"));
            assert_eq!(cat.core_mode, CoreNumericsMode::Fitq2Native { uniform_width: Some(expected_bits as usize) });
            assert_eq!(
                cat.routed_backend(),
                class_m_backend()
            );
            assert!(cat.has_mtp);
            assert_eq!(cat.mtp_routed_is_fitq2, mtp_fitq2);
            assert_eq!(cat.mtp_expert_backend().is_exl3(), mtp_fitq2);
            assert!(!cat.core_projections.is_empty());
            assert_eq!(cat.routed_manifest.experts.layers, cfg.n_layers);
            assert_eq!(cat.vision_inventory(&cfg, &view).unwrap().is_some(), with_vision);

            // NEMOCHONK.open + has_native_mtp_weights + fail-closed read_expert_catalog.
            let _model = NEMOCHONK
                .open(&checkpoint)
                .unwrap_or_else(|e| panic!("{label}: NEMOCHONK.open failed: {e:#}"));
            assert!(NEMOCHONK.has_native_mtp_weights(dir.path(), None).unwrap());
            assert!(
                NEMOCHONK
                    .read_expert_catalog(dir.path(), &checkpoint.config, Some(&checkpoint))
                    .expect("read_expert_catalog returns Some(Err) on FITQ 2.0")
                    .is_err(),
                "{label}: read_expert_catalog must fail closed instead of falling back to MXFP4"
            );

            // fitq2_dense_slices parity with CoreWeightLayout extents at TP1 and TP2.
            for ranks in [1usize, 2] {
                let slices = NEMOCHONK
                    .fitq2_dense_slices(
                        &view,
                        ranks,
                        cuteafd_loader_placement::placement::AttentionPlacement::default(),
                    )
                    .unwrap_or_else(|e| panic!("{label} TP{ranks}: fitq2_dense_slices failed: {e:#}"))
                    .expect("NemoChonk returns Some(dense_slices) on FITQ 2.0");
                let projs = fitq2::core_projections(&cfg, &view, false, ranks).unwrap();
                assert_eq!(slices.len(), projs.len(), "{label} TP{ranks}: projection count mismatch");
                for (stem, p) in &projs {
                    let s = slices.get(stem).unwrap_or_else(|| panic!("missing slice {stem}"));
                    let tp = if p.split == CoreSplit::Whole { 1 } else { ranks };
                    let side = if p.split == CoreSplit::Input {
                        cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input
                    } else {
                        cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output
                    };
                    let layout = CoreWeightLayout::new(p, side, 0, tp).unwrap();
                    let [payload, in_s, out_s] = layout.allocation_extents();
                    let srow = layout.codebook.row_scale_bytes(layout.shape[0]) as u64;
                    assert_eq!(s.tp, tp, "{stem}");
                    assert_eq!(s.shape, layout.shape, "{stem}");
                    assert_eq!(s.bytes.tiles, payload - srow, "{stem}");
                    assert_eq!(s.bytes.row_scales, srow, "{stem}");
                    assert_eq!(s.bytes.input_signs, in_s, "{stem}");
                    assert_eq!(s.bytes.output_signs, out_s, "{stem}");
                }
            }
        }

        // Checkpoint without MTP reports has_native_mtp_weights == false.
        let no_mtp_dir = tempfile::tempdir().unwrap();
        let no_mtp_opts = Fitq2FixtureOpts {
            include_mtp: false,
            ..Default::default()
        };
        let _ = write_fitq2(no_mtp_dir.path(), &tiny_params_json(), &no_mtp_opts);
        assert!(!NEMOCHONK.has_native_mtp_weights(no_mtp_dir.path(), None).unwrap());
    }

    #[test]
    fn fitq2_native_routed_codes_take_the_slot_class_holding_them_all() {
        for (codes, class) in [(&["fq2p5", "fq3p5"][..], SlotClass::M), (&["fq2p5"], SlotClass::M),
            (&["fq3p5"], SlotClass::M), (&["fq4"], SlotClass::X), (&["fq6"], SlotClass::X), (&["fq2"], SlotClass::M),
            (&["fq3"], SlotClass::M), (&["fq4p5"], SlotClass::X), (&["fq5"], SlotClass::X),
            (&["fq4", "fq6"], SlotClass::X), (&["fq3", "fq4"], SlotClass::X),
            (&["fq2p5", "fq3p5", "fq4"], SlotClass::X), (&["fq2", "fq6"], SlotClass::X),
            (&["fq2p5", "fq3p5", "fq5"], SlotClass::X), (&["fq2", "fq5"], SlotClass::X),
            (&["fq5p5"], SlotClass::X), (&["fq2p5", "fq3p5", "fq5p5"], SlotClass::X),
            (&["fq1p25", "fq1p75", "fq2"], SlotClass::M), (&["fq1", "fq3"], SlotClass::M)] {
            for include_mtp in [true, false] {
                let dir = tempfile::tempdir().unwrap();
                let opts = Fitq2FixtureOpts { routed_codes: codes.to_vec(), include_mtp, ..Default::default() };
                let cfg = write_fitq2(dir.path(), &tiny_params_json(), &opts);
                let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
                let cat = Fitq2Catalog::open(&cfg, &view, 1).unwrap_or_else(|e| panic!("codes={codes:?}: {e:#}"));
                assert_eq!(cat.routed, slots(class), "codes={codes:?}");
                assert_eq!(cat.routed_manifest.decoder_tiers(), class.menu(), "codes={codes:?}");
                assert_eq!(cat.routed_manifest.draft_decoder_tiers(), class.menu(), "codes={codes:?}");
            }
        }

        // A code without a slot kernel body must fail closed.
        let unsupported: &[&[&str]] = &[&["plain8"]];
        for codes in unsupported {
            let dir = tempfile::tempdir().unwrap();
            let opts = Fitq2FixtureOpts {
                routed_codes: codes.to_vec(),
                ..Default::default()
            };
            let cfg = write_fitq2(dir.path(), &tiny_params_json(), &opts);
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            assert!(
                Fitq2Catalog::open(&cfg, &view, 1).is_err(),
                "unsupported routed codes {codes:?} must fail closed"
            );
        }
    }

    /// #1053 (a4): a Nano FITQ 2.0 slot package (real sublayer numbering) whose MoE layers use
    /// 3, 2, 1 and 3 codes of class M, with FC2 one code after FC1, opens on the slot ABI, stages
    /// each layer's own codes over one expert stride on 1-2 RTX and 2 Sparks, and passes the bank
    /// check against a complete slot-class bank. Its MTP drafter binds the same package, a drafter of class M
    /// beside a trunk of class X its own, and a slot bank of another class is refused. Without
    /// installed Spark layouts the planner and the bank check price remote workers offline.
    #[test]
    fn fitq2_native_slot_package_stages_and_verifies_on_rtx_and_sparks() {
        use crate::families::nemochonk::fitq2::{verify_fitq2_program_bank, Fitq2ProgramBankRequest};
        let base = NemoChonkConfig::from_params(&nano_params_json()).unwrap();
        let moe_layers: Vec<usize> =
            base.moe_blocks().into_iter().map(|block| base.blocks[block].mixer_sublayer).collect();
        let mut opts = Fitq2FixtureOpts {
            routed_codes: vec!["fq1p25", "fq1p75", "fq2"],
            down_code_shift: 1,
            layer_routed_codes: vec![
                (moe_layers[1], vec!["fq1p25", "fq2"]),
                (moe_layers[2], vec!["fq2p5"]),
                (moe_layers[3], vec!["fq1", "fq1p5", "fq2p5"]),
                (base.n_layers, vec!["fq2p5", "fq3p5"]),
            ],
            ..Default::default()
        };
        let dir = tempfile::tempdir().unwrap();
        let cfg = write_fitq2(dir.path(), &nano_params_json(), &opts);
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let cat = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
        assert_eq!(cat.routed, slots(SlotClass::M));
        assert_eq!(cat.routed_manifest.decoder_tiers(), SlotClass::M.menu());
        assert_eq!(cat.routed_manifest.draft_decoder_tiers(), SlotClass::M.menu());
        let expected = |layer: usize| -> Vec<usize> {
            match moe_layers.iter().position(|&l| l == layer) {
                Some(1) => vec![FITQ_FQ1P25, FITQ_FQ2],
                Some(2) => vec![FITQ_Q3K2P5],
                Some(3) => vec![FITQ_FQ1, FITQ_FQ1P5, FITQ_Q3K2P5],
                _ => vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2],
            }
        };
        for (world, spark) in [(1, false), (2, false), (2, true)] {
            for rank in 0..world {
                let plans = fitq2::plan_trunk_routed_staging(&cfg, &cat, &view, world, rank, spark,
                    ExpertTileOrder::InputMajor).unwrap();
                assert_eq!(plans.keys().copied().collect::<Vec<_>>(), moe_layers);
                for (&layer, plan) in &plans {
                    assert_eq!(plan.tiers.iter().map(|t| t.marker as usize).collect::<Vec<_>>(), expected(layer),
                        "world {world} rank {rank} layer {layer}");
                    assert_eq!((plan.descriptor_map.len(), plan.replicated_rotation_bytes),
                        (3 * cfg.moe.num_experts, 0));
                }
            }
        }

        let bank_dir = tempfile::tempdir().unwrap();
        let manifest = write_synthetic_nemochonk_fitq2_program_bank(bank_dir.path(), &cfg, &cat,
            &Fitq2BankFixtureOpts { rtx_worlds: vec![1, 2], spark_worlds: vec![2], ..Default::default() });
        let moe = moe_layers.len();
        let request = |rtx_gpus, sparks, onboard_layers| Fitq2ProgramBankRequest {
            manifest_path: &manifest,
            rtx_gpus,
            sparks,
            onboard_layers,
            mtp: true,
            decode_rows: 64,
            prefill_rows: if sparks == 0 { 4096 } else { 2752 },
            prefill_waves: if sparks == 0 { 1 } else { 3 },
            fitq_prefill: fitq_prefill::Request::Auto,
            fitq_decode: Default::default(),
        };
        for (rtx, sparks, onboard) in [(1, 0, moe), (2, 0, moe), (1, 2, 6), (2, 2, 0)] {
            let report = verify_fitq2_program_bank(&cfg, &cat, &request(rtx, sparks, onboard))
                .unwrap_or_else(|e| panic!("{rtx} RTX + {sparks} Sparks: {e:#}"));
            assert_eq!(report.spark_bank_verified_locally, sparks > 0);
            assert!(report.mtp_routed_manifests_verified > 0);
            assert_eq!(report.rtx_routed_manifests_verified > 0, onboard > 0);
        }
        // The offline planner (no installed bank) misses the bank, and nothing about slots.
        let mut plan_opts = plan_options(1, 2, 16, 64);
        plan_opts.vision = MediaMode::Off;
        let layout = plan_opts.layout.as_mut().unwrap();
        layout.spark_rank_bytes = vec![115u64 << 30; 2];
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        let report = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap().plan(&plan_opts).unwrap();
        let hints = report.hints.iter().map(|hint| hint.what.as_str()).collect::<Vec<_>>().join(" | ");
        assert!(!report.fits && hints.contains("program bank unavailable") && !hints.contains("slot"), "{hints}");
        // A separated coordinator holds no Spark layouts: its workers check their own.
        let pkg = bank_dir.path().join("share/exl3")
            .join(Exl3Codebook::FitqF32.package_name("nemochonk_nano", SlotClass::M.menu()));
        std::fs::remove_dir_all(pkg.join("tp2-rank0")).unwrap();
        std::fs::remove_dir_all(pkg.join("tp2-rank1")).unwrap();
        let report = verify_fitq2_program_bank(&cfg, &cat, &request(1, 2, 0)).unwrap();
        assert!(!report.spark_bank_verified_locally && report.rtx_routed_manifests_verified > 0);
        // A bank of another class.
        opts.routed_codes = vec!["fq1p25", "fq1p75", "fq4"];
        let other_dir = tempfile::tempdir().unwrap();
        let other_cfg = write_fitq2(other_dir.path(), &nano_params_json(), &opts);
        let other_view = CheckpointView::select(other_dir.path(), CoreView::Original).unwrap();
        let other_cat = Fitq2Catalog::open(&other_cfg, &other_view, 1).unwrap();
        assert_eq!(other_cat.routed, slots(SlotClass::X));
        let x_bank = tempfile::tempdir().unwrap();
        write_synthetic_nemochonk_fitq2_program_bank(x_bank.path(), &other_cfg, &other_cat,
            &Fitq2BankFixtureOpts::default());
        let m_pkg = Exl3Codebook::FitqF32.package_name("nemochonk_nano", SlotClass::M.menu());
        let x_pkg = Exl3Codebook::FitqF32.package_name("nemochonk_nano", SlotClass::X.menu());
        std::fs::rename(x_bank.path().join("share/exl3").join(x_pkg), pkg.with_file_name(&m_pkg).with_extension("x"))
            .unwrap();
        std::fs::remove_dir_all(&pkg).unwrap();
        std::fs::rename(pkg.with_file_name(&m_pkg).with_extension("x"), &pkg).unwrap();
        let error = format!("{:#}", verify_fitq2_program_bank(&cfg, &cat, &request(1, 0, moe)).unwrap_err());
        assert!(error.contains("rtx-tp1"), "{error}");

        // An MTP drafter of class M runs its own slot package beside a trunk of class X.
        opts.routed_codes = vec!["fq1p75", "fq2", "fq4"];
        opts.layer_routed_codes = vec![(cfg.n_layers, vec!["fq1p25", "fq1p75", "fq2"])];
        let mtp_dir = tempfile::tempdir().unwrap();
        let mtp_cfg = write_fitq2(mtp_dir.path(), &nano_params_json(), &opts);
        let mtp_view = CheckpointView::select(mtp_dir.path(), CoreView::Original).unwrap();
        let mtp_cat = Fitq2Catalog::open(&mtp_cfg, &mtp_view, 1).unwrap();
        assert_eq!(mtp_cat.routed_manifest.draft_decoder_tiers(), SlotClass::M.menu());
        assert_eq!(mtp_cat.routed_manifest.decoder_tiers(), SlotClass::X.menu());
        let staged = fitq2::plan_mtp_routed_staging(&mtp_cat, &mtp_view, ExpertTileOrder::InputMajor).unwrap().unwrap();
        assert_eq!(staged.tiers.len(), 3);
        let bank = tempfile::tempdir().unwrap();
        let manifest = write_synthetic_nemochonk_fitq2_program_bank(bank.path(), &mtp_cfg, &mtp_cat,
            &Fitq2BankFixtureOpts::default());
        let report = verify_fitq2_program_bank(&mtp_cfg, &mtp_cat,
            &Fitq2ProgramBankRequest { manifest_path: &manifest, ..request(1, 0, moe) })
            .unwrap_or_else(|e| panic!("{e:#}"));
        assert!(report.mtp_routed_manifests_verified > 0);
        // The formula adds each decode program's absent-slot guard to a two-tier (MCG or MUL1) drafter's workspace.
        let rows = cuteafd_core::Exl3RowPolicy::for_geometry(crate::placement::families::nemochonk::geometry(&mtp_cfg))
            .capacities(64).unwrap().len() as u64;
        let price = |tiers: &[usize]| crate::families::nemochonk::workspace::mtp_exl3_workspace_parts(&mtp_cfg, tiers, 64,
            cuteafd_loader_placement::plan::fitq_decode::Policy::Exact).unwrap();
        let (slot, two_tier) = (price(SlotClass::M.menu()), price(&[4, 5]));
        assert_eq!((slot.scratch - two_tier.scratch, slot.output), (64 * rows, two_tier.output));
    }

    /// #1127: on 2 RTX each card loads half of a trellis head and is charged for its half pass; 1 RTX and the
    /// official BF16 head keep it whole on the head card.
    #[test]
    fn trellis_head_splits_over_two_rtx_and_stays_whole_elsewhere() {
        use crate::families::nemochonk::weights::splits_head;
        use cuteafd_loader_io::shared::vocabulary::HalfHeadLayout;
        use cuteafd_loader_placement::placement::planner as p;
        use std::collections::BTreeMap;

        for (params, sparks) in [(nano_params_json(), 0), (flash_params_json(), 2)] {
            let dir = tempfile::tempdir().unwrap();
            let cfg = write_fitq2(dir.path(), &params, &Fitq2FixtureOpts::default());
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
            let head = |gpus: usize, rank: usize| -> BTreeMap<String, usize> {
                let inv = super::super::header_inventory(&cfg, &input, true, gpus, sparks).unwrap();
                inv.targets[rank].views().iter().filter(|(name, _)| name.starts_with("output."))
                    .map(|(name, view)| (name.clone(), view.bytes())).collect()
            };
            let (whole, halves) = (head(1, 0), [head(2, 0), head(2, 1)]);
            assert!(!whole.is_empty());
            assert_eq!(halves[0], halves[1]);
            for (name, bytes) in &whole {
                // Input signs belong to the hidden width, which both halves read whole.
                let expected = if name.ends_with(".suh") { *bytes } else { bytes / 2 };
                assert_eq!(halves[0].get(name), Some(&expected), "{name}");
            }

            let owned = |gpus: usize| -> BTreeMap<(usize, String), u64> {
                let (plan, _) = solve_fitq2_contract(&cfg, &view, gpus, sparks, true, None).unwrap();
                plan.facts.allocations.iter()
                    .filter(|a| a.id.contains(".head."))
                    .map(|a| {
                        let gpu = (0..gpus).find(|&g| a.location == p::Location::coordinator(g as u8)).unwrap();
                        ((gpu, a.id.clone()), a.bytes)
                    }).collect()
            };
            let at = |gpu: usize, id: &str| (gpu, id.to_owned());
            let (one, two) = (owned(1), owned(2));
            let ids = |owned: &BTreeMap<(usize, String), u64>| owned.keys().cloned().collect::<Vec<_>>();
            assert_eq!(ids(&one), [at(0, "nemochonk.head.blas"), at(0, "nemochonk.head.logits"),
                at(0, "nemochonk.head.trellis.scratch")]);
            assert_eq!(ids(&two), [at(0, "nemochonk.r0.head.half"), at(0, "nemochonk.r0.head.trellis.scratch"),
                at(1, "nemochonk.head.half"), at(1, "nemochonk.head.logits"),
                at(1, "nemochonk.head.trellis.scratch")]);
            for (gpu, id, selects) in [(0, "nemochonk.r0.head.half", false), (1, "nemochonk.head.half", true)] {
                let half = HalfHeadLayout::new(64, cfg.vocab_size, selects).unwrap().bytes() as u64;
                assert_eq!(two[&at(gpu, id)], half);
            }
            let scratch = [at(0, "nemochonk.r0.head.trellis.scratch"), at(1, "nemochonk.head.trellis.scratch")];
            assert_eq!(two[&scratch[0]], two[&scratch[1]]);
            assert!(two[&scratch[0]] < one[&at(0, "nemochonk.head.trellis.scratch")]);

            for (ranks, mode, split) in [
                (1, CoreNumericsMode::Fitq2Native { uniform_width: Some(6) }, false),
                (2, CoreNumericsMode::Fitq2Native { uniform_width: Some(6) }, true),
                (2, CoreNumericsMode::Exl3Compact { bits: 8 }, true),
                (2, CoreNumericsMode::Bf16, false),
                (2, CoreNumericsMode::Mxfp8W8A8, false),
                (2, CoreNumericsMode::Fp8Block128, false),
            ] {
                assert_eq!(splits_head(&cfg, ranks, mode), split, "{ranks} {mode:?}");
            }
            // Halves that are no whole H128 blocks cannot reproduce the whole head's transform.
            let odd = NemoChonkConfig { vocab_size: 128 * 3, ..cfg.clone() };
            assert!(!splits_head(&odd, 2, CoreNumericsMode::Fitq2Native { uniform_width: Some(6) }));
        }
    }

    #[test]
    fn fitq2_native_nano_and_flash_placement_rtx_and_spark_exact_zero_other() {
        use cuteafd_loader_placement::placement::planner as p;

        // 1. Full-scale Nano FITQ 2.0 (`fq6` core, `fq2p5+fq3p5` routed, H128=32).
        let nano_dir = tempfile::tempdir().unwrap();
        let nano_cfg = write_fitq2(nano_dir.path(), &nano_params_json(), &Fitq2FixtureOpts::default());
        let nano_view = CheckpointView::select(nano_dir.path(), CoreView::Original).unwrap();

        for (rtx, sparks) in [(1, 0), (2, 0), (1, 1), (1, 2), (1, 4), (1, 8)] {
            let (plan, _) = solve_fitq2_contract(&nano_cfg, &nano_view, rtx, sparks, true, None)
                .unwrap_or_else(|e| panic!("Nano FITQ 2.0 {rtx}xRTX+{sparks}Sparks must fit: {e}"));
            let label = format!("Nano {rtx}xRTX+{sparks}Sparks");
            assert_plan_zero_other(&plan, rtx, sparks, &label);
            let rtx0_items = plan.items(p::Location::coordinator(0)).unwrap();
            assert!(
                rtx0_items.iter().any(|i| i.group == "dense EXL3/FITQ core projection scratch"),
                "{label} missing dense trellis scratch owner"
            );
            let head_gpu = (rtx - 1) as u8;
            let head_items = plan.items(p::Location::coordinator(head_gpu)).unwrap();
            assert!(
                head_items.iter().any(|i| i.group == "dense EXL3/FITQ vocabulary head projection scratch"),
                "{label} missing head trellis scratch owner"
            );
            assert!(
                head_items.iter().any(|i| i.group == "MTP dense EXL3/FITQ core projection scratch"),
                "{label} missing MTP trellis scratch owner"
            );
        }
        // All 1..=8 Nano Spark worlds (including odd EPxTP counts 3, 5, 6, 7) fit with zero other_bytes (#1505);
        // 9 Sparks fails closed!
        for odd_sparks in [3usize, 5, 6, 7] {
            solve_fitq2_contract(&nano_cfg, &nano_view, 1, odd_sparks, true, None)
                .unwrap_or_else(|e| panic!("Nano {odd_sparks} Sparks must fit: {e}"));
        }
        let err9 = solve_fitq2_contract(&nano_cfg, &nano_view, 1, 9, true, None)
            .err()
            .expect("Nano 9 Sparks must be refused");
        assert!(
            err9.to_string().contains("9") || err9.to_string().contains("FITQ"),
            "Nano 9 Sparks unexpected error: {err9}"
        );

        // 2. Full-scale Flash FITQ 2.0 (`fq6` core vs `plain8` core, `fq2p5+fq3p5` routed, H128=56).
        let flash_dir = tempfile::tempdir().unwrap();
        let flash_cfg = write_fitq2(
            flash_dir.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts::default(),
        );
        let flash_view = CheckpointView::select(flash_dir.path(), CoreView::Original).unwrap();

        let mut flash_fq6_core = 0u64;
        for (rtx, sparks) in [(1, 2), (1, 4), (1, 7), (1, 8), (2, 2), (2, 4), (2, 8)] {
            let (plan, core_bytes) =
                solve_fitq2_contract(&flash_cfg, &flash_view, rtx, sparks, true, None)
                    .unwrap_or_else(|e| panic!("Flash FITQ 2.0 {rtx}xRTX+{sparks}Sparks must fit: {e}"));
            if rtx == 1 && sparks == 2 {
                flash_fq6_core = core_bytes;
            }
            let label = format!("Flash {rtx}xRTX+{sparks}Sparks");
            assert_plan_zero_other(&plan, rtx, sparks, &label);
        }
        // Odd Flash Spark worlds (3, 5, 6) fit with zero other_bytes (#1505); 9 Sparks fails closed!
        for odd_sparks in [3usize, 5, 6] {
            let (plan, _) = solve_fitq2_contract(&flash_cfg, &flash_view, 1, odd_sparks, true, None)
                .unwrap_or_else(|e| panic!("Flash FITQ 2.0 1xRTX+{odd_sparks}Sparks must fit: {e}"));
            assert_plan_zero_other(&plan, 1, odd_sparks, &format!("Flash 1xRTX+{odd_sparks}Sparks"));
        }
        assert!(
            solve_fitq2_contract(&flash_cfg, &flash_view, 1, 9, true, None).is_err(),
            "Flash 9 Sparks must be refused"
        );

        // Compare Flash `plain8` core > Flash `fq6` core!
        let flash_p8_dir = tempfile::tempdir().unwrap();
        let flash_p8_cfg = write_fitq2(
            flash_p8_dir.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts {
                core_code: "plain8",
                ..Default::default()
            },
        );
        let flash_p8_view = CheckpointView::select(flash_p8_dir.path(), CoreView::Original).unwrap();
        let (_, flash_p8_core) =
            solve_fitq2_contract(&flash_p8_cfg, &flash_p8_view, 1, 2, true, None).unwrap();
        assert!(
            flash_fq6_core < flash_p8_core,
            "expected fq6 core ({flash_fq6_core}) < plain8 core ({flash_p8_core})"
        );

        // 3. Installed synthetic SM121 FITQ 2.0 package (`fitq_abi: 1`) workspace derivation
        //    + fail-closed rejection on wrong `fitq_abi: 2`.
        let kit_f32 = tempfile::tempdir().unwrap();
        let tiers = SlotClass::M.menu();
        let (programs_f32, _) = write_synthetic_nemochonk_sm121_exl3_package_with_abi(
            kit_f32.path(),
            &flash_cfg,
            tiers,
            2,
            false,
            Some(1),
        );
        let (plan_with_pkg, _) =
            solve_fitq2_contract(&flash_cfg, &flash_view, 1, 2, true, Some(programs_f32.clone()))
                .expect("Flash FITQ 2.0 with installed SM121 fitq_abi=1 package");
        let spark0_items = plan_with_pkg
            .items(p::Location {
                device: p::Device::Spark(0),
                domain: p::Domain::Managed,
            })
            .unwrap();
        assert!(
            spark0_items
                .iter()
                .any(|i| i.group == "NemoChonk SM121 Spark EXL3/FITQ execution workspace and route staging"),
            "missing Spark EXL3/FITQ workspace owner"
        );

        let kit_f16 = tempfile::tempdir().unwrap();
        let (programs_stale, _) = write_synthetic_nemochonk_sm121_exl3_package_with_abi(
            kit_f16.path(),
            &flash_cfg,
            tiers,
            2,
            false,
            Some(2),
        );
        let execs = recipe::spark_executions_for(
            &flash_cfg,
            &RoutedBackend::Exl3 {
                codebook: Exl3Codebook::FitqF32,
                tiers: tiers.to_vec(),
            },
            64,
            2752,
            3,
            fitq_prefill::Policy::Exact,
        )
        .unwrap();
        assert!(
            workspace::spark_exl3_workspaces_from_fitq2_if_installed(
                &flash_cfg,
                Exl3Codebook::FitqF32,
                tiers,
                2,
                &execs,
                fitq_prefill::Request::Auto,
                cuteafd_loader_placement::plan::fitq_decode::Decode::EXACT,
                Some(A8Block::Default),
                Some(&programs_stale),
            )
            .is_err(),
            "FITQ 2.0 must reject SM121 package with unsupported fitq_abi=2"
        );

        // 4. End-to-end `PlanInput::plan` FITQ 2.0 inventory hook on 0-Spark Nano (`fq2p5+fq3p5`)
        //    verifying `EXL3_PREFILL=auto/exact` vs `int8` refusal!
        let input = PlanInput::open_view_with_families(&nano_view, crate::FAMILIES).unwrap();
        let mut opts = plan_options(1, 0, 16, 64);
        opts.vision = MediaMode::Off;
        let report = input.plan(&opts).unwrap();
        assert!(
            report.fitq2.is_some(),
            "PlanInput::plan must populate FITQ 2.0 inventory: hints={:?}",
            report.hints
        );
        let mut forced_a8 = opts.clone();
        forced_a8.fitq_prefill = fitq_prefill::Request::Int8;
        let refused_a8 = input.plan(&forced_a8).unwrap();
        assert!(
            !refused_a8.placement_supported && !refused_a8.hints.is_empty(),
            "PlanInput::plan must refuse EXL3_PREFILL=int8 on FITQ 2.0 Nano"
        );
    }

    #[test]
    fn fitq2_mixed_dense_staging_and_missing_program() -> anyhow::Result<()> {
        use cuteafd_loader_placement::formats::fitq2::DenseTileTransform;
        let dir = tempfile::tempdir()?;
        let cfg = write_fitq2(dir.path(), &nano_params_json(), &Fitq2FixtureOpts {
            core_code: "fq4p5",
            core_code_overrides: vec![("layers.0.attention.wq".into(), "fq1p5")],
            quantized_mtp_linear: true,
            ..Default::default()
        });
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let manifest = view.fitq2().unwrap();
        let cat = Fitq2Catalog::open(&cfg, &view, 2)?;
        assert_eq!(cat.core_mode, CoreNumericsMode::Fitq2Native { uniform_width: None });
        assert_eq!(cat.core_projections["mtp_linear"].bits, FITQ_Q3K4P5);
        let stacks = fitq2::gdp_stacks(&cfg, 2, |stem| cat.core_projections.get(stem).map(|p| p.bits))?;
        assert_eq!(stacks.keys().copied().collect::<Vec<_>>(), [FITQ_Q3K4P5]);
        let bank = tempfile::tempdir()?;
        let path = write_synthetic_nemochonk_fitq2_program_bank(
            bank.path(), &cfg, &cat,
            &Fitq2BankFixtureOpts { rtx_worlds: vec![1, 2], ..Default::default() },
        );
        let mut req = fitq2::Fitq2ProgramBankRequest {
            manifest_path: &path, rtx_gpus: 2, sparks: 0, onboard_layers: cfg.moe_blocks().len(),
            mtp: true, decode_rows: 64, prefill_rows: 4096, prefill_waves: 1,
            fitq_prefill: fitq_prefill::Request::Auto, fitq_decode: Default::default(),
        };
        fitq2::verify_fitq2_program_bank(&cfg, &cat, &req)?;
        // The quantized drafter envelope never prefills. Keep its exact policy, omit only A8 prefill.
        let mtp = &cat.core_projections["mtp_linear"];
        let mut bank_doc: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let envelope = bank_doc["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap()
            .iter_mut().find(|row| row["input_features"] == mtp.shape[1]
                && row["output_features"] == mtp.stored_outputs && row["sharded_side"] == 1)
            .expect("MTP envelope policy");
        assert!(envelope.as_object_mut().unwrap().remove("a8_program").is_some());
        std::fs::write(&path, serde_json::to_vec(&bank_doc)?)?;
        fitq2::verify_fitq2_program_bank(&cfg, &cat, &req)?;
        augment_dense_a8(&path, &cfg, &[1, 2]);
        req.fitq_decode = "core:int8".parse::<cuteafd_loader_placement::plan::fitq_decode::Request>().unwrap().opt_in();
        for ranks in [1, 2] {
            req.rtx_gpus = ranks;
            fitq2::verify_fitq2_program_bank(&cfg, &cat, &req)?;
        }

        let mut signs = cat.core_sign_in.clone();
        let marker = |stem: &str| cat.core_projections.get(stem).map(|p| p.bits);
        signs.insert("layers.0.attention.wq".into(), "independent".into());
        fitq2::check_stack_signs(&cfg, &signs, marker)?;
        let other = cfg.blocks.iter()
            .find(|b| b.mixer_sublayer != 0 && matches!(b.mixer, BlockMixer::Gdp))
            .unwrap().mixer_sublayer;
        signs.insert(format!("layers.{other}.attention.wq"), "independent".into());
        let err = fitq2::check_stack_signs(&cfg, &signs, marker).unwrap_err();
        assert!(format!("{err:#}").contains("one shared sign_in"), "{err:#}");

        for rank in 0..2 {
            let plans = fitq2::plan_core_dense_staging(&cfg, &cat, manifest, rank, 2, false)?;
            let q = plans.iter().find(|p| p.stem == "layers.0.attention.wq").unwrap();
            assert_eq!(q.marker as usize, FITQ_FQ1P5);
            assert_eq!(q.tile_transform, DenseTileTransform::Planar);
            assert_eq!(q.tile_bytes, 48);
            assert_eq!(q.payload_bytes, q.local_shape[0] * (q.local_shape[1] * 3 / 16 + 4));
            workspace::trellis_scratch_bytes(&cfg, &cat.core_projections, rank, 2, 64, 64, true, false)?;
        }
        let mut doc: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        doc["programs"].as_array_mut().unwrap().retain(|p| !p["name"].as_str().unwrap().ends_with("_fitq_fq1p5"));
        std::fs::write(&path, serde_json::to_vec(&doc)?)?;
        let err = fitq2::verify_fitq2_program_bank(&cfg, &cat, &req).unwrap_err();
        assert!(format!("{err:#}").contains("fitq_fq1p5"), "{err:#}");
        Ok(())
    }

    #[test]
    fn fitq2_native_refusals_rotation_mixed_core_bf16_fallback_stray_reply_ref_and_a8() {
        // 1. Non-128 record rotation (`rot_in=256`, `rot_out=512`) and ANY non-spec key in
        //    `quantization_config` (including `rotation=128`, `rotation=256`, or unknown keys)
        //    are refused fail-closed under the strict 4-key FITQ 2.0 spec!
        for bad_rot in [(256u64, 128u64), (128, 512)] {
            let dir = tempfile::tempdir().unwrap();
            let opts = Fitq2FixtureOpts {
                record_rotation_override: Some(bad_rot),
                ..Default::default()
            };
            let _ = write_fitq2(dir.path(), &tiny_params_json(), &opts);
            assert!(
                CheckpointView::select(dir.path(), CoreView::Original).is_err(),
                "non-128 record rotation {bad_rot:?} must fail closed"
            );
        }
        for (bad_key, bad_val) in [
            ("rotation", json!(128)),
            ("rotation", json!(256)),
            ("unknown_compat", json!(true)),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let opts = Fitq2FixtureOpts {
                extra_quantization_config_key: Some((bad_key, bad_val)),
                ..Default::default()
            };
            let cfg = write_fitq2(dir.path(), &tiny_params_json(), &opts);
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let err = Fitq2Catalog::open(&cfg, &view, 1)
                .err()
                .unwrap_or_else(|| panic!("non-spec quantization_config.{bad_key} must fail closed"));
            assert!(
                err.to_string().contains("forbids unknown key")
                    && err.to_string().contains(bad_key),
                "unexpected error for {bad_key}: {err:#}"
            );
            let slice_err = NEMOCHONK
                .fitq2_dense_slices(
                    &view,
                    1,
                    cuteafd_loader_placement::placement::AttentionPlacement::default(),
                )
                .expect_err("fitq2_dense_slices must also refuse non-spec quantization_config keys");
            assert!(
                slice_err.to_string().contains("forbids unknown key")
                    && slice_err.to_string().contains(bad_key),
                "unexpected slice error for {bad_key}: {slice_err:#}"
            );
        }

        // 2. The head may use plain8 beside an fq6 body.
        {
            let dir = tempfile::tempdir().unwrap();
            let opts = Fitq2FixtureOpts {
                core_code: "fq6",
                core_code_overrides: vec![("output".into(), "plain8")],
                ..Default::default()
            };
            let cfg = write_fitq2(dir.path(), &tiny_params_json(), &opts);
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let cat = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
            assert_eq!(cat.core_mode, CoreNumericsMode::Fitq2Native { uniform_width: None });
            assert_eq!(cat.core_projections["output"].bits, 8);
            assert_eq!(cat.core_projections["layers.0.attention.wq"].bits, FITQ_Q4K6);
        }

        // 3. Zero BF16 dequant fallback: exact BF16 on core keep-list OR routed expert refused!
        for stem in ["output", "layers.0.attention.wq"] {
            let dir = tempfile::tempdir().unwrap();
            let opts = Fitq2FixtureOpts {
                exact_core_stem: Some(stem.into()),
                ..Default::default()
            };
            let cfg = write_fitq2(dir.path(), &tiny_params_json(), &opts);
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let err = Fitq2Catalog::open(&cfg, &view, 1)
                .err()
                .unwrap_or_else(|| panic!("BF16 exact fallback on core {stem} must fail closed"));
            assert!(
                err.to_string().contains("BF16") || err.to_string().contains("quantized"),
                "core {stem}: unexpected error: {err:#}"
            );
        }
        {
            let dir = tempfile::tempdir().unwrap();
            let tiny_cfg = NemoChonkConfig::from_params(&tiny_params_json()).unwrap();
            let first_moe_sub = tiny_cfg.blocks[tiny_cfg.moe_blocks()[0]].mixer_sublayer;
            let opts = Fitq2FixtureOpts {
                exact_routed_name: Some(format!("layers.{first_moe_sub}.experts.0.w1.weight")),
                ..Default::default()
            };
            let cfg = write_fitq2(dir.path(), &tiny_params_json(), &opts);
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let err = Fitq2Catalog::open(&cfg, &view, 1)
                .err()
                .expect("BF16 exact fallback on routed expert must fail closed");
            assert!(
                err.to_string().contains("BF16") || err.to_string().contains("FITQ 2.0"),
                "routed exact fallback: unexpected error: {err:#}"
            );
        }

        // 4. Stray/unknown record in `fitq_manifest.json` refused fail-closed!
        {
            let dir = tempfile::tempdir().unwrap();
            let opts = Fitq2FixtureOpts {
                extra_stray_record: Some("layers.0.attention.bogus.weight".into()),
                ..Default::default()
            };
            let cfg = write_fitq2(dir.path(), &tiny_params_json(), &opts);
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let err = Fitq2Catalog::open(&cfg, &view, 1)
                .err()
                .expect("stray manifest record must fail closed");
            assert!(
                err.to_string().contains("unexpected") || err.to_string().contains("bogus"),
                "stray record error: {err:#}"
            );
        }

        // 5. `#31478` `ReplyRef` trunk `block_idx` (`0..51`, excluding MTP `52` and sublayer indices).
        let flash_cfg = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
        let moe_blocks = flash_cfg.moe_blocks();
        {
            let ok_dir = tempfile::tempdir().unwrap();
            let opts = Fitq2FixtureOpts {
                reply_ref_layers: Some(moe_blocks.clone()),
                ..Default::default()
            };
            let cfg = write_fitq2(ok_dir.path(), &flash_params_json(), &opts);
            let view = CheckpointView::select(ok_dir.path(), CoreView::Original).unwrap();
            Fitq2Catalog::open(&cfg, &view, 1).expect("valid trunk block_idx reply_ref");
            let cp = Checkpoint::open_view(&view).unwrap();
            NEMOCHONK.open(&cp).expect("NEMOCHONK.open accepts valid FITQ 2.0 reply_ref");
        }
        {
            // Consolidated mixer_sublayer indices fail closed citing `block_idx`.
            let sublayers: Vec<usize> = moe_blocks
                .iter()
                .map(|&b| flash_cfg.blocks[b].mixer_sublayer)
                .collect();
            let bad_dir = tempfile::tempdir().unwrap();
            let opts = Fitq2FixtureOpts {
                reply_ref_layers: Some(sublayers),
                ..Default::default()
            };
            let cfg = write_fitq2(bad_dir.path(), &flash_params_json(), &opts);
            let view = CheckpointView::select(bad_dir.path(), CoreView::Original).unwrap();
            let err = Fitq2Catalog::open(&cfg, &view, 1)
                .err()
                .expect("sublayer-indexed reply_ref must fail");
            assert!(err.to_string().contains("block_idx"), "{err:#}");
        }
        {
            // MTP index (`52`) fails closed citing `MTP`.
            let mut with_mtp = moe_blocks.clone();
            with_mtp.push(flash_cfg.blocks.len());
            let bad_dir = tempfile::tempdir().unwrap();
            let opts = Fitq2FixtureOpts {
                reply_ref_layers: Some(with_mtp),
                ..Default::default()
            };
            let cfg = write_fitq2(bad_dir.path(), &flash_params_json(), &opts);
            let view = CheckpointView::select(bad_dir.path(), CoreView::Original).unwrap();
            let err = Fitq2Catalog::open(&cfg, &view, 1)
                .err()
                .expect("MTP-inclusive reply_ref must fail");
            assert!(err.to_string().contains("MTP"), "{err:#}");
        }
        {
            // Non-MoE block (`0`) fails closed.
            let bad_dir = tempfile::tempdir().unwrap();
            let opts = Fitq2FixtureOpts {
                reply_ref_layers: Some(vec![0]),
                ..Default::default()
            };
            let cfg = write_fitq2(bad_dir.path(), &flash_params_json(), &opts);
            let view = CheckpointView::select(bad_dir.path(), CoreView::Original).unwrap();
            assert!(
                Fitq2Catalog::open(&cfg, &view, 1).is_err(),
                "non-MoE block 0 reply_ref must fail"
            );
        }

        // 6. Three-state `a8_block_size`: a named INT8 prefill needs 128-wide blocks; `auto` stays at 16 bits here.
        let backend = class_m_backend();
        for (a8_opt, expected_a8) in [
            (None, A8Block::Default),
            (Some(Some(128)), A8Block::Block(128)),
            (Some(None), A8Block::WholeToken),
            (Some(Some(64)), A8Block::Block(64)),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let opts = Fitq2FixtureOpts {
                a8_block_size: a8_opt,
                ..Default::default()
            };
            let cfg = write_fitq2(dir.path(), &tiny_params_json(), &opts);
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let cat = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
            assert_eq!(cat.a8_block, expected_a8);

            // `auto` and `exact` are 16 bits here in every a8_block_size state: the installed bank, not this check,
            // turns `auto` into INT8 (`Fitq2Catalog::resolve_prefill`).
            for ok_req in [fitq_prefill::Request::Auto, fitq_prefill::Request::Exact] {
                assert_eq!(
                    recipe::check_fitq2_prefill(ok_req, &backend, Some(expected_a8)).unwrap(),
                    fitq_prefill::Policy::Exact
                );
            }
            // A named INT8 needs 128-wide activation blocks; resolve the two parts independently.
            let parts = |core, routed| fitq_prefill::Request::Parts { core, routed };
            for request in [
                fitq_prefill::Request::Int8,
                parts(fitq_prefill::Mode::Exact, fitq_prefill::Mode::Int8),
                parts(fitq_prefill::Mode::Int8, fitq_prefill::Mode::Exact),
                parts(fitq_prefill::Mode::Int8, fitq_prefill::Mode::Int8),
            ] {
                let result = recipe::check_fitq2_prefill(request, &backend, Some(expected_a8));
                if matches!(expected_a8, A8Block::WholeToken | A8Block::Block(64)) {
                    let msg = result.unwrap_err().to_string();
                    assert!(msg.contains("A8 requires a8_block_size=128"), "{expected_a8:?} {request:?}: {msg}");
                } else {
                    assert_eq!(result.unwrap() == fitq_prefill::Policy::Int8, request.routed() == fitq_prefill::Request::Int8);
                    assert_eq!(recipe::dense_a8_prefill(request, Some(expected_a8)), request.core() == fitq_prefill::Request::Int8);
                }
            }
        }
    }

    #[test]
    fn fitq2_executable_plan_nano_and_flash_solved_accounting_and_bank_gate() {
        use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
        use cuteafd_loader_plan::plan::{render, RuntimeStatus};
        use std::collections::BTreeMap;

        let make_plan_opts = |rtx: usize, sparks: usize, manifest: Option<PathBuf>| {
            let mut opts = plan_options(rtx, sparks, 16, 64);
            opts.vision = MediaMode::Off;
            let layout = opts.layout.as_mut().unwrap();
            layout.spark_rank_bytes = vec![115u64 << 30; sparks];
            layout.native_mtp_layers = 3;
            layout.decode_graphs = false;
            layout.host_cache_bytes = Some(0);
            layout.workspace_manifest = manifest;
            opts
        };

        // 1. Nano (`fq6` & `plain8`) across TP1/TP2 and valid even H128 Spark worlds (0/1/2/4/8).
        for core_code in ["fq6", "plain8"] {
            let dir = tempfile::tempdir().unwrap();
            let cfg = write_fitq2(
                dir.path(),
                &nano_params_json(),
                &Fitq2FixtureOpts {
                    core_code,
                    include_mtp: true,
                    ..Default::default()
                },
            );
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let catalog = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
            let bank_dir = tempfile::tempdir().unwrap();
            let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bank_dir.path(),
                &cfg,
                &catalog,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1, 2],
                    spark_worlds: vec![1, 2, 3, 4, 5, 6, 7, 8],
                    include_mtp: true,
                    dense_family_abi: Some(1),
                    dense_program_abi: Some(1),
                    routed_abi: Some(1),
                    ..Default::default()
                },
            );
            let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();

            if core_code == "fq6" {
                let mut hosted = make_plan_opts(1, 0, Some(bank_manifest.clone()));
                hosted.layout.as_mut().unwrap().host_cache_bytes = Some(768 << 20);
                let report = input.plan(&hosted).unwrap();
                assert!(report.executable() && report.wip_launchable(), "{:?}", report.hints);
                let ledger = report.host_ledger.as_ref().unwrap();
                assert_eq!(report.host_budget_bytes, 768 << 20);
                assert_eq!(ledger.host_budget_bytes, report.host_budget_bytes);
                assert!(ledger.items.iter().all(|item| item.category != Category::Prefix));
                let cell = &report.unqualified_work_warnings.iter()
                    .find(|w| w.area == "prefix_cache").unwrap().cell;
                for key in ["checkpoint=fitq", "host-prefix=local", "mtp-depth=3", "decode-graphs=off"] {
                    assert!(cell.split('/').any(|field| field == key), "missing {key} in {cell}");
                }
                assert!(cell.contains(&format!("view-fingerprint={}", view.fingerprint())));
            }

            for (rtx, sparks) in [(1, 0), (2, 0), (1, 1), (1, 2), (1, 4), (1, 8)] {
                let opts = make_plan_opts(rtx, sparks, Some(bank_manifest.clone()));
                let report = input.plan(&opts).unwrap_or_else(|e| {
                    panic!("Nano {core_code} {rtx}xRTX+{sparks}Sparks plan failed: {e:#}")
                });
                let label = format!("Nano {core_code} {rtx}xRTX+{sparks}Sparks");
                assert!(
                    report.fits && report.placement_supported && report.executable(),
                    "{label}: expected executable Serving plan, hints={:?}",
                    report.hints
                );
                assert_eq!(report.runtime, Some(RuntimeStatus::Serving), "{label}");
                let expected_span = if sparks == 0 { 4096u64 } else { 8256u64 };
                assert_eq!(report.prefill_span_rows, Some(expected_span), "{label}");
                assert_eq!(
                    report.prefill_reserve_rows,
                    Some(cuteafd_loader_placement::serving_capacity::prefill_waves::RESERVE_ROWS),
                    "{label}"
                );
                let rt_shape = cuteafd_loader_placement::serving_capacity::prefill_waves::prefill_shape(
                    sparks,
                    crate::plan::families::nemochonk::prefill_limits(),
                    cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillOverrides {
                        reserve_rows: report.prefill_reserve_rows,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(rt_shape.span_rows, expected_span, "{label}");
                let mem = report.memory_layout.as_ref().expect("solved memory_layout");
                assert_eq!(mem.devices.len(), rtx + sparks, "{label}");
                for dev in &mem.devices {
                    assert!(
                        dev.used_bytes() <= dev.capacity_bytes,
                        "{label}: {:?}{} exceeded capacity",
                        dev.kind,
                        dev.index
                    );
                    assert!(
                        !dev.items.iter().any(|i| i.group.eq_ignore_ascii_case("other")),
                        "{label}: forbidden other item on {:?}{}",
                        dev.kind,
                        dev.index
                    );
                }
                let inv = report.fitq2.as_ref().expect("fitq2 inventory");
                assert_eq!(inv.expert_tile_order, Some(ExpertTileOrder::InputMajor));
                let acc = inv.resident_accounting.as_ref().expect("resident_accounting");
                assert_eq!(acc.other_bytes, 0, "{label}: nonzero other_bytes");
                assert_eq!(acc.exact_bytes, inv.exact_bytes, "{label}: exact mismatch");
                assert!(acc.peak_transient_staging_bytes > 0, "{label}: zero transient peak");
                assert!(
                    render(&report).contains("native FITQ executable"),
                    "{label}: render must report native FITQ executable"
                );
            }

            // Pre-C5/C6 banks (fitq_abi = 2 or omitted on dense family, dense prog, or routed)
            // MUST fail closed (`fits=false`, `placement_supported=false`, `executable()=false`),
            // while still reporting exact `ResidentAccounting` (`other_bytes == 0`) & solved layout!
            for (bad_label, bad_opts) in [
                (
                    "dense family fitq_abi=2",
                    Fitq2BankFixtureOpts {
                        dense_family_abi: Some(2),
                        ..Default::default()
                    },
                ),
                (
                    "dense family fitq_abi omitted",
                    Fitq2BankFixtureOpts {
                        dense_family_abi: None,
                        ..Default::default()
                    },
                ),
                (
                    "dense program fitq_abi=2",
                    Fitq2BankFixtureOpts {
                        dense_program_abi: Some(2),
                        ..Default::default()
                    },
                ),
                (
                    "routed fitq_abi=2",
                    Fitq2BankFixtureOpts {
                        routed_abi: Some(2),
                        ..Default::default()
                    },
                ),
                (
                    "routed fitq_abi omitted",
                    Fitq2BankFixtureOpts {
                        routed_abi: None,
                        ..Default::default()
                    },
                ),
            ] {
                let bad_dir = tempfile::tempdir().unwrap();
                let bad_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                    bad_dir.path(),
                    &cfg,
                    &catalog,
                    &bad_opts,
                );
                let report = input
                    .plan(&make_plan_opts(1, 0, Some(bad_manifest)))
                    .unwrap();
                assert!(
                    !report.fits && !report.placement_supported && !report.executable() && !report.wip_launchable(),
                    "Nano {core_code} {bad_label}: pre-C5/C6 bank MUST fail closed"
                );
                assert_eq!(report.runtime, Some(RuntimeStatus::Planned));
                assert!(!report.hints.is_empty(), "{bad_label}: expected refusal hint");
                let refused = report
                    .memory_layout
                    .as_ref()
                    .unwrap_or_else(|| panic!("{bad_label}: refusal memory layout present"));
                assert!(
                    refused.devices.is_empty()
                        && refused.pool_tokens == 0
                        && refused.waste.is_empty(),
                    "{bad_label}: refused plan must clear device allocations, got {refused:?}"
                );
                assert_eq!(
                    report
                        .fitq2
                        .as_ref()
                        .unwrap()
                        .resident_accounting
                        .as_ref()
                        .unwrap()
                        .other_bytes,
                    0
                );
            }

            // Keep an empty refusal layout (devices cleared, pool_tokens 0) plus the explicit missing path note.
            let missing = bank_dir.path().join("nonexistent-PROGRAMS.json");
            for (path, doc) in [
                (missing.clone(), None),
                (bank_dir.path().join("foreign.json"), Some(json!({"families": {}, "programs": []}))),
                (bank_dir.path().join("other-geometries.json"), Some(json!({
                    "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": []}},
                    "programs": []
                }))),
            ] {
                if let Some(doc) = doc {
                    std::fs::write(&path, doc.to_string()).unwrap();
                }
                let opts = make_plan_opts(1, 0, Some(path.clone()));
                let report = input.plan(&opts).unwrap();
                assert_serving_refused(&report);
                assert_eq!(report.runtime, Some(RuntimeStatus::Planned));
                let refused = report
                    .memory_layout
                    .as_ref()
                    .unwrap_or_else(|| panic!("{:?}", report.hints));
                assert!(
                    refused.devices.is_empty()
                        && refused.pool_tokens == 0
                        && refused.waste.is_empty(),
                    "refused plan must clear device allocations: {refused:?}"
                );
                assert!(report.hints.iter().any(|h| h.what.contains("program bank unavailable")
                    && (path != missing || h.what.contains(&missing.display().to_string()))), "{:?}", report.hints);
                assert!(refused.notes.iter().any(|n| n.contains("program bank unavailable")
                    && (path != missing || n.contains(&missing.display().to_string()))), "{:?}", refused.notes);
            }

            // Uneven Nano Spark worlds (`3/5/6/7`) plan end-to-end via `gcd(N, U)` EPxTP (#1505);
            // 9 Sparks fails closed!
            for odd_sparks in [3usize, 5, 6, 7] {
                let split = cuteafd_core::tp_units::fitq_spark_split(
                    odd_sparks,
                    cfg.moe.expert_hidden_dim,
                )
                .unwrap();
                let opts = make_plan_opts(1, odd_sparks, Some(bank_manifest.clone()));
                let report = input.plan(&opts).unwrap_or_else(|e| {
                    panic!("Nano {core_code} 1xRTX+{odd_sparks}Sparks plan failed: {e:#}")
                });
                let label = format!("Nano {core_code} 1xRTX+{odd_sparks}Sparks");
                assert!(
                    report.fits && report.placement_supported && report.executable(),
                    "{label}: expected executable Serving plan, hints={:?}",
                    report.hints
                );
                assert!(
                    report
                        .unqualified_work_warnings
                        .iter()
                        .any(|w| w.area == "fitq2_spark_world" && w.family == "nemochonk"),
                    "{label}: explicit uneven world must emit fitq2_spark_world warning: {:?}",
                    report.unqualified_work_warnings
                );
                assert_eq!(report.runtime, Some(RuntimeStatus::Serving), "{label}");
                let inv = report.fitq2.as_ref().expect("fitq2 inventory");
                assert_eq!((inv.routed_ep, inv.routed_tp), (split.ep, split.tp), "{label}");
                assert_eq!(
                    inv.resident_accounting.as_ref().unwrap().other_bytes,
                    0,
                    "{label}"
                );
                let mem = report.memory_layout.as_ref().expect("solved memory_layout");
                assert_eq!(mem.devices.len(), 1 + odd_sparks, "{label}");
                for dev in &mem.devices {
                    assert!(dev.used_bytes() <= dev.capacity_bytes, "{label}");
                    assert!(
                        !dev.items.iter().any(|i| i.group.eq_ignore_ascii_case("other")),
                        "{label}"
                    );
                }
            }
            let refused_9 = match input.plan(&make_plan_opts(1, 9, Some(bank_manifest.clone()))) {
                Err(_) => true,
                Ok(r) => !r.fits && !r.placement_supported && !r.executable(),
            };
            assert!(refused_9, "Nano {core_code} 9 Sparks must fail closed");

            // #1505 R3 Point 2: automatic Spark count selection for Nano stays within `[1, 2, 4, 8]`.
            if core_code == "fq6" {
                let mut auto_opts = make_plan_opts(1, 8, Some(bank_manifest.clone()));
                auto_opts.spark_budget_bytes = Some(115u64 << 30);
                for (available, want) in [(8usize, 8usize), (7, 4), (6, 4), (5, 4), (4, 4), (3, 2)] {
                    let auto = input.plan_spark_count(&auto_opts, available, None).unwrap();
                    assert!(auto.executable(), "Nano auto {available}: {:?}", auto.hints);
                    assert_eq!(auto.spark_ranks, want, "Nano auto {available}");
                    assert_eq!(auto.spark_count_warning.is_some(), available != want, "Nano auto {available}");
                    assert!(
                        auto.unqualified_work_warnings.iter().all(|w| w.area != "fitq2_spark_world"),
                        "Nano auto {available} must not emit fitq2_spark_world: {:?}",
                        auto.unqualified_work_warnings
                    );
                }
            }

            // Verify 1-for-1 parity between `#1061` dense+exact staging regions and
            // `trunk_core_regions_with_compact` / `mtp_core_regions_with_compact` at TP1 & TP2.
            let manifest = view.fitq2().unwrap();
            for ranks in [1usize, 2] {
                let cat_r = Fitq2Catalog::open(&cfg, &view, ranks).unwrap();
                for rank in 0..ranks {
                    let dense_plans =
                        fitq2::plan_core_dense_staging(&cfg, &cat_r, manifest, rank, ranks, false)
                            .unwrap();
                    let exact_plan =
                        fitq2::plan_core_exact_staging(&cfg, &cat_r, manifest, rank, ranks, false)
                            .unwrap();
                    let mut staged_regions: BTreeMap<String, usize> = exact_plan
                        .arena_regions()
                        .unwrap()
                        .into_iter()
                        .collect();
                    for p in &dense_plans {
                        for (k, v) in p.arena_regions() {
                            assert!(
                                staged_regions.insert(k.clone(), v).is_none(),
                                "duplicate region {k}"
                            );
                        }
                    }
                    let expected_regions: BTreeMap<String, usize> =
                        crate::families::nemochonk::weights::trunk_core_regions_with_compact(
                            &cfg,
                            &cat_r.exact_tensors,
                            cat_r.core_mode,
                            rank,
                            ranks,
                            &cat_r.core_projections,
                            &BTreeMap::new(),
                        )
                        .unwrap()
                        .into_iter()
                        .collect();
                    assert_eq!(
                        staged_regions, expected_regions,
                        "Nano {core_code} TP{ranks} r{rank}: #1061 core regions != trunk_core_regions_with_compact"
                    );
                }
                let mtp_dense =
                    fitq2::plan_core_dense_staging(&cfg, &cat_r, manifest, 0, 1, true).unwrap();
                let mtp_exact =
                    fitq2::plan_core_exact_staging(&cfg, &cat_r, manifest, 0, 1, true).unwrap();
                let mut mtp_staged: BTreeMap<String, usize> =
                    mtp_exact.arena_regions().unwrap().into_iter().collect();
                for p in &mtp_dense {
                    for (k, v) in p.arena_regions() {
                        assert!(mtp_staged.insert(k.clone(), v).is_none());
                    }
                }
                let mtp_expected: BTreeMap<String, usize> =
                    crate::families::nemochonk::weights::mtp_core_regions_with_compact(
                        &cfg,
                        &cat_r.exact_tensors,
                        cat_r.core_mode,
                        &cat_r.core_projections,
                        &BTreeMap::new(),
                    )
                    .unwrap()
                    .into_iter()
                    .collect();
                assert_eq!(mtp_staged, mtp_expected, "Nano {core_code} MTP regions mismatch");
                let mtp_routed = fitq2::plan_mtp_routed_staging(
                    &cat_r,
                    &view,
                    ExpertTileOrder::InputMajor,
                )
                .unwrap()
                .expect("MTP FITQ 2.0 routed staging");
                assert!(!mtp_routed.gated);
            }
        }

        // 2. Flash (`fq6` & `plain8`) across TP1/TP2 and valid even H128 Spark worlds (`1/2/4/7/8`).
        for core_code in ["fq6", "plain8"] {
            let dir = tempfile::tempdir().unwrap();
            let cfg = write_fitq2(
                dir.path(),
                &flash_params_json(),
                &Fitq2FixtureOpts {
                    core_code,
                    include_mtp: true,
                    ..Default::default()
                },
            );
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let catalog = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
            let bank_dir = tempfile::tempdir().unwrap();
            let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bank_dir.path(),
                &cfg,
                &catalog,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1, 2],
                    spark_worlds: vec![1, 2, 3, 4, 5, 6, 7, 8],
                    include_mtp: true,
                    dense_family_abi: Some(1),
                    dense_program_abi: Some(1),
                    routed_abi: Some(1),
                    ..Default::default()
                },
            );
            let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();

            for (rtx, sparks) in [(1, 2), (1, 4), (1, 7), (1, 8), (2, 2), (2, 4), (2, 8)] {
                let opts = make_plan_opts(rtx, sparks, Some(bank_manifest.clone()));
                let report = input.plan(&opts).unwrap_or_else(|e| {
                    panic!("Flash {core_code} {rtx}xRTX+{sparks}Sparks plan failed: {e:#}")
                });
                let label = format!("Flash {core_code} {rtx}xRTX+{sparks}Sparks");
                assert!(
                    report.fits && report.placement_supported && report.executable(),
                    "{label}: expected executable Serving plan, hints={:?}",
                    report.hints
                );
                assert_eq!(report.runtime, Some(RuntimeStatus::Serving), "{label}");
                let expected_span = if sparks == 0 { 4096u64 } else { 8256u64 };
                assert_eq!(report.prefill_span_rows, Some(expected_span), "{label}");
                assert_eq!(
                    report.prefill_reserve_rows,
                    Some(cuteafd_loader_placement::serving_capacity::prefill_waves::RESERVE_ROWS),
                    "{label}"
                );
                let rt_shape = cuteafd_loader_placement::serving_capacity::prefill_waves::prefill_shape(
                    sparks,
                    crate::plan::families::nemochonk::prefill_limits(),
                    cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillOverrides {
                        reserve_rows: report.prefill_reserve_rows,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(rt_shape.span_rows, expected_span, "{label}");
                let acc = report
                    .fitq2
                    .as_ref()
                    .unwrap()
                    .resident_accounting
                    .as_ref()
                    .unwrap();
                assert_eq!(acc.other_bytes, 0, "{label}");
                let mem = report.memory_layout.as_ref().unwrap();
                for dev in &mem.devices {
                    assert!(dev.used_bytes() <= dev.capacity_bytes, "{label}");
                    assert!(
                        !dev.items.iter().any(|i| i.group.eq_ignore_ascii_case("other")),
                        "{label}"
                    );
                }
            }
            // Inventory-only call (`options.layout == None`) reports exact `ResidentAccounting`
            // (`other_bytes == 0`) while staying fail-closed (`Planned`, `fits=false`, `executable()=false`).
            let inv_only_opts = PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(2),
                vision: MediaMode::Off,
                layout: None,
                ..Default::default()
            };
            let inv_only = input.plan(&inv_only_opts).unwrap();
            assert_serving_refused(&inv_only);
            assert_eq!(inv_only.runtime, Some(RuntimeStatus::Planned));
            assert!(inv_only.memory_layout.is_none());
            assert_eq!(
                inv_only
                    .fitq2
                    .as_ref()
                    .unwrap()
                    .resident_accounting
                    .as_ref()
                    .unwrap()
                    .other_bytes,
                0
            );

            // Flash 1xRTX + 1 Spark (even H128=56 % 1 == 0): verifies clean capacity refusal or fit
            // with zero panic and exact accounting; automatic selection keeps `[1, 2, 4, 7, 8]`
            // (preserving 7 Sparks!), while explicit uneven worlds (`3/5/6`) succeed with `[UNQUALIFIED_WORK]`.
            if core_code == "fq6" {
                let mut auto_opts = make_plan_opts(1, 8, Some(bank_manifest.clone()));
                auto_opts.spark_budget_bytes = Some(115u64 << 30);
                for (available, want) in [(8usize, 8usize), (7, 7), (6, 4), (5, 4), (4, 4), (3, 2)] {
                    let auto = input.plan_spark_count(&auto_opts, available, None).unwrap();
                    assert!(auto.executable(), "Flash auto {available}: {:?}", auto.hints);
                    assert_eq!(auto.spark_ranks, want, "Flash auto {available}");
                    assert_eq!(auto.spark_count_warning.is_some(), available != want, "Flash auto {available}");
                    assert!(
                        auto.unqualified_work_warnings.iter().all(|w| w.area != "fitq2_spark_world"),
                        "Flash auto {available} must not emit fitq2_spark_world: {:?}",
                        auto.unqualified_work_warnings
                    );
                }
                for odd_sparks in [3usize, 5, 6] {
                    let explicit = input
                        .plan_spark_count(&make_plan_opts(1, odd_sparks, Some(bank_manifest.clone())), 8, Some(odd_sparks))
                        .unwrap();
                    assert!(explicit.executable(), "Flash explicit {odd_sparks}: {:?}", explicit.hints);
                    assert_eq!(explicit.spark_ranks, odd_sparks);
                    assert!(
                        explicit
                            .unqualified_work_warnings
                            .iter()
                            .any(|w| w.area == "fitq2_spark_world" && w.family == "nemochonk"),
                        "Flash explicit {odd_sparks} must emit fitq2_spark_world: {:?}",
                        explicit.unqualified_work_warnings
                    );
                }
            }
            let flash_1s = input.plan(&make_plan_opts(1, 1, Some(bank_manifest.clone()))).unwrap();
            assert_eq!(
                flash_1s
                    .fitq2
                    .as_ref()
                    .unwrap()
                    .resident_accounting
                    .as_ref()
                    .unwrap()
                    .other_bytes,
                0
            );
            // Uneven Flash Spark worlds (`3/5/6`) plan end-to-end via `gcd(N, U)` EPxTP (#1505);
            // 9 Sparks fails closed!
            for odd_sparks in [3usize, 5, 6] {
                let split = cuteafd_core::tp_units::fitq_spark_split(
                    odd_sparks,
                    cfg.moe.expert_hidden_dim,
                )
                .unwrap();
                let opts = make_plan_opts(1, odd_sparks, Some(bank_manifest.clone()));
                let report = input.plan(&opts).unwrap_or_else(|e| {
                    panic!("Flash {core_code} 1xRTX+{odd_sparks}Sparks plan failed: {e:#}")
                });
                let label = format!("Flash {core_code} 1xRTX+{odd_sparks}Sparks");
                assert!(
                    report.fits && report.placement_supported && report.executable(),
                    "{label}: expected executable Serving plan, hints={:?}",
                    report.hints
                );
                assert_eq!(report.runtime, Some(RuntimeStatus::Serving), "{label}");
                let inv = report.fitq2.as_ref().expect("fitq2 inventory");
                assert_eq!((inv.routed_ep, inv.routed_tp), (split.ep, split.tp), "{label}");
                assert_eq!(
                    inv.resident_accounting.as_ref().unwrap().other_bytes,
                    0,
                    "{label}"
                );
                let mem = report.memory_layout.as_ref().expect("solved memory_layout");
                assert_eq!(mem.devices.len(), 1 + odd_sparks, "{label}");
                for dev in &mem.devices {
                    assert!(dev.used_bytes() <= dev.capacity_bytes, "{label}");
                    assert!(
                        !dev.items.iter().any(|i| i.group.eq_ignore_ascii_case("other")),
                        "{label}"
                    );
                }
            }
            let refused_9 = match input.plan(&make_plan_opts(1, 9, Some(bank_manifest.clone()))) {
                Err(_) => true,
                Ok(r) => !r.fits && !r.placement_supported && !r.executable(),
            };
            assert!(refused_9, "Flash {core_code} 9 Sparks must fail closed");
        }

        // 3. Minimal/tiny synthetic geometry (outside Nano/Flash AOT geometries) MUST stay
        //    fail-closed (`Planned`, `executable() == false`) even when solved layout fits!
        let tiny_dir = tempfile::tempdir().unwrap();
        let _tiny_cfg = write_fitq2(
            tiny_dir.path(),
            &tiny_params_json(),
            &Fitq2FixtureOpts::default(),
        );
        let tiny_view = CheckpointView::select(tiny_dir.path(), CoreView::Original).unwrap();
        let tiny_input = PlanInput::open_view_with_families(&tiny_view, crate::FAMILIES).unwrap();
        let tiny_report = tiny_input.plan(&make_plan_opts(1, 0, None)).unwrap();
        assert!(
            !tiny_report.fits
                && !tiny_report.placement_supported
                && !tiny_report.executable()
                && !tiny_report.wip_launchable(),
            "tiny synthetic fixture without Nano/Flash AOT bank must fail closed"
        );
        assert_eq!(tiny_report.runtime, Some(RuntimeStatus::Planned));
        assert_eq!(
            tiny_report
                .fitq2
                .as_ref()
                .unwrap()
                .resident_accounting
                .as_ref()
                .unwrap()
                .other_bytes,
            0
        );
    }

    #[test]
    fn fitq2_program_bank_and_executable_plan_refuse_missing_or_corrupt_runtime_artifacts() {
        use crate::families::nemochonk::fitq2::{
            verify_fitq2_program_bank, Fitq2ProgramBankRequest,
        };
        use cuteafd_loader_plan::plan::RuntimeStatus;

        let make_plan_opts = |rtx: usize, sparks: usize, manifest: PathBuf| {
            let mut opts = plan_options(rtx, sparks, 16, 64);
            opts.vision = MediaMode::Off;
            let layout = opts.layout.as_mut().unwrap();
            layout.spark_rank_bytes = vec![115u64 << 30; sparks];
            layout.native_mtp_layers = 3;
            layout.decode_graphs = false;
            layout.host_cache_bytes = Some(0);
            layout.workspace_manifest = Some(manifest);
            opts
        };

        let assert_plan_refused = |input: &PlanInput, opts: &PlanOptions, expected_substr: &str, tag: &str| {
            let report = input.plan(opts).unwrap();
            assert!(
                !report.fits
                    && !report.placement_supported
                    && !report.executable()
                    && !report.wip_launchable(),
                "{tag}: expected fail-closed plan, got fits={} supported={} runtime={:?}",
                report.fits,
                report.placement_supported,
                report.runtime
            );
            assert_eq!(report.runtime, Some(RuntimeStatus::Planned), "{tag}");
            let combined: String = report
                .hints
                .iter()
                .map(|h| h.what.as_str())
                .collect::<Vec<_>>()
                .join(" | ");
            assert!(
                combined.contains(expected_substr),
                "{tag}: expected hint containing {expected_substr:?}, got {combined:?}"
            );
        };

        // 1. RTX trunk export (`Nano 1xRTX + 0 Sparks`): removing/truncating `libcuteafd_exl3.so`,
        //    `routes/libv41_exl3_routes.so`, `routes/v41_exl3_routes.json`, or `trellis_lut.bin`
        //    (or corrupting LUT/route hashes) while leaving `v41_exl3.json` intact MUST refuse!
        let nano_dir = tempfile::tempdir().unwrap();
        let nano_cfg = write_fitq2(
            nano_dir.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts {
                core_code: "fq6",
                include_mtp: true,
                ..Default::default()
            },
        );
        let nano_view = CheckpointView::select(nano_dir.path(), CoreView::Original).unwrap();
        let nano_cat = Fitq2Catalog::open(&nano_cfg, &nano_view, 1).unwrap();
        let nano_input = PlanInput::open_view_with_families(&nano_view, crate::FAMILIES).unwrap();
        let nano_pkg = Exl3Codebook::FitqF32
            .package_name("nemochonk_nano", nano_cat.routed_manifest.decoder_tiers());

        enum ArtifactFault {
            Remove,
            TruncateEmpty,
            CorruptSameSize,
        }
        for (tag, rel_path, fault, want_substr) in [
            (
                "RTX missing libcuteafd_exl3.so",
                "rtx-tp1/m4096/libcuteafd_exl3.so",
                ArtifactFault::Remove,
                "libcuteafd_exl3.so",
            ),
            (
                "RTX empty 0-byte libcuteafd_exl3.so",
                "rtx-tp1/m4096/libcuteafd_exl3.so",
                ArtifactFault::TruncateEmpty,
                "empty (0 bytes)",
            ),
            (
                "RTX missing routes/libv41_exl3_routes.so",
                "rtx-tp1/m4096/routes/libv41_exl3_routes.so",
                ArtifactFault::Remove,
                "libv41_exl3_routes.so",
            ),
            (
                "RTX missing routes/v41_exl3_routes.json",
                "rtx-tp1/m4096/routes/v41_exl3_routes.json",
                ArtifactFault::Remove,
                "v41_exl3_routes.json",
            ),
            (
                "RTX corrupt routes/v41_exl3_routes.json sha256",
                "rtx-tp1/m4096/routes/v41_exl3_routes.json",
                ArtifactFault::CorruptSameSize,
                "sha256",
            ),
            (
                "RTX missing trellis_lut.bin",
                "rtx-tp1/m4096/trellis_lut.bin",
                ArtifactFault::Remove,
                "trellis_lut.bin",
            ),
            (
                "RTX corrupt trellis_lut.bin sha256",
                "rtx-tp1/m4096/trellis_lut.bin",
                ArtifactFault::CorruptSameSize,
                "sha256",
            ),
        ] {
            let bank_dir = tempfile::tempdir().unwrap();
            let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bank_dir.path(),
                &nano_cfg,
                &nano_cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![],
                    include_mtp: true,
                    ..Default::default()
                },
            );
            let target = bank_dir
                .path()
                .join("share/exl3")
                .join(&nano_pkg)
                .join(rel_path);
            let manifest_file = bank_dir
                .path()
                .join("share/exl3")
                .join(&nano_pkg)
                .join("rtx-tp1/m4096/v41_exl3.json");
            match fault {
                ArtifactFault::Remove => std::fs::remove_file(&target).unwrap(),
                ArtifactFault::TruncateEmpty => std::fs::write(&target, b"").unwrap(),
                ArtifactFault::CorruptSameSize => {
                    let mut bytes = std::fs::read(&target).unwrap();
                    bytes[0] ^= 0xFF;
                    std::fs::write(&target, &bytes).unwrap();
                }
            }
            assert!(manifest_file.is_file(), "{tag}: v41_exl3.json must remain intact");

            let req = Fitq2ProgramBankRequest {
                manifest_path: &bank_manifest,
                rtx_gpus: 1,
                sparks: 0,
                onboard_layers: nano_cfg.moe_blocks().len(),
                mtp: true,
                decode_rows: 64,
                prefill_rows: 4096,
                prefill_waves: 1,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            let err = verify_fitq2_program_bank(&nano_cfg, &nano_cat, &req)
                .expect_err(&format!("{tag}: verify_fitq2_program_bank must refuse"));
            assert!(
                format!("{err:#}").contains(want_substr),
                "{tag}: expected {want_substr:?} in error, got {err:#}"
            );
            assert_plan_refused(
                &nano_input,
                &make_plan_opts(1, 0, bank_manifest),
                want_substr,
                tag,
            );
        }

        // 2. MTP export (`Nano 2xRTX + 0 Sparks`, where trunk uses `rtx-tp2` and ONLY MTP opens
        //    `rtx-tp1`): deleting `rtx-tp1/m80/libcuteafd_exl3.so` or `routes/libv41_exl3_routes.so`
        //    while leaving `v41_exl3.json` and all `rtx-tp2/*` intact MUST refuse!
        let nano_cat_tp2 = Fitq2Catalog::open(&nano_cfg, &nano_view, 2).unwrap();
        for (tag, rel_path, want_substr) in [
            (
                "MTP missing libcuteafd_exl3.so",
                "rtx-tp1/m80/libcuteafd_exl3.so",
                "libcuteafd_exl3.so",
            ),
            (
                "MTP missing routes/libv41_exl3_routes.so",
                "rtx-tp1/m80/routes/libv41_exl3_routes.so",
                "libv41_exl3_routes.so",
            ),
        ] {
            let bank_dir = tempfile::tempdir().unwrap();
            let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bank_dir.path(),
                &nano_cfg,
                &nano_cat_tp2,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![2],
                    spark_worlds: vec![],
                    include_mtp: true,
                    ..Default::default()
                },
            );
            let target = bank_dir
                .path()
                .join("share/exl3")
                .join(&nano_pkg)
                .join(rel_path);
            std::fs::remove_file(&target).unwrap();
            assert!(
                bank_dir
                    .path()
                    .join("share/exl3")
                    .join(&nano_pkg)
                    .join("rtx-tp1/m80/v41_exl3.json")
                    .is_file()
            );

            let req = Fitq2ProgramBankRequest {
                manifest_path: &bank_manifest,
                rtx_gpus: 2,
                sparks: 0,
                onboard_layers: nano_cfg.moe_blocks().len(),
                mtp: true,
                decode_rows: 64,
                prefill_rows: 4096,
                prefill_waves: 1,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            let err = verify_fitq2_program_bank(&nano_cfg, &nano_cat_tp2, &req)
                .expect_err(&format!("{tag}: verify_fitq2_program_bank must refuse"));
            let err_str = format!("{err:#}");
            assert!(
                err_str.contains("MTP") && err_str.contains(want_substr),
                "{tag}: expected MTP + {want_substr:?}, got {err_str}"
            );
            assert_plan_refused(
                &nano_input,
                &make_plan_opts(2, 0, bank_manifest),
                want_substr,
                tag,
            );
        }

        // 3. Spark export (`Flash 1xRTX + 2 Sparks`): deleting `libcuteafd_exl3.so`,
        //    `routes/libv41_exl3_routes.so`, or `trellis_lut.bin` from a Spark rank export
        //    while leaving `v41_exl3.json` intact MUST refuse!
        let flash_dir = tempfile::tempdir().unwrap();
        let flash_cfg = write_fitq2(
            flash_dir.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts {
                core_code: "fq6",
                include_mtp: true,
                ..Default::default()
            },
        );
        let flash_view = CheckpointView::select(flash_dir.path(), CoreView::Original).unwrap();
        let flash_cat = Fitq2Catalog::open(&flash_cfg, &flash_view, 1).unwrap();
        let flash_input = PlanInput::open_view_with_families(&flash_view, crate::FAMILIES).unwrap();
        let flash_pkg = Exl3Codebook::FitqF32
            .package_name("nemochonk_flash", flash_cat.routed_manifest.decoder_tiers());

        for (tag, rel_path, want_substr) in [
            (
                "Spark missing libcuteafd_exl3.so",
                "tp2-rank1/m80/libcuteafd_exl3.so",
                "libcuteafd_exl3.so",
            ),
            (
                "Spark missing routes/libv41_exl3_routes.so",
                "tp2-rank0/m256/routes/libv41_exl3_routes.so",
                "libv41_exl3_routes.so",
            ),
            (
                "Spark missing trellis_lut.bin",
                "tp2-rank1/m1/trellis_lut.bin",
                "trellis_lut.bin",
            ),
        ] {
            let bank_dir = tempfile::tempdir().unwrap();
            let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bank_dir.path(),
                &flash_cfg,
                &flash_cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![2],
                    include_mtp: true,
                    ..Default::default()
                },
            );
            let target = bank_dir
                .path()
                .join("share/exl3")
                .join(&flash_pkg)
                .join(rel_path);
            std::fs::remove_file(&target).unwrap();

            let req = Fitq2ProgramBankRequest {
                manifest_path: &bank_manifest,
                rtx_gpus: 1,
                sparks: 2,
                onboard_layers: 2,
                mtp: true,
                decode_rows: 64,
                prefill_rows: 2752,
                prefill_waves: 3,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            let err = verify_fitq2_program_bank(&flash_cfg, &flash_cat, &req)
                .expect_err(&format!("{tag}: verify_fitq2_program_bank must refuse"));
            let err_str = format!("{err:#}");
            assert!(
                err_str.contains("Spark") && err_str.contains(want_substr),
                "{tag}: expected Spark + {want_substr:?}, got {err_str}"
            );
            assert_plan_refused(
                &flash_input,
                &make_plan_opts(1, 2, bank_manifest),
                want_substr,
                tag,
            );
        }

        // 4. Direct export (`direct == true`) does NOT require `route_preparation` /
        //    `libv41_exl3_routes.so`, while still requiring `libcuteafd_exl3.so` + `trellis_lut.bin`.
        {
            let bank_dir = tempfile::tempdir().unwrap();
            let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bank_dir.path(),
                &nano_cfg,
                &nano_cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![],
                    include_mtp: true,
                    ..Default::default()
                },
            );
            let m1_dir = bank_dir
                .path()
                .join("share/exl3")
                .join(&nano_pkg)
                .join("rtx-tp1/m1");
            let mut m1_doc: Value =
                serde_json::from_slice(&std::fs::read(m1_dir.join("v41_exl3.json")).unwrap())
                    .unwrap();
            m1_doc["direct"] = json!(true);
            m1_doc.as_object_mut().unwrap().remove("route_preparation");
            std::fs::write(
                m1_dir.join("v41_exl3.json"),
                serde_json::to_vec_pretty(&m1_doc).unwrap(),
            )
            .unwrap();
            std::fs::remove_dir_all(m1_dir.join("routes")).unwrap();

            let req = Fitq2ProgramBankRequest {
                manifest_path: &bank_manifest,
                rtx_gpus: 1,
                sparks: 0,
                onboard_layers: nano_cfg.moe_blocks().len(),
                mtp: true,
                decode_rows: 64,
                prefill_rows: 4096,
                prefill_waves: 1,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            verify_fitq2_program_bank(&nano_cfg, &nano_cat, &req)
                .expect("direct=true export without routes/ must pass when core .so + LUT exist");

            std::fs::remove_file(m1_dir.join("libcuteafd_exl3.so")).unwrap();
            assert!(
                verify_fitq2_program_bank(&nano_cfg, &nano_cat, &req).is_err(),
                "direct=true export missing libcuteafd_exl3.so must still refuse"
            );
        }

        // 5. Sibling `../lib/exl3` install layout (matching `/opt/cuteafd/share/PROGRAMS.json` +
        //    `/opt/cuteafd/lib/exl3/...`) verifies identically and still refuses missing `.so`.
        {
            let bank_dir = tempfile::tempdir().unwrap();
            let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bank_dir.path(),
                &nano_cfg,
                &nano_cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![],
                    include_mtp: true,
                    ..Default::default()
                },
            );
            let lib_dir = bank_dir.path().join("lib");
            std::fs::create_dir_all(&lib_dir).unwrap();
            std::fs::rename(bank_dir.path().join("share/exl3"), lib_dir.join("exl3")).unwrap();

            let req = Fitq2ProgramBankRequest {
                manifest_path: &bank_manifest,
                rtx_gpus: 1,
                sparks: 0,
                onboard_layers: nano_cfg.moe_blocks().len(),
                mtp: true,
                decode_rows: 64,
                prefill_rows: 4096,
                prefill_waves: 1,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            verify_fitq2_program_bank(&nano_cfg, &nano_cat, &req)
                .expect("../lib/exl3 layout must verify cleanly");
            std::fs::remove_file(
                lib_dir
                    .join("exl3")
                    .join(&nano_pkg)
                    .join("rtx-tp1/m80/libcuteafd_exl3.so"),
            )
            .unwrap();
            assert!(
                verify_fitq2_program_bank(&nano_cfg, &nano_cat, &req).is_err(),
                "../lib/exl3 missing libcuteafd_exl3.so must refuse"
            );
        }

        // 6. Static ELF64 shared-object validation on BOTH `libcuteafd_exl3.so` and
        //    `routes/libv41_exl3_routes.so`: nonempty invalid bytes, truncated headers,
        //    wrong ELF type (`ET_EXEC`), wrong class/endianness, oversized header/entry sizes
        //    (`e_ehsize != 64`, `e_phentsize != 56`, `e_shentsize != 64`), missing/empty/malformed
        //    or unmapped/offset-mismatched `PT_DYNAMIC`, truncated headers/segments, and wrong
        //    target `e_machine` (AArch64 on x86-64 RTX/MTP exports and x86-64 on Spark `[12, 1]`
        //    exports) MUST all fail closed in both `verify_fitq2_program_bank` and
        //    `fitq2_executable_plan`.
        {
            const WRONG_HOST_ELF_MACHINE: u16 = if HOST_ELF_MACHINE == 62 { 183 } else { 62 };
            let valid_elf = synthetic_elf64_shared_object(HOST_ELF_MACHINE);
            let mut non_elf_128 = vec![b'X'; 128];
            non_elf_128[..10].copy_from_slice(b"not-an-elf");

            let truncated_16 = valid_elf[..16].to_vec();

            let mut et_exec = valid_elf.clone();
            et_exec[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC instead of ET_DYN

            let mut elf32 = valid_elf.clone();
            elf32[4] = 1; // ELFCLASS32

            let mut big_endian = valid_elf.clone();
            big_endian[5] = 2; // ELFDATA2MSB

            let mut phdr_past_eof = valid_elf.clone();
            phdr_past_eof[56..58].copy_from_slice(&3u16.to_le_bytes()); // e_phnum=3 needs 232 B > 192 B

            let truncated_mid_phdr = valid_elf[..80].to_vec();

            let mut pt_load_past_eof = valid_elf.clone();
            pt_load_past_eof[96..104].copy_from_slice(&4096u64.to_le_bytes()); // p_filesz > 192 B

            let mut shdr_past_eof = valid_elf.clone();
            shdr_past_eof[40..48].copy_from_slice(&192u64.to_le_bytes()); // e_shoff=192
            shdr_past_eof[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize=64
            shdr_past_eof[60..62].copy_from_slice(&1u16.to_le_bytes()); // e_shnum=1 -> ends at 256 B > 192 B

            // Oversized e_phentsize=64 with completely in-bounds headers + PT_LOAD + PT_DYNAMIC.
            let mut oversized_phentsize = vec![0u8; 208];
            oversized_phentsize[..64].copy_from_slice(&valid_elf[..64]);
            oversized_phentsize[54..56].copy_from_slice(&64u16.to_le_bytes());
            oversized_phentsize[64..120].copy_from_slice(&valid_elf[64..120]);
            oversized_phentsize[96..104].copy_from_slice(&208u64.to_le_bytes());
            oversized_phentsize[104..112].copy_from_slice(&208u64.to_le_bytes());
            oversized_phentsize[128..184].copy_from_slice(&valid_elf[120..176]);
            oversized_phentsize[136..144].copy_from_slice(&192u64.to_le_bytes());
            oversized_phentsize[144..152].copy_from_slice(&192u64.to_le_bytes());
            oversized_phentsize[152..160].copy_from_slice(&192u64.to_le_bytes());

            // Oversized e_ehsize=72 with completely in-bounds headers + PT_LOAD + PT_DYNAMIC.
            let mut oversized_ehsize = vec![0u8; 200];
            oversized_ehsize[..64].copy_from_slice(&valid_elf[..64]);
            oversized_ehsize[32..40].copy_from_slice(&72u64.to_le_bytes());
            oversized_ehsize[52..54].copy_from_slice(&72u16.to_le_bytes());
            oversized_ehsize[72..128].copy_from_slice(&valid_elf[64..120]);
            oversized_ehsize[104..112].copy_from_slice(&200u64.to_le_bytes());
            oversized_ehsize[112..120].copy_from_slice(&200u64.to_le_bytes());
            oversized_ehsize[128..184].copy_from_slice(&valid_elf[120..176]);
            oversized_ehsize[136..144].copy_from_slice(&184u64.to_le_bytes());
            oversized_ehsize[144..152].copy_from_slice(&184u64.to_le_bytes());
            oversized_ehsize[152..160].copy_from_slice(&184u64.to_le_bytes());

            // Oversized e_shentsize=72 with completely in-bounds section header table (192..264).
            let mut oversized_shentsize = valid_elf.clone();
            oversized_shentsize.resize(264, 0);
            oversized_shentsize[40..48].copy_from_slice(&192u64.to_le_bytes());
            oversized_shentsize[58..60].copy_from_slice(&72u16.to_le_bytes());
            oversized_shentsize[60..62].copy_from_slice(&1u16.to_le_bytes());

            // Valid in-bounds ET_DYN with PT_LOAD covering 0..120, but NO PT_DYNAMIC segment.
            let mut no_pt_dynamic = valid_elf[..120].to_vec();
            no_pt_dynamic[56..58].copy_from_slice(&1u16.to_le_bytes());
            no_pt_dynamic[96..104].copy_from_slice(&120u64.to_le_bytes());
            no_pt_dynamic[104..112].copy_from_slice(&120u64.to_le_bytes());

            // In-bounds ET_DYN with empty PT_DYNAMIC (p_filesz=0, p_memsz=0).
            let mut empty_pt_dynamic = valid_elf.clone();
            empty_pt_dynamic[152..160].copy_from_slice(&0u64.to_le_bytes());
            empty_pt_dynamic[160..168].copy_from_slice(&0u64.to_le_bytes());

            // In-bounds ET_DYN with undersized/misaligned PT_DYNAMIC (p_filesz=8 < 16).
            let mut misaligned_pt_dynamic = valid_elf.clone();
            misaligned_pt_dynamic[152..160].copy_from_slice(&8u64.to_le_bytes());
            misaligned_pt_dynamic[160..168].copy_from_slice(&8u64.to_le_bytes());

            // PT_DYNAMIC segment past EOF (176 + 32 = 208 > 192).
            let mut pt_dynamic_past_eof = valid_elf.clone();
            pt_dynamic_past_eof[152..160].copy_from_slice(&32u64.to_le_bytes());
            pt_dynamic_past_eof[160..168].copy_from_slice(&32u64.to_le_bytes());

            // In-bounds PT_DYNAMIC (file 176..192) whose p_vaddr lies completely outside any
            // PT_LOAD virtual mapping (PT_LOAD maps vaddr 0..192, PT_DYNAMIC claims 0x4000..0x4010).
            let mut unmapped_pt_dynamic_vaddr = valid_elf.clone();
            unmapped_pt_dynamic_vaddr[136..144].copy_from_slice(&0x4000u64.to_le_bytes());
            unmapped_pt_dynamic_vaddr[144..152].copy_from_slice(&0x4000u64.to_le_bytes());

            // In-bounds PT_DYNAMIC whose p_vaddr (160..176) falls inside PT_LOAD's virtual range
            // (0..192) and p_offset (176..192) falls inside PT_LOAD's file range (0..192), but
            // (dyn.p_vaddr - load.p_vaddr) != (dyn.p_offset - load.p_offset).
            let mut mismatched_pt_dynamic_vaddr_offset = valid_elf.clone();
            mismatched_pt_dynamic_vaddr_offset[136..144].copy_from_slice(&160u64.to_le_bytes());
            mismatched_pt_dynamic_vaddr_offset[144..152].copy_from_slice(&160u64.to_le_bytes());

            // In-bounds PT_DYNAMIC (file 176..192, vaddr 176..192) that lands only in PT_LOAD's
            // zero-filled BSS tail (PT_LOAD p_filesz=176, p_memsz=192) rather than file-backed bytes.
            let mut bss_only_pt_dynamic = valid_elf.clone();
            bss_only_pt_dynamic[96..104].copy_from_slice(&176u64.to_le_bytes());

            // In-bounds PT_DYNAMIC with p_memsz < p_filesz (0 < 16).
            let mut pt_dynamic_memsz_lt_filesz = valid_elf.clone();
            pt_dynamic_memsz_lt_filesz[160..168].copy_from_slice(&0u64.to_le_bytes());

            // In-bounds PT_DYNAMIC whose virtual memory range extends past PT_LOAD.p_memsz
            // (176 + 32 = 208 > 192).
            let mut pt_dynamic_memsz_past_load = valid_elf.clone();
            pt_dynamic_memsz_past_load[160..168].copy_from_slice(&32u64.to_le_bytes());

            // Valid DSO built for the OTHER supported arch (EM_AARCH64 on x86-64 host).
            let wrong_host_arch = synthetic_elf64_shared_object(WRONG_HOST_ELF_MACHINE);

            let bad_elf_cases: [(&str, Vec<u8>, &str); 23] = [
                ("nonempty short non-ELF", b"not-an-elf".to_vec(), "truncated"),
                ("nonempty 128B non-ELF", non_elf_128, "ELF magic"),
                ("truncated 16B ELF header", truncated_16, "truncated"),
                ("ET_EXEC instead of ET_DYN", et_exec, "ET_DYN"),
                ("ELFCLASS32", elf32, "ELFCLASS64"),
                ("big-endian ELFDATA2MSB", big_endian, "ELFDATA2LSB"),
                ("program header table past EOF", phdr_past_eof, "program header table"),
                ("truncated mid-program-header", truncated_mid_phdr, "program header table"),
                ("PT_LOAD segment past EOF", pt_load_past_eof, "segment 0"),
                ("section header table past EOF", shdr_past_eof, "section header table"),
                ("oversized in-bounds e_phentsize=64", oversized_phentsize, "e_phentsize"),
                ("oversized in-bounds e_ehsize=72", oversized_ehsize, "e_ehsize"),
                ("oversized in-bounds e_shentsize=72", oversized_shentsize, "e_shentsize"),
                ("in-bounds ET_DYN missing PT_DYNAMIC", no_pt_dynamic, "PT_DYNAMIC"),
                ("in-bounds ET_DYN empty PT_DYNAMIC", empty_pt_dynamic, "PT_DYNAMIC"),
                (
                    "in-bounds ET_DYN misaligned PT_DYNAMIC",
                    misaligned_pt_dynamic,
                    "PT_DYNAMIC",
                ),
                ("PT_DYNAMIC segment past EOF", pt_dynamic_past_eof, "segment 1"),
                (
                    "in-bounds PT_DYNAMIC with unmapped p_vaddr outside PT_LOAD",
                    unmapped_pt_dynamic_vaddr,
                    "unmapped ELF64 PT_DYNAMIC",
                ),
                (
                    "in-bounds PT_DYNAMIC with p_vaddr inside PT_LOAD but mismatched file offset",
                    mismatched_pt_dynamic_vaddr_offset,
                    "unmapped ELF64 PT_DYNAMIC",
                ),
                (
                    "in-bounds PT_DYNAMIC covered only by PT_LOAD BSS tail (not file-backed)",
                    bss_only_pt_dynamic,
                    "unmapped ELF64 PT_DYNAMIC",
                ),
                (
                    "in-bounds PT_DYNAMIC with p_memsz < p_filesz",
                    pt_dynamic_memsz_lt_filesz,
                    "p_memsz=0 < p_filesz=16",
                ),
                (
                    "in-bounds PT_DYNAMIC whose p_memsz extends past PT_LOAD p_memsz",
                    pt_dynamic_memsz_past_load,
                    "unmapped ELF64 PT_DYNAMIC",
                ),
                (
                    "wrong host e_machine (other supported arch)",
                    wrong_host_arch.clone(),
                    "e_machine",
                ),
            ];

            for (lib_tag, rel_path) in [
                ("core libcuteafd_exl3.so", "rtx-tp1/m4096/libcuteafd_exl3.so"),
                (
                    "packed routes/libv41_exl3_routes.so",
                    "rtx-tp1/m4096/routes/libv41_exl3_routes.so",
                ),
            ] {
                for (case_tag, payload, want_substr) in &bad_elf_cases {
                    let bank_dir = tempfile::tempdir().unwrap();
                    let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                        bank_dir.path(),
                        &nano_cfg,
                        &nano_cat,
                        &Fitq2BankFixtureOpts {
                            rtx_worlds: vec![1],
                            spark_worlds: vec![],
                            include_mtp: true,
                            ..Default::default()
                        },
                    );
                    let target = bank_dir
                        .path()
                        .join("share/exl3")
                        .join(&nano_pkg)
                        .join(rel_path);
                    std::fs::write(&target, payload).unwrap();
                    assert!(
                        bank_dir
                            .path()
                            .join("share/exl3")
                            .join(&nano_pkg)
                            .join("rtx-tp1/m4096/v41_exl3.json")
                            .is_file()
                    );

                    let req = Fitq2ProgramBankRequest {
                        manifest_path: &bank_manifest,
                        rtx_gpus: 1,
                        sparks: 0,
                        onboard_layers: nano_cfg.moe_blocks().len(),
                        mtp: true,
                        decode_rows: 64,
                        prefill_rows: 4096,
                        prefill_waves: 1,
                        fitq_prefill: fitq_prefill::Request::Auto,
                        fitq_decode: Default::default(),
                    };
                    let tag = format!("{lib_tag}: {case_tag}");
                    let err = verify_fitq2_program_bank(&nano_cfg, &nano_cat, &req)
                        .expect_err(&format!("{tag}: verify_fitq2_program_bank must refuse"));
                    let err_str = format!("{err:#}");
                    assert!(
                        err_str.contains(want_substr),
                        "{tag}: expected {want_substr:?} in error, got {err_str}"
                    );
                    assert_plan_refused(
                        &nano_input,
                        &make_plan_opts(1, 0, bank_manifest),
                        want_substr,
                        &tag,
                    );
                }
            }

            // Positive control: a valid ELF64 DSO whose PT_LOAD/PT_DYNAMIC share a nonzero
            // virtual-to-file bias (`p_vaddr - p_offset = 0x1000`, as in real linker-produced
            // `.dynamic` segments) MUST pass both `verify_fitq2_program_bank` and
            // `fitq2_executable_plan` on both `libcuteafd_exl3.so` and
            // `routes/libv41_exl3_routes.so`.
            {
                let mut biased_valid_elf = valid_elf.clone();
                // PT_LOAD: p_offset=0, p_vaddr=0x1000, p_paddr=0x1000, p_filesz=192, p_memsz=192
                biased_valid_elf[80..88].copy_from_slice(&0x1000u64.to_le_bytes());
                biased_valid_elf[88..96].copy_from_slice(&0x1000u64.to_le_bytes());
                // PT_DYNAMIC: p_offset=176, p_vaddr=0x10b0, p_paddr=0x10b0, p_filesz=16, p_memsz=16
                biased_valid_elf[136..144].copy_from_slice(&(0x1000u64 + 176).to_le_bytes());
                biased_valid_elf[144..152].copy_from_slice(&(0x1000u64 + 176).to_le_bytes());

                let bank_dir = tempfile::tempdir().unwrap();
                let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                    bank_dir.path(),
                    &nano_cfg,
                    &nano_cat,
                    &Fitq2BankFixtureOpts {
                        rtx_worlds: vec![1],
                        spark_worlds: vec![],
                        include_mtp: true,
                        ..Default::default()
                    },
                );
                for rel_path in [
                    "rtx-tp1/m4096/libcuteafd_exl3.so",
                    "rtx-tp1/m4096/routes/libv41_exl3_routes.so",
                ] {
                    std::fs::write(
                        bank_dir
                            .path()
                            .join("share/exl3")
                            .join(&nano_pkg)
                            .join(rel_path),
                        &biased_valid_elf,
                    )
                    .unwrap();
                }
                let req = Fitq2ProgramBankRequest {
                    manifest_path: &bank_manifest,
                    rtx_gpus: 1,
                    sparks: 0,
                    onboard_layers: nano_cfg.moe_blocks().len(),
                    mtp: true,
                    decode_rows: 64,
                    prefill_rows: 4096,
                    prefill_waves: 1,
                    fitq_prefill: fitq_prefill::Request::Auto,
                    fitq_decode: Default::default(),
                };
                verify_fitq2_program_bank(&nano_cfg, &nano_cat, &req)
                    .expect("biased PT_LOAD/PT_DYNAMIC DSO must pass verify_fitq2_program_bank");
                let report = nano_input
                    .plan(&make_plan_opts(1, 0, bank_manifest))
                    .unwrap();
                assert!(
                    report.executable(),
                    "biased PT_LOAD/PT_DYNAMIC DSO must produce executable plan, hints={:?}",
                    report.hints
                );
            }

            // Scan-bound regression coverage (Review #3779):
            // (a) valid ELF64 with 1,024 program headers (at the MAX_ELF64_PHDRS cap) MUST pass;
            // (b) 1,025 program headers and an oversized PN_XNUM count (sh0.sh_info=1025) MUST
            //     fail with the count-limit diagnostic;
            // (c) a second otherwise valid PT_DYNAMIC segment MUST fail with the duplicate
            //     diagnostic.
            {
                let build_phdr_elf = |ph_count: usize, second_dynamic: bool, use_pn_xnum: bool| -> Vec<u8> {
                    let ph_off: u64 = 64;
                    let ph_bytes = ph_count * 56;
                    let dyn_off = (ph_off as usize) + ph_bytes;
                    let dyn_size: usize = 16;
                    let sh_off = dyn_off + dyn_size;
                    let file_len = if use_pn_xnum { sh_off + 64 } else { sh_off };
                    let mut buf = vec![0u8; file_len];
                    buf[0..4].copy_from_slice(b"\x7fELF");
                    buf[4] = 2; // ELFCLASS64
                    buf[5] = 1; // ELFDATA2LSB
                    buf[6] = 1; // EV_CURRENT
                    buf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
                    buf[18..20].copy_from_slice(&HOST_ELF_MACHINE.to_le_bytes());
                    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
                    buf[32..40].copy_from_slice(&ph_off.to_le_bytes());
                    if use_pn_xnum {
                        buf[40..48].copy_from_slice(&(sh_off as u64).to_le_bytes());
                    }
                    buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
                    buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
                    let e_phnum: u16 = if use_pn_xnum { 0xffff } else { ph_count as u16 };
                    buf[56..58].copy_from_slice(&e_phnum.to_le_bytes());
                    if use_pn_xnum {
                        buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
                        buf[60..62].copy_from_slice(&1u16.to_le_bytes()); // e_shnum
                        // sh0.sh_info (offset 44..48 of section header 0) holds extended phnum.
                        buf[sh_off + 44..sh_off + 48]
                            .copy_from_slice(&(ph_count as u32).to_le_bytes());
                    }
                    let write_phdr = |b: &mut [u8], idx: usize, p_type: u32, p_flags: u32, off: u64, vaddr: u64, fsz: u64, msz: u64| {
                        let base = (ph_off as usize) + idx * 56;
                        b[base..base + 4].copy_from_slice(&p_type.to_le_bytes());
                        b[base + 4..base + 8].copy_from_slice(&p_flags.to_le_bytes());
                        b[base + 8..base + 16].copy_from_slice(&off.to_le_bytes());
                        b[base + 16..base + 24].copy_from_slice(&vaddr.to_le_bytes());
                        b[base + 24..base + 32].copy_from_slice(&vaddr.to_le_bytes());
                        b[base + 32..base + 40].copy_from_slice(&fsz.to_le_bytes());
                        b[base + 40..base + 48].copy_from_slice(&msz.to_le_bytes());
                        b[base + 48..base + 56].copy_from_slice(&0x1000u64.to_le_bytes());
                    };
                    // PT_LOAD covering [0, file_len)
                    write_phdr(&mut buf, 0, 1, 5, 0, 0, file_len as u64, file_len as u64);
                    // PT_DYNAMIC mapped cleanly at dyn_off inside PT_LOAD
                    write_phdr(
                        &mut buf,
                        1,
                        2,
                        6,
                        dyn_off as u64,
                        dyn_off as u64,
                        dyn_size as u64,
                        dyn_size as u64,
                    );
                    if second_dynamic {
                        write_phdr(
                            &mut buf,
                            2,
                            2,
                            6,
                            dyn_off as u64,
                            dyn_off as u64,
                            dyn_size as u64,
                            dyn_size as u64,
                        );
                    }
                    // Remaining entries stay PT_NULL (0).
                    buf
                };

                // (a) Positive control: 1,024 program headers passes both bank verify and plan.
                let elf_1024 = build_phdr_elf(1024, false, false);
                let bank_dir = tempfile::tempdir().unwrap();
                let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                    bank_dir.path(),
                    &nano_cfg,
                    &nano_cat,
                    &Fitq2BankFixtureOpts {
                        rtx_worlds: vec![1],
                        spark_worlds: vec![],
                        include_mtp: true,
                        ..Default::default()
                    },
                );
                for rel_path in [
                    "rtx-tp1/m4096/libcuteafd_exl3.so",
                    "rtx-tp1/m4096/routes/libv41_exl3_routes.so",
                ] {
                    std::fs::write(
                        bank_dir
                            .path()
                            .join("share/exl3")
                            .join(&nano_pkg)
                            .join(rel_path),
                        &elf_1024,
                    )
                    .unwrap();
                }
                let req = Fitq2ProgramBankRequest {
                    manifest_path: &bank_manifest,
                    rtx_gpus: 1,
                    sparks: 0,
                    onboard_layers: nano_cfg.moe_blocks().len(),
                    mtp: true,
                    decode_rows: 64,
                    prefill_rows: 4096,
                    prefill_waves: 1,
                    fitq_prefill: fitq_prefill::Request::Auto,
                    fitq_decode: Default::default(),
                };
                verify_fitq2_program_bank(&nano_cfg, &nano_cat, &req)
                    .expect("valid 1024-phdr ELF64 DSO must pass verify_fitq2_program_bank");
                let report = nano_input
                    .plan(&make_plan_opts(1, 0, bank_manifest))
                    .unwrap();
                assert!(
                    report.executable(),
                    "valid 1024-phdr ELF64 DSO must produce executable plan, hints={:?}",
                    report.hints
                );

                // (b)-(c) Negative cases: 1,025 phdrs, PN_XNUM=1,025 phdrs, duplicate PT_DYNAMIC.
                let scan_bound_cases = [
                    (
                        "1025 program headers exceeds MAX_ELF64_PHDRS",
                        build_phdr_elf(1025, false, false),
                        "excessive ELF64 program header count 1025 (limit 1024)",
                    ),
                    (
                        "PN_XNUM sh0.sh_info=1025 exceeds MAX_ELF64_PHDRS",
                        build_phdr_elf(1025, false, true),
                        "excessive ELF64 program header count 1025 (limit 1024)",
                    ),
                    (
                        "duplicate valid PT_DYNAMIC segment",
                        build_phdr_elf(3, true, false),
                        "multiple ELF64 PT_DYNAMIC segments",
                    ),
                ];
                for (lib_tag, rel_path) in [
                    ("core libcuteafd_exl3.so", "rtx-tp1/m4096/libcuteafd_exl3.so"),
                    (
                        "packed routes/libv41_exl3_routes.so",
                        "rtx-tp1/m4096/routes/libv41_exl3_routes.so",
                    ),
                ] {
                    for (case_tag, payload, want_substr) in &scan_bound_cases {
                        let bank_dir = tempfile::tempdir().unwrap();
                        let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                            bank_dir.path(),
                            &nano_cfg,
                            &nano_cat,
                            &Fitq2BankFixtureOpts {
                                rtx_worlds: vec![1],
                                spark_worlds: vec![],
                                include_mtp: true,
                                ..Default::default()
                            },
                        );
                        std::fs::write(
                            bank_dir
                                .path()
                                .join("share/exl3")
                                .join(&nano_pkg)
                                .join(rel_path),
                            payload,
                        )
                        .unwrap();
                        let req = Fitq2ProgramBankRequest {
                            manifest_path: &bank_manifest,
                            rtx_gpus: 1,
                            sparks: 0,
                            onboard_layers: nano_cfg.moe_blocks().len(),
                            mtp: true,
                            decode_rows: 64,
                            prefill_rows: 4096,
                            prefill_waves: 1,
                            fitq_prefill: fitq_prefill::Request::Auto,
                            fitq_decode: Default::default(),
                        };
                        let tag = format!("{lib_tag}: {case_tag}");
                        let err = verify_fitq2_program_bank(&nano_cfg, &nano_cat, &req)
                            .expect_err(&format!("{tag}: verify_fitq2_program_bank must refuse"));
                        let err_str = format!("{err:#}");
                        assert!(
                            err_str.contains(want_substr),
                            "{tag}: expected {want_substr:?} in error, got {err_str}"
                        );
                        assert_plan_refused(
                            &nano_input,
                            &make_plan_opts(1, 0, bank_manifest),
                            want_substr,
                            &tag,
                        );
                    }
                }
            }

            // MTP export (`Nano 2xRTX`, where ONLY MTP loads `rtx-tp1/`): DSO built for the
            // other supported architecture (`EM_AARCH64` on x86-64) MUST fail closed on both
            // `libcuteafd_exl3.so` and `routes/libv41_exl3_routes.so`.
            for (tag, rel_path) in [
                (
                    "MTP wrong host arch libcuteafd_exl3.so",
                    "rtx-tp1/m80/libcuteafd_exl3.so",
                ),
                (
                    "MTP wrong host arch routes/libv41_exl3_routes.so",
                    "rtx-tp1/m80/routes/libv41_exl3_routes.so",
                ),
            ] {
                let bank_dir = tempfile::tempdir().unwrap();
                let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                    bank_dir.path(),
                    &nano_cfg,
                    &nano_cat_tp2,
                    &Fitq2BankFixtureOpts {
                        rtx_worlds: vec![2],
                        spark_worlds: vec![],
                        include_mtp: true,
                        ..Default::default()
                    },
                );
                let target = bank_dir
                    .path()
                    .join("share/exl3")
                    .join(&nano_pkg)
                    .join(rel_path);
                std::fs::write(&target, &wrong_host_arch).unwrap();

                let req = Fitq2ProgramBankRequest {
                    manifest_path: &bank_manifest,
                    rtx_gpus: 2,
                    sparks: 0,
                    onboard_layers: nano_cfg.moe_blocks().len(),
                    mtp: true,
                    decode_rows: 64,
                    prefill_rows: 4096,
                    prefill_waves: 1,
                    fitq_prefill: fitq_prefill::Request::Auto,
                    fitq_decode: Default::default(),
                };
                let err = verify_fitq2_program_bank(&nano_cfg, &nano_cat_tp2, &req)
                    .expect_err(&format!("{tag}: verify_fitq2_program_bank must refuse"));
                let err_str = format!("{err:#}");
                assert!(
                    err_str.contains("MTP") && err_str.contains("e_machine"),
                    "{tag}: expected MTP + e_machine, got {err_str}"
                );
                assert_plan_refused(
                    &nano_input,
                    &make_plan_opts(2, 0, bank_manifest),
                    "e_machine",
                    tag,
                );
            }

            // Spark `[12, 1]` export (`Flash 1xRTX + 2 Sparks`): an `EM_X86_64` DSO placed in
            // a Spark rank export MUST fail closed (Spark always requires `EM_AARCH64`) on both
            // `libcuteafd_exl3.so` and `routes/libv41_exl3_routes.so`.
            let x86_64_elf = synthetic_elf64_shared_object(62);
            for (tag, rel_path) in [
                (
                    "Spark EM_X86_64 libcuteafd_exl3.so",
                    "tp2-rank1/m80/libcuteafd_exl3.so",
                ),
                (
                    "Spark EM_X86_64 routes/libv41_exl3_routes.so",
                    "tp2-rank0/m256/routes/libv41_exl3_routes.so",
                ),
            ] {
                let bank_dir = tempfile::tempdir().unwrap();
                let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                    bank_dir.path(),
                    &flash_cfg,
                    &flash_cat,
                    &Fitq2BankFixtureOpts {
                        rtx_worlds: vec![1],
                        spark_worlds: vec![2],
                        include_mtp: true,
                        ..Default::default()
                    },
                );
                let target = bank_dir
                    .path()
                    .join("share/exl3")
                    .join(&flash_pkg)
                    .join(rel_path);
                std::fs::write(&target, &x86_64_elf).unwrap();

                let req = Fitq2ProgramBankRequest {
                    manifest_path: &bank_manifest,
                    rtx_gpus: 1,
                    sparks: 2,
                    onboard_layers: 2,
                    mtp: true,
                    decode_rows: 64,
                    prefill_rows: 2752,
                    prefill_waves: 3,
                    fitq_prefill: fitq_prefill::Request::Auto,
                    fitq_decode: Default::default(),
                };
                let err = verify_fitq2_program_bank(&flash_cfg, &flash_cat, &req)
                    .expect_err(&format!("{tag}: verify_fitq2_program_bank must refuse"));
                let err_str = format!("{err:#}");
                assert!(
                    err_str.contains("Spark")
                        && err_str.contains("e_machine")
                        && err_str.contains("EM_AARCH64"),
                    "{tag}: expected Spark + e_machine + EM_AARCH64, got {err_str}"
                );
                assert_plan_refused(
                    &flash_input,
                    &make_plan_opts(1, 2, bank_manifest),
                    "EM_AARCH64",
                    tag,
                );
            }
        }

        // 7. Hybrid MXFP4 MTP catalog (`mtp_routed_is_fitq2 == false`, `has_mtp == true`):
        //    On Flash 2xRTX, trunk `shared_experts` splits to `[3584, 5632]`/`[5632, 3584]`,
        //    whereas MTP `shared_experts` stays whole (`[7168, 5632]`/`[5632, 7168]`), AND trunk
        //    routed exports live in `rtx-tp2/` (`rtx-tp1/` does not exist). `verify_fitq2_program_bank`
        //    with `mtp: true` must verify MTP dense core policies while NOT demanding FITQ 2.0
        //    MTP `rtx-tp1` routed exports, and must fail closed if MTP dense core policies are absent.
        {
            let hybrid_dir = tempfile::tempdir().unwrap();
            let hybrid_cfg = write_fitq2(
                hybrid_dir.path(),
                &flash_params_json(),
                &Fitq2FixtureOpts {
                    core_code: "fq6",
                    include_mtp: true,
                    mtp_routed_fitq2: false,
                    ..Default::default()
                },
            );
            let hybrid_view = CheckpointView::select(hybrid_dir.path(), CoreView::Original).unwrap();
            let hybrid_cat = Fitq2Catalog::open(&hybrid_cfg, &hybrid_view, 2).unwrap();
            assert!(hybrid_cat.has_mtp && !hybrid_cat.mtp_routed_is_fitq2);

            let bank_dir = tempfile::tempdir().unwrap();
            let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bank_dir.path(),
                &hybrid_cfg,
                &hybrid_cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![2],
                    spark_worlds: vec![],
                    include_mtp: true,
                    ..Default::default()
                },
            );
            let hybrid_pkg = Exl3Codebook::FitqF32
                .package_name("nemochonk_flash", hybrid_cat.routed_manifest.decoder_tiers());
            assert!(
                !bank_dir
                    .path()
                    .join("share/exl3")
                    .join(&hybrid_pkg)
                    .join("rtx-tp1")
                    .exists(),
                "hybrid 2xRTX bank must not emit rtx-tp1 FITQ 2.0 MTP routed exports"
            );

            let req = Fitq2ProgramBankRequest {
                manifest_path: &bank_manifest,
                rtx_gpus: 2,
                sparks: 0,
                onboard_layers: hybrid_cfg.moe_blocks().len(),
                mtp: true,
                decode_rows: 64,
                prefill_rows: 4096,
                prefill_waves: 1,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            let report = verify_fitq2_program_bank(&hybrid_cfg, &hybrid_cat, &req)
                .expect("valid hybrid-MTP 2xRTX bank with mtp=true must verify cleanly");
            assert!(report.dense_policies_verified > 0);
            assert!(report.rtx_routed_manifests_verified > 0);
            assert_eq!(report.mtp_routed_manifests_verified, 0);

            // Omitting MTP dense core policies (`[7168, 5632]`/`[5632, 7168]`) from the bank
            // while `mtp: true` must fail closed, whereas `mtp: false` passes on that same bank.
            let no_mtp_bank_dir = tempfile::tempdir().unwrap();
            let no_mtp_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                no_mtp_bank_dir.path(),
                &hybrid_cfg,
                &hybrid_cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![2],
                    spark_worlds: vec![],
                    include_mtp: false,
                    ..Default::default()
                },
            );
            let missing_mtp_req = Fitq2ProgramBankRequest {
                manifest_path: &no_mtp_manifest,
                ..req.clone()
            };
            let missing_mtp_err = format!(
                "{:#}",
                verify_fitq2_program_bank(&hybrid_cfg, &hybrid_cat, &missing_mtp_req).expect_err(
                    "hybrid-MTP Flash 2xRTX bank lacking MTP dense core policies must fail when mtp=true"
                )
            );
            assert!(
                missing_mtp_err.contains("dense row_policy")
                    && (missing_mtp_err.contains("[N=7168, K=5632]")
                        || missing_mtp_err.contains("[N=5632, K=7168]")),
                "hybrid-MTP Flash 2xRTX missing MTP dense core policies must identify an MTP-only shape: {missing_mtp_err}"
            );
            let mtp_off_req = Fitq2ProgramBankRequest {
                manifest_path: &no_mtp_manifest,
                mtp: false,
                ..req
            };
            verify_fitq2_program_bank(&hybrid_cfg, &hybrid_cat, &mtp_off_req)
                .expect("hybrid-MTP Flash 2xRTX bank without MTP policies passes when mtp=false");
        }
    }

    #[test]
    fn fitq2_program_bank_enforces_option_c_layout_consistency_and_output_dtypes() {
        use crate::families::nemochonk::fitq2::{
            fitq2_layout_directory, fitq2_package_tile_order, verify_fitq2_program_bank,
            Fitq2Catalog, Fitq2ProgramBankRequest,
        };
        use cuteafd_loader_placement::{
            formats::fitq2::ExpertTileOrder,
            plan::{
                checkpoint::{CheckpointView, CoreView},
                fitq_prefill,
            },
        };
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let ckpt = tempfile::tempdir().unwrap();
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(
            ckpt.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts::default(),
            &sha,
        );
        let view = CheckpointView::select(ckpt.path(), CoreView::Original).unwrap();
        let cat = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
        let geom = recipe::geometry(&cfg);

        // Both Option-C layouts (`option_c_input_major` and `option_c_n64_major`) verify cleanly
        // and report matching tile orders across RTX, MTP, and Spark exports.
        for (layout_tag, expected_order) in [
            ("option_c_input_major", ExpertTileOrder::InputMajor),
            ("option_c_n64_major", ExpertTileOrder::N64Major),
        ] {
            let bank_dir = tempfile::tempdir().unwrap();
            let manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bank_dir.path(),
                &cfg,
                &cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![2],
                    routed_layout: Some(layout_tag),
                    ..Default::default()
                },
            );
            let req = Fitq2ProgramBankRequest {
                manifest_path: &manifest,
                rtx_gpus: 1,
                sparks: 2,
                onboard_layers: 2,
                mtp: true,
                decode_rows: 64,
                prefill_rows: 2752,
                prefill_waves: 3,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            let report = verify_fitq2_program_bank(&cfg, &cat, &req).unwrap();
            assert_eq!(report.rtx_tile_order, Some(expected_order));
            assert_eq!(report.mtp_tile_order, Some(expected_order));
            assert_eq!(report.spark_tile_order, Some(expected_order));

            // Fail-closed: stripping k_order == "fitq2" from native_input must fail bank verification.
            if layout_tag == "option_c_input_major" {
                let raw_manifest = std::fs::read(&manifest).unwrap();
                let mut bad: Value = serde_json::from_slice(&raw_manifest).unwrap();
                for prog in bad["programs"].as_array_mut().unwrap() {
                    if prog["name"].as_str().is_some_and(|n| n.contains("trellis_input_")) {
                        prog["geometry"].as_object_mut().unwrap().remove("k_order");
                    }
                }
                let bad_path = bank_dir.path().join("PROGRAMS.bad-korder.json");
                std::fs::write(&bad_path, serde_json::to_vec_pretty(&bad).unwrap()).unwrap();
                let bad_req = Fitq2ProgramBankRequest { manifest_path: &bad_path, ..req };
                let err = verify_fitq2_program_bank(&cfg, &cat, &bad_req).unwrap_err();
                assert!(format!("{err:#}").contains("k_order"), "expected k_order refusal, got {err:#}");
            }

            let rtx_dir = fitq2_layout_directory(
                &manifest,
                None,
                &cfg,
                cat.routed_manifest.decoder_tiers(),
                "rtx-tp1",
            )
            .unwrap();
            assert_eq!(
                fitq2_package_tile_order(&rtx_dir, geom, 2752, fitq_prefill::Policy::Exact)
                    .unwrap(),
                expected_order
            );
        }

        // Missing or non-Option-C `fitq2_routed_layout` MUST fail closed.
        for bad_layout in [None, Some("option_a"), Some("input_major")] {
            let bad_dir = tempfile::tempdir().unwrap();
            let bad_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bad_dir.path(),
                &cfg,
                &cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![2],
                    routed_layout: bad_layout,
                    ..Default::default()
                },
            );
            let req = Fitq2ProgramBankRequest {
                manifest_path: &bad_manifest,
                rtx_gpus: 1,
                sparks: 2,
                onboard_layers: 2,
                mtp: true,
                decode_rows: 64,
                prefill_rows: 2752,
                prefill_waves: 3,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            let err = verify_fitq2_program_bank(&cfg, &cat, &req)
                .expect_err("missing/non-Option-C fitq2_routed_layout must fail closed");
            assert!(
                format!("{err:#}").contains("fitq2_routed_layout"),
                "unexpected error for {bad_layout:?}: {err:#}"
            );
        }

        // Mixed Option-C layouts across capacities within one RTX layout MUST fail closed.
        {
            let mix_dir = tempfile::tempdir().unwrap();
            let mix_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                mix_dir.path(),
                &cfg,
                &cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![2],
                    ..Default::default()
                },
            );
            let pkg = cuteafd_loader_io::Exl3Codebook::FitqF32
                .package_name("nemochonk_flash", cat.routed_manifest.decoder_tiers());
            let m80 = mix_dir
                .path()
                .join("share/exl3")
                .join(&pkg)
                .join("rtx-tp1/m80/v41_exl3.json");
            let mut doc: Value = serde_json::from_slice(&std::fs::read(&m80).unwrap()).unwrap();
            doc["fitq2_routed_layout"] = json!("option_c_n64_major");
            doc["fitq2_slots"]["tile_order"] = json!("n64_major");
            std::fs::write(&m80, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
            let req = Fitq2ProgramBankRequest {
                manifest_path: &mix_manifest,
                rtx_gpus: 1,
                sparks: 2,
                onboard_layers: 2,
                mtp: false,
                decode_rows: 64,
                prefill_rows: 2752,
                prefill_waves: 3,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            let err = verify_fitq2_program_bank(&cfg, &cat, &req)
                .expect_err("mixed Option-C layouts across capacities must fail closed");
            assert!(
                format!("{err:#}").contains("disagrees"),
                "unexpected mixed-layout error: {err:#}"
            );
        }

        // Wrong output_dtype (BF16 on RTX [12, 0] or FP32 on Spark [12, 1]) MUST fail closed.
        for (rel, wrong_dt) in [
            ("rtx-tp1/m1/v41_exl3.json", "bf16"),
            ("tp2-rank0/m1/v41_exl3.json", "fp32"),
        ] {
            let bad_dir = tempfile::tempdir().unwrap();
            let bad_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bad_dir.path(),
                &cfg,
                &cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![2],
                    ..Default::default()
                },
            );
            let pkg = cuteafd_loader_io::Exl3Codebook::FitqF32
                .package_name("nemochonk_flash", cat.routed_manifest.decoder_tiers());
            let target = bad_dir.path().join("share/exl3").join(&pkg).join(rel);
            let mut doc: Value = serde_json::from_slice(&std::fs::read(&target).unwrap()).unwrap();
            doc["output_dtype"] = json!(wrong_dt);
            std::fs::write(&target, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
            let req = Fitq2ProgramBankRequest {
                manifest_path: &bad_manifest,
                rtx_gpus: 1,
                sparks: 2,
                onboard_layers: 2,
                mtp: false,
                decode_rows: 64,
                prefill_rows: 2752,
                prefill_waves: 3,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            let err = verify_fitq2_program_bank(&cfg, &cat, &req)
                .expect_err("wrong output_dtype must fail closed");
            assert!(
                format!("{err:#}").contains("output_dtype"),
                "{rel}: unexpected error: {err:#}"
            );
        }

        // Strict #1042 / #3792 IMPORTANT 5 checks:
        // 1. `row_addresses: true` (segments) claiming `option_c_input_major` MUST fail closed
        //    in `verify_fitq2_program_bank` (RTX/MTP/Spark) and `spark_exl3_workspaces_from_fitq2_if_installed`.
        // 2. Non-BF16 `input_format` (`e4m3_k32`) MUST fail closed.
        // 3. Swapped SM120 [12, 0] vs SM121 [12, 1] compute MUST fail closed.
        let pkg_name = cuteafd_loader_io::Exl3Codebook::FitqF32
            .package_name("nemochonk_flash", cat.routed_manifest.decoder_tiers());
        let executions = recipe::spark_executions_for(
            &cfg,
            &cat.routed_backend(),
            64,
            2752,
            3,
            fitq_prefill::Policy::Exact,
        )
        .unwrap();

        for (tag, rel, field, val, want_substr, check_spark_ws) in [
            (
                "RTX row_addresses=true claiming option_c_input_major",
                "rtx-tp1/m80/v41_exl3.json",
                "row_addresses",
                json!(true),
                "row_addresses",
                false,
            ),
            (
                "Spark row_addresses=true claiming option_c_input_major",
                "tp2-rank0/m80/v41_exl3.json",
                "row_addresses",
                json!(true),
                "row_addresses",
                true,
            ),
            (
                "RTX wire input_format=e4m3_k32",
                "rtx-tp1/m80/v41_exl3.json",
                "input_format",
                json!("e4m3_k32"),
                "input_format",
                false,
            ),
            (
                "Spark wire input_format=e4m3_k32",
                "tp2-rank0/m80/v41_exl3.json",
                "input_format",
                json!("e4m3_k32"),
                "input_format",
                true,
            ),
            (
                "RTX compute=[12, 1] mismatch",
                "rtx-tp1/m80/v41_exl3.json",
                "compute",
                json!([12, 1]),
                "compute",
                false,
            ),
            (
                "Spark compute=[12, 0] mismatch",
                "tp2-rank0/m80/v41_exl3.json",
                "compute",
                json!([12, 0]),
                "compute",
                true,
            ),
        ] {
            let bad_dir = tempfile::tempdir().unwrap();
            let bad_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bad_dir.path(),
                &cfg,
                &cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![2],
                    ..Default::default()
                },
            );
            let target = bad_dir.path().join("share/exl3").join(&pkg_name).join(rel);
            let mut doc: Value = serde_json::from_slice(&std::fs::read(&target).unwrap()).unwrap();
            assert_eq!(doc["fitq2_routed_layout"], json!("option_c_input_major"));
            doc[field] = val;
            std::fs::write(&target, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
            let req = Fitq2ProgramBankRequest {
                manifest_path: &bad_manifest,
                rtx_gpus: 1,
                sparks: 2,
                onboard_layers: 2,
                mtp: true,
                decode_rows: 64,
                prefill_rows: 2752,
                prefill_waves: 3,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            let err = verify_fitq2_program_bank(&cfg, &cat, &req)
                .expect_err(&format!("{tag}: verify_fitq2_program_bank must fail closed"));
            assert!(
                format!("{err:#}").contains(want_substr),
                "{tag}: expected {want_substr:?} in error, got: {err:#}"
            );
            if check_spark_ws {
                let ws_err = workspace::spark_exl3_workspaces_from_fitq2_if_installed(
                    &cfg,
                    cuteafd_loader_io::Exl3Codebook::FitqF32,
                    cat.routed_manifest.decoder_tiers(),
                    2,
                    &executions,
                    fitq_prefill::Request::Auto,
                    cuteafd_loader_placement::plan::fitq_decode::Decode::EXACT,
                    Some(cat.a8_block),
                    Some(&bad_manifest),
                )
                .expect_err(&format!("{tag}: spark_exl3_workspaces_from_fitq2_if_installed must fail closed"));
                assert!(
                    format!("{ws_err:#}").contains(want_substr),
                    "{tag}: expected {want_substr:?} in workspace error, got: {ws_err:#}"
                );
            }
        }

        // BLOCKER 1 provenance: RTX trunk & MTP plans carry `spark: false`, Spark ranks carry `spark: true`.
        let rtx_plans = crate::families::nemochonk::fitq2::plan_trunk_routed_staging(
            &cfg,
            &cat,
            &view,
            1,
            0,
            false,
            ExpertTileOrder::InputMajor,
        )
        .unwrap();
        assert!(rtx_plans.values().all(|p| !p.spark));
        let spark_plans = crate::families::nemochonk::fitq2::plan_trunk_routed_staging(
            &cfg,
            &cat,
            &view,
            2,
            0,
            true,
            ExpertTileOrder::InputMajor,
        )
        .unwrap();
        assert!(spark_plans.values().all(|p| p.spark));
        let mtp_plan = crate::families::nemochonk::fitq2::plan_mtp_routed_staging(
            &cat,
            &view,
            ExpertTileOrder::InputMajor,
        )
        .unwrap()
        .expect("FITQ 2.0 MTP plan");
        assert!(!mtp_plan.spark);
    }

    /// Review #3937: a package that lost the envelope `mtp_linear` in both forms while its drafter
    /// block and norms survive is damaged, not trunk-only; a package with no drafter at all is.
    #[test]
    fn drafter_without_envelope_is_refused_and_trunk_only_still_opens() {
        let cfg = NemoChonkConfig::from_params(&tiny_params_json()).unwrap();
        assert!(cfg.mtp.is_some());
        let open = |keep: &dyn Fn(&str) -> bool| {
            let dir = tempfile::tempdir().unwrap();
            let tensors: Vec<Tensor> = tensors_for_config(&cfg).into_iter().filter(|t| keep(&t.0)).collect();
            std::fs::write(dir.path().join("params.json"), serde_json::to_vec(&tiny_params_json()).unwrap()).unwrap();
            write_safetensors(&dir.path().join("consolidated.safetensors"), &tensors);
            let cp = Checkpoint::open(dir.path()).unwrap();
            NEMOCHONK.open(&cp).map(|_| ()).map_err(|e| format!("{e:#}"))
        };
        open(&|_| true).expect("full package opens");
        let err = open(&|name| !name.starts_with("mtp_linear.")).expect_err("envelope removed, drafter intact");
        assert!(err.contains("no MTP envelope"), "{err}");
        for remnant in ["mtp_norm.", "mtp_layers.0.attention_norm."] {
            let err = open(&|name| !name.starts_with("mtp_linear.") && (!name.starts_with("mtp_") || name.starts_with(remnant)))
                .expect_err(remnant);
            assert!(err.contains("no MTP envelope"), "{remnant}: {err}");
        }
        open(&|name| !name.starts_with("mtp_")).expect("trunk-only package opens");
    }

    #[test]
    fn mtp_linear_loads_as_legacy_bf16_or_quantized_core() {
        use crate::families::nemochonk::core::{self as nemochonk_core, MtpLinear};
        use crate::families::nemochonk::fitq2::{core_mode, plan_core_exact_staging, Fitq2Catalog};
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};

        // Neither or both forms are refused; exactly one is taken.
        assert_eq!(MtpLinear::from_storage(true, false).unwrap(), MtpLinear::Quantized);
        assert_eq!(MtpLinear::from_storage(false, true).unwrap(), MtpLinear::Bf16);
        for (quantized, plain, needle) in [(false, false, "missing"), (true, true, "stored twice")] {
            let err = MtpLinear::from_storage(quantized, plain).unwrap_err().to_string();
            assert!(err.contains(needle), "{err}");
        }

        // MC: a legacy package (BF16 mtp_linear in every view) and a #1079 one (trellis in the
        // compact views) both open; only the latter puts mtp_linear on the trellis core.
        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        for form in [MtpLinear::Bf16, MtpLinear::Quantized] {
            let dir = tempfile::tempdir().unwrap();
            let cfg = write_mc_mul1_snapshot_with_mtp_linear(dir.path(), &flash_params_json(), None, &sha, form);
            for view_mode in [CoreView::K8Compact, CoreView::K6Compact] {
                let view = CheckpointView::select(dir.path(), view_mode).unwrap();
                let checkpoint = Checkpoint::open_view(&view).unwrap();
                assert_eq!(MtpLinear::in_trellis_view(&checkpoint).unwrap(), form, "{view_mode:?}");
                let codebook = cuteafd_loader_placement::plan::fitq_prefill::declared_codebook(&checkpoint.config)
                    .expect("MUL1 MC codebook");
                let projections = nemochonk_core::compact_projections(&cfg, &checkpoint, true, codebook, 1)
                    .unwrap_or_else(|e| panic!("{form:?} {view_mode:?}: {e:#}"));
                assert_eq!(projections.contains_key("mtp_linear"), form.quantized(), "{form:?} {view_mode:?}");
                assert!(projections.contains_key("mtp_layers.0.attention.wq"));
                BudgetedPlanInput::open_view_with_families(&view, crate::FAMILIES)
                    .unwrap_or_else(|e| panic!("plan input {form:?} {view_mode:?}: {e:#}"));
            }
        }

        // FITQ 2.0: the legacy BF16 record is an exact native tensor, the #1079 one a core linear.
        for quantized in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            write_fitq2_nemochonk_snapshot_with_sha(
                dir.path(),
                &flash_params_json(),
                &Fitq2FixtureOpts { quantized_mtp_linear: quantized, ..Default::default() },
                &sha,
            );
            let cfg = NemoChonkConfig::from_params(
                &serde_json::from_slice(&std::fs::read(dir.path().join("config.json")).unwrap()).unwrap(),
            )
            .unwrap();
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let manifest = view.fitq2().expect("FITQ 2.0 manifest");
            let form = MtpLinear::in_fitq2(manifest).unwrap();
            assert_eq!(form.quantized(), quantized);
            core_mode(&cfg, manifest).unwrap();
            let catalog = Fitq2Catalog::open(&cfg, &view, 1)
                .unwrap_or_else(|e| panic!("catalog quantized={quantized}: {e:#}"));
            // A legacy BF16 mtp_linear is an exact MTP tensor; a #1079 one is not.
            let exact = plan_core_exact_staging(&cfg, &catalog, manifest, 0, 1, true).unwrap();
            let exact_names: std::collections::BTreeSet<&str> =
                exact.verbatim.iter().map(|staging| staging.record_name.as_str()).collect();
            assert_eq!(exact_names.contains("mtp_linear.weight"), !quantized, "quantized={quantized}");
        }
    }

    #[test]
    fn real_writer_fitq2_tiny_manifest_parses_stages_and_locks_synthetic_layer_map() {
        use crate::families::nemochonk::fitq2::{
            plan_core_dense_staging, plan_core_exact_staging, plan_mtp_routed_staging,
            plan_trunk_routed_staging, Fitq2Catalog,
        };
        use cuteafd_loader_placement::formats::fitq2::{layers, ExpertTileOrder};
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};

        // 1. Open and exhaustively validate the exact package emitted by the REAL
        //    `quantization/mcq/fitq2.py` + `NemoChonkAdapter` writer (zero hand-edited layers!).
        let real_dir = tempfile::tempdir().unwrap();
        let cfg = materialize_real_writer_fitq2_tiny(real_dir.path(), false);
        assert_eq!(cfg.n_layers, 9);
        assert_eq!(cfg.blocks.len(), 5);
        let view = CheckpointView::select(real_dir.path(), CoreView::Original).unwrap();
        assert_eq!(layers(&view).unwrap(), 9);
        let manifest = view.fitq2().expect("real-writer FITQ 2.0 manifest");

        // Verify the real writer emitted runtime consolidated sublayer indices for MoE blocks
        // (sublayers 3 and 5, NOT block indices 2 and 3) and `cfg.n_layers == 9` for MTP (NOT 5).
        for sub in [3usize, 5usize] {
            for e in 0..cfg.moe.num_experts {
                for leaf in ["w1", "w2"] {
                    let key = format!("layers.{sub}.experts.{e}.{leaf}.weight");
                    assert_eq!(
                        manifest.records[&key].layer, sub as i64,
                        "real writer {key} must carry consolidated sublayer {sub}"
                    );
                }
            }
        }
        for e in 0..cfg.moe.num_experts {
            for leaf in ["w1", "w2"] {
                let key = format!("mtp_layers.0.experts.{e}.{leaf}.weight");
                assert_eq!(
                    manifest.records[&key].layer, 9,
                    "real writer {key} must carry cfg.n_layers=9"
                );
            }
        }
        assert_eq!(manifest.records["tok_embeddings.weight"].layer, -1);
        assert_eq!(manifest.records["output.weight"].layer, -1);
        assert_eq!(manifest.records["mtp_norm.weight"].layer, 9);
        // #1079: the MTP unit owns its envelope; the norms and `mtp_linear` stay native BF16 (TJ, Ask #349: the
        // shared `mtp_envelope` role), while the MTP block's core keeps the core code.
        for name in ["mtp_linear.weight", "mtp_norm_e.weight", "mtp_norm_h.weight"] {
            assert_eq!(manifest.records[name].layer, 9, "{name}");
        }
        assert_eq!(
            manifest.records["mtp_linear.weight"].kind,
            cuteafd_loader_io::formats::fitq2::Kind::Exact
        );
        assert_eq!(
            crate::families::nemochonk::core::MtpLinear::in_fitq2(manifest).unwrap(),
            crate::families::nemochonk::core::MtpLinear::Bf16
        );
        assert!(matches!(
            manifest.records["mtp_layers.0.attention.wq.weight"].kind,
            cuteafd_loader_io::formats::fitq2::Kind::Linear { .. }
        ));
        assert_eq!(manifest.records["layers.1.ffn.ffn.w1.weight"].layer, 0);

        for tp in [1usize, 2usize] {
            let cat = Fitq2Catalog::open(&cfg, &view, tp).unwrap();
            assert!(cat.has_mtp && cat.mtp_routed_is_fitq2);
            for rank in 0..tp {
                let dense = plan_core_dense_staging(&cfg, &cat, manifest, rank, tp, false).unwrap();
                let exact = plan_core_exact_staging(&cfg, &cat, manifest, rank, tp, false).unwrap();
                assert!(!dense.is_empty() && !exact.verbatim.is_empty());
                let rtx_routed = plan_trunk_routed_staging(
                    &cfg,
                    &cat,
                    &view,
                    tp,
                    rank,
                    false,
                    ExpertTileOrder::InputMajor,
                )
                .unwrap();
                assert_eq!(rtx_routed.keys().copied().collect::<Vec<_>>(), vec![3, 5]);
                let spark_routed = plan_trunk_routed_staging(
                    &cfg,
                    &cat,
                    &view,
                    tp,
                    rank,
                    true,
                    ExpertTileOrder::N64Major,
                )
                .unwrap();
                assert_eq!(spark_routed.keys().copied().collect::<Vec<_>>(), vec![3, 5]);
            }
            let mtp_routed =
                plan_mtp_routed_staging(&cat, &view, ExpertTileOrder::InputMajor)
                    .unwrap()
                    .expect("real-writer FITQ 2.0 MTP plan");
            assert_eq!(mtp_routed.layer_prefix, "mtp_layers.0");
            assert!(!mtp_routed.spark);
        }

        // 2. Prove `write_fitq2_nemochonk_snapshot_with_sha` (used for full-scale Nano/Flash
        //    sizing tests) matches the real writer's `record -> layer` map on EVERY non-sign
        //    record, so synthetic fixtures can never drift from the real writer again.
        let real_cfg_json: Value =
            serde_json::from_slice(&std::fs::read(real_dir.path().join("config.json")).unwrap())
                .unwrap();
        let synth_dir = tempfile::tempdir().unwrap();
        write_fitq2_nemochonk_snapshot_with_sha(
            synth_dir.path(),
            &real_cfg_json,
            &Fitq2FixtureOpts {
                include_mtp: true,
                include_vision: false,
                mtp_routed_fitq2: true,
                routed_codes: vec!["fq2p5", "fq3p5"],
                ..Default::default()
            },
            &|bytes: &[u8]| format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(bytes)),
        );
        let synth_view = CheckpointView::select(synth_dir.path(), CoreView::Original).unwrap();
        let synth_manifest = synth_view.fitq2().unwrap();
        let non_sign_layers = |m: &cuteafd_loader_io::formats::fitq2::Manifest| -> std::collections::BTreeMap<String, i64> {
            m.records
                .iter()
                .filter(|(_, r)| r.kind != cuteafd_loader_io::formats::fitq2::Kind::Signs)
                .map(|(k, r)| (k.clone(), r.layer))
                .collect()
        };
        assert_eq!(
            non_sign_layers(synth_manifest),
            non_sign_layers(manifest),
            "synthetic NemoChonk FITQ 2.0 fixture layer map drifted from real mcq/fitq2.py writer"
        );
    }

    #[test]
    fn fitq2_executable_plan_propagates_vision_encoder_and_deployment_roles() {
        use cuteafd_loader_plan::plan::{
            deployment::{DeploymentOptions, DeploymentSpec},
            encoder::EncoderKind,
            RuntimeStatus,
        };

        let dir = tempfile::tempdir().unwrap();
        let cfg = write_fitq2(
            dir.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts {
                core_code: "fq6",
                include_mtp: true,
                include_vision: true,
                ..Default::default()
            },
        );
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
        assert!(catalog.has_vision);

        let bank_dir = tempfile::tempdir().unwrap();
        let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
            bank_dir.path(),
            &cfg,
            &catalog,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1, 2],
                spark_worlds: vec![2],
                include_mtp: true,
                dense_family_abi: Some(1),
                dense_program_abi: Some(1),
                routed_abi: Some(1),
                ..Default::default()
            },
        );
        let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();

        let make_opts = |rtx: usize, sparks: usize, vision: MediaMode| {
            let mut opts = plan_options(rtx, sparks, 16, 64);
            opts.vision = vision;
            let layout = opts.layout.as_mut().unwrap();
            layout.spark_rank_bytes = vec![115u64 << 30; sparks];
            layout.native_mtp_layers = 3;
            layout.decode_graphs = false;
            layout.host_cache_bytes = Some(0);
            layout.workspace_manifest = Some(bank_manifest.clone());
            opts
        };

        // 1. 1x RTX + 2 Sparks with VISION=auto places Pixtral on spark0 and exposes it in
        //    PlanReport, bytes_by_owner, and DeploymentSpec (so run-family.sh launches --encoder).
        let report_spark = input.plan(&make_opts(1, 2, MediaMode::Auto)).unwrap();
        assert_eq!(report_spark.runtime, Some(RuntimeStatus::Serving), "{:?}", report_spark.hints);
        assert!(report_spark.fits && report_spark.executable(), "{:?}", report_spark.hints);
        let spark_enc = report_spark
            .encoder
            .as_ref()
            .expect("1xRTX+2Sparks FITQ 2.0 vision=auto must populate report.encoder");
        assert_eq!(spark_enc.kind, EncoderKind::Spark { rank: 0 });
        assert!(spark_enc.weights > 0 && spark_enc.scratch > 0);
        assert!(report_spark.bytes_by_owner.contains_key("spark0 vision"));
        let dep_opts_spark = DeploymentOptions {
            rtx_gpus: 1,
            speculator: "auto".into(),
            ..Default::default()
        };
        let dep_spark = DeploymentSpec::from_report(&report_spark, &dep_opts_spark).unwrap();
        assert_eq!(dep_spark.encoder.map(|e| &e.kind), Some(&EncoderKind::Spark { rank: 0 }));
        assert_eq!(dep_spark.spark_roles.len(), 2);
        assert!(dep_spark.spark_roles[0].encoder.is_some());
        assert!(dep_spark.spark_roles[1].encoder.is_none());

        // 2. 2x RTX + 0 Sparks with VISION=auto places Pixtral on the card that leaves the larger pool (#1634).
        let report_rtx = input.plan(&make_opts(2, 0, MediaMode::Auto)).unwrap();
        assert_eq!(report_rtx.runtime, Some(RuntimeStatus::Serving), "{:?}", report_rtx.hints);
        assert!(report_rtx.fits && report_rtx.executable(), "{:?}", report_rtx.hints);
        let rtx_enc = report_rtx
            .encoder
            .as_ref()
            .expect("2xRTX+0Sparks FITQ 2.0 vision=auto must populate report.encoder");
        let EncoderKind::Rtx { gpu } = rtx_enc.kind else { panic!("{:?}", rtx_enc.kind) };
        assert!(report_rtx.bytes_by_owner.contains_key(&format!("rtx{gpu} vision")));
        let dep_opts_rtx = DeploymentOptions {
            rtx_gpus: 2,
            speculator: "auto".into(),
            ..Default::default()
        };
        let dep_rtx = DeploymentSpec::from_report(&report_rtx, &dep_opts_rtx).unwrap();
        assert_eq!(dep_rtx.encoder.map(|e| &e.kind), Some(&EncoderKind::Rtx { gpu }));

        // 3. VISION=off leaves no active encoder and changes encoder_plan_hash vs VISION=auto.
        let report_off = input.plan(&make_opts(1, 2, MediaMode::Off)).unwrap();
        assert!(report_off.fits && report_off.executable(), "{:?}", report_off.hints);
        assert!(report_off.encoder.as_ref().is_none_or(|e| !e.vision_on()));
        assert!(!report_off.bytes_by_owner.contains_key("spark0 vision"));
        assert_ne!(report_spark.encoder_plan_hash, report_off.encoder_plan_hash);
        let dep_off = DeploymentSpec::from_report(&report_off, &dep_opts_spark).unwrap();
        assert!(dep_off.spark_roles.iter().all(|role| role.encoder.is_none()));
    }

    /// Build a full-schema `v41_exl3.json` manifest of one 16-bit program of `backend`'s package,
    /// mirroring `b12x`'s `_make_mixed_trellis_buffers` + `export_b12x_exl3_aot.py` for ungated
    /// `clamped_relu2` NemoChonk: a MUL1 export, or a FITQ 2.0 slot export with its record. It has
    /// all 14 buffers (`rotation_gate`, `rotation_up`, `fc1`, `activated`, `fc2`, `output`,
    /// `packed_route_indices`, `block_expert_ids`, `packed_route_count`, `expert_offsets`,
    /// `expert_counts`, `fc1_scratch`, `fc2_scratch`, `workspace`) and `trellis_lut`.
    fn build_real_nemochonk_exl3_manifest(
        cfg: &NemoChonkConfig,
        width: usize,
        capacity: u32,
        compute: [u64; 2],
        backend: &RoutedBackend,
    ) -> Value {
        let RoutedBackend::Exl3 { codebook, tiers } = backend else { panic!("an EXL3 package") };
        let is_spark = compute == [12, 1];
        let prefill = capacity > 128;
        // `ws_route_block` of the packager; `block_m` of the slot exporter.
        let route_block: u64 = match (prefill, codebook) {
            (false, _) => 8,
            (true, Exl3Codebook::Mul1) if !is_spark && capacity == 256 => 32,
            (true, _) => 64,
        };
        let sms: u64 = if is_spark { 48 } else { 188 };
        let out_dtype = if is_spark { "bf16" } else { "fp32" };
        let out_torch_dtype = if is_spark { "torch.bfloat16" } else { "torch.float32" };
        let out_elem_bytes: u64 = if is_spark { 2 } else { 4 };
        let hidden = cfg.moe.expert_latent_dim as u64;
        let experts = cfg.moe.num_experts as u64;
        let topk = cfg.moe.num_experts_per_tok as u64;
        let cap = u64::from(capacity);
        let routes = cap * topk;
        let w = width as u64;

        // Exact mirror of `b12x.moe._shared.kernels.w4a16.host`:
        let max_packed_slots = |numel: u64| -> u64 {
            let s = numel + experts * (route_block - 1);
            if numel < experts { s.min(numel * route_block) } else { s }
        };
        let raw_slots = max_packed_slots(routes);
        let tok_cap = cap.max(1).next_power_of_two();
        let bucket_slots = max_packed_slots(tok_cap * topk).max(1);
        let bucket_blocks = bucket_slots.div_ceil(route_block).max(1);
        let scratch_bytes = |size_n: u64| -> u64 {
            let mut elems = (size_n * raw_slots).min(sms * 4 * route_block * 256);
            if route_block == 8 {
                elems *= 2;
            }
            elems.max(1) * 4
        };
        let fc1_scratch_bytes = scratch_bytes(w);
        let fc2_scratch_bytes = scratch_bytes(hidden);
        let ws_words = sms * 4 + 2;
        let unique_exec = routes * hidden * 2
            + routes * w * 2
            + routes * w * 2
            + cap * hidden * out_elem_bytes
            + bucket_slots * 4
            + bucket_blocks * 4
            + 4
            + (experts + 1) * 4
            + experts * 4
            + fc1_scratch_bytes
            + fc2_scratch_bytes
            + ws_words * 4;

        let buf_spec = |shape: Value, dtype: &str, bytes: u64, allocation: &str, zero: bool| {
            json!({
                "shape": shape,
                "dtype": dtype,
                "bytes": bytes,
                "allocation": allocation,
                "zero_on_create": zero
            })
        };
        let mut buffers = serde_json::Map::new();
        buffers.insert("rotation_gate".into(), buf_spec(json!([routes, hidden]), "torch.float16", routes * hidden * 2, "rotation_gate", false));
        buffers.insert("rotation_up".into(), buf_spec(json!([routes, hidden]), "torch.float16", routes * hidden * 2, "rotation_gate", false));
        buffers.insert("fc1".into(), buf_spec(json!([routes, w]), "torch.float16", routes * w * 2, "fc1", false));
        buffers.insert("activated".into(), buf_spec(json!([routes, w]), "torch.float16", routes * w * 2, "activated", false));
        buffers.insert("fc2".into(), buf_spec(json!([routes, hidden]), "torch.float16", routes * hidden * 2, "rotation_gate", false));
        buffers.insert("output".into(), buf_spec(json!([cap, hidden]), out_torch_dtype, cap * hidden * out_elem_bytes, "output", false));
        buffers.insert("packed_route_indices".into(), buf_spec(json!([bucket_slots]), "torch.int32", bucket_slots * 4, "packed_route_indices", false));
        buffers.insert("block_expert_ids".into(), buf_spec(json!([bucket_blocks]), "torch.int32", bucket_blocks * 4, "block_expert_ids", false));
        buffers.insert("packed_route_count".into(), buf_spec(json!([1]), "torch.int32", 4, "packed_route_count", false));
        buffers.insert("expert_offsets".into(), buf_spec(json!([experts + 1]), "torch.int32", (experts + 1) * 4, "expert_offsets", false));
        buffers.insert("expert_counts".into(), buf_spec(json!([experts]), "torch.int32", experts * 4, "expert_counts", false));
        buffers.insert("fc1_scratch".into(), buf_spec(json!([fc1_scratch_bytes / 4]), "torch.float32", fc1_scratch_bytes, "fc1_scratch", false));
        buffers.insert("fc2_scratch".into(), buf_spec(json!([fc2_scratch_bytes / 4]), "torch.float32", fc2_scratch_bytes, "fc2_scratch", false));
        buffers.insert("workspace".into(), buf_spec(json!([ws_words]), "torch.int32", ws_words * 4, "workspace", true));

        let mut doc = json!({
            "schema": "cuteafd.v41-exl3-aot.v1",
            "sparkinfer_revision": "test",
            "gpu": if is_spark { "sm121" } else { "sm120" },
            "compute": compute,
            "sms": sms,
            "physical_sms": sms,
            "hidden": hidden,
            "intermediate": w,
            "experts": experts,
            "top_k": topk,
            "capacity": capacity,
            "decode_capacity": !prefill,
            "output_dtype": out_dtype,
            "bits": tiers,
            "swiglu_limit": cfg.squared_relu_tanh_clamp_scale,
            "direct": false,
            "route_slots": bucket_slots,
            "route_blocks": bucket_blocks,
            "tile": [64, 256, 64, 256],
            "blocks_per_sm": 1,
            "codebook": codebook.marker(),
            "activation": "clamped_relu2",
            "unique_execution_buffer_bytes": unique_exec,
            "trellis_lut": { "file": "trellis_lut.bin", "bytes": 4096 },
            "buffers": Value::Object(buffers)
        });
        if prefill {
            doc["route_block"] = json!(route_block);
            doc["warp_specialized"] = json!(true);
        }
        if *codebook == Exl3Codebook::Mul1 {
            if prefill && !is_spark {
                doc["tile"] = json!([64, 128, 64, 256]);
                doc["ws_dynamic_tiles"] = json!(true);
            }
        } else {
            let class = SlotClass::ALL.into_iter().find(|class| class.menu() == tiers).expect("a slot class menu");
            doc["fitq_abi"] = json!(1);
            doc["fitq2_routed_layout"] = json!("option_c_input_major");
            doc["native_info_version"] = json!(4);
            doc["fitq2_slots"] = slot_record(class, a16_slot_kernel(capacity), "input_major");
        }
        doc
    }

    /// `workspace::spark_exl3_workspace` equals the layout `spark_exl3_workspace_from_manifests`
    /// (`Exl3WorkspaceLayout::from_manifests`) derives from exporter-shaped SM121 manifests, for MUL1 and slot
    /// packages at every capacity `m1..m4096` and Spark world of Nano and Flash, including the non-monotonic
    /// `block_expert_ids` jump at `m128 (block=8) -> m256 (block=64)`.
    #[test]
    fn sm121_spark_exl3_workspace_matches_exporter_shaped_manifests_at_all_capacities() {
        use cuteafd_core::{SparkExecutions, EXL3_CAPACITIES};

        let flash_cfg = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
        let nano_cfg = NemoChonkConfig::from_params(&nano_params_json()).unwrap();
        for (name, cfg, worlds, backend) in [
            ("Flash MUL1", &flash_cfg, &[1usize, 2, 4, 7, 8][..], two_tier_backend()),
            ("Flash class M", &flash_cfg, &[1usize, 2, 4, 7, 8][..], class_m_backend()),
            ("Nano MUL1", &nano_cfg, &[1usize, 2, 4, 8][..], two_tier_backend()),
            ("Nano class M", &nano_cfg, &[1usize, 2, 4, 8][..], class_m_backend()),
        ] {
            for &world in worlds {
                let width = cfg.moe.expert_hidden_dim / world;
                let manifests: Vec<Value> = EXL3_CAPACITIES
                    .iter()
                    .map(|&cap| build_real_nemochonk_exl3_manifest(cfg, width, cap, [12, 1], &backend))
                    .collect();

                // Check every single capacity individually (`m1..m4096`).
                for &cap in &EXL3_CAPACITIES {
                    let exec = SparkExecutions::admit(
                        &[cap],
                        cap,
                        cap,
                        if cap <= 128 { 1 } else { 3 },
                        &EXL3_CAPACITIES,
                    )
                    .unwrap();
                    let offline =
                        workspace::spark_exl3_workspace(cfg, width as u32, &exec, &backend, cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms::from(fitq_prefill::Policy::Exact)).unwrap();
                    let exact = workspace::spark_exl3_workspace_from_manifests(
                        cfg,
                        &manifests,
                        width as u32,
                        world,
                        false,
                        &exec,
                        fitq_prefill::Policy::Exact,
                    )
                    .unwrap();
                    assert_eq!(
                        offline, exact,
                        "{name} tp{world} (width={width}) SM121 m{cap} offline != manifest exact"
                    );
                }

                // Check serve executions (`decode=64|128`, `unit=256|1024|2048|2752|4096`, `waves=1|3`).
                for decode_rows in [64u64, 128] {
                    for unit_rows in [256u64, 1024, 2048, 2752, 4096] {
                        for waves in [1u64, 3] {
                            let exec = recipe::spark_executions_for(
                                cfg,
                                &backend,
                                decode_rows,
                                unit_rows,
                                waves,
                                fitq_prefill::Policy::Exact,
                            )
                            .unwrap();
                            let offline =
                                workspace::spark_exl3_workspace(cfg, width as u32, &exec, &backend, cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms::from(fitq_prefill::Policy::Exact)).unwrap();
                            let exact = workspace::spark_exl3_workspace_from_manifests(
                                cfg,
                                &manifests,
                                width as u32,
                                world,
                                false,
                                &exec,
                                fitq_prefill::Policy::Exact,
                            )
                            .unwrap();
                            assert_eq!(
                                offline, exact,
                                "{name} tp{world} d{decode_rows}+u{unit_rows}x{waves} offline != manifest exact"
                            );
                        }
                    }
                }
            }
        }
    }

    /// `rtx_exl3_workspace_parts_for_backend` and `mtp_exl3_workspace_parts` equal the layout
    /// `Exl3WorkspaceLayout::from_manifests_with_align` derives from exporter-shaped SM120 MUL1 manifests
    /// (`m256 block=32`) at all 9 capacities, both Flash and Nano on `rtx-tp1` / `rtx-tp2`, and the installed
    /// workspace of a slot package, which adds a `slot_sentinel` (`+64 B`) per retained capacity.
    #[test]
    fn sm120_rtx_and_mtp_exl3_workspace_matches_exporter_shaped_manifests_at_all_capacities() {
        use cuteafd_core::{Exl3RowPolicy, EXL3_CAPACITIES};
        use cuteafd_loader_io::formats::fitq2::{slots::SlotClass, A8Block};
        use cuteafd_loader_placement::{
            plan::{fitq_decode::{Decode, Policy}, fitq_prefill},
            serving_capacity::{
                exl3_rtx_output_bytes, Exl3Epilogue, Exl3WorkspaceAlign, Exl3WorkspaceLayout,
            },
        };

        let flash_cfg = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
        let nano_cfg = NemoChonkConfig::from_params(&nano_params_json()).unwrap();
        let mul1_backend = two_tier_backend();
        let RoutedBackend::Exl3 { tiers: mul1_tiers, .. } = &mul1_backend else { unreachable!() };

        // 1. Exact 0-byte match against `Exl3WorkspaceLayout::from_manifests_with_align` +
        //    `exl3_rtx_output_bytes` across ALL 9 capacities and live row counts (incl. 64)
        //    for both Flash & Nano, `rtx-tp1` & `rtx-tp2`, MUL1 WS.
        for (name, cfg) in [("Flash", &flash_cfg), ("Nano", &nano_cfg)] {
            let geom = recipe::geometry(cfg);
            let policy = Exl3RowPolicy::for_geometry(geom);
            let align = Exl3WorkspaceAlign::for_rtx_geometry(geom);
            assert_eq!(align, Exl3WorkspaceAlign::Standard);

            for rtx_gpus in [1usize, 2] {
                let width = cfg.moe.expert_hidden_dim / rtx_gpus;
                {
                    let all_manifests: Vec<Value> = EXL3_CAPACITIES
                        .iter()
                        .map(|&cap| build_real_nemochonk_exl3_manifest(cfg, width, cap, [12, 0], &mul1_backend))
                        .collect();

                    for max_rows in [1u64, 16, 64, 80, 128, 256, 1024, 2048, 2752, 4096] {
                        let caps = policy.capacities(max_rows as usize).unwrap();
                        let selected: Vec<Value> = caps
                            .iter()
                            .map(|&c| {
                                all_manifests
                                    .iter()
                                    .find(|m| m["capacity"].as_u64() == Some(u64::from(c)))
                                    .unwrap()
                                    .clone()
                            })
                            .collect();
                        let expected_scratch = Exl3WorkspaceLayout::from_manifests_with_align(
                            &selected,
                            false,
                            Exl3Epilogue::Sum,
                            align,
                        )
                        .unwrap()
                        .bytes()
                        .unwrap();
                        let expected_output =
                            exl3_rtx_output_bytes(max_rows, u64::from(geom.hidden)).unwrap();

                        let parts = workspace::rtx_exl3_workspace_parts_for_backend(
                            cfg,
                            width as u64,
                            max_rows,
                            &mul1_backend,
                            cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms::from(Policy::Exact),
                        )
                        .unwrap();
                        assert_eq!(
                            (parts.scratch, parts.output),
                            (expected_scratch, expected_output),
                            "{name} rtx-tp{rtx_gpus} rows={max_rows}: formula != manifest layout"
                        );
                        if rtx_gpus == 1 && max_rows <= 128 {
                            let mtp = workspace::mtp_exl3_workspace_parts(cfg, mul1_tiers, max_rows, Policy::Exact).unwrap();
                            assert_eq!(
                                (mtp.scratch, mtp.output),
                                (expected_scratch, expected_output),
                                "{name} MTP rows={max_rows}: formula != manifest layout"
                            );
                        }
                    }
                }
            }
        }

        // Flash MTP at `decode_rows = 64` retains m1, m16 and m80. By the buffer rules at m80 (800 routes, width 7168,
        // latent 1536, 512 experts, route block 8, 188 SMs), whose buffers are the largest:
        let scratch = 800 * 1536 * 2                // rotation_gate
            + 2 * 800 * 7168 * 2                    // fc1, activated
            + 80 * 1536 * 4                         // output, FP32
            + (1280 + 512 * 7) * 4                  // packed_route_indices of 128 rows, the next power of two
            + (1280 + 512 * 7) / 8 * 4              // block_expert_ids
            + 16 + 513 * 4 + 512 * 4                // packed_route_count, expert_offsets, expert_counts
            + 2 * (188 * 4 * 8 * 256) * 2 * 4       // fc1_scratch, fc2_scratch, FP32
            + 3 * ((188 * 4 + 2) * 4 + 4096); // each program's workspace and decode table
        let flash_mtp_64 = workspace::mtp_exl3_workspace_parts(&flash_cfg, mul1_tiers, 64, Policy::Exact).unwrap();
        // The output has the 64 decode rows, not the program's 80.
        assert_eq!((flash_mtp_64.scratch, flash_mtp_64.output), (scratch, 64 * 1536 * 4));
        assert_eq!(flash_mtp_64.total().unwrap(), scratch + 64 * 1536 * 4);

        // 2. `rtx_exl3_workspace_from_fitq2_if_installed` charges exact `+64 B` `slot_sentinel` per
        //    retained capacity on a slot-class bank.
        let tmp = tempfile::tempdir().unwrap();
        let share = tmp.path().join("share");
        std::fs::create_dir_all(&share).unwrap();
        let programs_json = share.join("PROGRAMS.json");
        std::fs::write(&programs_json, b"{}").unwrap();

        let slot_tiers = SlotClass::M.menu();
        let slot_pkg = share
            .join("exl3")
            .join(Exl3Codebook::FitqF32.package_name("nemochonk_nano", slot_tiers));
        let nano_width = nano_cfg.moe.expert_hidden_dim;
        let slot_backend = RoutedBackend::Exl3 { codebook: Exl3Codebook::FitqF32, tiers: slot_tiers.to_vec() };
        for &cap in &EXL3_CAPACITIES {
            let dir = slot_pkg.join("rtx-tp1").join(format!("m{cap}"));
            std::fs::create_dir_all(&dir).unwrap();
            let doc = build_real_nemochonk_exl3_manifest(&nano_cfg, nano_width, cap, [12, 0], &slot_backend);
            std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec_pretty(&doc).unwrap())
                .unwrap();
        }
        let slot_ws = workspace::rtx_exl3_workspace_from_fitq2_if_installed(
            &nano_cfg,
            Exl3Codebook::FitqF32,
            slot_tiers,
            1,
            2752,
            fitq_prefill::Request::Auto,
            Decode::EXACT,
            Some(A8Block::Default),
            Some(&programs_json),
        )
        .unwrap()
        .expect("installed SM120 slot package");
        let two_tier = workspace::rtx_exl3_workspace_parts_for_backend(&nano_cfg, nano_width as u64, 2752,
            &mul1_backend, cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms::from(Policy::Exact)).unwrap();
        let sentinel_bytes =
            cuteafd_loader_io::formats::fitq2::slots::SLOT_SENTINEL_BYTES as u64;
        // 8 retained capacities for m2752: m1, m16, m80, m128, m256, m1024, m2048, m2752. The wider
        // prefill programs already set every shared maximum at route block 64.
        assert_eq!(slot_ws.scratch, two_tier.scratch + 8 * sentinel_bytes);
        assert_eq!(slot_ws.output, two_tier.output);
        // The offline formula agrees, at every row count.
        for rows in [1, 128, 256, 1024, 4096] {
            let installed = workspace::rtx_exl3_workspace_from_fitq2_if_installed(&nano_cfg, Exl3Codebook::FitqF32,
                slot_tiers, 1, rows, fitq_prefill::Request::Auto, Decode::EXACT, Some(A8Block::Default),
                Some(&programs_json)).unwrap().unwrap();
            let offline = workspace::rtx_exl3_workspace_parts_for_backend(&nano_cfg, nano_width as u64, rows,
                &slot_backend, cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms::from(Policy::Exact)).unwrap();
            assert_eq!(offline, installed, "{rows} rows");
        }
    }

    #[test]
    fn nemochonk_fitq2_routed_int8_decode_workspace_parity_and_refusals() {
        use cuteafd_loader_io::{
            formats::fitq2::{slots::{SlotClass, SlotKernel}, A8Block},
            Exl3Codebook,
        };
        use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill};

        let nano_cfg = NemoChonkConfig::from_params(&nano_params_json()).unwrap();
        let flash_cfg = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
        let class = SlotClass::M;
        let fitq_tiers = class.menu();
        let rtx_int8: fitq_decode::Request = "rtx:int8".parse().unwrap();
        let full_int8: fitq_decode::Request = "int8".parse().unwrap();
        let core_int8: fitq_decode::Request = "core:int8".parse().unwrap();
        let backend = class_m_backend();
        let mxfp4 = crate::families::nemochonk::weights::RoutedBackend::Mxfp4;
        let snap = std::path::Path::new("/hub/models--org--NemoChonk-FITQ2/snapshots/abc");

        // 1. Policy acceptance & fail-closed refusal matrix.
        // Explicit-choice validation leaves automatic parts to Fitq2Catalog::resolve_decode.
        assert_eq!(
            recipe::check_fitq2_decode(fitq_decode::Request::AUTO, snap, &backend, true, Some(A8Block::Default), 64, 0)
                .unwrap(),
            fitq_decode::Decode::EXACT
        );
        // Every INT8 choice is accepted on native FITQ 2.0 across 1x/2x RTX and Sparks at DECODE_ROWS up to 128;
        // it refuses a bad a8_block, decode_rows == 0 / > 128, and non-FITQ2.
        for request in [core_int8, rtx_int8, full_int8] {
            let check = |backend, fitq2, block, rows, sparks| recipe::check_fitq2_decode(
                request, snap, backend, fitq2, block, rows, sparks,
            );
            for (block, rows, sparks) in [(A8Block::Default, 64, 0), (A8Block::Block(128), 16, 0),
                (A8Block::Block(128), 128, 0), (A8Block::Default, 64, 2), (A8Block::Default, 65, 2),
                (A8Block::Default, 128, 2)] {
                assert_eq!(check(&backend, true, Some(block), rows, sparks).unwrap(), request.opt_in(),
                    "{request} rows={rows} sparks={sparks}");
            }
            assert!(check(&backend, true, Some(A8Block::WholeToken), 64, 0).is_err());
            assert!(check(&backend, true, Some(A8Block::Block(64)), 64, 0).is_err());
            assert!(check(&backend, true, Some(A8Block::Default), 0, 0).is_err());
            assert!(check(&backend, true, Some(A8Block::Default), 129, 0).is_err());
            assert!(check(&backend, false, None, 64, 0).is_err());
            assert!(check(&mxfp4, false, None, 64, 0).is_err());
        }
        for request in [rtx_int8, full_int8] {
            let missing = recipe::check_fitq2_decode(request, snap, &backend, true, None, 64, 2).unwrap_err();
            assert!(missing.is::<fitq_decode::NoInt8>(), "{missing:#}");
            assert!(missing.to_string().contains("activation block contract"), "{missing:#}");
        }
        let ladder = |rows| recipe::spark_executions_for(
            &flash_cfg, &backend, 64, rows, 1, fitq_prefill::Policy::Int8,
        ).unwrap();
        for (unit, cover) in [(64, 64), (65, 256), (128, 256), (2752, 2752)] {
            let exec = ladder(unit);
            assert_eq!(exec.decode[0].compiled_capacity, 64);
            assert_eq!(exec.prefill.compiled_capacity, cover);
        }

        // 2. The installed SM121 `m{1,16,64}-a8-decode` + prefill layouts match the offline formula BYTE-FOR-BYTE
        //    across Nano and Flash on 2 and 4 Sparks, at every prefill unit.
        let tmp = tempfile::tempdir().unwrap();
        let share = tmp.path().join("share");
        std::fs::create_dir_all(&share).unwrap();
        let programs_json = share.join("PROGRAMS.json");
        std::fs::write(&programs_json, b"{}").unwrap();
        let installed = |cfg: &NemoChonkConfig, sparks, executions: &cuteafd_core::SparkExecutions, decode| {
            workspace::spark_exl3_workspaces_from_fitq2_if_installed(cfg, Exl3Codebook::FitqF32, fitq_tiers, sparks,
                executions, fitq_prefill::Request::Auto, decode, Some(A8Block::Default), Some(&programs_json))
        };

        for (family, cfg) in [("nemochonk_nano", &nano_cfg), ("nemochonk_flash", &flash_cfg)] {
            let pkg = share.join("exl3").join(Exl3Codebook::FitqF32.package_name(family, fitq_tiers));
            for sparks in [2usize, 4] {
                let width = cfg.moe.expert_hidden_dim / sparks;
                for rank in 0..sparks {
                    let write = |export: String, doc: &Value| {
                        let dir = pkg.join(format!("tp{sparks}-rank{rank}")).join(export);
                        std::fs::create_dir_all(&dir).unwrap();
                        std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec_pretty(doc).unwrap()).unwrap();
                    };
                    for cap in cuteafd_core::EXL3_CAPACITIES {
                        write(format!("m{cap}"), &build_real_nemochonk_exl3_manifest(cfg, width, cap, [12, 1], &backend));
                    }
                    for cap in fitq_decode::ROUTED_CAPACITIES {
                        let mut doc = build_real_nemochonk_exl3_manifest(cfg, width, cap, [12, 1], &backend);
                        doc["fitq2_slots"] = slot_record(class, SlotKernel::A8Decode, "input_major");
                        doc["activations"] = "a8".into();
                        doc["a8_decode"] = true.into();
                        write(format!("m{cap}-a8-decode"), &doc);
                    }
                }
                for (unit, waves) in [(64, 1), (128, 1), (2752, 3), (4096, 3)] {
                    let price = |decode: fitq_decode::Decode| {
                        let executions =
                            recipe::spark_executions_for(cfg, &backend, 64, unit, waves, decode.routed).unwrap();
                        let offline = workspace::spark_exl3_workspace(cfg, width as u32, &executions, &backend,
                            fitq_decode::RoutedPrograms { decode: decode.routed, ..fitq_prefill::Policy::Exact.into() }).unwrap();
                        assert_eq!(installed(cfg, sparks, &executions, decode).unwrap().expect("installed Spark layouts"),
                            vec![offline; sparks], "{family} tp{sparks} unit={unit} {decode}");
                        offline
                    };
                    let (int8, exact) = (price(rtx_int8.opt_in()), price(fitq_decode::Decode::EXACT));
                    assert_eq!(int8.pinned_bytes, exact.pinned_bytes, "{family} tp{sparks} unit={unit}");
                    // 65..=128 prefill rows run on m256 beside the INT8 decode programs, on m128 otherwise. Every other
                    // unit has the same largest program or a smaller one, and fewer decode programs.
                    assert_eq!(int8.device_bytes < exact.device_bytes, unit != 128,
                        "{family} tp{sparks} unit={unit}: int8 decode {}, exact {}", int8.device_bytes, exact.device_bytes);
                }
            }
        }

        // 2b. The cards: the installed `rtx-tp{1,2}/m{1,16,64}-a8-decode` and prefill programs give the workspace of
        //     the offline formula, for the trunk on 1 and 2 cards and for the drafter (the whole width on one card),
        //     in class M and class X.
        for class in [SlotClass::M, SlotClass::X] {
            let tiers = class.menu();
            let backend = RoutedBackend::Exl3 { codebook: Exl3Codebook::FitqF32, tiers: tiers.to_vec() };
            for (family, cfg) in [("nemochonk_nano", &nano_cfg), ("nemochonk_flash", &flash_cfg)] {
                let pkg = share.join("exl3").join(Exl3Codebook::FitqF32.package_name(family, tiers));
                for gpus in [1usize, 2] {
                    let width = cfg.moe.expert_hidden_dim / gpus;
                    let write = |export: String, doc: &Value| {
                        let dir = pkg.join(format!("rtx-tp{gpus}")).join(export);
                        std::fs::create_dir_all(&dir).unwrap();
                        std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec_pretty(doc).unwrap()).unwrap();
                    };
                    for cap in cuteafd_core::EXL3_CAPACITIES {
                        write(format!("m{cap}"), &build_real_nemochonk_exl3_manifest(cfg, width, cap, [12, 0], &backend));
                    }
                    for cap in fitq_decode::ROUTED_CAPACITIES {
                        let mut doc = build_real_nemochonk_exl3_manifest(cfg, width, cap, [12, 0], &backend);
                        doc["fitq2_slots"] = slot_record(class, SlotKernel::A8Decode, "input_major");
                        doc["activations"] = "a8".into();
                        doc["a8_decode"] = true.into();
                        write(format!("m{cap}-a8-decode"), &doc);
                    }
                    for rows in [1u64, 16, 64, 128, 2752, 4096] {
                        let label = format!("{family} class {class:?} rtx-tp{gpus} rows={rows}");
                        let price = |decode: fitq_decode::Decode| {
                            let installed = workspace::rtx_exl3_workspace_from_fitq2_if_installed(cfg,
                                Exl3Codebook::FitqF32, tiers, gpus, rows, fitq_prefill::Request::Auto, decode,
                                Some(A8Block::Default), Some(&programs_json)).unwrap().expect("installed card layout");
                            let offline = workspace::rtx_exl3_workspace_parts_for_backend(cfg, width as u64, rows,
                                &backend, fitq_decode::RoutedPrograms { decode: decode.routed, ..fitq_prefill::Policy::Exact.into() }).unwrap();
                            assert_eq!(installed, offline, "{label} {decode}");
                            if gpus == 1 && rows <= 128 {
                                assert_eq!(workspace::mtp_exl3_workspace_parts(cfg, tiers, rows, decode.routed).unwrap(),
                                    installed, "{label} {decode}: drafter");
                            }
                            installed
                        };
                        let (int8, exact) = (price(rtx_int8.opt_in()), price(fitq_decode::Decode::EXACT));
                        assert_eq!(int8.output, exact.output, "{label}");
                        // One row binds m1 either way, whose buffers have the same sizes. At 64 rows INT8 binds
                        // m64 where 16 bits binds m80.
                        if rows == 1 {
                            assert_eq!(int8.scratch, exact.scratch, "{label}");
                        } else if rows == 64 {
                            assert!(int8.scratch < exact.scratch, "{label}: int8 {}, exact {}", int8.scratch, exact.scratch);
                        }
                    }
                }
            }
        }

        // 3. A missing m64-a8-decode fails closed under rtx:int8.
        let executions =
            recipe::spark_executions_for(&nano_cfg, &backend, 64, 2752, 3, fitq_prefill::Policy::Int8).unwrap();
        std::fs::remove_dir_all(share.join("exl3").join(Exl3Codebook::FitqF32.package_name("nemochonk_nano", fitq_tiers))
            .join("tp2-rank1/m64-a8-decode")).unwrap();
        let missing = format!("{:#}", installed(&nano_cfg, 2, &executions, rtx_int8.opt_in()).unwrap_err());
        assert!(missing.contains("tp2-rank1/m64-a8-decode"), "{missing}");
    }

    /// NemoChonk's routed INT8 decode runs on the slot kernel wherever its experts run: on 1 and 2 cards with no
    /// Sparks and the MTP drafter active, and on Sparks, for a class M and a class X package.
    #[test]
    fn nemochonk_fitq2_routed_int8_decode_runs_on_cards_and_sparks() {
        use crate::families::nemochonk::fitq2::{verify_fitq2_program_bank, Fitq2ProgramBankRequest};
        use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
        use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill};

        let rtx_int8: fitq_decode::Request = "rtx:int8".parse().unwrap();
        for (codes, class) in [(vec!["fq2p5", "fq3p5"], SlotClass::M), (vec!["fq5", "fq5p5"], SlotClass::X)] {
            let snap_dir = tempfile::tempdir().unwrap();
            let cfg = write_fitq2(snap_dir.path(), &nano_params_json(),
                &Fitq2FixtureOpts { routed_codes: codes, ..Default::default() });
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original).unwrap();
            let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
            let moe = cfg.moe_blocks().len();
            for gpus in [1usize, 2] {
                let cat = Fitq2Catalog::open(&cfg, &view, gpus).unwrap();
                assert_eq!(cat.routed, slots(class));
                assert!(cat.has_mtp && cat.mtp_routed_is_fitq2);
                let bank = tempfile::tempdir().unwrap();
                let manifest = write_synthetic_nemochonk_fitq2_program_bank(bank.path(), &cfg, &cat,
                    &Fitq2BankFixtureOpts { rtx_worlds: vec![gpus], spark_worlds: vec![2], ..Default::default() });
                let resolve = |request, sparks, rows, mtp| {
                    cat.resolve_decode(&cfg, &input, request, Some(&manifest), gpus, sparks, rows, mtp)
                };
                // Without INT8 decode programs `auto` keeps the experts at 16 bits and says why.
                let automatic = resolve(fitq_decode::Request::AUTO, 0, 64, true).unwrap();
                assert_eq!(automatic.decode, fitq_decode::Decode::EXACT);
                assert!(automatic.why_exact.is_some());
                add_synthetic_nemochonk_fitq2_a8_decode_exports(bank.path(), &cfg, &cat);
                for (sparks, mtp) in [(0, true), (0, false), (2, true), (2, false)] {
                    let label = format!("class {class:?}, {gpus} RTX, {sparks} Sparks, drafter {mtp}");
                    assert_eq!(resolve(rtx_int8, sparks, 64, mtp).unwrap().decode, rtx_int8.opt_in(), "{label}");
                    assert_eq!(resolve(rtx_int8, sparks, 128, mtp).unwrap().decode, rtx_int8.opt_in(), "{label}");
                    let automatic = resolve(fitq_decode::Request::AUTO, sparks, 64, mtp).unwrap();
                    assert_eq!(automatic.decode, rtx_int8.opt_in(), "{label}: {:?}", automatic.why_exact);
                }
                assert!(resolve(rtx_int8, 0, 129, true).is_err());

                let request = |sparks, onboard_layers, mtp, decode_rows, fitq_decode| Fitq2ProgramBankRequest {
                    manifest_path: &manifest,
                    rtx_gpus: gpus,
                    sparks,
                    onboard_layers,
                    mtp,
                    decode_rows,
                    prefill_rows: 2752,
                    prefill_waves: 3,
                    fitq_prefill: fitq_prefill::Request::Auto,
                    fitq_decode,
                };
                // All experts on the cards with the drafter, at 64 and at 128 decode rows.
                for rows in [64, 128] {
                    let report = verify_fitq2_program_bank(&cfg, &cat, &request(0, moe, true, rows, rtx_int8.opt_in()))
                        .unwrap_or_else(|e| panic!("class {class:?}, {gpus} RTX, {rows} rows: {e:#}"));
                    assert!(report.rtx_routed_manifests_verified > 0 && report.mtp_routed_manifests_verified > 0);
                }
                // Some layers on the cards and the others on Sparks, and every layer on Sparks beside the drafter.
                for (onboard, mtp) in [(6, false), (0, true), (0, false)] {
                    let report = verify_fitq2_program_bank(&cfg, &cat, &request(2, onboard, mtp, 64, rtx_int8.opt_in()))
                        .unwrap_or_else(|e| panic!("class {class:?}, {gpus} RTX + 2 Sparks, {onboard} onboard: {e:#}"));
                    assert!(report.spark_bank_verified_locally && report.spark_routed_manifests_verified > 0);
                    assert_eq!(report.rtx_routed_manifests_verified > 0, onboard > 0);
                    assert_eq!(report.mtp_routed_manifests_verified > 0, mtp);
                }
                // A 16-bit program under the name of an INT8 decode export is refused, and so is a missing one, on
                // the cards as on the Sparks.
                let pkg = bank.path().join("share/exl3").join(cuteafd_loader_io::Exl3Codebook::FitqF32
                    .package_name("nemochonk_nano", cat.routed_manifest.decoder_tiers()));
                for (layout, sparks, onboard) in [(format!("rtx-tp{gpus}"), 0, moe), ("tp2-rank0".to_owned(), 2, 0)] {
                    let layout = pkg.join(layout);
                    let saved = std::fs::read(layout.join("m16-a8-decode/v41_exl3.json")).unwrap();
                    std::fs::copy(layout.join("m16/v41_exl3.json"), layout.join("m16-a8-decode/v41_exl3.json")).unwrap();
                    let int8 = request(sparks, onboard, false, 64, rtx_int8.opt_in());
                    let disguised = format!("{:#}", verify_fitq2_program_bank(&cfg, &cat, &int8).unwrap_err());
                    assert!(disguised.contains("is not an int8 decode program"), "{disguised}");
                    std::fs::remove_file(layout.join("m16-a8-decode/v41_exl3.json")).unwrap();
                    let missing = format!("{:#}", verify_fitq2_program_bank(&cfg, &cat, &int8).unwrap_err());
                    assert!(missing.contains("m16-a8-decode"), "{missing}");
                    verify_fitq2_program_bank(&cfg, &cat, &request(sparks, onboard, false, 64, fitq_decode::Decode::EXACT))
                        .unwrap();
                    std::fs::write(layout.join("m16-a8-decode/v41_exl3.json"), saved).unwrap();
                }
            }
        }
    }

    /// An INT8 decode export names its target, and it is the export's.
    #[test]
    fn nemochonk_fitq2_int8_decode_manifest_targets() {
        use crate::families::nemochonk::fitq2::verify_fitq2_routed_manifest_for;
        use cuteafd_loader_io::formats::fitq2::{slots::{SlotClass, SlotKernel}, A8Block};
        use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill};

        let cfg = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
        let rtx_int8 = "rtx:int8".parse::<fitq_decode::Request>().unwrap().opt_in();
        for class in [SlotClass::M, SlotClass::X] {
            let backend = RoutedBackend::Exl3 { codebook: Exl3Codebook::FitqF32, tiers: class.menu().to_vec() };
            let export = |compute: [u64; 2], width| {
                let mut doc = build_real_nemochonk_exl3_manifest(&cfg, width, 64, compute, &backend);
                doc["fitq2_slots"] = slot_record(class, SlotKernel::A8Decode, "input_major");
                doc["activations"] = "a8".into();
                doc["a8_decode"] = true.into();
                doc
            };
            let verify = |doc: &Value, compute, width| verify_fitq2_routed_manifest_for(doc, &cfg, class.menu(),
                Some(width), compute, Some(A8Block::Default), fitq_prefill::Request::Auto, rtx_int8, Some(64));
            for (compute, width) in [([12, 0], 7168), ([12, 0], 3584), ([12, 1], 3584)] {
                let doc = export(compute, width);
                assert_eq!(verify(&doc, Some(compute), width).unwrap(), fitq_prefill::Policy::Exact, "{class:?} {compute:?}");
                // The target is named, and it is the export's.
                assert!(verify(&doc, None, width).is_err());
                assert!(verify(&doc, Some([12, 1 - compute[1]]), width).is_err());
            }
        }
    }

    /// Every program of a package is compiled with the SM count the plan sizes its buffers with: 188 on a card,
    /// also when the exporting card has 170 SMs (one SM120 build serves both), and 48 on a Spark.
    #[test]
    fn nemochonk_fitq2_exports_have_the_sm_count_of_the_offline_workspace() {
        use crate::families::nemochonk::{fitq2::verify_fitq2_routed_manifest_for, workspace::a8_prefill_export_records};
        use cuteafd_loader_io::formats::fitq2::{slots::{SlotClass, SlotKernel}, A8Block};
        use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill::{Mode, Request}};

        let cfg = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
        let class = SlotClass::M;
        let backend = RoutedBackend::Exl3 { codebook: Exl3Codebook::FitqF32, tiers: class.menu().to_vec() };
        let int8_decode = "rtx:int8".parse::<fitq_decode::Request>().unwrap().opt_in();
        let int8_prefill = Request::of(Mode::Exact, Mode::Int8);
        let width = 3584;
        for compute in [[12, 0], [12, 1]] {
            let spark = compute == [12, 1];
            for kernel in [SlotKernel::A16Decode, SlotKernel::A8Decode, SlotKernel::A16Prefill, SlotKernel::A8Prefill] {
                let capacity = if matches!(kernel, SlotKernel::A16Prefill | SlotKernel::A8Prefill) { 256 } else { 64 };
                let mut doc = build_real_nemochonk_exl3_manifest(&cfg, width, capacity, compute, &backend);
                doc["fitq2_slots"] = slot_record(class, kernel, "input_major");
                if kernel.a8() { doc["activations"] = "a8".into(); }
                if kernel == SlotKernel::A8Decode { doc["a8_decode"] = true.into(); }
                if kernel == SlotKernel::A8Prefill {
                    let [buffers, contract] = a8_prefill_export_records(&cfg, width as u64, capacity, spark).unwrap();
                    (doc["buffers"], doc["fitq_ws_a8"]) = (buffers, contract);
                }
                let prefill = if kernel == SlotKernel::A8Prefill { int8_prefill } else { Request::Exact };
                let decode = if kernel == SlotKernel::A8Decode { int8_decode } else { fitq_decode::Decode::EXACT };
                let verify = |doc: &Value| verify_fitq2_routed_manifest_for(doc, &cfg, class.menu(), Some(width),
                    Some(compute), Some(A8Block::Default), prefill, decode, Some(capacity));
                let at = format!("{kernel:?} on {compute:?}");
                assert_eq!(doc["sms"], if spark { 48 } else { 188 }, "{at}");
                verify(&doc).unwrap_or_else(|error| panic!("{at}: {error:#}"));

                // The exporting device: a card with fewer SMs is the same build, a Spark has its 48.
                let mut device = doc.clone();
                device["physical_sms"] = if spark { 20 } else { 170 }.into();
                assert_eq!(verify(&device).is_ok(), !spark, "{at}");
                // A recorded value is a number: a string or a null is not a missing field.
                for physical in [serde_json::json!(doc["sms"].to_string()), Value::Null] {
                    device["physical_sms"] = physical;
                    assert_eq!(verify(&device).is_ok(), !spark, "{at}");
                }

                // Compiled with another count: buffers the plan did not size.
                let mut compiled = doc.clone();
                compiled["sms"] = if spark { 20 } else { 170 }.into();
                let refused = format!("{:#}", verify(&compiled).unwrap_err());
                assert!(refused.contains(&format!("SM count mismatch (expected {})", if spark { 48 } else { 188 })),
                    "{at}: {refused}");
                compiled.as_object_mut().unwrap().remove("sms");
                assert!(verify(&compiled).is_err(), "{at}");
            }
        }
    }

    /// The plan of a launch whose experts decode in INT8 on the cards: `EXL3_DECODE=auto` takes INT8 with every
    /// expert on 2 cards and the drafter active, the trunk's and the drafter's workspaces are those of the installed
    /// `m{1,16,64}-a8-decode` programs, and the plan warns that nothing has run them on hardware, naming the place.
    #[test]
    fn nemochonk_fitq2_routed_int8_decode_plans_on_cards_with_the_installed_workspace_and_a_warning() {
        use cuteafd_loader_io::{formats::fitq2::slots::SlotClass, Exl3Codebook};
        use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill};

        const TRUNK: &str = "onboarded RTX routed-expert scratch";
        const DRAFT: &str = "MTP routed expert scratch";
        let owner = |report: &PlanReport, device: &str, group: &str| -> u64 {
            let layout = report.memory_layout.as_ref().expect("memory_layout");
            let device = layout.devices.iter().find(|d| d.name() == device).expect("a card");
            device.items.iter().filter(|item| item.group == group).map(|item| item.bytes).sum()
        };
        let areas = |report: &PlanReport| -> Vec<&'static str> {
            report.unqualified_work_warnings.iter().map(|w| w.area)
                .filter(|area| area.starts_with("fitq2_slot_int8_decode")).collect()
        };
        // Flash holds every expert on 2 cards, not on 1.
        for (params, codes, class, layouts) in [
            (flash_params_json(), vec!["fq2p5", "fq3p5"], SlotClass::M, &[(2usize, 0usize), (1, 2)][..]),
            (nano_params_json(), vec!["fq5", "fq5p5"], SlotClass::X, &[(2, 0), (1, 0), (1, 2)]),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let cfg = write_fitq2(dir.path(), &params, &Fitq2FixtureOpts { routed_codes: codes, ..Default::default() });
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
            let moe = cfg.moe_blocks().len();
            for &(gpus, sparks) in layouts {
                let label = format!("class {class:?}, {gpus} RTX + {sparks} Sparks");
                let cat = Fitq2Catalog::open(&cfg, &view, gpus).unwrap();
                assert_eq!(cat.routed, slots(class), "{label}");
                let bank = tempfile::tempdir().unwrap();
                let manifest = write_synthetic_nemochonk_fitq2_program_bank(bank.path(), &cfg, &cat,
                    &Fitq2BankFixtureOpts {
                        rtx_worlds: vec![gpus],
                        spark_worlds: if sparks > 0 { vec![sparks] } else { Vec::new() },
                        ..Default::default()
                    });
                augment_dense_a8(&manifest, &cfg, &[gpus]);
                add_synthetic_nemochonk_fitq2_a8_decode_exports(bank.path(), &cfg, &cat);
                let plan = |request: fitq_decode::Request| {
                    let mut opts = plan_options(gpus, sparks, 16, 64);
                    opts.vision = MediaMode::Off;
                    opts.fitq_decode = request;
                    let layout = opts.layout.as_mut().unwrap();
                    layout.spark_rank_bytes = vec![115u64 << 30; sparks];
                    layout.native_mtp_layers = 3;
                    layout.prefill_rows = 2752;
                    layout.decode_graphs = false;
                    layout.host_cache_bytes = Some(0);
                    layout.workspace_manifest = Some(manifest.clone());
                    layout.fitq_decode = request;
                    let report = input.plan(&opts).unwrap();
                    assert!(report.executable(), "{label} {request}: {:?}", report.hints);
                    report
                };
                let (automatic, exact) = (plan(fitq_decode::Request::AUTO), plan(fitq_decode::Request::EXACT));
                let decision = automatic.exl3_decode.as_ref().expect("the decode decision");
                assert_eq!(decision.decode.to_string(), "int8", "{label}: {:?}", decision.why_exact);
                assert_eq!(plan(fitq_decode::Request::INT8).memory_layout, automatic.memory_layout, "{label}");

                // The workspace of the installed programs, for the trunk on every card and the drafter on the head card.
                let installed = |decode: fitq_decode::Decode, tiers: &[usize], cards, rows| {
                    workspace::rtx_exl3_workspace_from_fitq2_if_installed(&cfg, Exl3Codebook::FitqF32, tiers, cards,
                        rows, fitq_prefill::Request::Auto, decode, Some(cat.a8_block), Some(&manifest))
                        .unwrap().expect("installed card layout").scratch
                };
                let int8 = decision.decode;
                let onboarded = automatic.onboard_layers.expect("solved onboard_layers");
                assert_eq!(exact.onboard_layers, Some(onboarded), "{label}");
                if sparks == 0 {
                    assert_eq!(onboarded, moe, "{label}");
                }
                let head = format!("rtx{}", crate::families::nemochonk::weights::head_rank(gpus));
                let draft = cat.routed_manifest.draft_decoder_tiers();
                for (report, decode) in [(&automatic, int8), (&exact, fitq_decode::Decode::EXACT)] {
                    if onboarded > 0 {
                        for card in 0..gpus {
                            assert_eq!(owner(report, &format!("rtx{card}"), TRUNK),
                                installed(decode, cat.routed_manifest.decoder_tiers(), gpus, 2752), "{label} {decode}: rtx{card}");
                        }
                    }
                    assert_eq!(owner(report, &head, DRAFT), installed(decode, draft, 1, 64), "{label} {decode}: drafter");
                }
                // 64 decode rows bind m64 where 16 bits binds m80.
                assert!(owner(&automatic, &head, DRAFT) < owner(&exact, &head, DRAFT), "{label}");

                // One warning for each place the experts run, and none at 16 bits.
                let mut wanted = vec!["fitq2_slot_int8_decode_rtx"];
                if sparks > 0 && onboarded < moe {
                    wanted.push("fitq2_slot_int8_decode_sparks");
                }
                assert_eq!(areas(&automatic), wanted, "{label}");
                assert!(areas(&exact).is_empty(), "{label}");
                let warning = automatic.unqualified_work_warnings.iter()
                    .find(|w| w.area == "fitq2_slot_int8_decode_rtx").unwrap();
                assert!(warning.detail.contains("on the cards (RTX)"), "{}", warning.detail);
                assert!(warning.cell.contains(&format!("layout={gpus}xRTX+{sparks}xSpark"))
                    && warning.cell.contains("exl3-decode=int8"), "{}", warning.cell);
            }
        }
    }

    /// `EXL3_PREFILL=auto` prefills the routed experts in INT8 where the installed bank holds the `m<capacity>-a8`
    /// programs of the launch, on the cards and on Sparks: the plan then prices the workspace of those programs, which
    /// is smaller than the 16-bit one, verifies them in the bank, and warns for each place that nothing has run them
    /// on hardware. Without the programs `auto` stays at 16 bits and a named INT8 is refused, as is half a bank.
    #[test]
    fn nemochonk_fitq2_routed_int8_prefill_follows_the_installed_bank_with_its_workspace_and_a_warning() {
        use crate::families::nemochonk::fitq2::{verify_fitq2_program_bank, Fitq2ProgramBankRequest};
        use cuteafd_loader_io::{formats::fitq2::slots::SlotClass, Exl3Codebook};
        use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill};

        const TRUNK: &str = "onboarded RTX routed-expert scratch";
        let owner = |report: &PlanReport, device: &str, group: &str| -> u64 {
            let layout = report.memory_layout.as_ref().expect("memory_layout");
            let device = layout.devices.iter().find(|d| d.name() == device).expect("a device");
            device.items.iter().filter(|item| item.group == group).map(|item| item.bytes).sum()
        };
        let areas = |report: &PlanReport| -> Vec<&'static str> {
            report.unqualified_work_warnings.iter().map(|w| w.area)
                .filter(|area| area.starts_with("fitq2_slot_int8_prefill")).collect()
        };
        let rtx_int8: fitq_prefill::Request = "rtx:int8".parse().unwrap();
        // What a launch resolves to: nothing automatic is left in it.
        let int8 = fitq_prefill::Request::Int8;
        let dense_only = fitq_prefill::Request::of(fitq_prefill::Mode::Int8, fitq_prefill::Mode::Exact);
        for (params, codes, class, layouts) in [
            (flash_params_json(), vec!["fq2p5", "fq3p5"], SlotClass::M, &[(2usize, 0usize), (1, 2)][..]),
            (nano_params_json(), vec!["fq5", "fq5p5"], SlotClass::X, &[(1, 0), (1, 2)]),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let cfg = write_fitq2(dir.path(), &params, &Fitq2FixtureOpts { routed_codes: codes, ..Default::default() });
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
            let moe = cfg.moe_blocks().len();
            for &(gpus, sparks) in layouts {
                let label = format!("class {class:?}, {gpus} RTX + {sparks} Sparks");
                let cat = Fitq2Catalog::open(&cfg, &view, gpus).unwrap();
                assert_eq!(cat.routed, slots(class), "{label}");
                let bank = tempfile::tempdir().unwrap();
                let manifest = write_synthetic_nemochonk_fitq2_program_bank(bank.path(), &cfg, &cat,
                    &Fitq2BankFixtureOpts {
                        rtx_worlds: vec![gpus],
                        spark_worlds: if sparks > 0 { vec![sparks] } else { Vec::new() },
                        ..Default::default()
                    });
                let resolve = |request, rows| cat.resolve_prefill(&cfg, request, Some(&manifest), gpus, sparks, rows,
                    fitq_decode::Decode::EXACT);
                let plan = |request: fitq_prefill::Request| {
                    let mut opts = plan_options(gpus, sparks, 16, 64);
                    opts.vision = MediaMode::Off;
                    opts.fitq_decode = fitq_decode::Request::EXACT;
                    opts.fitq_prefill = request;
                    let layout = opts.layout.as_mut().unwrap();
                    layout.spark_rank_bytes = vec![115u64 << 30; sparks];
                    layout.native_mtp_layers = 3;
                    layout.prefill_rows = 2752;
                    layout.decode_graphs = false;
                    layout.host_cache_bytes = Some(0);
                    layout.workspace_manifest = Some(manifest.clone());
                    layout.fitq_decode = fitq_decode::Request::EXACT;
                    layout.fitq_prefill = request;
                    input.plan(&opts).unwrap()
                };

                // Without routed A8 programs, only the dense core selects INT8.
                assert_eq!(resolve(fitq_prefill::Request::Auto, 2752).unwrap(), dense_only, "{label}");
                let none = resolve(rtx_int8, 2752).unwrap_err().to_string();
                assert!(none.contains("the FITQ 2.0 slot package this layout runs has none"), "{label}: {none}");
                let before = plan(fitq_prefill::Request::Auto);
                assert!(before.executable(), "{label}: {:?}", before.hints);
                assert!(areas(&before).is_empty(), "{label}");

                add_synthetic_nemochonk_fitq2_a8_prefill_exports(bank.path(), &cfg, &cat);
                for request in [fitq_prefill::Request::Auto, fitq_prefill::Request::Int8, rtx_int8] {
                    assert_eq!(resolve(request, 2752).unwrap(), int8, "{label} {request}");
                }
                assert_eq!(resolve(fitq_prefill::Request::Exact, 2752).unwrap(), fitq_prefill::Request::Exact, "{label}");
                // A launch of decode rows only binds no prefill program.
                assert_eq!(resolve(fitq_prefill::Request::Auto, 64).unwrap(), dense_only, "{label}");
                assert_eq!(resolve("core:int8".parse().unwrap(), 2752).unwrap(), int8);
                assert_eq!(resolve(dense_only, 2752).unwrap(), dense_only);

                let (automatic, exact) = (plan(fitq_prefill::Request::Auto), plan(fitq_prefill::Request::Exact));
                for report in [&automatic, &exact] {
                    assert!(report.executable(), "{label}: {:?}", report.hints);
                }
                assert_eq!(plan(rtx_int8).memory_layout, automatic.memory_layout, "{label}");
                let routed_only = fitq_prefill::Request::of(fitq_prefill::Mode::Exact, fitq_prefill::Mode::Int8);
                assert_eq!(resolve(routed_only, 2752).unwrap(), routed_only);
                let routed = plan(routed_only);
                assert!(routed.executable(), "{label}: {:?}", routed.hints);
                for card in 0..gpus {
                    let card = format!("rtx{card}");
                    let body = "dense EXL3/FITQ core projection scratch";
                    let exact_bytes = owner(&exact, &card, body);
                    let automatic_bytes = owner(&automatic, &card, body);
                    assert_eq!(owner(&routed, &card, body), exact_bytes, "{label} {card}");
                    assert!(automatic_bytes > 0 && automatic_bytes < exact_bytes, "{label} {card}");
                }
                let onboarded = automatic.onboard_layers.expect("solved onboard_layers");
                let installed = |request| workspace::rtx_exl3_workspace_from_fitq2_if_installed(&cfg, Exl3Codebook::FitqF32,
                    cat.routed_manifest.decoder_tiers(), gpus, 2752, request, fitq_decode::Decode::EXACT,
                    Some(cat.a8_block), Some(&manifest)).unwrap().expect("installed card layout").scratch;
                assert!(installed(int8) < installed(fitq_prefill::Request::Exact), "{label}");
                if onboarded > 0 && exact.onboard_layers == Some(onboarded) {
                    for card in 0..gpus {
                        let card = format!("rtx{card}");
                        assert_eq!(owner(&automatic, &card, TRUNK), installed(int8), "{label}: {card}");
                        assert_eq!(owner(&exact, &card, TRUNK), installed(fitq_prefill::Request::Exact), "{label}: {card}");
                    }
                }

                // One warning for each place the experts prefill, and none at 16 bits.
                let mut wanted = Vec::new();
                if onboarded > 0 {
                    wanted.push("fitq2_slot_int8_prefill_rtx");
                }
                if sparks > 0 && onboarded < moe {
                    wanted.push("fitq2_slot_int8_prefill_sparks");
                }
                assert!(!wanted.is_empty(), "{label}");
                assert_eq!(areas(&automatic), wanted, "{label}");
                assert!(areas(&exact).is_empty(), "{label}");
                let warning = automatic.unqualified_work_warnings.iter().find(|w| w.area == wanted[0]).unwrap();
                assert!(warning.cell.contains("exl3-prefill=int8"), "{}", warning.cell);

                // The bank holds the programs this launch binds, in the cards' layout and in each Spark's.
                let request = |fitq_prefill| Fitq2ProgramBankRequest {
                    manifest_path: &manifest, rtx_gpus: gpus, sparks, onboard_layers: onboarded, mtp: true,
                    decode_rows: 64, prefill_rows: 2752, prefill_waves: 3, fitq_prefill,
                    fitq_decode: fitq_decode::Decode::EXACT,
                };
                for fitq_prefill in [int8, fitq_prefill::Request::Exact] {
                    let report = verify_fitq2_program_bank(&cfg, &cat, &request(fitq_prefill))
                        .unwrap_or_else(|e| panic!("{label} {fitq_prefill}: {e:#}"));
                    assert_eq!(report.spark_bank_verified_locally, sparks > 0, "{label}");
                }

                // Dropping dense A8 metadata must leave a complete routed A8 bank usable.
                let original = std::fs::read(&manifest).unwrap();
                let mut missing: Value = serde_json::from_slice(&original).unwrap();
                for row in missing["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap() {
                    row.as_object_mut().unwrap().remove("a8_program");
                }
                std::fs::write(&manifest, serde_json::to_vec(&missing).unwrap()).unwrap();
                for policy in [fitq_prefill::Request::Auto, int8, dense_only] {
                    let err = verify_fitq2_program_bank(&cfg, &cat, &request(policy)).unwrap_err();
                    assert!(format!("{err:#}").contains("missing NemoChonk dense INT8 prefill"), "{label} {policy}: {err:#}");
                }
                for policy in [routed_only, fitq_prefill::Request::Exact] {
                    verify_fitq2_program_bank(&cfg, &cat, &request(policy))
                        .unwrap_or_else(|e| panic!("{label} {policy}: {e:#}"));
                }
                std::fs::write(&manifest, original).unwrap();

                // Half a bank is refused, for `auto` too: it would prefill in 16 bits unnoticed.
                let family = crate::plan::families::nemochonk::exl3_package_family(&cfg).unwrap();
                let package = bank.path().join("share/exl3").join(Exl3Codebook::FitqF32.package_name(family, class.menu()));
                let gone = if sparks > 0 { format!("tp{sparks}-rank{}/m2752-a8", sparks - 1) } else { format!("rtx-tp{gpus}/m2752-a8") };
                std::fs::remove_dir_all(package.join(&gone)).unwrap();
                let half = resolve(fitq_prefill::Request::Auto, 2752).unwrap_err().to_string();
                assert!(half.contains("m2752-a8"), "{label}: {half}");
                assert_eq!(resolve(fitq_prefill::Request::Exact, 2752).unwrap(), fitq_prefill::Request::Exact, "{label}");
            }
        }
    }

    /// `auto` keeps the experts at 16 bits where the checkpoint's activation block has no INT8 decode.
    #[test]
    fn nemochonk_fitq2_auto_decode_checkpoint_fallbacks() {
        use cuteafd_loader_placement::plan::fitq_decode::Request;
        for (codes, block, expected) in [
            (vec!["fq2p5", "fq3p5"], None, "int8"),
            (vec!["fq2p5", "fq3p5"], Some(None), "exact"),
            (vec!["fq2p5", "fq3p5"], Some(Some(64)), "exact"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let cfg = write_fitq2(dir.path(), &nano_params_json(), &Fitq2FixtureOpts {
                routed_codes: codes, a8_block_size: block, ..Default::default()
            });
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let cat = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
            let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
            let bank = tempfile::tempdir().unwrap();
            let path = write_synthetic_nemochonk_fitq2_program_bank(bank.path(), &cfg, &cat,
                &Fitq2BankFixtureOpts { rtx_worlds: vec![1], spark_worlds: vec![2], ..Default::default() });
            augment_dense_a8(&path, &cfg, &[1]);
            add_synthetic_nemochonk_fitq2_a8_decode_exports(bank.path(), &cfg, &cat);
            let decision = cat.resolve_decode(&cfg, &input, Request::AUTO, Some(&path), 1, 2, 64, false).unwrap();
            assert_eq!(decision.decode.to_string(), expected);
        }
    }

    #[test]
    fn nemochonk_fitq2_dense_core_int8_decode_bank_signs_and_scratch_parity() {
        use crate::families::nemochonk::fitq2::{
            check_stack_signs, gdp_stack_key, verify_fitq2_program_bank, Fitq2ProgramBankRequest,
        };
        use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill};

        let core_int8 = "core:int8".parse::<fitq_decode::Request>().unwrap().opt_in();

        // 1. `gdp_stack_key` & `check_stack_signs` across Nano/Flash x TP1/TP2 x fq6/plain8.
        let nano_cfg = NemoChonkConfig::from_params(&nano_params_json()).unwrap();
        let flash_cfg = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
        for (label, cfg, tp1_widths, tp2_widths, k) in [
            ("Nano", &nano_cfg, [3072usize, 9216, 4608, 1536], [1536, 4608, 2304, 768], 3072usize),
            ("Flash", &flash_cfg, [5120, 15360, 7680, 2560], [2560, 7680, 3840, 1280], 5632),
        ] {
            for (bits, book) in [(6usize, "fitq_q4k6"), (8, "fitq_plain8")] {
                let k1 = gdp_stack_key(cfg, 1, bits, book).unwrap();
                assert_eq!((k1.input(), k1.widths(), k1.codebook()), (k, &tp1_widths[..], book), "{label} TP1");
                let k2 = gdp_stack_key(cfg, 2, bits, book).unwrap();
                assert_eq!((k2.input(), k2.widths(), k2.codebook()), (k, &tp2_widths[..], book), "{label} TP2");
            }
        }

        // 2. `trellis_scratch_bytes` exact parity across Nano/Flash x TP1/TP2.
        for (label, params) in [("Nano", nano_params_json()), ("Flash", flash_params_json())] {
            let dir = tempfile::tempdir().unwrap();
            let cfg = write_fitq2(
                dir.path(),
                &params,
                &Fitq2FixtureOpts {
                    core_code: "fq6",
                    include_mtp: true,
                    ..Default::default()
                },
            );
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let cat = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
            check_stack_signs(&cfg, &cat.core_sign_in, |stem| cat.core_projections.get(stem).map(|p| p.bits)).unwrap();

            // Mutating any GDP leaf sign_in fails closed.
            let mut bad_signs = cat.core_sign_in.clone();
            let first_gdp = cfg
                .blocks
                .iter()
                .find(|b| matches!(b.mixer, crate::families::nemochonk::config::BlockMixer::Gdp))
                .unwrap()
                .mixer_sublayer;
            bad_signs.insert(
                format!("layers.{first_gdp}.attention.wo_gate"),
                "divergent_sign".into(),
            );
            assert!(check_stack_signs(&cfg, &bad_signs, |stem| cat.core_projections.get(stem).map(|p| p.bits)).is_err(), "{label}: split sign_in must fail");

            for ranks in [1usize, 2] {
                let compact = crate::families::nemochonk::fitq2::core_projections(&cfg, &view, true, ranks).unwrap();
                for rank in 0..ranks {
                    // At PREFILL_ROWS=4096, `partial` dominates `a8_decode` and `4096*max_n > 64*stack_n`,
                    // so trunk `body` scratch overhead is strictly 0 bytes!
                    let exact_4096 = workspace::trellis_scratch_bytes(
                        &cfg, &compact, rank, ranks, 4096, 64, false, false).unwrap();
                    let a8_4096 = workspace::trellis_scratch_bytes(
                        &cfg, &compact, rank, ranks, 4096, 64, true, false).unwrap();
                    assert_eq!(a8_4096.body, exact_4096.body, "{label} TP{ranks} r{rank}: 4096 body overhead must be 0");
                    assert_eq!(a8_4096.head, exact_4096.head, "{label} TP{ranks} r{rank}: head unchanged");

                    // At small trunk_rows=64, stacked GDP accumulator + a8_decode widens `body`.
                    let exact_64 = workspace::trellis_scratch_bytes(
                        &cfg, &compact, rank, ranks, 64, 64, false, false).unwrap();
                    let a8_64 = workspace::trellis_scratch_bytes(
                        &cfg, &compact, rank, ranks, 64, 64, true, false).unwrap();
                    assert!(a8_64.body > exact_64.body, "{label} TP{ranks} r{rank}: 64-row slot must cover stack");

                    // DECODE_ROWS=128 clamps stack_rows to 64 (2 stripes reuse 64-row scratch).
                    let a8_128 = workspace::trellis_scratch_bytes(
                        &cfg, &compact, rank, ranks, 4096, 128, true, false).unwrap();
                    assert_eq!(a8_128.body, exact_4096.body, "{label} TP{ranks} r{rank}: 128-row body overhead must be 0");
                }
            }
        }

        // 3. End-to-end `verify_fitq2_program_bank` + `PlanInput::plan()` for `core:int8` (1x RTX,
        //    2x RTX, 1x RTX + 2 Sparks, DECODE_ROWS=64 & 128) and `int8` (1x/2x RTX, 0 Sparks, 64 & 128).
        let snap_dir = tempfile::tempdir().unwrap();
        let cfg = write_fitq2(
            snap_dir.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts {
                core_code: "fq6",
                routed_codes: vec!["fq2p5", "fq3p5"],
                include_mtp: true,
                ..Default::default()
            },
        );
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original).unwrap();
        let cat = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
        let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
        let moe_layers = cfg.moe_blocks().len();

        let bank_dir = tempfile::tempdir().unwrap();
        let manifest = write_synthetic_nemochonk_fitq2_program_bank(
            bank_dir.path(),
            &cfg,
            &cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1, 2],
                spark_worlds: vec![2],
                include_mtp: true,
                ..Default::default()
            },
        );
        // Without dense a8_decode exports, `core:int8` must fail closed while `exact` passes.
        let req_missing = Fitq2ProgramBankRequest {
            manifest_path: &manifest,
            rtx_gpus: 1,
            sparks: 0,
            onboard_layers: moe_layers,
            mtp: true,
            decode_rows: 64,
            prefill_rows: 4096,
            prefill_waves: 1,
            fitq_prefill: fitq_prefill::Request::Auto,
            fitq_decode: core_int8,
        };
        assert!(verify_fitq2_program_bank(&cfg, &cat, &req_missing).is_err());

        // Augment with dense a8_decode + GDP stacks (exact-row only in Part 1).
        augment_dense_a8(&manifest, &cfg, &[1, 2]);

        let make_plan_opts = |rtx: usize, sparks: usize, decode_rows: usize, decode: fitq_decode::Decode| {
            let conc = if decode_rows > 64 { 32 } else { 16 };
            let mut opts = plan_options(rtx, sparks, conc, decode_rows as u32);
            opts.vision = MediaMode::Off;
            opts.fitq_decode = decode.into();
            let layout = opts.layout.as_mut().unwrap();
            layout.spark_rank_bytes = vec![115u64 << 30; sparks];
            layout.native_mtp_layers = 3;
            layout.decode_graphs = false;
            layout.host_cache_bytes = Some(0);
            layout.workspace_manifest = Some(manifest.clone());
            layout.fitq_decode = decode.into();
            opts
        };

        for (label, rtx, sparks, decode_rows, decode) in [
            ("core:int8 1x RTX 64", 1usize, 0usize, 64usize, core_int8),
            ("core:int8 2x RTX 64", 2, 0, 64, core_int8),
            ("core:int8 1x RTX 128", 1, 0, 128, core_int8),
            ("core:int8 2x RTX 128", 2, 0, 128, core_int8),
            ("core:int8 1x RTX + 2 Sparks 64", 1, 2, 64, core_int8),
            ("core:int8 1x RTX + 2 Sparks 128", 1, 2, 128, core_int8),
        ] {
            let onboard = if sparks == 0 { moe_layers } else { 0 };
            let report = verify_fitq2_program_bank(
                &cfg,
                &cat,
                &Fitq2ProgramBankRequest {
                    manifest_path: &manifest,
                    rtx_gpus: rtx,
                    sparks,
                    onboard_layers: onboard,
                    mtp: true,
                    decode_rows,
                    prefill_rows: 4096,
                    prefill_waves: 1,
                    fitq_prefill: fitq_prefill::Request::Auto,
                    fitq_decode: decode,
                },
            )
            .unwrap_or_else(|e| panic!("{label}: bank verification failed: {e:#}"));
            assert!(report.dense_programs_verified > 0, "{label}");
            let plan = input
                .plan(&make_plan_opts(rtx, sparks, decode_rows, decode))
                .unwrap();
            assert!(plan.executable(), "{label}: hints={:?}", plan.hints);
        }

        // Missing a GDP stack is a partial build. Refuse auto and keep exact usable.
        let mut partial: Value = serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
        partial["families"]["dense_trellis_k6"]["a8_decode_stacks"] = json!([]);
        let partial_path = manifest.with_file_name("missing-stacks.json");
        std::fs::write(&partial_path, serde_json::to_vec(&partial).unwrap()).unwrap();
        let mut opts = make_plan_opts(1, 0, 64, fitq_decode::Decode::EXACT);
        opts.layout.as_mut().unwrap().workspace_manifest = Some(partial_path);
        assert!(input.plan(&opts).unwrap().executable());
        opts.fitq_decode = fitq_decode::Request::AUTO;
        opts.layout.as_mut().unwrap().fitq_decode = fitq_decode::Request::AUTO;
        let refused = input.plan(&opts).unwrap();
        assert!(!refused.executable());
        assert!(refused.hints.iter().any(|h| h.what.contains("stacked GDP")), "{:?}", refused.hints);

        // A GDP stack without individual INT8 row policies is partial too.
        let mut lone: Value = serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
        for row in lone["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap() {
            let row = row.as_object_mut().unwrap();
            row.remove("a8_decode_input");
            row.remove("a8_decode_program");
        }
        let lone_path = manifest.with_file_name("stack-only.json");
        std::fs::write(&lone_path, lone.to_string()).unwrap();
        opts.layout.as_mut().unwrap().workspace_manifest = Some(lone_path);
        let refused = input.plan(&opts).unwrap();
        assert!(!refused.executable(), "auto must detect a lone GDP stack");
        assert!(refused.hints.iter().any(|h| h.what.contains("program bank unavailable")), "{:?}", refused.hints);

        // 4. Placement plan byte-charging parity (`placement/families/nemochonk.rs` target & MTP):
        //    compare exact planned `rtx0` bytes for `EXL3_DECODE=core:int8` vs `EXL3_DECODE=exact`
        //    with small `PREFILL_ROWS=64` (where target INT8 scratch exceeds 64-row prefill scratch)
        //    and with MTP enabled at `DECODE_ROWS=64` (where drafter INT8 scratch widens MTP's route arena).
        let rtx0_owner_bytes = |report: &cuteafd_loader_plan::plan::PlanReport, group: &str| -> u64 {
            let mem = report.memory_layout.as_ref().expect("memory_layout");
            let rtx0 = mem
                .devices
                .iter()
                .find(|d| d.name() == "rtx0" || d.name().starts_with("rtx"))
                .expect("rtx0 device");
            rtx0.items
                .iter()
                .filter(|item| item.group == group)
                .map(|item| item.bytes)
                .sum()
        };
        const BODY_GROUP: &str = "dense EXL3/FITQ core projection scratch";
        const MTP_GROUP: &str = "MTP dense EXL3/FITQ core projection scratch";

        // 4a. Flash (`fq6`), 1x RTX + 2 Sparks: small PREFILL_ROWS=64 + MTP (`DECODE_ROWS=64`)
        //     must charge BOTH the ~14 MiB target body scratch delta AND the ~21 MiB drafter delta;
        //     with A8 prefill the 16-bit partials stay decode-sized even at PREFILL_ROWS=2752.
        let flash_dir = tempfile::tempdir().unwrap();
        let flash_cfg = write_fitq2(
            flash_dir.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts {
                core_code: "fq6",
                routed_codes: vec!["fq2p5", "fq3p5"],
                include_mtp: true,
                ..Default::default()
            },
        );
        let flash_view = CheckpointView::select(flash_dir.path(), CoreView::Original).unwrap();
        let flash_cat = Fitq2Catalog::open(&flash_cfg, &flash_view, 1).unwrap();
        let flash_compact =
            crate::families::nemochonk::fitq2::core_projections(&flash_cfg, &flash_view, true, 1)
                .unwrap();
        let flash_input = PlanInput::open_view_with_families(&flash_view, crate::FAMILIES).unwrap();
        let flash_bank_dir = tempfile::tempdir().unwrap();
        let flash_manifest = write_synthetic_nemochonk_fitq2_program_bank(
            flash_bank_dir.path(),
            &flash_cfg,
            &flash_cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1],
                spark_worlds: vec![2],
                include_mtp: true,
                ..Default::default()
            },
        );
        augment_dense_a8(&flash_manifest, &flash_cfg, &[1]);

        for prefill_rows in [64u64, 2752u64] {
            let make_flash_opts = |decode: fitq_decode::Decode| {
                let mut opts = plan_options(1, 2, 16, 64);
                opts.vision = MediaMode::Off;
                opts.fitq_decode = decode.into();
                let layout = opts.layout.as_mut().unwrap();
                layout.spark_rank_bytes = vec![115u64 << 30; 2];
                layout.native_mtp_layers = 3;
                layout.prefill_rows = prefill_rows;
                layout.decode_graphs = false;
                layout.host_cache_bytes = Some(0);
                layout.workspace_manifest = Some(flash_manifest.clone());
                layout.fitq_decode = decode.into();
                opts
            };
            let plan_exact = flash_input.plan(&make_flash_opts(fitq_decode::Decode::EXACT)).unwrap();
            let plan_int8 = flash_input.plan(&make_flash_opts(core_int8)).unwrap();
            assert!(plan_exact.executable(), "Flash exact prefill={prefill_rows}: {:?}", plan_exact.hints);
            assert!(plan_int8.executable(), "Flash core:int8 prefill={prefill_rows}: {:?}", plan_int8.hints);

            let mut auto = make_flash_opts(fitq_decode::Decode::EXACT);
            auto.fitq_decode = fitq_decode::Request::AUTO;
            auto.layout.as_mut().unwrap().fitq_decode = fitq_decode::Request::AUTO;
            let automatic = flash_input.plan(&auto).unwrap();
            assert!(automatic.executable(), "{:?}", automatic.hints);
            assert_eq!(automatic.exl3_decode.as_ref().unwrap().decode, core_int8);
            assert_eq!(automatic.memory_layout, plan_int8.memory_layout);

            let want_exact = workspace::trellis_scratch_bytes(
                &flash_cfg, &flash_compact, 0, 1, prefill_rows as usize, 64, false, true)
            .unwrap();
            let want_int8 = workspace::trellis_scratch_bytes(
                &flash_cfg, &flash_compact, 0, 1, prefill_rows as usize, 64, true, true)
            .unwrap();

            let exact_body = rtx0_owner_bytes(&plan_exact, BODY_GROUP);
            let int8_body = rtx0_owner_bytes(&plan_int8, BODY_GROUP);
            let exact_mtp = rtx0_owner_bytes(&plan_exact, MTP_GROUP);
            let int8_mtp = rtx0_owner_bytes(&plan_int8, MTP_GROUP);

            assert_eq!(exact_body, want_exact.body, "Flash exact body prefill={prefill_rows}");
            assert_eq!(int8_body, want_int8.body, "Flash core:int8 body prefill={prefill_rows}");
            assert_eq!(exact_mtp, want_exact.mtp, "Flash exact mtp prefill={prefill_rows}");
            assert_eq!(int8_mtp, want_int8.mtp, "Flash core:int8 mtp prefill={prefill_rows}");

            let delta_body = int8_body.checked_sub(exact_body).expect("target INT8 delta");
            if prefill_rows == 64 {
                assert!(delta_body >= 13 * 1024 * 1024, "Flash 64-row target INT8 delta: {delta_body} B");
            } else {
                // Wide prefill covers the stacked accumulator, but the decode scratch still grows the route arena.
                assert!(delta_body > 0, "Flash A8 decode scratch must be charged at {prefill_rows} rows");
                for (decode, actual) in [(false, exact_body), (true, int8_body)] {
                    let exact_prefill = workspace::trellis_scratch_bytes(
                        &flash_cfg, &flash_compact, 0, 1, prefill_rows as usize, 64, decode, false,
                    ).unwrap();
                    assert!(actual < exact_prefill.body, "Flash dense prefill scratch, A8 decode={decode}");
                }
            }
            let delta_mtp = int8_mtp.checked_sub(exact_mtp).expect("drafter INT8 delta");
            assert!(
                delta_mtp >= 20 * 1024 * 1024,
                "Flash drafter DECODE_ROWS=64 INT8 scratch delta should be ~21 MiB, got {delta_mtp} B"
            );
        }

        // 4b. Nano (`fq6`), 1x RTX (0 Sparks), small PREFILL_ROWS=64 + MTP (`DECODE_ROWS=64`):
        //     both target body and drafter MTP scratch strictly increase under `core:int8`.
        let nano_compact =
            crate::families::nemochonk::fitq2::core_projections(&cfg, &view, true, 1).unwrap();
        let make_nano_64 = |decode: fitq_decode::Decode| {
            let mut opts = make_plan_opts(1, 0, 64, decode);
            let layout = opts.layout.as_mut().unwrap();
            layout.prefill_rows = 64;
            layout.prefill_waves = 1;
            opts
        };
        let nano_exact = input.plan(&make_nano_64(fitq_decode::Decode::EXACT)).unwrap();
        let nano_int8 = input.plan(&make_nano_64(core_int8)).unwrap();
        assert!(nano_exact.executable(), "Nano exact prefill=64: {:?}", nano_exact.hints);
        assert!(nano_int8.executable(), "Nano core:int8 prefill=64: {:?}", nano_int8.hints);
        let want_nano_exact =
            workspace::trellis_scratch_bytes(&cfg, &nano_compact, 0, 1, 64, 64, false, true)
                .unwrap();
        let want_nano_int8 =
            workspace::trellis_scratch_bytes(&cfg, &nano_compact, 0, 1, 64, 64, true, true)
                .unwrap();
        assert_eq!(rtx0_owner_bytes(&nano_exact, BODY_GROUP), want_nano_exact.body);
        assert_eq!(rtx0_owner_bytes(&nano_int8, BODY_GROUP), want_nano_int8.body);
        assert!(rtx0_owner_bytes(&nano_int8, BODY_GROUP) > rtx0_owner_bytes(&nano_exact, BODY_GROUP));
        assert_eq!(rtx0_owner_bytes(&nano_exact, MTP_GROUP), want_nano_exact.mtp);
        assert_eq!(rtx0_owner_bytes(&nano_int8, MTP_GROUP), want_nano_int8.mtp);
        assert!(rtx0_owner_bytes(&nano_int8, MTP_GROUP) > rtx0_owner_bytes(&nano_exact, MTP_GROUP));
    }

    #[test]
    fn nemochonk_fitq2_automatic_pool_with_sampled_card_memory_does_not_double_count() {
        use cuteafd_loader_plan::plan::card_memory::CardMemorySamples;
        const OCCUPIED: u64 = 680_787_968;
        let flash_dir = tempfile::tempdir().unwrap();
        let flash_cfg = write_fitq2(
            flash_dir.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts {
                core_code: "fq6",
                routed_codes: vec!["fq2p5", "fq3p5"],
                include_mtp: true,
                ..Default::default()
            },
        );
        let flash_view = CheckpointView::select(flash_dir.path(), CoreView::Original).unwrap();
        let flash_cat = Fitq2Catalog::open(&flash_cfg, &flash_view, 1).unwrap();
        let flash_input = PlanInput::open_view_with_families(&flash_view, crate::FAMILIES).unwrap();
        let bank_dir = tempfile::tempdir().unwrap();
        let manifest = write_synthetic_nemochonk_fitq2_program_bank(
            bank_dir.path(),
            &flash_cfg,
            &flash_cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1],
                spark_worlds: vec![2],
                include_mtp: true,
                ..Default::default()
            },
        );
        let mut opts = plan_options(1, 2, 16, 64);
        opts.vision = MediaMode::Off;
        let layout = opts.layout.as_mut().unwrap();
        layout.pool_tokens = None;
        layout.spark_rank_bytes = vec![115u64 << 30; 2];
        layout.native_mtp_layers = 3;
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.workspace_manifest = Some(manifest);
        let total = layout.rtx_bytes[0];
        let log = format!(
            "runtime inventory device=0 family=\"nemochonk\" total_bytes={total} free_bytes={} context_bytes={OCCUPIED} sms=188 phase=PreWeight\n",
            total - OCCUPIED
        );
        layout.card_memory_samples = Some(CardMemorySamples::parse_log("nemochonk-fitq2.log", &log).unwrap());
        let report = flash_input.plan(&opts).unwrap();
        assert!(report.fits && report.placement_supported, "nemochonk fitq2: {:?}", report.hints);
        let mem = report.memory_layout.as_ref().expect("memory_layout");
        assert!(mem.pool_tokens > 0);
        for dev in mem.devices.iter().filter(|d| d.capacity_bytes > 0) {
            assert!(dev.used_bytes() <= dev.capacity_bytes,
                "nemochonk fitq2 {}: used {} > cap {}", dev.name(), dev.used_bytes(), dev.capacity_bytes);
            assert!(dev.items.iter().all(|i| i.group != "pre-weight card occupancy"));
        }
    }
}

#[test]
fn nemochonk_automatic_pool_with_sampled_card_memory_does_not_double_count() {
    use cuteafd_loader_plan::plan::card_memory::CardMemorySamples;
    const OCCUPIED: u64 = 680_787_968;
    let (dir, mut opts) = concurrency_matrix_case();
    let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let layout = opts.layout.as_mut().unwrap();
    layout.pool_tokens = None;
    let totals = layout.rtx_bytes.clone();
    let log: String = totals.iter().enumerate().map(|(d, &total)| format!(
        "runtime inventory device={d} family=\"nemochonk\" total_bytes={total} free_bytes={} context_bytes={OCCUPIED} sms=188 phase=PreWeight\n",
        total - OCCUPIED
    )).collect();
    layout.card_memory_samples = Some(CardMemorySamples::parse_log("nemochonk.log", &log).unwrap());
    let report = input.plan(&opts).unwrap();
    assert!(report.fits && report.placement_supported, "nemochonk: {:?}", report.hints);
    let mem = report.memory_layout.as_ref().expect("memory_layout");
    assert!(mem.pool_tokens > 0);
    for dev in mem.devices.iter().filter(|d| d.capacity_bytes > 0) {
        assert!(dev.used_bytes() <= dev.capacity_bytes,
            "nemochonk {}: used {} > cap {}", dev.name(), dev.used_bytes(), dev.capacity_bytes);
        assert!(dev.items.iter().all(|i| i.group != "pre-weight card occupancy"));
    }
}

/// `#1574` NemoChonk FITQ 2.0 `EXPERT_SWAP_BOUNDARY=off|static|on` end-to-end admission & plan matrix:
/// - Default `off` identity (zero behavior change, zero `expert_swap_boundary` `[UNQUALIFIED_WORK]`).
/// - Ungated `ClampedRelu2` 2-projection (`w1` + `w2`, NO `gate`) exact startup fill sizing on BOTH
///   NemoChonk-Nano (`latent=768, inter=4096`) and NemoChonk-Flash (`latent=1536, inter=7168`),
///   proving it does NOT charge gated 3-projection bytes!
/// - `static` (with MTP) and `on` (with `--mtp 0`) admission on Nano and Flash (`other_bytes == 0`,
///   unified arena sizing, `[UNQUALIFIED_WORK]` with `#1575` on unmeasured cells only, `P == 0` decode-row workspace).
/// - Pass-2 capacity-shrink fallback (`budget_bytes` tight enough to trigger Pass-2 shrink) returns
///   `Ok` falling back cleanly to `pass1` (never blocking startup with a Pass-2 capacity `Err`).
/// - Fail-closed rejection of every unsupported cell: plain MXFP4 (non-FITQ2), paired-ABI FITQ 2.0,
///   TP2 (`rtx=2`), 0 Sparks, `on` + active MTP, `on` + `N64Major`, and `RTX_EXPERT_LAYERS` pinning
///   all routed layers.
#[test]
fn nemochonk_fitq2_expert_swap_boundary_off_static_on_ungated_sizing_and_fail_closed_matrix() {
    use crate::families::nemochonk::{
        fitq2::{self, Fitq2Catalog, Fitq2ProgramBankRequest},
        workspace,
    };
    use crate::placement::families::nemochonk as recipe;
    use crate::plan::families::nemochonk::header_inventory_for;
    use cuteafd_core::expert_cache::{ExpertPrefillOnCard, ExpertSwapBoundary, PlanarProjectionKind};
    use cuteafd_loader_placement::{
        formats::fitq2::ExpertTileOrder,
        placement::{expert_cache::OnlinePullPlanSizing, planner as p, OnboardSetting},
        plan::{
            checkpoint::{CheckpointView, CoreView},
            fitq_decode, fitq_prefill,
        },
    };
    use cuteafd_loader_plan::plan::{MediaMode, PlanInput};
    use sha2::{Digest, Sha256};

    // Repack the actual per-rank staging regions from surviving projections.
    // Keep the compiled tier bindings, headers, guards and full rotation tables.
    let oracle = |plans: &std::collections::BTreeMap<usize, cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging>,
                  removed: &dyn Fn(usize, usize) -> bool| {
        use std::collections::BTreeMap;
        let mut packed = weights::Packed::default();
        let mut wire = BTreeMap::new();
        for (&id, layer) in plans {
            let mut regions = BTreeMap::new();
            for proj in &layer.projections {
                let e = cuteafd_core::tp_units::fitq_ep_global_expert(
                    layer.total_experts, layer.ep_groups, layer.ep_rank, proj.expert,
                ).unwrap();
                let drop = removed(id, e);
                let header = layer.tiers[proj.tier_index].srow_header_bytes;
                for (buffer, bytes, prefix) in [
                    (&proj.tiles_buffer, proj.tiles_bytes, 0),
                    (&proj.srow_buffer, proj.row_scales_bytes, header),
                ] {
                    let (_, payload) = regions.entry(buffer).or_insert((prefix, 0usize));
                    if !drop { *payload += bytes; }
                }
                let payload = proj.tiles_bytes + proj.row_scales_bytes;
                *wire.entry((id, e)).or_insert(0u64) +=
                    (payload + proj.input_signs_bytes + proj.output_signs_bytes) as u64;
            }
            for (name, bytes) in &layer.arena_regions {
                packed.push(regions.get(name).map_or(*bytes, |&(hdr, size)| hdr + size.max(16)) as u64);
            }
        }
        (packed, wire)
    };
    let check_rank = |plans: &std::collections::BTreeMap<usize, cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging>,
                      proposal: &recipe::spark_pool::Proposal, rank: usize,
                      fill: &cuteafd_core::expert_cache::StartupFillPlan| {
        let (packed, images) = oracle(plans, &|id, e| proposal.card_only.contains(&(id, e)));
        let wire = fill.layers.iter().filter(|l| !l.pinned_whole)
            .flat_map(|l| l.resident_experts.iter().map(move |&e| (l.layer_id, e)))
            .map(|key| images[&key]).max().unwrap();
        let priced = &proposal.ranks[rank];
        let bytes = packed.bytes();
        assert_eq!(priced.logical_bytes, bytes);
        assert_eq!(priced.writeback.as_ref().map(|w| (w.images, w.stride, w.repack_bytes)),
                   (!proposal.card_only.is_empty()).then(|| (1, wire.next_multiple_of(4096), wire.next_multiple_of(4096))));
        let backing = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::spark_backing_bytes(bytes).unwrap();
        assert_eq!(priced.backing_bytes, backing);
        assert_eq!(priced.driver_bytes, cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(backing));
    };

    let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    // One routed layer with asymmetric code pairs, TP4 with and without EP.
    {
        use cuteafd_core::expert_cache::{plan_balanced_static_startup_fill, StartupFillBudget};
        let dir = tempfile::tempdir().unwrap();
        let mut params = tiny_params_json();
        params["moe"]["expert_latent_dim"] = json!(4096);
        params["moe"]["expert_hidden_dim"] = json!(25088);
        params["moe"]["num_experts"] = json!(16);
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(dir.path(), &params, &Fitq2FixtureOpts {
            routed_codes: vec!["fq1p25", "fq1p75", "fq2"], down_code_shift: 1,
            include_mtp: false, ..Default::default()
        }, &sha);
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let cat = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
        let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
        let inv = header_inventory_for(&cfg, &input, cat.core_mode, false, 1, 8).unwrap();
        let specs = fitq2::startup_fill_specs(&cfg, &view, &Default::default(), 1, 0).unwrap();
        let id = specs[0].layer_id;
        let ranking = [(id, vec![1, 0, 3, 6, 2, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15])].into();
        let fill = |count: usize| plan_balanced_static_startup_fill(&specs, &StartupFillBudget {
            boundary: ExpertSwapBoundary::Static, cache_bytes: if count == 0 { 1 } else { 1 << 30 },
            per_layer_local_cap: count.max(1), arena_alignment_bytes: 256, exec_workspace_bytes: 0,
            decode_lanes: 1, split_work_bytes: 0,
        }, Some(&ranking)).unwrap();
        let pool = recipe::spark_pool::SparkPool::complete(&view, ExpertTileOrder::InputMajor, &cfg, &inv, 0, &fill(4), &specs, Some(&ranking)).unwrap();
        let complete = pool.propose(&[u64::MAX; 8]).unwrap();
        let mut caps = [u64::MAX; 8];
        caps[0] = complete.ranks[0].backing_bytes - 1;
        assert!(pool.propose(&caps).unwrap_err().to_string().contains("EP > 1"));

        // Even one candidate can reduce the arena cap. Repack and landing
        // count against total RAM separately.
        let inv = header_inventory_for(&cfg, &input, cat.core_mode, false, 1, 4).unwrap();
        let pool = recipe::spark_pool::SparkPool::complete(&view, ExpertTileOrder::InputMajor, &cfg, &inv, 0, &fill(1), &specs, Some(&ranking)).unwrap();
        let plans = fitq2::plan_trunk_routed_staging(
            &cfg, &cat, &view, 4, 0, true, ExpertTileOrder::InputMajor,
        ).unwrap();
        let full = pool.propose(&[u64::MAX; 4]).unwrap().ranks[0].backing_bytes;
        let tight = pool.propose(&[full - 1; 4]).unwrap();
        assert_eq!(tight.card_only, [(id, 1)].into());
        check_rank(&plans, &tight, 0, &fill(1));
        let only = recipe::spark_pool::SparkPool::complete(&view, ExpertTileOrder::InputMajor,
            &cfg, &inv, 0, &fill(0), &specs, Some(&ranking)).unwrap();
        let all = only.propose(&[full; 4]).unwrap();
        assert_eq!(only.complete_backing(&all, &fill(0)).unwrap(),
            cuteafd_loader_placement::placement::expert_cache::handoff::Backing::SparkOnly);
        let mut wrong = all.clone();
        wrong.ranks[2].planes.pop_first().unwrap();
        assert!(only.complete_backing(&wrong, &fill(0)).is_err());
        let mut wrong = all.clone();
        let plane = wrong.ranks[2].planes.values_mut().next().unwrap();
        plane.overlap = plane.resident + 1;
        assert!(only.complete_backing(&wrong, &fill(0)).is_err());
        let mut wrong = all;
        wrong.ranks[2].writeback = Some(tight.ranks[2].writeback.clone().unwrap());
        assert!(only.complete_backing(&wrong, &fill(0)).is_err());
        // Rebuild the push region list independently from complete mount projections.
        // The dropped expert leaves holes in metadata only, never in either payload.
        let source = &plans[&id];
        let physical = pool.physical(&tight, 0).unwrap();
        let mut descriptors = source.descriptor_map.clone();
        let mut regions = source.arena_regions.clone();
        for removed in source.projections.iter().filter(|p| p.expert == 1) {
            for (name, bytes) in [
                (&removed.tiles_buffer, removed.tiles_bytes),
                (&removed.srow_buffer, removed.row_scales_bytes),
            ] {
                let region = regions.iter_mut().find(|(n, _)| n == name).unwrap();
                region.1 -= bytes;
            }
            let row = removed.kind.slot() * source.experts;
            descriptors[row + 1] = -1;
            for later in source.projections.iter().filter(|p| {
                p.kind == removed.kind && p.tier_index == removed.tier_index && p.tier_slot > removed.tier_slot
            }) {
                descriptors[row + later.expert] -= 1;
            }
        }
        let push = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
            "push", regions.into_iter().map(|(name, bytes)| (format!("{}.{name}", source.layer_prefix), bytes)),
        ).unwrap();
        assert_eq!(physical.len(), 4);
        for (rank, layout) in physical.iter().enumerate() {
            assert_eq!(layout.resident.arena().views(), push.views());
            assert_eq!(layout.resident.arena().bytes(), push.bytes());
            assert_eq!(layout.resident.layers()[&id].descriptor_map(), descriptors);
            assert_eq!(layout.resident.layers()[&id].resident(), [0xfffd]);
            assert_eq!(layout.repack.views().len(), 1);
            assert_eq!(layout.repack.view("image.0").unwrap().bytes() as u64, tight.ranks[rank].writeback.as_ref().unwrap().stride);
        }
        // Late failure cannot mutate the original proposal or consume an earlier credit.
        for failure in 0..4 {
            let mut bad = tight.clone();
            let last = &mut bad.ranks[3];
            match failure {
                0 => last.writeback.as_mut().unwrap().repack_bytes -= 1,
                1 => last.writeback.as_mut().unwrap().landing_bytes -= 1,
                2 => last.logical_bytes -= 1,
                _ => last.planes.values_mut().next().unwrap().resident += 1,
            }
            assert!(pool.physical(&bad, 0).is_err());
        }
        let mut foreign = tight.clone();
        foreign.card_only.insert((id, 2));
        assert!(pool.physical(&foreign, 0).is_err());
        assert_eq!(pool.physical(&tight, 0).unwrap(), physical);
        assert!(cuteafd_loader_placement::formats::fitq2::plan_partial_routed_layer_staging(
            &view, &source.layer_prefix, 4, 0, true, false, ExpertTileOrder::InputMajor, &[0],
        ).is_err());
        let minimum = tight.ranks[0].backing_bytes;
        assert!(pool.propose(&[minimum - 1; 4]).unwrap_err().to_string().contains(&format!("at least {minimum}")));

        // No candidate: report the failing rank even when earlier ranks fit.
        let none = recipe::spark_pool::SparkPool::complete(&view, ExpertTileOrder::InputMajor, &cfg, &inv, 0, &fill(0), &specs, Some(&ranking)).unwrap();
        let err = none.propose(&[full, full, full - 1, full]).unwrap_err();
        assert!(err.to_string().contains("Spark rank 2"), "{err:#}");

        // Expert 6 is removed first. Expert 1 is a larger potential victim,
        // even though it retains its Spark duplicate at startup.
        let four = fill(4);
        let pool = recipe::spark_pool::SparkPool::complete(&view, ExpertTileOrder::InputMajor, &cfg, &inv, 0, &four, &specs, Some(&ranking)).unwrap();
        let tight = pool.propose(&[full - 1; 4]).unwrap();
        assert_eq!(tight.card_only, [(id, 6)].into());
        let (_, images) = oracle(&plans, &|_, _| false);
        assert!(images[&(id, 1)] > images[&(id, 6)]);
        check_rank(&plans, &tight, 0, &four);
        let complete = pool.propose(&[full; 4]).unwrap();
        assert!(complete.card_only.is_empty());
        assert!(complete.ranks.iter().all(|rank| rank.writeback.is_none()));

        // Empty every tile and row-scale buffer, retaining guards and the
        // unpadded final scale tail. One removed expert exceeds a slice.
        let pool = recipe::spark_pool::SparkPool::complete(&view, ExpertTileOrder::InputMajor, &cfg, &inv, 0, &fill(16), &specs, Some(&ranking)).unwrap();
        let (empty, _) = oracle(&plans, &|_, _| true);
        let minimum = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::spark_backing_bytes(
            empty.bytes(),
        ).unwrap();
        assert!(pool.propose(&[minimum - 1; 4]).is_err());
        let tight = pool.propose(&[minimum; 4]).unwrap();
        assert_eq!(tight.card_only.len(), 16);
        assert_eq!(tight.ranks[0].backing_bytes, minimum);
        check_rank(&plans, &tight, 0, &fill(16));
        let cold = pool.physical(&tight, 0).unwrap();
        let layer = &cold[0].resident.layers()[&id];
        assert_eq!(layer.resident(), [0]);
        assert!(layer.descriptor_map().iter().all(|&word| word == -1));
        assert_eq!(layer.tiers().len(), source.tiers.len());
        for (t, original) in layer.tiers().iter().zip(&source.tiers) {
            assert_eq!(t.marker, original.marker);
            assert_eq!((t.w13_arena_bytes, t.w2_arena_bytes), (16, 16));
            assert_eq!(t.w13_srow_arena_bytes, original.srow_header_bytes + 16);
            assert_eq!(t.w2_srow_arena_bytes, original.srow_header_bytes + 16);
        }
    }
    let assert_zero_other = |label: &str, report: &cuteafd_loader_plan::plan::PlanReport| {
        let mem = report
            .memory_layout
            .as_ref()
            .unwrap_or_else(|| panic!("{label}: missing memory_layout"));
        for dev in &mem.devices {
            assert!(
                dev.items
                    .iter()
                    .all(|i| !i.group.is_empty() && !i.group.eq_ignore_ascii_case("other")),
                "{label}: device {} has unnamed/other item: {:?}",
                dev.name(),
                dev.items
            );
        }
    };

    // The measured Flash cells plan without the paging warning; no Nano cell has been measured (#1575).
    let assert_swap_warning = |label: &str, report: &cuteafd_loader_plan::plan::PlanReport| {
        let warning = report
            .unqualified_work_warnings
            .iter()
            .find(|w| w.area == "expert_swap_boundary");
        assert_eq!(warning.is_some(), label.starts_with("Nano"), "{label}: {warning:?}");
        assert!(
            warning.is_none_or(|w| w.family == "nemochonk" && w.detail.contains("#1575")),
            "{label}: {warning:?}"
        );
    };

    // Build BOTH Nano (latent=768, inter=4096) and Flash (latent=1536, inter=7168) slot-ABI
    // (`SlotClass::L`: fq1p25/fq1p75/fq2) FITQ 2.0 snapshots and synthetic banks.
    for (label, params, sparks) in [
        ("Nano-FITQ2-Slots", nano_params_json(), 2usize),
        ("Flash-FITQ2-Slots", flash_params_json(), 2usize),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(
            dir.path(),
            &params,
            &Fitq2FixtureOpts {
                core_code: "fq6",
                routed_codes: vec!["fq1p25", "fq1p75", "fq2"],
                include_mtp: true,
                ..Default::default()
            },
            &sha,
        );
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let cat = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
        // `cat.routed` is unconditionally `SlotPrograms` (slot-ABI).
        let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();

        let bank_dir = tempfile::tempdir().unwrap();
        let manifest = write_synthetic_nemochonk_fitq2_program_bank(
            bank_dir.path(),
            &cfg,
            &cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1, 2],
                spark_worlds: vec![sparks],
                include_mtp: true,
                routed_layout: Some("option_c_input_major"),
                ..Default::default()
            },
        );

        // 1. Ungated ClampedRelu2 2-projection exact startup fill & online pull sizing:
        //    every remote layer spec must have `gated == false`, exactly 2 projections (`Up` + `Down`,
        //    NO `Gate`), exact ungated rotation bytes (2*h*2 + 2*i*2 per expert, NOT 3*h*2 + 3*i*2),
        //    and strictly smaller per-expert pull bytes than gated 3-projection!
        let specs = fitq2::startup_fill_specs(&cfg, &view, &std::collections::BTreeSet::new(), 1, 0)
            .unwrap();
        assert_eq!(specs.len(), cfg.moe_blocks().len(), "{label}");
        let h = cfg.moe.expert_latent_dim;
        let i = cfg.moe.expert_hidden_dim;
        let e = cfg.moe.num_experts;
        for spec in &specs {
            assert!(!spec.gated, "{label} layer {} must be ungated", spec.layer_id);
            assert_eq!(
                spec.rotation_bytes,
                (e * (2 * h * 2 + 2 * i * 2)) as u64,
                "{label} layer {} rotation bytes must match 2-proj ungated (up_suh + down_svh + 2*I), not gated 3-proj",
                spec.layer_id
            );
            let e0 = &spec.experts[0];
            assert_eq!(
                e0.projections.len(),
                2,
                "{label} layer {} expert 0 must have exactly 2 projections (no gate)",
                spec.layer_id
            );
            assert!(
                e0.projections.iter().all(|p| p.projection != PlanarProjectionKind::Gate),
                "{label} layer {} must never emit Gate projection",
                spec.layer_id
            );
            // Expert 0 uses fq1p25 (tile_bytes = 40):
            let tile_1 = (h / 16) * (i / 16) * 40;
            let expected_ungated_slots = (2 * tile_1 + (i * 4 + h * 4)) as u64;
            let gated_3proj_slots = (3 * tile_1 + (2 * i * 4 + h * 4)) as u64;
            let actual_e0_slots: u64 = e0.projections.iter().map(|p| p.slot_bytes).sum();
            assert_eq!(
                actual_e0_slots, expected_ungated_slots,
                "{label} layer {} expert 0 slot bytes must match exact 2-proj ungated formula",
                spec.layer_id
            );
            assert!(
                actual_e0_slots * 3 < gated_3proj_slots * 2 + 65_536,
                "{label}: ungated {actual_e0_slots} B must NOT charge gated 3-proj {gated_3proj_slots} B",
            );
        }
        let online_ungated =
            OnlinePullPlanSizing::compute(&view, h, i, e, false, sparks, specs.len()).unwrap();
        let online_gated =
            OnlinePullPlanSizing::compute(&view, h, i, e, true, sparks, specs.len()).unwrap();
        assert!(
            online_ungated.max_expert_pull_bytes < online_gated.max_expert_pull_bytes,
            "{label}: ungated pull bytes {} must be < gated {}",
            online_ungated.max_expert_pull_bytes,
            online_gated.max_expert_pull_bytes
        );
        assert!(
            online_ungated.pull_area_raw_bytes <= online_gated.pull_area_raw_bytes,
            "{label}: ungated pull area {} must not exceed gated {}",
            online_ungated.pull_area_raw_bytes,
            online_gated.pull_area_raw_bytes
        );

        let make_opts = |boundary: ExpertSwapBoundary,
                         rtx: usize,
                         sp: usize,
                         mtp: usize,
                         onboard: OnboardSetting,
                         pool: Option<u64>,
                         manifest_path: &std::path::Path| {
            let mut opts = plan_options(rtx, sp, 16, 64);
            opts.vision = MediaMode::Off;
            let layout = opts.layout.as_mut().unwrap();
            layout.spark_rank_bytes = vec![115u64 << 30; sp];
            layout.native_mtp_layers = mtp;
            layout.decode_graphs = false;
            layout.host_cache_bytes = Some(0);
            layout.pool_tokens = pool;
            layout.onboard = Some(onboard);
            layout.expert_swap_boundary = boundary;
            layout.workspace_manifest = Some(manifest_path.to_path_buf());
            opts
        };

        // 2. Default `off` identity: fits, executable, other_bytes == 0, ZERO expert_swap_boundary warnings!
        let off_report = input
            .plan(&make_opts(
                ExpertSwapBoundary::Off,
                1,
                sparks,
                3,
                OnboardSetting::Layers(0),
                Some(262_144),
                &manifest,
            ))
            .unwrap();
        assert!(
            off_report.fits && off_report.placement_supported && off_report.executable(),
            "{label} off: hints={:?}",
            off_report.hints
        );
        assert_zero_other(&format!("{label} off"), &off_report);
        assert!(
            !off_report
                .unqualified_work_warnings
                .iter()
                .any(|w| w.area == "expert_swap_boundary"),
            "{label} off must emit zero expert_swap_boundary [UNQUALIFIED_WORK] warnings"
        );
        assert!(
            !off_report
                .memory_layout
                .as_ref()
                .unwrap()
                .notes
                .iter()
                .any(|n| n.contains("EXPERT_SWAP_BOUNDARY")),
            "{label} off must emit zero EXPERT_SWAP_BOUNDARY notes"
        );

        // 3. `static` admission (with MTP active & onboard=Layers(0), pool=262_144 so P=0 partial cache runs!):
        //    succeeds (no fallback!), other_bytes == 0, warns unless the cell is measured, and populates partial cache!
        let static_report = input
            .plan(&make_opts(
                ExpertSwapBoundary::Static,
                1,
                sparks,
                3,
                OnboardSetting::Layers(0),
                Some(262_144),
                &manifest,
            ))
            .unwrap();
        assert!(
            static_report.fits && static_report.placement_supported && static_report.executable(),
            "{label} static: hints={:?}",
            static_report.hints
        );
        assert_zero_other(&format!("{label} static"), &static_report);
        let static_notes = &static_report.memory_layout.as_ref().unwrap().notes;
        assert!(
            static_notes
                .iter()
                .any(|n| n.contains("EXPERT_SWAP_BOUNDARY=static:") && !n.contains("fell back")),
            "{label} static must admit partial cache (not fall back): {:?}",
            static_notes
        );
        assert_swap_warning(&format!("{label} static"), &static_report);
        // Verify P == 0 partial cache carries split-work owners on rtx0 (and NO online Spark export owners).
        let static_rtx0 = static_report
            .memory_layout
            .as_ref()
            .unwrap()
            .devices
            .iter()
            .find(|d| d.name() == "rtx0")
            .expect("rtx0");
        assert!(
            static_rtx0
                .items
                .iter()
                .any(|i| i.group == cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
            "{label} static rtx0 missing split work owner: {:?}",
            static_rtx0.items
        );
        for rank in 0..sparks {
            let sp_dev = static_report
                .memory_layout
                .as_ref()
                .unwrap()
                .devices
                .iter()
                .find(|d| d.name() == format!("spark{rank}"))
                .expect("spark dev");
            assert!(
                !sp_dev.items.iter().any(|i| i.group
                    == cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_EXPERT_EXPORT),
                "{label} static must NOT charge online Spark export arena"
            );
        }

        // 4. `on` admission (with `--mtp 0`, P=0, pool=262_144): succeeds (no fallback!), other_bytes == 0,
        //    charges online Spark export + registration owners and warns unless the cell is measured (#1575).
        let on_report = input
            .plan(&make_opts(
                ExpertSwapBoundary::On,
                1,
                sparks,
                0,
                OnboardSetting::Layers(0),
                Some(262_144),
                &manifest,
            ))
            .unwrap();
        assert!(
            on_report.fits && on_report.placement_supported && on_report.executable(),
            "{label} on: hints={:?}",
            on_report.hints
        );
        assert_zero_other(&format!("{label} on"), &on_report);
        let on_notes = &on_report.memory_layout.as_ref().unwrap().notes;
        assert!(
            on_notes
                .iter()
                .any(|n| n.contains("EXPERT_SWAP_BOUNDARY=on:") && !n.contains("fell back")),
            "{label} on must admit partial+online cache (not fall back): {:?}",
            on_notes
        );
        assert_swap_warning(&format!("{label} on"), &on_report);
        for rank in 0..sparks {
            let sp_dev = on_report
                .memory_layout
                .as_ref()
                .unwrap()
                .devices
                .iter()
                .find(|d| d.name() == format!("spark{rank}"))
                .expect("spark dev");
            assert!(
                sp_dev.items.iter().any(|i| i.group
                    == cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_EXPERT_EXPORT),
                "{label} on spark{rank} missing online export arena owner"
            );
        }

        // 4b. Flash with `OnboardSetting::Auto` and auto pool (`pool = None`) admits genuine
        //     partial cache (`P_min` + partial remote layers, `other_bytes == 0`) with zero fallback!
        if label.starts_with("Flash") {
            let auto_static = input
                .plan(&make_opts(
                    ExpertSwapBoundary::Static,
                    1,
                    sparks,
                    3,
                    OnboardSetting::Auto,
                    None,
                    &manifest,
                ))
                .unwrap();
            assert!(
                auto_static.fits && auto_static.placement_supported && auto_static.executable(),
                "{label} Auto static: hints={:?}",
                auto_static.hints
            );
            assert_zero_other(&format!("{label} Auto static"), &auto_static);
            let auto_notes = &auto_static.memory_layout.as_ref().unwrap().notes;
            assert!(
                auto_notes
                    .iter()
                    .any(|n| n.contains("EXPERT_SWAP_BOUNDARY=static:") && !n.contains("fell back")),
                "{label} Auto static must admit partial cache: {:?}",
                auto_notes
            );
        }

        // 5. `verify_fitq2_program_bank_with_partial`: when P == 0 && S > 0 (`rtx_partial_rows = Some(64)`),
        //    verifies `rtx-tp1` up to decode_rows (64) even when `onboard_layers == 0`!
        let bank_req = Fitq2ProgramBankRequest {
            manifest_path: &manifest,
            rtx_gpus: 1,
            sparks,
            onboard_layers: 0,
            mtp: false,
            decode_rows: 64,
            prefill_rows: 2752,
            prefill_waves: 3,
            fitq_prefill: fitq_prefill::Request::Auto,
            fitq_decode: fitq_decode::Decode::EXACT,
        };
        let bank_report =
            fitq2::verify_fitq2_program_bank_with_partial(&cfg, &cat, &bank_req, Some(64)).unwrap();
        assert!(
            bank_report.rtx_routed_manifests_verified > 0,
            "{label}: P==0 partial bank check must verify rtx-tp1 decode exports"
        );
        assert_eq!(bank_report.rtx_tile_order, Some(ExpertTileOrder::InputMajor));

        // 6. Dual-card (`2×RTX`, `#1657`) admission & fail-closed checks:
        // 6a. TP2 (rtx=2) admits BOTH `static` and `on` (with and without `EXPERT_PREFILL_ON_CARD=all`),
        //     achieving `other_bytes == 0` on GPU 0, GPU 1, and all Sparks, emitting `[UNQUALIFIED_WORK]`
        //     for `2xRTX+{sparks}xSpark`, and verifying `rtx-tp2` exports when `onboard_layers == 0`.
        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            for prefill_on_card in [ExpertPrefillOnCard::None, ExpertPrefillOnCard::All] {
                let mut opts = make_opts(
                    boundary,
                    2,
                    sparks,
                    0,
                    OnboardSetting::Layers(0),
                    Some(262_144),
                    &manifest,
                );
                opts.layout.as_mut().unwrap().expert_prefill_on_card = prefill_on_card;
                let r = input.plan(&opts).unwrap();
                assert!(
                    r.fits && r.placement_supported && r.executable(),
                    "{label} TP2 {boundary}/{prefill_on_card}: hints={:?}",
                    r.hints
                );
                assert_zero_other(&format!("{label} TP2 {boundary}/{prefill_on_card}"), &r);
                let mem = r.memory_layout.as_ref().unwrap();
                assert!(
                    mem.notes.iter().any(|n| n.contains(&format!("EXPERT_SWAP_BOUNDARY={boundary}: rtx_world=2")) && !n.contains("fell back")),
                    "{label} TP2 {boundary}/{prefill_on_card} notes: {:?}",
                    mem.notes
                );
                assert!(
                    r.unqualified_work_warnings.iter().any(|w| {
                        w.area == "expert_swap_boundary"
                            && w.cell.contains(&format!("2xRTX+{sparks}xSpark"))
                    }),
                    "{label} TP2 {boundary}/{prefill_on_card} must emit 2xRTX [UNQUALIFIED_WORK]: {:?}",
                    r.unqualified_work_warnings
                );
                for gpu in 0..2 {
                    let dev = mem.devices.iter().find(|d| d.name() == format!("rtx{gpu}")).unwrap();
                    assert!(
                        dev.items.iter().any(|i| i.group == cuteafd_core::expert_cache::OWNER_LANE_META),
                        "{label} TP2 rtx{gpu} missing OWNER_LANE_META"
                    );
                    assert!(
                        dev.items.iter().any(|i| i.group == cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
                        "{label} TP2 rtx{gpu} missing OWNER_SPLIT_WORK"
                    );
                }
            }
        }
        let tp2_bank_req = Fitq2ProgramBankRequest {
            manifest_path: &manifest,
            rtx_gpus: 2,
            sparks,
            onboard_layers: 0,
            mtp: false,
            decode_rows: 64,
            prefill_rows: 2752,
            prefill_waves: 3,
            fitq_prefill: fitq_prefill::Request::Auto,
            fitq_decode: fitq_decode::Decode::EXACT,
        };
        let tp2_bank_report =
            fitq2::verify_fitq2_program_bank_with_partial(&cfg, &cat, &tp2_bank_req, Some(64)).unwrap();
        assert!(
            tp2_bank_report.rtx_routed_manifests_verified > 0,
            "{label}: P==0 TP2 partial bank check must verify rtx-tp2 decode exports"
        );
        // 6a'. EXPERT_PREFILL_ON_CARD=all needs partial layers.
        for boundary in [ExpertSwapBoundary::Off, ExpertSwapBoundary::Static] {
            let mut opts = make_opts(boundary, 1, sparks, 0, OnboardSetting::Layers(0), Some(262_144), &manifest);
            opts.layout.as_mut().unwrap().expert_prefill_on_card = ExpertPrefillOnCard::All;
            let r = input.plan(&opts).unwrap();
            assert_eq!(r.placement_supported, boundary.is_enabled(), "{label} {boundary}: {:?}", r.hints);
            assert_eq!(r.hints.iter().any(|h| h.what.contains("EXPERT_PREFILL_ON_CARD=all needs")), !boundary.is_enabled());
            if boundary.is_enabled() {
                assert_zero_other(&format!("{label} {boundary} all"), &r);
                assert!(r.memory_layout.unwrap().notes.iter().any(|n| n.contains("prefill_on_card=all")), "{label}");
            }
        }
        // 6b. 0 Sparks refuses both `static` and `on`.
        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            let r = input
                .plan(&make_opts(boundary, 1, 0, 0, OnboardSetting::Auto, None, &manifest))
                .unwrap();
            assert!(
                !r.placement_supported
                    && r.hints.iter().any(|h| h.what.contains("requires active Sparks (1..=8)")),
                "{label} 0 Sparks must refuse {boundary} with 1..=8 hint, got {:?}",
                r.hints
            );
        }
        // 6c. Option C3 (`#1520` Step 4, Decision #455): `on` + active MTP (`native_mtp_layers = 3`)
        //     is admitted cleanly with zero `other` bytes and active online swap cache!
        let on_mtp = input
            .plan(&make_opts(
                ExpertSwapBoundary::On,
                1,
                sparks,
                3,
                OnboardSetting::Layers(0),
                Some(262_144),
                &manifest,
            ))
            .unwrap();
        assert!(
            on_mtp.placement_supported && on_mtp.fits,
            "{label}: EXPERT_SWAP_BOUNDARY=on + MTP must fit cleanly: {:?}",
            on_mtp.hints
        );
        // 6d. `RTX_EXPERT_LAYERS=all` / `Layers(moe_blocks)` refuses both `static` and `on`.
        for setting in [
            OnboardSetting::All,
            OnboardSetting::Layers(cfg.moe_blocks().len()),
        ] {
            let r = input
                .plan(&make_opts(
                    ExpertSwapBoundary::Static,
                    1,
                    sparks,
                    0,
                    setting,
                    Some(262_144),
                    &manifest,
                ))
                .unwrap();
            assert!(
                !r.placement_supported,
                "{label}: {setting:?} pinning all layers must refuse static"
            );
        }
        // 6e. `on` + `N64Major` bank fails closed in `fitq2_executable_plan`!
        let n64_bank_dir = tempfile::tempdir().unwrap();
        let n64_manifest = write_synthetic_nemochonk_fitq2_program_bank(
            n64_bank_dir.path(),
            &cfg,
            &cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1],
                spark_worlds: vec![sparks],
                include_mtp: false,
                routed_layout: Some("option_c_n64_major"),
                ..Default::default()
            },
        );
        let n64_on = input
            .plan(&make_opts(
                ExpertSwapBoundary::On,
                1,
                sparks,
                0,
                OnboardSetting::Layers(0),
                Some(262_144),
                &n64_manifest,
            ))
            .unwrap();
        assert!(
            !n64_on.executable(),
            "{label}: EXPERT_SWAP_BOUNDARY=on + N64Major must refuse execution: {:?}",
            n64_on.hints
        );
        assert!(
            n64_on
                .hints
                .iter()
                .any(|h| h.what.contains("InputMajor") || h.what.contains("N64Major")),
            "{label}: expected InputMajor refusal hint, got {:?}",
            n64_on.hints
        );

        // 7. Pass-2 tiny budget fallback: shrinking budget to 1 KiB (smaller than 1 ungated expert)
        //    must cleanly fall back to pass1 `Ok` with `partial_cache_fallback = Some(CardVramShortfall)`
        //    and NEVER return `Err`!
        let inv = header_inventory_for(&cfg, &input, cat.core_mode, false, 1, sparks).unwrap();
        let (settings, budgets) = swap_admission_inputs();
        // 6d. Attention layers move only on two cards without Sparks beside MTP, where swapping is refused, so a plan with
        //     swapping never holds a moved split (#1634). With swapping off, the server's solve and the planner's
        //     admission choose the same split and pool.
        let inventory = |gpus, sparks| header_inventory_for(&cfg, &input, cat.core_mode, true, gpus, sparks).unwrap();
        for (gpus, sparks) in [(1, 0), (1, sparks), (2, sparks)] {
            assert!(inventory(gpus, sparks).moved_targets.is_empty(), "{label} {gpus} RTX, {sparks} Sparks");
        }
        let movable = inventory(2, 0);
        assert!(!movable.moved_targets.is_empty(), "{label}");
        let two_cards = recipe::Settings { mtp: true, onboard: p::Pin::Auto, pool: None, ..settings.clone() };
        let two_budgets = vec![recipe::planned_budget(0, PRO_TOTAL_BYTES), recipe::planned_budget(1, PRO_TOTAL_BYTES), budgets[3].clone()];
        let admit = |boundary| {
            recipe::place_dsa(&cfg, &movable, |cfg, inv| {
                let swap = recipe::ExpertSwapOptions { boundary, prefill_on_card: Default::default(), budget_bytes: None, ranking: None, saved_use: None };
                recipe::admit_with_boundary(cfg, &cat, &view, inv, two_cards.clone(), two_budgets.clone(), ExpertTileOrder::InputMajor, &swap,
                    |_, _| unreachable!("no expert cache on two cards"))
            }, |admitted| recipe::dsa_rank(&admitted.solved, admitted.encoder.as_ref()))
        };
        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            let error = admit(boundary).err().unwrap().to_string();
            assert!(error.contains("requires active Sparks (1..=8)"), "{label} {boundary}: {error}");
            let plan = input.plan(&make_opts(boundary, 2, 0, 3, OnboardSetting::Auto, None, &manifest)).unwrap();
            assert!(!plan.placement_supported && plan.hints.iter().any(|h| h.what.contains("requires active Sparks (1..=8)")), "{label} {boundary}: {:?}", plan.hints);
        }
        let (planned, _, admitted) = admit(ExpertSwapBoundary::Off).unwrap();
        let (served, _, (solved, ..)) = recipe::place_dsa(&cfg, &movable, |cfg, inv| recipe::solve(cfg, inv, &two_cards, two_budgets.clone()),
            |(solved, _, encoder)| recipe::dsa_rank(solved, encoder.as_ref())).unwrap();
        assert!(served.dsa_moved > 0, "{label}: MTP on card 1 leaves room on card 0");
        assert_eq!((planned.dsa_moved, admitted.solved.pool_tokens), (served.dsa_moved, solved.pool_tokens), "{label}");

        // 7a. Partial-only (`onboard_layers == 0`) admission for `static` and `on` must report
        //     non-zero GPU 0 expert peak bytes matching the partial arena layout while keeping
        //     `expert_ranges[0].layers == 0` (Review #5415 [IMPORTANT] 4), whereas `off` reports 0.
        let rtx_ws_parts = |rows: usize, compact: bool| {
            assert!(!compact, "{label}: no compact layer");
            workspace::rtx_exl3_workspace_parts_for_backend(
                &cfg,
                cfg.moe.expert_hidden_dim as u64,
                rows as u64,
                &inv.routed_backend,
                cuteafd_loader_placement::plan::fitq_decode::Policy::Exact.into(),
            )
        };
        let off_zero = recipe::admit_with_boundary(
            &cfg,
            &cat,
            &view,
            &inv,
            settings.clone(),
            budgets.clone(),
            ExpertTileOrder::InputMajor,
            &recipe::ExpertSwapOptions {
                boundary: ExpertSwapBoundary::Off,
                prefill_on_card: Default::default(),
                budget_bytes: None,
                ranking: None,
                saved_use: None,
            },
            rtx_ws_parts,
        )
        .unwrap();
        assert!(off_zero.spark_pool.is_none());
        assert_eq!(off_zero.placement.onboard_layers, 0, "{label} off");
        assert_eq!(
            (
                off_zero.placement.expert_ranges[0].first,
                off_zero.placement.expert_ranges[0].layers,
                off_zero.placement.expert_ranges[0].peak_bytes,
            ),
            (0, 0, 0),
            "{label}: off with onboard_layers=0 must report zero peak_bytes"
        );
        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            let [none, all] = [ExpertPrefillOnCard::None, ExpertPrefillOnCard::All].map(|prefill_on_card| recipe::admit_with_boundary(
                &cfg,
                &cat,
                &view,
                &inv,
                settings.clone(),
                budgets.clone(),
                ExpertTileOrder::InputMajor,
                &recipe::ExpertSwapOptions {
                    boundary,
                    prefill_on_card,
                    budget_bytes: None,
                    ranking: None,
                    saved_use: None,
                },
                rtx_ws_parts,
            )
            .unwrap());
            // Prefill on the card costs its workspace, a second bitset table and one card result per unit slot, and
            // nothing else moves; without it nothing is charged (#1645).
            let caches = [&none, &all].map(|admitted| admitted.partial_expert_cache.as_ref().unwrap());
            let runs_prefill = caches.map(|cache| cache.rtx_layers.iter().filter(|(_, layer)| layer.is_partial_residency())
                .map(|(_, layer)| layer.runs_ws_a8_prefill()).collect::<std::collections::BTreeSet<_>>());
            assert!(!runs_prefill[0].contains(&true) && !runs_prefill[1].contains(&false), "{label} {boundary}: {runs_prefill:?}");
            if label.starts_with("Flash") {
                assert_eq!(runs_prefill.map(|runs| runs.len()), [1, 1], "{label} {boundary}");
            }
            let (rows, waves) = (settings.prefill.rows as usize, settings.prefill.waves as usize);
            assert!(rows > 64);
            assert_eq!(caches.map(|cache| cache.workspace_rows), [64, rows], "{label} {boundary}");
            assert_eq!(caches[0].split.prefill, None, "{label} {boundary}");
            let table = (cfg.moe_blocks().len() * e.div_ceil(64) * 8) as u64;
            assert_eq!(caches.map(|cache| cache.split.bitset_bytes), [table.max(256), 2 * table], "{label} {boundary}");
            let split = caches[1].split.prefill.unwrap();
            assert_eq!((split.rows, split.slots, split.bitset_table_offset as u64), (rows, waves, table));
            let charged = [&none, &all].map(|admitted| {
                let bytes = |suffix: &str| admitted.solved.facts.allocations.iter()
                    .filter(|a| a.id.ends_with(suffix)).map(|a| a.bytes).sum::<u64>();
                [bytes(".prefill_rtx_ids"), bytes(".prefill_cold_masks"), bytes(".prefill_hot"), bytes(".lane_meta_stage")]
            });
            let topk = cfg.moe.num_experts_per_tok;
            let stage = if boundary.is_online() { charged[0][3] + 8 * table } else { 0 };
            assert_eq!(charged[0][..3], [0; 3], "{label} {boundary}");
            assert_eq!(
                charged[1],
                [(rows * topk * 4) as u64, (rows * 4) as u64, (waves * rows * h * 2) as u64, stage],
                "{label} {boundary}"
            );
            assert_eq!(none.solved.pool_tokens, all.solved.pool_tokens, "{label} {boundary}");
            // The card holds all of Nano either way.
            let [without, with] = caches.map(|cache| cache.plan.cached_expert_count);
            assert_eq!(with < without, label.starts_with("Flash"), "{label} {boundary}: {with} of {without} experts");
            let partial_only = none;
            let cache = partial_only
                .partial_expert_cache
                .as_ref()
                .unwrap_or_else(|| panic!("{label} {boundary}: expected partial-only cache"));
            assert_eq!(
                partial_only.placement.onboard_layers, 0,
                "{label} {boundary}: expected partial-only onboard_layers == 0"
            );
            let pool = partial_only.spark_pool.as_ref().unwrap();
            let complete = pool.propose(&[u64::MAX; 2]).unwrap();
            let full = complete.ranks[0].backing_bytes;
            assert_eq!(complete, pool.propose(&[full; 2]).unwrap());
            assert!(complete.card_only.is_empty());
            for (r, rank) in complete.ranks.iter().enumerate() {
                let id = format!("nemochonk.spark{r}.experts.0");
                let charged = partial_only.solved.facts.allocations.iter().find(|a| a.id == id).unwrap();
                assert_eq!(rank.backing_bytes, charged.bytes);
                assert!(rank.writeback.is_none());
                assert_eq!(rank.planes.values().map(|p| p.overlap).sum::<usize>(), 2 * cache.plan.cached_expert_count);
                assert_eq!(rank.planes.values().map(|p| p.resident).sum::<usize>(), 2 * e * specs.len());
            }
            assert!(pool.propose(&[full]).is_err());
            assert!(pool.propose(&[u64::MAX, 0]).unwrap_err().to_string().contains("rank 1"));
            // Only the second rank is constrained. Both TP shards must remove
            // the same experts and retain the same destination credits.
            let capped = pool.propose(&[u64::MAX, full - 1]).unwrap();
            assert_eq!(capped.ranks[0], capped.ranks[1]);
            assert!(!capped.card_only.is_empty());
            for layer in &cache.plan.layers {
                let removed = capped.card_only.range((layer.layer_id, 0)..=(layer.layer_id, usize::MAX))
                    .map(|&(_, e)| e).collect::<Vec<_>>();
                // No cold duplicate is protected. Remove the least-used suffix first.
                assert_eq!(removed, layer.resident_experts[layer.resident_count - removed.len()..]);
            }
            let rank = &capped.ranks[0];
            assert!(rank.backing_bytes < full && rank.writeback.is_some());
            for (key, old) in &complete.ranks[0].planes {
                let new = &rank.planes[key];
                let removed = old.resident - new.resident;
                assert_eq!(removed, old.overlap - new.overlap);
            }
            if boundary == ExpertSwapBoundary::Static {
                let plans = fitq2::plan_trunk_routed_staging(
                    &cfg, &cat, &view, sparks, 0, true, ExpertTileOrder::InputMajor,
                ).unwrap();
                check_rank(&plans, &complete, 0, &cache.plan);
                check_rank(&plans, &capped, 0, &cache.plan);
            }
            let range0 = partial_only.placement.expert_ranges[0];
            assert_eq!(
                (range0.first, range0.layers),
                (0, 0),
                "{label} {boundary}: partial-only placement must keep expert_ranges[0] first=0, layers=0"
            );
            assert!(
                range0.peak_bytes > 0 && range0.peak_bytes == cache.arena_layout.bytes() as u64,
                "{label} {boundary}: partial-only peak_bytes {} must equal nonempty partial arena {} B",
                range0.peak_bytes,
                cache.arena_layout.bytes()
            );
        }

        // A cap on the interleaved middle group of EP3 × TP2 must also fail closed.
        if label.starts_with("Nano") {
            let six = header_inventory_for(&cfg, &input, cat.core_mode, false, 1, 6).unwrap();
            let mut six_budgets = budgets.clone();
            // Exercise a fully duplicated start and a non-canonical heat order.
            six_budgets[0] = recipe::planned_budget(0, 512u64 << 30);
            let ranking = specs.iter().map(|s| (s.layer_id, (0..e).rev().collect())).collect();
            six_budgets.extend((2..6).map(|r| recipe::spark_budget(r, 115u64 << 30)));
            let admission = recipe::admit_with_boundary(
                &cfg, &cat, &view, &six, settings.clone(), six_budgets, ExpertTileOrder::InputMajor,
                &recipe::ExpertSwapOptions {
                    boundary: ExpertSwapBoundary::Static,
                    prefill_on_card: Default::default(),
                    ranking: Some(ranking),
                    saved_use: None,
                    budget_bytes: None,
                },
                rtx_ws_parts,
            ).unwrap();
            let pool = admission.spark_pool.unwrap();
            let mut caps = [u64::MAX; 6];
            let complete = pool.propose(&caps).unwrap();
            caps[3] = complete.ranks[3].backing_bytes - 1;
            assert!(pool.propose(&caps).unwrap_err().to_string().contains("EP > 1"));
        } else {
            // Flash TP8 has seven H128 blocks per rank. Ignore the RTX TP
            // width used to build the layer specs, including pinned prefixes.
            use cuteafd_core::expert_cache::{plan_balanced_static_startup_fill, StartupFillBudget};
            let eight = header_inventory_for(&cfg, &input, cat.core_mode, false, 1, 8).unwrap();
            let pinned = [specs[0].layer_id].into_iter().collect();
            let tp2 = fitq2::startup_fill_specs(&cfg, &view, &pinned, 2, 0).unwrap();
            let fill = plan_balanced_static_startup_fill(&tp2, &StartupFillBudget {
                boundary: ExpertSwapBoundary::Static, cache_bytes: 32 << 30,
                per_layer_local_cap: 12, arena_alignment_bytes: 256, exec_workspace_bytes: 0,
                decode_lanes: 1, split_work_bytes: 0,
            }, None).unwrap();
            assert_eq!(fill.pinned_layer_count, 1);
            let pool = recipe::spark_pool::SparkPool::complete(&view, ExpertTileOrder::InputMajor, &cfg, &eight, 1, &fill, &tp2, None).unwrap();
            let complete = pool.propose(&[u64::MAX; 8]).unwrap();
            let capped = pool.propose(&[complete.ranks[0].backing_bytes - 1; 8]).unwrap();
            assert!(capped.card_only.iter().all(|&(id, _)| !pinned.contains(&id)));
            assert!(capped.ranks[0].planes.values().any(|p| p.overlap > 0));
            let mut plans = fitq2::plan_trunk_routed_staging(
                &cfg, &cat, &view, 8, 0, true, ExpertTileOrder::InputMajor,
            ).unwrap();
            plans.remove(&specs[0].layer_id);
            assert!(plans.values().all(|l| l.local_intermediate == 896));
            check_rank(&plans, &capped, 0, &fill);
        }

        // 7b. Direct 2×RTX `admit_with_boundary` verification (`static` + `on`, `prefill_on_card=none|all`,
        //     MTP active so GPU 1 is tighter `head_rank`): verifies `rtx_world == 2`, `card1.is_some()`,
        //     `SparkPoolMode::Complete`, identical card0/card1 residency maps, exact TP2 `prefill_hot`
        //     (FP32 on BOTH cards) + GPU-0-only `prefill_hot_reduced` (BF16), single pinned host staging,
        //     and `placement.tp2.peak_bytes == [arena0, arena1]`.
        let inv2 = header_inventory_for(&cfg, &input, cat.core_mode, true, 2, sparks).unwrap();
        let budgets2 = vec![
            recipe::planned_budget(0, PRO_TOTAL_BYTES),
            recipe::planned_budget(1, PRO_TOTAL_BYTES),
            recipe::spark_budget(0, 115u64 << 30),
            recipe::spark_budget(1, 115u64 << 30),
            budgets[3].clone(),
        ];
        let settings2 = recipe::Settings { mtp: true, ..settings.clone() };
        let rtx_ws_parts_tp2 = |rows: usize, compact: bool| {
            assert!(!compact, "{label}: no compact layer");
            workspace::rtx_exl3_workspace_parts_for_backend(
                &cfg,
                (cfg.moe.expert_hidden_dim / 2) as u64,
                rows as u64,
                &inv2.routed_backend,
                cuteafd_loader_placement::plan::fitq_decode::Policy::Exact.into(),
            )
        };
        // 7a. The use a server saved fills the partial layers, the same on both cards, in `static` and `on` (#1744).
        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            use cuteafd_loader_placement::placement::saved_use::testing::{self, check_family};
            let dir = tempfile::tempdir().unwrap();
            let routed: Vec<usize> = specs.iter().map(|s| s.layer_id).collect();
            check_family(dir.path(), &view, &routed, e, |saved_use, ranking| {
                let swap = recipe::ExpertSwapOptions { boundary, budget_bytes: Some(4 << 30), ranking, saved_use, ..Default::default() };
                let adm = recipe::admit_with_boundary(&cfg, &cat, &view, &inv2, settings2.clone(), budgets2.clone(),
                    ExpertTileOrder::InputMajor, &swap, rtx_ws_parts_tp2).unwrap();
                let admitted = testing::admitted(adm.partial_expert_cache.as_ref().unwrap());
                assert_eq!(admitted.residents.len(), 2, "two cards");
                admitted
            });
        }
        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            let [none2, all2] = [ExpertPrefillOnCard::None, ExpertPrefillOnCard::All].map(|prefill_on_card| {
                recipe::admit_with_boundary(
                    &cfg,
                    &cat,
                    &view,
                    &inv2,
                    settings2.clone(),
                    budgets2.clone(),
                    ExpertTileOrder::InputMajor,
                    &recipe::ExpertSwapOptions {
                        boundary,
                        prefill_on_card,
                        budget_bytes: None,
                        ranking: None,
                        saved_use: None,
                    },
                    rtx_ws_parts_tp2,
                )
                .unwrap()
            });
            for (tag, adm) in [("none", &none2), ("all", &all2)] {
                assert!(adm.spark_pool.is_some(), "{label} TP2 {boundary}/{tag} must populate spark_pool");
                let cache = adm
                    .partial_expert_cache
                    .as_ref()
                    .unwrap_or_else(|| panic!("{label} TP2 {boundary}/{tag} must admit partial cache"));
                assert_eq!(cache.rtx_world(), 2, "{label} TP2 {boundary}/{tag}");
                assert_eq!(
                    cache.spark_pool_mode,
                    cuteafd_core::expert_cache::SparkPoolMode::Complete,
                    "{label} TP2 {boundary}/{tag}"
                );
                let c1 = cache.card1.as_ref().expect("card1 populated on 2xRTX");
                assert_eq!(c1.rtx_layers.len(), cache.rtx_layers.len());
                for ((id0, l0), (id1, l1)) in cache.rtx_layers.iter().zip(&c1.rtx_layers) {
                    assert_eq!((id0, &l0.descriptor_map, l0.resident_bitset()), (id1, &l1.descriptor_map, l1.resident_bitset()));
                }
                let tp2 = adm.placement.tp2.expect("TP2 range reported for partial-only 2xRTX");
                assert_eq!(tp2.layers, 0);
                assert_eq!(tp2.peak_bytes, [cache.arena_layout.bytes() as u64, c1.arena_layout.bytes() as u64]);
                // Pinned host staging MUST appear at most once (zero double-counting on GPU 1!).
                let stage_count = adm
                    .solved
                    .facts
                    .allocations
                    .iter()
                    .filter(|a| a.id.ends_with(".lane_meta_stage"))
                    .count();
                assert!(stage_count <= 1, "{label} TP2 {boundary}/{tag}: lane_meta_stage doubled ({stage_count})");
            }
            // Verify 2xRTX `EXPERT_PREFILL_ON_CARD=all` charges FP32 `prefill_hot` on BOTH cards
            // plus BF16 `prefill_hot_reduced` on GPU 0 ONLY!
            let rows = settings2.prefill.rows as usize;
            let waves = settings2.prefill.waves as usize;
            let alloc_sum = |adm: &recipe::AdmittedFitq2Boundary, suffix: &str| -> u64 {
                adm.solved
                    .facts
                    .allocations
                    .iter()
                    .filter(|a| a.id.ends_with(suffix))
                    .map(|a| a.bytes)
                    .sum()
            };
            let prefill_hot_per_card = (waves * rows * h * 4) as u64;
            let prefill_hot_reduced = (rows * h * 2).next_multiple_of(256) as u64;
            assert_eq!(alloc_sum(&all2, ".prefill_hot"), 2 * prefill_hot_per_card, "{label} TP2 {boundary}");
            assert_eq!(alloc_sum(&all2, ".prefill_hot_reduced"), prefill_hot_reduced, "{label} TP2 {boundary}");
            assert_eq!(alloc_sum(&none2, ".prefill_hot"), 0, "{label} TP2 {boundary}");
            assert_eq!(alloc_sum(&none2, ".prefill_hot_reduced"), 0, "{label} TP2 {boundary}");
        }

        // 7c. Pass-2 tiny budget fallback: shrinking budget to 1 KiB (smaller than 1 ungated expert)
        //     must cleanly fall back to pass1 `Ok` with `partial_cache_fallback = Some(CardVramShortfall)`
        //     and NEVER return `Err`!
        let tiny_swap = recipe::ExpertSwapOptions {
            boundary: ExpertSwapBoundary::Static,
            prefill_on_card: Default::default(),
            budget_bytes: Some(1024),
            ranking: None,
            saved_use: None,
        };
        let fb = recipe::admit_with_boundary(
            &cfg,
            &cat,
            &view,
            &inv,
            settings,
            budgets,
            ExpertTileOrder::InputMajor,
            &tiny_swap,
            rtx_ws_parts,
        )
        .unwrap();
        assert!(fb.partial_expert_cache.is_none() && fb.spark_pool.is_none());
        assert_eq!(fb.placement.expert_ranges[0].peak_bytes, 0);
        assert!(matches!(
            fb.partial_cache_fallback,
            Some(recipe::PartialCacheFallback::CardVramShortfall { .. })
        ));
    }

    // 9. Plain MXFP4 (non-FITQ2) NemoChonk checkpoint refuses `static` and `on` fail-closed!
    let mxfp4_dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(mxfp4_dir.path(), &flash_params_json());
    let mxfp4_input = PlanInput::open_with_families(mxfp4_dir.path(), crate::FAMILIES).unwrap();
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let mut opts = plan_options(1, 2, 16, 64);
        opts.vision = MediaMode::Off;
        let layout = opts.layout.as_mut().unwrap();
        layout.spark_rank_bytes = vec![115u64 << 30; 2];
        layout.native_mtp_layers = 0;
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.expert_swap_boundary = boundary;
        let r = mxfp4_input.plan(&opts).unwrap();
        assert!(
            !r.placement_supported,
            "MXFP4 non-FITQ2 NemoChonk must refuse {boundary}"
        );
        assert!(
            r.hints
                .iter()
                .any(|h| h.what.contains("EXPERT_SWAP_BOUNDARY")
                    && h.what.contains("requires a native FITQ 2.0 checkpoint")),
            "MXFP4 refusal must explicitly reject the non-FITQ 2.0 checkpoint format, got {:?}",
            r.hints
        );
    }
}

/// Review #5779 (`[BLOCKER]` + `[IMPORTANT]` #1): verify `EXPERT_SWAP_BOUNDARY=on` admission over
/// ALL `{1, 2} RTX x {1, 2, 4} Sparks` layouts (plus `6 Sparks` EP3×TP2 so every coordinate of
/// `(rtx_world, spark_world, routed_tp)` is distinct), asserting exact `(rtx_world, spark_world,
/// routed_tp)`, `cache.rtx_world() == sizing.rtx_world()`, per-card `.pull_area` owners, and
/// fail-closed contract validation on mismatched `OnlinePullPlanSizing` worlds.
#[test]
fn nemochonk_fitq2_online_swap_admission_all_rtx_and_spark_topologies() {
    use crate::families::nemochonk::{fitq2::Fitq2Catalog, workspace};
    use crate::placement::families::nemochonk as recipe;
    use super::placement::header_inventory_for;
    use cuteafd_core::expert_cache::{ExpertPrefillOnCard, ExpertSwapBoundary};
    use cuteafd_loader_placement::{
        formats::fitq2::ExpertTileOrder,
        placement::{
            expert_cache::{Fitq2SplitWorkSizing, OnlinePullPlanSizing, OnlinePullTopology},
            planner as p,
        },
        plan::{fitq_decode, fitq_prefill},
    };
    use cuteafd_loader_plan::plan::PlanInput;
    use sha2::{Digest, Sha256};

    let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_fitq2_nemochonk_snapshot_with_sha(
        dir.path(),
        &flash_params_json(),
        &Fitq2FixtureOpts {
            core_code: "fq6",
            routed_codes: vec!["fq1p25", "fq1p75", "fq2"],
            include_mtp: true,
            ..Default::default()
        },
        &sha,
    );
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let cat = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
    let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();

    let host_budget = p::Budget {
        id: "host".into(),
        locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: 256u64 << 30,
        logical_bytes: 256u64 << 30,
        headroom: 26u64 << 30,
        baseline: p::Baseline::Sampled {
            free: 200u64 << 30,
            phase: p::Phase::Load,
            source: "test".into(),
        },
    };
    let base_settings = recipe::Settings {
        context: p::Context::resolve(262_144, Some(262_144)),
        pool: Some(262_144),
        target: None,
        slots: 16,
        marks: 2,
        decode_rows: 64,
        device_sampling: true,
        prefill: p::PrefillShape { rows: 2752, waves: 3 },
        kv: NemoChonkKvFormats::DEFAULT,
        onboard: p::Pin::Exact(0),
        mtp: false,
        vision: MediaMode::Off,
        vision_replicas: 1,
        vision_peer_ranks: None,
        media_cache_bytes: 0,
        graphs: false,
        host_prefix: None,
        replies: Default::default(),
        weight_limit: None,
        peer_diagnostics: false,
        rtx_expert_workspace: None,
        mtp_expert_workspace: None,
        fitq_prefill: fitq_prefill::Request::Auto,
        fitq_decode: fitq_decode::Decode::EXACT,
        trellis_scratch: None,
        head_trellis_scratch: None,
        mtp_trellis_scratch: None,
        spark_exl3_workspaces: None,
        partial_expert_cache: None,
        dmabuf_kv: false,
        kv_tier_host: None,
    };

    for rtx_gpus in [1usize, 2] {
        for sparks in [1usize, 2, 4, 6] {
            let cell = format!("{rtx_gpus}xRTX+{sparks}xSpark");
            let inv = header_inventory_for(&cfg, &input, cat.core_mode, false, rtx_gpus, sparks)
                .unwrap_or_else(|e| panic!("{cell} inventory: {e:#}"));
            let mut budgets = Vec::with_capacity(rtx_gpus + sparks + 1);
            for gpu in 0..rtx_gpus {
                budgets.push(recipe::planned_budget(gpu as u8, PRO_TOTAL_BYTES));
            }
            for rank in 0..sparks {
                budgets.push(recipe::spark_budget(rank as u8, 115u64 << 30));
            }
            budgets.push(host_budget.clone());

            let local_inter = (cfg.moe.expert_hidden_dim / rtx_gpus) as u64;
            let rtx_ws_parts = |rows: usize, compact: bool| {
                assert!(!compact, "{cell}: no compact layer");
                workspace::rtx_exl3_workspace_parts_for_backend(
                    &cfg,
                    local_inter,
                    rows as u64,
                    &inv.routed_backend,
                    fitq_decode::Policy::Exact.into(),
                )
            };
            let admitted = recipe::admit_with_boundary(
                &cfg,
                &cat,
                &view,
                &inv,
                base_settings.clone(),
                budgets,
                ExpertTileOrder::InputMajor,
                &recipe::ExpertSwapOptions {
                    boundary: ExpertSwapBoundary::On,
                    prefill_on_card: ExpertPrefillOnCard::None,
                    budget_bytes: None,
                    ranking: None,
                    saved_use: None,
                },
                rtx_ws_parts,
            )
            .unwrap_or_else(|e| panic!("{cell} EXPERT_SWAP_BOUNDARY=on failed: {e:#}"));

            assert!(
                admitted.partial_cache_fallback.is_none(),
                "{cell} fell back unexpectedly: {:?}",
                admitted.partial_cache_fallback
            );
            let cache = admitted
                .partial_expert_cache
                .as_ref()
                .unwrap_or_else(|| panic!("{cell}: missing partial_expert_cache"));
            let online = cache
                .online
                .as_ref()
                .unwrap_or_else(|| panic!("{cell}: missing online cache admission"));
            let expected_split =
                cuteafd_core::tp_units::fitq_spark_split(sparks, cfg.moe.expert_hidden_dim)
                    .unwrap();

            assert_eq!(cache.rtx_world(), rtx_gpus, "{cell}: cache.rtx_world()");
            assert_eq!(online.sizing.rtx_world(), rtx_gpus, "{cell}: sizing.rtx_world()");
            assert_eq!(
                cache.rtx_world(),
                online.sizing.rtx_world(),
                "{cell}: cache.rtx_world() must equal sizing.rtx_world()"
            );
            assert_eq!(online.sizing.spark_world, sparks, "{cell}: sizing.spark_world");
            assert_eq!(online.sizing.routed_tp, expected_split.tp, "{cell}: sizing.routed_tp");
            assert_eq!(
                online.sizing.card1_pull.is_some(),
                rtx_gpus == 2,
                "{cell}: card1_pull presence"
            );

            if rtx_gpus == 2 && sparks == 1 {
                // The sole Spark shard crosses the card boundary. Only card 0
                // emits down_srow, up_suh and down_svh (8 bytes per hidden row).
                use cuteafd_loader_placement::placement::expert_cache::handoff::Backing;
                let full = admitted.estimate_spark_pool(&[u64::MAX]).unwrap();
                assert_eq!(full.backing, Backing::Complete);
                assert_eq!(full.facts, admitted.solved.facts);
                let cap = full.proposal.ranks[0].backing_bytes - 1;
                let capped = admitted.estimate_spark_pool(&[cap]).unwrap();
                assert_eq!(capped.backing, Backing::Capped);
                // Same-sized shards are not interchangeable. Exercise the
                // source ranges independently of payload and marker checks.
                use cuteafd_loader_placement::formats::fitq2::RoutedProjectionKind::{Up, Down};
                let &(layer, expert) = capped.proposal.card_only.first().unwrap();
                for (kind, fault) in [(Up, "tiles"), (Up, "scales"), (Up, "signs"),
                    (Down, "tiles"), (Down, "signs"), (Up, "marker"), (Up, "tile_bytes"), (Up, "foreign")] {
                    let mut wrong = admitted.clone();
                    let cache = wrong.partial_expert_cache.as_mut().unwrap();
                    let source = &cache.rtx_layers.iter().find(|(id,_)| *id == layer).unwrap().1.projections;
                    let source = source.iter().find(|p| p.kind == kind && p.expert == expert).unwrap();
                    let second = cache.card1.as_mut().unwrap();
                    let stage = &mut second.rtx_layers.iter_mut().find(|(id,_)| *id == layer).unwrap().1;
                    let dest = stage.projections.iter_mut().find(|p| p.kind == kind && p.expert == expert).unwrap();
                    assert_eq!(dest.local_shape, source.local_shape);
                    let expected = match (kind, fault) {
                        (Up, "tiles") => { dest.n_tile_range = source.n_tile_range.clone(); "source ranges" }
                        (Up, "scales") => { dest.s_row_range = source.s_row_range.clone(); "source ranges" }
                        (Up, "signs") => { dest.out_sign_range = source.out_sign_range.clone(); "source ranges" }
                        (Down, "tiles") => { dest.k_tile_range = source.k_tile_range.clone(); "source ranges" }
                        (Down, "signs") => { dest.in_sign_range = source.in_sign_range.clone(); "source ranges" }
                        (_, "marker") => { dest.marker ^= 1; "wrong FITQ slot geometry" }
                        (_, "tile_bytes") => { dest.tile_bytes += 1; "wrong FITQ slot geometry" }
                        (_, "foreign") => { dest.expert = cfg.moe.num_experts; "foreign FITQ expert" }
                        _ => unreachable!(),
                    };
                    let err = wrong.estimate_spark_pool(&[cap]).unwrap_err();
                    assert!(format!("{err:#}").contains(expected), "{kind:?} {fault}: {err:#}");
                }
                let owners = &capped.facts.allocations;
                let area = |card| owners.iter().find(|a| a.group == "experts/writeback-area"
                    && a.location == p::Location::coordinator(card)).unwrap().bytes;
                assert_eq!(area(0) - area(1), 8 * cfg.moe.expert_latent_dim as u64);
                assert_eq!(owners.iter().filter(|a| a.group == "experts/writeback-words").count(), 1);
            }

            // Verify exact per-card pull_area owners on rtx0..rtx{rtx_gpus} and zero stale card1 owner on 1xRTX.
            for gpu in 0..2 {
                let id = format!("nemochonk.expert_cache.{gpu}.pull_area");
                let alloc = admitted.solved.facts.allocations.iter().find(|a| a.id == id);
                if gpu < rtx_gpus {
                    let expected_raw = online.sizing.card_pull(gpu).unwrap().pull_area_raw_bytes;
                    assert_eq!(
                        alloc.map(|a| a.bytes),
                        Some(expected_raw),
                        "{cell}: {id} bytes mismatch"
                    );
                } else {
                    assert!(alloc.is_none(), "{cell}: unexpected {id} on 1xRTX");
                }
            }
        }
    }

    // Fail-closed contract check: mismatched `online.rtx_world()` or `online.spark_world` MUST be
    // rejected at admission/solve time rather than surviving until runtime startup!
    let inv_1x2 = header_inventory_for(&cfg, &input, cat.core_mode, false, 1, 2).unwrap();
    let budgets_1x2 = vec![
        recipe::planned_budget(0, PRO_TOTAL_BYTES),
        recipe::spark_budget(0, 115u64 << 30),
        recipe::spark_budget(1, 115u64 << 30),
        host_budget,
    ];
    let split = Fitq2SplitWorkSizing::compute(
        64,
        cfg.moe.expert_latent_dim,
        cfg.moe.num_experts_per_tok,
        cfg.moe.num_experts,
        inv_1x2.routed.len(),
    )
    .unwrap();
    let ws = workspace::rtx_exl3_workspace_parts_for_backend(
        &cfg,
        cfg.moe.expert_hidden_dim as u64,
        64,
        &inv_1x2.routed_backend,
        fitq_decode::Policy::Exact.into(),
    )
    .unwrap();
    let wrong_rtx_world = OnlinePullPlanSizing::compute_with_tp_for_cards(
        &view,
        cfg.moe.expert_latent_dim,
        cfg.moe.expert_hidden_dim,
        cfg.moe.num_experts,
        false,
        OnlinePullTopology {
            rtx_world: 2,
            spark_world: 2,
            routed_tp: 2,
        },
        inv_1x2.routed.len(),
    )
    .unwrap();
    let mut bad_rtx_settings = base_settings.clone();
    bad_rtx_settings.partial_expert_cache = Some(recipe::PartialCacheContract {
        pinned_layers: 0,
        arena_layouts: vec![None],
        workspace_rows: 64,
        rtx_workspace: ws,
        split,
        online: Some(wrong_rtx_world),
    });
    let err_rtx = recipe::solve(&cfg, &inv_1x2, &bad_rtx_settings, budgets_1x2.clone())
        .unwrap_err()
        .to_string();
    assert!(
        err_rtx.contains("rtx_world (2) != coordinator GPUs (1)"),
        "expected fail-closed rtx_world mismatch, got: {err_rtx}"
    );

    let wrong_spark_world = OnlinePullPlanSizing::compute_with_tp_for_cards(
        &view,
        cfg.moe.expert_latent_dim,
        cfg.moe.expert_hidden_dim,
        cfg.moe.num_experts,
        false,
        OnlinePullTopology {
            rtx_world: 1,
            spark_world: 4,
            routed_tp: 4,
        },
        inv_1x2.routed.len(),
    )
    .unwrap();
    let mut bad_spark_settings = base_settings;
    bad_spark_settings.partial_expert_cache = Some(recipe::PartialCacheContract {
        pinned_layers: 0,
        arena_layouts: vec![None],
        workspace_rows: 64,
        rtx_workspace: ws,
        split,
        online: Some(wrong_spark_world),
    });
    let err_spark = recipe::solve(&cfg, &inv_1x2, &bad_spark_settings, budgets_1x2)
        .unwrap_err()
        .to_string();
    assert!(
        err_spark.contains("spark_world (4) != Spark ranks (2)"),
        "expected fail-closed spark_world mismatch, got: {err_spark}"
    );
}

/// `#1521` PR 7: verifies NemoChonk `KV_TIER=off|host-ddr5|spark|spark-ddr5` planning & admission
/// across 1-GPU (`Whole`) and 2-GPU (`Layers`) on Nano (2 Sparks) with MTP off (`--mtp 0`):
/// - `off` has 0 admission delta and `dmabuf_kv == false`.
/// - `host-ddr5` keeps `dmabuf_kv == false`, full device GDP mark slots, and `other_bytes == 0`.
/// - `spark` / `spark-ddr5` charge exact `dsa_curve_with_dmabuf` (+8192 B per owned DSA KV &
///   indexer backing), attach `remote-arena/kv` + `remote-arena/registration` strictly from
///   post-admission Spark leftovers with `other_bytes == 0`, and emit exact per-GPU
///   `spark_kv_components` (`2` groups on 1-GPU: `8 kv + 8 idx`; `4` groups on 2-GPU: `4 kv + 4 idx`
///   per GPU).
/// - Fail-closed guards reject MTP active (`native_mtp_layers = 3`), 0 Sparks under `spark`/
///   `spark-ddr5`, and `HOST_CACHE_BYTES=0` under all enabled modes.
#[test]
fn nemochonk_kv_tier_plan_admission_zero_other_bytes_and_fail_closed_guards() {
    use cuteafd_core::memory_layout::DeviceKind;
    use cuteafd_core::prefix::KvTierPlanMode;
    use cuteafd_core::remote_arena::{OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION};
    use crate::placement::families::nemochonk as recipe;

    let dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir.path(), &flash_params_json());
    let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let flash_cfg = NemoChonkConfig::from_params(&flash_params_json()).unwrap();

    // Verify exact `spark_kv_components` geometry on full Flash (12 DSA blocks): 1-GPU (`Whole`) and 2-GPU (`Layers`, 6+6).
    let comps_1 = recipe::spark_kv_components(&flash_cfg, 1, GqaRowServingLayout::Fp8).unwrap();
    assert_eq!(comps_1.len(), 2);
    assert_eq!((comps_1[0].0, comps_1[0].1.page_bytes), (12, 528 * 64));
    assert_eq!((comps_1[1].0, comps_1[1].1.page_bytes), (12, 132 * 64));

    let comps_2 = recipe::spark_kv_components(&flash_cfg, 2, GqaRowServingLayout::Fp8).unwrap();
    assert_eq!(comps_2.len(), 4, "2-GPU Layers must produce 4 single-GPU groups (GPU 0 KV/idx + GPU 1 KV/idx)");
    assert_eq!((comps_2[0].0, comps_2[0].1.page_bytes), (6, 528 * 64));
    assert_eq!((comps_2[1].0, comps_2[1].1.page_bytes), (6, 132 * 64));
    assert_eq!((comps_2[2].0, comps_2[2].1.page_bytes), (6, 528 * 64));
    assert_eq!((comps_2[3].0, comps_2[3].1.page_bytes), (6, 132 * 64));

    let make_opts = |gpus: usize, sparks: usize, mtp: usize, host_bytes: Option<u64>, kv_tier: KvTierPlanMode| {
        let mut opts = plan_options(gpus, sparks, 16, 64);
        opts.vision = MediaMode::Off;
        let layout = opts.layout.as_mut().unwrap();
        layout.native_mtp_layers = mtp;
        layout.host_cache_bytes = host_bytes;
        layout.kv_tier = kv_tier;
        layout.pool_tokens = None;
        opts
    };

    for (gpus, sparks) in [(1usize, 2usize), (2usize, 4usize)] {
        // 1. Default `Off` vs `HostDdr5` vs `Spark` vs `SparkDdr5` (with MTP off and Auto host budget).
        let off = input.plan(&make_opts(gpus, sparks, 0, None, KvTierPlanMode::Off)).unwrap();
        assert!(off.fits && off.placement_supported, "gpus={gpus} off: {:?}", off.hints);
        let off_mem = off.memory_layout.as_ref().unwrap();
        for dev in &off_mem.devices {
            assert!(!dev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_KV));
        }

        let ddr5 = input.plan(&make_opts(gpus, sparks, 0, None, KvTierPlanMode::HostDdr5)).unwrap();
        assert!(ddr5.fits && ddr5.placement_supported, "gpus={gpus} host-ddr5: {:?}", ddr5.hints);
        assert_named_owners_zero_other(&ddr5, &format!("nemochonk {gpus}xRTX host-ddr5"));
        let ddr5_mem = ddr5.memory_layout.as_ref().unwrap();
        for dev in &ddr5_mem.devices {
            assert!(!dev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_KV));
            assert!(dev.used_bytes() <= dev.capacity_bytes);
        }

        for mode in [KvTierPlanMode::Spark, KvTierPlanMode::SparkDdr5] {
            let report = input.plan(&make_opts(gpus, sparks, 0, None, mode)).unwrap();
            assert!(
                report.fits && report.placement_supported,
                "gpus={gpus} mode={mode:?}: {:?}",
                report.hints
            );
            assert_named_owners_zero_other(&report, &format!("nemochonk {gpus}xRTX {mode:?}"));
            let mem = report.memory_layout.as_ref().unwrap();
            let spark_devs: Vec<_> = mem.devices.iter().filter(|d| d.kind == DeviceKind::Spark).collect();
            assert_eq!(spark_devs.len(), sparks);
            for dev in &mem.devices {
                assert!(
                    dev.used_bytes() <= dev.capacity_bytes,
                    "gpus={gpus} mode={mode:?} {}: used {} > cap {}",
                    dev.name(),
                    dev.used_bytes(),
                    dev.capacity_bytes
                );
            }
            for sdev in spark_devs {
                assert!(sdev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_KV));
                assert!(sdev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION));
            }
            // `#1623`: verify exact byte-based mark sizing parity on `host_budget_bytes` & `host_ledger`.
            assert_eq!(
                report.host_ledger.as_ref().unwrap().host_budget_bytes,
                report.host_budget_bytes
            );
            if mode == KvTierPlanMode::Spark {
                assert!(
                    report.host_budget_bytes > 0
                        && report.host_budget_bytes <= cuteafd_core::prefix::AUTO_SPARK_MARK_MAX_BYTES,
                    "NemoChonk gpus={gpus} Spark auto must stay <= 4 GiB, got {} B",
                    report.host_budget_bytes
                );
                let explicit = input.plan(&make_opts(gpus, sparks, 0, Some(12 << 30), mode)).unwrap();
                assert!(explicit.fits && explicit.placement_supported, "{:?}", explicit.hints);
                assert!(
                    explicit.host_budget_bytes > cuteafd_core::prefix::AUTO_SPARK_MARK_MAX_BYTES
                        && explicit.host_budget_bytes <= (12 << 30),
                    "NemoChonk gpus={gpus} explicit 12 GiB override got {} B",
                    explicit.host_budget_bytes
                );
                assert_eq!(
                    explicit.host_ledger.as_ref().unwrap().host_budget_bytes,
                    explicit.host_budget_bytes
                );
            }
        }

        // 2. Fail-closed: MTP active (`native_mtp_layers = 3`), `HOST_CACHE_BYTES=0`, and
        //    `PREFIX_SLOTS=0` refused across ALL enabled modes!
        for mode in [KvTierPlanMode::HostDdr5, KvTierPlanMode::Spark, KvTierPlanMode::SparkDdr5] {
            let bad_mtp = input.plan(&make_opts(gpus, sparks, 3, None, mode)).unwrap();
            assert!(
                !bad_mtp.fits || !bad_mtp.placement_supported,
                "gpus={gpus} mode={mode:?} with MTP active must fail closed"
            );
            let bad_zero_host = input.plan(&make_opts(gpus, sparks, 0, Some(0), mode)).unwrap();
            assert!(
                !bad_zero_host.fits || !bad_zero_host.placement_supported,
                "gpus={gpus} mode={mode:?} with HOST_CACHE_BYTES=0 must fail closed"
            );
            let mut zero_slots = make_opts(gpus, sparks, 0, None, mode);
            zero_slots.layout.as_mut().unwrap().prefix_slots = Some(0);
            let bad_zero_slots = input.plan(&zero_slots).unwrap();
            assert!(
                !bad_zero_slots.fits || !bad_zero_slots.placement_supported,
                "gpus={gpus} mode={mode:?} with PREFIX_SLOTS=0 must fail closed"
            );
        }
    }

    // 3. Fail-closed: 0 Sparks under `Spark` and `SparkDdr5`.
    for mode in [KvTierPlanMode::Spark, KvTierPlanMode::SparkDdr5] {
        let bad_no_sparks = input.plan(&make_opts(1, 0, 0, None, mode)).unwrap();
        assert!(
            !bad_no_sparks.fits || !bad_no_sparks.placement_supported,
            "0 Sparks under {mode:?} must fail closed"
        );
    }

    // 4. `#1623` R2: small remaining Spark capacity shrinks finalized host mark vault below ample Spark.
    let ample_spark = input.plan(&make_opts(1, 2, 0, None, KvTierPlanMode::Spark)).unwrap();
    assert!(ample_spark.fits && ample_spark.placement_supported, "{:?}", ample_spark.hints);
    let spark0_ample = ample_spark
        .memory_layout
        .as_ref()
        .unwrap()
        .devices
        .iter()
        .find(|d| d.kind == DeviceKind::Spark)
        .unwrap();
    let non_kv_used: u64 = spark0_ample
        .items
        .iter()
        .filter(|i| i.group != OWNER_REMOTE_ARENA_KV && i.group != OWNER_REMOTE_ARENA_REGISTRATION)
        .map(|i| i.bytes)
        .sum();
    let tight_spark_bytes = non_kv_used
        + spark0_ample.capacity_bytes.saturating_sub(spark0_ample.worker_budget_bytes)
        + cuteafd_loader_plan::plan::layout::SPARK_KV_TIER_EXPORT_RING_RESERVE_BYTES
        + (32u64 << 20);
    let mut tight_opts = make_opts(1, 2, 0, None, KvTierPlanMode::Spark);
    tight_opts.layout.as_mut().unwrap().spark_bytes = tight_spark_bytes;
    let tight_spark = input.plan(&tight_opts).unwrap();
    assert!(tight_spark.fits && tight_spark.placement_supported, "{:?}", tight_spark.hints);
    assert!(
        tight_spark.host_budget_bytes < ample_spark.host_budget_bytes,
        "NemoChonk small remaining Spark capacity must shrink admitted host mark vault ({} vs {})",
        tight_spark.host_budget_bytes,
        ample_spark.host_budget_bytes
    );
    assert_eq!(
        tight_spark.host_ledger.as_ref().unwrap().host_budget_bytes,
        tight_spark.host_budget_bytes
    );
}

/// `#1623` R3 regression (Findings 1–3): `recipe::finalize_kv_tier_host_with_readmit` (shared by
/// `nemochonk/placement.rs` `solve`, `solve_fitq2`, and `nemochonk/startup.rs` `with_runtime`)
/// MUST validate the state produced by the 3rd (final) refinement update so a plan stabilizing on
/// the 3rd update succeeds cleanly, and MUST bail without executing a wasted 4th re-solve when the
/// 3rd update still does not converge.
#[test]
fn nemochonk_kv_tier_refinement_converges_on_third_update_and_bails_without_fourth_readmit() {
    use crate::placement::families::nemochonk as recipe;
    use cuteafd_core::prefix::KvTierPlanMode;
    use cuteafd_loader_placement::placement::planner as p;

    let flash = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_consolidated_snapshot(dir.path(), &flash_params_json());
    let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let inv = crate::plan::families::nemochonk::header_inventory_for(
        &flash,
        &input,
        CoreNumericsMode::Bf16,
        false,
        1,
        2,
    )
    .unwrap();
    let host_geom =
        crate::families::nemochonk::cache::prefix_geometry(&flash, 1, NemoChonkKvFormats::DEFAULT, false, 64)
            .unwrap();
    let raw_host_quota = 32u64 << 30;
    let entries = 64u64;
    let min_tokens = Some(64u64);
    let components = recipe::spark_kv_components(&flash, 1, NemoChonkKvFormats::DEFAULT.dsa).unwrap();

    let solve_for_spark = |spark_bytes: u64| -> p::ResolvedPlan {
        let settings = recipe::Settings {
            context: p::Context::resolve(262_144, Some(262_144)),
            pool: Some(262_144),
            target: None,
            slots: 16,
            marks: 2,
            decode_rows: 64,
            device_sampling: true,
            prefill: p::PrefillShape { rows: 2752, waves: 3 },
            kv: NemoChonkKvFormats::DEFAULT,
            onboard: p::Pin::Exact(8),
            mtp: false,
            vision: MediaMode::Off,
            vision_replicas: 1,
            vision_peer_ranks: None,
            media_cache_bytes: 0,
            graphs: false,
            host_prefix: Some((raw_host_quota, host_geom.chunk_bytes())),
            replies: Default::default(),
            weight_limit: None,
            peer_diagnostics: false,
            rtx_expert_workspace: None,
            mtp_expert_workspace: None,
            fitq_prefill: Default::default(),
            fitq_decode: Default::default(),
            trellis_scratch: None,
            head_trellis_scratch: None,
            mtp_trellis_scratch: None,
            spark_exl3_workspaces: None,
            partial_expert_cache: None,
            dmabuf_kv: true,
            kv_tier_host: None,
        };
        let budgets = vec![
            recipe::planned_budget(0, PRO_TOTAL_BYTES),
            recipe::spark_budget(0, spark_bytes),
            recipe::spark_budget(1, spark_bytes),
            p::Budget {
                id: "host".into(),
                locations: vec![p::Location::HOST, p::Location::PINNED],
                physical_bytes: 256 << 30,
                logical_bytes: 256 << 30,
                headroom: 26 << 30,
                baseline: p::Baseline::Sampled {
                    free: 200 << 30,
                    phase: p::Phase::Load,
                    source: "test".into(),
                },
            },
        ];
        recipe::solve(&flash, &inv, &settings, budgets).unwrap().0
    };

    let probe = solve_for_spark(115 << 30);
    let probe_kv = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
        &probe,
        2,
        crate::families::nemochonk::cache::PAGE_ROWS as u16,
        &components,
        None,
    )
    .unwrap();
    let probe_leftover = probe_kv.spark_plan.per_rank_accounting.total_bytes()
        + probe_kv.spark_plan.per_rank_remaining_bytes[0];
    let spark_base = (115u64 << 30) - probe_leftover;

    let caps = [
        spark_base + (256u64 << 20),
        spark_base + (128u64 << 20),
        spark_base + (64u64 << 20),
        spark_base + (32u64 << 20),
    ];
    let mut solved_states = Vec::new();
    let mut exacts = Vec::new();
    for cap in caps {
        let solved = solve_for_spark(cap);
        let kv = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &solved,
            2,
            crate::families::nemochonk::cache::PAGE_ROWS as u16,
            &components,
            None,
        )
        .unwrap();
        let exact = Some(
            cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                KvTierPlanMode::Spark,
                raw_host_quota,
                false,
                kv.runtime_capacity_units().unwrap(),
                host_geom,
                entries,
                min_tokens,
            )
            .unwrap(),
        );
        solved_states.push(solved);
        exacts.push(exact);
    }
    for i in 0..exacts.len() {
        for j in (i + 1)..exacts.len() {
            assert_ne!(exacts[i], exacts[j], "NemoChonk states {i} and {j} must differ");
        }
    }

    // 1. Stabilizes on the 3rd (final) refinement update -> MUST succeed with exactly 3 re-solves!
    let mut calls = 0usize;
    let (final_host, _, spark_kv) = recipe::finalize_kv_tier_host_with_readmit(
        &flash,
        1,
        2,
        NemoChonkKvFormats::DEFAULT.dsa,
        KvTierPlanMode::Spark,
        raw_host_quota,
        false,
        None,
        host_geom,
        entries,
        min_tokens,
        "NemoChonk",
        exacts[0],
        solved_states[1].clone(),
        |s| s,
        |_next_host| {
            calls += 1;
            let next = match calls {
                1 => solved_states[2].clone(),
                2 => solved_states[3].clone(),
                3 => solved_states[3].clone(),
                n => panic!("unexpected extra NemoChonk re-solve call #{n}"),
            };
            Ok(next)
        },
    )
    .unwrap();
    assert_eq!(calls, 3, "convergence on 3rd update must run exactly 3 re-solves");
    assert_eq!(final_host, exacts[3]);
    assert!(spark_kv.is_some());

    // 2. Never stabilizes within 3 updates -> MUST fail closed with exactly 3 re-solves (no wasted 4th!).
    let mut fail_calls = 0usize;
    let err = recipe::finalize_kv_tier_host_with_readmit(
        &flash,
        1,
        2,
        NemoChonkKvFormats::DEFAULT.dsa,
        KvTierPlanMode::Spark,
        raw_host_quota,
        false,
        None,
        host_geom,
        entries,
        min_tokens,
        "NemoChonk",
        exacts[0],
        solved_states[1].clone(),
        |s| s,
        |_next_host| {
            fail_calls += 1;
            let next = match fail_calls {
                1 => solved_states[2].clone(),
                2 => solved_states[3].clone(),
                3 => solved_states[0].clone(),
                n => panic!("must not execute wasted 4th NemoChonk re-solve (call #{n})"),
            };
            Ok(next)
        },
    )
    .expect_err("non-converging NemoChonk refinement must fail closed");
    assert_eq!(fail_calls, 3, "must not execute a wasted 4th unvalidated re-solve");
    assert!(
        format!("{err:#}").contains("failed to converge within 3 refinement passes"),
        "unexpected NemoChonk convergence error: {err:#}"
    );
}

/// Write a faithful synthetic NemoChonk FITQ 2.0 ragged package mirroring every real-package
/// form of the `kakapo` `level4/out` & `out-empirical` packages (`#1537` / `#1612` PR 1):
/// - Companion `params.json` + HF `config.json` (`model_type: "nemochonk"`, `sublayer_types`,
///   `quantization_config.version: "2.0"`)
/// - `tok_embeddings.weight`: `Kind::Int8Row` (`Bf16Rows`)
/// - `output.weight`: `Kind::InputRotated` (`fq6`, `rot_in=128, rot_out=1`, `Bf16Rows`)
/// - Trunk DSA `wk`/`wv`: `Kind::Exact` BF16; mixed core codes (`fq4p5`, `fq5`, `fq5p5`, `fq6`, `plain8`)
/// - Stock bare ungated `gate_up` & `down` (`halves == 1`, NO `.weight` suffix) across all MoE
///   layers + `mtp_layers.0` (`rec.layer == -1`, `fq6`, summary key `"mtp.0"`)
/// - Optional quantized `fq6` MTP `indexer.{wk,wq_b}` & `routed_expert_{down_proj,up_proj}`
/// - Mixed Pixtral vision tower: `Kind::NativeVisionFq6` (`fq6`, `rot_out=1`) + `Kind::Exact` BF16
///   (including `layers.{1,2}.feed_forward.w1.weight`, `patch_conv`, norms).
#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
pub fn write_real_package_ragged_nemochonk_snapshot(
    dir: &Path,
    base_params: &Value,
    ragged_blocks_fn: &dyn Fn(Option<usize>, usize, usize) -> usize,
    include_mtp: bool,
    quantize_mtp_pair_proj: bool,
    include_vision: bool,
    mutate_manifest: &dyn Fn(&mut Value),
) -> NemoChonkConfig {
    write_ragged_snapshot_with_down_shift(dir, base_params, ragged_blocks_fn, include_mtp,
        quantize_mtp_pair_proj, include_vision, mutate_manifest, 0)
}

#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
fn write_ragged_snapshot_with_down_shift(
    dir: &Path,
    base_params: &Value,
    ragged_blocks_fn: &dyn Fn(Option<usize>, usize, usize) -> usize,
    include_mtp: bool,
    quantize_mtp_pair_proj: bool,
    include_vision: bool,
    mutate_manifest: &dyn Fn(&mut Value),
    down_code_shift: usize,
) -> NemoChonkConfig {
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::Write;

    std::fs::create_dir_all(dir).unwrap();
    let mut params_json = base_params.clone();
    if let Some(obj) = params_json.as_object_mut() {
        obj.remove("quantization");
        obj.remove("converted");
        if !include_mtp {
            obj.remove("mtp");
        }
        if !include_vision {
            obj.remove("vision_encoder");
        }
    }
    let cfg = NemoChonkConfig::from_params(&params_json).expect("valid NemoChonk params.json");
    std::fs::write(
        dir.join("params.json"),
        serde_json::to_vec(&params_json).unwrap(),
    )
    .unwrap();

    // Synthesize exact matching HF `config.json` with `sublayer_types` + `quantization_config`.
    let sublayer_types: Vec<&str> = cfg
        .hybrid_layer_pattern
        .chars()
        .map(|c| match c {
            'M' => "linear_attention",
            '*' => "indexed_attention",
            '-' => "feed_forward",
            'E' => "merged_experts",
            other => panic!("unexpected pattern char {other}"),
        })
        .collect();
    let mut hf_cfg = json!({
        "architectures": ["NemoChonkForCausalLM"],
        "model_type": "nemochonk",
        "torch_dtype": "bfloat16",
        "num_hidden_layers": cfg.n_layers,
        "sublayer_types": sublayer_types,
        "hidden_size": cfg.dim,
        "intermediate_size": cfg.hidden_dim,
        "hidden_act": "clamped_relu2",
        "activation_clamp": cfg.squared_relu_tanh_clamp_scale,
        "vocab_size": cfg.vocab_size,
        "rms_norm_eps": cfg.norm_eps,
        "tie_word_embeddings": cfg.tied_embeddings,
        "max_position_embeddings": cfg.max_position_embeddings,
        "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads,
        "head_dim": cfg.head_dim,
        "index_topk": cfg.dsa.topk,
        "index_n_heads": cfg.dsa.n_heads,
        "index_head_dim": cfg.dsa.head_dim,
        "index_norm_eps": cfg.dsa.norm_eps,
        "gdp_heads": cfg.gdp.n_qk_heads,
        "gdp_key_dim": cfg.gdp.qk_head_dim,
        "gdp_value_dim": cfg.gdp.v_head_dim,
        "gdp_rank": cfg.gdp.num_householder,
        "linear_conv_kernel_dim": cfg.gdp.conv_kernel_size,
        "num_residual_streams": cfg.wide_residual.num_residuals,
        "residual_max_forget": cfg.wide_residual.retention_max_forget,
        "num_experts": cfg.moe.num_experts,
        "num_experts_per_tok": cfg.moe.num_experts_per_tok,
        "moe_intermediate_size": cfg.moe.expert_hidden_dim,
        "expert_hidden_size": cfg.moe.expert_latent_dim,
        "routed_scaling_factor": cfg.moe.routed_scale,
        "num_nextn_predict_layers": cfg.mtp.as_ref().map_or(0, |m| m.n_layers),
        "quantization_config": {
            "quant_method": "fitq",
            "version": "2.0",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        },
    });
    if let Some(lb) = cfg.gdp.decay_lower_bound {
        hf_cfg["gdp_decay_lower_bound"] = json!(lb);
    }
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&hf_cfg).unwrap(),
    )
    .unwrap();

    let keep_list = crate::families::nemochonk::core::expected(
        &cfg,
        include_mtp.then_some(crate::families::nemochonk::core::MtpLinear::Bf16),
    );
    let keep_names: BTreeSet<&str> = keep_list.keys().map(String::as_str).collect();
    let dsa_sublayers: BTreeSet<usize> = cfg
        .blocks
        .iter()
        .filter(|b| b.is_dsa())
        .map(|b| b.mixer_sublayer)
        .collect();
    let all_tensors = tensors_for_config(&cfg);

    #[derive(Clone)]
    struct PlannedPart {
        key: String,
        field: &'static str,
        dtype: &'static str,
        shape: Vec<usize>,
        len: u64,
    }
    struct PlannedRec {
        name: String,
        json_base: Value,
        parts: Vec<PlannedPart>,
    }

    let mut recs: Vec<PlannedRec> = Vec::new();
    let mut next_part_id: u32 = 0;
    let mut next_part = |field: &'static str, dtype: &'static str, shape: Vec<usize>| -> PlannedPart {
        let id = next_part_id;
        next_part_id += 1;
        let elems: u64 = shape.iter().map(|&d| d as u64).product();
        PlannedPart {
            key: format!("p{id}"),
            field,
            dtype,
            shape,
            len: elems * fitq2_item_bytes(dtype),
        }
    };

    let mut sign_groups: BTreeMap<String, ()> = BTreeMap::new();
    let mut ensure_sign = |recs: &mut Vec<PlannedRec>,
                           next_part: &mut dyn FnMut(&'static str, &'static str, Vec<usize>) -> PlannedPart,
                           sign_name: String,
                           layer: i64,
                           k: usize|
     -> String {
        if sign_groups.contains_key(&sign_name) {
            return sign_name;
        }
        let bits = next_part("bits", "U32", vec![k / 32]);
        let json_base = json!({
            "kind": "signs",
            "n": k,
            "block": 128,
            "shape": [k],
            "layer": layer,
            "role": "signs",
            "parts": { "bits": bits.key },
        });
        recs.push(PlannedRec {
            name: sign_name.clone(),
            json_base,
            parts: vec![bits],
        });
        sign_groups.insert(sign_name.clone(), ());
        sign_name
    };

    let push_packed = |recs: &mut Vec<PlannedRec>,
                       next_part: &mut dyn FnMut(&'static str, &'static str, Vec<usize>) -> PlannedPart,
                       name: String,
                       layer: i64,
                       role: &str,
                       code: &str,
                       shape: [usize; 2],
                       sign_in: String,
                       rot_out: u64| {
        let [n, k] = shape;
        let s_row = next_part("s_row", "F32", vec![n]);
        let mut parts_obj = serde_json::Map::new();
        let mut parts = Vec::new();
        if code == "plain8" {
            let u8_part = next_part("u8", "U8", vec![n, k]);
            parts_obj.insert("u8".into(), json!(u8_part.key));
            parts_obj.insert("s_row".into(), json!(s_row.key));
            parts.push(u8_part);
            parts.push(s_row);
            if rot_out > 1 {
                let out_signs = next_part("out_signs", "U32", vec![n / 32]);
                parts_obj.insert("out_signs".into(), json!(out_signs.key));
                parts.push(out_signs);
            }
            let json_base = json!({
                "kind": "plain8",
                "shape": [n, k],
                "layer": layer,
                "role": role,
                "rot_in": 128,
                "rot_out": rot_out,
                "sign_in": sign_in,
                "parts": Value::Object(parts_obj),
            });
            recs.push(PlannedRec { name, json_base, parts });
        } else {
            let (words, unit_bits) = fitq2_code_meta(code);
            let streams = next_part("streams", "U32", vec![k / 16, n / 16, words]);
            parts_obj.insert("streams".into(), json!(streams.key));
            parts_obj.insert("s_row".into(), json!(s_row.key));
            parts.push(streams);
            parts.push(s_row);
            if rot_out > 1 {
                let out_signs = next_part("out_signs", "U32", vec![n / 32]);
                parts_obj.insert("out_signs".into(), json!(out_signs.key));
                parts.push(out_signs);
            }
            let json_base = json!({
                "kind": "packed",
                "shape": [n, k],
                "layer": layer,
                "role": role,
                "rot_in": 128,
                "rot_out": rot_out,
                "sign_in": sign_in,
                "tile_order": "input_major",
                "effort": "default",
                "code": code,
                "unit": f32::from_bits(unit_bits) as f64,
                "parts": Value::Object(parts_obj),
            });
            recs.push(PlannedRec { name, json_base, parts });
        }
    };

    let full_blocks = cfg.moe.expert_hidden_dim / 128;
    let latent = cfg.moe.expert_latent_dim;
    let mut ragged_layers_json = serde_json::Map::new();
    let mut routed_seen: BTreeSet<(Option<usize>, usize)> = BTreeSet::new();
    let trunk_routed_codes = ["fq1p25", "fq2p5", "fq4p5"];
    let gdp_codes = ["fq4p5", "fq5", "fq5p5", "fq6"];

    let extra_mtp_quant: BTreeSet<&str> = if include_mtp && quantize_mtp_pair_proj {
        BTreeSet::from([
            "mtp_layers.0.attention.indexer.wk.weight",
            "mtp_layers.0.attention.indexer.wq_b.weight",
            "mtp_layers.0.routed_expert_down_proj.weight",
            "mtp_layers.0.routed_expert_up_proj.weight",
        ])
    } else {
        BTreeSet::new()
    };

    for (name, dtype, shape) in &all_tensors {
        if name.ends_with(".qscale_weight") || name.ends_with(".weight_scale") {
            continue;
        }
        // Routed experts: emit bare `gate_up` & `down` with ragged per-expert width.
        let is_mtp_routed = name.starts_with("mtp_layers.0.experts.");
        let is_trunk_routed = name.starts_with("layers.") && name.contains(".experts.");
        if is_trunk_routed || is_mtp_routed {
            let (sub_opt, expert_idx) = if is_mtp_routed {
                let tail = name.strip_prefix("mtp_layers.0.experts.").unwrap();
                let (e_str, _) = tail.split_once('.').unwrap();
                (None, e_str.parse::<usize>().unwrap())
            } else {
                let tail = name.strip_prefix("layers.").unwrap();
                let (sub_str, rest) = tail.split_once(".experts.").unwrap();
                let (e_str, _) = rest.split_once('.').unwrap();
                (Some(sub_str.parse::<usize>().unwrap()), e_str.parse::<usize>().unwrap())
            };
            if !routed_seen.insert((sub_opt, expert_idx)) {
                continue;
            }
            let n_e = ragged_blocks_fn(sub_opt, expert_idx, full_blocks);
            let inter_e = n_e * 128;
            let (layer_prefix, layer_field, role, code, gu_sign_name, down_sign_name) =
                match sub_opt {
                    Some(sub) => (
                        format!("layers.{sub}"),
                        sub as i64,
                        "experts",
                        trunk_routed_codes[expert_idx % trunk_routed_codes.len()],
                        format!("L{sub}.in.experts.gate_up"),
                        format!("L{sub}.in.experts.{expert_idx}.down"),
                    ),
                    None => (
                        "mtp_layers.0".to_owned(),
                        -1i64,
                        "mtp",
                        "fq6",
                        "MTP.in.layers.0.experts.gate_up".to_owned(),
                        format!("MTP.in.layers.0.experts.{expert_idx}.down"),
                    ),
                };
            let gu_sign = ensure_sign(&mut recs, &mut next_part, gu_sign_name, layer_field, latent);
            let dn_sign = ensure_sign(&mut recs, &mut next_part, down_sign_name, layer_field, inter_e);
            push_packed(
                &mut recs,
                &mut next_part,
                format!("{layer_prefix}.experts.{expert_idx}.gate_up"),
                layer_field,
                role,
                code,
                [inter_e, latent],
                gu_sign,
                128,
            );
            push_packed(
                &mut recs,
                &mut next_part,
                format!("{layer_prefix}.experts.{expert_idx}.down"),
                layer_field,
                role,
                if sub_opt.is_some() {
                    trunk_routed_codes[(expert_idx + down_code_shift) % trunk_routed_codes.len()]
                } else {
                    code
                },
                [latent, inter_e],
                dn_sign,
                128,
            );
            continue;
        }

        // `tok_embeddings.weight`: Kind::Int8Row (`scale` F16 + `u8` U8).
        if name == "tok_embeddings.weight" {
            let scale = next_part("scale", "F16", vec![shape[0]]);
            let u8_part = next_part("u8", "U8", shape.clone());
            let json_base = json!({
                "kind": "int8row",
                "shape": shape,
                "layer": -1,
                "role": "embedding",
                "parts": { "scale": scale.key, "u8": u8_part.key },
            });
            recs.push(PlannedRec {
                name: name.clone(),
                json_base,
                parts: vec![scale, u8_part],
            });
            continue;
        }

        // `output.weight`: Kind::InputRotated (`fq6`, `rot_in=128, rot_out=1`, no `out_signs`).
        if name == "output.weight" {
            let sign = ensure_sign(&mut recs, &mut next_part, "HEAD.in".into(), -1, shape[1]);
            push_packed(
                &mut recs,
                &mut next_part,
                name.clone(),
                -1,
                "head",
                "fq6",
                [shape[0], shape[1]],
                sign,
                1,
            );
            continue;
        }

        // Trunk DSA `wk`/`wv`: keep as Kind::Exact BF16 (matching real kakapo package).
        let is_trunk_dsa_kv = name.strip_prefix("layers.").is_some_and(|rest| {
            rest.split_once('.').is_some_and(|(sub, tail)| {
                matches!(tail, "attention.wk.weight" | "attention.wv.weight")
                    && sub.parse::<usize>().ok().is_some_and(|s| dsa_sublayers.contains(&s))
            })
        });
        if is_trunk_dsa_kv {
            let sub: usize = name.strip_prefix("layers.").unwrap().split('.').next().unwrap().parse().unwrap();
            let data = next_part("data", "BF16", shape.clone());
            recs.push(PlannedRec {
                name: name.clone(),
                json_base: json!({
                    "kind": "exact",
                    "dtype": "BF16",
                    "shape": shape,
                    "layer": sub as i64,
                    "role": "attn",
                    "parts": { "data": data.key },
                }),
                parts: vec![data],
            });
            continue;
        }

        // Keep-list core linears + optional quantized MTP linears.
        if keep_names.contains(name.as_str()) || extra_mtp_quant.contains(name.as_str()) {
            let is_mtp = name.starts_with("mtp_");
            let layer_id = if is_mtp {
                -1i64
            } else {
                name.strip_prefix("layers.")
                    .and_then(|r| r.split('.').next())
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(-1)
            };
            let code = if is_mtp {
                "fq6"
            } else if name.ends_with(".attention.wo.weight") {
                if layer_id % 2 == 0 { "plain8" } else { "fq6" }
            } else if name.contains(".attention.") && !dsa_sublayers.contains(&(layer_id as usize)) {
                // GDP (wq, wk, wv, wo_gate): homogeneous per layer across fq4p5..fq6.
                gdp_codes[(layer_id as usize) % gdp_codes.len()]
            } else if name.contains(".shared_experts.") || name.contains(".ffn.ffn.") {
                match (layer_id as usize) % 4 {
                    0 => "fq5",
                    1 => "fq5p5",
                    2 => "fq6",
                    _ => "plain8",
                }
            } else {
                if layer_id % 2 == 0 { "fq6" } else { "plain8" }
            };
            let sign_name = if is_mtp {
                format!("MTP.in.k{}", shape[1])
            } else {
                format!("L{layer_id}.in.core.k{}", shape[1])
            };
            let sign = ensure_sign(&mut recs, &mut next_part, sign_name, layer_id, shape[1]);
            push_packed(
                &mut recs,
                &mut next_part,
                name.clone(),
                layer_id,
                if is_mtp { "mtp" } else { "core" },
                code,
                [shape[0], shape[1]],
                sign,
                128,
            );
            continue;
        }

        // Mixed Pixtral vision tower: 2D weights as NativeVisionFq6 EXCEPT layers.{1,2}.feed_forward.w1.
        if crate::families::nemochonk::weights::is_vision_tensor(name)
            && shape.len() == 2
            && name.ends_with(".weight")
            && name != "vision_encoder.transformer.layers.1.feed_forward.w1.weight"
            && name != "vision_encoder.transformer.layers.2.feed_forward.w1.weight"
        {
            let sign = ensure_sign(
                &mut recs,
                &mut next_part,
                format!("VISION.in.k{}", shape[1]),
                -1,
                shape[1],
            );
            push_packed(
                &mut recs,
                &mut next_part,
                name.clone(),
                -1,
                "vision",
                "fq6",
                [shape[0], shape[1]],
                sign,
                1,
            );
            continue;
        }

        // Remaining exact native tensors (norms, router, conv1d, MTP exact, exact vision).
        let dtype_static: &'static str = match &**dtype {
            "BF16" => "BF16",
            "F32" => "F32",
            "F16" => "F16",
            "U8" => "U8",
            "I32" => "I32",
            "U32" => "U32",
            other => panic!("unexpected fixture exact dtype {other}"),
        };
        let layer_id = if name.starts_with("mtp_") || crate::families::nemochonk::weights::is_vision_tensor(name) {
            -1i64
        } else if let Some(rest) = name.strip_prefix("layers.") {
            rest.split('.').next().unwrap().parse::<i64>().unwrap()
        } else {
            -1i64
        };
        let role = if crate::families::nemochonk::weights::is_vision_tensor(name) {
            "vision"
        } else if name.starts_with("mtp_") {
            "mtp"
        } else {
            "exact"
        };
        let data = next_part("data", dtype_static, shape.clone());
        recs.push(PlannedRec {
            name: name.clone(),
            json_base: json!({
                "kind": "exact",
                "dtype": dtype_static,
                "shape": shape,
                "layer": layer_id,
                "role": role,
                "parts": { "data": data.key },
            }),
            parts: vec![data],
        });
    }

    // Build `meta.ragged_expert_intermediate.layers` for every layer that has at least one n_e < full_blocks.
    for b in cfg.moe_blocks() {
        let sub = cfg.blocks[b].mixer_sublayer;
        let blocks: Vec<usize> = (0..cfg.moe.num_experts)
            .map(|e| ragged_blocks_fn(Some(sub), e, full_blocks))
            .collect();
        if blocks.iter().any(|&n| n < full_blocks) {
            ragged_layers_json.insert(
                sub.to_string(),
                json!({ "full_blocks": full_blocks, "blocks": blocks }),
            );
        }
    }
    if include_mtp && cfg.mtp.as_ref().is_some_and(|m| m.is_moe) {
        let blocks: Vec<usize> = (0..cfg.moe.num_experts)
            .map(|e| ragged_blocks_fn(None, e, full_blocks))
            .collect();
        if blocks.iter().any(|&n| n < full_blocks) {
            ragged_layers_json.insert(
                "mtp.0".to_owned(),
                json!({ "full_blocks": full_blocks, "blocks": blocks }),
            );
        }
    }

    let shard_count = if recs.len() > 4000 { 8 } else { 1 };
    let chunk_len = recs.len().div_ceil(shard_count);
    let mut shards_meta = Vec::with_capacity(shard_count);
    let mut weight_map = serde_json::Map::new();
    let mut tensors_manifest = serde_json::Map::new();

    for (shard_idx, chunk) in recs.chunks(chunk_len).enumerate() {
        let file_name = if shard_count == 1 {
            "model.safetensors".to_owned()
        } else {
            format!("model-{:05}-of-{:05}.safetensors", shard_idx + 1, shard_count)
        };
        let mut header_map = serde_json::Map::new();
        header_map.insert(
            "__metadata__".into(),
            json!({
                "format": "fitq",
                "version": "2.0",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json",
            }),
        );
        let mut cursor = 0u64;
        let mut pad_idx = 0usize;
        for rec in chunk {
            let mut rec_json = rec.json_base.clone();
            rec_json["shard"] = json!(shard_idx);
            tensors_manifest.insert(rec.name.clone(), rec_json);
            for part in &rec.parts {
                let needs_align =
                    part.len >= 256 || matches!(part.field, "streams" | "u8" | "s_row");
                if needs_align && cursor % 256 != 0 {
                    let pad_len = 256 - (cursor % 256);
                    header_map.insert(
                        format!("__fitq_pad_{pad_idx}"),
                        json!({
                            "dtype": "U8",
                            "shape": [pad_len],
                            "data_offsets": [cursor, cursor + pad_len],
                        }),
                    );
                    pad_idx += 1;
                    cursor += pad_len;
                }
                let start = cursor;
                let end = cursor + part.len;
                header_map.insert(
                    part.key.clone(),
                    json!({
                        "dtype": part.dtype,
                        "shape": part.shape,
                        "data_offsets": [start, end],
                    }),
                );
                weight_map.insert(part.key.clone(), json!(file_name));
                cursor = end;
            }
        }
        let base_json = serde_json::to_vec(&header_map).unwrap();
        let mut offset = ((base_json.len() + 8) as u64).next_multiple_of(256);
        let (final_raw, total_bytes) = loop {
            let total = (cursor + offset).next_multiple_of(16384);
            let pad_len = total - offset - cursor;
            let mut raw = if pad_len > 0 {
                let mut v = Vec::with_capacity(base_json.len() + 96);
                v.extend_from_slice(&base_json[..base_json.len() - 1]);
                let suffix = format!(
                    ",\"__fitq_shard_pad\":{{\"data_offsets\":[{cursor},{}],\"dtype\":\"U8\",\"shape\":[{pad_len}]}}}}",
                    cursor + pad_len
                );
                v.extend_from_slice(suffix.as_bytes());
                v
            } else {
                base_json.clone()
            };
            let needed = ((raw.len() + 8) as u64).next_multiple_of(256);
            if needed == offset {
                raw.resize((offset - 8) as usize, b' ');
                break (raw, total);
            }
            offset = needed;
        };
        let mut f = std::fs::File::create(dir.join(&file_name)).unwrap();
        f.write_all(&(final_raw.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&final_raw).unwrap();
        f.set_len(total_bytes).unwrap();
        shards_meta.push(json!({
            "file": file_name,
            "bytes": total_bytes,
            "data_offset": offset,
            "sha256": "0".repeat(64),
        }));
    }

    let mut meta = json!({
        "snapshot": "2.0",
        "partial": null,
        "a8_block_size": 128,
        "names": {
            "embedding": "tok_embeddings.weight",
            "experts": "experts",
            "head": "output.weight",
            "layers": "layers.",
        },
        "shards": shards_meta,
        "weights_sha256": "fixture-nemochonk-ragged-real-forms",
    });
    if !ragged_layers_json.is_empty() {
        meta["required_features"] = json!([cuteafd_loader_io::formats::fitq2::RAGGED_FEATURE]);
        meta[cuteafd_loader_io::formats::fitq2::RAGGED_FEATURE] = json!({
            "block": 128,
            "align_blocks": 1,
            "layers": Value::Object(ragged_layers_json),
        });
    }
    let mut manifest_root = json!({
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": meta,
        "tensors": tensors_manifest,
    });
    mutate_manifest(&mut manifest_root);
    std::fs::write(
        dir.join("fitq_manifest.json"),
        serde_json::to_vec(&manifest_root).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({ "metadata": {}, "weight_map": weight_map })).unwrap(),
    )
    .unwrap();
    cfg
}

/// Synthetic `#1612`/`#1629` end-to-end offline planner & catalog verification mirroring the
/// package structure of NemoChonk-Flash FITQ 2.0 ragged checkpoints (with a synthetic ~34.5
/// blocks/expert width distribution; the real 46.6 blocks/expert SparkNest package is verified
/// separately in `real_sparknest_ragged_nemochonk_3p4bpw_2x_rtx_hybrid_dispatch_and_kv_pool`):
/// - Opens 92-layer / 512-expert Flash package with companion `params.json` + HF `config.json`,
///   `Int8Row` embedding, `InputRotated` head (`Bf16Rows`), exact BF16 trunk DSA `wk`/`wv`,
///   mixed core codes (`fq4p5..fq6`, `plain8`), stock ungated bare `gate_up`/`down`, ragged
///   intermediate widths (`13..=56` blocks across 36 MoE layers + `mtp.0` `rec.layer == -1`),
///   quantized `fq6` MTP pair projections, and a vision tower of 211 native packed `fq6` + 65 `Exact` records;
/// - Plans 2× RTX PRO 6000 (95.59 GiB each), 0 Sparks, BOTH `--mtp 0` and `--mtp 3` (native `fq6`
///   MTP pair projections + standalone BF16 `weights_proj`/`gate`), `VISION=off` & `VISION=auto`
///   cleanly (`fits == true`, `executable() == true`, **`other_bytes == 0`**);
/// - Plans `VISION=auto|rtx` with the mixed packed/BF16 tower; fails closed on `EXPERT_SWAP_BOUNDARY=static|on`, missing
///   dense trellis row policies for any of the 4 quantized MTP projections, mismatched
///   `128 * full_blocks != expert_hidden_dim`, and unlisted uniformly shrunk layers.
#[test]
fn synthetic_ragged_nemochonk_flash_opens_validates_and_plans_2x_rtx_zero_other() {
    use crate::families::nemochonk::fitq2::{
        plan_core_dense_staging, plan_core_exact_staging, plan_trunk_routed_staging,
        verify_fitq2_program_bank, Fitq2Catalog, Fitq2ProgramBankRequest,
    };
    use cuteafd_core::expert_cache::ExpertSwapBoundary;
    use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
    use cuteafd_loader_plan::plan::{PlanInput, RuntimeStatus};

    let dir = tempfile::tempdir().unwrap();
    let cfg = write_real_package_ragged_nemochonk_snapshot(
        dir.path(),
        &flash_params_json(),
        &|sub_opt, e, full_blocks| match sub_opt {
            // Trunk: mirror real 13..=56 block distribution across 512 experts.
            Some(sub) => 13 + ((sub * 7 + e * 11) % (full_blocks - 12)),
            // MTP: mirror real 50..=56 block distribution.
            None => 50 + (e % (full_blocks - 49)),
        },
        true,
        true,
        true,
        &|_| {},
    );

    // 1. Open via CheckpointView + NemoChonkConfig::read + Fitq2Catalog::open (TP1 & TP2).
    let cfg_disk = NemoChonkConfig::read(dir.path()).unwrap();
    assert_eq!(cfg_disk.n_layers, 92);
    assert_eq!(cfg_disk.moe.num_experts, 512);
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    assert!(view.metadata_files().iter().any(|f| f == "params.json"));
    assert!(view.metadata_files().iter().any(|f| f == "config.json"));
    let manifest = view.fitq2().expect("FITQ 2.0 ragged manifest");
    assert_eq!(manifest.ragged.as_ref().unwrap().layers.len(), 37);

    // Verify exact 211 native packed fq6 + 65 Exact = 276 vision records.
    let vis_fq6 = manifest
        .records
        .values()
        .filter(|r| matches!(r.kind, cuteafd_loader_io::formats::fitq2::Kind::NativeVisionFq6 { .. }))
        .count();
    let vis_exact = manifest
        .records
        .iter()
        .filter(|(k, r)| weights::is_vision_tensor(k) && r.kind == cuteafd_loader_io::formats::fitq2::Kind::Exact)
        .count();
    assert_eq!((vis_fq6, vis_exact), (211, 65));

    let cat_tp2 = Fitq2Catalog::open(&cfg, &view, 2).unwrap();
    assert!(cat_tp2.is_ragged);
    assert!(cat_tp2.embedding_is_int8row);
    assert!(cat_tp2.head_is_input_rotated);
    assert!(cat_tp2.has_mtp && cat_tp2.mtp_routed_is_fitq2 && cat_tp2.has_vision);
    let tower = cat_tp2.vision_inventory(&cfg, &view).unwrap().expect("the fq6 tower's inventory");
    assert_eq!(tower.arena.bytes(), 1_309_836_544, "mixed packed/BF16 tower");
    assert!(tower.decoded_host_bytes > 0);
    assert!(!cat_tp2.core_projections.contains_key("output"));

    // All 4 MTP pair/indexer/LatentMoE projections stay packed native `fq6` (NEVER decompressed via
    // Bf16Rows or placed in exact_tensors), while sibling BF16 `weights_proj` and `gate` stay verbatim exact.
    let expected_mtp_fq6 = [
        ("mtp_layers.0.attention.indexer.wk", [128usize, 5632usize]),
        ("mtp_layers.0.attention.indexer.wq_b", [1024, 5632]),
        ("mtp_layers.0.routed_expert_down_proj", [1536, 5632]),
        ("mtp_layers.0.routed_expert_up_proj", [5632, 1536]),
    ];
    for (stem, shape) in expected_mtp_fq6 {
        let proj = cat_tp2
            .core_projections
            .get(stem)
            .unwrap_or_else(|| panic!("missing native fq6 MTP projection {stem}"));
        assert_eq!(proj.shape, shape, "{stem}");
        assert_eq!(proj.width(), 6, "{stem}");
        assert_eq!(proj.codebook, cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::FitqF32);
        let weight_name = format!("{stem}.weight");
        assert!(
            !cat_tp2.exact_tensors.iter().any(|(n, _, _)| n == &weight_name),
            "{stem} must NOT be expanded into exact_tensors"
        );
    }
    let mtp_dense = plan_core_dense_staging(&cfg, &cat_tp2, manifest, 0, 1, true).unwrap();
    for (stem, _) in expected_mtp_fq6 {
        let weight_name = format!("{stem}.weight");
        assert!(
            mtp_dense.iter().any(|p| p.record_name == weight_name),
            "MTP dense staging must include packed fq6 {weight_name}"
        );
    }
    let mtp_exact = plan_core_exact_staging(&cfg, &cat_tp2, manifest, 0, 1, true).unwrap();
    assert!(
        mtp_exact.decoded_verbatim.is_empty() && mtp_exact.decoded_embedding.is_none(),
        "MTP exact staging must never decompress quantized fq6 projections through Bf16Rows"
    );
    for verbatim_name in [
        "mtp_layers.0.attention.indexer.weights_proj.weight",
        "mtp_layers.0.gate.weight",
    ] {
        assert!(
            mtp_exact.verbatim.iter().any(|e| e.record_name == verbatim_name),
            "MTP exact staging must preserve standalone BF16 {verbatim_name}"
        );
    }

    // Verify core exact staging routes Int8Row embedding & InputRotated head through Bf16Rows,
    // and keeps trunk DSA wk/wv in verbatim BF16 on their owning rank.
    let exact_r0 = plan_core_exact_staging(&cfg, &cat_tp2, manifest, 0, 2, false).unwrap();
    let exact_r1 = plan_core_exact_staging(&cfg, &cat_tp2, manifest, 1, 2, false).unwrap();
    assert!(
        exact_r0.decoded_embedding.is_some() && exact_r1.decoded_embedding.is_none(),
        "rank 0 owns Whole(0) Int8Row tok_embeddings.weight"
    );
    assert!(exact_r0.decoded_verbatim.is_empty(), "head_rank=1 owns InputRotated output.weight");
    assert_eq!(exact_r1.decoded_verbatim.len(), 1);
    assert_eq!(exact_r1.decoded_verbatim[0].record_name, "output.weight");
    assert!(
        exact_r0.verbatim.iter().any(|e| e.record_name == "layers.5.attention.wk.weight")
            && exact_r1.verbatim.iter().any(|e| e.record_name == "layers.12.attention.wk.weight"),
        "exact BF16 trunk DSA wk/wv must be staged on their alternating DSA owning ranks"
    );

    // Verify trunk routed staging plans all 36 MoE layers on TP2 rank 0 & rank 1 with exact accounting.
    let routed_r0 = plan_trunk_routed_staging(&cfg, &cat_tp2, &view, 2, 0, false, ExpertTileOrder::InputMajor).unwrap();
    assert_eq!(routed_r0.len(), 36);
    assert!(routed_r0.values().all(|p| p.verify_accounting().is_ok()));

    // 2. Full PlanInput::open_with_families + 2× RTX PRO 6000 (95.59 GiB each), 0 Sparks, --mtp 0 and --mtp 3.
    let bank_dir = tempfile::tempdir().unwrap();
    let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
        bank_dir.path(),
        &cfg,
        &cat_tp2,
        &Fitq2BankFixtureOpts {
            rtx_worlds: vec![2],
            spark_worlds: vec![2],
            include_mtp: true,
            ..Default::default()
        },
    );
    let bank_without_mtp_dir = tempfile::tempdir().unwrap();
    let bank_without_mtp = write_synthetic_nemochonk_fitq2_program_bank(
        bank_without_mtp_dir.path(),
        &cfg,
        &cat_tp2,
        &Fitq2BankFixtureOpts {
            rtx_worlds: vec![2],
            spark_worlds: vec![2],
            include_mtp: false,
            ..Default::default()
        },
    );
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let make_opts = |mtp: usize, vision: MediaMode, swap: ExpertSwapBoundary| {
        let mut opts = plan_options(2, 0, 16, 64);
        opts.vision = vision;
        let layout = opts.layout.as_mut().unwrap();
        layout.rtx_bytes = vec![PRO_TOTAL_BYTES; 2];
        layout.native_mtp_layers = mtp;
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.expert_swap_boundary = swap;
        layout.workspace_manifest = Some(bank_manifest.clone());
        opts
    };

    // Cards with room for the KV floor but not for the tower: `auto` turns images off and says what is missing.
    // With that many bytes more, images are on.
    let mut floor = make_opts(0, MediaMode::Off, ExpertSwapBoundary::Off);
    floor.layout.as_mut().unwrap().pool_tokens = Some(262_144);
    let floor = input.plan(&floor).unwrap();
    assert!(floor.fits && floor.placement_supported, "{:?}", floor.hints);
    let needed = floor.memory_layout.unwrap().devices.iter().map(|d| d.used_bytes()).max().unwrap();
    let on_cards = |vision: MediaMode, card: u64| {
        let mut opts = make_opts(0, vision, ExpertSwapBoundary::Off);
        opts.layout.as_mut().unwrap().rtx_bytes = vec![card; 2];
        let report = input.plan(&opts).unwrap();
        assert!(report.fits && report.placement_supported, "{:?}", report.hints);
        report
    };
    let card = needed + (1 << 30);
    let tight = on_cards(MediaMode::Auto, card);
    let tower_off = tight.encoder.as_ref().unwrap();
    assert!(!tower_off.vision_on() && tower_off.shortfall > 0, "{tower_off:?}");
    let hint = tight.hints.iter().find(|h| h.what.starts_with("VISION=auto turned the tower off")).expect("a hint");
    assert!(hint.what.contains(&format!("{} bytes missing", tower_off.shortfall)), "{hint:?}");
    for way_out in ["VISION=spark", "KV_MIN_TOKENS", "DECODE_ROWS"] {
        assert!(hint.how.contains(way_out), "{hint:?}");
    }
    assert!(on_cards(MediaMode::Off, card).hints.is_empty());
    let nearly = on_cards(MediaMode::Auto, card + tower_off.shortfall - (64 << 20));
    assert!(!nearly.encoder.as_ref().unwrap().vision_on(), "the named bytes are not too many");
    let roomy = on_cards(MediaMode::Auto, card + tower_off.shortfall + (64 << 20));
    assert!(roomy.encoder.as_ref().unwrap().vision_on() && roomy.hints.is_empty(), "{:?}", roomy.hints);

    for mtp_depth in [0usize, 3] {
        for vision_mode in [MediaMode::Off, MediaMode::Auto, MediaMode::Rtx(None)] {
            let report = input
                .plan(&make_opts(mtp_depth, vision_mode, ExpertSwapBoundary::Off))
                .unwrap();
            assert_eq!(
                report.runtime,
                Some(RuntimeStatus::Serving),
                "mtp={mtp_depth} vision={vision_mode:?}: {:?}",
                report.hints
            );
            assert!(
                report.fits && report.placement_supported && report.executable(),
                "2x RTX PRO 6000 --mtp {mtp_depth} vision={vision_mode:?} must fit and execute: {:?}",
                report.hints
            );
            assert_eq!(report.encoder.as_ref().is_some_and(|e| e.vision_on()), vision_mode != MediaMode::Off);
            let acc = report
                .fitq2
                .as_ref()
                .and_then(|f| f.resident_accounting.as_ref())
                .expect("FITQ 2.0 resident_accounting");
            assert_eq!(
                acc.other_bytes, 0,
                "FITQ 2.0 resident accounting other_bytes must be 0 (mtp={mtp_depth})"
            );
            let mem = report.memory_layout.as_ref().unwrap();
            for dev in &mem.devices {
                assert!(
                    dev.items
                        .iter()
                        .all(|i| !i.group.trim().is_empty() && !i.group.eq_ignore_ascii_case("other")),
                    "mtp={mtp_depth} vision={vision_mode:?} {}: unnamed/other item in {:?}",
                    dev.name(),
                    dev.items
                );
                assert!(
                    dev.used_bytes() <= dev.capacity_bytes,
                    "mtp={mtp_depth} vision={vision_mode:?} {}: used {} > capacity {}",
                    dev.name(),
                    dev.used_bytes(),
                    dev.capacity_bytes
                );
            }
            let rtx1 = mem.devices.iter().find(|d| d.name() == "rtx1").expect("rtx1");
            assert_eq!(
                rtx1.items.iter().any(|i| i.group.contains("MTP")),
                mtp_depth > 0,
                "mtp={mtp_depth}: rtx1 MTP residency items mismatch: {:?}",
                rtx1.items
            );
            assert!(
                rtx1.items
                    .iter()
                    .any(|i| i.group == "target vocabulary head cuBLAS workspace"),
                "InputRotated BF16 head must charge target vocabulary head cuBLAS workspace on head rank rtx1: {:?}",
                rtx1.items
            );
            assert!(
                !rtx1.items.iter().any(|i| {
                    i.group.contains("vocabulary head projection scratch")
                        || i.group.contains("half of the target vocabulary")
                }),
                "InputRotated BF16 head must not charge split-head or trellis head scratch: {:?}",
                rtx1.items
            );
        }
    }

    // Bank verification with mtp=true must verify all 4 quantized MTP dense geometries and fail
    // closed when PROGRAMS.json omits them.
    fn bank_req(manifest_path: &std::path::Path) -> Fitq2ProgramBankRequest<'_> {
        Fitq2ProgramBankRequest {
            manifest_path,
            rtx_gpus: 2,
            sparks: 0,
            onboard_layers: 36,
            mtp: true,
            decode_rows: 64,
            prefill_rows: 64,
            prefill_waves: 1,
            fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request::Exact,
            fitq_decode: Default::default(),
        }
    }
    let bank_report = verify_fitq2_program_bank(&cfg, &cat_tp2, &bank_req(&bank_manifest)).unwrap();
    assert!(bank_report.mtp_routed_manifests_verified > 0);
    let missing_mtp_err =
        verify_fitq2_program_bank(&cfg, &cat_tp2, &bank_req(&bank_without_mtp))
            .unwrap_err()
            .to_string();
    assert!(
        missing_mtp_err.contains("dense row_policy")
            && (missing_mtp_err.contains("[N=128, K=5632]")
                || missing_mtp_err.contains("[N=1024, K=5632]")
                || missing_mtp_err.contains("[N=1536, K=5632]")
                || missing_mtp_err.contains("[N=5632, K=1536]")),
        "missing MTP dense policy must fail closed cleanly: {missing_mtp_err}"
    );

    // 3. Fail-closed checks: EXPERT_SWAP_BOUNDARY=static|on refuses ragged packages on 2 coordinator GPUs
    //    (both with 0 Sparks and with active Sparks; 1-card ragged paging is covered by
    //    `ragged_packages_page_only_their_full_width_layers`).
    for bad_swap in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        for sparks in [0usize, 2] {
            let mut opts = plan_options(2, sparks, 16, 64);
            opts.vision = MediaMode::Off;
            let layout = opts.layout.as_mut().unwrap();
            layout.rtx_bytes = vec![PRO_TOTAL_BYTES; 2];
            if sparks > 0 {
                layout.spark_rank_bytes = vec![115u64 << 30; sparks];
            }
            layout.native_mtp_layers = 0;
            layout.decode_graphs = false;
            layout.host_cache_bytes = Some(0);
            layout.expert_swap_boundary = bad_swap;
            layout.workspace_manifest = Some(bank_manifest.clone());
            let r = input.plan(&opts).unwrap();
            assert!(
                !r.placement_supported,
                "EXPERT_SWAP_BOUNDARY={bad_swap} on 2xRTX+{sparks}xSpark ragged package must fail closed"
            );
            assert!(
                r.hints.iter().any(|h| h.what.contains("2 coordinator GPUs") && h.what.contains("ragged")),
                "expected 2-card ragged refusal hint for {bad_swap} ({sparks} sparks), got {:?}",
                r.hints
            );
        }
    }

    // 3b. Missing `-ragged` AOT exports must fail closed with a `--fitq-ragged` hint.
    let no_ragged_bank_dir = tempfile::tempdir().unwrap();
    let no_ragged_manifest = write_synthetic_nemochonk_fitq2_program_bank(
        no_ragged_bank_dir.path(),
        &cfg,
        &cat_tp2,
        &Fitq2BankFixtureOpts {
            rtx_worlds: vec![2],
            spark_worlds: vec![],
            include_mtp: false,
            include_ragged: Some(false),
            ..Default::default()
        },
    );
    let mut missing_ragged_opts = make_opts(0, MediaMode::Off, ExpertSwapBoundary::Off);
    missing_ragged_opts.layout.as_mut().unwrap().workspace_manifest = Some(no_ragged_manifest);
    let missing_ragged_report = input.plan(&missing_ragged_opts).unwrap();
    assert!(
        !missing_ragged_report.placement_supported && !missing_ragged_report.executable(),
        "missing -ragged AOT exports must fail closed"
    );
    assert!(
        missing_ragged_report.hints.iter().any(|h| {
            h.what.contains("m1-ragged") || h.what.contains("fitq-ragged")
        }),
        "missing -ragged refusal must mention -ragged / --fitq-ragged: {:?}",
        missing_ragged_report.hints
    );

    let mut spark_opts = plan_options(2, 2, 16, 64);
    spark_opts.vision = MediaMode::Off;
    {
        let layout = spark_opts.layout.as_mut().unwrap();
        layout.rtx_bytes = vec![PRO_TOTAL_BYTES; 2];
        layout.native_mtp_layers = 0;
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.workspace_manifest = Some(bank_manifest.clone());
    }
    // Leave both compact and full layers on the Sparks even when every layer fits on RTX.
    spark_opts.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(2));
    let spark_report = input.plan(&spark_opts).unwrap();
    assert!(spark_report.placement_supported && spark_report.executable(), "{:?}", spark_report.hints);
    assert_eq!(spark_report.fitq2.as_ref().unwrap().resident_accounting.as_ref().unwrap().other_bytes, 0);
    assert_device_owners_zero_other(&spark_report, "ragged Spark");

    // 4. Structural catalog fail-closed checks on tiny ragged NemoChonk fixture:
    //    (a) 128 * full_blocks != cfg.moe.expert_hidden_dim fails closed;
    //    (b) unlisted MoE sublayer uniformly shrunk below cfg.moe.expert_hidden_dim fails closed!
    let bad_full = tempfile::tempdir().unwrap();
    let tiny_cfg = write_real_package_ragged_nemochonk_snapshot(
        bad_full.path(),
        &tiny_params_json(),
        &|_sub_opt, e, full_blocks| if e == 0 { full_blocks - 1 } else { full_blocks },
        false,
        false,
        false,
        &|root| {
            // Shrink every expert of layer 3 to 3 blocks and claim full_blocks=5 != 4 (512/128).
            root["meta"][cuteafd_loader_io::formats::fitq2::RAGGED_FEATURE]["layers"]["3"]["full_blocks"] = json!(5);
        },
    );
    let bad_full_view = CheckpointView::select(bad_full.path(), CoreView::Original).unwrap();
    let bad_full_err = format!("{:#}", Fitq2Catalog::open(&tiny_cfg, &bad_full_view, 1).unwrap_err());
    assert!(bad_full_err.contains("full_blocks=5"), "{bad_full_err}");

    let unlisted_shrunk = tempfile::tempdir().unwrap();
    let tiny_cfg2 = write_real_package_ragged_nemochonk_snapshot(
        unlisted_shrunk.path(),
        &tiny_params_json(),
        &|_sub_opt, _e, full_blocks| full_blocks - 1, // ALL experts shrunk uniformly to 3 blocks!
        false,
        false,
        false,
        &|root| {
            // Remove ragged feature & summary so layer 3 is unlisted with uniform shrunk width 384 != 512.
            let meta = root["meta"].as_object_mut().unwrap();
            meta.remove("required_features");
            meta.remove(cuteafd_loader_io::formats::fitq2::RAGGED_FEATURE);
        },
    );
    let unlisted_view = CheckpointView::select(unlisted_shrunk.path(), CoreView::Original).unwrap();
    let unlisted_err = format!("{:#}", Fitq2Catalog::open(&tiny_cfg2, &unlisted_view, 1).unwrap_err());
    assert!(
        unlisted_err.contains("differs from expected [512, 256]")
            || unlisted_err.contains("differs from expected [256, 512]"),
        "unlisted uniformly shrunk MoE layer must fail against config expert_hidden_dim=512: {unlisted_err}"
    );
}

/// `#5572` `[IMPORTANT #2]` + `[NIT #2]` regression tests:
/// 1. Non-ragged NemoChonk `{gate_up [I_e, H], down [H, I_e]}` packages classify as `!spec.gated`
///    in BOTH `fitq2_startup_layer_specs` and `fitq2::startup_fill_specs`, pricing ONLY `Up` + `Down`
///    slots (no nonexistent `Gate` slot).
/// 2. Duplicate keys in companion `params.json` are rejected by BOTH `CheckpointView::select` AND
///    `NemoChonkConfig::read` (via the single shared companion-`params.json` resolver).
#[test]
fn non_ragged_ungated_gate_up_startup_fill_specs_and_duplicate_params_rejection() {
    use crate::families::nemochonk::fitq2;
    use cuteafd_core::expert_cache::{PlanarProjectionKind, PRIORITY_TIER_STANDARD};
    use cuteafd_loader_io::formats::fitq2::fitq2_marker_tile_bytes;
    use cuteafd_loader_placement::placement::expert_cache::fitq2_startup_layer_specs;
    use std::collections::BTreeSet;

    // 1. Non-ragged NemoChonk fixture using bare `gate_up` [I_e, H] + `down` [H, I_e].
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_real_package_ragged_nemochonk_snapshot(
        dir.path(),
        &tiny_params_json(),
        &|_sub_opt, _e, full_blocks| full_blocks, // non-ragged!
        false,
        false,
        false,
        &|_| {},
    );
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    assert!(view.fitq2().unwrap().ragged.is_none());

    let moe_sublayers: Vec<usize> = cfg
        .moe_blocks()
        .into_iter()
        .map(|b| cfg.blocks[b].mixer_sublayer)
        .collect();
    let raw_layers: Vec<(usize, String, u8, bool)> = moe_sublayers
        .iter()
        .map(|&sub| (sub, format!("layers.{sub}"), PRIORITY_TIER_STANDARD, false))
        .collect();

    let direct_specs = fitq2_startup_layer_specs(&view, &raw_layers, 1, 0).unwrap();
    let nemochonk_specs = fitq2::startup_fill_specs(&cfg, &view, &BTreeSet::new(), 1, 0).unwrap();
    assert_eq!(direct_specs, nemochonk_specs);
    assert_eq!(nemochonk_specs.len(), moe_sublayers.len());

    let hidden = cfg.moe.expert_latent_dim;
    let inter = cfg.moe.expert_hidden_dim;
    let tiles_per_proj = ((hidden / 16) * (inter / 16)) as u64;
    let expected_rot =
        (cfg.moe.num_experts as u64) * ((hidden as u64) * 2 * 2 + (inter as u64) * 2 * 2);
    for spec in &nemochonk_specs {
        assert!(!spec.gated, "layer {} must be ungated", spec.layer_id);
        assert_eq!(spec.rotation_bytes, expected_rot);
        assert_eq!(spec.experts.len(), cfg.moe.num_experts);
        for exp in &spec.experts {
            assert_eq!(
                exp.projections.len(),
                2,
                "ungated gate_up expert must price exactly 2 projections (Up + Down), not 3"
            );
            assert_eq!(exp.projections[0].projection, PlanarProjectionKind::Up);
            assert_eq!(exp.projections[1].projection, PlanarProjectionKind::Down);
            let want_up = tiles_per_proj
                * fitq2_marker_tile_bytes(exp.projections[0].code_marker).unwrap() as u64
                + (inter as u64) * 4;
            let want_down = tiles_per_proj
                * fitq2_marker_tile_bytes(exp.projections[1].code_marker).unwrap() as u64
                + (hidden as u64) * 4;
            assert_eq!(exp.projections[0].slot_bytes, want_up);
            assert_eq!(exp.projections[1].slot_bytes, want_down);
        }
    }

    // 2. Inject a duplicate key into companion `params.json`: BOTH `CheckpointView::select` AND
    //    `NemoChonkConfig::read` must reject it with `duplicate key`.
    let raw_params = std::fs::read_to_string(dir.path().join("params.json")).unwrap();
    let dup_params = raw_params.replacen(
        "\"dim\":",
        &format!("\"dim\":{},\"dim\":", cfg.dim),
        1,
    );
    assert_ne!(dup_params, raw_params);
    std::fs::write(dir.path().join("params.json"), dup_params).unwrap();

    let view_err = format!(
        "{:#}",
        CheckpointView::select(dir.path(), CoreView::Original).unwrap_err()
    );
    let cfg_err = format!("{:#}", NemoChonkConfig::read(dir.path()).unwrap_err());
    assert!(
        view_err.contains("duplicate key"),
        "CheckpointView::select must reject duplicate keys in params.json: {view_err}"
    );
    assert!(
        cfg_err.contains("duplicate key"),
        "NemoChonkConfig::read must reject duplicate keys in params.json: {cfg_err}"
    );
}

/// `#1614`/`#1629` real-package verification against the local SparkNest ragged NemoChonk-Flash
/// `3.4bpw-no-zeros @ a659b478` package:
/// - Exact `>=95%` (`RAGGED_FILLED_THRESHOLD_PCT`) hybrid split: **21 filled** + **15 ragged**
///   trunk MoE layers + **filled `mtp.0`** (`mtp_is_ragged == false`);
/// - Rank-asymmetric TP2 routed arenas (`rtx[0] != rtx[1]`, `other_bytes == 0`);
/// - End-to-end `2x RTX PRO 6000` (0 Sparks, BOTH `--mtp 0` and `--mtp 3` with native `fq6` MTP
///   pair projections) `PlanInput::plan` -> `Serving` with exact KV pool tokens & per-rank VRAM;
/// - Fail-closed on `EXPERT_SWAP_BOUNDARY != off` and missing `-ragged` AOT exports.
#[test]
fn real_sparknest_ragged_nemochonk_3p4bpw_2x_rtx_hybrid_dispatch_and_kv_pool() {
    use crate::families::nemochonk::fitq2::{plan_trunk_routed_staging, Fitq2Catalog};
    use cuteafd_core::expert_cache::ExpertSwapBoundary;
    use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
    use cuteafd_loader_plan::plan::{PlanInput, RuntimeStatus};

    let packages = [(
        "3.4bpw-no-zeros",
        "/mnt/sparknest/hf-home/hub/models--wrldsuksgo2mars--NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros/snapshots/a659b4786b26c18dcf028e117ac506f8d60a574d",
    )];

    for (label, raw_path) in packages {
        let path = Path::new(raw_path);
        if !path.join("fitq_manifest.json").is_file() {
            eprintln!("skipping {label}: SparkNest snapshot not mounted at {raw_path}");
            continue;
        }
        let cfg = NemoChonkConfig::read(path).unwrap();
        let view = CheckpointView::select(path, CoreView::Original).unwrap();
        let cat = Fitq2Catalog::open(&cfg, &view, 2).unwrap();

        assert!(cat.is_ragged, "{label}: expected ragged manifest");
        assert!(cat.has_mtp, "{label}: expected bundled MTP drafter");
        assert!(!cat.mtp_is_ragged, "{label}: mtp.0 keeps >=95% width and must stay ZeroFilledFull");

        let moe_sublayers: Vec<usize> = cfg
            .moe_blocks()
            .into_iter()
            .map(|b| cfg.blocks[b].mixer_sublayer)
            .collect();
        assert_eq!(moe_sublayers.len(), 36);
        let ragged_count = moe_sublayers.iter().filter(|&&s| cat.sublayer_is_ragged(s)).count();
        let filled_count = moe_sublayers.len() - ragged_count;
        assert_eq!(
            (filled_count, ragged_count),
            (21, 15),
            "{label}: expected exact 21 filled + 15 ragged trunk layers at 95% threshold"
        );
        assert_eq!(cat.trunk_ragged_modes(&cfg, 36), vec![false, true]);

        // Verify rank-asymmetric TP2 arenas & exact accounting on both ranks.
        let r0_plans = plan_trunk_routed_staging(&cfg, &cat, &view, 2, 0, false, ExpertTileOrder::InputMajor).unwrap();
        let r1_plans = plan_trunk_routed_staging(&cfg, &cat, &view, 2, 1, false, ExpertTileOrder::InputMajor).unwrap();
        let mut r0_ragged_bytes = 0u64;
        let mut r1_ragged_bytes = 0u64;
        let mut asymmetric_layers = 0usize;
        for &sub in &moe_sublayers {
            let p0 = &r0_plans[&sub];
            let p1 = &r1_plans[&sub];
            p0.verify_accounting().unwrap();
            p1.verify_accounting().unwrap();
            assert_eq!(p0.is_ragged(), cat.sublayer_is_ragged(sub));
            assert_eq!(p1.is_ragged(), cat.sublayer_is_ragged(sub));
            if p0.is_ragged() {
                assert!(p0.ragged_map.is_some() && p1.ragged_map.is_some());
                r0_ragged_bytes += p0.arena_bytes;
                r1_ragged_bytes += p1.arena_bytes;
                if p0.arena_bytes != p1.arena_bytes {
                    asymmetric_layers += 1;
                }
            } else {
                assert!(p0.ragged_map.is_none() && p1.ragged_map.is_none());
                assert_eq!(p0.arena_bytes, p1.arena_bytes);
            }
        }
        assert!(asymmetric_layers > 0, "{label}: expected rank-asymmetric TP2 ragged layers");

        let inv_routed = weights::routed_layers_fitq2(&cfg, &cat, &view, 2, 0).unwrap();
        let r0_total: u64 = inv_routed.iter().map(|l| l.rtx[0].bytes()).sum();
        let r1_total: u64 = inv_routed.iter().map(|l| l.rtx[1].bytes()).sum();
        assert_ne!(r0_total, r1_total, "{label}: expected asymmetric TP2 total routed bytes");

        // Full 2x RTX PRO 6000 (95.59 GiB each), 0 Sparks, BOTH --mtp 0 and --mtp 3 planning (#1629).
        let bank_dir = tempfile::tempdir().unwrap();
        let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
            bank_dir.path(),
            &cfg,
            &cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![2],
                spark_worlds: vec![2],
                include_mtp: true,
                ..Default::default()
            },
        );
        let input = PlanInput::open_with_families(path, crate::FAMILIES).unwrap();
        let mut opts = plan_options(2, 0, 16, 64);
        opts.vision = MediaMode::Off;
        {
            let layout = opts.layout.as_mut().unwrap();
            layout.rtx_bytes = vec![PRO_TOTAL_BYTES; 2];
            layout.native_mtp_layers = 0;
            layout.decode_graphs = false;
            layout.host_cache_bytes = Some(0);
            layout.workspace_manifest = Some(bank_manifest.clone());
        }
        for mtp_depth in [0usize, 3] {
            for decode_graphs in [true, false] {
                let mut run_opts = opts.clone();
                {
                    let layout = run_opts.layout.as_mut().unwrap();
                    layout.native_mtp_layers = mtp_depth;
                    layout.decode_graphs = decode_graphs;
                }
                let report = input.plan(&run_opts).unwrap();
                assert_eq!(
                    report.runtime,
                    Some(RuntimeStatus::Serving),
                    "{label} mtp={mtp_depth} graphs={decode_graphs}: {:?}",
                    report.hints
                );
                assert!(
                    report.fits && report.placement_supported && report.executable(),
                    "{label} mtp={mtp_depth} graphs={decode_graphs}: {:?}",
                    report.hints
                );
                assert_eq!(
                    report.speculator,
                    Some(if mtp_depth > 0 { "mtp" } else { "off" }),
                    "{label} mtp={mtp_depth}"
                );
                let acc = report.fitq2.as_ref().unwrap().resident_accounting.as_ref().unwrap();
                assert_eq!(acc.other_bytes, 0, "{label} mtp={mtp_depth}: other_bytes must be 0");
                let mem = report.memory_layout.as_ref().unwrap();
                let rtx0 = mem.devices.iter().find(|d| d.name() == "rtx0").unwrap();
                let rtx1 = mem.devices.iter().find(|d| d.name() == "rtx1").unwrap();
                for dev in &mem.devices {
                    assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
                    assert!(dev.used_bytes() <= dev.capacity_bytes);
                }
                assert_eq!(
                    rtx1.items.iter().any(|i| i.group.to_ascii_lowercase().contains("mtp")),
                    mtp_depth > 0,
                    "{label} mtp={mtp_depth}: rtx1 MTP items mismatch: {:?}",
                    rtx1.items
                );
                // Beside the drafter, attention layers move to card 0 and the pool holds a whole 1M context (#1634).
                let split = mem.notes.iter().find(|n| n.starts_with("DSA attention layers:"));
                assert_eq!(split.is_some(), mtp_depth > 0, "{label}: {split:?}");
                assert!(split.is_none_or(|s| !s.contains("(0 moved") && mem.pool_tokens > 1 << 20), "{label}: {} tokens, {split:?}", mem.pool_tokens);
                let gib = (1u64 << 30) as f64;
                eprintln!(
                    "REAL_SPARKNEST {label} (mtp={mtp_depth} decode_graphs={decode_graphs}): filled={filled_count} ragged={ragged_count} mtp_ragged={} \
                     asymmetric_layers={asymmetric_layers} pool_tokens={} \
                     rtx0_used={:.2}GiB/{:.2}GiB rtx1_used={:.2}GiB/{:.2}GiB \
                     rtx0_routed={:.3}GiB rtx1_routed={:.3}GiB r0_ragged={:.3}GiB r1_ragged={:.3}GiB other_bytes={}",
                    cat.mtp_is_ragged,
                    mem.pool_tokens,
                    rtx0.used_bytes() as f64 / gib,
                    rtx0.capacity_bytes as f64 / gib,
                    rtx1.used_bytes() as f64 / gib,
                    rtx1.capacity_bytes as f64 / gib,
                    r0_total as f64 / gib,
                    r1_total as f64 / gib,
                    r0_ragged_bytes as f64 / gib,
                    r1_ragged_bytes as f64 / gib,
                    acc.other_bytes,
                );
            }
        }

        let mut image_opts = opts.clone();
        image_opts.vision = MediaMode::Auto;
        image_opts.layout.as_mut().unwrap().native_mtp_layers = 3;
        let report = input.plan(&image_opts).unwrap();
        assert!(report.fits && report.executable(), "{label} mtp=3 vision=auto: {:?}", report.hints);
        assert!(report.encoder.as_ref().is_some_and(|e| e.vision_on()), "{label}: images stay on beside MTP");
        assert!(report.memory_layout.unwrap().pool_tokens > 1 << 20, "{label}: a whole 1M context with MTP and images");

        // Fail-closed checks on real package: EXPERT_SWAP_BOUNDARY=static|on, missing -ragged.
        for swap in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            let mut swap_opts = opts.clone();
            swap_opts.layout.as_mut().unwrap().expert_swap_boundary = swap;
            assert!(!input.plan(&swap_opts).unwrap().placement_supported, "{label}: swap={swap} must fail closed");
        }
        let mut spark_opts = plan_options(2, 2, 16, 64);
        spark_opts.vision = MediaMode::Off;
        {
            let layout = spark_opts.layout.as_mut().unwrap();
            layout.rtx_bytes = vec![PRO_TOTAL_BYTES; 2];
            layout.native_mtp_layers = 0;
            layout.decode_graphs = false;
            layout.host_cache_bytes = Some(0);
            layout.workspace_manifest = Some(bank_manifest.clone());
        }
        spark_opts.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(2));
        let spark_r = input.plan(&spark_opts).unwrap();
        assert!(spark_r.placement_supported && spark_r.executable(), "{label}: {:?}", spark_r.hints);
        assert_eq!(spark_r.fitq2.as_ref().unwrap().resident_accounting.as_ref().unwrap().other_bytes, 0);
        assert_device_owners_zero_other(&spark_r, label);

        let no_ragged_dir = tempfile::tempdir().unwrap();
        let no_ragged_manifest = write_synthetic_nemochonk_fitq2_program_bank(
            no_ragged_dir.path(),
            &cfg,
            &cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![2],
                spark_worlds: vec![],
                include_mtp: false,
                include_ragged: Some(false),
                ..Default::default()
            },
        );
        let mut no_ragged_opts = opts.clone();
        no_ragged_opts.layout.as_mut().unwrap().workspace_manifest = Some(no_ragged_manifest);
        assert!(!input.plan(&no_ragged_opts).unwrap().executable(), "{label}: missing -ragged must fail closed");
    }
}

/// `#1614` PR 3 `MTP=on` (`--mtp 3`) on `2x RTX PRO 6000` (0 Sparks) with a real-block-distribution
/// ragged NemoChonk-Flash fixture carrying BF16 MTP pair projections (matching `2.75bpw`):
/// - Exact **21 filled** (`>=95%`) + **15 ragged** (`<95%`, 13..=56 blocks) trunk layers + **filled `mtp.0`** (`>=95%`);
/// - Proves filled `mtp.0` coexists seamlessly with hybrid uniform + ragged trunk layers,
///   rank-asymmetric TP2 arenas, multi-package shared scratch, and `other_bytes == 0`.
#[test]
fn ragged_nemochonk_flash_real_block_distribution_mtp_on_2x_rtx_zero_other() {
    use crate::families::nemochonk::fitq2::Fitq2Catalog;
    use cuteafd_loader_plan::plan::{PlanInput, RuntimeStatus};

    // Real 15 ragged trunk sublayers on NemoChonk-Flash 3.4bpw (`<95%` kept width);
    // the remaining 21 trunk sublayers + mtp.0 keep `>=95%` width (`ZeroFilledFull`).
    const RAGGED_SUBLAYERS: [usize; 15] = [5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30, 33, 35, 37];

    let dir = tempfile::tempdir().unwrap();
    let cfg = write_real_package_ragged_nemochonk_snapshot(
        dir.path(),
        &flash_params_json(),
        &|sub_opt, e, full_blocks| match sub_opt {
            Some(sub) if RAGGED_SUBLAYERS.contains(&sub) => {
                // ~55-75% kept width with odd block counts to create rank-0/rank-1 TP2 asymmetry.
                13 + ((sub * 7 + e * 11) % (full_blocks - 12))
            }
            Some(_) => {
                // >= 95% kept width (54..=56 blocks -> ~98.2% kept) -> ZeroFilledFull.
                if e % 4 == 0 { full_blocks - 2 } else { full_blocks }
            }
            None => {
                // mtp.0: ~99.9% kept width -> ZeroFilledFull.
                if e == 0 { full_blocks - 1 } else { full_blocks }
            }
        },
        true,  // include_mtp
        false, // quantize_mtp_pair_proj = false (BF16 MTP pair projections matching 2.75bpw, enabling MTP=on!)
        true,  // include_vision
        &|_| {},
    );

    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let cat = Fitq2Catalog::open(&cfg, &view, 2).unwrap();
    assert!(cat.is_ragged);
    assert!(cat.has_mtp);
    assert!(!cat.mtp_is_ragged);
    assert_eq!(cat.trunk_ragged_sublayers.len(), 15);
    assert_eq!(cfg.moe_blocks().len() - cat.trunk_ragged_sublayers.len(), 21);
    assert_eq!(cat.trunk_ragged_modes(&cfg, 36), vec![false, true]);

    let bank_dir = tempfile::tempdir().unwrap();
    let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
        bank_dir.path(),
        &cfg,
        &cat,
        &Fitq2BankFixtureOpts {
            rtx_worlds: vec![2],
            spark_worlds: vec![],
            include_mtp: true,
            ..Default::default()
        },
    );

    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mut opts = plan_options(2, 0, 16, 64);
    opts.vision = MediaMode::Off;
    {
        let layout = opts.layout.as_mut().unwrap();
        layout.rtx_bytes = vec![PRO_TOTAL_BYTES; 2];
        layout.native_mtp_layers = 3;
        layout.decode_graphs = true;
        layout.host_cache_bytes = Some(0);
        layout.workspace_manifest = Some(bank_manifest);
    }
    let report = input.plan(&opts).unwrap();
    assert_eq!(report.runtime, Some(RuntimeStatus::Serving), "MTP=on 2x RTX: {:?}", report.hints);
    assert!(report.fits && report.placement_supported && report.executable(), "MTP=on 2x RTX: {:?}", report.hints);
    assert_eq!(report.speculator, Some("mtp"));
    let acc = report.fitq2.as_ref().unwrap().resident_accounting.as_ref().unwrap();
    assert_eq!(acc.other_bytes, 0);
    let mem = report.memory_layout.as_ref().unwrap();
    for dev in &mem.devices {
        assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
        assert!(dev.used_bytes() <= dev.capacity_bytes);
    }
    let rtx0 = mem.devices.iter().find(|d| d.name() == "rtx0").unwrap();
    let rtx1 = mem.devices.iter().find(|d| d.name() == "rtx1").unwrap();
    assert!(
        rtx1.items.iter().any(|i| i.group.to_ascii_lowercase().contains("mtp")),
        "MTP=on must admit MTP owners on head rank rtx1: {:?}",
        rtx1.items
    );
    let gib = (1u64 << 30) as f64;
    eprintln!(
        "MTP_ON_2X_RTX_RAGGED: filled=21 ragged=15 mtp_ragged=false pool_tokens={} \
         rtx0_used={:.2}GiB/{:.2}GiB rtx1_used={:.2}GiB/{:.2}GiB other_bytes={}",
        mem.pool_tokens,
        rtx0.used_bytes() as f64 / gib,
        rtx0.capacity_bytes as f64 / gib,
        rtx1.used_bytes() as f64 / gib,
        rtx1.capacity_bytes as f64 / gib,
        acc.other_bytes,
    );
}

/// OCR #5596 `[IMPORTANT #1]` regression test:
/// `Fitq2Catalog::resolve_decode` (`check_routed_decode_bank`) must track INT8 decode programs
/// per active ragged mode, return `NoInt8` (falling back to 16-bit under `EXL3_DECODE=auto`)
/// whenever ANY required mode lacks programs, fail closed on a partial ragged set, and NEVER
/// fall through to uniform-only `bank_a8_decode` for a mode requiring `-a8-decode-ragged`:
/// 1. Hybrid checkpoint (`modes == [false, true]`) with uniform `-a8-decode` only -> `Exact`.
/// 2. All-ragged checkpoint (`modes == [true]`) with uniform `-a8-decode` only -> `Exact`.
/// 3. Partial `-a8-decode-ragged` (e.g. `m1` only) -> hard error (not `NoInt8` fallback).
/// 4. Complete required modes -> `Int8`.
#[test]
fn ragged_routed_decode_auto_requires_each_active_mode_and_never_falls_through() {
    use crate::families::nemochonk::fitq2::Fitq2Catalog;
    use cuteafd_loader_io::Exl3Codebook;
    use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill::Policy};
    use cuteafd_loader_plan::plan::PlanInput;

    let nano = nano_params_json();
    let base_cfg = NemoChonkConfig::from_params(&nano).unwrap();
    let first_moe_sub = base_cfg.blocks[base_cfg.moe_blocks()[0]].mixer_sublayer;

    for (label, is_hybrid) in [("hybrid", true), ("all_ragged", false)] {
        let snap_dir = tempfile::tempdir().unwrap();
        let cfg = write_real_package_ragged_nemochonk_snapshot(
            snap_dir.path(),
            &nano,
            &|sub_opt, _e, full_blocks| match sub_opt {
                Some(sub) if is_hybrid && sub == first_moe_sub => full_blocks,
                Some(_) => full_blocks / 2,
                None => full_blocks,
            },
            false,
            false,
            false,
            &|_| {},
        );
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original).unwrap();
        let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
        let cat = Fitq2Catalog::open(&cfg, &view, 2).unwrap();
        let expected_modes = if is_hybrid { vec![false, true] } else { vec![true] };
        assert_eq!(cat.trunk_ragged_modes(&cfg, cfg.moe_blocks().len()), expected_modes, "{label}");

        // Build a program bank containing BOTH uniform and ragged A8 decode exports, then remove
        // all `-a8-decode-ragged` dirs so ONLY uniform `m{1,16,64}-a8-decode` exist.
        let bank_dir = tempfile::tempdir().unwrap();
        let manifest = write_synthetic_nemochonk_fitq2_program_bank(
            bank_dir.path(),
            &cfg,
            &cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![2],
                spark_worlds: vec![2],
                include_mtp: false,
                ..Default::default()
            },
        );
        add_synthetic_nemochonk_fitq2_a8_decode_exports(bank_dir.path(), &cfg, &cat);
        let pkg_name = Exl3Codebook::FitqF32.package_name(
            "nemochonk_nano",
            cat.routed_manifest.decoder_tiers(),
        );
        let rtx_layout = bank_dir.path().join("share/exl3").join(&pkg_name).join("rtx-tp2");

        // Complete bank resolves routed decode to INT8.
        let complete = cat
            .resolve_decode(&cfg, &input, fitq_decode::Request::AUTO, Some(&manifest), 2, 0, 64, false)
            .unwrap();
        assert_eq!(complete.decode.routed, Policy::Int8, "{label}: complete bank should select Int8");

        // One Spark can lack the compact set even when every RTX program is installed.
        let resolve_sparks = || {
            cat.resolve_decode(&cfg, &input, fitq_decode::Request::AUTO, Some(&manifest), 2, 2, 64, false)
        };
        assert_eq!(resolve_sparks().unwrap().decode.routed, Policy::Int8, "{label}");
        let spark = bank_dir.path().join("share/exl3").join(&pkg_name).join("tp2-rank1");
        let first = spark.join("m1-a8-decode-ragged/v41_exl3.json");
        let saved_first = std::fs::read(&first).unwrap();
        for cap in fitq_decode::ROUTED_CAPACITIES {
            std::fs::remove_file(spark.join(format!("m{cap}-a8-decode-ragged/v41_exl3.json"))).unwrap();
        }
        let missing = resolve_sparks().unwrap();
        assert_eq!(missing.decode.routed, Policy::Exact, "{label}");
        assert!(missing.why_exact.as_deref().is_some_and(|why| why.contains("tp2-rank1") && why.contains("-ragged")));
        std::fs::write(first, saved_first).unwrap();
        let partial = format!("{:#}", resolve_sparks().unwrap_err());
        assert!(partial.contains("only some of the INT8 decode programs"), "{label}: {partial}");

        // Save ragged A8 decode manifests, then remove all `-a8-decode-ragged` exports.
        let mut saved_ragged = Vec::new();
        for cap in fitq_decode::ROUTED_CAPACITIES {
            let p = rtx_layout.join(format!("m{cap}-a8-decode-ragged/v41_exl3.json"));
            saved_ragged.push((p.clone(), std::fs::read(&p).unwrap()));
            std::fs::remove_file(&p).unwrap();
        }

        // Uniform `-a8-decode` alone MUST return NoInt8 -> AUTO falls back to Exact (16-bit).
        let uniform_only = cat
            .resolve_decode(&cfg, &input, fitq_decode::Request::AUTO, Some(&manifest), 2, 0, 64, false)
            .unwrap();
        assert_eq!(
            uniform_only.decode.routed,
            Policy::Exact,
            "{label}: missing -a8-decode-ragged must fall back to Exact under AUTO, got {:?}",
            uniform_only
        );
        assert!(
            uniform_only.why_exact.as_deref().is_some_and(|w| w.contains("-a8-decode-ragged")),
            "{label}: why_exact should name missing -a8-decode-ragged: {:?}",
            uniform_only.why_exact
        );

        // Partial `-a8-decode-ragged` (only m1 present) MUST fail closed (NOT silently fall back).
        std::fs::write(&saved_ragged[0].0, &saved_ragged[0].1).unwrap();
        let partial_err = format!(
            "{:#}",
            cat.resolve_decode(&cfg, &input, fitq_decode::Request::AUTO, Some(&manifest), 2, 0, 64, false)
                .unwrap_err()
        );
        assert!(
            partial_err.contains("only some of the INT8 decode programs"),
            "{label}: partial ragged A8 decode bank must fail closed, got: {partial_err}"
        );

        // Restore all `-a8-decode-ragged` exports.
        for (p, bytes) in &saved_ragged[1..] {
            std::fs::write(p, bytes).unwrap();
        }
        // For all-ragged checkpoints, deleting uniform `-a8-decode` still resolves to INT8
        // (only ragged mode is active); for hybrid checkpoints, deleting uniform `-a8-decode`
        // cleanly falls back to Exact.
        for cap in fitq_decode::ROUTED_CAPACITIES {
            std::fs::remove_file(rtx_layout.join(format!("m{cap}-a8-decode/v41_exl3.json"))).unwrap();
        }
        let ragged_only = cat
            .resolve_decode(&cfg, &input, fitq_decode::Request::AUTO, Some(&manifest), 2, 0, 64, false)
            .unwrap();
        if is_hybrid {
            assert_eq!(
                ragged_only.decode.routed,
                Policy::Exact,
                "hybrid checkpoint missing uniform -a8-decode must fall back to Exact"
            );
        } else {
            assert_eq!(
                ragged_only.decode.routed,
                Policy::Int8,
                "all-ragged checkpoint with complete -a8-decode-ragged must select Int8"
            );
        }
    }
}

/// The card and two Sparks of the direct expert paging admissions, without whole layers on the card.
#[cfg(test)]
fn swap_admission_inputs() -> (crate::placement::families::nemochonk::Settings, Vec<cuteafd_loader_placement::placement::planner::Budget>) {
    use crate::placement::families::nemochonk as recipe;
    use cuteafd_loader_placement::placement::planner as p;
    use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill};

    let settings = recipe::Settings {
        context: p::Context::resolve(262_144, Some(262_144)),
        pool: Some(262_144),
        target: None,
        slots: 16,
        marks: 2,
        decode_rows: 64,
        device_sampling: true,
        prefill: p::PrefillShape { rows: 2752, waves: 3 },
        kv: NemoChonkKvFormats::DEFAULT,
        onboard: p::Pin::Exact(0),
        mtp: false,
        vision: MediaMode::Off,
        vision_replicas: 1,
        vision_peer_ranks: None,
        media_cache_bytes: 0,
        graphs: false,
        host_prefix: None,
        replies: Default::default(),
        weight_limit: None,
        peer_diagnostics: false,
        rtx_expert_workspace: None,
        mtp_expert_workspace: None,
        fitq_prefill: fitq_prefill::Request::Auto,
        fitq_decode: fitq_decode::Decode::EXACT,
        trellis_scratch: None,
        head_trellis_scratch: None,
        mtp_trellis_scratch: None,
        spark_exl3_workspaces: None,
        partial_expert_cache: None,
        dmabuf_kv: false,
        kv_tier_host: None,
    };
    let budgets = vec![
        recipe::planned_budget(0, PRO_TOTAL_BYTES),
        recipe::spark_budget(0, 115u64 << 30),
        recipe::spark_budget(1, 115u64 << 30),
        p::Budget {
            id: "host".into(),
            locations: vec![p::Location::HOST, p::Location::PINNED],
            physical_bytes: 256u64 << 30,
            logical_bytes: 256u64 << 30,
            headroom: 26u64 << 30,
            baseline: p::Baseline::Sampled {
                free: 200u64 << 30,
                phase: p::Phase::Load,
                source: "test".into(),
            },
        },
    ];
    (settings, budgets)
}

#[test]
fn mixed_spark_pool_counts_remote_slots_with_a_compact_tail() {
    use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
    use crate::families::nemochonk::fitq2::{startup_fill_specs, Fitq2Catalog};
    use crate::placement::families::nemochonk::spark_pool::SparkPool;
    use crate::plan::families::nemochonk::header_inventory_for;
    use cuteafd_core::expert_cache::{plan_balanced_static_startup_fill, ExpertSwapBoundary, PlanarPoolKey, StartupFillBudget};
    use cuteafd_loader_plan::plan::PlanInput;

    // Pin 15 compact and five full-width layers. A compact final layer means
    // every movable scale region has trailing alignment padding.
    let params = flash_params_json();
    let cfg = NemoChonkConfig::from_params(&params).unwrap();
    let ids: Vec<_> = cfg.moe_blocks().into_iter().map(|b| cfg.blocks[b].mixer_sublayer).collect();
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_ragged_snapshot_with_down_shift(
        dir.path(), &params, &|sub, e, full| match sub {
            Some(id) if ids[..15].contains(&id) || Some(&id) == ids.last() => 13 + e % (full - 20),
            _ => full,
        }, true, false, false, &|_| {}, 1,
    );
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let catalog = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
    let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
    let inv = header_inventory_for(&cfg, &input, catalog.core_mode, false, 1, 2).unwrap();
    let pinned = ids[..20].iter().copied().collect();
    let specs = startup_fill_specs(&cfg, &view, &pinned, 1, 0).unwrap();
    let fill = plan_balanced_static_startup_fill(&specs, &StartupFillBudget {
        boundary: ExpertSwapBoundary::Static, cache_bytes: 32 << 30,
        per_layer_local_cap: 12, arena_alignment_bytes: 256, exec_workspace_bytes: 0,
        decode_lanes: 1, split_work_bytes: 0,
    }, None).unwrap();
    assert_eq!(fill.pinned_layer_count, 5);
    let pool = SparkPool::complete(&view, ExpertTileOrder::InputMajor, &cfg, &inv, pinned.len(), &fill, &specs, None).unwrap();
    let complete = pool.propose(&[u64::MAX; 2]).unwrap();
    let capped = pool.propose(&[u64::MAX, complete.ranks[1].backing_bytes - 1]).unwrap();
    assert!(complete.card_only.is_empty());
    assert!(!capped.card_only.is_empty());
    assert!(capped.card_only.iter().all(|(id, _)| ids[20..ids.len() - 1].contains(id)));

    // Both TP halves own the same full-width experts. Count their projections
    // directly from the unpinned card specs, excluding only actual removals.
    let tail = inv.routed.last().unwrap();
    assert!(tail.is_ragged);
    for proposal in [&complete, &capped] {
        let mut expected = std::collections::BTreeMap::new();
        for spec in specs.iter().filter(|s| !pinned.contains(&s.layer_id)) {
            for expert in &spec.experts {
                if proposal.card_only.contains(&(spec.layer_id, expert.expert_id)) {
                    continue;
                }
                for p in &expert.projections {
                    let key = PlanarPoolKey { projection: p.projection, code_marker: p.code_marker };
                    *expected.entry(key).or_insert(0usize) += 1;
                }
            }
        }
        assert_eq!(proposal.ranks.len(), 2);
        for (rank, priced) in proposal.ranks.iter().enumerate() {
            let counts = priced.planes.iter().map(|(&key, plane)| (key, plane.resident)).collect::<std::collections::BTreeMap<_, _>>();
            assert_eq!(counts, expected, "Spark {rank}");
            assert_eq!(priced.compact, tail.compact_spark[rank].counts);
        }
    }
}

/// A16 pages full-width layers. INT8 also pages compact layers by width class.
#[test]
fn ragged_packages_page_by_width_class() {
    use crate::families::nemochonk::fitq2::{
        startup_fill_specs, verify_fitq2_program_bank_with_partial, Fitq2Catalog, Fitq2ProgramBankRequest,
    };
    use crate::families::nemochonk::workspace;
    use crate::placement::families::nemochonk as recipe;
    use crate::plan::families::nemochonk::header_inventory_for;
    use cuteafd_core::expert_cache::{ExpertPrefillOnCard, ExpertSwapBoundary};
    use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
    use cuteafd_loader_placement::placement::{expert_cache::fitq2_startup_layer_specs, planner as p, OnboardSetting};
    use cuteafd_loader_plan::plan::{PlanInput, PlanReport};

    // As in the published packages: the first 15 routed layers are compact, the other 21 keep nearly all of their width.
    let write = |blocks: &dyn Fn(Option<usize>, usize, usize) -> usize| {
        let dir = tempfile::tempdir().unwrap();
        let cfg = write_ragged_snapshot_with_down_shift(
            dir.path(), &flash_params_json(), blocks, true, false, true, &|_| {}, 1,
        );
        (dir, cfg)
    };
    let (dir, cfg) = write(&|sub, e, full| match sub {
        Some(sub) if sub < 40 && e == 0 => 1, // rank 1 keeps FC2 scales even with no tiles
        Some(sub) if sub < 40 => 13 + (sub * 7 + e * 11) % (full - 20),
        _ => full - usize::from(e % 7 == 0),
    });
    let (even_dir, _) = write(&|_, _, full| full);
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let even = CheckpointView::select(even_dir.path(), CoreView::Original).unwrap();
    let sublayers: Vec<usize> = cfg.moe_blocks().into_iter().map(|b| cfg.blocks[b].mixer_sublayer).collect();
    let (compact, full) = sublayers.split_at(15);
    assert!(compact[14] < 40 && full[0] >= 40 && full.len() == 21, "{sublayers:?}");

    // The slots of a full-width layer are those of a package without pruned experts, whatever its records hold.
    let none = std::collections::BTreeSet::new();
    let specs = startup_fill_specs(&cfg, &view, &none, 1, 0).unwrap();
    let even_specs = startup_fill_specs(&cfg, &even, &none, 1, 0).unwrap();
    assert_eq!(specs.iter().map(|spec| spec.layer_id).collect::<Vec<_>>(), full);
    assert_eq!(specs, even_specs[15..]);
    // TP1 staging prices compact slots separately from the A16 helper above.
    let inputs = compact.iter().map(|&id| (id, format!("layers.{id}"), 1, false)).collect::<Vec<_>>();
    assert!(fitq2_startup_layer_specs(&view, &inputs, 2, 0).is_err());
    let prices = fitq2_startup_layer_specs(&view, &inputs, 1, 0).unwrap();
    assert_eq!(prices.len(), compact.len());
    for (price, dense) in prices.iter().zip(&even_specs) {
        assert_eq!(price.layer_id, dense.layer_id);
        assert_eq!(price.rotation_bytes, dense.rotation_bytes);
        assert_eq!(price.per_layer_fixed_bytes - dense.per_layer_fixed_bytes,
            (12 * dense.experts.len() as u64).next_multiple_of(256));
        let bytes = |spec: &cuteafd_core::expert_cache::StartupLayerSpec| {
            spec.experts.iter().flat_map(|e| &e.projections).map(|p| p.slot_bytes).sum::<u64>()
        };
        assert!(bytes(price) < bytes(dense), "compact layer {}", price.layer_id);
    }

    let bank = tempfile::tempdir().unwrap();
    let catalog = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
    let manifest = write_synthetic_nemochonk_fitq2_program_bank(bank.path(), &cfg, &catalog, &Fitq2BankFixtureOpts {
        rtx_worlds: vec![1],
        spark_worlds: vec![2],
        include_mtp: true,
        routed_layout: Some("option_c_input_major"),
        ..Default::default()
    });
    let plan = |view: &CheckpointView, boundary, onboard, pool| {
        let mut opts = plan_options(1, 2, 16, 64);
        opts.vision = MediaMode::Off;
        let layout = opts.layout.as_mut().unwrap();
        layout.spark_rank_bytes = vec![115u64 << 30; 2];
        layout.native_mtp_layers = 3;
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.pool_tokens = pool;
        layout.onboard = Some(onboard);
        layout.expert_swap_boundary = boundary;
        layout.workspace_manifest = Some(manifest.clone());
        PlanInput::open_view_with_families(view, crate::FAMILIES).unwrap().plan(&opts).unwrap()
    };
    let good = |label: &str, report: &PlanReport| {
        assert!(report.fits && report.placement_supported && report.executable(), "{label}: {:?}", report.hints);
        assert_eq!(report.fitq2.as_ref().unwrap().resident_accounting.as_ref().unwrap().other_bytes, 0, "{label}");
        assert_device_owners_zero_other(report, label);
    };
    let note = |report: &PlanReport| report.memory_layout.as_ref().unwrap().notes.iter()
        .find(|note| note.contains("EXPERT_SWAP_BOUNDARY")).cloned().unwrap_or_default();
    let on_card = |report: &PlanReport, group: &str| report.memory_layout.as_ref().unwrap().devices[0].items.iter()
        .filter(|item| item.group.contains(group)).map(|item| item.bytes).sum::<u64>();
    let number = |note: &str, key: &str| -> u64 {
        let tail = &note[note.find(key).unwrap_or_else(|| panic!("{key} in {note}")) + key.len()..];
        tail[..tail.find(|c: char| !c.is_ascii_digit()).unwrap_or(tail.len())].parse().unwrap()
    };

    let off = plan(&view, ExpertSwapBoundary::Off, OnboardSetting::Auto, None);
    good("off", &off);
    assert_eq!(note(&off), "");
    let pool = off.memory_layout.as_ref().unwrap().pool_tokens;
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let warning = |sparks| crate::families::nemochonk::fitq2::expert_swap_unqualified_warning(
            &cfg, boundary, 1, sparks, false, true,
        );
        assert!(warning(2).is_some());
        assert!(warning(4).is_some_and(|w| w.cell.ends_with("/compact-layers")));

        // The compact layers stay on the Sparks.
        let label = format!("{boundary}");
        let paged = plan(&view, boundary, OnboardSetting::Auto, None);
        good(&label, &paged);
        let text = note(&paged);
        assert!(text.contains("pinned_layers=0, partial_layers=21,"), "{text}");
        assert_eq!(paged.memory_layout.as_ref().unwrap().pool_tokens, pool, "{label}: the KV pool comes first");
        assert!(number(&text, "cached_experts=") > 21 * 64, "{text}");
        assert!(paged.unqualified_work_warnings.iter().any(|w| w.area == "expert_swap_boundary"), "{label}: compact paging is unqualified");

        // Asked for by number, they are whole on the card, which then needs the prefill rows and both program packages.
        let label = format!("{boundary}, 15 layers on the card");
        let pinned = plan(&view, boundary, OnboardSetting::Layers(15), Some(262_144));
        good(&label, &pinned);
        let text = note(&pinned);
        assert!(text.contains("pinned_layers=15, partial_layers=21,"), "{text}");
        let open = plan(&view, boundary, OnboardSetting::Layers(0), Some(262_144));
        good(&label, &open);
        let scratch = |view, layers| on_card(&plan(view, boundary, OnboardSetting::Layers(layers), Some(262_144)), "onboarded RTX routed-expert scratch");
        assert!(scratch(&view, 0) > 0, "{label}");
        assert_eq!(scratch(&view, 0), scratch(&even, 0), "{label}: no compact layer on the card, no ragged program");
        assert!(scratch(&view, 15) > scratch(&even, 15), "{label}: the ragged programs need their own room");
        assert!(scratch(&even, 15) > scratch(&even, 0), "{label}: whole layers prefill on the card");

        // No room left: the pool of the default without whole layers on the card takes all of it.
        let most = plan(&view, ExpertSwapBoundary::Off, OnboardSetting::Layers(0), None);
        let most = most.memory_layout.as_ref().unwrap().pool_tokens;
        let tight = plan(&view, boundary, OnboardSetting::Layers(0), Some(most));
        good(&format!("{boundary}, full pool"), &tight);
        let text = note(&tight);
        assert!(text.contains("insufficient card VRAM") && text.contains("kept whole-layer placement"), "{text}");
    }

    // Check every class against the manifest. Swapping Up and Down markers preserves
    // the total bytes, so the planner's staging self-check alone cannot detect it.
    use cuteafd_core::expert_cache::{PlanarPoolKey, PlanarProjectionKind::{Down, Up}};
    use cuteafd_core::tp_units::{fitq_expert_group, fitq_spark_split};
    use cuteafd_loader_io::formats::fitq2::Kind;
    let input = PlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
    let fitq = view.fitq2().unwrap();
    let checked_inventory = |sparks| {
        let inv = header_inventory_for(&cfg, &input, catalog.core_mode, false, 1, sparks).unwrap();
        let split = fitq_spark_split(sparks, cfg.moe.expert_hidden_dim).unwrap();
        for layer in &inv.routed {
            if !layer.is_ragged {
                assert!(layer.compact_spark.is_empty());
                continue;
            }
            let prefix = format!("layers.{}", layer.sublayer);
            let summary = fitq.ragged_layer(&prefix).unwrap();
            assert_eq!(layer.compact_spark.len(), sparks);
            for (rank, slots) in layer.compact_spark.iter().enumerate() {
                let (ep, tp) = split.rank_coords(rank).unwrap();
                let mut expected = std::collections::BTreeMap::new();
                for e in 0..cfg.moe.num_experts {
                    if fitq_expert_group(e, cfg.moe.num_experts, split.ep).unwrap().ep_rank != ep {
                        continue;
                    }
                    let blocks = summary.expert_blocks(e).unwrap();
                    let offset = (tp + split.tp - e % split.tp) % split.tp;
                    let local = blocks / split.tp + usize::from(offset < blocks % split.tp);
                    let marker = |suffix: &str| {
                        let name = format!("{prefix}.experts.{e}.{suffix}");
                        let Kind::Linear { marker, .. } = fitq.records[&name].kind else { panic!("{name}") };
                        marker
                    };
                    let (up, down) = (marker("gate_up"), marker("down"));
                    assert_ne!(up, down);
                    for (projection, code_marker) in [(Up, up), (Down, down)] {
                        let key = PlanarPoolKey { projection, code_marker };
                        *expected.entry((key, local)).or_insert(0usize) += 1;
                    }
                }
                assert_eq!(slots.counts, expected, "{prefix} rank {rank}/{sparks}");
                assert_eq!(slots.bytes(cfg.moe.expert_latent_dim).unwrap(), layer.spark[rank].bytes());
            }
        }
        inv
    };
    for sparks in [1, 3, 4, 6, 8] {
        checked_inventory(sparks);
    }
    let inv = checked_inventory(2);
    // Every paged layer learns from the admitted split whether it may run INT8 prefill programs.
    assert_ne!(inv.routed[0].spark[0], inv.routed[0].spark[1]);
    for (boundary, whole, prefill_on_card) in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On].into_iter()
        .flat_map(|boundary| [0, 15].map(|whole| (boundary, whole)))
        .flat_map(|(boundary, whole)| [ExpertPrefillOnCard::None, ExpertPrefillOnCard::All].map(|on| (boundary, whole, on)))
    {
        let label = format!("{boundary}, {whole} whole layers, {prefill_on_card}");
        let (mut settings, budgets) = swap_admission_inputs();
        settings.onboard = p::Pin::Exact(whole);
        let swap = recipe::ExpertSwapOptions { boundary, prefill_on_card, budget_bytes: None, ranking: None, saved_use: None };
        let workspace_for = |rows: usize, _| workspace::rtx_exl3_workspace_parts_for_backend(
            &cfg, cfg.moe.expert_hidden_dim as u64, rows as u64,
            &inv.routed_backend, cuteafd_loader_placement::plan::fitq_decode::Policy::Exact.into());
        let admitted = recipe::admit_with_boundary(&cfg, &catalog, &view, &inv, settings.clone(), budgets.clone(),
            ExpertTileOrder::InputMajor, &swap, workspace_for).unwrap();
        let cache = admitted.partial_expert_cache.as_ref().unwrap_or_else(|| panic!("{label}: no expert cache"));
        let pool = admitted.spark_pool.as_ref().unwrap();
        let estimate = admitted.estimate_spark_pool(&[u64::MAX; 2]).unwrap();
        assert!(estimate.physical.is_empty());
        assert_eq!(estimate.facts, admitted.solved.facts);
        assert_eq!(estimate.phases, admitted.solved.phases);
        let complete = estimate.proposal;
        assert!(complete.card_only.is_empty());
        for (rank, priced) in complete.ranks.iter().enumerate() {
            let mut expected = std::collections::BTreeMap::new();
            for layer in &inv.routed[whole as usize..compact.len()] {
                for (&class, &count) in &layer.compact_spark[rank].counts {
                    *expected.entry(class).or_insert(0usize) += count;
                }
            }
            assert_eq!(priced.compact, expected, "{label}: Spark {rank}");
        }
        if whole == 0 && boundary == ExpertSwapBoundary::On && prefill_on_card == ExpertPrefillOnCard::All {
            let caps = [complete.ranks[0].backing_bytes - (64 << 20), u64::MAX];
            let estimate = admitted.estimate_spark_pool(&caps).unwrap();
            assert_eq!(estimate.physical.len(), 2);
            let compact_removal = [(compact[0], 0)].into();
            let err = cuteafd_loader_placement::formats::fitq2::spark_pool_layout(
                &view, 2, 0, ExpertTileOrder::InputMajor, cfg.moe.num_experts, &compact[..1], &compact_removal,
            ).unwrap_err();
            assert!(err.to_string().contains("compact Spark slots must remain complete"));
            for layout in &estimate.physical {
                for id in compact {
                    assert!(layout.resident.layers()[id].is_ragged());
                }
            }
            assert!(!estimate.proposal.card_only.is_empty());
            let mut expected = admitted.solved.phases.clone();
            // TP1 stages both full Spark streams, including Direct fragments.
            // Price the largest eligible pair, even if it survived this cap.
            use cuteafd_loader_placement::placement::expert_cache::fitq2_spark_share_bytes_for_codes;
            let mut largest = 0;
            for spec in &specs {
                for &expert in &cache.plan.layer(spec.layer_id).unwrap().resident_experts {
                    let pair = &spec.experts[expert].projections;
                    let share = fitq2_spark_share_bytes_for_codes(
                        cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim, 2, false,
                        pair[0].code_marker, pair[1].code_marker,
                    ).unwrap();
                    largest = largest.max(2 * share);
                }
            }
            let raw = largest.next_multiple_of(4096) + 4096;
            for (group, location, budget, bytes) in [
                ("experts/writeback-area", p::Location::coordinator(0), "rtx0", raw),
                ("experts/writeback-words", p::Location::PINNED, "host", 4096),
            ] {
                let mut roots = estimate.facts.allocations.iter().filter(|a| a.group == group);
                let owner = roots.next().unwrap();
                assert!(roots.next().is_none() && owner.view.is_none());
                assert_eq!((owner.location, owner.bytes), (location, bytes));
                for row in expected.iter_mut().filter(|row| row.budget == budget) {
                    row.owned += bytes;
                }
                let peak = expected.iter().filter(|r| r.budget == budget)
                    .map(|r| r.owned + r.opaque).max().unwrap();
                let mut short = admitted.clone();
                let limit = short.solved.budgets.iter_mut().find(|b| b.id == budget).unwrap();
                limit.logical_bytes = limit.physical_bytes.min(limit.logical_bytes)
                    - (limit.available().unwrap() - peak) - 1;
                let err = short.estimate_spark_pool(&caps).unwrap_err();
                assert!(matches!(err.downcast_ref::<p::Refusal>(),
                    Some(p::Refusal::Capacity { budget: id, .. }) if id == budget), "{err:#}");
            }
            for (rank, (before, after)) in complete.ranks.iter().zip(&estimate.proposal.ranks).enumerate() {
                let id = format!("nemochonk.spark{rank}.experts.0");
                let owners = &estimate.facts.allocations;
                let backing = owners.iter().find(|a| a.id == id).unwrap();
                assert_eq!(backing.bytes, after.backing_bytes);
                assert_eq!(backing.shape, [backing.bytes]);
                use cuteafd_core::memory_layout::Category;
                let w = after.writeback.as_ref().unwrap();
                let driver = cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(w.repack_bytes);
                assert_eq!(w.landing_bytes, (w.stride + 8).next_multiple_of(2 << 20));
                assert_eq!(w.registration_bytes, (w.landing_bytes / 4096 * 136).next_multiple_of(4096));
                for (name, bytes, category) in [
                    ("repack", w.repack_bytes, Category::Workspace),
                    ("landing", w.landing_bytes, Category::Transport),
                    ("registration", w.registration_bytes, Category::Transport),
                ] {
                    let owner = owners.iter().find(|a| a.id == format!("{id}.migration.{name}")).unwrap();
                    assert_eq!((owner.bytes, owner.category, owner.location), (bytes, category, backing.location));
                    assert!(owner.view.is_none());
                    let mapping = estimate.facts.driver_page_tables.iter().find(|m| m.backing == owner.id);
                    assert_eq!(mapping.map(|m| m.bytes()), (name == "repack").then_some(driver));
                }
                for (root, part, offset, bytes) in [
                    ("repack", "image", 0, w.stride),
                    ("landing", "image", 0, w.stride),
                    ("landing", "ready", w.repack_bytes, 8),
                ] {
                    let backing = format!("{id}.migration.{root}");
                    let view = owners.iter().find(|a| a.id == format!("{backing}.{part}.0")).unwrap();
                    assert_eq!(view.view, Some(p::View { backing, offset }));
                    assert_eq!((view.bytes, view.slot), (bytes, Some(0)));
                }
                for row in expected.iter_mut().filter(|row| row.budget == format!("spark{rank}")) {
                    row.owned -= before.backing_bytes - after.backing_bytes;
                    row.owned += w.repack_bytes + w.landing_bytes + w.registration_bytes;
                    row.opaque -= before.driver_bytes - after.driver_bytes;
                    row.opaque += driver;
                }
            }
            assert_eq!(estimate.phases, expected);
            let mut invalid = estimate.facts.clone();
            let word = invalid.allocations.iter_mut()
                .find(|a| a.id.ends_with(".migration.landing.ready.0")).unwrap();
            let ready_view = word.view.as_mut().unwrap();
            let bytes = estimate.facts.allocations.iter().find(|a| a.id == ready_view.backing).unwrap().bytes;
            ready_view.offset = bytes;
            assert!(matches!(p::evaluate(&invalid, &admitted.solved.budgets), Err(p::Refusal::InvalidFact(_))));
            // The exact capped peak fits with the original export and registration owners.
            // One byte less must fail even though the arena cap alone is satisfied.
            let peak = expected.iter().filter(|row| row.budget == "spark0").map(|row| row.owned + row.opaque).max().unwrap();
            let mut tight = admitted.clone();
            let index = tight.solved.budgets.iter().position(|b| b.id == "spark0").unwrap();
            let budget = &mut tight.solved.budgets[index];
            budget.logical_bytes -= budget.available().unwrap() - peak;
            tight.estimate_spark_pool(&caps).unwrap();
            assert!(tight.estimate_spark_pool(&[u64::MAX; 2]).is_err());
            tight.solved.budgets[index].logical_bytes -= 1;
            let err = tight.estimate_spark_pool(&caps).unwrap_err();
            assert!(matches!(err.downcast_ref::<p::Refusal>(), Some(p::Refusal::Capacity { budget, .. }) if budget == "spark0"));
            // Discovery must work even when the real Spark cannot hold all experts.
            // Test a sampled physical limit and a distinct forecast logical limit.
            let estimate_pinned = |budgets: &[p::Budget]| recipe::spark_pool::estimate_pinned(
                &cfg, &catalog, &view, &inv, settings.clone(), budgets, ExpertTileOrder::InputMajor,
                &swap, &caps, workspace_for);
            for sampled in [false, true] {
                let mut limits = budgets.clone();
                let budget = &mut limits[index];
                budget.logical_bytes = peak + budget.headroom;
                if sampled {
                    budget.physical_bytes = budget.logical_bytes + 12345;
                    budget.logical_bytes = budget.physical_bytes;
                    budget.baseline = p::Baseline::Sampled {
                        free: budget.physical_bytes - 12345, phase: p::Phase::Load, source: "Spark test".into(),
                    };
                }
                assert_eq!(budget.available().unwrap(), peak);
                // The peer has no explicit arena cap but shares the TP removals.
                let peer = limits.iter_mut().find(|b| b.id == "spark1").unwrap();
                let peer_peak = expected.iter().filter(|r| r.budget == "spark1")
                    .map(|r| r.owned + r.opaque).max().unwrap();
                peer.logical_bytes = peer_peak + peer.headroom;
                let rejected = recipe::admit_with_boundary(&cfg, &catalog, &view, &inv, settings.clone(),
                    limits.clone(), ExpertTileOrder::InputMajor, &swap, workspace_for).unwrap_err();
                assert!(format!("{rejected:#}").contains("spark"), "{rejected:#}");
                let candidate = estimate_pinned(&limits).unwrap();
                if !sampled {
                    let automatic = recipe::spark_pool::estimate(&cfg, &catalog, &view, &inv,
                        recipe::Settings { onboard: p::Pin::Auto, ..settings.clone() }, &limits,
                        ExpertTileOrder::InputMajor, &swap, &caps, workspace_for).unwrap();
                    assert_eq!(automatic.pinned_layers, 0);
                    assert_eq!(automatic.pool_tokens, admitted.solved.pool_tokens);
                    assert_eq!(automatic.facts, candidate.facts);
                    assert_eq!(automatic.phases, candidate.phases);
                }
                assert_eq!(candidate.proposal, estimate.proposal);
                assert_eq!(candidate.facts, estimate.facts);
                assert_eq!(candidate.phases, p::evaluate(&estimate.facts, &limits).unwrap());
                let mut short = limits.clone();
                short[index].logical_bytes -= 1;
                let err = estimate_pinned(&short).unwrap_err();
                assert!(matches!(err.downcast_ref::<p::Refusal>(), Some(p::Refusal::Capacity { budget, .. }) if budget == "spark0"), "{err:#}");
                if !sampled {
                    // Both Sparks fit exactly without a tower. Discovery can place it on
                    // either, but only the card can keep it after physical admission.
                    let with_mode = |limits: &[p::Budget], vision| recipe::spark_pool::estimate_pinned(
                        &cfg, &catalog, &view, &inv, recipe::Settings { vision, ..settings.clone() }, limits,
                        ExpertTileOrder::InputMajor, &swap, &caps, workspace_for);
                    let card = with_mode(&limits, MediaMode::Auto).unwrap();
                    assert!(card.facts.allocations.iter().any(|a| a.group == "vision scratch"
                        && a.location == p::Location::coordinator(0)));
                    assert_eq!(card.phases, p::evaluate(&card.facts, &limits).unwrap());
                    let err = with_mode(&limits, MediaMode::Spark(Some(0))).unwrap_err();
                    assert!(matches!(err.downcast_ref::<p::Refusal>(), Some(p::Refusal::Capacity { budget, .. }) if budget == "spark0"), "{err:#}");
                    // RTX vision changes the card fill and can lower the remote peak.
                    // One byte below both peaks must exhaust every auto placement.
                    let card_peak = card.phases.iter().filter(|r| r.budget == "spark0")
                        .map(|r| r.owned + r.opaque).max().unwrap();
                    short[index].logical_bytes = peak.min(card_peak) + short[index].headroom - 1;
                    let err = with_mode(&short, MediaMode::Auto).unwrap_err();
                    assert!(matches!(err.downcast_ref::<p::Refusal>(), Some(p::Refusal::Capacity { budget, .. }) if budget == "spark0"), "{err:#}");
                }
            }
            // Give the rank with the smaller expert arena one more real byte.
            // Adding discovery credits before ranking would reverse this order.
            let [a, b] = [complete.ranks[0].backing_bytes, complete.ranks[1].backing_bytes];
            assert_ne!(a, b);
            let preferred = usize::from(a > b);
            let mut auto = settings.clone();
            auto.vision = MediaMode::Auto;
            let with_vision = |available: u64| {
                let mut limits = budgets.clone();
                for rank in 0..2 {
                    let budget = limits.iter_mut().find(|b| b.id == format!("spark{rank}")).unwrap();
                    budget.logical_bytes = available + budget.headroom - u64::from(rank != preferred);
                }
                recipe::spark_pool::estimate_pinned(&cfg, &catalog, &view, &inv, auto.clone(), &limits,
                    ExpertTileOrder::InputMajor, &swap, &caps, workspace_for).unwrap()
            };
            let roomy = with_vision(100 << 30);
            let exact = roomy.phases.iter().filter(|p| p.budget.starts_with("spark"))
                .map(|p| p.owned + p.opaque + u64::from(p.budget != format!("spark{preferred}"))).max().unwrap();
            let tight = with_vision(exact);
            assert!(tight.facts.allocations.iter().any(|a| a.group == "vision scratch"
                && a.location.device == p::Device::Spark(preferred as u8)));
            assert_eq!(estimate.phases, expected);
            assert_eq!(admitted.estimate_spark_pool(&[u64::MAX; 2]).unwrap().facts, admitted.solved.facts);
        }
        if whole == 0 && boundary == ExpertSwapBoundary::Static && prefill_on_card == ExpertPrefillOnCard::None {
            for tight in 0..2 {
                let mut caps = [u64::MAX; 2];
                caps[tight] = complete.ranks[tight].backing_bytes - 1;
                let capped = pool.propose(&caps).unwrap();
                assert!(!capped.card_only.is_empty());
                assert!(capped.card_only.iter().all(|(id, _)| full.contains(id)));
                assert!(capped.ranks[tight].backing_bytes <= caps[tight]);
                assert_eq!(capped.ranks[0].planes, capped.ranks[1].planes);
                for (before, after) in complete.ranks.iter().zip(&capped.ranks) {
                    assert_eq!(before.compact, after.compact);
                }
                caps[tight] = 0;
                assert!(pool.propose(&caps).unwrap_err().to_string().contains(&format!("Spark rank {tight}")));
            }
            // Limit the partial fill below one compact layer. The Spark cap
            // needs one whole layer moved to the card, never an implicit change
            // to an explicit pin. Auto stops at the first feasible prefix.
            let small = recipe::ExpertSwapOptions { budget_bytes: Some(512 << 20), ..swap.clone() };
            let propose = |onboard, caps: &[u64]| recipe::spark_pool::estimate(
                &cfg, &catalog, &view, &inv, recipe::Settings { onboard, ..settings.clone() }, &budgets,
                ExpertTileOrder::InputMajor, &small, caps, workspace_for);
            let one = propose(p::Pin::Exact(1), &[u64::MAX; 2]).unwrap();
            let caps = [one.proposal.ranks[0].backing_bytes, u64::MAX];
            let err = propose(p::Pin::Exact(0), &caps).unwrap_err();
            assert!(err.to_string().contains("Spark rank 0"), "{err:#}");
            let automatic = propose(p::Pin::Auto, &caps).unwrap();
            assert_eq!(automatic.pinned_layers, 1);
            assert_eq!(automatic.pool_tokens, one.pool_tokens);
            assert_eq!(automatic.facts, one.facts);
            assert_eq!(automatic.phases, one.phases);
            assert_eq!(automatic.proposal, one.proposal);

            // Active Sparks require a remote layer. With no Sparks the ordinary
            // solve puts every layer on RTX, so Auto must skip paging entirely.
            let local = header_inventory_for(&cfg, &input, catalog.core_mode, false, 1, 0).unwrap();
            let mut roomy = vec![recipe::planned_budget(0, 512u64 << 30)];
            roomy.extend(budgets.iter().filter(|b| b.id == "host").cloned());
            let local_error = |onboard| recipe::spark_pool::estimate(
                &cfg, &catalog, &view, &local, recipe::Settings { onboard, ..settings.clone() }, &roomy,
                ExpertTileOrder::InputMajor, &small, &[], workspace_for).unwrap_err().to_string();
            assert_eq!(local_error(p::Pin::Auto), "no admitted Spark pool: AllLayersOnCards");
            let all = local.routed.len() as u64;
            assert_eq!(local_error(p::Pin::Exact(all)), format!("no remote layers at pin {all}"));

            let mut wrong = inv.clone();
            wrong.routed[0].compact_spark.swap(0, 1);
            let err = recipe::spark_pool::SparkPool::complete(&view, ExpertTileOrder::InputMajor, &cfg, &wrong, 0, &cache.plan, &specs, None).unwrap_err();
            let [staged, swapped] = [0, 1].map(|rank| inv.routed[0].spark[rank].bytes());
            assert!(err.to_string().contains(&format!("compact slot charges {swapped} bytes, staged {staged} bytes")), "{err:#}");
            let mut facts = admitted.solved.facts.clone();
            let table = facts.driver_page_tables.iter_mut().find(|t| t.backing == "nemochonk.spark1.experts.0").unwrap();
            let backing = table.mapped_bytes;
            table.mapped_bytes -= 1;
            let err = recipe::spark_pool::reconcile_complete(&inv, 0, &facts, pool).unwrap_err();
            assert!(err.to_string().contains(&format!("expected backing {backing} bytes")), "{err:#}");
            assert!(err.to_string().contains(&format!("mapped {} bytes", backing - 1)), "{err:#}");
            for field in ["category Experts", "view None", "lifetime Lifetime"] {
                assert!(err.to_string().contains(field), "{err:#}");
            }
        }
        let on_card = prefill_on_card == ExpertPrefillOnCard::All;
        assert_eq!(cache.split.prefill.is_some(), on_card, "{label}");
        let layers = |partial| cache.rtx_layers.iter().filter(|(_, layer)| layer.is_partial_residency() == partial)
            .map(|(id, layer)| (*id, layer.runs_ws_a8_prefill())).collect::<Vec<_>>();
        assert_eq!(layers(true), full.iter().map(|&id| (id, on_card)).collect::<Vec<_>>(), "{label}");
        assert_eq!(layers(false), compact[..whole as usize].iter().map(|&id| (id, true)).collect::<Vec<_>>(), "{label}");
    }

    // Routed INT8 admits compact layers through the public solver, with no policy override.
    let check_compact = |catalog: &Fitq2Catalog, view: &CheckpointView, inv: &recipe::Inventory, whole: usize, boundary| {
        let (mut settings, budgets) = swap_admission_inputs();
        settings.onboard = p::Pin::Exact(whole as u64);
        use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill};
        settings.fitq_prefill = fitq_prefill::Request::Int8;
        settings.fitq_decode.routed = fitq_decode::Policy::Int8;
        let swap = recipe::ExpertSwapOptions {
            boundary,
            prefill_on_card: ExpertPrefillOnCard::All,
            budget_bytes: Some(8 << 30),
            ranking: None,
            saved_use: None,
        };
        let modes = crate::families::nemochonk::fitq2::cache_program_modes(&cfg, catalog, whole, true, true);
        let admitted = recipe::admit_with_boundary(
            &cfg, catalog, view, inv, settings, budgets, ExpertTileOrder::InputMajor, &swap,
            |rows, compact| {
                assert!(compact);
                workspace::rtx_exl3_workspace_parts_for_backend_packages(
                    &cfg, cfg.moe.expert_hidden_dim as u64, rows as u64, &inv.routed_backend,
                    fitq_decode::RoutedPrograms { prefill: fitq_prefill::Policy::Int8, decode: fitq_decode::Policy::Int8, c6_decode: false }, modes.len())
            },
        ).unwrap();
        let cache = admitted.partial_expert_cache.as_ref().unwrap();
        let remote = &sublayers[whole..];
        assert_eq!(cache.plan.pinned_layer_count, whole);
        assert_eq!(cache.partial_layer_ids, remote);
        let table = remote.len() * cache.split.bitset_stride_bytes;
        assert_eq!(cache.split.prefill.unwrap().bitset_table_offset, table);
        assert_eq!(cache.split.bitset_bytes, 2 * table as u64);
        for (id, layer) in &cache.rtx_layers[whole..] {
            assert!(layer.is_partial_residency() && layer.runs_ws_a8_prefill());
            assert_eq!(layer.is_ragged(), catalog.sublayer_is_ragged(*id));
            if layer.is_ragged() {
                let widths = layer.layer_wide.as_ref().unwrap().compact_blocks.as_ref().unwrap();
                assert_eq!(widths.len(), cfg.moe.num_experts);
                let map = layer.ragged_map.as_ref().unwrap();
                let residents = layer.resident_experts.as_ref().unwrap();
                for (expert, &blocks) in widths.iter().enumerate() {
                    let live = residents.binary_search(&expert).is_ok();
                    for row in [1, 2] {
                        let word = map[row * widths.len() + expert];
                        if live {
                            assert_eq!(word & 0xfff, blocks as i32);
                        } else {
                            assert_eq!(word, 0);
                        }
                    }
                }
            }
        }
        assert_eq!(cache.online.is_some(), boundary == ExpertSwapBoundary::On);
        if let Some(online) = &cache.online {
            assert_eq!(online.expert_codes.keys().copied().collect::<Vec<_>>(), remote);
        }
        let estimate = admitted.estimate_spark_pool(&[u64::MAX; 2]).unwrap();
        assert!(estimate.physical.is_empty());
        assert_eq!(estimate.facts, admitted.solved.facts);
        for rank in estimate.proposal.ranks {
            assert!(!rank.compact.is_empty());
            assert_eq!(rank.planes.is_empty(), !modes.contains(&false));
        }
    };
    check_compact(&catalog, &view, &inv, 0, ExpertSwapBoundary::On);
    check_compact(&catalog, &view, &inv, 3, ExpertSwapBoundary::Static);

    // With every layer compact, A16 keeps whole-layer placement.
    let (all_dir, _) = write(&|sub, e, full| if sub.is_some() { 13 + (e * 11) % (full - 20) } else { full });
    let all = CheckpointView::select(all_dir.path(), CoreView::Original).unwrap();
    assert!(startup_fill_specs(&cfg, &all, &none, 1, 0).unwrap().is_empty());
    let all_catalog = Fitq2Catalog::open(&cfg, &all, 1).unwrap();
    let all_input = PlanInput::open_view_with_families(&all, crate::FAMILIES).unwrap();
    let all_inv = header_inventory_for(&cfg, &all_input, all_catalog.core_mode, false, 1, 2).unwrap();
    check_compact(&all_catalog, &all, &all_inv, 0, ExpertSwapBoundary::On);
    let (settings, budgets) = swap_admission_inputs();
    let swap = recipe::ExpertSwapOptions { boundary: ExpertSwapBoundary::On, ..Default::default() };
    let err = recipe::spark_pool::estimate_pinned(&cfg, &all_catalog, &all, &all_inv, settings, &budgets,
        ExpertTileOrder::InputMajor, &swap, &[u64::MAX; 2], |rows, _| workspace::rtx_exl3_workspace_parts_for_backend(
            &cfg, cfg.moe.expert_hidden_dim as u64, rows as u64, &all_inv.routed_backend,
            cuteafd_loader_placement::plan::fitq_decode::Policy::Exact.into())).unwrap_err();
    assert!(err.to_string().contains("OnlyCompactLayers"), "{err:#}");
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let report = plan(&all, boundary, OnboardSetting::Auto, None);
        good("all compact", &report);
        assert!(note(&report).contains("stored compactly and stays whole"), "{}", note(&report));
    }

    // Partial layers run the uniform programs, so their exports are checked even if the whole layers are all compact.
    let request = |onboard_layers| Fitq2ProgramBankRequest {
        manifest_path: &manifest,
        rtx_gpus: 1,
        sparks: 0,
        onboard_layers,
        mtp: false,
        decode_rows: 64,
        prefill_rows: 64,
        prefill_waves: 1,
        fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request::Exact,
        fitq_decode: Default::default(),
    };
    use cuteafd_loader_placement::plan::fitq_prefill::{Mode, Policy, Request};
    add_synthetic_nemochonk_fitq2_a8_decode_exports(bank.path(), &cfg, &catalog);
    let mut int8 = request(0);
    int8.fitq_decode.routed = Policy::Int8;
    int8.fitq_prefill = Request::of(Mode::Exact, Mode::Int8);
    let verify_compact = || verify_fitq2_program_bank_with_partial(&cfg, &catalog, &int8, Some(64));
    verify_compact().unwrap();
    let verify = |partial| verify_fitq2_program_bank_with_partial(&cfg, &catalog, &request(15), partial);
    verify(Some(64)).unwrap();
    let entries = |dir: &std::path::Path| std::fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().path()).collect::<Vec<_>>();
    let cards = entries(&manifest.parent().unwrap().join("exl3")).into_iter().map(|package| package.join("rtx-tp1"));
    let (ragged, uniform): (Vec<_>, Vec<_>) = cards.filter(|card| card.is_dir()).flat_map(|card| entries(&card))
        .partition(|export| export.to_string_lossy().ends_with("-ragged"));
    // Without a compact layer on the card its programs may be missing.
    assert!(!ragged.is_empty());
    let moved = |export: &std::path::PathBuf| export.with_extension("moved");
    ragged.iter().for_each(|export| std::fs::rename(export, moved(export)).unwrap());
    verify_fitq2_program_bank_with_partial(&cfg, &catalog, &request(0), Some(64)).unwrap();
    assert!(verify_compact().is_err(), "zero pinned layers still need INT8 ragged programs");
    assert!(verify(Some(64)).is_err(), "compact layers without ragged programs");
    ragged.iter().for_each(|export| std::fs::rename(moved(export), export).unwrap());
    uniform.iter().for_each(|export| std::fs::remove_dir_all(export).unwrap());
    verify(None).unwrap();
    assert!(verify(Some(64)).is_err(), "partial layers without uniform programs");
}

/// ZeroFilledFull layers use uniform programs even when their on-disk experts differ in width.
#[test]
fn ragged_all_filled_layers_use_uniform_spark_programs() {
    use crate::families::nemochonk::fitq2::Fitq2Catalog;
    use cuteafd_loader_plan::plan::PlanInput;

    let dir = tempfile::tempdir().unwrap();
    let cfg = write_real_package_ragged_nemochonk_snapshot(
        dir.path(),
        &nano_params_json(),
        &|_sub_opt, e, full_blocks| {
            // Narrow only expert 0 by 1 block -> >99% filled (ZeroFilledFull), still ragged manifest!
            if e == 0 { full_blocks - 1 } else { full_blocks }
        },
        false,
        false,
        false,
        &|_| {},
    );
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let cat = Fitq2Catalog::open(&cfg, &view, 2).unwrap();
    assert!(cat.is_ragged);
    assert!(!cat.has_ragged_trunk_layers());

    let bank_dir = tempfile::tempdir().unwrap();
    let manifest = write_synthetic_nemochonk_fitq2_program_bank(
        bank_dir.path(),
        &cfg,
        &cat,
        &Fitq2BankFixtureOpts {
            rtx_worlds: vec![2],
            spark_worlds: vec![2],
            include_mtp: false,
            ..Default::default()
        },
    );
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mut opts = plan_options(2, 2, 16, 64);
    opts.vision = MediaMode::Off;
    {
        let layout = opts.layout.as_mut().unwrap();
        layout.rtx_bytes = vec![PRO_TOTAL_BYTES; 2];
        layout.native_mtp_layers = 0;
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.workspace_manifest = Some(manifest);
    }
    opts.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(2));
    let report = input.plan(&opts).unwrap();
    assert!(report.placement_supported && report.executable(), "{:?}", report.hints);
    assert_eq!(report.fitq2.as_ref().unwrap().resident_accounting.as_ref().unwrap().other_bytes, 0);
    assert_device_owners_zero_other(&report, "filled Spark");
}

/// Review `#53781` small item (1): when MTP drafting causes an RTX memory refusal while the exact
/// same launch fits at `--mtp 0`, the refusal must name `--mtp 0` and `SPECULATOR=off`; when the
/// trunk itself does not fit even at `--mtp 0`, the refusal must not falsely claim it fits without
/// the drafter.
#[test]
fn nemochonk_fitq2_drafter_capacity_refusal_names_mtp_off_only_when_trunk_fits() {
    use crate::families::nemochonk::fitq2::Fitq2Catalog;
    use cuteafd_loader_plan::plan::PlanInput;

    let dir = tempfile::tempdir().unwrap();
    let cfg = write_real_package_ragged_nemochonk_snapshot(
        dir.path(),
        &flash_params_json(),
        &|sub_opt, e, full_blocks| match sub_opt {
            Some(sub) => 13 + ((sub * 7 + e * 11) % (full_blocks - 12)),
            None => 50 + (e % (full_blocks - 49)),
        },
        true,
        true,
        false,
        &|_| {},
    );
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let cat = Fitq2Catalog::open(&cfg, &view, 2).unwrap();
    let bank_dir = tempfile::tempdir().unwrap();
    let manifest = write_synthetic_nemochonk_fitq2_program_bank(
        bank_dir.path(),
        &cfg,
        &cat,
        &Fitq2BankFixtureOpts {
            rtx_worlds: vec![2],
            spark_worlds: vec![],
            include_mtp: true,
            ..Default::default()
        },
    );
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let make_opts = |rtx_bytes: u64, mtp: usize| {
        let mut opts = plan_options(2, 0, 16, 64);
        opts.vision = MediaMode::Off;
        let layout = opts.layout.as_mut().unwrap();
        layout.rtx_bytes = vec![rtx_bytes; 2];
        layout.native_mtp_layers = mtp;
        layout.decode_graphs = false;
        layout.host_cache_bytes = Some(0);
        layout.workspace_manifest = Some(manifest.clone());
        opts
    };

    // Baseline at full PRO 6000 budget gives the exact rtx1 bytes used with and without MTP.
    let base_off = input.plan(&make_opts(PRO_TOTAL_BYTES, 0)).unwrap();
    assert!(base_off.fits && base_off.executable());
    let base_on = input.plan(&make_opts(PRO_TOTAL_BYTES, 3)).unwrap();
    assert!(base_on.fits && base_on.executable());
    let rtx1_used = |report: &cuteafd_loader_plan::plan::PlanReport| {
        report
            .memory_layout
            .as_ref()
            .unwrap()
            .devices
            .iter()
            .find(|d| d.name() == "rtx1")
            .unwrap()
            .used_bytes()
    };
    let rtx1_kv = |report: &cuteafd_loader_plan::plan::PlanReport| {
        report
            .memory_layout
            .as_ref()
            .unwrap()
            .devices
            .iter()
            .find(|d| d.name() == "rtx1")
            .unwrap()
            .items
            .iter()
            .filter(|i| i.category == cuteafd_core::memory_layout::Category::Kv)
            .map(|i| i.bytes)
            .sum::<u64>()
    };
    // Non-KV floor on rtx1 with MTP vs without MTP: pick a card size strictly between them so
    // `--mtp 0` fits with full context while `--mtp 3` overflows rtx1 strictly due to the drafter.
    let floor_off = rtx1_used(&base_off).saturating_sub(rtx1_kv(&base_off));
    let floor_on = rtx1_used(&base_on).saturating_sub(rtx1_kv(&base_on));
    assert!(floor_on > floor_off + (4u64 << 30), "MTP drafter must add >4 GiB on rtx1");
    // Attention layers may move to card 0 beside the drafter (#1634): go down until no split fits.
    let mut tight_budget = floor_off + (floor_on - floor_off) / 2;
    while input.plan(&make_opts(tight_budget, 3)).unwrap().fits {
        tight_budget -= 512 << 20;
        assert!(tight_budget > floor_off, "the drafter must stop fitting before the trunk does");
    }

    let fits_off = input.plan(&make_opts(tight_budget, 0)).unwrap();
    assert!(
        fits_off.fits && fits_off.placement_supported,
        "trunk alone must fit at tight_budget={tight_budget}: {:?}",
        fits_off.hints
    );
    let refused_mtp = input.plan(&make_opts(tight_budget, 3)).unwrap();
    assert!(!refused_mtp.fits && !refused_mtp.placement_supported);
    assert!(
        refused_mtp
            .hints
            .iter()
            .any(|h| h.what.contains("--mtp 0") && h.what.contains("SPECULATOR=off")
                && h.how.contains("--mtp 0") && h.how.contains("SPECULATOR=off")),
        "drafter-caused refusal must name --mtp 0 and SPECULATOR=off: {:?}",
        refused_mtp.hints
    );

    // When even the trunk does not fit without MTP, do not falsely claim it fits without the drafter.
    let too_small = floor_off.saturating_sub(4u64 << 30);
    let refused_both = input.plan(&make_opts(too_small, 3)).unwrap();
    assert!(!refused_both.fits && !refused_both.placement_supported);
    assert!(
        !refused_both
            .hints
            .iter()
            .any(|h| h.what.contains("fits without the MTP drafter")
                || h.how.contains("fits without the MTP drafter")),
        "trunk-overflow refusal must not claim it fits without the drafter: {:?}",
        refused_both.hints
    );
}

#[test]
fn fitq2_nano_1660_mixed_core_split_group_mtp_1rtx_2rtx_and_sparks_exact_zero_other() {
    use crate::families::nemochonk::config::CoreNumericsMode;
    use crate::families::nemochonk::fitq2::{
        plan_core_dense_staging, plan_core_exact_staging, plan_mtp_routed_staging,
        plan_trunk_routed_staging, verify_fitq2_program_bank, Fitq2Catalog,
        Fitq2ProgramBankRequest,
    };
    use cuteafd_loader_io::formats::{
        exl3_storage::{Exl3Codebook, FITQ_FQ3, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5, FITQ_Q4K6},
        fitq2::slots::SlotClass,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::ExpertTileOrder,
        plan::{
            checkpoint::{CheckpointView, CoreView},
            fitq_decode, fitq_prefill,
        },
    };
    use cuteafd_loader_plan::plan::{MediaMode, PlanInput, RuntimeStatus};
    use sha2::{Digest, Sha256};

    let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    let base_params = nano_params_json();
    let cfg_probe = NemoChonkConfig::from_params(&base_params).unwrap();

    // Exact #1660 routed expert ladder: all 8 SlotClass::X codes (fq1p5..fq4p5), <=3 codes per
    // MoE layer, split-group (down_code_shift=1 => w2 != w1 per expert), and --mtp-experts fq3.
    let moe_sublayers: Vec<usize> = cfg_probe
        .moe_blocks()
        .into_iter()
        .map(|b| cfg_probe.blocks[b].mixer_sublayer)
        .collect();
    let layer_triples: [&[&'static str]; 4] = [
        &["fq1p5", "fq1p75", "fq2"],
        &["fq2p5", "fq3", "fq3p5"],
        &["fq3p5", "fq4", "fq4p5"],
        &["fq2", "fq3", "fq4"],
    ];
    let mut layer_routed_codes: Vec<(usize, Vec<&'static str>)> = moe_sublayers
        .iter()
        .enumerate()
        .map(|(i, &sub)| (sub, layer_triples[i % layer_triples.len()].to_vec()))
        .collect();
    layer_routed_codes.push((cfg_probe.n_layers, vec!["fq3"]));

    // Mixed core codes spanning fq4, fq4p5, fq5, fq5p5, fq6, plus plain8 on GDP/DSA wo.
    // Keep the first GDP block mixed across fq4/fq4p5/fq5/fq5p5 + plain8 wo, and leave later GDP
    // blocks homogeneous fq6 so both single-matrix and stacked GDP INT8 decode are exercised.
    let first_gdp = cfg_probe.blocks[cfg_probe.gdp_blocks()[0]].mixer_sublayer;
    let second_gdp = cfg_probe.blocks[cfg_probe.gdp_blocks()[1]].mixer_sublayer;
    let first_dsa = cfg_probe.blocks[cfg_probe.dsa_blocks()[0]].mixer_sublayer;
    let first_dense = match cfg_probe.blocks[cfg_probe.dense_ffn_blocks()[0]].ffn {
        crate::families::nemochonk::config::BlockFfn::Dense { sublayer } => sublayer,
        _ => unreachable!(),
    };

    for head_code in ["fq4p5", "fq4"] {
        let dir = tempfile::tempdir().unwrap();
        let mut core_overrides = vec![
            (format!("layers.{first_gdp}.attention.wq"), "fq4"),
            (format!("layers.{first_gdp}.attention.wk"), "fq4p5"),
            (format!("layers.{first_gdp}.attention.wv"), "fq5"),
            (format!("layers.{first_gdp}.attention.wo_gate"), "fq5p5"),
            (format!("layers.{first_gdp}.attention.wo"), "plain8"),
            (format!("layers.{second_gdp}.attention.wo"), "plain8"),
            (format!("layers.{first_dsa}.attention.wq"), "fq5"),
            (format!("layers.{first_dsa}.attention.wo"), "plain8"),
            (format!("layers.{first_dense}.ffn.ffn.w1"), "fq4p5"),
            (format!("layers.{first_dense}.ffn.ffn.w2"), "fq5p5"),
            ("output".to_owned(), head_code),
        ];
        // Also cover a homogeneous plain8 GDP block so stacked plain8 GDP INT8 decode is exercised.
        let third_gdp = cfg_probe.blocks[cfg_probe.gdp_blocks()[2]].mixer_sublayer;
        for leaf in ["wq", "wk", "wv", "wo_gate", "wo"] {
            core_overrides.push((format!("layers.{third_gdp}.attention.{leaf}"), "plain8"));
        }

        let opts = Fitq2FixtureOpts {
            core_code: "fq6",
            core_code_overrides: core_overrides,
            routed_codes: vec!["fq2", "fq3", "fq4"],
            layer_routed_codes: layer_routed_codes.clone(),
            down_code_shift: 1,
            mtp_routed_fitq2: true,
            include_mtp: true,
            quantized_mtp_linear: true,
            quantize_extra_mtp: true,
            include_vision: false,
            a8_block_size: Some(Some(128)),
            ..Default::default()
        };
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(dir.path(), &base_params, &opts, &sha);
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let manifest = view.fitq2().expect("Nano #1660 FITQ 2.0 manifest");

        for ranks in [1usize, 2usize] {
            let catalog = Fitq2Catalog::open(&cfg, &view, ranks).unwrap();
            assert_eq!(catalog.core_mode, CoreNumericsMode::Fitq2Native { uniform_width: None });
            assert_eq!(catalog.routed.class, SlotClass::X);
            assert!(catalog.has_mtp && catalog.mtp_routed_is_fitq2 && !catalog.has_vision);

            // Verify all core codes present (fq4, fq4p5, fq5, fq5p5, fq6, plain8) and exact head code.
            let head_bits = catalog.core_projections.get("output").unwrap().bits;
            assert_eq!(head_bits, if head_code == "fq4p5" { FITQ_Q3K4P5 } else { 4 });
            assert_eq!(catalog.core_projections.get(&format!("layers.{first_gdp}.attention.wq")).unwrap().bits, 4);
            assert_eq!(catalog.core_projections.get(&format!("layers.{first_gdp}.attention.wk")).unwrap().bits, FITQ_Q3K4P5);
            assert_eq!(catalog.core_projections.get(&format!("layers.{first_gdp}.attention.wv")).unwrap().bits, FITQ_Q3K5);
            assert_eq!(catalog.core_projections.get(&format!("layers.{first_gdp}.attention.wo_gate")).unwrap().bits, FITQ_Q3K5P5);
            assert_eq!(catalog.core_projections.get(&format!("layers.{first_gdp}.attention.wo")).unwrap().bits, 8);

            // Verify all 4 stock-fitq extra MTP linears + mtp_linear stay packed fq6 (never exact_tensors).
            for (stem, shape) in [
                ("mtp_linear", [3072usize, 6144usize]),
                ("mtp_layers.0.attention.indexer.wk", [128, 3072]),
                ("mtp_layers.0.attention.indexer.wq_b", [512, 3072]),
                ("mtp_layers.0.routed_expert_down_proj", [768, 3072]),
                ("mtp_layers.0.routed_expert_up_proj", [3072, 768]),
            ] {
                let proj = catalog
                    .core_projections
                    .get(stem)
                    .unwrap_or_else(|| panic!("missing quantized Nano MTP projection {stem}"));
                assert_eq!(proj.shape, shape, "{stem}");
                assert_eq!(proj.bits, FITQ_Q4K6, "{stem}");
                assert_eq!(proj.codebook, Exl3Codebook::FitqF32, "{stem}");
                let weight_name = format!("{stem}.weight");
                assert!(
                    !catalog.exact_tensors.iter().any(|(n, _, _)| n == &weight_name),
                    "{stem} must stay quantized, never in exact_tensors"
                );
            }

            // Verify split-group routed experts (w1 != w2 per expert) and uniform fq3 MTP experts.
            let first_sub = moe_sublayers[0];
            for e in 0..4 {
                let w1 = &catalog.routed_manifest.projections[&format!("layers.{first_sub}.experts.{e}.w1")];
                let w2 = &catalog.routed_manifest.projections[&format!("layers.{first_sub}.experts.{e}.w2")];
                assert_ne!(w1.bits, w2.bits, "split-group expert {e} must keep distinct w1/w2 codes");
            }
            for e in 0..4 {
                assert_eq!(
                    catalog.routed_manifest.projections[&format!("mtp_layers.0.experts.{e}.w1")].bits,
                    FITQ_FQ3
                );
                assert_eq!(
                    catalog.routed_manifest.projections[&format!("mtp_layers.0.experts.{e}.w2")].bits,
                    FITQ_FQ3
                );
            }

            // Verify dense, exact, trunk routed, and MTP routed staging on each rank.
            for rank in 0..ranks {
                let dense = plan_core_dense_staging(&cfg, &catalog, manifest, rank, ranks, false).unwrap();
                assert!(!dense.is_empty());
                let _ = plan_core_exact_staging(&cfg, &catalog, manifest, rank, ranks, false).unwrap();
                let routed = plan_trunk_routed_staging(
                    &cfg,
                    &catalog,
                    &view,
                    ranks,
                    rank,
                    false,
                    ExpertTileOrder::InputMajor,
                )
                .unwrap();
                assert_eq!(routed.len(), moe_sublayers.len());
            }
            let mtp_dense = plan_core_dense_staging(&cfg, &catalog, manifest, 0, 1, true).unwrap();
            for name in [
                "mtp_linear.weight",
                "mtp_layers.0.attention.indexer.wk.weight",
                "mtp_layers.0.attention.indexer.wq_b.weight",
                "mtp_layers.0.routed_expert_down_proj.weight",
                "mtp_layers.0.routed_expert_up_proj.weight",
            ] {
                assert!(mtp_dense.iter().any(|p| p.record_name == name), "missing MTP dense staging {name}");
            }
            assert!(
                plan_mtp_routed_staging(&catalog, &view, ExpertTileOrder::InputMajor)
                    .unwrap()
                    .is_some()
            );
        }

        // Build full synthetic bank covering 1xRTX, 2xRTX, and 2 Sparks (both A16 and INT8 prefill+decode).
        let catalog_tp2 = Fitq2Catalog::open(&cfg, &view, 2).unwrap();
        let bank_dir = tempfile::tempdir().unwrap();
        let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
            bank_dir.path(),
            &cfg,
            &catalog_tp2,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1, 2],
                spark_worlds: vec![2],
                include_mtp: true,
                ..Default::default()
            },
        );
        augment_dense_a8(&bank_manifest, &cfg, &[1, 2]);
        add_synthetic_nemochonk_fitq2_a8_prefill_exports(bank_dir.path(), &cfg, &catalog_tp2);
        add_synthetic_nemochonk_fitq2_a8_decode_exports(bank_dir.path(), &cfg, &catalog_tp2);

        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        // Test all 3 target topologies: 1xRTX+0 Sparks (all-local), 2xRTX+0 Sparks (TP2), 1xRTX+2 Sparks.
        for (rtx, sparks) in [(1usize, 0usize), (2, 0), (1, 2)] {
            let cat = Fitq2Catalog::open(&cfg, &view, rtx).unwrap();
            for (prefill_req, decode_req) in [
                (fitq_prefill::Request::Exact, fitq_decode::Request::EXACT),
                (fitq_prefill::Request::Int8, fitq_decode::Request::INT8),
            ] {
                let mut plan_opts = plan_options(rtx, sparks, 16, 64);
                plan_opts.vision = MediaMode::Off;
                plan_opts.fitq_prefill = prefill_req;
                plan_opts.fitq_decode = decode_req;
                let layout = plan_opts.layout.as_mut().unwrap();
                layout.rtx_bytes = vec![PRO_TOTAL_BYTES; rtx];
                layout.native_mtp_layers = 3;
                layout.decode_graphs = false;
                layout.host_cache_bytes = Some(0);
                layout.fitq_prefill = prefill_req;
                layout.fitq_decode = decode_req;
                layout.workspace_manifest = Some(bank_manifest.clone());

                let report = input.plan(&plan_opts).unwrap();
                assert!(
                    report.fits && report.placement_supported && report.executable(),
                    "head={head_code} {rtx}xRTX+{sparks}xSpark prefill={prefill_req} decode={decode_req} failed: {:?}",
                    report.hints
                );
                assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
                assert_eq!(report.speculator.as_deref(), Some("mtp"));
                let memory = report.memory_layout.as_ref().expect("solved memory layout");
                assert_eq!(memory.devices.len(), rtx + sparks);
                for dev in &memory.devices {
                    assert!(
                        !dev.items.iter().any(|item| item.group.eq_ignore_ascii_case("other")),
                        "head={head_code} {rtx}xRTX+{sparks}xSpark device {} must have 0 other_bytes",
                        dev.name()
                    );
                    assert!(
                        dev.used_bytes() <= dev.capacity_bytes,
                        "head={head_code} {rtx}xRTX+{sparks}xSpark device {} overflow",
                        dev.name()
                    );
                }
                if sparks == 0 {
                    assert_eq!(report.onboard_layers, Some(moe_sublayers.len()));
                }

                // Direct verify_fitq2_program_bank check with exact solved parameters.
                let bank_report = verify_fitq2_program_bank(
                    &cfg,
                    &cat,
                    &Fitq2ProgramBankRequest {
                        manifest_path: &bank_manifest,
                        rtx_gpus: rtx,
                        sparks,
                        onboard_layers: report.onboard_layers.unwrap(),
                        mtp: true,
                        decode_rows: 64,
                        prefill_rows: report.prefill_unit_rows.unwrap_or(2048),
                        prefill_waves: report.prefill_waves.unwrap_or(1),
                        fitq_prefill: prefill_req,
                        fitq_decode: decode_req.opt_in(),
                    },
                )
                .unwrap();
                assert!(bank_report.dense_policies_verified > 0);
                assert!(bank_report.mtp_routed_manifests_verified > 0);
                if sparks > 0 {
                    assert!(bank_report.spark_routed_manifests_verified > 0);
                }
            }
        }
    }
}

#[test]
fn fitq2_nano_and_flash_tp1_tp2_dense_geometries_match_exporter_nemochonk_shapes() {
    use crate::families::nemochonk::fitq2::{
        verify_fitq2_program_bank, Fitq2Catalog, Fitq2ProgramBankRequest,
    };
    use cuteafd_loader_placement::plan::{
        checkpoint::{CheckpointView, CoreView},
        fitq_decode, fitq_prefill,
    };
    use sha2::{Digest, Sha256};
    use std::collections::BTreeSet;

    // Parse the exact NEMOCHONK_SHAPES table from `python/tools/aot/export_b12x_dense_trellis_k6_aot.py`
    // so Rust `fitq2::dense_geometries()` and Python AOT exports can never silently drift.
    let exporter_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../python/tools/aot/export_b12x_dense_trellis_k6_aot.py");
    let src = std::fs::read_to_string(&exporter_path)
        .unwrap_or_else(|e| panic!("reading {}: {e}", exporter_path.display()));
    let block_start = src
        .find("NEMOCHONK_SHAPES = (")
        .expect("NEMOCHONK_SHAPES definition in dense exporter");
    let after_start = &src[block_start..];
    let block_end = after_start
        .find("\n)")
        .expect("closing paren for NEMOCHONK_SHAPES");
    let block = &after_start[..block_end];

    let mut exported_shapes: Vec<(String, usize, usize, usize)> = Vec::new();
    for line in block.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("(\"nemochonk_") {
            continue;
        }
        let inner = trimmed
            .trim_start_matches('(')
            .trim_end_matches(',')
            .trim_end_matches(')');
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        assert_eq!(parts.len(), 4, "unexpected NEMOCHONK_SHAPES entry: {line}");
        let name = parts[0].trim_matches('"').to_owned();
        let k: usize = parts[1].parse().expect("K");
        let n: usize = parts[2].parse().expect("N");
        let side: usize = parts[3].parse().expect("side");
        exported_shapes.push((name, k, n, side));
    }
    assert_eq!(exported_shapes.len(), 49, "expected 49 NEMOCHONK_SHAPES entries");

    let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    let all_books = [
        (6usize, "fitq_q4k6"),
        (8, "fitq_plain8"),
        (4, "fitq_t4"),
        (10345, "fitq_q3k4p5"),
        (1035, "fitq_q3k5"),
        (10355, "fitq_q3k5p5"),
    ];

    for (label, params) in [("nano", nano_params_json()), ("flash", flash_params_json())] {
        let ckpt_dir = tempfile::tempdir().unwrap();
        let preview_cfg = NemoChonkConfig::from_params(&params).unwrap();
        let moe_subs: Vec<usize> = preview_cfg
            .moe_blocks()
            .into_iter()
            .map(|b| preview_cfg.blocks[b].mixer_sublayer)
            .collect();
        let mut overrides = vec![("output".to_owned(), "fq4p5")];
        if let Some(&first_moe) = moe_subs.first() {
            overrides.push((format!("layers.{first_moe}.routed_expert_down_proj"), "plain8"));
            overrides.push((format!("layers.{first_moe}.routed_expert_up_proj"), "plain8"));
        }
        let opts = Fitq2FixtureOpts {
            core_code: "fq6",
            core_code_overrides: overrides,
            routed_codes: vec!["fq2p5", "fq3p5"],
            mtp_routed_fitq2: true,
            include_mtp: true,
            quantized_mtp_linear: true,
            quantize_extra_mtp: true,
            quantize_trunk_routed_proj: true,
            include_vision: false,
            a8_block_size: Some(Some(128)),
            ..Default::default()
        };
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(ckpt_dir.path(), &params, &opts, &sha);
        let view = CheckpointView::select(ckpt_dir.path(), CoreView::Original).unwrap();

        for ranks in [1usize, 2usize] {
            let catalog = Fitq2Catalog::open(&cfg, &view, ranks).unwrap();
            let bank_dir = tempfile::tempdir().unwrap();
            // Write routed packages normally, then OVERWRITE PROGRAMS.json strictly from Python's
            // NEMOCHONK_SHAPES so any missing AOT shape fails `verify_fitq2_program_bank` immediately!
            let manifest_path = write_synthetic_nemochonk_fitq2_program_bank(
                bank_dir.path(),
                &cfg,
                &catalog,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![ranks],
                    spark_worlds: vec![],
                    include_mtp: true,
                    ..Default::default()
                },
            );

            let mut row_policies = Vec::new();
            let mut programs = Vec::new();
            let mut seen = BTreeSet::new();
            let mut push_prog = |programs: &mut Vec<Value>, name: String, abi: Option<u64>, k_order: Option<&str>| {
                if seen.insert(name.clone()) {
                    let mut geom = serde_json::Map::new();
                    if let Some(a) = abi {
                        geom.insert("fitq_abi".into(), json!(a));
                    }
                    if let Some(ko) = k_order {
                        geom.insert("k_order".into(), json!(ko));
                    }
                    programs.push(json!({
                        "name": name,
                        "capacity_rows": 4096,
                        "pointers": [{"name": "a"}],
                        "scalars": [{"type": "int32"}],
                        "scratch_bytes_at_capacity": {},
                        "geometry": Value::Object(geom),
                    }));
                }
            };
            for (shape_name, k, n, side) in &exported_shapes {
                let is_head = shape_name.ends_with("_lm_head") || shape_name.ends_with("_lm_head_tp2");
                let out_dt = if is_head { "f32" } else { "bf16" };
                for (width, book) in all_books {
                    let native = format!("trellis_{shape_name}_{book}");
                    let native_input = format!("trellis_input_k{k}_bf16_fitq2");
                    let output_program = format!("trellis_output_n{n}_{out_dt}");
                    let mut policy = json!({
                        "shape": shape_name,
                        "input_features": k,
                        "output_features": n,
                        "sharded_side": side,
                        "bits": width,
                        "codebook": book,
                        "native_program": native,
                        "native_input": native_input,
                        "output_program": output_program,
                    });
                    push_prog(&mut programs, format!("dense_trellis_k6_{native}"), Some(1), None);
                    push_prog(&mut programs, format!("dense_trellis_k6_{native_input}"), None, Some("fitq2"));
                    push_prog(&mut programs, format!("dense_trellis_k6_{output_program}"), None, None);
                    if !is_head {
                        programs.push(dense_prefill_entry(&mut policy));
                    }
                    row_policies.push(policy);
                }
            }
            std::fs::write(
                &manifest_path,
                serde_json::to_vec_pretty(&json!({
                    "families": {
                        "dense_trellis_k6": {
                            "abi_version": 1,
                            "fitq_abi": 1,
                            "row_policies": row_policies,
                        }
                    },
                    "programs": programs,
                }))
                .unwrap(),
            )
            .unwrap();
            augment_dense_a8(&manifest_path, &cfg, &[ranks]);

            let report = verify_fitq2_program_bank(
                &cfg,
                &catalog,
                &Fitq2ProgramBankRequest {
                    manifest_path: &manifest_path,
                    rtx_gpus: ranks,
                    sparks: 0,
                    onboard_layers: cfg.moe_blocks().len(),
                    mtp: true,
                    decode_rows: 64,
                    prefill_rows: 2048,
                    prefill_waves: 1,
                    fitq_prefill: fitq_prefill::Request::Exact,
                    fitq_decode: fitq_decode::Decode {
                        core: fitq_decode::Policy::Int8,
                        routed: fitq_decode::Policy::Exact,
                    },
                },
            )
            .unwrap_or_else(|err| {
                panic!("{label} TP{ranks} dense geometry missing from NEMOCHONK_SHAPES: {err:#}")
            });
            assert!(report.dense_policies_verified > 0, "{label} TP{ranks}");
        }
    }
}

#[test]
fn compact_pull_ring_counts_cold_widths_and_empty_shares() {
    use cuteafd_core::expert_cache::{lane_meta_table_bytes, resident_bitset_words, ONLINE_STEP_EVENT_RING};
    use cuteafd_loader_placement::formats::fitq2::{plan_partial_routed_layer_staging, ExpertTileOrder};
    use cuteafd_loader_placement::placement::expert_cache::{
        extract_online_expert_codes, fitq2_spark_share_bytes_for_local_width_codes,
        fitq2_startup_layer_specs, OnlinePullPlanSizing,
    };

    let dir = tempfile::tempdir().unwrap();
    let cfg = write_ragged_snapshot_with_down_shift(
        dir.path(), &flash_params_json(), &|_, e, _| if e == 1 { 3 } else { 1 },
        true, false, false, &|_| {}, 1,
    );
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let id = cfg.blocks[cfg.moe_blocks()[0]].mixer_sublayer;
    let prefix = format!("layers.{id}");
    let specs = fitq2_startup_layer_specs(&view, &[(id, prefix.clone(), 1, false)], 1, 0).unwrap();
    let codes = extract_online_expert_codes(&specs, &[id]);
    let stage = plan_partial_routed_layer_staging(
        &view, &prefix, 1, 0, false, true, ExpertTileOrder::InputMajor, &[0],
    ).unwrap();
    let (h, e) = (stage.hidden, stage.experts);
    // A second remote layer filled completely. It keeps its device bitset slot, but
    // staged_master skips it, so neither host ring table may include its bitset.
    let other = cfg.blocks[cfg.moe_blocks()[1]].mixer_sublayer;
    let complete = cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging(
        &view, &format!("layers.{other}"), 1, 0, false, true, ExpertTileOrder::InputMajor,
    ).unwrap();
    assert!(complete.resident_experts.is_none());
    let dry = OnlinePullPlanSizing::compute(&view, h, stage.global_intermediate, e, false, 4, 2)
        .unwrap().with_prefill_bitsets(e, 2).unwrap();
    let mut layers = [(id, stage), (other, complete)];
    let exact = dry.for_staged(&layers, &codes, true).unwrap();

    // Expert 1 is cold. Three of four Sparks deliver one block each, even though the card
    // rounds its slot to four blocks. The fourth Spark contributes no fixed-size rows.
    let (up, down) = codes[&id][1];
    let share = fitq2_spark_share_bytes_for_local_width_codes(h, 128, false, up, down).unwrap();
    assert_eq!(exact.max_expert_pull_bytes, 3 * share);
    assert_eq!(exact.pull_slot_stride_bytes, (3 * share).next_multiple_of(4096));
    assert!(exact.pull_area_raw_bytes < dry.pull_area_raw_bytes);
    let frame = lane_meta_table_bytes(e).unwrap() + (12 * e + 8 * resident_bitset_words(e)) as u64;
    assert_eq!(exact.lane_meta_stage_bytes, frame * ONLINE_STEP_EVENT_RING as u64);

    let decode_only = dry.for_staged(&layers, &codes, false).unwrap();
    assert_eq!(exact.lane_meta_stage_bytes - decode_only.lane_meta_stage_bytes,
        (8 * resident_bitset_words(e) * ONLINE_STEP_EVENT_RING) as u64);

    // A complete layer cannot have an online code table. Reject stale
    // metadata instead of hiding it behind a smaller partial fill.
    let mut stale = codes.clone();
    stale.insert(other, codes[&id].clone());
    let err = dry.for_staged(&layers, &stale, false).unwrap_err();
    assert!(err.to_string().contains("unexpected online expert codes"), "{err}");

    layers[0].1.layer_wide.as_mut().unwrap().compact_blocks = None;
    let err = dry.for_staged(&layers, &codes, false).unwrap_err();
    assert!(err.to_string().contains("compact width map mismatch"), "{err}");
}

#[test]
fn fitq2_trunk_routed_expert_proj_admits_plain8_fq6_and_exact_bf16_with_zero_other_bytes() {
    use crate::families::nemochonk::{
        config::CoreNumericsMode,
        fitq2::{
            plan_core_dense_staging, plan_core_exact_staging, verify_fitq2_program_bank,
            Fitq2Catalog, Fitq2ProgramBankRequest,
        },
        weights as nemochonk_weights,
    };
    use cuteafd_loader_io::formats::exl3_storage::{Exl3Codebook, FITQ_Q4K6};
    use cuteafd_loader_placement::{
        formats::trellis_core::{CoreSplit, CoreWeightLayout},
        placement::AttentionPlacement,
        plan::{
            checkpoint::{Checkpoint, CheckpointView, CoreView},
            fitq_decode, fitq_prefill,
            format::{Encoding, QuantOperand},
        },
    };
    use cuteafd_loader_plan::plan::{
        family::Family,
        spec::{Component, TensorRole},
        MediaMode, PlanInput, RuntimeStatus,
    };
    use sha2::{Digest, Sha256};

    let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));

    for (label, params) in [("nano", nano_params_json()), ("flash", flash_params_json())] {
        let preview = NemoChonkConfig::from_params(&params).unwrap();
        let moe_subs: Vec<usize> = preview
            .moe_blocks()
            .into_iter()
            .map(|b| preview.blocks[b].mixer_sublayer)
            .collect();
        assert!(moe_subs.len() >= 3, "{label}: expected >= 3 MoE sublayers");
        let (sub_plain8, sub_fq6, sub_exact) = (moe_subs[0], moe_subs[1], moe_subs[2]);
        let d = preview.dim;
        let latent = preview.moe.expert_latent_dim;

        // 1. Mixed checkpoint: sub_plain8 uses plain8, sub_fq6 uses fq6, sub_exact keeps BF16.
        let dir = tempfile::tempdir().unwrap();
        let overrides = vec![
            (format!("layers.{sub_plain8}.routed_expert_down_proj"), "plain8"),
            (format!("layers.{sub_plain8}.routed_expert_up_proj"), "plain8"),
            (format!("layers.{sub_fq6}.routed_expert_down_proj"), "fq6"),
            (format!("layers.{sub_fq6}.routed_expert_up_proj"), "fq6"),
            (format!("layers.{sub_exact}.routed_expert_down_proj"), "exact"),
            (format!("layers.{sub_exact}.routed_expert_up_proj"), "exact"),
        ];
        let opts = Fitq2FixtureOpts {
            core_code: "fq6",
            core_code_overrides: overrides,
            routed_codes: vec!["fq2p5", "fq3p5"],
            mtp_routed_fitq2: true,
            include_mtp: true,
            quantized_mtp_linear: false,
            quantize_extra_mtp: true,
            quantize_trunk_routed_proj: true,
            include_vision: false,
            a8_block_size: Some(Some(128)),
            ..Default::default()
        };
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(dir.path(), &params, &opts, &sha);
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let manifest = view.fitq2().expect("FITQ 2.0 manifest");

        for ranks in [1usize, 2usize] {
            let catalog = Fitq2Catalog::open(&cfg, &view, ranks).unwrap();
            assert_eq!(catalog.core_mode, CoreNumericsMode::Fitq2Native { uniform_width: None });

            // Quantized trunk routed projections are in core_projections (CoreSplit::Whole) and
            // NEVER in exact_tensors; exact BF16 ones are in exact_tensors and NEVER in core_projections.
            for (sub, want_bits) in [(sub_plain8, 8usize), (sub_fq6, FITQ_Q4K6)] {
                for (leaf, shape) in [
                    ("routed_expert_down_proj", [latent, d]),
                    ("routed_expert_up_proj", [d, latent]),
                ] {
                    let stem = format!("layers.{sub}.{leaf}");
                    let proj = catalog
                        .core_projections
                        .get(&stem)
                        .unwrap_or_else(|| panic!("{label} TP{ranks}: missing {stem}"));
                    assert_eq!(proj.shape, shape, "{label} {stem}");
                    assert_eq!(proj.bits, want_bits, "{label} {stem}");
                    assert_eq!(proj.split, CoreSplit::Whole, "{label} {stem} must be replicated Whole");
                    assert_eq!(proj.codebook, Exl3Codebook::FitqF32);
                    let wname = format!("{stem}.weight");
                    assert!(
                        !catalog.exact_tensors.iter().any(|(n, _, _)| n == &wname),
                        "{label} {stem} must not be in exact_tensors"
                    );
                }
            }
            for leaf in ["routed_expert_down_proj", "routed_expert_up_proj"] {
                let stem = format!("layers.{sub_exact}.{leaf}");
                let wname = format!("{stem}.weight");
                assert!(
                    !catalog.core_projections.contains_key(&stem),
                    "{label} {stem} exact BF16 must not be in core_projections"
                );
                assert!(
                    catalog.exact_tensors.iter().any(|(n, _, _)| n == &wname),
                    "{label} {stem} exact BF16 must be in exact_tensors"
                );
            }

            // `fitq2_dense_slices` admits quantized trunk routed projections with tp=1 & exact bytes,
            // and omits exact BF16 ones.
            let slices = NEMOCHONK
                .fitq2_dense_slices(&view, ranks, AttentionPlacement::Heads)
                .unwrap()
                .expect("NemoChonk dense_slices");
            for sub in [sub_plain8, sub_fq6] {
                for leaf in ["routed_expert_down_proj", "routed_expert_up_proj"] {
                    let stem = format!("layers.{sub}.{leaf}");
                    let slice = slices
                        .get(&stem)
                        .unwrap_or_else(|| panic!("{label} TP{ranks}: missing dense_slice {stem}"));
                    assert_eq!(slice.tp, 1, "{label} {stem} replicated -> tp=1");
                    let proj = &catalog.core_projections[&stem];
                    let layout = CoreWeightLayout::new(
                        proj,
                        cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output,
                        0,
                        1,
                    )
                    .unwrap();
                    let [payload, input_signs, output_signs] = layout.allocation_extents();
                    let row_scales = layout.codebook.row_scale_bytes(layout.shape[0]) as u64;
                    assert_eq!(slice.bytes.tiles, payload - row_scales);
                    assert_eq!(slice.bytes.row_scales, row_scales);
                    assert_eq!(slice.bytes.input_signs, input_signs);
                    assert_eq!(slice.bytes.output_signs, output_signs);
                }
            }
            for leaf in ["routed_expert_down_proj", "routed_expert_up_proj"] {
                let stem = format!("layers.{sub_exact}.{leaf}");
                assert!(!slices.contains_key(&stem), "{label} exact {stem} must not be in dense_slices");
            }

            // Staging view parity against `trunk_core_regions_with_compact` on EVERY rank (replicated on TP2).
            let fp8_empty = std::collections::BTreeMap::new();
            for rank in 0..ranks {
                let regions = nemochonk_weights::trunk_core_regions_with_compact(
                    &cfg,
                    &catalog.exact_tensors,
                    catalog.core_mode,
                    rank,
                    ranks,
                    &catalog.core_projections,
                    &fp8_empty,
                )
                .unwrap();
                let dense_plans =
                    plan_core_dense_staging(&cfg, &catalog, manifest, rank, ranks, false).unwrap();
                let exact_plan =
                    plan_core_exact_staging(&cfg, &catalog, manifest, rank, ranks, false).unwrap();
                let mut staged = std::collections::BTreeMap::new();
                for (name, bytes) in exact_plan.arena_regions().unwrap() {
                    assert!(staged.insert(name, bytes).is_none());
                }
                for plan in &dense_plans {
                    for (name, bytes) in plan.arena_regions() {
                        assert!(staged.insert(name, bytes).is_none());
                    }
                }
                let expected_map: std::collections::BTreeMap<String, usize> =
                    regions.into_iter().collect();
                assert_eq!(staged, expected_map, "{label} TP{ranks} rank {rank} view parity");
                for sub in [sub_plain8, sub_fq6] {
                    assert!(dense_plans.iter().any(|p| p.stem == format!("layers.{sub}.routed_expert_down_proj")));
                    assert!(dense_plans.iter().any(|p| p.stem == format!("layers.{sub}.routed_expert_up_proj")));
                }
                assert!(exact_plan.verbatim.iter().any(|t| t.record_name == format!("layers.{sub_exact}.routed_expert_down_proj.weight")));
                assert!(exact_plan.verbatim.iter().any(|t| t.record_name == format!("layers.{sub_exact}.routed_expert_up_proj.weight")));
            }
        }

        // `Model::accepts` distinguishes quantized trunk routed projections from exact BF16 ones.
        let cp = Checkpoint::open_view(&view).unwrap();
        let model = NEMOCHONK.open(&cp).unwrap();
        let role = TensorRole::layer(Component::LatentProjection, 1);
        let fitq_operand = |bits: usize, shape: Vec<usize>| QuantOperand {
            encoding: Encoding::Exl3 { bits },
            container: "u16".into(),
            logical: shape.clone(),
            stored: shape,
            scale: None,
            input_scale: None,
            global_scale: None,
            companions: vec!["fitq".into(), "suh".into(), "svh".into(), "fitq_srow".into()],
            expert_scale: None,
        };
        let bf16_operand = |shape: Vec<usize>| QuantOperand {
            encoding: Encoding::Bf16,
            container: "bf16".into(),
            logical: shape.clone(),
            stored: shape,
            scale: None,
            input_scale: None,
            global_scale: None,
            companions: vec![],
            expert_scale: None,
        };
        assert!(model
            .accepts(&role, &format!("layers.{sub_plain8}.routed_expert_down_proj"), &mut fitq_operand(8, vec![latent, d]))
            .is_ok());
        assert!(model
            .accepts(&role, &format!("layers.{sub_plain8}.routed_expert_down_proj"), &mut bf16_operand(vec![latent, d]))
            .is_err());
        assert!(model
            .accepts(&role, &format!("layers.{sub_fq6}.routed_expert_up_proj"), &mut fitq_operand(FITQ_Q4K6, vec![d, latent]))
            .is_ok());
        assert!(model
            .accepts(&role, &format!("layers.{sub_fq6}.routed_expert_up_proj"), &mut fitq_operand(8, vec![d, latent]))
            .is_err());
        assert!(model
            .accepts(&role, &format!("layers.{sub_exact}.routed_expert_down_proj"), &mut bf16_operand(vec![latent, d]))
            .is_ok());
        assert!(model
            .accepts(&role, &format!("layers.{sub_exact}.routed_expert_down_proj"), &mut fitq_operand(FITQ_Q4K6, vec![latent, d]))
            .is_err());

        // Full `cuteafd plan` executable admission with synthetic C5/C6 bank (`other_bytes == 0`).
        let catalog_tp2 = Fitq2Catalog::open(&cfg, &view, 2).unwrap();
        let bank_dir = tempfile::tempdir().unwrap();
        let bank_manifest = write_synthetic_nemochonk_fitq2_program_bank(
            bank_dir.path(),
            &cfg,
            &catalog_tp2,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1, 2],
                spark_worlds: vec![2],
                include_mtp: true,
                ..Default::default()
            },
        );
        augment_dense_a8(&bank_manifest, &cfg, &[1, 2]);
        add_synthetic_nemochonk_fitq2_a8_prefill_exports(bank_dir.path(), &cfg, &catalog_tp2);
        add_synthetic_nemochonk_fitq2_a8_decode_exports(bank_dir.path(), &cfg, &catalog_tp2);

        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        let topologies: &[(usize, usize)] = if label == "nano" {
            &[(1, 0), (2, 0), (1, 2)]
        } else {
            &[(2, 0), (1, 2)]
        };
        for &(rtx, sparks) in topologies {
            for (prefill_req, decode_req) in [
                (fitq_prefill::Request::Exact, fitq_decode::Request::EXACT),
                (fitq_prefill::Request::Int8, fitq_decode::Request::INT8),
            ] {
                let mut plan_opts = plan_options(rtx, sparks, 16, 64);
                plan_opts.vision = MediaMode::Off;
                plan_opts.fitq_prefill = prefill_req;
                plan_opts.fitq_decode = decode_req;
                let layout = plan_opts.layout.as_mut().unwrap();
                layout.rtx_bytes = vec![PRO_TOTAL_BYTES; rtx];
                layout.native_mtp_layers = 3;
                layout.decode_graphs = false;
                layout.host_cache_bytes = Some(0);
                layout.fitq_prefill = prefill_req;
                layout.fitq_decode = decode_req;
                layout.workspace_manifest = Some(bank_manifest.clone());

                let report = input.plan(&plan_opts).unwrap();
                assert!(
                    report.fits && report.placement_supported && report.executable(),
                    "{label} {rtx}xRTX+{sparks}xSpark prefill={prefill_req} decode={decode_req} failed: {:?}",
                    report.hints
                );
                assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
                let mem = report.memory_layout.as_ref().unwrap();
                for dev in &mem.devices {
                    assert!(
                        !dev.items.iter().any(|item| item.group.eq_ignore_ascii_case("other")),
                        "{label} device {} must have 0 other_bytes",
                        dev.name()
                    );
                }
            }
        }

        // Verify program bank check directly on quantized trunk geometries.
        let cat1 = Fitq2Catalog::open(&cfg, &view, 1).unwrap();
        let bank_rep = verify_fitq2_program_bank(
            &cfg,
            &cat1,
            &Fitq2ProgramBankRequest {
                manifest_path: &bank_manifest,
                rtx_gpus: 1,
                sparks: 0,
                onboard_layers: moe_subs.len(),
                mtp: true,
                decode_rows: 64,
                prefill_rows: 2048,
                prefill_waves: 1,
                fitq_prefill: fitq_prefill::Request::Int8,
                fitq_decode: fitq_decode::Decode {
                    core: fitq_decode::Policy::Int8,
                    routed: fitq_decode::Policy::Int8,
                },
            },
        )
        .unwrap();
        assert!(bank_rep.dense_policies_verified > 0);
    }

    // 2. Fail-closed negative checks: quantizing `routed_expert_norm` or `gate` or a non-MoE
    //    `routed_expert_down_proj` must still be refused by both `Fitq2Catalog::open` and
    //    `fitq2_dense_slices`.
    let tiny = tiny_params_json();
    let base_dir = tempfile::tempdir().unwrap();
    let cfg = write_fitq2_nemochonk_snapshot_with_sha(
        base_dir.path(),
        &tiny,
        &Fitq2FixtureOpts {
            core_code: "fq6",
            quantize_trunk_routed_proj: true,
            include_mtp: true,
            quantize_extra_mtp: true,
            ..Default::default()
        },
        &sha,
    );
    let moe_sub = cfg.blocks[cfg.moe_blocks()[0]].mixer_sublayer;
    let raw_manifest: Value =
        serde_json::from_slice(&std::fs::read(base_dir.path().join("fitq_manifest.json")).unwrap())
            .unwrap();
    // Swap/move the MTP `routed_expert_down_proj` linear record (disjoint safetensor parts from
    // all trunk tensors) onto each forbidden trunk key so zero parts are aliased or orphaned and
    // every other trunk tensor stays valid.
    let mtp_down_key = "mtp_layers.0.routed_expert_down_proj.weight";
    let template_linear = raw_manifest["tensors"][mtp_down_key].clone();

    for forbidden in [
        format!("layers.{moe_sub}.gate.weight"),
        format!("layers.{moe_sub}.routed_expert_norm.weight"),
        "layers.0.routed_expert_down_proj.weight".to_owned(),
    ] {
        let mut mutated = raw_manifest.clone();
        let tensors = mutated["tensors"].as_object_mut().unwrap();
        let displaced = tensors.remove(&forbidden);
        tensors.remove(mtp_down_key);
        if let Some(prev) = displaced {
            tensors.insert(mtp_down_key.to_owned(), prev);
        }
        tensors.insert(forbidden.clone(), template_linear.clone());
        std::fs::write(
            base_dir.path().join("fitq_manifest.json"),
            serde_json::to_vec(&mutated).unwrap(),
        )
        .unwrap();
        let bad_view = CheckpointView::select(base_dir.path(), CoreView::Original).unwrap();
        let stem = forbidden.strip_suffix(".weight").unwrap_or(&forbidden);
        assert!(
            Fitq2Catalog::open(&cfg, &bad_view, 1).is_err(),
            "{forbidden}: Fitq2Catalog::open must refuse unauthorized quantized tensor"
        );
        let dense_err = cuteafd_loader_placement::formats::fitq2::dense_slices(
            &bad_view,
            1,
            &crate::families::nemochonk::fitq2::fitq2_trunk_expected(&cfg),
            super::FITQ_DENSE_WIDTHS,
            |s| crate::families::nemochonk::fitq2::fitq2_trunk_split(&cfg, s, 1),
        )
        .unwrap_err();
        assert!(
            format!("{dense_err:#}").contains("native keep-list forbids core quantization")
                && format!("{dense_err:#}").contains(stem),
            "{forbidden}: unexpected dense_slices error: {dense_err:#}"
        );
        assert!(
            NEMOCHONK
                .fitq2_dense_slices(&bad_view, 1, AttentionPlacement::Heads)
                .is_err(),
            "{forbidden}: Family::fitq2_dense_slices must refuse unauthorized quantized tensor"
        );
    }
}
