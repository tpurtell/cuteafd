//! Ling-3.2-flash (`bailing_moe_v3_vl`, text `bailing_hybrid`) configuration
//! reader shared by `cuteafd plan` and placement admission.
//!
//! Read from the checkpoint's own `config.json`; checked against
//! `inclusionAI/Ling-3.2-flash@e3042e5f` (`fixtures/config.json`) and the
//! reference `python/reference/families/ling3/model.py` (`Config.parse`).
//! Every architectural switch the runtime would depend on is validated here,
//! so a checkpoint that differs is refused with its own key named rather than
//! planned with the wrong geometry.
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::Value;

/// HF `model_type` of the wrapper (`BailingMoeV3VLForConditionalGeneration`).
pub const MODEL_TYPE: &str = "bailing_moe_v3_vl";
/// `text_config.model_type`.
pub const TEXT_MODEL_TYPE: &str = "bailing_hybrid";

/// One decoder layer's token mixer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ling3Attention {
    /// Kimi Delta Attention: 64 x 128 recurrent state, three separate causal
    /// short convolutions, projected (no-LoRA) lower-bound decay gate.
    Kda,
    /// Gated MLA: DeepSeek-V3 MLA with interleaved (M-)RoPE and a head-wise
    /// sigmoid output gate.
    Mla,
}

#[derive(Debug, Clone, Deserialize)]
struct RawText {
    model_type: String,
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    max_position_embeddings: u64,
    intermediate_size: usize,
    first_k_dense_replace: usize,
    moe_intermediate_size: usize,
    moe_shared_expert_intermediate_size: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    routed_scaling_factor: f64,
    score_function: String,
    moe_router_enable_expert_bias: bool,
    router_dtype: String,
    norm_topk_prob: bool,
    num_attention_heads: usize,
    head_dim: usize,
    num_kv_heads_for_linear_attn: usize,
    short_conv_kernel_size: usize,
    layer_group_size: usize,
    no_kda_lora: bool,
    use_kda_lora: bool,
    kda_safe_gate: bool,
    kda_lower_bound: f64,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    rope_theta: f64,
    #[serde(default)]
    mrope_section: Vec<usize>,
    rms_norm_eps: f64,
    gated_attention_proj_granularity_type: String,
    expert_swiglu_limit_list: Vec<f64>,
    share_expert_swiglu_limit_list: Vec<f64>,
    #[serde(default, rename = "use_nGPT")]
    use_ngpt: bool,
    #[serde(default)]
    scale_router_input: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct RawVision {
    depth: usize,
    hidden_size: usize,
    num_heads: usize,
    intermediate_size: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    temporal_patch_size: usize,
    out_hidden_size: usize,
    num_position_embeddings: usize,
    #[serde(default)]
    disable_merger_proj: bool,
    #[serde(default)]
    deepstack_visual_indexes: Vec<usize>,
}

/// The bundled Qwen3-VL-style tower (no DeepStack, LayerNorm-only merger) and
/// the top-level `linear_proj` projector (`out_hidden_size` -> hidden).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ling3Vision {
    pub depth: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub patch: usize,
    pub spatial_merge: usize,
    pub temporal_patch: usize,
    /// Merged-token width the projector reads (`4 * hidden` after the 2x2 merge).
    pub merged: usize,
    pub position_embeddings: usize,
}

/// Ling-3.2-flash's canonical architecture, the one view plan and admission share.
#[derive(Debug, Clone, PartialEq)]
pub struct Ling3Config {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
    pub max_position: u64,
    /// Token mixer per decoder layer.
    pub attention: Vec<Ling3Attention>,
    /// Layers `0..first_dense` run a dense SwiGLU of `dense_intermediate`.
    pub first_dense: usize,
    pub dense_intermediate: usize,
    pub experts: usize,
    pub topk: usize,
    pub moe_intermediate: usize,
    /// One always-on shared expert of this width (0: none).
    pub shared_intermediate: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling: f64,
    /// KDA and MLA heads (`num_attention_heads`).
    pub heads: usize,
    /// KDA head dim (K and V).
    pub kda_head_dim: usize,
    /// Causal depthwise short-conv taps (q, k and v each).
    pub conv_kernel: usize,
    pub kda_lower_bound: f64,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_dim: usize,
    pub qk_rope_dim: usize,
    pub v_head_dim: usize,
    pub rope_theta: f64,
    /// `[t, h, w]` frequency-pair sections of the "video_rope" M-RoPE layout.
    pub mrope_section: Vec<usize>,
    pub rms_norm_eps: f64,
    /// SwiGLU limit per layer for routed experts (0: unclamped).
    pub routed_limits: Vec<f64>,
    /// SwiGLU limit per layer for the shared expert (and dense FFN) (0: unclamped).
    pub shared_limits: Vec<f64>,
    pub vision: Option<Ling3Vision>,
}

/// The text configuration object: `text_config` when present, else the root.
fn text_config(config: &Value) -> &Value {
    config.get("text_config").filter(|value| value.is_object()).unwrap_or(config)
}

impl Ling3Vision {
    pub(super) fn optional(config: &Value) -> Result<Option<Self>> {
        Ok(match config.get("vision_config").filter(|value| !value.is_null()) {
            None => None,
            Some(value) => {
                let raw: RawVision = serde_json::from_value(value.clone()).context("Ling-3.2-flash vision_config")?;
                ensure!(raw.disable_merger_proj && raw.deepstack_visual_indexes.is_empty(),
                    "Ling-3.2-flash's tower is the norm-only merger without DeepStack");
                let merge = raw.spatial_merge_size.checked_mul(raw.spatial_merge_size)
                    .context("Ling-3.2-flash vision spatial_merge_size overflows")?;
                ensure!(raw.hidden_size.checked_mul(merge) == Some(raw.out_hidden_size),
                    "Ling-3.2-flash merged width {} must be {} x {merge}", raw.out_hidden_size, raw.hidden_size);
                Some(Ling3Vision { depth: raw.depth, hidden: raw.hidden_size, heads: raw.num_heads,
                    intermediate: raw.intermediate_size, patch: raw.patch_size, spatial_merge: raw.spatial_merge_size,
                    temporal_patch: raw.temporal_patch_size, merged: raw.out_hidden_size,
                    position_embeddings: raw.num_position_embeddings })
            }
        })
    }
}

impl Ling3Config {
    /// Whether `config` is a Ling-3.2-flash checkpoint (any view of it), and not Ling-3.3-flash or its drafter.
    pub fn detect(config: &Value) -> bool {
        use cuteafd_loader_placement::plan::checkpoint::header_policy::{ling_model, LingModel};
        ling_model(config) == Some(LingModel::Flash32)
    }

    pub fn from_hf(config: &Value) -> Result<Self> {
        ensure!(Self::detect(config), "Ling-3.2-flash config.json model_type must be {MODEL_TYPE}, \
            without the index_compress_ratio of Ling-3.3-flash or the dspark_config of its drafter");
        let raw: RawText = serde_json::from_value(text_config(config).clone())
            .context("Ling-3.2-flash text_config")?;
        ensure!(raw.model_type == TEXT_MODEL_TYPE,
            "Ling-3.2-flash text_config.model_type must be {TEXT_MODEL_TYPE}, found {}", raw.model_type);
        let layers = raw.num_hidden_layers;
        ensure!(layers > 0 && raw.layer_group_size > 0, "Ling-3.2-flash needs layers and a layer_group_size");
        // Both per-layer lists must cover num_hidden_layers before any schedule is
        // sized from it, so a malformed layer count is a named error, not an allocation.
        for (name, list) in [("expert_swiglu_limit_list", &raw.expert_swiglu_limit_list),
            ("share_expert_swiglu_limit_list", &raw.share_expert_swiglu_limit_list)] {
            ensure!(list.len() == layers, "Ling-3.2-flash {name} has {} entries for {layers} layers", list.len());
        }
        // modeling L1633 / ARCH section 2: the last layer of every group, and every
        // layer past the final whole group, is softmax attention.
        let tail = layers / raw.layer_group_size * raw.layer_group_size;
        let attention = (0..layers).map(|layer| if (layer + 1) % raw.layer_group_size == 0 || layer >= tail {
            Ling3Attention::Mla } else { Ling3Attention::Kda }).collect::<Vec<_>>();

        // The KDA variant this family describes: no LoRA decay, lower-bound gate,
        // no GQA, separate q/k/v short convolutions.
        ensure!(raw.no_kda_lora && !raw.use_kda_lora,
            "Ling-3.2-flash KDA must use the projected decay (no_kda_lora=true, use_kda_lora=false)");
        ensure!(raw.kda_safe_gate && raw.kda_lower_bound < 0.0 && raw.kda_lower_bound.is_finite(),
            "Ling-3.2-flash KDA needs the lower-bound gate (kda_safe_gate, negative kda_lower_bound)");
        ensure!(raw.num_kv_heads_for_linear_attn == 0,
            "Ling-3.2-flash KDA has no grouped key heads (num_kv_heads_for_linear_attn must be 0)");
        ensure!(raw.short_conv_kernel_size >= 2, "Ling-3.2-flash short_conv_kernel_size must be at least 2");
        ensure!(raw.head_dim == 128, "Ling-3.2-flash KDA head_dim must be 128, found {}", raw.head_dim);
        ensure!(raw.num_attention_heads.checked_mul(raw.head_dim).is_some_and(|width|
            raw.hidden_size.checked_mul(2) == Some(width)),
            "Ling-3.2-flash KDA width {} x {} must be twice hidden {}", raw.num_attention_heads, raw.head_dim,
            raw.hidden_size);
        ensure!(raw.gated_attention_proj_granularity_type == "head_wise",
            "Ling-3.2-flash MLA output gate must be head_wise, found {}", raw.gated_attention_proj_granularity_type);
        ensure!(raw.kv_lora_rank == cuteafd_core::MLA_LATENT_DIMS && raw.qk_rope_head_dim == cuteafd_core::MLA_ROPE_DIMS,
            "Ling-3.2-flash MLA records need latent {} + RoPE {}, found {} + {}", cuteafd_core::MLA_LATENT_DIMS,
            cuteafd_core::MLA_ROPE_DIMS, raw.kv_lora_rank, raw.qk_rope_head_dim);
        ensure!(raw.q_lora_rank > 0, "Ling-3.2-flash MLA needs a q_lora_rank");
        if !raw.mrope_section.is_empty() {
            let covered = raw.mrope_section.iter().try_fold(0usize, |sum, &n| sum.checked_add(n))
                .and_then(|sum| sum.checked_mul(2));
            ensure!(covered == Some(raw.qk_rope_head_dim),
                "Ling-3.2-flash mrope_section {:?} must cover the {} RoPE dims in pairs", raw.mrope_section,
                raw.qk_rope_head_dim);
        }
        ensure!(!raw.use_ngpt && !raw.scale_router_input, "Ling-3.2-flash does not use nGPT or router input scaling");

        // Routing: fp32 sigmoid with selection-only bias, group-limited top-k (#504).
        ensure!(raw.score_function == "sigmoid" && raw.moe_router_enable_expert_bias && raw.norm_topk_prob,
            "Ling-3.2-flash router must be sigmoid with expert_bias and normalized top-k");
        ensure!(raw.router_dtype == "fp32", "Ling-3.2-flash router_dtype must be fp32, found {}", raw.router_dtype);
        ensure!(raw.routed_scaling_factor.is_finite() && raw.routed_scaling_factor > 0.0,
            "Ling-3.2-flash routed_scaling_factor must be positive");
        let (n_group, topk_group) = cuteafd_loader_io::shared::router::parse_router_groups(text_config(config), "ling3",
            raw.num_experts, raw.num_experts_per_tok)?;
        ensure!(raw.first_k_dense_replace < layers, "Ling-3.2-flash first_k_dense_replace leaves no MoE layer");
        ensure!(raw.moe_intermediate_size > 0 && raw.num_experts > 0 && raw.num_experts_per_tok > 0,
            "Ling-3.2-flash MoE geometry is empty");
        // Expert slices find the intermediate axis by size (whole, 16-wide EXL3 tiles,
        // 128-wide scale blocks); a hidden axis of any of those sizes would be ambiguous.
        let axes = |n: usize| [n, n / 16, n / 128];
        ensure!(axes(raw.moe_intermediate_size).iter().all(|i| *i == 0 || !axes(raw.hidden_size).contains(i)),
            "Ling-3.2-flash moe_intermediate_size {} aliases hidden_size {} in its expert axes (whole, /16 or /128)",
            raw.moe_intermediate_size, raw.hidden_size);

        // Per-layer SwiGLU limits (D2, ARCH section 2): routed and shared lists.
        for (name, list) in [("expert_swiglu_limit_list", &raw.expert_swiglu_limit_list),
            ("share_expert_swiglu_limit_list", &raw.share_expert_swiglu_limit_list)] {
            ensure!(list.iter().all(|&limit| limit.to_bits() == 0 || limit == 10.0),
                "Ling-3.2-flash {name} requires explicit +0.0 (off) or 10.0 limits");
            ensure!(list[..raw.first_k_dense_replace].iter().all(|&limit| limit == 0.0),
                "Ling-3.2-flash {name} clamps a dense layer");
        }

        let vision = Ling3Vision::optional(config)?;
        // The reference parser rejects tying at either level (wrapper or text_config).
        if [config, text_config(config)].iter().any(|level|
            level.get("tie_word_embeddings").and_then(Value::as_bool) == Some(true)) {
            bail!("Ling-3.2-flash has an untied lm_head (tie_word_embeddings must be false)");
        }
        Ok(Self {
            hidden: raw.hidden_size,
            vocab: raw.vocab_size,
            layers,
            max_position: raw.max_position_embeddings,
            attention,
            first_dense: raw.first_k_dense_replace,
            dense_intermediate: raw.intermediate_size,
            experts: raw.num_experts,
            topk: raw.num_experts_per_tok,
            moe_intermediate: raw.moe_intermediate_size,
            shared_intermediate: raw.moe_shared_expert_intermediate_size,
            n_group,
            topk_group,
            routed_scaling: raw.routed_scaling_factor,
            heads: raw.num_attention_heads,
            kda_head_dim: raw.head_dim,
            conv_kernel: raw.short_conv_kernel_size,
            kda_lower_bound: raw.kda_lower_bound,
            q_lora_rank: raw.q_lora_rank,
            kv_lora_rank: raw.kv_lora_rank,
            qk_nope_dim: raw.qk_nope_head_dim,
            qk_rope_dim: raw.qk_rope_head_dim,
            v_head_dim: raw.v_head_dim,
            rope_theta: raw.rope_theta,
            mrope_section: raw.mrope_section,
            rms_norm_eps: raw.rms_norm_eps,
            routed_limits: raw.expert_swiglu_limit_list,
            shared_limits: raw.share_expert_swiglu_limit_list,
            vision,
        })
    }

    /// KDA channels (`heads x head_dim`): every q/k/v/f/g projection's width.
    pub fn kda_width(&self) -> usize { self.heads * self.kda_head_dim }

    pub fn kda_layers(&self) -> Vec<usize> {
        (0..self.layers).filter(|&layer| self.attention[layer] == Ling3Attention::Kda).collect()
    }

    pub fn mla_layers(&self) -> Vec<usize> {
        (0..self.layers).filter(|&layer| self.attention[layer] == Ling3Attention::Mla).collect()
    }

    pub fn routed_layers(&self) -> Vec<usize> { (self.first_dense..self.layers).collect() }

    pub fn is_moe(&self, layer: usize) -> bool { layer >= self.first_dense && layer < self.layers }

    /// MLA query head width (`qk_nope + qk_rope`).
    pub fn q_head_dim(&self) -> usize { self.qk_nope_dim + self.qk_rope_dim }

    /// The native MTP (NextN) layer index: config.json carries no
    /// `num_nextn_predict_layers` (HF ignores the layer), so presence comes
    /// from the weight map (`model.layers.{layers}.eh_proj.weight`).
    pub fn mtp_layer(&self) -> usize { self.layers }

    /// SwiGLU limit of `layer`'s routed experts (`shared`: its shared expert
    /// or dense FFN), `None` when unclamped.
    pub fn swiglu_limit(&self, layer: usize, shared: bool) -> Option<f32> {
        let list = if shared { &self.shared_limits } else { &self.routed_limits };
        list.get(layer).copied().filter(|&limit| limit > 0.0).map(|limit| limit as f32)
    }

    /// Logical per-layer activation contract. Presence of the independent MTP
    /// layer comes from validated checkpoint headers, not the config list length.
    pub fn activation(&self, layer: usize, shared: bool, mtp: bool) -> Option<cuteafd_core::FfnActivation> {
        use cuteafd_core::FfnActivation;
        if layer > self.layers || (layer == self.layers && !mtp)
            || (!shared && layer < self.first_dense) {
            return None;
        }
        Some(match self.swiglu_limit(layer, shared) {
            Some(limit) => FfnActivation::SiluPostClampFp32Product { limit },
            None if shared => FfnActivation::SiluBf16Product { limit: None },
            None => FfnActivation::SiluFp32Once,
        })
    }

    pub fn routed_meta(&self) -> cuteafd_loader_placement::family_options::LingRoutedMeta {
        let layer_activations = (0..self.layers)
            .map(|layer| {
                self.activation(layer, false, false)
                    .unwrap_or(cuteafd_core::FfnActivation::SiluFp32Once)
            })
            .collect();
        cuteafd_loader_placement::family_options::LingRoutedMeta {
            layers: self.layers,
            first_dense: self.first_dense,
            hidden: self.hidden,
            moe_intermediate: self.moe_intermediate,
            experts: self.experts,
            topk: self.topk,
            layer_activations,
        }
    }

    /// Distinct routed limits, in layer order of first use (for the expert-kernel hint).
    pub fn clamped_layers(&self) -> Vec<usize> {
        (0..self.layers).filter(|&layer| self.swiglu_limit(layer, false).is_some()
            || self.swiglu_limit(layer, true).is_some()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn official() -> Value {
        serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/ling3/fixtures/config.json")).unwrap()
    }

    #[test]
    fn official_layer_pattern_and_geometry() {
        let cfg = Ling3Config::from_hf(&official()).unwrap();
        assert_eq!(cfg.layers, 72);
        assert_eq!(cfg.mla_layers(), vec![7, 15, 23, 31, 39, 47, 55, 63, 71]);
        assert_eq!(cfg.kda_layers().len(), 63);
        assert_eq!(cfg.routed_layers().len(), 68);
        assert_eq!((cfg.first_dense, cfg.dense_intermediate), (4, 10240));
        assert_eq!((cfg.experts, cfg.topk, cfg.moe_intermediate, cfg.shared_intermediate), (512, 8, 1280, 1280));
        assert_eq!((cfg.n_group, cfg.topk_group), (8, 4));
        assert_eq!((cfg.heads, cfg.kda_head_dim, cfg.kda_width(), cfg.conv_kernel), (64, 128, 8192, 4));
        assert_eq!((cfg.q_lora_rank, cfg.kv_lora_rank, cfg.qk_nope_dim, cfg.qk_rope_dim, cfg.v_head_dim),
            (1536, 512, 128, 64, 128));
        assert_eq!(cfg.mrope_section, vec![8, 12, 12]);
        assert_eq!(cfg.clamped_layers(), (64..72).collect::<Vec<_>>());
        assert_eq!(cfg.swiglu_limit(64, false), Some(10.0));
        assert_eq!(cfg.swiglu_limit(64, true), Some(10.0));
        assert_eq!(cfg.swiglu_limit(63, false), None);
        assert_eq!(cfg.mtp_layer(), 72);
        let vision = cfg.vision.unwrap();
        assert_eq!((vision.depth, vision.hidden, vision.merged), (27, 1152, 4608));
    }

    #[test]
    fn activation_class_lists_are_exact_and_dense_is_plain() {
        use cuteafd_core::FfnActivation::*;
        let cfg = Ling3Config::from_hf(&official()).unwrap();
        assert_eq!(cfg.activation(3, false, true), None);
        assert_eq!(cfg.activation(3, true, true), Some(SiluBf16Product { limit: None }));
        for layer in [4, 63] {
            assert_eq!(cfg.activation(layer, false, true), Some(SiluFp32Once));
            assert_eq!(cfg.activation(layer, true, true), Some(SiluBf16Product { limit: None }));
        }
        for layer in [64, 71] {
            assert_eq!(cfg.activation(layer, false, true), Some(SiluPostClampFp32Product { limit: 10.0 }));
            assert_eq!(cfg.activation(layer, true, true), Some(SiluPostClampFp32Product { limit: 10.0 }));
        }
        assert_eq!(cfg.activation(72, false, false), None);
        assert_eq!(cfg.activation(72, false, true), Some(SiluFp32Once));
        assert_eq!(cfg.activation(72, true, true), Some(SiluBf16Product { limit: None }));
        assert_eq!(cfg.activation(73, false, true), None);
        for name in ["expert_swiglu_limit_list", "share_expert_swiglu_limit_list"] {
            for (layer, invalid) in [(0, 10.0), (63, 7.0), (63, -0.0), (63, 10.000001)] {
                let mut config = official();
                config["text_config"][name][layer] = serde_json::json!(invalid);
                assert!(format!("{:#}", Ling3Config::from_hf(&config).unwrap_err()).contains(name));
            }
        }
        // Lists are independent even when the official checkpoint agrees.
        let mut config = official();
        config["text_config"]["share_expert_swiglu_limit_list"][64] = serde_json::json!(0);
        let cfg = Ling3Config::from_hf(&config).unwrap();
        assert_eq!(cfg.activation(64, false, false), Some(SiluPostClampFp32Product { limit: 10.0 }));
        assert_eq!(cfg.activation(64, true, false), Some(SiluBf16Product { limit: None }));
    }

    #[test]
    fn refuses_other_kda_variants_and_routers_naming_the_key() {
        let mut config = official();
        config["text_config"]["use_kda_lora"] = true.into();
        assert!(format!("{:#}", Ling3Config::from_hf(&config).unwrap_err()).contains("no_kda_lora"));
        let mut config = official();
        config["text_config"]["topk_group"] = 9.into();
        assert!(format!("{:#}", Ling3Config::from_hf(&config).unwrap_err()).contains("router groups"));
        let mut config = official();
        config["text_config"]["expert_swiglu_limit_list"] = serde_json::json!([10.0]);
        assert!(format!("{:#}", Ling3Config::from_hf(&config).unwrap_err()).contains("expert_swiglu_limit_list"));
        let mut config = official();
        config["model_type"] = "bailing_moe_v2".into();
        assert!(!Ling3Config::detect(&config));
    }
}
