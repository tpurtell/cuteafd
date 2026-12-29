//! Ling-3.3-flash model arguments from `config.json`, of the official checkpoint or of a package that keeps its values.
//! The programs are compiled for this one model, so every value they depend on must match; a value that differs is
//! refused by name.
use anyhow::{ensure, Context, Result};
use cuteafd_core::{ExpertGeometry, FfnActivation};
use cuteafd_loader_placement::plan::checkpoint::header_policy::{ling_model, LingModel};
use serde_json::{json, Value};

pub const MODEL_TYPE: &str = "bailing_moe_v3_vl";

/// One layer's token mixer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ling33Attention {
    /// Kimi Delta Attention, as in Ling-3.2-flash.
    Kda,
    /// Gated MLA over the blocks its indexer selects.
    SparseMla,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Ling33Config {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
    pub max_position: usize,
    /// By layer.
    pub attention: Vec<Ling33Attention>,
    /// Layers `0..first_dense` have a dense MLP of `dense_intermediate`.
    pub first_dense: usize,
    pub dense_intermediate: usize,
    pub experts: usize,
    pub topk: usize,
    pub moe_intermediate: usize,
    pub shared_intermediate: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling: f64,
    /// Heads of both kinds of attention.
    pub heads: usize,
    pub kda_head_dim: usize,
    pub conv_kernel: usize,
    pub kda_lower_bound: f64,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_dim: usize,
    pub qk_rope_dim: usize,
    pub v_head_dim: usize,
    pub index_heads: usize,
    pub index_head_dim: usize,
    /// The positions an indexer selects. It selects whole blocks: [`Self::index_blocks`].
    pub index_topk: usize,
    /// Positions per block.
    pub index_ratio: usize,
    pub index_norm_eps: f64,
    pub rope_theta: f64,
    /// RoPE pairs per axis: time, height, width.
    pub mrope_section: [usize; 3],
    pub rms_norm_eps: f64,
    /// By layer: the clamp of the routed experts after the SiLU, 0 for none.
    pub routed_limits: Vec<f64>,
    /// The same of the shared expert.
    pub shared_limits: Vec<f64>,
}

/// One object of `config.json`, with its path for messages.
struct Fields<'a>(&'static str, &'a Value);

impl Fields<'_> {
    fn get(&self, key: &str) -> Result<&Value> {
        self.1.get(key).with_context(|| format!("Ling-3.3-flash config lacks {}{key}", self.0))
    }

    fn require(&self, expected: Value) -> Result<()> {
        for (key, expected) in expected.as_object().unwrap() {
            let found = self.get(key)?;
            // -5 and -5.0 are the same number.
            let same = found == expected || found.as_f64().is_some_and(|number| Some(number) == expected.as_f64());
            ensure!(same, "Ling-3.3-flash needs {}{key} = {expected}, found {found}", self.0);
        }
        Ok(())
    }

    fn read<T: serde::de::DeserializeOwned>(&self, key: &str) -> Result<T> {
        serde_json::from_value(self.get(key)?.clone()).with_context(|| format!("Ling-3.3-flash {}{key}", self.0))
    }

    /// One number per layer, each 0 or `on`.
    fn switches(&self, key: &str, layers: usize, on: f64) -> Result<Vec<f64>> {
        let list: Vec<f64> = self.read(key)?;
        ensure!(list.len() == layers, "Ling-3.3-flash {}{key} has {} entries for {layers} layers", self.0, list.len());
        ensure!(list.iter().all(|&x| x == 0.0 || x == on), "Ling-3.3-flash {}{key} has an entry that is not 0 or {on}", self.0);
        Ok(list)
    }

    /// `layer_group_size`: either a positive integer scalar `g` (expanding `(i + 1) % g == 0 || i + 1 == layers`
    /// to SparseMla, else Kda, matching `configuration_bailing_moe_v3_3.py:195-225`) or a `layers`-element array
    /// of exact integer `0` (SparseMla) / `1` (Kda) switches. Rejects floats, bools, `0`, negatives, wrong lengths,
    /// and degenerate all-KDA or all-MLA layouts.
    fn attention_layout(&self, key: &str, layers: usize) -> Result<Vec<Ling33Attention>> {
        let found = self.get(key)?;
        let attention: Vec<Ling33Attention> = if let Some(group) = found.as_u64() {
            ensure!(group > 0, "Ling-3.3-flash {}{key} must be a positive integer, found {group}", self.0);
            let group = usize::try_from(group)
                .with_context(|| format!("Ling-3.3-flash {}{key} overflows usize: {group}", self.0))?;
            (0..layers)
                .map(|layer| {
                    if (layer + 1) % group == 0 || layer + 1 == layers {
                        Ling33Attention::SparseMla
                    } else {
                        Ling33Attention::Kda
                    }
                })
                .collect()
        } else if let Some(entries) = found.as_array() {
            ensure!(
                entries.len() == layers,
                "Ling-3.3-flash {}{key} has {} entries for {layers} layers",
                self.0,
                entries.len()
            );
            entries
                .iter()
                .map(|entry| match entry.as_u64() {
                    Some(1) => Ok(Ling33Attention::Kda),
                    Some(0) => Ok(Ling33Attention::SparseMla),
                    _ => anyhow::bail!(
                        "Ling-3.3-flash {}{key} must contain integer 0 or 1 entries, found {entry}",
                        self.0
                    ),
                })
                .collect::<Result<_>>()?
        } else {
            anyhow::bail!(
                "Ling-3.3-flash {}{key} must be a positive integer or a {layers}-element 0/1 integer array, found {found}",
                self.0
            );
        };
        ensure!(
            attention.contains(&Ling33Attention::Kda) && attention.contains(&Ling33Attention::SparseMla),
            "Ling-3.3-flash {}{key} must include both KDA and SparseMla layers",
            self.0
        );
        Ok(attention)
    }
}

impl Ling33Config {
    /// Whether `config` is Ling-3.3-flash (any package of it), and not Ling-3.2-flash or the drafter.
    pub fn detect(config: &Value) -> bool { ling_model(config) == Some(LingModel::Flash33) }

    pub fn from_hf(config: &Value) -> Result<Self> {
        ensure!(Self::detect(config), "not a Ling-3.3-flash config: that has model_type {MODEL_TYPE}, \
            text_config.index_compress_ratio above 1 and no dspark_config");
        Fields("", config).require(json!({
            "architectures": ["BailingMoeV3VLForConditionalGeneration"], "tie_word_embeddings": false,
            "image_token_id": 157157, "video_token_id": 156909, "vision_start_token_id": 157158,
            "vision_end_token_id": 157159, "video_start_token_id": 157160, "video_end_token_id": 157161,
        }))?;
        let text = Fields("text_config.", &config["text_config"]);
        text.require(json!({
            "model_type": "bailing_hybrid", "vocab_size": 157184, "hidden_size": 4096, "num_hidden_layers": 72,
            "hidden_act": "silu", "rms_norm_eps": 1e-6, "use_bias": false, "use_qkv_bias": false,
            "tie_word_embeddings": false, "eos_token_id": 156895, "pad_token_id": 156892,
            "num_nextn_predict_layers": 0, "use_attention_residual": false,
        }))?;
        // Feed-forward layers and the router.
        text.require(json!({
            "first_k_dense_replace": 4, "intermediate_size": 10240, "moe_intermediate_size": 1280,
            "moe_shared_expert_intermediate_size": 1280, "num_shared_experts": 1, "num_experts": 512,
            "num_experts_per_tok": 8, "n_group": 8, "topk_group": 4, "norm_topk_prob": true,
            "routed_scaling_factor": 2.5, "score_function": "sigmoid", "topk_method": "noaux_tc",
            "router_dtype": "fp32", "moe_router_enable_expert_bias": true, "use_latent_moe": false,
            "use_power_adaptive_activation": false,
        }))?;
        // KDA, then the MLA with its RoPE and indexer.
        text.require(json!({
            "num_attention_heads": 64, "num_key_value_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4,
            "group_norm_size": 1, "linear_silu": true, "no_kda_lora": true, "kda_safe_gate": true, "kda_lower_bound": -5,
        }))?;
        text.require(json!({
            "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_head_dim": 192, "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64, "v_head_dim": 128, "use_qk_norm": true, "use_mla_nope": false,
            "gated_attention_proj_granularity_type": "head_wise", "rope_theta": 20_000_000, "rope_scaling": null,
            "rope_interleave": true, "mrope_section": [8, 12, 12], "use_interleaved_frame_timestamp": true,
            "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048, "index_compress_ratio": 4,
            "index_weighted_pooling": true, "index_k_norm_type": "LayerNorm", "index_k_norm_eps": 1e-6,
            "indexer_rope_interleave": true,
        }))?;
        Fields("vision_config.", &config["vision_config"]).require(json!({
            "model_type": "qwen3_moe_vit", "depth": 27, "hidden_size": 1152, "hidden_act": "gelu_pytorch_tanh",
            "intermediate_size": 4304, "num_heads": 16, "in_channels": 3, "patch_size": 16, "spatial_merge_size": 2,
            "temporal_patch_size": 2, "out_hidden_size": 4608, "num_position_embeddings": 2304,
            "disable_merger_proj": true, "deepstack_visual_indexes": [],
        }))?;

        let layers = text.read("num_hidden_layers")?;
        let max_position: usize = text.read("max_position_embeddings")?;
        ensure!(max_position > 0, "Ling-3.3-flash text_config.max_position_embeddings must be positive, found {max_position}");
        let attention = text.attention_layout("layer_group_size", layers)?;
        let first_dense = text.read("first_k_dense_replace")?;
        let [routed_limits, shared_limits] = ["expert_swiglu_limit_list", "share_expert_swiglu_limit_list"].map(|key| {
            let list = text.switches(key, layers, 10.0)?;
            ensure!(list[..first_dense].iter().all(|&limit| limit == 0.0), "Ling-3.3-flash text_config.{key} clamps a dense layer");
            Ok(list)
        });
        Ok(Self {
            hidden: text.read("hidden_size")?,
            vocab: text.read("vocab_size")?,
            layers,
            max_position,
            attention,
            first_dense,
            dense_intermediate: text.read("intermediate_size")?,
            experts: text.read("num_experts")?,
            topk: text.read("num_experts_per_tok")?,
            moe_intermediate: text.read("moe_intermediate_size")?,
            shared_intermediate: text.read("moe_shared_expert_intermediate_size")?,
            n_group: text.read("n_group")?,
            topk_group: text.read("topk_group")?,
            routed_scaling: text.read("routed_scaling_factor")?,
            heads: text.read("num_attention_heads")?,
            kda_head_dim: text.read("head_dim")?,
            conv_kernel: text.read("short_conv_kernel_size")?,
            kda_lower_bound: text.read("kda_lower_bound")?,
            q_lora_rank: text.read("q_lora_rank")?,
            kv_lora_rank: text.read("kv_lora_rank")?,
            qk_nope_dim: text.read("qk_nope_head_dim")?,
            qk_rope_dim: text.read("qk_rope_head_dim")?,
            v_head_dim: text.read("v_head_dim")?,
            index_heads: text.read("index_n_heads")?,
            index_head_dim: text.read("index_head_dim")?,
            index_topk: text.read("index_topk")?,
            index_ratio: text.read("index_compress_ratio")?,
            index_norm_eps: text.read("index_k_norm_eps")?,
            rope_theta: text.read("rope_theta")?,
            mrope_section: text.read("mrope_section")?,
            rms_norm_eps: text.read("rms_norm_eps")?,
            routed_limits: routed_limits?,
            shared_limits: shared_limits?,
        })
    }

    /// Width of the q, k, v, f and g projections of KDA.
    pub fn kda_width(&self) -> usize { self.heads * self.kda_head_dim }

    /// The layers with this kind of attention, in order.
    pub fn layers_with(&self, kind: Ling33Attention) -> Vec<usize> {
        (0..self.layers).filter(|&layer| self.attention[layer] == kind).collect()
    }

    pub fn kda_layers(&self) -> Vec<usize> { self.layers_with(Ling33Attention::Kda) }
    pub fn mla_layers(&self) -> Vec<usize> { self.layers_with(Ling33Attention::SparseMla) }
    pub fn routed_layers(&self) -> Vec<usize> { (self.first_dense..self.layers).collect() }

    pub fn is_moe(&self, layer: usize) -> bool { (self.first_dense..self.layers).contains(&layer) }

    /// Query head dimension of sparse MLA (`qk_nope_dim + qk_rope_dim`).
    pub fn qk_head_dim(&self) -> usize { self.qk_nope_dim + self.qk_rope_dim }

    /// Latent + RoPE width of sparse MLA (`kv_lora_rank + qk_rope_dim`).
    pub fn mla_latent_dim(&self) -> usize { self.kv_lora_rank + self.qk_rope_dim }

    /// The blocks an indexer selects.
    pub fn index_blocks(&self) -> usize { self.index_topk / self.index_ratio }

    /// The routed experts of `layer`, `None` for a dense layer.
    pub fn geometry(&self, layer: usize) -> Option<ExpertGeometry> {
        self.is_moe(layer).then(|| if self.routed_limits[layer] == 0.0 { ExpertGeometry::LING33_UNCLAMPED }
            else { ExpertGeometry::LING33_CLAMP10 })
    }

    /// The arithmetic of `layer`'s routed experts, or of its shared expert or dense MLP (`shared`), as in Ling-3.2-flash.
    pub fn activation(&self, layer: usize, shared: bool) -> Option<FfnActivation> {
        if !shared { return self.geometry(layer).map(|geometry| geometry.activation()); }
        self.shared_limits.get(layer).map(|&limit| if limit == 0.0 { FfnActivation::SiluBf16Product { limit: None } }
            else { FfnActivation::SiluPostClampFp32Product { limit: limit as f32 } })
    }
}

#[cfg(test)]
mod tests {
    use super::{super::testing::{fixture, official_config}, *};

    #[test]
    fn reads_the_official_config() {
        let cfg = Ling33Config::from_hf(&official_config()).unwrap();
        assert_eq!(cfg.layers_with(Ling33Attention::SparseMla), (7..72).step_by(8).collect::<Vec<_>>());
        assert_eq!(cfg.layers_with(Ling33Attention::Kda).len(), 63);
        assert_eq!((cfg.max_position, cfg.rope_theta, cfg.kda_width(), cfg.index_blocks()), (1 << 20, 2e7, 8192, 512));
        assert_eq!((cfg.geometry(3), cfg.geometry(72)), (None, None));
        for layer in 4..72 {
            let geometry = cfg.geometry(layer).unwrap();
            assert_eq!(geometry, if layer < 64 { ExpertGeometry::LING33_UNCLAMPED } else { ExpertGeometry::LING33_CLAMP10 });
            assert_eq!([geometry.hidden, geometry.experts, geometry.topk, geometry.intermediate, geometry.layers],
                [cfg.hidden, cfg.experts, cfg.topk, cfg.moe_intermediate, cfg.layers].map(|n| n as u32));
        }
        // Scalar integer layer_group_size = 8 expands identically to the official 72-element array.
        let mut scalar = official_config();
        *scalar.pointer_mut("/text_config/layer_group_size").unwrap() = json!(8);
        assert_eq!(Ling33Config::from_hf(&scalar).unwrap(), cfg);
        // Feed-forward activation schedule: layers 0..4 dense, 4..64 unclamped, 64..72 post-clamp 10.
        for layer in 0..73 {
            let expected_routed = match layer {
                4..64 => Some(FfnActivation::SiluFp32Once),
                64..72 => Some(FfnActivation::SiluPostClampFp32Product { limit: 10.0 }),
                _ => None,
            };
            let expected_shared = match layer {
                0..64 => Some(FfnActivation::SiluBf16Product { limit: None }),
                64..72 => Some(FfnActivation::SiluPostClampFp32Product { limit: 10.0 }),
                _ => None,
            };
            assert_eq!(cfg.activation(layer, false), expected_routed, "routed layer {layer}");
            assert_eq!(cfg.activation(layer, true), expected_shared, "shared layer {layer}");
        }
    }

    #[test]
    fn refuses_every_other_value_by_name() {
        let refused = |path: &str, value: Value| {
            let mut config = official_config();
            *config.pointer_mut(path).unwrap() = value.clone();
            let error = format!("{:#}", Ling33Config::from_hf(&config).unwrap_err());
            assert!(error.contains(path.trim_start_matches('/').replace('/', ".").as_str()), "{path} = {value}: {error}");
        };
        for (path, value) in [
            ("/image_token_id", json!(1)),
            ("/vision_config/depth", json!(28)),
            ("/text_config/rope_theta", json!(6_000_000)),
            ("/text_config/rope_scaling", json!({"type": "yarn"})),
            ("/text_config/index_compress_ratio", json!(8)),
            ("/text_config/num_nextn_predict_layers", json!(1)),
            ("/text_config/max_position_embeddings", json!("1M")),
            ("/text_config/max_position_embeddings", json!(0)),
            ("/text_config/layer_group_size", json!(0)),
            ("/text_config/layer_group_size", json!(-8)),
            ("/text_config/layer_group_size", json!(8.0)),
            ("/text_config/layer_group_size", json!(true)),
            ("/text_config/layer_group_size", json!([1, 0])),
            ("/text_config/layer_group_size", json!(vec![2; 72])),
            ("/text_config/layer_group_size", json!(vec![1; 72])),
            ("/text_config/layer_group_size", json!(vec![0; 72])),
            ("/text_config/layer_group_size", json!(vec![1.0; 72])),
            ("/text_config/expert_swiglu_limit_list", json!(vec![10; 72])),
            ("/text_config/share_expert_swiglu_limit_list", json!(vec![7; 72])),
        ] {
            refused(path, value);
        }
        let mut config = official_config();
        config["text_config"].as_object_mut().unwrap().remove("index_topk");
        assert_eq!(Ling33Config::from_hf(&config).unwrap_err().to_string(), "Ling-3.3-flash config lacks text_config.index_topk");
        for other in ["Ling-3.2-flash (", "Ling-3.3-flash-dspark"] {
            assert!(Ling33Config::from_hf(&fixture(other)).unwrap_err().to_string().starts_with("not a Ling-3.3-flash config"));
        }
    }
}
