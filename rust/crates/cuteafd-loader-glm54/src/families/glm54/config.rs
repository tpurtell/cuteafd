//! GLM-5.4 (`glm_loop`) model arguments from the `config.json` of a FITQ 2.0 package, which keeps the official
//! values. The programs are compiled for this one model, so every value they depend on must match; a value that
//! differs is refused by name.
use anyhow::{bail, ensure, Context, Result};
use cuteafd_loader_io::formats::fitq2;
use cuteafd_loader_placement::plan::checkpoint::read_json;
use serde_json::{json, Value};
use std::path::Path;

/// Byte-exact config of zai-org/GLM-5.4-BF16 at a546af7b, hashed by the media reference.
pub const BF16_CONFIG: &[u8] = include_bytes!("a546af7b-config.json");
pub const ARCHITECTURE: &str = "GlmLoopForConditionalGeneration";
pub const MODEL_TYPE: &str = "glm_loop";

/// The looped region: `prelude` layers once, `layers` layers `cycles` times, `coda` layers once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopConfig {
    pub prelude: usize,
    pub layers: usize,
    pub cycles: usize,
    pub coda: usize,
    /// Positions of its own keys and values that a layer sees from the second cycle on, the current one included.
    /// This is the attention window, not a buffer size: a buffer also needs room for uncommitted rows.
    pub window: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaTokens {
    pub image: u32,
    pub image_start: u32,
    pub image_end: u32,
    pub video: u32,
    pub video_start: u32,
    pub video_end: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GlmLoopVisionConfig {
    pub depth: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub in_channels: usize,
    pub image_size: usize,
    pub patch: usize,
    pub temporal_patch: usize,
    pub spatial_merge: usize,
    pub out_hidden: usize,
    pub projection_intermediate: usize,
    pub rms_norm_eps: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GlmLoopConfig {
    pub vocab_size: usize,
    pub hidden: usize,
    /// Physical layers, without the built-in drafter.
    pub layers: usize,
    pub heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub index_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    /// By physical layer: whether it has an indexer of its own.
    pub indexer: Vec<bool>,
    /// Physical layers `0..first_moe_layer` have a dense MLP.
    pub first_moe_layer: usize,
    pub dense_intermediate: usize,
    pub experts: usize,
    pub topk: usize,
    pub moe_intermediate: usize,
    pub shared_experts: usize,
    pub routed_scale: f64,
    pub rope_theta: f64,
    /// RoPE pairs per axis: time, height, width. `cuteafd_loader_io::media::rope::mrope_axes` makes the axis
    /// table of it (#1208), for the attention and the indexer alike.
    pub mrope_section: [usize; 3],
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,
    pub loops: LoopConfig,
    /// Built-in draft layers, stored as the layers after the physical ones.
    pub mtp_layers: usize,
    pub eos_tokens: Vec<u32>,
    pub pad_token: u32,
    pub media: MediaTokens,
    pub vision: GlmLoopVisionConfig,
    /// The latent records this launch stores (`MLA_KV_CACHE`): a launch choice, not checkpoint metadata.
    /// [`Self::from_hf`] reads FP8, the shipping record.
    pub kv_cache: cuteafd_core::MlaKvLayout,
}

/// One object of `config.json`, with its path for messages.
struct Fields<'a>(&'static str, &'a Value);

impl Fields<'_> {
    fn get(&self, key: &str) -> Result<&Value> {
        self.1.get(key).filter(|v| !v.is_null()).with_context(|| format!("GLM-5.4 config lacks {}{key}", self.0))
    }

    fn require(&self, key: &str, expected: Value) -> Result<()> {
        let found = self.get(key)?;
        // 8000000 and 8000000.0 are the same number.
        let same = match (found.as_f64(), expected.as_f64()) {
            (Some(a), Some(b)) => a == b,
            _ => *found == expected,
        };
        ensure!(same, "GLM-5.4 needs {}{key} = {expected}, found {found}", self.0);
        Ok(())
    }

    /// A key the official config leaves out: absent, or the value the reference assumes.
    fn default(&self, key: &str, expected: Value) -> Result<()> {
        if self.1.get(key).is_none_or(Value::is_null) { Ok(()) } else { self.require(key, expected) }
    }

    fn list(&self, key: &str, len: usize, expected: impl Fn(usize) -> &'static str) -> Result<()> {
        let list = self.get(key)?.as_array().with_context(|| format!("GLM-5.4 {}{key} must be a list", self.0))?;
        ensure!(list.len() == len, "GLM-5.4 {}{key} has {} entries for {len} layers", self.0, list.len());
        for (i, found) in list.iter().enumerate() {
            ensure!(found == expected(i), "GLM-5.4 needs {}{key}[{i}] = {:?}, found {found}", self.0, expected(i));
        }
        Ok(())
    }

    fn usize(&self, key: &str) -> Result<usize> {
        Ok(self.get(key)?.as_u64().with_context(|| format!("GLM-5.4 {}{key} must be a whole number", self.0))?
            .try_into()?)
    }

    fn token(&self, key: &str, vocab: usize) -> Result<u32> {
        self.check_token(key, self.get(key)?, vocab)
    }

    fn check_token(&self, key: &str, id: &Value, vocab: usize) -> Result<u32> {
        id.as_u64().filter(|&id| id < vocab as u64).and_then(|id| u32::try_from(id).ok())
            .with_context(|| format!("GLM-5.4 {}{key} = {id} is not one of the {vocab} tokens", self.0))
    }

    fn f64(&self, key: &str) -> Result<f64> {
        self.get(key)?.as_f64().with_context(|| format!("GLM-5.4 {}{key} must be a number", self.0))
    }
}

impl GlmLoopConfig {
    pub fn read(snapshot: &Path) -> Result<Self> {
        Self::from_hf(&read_json(&snapshot.join("config.json"))?)
    }

    pub fn from_hf(config: &Value) -> Result<Self> {
        let root = Fields("", config);
        root.require("model_type", json!(MODEL_TYPE))?;
        check_format(config)?;
        root.require("architectures", json!([ARCHITECTURE]))?;
        root.require("tie_word_embeddings", json!(false))?;
        let text = Fields("text_config.", root.get("text_config")?);
        for (key, expected) in [
            ("model_type", json!("glm_loop_text")),
            ("vocab_size", json!(154_880)),
            ("hidden_size", json!(6144)),
            ("num_hidden_layers", json!(78)),
            ("num_attention_heads", json!(64)),
            ("num_key_value_heads", json!(64)),
            ("attention_bias", json!(false)),
            ("hidden_act", json!("silu")),
            ("q_lora_rank", json!(2048)),
            ("kv_lora_rank", json!(512)),
            ("qk_head_dim", json!(256)),
            ("qk_nope_head_dim", json!(192)),
            ("qk_rope_head_dim", json!(64)),
            ("v_head_dim", json!(256)),
            ("rms_norm_eps", json!(1e-5)),
            ("tie_word_embeddings", json!(false)),
            ("rope_interleave", json!(true)),
            ("indexer_rope_interleave", json!(true)),
            ("index_n_heads", json!(32)),
            ("index_head_dim", json!(128)),
            ("index_topk", json!(2048)),
            ("first_k_dense_replace", json!(3)),
            ("intermediate_size", json!(12288)),
            ("moe_intermediate_size", json!(2048)),
            ("n_routed_experts", json!(256)),
            ("num_experts_per_tok", json!(8)),
            ("n_shared_experts", json!(1)),
            ("n_group", json!(1)),
            ("topk_group", json!(1)),
            ("norm_topk_prob", json!(true)),
            ("scoring_func", json!("sigmoid")),
            ("topk_method", json!("noaux_tc")),
            ("moe_router_dtype", json!("float32")),
            ("routed_scaling_factor", json!(2.5)),
            ("loop_prelude_layers", json!(26)),
            ("loop_layers", json!(28)),
            ("loop_cycles", json!(2)),
            ("loop_coda_layers", json!(24)),
            ("loop_swa_window", json!(128)),
            ("num_nextn_predict_layers", json!(1)),
            ("index_share_for_mtp_iteration", json!(true)),
        ] {
            text.require(key, expected)?;
        }
        text.default("position_embedding_type", json!("mrope-interleave"))?;
        let layers = text.usize("num_hidden_layers")?;
        let first_moe_layer = text.usize("first_k_dense_replace")?;
        let has_indexer = |layer: usize| layer < 3 || layer % 4 == 2;
        text.list("indexer_types", layers, |i| if has_indexer(i) { "full" } else { "shared" })?;
        text.list("layer_types", layers, |_| "indexed_attention")?;
        text.list("mlp_layer_types", layers, |i| if i < first_moe_layer { "dense" } else { "sparse" })?;
        let rope = Fields("text_config.rope_parameters.", text.get("rope_parameters")?);
        for (key, expected) in [
            ("rope_type", json!("default")),
            ("rope_theta", json!(8_000_000)),
            ("partial_rotary_factor", json!(1.0)),
            ("mrope_section", json!([8, 12, 12])),
        ] {
            rope.require(key, expected)?;
        }
        let vocab = text.usize("vocab_size")?;
        let eos_tokens = text.get("eos_token_id")?.as_array().context("GLM-5.4 text_config.eos_token_id must be a list")?
            .iter().map(|id| text.check_token("eos_token_id", id, vocab)).collect::<Result<Vec<_>>>()?;
        ensure!(!eos_tokens.is_empty(), "GLM-5.4 text_config.eos_token_id is empty");
        Ok(Self {
            vocab_size: vocab,
            hidden: text.usize("hidden_size")?,
            layers,
            heads: text.usize("num_attention_heads")?,
            q_lora_rank: text.usize("q_lora_rank")?,
            kv_lora_rank: text.usize("kv_lora_rank")?,
            qk_nope_head_dim: text.usize("qk_nope_head_dim")?,
            qk_rope_head_dim: text.usize("qk_rope_head_dim")?,
            v_head_dim: text.usize("v_head_dim")?,
            index_heads: text.usize("index_n_heads")?,
            index_head_dim: text.usize("index_head_dim")?,
            index_topk: text.usize("index_topk")?,
            indexer: (0..layers).map(has_indexer).collect(),
            first_moe_layer,
            dense_intermediate: text.usize("intermediate_size")?,
            experts: text.usize("n_routed_experts")?,
            topk: text.usize("num_experts_per_tok")?,
            moe_intermediate: text.usize("moe_intermediate_size")?,
            shared_experts: text.usize("n_shared_experts")?,
            routed_scale: text.f64("routed_scaling_factor")?,
            rope_theta: rope.f64("rope_theta")?,
            mrope_section: serde_json::from_value(rope.get("mrope_section")?.clone())?,
            rms_norm_eps: text.f64("rms_norm_eps")?,
            max_position_embeddings: text.usize("max_position_embeddings")?,
            loops: LoopConfig {
                prelude: text.usize("loop_prelude_layers")?,
                layers: text.usize("loop_layers")?,
                cycles: text.usize("loop_cycles")?,
                coda: text.usize("loop_coda_layers")?,
                window: text.usize("loop_swa_window")?,
            },
            mtp_layers: text.usize("num_nextn_predict_layers")?,
            eos_tokens,
            pad_token: text.token("pad_token_id", vocab)?,
            media: MediaTokens {
                image: root.token("image_token_id", vocab)?,
                image_start: root.token("image_start_token_id", vocab)?,
                image_end: root.token("image_end_token_id", vocab)?,
                video: root.token("video_token_id", vocab)?,
                video_start: root.token("video_start_token_id", vocab)?,
                video_end: root.token("video_end_token_id", vocab)?,
            },
            vision: GlmLoopVisionConfig::from_hf(root.get("vision_config")?)?,
            kv_cache: cuteafd_core::MlaKvLayout::Fp8,
        })
    }

    /// This configuration storing `kv_cache` latent records (the launch's `MLA_KV_CACHE`).
    pub fn with_kv_cache(mut self, kv_cache: cuteafd_core::MlaKvLayout) -> Self {
        self.kv_cache = kv_cache;
        self
    }

    /// Bytes of one latent record. Every layer stores the same record, in both kinds of bank.
    pub fn record_bytes(&self) -> usize {
        self.kv_cache.record_bytes_for(self.kv_lora_rank, self.qk_rope_head_dim)
    }

    /// Bytes of one 64-row page of latent records. A BMS page has block headers besides its records.
    pub fn page_bytes(&self) -> usize {
        let rows = cuteafd_core::KV_BMS_SEAL_ROWS;
        self.kv_cache.bms_page(self.qk_rope_head_dim, rows).map_or(rows * self.record_bytes(), |page| page.stride())
    }

    pub fn is_moe(&self, physical: usize) -> bool {
        physical >= self.first_moe_layer
    }

    /// Softmax scale of the attention.
    pub fn softmax_scale(&self) -> f64 {
        ((self.qk_nope_head_dim + self.qk_rope_head_dim) as f64).powf(-0.5)
    }
}

impl GlmLoopVisionConfig {
    fn from_hf(config: &Value) -> Result<Self> {
        let v = Fields("vision_config.", config);
        for (key, expected) in [
            ("model_type", json!("glm_loop_vision")),
            ("depth", json!(24)),
            ("hidden_size", json!(1024)),
            ("num_heads", json!(16)),
            ("intermediate_size", json!(4096)),
            ("in_channels", json!(3)),
            ("image_size", json!(448)),
            ("patch_size", json!(14)),
            ("temporal_patch_size", json!(2)),
            ("spatial_merge_size", json!(2)),
            ("out_hidden_size", json!(6144)),
            ("projection_intermediate_size", json!(10240)),
            ("rms_norm_eps", json!(1e-5)),
            ("attention_bias", json!(true)),
            ("hidden_act", json!("silu")),
        ] {
            v.require(key, expected)?;
        }
        // The reference treats a limit of zero or less as none.
        ensure!(config.get("swiglu_limit").is_none_or(|limit| limit.is_null() || limit.as_f64().is_some_and(|x| x <= 0.0)),
            "GLM-5.4 needs vision_config.swiglu_limit = none, found {}", config["swiglu_limit"]);
        Ok(Self {
            depth: v.usize("depth")?,
            hidden: v.usize("hidden_size")?,
            heads: v.usize("num_heads")?,
            intermediate: v.usize("intermediate_size")?,
            in_channels: v.usize("in_channels")?,
            image_size: v.usize("image_size")?,
            patch: v.usize("patch_size")?,
            temporal_patch: v.usize("temporal_patch_size")?,
            spatial_merge: v.usize("spatial_merge_size")?,
            out_hidden: v.usize("out_hidden_size")?,
            projection_intermediate: v.usize("projection_intermediate_size")?,
            rms_norm_eps: v.f64("rms_norm_eps")?,
        })
    }
}

/// Only FITQ 2.0 packages have programs. The official checkpoints are refused by their format.
fn check_format(config: &Value) -> Result<()> {
    if fitq2::detected(config) { return fitq2::check_config(config); }
    let format = match config.pointer("/quantization_config/quant_method") {
        Some(Value::String(method)) if method == "mxfp8" => "in the official 8-bit format (MXFP8)".to_owned(),
        Some(method) => format!("in the format {method}"),
        None => "the unquantized 16-bit original (BF16)".to_owned(),
    };
    bail!("this GLM-5.4 checkpoint is {format}; CuteAFD runs GLM-5.4 from a FITQ 2.0 package only")
}
