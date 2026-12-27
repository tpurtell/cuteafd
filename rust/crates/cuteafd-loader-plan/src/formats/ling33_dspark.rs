//! Checkpoint-native geometry, separate weight-arena accounting, SWA-2048 MLA KV ring
//! admission, and byte-exact prefix-cache snapshot layout for the official
//! `inclusionAI/Ling-3.3-flash-dspark` (`LingV3ForCausalLMDSparkMLA`) drafter.
//!
//! Pinned against SGLang `607ec2575359ded10e44387b74d92d24b9368f5f`
//! (`dspark_config.py:320-348`, `models/ling_v3_dspark.py:73-185,375-389`,
//! `models/bailing_moe_v3.py:945-1062,1845-1857`) and the official checkpoint
//! `209b980dcb8f20f130dabf04f279fdb4ecfe6f0c` (1,204 tensors, `12,857,202,690` bytes /
//! `11.974203 GiB` BF16 + F32 router bias).
//!
//! Uses shared [`MlaDraftCacheLayout`] / [`MlaDraftCacheState`], [`WeightArenaLayout`],
//! [`MlaKvLayout`], and [`cuteafd_core::prefix::mark_slots_with_host`] verbatim with zero
//! `"other"` ledger scope and zero weight expansion.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::memory_layout::{Basis, Category, MemoryKind};
use cuteafd_core::{DType, MlaKvLayout, TapSite};
use cuteafd_loader_io::{read_json_file, read_safetensors_metadata, SafetensorsTensorMetadata};
use cuteafd_loader_placement::plan::checkpoint::header_policy::{ling_model, LingModel};
use cuteafd_loader_placement::placement::{Demand, ResidentWeights};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use serde_json::{json, Value};

use super::block_dspark::{DsparkRope, DsparkRotaryPlan};
use super::dflash::{MlaDraftCacheLayout, MlaDraftCacheState, MlaDraftRuntimeLayout};

/// Pinned checkpoint constants for `inclusionAI/Ling-3.3-flash-dspark`.
pub const LING33_DSPARK_ARCH: &str = "LingV3ForCausalLMDSparkMLA";
pub const LING33_DSPARK_BUNDLE_FORMAT: &str = "namespaced_safetensors";
pub const LING33_DSPARK_BUNDLE_VERSION: u64 = 1;
pub const LING33_DSPARK_PREFIX: &str = "dspark.";
pub const LING33_DSPARK_TENSOR_COUNT: usize = 1204;
pub const LING33_DSPARK_CHECKPOINT_BYTES: usize = 12_857_202_690;
pub const LING33_DSPARK_PAGE_ROWS: usize = 64;
pub const LING33_DSPARK_WINDOW: usize = 2048;
pub const LING33_DSPARK_BLOCK_SIZE: usize = 5;
pub const LING33_DSPARK_MASK_TOKEN_ID: u32 = 156_894;
pub const LING33_DSPARK_TARGET_TAPS: [usize; 3] = [55, 63, 71];
pub const LING33_DSPARK_MARK_HEADER_BYTES: usize = 16;
/// Maximum context rows appended to the 2,112-row SWA-2048 ring in one GPU launch.
/// Matches [`MlaDraftRuntimeLayout::TAP_ROWS`] (`2,048`) so no launch wraps onto the same slot twice.
pub const LING33_DSPARK_TAP_ROWS: usize = MlaDraftRuntimeLayout::TAP_ROWS;

/// Keep the source of each overlaid value for configuration errors.
enum Fields<'a> {
    Root(&'a Value),
    Draft { text: &'a Value, dspark: &'a Value },
}

impl Fields<'_> {
    fn source(&self, key: &str) -> (&'static str, &Value) {
        match self {
            Self::Root(root) => ("", root),
            Self::Draft { dspark, .. } if dspark.get(key).is_some() => ("dspark_config.", dspark),
            Self::Draft { text, .. } => ("text_config.", text),
        }
    }

    fn get(&self, key: &str) -> Result<&Value> {
        let (prefix, object) = self.source(key);
        object.get(key).with_context(|| format!("Ling-3.3-flash-dspark config lacks {prefix}{key}"))
    }

    fn require(&self, expected: Value) -> Result<()> {
        for (key, expected) in expected.as_object().unwrap() {
            let found = self.get(key)?;
            let same = found == expected || found.as_f64().is_some_and(|n| Some(n) == expected.as_f64());
            ensure!(same, "Ling-3.3-flash-dspark needs {}{key} = {expected}, found {found}", self.source(key).0);
        }
        Ok(())
    }

    fn require_absent_or(&self, key: &str, expected: Value) -> Result<()> {
        if let Some(found) = self.source(key).1.get(key).filter(|v| !v.is_null()) {
            let same = found == &expected || found.as_f64().is_some_and(|n| Some(n) == expected.as_f64());
            ensure!(same, "Ling-3.3-flash-dspark needs {}{key} = {expected} (or omitted), found {found}", self.source(key).0);
        }
        Ok(())
    }

    fn read<T: serde::de::DeserializeOwned>(&self, key: &str) -> Result<T> {
        serde_json::from_value(self.get(key)?.clone())
            .with_context(|| format!("Ling-3.3-flash-dspark {}{key}", self.source(key).0))
    }
}

/// Validated `dspark_config` overlaid onto `text_config` (`dspark_config.py:320-348`).
#[derive(Debug, Clone, PartialEq)]
pub struct Ling33DsparkConfig {
    pub layers: usize,
    pub num_target_layers: usize,
    /// Zero-based post-residual pre-final-norm CSA layer indices in concatenation order.
    pub taps: Vec<usize>,
    pub hidden: usize,
    pub heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub swa_window_size: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub num_shared_experts: usize,
    pub shared_expert_intermediate_size: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f32,
    pub swiglu_clamped: bool,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub mrope_section: [usize; 3],
    pub markov_rank: usize,
    pub confidence_head_with_markov: bool,
    pub confidence_head_pre_norm: bool,
}

impl Ling33DsparkConfig {
    /// Centralized drafter detection via [`ling_model`] (never duplicated locally).
    pub fn detect(config: &Value) -> bool { ling_model(config) == Some(LingModel::Drafter33) }

    pub fn read(snapshot: &Path) -> Result<Self> {
        let raw: Value = read_json_file(&snapshot.join("config.json"))
            .with_context(|| format!("read {}/config.json", snapshot.display()))?;
        Self::from_hf(&raw)
    }

    pub fn from_hf(root: &Value) -> Result<Self> {
        ensure!(Self::detect(root), "not a Ling-3.3-flash-dspark config: expected bailing_moe_v3_vl with dspark_config");
        Fields::Root(root).require(json!({
            "dspark_bundle_format": LING33_DSPARK_BUNDLE_FORMAT,
            "dspark_bundle_version": LING33_DSPARK_BUNDLE_VERSION,
            "tie_word_embeddings": false,
        }))?;
        let text = root.get("text_config").filter(|v| v.is_object())
            .context("Ling-3.3-flash-dspark config lacks text_config object")?;
        let dspark = root.get("dspark_config").filter(|v| v.is_object())
            .context("Ling-3.3-flash-dspark config lacks dspark_config object")?;

        // Overlay dspark_config onto text_config (SGLang dspark_config.py:320-348).
        let f = Fields::Draft { text, dspark };

        f.require(json!({
            "architectures": [LING33_DSPARK_ARCH], "attention_type": "mla",
            "layer_group_size": 1, "first_k_dense_replace": 0, "num_nextn_predict_layers": 0,
            "num_hidden_layers": 3, "num_target_layers": 72, "target_layer_ids": LING33_DSPARK_TARGET_TAPS,
            "hidden_size": 4096, "vocab_size": 157_184, "hidden_act": "silu", "rms_norm_eps": 1e-6,
            "use_bias": false, "use_qkv_bias": false, "tie_word_embeddings": false, "use_attention_residual": false,
        }))?;
        f.require(json!({
            "num_attention_heads": 64, "num_key_value_heads": 64, "q_lora_rank": 1536, "kv_lora_rank": 512,
            "qk_head_dim": 192, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
            "use_qk_norm": true, "use_mla_nope": false, "gated_attention_proj_granularity_type": "head_wise",
            "swa_window_size": LING33_DSPARK_WINDOW, "rope_theta": 20_000_000, "rope_interleave": true,
            "mrope_section": [8, 12, 12], "use_interleaved_frame_timestamp": true,
        }))?;
        f.require(json!({
            "num_experts": 128, "num_experts_per_tok": 4, "moe_intermediate_size": 1280,
            "num_shared_experts": 1, "moe_shared_expert_intermediate_size": 1280,
            "n_group": 8, "topk_group": 4, "norm_topk_prob": true, "routed_scaling_factor": 2.5,
            "score_function": "sigmoid", "topk_method": "noaux_tc", "router_dtype": "fp32",
            "moe_router_enable_expert_bias": true, "use_latent_moe": false, "use_power_adaptive_activation": false,
            "block_size": LING33_DSPARK_BLOCK_SIZE, "mask_token_id": LING33_DSPARK_MASK_TOKEN_ID,
            "markov_rank": 256, "markov_head_type": "vanilla",
            "confidence_head_with_markov": true, "confidence_head_pre_norm": true,
        }))?;
        f.require_absent_or("rope_scaling", Value::Null)?;
        f.require_absent_or("quantization_config", Value::Null)?;
        f.require_absent_or("sample_from_anchor", json!(true))?;

        let layers: usize = f.read("num_hidden_layers")?;
        let max_position_embeddings: usize = f.read("max_position_embeddings")?;
        ensure!((1..=1_048_576).contains(&max_position_embeddings),
            "Ling-3.3-flash-dspark {}max_position_embeddings {max_position_embeddings} outside 1..=1048576", f.source("max_position_embeddings").0);
        // Draft L0..layers index both swiglu_limit lists at 0..layers: all must be 0 (unclamped).
        for key in ["expert_swiglu_limit_list", "share_expert_swiglu_limit_list"] {
            let prefix = f.source(key).0;
            let list: Vec<f64> = f.read(key)?;
            ensure!(list.len() >= layers, "Ling-3.3-flash-dspark {prefix}{key} has {} entries for {layers} layers", list.len());
            for (l, &lim) in list.iter().take(layers).enumerate() {
                ensure!(lim == 0.0, "Ling-3.3-flash-dspark {prefix}{key}[{l}] = {lim}; draft kernels are unclamped");
            }
        }

        let cfg = Self {
            layers,
            num_target_layers: f.read("num_target_layers")?,
            taps: f.read("target_layer_ids")?,
            hidden: f.read("hidden_size")?,
            heads: f.read("num_attention_heads")?,
            q_lora_rank: f.read("q_lora_rank")?,
            kv_lora_rank: f.read("kv_lora_rank")?,
            qk_nope_head_dim: f.read("qk_nope_head_dim")?,
            qk_rope_head_dim: f.read("qk_rope_head_dim")?,
            v_head_dim: f.read("v_head_dim")?,
            swa_window_size: f.read("swa_window_size")?,
            block_size: f.read("block_size")?,
            mask_token_id: f.read("mask_token_id")?,
            vocab_size: f.read("vocab_size")?,
            max_position_embeddings,
            num_experts: f.read("num_experts")?,
            num_experts_per_tok: f.read("num_experts_per_tok")?,
            moe_intermediate_size: f.read("moe_intermediate_size")?,
            num_shared_experts: f.read("num_shared_experts")?,
            shared_expert_intermediate_size: f.read("moe_shared_expert_intermediate_size")?,
            n_group: f.read("n_group")?,
            topk_group: f.read("topk_group")?,
            routed_scaling_factor: f.read::<f64>("routed_scaling_factor")? as f32,
            swiglu_clamped: false,
            rms_norm_eps: f.read("rms_norm_eps")?,
            rope_theta: f.read("rope_theta")?,
            mrope_section: f.read("mrope_section")?,
            markov_rank: f.read("markov_rank")?,
            confidence_head_with_markov: true,
            confidence_head_pre_norm: true,
        };
        cfg.rotary_plan()?;
        Ok(cfg)
    }

    pub fn tap_sites(&self) -> Vec<TapSite> { self.taps.iter().copied().map(TapSite::LayerExit).collect() }
    pub fn qk_head_dim(&self) -> usize { self.qk_nope_head_dim + self.qk_rope_head_dim }
    pub fn softmax_scale(&self) -> f32 { (self.qk_head_dim() as f64).sqrt().recip() as f32 }
    /// `sample_from_anchor = true`: all `block_size` (5) rows propose draft tokens.
    pub fn drafts_per_proposal(&self) -> usize { self.block_size }
    /// Target verify batch width per sequence: `1` anchor + `block_size` (`5`) drafts = `6`.
    pub fn verify_tokens_per_proposal(&self) -> usize { self.block_size + 1 }
    /// Page-aligned physical rows per slot per layer: `ceil_64(2048 + 5) = 2112` (33 pages).
    pub fn ring_rows_per_slot(&self) -> usize {
        (self.swa_window_size + self.block_size).div_ceil(LING33_DSPARK_PAGE_ROWS) * LING33_DSPARK_PAGE_ROWS
    }
    pub fn ring_pages_per_slot(&self) -> usize { self.ring_rows_per_slot() / LING33_DSPARK_PAGE_ROWS }
    /// Virtual page-table width for a wrapped SWA-2048 span (`ceil_64(2048 + 5 + 63) = 34`).
    pub fn page_table_width(&self) -> usize {
        (self.swa_window_size + self.block_size + LING33_DSPARK_PAGE_ROWS - 1).div_ceil(LING33_DSPARK_PAGE_ROWS)
    }

    /// Shared SWA-2048 MLA cache admission across all 3 draft layers.
    pub fn cache_layout(&self, slots: usize, context: usize, kv_layout: MlaKvLayout) -> Result<MlaDraftCacheLayout> {
        validate_ling33_dspark_kv_layout(kv_layout)?;
        ensure!(context <= self.max_position_embeddings,
            "Ling-3.3-flash-dspark context {context} exceeds max_position_embeddings {}", self.max_position_embeddings);
        let windows = vec![Some(self.swa_window_size); self.layers];
        MlaDraftCacheLayout::new(&windows, self.block_size, slots, context, kv_layout).map_err(Into::into)
    }

    /// Shared [`MlaDraftCacheState`] for frontiers, block views, and canonical `window_slack`.
    pub fn cache_state(&self, slots: usize, context: usize, kv_layout: MlaKvLayout) -> Result<MlaDraftCacheState> {
        MlaDraftCacheState::new(self.cache_layout(slots, context, kv_layout)?).map_err(Into::into)
    }

    pub fn rotary_plan(&self) -> Result<DsparkRotaryPlan> {
        DsparkRope::Default { rope_theta: self.rope_theta }
            .plan(self.qk_rope_head_dim)
            .context("build Ling-3.3-flash-dspark RoPE plan")
    }

    /// Complete 1,204-tensor checkpoint manifest `(name, dtype, shape)` verified against
    /// `inclusionAI/Ling-3.3-flash-dspark` (`draft_model.safetensors`).
    pub fn checkpoint_tensors(&self) -> Vec<(String, DType, Vec<usize>)> {
        let mut out = Vec::with_capacity(LING33_DSPARK_TENSOR_COUNT);
        let p = |s: &str| format!("{LING33_DSPARK_PREFIX}{s}");
        out.extend([
            (p("target_proj.weight"), DType::Bf16, vec![self.hidden, self.taps.len() * self.hidden]),
            (p("target_norm.weight"), DType::Bf16, vec![self.hidden]),
            (p("final_layernorm.weight"), DType::Bf16, vec![self.hidden]),
            (p("markov_head.markov_w1.weight"), DType::Bf16, vec![self.vocab_size, self.markov_rank]),
            (p("markov_head.markov_w2.weight"), DType::Bf16, vec![self.vocab_size, self.markov_rank]),
            (p("confidence_head.proj.weight"), DType::Bf16, vec![1, self.hidden + self.markov_rank]),
            (p("confidence_head.proj.bias"), DType::Bf16, vec![1]),
        ]);
        for layer in 0..self.layers {
            let l = |s: &str| p(&format!("layers.{layer}.{s}"));
            out.extend([
                (l("input_layernorm.weight"), DType::Bf16, vec![self.hidden]),
                (l("post_attention_layernorm.weight"), DType::Bf16, vec![self.hidden]),
                (l("attention.q_a_proj.weight"), DType::Bf16, vec![self.q_lora_rank, self.hidden]),
                (l("attention.q_a_layernorm.weight"), DType::Bf16, vec![self.q_lora_rank]),
                (l("attention.q_b_proj.weight"), DType::Bf16, vec![self.heads * self.qk_head_dim(), self.q_lora_rank]),
                (l("attention.kv_a_proj_with_mqa.weight"), DType::Bf16, vec![self.kv_lora_rank + self.qk_rope_head_dim, self.hidden]),
                (l("attention.kv_a_layernorm.weight"), DType::Bf16, vec![self.kv_lora_rank]),
                (l("attention.kv_b_proj.weight"), DType::Bf16, vec![self.heads * (self.qk_nope_head_dim + self.v_head_dim), self.kv_lora_rank]),
                (l("attention.g_proj.weight"), DType::Bf16, vec![self.heads, self.hidden]),
                (l("attention.dense.weight"), DType::Bf16, vec![self.hidden, self.heads * self.v_head_dim]),
                (l("mlp.gate.weight"), DType::Bf16, vec![self.num_experts, self.hidden]),
                (l("mlp.gate.expert_bias"), DType::F32, vec![self.num_experts]),
                (l("mlp.shared_experts.gate_proj.weight"), DType::Bf16, vec![self.shared_expert_intermediate_size, self.hidden]),
                (l("mlp.shared_experts.up_proj.weight"), DType::Bf16, vec![self.shared_expert_intermediate_size, self.hidden]),
                (l("mlp.shared_experts.down_proj.weight"), DType::Bf16, vec![self.hidden, self.shared_expert_intermediate_size]),
            ]);
            for e in 0..self.num_experts {
                out.extend([
                    (l(&format!("mlp.experts.{e}.gate_proj.weight")), DType::Bf16, vec![self.moe_intermediate_size, self.hidden]),
                    (l(&format!("mlp.experts.{e}.up_proj.weight")), DType::Bf16, vec![self.moe_intermediate_size, self.hidden]),
                    (l(&format!("mlp.experts.{e}.down_proj.weight")), DType::Bf16, vec![self.hidden, self.moe_intermediate_size]),
                ]);
            }
        }
        out
    }

    /// Exact sum of tensor payload bytes in the checkpoint (`12,857,202,690` B / `11.974203 GiB`).
    pub fn checkpoint_total_bytes(&self) -> usize {
        self.checkpoint_tensors().iter()
            .map(|(_, dtype, shape)| shape.iter().product::<usize>() * dtype_element_bytes(dtype))
            .sum()
    }

    /// Verify every tensor name, dtype, shape, and byte extent in `snapshot` headers fail-closed.
    pub fn validate_checkpoint_headers(&self, snapshot: &Path) -> Result<usize> {
        let mut actual: BTreeMap<String, SafetensorsTensorMetadata> = BTreeMap::new();
        let index_path = snapshot.join("draft_model.safetensors.index.json");
        let single_path = snapshot.join("draft_model.safetensors");
        let shard_files: Vec<PathBuf> = if index_path.is_file() {
            let index: Value = read_json_file(&index_path)?;
            let map = index["weight_map"].as_object().context("draft_model.safetensors.index.json lacks weight_map")?;
            let unique: BTreeSet<String> = map.values()
                .map(|v| v.as_str().map(str::to_owned).context("non-string shard name in weight_map"))
                .collect::<Result<_>>()?;
            unique.into_iter().map(|f| snapshot.join(f)).collect()
        } else if single_path.is_file() {
            vec![single_path]
        } else {
            bail!("Ling-3.3-flash-dspark snapshot {} lacks draft_model.safetensors(.index.json)", snapshot.display());
        };
        for shard in shard_files {
            for meta in read_safetensors_metadata(&shard)? {
                ensure!(actual.insert(meta.name.clone(), meta).is_none(), "duplicate tensor across Ling-3.3-flash-dspark shards");
            }
        }
        self.validate_headers_map(&actual)
    }

    pub fn validate_headers_map(&self, headers: &BTreeMap<String, SafetensorsTensorMetadata>) -> Result<usize> {
        let expected = self.checkpoint_tensors();
        let mut total_bytes = 0usize;
        for (name, exp_dtype, exp_shape) in &expected {
            let meta = headers.get(name)
                .with_context(|| format!("Ling-3.3-flash-dspark checkpoint missing tensor {name}"))?;
            ensure!(meta.dtype == *exp_dtype && meta.shape == *exp_shape,
                "Ling-3.3-flash-dspark tensor {name}: got {:?} {:?}, expected {:?} {:?}",
                meta.dtype, meta.shape, exp_dtype, exp_shape);
            let expected_len = exp_shape.iter().product::<usize>() * dtype_element_bytes(exp_dtype);
            ensure!(meta.byte_length as usize == expected_len,
                "Ling-3.3-flash-dspark tensor {name} byte_length {} != {expected_len}", meta.byte_length);
            total_bytes += expected_len;
        }
        ensure!(headers.len() == expected.len(),
            "Ling-3.3-flash-dspark header tensor count {} != expected {}", headers.len(), expected.len());
        Ok(total_bytes)
    }

    /// Exact named weight-arena requests for the separate TP1 drafter arena (`"ling33/draft"`).
    ///
    /// Preserves native BF16/F32 storage with zero expansion: `q_a_proj + kv_a_proj_with_mqa`
    /// pack into `attention.qkv_a`; `kv_b_proj [heads * 256, 512]` splits into `w_uk` transposed
    /// to `[heads, 512, 128]` and `w_uv [heads, 128, 512]` (same total bytes);
    /// `shared_experts.{gate,up}_proj` and `experts.{0..127}.{gate,up}_proj` stack into `gate_up`.
    /// Also includes the load-time `markov_norms` (`vocab * 4` B) and `inv_freq` (`32 * 4` B) tables.
    pub fn arena_requests(&self) -> Vec<(String, usize)> {
        let mut reqs = Vec::with_capacity(9 + self.layers * 16);
        let mut add = |name: String, bytes: usize| reqs.push((name, bytes));
        let p = |s: &str| format!("{LING33_DSPARK_PREFIX}{s}");

        add(p("target_proj.weight"), self.hidden * self.taps.len() * self.hidden * 2);
        add(p("target_norm.weight"), self.hidden * 2);
        add(p("final_layernorm.weight"), self.hidden * 2);
        add(p("markov_head.markov_w1.weight"), self.vocab_size * self.markov_rank * 2);
        add(p("markov_head.markov_w2.weight"), self.vocab_size * self.markov_rank * 2);
        add(p("confidence_head.proj.weight"), (self.hidden + self.markov_rank) * 2);
        add(p("confidence_head.proj.bias"), 2);
        add("markov_norms".into(), self.vocab_size * 4);
        add("inv_freq".into(), (self.qk_rope_head_dim / 2) * 4);

        for layer in 0..self.layers {
            let l = |s: &str| p(&format!("layers.{layer}.{s}"));
            add(l("input_layernorm.weight"), self.hidden * 2);
            add(l("post_attention_layernorm.weight"), self.hidden * 2);
            add(l("attention.qkv_a"), (self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim) * self.hidden * 2);
            add(l("attention.q_a_layernorm.weight"), self.q_lora_rank * 2);
            add(l("attention.kv_a_layernorm.weight"), self.kv_lora_rank * 2);
            add(l("attention.q_b_proj.weight"), self.heads * self.qk_head_dim() * self.q_lora_rank * 2);
            add(l("attention.w_uk"), self.heads * self.kv_lora_rank * self.qk_nope_head_dim * 2);
            add(l("attention.w_uv"), self.heads * self.v_head_dim * self.kv_lora_rank * 2);
            add(l("attention.g_proj.weight"), self.heads * self.hidden * 2);
            add(l("attention.dense.weight"), self.hidden * self.heads * self.v_head_dim * 2);
            add(l("mlp.gate.weight"), self.num_experts * self.hidden * 2);
            add(l("mlp.gate.expert_bias"), self.num_experts * 4);
            add(l("mlp.shared_experts.gate_up"), 2 * self.shared_expert_intermediate_size * self.hidden * 2);
            add(l("mlp.shared_experts.down_proj.weight"), self.hidden * self.shared_expert_intermediate_size * 2);
            add(l("mlp.experts.gate_up"), self.num_experts * 2 * self.moe_intermediate_size * self.hidden * 2);
            add(l("mlp.experts.down"), self.num_experts * self.hidden * self.moe_intermediate_size * 2);
        }
        reqs
    }
}

/// Validates that `kv` is an allowed draft KV record format (`bf16`, `fp8`, or `i8`).
/// Refuses `i8:i8`, 4-bit, and BMS formats fail-closed.
pub fn validate_ling33_dspark_kv_layout(kv: MlaKvLayout) -> Result<usize> {
    match kv {
        MlaKvLayout::Bf16 | MlaKvLayout::Fp8 | MlaKvLayout::I8 => Ok(kv.record_bytes()),
        other => bail!("Ling-3.3-flash-dspark SWA-2048 ring supports only bf16, fp8, or i8 MLA records, not {other:?}"),
    }
}

/// Validates and computes physical ring row indices for one single-launch context append.
/// Caps `rows` at [`LING33_DSPARK_TAP_ROWS`] (`2,048`) so one GPU launch cannot wrap onto the
/// same physical slot twice inside the `2,112`-row SWA-2048 ring.
pub fn context_append_rows(
    state: &MlaDraftCacheState,
    layer: usize,
    slot: usize,
    start: usize,
    rows: usize,
) -> Result<Vec<i64>> {
    ensure!((1..=LING33_DSPARK_TAP_ROWS).contains(&rows),
        "Ling-3.3-flash-dspark context append rows {rows} outside 1..={LING33_DSPARK_TAP_ROWS} (TAP_ROWS)");
    state.context_rows(layer, slot, start, rows).map_err(Into::into)
}

/// Named device buffer owner in the Ling-3.3-flash-dspark runtime admission ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ling33DsparkOwner {
    pub name: String,
    pub bytes: usize,
    pub kind: MemoryKind,
}

/// Prefix-cache snapshot mark geometry for one sequence slot's 3-layer SWA-2048 MLA ring.
///
/// Layout: 16-byte header (`origin: u64`, `end: u64`) followed by all 3 layers' admitted
/// ring rows (`record_bytes` each), rounded up to a 256-byte boundary. Before copying out,
/// callers zero all physical rows in [`MlaDraftCacheState::window_slack`] so snapshots
/// are canonical and restores are byte-exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ling33DsparkMarkLayout {
    pub layers: usize,
    pub rows_per_slot: usize,
    pub record_bytes: usize,
    pub header_bytes: usize,
    pub layer_bytes: usize,
    pub mark_bytes: usize,
    pub marks: usize,
}

impl Ling33DsparkMarkLayout {
    pub fn new(
        cache: &MlaDraftCacheLayout,
        kv_layout: MlaKvLayout,
        slots: usize,
        prefix_entries: usize,
        mark_budget: u64,
        host_prefix: bool,
    ) -> Result<Self> {
        let record_bytes = validate_ling33_dspark_kv_layout(kv_layout)?;
        let layers = cache.layers.len();
        let rows_per_slot = cache.layers.first().context("Ling-3.3-flash-dspark mark needs a cache layer")?.rows_per_slot();
        let layer_bytes = rows_per_slot.checked_mul(record_bytes).context("Ling-3.3-flash-dspark mark layer bytes overflow")?;
        let raw_bytes = LING33_DSPARK_MARK_HEADER_BYTES
            .checked_add(layers.checked_mul(layer_bytes).context("Ling-3.3-flash-dspark mark payload overflow")?)
            .context("Ling-3.3-flash-dspark mark total overflow")?;
        let mark_bytes = raw_bytes.div_ceil(256) * 256;
        let marks = cuteafd_core::prefix::mark_slots_with_host(
            slots as u64, prefix_entries as u64, mark_bytes as u64, mark_budget, host_prefix,
        ) as usize;
        Ok(Self { layers, rows_per_slot, record_bytes, header_bytes: LING33_DSPARK_MARK_HEADER_BYTES, layer_bytes, mark_bytes, marks })
    }

    pub fn total_bytes(&self) -> Result<usize> {
        self.mark_bytes.checked_mul(self.marks).context("Ling-3.3-flash-dspark prefix mark pool overflow")
    }
}

/// Complete physical admission layout for `inclusionAI/Ling-3.3-flash-dspark` (TP1).
///
/// Owns a separate drafter weight arena (`"ling33/draft"`, `~11.97 GiB` BF16+F32),
/// 3 per-layer SWA-2048 MLA KV rings, tap staging (capped at [`LING33_DSPARK_TAP_ROWS`]),
/// draft workspaces, and prefix marks. Every allocation is named and charged once (zero `"other"`).
#[derive(Debug, Clone)]
pub struct Ling33DsparkRuntimeLayout {
    pub snapshot: PathBuf,
    pub config: Ling33DsparkConfig,
    pub kv_layout: MlaKvLayout,
    pub slots: usize,
    pub tap_rows: usize,
    pub max_batch_rows: usize,
    pub verify_rows: usize,
    pub cache: MlaDraftCacheLayout,
    pub weights: WeightArenaLayout,
    pub owners: Vec<Ling33DsparkOwner>,
    pub marks: Ling33DsparkMarkLayout,
    pub host_landing_bytes: usize,
}

fn align_1024(n: usize) -> usize { n.div_ceil(1024) * 1024 }

fn dtype_element_bytes(dtype: &DType) -> usize {
    match dtype {
        DType::Bf16 | DType::F16 | DType::I16 => 2,
        DType::F32 | DType::I32 => 4,
        DType::I64 => 8,
        DType::F8E4M3 | DType::F8E5M2 | DType::F8E8M0 | DType::I8 | DType::U8 => 1,
        DType::F4 | DType::Unknown(_) => 0,
    }
}

impl Ling33DsparkRuntimeLayout {
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        snapshot: &Path,
        config: Ling33DsparkConfig,
        kv_layout: MlaKvLayout,
        slots: usize,
        context: usize,
        tap_rows: usize,
        waves: usize,
        max_decode_rows: usize,
        prefix_entries: usize,
        mark_budget: u64,
        host_prefix: bool,
    ) -> Result<Self> {
        let record_bytes = validate_ling33_dspark_kv_layout(kv_layout)?;
        ensure!(slots > 0 && slots <= cuteafd_core::concurrency::MAX_CONCURRENCY as usize,
            "Ling-3.3-flash-dspark slots {slots} outside 1..={}", cuteafd_core::concurrency::MAX_CONCURRENCY);
        ensure!((1..=LING33_DSPARK_TAP_ROWS).contains(&tap_rows),
            "Ling-3.3-flash-dspark tap_rows {tap_rows} outside 1..={LING33_DSPARK_TAP_ROWS} (TAP_ROWS)");
        ensure!((1..=4).contains(&waves), "Ling-3.3-flash-dspark waves {waves} outside 1..=4");
        ensure!((1..=128).contains(&max_decode_rows), "Ling-3.3-flash-dspark max_decode_rows {max_decode_rows} outside 1..=128");

        let cache = config.cache_layout(slots, context, kv_layout)?;
        let weights = WeightArenaLayout::new("ling33/draft", config.arena_requests())?;
        let mut owners = Vec::new();
        let mut add = |name: String, raw_bytes: usize, kind: MemoryKind| {
            owners.push(Ling33DsparkOwner { name, bytes: WeightArenaLayout::allocation_bytes(raw_bytes), kind });
        };

        // 1. Separate 3-layer SWA-2048 MLA KV rings (up to 2,112 rows/slot/layer via MlaDraftCacheLayout).
        for (layer, cache_layer) in cache.layers.iter().enumerate() {
            let ring_layer_bytes = slots.checked_mul(cache_layer.rows_per_slot())
                .and_then(|n| n.checked_mul(record_bytes))
                .context("Ling-3.3-flash-dspark KV ring bytes overflow")?;
            add(format!("layer.{layer}.kv_ring"), ring_layer_bytes, MemoryKind::DrafterKv);
        }

        // 2. Prefix-cache snapshot marks (byte-exact SWA-2048 ring + frontier restore).
        let marks = Ling33DsparkMarkLayout::new(&cache, kv_layout, slots, prefix_entries, mark_budget, host_prefix)?;
        let marks_bytes = marks.total_bytes()?;
        if marks_bytes > 0 { add("prefix.marks".into(), marks_bytes, MemoryKind::DrafterKv); }

        // 3. Target tap capture & context KV injection staging (capped at TAP_ROWS = 2,048).
        let (h, heads, taps_w) = (config.hidden, config.heads, config.taps.len() * config.hidden);
        let verify_rows = slots.checked_mul(config.verify_tokens_per_proposal())
            .context("Ling-3.3-flash-dspark verify rows overflow")?.min(max_decode_rows);
        for wave in 0..waves {
            add(format!("unit.{wave}.target_taps"), tap_rows * taps_w * 2, MemoryKind::DrafterWorkspace);
        }
        let ctx_rows = tap_rows.max(verify_rows);
        for (name, bytes) in [
            ("decode.target_taps", verify_rows * taps_w * 2),
            ("context.fused", ctx_rows * h * 2),
            ("context.positions_3d", ctx_rows * 3 * 8),
            ("context.slots", ctx_rows * 8),
            ("scratch.target_fuse", align_1024(ctx_rows * h * 2)),
            ("scratch.context_kv", align_1024(ctx_rows * (config.kv_lora_rank + config.qk_rope_head_dim) * 2)),
        ] {
            add(name.into(), bytes, MemoryKind::DrafterWorkspace);
        }

        // 4. Draft block forward & MoE / MLA / Markov / Confidence workspaces.
        // Whole blocks only: the kernels never see a block split across two launches (60 of 64 rows, 125 of 128).
        let max_batch_rows = (slots.min(max_decode_rows / config.block_size).max(1)) * config.block_size;
        let page_table_width = cache.layers[0].table_width();
        let max_splits = 16usize;
        let attn_part_bytes = align_1024(max_batch_rows * heads * max_splits * config.kv_lora_rank * 2)
            + align_1024(max_batch_rows * heads * max_splits * 4);
        let producer_scratch = align_1024(max_batch_rows * (config.q_lora_rank + config.kv_lora_rank + config.qk_rope_head_dim) * 2)
            + align_1024(max_batch_rows * heads * config.qk_head_dim() * 2);
        let output_scratch = align_1024(max_batch_rows * heads * config.v_head_dim * 2);
        let router_scratch = align_1024(max_batch_rows * config.num_experts * 4);
        let moe_scratch = align_1024(max_batch_rows * config.num_experts_per_tok * config.moe_intermediate_size * 2);
        let shared_scratch = align_1024(max_batch_rows * 2 * config.shared_expert_intermediate_size * 2)
            + align_1024(max_batch_rows * config.shared_expert_intermediate_size * 2);
        let markov_chunks = config.vocab_size / 512;
        let markov_scratch = align_1024(slots * markov_chunks * 4) + align_1024(slots * markov_chunks * 4);

        for (name, bytes) in [
            ("workspace.h", max_batch_rows * h * 2),
            ("workspace.n", max_batch_rows * h * 2),
            ("workspace.delta", max_batch_rows * h * 2),
            ("workspace.shared_out", max_batch_rows * h * 2),
            ("workspace.query", max_batch_rows * heads * (config.kv_lora_rank + config.qk_rope_head_dim) * 2),
            ("workspace.q_resid", max_batch_rows * config.q_lora_rank * 2),
            ("workspace.g_logits", max_batch_rows * heads * 2),
            ("workspace.attn", max_batch_rows * heads * config.kv_lora_rank * 2),
            ("workspace.lse", max_batch_rows * heads * 4),
            ("workspace.topk_ids", max_batch_rows * config.num_experts_per_tok * 4),
            ("workspace.topk_weights", max_batch_rows * config.num_experts_per_tok * 4),
            ("workspace.logits", max_batch_rows * config.vocab_size * 4),
            ("workspace.positions_3d", max_batch_rows * 3 * 8),
            ("workspace.slots", max_batch_rows * 8),
            ("workspace.page_table", slots * page_table_width * 4),
            ("workspace.cache_seqlens", slots * 4),
            ("workspace.cu_seqlens_q", (slots + 1) * 4),
            ("workspace.anchors", slots * 4),
            ("workspace.drafts", slots * config.block_size * 4),
            ("workspace.confidence", slots * config.block_size * 4),
            ("workspace.confidence_raw", slots * config.block_size * 4),
            ("workspace.head", cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE),
            ("scratch.producer", producer_scratch),
            ("scratch.attention", attn_part_bytes),
            ("scratch.output", output_scratch),
            ("scratch.router", router_scratch),
            ("scratch.moe", moe_scratch),
            ("scratch.shared_ffn", shared_scratch),
            ("scratch.markov", markov_scratch),
            ("verify.logits", verify_rows * config.vocab_size * 4),
        ] {
            add(name.into(), bytes, MemoryKind::DrafterWorkspace);
        }

        let unique: BTreeSet<&str> = owners.iter().map(|o| o.name.as_str()).collect();
        ensure!(unique.len() == owners.len(), "duplicate owner name in Ling-3.3-flash-dspark layout");
        let host_landing_bytes = slots * config.block_size * 8;

        Ok(Self {
            snapshot: snapshot.to_owned(), config, kv_layout, slots, tap_rows,
            max_batch_rows, verify_rows, cache, weights, owners, marks, host_landing_bytes,
        })
    }

    pub fn weight_arena_bytes(&self) -> usize { self.weights.bytes() }
    pub fn kv_ring_and_marks_bytes(&self) -> usize {
        self.owners.iter().filter(|o| o.kind == MemoryKind::DrafterKv).map(|o| o.bytes).sum()
    }
    pub fn workspace_bytes(&self) -> usize {
        self.owners.iter().filter(|o| o.kind == MemoryKind::DrafterWorkspace).map(|o| o.bytes).sum()
    }
    pub fn total_device_bytes(&self) -> usize {
        self.weight_arena_bytes() + self.kv_ring_and_marks_bytes() + self.workspace_bytes()
    }

    /// Placement demands for `gpu`: separate drafter weights (charged against
    /// `resident_weight_limit`) + drafter KV rings + workspaces.
    pub fn demands(&self, gpu: u8) -> Vec<Demand> {
        let mut out = Vec::with_capacity(1 + self.owners.len());
        let weights = self.weight_arena_bytes() as u64;
        out.push(
            Demand::new(gpu, Category::Drafter, "ling33/draft weight arena", weights, Basis::Formula)
                .with_resident_weights(ResidentWeights(weights)),
        );
        for owner in &self.owners {
            out.push(Demand::new(gpu, Category::Drafter, format!("ling33/draft {}", owner.name), owner.bytes as u64, Basis::Formula));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::dflash::MlaDraftCacheRequest;

    const MOUNTED_SNAPSHOT: &str =
        "/mnt/sparknest/hf-home/hub/models--inclusionAI--Ling-3.3-flash-dspark/snapshots/209b980dcb8f20f130dabf04f279fdb4ecfe6f0c";

    fn fixture(name: &str) -> Value {
        let cases: Vec<Value> = serde_json::from_str(include_str!(
            "../../../cuteafd-loader/tests/fixtures/launch-families.json"
        ))
        .unwrap();
        cases.into_iter().find(|c| c["name"].as_str().unwrap().starts_with(name)).unwrap()["config"].take()
    }

    fn official_drafter_config() -> Value { fixture("Ling-3.3-flash-dspark @") }

    #[test]
    fn real_fixture_config_overlay_and_refusal_by_name() {
        let raw = official_drafter_config();
        assert!(Ling33DsparkConfig::detect(&raw));
        for other in ["Ling-3.3-flash @", "Ling-3.2-flash ("] {
            assert!(!Ling33DsparkConfig::detect(&fixture(other)), "{other}");
            assert!(Ling33DsparkConfig::from_hf(&fixture(other)).is_err(), "{other}");
        }

        let cfg = Ling33DsparkConfig::from_hf(&raw).unwrap();
        assert_eq!(cfg.layers, 3);
        assert_eq!(cfg.taps, [55, 63, 71]);
        assert_eq!(cfg.tap_sites(), vec![TapSite::LayerExit(55), TapSite::LayerExit(63), TapSite::LayerExit(71)]);
        assert_eq!((cfg.block_size, cfg.drafts_per_proposal(), cfg.verify_tokens_per_proposal()), (5, 5, 6));
        assert_eq!((cfg.mask_token_id, cfg.swa_window_size), (156_894, 2048));
        assert_eq!((cfg.ring_rows_per_slot(), cfg.ring_pages_per_slot(), cfg.page_table_width()), (2112, 33, 34));
        assert!(!cfg.swiglu_clamped);
        assert!((cfg.softmax_scale() - (192.0f64).sqrt().recip() as f32).abs() < 1e-7);

        let rotary = cfg.rotary_plan().unwrap();
        assert_eq!(rotary.inv_freq.len(), 32);
        assert_eq!((rotary.attention_factor, rotary.softmax_factor), (1.0, 1.0));

        // Every program-dependent key mutation is refused by name.
        for (pointer, bad) in [
            ("/text_config/rms_norm_eps", json!(1e-5)),
            ("/text_config/use_bias", json!(true)),
            ("/text_config/use_qkv_bias", json!(true)),
            ("/text_config/topk_method", json!("greedy")),
            ("/text_config/use_latent_moe", json!(true)),
            ("/text_config/use_power_adaptive_activation", json!(true)),
            ("/text_config/use_mla_nope", json!(true)),
            ("/text_config/use_interleaved_frame_timestamp", json!(false)),
            ("/text_config/expert_swiglu_limit_list", json!([0, 0, 10, 0, 10])),
            ("/text_config/share_expert_swiglu_limit_list", json!([10, 0, 0, 0, 10])),
            ("/dspark_config/quantization_config", json!({"quant_method": "fp8"})),
        ] {
            let mut mutated = raw.clone();
            *mutated.pointer_mut(pointer).unwrap() = bad;
            let err = format!("{:#}", Ling33DsparkConfig::from_hf(&mutated).unwrap_err());
            assert!(err.contains(&pointer[1..].replace('/', ".")), "{pointer} error did not name the source: {err}");
        }

        // Explicit sample_from_anchor=false is refused by name; true is accepted.
        let mut bad_anchor = raw.clone();
        bad_anchor["dspark_config"]["sample_from_anchor"] = json!(false);
        assert!(format!("{:#}", Ling33DsparkConfig::from_hf(&bad_anchor).unwrap_err()).contains("sample_from_anchor"));
        let mut ok_anchor = raw.clone();
        ok_anchor["dspark_config"]["sample_from_anchor"] = json!(true);
        assert!(Ling33DsparkConfig::from_hf(&ok_anchor).is_ok());

        // Allowed draft KV layouts are strictly {bf16, fp8, i8}; i8:i8 and 4-bit/BMS fail closed.
        assert_eq!(validate_ling33_dspark_kv_layout(MlaKvLayout::Bf16).unwrap(), 1152);
        assert_eq!(validate_ling33_dspark_kv_layout(MlaKvLayout::Fp8).unwrap(), 656);
        assert_eq!(validate_ling33_dspark_kv_layout(MlaKvLayout::I8).unwrap(), 672);
        for kv in [MlaKvLayout::I8RopeI8, MlaKvLayout::I4, MlaKvLayout::I4RopeI8, MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            assert!(validate_ling33_dspark_kv_layout(kv).is_err(), "{kv:?}");
        }
    }

    #[test]
    fn exact_1204_tensor_manifest_header_refusals_and_resident_demands() {
        let cfg = Ling33DsparkConfig::from_hf(&official_drafter_config()).unwrap();
        let tensors = cfg.checkpoint_tensors();
        assert_eq!(tensors.len(), LING33_DSPARK_TENSOR_COUNT);
        assert_eq!(cfg.checkpoint_total_bytes(), LING33_DSPARK_CHECKPOINT_BYTES);

        // Synthetic 1,204-tensor header map always runs without requiring the mount.
        let mut headers: BTreeMap<String, SafetensorsTensorMetadata> = BTreeMap::new();
        let mut offset = 0u64;
        for (name, dtype, shape) in &tensors {
            let byte_length = (shape.iter().product::<usize>() * dtype_element_bytes(dtype)) as u64;
            headers.insert(name.clone(), SafetensorsTensorMetadata {
                name: name.clone(), dtype: dtype.clone(), shape: shape.clone(), byte_offset: offset, byte_length,
            });
            offset += byte_length;
        }
        assert_eq!(cfg.validate_headers_map(&headers).unwrap(), LING33_DSPARK_CHECKPOINT_BYTES);

        // Missing tensor refused by name.
        let mut missing = headers.clone();
        missing.remove("dspark.layers.2.mlp.experts.127.down_proj.weight");
        assert!(format!("{:#}", cfg.validate_headers_map(&missing).unwrap_err())
            .contains("dspark.layers.2.mlp.experts.127.down_proj.weight"));

        // Extra unexpected tensor refused.
        let mut extra = headers.clone();
        extra.insert("dspark.unexpected.weight".into(), SafetensorsTensorMetadata {
            name: "dspark.unexpected.weight".into(), dtype: DType::Bf16, shape: vec![1], byte_offset: 0, byte_length: 2,
        });
        assert!(format!("{:#}", cfg.validate_headers_map(&extra).unwrap_err()).contains("tensor count"));

        // Wrong shape and wrong dtype refused by name.
        let mut wrong_shape = headers.clone();
        wrong_shape.get_mut("dspark.layers.0.attention.kv_b_proj.weight").unwrap().shape = vec![8192, 512];
        assert!(format!("{:#}", cfg.validate_headers_map(&wrong_shape).unwrap_err()).contains("kv_b_proj"));
        let mut wrong_dtype = headers.clone();
        wrong_dtype.get_mut("dspark.layers.1.mlp.gate.expert_bias").unwrap().dtype = DType::Bf16;
        assert!(format!("{:#}", cfg.validate_headers_map(&wrong_dtype).unwrap_err()).contains("expert_bias"));

        // Verify mounted snapshot headers when present on disk.
        let snap = Path::new(MOUNTED_SNAPSHOT);
        if snap.join("draft_model.safetensors").is_file() {
            let mounted = Ling33DsparkConfig::read(snap).unwrap();
            assert_eq!(mounted.validate_checkpoint_headers(snap).unwrap(), LING33_DSPARK_CHECKPOINT_BYTES);
        } else {
            eprintln!("Skipping Ling-3.3 dSpark mounted header check, missing {MOUNTED_SNAPSHOT}/draft_model.safetensors");
        }

        // Oversized tap_rows (> TAP_ROWS = 2,048) refused by name.
        for bad_tap_rows in [0usize, 2049, 2752, 4096] {
            let err = format!("{:#}", Ling33DsparkRuntimeLayout::plan(
                Path::new("/tmp/ling33-dspark"), cfg.clone(), MlaKvLayout::Fp8,
                16, 262_144, bad_tap_rows, 3, 64, 64, 2 << 30, true,
            ).unwrap_err());
            assert!(err.contains("tap_rows"), "tap_rows={bad_tap_rows}: {err}");
        }

        // Valid TP1 admission with TAP_ROWS = 2,048 charges resident_weights on the weight arena.
        let layout = Ling33DsparkRuntimeLayout::plan(
            Path::new("/tmp/ling33-dspark"), cfg.clone(), MlaKvLayout::Fp8,
            16, 262_144, LING33_DSPARK_TAP_ROWS, 3, 64, 64, 2 << 30, true,
        ).unwrap();
        assert_eq!(layout.max_batch_rows, 60);
        for (slots, decode_rows, rows) in [(64, 128, 125), (64, 64, 60), (16, 128, 80), (1, 64, 5), (16, 3, 5)] {
            let layout = Ling33DsparkRuntimeLayout::plan(
                Path::new("/tmp/ling33-dspark"), cfg.clone(), MlaKvLayout::Fp8,
                slots, 262_144, LING33_DSPARK_TAP_ROWS, 3, decode_rows, 64, 2 << 30, true,
            ).unwrap();
            assert_eq!(layout.max_batch_rows, rows, "{slots} slots, {decode_rows} rows");
        }
        assert_eq!(layout.weights.id(), "ling33/draft");
        assert!(layout.weight_arena_bytes() >= LING33_DSPARK_CHECKPOINT_BYTES + 157_184 * 4 + 128);
        assert!(layout.weight_arena_bytes() < LING33_DSPARK_CHECKPOINT_BYTES + 2 * 1024 * 1024);

        let demands = layout.demands(0);
        assert_eq!(demands[0].bytes, layout.weight_arena_bytes() as u64);
        assert_eq!(demands[0].resident_weights, ResidentWeights(layout.weight_arena_bytes() as u64));
        assert!(demands[1..].iter().all(|d| d.resident_weights == ResidentWeights(0)));
        assert_eq!(demands.iter().map(|d| d.bytes as usize).sum::<usize>(), layout.total_device_bytes());

        // Mark sizing across all 3 allowed draft KV formats (both host-staged and device-resident marks).
        for (kv, expected_raw) in [
            (MlaKvLayout::Bf16, 16usize + 3 * 2112 * 1152),
            (MlaKvLayout::Fp8, 16usize + 3 * 2112 * 656),
            (MlaKvLayout::I8, 16usize + 3 * 2112 * 672),
        ] {
            let cache = cfg.cache_layout(16, 262_144, kv).unwrap();
            let m_host = Ling33DsparkMarkLayout::new(&cache, kv, 16, 64, 2 << 30, true).unwrap();
            assert_eq!(m_host.mark_bytes, expected_raw.div_ceil(256) * 256);
            assert_eq!(m_host.marks, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize);
            let m_dev = Ling33DsparkMarkLayout::new(&cache, kv, 16, 64, 2 << 30, false).unwrap();
            assert_eq!(m_dev.mark_bytes, m_host.mark_bytes);
            assert!(m_dev.marks >= 16);
        }
    }

    #[test]
    fn short_context_marks_copy_only_the_admitted_ring() {
        let cfg = Ling33DsparkConfig::from_hf(&official_drafter_config()).unwrap();
        let layout = Ling33DsparkRuntimeLayout::plan(
            Path::new("/tmp/ling33-dspark"), cfg, MlaKvLayout::Fp8,
            2, 1024, 1024, 1, 64, 8, 2 << 30, true,
        ).unwrap();
        assert_eq!(layout.marks.rows_per_slot, 1024);
        assert_eq!(layout.marks.layer_bytes, 1024 * 656);
        assert_eq!(layout.marks.mark_bytes, (16usize + 3 * 1024 * 656).div_ceil(256) * 256);
        for layer in &layout.cache.layers {
            assert_eq!(layout.marks.rows_per_slot, layer.rows_per_slot());
        }
    }

    #[test]
    fn shared_mla_cache_state_caps_appends_at_tap_rows_and_wraps_cleanly() {
        let cfg = Ling33DsparkConfig::from_hf(&official_drafter_config()).unwrap();
        let mut state = cfg.cache_state(4, 262_144, MlaKvLayout::Fp8).unwrap();
        state.reset(1, 0).unwrap();
        assert_eq!(state.window_slack(0, 1).unwrap(), vec![2112..4224]);

        // Single-launch > TAP_ROWS (2,500 > 2,048) is refused by name so one launch never wraps a slot.
        let err = format!("{:#}", context_append_rows(&state, 0, 1, 0, 2500).unwrap_err());
        assert!(err.contains("TAP_ROWS"), "{err}");

        // Wrap past 2,112 cleanly across two valid <= TAP_ROWS batches (1,500 + 1,000 = 2,500).
        let first = context_append_rows(&state, 0, 1, 0, 1500).unwrap();
        assert_eq!((first.len(), first[0], first[1499]), (1500, 2112, 2112 + 1499));
        state.commit_context(1, 0, 1500).unwrap();

        let second = context_append_rows(&state, 0, 1, 1500, 1000).unwrap();
        assert_eq!(second.len(), 1000);
        assert_eq!(second[2112 - 1500], 2112); // wrapped cleanly back to slot 1's ring origin
        assert_eq!(second.iter().copied().collect::<BTreeSet<_>>().len(), 1000); // all distinct in one launch
        state.commit_context(1, 1500, 1000).unwrap();

        let batches = state
            .block_batches(0, &[MlaDraftCacheRequest { slot: 1, position: 2500, valid_from: 0 }])
            .unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].positions, vec![2500, 2501, 2502, 2503, 2504]);
        assert_eq!(batches[0].lengths, vec![(2505 - 448) as i32]);
        assert!(batches[0].page_table.iter().all(|&p| (33..66).contains(&p)));

        // Canonical slack covers exactly 2112 - 2048 = 64 physical rows of slot 1.
        let slack_rows: usize = state.window_slack(0, 1).unwrap().iter().map(|r| r.len()).sum();
        assert_eq!(slack_rows, 2112 - 2048);

        // Cold prefix restore preserves origin-relative addressing.
        state.restore_frontier(2, 1000, 1500).unwrap();
        assert_eq!(state.frontier(2).unwrap(), (1000, 1500));
        let b2 = state
            .block_batches(0, &[MlaDraftCacheRequest { slot: 2, position: 1500, valid_from: 1000 }])
            .unwrap();
        assert_eq!(b2[0].lengths, vec![505]);
    }
}
