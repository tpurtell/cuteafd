//! Checkpoint-native geometry, separate weight-arena accounting, SWA-2048 MLA KV ring
//! admission, and byte-exact prefix-cache snapshot layout for the official
//! `inclusionAI/Ling-3.3-flash-dspark` (`LingV3ForCausalLMDSparkMLA`) drafter.
//!
//! Pinned against SGLang `607ec2575359ded10e44387b74d92d24b9368f5f`
//! (`dspark_config.py:320-348`, `models/ling_v3_dspark.py:73-185,375-389`,
//! `models/bailing_moe_v3.py:945-1062,1845-1857`) and the official checkpoint
//! `75169994ab632375fed7c84011b090390ab04abc` (1,204 tensors, `12,857,202,690` bytes /
//! `11.974203 GiB` BF16 + F32 router bias).
//!
//! Uses shared [`MlaDraftCacheLayout`] / [`MlaDraftCacheState`],
//! [`MlaKvLayout`], and [`cuteafd_core::prefix::mark_slots_with_host`] verbatim with zero
//! `"other"` ledger scope and zero weight expansion.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{DType, MlaKvLayout, TapSite};
use cuteafd_loader_io::{read_json_file, read_safetensors_metadata, SafetensorsTensorMetadata};
use cuteafd_loader_placement::plan::checkpoint::header_policy::{ling_model, LingModel};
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

fn dtype_element_bytes(dtype: &DType) -> usize {
    match dtype {
        DType::Bf16 | DType::F16 | DType::I16 => 2,
        DType::F32 | DType::I32 => 4,
        DType::I64 => 8,
        DType::F8E4M3 | DType::F8E5M2 | DType::F8E8M0 | DType::I8 | DType::U8 => 1,
        DType::F4 | DType::Unknown(_) => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::dflash::MlaDraftCacheRequest;

    const MOUNTED_SNAPSHOT: &str =
        "/mnt/sparknest/hf-home/hub/models--inclusionAI--Ling-3.3-flash-dspark/snapshots/75169994ab632375fed7c84011b090390ab04abc";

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
    fn exact_1204_tensor_manifest_and_header_refusals() {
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
        let cache = cfg.cache_layout(2, 1024, MlaKvLayout::Fp8).unwrap();
        let marks = Ling33DsparkMarkLayout::new(&cache, MlaKvLayout::Fp8, 2, 8, 2 << 30, true).unwrap();
        assert_eq!(marks.rows_per_slot, 1024);
        assert_eq!(marks.layer_bytes, 1024 * 656);
        assert_eq!(marks.mark_bytes, (16usize + 3 * 1024 * 656).div_ceil(256) * 256);
        for layer in &cache.layers {
            assert_eq!(marks.rows_per_slot, layer.rows_per_slot());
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
