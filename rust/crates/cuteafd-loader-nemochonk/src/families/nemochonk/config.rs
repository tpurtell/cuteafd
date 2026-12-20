//! Structural `params.json` parser and logical block compiler for NemoChonk.
//!
//! Detection is strictly structural (`hybrid_layer_pattern`, `gdp`,
//! `residual.wide_residual`, `moe.expert_latent_dim`) with zero model-name
//! matching and zero variant allowlists. Every parameter delta between Nano
//! (40 blocks, 3072 hidden, `H_gdp=24`, `decay.lower_bound=None`,
//! `router_bias_space="score"`, `mtp.shortcut_moe=true`, `qscale_weight` present)
//! and Flash (52 blocks, 5632 hidden, `H_gdp=40`, `decay.lower_bound=-20.0`,
//! `router_bias_space="logit"`, `mtp.shortcut_moe=false`, pure BF16 core) is
//! derived directly from `params.json`.
use anyhow::{bail, ensure, Context, Result};
use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;

pub use cuteafd_loader_placement::plan::checkpoint::header_policy::{
    is_nemochonk_config, is_nemochonk_exl3_config, is_nemochonk_mxfp8_core_config,
};

/// Whether a NemoChonk `config.json` declares a native FITQ 2.0 checkpoint
/// (`quantization_config.quant_method == "fitq"`).
pub fn is_nemochonk_fitq2_config(config: &Value) -> bool {
    is_nemochonk_config(config) && cuteafd_loader_io::formats::fitq2::detected(config)
}

/// Active core numerics mode under Ask #301 (plain checkpoints), #993 MC checkpoints,
/// and #993 / #1030 native FITQ 2.0 checkpoints:
/// - `Bf16` (`CORE_VIEW=original` / default on plain/MC): BF16 core as stored on BOTH Nano
///   and Flash, ignoring `qscale_weight` (strict `#17030` compliance).
/// - `Mxfp8W8A8` (`CORE_VIEW=fp8-compact` on plain Nano): opt-in OCP MXFP8 E4M3 + UE8M0
///   core transform when the checkpoint declares `quantization` + `qscale_weight`
///   (Nano); fails closed on plain checkpoints without `qscale_weight` (Flash).
/// - `Fp8Block128` (`CORE_VIEW=fp8-compact` on MC checkpoints): load-time conversion of the
///   MC BF16 keep-list to row-major E4M3 + FP32 128x128 block scales (`shared::fp8_load_quant`).
/// - `Exl3Compact { bits }` (`CORE_VIEW=k8-compact` / `k6-compact` on MC checkpoints):
///   native EXL3/FITQ trellis storage for the MC keep-list (`bits = 8` or `6`).
/// - `Fitq2Native { bits }` (native FITQ 2.0 checkpoints, single quantized core):
///   `fq6` (`bits = 6`, default) or `plain8` (`bits = 8`) with `rot_in = rot_out = 128`,
///   FP32 `s_row`, no MC views (`CORE_VIEW` other than `original` refused), zero BF16 fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreNumericsMode {
    Bf16,
    Mxfp8W8A8,
    Fp8Block128,
    Exl3Compact { bits: u8 },
    Fitq2Native { bits: u8 },
}

impl CoreNumericsMode {
    pub fn from_core_view(cfg: &NemoChonkConfig, view: CoreView) -> Result<Self> {
        Self::from_checkpoint(cfg, false, view)
    }

    pub fn from_fitq2(bits: u8, view: CoreView) -> Result<Self> {
        ensure!(
            view == CoreView::Original,
            "FITQ 2.0 checkpoints have one quantized core; CORE_VIEW={} is not accepted",
            view.name()
        );
        ensure!(
            matches!(bits, 6 | 8),
            "NemoChonk FITQ 2.0 core width must be 6 (fq6) or 8 (plain8), found {bits}"
        );
        Ok(Self::Fitq2Native { bits })
    }

    pub fn from_checkpoint_view(
        cfg: &NemoChonkConfig,
        view: &CheckpointView,
        core_view: CoreView,
    ) -> Result<Self> {
        if let Some(manifest) = view.fitq2() {
            ensure!(
                !view.is_mc(),
                "FITQ 2.0 checkpoints have one quantized core and cannot carry an MC manifest"
            );
            ensure!(
                view.mode() == CoreView::Original && core_view == CoreView::Original,
                "FITQ 2.0 checkpoints have one quantized core; CORE_VIEW={} is not accepted",
                core_view.name()
            );
            let bits = super::fitq2::core_width_bits(cfg, manifest)?;
            return Self::from_fitq2(bits, core_view);
        }
        Self::from_checkpoint(cfg, view.is_mc(), core_view)
    }

    pub fn from_checkpoint(cfg: &NemoChonkConfig, is_mc: bool, view: CoreView) -> Result<Self> {
        match view {
            CoreView::Original => Ok(Self::Bf16),
            CoreView::Fp8Compact if is_mc => Ok(Self::Fp8Block128),
            CoreView::Fp8Compact => {
                ensure!(
                    cfg.supports_mxfp8_core(),
                    "NemoChonk CORE_VIEW=fp8-compact requires OCP MXFP8 core quantization metadata \
                     (qscale_weight) in params.json on plain checkpoints, or a Multi-Core (MC) checkpoint; \
                     this checkpoint has BF16-only core weights (use CORE_VIEW=original)"
                );
                Ok(Self::Mxfp8W8A8)
            }
            CoreView::K8Compact => {
                ensure!(
                    is_mc,
                    "NemoChonk CORE_VIEW=k8-compact requires a Multi-Core (MC) EXL3/FITQ checkpoint (cuteafd-mc.json)"
                );
                Ok(Self::Exl3Compact { bits: 8 })
            }
            CoreView::K6Compact => {
                ensure!(
                    is_mc,
                    "NemoChonk CORE_VIEW=k6-compact requires a Multi-Core (MC) EXL3/FITQ checkpoint (cuteafd-mc.json)"
                );
                Ok(Self::Exl3Compact { bits: 6 })
            }
        }
    }

    pub const fn is_trellis(self) -> bool {
        matches!(self, Self::Exl3Compact { .. } | Self::Fitq2Native { .. })
    }

    pub const fn is_fitq2_native(self) -> bool {
        matches!(self, Self::Fitq2Native { .. })
    }

    pub const fn is_block_fp8(self) -> bool {
        matches!(self, Self::Fp8Block128)
    }

    pub const fn trellis_width(self) -> Option<u8> {
        match self {
            Self::Exl3Compact { bits } | Self::Fitq2Native { bits } => Some(bits),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Mxfp8W8A8 => "mxfp8-w8a8",
            Self::Fp8Block128 => "fp8-block128",
            Self::Exl3Compact { bits: 8 } => "exl3-k8",
            Self::Exl3Compact { bits: 6 } => "exl3-k6",
            Self::Exl3Compact { .. } => "exl3-compact",
            Self::Fitq2Native { bits: 6 } => "fitq2-fq6",
            Self::Fitq2Native { bits: 8 } => "fitq2-plain8",
            Self::Fitq2Native { .. } => "fitq2-native",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockMixer {
    /// Rank-R Householder Gated Delta Product (`M`).
    Gdp,
    /// DeepSeek Sparse Attention MQA with FP8 indexer (`*`).
    Dsa {
        has_indexer: bool,
        indexer_source_block: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockFfn {
    /// Bare mixer block (e.g. the `M` immediately before `*`).
    None,
    /// Dense ungated clamped-ReLU^2 FFN stored under `layers.{sublayer}.ffn.ffn.*`.
    Dense { sublayer: usize },
    /// LatentMoE (shared + routed MXFP4 experts) stored under `layers.{sublayer}.*`
    /// where `sublayer == mixer_sublayer`.
    Moe { sublayer: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSpec {
    pub block_idx: usize,
    pub mixer_sublayer: usize,
    pub mixer: BlockMixer,
    pub ffn: BlockFfn,
}

impl BlockSpec {
    pub const fn is_gdp(&self) -> bool {
        matches!(self.mixer, BlockMixer::Gdp)
    }

    pub const fn is_dsa(&self) -> bool {
        matches!(self.mixer, BlockMixer::Dsa { .. })
    }

    pub const fn has_indexer(&self) -> bool {
        matches!(self.mixer, BlockMixer::Dsa { has_indexer: true, .. })
    }

    pub const fn is_moe(&self) -> bool {
        matches!(self.ffn, BlockFfn::Moe { .. })
    }

    pub const fn is_dense_ffn(&self) -> bool {
        matches!(self.ffn, BlockFfn::Dense { .. })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterBiasSpace {
    Score,
    Logit,
}

impl RouterBiasSpace {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "score" => Ok(Self::Score),
            "logit" => Ok(Self::Logit),
            other => bail!("unsupported NemoChonk moe.router_bias_space {other:?}; expected \"score\" or \"logit\""),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Score => "score",
            Self::Logit => "logit",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub output_gate: String,
    pub decay_activation: String,
    pub decay_lower_bound: Option<f64>,
    pub num_householder: usize,
}

impl GdpConfig {
    /// Total q/k/v convolution channels across all heads:
    /// `n_qk_heads * qk_head_dim + num_householder * n_qk_heads * qk_head_dim + num_householder * n_v_heads * v_head_dim`.
    pub fn conv_dim(&self) -> usize {
        self.q_dim() + self.k_dim() + self.v_dim()
    }

    pub fn q_dim(&self) -> usize {
        self.n_qk_heads * self.qk_head_dim
    }

    pub fn k_dim(&self) -> usize {
        self.num_householder * self.n_qk_heads * self.qk_head_dim
    }

    pub fn v_dim(&self) -> usize {
        self.num_householder * self.n_v_heads * self.v_head_dim
    }

    pub fn out_dim(&self) -> usize {
        self.n_v_heads * self.v_head_dim
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub match_nope: bool,
    pub ssmax_scaling: bool,
    pub norm_eps: f64,
    pub fp8_indexer: bool,
    pub fp8_kv_cache: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub num_expert_groups: usize,
    pub num_expert_groups_per_tok: usize,
    pub routed_scale: f64,
    pub expert_hidden_dim: usize,
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    pub expert_latent_rms_norm: bool,
    pub shortcut_moe_pos1: bool,
    pub experts_fake_quant: String,
    pub renorm_strategy: String,
    pub use_load_balancing_bias: bool,
    pub router_bias_space: RouterBiasSpace,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WideResidualConfig {
    pub num_residuals: usize,
    pub wide_embedding: bool,
    pub write_init_scale: f64,
    pub retention_init: f64,
    pub retention_max_forget: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MtpConfig {
    pub n_layers: usize,
    pub depth: usize,
    pub target_activation_layers: String,
    pub norm_strategy: String,
    pub is_moe: bool,
    pub nope: String,
    pub shortcut_moe: bool,
    pub dsa: DsaConfig,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub num_channels: usize,
    pub image_size: usize,
    pub max_image_size: usize,
    pub rope_theta: f64,
    pub add_pre_mm_projector_layer_norm: bool,
    pub adapter_bias: bool,
    pub projector_gelu_tanh_approximate: bool,
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
}

impl VisionConfig {
    pub fn merged_edge(&self) -> usize {
        self.max_image_size
            .div_ceil(self.patch_size * self.spatial_merge_size)
    }

    pub fn max_merged_tokens(&self) -> usize {
        let edge = self.merged_edge();
        edge * edge
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreQuantizationConfig {
    pub qformat_weight: String,
    pub qscheme_weight: String,
    pub block_size_out: usize,
    pub block_size_in: usize,
    pub use_ue8m0_for_qscales: bool,
    pub quantize_attn_projections: bool,
    pub quantize_indexer_q_projection: bool,
}

impl CoreQuantizationConfig {
    pub fn supports_mxfp8_core(&self) -> bool {
        self.qformat_weight == "fp8_e4m3"
            && self.qscheme_weight == "BLOCK"
            && self.block_size_out == 1
            && self.block_size_in == 32
            && self.use_ue8m0_for_qscales
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct NemoChonkConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub rope_theta: f64,
    pub norm_eps: f64,
    pub vocab_size: usize,
    pub tied_embeddings: bool,
    pub max_position_embeddings: usize,
    pub nope: String,
    pub hybrid_layer_pattern: String,
    pub layer_naming_convention: String,
    pub ffn_type: String,
    pub squared_relu_tanh_clamp_scale: f64,
    pub unemb_logits_in_fp32: bool,
    pub gdp: GdpConfig,
    pub dsa: DsaConfig,
    pub moe: MoeConfig,
    pub wide_residual: WideResidualConfig,
    pub mtp: Option<MtpConfig>,
    pub vision: Option<VisionConfig>,
    pub quantization: Option<CoreQuantizationConfig>,
    pub packed_mxfp4_routed_experts: bool,
    pub blocks: Vec<BlockSpec>,
    /// Consolidated sublayer index -> logical block index whose mixer lives at `layers.{sublayer}.*`.
    pub sublayer_to_mixer_block: Vec<Option<usize>>,
    /// Consolidated sublayer index -> logical block index whose dense FFN lives at `layers.{sublayer}.*`.
    pub sublayer_to_dense_block: Vec<Option<usize>>,
}

fn req_usize(obj: &Value, key: &str) -> Result<usize> {
    let raw = obj
        .get(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("NemoChonk params.json lacks integer {key}"))?;
    let val = usize::try_from(raw).with_context(|| format!("NemoChonk {key} overflows usize"))?;
    ensure!(val > 0, "NemoChonk {key} must be positive");
    Ok(val)
}

fn opt_usize(obj: &Value, key: &str, default: usize) -> Result<usize> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let raw = v.as_u64().with_context(|| format!("NemoChonk {key} must be a non-negative integer"))?;
            usize::try_from(raw).with_context(|| format!("NemoChonk {key} overflows usize"))
        }
    }
}

fn req_f64(obj: &Value, key: &str) -> Result<f64> {
    let val = obj
        .get(key)
        .and_then(Value::as_f64)
        .with_context(|| format!("NemoChonk params.json lacks number {key}"))?;
    ensure!(val.is_finite(), "NemoChonk {key} must be finite");
    Ok(val)
}

fn opt_bool(obj: &Value, key: &str, default: bool) -> Result<bool> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_bool().with_context(|| format!("NemoChonk {key} must be a boolean")),
    }
}

fn opt_str<'a>(obj: &'a Value, key: &str, default: &'a str) -> Result<&'a str> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_str().with_context(|| format!("NemoChonk {key} must be a string")),
    }
}

fn parse_dsa(obj: &Value, label: &str) -> Result<DsaConfig> {
    ensure!(obj.is_object(), "NemoChonk {label} must be a JSON object");
    let topk = req_usize(obj, "topk")?;
    let n_heads = req_usize(obj, "n_heads")?;
    let head_dim = req_usize(obj, "head_dim")?;
    let rope_head_dim = opt_usize(obj, "rope_head_dim", 0)?;
    ensure!(
        rope_head_dim == 0,
        "NemoChonk {label}.rope_head_dim={rope_head_dim} unsupported (expected 0 / NoPE)"
    );
    Ok(DsaConfig {
        topk,
        n_heads,
        head_dim,
        rope_head_dim,
        match_nope: opt_bool(obj, "match_nope", true)?,
        ssmax_scaling: opt_bool(obj, "ssmax_scaling", false)?,
        norm_eps: req_f64(obj, "norm_eps")?,
        fp8_indexer: opt_bool(obj, "fp8_indexer", true)?,
        fp8_kv_cache: opt_bool(obj, "fp8_kv_cache", true)?,
    })
}

fn parse_vision(obj: &Value) -> Result<VisionConfig> {
    ensure!(obj.is_object(), "NemoChonk vision_encoder must be a JSON object");
    let hidden_size = req_usize(obj, "hidden_size")?;
    let intermediate_size = req_usize(obj, "intermediate_size")?;
    let num_hidden_layers = req_usize(obj, "num_hidden_layers")?;
    let num_attention_heads = req_usize(obj, "num_attention_heads")?;
    let patch_size = req_usize(obj, "patch_size")?;
    let spatial_merge_size = req_usize(obj, "spatial_merge_size")?;
    ensure!(
        patch_size > 0 && spatial_merge_size > 0,
        "NemoChonk vision_encoder patch_size and spatial_merge_size must be positive"
    );
    let num_channels = opt_usize(obj, "num_channels", 3)?;
    let image_size = req_usize(obj, "image_size")?;
    let max_image_size = opt_usize(obj, "max_image_size", image_size)?;
    ensure!(
        max_image_size >= patch_size * spatial_merge_size,
        "NemoChonk vision_encoder max_image_size too small for patch_size * spatial_merge_size"
    );
    let token_id = |k: &str| -> Result<u32> {
        let raw = obj
            .get(k)
            .and_then(Value::as_u64)
            .with_context(|| format!("NemoChonk vision_encoder lacks {k}"))?;
        u32::try_from(raw).with_context(|| format!("NemoChonk vision_encoder.{k} overflows u32"))
    };
    Ok(VisionConfig {
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        patch_size,
        spatial_merge_size,
        num_channels,
        image_size,
        max_image_size,
        rope_theta: req_f64(obj, "rope_theta")?,
        add_pre_mm_projector_layer_norm: opt_bool(obj, "add_pre_mm_projector_layer_norm", true)?,
        adapter_bias: opt_bool(obj, "adapter_bias", false)?,
        projector_gelu_tanh_approximate: opt_bool(obj, "projector_gelu_tanh_approximate", true)?,
        image_token_id: token_id("image_token_id")?,
        image_break_token_id: token_id("image_break_token_id")?,
        image_end_token_id: token_id("image_end_token_id")?,
    })
}

impl NemoChonkConfig {
    pub fn read(snapshot: &Path) -> Result<Self> {
        let name = cuteafd_loader_placement::plan::checkpoint::plain_config_name(snapshot);
        let value: Value = cuteafd_loader_io::read_json_file(&snapshot.join(name))
            .with_context(|| format!("reading NemoChonk {name}"))?;
        Self::from_params(&value)
    }

    pub fn from_params(raw: &Value) -> Result<Self> {
        ensure!(
            is_nemochonk_config(raw),
            "config does not carry NemoChonk structural fields (hybrid_layer_pattern, gdp, residual.wide_residual, moe.expert_latent_dim)"
        );
        let dim = req_usize(raw, "dim")?;
        let n_layers = req_usize(raw, "n_layers")?;
        let head_dim = req_usize(raw, "head_dim")?;
        let hidden_dim = req_usize(raw, "hidden_dim")?;
        let n_heads = req_usize(raw, "n_heads")?;
        let n_kv_heads = req_usize(raw, "n_kv_heads")?;
        ensure!(
            n_heads % n_kv_heads == 0,
            "NemoChonk n_heads ({n_heads}) must divide by n_kv_heads ({n_kv_heads})"
        );
        ensure!(
            head_dim % 64 == 0,
            "NemoChonk head_dim ({head_dim}) must be a multiple of 64"
        );
        let vocab_size = req_usize(raw, "vocab_size")?;
        let max_position_embeddings = req_usize(raw, "max_position_embeddings")?;
        let rope_theta = req_f64(raw, "rope_theta")?;
        let norm_eps = req_f64(raw, "norm_eps")?;
        let tied_embeddings = opt_bool(raw, "tied_embeddings", false)?;
        ensure!(!tied_embeddings, "NemoChonk tied_embeddings=true is unsupported");
        let nope = opt_str(raw, "nope", "nope")?.to_owned();
        let layer_naming_convention = opt_str(raw, "layer_naming_convention", "megatron")?.to_owned();
        let ffn_type = opt_str(raw, "ffn_type", "squared_relu")?.to_owned();
        ensure!(
            ffn_type == "squared_relu",
            "unsupported NemoChonk ffn_type {ffn_type:?}; expected \"squared_relu\""
        );
        let squared_relu_tanh_clamp_scale = req_f64(raw, "squared_relu_tanh_clamp_scale")?;
        ensure!(
            squared_relu_tanh_clamp_scale > 0.0,
            "NemoChonk squared_relu_tanh_clamp_scale must be positive"
        );
        let unemb_logits_in_fp32 = opt_bool(raw, "unemb_logits_in_fp32", true)?;

        let pattern = raw
            .get("hybrid_layer_pattern")
            .and_then(Value::as_str)
            .context("NemoChonk lacks hybrid_layer_pattern")?
            .to_owned();
        ensure!(
            pattern.len() == n_layers,
            "NemoChonk hybrid_layer_pattern length {} != n_layers {}",
            pattern.len(),
            n_layers
        );

        let dsa_raw = raw.get("dsa").context("NemoChonk params.json lacks dsa")?;
        let dsa = parse_dsa(dsa_raw, "dsa")?;
        let sharing_raw = dsa_raw
            .get("sharing")
            .and_then(Value::as_str)
            .context("NemoChonk dsa.sharing must be a comma-separated string")?;
        let sharing: Vec<&str> = sharing_raw.split(',').collect();
        ensure!(
            sharing.len() == n_layers,
            "NemoChonk dsa.sharing length {} != n_layers {}",
            sharing.len(),
            n_layers
        );

        let gdp_raw = raw.get("gdp").context("NemoChonk params.json lacks gdp")?;
        let decay_raw = gdp_raw.get("decay").context("NemoChonk gdp lacks decay")?;
        let decay_lower_bound = match decay_raw.get("lower_bound") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let bound = v.as_f64().context("NemoChonk gdp.decay.lower_bound must be a number or null")?;
                ensure!(bound.is_finite(), "NemoChonk gdp.decay.lower_bound must be finite");
                Some(bound)
            }
        };
        let gdp = GdpConfig {
            n_qk_heads: req_usize(gdp_raw, "n_qk_heads")?,
            n_v_heads: req_usize(gdp_raw, "n_v_heads")?,
            qk_head_dim: req_usize(gdp_raw, "qk_head_dim")?,
            v_head_dim: req_usize(gdp_raw, "v_head_dim")?,
            conv_kernel_size: req_usize(gdp_raw, "conv_kernel_size")?,
            output_gate: opt_str(gdp_raw, "output_gate", "mamba2")?.to_owned(),
            decay_activation: opt_str(decay_raw, "activation", "softplus")?.to_owned(),
            decay_lower_bound,
            num_householder: req_usize(gdp_raw, "num_householder")?,
        };
        ensure!(
            gdp.n_qk_heads == gdp.n_v_heads,
            "NemoChonk gdp.n_qk_heads ({}) != gdp.n_v_heads ({})",
            gdp.n_qk_heads,
            gdp.n_v_heads
        );
        ensure!(
            gdp.conv_kernel_size >= 2,
            "NemoChonk gdp.conv_kernel_size must be at least 2"
        );
        ensure!(
            gdp.num_householder >= 1,
            "NemoChonk gdp.num_householder must be at least 1"
        );

        let moe_raw = raw.get("moe").context("NemoChonk params.json lacks moe")?;
        let moe = MoeConfig {
            num_experts: req_usize(moe_raw, "num_experts")?,
            num_experts_per_tok: req_usize(moe_raw, "num_experts_per_tok")?,
            num_expert_groups: opt_usize(moe_raw, "num_expert_groups", 1)?,
            num_expert_groups_per_tok: opt_usize(moe_raw, "num_expert_groups_per_tok", 1)?,
            routed_scale: req_f64(moe_raw, "routed_scale")?,
            expert_hidden_dim: req_usize(moe_raw, "expert_hidden_dim")?,
            num_shared_experts: opt_usize(moe_raw, "num_shared_experts", 1)?,
            expert_latent_dim: req_usize(moe_raw, "expert_latent_dim")?,
            expert_latent_rms_norm: opt_bool(moe_raw, "expert_latent_rms_norm", true)?,
            shortcut_moe_pos1: opt_bool(moe_raw, "shortcut_moe_pos1", true)?,
            experts_fake_quant: opt_str(moe_raw, "experts_fake_quant", "mxfp4")?.to_owned(),
            renorm_strategy: opt_str(moe_raw, "renorm_strategy", "NORMALIZED_SIGMOID")?.to_owned(),
            use_load_balancing_bias: opt_bool(moe_raw, "use_load_balancing_bias", true)?,
            router_bias_space: RouterBiasSpace::parse(opt_str(moe_raw, "router_bias_space", "score")?)?,
        };
        ensure!(
            moe.num_experts_per_tok <= moe.num_experts,
            "NemoChonk num_experts_per_tok ({}) > num_experts ({})",
            moe.num_experts_per_tok,
            moe.num_experts
        );
        ensure!(
            moe.expert_hidden_dim % 32 == 0 && moe.expert_latent_dim % 32 == 0,
            "NemoChonk MXFP4 expert dimensions ({} x {}) must be multiples of 32",
            moe.expert_hidden_dim,
            moe.expert_latent_dim
        );
        ensure!(
            moe.experts_fake_quant == "mxfp4",
            "unsupported NemoChonk moe.experts_fake_quant {:?}; expected \"mxfp4\"",
            moe.experts_fake_quant
        );

        let wr_raw = raw
            .get("residual")
            .and_then(|r| r.get("wide_residual"))
            .context("NemoChonk params.json lacks residual.wide_residual")?;
        let ret_raw = wr_raw
            .get("retention")
            .context("NemoChonk residual.wide_residual lacks retention")?;
        let wide_residual = WideResidualConfig {
            num_residuals: req_usize(wr_raw, "num_residuals")?,
            wide_embedding: opt_bool(wr_raw, "wide_embedding", false)?,
            write_init_scale: req_f64(wr_raw, "write_init_scale")?,
            retention_init: req_f64(ret_raw, "init")?,
            retention_max_forget: req_f64(ret_raw, "max_forget")?,
        };

        let mtp = match raw.get("mtp") {
            None | Some(Value::Null) => None,
            Some(mtp_raw) => {
                let n_mtp = req_usize(mtp_raw, "n_layers")?;
                ensure!(
                    n_mtp == 1,
                    "NemoChonk mtp.n_layers={n_mtp} unsupported (expected 1)"
                );
                let depth = req_usize(mtp_raw, "depth")?;
                let mtp_dsa_raw = mtp_raw.get("dsa").context("NemoChonk mtp lacks dsa")?;
                Some(MtpConfig {
                    n_layers: n_mtp,
                    depth,
                    target_activation_layers: opt_str(mtp_raw, "target_activation_layers", "-1")?.to_owned(),
                    norm_strategy: opt_str(mtp_raw, "norm_strategy", "megatron")?.to_owned(),
                    is_moe: opt_bool(mtp_raw, "is_moe", true)?,
                    nope: opt_str(mtp_raw, "nope", "nope")?.to_owned(),
                    shortcut_moe: opt_bool(mtp_raw, "shortcut_moe", false)?,
                    dsa: parse_dsa(mtp_dsa_raw, "mtp.dsa")?,
                })
            }
        };

        let vision = match raw.get("vision_encoder") {
            None | Some(Value::Null) => None,
            Some(vis_raw) => Some(parse_vision(vis_raw)?),
        };

        let quantization = match raw.get("quantization") {
            None | Some(Value::Null) => None,
            Some(q) => Some(CoreQuantizationConfig {
                qformat_weight: opt_str(q, "qformat_weight", "")?.to_owned(),
                qscheme_weight: opt_str(q, "qscheme_weight", "")?.to_owned(),
                block_size_out: opt_usize(q, "block_size_out", 0)?,
                block_size_in: opt_usize(q, "block_size_in", 0)?,
                use_ue8m0_for_qscales: opt_bool(q, "use_ue8m0_for_qscales", false)?,
                quantize_attn_projections: opt_bool(q, "quantize_attn_projections", false)?,
                quantize_indexer_q_projection: opt_bool(q, "quantize_indexer_q_projection", false)?,
            }),
        };

        let packed_mxfp4_routed_experts = raw
            .get("converted")
            .and_then(|c| c.get("PackMxfp4RoutedExperts"))
            .and_then(Value::as_bool)
            .unwrap_or(false);

        // Compile `hybrid_layer_pattern` sublayers into logical blocks.
        let bytes = pattern.as_bytes();
        let mut blocks = Vec::new();
        let mut sublayer_to_mixer_block = vec![None; n_layers];
        let mut sublayer_to_dense_block = vec![None; n_layers];
        let mut last_full_dsa_block: Option<usize> = None;
        let mut i = 0usize;
        while i < n_layers {
            let block_idx = blocks.len();
            let mixer = match bytes[i] {
                b'M' => {
                    ensure!(
                        sharing[i] == "off",
                        "NemoChonk GDP sublayer {i} must have dsa.sharing=\"off\", found {:?}",
                        sharing[i]
                    );
                    BlockMixer::Gdp
                }
                b'*' => match sharing[i] {
                    "full" => {
                        last_full_dsa_block = Some(block_idx);
                        BlockMixer::Dsa {
                            has_indexer: true,
                            indexer_source_block: block_idx,
                        }
                    }
                    "shared" => {
                        let source = last_full_dsa_block.with_context(|| {
                            format!("NemoChonk DSA sublayer {i} declares sharing=\"shared\" before any \"full\" DSA block")
                        })?;
                        BlockMixer::Dsa {
                            has_indexer: false,
                            indexer_source_block: source,
                        }
                    }
                    other => bail!("NemoChonk DSA sublayer {i} has invalid dsa.sharing {other:?}"),
                },
                other => {
                    let ch = other as char;
                    bail!("NemoChonk hybrid_layer_pattern[{i}]={ch:?} is not a mixer ('M' or '*')");
                }
            };
            sublayer_to_mixer_block[i] = Some(block_idx);
            let (ffn, step) = match bytes.get(i + 1) {
                Some(b'E') => {
                    ensure!(
                        sharing[i + 1] == "off",
                        "NemoChonk MoE sublayer {} must have dsa.sharing=\"off\", found {:?}",
                        i + 1,
                        sharing[i + 1]
                    );
                    (BlockFfn::Moe { sublayer: i }, 2)
                }
                Some(b'-') => {
                    ensure!(
                        sharing[i + 1] == "off",
                        "NemoChonk dense FFN sublayer {} must have dsa.sharing=\"off\", found {:?}",
                        i + 1,
                        sharing[i + 1]
                    );
                    sublayer_to_dense_block[i + 1] = Some(block_idx);
                    (BlockFfn::Dense { sublayer: i + 1 }, 2)
                }
                Some(b'M' | b'*') | None => (BlockFfn::None, 1),
                Some(&other) => {
                    bail!(
                        "NemoChonk hybrid_layer_pattern[{}]={:?} is an unknown token",
                        i + 1,
                        other as char
                    );
                }
            };
            blocks.push(BlockSpec {
                block_idx,
                mixer_sublayer: i,
                mixer,
                ffn,
            });
            i += step;
        }
        ensure!(!blocks.is_empty(), "NemoChonk must have at least one block");

        Ok(Self {
            dim,
            n_layers,
            head_dim,
            hidden_dim,
            n_heads,
            n_kv_heads,
            rope_theta,
            norm_eps,
            vocab_size,
            tied_embeddings,
            max_position_embeddings,
            nope,
            hybrid_layer_pattern: pattern,
            layer_naming_convention,
            ffn_type,
            squared_relu_tanh_clamp_scale,
            unemb_logits_in_fp32,
            gdp,
            dsa,
            moe,
            wide_residual,
            mtp,
            vision,
            quantization,
            packed_mxfp4_routed_experts,
            blocks,
            sublayer_to_mixer_block,
            sublayer_to_dense_block,
        })
    }

    pub fn supports_mxfp8_core(&self) -> bool {
        self.quantization
            .as_ref()
            .is_some_and(CoreQuantizationConfig::supports_mxfp8_core)
    }

    pub fn gdp_blocks(&self) -> Vec<usize> {
        self.blocks
            .iter()
            .filter(|b| b.is_gdp())
            .map(|b| b.block_idx)
            .collect()
    }

    pub fn dsa_blocks(&self) -> Vec<usize> {
        self.blocks
            .iter()
            .filter(|b| b.is_dsa())
            .map(|b| b.block_idx)
            .collect()
    }

    pub fn moe_blocks(&self) -> Vec<usize> {
        self.blocks
            .iter()
            .filter(|b| b.is_moe())
            .map(|b| b.block_idx)
            .collect()
    }

    pub fn dense_ffn_blocks(&self) -> Vec<usize> {
        self.blocks
            .iter()
            .filter(|b| b.is_dense_ffn())
            .map(|b| b.block_idx)
            .collect()
    }

    pub fn bare_blocks(&self) -> Vec<usize> {
        self.blocks
            .iter()
            .filter(|b| b.ffn == BlockFfn::None)
            .map(|b| b.block_idx)
            .collect()
    }

    /// Exact set of consolidated tensor names implied by `params.json`
    /// (including `qscale_weight` when `supports_mxfp8_core()` is true, MTP, and
    /// Pixtral 30L vision when declared). Used to audit real snapshots for 100%
    /// key coverage with zero silent drops.
    pub fn expected_tensor_contract(&self) -> BTreeSet<String> {
        let mut keys = BTreeSet::new();
        let has_qscale = self.supports_mxfp8_core();
        let quant_attn = self
            .quantization
            .as_ref()
            .is_some_and(|q| q.supports_mxfp8_core() && q.quantize_attn_projections);
        let quant_idx_q = self
            .quantization
            .as_ref()
            .is_some_and(|q| q.supports_mxfp8_core() && q.quantize_indexer_q_projection);

        keys.insert("tok_embeddings.weight".into());
        keys.insert("norm.weight".into());
        keys.insert("output.weight".into());
        keys.insert("wide_residual_readout.read_logit".into());

        let add_conn = |keys: &mut BTreeSet<String>, prefix: &str| {
            keys.insert(format!("{prefix}.reader.read_logit"));
            keys.insert(format!("{prefix}.writer.write_logit"));
            keys.insert(format!("{prefix}.writer.discount.retention_logit"));
        };

        for block in &self.blocks {
            let m = block.mixer_sublayer;
            keys.insert(format!("layers.{m}.attention_norm.weight"));
            add_conn(&mut keys, &format!("layers.{m}.attention_connection"));
            match block.mixer {
                BlockMixer::Gdp => {
                    for suffix in [
                        "attention.decay.A_log",
                        "attention.decay.dt_bias",
                        "attention.q_conv1d.weight",
                        "attention.k_conv1d.weight",
                        "attention.v_conv1d.weight",
                        "attention.o_norm.weight",
                        "attention.w_beta.weight",
                        "attention.w_decay.weight",
                        "attention.wq.weight",
                        "attention.wk.weight",
                        "attention.wv.weight",
                        "attention.wo.weight",
                        "attention.wo_gate.weight",
                    ] {
                        keys.insert(format!("layers.{m}.{suffix}"));
                    }
                }
                BlockMixer::Dsa { has_indexer, .. } => {
                    for proj in ["wq", "wk", "wv", "wo"] {
                        keys.insert(format!("layers.{m}.attention.{proj}.weight"));
                        if quant_attn {
                            keys.insert(format!("layers.{m}.attention.{proj}.qscale_weight"));
                        }
                    }
                    if has_indexer {
                        for suffix in [
                            "attention.indexer.k_norm.bias",
                            "attention.indexer.k_norm.weight",
                            "attention.indexer.q_input_norm.bias",
                            "attention.indexer.q_input_norm.weight",
                            "attention.indexer.weights_proj.weight",
                            "attention.indexer.wk.weight",
                            "attention.indexer.wq_b.weight",
                        ] {
                            keys.insert(format!("layers.{m}.{suffix}"));
                        }
                        if quant_idx_q {
                            keys.insert(format!("layers.{m}.attention.indexer.wq_b.qscale_weight"));
                        }
                    }
                }
            }
            match block.ffn {
                BlockFfn::None => {}
                BlockFfn::Dense { sublayer } => {
                    keys.insert(format!("layers.{sublayer}.ffn_norm.weight"));
                    add_conn(&mut keys, &format!("layers.{sublayer}.ffn_connection"));
                    for proj in ["w1", "w2"] {
                        keys.insert(format!("layers.{sublayer}.ffn.ffn.{proj}.weight"));
                        if has_qscale {
                            keys.insert(format!("layers.{sublayer}.ffn.ffn.{proj}.qscale_weight"));
                        }
                    }
                }
                BlockFfn::Moe { sublayer } => {
                    keys.insert(format!("layers.{sublayer}.ffn_norm.weight"));
                    add_conn(&mut keys, &format!("layers.{sublayer}.ffn_connection"));
                    keys.insert(format!("layers.{sublayer}.gate.weight"));
                    if self.moe.use_load_balancing_bias {
                        keys.insert(format!("layers.{sublayer}.router_biases"));
                    }
                    keys.insert(format!("layers.{sublayer}.routed_expert_down_proj.weight"));
                    if self.moe.expert_latent_rms_norm {
                        keys.insert(format!("layers.{sublayer}.routed_expert_norm.weight"));
                    }
                    keys.insert(format!("layers.{sublayer}.routed_expert_up_proj.weight"));
                    if self.moe.shortcut_moe_pos1 {
                        keys.insert(format!("layers.{sublayer}.shortcut_moe_pre_norm.weight"));
                        keys.insert(format!("layers.{sublayer}.shortcut_moe_reader.read_logit"));
                    }
                    for proj in ["w1", "w2"] {
                        keys.insert(format!("layers.{sublayer}.shared_experts.{proj}.weight"));
                        if has_qscale {
                            keys.insert(format!("layers.{sublayer}.shared_experts.{proj}.qscale_weight"));
                        }
                    }
                    for e in 0..self.moe.num_experts {
                        keys.insert(format!("layers.{sublayer}.experts.{e}.w1.weight"));
                        keys.insert(format!("layers.{sublayer}.experts.{e}.w1.weight_scale"));
                        keys.insert(format!("layers.{sublayer}.experts.{e}.w2.weight"));
                        keys.insert(format!("layers.{sublayer}.experts.{e}.w2.weight_scale"));
                    }
                }
            }
        }

        if let Some(mtp) = &self.mtp {
            keys.insert("mtp_linear.weight".into());
            if has_qscale {
                keys.insert("mtp_linear.qscale_weight".into());
            }
            keys.insert("mtp_norm.weight".into());
            keys.insert("mtp_norm_e.weight".into());
            keys.insert("mtp_norm_h.weight".into());
            keys.insert("mtp_layers.0.attention_norm.weight".into());
            for proj in ["wq", "wk", "wv", "wo"] {
                keys.insert(format!("mtp_layers.0.attention.{proj}.weight"));
                if quant_attn {
                    keys.insert(format!("mtp_layers.0.attention.{proj}.qscale_weight"));
                }
            }
            for suffix in [
                "attention.indexer.k_norm.bias",
                "attention.indexer.k_norm.weight",
                "attention.indexer.q_input_norm.bias",
                "attention.indexer.q_input_norm.weight",
                "attention.indexer.weights_proj.weight",
                "attention.indexer.wk.weight",
                "attention.indexer.wq_b.weight",
            ] {
                keys.insert(format!("mtp_layers.0.{suffix}"));
            }
            if quant_idx_q {
                keys.insert("mtp_layers.0.attention.indexer.wq_b.qscale_weight".into());
            }
            keys.insert("mtp_layers.0.ffn_norm.weight".into());
            if mtp.is_moe {
                keys.insert("mtp_layers.0.gate.weight".into());
                if self.moe.use_load_balancing_bias {
                    keys.insert("mtp_layers.0.router_biases".into());
                }
                keys.insert("mtp_layers.0.routed_expert_down_proj.weight".into());
                if self.moe.expert_latent_rms_norm {
                    keys.insert("mtp_layers.0.routed_expert_norm.weight".into());
                }
                keys.insert("mtp_layers.0.routed_expert_up_proj.weight".into());
                if mtp.shortcut_moe {
                    keys.insert("mtp_layers.0.shortcut_moe_pre_norm.weight".into());
                }
                for proj in ["w1", "w2"] {
                    keys.insert(format!("mtp_layers.0.shared_experts.{proj}.weight"));
                    if has_qscale {
                        keys.insert(format!("mtp_layers.0.shared_experts.{proj}.qscale_weight"));
                    }
                }
                for e in 0..self.moe.num_experts {
                    keys.insert(format!("mtp_layers.0.experts.{e}.w1.weight"));
                    keys.insert(format!("mtp_layers.0.experts.{e}.w1.weight_scale"));
                    keys.insert(format!("mtp_layers.0.experts.{e}.w2.weight"));
                    keys.insert(format!("mtp_layers.0.experts.{e}.w2.weight_scale"));
                }
            }
        }

        if let Some(vis) = &self.vision {
            keys.insert("vision_encoder.patch_conv.weight".into());
            keys.insert("vision_encoder.ln_pre.weight".into());
            for i in 0..vis.num_hidden_layers {
                for suffix in [
                    "attention.wq.weight",
                    "attention.wk.weight",
                    "attention.wv.weight",
                    "attention.wo.weight",
                    "attention_norm.weight",
                    "ffn_norm.weight",
                    "feed_forward.w1.weight",
                    "feed_forward.w2.weight",
                    "feed_forward.w3.weight",
                ] {
                    keys.insert(format!("vision_encoder.transformer.layers.{i}.{suffix}"));
                }
            }
            if vis.add_pre_mm_projector_layer_norm {
                keys.insert("pre_mm_projector_norm.weight".into());
            }
            keys.insert("patch_merger.merging_layer.weight".into());
            keys.insert("vision_language_adapter.w_in.weight".into());
            keys.insert("vision_language_adapter.w_out.weight".into());
        }

        keys
    }
}
