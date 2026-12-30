//! Typed FFI program descriptors, checked scratch/replay sizing, manifest ABI
//! validation, and C-ABI launch bindings for Mistral 5 NemoChonk (`#972`).
//!
//! Maintained in exact 1:1 lockstep with `python/tools/aot/export_b12x_nemochonk_aot.py`
//! and SparkInfer's `b12x.integration.cuteafd.{nemochonk_gdp, nemochonk_router,
//! nemochonk_attn, native_projection, dense_mxfp8, native_dense}` modules so
//! `cuteafd-family-nemochonk` (`#973`) can bind every coordinator program without drift.
//!
//! Contracts enforced fail-closed:
//! - Ask #301 core view gating: `CORE_VIEW=fp8-compact` (OCP MXFP8 W8A8) is valid on
//!   Nano (`nano`/`nano2`) only and refused fail-closed on Flash (`flash`/`flash2`).
//! - Exact 64-bit (`usize`) checked arithmetic for all pool-scaled, replay, and scratch
//!   extents (zero silent 32-bit or unchecked integer overflow).
//! - Exact operand names, pointer counts, alignment, scalar kinds (including `i64`
//!   `num_cache_pages` on Sparse/Dense MQA), and trailing `live_rows_ptr` placement
//!   on all zero-waste `*_live` decode/verify twins.

use crate::programs::{Program, ProgramSpec, Programs, Scalar, PROGRAM_NAME_MAX};
use crate::CuteafdDeviceBuffer as Buffer;
use cuteafd_core::{BmsPageLayout, GqaBmsKvLayout, GqaRowIntKvLayout};
use std::collections::BTreeSet;
use std::ffi::c_void;

pub mod bms;

pub const FAMILY: &str = "nemochonk";

pub const PAGE_SIZE: usize = 64;
pub const WIDE_STREAMS: usize = 3;
pub const GDP_K_DIM: usize = 128;
pub const GDP_V_DIM: usize = 64;
pub const GDP_HOUSEHOLDER: usize = 3;
pub const GDP_CONV_KERNEL: usize = 4;
pub const GDP_CONV_TAPS: usize = GDP_CONV_KERNEL - 1;
pub const GDP_CONV_PER_HEAD: usize =
    GDP_K_DIM + GDP_HOUSEHOLDER * GDP_K_DIM + GDP_HOUSEHOLDER * GDP_V_DIM; // 704
pub const GDP_IN_PER_HEAD: usize = GDP_CONV_PER_HEAD + GDP_V_DIM + 1 + GDP_HOUSEHOLDER; // 772
pub const GDP_REPLAY_BYTES_PER_HEAD_ROW: usize = GDP_HOUSEHOLDER * GDP_K_DIM * 4
    + GDP_HOUSEHOLDER * GDP_V_DIM * 4
    + (1 + GDP_HOUSEHOLDER) * 4
    + GDP_CONV_PER_HEAD * 2; // 3728

pub const MQA_HEAD_DIM: usize = 256;
pub const MQA_KV_HEADS: usize = 1;
pub const FP8_KV_ROW_BYTES: usize = 528;
pub const BF16_KV_ROW_BYTES: usize = 1024;
pub const MQA_DECODE_SPLITS: usize = 8;
pub const MQA_PREFILL_SPLITS: usize = 1;

pub const INDEX_HEAD_DIM: usize = 128;
pub const INDEX_RECORD_BYTES: usize = INDEX_HEAD_DIM + 4; // 132
pub const INDEX_PAGE_BYTES: usize = PAGE_SIZE * INDEX_RECORD_BYTES; // 8448
pub const INDEX_TOPK: usize = 2048;

pub const NUM_EXPERTS: usize = 512;
pub const EXPERT_TOPK: usize = 10;
pub const ROUTED_SCALE: f64 = 3.16;
pub const VOCAB_SIZE: usize = 262_144;

pub const NORM_EPS: f64 = 1.0e-5;
pub const INDEX_NORM_EPS: f64 = 1.0e-6;
pub const CLAMP_SCALE: f64 = 16.0;
pub const MAX_FORGET: f64 = 0.1;

pub const DECODE_ROWS: usize = 64;
pub const WIDE_DECODE_ROWS: usize = 128;
pub const PREFILL_ROWS: usize = 4096;
pub const HEAD_MAX_ROWS: usize = 128;
pub const DEFAULT_MAX_CONTEXT: usize = 1_048_576;
pub const MAX_SUPPORTED_CONTEXT: usize = 2_097_152;
pub const SCRATCH_ALIGN_BYTES: usize = 1024;
pub const CUDA_MAX_GRID_YZ: usize = 65_535;

const PAGED_INDEX_TILE_BLOCK_Q: usize = 32;
const PAGED_INDEX_TILE_BLOCK_K: usize = 512;
const PAGED_INDEX_SUPERTILE_K_DEFAULT: usize = 32_768;
const INDEXER_SCALE_BYTES: usize = 4;
const INDEXER_MAX_HEADS: usize = 64;
const NARROW_HEAD_FUSED_MAX_HEADS: usize = 8;
const NARROW_HEAD_FUSED_MAX_ROWS: usize = 128;
const NARROW_AOT_GRID_CTAS: usize = 256;
const NARROW_STATE_WORDS: usize = 8;
const MXFP8_WIRE_GRID_CTAS_PER_SM: usize = 4;
const MXFP8_WIRE_GROUPS_PER_WARP: usize = 8;
const MXFP8_WIRE_WARPS_PER_CTA: usize = 8;

#[derive(Debug, thiserror::Error)]
pub enum NemoChonkError {
    #[error("invalid NemoChonk AOT contract: {0}")]
    Invalid(&'static str),
    #[error("invalid NemoChonk AOT contract: {0}")]
    InvalidDetail(String),
    #[error("NemoChonk CORE_VIEW={view} is unsupported on {variant} (Ask #301: Nano-only qscale_weight)")]
    UnsupportedCoreView {
        variant: &'static str,
        view: &'static str,
    },
    #[error("NemoChonk byte/extent arithmetic overflow: {0}")]
    Overflow(&'static str),
    #[error("NemoChonk program: {0}")]
    Program(#[from] anyhow::Error),
}

pub type Result<T> = std::result::Result<T, NemoChonkError>;

// ---------------------------------------------------------------------------
// Core Enums & Static Geometries
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NemoChonkVariant {
    Nano,
    Flash,
}

impl NemoChonkVariant {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nano => "nano",
            Self::Flash => "flash",
        }
    }

    pub const fn hidden(self) -> usize {
        match self {
            Self::Nano => 3072,
            Self::Flash => 5632,
        }
    }

    pub const fn full_gdp_heads(self) -> usize {
        match self {
            Self::Nano => 24,
            Self::Flash => 40,
        }
    }

    pub const fn full_dsa_q_heads(self) -> usize {
        match self {
            Self::Nano => 16,
            Self::Flash => 32,
        }
    }

    pub const fn index_heads(self) -> usize {
        match self {
            Self::Nano => 4,
            Self::Flash => 8,
        }
    }

    pub const fn latent_dim(self) -> usize {
        match self {
            Self::Nano => 768,
            Self::Flash => 1536,
        }
    }

    pub const fn full_dense_inter(self) -> usize {
        match self {
            Self::Nano => 12_288,
            Self::Flash => 22_528,
        }
    }

    pub const fn full_shared_inter(self) -> usize {
        match self {
            Self::Nano => 4096,
            Self::Flash => 7168,
        }
    }

    pub const fn router_bias_space(self) -> NemoChonkRouterBiasSpace {
        match self {
            Self::Nano => NemoChonkRouterBiasSpace::Score,
            Self::Flash => NemoChonkRouterBiasSpace::Logit,
        }
    }

    pub const fn decay_lower_bound(self) -> Option<f64> {
        match self {
            Self::Nano => None,
            Self::Flash => Some(-20.0),
        }
    }

    pub const fn mtp_shortcut_moe(self) -> bool {
        match self {
            Self::Nano => true,
            Self::Flash => false,
        }
    }

    /// Ask #301: only Nano ships `qscale_weight` metadata for opt-in `CORE_VIEW=fp8-compact`.
    pub const fn supports_mxfp8_core(self) -> bool {
        match self {
            Self::Nano => true,
            Self::Flash => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NemoChonkCoreView {
    Original,
    Fp8Compact,
}

impl NemoChonkCoreView {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Fp8Compact => "fp8-compact",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "original" => Ok(Self::Original),
            "fp8-compact" => Ok(Self::Fp8Compact),
            _ => Err(NemoChonkError::Invalid(
                "unsupported NemoChonk core_view; expected original or fp8-compact",
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NemoChonkKvFormat {
    Bf16,
    Fp8,
    I8,
    I8I4,
    // Uniform four-bit K1 bindings are for offline packages only.
    I4,
    // Target sparse readers only. Writers use the distinct open/seal ABI.
    I4m,
    I8I4m,
}

impl NemoChonkKvFormat {
    pub const ALL: [Self; 4] = [Self::Bf16, Self::Fp8, Self::I8, Self::I8I4];

    pub const fn bms(self) -> Option<GqaBmsKvLayout> {
        match self {
            Self::I4m => Some(GqaBmsKvLayout::I4m),
            Self::I8I4m => Some(GqaBmsKvLayout::I8I4m),
            _ => None,
        }
    }

    const fn integer(self) -> Option<GqaRowIntKvLayout> {
        match self {
            Self::Bf16 | Self::Fp8 => None,
            Self::I8 => Some(GqaRowIntKvLayout::I8),
            Self::I8I4 => Some(GqaRowIntKvLayout::I8I4),
            Self::I4 => Some(GqaRowIntKvLayout::I4),
            Self::I4m | Self::I8I4m => Some(self.bms().unwrap().token_rows()),
        }
    }

    const fn program_tag(self) -> &'static str {
        if let Some(layout) = self.bms() {
            return layout.program_tag();
        }
        if let Some(layout) = self.integer() {
            return layout.program_tag();
        }
        self.as_str()
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::I4m | Self::I8I4m => self.bms().unwrap().label(),
            _ => self.integer().unwrap().label(),
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "i8" => Ok(Self::I8),
            "i8:i4" => Ok(Self::I8I4),
            _ => Err(NemoChonkError::Invalid(
                "unsupported NemoChonk kv_format; expected bf16, fp8, i8 or i8:i4",
            )),
        }
    }

    pub const fn row_bytes(self) -> usize {
        match self {
            Self::Bf16 => BF16_KV_ROW_BYTES,
            Self::Fp8 => FP8_KV_ROW_BYTES,
            _ => self
                .integer()
                .unwrap()
                .record_bytes(MQA_KV_HEADS, MQA_HEAD_DIM, MQA_HEAD_DIM),
        }
    }

    pub fn page_bytes(self, page_size: usize) -> Result<usize> {
        if self.integer().is_some() && page_size != PAGE_SIZE {
            return Err(NemoChonkError::Invalid("K1 requires 64-token pages"));
        }
        if page_size == 0 {
            return Err(NemoChonkError::Invalid("KV page_size must be positive"));
        }
        if let Some(layout) = self.bms() {
            return Ok(BmsPageLayout::gqa_rows(layout, MQA_KV_HEADS, MQA_HEAD_DIM, MQA_HEAD_DIM, page_size).stride());
        }
        checked_mul(page_size, self.row_bytes(), "KV page_bytes")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NemoChonkSlotDtype {
    Int32,
    Int64,
}

impl NemoChonkSlotDtype {
    pub const ALL: [Self; 2] = [Self::Int32, Self::Int64];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Int32 => "int32",
            Self::Int64 => "int64",
        }
    }

    pub const fn name_suffix(self) -> &'static str {
        match self {
            Self::Int32 => "",
            Self::Int64 => "_i64",
        }
    }

    pub const fn bytes(self) -> usize {
        match self {
            Self::Int32 => 4,
            Self::Int64 => 8,
        }
    }

    pub const fn align(self) -> usize {
        self.bytes()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NemoChonkMqaMode {
    Decode,
    Prefill,
}

impl NemoChonkMqaMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Prefill => "prefill",
        }
    }

    pub const fn default_splits(self) -> usize {
        match self {
            Self::Decode => MQA_DECODE_SPLITS,
            Self::Prefill => MQA_PREFILL_SPLITS,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NemoChonkSelectionMode {
    Sparse,
    Dense,
}

impl NemoChonkSelectionMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sparse => "sparse",
            Self::Dense => "dense",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NemoChonkIndexSpace {
    Logical,
    Physical,
}

impl NemoChonkIndexSpace {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Logical => "logical",
            Self::Physical => "physical",
        }
    }

    pub const fn name_suffix(self) -> &'static str {
        match self {
            Self::Logical => "",
            Self::Physical => "_physical",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NemoChonkRouterBiasSpace {
    Score,
    Logit,
}

impl NemoChonkRouterBiasSpace {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Score => "score",
            Self::Logit => "logit",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NemoChonkProjectionOutput {
    Bf16,
    F32,
}

impl NemoChonkProjectionOutput {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }

    pub const fn torch_dtype(self) -> &'static str {
        match self {
            Self::Bf16 => "torch.bfloat16",
            Self::F32 => "torch.float32",
        }
    }

    pub const fn name_suffix(self) -> &'static str {
        match self {
            Self::Bf16 => "",
            Self::F32 => "_f32",
        }
    }

    pub const fn bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemoChonkGeometry {
    variant: NemoChonkVariant,
    tp: usize,
}

impl NemoChonkGeometry {
    pub const NANO: Self = Self {
        variant: NemoChonkVariant::Nano,
        tp: 1,
    };
    pub const NANO_TP2: Self = Self {
        variant: NemoChonkVariant::Nano,
        tp: 2,
    };
    pub const FLASH: Self = Self {
        variant: NemoChonkVariant::Flash,
        tp: 1,
    };
    pub const FLASH_TP2: Self = Self {
        variant: NemoChonkVariant::Flash,
        tp: 2,
    };
    pub const ALL: [Self; 4] = [Self::NANO, Self::NANO_TP2, Self::FLASH, Self::FLASH_TP2];

    pub fn new(variant: NemoChonkVariant, tp: usize) -> Result<Self> {
        if !matches!(tp, 1 | 2) {
            return Err(NemoChonkError::Invalid("NemoChonk tp must be 1 or 2"));
        }
        Ok(Self { variant, tp })
    }

    pub const fn variant(&self) -> NemoChonkVariant {
        self.variant
    }

    pub const fn tp(&self) -> usize {
        self.tp
    }

    pub fn from_name(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "nano" => Ok(Self::NANO),
            "nano2" => Ok(Self::NANO_TP2),
            "flash" => Ok(Self::FLASH),
            "flash2" => Ok(Self::FLASH_TP2),
            _ => Err(NemoChonkError::Invalid(
                "unsupported NemoChonk geometry; expected nano, nano2, flash, or flash2",
            )),
        }
    }

    pub const fn name(self) -> &'static str {
        match (self.variant, self.tp) {
            (NemoChonkVariant::Nano, 1) => "nano",
            (NemoChonkVariant::Nano, 2) => "nano2",
            (NemoChonkVariant::Flash, 1) => "flash",
            (NemoChonkVariant::Flash, 2) => "flash2",
            _ => "unknown",
        }
    }

    pub const fn hidden(self) -> usize {
        self.variant.hidden()
    }

    pub const fn gdp_heads(self) -> usize {
        self.variant.full_gdp_heads() / self.tp
    }

    pub const fn gdp_conv_width(self) -> usize {
        self.gdp_heads() * GDP_CONV_PER_HEAD
    }

    pub const fn gdp_value_width(self) -> usize {
        self.gdp_heads() * GDP_V_DIM
    }

    pub const fn gdp_in_width(self) -> usize {
        self.gdp_heads() * GDP_IN_PER_HEAD
    }

    pub const fn gdp_beta_width(self) -> usize {
        self.gdp_heads() * GDP_HOUSEHOLDER
    }

    pub const fn index_heads(self) -> usize {
        self.variant.index_heads()
    }

    pub const fn latent_dim(self) -> usize {
        self.variant.latent_dim()
    }

    pub const fn dense_inter(self) -> usize {
        self.variant.full_dense_inter() / self.tp
    }

    pub const fn shared_inter(self) -> usize {
        self.variant.full_shared_inter() / self.tp
    }

    pub const fn full_shared_inter(self) -> usize {
        self.variant.full_shared_inter()
    }

    pub fn dsa_q_heads_list(self) -> Vec<usize> {
        let full = self.variant.full_dsa_q_heads();
        if self.tp == 2 {
            vec![full / 2, full]
        } else {
            vec![full]
        }
    }

    pub fn clamped_relu2_widths(self) -> Vec<usize> {
        let mut set = BTreeSet::new();
        set.insert(self.dense_inter());
        set.insert(self.shared_inter());
        set.insert(self.full_shared_inter());
        set.into_iter().collect()
    }

    pub const fn rmsnorm_widths(self) -> [usize; 2] {
        [self.latent_dim(), self.hidden()]
    }

    pub const fn router_bias_space(self) -> NemoChonkRouterBiasSpace {
        self.variant.router_bias_space()
    }

    pub const fn decay_lower_bound(self) -> Option<f64> {
        self.variant.decay_lower_bound()
    }

    pub const fn supports_mxfp8_core(self) -> bool {
        self.variant.supports_mxfp8_core()
    }

    /// Ask #301 validation: rejects `Fp8Compact` fail-closed on Flash / Flash2.
    pub fn validate_core_view(self, view: NemoChonkCoreView) -> Result<()> {
        if view == NemoChonkCoreView::Fp8Compact && !self.supports_mxfp8_core() {
            return Err(NemoChonkError::UnsupportedCoreView {
                variant: self.name(),
                view: view.as_str(),
            });
        }
        Ok(())
    }

    /// Resolve a CLI-style `core_view` (`"original"`, `"fp8-compact"`, or `"all"`).
    pub fn resolve_core_views(self, core_view: &str) -> Result<Vec<NemoChonkCoreView>> {
        match core_view.trim().to_ascii_lowercase().as_str() {
            "original" => Ok(vec![NemoChonkCoreView::Original]),
            "fp8-compact" => {
                self.validate_core_view(NemoChonkCoreView::Fp8Compact)?;
                Ok(vec![NemoChonkCoreView::Fp8Compact])
            }
            "all" => {
                if self.supports_mxfp8_core() {
                    Ok(vec![
                        NemoChonkCoreView::Original,
                        NemoChonkCoreView::Fp8Compact,
                    ])
                } else {
                    Ok(vec![NemoChonkCoreView::Original])
                }
            }
            _ => Err(NemoChonkError::Invalid(
                "unsupported NemoChonk core_view; expected original, fp8-compact, or all",
            )),
        }
    }

    /// Sorted deduplicated `(K, N, output)` BF16 core projection shapes, matching
    /// `export_b12x_nemochonk_aot.py:bf16_projection_shapes`.
    pub fn bf16_projection_shapes(self) -> Vec<(usize, usize, NemoChonkProjectionOutput)> {
        let d = self.hidden();
        let mut shapes = BTreeSet::new();

        // GDP projections
        shapes.insert((d, self.gdp_conv_width(), NemoChonkProjectionOutput::Bf16));
        shapes.insert((d, self.gdp_value_width(), NemoChonkProjectionOutput::Bf16));
        shapes.insert((self.gdp_value_width(), d, NemoChonkProjectionOutput::Bf16));
        if self.tp == 2 {
            shapes.insert((self.gdp_value_width(), d, NemoChonkProjectionOutput::F32));
        }

        // DSA MQA projections
        let dsa_heads = self.dsa_q_heads_list();
        let max_dsa_heads = dsa_heads.iter().copied().max().unwrap_or(0);
        for h_q in dsa_heads {
            let q_dim = h_q * MQA_HEAD_DIM;
            shapes.insert((d, q_dim, NemoChonkProjectionOutput::Bf16));
            shapes.insert((q_dim, d, NemoChonkProjectionOutput::Bf16));
            if self.tp == 2 && h_q < max_dsa_heads {
                shapes.insert((q_dim, d, NemoChonkProjectionOutput::F32));
            }
        }
        shapes.insert((d, MQA_KV_HEADS * MQA_HEAD_DIM, NemoChonkProjectionOutput::Bf16));

        // DSA FP8 indexer projections (`wk` alone for the KV-only unit; standalone `weights_proj`
        // when `wk` is quantized as native FITQ 2.0 dense trellis).
        shapes.insert((
            d,
            self.index_heads() * INDEX_HEAD_DIM,
            NemoChonkProjectionOutput::Bf16,
        ));
        shapes.insert((d, INDEX_HEAD_DIM, NemoChonkProjectionOutput::Bf16));
        shapes.insert((d, self.index_heads(), NemoChonkProjectionOutput::Bf16));

        // Dense & shared FFN projections
        shapes.insert((d, self.dense_inter(), NemoChonkProjectionOutput::Bf16));
        shapes.insert((self.dense_inter(), d, NemoChonkProjectionOutput::Bf16));
        shapes.insert((d, self.shared_inter(), NemoChonkProjectionOutput::Bf16));
        shapes.insert((self.shared_inter(), d, NemoChonkProjectionOutput::Bf16));
        if self.tp == 2 {
            shapes.insert((self.dense_inter(), d, NemoChonkProjectionOutput::F32));
            shapes.insert((self.shared_inter(), d, NemoChonkProjectionOutput::F32));
            shapes.insert((d, self.full_shared_inter(), NemoChonkProjectionOutput::Bf16));
            shapes.insert((self.full_shared_inter(), d, NemoChonkProjectionOutput::Bf16));
        }

        // Standalone router gate (FP32 logits, when `routed_expert_down_proj` is quantized)
        // and LatentMoE up projection.
        shapes.insert((d, NUM_EXPERTS, NemoChonkProjectionOutput::F32));
        shapes.insert((self.latent_dim(), d, NemoChonkProjectionOutput::Bf16));

        // LM head (F32)
        shapes.insert((d, VOCAB_SIZE, NemoChonkProjectionOutput::F32));

        // MTP linear [D, 2*D]
        shapes.insert((2 * d, d, NemoChonkProjectionOutput::Bf16));

        shapes.into_iter().collect()
    }

    /// Pairs of BF16 projections that read the same rows, one launch each, matching
    /// `export_b12x_nemochonk_aot.py:bf16_pairs`.
    pub fn bf16_pairs(self) -> [NemoChonkBf16Pair; 3] {
        [self.gdp_scalar_pair(), self.index_pair(), self.route_pair()]
    }

    /// GDP `w_decay` and `w_beta`.
    pub fn gdp_scalar_pair(self) -> NemoChonkBf16Pair {
        NemoChonkBf16Pair {
            input_features: self.hidden(),
            output_features: [self.gdp_heads(), self.gdp_beta_width()],
            outputs: [NemoChonkProjectionOutput::Bf16; 2],
            split_k: true,
        }
    }

    /// DSA indexer `wk` and `weights_proj`.
    pub fn index_pair(self) -> NemoChonkBf16Pair {
        NemoChonkBf16Pair {
            input_features: self.hidden(),
            output_features: [INDEX_HEAD_DIM, self.index_heads()],
            outputs: [NemoChonkProjectionOutput::Bf16; 2],
            split_k: true,
        }
    }

    /// Router gate (F32 logits) and LatentMoE `down_proj`.
    pub fn route_pair(self) -> NemoChonkBf16Pair {
        NemoChonkBf16Pair {
            input_features: self.hidden(),
            output_features: [NUM_EXPERTS, self.latent_dim()],
            outputs: [NemoChonkProjectionOutput::F32, NemoChonkProjectionOutput::Bf16],
            split_k: false,
        }
    }

    /// Sorted deduplicated `(K, N)` MXFP8 shapes for Ask #301 Nano `fp8-compact`.
    /// Fails closed on Flash / Flash2.
    pub fn mxfp8_projection_shapes(self) -> Result<Vec<(usize, usize)>> {
        self.validate_core_view(NemoChonkCoreView::Fp8Compact)?;
        let d = self.hidden();
        let mut shapes = BTreeSet::new();

        for h_q in self.dsa_q_heads_list() {
            let q_dim = h_q * MQA_HEAD_DIM;
            shapes.insert((d, q_dim));
            shapes.insert((q_dim, d));
        }
        shapes.insert((d, MQA_KV_HEADS * MQA_HEAD_DIM));
        shapes.insert((d, self.index_heads() * INDEX_HEAD_DIM));
        shapes.insert((d, self.dense_inter()));
        shapes.insert((self.dense_inter(), d));
        shapes.insert((d, self.shared_inter()));
        shapes.insert((self.shared_inter(), d));
        if self.tp == 2 {
            shapes.insert((d, self.full_shared_inter()));
            shapes.insert((self.full_shared_inter(), d));
        }
        shapes.insert((2 * d, d));

        Ok(shapes.into_iter().collect())
    }

    /// Widths requiring `f32_narrow_pack` for this geometry and resolved core views.
    pub fn f32_narrow_pack_widths(self, views: &[NemoChonkCoreView]) -> Result<Vec<usize>> {
        let mut widths = BTreeSet::new();
        widths.insert(self.hidden());
        if views.contains(&NemoChonkCoreView::Fp8Compact) {
            for (_k, n) in self.mxfp8_projection_shapes()? {
                widths.insert(n);
            }
        }
        Ok(widths.into_iter().collect())
    }

    /// Complete deterministic sorted program inventory for one geometry, byte-for-byte
    /// identical to `export_b12x_nemochonk_aot.py:plan_programs`.
    #[allow(clippy::too_many_arguments)]
    pub fn program_names(
        self,
        kv_formats: &[NemoChonkKvFormat],
        core_view: &str,
        decode_rows: &[usize],
        prefill_rows: usize,
        include_live: bool,
        include_projections: bool,
        include_gdp_full: bool,
        include_dense_mqa: bool,
    ) -> Result<Vec<String>> {
        inventory_program_names(
            &[self],
            kv_formats,
            core_view,
            decode_rows,
            prefill_rows,
            include_live,
            include_projections,
            include_gdp_full,
            include_dense_mqa,
        )
    }
}

/// Complete deduplicated sorted program inventory across one or more NemoChonk geometries,
/// guaranteed 1:1 identical to `export_b12x_nemochonk_aot.py:plan_programs`.
#[allow(clippy::too_many_arguments)]
pub fn inventory_program_names(
    geometries: &[NemoChonkGeometry],
    kv_formats: &[NemoChonkKvFormat],
    core_view: &str,
    decode_rows: &[usize],
    prefill_rows: usize,
    include_live: bool,
    include_projections: bool,
    include_gdp_full: bool,
    include_dense_mqa: bool,
) -> Result<Vec<String>> {
    if geometries.is_empty() {
        return Err(NemoChonkError::Invalid("geometries must not be empty"));
    }
    if kv_formats.is_empty() {
        return Err(NemoChonkError::Invalid("kv_formats must not be empty"));
    }
    if decode_rows.is_empty()
        || decode_rows
            .iter()
            .any(|&r| !matches!(r, DECODE_ROWS | WIDE_DECODE_ROWS))
    {
        return Err(NemoChonkError::Invalid(
            "decode_rows entries must be 64 or 128",
        ));
    }
    if !(1..=PREFILL_ROWS).contains(&prefill_rows) {
        return Err(NemoChonkError::Invalid(
            "prefill_rows must be in 1..=4096",
        ));
    }
    let mut resolved = Vec::with_capacity(geometries.len());
    for &geom in geometries {
        resolved.push((geom, geom.resolve_core_views(core_view)?));
    }

    let mut names = BTreeSet::new();
    let mut insert = |name: String, live: bool| {
        if live {
            names.insert(crate::live_program_name(&name));
        }
        names.insert(name);
    };

    for (geom, views) in resolved {
        let has_fp8_compact = views.contains(&NemoChonkCoreView::Fp8Compact);
        let gdp = NemoChonkGdpDescriptor::from_geometry(geom);
        let wr = NemoChonkWideResidualDescriptor::from_geometry(geom);
        let idx = NemoChonkIndexerDescriptor::from_geometry(geom);
        let router = NemoChonkRouterDescriptor::from_geometry(geom);

        // 1. GDP core, commit, optional full
        for &cap in decode_rows {
            insert(gdp.core_program_name(cap, false)?, include_live);
            insert(gdp.commit_program_name(cap)?, false);
            if include_gdp_full {
                insert(gdp.full_program_name(cap, false)?, include_live);
            }
        }
        insert(gdp.core_program_name(prefill_rows, false)?, false);
        if include_gdp_full {
            insert(gdp.full_program_name(prefill_rows, false)?, false);
        }

        // 2. Wide residual + MTP add_rmsnorm
        for has_extra in [false, true] {
            insert(wr.write_program_name(has_extra, false), include_live);
            insert(wr.add_rmsnorm_program_name(has_extra, false), include_live);
        }
        let quant_modes: &[bool] = if has_fp8_compact {
            &[false, true]
        } else {
            &[false]
        };
        for dual_read in [false, true] {
            for &quantize in quant_modes {
                insert(
                    wr.read_norm_program_name(dual_read, quantize, false)?,
                    include_live,
                );
                for has_extra in [false, true] {
                    insert(
                        wr.write_read_norm_program_name(has_extra, dual_read, quantize, false)?,
                        include_live,
                    );
                }
            }
        }

        // 3. DSA FP8 Indexer
        insert(idx.layernorm_program_name(false), include_live);
        insert(idx.q_quant_program_name(false), include_live);
        for slot_dtype in NemoChonkSlotDtype::ALL {
            insert(idx.k_write_program_name(slot_dtype, false), include_live);
        }
        for &cap in decode_rows {
            insert(
                idx.topk_program_name(NemoChonkMqaMode::Decode, cap, NemoChonkIndexSpace::Logical, false)?,
                include_live,
            );
        }
        insert(
            idx.topk_program_name(
                NemoChonkMqaMode::Prefill,
                prefill_rows,
                NemoChonkIndexSpace::Logical,
                false,
            )?,
            false,
        );

        // 4. NoPE Sparse (/ optional Dense) MQA & KV cache write
        for &kv_fmt in kv_formats {
            let sel_modes: &[NemoChonkSelectionMode] = if include_dense_mqa && kv_fmt.integer().is_none() {
                &[NemoChonkSelectionMode::Sparse, NemoChonkSelectionMode::Dense]
            } else {
                &[NemoChonkSelectionMode::Sparse]
            };
            for slot_dtype in NemoChonkSlotDtype::ALL {
                insert(
                    NemoChonkMqaDescriptor::kv_write_program_name(
                        kv_fmt,
                        PAGE_SIZE,
                        slot_dtype,
                        false,
                    )?,
                    include_live,
                );
            }
            for h_q in geom.dsa_q_heads_list() {
                let mqa = NemoChonkMqaDescriptor::new(h_q, kv_fmt, PAGE_SIZE, INDEX_TOPK)?;
                for &sel in sel_modes {
                    for &cap in decode_rows {
                        insert(
                            mqa.attention_program_name(NemoChonkMqaMode::Decode, sel, cap, false)?,
                            include_live,
                        );
                    }
                    insert(
                        mqa.attention_program_name(
                            NemoChonkMqaMode::Prefill,
                            sel,
                            prefill_rows,
                            false,
                        )?,
                        false,
                    );
                }
            }
        }

        // 5. Router, RMSNorm, Expert input MXFP8 wire quant
        insert(router.router_program_name(false), include_live);
        for norm_h in geom.rmsnorm_widths() {
            insert(
                NemoChonkRouterDescriptor::rmsnorm_program_name(norm_h, false)?,
                include_live,
            );
        }
        insert(router.expert_input_quant_program_name(false)?, include_live);

        // 6. Dense & shared clamped_relu2
        for w in geom.clamped_relu2_widths() {
            let act = NemoChonkClampedRelu2Descriptor::new(w)?;
            insert(act.program_name(false), include_live);
        }

        // 7. Projections (BF16 + Nano-only MXFP8 + f32_narrow_pack)
        if include_projections {
            for (k, n, output) in geom.bf16_projection_shapes() {
                let is_lm_head = n == VOCAB_SIZE;
                insert(
                    NemoChonkProjectionDescriptor::bf16_program_name(k, n, output, false)?,
                    include_live && !is_lm_head,
                );
            }
            for pair in geom.bf16_pairs() {
                insert(pair.program_name(), false);
            }
            if has_fp8_compact {
                let mxfp8_shapes = geom.mxfp8_projection_shapes()?;
                let mut quant_ks = BTreeSet::new();
                for (k, n) in mxfp8_shapes {
                    quant_ks.insert(k);
                    insert(
                        NemoChonkProjectionDescriptor::mxfp8_program_name(k, n, false)?,
                        include_live,
                    );
                }
                for k in quant_ks {
                    insert(
                        NemoChonkProjectionDescriptor::mxfp8_quant_program_name(k, false)?,
                        include_live,
                    );
                }
            }
            for w in geom.f32_narrow_pack_widths(&views)? {
                insert(
                    NemoChonkProjectionDescriptor::f32_narrow_pack_program_name(w, false)?,
                    include_live,
                );
            }
        }
    }

    Ok(names.into_iter().collect())
}

// ---------------------------------------------------------------------------
// Checked Arithmetic, Scratch Sizing, and Replay Layouts
// ---------------------------------------------------------------------------

pub fn checked_align_up(value: usize, align: usize) -> Result<usize> {
    if align == 0 {
        return Err(NemoChonkError::Invalid("alignment must be positive"));
    }
    value
        .div_ceil(align)
        .checked_mul(align)
        .ok_or(NemoChonkError::Overflow("align_up"))
}

fn checked_mul(a: usize, b: usize, what: &'static str) -> Result<usize> {
    a.checked_mul(b).ok_or(NemoChonkError::Overflow(what))
}

fn checked_add(a: usize, b: usize, what: &'static str) -> Result<usize> {
    a.checked_add(b).ok_or(NemoChonkError::Overflow(what))
}

fn checked_prod(factors: &[usize], what: &'static str) -> Result<usize> {
    factors
        .iter()
        .try_fold(1usize, |acc, &f| acc.checked_mul(f))
        .ok_or(NemoChonkError::Overflow(what))
}

/// Byte offsets of one NemoChonk GDP layer's speculative verify replay record,
/// matching `b12x.integration.cuteafd.nemochonk_gdp.gdp_replay_layout` verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpReplayLayout {
    pub k: usize,
    pub v: usize,
    pub gates: usize,
    pub proj: usize,
    pub bytes: usize,
}

pub fn gdp_replay_layout(heads: usize, replay_rows: usize) -> Result<GdpReplayLayout> {
    if heads == 0 || replay_rows == 0 {
        return Err(NemoChonkError::Invalid(
            "GDP replay layout requires positive heads and replay_rows",
        ));
    }
    let channels = checked_mul(heads, GDP_CONV_PER_HEAD, "GDP conv channels")?;
    let k = 0usize;
    let k_bytes = checked_prod(
        &[replay_rows, heads, GDP_HOUSEHOLDER, GDP_K_DIM, 4],
        "GDP replay k",
    )?;
    let v = k_bytes;
    let v_bytes = checked_prod(
        &[replay_rows, heads, GDP_HOUSEHOLDER, GDP_V_DIM, 4],
        "GDP replay v",
    )?;
    let gates = checked_add(v, v_bytes, "GDP replay gates offset")?;
    let gates_bytes = checked_prod(
        &[replay_rows, heads, 1 + GDP_HOUSEHOLDER, 4],
        "GDP replay gates",
    )?;
    let proj = checked_add(gates, gates_bytes, "GDP replay proj offset")?;
    let proj_bytes = checked_prod(&[replay_rows, channels, 2], "GDP replay proj")?;
    let total = checked_add(proj, proj_bytes, "GDP replay total")?;
    let bytes = checked_align_up(total, SCRATCH_ALIGN_BYTES)?;
    Ok(GdpReplayLayout {
        k,
        v,
        gates,
        proj,
        bytes,
    })
}

/// Scratch bytes for projection-free `compile_nemochonk_gdp_core_aot`, matching
/// `b12x.integration.cuteafd.nemochonk_gdp.gdp_core_scratch_bytes` verbatim.
pub fn gdp_core_scratch_bytes(heads: usize, rows: usize) -> Result<usize> {
    if heads == 0 {
        return Err(NemoChonkError::Invalid("GDP heads must be positive"));
    }
    let rows = rows.max(1);
    let conv_w = checked_mul(heads, GDP_CONV_PER_HEAD, "GDP conv_width")?;
    let val_w = checked_mul(heads, GDP_V_DIM, "GDP value_width")?;
    let qkv_bytes = checked_align_up(
        checked_prod(&[rows, conv_w, 2], "GDP core qkv scratch")?,
        SCRATCH_ALIGN_BYTES,
    )?;
    let o_bytes = checked_align_up(
        checked_prod(&[rows, val_w, 2], "GDP core o scratch")?,
        SCRATCH_ALIGN_BYTES,
    )?;
    checked_add(qkv_bytes, o_bytes, "GDP core scratch total")
}

/// Scratch bytes for full-layer `compile_nemochonk_gdp_aot`, matching
/// `b12x.integration.cuteafd.nemochonk_gdp.gdp_scratch_bytes` verbatim.
pub fn gdp_full_scratch_bytes(heads: usize, rows: usize) -> Result<usize> {
    if heads == 0 {
        return Err(NemoChonkError::Invalid("GDP heads must be positive"));
    }
    let rows = rows.max(1);
    let in_w = checked_mul(heads, GDP_IN_PER_HEAD, "GDP in_width")?;
    let conv_w = checked_mul(heads, GDP_CONV_PER_HEAD, "GDP conv_width")?;
    let val_w = checked_mul(heads, GDP_V_DIM, "GDP value_width")?;
    let proj_bytes = checked_align_up(
        checked_prod(&[rows, in_w, 2], "GDP full proj scratch")?,
        SCRATCH_ALIGN_BYTES,
    )?;
    let qkv_bytes = checked_align_up(
        checked_prod(&[rows, conv_w, 2], "GDP full qkv scratch")?,
        SCRATCH_ALIGN_BYTES,
    )?;
    let o_bytes = checked_align_up(
        checked_prod(&[rows, val_w, 2], "GDP full o scratch")?,
        SCRATCH_ALIGN_BYTES,
    )?;
    let two_o = checked_mul(2, o_bytes, "GDP full o+y scratch")?;
    let sum = checked_add(proj_bytes, qkv_bytes, "GDP full scratch subtotal")?;
    checked_add(sum, two_o, "GDP full scratch total")
}

const fn uses_narrow_fused_decode(
    num_heads: usize,
    max_rows: usize,
    mode: NemoChonkMqaMode,
    topk: usize,
) -> bool {
    matches!(mode, NemoChonkMqaMode::Decode)
        && max_rows > 0
        && max_rows <= NARROW_HEAD_FUSED_MAX_ROWS
        && num_heads > 0
        && num_heads <= NARROW_HEAD_FUSED_MAX_HEADS
        && matches!(topk, 512 | 1024 | 2048)
}

fn index_topk_supertile_tokens(
    num_heads: usize,
    max_pages: usize,
    mode: NemoChonkMqaMode,
    topk: usize,
) -> Result<usize> {
    let capacity_tokens = checked_mul(max_pages, PAGE_SIZE, "index_topk capacity_tokens")?;
    let default_tokens = if mode == NemoChonkMqaMode::Prefill
        && num_heads == INDEXER_MAX_HEADS
        && topk <= 1024
    {
        let base = PAGED_INDEX_SUPERTILE_K_DEFAULT;
        let complete_chunks = capacity_tokens / base;
        if complete_chunks > 0 && !capacity_tokens.is_multiple_of(base) {
            let balanced = checked_align_up(
                capacity_tokens.div_ceil(complete_chunks),
                PAGED_INDEX_TILE_BLOCK_K,
            )?;
            if balanced * 8 <= base * 9 {
                balanced
            } else {
                base
            }
        } else {
            base
        }
    } else {
        PAGED_INDEX_SUPERTILE_K_DEFAULT
    };
    let capacity_aligned = checked_align_up(capacity_tokens, PAGED_INDEX_TILE_BLOCK_K)?;
    Ok(default_tokens.min(capacity_aligned.max(PAGED_INDEX_TILE_BLOCK_K)))
}

/// Checked scratch bytes for `compile_nemochonk_index_topk_aot`, matching
/// `b12x.integration.cuteafd.nemochonk_attn.nemochonk_index_topk_scratch_bytes`
/// byte-for-byte for all NemoChonk DSA geometries (`page_size=64`,
/// `1 <= num_heads <= 64`, `topk in {512, 1024, 2048}`):
///
/// - Narrow-head decode (`mode == Decode`, `1 <= num_heads <= 8`, `max_rows <= 128`, `#970`):
///   compact context-independent fused layout (`4,196,352 B` @ `m64` / `4,198,400 B` @ `m128`
///   for `topk = 2048`).
/// - Wide-head decode (`num_heads > 8` or `max_rows > 128`) and all prefill:
///   deterministic tiled layout matching `_nemochonk_prepared_indexer_layout`.
pub fn index_topk_scratch_bytes(
    num_heads: usize,
    max_rows: usize,
    max_pages: usize,
    mode: NemoChonkMqaMode,
    topk: usize,
) -> Result<usize> {
    if num_heads == 0 || num_heads > INDEXER_MAX_HEADS {
        return Err(NemoChonkError::Invalid(
            "index_topk scratch requires num_heads in 1..=64",
        ));
    }
    if max_rows == 0 || max_pages == 0 {
        return Err(NemoChonkError::Invalid(
            "index_topk scratch requires positive max_rows and max_pages",
        ));
    }
    if !matches!(topk, 512 | 1024 | 2048) {
        return Err(NemoChonkError::Invalid(
            "NemoChonk index_topk topk must be 512, 1024, or 2048",
        ));
    }
    checked_mul(max_pages, PAGE_SIZE, "index_topk capacity_tokens")?;
    if uses_narrow_fused_decode(num_heads, max_rows, mode, topk) {
        let pack_bytes = checked_prod(
            &[NARROW_AOT_GRID_CTAS, topk, 4],
            "index_topk narrow fused pack",
        )?;
        let state_bytes = checked_prod(
            &[max_rows, NARROW_STATE_WORDS, 4],
            "index_topk narrow fused merge_state",
        )?;
        let mut cursor = 0usize;
        let mut bump = |bytes: usize, what: &'static str| -> Result<()> {
            cursor = checked_add(cursor, bytes, what)?;
            cursor = checked_align_up(cursor, SCRATCH_ALIGN_BYTES)?;
            Ok(())
        };
        bump(pack_bytes, "index_topk narrow fused pack_values")?;
        bump(pack_bytes, "index_topk narrow fused pack_indices")?;
        bump(state_bytes, "index_topk narrow fused merge_state")?;
        return Ok(cursor);
    }

    let supertile_tokens = index_topk_supertile_tokens(num_heads, max_pages, mode, topk)?;
    let supertile_pages = (supertile_tokens / PAGE_SIZE).max(1);
    let max_chunks = max_pages.div_ceil(supertile_pages).max(1);
    let num_q_tiles = max_rows.div_ceil(PAGED_INDEX_TILE_BLOCK_Q);
    let num_k_tiles = supertile_tokens / PAGED_INDEX_TILE_BLOCK_K;
    let tile_logits_elems = checked_prod(
        &[
            num_q_tiles,
            num_k_tiles,
            PAGED_INDEX_TILE_BLOCK_Q,
            PAGED_INDEX_TILE_BLOCK_K,
        ],
        "index_topk tile_logits elements",
    )?
    .max(1);

    let gather_k_rows = match mode {
        NemoChonkMqaMode::Prefill => supertile_tokens,
        NemoChonkMqaMode::Decode => 0,
    };
    let fold_carry_chunks = if max_chunks > 1 { 2usize } else { 0usize };

    let mut cursor = 0usize;
    let mut bump = |bytes: usize, what: &'static str| -> Result<()> {
        cursor = checked_add(cursor, bytes, what)?;
        cursor = checked_align_up(cursor, SCRATCH_ALIGN_BYTES)?;
        Ok(())
    };

    bump(
        checked_mul(gather_k_rows, INDEX_HEAD_DIM, "index_topk gather_k_quant")?,
        "index_topk gather_k_quant",
    )?;
    bump(
        checked_mul(
            gather_k_rows,
            INDEXER_SCALE_BYTES,
            "index_topk gather_k_scale",
        )?,
        "index_topk gather_k_scale",
    )?;
    let row_i32 = checked_mul(max_rows, 4, "index_topk row lengths")?;
    bump(row_i32, "index_topk contiguous_lengths")?;
    bump(row_i32, "index_topk runtime_lengths")?;
    bump(
        checked_mul(tile_logits_elems, 4, "index_topk tile_logits")?,
        "index_topk tile_logits",
    )?;
    let row_topk_bytes = checked_prod(&[max_rows, topk, 4], "index_topk row topk")?;
    bump(row_topk_bytes, "index_topk topk_values")?;
    bump(row_topk_bytes, "index_topk topk_indices")?;
    let carry_bytes = checked_mul(fold_carry_chunks, row_topk_bytes, "index_topk fold carry")?;
    bump(carry_bytes, "index_topk candidate_values")?;
    bump(carry_bytes, "index_topk candidate_indices")?;
    bump(4, "index_topk active_width")?;
    Ok(cursor.max(SCRATCH_ALIGN_BYTES))
}

/// Checked scratch bytes for `compile_nemochonk_sparse_mqa_aot`, matching
/// `b12x.integration.cuteafd.nemochonk_attn.nemochonk_sparse_mqa_scratch_bytes` verbatim.
/// Returns `0` when `num_splits == 1` (prefill direct output).
pub fn sparse_mqa_scratch_bytes(
    num_q_heads: usize,
    max_rows: usize,
    mode: NemoChonkMqaMode,
    num_splits: Option<usize>,
) -> Result<usize> {
    if num_q_heads == 0 || num_q_heads > 128 {
        return Err(NemoChonkError::Invalid(
            "sparse_mqa num_q_heads must be in 1..=128",
        ));
    }
    if max_rows == 0 {
        return Err(NemoChonkError::Invalid(
            "sparse_mqa max_rows must be positive",
        ));
    }
    let splits = num_splits.unwrap_or_else(|| mode.default_splits());
    if splits == 0 || splits > CUDA_MAX_GRID_YZ {
        return Err(NemoChonkError::Invalid(
            "sparse_mqa num_splits must be in 1..=65535",
        ));
    }
    if splits <= 1 {
        return Ok(0);
    }
    let pout_bytes = checked_prod(
        &[max_rows, splits, num_q_heads, MQA_HEAD_DIM, 4],
        "sparse_mqa partial_out",
    )?;
    let plse_offset = checked_align_up(pout_bytes, SCRATCH_ALIGN_BYTES)?;
    let plse_bytes = checked_prod(&[max_rows, splits, num_q_heads, 4], "sparse_mqa partial_lse")?;
    let total = checked_add(plse_offset, plse_bytes, "sparse_mqa scratch total")?;
    checked_align_up(total, SCRATCH_ALIGN_BYTES)
}

/// Checked reusable MXFP8 activation record bytes for `dense_mxfp8` (Ask #301 Nano `fp8-compact`).
pub fn dense_mxfp8_record_bytes(rows: usize, input_features: usize) -> Result<usize> {
    if rows == 0 || input_features == 0 || !input_features.is_multiple_of(128) {
        return Err(NemoChonkError::Invalid(
            "dense_mxfp8 record_bytes requires positive rows and 128-aligned input_features",
        ));
    }
    checked_prod(
        &[rows.div_ceil(16), input_features / 32, 528],
        "dense_mxfp8 record_bytes",
    )
}

/// Wire row bytes for `compile_nemochonk_expert_input_quant_aot` (`H + H/32`: 792 Nano, 1584 Flash).
pub fn expert_input_quant_row_bytes(hidden: usize) -> Result<usize> {
    if hidden == 0 || !hidden.is_multiple_of(128) {
        return Err(NemoChonkError::Invalid(
            "expert_input_quant hidden must be a positive multiple of 128",
        ));
    }
    checked_add(hidden, hidden / 32, "expert_input_quant row_bytes")
}

/// Exact `grid_x` scalar for `compile_nemochonk_expert_input_quant_aot` (`expected_m=80`).
pub fn expert_input_quant_grid_x(hidden: usize, rows: usize, sm_count: usize) -> Result<i32> {
    if hidden == 0 || !hidden.is_multiple_of(128) || rows == 0 || sm_count == 0 {
        return Err(NemoChonkError::Invalid(
            "expert_input_quant grid requires 128-aligned hidden and positive rows/sm_count",
        ));
    }
    let groups = hidden / 32;
    let tasks_per_row = groups.div_ceil(MXFP8_WIRE_GROUPS_PER_WARP);
    let total_tasks = checked_mul(rows, tasks_per_row, "expert_input_quant tasks")?;
    let blocks = total_tasks.div_ceil(MXFP8_WIRE_WARPS_PER_CTA).max(1);
    let cap = checked_mul(
        sm_count,
        MXFP8_WIRE_GRID_CTAS_PER_SM,
        "expert_input_quant sm cap",
    )?;
    let grid = blocks.min(cap);
    i32::try_from(grid).map_err(|_| NemoChonkError::Overflow("expert_input_quant grid_x"))
}

// ---------------------------------------------------------------------------
// Program Descriptors & Name Builders (1:1 with export_b12x_nemochonk_aot.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemoChonkGdpDescriptor {
    variant: NemoChonkVariant,
    heads: usize,
    hidden: usize,
}

impl NemoChonkGdpDescriptor {
    pub fn new(variant: NemoChonkVariant, heads: usize, hidden: usize) -> Result<Self> {
        if heads == 0 || hidden == 0 {
            return Err(NemoChonkError::Invalid(
                "GDP descriptor requires positive heads and hidden",
            ));
        }
        checked_mul(heads, GDP_IN_PER_HEAD, "GDP in_width")?;
        Ok(Self {
            variant,
            heads,
            hidden,
        })
    }

    pub const fn from_geometry(geom: NemoChonkGeometry) -> Self {
        Self {
            variant: geom.variant,
            heads: geom.gdp_heads(),
            hidden: geom.hidden(),
        }
    }

    pub const fn variant(&self) -> NemoChonkVariant {
        self.variant
    }

    pub const fn heads(&self) -> usize {
        self.heads
    }

    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn core_program_name(self, max_rows: usize, live_rows: bool) -> Result<String> {
        if max_rows == 0 || (live_rows && max_rows > WIDE_DECODE_ROWS) {
            return Err(NemoChonkError::Invalid(
                "invalid GDP core max_rows or live_rows on prefill",
            ));
        }
        let live = if live_rows { "_live" } else { "" };
        Ok(format!(
            "{FAMILY}_{}_gdp_core_h{}_m{max_rows}{live}",
            self.variant.as_str(),
            self.heads
        ))
    }

    pub fn full_program_name(self, max_rows: usize, live_rows: bool) -> Result<String> {
        if max_rows == 0 || (live_rows && max_rows > WIDE_DECODE_ROWS) {
            return Err(NemoChonkError::Invalid(
                "invalid GDP full max_rows or live_rows on prefill",
            ));
        }
        let live = if live_rows { "_live" } else { "" };
        Ok(format!(
            "{FAMILY}_{}_gdp_full_h{}_m{max_rows}{live}",
            self.variant.as_str(),
            self.heads
        ))
    }

    pub fn commit_program_name(self, replay_rows: usize) -> Result<String> {
        if replay_rows == 0 {
            return Err(NemoChonkError::Invalid("GDP commit replay_rows must be positive"));
        }
        Ok(format!(
            "{FAMILY}_{}_gdp_commit_h{}_m{replay_rows}",
            self.variant.as_str(),
            self.heads
        ))
    }

    pub fn replay_layout(self, replay_rows: usize) -> Result<GdpReplayLayout> {
        gdp_replay_layout(self.heads, replay_rows)
    }

    pub fn core_scratch_bytes(self, rows: usize) -> Result<usize> {
        gdp_core_scratch_bytes(self.heads, rows)
    }

    pub fn full_scratch_bytes(self, rows: usize) -> Result<usize> {
        gdp_full_scratch_bytes(self.heads, rows)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemoChonkWideResidualDescriptor {
    hidden: usize,
    streams: usize,
    supports_mxfp8_core: bool,
}

impl NemoChonkWideResidualDescriptor {
    pub fn new(hidden: usize, streams: usize, supports_mxfp8_core: bool) -> Result<Self> {
        if hidden == 0 || !matches!(streams, 1..=16) {
            return Err(NemoChonkError::Invalid(
                "wide_residual descriptor requires positive hidden and streams in 1..=16",
            ));
        }
        if supports_mxfp8_core && !hidden.is_multiple_of(32) {
            return Err(NemoChonkError::Invalid(
                "wide_residual MXFP8 core requires 32-aligned hidden",
            ));
        }
        checked_mul(streams, hidden, "wide_residual width")?;
        Ok(Self {
            hidden,
            streams,
            supports_mxfp8_core,
        })
    }

    pub const fn from_geometry(geom: NemoChonkGeometry) -> Self {
        Self {
            hidden: geom.hidden(),
            streams: WIDE_STREAMS,
            supports_mxfp8_core: geom.supports_mxfp8_core(),
        }
    }

    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    pub const fn streams(&self) -> usize {
        self.streams
    }

    pub const fn supports_mxfp8_core(&self) -> bool {
        self.supports_mxfp8_core
    }

    pub fn write_program_name(self, has_extra_update: bool, live_rows: bool) -> String {
        let extra = if has_extra_update { "_extra" } else { "" };
        let live = if live_rows { "_live" } else { "" };
        format!(
            "{FAMILY}_wide_residual_write_s{}_h{}{extra}{live}",
            self.streams, self.hidden
        )
    }

    pub fn read_norm_program_name(
        self,
        dual_read: bool,
        quantize: bool,
        live_rows: bool,
    ) -> Result<String> {
        if quantize && !self.supports_mxfp8_core {
            return Err(NemoChonkError::UnsupportedCoreView {
                variant: if self.hidden == 5632 { "flash" } else { "unknown" },
                view: "fp8-compact",
            });
        }
        let dual = if dual_read { "_dual" } else { "" };
        let mxfp8 = if quantize { "_mxfp8" } else { "" };
        let live = if live_rows { "_live" } else { "" };
        Ok(format!(
            "{FAMILY}_wide_residual_read_norm_s{}_h{}{dual}{mxfp8}{live}",
            self.streams, self.hidden
        ))
    }

    pub fn write_read_norm_program_name(
        self,
        has_extra_update: bool,
        dual_read: bool,
        quantize: bool,
        live_rows: bool,
    ) -> Result<String> {
        if quantize && !self.supports_mxfp8_core {
            return Err(NemoChonkError::UnsupportedCoreView {
                variant: if self.hidden == 5632 { "flash" } else { "unknown" },
                view: "fp8-compact",
            });
        }
        let extra = if has_extra_update { "_extra" } else { "" };
        let dual = if dual_read { "_dual" } else { "" };
        let mxfp8 = if quantize { "_mxfp8" } else { "" };
        let live = if live_rows { "_live" } else { "" };
        Ok(format!(
            "{FAMILY}_wide_residual_write_read_norm_s{}_h{}{extra}{dual}{mxfp8}{live}",
            self.streams, self.hidden
        ))
    }

    pub fn add_rmsnorm_program_name(self, has_extra_delta: bool, live_rows: bool) -> String {
        let extra = if has_extra_delta { "_extra" } else { "" };
        let live = if live_rows { "_live" } else { "" };
        format!("{FAMILY}_add_rmsnorm_h{}{extra}{live}", self.hidden)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemoChonkIndexerDescriptor {
    hidden: usize,
    index_heads: usize,
    page_size: usize,
    topk: usize,
}

impl NemoChonkIndexerDescriptor {
    pub fn new(hidden: usize, index_heads: usize, page_size: usize, topk: usize) -> Result<Self> {
        if hidden == 0
            || index_heads == 0
            || index_heads > INDEXER_MAX_HEADS
            || page_size == 0
            || !matches!(topk, 512 | 1024 | 2048)
        {
            return Err(NemoChonkError::Invalid(
                "invalid NemoChonk indexer descriptor parameters",
            ));
        }
        checked_mul(page_size, INDEX_RECORD_BYTES, "index_k_write page_bytes")?;
        Ok(Self {
            hidden,
            index_heads,
            page_size,
            topk,
        })
    }

    pub const fn from_geometry(geom: NemoChonkGeometry) -> Self {
        Self {
            hidden: geom.hidden(),
            index_heads: geom.index_heads(),
            page_size: PAGE_SIZE,
            topk: INDEX_TOPK,
        }
    }

    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    pub const fn index_heads(&self) -> usize {
        self.index_heads
    }

    pub const fn page_size(&self) -> usize {
        self.page_size
    }

    pub const fn topk(&self) -> usize {
        self.topk
    }

    pub fn layernorm_program_name(self, live_rows: bool) -> String {
        let live = if live_rows { "_live" } else { "" };
        format!("{FAMILY}_layernorm_bf16_h{}{live}", self.hidden)
    }

    pub fn q_quant_program_name(self, live_rows: bool) -> String {
        let live = if live_rows { "_live" } else { "" };
        format!("{FAMILY}_index_q_quant_h{}{live}", self.index_heads)
    }

    pub fn k_write_program_name(
        self,
        slot_dtype: NemoChonkSlotDtype,
        live_rows: bool,
    ) -> String {
        let live = if live_rows { "_live" } else { "" };
        format!(
            "{FAMILY}_index_k_write_p{}{}{live}",
            self.page_size,
            slot_dtype.name_suffix()
        )
    }

    pub fn topk_program_name(
        self,
        mode: NemoChonkMqaMode,
        max_rows: usize,
        output_space: NemoChonkIndexSpace,
        live_rows: bool,
    ) -> Result<String> {
        if max_rows == 0 || (live_rows && mode != NemoChonkMqaMode::Decode) {
            return Err(NemoChonkError::Invalid(
                "index_topk requires positive max_rows and decode mode for live_rows",
            ));
        }
        let live = if live_rows { "_live" } else { "" };
        Ok(format!(
            "{FAMILY}_index_topk_{}_h{}{}_m{max_rows}{live}",
            mode.as_str(),
            self.index_heads,
            output_space.name_suffix()
        ))
    }

    pub fn topk_scratch_bytes(
        self,
        max_rows: usize,
        max_pages: usize,
        mode: NemoChonkMqaMode,
    ) -> Result<usize> {
        index_topk_scratch_bytes(self.index_heads, max_rows, max_pages, mode, self.topk)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemoChonkMqaDescriptor {
    num_q_heads: usize,
    kv_format: NemoChonkKvFormat,
    page_size: usize,
    topk: usize,
}

impl NemoChonkMqaDescriptor {
    pub fn new(
        num_q_heads: usize,
        kv_format: NemoChonkKvFormat,
        page_size: usize,
        topk: usize,
    ) -> Result<Self> {
        if num_q_heads == 0 || num_q_heads > 128 || page_size == 0 || topk == 0 {
            return Err(NemoChonkError::Invalid(
                "invalid NemoChonk MQA descriptor parameters",
            ));
        }
        kv_format.page_bytes(page_size)?;
        Ok(Self {
            num_q_heads,
            kv_format,
            page_size,
            topk,
        })
    }

    pub const fn num_q_heads(&self) -> usize {
        self.num_q_heads
    }

    pub const fn kv_format(&self) -> NemoChonkKvFormat {
        self.kv_format
    }

    pub const fn page_size(&self) -> usize {
        self.page_size
    }

    pub const fn topk(&self) -> usize {
        self.topk
    }

    pub fn kv_write_program_name(
        kv_format: NemoChonkKvFormat,
        page_size: usize,
        slot_dtype: NemoChonkSlotDtype,
        live_rows: bool,
    ) -> Result<String> {
        if kv_format.bms().is_some() {
            return Err(NemoChonkError::Invalid("BMS requires open/seal writers"));
        }
        kv_format.page_bytes(page_size)?;
        let live = if live_rows { "_live" } else { "" };
        Ok(format!(
            "{FAMILY}_kv_cache_write_{}_p{page_size}{}{live}",
            kv_format.program_tag(),
            slot_dtype.name_suffix()
        ))
    }

    pub fn attention_program_name(
        self,
        mode: NemoChonkMqaMode,
        selection: NemoChonkSelectionMode,
        max_rows: usize,
        live_rows: bool,
    ) -> Result<String> {
        if self.kv_format.integer().is_some()
            && (selection != NemoChonkSelectionMode::Sparse
                || !matches!(self.num_q_heads, 8 | 16 | 32)
                || self.topk != INDEX_TOPK
                || !matches!((mode, max_rows),
                    (NemoChonkMqaMode::Decode, DECODE_ROWS | WIDE_DECODE_ROWS)
                        | (NemoChonkMqaMode::Prefill, PREFILL_ROWS)))
        {
            return Err(NemoChonkError::Invalid("K1 sparse_mqa contract"));
        }
        if self.kv_format.bms().is_some()
            && (selection != NemoChonkSelectionMode::Sparse
                || !matches!((mode, max_rows),
                    (NemoChonkMqaMode::Decode, DECODE_ROWS) | (NemoChonkMqaMode::Prefill, PREFILL_ROWS)))
        {
            return Err(NemoChonkError::Invalid("BMS requires sparse M64 decode or M4096 prefill"));
        }
        if max_rows == 0 || (live_rows && mode != NemoChonkMqaMode::Decode) {
            return Err(NemoChonkError::Invalid(
                "sparse_mqa requires positive max_rows and decode mode for live_rows",
            ));
        }
        let live = if live_rows { "_live" } else { "" };
        Ok(format!(
            "{FAMILY}_{}_mqa_{}_{}_h{}_m{max_rows}{live}",
            selection.as_str(),
            self.kv_format.program_tag(),
            mode.as_str(),
            self.num_q_heads
        ))
    }

    pub fn scratch_bytes(
        self,
        max_rows: usize,
        mode: NemoChonkMqaMode,
        num_splits: Option<usize>,
    ) -> Result<usize> {
        sparse_mqa_scratch_bytes(self.num_q_heads, max_rows, mode, num_splits)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemoChonkRouterDescriptor {
    bias_space: NemoChonkRouterBiasSpace,
    latent_dim: usize,
    hidden: usize,
}

impl NemoChonkRouterDescriptor {
    pub fn new(
        bias_space: NemoChonkRouterBiasSpace,
        latent_dim: usize,
        hidden: usize,
    ) -> Result<Self> {
        if latent_dim == 0
            || !latent_dim.is_multiple_of(128)
            || hidden == 0
            || !hidden.is_multiple_of(64)
        {
            return Err(NemoChonkError::Invalid(
                "invalid NemoChonk router descriptor dimensions",
            ));
        }
        Ok(Self {
            bias_space,
            latent_dim,
            hidden,
        })
    }

    pub const fn from_geometry(geom: NemoChonkGeometry) -> Self {
        Self {
            bias_space: geom.router_bias_space(),
            latent_dim: geom.latent_dim(),
            hidden: geom.hidden(),
        }
    }

    pub const fn bias_space(&self) -> NemoChonkRouterBiasSpace {
        self.bias_space
    }

    pub const fn latent_dim(&self) -> usize {
        self.latent_dim
    }

    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn router_program_name(self, live_rows: bool) -> String {
        let live = if live_rows { "_live" } else { "" };
        format!("{FAMILY}_router_{}{live}", self.bias_space.as_str())
    }

    pub fn rmsnorm_program_name(hidden: usize, live_rows: bool) -> Result<String> {
        if hidden == 0 || !hidden.is_multiple_of(64) {
            return Err(NemoChonkError::Invalid(
                "NemoChonk RMSNorm hidden must be a positive multiple of 64",
            ));
        }
        let live = if live_rows { "_live" } else { "" };
        Ok(format!("{FAMILY}_rmsnorm_h{hidden}{live}"))
    }

    pub fn expert_input_quant_program_name(self, live_rows: bool) -> Result<String> {
        Self::expert_input_quant_name_for_width(self.latent_dim, live_rows)
    }

    pub fn expert_input_quant_name_for_width(hidden: usize, live_rows: bool) -> Result<String> {
        if hidden == 0 || !hidden.is_multiple_of(128) {
            return Err(NemoChonkError::Invalid(
                "NemoChonk expert_input_quant hidden must be a positive multiple of 128",
            ));
        }
        let live = if live_rows { "_live" } else { "" };
        Ok(format!("{FAMILY}_expert_input_quant_h{hidden}{live}"))
    }
}

/// Two BF16 projections of the same rows behind one program, for decode and for prefill up to its capacity of
/// `PREFILL_ROWS`. Up to 128 rows it is one launch; for more it launches the two single kernels it contains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemoChonkBf16Pair {
    pub input_features: usize,
    pub output_features: [usize; 2],
    pub outputs: [NemoChonkProjectionOutput; 2],
    /// K split over threads for few outputs. Otherwise the ordered K16 chain of the single projections.
    pub split_k: bool,
}

impl NemoChonkBf16Pair {
    pub fn program_name(self) -> String {
        let [first, second] = [0, 1].map(|i| format!("_n{}{}", self.output_features[i], self.outputs[i].name_suffix()));
        format!("{FAMILY}_bf16_pair_k{}{first}{second}", self.input_features)
    }

    const fn reduction(self) -> &'static str {
        if self.split_k { "split_k" } else { "ordered_k16" }
    }

    /// Rows that `x` must hold at least. Up to the decode budget the chain reads whole tiles of 32 rows, however few
    /// are live, so `rows` is rounded up to 32. Split K reads the live rows only.
    pub const fn x_rows(self, rows: usize) -> usize {
        if rows <= WIDE_DECODE_ROWS { rows.next_multiple_of(self.x_tile_rows()) } else { rows }
    }

    const fn x_tile_rows(self) -> usize {
        if self.split_k { 1 } else { 32 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemoChonkClampedRelu2Descriptor {
    width: usize,
}

impl NemoChonkClampedRelu2Descriptor {
    pub fn new(width: usize) -> Result<Self> {
        if width == 0 {
            return Err(NemoChonkError::Invalid(
                "clamped_relu2 width must be positive",
            ));
        }
        Ok(Self { width })
    }

    pub const fn width(&self) -> usize {
        self.width
    }

    pub fn program_name(self, live_rows: bool) -> String {
        let live = if live_rows { "_live" } else { "" };
        format!("{FAMILY}_clamped_relu2_w{}{live}", self.width)
    }
}

pub struct NemoChonkProjectionDescriptor;

impl NemoChonkProjectionDescriptor {
    pub fn bf16_program_name(
        input_features: usize,
        output_features: usize,
        output: NemoChonkProjectionOutput,
        live_rows: bool,
    ) -> Result<String> {
        if input_features == 0 || output_features == 0 || !input_features.is_multiple_of(8) {
            return Err(NemoChonkError::Invalid(
                "BF16 projection requires positive 8-aligned K and positive N",
            ));
        }
        let live = if live_rows { "_live" } else { "" };
        Ok(format!(
            "{FAMILY}_bf16_projection_k{input_features}_n{output_features}{}{live}",
            output.name_suffix()
        ))
    }

    pub fn mxfp8_program_name(
        input_features: usize,
        output_features: usize,
        live_rows: bool,
    ) -> Result<String> {
        if input_features == 0
            || output_features == 0
            || !input_features.is_multiple_of(128)
            || !output_features.is_multiple_of(32)
        {
            return Err(NemoChonkError::Invalid(
                "MXFP8 projection requires K128 and N32 alignment",
            ));
        }
        let live = if live_rows { "_live" } else { "" };
        Ok(format!(
            "{FAMILY}_mxfp8_k{input_features}_n{output_features}{live}"
        ))
    }

    pub fn mxfp8_quant_program_name(input_features: usize, live_rows: bool) -> Result<String> {
        if input_features == 0 || !input_features.is_multiple_of(128) {
            return Err(NemoChonkError::Invalid(
                "MXFP8 quantizer requires positive 128-aligned K",
            ));
        }
        let live = if live_rows { "_live" } else { "" };
        Ok(format!("{FAMILY}_mxfp8_quant_k{input_features}{live}"))
    }

    pub fn f32_narrow_pack_program_name(width: usize, live_rows: bool) -> Result<String> {
        if width == 0 {
            return Err(NemoChonkError::Invalid(
                "f32_narrow_pack width must be positive",
            ));
        }
        let live = if live_rows { "_live" } else { "" };
        Ok(format!("{FAMILY}_f32_narrow_pack_w{width}{live}"))
    }
}

// ---------------------------------------------------------------------------
// Buffer, Pointer, Alignment & Scalar Validation Helpers
// ---------------------------------------------------------------------------

fn validate_buffers_ex(
    items: &[(Buffer, usize)],
    alignments: &[usize],
    writable: &[usize],
    inplace_pairs: &[(usize, usize)],
) -> Result<()> {
    if items.is_empty() || items.len() != alignments.len() {
        return Err(NemoChonkError::Invalid("buffer descriptor count mismatch"));
    }
    let device = items[0].0.device_id;
    if device < 0 {
        return Err(NemoChonkError::Invalid("invalid negative device_id"));
    }
    for (&(b, req), &align) in items.iter().zip(alignments) {
        let addr = b.ptr as usize;
        if b.ptr.is_null()
            || b.flags != 0
            || b.device_id != device
            || align == 0
            || !addr.is_multiple_of(align)
            || b.bytes < req
            || req > isize::MAX as usize
            || addr.checked_add(req).is_none()
        {
            return Err(NemoChonkError::Invalid(
                "buffer pointer, alignment, extent, flags, or device mismatch",
            ));
        }
    }
    for &i in writable {
        let (a, na) = items[i];
        let a_start = a.ptr as usize;
        let a_end = a_start + na;
        for (j, &(b, nb)) in items.iter().enumerate() {
            if i == j || na == 0 || nb == 0 {
                continue;
            }
            let b_start = b.ptr as usize;
            let b_end = b_start + nb;
            if a_start < b_end && b_start < a_end {
                let exact_inplace = a_start == b_start
                    && na == nb
                    && inplace_pairs
                        .iter()
                        .any(|&(p, q)| (p == i && q == j) || (p == j && q == i));
                if !exact_inplace {
                    return Err(NemoChonkError::Invalid(
                        "overlapping writable device buffers",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn check_live_rows_ptr(live_rows_ptr: *const u32) -> Result<*mut c_void> {
    if live_rows_ptr.is_null() || !(live_rows_ptr as usize).is_multiple_of(4) {
        return Err(NemoChonkError::Invalid("invalid live_rows_ptr"));
    }
    Ok(live_rows_ptr.cast_mut().cast())
}

fn check_positive_f32(value: f32, what: &'static str) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(NemoChonkError::Invalid(what));
    }
    Ok(())
}

fn check_nonneg_f32(value: f32, what: &'static str) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(NemoChonkError::Invalid(what));
    }
    Ok(())
}

fn check_max_forget(value: f32) -> Result<()> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(NemoChonkError::Invalid(
            "max_forget must be finite in [0.0, 1.0]",
        ));
    }
    Ok(())
}

fn check_rows_i32(rows: usize, max_rows: usize) -> Result<i32> {
    if rows == 0 || rows > max_rows {
        return Err(NemoChonkError::Invalid("rows outside [1, max_rows]"));
    }
    i32::try_from(rows).map_err(|_| NemoChonkError::Overflow("rows i32"))
}

fn vec_align_for_width(width: usize) -> usize {
    if width.is_multiple_of(8) {
        16
    } else {
        2
    }
}

fn with_live_ptr_names(base: &[&'static str], live_rows: bool) -> Vec<&'static str> {
    let mut out = base.to_vec();
    if live_rows {
        out.push(crate::LIVE_ROWS_POINTER);
    }
    out
}

fn check_abi_pointers_and_scalars(
    spec: &ProgramSpec,
    expected_ptrs: &[&str],
    expected_scalars: &[u8],
    live_rows: bool,
) -> Result<()> {
    if spec.pointers.iter().map(String::as_str).ne(expected_ptrs.iter().copied()) {
        return Err(NemoChonkError::InvalidDetail(format!(
            "{}: pointer ABI {:?} != expected {:?}",
            spec.name, spec.pointers, expected_ptrs
        )));
    }
    if spec.scalar_kinds != expected_scalars {
        return Err(NemoChonkError::InvalidDetail(format!(
            "{}: scalar kinds {:?} != expected {:?}",
            spec.name, spec.scalar_kinds, expected_scalars
        )));
    }
    if spec.geometry["live_rows"].as_bool().unwrap_or(false) != live_rows {
        return Err(NemoChonkError::InvalidDetail(format!(
            "{}: geometry.live_rows disagrees with binding",
            spec.name
        )));
    }
    Ok(())
}

fn approx_eq(actual: Option<f64>, expected: f64) -> bool {
    actual.is_some_and(|v| (v - expected).abs() <= expected.abs() * 1e-6 + 1e-12)
}

fn check_name_length_and_chars(name: &str) -> bool {
    !name.is_empty()
        && name.len() < PROGRAM_NAME_MAX
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

// ---------------------------------------------------------------------------
// 1. GDP Core, GDP Full, and GDP Commit Binders (nemochonk_gdp.py)
// ---------------------------------------------------------------------------

const GDP_CORE_PREFILL_PTRS: [&str; 14] = [
    "mixed_qkv",
    "gate",
    "decay",
    "beta_logits",
    "conv_w",
    "a_log",
    "dt_bias",
    "norm_w",
    "conv_state",
    "state",
    "slots",
    "seq_first",
    "out",
    "scratch",
];
const GDP_CORE_DECODE_PTRS: [&str; 15] = [
    "mixed_qkv",
    "gate",
    "decay",
    "beta_logits",
    "conv_w",
    "a_log",
    "dt_bias",
    "norm_w",
    "conv_state",
    "state",
    "slots",
    "seq_first",
    "out",
    "replay",
    "scratch",
];
const GDP_CORE_PREFILL_ALIGNS: [usize; 14] = [16, 16, 2, 2, 4, 4, 4, 16, 2, 16, 4, 4, 16, 16];
const GDP_CORE_DECODE_ALIGNS: [usize; 15] = [16, 16, 2, 2, 4, 4, 4, 16, 2, 16, 4, 4, 16, 16, 16];

const GDP_FULL_PREFILL_PTRS: [&str; 13] = [
    "x",
    "w_in",
    "conv_w",
    "a_log",
    "dt_bias",
    "norm_w",
    "w_out",
    "conv_state",
    "state",
    "slots",
    "seq_first",
    "out",
    "scratch",
];
const GDP_FULL_DECODE_PTRS: [&str; 14] = [
    "x",
    "w_in",
    "conv_w",
    "a_log",
    "dt_bias",
    "norm_w",
    "w_out",
    "conv_state",
    "state",
    "slots",
    "seq_first",
    "out",
    "replay",
    "scratch",
];
const GDP_FULL_PREFILL_ALIGNS: [usize; 13] = [16, 16, 4, 4, 4, 16, 16, 2, 16, 4, 4, 16, 16];
const GDP_FULL_DECODE_ALIGNS: [usize; 14] = [16, 16, 4, 4, 4, 16, 16, 2, 16, 4, 4, 16, 16, 16];

const GDP_COMMIT_PTRS: [&str; 4] = ["state", "conv_state", "replay", "tables"];
const GDP_COMMIT_ALIGNS: [usize; 4] = [16, 2, 16, 4];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpCoreLayout {
    pub heads: usize,
    pub conv_width: usize,
    pub value_width: usize,
    pub max_rows: usize,
    pub decode: bool,
    pub replay_rows: Option<usize>,
    pub replay_bytes: Option<usize>,
    pub scratch_bytes: usize,
    pub live_rows: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct GdpCoreWeights {
    pub conv_w: Buffer,
    pub a_log: Buffer,
    pub dt_bias: Buffer,
    pub norm_w: Buffer,
}

#[derive(Debug, Clone, Copy)]
pub struct GdpCoreBatch {
    pub rows: usize,
    pub state_slots: usize,
    pub speculative: bool,
    pub mixed_qkv: Buffer,
    pub gate: Buffer,
    pub decay: Buffer,
    pub beta_logits: Buffer,
    pub conv_state: Buffer,
    pub state: Buffer,
    pub slots: Buffer,
    pub seq_first: Buffer,
    pub out: Buffer,
    pub replay: Option<Buffer>,
    pub scratch: Buffer,
}

pub struct NemoChonkGdpCore<'a> {
    program: Program<'a>,
    pub layout: GdpCoreLayout,
}

impl<'a> NemoChonkGdpCore<'a> {
    pub fn expected_pointers(decode: bool, live_rows: bool) -> Vec<&'static str> {
        let base: &[&'static str] = if decode {
            &GDP_CORE_DECODE_PTRS
        } else {
            &GDP_CORE_PREFILL_PTRS
        };
        with_live_ptr_names(base, live_rows)
    }

    pub const fn expected_scalar_kinds(decode: bool) -> &'static [u8] {
        if decode {
            b"ii"
        } else {
            b"i"
        }
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkGdpDescriptor,
        max_rows: usize,
        decode: bool,
        live_rows: bool,
    ) -> Result<GdpCoreLayout> {
        let expected_name = desc.core_program_name(max_rows, live_rows)?;
        if spec.name != expected_name || spec.capacity_rows as usize != max_rows {
            return Err(NemoChonkError::Invalid(
                "GDP core program name or capacity mismatch",
            ));
        }
        if live_rows && !decode {
            return Err(NemoChonkError::Invalid(
                "GDP core live_rows is decode-only",
            ));
        }
        let expected_ptrs = Self::expected_pointers(decode, live_rows);
        check_abi_pointers_and_scalars(
            spec,
            &expected_ptrs,
            Self::expected_scalar_kinds(decode),
            live_rows,
        )?;
        let g = &spec.geometry;
        let conv_w = checked_mul(desc.heads, GDP_CONV_PER_HEAD, "GDP conv_width")?;
        let val_w = checked_mul(desc.heads, GDP_V_DIM, "GDP value_width")?;
        let lb_ok = match desc.variant.decay_lower_bound() {
            None => g["decay_lower_bound"].is_null(),
            Some(lb) => approx_eq(g["decay_lower_bound"].as_f64(), lb),
        };
        if g["heads"].as_u64() != Some(desc.heads as u64)
            || g["k_dim"].as_u64() != Some(GDP_K_DIM as u64)
            || g["v_dim"].as_u64() != Some(GDP_V_DIM as u64)
            || g["householder"].as_u64() != Some(GDP_HOUSEHOLDER as u64)
            || g["conv_kernel"].as_u64() != Some(GDP_CONV_KERNEL as u64)
            || g["conv_width"].as_u64() != Some(conv_w as u64)
            || g["value_width"].as_u64() != Some(val_w as u64)
            || g["max_rows"].as_u64() != Some(max_rows as u64)
            || !lb_ok
        {
            return Err(NemoChonkError::Invalid("GDP core manifest geometry mismatch"));
        }
        let (replay_rows, replay_bytes) = if decode {
            let rr = g["replay_rows"]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or(NemoChonkError::Invalid("GDP decode missing replay_rows"))?;
            if rr < max_rows {
                return Err(NemoChonkError::Invalid("GDP decode replay_rows < max_rows"));
            }
            let expected_rb = gdp_replay_layout(desc.heads, rr)?.bytes;
            if g["replay_bytes"].as_u64() != Some(expected_rb as u64) {
                return Err(NemoChonkError::Invalid("GDP decode replay_bytes mismatch"));
            }
            (Some(rr), Some(expected_rb))
        } else {
            if !g["replay_rows"].is_null() || !g["replay_bytes"].is_null() {
                return Err(NemoChonkError::Invalid(
                    "GDP prefill must not declare replay_rows/replay_bytes",
                ));
            }
            (None, None)
        };
        let expected_scratch = gdp_core_scratch_bytes(desc.heads, max_rows)?;
        if spec.scratch.len() != 1
            || spec.scratch.get("scratch") != Some(&(expected_scratch as u64))
        {
            return Err(NemoChonkError::Invalid("GDP core scratch mismatch"));
        }
        Ok(GdpCoreLayout {
            heads: desc.heads,
            conv_width: conv_w,
            value_width: val_w,
            max_rows,
            decode,
            replay_rows,
            replay_bytes,
            scratch_bytes: expected_scratch,
            live_rows,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkGdpDescriptor,
        max_rows: usize,
        decode: bool,
        live_rows: bool,
    ) -> Result<Self> {
        let name = desc.core_program_name(max_rows, live_rows)?;
        let layout = Self::validate_spec(programs.spec(&name)?, desc, max_rows, decode, live_rows)?;
        let ptrs = Self::expected_pointers(decode, live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(&self, w: GdpCoreWeights, b: GdpCoreBatch) -> Result<Vec<*mut c_void>> {
        let rows = b.rows;
        check_rows_i32(rows, self.layout.max_rows)?;
        if b.state_slots == 0 || b.state_slots > i32::MAX as usize {
            return Err(NemoChonkError::Invalid("invalid GDP state_slots"));
        }
        if !self.layout.decode && b.speculative {
            return Err(NemoChonkError::Invalid(
                "speculative=true requires decode GDP core program",
            ));
        }
        if b.speculative
            && self
                .layout
                .replay_rows
                .is_none_or(|rr| rows > rr)
        {
            return Err(NemoChonkError::Invalid(
                "GDP speculative rows exceed replay_rows",
            ));
        }
        let h = self.layout.heads;
        let c = self.layout.conv_width;
        let v = self.layout.value_width;
        let beta_w = checked_mul(h, GDP_HOUSEHOLDER, "GDP beta_w")?;
        let conv_state_bytes = checked_prod(&[b.state_slots, GDP_CONV_TAPS, c, 2], "GDP conv_state")?;
        let state_bytes = checked_prod(&[b.state_slots, h, GDP_V_DIM, GDP_K_DIM, 4], "GDP state")?;
        let scratch_req = gdp_core_scratch_bytes(h, rows)?;
        let mut items = vec![
            (b.mixed_qkv, checked_prod(&[rows, c, 2], "GDP mixed_qkv")?),
            (b.gate, checked_prod(&[rows, v, 2], "GDP gate")?),
            (b.decay, checked_prod(&[rows, h, 2], "GDP decay")?),
            (b.beta_logits, checked_prod(&[rows, beta_w, 2], "GDP beta_logits")?),
            (w.conv_w, checked_prod(&[c, GDP_CONV_KERNEL, 4], "GDP conv_w")?),
            (w.a_log, checked_mul(h, 4, "GDP a_log")?),
            (w.dt_bias, checked_mul(h, 4, "GDP dt_bias")?),
            (w.norm_w, checked_mul(v, 2, "GDP norm_w")?),
            (b.conv_state, conv_state_bytes),
            (b.state, state_bytes),
            (b.slots, checked_mul(rows, 4, "GDP slots")?),
            (b.seq_first, checked_mul(rows, 4, "GDP seq_first")?),
            (b.out, checked_prod(&[rows, v, 2], "GDP out")?),
        ];
        if self.layout.decode {
            let replay = b
                .replay
                .ok_or(NemoChonkError::Invalid("decode GDP core requires replay buffer"))?;
            let replay_req = self.layout.replay_bytes.unwrap_or(0);
            items.push((replay, replay_req));
            items.push((b.scratch, scratch_req));
            validate_buffers_ex(&items, &GDP_CORE_DECODE_ALIGNS, &[8, 9, 12, 13, 14], &[])?;
        } else {
            items.push((b.scratch, scratch_req));
            validate_buffers_ex(&items, &GDP_CORE_PREFILL_ALIGNS, &[8, 9, 12, 13], &[])?;
        }
        Ok(items.into_iter().map(|(buf, _)| buf.ptr).collect())
    }

    /// # Safety
    /// All buffers must be valid resident device memory on `stream`'s device for the
    /// lifetime of the queued work / captured graph.
    pub unsafe fn launch(
        &self,
        w: GdpCoreWeights,
        b: GdpCoreBatch,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows GDP core requires launch_live",
            ));
        }
        let ptrs = self.validate_launch(w, b)?;
        let rows = Scalar::I32(b.rows as i32);
        if self.layout.decode {
            // SAFETY: validated device extents, alignments, non-overlap, and scalar ABI.
            unsafe {
                self.program
                    .launch(&ptrs, &[rows, Scalar::I32(i32::from(b.speculative))], stream)?;
            }
        } else {
            // SAFETY: validated device extents, alignments, non-overlap, and scalar ABI.
            unsafe {
                self.program.launch(&ptrs, &[rows], stream)?;
            }
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` points to a live 4-byte aligned `u32`
    /// on `stream`'s device holding `<= b.rows`.
    pub unsafe fn launch_live(
        &self,
        w: GdpCoreWeights,
        b: GdpCoreBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live GDP core cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let mut ptrs = self.validate_launch(w, b)?;
        ptrs.push(live_ptr);
        // SAFETY: validated device extents, alignments, non-overlap, live_rows_ptr, and scalar ABI.
        unsafe {
            self.program.launch(
                &ptrs,
                &[
                    Scalar::I32(b.rows as i32),
                    Scalar::I32(i32::from(b.speculative)),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpFullLayout {
    pub hidden: usize,
    pub heads: usize,
    pub conv_width: usize,
    pub in_width: usize,
    pub value_width: usize,
    pub max_rows: usize,
    pub decode: bool,
    pub replay_rows: Option<usize>,
    pub replay_bytes: Option<usize>,
    pub scratch_bytes: usize,
    pub live_rows: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct GdpFullWeights {
    pub w_in: Buffer,
    pub conv_w: Buffer,
    pub a_log: Buffer,
    pub dt_bias: Buffer,
    pub norm_w: Buffer,
    pub w_out: Buffer,
}

#[derive(Debug, Clone, Copy)]
pub struct GdpFullBatch {
    pub rows: usize,
    pub state_slots: usize,
    pub speculative: bool,
    pub x: Buffer,
    pub conv_state: Buffer,
    pub state: Buffer,
    pub slots: Buffer,
    pub seq_first: Buffer,
    pub out: Buffer,
    pub replay: Option<Buffer>,
    pub scratch: Buffer,
}

pub struct NemoChonkGdpFull<'a> {
    program: Program<'a>,
    pub layout: GdpFullLayout,
}

impl<'a> NemoChonkGdpFull<'a> {
    pub fn expected_pointers(decode: bool, live_rows: bool) -> Vec<&'static str> {
        let base: &[&'static str] = if decode {
            &GDP_FULL_DECODE_PTRS
        } else {
            &GDP_FULL_PREFILL_PTRS
        };
        with_live_ptr_names(base, live_rows)
    }

    pub const fn expected_scalar_kinds(decode: bool) -> &'static [u8] {
        if decode {
            b"ii"
        } else {
            b"i"
        }
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkGdpDescriptor,
        max_rows: usize,
        decode: bool,
        live_rows: bool,
    ) -> Result<GdpFullLayout> {
        let expected_name = desc.full_program_name(max_rows, live_rows)?;
        if spec.name != expected_name || spec.capacity_rows as usize != max_rows {
            return Err(NemoChonkError::Invalid(
                "GDP full program name or capacity mismatch",
            ));
        }
        if live_rows && !decode {
            return Err(NemoChonkError::Invalid("GDP full live_rows is decode-only"));
        }
        let expected_ptrs = Self::expected_pointers(decode, live_rows);
        check_abi_pointers_and_scalars(
            spec,
            &expected_ptrs,
            Self::expected_scalar_kinds(decode),
            live_rows,
        )?;
        let g = &spec.geometry;
        let conv_w = checked_mul(desc.heads, GDP_CONV_PER_HEAD, "GDP conv_width")?;
        let in_w = checked_mul(desc.heads, GDP_IN_PER_HEAD, "GDP in_width")?;
        let val_w = checked_mul(desc.heads, GDP_V_DIM, "GDP value_width")?;
        let lb_ok = match desc.variant.decay_lower_bound() {
            None => g["decay_lower_bound"].is_null(),
            Some(lb) => approx_eq(g["decay_lower_bound"].as_f64(), lb),
        };
        if g["hidden"].as_u64() != Some(desc.hidden as u64)
            || g["heads"].as_u64() != Some(desc.heads as u64)
            || g["conv_width"].as_u64() != Some(conv_w as u64)
            || g["in_width"].as_u64() != Some(in_w as u64)
            || g["max_rows"].as_u64() != Some(max_rows as u64)
            || !lb_ok
        {
            return Err(NemoChonkError::Invalid("GDP full manifest geometry mismatch"));
        }
        let (replay_rows, replay_bytes) = if decode {
            let rr = g["replay_rows"]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or(NemoChonkError::Invalid("GDP full decode missing replay_rows"))?;
            if rr < max_rows {
                return Err(NemoChonkError::Invalid("GDP full replay_rows < max_rows"));
            }
            let expected_rb = gdp_replay_layout(desc.heads, rr)?.bytes;
            if g["replay_bytes"].as_u64() != Some(expected_rb as u64) {
                return Err(NemoChonkError::Invalid("GDP full replay_bytes mismatch"));
            }
            (Some(rr), Some(expected_rb))
        } else {
            (None, None)
        };
        let expected_scratch = gdp_full_scratch_bytes(desc.heads, max_rows)?;
        if spec.scratch.len() != 1
            || spec.scratch.get("scratch") != Some(&(expected_scratch as u64))
        {
            return Err(NemoChonkError::Invalid("GDP full scratch mismatch"));
        }
        Ok(GdpFullLayout {
            hidden: desc.hidden,
            heads: desc.heads,
            conv_width: conv_w,
            in_width: in_w,
            value_width: val_w,
            max_rows,
            decode,
            replay_rows,
            replay_bytes,
            scratch_bytes: expected_scratch,
            live_rows,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkGdpDescriptor,
        max_rows: usize,
        decode: bool,
        live_rows: bool,
    ) -> Result<Self> {
        let name = desc.full_program_name(max_rows, live_rows)?;
        let layout = Self::validate_spec(programs.spec(&name)?, desc, max_rows, decode, live_rows)?;
        let ptrs = Self::expected_pointers(decode, live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(&self, w: GdpFullWeights, b: GdpFullBatch) -> Result<Vec<*mut c_void>> {
        let rows = b.rows;
        check_rows_i32(rows, self.layout.max_rows)?;
        if b.state_slots == 0 || b.state_slots > i32::MAX as usize {
            return Err(NemoChonkError::Invalid("invalid GDP state_slots"));
        }
        if !self.layout.decode && b.speculative {
            return Err(NemoChonkError::Invalid(
                "speculative=true requires decode GDP full program",
            ));
        }
        let d = self.layout.hidden;
        let h = self.layout.heads;
        let c = self.layout.conv_width;
        let p = self.layout.in_width;
        let v = self.layout.value_width;
        let scratch_req = gdp_full_scratch_bytes(h, rows)?;
        let mut items = vec![
            (b.x, checked_prod(&[rows, d, 2], "GDP full x")?),
            (w.w_in, checked_prod(&[p, d, 2], "GDP full w_in")?),
            (w.conv_w, checked_prod(&[c, GDP_CONV_KERNEL, 4], "GDP full conv_w")?),
            (w.a_log, checked_mul(h, 4, "GDP full a_log")?),
            (w.dt_bias, checked_mul(h, 4, "GDP full dt_bias")?),
            (w.norm_w, checked_mul(v, 2, "GDP full norm_w")?),
            (w.w_out, checked_prod(&[d, v, 2], "GDP full w_out")?),
            (
                b.conv_state,
                checked_prod(&[b.state_slots, GDP_CONV_TAPS, c, 2], "GDP full conv_state")?,
            ),
            (
                b.state,
                checked_prod(&[b.state_slots, h, GDP_V_DIM, GDP_K_DIM, 4], "GDP full state")?,
            ),
            (b.slots, checked_mul(rows, 4, "GDP full slots")?),
            (b.seq_first, checked_mul(rows, 4, "GDP full seq_first")?),
            (b.out, checked_prod(&[rows, d, 2], "GDP full out")?),
        ];
        if self.layout.decode {
            let replay = b
                .replay
                .ok_or(NemoChonkError::Invalid("decode GDP full requires replay buffer"))?;
            items.push((replay, self.layout.replay_bytes.unwrap_or(0)));
            items.push((b.scratch, scratch_req));
            validate_buffers_ex(&items, &GDP_FULL_DECODE_ALIGNS, &[7, 8, 11, 12, 13], &[])?;
        } else {
            items.push((b.scratch, scratch_req));
            validate_buffers_ex(&items, &GDP_FULL_PREFILL_ALIGNS, &[7, 8, 11, 12], &[])?;
        }
        Ok(items.into_iter().map(|(buf, _)| buf.ptr).collect())
    }

    /// # Safety
    /// Caller guarantees device buffer validity and lifetime through queued work.
    pub unsafe fn launch(
        &self,
        w: GdpFullWeights,
        b: GdpFullBatch,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows GDP full requires launch_live",
            ));
        }
        let ptrs = self.validate_launch(w, b)?;
        let rows = Scalar::I32(b.rows as i32);
        if self.layout.decode {
            unsafe {
                self.program
                    .launch(&ptrs, &[rows, Scalar::I32(i32::from(b.speculative))], stream)?;
            }
        } else {
            unsafe {
                self.program.launch(&ptrs, &[rows], stream)?;
            }
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` points to a live 4-byte aligned `u32`.
    pub unsafe fn launch_live(
        &self,
        w: GdpFullWeights,
        b: GdpFullBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live GDP full cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let mut ptrs = self.validate_launch(w, b)?;
        ptrs.push(live_ptr);
        unsafe {
            self.program.launch(
                &ptrs,
                &[
                    Scalar::I32(b.rows as i32),
                    Scalar::I32(i32::from(b.speculative)),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpCommitLayout {
    pub heads: usize,
    pub channels: usize,
    pub replay_rows: usize,
    pub replay_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct GdpCommitBatch {
    pub sequences: usize,
    pub layers: usize,
    pub slots: usize,
    pub state: Buffer,
    pub conv_state: Buffer,
    pub replay: Buffer,
    pub tables: Buffer,
}

pub struct NemoChonkGdpCommit<'a> {
    program: Program<'a>,
    pub layout: GdpCommitLayout,
}

impl<'a> NemoChonkGdpCommit<'a> {
    pub const fn expected_pointers() -> &'static [&'static str] {
        &GDP_COMMIT_PTRS
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"iii"
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkGdpDescriptor,
        replay_rows: usize,
    ) -> Result<GdpCommitLayout> {
        let expected_name = desc.commit_program_name(replay_rows)?;
        if spec.name != expected_name {
            return Err(NemoChonkError::Invalid("GDP commit program name mismatch"));
        }
        check_abi_pointers_and_scalars(spec, &GDP_COMMIT_PTRS, b"iii", false)?;
        let channels = checked_mul(desc.heads, GDP_CONV_PER_HEAD, "GDP commit channels")?;
        let replay = gdp_replay_layout(desc.heads, replay_rows)?;
        let g = &spec.geometry;
        if g["heads"].as_u64() != Some(desc.heads as u64)
            || g["channels"].as_u64() != Some(channels as u64)
            || g["replay_rows"].as_u64() != Some(replay_rows as u64)
            || g["replay_bytes"].as_u64() != Some(replay.bytes as u64)
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("GDP commit manifest geometry mismatch"));
        }
        Ok(GdpCommitLayout {
            heads: desc.heads,
            channels,
            replay_rows,
            replay_bytes: replay.bytes,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkGdpDescriptor,
        replay_rows: usize,
    ) -> Result<Self> {
        let name = desc.commit_program_name(replay_rows)?;
        let layout = Self::validate_spec(programs.spec(&name)?, desc, replay_rows)?;
        let program = programs.program(&name, &GDP_COMMIT_PTRS)?;
        Ok(Self { program, layout })
    }

    /// # Safety
    /// Caller guarantees device buffer validity, disjoint active `slot_idx` entries in `tables`,
    /// and `first + keep_count <= replay_rows` for every active sequence.
    pub unsafe fn launch(&self, b: GdpCommitBatch, stream: *mut c_void) -> Result<()> {
        if b.sequences == 0 || b.layers == 0 || b.slots == 0 {
            return Err(NemoChonkError::Invalid(
                "GDP commit requires positive sequences, layers, and slots",
            ));
        }
        let seqs_i32 =
            i32::try_from(b.sequences).map_err(|_| NemoChonkError::Overflow("commit sequences"))?;
        let layers_i32 =
            i32::try_from(b.layers).map_err(|_| NemoChonkError::Overflow("commit layers"))?;
        let slots_i32 =
            i32::try_from(b.slots).map_err(|_| NemoChonkError::Overflow("commit slots"))?;
        let items = [
            (
                b.state,
                checked_prod(
                    &[b.layers, b.slots, self.layout.heads, GDP_V_DIM, GDP_K_DIM, 4],
                    "GDP commit state",
                )?,
            ),
            (
                b.conv_state,
                checked_prod(
                    &[b.layers, b.slots, GDP_CONV_TAPS, self.layout.channels, 2],
                    "GDP commit conv_state",
                )?,
            ),
            (
                b.replay,
                checked_mul(b.layers, self.layout.replay_bytes, "GDP commit replay")?,
            ),
            (
                b.tables,
                checked_prod(&[3, b.sequences, 4], "GDP commit tables")?,
            ),
        ];
        validate_buffers_ex(&items, &GDP_COMMIT_ALIGNS, &[0, 1], &[])?;
        unsafe {
            self.program.launch(
                &items.map(|(buf, _)| buf.ptr),
                &[
                    Scalar::I32(seqs_i32),
                    Scalar::I32(layers_i32),
                    Scalar::I32(slots_i32),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

/// Fail-closed pairing guard matching `validate_nemochonk_gdp_commit_pairing`.
pub fn validate_gdp_commit_pairing(
    decode: GdpCoreLayout,
    commit: GdpCommitLayout,
) -> Result<()> {
    let (Some(rr), Some(rb)) = (decode.replay_rows, decode.replay_bytes) else {
        return Err(NemoChonkError::Invalid(
            "only decode GDP programs can pair with gdp_commit",
        ));
    };
    if decode.heads != commit.heads || decode.conv_width != commit.channels {
        return Err(NemoChonkError::Invalid(
            "GDP decode/commit heads or channel width mismatch",
        ));
    }
    if rr != commit.replay_rows || rb != commit.replay_bytes {
        return Err(NemoChonkError::Invalid(
            "GDP decode/commit replay_rows or replay_bytes mismatch",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. 3-Stream Wide Residual & MTP Add+RMSNorm Binders (nemochonk_attn.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideResidualWriteLayout {
    pub hidden: usize,
    pub streams: usize,
    pub has_extra_update: bool,
    pub live_rows: bool,
    pub capacity: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct WideResidualWriteBatch {
    pub rows: usize,
    pub max_forget: f32,
    pub streams: Buffer,
    pub update: Buffer,
    pub extra_update: Option<Buffer>,
    pub write_logit: Buffer,
    pub retention_logit: Buffer,
    pub new_streams: Buffer,
}

pub struct NemoChonkWideResidualWrite<'a> {
    program: Program<'a>,
    pub layout: WideResidualWriteLayout,
}

impl<'a> NemoChonkWideResidualWrite<'a> {
    pub fn expected_pointers(has_extra_update: bool, live_rows: bool) -> Vec<&'static str> {
        let base: &[&'static str] = if has_extra_update {
            &[
                "streams",
                "update",
                "extra_update",
                "write_logit",
                "retention_logit",
                "new_streams",
            ]
        } else {
            &[
                "streams",
                "update",
                "write_logit",
                "retention_logit",
                "new_streams",
            ]
        };
        with_live_ptr_names(base, live_rows)
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"if"
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkWideResidualDescriptor,
        has_extra_update: bool,
        live_rows: bool,
    ) -> Result<WideResidualWriteLayout> {
        let name = desc.write_program_name(has_extra_update, live_rows);
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("wide_residual_write name/capacity"));
        }
        let ptrs = Self::expected_pointers(has_extra_update, live_rows);
        check_abi_pointers_and_scalars(spec, &ptrs, b"if", live_rows)?;
        let g = &spec.geometry;
        if g["streams"].as_u64() != Some(desc.streams as u64)
            || g["hidden"].as_u64() != Some(desc.hidden as u64)
            || g["has_extra_update"].as_bool() != Some(has_extra_update)
            || g["logit_dtype"].as_str() != Some("bfloat16")
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("wide_residual_write geometry"));
        }
        Ok(WideResidualWriteLayout {
            hidden: desc.hidden,
            streams: desc.streams,
            has_extra_update,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkWideResidualDescriptor,
        has_extra_update: bool,
        live_rows: bool,
    ) -> Result<Self> {
        let name = desc.write_program_name(has_extra_update, live_rows);
        let layout = Self::validate_spec(programs.spec(&name)?, desc, has_extra_update, live_rows)?;
        let ptrs = Self::expected_pointers(has_extra_update, live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(&self, b: WideResidualWriteBatch) -> Result<Vec<*mut c_void>> {
        check_rows_i32(b.rows, self.layout.capacity)?;
        check_max_forget(b.max_forget)?;
        let va = vec_align_for_width(self.layout.hidden);
        let wide_bytes = checked_prod(&[b.rows, self.layout.streams, self.layout.hidden, 2], "wide streams")?;
        let hid_bytes = checked_prod(&[b.rows, self.layout.hidden, 2], "wide update")?;
        let logit_bytes = checked_mul(self.layout.streams, 2, "wide logits")?;
        let mut items = vec![(b.streams, wide_bytes), (b.update, hid_bytes)];
        let mut aligns = vec![va, va];
        if self.layout.has_extra_update {
            let extra = b
                .extra_update
                .ok_or(NemoChonkError::Invalid("wide_residual_write requires extra_update"))?;
            items.push((extra, hid_bytes));
            aligns.push(va);
        }
        items.push((b.write_logit, logit_bytes));
        aligns.push(2);
        items.push((b.retention_logit, logit_bytes));
        aligns.push(2);
        let out_idx = items.len();
        items.push((b.new_streams, wide_bytes));
        aligns.push(va);
        validate_buffers_ex(&items, &aligns, &[out_idx], &[(0, out_idx)])?;
        Ok(items.into_iter().map(|(buf, _)| buf.ptr).collect())
    }

    /// # Safety
    /// Caller retains device storage and stream through queued work. `new_streams` may alias `streams`.
    pub unsafe fn launch(&self, b: WideResidualWriteBatch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows wide_residual_write requires launch_live",
            ));
        }
        let ptrs = self.validate_launch(b)?;
        unsafe {
            self.program.launch(
                &ptrs,
                &[Scalar::I32(b.rows as i32), Scalar::F32(b.max_forget)],
                stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    pub unsafe fn launch_live(
        &self,
        b: WideResidualWriteBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live wide_residual_write cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let mut ptrs = self.validate_launch(b)?;
        ptrs.push(live_ptr);
        unsafe {
            self.program.launch(
                &ptrs,
                &[Scalar::I32(b.rows as i32), Scalar::F32(b.max_forget)],
                stream,
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Mxfp8QuantOutputs {
    pub q_out: Buffer,
    pub scale_rows: Buffer,
    pub scale_mma: Buffer,
}

#[derive(Debug, Clone, Copy)]
pub struct WideResidualSecondRead {
    pub read_logit2: Buffer,
    pub weight2: Buffer,
    pub out2: Buffer,
    pub eps2: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideResidualReadNormLayout {
    pub hidden: usize,
    pub streams: usize,
    pub dual_read: bool,
    pub quantize: bool,
    pub live_rows: bool,
    pub capacity: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct WideResidualReadNormBatch {
    pub rows: usize,
    pub eps: f32,
    pub streams: Buffer,
    pub read_logit: Buffer,
    pub weight: Buffer,
    pub out: Buffer,
    pub quant: Option<Mxfp8QuantOutputs>,
    pub second: Option<WideResidualSecondRead>,
}

pub struct NemoChonkWideResidualReadNorm<'a> {
    program: Program<'a>,
    pub layout: WideResidualReadNormLayout,
}

impl<'a> NemoChonkWideResidualReadNorm<'a> {
    pub fn expected_pointers(dual_read: bool, quantize: bool, live_rows: bool) -> Vec<&'static str> {
        let mut out = vec!["streams", "read_logit", "weight", "out"];
        if quantize {
            out.extend(["q_out", "scale_rows", "scale_mma"]);
        }
        if dual_read {
            out.extend(["read_logit2", "weight2", "out2"]);
        }
        if live_rows {
            out.push(crate::LIVE_ROWS_POINTER);
        }
        out
    }

    pub const fn expected_scalar_kinds(dual_read: bool) -> &'static [u8] {
        if dual_read {
            b"iff"
        } else {
            b"if"
        }
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkWideResidualDescriptor,
        dual_read: bool,
        quantize: bool,
        live_rows: bool,
    ) -> Result<WideResidualReadNormLayout> {
        let name = desc.read_norm_program_name(dual_read, quantize, live_rows)?;
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid(
                "wide_residual_read_norm name/capacity",
            ));
        }
        let ptrs = Self::expected_pointers(dual_read, quantize, live_rows);
        check_abi_pointers_and_scalars(
            spec,
            &ptrs,
            Self::expected_scalar_kinds(dual_read),
            live_rows,
        )?;
        let g = &spec.geometry;
        if g["streams"].as_u64() != Some(desc.streams as u64)
            || g["hidden"].as_u64() != Some(desc.hidden as u64)
            || g["dual_read"].as_bool() != Some(dual_read)
            || g["quantize"].as_bool() != Some(quantize)
            || g["store_normed"].as_bool() != Some(true)
            || g["store_scale_rows"].as_bool() != Some(quantize)
            || g["store_scale_mma"].as_bool() != Some(quantize)
            || g["logit_dtype"].as_str() != Some("bfloat16")
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("wide_residual_read_norm geometry"));
        }
        Ok(WideResidualReadNormLayout {
            hidden: desc.hidden,
            streams: desc.streams,
            dual_read,
            quantize,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkWideResidualDescriptor,
        dual_read: bool,
        quantize: bool,
        live_rows: bool,
    ) -> Result<Self> {
        let name = desc.read_norm_program_name(dual_read, quantize, live_rows)?;
        let layout =
            Self::validate_spec(programs.spec(&name)?, desc, dual_read, quantize, live_rows)?;
        let ptrs = Self::expected_pointers(dual_read, quantize, live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(&self, b: WideResidualReadNormBatch) -> Result<(Vec<*mut c_void>, Vec<Scalar>)> {
        check_rows_i32(b.rows, self.layout.capacity)?;
        check_positive_f32(b.eps, "wide_residual_read_norm eps must be finite positive")?;
        let d = self.layout.hidden;
        let va = vec_align_for_width(d);
        let wide_bytes = checked_prod(&[b.rows, self.layout.streams, d, 2], "wide streams")?;
        let hid_bytes = checked_prod(&[b.rows, d, 2], "wide out")?;
        let w_bytes = checked_mul(d, 2, "wide norm weight")?;
        let logit_bytes = checked_mul(self.layout.streams, 2, "wide read_logit")?;

        let mut items = vec![
            (b.streams, wide_bytes),
            (b.read_logit, logit_bytes),
            (b.weight, w_bytes),
            (b.out, hid_bytes),
        ];
        let mut aligns = vec![va, 2, va, va];
        let mut writable = vec![3usize];
        if self.layout.quantize {
            if d == 0 || !d.is_multiple_of(32) {
                return Err(NemoChonkError::Invalid(
                    "wide_residual_read_norm quantize requires positive 32-aligned hidden",
                ));
            }
            let q = b
                .quant
                .ok_or(NemoChonkError::Invalid("quantize=true requires Mxfp8QuantOutputs"))?;
            let groups = d / 32;
            let q_idx = items.len();
            items.push((q.q_out, checked_mul(b.rows, d, "wide q_out")?));
            aligns.push(16);
            items.push((q.scale_rows, checked_mul(b.rows, groups, "wide scale_rows")?));
            aligns.push(4);
            let mma_rows = checked_align_up(b.rows, 128)?;
            items.push((q.scale_mma, checked_mul(mma_rows, groups, "wide scale_mma")?));
            aligns.push(16);
            writable.extend([q_idx, q_idx + 1, q_idx + 2]);
        }
        let mut scalars = vec![Scalar::I32(b.rows as i32), Scalar::F32(b.eps)];
        if self.layout.dual_read {
            let s2 = b
                .second
                .ok_or(NemoChonkError::Invalid("dual_read=true requires WideResidualSecondRead"))?;
            check_positive_f32(s2.eps2, "wide_residual_read_norm eps2 must be finite positive")?;
            let o2_idx = items.len() + 2;
            items.push((s2.read_logit2, logit_bytes));
            aligns.push(2);
            items.push((s2.weight2, w_bytes));
            aligns.push(va);
            items.push((s2.out2, hid_bytes));
            aligns.push(va);
            writable.push(o2_idx);
            scalars.push(Scalar::F32(s2.eps2));
        }
        validate_buffers_ex(&items, &aligns, &writable, &[])?;
        Ok((items.into_iter().map(|(buf, _)| buf.ptr).collect(), scalars))
    }

    /// # Safety
    /// Caller retains valid device buffers and stream through queued work.
    pub unsafe fn launch(&self, b: WideResidualReadNormBatch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows wide_residual_read_norm requires launch_live",
            ));
        }
        let (ptrs, scalars) = self.validate_launch(b)?;
        unsafe {
            self.program.launch(&ptrs, &scalars, stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    pub unsafe fn launch_live(
        &self,
        b: WideResidualReadNormBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live wide_residual_read_norm cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let (mut ptrs, scalars) = self.validate_launch(b)?;
        ptrs.push(live_ptr);
        unsafe {
            self.program.launch(&ptrs, &scalars, stream)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideResidualWriteReadNormLayout {
    pub hidden: usize,
    pub streams: usize,
    pub has_extra_update: bool,
    pub dual_read: bool,
    pub quantize: bool,
    pub live_rows: bool,
    pub capacity: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct WideResidualWriteReadNormBatch {
    pub rows: usize,
    pub max_forget: f32,
    pub eps: f32,
    pub streams: Buffer,
    pub update: Buffer,
    pub extra_update: Option<Buffer>,
    pub write_logit: Buffer,
    pub retention_logit: Buffer,
    pub new_streams: Buffer,
    pub read_logit: Buffer,
    pub weight: Buffer,
    pub out: Buffer,
    pub quant: Option<Mxfp8QuantOutputs>,
    pub second: Option<WideResidualSecondRead>,
}

pub struct NemoChonkWideResidualWriteReadNorm<'a> {
    program: Program<'a>,
    pub layout: WideResidualWriteReadNormLayout,
}

impl<'a> NemoChonkWideResidualWriteReadNorm<'a> {
    pub fn expected_pointers(
        has_extra_update: bool,
        dual_read: bool,
        quantize: bool,
        live_rows: bool,
    ) -> Vec<&'static str> {
        let mut out = vec!["streams", "update"];
        if has_extra_update {
            out.push("extra_update");
        }
        out.extend([
            "write_logit",
            "retention_logit",
            "new_streams",
            "read_logit",
            "weight",
            "out",
        ]);
        if quantize {
            out.extend(["q_out", "scale_rows", "scale_mma"]);
        }
        if dual_read {
            out.extend(["read_logit2", "weight2", "out2"]);
        }
        if live_rows {
            out.push(crate::LIVE_ROWS_POINTER);
        }
        out
    }

    pub const fn expected_scalar_kinds(dual_read: bool) -> &'static [u8] {
        if dual_read {
            b"ifff"
        } else {
            b"iff"
        }
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkWideResidualDescriptor,
        has_extra_update: bool,
        dual_read: bool,
        quantize: bool,
        live_rows: bool,
    ) -> Result<WideResidualWriteReadNormLayout> {
        let name =
            desc.write_read_norm_program_name(has_extra_update, dual_read, quantize, live_rows)?;
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid(
                "wide_residual_write_read_norm name/capacity",
            ));
        }
        let ptrs = Self::expected_pointers(has_extra_update, dual_read, quantize, live_rows);
        check_abi_pointers_and_scalars(
            spec,
            &ptrs,
            Self::expected_scalar_kinds(dual_read),
            live_rows,
        )?;
        let g = &spec.geometry;
        if g["streams"].as_u64() != Some(desc.streams as u64)
            || g["hidden"].as_u64() != Some(desc.hidden as u64)
            || g["has_extra_update"].as_bool() != Some(has_extra_update)
            || g["dual_read"].as_bool() != Some(dual_read)
            || g["quantize"].as_bool() != Some(quantize)
            || g["store_normed"].as_bool() != Some(true)
            || g["store_scale_rows"].as_bool() != Some(quantize)
            || g["store_scale_mma"].as_bool() != Some(quantize)
            || g["logit_dtype"].as_str() != Some("bfloat16")
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid(
                "wide_residual_write_read_norm geometry",
            ));
        }
        Ok(WideResidualWriteReadNormLayout {
            hidden: desc.hidden,
            streams: desc.streams,
            has_extra_update,
            dual_read,
            quantize,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkWideResidualDescriptor,
        has_extra_update: bool,
        dual_read: bool,
        quantize: bool,
        live_rows: bool,
    ) -> Result<Self> {
        let name =
            desc.write_read_norm_program_name(has_extra_update, dual_read, quantize, live_rows)?;
        let layout = Self::validate_spec(
            programs.spec(&name)?,
            desc,
            has_extra_update,
            dual_read,
            quantize,
            live_rows,
        )?;
        let ptrs = Self::expected_pointers(has_extra_update, dual_read, quantize, live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(
        &self,
        b: WideResidualWriteReadNormBatch,
    ) -> Result<(Vec<*mut c_void>, Vec<Scalar>)> {
        check_rows_i32(b.rows, self.layout.capacity)?;
        check_max_forget(b.max_forget)?;
        check_positive_f32(b.eps, "wide_residual_write_read_norm eps must be positive")?;
        let d = self.layout.hidden;
        let va = vec_align_for_width(d);
        let wide_bytes = checked_prod(&[b.rows, self.layout.streams, d, 2], "wide streams")?;
        let hid_bytes = checked_prod(&[b.rows, d, 2], "wide hidden")?;
        let w_bytes = checked_mul(d, 2, "wide weight")?;
        let logit_bytes = checked_mul(self.layout.streams, 2, "wide logit")?;

        let mut items = vec![(b.streams, wide_bytes), (b.update, hid_bytes)];
        let mut aligns = vec![va, va];
        if self.layout.has_extra_update {
            let extra = b
                .extra_update
                .ok_or(NemoChonkError::Invalid("has_extra_update requires extra_update"))?;
            items.push((extra, hid_bytes));
            aligns.push(va);
        }
        items.push((b.write_logit, logit_bytes));
        aligns.push(2);
        items.push((b.retention_logit, logit_bytes));
        aligns.push(2);
        let new_streams_idx = items.len();
        items.push((b.new_streams, wide_bytes));
        aligns.push(va);
        items.push((b.read_logit, logit_bytes));
        aligns.push(2);
        items.push((b.weight, w_bytes));
        aligns.push(va);
        let out_idx = items.len();
        items.push((b.out, hid_bytes));
        aligns.push(va);

        let mut writable = vec![new_streams_idx, out_idx];
        if self.layout.quantize {
            if d == 0 || !d.is_multiple_of(32) {
                return Err(NemoChonkError::Invalid(
                    "wide_residual_write_read_norm quantize requires positive 32-aligned hidden",
                ));
            }
            let q = b
                .quant
                .ok_or(NemoChonkError::Invalid("quantize=true requires Mxfp8QuantOutputs"))?;
            let groups = d / 32;
            let q_idx = items.len();
            items.push((q.q_out, checked_mul(b.rows, d, "wide q_out")?));
            aligns.push(16);
            items.push((q.scale_rows, checked_mul(b.rows, groups, "wide scale_rows")?));
            aligns.push(4);
            let mma_rows = checked_align_up(b.rows, 128)?;
            items.push((q.scale_mma, checked_mul(mma_rows, groups, "wide scale_mma")?));
            aligns.push(16);
            writable.extend([q_idx, q_idx + 1, q_idx + 2]);
        }
        let mut scalars = vec![
            Scalar::I32(b.rows as i32),
            Scalar::F32(b.max_forget),
            Scalar::F32(b.eps),
        ];
        if self.layout.dual_read {
            let s2 = b
                .second
                .ok_or(NemoChonkError::Invalid("dual_read=true requires WideResidualSecondRead"))?;
            check_positive_f32(s2.eps2, "wide_residual_write_read_norm eps2 must be positive")?;
            let o2_idx = items.len() + 2;
            items.push((s2.read_logit2, logit_bytes));
            aligns.push(2);
            items.push((s2.weight2, w_bytes));
            aligns.push(va);
            items.push((s2.out2, hid_bytes));
            aligns.push(va);
            writable.push(o2_idx);
            scalars.push(Scalar::F32(s2.eps2));
        }
        validate_buffers_ex(&items, &aligns, &writable, &[(0, new_streams_idx)])?;
        Ok((items.into_iter().map(|(buf, _)| buf.ptr).collect(), scalars))
    }

    /// # Safety
    /// Caller retains valid device storage; `new_streams` may alias `streams`.
    pub unsafe fn launch(
        &self,
        b: WideResidualWriteReadNormBatch,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows wide_residual_write_read_norm requires launch_live",
            ));
        }
        let (ptrs, scalars) = self.validate_launch(b)?;
        unsafe {
            self.program.launch(&ptrs, &scalars, stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    pub unsafe fn launch_live(
        &self,
        b: WideResidualWriteReadNormBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live wide_residual_write_read_norm cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let (mut ptrs, scalars) = self.validate_launch(b)?;
        ptrs.push(live_ptr);
        unsafe {
            self.program.launch(&ptrs, &scalars, stream)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AddRmsNormLayout {
    pub hidden: usize,
    pub has_extra_delta: bool,
    pub live_rows: bool,
    pub capacity: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct AddRmsNormBatch {
    pub rows: usize,
    pub eps: f32,
    pub residual: Buffer,
    pub delta: Buffer,
    pub extra_delta: Option<Buffer>,
    pub weight: Buffer,
    pub normed: Buffer,
}

pub struct NemoChonkAddRmsNorm<'a> {
    program: Program<'a>,
    pub layout: AddRmsNormLayout,
}

impl<'a> NemoChonkAddRmsNorm<'a> {
    pub fn expected_pointers(has_extra_delta: bool, live_rows: bool) -> Vec<&'static str> {
        let base: &[&'static str] = if has_extra_delta {
            &["residual", "delta", "extra_delta", "weight", "normed"]
        } else {
            &["residual", "delta", "weight", "normed"]
        };
        with_live_ptr_names(base, live_rows)
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"if"
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkWideResidualDescriptor,
        has_extra_delta: bool,
        live_rows: bool,
    ) -> Result<AddRmsNormLayout> {
        let name = desc.add_rmsnorm_program_name(has_extra_delta, live_rows);
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("add_rmsnorm name/capacity"));
        }
        let ptrs = Self::expected_pointers(has_extra_delta, live_rows);
        check_abi_pointers_and_scalars(spec, &ptrs, b"if", live_rows)?;
        let g = &spec.geometry;
        if g["hidden"].as_u64() != Some(desc.hidden as u64)
            || g["has_extra_delta"].as_bool() != Some(has_extra_delta)
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("add_rmsnorm geometry"));
        }
        Ok(AddRmsNormLayout {
            hidden: desc.hidden,
            has_extra_delta,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkWideResidualDescriptor,
        has_extra_delta: bool,
        live_rows: bool,
    ) -> Result<Self> {
        let name = desc.add_rmsnorm_program_name(has_extra_delta, live_rows);
        let layout = Self::validate_spec(programs.spec(&name)?, desc, has_extra_delta, live_rows)?;
        let ptrs = Self::expected_pointers(has_extra_delta, live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(&self, b: AddRmsNormBatch) -> Result<Vec<*mut c_void>> {
        check_rows_i32(b.rows, self.layout.capacity)?;
        check_positive_f32(b.eps, "add_rmsnorm eps must be finite positive")?;
        let va = vec_align_for_width(self.layout.hidden);
        let hid_bytes = checked_prod(&[b.rows, self.layout.hidden, 2], "add_rmsnorm hidden")?;
        let w_bytes = checked_mul(self.layout.hidden, 2, "add_rmsnorm weight")?;
        let mut items = vec![(b.residual, hid_bytes), (b.delta, hid_bytes)];
        let mut aligns = vec![va, va];
        if self.layout.has_extra_delta {
            let extra = b
                .extra_delta
                .ok_or(NemoChonkError::Invalid("add_rmsnorm requires extra_delta"))?;
            items.push((extra, hid_bytes));
            aligns.push(va);
        }
        items.push((b.weight, w_bytes));
        aligns.push(va);
        let normed_idx = items.len();
        items.push((b.normed, hid_bytes));
        aligns.push(va);
        validate_buffers_ex(&items, &aligns, &[0, normed_idx], &[])?;
        Ok(items.into_iter().map(|(buf, _)| buf.ptr).collect())
    }

    /// # Safety
    /// Caller retains valid device buffers and stream through queued work.
    pub unsafe fn launch(&self, b: AddRmsNormBatch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows add_rmsnorm requires launch_live",
            ));
        }
        let ptrs = self.validate_launch(b)?;
        unsafe {
            self.program
                .launch(&ptrs, &[Scalar::I32(b.rows as i32), Scalar::F32(b.eps)], stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    pub unsafe fn launch_live(
        &self,
        b: AddRmsNormBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live add_rmsnorm cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let mut ptrs = self.validate_launch(b)?;
        ptrs.push(live_ptr);
        unsafe {
            self.program
                .launch(&ptrs, &[Scalar::I32(b.rows as i32), Scalar::F32(b.eps)], stream)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 3. DSA FP8 Indexer Binders (nemochonk_attn.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerNormBf16Layout {
    pub hidden: usize,
    pub live_rows: bool,
    pub capacity: usize,
}

pub struct NemoChonkLayerNormBf16<'a> {
    program: Program<'a>,
    pub layout: LayerNormBf16Layout,
}

impl<'a> NemoChonkLayerNormBf16<'a> {
    pub fn expected_pointers(live_rows: bool) -> Vec<&'static str> {
        with_live_ptr_names(&["x", "weight", "bias", "out"], live_rows)
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"if"
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkIndexerDescriptor,
        live_rows: bool,
    ) -> Result<LayerNormBf16Layout> {
        let name = desc.layernorm_program_name(live_rows);
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("layernorm_bf16 name/capacity"));
        }
        let ptrs = Self::expected_pointers(live_rows);
        check_abi_pointers_and_scalars(spec, &ptrs, b"if", live_rows)?;
        if spec.geometry["hidden"].as_u64() != Some(desc.hidden as u64) || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("layernorm_bf16 geometry"));
        }
        Ok(LayerNormBf16Layout {
            hidden: desc.hidden,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkIndexerDescriptor,
        live_rows: bool,
    ) -> Result<Self> {
        let name = desc.layernorm_program_name(live_rows);
        let layout = Self::validate_spec(programs.spec(&name)?, desc, live_rows)?;
        let ptrs = Self::expected_pointers(live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(
        &self,
        rows: usize,
        eps: f32,
        x: Buffer,
        weight: Buffer,
        bias: Buffer,
        out: Buffer,
    ) -> Result<[*mut c_void; 4]> {
        check_rows_i32(rows, self.layout.capacity)?;
        check_positive_f32(eps, "layernorm_bf16 eps must be finite positive")?;
        let va = vec_align_for_width(self.layout.hidden);
        let row_bytes = checked_prod(&[rows, self.layout.hidden, 2], "layernorm_bf16 row")?;
        let vec_bytes = checked_mul(self.layout.hidden, 2, "layernorm_bf16 param")?;
        let items = [
            (x, row_bytes),
            (weight, vec_bytes),
            (bias, vec_bytes),
            (out, row_bytes),
        ];
        validate_buffers_ex(&items, &[va; 4], &[3], &[(0, 3)])?;
        Ok(items.map(|(buf, _)| buf.ptr))
    }

    /// # Safety
    /// Caller retains valid device buffers; `out` may alias `x`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        rows: usize,
        eps: f32,
        x: Buffer,
        weight: Buffer,
        bias: Buffer,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows layernorm_bf16 requires launch_live",
            ));
        }
        let ptrs = self.validate_launch(rows, eps, x, weight, bias, out)?;
        unsafe {
            self.program
                .launch(&ptrs, &[Scalar::I32(rows as i32), Scalar::F32(eps)], stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_live(
        &self,
        rows: usize,
        eps: f32,
        x: Buffer,
        weight: Buffer,
        bias: Buffer,
        out: Buffer,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live layernorm_bf16 cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let base = self.validate_launch(rows, eps, x, weight, bias, out)?;
        let ptrs = [base[0], base[1], base[2], base[3], live_ptr];
        unsafe {
            self.program
                .launch(&ptrs, &[Scalar::I32(rows as i32), Scalar::F32(eps)], stream)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexQQuantLayout {
    pub num_heads: usize,
    pub live_rows: bool,
    pub capacity: usize,
}

pub struct NemoChonkIndexQQuant<'a> {
    program: Program<'a>,
    pub layout: IndexQQuantLayout,
}

impl<'a> NemoChonkIndexQQuant<'a> {
    pub fn expected_pointers(live_rows: bool) -> Vec<&'static str> {
        with_live_ptr_names(&["query", "weights", "q_fp8", "weights_out"], live_rows)
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"iff"
    }

    pub fn default_weights_scale(num_heads: usize) -> Result<f32> {
        if num_heads == 0 {
            return Err(NemoChonkError::Invalid(
                "index_q_quant num_heads must be positive",
            ));
        }
        let dim = checked_mul(INDEX_HEAD_DIM, num_heads, "index_q_quant weights_scale dim")?;
        Ok((dim as f64).powf(-0.5) as f32)
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkIndexerDescriptor,
        live_rows: bool,
    ) -> Result<IndexQQuantLayout> {
        let name = desc.q_quant_program_name(live_rows);
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("index_q_quant name/capacity"));
        }
        let ptrs = Self::expected_pointers(live_rows);
        check_abi_pointers_and_scalars(spec, &ptrs, b"iff", live_rows)?;
        let g = &spec.geometry;
        if g["num_heads"].as_u64() != Some(desc.index_heads as u64)
            || g["head_dim"].as_u64() != Some(INDEX_HEAD_DIM as u64)
            || g["weights_dtype"].as_str() != Some("bfloat16")
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("index_q_quant geometry"));
        }
        Ok(IndexQQuantLayout {
            num_heads: desc.index_heads,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkIndexerDescriptor,
        live_rows: bool,
    ) -> Result<Self> {
        let name = desc.q_quant_program_name(live_rows);
        let layout = Self::validate_spec(programs.spec(&name)?, desc, live_rows)?;
        let ptrs = Self::expected_pointers(live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_launch(
        &self,
        rows: usize,
        weights_scale: f32,
        amax_floor: f32,
        query: Buffer,
        weights: Buffer,
        q_fp8: Buffer,
        weights_out: Buffer,
    ) -> Result<[*mut c_void; 4]> {
        check_rows_i32(rows, self.layout.capacity)?;
        if !weights_scale.is_finite() {
            return Err(NemoChonkError::Invalid("index_q_quant weights_scale non-finite"));
        }
        check_nonneg_f32(amax_floor, "index_q_quant amax_floor must be finite >= 0")?;
        let h = self.layout.num_heads;
        let items = [
            (
                query,
                checked_prod(&[rows, h, INDEX_HEAD_DIM, 2], "index_q_quant query")?,
            ),
            (weights, checked_prod(&[rows, h, 2], "index_q_quant weights")?),
            (
                q_fp8,
                checked_prod(&[rows, h, INDEX_HEAD_DIM], "index_q_quant q_fp8")?,
            ),
            (
                weights_out,
                checked_prod(&[rows, h, 4], "index_q_quant weights_out")?,
            ),
        ];
        validate_buffers_ex(&items, &[16, 2, 16, 4], &[2, 3], &[])?;
        Ok(items.map(|(buf, _)| buf.ptr))
    }

    /// # Safety
    /// Caller retains valid device buffers and stream through queued work.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        rows: usize,
        weights_scale: f32,
        amax_floor: f32,
        query: Buffer,
        weights: Buffer,
        q_fp8: Buffer,
        weights_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows index_q_quant requires launch_live",
            ));
        }
        let ptrs = self.validate_launch(
            rows,
            weights_scale,
            amax_floor,
            query,
            weights,
            q_fp8,
            weights_out,
        )?;
        unsafe {
            self.program.launch(
                &ptrs,
                &[
                    Scalar::I32(rows as i32),
                    Scalar::F32(weights_scale),
                    Scalar::F32(amax_floor),
                ],
                stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_live(
        &self,
        rows: usize,
        weights_scale: f32,
        amax_floor: f32,
        query: Buffer,
        weights: Buffer,
        q_fp8: Buffer,
        weights_out: Buffer,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live index_q_quant cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let base = self.validate_launch(
            rows,
            weights_scale,
            amax_floor,
            query,
            weights,
            q_fp8,
            weights_out,
        )?;
        let ptrs = [base[0], base[1], base[2], base[3], live_ptr];
        unsafe {
            self.program.launch(
                &ptrs,
                &[
                    Scalar::I32(rows as i32),
                    Scalar::F32(weights_scale),
                    Scalar::F32(amax_floor),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexKWriteLayout {
    pub page_size: usize,
    pub page_bytes: usize,
    pub slot_dtype: NemoChonkSlotDtype,
    pub live_rows: bool,
    pub capacity: usize,
}

pub struct NemoChonkIndexKWrite<'a> {
    program: Program<'a>,
    pub layout: IndexKWriteLayout,
}

impl<'a> NemoChonkIndexKWrite<'a> {
    pub fn expected_pointers(live_rows: bool) -> Vec<&'static str> {
        with_live_ptr_names(
            &[
                "keys",
                "norm_weight",
                "norm_bias",
                "index_k_cache",
                "slot_mapping",
            ],
            live_rows,
        )
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"iff"
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkIndexerDescriptor,
        slot_dtype: NemoChonkSlotDtype,
        live_rows: bool,
    ) -> Result<IndexKWriteLayout> {
        let name = desc.k_write_program_name(slot_dtype, live_rows);
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("index_k_write name/capacity"));
        }
        let ptrs = Self::expected_pointers(live_rows);
        check_abi_pointers_and_scalars(spec, &ptrs, b"iff", live_rows)?;
        let page_bytes = checked_mul(desc.page_size, INDEX_RECORD_BYTES, "index_k_write page_bytes")?;
        let g = &spec.geometry;
        if g["page_size"].as_u64() != Some(desc.page_size as u64)
            || g["head_dim"].as_u64() != Some(INDEX_HEAD_DIM as u64)
            || g["record_bytes"].as_u64() != Some(INDEX_RECORD_BYTES as u64)
            || g["page_bytes"].as_u64() != Some(page_bytes as u64)
            || g["slot_dtype"].as_str() != Some(slot_dtype.as_str())
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("index_k_write geometry"));
        }
        Ok(IndexKWriteLayout {
            page_size: desc.page_size,
            page_bytes,
            slot_dtype,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkIndexerDescriptor,
        slot_dtype: NemoChonkSlotDtype,
        live_rows: bool,
    ) -> Result<Self> {
        let name = desc.k_write_program_name(slot_dtype, live_rows);
        let layout = Self::validate_spec(programs.spec(&name)?, desc, slot_dtype, live_rows)?;
        let ptrs = Self::expected_pointers(live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_launch(
        &self,
        rows: usize,
        pool_pages: usize,
        eps: f32,
        amax_floor: f32,
        keys: Buffer,
        norm_weight: Buffer,
        norm_bias: Buffer,
        index_k_cache: Buffer,
        slot_mapping: Buffer,
    ) -> Result<[*mut c_void; 5]> {
        check_rows_i32(rows, self.layout.capacity)?;
        if pool_pages == 0 {
            return Err(NemoChonkError::Invalid("index_k_write pool_pages must be positive"));
        }
        check_positive_f32(eps, "index_k_write eps must be finite positive")?;
        check_nonneg_f32(amax_floor, "index_k_write amax_floor must be finite >= 0")?;
        let items = [
            (keys, checked_prod(&[rows, INDEX_HEAD_DIM, 2], "index_k_write keys")?),
            (norm_weight, INDEX_HEAD_DIM * 2),
            (norm_bias, INDEX_HEAD_DIM * 2),
            (
                index_k_cache,
                checked_mul(pool_pages, self.layout.page_bytes, "index_k_write cache")?,
            ),
            (
                slot_mapping,
                checked_mul(rows, self.layout.slot_dtype.bytes(), "index_k_write slots")?,
            ),
        ];
        validate_buffers_ex(
            &items,
            &[16, 16, 16, 16, self.layout.slot_dtype.align()],
            &[3],
            &[],
        )?;
        Ok(items.map(|(buf, _)| buf.ptr))
    }

    /// # Safety
    /// Caller retains valid device buffers and in-bounds `slot_mapping` entries.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        rows: usize,
        pool_pages: usize,
        eps: f32,
        amax_floor: f32,
        keys: Buffer,
        norm_weight: Buffer,
        norm_bias: Buffer,
        index_k_cache: Buffer,
        slot_mapping: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows index_k_write requires launch_live",
            ));
        }
        let ptrs = self.validate_launch(
            rows,
            pool_pages,
            eps,
            amax_floor,
            keys,
            norm_weight,
            norm_bias,
            index_k_cache,
            slot_mapping,
        )?;
        unsafe {
            self.program.launch(
                &ptrs,
                &[
                    Scalar::I32(rows as i32),
                    Scalar::F32(eps),
                    Scalar::F32(amax_floor),
                ],
                stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_live(
        &self,
        rows: usize,
        pool_pages: usize,
        eps: f32,
        amax_floor: f32,
        keys: Buffer,
        norm_weight: Buffer,
        norm_bias: Buffer,
        index_k_cache: Buffer,
        slot_mapping: Buffer,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live index_k_write cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let base = self.validate_launch(
            rows,
            pool_pages,
            eps,
            amax_floor,
            keys,
            norm_weight,
            norm_bias,
            index_k_cache,
            slot_mapping,
        )?;
        let ptrs = [base[0], base[1], base[2], base[3], base[4], live_ptr];
        unsafe {
            self.program.launch(
                &ptrs,
                &[
                    Scalar::I32(rows as i32),
                    Scalar::F32(eps),
                    Scalar::F32(amax_floor),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

const INDEX_TOPK_PTRS: [&str; 7] = [
    "q_fp8",
    "weights",
    "index_k_cache",
    "page_table",
    "cache_lengths",
    "output_indices",
    "scratch",
];
const INDEX_TOPK_ALIGNS: [usize; 7] = [16, 4, 16, 4, 4, 4, 16];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexTopKLayout {
    pub num_heads: usize,
    pub max_rows: usize,
    pub max_pages: usize,
    pub mode: NemoChonkMqaMode,
    pub topk: usize,
    pub output_space: NemoChonkIndexSpace,
    pub scratch_bytes: usize,
    pub runtime_sm_count: bool,
    pub live_rows: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct IndexTopKBatch {
    pub rows: usize,
    pub pool_pages: usize,
    pub table_width: usize,
    pub table_stride: usize,
    pub device_sm_count: Option<usize>,
    pub q_fp8: Buffer,
    pub weights: Buffer,
    pub index_k_cache: Buffer,
    pub page_table: Buffer,
    pub cache_lengths: Buffer,
    pub output_indices: Buffer,
    pub scratch: Buffer,
}

pub struct NemoChonkIndexTopK<'a> {
    program: Program<'a>,
    pub layout: IndexTopKLayout,
}

impl<'a> NemoChonkIndexTopK<'a> {
    pub fn expected_pointers(live_rows: bool) -> Vec<&'static str> {
        with_live_ptr_names(&INDEX_TOPK_PTRS, live_rows)
    }

    pub const fn expected_scalar_kinds(runtime_sm_count: bool) -> &'static [u8] {
        if runtime_sm_count {
            b"iiii"
        } else {
            b"iii"
        }
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkIndexerDescriptor,
        mode: NemoChonkMqaMode,
        max_rows: usize,
        output_space: NemoChonkIndexSpace,
        live_rows: bool,
    ) -> Result<IndexTopKLayout> {
        let name = desc.topk_program_name(mode, max_rows, output_space, live_rows)?;
        if spec.name != name || spec.capacity_rows as usize != max_rows {
            return Err(NemoChonkError::Invalid("index_topk name/capacity"));
        }
        let g = &spec.geometry;
        let narrow_fused = uses_narrow_fused_decode(desc.index_heads, max_rows, mode, desc.topk);
        // The shared serving table distinguishes NemoChonk's barrier-free narrow
        // indexer from co-resident fused kernels. Standalone SparkInfer records
        // the underlying paged_fused route for the same narrow ABI.
        let serving = (desc == NemoChonkIndexerDescriptor::from_geometry(NemoChonkGeometry::NANO)
            || desc == NemoChonkIndexerDescriptor::from_geometry(NemoChonkGeometry::FLASH))
            && matches!(max_rows, DECODE_ROWS | WIDE_DECODE_ROWS)
            && output_space == NemoChonkIndexSpace::Logical
            && g["route"].as_str() == Some("narrow_fused")
            && g.get("minimum_sms").is_none();
        let expected_route = match mode {
            NemoChonkMqaMode::Prefill => "packed_contiguous",
            NemoChonkMqaMode::Decode if narrow_fused && serving => "narrow_fused",
            NemoChonkMqaMode::Decode if narrow_fused => "paged_fused",
            NemoChonkMqaMode::Decode => "paged_tiled",
        };
        let expected_runtime_sm_count = expected_route == "paged_tiled" && max_rows < DECODE_ROWS;
        let runtime_sm_count = g["runtime_sm_count"]
            .as_bool()
            .ok_or(NemoChonkError::Invalid("index_topk missing runtime_sm_count"))?;
        if runtime_sm_count != expected_runtime_sm_count {
            return Err(NemoChonkError::Invalid("index_topk runtime_sm_count mismatch"));
        }
        let ptrs = Self::expected_pointers(live_rows);
        check_abi_pointers_and_scalars(
            spec,
            &ptrs,
            Self::expected_scalar_kinds(runtime_sm_count),
            live_rows,
        )?;
        let max_pages = g["max_pages"]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .ok_or(NemoChonkError::Invalid("index_topk missing max_pages"))?;
        let expected_supertile = if narrow_fused {
            0
        } else {
            index_topk_supertile_tokens(desc.index_heads, max_pages, mode, desc.topk)?
        };
        if g["num_heads"].as_u64() != Some(desc.index_heads as u64)
            || g["head_dim"].as_u64() != Some(INDEX_HEAD_DIM as u64)
            || g["topk"].as_u64() != Some(desc.topk as u64)
            || g["max_rows"].as_u64() != Some(max_rows as u64)
            || g["mode"].as_str() != Some(mode.as_str())
            || g["output_index_space"].as_str() != Some(output_space.as_str())
            || g["deterministic"].as_bool() != Some(true)
            || g["route"].as_str() != Some(expected_route)
            || g["supertile_tokens"].as_u64() != Some(expected_supertile as u64)
        {
            return Err(NemoChonkError::Invalid("index_topk manifest geometry mismatch"));
        }
        let expected_scratch =
            index_topk_scratch_bytes(desc.index_heads, max_rows, max_pages, mode, desc.topk)?;
        if spec.scratch.len() != 1
            || spec.scratch.get("scratch") != Some(&(expected_scratch as u64))
        {
            return Err(NemoChonkError::Invalid("index_topk scratch mismatch"));
        }
        Ok(IndexTopKLayout {
            num_heads: desc.index_heads,
            max_rows,
            max_pages,
            mode,
            topk: desc.topk,
            output_space,
            scratch_bytes: expected_scratch,
            runtime_sm_count,
            live_rows,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkIndexerDescriptor,
        mode: NemoChonkMqaMode,
        max_rows: usize,
        output_space: NemoChonkIndexSpace,
        live_rows: bool,
    ) -> Result<Self> {
        let name = desc.topk_program_name(mode, max_rows, output_space, live_rows)?;
        let layout = Self::validate_spec(
            programs.spec(&name)?,
            desc,
            mode,
            max_rows,
            output_space,
            live_rows,
        )?;
        let ptrs = Self::expected_pointers(live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(&self, b: IndexTopKBatch) -> Result<([*mut c_void; 7], Vec<Scalar>)> {
        let rows_i32 = check_rows_i32(b.rows, self.layout.max_rows)?;
        if b.pool_pages == 0 || b.table_width == 0 || b.table_width > self.layout.max_pages {
            return Err(NemoChonkError::Invalid(
                "index_topk pool_pages or table_width out of bounds",
            ));
        }
        if self.layout.mode == NemoChonkMqaMode::Decode && b.table_stride < b.table_width {
            return Err(NemoChonkError::Invalid(
                "index_topk decode table_stride < table_width",
            ));
        }
        let tw_i32 =
            i32::try_from(b.table_width).map_err(|_| NemoChonkError::Overflow("table_width"))?;
        let ts_i32 =
            i32::try_from(b.table_stride).map_err(|_| NemoChonkError::Overflow("table_stride"))?;
        let mut scalars = vec![
            Scalar::I32(rows_i32),
            Scalar::I32(tw_i32),
            Scalar::I32(ts_i32),
        ];
        if self.layout.runtime_sm_count {
            let sm = b
                .device_sm_count
                .filter(|&v| v > 0)
                .ok_or(NemoChonkError::Invalid("index_topk requires device_sm_count"))?;
            let ctas = sm.div_ceil(self.layout.max_rows).max(1);
            if ctas > CUDA_MAX_GRID_YZ {
                return Err(NemoChonkError::Invalid("index_topk device_sm_count exceeds gridDim.y"));
            }
            let sm_i32 = i32::try_from(sm).map_err(|_| NemoChonkError::Overflow("sm_count"))?;
            scalars.push(Scalar::I32(sm_i32));
        }
        let table_bytes = match self.layout.mode {
            NemoChonkMqaMode::Prefill => checked_mul(b.table_width, 4, "index_topk prefill table")?,
            NemoChonkMqaMode::Decode => {
                checked_prod(&[b.rows, b.table_stride, 4], "index_topk decode table")?
            }
        };
        let items = [
            (
                b.q_fp8,
                checked_prod(
                    &[b.rows, self.layout.num_heads, INDEX_HEAD_DIM],
                    "index_topk q_fp8",
                )?,
            ),
            (
                b.weights,
                checked_prod(&[b.rows, self.layout.num_heads, 4], "index_topk weights")?,
            ),
            (
                b.index_k_cache,
                checked_mul(b.pool_pages, INDEX_PAGE_BYTES, "index_topk cache")?,
            ),
            (b.page_table, table_bytes),
            (
                b.cache_lengths,
                checked_mul(b.rows, 4, "index_topk cache_lengths")?,
            ),
            (
                b.output_indices,
                checked_prod(&[b.rows, self.layout.topk, 4], "index_topk output_indices")?,
            ),
            (b.scratch, self.layout.scratch_bytes),
        ];
        validate_buffers_ex(&items, &INDEX_TOPK_ALIGNS, &[5, 6], &[])?;
        Ok((items.map(|(buf, _)| buf.ptr), scalars))
    }

    /// # Safety
    /// Caller retains valid device buffers and in-bounds page table / cache length entries.
    pub unsafe fn launch(&self, b: IndexTopKBatch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows index_topk requires launch_live",
            ));
        }
        let (ptrs, scalars) = self.validate_launch(b)?;
        unsafe {
            self.program.launch(&ptrs, &scalars, stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    pub unsafe fn launch_live(
        &self,
        b: IndexTopKBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live index_topk cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let (base, scalars) = self.validate_launch(b)?;
        let ptrs = [
            base[0], base[1], base[2], base[3], base[4], base[5], base[6], live_ptr,
        ];
        unsafe {
            self.program.launch(&ptrs, &scalars, stream)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 4. NoPE Sparse / Dense MQA & KV Cache Write Binders (nemochonk_attn.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheWriteLayout {
    pub kv_format: NemoChonkKvFormat,
    pub page_size: usize,
    pub row_bytes: usize,
    pub page_bytes: usize,
    pub slot_dtype: NemoChonkSlotDtype,
    pub live_rows: bool,
    pub capacity: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct KvCacheWriteBatch {
    pub rows: usize,
    pub pool_pages: usize,
    /// Only used for `NemoChonkKvFormat::Fp8` (`>= 0.0`, default `0.0`).
    pub scale_floor: f32,
    pub key: Buffer,
    pub value: Buffer,
    pub kv_cache: Buffer,
    pub slot_mapping: Buffer,
}

pub struct NemoChonkKvCacheWrite<'a> {
    program: Program<'a>,
    pub layout: KvCacheWriteLayout,
}

impl<'a> NemoChonkKvCacheWrite<'a> {
    pub fn expected_pointers(live_rows: bool) -> Vec<&'static str> {
        with_live_ptr_names(&["key", "value", "kv_cache", "slot_mapping"], live_rows)
    }

    pub const fn expected_scalar_kinds(kv_format: NemoChonkKvFormat) -> &'static [u8] {
        match kv_format {
            NemoChonkKvFormat::Fp8 => b"if",
            _ => b"i",
        }
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        kv_format: NemoChonkKvFormat,
        page_size: usize,
        slot_dtype: NemoChonkSlotDtype,
        live_rows: bool,
    ) -> Result<KvCacheWriteLayout> {
        let name = NemoChonkMqaDescriptor::kv_write_program_name(
            kv_format, page_size, slot_dtype, live_rows,
        )?;
        if spec.name != name || spec.capacity_rows == 0 || page_size == 0 {
            return Err(NemoChonkError::Invalid("kv_cache_write name/capacity"));
        }
        if kv_format.integer().is_some() && spec.capacity_rows as usize != PREFILL_ROWS {
            return Err(NemoChonkError::Invalid("K1 writer capacity"));
        }
        let ptrs = Self::expected_pointers(live_rows);
        check_abi_pointers_and_scalars(
            spec,
            &ptrs,
            Self::expected_scalar_kinds(kv_format),
            live_rows,
        )?;
        let row_bytes = kv_format.row_bytes();
        let page_bytes = kv_format.page_bytes(page_size)?;
        let g = &spec.geometry;
        if g["kv_format"].as_str() != Some(kv_format.as_str())
            || g["page_size"].as_u64() != Some(page_size as u64)
            || g["head_dim"].as_u64() != Some(MQA_HEAD_DIM as u64)
            || g["row_bytes"].as_u64() != Some(row_bytes as u64)
            || g["page_bytes"].as_u64() != Some(page_bytes as u64)
            || g["slot_dtype"].as_str() != Some(slot_dtype.as_str())
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("kv_cache_write geometry"));
        }
        Ok(KvCacheWriteLayout {
            kv_format,
            page_size,
            row_bytes,
            page_bytes,
            slot_dtype,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        kv_format: NemoChonkKvFormat,
        page_size: usize,
        slot_dtype: NemoChonkSlotDtype,
        live_rows: bool,
    ) -> Result<Self> {
        let name = NemoChonkMqaDescriptor::kv_write_program_name(
            kv_format, page_size, slot_dtype, live_rows,
        )?;
        let layout =
            Self::validate_spec(programs.spec(&name)?, kv_format, page_size, slot_dtype, live_rows)?;
        let ptrs = Self::expected_pointers(live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(&self, b: KvCacheWriteBatch) -> Result<([*mut c_void; 4], Vec<Scalar>)> {
        let rows_i32 = check_rows_i32(b.rows, self.layout.capacity)?;
        if b.pool_pages == 0 {
            return Err(NemoChonkError::Invalid(
                "kv_cache_write pool_pages must be positive",
            ));
        }
        let scalars = match self.layout.kv_format {
            NemoChonkKvFormat::Fp8 => {
                check_nonneg_f32(b.scale_floor, "kv_cache_write scale_floor must be finite >= 0")?;
                vec![Scalar::I32(rows_i32), Scalar::F32(b.scale_floor)]
            }
            _ => vec![Scalar::I32(rows_i32)],
        };
        let kv_vec = checked_prod(&[b.rows, MQA_HEAD_DIM, 2], "kv_cache_write k/v")?;
        let items = [
            (b.key, kv_vec),
            (b.value, kv_vec),
            (
                b.kv_cache,
                checked_mul(b.pool_pages, self.layout.page_bytes, "kv_cache_write pool")?,
            ),
            (
                b.slot_mapping,
                checked_mul(b.rows, self.layout.slot_dtype.bytes(), "kv_cache_write slots")?,
            ),
        ];
        validate_buffers_ex(
            &items,
            &[16, 16, 16, self.layout.slot_dtype.align()],
            &[2],
            &[],
        )?;
        Ok((items.map(|(buf, _)| buf.ptr), scalars))
    }

    /// # Safety
    /// Caller retains valid device buffers and in-bounds `slot_mapping` entries.
    pub unsafe fn launch(&self, b: KvCacheWriteBatch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows kv_cache_write requires launch_live",
            ));
        }
        let (ptrs, scalars) = self.validate_launch(b)?;
        unsafe {
            self.program.launch(&ptrs, &scalars, stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    pub unsafe fn launch_live(
        &self,
        b: KvCacheWriteBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live kv_cache_write cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let (base, scalars) = self.validate_launch(b)?;
        let ptrs = [base[0], base[1], base[2], base[3], live_ptr];
        unsafe {
            self.program.launch(&ptrs, &scalars, stream)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseMqaLayout {
    pub num_q_heads: usize,
    pub max_rows: usize,
    pub kv_format: NemoChonkKvFormat,
    pub mode: NemoChonkMqaMode,
    pub selection: NemoChonkSelectionMode,
    pub page_size: usize,
    pub page_bytes: usize,
    pub topk: usize,
    pub num_splits: usize,
    pub store_lse: bool,
    pub scratch_bytes: usize,
    pub live_rows: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SparseMqaBatch {
    pub rows: usize,
    pub num_cache_pages: usize,
    pub table_batch: usize,
    pub table_width: usize,
    pub topk_width: usize,
    pub sm_scale: f32,
    pub query: Buffer,
    pub kv_cache: Buffer,
    pub block_table: Buffer,
    pub request_ids: Buffer,
    pub topk_indices: Option<Buffer>,
    pub cache_seqlens: Buffer,
    pub output: Buffer,
    pub lse_out: Option<Buffer>,
    pub scratch: Buffer,
}

pub struct NemoChonkSparseMqa<'a> {
    program: Program<'a>,
    pub layout: SparseMqaLayout,
}

impl<'a> NemoChonkSparseMqa<'a> {
    pub fn expected_pointers(
        selection: NemoChonkSelectionMode,
        store_lse: bool,
        live_rows: bool,
    ) -> Vec<&'static str> {
        let mut out = vec!["query", "kv_cache", "block_table", "request_ids"];
        if selection == NemoChonkSelectionMode::Sparse {
            out.push("topk_indices");
        }
        out.extend(["cache_seqlens", "output"]);
        if store_lse {
            out.push("lse_out");
        }
        out.push("scratch");
        if live_rows {
            out.push(crate::LIVE_ROWS_POINTER);
        }
        out
    }

    /// Note: scalar #1 (`num_cache_pages`) is `int64` (`'l'`) for 64-bit pool addressing!
    pub const fn expected_scalar_kinds(selection: NemoChonkSelectionMode) -> &'static [u8] {
        match selection {
            NemoChonkSelectionMode::Sparse => b"iliiif",
            NemoChonkSelectionMode::Dense => b"iliif",
        }
    }

    pub const fn default_sm_scale() -> f32 {
        0.0625 // 256^-0.5
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkMqaDescriptor,
        mode: NemoChonkMqaMode,
        selection: NemoChonkSelectionMode,
        max_rows: usize,
        live_rows: bool,
    ) -> Result<SparseMqaLayout> {
        let name = desc.attention_program_name(mode, selection, max_rows, live_rows)?;
        if spec.name != name || spec.capacity_rows as usize != max_rows {
            return Err(NemoChonkError::Invalid("sparse_mqa name/capacity"));
        }
        let g = &spec.geometry;
        let store_lse = g["store_lse"].as_bool().unwrap_or(false);
        if desc.kv_format.integer().is_some()
            && (g["has_cache_seqlens"] != true || g["store_lse"] != false)
        {
            return Err(NemoChonkError::Invalid("K1 sparse_mqa contract"));
        }
        let ptrs = Self::expected_pointers(selection, store_lse, live_rows);
        check_abi_pointers_and_scalars(
            spec,
            &ptrs,
            Self::expected_scalar_kinds(selection),
            live_rows,
        )?;
        let num_splits = g["num_splits"]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .ok_or(NemoChonkError::Invalid("sparse_mqa missing num_splits"))?;
        if num_splits != mode.default_splits() {
            return Err(NemoChonkError::Invalid(
                "sparse_mqa num_splits disagrees with mode invariant (decode=8, prefill=1)",
            ));
        }
        let row_bytes = desc.kv_format.row_bytes();
        let page_bytes = desc.kv_format.page_bytes(desc.page_size)?;
        if g["num_q_heads"].as_u64() != Some(desc.num_q_heads as u64)
            || g["num_kv_heads"].as_u64() != Some(MQA_KV_HEADS as u64)
            || g["head_dim"].as_u64() != Some(MQA_HEAD_DIM as u64)
            || g["max_rows"].as_u64() != Some(max_rows as u64)
            || g["kv_format"].as_str() != Some(desc.kv_format.as_str())
            || g["mode"].as_str() != Some(mode.as_str())
            || g["selection_mode"].as_str() != Some(selection.as_str())
            || g["page_size"].as_u64() != Some(desc.page_size as u64)
            || g["topk"].as_u64() != Some(desc.topk as u64)
            || g["row_bytes"].as_u64() != Some(row_bytes as u64)
            || g["page_bytes"].as_u64() != Some(page_bytes as u64)
        {
            return Err(NemoChonkError::Invalid("sparse_mqa manifest geometry mismatch"));
        }
        let expected_scratch =
            sparse_mqa_scratch_bytes(desc.num_q_heads, max_rows, mode, Some(num_splits))?;
        if spec.scratch.len() != 1
            || spec.scratch.get("scratch") != Some(&(expected_scratch as u64))
        {
            return Err(NemoChonkError::Invalid("sparse_mqa scratch mismatch"));
        }
        Ok(SparseMqaLayout {
            num_q_heads: desc.num_q_heads,
            max_rows,
            kv_format: desc.kv_format,
            mode,
            selection,
            page_size: desc.page_size,
            page_bytes,
            topk: desc.topk,
            num_splits,
            store_lse,
            scratch_bytes: expected_scratch,
            live_rows,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkMqaDescriptor,
        mode: NemoChonkMqaMode,
        selection: NemoChonkSelectionMode,
        max_rows: usize,
        live_rows: bool,
    ) -> Result<Self> {
        let name = desc.attention_program_name(mode, selection, max_rows, live_rows)?;
        let layout = Self::validate_spec(
            programs.spec(&name)?,
            desc,
            mode,
            selection,
            max_rows,
            live_rows,
        )?;
        let ptrs = Self::expected_pointers(selection, layout.store_lse, live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(&self, b: SparseMqaBatch) -> Result<(Vec<*mut c_void>, Vec<Scalar>)> {
        let rows_i32 = check_rows_i32(b.rows, self.layout.max_rows)?;
        if b.num_cache_pages == 0 || b.table_batch == 0 || b.table_width == 0 {
            return Err(NemoChonkError::Invalid(
                "sparse_mqa num_cache_pages, table_batch, and table_width must be positive",
            ));
        }
        if !b.sm_scale.is_finite() {
            return Err(NemoChonkError::Invalid("sparse_mqa sm_scale must be finite"));
        }
        let pages_i64 = i64::try_from(b.num_cache_pages)
            .map_err(|_| NemoChonkError::Overflow("num_cache_pages i64"))?;
        let tb_i32 =
            i32::try_from(b.table_batch).map_err(|_| NemoChonkError::Overflow("table_batch"))?;
        let tw_i32 =
            i32::try_from(b.table_width).map_err(|_| NemoChonkError::Overflow("table_width"))?;
        let q_bytes = checked_prod(
            &[b.rows, self.layout.num_q_heads, MQA_HEAD_DIM, 2],
            "sparse_mqa query/output",
        )?;
        let kv_bytes = checked_mul(b.num_cache_pages, self.layout.page_bytes, "sparse_mqa kv_cache")?;
        let bt_bytes = checked_prod(&[b.table_batch, b.table_width, 4], "sparse_mqa block_table")?;
        let row_i32 = checked_mul(b.rows, 4, "sparse_mqa row i32")?;

        let mut items = vec![
            (b.query, q_bytes),
            (b.kv_cache, kv_bytes),
            (b.block_table, bt_bytes),
            (b.request_ids, row_i32),
        ];
        let mut aligns = vec![16usize, 16, 4, 4];
        let mut scalars = vec![
            Scalar::I32(rows_i32),
            Scalar::I64(pages_i64),
            Scalar::I32(tb_i32),
            Scalar::I32(tw_i32),
        ];
        if self.layout.selection == NemoChonkSelectionMode::Sparse {
            if b.topk_width == 0 {
                return Err(NemoChonkError::Invalid(
                    "sparse_mqa topk_width must be positive",
                ));
            }
            let tk_i32 =
                i32::try_from(b.topk_width).map_err(|_| NemoChonkError::Overflow("topk_width"))?;
            let topk_buf = b
                .topk_indices
                .ok_or(NemoChonkError::Invalid("sparse_mqa requires topk_indices"))?;
            items.push((
                topk_buf,
                checked_prod(&[b.rows, b.topk_width, 4], "sparse_mqa topk_indices")?,
            ));
            aligns.push(4);
            scalars.push(Scalar::I32(tk_i32));
        }
        scalars.push(Scalar::F32(b.sm_scale));

        items.push((b.cache_seqlens, row_i32));
        aligns.push(4);
        let out_idx = items.len();
        items.push((b.output, q_bytes));
        aligns.push(16);
        let mut writable = vec![out_idx];
        if self.layout.store_lse {
            let lse = b
                .lse_out
                .ok_or(NemoChonkError::Invalid("store_lse=true requires lse_out"))?;
            let lse_idx = items.len();
            items.push((
                lse,
                checked_prod(&[b.rows, self.layout.num_q_heads, 4], "sparse_mqa lse_out")?,
            ));
            aligns.push(4);
            writable.push(lse_idx);
        }
        let scratch_idx = items.len();
        items.push((b.scratch, self.layout.scratch_bytes));
        aligns.push(16);
        if self.layout.scratch_bytes > 0 {
            writable.push(scratch_idx);
        }
        validate_buffers_ex(&items, &aligns, &writable, &[])?;
        Ok((items.into_iter().map(|(buf, _)| buf.ptr).collect(), scalars))
    }

    /// # Safety
    /// Caller retains valid device storage and in-bounds indices/page tables.
    pub unsafe fn launch(&self, b: SparseMqaBatch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows sparse_mqa requires launch_live",
            ));
        }
        let (ptrs, scalars) = self.validate_launch(b)?;
        unsafe {
            self.program.launch(&ptrs, &scalars, stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    pub unsafe fn launch_live(
        &self,
        b: SparseMqaBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live sparse_mqa cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let (mut ptrs, scalars) = self.validate_launch(b)?;
        ptrs.push(live_ptr);
        unsafe {
            self.program.launch(&ptrs, &scalars, stream)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 5. Router, Latent/Plain RMSNorm, and Expert Input Wire Quant (nemochonk_router.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouterLayout {
    pub experts: usize,
    pub topk: usize,
    pub bias_space: NemoChonkRouterBiasSpace,
    pub live_rows: bool,
    pub capacity: usize,
}

pub struct NemoChonkRouter<'a> {
    program: Program<'a>,
    pub layout: RouterLayout,
}

impl<'a> NemoChonkRouter<'a> {
    pub fn expected_pointers(live_rows: bool) -> Vec<&'static str> {
        with_live_ptr_names(&["logits", "bias", "ids", "weights"], live_rows)
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"i"
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkRouterDescriptor,
        live_rows: bool,
    ) -> Result<RouterLayout> {
        let name = desc.router_program_name(live_rows);
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("router name/capacity"));
        }
        let ptrs = Self::expected_pointers(live_rows);
        check_abi_pointers_and_scalars(spec, &ptrs, b"i", live_rows)?;
        let g = &spec.geometry;
        if g["experts"].as_u64() != Some(NUM_EXPERTS as u64)
            || g["topk"].as_u64() != Some(EXPERT_TOPK as u64)
            || g["bias_space"].as_str() != Some(desc.bias_space.as_str())
            || !approx_eq(g["routed_scale"].as_f64(), ROUTED_SCALE)
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("router manifest geometry mismatch"));
        }
        Ok(RouterLayout {
            experts: NUM_EXPERTS,
            topk: EXPERT_TOPK,
            bias_space: desc.bias_space,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkRouterDescriptor,
        live_rows: bool,
    ) -> Result<Self> {
        let name = desc.router_program_name(live_rows);
        let layout = Self::validate_spec(programs.spec(&name)?, desc, live_rows)?;
        let ptrs = Self::expected_pointers(live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(
        &self,
        rows: usize,
        logits: Buffer,
        bias: Buffer,
        ids: Buffer,
        weights: Buffer,
    ) -> Result<[*mut c_void; 4]> {
        check_rows_i32(rows, self.layout.capacity)?;
        let items = [
            (
                logits,
                checked_prod(&[rows, self.layout.experts, 4], "router logits")?,
            ),
            (bias, checked_mul(self.layout.experts, 4, "router bias")?),
            (ids, checked_prod(&[rows, self.layout.topk, 4], "router ids")?),
            (
                weights,
                checked_prod(&[rows, self.layout.topk, 4], "router weights")?,
            ),
        ];
        validate_buffers_ex(&items, &[16, 16, 16, 16], &[2, 3], &[])?;
        Ok(items.map(|(buf, _)| buf.ptr))
    }

    /// # Safety
    /// Caller retains valid device buffers and stream through queued work.
    pub unsafe fn launch(
        &self,
        rows: usize,
        logits: Buffer,
        bias: Buffer,
        ids: Buffer,
        weights: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows router requires launch_live",
            ));
        }
        let ptrs = self.validate_launch(rows, logits, bias, ids, weights)?;
        unsafe {
            self.program.launch(&ptrs, &[Scalar::I32(rows as i32)], stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_live(
        &self,
        rows: usize,
        logits: Buffer,
        bias: Buffer,
        ids: Buffer,
        weights: Buffer,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live router cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let base = self.validate_launch(rows, logits, bias, ids, weights)?;
        let ptrs = [base[0], base[1], base[2], base[3], live_ptr];
        unsafe {
            self.program.launch(&ptrs, &[Scalar::I32(rows as i32)], stream)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RmsNormLayout {
    pub hidden: usize,
    pub live_rows: bool,
    pub capacity: usize,
}

pub struct NemoChonkRmsNorm<'a> {
    program: Program<'a>,
    pub layout: RmsNormLayout,
}

impl<'a> NemoChonkRmsNorm<'a> {
    pub fn expected_pointers(live_rows: bool) -> Vec<&'static str> {
        with_live_ptr_names(&["x", "weight", "out"], live_rows)
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"if"
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        hidden: usize,
        live_rows: bool,
    ) -> Result<RmsNormLayout> {
        let name = NemoChonkRouterDescriptor::rmsnorm_program_name(hidden, live_rows)?;
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("rmsnorm name/capacity"));
        }
        let ptrs = Self::expected_pointers(live_rows);
        check_abi_pointers_and_scalars(spec, &ptrs, b"if", live_rows)?;
        if spec.geometry["hidden"].as_u64() != Some(hidden as u64) || !spec.scratch.is_empty() {
            return Err(NemoChonkError::Invalid("rmsnorm geometry"));
        }
        Ok(RmsNormLayout {
            hidden,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(programs: &'a Programs<'a>, hidden: usize, live_rows: bool) -> Result<Self> {
        let name = NemoChonkRouterDescriptor::rmsnorm_program_name(hidden, live_rows)?;
        let layout = Self::validate_spec(programs.spec(&name)?, hidden, live_rows)?;
        let ptrs = Self::expected_pointers(live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(
        &self,
        rows: usize,
        eps: f32,
        x: Buffer,
        weight: Buffer,
        out: Buffer,
    ) -> Result<[*mut c_void; 3]> {
        check_rows_i32(rows, self.layout.capacity)?;
        check_positive_f32(eps, "rmsnorm eps must be finite positive")?;
        let row_bytes = checked_prod(&[rows, self.layout.hidden, 2], "rmsnorm row")?;
        let w_bytes = checked_mul(self.layout.hidden, 2, "rmsnorm weight")?;
        let items = [(x, row_bytes), (weight, w_bytes), (out, row_bytes)];
        validate_buffers_ex(&items, &[16, 16, 16], &[2], &[(0, 2)])?;
        Ok(items.map(|(buf, _)| buf.ptr))
    }

    /// # Safety
    /// Caller retains valid device buffers; `out` may alias `x`.
    pub unsafe fn launch(
        &self,
        rows: usize,
        eps: f32,
        x: Buffer,
        weight: Buffer,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows rmsnorm requires launch_live",
            ));
        }
        let ptrs = self.validate_launch(rows, eps, x, weight, out)?;
        unsafe {
            self.program
                .launch(&ptrs, &[Scalar::I32(rows as i32), Scalar::F32(eps)], stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_live(
        &self,
        rows: usize,
        eps: f32,
        x: Buffer,
        weight: Buffer,
        out: Buffer,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live rmsnorm cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let base = self.validate_launch(rows, eps, x, weight, out)?;
        let ptrs = [base[0], base[1], base[2], live_ptr];
        unsafe {
            self.program
                .launch(&ptrs, &[Scalar::I32(rows as i32), Scalar::F32(eps)], stream)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertInputQuantLayout {
    pub hidden: usize,
    pub row_bytes: usize,
    pub live_rows: bool,
    pub capacity: usize,
}

pub struct NemoChonkExpertInputQuant<'a> {
    program: Program<'a>,
    pub layout: ExpertInputQuantLayout,
}

impl<'a> NemoChonkExpertInputQuant<'a> {
    pub fn expected_pointers(live_rows: bool) -> Vec<&'static str> {
        with_live_ptr_names(
            &["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"],
            live_rows,
        )
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"ii"
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        hidden: usize,
        live_rows: bool,
    ) -> Result<ExpertInputQuantLayout> {
        let name = NemoChonkRouterDescriptor::expert_input_quant_name_for_width(hidden, live_rows)?;
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("expert_input_quant name/capacity"));
        }
        let ptrs = Self::expected_pointers(live_rows);
        check_abi_pointers_and_scalars(spec, &ptrs, b"ii", live_rows)?;
        let row_bytes = expert_input_quant_row_bytes(hidden)?;
        let g = &spec.geometry;
        if g["hidden"].as_u64() != Some(hidden as u64)
            || g["row_bytes"].as_u64() != Some(row_bytes as u64)
            || g["expected_m"].as_u64() != Some(80)
            || !approx_eq(g["amax_floor"].as_f64(), 0.0)
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("expert_input_quant geometry"));
        }
        Ok(ExpertInputQuantLayout {
            hidden,
            row_bytes,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(programs: &'a Programs<'a>, hidden: usize, live_rows: bool) -> Result<Self> {
        let name = NemoChonkRouterDescriptor::expert_input_quant_name_for_width(hidden, live_rows)?;
        let layout = Self::validate_spec(programs.spec(&name)?, hidden, live_rows)?;
        let ptrs = Self::expected_pointers(live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(
        &self,
        rows: usize,
        sm_count: usize,
        source: Buffer,
        wire_out: Buffer,
    ) -> Result<([*mut c_void; 4], i32)> {
        check_rows_i32(rows, self.layout.capacity)?;
        let grid_x = expert_input_quant_grid_x(self.layout.hidden, rows, sm_count)?;
        let src_bytes = checked_prod(&[rows, self.layout.hidden, 2], "expert_input_quant source")?;
        let wire_bytes = checked_mul(rows, self.layout.row_bytes, "expert_input_quant wire_out")?;
        let val_align = if self.layout.row_bytes.is_multiple_of(16) {
            16
        } else {
            8
        };
        validate_buffers_ex(&[(source, src_bytes), (wire_out, wire_bytes)], &[16, val_align], &[1], &[])?;
        // Wire contract: scale_rows_ptr == values_ptr + hidden; scale_mma_ptr unused (valid aligned ptr).
        let scale_rows_ptr = wire_out
            .ptr
            .cast::<u8>()
            .wrapping_add(self.layout.hidden)
            .cast::<c_void>();
        Ok(([source.ptr, wire_out.ptr, scale_rows_ptr, wire_out.ptr], grid_x))
    }

    /// # Safety
    /// Caller retains valid nonoverlapping `source` (`BF16 [rows, H]`) and `wire_out` (`[rows, H + H/32]`).
    pub unsafe fn launch(
        &self,
        rows: usize,
        sm_count: usize,
        source: Buffer,
        wire_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows expert_input_quant requires launch_live",
            ));
        }
        let (ptrs, grid_x) = self.validate_launch(rows, sm_count, source, wire_out)?;
        unsafe {
            self.program
                .launch(&ptrs, &[Scalar::I32(rows as i32), Scalar::I32(grid_x)], stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    pub unsafe fn launch_live(
        &self,
        rows: usize,
        sm_count: usize,
        source: Buffer,
        wire_out: Buffer,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live expert_input_quant cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let (base, grid_x) = self.validate_launch(rows, sm_count, source, wire_out)?;
        let ptrs = [base[0], base[1], base[2], base[3], live_ptr];
        unsafe {
            self.program
                .launch(&ptrs, &[Scalar::I32(rows as i32), Scalar::I32(grid_x)], stream)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 6. Dense & Shared FFN `clamped_relu2` Binder (nemochonk_attn.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClampedRelu2Layout {
    pub width: usize,
    pub live_rows: bool,
    pub capacity: usize,
}

pub struct NemoChonkClampedRelu2<'a> {
    program: Program<'a>,
    pub layout: ClampedRelu2Layout,
}

impl<'a> NemoChonkClampedRelu2<'a> {
    pub fn expected_pointers(live_rows: bool) -> Vec<&'static str> {
        with_live_ptr_names(&["x", "out"], live_rows)
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"i"
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        desc: NemoChonkClampedRelu2Descriptor,
        live_rows: bool,
    ) -> Result<ClampedRelu2Layout> {
        let name = desc.program_name(live_rows);
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("clamped_relu2 name/capacity"));
        }
        let ptrs = Self::expected_pointers(live_rows);
        check_abi_pointers_and_scalars(spec, &ptrs, b"i", live_rows)?;
        let g = &spec.geometry;
        if g["width"].as_u64() != Some(desc.width as u64)
            || !approx_eq(g["clamp_scale"].as_f64(), CLAMP_SCALE)
            || g["round_before_relu"].as_bool() != Some(false)
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("clamped_relu2 geometry"));
        }
        Ok(ClampedRelu2Layout {
            width: desc.width,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        desc: NemoChonkClampedRelu2Descriptor,
        live_rows: bool,
    ) -> Result<Self> {
        let name = desc.program_name(live_rows);
        let layout = Self::validate_spec(programs.spec(&name)?, desc, live_rows)?;
        let ptrs = Self::expected_pointers(live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(&self, rows: usize, x: Buffer, out: Buffer) -> Result<[*mut c_void; 2]> {
        check_rows_i32(rows, self.layout.capacity)?;
        let va = vec_align_for_width(self.layout.width);
        let bytes = checked_prod(&[rows, self.layout.width, 2], "clamped_relu2 buffer")?;
        let items = [(x, bytes), (out, bytes)];
        validate_buffers_ex(&items, &[va, va], &[1], &[(0, 1)])?;
        Ok(items.map(|(buf, _)| buf.ptr))
    }

    /// # Safety
    /// Caller retains valid device buffers; `out` may alias `x` for in-place activation.
    pub unsafe fn launch(
        &self,
        rows: usize,
        x: Buffer,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows clamped_relu2 requires launch_live",
            ));
        }
        let ptrs = self.validate_launch(rows, x, out)?;
        unsafe {
            self.program.launch(&ptrs, &[Scalar::I32(rows as i32)], stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    pub unsafe fn launch_live(
        &self,
        rows: usize,
        x: Buffer,
        out: Buffer,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live clamped_relu2 cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let base = self.validate_launch(rows, x, out)?;
        let ptrs = [base[0], base[1], live_ptr];
        unsafe {
            self.program.launch(&ptrs, &[Scalar::I32(rows as i32)], stream)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 7. BF16 Core Projections, Ask #301 Nano MXFP8, and f32_narrow_pack Binders
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bf16ProjectionLayout {
    pub input_features: usize,
    pub output_features: usize,
    pub output: NemoChonkProjectionOutput,
    pub live_rows: bool,
    pub capacity: usize,
}

pub struct NemoChonkBf16Projection<'a> {
    program: Program<'a>,
    pub layout: Bf16ProjectionLayout,
}

impl<'a> NemoChonkBf16Projection<'a> {
    pub fn expected_pointers(live_rows: bool) -> Vec<&'static str> {
        with_live_ptr_names(&["x", "w", "out"], live_rows)
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"i"
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        input_features: usize,
        output_features: usize,
        output: NemoChonkProjectionOutput,
        live_rows: bool,
    ) -> Result<Bf16ProjectionLayout> {
        let name = NemoChonkProjectionDescriptor::bf16_program_name(
            input_features,
            output_features,
            output,
            live_rows,
        )?;
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("bf16_projection name/capacity"));
        }
        let ptrs = Self::expected_pointers(live_rows);
        check_abi_pointers_and_scalars(spec, &ptrs, b"i", live_rows)?;
        let g = &spec.geometry;
        if g["width"].as_u64() != Some(input_features as u64)
            || g["outputs"].as_u64() != Some(output_features as u64)
            || g["output_dtype"].as_str() != Some(output.torch_dtype())
            || g["reduction"].as_str() != Some("ordered_k16")
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("bf16_projection geometry"));
        }
        Ok(Bf16ProjectionLayout {
            input_features,
            output_features,
            output,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        input_features: usize,
        output_features: usize,
        output: NemoChonkProjectionOutput,
        live_rows: bool,
    ) -> Result<Self> {
        let name = NemoChonkProjectionDescriptor::bf16_program_name(
            input_features,
            output_features,
            output,
            live_rows,
        )?;
        let layout = Self::validate_spec(
            programs.spec(&name)?,
            input_features,
            output_features,
            output,
            live_rows,
        )?;
        let ptrs = Self::expected_pointers(live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(
        &self,
        rows: usize,
        x: Buffer,
        w: Buffer,
        out: Buffer,
    ) -> Result<[*mut c_void; 3]> {
        check_rows_i32(rows, self.layout.capacity)?;
        let items = [
            (
                x,
                checked_prod(&[rows, self.layout.input_features, 2], "bf16_proj x")?,
            ),
            (
                w,
                checked_prod(
                    &[self.layout.output_features, self.layout.input_features, 2],
                    "bf16_proj w",
                )?,
            ),
            (
                out,
                checked_prod(
                    &[rows, self.layout.output_features, self.layout.output.bytes()],
                    "bf16_proj out",
                )?,
            ),
        ];
        let out_row_bytes = checked_mul(
            self.layout.output_features,
            self.layout.output.bytes(),
            "bf16_proj out row",
        )?;
        let out_align = if out_row_bytes.is_multiple_of(16) {
            16
        } else {
            self.layout.output.bytes().max(2)
        };
        validate_buffers_ex(&items, &[16, 16, out_align], &[2], &[])?;
        Ok(items.map(|(buf, _)| buf.ptr))
    }

    /// # Safety
    /// Caller retains valid nonoverlapping device buffers and stream through queued work.
    pub unsafe fn launch(
        &self,
        rows: usize,
        x: Buffer,
        w: Buffer,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows bf16_projection requires launch_live",
            ));
        }
        let ptrs = self.validate_launch(rows, x, w, out)?;
        unsafe {
            self.program.launch(&ptrs, &[Scalar::I32(rows as i32)], stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    pub unsafe fn launch_live(
        &self,
        rows: usize,
        x: Buffer,
        w: Buffer,
        out: Buffer,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live bf16_projection cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let base = self.validate_launch(rows, x, w, out)?;
        let ptrs = [base[0], base[1], base[2], live_ptr];
        unsafe {
            self.program.launch(&ptrs, &[Scalar::I32(rows as i32)], stream)?;
        }
        Ok(())
    }
}

/// One launch for two projections of the same rows, exact row counts only.
pub struct NemoChonkBf16PairProjection<'a> {
    program: Program<'a>,
    pub pair: NemoChonkBf16Pair,
    pub capacity: usize,
}

impl<'a> NemoChonkBf16PairProjection<'a> {
    pub const POINTERS: [&'static str; 5] = ["x", "w0", "w1", "out0", "out1"];

    /// Returns the row capacity.
    pub fn validate_spec(spec: &ProgramSpec, pair: NemoChonkBf16Pair) -> Result<usize> {
        if spec.name != pair.program_name() || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("bf16_pair name/capacity"));
        }
        check_abi_pointers_and_scalars(spec, &Self::POINTERS, b"i", false)?;
        let g = &spec.geometry;
        let dtypes = pair.outputs.map(NemoChonkProjectionOutput::torch_dtype);
        if g["width"].as_u64() != Some(pair.input_features as u64)
            || g["outputs"] != serde_json::json!(pair.output_features)
            || g["output_dtypes"] != serde_json::json!(dtypes)
            || g["reduction"].as_str() != Some(pair.reduction())
            || g["x_tile_rows"].as_u64() != Some(pair.x_tile_rows() as u64)
            // Where the joined kernel ends, not a row limit: one kernel serves every decode and verify width.
            || g["decode_rows"].as_u64() != Some(WIDE_DECODE_ROWS as u64)
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("bf16_pair geometry"));
        }
        Ok(spec.capacity_rows as usize)
    }

    pub fn bind(programs: &'a Programs<'a>, pair: NemoChonkBf16Pair) -> Result<Self> {
        let name = pair.program_name();
        let capacity = Self::validate_spec(programs.spec(&name)?, pair)?;
        Ok(Self { program: programs.program(&name, &Self::POINTERS)?, pair, capacity })
    }

    fn check_buffers(
        pair: NemoChonkBf16Pair,
        rows: usize,
        x: Buffer,
        w: [Buffer; 2],
        out: [Buffer; 2],
    ) -> Result<[*mut c_void; 5]> {
        let NemoChonkBf16Pair { input_features: k, output_features: n, outputs, .. } = pair;
        let items = [
            // The rows that are read, not the live ones.
            (x, checked_prod(&[pair.x_rows(rows), k, 2], "bf16_pair x")?),
            (w[0], checked_prod(&[n[0], k, 2], "bf16_pair w0")?),
            (w[1], checked_prod(&[n[1], k, 2], "bf16_pair w1")?),
            (out[0], checked_prod(&[rows, n[0], outputs[0].bytes()], "bf16_pair out0")?),
            (out[1], checked_prod(&[rows, n[1], outputs[1].bytes()], "bf16_pair out1")?),
        ];
        validate_buffers_ex(&items, &[16, 16, 16, 16, 16], &[3, 4], &[])?;
        Ok(items.map(|(buf, _)| buf.ptr))
    }

    /// `x` holds at least [`NemoChonkBf16Pair::x_rows`] rows, for the chain `rows` rounded up to 32; a shorter buffer
    /// is refused. What stands behind the live rows does not matter.
    ///
    /// # Safety
    /// Caller retains valid nonoverlapping device buffers and stream through queued work.
    pub unsafe fn launch(
        &self,
        rows: usize,
        x: Buffer,
        w: [Buffer; 2],
        out: [Buffer; 2],
        stream: *mut c_void,
    ) -> Result<()> {
        check_rows_i32(rows, self.capacity)?;
        let ptrs = Self::check_buffers(self.pair, rows, x, w, out)?;
        // SAFETY: the checked pointers cover the program's extents; the caller retains them and `stream`.
        unsafe { self.program.launch(&ptrs, &[Scalar::I32(rows as i32)], stream)? };
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mxfp8QuantLayout {
    pub input_features: usize,
    pub live_rows: bool,
    pub capacity: usize,
}

pub struct NemoChonkMxfp8Quant<'a> {
    program: Program<'a>,
    pub layout: Mxfp8QuantLayout,
}

impl<'a> NemoChonkMxfp8Quant<'a> {
    pub fn expected_pointers(live_rows: bool) -> Vec<&'static str> {
        with_live_ptr_names(&["rotated_inputs", "records"], live_rows)
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"iii"
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        input_features: usize,
        live_rows: bool,
    ) -> Result<Mxfp8QuantLayout> {
        let name = NemoChonkProjectionDescriptor::mxfp8_quant_program_name(
            input_features,
            live_rows,
        )?;
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("mxfp8_quant name/capacity"));
        }
        let ptrs = Self::expected_pointers(live_rows);
        check_abi_pointers_and_scalars(spec, &ptrs, b"iii", live_rows)?;
        let g = &spec.geometry;
        if g["input_features"].as_u64() != Some(input_features as u64)
            || g["input_dtype"].as_str() != Some("bf16")
            || g["rotation_count"].as_u64() != Some(1)
            || g["abi_version"].as_u64() != Some(2)
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("mxfp8_quant geometry"));
        }
        Ok(Mxfp8QuantLayout {
            input_features,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(programs: &'a Programs<'a>, input_features: usize, live_rows: bool) -> Result<Self> {
        let name = NemoChonkProjectionDescriptor::mxfp8_quant_program_name(
            input_features,
            live_rows,
        )?;
        let layout = Self::validate_spec(programs.spec(&name)?, input_features, live_rows)?;
        let ptrs = Self::expected_pointers(live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(
        &self,
        rows: usize,
        cta_limit: i32,
        rotated_inputs: Buffer,
        records: Buffer,
    ) -> Result<[*mut c_void; 2]> {
        check_rows_i32(rows, self.layout.capacity)?;
        if cta_limit <= 0 {
            return Err(NemoChonkError::Invalid("mxfp8_quant cta_limit must be positive"));
        }
        let rec_bytes = dense_mxfp8_record_bytes(rows, self.layout.input_features)?;
        let items = [(rotated_inputs, 8), (records, rec_bytes)];
        validate_buffers_ex(&items, &[8, 16], &[1], &[])?;
        Ok(items.map(|(buf, _)| buf.ptr))
    }

    /// # Safety
    /// `rotated_inputs` holds a 1-element `int64` device pointer table pointing to `BF16 [rows, K]`.
    pub unsafe fn launch(
        &self,
        rows: usize,
        cta_limit: i32,
        rotated_inputs: Buffer,
        records: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows mxfp8_quant requires launch_live",
            ));
        }
        let ptrs = self.validate_launch(rows, cta_limit, rotated_inputs, records)?;
        unsafe {
            self.program.launch(
                &ptrs,
                &[
                    Scalar::I32(rows as i32),
                    Scalar::I32(0),
                    Scalar::I32(cta_limit),
                ],
                stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    pub unsafe fn launch_live(
        &self,
        rows: usize,
        cta_limit: i32,
        rotated_inputs: Buffer,
        records: Buffer,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live mxfp8_quant cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let base = self.validate_launch(rows, cta_limit, rotated_inputs, records)?;
        let ptrs = [base[0], base[1], live_ptr];
        unsafe {
            self.program.launch(
                &ptrs,
                &[
                    Scalar::I32(rows as i32),
                    Scalar::I32(0),
                    Scalar::I32(cta_limit),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mxfp8ProjectionLayout {
    pub input_features: usize,
    pub output_features: usize,
    pub live_rows: bool,
    pub capacity: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Mxfp8ProjectionBatch {
    pub rows: usize,
    pub cta_limit: i32,
    pub rotated_inputs: Buffer,
    pub payload: Buffer,
    pub scales: Buffer,
    pub records: Buffer,
    pub output: Buffer,
}

pub struct NemoChonkMxfp8Projection<'a> {
    program: Program<'a>,
    pub layout: Mxfp8ProjectionLayout,
}

impl<'a> NemoChonkMxfp8Projection<'a> {
    pub fn expected_pointers(live_rows: bool) -> Vec<&'static str> {
        with_live_ptr_names(
            &["rotated_inputs", "payload", "scales", "records", "output"],
            live_rows,
        )
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"iii"
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        input_features: usize,
        output_features: usize,
        live_rows: bool,
    ) -> Result<Mxfp8ProjectionLayout> {
        let name = NemoChonkProjectionDescriptor::mxfp8_program_name(
            input_features,
            output_features,
            live_rows,
        )?;
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("mxfp8_projection name/capacity"));
        }
        let ptrs = Self::expected_pointers(live_rows);
        check_abi_pointers_and_scalars(spec, &ptrs, b"iii", live_rows)?;
        let g = &spec.geometry;
        if g["input_features"].as_u64() != Some(input_features as u64)
            || g["output_features"].as_u64() != Some(output_features as u64)
            || g["encoding"].as_str() != Some("mxfp8")
            || g["input_dtype"].as_str() != Some("bf16")
            || g["rotation_count"].as_u64() != Some(1)
            || g["sharded_side"].as_u64() != Some(1)
            || g["abi_version"].as_u64() != Some(2)
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("mxfp8_projection geometry"));
        }
        Ok(Mxfp8ProjectionLayout {
            input_features,
            output_features,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(
        programs: &'a Programs<'a>,
        input_features: usize,
        output_features: usize,
        live_rows: bool,
    ) -> Result<Self> {
        let name = NemoChonkProjectionDescriptor::mxfp8_program_name(
            input_features,
            output_features,
            live_rows,
        )?;
        let layout = Self::validate_spec(
            programs.spec(&name)?,
            input_features,
            output_features,
            live_rows,
        )?;
        let ptrs = Self::expected_pointers(live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(&self, b: Mxfp8ProjectionBatch) -> Result<[*mut c_void; 5]> {
        check_rows_i32(b.rows, self.layout.capacity)?;
        if b.cta_limit <= 0 {
            return Err(NemoChonkError::Invalid(
                "mxfp8_projection cta_limit must be positive",
            ));
        }
        let k = self.layout.input_features;
        let n = self.layout.output_features;
        let payload_bytes = checked_mul(k, n, "mxfp8 payload")?;
        let scale_bytes = checked_mul(n, k / 32, "mxfp8 scales")?;
        let rec_bytes = dense_mxfp8_record_bytes(b.rows, k)?;
        let out_bytes = checked_prod(&[b.rows, n, 4], "mxfp8 output")?;
        let items = [
            (b.rotated_inputs, 8),
            (b.payload, payload_bytes),
            (b.scales, scale_bytes),
            (b.records, rec_bytes),
            (b.output, out_bytes),
        ];
        validate_buffers_ex(&items, &[8, 16, 16, 16, 16], &[4], &[])?;
        Ok(items.map(|(buf, _)| buf.ptr))
    }

    /// # Safety
    /// Caller retains valid resident device storage for weights, quantized records, and FP32 output.
    pub unsafe fn launch(&self, b: Mxfp8ProjectionBatch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows mxfp8_projection requires launch_live",
            ));
        }
        let ptrs = self.validate_launch(b)?;
        unsafe {
            self.program.launch(
                &ptrs,
                &[
                    Scalar::I32(b.rows as i32),
                    Scalar::I32(0),
                    Scalar::I32(b.cta_limit),
                ],
                stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    pub unsafe fn launch_live(
        &self,
        b: Mxfp8ProjectionBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live mxfp8_projection cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let base = self.validate_launch(b)?;
        let ptrs = [base[0], base[1], base[2], base[3], base[4], live_ptr];
        unsafe {
            self.program.launch(
                &ptrs,
                &[
                    Scalar::I32(b.rows as i32),
                    Scalar::I32(0),
                    Scalar::I32(b.cta_limit),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct F32NarrowPackLayout {
    pub width: usize,
    pub pitch: usize,
    pub live_rows: bool,
    pub capacity: usize,
}

pub struct NemoChonkF32NarrowPack<'a> {
    program: Program<'a>,
    pub layout: F32NarrowPackLayout,
}

impl<'a> NemoChonkF32NarrowPack<'a> {
    pub fn expected_pointers(live_rows: bool) -> Vec<&'static str> {
        with_live_ptr_names(&["input", "output"], live_rows)
    }

    pub const fn expected_scalar_kinds() -> &'static [u8] {
        b"ii"
    }

    pub fn validate_spec(
        spec: &ProgramSpec,
        width: usize,
        live_rows: bool,
    ) -> Result<F32NarrowPackLayout> {
        let name = NemoChonkProjectionDescriptor::f32_narrow_pack_program_name(width, live_rows)?;
        if spec.name != name || spec.capacity_rows == 0 {
            return Err(NemoChonkError::Invalid("f32_narrow_pack name/capacity"));
        }
        let ptrs = Self::expected_pointers(live_rows);
        check_abi_pointers_and_scalars(spec, &ptrs, b"ii", live_rows)?;
        let g = &spec.geometry;
        if g["width"].as_u64() != Some(width as u64)
            || g["pitch"].as_u64() != Some(width as u64)
            || !spec.scratch.is_empty()
        {
            return Err(NemoChonkError::Invalid("f32_narrow_pack geometry"));
        }
        Ok(F32NarrowPackLayout {
            width,
            pitch: width,
            live_rows,
            capacity: spec.capacity_rows as usize,
        })
    }

    pub fn bind(programs: &'a Programs<'a>, width: usize, live_rows: bool) -> Result<Self> {
        let name = NemoChonkProjectionDescriptor::f32_narrow_pack_program_name(width, live_rows)?;
        let layout = Self::validate_spec(programs.spec(&name)?, width, live_rows)?;
        let ptrs = Self::expected_pointers(live_rows);
        let program = programs.program(&name, &ptrs)?;
        Ok(Self { program, layout })
    }

    fn validate_launch(
        &self,
        rows: usize,
        c0: usize,
        input: Buffer,
        output: Buffer,
    ) -> Result<([*mut c_void; 2], i32)> {
        check_rows_i32(rows, self.layout.capacity)?;
        if c0.checked_add(self.layout.width).is_none_or(|end| end > self.layout.pitch) {
            return Err(NemoChonkError::Invalid("f32_narrow_pack c0 out of pitch bounds"));
        }
        let c0_i32 = i32::try_from(c0).map_err(|_| NemoChonkError::Overflow("f32_narrow_pack c0"))?;
        let in_bytes = checked_prod(&[rows, self.layout.width, 4], "f32_narrow_pack input")?;
        let out_bytes = checked_prod(&[rows, self.layout.pitch, 2], "f32_narrow_pack output")?;
        let items = [(input, in_bytes), (output, out_bytes)];
        validate_buffers_ex(&items, &[16, 16], &[1], &[])?;
        Ok((items.map(|(buf, _)| buf.ptr), c0_i32))
    }

    /// # Safety
    /// Caller retains valid nonoverlapping FP32 `input` and BF16 `output` device buffers.
    pub unsafe fn launch(
        &self,
        rows: usize,
        c0: usize,
        input: Buffer,
        output: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "live_rows f32_narrow_pack requires launch_live",
            ));
        }
        let (ptrs, c0_i32) = self.validate_launch(rows, c0, input, output)?;
        unsafe {
            self.program
                .launch(&ptrs, &[Scalar::I32(rows as i32), Scalar::I32(c0_i32)], stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus valid 4-byte aligned device `live_rows_ptr`.
    pub unsafe fn launch_live(
        &self,
        rows: usize,
        c0: usize,
        input: Buffer,
        output: Buffer,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return Err(NemoChonkError::Invalid(
                "non-live f32_narrow_pack cannot call launch_live",
            ));
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let (base, c0_i32) = self.validate_launch(rows, c0, input, output)?;
        let ptrs = [base[0], base[1], live_ptr];
        unsafe {
            self.program
                .launch(&ptrs, &[Scalar::I32(rows as i32), Scalar::I32(c0_i32)], stream)?;
        }
        Ok(())
    }
}

/// Verify that every generated program name satisfies `PROGRAM_NAME_MAX` and ASCII snake_case.
pub fn validate_program_name(name: &str) -> Result<()> {
    if !check_name_length_and_chars(name) {
        return Err(NemoChonkError::InvalidDetail(format!(
            "invalid NemoChonk program name {name:?}"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    fn make_spec(
        name: String,
        ptrs: Vec<&str>,
        scalars: &[u8],
        cap: u32,
        scratch: Option<u64>,
        geometry: serde_json::Value,
    ) -> ProgramSpec {
        let mut sc = HashMap::new();
        if let Some(bytes) = scratch {
            sc.insert("scratch".to_owned(), bytes);
        }
        ProgramSpec {
            name,
            pointers: ptrs.into_iter().map(str::to_owned).collect(),
            scalar_kinds: scalars.to_vec(),
            scratch: sc,
            capacity_rows: cap,
            geometry,
        }
    }

    fn fake_buf(addr: usize, bytes: usize) -> Buffer {
        Buffer {
            ptr: addr as *mut c_void,
            bytes,
            device_id: 0,
            flags: 0,
        }
    }

    #[test]
    fn geometry_dimensions_and_ask301_gating_match_checkpoints() {
        assert_eq!(NemoChonkGeometry::from_name("nano").unwrap(), NemoChonkGeometry::NANO);
        assert_eq!(NemoChonkGeometry::from_name("nano2").unwrap(), NemoChonkGeometry::NANO_TP2);
        assert_eq!(NemoChonkGeometry::from_name("flash").unwrap(), NemoChonkGeometry::FLASH);
        assert_eq!(NemoChonkGeometry::from_name("flash2").unwrap(), NemoChonkGeometry::FLASH_TP2);
        assert!(NemoChonkGeometry::from_name("pro").is_err());

        // Accessors & TP invariant enforcement (tp must be 1 or 2; tp=0 rejected fail-closed).
        assert_eq!(NemoChonkGeometry::NANO.variant(), NemoChonkVariant::Nano);
        assert_eq!(NemoChonkGeometry::NANO.tp(), 1);
        assert_eq!(NemoChonkGeometry::NANO_TP2.tp(), 2);
        assert_eq!(NemoChonkGeometry::FLASH.variant(), NemoChonkVariant::Flash);
        assert_eq!(NemoChonkGeometry::FLASH_TP2.tp(), 2);
        assert_eq!(
            NemoChonkGeometry::new(NemoChonkVariant::Nano, 1).unwrap(),
            NemoChonkGeometry::NANO
        );
        assert_eq!(
            NemoChonkGeometry::new(NemoChonkVariant::Flash, 2).unwrap(),
            NemoChonkGeometry::FLASH_TP2
        );
        assert!(NemoChonkGeometry::new(NemoChonkVariant::Nano, 0).is_err());
        assert!(NemoChonkGeometry::new(NemoChonkVariant::Flash, 0).is_err());
        assert!(NemoChonkGeometry::new(NemoChonkVariant::Nano, 3).is_err());
        assert!(NemoChonkGeometry::new(NemoChonkVariant::Flash, usize::MAX).is_err());

        // Descriptor constructors reject zero/out-of-range/overflowing parameters.
        let gdp = NemoChonkGdpDescriptor::from_geometry(NemoChonkGeometry::NANO);
        assert_eq!(gdp.variant(), NemoChonkVariant::Nano);
        assert_eq!(gdp.heads(), 24);
        assert_eq!(gdp.hidden(), 3072);
        assert!(NemoChonkGdpDescriptor::new(NemoChonkVariant::Nano, 0, 3072).is_err());
        assert!(NemoChonkGdpDescriptor::new(NemoChonkVariant::Nano, 24, 0).is_err());
        assert!(matches!(
            NemoChonkGdpDescriptor::new(NemoChonkVariant::Nano, usize::MAX, 3072),
            Err(NemoChonkError::Overflow(_))
        ));

        let wr = NemoChonkWideResidualDescriptor::from_geometry(NemoChonkGeometry::NANO);
        assert_eq!(wr.hidden(), 3072);
        assert_eq!(wr.streams(), 3);
        assert!(wr.supports_mxfp8_core());
        assert!(NemoChonkWideResidualDescriptor::new(0, 3, false).is_err());
        assert!(NemoChonkWideResidualDescriptor::new(3072, 0, false).is_err());
        assert!(NemoChonkWideResidualDescriptor::new(3072, 17, false).is_err());
        assert!(NemoChonkWideResidualDescriptor::new(3070, 3, true).is_err());
        assert!(matches!(
            NemoChonkWideResidualDescriptor::new(usize::MAX, 3, false),
            Err(NemoChonkError::Overflow(_))
        ));

        let idx = NemoChonkIndexerDescriptor::from_geometry(NemoChonkGeometry::FLASH);
        assert_eq!(idx.hidden(), 5632);
        assert_eq!(idx.index_heads(), 8);
        assert_eq!(idx.page_size(), PAGE_SIZE);
        assert_eq!(idx.topk(), INDEX_TOPK);
        assert!(NemoChonkIndexerDescriptor::new(0, 8, 64, 2048).is_err());
        assert!(NemoChonkIndexerDescriptor::new(5632, 0, 64, 2048).is_err());
        assert!(NemoChonkIndexerDescriptor::new(5632, 65, 64, 2048).is_err());
        assert!(NemoChonkIndexerDescriptor::new(5632, 8, 0, 2048).is_err());
        assert!(NemoChonkIndexerDescriptor::new(5632, 8, 64, 777).is_err());
        assert!(matches!(
            NemoChonkIndexerDescriptor::new(5632, 8, usize::MAX, 2048),
            Err(NemoChonkError::Overflow(_))
        ));

        let mqa = NemoChonkMqaDescriptor::new(16, NemoChonkKvFormat::Fp8, 64, 2048).unwrap();
        assert_eq!(mqa.num_q_heads(), 16);
        assert_eq!(mqa.kv_format(), NemoChonkKvFormat::Fp8);
        assert_eq!(mqa.page_size(), 64);
        assert_eq!(mqa.topk(), 2048);
        assert!(NemoChonkMqaDescriptor::new(0, NemoChonkKvFormat::Fp8, 64, 2048).is_err());
        assert!(NemoChonkMqaDescriptor::new(16, NemoChonkKvFormat::Fp8, 0, 2048).is_err());
        assert!(matches!(
            NemoChonkMqaDescriptor::new(16, NemoChonkKvFormat::Fp8, usize::MAX, 2048),
            Err(NemoChonkError::Overflow(_))
        ));

        let rdesc = NemoChonkRouterDescriptor::from_geometry(NemoChonkGeometry::NANO);
        assert_eq!(rdesc.bias_space(), NemoChonkRouterBiasSpace::Score);
        assert_eq!(rdesc.latent_dim(), 768);
        assert_eq!(rdesc.hidden(), 3072);
        assert!(NemoChonkRouterDescriptor::new(NemoChonkRouterBiasSpace::Score, 0, 3072).is_err());
        assert!(NemoChonkRouterDescriptor::new(NemoChonkRouterBiasSpace::Score, 700, 3072).is_err());
        assert!(NemoChonkRouterDescriptor::new(NemoChonkRouterBiasSpace::Score, 768, 0).is_err());

        let act = NemoChonkClampedRelu2Descriptor::new(4096).unwrap();
        assert_eq!(act.width(), 4096);
        assert!(NemoChonkClampedRelu2Descriptor::new(0).is_err());

        assert_eq!(NemoChonkGeometry::NANO.hidden(), 3072);
        assert_eq!(NemoChonkGeometry::NANO.gdp_heads(), 24);
        assert_eq!(NemoChonkGeometry::NANO.gdp_conv_width(), 16_896);
        assert_eq!(NemoChonkGeometry::NANO.gdp_value_width(), 1536);
        assert_eq!(NemoChonkGeometry::NANO.gdp_in_width(), 18_528);
        assert_eq!(NemoChonkGeometry::NANO.latent_dim(), 768);
        assert_eq!(NemoChonkGeometry::NANO.router_bias_space(), NemoChonkRouterBiasSpace::Score);
        assert_eq!(NemoChonkGeometry::NANO.decay_lower_bound(), None);
        assert!(NemoChonkGeometry::NANO.supports_mxfp8_core());

        assert_eq!(NemoChonkGeometry::FLASH.hidden(), 5632);
        assert_eq!(NemoChonkGeometry::FLASH.gdp_heads(), 40);
        assert_eq!(NemoChonkGeometry::FLASH.gdp_conv_width(), 28_160);
        assert_eq!(NemoChonkGeometry::FLASH.gdp_value_width(), 2560);
        assert_eq!(NemoChonkGeometry::FLASH.gdp_in_width(), 30_880);
        assert_eq!(NemoChonkGeometry::FLASH.latent_dim(), 1536);
        assert_eq!(NemoChonkGeometry::FLASH.router_bias_space(), NemoChonkRouterBiasSpace::Logit);
        assert_eq!(NemoChonkGeometry::FLASH.decay_lower_bound(), Some(-20.0));
        assert!(!NemoChonkGeometry::FLASH.supports_mxfp8_core());

        // Ask #301: fp8-compact allowed on Nano/Nano2, refused fail-closed on Flash/Flash2.
        assert!(NemoChonkGeometry::NANO.validate_core_view(NemoChonkCoreView::Fp8Compact).is_ok());
        assert!(NemoChonkGeometry::NANO_TP2.validate_core_view(NemoChonkCoreView::Fp8Compact).is_ok());
        assert!(matches!(
            NemoChonkGeometry::FLASH.validate_core_view(NemoChonkCoreView::Fp8Compact),
            Err(NemoChonkError::UnsupportedCoreView { variant: "flash", view: "fp8-compact" })
        ));
        assert!(matches!(
            NemoChonkGeometry::FLASH_TP2.validate_core_view(NemoChonkCoreView::Fp8Compact),
            Err(NemoChonkError::UnsupportedCoreView { variant: "flash2", view: "fp8-compact" })
        ));
        assert!(NemoChonkGeometry::FLASH.mxfp8_projection_shapes().is_err());
        assert!(NemoChonkGeometry::FLASH.resolve_core_views("fp8-compact").is_err());
        assert_eq!(
            NemoChonkGeometry::FLASH.resolve_core_views("all").unwrap(),
            vec![NemoChonkCoreView::Original]
        );
        assert_eq!(
            NemoChonkGeometry::NANO.resolve_core_views("all").unwrap(),
            vec![NemoChonkCoreView::Original, NemoChonkCoreView::Fp8Compact]
        );
    }

    #[test]
    fn scratch_and_replay_formulas_match_python_to_the_byte() {
        // GDP replay layout (matches nemochonk_gdp.gdp_replay_layout & cache.rs)
        let nano_r128 = gdp_replay_layout(24, 128).unwrap();
        assert_eq!(nano_r128.k, 0);
        assert_eq!(nano_r128.v, 128 * 24 * 3 * 128 * 4);
        assert_eq!(nano_r128.gates, nano_r128.v + 128 * 24 * 3 * 64 * 4);
        assert_eq!(nano_r128.proj, nano_r128.gates + 128 * 24 * 4 * 4);
        assert_eq!(nano_r128.bytes, 11_452_416);
        assert_eq!(32 * nano_r128.bytes, 366_477_312);

        let flash_r128 = gdp_replay_layout(40, 128).unwrap();
        assert_eq!(flash_r128.bytes, 19_087_360);
        assert_eq!(40 * flash_r128.bytes, 763_494_400);

        // GDP core & full scratch bytes (1024-byte aligned per tensor)
        assert_eq!(
            gdp_core_scratch_bytes(24, 64).unwrap(),
            checked_align_up(64 * 16_896 * 2, 1024).unwrap()
                + checked_align_up(64 * 1536 * 2, 1024).unwrap()
        );
        assert_eq!(
            gdp_core_scratch_bytes(24, 0).unwrap(),
            gdp_core_scratch_bytes(24, 1).unwrap()
        );
        assert_eq!(
            gdp_full_scratch_bytes(40, 128).unwrap(),
            checked_align_up(128 * 30_880 * 2, 1024).unwrap()
                + checked_align_up(128 * 28_160 * 2, 1024).unwrap()
                + 2 * checked_align_up(128 * 2560 * 2, 1024).unwrap()
        );

        // Index Top-K scratch bytes (measured verbatim against b12x nemochonk_index_topk_scratch_bytes @ 8906dc777a21)
        // Narrow-head decode (#970: 1..=8 heads, max_rows <= 128 -> compact context-independent fused layout)
        assert_eq!(
            index_topk_scratch_bytes(1, 1, 32, NemoChonkMqaMode::Decode, 2048).unwrap(),
            4_195_328
        );
        assert_eq!(
            index_topk_scratch_bytes(4, 32, 32, NemoChonkMqaMode::Decode, 2048).unwrap(),
            4_195_328
        );
        assert_eq!(
            index_topk_scratch_bytes(4, 64, 32, NemoChonkMqaMode::Decode, 2048).unwrap(),
            4_196_352
        );
        assert_eq!(
            index_topk_scratch_bytes(4, 64, 256, NemoChonkMqaMode::Decode, 2048).unwrap(),
            4_196_352
        );
        assert_eq!(
            index_topk_scratch_bytes(4, 64, 2048, NemoChonkMqaMode::Decode, 2048).unwrap(),
            4_196_352
        );
        assert_eq!(
            index_topk_scratch_bytes(4, 64, 16_384, NemoChonkMqaMode::Decode, 2048).unwrap(),
            4_196_352
        );
        assert_eq!(
            index_topk_scratch_bytes(4, 128, 16_384, NemoChonkMqaMode::Decode, 2048).unwrap(),
            4_198_400
        );
        assert_eq!(
            index_topk_scratch_bytes(8, 64, 16_384, NemoChonkMqaMode::Decode, 2048).unwrap(),
            4_196_352
        );
        assert_eq!(
            index_topk_scratch_bytes(8, 128, 16_384, NemoChonkMqaMode::Decode, 2048).unwrap(),
            4_198_400
        );
        assert_eq!(
            index_topk_scratch_bytes(8, 64, 16_384, NemoChonkMqaMode::Decode, 1024).unwrap(),
            2_099_200
        );
        assert_eq!(
            index_topk_scratch_bytes(8, 128, 16_384, NemoChonkMqaMode::Decode, 1024).unwrap(),
            2_101_248
        );
        assert_eq!(
            index_topk_scratch_bytes(8, 64, 16_384, NemoChonkMqaMode::Decode, 512).unwrap(),
            1_050_624
        );
        assert_eq!(
            index_topk_scratch_bytes(8, 128, 16_384, NemoChonkMqaMode::Decode, 512).unwrap(),
            1_052_672
        );
        // Narrow-head decode above 128 rows & wide-head decode (>8 heads) -> tiled formula
        assert_eq!(
            index_topk_scratch_bytes(4, 129, 16_384, NemoChonkMqaMode::Decode, 2048).unwrap(),
            27_315_200
        );
        assert_eq!(
            index_topk_scratch_bytes(8, 256, 16_384, NemoChonkMqaMode::Decode, 2048).unwrap(),
            46_140_416
        );
        assert_eq!(
            index_topk_scratch_bytes(9, 64, 16_384, NemoChonkMqaMode::Decode, 2048).unwrap(),
            11_537_408
        );
        assert_eq!(
            index_topk_scratch_bytes(16, 32, 16_384, NemoChonkMqaMode::Decode, 2048).unwrap(),
            5_770_240
        );
        assert_eq!(
            index_topk_scratch_bytes(16, 64, 32, NemoChonkMqaMode::Decode, 2048).unwrap(),
            1_575_936
        );
        assert_eq!(
            index_topk_scratch_bytes(16, 64, 256, NemoChonkMqaMode::Decode, 2048).unwrap(),
            5_245_952
        );
        assert_eq!(
            index_topk_scratch_bytes(16, 64, 2048, NemoChonkMqaMode::Decode, 2048).unwrap(),
            11_537_408
        );
        assert_eq!(
            index_topk_scratch_bytes(16, 64, 16_384, NemoChonkMqaMode::Decode, 2048).unwrap(),
            11_537_408
        );
        assert_eq!(
            index_topk_scratch_bytes(16, 128, 16_384, NemoChonkMqaMode::Decode, 2048).unwrap(),
            23_071_744
        );
        assert_eq!(
            index_topk_scratch_bytes(32, 64, 16_384, NemoChonkMqaMode::Decode, 2048).unwrap(),
            11_537_408
        );
        assert_eq!(
            index_topk_scratch_bytes(32, 128, 16_384, NemoChonkMqaMode::Decode, 2048).unwrap(),
            23_071_744
        );
        // Prefill (all head counts -> packed_contiguous tiled formula)
        assert_eq!(
            index_topk_scratch_bytes(4, 4096, 256, NemoChonkMqaMode::Prefill, 2048).unwrap(),
            337_740_800
        );
        assert_eq!(
            index_topk_scratch_bytes(4, 4096, 16_384, NemoChonkMqaMode::Prefill, 2048).unwrap(),
            742_556_672
        );
        assert_eq!(
            index_topk_scratch_bytes(8, 4096, 256, NemoChonkMqaMode::Prefill, 2048).unwrap(),
            337_740_800
        );
        assert_eq!(
            index_topk_scratch_bytes(8, 4096, 16_384, NemoChonkMqaMode::Prefill, 2048).unwrap(),
            742_556_672
        );
        assert_eq!(
            index_topk_scratch_bytes(8, 4096, 16_384, NemoChonkMqaMode::Prefill, 1024).unwrap(),
            641_893_376
        );
        assert_eq!(
            index_topk_scratch_bytes(8, 4096, 16_384, NemoChonkMqaMode::Prefill, 512).unwrap(),
            591_561_728
        );
        assert_eq!(
            index_topk_scratch_bytes(32, 4096, 16_384, NemoChonkMqaMode::Prefill, 2048).unwrap(),
            742_556_672
        );

        // Sparse MQA scratch bytes (measured verbatim against b12x nemochonk_sparse_mqa_scratch_bytes)
        assert_eq!(sparse_mqa_scratch_bytes(8, 64, NemoChonkMqaMode::Decode, None).unwrap(), 4_210_688);
        assert_eq!(sparse_mqa_scratch_bytes(8, 128, NemoChonkMqaMode::Decode, None).unwrap(), 8_421_376);
        assert_eq!(sparse_mqa_scratch_bytes(16, 64, NemoChonkMqaMode::Decode, None).unwrap(), 8_421_376);
        assert_eq!(sparse_mqa_scratch_bytes(16, 128, NemoChonkMqaMode::Decode, None).unwrap(), 16_842_752);
        assert_eq!(sparse_mqa_scratch_bytes(32, 64, NemoChonkMqaMode::Decode, None).unwrap(), 16_842_752);
        assert_eq!(sparse_mqa_scratch_bytes(32, 128, NemoChonkMqaMode::Decode, None).unwrap(), 33_685_504);
        assert_eq!(sparse_mqa_scratch_bytes(16, 4096, NemoChonkMqaMode::Prefill, None).unwrap(), 0);
        assert_eq!(sparse_mqa_scratch_bytes(32, 4096, NemoChonkMqaMode::Prefill, None).unwrap(), 0);

        // MXFP8 record bytes & wire quant grid_x
        assert_eq!(dense_mxfp8_record_bytes(64, 3072).unwrap(), 4 * 96 * 528);
        assert_eq!(expert_input_quant_row_bytes(768).unwrap(), 792);
        assert_eq!(expert_input_quant_row_bytes(1536).unwrap(), 1584);
        assert_eq!(expert_input_quant_grid_x(768, 64, 188).unwrap(), 24);
        assert_eq!(expert_input_quant_grid_x(1536, 4096, 188).unwrap(), 752);
    }

    #[test]
    fn overflow_and_invalid_arguments_fail_closed() {
        assert!(gdp_replay_layout(0, 64).is_err());
        assert!(gdp_replay_layout(24, 0).is_err());
        assert!(matches!(
            gdp_replay_layout(usize::MAX, 64),
            Err(NemoChonkError::Overflow(_))
        ));
        assert!(matches!(
            gdp_core_scratch_bytes(24, usize::MAX),
            Err(NemoChonkError::Overflow(_))
        ));
        assert!(matches!(
            gdp_full_scratch_bytes(40, usize::MAX),
            Err(NemoChonkError::Overflow(_))
        ));
        assert!(index_topk_scratch_bytes(0, 64, 16_384, NemoChonkMqaMode::Decode, 2048).is_err());
        assert!(index_topk_scratch_bytes(65, 64, 16_384, NemoChonkMqaMode::Decode, 2048).is_err());
        assert!(matches!(
            index_topk_scratch_bytes(4, usize::MAX, 16_384, NemoChonkMqaMode::Decode, 2048),
            Err(NemoChonkError::Overflow(_))
        ));
        assert!(matches!(
            index_topk_scratch_bytes(4, 64, usize::MAX, NemoChonkMqaMode::Decode, 2048),
            Err(NemoChonkError::Overflow(_))
        ));
        assert!(matches!(
            index_topk_scratch_bytes(16, 64, usize::MAX, NemoChonkMqaMode::Decode, 2048),
            Err(NemoChonkError::Overflow(_))
        ));
        assert!(index_topk_scratch_bytes(4, 64, 128, NemoChonkMqaMode::Decode, 777).is_err());
        assert!(matches!(
            sparse_mqa_scratch_bytes(32, usize::MAX, NemoChonkMqaMode::Decode, None),
            Err(NemoChonkError::Overflow(_))
        ));
        assert!(sparse_mqa_scratch_bytes(0, 64, NemoChonkMqaMode::Decode, None).is_err());
        assert!(sparse_mqa_scratch_bytes(129, 64, NemoChonkMqaMode::Decode, None).is_err());
        assert!(sparse_mqa_scratch_bytes(16, 64, NemoChonkMqaMode::Decode, Some(65_536)).is_err());
        assert!(dense_mxfp8_record_bytes(64, 100).is_err());
        assert!(matches!(
            dense_mxfp8_record_bytes(usize::MAX, 3072),
            Err(NemoChonkError::Overflow(_))
        ));
        assert!(expert_input_quant_row_bytes(100).is_err());
        assert!(matches!(
            expert_input_quant_row_bytes(usize::MAX - 127),
            Err(NemoChonkError::Overflow(_))
        ));
        assert!(expert_input_quant_grid_x(768, 0, 188).is_err());
        assert!(matches!(
            expert_input_quant_grid_x(768, usize::MAX, 188),
            Err(NemoChonkError::Overflow(_))
        ));
        assert!(matches!(
            expert_input_quant_grid_x(768, 64, usize::MAX),
            Err(NemoChonkError::Overflow(_))
        ));
        assert!(checked_align_up(1, 0).is_err());
        assert!(matches!(
            checked_align_up(usize::MAX, SCRATCH_ALIGN_BYTES),
            Err(NemoChonkError::Overflow(_))
        ));

        // Checked KV page_bytes & indexer weights_scale helpers (zero panic/wrap on usize::MAX).
        assert_eq!(NemoChonkKvFormat::Bf16.page_bytes(64).unwrap(), 65_536);
        assert_eq!(NemoChonkKvFormat::Fp8.page_bytes(64).unwrap(), 33_792);
        assert!(matches!(
            NemoChonkKvFormat::Bf16.page_bytes(0),
            Err(NemoChonkError::Invalid(_))
        ));
        assert!(matches!(
            NemoChonkKvFormat::Fp8.page_bytes(0),
            Err(NemoChonkError::Invalid(_))
        ));
        for fmt in [NemoChonkKvFormat::Bf16, NemoChonkKvFormat::Fp8] {
            assert!(matches!(
                fmt.page_bytes(usize::MAX),
                Err(NemoChonkError::Overflow(_))
            ));
            let boundary = usize::MAX / fmt.row_bytes() + 1;
            assert!(matches!(
                fmt.page_bytes(boundary),
                Err(NemoChonkError::Overflow(_))
            ));
            assert!(NemoChonkMqaDescriptor::kv_write_program_name(
                fmt,
                0,
                NemoChonkSlotDtype::Int32,
                false,
            )
            .is_err());
            assert!(matches!(
                NemoChonkMqaDescriptor::kv_write_program_name(
                    fmt,
                    usize::MAX,
                    NemoChonkSlotDtype::Int64,
                    true,
                ),
                Err(NemoChonkError::Overflow(_))
            ));
        }
        assert!(
            (NemoChonkIndexQQuant::default_weights_scale(4).unwrap() - (512.0_f64.powf(-0.5) as f32))
                .abs()
                < 1e-7
        );
        assert!(
            (NemoChonkIndexQQuant::default_weights_scale(8).unwrap()
                - (1024.0_f64.powf(-0.5) as f32))
                .abs()
                < 1e-7
        );
        assert!(matches!(
            NemoChonkIndexQQuant::default_weights_scale(0),
            Err(NemoChonkError::Invalid(_))
        ));
        assert!(matches!(
            NemoChonkIndexQQuant::default_weights_scale(usize::MAX),
            Err(NemoChonkError::Overflow(_))
        ));

        // Scalar & pointer guards
        for bad_eps in [0.0f32, -1e-5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(check_positive_f32(bad_eps, "eps").is_err());
        }
        for bad_mf in [-0.01f32, 1.01, f32::NAN, f32::INFINITY] {
            assert!(check_max_forget(bad_mf).is_err());
        }
        assert!(check_max_forget(0.0).is_ok());
        assert!(check_max_forget(0.1).is_ok());
        assert!(check_max_forget(1.0).is_ok());
        assert!(check_live_rows_ptr(std::ptr::null()).is_err());
        assert!(check_live_rows_ptr(2usize as *const u32).is_err());
        assert!(check_live_rows_ptr(4usize as *const u32).is_ok());

        // Buffer overlap & in-place alias checks
        let a = fake_buf(0x1000, 1024);
        let b = fake_buf(0x1200, 1024); // partial overlap with a
        assert!(validate_buffers_ex(&[(a, 1024), (a, 1024)], &[16, 16], &[1], &[]).is_err());
        assert!(validate_buffers_ex(&[(a, 1024), (a, 1024)], &[16, 16], &[1], &[(0, 1)]).is_ok());
        assert!(validate_buffers_ex(&[(a, 1024), (b, 1024)], &[16, 16], &[1], &[(0, 1)]).is_err());
        let mut wrong_dev = fake_buf(0x4000, 1024);
        wrong_dev.device_id = 1;
        assert!(validate_buffers_ex(&[(a, 1024), (wrong_dev, 1024)], &[16, 16], &[1], &[]).is_err());
    }

    #[test]
    fn program_inventory_matches_python_exporter_counts_and_name_limits() {
        // Each K1 format adds four writers and five sparse readers per head count.
        let k1 = |head_counts: usize| 2 * (4 + 5 * head_counts);
        let nano_orig = NemoChonkGeometry::NANO
            .program_names(
                &NemoChonkKvFormat::ALL,
                "original",
                &[DECODE_ROWS, WIDE_DECODE_ROWS],
                PREFILL_ROWS,
                true,
                true,
                false,
                false,
            )
            .unwrap();
        assert_eq!(nano_orig.len(), 104 + k1(1));
        assert!(nano_orig.iter().any(|n| n == "nemochonk_bf16_projection_k3072_n128"));
        assert!(nano_orig.iter().any(|n| n == "nemochonk_bf16_projection_k3072_n128_live"));
        assert!(nano_orig.iter().any(|n| n == "nemochonk_bf16_projection_k3072_n4"));
        assert!(nano_orig.iter().any(|n| n == "nemochonk_bf16_projection_k3072_n4_live"));
        assert!(nano_orig.iter().any(|n| n == "nemochonk_bf16_projection_k3072_n512_f32"));
        assert!(nano_orig.iter().any(|n| n == "nemochonk_bf16_projection_k3072_n512_f32_live"));
        for pair in ["k3072_n24_n72", "k3072_n128_n4", "k3072_n512_f32_n768"] {
            assert!(nano_orig.iter().any(|n| *n == format!("nemochonk_bf16_pair_{pair}")));
        }
        assert!(!nano_orig.iter().any(|n| n.contains("_bf16_pair_") && n.ends_with("_live")));
        assert!(nano_orig.iter().any(|n| n == "nemochonk_bf16_projection_k3072_n262144_f32"));
        assert!(!nano_orig.iter().any(|n| n == "nemochonk_bf16_projection_k3072_n262144_f32_live"));
        assert!(nano_orig.iter().any(|n| n == "nemochonk_nano_gdp_core_h24_m64_live"));
        assert!(nano_orig.iter().any(|n| n == "nemochonk_nano_gdp_core_h24_m128_live"));
        assert!(nano_orig.iter().any(|n| n == "nemochonk_nano_gdp_commit_h24_m64"));
        assert!(nano_orig.iter().any(|n| n == "nemochonk_nano_gdp_commit_h24_m128"));
        assert!(nano_orig.iter().any(|n| n == "nemochonk_router_score_live"));
        assert!(!nano_orig.iter().any(|n| n.contains("mxfp8")));

        let nano_all = NemoChonkGeometry::NANO
            .program_names(
                &NemoChonkKvFormat::ALL,
                "all",
                &[DECODE_ROWS, WIDE_DECODE_ROWS],
                PREFILL_ROWS,
                true,
                true,
                false,
                false,
            )
            .unwrap();
        assert_eq!(nano_all.len(), 146 + k1(1));
        assert!(nano_all.iter().any(|n| n == "nemochonk_mxfp8_k3072_n4096_live"));
        assert!(nano_all.iter().any(|n| n == "nemochonk_wide_residual_read_norm_s3_h3072_mxfp8_live"));

        let flash_orig = NemoChonkGeometry::FLASH
            .program_names(
                &NemoChonkKvFormat::ALL,
                "original",
                &[DECODE_ROWS, WIDE_DECODE_ROWS],
                PREFILL_ROWS,
                true,
                true,
                false,
                false,
            )
            .unwrap();
        // Flash has 4 more programs than Nano (108 vs 104) because dsa_q_dim=8192 != shared_inter=7168,
        // whereas Nano deduplicates dsa_q_dim=4096 == shared_inter=4096 (2 exact + 2 live).
        assert_eq!(flash_orig.len(), 108 + k1(1));
        assert!(flash_orig.iter().any(|n| n == "nemochonk_bf16_projection_k5632_n8"));
        assert!(flash_orig.iter().any(|n| n == "nemochonk_bf16_projection_k5632_n8_live"));
        assert!(flash_orig.iter().any(|n| n == "nemochonk_bf16_projection_k5632_n512_f32"));
        assert!(flash_orig.iter().any(|n| n == "nemochonk_bf16_projection_k5632_n512_f32_live"));
        let flash_all = NemoChonkGeometry::FLASH
            .program_names(
                &NemoChonkKvFormat::ALL,
                "all",
                &[DECODE_ROWS, WIDE_DECODE_ROWS],
                PREFILL_ROWS,
                true,
                true,
                false,
                false,
            )
            .unwrap();
        assert_eq!(flash_all, flash_orig);

        let nano2_orig = NemoChonkGeometry::NANO_TP2
            .program_names(
                &NemoChonkKvFormat::ALL,
                "original",
                &[DECODE_ROWS, WIDE_DECODE_ROWS],
                PREFILL_ROWS,
                true,
                true,
                false,
                false,
            )
            .unwrap();
        assert_eq!(nano2_orig.len(), 122 + k1(2));
        let nano2_all = NemoChonkGeometry::NANO_TP2
            .program_names(
                &NemoChonkKvFormat::ALL,
                "all",
                &[DECODE_ROWS, WIDE_DECODE_ROWS],
                PREFILL_ROWS,
                true,
                true,
                false,
                false,
            )
            .unwrap();
        assert_eq!(nano2_all.len(), 168 + k1(2));

        let flash2_orig = NemoChonkGeometry::FLASH_TP2
            .program_names(
                &NemoChonkKvFormat::ALL,
                "original",
                &[DECODE_ROWS, WIDE_DECODE_ROWS],
                PREFILL_ROWS,
                true,
                true,
                false,
                false,
            )
            .unwrap();
        assert_eq!(flash2_orig.len(), 134 + k1(2));
        assert!(flash_orig.iter().any(|n| n == "nemochonk_bf16_pair_k5632_n128_n8"));
        assert!(flash_orig.iter().any(|n| n == "nemochonk_flash_gdp_core_h40_m128_live"));
        assert!(flash_orig.iter().any(|n| n == "nemochonk_router_logit_live"));
        assert!(NemoChonkGeometry::FLASH
            .program_names(
                &NemoChonkKvFormat::ALL,
                "fp8-compact",
                &[DECODE_ROWS, WIDE_DECODE_ROWS],
                PREFILL_ROWS,
                true,
                true,
                false,
                false,
            )
            .is_err());

        let union_all = inventory_program_names(
            &NemoChonkGeometry::ALL,
            &NemoChonkKvFormat::ALL,
            "all",
            &[DECODE_ROWS, WIDE_DECODE_ROWS],
            PREFILL_ROWS,
            true,
            true,
            false,
            false,
        )
        .unwrap();
        assert_eq!(union_all.len(), 328 + k1(3));
        for name in &union_all {
            validate_program_name(name).unwrap();
        }
    }

    #[test]
    fn spec_validators_enforce_exact_abi_and_fail_closed_on_drift() {
        // 1. GDP Core decode m128 live + commit pairing
        let gdp = NemoChonkGdpDescriptor::from_geometry(NemoChonkGeometry::NANO);
        let core_scratch = gdp.core_scratch_bytes(128).unwrap() as u64;
        let replay = gdp.replay_layout(128).unwrap();
        let gdp_spec = make_spec(
            gdp.core_program_name(128, true).unwrap(),
            NemoChonkGdpCore::expected_pointers(true, true),
            b"ii",
            128,
            Some(core_scratch),
            json!({
                "heads": 24,
                "k_dim": 128,
                "v_dim": 64,
                "householder": 3,
                "conv_kernel": 4,
                "conv_width": 16896,
                "value_width": 1536,
                "max_rows": 128,
                "decay_lower_bound": null,
                "replay_rows": 128,
                "replay_bytes": replay.bytes,
                "live_rows": true,
            }),
        );
        let core_layout = NemoChonkGdpCore::validate_spec(&gdp_spec, gdp, 128, true, true).unwrap();
        let mut bad_gdp = gdp_spec.clone();
        bad_gdp.geometry["decay_lower_bound"] = json!(-20.0);
        assert!(NemoChonkGdpCore::validate_spec(&bad_gdp, gdp, 128, true, true).is_err());

        let commit_spec = make_spec(
            gdp.commit_program_name(128).unwrap(),
            NemoChonkGdpCommit::expected_pointers().to_vec(),
            b"iii",
            128,
            None,
            json!({
                "heads": 24,
                "channels": 16896,
                "replay_rows": 128,
                "replay_bytes": replay.bytes,
            }),
        );
        let commit_layout = NemoChonkGdpCommit::validate_spec(&commit_spec, gdp, 128).unwrap();
        validate_gdp_commit_pairing(core_layout, commit_layout).unwrap();
        let mut mismatched_commit = commit_layout;
        mismatched_commit.replay_rows = 64;
        assert!(validate_gdp_commit_pairing(core_layout, mismatched_commit).is_err());

        // 2. Wide Residual write_read_norm (extra + dual + mxfp8 + exact/live twin parity)
        let wr = NemoChonkWideResidualDescriptor::from_geometry(NemoChonkGeometry::NANO);
        let wr_exact_spec = make_spec(
            wr.write_read_norm_program_name(true, true, true, false).unwrap(),
            NemoChonkWideResidualWriteReadNorm::expected_pointers(true, true, true, false),
            b"ifff",
            4096,
            None,
            json!({
                "streams": 3,
                "hidden": 3072,
                "has_extra_update": true,
                "dual_read": true,
                "store_normed": true,
                "quantize": true,
                "store_scale_rows": true,
                "store_scale_mma": true,
                "logit_dtype": "bfloat16",
            }),
        );
        let wr_spec = make_spec(
            wr.write_read_norm_program_name(true, true, true, true).unwrap(),
            NemoChonkWideResidualWriteReadNorm::expected_pointers(true, true, true, true),
            b"ifff",
            4096,
            None,
            json!({
                "streams": 3,
                "hidden": 3072,
                "has_extra_update": true,
                "dual_read": true,
                "store_normed": true,
                "quantize": true,
                "store_scale_rows": true,
                "store_scale_mma": true,
                "logit_dtype": "bfloat16",
                "live_rows": true,
            }),
        );
        NemoChonkWideResidualWriteReadNorm::validate_spec(
            &wr_exact_spec,
            wr,
            true,
            true,
            true,
            false,
        )
        .unwrap();
        NemoChonkWideResidualWriteReadNorm::validate_spec(&wr_spec, wr, true, true, true, true)
            .unwrap();
        crate::validate_live_twin(&wr_exact_spec, &wr_spec, &[]).unwrap();
        let mut bad_wr = wr_spec.clone();
        bad_wr.scalar_kinds = b"iff".to_vec();
        assert!(
            NemoChonkWideResidualWriteReadNorm::validate_spec(&bad_wr, wr, true, true, true, true)
                .is_err()
        );
        let mut bad_wr_scale = wr_spec.clone();
        bad_wr_scale.geometry["store_scale_mma"] = json!(false);
        assert!(NemoChonkWideResidualWriteReadNorm::validate_spec(
            &bad_wr_scale,
            wr,
            true,
            true,
            true,
            true,
        )
        .is_err());

        // 3. Index Top-K: narrow-head deterministic paged_fused (#970), wide-head paged_tiled, and prefill packed_contiguous
        let idx = NemoChonkIndexerDescriptor::from_geometry(NemoChonkGeometry::NANO);
        let idx_scratch = idx.topk_scratch_bytes(64, 16_384, NemoChonkMqaMode::Decode).unwrap() as u64;
        assert_eq!(idx_scratch, 4_196_352);
        let idx_spec = make_spec(
            idx.topk_program_name(NemoChonkMqaMode::Decode, 64, NemoChonkIndexSpace::Logical, true)
                .unwrap(),
            NemoChonkIndexTopK::expected_pointers(true),
            b"iii",
            64,
            Some(idx_scratch),
            json!({
                "num_heads": 4,
                "head_dim": 128,
                "topk": 2048,
                "max_rows": 64,
                "max_pages": 16384,
                "mode": "decode",
                "route": "paged_fused",
                "output_index_space": "logical",
                "deterministic": true,
                "supertile_tokens": 0,
                "runtime_sm_count": false,
                "live_rows": true,
            }),
        );
        NemoChonkIndexTopK::validate_spec(
            &idx_spec,
            idx,
            NemoChonkMqaMode::Decode,
            64,
            NemoChonkIndexSpace::Logical,
            true,
        )
        .unwrap();

        let mut serving = idx_spec.clone();
        serving.geometry["route"] = json!("narrow_fused");
        let validate_serving = |spec: &ProgramSpec| {
            NemoChonkIndexTopK::validate_spec(
                spec, idx, NemoChonkMqaMode::Decode, 64, NemoChonkIndexSpace::Logical, true,
            )
        };
        validate_serving(&serving).unwrap();
        serving.geometry["minimum_sms"] = json!(48);
        assert!(validate_serving(&serving).is_err());

        // Flash H=8 m128 narrow-head deterministic paged_fused
        let flash_idx = NemoChonkIndexerDescriptor::from_geometry(NemoChonkGeometry::FLASH);
        let flash_idx_scratch =
            flash_idx.topk_scratch_bytes(128, 16_384, NemoChonkMqaMode::Decode).unwrap() as u64;
        assert_eq!(flash_idx_scratch, 4_198_400);
        let flash_idx_spec = make_spec(
            flash_idx
                .topk_program_name(NemoChonkMqaMode::Decode, 128, NemoChonkIndexSpace::Logical, true)
                .unwrap(),
            NemoChonkIndexTopK::expected_pointers(true),
            b"iii",
            128,
            Some(flash_idx_scratch),
            json!({
                "num_heads": 8,
                "head_dim": 128,
                "topk": 2048,
                "max_rows": 128,
                "max_pages": 16384,
                "mode": "decode",
                "route": "paged_fused",
                "output_index_space": "logical",
                "deterministic": true,
                "supertile_tokens": 0,
                "runtime_sm_count": false,
                "live_rows": true,
            }),
        );
        NemoChonkIndexTopK::validate_spec(
            &flash_idx_spec,
            flash_idx,
            NemoChonkMqaMode::Decode,
            128,
            NemoChonkIndexSpace::Logical,
            true,
        )
        .unwrap();

        let mut flash_serving = flash_idx_spec.clone();
        flash_serving.geometry["route"] = json!("narrow_fused");
        let validate_flash = |spec: &ProgramSpec| {
            NemoChonkIndexTopK::validate_spec(
                spec, flash_idx, NemoChonkMqaMode::Decode, 128, NemoChonkIndexSpace::Logical, true,
            )
        };
        validate_flash(&flash_serving).unwrap();
        flash_serving.geometry["minimum_sms"] = json!(48);
        assert!(validate_flash(&flash_serving).is_err());

        // Fail-closed negative cases on narrow-head paged_fused:
        // (a) deterministic=false MUST be rejected
        let mut non_det = idx_spec.clone();
        non_det.geometry["deterministic"] = json!(false);
        assert!(NemoChonkIndexTopK::validate_spec(
            &non_det,
            idx,
            NemoChonkMqaMode::Decode,
            64,
            NemoChonkIndexSpace::Logical,
            true,
        )
        .is_err());
        // (b) stale paged_tiled route on narrow-head decode MUST be rejected
        let mut stale_tiled = idx_spec.clone();
        stale_tiled.geometry["route"] = json!("paged_tiled");
        assert!(NemoChonkIndexTopK::validate_spec(
            &stale_tiled,
            idx,
            NemoChonkMqaMode::Decode,
            64,
            NemoChonkIndexSpace::Logical,
            true,
        )
        .is_err());
        // (c) runtime_sm_count=true on narrow-head paged_fused MUST be rejected (3-scalar ABI preserved)
        let mut bad_sm_count = idx_spec.clone();
        bad_sm_count.geometry["runtime_sm_count"] = json!(true);
        bad_sm_count.scalar_kinds = b"iiii".to_vec();
        assert!(NemoChonkIndexTopK::validate_spec(
            &bad_sm_count,
            idx,
            NemoChonkMqaMode::Decode,
            64,
            NemoChonkIndexSpace::Logical,
            true,
        )
        .is_err());
        // (d) non-zero supertile_tokens on narrow-head paged_fused MUST be rejected
        let mut bad_supertile = idx_spec.clone();
        bad_supertile.geometry["supertile_tokens"] = json!(32768);
        assert!(NemoChonkIndexTopK::validate_spec(
            &bad_supertile,
            idx,
            NemoChonkMqaMode::Decode,
            64,
            NemoChonkIndexSpace::Logical,
            true,
        )
        .is_err());
        // (e) unknown route MUST be rejected
        let mut bad_route = idx_spec.clone();
        bad_route.geometry["route"] = json!("unexpected_route");
        assert!(NemoChonkIndexTopK::validate_spec(
            &bad_route,
            idx,
            NemoChonkMqaMode::Decode,
            64,
            NemoChonkIndexSpace::Logical,
            true,
        )
        .is_err());

        // Wide-head decode (H=16 > 8): accepts paged_tiled and REJECTS paged_fused!
        let wide_idx = NemoChonkIndexerDescriptor::new(5632, 16, 64, 2048).unwrap();
        let wide_scratch =
            wide_idx.topk_scratch_bytes(64, 16_384, NemoChonkMqaMode::Decode).unwrap() as u64;
        assert_eq!(wide_scratch, 11_537_408);
        let wide_spec = make_spec(
            wide_idx
                .topk_program_name(NemoChonkMqaMode::Decode, 64, NemoChonkIndexSpace::Logical, true)
                .unwrap(),
            NemoChonkIndexTopK::expected_pointers(true),
            b"iii",
            64,
            Some(wide_scratch),
            json!({
                "num_heads": 16,
                "head_dim": 128,
                "topk": 2048,
                "max_rows": 64,
                "max_pages": 16384,
                "mode": "decode",
                "route": "paged_tiled",
                "output_index_space": "logical",
                "deterministic": true,
                "supertile_tokens": 32768,
                "runtime_sm_count": false,
                "live_rows": true,
            }),
        );
        NemoChonkIndexTopK::validate_spec(
            &wide_spec,
            wide_idx,
            NemoChonkMqaMode::Decode,
            64,
            NemoChonkIndexSpace::Logical,
            true,
        )
        .unwrap();
        let mut wide_fused = wide_spec.clone();
        wide_fused.geometry["route"] = json!("paged_fused");
        assert!(NemoChonkIndexTopK::validate_spec(
            &wide_fused,
            wide_idx,
            NemoChonkMqaMode::Decode,
            64,
            NemoChonkIndexSpace::Logical,
            true,
        )
        .is_err());

        // Wide-head decode below 64 rows (H=16, m=32) requires runtime_sm_count=true (4 scalars "iiii"),
        // whereas narrow-head decode below 64 rows (H=4, m=32) stays paged_fused with runtime_sm_count=false ("iii").
        let wide_m32_scratch =
            wide_idx.topk_scratch_bytes(32, 16_384, NemoChonkMqaMode::Decode).unwrap() as u64;
        assert_eq!(wide_m32_scratch, 5_770_240);
        let wide_m32_spec = make_spec(
            wide_idx
                .topk_program_name(NemoChonkMqaMode::Decode, 32, NemoChonkIndexSpace::Logical, false)
                .unwrap(),
            NemoChonkIndexTopK::expected_pointers(false),
            b"iiii",
            32,
            Some(wide_m32_scratch),
            json!({
                "num_heads": 16,
                "head_dim": 128,
                "topk": 2048,
                "max_rows": 32,
                "max_pages": 16384,
                "mode": "decode",
                "route": "paged_tiled",
                "output_index_space": "logical",
                "deterministic": true,
                "supertile_tokens": 32768,
                "runtime_sm_count": true,
            }),
        );
        NemoChonkIndexTopK::validate_spec(
            &wide_m32_spec,
            wide_idx,
            NemoChonkMqaMode::Decode,
            32,
            NemoChonkIndexSpace::Logical,
            false,
        )
        .unwrap();
        let mut wide_m32_no_sm = wide_m32_spec.clone();
        wide_m32_no_sm.geometry["runtime_sm_count"] = json!(false);
        wide_m32_no_sm.scalar_kinds = b"iii".to_vec();
        assert!(NemoChonkIndexTopK::validate_spec(
            &wide_m32_no_sm,
            wide_idx,
            NemoChonkMqaMode::Decode,
            32,
            NemoChonkIndexSpace::Logical,
            false,
        )
        .is_err());

        // Narrow-head decode above 128 rows (H=4, m=129) falls back to paged_tiled and rejects paged_fused.
        let narrow_m129_scratch =
            idx.topk_scratch_bytes(129, 16_384, NemoChonkMqaMode::Decode).unwrap() as u64;
        assert_eq!(narrow_m129_scratch, 27_315_200);
        let narrow_m129_spec = make_spec(
            idx.topk_program_name(NemoChonkMqaMode::Decode, 129, NemoChonkIndexSpace::Logical, false)
                .unwrap(),
            NemoChonkIndexTopK::expected_pointers(false),
            b"iii",
            129,
            Some(narrow_m129_scratch),
            json!({
                "num_heads": 4,
                "head_dim": 128,
                "topk": 2048,
                "max_rows": 129,
                "max_pages": 16384,
                "mode": "decode",
                "route": "paged_tiled",
                "output_index_space": "logical",
                "deterministic": true,
                "supertile_tokens": 32768,
                "runtime_sm_count": false,
            }),
        );
        NemoChonkIndexTopK::validate_spec(
            &narrow_m129_spec,
            idx,
            NemoChonkMqaMode::Decode,
            129,
            NemoChonkIndexSpace::Logical,
            false,
        )
        .unwrap();
        let mut narrow_m129_fused = narrow_m129_spec.clone();
        narrow_m129_fused.geometry["route"] = json!("paged_fused");
        assert!(NemoChonkIndexTopK::validate_spec(
            &narrow_m129_fused,
            idx,
            NemoChonkMqaMode::Decode,
            129,
            NemoChonkIndexSpace::Logical,
            false,
        )
        .is_err());

        // Prefill (H=4 m4096): accepts packed_contiguous and REJECTS paged_fused!
        let prefill_scratch =
            idx.topk_scratch_bytes(4096, 16_384, NemoChonkMqaMode::Prefill).unwrap() as u64;
        assert_eq!(prefill_scratch, 742_556_672);
        let prefill_spec = make_spec(
            idx.topk_program_name(
                NemoChonkMqaMode::Prefill,
                4096,
                NemoChonkIndexSpace::Logical,
                false,
            )
            .unwrap(),
            NemoChonkIndexTopK::expected_pointers(false),
            b"iii",
            4096,
            Some(prefill_scratch),
            json!({
                "num_heads": 4,
                "head_dim": 128,
                "topk": 2048,
                "max_rows": 4096,
                "max_pages": 16384,
                "mode": "prefill",
                "route": "packed_contiguous",
                "output_index_space": "logical",
                "deterministic": true,
                "supertile_tokens": 32768,
                "runtime_sm_count": false,
            }),
        );
        NemoChonkIndexTopK::validate_spec(
            &prefill_spec,
            idx,
            NemoChonkMqaMode::Prefill,
            4096,
            NemoChonkIndexSpace::Logical,
            false,
        )
        .unwrap();
        let mut prefill_fused = prefill_spec.clone();
        prefill_fused.geometry["route"] = json!("paged_fused");
        assert!(NemoChonkIndexTopK::validate_spec(
            &prefill_fused,
            idx,
            NemoChonkMqaMode::Prefill,
            4096,
            NemoChonkIndexSpace::Logical,
            false,
        )
        .is_err());

        // 4. Sparse MQA FP8 decode m128 live (verifies i64 num_cache_pages scalar 'l')
        let mqa = NemoChonkMqaDescriptor::new(16, NemoChonkKvFormat::Fp8, 64, 2048).unwrap();
        let mqa_scratch = mqa.scratch_bytes(128, NemoChonkMqaMode::Decode, None).unwrap() as u64;
        let mqa_spec = make_spec(
            mqa.attention_program_name(
                NemoChonkMqaMode::Decode,
                NemoChonkSelectionMode::Sparse,
                128,
                true,
            )
            .unwrap(),
            NemoChonkSparseMqa::expected_pointers(NemoChonkSelectionMode::Sparse, false, true),
            b"iliiif",
            128,
            Some(mqa_scratch),
            json!({
                "num_q_heads": 16,
                "num_kv_heads": 1,
                "head_dim": 256,
                "max_rows": 128,
                "kv_format": "fp8",
                "mode": "decode",
                "selection_mode": "sparse",
                "page_size": 64,
                "topk": 2048,
                "num_splits": 8,
                "store_lse": false,
                "row_bytes": 528,
                "page_bytes": 33792,
                "live_rows": true,
            }),
        );
        NemoChonkSparseMqa::validate_spec(
            &mqa_spec,
            mqa,
            NemoChonkMqaMode::Decode,
            NemoChonkSelectionMode::Sparse,
            128,
            true,
        )
        .unwrap();
        let mut wrong_i32_pages = mqa_spec.clone();
        wrong_i32_pages.scalar_kinds = b"iiiiif".to_vec();
        assert!(NemoChonkSparseMqa::validate_spec(
            &wrong_i32_pages,
            mqa,
            NemoChonkMqaMode::Decode,
            NemoChonkSelectionMode::Sparse,
            128,
            true,
        )
        .is_err());

        // 5. BF16 projection with N=4 (Nano weights_proj) and F32 lm_head N=262144
        let wproj_exact_spec = make_spec(
            NemoChonkProjectionDescriptor::bf16_program_name(
                3072,
                4,
                NemoChonkProjectionOutput::Bf16,
                false,
            )
            .unwrap(),
            NemoChonkBf16Projection::expected_pointers(false),
            b"i",
            4096,
            None,
            json!({
                "width": 3072,
                "outputs": 4,
                "output_dtype": "torch.bfloat16",
                "reduction": "ordered_k16",
            }),
        );
        let wproj_spec = make_spec(
            NemoChonkProjectionDescriptor::bf16_program_name(
                3072,
                4,
                NemoChonkProjectionOutput::Bf16,
                true,
            )
            .unwrap(),
            NemoChonkBf16Projection::expected_pointers(true),
            b"i",
            4096,
            None,
            json!({
                "width": 3072,
                "outputs": 4,
                "output_dtype": "torch.bfloat16",
                "reduction": "ordered_k16",
                "live_rows": true,
            }),
        );
        NemoChonkBf16Projection::validate_spec(
            &wproj_exact_spec,
            3072,
            4,
            NemoChonkProjectionOutput::Bf16,
            false,
        )
        .unwrap();
        NemoChonkBf16Projection::validate_spec(
            &wproj_spec,
            3072,
            4,
            NemoChonkProjectionOutput::Bf16,
            true,
        )
        .unwrap();
        crate::validate_live_twin(&wproj_exact_spec, &wproj_spec, &[]).unwrap();

        let lm_spec = make_spec(
            NemoChonkProjectionDescriptor::bf16_program_name(
                3072,
                262_144,
                NemoChonkProjectionOutput::F32,
                false,
            )
            .unwrap(),
            NemoChonkBf16Projection::expected_pointers(false),
            b"i",
            128,
            None,
            json!({
                "width": 3072,
                "outputs": 262144,
                "output_dtype": "torch.float32",
                "reduction": "ordered_k16",
            }),
        );
        NemoChonkBf16Projection::validate_spec(
            &lm_spec,
            3072,
            262_144,
            NemoChonkProjectionOutput::F32,
            false,
        )
        .unwrap();

        // BF16 pairs: GDP scalars split K, the route pair keeps the chain
        for geom in [NemoChonkGeometry::NANO, NemoChonkGeometry::FLASH] {
            for pair in geom.bf16_pairs() {
                let geometry = json!({
                    "width": pair.input_features,
                    "outputs": pair.output_features,
                    "output_dtypes": pair.outputs.map(NemoChonkProjectionOutput::torch_dtype),
                    "reduction": if pair.split_k { "split_k" } else { "ordered_k16" },
                    "decode_rows": WIDE_DECODE_ROWS,
                    "x_tile_rows": pair.x_rows(1),
                });
                let spec = |geometry| {
                    make_spec(pair.program_name(), NemoChonkBf16PairProjection::POINTERS.to_vec(), b"i", 4096, None, geometry)
                };
                assert_eq!(NemoChonkBf16PairProjection::validate_spec(&spec(geometry.clone()), pair).unwrap(), 4096);
                let refused = |key: &str, value: serde_json::Value| {
                    let mut geometry = geometry.clone();
                    geometry[key] = value;
                    NemoChonkBf16PairProjection::validate_spec(&spec(geometry), pair).is_err()
                };
                assert!(refused("outputs", json!([pair.output_features[1], pair.output_features[0]])));
                assert!(refused("output_dtypes", json!(["torch.float32", "torch.float32"])));
                assert!(refused("reduction", json!(if pair.split_k { "ordered_k16" } else { "split_k" })));
                assert!(refused("decode_rows", json!(DECODE_ROWS)));
                assert!(refused("x_tile_rows", json!(2 * pair.x_rows(1))));
                let read = [1, 8, 9, 33, 64, 127, 128, 129].map(|rows| pair.x_rows(rows));
                assert_eq!(read, if pair.split_k { [1, 8, 9, 33, 64, 127, 128, 129] } else { [32, 32, 32, 64, 64, 128, 128, 129] });

                // One row fewer than the launch reads is refused.
                let row = pair.input_features * 2;
                let at = |i: usize, bytes| Buffer { ptr: ((i + 1) << 32) as *mut c_void, bytes, device_id: 0, flags: 0 };
                let w = [0, 1].map(|i| at(1 + i, pair.output_features[i] * row));
                for rows in [1, 16, 17, 33, 63, 64, 128, 129, 4095, PREFILL_ROWS] {
                    let out = [0, 1].map(|i| at(3 + i, rows * pair.output_features[i] * pair.outputs[i].bytes()));
                    let accepts = |x_rows| NemoChonkBf16PairProjection::check_buffers(pair, rows, at(0, x_rows * row), w, out).is_ok();
                    let least = if pair.split_k || rows > 128 { rows } else { rows.div_ceil(32) * 32 };
                    assert!(accepts(least) && !accepts(least - 1), "{} rows {rows}", pair.program_name());
                }
            }
        }

        // 6. Router, RMSNorm, ExpertInputQuant, ClampedRelu2, MXFP8, F32NarrowPack
        let rdesc = NemoChonkRouterDescriptor::from_geometry(NemoChonkGeometry::FLASH);
        let r_exact_spec = make_spec(
            rdesc.router_program_name(false),
            NemoChonkRouter::expected_pointers(false),
            b"i",
            4096,
            None,
            json!({
                "experts": 512,
                "topk": 10,
                "routed_scale": 3.16,
                "bias_space": "logit",
                "max_rows": 4096,
            }),
        );
        let r_spec = make_spec(
            rdesc.router_program_name(true),
            NemoChonkRouter::expected_pointers(true),
            b"i",
            128,
            None,
            json!({
                "experts": 512,
                "topk": 10,
                "routed_scale": 3.16,
                "bias_space": "logit",
                "max_rows": 128,
                "live_rows": true,
            }),
        );
        NemoChonkRouter::validate_spec(&r_exact_spec, rdesc, false).unwrap();
        NemoChonkRouter::validate_spec(&r_spec, rdesc, true).unwrap();
        crate::validate_live_twin(&r_exact_spec, &r_spec, &["max_rows"]).unwrap();

        let quant_spec = make_spec(
            rdesc.expert_input_quant_program_name(false).unwrap(),
            NemoChonkExpertInputQuant::expected_pointers(false),
            b"ii",
            4096,
            None,
            json!({
                "hidden": 1536,
                "row_bytes": 1584,
                "expected_m": 80,
                "amax_floor": 0.0,
            }),
        );
        NemoChonkExpertInputQuant::validate_spec(&quant_spec, 1536, false).unwrap();

        let act_desc = NemoChonkClampedRelu2Descriptor::new(12_288).unwrap();
        let act_spec = make_spec(
            act_desc.program_name(true),
            NemoChonkClampedRelu2::expected_pointers(true),
            b"i",
            4096,
            None,
            json!({
                "width": 12288,
                "clamp_scale": 16.0,
                "round_before_relu": false,
                "live_rows": true,
            }),
        );
        NemoChonkClampedRelu2::validate_spec(&act_spec, act_desc, true).unwrap();

        let mxfp8_spec = make_spec(
            NemoChonkProjectionDescriptor::mxfp8_program_name(3072, 4096, true).unwrap(),
            NemoChonkMxfp8Projection::expected_pointers(true),
            b"iii",
            128,
            None,
            json!({
                "input_features": 3072,
                "output_features": 4096,
                "encoding": "mxfp8",
                "input_dtype": "bf16",
                "rotation_count": 1,
                "sharded_side": 1,
                "abi_version": 2,
                "live_rows": true,
            }),
        );
        NemoChonkMxfp8Projection::validate_spec(&mxfp8_spec, 3072, 4096, true).unwrap();

        let np_spec = make_spec(
            NemoChonkProjectionDescriptor::f32_narrow_pack_program_name(3072, false).unwrap(),
            NemoChonkF32NarrowPack::expected_pointers(false),
            b"ii",
            4096,
            None,
            json!({"width": 3072, "pitch": 3072}),
        );
        NemoChonkF32NarrowPack::validate_spec(&np_spec, 3072, false).unwrap();
    }

    #[test]
    fn python_exporter_lockstep_matches_rust_inventory_byte_for_byte() {
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../python/tools/aot/export_b12x_nemochonk_aot.py");
        assert!(
            script.is_file(),
            "NemoChonk AOT exporter script missing at {}",
            script.display()
        );
        // Standalone --list enumerates the floating formats. The serving union adds K1.
        let cli_formats = [NemoChonkKvFormat::Bf16, NemoChonkKvFormat::Fp8];
        let cases: &[(&[&str], Vec<String>)] = &[
            (
                &["--geometry", "nano", "--core-view", "original", "--list"],
                NemoChonkGeometry::NANO
                    .program_names(
                        &cli_formats,
                        "original",
                        &[DECODE_ROWS, WIDE_DECODE_ROWS],
                        PREFILL_ROWS,
                        true,
                        true,
                        false,
                        false,
                    )
                    .unwrap(),
            ),
            (
                &["--geometry", "nano", "--core-view", "all", "--list"],
                NemoChonkGeometry::NANO
                    .program_names(
                        &cli_formats,
                        "all",
                        &[DECODE_ROWS, WIDE_DECODE_ROWS],
                        PREFILL_ROWS,
                        true,
                        true,
                        false,
                        false,
                    )
                    .unwrap(),
            ),
            (
                &["--geometry", "nano2", "--core-view", "all", "--list"],
                NemoChonkGeometry::NANO_TP2
                    .program_names(
                        &cli_formats,
                        "all",
                        &[DECODE_ROWS, WIDE_DECODE_ROWS],
                        PREFILL_ROWS,
                        true,
                        true,
                        false,
                        false,
                    )
                    .unwrap(),
            ),
            (
                &["--geometry", "flash", "--core-view", "original", "--list"],
                NemoChonkGeometry::FLASH
                    .program_names(
                        &cli_formats,
                        "original",
                        &[DECODE_ROWS, WIDE_DECODE_ROWS],
                        PREFILL_ROWS,
                        true,
                        true,
                        false,
                        false,
                    )
                    .unwrap(),
            ),
            (
                &["--geometry", "flash2", "--core-view", "original", "--list"],
                NemoChonkGeometry::FLASH_TP2
                    .program_names(
                        &cli_formats,
                        "original",
                        &[DECODE_ROWS, WIDE_DECODE_ROWS],
                        PREFILL_ROWS,
                        true,
                        true,
                        false,
                        false,
                    )
                    .unwrap(),
            ),
            (
                &[
                    "--all",
                    "--core-view",
                    "all",
                    "--include-gdp-full",
                    "--include-dense-mqa",
                    "--list",
                ],
                inventory_program_names(
                    &NemoChonkGeometry::ALL,
                    &cli_formats,
                    "all",
                    &[DECODE_ROWS, WIDE_DECODE_ROWS],
                    PREFILL_ROWS,
                    true,
                    true,
                    true,
                    true,
                )
                .unwrap(),
            ),
        ];

        for (cli_args, expected_rust) in cases {
            let output = std::process::Command::new("python3")
                .arg(&script)
                .args(*cli_args)
                .output()
                .expect("failed to invoke python3 on export_b12x_nemochonk_aot.py");
            assert!(
                output.status.success(),
                "exporter failed for {:?}: {}",
                cli_args,
                String::from_utf8_lossy(&output.stderr)
            );
            let py_names: Vec<String> = String::from_utf8(output.stdout)
                .expect("exporter stdout must be UTF-8")
                .lines()
                .filter(|line| !line.is_empty())
                .map(str::to_owned)
                .collect();
            assert_eq!(
                &py_names, expected_rust,
                "Python/Rust program inventory drift for {:?}",
                cli_args
            );
        }
    }

    #[test]
    fn bms_readers_require_headers_and_refuse_plain_writes_and_wide_decode() {
        use NemoChonkMqaMode::Decode;
        use NemoChonkSelectionMode::Sparse;
        for fmt in [NemoChonkKvFormat::I4m, NemoChonkKvFormat::I8I4m] {
            assert!(NemoChonkKvFormat::parse(fmt.as_str()).is_err());
            assert!(!NemoChonkKvFormat::ALL.contains(&fmt));
            assert!(fmt.page_bytes(PAGE_SIZE).unwrap() > PAGE_SIZE * fmt.row_bytes());
            assert!(fmt.page_bytes(PAGE_SIZE / 2).is_err());
            assert!(NemoChonkMqaDescriptor::kv_write_program_name(
                fmt, PAGE_SIZE, NemoChonkSlotDtype::Int64, false,
            ).is_err());
            let desc = NemoChonkMqaDescriptor::new(16, fmt, PAGE_SIZE, INDEX_TOPK).unwrap();
            assert!(desc.attention_program_name(Decode, Sparse, WIDE_DECODE_ROWS, false).is_err());
        }
    }

    const PLAIN_K1: [NemoChonkKvFormat; 3] = [
        NemoChonkKvFormat::I8,
        NemoChonkKvFormat::I8I4,
        NemoChonkKvFormat::I4,
    ];

    fn plain_k1_names() -> Vec<String> {
        inventory_program_names(
            &NemoChonkGeometry::ALL,
            &PLAIN_K1,
            "original",
            &[DECODE_ROWS, WIDE_DECODE_ROWS],
            PREFILL_ROWS,
            true,
            false,
            false,
            false,
        )
        .unwrap()
        .into_iter()
        .filter(|n| {
            n.starts_with("nemochonk_kv_cache_write_") || n.starts_with("nemochonk_sparse_mqa_")
        })
        .collect()
    }

    #[test]
    fn serving_inventory_matches_exporter_and_never_names_dense_k1() {
        use NemoChonkMqaMode::{Decode, Prefill};
        use NemoChonkSelectionMode::{Dense, Sparse};
        for fmt in PLAIN_K1 {
            let desc = NemoChonkMqaDescriptor::new(16, fmt, PAGE_SIZE, INDEX_TOPK).unwrap();
            for (mode, selection, rows) in [(Decode, Dense, 64), (Prefill, Dense, PREFILL_ROWS),
                (Decode, Sparse, 96), (Prefill, Sparse, 64)] {
                assert!(desc.attention_program_name(mode, selection, rows, false).is_err());
            }
        }
        let inventory = |dense| inventory_program_names(
            &NemoChonkGeometry::ALL, &NemoChonkKvFormat::ALL, "original",
            &[DECODE_ROWS, WIDE_DECODE_ROWS], PREFILL_ROWS, false, true, false, dense,
        ).unwrap();
        let dense = inventory(true);
        assert!(dense.iter().any(|n| n.contains("dense_mqa_fp8_")));
        assert!(!dense.iter().any(|n| n.contains("dense_mqa_i8_")));
        // Resolve names without importing the GPU compiler factories.
        let output = std::process::Command::new("python3")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../python/tools/aot"))
            .args(["-B", "-c", r#"
import functools
import export_b12x_nemochonk_aot as exporter
exporter.factory_for_descriptor = lambda d: functools.partial(dict, **d.params)
for family, suffix, *_ in exporter.serving_programs(("nano", "nano2", "flash", "flash2")):
    print(f"{family}_{suffix}")
"#])
            .output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        assert_eq!(inventory(false), String::from_utf8(output.stdout).unwrap().lines().collect::<Vec<_>>());
    }

    #[test]
    fn plain_k1_inventory_matches_exporter() {
        for fmt in PLAIN_K1 {
            let serving = matches!(fmt, NemoChonkKvFormat::I8 | NemoChonkKvFormat::I8I4);
            assert_eq!(NemoChonkKvFormat::parse(fmt.as_str()).ok(), serving.then_some(fmt));
            assert_eq!(NemoChonkKvFormat::ALL.contains(&fmt), serving);
            assert!(fmt.page_bytes(PAGE_SIZE / 2).is_err());
        }
        let output = std::process::Command::new("python3")
            .current_dir(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../python/tools/aot"),
            )
            .args([
                "-B",
                "export_b12x_nemochonk_aot.py",
                "--all",
                "--k1-only",
                "--list",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let names = plain_k1_names();
        assert_eq!(names.len(), 57);
        assert_eq!(
            names,
            String::from_utf8(output.stdout)
                .unwrap()
                .split_whitespace()
                .collect::<Vec<_>>()
        );
    }

    // Point at nemochonk_programs.json from --all --k1-only for either target.
    #[test]
    #[ignore = "requires an offline K1 exporter manifest"]
    fn plain_k1_compiler_specs() {
        let path = std::env::var_os("NEMOCHONK_K1_MANIFEST").unwrap();
        let manifest: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap();
        let entries = manifest["programs"].as_array().unwrap();
        let names = entries
            .iter()
            .map(|e| e["name"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(names, plain_k1_names());
        for entry in entries {
            let mut spec = spec_from_manifest_record(entry);
            let params = &entry["params"];
            let fmt = PLAIN_K1
                .into_iter()
                .find(|f| params["kv_format"] == f.as_str())
                .unwrap();
            let live = params["live_rows"].as_bool().unwrap_or(false);
            if entry["op"] == "kv_cache_write" {
                let slot = NemoChonkSlotDtype::ALL
                    .into_iter()
                    .find(|s| params["slot_dtype"] == s.as_str())
                    .unwrap();
                let validate = |spec: &ProgramSpec| {
                    NemoChonkKvCacheWrite::validate_spec(spec, fmt, PAGE_SIZE, slot, live)
                };
                validate(&spec).unwrap();
                spec.capacity_rows -= 1;
                assert!(validate(&spec).is_err());
                spec.capacity_rows += 1;
                spec.geometry["page_bytes"] = json!(0);
                assert!(validate(&spec).is_err());
            } else {
                assert_eq!(entry["op"], "sparse_mqa");
                let heads = params["num_q_heads"].as_u64().unwrap() as usize;
                let rows = params["max_rows"].as_u64().unwrap() as usize;
                let mode = match params["mode"].as_str().unwrap() {
                    "decode" => NemoChonkMqaMode::Decode,
                    "prefill" => NemoChonkMqaMode::Prefill,
                    other => panic!("unexpected mode {other}"),
                };
                let desc = NemoChonkMqaDescriptor::new(heads, fmt, PAGE_SIZE, INDEX_TOPK).unwrap();
                let validate = |spec: &ProgramSpec| {
                    NemoChonkSparseMqa::validate_spec(
                        spec,
                        desc,
                        mode,
                        NemoChonkSelectionMode::Sparse,
                        rows,
                        live,
                    )
                };
                validate(&spec).unwrap();
                *spec.scratch.get_mut("scratch").unwrap() += 1;
                assert!(validate(&spec).is_err());
                *spec.scratch.get_mut("scratch").unwrap() -= 1;
                spec.scalar_kinds[1] = b'i';
                assert!(validate(&spec).is_err());
            }
        }
    }

    fn spec_from_manifest_record(entry: &serde_json::Value) -> ProgramSpec {
        let pointers = entry["pointers"]
            .as_array()
            .expect("manifest pointers array")
            .iter()
            .map(|p| p["name"].as_str().expect("pointer name").to_owned())
            .collect();
        let scalar_kinds = entry["scalars"]
            .as_array()
            .expect("manifest scalars array")
            .iter()
            .map(|s| match s["type"].as_str().expect("scalar type") {
                "int32" => b'i',
                "int64" => b'l',
                "float32" => b'f',
                other => panic!("unexpected scalar type {other}"),
            })
            .collect();
        let scratch = entry["scratch_bytes_at_capacity"]
            .as_object()
            .expect("manifest scratch_bytes_at_capacity object")
            .iter()
            .map(|(k, v)| (k.clone(), v.as_u64().expect("scratch u64")))
            .collect();
        ProgramSpec {
            name: entry["name"].as_str().expect("program name").to_owned(),
            pointers,
            scalar_kinds,
            scratch,
            capacity_rows: entry["capacity_rows"].as_u64().expect("capacity_rows") as u32,
            geometry: entry["geometry"].clone(),
        }
    }

    fn validate_exported_manifest_record(entry: &serde_json::Value) {
        let spec = spec_from_manifest_record(entry);
        let op = entry["op"].as_str().expect("record op");
        let params = &entry["params"];
        let live_rows = params["live_rows"].as_bool().unwrap_or(false);
        let max_rows = params["max_rows"].as_u64().expect("max_rows") as usize;
        let mode = match params["mode"].as_str().expect("mode") {
            "decode" => NemoChonkMqaMode::Decode,
            "prefill" => NemoChonkMqaMode::Prefill,
            other => panic!("unexpected mode {other}"),
        };
        match op {
            "index_topk" => {
                let heads = params["num_heads"].as_u64().expect("num_heads") as usize;
                let topk = params["topk"].as_u64().expect("topk") as usize;
                let space = match params["output_index_space"].as_str().expect("space") {
                    "logical" => NemoChonkIndexSpace::Logical,
                    "physical" => NemoChonkIndexSpace::Physical,
                    other => panic!("unexpected index space {other}"),
                };
                let hidden = if heads <= 4 { 3072 } else { 5632 };
                let desc = NemoChonkIndexerDescriptor::new(hidden, heads, PAGE_SIZE, topk).unwrap();
                NemoChonkIndexTopK::validate_spec(&spec, desc, mode, max_rows, space, live_rows)
                    .unwrap_or_else(|e| panic!("{} failed validate_spec: {e}", spec.name));
            }
            "sparse_mqa" => {
                let q_heads = params["num_q_heads"].as_u64().expect("num_q_heads") as usize;
                let kv_format = match params["kv_format"].as_str().expect("kv_format") {
                    "fp8" => NemoChonkKvFormat::Fp8,
                    "bf16" => NemoChonkKvFormat::Bf16,
                    other => panic!("unexpected kv_format {other}"),
                };
                let selection = match params["selection_mode"].as_str().expect("selection_mode") {
                    "sparse" => NemoChonkSelectionMode::Sparse,
                    "dense" => NemoChonkSelectionMode::Dense,
                    other => panic!("unexpected selection_mode {other}"),
                };
                let page_size = params["page_size"].as_u64().expect("page_size") as usize;
                let topk = params["topk"].as_u64().expect("topk") as usize;
                let desc = NemoChonkMqaDescriptor::new(q_heads, kv_format, page_size, topk).unwrap();
                NemoChonkSparseMqa::validate_spec(&spec, desc, mode, selection, max_rows, live_rows)
                    .unwrap_or_else(|e| panic!("{} failed validate_spec: {e}", spec.name));
            }
            other => panic!("unexpected op in manifest check: {other}"),
        }
    }

    #[test]
    fn exported_manifest_records_validate_against_rust_index_topk_and_sparse_mqa() {
        let sample_records = vec![
            json!({
                "name": "nemochonk_index_topk_decode_h4_m64_live",
                "op": "index_topk",
                "params": {"max_rows": 64, "num_heads": 4, "max_pages": 16384, "mode": "decode", "topk": 2048, "output_index_space": "logical", "live_rows": true},
                "geometry": {"num_heads": 4, "head_dim": 128, "topk": 2048, "max_rows": 64, "max_pages": 16384, "mode": "decode", "route": "paged_fused", "output_index_space": "logical", "deterministic": true, "supertile_tokens": 0, "runtime_sm_count": false, "live_rows": true},
                "pointers": [{"name": "q_fp8"}, {"name": "weights"}, {"name": "index_k_cache"}, {"name": "page_table"}, {"name": "cache_lengths"}, {"name": "output_indices"}, {"name": "scratch"}, {"name": "live_rows_ptr"}],
                "scalars": [{"name": "rows", "type": "int32"}, {"name": "table_width", "type": "int32"}, {"name": "table_stride", "type": "int32"}],
                "capacity_rows": 64,
                "scratch_bytes_at_capacity": {"scratch": 4196352}
            }),
            json!({
                "name": "nemochonk_index_topk_decode_h8_m128_live",
                "op": "index_topk",
                "params": {"max_rows": 128, "num_heads": 8, "max_pages": 16384, "mode": "decode", "topk": 2048, "output_index_space": "logical", "live_rows": true},
                "geometry": {"num_heads": 8, "head_dim": 128, "topk": 2048, "max_rows": 128, "max_pages": 16384, "mode": "decode", "route": "paged_fused", "output_index_space": "logical", "deterministic": true, "supertile_tokens": 0, "runtime_sm_count": false, "live_rows": true},
                "pointers": [{"name": "q_fp8"}, {"name": "weights"}, {"name": "index_k_cache"}, {"name": "page_table"}, {"name": "cache_lengths"}, {"name": "output_indices"}, {"name": "scratch"}, {"name": "live_rows_ptr"}],
                "scalars": [{"name": "rows", "type": "int32"}, {"name": "table_width", "type": "int32"}, {"name": "table_stride", "type": "int32"}],
                "capacity_rows": 128,
                "scratch_bytes_at_capacity": {"scratch": 4198400}
            }),
            json!({
                "name": "nemochonk_sparse_mqa_fp8_decode_h32_m128_live",
                "op": "sparse_mqa",
                "params": {"max_rows": 128, "num_q_heads": 32, "kv_format": "fp8", "mode": "decode", "selection_mode": "sparse", "page_size": 64, "topk": 2048, "num_splits": 8, "live_rows": true},
                "geometry": {"num_q_heads": 32, "num_kv_heads": 1, "head_dim": 256, "max_rows": 128, "kv_format": "fp8", "mode": "decode", "selection_mode": "sparse", "page_size": 64, "topk": 2048, "num_splits": 8, "tile_n": 64, "has_cache_seqlens": true, "store_lse": false, "row_bytes": 528, "page_bytes": 33792, "live_rows": true},
                "pointers": [{"name": "query"}, {"name": "kv_cache"}, {"name": "block_table"}, {"name": "request_ids"}, {"name": "topk_indices"}, {"name": "cache_seqlens"}, {"name": "output"}, {"name": "scratch"}, {"name": "live_rows_ptr"}],
                "scalars": [{"name": "rows", "type": "int32"}, {"name": "num_cache_pages", "type": "int64"}, {"name": "table_batch", "type": "int32"}, {"name": "table_width", "type": "int32"}, {"name": "topk_width", "type": "int32"}, {"name": "sm_scale", "type": "float32"}],
                "capacity_rows": 128,
                "scratch_bytes_at_capacity": {"scratch": 33685504}
            }),
        ];
        for entry in &sample_records {
            validate_exported_manifest_record(entry);
        }

        if let Ok(path) = std::env::var("CUTEAFD_TEST_NEMOCHONK_MANIFEST") {
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("failed to read {path}: {e}"));
            let manifest: serde_json::Value =
                serde_json::from_str(&text).expect("manifest JSON");
            let programs = manifest["programs"].as_array().expect("programs array");
            assert!(!programs.is_empty(), "manifest programs must not be empty");
            for entry in programs {
                validate_exported_manifest_record(entry);
            }
        }
    }
}
