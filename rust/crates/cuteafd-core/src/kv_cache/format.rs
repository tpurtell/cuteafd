//! Attention KV-cache formats: the logical choice a launch makes, and the
//! versioned physical layouts that store it.
//!
//! A launch names *logical* precisions (`KV_CACHE=fp8`, `DRAFT_KV_CACHE=bf16`,
//! MiMo's `SWA_KV_CACHE=int8`): [`KvPrecision`] per stored component, grouped
//! as [`MlaKvFormat`] (latent content and RoPE key) or [`GqaKvFormat`] (K and
//! V), and per launch as a [`KvFormatSet`]. Engines, admission and planners
//! carry only *physical* layouts, which own the exact bytes of a record:
//!
//! | Layout | Records | Families |
//! |---|---|---|
//! | [`MlaKvLayout`] | 512 latent + 64 RoPE (or 512 NoPE) | GLM 5.3, GLM Flash, ML4, Kimi, Hy4, Hy4-flash |
//! | [`GqaRowKvLayout`] | one row: K, V, then every head's FP32 K and V descales | Qwen4, dense Qwen, Muse Spark, Inkling 2 Small/Mini |
//! | [`GqaPlaneKvLayout`] | separate K and V planes, each row its codes then head descales | Step-5, GQA drafter rings (`draft_kv.cuh`) |
//! | [`GqaPagePlaneKvLayout`] | separate K and V pages: every row's codes, then every row's descales | MiniMax M3 |
//! | [`MimoKvLayout`] | K (192) and V (128) with grouped FP32 scales | MiMo V2 / V2.6 |
//! | [`DsparkRingKvLayout`] | one 512-dim KV head, E4M3 with E8M0 K32 scales | ERNIE 5.5 Flash dSpark rings |
//!
//! [`PhysicalKvLayout::resolve`] maps a logical choice to the one existing
//! layout that stores it and fails closed otherwise: a choice no layout stores
//! (MLA `int8`, a split `fp8:bf16` K:V, Qwen `int8`) is an error at parse, plan
//! and admission, never a fallback to another layout. Record bytes, program
//! suffixes and prefix identities derive from the physical layout only.
//! Defaults are per family; no format here has a default.
use serde::{Deserialize, Serialize};

/// Precision of one stored KV component, as a launch value names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvPrecision {
    Bf16,
    Fp8,
    /// MiMo's legacy symmetric s8 (FP32 scale per 32 dims); no other cache stores it.
    Int8,
}

impl KvPrecision {
    pub const ALL: [Self; 3] = [Self::Bf16, Self::Fp8, Self::Int8];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Int8 => "int8",
        }
    }
}

impl std::str::FromStr for KvPrecision {
    type Err = KvFormatError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL.into_iter().find(|precision| precision.label() == value)
            .ok_or_else(|| KvFormatError::Unknown(value.into()))
    }
}

impl std::fmt::Display for KvPrecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(self.label()) }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KvFormatError {
    #[error("unknown KV cache format {0:?}: expected bf16, fp8 or int8")]
    Unknown(String),
    /// A logical choice no existing physical layout stores.
    #[error("{cache} KV cache has no {choice} layout (supported: {supported})")]
    Unsupported { cache: &'static str, choice: String, supported: &'static str },
}

/// Logical MLA choice: latent content and RoPE key precisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MlaKvFormat {
    pub content: KvPrecision,
    pub rope: KvPrecision,
}

impl MlaKvFormat {
    /// A launch value names the latent; every existing record keeps a BF16 RoPE key.
    pub const fn content(content: KvPrecision) -> Self { Self { content, rope: KvPrecision::Bf16 } }
}

impl std::fmt::Display for MlaKvFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.rope {
            KvPrecision::Bf16 => f.write_str(self.content.label()),
            rope => write!(f, "{}:{rope}", self.content),
        }
    }
}

/// Logical GQA choice: key and value precisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GqaKvFormat {
    pub k: KvPrecision,
    pub v: KvPrecision,
}

impl GqaKvFormat {
    /// A launch value names both K and V.
    pub const fn uniform(precision: KvPrecision) -> Self { Self { k: precision, v: precision } }
}

impl std::fmt::Display for GqaKvFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.k == self.v { f.write_str(self.k.label()) } else { write!(f, "{}:{}", self.k, self.v) }
    }
}

/// The KV choices one launch names. `None` selects the family default; each
/// family resolves its caches to physical layouts with [`PhysicalKvLayout::resolve`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvFormatSet {
    /// `KV_CACHE`: the target's main attention cache (MLA latent, or GQA K and V).
    pub main: Option<KvPrecision>,
    /// MiMo's `SWA_KV_CACHE`: its sliding-window and native-MTP rings. No other
    /// family selects SWA rings separately: Step-5, Muse and Hy4-flash rings
    /// follow `main`, Inkling's local rings are fixed BF16.
    pub swa: Option<KvPrecision>,
    /// `DRAFT_KV_CACHE`: the drafter's own GQA ring.
    pub draft: Option<KvPrecision>,
}

impl KvFormatSet {
    /// The main cache of an MLA family, or `default` when the launch names none.
    pub fn mla(&self, default: MlaKvLayout) -> Result<MlaKvLayout, KvFormatError> {
        self.main.map_or(Ok(default), |p| MlaKvLayout::resolve(MlaKvFormat::content(p)))
    }

    pub fn gqa_planes(&self, default: GqaPlaneKvLayout) -> Result<GqaPlaneKvLayout, KvFormatError> {
        self.main.map_or(Ok(default), |p| GqaPlaneKvLayout::resolve(GqaKvFormat::uniform(p)))
    }

    pub fn gqa_rows(&self, default: GqaRowKvLayout) -> Result<GqaRowKvLayout, KvFormatError> {
        self.main.map_or(Ok(default), |p| GqaRowKvLayout::resolve(GqaKvFormat::uniform(p)))
    }

    /// The drafter's GQA ring (every drafter ring with a selectable format is plane-laid).
    pub fn draft(&self, default: GqaPlaneKvLayout) -> Result<GqaPlaneKvLayout, KvFormatError> {
        self.draft.map_or(Ok(default), |p| GqaPlaneKvLayout::resolve(GqaKvFormat::uniform(p)))
    }

    pub fn mimo_swa(&self, default: MimoKvLayout) -> Result<MimoKvLayout, KvFormatError> {
        self.swa.map_or(Ok(default), |p| MimoKvLayout::resolve(GqaKvFormat::uniform(p)))
    }

    /// The drafter's single-head dSpark context ring (`v41_dspark_attention` records).
    pub fn dspark_ring(&self, default: DsparkRingKvLayout) -> Result<DsparkRingKvLayout, KvFormatError> {
        self.draft.map_or(Ok(default), DsparkRingKvLayout::resolve)
    }
}

/// A versioned physical KV record layout and the logical choice it stores.
pub trait PhysicalKvLayout: Copy + Sized + 'static {
    type Format: Copy + PartialEq + std::fmt::Display;
    /// Every layout of this kind, in launch-value order.
    const ALL: &'static [Self];
    /// The cache kind named in errors.
    const CACHE: &'static str;
    /// The logical choice this layout stores.
    fn format(self) -> Self::Format;
    /// The launch value of [`Self::format`].
    fn label(self) -> &'static str;

    /// The existing layout storing `format`; a choice no layout stores fails closed.
    fn resolve(format: Self::Format) -> Result<Self, KvFormatError> {
        Self::ALL.iter().copied().find(|layout| layout.format() == format)
            .ok_or_else(|| KvFormatError::Unsupported {
                cache: Self::CACHE, choice: format.to_string(), supported: Self::SUPPORTED })
    }

    /// Accepted launch values, for errors.
    const SUPPORTED: &'static str;
}

/// Parse a launch value naming both components of a cache and resolve it.
macro_rules! parse_layout {
    ($layout:ty, $format:expr) => {
        impl std::str::FromStr for $layout {
            type Err = KvFormatError;
            fn from_str(value: &str) -> Result<Self, Self::Err> {
                let precision: KvPrecision = value.parse()?;
                <$layout as PhysicalKvLayout>::resolve($format(precision))
            }
        }

        impl std::fmt::Display for $layout {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(PhysicalKvLayout::label(*self))
            }
        }
    };
}

/// The shared 512-latent + 64-RoPE MLA record (version 1 of each layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MlaKvLayout {
    /// BF16 latent then BF16 RoPE key.
    Bf16,
    /// E4M3 latent, one FP32 scale per 128 latent dims, then the BF16 RoPE key
    /// (the GLM "DS" record).
    Fp8,
}

/// MLA latent width of every existing record.
pub const MLA_LATENT_DIMS: usize = 512;
/// MLA RoPE-key width of every existing record with RoPE.
pub const MLA_ROPE_DIMS: usize = 64;
/// Latent dims sharing one FP32 scale in [`MlaKvLayout::Fp8`].
pub const MLA_FP8_SCALE_GROUP: usize = 128;

impl MlaKvLayout {
    /// Bytes of one token's record over `latent` content dims and `rope` RoPE dims
    /// (`rope` 0: a NoPE record).
    pub const fn record_bytes_for(self, latent: usize, rope: usize) -> usize {
        match self {
            Self::Bf16 => 2 * (latent + rope),
            Self::Fp8 => latent + 4 * (latent / MLA_FP8_SCALE_GROUP) + 2 * rope,
        }
    }

    /// The 512 + 64 record: 1152 B BF16, 656 B FP8.
    pub const fn record_bytes(self) -> usize { self.record_bytes_for(MLA_LATENT_DIMS, MLA_ROPE_DIMS) }

    /// The 512 NoPE record (GLM Flash, ML4 NoPE owners): 1024 B BF16, 528 B FP8.
    pub const fn nope_record_bytes(self) -> usize { self.record_bytes_for(MLA_LATENT_DIMS, 0) }

    /// Suffix of the attention programs reading these records.
    pub const fn program_suffix(self) -> &'static str {
        match self { Self::Bf16 => "", Self::Fp8 => "_fp8" }
    }

    pub const fn label(self) -> &'static str {
        match self { Self::Bf16 => "bf16", Self::Fp8 => "fp8" }
    }
}

impl PhysicalKvLayout for MlaKvLayout {
    type Format = MlaKvFormat;
    const ALL: &'static [Self] = &[Self::Bf16, Self::Fp8];
    const CACHE: &'static str = "MLA";
    const SUPPORTED: &'static str = "bf16, fp8";
    fn format(self) -> MlaKvFormat {
        match self {
            Self::Bf16 => MlaKvFormat::content(KvPrecision::Bf16),
            Self::Fp8 => MlaKvFormat::content(KvPrecision::Fp8),
        }
    }
    fn label(self) -> &'static str { MlaKvLayout::label(self) }
}
parse_layout!(MlaKvLayout, MlaKvFormat::content);

/// GQA records as separate K and V planes, one row per token. FP8 stores each
/// row as the E4M3 codes of every KV head, then one FP32 descale per head, then
/// zero padding to 16 B (version 1; `native/shared/cuda/draft_kv.cuh`, Step-5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GqaPlaneKvLayout {
    Bf16,
    Fp8,
}

impl GqaPlaneKvLayout {
    /// One K or V plane of `kv_heads` heads of `head_dim` dims.
    pub const fn plane_record_bytes(self, kv_heads: usize, head_dim: usize) -> usize {
        match self {
            Self::Bf16 => kv_heads * head_dim * 2,
            Self::Fp8 => (kv_heads * (head_dim + 4)).div_ceil(16) * 16,
        }
    }

    pub const fn label(self) -> &'static str {
        match self { Self::Bf16 => "bf16", Self::Fp8 => "fp8" }
    }
}

impl PhysicalKvLayout for GqaPlaneKvLayout {
    type Format = GqaKvFormat;
    const ALL: &'static [Self] = &[Self::Bf16, Self::Fp8];
    const CACHE: &'static str = "GQA";
    const SUPPORTED: &'static str = "bf16, fp8";
    fn format(self) -> GqaKvFormat {
        match self {
            Self::Bf16 => GqaKvFormat::uniform(KvPrecision::Bf16),
            Self::Fp8 => GqaKvFormat::uniform(KvPrecision::Fp8),
        }
    }
    fn label(self) -> &'static str { GqaPlaneKvLayout::label(self) }
}
parse_layout!(GqaPlaneKvLayout, GqaKvFormat::uniform);

/// GQA records as one row per token: K of every KV head, V of every KV head,
/// then (FP8) one FP32 K descale per head and one FP32 V descale per head,
/// unpadded (version 1; sparkinfer `_qwen4_attention_kernels`, `_muse_attention`,
/// `_inkling2_kernels`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GqaRowKvLayout {
    Bf16,
    Fp8,
}

impl GqaRowKvLayout {
    pub const fn payload_bytes(self, kv_heads: usize, head_dim: usize) -> usize {
        2 * kv_heads * head_dim * match self { Self::Bf16 => 2, Self::Fp8 => 1 }
    }

    pub const fn scale_bytes(self, kv_heads: usize) -> usize {
        match self { Self::Bf16 => 0, Self::Fp8 => 2 * kv_heads * 4 }
    }

    pub const fn record_bytes(self, kv_heads: usize, head_dim: usize) -> usize {
        self.payload_bytes(kv_heads, head_dim) + self.scale_bytes(kv_heads)
    }

    /// Byte offsets within one record: `[K, V, K descales, V descales]` (the
    /// descale offsets equal the record end for BF16, which has none).
    pub const fn offsets(self, kv_heads: usize, head_dim: usize) -> [usize; 4] {
        let v = self.payload_bytes(kv_heads, head_dim) / 2;
        let k_scales = 2 * v;
        [0, v, k_scales, k_scales + self.scale_bytes(kv_heads) / 2]
    }

    /// Suffix of the attention producer/reader programs over these records.
    pub const fn program_suffix(self) -> &'static str {
        match self { Self::Bf16 => "", Self::Fp8 => "_kv_fp8" }
    }

    pub const fn label(self) -> &'static str {
        match self { Self::Bf16 => "bf16", Self::Fp8 => "fp8" }
    }
}

impl PhysicalKvLayout for GqaRowKvLayout {
    type Format = GqaKvFormat;
    const ALL: &'static [Self] = &[Self::Bf16, Self::Fp8];
    const CACHE: &'static str = "GQA";
    const SUPPORTED: &'static str = "bf16, fp8";
    fn format(self) -> GqaKvFormat {
        match self {
            Self::Bf16 => GqaKvFormat::uniform(KvPrecision::Bf16),
            Self::Fp8 => GqaKvFormat::uniform(KvPrecision::Fp8),
        }
    }
    fn label(self) -> &'static str { GqaRowKvLayout::label(self) }
}
parse_layout!(GqaRowKvLayout, GqaKvFormat::uniform);

/// GQA records as separate K and V buffers of fixed-height pages. Each page
/// holds every row's E4M3 codes of every KV head, then every row's FP32 head
/// descales at a 16 B-aligned stride (version 1; sparkinfer `minimax_attention`
/// `inline_scale_offsets`). FP8 is the only layout MiniMax exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GqaPagePlaneKvLayout {
    Fp8,
}

impl GqaPagePlaneKvLayout {
    /// One row's share of a page: its codes plus its descale stride.
    pub const fn row_bytes(self, kv_heads: usize, head_dim: usize) -> usize {
        match self { Self::Fp8 => kv_heads * head_dim + self.scale_stride(kv_heads) }
    }

    /// Offset of a page's descales: after every row's codes.
    pub const fn scale_offset(self, kv_heads: usize, head_dim: usize, page_rows: usize) -> usize {
        match self { Self::Fp8 => page_rows * kv_heads * head_dim }
    }

    /// Bytes between consecutive rows' descales.
    pub const fn scale_stride(self, kv_heads: usize) -> usize {
        match self { Self::Fp8 => (4 * kv_heads).div_ceil(16) * 16 }
    }

    pub const fn label(self) -> &'static str {
        match self { Self::Fp8 => "fp8" }
    }
}

impl PhysicalKvLayout for GqaPagePlaneKvLayout {
    type Format = GqaKvFormat;
    const ALL: &'static [Self] = &[Self::Fp8];
    const CACHE: &'static str = "paged GQA";
    const SUPPORTED: &'static str = "fp8";
    fn format(self) -> GqaKvFormat {
        match self { Self::Fp8 => GqaKvFormat::uniform(KvPrecision::Fp8) }
    }
    fn label(self) -> &'static str { GqaPagePlaneKvLayout::label(self) }
}
parse_layout!(GqaPagePlaneKvLayout, GqaKvFormat::uniform);

/// MiMo's GQA records (sparkinfer `_mimo_kernels`): keys then values of every
/// KV head (unequal key and value dims), then for the quantized layouts one
/// FP32 scale per [`Self::scale_group`] dims of each head's key and value, the
/// record padded to 16 B (version 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MimoKvLayout {
    Bf16,
    /// Signed s8 with scales `amax / 127` per 32 dims (`kv8="s8"`).
    Int8,
    /// E4M3 with FP32 scales per 64 dims.
    Fp8,
}

impl MimoKvLayout {
    /// Dims of a key or value sharing one FP32 scale (0 for BF16).
    pub const fn scale_group(self) -> usize {
        match self { Self::Bf16 => 0, Self::Int8 => 32, Self::Fp8 => 64 }
    }

    /// One token's record of `kv_heads` heads with `k_dim` key and `v_dim` value dims.
    pub const fn record_bytes(self, kv_heads: usize, k_dim: usize, v_dim: usize) -> usize {
        let elems = kv_heads * (k_dim + v_dim);
        match self {
            Self::Bf16 => elems * 2,
            Self::Int8 | Self::Fp8 => (elems + 4 * elems / self.scale_group()).div_ceil(16) * 16,
        }
    }

    /// Program-name tag of the attention programs over these records (`full_producer{tag}_m64`).
    pub const fn program_tag(self) -> &'static str {
        match self { Self::Bf16 => "", Self::Int8 => "_kvint8", Self::Fp8 => "_kvfp8" }
    }

    pub const fn label(self) -> &'static str {
        match self { Self::Bf16 => "bf16", Self::Int8 => "int8", Self::Fp8 => "fp8" }
    }
}

impl PhysicalKvLayout for MimoKvLayout {
    type Format = GqaKvFormat;
    const ALL: &'static [Self] = &[Self::Bf16, Self::Int8, Self::Fp8];
    const CACHE: &'static str = "MiMo GQA";
    const SUPPORTED: &'static str = "bf16, int8, fp8";
    fn format(self) -> GqaKvFormat {
        match self {
            Self::Bf16 => GqaKvFormat::uniform(KvPrecision::Bf16),
            Self::Int8 => GqaKvFormat::uniform(KvPrecision::Int8),
            Self::Fp8 => GqaKvFormat::uniform(KvPrecision::Fp8),
        }
    }
    fn label(self) -> &'static str { MimoKvLayout::label(self) }
}
parse_layout!(MimoKvLayout, GqaKvFormat::uniform);

/// One 512-dim KV head per row as `v41_dspark_attention` reads its committed
/// rings (`cuteafd_v41_dspark_attention.h`): 512 E4M3 bytes then 16 E8M0
/// scales, one per 32 dims (version 1). The kernel reads FP8 rings only, so a
/// BF16 ring has no layout until a BF16 reader exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DsparkRingKvLayout {
    Fp8,
}

/// Dims of one dSpark ring row.
pub const DSPARK_RING_DIMS: usize = 512;
/// Dims sharing one E8M0 scale in [`DsparkRingKvLayout::Fp8`].
pub const DSPARK_RING_SCALE_GROUP: usize = 32;

impl DsparkRingKvLayout {
    /// One ring row: 528 B FP8.
    pub const fn record_bytes(self) -> usize {
        match self { Self::Fp8 => DSPARK_RING_DIMS + DSPARK_RING_DIMS / DSPARK_RING_SCALE_GROUP }
    }

    pub const fn label(self) -> &'static str {
        match self { Self::Fp8 => "fp8" }
    }
}

impl PhysicalKvLayout for DsparkRingKvLayout {
    type Format = KvPrecision;
    const ALL: &'static [Self] = &[Self::Fp8];
    const CACHE: &'static str = "dSpark ring";
    const SUPPORTED: &'static str = "fp8";
    fn format(self) -> KvPrecision {
        match self { Self::Fp8 => KvPrecision::Fp8 }
    }
    fn label(self) -> &'static str { DsparkRingKvLayout::label(self) }
}
parse_layout!(DsparkRingKvLayout, std::convert::identity);

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trips<L: PhysicalKvLayout + PartialEq + std::fmt::Debug + std::str::FromStr<Err = KvFormatError>>() {
        for &layout in L::ALL {
            assert_eq!(L::resolve(layout.format()), Ok(layout));
            assert_eq!(layout.label().parse::<L>(), Ok(layout));
        }
    }

    #[test]
    fn every_layout_round_trips_its_launch_value() {
        round_trips::<MlaKvLayout>();
        round_trips::<GqaPlaneKvLayout>();
        round_trips::<GqaRowKvLayout>();
        round_trips::<MimoKvLayout>();
        round_trips::<GqaPagePlaneKvLayout>();
        round_trips::<DsparkRingKvLayout>();
        for precision in KvPrecision::ALL {
            assert_eq!(precision.label().parse::<KvPrecision>(), Ok(precision));
            assert_eq!(precision.to_string(), precision.label());
        }
    }

    #[test]
    fn mla_records_keep_the_glm_contract() {
        assert_eq!(MlaKvLayout::Bf16.record_bytes(), 1152);
        assert_eq!(MlaKvLayout::Fp8.record_bytes(), 512 + 4 * 4 + 64 * 2);
        assert_eq!(MlaKvLayout::Fp8.record_bytes(), 656);
        assert_eq!(MlaKvLayout::Fp8.record_bytes(), crate::GLM52_MLA_FP8_DS_BYTES_PER_TOKEN);
        assert_eq!(MlaKvLayout::Bf16.nope_record_bytes(), 1024);
        assert_eq!(MlaKvLayout::Fp8.nope_record_bytes(), 528);
        assert_eq!((MlaKvLayout::Bf16.program_suffix(), MlaKvLayout::Fp8.program_suffix()), ("", "_fp8"));
    }

    #[test]
    fn gqa_records_keep_their_family_contracts() {
        // Qwen4 (2 x 256) and dense Qwen (8 x 128) rows: sparkinfer `_qwen4_attention_kernels`
        // writes K at 0, V at heads x dim, K descales at 2 x heads x dim, V descales after them.
        assert_eq!(GqaRowKvLayout::Fp8.record_bytes(2, 256), 1040);
        assert_eq!(GqaRowKvLayout::Fp8.offsets(2, 256), [0, 512, 1024, 1032]);
        assert_eq!(GqaRowKvLayout::Bf16.record_bytes(2, 256), 2048);
        assert_eq!(GqaRowKvLayout::Bf16.offsets(2, 256), [0, 1024, 2048, 2048]);
        assert_eq!(GqaRowKvLayout::Bf16.record_bytes(8, 128), 4096);
        assert_eq!(GqaRowKvLayout::Fp8.record_bytes(8, 128), 2112);
        assert_eq!(GqaRowKvLayout::Fp8.offsets(8, 128), [0, 1024, 2048, 2080]);
        assert_eq!((GqaRowKvLayout::Bf16.program_suffix(), GqaRowKvLayout::Fp8.program_suffix()), ("", "_kv_fp8"));
        // Muse (8 x 64) rows; Inkling (8 x 128) rows put descales at 2 x heads x 128 (`inkling2_glue`).
        assert_eq!(GqaRowKvLayout::Bf16.record_bytes(8, 64), 2048);
        assert_eq!(GqaRowKvLayout::Fp8.record_bytes(8, 64), 1024 + 64);
        assert_eq!(GqaRowKvLayout::Fp8.offsets(8, 128)[2], 2 * 8 * 128);
        // Step-5 (4 x 192) and drafter ring planes (8 x 128): codes, head descales, 16 B pad.
        assert_eq!(GqaPlaneKvLayout::Fp8.plane_record_bytes(4, 192), 784);
        assert_eq!(GqaPlaneKvLayout::Fp8.plane_record_bytes(8, 128), 1056);
        assert_eq!(GqaPlaneKvLayout::Bf16.plane_record_bytes(8, 128), 2048);
        // MiniMax pages (sparkinfer `minimax_attention`): record (heads x 132) padded to 16 B,
        // descales after the page's 64 rows of codes at stride record - heads x 128.
        for heads in 1..=16 {
            let record = (heads * 132 + 15) / 16 * 16;
            assert_eq!(GqaPagePlaneKvLayout::Fp8.row_bytes(heads, 128), record);
            assert_eq!(GqaPagePlaneKvLayout::Fp8.scale_offset(heads, 128, 64), 64 * heads * 128);
            assert_eq!(GqaPagePlaneKvLayout::Fp8.scale_stride(heads), record - heads * 128);
        }
        assert!("bf16".parse::<GqaPagePlaneKvLayout>().is_err());
    }

    #[test]
    fn serialized_labels_are_the_launch_values() {
        fn json<T: Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug>(value: T, label: &str) {
            assert_eq!(serde_json::to_string(&value).unwrap(), format!("\"{label}\""));
            assert_eq!(serde_json::from_str::<T>(&format!("\"{label}\"")).unwrap(), value);
        }
        for (precision, label) in [(KvPrecision::Bf16, "bf16"), (KvPrecision::Fp8, "fp8"), (KvPrecision::Int8, "int8")] {
            json(precision, label);
        }
        json(MlaKvLayout::Bf16, "bf16");
        json(MlaKvLayout::Fp8, "fp8");
        json(GqaPlaneKvLayout::Bf16, "bf16");
        json(GqaPlaneKvLayout::Fp8, "fp8");
        json(GqaRowKvLayout::Bf16, "bf16");
        json(GqaRowKvLayout::Fp8, "fp8");
        json(GqaPagePlaneKvLayout::Fp8, "fp8");
        json(MimoKvLayout::Bf16, "bf16");
        json(MimoKvLayout::Int8, "int8");
        json(MimoKvLayout::Fp8, "fp8");
        assert!(serde_json::from_str::<MlaKvLayout>("\"int8\"").is_err());
    }

    #[test]
    fn mimo_records_keep_grouped_scales() {
        // MiMo V2.6 Pro sliding attention: 8 KV heads, 192 key + 128 value dims.
        assert_eq!(MimoKvLayout::Bf16.record_bytes(8, 192, 128), 5120);
        assert_eq!(MimoKvLayout::Int8.record_bytes(8, 192, 128), 2880);
        assert_eq!(MimoKvLayout::Fp8.record_bytes(8, 192, 128), 2720);
        assert_eq!(MimoKvLayout::ALL.iter().map(|l| l.program_tag()).collect::<Vec<_>>(), ["", "_kvint8", "_kvfp8"]);
    }

    #[test]
    fn dspark_rings_are_fp8_only() {
        // v41_dspark_attention: [slots, 128, 528], 512 E4M3 then 16 E8M0 K32 scales.
        assert_eq!(DsparkRingKvLayout::Fp8.record_bytes(), 528);
        assert!(matches!("bf16".parse::<DsparkRingKvLayout>(),
            Err(KvFormatError::Unsupported { cache: "dSpark ring", supported: "fp8", .. })));
        let bf16 = KvFormatSet { draft: Some(KvPrecision::Bf16), ..Default::default() };
        assert!(bf16.dspark_ring(DsparkRingKvLayout::Fp8).is_err());
        assert_eq!(KvFormatSet::default().dspark_ring(DsparkRingKvLayout::Fp8), Ok(DsparkRingKvLayout::Fp8));
    }

    #[test]
    fn choices_without_a_layout_fail_closed() {
        assert!(matches!("int8".parse::<MlaKvLayout>(), Err(KvFormatError::Unsupported { cache: "MLA", .. })));
        assert!(matches!("int8".parse::<GqaPlaneKvLayout>(), Err(KvFormatError::Unsupported { .. })));
        assert!(matches!("int8".parse::<GqaRowKvLayout>(), Err(KvFormatError::Unsupported { .. })));
        assert!(matches!("i8".parse::<MimoKvLayout>(), Err(KvFormatError::Unknown(_))));
        let split = GqaKvFormat { k: KvPrecision::Fp8, v: KvPrecision::Bf16 };
        assert_eq!(split.to_string(), "fp8:bf16");
        for result in [GqaPlaneKvLayout::resolve(split).map(|_| ()), GqaRowKvLayout::resolve(split).map(|_| ()),
            MimoKvLayout::resolve(split).map(|_| ())] {
            assert!(matches!(result, Err(KvFormatError::Unsupported { choice, .. }) if choice == "fp8:bf16"));
        }
        let rope = MlaKvFormat { content: KvPrecision::Fp8, rope: KvPrecision::Fp8 };
        assert!(MlaKvLayout::resolve(rope).is_err());
        let set = KvFormatSet { main: Some(KvPrecision::Int8), swa: Some(KvPrecision::Fp8), draft: Some(KvPrecision::Int8) };
        assert!(set.mla(MlaKvLayout::Fp8).is_err());
        assert!(set.gqa_planes(GqaPlaneKvLayout::Fp8).is_err());
        assert!(set.draft(GqaPlaneKvLayout::Fp8).is_err());
        assert_eq!(set.mimo_swa(MimoKvLayout::Int8), Ok(MimoKvLayout::Fp8));
        assert_eq!(KvFormatSet::default().gqa_rows(GqaRowKvLayout::Bf16), Ok(GqaRowKvLayout::Bf16));
    }
}
