//! Attention KV-cache formats: the logical choice a launch makes, and the
//! versioned physical layouts that store it.
//!
//! A launch names *logical* precisions per attention kind with four keys:
//! `MLA_KV_CACHE=content[:rope]` ([`MlaKvFormat`]), `GQA_KV_CACHE=k[:v]`
//! ([`GqaKvFormat`]), and the single-valued `SWA_KV_CACHE` (main-model
//! sliding-window layers) and `DRAFT_KV_CACHE` (the drafter's ring). Each
//! component is a [`KvPrecision`]; [`KvFormatSet`] holds one launch's main-model
//! choices. Engines, admission and planners carry only *physical* layouts, which
//! own the exact bytes of a record:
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
//! Equivalent spellings are one choice: a bare MLA value keeps the BF16 RoPE key
//! (`fp8` is `fp8:bf16`) and a bare GQA value names both halves (`i8` is
//! `i8:i8`). [`std::fmt::Display`] prints the canonical (shortest) spelling that
//! logs, reports and cards record.
//!
//! [`PhysicalKvLayout::resolve`] maps a logical choice to the one existing
//! layout that stores it and fails closed otherwise: a choice no layout stores
//! (a split `fp8:bf16` K:V, Qwen `i8`, GQA `i4`, an `fp8:i8` MLA RoPE) is an error at
//! parse, plan and admission, never a fallback to another layout. A layout that
//! exists but whose kernels a family or build lacks is refused by that family's own
//! resolution (MLA integer records: [`MlaKvLayout::glm`], [`MlaKvLayout::float`]).
//! Record bytes, program suffixes and prefix identities derive from the physical
//! layout only. Defaults are per family; no format here has a default.
use serde::{Deserialize, Serialize};

use super::int_format::{
    BmsPageLayout, DraftIntKvLayout, GqaBmsKvLayout, GqaPlaneIntKvLayout, GqaRowIntKvLayout, KvIntCode, MlaIntKvLayout,
    MlaIntRope, KV_BMS_PAGE_VERSION, KV_INT_LAYOUT_VERSION,
};

/// Precision of one stored KV component, as a launch value names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvPrecision {
    Bf16,
    Fp8,
    /// 8-bit integer: MiMo's legacy record ([`MimoKvLayout::I8`]: symmetric s8, FP32 scale per
    /// 32 dims) and the v1 MLA records ([`MlaKvLayout::I8`], [`MlaKvLayout::I8RopeI8`]); every
    /// other cache refuses it until its layout lands.
    I8,
    /// 4-bit integer: the v1 MLA records ([`MlaKvLayout::I4`], [`MlaKvLayout::I4RopeI8`]); every
    /// other cache refuses it until its layout lands.
    I4,
    /// 4-bit integer with Design B block-mean subtraction: K1 `i4` token records in pages that
    /// carry one mean header per 16 tokens ([`super::BmsPageLayout`]). A component of a
    /// full-history cache (`MLA_KV_CACHE`, `GQA_KV_CACHE`) only: the single-valued keys refuse it.
    I4m,
    /// [`Self::I4m`] on components rotated by the 128-point RHT first: the same page bytes, its
    /// own identity. A `GQA_KV_CACHE` component only (`i4mr`, `i8:i4mr`); MLA has no layout for it.
    I4mr,
}

impl KvPrecision {
    /// Every precision a single-valued key names.
    pub const ALL: [Self; 4] = [Self::Bf16, Self::Fp8, Self::I8, Self::I4];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::I8 => "i8",
            Self::I4 => "i4",
            Self::I4m => "i4m",
            Self::I4mr => "i4mr",
        }
    }

    /// Whether this component stores block means (a BMS page format).
    pub const fn bms(self) -> bool { matches!(self, Self::I4m | Self::I4mr) }

    /// One component of a composite `MLA_KV_CACHE` / `GQA_KV_CACHE` value, BMS included.
    fn component(value: &str) -> Result<Self, KvFormatError> {
        Self::ALL.into_iter().chain([Self::I4m, Self::I4mr]).find(|precision| precision.label() == value)
            .ok_or_else(|| KvFormatError::Unknown(value.into()))
    }
}

/// The precision of a single-valued key (`SWA_KV_CACHE`, `DRAFT_KV_CACHE`). A colon names two
/// components, which only the composite MLA and GQA values take; `i4m` is a page format of a
/// full-history cache, which no single-valued key stores.
impl std::str::FromStr for KvPrecision {
    type Err = KvFormatError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value.contains(':') { return Err(KvFormatError::Single(value.into())); }
        Self::ALL.into_iter().find(|precision| precision.label() == value)
            .ok_or_else(|| KvFormatError::Unknown(value.into()))
    }
}

impl std::fmt::Display for KvPrecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(self.label()) }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KvFormatError {
    #[error("unknown KV cache precision {0:?}: expected bf16, fp8, i8 or i4")]
    Unknown(String),
    /// A colon form for a key that names one precision (`SWA_KV_CACHE`, `DRAFT_KV_CACHE`).
    #[error("{0:?} names two components; this KV cache takes one precision")]
    Single(String),
    /// A logical choice no existing physical layout stores.
    #[error("{cache} KV cache has no {choice} layout (supported: {supported})")]
    Unsupported { cache: &'static str, choice: String, supported: &'static str },
    /// A RoPE precision for MLA records that store no RoPE key.
    #[error("MLA records here have no RoPE key (NoPE): {0} names a {1} RoPE component; only bf16 (or a bare value) is accepted")]
    NoRope(String, KvPrecision),
    /// A record whose kernels and serving path this build does not carry yet (one switch per
    /// lane: [`K2_MLA_KV_SERVING`], [`GLM_FLASH_K2_MLA_KV_SERVING`], [`KIMI_K2_MLA_KV_SERVING`],
    /// [`HY4_K2_MLA_KV_SERVING`], [`HY4_FLASH_K2_MLA_KV_SERVING`]).
    #[error("{family} MLA KV cache {choice} needs the K2 kernels (#2942 K2/K4, sparkinfer Pin Bump #2) and \
        {family}'s serving path for them, which this build does not serve; {family} stores {served} until then")]
    NeedsK2Kernels { family: String, choice: String, served: &'static str },
    /// A format this build has the programs for but doesn't serve yet.
    #[error("{family} {choice} KV isn't available yet: this build serves only {served}")]
    NotAvailableYet { family: &'static str, choice: &'static str, served: &'static str },
    /// A Design B BMS page format (`i4m`, `i8:i4m`, `i4mr`, `i8:i4mr`, `i4m:i8`): it parses and resolves to its
    /// layout, and every family refuses it until that family's BMS rollout wires the kernels,
    /// the page seal and the open-page staging.
    #[error("{cache} KV cache {choice} is a BMS page format (Design B i4m) that no family serves in this build yet")]
    NeedsBmsRollout { cache: &'static str, choice: String },
    /// A record gated behind an unfinished K3/K4 serving phase (e.g. P3-D).
    #[error("{family} {key}={choice} needs K3/K4 integrated serving (#2942 {phase}); this build keeps its qualified records")]
    NeedsK3Serving { family: String, key: &'static str, choice: String, phase: &'static str },
    /// An integer MLA `DRAFT_KV_CACHE` requested for a resolved drafter whose rings are not MLA
    /// (for example Kimi block dSpark GQA planes).
    #[error("{family} {actual_drafter} rings are {supported}: DRAFT_KV_CACHE={choice} names MLA drafter records")]
    MismatchedIntDraftKv {
        family: String,
        actual_drafter: String,
        choice: String,
        supported: &'static str,
    },
}

/// Final resolved drafter state for MLA families (Kimi, Hy4, Hy4-flash, GLM 5.3 / ML4) when
/// resolving whether `DRAFT_KV_CACHE` is active and compatible with the selected drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedMlaDrafter<'a> {
    /// Final resolved drafter is off (no drafter loaded or allocated).
    Absent,
    /// Active MLA drafter (e.g. Kimi MLA DFlash2, ML4 `mtp_dspark`, Hy4 DFly2) whose ring stores
    /// an [`MlaKvLayout`].
    Mla,
    /// Active non-MLA drafter (e.g. Kimi block dSpark, GQA DFlash2) whose ring stores non-MLA
    /// records (`supported` describes its accepted formats for diagnostics).
    NonMla { kind: &'a str, supported: &'static str },
}

/// Resolve an already-parsed/supported MLA `DRAFT_KV_CACHE` against the final resolved drafter:
/// - [`ResolvedMlaDrafter::Absent`]: returns `Ok(None)` — supported drafter formats (including
///   integer ones) are ignored when the drafter is off so users can toggle `SPECULATOR=off`
///   without clearing `DRAFT_KV_CACHE` (matching Muse). Unknown or family-unsupported formats
///   must still be refused at parse/config resolution time.
/// - [`ResolvedMlaDrafter::Mla`]: returns `Ok(Some(draft_kv))` — the active MLA drafter uses this
///   record.
/// - [`ResolvedMlaDrafter::NonMla`]: refuses integer MLA records with
///   [`KvFormatError::MismatchedIntDraftKv`], and returns `Ok(None)` for BF16/FP8 (which the
///   non-MLA drafter resolves through its own plane/row layout).
pub fn resolve_active_mla_draft_kv(
    family: &str,
    draft_kv: MlaKvLayout,
    drafter: ResolvedMlaDrafter<'_>,
) -> Result<Option<MlaKvLayout>, KvFormatError> {
    match drafter {
        ResolvedMlaDrafter::Absent => Ok(None),
        ResolvedMlaDrafter::Mla => Ok(Some(draft_kv)),
        ResolvedMlaDrafter::NonMla { kind, supported } => {
            if draft_kv.int().is_some() {
                Err(KvFormatError::MismatchedIntDraftKv {
                    family: family.into(),
                    actual_drafter: kind.into(),
                    choice: draft_kv.label().into(),
                    supported,
                })
            } else {
                Ok(None)
            }
        }
    }
}

/// Split `first[:second]`; a bare value is `None` for the second component.
fn components(value: &str) -> Result<(KvPrecision, Option<KvPrecision>), KvFormatError> {
    match value.split_once(':') {
        None => Ok((KvPrecision::component(value)?, None)),
        Some((first, second)) if !second.contains(':') =>
            Ok((KvPrecision::component(first)?, Some(KvPrecision::component(second)?))),
        Some(_) => Err(KvFormatError::Unknown(value.into())),
    }
}

/// Logical MLA choice: latent content and RoPE key precisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MlaKvFormat {
    pub content: KvPrecision,
    pub rope: KvPrecision,
}

impl MlaKvFormat {
    /// A bare launch value names the latent; the RoPE key stays BF16.
    pub const fn content(content: KvPrecision) -> Self { Self { content, rope: KvPrecision::Bf16 } }

    /// This choice for NoPE records (GLM Flash): a non-BF16 RoPE component names a part
    /// the record does not have and is refused.
    pub fn nope(self) -> Result<Self, KvFormatError> {
        match self.rope {
            KvPrecision::Bf16 => Ok(self),
            rope => Err(KvFormatError::NoRope(self.to_string(), rope)),
        }
    }
}

/// `MLA_KV_CACHE=content[:rope]`; a bare value keeps the BF16 RoPE key.
impl std::str::FromStr for MlaKvFormat {
    type Err = KvFormatError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let (content, rope) = components(value)?;
        Ok(Self { content, rope: rope.unwrap_or(KvPrecision::Bf16) })
    }
}

/// The canonical spelling: bare when the RoPE key is BF16.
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
    /// A bare launch value names both K and V.
    pub const fn uniform(precision: KvPrecision) -> Self { Self { k: precision, v: precision } }
}

/// `GQA_KV_CACHE=k[:v]`; a bare value names both halves.
impl std::str::FromStr for GqaKvFormat {
    type Err = KvFormatError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let (k, v) = components(value)?;
        Ok(Self { k, v: v.unwrap_or(k) })
    }
}

/// The canonical spelling: bare when K and V match.
impl std::fmt::Display for GqaKvFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.k == self.v { f.write_str(self.k.label()) } else { write!(f, "{}:{}", self.k, self.v) }
    }
}

/// The main-model KV choices one launch names (`None`: the family default). Each
/// family resolves its caches to physical layouts with [`PhysicalKvLayout::resolve`];
/// which keys a family takes, and which values, is the family's own (planner and
/// launcher registries, docs/options.md).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvFormatSet {
    /// `MLA_KV_CACHE`: full-history MLA layers.
    pub mla: Option<MlaKvFormat>,
    /// `GQA_KV_CACHE`: full-attention GQA layers.
    pub gqa: Option<GqaKvFormat>,
    /// `SWA_KV_CACHE`: main-model sliding-window layers (the latent on MLA SWA layers).
    pub swa: Option<KvPrecision>,
    /// `DRAFT_KV_CACHE`: the drafter's own ring, for families that resolve it here.
    pub draft: Option<KvPrecision>,
}

impl KvFormatSet {
    pub fn mla(&self, default: MlaKvLayout) -> Result<MlaKvLayout, KvFormatError> {
        self.mla.map_or(Ok(default), MlaKvLayout::resolve)
    }

    /// [`Self::mla`] for a family whose BMS rollout is wired (`i4m`, `i4m:i8` resolve): its
    /// launch then needs the BMS kernels in the installed programs.
    pub fn mla_with_bms(&self, default: MlaKvLayout) -> Result<MlaKvLayout, KvFormatError> {
        self.mla.map_or(Ok(default), MlaKvLayout::resolve_with_bms)
    }

    pub fn gqa_planes(&self, default: GqaPlaneKvLayout) -> Result<GqaPlaneKvLayout, KvFormatError> {
        self.gqa.map_or(Ok(default), GqaPlaneKvLayout::resolve)
    }

    pub fn gqa_rows(&self, default: GqaRowKvLayout) -> Result<GqaRowKvLayout, KvFormatError> {
        self.gqa.map_or(Ok(default), GqaRowKvLayout::resolve)
    }

    pub fn mimo_full(&self, default: MimoServingKvLayout) -> Result<MimoServingKvLayout, KvFormatError> {
        self.gqa.map_or(Ok(default), MimoServingKvLayout::full)
    }

    /// Resolve MiMo's full-attention KV format while keeping rotated BMS (`i8:i4mr`) fail-closed
    /// with [`KvFormatError::NeedsBmsRollout`] until physical qualification clears.
    pub fn mimo_full_unrotated_bms(&self, default: MimoServingKvLayout) -> Result<MimoServingKvLayout, KvFormatError> {
        self.gqa.map_or(Ok(default), MimoServingKvLayout::full_unrotated_bms)
    }

    /// The drafter's GQA planar cache (`draft_kv.cuh` / block dSpark / DFlash2).
    pub fn draft_gqa_planes(&self, default: GqaPlaneKvLayout) -> Result<GqaPlaneKvLayout, KvFormatError> {
        self.draft.map_or(Ok(default), |p| GqaPlaneKvLayout::resolve(GqaKvFormat::uniform(p)))
    }

    /// The drafter's GQA row cache (dense Qwen native MTP).
    pub fn draft_gqa_rows(&self, default: GqaRowKvLayout) -> Result<GqaRowKvLayout, KvFormatError> {
        self.draft.map_or(Ok(default), |p| GqaRowKvLayout::resolve(GqaKvFormat::uniform(p)))
    }

    /// The drafter's MLA cache (Kimi MLA DFlash2, Mistral Large 4 mtp_dspark): the single
    /// `DRAFT_KV_CACHE` value names the latent (the RoPE key stays BF16), and a windowed
    /// `ring` refuses `i4` ([`DraftIntKvLayout::resolve`](super::DraftIntKvLayout::resolve)).
    pub fn draft_mla(&self, default: MlaKvLayout, ring: super::DraftRing) -> Result<MlaKvLayout, KvFormatError> {
        self.draft.map_or(Ok(default), |p| {
            let layout = MlaKvLayout::resolve(MlaKvFormat::content(p))?;
            if let Some(int) = layout.int() { super::DraftIntKvLayout::resolve(ring, int.content)?; }
            Ok(layout)
        })
    }

    pub fn mimo_swa(&self, default: MimoKvLayout) -> Result<MimoKvLayout, KvFormatError> {
        self.swa.map_or(Ok(default), |p| MimoKvLayout::resolve(GqaKvFormat::uniform(p)))
    }

    /// The drafter's single-head dSpark context ring (`v41_dspark_attention` records).
    pub fn dspark_ring(&self, default: DsparkRingKvLayout) -> Result<DsparkRingKvLayout, KvFormatError> {
        self.dspark_ring_with(default, false)
    }

    /// Resolve only after the family has proved its typed native capability.
    /// Syntax recognition alone does not enable a new serving format.
    pub fn dspark_ring_with(&self, default: DsparkRingKvLayout, bf16_available: bool) -> Result<DsparkRingKvLayout, KvFormatError> {
        let layout = self.draft.map_or(Ok(default), DsparkRingKvLayout::resolve).map_err(|err| match err {
            KvFormatError::Unsupported { cache, choice, .. } if !bf16_available =>
                KvFormatError::Unsupported { cache, choice, supported: "fp8" },
            other => other,
        })?;
        if layout == DsparkRingKvLayout::Bf16 && !bf16_available {
            return Err(KvFormatError::Unsupported { cache: "dSpark ring", choice: "bf16".into(), supported: "fp8" });
        }
        Ok(layout)
    }
}

/// A single-valued GQA key (`SWA_KV_CACHE`, `DRAFT_KV_CACHE`): one precision for
/// both halves, resolved to its layout. A clap `value_parser`.
pub fn parse_single_kv<L: PhysicalKvLayout<Format = GqaKvFormat>>(value: &str) -> Result<L, KvFormatError> {
    L::resolve(GqaKvFormat::uniform(value.parse()?))
}

/// The canonical spelling of a KV cache option value a report records, keyed by its
/// flag (`mla-kv-cache`, `gqa-kv-cache`, ...); `None` for other flags and for values
/// that do not parse (the server refused those already).
pub fn canonical_kv_value(flag: &str, value: &str) -> Option<String> {
    match flag {
        "mla-kv-cache" => value.parse::<MlaKvFormat>().ok().map(|format| format.to_string()),
        "gqa-kv-cache" => value.parse::<GqaKvFormat>().ok().map(|format| format.to_string()),
        "swa-kv-cache" | "draft-kv-cache" => value.parse::<KvPrecision>().ok().map(|precision| precision.to_string()),
        _ => None,
    }
}

/// A versioned physical KV record layout and the logical choice it stores.
pub trait PhysicalKvLayout: Copy + Sized + 'static {
    type Format: Copy + PartialEq + std::fmt::Display;
    /// Every layout of this kind a family can serve, in launch-value order.
    const ALL: &'static [Self];
    /// The Design B BMS page formats of this kind ([`super::BmsPageLayout`]): they resolve to
    /// their layouts ([`Self::resolve_with_bms`]) and no family serves them yet.
    const BMS: &'static [Self] = &[];
    /// The cache kind named in errors.
    const CACHE: &'static str;
    /// The logical choice this layout stores.
    fn format(self) -> Self::Format;
    /// The launch value of [`Self::format`].
    fn label(self) -> &'static str;
    /// Version of this layout's byte contract; a change to the bytes a record stores is a new
    /// version, so a retained snapshot of the old bytes is never restored ([`super::KvRecords`]).
    fn version(self) -> u8;
    /// This layout's name in prefix identities ([`super::KvRecords`]): the snapshot contract's
    /// own spelling, independent of later launch spellings, so identities only change with bytes.
    fn identity_name(self) -> &'static str { self.label() }
    /// Whether this is one of [`Self::BMS`].
    fn bms(self) -> bool { false }

    /// The layout storing `format`, BMS page formats included: the resolution a family takes
    /// once its BMS rollout serves them. A choice no layout stores fails closed.
    fn resolve_with_bms(format: Self::Format) -> Result<Self, KvFormatError> {
        Self::ALL.iter().chain(Self::BMS).copied().find(|layout| layout.format() == format)
            .ok_or_else(|| KvFormatError::Unsupported {
                cache: Self::CACHE, choice: format.to_string(), supported: Self::SUPPORTED })
    }

    /// The existing layout storing `format`; a choice no layout stores fails closed, and a BMS
    /// page format is refused ([`KvFormatError::NeedsBmsRollout`]) until a family serves it.
    fn resolve(format: Self::Format) -> Result<Self, KvFormatError> {
        let layout = Self::resolve_with_bms(format)?;
        if layout.bms() {
            return Err(KvFormatError::NeedsBmsRollout { cache: Self::CACHE, choice: format.to_string() });
        }
        Ok(layout)
    }

    /// Accepted launch values, for errors.
    const SUPPORTED: &'static str;
}

/// Parse a launch value (`MLA_KV_CACHE` or `GQA_KV_CACHE` syntax) and resolve it.
macro_rules! parse_layout {
    ($layout:ty, $format:ty) => {
        impl std::str::FromStr for $layout {
            type Err = KvFormatError;
            fn from_str(value: &str) -> Result<Self, Self::Err> {
                <$layout as PhysicalKvLayout>::resolve(value.parse::<$format>()?)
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
///
/// The integer layouts are the v1 K1 records ([`MlaIntKvLayout`]): the launch choice names
/// the latent code and the RoPE layers' key storage; a NoPE layer of the same launch stores
/// the latent alone ([`Self::record_bytes_for`] with `rope` 0). Whether a family serves a
/// layout is the family's own resolution (GLM families: [`Self::glm`]); generic consumers
/// that only run BF16/FP8 records take [`Self::float`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MlaKvLayout {
    /// BF16 latent then BF16 RoPE key.
    Bf16,
    /// E4M3 latent, one FP32 scale per 128 latent dims, then the BF16 RoPE key
    /// (the GLM "DS" record).
    Fp8,
    /// `i8` latent, BF16 RoPE key (K1 `i8:bf16`, 672 B; NoPE 544 B).
    I8,
    /// `i8` latent, `i8` RoPE key with an FP32 scale and offset (K1 `i8:i8`, 608 B; NoPE 544 B).
    #[serde(rename = "i8:i8")]
    I8RopeI8,
    /// `i4` latent, BF16 RoPE key (K1 `i4:bf16`, 416 B; NoPE 288 B).
    I4,
    /// `i4` latent, `i8` RoPE key (K1 `i4:i8`, 352 B; NoPE 288 B).
    #[serde(rename = "i4:i8")]
    I4RopeI8,
    /// BMS pages of K1 `i4:bf16` records (416 B; NoPE 288 B) with a latent-mean header per 16
    /// tokens ([`Self::bms_page`]).
    I4m,
    /// BMS pages of K1 `i4:i8` records (352 B; NoPE 288 B) with a latent-mean header per 16 tokens.
    #[serde(rename = "i4m:i8")]
    I4mRopeI8,
}

/// MLA latent width of every existing record.
pub const MLA_LATENT_DIMS: usize = 512;
/// MLA RoPE-key width of every existing record with RoPE.
pub const MLA_ROPE_DIMS: usize = 64;
/// Latent dims sharing one FP32 scale in [`MlaKvLayout::Fp8`].
pub const MLA_FP8_SCALE_GROUP: usize = 128;

/// Whether this build serves GLM 5.3's and Mistral Large 4's other target records (BF16 and the
/// v1 `i8`/`i4` records, #2942 K2/K4) and ML4's `mtp_dspark` BF16 and `i8` rings: the one switch
/// [`MlaKvLayout::glm`] and [`MlaKvLayout::ml4_draft`] read (GLM Flash has
/// [`GLM_FLASH_K2_MLA_KV_SERVING`]). The plan, its charges, the loaded programs, the caches,
/// prefix pages, prefill and the launcher all follow the launch's records, target and drafter
/// separately. GLM 5.3 checkpoints with FP8 attention weights, and EXLR8, still take only FP8
/// target records. These records are user options: fidelity and speed are measured and
/// reported, and never decide whether a record is allowed. The code must still be shown to be
/// correct: a launch loads the chosen records' own programs, its KV really is those records,
/// and its output is finite. FP8 is the default, and serves either way.
pub const K2_MLA_KV_SERVING: bool = true;

/// Whether this build serves GLM 5.3 Flash's BF16, `i8` and `i4` records: the switch
/// [`MlaKvLayout::glm_flash`] reads, and the only one for Flash (GLM 5.3 and ML4 have
/// [`K2_MLA_KV_SERVING`]). The plan, its charges, the loaded programs, the caches, prefix pages,
/// prefill and the launcher all follow the launch's one record. These records are user options:
/// fidelity and speed are measured and reported, and never decide whether a record is allowed.
/// The code must still be shown to be correct: a launch runs the chosen record's own programs,
/// its KV really is that record, and its output is finite. FP8 serves either way.
pub const GLM_FLASH_K2_MLA_KV_SERVING: bool = true;

/// Whether this build serves Kimi K3 / K3.1's v1 integer MLA records (`i8`, `i8:i8`, `i4`,
/// `i4:i8`; #2942 K2/K4): the switch [`MlaKvLayout::kimi`] reads for the target MLA cache and
/// the MLA DFlash2 drafters' rings (windowed, so no `i4` there). BF16 and FP8 serve unconditionally
/// (FP8 default). Integer records are opt-in on qualified Kimi setups; untested setups
/// (`DECODE_ROWS > 64`, 2-RTX `ATTENTION_PLACEMENT=heads`/`layers`, 1-RTX K3 dense, and K3
/// `original` BF16 core) are refused by the shared Kimi integer-KV contract before serving or
/// stopping any service.
pub const KIMI_K2_MLA_KV_SERVING: bool = true;

/// Whether this build serves Hy4's v1 integer MLA records (`i8`, `i8:i8`, `i4`, `i4:i8`;
/// #2942 K2/K4): the switch [`MlaKvLayout::hy4`] reads. The DSA cache, ContextSplit staging,
/// prefix pages, DFly2 recall and program selection all follow the launch's record; a launch
/// also needs the Hy4 integer programs, which admission checks in the installed set. BF16 and
/// FP8 serve either way (FP8 remains the default).
pub const HY4_K2_MLA_KV_SERVING: bool = true;

/// Whether this build serves Hy4-flash's v1 integer MLA records: the four GPU-qualified
/// integer pairs (`i8`, `i8:i8`, `i4`, `i4:i8` on full-history DSA layers paired with
/// `SWA_KV_CACHE=i8`, where the SWA-512 ring keeps the MLA RoPE precision: `i8` or `i8:i8`;
/// no windowed `i4`). The switch [`MlaKvLayout::hy4_flash`] reads. Untested mixed float
/// (`fp8`/`bf16`), mixed integer/non-integer pairs, 2-GPU `ATTENTION_PLACEMENT=heads`, and
/// 2-GPU DFly2 with `TP2_DFLASH=off` for integer KV stay refused fail-closed; matched
/// `fp8`/`fp8` and `bf16`/`bf16` serve either way, and `i8`/`i8` is the default.
pub const HY4_FLASH_K2_MLA_KV_SERVING: bool = true;

impl MlaKvLayout {
    /// The v1 integer record of a RoPE layer; `None` for BF16 and FP8.
    pub const fn int(self) -> Option<MlaIntKvLayout> {
        match self {
            Self::Bf16 | Self::Fp8 => None,
            Self::I8 => Some(MlaIntKvLayout::new(KvIntCode::I8, MlaIntRope::Bf16)),
            Self::I8RopeI8 => Some(MlaIntKvLayout::new(KvIntCode::I8, MlaIntRope::I8)),
            Self::I4 | Self::I4m => Some(MlaIntKvLayout::new(KvIntCode::I4, MlaIntRope::Bf16)),
            Self::I4RopeI8 | Self::I4mRopeI8 => Some(MlaIntKvLayout::new(KvIntCode::I4, MlaIntRope::I8)),
        }
    }

    /// Whether these are BMS pages (the token records are [`Self::int`]'s K1 `i4` records).
    pub const fn is_bms(self) -> bool { matches!(self, Self::I4m | Self::I4mRopeI8) }

    /// The BMS page of a layer with `rope` RoPE dims (0: NoPE), `rows` per page; `None` for
    /// every non-BMS layout.
    pub const fn bms_page(self, rope: usize, rows: usize) -> Option<BmsPageLayout> {
        match (self.is_bms(), self.int_for(rope)) {
            (true, Some(int)) => Some(BmsPageLayout::mla(int.rope, rows)),
            _ => None,
        }
    }

    /// Bytes of one page of `rows` 512-latent tokens of a layer with `rope` RoPE dims: `rows`
    /// records, plus the block headers of a BMS page.
    pub const fn page_bytes(self, rope: usize, rows: usize) -> usize {
        match self.bms_page(rope, rows) {
            Some(page) => page.stride(),
            None => rows * self.record_bytes_for(MLA_LATENT_DIMS, rope),
        }
    }

    /// The v1 integer record of a layer with `rope` RoPE dims (0: the NoPE record).
    pub const fn int_for(self, rope: usize) -> Option<MlaIntKvLayout> {
        match self.int() {
            None => None,
            Some(int) if rope == 0 => Some(MlaIntKvLayout::new(int.content, MlaIntRope::NoPe)),
            Some(int) => {
                assert!(rope == MLA_ROPE_DIMS, "integer MLA records carry 64 RoPE dims or none");
                Some(int)
            }
        }
    }

    /// Bytes of one token's record over `latent` content dims and `rope` RoPE dims
    /// (`rope` 0: a NoPE record).
    pub const fn record_bytes_for(self, latent: usize, rope: usize) -> usize {
        match self {
            Self::Bf16 => 2 * (latent + rope),
            Self::Fp8 => latent + 4 * (latent / MLA_FP8_SCALE_GROUP) + 2 * rope,
            Self::I8 | Self::I8RopeI8 | Self::I4 | Self::I4RopeI8 | Self::I4m | Self::I4mRopeI8 => match self.int_for(rope) {
                Some(int) => int.record_for(latent).record_bytes,
                None => unreachable!(),
            },
        }
    }

    /// The 512 + 64 record: 1152 B BF16, 656 B FP8, 672/608/416/352 B `i8`/`i8:i8`/`i4`/`i4:i8`.
    pub const fn record_bytes(self) -> usize { self.record_bytes_for(MLA_LATENT_DIMS, MLA_ROPE_DIMS) }

    /// The 512 NoPE record (GLM Flash, ML4 NoPE owners): 1024 B BF16, 528 B FP8, 544 B `i8`, 288 B `i4`.
    pub const fn nope_record_bytes(self) -> usize { self.record_bytes_for(MLA_LATENT_DIMS, 0) }

    /// Suffix of the attention programs reading these records, BF16 the base (Kimi K3).
    pub const fn program_suffix(self) -> &'static str {
        match (self, self.int()) {
            (Self::I4m, _) => "_i4m",
            (Self::I4mRopeI8, _) => "_i4m_i8",
            (_, Some(int)) => int.program_suffix(),
            (Self::Fp8, None) => "_fp8",
            (_, None) => "",
        }
    }

    /// The symbol-safe record tag of sparkinfer `mla_kv_cache_tag` (`bf16`, `fp8`, `i8`,
    /// `i8_i8`, `i4`, `i4_i8`, `i4m`, `i4m_i8`): a NoPE layer's record has the same tag as its launch.
    pub const fn program_tag(self) -> &'static str {
        match (self, self.int()) {
            (Self::I4m, _) => "i4m",
            (Self::I4mRopeI8, _) => "i4m_i8",
            (_, Some(int)) => int.program_tag(),
            (_, None) => self.label(),
        }
    }

    /// Program-name suffix of families whose base programs read FP8 records (GLM 5.3,
    /// Mistral Large 4, GLM 5.3 Flash), for a layer `rope` or not: none for FP8, else `_kv` +
    /// the record's [`Self::program_tag`] (`_kvbf16`, `_kvi8`, `_kvi8_i8`, `_kvi4`, `_kvi4_i8`;
    /// `_kv` keeps BF16 records apart from the BF16-weight `_bf16` programs). A NoPE layer's
    /// record has no RoPE storage, so `i8:i8` and `i8` NoPE programs are one (`_kvi8`). The
    /// exporter inserts it before the `_m{rows}` capacity suffix (its `--mla-kv-caches`
    /// wiring lands with the K2 kernels at Pin Bump #2).
    pub const fn fp8_base_program_suffix(self, rope: bool) -> &'static str {
        match (self, rope) {
            (Self::Fp8, _) => "",
            (Self::Bf16, _) => "_kvbf16",
            (Self::I8, _) | (Self::I8RopeI8, false) => "_kvi8",
            (Self::I8RopeI8, true) => "_kvi8_i8",
            (Self::I4, _) | (Self::I4RopeI8, false) => "_kvi4",
            (Self::I4RopeI8, true) => "_kvi4_i8",
            (Self::I4m, _) | (Self::I4mRopeI8, false) => "_kvi4m",
            (Self::I4mRopeI8, true) => "_kvi4m_i8",
        }
    }

    /// The canonical `MLA_KV_CACHE` launch spelling (a bare content keeps the BF16 RoPE key).
    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::I8 => "i8",
            Self::I8RopeI8 => "i8:i8",
            Self::I4 => "i4",
            Self::I4RopeI8 => "i4:i8",
            Self::I4m => "i4m",
            Self::I4mRopeI8 => "i4m:i8",
        }
    }

    /// The `kv_cache` string sparkinfer's K2 entry points take for this record
    /// (`canonical_mla_kv_cache`: `i8` is `i8:bf16`; NoPE geometries take the bare content).
    pub const fn kernel_kv_cache(self, rope: bool) -> &'static str {
        match (self, self.int(), rope) {
            (Self::I4m | Self::I4mRopeI8, _, false) => "i4m",
            (Self::I4m, _, true) => "i4m:bf16",
            (Self::I4mRopeI8, _, true) => "i4m:i8",
            (_, Some(int), false) => int.content.label(),
            (_, Some(int), true) => int.label(),
            (_, None, _) => self.label(),
        }
    }

    /// A BMS page format is refused until its family's rollout (also for a layout that reached
    /// a family without [`PhysicalKvLayout::resolve`], such as a deserialized plan).
    fn refuse_bms(self) -> Result<Self, KvFormatError> {
        if self.is_bms() {
            return Err(KvFormatError::NeedsBmsRollout { cache: "MLA", choice: self.label().into() });
        }
        Ok(self)
    }

    /// This layout for a consumer that runs BF16 and FP8 records only: an integer record
    /// fails closed with the pre-K2 refusal (no layout of that kind for it).
    pub fn float(self) -> Result<Self, KvFormatError> {
        match self.int() {
            None => Ok(self),
            Some(_) => Err(KvFormatError::Unsupported { cache: "MLA", choice: self.label().into(), supported: "bf16, fp8" }),
        }
    }

    /// A `bf16`/`fp8` launch value of a float-only consumer (a clap `value_parser`).
    pub fn parse_float(value: &str) -> Result<Self, KvFormatError> { value.parse::<Self>()?.float() }

    /// This layout for a GLM-family target (GLM 5.3, Mistral Large 4; GLM 5.3 Flash has
    /// [`Self::glm_flash`]; ML4's drafter has [`Self::ml4_draft`]). FP8 always serves. BF16 and
    /// the integer records serve with [`K2_MLA_KV_SERVING`]. The BMS pages (`i4m`, `i4m:i8`,
    /// #419) pass here; the launch's program gate refuses them while their kernels are not
    /// exported.
    pub fn glm(self, family: &str) -> Result<Self, KvFormatError> {
        self.glm_with(family, K2_MLA_KV_SERVING)
    }

    /// This layout for GLM 5.3 Flash, whose NoPE records have no RoPE part: a RoPE component is
    /// refused whatever the switch says. FP8 always serves; BF16, `i8` and `i4` serve with
    /// [`GLM_FLASH_K2_MLA_KV_SERVING`]; `i4m` passes to the launch's program gate.
    pub fn glm_flash(self) -> Result<Self, KvFormatError> {
        self.format().nope()?;
        self.glm_with("glm5_flash", GLM_FLASH_K2_MLA_KV_SERVING)
    }

    /// [`Self::glm`] with the K2 switch given (tests cover both sides of the pin bump).
    pub fn glm_with(self, family: &str, k2_kernels: bool) -> Result<Self, KvFormatError> {
        match self {
            Self::Fp8 => Ok(self),
            _ if k2_kernels || self.is_bms() => Ok(self),
            _ => Err(KvFormatError::NeedsK2Kernels { family: family.into(), choice: self.label().into(), served: "fp8" }),
        }
    }

    /// The record of ML4's `mtp_dspark` rings (`DRAFT_KV_CACHE`, default FP8). The plan (which
    /// the launcher asks), serve and golden all use this check, so they can't disagree. The
    /// rings are windowed, so there is no `i4`. FP8 always serves. BF16 and `i8` serve with
    /// [`K2_MLA_KV_SERVING`], whatever the target's record is.
    pub fn ml4_draft(named: Option<KvPrecision>) -> Result<Self, KvFormatError> {
        Self::ml4_draft_with(named, K2_MLA_KV_SERVING)
    }

    /// [`Self::ml4_draft`] with the switch given.
    pub fn ml4_draft_with(named: Option<KvPrecision>, k2_kernels: bool) -> Result<Self, KvFormatError> {
        let record = KvFormatSet { draft: named, ..Default::default() }.draft_mla(Self::Fp8, super::DraftRing::Windowed)?;
        if record == Self::Fp8 || k2_kernels { return Ok(record); }
        Err(KvFormatError::NotAvailableYet { family: "Mistral Large 4 mtp_dspark drafter", choice: record.label(), served: "fp8" })
    }

    /// This layout for a family that serves BF16 and FP8 records today and whose v1 integer
    /// records wait for its K2 lane (`serving`: [`KIMI_K2_MLA_KV_SERVING`],
    /// [`HY4_K2_MLA_KV_SERVING`], [`HY4_FLASH_K2_MLA_KV_SERVING`]; tests pass either side).
    pub fn k2_int_with(self, family: &str, serving: bool) -> Result<Self, KvFormatError> {
        match self.refuse_bms()?.int() {
            Some(_) if !serving => Err(KvFormatError::NeedsK2Kernels {
                family: family.into(), choice: self.label().into(), served: "bf16 or fp8" }),
            _ => Ok(self),
        }
    }

    /// [`Self::k2_int_with`] for Kimi K3 / K3.1 target and MLA drafter records.
    pub fn kimi(self, family: &str) -> Result<Self, KvFormatError> { self.k2_int_with(family, KIMI_K2_MLA_KV_SERVING) }

    /// A launch value of a family whose BMS rollout is wired, BMS pages included (a clap
    /// `value_parser`; GLM 5.3, ML4 and GLM Flash, which then check it with [`Self::glm`] and
    /// [`Self::glm_flash`]).
    pub fn parse_with_bms(value: &str) -> Result<Self, KvFormatError> {
        Self::resolve_with_bms(value.parse::<MlaKvFormat>()?)
    }

    /// A Kimi target launch value [`Self::kimi`] accepts (a clap `value_parser`).
    pub fn parse_kimi(value: &str) -> Result<Self, KvFormatError> { value.parse::<Self>()?.kimi("kimi_k3") }

    /// [`Self::k2_int_with`] for Hy4's target and DFly2 records, BMS pages included (#421: a
    /// BMS launch needs its BMS programs, which the installed-program check requires).
    pub fn hy4(self) -> Result<Self, KvFormatError> {
        if self.is_bms() { return Ok(self); }
        self.k2_int_with("hy4", HY4_K2_MLA_KV_SERVING)
    }

    /// A launch value [`Self::hy4`] accepts (a clap `value_parser`).
    pub fn parse_hy4(value: &str) -> Result<Self, KvFormatError> {
        Self::resolve_with_bms(value.parse::<MlaKvFormat>()?)?.hy4()
    }

    /// [`Self::k2_int_with`] for Hy4-flash records (DSA layers and the SWA-512 ring), BMS pages
    /// included on the DSA layers (#421; the SWA ring never stores them).
    pub fn hy4_flash(self) -> Result<Self, KvFormatError> {
        if self.is_bms() { return Ok(self); }
        self.k2_int_with("hy4_flash", HY4_FLASH_K2_MLA_KV_SERVING)
    }

    /// A launch value [`Self::hy4_flash`] accepts (a clap `value_parser`).
    pub fn parse_hy4_flash(value: &str) -> Result<Self, KvFormatError> {
        Self::resolve_with_bms(value.parse::<MlaKvFormat>()?)?.hy4_flash()
    }
}

impl PhysicalKvLayout for MlaKvLayout {
    type Format = MlaKvFormat;
    const ALL: &'static [Self] = &[Self::Bf16, Self::Fp8, Self::I8, Self::I8RopeI8, Self::I4, Self::I4RopeI8];
    const BMS: &'static [Self] = &[Self::I4m, Self::I4mRopeI8];
    const CACHE: &'static str = "MLA";
    const SUPPORTED: &'static str = "bf16, fp8, i8, i8:i8, i4, i4:i8";
    fn format(self) -> MlaKvFormat {
        let rope = |rope| match rope { MlaIntRope::I8 => KvPrecision::I8, MlaIntRope::Bf16 | MlaIntRope::NoPe => KvPrecision::Bf16 };
        match self.int() {
            Some(int) => MlaKvFormat {
                content: match int.content {
                    KvIntCode::I8 => KvPrecision::I8,
                    KvIntCode::I4 if self.is_bms() => KvPrecision::I4m,
                    KvIntCode::I4 => KvPrecision::I4,
                },
                rope: rope(int.rope),
            },
            None => MlaKvFormat::content(match self { Self::Bf16 => KvPrecision::Bf16, _ => KvPrecision::Fp8 }),
        }
    }
    fn label(self) -> &'static str { MlaKvLayout::label(self) }
    fn version(self) -> u8 {
        match self.int() {
            Some(_) if self.is_bms() => KV_BMS_PAGE_VERSION as u8,
            Some(_) => super::int_format::KV_INT_LAYOUT_VERSION as u8,
            None => 1,
        }
    }
    /// BF16 and FP8 keep their launch names; an integer record is named by its K1 format
    /// string (`i8:bf16`, `i8:i8`, `i4:bf16`, `i4:i8`), the snapshot contract's own spelling,
    /// so a later change of launch spelling never changes the identity of the same bytes. BMS
    /// pages name their own page format (`i4m:bf16`, `i4m:i8`).
    fn identity_name(self) -> &'static str {
        match (self, self.int()) {
            (Self::I4m, _) => "i4m:bf16",
            (Self::I4mRopeI8, _) => "i4m:i8",
            (_, Some(int)) => int.label(),
            (_, None) => self.label(),
        }
    }
    fn bms(self) -> bool { self.is_bms() }
}
parse_layout!(MlaKvLayout, MlaKvFormat);

/// Enforce P3-C windowed-ring contract refusals (`SWA_KV_CACHE=i4` and
/// windowed `DRAFT_KV_CACHE=i4`), including when a launch's drafter is disabled.
/// Legacy MiMo `i8` keeps its signed per-32 record; opt-in integer and split
/// full/SWA records are unlocked for MiMo, Step-5 and Muse.
pub fn require_p3c_kv_serving(
    family: &str,
    set: &KvFormatSet,
    draft: Option<&str>,
) -> Result<(), KvFormatError> {
    use KvPrecision::*;
    let mimo = family == "mimo_v2";
    let step = family == "step5";
    let muse = family == "muse_spark";
    if !(mimo || step || muse) {
        return Ok(());
    }
    // All P3-C sliding-window rings, and both selectable P3-C drafters,
    // have no i4 form.
    let draft = draft.map(str::parse::<KvPrecision>).transpose()?;
    if set.swa == Some(I4) {
        return Err(KvFormatError::Unsupported {
            cache: "SWA_KV_CACHE (windowed)",
            choice: "i4".into(),
            supported: "fp8, bf16, i8",
        });
    }
    if (mimo || muse) && draft == Some(I4) {
        return Err(KvFormatError::Unsupported {
            cache: "DRAFT_KV_CACHE (windowed)",
            choice: "i4".into(),
            supported: "fp8, bf16, i8",
        });
    }
    Ok(())
}

#[cfg(test)]
mod p3c_prep_tests {
    use super::*;

    #[test]
    fn p3c_swa_and_full_choices_are_independent_and_refuse_windowed_i4() {
        use KvPrecision::*;
        for family in ["mimo_v2", "step5", "muse_spark"] {
            for gqa in [GqaKvFormat::uniform(Bf16), GqaKvFormat::uniform(Fp8),
                GqaKvFormat::uniform(I8), GqaKvFormat { k: I8, v: I4 }, GqaKvFormat::uniform(I4)] {
                for swa in [Bf16, Fp8, I8] {
                    let set = KvFormatSet { gqa: Some(gqa), swa: Some(swa), ..Default::default() };
                    assert!(require_p3c_kv_serving(family, &set, None).is_ok(), "{family} {gqa} {swa}");
                }
            }
            let set = KvFormatSet { swa: Some(I4), ..Default::default() };
            assert!(matches!(require_p3c_kv_serving(family, &set, None),
                Err(KvFormatError::Unsupported { cache: "SWA_KV_CACHE (windowed)", supported: "fp8, bf16, i8", .. })));
        }
        for family in ["mimo_v2", "muse_spark"] {
            for draft in ["fp8", "bf16", "i8"] {
                assert!(require_p3c_kv_serving(family, &KvFormatSet::default(), Some(draft)).is_ok(), "{family} {draft}");
            }
            assert!(matches!(require_p3c_kv_serving(family, &KvFormatSet::default(), Some("i4")),
                Err(KvFormatError::Unsupported { cache: "DRAFT_KV_CACHE (windowed)", supported: "fp8, bf16, i8", .. })));
        }
    }
}

/// Validate the physical target and sliding rows selected by the native execution path.
pub fn require_p3d_row_serving(family: &str, target: GqaRowServingLayout, sliding: Option<GqaRowServingLayout>)
    -> Result<(), KvFormatError> {
    let swa = sliding.map(|layout| match layout {
        GqaRowServingLayout::Bf16 | GqaRowServingLayout::I8 => Ok(layout.format().k),
        _ => Err(KvFormatError::Unsupported { cache: "Inkling SWA", choice: layout.to_string(), supported: "bf16, i8" }),
    }).transpose()?;
    require_p3d_kv_serving(family, &KvFormatSet { gqa: Some(target.format()), swa, ..Default::default() }, None)
}

pub fn require_p3d_kv_serving(family: &str, set: &KvFormatSet, draft: Option<&str>) -> Result<(), KvFormatError> {
    use KvPrecision::*;
    let inkling = matches!(family, "inkling2" | "inkling2_mini");
    // Qwen4, dense Qwen (#412) and MiniMax (#416) resolve the unrotated BMS pages (i4m, i8:i4m);
    // their installed-program checks refuse a launch until the BMS kernels are exported.
    let bms_unrotated = matches!(family, "qwen4" | "qwen4_moe" | "qwen3_5" | "minimax_m3" | "inkling2_mini");
    if !(inkling || bms_unrotated) {
        return Ok(());
    }
    if let Some(global) = set.gqa {
        if bms_unrotated {
            GqaRowServingLayout::resolve_unrotated_bms(global)?;
        } else {
            GqaRowServingLayout::resolve(global)?;
        }
    }
    if inkling {
        if let Some(swa) = set.swa {
            if !matches!(swa, Bf16 | I8) {
                return Err(KvFormatError::Unsupported {
                    cache: "Inkling SWA", choice: swa.to_string(), supported: "bf16, i8",
                });
            }
        }
    }
    if let Some(draft) = draft {
        match family {
            "qwen4" | "qwen4_moe" => { draft.parse::<KvPrecision>()?; }
            "minimax_m3" => { GqaPlaneKvLayout::parse_float_draft(draft)?; }
            _ => { parse_single_kv::<GqaPlaneKvLayout>(draft)?; }
        }
    }
    Ok(())
}

/// GQA records as separate K and V planes, one row per token. FP8 stores each
/// row as the E4M3 codes of every KV head, then one FP32 descale per head, then
/// zero padding to 16 B. I8 stores a version-1 K1 plane with a group64 FP16 scale
/// and unsigned zero point, padded to the same alignment (`native/shared/cuda/draft_kv.cuh`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GqaPlaneKvLayout {
    Bf16,
    Fp8,
    I8,
}

impl GqaPlaneKvLayout {
    /// One K or V plane of `kv_heads` heads of `head_dim` dims.
    pub const fn plane_record_bytes(self, kv_heads: usize, head_dim: usize) -> usize {
        match self {
            Self::Bf16 => kv_heads * head_dim * 2,
            Self::Fp8 => (kv_heads * (head_dim + 4)).div_ceil(16) * 16,
            Self::I8 => DraftIntKvLayout::I8.plane(kv_heads, head_dim).record_bytes,
        }
    }

    /// Single-valued drafter option for families whose kernels serve only floating-point planes.
    pub fn parse_float_draft(value: &str) -> Result<Self, KvFormatError> {
        match value.parse::<KvPrecision>()? {
            KvPrecision::Bf16 => Ok(Self::Bf16),
            KvPrecision::Fp8 => Ok(Self::Fp8),
            _ => Err(KvFormatError::Unsupported {
                cache: "DRAFT_KV_CACHE", choice: value.into(), supported: "bf16, fp8",
            }),
        }
    }

    /// Dense Qwen's native MTP uses a combined K/V row. External dSpark uses planes.
    pub fn qwen_mtp(self) -> Result<GqaRowKvLayout, KvFormatError> {
        match self {
            Self::Bf16 => Ok(GqaRowKvLayout::Bf16),
            Self::Fp8 => Ok(GqaRowKvLayout::Fp8),
            Self::I8 => Err(KvFormatError::Unsupported {
                cache: "dense Qwen MTP drafter", choice: self.label().into(), supported: "bf16, fp8",
            }),
        }
    }

    pub const fn label(self) -> &'static str {
        match self { Self::Bf16 => "bf16", Self::Fp8 => "fp8", Self::I8 => "i8" }
    }
}

impl PhysicalKvLayout for GqaPlaneKvLayout {
    type Format = GqaKvFormat;
    const ALL: &'static [Self] = &[Self::Bf16, Self::Fp8, Self::I8];
    const CACHE: &'static str = "GQA";
    const SUPPORTED: &'static str = "bf16, fp8, i8";
    fn format(self) -> GqaKvFormat {
        match self {
            Self::Bf16 => GqaKvFormat::uniform(KvPrecision::Bf16),
            Self::Fp8 => GqaKvFormat::uniform(KvPrecision::Fp8),
            Self::I8 => GqaKvFormat::uniform(KvPrecision::I8),
        }
    }
    fn label(self) -> &'static str { GqaPlaneKvLayout::label(self) }
    fn version(self) -> u8 { match self { Self::Bf16 | Self::Fp8 => 1, Self::I8 => KV_INT_LAYOUT_VERSION as u8 } }
}
parse_layout!(GqaPlaneKvLayout, GqaKvFormat);

/// Independent physical K and V plane records supported by K3 target readers.
/// Drafter rings use the same precision for both planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GqaPlaneServingLayout {
    Bf16,
    Fp8,
    I8,
    #[serde(rename = "i8:i4")]
    I8I4,
    I4,
    /// BMS pages of K1 `i8:i4` planes, means on the V plane.
    #[serde(rename = "i8:i4m")]
    I8I4m,
    /// BMS pages of K1 `i4` planes, means on both planes.
    I4m,
    /// [`Self::I8I4m`] on RHT-128 rotated values: same bytes, own identity.
    #[serde(rename = "i8:i4mr")]
    I8I4mr,
    /// [`Self::I4m`] on RHT-128 rotated keys and values: same bytes, own identity.
    I4mr,
}

impl GqaPlaneServingLayout {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16", Self::Fp8 => "fp8", Self::I8 => "i8",
            Self::I8I4 => "i8:i4", Self::I4 => "i4",
            Self::I8I4m => "i8:i4m", Self::I4m => "i4m", Self::I8I4mr => "i8:i4mr", Self::I4mr => "i4mr",
        }
    }

    /// The BMS choice of a BMS page format; its token planes are [`Self::integer`].
    pub const fn bms_layout(self) -> Option<GqaBmsKvLayout> {
        match self {
            Self::I8I4m => Some(GqaBmsKvLayout::I8I4m),
            Self::I4m => Some(GqaBmsKvLayout::I4m),
            Self::I8I4mr => Some(GqaBmsKvLayout::I8I4mr),
            Self::I4mr => Some(GqaBmsKvLayout::I4mr),
            _ => None,
        }
    }

    /// K and V plane page bytes of `rows` tokens: `rows` plane records, plus the block headers
    /// of a BMS plane.
    pub const fn plane_page_bytes(self, heads: usize, dim: usize, rows: usize) -> [usize; 2] {
        match self.bms_layout() {
            Some(bms) => {
                let [k, v] = BmsPageLayout::gqa_planes(bms, heads, dim, rows);
                [k.stride(), v.stride()]
            }
            None => {
                let [k, v] = self.plane_record_bytes(heads, dim);
                [rows * k, rows * v]
            }
        }
    }

    pub const fn legacy(self) -> Option<GqaPlaneKvLayout> {
        match self {
            Self::Bf16 => Some(GqaPlaneKvLayout::Bf16),
            Self::Fp8 => Some(GqaPlaneKvLayout::Fp8),
            _ => None,
        }
    }

    pub const fn integer(self) -> Option<GqaPlaneIntKvLayout> {
        match self {
            Self::I8 => Some(GqaPlaneIntKvLayout::I8),
            Self::I8I4 | Self::I8I4m | Self::I8I4mr => Some(GqaPlaneIntKvLayout::I8I4),
            Self::I4 | Self::I4m | Self::I4mr => Some(GqaPlaneIntKvLayout::I4),
            Self::Bf16 | Self::Fp8 => None,
        }
    }

    /// K and V plane row widths; they need not agree. Never pad V to K.
    pub const fn plane_record_bytes(self, heads: usize, dim: usize) -> [usize; 2] {
        match self.integer() {
            Some(layout) => [layout.k_plane(heads, dim).record_bytes, layout.v_plane(heads, dim).record_bytes],
            None => match self.legacy() {
                Some(layout) => [layout.plane_record_bytes(heads, dim); 2],
                None => unreachable!(),
            },
        }
    }
}

impl From<GqaPlaneKvLayout> for GqaPlaneServingLayout {
    fn from(layout: GqaPlaneKvLayout) -> Self {
        match layout { GqaPlaneKvLayout::Bf16 => Self::Bf16, GqaPlaneKvLayout::Fp8 => Self::Fp8, GqaPlaneKvLayout::I8 => Self::I8 }
    }
}

impl PhysicalKvLayout for GqaPlaneServingLayout {
    type Format = GqaKvFormat;
    const ALL: &'static [Self] = &[Self::Bf16, Self::Fp8, Self::I8, Self::I8I4, Self::I4];
    const BMS: &'static [Self] = &[Self::I8I4m, Self::I4m, Self::I8I4mr, Self::I4mr];
    const CACHE: &'static str = "GQA planes";
    const SUPPORTED: &'static str = "bf16, fp8, i8, i8:i4, i4";
    fn format(self) -> GqaKvFormat {
        match self {
            Self::Bf16 => GqaKvFormat::uniform(KvPrecision::Bf16),
            Self::Fp8 => GqaKvFormat::uniform(KvPrecision::Fp8),
            Self::I8 => GqaKvFormat::uniform(KvPrecision::I8),
            Self::I8I4 => GqaKvFormat { k: KvPrecision::I8, v: KvPrecision::I4 },
            Self::I4 => GqaKvFormat::uniform(KvPrecision::I4),
            Self::I8I4m => GqaKvFormat { k: KvPrecision::I8, v: KvPrecision::I4m },
            Self::I4m => GqaKvFormat::uniform(KvPrecision::I4m),
            Self::I8I4mr => GqaKvFormat { k: KvPrecision::I8, v: KvPrecision::I4mr },
            Self::I4mr => GqaKvFormat::uniform(KvPrecision::I4mr),
        }
    }
    fn label(self) -> &'static str { GqaPlaneServingLayout::label(self) }
    fn version(self) -> u8 {
        if self.bms_layout().is_some() { KV_BMS_PAGE_VERSION as u8 }
        else if self.integer().is_some() { KV_INT_LAYOUT_VERSION as u8 } else { 1 }
    }
    fn bms(self) -> bool { self.bms_layout().is_some() }
}
parse_layout!(GqaPlaneServingLayout, GqaKvFormat);


/// Identically sized key/value planes retained in a windowed GQA drafter ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowedPlaneKvLayout { Bf16, Fp8, I8 }

impl WindowedPlaneKvLayout {
    pub const fn planes(self) -> GqaPlaneServingLayout {
        match self {
            Self::Bf16 => GqaPlaneServingLayout::Bf16,
            Self::Fp8 => GqaPlaneServingLayout::Fp8,
            Self::I8 => GqaPlaneServingLayout::I8,
        }
    }

    pub const fn plane_record_bytes(self, heads: usize, dim: usize) -> usize {
        self.planes().plane_record_bytes(heads, dim)[0]
    }

    pub const fn label(self) -> &'static str { self.planes().label() }
}

impl From<GqaPlaneKvLayout> for WindowedPlaneKvLayout {
    fn from(format: GqaPlaneKvLayout) -> Self {
        match format { GqaPlaneKvLayout::Bf16 => Self::Bf16, GqaPlaneKvLayout::Fp8 => Self::Fp8, GqaPlaneKvLayout::I8 => Self::I8 }
    }
}

impl std::str::FromStr for WindowedPlaneKvLayout {
    type Err = KvFormatError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.parse::<KvPrecision>()? {
            KvPrecision::Bf16 => Ok(Self::Bf16),
            KvPrecision::Fp8 => Ok(Self::Fp8),
            KvPrecision::I8 => Ok(Self::I8),
            KvPrecision::I4 | KvPrecision::I4m | KvPrecision::I4mr => Err(KvFormatError::Unsupported { cache: "drafter planes (windowed)",
                choice: value.to_owned(), supported: "bf16, fp8, i8" }),
        }
    }
}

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
    fn version(self) -> u8 { match self { Self::Bf16 | Self::Fp8 => 1 } }
}
parse_layout!(GqaRowKvLayout, GqaKvFormat);

/// A physical K|V row in the existing BF16/FP8 ABI or the K1 integer ABI.
/// Native target row records on families with the K3 producer/reader ABI.
/// Legacy-only families still take `GqaRowKvLayout`, so a parsed integer
/// request cannot accidentally select their BF16/FP8 paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GqaRowServingLayout {
    Bf16,
    Fp8,
    I8,
    #[serde(rename = "i8:i4")]
    I8I4,
    I4,
    /// BMS pages of K1 `i8:i4` rows, means on the values.
    #[serde(rename = "i8:i4m")]
    I8I4m,
    /// BMS pages of K1 `i4` rows, means on keys and values.
    I4m,
    /// [`Self::I8I4m`] on RHT-128 rotated values: same bytes, own identity.
    #[serde(rename = "i8:i4mr")]
    I8I4mr,
    /// [`Self::I4m`] on RHT-128 rotated keys and values: same bytes, own identity.
    I4mr,
}

impl GqaRowServingLayout {
    /// Canonical launch spelling (before conversion to a symbol-safe tag).
    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16", Self::Fp8 => "fp8", Self::I8 => "i8",
            Self::I8I4 => "i8:i4", Self::I4 => "i4",
            Self::I8I4m => "i8:i4m", Self::I4m => "i4m", Self::I8I4mr => "i8:i4mr", Self::I4mr => "i4mr",
        }
    }

    pub const fn program_tag(self) -> &'static str {
        match (self.bms_layout(), self.integer()) {
            (Some(bms), _) => bms.program_tag(),
            (None, Some(layout)) => layout.program_tag(),
            (None, None) => self.label(),
        }
    }

    pub const fn legacy(self) -> Option<GqaRowKvLayout> {
        match self {
            Self::Bf16 => Some(GqaRowKvLayout::Bf16),
            Self::Fp8 => Some(GqaRowKvLayout::Fp8),
            Self::I8 | Self::I8I4 | Self::I4 | Self::I8I4m | Self::I4m | Self::I8I4mr | Self::I4mr => None,
        }
    }

    /// The token records; BMS pages store the unchanged K1 records ([`Self::bms_layout`]).
    pub const fn integer(self) -> Option<GqaRowIntKvLayout> {
        match self {
            Self::Bf16 | Self::Fp8 => None,
            Self::I8 => Some(GqaRowIntKvLayout::I8),
            Self::I8I4 | Self::I8I4m | Self::I8I4mr => Some(GqaRowIntKvLayout::I8I4),
            Self::I4 | Self::I4m | Self::I4mr => Some(GqaRowIntKvLayout::I4),
        }
    }

    /// The BMS choice of a BMS page format.
    pub const fn bms_layout(self) -> Option<GqaBmsKvLayout> {
        match self {
            Self::I8I4m => Some(GqaBmsKvLayout::I8I4m),
            Self::I4m => Some(GqaBmsKvLayout::I4m),
            Self::I8I4mr => Some(GqaBmsKvLayout::I8I4mr),
            Self::I4mr => Some(GqaBmsKvLayout::I4mr),
            _ => None,
        }
    }

    /// Bytes of one page of `rows` tokens: `rows` records, plus the block headers of a BMS page.
    pub const fn page_bytes(self, kv_heads: usize, head_dim: usize, rows: usize) -> usize {
        match self.bms_layout() {
            Some(bms) => BmsPageLayout::gqa_rows(bms, kv_heads, head_dim, head_dim, rows).stride(),
            None => rows * self.record_bytes(kv_heads, head_dim),
        }
    }

    pub const fn record_bytes(self, kv_heads: usize, head_dim: usize) -> usize {
        match self.integer() {
            Some(layout) => layout.record_bytes(kv_heads, head_dim, head_dim),
            None => match self.legacy() {
                Some(layout) => layout.record_bytes(kv_heads, head_dim),
                None => unreachable!(),
            },
        }
    }

    pub const fn program_suffix(self) -> &'static str {
        match (self.bms_layout(), self.integer()) {
            (Some(bms), _) => bms.program_suffix(),
            (None, Some(layout)) => layout.program_suffix(),
            (None, None) => match self.legacy() {
                Some(layout) => layout.program_suffix(),
                None => unreachable!(),
            },
        }
    }

    /// Resolve `format` including the unrotated BMS page formats (`i4m`, `i8:i4m`) for families
    /// wired for unrotated Option (a) GQA BMS (Qwen4, dense Qwen), while continuing to refuse
    /// rotated BMS (`i4mr`, `i8:i4mr`) fail-closed until rotated kernels land.
    pub fn resolve_unrotated_bms(format: GqaKvFormat) -> Result<Self, KvFormatError> {
        let layout = Self::resolve_with_bms(format)?;
        if layout.bms_layout().is_some_and(GqaBmsKvLayout::rotated) {
            return Err(KvFormatError::NeedsBmsRollout { cache: Self::CACHE, choice: format.to_string() });
        }
        Ok(layout)
    }

    /// Parse a launch value accepting [`Self::ALL`] plus unrotated BMS (`i4m`, `i8:i4m`).
    pub fn parse_unrotated_bms(value: &str) -> Result<Self, KvFormatError> {
        Self::resolve_unrotated_bms(value.parse::<GqaKvFormat>()?)
    }
}

impl From<GqaRowKvLayout> for GqaRowServingLayout {
    fn from(layout: GqaRowKvLayout) -> Self {
        match layout { GqaRowKvLayout::Bf16 => Self::Bf16, GqaRowKvLayout::Fp8 => Self::Fp8 }
    }
}

impl PhysicalKvLayout for GqaRowServingLayout {
    type Format = GqaKvFormat;
    const ALL: &'static [Self] = &[Self::Bf16, Self::Fp8, Self::I8, Self::I8I4, Self::I4];
    const BMS: &'static [Self] = &[Self::I8I4m, Self::I4m, Self::I8I4mr, Self::I4mr];
    const CACHE: &'static str = "GQA";
    const SUPPORTED: &'static str = "bf16, fp8, i8, i8:i4, i4";
    fn format(self) -> GqaKvFormat {
        match self {
            Self::Bf16 => GqaKvFormat::uniform(KvPrecision::Bf16),
            Self::Fp8 => GqaKvFormat::uniform(KvPrecision::Fp8),
            Self::I8 => GqaKvFormat::uniform(KvPrecision::I8),
            Self::I8I4 => GqaKvFormat { k: KvPrecision::I8, v: KvPrecision::I4 },
            Self::I4 => GqaKvFormat::uniform(KvPrecision::I4),
            Self::I8I4m => GqaKvFormat { k: KvPrecision::I8, v: KvPrecision::I4m },
            Self::I4m => GqaKvFormat::uniform(KvPrecision::I4m),
            Self::I8I4mr => GqaKvFormat { k: KvPrecision::I8, v: KvPrecision::I4mr },
            Self::I4mr => GqaKvFormat::uniform(KvPrecision::I4mr),
        }
    }
    fn label(self) -> &'static str { GqaRowServingLayout::label(self) }
    fn version(self) -> u8 {
        match (self.bms_layout(), self.integer()) {
            (Some(_), _) => KV_BMS_PAGE_VERSION as u8,
            (None, Some(_)) => KV_INT_LAYOUT_VERSION as u8,
            (None, None) => 1,
        }
    }
    fn bms(self) -> bool { self.bms_layout().is_some() }
}
parse_layout!(GqaRowServingLayout, GqaKvFormat);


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
    fn version(self) -> u8 { match self { Self::Fp8 => 1 } }
}
parse_layout!(GqaPagePlaneKvLayout, GqaKvFormat);

/// MiMo's GQA records (sparkinfer `_mimo_kernels`): keys then values of every
/// KV head (unequal key and value dims), then for the quantized layouts one
/// FP32 scale per [`Self::scale_group`] dims of each head's key and value, the
/// record padded to 16 B (version 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MimoKvLayout {
    Bf16,
    /// Signed s8 with scales `amax / 127` per 32 dims (`kv8="s8"`); launch value `i8`.
    I8,
    /// E4M3 with FP32 scales per 64 dims.
    Fp8,
}

impl MimoKvLayout {
    /// Dims of a key or value sharing one FP32 scale (0 for BF16).
    pub const fn scale_group(self) -> usize {
        match self { Self::Bf16 => 0, Self::I8 => 32, Self::Fp8 => 64 }
    }

    /// One token's record of `kv_heads` heads with `k_dim` key and `v_dim` value dims.
    pub const fn record_bytes(self, kv_heads: usize, k_dim: usize, v_dim: usize) -> usize {
        let elems = kv_heads * (k_dim + v_dim);
        match self {
            Self::Bf16 => elems * 2,
            Self::I8 | Self::Fp8 => (elems + 4 * elems / self.scale_group()).div_ceil(16) * 16,
        }
    }

    /// Program-name tag of the attention programs over these records (`full_producer{tag}_m64`).
    pub const fn program_tag(self) -> &'static str {
        match self { Self::Bf16 => "", Self::I8 => "_kvint8", Self::Fp8 => "_kvfp8" }
    }

    pub const fn label(self) -> &'static str {
        match self { Self::Bf16 => "bf16", Self::I8 => "i8", Self::Fp8 => "fp8" }
    }
}

impl PhysicalKvLayout for MimoKvLayout {
    type Format = GqaKvFormat;
    const ALL: &'static [Self] = &[Self::Bf16, Self::I8, Self::Fp8];
    const CACHE: &'static str = "MiMo GQA";
    const SUPPORTED: &'static str = "bf16, i8, fp8";
    fn format(self) -> GqaKvFormat {
        match self {
            Self::Bf16 => GqaKvFormat::uniform(KvPrecision::Bf16),
            Self::I8 => GqaKvFormat::uniform(KvPrecision::I8),
            Self::Fp8 => GqaKvFormat::uniform(KvPrecision::Fp8),
        }
    }
    fn label(self) -> &'static str { MimoKvLayout::label(self) }
    fn version(self) -> u8 { match self { Self::Bf16 | Self::I8 | Self::Fp8 => 1 } }
    /// `i8` was launched as `int8` when this layout's identity was fixed; its bytes are unchanged.
    fn identity_name(self) -> &'static str {
        match self { Self::Bf16 => "bf16", Self::I8 => "int8", Self::Fp8 => "fp8" }
    }
}
parse_layout!(MimoKvLayout, GqaKvFormat);

/// MiMo's K3 native integer rows are not its existing signed per-32 rows.
/// Keep this physical selector separate from the shipping launch parser so
/// the bare launch value `i8` still means the original byte ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MimoServingKvLayout {
    Legacy(MimoKvLayout),
    Integer(super::GqaRowIntKvLayout),
    /// Design B BMS pages of K1 rows (RFC #402): `i4m`, `i8:i4m` and `i8:i4mr`, each page's
    /// block-mean headers after its records ([`BmsPageLayout::gqa_rows`] over the unequal key
    /// and value dims). Full attention only; `i4mr` has no MiMo layout ([`Self::full`]).
    Bms(GqaBmsKvLayout),
}

impl From<MimoKvLayout> for MimoServingKvLayout {
    fn from(value: MimoKvLayout) -> Self { Self::Legacy(value) }
}

impl MimoServingKvLayout {
    /// Resolve the public full-attention selector. Uniform i8 retains the signed
    /// record of existing launches and prefix caches, including its i8:i8 alias.
    pub fn full(format: GqaKvFormat) -> Result<Self, KvFormatError> {
        use super::GqaRowIntKvLayout;
        use KvPrecision::*;
        match (format.k, format.v) {
            (I8, I4) => Ok(Self::Integer(GqaRowIntKvLayout::I8I4)),
            (I4, I4) => Ok(Self::Integer(GqaRowIntKvLayout::I4)),
            (I8, I4m) => Ok(Self::Bms(GqaBmsKvLayout::I8I4m)),
            (I4m, I4m) => Ok(Self::Bms(GqaBmsKvLayout::I4m)),
            (I8, I4mr) => Ok(Self::Bms(GqaBmsKvLayout::I8I4mr)),
            // RHT-128 rotates whole 128-dim blocks: the 128-dim values of `i8:i4mr` fit, the
            // 192-dim keys of `i4mr` do not.
            (I4mr, I4mr) => Err(KvFormatError::Unsupported { cache: "MiMo GQA", choice: format.to_string(),
                supported: "i8, bf16, fp8, i8:i4, i4, i4m, i8:i4m, i8:i4mr (i4mr would rotate the 192-dim keys, \
                    which the 128-point RHT does not divide)" }),
            (Bf16, Bf16) | (Fp8, Fp8) | (I8, I8) => MimoKvLayout::resolve(format).map(Self::Legacy),
            _ => Err(KvFormatError::Unsupported { cache: "MiMo GQA", choice: format.to_string(),
                supported: "i8, bf16, fp8, i8:i4, i4, i4m, i8:i4m, i8:i4mr" }),
        }
    }

    /// Public full-attention selector: admits unrotated BMS (`i4m`, `i8:i4m`) and legacy/K1
    /// formats, refuses `i8:i4mr` with [`KvFormatError::NeedsBmsRollout`] until physical
    /// qualification clears, and keeps `i4mr` permanently [`KvFormatError::Unsupported`].
    pub fn full_unrotated_bms(format: GqaKvFormat) -> Result<Self, KvFormatError> {
        let layout = Self::full(format)?;
        if let Self::Bms(bms) = layout {
            if bms.rotated() {
                return Err(KvFormatError::NeedsBmsRollout {
                    cache: "MiMo GQA",
                    choice: bms.label().into(),
                });
            }
        }
        Ok(layout)
    }

    /// The BMS choice of a BMS page format.
    pub const fn bms_layout(self) -> Option<GqaBmsKvLayout> {
        match self { Self::Bms(layout) => Some(layout), Self::Legacy(_) | Self::Integer(_) => None }
    }

    /// Bytes of one page of `rows` tokens: `rows` records, plus a BMS page's block headers.
    pub const fn page_bytes(self, heads: usize, k_dim: usize, v_dim: usize, rows: usize) -> usize {
        match self {
            Self::Bms(layout) => BmsPageLayout::gqa_rows(layout, heads, k_dim, v_dim, rows).stride(),
            Self::Legacy(_) | Self::Integer(_) => rows * self.record_bytes(heads, k_dim, v_dim),
        }
    }

    pub const fn legacy(self) -> Option<MimoKvLayout> {
        match self { Self::Legacy(layout) => Some(layout), Self::Integer(_) | Self::Bms(_) => None }
    }

    /// One token's record; a BMS page stores the unchanged K1 rows ([`Self::page_bytes`]).
    pub const fn record_bytes(self, heads: usize, k_dim: usize, v_dim: usize) -> usize {
        match self {
            Self::Legacy(layout) => layout.record_bytes(heads, k_dim, v_dim),
            Self::Integer(layout) => layout.record_bytes(heads, k_dim, v_dim),
            Self::Bms(layout) => layout.token_rows().record_bytes(heads, k_dim, v_dim),
        }
    }

    pub const fn program_tag(self) -> &'static str {
        match self {
            Self::Legacy(layout) => layout.program_tag(),
            Self::Integer(layout) => layout.program_suffix(),
            Self::Bms(layout) => layout.program_suffix(),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Legacy(layout) => layout.label(),
            Self::Integer(layout) => layout.label(),
            Self::Bms(layout) => layout.label(),
        }
    }

    /// The pinned native export spells the signed legacy format `int8`.
    pub const fn manifest_label(self) -> &'static str {
        match self {
            Self::Legacy(MimoKvLayout::I8) => "int8",
            Self::Legacy(layout) => layout.label(),
            Self::Integer(layout) => layout.label(),
            Self::Bms(layout) => layout.label(),
        }
    }

    /// Full prefill widens ONLY legacy signed-int8 / FP8 records once.
    /// Native K3 integer kernels use direct reads; sending `kv_wide` to
    /// them would shift both the pointer list and the third scalar.
    pub const fn full_prefill_wide(self) -> bool {
        matches!(self, Self::Legacy(MimoKvLayout::I8 | MimoKvLayout::Fp8))
    }

    /// Sliding rings hold no `i4` component, and no BMS page (RFC C2).
    pub const fn allowed_in_sliding(self) -> bool {
        !matches!(self, Self::Integer(super::GqaRowIntKvLayout::I4 | super::GqaRowIntKvLayout::I8I4) | Self::Bms(_))
    }
}

/// One 512-dim KV head per committed row. FP8 is the shipped E4M3/E8M0
/// K32 record; BF16 is a native 512-word record, capability gated by the
/// family. V41 serving retains its original FP8 ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DsparkRingKvLayout {
    Fp8,
    Bf16,
}

/// Dims of one dSpark ring row.
pub const DSPARK_RING_DIMS: usize = 512;
/// Dims sharing one E8M0 scale in [`DsparkRingKvLayout::Fp8`].
pub const DSPARK_RING_SCALE_GROUP: usize = 32;

impl DsparkRingKvLayout {
    pub const ROWS: usize = 128;
    pub const STAGES: usize = 3;
    pub const CURSOR_BYTES: usize = 16;

    /// Stable physical record ID, not a precision ordinal.
    pub const fn record_id(self) -> u8 {
        match self { Self::Fp8 => 1, Self::Bf16 => 3 }
    }
    pub const fn record_bytes(self) -> usize {
        match self {
            Self::Fp8 => DSPARK_RING_DIMS + DSPARK_RING_DIMS / DSPARK_RING_SCALE_GROUP,
            Self::Bf16 => DSPARK_RING_DIMS * 2,
        }
    }
    pub const fn slot_bytes(self) -> usize { Self::ROWS * self.record_bytes() }
    pub fn stage_bytes(self, slots: usize) -> Option<usize> {
        if !(1..=crate::V41_MAX_REQUESTS).contains(&slots) { return None; }
        self.slot_bytes().checked_mul(slots)
    }
    pub fn rank_ring_bytes(self, stages: usize, slots: usize) -> Option<usize> {
        match stages {
            0 => Some(0),
            Self::STAGES => self.stage_bytes(slots)?.checked_mul(stages),
            _ => None,
        }
    }
    pub fn slot_span(self, slot: usize, capacity: usize) -> Option<std::ops::Range<usize>> {
        let extent = self.stage_bytes(capacity)?;
        let start = self.slot_bytes().checked_mul(slot)?;
        let end = start.checked_add(self.slot_bytes())?;
        (end <= extent).then_some(start..end)
    }
    pub fn mark_bytes(self, stages: usize) -> Option<usize> {
        if stages == 0 { return Some(0); }
        self.rank_ring_bytes(stages, 1)?.checked_add(Self::CURSOR_BYTES)
    }
    pub const fn label(self) -> &'static str {
        match self { Self::Fp8 => "fp8", Self::Bf16 => "bf16" }
    }
}

impl PhysicalKvLayout for DsparkRingKvLayout {
    type Format = KvPrecision;
    const ALL: &'static [Self] = &[Self::Fp8, Self::Bf16];
    const CACHE: &'static str = "dSpark ring";
    const SUPPORTED: &'static str = "fp8,bf16";
    fn format(self) -> KvPrecision {
        match self { Self::Fp8 => KvPrecision::Fp8, Self::Bf16 => KvPrecision::Bf16 }
    }
    fn label(self) -> &'static str { DsparkRingKvLayout::label(self) }
    fn version(self) -> u8 { 1 }
}
parse_layout!(DsparkRingKvLayout, KvPrecision);

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trips<L: PhysicalKvLayout + PartialEq + std::fmt::Debug + std::str::FromStr<Err = KvFormatError>>() {
        for &layout in L::ALL { assert!(!layout.bms()); }
        for &layout in L::BMS { assert!(layout.bms()); }
        for &layout in L::ALL.iter().chain(L::BMS) {
            assert_eq!(L::resolve_with_bms(layout.format()), Ok(layout));
            if layout.bms() {
                // A BMS page format resolves to its layout and is refused until a family serves it.
                let refused = KvFormatError::NeedsBmsRollout { cache: L::CACHE, choice: layout.format().to_string() };
                assert_eq!(L::resolve(layout.format()), Err(refused.clone()));
                assert_eq!(layout.label().parse::<L>(), Err(refused));
            } else {
                assert_eq!(L::resolve(layout.format()), Ok(layout));
                assert_eq!(layout.label().parse::<L>(), Ok(layout));
            }
        }
    }

    #[test]
    fn every_layout_round_trips_its_launch_value() {
        round_trips::<MlaKvLayout>();
        round_trips::<GqaPlaneKvLayout>();
        round_trips::<GqaPlaneServingLayout>();
        round_trips::<GqaRowKvLayout>();
        round_trips::<GqaRowServingLayout>();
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
    fn integer_mla_records_are_the_k1_records_per_layer() {
        use MlaKvLayout::*;
        // K1 / K4 ABI table (sparkinfer validation/kv_formats/k4-layout-abi.md): RoPE and NoPE layers.
        for (layout, rope, nope, launch, identity, tag) in [(I8, 672, 544, "i8", "i8:bf16", "i8"),
            (I8RopeI8, 608, 544, "i8:i8", "i8:i8", "i8_i8"), (I4, 416, 288, "i4", "i4:bf16", "i4"),
            (I4RopeI8, 352, 288, "i4:i8", "i4:i8", "i4_i8")] {
            assert_eq!((layout.record_bytes(), layout.nope_record_bytes()), (rope, nope), "{launch}");
            assert_eq!(layout.int().unwrap().record_bytes(), rope);
            assert_eq!(layout.int_for(0).unwrap().record_bytes(), nope);
            // U0's launch spelling is bare for a BF16 RoPE key; the identity keeps K1's format string.
            assert_eq!((PhysicalKvLayout::label(layout), layout.identity_name(), layout.version()), (launch, identity, 1));
            assert_eq!(layout.to_string(), launch);
            assert_eq!(layout.program_tag(), tag);
            assert_eq!(layout.program_suffix(), format!("_{tag}"));
            assert_eq!(layout.fp8_base_program_suffix(true), format!("_kv{tag}"));
            assert_eq!(layout.fp8_base_program_suffix(false), format!("_kv{}", &tag[..2]));
            assert_eq!(layout.kernel_kv_cache(true), identity);
            assert_eq!(layout.kernel_kv_cache(false), &launch[..2]);
            assert_eq!(launch.parse::<MlaKvLayout>(), Ok(layout));
            assert_eq!(identity.parse::<MlaKvLayout>(), Ok(layout));
        }
        assert_eq!((Fp8.fp8_base_program_suffix(true), Bf16.fp8_base_program_suffix(false)), ("", "_kvbf16"));
        assert_eq!((Fp8.kernel_kv_cache(true), Bf16.kernel_kv_cache(false)), ("fp8", "bf16"));
        assert_eq!((Bf16.program_tag(), Fp8.program_tag()), ("bf16", "fp8"));
        // No integer record exists for fp8/bf16 latents with an i8 RoPE key.
        for value in ["fp8:i8", "bf16:i8", "i8:i4", "i4:i4", "i8:fp8"] {
            assert!(matches!(value.parse::<MlaKvLayout>(), Err(KvFormatError::Unsupported { cache: "MLA", .. })), "{value}");
        }
    }

    #[test]
    fn k2_records_are_refused_until_the_kernels_land() {
        for &layout in MlaKvLayout::ALL {
            assert_eq!(layout.glm_with("glm5", true), Ok(layout));
            let today = layout.glm_with("glm5", false);
            if layout == MlaKvLayout::Fp8 { assert_eq!(today, Ok(layout)); continue; }
            let error = today.unwrap_err();
            assert!(matches!(&error, KvFormatError::NeedsK2Kernels { choice, .. } if choice == layout.label()), "{error}");
            assert!(error.to_string().contains("needs the K2 kernels"), "{error}");
            assert!(error.to_string().contains("glm5 stores fp8"), "{error}");
        }
        assert_eq!(MlaKvLayout::Fp8.glm("glm5"), Ok(MlaKvLayout::Fp8));
        assert_eq!(MlaKvLayout::I8.glm("glm5").is_ok(), K2_MLA_KV_SERVING);
        // ML4's drafter: FP8 always, BF16 and i8 with the switch, and never i4.
        for (named, record) in [(None, MlaKvLayout::Fp8), (Some(KvPrecision::Fp8), MlaKvLayout::Fp8),
            (Some(KvPrecision::Bf16), MlaKvLayout::Bf16), (Some(KvPrecision::I8), MlaKvLayout::I8)] {
            assert_eq!(MlaKvLayout::ml4_draft_with(named, true), Ok(record));
            let off = MlaKvLayout::ml4_draft_with(named, false);
            if record == MlaKvLayout::Fp8 { assert_eq!(off, Ok(record)); continue; }
            let error = off.unwrap_err().to_string();
            assert_eq!(error, format!("Mistral Large 4 mtp_dspark drafter {record} KV isn't available yet: \
                this build serves only fp8"));
        }
        for on in [false, true] {
            assert!(MlaKvLayout::ml4_draft_with(Some(KvPrecision::I4), on).unwrap_err().to_string().contains("windowed drafter"));
        }
        assert_eq!(MlaKvLayout::ml4_draft(Some(KvPrecision::Bf16)).is_ok(), K2_MLA_KV_SERVING);
        // GLM Flash reads only its own switch, and never takes a RoPE component.
        assert_eq!(MlaKvLayout::Fp8.glm_flash(), Ok(MlaKvLayout::Fp8));
        for layout in [MlaKvLayout::Bf16, MlaKvLayout::I8, MlaKvLayout::I4] {
            assert_eq!(layout.glm_flash(), layout.glm_with("glm5_flash", GLM_FLASH_K2_MLA_KV_SERVING), "{layout:?}");
        }
        for layout in [MlaKvLayout::I8RopeI8, MlaKvLayout::I4RopeI8] {
            assert!(matches!(layout.glm_flash(), Err(KvFormatError::NoRope(..))), "{layout:?}");
        }
        // Kimi and Hy4 serve BF16/FP8 today; their integer records wait for their own lane.
        for (family, serving) in [("kimi_k3", KIMI_K2_MLA_KV_SERVING), ("hy4", HY4_K2_MLA_KV_SERVING),
            ("hy4_flash", HY4_FLASH_K2_MLA_KV_SERVING)] {
            for &layout in MlaKvLayout::ALL {
                assert_eq!(layout.k2_int_with(family, true), Ok(layout));
                let today = layout.k2_int_with(family, false);
                if layout.int().is_none() { assert_eq!(today, Ok(layout)); continue; }
                let error = today.unwrap_err().to_string();
                assert!(error.contains("needs the K2 kernels") && error.contains(&format!("{family} stores bf16 or fp8")), "{error}");
                assert_eq!(layout.k2_int_with(family, serving).is_ok(), serving);
            }
        }
        assert_eq!(MlaKvLayout::I4.kimi("kimi_k3").is_ok(), KIMI_K2_MLA_KV_SERVING);
        assert_eq!(MlaKvLayout::Bf16.kimi("kimi_k3"), Ok(MlaKvLayout::Bf16));
        // Each Hy4 family reads only its own switch, and serve's parser reads the same one as the planner.
        for &layout in MlaKvLayout::ALL {
            assert_eq!(layout.hy4().is_ok(), layout.int().is_none() || HY4_K2_MLA_KV_SERVING, "{layout:?}");
            assert_eq!(layout.hy4_flash().is_ok(), layout.int().is_none() || HY4_FLASH_K2_MLA_KV_SERVING, "{layout:?}");
            assert_eq!(MlaKvLayout::parse_hy4(layout.label()), layout.hy4(), "{layout:?}");
        }
        for value in ["int8", "fp8:i8", "i8:i4", ""] { assert!(MlaKvLayout::parse_hy4(value).is_err(), "{value:?}"); }
        // Float-only consumers keep the pre-K2 refusal for integer records.
        for value in ["bf16", "fp8"] { assert!(MlaKvLayout::parse_float(value).is_ok(), "{value}"); }
        for value in ["i8", "i8:i8", "i4", "i4:i8"] {
            assert!(matches!(MlaKvLayout::parse_float(value),
                Err(KvFormatError::Unsupported { cache: "MLA", supported: "bf16, fp8", .. })), "{value}");
        }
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
        assert_eq!(GqaPlaneKvLayout::I8.plane_record_bytes(8, 128), 1072);
        assert_eq!(GqaPlaneKvLayout::I8.plane_record_bytes(2, 128), 272);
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
        for (precision, label) in [(KvPrecision::Bf16, "bf16"), (KvPrecision::Fp8, "fp8"), (KvPrecision::I8, "i8"),
            (KvPrecision::I4, "i4"), (KvPrecision::I4m, "i4m")] {
            json(precision, label);
        }
        json(MlaKvLayout::Bf16, "bf16");
        json(MlaKvLayout::Fp8, "fp8");
        json(GqaPlaneKvLayout::Bf16, "bf16");
        json(GqaPlaneKvLayout::Fp8, "fp8");
        json(GqaPlaneKvLayout::I8, "i8");
        json(GqaRowKvLayout::Bf16, "bf16");
        json(GqaRowKvLayout::Fp8, "fp8");
        json(GqaPagePlaneKvLayout::Fp8, "fp8");
        json(MimoKvLayout::Bf16, "bf16");
        json(MimoKvLayout::I8, "i8");
        json(MimoKvLayout::Fp8, "fp8");
        for &layout in MlaKvLayout::ALL { json(layout, layout.label()); }
        assert!(serde_json::from_str::<KvPrecision>("\"int8\"").is_err());
    }

    #[test]
    fn mimo_native_int8_does_not_alias_legacy_signed_int8_or_shadow_prefill() {
        use MimoServingKvLayout::{Legacy, Integer};
        use super::super::GqaRowIntKvLayout::{I8, I8I4, I4};
        let legacy = Legacy(MimoKvLayout::I8);
        let native = Integer(I8);
        assert_eq!(legacy.program_tag(), "_kvint8");
        assert_eq!(native.program_tag(), "_kv_i8");
        assert_eq!(legacy.manifest_label(), "int8");
        assert_eq!(native.manifest_label(), "i8");
        assert_eq!(legacy.record_bytes(4, 192, 128), 1440);
        assert_ne!(legacy.record_bytes(4, 192, 128), native.record_bytes(4, 192, 128));
        assert_eq!(native.record_bytes(4, 192, 128), I8.record_bytes(4, 192, 128));
        assert!(legacy.full_prefill_wide());
        for layout in [Integer(I8), Integer(I8I4), Integer(I4)] {
            assert!(!layout.full_prefill_wide());
            assert_eq!(layout.allowed_in_sliding(), layout == native);
        }
        assert!(Legacy(MimoKvLayout::Fp8).full_prefill_wide());
        assert!(!Legacy(MimoKvLayout::Bf16).full_prefill_wide());
        assert_eq!("i8".parse::<MimoKvLayout>().unwrap(), MimoKvLayout::I8);
    }

    #[test]
    fn mimo_full_attention_serves_bms_pages_except_rotated_192_dim_keys() {
        use MimoServingKvLayout::{Bms, Integer, Legacy};
        let full = |value: &str| KvFormatSet { gqa: Some(value.parse().unwrap()), ..Default::default() }
            .mimo_full(MimoKvLayout::I8.into());
        for (value, layout) in [("i4m", GqaBmsKvLayout::I4m), ("i4m:i4m", GqaBmsKvLayout::I4m),
            ("i8:i4m", GqaBmsKvLayout::I8I4m), ("i8:i4mr", GqaBmsKvLayout::I8I4mr)] {
            let served = full(value).unwrap();
            assert_eq!((served, served.bms_layout()), (Bms(layout), Some(layout)), "{value}");
            assert_eq!((served.label(), served.manifest_label(), served.program_tag()),
                (layout.label(), layout.label(), layout.program_suffix()));
            assert!(!served.allowed_in_sliding() && !served.full_prefill_wide() && served.legacy().is_none());
        }
        // RFC #402 section 2: MiMo 4 x (K192 / V128) `i4m` rows are 704 B, pages 47,744 B (746 B/token).
        assert_eq!(Bms(GqaBmsKvLayout::I4m).record_bytes(4, 192, 128), 704);
        assert_eq!(Bms(GqaBmsKvLayout::I4m).page_bytes(4, 192, 128, 64), 47_744);
        assert_eq!(Bms(GqaBmsKvLayout::I8I4mr).page_bytes(2, 192, 128, 64),
            Bms(GqaBmsKvLayout::I8I4m).page_bytes(2, 192, 128, 64));
        // Every other record's page is its records, as before.
        for layout in [Legacy(MimoKvLayout::I8), Legacy(MimoKvLayout::Bf16), Integer(super::super::GqaRowIntKvLayout::I4)] {
            assert_eq!(layout.page_bytes(4, 192, 128, 64), 64 * layout.record_bytes(4, 192, 128));
            assert_eq!(layout.bms_layout(), None);
        }
        // `i4mr` would rotate the 192-dim keys: refused, typed, naming why.
        let refused = full("i4mr").unwrap_err();
        assert!(matches!(&refused, KvFormatError::Unsupported { cache: "MiMo GQA", choice, .. } if choice == "i4mr"));
        assert!(refused.to_string().contains("192-dim keys"), "{refused}");
        // Public unrotated-BMS resolver keeps `i8:i4mr` gated behind rollout while keeping `i4mr` permanently unsupported.
        let full_public = |value: &str| KvFormatSet { gqa: Some(value.parse().unwrap()), ..Default::default() }
            .mimo_full_unrotated_bms(MimoKvLayout::I8.into());
        for (value, layout) in [("i4m", GqaBmsKvLayout::I4m), ("i8:i4m", GqaBmsKvLayout::I8I4m)] {
            assert_eq!(full_public(value), Ok(Bms(layout)), "{value}");
        }
        assert_eq!(
            full_public("i8:i4mr"),
            Err(KvFormatError::NeedsBmsRollout { cache: "MiMo GQA", choice: "i8:i4mr".into() })
        );
        assert!(matches!(
            full_public("i4mr"),
            Err(KvFormatError::Unsupported { cache: "MiMo GQA", choice, .. }) if choice == "i4mr"
        ));
        // Sliding rings never take a BMS page: `SWA_KV_CACHE` does not even parse one.
        for value in ["i4m", "i4mr"] {
            assert!(value.parse::<KvPrecision>().is_err() && parse_single_kv::<MimoKvLayout>(value).is_err(), "{value}");
        }
        assert!(KvFormatSet { swa: Some(KvPrecision::I4m), ..Default::default() }.mimo_swa(MimoKvLayout::I8).is_err());
    }

    #[test]
    fn mimo_records_keep_grouped_scales() {
        // MiMo V2.6 Pro sliding attention: 8 KV heads, 192 key + 128 value dims.
        assert_eq!(MimoKvLayout::Bf16.record_bytes(8, 192, 128), 5120);
        assert_eq!(MimoKvLayout::I8.record_bytes(8, 192, 128), 2880);
        assert_eq!(MimoKvLayout::Fp8.record_bytes(8, 192, 128), 2720);
        // Program names are export identities, not launch spellings: `i8` keeps `_kvint8`.
        assert_eq!(MimoKvLayout::ALL.iter().map(|l| l.program_tag()).collect::<Vec<_>>(), ["", "_kvint8", "_kvfp8"]);
        assert_eq!("i8".parse::<MimoKvLayout>(), Ok(MimoKvLayout::I8));
        assert_eq!("i8:i8".parse::<MimoKvLayout>(), Ok(MimoKvLayout::I8));
        assert!(matches!("int8".parse::<MimoKvLayout>(), Err(KvFormatError::Unknown(_))));
        // The launch spelling changed; the prefix identity of the same bytes did not.
        assert_eq!((PhysicalKvLayout::label(MimoKvLayout::I8), MimoKvLayout::I8.identity_name()), ("i8", "int8"));
    }

    #[test]
    fn equivalent_spellings_parse_to_one_canonical_choice() {
        for (value, canonical) in [("fp8", "fp8"), ("fp8:bf16", "fp8"), ("bf16:bf16", "bf16"), ("fp8:i8", "fp8:i8")] {
            assert_eq!(value.parse::<MlaKvFormat>().unwrap().to_string(), canonical, "{value}");
        }
        assert_eq!("fp8:bf16".parse::<MlaKvFormat>(), Ok(MlaKvFormat::content(KvPrecision::Fp8)));
        assert_eq!("fp8:bf16".parse::<MlaKvLayout>(), Ok(MlaKvLayout::Fp8));
        for (value, canonical) in [("i8", "i8"), ("i8:i8", "i8"), ("fp8:fp8", "fp8"), ("i8:i4", "i8:i4")] {
            assert_eq!(value.parse::<GqaKvFormat>().unwrap().to_string(), canonical, "{value}");
        }
        assert_eq!("bf16:bf16".parse::<GqaRowKvLayout>(), Ok(GqaRowKvLayout::Bf16));
        assert_eq!("fp8:fp8".parse::<GqaPlaneKvLayout>(), Ok(GqaPlaneKvLayout::Fp8));
        for (flag, value, canonical) in [("mla-kv-cache", "fp8:bf16", "fp8"), ("gqa-kv-cache", "bf16:bf16", "bf16"),
            ("swa-kv-cache", "i8", "i8"), ("draft-kv-cache", "fp8", "fp8")] {
            assert_eq!(canonical_kv_value(flag, value).as_deref(), Some(canonical), "{flag}={value}");
        }
        assert_eq!(canonical_kv_value("pool-tokens", "0"), None);
        assert_eq!(canonical_kv_value("swa-kv-cache", "fp8:fp8"), None);
    }

    #[test]
    fn malformed_values_and_single_keys_refuse_composites() {
        for value in ["int8", "fp16", "", "fp8:", ":fp8", "fp8:bf16:bf16"] {
            assert!(value.parse::<MlaKvFormat>().is_err(), "{value}");
            assert!(value.parse::<GqaKvFormat>().is_err(), "{value}");
        }
        assert!(matches!("fp8:fp8".parse::<KvPrecision>(), Err(KvFormatError::Single(_))));
        assert!(matches!(parse_single_kv::<GqaPlaneKvLayout>("bf16:bf16"), Err(KvFormatError::Single(_))));
        assert_eq!(parse_single_kv::<GqaPlaneKvLayout>("bf16"), Ok(GqaPlaneKvLayout::Bf16));
        assert_eq!(parse_single_kv::<MimoKvLayout>("i8"), Ok(MimoKvLayout::I8));
    }

    #[test]
    fn nope_records_refuse_a_rope_component() {
        assert_eq!("fp8:bf16".parse::<MlaKvFormat>().unwrap().nope(), Ok(MlaKvFormat::content(KvPrecision::Fp8)));
        for value in ["fp8:i8", "bf16:fp8", "fp8:i4"] {
            let error = value.parse::<MlaKvFormat>().unwrap().nope().unwrap_err();
            assert!(matches!(error, KvFormatError::NoRope(..)), "{value}");
            assert!(error.to_string().contains("NoPE"), "{error}");
        }
    }

    #[test]
    fn dspark_ring_geometry_and_capability() {
        use DsparkRingKvLayout::*;
        for (layout, id, row, slot, rank, mark) in [
            (Fp8, 1, 528, 67_584, 12_976_128, 202_768),
            (Bf16, 3, 1024, 131_072, 25_165_824, 393_232),
        ] {
            assert_eq!((layout.record_id(), layout.version(), layout.record_bytes(), layout.slot_bytes()), (id, 1, row, slot));
            assert_eq!(layout.rank_ring_bytes(3, 64), Some(rank));
            assert_eq!(layout.mark_bytes(3), Some(mark));
            assert_eq!(layout.rank_ring_bytes(0, 64), Some(0));
            assert_eq!(layout.mark_bytes(0), Some(0));
            assert_eq!(layout.slot_span(63, 64), Some(63*slot..64*slot));
            assert!(layout.slot_span(64, 64).is_none());
            assert!(layout.slot_span(usize::MAX, 64).is_none());
            assert!(layout.stage_bytes(0).is_none());
            assert!(layout.rank_ring_bytes(1, 64).is_none());
        }
        assert_eq!("bf16".parse::<DsparkRingKvLayout>(), Ok(Bf16));
        assert!("i8".parse::<DsparkRingKvLayout>().is_err());
        let bf16 = KvFormatSet { draft: Some(KvPrecision::Bf16), ..Default::default() };
        assert!(bf16.dspark_ring(Fp8).is_err());
        for precision in [KvPrecision::I8, KvPrecision::I4] {
            let set = KvFormatSet { draft: Some(precision), ..Default::default() };
            assert!(matches!(set.dspark_ring(Fp8), Err(KvFormatError::Unsupported { supported: "fp8", .. })));
            assert!(matches!(set.dspark_ring_with(Fp8, true), Err(KvFormatError::Unsupported { supported: "fp8,bf16", .. })));
        }
        assert_eq!(bf16.dspark_ring_with(Fp8, true), Ok(Bf16));
        assert_eq!(KvFormatSet::default().dspark_ring(Fp8), Ok(Fp8));
    }

    #[test]
    fn choices_without_a_layout_fail_closed() {
        // GQA i8 and i4 have no layout outside MiMo's i8 yet; MLA has its v1 integer records.
        for value in ["fp8:i8", "bf16:i8"] {
            assert!(matches!(value.parse::<MlaKvLayout>(), Err(KvFormatError::Unsupported { cache: "MLA", .. })), "{value}");
        }
        for value in ["i8", "i4", "i8:i4", "fp8:bf16"] {
            assert_eq!(value.parse::<GqaPlaneKvLayout>().is_ok(), value == "i8", "{value}");
            assert!(matches!(value.parse::<GqaRowKvLayout>(), Err(KvFormatError::Unsupported { .. })), "{value}");
        }
        for value in ["i4", "i8:i4", "i8:bf16"] {
            assert!(matches!(value.parse::<MimoKvLayout>(), Err(KvFormatError::Unsupported { .. })), "{value}");
        }
        let split = GqaKvFormat { k: KvPrecision::Fp8, v: KvPrecision::Bf16 };
        assert_eq!(split.to_string(), "fp8:bf16");
        for result in [GqaPlaneKvLayout::resolve(split).map(|_| ()), GqaRowKvLayout::resolve(split).map(|_| ()),
            MimoKvLayout::resolve(split).map(|_| ())] {
            assert!(matches!(result, Err(KvFormatError::Unsupported { choice, .. }) if choice == "fp8:bf16"));
        }
        let rope = MlaKvFormat { content: KvPrecision::Fp8, rope: KvPrecision::Fp8 };
        assert!(MlaKvLayout::resolve(rope).is_err());
        let set = KvFormatSet { mla: Some(MlaKvFormat::content(KvPrecision::I8)),
            gqa: Some(GqaKvFormat::uniform(KvPrecision::I8)), swa: Some(KvPrecision::Fp8), draft: Some(KvPrecision::I8) };
        assert_eq!(set.mla(MlaKvLayout::Fp8), Ok(MlaKvLayout::I8));
        assert!(set.mla(MlaKvLayout::Fp8).unwrap().float().is_err());
        assert_eq!(set.gqa_planes(GqaPlaneKvLayout::Fp8), Ok(GqaPlaneKvLayout::I8));
        assert!(set.gqa_rows(GqaRowKvLayout::Fp8).is_err());
        assert_eq!(set.draft_gqa_planes(GqaPlaneKvLayout::Fp8), Ok(GqaPlaneKvLayout::I8));
        assert!(set.draft_gqa_rows(GqaRowKvLayout::Fp8).is_err());
        assert_eq!(set.draft_mla(MlaKvLayout::Fp8, super::super::DraftRing::Windowed), Ok(MlaKvLayout::I8));
        let i4 = KvFormatSet { draft: Some(KvPrecision::I4), ..Default::default() };
        assert!(i4.draft_mla(MlaKvLayout::Fp8, super::super::DraftRing::Windowed).is_err());
        assert_eq!(i4.draft_mla(MlaKvLayout::Fp8, super::super::DraftRing::FullContext), Ok(MlaKvLayout::I4));
        assert_eq!(KvFormatSet { draft: Some(KvPrecision::Bf16), ..Default::default() }
            .draft_mla(MlaKvLayout::Fp8, super::super::DraftRing::Windowed), Ok(MlaKvLayout::Bf16));
        assert_eq!(KvFormatSet { draft: Some(KvPrecision::Fp8), ..Default::default() }
            .draft_gqa_planes(GqaPlaneKvLayout::Bf16), Ok(GqaPlaneKvLayout::Fp8));
        assert_eq!(KvFormatSet { draft: Some(KvPrecision::Fp8), ..Default::default() }
            .draft_gqa_rows(GqaRowKvLayout::Bf16), Ok(GqaRowKvLayout::Fp8));
        assert_eq!(KvFormatSet::default().draft_mla(MlaKvLayout::Fp8, super::super::DraftRing::Windowed), Ok(MlaKvLayout::Fp8));
        assert_eq!(set.mimo_full(MimoKvLayout::Bf16.into()), Ok(MimoKvLayout::I8.into()));
        assert_eq!(set.mimo_swa(MimoKvLayout::I8), Ok(MimoKvLayout::Fp8));
        assert_eq!(KvFormatSet::default().gqa_rows(GqaRowKvLayout::Bf16), Ok(GqaRowKvLayout::Bf16));
    }

    #[test]
    fn resolve_active_mla_draft_kv_handles_absent_mla_and_non_mla_drafters() {
        let block = ResolvedMlaDrafter::NonMla { kind: "block dSpark", supported: "GQA planes (bf16, fp8)" };
        for &layout in MlaKvLayout::ALL {
            assert_eq!(resolve_active_mla_draft_kv("Kimi", layout, ResolvedMlaDrafter::Absent), Ok(None), "{layout}");
            assert_eq!(resolve_active_mla_draft_kv("Kimi", layout, ResolvedMlaDrafter::Mla), Ok(Some(layout)), "{layout}");
            let non_mla = resolve_active_mla_draft_kv("Kimi", layout, block);
            if layout.int().is_some() {
                let err = non_mla.unwrap_err();
                assert!(matches!(err, KvFormatError::MismatchedIntDraftKv { .. }), "{layout}: {err}");
                assert_eq!(
                    err.to_string(),
                    format!("Kimi block dSpark rings are GQA planes (bf16, fp8): DRAFT_KV_CACHE={layout} names MLA drafter records")
                );
            } else {
                assert_eq!(non_mla, Ok(None), "{layout}");
            }
        }
    }

    #[test]
    fn bms_values_parse_on_composite_keys_and_validate_their_components() {
        use KvPrecision::*;
        // GQA: `i4m` (K and V) and `i8:i4m` (V); MLA: `i4m` and `i4m:i8` (the latent).
        assert_eq!("i4m".parse::<GqaKvFormat>(), Ok(GqaKvFormat::uniform(I4m)));
        assert_eq!("i4m:i4m".parse::<GqaKvFormat>().unwrap().to_string(), "i4m");
        assert_eq!("i8:i4m".parse::<GqaKvFormat>(), Ok(GqaKvFormat { k: I8, v: I4m }));
        assert_eq!("i4m".parse::<MlaKvFormat>(), Ok(MlaKvFormat::content(I4m)));
        assert_eq!("i4m:bf16".parse::<MlaKvFormat>().unwrap().to_string(), "i4m");
        assert_eq!("i4m:i8".parse::<MlaKvFormat>(), Ok(MlaKvFormat { content: I4m, rope: I8 }));
        // The RHT-128 variants (TJ ask #151): GQA `i4mr` and `i8:i4mr`, the same pages.
        assert_eq!("i4mr".parse::<GqaKvFormat>(), Ok(GqaKvFormat::uniform(I4mr)));
        assert_eq!("i4mr:i4mr".parse::<GqaKvFormat>().unwrap().to_string(), "i4mr");
        assert_eq!("i8:i4mr".parse::<GqaKvFormat>(), Ok(GqaKvFormat { k: I8, v: I4mr }));
        assert!(I4mr.bms() && I4m.bms());
        for (value, rows, planes) in [("i4m", GqaRowServingLayout::I4m, GqaPlaneServingLayout::I4m),
            ("i8:i4m", GqaRowServingLayout::I8I4m, GqaPlaneServingLayout::I8I4m),
            ("i4mr", GqaRowServingLayout::I4mr, GqaPlaneServingLayout::I4mr),
            ("i8:i4mr", GqaRowServingLayout::I8I4mr, GqaPlaneServingLayout::I8I4mr)] {
            let format = value.parse::<GqaKvFormat>().unwrap();
            assert_eq!(GqaRowServingLayout::resolve_with_bms(format), Ok(rows));
            assert_eq!(GqaPlaneServingLayout::resolve_with_bms(format), Ok(planes));
            assert_eq!((rows.label(), planes.label()), (value, value));
            assert_eq!(serde_json::to_string(&rows).unwrap(), format!("\"{value}\""));
            assert_eq!(serde_json::from_str::<GqaPlaneServingLayout>(&format!("\"{value}\"")).unwrap(), planes);
        }
        // A rotation is the same page bytes, its own name and programs.
        for (plain, rotated) in [(GqaRowServingLayout::I4m, GqaRowServingLayout::I4mr),
            (GqaRowServingLayout::I8I4m, GqaRowServingLayout::I8I4mr)] {
            assert_eq!((plain.record_bytes(8, 128), plain.page_bytes(8, 128, 64)),
                (rotated.record_bytes(8, 128), rotated.page_bytes(8, 128, 64)));
            assert_ne!((plain.label(), plain.program_suffix()), (rotated.label(), rotated.program_suffix()));
        }
        assert_eq!((GqaRowServingLayout::I4mr.program_suffix(), GqaRowServingLayout::I8I4mr.program_tag()), ("_kv_i4mr", "i8_i4mr"));
        assert_eq!(GqaPlaneServingLayout::I4mr.plane_page_bytes(8, 128, 64), GqaPlaneServingLayout::I4m.plane_page_bytes(8, 128, 64));
        assert_eq!(MlaKvLayout::resolve_with_bms("i4m".parse().unwrap()), Ok(MlaKvLayout::I4m));
        assert_eq!(MlaKvLayout::resolve_with_bms("i4m:i8".parse().unwrap()), Ok(MlaKvLayout::I4mRopeI8));
        // Means only on i4 components: no i8 BMS, no BMS keys over plain i4 values, no BMS RoPE.
        // Rotated and plain halves never mix.
        for value in ["i4m:i4", "i4:i4m", "bf16:i4m", "i4m:bf16", "fp8:i4m", "i4m:i8", "i8m", "i4m:i4mr", "i4mr:i4m",
            "i4:i4mr", "i8mr", "i4mr:i8"] {
            let refused = value.parse::<GqaKvFormat>().map_or(true, |format|
                GqaRowServingLayout::resolve_with_bms(format).is_err() && GqaPlaneServingLayout::resolve_with_bms(format).is_err());
            assert!(refused, "{value}");
        }
        // MLA has no rotated variant (TJ ask #151: MLA_KV_CACHE is i4m or i4m:i8).
        for value in ["i8:i4m", "i4:i4m", "i4m:i4m", "i4m:fp8", "bf16:i4m", "i4mr", "i4mr:i8", "i4mr:bf16"] {
            let refused = value.parse::<MlaKvFormat>().map_or(true, |format| MlaKvLayout::resolve_with_bms(format).is_err());
            assert!(refused, "{value}");
        }
        // No legacy, MiMo, MiniMax or drafter layout stores means.
        let i4m = GqaKvFormat::uniform(I4m);
        assert!(GqaRowKvLayout::resolve(i4m).is_err() && GqaPlaneKvLayout::resolve(i4m).is_err());
        assert!(GqaPagePlaneKvLayout::resolve(i4m).is_err() && MimoKvLayout::resolve(i4m).is_err());
        // Single-valued keys refuse `i4m` with the unknown-value error.
        assert_eq!("i4m".parse::<KvPrecision>(), Err(KvFormatError::Unknown("i4m".into())));
        assert_eq!(parse_single_kv::<GqaPlaneKvLayout>("i4m"), Err(KvFormatError::Unknown("i4m".into())));
        assert!("i4m".parse::<WindowedPlaneKvLayout>().is_err() && "i4m".parse::<DsparkRingKvLayout>().is_err());
        for value in ["i4m", "i4mr"] {
            assert_eq!(value.parse::<KvPrecision>(), Err(KvFormatError::Unknown(value.into())));
            assert!(value.parse::<WindowedPlaneKvLayout>().is_err() && value.parse::<DsparkRingKvLayout>().is_err());
            assert_eq!(canonical_kv_value("swa-kv-cache", value), None);
            assert_eq!(canonical_kv_value("draft-kv-cache", value), None);
        }
        assert_eq!(canonical_kv_value("gqa-kv-cache", "i4mr:i4mr").as_deref(), Some("i4mr"));
        assert_eq!(canonical_kv_value("gqa-kv-cache", "i8:i4mr").as_deref(), Some("i8:i4mr"));
        assert_eq!(canonical_kv_value("gqa-kv-cache", "i8:i4m").as_deref(), Some("i8:i4m"));
        assert_eq!(canonical_kv_value("mla-kv-cache", "i4m:bf16").as_deref(), Some("i4m"));
    }

    #[test]
    fn every_family_resolver_refuses_bms_until_its_rollout() {
        let refused = |result: Result<(), KvFormatError>| matches!(result, Err(KvFormatError::NeedsBmsRollout { .. }));
        let gqa = |value: &str| KvFormatSet { gqa: Some(value.parse().unwrap()), ..Default::default() };
        for value in ["i4m", "i8:i4m", "i4mr", "i8:i4mr"] {
            let set = gqa(value);
            assert!(refused(value.parse::<GqaRowServingLayout>().map(|_| ())), "{value}");
            assert!(refused(value.parse::<GqaPlaneServingLayout>().map(|_| ())), "{value}");
            assert!(refused(require_p3d_kv_serving("inkling2", &set, None)), "inkling2 {value}");
            // Qwen4, dense Qwen (#412) and MiniMax (#416) resolve unrotated BMS (i4m, i8:i4m); their installed-program
            // checks refuse a launch until the BMS kernels are exported, while rotated values remain refused.
            let rotated = value
                .parse::<GqaKvFormat>()
                .ok()
                .and_then(|f| GqaRowServingLayout::resolve_with_bms(f).ok())
                .and_then(|l| l.bms_layout())
                .is_some_and(GqaBmsKvLayout::rotated);
            for family in ["qwen4", "qwen4_moe", "qwen3_5", "minimax_m3", "inkling2_mini"] {
                if rotated {
                    assert!(refused(require_p3d_kv_serving(family, &set, None)), "{family} {value}");
                    assert!(refused(GqaRowServingLayout::parse_unrotated_bms(value).map(|_| ())), "{value}");
                } else {
                    assert_eq!(require_p3d_kv_serving(family, &set, None), Ok(()), "{family} {value}");
                    assert_eq!(GqaRowServingLayout::parse_unrotated_bms(value),
                        GqaRowServingLayout::resolve_with_bms(value.parse().unwrap()), "{value}");
                }
            }
            assert!(set.gqa_rows(GqaRowKvLayout::Fp8).is_err() && set.gqa_planes(GqaPlaneKvLayout::Fp8).is_err());
        }
        for value in ["i4m", "i4m:i8"] {
            let set = KvFormatSet { mla: Some(value.parse().unwrap()), ..Default::default() };
            assert!(refused(set.mla(MlaKvLayout::Fp8).map(|_| ())), "{value}");
            assert!(refused(value.parse::<MlaKvLayout>().map(|_| ())), "{value}");
            assert!(refused(MlaKvLayout::parse_kimi(value).map(|_| ())), "{value}");
            // ERNIE and Hy4 (#418, #421) resolve them; their installed-program checks refuse a
            // launch until the BMS kernels are exported.
            assert_eq!(set.mla_with_bms(MlaKvLayout::Fp8), MlaKvLayout::resolve_with_bms(value.parse().unwrap()));
            assert_eq!(MlaKvLayout::parse_hy4(value), MlaKvLayout::resolve_with_bms(value.parse().unwrap()));
            assert_eq!(MlaKvLayout::parse_hy4_flash(value), MlaKvLayout::resolve_with_bms(value.parse().unwrap()));
        }
        // A layout that reached a family some other way (a deserialized plan) is refused too.
        for layout in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            for result in [layout.k2_int_with("kimi_k3", true), layout.kimi("kimi_k3")] {
                assert!(refused(result.map(|_| ())), "{layout:?}");
            }
            assert_eq!((layout.hy4(), layout.hy4_flash()), (Ok(layout), Ok(layout)));
            assert!(matches!(layout.float(), Err(KvFormatError::Unsupported { .. })));
            // GLM 5.3 and ML4 (#419) take them whatever the K2 switch says; their program gate
            // refuses a launch whose kernels are not exported.
            for k2 in [false, true] { assert_eq!(layout.glm_with("glm5", k2), Ok(layout)); }
            assert_eq!(layout.glm("mistral_large4"), Ok(layout));
            assert_eq!(MlaKvLayout::parse_with_bms(layout.label()), Ok(layout));
            let set = KvFormatSet { mla: Some(layout.format()), ..Default::default() };
            assert_eq!(set.mla_with_bms(MlaKvLayout::Fp8), Ok(layout));
        }
        assert_eq!(MlaKvLayout::I4m.glm_flash(), Ok(MlaKvLayout::I4m));
        assert!(matches!(MlaKvLayout::I4mRopeI8.glm_flash(), Err(KvFormatError::NoRope(..))));
        assert_eq!(MlaKvLayout::parse_with_bms("fp8"), Ok(MlaKvLayout::Fp8));
        let error = KvFormatError::NeedsBmsRollout { cache: "GQA", choice: "i8:i4m".into() }.to_string();
        assert_eq!(error, "GQA KV cache i8:i4m is a BMS page format (Design B i4m) that no family serves in this build yet");
    }

    #[test]
    fn bms_layouts_name_their_programs_records_and_identities() {
        use MlaKvLayout::{I4m, I4mRopeI8};
        assert_eq!((I4m.label(), I4mRopeI8.label()), ("i4m", "i4m:i8"));
        assert_eq!((I4m.identity_name(), I4mRopeI8.identity_name()), ("i4m:bf16", "i4m:i8"));
        assert_eq!((I4m.version(), I4mRopeI8.version()), (KV_BMS_PAGE_VERSION as u8, KV_BMS_PAGE_VERSION as u8));
        assert_eq!((I4m.program_tag(), I4mRopeI8.program_tag()), ("i4m", "i4m_i8"));
        assert_eq!((I4m.program_suffix(), I4mRopeI8.program_suffix()), ("_i4m", "_i4m_i8"));
        // The RFC's program tags (the K2 `:` -> `_` rule).
        assert_eq!((I4m.fp8_base_program_suffix(true), I4mRopeI8.fp8_base_program_suffix(true)), ("_kvi4m", "_kvi4m_i8"));
        assert_eq!((I4m.fp8_base_program_suffix(false), I4mRopeI8.fp8_base_program_suffix(false)), ("_kvi4m", "_kvi4m"));
        assert_eq!((I4m.kernel_kv_cache(true), I4mRopeI8.kernel_kv_cache(true), I4m.kernel_kv_cache(false)),
            ("i4m:bf16", "i4m:i8", "i4m"));
        assert_eq!((GqaRowServingLayout::I4m.program_suffix(), GqaRowServingLayout::I8I4m.program_suffix()),
            ("_kv_i4m", "_kv_i8_i4m"));
        assert_eq!((GqaRowServingLayout::I4m.program_tag(), GqaRowServingLayout::I8I4m.program_tag()), ("i4m", "i8_i4m"));
        // Token records are K1's; pages add the headers.
        assert_eq!((I4m.record_bytes(), I4m.nope_record_bytes(), I4mRopeI8.record_bytes()), (416, 288, 352));
        assert_eq!((I4m.page_bytes(64, 64), I4mRopeI8.page_bytes(64, 64),
            I4m.page_bytes(0, 64)), (27_712, 23_616, 19_520));
        assert_eq!(GqaRowServingLayout::I4m.record_bytes(8, 128), 1_104);
        assert_eq!(GqaRowServingLayout::I4m.page_bytes(8, 128, 64), 74_880);
        assert_eq!(GqaRowServingLayout::I8I4m.page_bytes(8, 128, 64), 106_560);
        assert_eq!(GqaPlaneServingLayout::I8I4m.plane_page_bytes(8, 128, 64),
            [64 * 1_072, 64 * 560 + 4 * 528]);
        for (layout, label) in [(I4m, "i4m"), (I4mRopeI8, "i4m:i8")] {
            assert_eq!(serde_json::to_string(&layout).unwrap(), format!("\"{label}\""));
        }
        assert_eq!(serde_json::to_string(&GqaRowServingLayout::I8I4m).unwrap(), "\"i8:i4m\"");
        assert_eq!(serde_json::to_string(&KvPrecision::I4m).unwrap(), "\"i4m\"");
    }

    #[test]
    fn existing_formats_keep_their_bytes_names_and_resolution() {
        // Inert unless an i4m value is selected: every other layout's page is rows x record,
        // and its resolution, names and version are those it had.
        let rows = 64;
        for &layout in MlaKvLayout::ALL {
            assert!(!layout.bms() && layout.bms_page(64, rows).is_none());
            for rope in [0, 64] {
                assert_eq!(layout.page_bytes(rope, rows), rows * layout.record_bytes_for(512, rope));
            }
            assert_eq!(MlaKvLayout::resolve(layout.format()), MlaKvLayout::resolve_with_bms(layout.format()));
        }
        for &layout in GqaRowServingLayout::ALL {
            assert!(!PhysicalKvLayout::bms(layout) && layout.bms_layout().is_none());
            assert_eq!(layout.page_bytes(8, 128, rows), rows * layout.record_bytes(8, 128));
            assert_eq!(GqaRowServingLayout::resolve(layout.format()), Ok(layout));
        }
        for &layout in GqaPlaneServingLayout::ALL {
            assert!(!PhysicalKvLayout::bms(layout) && layout.bms_layout().is_none());
            let [k, v] = layout.plane_record_bytes(8, 128);
            assert_eq!(layout.plane_page_bytes(8, 128, rows), [rows * k, rows * v]);
            assert_eq!(GqaPlaneServingLayout::resolve(layout.format()), Ok(layout));
        }
        // The served sets every program list and planner sweeps are unchanged.
        assert_eq!(KvPrecision::ALL, [KvPrecision::Bf16, KvPrecision::Fp8, KvPrecision::I8, KvPrecision::I4]);
        assert!(KvPrecision::ALL.iter().all(|precision| !precision.bms()));
        assert_eq!(MlaKvLayout::ALL, [MlaKvLayout::Bf16, MlaKvLayout::Fp8, MlaKvLayout::I8,
            MlaKvLayout::I8RopeI8, MlaKvLayout::I4, MlaKvLayout::I4RopeI8]);
        use GqaRowServingLayout as R;
        assert_eq!(R::ALL, [R::Bf16, R::Fp8, R::I8, R::I8I4, R::I4]);
        use GqaPlaneServingLayout as P;
        assert_eq!(P::ALL, [P::Bf16, P::Fp8, P::I8, P::I8I4, P::I4]);
    }
}
