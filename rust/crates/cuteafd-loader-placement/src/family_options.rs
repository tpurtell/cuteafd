//! Plain-old-data family option, KV format, representation, and routed-slice types
//! shared between Layer-1 placement/planning (`CacheOptions`, `LayoutOptions`,
//! `V41Exl3Manifest`) and Layer-2 family crates.
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    DsparkRingKvLayout, FfnActivation, GqaBmsKvLayout, GqaKvFormat, GqaPlaneKvLayout,
    GqaPlaneServingLayout, GqaRowKvLayout, GqaRowServingLayout, KvFormatError, KvFormatSet,
    KvPrecision, MimoKvLayout, MimoServingKvLayout, MlaKvFormat, MlaKvLayout, PhysicalKvLayout,
    HY4_FLASH_K2_MLA_KV_SERVING,
};
use serde::Serialize;

use crate::placement::{AttentionPlacement, ProgramSet};

// ---- LFM-3 ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lfm3KvFormats {
    pub full: GqaRowServingLayout,
    sliding: GqaRowServingLayout,
}

impl Default for Lfm3KvFormats {
    fn default() -> Self {
        Self {
            full: GqaRowServingLayout::Fp8,
            sliding: GqaRowServingLayout::Fp8,
        }
    }
}

impl Lfm3KvFormats {
    pub fn resolve(
        full: Option<GqaKvFormat>,
        sliding: Option<KvPrecision>,
    ) -> Result<Self, KvFormatError> {
        if sliding == Some(KvPrecision::I4) {
            return Err(KvFormatError::Unsupported {
                cache: "LFM3 SWA_KV_CACHE (windowed)",
                choice: "i4".into(),
                supported: "bf16, fp8, i8",
            });
        }
        let defaults = Self::default();
        Ok(Self {
            full: full
                .map(GqaRowServingLayout::resolve_unrotated_bms)
                .transpose()?
                .unwrap_or(defaults.full),
            sliding: sliding
                .map(|precision| GqaRowServingLayout::resolve(GqaKvFormat::uniform(precision)))
                .transpose()?
                .unwrap_or(defaults.sliding),
        })
    }

    pub fn sliding(self) -> GqaRowServingLayout {
        self.sliding
    }
}

// ---- NemoChonk ----

/// NemoChonk DSA and native MTP formats with both KV write and sparse MQA programs.
/// Integer row sizing alone does not provide a serving path or BMS page sealing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemoChonkKvFormats {
    pub dsa: GqaRowServingLayout,
    pub draft: GqaPlaneKvLayout,
}

impl Default for NemoChonkKvFormats {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl NemoChonkKvFormats {
    pub const DEFAULT: Self = Self {
        dsa: GqaRowServingLayout::Fp8,
        draft: GqaPlaneKvLayout::Bf16,
    };

    pub fn resolve(
        dsa: Option<GqaKvFormat>,
        draft: Option<KvPrecision>,
    ) -> Result<Self, KvFormatError> {
        let dsa = match dsa {
            None => Self::DEFAULT.dsa,
            Some(format) if format == GqaKvFormat::uniform(KvPrecision::Fp8) => GqaRowServingLayout::Fp8,
            Some(format) if format == GqaKvFormat::uniform(KvPrecision::Bf16) => GqaRowServingLayout::Bf16,
            Some(format) => {
                return Err(KvFormatError::Unsupported {
                    cache: "NemoChonk GQA_KV_CACHE",
                    choice: format.to_string(),
                    supported: "fp8, bf16",
                });
            }
        };
        let draft = match draft {
            None => Self::DEFAULT.draft,
            Some(KvPrecision::Bf16) => GqaPlaneKvLayout::Bf16,
            Some(KvPrecision::Fp8) => GqaPlaneKvLayout::Fp8,
            Some(other) => {
                return Err(KvFormatError::Unsupported {
                    cache: "NemoChonk DRAFT_KV_CACHE",
                    choice: other.to_string(),
                    supported: "bf16, fp8",
                });
            }
        };
        Ok(Self { dsa, draft })
    }
}

// ---- MiniMax M3 ----

/// Selected by numerical qualification, never inferred from topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MinimaxWirePrecision {
    Bf16,
    F32,
}

impl MinimaxWirePrecision {
    /// Qualified by #2074: BF16 exceeded 0.002 NLL delta and missed 99.5% top-1 agreement.
    pub const DEFAULT: Self = Self::F32;

    pub fn bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }
}

// ---- GLM 5.3 Flash ----

#[derive(Debug, Clone, Copy)]
pub struct GlmfRepresentation {
    pub kda_fp8: bool,
    pub head: GlmfHeadFormat,
    pub output_shard: bool,
}

impl Default for GlmfRepresentation {
    fn default() -> Self {
        Self {
            kda_fp8: false,
            head: GlmfHeadFormat::Auto,
            output_shard: false,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GlmfHeadFormat {
    #[default]
    Auto,
    Bf16,
    Fp8,
    Packed,
}

impl std::str::FromStr for GlmfHeadFormat {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, String> {
        match value {
            "auto" => Ok(Self::Auto),
            "false" | "bf16" | "off" => Ok(Self::Bf16),
            "true" | "fp8" | "on" => Ok(Self::Fp8),
            "packed" => Ok(Self::Packed),
            _ => Err(format!(
                "{value:?}: expected auto, false (bf16), true (fp8) or packed"
            )),
        }
    }
}

impl GlmfHeadFormat {
    pub fn resolve(self, native_head: bool, _ranks: usize) -> Self {
        if native_head {
            Self::Bf16
        } else if self == Self::Auto {
            Self::Bf16
        } else {
            self
        }
    }

    pub fn setting(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "false",
            Self::Fp8 => "true",
            Self::Packed => "packed",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "BF16",
            Self::Fp8 => "FP8",
            Self::Packed => "exact 12-bit",
        }
    }

    pub fn resident_bytes(self, vocab: u64, hidden: u64) -> u64 {
        match self {
            Self::Auto => panic!("resolve GLM Flash head before sizing"),
            Self::Bf16 => (vocab * hidden * 2).max(256),
            Self::Fp8 => (vocab * hidden).max(256) + (vocab * hidden.div_ceil(128) * 4).max(256),
            Self::Packed => cuteafd_core::packed_head::PackedHeadLayout::bytes(vocab, hidden),
        }
    }

    pub fn load_source_bytes(self, vocab: u64, hidden: u64) -> u64 {
        if self == Self::Packed {
            Self::Bf16.resident_bytes(vocab, hidden)
        } else {
            0
        }
    }

    pub fn scratch_bytes(self, rows: u64, vocab: u64, hidden: u64, sms: u64) -> u64 {
        if self == Self::Packed {
            cuteafd_core::packed_head::workspace_bytes(rows, hidden, vocab, sms)
        } else {
            0
        }
    }
}

// ---- MiMo V2 ----

pub const MIMO_DEFAULT_DRAFT_SEQUENCES: usize = 4;
pub const MIMO_DECODE_ROWS: usize = 64;
pub const MIMO_MAX_DECODE_ROWS: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MimoAttention {
    Full,
    Sliding,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MimoDecodeCapacity {
    #[default]
    M64,
    M128,
}

impl MimoDecodeCapacity {
    pub fn for_rows(rows: usize) -> Result<Self, crate::serving_capacity::CacheGeometryError> {
        match rows {
            1..=MIMO_DECODE_ROWS => Ok(Self::M64),
            65..=MIMO_MAX_DECODE_ROWS => Ok(Self::M128),
            _ => Err(crate::serving_capacity::CacheGeometryError::InvalidMimoDecodeRows(rows)),
        }
    }

    pub const fn rows(self) -> usize {
        match self {
            Self::M64 => MIMO_DECODE_ROWS,
            Self::M128 => MIMO_MAX_DECODE_ROWS,
        }
    }

    pub const fn program_cap(self) -> &'static str {
        match self {
            Self::M64 => "m64",
            Self::M128 => "m128",
        }
    }

    pub const fn prefill_extent(self, prefill_rows: usize) -> usize {
        if prefill_rows > self.rows() {
            prefill_rows
        } else {
            self.rows()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MimoKvFormats {
    pub full: MimoServingKvLayout,
    pub sliding: MimoServingKvLayout,
}

impl Default for MimoKvFormats {
    fn default() -> Self {
        Self::legacy(MimoKvLayout::I8, MimoKvLayout::I8)
    }
}

impl MimoKvFormats {
    pub fn legacy(full: MimoKvLayout, sliding: MimoKvLayout) -> Self {
        Self {
            full: full.into(),
            sliding: sliding.into(),
        }
    }

    pub fn record_layout(self, attention: MimoAttention) -> MimoServingKvLayout {
        match attention {
            MimoAttention::Full => self.full,
            MimoAttention::Sliding => self.sliding,
        }
    }

    pub fn requires_p3c(self) -> bool {
        self.full.legacy().is_none()
            || self.sliding.legacy().is_none()
            || self.full.legacy() == Some(MimoKvLayout::Fp8)
    }

    pub fn program_enabled(self, name: &str) -> bool {
        let is_live = name.ends_with("_live");
        let name = name.strip_suffix("_live").unwrap_or(name);
        if !cuteafd_core::coordinator_programs::p3c_staged_kv_program(name) {
            return true;
        }
        let Some((_, stem)) = name.split_once('_') else {
            return false;
        };
        use cuteafd_core::coordinator_programs::{mimo_staged_kv_stem, MimoStagedRole};
        match mimo_staged_kv_stem(stem) {
            Some((MimoStagedRole::Full, tag)) => {
                if is_live && self.full.bms_layout().is_some() {
                    return false;
                }
                self.full.program_tag() == tag
            }
            Some((MimoStagedRole::FullBmsSeal, tag)) => {
                !is_live
                    && self
                        .full
                        .bms_layout()
                        .is_some_and(|bms| bms.unrotated_sealer_base().program_suffix() == tag)
            }
            Some((MimoStagedRole::Swa, tag)) => self.sliding.program_tag() == tag,
            None => false,
        }
    }

    pub fn preloads(self, name: &str, live: bool) -> bool {
        (live || !name.ends_with("_live")) && self.program_enabled(name)
    }

    pub fn required_p3c_programs(
        self,
        families: &[&str],
        decode: MimoDecodeCapacity,
    ) -> Vec<String> {
        let mut required = Vec::new();
        for &family in families {
            for (role, layout, staged) in [
                (
                    "full",
                    self.full,
                    self.full.legacy().is_none() || self.full.legacy() == Some(MimoKvLayout::Fp8),
                ),
                ("swa", self.sliding, self.sliding.legacy().is_none()),
            ] {
                if !staged {
                    continue;
                }
                let tag = layout.program_tag();
                required.extend([
                    format!("{family}_{role}_qkv_post{tag}"),
                    format!("{family}_{role}_attention{tag}_decode_{}", decode.program_cap()),
                    format!("{family}_{role}_attention{tag}_prefill_m4096"),
                ]);
            }
        }
        required
    }

    pub fn validate_p3c_programs(
        self,
        families: &[&str],
        decode: MimoDecodeCapacity,
        has_program: impl Fn(&str) -> bool,
    ) -> Result<()> {
        for name in self.required_p3c_programs(families, decode) {
            ensure!(
                has_program(&name),
                "MiMo selected KV format (full={}, swa={}) requires missing P3-C program {name}; \
                 export with --p3c-k3-kv or select a published KV format",
                self.full.label(),
                self.sliding.label()
            );
        }
        Ok(())
    }

    pub fn pending_programs<'a>(
        self,
        family: &str,
        split: bool,
        live: bool,
        names: impl IntoIterator<Item = &'a str>,
    ) -> ProgramSet {
        let families = crate::placement::shared_helpers::program_families(family, split);
        let namespaces = families.iter().map(String::as_str).collect::<Vec<_>>();
        ProgramSet::from_names(
            &namespaces,
            names.into_iter().filter(|name| self.preloads(name, live)),
        )
    }

    pub fn prefix_identity_from_geometry(
        self,
        full_kv_heads: usize,
        swa_kv_heads: usize,
        head_dim: usize,
        v_head_dim: usize,
        window: usize,
        hidden: usize,
        ranks: usize,
        mtp_stages: Option<usize>,
        draft: Option<cuteafd_core::DraftRecords>,
    ) -> cuteafd_core::PrefixIdentity {
        use cuteafd_core::{KvRecords, KvSplit, PrefixIdentity};
        let schema = if mtp_stages.is_some() {
            "mimo_swa_rings_mtp_hidden_bf16_v1"
        } else {
            "mimo_swa_rings_v1"
        };
        let identity = PrefixIdentity::new(
            schema,
            KvRecords::mimo_serving(self.full, full_kv_heads, head_dim, v_head_dim),
        )
        .with_swa(KvRecords::mimo_serving(
            self.sliding,
            swa_kv_heads,
            head_dim,
            v_head_dim,
        ))
        .with_draft(draft)
        .with_split(if ranks == 1 {
            KvSplit::Whole
        } else {
            KvSplit::Heads { ranks }
        });
        match mtp_stages {
            Some(stages) => {
                identity.with_geometry(&[window as u64, stages as u64, hidden as u64])
            }
            None => identity,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MimoExpertInput {
    #[default]
    Fp8,
    Bf16,
    Bf16Decode,
}

impl MimoExpertInput {
    pub fn bf16(self, decode: bool) -> bool {
        match self {
            Self::Fp8 => false,
            Self::Bf16 => true,
            Self::Bf16Decode => decode,
        }
    }
}

// ---- Hy4 Flash ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hy4FlashKvFormats {
    pub dsa: MlaKvLayout,
    pub swa: MlaKvLayout,
}

pub const HY4_FLASH_DEFAULT_KV: Hy4FlashKvFormats = Hy4FlashKvFormats {
    dsa: MlaKvLayout::I8,
    swa: MlaKvLayout::I8,
};

impl Default for Hy4FlashKvFormats {
    fn default() -> Self {
        HY4_FLASH_DEFAULT_KV
    }
}

impl Hy4FlashKvFormats {
    pub const fn has_int(self) -> bool {
        self.dsa.int().is_some() || self.swa.int().is_some()
    }

    pub fn resolve(
        dsa: MlaKvLayout,
        swa: KvPrecision,
        default: bool,
        serving: bool,
    ) -> Result<Self> {
        let rope = dsa.format().rope;
        let dsa = if dsa.is_bms() && serving {
            dsa.hy4_flash()?
        } else {
            dsa.k2_int_with("hy4_flash", serving)?
        };
        ensure!(
            !matches!(
                swa,
                KvPrecision::I4 | KvPrecision::I4m | KvPrecision::I4mr
            ),
            "hy4_flash SWA-512 rings have no i4 record (SWA_KV_CACHE: bf16, i8; fp8 with MLA_KV_CACHE=fp8)"
        );
        let ring = MlaKvLayout::resolve(MlaKvFormat { content: swa, rope })
            .with_context(|| {
                format!(
                    "hy4_flash SWA_KV_CACHE={swa} keeps MLA_KV_CACHE={dsa}'s {rope} RoPE key"
                )
            })?
            .k2_int_with("hy4_flash SWA-512", serving)?;
        if ring != dsa {
            ensure!(
                serving,
                "hy4_flash sliding-window layers store the MLA_KV_CACHE format today: \
                 SWA_KV_CACHE={swa}{} and MLA_KV_CACHE={} must match",
                if default { " (default)" } else { "" },
                dsa.format().content
            );
            if swa == KvPrecision::Fp8 {
                let expected = if dsa.int().is_some() { "i8" } else { "bf16" };
                anyhow::bail!(
                    "hy4_flash SWA_KV_CACHE=fp8{} is only the MLA layers' own FP8 record \
                     (set SWA_KV_CACHE={expected} with MLA_KV_CACHE={dsa})",
                    if default { " (default)" } else { "" }
                );
            }
            ensure!(
                dsa.int().is_some() == ring.int().is_some(),
                "hy4_flash integer KV requires integer records on both MLA and SWA layers \
                 (qualified integer pairs: MLA_KV_CACHE=i8|i8:i8|i4|i4:i8 with SWA_KV_CACHE=i8; \
                 got MLA_KV_CACHE={dsa}, SWA_KV_CACHE={swa}{})",
                if default { " (default)" } else { "" }
            );
            ensure!(
                dsa.int().is_some() && ring.int().is_some(),
                "hy4_flash non-integer sliding-window layers must match MLA_KV_CACHE: \
                 SWA_KV_CACHE={swa}{} and MLA_KV_CACHE={} must match \
                 (allowed non-integer pairs: fp8/fp8, bf16/bf16)",
                if default { " (default)" } else { "" },
                dsa.format().content
            );
        }
        Ok(Self { dsa, swa: ring })
    }

    pub fn validate(self) -> Result<Self> {
        let resolved = Self::resolve(
            self.dsa,
            self.swa.format().content,
            false,
            HY4_FLASH_K2_MLA_KV_SERVING,
        )?;
        ensure!(
            resolved == self,
            "hy4_flash SWA-512 record {} must keep MLA record {}'s {} RoPE key (expected {})",
            self.swa,
            self.dsa,
            self.dsa.format().rope,
            resolved.swa
        );
        Ok(resolved)
    }

    pub fn check_attention_placement(
        self,
        gpus: usize,
        attention: AttentionPlacement,
    ) -> Result<()> {
        self.check_attention_placement_inner(gpus, attention, false)
    }

    /// Private Hy4 Flash golden qualification shares every other admission check.
    pub fn check_golden_attention_placement(
        self,
        gpus: usize,
        attention: AttentionPlacement,
    ) -> Result<()> {
        self.check_attention_placement_inner(gpus, attention, true)
    }

    fn check_attention_placement_inner(
        self,
        gpus: usize,
        attention: AttentionPlacement,
        qualify_i8_heads: bool,
    ) -> Result<()> {
        if self.has_int()
            && gpus == 2
            && attention == AttentionPlacement::Heads
            && !(qualify_i8_heads && self.dsa == MlaKvLayout::I8 && self.swa == MlaKvLayout::I8)
        {
            anyhow::bail!(
                "hy4_flash integer KV (MLA_KV_CACHE={}, SWA_KV_CACHE={}) is not qualified with 2-GPU \
                 ATTENTION_PLACEMENT=heads; use ATTENTION_PLACEMENT=auto/context on 2 GPUs or 1 GPU",
                self.dsa,
                self.swa.format().content
            );
        }
        ensure!(
            !(self.dsa.is_bms() && gpus == 2 && attention != AttentionPlacement::Context),
            "hy4_flash 2-GPU MLA_KV_CACHE={} (BMS pages) runs ContextSplit only, not ATTENTION_PLACEMENT={attention}; \
             use ATTENTION_PLACEMENT=auto/context on 2 GPUs or 1 GPU",
            self.dsa
        );
        Ok(())
    }

    pub fn check_tp2_dflash(
        self,
        gpus: usize,
        dfly2: bool,
        tp2_dflash: bool,
    ) -> Result<()> {
        if self.has_int() && gpus == 2 && dfly2 && !tp2_dflash {
            anyhow::bail!(
                "hy4_flash 2-GPU integer KV (MLA_KV_CACHE={}, SWA_KV_CACHE={}) with DFly2 does not support TP2_DFLASH=off; \
                 use default TP2_DFLASH=on (split DFly2 across both GPUs), SPECULATOR=off, or fp8/bf16 KV",
                self.dsa,
                self.swa.format().content
            );
        }
        Ok(())
    }

    pub fn launch(dsa: MlaKvLayout, swa: Option<KvPrecision>) -> Result<Self> {
        Self::resolve(
            dsa,
            swa.unwrap_or(dsa.format().content),
            false,
            HY4_FLASH_K2_MLA_KV_SERVING,
        )
    }
}

// ---- Step-5 ----

pub const STEP5_DEFAULT_KV: GqaPlaneKvLayout = GqaPlaneKvLayout::Fp8;
pub const STEP5_HEAD_DIM: usize = 192;
const STEP5_RHT_BLOCK: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step5KvFormats {
    pub full: GqaPlaneServingLayout,
    pub sliding: GqaPlaneServingLayout,
}

impl From<GqaPlaneKvLayout> for Step5KvFormats {
    fn from(layout: GqaPlaneKvLayout) -> Self {
        Self {
            full: layout.into(),
            sliding: layout.into(),
        }
    }
}

impl Step5KvFormats {
    pub fn resolve(
        defaults: Self,
        full: Option<GqaKvFormat>,
        sliding: Option<KvPrecision>,
    ) -> Result<Self, KvFormatError> {
        let full = full
            .map(GqaPlaneServingLayout::resolve_with_bms)
            .transpose()?
            .unwrap_or(defaults.full);
        let sliding = sliding
            .map(|p| GqaPlaneServingLayout::resolve(GqaKvFormat::uniform(p)))
            .transpose()?
            .unwrap_or(defaults.sliding);
        if matches!(
            sliding,
            GqaPlaneServingLayout::I4 | GqaPlaneServingLayout::I8I4
        ) {
            return Err(KvFormatError::Unsupported {
                cache: "Step-5 SWA (windowed)",
                choice: sliding.label().into(),
                supported: "fp8, bf16, i8",
            });
        }
        if full.bms_layout().is_some_and(|bms| bms.rotated()) && STEP5_HEAD_DIM % STEP5_RHT_BLOCK != 0
        {
            return Err(KvFormatError::Unsupported {
                cache: "Step-5 CSA (RHT-128 needs head dims divisible by 128; Step-5 heads are 192)",
                choice: full.label().into(),
                supported: "bf16, fp8, i8, i8:i4, i4, i8:i4m, i4m",
            });
        }
        Ok(Self { full, sliding })
    }

    pub fn bms(self) -> Option<GqaBmsKvLayout> {
        self.full.bms_layout()
    }

    pub fn program_enabled(self, name: &str) -> bool {
        let name = name.strip_suffix("_live").unwrap_or(name);
        if !cuteafd_core::coordinator_programs::p3c_staged_kv_program(name) {
            return true;
        }
        let Some((namespace, stem)) = name.split_once('_') else {
            return false;
        };
        let csa = namespace == "step5";
        let full = if csa { self.full.integer() } else { None };
        let sliding = self.sliding.integer();
        match stem {
            "pack_int_kv_plane_i8" | "pack_int_kv_plane_i4" => {
                let code = stem.trim_start_matches("pack_int_kv_plane_");
                [full, sliding]
                    .into_iter()
                    .flatten()
                    .any(|plane| plane.k().label() == code || plane.v().label() == code)
            }
            "swa_attention_kv_i8" => sliding.is_some(),
            "csa_attention_kv_i8" => csa && self.full == GqaPlaneServingLayout::I8,
            "csa_attention_kv_i8_i4" => csa && self.full == GqaPlaneServingLayout::I8I4,
            "csa_attention_kv_i4" => csa && self.full == GqaPlaneServingLayout::I4,
            "csa_attention_kv_i8_i4m"
            | "bms_seal_kv_i8_i4m"
            | "bms_seal_from_kv_i8_i4m" => csa && self.full == GqaPlaneServingLayout::I8I4m,
            "csa_attention_kv_i4m" | "bms_seal_kv_i4m" | "bms_seal_from_kv_i4m" => {
                csa && self.full == GqaPlaneServingLayout::I4m
            }
            _ => false,
        }
    }
}

// ---- Muse Spark ----

pub const MUSE_HEAD_DIM: usize = 64;
pub const MUSE_RHT_BLOCK: usize = 128;
pub const MUSE_SWA_RING_STEP: u64 = 64;
pub const MUSE_DEFAULT_BF16_MAX_ROWS: usize = MUSE_SWA_RING_STEP as usize;
pub const MUSE_DEFAULT_KV: GqaRowServingLayout = GqaRowServingLayout::I8;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("Muse Spark GQA_KV_CACHE={choice} rotates every BMS head by the 128-point RHT, which needs head_dim % {MUSE_RHT_BLOCK} == 0; \
    Muse heads are {head_dim}-dim: use i4m or i8:i4m")]
pub struct Rht128Heads {
    pub choice: &'static str,
    pub head_dim: usize,
}

pub fn check_rht128(layout: GqaBmsKvLayout, head_dim: usize) -> Result<(), Rht128Heads> {
    if layout.rotated() && (head_dim == 0 || head_dim % MUSE_RHT_BLOCK != 0) {
        return Err(Rht128Heads {
            choice: layout.label(),
            head_dim,
        });
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MuseKvError {
    #[error(transparent)]
    Format(#[from] KvFormatError),
    #[error(transparent)]
    Rht128(#[from] Rht128Heads),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseKvFormats {
    pub full: GqaRowServingLayout,
    pub sliding: GqaRowServingLayout,
}

pub const GLIMMER_DEFAULT_KV: MuseKvFormats = MuseKvFormats {
    full: GqaRowServingLayout::Bf16,
    sliding: GqaRowServingLayout::Bf16,
};

impl From<GqaRowKvLayout> for MuseKvFormats {
    fn from(format: GqaRowKvLayout) -> Self {
        Self {
            full: format.into(),
            sliding: format.into(),
        }
    }
}

impl MuseKvFormats {
    pub const DEFAULT: Self = Self {
        full: MUSE_DEFAULT_KV,
        sliding: MUSE_DEFAULT_KV,
    };

    pub fn resolve(
        defaults: Self,
        full: Option<GqaKvFormat>,
        sliding: Option<KvPrecision>,
    ) -> Result<Self, MuseKvError> {
        Self::resolve_for_heads(defaults, full, sliding, MUSE_HEAD_DIM)
    }

    pub fn resolve_for_heads(
        defaults: Self,
        full: Option<GqaKvFormat>,
        sliding: Option<KvPrecision>,
        head_dim: usize,
    ) -> Result<Self, MuseKvError> {
        let full = full
            .map(GqaRowServingLayout::resolve_with_bms)
            .transpose()?
            .unwrap_or(defaults.full);
        if let Some(bms) = full.bms_layout() {
            check_rht128(bms, head_dim)?;
        }
        let sliding = sliding
            .map(|p| GqaRowServingLayout::resolve(GqaKvFormat::uniform(p)))
            .transpose()?
            .unwrap_or(defaults.sliding);
        if matches!(sliding, GqaRowServingLayout::I4 | GqaRowServingLayout::I8I4)
            || sliding.bms_layout().is_some()
        {
            return Err(KvFormatError::Unsupported {
                cache: "Muse SWA (windowed)",
                choice: sliding.label().into(),
                supported: "bf16, fp8, i8",
            }
            .into());
        }
        Ok(Self { full, sliding })
    }
}

impl Default for MuseKvFormats {
    fn default() -> Self {
        Self::DEFAULT
    }
}

// ---- Ergo ----

pub const ERGO_DEFAULT_KV: GqaRowServingLayout = GqaRowServingLayout::I8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErgoKvFormats {
    pub full: GqaRowServingLayout,
    pub sliding: GqaRowServingLayout,
}

impl From<GqaRowKvLayout> for ErgoKvFormats {
    fn from(format: GqaRowKvLayout) -> Self {
        Self {
            full: format.into(),
            sliding: format.into(),
        }
    }
}

impl ErgoKvFormats {
    pub const DEFAULT: Self = Self {
        full: ERGO_DEFAULT_KV,
        sliding: ERGO_DEFAULT_KV,
    };

    /// Native Ergo post and attention programs operate on these row records only.
    /// A BMS page also needs headers and open-page storage, even when its K1
    /// token record has the same width as an unsealed row.
    pub const fn native_label(layout: GqaRowServingLayout) -> Option<&'static str> {
        match layout {
            GqaRowServingLayout::Bf16 | GqaRowServingLayout::Fp8 | GqaRowServingLayout::I8 => Some(layout.label()),
            _ => None,
        }
    }

    pub fn resolve(
        defaults: Self,
        full: Option<GqaKvFormat>,
        sliding: Option<KvPrecision>,
    ) -> Result<Self, KvFormatError> {
        let full = full
            .map(GqaRowServingLayout::resolve)
            .transpose()?
            .unwrap_or(defaults.full);
        let sliding = sliding
            .map(|p| GqaRowServingLayout::resolve(GqaKvFormat::uniform(p)))
            .transpose()?
            .unwrap_or(defaults.sliding);
        if Self::native_label(full).is_none() {
            return Err(KvFormatError::Unsupported {
                cache: "Ergo full GQA",
                choice: full.label().into(),
                supported: "bf16, fp8, i8",
            });
        }
        if Self::native_label(sliding).is_none() {
            return Err(KvFormatError::Unsupported {
                cache: "Ergo SWA (windowed)",
                choice: sliding.label().into(),
                supported: "bf16, fp8, i8",
            });
        }
        Ok(Self { full, sliding })
    }
}

impl Default for ErgoKvFormats {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeSparkFormat {
    Mxfp4,
    Exl3,
}

impl NativeSparkFormat {
    pub fn from_exl3(exl3: bool) -> Self {
        if exl3 {
            Self::Exl3
        } else {
            Self::Mxfp4
        }
    }

    pub fn worlds(self) -> &'static [usize] {
        match self {
            Self::Mxfp4 => &[4, 6],
            Self::Exl3 => &[1, 2, 4, 6, 7, 8],
        }
    }

    pub fn supports(self, ranks: usize) -> bool {
        self.worlds().contains(&ranks)
    }

    pub fn refusal(self, ranks: usize) -> String {
        format!(
            "Ergo Spark TP{ranks} refused: native {self:?} registry supports {:?}",
            self.worlds()
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErgoPartialFormat {
    Bf16,
    Nvfp4,
    Fp8,
    /// K1 v1 per-64 `i8` groups (`cuteafd_core::i8_row`).
    I8,
    /// Row-scaled signed 6-bit codes (`cuteafd_core::i6_row`). EXL3 experts only.
    I6,
}

impl ErgoPartialFormat {
    /// Bytes of one `width`-element partial record (`8192` -> BF16 `16384`, FP8 `8448`,
    /// `i8` `8576`, row-scaled NVFP4 `4624`).
    pub const fn row_bytes(self, width: usize) -> usize {
        match self {
            Self::Bf16 => width * 2,
            Self::Nvfp4 => width / 2 + width / 16 + cuteafd_core::nvfp4_row::ROW_SCALE_BYTES,
            Self::Fp8 => width + width / 32,
            Self::I8 => width + width / 32 + width / 64,
            Self::I6 => width * 6 / 8 + width / 32 + cuteafd_core::i6_row::TRAILER_BYTES,
        }
    }

    /// Bytes of one record at `width`, with or without the reference transform: FP8 and
    /// `i8` append the 16-byte gain trailer (`cuteafd_core::reply_ref::TRAILER_BYTES`);
    /// row-scaled NVFP4 and `i6` carry the gain in their own trailer.
    pub const fn record_bytes(self, width: usize, reference: bool) -> usize {
        let appended = if reference && matches!(self, Self::Fp8 | Self::I8) {
            cuteafd_core::reply_ref::TRAILER_BYTES
        } else {
            0
        };
        self.row_bytes(width) + appended
    }

    /// The record codec a referenced phase writes (`cuteafd_core::reply_ref`); BF16 never
    /// carries a reference, and Ergo's NVFP4 is the row-scaled record.
    pub const fn reference_format(self) -> Option<cuteafd_core::reply_ref::ReferenceFormat> {
        use cuteafd_core::reply_ref::ReferenceFormat;
        match self {
            Self::Bf16 => None,
            Self::Nvfp4 => Some(ReferenceFormat::Nvfp4Row),
            Self::Fp8 => Some(ReferenceFormat::Fp8),
            Self::I8 => Some(ReferenceFormat::I8),
            Self::I6 => Some(ReferenceFormat::I6),
        }
    }
}

impl From<cuteafd_core::SparkReplyFormat> for ErgoPartialFormat {
    fn from(format: cuteafd_core::SparkReplyFormat) -> Self {
        match format {
            cuteafd_core::SparkReplyFormat::Bf16 => Self::Bf16,
            cuteafd_core::SparkReplyFormat::Fp8 => Self::Fp8,
            cuteafd_core::SparkReplyFormat::Nvfp4 => Self::Nvfp4,
            cuteafd_core::SparkReplyFormat::I8 => Self::I8,
            cuteafd_core::SparkReplyFormat::I6 => Self::I6,
        }
    }
}

impl From<ErgoPartialFormat> for cuteafd_core::SparkReplyFormat {
    fn from(format: ErgoPartialFormat) -> Self {
        match format {
            ErgoPartialFormat::Bf16 => Self::Bf16,
            ErgoPartialFormat::Nvfp4 => Self::Nvfp4,
            ErgoPartialFormat::Fp8 => Self::Fp8,
            ErgoPartialFormat::I8 => Self::I8,
            ErgoPartialFormat::I6 => Self::I6,
        }
    }
}

// ---- Qwen4 ----

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Qwen4Representation {
    pub fp8_projections: bool,
    pub fp8_head: bool,
}

// ---- ERNIE 5.5 Flash ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErnieKvFormats {
    pub mla: MlaKvLayout,
    pub draft: DsparkRingKvLayout,
}

impl ErnieKvFormats {
    pub const DEFAULT: Self = Self {
        mla: MlaKvLayout::I8,
        draft: DsparkRingKvLayout::Fp8,
    };

    pub fn resolve(set: &KvFormatSet) -> Result<Self, KvFormatError> {
        Self::resolve_with_native(set, false)
    }

    pub fn resolve_with_native(
        set: &KvFormatSet,
        bf16_available: bool,
    ) -> Result<Self, KvFormatError> {
        Ok(Self {
            mla: set.mla_with_bms(Self::DEFAULT.mla)?,
            draft: set.dspark_ring_with(Self::DEFAULT.draft, bf16_available)?,
        })
    }
}

// ---- Inkling 2 ----

pub const INKLING_DEFAULT_KV: GqaRowServingLayout = GqaRowServingLayout::I8;
pub const INKLING_DEFAULT_SWA_KV: GqaRowServingLayout = GqaRowServingLayout::I8;

/// Recurrent KDA state in GLM Flash and Ling plans. GLM Flash alone has a
/// tile-rounded BF16 program. Retain that distinction until family validation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum KdaStateStorage {
    #[default]
    F32,
    /// BF16, rounded where each chunked-prefill window stores it.
    Bf16,
    /// BF16, the chunked prefill rounded after every 16-row tile.
    Bf16Tile,
}

impl KdaStateStorage {
    /// Bytes of one recurrent-state element: 4 (FP32) or 2 (BF16).
    pub fn bytes(self) -> u64 {
        if self == Self::F32 { 4 } else { 2 }
    }

    pub fn program(self, cap: &str) -> String {
        match (self, cap) {
            (Self::F32, _) => format!("kda_{cap}"),
            (Self::Bf16Tile, "m4096") => format!("kda_s16t_{cap}"),
            _ => format!("kda_s16_{cap}"),
        }
    }

    pub fn w8_program(self, cap: &str) -> String {
        match (self, cap) {
            (Self::F32, _) => format!("kda_w8_{cap}"),
            (Self::Bf16Tile, "m4096") => format!("kda_w8_s16t_{cap}"),
            _ => format!("kda_w8_s16_{cap}"),
        }
    }
}

// ---- Kimi PMUL1x & Spark constants ----

pub const PMUL_FORMAT: &str = "exlr8-v4/k1p5/pmul1x-f16";
pub const KIMI_SPARK_SLOT_BYTES: u64 = 800_539_676;
pub const KIMI_COMPILED_CONTEXT: usize = 1_048_576;

#[derive(Clone, Debug, Serialize)]
pub struct DeploymentRoles {
    pub coordinator_seal: String,
    pub spark_seal: String,
    pub spark_manifest_sha256: String,
}

// ---- Ling-3.2-flash routed slice metadata ----

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum LingRoutedClass {
    #[serde(rename = "once0-v1")]
    Once0,
    #[serde(rename = "post10-v1")]
    Post10,
}

impl LingRoutedClass {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Once0 => "once0-v1",
            Self::Post10 => "post10-v1",
        }
    }

    pub fn from_tag(tag: &str) -> Result<Self> {
        match tag {
            "once0-v1" => Ok(Self::Once0),
            "post10-v1" => Ok(Self::Post10),
            _ => anyhow::bail!("unknown Ling routed class {tag:?}"),
        }
    }

    pub fn expert_geometry(self) -> cuteafd_core::ExpertGeometry {
        cuteafd_core::ExpertGeometry::ling3(self.tag())
            .expect("Ling class tags are valid geometry keys")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct LingLayerSlice {
    pub layer: usize,
    pub world: usize,
    pub rank: usize,
    pub first: usize,
    pub width: usize,
    pub class: LingRoutedClass,
}

impl LingLayerSlice {
    pub fn from_meta(meta: &LingRoutedMeta, layer: usize, world: usize, rank: usize) -> Result<Self> {
        ensure!(
            (1..=8).contains(&world) && layer < meta.layers && layer >= meta.first_dense,
            "Ling target shard requires routed layer and transport TP1..8"
        );
        let class = match meta
            .layer_activations
            .get(layer)
            .copied()
            .context("missing Ling routed activation")?
        {
            FfnActivation::SiluFp32Once => LingRoutedClass::Once0,
            FfnActivation::SiluPostClampFp32Product { limit: 10.0 } => LingRoutedClass::Post10,
            _ => anyhow::bail!("unsupported Ling routed activation"),
        };
        let shard = cuteafd_core::tp_units::LayerShard::new(
            meta.moe_intermediate,
            128,
            layer,
            world,
            rank,
        )?;
        Ok(Self {
            layer,
            world,
            rank,
            first: shard.first,
            width: shard.width,
            class,
        })
    }

    pub fn range(self) -> std::ops::Range<usize> {
        self.first..self.first + self.width
    }
}

/// Minimal Ling-3.2-flash routed geometry metadata stored on `V41Exl3Manifest`.
#[derive(Debug, Clone, PartialEq)]
pub struct LingRoutedMeta {
    pub layers: usize,
    pub first_dense: usize,
    pub hidden: usize,
    pub moe_intermediate: usize,
    pub experts: usize,
    pub topk: usize,
    pub layer_activations: Vec<FfnActivation>,
}

impl LingRoutedMeta {
    pub fn is_moe(&self, layer: usize) -> bool {
        layer >= self.first_dense && layer < self.layers
    }

    pub fn routed_layers(&self) -> Vec<usize> {
        (self.first_dense..self.layers).collect()
    }

    /// Parse a target routed tensor name (`model.layers.{layer}.mlp.experts.{expert}.*`).
    pub fn routed_layer_expert(&self, name: &str) -> Option<(usize, usize)> {
        let rest = name.strip_prefix("model.layers.")?;
        let (layer, rest) = rest.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        if !self.is_moe(layer) {
            return None;
        }
        let (expert, member) = rest.strip_prefix("mlp.experts.")?.split_once('.')?;
        if member.is_empty() {
            return None;
        }
        let expert: usize = expert.parse().ok()?;
        Some((layer, expert))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum LingRoutedFormat {
    Exl3K45Mul1,
    Fp8,
}

impl LingRoutedFormat {
    /// Wire format of the Spark class banks, independent of rank width.
    pub fn spark_ingress(self) -> cuteafd_core::SparkIngress {
        match self {
            Self::Exl3K45Mul1 => cuteafd_core::SparkIngress::Bf16,
            Self::Fp8 => cuteafd_core::SparkIngress::Fp8K32,
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::Exl3K45Mul1 => "exl3-k45-mul1",
            Self::Fp8 => "fp8",
        }
    }

    pub fn from_tag(tag: &str) -> Result<Self> {
        match tag {
            "exl3-k45-mul1" => Ok(Self::Exl3K45Mul1),
            "fp8" => Ok(Self::Fp8),
            _ => anyhow::bail!("unknown Ling routed format {tag:?}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum LingRoutedRole {
    Spark,
    Rtx,
}

impl LingRoutedRole {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Spark => "spark",
            Self::Rtx => "rtx",
        }
    }

    pub fn from_tag(tag: &str) -> Result<Self> {
        match tag {
            "spark" => Ok(Self::Spark),
            "rtx" => Ok(Self::Rtx),
            _ => anyhow::bail!("unknown Ling routed role {tag:?}"),
        }
    }
}

/// Role is part of the binding (wire inputs and native code can differ).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct LingBankKey {
    role: LingRoutedRole,
    format: LingRoutedFormat,
    world: usize,
    width: usize,
    class: LingRoutedClass,
}

impl LingBankKey {
    pub fn new(slice: LingLayerSlice, role: LingRoutedRole, format: LingRoutedFormat) -> Self {
        Self { role, format, world: slice.world, width: slice.width, class: slice.class }
    }

    pub fn from_parts(
        role: LingRoutedRole,
        format: LingRoutedFormat,
        world: usize,
        width: usize,
        class: LingRoutedClass,
    ) -> Result<Self> {
        ensure!(
            (1..=8).contains(&world)
                && (role != LingRoutedRole::Rtx || world <= 2)
                && [10 / world * 128, 10usize.div_ceil(world) * 128].contains(&width),
            "invalid Ling package world/width {role:?} tp{world} w{width}"
        );
        Ok(Self { role, format, world, width, class })
    }

    pub fn role(self) -> LingRoutedRole { self.role }
    pub fn format(self) -> LingRoutedFormat { self.format }
    pub fn world(self) -> usize { self.world }
    pub fn width(self) -> usize { self.width }
    pub fn class(self) -> LingRoutedClass { self.class }

    pub fn directory(self) -> String {
        let root = match self.format {
            LingRoutedFormat::Exl3K45Mul1 => "exl3-ling3-k45-mul1",
            LingRoutedFormat::Fp8 => "fp8-ling3",
        };
        format!("{root}/{}/tp{}-w{}-{}", self.role.tag(), self.world, self.width, self.class.tag())
    }

    /// The decode program directory. Spark prefill programs are siblings of m80.
    pub fn artifact_directory(self) -> String {
        match self.format {
            LingRoutedFormat::Exl3K45Mul1 => format!("{}/m80", self.directory()),
            LingRoutedFormat::Fp8 => self.directory(),
        }
    }
}

/// Maximum simultaneous decode lanes supported by the engine.
pub const MAX_DECODE_LANES: u8 = 2;

#[cfg(test)]
mod nemochonk_kv_tests {
    use super::*;

    #[test]
    fn nemochonk_kv_resolver_matches_dsa_and_draft_contracts() {
        assert_eq!(
            NemoChonkKvFormats::resolve(None, None).unwrap(),
            NemoChonkKvFormats::DEFAULT
        );

        for (raw, expected) in [
            ("bf16", GqaRowServingLayout::Bf16),
            ("bf16:bf16", GqaRowServingLayout::Bf16),
            ("fp8", GqaRowServingLayout::Fp8),
            ("fp8:fp8", GqaRowServingLayout::Fp8),
        ] {
            let fmt: GqaKvFormat = raw.parse().unwrap();
            let resolved = NemoChonkKvFormats::resolve(Some(fmt), None).unwrap();
            assert_eq!(resolved.dsa, expected, "DSA {raw}");
            assert_eq!(resolved.draft, GqaPlaneKvLayout::Bf16, "DSA {raw} default draft");
        }

        // K1, BMS and mixed precision rows have no NemoChonk serving programs.
        for rejected in [
            "i8",
            "i8:i8",
            "i8:i4",
            "i4",
            "i4:i4",
            "i4m",
            "i4m:i4m",
            "i8:i4m",
            "i4mr",
            "i4mr:i4mr",
            "i8:i4mr",
            "bf16:i4m",
            "i4m:bf16",
            "fp8:bf16",
            "i4:i8",
            "bf16:i8",
        ] {
            let fmt: GqaKvFormat = rejected.parse().unwrap();
            let err = NemoChonkKvFormats::resolve(Some(fmt), None).unwrap_err();
            assert!(
                matches!(err, KvFormatError::Unsupported { .. }),
                "DSA {rejected} should fail closed with Unsupported, got {err:?}"
            );
        }

        for (precision, expected) in [
            (KvPrecision::Bf16, GqaPlaneKvLayout::Bf16),
            (KvPrecision::Fp8, GqaPlaneKvLayout::Fp8),
        ] {
            let resolved = NemoChonkKvFormats::resolve(None, Some(precision)).unwrap();
            assert_eq!(resolved.draft, expected, "draft {precision}");
        }
        for rejected in [KvPrecision::I8, KvPrecision::I4, KvPrecision::I4m, KvPrecision::I4mr] {
            let err = NemoChonkKvFormats::resolve(None, Some(rejected)).unwrap_err();
            assert!(
                matches!(err, KvFormatError::Unsupported { .. }),
                "draft {rejected} should fail closed with Unsupported, got {err:?}"
            );
        }
    }
}
