//! Format-neutral unified planner option parsing and 3-step Spark `auto`
//! partition policy (CuteAFD v11 RFC §1, §2.1, §2.2).
//!
//! This module is intentionally standalone and family-neutral: it exposes typed
//! parsers, validators, and pure partition functions with zero dependency on
//! concrete model families, weight formats (beyond opaque `class_id: u32` and
//! optional physical [`SlotShape`] descriptors), or legacy mode switches.
//!
//! ## Deferred decisions kept intact
//!
//! - `RTX_EXPERT_LAYERS` parsing stays untouched outside this module until
//!   each family's golden comparison runs (`#1775`).
//! - Whether RTX fills complete layers or spreads slots evenly across layers
//!   remains open until `#1755` measures both on V4.1; both live behind the
//!   single isolated `fill_rtx_expert_slots` function via [`FillStrategy`].

use cuteafd_core::memory_policy::{Size, SizeError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

/// Hard active working-set floor default (`256 Ki` = `262_144` tokens),
/// matching `cuteafd_core::memory_policy::AGENTIC_FLOOR_TOKENS`.
pub use cuteafd_core::memory_policy::AGENTIC_FLOOR_TOKENS;

/// Default hot RTX KV target (`2 Mi` = `2_097_152` tokens), matching
/// `cuteafd_core::serving_capacity::DEFAULT_GPU_KV_TOKENS`.
pub const DEFAULT_RTX_KV_TARGET_TOKENS: u64 = cuteafd_core::serving_capacity::DEFAULT_GPU_KV_TOKENS;

/// Default pooled KV target across RTX + Spark + Host (`4 Mi` = `4_194_304`
/// tokens), matching the repository's binary token-count convention (`2 << 20`,
/// `256 << 10`).
pub const DEFAULT_POOLED_KV_TARGET_TOKENS: u64 = 4 << 20;

/// Spark overlap fraction used by the 3-step `auto` fallback rule:
/// `min(100%, 100% - RTX% + 25%)`.
const SPARK_OVERLAP_DENOMINATOR: usize = 4;

const OPTION_RTX_KV_MIN_TOKENS: &str = "RTX_KV_MIN_TOKENS";
const OPTION_RTX_KV_TARGET_TOKENS: &str = "RTX_KV_TARGET_TOKENS";
const OPTION_RTX_EXPERT_POOL: &str = "RTX_EXPERT_POOL";
const OPTION_SPARK_EXPERT_POOL: &str = "SPARK_EXPERT_POOL";
const OPTION_KV_POOL: &str = "KV_POOL";
const OPTION_SPARK_MEMORY_CAP: &str = "SPARK_MEMORY_CAP";
const OPTION_HOST_KV_MEMORY_CAP: &str = "HOST_KV_MEMORY_CAP";

const EXPERT_POOL_UNITS: &[&str] = &["mb", "gb", "mib", "gib"];
const KV_CAP_UNITS: &[&str] = &["gb", "gib"];

/// Default `RTX_KV_MIN_TOKENS` = `min(256 Ki, context, target)`.
pub const fn default_rtx_kv_min_tokens(context: u64, target: u64) -> u64 {
    let min_ctx = if context < AGENTIC_FLOOR_TOKENS {
        context
    } else {
        AGENTIC_FLOOR_TOKENS
    };
    if target < min_ctx {
        target
    } else {
        min_ctx
    }
}

fn format_gb(bytes: u64) -> String {
    format!("{:.3} GB", bytes as f64 / 1_000_000_000.0)
}

/// Typed parsing and validation error for v11 unified planner options.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PolicyParseError {
    #[error("{option} cannot be empty")]
    Empty { option: &'static str },
    #[error("{option} value {value:?} must be a non-negative integer token count")]
    InvalidTokens { option: &'static str, value: String },
    #[error("{option} value {value:?} cannot use percentage: {reason}")]
    PercentDisallowed {
        option: &'static str,
        value: String,
        reason: &'static str,
    },
    #[error(
        "{option} value {value:?} cannot use token counts; specify auto or a byte size ({allowed})"
    )]
    TokensDisallowed {
        option: &'static str,
        value: String,
        allowed: &'static str,
    },
    #[error("{option} value {value:?} must be a finite percentage in 0..=100")]
    InvalidPercent { option: &'static str, value: String },
    #[error("{option} value {value:?} must use one of {allowed}")]
    InvalidUnit {
        option: &'static str,
        value: String,
        allowed: &'static str,
    },
    #[error("{option}: {error}")]
    Size {
        option: &'static str,
        #[source]
        error: SizeError,
    },
    #[error("{option} value {value:?} overflows u64")]
    Overflow { option: &'static str, value: String },
    #[error("invalid unified planner option combination: {message}")]
    InvalidCrossField { message: String },
}

fn parse_u64_tokens(option: &'static str, text: &str) -> Result<u64, PolicyParseError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(PolicyParseError::Empty { option });
    }
    if !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err(PolicyParseError::InvalidTokens {
            option,
            value: text.into(),
        });
    }
    trimmed
        .parse::<u64>()
        .map_err(|_| PolicyParseError::Overflow {
            option,
            value: text.into(),
        })
}

const PPM: u32 = 1_000_000;

fn parse_percent_value(option: &'static str, text: &str) -> Result<u32, PolicyParseError> {
    let invalid = || PolicyParseError::InvalidPercent {
        option,
        value: text.into(),
    };
    let num = text.trim().strip_suffix('%').ok_or_else(invalid)?.trim();
    let (whole, fraction) = num.split_once('.').unwrap_or((num, ""));
    let digits = fraction.trim_end_matches('0');
    if whole.is_empty()
        || !whole.bytes().all(|b| b.is_ascii_digit())
        || num.ends_with('.')
        || !fraction.bytes().all(|b| b.is_ascii_digit())
        || digits.len() > 4
    {
        return Err(invalid());
    }
    let whole = whole.parse::<u32>().map_err(|_| invalid())?;
    if whole > 100 {
        return Err(invalid());
    }
    let part = digits.parse::<u32>().unwrap_or(0) * 10u32.pow(4 - digits.len() as u32);
    let ppm = whole * 10_000 + part;
    if ppm > PPM {
        return Err(invalid());
    }
    Ok(ppm)
}

fn display_bytes(f: &mut fmt::Formatter<'_>, bytes: u64) -> fmt::Result {
    write!(
        f,
        "{}.{:09}GB",
        bytes / 1_000_000_000,
        bytes % 1_000_000_000
    )
}

fn parse_size_with_units(
    option: &'static str,
    text: &str,
    allowed_units: &[&str],
    allowed_label: &'static str,
) -> Result<u64, PolicyParseError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(PolicyParseError::Empty { option });
    }
    let end = trimmed
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(trimmed.len());
    let (number, unit) = (&trimmed[..end], trimmed[end..].trim());
    if number.is_empty() || number.ends_with('.') {
        return Err(PolicyParseError::Size {
            option,
            error: SizeError::Number(text.into()),
        });
    }
    let unit_lower = unit.to_ascii_lowercase();
    if !allowed_units.contains(&unit_lower.as_str()) {
        return Err(PolicyParseError::InvalidUnit {
            option,
            value: text.into(),
            allowed: allowed_label,
        });
    }
    // A decimal GB can name an exact byte with nine fractional digits.
    if unit_lower == "gb" {
        if let Some((whole, frac)) = number.split_once('.') {
            if (7..=9).contains(&frac.len())
                && !whole.is_empty()
                && frac.bytes().all(|b| b.is_ascii_digit())
            {
                return whole
                    .parse::<u64>()
                    .ok()
                    .and_then(|n| n.checked_mul(1_000_000_000))
                    .and_then(|n| {
                        n.checked_add(frac.parse::<u64>().ok()? * 10u64.pow(9 - frac.len() as u32))
                    })
                    .ok_or_else(|| PolicyParseError::Overflow {
                        option,
                        value: text.into(),
                    });
            }
        }
    }
    Size::from_str(trimmed)
        .map(|s| s.0)
        .map_err(|error| PolicyParseError::Size { option, error })
}

fn has_token_suffix(trimmed: &str) -> Option<&str> {
    let lower = trimmed.to_ascii_lowercase();
    if let Some(prefix) = lower.strip_suffix("tokens") {
        return Some(&trimmed[..prefix.len()]);
    }
    if let Some(prefix) = lower.strip_suffix("token") {
        return Some(&trimmed[..prefix.len()]);
    }
    None
}

/// Hard active working-set floor on RTX (`RTX_KV_MIN_TOKENS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RtxKvMinTokens(pub u64);

impl FromStr for RtxKvMinTokens {
    type Err = PolicyParseError;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        parse_u64_tokens(OPTION_RTX_KV_MIN_TOKENS, text).map(Self)
    }
}

impl fmt::Display for RtxKvMinTokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Target hot RTX KV pool reserved before RTX expert cache fills (`RTX_KV_TARGET_TOKENS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RtxKvTargetTokens(pub u64);

impl Default for RtxKvTargetTokens {
    fn default() -> Self {
        Self(DEFAULT_RTX_KV_TARGET_TOKENS)
    }
}

impl FromStr for RtxKvTargetTokens {
    type Err = PolicyParseError;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        parse_u64_tokens(OPTION_RTX_KV_TARGET_TOKENS, text).map(Self)
    }
}

impl fmt::Display for RtxKvTargetTokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Expert pool budget spec shared by `RTX_EXPERT_POOL` and `SPARK_EXPERT_POOL`.
///
/// `Percent(p)` is a share of **model routed expert bytes** summed across all
/// RTX cards (never including `heads` weight/KV duplication).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "value")]
pub enum ExpertPoolSpec {
    #[default]
    Auto,
    Bytes(u64),
    /// Parts per million of the model, e.g. 19.9% is 199_000.
    Percent(u32),
}

impl ExpertPoolSpec {
    /// Parse an expert pool setting under the given option name for error messages.
    pub fn parse_for(option: &'static str, text: &str) -> Result<Self, PolicyParseError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(PolicyParseError::Empty { option });
        }
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if trimmed.contains('%') {
            return parse_percent_value(option, trimmed).map(Self::Percent);
        }
        parse_size_with_units(option, trimmed, EXPERT_POOL_UNITS, "GB, MB, GiB, or MiB")
            .map(Self::Bytes)
    }

    /// Resolve this spec against total model routed expert bytes.
    ///
    /// Returns `Ok(None)` for `Auto`, or `Ok(Some(cap_bytes))` for an explicit
    /// byte or percentage cap. Percentage values are floored so caps never
    /// overshoot, with exact short-circuits at `0%` and `100%`.
    pub fn resolve_bytes(
        self,
        option: &'static str,
        total_expert_bytes: u64,
    ) -> Result<Option<u64>, PolicyParseError> {
        match self {
            Self::Auto => Ok(None),
            Self::Bytes(bytes) => Ok(Some(bytes)),
            Self::Percent(ppm) if ppm <= PPM => Ok(Some(
                (u128::from(total_expert_bytes) * u128::from(ppm) / u128::from(PPM)) as u64,
            )),
            Self::Percent(_) => Err(PolicyParseError::InvalidPercent {
                option,
                value: self.to_string(),
            }),
        }
    }

    pub fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }

    pub fn is_explicit_zero(self) -> bool {
        match self {
            Self::Auto => false,
            Self::Bytes(b) => b == 0,
            Self::Percent(p) => p == 0,
        }
    }
}

impl FromStr for ExpertPoolSpec {
    type Err = PolicyParseError;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::parse_for(OPTION_RTX_EXPERT_POOL, text)
    }
}

impl fmt::Display for ExpertPoolSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Bytes(bytes) => display_bytes(f, *bytes),
            Self::Percent(p) => write!(f, "{}.{:04}%", p / 10_000, p % 10_000),
        }
    }
}

/// Total exclusive KV pool capacity across RTX + Sparks + Host (`KV_POOL`).
///
/// Explicitly rejects `%` because a pooled KV target spans multiple device
/// tiers with different layouts and has no single unambiguous percentage base.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "value")]
pub enum KvPoolSpec {
    #[default]
    Auto,
    Tokens(u64),
    Bytes(u64),
}

impl KvPoolSpec {
    pub fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }
}

impl FromStr for KvPoolSpec {
    type Err = PolicyParseError;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(PolicyParseError::Empty {
                option: OPTION_KV_POOL,
            });
        }
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if trimmed.contains('%') {
            return Err(PolicyParseError::PercentDisallowed {
                option: OPTION_KV_POOL,
                value: text.into(),
                reason: "KV_POOL spans RTX + Spark + Host with dual bases; specify auto, <N> tokens, or <N>GB/<N>GiB",
            });
        }
        if let Some(prefix) = has_token_suffix(trimmed) {
            if prefix.trim().is_empty() {
                return Err(PolicyParseError::InvalidTokens {
                    option: OPTION_KV_POOL,
                    value: text.into(),
                });
            }
            return parse_u64_tokens(OPTION_KV_POOL, prefix).map(Self::Tokens);
        }
        parse_size_with_units(OPTION_KV_POOL, trimmed, KV_CAP_UNITS, "GB or GiB").map(Self::Bytes)
    }
}

impl fmt::Display for KvPoolSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Tokens(t) => write!(f, "{t} tokens"),
            Self::Bytes(b) => display_bytes(f, *b),
        }
    }
}

/// Host RAM cap applied only when the host KV tier participates (`HOST_KV_MEMORY_CAP`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "value")]
pub enum HostKvMemoryCapSpec {
    #[default]
    Auto,
    Bytes(u64),
}

impl FromStr for HostKvMemoryCapSpec {
    type Err = PolicyParseError;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(PolicyParseError::Empty {
                option: OPTION_HOST_KV_MEMORY_CAP,
            });
        }
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if trimmed.contains('%') {
            return Err(PolicyParseError::PercentDisallowed {
                option: OPTION_HOST_KV_MEMORY_CAP,
                value: text.into(),
                reason: "HOST_KV_MEMORY_CAP must be auto or an explicit byte size (GB or GiB)",
            });
        }
        if has_token_suffix(trimmed).is_some() {
            return Err(PolicyParseError::TokensDisallowed {
                option: OPTION_HOST_KV_MEMORY_CAP,
                value: text.into(),
                allowed: "GB or GiB",
            });
        }
        parse_size_with_units(
            OPTION_HOST_KV_MEMORY_CAP,
            trimmed,
            KV_CAP_UNITS,
            "GB or GiB",
        )
        .map(Self::Bytes)
    }
}

impl fmt::Display for HostKvMemoryCapSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Bytes(b) => display_bytes(f, *b),
        }
    }
}

/// Reuse existing `SPARK_MEMORY_CAP` parsing (`cuteafd_core::memory_policy::Size`).
pub fn parse_spark_memory_cap(text: &str) -> Result<u64, PolicyParseError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(PolicyParseError::Empty {
            option: OPTION_SPARK_MEMORY_CAP,
        });
    }
    let bytes = Size::from_str(trimmed)
        .map(|s| s.0)
        .map_err(|error| PolicyParseError::Size {
            option: OPTION_SPARK_MEMORY_CAP,
            error,
        })?;
    if bytes == 0 {
        return Err(PolicyParseError::InvalidCrossField {
            message: "SPARK_MEMORY_CAP must be positive".into(),
        });
    }
    Ok(bytes)
}

/// Raw string inputs for [`UnifiedPlannerOptions::from_raw`].
#[derive(Debug, Clone, Copy, Default)]
pub struct RawUnifiedPlannerOptions<'a> {
    pub rtx_kv_min_tokens: Option<&'a str>,
    pub rtx_kv_target_tokens: Option<&'a str>,
    pub rtx_expert_pool: Option<&'a str>,
    pub spark_expert_pool: Option<&'a str>,
    pub kv_pool: Option<&'a str>,
    pub spark_memory_cap: Option<&'a str>,
    pub host_kv_memory_cap: Option<&'a str>,
}

/// Validated v11 unified planner options (RFC §2.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnifiedPlannerOptions {
    pub rtx_kv_min_tokens: Option<RtxKvMinTokens>,
    pub rtx_kv_target_tokens: Option<RtxKvTargetTokens>,
    pub rtx_expert_pool: ExpertPoolSpec,
    pub spark_expert_pool: ExpertPoolSpec,
    pub kv_pool: KvPoolSpec,
    pub spark_memory_cap_bytes: Option<u64>,
    pub host_kv_memory_cap: HostKvMemoryCapSpec,
}

impl UnifiedPlannerOptions {
    /// Parse and cross-validate all unified planner options from raw strings.
    pub fn from_raw(raw: RawUnifiedPlannerOptions<'_>) -> Result<Self, PolicyParseError> {
        let options = Self {
            rtx_kv_min_tokens: raw
                .rtx_kv_min_tokens
                .map(RtxKvMinTokens::from_str)
                .transpose()?,
            rtx_kv_target_tokens: raw
                .rtx_kv_target_tokens
                .map(RtxKvTargetTokens::from_str)
                .transpose()?,
            rtx_expert_pool: match raw.rtx_expert_pool {
                Some(s) => ExpertPoolSpec::parse_for(OPTION_RTX_EXPERT_POOL, s)?,
                None => ExpertPoolSpec::Auto,
            },
            spark_expert_pool: match raw.spark_expert_pool {
                Some(s) => ExpertPoolSpec::parse_for(OPTION_SPARK_EXPERT_POOL, s)?,
                None => ExpertPoolSpec::Auto,
            },
            kv_pool: match raw.kv_pool {
                Some(s) => KvPoolSpec::from_str(s)?,
                None => KvPoolSpec::Auto,
            },
            spark_memory_cap_bytes: raw
                .spark_memory_cap
                .map(parse_spark_memory_cap)
                .transpose()?,
            host_kv_memory_cap: match raw.host_kv_memory_cap {
                Some(s) => HostKvMemoryCapSpec::from_str(s)?,
                None => HostKvMemoryCapSpec::Auto,
            },
        };
        options.validate()?;
        Ok(options)
    }

    /// Enforce single-field and cross-field invariants on constructed options.
    pub fn validate(&self) -> Result<(), PolicyParseError> {
        for (option, spec) in [
            (OPTION_RTX_EXPERT_POOL, self.rtx_expert_pool),
            (OPTION_SPARK_EXPERT_POOL, self.spark_expert_pool),
        ] {
            spec.resolve_bytes(option, 0)?;
        }
        let target = self
            .rtx_kv_target_tokens
            .map_or(DEFAULT_RTX_KV_TARGET_TOKENS, |t| t.0);
        if target == 0 {
            return Err(PolicyParseError::InvalidCrossField {
                message: "RTX_KV_TARGET_TOKENS must be positive".into(),
            });
        }
        if let Some(min) = self.rtx_kv_min_tokens {
            if min.0 > target {
                return Err(PolicyParseError::InvalidCrossField {
                    message: format!(
                        "RTX_KV_MIN_TOKENS ({}) exceeds RTX_KV_TARGET_TOKENS ({target})",
                        min.0
                    ),
                });
            }
        }
        if matches!(self.kv_pool, KvPoolSpec::Tokens(0) | KvPoolSpec::Bytes(0)) {
            return Err(PolicyParseError::InvalidCrossField {
                message: "KV_POOL target must be positive".into(),
            });
        }
        if self.spark_memory_cap_bytes == Some(0) {
            return Err(PolicyParseError::InvalidCrossField {
                message: "SPARK_MEMORY_CAP must be positive".into(),
            });
        }
        Ok(())
    }

    /// Resolve `(min_tokens, target_tokens)` for a given model context length.
    pub fn resolved_rtx_kv_bounds(&self, context: u64) -> Result<(u64, u64), PolicyParseError> {
        self.validate()?;
        let target = self
            .rtx_kv_target_tokens
            .map_or(DEFAULT_RTX_KV_TARGET_TOKENS, |t| t.0);
        let min = self
            .rtx_kv_min_tokens
            .map_or_else(|| default_rtx_kv_min_tokens(context, target), |m| m.0);
        if min > target {
            return Err(PolicyParseError::InvalidCrossField {
                message: format!(
                    "RTX_KV_MIN_TOKENS ({min}) exceeds RTX_KV_TARGET_TOKENS ({target})"
                ),
            });
        }
        Ok((min, target))
    }
}

pub use cuteafd_core::expert_cache::backing::{
    SlotClass, SlotCounts, SlotPool, SlotShape, SolvedSlots,
};

/// RTX expert fill strategy across layers, isolated inside
/// `fill_rtx_expert_slots` until `#1755` measures both strategies on V4.1.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FillStrategy {
    /// Fill whole layers to 100% RTX residency in order so completed layers
    /// naturally emit `skip_spark_wave = true`, placing any remaining partial
    /// budget on the frontier layer (default; matches legacy
    /// `RTX_EXPERT_LAYERS` layer-order behavior).
    #[default]
    CompleteLayers,
    /// Spread the RTX expert budget evenly across layers and width classes via
    /// round-robin slot assignment.
    Even,
}

/// One opaque width/size class within a routed layer.
///
/// Slots of one `class_id` (or distinct physical [`SlotClass`]) are
/// non-interchangeable with any other class, enabling exact accounting for
/// ragged packages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WidthClassSpec {
    pub class_id: u32,
    /// Spark EP group whose experts these are (`0` when single group or none),
    /// matching `cuteafd_core::expert_cache::backing::SlotPool::group`.
    /// A nonzero EP group requires an explicit slot_class with group-local TP shapes.
    pub group: usize,
    pub expert_count: usize,
    /// Bytes occupied by one expert slot on EACH RTX card (TP-halved on 2× RTX).
    pub rtx_slot_bytes_per_card: u64,
    /// Bytes occupied by one expert slot on EACH Spark node.
    pub spark_slot_bytes_per_node: u64,
    /// Extra destination/in-flight slots kept free beyond resident `sparks`
    /// (`SlotCounts::free_on_sparks`) when bidirectional migration is active.
    /// Free slots never count toward coverage (`SlotCounts::missing`).
    /// Degenerate endpoints (`100%/0%` and `0%/100%`) and unidirectional mode
    /// keep `0` free slots on Sparks.
    pub in_flight_margin_slots: usize,
    /// Extra destination/in-flight slots kept free beyond resident `cards`
    /// (`SlotCounts::free_on_cards`) when expert transfers are active.
    /// Free slots never count toward coverage (`SlotCounts::missing`).
    /// Degenerate endpoints (`100%/0%` and `0%/100%`) keep `0` free slots on
    /// cards.
    pub free_on_cards_slots: usize,
    /// Optional physical per-rank `SlotShape` descriptors (`alignment`, full
    /// `layout`) for lossless emission of `backing::SlotClass`. When `None`,
    /// uniform shapes are synthesized with `alignment = 1` and
    /// `layout = vec![u64::from(class_id)]`.
    pub slot_class: Option<SlotClass>,
}

impl WidthClassSpec {
    /// Convert this width class into the exact `backing::SlotPool` key.
    pub fn to_slot_pool(&self, layer: usize, rtx_card_count: u64, spark_count: u64) -> SlotPool {
        let class = match &self.slot_class {
            Some(explicit) => explicit.clone(),
            None => {
                let layout = vec![u64::from(self.class_id)];
                SlotClass {
                    cards: vec![
                        SlotShape {
                            bytes: self.rtx_slot_bytes_per_card,
                            alignment: 1,
                            layout: layout.clone(),
                        };
                        rtx_card_count as usize
                    ],
                    sparks: vec![
                        SlotShape {
                            bytes: self.spark_slot_bytes_per_node,
                            alignment: 1,
                            layout,
                        };
                        spark_count as usize
                    ],
                }
            }
        };
        SlotPool {
            layer,
            group: self.group,
            class,
        }
    }
}

/// All width classes belonging to one routed layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerExpertClassSpec {
    pub layer: usize,
    pub classes: Vec<WidthClassSpec>,
}

/// Caller-supplied fixed owner and fixed staging reservations (no circular dry-pass).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FixedReservations {
    pub rtx_fixed_owner_bytes_per_card: u64,
    pub rtx_expert_staging_bytes_per_card: u64,
    pub spark_fixed_owner_bytes_per_node: u64,
    pub spark_expert_staging_bytes_per_node: u64,
    /// Workspace per Spark for bringing experts back into its own packing
    /// (`SolvedSlots::repack_bytes`); charged only in bidirectional mode.
    pub spark_repack_bytes_per_node: u64,
    pub spark_vault_staging_bytes_per_node: u64,
    pub host_fixed_owner_bytes: u64,
    pub host_vault_staging_bytes: u64,
}

/// Inputs to the format-neutral RTX fill and 3-step Spark `auto` policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnifiedPartitionInput {
    pub rtx_card_count: u64,
    pub rtx_card_available_bytes: u64,
    /// Optional native KV index ceiling on RTX (in tokens).
    pub rtx_kv_index_limit: Option<u64>,
    pub spark_count: u64,
    pub spark_available_bytes_per_node: u64,
    pub host_available_bytes: u64,
    /// Separate per-tier KV layouts so RTX, Spark, and Host may differ.
    pub bytes_per_kv_token_rtx_per_card: u64,
    pub bytes_per_kv_token_spark_per_node: u64,
    pub bytes_per_kv_token_host: u64,
    pub concurrency: u64,
    pub max_context: u64,
    pub fill_strategy: FillStrategy,
    pub layers: Vec<LayerExpertClassSpec>,
    pub fixed: FixedReservations,
    pub options: UnifiedPlannerOptions,
}

/// Expert migration mode chosen from resolved slot coverage and policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransferMode {
    /// Degenerate endpoint (`100% RTX / 0% Spark` or `0% RTX / 100% Spark`).
    None,
    /// Canonical `100%` Spark backing with O(1) clean RTX discard.
    Unidirectional,
    /// Partial Spark backing (`Spark < 100%`): joint coverage + in-flight margin.
    Bidirectional,
}

/// Planned slot allocation for one `(layer, width_class)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WidthClassAllocation {
    pub class_id: u32,
    pub group: usize,
    pub expert_count: usize,
    pub rtx_slots: usize,
    pub spark_slots: usize,
    pub free_on_cards: usize,
    pub free_on_sparks: usize,
    pub required_margin_slots: usize,
}

/// Planned per-layer residency output, including naturally emergent `skip_spark_wave`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerPartition {
    pub layer: usize,
    pub classes: Vec<WidthClassAllocation>,
    /// `true` iff every width class in this layer has `rtx_slots == expert_count`.
    pub skip_spark_wave: bool,
}

/// Output of Phase 1 (`plan_rtx_fill`, RFC §2.2.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtxFillPlan {
    pub rtx_kv_min_tokens: u64,
    pub rtx_kv_target_tokens: u64,
    pub rtx_kv_tokens: u64,
    pub rtx_kv_degraded_below_target: bool,
    pub rtx_kv_expanded_after_experts: bool,
    pub rtx_kv_bytes_per_card: u64,
    pub rtx_kv_bytes_total: u64,
    /// Peak resident bytes on any card. Spares may peak on a different rank.
    pub rtx_expert_bytes_per_card: u64,
    pub rtx_expert_bytes_total: u64,
    pub rtx_free_slot_bytes_per_card: u64,
    pub rtx_expert_staging_reserved_per_card: u64,
    pub rtx_remaining_bytes_per_card: u64,
    pub model_expert_bytes_rtx_total: u64,
    pub all_experts_on_rtx: bool,
    pub fill_strategy: FillStrategy,
    pub rtx_slots: Vec<Vec<usize>>,
    pub rtx_free_slots: Vec<Vec<usize>>,
}

/// Output of Phase 2 (`plan_spark_auto_partition`, RFC §2.2.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkAutoPartition {
    pub transfer_mode: TransferMode,
    pub used_overlap_fallback: bool,
    pub spark_slots: Vec<Vec<usize>>,
    pub layers: Vec<LayerPartition>,
    /// Immutable format-neutral slot map aligned with `#1774` (`SolvedSlots`).
    pub solved_slots: SolvedSlots,
    /// Maximum charged to any physical Spark rank.
    pub spark_expert_bytes_per_node: u64,
    pub spark_expert_bytes_total: u64,
    pub spark_kv_tokens: u64,
    pub spark_kv_bytes_per_node: u64,
    pub spark_kv_bytes_total: u64,
    pub host_kv_tokens: u64,
    pub host_kv_bytes_total: u64,
    pub pooled_kv_tokens: u64,
    pub spark_free_bytes_per_node: u64,
    pub rtx_expert_staging_bytes: u64,
    pub spark_expert_staging_bytes: u64,
    pub vault_staging_bytes: u64,
    pub spawns_expert_transfer_threads: bool,
    pub spawns_vault_queues: bool,
}

/// Full output of `plan_unified_partition`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnifiedPartitionPlan {
    pub rtx: RtxFillPlan,
    pub spark: SparkAutoPartition,
}

/// Typed errors for unified partitioning and hard coverage checks.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PartitionError {
    #[error(transparent)]
    Policy(#[from] PolicyParseError),
    #[error("invalid partition geometry: {0}")]
    InvalidGeometry(&'static str),
    #[error("arithmetic overflow while computing {0}")]
    Overflow(&'static str),
    #[error("RTX fixed owner + staging ({required_bytes} B/card) exceeds available VRAM ({available_bytes} B/card), missing {missing_gb}")]
    InsufficientRtxFixed {
        required_bytes: u64,
        available_bytes: u64,
        missing_bytes: u64,
        missing_gb: String,
    },
    #[error("RTX_KV_MIN_TOKENS ({min_tokens}) exceeds rtx_kv_index_limit ({index_limit})")]
    KvMinExceedsIndexLimit { min_tokens: u64, index_limit: u64 },
    #[error("RTX VRAM cannot fit RTX_KV_MIN_TOKENS ({min_tokens}): needs {required_bytes_per_card} B/card, has {available_bytes_per_card} B/card, missing {missing_gb} ({missing_bytes_total} B total across {rtx_card_count} card(s))")]
    InsufficientRtxKv {
        min_tokens: u64,
        required_bytes_per_card: u64,
        available_bytes_per_card: u64,
        missing_bytes_per_card: u64,
        missing_bytes_total: u64,
        rtx_card_count: u64,
        missing_gb: String,
    },
    #[error("coverage shortfall at layer {layer} group {group} class {class_id}: {rtx_slots} card and {spark_slots} Spark residents for {expert_count} experts, {free_on_sparks} free Spark slots for margin {required_margin_slots}, missing {missing_slots} slot(s) / {missing_gb} ({missing_bytes} B)")]
    CoverageShortfall {
        layer: usize,
        group: usize,
        free_on_sparks: usize,
        class_id: u32,
        expert_count: usize,
        rtx_slots: usize,
        spark_slots: usize,
        required_margin_slots: usize,
        missing_slots: usize,
        missing_bytes: u64,
        missing_gb: String,
    },
}

fn checked_mul_u64(a: u64, b: u64, what: &'static str) -> Result<u64, PartitionError> {
    a.checked_mul(b).ok_or(PartitionError::Overflow(what))
}

fn checked_add_u64(a: u64, b: u64, what: &'static str) -> Result<u64, PartitionError> {
    a.checked_add(b).ok_or(PartitionError::Overflow(what))
}

fn validate_slot_shapes(
    shapes: &[SlotShape],
    max_slot_bytes: u64,
    bad_align_msg: &'static str,
    oversize_msg: &'static str,
) -> Result<(), PartitionError> {
    for shape in shapes {
        if shape.bytes == 0 || shape.layout.is_empty() {
            return Err(PartitionError::InvalidGeometry("empty slot or layout"));
        }
        if !shape.alignment.is_power_of_two() || shape.bytes % shape.alignment != 0 {
            return Err(PartitionError::InvalidGeometry(bad_align_msg));
        }
        if shape.bytes > max_slot_bytes {
            return Err(PartitionError::InvalidGeometry(oversize_msg));
        }
    }
    Ok(())
}

fn validate_geometry(input: &UnifiedPartitionInput) -> Result<(), PartitionError> {
    if input.rtx_card_count == 0 {
        return Err(PartitionError::InvalidGeometry(
            "rtx_card_count must be > 0",
        ));
    }
    let mut seen = BTreeSet::new();
    let mut layers = BTreeSet::new();
    let mut spark_tp = None;
    if input.layers.is_empty() {
        return Err(PartitionError::InvalidGeometry("empty expert inventory"));
    }
    for layer in &input.layers {
        if layer.classes.is_empty() || !layers.insert(layer.layer) {
            return Err(PartitionError::InvalidGeometry("empty or duplicate layer"));
        }
        for class in &layer.classes {
            let key = class.to_slot_pool(layer.layer, input.rtx_card_count, input.spark_count);
            let sc = &key.class;
            if class.expert_count == 0 || sc.cards.len() != input.rtx_card_count as usize {
                return Err(PartitionError::InvalidGeometry(
                    "empty pool or wrong card TP",
                ));
            }
            let tp = sc.sparks.len();
            let ranks = input.spark_count as usize;
            if *spark_tp.get_or_insert(tp) != tp
                || (if tp == 0 {
                    ranks != 0 || class.group != 0
                } else {
                    ranks % tp != 0 || class.group >= ranks / tp
                })
            {
                return Err(PartitionError::InvalidGeometry(
                    "invalid Spark TP or EP group",
                ));
            }
            validate_slot_shapes(
                &sc.cards,
                class.rtx_slot_bytes_per_card,
                "card alignment must be power of two and divide bytes",
                "slot_class.cards shape bytes exceed rtx_slot_bytes_per_card",
            )?;
            validate_slot_shapes(
                &sc.sparks,
                class.spark_slot_bytes_per_node,
                "Spark alignment must be power of two and divide bytes",
                "slot_class.sparks shape bytes exceed spark_slot_bytes_per_node",
            )?;
            if !seen.insert(key) {
                return Err(PartitionError::InvalidGeometry(
                    "duplicate SlotPool key in layers",
                ));
            }
        }
    }
    Ok(())
}

/// The cluster cap is shared, while VRAM feasibility is per rank.
fn card_strides(class: &WidthClassSpec, cards: usize) -> Vec<u64> {
    match &class.slot_class {
        Some(sc) => sc.cards.iter().map(|s| s.bytes).collect(),
        None => vec![class.rtx_slot_bytes_per_card; cards],
    }
}

fn model_cards(input: &UnifiedPartitionInput) -> Result<(u64, u64), PartitionError> {
    let mut used = vec![0; input.rtx_card_count as usize];
    for c in input.layers.iter().flat_map(|l| &l.classes) {
        for (rank, stride) in used
            .iter_mut()
            .zip(card_strides(c, input.rtx_card_count as usize))
        {
            *rank = checked_add_u64(
                *rank,
                checked_mul_u64(stride, c.expert_count as u64, "card footprint")?,
                "rank footprint",
            )?;
        }
    }
    let total = used
        .iter()
        .try_fold(0, |a, &b| checked_add_u64(a, b, "RTX model total"))?;
    Ok((total, used.into_iter().max().unwrap_or(0)))
}

/// Independent physical rank budgets and one cluster-wide user cap.
/// A slot charges only its EP group, once per TP shard, including spares.
struct SparkBudget {
    used: Vec<u64>,
    total: u64,
    cap: u64,
    per_node: u64,
}

impl SparkBudget {
    fn new(input: &UnifiedPartitionInput, per_node: u64, cap: u64) -> Self {
        Self {
            used: vec![0; input.spark_count as usize],
            total: 0,
            cap,
            per_node,
        }
    }

    fn peak(&self) -> u64 {
        self.used.iter().copied().max().unwrap_or(0)
    }

    fn take(&mut self, pool: &SlotPool, requested: usize) -> Result<usize, PartitionError> {
        let shapes = &pool.class.sparks;
        if shapes.is_empty() {
            return Ok(0);
        }
        let base = pool.group * shapes.len();
        let ranks = &mut self.used[base..base + shapes.len()];
        let stride = shapes.iter().try_fold(0, |sum, s| {
            checked_add_u64(sum, s.bytes, "Spark shard bytes")
        })?;
        let mut count = (requested as u64).min((self.cap - self.total) / stride);
        for (used, shape) in ranks.iter().zip(shapes) {
            count = count.min((self.per_node - *used) / shape.bytes);
        }
        for (used, shape) in ranks.iter_mut().zip(shapes) {
            *used += count * shape.bytes;
        }
        self.total += count * stride;
        Ok(count as usize)
    }
}

fn expert_transfers_disabled_upfront(input: &UnifiedPartitionInput) -> bool {
    input.spark_count == 0
        || input.options.spark_expert_pool.is_explicit_zero()
        || input.options.rtx_expert_pool.is_explicit_zero()
}

fn kv_bytes_to_tokens(bytes: u64, bytes_per_token: u64) -> u64 {
    if bytes_per_token == 0 {
        0
    } else {
        bytes / bytes_per_token
    }
}

struct CardFill {
    cap_reached: bool,
    slots: Vec<Vec<usize>>,
    free: Vec<Vec<usize>>,
    resident_peak: u64,
    resident_total: u64,
    spare_peak: u64,
    peak: u64,
    complete: bool,
}

/// Charge the first resident together with its spare slots. Once the entire
/// pool fits, the same space can hold residents instead. Empty pools cost zero.
fn fill_rtx_expert_slots(
    input: &UnifiedPartitionInput,
    per_card: u64,
    cap: u64,
) -> Result<CardFill, PartitionError> {
    let mut slots = zero_slots(input);
    let mut free = zero_slots(input);
    let cards = input.rtx_card_count as usize;
    let mut used = vec![0u64; cards];
    let mut left = cap;
    let strides: Vec<Vec<_>> = input
        .layers
        .iter()
        .map(|l| l.classes.iter().map(|c| card_strides(c, cards)).collect())
        .collect();
    let even = input.fill_strategy == FillStrategy::Even;
    loop {
        let mut changed = false;
        for (li, layer) in input.layers.iter().enumerate() {
            let mut complete = true;
            for (ci, class) in layer.classes.iter().enumerate() {
                let n = class.expert_count;
                let old = slots[li][ci];
                if old == n {
                    continue;
                }
                let paid = old + free[li][ci];
                let rank_bytes = &strides[li][ci];
                let stride = rank_bytes
                    .iter()
                    .try_fold(0, |a, &b| checked_add_u64(a, b, "card slot"))?;
                if stride == 0 {
                    slots[li][ci] = n;
                    changed = true;
                    continue;
                }
                let mut extra = (left / stride).min((n - paid) as u64);
                for (&b, &have) in rank_bytes.iter().zip(&used) {
                    if b != 0 {
                        extra = extra.min((per_card - have) / b);
                    }
                }
                let affordable = paid + extra as usize;
                let reserve = if expert_transfers_disabled_upfront(input) {
                    0
                } else {
                    class.free_on_cards_slots
                };
                let target = if even { old + 1 } else { n };
                let (resident, spare) = if affordable == n && target.saturating_add(reserve) >= n {
                    (n, 0)
                } else {
                    let count = target.min(affordable.saturating_sub(reserve));
                    (count, if count > 0 { reserve } else { 0 })
                };
                complete &= resident == n;
                if resident == old {
                    continue;
                }
                let debit = (resident + spare - paid) as u64;
                left -= debit * stride;
                for (&b, have) in rank_bytes.iter().zip(&mut used) {
                    *have += debit * b;
                }
                slots[li][ci] = resident;
                free[li][ci] = spare;
                changed = true;
            }
            if !even && !complete {
                break;
            }
        }
        if !even || !changed {
            break;
        }
    }
    let mut spare = vec![0u64; cards];
    for (row, classes) in free.iter().zip(strides) {
        for (&count, widths) in row.iter().zip(classes) {
            for (rank, b) in spare.iter_mut().zip(widths) {
                *rank += count as u64 * b;
            }
        }
    }
    let resident: Vec<_> = used.iter().zip(&spare).map(|(u, f)| u - f).collect();
    Ok(CardFill {
        cap_reached: left == 0,
        complete: slots == full_slots(input),
        slots,
        free,
        resident_peak: resident.iter().copied().max().unwrap_or(0),
        resident_total: resident.iter().sum(),
        spare_peak: spare.into_iter().max().unwrap_or(0),
        peak: used.into_iter().max().unwrap_or(0),
    })
}

/// RTX hot KV and expert allocation.
/// 1. Reserve fixed owners.
/// 2. Reserve `RTX_KV_TARGET_TOKENS`, degrading cleanly down to
///    `RTX_KV_MIN_TOKENS` only when VRAM cannot hold the target; fail closed if
///    `RTX_KV_MIN_TOKENS` cannot fit.
/// 3. Account for transfer staging on mixed placements.
///    Reserve `free_on_cards_slots` only for partially resident pools while
///    filling resident RTX slots symmetrically across
///    all RTX cards up to `100%` of routed experts (or the explicit
///    `RTX_EXPERT_POOL` cap) using `fill_rtx_expert_slots`.
/// 4. Only after `100%` of experts fit on RTX (or the explicit cap is reached),
///    expand RTX hot KV with remaining VRAM up to physical VRAM /
///    `rtx_kv_index_limit`.
pub fn plan_rtx_fill(input: &UnifiedPartitionInput) -> Result<RtxFillPlan, PartitionError> {
    validate_geometry(input)?;
    let (rtx_kv_min_tokens, rtx_kv_target_tokens) =
        input.options.resolved_rtx_kv_bounds(input.max_context)?;
    if let Some(limit) = input.rtx_kv_index_limit {
        if rtx_kv_min_tokens > limit {
            return Err(PartitionError::KvMinExceedsIndexLimit {
                min_tokens: rtx_kv_min_tokens,
                index_limit: limit,
            });
        }
    }

    let fixed_per_card = input.fixed.rtx_fixed_owner_bytes_per_card;
    if fixed_per_card > input.rtx_card_available_bytes {
        let missing = fixed_per_card - input.rtx_card_available_bytes;
        return Err(PartitionError::InsufficientRtxFixed {
            required_bytes: fixed_per_card,
            available_bytes: input.rtx_card_available_bytes,
            missing_bytes: missing,
            missing_gb: format_gb(missing),
        });
    }
    let after_fixed_per_card = input.rtx_card_available_bytes - fixed_per_card;

    let bpt_rtx = input.bytes_per_kv_token_rtx_per_card;
    let min_kv_bytes_per_card = checked_mul_u64(rtx_kv_min_tokens, bpt_rtx, "rtx min kv bytes")?;
    if min_kv_bytes_per_card > after_fixed_per_card {
        let missing_per_card = min_kv_bytes_per_card - after_fixed_per_card;
        let missing_total = checked_mul_u64(
            missing_per_card,
            input.rtx_card_count,
            "rtx missing kv bytes",
        )?;
        return Err(PartitionError::InsufficientRtxKv {
            min_tokens: rtx_kv_min_tokens,
            required_bytes_per_card: min_kv_bytes_per_card,
            available_bytes_per_card: after_fixed_per_card,
            missing_bytes_per_card: missing_per_card,
            missing_bytes_total: missing_total,
            rtx_card_count: input.rtx_card_count,
            missing_gb: format_gb(missing_total),
        });
    }

    let pool_limit = match input.options.kv_pool {
        KvPoolSpec::Tokens(n) => n,
        KvPoolSpec::Bytes(n) if bpt_rtx > 0 => n / input.rtx_card_count / bpt_rtx,
        _ => u64::MAX,
    };
    if pool_limit < rtx_kv_min_tokens {
        return Err(PartitionError::InvalidGeometry(
            "KV_POOL below RTX token floor",
        ));
    }
    let capped_target = input
        .rtx_kv_index_limit
        .map_or(rtx_kv_target_tokens, |limit| {
            rtx_kv_target_tokens.min(limit)
        })
        .min(pool_limit);
    let initial_kv_tokens = if bpt_rtx == 0 {
        capped_target
    } else {
        capped_target.min(after_fixed_per_card / bpt_rtx)
    };
    let initial_kv_bytes_per_card =
        checked_mul_u64(initial_kv_tokens, bpt_rtx, "rtx initial kv bytes")?;
    let rtx_kv_degraded_below_target = initial_kv_tokens < rtx_kv_target_tokens;

    let mut remaining_per_card = after_fixed_per_card - initial_kv_bytes_per_card;

    let (model_expert_bytes_rtx_total, model_peak) = model_cards(input)?;
    let explicit_cap_total = input
        .options
        .rtx_expert_pool
        .resolve_bytes(OPTION_RTX_EXPERT_POOL, model_expert_bytes_rtx_total)?;
    let cap = explicit_cap_total.unwrap_or(u64::MAX);
    let full_endpoint = input.options.spark_expert_pool.is_auto()
        && model_peak <= remaining_per_card
        && cap >= model_expert_bytes_rtx_total;
    let staging = if full_endpoint || expert_transfers_disabled_upfront(input) {
        0
    } else {
        input.fixed.rtx_expert_staging_bytes_per_card
    };
    // Do not degrade the KV target to stage transfers for an empty card.
    let fill = fill_rtx_expert_slots(input, remaining_per_card.saturating_sub(staging), cap)?;
    let rtx_expert_staging_reserved_per_card = if fill.resident_total == 0 { 0 } else { staging };
    remaining_per_card -= rtx_expert_staging_reserved_per_card + fill.peak;
    let all_experts_on_rtx = fill.complete;
    let rtx_expert_bytes_per_card = fill.resident_peak;
    let rtx_expert_bytes_total = fill.resident_total;
    let rtx_free_slot_bytes_per_card = fill.spare_peak;
    let rtx_slots = fill.slots;
    let rtx_free_slots = fill.free;

    // Expand RTX hot KV only after 100% of experts fit or an explicit cap was reached.
    let mut rtx_kv_tokens = initial_kv_tokens;
    let mut rtx_kv_bytes_per_card = initial_kv_bytes_per_card;
    let mut rtx_kv_expanded_after_experts = false;
    if (all_experts_on_rtx || (explicit_cap_total.is_some() && fill.cap_reached)) && bpt_rtx > 0 {
        let max_extra = (remaining_per_card / bpt_rtx).min(pool_limit - rtx_kv_tokens);
        let allowed_extra = match input.rtx_kv_index_limit {
            Some(limit) => max_extra.min(limit.saturating_sub(rtx_kv_tokens)),
            None => max_extra,
        };
        if allowed_extra > 0 {
            let extra_bytes = checked_mul_u64(allowed_extra, bpt_rtx, "rtx expanded kv bytes")?;
            rtx_kv_tokens = checked_add_u64(rtx_kv_tokens, allowed_extra, "rtx kv tokens")?;
            rtx_kv_bytes_per_card =
                checked_add_u64(rtx_kv_bytes_per_card, extra_bytes, "rtx kv bytes")?;
            remaining_per_card -= extra_bytes;
            rtx_kv_expanded_after_experts = true;
        }
    }

    let rtx_kv_bytes_total =
        checked_mul_u64(rtx_kv_bytes_per_card, input.rtx_card_count, "rtx kv total")?;
    Ok(RtxFillPlan {
        rtx_kv_min_tokens,
        rtx_kv_target_tokens,
        rtx_kv_tokens,
        rtx_kv_degraded_below_target,
        rtx_kv_expanded_after_experts,
        rtx_kv_bytes_per_card,
        rtx_kv_bytes_total,
        rtx_expert_bytes_per_card,
        rtx_expert_bytes_total,
        rtx_free_slot_bytes_per_card,
        rtx_expert_staging_reserved_per_card,
        rtx_remaining_bytes_per_card: remaining_per_card,
        model_expert_bytes_rtx_total,
        all_experts_on_rtx,
        fill_strategy: input.fill_strategy,
        rtx_slots,
        rtx_free_slots,
    })
}

fn compute_host_kv_budget(input: &UnifiedPartitionInput) -> u64 {
    let available = input
        .host_available_bytes
        .saturating_sub(input.fixed.host_fixed_owner_bytes);
    match input.options.host_kv_memory_cap {
        HostKvMemoryCapSpec::Auto => available,
        HostKvMemoryCapSpec::Bytes(cap) => available.min(cap),
    }
    .saturating_sub(input.fixed.host_vault_staging_bytes)
}

fn compute_step1_kv_needs(input: &UnifiedPartitionInput, rtx: &RtxFillPlan) -> (u64, u64, u64) {
    // Returns (host_kv_tokens_target, host_kv_bytes_target, spark_kv_bytes_per_node_needed)
    let bpt_host = input.bytes_per_kv_token_host;
    let bpt_spark = input.bytes_per_kv_token_spark_per_node;
    let host_budget = compute_host_kv_budget(input);

    match input.options.kv_pool {
        KvPoolSpec::Auto | KvPoolSpec::Tokens(_) => {
            let target_tokens = match input.options.kv_pool {
                KvPoolSpec::Tokens(t) => t,
                _ => DEFAULT_POOLED_KV_TARGET_TOKENS,
            };
            let missing_tokens = target_tokens.saturating_sub(rtx.rtx_kv_tokens);
            let host_tokens = if bpt_host == 0 {
                0
            } else {
                missing_tokens.min(host_budget / bpt_host)
            };
            let host_bytes = host_tokens.saturating_mul(bpt_host);
            let spark_tokens = missing_tokens.saturating_sub(host_tokens);
            let spark_bytes_per_node = if input.spark_count == 0 {
                0
            } else {
                spark_tokens.saturating_mul(bpt_spark)
            };
            (host_tokens, host_bytes, spark_bytes_per_node)
        }
        KvPoolSpec::Bytes(target_bytes_total) => {
            let missing_bytes = target_bytes_total.saturating_sub(rtx.rtx_kv_bytes_total);
            let host_bytes = if bpt_host == 0 {
                0
            } else {
                let capped = missing_bytes.min(host_budget);
                (capped / bpt_host) * bpt_host
            };
            let host_tokens = kv_bytes_to_tokens(host_bytes, bpt_host);
            let remaining_bytes = missing_bytes.saturating_sub(host_bytes);
            let spark_bytes_per_node = if input.spark_count == 0 || bpt_spark == 0 {
                0
            } else {
                let per_node_raw = remaining_bytes / input.spark_count;
                (per_node_raw / bpt_spark) * bpt_spark
            };
            (host_tokens, host_bytes, spark_bytes_per_node)
        }
    }
}

fn verify_coverage(
    input: &UnifiedPartitionInput,
    rtx_slots: &[Vec<usize>],
    spark_slots: &[Vec<usize>],
    free_on_cards: &[Vec<usize>],
    free_on_sparks: &[Vec<usize>],
    require_margin: bool,
    repack_bytes_per_node: u64,
) -> Result<(Vec<LayerPartition>, SolvedSlots), PartitionError> {
    let mut layers = Vec::with_capacity(input.layers.len());
    let mut pools = BTreeMap::new();
    for (li, layer) in input.layers.iter().enumerate() {
        let mut class_allocs = Vec::with_capacity(layer.classes.len());
        let mut skip_spark_wave = true;
        for (ci, class) in layer.classes.iter().enumerate() {
            let cards = rtx_slots[li][ci];
            let sparks = spark_slots[li][ci];
            let free_cards = free_on_cards[li][ci];
            let free_sparks = free_on_sparks[li][ci];
            let required_margin_slots = if require_margin
                && cards > 0
                && cards < class.expert_count
                && sparks < class.expert_count
            {
                class.in_flight_margin_slots
            } else {
                0
            };
            let counts = SlotCounts {
                experts: class.expert_count,
                cards,
                sparks,
                free_on_cards: free_cards,
                free_on_sparks: free_sparks,
            };
            // Free slots never count toward placing an expert (`SlotCounts::missing`).
            let missing_residents = counts.missing();
            let missing_spark_free = required_margin_slots.saturating_sub(free_sparks);
            let missing_slots = missing_residents.saturating_add(missing_spark_free);
            if missing_slots > 0 {
                let missing_slot_bytes =
                    if input.spark_count > 0 && class.spark_slot_bytes_per_node > 0 {
                        class
                            .to_slot_pool(layer.layer, input.rtx_card_count, input.spark_count)
                            .class
                            .sparks
                            .iter()
                            .try_fold(0, |sum, s| {
                                checked_add_u64(sum, s.bytes, "coverage missing Spark bytes")
                            })?
                    } else {
                        card_strides(class, input.rtx_card_count as usize)
                            .into_iter()
                            .try_fold(0, |a, b| {
                                checked_add_u64(a, b, "coverage missing card bytes")
                            })?
                    };
                let missing_bytes = checked_mul_u64(
                    missing_slots as u64,
                    missing_slot_bytes,
                    "coverage missing bytes",
                )?;
                return Err(PartitionError::CoverageShortfall {
                    group: class.group,
                    free_on_sparks: free_sparks,
                    layer: layer.layer,
                    class_id: class.class_id,
                    expert_count: class.expert_count,
                    rtx_slots: cards,
                    spark_slots: sparks,
                    required_margin_slots,
                    missing_slots,
                    missing_bytes,
                    missing_gb: format_gb(missing_bytes),
                });
            }
            if cards < class.expert_count {
                skip_spark_wave = false;
            }
            pools.insert(
                class.to_slot_pool(layer.layer, input.rtx_card_count, input.spark_count),
                counts,
            );
            class_allocs.push(WidthClassAllocation {
                class_id: class.class_id,
                group: class.group,
                expert_count: class.expert_count,
                rtx_slots: cards,
                spark_slots: sparks,
                free_on_cards: free_cards,
                free_on_sparks: free_sparks,
                required_margin_slots,
            });
        }
        layers.push(LayerPartition {
            layer: layer.layer,
            classes: class_allocs,
            skip_spark_wave,
        });
    }
    // Match the physical handoff: a serialized swap needs a free card slot
    // and an inverse image. Complete Spark backing never performs writeback.
    for counts in pools.values() {
        if counts.cards < counts.experts
            && counts.sparks < counts.experts
            && (counts.free_on_cards == 0 || repack_bytes_per_node == 0)
        {
            return Err(PartitionError::InvalidGeometry(
                "movable pool requires a spare card slot and Spark inverse workspace",
            ));
        }
    }
    let solved = SolvedSlots {
        pools,
        repack_bytes: vec![repack_bytes_per_node; input.spark_count as usize],
    };
    Ok((layers, solved))
}

fn zero_slots(input: &UnifiedPartitionInput) -> Vec<Vec<usize>> {
    input
        .layers
        .iter()
        .map(|l| vec![0; l.classes.len()])
        .collect()
}

fn full_slots(input: &UnifiedPartitionInput) -> Vec<Vec<usize>> {
    input
        .layers
        .iter()
        .map(|l| l.classes.iter().map(|c| c.expert_count).collect())
        .collect()
}

fn finalize_vault_staging(
    input: &UnifiedPartitionInput,
    spark_kv_bytes_per_node: u64,
    host_kv_bytes: u64,
) -> (u64, bool) {
    let spark_vault_active = input.spark_count > 0 && spark_kv_bytes_per_node > 0;
    let host_vault_active = host_kv_bytes > 0;
    if !spark_vault_active && !host_vault_active {
        return (0, false);
    }
    let spark_staging = if spark_vault_active {
        input
            .fixed
            .spark_vault_staging_bytes_per_node
            .saturating_mul(input.spark_count)
    } else {
        0
    };
    let host_staging = if host_vault_active {
        input.fixed.host_vault_staging_bytes
    } else {
        0
    };
    (spark_staging.saturating_add(host_staging), true)
}

/// Isolated 3-step Spark `auto` partition policy (RFC §2.2.3).
///
/// 1. Reserve the `4 Mi` default pooled KV target (`RTX + Spark + Host`), or
///    the explicit `KV_POOL` override.
/// 2. Prefer full backing whenever it fits the KV reservation and user cap.
///    Otherwise place mandatory residents and migration spares first, then
///    fill toward the explicit expert cap or the 25% automatic overlap.
/// 3. Expand the Spark KV vault with remaining Spark RAM up to
///    the explicit target or auto ceiling of 2 * concurrency * max_context, leaving excess
///    Spark RAM free.
///
/// Degenerate endpoints (`100% RTX / 0% Spark` and `0% RTX / 100% Spark`)
/// emit zero expert staging bytes and `spawns_expert_transfer_threads = false`.
/// Zero vault bytes emit `vault_staging_bytes = 0` and
/// `spawns_vault_queues = false`.
pub fn plan_spark_auto_partition(
    input: &UnifiedPartitionInput,
    rtx: &RtxFillPlan,
) -> Result<SparkAutoPartition, PartitionError> {
    validate_geometry(input)?;
    input.options.validate()?;

    for slots in [&rtx.rtx_slots, &rtx.rtx_free_slots] {
        if slots.len() != input.layers.len()
            || slots
                .iter()
                .zip(&input.layers)
                .any(|(row, l)| row.len() != l.classes.len())
        {
            return Err(PartitionError::InvalidGeometry(
                "RTX plan dimensions do not match inventory",
            ));
        }
    }
    if rtx
        .rtx_slots
        .iter()
        .flatten()
        .zip(input.layers.iter().flat_map(|l| &l.classes))
        .any(|(&n, c)| n > c.expert_count)
    {
        return Err(PartitionError::InvalidGeometry(
            "RTX residents exceed inventory",
        ));
    }
    let any_cards = rtx.rtx_slots.iter().flatten().any(|&n| n > 0);
    let all_cards = rtx.rtx_slots == full_slots(input);
    let spark_disabled = input.spark_count == 0
        || input.options.spark_expert_pool.is_explicit_zero()
        || (all_cards && input.options.spark_expert_pool.is_auto());
    let mixed = any_cards && !spark_disabled;
    let expert_staging = if mixed {
        input.fixed.spark_expert_staging_bytes_per_node
    } else {
        0
    };
    let available = if input.spark_count == 0 {
        0
    } else {
        input
            .options
            .spark_memory_cap_bytes
            .unwrap_or(u64::MAX)
            .min(input.spark_available_bytes_per_node)
            .checked_sub(input.fixed.spark_fixed_owner_bytes_per_node)
            .and_then(|n| n.checked_sub(expert_staging))
            .ok_or(PartitionError::InvalidGeometry(
                "Spark fixed owners exceed capacity",
            ))?
    };

    let (host_kv_tokens, host_kv_bytes_total, need) = compute_step1_kv_needs(input, rtx);
    let unit = input.bytes_per_kv_token_spark_per_node;
    let stage = input.fixed.spark_vault_staging_bytes_per_node;
    let ceiling = input
        .concurrency
        .saturating_mul(2)
        .saturating_mul(input.max_context)
        .saturating_mul(unit);
    let auto_kv = input.options.kv_pool.is_auto();
    let vault_cap = if auto_kv { ceiling } else { need };
    let reserve = |avail: u64| {
        let tokens = kv_bytes_to_tokens(need.min(vault_cap).min(avail.saturating_sub(stage)), unit);
        let bytes = tokens * unit;
        if bytes == 0 {
            0
        } else {
            bytes + stage
        }
    };

    let mut full = SparkBudget::new(input, u64::MAX, u64::MAX);
    let mut keys = Vec::new();
    for layer in &input.layers {
        let mut row = Vec::new();
        for class in &layer.classes {
            let key = class.to_slot_pool(layer.layer, input.rtx_card_count, input.spark_count);
            if !spark_disabled && full.take(&key, class.expert_count)? != class.expert_count {
                return Err(PartitionError::Overflow("Spark expert footprint"));
            }
            row.push(key);
        }
        keys.push(row);
    }
    let cap = input
        .options
        .spark_expert_pool
        .resolve_bytes(OPTION_SPARK_EXPERT_POOL, full.total)?
        .unwrap_or(u64::MAX);
    let can_relax_auto_kv = auto_kv && mixed && cap >= full.total && full.peak() <= available;
    let partial = rtx
        .rtx_slots
        .iter()
        .flatten()
        .zip(input.layers.iter().flat_map(|l| &l.classes))
        .any(|(&n, c)| n > 0 && n < c.expert_count);
    // The inverse workspace is dispensable when full backing can replace
    // an otherwise impossible capped plan by shrinking the soft KV target.
    let oversized_inverse = partial && input.fixed.spark_repack_bytes_per_node > available;
    let used_overlap_fallback = mixed
        && (cap < full.total || full.peak() > available - reserve(available))
        && !(can_relax_auto_kv && oversized_inverse);
    let repack = if used_overlap_fallback && partial {
        input.fixed.spark_repack_bytes_per_node
    } else {
        0
    };
    let pool = available
        .checked_sub(repack)
        .ok_or(PartitionError::InvalidGeometry(
            "inverse workspace exceeds Spark capacity",
        ))?;
    // Auto KV can yield to mandatory coverage, never to optional overlap.
    let mut budget = SparkBudget::new(
        input,
        if auto_kv { pool } else { pool - reserve(pool) },
        cap,
    );
    let mut spark_slots = zero_slots(input);
    let mut free_on_sparks = zero_slots(input);
    if !spark_disabled {
        // Allocate residents for every class before reserving destinations.
        // Only the remaining capacity may carry duplicate residents.
        for (li, layer) in input.layers.iter().enumerate() {
            for (ci, class) in layer.classes.iter().enumerate() {
                let requested = if used_overlap_fallback {
                    class.expert_count.saturating_sub(rtx.rtx_slots[li][ci])
                } else {
                    class.expert_count
                };
                spark_slots[li][ci] = budget.take(&keys[li][ci], requested)?;
            }
        }
        if used_overlap_fallback {
            for (li, layer) in input.layers.iter().enumerate() {
                for (ci, class) in layer.classes.iter().enumerate() {
                    let cards = rtx.rtx_slots[li][ci];
                    if cards == 0 || cards == class.expert_count {
                        continue;
                    }
                    // If the reserve itself can hold every missing resident,
                    // the pool is complete and no destination is required.
                    let missing = class.expert_count - spark_slots[li][ci];
                    let free =
                        budget.take(&keys[li][ci], class.in_flight_margin_slots.min(missing))?;
                    if free == missing {
                        spark_slots[li][ci] += free;
                    } else {
                        free_on_sparks[li][ci] = free;
                    }
                }
            }
            // With complete card residency a positive Spark override is the
            // sole source of Spark residents. Honor it before soft auto KV.
            if auto_kv && !all_cards {
                budget.per_node = pool - reserve(pool - budget.peak());
            }
            for (li, layer) in input.layers.iter().enumerate() {
                for (ci, class) in layer.classes.iter().enumerate() {
                    let cards = rtx.rtx_slots[li][ci];
                    let missing = class.expert_count - spark_slots[li][ci];
                    if cards == 0 || (cards == class.expert_count && !all_cards) || missing == 0 {
                        continue;
                    }
                    let free = free_on_sparks[li][ci];
                    let target = if all_cards || cap < full.total {
                        missing
                    } else {
                        class.expert_count.div_ceil(SPARK_OVERLAP_DENOMINATOR)
                    };
                    let extra = budget.take(&keys[li][ci], target.min(missing - free))?;
                    spark_slots[li][ci] += extra;
                    if extra + free == missing {
                        spark_slots[li][ci] += free;
                        free_on_sparks[li][ci] = 0;
                    }
                }
            }
        }
    }

    // A positive override can round down to zero whole slots. Never
    // publish migration storage on what is physically a card-only endpoint.
    if mixed && all_cards && spark_slots.iter().flatten().all(|&n| n == 0) {
        return Err(PartitionError::InvalidGeometry(
            "explicit Spark expert budget cannot place a resident after reservations",
        ));
    }
    let has_movable = rtx
        .rtx_slots
        .iter()
        .flatten()
        .zip(spark_slots.iter().flatten())
        .zip(input.layers.iter().flat_map(|l| &l.classes))
        .any(|((&c, &s), class)| c < class.expert_count && s < class.expert_count);
    let mut repack = if has_movable { repack } else { 0 };
    let verify = |slots: &[Vec<usize>], free: &[Vec<usize>], margin, inverse| {
        verify_coverage(
            input,
            &rtx.rtx_slots,
            slots,
            &rtx.rtx_free_slots,
            free,
            margin,
            inverse,
        )
    };
    let (layers, solved_slots) =
        match verify(&spark_slots, &free_on_sparks, used_overlap_fallback, repack) {
            // Spares and inverse storage can cost more than the card residents
            // saved. Reuse the exact full rank ledger and charge KV only from
            // the space left after those residents, with no migration reserves.
            Err(PartitionError::CoverageShortfall { .. } | PartitionError::InvalidGeometry(_))
                if used_overlap_fallback && can_relax_auto_kv =>
            {
                budget = full;
                repack = 0;
                spark_slots = full_slots(input);
                verify(&spark_slots, &zero_slots(input), false, 0)?
            }
            result => result?,
        };
    let complete = spark_slots == full_slots(input);
    let transfer_mode = if !mixed {
        TransferMode::None
    } else if complete {
        TransferMode::Unidirectional
    } else {
        TransferMode::Bidirectional
    };
    let used_overlap_fallback = used_overlap_fallback && !complete;

    let spark_expert_bytes_per_node = budget.peak();
    // Stage even if the pooled target was already met and only step 3
    // activates the vault. Release the reservation when no token fits.
    let vault = available - repack - spark_expert_bytes_per_node;
    let spark_kv_tokens = if input.spark_count == 0 {
        0
    } else {
        kv_bytes_to_tokens(vault.saturating_sub(stage).min(vault_cap), unit)
    };
    let spark_kv_bytes_per_node = spark_kv_tokens * unit;
    let spark_free_bytes_per_node = if spark_kv_tokens == 0 {
        vault
    } else {
        vault - stage - spark_kv_bytes_per_node
    };
    let (vault_staging_bytes, spawns_vault_queues) =
        finalize_vault_staging(input, spark_kv_bytes_per_node, host_kv_bytes_total);
    let rtx_expert_staging_bytes = if mixed {
        checked_mul_u64(
            rtx.rtx_expert_staging_reserved_per_card,
            input.rtx_card_count,
            "card staging",
        )?
    } else {
        0
    };
    let spark_expert_staging_bytes =
        checked_mul_u64(expert_staging, input.spark_count, "Spark staging")?;

    Ok(SparkAutoPartition {
        transfer_mode,
        used_overlap_fallback,
        spark_slots,
        layers,
        solved_slots,
        spark_expert_bytes_per_node,
        spark_expert_bytes_total: budget.total,
        spark_kv_tokens,
        spark_kv_bytes_per_node,
        spark_kv_bytes_total: checked_mul_u64(
            spark_kv_bytes_per_node,
            input.spark_count,
            "Spark KV total",
        )?,
        host_kv_tokens,
        host_kv_bytes_total,
        pooled_kv_tokens: rtx
            .rtx_kv_tokens
            .saturating_add(spark_kv_tokens)
            .saturating_add(host_kv_tokens),
        spark_free_bytes_per_node,
        rtx_expert_staging_bytes,
        spark_expert_staging_bytes,
        vault_staging_bytes,
        spawns_expert_transfer_threads: mixed,
        spawns_vault_queues,
    })
}

/// Run validation, RTX fill (Phase 1), and 3-step Spark `auto` partition (Phase 2).
pub fn plan_unified_partition(
    input: &UnifiedPartitionInput,
) -> Result<UnifiedPartitionPlan, PartitionError> {
    input.options.validate()?;
    let rtx = plan_rtx_fill(input)?;
    let spark = plan_spark_auto_partition(input, &rtx)?;
    Ok(UnifiedPartitionPlan { rtx, spark })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::placement::expert_cache::handoff::{select, Backing, PhysicalPool};

    fn assert_handoff(plan: &UnifiedPartitionPlan, expected: Backing) {
        let solved: &cuteafd_core::expert_cache::backing::SolvedSlots = &plan.spark.solved_slots;
        let mut offset = 0;
        let physical = solved
            .pools
            .iter()
            .map(|(pool, counts)| {
                let end = offset + counts.experts;
                let cards = pool.class.cards.len();
                let sparks = pool.class.sparks.len();
                let slots = PhysicalPool {
                    experts: (offset..end).collect(),
                    cards: vec![(offset..offset + counts.cards).collect(); cards],
                    sparks: vec![(end - counts.sparks..end).collect(); sparks],
                    free_on_cards: vec![counts.free_on_cards; cards],
                    free_on_sparks: vec![counts.free_on_sparks; sparks],
                    inverse: pool.class.sparks.iter().map(|s| s.bytes).collect(),
                };
                offset = end;
                (pool.clone(), slots)
            })
            .collect();
        assert_eq!(
            select(solved, &physical, &solved.repack_bytes).unwrap(),
            expected
        );
    }

    const GB: u64 = 1_000_000_000;
    const MB: u64 = 1_000_000;
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn class_spec(
        class_id: u32,
        expert_count: usize,
        rtx_slot_bytes_per_card: u64,
        spark_slot_bytes_per_node: u64,
        in_flight_margin_slots: usize,
    ) -> WidthClassSpec {
        WidthClassSpec {
            class_id,
            group: 0,
            expert_count,
            rtx_slot_bytes_per_card,
            spark_slot_bytes_per_node,
            in_flight_margin_slots,
            free_on_cards_slots: 0,
            slot_class: None,
        }
    }

    fn test_fill(
        layers: &[LayerExpertClassSpec],
        budget: u64,
        strategy: FillStrategy,
    ) -> Result<(Vec<Vec<usize>>, u64, bool), PartitionError> {
        let mut input = base_input(layers.to_vec());
        input.fill_strategy = strategy;
        let fill = fill_rtx_expert_slots(&input, budget, u64::MAX)?;
        Ok((fill.slots, fill.resident_peak, fill.complete))
    }

    fn base_input(layers: Vec<LayerExpertClassSpec>) -> UnifiedPartitionInput {
        UnifiedPartitionInput {
            rtx_card_count: 1,
            rtx_card_available_bytes: 96 * GB,
            rtx_kv_index_limit: None,
            spark_count: 4,
            spark_available_bytes_per_node: 100 * GB,
            host_available_bytes: 0,
            bytes_per_kv_token_rtx_per_card: 10_000,
            bytes_per_kv_token_spark_per_node: 2_500,
            bytes_per_kv_token_host: 10_000,
            concurrency: 16,
            max_context: 131_072,
            fill_strategy: FillStrategy::CompleteLayers,
            layers,
            fixed: FixedReservations {
                rtx_fixed_owner_bytes_per_card: 0,
                rtx_expert_staging_bytes_per_card: 256 * MB,
                spark_fixed_owner_bytes_per_node: 0,
                spark_expert_staging_bytes_per_node: 256 * MB,
                spark_repack_bytes_per_node: 0,
                spark_vault_staging_bytes_per_node: 128 * MB,
                host_fixed_owner_bytes: 0,
                host_vault_staging_bytes: 0,
            },
            options: UnifiedPlannerOptions::default(),
        }
    }

    #[test]
    fn constants_match_repo_binary_token_conventions() {
        assert_eq!(AGENTIC_FLOOR_TOKENS, 262_144);
        assert_eq!(DEFAULT_RTX_KV_TARGET_TOKENS, 2_097_152);
        assert_eq!(DEFAULT_POOLED_KV_TARGET_TOKENS, 4_194_304);
        assert_eq!(default_rtx_kv_min_tokens(1_000_000, 2_097_152), 262_144);
        assert_eq!(default_rtx_kv_min_tokens(131_072, 2_097_152), 131_072);
        assert_eq!(default_rtx_kv_min_tokens(1_000_000, 65_536), 65_536);
    }

    #[test]
    fn parse_token_options_valid_and_invalid() {
        assert_eq!(
            "262144".parse::<RtxKvMinTokens>(),
            Ok(RtxKvMinTokens(262_144))
        );
        assert_eq!(" 0 ".parse::<RtxKvMinTokens>(), Ok(RtxKvMinTokens(0)));
        assert_eq!(
            "2097152".parse::<RtxKvTargetTokens>(),
            Ok(RtxKvTargetTokens(2_097_152))
        );
        for bad in [
            "",
            "  ",
            "-1",
            "+10",
            "10%",
            "10GB",
            "10 tokens",
            "1.5",
            "99999999999999999999999",
        ] {
            assert!(
                bad.parse::<RtxKvMinTokens>().is_err(),
                "min should reject {bad:?}"
            );
            assert!(
                bad.parse::<RtxKvTargetTokens>().is_err(),
                "target should reject {bad:?}"
            );
        }
    }

    #[test]
    fn parse_expert_pool_valid_and_invalid() {
        assert_eq!("auto".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Auto));
        assert_eq!(" AUTO ".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Auto));
        assert_eq!(
            "12GB".parse::<ExpertPoolSpec>(),
            Ok(ExpertPoolSpec::Bytes(12 * GB))
        );
        assert_eq!(
            "12.5GB".parse::<ExpertPoolSpec>(),
            Ok(ExpertPoolSpec::Bytes(12_500_000_000))
        );
        assert_eq!(
            "500MB".parse::<ExpertPoolSpec>(),
            Ok(ExpertPoolSpec::Bytes(500 * MB))
        );
        assert_eq!(
            "2GiB".parse::<ExpertPoolSpec>(),
            Ok(ExpertPoolSpec::Bytes(2 * GIB))
        );
        assert_eq!(
            "2.5GiB".parse::<ExpertPoolSpec>(),
            Ok(ExpertPoolSpec::Bytes(5 << 29))
        );
        assert_eq!(
            "3MiB".parse::<ExpertPoolSpec>(),
            Ok(ExpertPoolSpec::Bytes(3 * MIB))
        );
        assert_eq!(
            "0%".parse::<ExpertPoolSpec>(),
            Ok(ExpertPoolSpec::Percent(0))
        );
        assert_eq!(
            "100%".parse::<ExpertPoolSpec>(),
            Ok(ExpertPoolSpec::Percent(1000000))
        );
        assert_eq!(
            "12.5%".parse::<ExpertPoolSpec>(),
            Ok(ExpertPoolSpec::Percent(125000))
        );
        assert_eq!(
            " 50 % ".parse::<ExpertPoolSpec>(),
            Ok(ExpertPoolSpec::Percent(500000))
        );

        // Exact % resolution edge cases.
        assert_eq!(
            ExpertPoolSpec::Percent(0).resolve_bytes(OPTION_RTX_EXPERT_POOL, 100),
            Ok(Some(0))
        );
        assert_eq!(
            ExpertPoolSpec::Percent(290000).resolve_bytes(OPTION_RTX_EXPERT_POOL, 100),
            Ok(Some(29))
        );
        assert_eq!(
            ExpertPoolSpec::Percent(1000000).resolve_bytes(OPTION_RTX_EXPERT_POOL, u64::MAX),
            Ok(Some(u64::MAX))
        );
        assert!(matches!(
            ExpertPoolSpec::Percent(PPM + 1).resolve_bytes(OPTION_SPARK_EXPERT_POOL, 1),
            Err(PolicyParseError::InvalidPercent {
                option: OPTION_SPARK_EXPERT_POOL,
                ..
            })
        ));
        for (text, expected) in [("19.9%", 199), ("33.3%", 333)] {
            let spec: ExpertPoolSpec = text.parse().unwrap();
            assert_eq!(
                spec.resolve_bytes(OPTION_RTX_EXPERT_POOL, 1000),
                Ok(Some(expected))
            );
            assert_eq!(spec.to_string().parse(), Ok(spec));
        }
        assert!("100.000000000000007%".parse::<ExpertPoolSpec>().is_err());
        assert!(matches!(
            "tokens".parse::<KvPoolSpec>(),
            Err(PolicyParseError::InvalidTokens { .. })
        ));
        for n in [1, 12000000, u64::MAX] {
            assert_eq!(
                ExpertPoolSpec::Bytes(n).to_string().parse(),
                Ok(ExpertPoolSpec::Bytes(n))
            );
            assert_eq!(
                KvPoolSpec::Bytes(n).to_string().parse(),
                Ok(KvPoolSpec::Bytes(n))
            );
            assert_eq!(
                HostKvMemoryCapSpec::Bytes(n).to_string().parse(),
                Ok(HostKvMemoryCapSpec::Bytes(n))
            );
        }

        for bad in [
            "",
            "%",
            "NaN%",
            "inf%",
            "-inf%",
            "NaN",
            "inf",
            "-1%",
            "+10%",
            "100.01%",
            "150%",
            "1e2%",
            "10.%",
            ".5%",
            "1.2.3%",
            "10% extra",
            "10GB extra",
            "1.GB",
            "1024",
            "1024B",
            "1TB",
            "99999999999999999999GiB",
            "10 tokens",
        ] {
            assert!(
                bad.parse::<ExpertPoolSpec>().is_err(),
                "should reject {bad:?}"
            );
        }
    }

    #[test]
    fn parse_kv_pool_and_host_cap_reject_percent_and_bad_units() {
        assert_eq!("auto".parse::<KvPoolSpec>(), Ok(KvPoolSpec::Auto));
        assert_eq!(
            "4194304 tokens".parse::<KvPoolSpec>(),
            Ok(KvPoolSpec::Tokens(4_194_304))
        );
        assert_eq!("1 token".parse::<KvPoolSpec>(), Ok(KvPoolSpec::Tokens(1)));
        assert_eq!("16GB".parse::<KvPoolSpec>(), Ok(KvPoolSpec::Bytes(16 * GB)));
        assert_eq!(
            "16GiB".parse::<KvPoolSpec>(),
            Ok(KvPoolSpec::Bytes(16 * GIB))
        );

        let pct_err = "50%".parse::<KvPoolSpec>().unwrap_err();
        assert!(matches!(
            pct_err,
            PolicyParseError::PercentDisallowed { .. }
        ));
        assert!(pct_err.to_string().contains("dual bases"), "{pct_err}");

        for bad in [
            "",
            "4194304",
            "0.5 tokens",
            "-5 tokens",
            "10MB",
            "10MiB",
            "10B",
            "1TB",
            "10GB foo",
            "99999999999999999999GiB",
        ] {
            assert!(
                bad.parse::<KvPoolSpec>().is_err(),
                "KV_POOL should reject {bad:?}"
            );
        }

        assert_eq!(
            "auto".parse::<HostKvMemoryCapSpec>(),
            Ok(HostKvMemoryCapSpec::Auto)
        );
        assert_eq!(
            "32GB".parse::<HostKvMemoryCapSpec>(),
            Ok(HostKvMemoryCapSpec::Bytes(32 * GB))
        );
        assert_eq!(
            "32GiB".parse::<HostKvMemoryCapSpec>(),
            Ok(HostKvMemoryCapSpec::Bytes(32 * GIB))
        );
        assert!(matches!(
            "25%".parse::<HostKvMemoryCapSpec>().unwrap_err(),
            PolicyParseError::PercentDisallowed { .. }
        ));
        assert!(matches!(
            "1000 tokens".parse::<HostKvMemoryCapSpec>().unwrap_err(),
            PolicyParseError::TokensDisallowed { .. }
        ));
        for bad in [
            "",
            "32MB",
            "32MiB",
            "32B",
            "32",
            "1.GB",
            "99999999999999999999GiB",
            "32GBx",
        ] {
            assert!(
                bad.parse::<HostKvMemoryCapSpec>().is_err(),
                "HOST_KV_MEMORY_CAP should reject {bad:?}"
            );
        }
    }

    #[test]
    fn unified_options_cross_field_validation_and_spark_cap() {
        let opts = UnifiedPlannerOptions::from_raw(RawUnifiedPlannerOptions {
            rtx_kv_min_tokens: Some("262144"),
            rtx_kv_target_tokens: Some("2097152"),
            rtx_expert_pool: Some("50%"),
            spark_expert_pool: Some("100%"),
            kv_pool: Some("4194304 tokens"),
            spark_memory_cap: Some("110GiB"),
            host_kv_memory_cap: Some("64GiB"),
        })
        .unwrap();
        assert_eq!(opts.spark_memory_cap_bytes, Some(110 * GIB));
        assert_eq!(
            opts.resolved_rtx_kv_bounds(1_000_000),
            Ok((262_144, 2_097_152))
        );

        // min > target fails closed.
        assert!(UnifiedPlannerOptions::from_raw(RawUnifiedPlannerOptions {
            rtx_kv_min_tokens: Some("3000000"),
            rtx_kv_target_tokens: Some("2097152"),
            ..Default::default()
        })
        .is_err());

        // Zero targets/caps rejected.
        assert!(UnifiedPlannerOptions::from_raw(RawUnifiedPlannerOptions {
            rtx_kv_target_tokens: Some("0"),
            ..Default::default()
        })
        .is_err());
        assert!(UnifiedPlannerOptions::from_raw(RawUnifiedPlannerOptions {
            kv_pool: Some("0 tokens"),
            ..Default::default()
        })
        .is_err());
        assert!(UnifiedPlannerOptions::from_raw(RawUnifiedPlannerOptions {
            spark_memory_cap: Some("0GiB"),
            ..Default::default()
        })
        .is_err());
    }

    #[test]
    fn rtx_fill_order_reserves_target_degrades_to_min_and_fails_below_min() {
        let layers = vec![LayerExpertClassSpec {
            layer: 0,
            classes: vec![class_spec(1, 10, 1 * GB, 1 * GB, 1)],
        }];

        // Normal: 2M target fits (~20.97 GB), experts fit (10 GB), remaining expands KV past 2M.
        let mut input = base_input(layers.clone());
        input.rtx_card_available_bytes = 50 * GB;
        input.rtx_kv_index_limit = Some(3_000_000);
        input.fixed.rtx_expert_staging_bytes_per_card = 0;
        let rtx = plan_rtx_fill(&input).unwrap();
        assert!(!rtx.rtx_kv_degraded_below_target);
        assert!(rtx.all_experts_on_rtx);
        assert!(rtx.rtx_kv_expanded_after_experts);
        assert_eq!(rtx.rtx_kv_tokens, 3_000_000);
        assert_eq!(rtx.rtx_slots, vec![vec![10]]);

        // Partial auto experts: KV stays at 2M target and does NOT expand into leftover sub-slot VRAM.
        input.rtx_card_available_bytes = 20_971_520_000 + 3 * GB + 500 * MB;
        input.rtx_kv_index_limit = None;
        let rtx = plan_rtx_fill(&input).unwrap();
        assert!(!rtx.rtx_kv_degraded_below_target);
        assert!(!rtx.all_experts_on_rtx);
        assert!(!rtx.rtx_kv_expanded_after_experts);
        assert_eq!(rtx.rtx_kv_tokens, DEFAULT_RTX_KV_TARGET_TOKENS);
        assert_eq!(rtx.rtx_slots, vec![vec![3]]);

        // The requested cap exceeds physically available expert VRAM.
        input.options.rtx_expert_pool = ExpertPoolSpec::Bytes(5 * GB);
        let limited = plan_rtx_fill(&input).unwrap();
        assert_eq!(limited.rtx_slots, rtx.rtx_slots);
        assert_eq!(limited.rtx_remaining_bytes_per_card, 500 * MB);
        assert_eq!(limited.rtx_kv_tokens, DEFAULT_RTX_KV_TARGET_TOKENS);
        assert!(!limited.rtx_kv_expanded_after_experts);

        // Explicit RTX_EXPERT_POOL cap reached: remaining VRAM expands hot KV.
        input.rtx_card_available_bytes = 30 * GB;
        input.options.rtx_expert_pool = ExpertPoolSpec::Bytes(2 * GB);
        let rtx = plan_rtx_fill(&input).unwrap();
        assert_eq!(rtx.rtx_slots, vec![vec![2]]);
        assert!(rtx.rtx_kv_expanded_after_experts);
        assert_eq!(rtx.rtx_kv_tokens, 2_800_000);

        // Degradation target -> min when VRAM fits min (1.31 GB for 131_072 ctx) but not 2M (20.97 GB).
        input.options.rtx_expert_pool = ExpertPoolSpec::Auto;
        input.rtx_card_available_bytes = 5 * GB;
        let rtx = plan_rtx_fill(&input).unwrap();
        assert!(rtx.rtx_kv_degraded_below_target);
        assert_eq!(rtx.rtx_kv_tokens, 500_000);
        assert_eq!(rtx.rtx_slots, vec![vec![0]]);

        // Below RTX_KV_MIN_TOKENS fails closed with exact missing GB.
        input.rtx_card_available_bytes = 1 * GB;
        let err = plan_rtx_fill(&input).unwrap_err();
        match err {
            PartitionError::InsufficientRtxKv {
                min_tokens,
                missing_bytes_total,
                ref missing_gb,
                ..
            } => {
                assert_eq!(min_tokens, 131_072);
                assert_eq!(missing_bytes_total, 310_720_000);
                assert_eq!(missing_gb, "0.311 GB");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn spark_auto_unidirectional_then_overlap_bidirectional_and_vault_cap() {
        let layers = vec![LayerExpertClassSpec {
            layer: 0,
            classes: vec![class_spec(0, 100, 500 * MB, 100 * MB, 2)],
        }];
        let mut input = base_input(layers);
        // RTX holds 2M KV (20.97 GB) + 50 experts (25 GB) + 256 MB staging.
        input.rtx_card_available_bytes = 46_227_520_000;
        input.bytes_per_kv_token_spark_per_node = 1_000;
        // Step 1 needs remaining 2M tokens on Spark = 2.097 GB/node; 100% experts = 10 GB/node.
        input.spark_available_bytes_per_node = 50 * GB;
        input.concurrency = 2;
        input.max_context = 2_000_000; // 2*C*ctx = 8M tokens -> 8 GB/node cap, leaving excess free!

        let plan = plan_unified_partition(&input).unwrap();
        assert_handoff(&plan, Backing::Complete);
        assert_eq!(plan.rtx.rtx_slots, vec![vec![50]]);
        assert_eq!(plan.spark.transfer_mode, TransferMode::Unidirectional);
        assert!(!plan.spark.used_overlap_fallback);
        assert_eq!(plan.spark.spark_slots, vec![vec![100]]);
        assert_eq!(plan.spark.solved_slots.repack_bytes, vec![0; 4]);
        assert!(plan.spark.spawns_expert_transfer_threads);
        assert!(plan.spark.spawns_vault_queues);
        assert_eq!(plan.spark.spark_kv_tokens, 8_000_000);
        assert!(plan.spark.spark_free_bytes_per_node > 25 * GB);

        // Tight Spark RAM (cannot fit 100% experts + 4M KV) -> 25% overlap + Bidirectional.
        // With free_on_cards_slots = 2 reserved inside the 25 GB RTX expert budget:
        // RTX holds 48 residents + 2 free_on_cards (no post-hoc mismatch between rtx & solved_slots);
        // 100% - 48% + 25% = 77% => 77 Spark residents + 2 free_on_sparks.
        input.layers[0].classes[0].free_on_cards_slots = 2;
        input.spark_available_bytes_per_node = 10 * GB; // Even full backing cannot fit after staging.
        assert!(matches!(
            plan_unified_partition(&input),
            Err(PartitionError::InvalidGeometry(_))
        ));
        input.fixed.spark_repack_bytes_per_node = 100 * MB;
        let mut no_spare = input.clone();
        no_spare.layers[0].classes[0].free_on_cards_slots = 0;
        assert!(matches!(
            plan_unified_partition(&no_spare),
            Err(PartitionError::InvalidGeometry(_))
        ));
        input.spark_available_bytes_per_node = 10_500 * MB;
        let plan = plan_unified_partition(&input).unwrap();
        assert_handoff(&plan, Backing::Capped);
        assert_eq!(plan.spark.transfer_mode, TransferMode::Bidirectional);
        assert!(plan.spark.used_overlap_fallback);
        assert_eq!(plan.rtx.rtx_slots, vec![vec![48]]);
        assert_eq!(plan.rtx.rtx_free_slots, vec![vec![2]]);
        assert_eq!(plan.rtx.rtx_free_slot_bytes_per_card, 1_000 * MB);
        assert_eq!(plan.spark.spark_slots, vec![vec![77]]);
        assert_eq!(plan.spark.layers[0].classes[0].rtx_slots, 48);
        assert_eq!(plan.spark.layers[0].classes[0].free_on_cards, 2);
        assert_eq!(plan.spark.layers[0].classes[0].free_on_sparks, 2);
        assert_eq!(plan.spark.solved_slots.repack_bytes, vec![100 * MB; 4]);
        let counts = plan.spark.solved_slots.pools.values().next().unwrap();
        assert_eq!(counts.missing(), 0);
        assert_eq!(
            (
                counts.cards,
                counts.sparks,
                counts.free_on_cards,
                counts.free_on_sparks
            ),
            (48, 77, 2, 2)
        );

        // An explicit target exceeds the automatic 8M vault ceiling.
        input.spark_available_bytes_per_node = 50 * GB;
        input.options.kv_pool = KvPoolSpec::Tokens(15_000_000);
        for spec in [ExpertPoolSpec::Auto, ExpertPoolSpec::Percent(PPM)] {
            input.options.spark_expert_pool = spec;
            let plan = plan_unified_partition(&input).unwrap();
            assert_eq!(plan.spark.pooled_kv_tokens, 15_000_000);
            assert_eq!(plan.spark.transfer_mode, TransferMode::Unidirectional);
            assert!(!plan.spark.used_overlap_fallback);
            assert_eq!(plan.spark.spark_slots, vec![vec![100]]);
            assert_eq!(plan.spark.layers[0].classes[0].free_on_sparks, 0);
            assert_handoff(&plan, Backing::Complete);
        }
        input.options.spark_expert_pool = ExpertPoolSpec::Percent(900_000);
        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.spark.spark_slots, vec![vec![88]]);
        assert_eq!(plan.spark.layers[0].classes[0].free_on_sparks, 2);
        assert_handoff(&plan, Backing::Capped);

        // Explicit SPARK_EXPERT_POOL override also triggers Bidirectional and caps total Spark slots (58 residents + 2 free = 60).
        input.options.kv_pool = KvPoolSpec::Auto;
        input.options.spark_expert_pool = ExpertPoolSpec::Percent(600000);
        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.spark.transfer_mode, TransferMode::Bidirectional);
        assert!(plan.spark.used_overlap_fallback);
        assert_eq!(plan.spark.spark_slots, vec![vec![58]]);
        assert_eq!(plan.spark.layers[0].classes[0].free_on_sparks, 2);
        let counts = plan.spark.solved_slots.pools.values().next().unwrap();
        assert_eq!(counts.missing(), 0);
        assert_eq!(counts.sparks + counts.free_on_sparks, 60);
    }

    #[test]
    fn ragged_width_classes_do_not_cross_cover_and_report_missing_gb() {
        let layers = vec![
            LayerExpertClassSpec {
                layer: 0,
                classes: vec![class_spec(10, 4, 1 * GB, 1 * GB, 0)],
            },
            LayerExpertClassSpec {
                layer: 1,
                classes: vec![
                    class_spec(20, 4, 1 * GB, 1 * GB, 1),
                    class_spec(21, 4, 2 * GB, 2 * GB, 1),
                ],
            },
        ];
        let mut input = base_input(layers);
        input.bytes_per_kv_token_rtx_per_card = 0;
        input.bytes_per_kv_token_spark_per_node = 0;
        input.fixed = FixedReservations::default();
        // Complete the two narrow pools on cards. Neither needs a Spark
        // margin. Only three of four wider residents fit on Sparks.
        input.rtx_card_available_bytes = 8 * GB;
        input.spark_available_bytes_per_node = 6 * GB;
        input.options.spark_expert_pool = ExpertPoolSpec::Percent(1000000);

        let err = plan_unified_partition(&input).unwrap_err();
        match err {
            PartitionError::CoverageShortfall {
                layer,
                class_id,
                missing_slots,
                missing_bytes,
                ref missing_gb,
                ..
            } => {
                assert_eq!(layer, 1);
                assert_eq!(class_id, 21);
                assert_eq!(missing_slots, 1);
                assert_eq!(missing_bytes, 8 * GB);
                assert_eq!(missing_gb, "8.000 GB");
            }
            other => panic!("unexpected error: {other:?}"),
        }

        // Verify SlotCounts::missing matches backing.rs:58 exactly: free slots do
        // not count toward coverage, and addition saturates on overflow.
        let free_only = SlotCounts {
            experts: 8,
            cards: 2,
            sparks: 5,
            free_on_cards: 2,
            free_on_sparks: 2,
        };
        assert_eq!(free_only.missing(), 1);
        let sat = SlotCounts {
            experts: 64,
            cards: usize::MAX,
            sparks: 1,
            free_on_cards: 0,
            free_on_sparks: 0,
        };
        assert_eq!(sat.missing(), 0);
        assert_eq!(
            SlotCounts {
                experts: 64,
                cards: 16,
                sparks: 47,
                free_on_cards: 2,
                free_on_sparks: 1,
            }
            .missing(),
            1
        );
    }

    #[test]
    fn degenerate_endpoints_and_zero_vault_have_zero_staging_and_threads() {
        let mut cls = class_spec(0, 8, 1 * GB, 1 * GB, 2);
        cls.free_on_cards_slots = 2;
        let layers = vec![LayerExpertClassSpec {
            layer: 0,
            classes: vec![cls],
        }];

        // 100% RTX / 0% Spark (0 Sparks) + 0 vault bytes.
        let mut input = base_input(layers.clone());
        input.spark_count = 0;
        input.bytes_per_kv_token_spark_per_node = 0;
        input.bytes_per_kv_token_host = 0;
        input.rtx_card_available_bytes = 32 * GB;
        input.fixed.spark_repack_bytes_per_node = 64 * MB;
        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.spark.transfer_mode, TransferMode::None);
        assert_eq!(plan.spark.rtx_expert_staging_bytes, 0);
        assert_eq!(plan.spark.spark_expert_staging_bytes, 0);
        assert_eq!(plan.spark.vault_staging_bytes, 0);
        assert_eq!(plan.rtx.rtx_free_slots, vec![vec![0]]);
        assert_handoff(&plan, Backing::CardOnly);
        assert!(plan.spark.solved_slots.repack_bytes.is_empty());
        assert!(!plan.spark.spawns_expert_transfer_threads);
        assert!(!plan.spark.spawns_vault_queues);
        assert!(plan.spark.layers[0].skip_spark_wave);

        // 0% RTX / 100% Spark + 0 vault bytes (margin NOT required on endpoint!).
        let mut input = base_input(layers);
        input.options.rtx_expert_pool = ExpertPoolSpec::Percent(0);
        input.bytes_per_kv_token_spark_per_node = 0;
        input.bytes_per_kv_token_host = 0;
        input.spark_available_bytes_per_node = 8 * GB; // Exact 100%, no margin room.
        input.fixed.spark_repack_bytes_per_node = 64 * MB;
        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.spark.transfer_mode, TransferMode::None);
        assert_eq!(plan.rtx.rtx_slots, vec![vec![0]]);
        assert_eq!(plan.rtx.rtx_free_slots, vec![vec![0]]);
        assert_handoff(&plan, Backing::SparkOnly);
        assert_eq!(plan.spark.spark_slots, vec![vec![8]]);
        assert_eq!(plan.spark.solved_slots.repack_bytes, vec![0; 4]);
        let counts = plan.spark.solved_slots.pools.values().next().unwrap();
        assert_eq!(
            (
                counts.cards,
                counts.sparks,
                counts.free_on_cards,
                counts.free_on_sparks
            ),
            (0, 8, 0, 0)
        );
        assert_eq!(plan.spark.rtx_expert_staging_bytes, 0);
        assert_eq!(plan.spark.spark_expert_staging_bytes, 0);
        assert_eq!(plan.spark.vault_staging_bytes, 0);
        assert!(!plan.spark.spawns_expert_transfer_threads);
        assert!(!plan.spark.spawns_vault_queues);
        assert!(!plan.spark.layers[0].skip_spark_wave);
    }

    #[test]
    fn mixed_complete_and_partial_layers_and_tp2_symmetry() {
        let layers = vec![
            LayerExpertClassSpec {
                layer: 0,
                classes: vec![class_spec(0, 4, 1 * GB, 500 * MB, 1)],
            },
            LayerExpertClassSpec {
                layer: 1,
                classes: vec![class_spec(0, 4, 1 * GB, 500 * MB, 1)],
            },
        ];
        // Model routed expert total across 2 RTX cards = 8 experts * 2 GB = 16 GB.
        // 75% => 12 GB total => 6 GB/card => 6 experts total: layer 0 complete (4/4), layer 1 partial (2/4).
        let mut input = base_input(layers);
        input.rtx_card_count = 2;
        input.rtx_card_available_bytes = 40 * GB;
        input.bytes_per_kv_token_rtx_per_card = 5_000;
        input.fixed = FixedReservations::default();
        input.options.rtx_expert_pool = ExpertPoolSpec::Percent(750000);

        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.rtx.model_expert_bytes_rtx_total, 16 * GB);
        assert_eq!(plan.rtx.rtx_expert_bytes_total, 12 * GB);
        assert_eq!(plan.rtx.rtx_expert_bytes_per_card, 6 * GB);
        assert_eq!(plan.rtx.rtx_slots, vec![vec![4], vec![2]]);
        assert!(plan.spark.layers[0].skip_spark_wave);
        assert!(!plan.spark.layers[1].skip_spark_wave);
    }

    #[test]
    fn step3_only_vault_charges_staging_and_respects_total_pool_limit() {
        let mut input = base_input(vec![LayerExpertClassSpec {
            layer: 0,
            classes: vec![class_spec(0, 1, GB, GB, 0)],
        }]);
        input.spark_available_bytes_per_node =
            input.fixed.spark_vault_staging_bytes_per_node + 5000;
        let plan = plan_unified_partition(&input).unwrap();
        assert!(plan.rtx.rtx_kv_tokens >= DEFAULT_POOLED_KV_TARGET_TOKENS);
        assert_eq!(plan.rtx.rtx_expert_staging_reserved_per_card, 0);
        assert_eq!(plan.spark.spark_kv_tokens, 2);
        assert_eq!(plan.spark.spark_free_bytes_per_node, 0);
        assert_eq!(plan.spark.vault_staging_bytes, 4 * 128 * MB);
        input.spark_available_bytes_per_node -= 5000;
        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.spark.vault_staging_bytes, 0);
        assert_eq!(
            plan.spark.spark_free_bytes_per_node,
            input.spark_available_bytes_per_node
        );
        input.options.kv_pool = KvPoolSpec::Tokens(1_000_000);
        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.spark.pooled_kv_tokens, 1_000_000);
        input.options.kv_pool = KvPoolSpec::Bytes(10 * GB + 9999);
        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.rtx.rtx_kv_tokens, 1_000_000);
        assert_eq!(plan.spark.spark_kv_tokens, 0);
    }

    #[test]
    fn full_backing_can_be_cheaper_than_capped_migration_on_tight_sparks() {
        let mut c = class_spec(1, 4, GB, GB, 1);
        c.free_on_cards_slots = 1;
        let mut input = base_input(
            (0..2)
                .map(|layer| LayerExpertClassSpec {
                    layer,
                    classes: vec![c.clone()],
                })
                .collect(),
        );
        input.fill_strategy = FillStrategy::Even;
        input.rtx_card_available_bytes = DEFAULT_RTX_KV_TARGET_TOKENS * 10_000 + 4 * GB;
        input.spark_available_bytes_per_node = 8 * GB + 500 * MB;
        input.fixed = FixedReservations::default();
        for inverse in [GB, 9 * GB] {
            input.fixed.spark_repack_bytes_per_node = inverse;
            let plan = plan_unified_partition(&input).unwrap();
            assert_eq!(plan.rtx.rtx_slots, vec![vec![1], vec![1]]);
            assert_handoff(&plan, Backing::Complete);
            assert_eq!(plan.spark.transfer_mode, TransferMode::Unidirectional);
            assert!(!plan.spark.used_overlap_fallback);
            assert_eq!(plan.spark.solved_slots.repack_bytes, vec![0; 4]);
            assert!(plan
                .spark
                .solved_slots
                .pools
                .values()
                .all(|c| c.sparks == 4 && c.free_on_sparks == 0));
            assert_eq!(plan.spark.spark_expert_bytes_per_node, 8 * GB);
            assert_eq!(plan.spark.spark_kv_bytes_per_node, 500 * MB);
            assert_eq!(plan.spark.spark_free_bytes_per_node, 0);
        }
        // A hard cap cannot be relaxed even when the physical memory fits.
        input.options.spark_expert_pool = ExpertPoolSpec::Percent(750_000);
        assert!(plan_unified_partition(&input).is_err());
        input.options.spark_expert_pool = ExpertPoolSpec::Auto;
        input.options.kv_pool = KvPoolSpec::Tokens(DEFAULT_POOLED_KV_TARGET_TOKENS);
        assert!(plan_unified_partition(&input).is_err());
    }

    #[test]
    fn positive_spark_override_cannot_create_a_phantom_transfer_path() {
        let mut input = base_input(vec![LayerExpertClassSpec {
            layer: 0,
            classes: vec![class_spec(0, 8, GB, GB, 0)],
        }]);
        input.options.spark_expert_pool = ExpertPoolSpec::Bytes(MB);
        input.fixed.spark_repack_bytes_per_node = GB;
        assert!(matches!(
            plan_unified_partition(&input),
            Err(PartitionError::InvalidGeometry(_))
        ));
        input.options.spark_expert_pool = ExpertPoolSpec::Percent(500_000);
        let half = plan_unified_partition(&input).unwrap();
        assert_eq!(half.spark.spark_slots, vec![vec![4]]);
        assert_eq!(
            half.spark.spark_expert_bytes_total,
            4 * GB * input.spark_count
        );
        assert_eq!(half.spark.solved_slots.repack_bytes, vec![0; 4]);
        assert_eq!(half.spark.layers[0].classes[0].free_on_sparks, 0);
        assert_handoff(&half, Backing::Capped);
        input.options.spark_expert_pool = ExpertPoolSpec::Percent(PPM);
        input.spark_available_bytes_per_node =
            3 * GB + input.fixed.spark_expert_staging_bytes_per_node;
        let tight = plan_unified_partition(&input).unwrap();
        assert_eq!(tight.spark.spark_slots, vec![vec![3]]);
        assert_eq!(tight.spark.solved_slots.repack_bytes, vec![0; 4]);
        assert_handoff(&tight, Backing::Capped);
        input.options.spark_expert_pool = ExpertPoolSpec::Bytes(0);
        let plan = plan_unified_partition(&input).unwrap();
        assert_handoff(&plan, Backing::CardOnly);
        assert_eq!(plan.spark.transfer_mode, TransferMode::None);
    }

    #[test]
    fn complete_backing_drops_inverse_workspace_even_after_override() {
        let mut input = base_input(vec![LayerExpertClassSpec {
            layer: 0,
            classes: vec![class_spec(0, 8, GB, GB, 0)],
        }]);
        input.options.rtx_expert_pool = ExpertPoolSpec::Percent(250000);
        input.options.spark_expert_pool = ExpertPoolSpec::Percent(1000000);
        input.fixed.spark_repack_bytes_per_node = GB;
        let plan = plan_unified_partition(&input).unwrap();
        assert_handoff(&plan, Backing::Complete);
        assert_eq!(plan.spark.transfer_mode, TransferMode::Unidirectional);
        assert_eq!(plan.spark.solved_slots.repack_bytes, vec![0; 4]);
    }

    #[test]
    fn tight_endpoints_keep_hot_kv_and_do_not_charge_transfer_staging() {
        let mut input = base_input(vec![LayerExpertClassSpec {
            layer: 0,
            classes: vec![class_spec(1, 4, GB, GB, 1)],
        }]);
        input.fixed.rtx_expert_staging_bytes_per_card = 2 * GB;
        input.fixed.spark_expert_staging_bytes_per_node = 0;
        input.spark_available_bytes_per_node = 4 * GB;
        input.options.rtx_kv_min_tokens = Some(RtxKvMinTokens(100_000));
        for tokens in [100_000, 1_000_000, DEFAULT_RTX_KV_TARGET_TOKENS] {
            input.rtx_card_available_bytes = tokens * 10_000;
            let plan = plan_unified_partition(&input).unwrap();
            assert_handoff(&plan, Backing::SparkOnly);
            assert_eq!(plan.rtx.rtx_kv_tokens, tokens);
            assert_eq!(plan.rtx.rtx_expert_staging_reserved_per_card, 0);
            assert_eq!(plan.spark.spark_kv_tokens, 0);
            assert_eq!(plan.spark.vault_staging_bytes, 0);
        }
        input.rtx_card_available_bytes = DEFAULT_RTX_KV_TARGET_TOKENS * 10_000 + 5 * GB;
        let plan = plan_unified_partition(&input).unwrap();
        assert_handoff(&plan, Backing::CardOnly);
        assert_eq!(
            plan.rtx.rtx_kv_tokens,
            DEFAULT_RTX_KV_TARGET_TOKENS + 100_000
        );
        assert_eq!(plan.rtx.rtx_remaining_bytes_per_card, 0);
        let mut stale = plan.rtx;
        stale.all_experts_on_rtx = false;
        assert_eq!(
            plan_spark_auto_partition(&input, &stale).unwrap(),
            plan.spark
        );

        input.spark_count = 0;
        input.fixed.spark_fixed_owner_bytes_per_node = GB;
        for available in [0, 10 * GB] {
            input.spark_available_bytes_per_node = available;
            let plan = plan_unified_partition(&input).unwrap();
            assert_eq!(plan.spark.spark_free_bytes_per_node, 0);
            assert_handoff(&plan, Backing::CardOnly);
        }
    }

    #[test]
    fn mandatory_coverage_precedes_soft_kv_and_optional_overlap() {
        let mut c = class_spec(2, 10, GB, GB, 1);
        c.free_on_cards_slots = 1;
        let mut input = base_input(vec![LayerExpertClassSpec {
            layer: 7,
            classes: vec![c],
        }]);
        input.fixed = FixedReservations {
            spark_repack_bytes_per_node: GB,
            ..Default::default()
        };
        input.rtx_card_available_bytes = DEFAULT_RTX_KV_TARGET_TOKENS * 10_000 + 6 * GB;
        input.spark_available_bytes_per_node = 8 * GB;
        let plan = plan_unified_partition(&input).unwrap();
        assert_handoff(&plan, Backing::Capped);
        assert_eq!(plan.spark.spark_slots, vec![vec![5]]);
        assert_eq!(plan.spark.spark_expert_bytes_per_node, 6 * GB);
        assert_eq!(plan.spark.spark_kv_bytes_per_node, GB);
        let mut stale = plan.rtx;
        stale.all_experts_on_rtx = true;
        assert_eq!(
            plan_spark_auto_partition(&input, &stale).unwrap(),
            plan.spark
        );
        input.spark_available_bytes_per_node = 6 * GB;
        let err = plan_unified_partition(&input).unwrap_err();
        assert!(matches!(
            err,
            PartitionError::CoverageShortfall {
                layer: 7,
                group: 0,
                class_id: 2,
                free_on_sparks: 0,
                required_margin_slots: 1,
                missing_slots: 1,
                missing_bytes: 4_000_000_000,
                ..
            }
        ));
        assert!(err.to_string().contains("group 0"));
    }

    #[test]
    fn many_layers_reserve_only_active_spares_and_host_cap_includes_staging() {
        let mut c = class_spec(0, 10, GB, GB, 1);
        c.free_on_cards_slots = 1;
        let mut input = base_input(
            (0..60)
                .map(|layer| LayerExpertClassSpec {
                    layer,
                    classes: vec![c.clone()],
                })
                .collect(),
        );
        input.fixed = FixedReservations {
            host_vault_staging_bytes: GB,
            ..Default::default()
        };
        input.host_available_bytes = 100 * GB;
        input.options.host_kv_memory_cap = HostKvMemoryCapSpec::Bytes(2 * GB);
        input.spark_available_bytes_per_node = 700 * GB;
        input.rtx_card_available_bytes = DEFAULT_RTX_KV_TARGET_TOKENS * 10_000 + 5 * GB;
        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.rtx.rtx_expert_bytes_total, 4 * GB);
        assert_eq!(plan.rtx.rtx_free_slot_bytes_per_card, GB);
        assert_eq!(plan.spark.host_kv_bytes_total, GB);
        input.rtx_card_available_bytes += 55 * GB;
        let rtx = plan_rtx_fill(&input).unwrap();
        assert_eq!(rtx.rtx_expert_bytes_total, 60 * GB);
        assert_eq!(rtx.rtx_free_slot_bytes_per_card, 0);
        let zero = [LayerExpertClassSpec {
            layer: 1,
            classes: vec![class_spec(0, usize::MAX, 0, 1, 0)],
        }];
        assert_eq!(
            test_fill(&zero, 0, FillStrategy::Even).unwrap().0,
            vec![vec![usize::MAX]]
        );
    }

    #[test]
    fn asymmetric_card_tp_uses_exact_strides_for_cluster_caps_and_vram() {
        let shape = |bytes| SlotShape {
            bytes,
            alignment: 1,
            layout: vec![1],
        };
        let mut c = class_spec(0, 4, 200, 100, 0);
        c.slot_class = Some(SlotClass {
            cards: vec![shape(200), shape(100)],
            sparks: vec![shape(100); 4],
        });
        let mut input = base_input(vec![LayerExpertClassSpec {
            layer: 0,
            classes: vec![c],
        }]);
        input.rtx_card_count = 2;
        input.fixed = FixedReservations::default();
        input.bytes_per_kv_token_rtx_per_card = 0;
        input.rtx_card_available_bytes = 400;
        input.options.rtx_expert_pool = ExpertPoolSpec::Bytes(600);
        let rtx = plan_rtx_fill(&input).unwrap();
        assert_eq!(rtx.model_expert_bytes_rtx_total, 1200);
        assert_eq!(rtx.rtx_expert_bytes_total, 600);
        assert_eq!(rtx.rtx_slots, vec![vec![2]]);
        assert_eq!(rtx.rtx_remaining_bytes_per_card, 0);
        input.rtx_card_available_bytes = 399;
        assert_eq!(plan_rtx_fill(&input).unwrap().rtx_expert_bytes_total, 300);
    }

    #[test]
    fn spark_memory_cap_bounds_step3_vault_expansion() {
        let layers = vec![LayerExpertClassSpec {
            layer: 0,
            classes: vec![class_spec(0, 4, 1 * GB, 1 * GB, 0)],
        }];
        let mut input = base_input(layers);
        input.rtx_card_available_bytes = 21 * GB; // Holds 2M KV, 0 experts.
        input.bytes_per_kv_token_spark_per_node = 1_000;
        input.spark_available_bytes_per_node = 100 * GB;
        input.options.spark_memory_cap_bytes = Some(10 * GB);
        input.fixed = FixedReservations::default();
        input.concurrency = 16;
        input.max_context = 1_000_000; // 2*C*ctx = 32M tokens > 10 GB cap.

        let plan = plan_unified_partition(&input).unwrap();
        // 10 GB cap - 4 GB experts = 6 GB KV vault = 6,000,000 tokens.
        assert_eq!(plan.spark.spark_expert_bytes_per_node, 4 * GB);
        assert_eq!(plan.spark.spark_kv_bytes_per_node, 6 * GB);
        assert_eq!(plan.spark.spark_kv_tokens, 6_000_000);
        assert_eq!(plan.spark.spark_free_bytes_per_node, 0);
    }

    #[test]
    fn solved_slots_preserves_group_shapes_repack_and_rejects_invalid_geometry() {
        let shape_card = SlotShape {
            bytes: 4096,
            alignment: 256,
            layout: vec![1, 8, 5120],
        };
        let shape_spark = SlotShape {
            bytes: 2048,
            alignment: 256,
            layout: vec![1, 6, 5120],
        };
        // 4 Sparks arranged as 2 EP groups x TP2 => sparks.len() == 2 < spark_count == 4.
        let mut cls_g0 = class_spec(0, 8, 4096, 2048, 1);
        cls_g0.group = 0;
        cls_g0.free_on_cards_slots = 1;
        cls_g0.slot_class = Some(SlotClass {
            cards: vec![shape_card.clone(); 2],
            sparks: vec![shape_spark.clone(); 2],
        });
        let mut cls_g1 = cls_g0.clone();
        cls_g1.group = 1;

        let mut input = base_input(vec![LayerExpertClassSpec {
            layer: 3,
            classes: vec![cls_g0.clone(), cls_g1],
        }]);
        input.rtx_card_count = 2;
        input.spark_count = 4;
        input.bytes_per_kv_token_rtx_per_card = 0;
        input.bytes_per_kv_token_spark_per_node = 0;
        input.fixed = FixedReservations {
            spark_repack_bytes_per_node: 2048,
            ..Default::default()
        };
        input.fill_strategy = FillStrategy::Even;
        input.rtx_card_available_bytes = 40_960;
        input.spark_available_bytes_per_node = 100_000;
        input.options.spark_expert_pool = ExpertPoolSpec::Percent(750_000);
        let plan = plan_unified_partition(&input).unwrap();
        assert_handoff(&plan, Backing::Capped);
        assert_eq!(plan.spark.solved_slots.repack_bytes, vec![2048; 4]);
        assert_eq!(plan.spark.spark_expert_bytes_total, 12 * 2048 * 2);
        assert_eq!(
            plan.spark.spark_free_bytes_per_node,
            100_000 - 2048 - 7 * 2048
        );
        assert_eq!(plan.spark.solved_slots.pools.len(), 2);
        for (pool, c) in &plan.spark.solved_slots.pools {
            assert_eq!(pool.class.cards, vec![shape_card.clone(); 2]);
            assert_eq!(pool.class.sparks, vec![shape_spark.clone(); 2]);
            assert_eq!(
                (c.cards, c.sparks, c.free_on_cards, c.free_on_sparks),
                (4, if pool.group == 0 { 6 } else { 4 }, 1, 1)
            );
        }
        input.rtx_card_available_bytes = 4096;
        let tiny = plan_rtx_fill(&input).unwrap();
        assert_eq!(tiny.rtx_free_slot_bytes_per_card, 0);
        assert_eq!(tiny.rtx_expert_bytes_total, 0);

        // Duplicate SlotPool key rejected.
        let mut dup = input.clone();
        dup.layers[0].classes[1].group = 0;
        assert!(matches!(
            plan_rtx_fill(&dup),
            Err(PartitionError::InvalidGeometry(_))
        ));

        for invalid in 0..5 {
            let mut bad = input.clone();
            let class = &mut bad.layers[0].classes[0];
            let sc = class.slot_class.as_mut().unwrap();
            match invalid {
                0 => class.group = 2,
                1 => sc.sparks.truncate(1),
                2 => sc.sparks[0].layout.clear(),
                3 => sc.sparks[0].bytes = 0,
                _ => {
                    sc.sparks[0].alignment = 3;
                    sc.sparks[0].bytes = 2046;
                }
            }
            assert!(matches!(
                plan_rtx_fill(&bad),
                Err(PartitionError::InvalidGeometry(_))
            ));
        }

        // Unaligned SlotShape rejected.
        let mut unaligned = input;
        unaligned.layers[0].classes[0].slot_class = Some(SlotClass {
            cards: vec![
                SlotShape {
                    bytes: 4095,
                    alignment: 256,
                    layout: vec![1, 8, 5120],
                };
                2
            ],
            sparks: vec![shape_spark; 2],
        });
        assert!(matches!(
            plan_rtx_fill(&unaligned),
            Err(PartitionError::InvalidGeometry(_))
        ));
    }

    #[test]
    fn fill_strategy_complete_layers_vs_even_parity_and_invariants() {
        let layers: Vec<LayerExpertClassSpec> = (0..4)
            .map(|layer| LayerExpertClassSpec {
                layer,
                classes: vec![class_spec(0, 8, 1 * GB, 250 * MB, 1)],
            })
            .collect();

        let (complete, used_c, all_c) =
            test_fill(&layers, 12 * GB, FillStrategy::CompleteLayers).unwrap();
        assert_eq!(complete, vec![vec![8], vec![4], vec![0], vec![0]]);
        assert_eq!((used_c, all_c), (12 * GB, false));

        let (even, used_e, all_e) = test_fill(&layers, 12 * GB, FillStrategy::Even).unwrap();
        assert_eq!(even, vec![vec![3], vec![3], vec![3], vec![3]]);
        assert_eq!((used_e, all_e), (12 * GB, false));
        assert_eq!(used_c, used_e);

        // Ragged frontier: CompleteLayers stops at incomplete layer 0 instead of
        // leaking leftover 1 GB into layer 1; both consume within one max slot (2 GB).
        let ragged = vec![
            LayerExpertClassSpec {
                layer: 0,
                classes: vec![class_spec(0, 2, 2 * GB, 500 * MB, 0)],
            },
            LayerExpertClassSpec {
                layer: 1,
                classes: vec![class_spec(1, 2, 1 * GB, 250 * MB, 0)],
            },
        ];
        let (rc, used_rc, _) = test_fill(&ragged, 3 * GB, FillStrategy::CompleteLayers).unwrap();
        let (re, used_re, _) = test_fill(&ragged, 3 * GB, FillStrategy::Even).unwrap();
        assert_eq!(rc, vec![vec![1], vec![0]]);
        assert_eq!(re, vec![vec![1], vec![1]]);
        assert!(used_rc.abs_diff(used_re) <= 2 * GB);

        // TP2 symmetry, bidirectional margin, free_on_cards, and coverage hold for BOTH strategies.
        let mut base = base_input(layers);
        for l in &mut base.layers {
            l.classes[0].free_on_cards_slots = 1;
        }
        base.rtx_card_count = 2;
        base.bytes_per_kv_token_rtx_per_card = 0;
        base.bytes_per_kv_token_spark_per_node = 0;
        base.fixed = FixedReservations {
            spark_repack_bytes_per_node: MIB,
            ..Default::default()
        };
        base.rtx_card_available_bytes = 15 * GB;
        base.spark_available_bytes_per_node = 16 * GB;
        base.options.spark_expert_pool = ExpertPoolSpec::Percent(812_500);

        for (strategy, expected_skip) in [
            (
                FillStrategy::CompleteLayers,
                vec![true, false, false, false],
            ),
            (FillStrategy::Even, vec![false, false, false, false]),
        ] {
            let mut input = base.clone();
            input.fill_strategy = strategy;
            let plan = plan_unified_partition(&input).unwrap();
            assert_eq!(plan.rtx.fill_strategy, strategy);
            let partial = if strategy == FillStrategy::Even { 4 } else { 1 };
            assert_eq!(plan.rtx.rtx_expert_bytes_per_card, (15 - partial) * GB);
            assert_eq!(plan.rtx.rtx_expert_bytes_total, 2 * (15 - partial) * GB);
            assert_eq!(plan.rtx.rtx_free_slot_bytes_per_card, partial * GB);
            assert_eq!(
                plan.spark
                    .layers
                    .iter()
                    .map(|l| l.skip_spark_wave)
                    .collect::<Vec<_>>(),
                expected_skip
            );
            assert!(plan
                .spark
                .solved_slots
                .pools
                .values()
                .all(|c| c.missing() == 0
                    && c.free_on_cards == usize::from(c.cards > 0 && c.cards < c.experts)
                    && c.free_on_sparks
                        == usize::from(c.cards < c.experts && c.sparks < c.experts)));
        }

        // Degenerate endpoints (100%/0% and 0%/100%) agree identically across strategies.
        for strategy in [FillStrategy::CompleteLayers, FillStrategy::Even] {
            let mut full_rtx = base.clone();
            full_rtx.fill_strategy = strategy;
            full_rtx.spark_count = 0;
            full_rtx.rtx_card_available_bytes = 40 * GB;
            let p_full = plan_unified_partition(&full_rtx).unwrap();
            assert_eq!(p_full.spark.transfer_mode, TransferMode::None);
            assert_eq!(p_full.rtx.rtx_slots, vec![vec![8]; 4]);
            assert!(p_full.spark.layers.iter().all(|l| l.skip_spark_wave));

            let mut full_spark = base.clone();
            full_spark.fill_strategy = strategy;
            full_spark.options.rtx_expert_pool = ExpertPoolSpec::Percent(0);
            full_spark.options.spark_expert_pool = ExpertPoolSpec::Auto;
            full_spark.spark_available_bytes_per_node = 8 * GB;
            let p_spark = plan_unified_partition(&full_spark).unwrap();
            assert_eq!(p_spark.spark.transfer_mode, TransferMode::None);
            assert_eq!(p_spark.rtx.rtx_slots, vec![vec![0]; 4]);
            assert_eq!(p_spark.spark.spark_slots, vec![vec![8]; 4]);
        }
    }

    #[test]
    fn reproduces_repo_shipped_layout_geometries() {
        // Fixture 1: rust/crates/cuteafd-loader-placement/src/placement/tests.rs:2008-2028
        // (`kv_max_grows_the_automatic_pool_after_the_onboarded_layout_is_fixed`):
        // 1x RTX, 40 GiB free, 2 layers, 4 Sparks, 1 GiB/layer resident + 256 MiB staging +
        // 256 MiB expert workspace, UNIT = 4 MiB / 256 tokens = 16_384 B/token.
        const UNIT_BYTES_PER_TOKEN: u64 = (4 * MIB) / 256;
        let f1_layers: Vec<LayerExpertClassSpec> = (0..2)
            .map(|layer| LayerExpertClassSpec {
                layer,
                classes: vec![class_spec(0, 1, 1 * GIB, 1 * GIB, 0)],
            })
            .collect();
        let mut f1 = UnifiedPartitionInput {
            rtx_card_count: 1,
            rtx_card_available_bytes: 40 * GIB,
            rtx_kv_index_limit: None,
            spark_count: 4,
            spark_available_bytes_per_node: 100 * GIB,
            host_available_bytes: 0,
            bytes_per_kv_token_rtx_per_card: UNIT_BYTES_PER_TOKEN,
            bytes_per_kv_token_spark_per_node: 0,
            bytes_per_kv_token_host: 0,
            concurrency: 16,
            max_context: 131_072,
            fill_strategy: FillStrategy::CompleteLayers,
            layers: f1_layers,
            fixed: FixedReservations {
                rtx_fixed_owner_bytes_per_card: GIB / 2, // legacy fixed expert_workspace + staging for parity
                rtx_expert_staging_bytes_per_card: 0,
                ..Default::default()
            },
            options: UnifiedPlannerOptions::default(),
        };
        let p1 = plan_unified_partition(&f1).unwrap();
        assert_eq!(p1.rtx.rtx_slots, vec![vec![1], vec![1]]);
        assert!(p1.rtx.all_experts_on_rtx);
        assert!(p1.rtx.rtx_kv_expanded_after_experts);
        assert_eq!(p1.rtx.rtx_kv_tokens, 9_600 * 256); // 2_457_600 tokens, exact match.
        assert!(p1.spark.layers.iter().all(|l| l.skip_spark_wave));
        assert_eq!(p1.spark.transfer_mode, TransferMode::None);

        // With GPU_RESERVE = 1 GiB (placement/tests.rs:2025-2027).
        f1.rtx_card_available_bytes = 39 * GIB;
        let p1_res = plan_unified_partition(&f1).unwrap();
        assert_eq!(p1_res.rtx.rtx_kv_tokens, 9_344 * 256); // 2_392_064 tokens, exact match.

        // Fixture 2: rust/crates/cuteafd-loader-placement/src/placement/tests.rs:566-600
        // (`tp2_auto_and_fixed_use_the_tighter_rank`):
        // 2x RTX TP2, 60 layers, 4 Sparks, half = [512 MiB resident, 128 MiB staging],
        // tp2_workspace = [512 MiB, 256 MiB], UNIT = 4 MiB / 256 tokens = 16_384 B/token.
        let f2_layers: Vec<LayerExpertClassSpec> = (0..60)
            .map(|layer| LayerExpertClassSpec {
                layer,
                classes: vec![class_spec(0, 1, GIB / 2, GIB / 2, 0)],
            })
            .collect();
        let mut f2 = UnifiedPartitionInput {
            rtx_card_count: 2,
            rtx_card_available_bytes: 44 * GIB,
            rtx_kv_index_limit: None,
            spark_count: 4,
            spark_available_bytes_per_node: 100 * GIB,
            host_available_bytes: 0,
            bytes_per_kv_token_rtx_per_card: UNIT_BYTES_PER_TOKEN,
            bytes_per_kv_token_spark_per_node: 0,
            bytes_per_kv_token_host: 0,
            concurrency: 16,
            max_context: 131_072,
            fill_strategy: FillStrategy::CompleteLayers,
            layers: f2_layers,
            fixed: FixedReservations {
                rtx_fixed_owner_bytes_per_card: GIB / 2, // tighter rank 0 tp2_workspace
                rtx_expert_staging_bytes_per_card: GIB / 8,
                ..Default::default()
            },
            options: UnifiedPlannerOptions::default(),
        };
        let p2_auto = plan_unified_partition(&f2).unwrap();
        assert_eq!(
            p2_auto
                .spark
                .layers
                .iter()
                .filter(|l| l.skip_spark_wave)
                .count(),
            22
        );
        // Intentional v11 policy difference vs legacy solve() (placement/tests.rs:593):
        // legacy kv_max=None expands into 0.375 GiB sub-layer slack (2_121_728 tokens);
        // v11 plan_rtx_fill holds hot KV at 2 Mi target until 100% of experts fit or
        // an explicit RTX_EXPERT_POOL cap is reached.
        assert_eq!(p2_auto.rtx.rtx_kv_tokens, DEFAULT_RTX_KV_TARGET_TOKENS);
        assert_eq!(p2_auto.rtx.rtx_remaining_bytes_per_card, 3 * GIB / 8);
        assert_eq!(p2_auto.spark.transfer_mode, TransferMode::Unidirectional);
        assert_eq!(p2_auto.spark.solved_slots.pools.len(), 60);
        assert!(p2_auto
            .spark
            .solved_slots
            .pools
            .values()
            .all(|c| c.missing() == 0 && c.sparks == 1));

        // Tighter rank 1 geometry ([48 GiB, 44 GiB], rank 1 workspace = 256 MiB): 23 layers.
        f2.fixed.rtx_fixed_owner_bytes_per_card = GIB / 4;
        let p2_rank1 = plan_unified_partition(&f2).unwrap();
        assert_eq!(
            p2_rank1
                .spark
                .layers
                .iter()
                .filter(|l| l.skip_spark_wave)
                .count(),
            23
        );

        // Explicit 10-layer cap (`Onboard::Layers(10)` -> 10 GiB total across 2 cards = 5 GiB/card):
        // reproduces both 10 onboarded layers and 2_514_944 KV tokens exactly (placement/tests.rs:596-599).
        f2.fixed.rtx_fixed_owner_bytes_per_card = GIB / 2;
        f2.options.rtx_expert_pool = ExpertPoolSpec::Bytes(10 * GIB);
        let p2_fixed = plan_unified_partition(&f2).unwrap();
        assert_eq!(
            p2_fixed
                .spark
                .layers
                .iter()
                .filter(|l| l.skip_spark_wave)
                .count(),
            10
        );
        assert!(p2_fixed.rtx.rtx_kv_expanded_after_experts);
        assert_eq!(
            p2_fixed.rtx.rtx_kv_tokens,
            ((44 * GIB - (GIB / 2 + 10 * (GIB / 2) + GIB / 8)) / (4 * MIB)) * 256
        ); // 2_514_944 tokens, exact match.
    }
}
