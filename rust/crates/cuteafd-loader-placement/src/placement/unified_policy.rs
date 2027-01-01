//! Format-neutral unified planner option parsing and 3-step Spark `auto`
//! partition policy (CuteAFD v11 RFC §1, §2.1, §2.2).
//!
//! This module is intentionally standalone and family-neutral: it exposes typed
//! parsers, validators, and pure partition functions with zero dependency on
//! concrete model families, weight formats (beyond opaque `class_id: u32` and
//! optional physical [`SlotShape`] descriptors), or legacy mode switches.
//!
//! ## Alignment with `#1774` (`cuteafd_core::expert_cache::backing`)
//!
//! Until `#1774` (commit `06c97eaf58`, Merge `#2432`, Wave 204) lands on `dev`,
//! this module mirrors its exact types and invariants locally so downstream
//! builders consume one immutable slot plan with zero post-hoc mutation:
//!
//! | Local mirror | `cuteafd_core::expert_cache::backing` (`06c97eaf58`) |
//! | --- | --- |
//! | [`SlotShape`] (`bytes`, `alignment`, `layout`) | `SlotShape` |
//! | [`SlotClass`] (`cards`, `sparks`) | `SlotClass` |
//! | [`SlotPool`] (`layer`, `group`, `class`) | `SlotPool` |
//! | [`SlotCounts`] (`experts`, `cards`, `sparks`, `free_on_cards`, `free_on_sparks`, `missing()`) | `SlotCounts` |
//! | [`SolvedSlots`] (`pools`, `repack_bytes`) | `SolvedSlots` |
//!
//! Once Merge `#2432` lands, replace the mirror structs below with
//! `pub use cuteafd_core::expert_cache::backing::{SlotClass, SlotCounts, SlotPool, SlotShape, SolvedSlots};`
//! (keeping `Serialize`/`Deserialize` if still required here). All counts,
//! `group` IDs, separate `free_on_cards`/`free_on_sparks` reserves, physical
//! `SlotShape` metadata, `missing()` semantics (`backing.rs:58`), and
//! `repack_bytes` map 1:1 with zero loss.
//!
//! ## Deferred decisions kept intact
//!
//! - `RTX_EXPERT_LAYERS` parsing stays untouched outside this module until
//!   each family's golden comparison runs (`#1775`).
//! - Whether RTX fills complete layers or spreads slots evenly across layers
//!   remains open until `#1755` measures both on V4.1; both live behind the
//!   single isolated [`fill_rtx_expert_slots`] function via [`FillStrategy`].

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
pub const SPARK_OVERLAP_FRACTION: f64 = 0.25;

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
    #[error("{option} value {value:?} cannot use token counts; specify auto or a byte size ({allowed})")]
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
    trimmed.parse::<u64>().map_err(|_| PolicyParseError::Overflow {
        option,
        value: text.into(),
    })
}

fn parse_percent_value(option: &'static str, text: &str) -> Result<f64, PolicyParseError> {
    let trimmed = text.trim();
    let Some(raw_num) = trimmed.strip_suffix('%') else {
        return Err(PolicyParseError::InvalidPercent {
            option,
            value: text.into(),
        });
    };
    let num = raw_num.trim();
    if num.is_empty() {
        return Err(PolicyParseError::InvalidPercent {
            option,
            value: text.into(),
        });
    }
    // Reject signs, exponents, NaN/inf text, leading/trailing dots, and junk.
    let (whole, frac) = match num.split_once('.') {
        Some((w, f)) => {
            if f.is_empty() || f.contains('.') {
                return Err(PolicyParseError::InvalidPercent {
                    option,
                    value: text.into(),
                });
            }
            (w, Some(f))
        }
        None => (num, None),
    };
    if whole.is_empty()
        || !whole.bytes().all(|b| b.is_ascii_digit())
        || frac.is_some_and(|f| !f.bytes().all(|b| b.is_ascii_digit()))
    {
        return Err(PolicyParseError::InvalidPercent {
            option,
            value: text.into(),
        });
    }
    let parsed = num
        .parse::<f64>()
        .map_err(|_| PolicyParseError::InvalidPercent {
            option,
            value: text.into(),
        })?;
    if !parsed.is_finite() || !(0.0..=100.0).contains(&parsed) {
        return Err(PolicyParseError::InvalidPercent {
            option,
            value: text.into(),
        });
    }
    Ok(if parsed == 0.0 { 0.0 } else { parsed })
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
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "value")]
pub enum ExpertPoolSpec {
    #[default]
    Auto,
    Bytes(u64),
    Percent(f64),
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
    pub fn resolve_bytes(self, total_expert_bytes: u64) -> Result<Option<u64>, PolicyParseError> {
        match self {
            Self::Auto => Ok(None),
            Self::Bytes(bytes) => Ok(Some(bytes)),
            Self::Percent(percent) => {
                if !percent.is_finite() || !(0.0..=100.0).contains(&percent) {
                    return Err(PolicyParseError::InvalidPercent {
                        option: OPTION_RTX_EXPERT_POOL,
                        value: format!("{percent}%"),
                    });
                }
                if percent == 0.0 {
                    return Ok(Some(0));
                }
                if percent == 100.0 {
                    return Ok(Some(total_expert_bytes));
                }
                let raw = ((total_expert_bytes as f64) * percent) / 100.0;
                let max = total_expert_bytes as f64;
                let bytes = if raw >= max {
                    total_expert_bytes
                } else {
                    raw.floor() as u64
                };
                Ok(Some(bytes))
            }
        }
    }

    pub fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }

    pub fn is_explicit_zero(self) -> bool {
        match self {
            Self::Auto => false,
            Self::Bytes(b) => b == 0,
            Self::Percent(p) => p == 0.0,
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
            Self::Bytes(bytes) => write!(f, "{bytes}B"),
            Self::Percent(p) => write!(f, "{p}%"),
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
            return parse_u64_tokens(OPTION_KV_POOL, prefix).map(Self::Tokens);
        }
        parse_size_with_units(OPTION_KV_POOL, trimmed, KV_CAP_UNITS, "GB or GiB")
            .map(Self::Bytes)
    }
}

impl fmt::Display for KvPoolSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Tokens(t) => write!(f, "{t} tokens"),
            Self::Bytes(b) => write!(f, "{b}B"),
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
        parse_size_with_units(OPTION_HOST_KV_MEMORY_CAP, trimmed, KV_CAP_UNITS, "GB or GiB")
            .map(Self::Bytes)
    }
}

impl fmt::Display for HostKvMemoryCapSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Bytes(b) => write!(f, "{b}B"),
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
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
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
            if let ExpertPoolSpec::Percent(p) = spec {
                if !p.is_finite() || !(0.0..=100.0).contains(&p) {
                    return Err(PolicyParseError::InvalidPercent {
                        option,
                        value: format!("{p}%"),
                    });
                }
            }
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
        if self.kv_pool == KvPoolSpec::Tokens(0) {
            return Err(PolicyParseError::InvalidCrossField {
                message: "KV_POOL token target must be positive".into(),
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

/// One expert's slot on one TP rank.
///
/// Exact mirror of `cuteafd_core::expert_cache::backing::SlotShape` (`#1774`,
/// commit `06c97eaf58`, landing in Wave 204). Once Wave 204 is in `dev`, swap
/// these mirror types for a direct `use cuteafd_core::expert_cache::backing::*;`
/// with zero downstream count changes.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SlotShape {
    /// From one slot to the next, a multiple of `alignment`. Without guards
    /// and padding that the arena has only once.
    pub bytes: u64,
    pub alignment: u64,
    /// Everything else that two slots must share to take each other's experts,
    /// in an order the format fixes. In full, never a hash.
    pub layout: Vec<u64>,
}

/// Experts of one class can take each other's place, on the cards and on the Sparks.
/// Exact mirror of `cuteafd_core::expert_cache::backing::SlotClass` (`#1774`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SlotClass {
    /// By TP rank of the cards. Their slots may be padded where those of the Sparks are not.
    pub cards: Vec<SlotShape>,
    /// By TP rank within a group of Sparks.
    pub sparks: Vec<SlotShape>,
}

/// Slots that can stand in for each other.
/// Exact mirror of `cuteafd_core::expert_cache::backing::SlotPool` (`#1774`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SlotPool {
    /// As the family counts the layers it pages.
    pub layer: usize,
    /// The group of Sparks (EP rank) whose experts these are, also if the
    /// Sparks hold every expert; `0` if there is one or none.
    pub group: usize,
    pub class: SlotClass,
}

/// How many experts a pool has and where there is room for them. All TP ranks
/// of a side hold the same experts, each its shard, so one number stands for
/// all of them.
///
/// Exact mirror of `cuteafd_core::expert_cache::backing::SlotCounts` (`#1774`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotCounts {
    pub experts: usize,
    /// Residents on the cards.
    pub cards: usize,
    /// Residents on the Sparks.
    pub sparks: usize,
    /// Slots kept free beyond `cards`, for experts on their way to the cards.
    pub free_on_cards: usize,
    /// Slots kept free beyond `sparks`, for experts on their way back.
    pub free_on_sparks: usize,
}

impl SlotCounts {
    /// Experts without a place. Free slots do not count: an expert on its way
    /// needs the place it leaves until it has arrived.
    pub fn missing(&self) -> usize {
        self.experts
            .saturating_sub(self.cards.saturating_add(self.sparks))
    }
}

/// Format-neutral planner output matching `cuteafd_core::expert_cache::backing::SolvedSlots`
/// (`#1774`, commit `06c97eaf58`). Downstream builders check these counts against
/// real layouts and accept or refuse without mutating any count.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolvedSlots {
    pub pools: BTreeMap<SlotPool, SlotCounts>,
    /// By Spark: workspace for bringing experts back into its own packing, one
    /// after the other. No part of any slot.
    pub repack_bytes: Vec<u64>,
}

/// RTX expert fill strategy across layers, isolated inside
/// [`fill_rtx_expert_slots`] until `#1755` measures both strategies on V4.1.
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WidthClassSpec {
    pub class_id: u32,
    /// Spark EP group whose experts these are (`0` when single group or none),
    /// matching `cuteafd_core::expert_cache::backing::SlotPool::group`.
    #[serde(default)]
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
    #[serde(default)]
    pub free_on_cards_slots: usize,
    /// Optional physical per-rank `SlotShape` descriptors (`alignment`, full
    /// `layout`) for lossless emission of `backing::SlotClass`. When `None`,
    /// uniform shapes are synthesized with `alignment = 1` and
    /// `layout = vec![u64::from(class_id)]`.
    #[serde(default)]
    pub slot_class: Option<SlotClass>,
}

impl WidthClassSpec {
    /// Convert this width class into the exact `backing::SlotPool` key.
    pub fn to_slot_pool(
        &self,
        layer: usize,
        rtx_card_count: u64,
        spark_count: u64,
    ) -> SlotPool {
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerExpertClassSpec {
    pub layer: usize,
    pub classes: Vec<WidthClassSpec>,
}

/// Caller-supplied fixed owner and fixed staging reservations (no circular dry-pass).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixedReservations {
    pub rtx_fixed_owner_bytes_per_card: u64,
    pub rtx_expert_staging_bytes_per_card: u64,
    pub spark_fixed_owner_bytes_per_node: u64,
    pub spark_expert_staging_bytes_per_node: u64,
    /// Workspace per Spark for bringing experts back into its own packing
    /// (`SolvedSlots::repack_bytes`); charged only in bidirectional mode.
    #[serde(default)]
    pub spark_repack_bytes_per_node: u64,
    pub spark_vault_staging_bytes_per_node: u64,
    pub host_fixed_owner_bytes: u64,
    pub host_vault_staging_bytes: u64,
}

/// Inputs to the format-neutral RTX fill and 3-step Spark `auto` policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    #[serde(default)]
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparkAutoPartition {
    pub transfer_mode: TransferMode,
    pub used_overlap_fallback: bool,
    pub spark_slots: Vec<Vec<usize>>,
    pub layers: Vec<LayerPartition>,
    /// Immutable format-neutral slot map aligned with `#1774` (`SolvedSlots`).
    pub solved_slots: SolvedSlots,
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    #[error("hard coverage invariant violated at layer {layer} width class {class_id}: rtx_slots ({rtx_slots}) + spark_slots ({spark_slots}) < expert_count ({expert_count}) + required_margin ({required_margin_slots}), missing {missing_slots} slot(s) / {missing_gb} ({missing_bytes} B)")]
    CoverageShortfall {
        layer: usize,
        class_id: u32,
        expert_count: usize,
        rtx_slots: usize,
        spark_slots: usize,
        required_margin_slots: usize,
        missing_slots: usize,
        missing_bytes: u64,
        missing_gb: String,
    },
    #[error("RTX VRAM cannot reserve free_on_cards slots at layer {layer} width class {class_id}: requested {required_slots} free slot(s), missing {missing_slots} slot(s) / {missing_gb} ({missing_bytes} B total across {rtx_card_count} card(s))")]
    InsufficientRtxFreeSlots {
        layer: usize,
        class_id: u32,
        required_slots: usize,
        missing_slots: usize,
        missing_bytes: u64,
        rtx_card_count: u64,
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
        if shape.alignment == 0 || shape.bytes % shape.alignment != 0 {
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
        return Err(PartitionError::InvalidGeometry("rtx_card_count must be > 0"));
    }
    let mut seen = BTreeSet::new();
    for layer in &input.layers {
        for class in &layer.classes {
            if let Some(sc) = &class.slot_class {
                if sc.cards.len() != input.rtx_card_count as usize {
                    return Err(PartitionError::InvalidGeometry(
                        "slot_class.cards length must equal rtx_card_count",
                    ));
                }
                if input.spark_count > 0 && sc.sparks.is_empty() {
                    return Err(PartitionError::InvalidGeometry(
                        "slot_class.sparks must be non-empty when spark_count > 0",
                    ));
                }
                validate_slot_shapes(
                    &sc.cards,
                    class.rtx_slot_bytes_per_card,
                    "slot_class.cards alignment must be positive and divide bytes",
                    "slot_class.cards shape bytes exceed rtx_slot_bytes_per_card",
                )?;
                validate_slot_shapes(
                    &sc.sparks,
                    class.spark_slot_bytes_per_node,
                    "slot_class.sparks alignment must be positive and divide bytes",
                    "slot_class.sparks shape bytes exceed spark_slot_bytes_per_node",
                )?;
            }
            let key = class.to_slot_pool(layer.layer, input.rtx_card_count, input.spark_count);
            if !seen.insert(key) {
                return Err(PartitionError::InvalidGeometry(
                    "duplicate SlotPool key in layers",
                ));
            }
        }
    }
    Ok(())
}

fn total_model_expert_bytes_rtx(input: &UnifiedPartitionInput) -> Result<u64, PartitionError> {
    let mut total = 0u64;
    for layer in &input.layers {
        for class in &layer.classes {
            let per_card = checked_mul_u64(
                class.expert_count as u64,
                class.rtx_slot_bytes_per_card,
                "rtx class expert bytes",
            )?;
            let class_total = checked_mul_u64(per_card, input.rtx_card_count, "rtx model expert bytes")?;
            total = checked_add_u64(total, class_total, "rtx model expert total")?;
        }
    }
    Ok(total)
}

fn total_model_expert_bytes_spark_per_node(
    input: &UnifiedPartitionInput,
) -> Result<u64, PartitionError> {
    let mut total = 0u64;
    for layer in &input.layers {
        for class in &layer.classes {
            let bytes = checked_mul_u64(
                class.expert_count as u64,
                class.spark_slot_bytes_per_node,
                "spark class expert bytes",
            )?;
            total = checked_add_u64(total, bytes, "spark model expert total")?;
        }
    }
    Ok(total)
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

/// Isolated RTX expert fill policy supporting both [`FillStrategy::CompleteLayers`]
/// and [`FillStrategy::Even`] until `#1755` measures both on V4.1.
///
/// Returns `(slots_by_layer_class, used_bytes_per_card, all_experts_on_rtx)`.
pub fn fill_rtx_expert_slots(
    layers: &[LayerExpertClassSpec],
    budget_per_card: u64,
    strategy: FillStrategy,
) -> Result<(Vec<Vec<usize>>, u64, bool), PartitionError> {
    let mut budget_left = budget_per_card;
    let mut used_total = 0u64;
    let mut slots: Vec<Vec<usize>> = layers
        .iter()
        .map(|l| vec![0; l.classes.len()])
        .collect();

    match strategy {
        FillStrategy::CompleteLayers => {
            for (li, layer) in layers.iter().enumerate() {
                let mut layer_complete = true;
                for (ci, class) in layer.classes.iter().enumerate() {
                    let take = if class.rtx_slot_bytes_per_card == 0 {
                        class.expert_count
                    } else {
                        ((budget_left / class.rtx_slot_bytes_per_card) as usize)
                            .min(class.expert_count)
                    };
                    let used = checked_mul_u64(
                        take as u64,
                        class.rtx_slot_bytes_per_card,
                        "rtx allocated class bytes",
                    )?;
                    budget_left -= used;
                    used_total = checked_add_u64(used_total, used, "rtx allocated expert bytes")?;
                    slots[li][ci] = take;
                    if take < class.expert_count {
                        layer_complete = false;
                    }
                }
                // Stop after the frontier layer so earlier layers are complete
                // (`skip_spark_wave = true`) and later layers stay empty.
                if !layer_complete {
                    break;
                }
            }
        }
        FillStrategy::Even => {
            // Round-robin 1 slot per (layer, class) per pass so layers stay balanced.
            loop {
                let mut placed_any = false;
                for (li, layer) in layers.iter().enumerate() {
                    for (ci, class) in layer.classes.iter().enumerate() {
                        if slots[li][ci] >= class.expert_count {
                            continue;
                        }
                        if class.rtx_slot_bytes_per_card > budget_left {
                            continue;
                        }
                        budget_left -= class.rtx_slot_bytes_per_card;
                        used_total = checked_add_u64(
                            used_total,
                            class.rtx_slot_bytes_per_card,
                            "rtx allocated expert bytes",
                        )?;
                        slots[li][ci] += 1;
                        placed_any = true;
                    }
                }
                if !placed_any {
                    break;
                }
            }
        }
    }

    let all_experts_on_rtx = layers.iter().enumerate().all(|(li, layer)| {
        layer
            .classes
            .iter()
            .enumerate()
            .all(|(ci, class)| slots[li][ci] == class.expert_count)
    });
    Ok((slots, used_total, all_experts_on_rtx))
}

fn reserve_rtx_free_slots(
    input: &UnifiedPartitionInput,
    expert_budget_per_card: u64,
) -> Result<(Vec<Vec<usize>>, u64), PartitionError> {
    let zeros = zero_slots(input);
    let mut total_free_bytes = 0u64;
    let mut any_free_slots = false;
    for layer in &input.layers {
        for class in &layer.classes {
            if class.free_on_cards_slots > 0 {
                any_free_slots = true;
            }
            let bytes = checked_mul_u64(
                class.free_on_cards_slots as u64,
                class.rtx_slot_bytes_per_card,
                "rtx free slot bytes",
            )?;
            total_free_bytes = checked_add_u64(total_free_bytes, bytes, "rtx free slot total")?;
        }
    }
    if expert_transfers_disabled_upfront(input) || expert_budget_per_card == 0 || !any_free_slots {
        return Ok((zeros, 0));
    }
    let model_per_card = total_model_expert_bytes_rtx(input)? / input.rtx_card_count;
    if input.options.spark_expert_pool.is_auto() && model_per_card <= expert_budget_per_card {
        // Endpoint 1: 100% RTX / 0% Spark needs no free destination slots.
        return Ok((zeros, 0));
    }

    let mut budget_left = expert_budget_per_card;
    let mut free_slots = zeros;
    let mut reserved_total = 0u64;
    for (li, layer) in input.layers.iter().enumerate() {
        for (ci, class) in layer.classes.iter().enumerate() {
            let req = class.free_on_cards_slots;
            if req == 0 {
                continue;
            }
            let affordable = if class.rtx_slot_bytes_per_card == 0 {
                req
            } else {
                (budget_left / class.rtx_slot_bytes_per_card) as usize
            };
            if affordable < req {
                let missing_slots = req - affordable;
                let missing_per_card = checked_mul_u64(
                    missing_slots as u64,
                    class.rtx_slot_bytes_per_card,
                    "rtx missing free slot bytes per card",
                )?;
                let missing_bytes = checked_mul_u64(
                    missing_per_card,
                    input.rtx_card_count,
                    "rtx missing free slot bytes total",
                )?;
                return Err(PartitionError::InsufficientRtxFreeSlots {
                    layer: layer.layer,
                    class_id: class.class_id,
                    required_slots: req,
                    missing_slots,
                    missing_bytes,
                    rtx_card_count: input.rtx_card_count,
                    missing_gb: format_gb(missing_bytes),
                });
            }
            let used = checked_mul_u64(
                req as u64,
                class.rtx_slot_bytes_per_card,
                "rtx reserved free slot bytes",
            )?;
            budget_left -= used;
            reserved_total = checked_add_u64(reserved_total, used, "rtx free slot total")?;
            free_slots[li][ci] = req;
        }
    }
    debug_assert_eq!(reserved_total, total_free_bytes);
    Ok((free_slots, reserved_total))
}

/// Phase 1: RTX Fill Order (RFC §2.2.2).
///
/// 1. Reserve fixed owners (and fixed staging unless inputs statically specify
///    a transfer-free endpoint).
/// 2. Reserve `RTX_KV_TARGET_TOKENS`, degrading cleanly down to
///    `RTX_KV_MIN_TOKENS` only when VRAM cannot hold the target; fail closed if
///    `RTX_KV_MIN_TOKENS` cannot fit.
/// 3. Reserve any `free_on_cards_slots` inside the RTX expert budget when
///    transfers are active, then fill resident RTX slots symmetrically across
///    all RTX cards up to `100%` of routed experts (or the explicit
///    `RTX_EXPERT_POOL` cap) using [`fill_rtx_expert_slots`].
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

    let rtx_expert_staging_reserved_per_card = if expert_transfers_disabled_upfront(input) {
        0
    } else {
        input.fixed.rtx_expert_staging_bytes_per_card
    };
    let fixed_per_card = checked_add_u64(
        input.fixed.rtx_fixed_owner_bytes_per_card,
        rtx_expert_staging_reserved_per_card,
        "rtx fixed bytes per card",
    )?;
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
        let missing_total =
            checked_mul_u64(missing_per_card, input.rtx_card_count, "rtx missing kv bytes")?;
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

    let capped_target = input
        .rtx_kv_index_limit
        .map_or(rtx_kv_target_tokens, |limit| rtx_kv_target_tokens.min(limit));
    let initial_kv_tokens = if bpt_rtx == 0 {
        capped_target
    } else {
        capped_target.min(after_fixed_per_card / bpt_rtx)
    };
    let initial_kv_bytes_per_card =
        checked_mul_u64(initial_kv_tokens, bpt_rtx, "rtx initial kv bytes")?;
    let rtx_kv_degraded_below_target = initial_kv_tokens < rtx_kv_target_tokens;

    let mut remaining_per_card = after_fixed_per_card - initial_kv_bytes_per_card;

    let model_expert_bytes_rtx_total = total_model_expert_bytes_rtx(input)?;
    let explicit_cap_total = input
        .options
        .rtx_expert_pool
        .resolve_bytes(model_expert_bytes_rtx_total)?;
    let expert_budget_per_card = match explicit_cap_total {
        Some(cap_total) => remaining_per_card.min(cap_total / input.rtx_card_count),
        None => remaining_per_card,
    };

    let (mut rtx_free_slots, mut rtx_free_slot_bytes_per_card) =
        reserve_rtx_free_slots(input, expert_budget_per_card)?;
    let resident_budget_per_card = expert_budget_per_card - rtx_free_slot_bytes_per_card;
    let (rtx_slots, rtx_expert_bytes_per_card, all_experts_on_rtx) =
        fill_rtx_expert_slots(&input.layers, resident_budget_per_card, input.fill_strategy)?;
    let total_rtx_experts: usize = rtx_slots.iter().flat_map(|row| row.iter().copied()).sum();
    if total_rtx_experts == 0 {
        // Endpoint 2 (0% RTX / 100% Spark) carries zero free card slots.
        rtx_free_slots = zero_slots(input);
        rtx_free_slot_bytes_per_card = 0;
    }
    remaining_per_card -= checked_add_u64(
        rtx_expert_bytes_per_card,
        rtx_free_slot_bytes_per_card,
        "rtx expert and free slot bytes",
    )?;

    // Expand RTX hot KV only after 100% of experts fit or an explicit cap was reached.
    let mut rtx_kv_tokens = initial_kv_tokens;
    let mut rtx_kv_bytes_per_card = initial_kv_bytes_per_card;
    let mut rtx_kv_expanded_after_experts = false;
    if (all_experts_on_rtx || explicit_cap_total.is_some()) && bpt_rtx > 0 {
        let max_extra = remaining_per_card / bpt_rtx;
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
    let rtx_expert_bytes_total = checked_mul_u64(
        rtx_expert_bytes_per_card,
        input.rtx_card_count,
        "rtx expert total",
    )?;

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
        .saturating_sub(input.fixed.host_fixed_owner_bytes)
        .saturating_sub(input.fixed.host_vault_staging_bytes);
    match input.options.host_kv_memory_cap {
        HostKvMemoryCapSpec::Auto => available,
        HostKvMemoryCapSpec::Bytes(cap) => available.min(cap),
    }
}

fn compute_step1_kv_needs(
    input: &UnifiedPartitionInput,
    rtx: &RtxFillPlan,
) -> (u64, u64, u64) {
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
                let per_node_raw = remaining_bytes.div_ceil(input.spark_count);
                per_node_raw.div_ceil(bpt_spark).saturating_mul(bpt_spark)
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
            let required_margin_slots = if require_margin {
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
                let missing_slot_bytes = if input.spark_count > 0
                    && class.spark_slot_bytes_per_node > 0
                {
                    checked_mul_u64(
                        class.spark_slot_bytes_per_node,
                        input.spark_count,
                        "coverage missing spark slot bytes",
                    )?
                } else {
                    checked_mul_u64(
                        class.rtx_slot_bytes_per_card,
                        input.rtx_card_count,
                        "coverage missing rtx slot bytes",
                    )?
                };
                let missing_bytes = checked_mul_u64(
                    missing_slots as u64,
                    missing_slot_bytes,
                    "coverage missing bytes",
                )?;
                return Err(PartitionError::CoverageShortfall {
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
    let solved = SolvedSlots {
        pools,
        repack_bytes: vec![repack_bytes_per_node; input.spark_count as usize],
    };
    Ok((layers, solved))
}

fn expand_spark_kv_vault(
    input: &UnifiedPartitionInput,
    rtx: &RtxFillPlan,
    host_kv_tokens: u64,
    host_kv_bytes: u64,
    reserved_spark_kv_bytes_per_node: u64,
    remaining_spark_bytes_per_node: u64,
) -> (u64, u64, u64) {
    // Returns (spark_kv_tokens, spark_kv_bytes_per_node, spark_free_bytes_per_node).
    let bpt_spark = input.bytes_per_kv_token_spark_per_node;
    if input.spark_count == 0 || bpt_spark == 0 {
        return (0, 0, remaining_spark_bytes_per_node);
    }

    let base_tokens = reserved_spark_kv_bytes_per_node / bpt_spark;
    let base_bytes = base_tokens * bpt_spark;
    let mut extra_pool = remaining_spark_bytes_per_node;

    // Step 3 ceiling: min(SPARK_MEMORY_CAP [already applied], 2 * C * max_context).
    let two_c_ctx_ceiling = 2u64
        .saturating_mul(input.concurrency)
        .saturating_mul(input.max_context);
    let mut max_extra_tokens = extra_pool / bpt_spark;
    max_extra_tokens = max_extra_tokens.min(two_c_ctx_ceiling.saturating_sub(base_tokens));

    // Explicit KV_POOL also caps vault expansion so overrides stay exact.
    match input.options.kv_pool {
        KvPoolSpec::Auto => {}
        KvPoolSpec::Tokens(cap_tokens) => {
            let used = rtx.rtx_kv_tokens.saturating_add(host_kv_tokens).saturating_add(base_tokens);
            max_extra_tokens = max_extra_tokens.min(cap_tokens.saturating_sub(used));
        }
        KvPoolSpec::Bytes(cap_bytes_total) => {
            let used = rtx
                .rtx_kv_bytes_total
                .saturating_add(host_kv_bytes)
                .saturating_add(base_bytes.saturating_mul(input.spark_count));
            let remaining_cap = cap_bytes_total.saturating_sub(used);
            let per_node_cap = remaining_cap / input.spark_count;
            max_extra_tokens = max_extra_tokens.min(per_node_cap / bpt_spark);
        }
    }

    let extra_bytes = max_extra_tokens.saturating_mul(bpt_spark);
    extra_pool -= extra_bytes;
    let total_tokens = base_tokens + max_extra_tokens;
    let total_bytes = base_bytes + extra_bytes;
    (total_tokens, total_bytes, extra_pool)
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
/// 2. Fill Spark experts up to `100%` (`TransferMode::Unidirectional`). If
///    Sparks cannot hold `100%` experts + the Step 1 KV reservation, or if the
///    operator overrode `KV_POOL` or `SPARK_EXPERT_POOL`, fall back cleanly to
///    the `25%` overlap target (`min(100%, 100% - RTX% + 25%)`) and activate
///    `TransferMode::Bidirectional` automatically. Explicit
///    `SPARK_EXPERT_POOL` also caps allocated Spark expert bytes.
/// 3. Expand the Spark KV vault with remaining Spark RAM up to
///    `min(SPARK_MEMORY_CAP, 2 * concurrency * max_context)`, leaving excess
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

    let total_rtx_experts: usize = rtx
        .rtx_slots
        .iter()
        .flat_map(|row| row.iter().copied())
        .sum();
    let spark_disabled = input.spark_count == 0
        || input.options.spark_expert_pool.is_explicit_zero()
        || (rtx.all_experts_on_rtx && input.options.spark_expert_pool.is_auto());

    let spark_effective_cap_per_node = input
        .options
        .spark_memory_cap_bytes
        .map_or(input.spark_available_bytes_per_node, |cap| {
            cap.min(input.spark_available_bytes_per_node)
        });
    let spark_after_fixed_per_node = spark_effective_cap_per_node
        .saturating_sub(input.fixed.spark_fixed_owner_bytes_per_node);

    let (host_kv_target_tokens, host_kv_target_bytes, step1_spark_kv_needed_per_node) =
        compute_step1_kv_needs(input, rtx);
    let host_kv_tokens = host_kv_target_tokens;
    let host_kv_bytes_total = host_kv_target_bytes;

    // Endpoint 1: 100% RTX / 0% Spark (or Spark disabled).
    if spark_disabled {
        let spark_slots = zero_slots(input);
        let free_cards = zero_slots(input);
        let free_sparks = zero_slots(input);
        let (layers, solved_slots) = verify_coverage(
            input,
            &rtx.rtx_slots,
            &spark_slots,
            &free_cards,
            &free_sparks,
            false,
            0,
        )?;
        let (spark_kv_tokens, spark_kv_bytes_per_node, spark_free_bytes_per_node) =
            if input.spark_count > 0 && input.bytes_per_kv_token_spark_per_node > 0 {
                let vault_stage = if step1_spark_kv_needed_per_node > 0 {
                    input.fixed.spark_vault_staging_bytes_per_node
                } else {
                    0
                };
                let avail = spark_after_fixed_per_node.saturating_sub(vault_stage);
                let reserved = step1_spark_kv_needed_per_node.min(avail);
                let rem = avail - reserved;
                expand_spark_kv_vault(input, rtx, host_kv_tokens, host_kv_bytes_total, reserved, rem)
            } else {
                (0, 0, spark_after_fixed_per_node)
            };
        let (vault_staging_bytes, spawns_vault_queues) =
            finalize_vault_staging(input, spark_kv_bytes_per_node, host_kv_bytes_total);
        let spark_kv_bytes_total = spark_kv_bytes_per_node.saturating_mul(input.spark_count);
        return Ok(SparkAutoPartition {
            transfer_mode: TransferMode::None,
            used_overlap_fallback: false,
            spark_slots,
            layers,
            solved_slots,
            spark_expert_bytes_per_node: 0,
            spark_expert_bytes_total: 0,
            spark_kv_tokens,
            spark_kv_bytes_per_node,
            spark_kv_bytes_total,
            host_kv_tokens,
            host_kv_bytes_total,
            pooled_kv_tokens: rtx
                .rtx_kv_tokens
                .saturating_add(spark_kv_tokens)
                .saturating_add(host_kv_tokens),
            spark_free_bytes_per_node,
            rtx_expert_staging_bytes: 0,
            spark_expert_staging_bytes: 0,
            vault_staging_bytes,
            spawns_expert_transfer_threads: false,
            spawns_vault_queues,
        });
    }

    let model_spark_expert_bytes_per_node = total_model_expert_bytes_spark_per_node(input)?;
    let model_spark_expert_bytes_total = checked_mul_u64(
        model_spark_expert_bytes_per_node,
        input.spark_count,
        "spark model total bytes",
    )?;
    let explicit_spark_cap_total = input
        .options
        .spark_expert_pool
        .resolve_bytes(model_spark_expert_bytes_total)?;
    let explicit_spark_cap_per_node = explicit_spark_cap_total.map(|c| c / input.spark_count);

    let vault_staging_for_step1 = if step1_spark_kv_needed_per_node > 0 {
        input.fixed.spark_vault_staging_bytes_per_node
    } else {
        0
    };

    // Endpoint 2: 0% RTX / 100% Spark (zero expert migration staging/threads).
    if total_rtx_experts == 0 {
        let avail_after_vault_stage =
            spark_after_fixed_per_node.saturating_sub(vault_staging_for_step1);
        let reserved_kv = step1_spark_kv_needed_per_node.min(avail_after_vault_stage);
        let expert_budget_per_node = avail_after_vault_stage
            .saturating_sub(reserved_kv)
            .min(explicit_spark_cap_per_node.unwrap_or(u64::MAX));
        let mut budget_left = expert_budget_per_node;
        let mut spark_expert_bytes_per_node = 0u64;
        let mut spark_slots = Vec::with_capacity(input.layers.len());
        for layer in &input.layers {
            let mut row = Vec::with_capacity(layer.classes.len());
            for class in &layer.classes {
                let slots = if class.spark_slot_bytes_per_node == 0 {
                    class.expert_count
                } else {
                    ((budget_left / class.spark_slot_bytes_per_node) as usize)
                        .min(class.expert_count)
                };
                let used = checked_mul_u64(
                    slots as u64,
                    class.spark_slot_bytes_per_node,
                    "spark allocated bytes",
                )?;
                budget_left -= used;
                spark_expert_bytes_per_node =
                    checked_add_u64(spark_expert_bytes_per_node, used, "spark expert total")?;
                row.push(slots);
            }
            spark_slots.push(row);
        }
        let free_cards = zero_slots(input);
        let free_sparks = zero_slots(input);
        let (layers, solved_slots) = verify_coverage(
            input,
            &rtx.rtx_slots,
            &spark_slots,
            &free_cards,
            &free_sparks,
            false,
            0,
        )?;
        let rem_for_vault =
            avail_after_vault_stage.saturating_sub(reserved_kv).saturating_sub(spark_expert_bytes_per_node);
        let (spark_kv_tokens, spark_kv_bytes_per_node, spark_free_bytes_per_node) =
            expand_spark_kv_vault(
                input,
                rtx,
                host_kv_tokens,
                host_kv_bytes_total,
                reserved_kv,
                rem_for_vault,
            );
        let (vault_staging_bytes, spawns_vault_queues) =
            finalize_vault_staging(input, spark_kv_bytes_per_node, host_kv_bytes_total);
        return Ok(SparkAutoPartition {
            transfer_mode: TransferMode::None,
            used_overlap_fallback: false,
            spark_slots,
            layers,
            solved_slots,
            spark_expert_bytes_per_node,
            spark_expert_bytes_total: spark_expert_bytes_per_node
                .saturating_mul(input.spark_count),
            spark_kv_tokens,
            spark_kv_bytes_per_node,
            spark_kv_bytes_total: spark_kv_bytes_per_node.saturating_mul(input.spark_count),
            host_kv_tokens,
            host_kv_bytes_total,
            pooled_kv_tokens: rtx
                .rtx_kv_tokens
                .saturating_add(spark_kv_tokens)
                .saturating_add(host_kv_tokens),
            spark_free_bytes_per_node,
            rtx_expert_staging_bytes: 0,
            spark_expert_staging_bytes: 0,
            vault_staging_bytes,
            spawns_expert_transfer_threads: false,
            spawns_vault_queues,
        });
    }

    // Mixed configuration: reserve fixed staging on both sides (zero circular dry-pass).
    let spark_after_staging = spark_after_fixed_per_node
        .saturating_sub(input.fixed.spark_expert_staging_bytes_per_node)
        .saturating_sub(vault_staging_for_step1);
    let has_override = !input.options.kv_pool.is_auto() || !input.options.spark_expert_pool.is_auto();
    let full_uni_needed =
        step1_spark_kv_needed_per_node.saturating_add(model_spark_expert_bytes_per_node);

    let (
        transfer_mode,
        used_overlap_fallback,
        spark_slots,
        free_on_sparks,
        spark_expert_bytes_per_node,
        reserved_kv,
        repack_bytes_per_node,
        spark_budget_pool_after_repack,
    ) = if !has_override && spark_after_staging >= full_uni_needed {
        let spark_slots = full_slots(input);
        (
            TransferMode::Unidirectional,
            false,
            spark_slots,
            zero_slots(input),
            model_spark_expert_bytes_per_node,
            step1_spark_kv_needed_per_node,
            0,
            spark_after_staging,
        )
    } else {
        // Bidirectional: reserve repack workspace (outside any slot) and free
        // destination slots separately from residents on both sides.
        let repack_bytes_per_node = input.fixed.spark_repack_bytes_per_node;
        let spark_after_repack = spark_after_staging.saturating_sub(repack_bytes_per_node);
        let reserved_kv = step1_spark_kv_needed_per_node.min(spark_after_repack);
        let expert_budget = spark_after_repack
            .saturating_sub(reserved_kv)
            .min(explicit_spark_cap_per_node.unwrap_or(u64::MAX));
        let mut budget_left = expert_budget;
        let mut allocated_bytes = 0u64;
        let mut spark_slots = zero_slots(input);
        let mut free_on_sparks = zero_slots(input);
        let mut desired_slots = zero_slots(input);

        // Pass 1: secure minimum resident coverage per class first so earlier
        // layers cannot starve later layers during overlap allocation.
        for (li, layer) in input.layers.iter().enumerate() {
            for (ci, class) in layer.classes.iter().enumerate() {
                let rtx_count = rtx.rtx_slots[li][ci];
                let rtx_share = if class.expert_count == 0 {
                    1.0
                } else {
                    rtx_count as f64 / class.expert_count as f64
                };
                let overlap_share = (1.0 - rtx_share + SPARK_OVERLAP_FRACTION).clamp(0.0, 1.0);
                let min_residents = class.expert_count.saturating_sub(rtx_count);
                let target = ((class.expert_count as f64 * overlap_share).ceil() as usize)
                    .min(class.expert_count)
                    .max(min_residents);
                desired_slots[li][ci] = target;

                let affordable_res = if class.spark_slot_bytes_per_node == 0 {
                    min_residents
                } else {
                    (budget_left / class.spark_slot_bytes_per_node) as usize
                };
                let take_res = min_residents.min(affordable_res);
                let used_res = checked_mul_u64(
                    take_res as u64,
                    class.spark_slot_bytes_per_node,
                    "spark min resident bytes",
                )?;
                budget_left -= used_res;
                allocated_bytes =
                    checked_add_u64(allocated_bytes, used_res, "spark allocated bytes")?;
                spark_slots[li][ci] = take_res;
            }
        }

        // Pass 1b: reserve free_on_sparks separately from resident spark_slots
        // so free destination slots never count toward SlotCounts::missing()
        // and earlier layers' overlap copies cannot starve later margins.
        for (li, layer) in input.layers.iter().enumerate() {
            for (ci, class) in layer.classes.iter().enumerate() {
                let want_free = class.in_flight_margin_slots;
                if want_free == 0 {
                    continue;
                }
                let affordable_free = if class.spark_slot_bytes_per_node == 0 {
                    want_free
                } else {
                    (budget_left / class.spark_slot_bytes_per_node) as usize
                };
                let take_free = want_free.min(affordable_free);
                let used_free = checked_mul_u64(
                    take_free as u64,
                    class.spark_slot_bytes_per_node,
                    "spark free slot bytes",
                )?;
                budget_left -= used_free;
                allocated_bytes =
                    checked_add_u64(allocated_bytes, used_free, "spark allocated bytes")?;
                free_on_sparks[li][ci] = take_free;
            }
        }

        // Pass 2: fill remaining budget up to the 25% overlap resident target.
        for (li, layer) in input.layers.iter().enumerate() {
            for (ci, class) in layer.classes.iter().enumerate() {
                let extra_wanted = desired_slots[li][ci].saturating_sub(spark_slots[li][ci]);
                if extra_wanted == 0 {
                    continue;
                }
                let affordable = if class.spark_slot_bytes_per_node == 0 {
                    extra_wanted
                } else {
                    (budget_left / class.spark_slot_bytes_per_node) as usize
                };
                let take = extra_wanted.min(affordable);
                let used = checked_mul_u64(
                    take as u64,
                    class.spark_slot_bytes_per_node,
                    "spark overlap bytes",
                )?;
                budget_left -= used;
                allocated_bytes =
                    checked_add_u64(allocated_bytes, used, "spark allocated bytes")?;
                spark_slots[li][ci] += take;
            }
        }

        (
            TransferMode::Bidirectional,
            true,
            spark_slots,
            free_on_sparks,
            allocated_bytes,
            reserved_kv,
            repack_bytes_per_node,
            spark_after_repack,
        )
    };

    let require_margin = transfer_mode == TransferMode::Bidirectional;
    let (layers, solved_slots) = verify_coverage(
        input,
        &rtx.rtx_slots,
        &spark_slots,
        &rtx.rtx_free_slots,
        &free_on_sparks,
        require_margin,
        repack_bytes_per_node,
    )?;

    let rem_for_vault = spark_budget_pool_after_repack
        .saturating_sub(reserved_kv)
        .saturating_sub(spark_expert_bytes_per_node);
    let (spark_kv_tokens, spark_kv_bytes_per_node, spark_free_bytes_per_node) =
        expand_spark_kv_vault(
            input,
            rtx,
            host_kv_tokens,
            host_kv_bytes_total,
            reserved_kv,
            rem_for_vault,
        );
    let (vault_staging_bytes, spawns_vault_queues) =
        finalize_vault_staging(input, spark_kv_bytes_per_node, host_kv_bytes_total);

    let rtx_expert_staging_bytes = input
        .fixed
        .rtx_expert_staging_bytes_per_card
        .saturating_mul(input.rtx_card_count);
    let spark_expert_staging_bytes = input
        .fixed
        .spark_expert_staging_bytes_per_node
        .saturating_mul(input.spark_count);

    Ok(SparkAutoPartition {
        transfer_mode,
        used_overlap_fallback,
        spark_slots,
        layers,
        solved_slots,
        spark_expert_bytes_per_node,
        spark_expert_bytes_total: spark_expert_bytes_per_node.saturating_mul(input.spark_count),
        spark_kv_tokens,
        spark_kv_bytes_per_node,
        spark_kv_bytes_total: spark_kv_bytes_per_node.saturating_mul(input.spark_count),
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
        spawns_expert_transfer_threads: true,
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
        assert_eq!("262144".parse::<RtxKvMinTokens>(), Ok(RtxKvMinTokens(262_144)));
        assert_eq!(" 0 ".parse::<RtxKvMinTokens>(), Ok(RtxKvMinTokens(0)));
        assert_eq!(
            "2097152".parse::<RtxKvTargetTokens>(),
            Ok(RtxKvTargetTokens(2_097_152))
        );
        for bad in ["", "  ", "-1", "+10", "10%", "10GB", "10 tokens", "1.5", "99999999999999999999999"] {
            assert!(bad.parse::<RtxKvMinTokens>().is_err(), "min should reject {bad:?}");
            assert!(bad.parse::<RtxKvTargetTokens>().is_err(), "target should reject {bad:?}");
        }
    }

    #[test]
    fn parse_expert_pool_valid_and_invalid() {
        assert_eq!("auto".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Auto));
        assert_eq!(" AUTO ".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Auto));
        assert_eq!("12GB".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Bytes(12 * GB)));
        assert_eq!("12.5GB".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Bytes(12_500_000_000)));
        assert_eq!("500MB".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Bytes(500 * MB)));
        assert_eq!("2GiB".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Bytes(2 * GIB)));
        assert_eq!("2.5GiB".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Bytes(5 << 29)));
        assert_eq!("3MiB".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Bytes(3 * MIB)));
        assert_eq!("0%".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Percent(0.0)));
        assert_eq!("100%".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Percent(100.0)));
        assert_eq!("12.5%".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Percent(12.5)));
        assert_eq!(" 50 % ".parse::<ExpertPoolSpec>(), Ok(ExpertPoolSpec::Percent(50.0)));

        // Exact % resolution edge cases.
        assert_eq!(ExpertPoolSpec::Percent(0.0).resolve_bytes(100), Ok(Some(0)));
        assert_eq!(ExpertPoolSpec::Percent(29.0).resolve_bytes(100), Ok(Some(29)));
        assert_eq!(ExpertPoolSpec::Percent(100.0).resolve_bytes(u64::MAX), Ok(Some(u64::MAX)));
        assert!(ExpertPoolSpec::Percent(f64::NAN).resolve_bytes(100).is_err());
        assert!(ExpertPoolSpec::Percent(f64::INFINITY).resolve_bytes(100).is_err());
        assert!(ExpertPoolSpec::Percent(-0.1).resolve_bytes(100).is_err());
        assert!(ExpertPoolSpec::Percent(100.1).resolve_bytes(100).is_err());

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
            assert!(bad.parse::<ExpertPoolSpec>().is_err(), "should reject {bad:?}");
        }
    }

    #[test]
    fn parse_kv_pool_and_host_cap_reject_percent_and_bad_units() {
        assert_eq!("auto".parse::<KvPoolSpec>(), Ok(KvPoolSpec::Auto));
        assert_eq!("4194304 tokens".parse::<KvPoolSpec>(), Ok(KvPoolSpec::Tokens(4_194_304)));
        assert_eq!("1 token".parse::<KvPoolSpec>(), Ok(KvPoolSpec::Tokens(1)));
        assert_eq!("16GB".parse::<KvPoolSpec>(), Ok(KvPoolSpec::Bytes(16 * GB)));
        assert_eq!("16GiB".parse::<KvPoolSpec>(), Ok(KvPoolSpec::Bytes(16 * GIB)));

        let pct_err = "50%".parse::<KvPoolSpec>().unwrap_err();
        assert!(matches!(pct_err, PolicyParseError::PercentDisallowed { .. }));
        assert!(pct_err.to_string().contains("dual bases"), "{pct_err}");

        for bad in ["", "4194304", "0.5 tokens", "-5 tokens", "10MB", "10MiB", "10B", "1TB", "10GB foo", "99999999999999999999GiB"] {
            assert!(bad.parse::<KvPoolSpec>().is_err(), "KV_POOL should reject {bad:?}");
        }

        assert_eq!("auto".parse::<HostKvMemoryCapSpec>(), Ok(HostKvMemoryCapSpec::Auto));
        assert_eq!("32GB".parse::<HostKvMemoryCapSpec>(), Ok(HostKvMemoryCapSpec::Bytes(32 * GB)));
        assert_eq!("32GiB".parse::<HostKvMemoryCapSpec>(), Ok(HostKvMemoryCapSpec::Bytes(32 * GIB)));
        assert!(matches!(
            "25%".parse::<HostKvMemoryCapSpec>().unwrap_err(),
            PolicyParseError::PercentDisallowed { .. }
        ));
        assert!(matches!(
            "1000 tokens".parse::<HostKvMemoryCapSpec>().unwrap_err(),
            PolicyParseError::TokensDisallowed { .. }
        ));
        for bad in ["", "32MB", "32MiB", "32B", "32", "1.GB", "99999999999999999999GiB", "32GBx"] {
            assert!(bad.parse::<HostKvMemoryCapSpec>().is_err(), "HOST_KV_MEMORY_CAP should reject {bad:?}");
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
        assert_eq!(opts.resolved_rtx_kv_bounds(1_000_000), Ok((262_144, 2_097_152)));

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
        input.spark_available_bytes_per_node = 10_500 * MB;
        input.fixed.spark_repack_bytes_per_node = 64 * MB;
        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.spark.transfer_mode, TransferMode::Bidirectional);
        assert!(plan.spark.used_overlap_fallback);
        assert_eq!(plan.rtx.rtx_slots, vec![vec![48]]);
        assert_eq!(plan.rtx.rtx_free_slots, vec![vec![2]]);
        assert_eq!(plan.rtx.rtx_free_slot_bytes_per_card, 1_000 * MB);
        assert_eq!(plan.spark.spark_slots, vec![vec![77]]);
        assert_eq!(plan.spark.layers[0].classes[0].rtx_slots, 48);
        assert_eq!(plan.spark.layers[0].classes[0].free_on_cards, 2);
        assert_eq!(plan.spark.layers[0].classes[0].free_on_sparks, 2);
        assert_eq!(plan.spark.solved_slots.repack_bytes, vec![64 * MB; 4]);
        let counts = plan.spark.solved_slots.pools.values().next().unwrap();
        assert_eq!(counts.missing(), 0);
        assert_eq!(
            (counts.cards, counts.sparks, counts.free_on_cards, counts.free_on_sparks),
            (48, 77, 2, 2)
        );

        // Explicit KV_POOL override triggers 25% overlap fallback + Bidirectional even with plenty of RAM.
        input.spark_available_bytes_per_node = 50 * GB;
        input.options.kv_pool = KvPoolSpec::Tokens(4_194_304);
        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.spark.transfer_mode, TransferMode::Bidirectional);
        assert!(plan.spark.used_overlap_fallback);
        assert_eq!(plan.spark.spark_slots, vec![vec![77]]);

        // Explicit SPARK_EXPERT_POOL override also triggers Bidirectional and caps total Spark slots (58 residents + 2 free = 60).
        input.options.kv_pool = KvPoolSpec::Auto;
        input.options.spark_expert_pool = ExpertPoolSpec::Percent(60.0);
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
        // RTX fits layer 0 (4 * 1GB) + layer 1 class 20 (1 * 1GB) = 5 GB; 0 of class 21.
        input.rtx_card_available_bytes = 5 * GB;
        // Override forces Bidirectional (free_on_sparks required beyond residents).
        // Layer 1 needs: class 20 = 3 resident + 1 free (4 GB), class 21 = 4 resident + 1 free (10 GB) = 14 GB.
        // Give only 12 GB => class 21 gets 4 resident + 0 free => short 1 free slot = 2 GB * 4 nodes = 8 GB.
        input.spark_available_bytes_per_node = 12 * GB;
        input.options.spark_expert_pool = ExpertPoolSpec::Percent(100.0);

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
        assert!(plan.spark.solved_slots.repack_bytes.is_empty());
        assert!(!plan.spark.spawns_expert_transfer_threads);
        assert!(!plan.spark.spawns_vault_queues);
        assert!(plan.spark.layers[0].skip_spark_wave);

        // 0% RTX / 100% Spark + 0 vault bytes (margin NOT required on endpoint!).
        let mut input = base_input(layers);
        input.options.rtx_expert_pool = ExpertPoolSpec::Percent(0.0);
        input.bytes_per_kv_token_spark_per_node = 0;
        input.bytes_per_kv_token_host = 0;
        input.spark_available_bytes_per_node = 8 * GB; // Exact 100%, no margin room.
        input.fixed.spark_repack_bytes_per_node = 64 * MB;
        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.spark.transfer_mode, TransferMode::None);
        assert_eq!(plan.rtx.rtx_slots, vec![vec![0]]);
        assert_eq!(plan.rtx.rtx_free_slots, vec![vec![0]]);
        assert_eq!(plan.spark.spark_slots, vec![vec![8]]);
        assert_eq!(plan.spark.solved_slots.repack_bytes, vec![0; 4]);
        let counts = plan.spark.solved_slots.pools.values().next().unwrap();
        assert_eq!(
            (counts.cards, counts.sparks, counts.free_on_cards, counts.free_on_sparks),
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
        input.options.rtx_expert_pool = ExpertPoolSpec::Percent(75.0);

        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.rtx.model_expert_bytes_rtx_total, 16 * GB);
        assert_eq!(plan.rtx.rtx_expert_bytes_total, 12 * GB);
        assert_eq!(plan.rtx.rtx_expert_bytes_per_card, 6 * GB);
        assert_eq!(plan.rtx.rtx_slots, vec![vec![4], vec![2]]);
        assert!(plan.spark.layers[0].skip_spark_wave);
        assert!(!plan.spark.layers[1].skip_spark_wave);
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
            spark_repack_bytes_per_node: 1024,
            ..Default::default()
        };
        // Budget for 2 free_on_cards (8192 B) + 8 residents (32768 B) = 40960 B/card.
        input.rtx_card_available_bytes = 40_960;
        input.spark_available_bytes_per_node = 100_000;
        input.options.spark_expert_pool = ExpertPoolSpec::Percent(100.0);

        let plan = plan_unified_partition(&input).unwrap();
        assert_eq!(plan.spark.transfer_mode, TransferMode::Bidirectional);
        assert_eq!(plan.spark.solved_slots.repack_bytes, vec![1024; 4]);
        // CompleteLayers places all 8 RTX residents on group 0 and 0 on group 1.
        // Bidirectional Spark allocation then reserves:
        //   Pass 1 (min residents): group 0 = 0, group 1 = 8 (16_384 B)
        //   Pass 1b (free_on_sparks): group 0 = 1, group 1 = 1 (4_096 B)
        //   Pass 2 (25% overlap target): group 0 = 2 (4_096 B), group 1 already 8
        // Total: 100_000 - 1024 repack - (10 * 2048 residents + 2 * 2048 free) = 74_400.
        assert_eq!(plan.spark.spark_free_bytes_per_node, 74_400);
        assert_eq!(plan.spark.solved_slots.pools.len(), 2);
        for (pool, counts) in &plan.spark.solved_slots.pools {
            assert_eq!(pool.layer, 3);
            assert_eq!(pool.class.cards, vec![shape_card.clone(); 2]);
            assert_eq!(pool.class.sparks, vec![shape_spark.clone(); 2]);
            assert_eq!(counts.missing(), 0);
            assert_eq!(counts.free_on_cards, 1);
            assert_eq!(counts.free_on_sparks, 1);
            let expected_residents = match pool.group {
                0 => (8, 2),
                1 => (0, 8),
                g => panic!("unexpected group {g}"),
            };
            assert_eq!((counts.cards, counts.sparks), expected_residents);
        }
        let groups: Vec<usize> = plan
            .spark
            .solved_slots
            .pools
            .keys()
            .map(|p| p.group)
            .collect();
        assert_eq!(groups, vec![0, 1]);

        // Shortfall on free_on_cards fails closed with InsufficientRtxFreeSlots.
        input.rtx_card_available_bytes = 4096; // Only fits 1 of 2 requested free slots.
        assert!(matches!(
            plan_rtx_fill(&input),
            Err(PartitionError::InsufficientRtxFreeSlots {
                layer: 3,
                required_slots: 1,
                missing_slots: 1,
                missing_bytes: 8192,
                rtx_card_count: 2,
                ..
            })
        ));

        // Duplicate SlotPool key rejected.
        let mut dup = input.clone();
        dup.layers[0].classes[1].group = 0;
        assert!(matches!(
            plan_rtx_fill(&dup),
            Err(PartitionError::InvalidGeometry(_))
        ));

        // Unaligned SlotShape rejected.
        let mut unaligned = input;
        unaligned.layers[0].classes[0].slot_class = Some(SlotClass {
            cards: vec![SlotShape {
                bytes: 4095,
                alignment: 256,
                layout: vec![1, 8, 5120],
            }; 2],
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
            fill_rtx_expert_slots(&layers, 12 * GB, FillStrategy::CompleteLayers).unwrap();
        assert_eq!(complete, vec![vec![8], vec![4], vec![0], vec![0]]);
        assert_eq!((used_c, all_c), (12 * GB, false));

        let (even, used_e, all_e) =
            fill_rtx_expert_slots(&layers, 12 * GB, FillStrategy::Even).unwrap();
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
        let (rc, used_rc, _) =
            fill_rtx_expert_slots(&ragged, 3 * GB, FillStrategy::CompleteLayers).unwrap();
        let (re, used_re, _) =
            fill_rtx_expert_slots(&ragged, 3 * GB, FillStrategy::Even).unwrap();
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
        base.fixed = FixedReservations::default();
        base.rtx_card_available_bytes = 16 * GB; // 4 GB free_on_cards + 12 GB residents.
        base.spark_available_bytes_per_node = 16 * GB;
        base.options.spark_expert_pool = ExpertPoolSpec::Percent(100.0);

        for (strategy, expected_skip) in [
            (FillStrategy::CompleteLayers, vec![true, false, false, false]),
            (FillStrategy::Even, vec![false, false, false, false]),
        ] {
            let mut input = base.clone();
            input.fill_strategy = strategy;
            let plan = plan_unified_partition(&input).unwrap();
            assert_eq!(plan.rtx.fill_strategy, strategy);
            assert_eq!(plan.rtx.rtx_expert_bytes_per_card, 12 * GB);
            assert_eq!(plan.rtx.rtx_expert_bytes_total, 24 * GB);
            assert_eq!(plan.rtx.rtx_free_slot_bytes_per_card, 4 * GB);
            assert_eq!(
                plan.spark.layers.iter().map(|l| l.skip_spark_wave).collect::<Vec<_>>(),
                expected_skip
            );
            assert!(plan
                .spark
                .solved_slots
                .pools
                .values()
                .all(|c| c.missing() == 0 && c.free_on_cards == 1 && c.free_on_sparks == 1));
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
            full_spark.options.rtx_expert_pool = ExpertPoolSpec::Percent(0.0);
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
                rtx_fixed_owner_bytes_per_card: GIB / 4, // expert_workspace
                rtx_expert_staging_bytes_per_card: GIB / 4,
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
            p2_auto.spark.layers.iter().filter(|l| l.skip_spark_wave).count(),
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
        assert!(p2_auto.spark.solved_slots.pools.values().all(|c| c.missing() == 0 && c.sparks == 1));

        // Tighter rank 1 geometry ([48 GiB, 44 GiB], rank 1 workspace = 256 MiB): 23 layers.
        f2.fixed.rtx_fixed_owner_bytes_per_card = GIB / 4;
        let p2_rank1 = plan_unified_partition(&f2).unwrap();
        assert_eq!(
            p2_rank1.spark.layers.iter().filter(|l| l.skip_spark_wave).count(),
            23
        );

        // Explicit 10-layer cap (`Onboard::Layers(10)` -> 10 GiB total across 2 cards = 5 GiB/card):
        // reproduces both 10 onboarded layers and 2_514_944 KV tokens exactly (placement/tests.rs:596-599).
        f2.fixed.rtx_fixed_owner_bytes_per_card = GIB / 2;
        f2.options.rtx_expert_pool = ExpertPoolSpec::Bytes(10 * GIB);
        let p2_fixed = plan_unified_partition(&f2).unwrap();
        assert_eq!(
            p2_fixed.spark.layers.iter().filter(|l| l.skip_spark_wave).count(),
            10
        );
        assert!(p2_fixed.rtx.rtx_kv_expanded_after_experts);
        assert_eq!(
            p2_fixed.rtx.rtx_kv_tokens,
            ((44 * GIB - (GIB / 2 + 10 * (GIB / 2) + GIB / 8)) / (4 * MIB)) * 256
        ); // 2_514_944 tokens, exact match.
    }
}
