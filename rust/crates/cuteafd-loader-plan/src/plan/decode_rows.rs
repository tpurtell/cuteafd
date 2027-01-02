//! The per-lane verify-row budget contract every family shares (#2184, #2135).
//!
//! `DECODE_ROWS` (`--decode-rows`) bounds the total target rows (anchors plus
//! drafts) verified by one decode lane in a single step. `auto` resolves to
//! [`DEFAULT_DECODE_ROWS`] (64), except one-lane V4.1 on 1 RTX. Plan, serve and golden all
//! resolve it once at boot beside `CONCURRENCY` and `DECODE_LANES`.
use super::PlanError;

/// Default per-lane verify-row budget when `DECODE_ROWS=auto` (or unset).
pub const DEFAULT_DECODE_ROWS: u32 = 64;

/// Compiled verify-row support declared by a [`super::Family`] descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeRowSupport {
    /// Largest per-lane verify-row count compiled programs support on one coordinator GPU.
    pub single_gpu_max: u32,
    /// Largest per-lane verify-row count compiled programs support on two coordinator GPUs.
    pub multi_gpu_max: u32,
    /// Maximum native drafter block width (draft tokens per step, excluding the anchor)
    /// supported by the checkpoint's drafter.
    pub native_draft_block: u32,
    /// Default draft tokens per step (excluding the anchor) used to bound
    /// `CONCURRENCY * (max_draft + 1)` when `DRAFT_LENGTH` (and any family `DRAFT_BLOCK`)
    /// is unset. Matches `native_draft_block` unless a family defaults to a smaller block
    /// (e.g. Muse-Glimmer defaults to block 8 -> `7` drafts while still accepting up to `15`).
    pub default_draft_block: u32,
    /// Missing-program explanation when a request exceeds `single_gpu_max`.
    pub missing_single_gpu: &'static str,
    /// Missing-program explanation when a request exceeds `multi_gpu_max`.
    pub missing_multi_gpu: &'static str,
}

impl DecodeRowSupport {
    /// Same compiled capacity on one and two coordinator GPUs.
    pub const fn fixed(max: u32, native_draft_block: u32, missing: &'static str) -> Self {
        Self {
            single_gpu_max: max,
            multi_gpu_max: max,
            native_draft_block,
            default_draft_block: native_draft_block,
            missing_single_gpu: missing,
            missing_multi_gpu: missing,
        }
    }

    /// Override the default draft-token count used when neither `DRAFT_LENGTH` nor a
    /// family `DRAFT_BLOCK` override is set (must stay within `0..=native_draft_block`).
    pub const fn with_default_draft_block(mut self, default_draft_block: u32) -> Self {
        self.default_draft_block = default_draft_block;
        self
    }

    /// Compiled capacity ceiling for `rtx_gpus` coordinator GPUs.
    pub const fn max_for_gpus(self, rtx_gpus: usize) -> u32 {
        if rtx_gpus > 1 { self.multi_gpu_max } else { self.single_gpu_max }
    }

    /// Missing-program explanation for `rtx_gpus` coordinator GPUs.
    pub const fn missing_for_gpus(self, rtx_gpus: usize) -> &'static str {
        if rtx_gpus > 1 { self.missing_multi_gpu } else { self.missing_single_gpu }
    }
}

/// Default descriptor support for drafter-only checkpoints (no target verify loop).
pub const DRAFTER_SUPPORT: DecodeRowSupport = DecodeRowSupport::fixed(
    DEFAULT_DECODE_ROWS,
    0,
    "a drafter checkpoint has no target verify loop of its own",
);

/// Boot inputs for [`resolve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeRowsRequest {
    /// Explicit `--decode-rows` / `DECODE_ROWS` value; `None` means `auto`.
    pub requested: Option<u32>,
    /// Resolved boot concurrency (`CONCURRENCY`).
    pub concurrency: u64,
    /// Resolved decode lanes (`DECODE_LANES`).
    pub decode_lanes: u8,
    /// Coordinator GPU count (1 or 2).
    pub rtx_gpus: usize,
    /// Explicit `DRAFT_LENGTH` override, if set.
    pub draft_length: Option<u32>,
}

/// CLI/config setting for `DECODE_ROWS` / `--decode-rows`: `auto` or an explicit positive count.
///
/// Wrapped as a newtype rather than `Option<u32>` so clap's derive macro parses
/// `"auto"` and integers directly through `FromStr` without treating `Option`
/// as an absent flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecodeRowsSetting(pub Option<u32>);

impl DecodeRowsSetting {
    pub const AUTO: Self = Self(None);

    pub const fn explicit(rows: u32) -> Self {
        Self(Some(rows))
    }

    pub const fn as_option(self) -> Option<u32> {
        self.0
    }
}

impl std::str::FromStr for DecodeRowsSetting {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        parse_setting(value).map(Self)
    }
}

impl std::fmt::Display for DecodeRowsSetting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(rows) => write!(f, "{rows}"),
            None => f.write_str("auto"),
        }
    }
}

/// Parse a `DECODE_ROWS` / `--decode-rows` spelling: `"auto"` or a positive integer.
pub fn parse_setting(value: &str) -> Result<Option<u32>, String> {
    let trimmed = value.trim();
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    match trimmed.parse::<u32>() {
        Ok(rows) if rows > 0 => Ok(Some(rows)),
        _ => Err("must be 'auto' or a positive integer".into()),
    }
}

/// Automatic target before bounding by boot demand.
pub fn auto_target(family: &str, lanes: u8, rtx_gpus: usize) -> u32 {
    if family == "deepseek_v41" && lanes == 1 && rtx_gpus == 1 {
        128
    } else if family == "muse_glimmer" {
        512
    } else {
        DEFAULT_DECODE_ROWS
    }
}

/// Resolve the per-lane verify-row budget once before layout or CUDA allocation.
pub fn resolve(family: &dyn super::Family, request: DecodeRowsRequest) -> Result<u32, PlanError> {
    resolve_support(family.id(), family.decode_rows(), request)
}

pub fn resolve_support(family: &str, support: DecodeRowSupport, request: DecodeRowsRequest) -> Result<u32, PlanError> {
    let auto = auto_target(family, request.decode_lanes, request.rtx_gpus);
    if request.requested.is_none() && auto == DEFAULT_DECODE_ROWS { return Ok(DEFAULT_DECODE_ROWS); }
    let effective_draft = request
        .draft_length
        .unwrap_or(support.default_draft_block)
        .min(support.native_draft_block);
    let demand = request.concurrency.max(1).saturating_mul(u64::from(effective_draft) + 1);
    let ceiling = u64::from(DEFAULT_DECODE_ROWS).max(demand);
    let rows = request.requested.unwrap_or_else(||
        u64::from(auto).min(ceiling) as u32);
    if rows == 0 {
        return Err(PlanError::InvalidOption {
            option: "--decode-rows",
            reason: "must be positive".into(),
        });
    }
    let capacity = support.max_for_gpus(request.rtx_gpus);
    if rows > capacity {
        return Err(PlanError::UnsupportedDecodeRows {
            value: rows,
            capacity,
            family: family.into(),
            reason: support.missing_for_gpus(request.rtx_gpus),
        });
    }
    let min_rows = cuteafd_core::concurrency::members_per_lane(
        request.concurrency.max(1),
        u64::from(request.decode_lanes.max(1)),
    );
    if u64::from(rows) < min_rows {
        return Err(PlanError::InvalidOption {
            option: "--decode-rows",
            reason: format!(
                "{rows} is smaller than lane member count {min_rows} (concurrency {}, {} lane(s))",
                request.concurrency, request.decode_lanes
            ),
        });
    }
    if u64::from(rows) > ceiling {
        let hint = if effective_draft == 0 {
            if support.native_draft_block > 0 {
                "enable drafting or lower DECODE_ROWS"
            } else {
                "lower DECODE_ROWS"
            }
        } else if u64::from(rows)
            <= cuteafd_core::concurrency::MAX_CONCURRENCY
                .saturating_mul(u64::from(effective_draft) + 1)
        {
            "raise CONCURRENCY or lower DECODE_ROWS"
        } else if effective_draft < support.native_draft_block {
            "raise DRAFT_LENGTH or lower DECODE_ROWS"
        } else {
            "lower DECODE_ROWS"
        };
        return Err(PlanError::InvalidOption {
            option: "--decode-rows",
            reason: format!(
                "{rows} exceeds boot verify demand {ceiling} (concurrency {} x (max draft {effective_draft} + 1)); {hint}",
                request.concurrency
            ),
        });
    }
    Ok(rows)
}
