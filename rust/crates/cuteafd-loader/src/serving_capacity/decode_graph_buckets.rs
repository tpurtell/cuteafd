//! Shared zero-waste `*d_live_rows` decode/verify graph bucket ladders (#299 / #300).
//!
//! Single source of truth imported by both `cuteafd-loader` (admission / census) and
//! `cuteafd-daemon` (capture keying and step padding). Rungs `8, 16, 32, 48, 64` align with
//! common projection and trellis decode arithmetic/tiling thresholds; `1` and `4` cover
//! small batches and `96, 128` cover wide decode.

/// Standard zero-waste `*d_live_rows` bucket ladder for `decode_rows <= 64`.
pub const ZERO_WASTE_ROW_BUCKETS: [usize; 7] = [1, 4, 8, 16, 32, 48, 64];

/// Extended zero-waste `*d_live_rows` bucket ladder for wide decode (`decode_rows > 64`,
/// e.g., `--decode-rows 128`).
pub const WIDE_ZERO_WASTE_ROW_BUCKETS: [usize; 9] = [1, 4, 8, 16, 32, 48, 64, 96, 128];

/// Active zero-waste bucket ladder for a workspace admitted to `max_rows`.
pub fn zero_waste_row_buckets(max_rows: usize) -> &'static [usize] {
    if max_rows > 64 {
        &WIDE_ZERO_WASTE_ROW_BUCKETS
    } else {
        &ZERO_WASTE_ROW_BUCKETS
    }
}

/// Effective reachable zero-waste bucket widths for a workspace bounded by `max_rows`:
/// clamps each ladder rung to `max_rows`, appends `max_rows` when it exceeds the highest
/// rung, and deduplicates in strictly ascending order. Matches the exact image of
/// `rows -> zero_waste_row_bucket(rows, max_rows)` over `1..=max_rows`.
pub fn effective_zero_waste_row_buckets(max_rows: usize) -> Vec<usize> {
    if max_rows == 0 {
        return Vec::new();
    }
    let mut widths: Vec<usize> = zero_waste_row_buckets(max_rows)
        .iter()
        .map(|&bucket| bucket.min(max_rows))
        .collect();
    if widths.last().copied().unwrap_or(0) < max_rows {
        widths.push(max_rows);
    }
    widths.sort_unstable();
    widths.dedup();
    widths
}

/// Smallest zero-waste bucket `>= rows` within `max_rows` (clamped at `max_rows`).
///
/// Intentional fallback: workspaces with `max_rows > 128` clamp any `rows > 128` to
/// `max_rows` until wider ladder rungs are qualified.
pub fn zero_waste_row_bucket(rows: usize, max_rows: usize) -> usize {
    assert!(
        rows > 0 && rows <= max_rows,
        "zero_waste_row_bucket: rows={rows} out of bounds for max_rows={max_rows}"
    );
    let candidate = zero_waste_row_buckets(max_rows)
        .iter()
        .copied()
        .find(|&bucket| bucket >= rows)
        .unwrap_or(max_rows);
    candidate.min(max_rows)
}

/// The requested `DECODE_GRAPH_BUCKETS` (`--decode-graph-buckets`) mode as
/// placement sees it, before any native library loads. The daemon's CLI enum
/// converts into it; each family's planner resolves it with the engine's rules.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BucketsMode {
    /// Exact-row decode graphs.
    Off,
    /// Buckets on a qualified family when the launch supports them, else exact rows.
    #[default]
    Auto,
    /// Buckets, or the engine refuses to start.
    On,
}

impl std::str::FromStr for BucketsMode {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            _ => Err(format!("DECODE_GRAPH_BUCKETS must be auto, on, or off, got {value:?}")),
        }
    }
}

/// Stable reason for the effective bucket route, shared by placement and startup.
/// This is admission telemetry, not a new qualification or memory policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BucketReason {
    ExplicitOff,
    GraphsDisabled,
    ZeroReserve,
    VisionNotOff,
    PrefillPackingNotExact,
    BmsUnqualified,
    UnsupportedShape,
    HostEmbedding,
    MissingLiveExports,
    UnmeasuredSelection,
    CheckpointMismatch,
    FamilyUnqualified,
    OwnersIneligible,
    Ineligible,
    ThresholdMismatch,
    Qualified,
    DiagnosticTrial,
}

impl BucketReason {
    /// Public detail is deliberately static: no model paths, prompts or credentials.
    pub fn detail(self) -> &'static str {
        match self {
            Self::ExplicitOff => "bucketed decode explicitly disabled",
            Self::GraphsDisabled => "requires --decode-graphs true",
            Self::ZeroReserve => "requires a non-zero GPU_GRAPH_RESERVE (a zero reserve runs decode eagerly)",
            Self::VisionNotOff => "live decode requires explicit vision off",
            Self::PrefillPackingNotExact => "automatic live decode kept exact-row graphs because prefill packing is not exact",
            Self::BmsUnqualified => "BMS live decode is unqualified",
            Self::UnsupportedShape => "decode-graph working set is uncalibrated for this shape",
            Self::HostEmbedding => "host embedding has no qualified live graph owner",
            Self::MissingLiveExports => "requires zero-waste *_live decode programs/ABI",
            Self::UnmeasuredSelection => "decode-graph working set is uncalibrated for the selected programs",
            Self::CheckpointMismatch => "decode-graph working set is uncalibrated for this checkpoint",
            Self::FamilyUnqualified => "live decode has not been qualified for this launch",
            Self::OwnersIneligible => "multiple owners prevent a common live graph mode",
            Self::Ineligible => "live decode is unsupported for this launch",
            Self::ThresholdMismatch => "live bucket ladder straddles a route threshold",
            Self::Qualified => "live decode admission and thresholds qualified",
            Self::DiagnosticTrial => "private golden graph-census trial only",
        }
    }
    pub fn active(self) -> bool {
        matches!(self, Self::Qualified | Self::DiagnosticTrial)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ladders_are_strictly_increasing_and_select_expected_buckets() {
        assert_eq!(ZERO_WASTE_ROW_BUCKETS, [1, 4, 8, 16, 32, 48, 64]);
        assert_eq!(WIDE_ZERO_WASTE_ROW_BUCKETS, [1, 4, 8, 16, 32, 48, 64, 96, 128]);
        assert_eq!(zero_waste_row_buckets(64), &ZERO_WASTE_ROW_BUCKETS);
        assert_eq!(zero_waste_row_buckets(32), &ZERO_WASTE_ROW_BUCKETS);
        assert_eq!(zero_waste_row_buckets(65), &WIDE_ZERO_WASTE_ROW_BUCKETS);
        assert_eq!(zero_waste_row_buckets(128), &WIDE_ZERO_WASTE_ROW_BUCKETS);

        for (rows, bucket) in [
            (1, 1), (2, 4), (4, 4), (5, 8), (8, 8), (9, 16), (16, 16),
            (17, 32), (32, 32), (33, 48), (48, 48), (49, 64), (64, 64),
        ] {
            assert_eq!(zero_waste_row_bucket(rows, 64), bucket);
        }
        for (rows, bucket) in [(65, 96), (96, 96), (97, 128), (128, 128)] {
            assert_eq!(zero_waste_row_bucket(rows, 128), bucket);
        }
        // Workspace clamp when max_rows sits between rungs or above 128.
        assert_eq!(zero_waste_row_bucket(20, 24), 24);
        assert_eq!(zero_waste_row_bucket(129, 256), 256);

        // Effective ladder matches the exact image of runtime bucket selection for every max_rows.
        assert_eq!(effective_zero_waste_row_buckets(0), Vec::<usize>::new());
        assert_eq!(effective_zero_waste_row_buckets(1), vec![1]);
        assert_eq!(effective_zero_waste_row_buckets(24), vec![1, 4, 8, 16, 24]);
        assert_eq!(effective_zero_waste_row_buckets(64), ZERO_WASTE_ROW_BUCKETS.to_vec());
        assert_eq!(effective_zero_waste_row_buckets(80), vec![1, 4, 8, 16, 32, 48, 64, 80]);
        assert_eq!(effective_zero_waste_row_buckets(128), WIDE_ZERO_WASTE_ROW_BUCKETS.to_vec());
        assert_eq!(effective_zero_waste_row_buckets(256), vec![1, 4, 8, 16, 32, 48, 64, 96, 128, 256]);
        for max_rows in [1, 3, 4, 16, 24, 64, 65, 80, 96, 100, 128, 200] {
            let mut reachable: Vec<usize> = (1..=max_rows)
                .map(|r| zero_waste_row_bucket(r, max_rows))
                .collect();
            reachable.sort_unstable();
            reachable.dedup();
            assert_eq!(effective_zero_waste_row_buckets(max_rows), reachable, "max_rows={max_rows}");
        }
    }

    #[test]
    fn buckets_mode_parses_the_launch_spellings_and_defaults_to_auto() {
        assert_eq!(BucketsMode::default(), BucketsMode::Auto);
        for (text, mode) in [("off", BucketsMode::Off), ("auto", BucketsMode::Auto), ("on", BucketsMode::On)] {
            assert_eq!(text.parse::<BucketsMode>(), Ok(mode));
        }
        assert!("true".parse::<BucketsMode>().is_err());
    }
}
