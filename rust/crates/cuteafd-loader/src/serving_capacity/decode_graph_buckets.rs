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
