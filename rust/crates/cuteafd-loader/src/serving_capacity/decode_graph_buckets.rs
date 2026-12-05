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
}
