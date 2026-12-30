//! Boot-time concurrency formulas. Program capacities remain explicit admission limits.
use thiserror::Error;

pub const MAX_CONCURRENCY: u64 = 64;
/// Internal CLI default; zero remains an explicit request to disable retention.
pub const AUTO_ENTRIES: usize = usize::MAX;

pub const fn state_slots(concurrency: u64) -> u64 { concurrency }
pub const fn prefix_entries(concurrency: u64) -> u64 {
    let entries = (5 * concurrency).div_ceil(4);
    if entries < 20 { 20 } else { entries }
}
/// Pool tokens per entry in [`table_entries`]: a rule of thumb for the length of a conversation, not a measurement.
pub const POOL_TOKENS_PER_ENTRY: u64 = 16 << 10;

/// The snapshots per bank that the prefix cache keeps when their number is automatic. `entries` ([`prefix_entries`])
/// sizes the marks; a family with marks keeps that many. Without marks a snapshot is only its pages, so a large pool
/// holds more of them, and full pages evict the least recently used one before this limit matters.
pub const fn table_entries(entries: u64, mark_bytes: u64, pool_tokens: u64) -> u64 {
    let held = pool_tokens / POOL_TOKENS_PER_ENTRY;
    if entries == 0 || mark_bytes > 0 || held < entries { entries } else { held }
}
/// Zero selects derived storage; explicit diagnostic sizes must cover active requests.
pub const fn request_slots(concurrency: u64, explicit: u64) -> u64 {
    if explicit > concurrency { explicit } else { concurrency }
}
pub const fn members_per_lane(concurrency: u64, lanes: u64) -> u64 { concurrency.div_ceil(lanes) }
pub const fn queue_depth(concurrency: u64) -> u64 { concurrency }

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{family}: requested concurrency {requested}; {cause} capacity {capacity}")]
pub struct ConcurrencyError {
    pub family: String,
    pub requested: u64,
    pub capacity: u64,
    pub cause: &'static str,
}

pub fn validate(family: &str, concurrency: u64) -> Result<(), ConcurrencyError> {
    let (capacity, cause) = match family {
        "deepseek_v41" => (MAX_CONCURRENCY, "native request/descriptor program"),
        "deepseek_v4" | "glm5" | "glm5_flash" | "glm54" | "mimo_v2" | "qwen4" | "qwen4_moe" | "qwen3_5" | "kimi_k3" | "step5" | "muse_glimmer" | "muse_spark" | "mistral_large4" | "minimax_m3" | "hy4_flash" | "hy4" | "ergo" | "ernie55_flash" | "ling33" | "nemochonk" =>
            (64, "decode program"),
        _ => (MAX_CONCURRENCY, "boot-time concurrency"),
    };
    if concurrency == 0 || concurrency > capacity {
        Err(ConcurrencyError { family: family.into(), requested: concurrency, capacity, cause })
    } else { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn an_automatic_table_follows_the_pool_only_without_marks() {
        // GLM 5.3 K4-MC on 2 RTX and 4 Sparks at 32 requests (#1637).
        let entries = prefix_entries(32);
        assert_eq!((entries, table_entries(entries, 0, 2_793_856)), (40, 170));
        assert_eq!(table_entries(entries, 59_187_200, 2_793_856), 40, "marks set the limit, not the pool");
        assert_eq!(table_entries(entries, 0, 40 * POOL_TOKENS_PER_ENTRY - 1), 40, "a small pool never lowers it");
        assert_eq!(table_entries(0, 0, 2_793_856), 0, "no retention stays off");
    }
    #[test]
    fn v41_lane_capacity_is_total_concurrency_split_by_lanes() {
        assert_eq!(crate::v41_lane_members(1), 64);
        assert_eq!(crate::v41_lane_members(2), 32);
        for width in [5, 7] {
            assert_eq!(crate::v41_draft_members(64, width), 32);
            assert_eq!(crate::v41_draft_members(16, width), 16);
            assert!(crate::v41_draft_members(64, width) * width <= crate::V41_DRAFT_WIDE_ROWS);
        }
    }
    #[test]
    fn v41_two_lanes_cover_the_boot_concurrency_matrix() {
        for c in [1, 4, 16, 17, 32, 64] {
            validate("deepseek_v41", c).unwrap();
            let members = members_per_lane(c, 2);
            assert!(members <= crate::V41_MAX_DRAFT_MEMBERS as u64);
            assert!(members <= crate::V41_VERIFY_ROWS as u64);
            assert!(members * crate::MAX_DSPARK_PROPOSALS as u64 <= crate::V41_DRAFT_WIDE_ROWS as u64);
        }
        let error = validate("deepseek_v41", 65).unwrap_err();
        assert_eq!((error.requested, error.capacity), (65, 64));
        assert!(error.to_string().contains("deepseek_v41"));
        assert_eq!(crate::V41_DECODE_CAPACITIES, [1, 16, crate::V41_VERIFY_ROWS]);
        for draft in [crate::V41_DRAFT_LEGACY_ROWS, crate::V41_DRAFT_WIDE_ROWS] {
            assert!(!crate::V41_DECODE_CAPACITIES.contains(&draft));
        }
    }
    #[test]
    fn ernie_decode_program_capacity_is_explicit() {
        for c in [1, 4, 16, 17, 32, 64] {
            validate("ernie55_flash", c).unwrap();
        }
        for c in [0, 65] {
            let error = validate("ernie55_flash", c).unwrap_err();
            assert_eq!((error.requested, error.capacity, error.cause), (c, 64, "decode program"));
        }
    }
    /// Ling-3.3 KDA state slots hold CONCURRENCY 64 exactly.
    #[test]
    fn ling33_concurrency_capacity_is_64() {
        for c in [1, 16, 32, 64] {
            validate("ling33", c).unwrap();
        }
        let error = validate("ling33", 65).unwrap_err();
        assert_eq!((error.requested, error.capacity), (65, 64));
        assert!(error.to_string().contains("ling33"));
    }
    /// NemoChonk GDP state slots hold CONCURRENCY 1..=64 (default 16, #962).
    #[test]
    fn nemochonk_concurrency_capacity_is_64() {
        for c in [1, 16, 32, 64] {
            validate("nemochonk", c).unwrap();
        }
        for c in [0, 65] {
            let error = validate("nemochonk", c).unwrap_err();
            assert_eq!((error.requested, error.capacity, error.cause), (c, 64, "decode program"));
            assert!(error.to_string().contains("nemochonk"));
        }
    }
    #[test]
    fn every_family_has_explicit_capacity_at_all_concurrencies() {
        for family in ["deepseek_v41", "deepseek_v4", "glm5", "glm5_flash", "mimo_v2", "qwen4", "qwen4_moe", "qwen3_5",
            "kimi_k3", "step5", "muse_glimmer", "muse_spark", "mistral_large4", "minimax_m3", "ergo", "ernie55_flash", "ling33", "nemochonk"] {
            for c in [1, 4, 16, 17, 32, 64, 65, 128] {
                assert_eq!(state_slots(c), c);
                assert_eq!(prefix_entries(c), 20.max((c * 5).div_ceil(4)));
                for lanes in [1, 2] {
                    assert_eq!(members_per_lane(c, lanes), c.div_ceil(lanes));
                }
                match validate(family, c) {
                    Ok(()) => assert_eq!(queue_depth(c), c),
                    Err(error) => {
                        assert!(error.capacity < c);
                        assert!(error.to_string().contains(family));
                        assert!(error.to_string().contains("capacity"));
                    }
                }
            }
        }
        assert!(validate("glm5", 0).is_err());
        assert!(validate("muse_spark", 129).is_err());
        assert_eq!(request_slots(16, 0), 16);
        assert_eq!(request_slots(64, 16), 64);
        assert_eq!(request_slots(4, 20), 20);
    }
}
