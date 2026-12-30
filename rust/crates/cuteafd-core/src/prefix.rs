//! Token-prefix radix retention shared by the in-memory snapshot cache
//! (`cuteafd-daemon::v41_native_serve::prefix`) and the disk persistence index (`cuteafd-persist`).
//!
//! Both tiers apply the same reuse rule: the candidate that leaves the fewest rows to prefill or
//! replay wins, whether it restores exactly or by V4.1's bounded replay; an exact ancestor wins a
//! tie. Approximation is a label (metrics, traces), never a lookup preference. Prompt repeats and
//! completed turns keep separate bounded banks (`Retention`); a tie prefers the completed turn.
//!
//! The reuse rule is a parameter ([`ReuseRule`]) so the generic engine's families share this
//! radix: V4.1 keeps `ReuseRule::V41` (`Radix::new`, `Retention::new`), paged families resume at
//! a page boundary, and families whose snapshot carries positional state reuse exact frontiers
//! only.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Shortest snapshot retained by the default host prefix tier.
pub const DEFAULT_HOST_CACHE_MIN_TOKENS: u32 = 512;

/// Default `--kv-decode-reserve-chunk` / `KV_DECODE_RESERVE_CHUNK` (tokens), shared by
/// `cuteafd-engine::reserve::KvReserve`, offline planning, and Qwen4 MoE heads exact-row
/// decode-graph reserve sizing.
pub const DEFAULT_KV_DECODE_RESERVE_CHUNK: usize = 16_384;

/// Bounded retained-prefix host quota, independent of currently free RAM.
pub const fn default_host_cache_bytes(total: u64) -> u64 {
    let quarter = total / 4;
    if quarter < 32 << 30 { quarter } else { 32 << 30 }
}

/// Rows of one full-context drafter page: the host tier's draft-page slab, independent of the
/// target's page geometry.
pub const DRAFT_PAGE_ROWS: u64 = 64;

/// Snapshot size classes shared by offline admission and the live host tier: the four slab
/// classes of a generic family's host snapshots. A zero size disables its class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostCacheGeometry {
    /// Target rows per page.
    pub unit_rows: u64,
    /// One target page.
    pub page_bytes: u64,
    /// One positional mark (two per conversation; charged at least one byte).
    pub mark_bytes: u64,
    /// Drafter rings kept once per snapshot.
    pub draft_bytes: u64,
    /// One full-context drafter page of [`DRAFT_PAGE_ROWS`] rows.
    pub draft_page_bytes: u64,
}

/// Formats a byte count for host prefix cache messages without rounding down below the exact value.
#[derive(Debug, Clone, Copy)]
struct FormatHostCacheBytes(u64);

impl std::fmt::Display for FormatHostCacheBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let bytes = self.0;
        if bytes > 0 && bytes % (1 << 20) == 0 {
            write!(f, "{} MiB", bytes >> 20)
        } else if bytes > 0 && bytes % (1 << 10) == 0 {
            write!(f, "{} KiB", bytes >> 10)
        } else {
            write!(f, "{bytes} B")
        }
    }
}

/// Formats a host prefix cache byte size exactly (`MiB` / `KiB` when evenly divisible, else `B`).
pub fn format_host_cache_bytes(bytes: u64) -> String {
    FormatHostCacheBytes(bytes).to_string()
}

/// Why a host prefix cache quota could not be resolved or cannot store any conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HostCacheQuotaError {
    /// Geometry or arithmetic prevented sizing a usable host prefix cache.
    #[error("invalid host prefix cache geometry or quota overflow")]
    InvalidGeometry,
    /// Quota is below the smallest size that can store at least one conversation.
    #[error(
        "a host prefix cache of {} can store nothing; set HOST_CACHE_BYTES to at least {}, or to 0 to turn it off",
        FormatHostCacheBytes(*.quota_bytes),
        FormatHostCacheBytes(*.min_bytes)
    )]
    TooSmall {
        quota_bytes: u64,
        min_bytes: u64,
    },
}

/// Extra KV kept free after a pressure eviction, independently of the quota.
pub const DEFAULT_HOST_CACHE_EVICT_TOKENS: u64 = 16 * 1024;

impl HostCacheGeometry {
    /// `(slabs, bytes)` of each class one conversation of `context` rows holds: pages, its two
    /// positional marks, drafter rings and draft pages.
    fn conversation_slabs(self, context: u64) -> Option<[(u64, u64); 4]> {
        if self.unit_rows == 0 { return None; }
        let pages = context.div_ceil(self.unit_rows);
        let draft_pages = if self.draft_page_bytes == 0 { 0 } else { context.div_ceil(DRAFT_PAGE_ROWS) };
        Some([(pages, self.page_bytes), (2, self.mark_bytes.max(1)), (1, self.draft_bytes),
            (draft_pages, self.draft_page_bytes)])
    }

    /// Whole chunks holding `conversations` conversations of `context` rows; every class
    /// carves its own chunks, as the host pool does.
    fn chunks_for(self, conversations: u64, context: u64, chunk: u64) -> Option<u64> {
        let mut chunks = 0u64;
        for (count, bytes) in self.conversation_slabs(context)? {
            if bytes == 0 { continue; }
            let per = chunk / bytes;
            if per == 0 { return None; }
            chunks = chunks.checked_add(count.checked_mul(conversations)?.div_ceil(per))?;
        }
        Some(chunks)
    }

    /// Smallest host prefix cache quota able to store one conversation (one page per active
    /// paged class, two positional marks, optional drafter rings), in whole `chunk`s.
    ///
    /// Exact threshold of `self.conversations(bytes, 1, chunk) > 0`: `conversations(min, 1, chunk) >= 1`
    /// and `conversations(min - 1, 1, chunk) == 0`.
    pub fn min_bytes(self, chunk: u64) -> Option<u64> {
        if chunk == 0 { return None; }
        self.chunks_for(1, 1, chunk)?.checked_mul(chunk)
    }

    /// Reject a non-zero host prefix cache quota that cannot store at least one conversation under
    /// `chunk`. Zero (`0`) disables the host tier and is always allowed.
    pub fn validate_quota(self, bytes: u64, chunk: u64) -> Result<(), HostCacheQuotaError> {
        if bytes == 0 { return Ok(()); }
        let min_bytes = self.min_bytes(chunk).ok_or(HostCacheQuotaError::InvalidGeometry)?;
        if bytes < min_bytes {
            return Err(HostCacheQuotaError::TooSmall { quota_bytes: bytes, min_bytes });
        }
        Ok(())
    }

    /// Full-context inactive KV for `concurrency` plus four sequences of overage, in whole chunks.
    pub fn required_bytes(self, context: u64, concurrency: u64, chunk: u64) -> Option<u64> {
        if context == 0 || self.page_bytes == 0 || chunk == 0 { return None; }
        self.chunks_for(concurrency.checked_add(4)?, context, chunk)?.checked_mul(chunk)
    }

    /// Page, positional-mark, drafter-ring and draft-page class bytes for one headroom extent.
    pub fn eviction_headroom_bytes(self, tokens: u64) -> Option<[u64; 4]> {
        if tokens == 0 { return Some([0; 4]); }
        if self.unit_rows == 0 { return None; }
        Some([tokens.div_ceil(self.unit_rows).checked_mul(self.page_bytes)?,
            self.mark_bytes.max(1), self.draft_bytes,
            tokens.div_ceil(DRAFT_PAGE_ROWS).checked_mul(self.draft_page_bytes)?])
    }

    pub fn chunk_bytes(self) -> u64 {
        (256u64 << 20).max(self.page_bytes).max(self.mark_bytes).max(self.draft_bytes).max(self.draft_page_bytes)
    }

    /// Whole conversations (shared prompt/turn KV extent, two independent positional marks).
    pub fn conversations(self, bytes: u64, context: u64, chunk: u64) -> u64 {
        if context == 0 || chunk == 0 { return 0; }
        // The same allocator size classes/rounding as admission; binary search avoids overflow.
        let fits = |n: u64| self.chunks_for(n, context, chunk)
            .and_then(|chunks| chunks.checked_mul(chunk)).is_some_and(|needed| needed <= bytes);
        let (mut low, mut high) = (0u64, bytes);
        while low < high {
            let mid = low + (high - low) / 2 + 1;
            if fits(mid) { low = mid; } else { high = mid - 1; }
        }
        low
    }

    /// This geometry for an exact family whose positional marks also carry a BMS open-page
    /// segment (RFC #402 C6): every mark slab grows to the fixed-width segment's mark size, so
    /// host admission stays mark slabs times `mark_bytes`.
    pub fn with_bms_marks(self, segment: crate::BmsMarkSegment) -> Option<Self> {
        let (_, bytes) = segment.extend(usize::try_from(self.mark_bytes).ok()?)?;
        Some(Self { mark_bytes: u64::try_from(bytes).ok()?, ..self })
    }

    /// Whether the host prefix tier is active for `explicit` (`None` = `auto`, `Some(0)` = off)
    /// on a host with `host_total` bytes of RAM under `chunk`.
    ///
    /// For every valid quota input (`None`, `Some(0)`, or `Some(bytes >= min_bytes)`), `context >= 1`,
    /// and non-overflowing `concurrency`, matches
    /// `self.resolve(explicit, context, concurrency, host_total, chunk).is_ok_and(|q| q > 0)` without
    /// needing a solved `context` first. Callers still validate explicit non-zero quotas via
    /// [`Self::validate_quota`] or [`Self::resolve`], which fail closed when `0 < bytes < min_bytes`
    /// (whereas this predicate returns `true` for any `Some(nonzero)`).
    pub fn host_tier_active(self, explicit: Option<u64>, host_total: u64, chunk: u64) -> bool {
        match explicit {
            Some(0) => false,
            Some(_) => true,
            None => self.min_bytes(chunk).is_some_and(|min| default_host_cache_bytes(host_total) >= min),
        }
    }

    /// Resolve an explicit or automatic host prefix cache quota in bytes.
    ///
    /// - `Some(0)` disables the host tier (`Ok(0)`).
    /// - `Some(bytes)` preserves the requested size after verifying it can store at least one
    ///   conversation under `chunk` (`Err(HostCacheQuotaError::TooSmall)` otherwise).
    /// - `None` sizes full-context KV for `concurrency + 4` capped at
    ///   [`default_host_cache_bytes`], rounded down to whole `chunk`s; when that automatic cap
    ///   falls below [`Self::min_bytes`], it returns `Ok(0)` so the host tier disables cleanly
    ///   and prefixes stay on device.
    pub fn resolve(self, explicit: Option<u64>, context: u64, concurrency: u64,
        host_total: u64, chunk: u64) -> Result<u64, HostCacheQuotaError> {
        if let Some(bytes) = explicit {
            self.validate_quota(bytes, chunk)?;
            return Ok(bytes);
        }
        let min_bytes = self.min_bytes(chunk).ok_or(HostCacheQuotaError::InvalidGeometry)?;
        let required = self.required_bytes(context, concurrency, chunk)
            .ok_or(HostCacheQuotaError::InvalidGeometry)?;
        let quota = required.min(default_host_cache_bytes(host_total)) / chunk * chunk;
        if quota < min_bytes {
            return Ok(0);
        }
        Ok(quota)
    }
}

#[cfg(test)]
mod host_budget_tests {
    use super::*;

    fn geometry(unit_rows: u64, page_bytes: u64, mark_bytes: u64, draft_bytes: u64, draft_page_bytes: u64) -> HostCacheGeometry {
        HostCacheGeometry { unit_rows, page_bytes, mark_bytes, draft_bytes, draft_page_bytes }
    }

    #[test]
    fn eviction_headroom_uses_the_resolved_family_classes() {
        let g = geometry(512, 455_680, 2_922_816, 12_288, 0);
        assert_eq!(g.eviction_headroom_bytes(DEFAULT_HOST_CACHE_EVICT_TOKENS),
            Some([32 * 455_680, 2_922_816, 12_288, 0]));
        assert_eq!(g.eviction_headroom_bytes(0), Some([0; 4]));
        assert_eq!(g.eviction_headroom_bytes(513), Some([2 * 455_680, 2_922_816, 12_288, 0]));
        // Draft pages follow their own 64-row geometry, not the target's 512-row pages.
        let paged = geometry(512, 455_680, 2_922_816, 0, 135_168);
        assert_eq!(paged.eviction_headroom_bytes(DEFAULT_HOST_CACHE_EVICT_TOKENS),
            Some([32 * 455_680, 2_922_816, 0, 256 * 135_168]));
        assert_eq!(paged.eviction_headroom_bytes(513), Some([2 * 455_680, 2_922_816, 0, 9 * 135_168]));
    }

    #[test]
    fn shared_resolver_preserves_explicit_overrides_and_whole_chunk_caps() {
        let g = geometry(64, 512, 140, 0, 0);
        assert_eq!(g.resolve(None, 65, 2, 32768, 1024), Ok(8 * 1024));
        assert_eq!(g.resolve(None, 4096, 16, 32768, 1024), Ok(8 * 1024));
        assert_eq!(g.resolve(Some(40001), 0, u64::MAX, 1, 1024), Ok(40001));
        assert_eq!(g.resolve(Some(40001), 0, u64::MAX, 1, 0), Err(HostCacheQuotaError::InvalidGeometry));
        assert_eq!(g.resolve(Some(0), 0, 0, 0, 0), Ok(0));
        assert_eq!(g.resolve(None, 0, 1, 32768, 1024), Err(HostCacheQuotaError::InvalidGeometry));
    }

    #[test]
    fn minimum_quota_matches_exact_one_conversation_threshold_across_slab_classes() {
        let mib = 1u64 << 20;
        let cases = [
            // 1 active class (synthetic marks-only): 1 chunk = 256 MiB.
            ("marks-only", geometry(64, 0, 4096, 0, 0), 256 * mib, 256 * mib),
            // 2 active classes (pages-only still carves a 1-byte mark slab): 2 chunks = 512 MiB.
            ("pages-only", geometry(64, 1 * mib, 0, 0, 0), 256 * mib, 512 * mib),
            // 2 active classes (pages + small marks, e.g. GLM-5.4): 2 chunks = 512 MiB.
            ("pages+marks", geometry(64, 2 * mib, 4 * mib, 0, 0), 256 * mib, 512 * mib),
            // 2 active classes where mark > chunk/2: 1 page chunk + 2 mark chunks (2 marks/conv) = 768 MiB.
            ("pages+large-marks", geometry(64, 2 * mib, 200 * mib, 0, 0), 256 * mib, 768 * mib),
            // Mark exceeds default 256 MiB chunk -> chunk grows to mark_bytes, 1 page + 2 mark chunks = 900 MiB.
            ("oversized-mark", geometry(64, 2 * mib, 300 * mib, 0, 0), 300 * mib, 900 * mib),
            // 3 active classes (pages + marks + draft rings, e.g. ERNIE dSpark): 3 chunks = 768 MiB.
            ("pages+marks+draft-rings", geometry(256, 2 * mib, 4 * mib, 8 * mib, 0), 256 * mib, 768 * mib),
            // 3 active classes (pages + marks + draft pages, e.g. Inkling/Kimi/Ling/NemoChonk): 3 chunks = 768 MiB.
            ("pages+marks+draft-pages", geometry(64, 2 * mib, 4 * mib, 0, 1 * mib), 256 * mib, 768 * mib),
            // 4 active classes (pages + marks + draft rings + draft pages): 4 chunks = 1024 MiB.
            ("four-classes", geometry(256, 2 * mib, 4 * mib, 8 * mib, 1 * mib), 256 * mib, 1024 * mib),
            // 4 active classes with large marks (> chunk/2): 1 + 2 + 1 + 1 = 5 chunks = 1280 MiB.
            ("four-classes-large-marks", geometry(256, 2 * mib, 200 * mib, 8 * mib, 1 * mib), 256 * mib, 1280 * mib),
        ];
        for (name, g, expected_chunk, expected_min) in cases {
            let chunk = g.chunk_bytes();
            assert_eq!(chunk, expected_chunk, "{name}");
            let min = g.min_bytes(chunk).unwrap();
            assert_eq!(min, expected_min, "{name}");
            assert!(g.conversations(min, 1, chunk) >= 1, "{name}: min must store >= 1 conversation");
            assert_eq!(g.conversations(min - 1, 1, chunk), 0, "{name}: min-1 must store 0 conversations");
            assert_eq!(g.resolve(Some(0), 4096, 4, 128 << 30, chunk), Ok(0), "{name}: 0 stays off");
            assert_eq!(g.resolve(Some(min), 4096, 4, 128 << 30, chunk), Ok(min), "{name}: min accepted");
            let err = g.resolve(Some(min - 1), 4096, 4, 128 << 30, chunk).unwrap_err();
            assert_eq!(err, HostCacheQuotaError::TooSmall { quota_bytes: min - 1, min_bytes: min }, "{name}");
            let msg = err.to_string();
            assert!(msg.contains(&format!("HOST_CACHE_BYTES to at least {}", format_host_cache_bytes(min))),
                "{name}: {msg}");
            assert!(msg.contains("or to 0 to turn it off"), "{name}: {msg}");
        }

        // Sub-MiB and non-MiB formatting never rounds confusingly down to "0 MiB".
        let g = geometry(64, 2 * mib, 4 * mib, 0, 0);
        let chunk = g.chunk_bytes();
        assert_eq!(
            g.resolve(Some(511 * mib), 4096, 4, 128 << 30, chunk).unwrap_err().to_string(),
            "a host prefix cache of 511 MiB can store nothing; set HOST_CACHE_BYTES to at least 512 MiB, or to 0 to turn it off"
        );
        assert_eq!(
            g.resolve(Some(1024), 4096, 4, 128 << 30, chunk).unwrap_err().to_string(),
            "a host prefix cache of 1 KiB can store nothing; set HOST_CACHE_BYTES to at least 512 MiB, or to 0 to turn it off"
        );
        assert_eq!(
            g.resolve(Some(1), 4096, 4, 128 << 30, chunk).unwrap_err().to_string(),
            "a host prefix cache of 1 B can store nothing; set HOST_CACHE_BYTES to at least 512 MiB, or to 0 to turn it off"
        );
        // Non-MiB-aligned minimum prints exact bytes so following the message always succeeds.
        let unaligned = geometry(64, 2 * mib, 270_000_000, 0, 0);
        let uc = unaligned.chunk_bytes();
        assert_eq!(uc, 270_000_000);
        assert_eq!(unaligned.min_bytes(uc), Some(3 * 270_000_000));
        assert_eq!(
            unaligned.resolve(Some(512 * mib), 4096, 4, 128 << 30, uc).unwrap_err().to_string(),
            "a host prefix cache of 512 MiB can store nothing; set HOST_CACHE_BYTES to at least 810000000 B, or to 0 to turn it off"
        );
        // Auto-sizing disables the host tier cleanly (`Ok(0)`) when the host's 25% rounded cap
        // cannot hold even one conversation, instead of starting an unusable non-zero cache or
        // crashing default startup on small-RAM hosts. Explicit undersized values still refuse.
        assert_eq!(g.resolve(None, 4096, 4, 1 << 30, chunk), Ok(0));
        assert!(!g.host_tier_active(None, 1 << 30, chunk));
        assert_eq!(g.resolve(None, 4096, 4, 512 * mib, chunk), Ok(0));
        assert!(!g.host_tier_active(None, 512 * mib, chunk));
        assert_eq!(g.resolve(None, 4096, 4, 2 << 30, chunk), Ok(512 * mib));
        assert!(g.host_tier_active(None, 2 << 30, chunk));
        assert!(!g.host_tier_active(Some(0), 128 << 30, chunk));
        assert!(g.host_tier_active(Some(512 * mib), 1 << 30, chunk));
        assert_eq!(
            g.resolve(Some(256 * mib), 4096, 4, 1 << 30, chunk),
            Err(HostCacheQuotaError::TooSmall { quota_bytes: 256 * mib, min_bytes: 512 * mib })
        );
        // Same automatic fallback for a 3-class layout (`min = 768 MiB`): 2 GiB host (cap 512 MiB) -> off, 3 GiB -> 768 MiB.
        let three_class = geometry(64, 2 * mib, 4 * mib, 0, 1 * mib);
        let tc = three_class.chunk_bytes();
        assert_eq!(three_class.resolve(None, 4096, 4, 2 << 30, tc), Ok(0));
        assert!(!three_class.host_tier_active(None, 2 << 30, tc));
        assert_eq!(three_class.resolve(None, 4096, 4, 3 << 30, tc), Ok(768 * mib));
        assert!(three_class.host_tier_active(None, 3 << 30, tc));
        assert_eq!(
            three_class.resolve(Some(512 * mib), 4096, 4, 2 << 30, tc),
            Err(HostCacheQuotaError::TooSmall { quota_bytes: 512 * mib, min_bytes: 768 * mib })
        );
        // Invalid geometry / slab larger than chunk fails closed.
        assert_eq!(geometry(0, 1, 1, 0, 0).min_bytes(chunk), None);
        assert_eq!(g.min_bytes(0), None);
        assert_eq!(geometry(64, 2048, 64, 0, 0).min_bytes(1024), None);
    }

    #[test]
    fn concurrency_default_and_small_host_cap() {
        let required = |concurrency| geometry(512, 4096, 1024, 0, 0).required_bytes(1 << 20, concurrency, 1 << 20).unwrap();
        assert_eq!(required(1), 41 << 20);
        assert_eq!(required(16), 161 << 20);
        // Tail and draft are distinct size classes, each requiring its own chunk.
        assert_eq!(geometry(1, 1, 1, 1, 0).required_bytes(1, 1, 1024), Some(3072));
        let small_host = 128 << 20;
        assert_eq!(required(16).min(default_host_cache_bytes(small_host)), 32 << 20);
        assert_eq!(default_host_cache_bytes(256 << 30), 32 << 30);
        assert!(geometry(1, 4096, 1024, 0, 0).required_bytes(u64::MAX, u64::MAX, 1 << 20).is_none());
        assert!(geometry(0, 4096, 1024, 0, 0).required_bytes(1, 1, 1 << 20).is_none());
    }

    /// Every conversation holds `context / 64` draft pages in their own class: four slabs, four
    /// sets of chunks, and the capacity search agrees with the quota.
    #[test]
    fn four_slab_budget_charges_full_context_draft_pages_per_conversation() {
        let chunk = 1 << 20;
        let target = geometry(256, 64 << 10, 4096, 8192, 0);
        let drafted = HostCacheGeometry { draft_page_bytes: 16 << 10, ..target };
        let context = 1 << 16;
        // C4 plus four: 8 conversations of 256 pages (64 KiB: 16 per chunk), 16 marks, 8 rings
        // and 1024 draft pages each (16 KiB: 64 per chunk).
        let base = 8 * 256 / 16 + 1 + 1;
        assert_eq!(target.required_bytes(context, 4, chunk), Some(base * chunk));
        assert_eq!(drafted.required_bytes(context, 4, chunk), Some((base + 8 * 1024 / 64) * chunk));
        // One draft page is a slab of its own even under the smallest extent.
        assert_eq!(drafted.required_bytes(1, 0, chunk), Some(4 * chunk));
        for g in [target, drafted] {
            let quota = g.required_bytes(context, 4, chunk).unwrap();
            assert_eq!(g.conversations(quota, context, chunk), 8);
            assert_eq!(g.conversations(quota - chunk, context, chunk), 7);
        }
        assert_eq!(drafted.chunk_bytes(), 256 << 20);
        assert_eq!(geometry(64, 1, 1, 1, 512 << 20).chunk_bytes(), 512 << 20);
        // A draft page larger than a chunk cannot be carved.
        assert_eq!(geometry(64, 512, 140, 0, 2048).required_bytes(65, 2, 1024), None);
    }
}

/// Position-addressed window with enough append-only space for one uncommitted step.
/// Snapshots retain only `window` visible rows, never speculative slack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppendRing {
    pub window: u64,
    pub step: u64,
    pub rows: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingRun {
    pub slot: u64,
    pub offset: u64,
    pub rows: u64,
}

/// The one sliding-window ring size: the window plus the rows a kernel reads
/// at once (one decode/verify step, or one staged prefill unit), page aligned.
/// Caches, planners and exporters size every append ring through this rule.
/// A ring sized by a whole multi-wave prefill reserve is oversized: the
/// kernel stages or reads one step at a time, never the reserve.
pub fn swa_ring(window: u64, step: u64, page: u64) -> Option<AppendRing> {
    AppendRing::new(window, step, page)
}

impl AppendRing {
    pub fn new(window: u64, step: u64, alignment: u64) -> Option<Self> {
        if window == 0 || step == 0 || alignment == 0 { return None; }
        let rows = window.checked_add(step)?.checked_add(alignment - 1)?
            .checked_div(alignment)?.checked_mul(alignment)?;
        Some(Self { window, step, rows })
    }

    /// At most two contiguous copies, with offsets in logical position order.
    pub fn runs(self, start: u64, rows: u64) -> Option<Vec<RingRun>> {
        start.checked_add(rows)?;
        if rows > self.rows { return None; }
        if rows == 0 { return Some(Vec::new()); }
        let slot = start % self.rows;
        let first = rows.min(self.rows - slot);
        let mut runs = vec![RingRun { slot, offset: 0, rows: first }];
        if first < rows { runs.push(RingRun { slot: 0, offset: first, rows: rows - first }); }
        Some(runs)
    }

    pub fn visible(self, frontier: u64) -> Vec<RingRun> {
        let rows = frontier.min(self.window);
        self.runs(frontier - rows, rows).expect("visible window fits the ring")
    }

    pub fn proposal(self, base: u64, rows: u64) -> Option<Vec<RingRun>> {
        if rows > self.step { return None; }
        self.runs(base, rows)
    }
}

#[cfg(test)]
mod append_ring_tests {
    use super::*;

    #[test]
    fn swa_ring_sizes_the_window_plus_one_step_and_fails_closed() {
        let ring = swa_ring(512, 2752, 64).unwrap();
        assert_eq!((ring.window, ring.step, ring.rows), (512, 2752, 3264));
        assert!(ring.proposal(0, 2752).is_some());
        assert!(ring.proposal(0, 2753).is_none());
        // A whole three-wave reserve is never the step.
        assert!(swa_ring(512, 3 * 2752, 64).unwrap().rows > ring.rows);
        assert!(swa_ring(0, 1, 64).is_none() && swa_ring(512, 0, 64).is_none()
            && swa_ring(512, 1, 0).is_none());
    }

    #[test]
    fn proposal_never_overwrites_visible_rows_including_wraps() {
        for step in [1, 7, 64, 513, 4096] {
            let ring = AppendRing::new(512, step, 64).unwrap();
            assert!(ring.rows >= 512 + step && ring.rows % 64 == 0);
            for base in [0, 1, 511, 512, 513, ring.rows - 1, ring.rows, 2 * ring.rows + 7] {
                let mut bytes = vec![0u8; ring.rows as usize];
                for run in ring.visible(base) {
                    bytes[run.slot as usize..(run.slot + run.rows) as usize].fill(19);
                }
                let saved = bytes.clone();
                for run in ring.proposal(base, step).unwrap() {
                    bytes[run.slot as usize..(run.slot + run.rows) as usize].fill(29);
                }
                for run in ring.visible(base) {
                    let range = run.slot as usize..(run.slot + run.rows) as usize;
                    assert_eq!(bytes[range.clone()], saved[range]);
                }
                assert!(ring.proposal(base, step + 1).is_none());
            }
        }
        assert!(AppendRing::new(0, 1, 64).is_none());
        assert!(AppendRing::new(512, 0, 64).is_none());
        assert!(AppendRing::new(512, 1, 0).is_none());
        assert!(AppendRing::new(u64::MAX, 1, 64).is_none());
        assert!(AppendRing::new(512, 64, 64).unwrap().proposal(u64::MAX, 1).is_none());
    }
}

/// Device mark slots: two per active lane plus two, retaining both snapshot banks
/// within the byte budget. Disabled retention takes no arena.
pub fn mark_slots_for(lanes: u64, entries: u64, slot_bytes: u64, budget_bytes: u64) -> u64 {
    if entries == 0 { return 0; }
    let floor = lanes.max(1).saturating_mul(2).saturating_add(2);
    let wanted = entries.saturating_mul(2).saturating_add(2);
    wanted.max(floor).min(budget_bytes / slot_bytes.max(1))
}

/// A fixed staging ring: two asynchronous captures, or a capture and a serialized restore.
/// Full rings wait for the oldest write; host-off retains the legacy lane/retention rule.
pub const HOST_MARK_STAGING_SLOTS: u64 = 2;

pub fn mark_slots_with_host(lanes: u64, entries: u64, slot_bytes: u64, budget_bytes: u64, host: bool) -> u64 {
    if entries == 0 { 0 } else if host { HOST_MARK_STAGING_SLOTS }
    else { mark_slots_for(lanes, entries, slot_bytes, budget_bytes) }
}

/// `PREFIX_CACHE_MARK_MIB` without a setting. A deployment plan may raise it ([`PrefixMarks::resolve`]).
pub const DEFAULT_MARK_BUDGET_BYTES: u64 = 2 << 30;

/// What a planner sized the prefix marks of its cards with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixMarks {
    pub lanes: u64,
    /// Retained snapshots per bank (prompts, turns).
    pub entries: u64,
    /// What one mark counts for against the budget.
    pub mark_bytes: u64,
    pub slots: u64,
}

impl PrefixMarks {
    /// The pool that earns one mark beyond [`Self::lane_marks`].
    const POOL_TOKENS_PER_MARK: u64 = 128 << 10;
    /// The part of the pool that marks beyond the default budget may cost, in percent.
    const POOL_SHARE: u64 = 10;
    /// The same up to [`Self::lane_marks`]: with fewer, active requests displace the marks of all others, and pages
    /// whose mark is gone cannot be used again.
    const LANE_POOL_SHARE: u64 = 20;
    /// What a launch may have less than its plan, as a divisor of the context.
    const CONTEXT_MARGIN: u64 = 100;

    /// Two marks per lane, and two to write into.
    pub fn lane_marks(&self) -> u64 { self.lanes.max(1).saturating_mul(2).saturating_add(2) }

    /// The marks a pool of `pool_tokens` can use: what the retained snapshots take, at most one more than the lanes need
    /// per 128 Ki tokens, and never fewer than the default budget holds.
    pub fn wanted(&self, pool_tokens: u64) -> u64 {
        let retained = self.entries.saturating_mul(2).saturating_add(2);
        self.slots.max(retained.min(self.lane_marks().saturating_add(pool_tokens / Self::POOL_TOKENS_PER_MARK)))
    }

    /// The budget that holds `slots` marks, in whole MiB.
    pub fn budget_mib(&self, slots: u64) -> u64 { slots.saturating_mul(self.mark_bytes).div_ceil(1 << 20) }

    /// The number of marks for an automatic budget. `pool_tokens` is the pool beside [`Self::slots`], and `pool_with`
    /// plans the launch with another number: the pool it leaves, or `None` if anything else than the pool would change.
    /// The largest number up to [`Self::wanted`] that costs at most a tenth of the pool; if that is less than the lanes
    /// need, their number at up to a fifth. A full `context` must still fit.
    pub fn resolve<E>(&self, pool_tokens: u64, context: u64,
        mut pool_with: impl FnMut(u64) -> Result<Option<u64>, E>) -> Result<u64, E> {
        let floor = context.saturating_add(context / Self::CONTEXT_MARGIN).min(pool_tokens);
        let affordable = |left: Option<u64>, share: u64| left.is_some_and(|left| left >= floor
            && u128::from(pool_tokens.saturating_sub(left)) * 100 <= u128::from(pool_tokens) * u128::from(share));
        let wanted = self.wanted(pool_tokens);
        if self.entries == 0 || wanted <= self.slots { return Ok(self.slots); }
        let left = pool_with(wanted)?;
        if affordable(left, Self::POOL_SHARE) { return Ok(wanted); }
        // Every mark costs about the same, so the first cost names the place to look; page rounding moves it a little.
        let guess = left.filter(|&left| left < pool_tokens).map(|left|
            self.slots + (wanted - self.slots) * (pool_tokens * Self::POOL_SHARE / 100) / (pool_tokens - left));
        let (mut most, mut refused) = (self.slots, wanted);
        for probe in [guess, guess.map(|guess| guess + 1)].into_iter().flatten() {
            if probe <= most || probe >= refused { continue; }
            if affordable(pool_with(probe)?, Self::POOL_SHARE) { most = probe } else { refused = probe }
        }
        while refused - most > 1 {
            let probe = most + (refused - most) / 2;
            if affordable(pool_with(probe)?, Self::POOL_SHARE) { most = probe } else { refused = probe }
        }
        let lanes = self.lane_marks().min(wanted);
        if most < lanes && affordable(pool_with(lanes)?, Self::LANE_POOL_SHARE) { return Ok(lanes); }
        Ok(most)
    }
}

/// Whether prefix marks hold the drafter's context (`--prefix-draft`), so that a request that goes on from a snapshot
/// drafts with what the drafter had seen. Without it the drafter starts empty at the restored row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrefixDraft {
    /// With a host tier, where marks cost main memory: on the cards only the staging marks grow. The setting counts, not
    /// what it comes to, because the size of a mark decides whether an automatic host tier fits: if it does not, the marks
    /// on the cards are larger and fewer.
    #[default]
    Auto,
    On,
    Off,
}
impl PrefixDraft {
    /// Whether a launch with (`host`) or without a host tier keeps the context.
    pub const fn keeps(self, host: bool) -> bool {
        match self { Self::Auto => host, Self::On => true, Self::Off => false }
    }

    /// Whether a launch keeps the drafter's prefix rings under optional `KV_TIER`:
    /// `Auto` stays on when `host` is enabled AND either `kv_tier_enabled` is false OR the family
    /// vaults its drafter rings inside its positional mark (`vaults_draft_rings == true`, e.g.
    /// LFM3 `#1583`, where `mark_segments` covers the full mark including `mark_rings` and
    /// `VaultedSnapshotMeta::family_meta` carries `RingSpan`). Families that do not vault draft
    /// rings (e.g. Qwen4 MoE) resolve `Auto` to `false` under `KV_TIER != off`, while explicit
    /// `On` stays `true` so startup validation fails closed.
    pub const fn keeps_with_kv_tier(
        self,
        host: bool,
        kv_tier_enabled: bool,
        vaults_draft_rings: bool,
    ) -> bool {
        self.keeps(host && (!kv_tier_enabled || vaults_draft_rings))
    }
}

/// Whether `family` vaults its drafter context rings inside its KV-tier positional mark so
/// `PREFIX_DRAFT=auto` can remain enabled (`true`) under `KV_TIER != off`.
///
/// LFM3 (`#1583`) appends its DFlash2 context rings to `cache.mark(slot)` (covered verbatim by
/// `Prefix::mark_segments` / `layout.mark_bytes`, with `RingSpan` carried in
/// `VaultedSnapshotMeta::family_meta` and restored via `drafter.restore_context`), while static
/// and elastic sidecars run without a drafter (`mark_rings = 0`). Qwen4 MoE does not yet vault
/// draft rings under `KV_TIER` (`#1521`).
pub fn family_kv_tier_vaults_draft_rings(family: &str) -> bool {
    matches!(family, "lfm3")
}
impl std::str::FromStr for PrefixDraft {
    type Err = String;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text { "auto" => Ok(Self::Auto), "on" => Ok(Self::On), "off" => Ok(Self::Off),
            _ => Err(format!("{text:?} is neither auto, on nor off")) }
    }
}
impl std::fmt::Display for PrefixDraft {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self { Self::Auto => "auto", Self::On => "on", Self::Off => "off" })
    }
}

/// Where a family's snapshots keep a BMS open page's staged rows (RFC #402 C4, C6). An open
/// page's rows live in the request's BF16 staging slot until the page seals, not in its pool
/// page, so a snapshot ending inside an open page is only whole if its positional mark carries
/// that staging. Every family declares this in its prefix `FamilyLayout` (cuteafd-engine);
/// there is no default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpenPageRows {
    /// The launch keeps no BMS pages: every retained row lives in its page.
    NoBmsPages,
    /// BMS pages whose snapshot marks carry the open page's staged rows: a snapshot may end, and
    /// a hit may resume, inside the open page.
    CarriedByMark,
    /// BMS pages whose snapshots carry no staged rows: a hit resumes at the last sealed page
    /// boundary ([`crate::KV_BMS_SEAL_ROWS`]) and the open page's rows are recomputed.
    NotCarried,
}
impl OpenPageRows {
    /// The declaration of a launch with (`bms`) or without BMS pages, whose marks do or do not
    /// carry the open page's staging.
    pub const fn of(bms: bool, carried_by_mark: bool) -> Self {
        match (bms, carried_by_mark) {
            (false, _) => Self::NoBmsPages,
            (true, true) => Self::CarriedByMark,
            (true, false) => Self::NotCarried,
        }
    }
    /// Whether a snapshot may end, or a restore resume, at `len`, restoring (`mark`) or not
    /// restoring the snapshot's positional mark: anywhere without BMS pages; with them, inside an
    /// open page only when a restored mark carries its staged rows, else on a sealed page
    /// boundary, where the open page is empty.
    pub const fn restores_at(self, len: usize, mark: bool) -> bool {
        match self {
            Self::NoBmsPages => true,
            Self::CarriedByMark => mark || len % crate::KV_BMS_SEAL_ROWS == 0,
            Self::NotCarried => len % crate::KV_BMS_SEAL_ROWS == 0,
        }
    }
    /// The reuse rule the cache applies for a family declaring `rule`: without BMS pages
    /// unchanged; with them, every markless (partial) resume held to a sealed page boundary, and
    /// exact ancestors too when no mark carries the staged rows.
    pub const fn rule(self, rule: ReuseRule) -> ReuseRule {
        match self {
            Self::NoBmsPages => rule,
            Self::CarriedByMark => rule.sealed(Seal::Partial(crate::KV_BMS_SEAL_ROWS)),
            Self::NotCarried => rule.sealed(Seal::All(crate::KV_BMS_SEAL_ROWS)),
        }
    }
}

/// Which resumes a reuse rule holds to a multiple of a seal's rows ([`OpenPageRows::rule`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Seal {
    /// No BMS pages: a resume may land on any row.
    Off,
    /// Markless (partial) resumes only: an exact ancestor's mark carries the open page.
    Partial(usize),
    /// Every resume, exact ancestors included: no mark carries the open page.
    All(usize),
}

/// How much computation a retained frontier saves for a query that shares `common` tokens with
/// it. An exact ancestor (`common == frontier`) always saves `common`. A partial match resumes at
/// `common` rounded down to `align`, minus `replay` tokens replayed before it; `align == 0`
/// disables partial reuse (a family whose snapshot holds positional state, such as sliding-window
/// rings, cannot resume byte-identically anywhere but at the frontier it captured). `seal` holds
/// partial resumes, and with [`Seal::All`] exact ancestors too, to sealed page boundaries
/// ([`ReuseRule::hold`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReuseRule {
    pub align: usize,
    pub replay: Option<usize>,
    pub seal: Seal,
}
impl ReuseRule {
    /// V4.1: even-aligned, with a 128-token approximate encoder replay window.
    pub const V41: Self = Self { align: 2, replay: Some(128), seal: Seal::Off };
    /// Exact frontiers only.
    pub const EXACT: Self = Self { align: 0, replay: None, seal: Seal::Off };
    /// A family whose whole state lives in pages of `page_rows` rows: resume at the page boundary.
    pub const fn paged(page_rows: usize) -> Self {
        Self { align: page_rows, replay: None, seal: Seal::Off }
    }
    /// This rule under `seal`.
    pub const fn sealed(self, seal: Seal) -> Self {
        Self { seal, ..self }
    }
    /// Whether a partial match can be reused at all.
    pub const fn partial(self) -> bool {
        self.align > 0
    }
    /// Whether partial reuse rebuilds positional state approximately (a replay window); such a
    /// rule can also replay from a retained ancestor whose positional mark is gone.
    pub const fn approximate_partial(self) -> bool {
        self.align > 0 && self.replay.is_some()
    }

    /// Rank a usable match by the rows it saves (`resume`, after any media rounding and replay):
    /// the fewest rows left to compute wins, and an exact ancestor (resumed at its own frontier,
    /// restoring its mark) wins a tie. An ancestor held short of its frontier is a partial match.
    pub fn rank(self, common: usize, frontier: usize, resume: usize) -> (usize, bool) {
        let _ = self;
        (resume, common == frontier && resume == frontier && resume > 0)
    }

    /// Where a match may resume at most `at` rows into a snapshot ending at `frontier`
    /// (`at <= frontier`): at the frontier itself (an exact ancestor, unless [`Seal::All`]), or
    /// as a partial match, which needs partial reuse (`align > 0`) and, under a seal, a sealed
    /// boundary: rounded down where the rule resumes partial matches exactly (no replay), and no
    /// reuse otherwise. Never more than `at`.
    pub const fn hold(self, at: usize, frontier: usize) -> usize {
        let rows = match self.seal {
            Seal::Partial(_) | Seal::Off if at == frontier => return at,
            Seal::Off => return if self.align > 0 { at } else { 0 },
            Seal::Partial(rows) | Seal::All(rows) => rows,
        };
        if at % rows == 0 {
            if at == frontier || self.align > 0 { at } else { 0 }
        } else if self.align > 0 && self.replay.is_none() {
            at - at % rows
        } else {
            0
        }
    }

    /// Tokens a match of `common` against a frontier at `frontier` saves ([`Self::hold`]).
    pub fn skipped(self, common: usize, frontier: usize) -> usize {
        let saved = if common == frontier {
            common
        } else if self.align == 0 {
            0
        } else {
            (common / self.align * self.align).saturating_sub(self.replay.unwrap_or(0))
        };
        self.hold(saved, frontier)
    }
}

struct Node<T> {
    edge: Vec<u32>,
    value: Option<(u64, T)>,
    children: BTreeMap<u32, Node<T>>,
}
#[derive(Clone, Copy)]
struct Reusable {
    common: usize,
    frontier: usize,
    clock: u64,
}
impl Reusable {
    fn skipped(self, rule: ReuseRule) -> usize {
        rule.skipped(self.common, self.frontier)
    }
    fn rank(self, rule: ReuseRule) -> (usize, bool) {
        rule.rank(self.common, self.frontier, self.skipped(rule))
    }
}
impl<T> Node<T> {
    fn empty(edge: Vec<u32>) -> Self {
        Self {
            edge,
            value: None,
            children: BTreeMap::new(),
        }
    }
    fn insert(&mut self, tokens: &[u32], value: T, clock: u64) -> bool {
        if tokens.is_empty() {
            return self.value.replace((clock, value)).is_none();
        }
        let child = self
            .children
            .entry(tokens[0])
            .or_insert_with(|| Self::empty(tokens.to_vec()));
        let common = child
            .edge
            .iter()
            .zip(tokens)
            .take_while(|(a, b)| a == b)
            .count();
        if common < child.edge.len() {
            let mut old = std::mem::replace(child, Self::empty(tokens[..common].to_vec()));
            old.edge.drain(..common);
            child.children.insert(old.edge[0], old);
        }
        child.insert(&tokens[common..], value, clock)
    }
    fn lookup<'a>(
        &'a mut self,
        tokens: &[u32],
        position: usize,
        clock: u64,
    ) -> Option<(usize, &'a T)> {
        if let Some(first) = tokens.first() {
            if let Some(child) = self.children.get_mut(first) {
                if tokens.starts_with(&child.edge) {
                    let length = child.edge.len();
                    if let Some(found) = child.lookup(&tokens[length..], position + length, clock) {
                        return Some(found);
                    }
                }
            }
        }
        self.value.as_mut().map(|(used, value)| {
            *used = clock;
            (position, &*value)
        })
    }
    fn oldest(&self) -> Option<u64> {
        self.value
            .as_ref()
            .map(|v| v.0)
            .into_iter()
            .chain(self.children.values().filter_map(Self::oldest))
            .min()
    }
    fn any_frontier(&self, position: usize) -> Option<Reusable> {
        self.value
            .as_ref()
            .map(|&(clock, _)| Reusable {
                common: position,
                frontier: position,
                clock,
            })
            .or_else(|| {
                self.children
                    .values()
                    .find_map(|child| child.any_frontier(position + child.edge.len()))
            })
    }
    fn find_reusable(&self, tokens: &[u32], position: usize, rule: ReuseRule) -> Option<Reusable> {
        let mut best = self.value.as_ref().map(|&(clock, _)| Reusable {
            common: position,
            frontier: position,
            clock,
        });
        if let Some(child) = tokens.first().and_then(|first| self.children.get(first)) {
            let common = child
                .edge
                .iter()
                .zip(tokens)
                .take_while(|(a, b)| a == b)
                .count();
            let candidate = if common == child.edge.len() {
                child.find_reusable(&tokens[common..], position + common, rule)
            } else {
                child
                    .any_frontier(position + child.edge.len())
                    .map(|found| Reusable {
                        common: position + common,
                        ..found
                    })
            };
            if let Some(candidate) = candidate {
                if best.is_none_or(|old| candidate.rank(rule) > old.rank(rule)) {
                    best = Some(candidate);
                }
            }
        }
        if best.is_none() && position > 0 {
            best = self.any_frontier(position).map(|found| Reusable {
                common: position,
                ..found
            });
        }
        best.filter(|found| found.skipped(rule) > 0)
    }
    fn value_at_clock(&self, clock: u64) -> Option<&T> {
        self.value.as_ref().filter(|(used, _)| *used == clock).map(|(_, value)| value)
            .or_else(|| self.children.values().find_map(|child| child.value_at_clock(clock)))
    }
    fn refresh(&mut self, old: u64, new: u64) -> Option<&T> {
        if let Some((clock, value)) = self.value.as_mut() {
            if *clock == old {
                *clock = new;
                return Some(value);
            }
        }
        self.children
            .values_mut()
            .find_map(|child| child.refresh(old, new))
    }
    fn exact_clock(&self, tokens: &[u32]) -> Option<u64> {
        if tokens.is_empty() {
            return self.value.as_ref().map(|v| v.0);
        }
        let child = self.children.get(&tokens[0])?;
        tokens
            .strip_prefix(child.edge.as_slice())
            .and_then(|rest| child.exact_clock(rest))
    }
    fn collect<'n>(&'n self, values: &mut Vec<&'n T>) {
        values.extend(self.value.as_ref().map(|(_, value)| value));
        for child in self.children.values() {
            child.collect(values);
        }
    }
    fn oldest_where(&self, keep: &dyn Fn(&T) -> bool) -> Option<u64> {
        self.value
            .as_ref()
            .filter(|(_, value)| !keep(value))
            .map(|v| v.0)
            .into_iter()
            .chain(self.children.values().filter_map(|child| child.oldest_where(keep)))
            .min()
    }
    fn evict(&mut self, clock: u64) -> Option<T> {
        let mut evicted = match self.value.as_ref() {
            Some((c, _)) if *c == clock => self.value.take().map(|(_, value)| value),
            _ => None,
        };
        for child in self.children.values_mut() {
            if let Some(value) = child.evict(clock) {
                evicted = Some(value);
            }
        }
        self.children
            .retain(|_, child| child.value.is_some() || !child.children.is_empty());
        for child in self.children.values_mut() {
            while child.value.is_none() && child.children.len() == 1 {
                let (_, next) = child.children.pop_first().unwrap();
                child.edge.extend(next.edge);
                child.value = next.value;
                child.children = next.children;
            }
        }
        evicted
    }
}
pub struct Radix<T> {
    root: Node<T>,
    clock: u64,
    entries: usize,
    limit: usize,
    rule: ReuseRule,
}
impl<T> Radix<T> {
    /// A bank under V4.1's reuse rule.
    pub fn new(limit: usize) -> Self {
        Self::with_rule(limit, ReuseRule::V41)
    }
    pub fn with_rule(limit: usize, rule: ReuseRule) -> Self {
        Self {
            root: Node::empty(Vec::new()),
            clock: 0,
            entries: 0,
            limit,
            rule,
        }
    }
    pub fn rule(&self) -> ReuseRule {
        self.rule
    }
    /// Insert, evicting the least recently used entry if the bank is over its limit; returns
    /// that evicted entry so its owner can act before it is dropped.
    pub fn insert(&mut self, tokens: &[u32], value: T) -> Option<T> {
        if self.limit == 0 || tokens.is_empty() {
            return None;
        }
        self.clock = self
            .clock
            .checked_add(1)
            .expect("prefix access clock exhausted");
        self.entries += usize::from(self.root.insert(tokens, value, self.clock));
        let mut evicted = None;
        while self.entries > self.limit {
            evicted = self.evict_oldest();
        }
        evicted
    }
    pub fn lookup(&mut self, tokens: &[u32]) -> Option<(usize, &T)> {
        self.clock = self
            .clock
            .checked_add(1)
            .expect("prefix access clock exhausted");
        self.root.lookup(tokens, 0, self.clock)
    }
    /// Select under the reuse rule: the most rows saved, an exact ancestor on a tie.
    pub fn lookup_reusable(&mut self, tokens: &[u32]) -> Option<(usize, usize, &T)> {
        let found = self.root.find_reusable(tokens, 0, self.rule)?;
        self.clock = self
            .clock
            .checked_add(1)
            .expect("prefix access clock exhausted");
        let value = self
            .root
            .refresh(found.clock, self.clock)
            .expect("selected retained frontier");
        Some((found.common, found.frontier, value))
    }
    /// Read-only lookup: no clocks or LRU order change, even on a hit.
    pub fn peek_reusable(&self, tokens: &[u32]) -> Option<(usize, usize, &T)> {
        let found = self.root.find_reusable(tokens, 0, self.rule)?;
        Some((found.common, found.frontier, self.root.value_at_clock(found.clock)?))
    }
    /// Retained entries in this bank.
    pub fn entries(&self) -> usize {
        self.entries
    }
    /// Every retained entry, in no particular order. Read-only: no clock or LRU order changes.
    pub fn values(&self) -> Vec<&T> {
        let mut values = Vec::with_capacity(self.entries);
        self.root.collect(&mut values);
        values
    }
    /// Values in this bank's eviction order, without changing the access clocks.
    pub fn eviction_order(&self) -> Vec<&T> {
        fn collect<'a, T>(node: &'a Node<T>, out: &mut Vec<(u64, &'a T)>) {
            if let Some((clock, value)) = &node.value { out.push((*clock, value)); }
            for child in node.children.values() { collect(child, out); }
        }
        let mut values = Vec::with_capacity(self.entries);
        collect(&self.root, &mut values);
        values.sort_unstable_by_key(|(clock, _)| *clock);
        values.into_iter().map(|(_, value)| value).collect()
    }

    /// The bound this bank was created with; zero disables retention entirely.
    pub fn limit(&self) -> usize {
        self.limit
    }
    /// True when no entry and no edge remain: eviction has fully collapsed the tree.
    pub fn is_empty(&self) -> bool {
        self.root.value.is_none() && self.root.children.is_empty()
    }
    pub fn evict_one(&mut self) -> bool {
        self.evict_oldest().is_some()
    }
    /// Evict the least recently used entry and return it; `None` when empty.
    pub fn evict_oldest(&mut self) -> Option<T> {
        let oldest = self.root.oldest()?;
        let evicted = self.root.evict(oldest);
        self.entries -= 1;
        evicted
    }
    /// Evict the least recently used entry for which `keep` is false and return it.
    pub fn evict_oldest_where(&mut self, keep: &dyn Fn(&T) -> bool) -> Option<T> {
        let oldest = self.root.oldest_where(keep)?;
        let evicted = self.root.evict(oldest);
        self.entries -= 1;
        evicted
    }
    /// Remove and return the entry whose token sequence is exactly `tokens`.
    pub fn remove_exact(&mut self, tokens: &[u32]) -> Option<T> {
        let clock = self.root.exact_clock(tokens)?;
        let removed = self.root.evict(clock);
        self.entries -= 1;
        removed
    }
}
/// Prompt repeats and completed agentic turns have separate bounded banks.
/// A turn slot cannot be consumed by its own prompt snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SnapshotKind {
    Prompt,
    Turn,
}
pub struct Retention<T> {
    prompts: Radix<T>,
    turns: Radix<T>,
}
impl<T> Retention<T> {
    /// Both banks under V4.1's reuse rule.
    pub fn new(limit: usize) -> Self {
        Self::with_rule(limit, ReuseRule::V41)
    }
    pub fn with_rule(limit: usize, rule: ReuseRule) -> Self {
        Self { prompts: Radix::with_rule(limit, rule), turns: Radix::with_rule(limit, rule) }
    }
    pub fn rule(&self) -> ReuseRule {
        self.prompts.rule
    }
    pub fn bank(&self, kind: SnapshotKind) -> &Radix<T> {
        match kind {
            SnapshotKind::Prompt => &self.prompts,
            SnapshotKind::Turn => &self.turns,
        }
    }
    pub fn bank_mut(&mut self, kind: SnapshotKind) -> &mut Radix<T> {
        match kind { SnapshotKind::Prompt => &mut self.prompts, SnapshotKind::Turn => &mut self.turns }
    }
    pub fn lookup_reusable(&mut self, tokens: &[u32]) -> Option<(usize, usize, &T)> {
        let rule = self.prompts.rule;
        let prompt = self.prompts.root.find_reusable(tokens, 0, rule);
        let turn = self.turns.root.find_reusable(tokens, 0, self.turns.rule);
        // Prefer completed turns on a tie. Refresh only the chosen bank's LRU.
        let kind = match (prompt, turn) {
            (Some(p), Some(t)) if p.rank(rule) > t.rank(rule) => SnapshotKind::Prompt,
            (_, Some(_)) => SnapshotKind::Turn,
            (Some(_), None) => SnapshotKind::Prompt,
            (None, None) => return None,
        };
        self.bank_mut(kind).lookup_reusable(tokens)
    }
    /// The same selection as lookup, without refreshing either bank.
    pub fn peek_reusable(&self, tokens: &[u32]) -> Option<(usize, usize, &T)> {
        let prompt = self.prompts.peek_reusable(tokens);
        let turn = self.turns.peek_reusable(tokens);
        match (prompt, turn) {
            (Some(p), Some(t)) if self.rule().rank(p.0, p.1, self.rule().skipped(p.0, p.1))
                > self.rule().rank(t.0, t.1, self.rule().skipped(t.0, t.1)) => Some(p),
            (_, Some(t)) => Some(t),
            (p, None) => p,
        }
    }
    /// `evict_one`, returning the evicted entry and its bank.
    pub fn evict_oldest(&mut self) -> Option<(SnapshotKind, T)> {
        self.prompts
            .evict_oldest()
            .map(|value| (SnapshotKind::Prompt, value))
            .or_else(|| self.turns.evict_oldest().map(|value| (SnapshotKind::Turn, value)))
    }
    /// Every retained entry of both banks, in no particular order. Read-only.
    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.prompts.values().into_iter().chain(self.turns.values())
    }
    /// `evict_oldest` restricted to entries for which `keep` is false, same bank order.
    pub fn evict_one_where(&mut self, keep: &dyn Fn(&T) -> bool) -> Option<(SnapshotKind, T)> {
        self.prompts
            .evict_oldest_where(keep)
            .map(|value| (SnapshotKind::Prompt, value))
            .or_else(|| self.turns.evict_oldest_where(keep).map(|value| (SnapshotKind::Turn, value)))
    }
    pub fn evict_one(&mut self) -> bool {
        // Under global-page pressure, reclaim prompt snapshots before completed
        // turns; their pages may remain shared until the turn also expires.
        self.evict_oldest().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, rc::Rc};

    /// V4.1's rule is pinned: `Radix::new`/`Retention::new` keep {2, Some(128)}, which is the
    /// formula the engine shipped with (`(common / 2 * 2) - 128` for partial matches).
    #[test]
    fn v41_reuse_rule_is_pinned() {
        assert_eq!(ReuseRule::V41, ReuseRule { align: 2, replay: Some(128), seal: Seal::Off });
        assert_eq!(Radix::<u8>::new(4).rule(), ReuseRule::V41);
        assert_eq!(Retention::<u8>::new(4).rule(), ReuseRule::V41);
        for frontier in [1usize, 2, 127, 128, 129, 130, 255, 256, 4096, 4243] {
            for common in 0..=frontier {
                let old = if common == frontier { common } else { (common / 2 * 2).saturating_sub(128) };
                assert_eq!(ReuseRule::V41.skipped(common, frontier), old, "{common}/{frontier}");
            }
        }
    }

    #[test]
    fn paged_and_exact_rules_resume_where_their_state_is_valid() {
        let tokens: Vec<u32> = (1..=300).collect();
        let mut partial = tokens[..200].to_vec();
        partial.push(9999);
        let mut paged = Radix::with_rule(4, ReuseRule::paged(64));
        paged.insert(&tokens, 300);
        // 200 common tokens resume at the last whole page, 192, with no replay.
        let (common, frontier, _) = paged.lookup_reusable(&partial).unwrap();
        assert_eq!(ReuseRule::paged(64).skipped(common, frontier), 192);
        assert!(paged.lookup_reusable(&tokens[..63]).is_none());
        let mut exact = Retention::with_rule(4, ReuseRule::EXACT);
        exact.bank_mut(SnapshotKind::Prompt).insert(&tokens, 300);
        assert!(exact.lookup_reusable(&partial).is_none());
        let mut longer = tokens.clone();
        longer.extend([7, 8, 9]);
        assert_eq!(exact.lookup_reusable(&longer), Some((300, 300, &300)));
        assert_eq!(exact.lookup_reusable(&tokens), Some((300, 300, &300)));
        // An exact ancestor still wins over a longer entry that only matches partially.
        exact.bank_mut(SnapshotKind::Turn).insert(&tokens[..100], 100);
        assert_eq!(exact.lookup_reusable(&partial), Some((100, 100, &100)));
        assert!(!ReuseRule::EXACT.partial() && ReuseRule::V41.partial());
    }
    #[test]
    fn twenty_four_completed_turns_do_not_compete_with_prompt_snapshots() {
        let mut retained = Retention::new(24);
        for i in 100..124 {
            retained.bank_mut(SnapshotKind::Prompt).insert(&[i, 1], (false, i));
            retained.bank_mut(SnapshotKind::Turn).insert(&[i, 1, 2], (true, i));
        }
        assert_eq!((retained.prompts.entries, retained.turns.entries), (24, 24));
        for i in 100..124 {
            assert_eq!(retained.lookup_reusable(&[i, 1]), Some((2, 2, &(false, i))));
            assert_eq!(retained.lookup_reusable(&[i, 1, 2, 3]), Some((3, 3, &(true, i))));
        }
        for i in 200..224 {
            retained.bank_mut(SnapshotKind::Prompt).insert(&[i, 1], (false, i));
        }
        for i in 100..124 {
            assert_eq!(retained.lookup_reusable(&[i, 1, 2, 3]), Some((3, 3, &(true, i))));
        }
        retained.bank_mut(SnapshotKind::Turn).insert(&[999, 1, 2], (true, 999));
        assert!(retained.lookup_reusable(&[100, 1, 2, 3]).is_none());
        assert_eq!(retained.turns.entries, 24);
        for _ in 0..24 { assert!(retained.evict_one()); }
        assert_eq!((retained.prompts.entries, retained.turns.entries), (0, 24));
        for _ in 0..24 { assert!(retained.evict_one()); }
        assert!(!retained.evict_one());
        let mut disabled = Retention::new(0);
        disabled.bank_mut(SnapshotKind::Turn).insert(&[1], (true, 1));
        assert!(disabled.lookup_reusable(&[1]).is_none());
    }

    #[test]
    fn values_visit_every_entry_of_both_banks_without_touching_lru_order() {
        let mut retained = Retention::new(8);
        retained.bank_mut(SnapshotKind::Prompt).insert(&[1, 2], 12);
        retained.bank_mut(SnapshotKind::Prompt).insert(&[1, 2, 3], 123);
        retained.bank_mut(SnapshotKind::Prompt).insert(&[4], 4);
        retained.bank_mut(SnapshotKind::Turn).insert(&[1, 2, 3, 5], 1235);
        let mut values: Vec<u32> = retained.values().copied().collect();
        values.sort_unstable();
        assert_eq!(values, [4, 12, 123, 1235]);
        // [1, 2] is still the oldest prompt entry: visiting refreshed nothing.
        assert_eq!(retained.evict_oldest(), Some((SnapshotKind::Prompt, 12)));
        assert_eq!(retained.values().count(), 3);
        assert_eq!(Retention::<u32>::new(4).values().count(), 0);
    }

    /// Contract pin: generated-turn retention is opportunistic, prompt-prefix
    /// reuse is the guarantee. A child that re-renders a completed turn from text
    /// may re-tokenize it differently; the completed turn then matches only
    /// partially and, because a partial match replays a 128-token encoder window,
    /// it saves less computation than the exact prompt ancestor. The reuse rule
    /// therefore selects the prompt snapshot and the reported frontier is the
    /// prompt length, not the completed turn. This is the v10 65536/262144 shape
    /// (`hit == context`) and the reason it is not a runtime publication fault.
    #[test]
    fn short_partial_completed_turn_defers_to_the_exact_prompt_snapshot() {
        let context = 4096usize;
        let prompt: Vec<u32> = (1..=context as u32).collect();
        let mut turn = prompt.clone();
        turn.extend(10_000..10_079); // 79-token completed turn (v10 65536 shape)
        let mut retained = Retention::new(8);
        retained.bank_mut(SnapshotKind::Prompt).insert(&prompt, "prompt");
        retained.bank_mut(SnapshotKind::Turn).insert(&turn, "turn");
        // The child re-sends the prompt, a turn that re-encodes with one token
        // different before the end, and then its own instruction.
        let mut divergent = turn.clone();
        divergent[context + 78] = 77_777;
        divergent.extend(20_000..20_044);
        assert_eq!(
            retained.lookup_reusable(&divergent),
            Some((context, context, &"prompt"))
        );
        // The same child whose turn round-trips exactly reuses the whole turn.
        let mut exact = turn.clone();
        exact.extend(20_000..20_044);
        assert_eq!(
            retained.lookup_reusable(&exact),
            Some((context + 79, context + 79, &"turn"))
        );
    }

    #[test]
    fn v41_takes_the_deeper_partial_across_banks() {
        let prompt: Vec<u32> = (1..=512).collect();
        let mut branch = prompt.clone();
        branch.extend(513..=1500);
        let mut divergent = branch.clone();
        divergent[1001] = 77_777;
        for kind in [SnapshotKind::Prompt, SnapshotKind::Turn] {
            let mut retained = Retention::new(8);
            retained.bank_mut(kind).insert(&prompt, "ancestor");
            retained.bank_mut(SnapshotKind::Prompt).insert(&branch, "branch");
            // The partial saves 872 rows against the ancestor's 512.
            assert!(ReuseRule::V41.skipped(1001, 1500) > prompt.len());
            assert_eq!(retained.peek_reusable(&divergent), Some((1001, 1500, &"branch")));
            assert_eq!(retained.lookup_reusable(&divergent), Some((1001, 1500, &"branch")));
        }
    }

    /// Problem 1 of #2455's follow-up: an evicted conversation leaves a shallow exact ancestor
    /// and a deep partial. Ranking is by rows left to compute; an exact ancestor wins only ties.
    #[test]
    fn v41_ranks_by_rows_saved_and_breaks_ties_to_the_exact_ancestor() {
        let long: Vec<u32> = (1..=100_000).collect();
        for kind in [SnapshotKind::Prompt, SnapshotKind::Turn] {
            for (ancestor, divergence, wins) in [
                // 2K ancestor vs a 100K partial replaying 128 rows: the partial saves ~98K more.
                (2_000, 99_999, "partial"),
                // The partial saves exactly the ancestor's rows: the exact ancestor wins the tie.
                (90_000, 90_000 + 128, "ancestor"),
                // Two rows more: the partial wins.
                (90_000, 90_000 + 130, "partial"),
            ] {
                let mut retained = Retention::new(8);
                retained.bank_mut(kind).insert(&long[..ancestor], "ancestor");
                retained.bank_mut(SnapshotKind::Prompt).insert(&long, "partial");
                let mut query = long[..divergence].to_vec();
                query.push(7);
                let (common, frontier, &found) = retained.peek_reusable(&query).unwrap();
                assert_eq!(found, wins, "{kind:?} ancestor {ancestor} divergence {divergence}");
                assert_eq!(retained.lookup_reusable(&query).map(|f| *f.2), Some(wins));
                let saved = ReuseRule::V41.skipped(common, frontier);
                if wins == "partial" { assert!(saved > ancestor); } else { assert_eq!(saved, ancestor); }
            }
        }
        // Paged and exact rules rank the same way.
        let mut paged = Radix::with_rule(4, ReuseRule::paged(64));
        paged.insert(&long[..128], 128);
        paged.insert(&long[..1000], 1000);
        let mut query = long[..200].to_vec();
        query.push(7);
        assert_eq!(paged.lookup_reusable(&query).map(|f| *f.2), Some(1000));
        assert!(!ReuseRule::EXACT.approximate_partial() && !ReuseRule::paged(64).approximate_partial());
        assert!(ReuseRule::V41.approximate_partial());
    }

    /// #1484 I2: under a seal that holds exact ancestors (a BMS open page no mark carries), a
    /// 100-row Turn is held to 64 rows and is a partial match there: it restores no mark. The
    /// sealed 64-row Prompt resumes at its own frontier with its mark, so it wins the tie.
    #[test]
    fn a_held_short_ancestor_ranks_as_partial_and_loses_the_tie_to_a_sealed_exact_one() {
        let tokens: Vec<u32> = (1..=100).collect();
        let rule = OpenPageRows::NotCarried.rule(ReuseRule::paged(4));
        assert_eq!(rule.skipped(100, 100), 64);
        assert_eq!(rule.rank(100, 100, 64), (64, false));
        assert_eq!(rule.rank(64, 64, 64), (64, true));
        let mut retained = Retention::with_rule(4, rule);
        retained.bank_mut(SnapshotKind::Prompt).insert(&tokens[..64], "sealed prompt");
        retained.bank_mut(SnapshotKind::Turn).insert(&tokens, "held-short turn");
        assert_eq!(retained.peek_reusable(&tokens).map(|f| *f.2), Some("sealed prompt"));
        assert_eq!(retained.lookup_reusable(&tokens).map(|f| *f.2), Some("sealed prompt"));
        // Carried by the mark, the Turn is exact at 100 and saves more.
        let mut carried = Retention::with_rule(4, OpenPageRows::CarriedByMark.rule(ReuseRule::paged(4)));
        carried.bank_mut(SnapshotKind::Prompt).insert(&tokens[..64], "sealed prompt");
        carried.bank_mut(SnapshotKind::Turn).insert(&tokens, "turn");
        assert_eq!(carried.lookup_reusable(&tokens).map(|f| *f.2), Some("turn"));
    }

    /// Seals hold resumes: every one under `All`, markless (partial) ones under `Partial`; a
    /// rule without partial reuse, or with a replay window, does not round down to the seal.
    #[test]
    fn seals_hold_resumes_to_sealed_boundaries() {
        let paged = ReuseRule::paged(4);
        let all = paged.sealed(Seal::All(64));
        let partial = paged.sealed(Seal::Partial(64));
        assert_eq!((all.hold(100, 100), all.hold(150, 200), all.hold(128, 200)), (64, 128, 128));
        assert_eq!((partial.hold(100, 100), partial.hold(150, 200), partial.hold(64, 200)), (100, 128, 64));
        assert_eq!((paged.hold(150, 200), paged.hold(200, 200)), (150, 200));
        let exact = ReuseRule::EXACT;
        assert_eq!((exact.hold(150, 200), exact.hold(200, 200)), (0, 200));
        assert_eq!((exact.sealed(Seal::All(64)).hold(200, 200), exact.sealed(Seal::All(64)).hold(192, 192)), (0, 192));
        assert_eq!(exact.sealed(Seal::Partial(64)).hold(200, 200), 200);
        let replay = ReuseRule { align: 64, replay: Some(100), seal: Seal::Partial(64) };
        assert_eq!((replay.hold(150, 200), replay.hold(128, 200), replay.skipped(300, 400)), (0, 128, 0));
        for at in 0..=300 {
            for rule in [all, partial, exact.sealed(Seal::All(64)), replay] {
                let held = rule.hold(at, 300);
                assert!(held <= at && (held == 300 && rule.seal != Seal::All(64) || held % 64 == 0), "{rule:?} {at}");
            }
        }
    }

    #[test]
    fn partial_radix_match_accounts_for_alignment_replay_and_exact_ancestors() {
        let tokens: Vec<u32> = (1..=512).collect();
        let mut radix = Radix::new(16);
        radix.insert(&tokens, 512);
        let mut partial = tokens[..451].to_vec();
        partial.push(9999);
        assert_eq!(radix.lookup_reusable(&partial), Some((451, 512, &512)));
        radix.insert(&tokens[..384], 384);
        // Replaying at 450 only skips 322 tokens; the populated 384-token
        // ancestor skips more work and preserves its complete window state.
        assert_eq!(radix.lookup_reusable(&partial), Some((384, 384, &384)));
        assert_eq!(radix.lookup_reusable(&tokens), Some((512, 512, &512)));
        assert!(radix.lookup_reusable(&tokens[..128]).is_none());
        assert!(radix.lookup_reusable(&[9999]).is_none());
        assert_eq!(
            radix.lookup_reusable(&tokens[..258]),
            Some((258, 384, &384))
        );
        assert!(radix.evict_one());
        assert_eq!(radix.entries, 1);
        assert_eq!(
            radix.lookup_reusable(&tokens[..258]),
            Some((258, 384, &384))
        );
        assert!(radix.evict_one());
        assert_eq!(radix.entries, 0);
        assert!(radix.root.children.is_empty());
    }

    #[test]
    fn token_radix_splits_edges_and_returns_longest_retained_frontier() {
        let mut radix = Radix::new(16);
        radix.insert(&[10, 20, 30, 40], 4);
        radix.insert(&[10, 20], 2);
        radix.insert(&[10, 20, 50], 3);
        assert_eq!(radix.lookup(&[10, 20, 30, 40, 60]), Some((4, &4)));
        assert_eq!(radix.lookup(&[10, 20, 30]), Some((2, &2)));
        assert_eq!(radix.lookup(&[10, 20, 50]), Some((3, &3)));
        assert!(radix.lookup(&[10]).is_none());
        assert!(radix.lookup(&[99, 20]).is_none());
        radix.insert(&[10, 20], 99);
        assert_eq!(radix.entries, 3);
        assert_eq!(radix.lookup(&[10, 20]), Some((2, &99)));
    }
    #[test]
    fn evict_oldest_where_skips_kept_entries_in_bank_order() {
        let mut retained = Retention::new(16);
        retained.bank_mut(SnapshotKind::Prompt).insert(&[1, 2], "p-old");
        retained.bank_mut(SnapshotKind::Prompt).insert(&[1, 3], "p-new");
        retained.bank_mut(SnapshotKind::Turn).insert(&[9, 9], "t-old");
        let keep = |v: &&str| *v == "p-old";
        assert_eq!(retained.evict_one_where(&keep), Some((SnapshotKind::Prompt, "p-new")));
        assert_eq!(retained.lookup_reusable(&[1, 3]), None);
        assert_eq!(retained.lookup_reusable(&[1, 2]), Some((2, 2, &"p-old")));
        assert_eq!(retained.evict_one_where(&keep), Some((SnapshotKind::Turn, "t-old")));
        assert_eq!(retained.lookup_reusable(&[9, 9]), None);
        assert_eq!(retained.evict_one_where(&keep), None);
        assert_eq!(retained.bank(SnapshotKind::Prompt).entries(), 1);
        assert_eq!(retained.evict_oldest(), Some((SnapshotKind::Prompt, "p-old")));
        assert!(retained.bank(SnapshotKind::Prompt).is_empty());
    }
    #[test]
    fn radix_eviction_drops_saved_owners_and_preserves_recent_branch() {
        struct Owner(Rc<Cell<usize>>);
        impl Drop for Owner {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }
        let dropped = Rc::new(Cell::new(0));
        let mut radix = Radix::new(2);
        radix.insert(&[1, 2], Owner(dropped.clone()));
        radix.insert(&[1, 2, 3], Owner(dropped.clone()));
        radix.lookup(&[1, 2]);
        radix.insert(&[1, 4], Owner(dropped.clone()));
        assert_eq!(dropped.get(), 1);
        assert_eq!(radix.lookup(&[1, 2, 3]).unwrap().0, 2);
        assert!(radix.evict_one());
        assert!(radix.evict_one());
        assert!(!radix.evict_one());
        assert_eq!(dropped.get(), 3);
        assert!(radix.root.children.is_empty());
    }
}

#[cfg(test)]
mod staging_tests {
    use super::*;
    #[test]
    fn device_mark_budget_overrides_lane_floor() {
        for c in [1, 4, 16, 17, 32, 64, 65, 128] {
            let entries = crate::concurrency::prefix_entries(c);
            for budget in [0, 1, 1023, 1024, 2048, 8192] {
                let slots = mark_slots_for(c, entries, 1024, budget);
                assert!(slots * 1024 <= budget, "C{c}: {slots} marks exceed {budget}");
            }
            assert_eq!(mark_slots_for(c, 0, 1024, u64::MAX), 0);
        }
    }
    /// Resolves an automatic budget where every mark takes `per_mark` tokens of the pool; also returns the plans it took.
    fn resolve_marks(marks: PrefixMarks, pool: u64, context: u64, per_mark: f64) -> (u64, usize) {
        let mut plans = 0;
        let slots = marks.resolve(pool, context, |slots| {
            plans += 1;
            let left = pool.saturating_sub(((slots - marks.slots) as f64 * per_mark) as u64);
            Ok::<_, std::convert::Infallible>(Some(left / 256 * 256))
        }).unwrap();
        (slots, plans)
    }

    #[test]
    fn an_automatic_mark_budget_follows_the_pool_within_its_share() {
        let marks = |mark_bytes, slots| PrefixMarks { lanes: 32, entries: 40, mark_bytes, slots };
        // The pool pays for all marks the snapshots take: one plan answers it.
        let nemo = marks(59_187_200, 36);
        assert_eq!(nemo.wanted(3_395_904), 82);
        assert_eq!(resolve_marks(nemo, 3_395_904, 1 << 20, 7_473.), (81, 2));
        assert_eq!(resolve_marks(marks(64_544_416, 33), 6_958_080, 262_144, 5_846.), (82, 1));
        // Few marks fit a tenth of the pool, and the lanes' number costs more than a fifth: stay at the tenth.
        assert_eq!(resolve_marks(marks(273_546_000, 7), 2_508_032, 1 << 20, 44_113.).0, 12);
        // A tenth holds fewer than the lanes need, a fifth holds them.
        let images = marks(59_187_200, 36);
        assert_eq!(resolve_marks(images, 1_400_000, 1 << 20, 7_473.).0, 66);
        // The same, but then a full context would no longer fit.
        assert_eq!(resolve_marks(images, 1_400_000, 1_180_000, 7_473.).0, 54);
        // Marks that already hold what is retained never ask for another plan.
        assert_eq!(resolve_marks(marks(1_724_416, 82), 15_044_800, 1 << 20, 272.), (82, 0));
        assert_eq!(resolve_marks(PrefixMarks { entries: 0, slots: 0, ..nemo }, 3_395_904, 1 << 20, 7_473.), (0, 0));
        assert_eq!(resolve_marks(PrefixMarks { entries: 8, ..nemo }, 3_395_904, 1 << 20, 7_473.), (36, 0));
        // A small pool wants no more marks than the lanes need.
        assert_eq!(nemo.wanted(65_536), 66);
        assert_eq!(nemo.wanted(131_072), 67);
    }

    #[test]
    fn an_automatic_mark_budget_keeps_what_the_launch_already_has() {
        let marks = PrefixMarks { lanes: 32, entries: 40, mark_bytes: 59_187_200, slots: 36 };
        // Every larger number would move an expert layer, or does not fit at all.
        assert_eq!(marks.resolve(3_395_904, 1 << 20, |_| Ok::<_, ()>(None)), Ok(36));
        // Some fit before the first layer moves.
        assert_eq!(marks.resolve(3_395_904, 1 << 20, |slots| Ok::<_, ()>((slots <= 50).then_some(3_300_000))), Ok(50));
        // The pool is smaller than one context: no mark may shrink it.
        assert_eq!(resolve_marks(marks, 900_000, 1 << 20, 7_473.).0, 36);
        // A fixed pool beside free memory costs nothing.
        assert_eq!(resolve_marks(marks, 1 << 20, 1 << 20, 0.), (74, 1));
        assert_eq!(marks.resolve(3_395_904, 1 << 20, |_| Err::<Option<u64>, _>("planner")), Err("planner"));
        for slots in [0, 1, 36, 66, 82] {
            let budget = marks.budget_mib(slots) << 20;
            assert_eq!(mark_slots_for(32, 40, marks.mark_bytes, budget), slots, "the budget names the number exactly");
        }
    }

    #[test]
    fn marks_keep_the_drafter_with_a_host_tier_unless_told_otherwise() {
        for (text, with, without) in [("auto", true, false), ("on", true, true), ("off", false, false)] {
            let option: PrefixDraft = text.parse().unwrap();
            assert_eq!((option.keeps(true), option.keeps(false), option.to_string().as_str()), (with, without, text));
        }
        assert_eq!(PrefixDraft::default(), PrefixDraft::Auto);
        assert!("yes".parse::<PrefixDraft>().is_err());
    }
    #[test]
    fn host_working_set_is_constant_and_host_off_is_legacy() {
        for lanes in [1, 2, 8, 16, 128] {
            for entries in [0, 1, 20, 128] {
                assert_eq!(mark_slots_with_host(lanes, entries, 428 << 20, 2 << 30, true),
                    if entries == 0 { 0 } else { 2 });
                assert_eq!(mark_slots_with_host(lanes, entries, 428 << 20, 2 << 30, false),
                    mark_slots_for(lanes, entries, 428 << 20, 2 << 30));
            }
        }
    }
    #[test]
    fn host_budget_charges_two_marks_per_conversation_and_capacity_uses_size_classes() {
        let g = HostCacheGeometry { unit_rows: 64, page_bytes: 512, mark_bytes: 140, draft_bytes: 0, draft_page_bytes: 0 };
        assert_eq!(g.required_bytes(65, 2, 1024), Some(8 * 1024));
        assert_eq!(g.conversations(8 * 1024, 65, 1024), 6);
        assert_eq!(g.conversations(7 * 1024, 65, 1024), 5);
        assert_eq!(g.conversations(0, 65, 1024), 0);
        assert_eq!(g.conversations(1024, 0, 1024), 0);
    }
}

pub use crate::kv_tier_sizing::{
    plan_kv_tier_host_vault, upper_spark_vault_units, KvTierHostVaultError, KvTierHostVaultPlan,
    KvTierHostVaultRequest, KvTierMarkSizingMode, KvTierPinnedChunkPlan,
    AUTO_SPARK_MARK_MAX_BYTES, DEFAULT_KV_TIER_MIN_TOKENS, DEFAULT_MARK_SIZING_TOKENS,
    KV_TIER_PINNED_CHUNK_CAP_BYTES, MAX_MARK_QUOTA_SHARE_DIVISOR,
};

/// Structured `[UNQUALIFIED_WORK]` area name for opt-in `#1521` KV tiering (`--kv-tier`).
pub const KV_TIER_UNQUALIFIED_AREA: &str = "kv_tier";

/// Planner/admission mode for opt-in `#1521` Landing 1 exclusive whole-page KV tiering
/// (`--kv-tier` / `CUTEAFD_KV_TIER`), shared by `cuteafd-core`, `cuteafd-loader-*`, and
/// `cuteafd-daemon*`. Default [`Self::Off`] keeps v10 plans and memory owners 100% unchanged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvTierPlanMode {
    #[default]
    Off,
    /// Exclusive Spark `#1519` RDMA KV vault only (zero coordinator DDR5 prefix backing).
    Spark,
    /// Spark `#1519` RDMA KV vault primary + pinned coordinator Host DDR5 fallback within
    /// `HOST_CACHE_BYTES`.
    SparkDdr5,
    /// Exclusive pinned coordinator Host DDR5 backing within `HOST_CACHE_BYTES`.
    HostDdr5,
}

impl KvTierPlanMode {
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub const fn uses_spark(self) -> bool {
        matches!(self, Self::Spark | Self::SparkDdr5)
    }

    pub const fn uses_host_ddr5(self) -> bool {
        matches!(self, Self::SparkDdr5 | Self::HostDdr5)
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Spark => "spark",
            Self::SparkDdr5 => "spark_ddr5",
            Self::HostDdr5 => "host_ddr5",
        }
    }
}

/// High-level paged KV + positional-state architecture declared explicitly by every family's
/// `PrefixFamily::kv_tier_spec` (`#1521`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum KvTierPageKind {
    /// Standard uniform paged GQA/MSA KV (pages alone are the complete state when non-BMS and
    /// mark-free; e.g. MiniMax M3 without drafter/BMS).
    StandardPagedKv,
    /// Pure paged MLA (+ DSA index) KV without recurrent or sliding-window state (pages alone
    /// are the complete state when non-BMS; e.g. Hy4, GLM-5.3).
    MlaPagedKv,
    /// Compressed MLA / encoder-decoder KV with multi-ratio source units and positional window
    /// marks (e.g. DeepSeek V4, DeepSeek V4.1).
    CompressedMlaHybrid,
    /// Paged MLA (+ DSA/index) combined with positional marks (looped window, SWA rings, KDA,
    /// linear/recurrent state, or conv tails; e.g. GLM-5.4, GLM-5.3-Flash, Hy4-flash, ERNIE 5.5
    /// Flash, Kimi K3, Ling-3, Ling-3.3, NemoChonk).
    MlaHybridWithMarks,
    /// Paged GQA/CSA combined with positional marks (SWA rings, GDN recurrent state, or short
    /// conv state; e.g. Ergo, Inkling 2, Inkling 2 Mini, LFM3, MiMo V2, Muse Glimmer, Muse
    /// Spark, Qwen3.5 dense, Qwen4, Step-5).
    GqaHybridWithMarks,
}

impl KvTierPageKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::StandardPagedKv => "standard_paged_kv",
            Self::MlaPagedKv => "mla_paged_kv",
            Self::CompressedMlaHybrid => "compressed_mla_hybrid",
            Self::MlaHybridWithMarks => "mla_hybrid_with_marks",
            Self::GqaHybridWithMarks => "gqa_hybrid_with_marks",
        }
    }
}

/// Which backing tiers a supported family currently satisfies end-to-end without silent drops.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct KvTierBackingSupport {
    /// Exclusive whole-page KV tiering into coordinator pinned Host DDR5 (`--kv-tier host-ddr5`).
    pub host_ddr5: bool,
    /// Exclusive whole-page KV tiering into Spark `#1519` RDMA vaults (`--kv-tier spark`).
    pub spark_rdma: bool,
}

impl KvTierBackingSupport {
    pub const NONE: Self = Self {
        host_ddr5: false,
        spark_rdma: false,
    };

    pub const HOST_DDR5_ONLY: Self = Self {
        host_ddr5: true,
        spark_rdma: false,
    };

    pub const SPARK_AND_HOST_DDR5: Self = Self {
        host_ddr5: true,
        spark_rdma: true,
    };

    pub const fn any(self) -> bool {
        self.host_ddr5 || self.spark_rdma
    }
}

/// Explicit `#1521` KV-tier serving eligibility for one family configuration.
///
/// Every family declares either [`Self::Supported`] (strictly when its serving loop, page
/// geometry, and staging contract are satisfied with zero silent KV drops) or
/// [`Self::Unsupported`] with a concrete, actionable fail-closed reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum KvTierEligibility {
    Supported {
        /// Backing tiers wired end-to-end for this family configuration.
        backing: KvTierBackingSupport,
        /// Native allocation unit in tokens (must equal `FamilyLayout::page_rows`).
        native_unit_rows: u16,
        /// True only after live hardware qualification passes on target GPUs (`#1566` impl/verify
        /// split: `false` emits structured `[UNQUALIFIED_WORK]` on enable).
        hardware_verified: bool,
    },
    Unsupported {
        /// Actionable fail-closed explanation naming the unmet contract (custom scheduler loop,
        /// vaulted positional mark payloads, BMS open-page marks, pooled draft pages, page
        /// replicas, etc.).
        reason: &'static str,
    },
}

/// Declarative `#1521` KV-tiering specification returned by every `PrefixFamily::kv_tier_spec`.
///
/// No default or wildcard catch-all is provided on `PrefixFamily`: adding a new model family
/// requires an explicit declaration of its canonical name, KV layout kind, scheduler contract,
/// and live eligibility (validated against its real `FamilyLayout`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FamilyKvTierSpec {
    /// Canonical family identifier matching `cuteafd`'s family registry (`"hy4"`, `"glm54"`, ...).
    pub family: &'static str,
    /// Paged KV and positional-state classification.
    pub page_kind: KvTierPageKind,
    /// True when the family runs through the shared `qwen::scheduler::schedule` loop that owns
    /// `KvTierRuntime`; false for families with custom serving loops.
    pub uses_shared_scheduler: bool,
    /// Whether this live configuration carries positional marks (`layout.mark_bytes > 0`).
    pub has_positional_marks: bool,
    /// Whether this live configuration uses `PageOwners::Parity` (TP2 ContextSplit).
    pub parity_pool: bool,
    /// Whether this live configuration attaches pooled full-context draft pages or fixed draft
    /// rings (`layout.draft_page_bytes > 0 || layout.draft_bytes > 0`).
    pub has_draft_state: bool,
    /// Explicit KV-tier eligibility (`Supported` vs fail-closed `Unsupported { reason }`).
    pub eligibility: KvTierEligibility,
}

impl FamilyKvTierSpec {
    /// Declares a mark-free shared-scheduler family configuration eligible for opt-in Host DDR5
    /// exclusive KV tiering (`--kv-tier host-ddr5`, default `off`).
    pub const fn supported_host_ddr5(
        family: &'static str,
        page_kind: KvTierPageKind,
        native_unit_rows: u16,
        parity_pool: bool,
        hardware_verified: bool,
    ) -> Self {
        Self {
            family,
            page_kind,
            uses_shared_scheduler: true,
            has_positional_marks: false,
            parity_pool,
            has_draft_state: false,
            eligibility: KvTierEligibility::Supported {
                backing: KvTierBackingSupport::HOST_DDR5_ONLY,
                native_unit_rows,
                hardware_verified,
            },
        }
    }

    /// Declares a mark-free shared-scheduler family configuration eligible for opt-in `#1521`
    /// exclusive KV tiering across Spark `#1519` RDMA (`spark`), Spark + DDR5 fallback
    /// (`spark-ddr5`), and pinned Host DDR5 (`host-ddr5` / `ddr5`; default `off`).
    pub const fn supported_spark_and_host_ddr5(
        family: &'static str,
        page_kind: KvTierPageKind,
        native_unit_rows: u16,
        parity_pool: bool,
        hardware_verified: bool,
    ) -> Self {
        Self {
            family,
            page_kind,
            uses_shared_scheduler: true,
            has_positional_marks: false,
            parity_pool,
            has_draft_state: false,
            eligibility: KvTierEligibility::Supported {
                backing: KvTierBackingSupport::SPARK_AND_HOST_DDR5,
                native_unit_rows,
                hardware_verified,
            },
        }
    }

    /// Declares a mark-bearing shared-scheduler family configuration (arena-backed positional
    /// marks, including optional `OpenPageRows::CarriedByMark` BMS open-page rows, with no
    /// pooled/ring draft state) eligible for opt-in Host DDR5 exclusive KV tiering (`#1521`).
    pub const fn supported_with_marks_host_ddr5(
        family: &'static str,
        page_kind: KvTierPageKind,
        native_unit_rows: u16,
        parity_pool: bool,
        hardware_verified: bool,
    ) -> Self {
        Self {
            family,
            page_kind,
            uses_shared_scheduler: true,
            has_positional_marks: true,
            parity_pool,
            has_draft_state: false,
            eligibility: KvTierEligibility::Supported {
                backing: KvTierBackingSupport::HOST_DDR5_ONLY,
                native_unit_rows,
                hardware_verified,
            },
        }
    }

    /// Declares a mark-bearing shared-scheduler family configuration (arena-backed positional
    /// marks, including optional `OpenPageRows::CarriedByMark` BMS open-page rows, with no
    /// pooled/ring draft state) eligible for opt-in `#1521` exclusive KV tiering across Spark
    /// `#1519` RDMA (`spark`), Spark + DDR5 fallback (`spark-ddr5`), and pinned Host DDR5
    /// (`host-ddr5` / `ddr5`; default `off`), with vaulted positional mark side-payloads
    /// bounded strictly within `HOST_CACHE_BYTES`.
    pub const fn supported_with_marks_spark_and_host_ddr5(
        family: &'static str,
        page_kind: KvTierPageKind,
        native_unit_rows: u16,
        parity_pool: bool,
        hardware_verified: bool,
    ) -> Self {
        Self {
            family,
            page_kind,
            uses_shared_scheduler: true,
            has_positional_marks: true,
            parity_pool,
            has_draft_state: false,
            eligibility: KvTierEligibility::Supported {
                backing: KvTierBackingSupport::SPARK_AND_HOST_DDR5,
                native_unit_rows,
                hardware_verified,
            },
        }
    }

    /// Declares a family configuration ineligible for `#1521` KV tiering with an actionable
    /// fail-closed reason.
    pub const fn unsupported(
        family: &'static str,
        page_kind: KvTierPageKind,
        uses_shared_scheduler: bool,
        has_positional_marks: bool,
        parity_pool: bool,
        has_draft_state: bool,
        reason: &'static str,
    ) -> Self {
        Self {
            family,
            page_kind,
            uses_shared_scheduler,
            has_positional_marks,
            parity_pool,
            has_draft_state,
            eligibility: KvTierEligibility::Unsupported { reason },
        }
    }

    /// Test-fixture constructor mirroring a mock `PrefixFamily`'s runtime layout flags.
    pub const fn test_only(
        family: &'static str,
        page_rows: usize,
        has_positional_marks: bool,
        parity_pool: bool,
        has_draft_state: bool,
    ) -> Self {
        assert!(
            page_rows <= u16::MAX as usize,
            "test fixture page_rows must fit in u16"
        );
        let native_unit_rows = page_rows as u16;
        if native_unit_rows == 0 {
            Self::unsupported(
                family,
                KvTierPageKind::StandardPagedKv,
                true,
                has_positional_marks,
                parity_pool,
                has_draft_state,
                "test fixture has zero page_rows unsupported by whole-page KV tiering (#1521)",
            )
        } else if !has_positional_marks && !has_draft_state {
            Self::supported_host_ddr5(
                family,
                KvTierPageKind::StandardPagedKv,
                native_unit_rows,
                parity_pool,
                false,
            )
        } else {
            Self::unsupported(
                family,
                KvTierPageKind::GqaHybridWithMarks,
                true,
                has_positional_marks,
                parity_pool,
                has_draft_state,
                "test fixture carries positional marks or draft state unsupported by whole-page KV tiering (#1521)",
            )
        }
    }

    pub const fn supports_host_ddr5(&self) -> bool {
        matches!(
            self.eligibility,
            KvTierEligibility::Supported {
                backing: KvTierBackingSupport { host_ddr5: true, .. },
                ..
            }
        )
    }

    pub const fn supports_spark_rdma(&self) -> bool {
        matches!(
            self.eligibility,
            KvTierEligibility::Supported {
                backing: KvTierBackingSupport { spark_rdma: true, .. },
                ..
            }
        )
    }

    pub const fn unsupported_reason(&self) -> Option<&'static str> {
        match self.eligibility {
            KvTierEligibility::Supported { .. } => None,
            KvTierEligibility::Unsupported { reason } => Some(reason),
        }
    }
}

/// Static canonical per-family KV-tier descriptor used by CLI startup validation, `cuteafd plan`,
/// and exhaustive 23-family contract tests (before a GPU engine or `PrefixFamily` is constructed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FamilyKvTierDescriptor {
    pub family: &'static str,
    pub page_kind: KvTierPageKind,
    pub uses_shared_scheduler: bool,
    /// Whether this family declares Spark `remote-arena/kv` prefix-tier vault support (`HOST_CACHE_PLACEMENT=spark`).
    pub supports_spark_kv_vault: bool,
    /// Whether this family has at least one configuration wired for `#1521` `KV_TIER=host-ddr5` serving.
    pub supports_kv_tier_host_ddr5: bool,
    /// Whether this family has at least one configuration wired for `#1521` `KV_TIER=spark` serving.
    pub supports_kv_tier_spark: bool,
    /// Whether this family ALWAYS carries positional marks that require a positive
    /// `HOST_CACHE_BYTES` allowance even under pure `KV_TIER=spark` (vaulted mark side-payloads).
    pub requires_host_mark_budget: bool,
    /// Human-readable summary of live support / fail-closed reason.
    pub summary_reason: &'static str,
}

/// Exhaustive declarative catalog of all 23 model families (across all 21 `cuteafd-family-*` crates).
pub const ALL_FAMILY_KV_TIER_DESCRIPTORS: &[FamilyKvTierDescriptor] = &[
    FamilyKvTierDescriptor {
        family: "deepseek_v4",
        page_kind: KvTierPageKind::CompressedMlaHybrid,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "deepseek_v4 KV tier restore requires window and compressor marks, parity-owned C4 and replicated C128 pages (#1521)",
    },
    FamilyKvTierDescriptor {
        family: "deepseek_v41",
        page_kind: KvTierPageKind::CompressedMlaHybrid,
        uses_shared_scheduler: false,
        supports_spark_kv_vault: true,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "deepseek_v41 uses the custom V4.1 native scheduler with positional SWA/Engram/draft marks, V41Meta, and peer FP4 replicas (use HOST_CACHE_PLACEMENT=spark for retained prefix cache; #1521)",
    },
    FamilyKvTierDescriptor {
        family: "ergo",
        page_kind: KvTierPageKind::GqaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "ergo carries positional SWA window marks (and optional pooled draft pages / BMS open-page marks); family KV-tier wiring and vaulted draft payloads are not yet implemented (#1521)",
    },
    FamilyKvTierDescriptor {
        family: "ernie55_flash",
        page_kind: KvTierPageKind::MlaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "ernie55_flash carries positional SWA marks (and optional fixed draft rings / BMS open-page marks); family KV-tier wiring and vaulted draft payloads are not yet implemented (#1521)",
    },
    FamilyKvTierDescriptor {
        family: "glm5",
        page_kind: KvTierPageKind::MlaHybridWithMarks,
        uses_shared_scheduler: false,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: false,
        summary_reason: "glm5 uses a custom serving loop outside shared::qwen::scheduler (with optional BMS open-page marks / pooled draft pages); KvTierRuntime hookup is not wired yet (#1521)",
    },
    FamilyKvTierDescriptor {
        family: "glm5_flash",
        page_kind: KvTierPageKind::MlaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "glm5_flash carries KDA positional marks (Arena/Pool) and replicated KV pages; vaulted mark payloads and replicated-page tiering are not yet implemented (#1521)",
    },
    FamilyKvTierDescriptor {
        family: "glm54",
        page_kind: KvTierPageKind::MlaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: true,
        supports_kv_tier_spark: true,
        requires_host_mark_budget: true,
        summary_reason: "glm54 supports opt-in KV_TIER=spark|spark-ddr5|host-ddr5 with vaulted second-cycle looped-window (+ optional BMS open-page) positional marks bounded within HOST_CACHE_BYTES (Uniform 1-GPU and Parity 2-GPU; DFlash2 drafter is stateless across prefix marks; #1521)",
    },
    FamilyKvTierDescriptor {
        family: "hy4",
        page_kind: KvTierPageKind::MlaPagedKv,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: true,
        supports_kv_tier_spark: true,
        requires_host_mark_budget: false,
        summary_reason: "hy4 supports opt-in KV_TIER=spark|spark-ddr5|host-ddr5 on non-BMS mark-free MLA-DSA launches (Uniform and Parity ContextSplit; BMS open-page marks fail closed; #1521)",
    },
    FamilyKvTierDescriptor {
        family: "hy4_flash",
        page_kind: KvTierPageKind::MlaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: true,
        supports_kv_tier_spark: true,
        requires_host_mark_budget: true,
        summary_reason: "hy4_flash supports opt-in KV_TIER=spark|spark-ddr5|host-ddr5 with vaulted SWA-512 ring, pending-indexer, and optional BMS open-page positional marks bounded within HOST_CACHE_BYTES (Uniform 1-GPU / 2-GPU Heads & Layers and Parity 2-GPU ContextSplit; DFly2 drafter is stateless across prefix marks; #1521)",
    },
    FamilyKvTierDescriptor {
        family: "inkling2",
        page_kind: KvTierPageKind::GqaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "inkling2 carries positional SWA/conv sequence marks (and optional pooled draft pages / draft marks); family KV-tier wiring and vaulted draft payloads are not yet implemented (#1521)",
    },
    FamilyKvTierDescriptor {
        family: "inkling2_mini",
        page_kind: KvTierPageKind::GqaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "inkling2_mini carries positional SWA-1024 and short-conv marks (and optional pooled draft pages / draft marks); family KV-tier wiring and vaulted draft payloads are not yet implemented (#1521)",
    },
    FamilyKvTierDescriptor {
        family: "kimi_k3",
        page_kind: KvTierPageKind::MlaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "kimi_k3 carries positional KDA recurrent marks, SnapshotMeta, and optional pooled draft pages / BMS marks; family KV-tier wiring and vaulted draft payloads are not yet implemented (#1521)",
    },
    FamilyKvTierDescriptor {
        family: "lfm3",
        page_kind: KvTierPageKind::GqaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: true,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "lfm3 supports opt-in KV_TIER=host-ddr5|ddr5 with vaulted short-conv, SWA-ring, and optional BMS open-page positional marks bounded within HOST_CACHE_BYTES on 1x/2x RTX (no Spark peers; KV_TIER=spark|spark-ddr5 and ELASTIC_VMM=on fail closed; #1521)",
    },
    FamilyKvTierDescriptor {
        family: "ling33",
        page_kind: KvTierPageKind::MlaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: true,
        supports_kv_tier_spark: true,
        requires_host_mark_budget: true,
        summary_reason: "ling33 supports opt-in KV_TIER=spark|spark-ddr5|host-ddr5 with vaulted KDA recurrent, conv-tail, CSA open-block, optional BMS open-page, and optional dSpark window-ring positional marks bounded within HOST_CACHE_BYTES (1-GPU Whole and 2-GPU Layers; #1521)",
    },
    FamilyKvTierDescriptor {
        family: "mimo_v2",
        page_kind: KvTierPageKind::GqaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "mimo_v2 carries positional SWA ring marks (and optional draft/BMS marks); vaulted mark payload tiering is not yet implemented (#1521)",
    },
    FamilyKvTierDescriptor {
        family: "minimax_m3",
        page_kind: KvTierPageKind::StandardPagedKv,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: true,
        supports_kv_tier_spark: true,
        requires_host_mark_budget: false,
        summary_reason: "minimax_m3 supports opt-in KV_TIER=spark|spark-ddr5|host-ddr5 on non-BMS mark-free launches with SPECULATOR=off (dSpark drafter window marks and BMS open-page marks fail closed; #1521)",
    },
    FamilyKvTierDescriptor {
        family: "muse_glimmer",
        page_kind: KvTierPageKind::GqaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "muse_glimmer carries positional sliding-window marks (and optional BMS open-page marks); family KV-tier wiring is not yet implemented (#1521)",
    },
    FamilyKvTierDescriptor {
        family: "muse_spark",
        page_kind: KvTierPageKind::GqaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "muse_spark carries positional sliding-window marks (and optional BMS open-page marks); family KV-tier wiring is not yet implemented (#1521)",
    },
    FamilyKvTierDescriptor {
        family: "nemochonk",
        page_kind: KvTierPageKind::MlaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: true,
        supports_kv_tier_spark: true,
        requires_host_mark_budget: true,
        summary_reason: "nemochonk supports opt-in KV_TIER=spark|spark-ddr5|host-ddr5 with vaulted Rank-3 GDP recurrent (+ optional BMS open-page) positional marks bounded within HOST_CACHE_BYTES when native MTP is off (--mtp 0; pooled MTP draft pages fail closed; #1521)",
    },
    FamilyKvTierDescriptor {
        family: "qwen3_5",
        page_kind: KvTierPageKind::GqaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "qwen3_5 carries positional FP32 GDN recurrent marks (and optional pooled draft pages / BMS marks); family KV-tier wiring and vaulted draft payloads are not yet implemented (#1521)",
    },
    FamilyKvTierDescriptor {
        family: "qwen4",
        page_kind: KvTierPageKind::GqaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: true,
        supports_kv_tier_spark: true,
        requires_host_mark_budget: true,
        summary_reason: "qwen4 (qwen4 / qwen4_moe) supports opt-in KV_TIER=spark|spark-ddr5|host-ddr5 with vaulted GDN/PLE/index-tail (+ optional BMS open-page) positional marks and Frontier metadata bounded within HOST_CACHE_BYTES when native MTP is off (--mtp 0), warm DFlash2 rings (PREFIX_DRAFT=on) are off (PREFIX_DRAFT=auto resolves off under KV_TIER), and ELASTIC_VMM=off (draft-off and cold DFlash2 supported; #1521)",
    },
    FamilyKvTierDescriptor {
        family: "step5",
        page_kind: KvTierPageKind::GqaHybridWithMarks,
        uses_shared_scheduler: true,
        supports_spark_kv_vault: false,
        supports_kv_tier_host_ddr5: false,
        supports_kv_tier_spark: false,
        requires_host_mark_budget: true,
        summary_reason: "step5 carries positional SWA window marks and Frontier metadata (and optional BMS open-page marks); family KV-tier wiring is not yet implemented (#1521)",
    },
];

/// Normalizes checkpoint/variant family aliases to their canonical `PrefixFamily` ID.
pub fn canonical_kv_tier_family_id(family: &str) -> &str {
    match family {
        "mistral_large4" => "glm5",
        "qwen4_moe" => "qwen4",
        other => other,
    }
}

/// Looks up the static declarative `#1521` descriptor for a canonical family ID (or known alias).
pub fn family_kv_tier_descriptor(family: &str) -> Option<&'static FamilyKvTierDescriptor> {
    let canonical = canonical_kv_tier_family_id(family);
    ALL_FAMILY_KV_TIER_DESCRIPTORS
        .iter()
        .find(|d| d.family == canonical)
}

/// Returns the canonical `#1521` `summary_reason` from [`ALL_FAMILY_KV_TIER_DESCRIPTORS`] for
/// `family`, keeping runtime `PrefixFamily::kv_tier_spec` fail-closed diagnostics strictly in sync
/// with the central catalog.
pub fn family_kv_tier_summary_reason(family: &str) -> &'static str {
    family_kv_tier_descriptor(family)
        .map_or("family KV-tier wiring is not yet implemented (#1521)", |d| d.summary_reason)
}

/// Builds the structured `[UNQUALIFIED_WORK]` warning emitted whenever `--kv-tier` is enabled on
/// an unverified family (`#1521` / `#1566` impl-vs-verify split; never emitted when `off`).
pub fn kv_tier_unqualified_warning(
    family: &'static str,
    tier_label: &str,
    page_kind: KvTierPageKind,
    parity_pool: bool,
) -> crate::unqualified_work::UnqualifiedWorkWarning {
    let cell = format!(
        "tier={tier_label}/page_kind={}/parity={parity_pool}/tracking=#1521",
        page_kind.label()
    );
    crate::unqualified_work::UnqualifiedWorkWarning::new(
        KV_TIER_UNQUALIFIED_AREA,
        family,
        cell,
        "opt-in KV tiering (#1521) enabled on an unverified family; live hardware verification pending",
    )
}

#[cfg(test)]
mod kv_tier_spec_tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn catalog_covers_all_22_unique_families_with_explicit_reasons() {
        assert_eq!(ALL_FAMILY_KV_TIER_DESCRIPTORS.len(), 22);
        let mut seen = BTreeSet::new();
        for d in ALL_FAMILY_KV_TIER_DESCRIPTORS {
            assert!(seen.insert(d.family), "duplicate family descriptor: {}", d.family);
            assert!(!d.summary_reason.is_empty(), "empty summary_reason for {}", d.family);
            assert!(d.summary_reason.contains("#1521"), "reason for {} must reference #1521", d.family);
            if d.supports_kv_tier_host_ddr5 || d.supports_kv_tier_spark {
                assert!(
                    d.uses_shared_scheduler,
                    "supported family {} must use shared scheduler",
                    d.family
                );
            }
            assert_eq!(family_kv_tier_descriptor(d.family), Some(d));
        }
        assert_eq!(family_kv_tier_descriptor("mistral_large4").map(|d| d.family), Some("glm5"));
        assert_eq!(family_kv_tier_descriptor("qwen4_moe").map(|d| d.family), Some("qwen4"));
        assert!(family_kv_tier_descriptor("nonexistent_family").is_none());
    }

    #[test]
    fn unqualified_warning_formats_area_family_and_tracking_item() {
        let w = kv_tier_unqualified_warning("hy4", "host_ddr5", KvTierPageKind::MlaPagedKv, false);
        assert_eq!(w.area, "kv_tier");
        assert_eq!(w.family, "hy4");
        assert!(w.cell.contains("tier=host_ddr5"));
        assert!(w.cell.contains("page_kind=mla_paged_kv"));
        assert!(w.cell.contains("tracking=#1521"));
        assert!(w.format().starts_with("[UNQUALIFIED_WORK] area=kv_tier family=hy4 "));
    }
}
