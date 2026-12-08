//! GLM 5.3 / Mistral Large 4 rank-local decode graph geometry and W1 admission
//! (exact-row and zero-waste `*d_live_rows` bucketed decode graphs, #300 / #315).
//!
//! Every decode/verify graph segment is rank-local (`Scope::Local`, `spans_devices = false`),
//! keyed either by exact live rows `1..=64` (`--decode-graph-buckets off` or fallback) or by
//! the shared zero-waste bucket ladder `[1, 4, 8, 16, 32, 48, 64]` (`--decode-graph-buckets auto|on`)
//! with no rank-local startup prewarm.
//! Reserves are sized through the shared `graph_reserve::resolve_working_set` rule from
//! mode-dependent measured `(w1, step_growth, capture_growth)` inputs: exact-row launches
//! (`DECODE_GRAPH_BUCKETS=off`, or `auto` on ineligible layouts) charge the exact-row C1
//! census, while eligible bucketed launches (`DECODE_GRAPH_BUCKETS=auto|on`) charge the
//! Stage 2 measured `C1..C16` bucketed plateaus (#315) with exact-row step/capture upper
//! bounds.
use crate::families::glm5::GlmVariant;
use crate::placement::graph_reserve::WorkingSet;

/// Rows of the GLM 5.3 / Mistral Large 4 decode-route programs (`_m64`),
/// derived from [`crate::placement::families::glm5::DECODE_ROWS`] as the single source of truth.
pub const DECODE_ROWS: usize = crate::placement::families::glm5::DECODE_ROWS as usize;

/// Shared zero-waste `*d_live_rows` bucket ladder (`[1, 4, 8, 16, 32, 48, 64]`),
/// re-exported from `decode_graph_buckets` so loader admission and daemon capture
/// share one source of truth.
pub use super::decode_graph_buckets::{
    ZERO_WASTE_ROW_BUCKETS, zero_waste_row_bucket, zero_waste_row_buckets,
};

/// Which checkpoint family's working-set reserve a glm5-engine layout uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlmPrewarmFamily {
    /// GLM 5.x (78 layers).
    Glm5,
    /// Mistral Large 4 (88 layers).
    MistralLarge4,
}

impl GlmPrewarmFamily {
    pub fn of(variant: &GlmVariant) -> Self {
        if variant.is_glm() { Self::Glm5 } else { Self::MistralLarge4 }
    }
    pub fn name(self) -> &'static str {
        match self { Self::Glm5 => "glm5", Self::MistralLarge4 => "mistral_large4" }
    }
}

/// Measured working-set inputs for GLM 5.3 / Mistral Large 4 rank-local decode graphs.
///
/// Exact-row (`buckets == false`, i.e., `DECODE_GRAPH_BUCKETS=off` or `auto` on ineligible
/// layouts — `ATTENTION_PLACEMENT=layers`, EXLR8 native checkpoints, or static per-tensor
/// W8A8 dense FFN): shipping-config short + 32K C1 census (donor-off, no-prewarm, normalized
/// non-indexer keys, `MIN_PAGE_STRIDE=64`, head `1c58d8fce0`, `GRAPH_TRACE` at 1536 MiB ceiling):
/// - GLM 5.3 1x RTX min (`k8-compact`, `heads`, DFlash2 whole): W1 174 MiB,
///   step 24 MiB, capture 4 MiB -> soft 270 / hard 278 MiB.
/// - GLM 5.3 2x RTX max (`k8-compact`, `context`, DFlash2 remote): W1 350/354 MiB,
///   step 38/40 MiB, capture 4/4 MiB -> soft 446/450 / hard 454/458 MiB.
/// - Mistral Large 4 2x RTX max (`original`, `context`, dSpark remote): W1 292/290 MiB,
///   step 34/36 MiB, capture 4/4 MiB -> soft 388/386 / hard 396/394 MiB.
/// - Mistral Large 4 1x RTX (scaled from GLM 5.3 1x by 88/78 layers; unmeasured / non-gated):
///   W1 196 MiB, step 28 MiB, capture 4 MiB -> soft 292 / hard 300 MiB.
///
/// Zero-waste bucketed (`buckets == true`, i.e., `DECODE_GRAPH_BUCKETS=auto|on` resolving
/// bucketed graphs on eligible rank-local layouts): measured Stage 2 `C1..C16` full-bucket
/// plateaus (`#315`, `peerswarm.state/work/data/2026/12/06/glm5-live-315-qual/STAGE2_REPORT.md`
/// §5, identical across all 3 ABBA pairs, `ready = 0`), keeping the exact-row `step_growth`
/// and `4 MiB` `capture_growth` as conservative upper bounds for long-context 32K page-table
/// width growth and adaptive soft-cap headroom:
/// - `glm53-min` (`rtx0`): `first_request` 18 (off 64), `C1..C16` plateau 76 (off 252, -69.8%)
///   -> W1 76 MiB, step 24 MiB, capture 4 MiB -> soft 172 / hard 180 MiB (-98 MiB vs exact-row).
/// - `glm53-max` (`rtx0/rtx1`): `first_request` 40/40 (off 126/122), `C1..C16` plateau 146/142
///   (off 422/434, -65.4%/-67.3%) -> W1 146/142 MiB, step 38/40 MiB, capture 4/4 MiB
///   -> soft 242/238 / hard 250/246 MiB (-204/-212 MiB vs exact-row).
/// - `ml4-min` (`rtx0`): `first_request` 20 (off 28), `C1..C16` plateau 74 (off 280, -73.6%)
///   -> W1 74 MiB, step 28 MiB, capture 4 MiB -> soft 170 / hard 178 MiB (-122 MiB vs exact-row).
/// - `ml4-max` (`rtx0/rtx1`): `first_request` 60/60 (off 124/122), `C1..C16` plateau 216/212
///   (off 346/340, -37.6%) -> W1 216/212 MiB, step 34/36 MiB, capture 4/4 MiB
///   -> soft 312/308 / hard 320/316 MiB (-76/-78 MiB vs exact-row).
///
/// Soft and hard caps are derived by `graph_reserve::resolve_working_set`.
pub fn glm_working_set(family: GlmPrewarmFamily, ranks: usize, rank: usize, buckets: bool) -> WorkingSet {
    let idx = rank.min(1);
    let (w1_mib, step_growth, capture_growth_mib) = match (family, ranks, buckets) {
        (GlmPrewarmFamily::Glm5, 0 | 1, false) => (174, 24 << 20, 4),
        (GlmPrewarmFamily::Glm5, 0 | 1, true) => (76, 24 << 20, 4),
        (GlmPrewarmFamily::Glm5, _, false) => [(350, 38 << 20, 4), (354, 40 << 20, 4)][idx],
        (GlmPrewarmFamily::Glm5, _, true) => [(146, 38 << 20, 4), (142, 40 << 20, 4)][idx],
        (GlmPrewarmFamily::MistralLarge4, 0 | 1, false) => (196, 28 << 20, 4),
        (GlmPrewarmFamily::MistralLarge4, 0 | 1, true) => (74, 28 << 20, 4),
        (GlmPrewarmFamily::MistralLarge4, _, false) => [(292, 34 << 20, 4), (290, 36 << 20, 4)][idx],
        (GlmPrewarmFamily::MistralLarge4, _, true) => [(216, 34 << 20, 4), (212, 36 << 20, 4)][idx],
    };
    WorkingSet { w1: w1_mib << 20, step_growth, capture_growth: capture_growth_mib << 20 }
}

/// Working-set inputs scaled for `decode_rows` (`<= 64` returns the exact measured `m64`
/// inputs; wider modes such as `DECODE_ROWS=128` have no measured wide bucket plateau yet,
/// so both exact-row and opt-in wide bucketed launches scale the exact-row `m64` working
/// set proportionally by `decode_rows / 64`, 2 MiB chunk-aligned, as an honest upper bound).
pub fn glm_working_set_for_rows(
    family: GlmPrewarmFamily,
    ranks: usize,
    rank: usize,
    decode_rows: u32,
    buckets: bool,
) -> WorkingSet {
    if decode_rows <= DECODE_ROWS as u32 {
        return glm_working_set(family, ranks, rank, buckets);
    }
    const CHUNK: u64 = 2 << 20;
    let base = glm_working_set(family, ranks, rank, false);
    let rows = u64::from(decode_rows);
    let denom = DECODE_ROWS as u64;
    let w1 = (base.w1 * rows).div_ceil(denom).next_multiple_of(CHUNK);
    let step_growth = (base.step_growth * rows).div_ceil(denom);
    WorkingSet { w1, step_growth, capture_growth: base.capture_growth }
}

/// Initial per-executable byte estimate before the device controller observes live captures
/// (seeded from measured C1 census per-graph averages).
pub fn glm_bootstrap_bytes(family: GlmPrewarmFamily, ranks: usize, rank: usize) -> u64 {
    let idx = rank.min(1);
    match (family, ranks) {
        (GlmPrewarmFamily::Glm5, 0 | 1) => 193_000,
        (GlmPrewarmFamily::Glm5, _) => [136_000, 138_000][idx],
        (GlmPrewarmFamily::MistralLarge4, 0 | 1) => 196_000,
        (GlmPrewarmFamily::MistralLarge4, _) => [127_000, 126_000][idx],
    }
}

/// What precedes a captured decode segment's residual norm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
pub enum GlmGraphPrevious {
    First,
    Delta,
    Planes(usize),
}

/// Stable launch geometry for a rank-local decode/verify graph segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
pub struct GlmGraphKey {
    pub layer: usize,
    pub sub: u8,
    pub rows: usize,
    pub table_width: usize,
    pub table_stride: usize,
    pub previous: GlmGraphPrevious,
    pub head: bool,
}

impl GlmGraphKey {
    /// Zero out page-table dimensions on segments that never read `table_width`
    /// or `table_stride` (shared-indexer attention, combine/o_proj, FFN/MoE, head)
    /// using the shared [`super::decode_graph_key::GraphGeometry`] helper so short
    /// and long context steps share those rank-local graphs.
    pub fn normalized(mut self, reads_page_table: bool) -> Self {
        let geometry = super::decode_graph_key::GraphGeometry::paged(
            self.table_width,
            self.table_stride,
            reads_page_table,
        );
        self.table_width = geometry.pool_width;
        self.table_stride = geometry.page_stride;
        self
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GlmGraphLayer {
    pub dense: bool,
    /// Whole or paired coordinator-local FFN; both produce a reduced delta.
    pub local: bool,
    pub attention_owner: Option<u8>,
}

/// Persistent graph-key phase for `ATTENTION_PLACEMENT=layers` segments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlmOwnedPhase {
    Attention = 0,
    FfnFront = 1,
    Tp2Expert = 2,
    Head = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct GlmGraphShape {
    pub rows: usize,
    pub table_width: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn working_set_inputs_are_chunk_aligned_and_positive() {
        const CHUNK: u64 = 2 << 20;
        for family in [GlmPrewarmFamily::Glm5, GlmPrewarmFamily::MistralLarge4] {
            for ranks in [1, 2] {
                for rank in 0..ranks {
                    for buckets in [false, true] {
                        let measured = glm_working_set(family, ranks, rank, buckets);
                        assert!(measured.w1 > 0 && measured.w1 % CHUNK == 0,
                            "{family:?} ranks={ranks} rank={rank} buckets={buckets}");
                        assert!(measured.step_growth > 0 && measured.capture_growth > 0);
                    }
                    assert!(glm_bootstrap_bytes(family, ranks, rank) > 0);
                }
            }
        }
    }

    #[test]
    fn working_set_inputs_derive_expected_soft_and_hard_caps() {
        use crate::placement::graph_reserve::resolve_working_set;
        // Exact-row (`buckets = false`) figures remain completely unchanged.
        for (family, ranks, rank, exact_w1, exact_soft, exact_hard, bucket_w1, bucket_soft, bucket_hard, reclaimed_mib) in [
            (GlmPrewarmFamily::Glm5, 1, 0, 174u64, 270u64, 278u64, 76u64, 172u64, 180u64, 98u64),
            (GlmPrewarmFamily::Glm5, 2, 0, 350, 446, 454, 146, 242, 250, 204),
            (GlmPrewarmFamily::Glm5, 2, 1, 354, 450, 458, 142, 238, 246, 212),
            (GlmPrewarmFamily::MistralLarge4, 1, 0, 196, 292, 300, 74, 170, 178, 122),
            (GlmPrewarmFamily::MistralLarge4, 2, 0, 292, 388, 396, 216, 312, 320, 76),
            (GlmPrewarmFamily::MistralLarge4, 2, 1, 290, 386, 394, 212, 308, 316, 78),
        ] {
            let off_ws = glm_working_set(family, ranks, rank, false);
            assert_eq!(off_ws.w1, exact_w1 << 20, "{family:?} {ranks}x/{rank} exact w1");
            let off = resolve_working_set(None, None, None, rank, off_ws).unwrap();
            assert_eq!((off.base_bytes, off.bytes), (exact_soft << 20, exact_hard << 20),
                "{family:?} {ranks}x/{rank} exact caps");
            assert_eq!(off.growth_headroom, Some(8 << 20));

            let on_ws = glm_working_set(family, ranks, rank, true);
            assert_eq!(on_ws.w1, bucket_w1 << 20, "{family:?} {ranks}x/{rank} bucketed w1");
            assert_eq!(on_ws.step_growth, off_ws.step_growth);
            assert_eq!(on_ws.capture_growth, off_ws.capture_growth);
            let on = resolve_working_set(None, None, None, rank, on_ws).unwrap();
            assert_eq!((on.base_bytes, on.bytes), (bucket_soft << 20, bucket_hard << 20),
                "{family:?} {ranks}x/{rank} bucketed caps");
            assert_eq!(on.growth_headroom, Some(8 << 20));
            // Comfortable headroom above Stage 2 full-bucket plateau (96 MiB soft / 104 MiB hard).
            assert!(on.base_bytes >= on_ws.w1 + (96 << 20));
            assert!(on.bytes >= on_ws.w1 + (104 << 20));
            assert_eq!(off.bytes - on.bytes, reclaimed_mib << 20,
                "{family:?} {ranks}x/{rank} reclaimed bytes");

            // Wide decode (m128) scales the exact-row working set proportionally and never
            // claims the smaller m64 7-bucket plateau.
            let wide_off = glm_working_set_for_rows(family, ranks, rank, 128, false);
            let wide_on = glm_working_set_for_rows(family, ranks, rank, 128, true);
            assert_eq!(wide_off, wide_on, "{family:?} {ranks}x/{rank} wide m128 keeps exact-row upper bound");
            assert_eq!(wide_off.w1, off_ws.w1 * 2);
            assert_eq!(wide_off.step_growth, off_ws.step_growth * 2);
            assert_eq!(wide_off.capture_growth, off_ws.capture_growth);
            assert!(wide_off.w1 > on_ws.w1);
        }
    }

    #[test]
    fn graph_key_normalization_zeros_table_dims_only_when_unused() {
        let base = GlmGraphKey {
            layer: 4,
            sub: 3,
            rows: 5,
            table_width: 512,
            table_stride: 512,
            previous: GlmGraphPrevious::First,
            head: false,
        };
        let normalized = base.normalized(false);
        assert_eq!((normalized.table_width, normalized.table_stride), (0, 0));
        assert_eq!(base.normalized(true), base);
        let long = GlmGraphKey { table_width: 1024, table_stride: 1024, ..base };
        assert_eq!(base.normalized(false), long.normalized(false));
        assert_ne!(base.normalized(true), long.normalized(true));
    }

    #[test]
    fn zero_waste_bucket_ladder_covers_all_decode_rows_without_narrowing() {
        assert_eq!(zero_waste_row_buckets(DECODE_ROWS), &ZERO_WASTE_ROW_BUCKETS);
        assert_eq!(ZERO_WASTE_ROW_BUCKETS, [1, 4, 8, 16, 32, 48, 64]);
        let mut unique = std::collections::BTreeSet::new();
        for live in 1..=DECODE_ROWS {
            let bucket = zero_waste_row_bucket(live, DECODE_ROWS);
            assert!(bucket >= live && bucket <= DECODE_ROWS, "live={live} -> bucket={bucket}");
            assert!(ZERO_WASTE_ROW_BUCKETS.contains(&bucket), "bucket={bucket} not in ladder");
            assert_eq!(zero_waste_row_bucket(bucket, DECODE_ROWS), bucket);
            unique.insert(bucket);
        }
        assert_eq!(unique.len(), ZERO_WASTE_ROW_BUCKETS.len());
        // Distinct live row counts within one bucket share one graph key.
        let key = |live: usize| GlmGraphKey {
            layer: 7,
            sub: 0,
            rows: zero_waste_row_bucket(live, DECODE_ROWS),
            table_width: 64,
            table_stride: 64,
            previous: GlmGraphPrevious::Delta,
            head: false,
        };
        assert_eq!(key(2), key(3));
        assert_eq!(key(3), key(4));
        assert_ne!(key(4), key(5));
        assert_eq!(key(49), key(64));
    }
}
