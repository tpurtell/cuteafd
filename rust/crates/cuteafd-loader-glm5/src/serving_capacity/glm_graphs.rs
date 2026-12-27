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
use cuteafd_loader_placement::placement::graph_reserve::WorkingSet;

/// Rows of the GLM 5.3 / Mistral Large 4 decode-route programs (`_m64`),
/// derived from [`crate::placement::families::glm5::DECODE_ROWS`] as the single source of truth.
pub const DECODE_ROWS: usize = crate::placement::families::glm5::DECODE_ROWS as usize;

/// Shared zero-waste `*d_live_rows` bucket ladder (`[1, 4, 8, 16, 32, 48, 64]`),
/// re-exported from `decode_graph_buckets` so loader admission and daemon capture
/// share one source of truth.
pub use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::ZERO_WASTE_ROW_BUCKETS, serving_capacity::decode_graph_buckets::zero_waste_row_bucket, serving_capacity::decode_graph_buckets::zero_waste_row_buckets};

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
/// layouts — `ATTENTION_PLACEMENT=layers` or static per-tensor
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
    /// using the shared [`cuteafd_loader_placement::serving_capacity::decode_graph_key::GraphGeometry`] helper so short
    /// and long context steps share those rank-local graphs.
    pub fn normalized(mut self, reads_page_table: bool) -> Self {
        let geometry = cuteafd_loader_placement::serving_capacity::decode_graph_key::GraphGeometry::paged(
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
        use cuteafd_loader_placement::placement::graph_reserve::resolve_working_set;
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

/// Mode-dependent working-set inputs for GLM 5.3 / ML4 rank-local decode graphs.
///
/// Exact-row launches (`buckets == false`, i.e., `DECODE_GRAPH_BUCKETS=off` or `auto` on
/// ineligible layouts) keep the exact-row short + 32K C1 census unchanged. Eligible bucketed
/// launches (`buckets == true`, i.e., `DECODE_GRAPH_BUCKETS=auto|on` resolved via
/// [`glm_buckets`]) charge the measured Stage 2 zero-waste buckets-on `C1..C16` plateaus
/// (`#315`, `peerswarm.state/work/data/2026/12/06/glm5-live-315-qual/STAGE2_REPORT.md` §5),
/// in MiB (`ready = 0` on all runs; exact-row `step_growth` and `4 MiB` `capture_growth`
/// retained as conservative upper bounds):
/// - `glm53-min` (`rtx0`): `first_request` 18 (off 64), `C1..C16` plateau 76 (off 252, -69.8%)
///   -> soft/hard 172/180 MiB vs exact-row 270/278 MiB (-98 MiB).
/// - `glm53-max` (`rtx0/rtx1`): `first_request` 40/40 (off 126/122), `C1..C16` plateau 146/142
///   (off 422/434, -65.4%/-67.3%) -> soft/hard 242/250 and 238/246 MiB vs exact-row
///   446/454 and 450/458 MiB (-204/-212 MiB).
/// - `ml4-min` (`rtx0`): `first_request` 20 (off 28), `C1..C16` plateau 74 (off 280, -73.6%)
///   -> soft/hard 170/178 MiB vs exact-row 292/300 MiB (-122 MiB).
/// - `ml4-max` (`rtx0/rtx1`): `first_request` 60/60 (off 124/122), `C1..C16` plateau 216/212
///   (off 346/340, -37.6%) -> soft/hard 312/320 and 308/316 MiB vs exact-row
///   388/396 and 386/394 MiB (-76/-78 MiB).
pub fn glm_default(family: GlmPrewarmFamily, ranks: usize, rank: usize, buckets: bool) -> cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
    glm_working_set(family, ranks, rank, buckets)
}

/// [`glm_default`] scaled for explicit `decode_rows` (`<= 64` exact measured `m64`,
/// `> 64` proportional wide upper bound without claiming the smaller `m64` bucket plateau).
pub fn glm_default_for_rows(
    family: GlmPrewarmFamily,
    ranks: usize,
    rank: usize,
    decode_rows: u32,
    buckets: bool,
) -> cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
    glm_working_set_for_rows(family, ranks, rank, decode_rows, buckets)
}

/// Widest GLM 5.3 / Mistral Large 4 decode-row cap whose zero-waste bucket ladder
/// (`[1, 4, 8, 16, 32, 48, 64]`) is physically qualified for `DECODE_GRAPH_BUCKETS=auto` (#315).
pub const GLM_BUCKET_QUALIFIED_MAX_ROWS: u32 = cuteafd_loader_placement::placement::shared_helpers::GLM_DECODE_ROWS as u32;

/// Widest GLM 5.3 / Mistral Large 4 decode-row cap whose zero-waste bucket ladder
/// (`[1, 4, 8, 16, 32, 48, 64]`, plus `[96, 128]` for wide decode) is supported under
/// explicit `DECODE_GRAPH_BUCKETS=on` (matches `_m64` and `_m128` decode programs).
pub const GLM_BUCKET_MAX_ROWS: u32 = cuteafd_loader_placement::placement::shared_helpers::GLM_WIDE_DECODE_ROWS as u32;

/// Planner-visible eligibility facts for GLM 5.3 / Mistral Large 4 zero-waste
/// `*d_live_rows` decode graph buckets, matching the engine's own ineligibility
/// checks (`glm5::engine::GlmEngine::live_decode_requirements`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmBucketEligibility {
    pub decode_graphs: bool,
    pub decode_rows: u32,
    pub attention: cuteafd_loader_placement::placement::AttentionPlacement,
    pub static_w8a8_mlp: bool,
}

impl GlmBucketEligibility {
    /// Standard non-W8A8 rank-local launch (`Heads` or `Context`).
    pub const fn rank_local(decode_graphs: bool, decode_rows: u32) -> Self {
        Self {
            decode_graphs,
            decode_rows,
            attention: cuteafd_loader_placement::placement::AttentionPlacement::Heads,
            static_w8a8_mlp: false,
        }
    }
}

/// Whether a GLM 5.3 / Mistral Large 4 launch runs bucketed decode graphs,
/// planned from the requested mode with the engine's eligibility rules (pinned
/// by the daemon's agreement test):
/// - `off` keeps exact rows;
/// - `auto` buckets when decode graphs are on, `decode_rows` is within the
///   physically qualified band (`1..=GLM_BUCKET_QUALIFIED_MAX_ROWS`, i.e., `<= 64`),
///   attention is rank-local (not `Layers`), and no dense FFN uses static W8A8
///   per-tensor dispatch; otherwise it keeps exact rows (including unmeasured
///   wide `65..=128` launches);
/// - `on` allows explicit opt-in up to `GLM_BUCKET_MAX_ROWS` (`128`) and fails
///   closed on any ineligibility condition, matching engine startup instead of
///   planning a launch that never starts.
pub fn glm_buckets(
    mode: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode,
    eligibility: GlmBucketEligibility,
) -> Result<bool, String> {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
    let fits = eligibility.decode_rows > 0 && eligibility.decode_rows <= GLM_BUCKET_MAX_ROWS;
    let auto_qualified =
        eligibility.decode_rows > 0 && eligibility.decode_rows <= GLM_BUCKET_QUALIFIED_MAX_ROWS;
    let rank_local = eligibility.attention != AttentionPlacement::Layers;
    let eligible = eligibility.decode_graphs
        && fits
        && rank_local
        && !eligibility.static_w8a8_mlp;
    match mode {
        BucketsMode::Off => Ok(false),
        BucketsMode::Auto => Ok(eligible && auto_qualified),
        BucketsMode::On if !eligibility.decode_graphs => {
            Err("glm5: DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on".into())
        }
        BucketsMode::On if !fits => Err(format!(
            "glm5: DECODE_GRAPH_BUCKETS=on requires DECODE_ROWS in 1..={GLM_BUCKET_MAX_ROWS} \
             (got {}); use auto or off",
            eligibility.decode_rows
        )),
        BucketsMode::On if !rank_local => Err(
            "glm5: DECODE_GRAPH_BUCKETS=on requires rank-local decode graphs \
             (not ATTENTION_PLACEMENT=layers); use auto or off"
                .into(),
        ),
        BucketsMode::On if eligibility.static_w8a8_mlp => Err(
            "glm5: DECODE_GRAPH_BUCKETS=on is not supported with static per-tensor W8A8 \
             dense FFN (glm_ffn_*_pt_m64); use auto or off"
                .into(),
        ),
        BucketsMode::On => Ok(true),
    }
}

/// Resolve GLM 5.3 / ML4's graph reserve with explicit override strings (pure,
/// no environment reads). `decode_graphs = false` yields the zero `DECODE_GRAPHS=off`
/// policy; `buckets` picks the bucketed or exact-row working set ([`glm_default`]).
#[allow(clippy::too_many_arguments)]
pub fn glm_resolve(
    text: Option<&str>,
    extra_text: Option<&str>,
    cap_text: Option<&str>,
    family: GlmPrewarmFamily,
    ranks: usize,
    rank: usize,
    decode_graphs: bool,
    buckets: bool,
) -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, cuteafd_loader_placement::placement::graph_reserve::Error> {
    glm_resolve_for_rows(
        text,
        extra_text,
        cap_text,
        family,
        ranks,
        rank,
        GLM_BUCKET_QUALIFIED_MAX_ROWS,
        decode_graphs,
        buckets,
    )
}

/// [`glm_resolve`] with explicit `decode_rows` scaling for wide decode modes (`> 64`).
#[allow(clippy::too_many_arguments)]
pub fn glm_resolve_for_rows(
    text: Option<&str>,
    extra_text: Option<&str>,
    cap_text: Option<&str>,
    family: GlmPrewarmFamily,
    ranks: usize,
    rank: usize,
    decode_rows: u32,
    decode_graphs: bool,
    buckets: bool,
) -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, cuteafd_loader_placement::placement::graph_reserve::Error> {
    let measured = glm_default_for_rows(family, ranks, rank, decode_rows, buckets);
    if decode_graphs {
        cuteafd_loader_placement::placement::graph_reserve::resolve_working_set(text, extra_text, cap_text, rank, measured)
    } else {
        cuteafd_loader_placement::placement::graph_reserve::resolve_working_set(Some("0"), None, None, rank, measured).map(|mut policy| {
            policy.source = "DECODE_GRAPHS=off";
            policy.base_source = policy.source;
            policy
        })
    }
}

/// Resolve GLM 5.3 / ML4's graph reserve under the process's `GPU_GRAPH_RESERVE*`
/// keys. `decode_graphs = false` yields the zero `DECODE_GRAPHS=off` policy;
/// `buckets` picks the bucketed or exact-row working set ([`glm_default`]).
pub fn glm_current(
    family: GlmPrewarmFamily,
    ranks: usize,
    rank: usize,
    decode_graphs: bool,
    buckets: bool,
) -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, cuteafd_loader_placement::placement::graph_reserve::Error> {
    glm_current_for_rows(family, ranks, rank, GLM_BUCKET_QUALIFIED_MAX_ROWS, decode_graphs, buckets)
}

/// [`glm_current`] with explicit `decode_rows` scaling for wide decode modes (`> 64`).
pub fn glm_current_for_rows(
    family: GlmPrewarmFamily,
    ranks: usize,
    rank: usize,
    decode_rows: u32,
    decode_graphs: bool,
    buckets: bool,
) -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, cuteafd_loader_placement::placement::graph_reserve::Error> {
    if !decode_graphs {
        return glm_resolve_for_rows(None, None, None, family, ranks, rank, decode_rows, false, buckets);
    }
    let text = cuteafd_loader_placement::placement::graph_reserve::read_env("GPU_GRAPH_RESERVE")?;
    let extra = cuteafd_loader_placement::placement::graph_reserve::read_env("GPU_GRAPH_RESERVE_EXTRA")?;
    let cap = cuteafd_loader_placement::placement::graph_reserve::read_env("GPU_GRAPH_RESERVE_EXTRA_CAP")?;
    glm_resolve_for_rows(
        text.as_deref(), extra.as_deref(), cap.as_deref(),
        family, ranks, rank, decode_rows, true, buckets,
    )
}

#[cfg(test)]
mod glm_reserve_tests {
    use super::*;
    use cuteafd_loader_placement::{placement::graph_reserve::envelope_bytes, placement::graph_reserve::resolve_working_set, placement::graph_reserve::Error, placement::graph_reserve::GraphFamily, placement::graph_reserve::GRAPH_CHUNK};
    const MIB: u64 = 1 << 20;

    #[test]
    fn ml4_layout_bases_get_working_set_margin() {
        for ranks in [1, 2] {
            for rank in 0..ranks {
                for buckets in [false, true] {
                    let measured = glm_default(GlmPrewarmFamily::MistralLarge4, ranks, rank, buckets);
                    let policy = resolve_working_set(None, None, None, rank, measured).unwrap();
                    let headroom = policy.growth_headroom.unwrap();
                    assert!(headroom >= GRAPH_CHUNK && headroom % GRAPH_CHUNK == 0);
                    assert!(policy.base_bytes > measured.w1 && policy.base_bytes % GRAPH_CHUNK == 0);
                    assert_eq!(policy.bytes, policy.base_bytes + headroom);
                }
            }
        }
    }

    #[test]
    fn glm_buckets_resolves_mode_and_refuses_ineligible_on() {
        use cuteafd_loader_placement::placement::AttentionPlacement;
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
        for mode in [BucketsMode::Off, BucketsMode::Auto, BucketsMode::On] {
            for decode_graphs in [false, true] {
                for decode_rows in [0u32, 1, 64, 65, 128, 129] {
                    for attention in [AttentionPlacement::Heads, AttentionPlacement::Context, AttentionPlacement::Layers] {
                        for static_w8a8_mlp in [false, true] {
                            let eligibility = GlmBucketEligibility {
                                decode_graphs,
                                decode_rows,
                                attention,
                                static_w8a8_mlp,
                            };
                            let eligible = decode_graphs
                                && (1..=GLM_BUCKET_MAX_ROWS).contains(&decode_rows)
                                && attention != AttentionPlacement::Layers
                                && !static_w8a8_mlp;
                            let auto_expected =
                                eligible && decode_rows <= GLM_BUCKET_QUALIFIED_MAX_ROWS;
                            match (mode, glm_buckets(mode, eligibility)) {
                                (BucketsMode::Off, Ok(active)) => assert!(!active),
                                (BucketsMode::Auto, Ok(active)) => assert_eq!(active, auto_expected),
                                (BucketsMode::On, Ok(active)) => {
                                    assert!(eligible && active, "{eligibility:?}");
                                }
                                (BucketsMode::On, Err(err)) => {
                                    assert!(!eligible, "unexpected refusal on eligible {eligibility:?}: {err}");
                                    assert!(err.contains("DECODE_GRAPH_BUCKETS=on"), "{err}");
                                }
                                other => panic!("unexpected result {other:?} for {eligibility:?}"),
                            }
                        }
                    }
                }
            }
        }
        // Check each individual refusal message on `BucketsMode::On`.
        assert!(glm_buckets(BucketsMode::On, GlmBucketEligibility::rank_local(false, 64))
            .unwrap_err().contains("requires DECODE_GRAPHS=on"));
        // Wide m128 stays exact-row under Auto until qualified, while On opts in explicitly.
        assert!(!glm_buckets(BucketsMode::Auto, GlmBucketEligibility::rank_local(true, 128)).unwrap());
        assert!(glm_buckets(BucketsMode::On, GlmBucketEligibility::rank_local(true, 128)).unwrap());
        assert!(glm_buckets(BucketsMode::On, GlmBucketEligibility::rank_local(true, 129))
            .unwrap_err().contains("DECODE_ROWS"));
        assert!(glm_buckets(BucketsMode::On, GlmBucketEligibility {
            attention: AttentionPlacement::Layers,
            ..GlmBucketEligibility::rank_local(true, 64)
        }).unwrap_err().contains("ATTENTION_PLACEMENT=layers"));
        assert!(glm_buckets(BucketsMode::On, GlmBucketEligibility {
            static_w8a8_mlp: true,
            ..GlmBucketEligibility::rank_local(true, 64)
        }).unwrap_err().contains("W8A8"));
    }

    #[test]
    fn glm_resolve_covers_all_four_topologies_modes_and_overrides() {
        for (family, ranks, rank, off_mib, on_mib, reclaimed_mib) in [
            (GlmPrewarmFamily::Glm5, 1, 0, 278u64, 180u64, 98u64),
            (GlmPrewarmFamily::Glm5, 2, 0, 454, 250, 204),
            (GlmPrewarmFamily::Glm5, 2, 1, 458, 246, 212),
            (GlmPrewarmFamily::MistralLarge4, 1, 0, 300, 178, 122),
            (GlmPrewarmFamily::MistralLarge4, 2, 0, 396, 320, 76),
            (GlmPrewarmFamily::MistralLarge4, 2, 1, 394, 316, 78),
        ] {
            let off = glm_resolve(None, None, None, family, ranks, rank, true, false).unwrap();
            let on = glm_resolve(None, None, None, family, ranks, rank, true, true).unwrap();
            assert_eq!(off.bytes, off_mib * MIB, "{family:?} {ranks}x/{rank} off");
            assert_eq!(on.bytes, on_mib * MIB, "{family:?} {ranks}x/{rank} on");
            assert_eq!(off.bytes - on.bytes, reclaimed_mib * MIB, "{family:?} {ranks}x/{rank} reclaimed");
            assert!(on.bytes <= envelope_bytes(
                if family == GlmPrewarmFamily::Glm5 { GraphFamily::Glm5 } else { GraphFamily::Ml4 },
                ranks, rank));

            // DECODE_GRAPHS=off always yields 0 bytes regardless of bucket flag.
            for buckets in [false, true] {
                let disabled = glm_resolve(Some("512MiB"), None, None, family, ranks, rank, false, buckets).unwrap();
                assert_eq!(disabled.bytes, 0);
                assert_eq!(disabled.source, "DECODE_GRAPHS=off");
            }

            // Explicit scalar GPU_GRAPH_RESERVE overrides verbatim in both modes.
            for buckets in [false, true] {
                let scalar = glm_resolve(Some("512MiB"), None, None, family, ranks, rank, true, buckets).unwrap();
                assert_eq!(scalar.bytes, 512 * MIB);
                assert_eq!(scalar.source, "user total");
            }

            // Partial per-GPU override affects only the selected rank; unselected ranks retain mode default.
            let per_gpu_off = glm_resolve(Some("gpu0=333MiB"), None, None, family, ranks, rank, true, false).unwrap();
            let per_gpu_on = glm_resolve(Some("gpu0=333MiB"), None, None, family, ranks, rank, true, true).unwrap();
            if rank == 0 {
                assert_eq!(per_gpu_off.bytes, 333 * MIB);
                assert_eq!(per_gpu_on.bytes, 333 * MIB);
            } else {
                assert_eq!(per_gpu_off.bytes, off_mib * MIB);
                assert_eq!(per_gpu_on.bytes, on_mib * MIB);
            }

            // Extra and cap keys remain rejected on working-set sizing in both modes.
            for buckets in [false, true] {
                assert_eq!(
                    glm_resolve(None, Some("10MB"), None, family, ranks, rank, true, buckets),
                    Err(Error::WorkingSetExtra { key: "GPU_GRAPH_RESERVE_EXTRA" }),
                );
                assert_eq!(
                    glm_resolve(None, None, Some("10%"), family, ranks, rank, true, buckets),
                    Err(Error::WorkingSetExtra { key: "GPU_GRAPH_RESERVE_EXTRA_CAP" }),
                );
            }
        }
    }
}
