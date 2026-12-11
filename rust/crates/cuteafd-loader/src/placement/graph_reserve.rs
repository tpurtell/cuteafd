//! A graph arena is a named owner, independent of GPU_RESERVE and KV policy.
use crate::serving_capacity::glm_graphs::GlmPrewarmFamily;
use cuteafd_core::memory_policy::{Size, SizeError};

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
pub fn glm_default(family: GlmPrewarmFamily, ranks: usize, rank: usize, buckets: bool) -> WorkingSet {
    crate::serving_capacity::glm_graphs::glm_working_set(family, ranks, rank, buckets)
}

/// [`glm_default`] scaled for explicit `decode_rows` (`<= 64` exact measured `m64`,
/// `> 64` proportional wide upper bound without claiming the smaller `m64` bucket plateau).
pub fn glm_default_for_rows(
    family: GlmPrewarmFamily,
    ranks: usize,
    rank: usize,
    decode_rows: u32,
    buckets: bool,
) -> WorkingSet {
    crate::serving_capacity::glm_graphs::glm_working_set_for_rows(family, ranks, rank, decode_rows, buckets)
}

/// Widest GLM 5.3 / Mistral Large 4 decode-row cap whose zero-waste bucket ladder
/// (`[1, 4, 8, 16, 32, 48, 64]`) is physically qualified for `DECODE_GRAPH_BUCKETS=auto` (#315).
pub const GLM_BUCKET_QUALIFIED_MAX_ROWS: u32 = crate::placement::families::glm5::DECODE_ROWS as u32;

/// Widest GLM 5.3 / Mistral Large 4 decode-row cap whose zero-waste bucket ladder
/// (`[1, 4, 8, 16, 32, 48, 64]`, plus `[96, 128]` for wide decode) is supported under
/// explicit `DECODE_GRAPH_BUCKETS=on` (matches `_m64` and `_m128` decode programs).
pub const GLM_BUCKET_MAX_ROWS: u32 = crate::placement::families::glm5::WIDE_DECODE_ROWS as u32;

/// Planner-visible eligibility facts for GLM 5.3 / Mistral Large 4 zero-waste
/// `*d_live_rows` decode graph buckets, matching the engine's own ineligibility
/// checks (`glm5::engine::GlmEngine::live_decode_requirements`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmBucketEligibility {
    pub decode_graphs: bool,
    pub decode_rows: u32,
    pub attention: crate::placement::AttentionPlacement,
    pub exlr8_native: bool,
    pub static_w8a8_mlp: bool,
}

impl GlmBucketEligibility {
    /// Standard non-EXLR8, non-W8A8 rank-local launch (`Heads` or `Context`).
    pub const fn rank_local(decode_graphs: bool, decode_rows: u32) -> Self {
        Self {
            decode_graphs,
            decode_rows,
            attention: crate::placement::AttentionPlacement::Heads,
            exlr8_native: false,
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
///   attention is rank-local (not `Layers`), the checkpoint is not EXLR8 native,
///   and no dense FFN uses static W8A8 per-tensor dispatch; otherwise it keeps
///   exact rows (including unmeasured wide `65..=128` launches);
/// - `on` allows explicit opt-in up to `GLM_BUCKET_MAX_ROWS` (`128`) and fails
///   closed on any ineligibility condition, matching engine startup instead of
///   planning a launch that never starts.
pub fn glm_buckets(
    mode: crate::serving_capacity::decode_graph_buckets::BucketsMode,
    eligibility: GlmBucketEligibility,
) -> Result<bool, String> {
    use crate::placement::AttentionPlacement;
    use crate::serving_capacity::decode_graph_buckets::BucketsMode;
    let fits = eligibility.decode_rows > 0 && eligibility.decode_rows <= GLM_BUCKET_MAX_ROWS;
    let auto_qualified =
        eligibility.decode_rows > 0 && eligibility.decode_rows <= GLM_BUCKET_QUALIFIED_MAX_ROWS;
    let rank_local = eligibility.attention != AttentionPlacement::Layers;
    let eligible = eligibility.decode_graphs
        && fits
        && rank_local
        && !eligibility.exlr8_native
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
        BucketsMode::On if eligibility.exlr8_native => Err(
            "glm5: DECODE_GRAPH_BUCKETS=on is not yet enabled for EXLR8 native checkpoints; \
             use auto or off"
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
) -> Result<Resolved, Error> {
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
) -> Result<Resolved, Error> {
    let measured = glm_default_for_rows(family, ranks, rank, decode_rows, buckets);
    if decode_graphs {
        resolve_working_set(text, extra_text, cap_text, rank, measured)
    } else {
        resolve_working_set(Some("0"), None, None, rank, measured).map(|mut policy| {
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
) -> Result<Resolved, Error> {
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
) -> Result<Resolved, Error> {
    if !decode_graphs {
        return glm_resolve_for_rows(None, None, None, family, ranks, rank, decode_rows, false, buckets);
    }
    let text = read("GPU_GRAPH_RESERVE")?;
    let extra = read("GPU_GRAPH_RESERVE_EXTRA")?;
    let cap = read("GPU_GRAPH_RESERVE_EXTRA_CAP")?;
    glm_resolve_for_rows(
        text.as_deref(), extra.as_deref(), cap.as_deref(),
        family, ranks, rank, decode_rows, true, buckets,
    )
}
/// Per-device V4.1 measured C1 working set under shipping settings (rank-local
/// prewarm intact), scaled by the number of decode lanes sharing the device.
/// Passed directly to `resolve_working_set` / `current_working_set` with no
/// family-local margin or hard-extra arithmetic. `buckets` is the decode-graph
/// bucket mode the engine runs ([`v41_buckets`] when planning, the resolved
/// mode at engine attach): exact-row graphs and bucketed graphs keep different
/// inventories, so each charges its own measured figures.
///
/// Exact rows (`DECODE_GRAPH_BUCKETS=off`, or `auto` falling back), measured
/// from `v41-strided-lanes-ab` reconciliation logs + C1 bands and the five
/// Nov 18 V4.1 graph traces (`v41-width7-layout1`, `v41-width7-layout2`,
/// `v41-history-final`; `largest_bytes = 4 MiB` across all five traces):
/// - 1x RTX GPU 0: `W1_lane = 984 MiB` (944 MiB prewarm/lane + 38 MiB C1
///   `backbone.shared` + 2 MiB 32K index), `shared = 80 MiB` (14 MiB ready
///   shared + 66 MiB `first_request` prefill), `step_growth = 27 MiB/lane`.
/// - 2x RTX GPU 0: `W1_lane = 592 MiB` (590 MiB prewarm/lane + 2 MiB 32K index),
///   `shared = 12 MiB`, `step_growth = 11 MiB/lane`.
/// - 2x RTX GPU 1: `W1_lane = 594 MiB` (592 MiB prewarm/lane + 2 MiB 32K index),
///   `shared = 14 MiB` (incl. 6 MiB spanning `dspark_chain`), `step_growth = 11 MiB/lane`.
///
/// For 128 verify rows, the Nov 25 no-churn StridedPLE census (#2460,
/// `v41-r128-nochurn-traces`) measured one-lane charged high-water of
/// 3286 / 1348 / 1356 MiB (TP1 / TP2 GPU0 / GPU1). Use that retained
/// working set, not the C1-only boundary, to prevent churn at C8/C16.
/// The Dec 7 exact-row arms (#383 r3 p2 min, r4 p1 max) stay inside these
/// charges: min high-water 3158 MiB, max 1422 / 1430 MiB against 1444 / 1452.
///
/// Bucketed graphs (`DECODE_GRAPH_BUCKETS=on`, or `auto` resolving on), the
/// Dec 7 Ready census with startup `backbone.shared` prewarm (#398 job 7145,
/// kit `peerswarm.state/work/data/2026/12/07/v41-qualify-398`), in MiB:
/// - 1x one lane at 128 rows: Ready arena 1096, C1 1142, C1-C16 high-water
///   1150 (`total128`).
/// - 2x two lanes at 64 rows, GPU 0 / GPU 1: Ready arena 552 / 556, C1
///   558 / 568, high-water 562 / 572, so `lane64` is `(562 - 12) / 2 = 275`
///   and `(572 - 14) / 2 = 279`, with the exact-row `shared`.
/// Unmeasured bucketed points keep the exact-row figure, an upper bound: the
/// 1x 64-row `lane64` (no 64-row single-RTX card in the census), the 2x
/// 128-row `total128` and every `step64` (the census grew 1-2 MiB/lane).
/// Above 128 rows a bucketed launch charges the exact-row figures, since no
/// bucketed band was measured there.
///
/// Remove the existing shared allowance before scaling per-lane storage;
/// scale the step estimate by the same measured ratio. Interpolate between
/// the two measured row bands, extrapolate above 128 (not a measured band).
/// Single-capture high-water is still 4 MiB on all three devices.
/// An unknown layout returns `None` so it never borrows another layout's inventory.
pub fn v41_working_set(ranks: usize, rank: usize, lanes: u8, decode_rows: u32, buckets: bool) -> Option<WorkingSet> {
    const MIB: u64 = 1 << 20;
    let lanes = u64::from(lanes.max(1));
    let bucketed = buckets && decode_rows <= 128;
    let (lane64, shared, step64, total128) = match (ranks, rank, bucketed) {
        (1, 0, false) => (984u64, 80, 27, 3286),
        (1, 0, true) => (984, 80, 27, 1150),
        (2, 0, false) => (592, 12, 11, 1348),
        (2, 0, true) => (275, 12, 11, 1348),
        (2, 1, false) => (594, 14, 11, 1356),
        (2, 1, true) => (279, 14, 11, 1356),
        _ => return None,
    };
    let additional = (total128 - shared - lane64) * u64::from(decode_rows.saturating_sub(64));
    let lane = lane64 * MIB + (additional * MIB).div_ceil(64);
    let step = (step64 * lane).div_ceil(lane64);
    Some(WorkingSet { w1: lanes * lane + shared * MIB, step_growth: lanes * step, capture_growth: 4 * MIB })
}

/// Widest V4.1 decode-row cap whose bucket ladder no V4.1 route threshold
/// straddles: `hc_mixes.small_2d_8` switches at 160 rows, between the 128 rung
/// and any wider cap. Above it the engine's `auto` keeps exact-row graphs and
/// `on` refuses to start (`deepseek_v41::v41_live_rows::check_ladder`).
pub const V41_BUCKET_MAX_ROWS: u32 = 160;

/// Whether a V4.1 launch runs bucketed decode graphs, planned from the
/// requested mode with the engine's resolver rules (`v41_live_rows::resolve`,
/// pinned by the daemon's agreement test): `off` keeps exact rows; `auto` and
/// `on` bucket when decode graphs are on and the row cap's ladder aligns
/// (V4.1 is qualified and its `*_live` entry points are native, so no twin
/// is ever missing). `on` with graphs off or a straddled cap fails closed
/// here, as it does at engine startup, instead of planning a launch that
/// never starts.
pub fn v41_buckets(mode: crate::serving_capacity::decode_graph_buckets::BucketsMode, decode_graphs: bool,
    decode_rows: u32) -> Result<bool, String> {
    use crate::serving_capacity::decode_graph_buckets::BucketsMode;
    let aligned = decode_rows <= V41_BUCKET_MAX_ROWS;
    match mode {
        BucketsMode::Off => Ok(false),
        BucketsMode::Auto => Ok(decode_graphs && aligned),
        BucketsMode::On if !decode_graphs =>
            Err("deepseek_v41: DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on".into()),
        BucketsMode::On if !aligned => Err(format!("deepseek_v41: DECODE_GRAPH_BUCKETS=on: a V4.1 route threshold \
            straddles the bucket ladder above {V41_BUCKET_MAX_ROWS} decode rows (got {decode_rows}); use auto or off")),
        BucketsMode::On => Ok(true),
    }
}

/// Resolve V4.1's reserve through the shared `current_working_set` rule for
/// measured layouts, or the family × ranks envelope for any other rank count.
/// `decode_graphs = false` yields `disabled(rank)`; `buckets` picks the
/// bucketed or exact-row working set ([`v41_working_set`]).
pub fn v41_current(ranks: usize, rank: usize, lanes: u8, decode_rows: u32, decode_graphs: bool, buckets: bool)
    -> Result<Resolved, Error> {
    if !decode_graphs { return Ok(disabled(rank)); }
    match v41_working_set(ranks, rank, lanes, decode_rows, buckets) {
        Some(measured) => current_working_set(rank, measured),
        None => current_envelope(GraphFamily::V41, ranks, rank),
    }
}

/// A coordinator decode-graph family, as the family × ranks reserve envelope keys it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GraphFamily {
    Muse, Kimi, Mimo, Qwen35, Step5, V4, V41, MiniMax, Glm5, Ml4, GlmFlash, Qwen4, Hy4Flash, Hy4,
    Inkling2, Inkling2Mini, Ernie55Flash, Lfm3, Ergo,
}

impl GraphFamily {
    pub const ALL: [Self; 19] = [Self::Muse, Self::Kimi, Self::Mimo, Self::Qwen35, Self::Step5, Self::V4,
        Self::V41, Self::MiniMax, Self::Glm5, Self::Ml4, Self::GlmFlash, Self::Qwen4, Self::Hy4Flash, Self::Hy4,
        Self::Inkling2, Self::Inkling2Mini, Self::Ernie55Flash, Self::Lfm3, Self::Ergo];
}

const MIB: u64 = 1 << 20;

/// The fallback reserve when a family's specialized resolver has no entry for a
/// combination: the largest default charge across that family's measured points
/// at that coordinator rank count, per rank (views, onboarding counts,
/// checkpoints, attention placements, concurrencies). Specialized entries stay
/// the first choice; this only replaces what used to resolve to a 0 reserve.
/// Values are charged bytes with no environment override, recomputed from each
/// family's checked-in census by `coverage_tests::envelopes_equal_measured_maxima`
/// (sources at `ef8db1f393`):
/// - Muse `muse_prewarm.json` (1, onboard 2) base+tail+500 MB extra; (2, onboard 0).
/// - Kimi `kimi_prewarm.json`: K6 1x; K6 2x (larger than BF16 2x and the provisional census).
/// - MiMo `mimo_prewarm.json`: Flash `mimof-48` 1x (extra capped at base); Pro `mimop-70` 2x.
/// - Qwen 3.5 `qwen35_prewarm.json` 27B BF16/FP8-KV 1x; no 2x census, so 2x
///   borrows the 1x value on each rank (an upper bound: each rank owns half the layers).
/// - Step-5 `step5_prewarm.json` EXL3 K4+Core-K6 1x+3 / 2x+6 traces.
/// - V4 `v4_prewarm.json` traced `rtx1-spark`; `rtx2-spark` (larger than `rtx2-local`).
/// - V4.1 `v41_working_set`: 1x one lane at 128 rows; 2x one lane at 128 rows (the
///   formula covers every lane/row input at 1 or 2 ranks; this only serves other rank counts).
/// - MiniMax `measured_graph_base`: 1x C16 heads; 2x C16 heads (larger than layers/F32).
/// - GLM 5.3 / ML4 `glm_working_set` (ML4 1x is the scaled 88/78 entry).
/// - GLM Flash `glmf_graphs::working_set`: 1x; 2x split DFlash (both ranks 94 MiB W1).
/// - Qwen4 `qwen_working_set`; Hy4-flash `hy4_graphs` full-card census (1x max of
///   local and Spark onboarding; 2x max of local TP2 and TP2 + Sparks); Hy4
///   `hy4::graph_reserve` full-card DFly2 census.
/// - Inkling 2 lag-8 working sets plus margin; Inkling 2 Mini at its measured
///   boot-C64 speculating key space (128 keys).
/// - ERNIE 5.5 Flash: exact K8/FP8/bundled dSpark census (1x+2 Sparks and
///   2x+0 Sparks); unmeasured checkpoints, KV formats, or options fall back to
///   this envelope.
/// - LFM3: RTX SM120 graph census (2026-12-06, LFM3-1.7B NVFP4), the max of
///   the 32K and native-context launches per TP; each row is the working-set
///   hard cap per rank (`lfm3_graphs`).
/// - Ergo: provisional pre-census planning envelope (`ergo_graphs`), until GPU
///   `W1` trace measurements establish a hardware census.
pub const ENVELOPES: &[(GraphFamily, usize, &[u64])] = &[
    (GraphFamily::Muse, 1, &[1_559_061_760]),
    (GraphFamily::Muse, 2, &[1_789_748_480, 1_804_428_544]),
    (GraphFamily::Kimi, 1, &[2_332_910_848]),
    (GraphFamily::Kimi, 2, &[2_039_309_568, 2_043_503_872]),
    (GraphFamily::Mimo, 1, &[847_249_408]),
    (GraphFamily::Mimo, 2, &[1_148_019_968, 1_091_396_864]),
    (GraphFamily::Qwen35, 1, &[1_101_882_624]),
    (GraphFamily::Step5, 1, &[3_909_969_152]),
    (GraphFamily::Step5, 2, &[3_337_446_656, 3_131_925_760]),
    (GraphFamily::V4, 1, &[1_171_088_640]),
    (GraphFamily::V4, 2, &[1_454_204_160, 1_454_204_160]),
    (GraphFamily::V41, 1, &[3_952 * MIB]),
    (GraphFamily::V41, 2, &[1_626 * MIB, 1_636 * MIB]),
    (GraphFamily::MiniMax, 1, &[84 * MIB]),
    (GraphFamily::MiniMax, 2, &[168 * MIB, 132 * MIB]),
    (GraphFamily::Glm5, 1, &[278 * MIB]),
    (GraphFamily::Glm5, 2, &[454 * MIB, 458 * MIB]),
    (GraphFamily::Ml4, 1, &[300 * MIB]),
    (GraphFamily::Ml4, 2, &[396 * MIB, 394 * MIB]),
    (GraphFamily::GlmFlash, 1, &[178 * MIB]),
    (GraphFamily::GlmFlash, 2, &[198 * MIB, 198 * MIB]),
    (GraphFamily::Qwen4, 1, &[134 * MIB]),
    (GraphFamily::Qwen4, 2, &[116 * MIB, 120 * MIB]),
    (GraphFamily::Hy4Flash, 1, &[946 * MIB]),
    (GraphFamily::Hy4Flash, 2, &[1760 * MIB, 1660 * MIB]),
    (GraphFamily::Hy4, 1, &[1164 * MIB]),
    (GraphFamily::Hy4, 2, &[1748 * MIB, 1760 * MIB]),
    (GraphFamily::Inkling2, 1, &[398 * MIB]),
    (GraphFamily::Inkling2, 2, &[454 * MIB, 240 * MIB]),
    (GraphFamily::Inkling2Mini, 1, &[1_238 * MIB]),
    (GraphFamily::Ernie55Flash, 1, &[188 * MIB]),
    (GraphFamily::Ernie55Flash, 2, &[282 * MIB, 280 * MIB]),
    (GraphFamily::Lfm3, 1, &[122 * MIB]),
    (GraphFamily::Lfm3, 2, &[130 * MIB, 130 * MIB]),
    (GraphFamily::Ergo, 1, &crate::serving_capacity::ergo_graphs::PROVISIONAL_1X),
    (GraphFamily::Ergo, 2, &crate::serving_capacity::ergo_graphs::PROVISIONAL_2X),
];

/// The envelope for `rank` of a `ranks`-GPU layout: the same rank count's row,
/// else the largest value of the family's other rows (Qwen 3.5 2x borrows 1x;
/// an unknown rank count takes the family's largest). Every family has a row.
pub fn envelope_bytes(family: GraphFamily, ranks: usize, rank: usize) -> u64 {
    let rows = || ENVELOPES.iter().filter(move |(f, _, _)| *f == family);
    rows().find(|(_, r, _)| *r == ranks).and_then(|(_, _, bytes)| bytes.get(rank).copied())
        .or_else(|| rows().flat_map(|(_, _, bytes)| bytes.iter().copied()).max())
        .expect("every graph family has an envelope row")
}

/// Charge an envelope: an explicit `GPU_GRAPH_RESERVE` total is exact (and
/// conflicts with either extra key); an explicit `GPU_GRAPH_RESERVE_EXTRA` adds
/// to the envelope, bounded by an explicit cap. No implicit extra: the envelope
/// is already a charged total.
pub fn resolve_envelope(text: Option<&str>, extra_text: Option<&str>, cap_text: Option<&str>,
    rank: usize, bytes: u64) -> Result<Resolved, Error> {
    if select(text, rank, false, "GPU_GRAPH_RESERVE", false)?.is_some() {
        return resolve_with_extra(text, extra_text, cap_text, rank, false, 0, 0);
    }
    let extra = select(extra_text, rank, false, "GPU_GRAPH_RESERVE_EXTRA", true)?;
    let cap = select(cap_text, rank, false, "GPU_GRAPH_RESERVE_EXTRA_CAP", true)?;
    let extra_bytes = extra.map_or(Ok(0), |value| value.bytes("GPU_GRAPH_RESERVE_EXTRA", bytes))?;
    let cap_bytes = cap.map(|value| value.bytes("GPU_GRAPH_RESERVE_EXTRA_CAP", bytes)).transpose()?;
    let effective_extra_bytes = cap_bytes.map_or(extra_bytes, |cap| extra_bytes.min(cap));
    Ok(Resolved {
        bytes: bytes.checked_add(effective_extra_bytes).ok_or(Error::Overflow { key: "GPU_GRAPH_RESERVE" })?,
        source: "family × ranks envelope", base_bytes: bytes, base_source: FAMILY,
        extra_bytes, extra_source: if extra.is_some() { USER } else { FAMILY },
        cap_bytes, cap_source: if cap.is_some() { USER } else { FAMILY }, effective_extra_bytes,
        growth_headroom: None,
    })
}

/// The envelope fallback under the process's reserve keys.
pub fn current_envelope(family: GraphFamily, ranks: usize, rank: usize) -> Result<Resolved, Error> {
    current_envelope_bytes(rank, envelope_bytes(family, ranks, rank))
}

/// An explicit envelope fallback under the process's `GPU_GRAPH_RESERVE*` keys.
pub fn current_envelope_bytes(rank: usize, bytes: u64) -> Result<Resolved, Error> {
    let text = read("GPU_GRAPH_RESERVE")?;
    let extra = read("GPU_GRAPH_RESERVE_EXTRA")?;
    let cap = read("GPU_GRAPH_RESERVE_EXTRA_CAP")?;
    resolve_envelope(text.as_deref(), extra.as_deref(), cap.as_deref(), rank, bytes)
}

/// The graphs-off policy: nothing charged, no device cache.
pub fn disabled(rank: usize) -> Resolved {
    resolve(Some("0"), rank, false, 0, 0).expect("a zero reserve always resolves")
}

/// Kimi K3 selects its arena by checkpoint core format and coordinator rank count: TP2 captures a
/// different inventory than a single coordinator.
///
/// Zero-waste `*d_live_rows` bucketed decode graphs (`#316`) reserve substantially less arena than
/// exact-row graphs; measured census and ABBA numbers live in
/// `data/2026/12/07/kimi-live-316-stage2b/REPORT.md`. Exact-row reserve constants in
/// `kimi_prewarm.json` remain unchanged so `DECODE_GRAPH_BUCKETS=off` stays safe.
pub fn kimi_default(core: crate::serving_capacity::kimi_prewarm::KimiCoreFormat, ranks: usize, rank: usize) -> (u64, u64) {
    crate::serving_capacity::kimi_prewarm::kimi_reserve(core, ranks, rank)
}
pub fn source(id: &str) -> String { format!("graph reserve: {id}") }
pub fn is_source(source: &str) -> bool { source.starts_with("graph reserve: ") || source.starts_with("startup graphs: ") }

const FAMILY: &str = "family default";
const USER: &str = "user override";
const DEFAULT_EXTRA: u64 = 500_000_000;
pub const GRAPH_CHUNK: u64 = 2 << 20;
const WORKING_SET_SLACK_MIN_BYTES: u128 = 100_000_000;

/// One chunk or twice the largest single capture, rounded up once. The caller
/// clamps the result to half the hard reserve.
pub fn capture_growth_headroom(growth: u64, chunk: u64) -> u64 {
    let chunk = u128::from(chunk);
    u64::try_from((2 * u128::from(growth)).div_ceil(chunk).max(1) * chunk).unwrap_or(u64::MAX)
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("{key}: {error}")]
    Size { key: &'static str, error: SizeError },
    #[error("{key}: invalid graph reserve selector {selector:?}; expected gpuN=value")]
    Selector { key: &'static str, selector: String },
    #[error("{key}: duplicate graph reserve selector {selector}")]
    Duplicate { key: &'static str, selector: String },
    #[error("SPARK_GRAPH_RESERVE accepts one size for every worker")]
    SparkSelector,
    #[error("{key}: graph reserve overflows")]
    Overflow { key: &'static str },
    #[error("{key}: environment value is not UTF-8")]
    Environment { key: &'static str },
    #[error("GPU_GRAPH_RESERVE is a user total and conflicts with {key}")]
    Conflict { key: &'static str },
    #[error("{key} is not supported with working-set graph sizing; use GPU_GRAPH_RESERVE for the total")]
    WorkingSetExtra { key: &'static str },
}

/// The admission charge and the exact inputs that produced it. `extra_bytes` is
/// the requested headroom; `effective_extra_bytes` is the headroom after capping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct Resolved {
    #[serde(rename = "charged_bytes")]
    pub bytes: u64,
    #[serde(rename = "charged_source")]
    pub source: &'static str,
    pub base_bytes: u64,
    pub base_source: &'static str,
    pub extra_bytes: u64,
    pub extra_source: &'static str,
    pub cap_bytes: Option<u64>,
    pub cap_source: &'static str,
    pub effective_extra_bytes: u64,
    /// Census seed for the runtime's adaptive margin; absent for prewarm reserves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub growth_headroom: Option<u64>,
}

#[derive(Clone, Copy)]
enum Value { Bytes(u64), Percent(u64) }
impl Value {
    fn parse(key: &'static str, text: &str, percentage: bool) -> Result<Self, Error> {
        if let Some(number) = text.trim().strip_suffix('%').filter(|_| percentage) {
            // Size's decimal grammar gives millionths without floating-point rounding.
            let parts = format!("{}MB", number.trim()).parse::<Size>()
                .map_err(|error| Error::Size { key, error })?.0;
            Ok(Self::Percent(parts))
        } else {
            text.parse::<Size>().map(|size| Self::Bytes(size.0))
                .map_err(|error| Error::Size { key, error })
        }
    }
    fn bytes(self, key: &'static str, base: u64) -> Result<u64, Error> {
        match self {
            Self::Bytes(bytes) => Ok(bytes),
            Self::Percent(parts) => u64::try_from(u128::from(base) * u128::from(parts) / 100_000_000)
                .map_err(|_| Error::Overflow { key }),
        }
    }
}

/// A scalar applies independently to every GPU; unspecified selectors retain
/// that device's default. Validate every entry, including unselected devices.
fn select(text: Option<&str>, rank: usize, spark: bool, key: &'static str,
    percentage: bool) -> Result<Option<Value>, Error> {
    let Some(text) = text.filter(|text| !text.trim().is_empty()) else { return Ok(None) };
    if !text.contains('=') { return Value::parse(key, text, percentage).map(Some) }
    if spark { return Err(Error::SparkSelector) }
    let mut seen = std::collections::HashSet::new();
    let mut selected = None;
    for item in text.split(',') {
        let invalid = || Error::Selector { key, selector: item.into() };
        let (selector, value) = item.trim().split_once('=').ok_or_else(invalid)?;
        let index = selector.strip_prefix("gpu").and_then(|n| n.parse::<usize>().ok()).ok_or_else(invalid)?;
        if selector != format!("gpu{index}") { return Err(invalid()) }
        if !seen.insert(index) { return Err(Error::Duplicate { key, selector: selector.into() }) }
        let value = Value::parse(key, value, percentage)?;
        if index == rank { selected = Some(value) }
    }
    Ok(selected)
}

/// Resolve the trace-derived base plus shared bounded runtime headroom. Spark
/// workers retain the scalar reserve policy and never acquire an extra owner.
pub fn resolve_with_extra(text: Option<&str>, extra_text: Option<&str>, cap_text: Option<&str>,
    rank: usize, spark: bool, base: u64, tail: u64) -> Result<Resolved, Error> {
    let key = if spark { "SPARK_GRAPH_RESERVE" } else { "GPU_GRAPH_RESERVE" };
    let selected = select(text, rank, spark, key, false)?;
    let base_bytes = match selected {
        Some(value) => value.bytes(key, 0)?,
        None => base.checked_add(tail).ok_or(Error::Overflow { key })?,
    };
    let base_source = if selected.is_some() { USER } else { FAMILY };
    let extra = if spark { None } else { select(extra_text, rank, false, "GPU_GRAPH_RESERVE_EXTRA", true)? };
    let cap = if spark { None } else { select(cap_text, rank, false, "GPU_GRAPH_RESERVE_EXTRA_CAP", true)? };
    if selected.is_some() && !spark {
        for (key, value) in [("GPU_GRAPH_RESERVE_EXTRA", extra), ("GPU_GRAPH_RESERVE_EXTRA_CAP", cap)] {
            if value.is_some() { return Err(Error::Conflict { key }) }
        }
    }
    if selected.is_some() || spark {
        return Ok(Resolved { bytes: base_bytes, source: if selected.is_some() { "user total" } else { FAMILY },
            base_bytes, base_source, extra_bytes: 0, extra_source: "not applicable", cap_bytes: None,
            cap_source: "not applicable", effective_extra_bytes: 0, growth_headroom: None });
    }
    let extra_bytes = extra.unwrap_or(Value::Bytes(DEFAULT_EXTRA))
        .bytes("GPU_GRAPH_RESERVE_EXTRA", base_bytes)?;
    let cap_bytes = match cap {
        Some(value) => Some(value.bytes("GPU_GRAPH_RESERVE_EXTRA_CAP", base_bytes)?),
        None if extra.is_none() => Some(base_bytes),
        None => None,
    };
    let effective_extra_bytes = cap_bytes.map_or(extra_bytes, |cap| extra_bytes.min(cap));
    let bytes = base_bytes.checked_add(effective_extra_bytes).ok_or(Error::Overflow { key })?;
    Ok(Resolved { bytes, source: "family default with extra",
        base_bytes, base_source, extra_bytes, extra_source: if extra.is_some() { USER } else { FAMILY },
        cap_bytes, cap_source: if cap.is_some() { USER } else { FAMILY }, effective_extra_bytes,
        growth_headroom: None })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkingSet {
    pub w1: u64,
    pub step_growth: u64,
    pub capture_growth: u64,
}

/// Start donor pressure at `W1 + max(20% of W1, 100 MB, 2x step growth)`, rounded
/// up to 2 MiB. Charge that soft cap plus the single-capture growth headroom.
pub fn resolve_working_set(text: Option<&str>, extra_text: Option<&str>, cap_text: Option<&str>,
    rank: usize, measured: WorkingSet) -> Result<Resolved, Error> {
    let key = "GPU_GRAPH_RESERVE";
    let selected = select(text, rank, false, key, false)?;
    for (key, text) in [("GPU_GRAPH_RESERVE_EXTRA", extra_text), ("GPU_GRAPH_RESERVE_EXTRA_CAP", cap_text)] {
        if select(text, rank, false, key, true)?.is_some() {
            return Err(Error::WorkingSetExtra { key });
        }
    }
    let headroom = capture_growth_headroom(measured.capture_growth, GRAPH_CHUNK);
    if let Some(value) = selected {
        let bytes = value.bytes(key, 0)?;
        let margin = headroom.min(bytes / 2);
        return Ok(Resolved {
            bytes, source: "user total", base_bytes: bytes - margin,
            base_source: USER, extra_bytes: 0, extra_source: "not applicable",
            cap_bytes: None, cap_source: "not applicable", effective_extra_bytes: 0,
            growth_headroom: Some(margin),
        });
    }
    let w1 = u128::from(measured.w1);
    let chunk = u128::from(GRAPH_CHUNK);
    let slack = w1.div_ceil(5).max(WORKING_SET_SLACK_MIN_BYTES).max(2 * u128::from(measured.step_growth));
    let soft = u64::try_from((w1 + slack).div_ceil(chunk) * chunk).map_err(|_| Error::Overflow { key })?;
    // Margin <= hard/2 is equivalent to margin <= soft, before adding it.
    let margin = headroom.min(soft);
    let bytes = soft.checked_add(margin).ok_or(Error::Overflow { key })?;
    Ok(Resolved {
        bytes, source: "working-set reserve", base_bytes: soft, base_source: FAMILY,
        extra_bytes: headroom, extra_source: FAMILY, cap_bytes: Some(bytes / 2), cap_source: FAMILY,
        effective_extra_bytes: margin, growth_headroom: Some(margin),
    })
}

pub fn current_working_set(rank: usize, measured: WorkingSet) -> Result<Resolved, Error> {
    let text = read("GPU_GRAPH_RESERVE")?;
    let extra = read("GPU_GRAPH_RESERVE_EXTRA")?;
    let cap = read("GPU_GRAPH_RESERVE_EXTRA_CAP")?;
    resolve_working_set(text.as_deref(), extra.as_deref(), cap.as_deref(), rank, measured)
}

/// Look up a coordinator census by its exact family-defined layout and rank;
/// any other combination charges the family × ranks envelope, never 0.
pub fn current_census<K: PartialEq>(rank: usize, layout: Option<K>, table: &[(K, usize, WorkingSet)],
    family: GraphFamily, ranks: usize) -> Result<Resolved, Error> {
    match census_working_set(rank, layout, table) {
        Some(measured) => current_working_set(rank, measured),
        None => current_envelope(family, ranks, rank),
    }
}

/// Scale a measured 64-row working set proportionally for wider decode modes (`> 64`),
/// 2 MiB chunk-aligned, leaving `<= 64` exact and unchanged.
pub fn scale_working_set_for_rows(base: WorkingSet, decode_rows: u32) -> WorkingSet {
    if decode_rows <= 64 {
        return base;
    }
    let rows = u64::from(decode_rows);
    WorkingSet {
        w1: (base.w1 * rows).div_ceil(64).next_multiple_of(GRAPH_CHUNK),
        step_growth: (base.step_growth * rows).div_ceil(64),
        capture_growth: base.capture_growth,
    }
}

/// Scale a 64-row family envelope proportionally for wider decode modes (`> 64`),
/// 2 MiB chunk-aligned, leaving `<= 64` exact and unchanged.
pub fn scale_envelope_for_rows(bytes: u64, decode_rows: u32) -> u64 {
    if decode_rows <= 64 {
        return bytes;
    }
    (bytes * u64::from(decode_rows)).div_ceil(64).next_multiple_of(GRAPH_CHUNK)
}

/// [`current_census`] scaled for explicit `decode_rows`: `<= 64` returns the exact measured
/// census or envelope; wider modes (`> 64`, e.g., `DECODE_ROWS=128`) scale proportionally by
/// `decode_rows / 64` (2 MiB aligned) while preserving user `GPU_GRAPH_RESERVE*` overrides.
pub fn current_census_for_rows<K: PartialEq>(
    rank: usize,
    layout: Option<K>,
    table: &[(K, usize, WorkingSet)],
    family: GraphFamily,
    ranks: usize,
    decode_rows: u32,
) -> Result<Resolved, Error> {
    if decode_rows <= 64 {
        return current_census(rank, layout, table, family, ranks);
    }
    match census_working_set(rank, layout, table) {
        Some(measured) => current_working_set(rank, scale_working_set_for_rows(measured, decode_rows)),
        None => {
            let text = read("GPU_GRAPH_RESERVE")?;
            let extra = read("GPU_GRAPH_RESERVE_EXTRA")?;
            let cap = read("GPU_GRAPH_RESERVE_EXTRA_CAP")?;
            let bytes = scale_envelope_for_rows(envelope_bytes(family, ranks, rank), decode_rows);
            resolve_envelope(text.as_deref(), extra.as_deref(), cap.as_deref(), rank, bytes)
        }
    }
}

pub fn census_working_set<K: PartialEq>(rank: usize, layout: Option<K>, table: &[(K, usize, WorkingSet)]) -> Option<WorkingSet> {
    let layout = layout?;
    table.iter().find_map(|(key, gpu, measured)|
        (*gpu == rank && key == &layout).then_some(*measured))
}

pub fn resolve(text: Option<&str>, rank: usize, spark: bool, base: u64, tail: u64) -> Result<Resolved, Error> {
    resolve_with_extra(text, None, None, rank, spark, base, tail)
}

/// Physical capture floor, independent of graph ownership and GPU_RESERVE.
pub fn physical_floor(text: Option<&str>, rank: usize, memory_padding: u64) -> Result<u64, Error> {
    let key = "GRAPH_DISABLE_LOW_MEM";
    select(text, rank, false, key, false)?.map_or(Ok(memory_padding / 2), |value| value.bytes(key, 0))
}

pub fn current(rank: usize, spark: bool, base: u64, tail: u64) -> Result<Resolved, Error> {
    let text = read(if spark { "SPARK_GRAPH_RESERVE" } else { "GPU_GRAPH_RESERVE" })?;
    let extra = if spark { None } else { read("GPU_GRAPH_RESERVE_EXTRA")? };
    let cap = if spark { None } else { read("GPU_GRAPH_RESERVE_EXTRA_CAP")? };
    resolve_with_extra(text.as_deref(), extra.as_deref(), cap.as_deref(), rank, spark, base, tail)
}

fn read(key: &'static str) -> Result<Option<String>, Error> {
    match std::env::var(format!("CUTEAFD_{key}")) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(_) => Err(Error::Environment { key }),
    }
}

/// Select whole prewarm entries against every device's base. The caller supplies
/// cumulative arena estimates so shared allocator tails are charged only once.
/// Pinned entries are indivisible as a set; the remaining list is a prefix.
pub fn prewarm_selection(pinned: &[bool], bases: &[u64],
    mut fits: impl FnMut(&[usize], &[u64]) -> bool) -> Vec<usize> {
    let mut selected: Vec<_> = pinned.iter().enumerate().filter_map(|(index, pin)| pin.then_some(index)).collect();
    if bases.iter().any(|base| *base == 0) || !fits(&selected, bases) { return Vec::new() }
    for (index, pin) in pinned.iter().enumerate() {
        if *pin { continue }
        selected.push(index);
        if !fits(&selected, bases) { selected.pop(); break }
    }
    selected
}

#[cfg(test)]
#[path = "graph_reserve_coverage_tests.rs"]
mod coverage_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelope_is_a_charged_total_with_exact_user_overrides() {
        let bytes = 300 << 20;
        let policy = resolve_envelope(None, None, None, 0, bytes).unwrap();
        assert_eq!((policy.bytes, policy.source, policy.effective_extra_bytes), (bytes, "family × ranks envelope", 0));
        assert_eq!(resolve_envelope(Some("0"), None, None, 0, bytes).unwrap().bytes, 0);
        assert_eq!(resolve_envelope(Some("gpu1=64MiB"), None, None, 1, bytes).unwrap().bytes, 64 << 20);
        assert_eq!(resolve_envelope(Some("gpu1=64MiB"), None, None, 0, bytes).unwrap().bytes, bytes);
        assert_eq!(resolve_envelope(None, Some("10MiB"), None, 0, bytes).unwrap().bytes, bytes + (10 << 20));
        assert_eq!(resolve_envelope(None, Some("10MiB"), Some("4MiB"), 0, bytes).unwrap().bytes, bytes + (4 << 20));
        assert!(resolve_envelope(Some("1GiB"), Some("10MiB"), None, 0, bytes).is_err());
    }

    #[test]
    fn envelope_borrows_another_rank_count_only_when_its_own_is_missing() {
        assert_eq!(envelope_bytes(GraphFamily::Muse, 2, 1), 1_804_428_544);
        assert_eq!(envelope_bytes(GraphFamily::Qwen35, 2, 0), envelope_bytes(GraphFamily::Qwen35, 1, 0));
        assert_eq!(envelope_bytes(GraphFamily::Qwen35, 2, 1), envelope_bytes(GraphFamily::Qwen35, 1, 0));
        assert_eq!(envelope_bytes(GraphFamily::Inkling2, 3, 2), 454 << 20);
        for family in GraphFamily::ALL {
            for ranks in 0..=3 {
                for rank in 0..ranks.max(1) { assert!(envelope_bytes(family, ranks, rank) > 0, "{family:?} {ranks}"); }
            }
        }
    }

    #[test]
    fn census_lookup_never_borrows_another_layout_or_rank() {
        let measured = WorkingSet { w1: 12 << 20, step_growth: 12 << 20, capture_growth: 2 << 20 };
        let table = [("dual", 1, measured)];
        assert_eq!(census_working_set(1, Some("dual"), &table), Some(measured));
        assert_eq!(census_working_set(0, Some("dual"), &table), None);
        assert_eq!(census_working_set(1, Some("single"), &table), None);
        assert_eq!(census_working_set(1, None, &table), None);
    }

    #[test]
    fn physical_floor_defaults_selectors_and_disable() {
        assert_eq!(physical_floor(None, 0, 100 << 20).unwrap(), 50 << 20);
        assert_eq!(physical_floor(None, 0, 0).unwrap(), 0);
        assert_eq!(physical_floor(Some("75MB"), 1, 100).unwrap(), 75_000_000);
        assert_eq!(physical_floor(Some("gpu0=0,gpu1=25MiB"), 0, 100).unwrap(), 0);
        assert_eq!(physical_floor(Some("gpu0=0,gpu1=25MiB"), 1, 100).unwrap(), 25 << 20);
        assert_eq!(physical_floor(Some("gpu0=0,gpu1=25MiB"), 2, 100).unwrap(), 50);
        for invalid in ["10%", "gpu0=1,gpu0=2", "gpu1=no", "spark=1", "gpu01=1"] {
            assert!(physical_floor(Some(invalid), 0, 100).is_err(), "{invalid}");
        }
    }

    #[test]
    fn defaults_bound_shared_headroom_by_the_trace_base() {
        for (base, charged) in [(109_000_000, 218_000_000), (5_100_000_000, 5_600_000_000)] {
            let policy = resolve(None, 0, false, base, 0).unwrap();
            assert_eq!(policy.bytes, charged);
            assert_eq!(policy.extra_bytes, 500_000_000);
            assert_eq!(policy.cap_bytes, Some(base));
            assert_eq!(policy.source, "family default with extra");
        }
        for buckets in [false, true] {
            let measured = glm_default(GlmPrewarmFamily::Glm5, 1, 0, buckets);
            let policy = resolve_working_set(None, None, None, 0, measured).unwrap();
            let headroom = policy.growth_headroom.unwrap();
            assert!(headroom >= GRAPH_CHUNK && headroom % GRAPH_CHUNK == 0);
            assert!(policy.base_bytes > measured.w1 && policy.base_bytes % GRAPH_CHUNK == 0);
            assert_eq!(policy.bytes, policy.base_bytes + headroom);
        }
    }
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
    fn explicit_size_or_percentage_has_no_implicit_cap() {
        for (extra, bytes) in [("500MB", 600_000_000), ("250%", 350_000_000), ("12.5%", 112_500_000)] {
            let policy = resolve_with_extra(None, Some(extra), None, 0, false, 100_000_000, 0).unwrap();
            assert_eq!(policy.bytes, bytes);
            assert_eq!(policy.cap_bytes, None);
            assert_eq!(policy.extra_source, USER);
            assert_eq!(policy.source, "family default with extra");
        }
    }
    #[test]
    fn explicit_cap_accepts_sizes_and_percentages() {
        for (cap, expected) in [("20MB", 120_000_000), ("150%", 250_000_000), ("0B", 100_000_000)] {
            let policy = resolve_with_extra(None, Some("500MB"), Some(cap), 0, false, 100_000_000, 0).unwrap();
            assert_eq!(policy.bytes, expected);
            assert_eq!(policy.cap_source, USER);
        }
        assert_eq!(resolve_with_extra(None, None, Some("50%"), 0, false, 100, 0).unwrap().bytes, 150);
    }
    #[test]
    fn selectors_and_conditional_caps_resolve_per_device() {
        let inputs = (None, Some("gpu1=200%"), Some("gpu0=100MB"));
        let first = resolve_with_extra(inputs.0, inputs.1, inputs.2, 0, false, 100_000_000, 0).unwrap();
        assert_eq!(first.bytes, 200_000_000);
        assert_eq!(first.extra_source, FAMILY);
        let second = resolve_with_extra(inputs.0, inputs.1, inputs.2, 1, false, 100_000_000, 0).unwrap();
        assert_eq!(second.bytes, 300_000_000);
        assert_eq!(second.cap_bytes, None);
        assert_eq!(resolve_with_extra(inputs.0, inputs.1, inputs.2, 2, false, 100, 20).unwrap().bytes, 240);
        assert_eq!(resolve(Some("gpu0=3GiB,gpu1=2GiB"), 1, false, 100, 20).unwrap().bytes, 2 << 30);
        assert_eq!(resolve(Some("gpu0=3GiB,gpu1=2GiB"), 2, false, 100, 20).unwrap().bytes, 240);
        for rank in [0, 1, 7] {
            assert_eq!(resolve(Some("2GiB"), rank, false, 0, 0).unwrap().bytes, 2 << 30);
            assert_eq!(resolve(Some("1GiB"), rank, true, 0, 0).unwrap().bytes, 1 << 30);
        }
        assert_eq!(resolve(Some("0B"), 0, false, 100, 20).unwrap().bytes, 0);
        assert_eq!(resolve(None, 0, true, 100, 20).unwrap().bytes, 120);
    }
    #[test]
    fn user_total_is_exact_and_conflicting_extra_is_rejected() {
        let policy = resolve(Some("128MB"), 0, false, 100, 20).unwrap();
        assert_eq!(policy.bytes, 128_000_000);
        assert_eq!(policy.source, "user total");
        assert_eq!(policy.extra_bytes, 0);
        for (extra, cap, key) in [(Some("10MB"), None, "GPU_GRAPH_RESERVE_EXTRA"),
            (None, Some("100%"), "GPU_GRAPH_RESERVE_EXTRA_CAP")] {
            assert_eq!(resolve_with_extra(Some("1GB"), extra, cap, 0, false, 100, 20), Err(Error::Conflict { key }));
        }
        // Only selected user totals conflict; other devices still use family defaults.
        assert!(resolve_with_extra(Some("gpu0=1GB"), Some("500MB"), None, 1, false, 100, 20).is_ok());
        assert_eq!(resolve(None, 0, false, 0, 0).unwrap().bytes, 0);
        assert_eq!(resolve_with_extra(None, Some("10MB"), None, 0, false, 0, 0).unwrap().bytes, 10_000_000);
    }
    #[test]
    fn prewarm_keeps_pinned_first_then_a_list_prefix() {
        let pins = [false, true, false, true, false];
        let sizes = [20, 10, 30, 10, 5];
        let fit = |selected: &[usize], bases: &[u64]| selected.iter().map(|index| sizes[*index]).sum::<u64>() <= bases[0];
        assert_eq!(prewarm_selection(&pins, &[50], fit), vec![1, 3, 0]);
        assert_eq!(prewarm_selection(&pins, &[19], fit), Vec::<usize>::new());
        assert_eq!(prewarm_selection(&pins, &[0], fit), Vec::<usize>::new());
        assert_eq!(prewarm_selection(&pins, &[100], fit), vec![1, 3, 0, 2, 4]);
        let lazy = resolve_with_extra(None, Some("10MB"), None, 0, false, 0, 0).unwrap();
        assert!(lazy.bytes > 0);
        assert!(prewarm_selection(&pins, &[lazy.base_bytes], fit).is_empty());
    }
    #[test]
    fn invalid_values_are_typed_errors() {
        for text in ["gpu0=1GiB,gpu0=2GiB", "spark=512MiB", "gpu01=1MB", "gpu0=1B,broken", "gpu0=1B,gpu1=nope", "-1MB", "10%"] {
            assert!(resolve(Some(text), 0, false, 0, 0).is_err(), "{text}");
        }
        assert!(matches!(resolve(Some("gpu0=1GiB"), 0, true, 0, 0), Err(Error::SparkSelector)));
        for text in ["-1%", "NaN%", "1.2345678%", "100MB%"] {
            assert!(resolve_with_extra(None, Some(text), None, 0, false, 100, 0).is_err(), "{text}");
        }
        assert!(matches!(resolve(None, 0, false, u64::MAX, 1), Err(Error::Overflow { .. })));
        assert!(matches!(resolve_with_extra(None, Some("100%"), None, 0, false, u64::MAX, 0), Err(Error::Overflow { .. })));
        assert!(resolve_with_extra(None, None, Some("invalid"), 0, false, 100, 0).is_err());
    }

    #[test]
    fn working_set_soft_cap_uses_maximum_of_three_branches() {
        for (w1, step_growth, soft) in [(94, 10, 190), (600, 10, 720), (200, 70, 340)] {
            let policy = resolve_working_set(None, None, None, 0, WorkingSet {
                w1: w1 << 20, step_growth: step_growth << 20, capture_growth: (4 << 20) + 1,
            }).unwrap();
            assert_eq!(policy.base_bytes, soft << 20);
            assert_eq!(policy.growth_headroom, Some(10 << 20));
            assert_eq!(policy.bytes, (soft + 10) << 20);
        }
        let tiny_growth = WorkingSet { w1: 94 << 20, step_growth: 0, capture_growth: 0 };
        let policy = resolve_working_set(None, None, None, 0, tiny_growth).unwrap();
        assert_eq!(policy.bytes, 192 << 20);
        assert_eq!(policy.growth_headroom, Some(GRAPH_CHUNK));
        let overflow = WorkingSet { w1: u64::MAX, ..tiny_growth };
        assert!(matches!(resolve_working_set(None, None, None, 0, overflow), Err(Error::Overflow { .. })));
    }

    #[test]
    fn working_set_user_total_subtracts_census_headroom_clamped_to_half() {
        let measured = WorkingSet { w1: 94 << 20, step_growth: 10 << 20, capture_growth: 4 << 20 };
        for (rank, hard, soft, headroom) in [(0, 256, 248, 8), (1, 4, 2, 2), (2, 0, 0, 0), (3, 198, 190, 8)] {
            let user = resolve_working_set(Some("gpu0=256MiB,gpu1=4MiB,gpu2=0"), None, None, rank, measured).unwrap();
            assert_eq!((user.bytes, user.base_bytes, user.growth_headroom), (hard << 20, soft << 20, Some(headroom << 20)));
        }
        for (extra, cap, key) in [(Some("10MB"), None, "GPU_GRAPH_RESERVE_EXTRA"),
            (None, Some("10%"), "GPU_GRAPH_RESERVE_EXTRA_CAP")] {
            assert_eq!(resolve_working_set(None, extra, cap, 0, measured), Err(Error::WorkingSetExtra { key }));
            assert_eq!(resolve_working_set(Some("256MiB"), extra, cap, 0, measured), Err(Error::WorkingSetExtra { key }));
        }
        assert!(resolve_working_set(None, Some("gpu1=1MB"), None, 0, measured).is_ok());
    }

    #[test]
    fn v41_working_set_uses_shared_resolver_across_layouts_and_lanes() {
        const MIB: u64 = 1 << 20;
        for (ranks, rank, lanes, w1_mib, soft_mib, hard_mib) in [
            (1, 0, 1, 1_064, 1_278, 1_286),
            (1, 0, 2, 2_048, 2_458, 2_466),
            (2, 0, 1, 604, 726, 734),
            (2, 0, 2, 1_196, 1_436, 1_444),
            (2, 1, 1, 608, 730, 738),
            (2, 1, 2, 1_202, 1_444, 1_452),
        ] {
            let measured = v41_working_set(ranks, rank, lanes, 64, false).unwrap();
            assert_eq!(measured.w1, w1_mib * MIB, "ranks={ranks} rank={rank} lanes={lanes}");
            let policy = resolve_working_set(None, None, None, rank, measured).unwrap();
            assert_eq!(policy.base_bytes, soft_mib * MIB);
            assert_eq!(policy.growth_headroom, Some(8 * MIB));
            assert_eq!(policy.bytes, hard_mib * MIB);
        }
        for buckets in [false, true] {
            assert!(v41_working_set(3, 0, 1, 64, buckets).is_none());
        }
    }
    #[test]
    fn v41_wide_rows_cover_no_churn_census_and_scale_only_lane_bytes() {
        const MIB: u64 = 1 << 20;
        for (ranks, rank, shared, w128) in [(1, 0, 80, 3286), (2, 0, 12, 1348), (2, 1, 14, 1356)] {
            let base = v41_working_set(ranks, rank, 1, 64, false).unwrap();
            let wide = v41_working_set(ranks, rank, 1, 128, false).unwrap();
            let two = v41_working_set(ranks, rank, 2, 128, false).unwrap();
            assert_eq!(wide.w1, w128 * MIB);
            assert_eq!(two.w1, 2 * wide.w1 - shared * MIB);
            assert_eq!(two.step_growth, 2 * wide.step_growth);
            assert!(wide.step_growth > base.step_growth);
            assert_eq!(wide.capture_growth, base.capture_growth);
            assert!(v41_working_set(ranks, rank, 1, 256, false).unwrap().w1 > wide.w1);
            let resolved = resolve_working_set(None, None, None, rank, wide).unwrap();
            assert!(resolved.base_bytes > wide.w1);
            let override_ = resolve_working_set(Some("6GiB"), None, None, rank, wide).unwrap();
            assert_eq!(override_.bytes, 6 << 30);
        }
    }


    /// Bucketed launches charge the Dec 7 census (#398 job 7145): the 1x
    /// one-lane 128-row and 2x two-lane 64-row high-waters are the `W1` the
    /// shared resolver starts from, and its hard cap covers them.
    #[test]
    fn v41_bucketed_working_set_is_the_census_high_water() {
        const MIB: u64 = 1 << 20;
        for (ranks, rank, lanes, rows, high_water, soft_mib, hard_mib) in [
            (1, 0, 1u8, 128u32, 1_150u64, 1_380u64, 1_388u64),
            (2, 0, 2, 64, 562, 676, 684),
            (2, 1, 2, 64, 572, 688, 696),
        ] {
            let on = v41_working_set(ranks, rank, lanes, rows, true).unwrap();
            assert_eq!(on.w1, high_water * MIB, "{ranks}x rank {rank}");
            let policy = resolve_working_set(None, None, None, rank, on).unwrap();
            assert_eq!((policy.base_bytes, policy.bytes), (soft_mib * MIB, hard_mib * MIB), "{ranks}x rank {rank}");
            assert!(policy.bytes >= high_water * MIB);
        }
    }

    /// Off (and `auto` falling back) keeps the exact-row figures; on never
    /// charges more than exact rows, and keeps them where no bucketed band
    /// was measured (the 1x 64-row lane, the 2x 128-row total, above 128 rows).
    #[test]
    fn v41_bucketed_charges_stay_within_exact_rows_and_keep_unmeasured_points() {
        for (ranks, rank) in [(1, 0), (2, 0), (2, 1)] {
            for lanes in [1u8, 2] {
                for rows in [1u32, 16, 64, 65, 96, 127, 128, 129, 160, 192, 256] {
                    let on = v41_working_set(ranks, rank, lanes, rows, true).unwrap();
                    let off = v41_working_set(ranks, rank, lanes, rows, false).unwrap();
                    let charge = |measured| resolve_working_set(None, None, None, rank, measured).unwrap().bytes;
                    assert!(on.w1 <= off.w1 && charge(on) <= charge(off), "{ranks}x/{rank} lanes={lanes} rows={rows}");
                    assert_eq!(on.capture_growth, off.capture_growth);
                    if rows > 128 { assert_eq!(on, off, "{ranks}x/{rank} rows={rows}"); }
                }
            }
        }
        assert_eq!(v41_working_set(1, 0, 1, 64, true), v41_working_set(1, 0, 1, 64, false));
        for rank in 0..2 {
            assert_eq!(v41_working_set(2, rank, 1, 128, true).unwrap().w1, v41_working_set(2, rank, 1, 128, false).unwrap().w1);
            assert!(v41_working_set(2, rank, 2, 64, true).unwrap().w1 < v41_working_set(2, rank, 2, 64, false).unwrap().w1);
        }
        assert!(v41_working_set(1, 0, 1, 128, true).unwrap().w1 < v41_working_set(1, 0, 1, 128, false).unwrap().w1);
    }

    #[test]
    fn v41_current_charges_the_planned_bucket_mode() {
        use crate::serving_capacity::decode_graph_buckets::BucketsMode;
        for mode in [BucketsMode::Off, BucketsMode::Auto, BucketsMode::On] {
            for decode_graphs in [false, true] {
                for rows in [1u32, 64, 128, 160, 161, 256] {
                    let fits = decode_graphs && rows <= V41_BUCKET_MAX_ROWS;
                    let Ok(buckets) = v41_buckets(mode, decode_graphs, rows) else {
                        assert!(mode == BucketsMode::On && !fits, "{mode:?} graphs={decode_graphs} rows={rows}");
                        continue;
                    };
                    assert_eq!(buckets, mode != BucketsMode::Off && fits);
                    for (ranks, rank) in [(1, 0), (2, 0), (2, 1)] {
                        let policy = v41_current(ranks, rank, 2, rows, decode_graphs, buckets).unwrap();
                        let expected = if decode_graphs {
                            resolve_working_set(None, None, None, rank,
                                v41_working_set(ranks, rank, 2, rows, buckets).unwrap()).unwrap()
                        } else { disabled(rank) };
                        assert_eq!(policy, expected, "{mode:?} graphs={decode_graphs} rows={rows} {ranks}x/{rank}");
                    }
                }
            }
        }
    }

    #[test]
    fn glm_buckets_resolves_mode_and_refuses_ineligible_on() {
        use crate::placement::AttentionPlacement;
        use crate::serving_capacity::decode_graph_buckets::BucketsMode;
        for mode in [BucketsMode::Off, BucketsMode::Auto, BucketsMode::On] {
            for decode_graphs in [false, true] {
                for decode_rows in [0u32, 1, 64, 65, 128, 129] {
                    for attention in [AttentionPlacement::Heads, AttentionPlacement::Context, AttentionPlacement::Layers] {
                        for exlr8_native in [false, true] {
                            for static_w8a8_mlp in [false, true] {
                                let eligibility = GlmBucketEligibility {
                                    decode_graphs,
                                    decode_rows,
                                    attention,
                                    exlr8_native,
                                    static_w8a8_mlp,
                                };
                                let eligible = decode_graphs
                                    && (1..=GLM_BUCKET_MAX_ROWS).contains(&decode_rows)
                                    && attention != AttentionPlacement::Layers
                                    && !exlr8_native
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
            exlr8_native: true,
            ..GlmBucketEligibility::rank_local(true, 64)
        }).unwrap_err().contains("EXLR8 native"));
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
