//! Qwen 3.8 Flash Next's exact-row decode graph geometry and working-set
//! reserve: every decode and verify step captures lazily on first use at its
//! exact live row count (`1..=QWEN_DECODE_ROWS`) on `qwen4.segment` (`Scope::Local`),
//! with empty startup prewarm and the shared default donor rule.
use serde::{Deserialize, Serialize};

/// Rows of the decode-shaped programs (`_m64`).
pub const QWEN_DECODE_ROWS: usize = 64;
/// Narrowest decode page-table stride, in 64-row KV pages (4,096 tokens):
/// short sequences up to 4,096 tokens share one table stride instead of
/// recapturing full-attention graphs as sequences cross 256/512/1024/2048 tokens.
pub const QWEN_MIN_PAGE_STRIDE: usize = 64;
/// Tokens per allocation unit (four 64-row record pages) and pages per unit.
pub const QWEN_UNIT_ROWS: usize = 256;
pub const QWEN_UNIT_PAGES: usize = 4;
/// Measured driver bytes of one graph executable, rounded up: the 1-RTX min
/// config (`qwen38-exl3-min`, EXL3 K4.25 PLE FP8, MTP depth 3) captured 33,418
/// executables for 5,102,370,816 B on SM120 PRO (152,683.31 B each). The device
/// cache replaces this initial bootstrap estimate with observed topology growth.
pub const QWEN_GRAPH_BYTES_PER_GRAPH: u64 = 152_684;
/// Measured SM120 per-executable driver bytes for `qwen4_moe` (`qwen4_moe.segment`,
/// 40 layers / 41 segments, BF16 core + W8A8 FP8 experts), rounded up: the 1-RTX
/// physical census (`qwen324-census-run1`, SM120 RTX PRO 6000, `5457bca534`)
/// captured 588 executables for 88,080,384 B (`149,796.57 B` each). The device
/// cache replaces this initial bootstrap estimate with observed topology growth.
/// Kept separate from FlashNext's `QWEN_GRAPH_BYTES_PER_GRAPH` so calibrated
/// values do not alias.
pub const QWEN4_MOE_GRAPH_BYTES_PER_GRAPH: u64 = 149_797;

/// #313 isolated Single0Spark live census (jobs 6956/6958, SM120, original FP8 checkpoint).
/// The 240 extended live executables used 33,554,432 B. Their measured class replaces
/// this initial per-executable charge after a positive physical sample.
pub const QWEN4_MOE_LIVE_BYTES_PER_GRAPH: u64 = 139_811;

/// W1Full (140 keys), maximum complete-step growth and largest isolated capture across
/// W1 and extended (240 keys). The shared decimal 100 MB slack yields 114 MiB soft,
/// 8 MiB growth headroom and 122 MiB hard.
const MOE_LIVE_SINGLE_WORKING_SET: cuteafd_loader_placement::placement::graph_reserve::WorkingSet =
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 18_874_368, step_growth: 8_388_608, capture_growth: 4_194_304,
    };

/// The resolved capture shape: how many devices own layers, and whether Sparks
/// are attached. Routed experts run outside `qwen4.segment` replay, so 0-Spark
/// and Spark layouts share the same rank-local segment topology per owner count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QwenGraphShapeKey {
    #[serde(rename = "single_0spark")] Single0Spark,
    #[serde(rename = "single_sparks")] SingleSparks,
    #[serde(rename = "dual_0spark")] Dual0Spark,
    #[serde(rename = "dual_sparks")] DualSparks,
}

impl QwenGraphShapeKey {
    pub fn resolve(owners: usize, sparks: bool) -> Self {
        match (owners > 1, sparks) {
            (false, false) => Self::Single0Spark,
            (false, true) => Self::SingleSparks,
            (true, false) => Self::Dual0Spark,
            (true, true) => Self::DualSparks,
        }
    }
    /// Layer-owning devices this shape captures on.
    pub fn owners(self) -> usize { if self.is_dual() { 2 } else { 1 } }
    pub fn sparks(self) -> bool { matches!(self, Self::SingleSparks | Self::DualSparks) }
    fn is_dual(self) -> bool { matches!(self, Self::Dual0Spark | Self::DualSparks) }
}

/// Exact-row C1 working-set census inputs per rank (bytes), fed directly into
/// `graph_reserve::resolve_working_set`:
/// - `soft = ceil_2MiB(W1 + max(20% * W1, 100 MB, 2 * step_growth))`
/// - `growth_headroom = ceil_2MiB(max(2 * capture_growth, 2 MiB))`
/// - `hard = soft + growth_headroom`, `spanning = 0` (`qwen4.segment` is `Scope::Local`).
///
/// Calibrated from the donor-off census (`GPU_GRAPH_RESERVE=4GiB`, pressure-only
/// donors, `baseline + spec_lossless_set + 32K context_load + C1..C16`):
/// - `qwen38-exl3-min` (1 RTX, 49 segments):
///   * Full live shape set high-water: 392.00 MiB (411,041,792 B; 2,756 execs, 46,128 nodes).
///   * W1 (`rows <= 4`, short + long): 30.08 MiB (31,544,571 B; 208 execs, 3,540 nodes);
///     max single-step growth: 6.96 MiB (7,298,024 B; 819 nodes / 49 segs);
///     largest single capture: 4.00 MiB (4,194,304 B).
///   * Resolved: `soft = 126 MiB`, `growth_headroom = 8 MiB`, `hard = 134 MiB`.
/// - `qwen38-exl3-2rtx` (2 RTX; rank 0 = 25 segments, rank 1 = 24 segments):
///   * Full live shape set high-water: 206.00 / 198.00 MiB (216,006,656 / 207,618,048 B;
///     1,456 / 1,398 execs, 24,260 / 23,448 nodes).
///   * W1 (`rows <= 4`, short + long): 15.25 / 14.69 MiB (15,991,260 / 15,406,662 B;
///     106 / 102 execs, 1,796 / 1,740 nodes);
///     max single-step growth: 3.53 / 3.39 MiB (3,703,989 / 3,559,471 B; 416 / 402 nodes);
///     largest single capture: 2.00 / 4.00 MiB (2,097,152 / 4,194,304 B).
///   * Resolved: `soft = 112 / 112 MiB`, `growth_headroom = 4 / 8 MiB`, `hard = 116 / 120 MiB`.
const SINGLE_WORKING_SET: cuteafd_loader_placement::placement::graph_reserve::WorkingSet =
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 31_544_571,
        step_growth: 7_298_024,
        capture_growth: 4 << 20,
    };
const DUAL_WORKING_SET: [cuteafd_loader_placement::placement::graph_reserve::WorkingSet; 2] = [
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 15_991_260,
        step_growth: 3_703_989,
        capture_growth: 2 << 20,
    },
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 15_406_662,
        step_growth: 3_559_471,
        capture_growth: 4 << 20,
    },
];

/// The head split's working set, calculated until its own census: 98 graphs per GPU and row shape
/// against the layer split's 25 and 24, each shape's bytes scaled by that count.
pub fn qwen_heads_working_set(rank: usize) -> Option<cuteafd_loader_placement::placement::graph_reserve::WorkingSet> {
    let (measured, graphs) = (*DUAL_WORKING_SET.get(rank)?, [25, 24][rank]);
    let scale = |bytes: u64| (bytes * 98).div_ceil(graphs);
    Some(cuteafd_loader_placement::placement::graph_reserve::WorkingSet { w1: scale(measured.w1),
        step_growth: scale(measured.step_growth), capture_growth: 4 << 20 })
}

pub fn qwen_heads_resolve_reserve(rank: usize) -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, String> {
    let calculated = qwen_heads_working_set(rank).ok_or_else(|| format!("Qwen head split graph reserve has no rank {rank}"))?;
    cuteafd_loader_placement::placement::graph_reserve::current_working_set(rank, calculated).map_err(|error| error.to_string())
}

/// Measured exact-row C1 working-set census inputs of `rank` on `key`.
pub fn qwen_working_set(key: QwenGraphShapeKey, rank: usize)
    -> Option<cuteafd_loader_placement::placement::graph_reserve::WorkingSet> {
    if rank >= key.owners() { return None; }
    if key.is_dual() { Some(DUAL_WORKING_SET[rank]) } else { Some(SINGLE_WORKING_SET) }
}

/// Resolve Qwen4's per-rank reserve through the shared `graph_reserve::current_working_set`.
pub fn qwen_resolve_reserve(key: QwenGraphShapeKey, rank: usize)
    -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, String> {
    let measured = qwen_working_set(key, rank)
        .ok_or_else(|| format!("Qwen {key:?} graph reserve has no rank {rank}"))?;
    cuteafd_loader_placement::placement::graph_reserve::current_working_set(rank, measured)
        .map_err(|error| error.to_string())
}

/// Solved contiguous whole-layer cut (`rtx0` owns layers `0..12` = 13 segments,
/// `rtx1` owns layers `12..40` = 28 segments) physically measured in
/// `qwen324-dual-census-run1` (job `#6820`).
pub const QWEN4_MOE_DUAL_0SPARK_MEASURED_CUT: usize = 12;

/// Solved contiguous whole-layer cut (`rtx0` owns layers `0..12` = 13 segments,
/// `rtx1` owns layers `12..40` = 28 segments) physically measured in
/// `qwen324-sparks-census-run1` (job `#6862`).
pub const QWEN4_MOE_DUAL_SPARKS_MEASURED_CUT: usize = 12;

/// Measured SM120 exact-row C1 working-set census inputs for `qwen4_moe`
/// (`qwen4_moe.segment`, `Scope::Local`, 40 layers / 41 segments, BF16 core +
/// W8A8 FP8 experts, empty startup prewarm and empty pins, lazy capture under
/// the shared default donor rule).
///
/// Calibrated from bounded physical SM120 RTX PRO 6000 Blackwell censuses:
/// - `Single0Spark` rank 0 (`qwen324-census-run1`, `5457bca534`, `gpu0`, `3/3`
///   runs bit-identical, `0 B` closure discrepancy, `<= 4 GiB` trial cap):
///   * `W1Base` (`rows 1..=4`, `ps=64`, 204 execs, 3,540 nodes): 26.00 MiB (27,262,976 B).
///   * `W1Full` (`W1Base + W1QsaStrides`, `ps=64,128`, 284 execs, 5,100 nodes):
///     38.00 MiB (39,845,888 B).
///   * Run 3 extended high-water (`rows 1..=8` + strides + verify 2,4; 588 execs,
///     10,394 nodes): 84.00 MiB (88,080,384 B; 50 MiB below soft cap).
///   * Max complete-step growth: 8.00 MiB (8,388,608 B); largest isolated single
///     capture across 872 captures: 2.00 MiB (2,097,152 B).
///   * Resolved: `soft = 134 MiB` (140,509,184 B), `growth_headroom = 4 MiB`
///     (4,194,304 B), `hard = 138 MiB` (144,703,488 B).
/// - `Dual0Spark` ranks 0 & 1 (`qwen324-dual-census-run1`, job `#6820`, `922215d450`,
///   `gpu0+gpu1`, solved whole-layer split `12/28` layers -> `13/28` segments, `3/3`
///   runs bit-identical, `0 B` closure discrepancy, byte-identical isolated vs
///   unisolated, `<= 4 GiB/rank` trial cap):
///   * Rank 0 (`13` segments): `W1Full` (`88` execs) = 8.00 MiB (8,388,608 B),
///     max complete-step growth = 4.00 MiB (4,194,304 B), largest isolated single
///     capture = 2.00 MiB (2,097,152 B), Run 3 ext (`182` execs) = 24.00 MiB
///     (25,165,824 B; 80 MiB below soft cap).
///     Resolved: `soft = 104 MiB` (109,051,904 B), `growth_headroom = 4 MiB`
///     (4,194,304 B), `hard = 108 MiB` (113,246,208 B).
///   * Rank 1 (`28` segments): `W1Full` (`196` execs) = 26.00 MiB (27,262,976 B),
///     max complete-step growth = 8.00 MiB (8,388,608 B; W1 step = 4.00 MiB),
///     largest isolated single capture = 4.00 MiB (4,194,304 B; W1 = 2.00 MiB),
///     Run 3 ext (`406` execs) = 56.00 MiB (58,720,256 B; 66 MiB below soft cap).
///     Resolved: `soft = 122 MiB` (127,926,272 B), `growth_headroom = 8 MiB`
///     (8,388,608 B), `hard = 130 MiB` (136,314,880 B).
/// - `SingleSparks` rank 0 (`qwen324-sparks-census-run1`, job `#6862`, `1901ce4ac4`,
///   `gpu0 + 6 GB10 Sparks`, `0` local / `40` remote Spark experts, `41` segments,
///   `6/6` runs bit-identical, `36/36` Sparks ready, `0 B` closure discrepancy,
///   byte-identical isolated vs unisolated, `<= 2 GiB/rank` trial cap):
///   * `W1Base` (`204` execs): 26.00 MiB (27,262,976 B); `W1Full` (`284` execs,
///     `5,100` nodes): 38.00 MiB (39,845,888 B).
///   * Max complete-step growth: 8.00 MiB (8,388,608 B); largest isolated single
///     capture: 2.00 MiB (2,097,152 B); Run 3 ext (`588` execs, `10,394` nodes):
///     84.00 MiB (88,080,384 B; 50 MiB below soft cap).
///   * Resolved: `soft = 134 MiB` (140,509,184 B), `growth_headroom = 4 MiB`
///     (4,194,304 B), `hard = 138 MiB` (144,703,488 B).
/// - `DualSparks` ranks 0 & 1 (`qwen324-sparks-census-run1`, job `#6862`,
///   `1901ce4ac4`, `gpu0+gpu1 + 6 GB10 Sparks`, `0` local / `40` remote Spark
///   experts, solved whole-layer split `12/28` layers -> `13/28` segments,
///   `6/6` runs bit-identical, `36/36` Sparks ready, `0 B` closure discrepancy,
///   byte-identical isolated vs unisolated, `<= 2 GiB/rank` trial cap):
///   * Rank 0 (`13` segments): `W1Full` (`88` execs, `1,568` nodes) = 10.00 MiB
///     (10,485,760 B, `+2 MiB` vs `Dual0Spark`), ext max complete-step growth =
///     6.00 MiB (6,291,456 B; W1 step = 4.00 MiB), ext largest isolated single
///     capture = 4.00 MiB (4,194,304 B; W1 = 2.00 MiB), Run 3 ext (`182` execs,
///     `3,204` nodes) = 26.00 MiB (27,262,976 B; 80 MiB below soft cap).
///     Resolved: `soft = 106 MiB` (111,149,056 B), `growth_headroom = 8 MiB`
///     (8,388,608 B), `hard = 114 MiB` (119,537,664 B).
///   * Rank 1 (`28` segments): `W1Full` (`196` execs, `3,528` nodes) = 26.00 MiB
///     (27,262,976 B), ext max complete-step growth = 8.00 MiB (8,388,608 B;
///     W1 step = 6.00 MiB), ext largest isolated single capture = 4.00 MiB
///     (4,194,304 B; W1 = 2.00 MiB), Run 3 ext (`406` execs, `7,182` nodes) =
///     56.00 MiB (58,720,256 B; 66 MiB below soft cap).
///     Resolved: `soft = 122 MiB` (127,926,272 B), `growth_headroom = 8 MiB`
///     (8,388,608 B), `hard = 130 MiB` (136,314,880 B).
const MOE_SINGLE_WORKING_SET: cuteafd_loader_placement::placement::graph_reserve::WorkingSet =
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 39_845_888,
        step_growth: 8_388_608,
        capture_growth: 2_097_152,
    };
const MOE_DUAL_MEASURED_CUT_12: [cuteafd_loader_placement::placement::graph_reserve::WorkingSet; 2] = [
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 8_388_608,
        step_growth: 4_194_304,
        capture_growth: 2_097_152,
    },
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 27_262_976,
        step_growth: 8_388_608,
        capture_growth: 4_194_304,
    },
];
const MOE_SINGLE_SPARKS_WORKING_SET: cuteafd_loader_placement::placement::graph_reserve::WorkingSet =
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 39_845_888,
        step_growth: 8_388_608,
        capture_growth: 2_097_152,
    };
const MOE_DUAL_SPARKS_MEASURED_CUT_12: [cuteafd_loader_placement::placement::graph_reserve::WorkingSet; 2] = [
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 10_485_760,
        step_growth: 6_291_456,
        capture_growth: 4_194_304,
    },
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 27_262_976,
        step_growth: 8_388_608,
        capture_growth: 4_194_304,
    },
];
/// Conservative cross-census SM120 upper bound for any `Dual0Spark` or
/// `DualSparks` contiguous cut other than the physically measured `12/28` split
/// (or when the solved cut is unknown). Every rank in any 2-RTX cut `1..=39`
/// owns strictly fewer than the 40 layers (41 segments) measured in
/// `MOE_SINGLE_WORKING_SET` and `MOE_SINGLE_SPARKS_WORKING_SET` (`W1Full =
/// 38 MiB`), while `step_growth` (8 MiB) and `capture_growth` (4 MiB) take the
/// component-wise max across all four physical SM120 censuses (`Single0Spark`,
/// `Dual0Spark`, `SingleSparks`, `DualSparks`), so every field is `>=` every
/// measured entry -> `soft = 134 MiB`, `headroom = 8 MiB`, `hard = 142 MiB`.
const MOE_DUAL_ANY_CUT_WORKING_SET: cuteafd_loader_placement::placement::graph_reserve::WorkingSet =
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 39_845_888,
        step_growth: 8_388_608,
        capture_growth: 4_194_304,
    };

/// Cut-aware measured exact-row C1 working-set census lookup for `qwen4_moe`
/// (40 layers / 41 segments, BF16 core + W8A8 experts).
/// - `(Single0Spark, 0)` returns `MOE_SINGLE_WORKING_SET` (`qwen324-census-run1`).
/// - `(SingleSparks, 0)` returns `MOE_SINGLE_SPARKS_WORKING_SET` (`#6862`).
/// - `(Dual0Spark, 0 | 1)` returns the exact per-rank `#6820` measurements
///   (`MOE_DUAL_MEASURED_CUT_12`) ONLY when `dual_cut == Some(12)` (`12/28`
///   split); any other contiguous solver cut (`1..=39`, or `None`) returns the
///   cut-safe cross-census upper bound `MOE_DUAL_ANY_CUT_WORKING_SET`
///   (`134/8/142 MiB`) so an asymmetric split can never inherit the 13-segment
///   rank-0 reserve on a heavier rank.
/// - `(DualSparks, 0 | 1)` returns the exact per-rank `#6862` measurements
///   (`MOE_DUAL_SPARKS_MEASURED_CUT_12`) ONLY when `dual_cut == Some(12)`
///   (`12/28` split); any other contiguous solver cut (`1..=39`, or `None`)
///   returns `MOE_DUAL_ANY_CUT_WORKING_SET` (`134/8/142 MiB`).
/// - Out-of-range coordinator ranks (`Single*` rank `>= 1`, `Dual*` rank `>= 2`)
///   always return `None` (fail-closed). Never aliases FlashNext.
pub fn qwen4_moe_working_set_for_cut(
    key: QwenGraphShapeKey,
    rank: usize,
    dual_cut: Option<usize>,
) -> Option<cuteafd_loader_placement::placement::graph_reserve::WorkingSet> {
    match (key, rank) {
        (QwenGraphShapeKey::Single0Spark, 0) => Some(MOE_SINGLE_WORKING_SET),
        (QwenGraphShapeKey::SingleSparks, 0) => Some(MOE_SINGLE_SPARKS_WORKING_SET),
        (QwenGraphShapeKey::Dual0Spark, 0 | 1) => Some(
            if dual_cut == Some(QWEN4_MOE_DUAL_0SPARK_MEASURED_CUT) {
                MOE_DUAL_MEASURED_CUT_12[rank]
            } else {
                MOE_DUAL_ANY_CUT_WORKING_SET
            },
        ),
        (QwenGraphShapeKey::DualSparks, 0 | 1) => Some(
            if dual_cut == Some(QWEN4_MOE_DUAL_SPARKS_MEASURED_CUT) {
                MOE_DUAL_SPARKS_MEASURED_CUT_12[rank]
            } else {
                MOE_DUAL_ANY_CUT_WORKING_SET
            },
        ),
        _ => None,
    }
}

/// Cut-unaware working-set lookup for `qwen4_moe`. Delegates to
/// `qwen4_moe_working_set_for_cut(key, rank, None)`, returning the cut-safe
/// upper bound (`134/8/142 MiB`) for `Dual0Spark` and `DualSparks` when the
/// solved layer cut is not supplied.
pub fn qwen4_moe_working_set(key: QwenGraphShapeKey, rank: usize)
    -> Option<cuteafd_loader_placement::placement::graph_reserve::WorkingSet> {
    qwen4_moe_working_set_for_cut(key, rank, None)
}

/// Hard upper bound (4 GiB) on explicit golden-only graph-census trial caps.
/// This ceiling bounds a diagnostic trial run only; it is never a measured `W1`
/// working set or a production serving admission proof.
pub const QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX: u64 = 4 << 30;

/// Cut-aware fail-closed working-set resolver for `qwen4_moe`. Calibrated
/// shapes (`Single0Spark` and `SingleSparks` rank 0; `Dual0Spark` and
/// `DualSparks` ranks 0..=1) resolve through
/// `graph_reserve::current_working_set`; invalid coordinator ranks fail closed
/// with `GraphCensusError::Uncalibrated`, which `QwenMoe` maps to a typed
/// `Refusal::Unqualified`.
pub fn qwen4_moe_resolve_reserve_for_cut(
    key: QwenGraphShapeKey,
    rank: usize,
    dual_cut: Option<usize>,
) -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, GraphCensusError> {
    let measured = qwen4_moe_working_set_for_cut(key, rank, dual_cut)
        .ok_or(GraphCensusError::Uncalibrated { key, rank })?;
    cuteafd_loader_placement::placement::graph_reserve::current_working_set(rank, measured)
        .map_err(|error| GraphCensusError::Reserve { key, rank, detail: error.to_string() })
}

pub fn qwen4_moe_live_resolve_reserve(key: QwenGraphShapeKey, rank: usize)
    -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, GraphCensusError> {
    // #44554, SM120, all 770 live keys including DFlash2 verify and both page strides.
    // Peak 106 MiB. DeviceCache settles a whole serving cycle together (#44886: 8 MiB),
    // so size growth from the largest complete step, not the 2 MiB isolated capture.
    let measured = match (key, rank) {
        (QwenGraphShapeKey::Single0Spark, 0) => MOE_LIVE_SINGLE_WORKING_SET,
        (QwenGraphShapeKey::SingleSparks, 0) => cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
            w1: 18 << 20, step_growth: 10 << 20, capture_growth: 10 << 20,
        },
        _ => return Err(GraphCensusError::Uncalibrated { key, rank }),
    };
    cuteafd_loader_placement::placement::graph_reserve::current_working_set(rank, measured)
        .map_err(|error| GraphCensusError::Reserve { key, rank, detail: error.to_string() })
}

/// Rank 0 W1, maximum complete-step growth and isolated-capture growth from
/// #11210 (exact) and #11214 (live).
/// The planner must bind the measured checkpoint, program selection and shape first.
pub fn qwen4_moe_b15_working_set(live: bool) -> cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
    use cuteafd_loader_placement::placement::graph_reserve::WorkingSet;
    let (w1, capture) = if live { (18, 4) } else { (74, 8) };
    WorkingSet { w1: w1 << 20, step_growth: 8 << 20, capture_growth: capture << 20 }
}

pub fn qwen4_moe_b15_resolve_reserve(key: QwenGraphShapeKey, rank: usize, live: bool)
    -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, GraphCensusError> {
    if key != QwenGraphShapeKey::Single0Spark || rank != 0 {
        return Err(GraphCensusError::Uncalibrated { key, rank });
    }
    cuteafd_loader_placement::placement::graph_reserve::current_working_set(rank, qwen4_moe_b15_working_set(live))
        .map_err(|error| GraphCensusError::Reserve { key, rank, detail: error.to_string() })
}

/// Measured SM120 `qwen4_moe` `ATTENTION_PLACEMENT=heads` exact-row driver bytes per graph
/// executable (`#42286`, `248 MiB / 2,035 execs` on rank 0 and `242 MiB / 1,990 execs` on
/// rank 1, rounded up).
pub const QWEN4_MOE_HEADS_EXACT_BYTES_PER_GRAPH: [u64; 2] = [
    (248u64 << 20).div_ceil(2_035),
    (242u64 << 20).div_ceil(1_990),
];

/// Measured SM120 `qwen4_moe` `ATTENTION_PLACEMENT=heads` bucketed (`DECODE_GRAPH_BUCKETS=on`)
/// driver bytes per graph executable (`#43051` `a3_bon_1g`, `GPU_GRAPH_RESERVE=1GiB`,
/// `C=16 ~32K` DFlash2+history, `0` evictions / `0` donor rekeys / `0` repeated keys:
/// `136 MiB / 1,119` unique keys on rank 0 and `138 MiB / 1,110` unique keys on rank 1,
/// rounded up -> `127,441 / 130,364 B/key`).
pub const QWEN4_MOE_HEADS_LIVE_BYTES_PER_GRAPH: [u64; 2] = [
    (136u64 << 20).div_ceil(1_119),
    (138u64 << 20).div_ceil(1_110),
];

/// Upper bounds of the live SM120 2x RTX `ATTENTION_PLACEMENT=heads` exact-row census
/// (`#42286` / `#42351`): concurrencies `C <= 16` and contexts up to `4,096` tokens
/// (`page_stride = QWEN_MIN_PAGE_STRIDE = 64`). Above either bound, exact-row reserves scale
/// from exact `GraphKey::heads` geometry and emit `[UNQUALIFIED_WORK]`.
pub const QWEN4_MOE_HEADS_EXACT_MEASURED_MAX_SEQUENCES: usize = 16;
pub const QWEN4_MOE_HEADS_EXACT_MEASURED_MAX_CONTEXT: u64 = 4_096;

/// Upper bounds of the live SM120 2x RTX `ATTENTION_PLACEMENT=heads` bucketed census
/// (`#43051`, `a3_bon_1g` / `a5_bon_plain`): concurrencies `C <= 16` and contexts up to
/// `32,768` tokens. Above either bound, bucketed reserves scale from bucketed
/// `GraphKey::heads` geometry and emit `[UNQUALIFIED_WORK]`.
pub const QWEN4_MOE_HEADS_LIVE_MEASURED_MAX_SEQUENCES: usize = 16;
pub const QWEN4_MOE_HEADS_LIVE_MEASURED_MAX_CONTEXT: u64 = 32_768;

/// Qwen4-35B-A3B-FP8 head-split layer geometry reflected in `GraphKey::heads`:
/// 40 layers (30 GDN + 10 full attention), PLE at layer 1, head after layer 40,
/// and dense-attention threshold `2,051` tokens (`Qwen4Config::dense_context()`).
const QWEN4_MOE_GDN_LAYERS: usize = 30;
const QWEN4_MOE_FULL_LAYERS: usize = 10;
const QWEN4_MOE_TOTAL_LAYERS: usize = QWEN4_MOE_GDN_LAYERS + QWEN4_MOE_FULL_LAYERS;
const QWEN4_MOE_DENSE_CONTEXT_TOKENS: u64 = 2_051;
const QWEN4_MOE_PAGE_ROWS: u64 = 64;
/// Short-context floor in [`decode_allocation_units`]: allocations for steps with
/// `live_tokens <= 131_072` are capped at `131_072 / 64 = 2,048` record pages.
const QWEN_DECODE_ALLOCATION_FLOOR_TOKENS: u64 = 131_072;

/// Planned concurrency, drafting, context, and KV-reservation bounds used to size
/// Qwen4 MoE `ATTENTION_PLACEMENT=heads` exact-row decode-graph working sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4MoeHeadsGraphInputs {
    /// Planned concurrent decode sequences (`Shape::sequences` / `--max-sequences`).
    pub sequences: usize,
    /// Decode/verify row capacity (`Shape::decode_rows`, currently `64`).
    pub decode_rows: usize,
    /// Whether speculative verify graphs (`spec = true`, DFlash2 or native MTP) are enabled.
    pub drafts: bool,
    /// Effective maximum served context length in tokens (`Context::served(pool.ceiling())`),
    /// determining how many power-of-two full-attention page-stride rungs (`64, 128, ...`)
    /// are reachable above `QWEN_MIN_PAGE_STRIDE` (`4,096` tokens).
    pub max_context_tokens: u64,
    /// KV decode reservation chunk in tokens (`KV_DECODE_RESERVE_CHUNK` /
    /// `--kv-decode-reserve-chunk`, default `DEFAULT_KV_DECODE_RESERVE_CHUNK = 16_384`),
    /// determining how many short-context (`live_tokens <= 2,051`) power-of-two
    /// `page_stride` rungs (`64, 128, 256, 512, ...`) a short request can reach when
    /// `max_tokens` is unset or large.
    pub decode_reserve_chunk: u64,
}

impl Qwen4MoeHeadsGraphInputs {
    /// Representative `#42286`/`#42351` measured baseline (`C=8`, `64` decode rows, drafting on,
    /// contexts up to `4,096` tokens, default `16,384`-token reservation chunk -> exact
    /// `MOE_HEADS_EXACT_WORKING_SET`, `372 / 362 MiB`).
    pub const MEASURED_BASELINE: Self = Self {
        sequences: 8,
        decode_rows: QWEN_DECODE_ROWS,
        drafts: true,
        max_context_tokens: QWEN4_MOE_HEADS_EXACT_MEASURED_MAX_CONTEXT,
        decode_reserve_chunk: cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64,
    };
}

/// Mirror of `shared::qwen::scheduler::exact_row_shape` (verified by cross-crate parity test
/// against `GraphKey::heads` in `cuteafd-family-qwen4`): rows `1..=8` verbatim, multiples of
/// `4` above `8`, never below `anchors`.
const fn heads_exact_row_shape(rows: usize, anchors: usize) -> usize {
    if rows <= 8 {
        rows
    } else {
        let rounded = (rows / 4) * 4;
        let with_anchors = if rounded >= anchors { rounded } else { anchors };
        if with_anchors >= 8 { with_anchors } else { 8 }
    }
}

/// Number of distinct short-context (`live_tokens <= 2,051`, `long = false`) full-attention
/// `page_stride` rungs reachable under `KvReserve` (`KV_DECODE_RESERVE_CHUNK` tokens per
/// admission/top-up chunk, `decode_rows` verify-step headroom, and `max_context_tokens`
/// effective context limit) and [`decode_allocation_units`]:
/// - Default `KV_DECODE_RESERVE_CHUNK = 16,384`: `1` (`64`) at `<= 4,096` tokens,
///   `2` (`64, 128`) at `4,097..=8,192`, `3` (`64, 128, 256`) at `8,193..=16,384`, and
///   `4` (`64, 128, 256, 512`) from `16,385` onward (including `32K` and `1M`).
/// - Custom `KV_DECODE_RESERVE_CHUNK` shifts the short-stride ceiling directly (including
///   `KvReserve::target_rows`'s half-chunk tail absorption `lifetime - target < chunk / 2`),
///   capped at `131,072` tokens (`2,048` pages -> `6` rungs) by [`decode_allocation_units`].
/// - For `decode_rows <= 128` (in fact `< QWEN_UNIT_ROWS - 1`), any short-step top-up base
///   `floor256(short + step - 1)` is `<= short = min(ctx - 1, 2050)`, so the reachable short
///   extent collapses to
///   `min(max(floor256(short + chunk), short + step) + (chunk / 2).saturating_sub(1), ctx, 131_072)`.
///
/// Returns `0` when `decode_reserve_chunk == 0` or `decode_rows == 0` (invalid config).
pub const fn qwen4_moe_heads_short_stride_rungs(
    max_context_tokens: u64,
    decode_reserve_chunk: u64,
    decode_rows: usize,
) -> usize {
    if decode_reserve_chunk == 0 || decode_rows == 0 {
        return 0;
    }
    let short_cap = QWEN4_MOE_DENSE_CONTEXT_TOKENS - 1;
    let ctx_short = max_context_tokens.saturating_sub(1);
    let short = if ctx_short < short_cap { ctx_short } else { short_cap };
    let unit_rows = QWEN_UNIT_ROWS as u64;
    let chunk_target = short.saturating_add(decode_reserve_chunk) / unit_rows * unit_rows;
    let step_target = short.saturating_add(decode_rows as u64);
    let target = if chunk_target > step_target { chunk_target } else { step_target };
    let with_tail = target.saturating_add((decode_reserve_chunk / 2).saturating_sub(1));
    let capped = if with_tail < max_context_tokens { with_tail } else { max_context_tokens };
    let rows = if capped < QWEN_DECODE_ALLOCATION_FLOOR_TOKENS {
        capped
    } else {
        QWEN_DECODE_ALLOCATION_FLOOR_TOKENS
    };
    let mut limit = QWEN_MIN_PAGE_STRIDE as u64 * QWEN4_MOE_PAGE_ROWS;
    let mut rungs = 1usize;
    while limit < rows {
        limit *= 2;
        rungs += 1;
    }
    rungs
}

/// Number of distinct long-context `(page_stride, pool_stride)` rungs reachable up to
/// `max_context_tokens`: `0` when `<= 2,051` tokens (dense/short only), `1` at `2,052..=4,096`
/// (`page_stride = 64`), and `+1` per power-of-two context doubling above `4,096`.
pub const fn qwen4_moe_heads_long_stride_rungs(max_context_tokens: u64) -> usize {
    if max_context_tokens <= QWEN4_MOE_DENSE_CONTEXT_TOKENS {
        return 0;
    }
    let max_pages = max_context_tokens.div_ceil(QWEN4_MOE_PAGE_ROWS);
    let mut stride = QWEN_MIN_PAGE_STRIDE as u64;
    let mut rungs = 1usize;
    while stride < max_pages {
        match stride.checked_mul(2) {
            Some(next) => stride = next,
            None => break,
        }
        rungs += 1;
    }
    rungs
}

/// Exact number of unique `GraphKey::heads` entries reachable on `rank` (`0` or `1`) for
/// Qwen4-35B-A3B-FP8 (40 layers = 30 GDN + 10 full attention, PLE at layer 1, head after layer
/// 40) under `scheduler::exact_row_shape`, `KvReserve`, and `decode_allocation_units`:
/// - `Part::Ffn` (40 layers, both ranks): keyed by `rows` only (`union` of plain + verify widths).
/// - `Part::Attention` GDN (30 layers, both ranks): keyed by `(rows, spec)`.
/// - `Part::Attention` Full (10 layers, both ranks): keyed by `(rows, spec, short_rungs + long_rungs)`,
///   where `short_rungs` reflects reservation-chunk short strides (`64..=512` at default
///   `KV_DECODE_RESERVE_CHUNK = 16,384` when `max_context_tokens > 16,384`).
/// - `Part::Finish` (rank 0 only): PLE at layer 1 keyed by `(rows, spec)` + head at layer 40
///   keyed by `rows` only (`attention == None` forces `spec = false`).
pub fn qwen4_moe_heads_exact_key_count(rank: usize, inputs: Qwen4MoeHeadsGraphInputs) -> Option<u64> {
    if rank >= crate::families::qwen4::head_split::RANKS
        || inputs.decode_rows == 0
        || inputs.decode_reserve_chunk == 0
    {
        return None;
    }
    let decode_rows = inputs.decode_rows;
    let c = inputs.sequences.clamp(1, decode_rows);
    // Plain decode (`spec = false`) can visit every anchor count `1..=c`.
    let plain_rows = c;
    // Strictly speculative verify (`spec = true`, `shaped > anchors`):
    // with `decode_rows = 64`, `exact_row_shape` bounds this to 21 shapes
    // `{2..=8} U {12, 16, ..., 64}`, so total `union_rows` is 22 for `C <= 8`,
    // 28 at `C = 16`, 40 at `C = 32`, and 64 at `C = 64`.
    let mut verify_seen = vec![false; decode_rows + 1];
    if inputs.drafts {
        for anchors in 1..=c {
            for rows in (anchors + 1)..=decode_rows {
                let shaped = heads_exact_row_shape(rows, anchors);
                if shaped > anchors {
                    verify_seen[shaped] = true;
                }
            }
        }
    }
    let mut verify_rows = 0usize;
    let mut union_rows = 0usize;
    for rows in 1..=decode_rows {
        let in_plain = rows <= c;
        let in_verify = verify_seen[rows];
        if in_verify {
            verify_rows += 1;
        }
        if in_plain || in_verify {
            union_rows += 1;
        }
    }
    let row_spec = plain_rows + verify_rows;
    let short_rungs = qwen4_moe_heads_short_stride_rungs(
        inputs.max_context_tokens,
        inputs.decode_reserve_chunk,
        decode_rows,
    );
    let long_rungs = qwen4_moe_heads_long_stride_rungs(inputs.max_context_tokens);
    let ffn = QWEN4_MOE_TOTAL_LAYERS * union_rows;
    let gdn = QWEN4_MOE_GDN_LAYERS * row_spec;
    let full = QWEN4_MOE_FULL_LAYERS * (short_rungs + long_rungs) * row_spec;
    let finish = if rank == 0 { row_spec + union_rows } else { 0 };
    Some((ffn + gdn + full + finish) as u64)
}

/// Exact number of unique bucketed (`DECODE_GRAPH_BUCKETS=on`, `live = true`) `GraphKey::heads`
/// entries reachable on `rank` (`0` or `1`) for Qwen4-35B-A3B-FP8 (40 layers = 30 GDN + 10 full
/// attention, PLE at layer 1) under [`crate::families::qwen4::decode_graph_bucket`], `KvReserve`,
/// and [`decode_allocation_units`]:
/// - `Part::Ffn` (40 layers, both ranks): keyed by `bucket_rows` only (`union` of plain + verify
///   buckets).
/// - `Part::Attention` GDN (30 layers, both ranks): keyed by `(bucket_rows, spec)`.
/// - `Part::Attention` Full (10 layers, both ranks): keyed by
///   `(bucket_rows, spec, short_rungs + long_rungs)`.
/// - `Part::Finish` (rank 0 only): PLE at layer 1 keyed by `(bucket_rows, spec)` ONLY; the final
///   post at `segment = 40` (`next == layers`, `head = true`) bypasses `replay_layer` when
///   `live_bucket.is_some()` (matching `decode_graphed`'s `index == layers.len() && key.live`
///   bypass) and executes eager `heads_add` + `hc_post` ahead of eager `head` + `select_greedy`.
pub fn qwen4_moe_heads_live_key_count(rank: usize, inputs: Qwen4MoeHeadsGraphInputs) -> Option<u64> {
    if rank >= crate::families::qwen4::head_split::RANKS
        || inputs.decode_rows == 0
        || inputs.decode_reserve_chunk == 0
    {
        return None;
    }
    let decode_rows = inputs.decode_rows;
    let c = inputs.sequences.clamp(1, decode_rows);
    let mut plain_seen = vec![false; decode_rows + 1];
    for rows in 1..=c {
        let bucket = crate::families::qwen4::decode_graph_bucket(rows, decode_rows).ok()?;
        plain_seen[bucket] = true;
    }
    let mut verify_seen = vec![false; decode_rows + 1];
    if inputs.drafts {
        for anchors in 1..=c {
            for rows in (anchors + 1)..=decode_rows {
                let bucket = crate::families::qwen4::decode_graph_bucket(rows, decode_rows).ok()?;
                verify_seen[bucket] = true;
            }
        }
    }
    let mut plain_buckets = 0usize;
    let mut verify_buckets = 0usize;
    let mut union_buckets = 0usize;
    for rows in 1..=decode_rows {
        let in_plain = plain_seen[rows];
        let in_verify = verify_seen[rows];
        if in_plain {
            plain_buckets += 1;
        }
        if in_verify {
            verify_buckets += 1;
        }
        if in_plain || in_verify {
            union_buckets += 1;
        }
    }
    let row_spec = plain_buckets + verify_buckets;
    let short_rungs = qwen4_moe_heads_short_stride_rungs(
        inputs.max_context_tokens,
        inputs.decode_reserve_chunk,
        decode_rows,
    );
    let long_rungs = qwen4_moe_heads_long_stride_rungs(inputs.max_context_tokens);
    let ffn = QWEN4_MOE_TOTAL_LAYERS * union_buckets;
    let gdn = QWEN4_MOE_GDN_LAYERS * row_spec;
    let full = QWEN4_MOE_FULL_LAYERS * (short_rungs + long_rungs) * row_spec;
    let finish = if rank == 0 { row_spec } else { 0 };
    Some((ffn + gdn + full + finish) as u64)
}

/// Emit `[UNQUALIFIED_WORK]` when a Qwen4 MoE `ATTENTION_PLACEMENT=heads` exact-row launch
/// exceeds the SM120 live-measured `#42286`/`#42351` regime (`C <= 16` and contexts `<= 4,096`
/// tokens). Inside the measured regime this returns `None`.
pub fn qwen4_moe_heads_exact_unqualified_warning(
    inputs: Qwen4MoeHeadsGraphInputs,
) -> Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning> {
    if inputs.sequences <= QWEN4_MOE_HEADS_EXACT_MEASURED_MAX_SEQUENCES
        && inputs.max_context_tokens <= QWEN4_MOE_HEADS_EXACT_MEASURED_MAX_CONTEXT
    {
        return None;
    }
    let default_chunk = cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64;
    let cell = if inputs.decode_reserve_chunk == default_chunk {
        format!(
            "2xRTX/heads/exact/C={}/ctx={}/drafts={}",
            inputs.sequences,
            inputs.max_context_tokens,
            if inputs.drafts { "on" } else { "off" },
        )
    } else {
        format!(
            "2xRTX/heads/exact/C={}/ctx={}/drafts={}/chunk={}",
            inputs.sequences,
            inputs.max_context_tokens,
            if inputs.drafts { "on" } else { "off" },
            inputs.decode_reserve_chunk,
        )
    };
    Some(cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new(
        "decode_graph_reserve",
        "qwen4_moe",
        cell,
        "ATTENTION_PLACEMENT=heads exact-row graph reserve is extrapolated from GraphKey geometry above the measured SM120 C<=16, <=4096-token census (#42286/#42351)",
    ))
}

/// Emit `[UNQUALIFIED_WORK]` when a Qwen4 MoE `ATTENTION_PLACEMENT=heads` bucketed
/// (`DECODE_GRAPH_BUCKETS=on`) launch exceeds the SM120 live-measured `#43051` regime
/// (`C <= 16` and contexts `<= 32,768` tokens). Inside the measured regime this returns `None`.
pub fn qwen4_moe_heads_live_unqualified_warning(
    inputs: Qwen4MoeHeadsGraphInputs,
) -> Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning> {
    if inputs.sequences <= QWEN4_MOE_HEADS_LIVE_MEASURED_MAX_SEQUENCES
        && inputs.max_context_tokens <= QWEN4_MOE_HEADS_LIVE_MEASURED_MAX_CONTEXT
    {
        return None;
    }
    let default_chunk = cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64;
    let cell = if inputs.decode_reserve_chunk == default_chunk {
        format!(
            "2xRTX/heads/live/C={}/ctx={}/drafts={}",
            inputs.sequences,
            inputs.max_context_tokens,
            if inputs.drafts { "on" } else { "off" },
        )
    } else {
        format!(
            "2xRTX/heads/live/C={}/ctx={}/drafts={}/chunk={}",
            inputs.sequences,
            inputs.max_context_tokens,
            if inputs.drafts { "on" } else { "off" },
            inputs.decode_reserve_chunk,
        )
    };
    Some(cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new(
        "decode_graph_reserve",
        "qwen4_moe",
        cell,
        "ATTENTION_PLACEMENT=heads bucketed graph reserve is extrapolated from GraphKey geometry above the measured SM120 C<=16, <=32768-token census (#43051)",
    ))
}

/// Smallest `GRAPH_CHUNK` (2 MiB)-aligned `w1 >= base_w1` whose shared `resolve_working_set`
/// soft cap (`ceil_2MiB(w1 + max(20% * w1, 100 MB, 2 * step_growth))`) covers `target_bytes`
/// rounded up to 2 MiB chunks.
fn exact_w1_for_soft_at_least(target_bytes: u64, base_w1: u64, step_growth: u64) -> u64 {
    use cuteafd_loader_placement::placement::graph_reserve::GRAPH_CHUNK;
    const SLACK_MIN: u128 = 100_000_000;
    let chunk = u128::from(GRAPH_CHUNK);
    let soft_of = |w1: u64| -> u128 {
        let w = u128::from(w1);
        let slack = w.div_ceil(5).max(SLACK_MIN).max(2 * u128::from(step_growth));
        (w + slack).div_ceil(chunk) * chunk
    };
    let target = u128::from(target_bytes).div_ceil(chunk) * chunk;
    if soft_of(base_w1) >= target {
        return base_w1;
    }
    let g1 = target.saturating_sub(SLACK_MIN);
    let g2 = (target * 5) / 6;
    let guess = ((g1.min(g2) / chunk) * chunk).min(u128::from(u64::MAX)) as u64;
    let mut w1 = base_w1.max(guess);
    while soft_of(w1) < target {
        w1 = w1.saturating_add(GRAPH_CHUNK);
        if w1 == u64::MAX {
            break;
        }
    }
    while w1 > base_w1 && soft_of(w1 - GRAPH_CHUNK) >= target {
        w1 -= GRAPH_CHUNK;
    }
    w1
}

/// Measured SM120 exact-row baseline working sets for `qwen4_moe` `ATTENTION_PLACEMENT=heads`
/// (`DECODE_GRAPH_BUCKETS=off` or `DECODE_GRAPH_BUCKETS=auto`, which resolves to exact rows;
/// `qwen4_moe.segment`, `Scope::Local`, 40 layers -> 82 segments/shape on rank 0 [40 Attention +
/// 40 Ffn + 2 Finish] and 80 segments/shape on rank 1 [40 Attention + 40 Ffn], BF16 core + W8A8
/// FP8 experts, empty startup prewarm, lazy capture under the shared default donor rule).
///
/// Calibrated from the donor-off 2x RTX PRO 6000 Blackwell census (`#42286`, `bede387fb569`,
/// `GPU_GRAPH_RESERVE=4GiB`, `Qwen4-35B-A3B-FP8`, `GQA_KV_CACHE=fp8`, `C=1..16` with prompts and
/// decode contexts up to `4,096` tokens [`page_stride = 64`], short + long `>2051` sparse GQA,
/// `0` evictions, `0` donor rekeys, `0` repeated keys, `other_bytes == 0`):
/// - With `scheduler::exact_row_shape` bounding strictly speculative verify shapes (`rows >
///   anchors`, both DFlash2 and native MTP) to `21` shapes (`{2..=8} U {12, 16, ..., 64}`),
///   total reachable widths (`{1..=C} U verify`) are `22` for `C <= 8` and reach `28` at `C = 16`
///   (`40` at `C = 32`, `64` at `C = 64`):
///   * Plain decode (`spec=off`, `13` visited rows): `138 / 132 MiB` (`1,126 / 1,100` execs).
///   * DFlash2 `history` (`21` visited rows, short + `<=4096` long): `226 / 222 MiB` (`1,872 / 1,830` execs).
///   * DFlash2 `fixed=7` (`22` visited widths, short + `<=4096` long): `248 / 242 MiB`
///     (`2,035 / 1,990` execs; `127,788 / 127,516 B/exec` rounded up).
/// - Largest settled step-boundary arena delta (`#41851` `s2`/`s3`/`s6` and `#42286` `a4`):
///   `14 MiB` on rank 0 (`14,680,064 B`) and `12 MiB` on rank 1 (`12,582,912 B`). Recording
///   `capture_growth = step_growth` follows `DeviceCache::apply_soft_pressure`'s settled-boundary
///   accounting (same convention as `nemochonk_graphs.rs`), seeding `growth_headroom = 28 / 24 MiB`
///   so soft-cap margin never shrinks below `census_soft` (`344 / 338 MiB`; hard `372 / 362 MiB`).
/// - Above this baseline (higher `sequences`, drafting at `C >= 16` up to `4,096` tokens, or
///   contexts `> 4,096` adding power-of-two short reservation-chunk and long `page_stride`
///   rungs), `qwen4_moe_heads_working_set` scales `W1` from
///   `qwen4_moe_heads_exact_key_count * QWEN4_MOE_HEADS_EXACT_BYTES_PER_GRAPH` so `soft_cap`
///   covers the entire reachable `GraphKey::heads` key space.
const MOE_HEADS_EXACT_WORKING_SET: [cuteafd_loader_placement::placement::graph_reserve::WorkingSet; 2] = [
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 248 << 20,
        step_growth: 14 << 20,
        capture_growth: 14 << 20,
    },
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 242 << 20,
        step_growth: 12 << 20,
        capture_growth: 12 << 20,
    },
];

/// Measured SM120 bucketed baseline working set for `qwen4_moe` `ATTENTION_PLACEMENT=heads`
/// (`DECODE_GRAPH_BUCKETS=on` ONLY — `auto` stays on exact rows until live A/B qualification;
/// `qwen4_moe.segment.live`, `Scope::Local`, 40 layers).
///
/// Calibrated from `#42286`/`#42351` (`<= 4,096` tokens, `86 / 88 MiB` charged) and `#43051`
/// (`C=16 ~32K` on 2x RTX PRO 6000 Blackwell):
/// - Baseline `W1 = 36 MiB` (`2x` `MOE_LIVE_SINGLE_WORKING_SET.w1`) -> `soft = 132 MiB`,
///   covering `<= 4,096` tokens with or without drafts and plain decode through `1M` tokens
///   at `C <= 16` (`a5_bon_plain` measured `68 / 66 MiB` at `32K`).
/// - Observed largest settled step-boundary arena delta across `#42286`, `#42351`, and `#43051`
///   (`a2`, `a3`, `a5`): `12 MiB` (`12,582,912 B`) on both ranks. Setting
///   `step_growth = capture_growth = 12 MiB` seeds `growth_headroom = 24 MiB`
///   (`132/24/156 MiB` at baseline), eliminating the 5 adaptive soft-cap shrink warnings
///   triggered by the prior `capture_growth = 4 MiB` (`8 MiB` headroom) setting.
/// - Above this baseline (e.g. drafting at `32K` / `1M` or higher concurrency / reserve chunks),
///   `qwen4_moe_heads_working_set` scales `W1` from
///   `qwen4_moe_heads_live_key_count * QWEN4_MOE_HEADS_LIVE_BYTES_PER_GRAPH` (`127,441 /
///   130,364 B/key` from `#43051` `a3_bon_1g`) so `soft_cap` covers the entire reachable
///   bucketed `GraphKey::heads` key space (`188/192` soft -> `212/216 MiB` hard at `C=16 32K`
///   drafts; `256/260` soft -> `280/284 MiB` hard at `C=16 1M` drafts).
const MOE_HEADS_LIVE_WORKING_SET: cuteafd_loader_placement::placement::graph_reserve::WorkingSet =
    cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1: 36 << 20,
        step_growth: 12 << 20,
        capture_growth: 12 << 20,
    };

/// The head split's working set for Qwen4 MoE:
/// - `live = false` (`DECODE_GRAPH_BUCKETS=off` or `DECODE_GRAPH_BUCKETS=auto`, which resolves
///   to exact rows): returns `MOE_HEADS_EXACT_WORKING_SET` (rank 0: `248/14/14 MiB` ->
///   `344/28/372 MiB` soft/headroom/hard; rank 1: `242/12/12 MiB` -> `338/24/362 MiB`) when the
///   reachable `GraphKey::heads` key space fits inside `344 / 338 MiB` soft (covering `C <= 8`
///   with or without drafts up to `4,096` tokens, `C <= 16` plain decode up to `131K` tokens at
///   default `KV_DECODE_RESERVE_CHUNK = 16,384`, and `C <= 16` drafting short `<= 2,051` tokens),
///   and smoothly scales `W1` upward from
///   `qwen4_moe_heads_exact_key_count * QWEN4_MOE_HEADS_EXACT_BYTES_PER_GRAPH` whenever higher
///   concurrency (`max_sequences`), longer contexts (`> 4,096` tokens), or larger
///   `KV_DECODE_RESERVE_CHUNK` require more room so `soft_cap` always covers the full reachable
///   key space.
/// - `live = true` (explicit `DECODE_GRAPH_BUCKETS=on` ONLY — `auto` stays on exact rows):
///   returns `MOE_HEADS_LIVE_WORKING_SET` (`36/12/12 MiB` -> `132/24/156 MiB` soft/headroom/hard)
///   when the reachable bucketed `GraphKey::heads` key space fits inside `132 MiB` soft, and
///   smoothly scales `W1` upward from
///   `qwen4_moe_heads_live_key_count * QWEN4_MOE_HEADS_LIVE_BYTES_PER_GRAPH` (`127,441 / 130,364
///   B/key`, `#43051` `a3_bon_1g`) while keeping `capture_growth = 12 MiB` (`growth_headroom =
///   24 MiB`) so `soft_cap` never shrinks or thrashes at `32K` (`212/216 MiB` at `C=16` drafts)
///   through `1M` (`280/284 MiB` at `C=16` drafts).
pub fn qwen4_moe_heads_working_set(
    rank: usize,
    live: bool,
    inputs: Qwen4MoeHeadsGraphInputs,
) -> Option<cuteafd_loader_placement::placement::graph_reserve::WorkingSet> {
    if rank >= crate::families::qwen4::head_split::RANKS {
        return None;
    }
    if !live {
        let base = MOE_HEADS_EXACT_WORKING_SET[rank];
        let keys = qwen4_moe_heads_exact_key_count(rank, inputs)?;
        let needed_bytes = keys.saturating_mul(QWEN4_MOE_HEADS_EXACT_BYTES_PER_GRAPH[rank]);
        let w1 = exact_w1_for_soft_at_least(needed_bytes, base.w1, base.step_growth);
        return Some(cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
            w1,
            step_growth: base.step_growth,
            capture_growth: base.capture_growth,
        });
    }
    let base = MOE_HEADS_LIVE_WORKING_SET;
    let keys = qwen4_moe_heads_live_key_count(rank, inputs)?;
    let needed_bytes = keys.saturating_mul(QWEN4_MOE_HEADS_LIVE_BYTES_PER_GRAPH[rank]);
    let w1 = exact_w1_for_soft_at_least(needed_bytes, base.w1, base.step_growth);
    Some(cuteafd_loader_placement::placement::graph_reserve::WorkingSet {
        w1,
        step_growth: base.step_growth,
        capture_growth: base.capture_growth,
    })
}

fn qwen4_moe_heads_resolve_reserve_with(
    key: QwenGraphShapeKey,
    rank: usize,
    live: bool,
    inputs: Qwen4MoeHeadsGraphInputs,
    resolve: impl FnOnce(cuteafd_loader_placement::placement::graph_reserve::WorkingSet)
        -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, cuteafd_loader_placement::placement::graph_reserve::Error>,
) -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, GraphCensusError> {
    if !key.is_dual() {
        return Err(GraphCensusError::Uncalibrated { key, rank });
    }
    let calculated = qwen4_moe_heads_working_set(rank, live, inputs)
        .ok_or(GraphCensusError::Uncalibrated { key, rank })?;
    resolve(calculated)
        .map_err(|error| GraphCensusError::Reserve { key, rank, detail: error.to_string() })
}

pub fn qwen4_moe_heads_resolve_reserve(
    key: QwenGraphShapeKey,
    rank: usize,
    live: bool,
    inputs: Qwen4MoeHeadsGraphInputs,
) -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, GraphCensusError> {
    qwen4_moe_heads_resolve_reserve_with(key, rank, live, inputs, |calculated| {
        cuteafd_loader_placement::placement::graph_reserve::current_working_set(rank, calculated)
    })
}

/// Cut-unaware fail-closed working-set resolver for `qwen4_moe` (uses the
/// cut-safe upper bound for `Dual0Spark` and `DualSparks`).
pub fn qwen4_moe_resolve_reserve(key: QwenGraphShapeKey, rank: usize)
    -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, GraphCensusError> {
    qwen4_moe_resolve_reserve_for_cut(key, rank, None)
}

/// Resolve an explicit golden-only graph-census trial cap for `qwen4_moe` through
/// `graph_reserve::resolve_with_extra`'s explicit-total machinery (zero env reads,
/// zero default fallback, independent of `qwen4_moe_working_set`). Fails closed
/// unless `(key, rank)` is a valid coordinator rank (`Single0Spark`/`SingleSparks`
/// rank 0, or `Dual0Spark`/`DualSparks` ranks 0..=1) and `0 < cap_bytes <= 4 GiB`.
pub fn qwen4_moe_resolve_trial_reserve(key: QwenGraphShapeKey, rank: usize, cap_bytes: u64)
    -> Result<cuteafd_loader_placement::placement::graph_reserve::Resolved, GraphCensusError> {
    let allowed = matches!(
        (key, rank),
        (QwenGraphShapeKey::Single0Spark | QwenGraphShapeKey::SingleSparks, 0)
            | (QwenGraphShapeKey::Dual0Spark | QwenGraphShapeKey::DualSparks, 0 | 1)
    );
    if !allowed {
        return Err(GraphCensusError::Reserve {
            key,
            rank,
            detail: format!(
                "golden graph-census trial cap is restricted to Single0Spark/SingleSparks rank 0 or Dual0Spark/DualSparks ranks 0..=1 (got {key:?} rank {rank})"
            ),
        });
    }
    if cap_bytes == 0 || cap_bytes > QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX {
        return Err(GraphCensusError::Reserve {
            key,
            rank,
            detail: format!(
                "golden graph-census trial cap must be in 1..={QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX} B (4 GiB), got {cap_bytes} B"
            ),
        });
    }
    let text = format!("{cap_bytes}B");
    let mut resolved = cuteafd_loader_placement::placement::graph_reserve::resolve_with_extra(
        Some(&text), None, None, rank, false, 0, 0,
    ).map_err(|error| GraphCensusError::Reserve { key, rank, detail: error.to_string() })?;
    resolved.source = "golden graph-census trial cap";
    resolved.base_source = "golden graph-census trial cap";
    Ok(resolved)
}

/// Why a Qwen4 MoE rank's decode-graph reserve did not resolve: no calibrated working set
/// for the shape (a capability gap), or a working set the reserve policy rejected (for
/// example an invalid `GPU_GRAPH_RESERVE` override), whose cause is kept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphCensusError {
    Uncalibrated { key: QwenGraphShapeKey, rank: usize },
    Reserve { key: QwenGraphShapeKey, rank: usize, detail: String },
}

impl std::fmt::Display for GraphCensusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Uncalibrated { key, rank } => write!(f,
                "Qwen4 MoE {key:?} rank {rank} graph working set is uncalibrated (GRAPH_TRACE census pending)"),
            Self::Reserve { key, rank, detail } => write!(f,
                "Qwen4 MoE {key:?} rank {rank} graph reserve did not resolve: {detail}"),
        }
    }
}

impl std::error::Error for GraphCensusError {}

/// Preserve the established short-context allocation buckets, but do not key a
/// long decode by unused pages reserved beyond its live power-of-two bucket.
pub fn decode_allocation_units(allocated: usize, live_tokens: usize, unit: usize) -> usize {
    allocated.min(live_tokens.max(QWEN_DECODE_ALLOCATION_FLOOR_TOKENS as usize).div_ceil(unit).next_power_of_two())
}

/// Record pages of a pool of `pool_tokens` tokens.
pub fn qwen_pool_pages(pool_tokens: usize) -> Option<usize> {
    pool_tokens.div_ceil(QWEN_UNIT_ROWS).checked_mul(QWEN_UNIT_PAGES)
}

/// Owner-local layer fronts and owner0 head. Cutover and exit posts run eagerly;
/// each physical rank owns only its layer fronts, not a duplicated whole set.
pub fn qwen_graph_segments(owners: &[usize]) -> Option<Vec<u64>> {
    if owners.is_empty() || owners[0] != 0 || owners.iter().any(|&owner| owner > 1) { return None; }
    let dual = owners.contains(&1);
    if dual && (owners.last() != Some(&1)
        || owners.windows(2).filter(|pair| pair[0] != pair[1]).count() != 1) { return None; }
    let mut counts = vec![0u64; if dual { 2 } else { 1 }];
    for &owner in owners { counts[owner] = counts[owner].checked_add(1)?; }
    counts[0] = counts[0].checked_add(1)?;
    Some(counts)
}

#[cfg(test)]
mod owner_graph_tests {
    use super::*;

    #[test]
    fn qwen4_moe_b15_prices_w1_under_shared_reserve_policy() -> anyhow::Result<()> {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for (live, soft, headroom, hard) in [(false, 170, 16, 186), (true, 114, 8, 122)] {
                let price = qwen4_moe_b15_resolve_reserve(QwenGraphShapeKey::Single0Spark, 0, live)?;
                assert_eq!((price.base_bytes, price.growth_headroom, price.bytes),
                    (soft << 20, Some(headroom << 20), hard << 20));
                for (key, rank) in [(QwenGraphShapeKey::Single0Spark, 1), (QwenGraphShapeKey::SingleSparks, 0),
                    (QwenGraphShapeKey::Dual0Spark, 0), (QwenGraphShapeKey::DualSparks, 0)]
                {
                    assert!(matches!(qwen4_moe_b15_resolve_reserve(key, rank, live),
                        Err(GraphCensusError::Uncalibrated { .. })));
                }
            }
            Ok(())
        })
    }

    #[test]
    fn moe_live_census_resolves_only_the_measured_single_rank() -> anyhow::Result<()> {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            let resolved = qwen4_moe_live_resolve_reserve(QwenGraphShapeKey::Single0Spark, 0)?;
            assert_eq!((resolved.base_bytes, resolved.growth_headroom, resolved.bytes),
                (114 << 20, Some(8 << 20), 122 << 20));
            assert_eq!(QWEN4_MOE_LIVE_BYTES_PER_GRAPH, 33_554_432u64.div_ceil(240));
            let spark = qwen4_moe_live_resolve_reserve(QwenGraphShapeKey::SingleSparks, 0)?;
            assert_eq!((spark.base_bytes, spark.growth_headroom, spark.bytes),
                (114 << 20, Some(20 << 20), 134 << 20));
            for growth in [8 << 20, 10 << 20] {
                let margin = cuteafd_loader_placement::placement::graph_reserve::capture_growth_headroom(growth, 2 << 20);
                assert!(spark.bytes - margin >= spark.base_bytes);
            }
            for (key, rank) in [(QwenGraphShapeKey::Single0Spark, 1), (QwenGraphShapeKey::Dual0Spark, 0),
                (QwenGraphShapeKey::SingleSparks, 1), (QwenGraphShapeKey::DualSparks, 0)] {
                assert!(matches!(qwen4_moe_live_resolve_reserve(key, rank), Err(GraphCensusError::Uncalibrated { .. })));
            }
            Ok(())
        })
    }

    #[test]
    fn qwen4_moe_heads_reserve_prices_exact_and_live_and_refuses_rank2() -> anyhow::Result<()> {
        let base = Qwen4MoeHeadsGraphInputs::MEASURED_BASELINE;
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            // Measured SM120 2x RTX heads exact-row baseline (`buckets=off` / `auto`, #1630):
            // rank 0: W1=248 MiB, step=14 MiB, capture=14 MiB -> soft 344 MiB, headroom 28 MiB, hard 372 MiB.
            // rank 1: W1=242 MiB, step=12 MiB, capture=12 MiB -> soft 338 MiB, headroom 24 MiB, hard 362 MiB.
            // Explicit bucketed (`buckets=on`, #1679): baseline W1=36 MiB, step=12 MiB, capture=12 MiB
            // -> soft 132 MiB, headroom 24 MiB, hard 156 MiB/rank (scales above 132 MiB soft with keys).
            assert_eq!(QWEN4_MOE_HEADS_LIVE_BYTES_PER_GRAPH, [127_441, 130_364]);
            let expected_exact = [
                (248u64 << 20, 14u64 << 20, 344u64 << 20, 28u64 << 20, 372u64 << 20),
                (242u64 << 20, 12u64 << 20, 338u64 << 20, 24u64 << 20, 362u64 << 20),
            ];
            for key in [QwenGraphShapeKey::Dual0Spark, QwenGraphShapeKey::DualSparks] {
                for (rank, (w1, growth, soft, headroom, hard)) in expected_exact.into_iter().enumerate() {
                    let ws_exact = qwen4_moe_heads_working_set(rank, false, base).unwrap();
                    assert_eq!((ws_exact.w1, ws_exact.step_growth, ws_exact.capture_growth), (w1, growth, growth), "{key:?} rank={rank}");
                    let ws_live = qwen4_moe_heads_working_set(rank, true, base).unwrap();
                    assert_eq!((ws_live.w1, ws_live.step_growth, ws_live.capture_growth), (36 << 20, 12 << 20, 12 << 20), "{key:?} rank={rank} live");
                    let exact = qwen4_moe_heads_resolve_reserve(key, rank, false, base)?;
                    let live = qwen4_moe_heads_resolve_reserve(key, rank, true, base)?;
                    let layers = qwen4_moe_resolve_reserve(key, rank)?;
                    assert!(exact.bytes > live.bytes, "{key:?} rank={rank}: exact {} must exceed live {}", exact.bytes, live.bytes);
                    assert!(exact.bytes > layers.bytes, "{key:?} rank={rank}: heads exact {} must exceed layers exact {}", exact.bytes, layers.bytes);
                    assert_eq!((exact.base_bytes, exact.growth_headroom, exact.bytes), (soft, Some(headroom), hard), "{key:?} rank={rank} exact");
                    assert_eq!((live.base_bytes, live.growth_headroom, live.bytes), (132 << 20, Some(24 << 20), 156 << 20), "{key:?} rank={rank} live");
                    // Explicit user total overrides preserve rank-specific settled-boundary headroom.
                    let user = cuteafd_loader_placement::placement::graph_reserve::resolve_working_set(
                        Some("512MiB"), None, None, rank, ws_exact,
                    )?;
                    assert_eq!((user.base_bytes, user.growth_headroom, user.bytes), ((512 << 20) - headroom, Some(headroom), 512 << 20));
                    let user_live = cuteafd_loader_placement::placement::graph_reserve::resolve_working_set(
                        Some("512MiB"), None, None, rank, ws_live,
                    )?;
                    assert_eq!((user_live.base_bytes, user_live.growth_headroom, user_live.bytes), ((512 << 20) - (24 << 20), Some(24 << 20), 512 << 20));
                }
                assert!(matches!(
                    qwen4_moe_heads_resolve_reserve(key, 2, false, base),
                    Err(GraphCensusError::Uncalibrated { key: err_key, rank: 2 }) if err_key == key
                ));
                assert!(matches!(
                    qwen4_moe_heads_resolve_reserve(key, 2, true, base),
                    Err(GraphCensusError::Uncalibrated { key: err_key, rank: 2 }) if err_key == key
                ));
            }
            assert!(qwen4_moe_heads_working_set(2, false, base).is_none());
            assert!(qwen4_moe_heads_working_set(2, true, base).is_none());
            for single in [QwenGraphShapeKey::Single0Spark, QwenGraphShapeKey::SingleSparks] {
                assert!(matches!(
                    qwen4_moe_heads_resolve_reserve(single, 0, false, base),
                    Err(GraphCensusError::Uncalibrated { key: err_key, rank: 0 }) if err_key == single
                ));
                assert!(matches!(
                    qwen4_moe_heads_resolve_reserve(single, 0, true, base),
                    Err(GraphCensusError::Uncalibrated { key: err_key, rank: 0 }) if err_key == single
                ));
            }
            Ok::<(), anyhow::Error>(())
        })?;
        assert!(matches!(
            qwen4_moe_heads_resolve_reserve_with(QwenGraphShapeKey::DualSparks, 0, false, base, |calculated| {
                cuteafd_loader_placement::placement::graph_reserve::resolve_working_set(
                    Some("not-a-size"), None, None, 0, calculated,
                )
            }),
            Err(GraphCensusError::Reserve { key: QwenGraphShapeKey::DualSparks, rank: 0, .. })
        ));
        Ok(())
    }

    #[test]
    fn qwen4_moe_heads_exact_reserve_scales_with_concurrency_context_and_drafts() -> anyhow::Result<()> {
        let default_chunk = cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64;
        let inputs_with_chunk = |sequences, drafts, max_context_tokens, decode_reserve_chunk| {
            Qwen4MoeHeadsGraphInputs {
                sequences,
                decode_rows: QWEN_DECODE_ROWS,
                drafts,
                max_context_tokens,
                decode_reserve_chunk,
            }
        };
        let inputs = |sequences, drafts, max_context_tokens| {
            inputs_with_chunk(sequences, drafts, max_context_tokens, default_chunk)
        };
        assert_eq!(qwen4_moe_heads_long_stride_rungs(2_051), 0);
        assert_eq!(qwen4_moe_heads_long_stride_rungs(2_052), 1);
        assert_eq!(qwen4_moe_heads_long_stride_rungs(4_096), 1);
        assert_eq!(qwen4_moe_heads_long_stride_rungs(4_097), 2);
        assert_eq!(qwen4_moe_heads_long_stride_rungs(8_192), 2);
        assert_eq!(qwen4_moe_heads_long_stride_rungs(32_768), 4);
        assert_eq!(qwen4_moe_heads_long_stride_rungs(131_072), 6);
        assert_eq!(qwen4_moe_heads_long_stride_rungs(1_048_576), 9);

        // Short stride rungs follow `KvReserve` (`KV_DECODE_RESERVE_CHUNK`, default 16,384)
        // and `decode_allocation_units`'s 131,072-token floor cap (`2,048` pages -> 6 rungs).
        assert_eq!(qwen4_moe_heads_short_stride_rungs(32_768, 0, QWEN_DECODE_ROWS), 0);
        assert_eq!(qwen4_moe_heads_short_stride_rungs(32_768, default_chunk, 0), 0);
        assert!(qwen4_moe_heads_exact_key_count(0, inputs_with_chunk(8, false, 32_768, 0)).is_none());
        assert!(qwen4_moe_heads_working_set(0, false, inputs_with_chunk(8, false, 32_768, 0)).is_none());
        assert!(qwen4_moe_heads_live_key_count(0, inputs_with_chunk(8, false, 32_768, 0)).is_none());
        assert!(qwen4_moe_heads_working_set(0, true, inputs_with_chunk(8, false, 32_768, 0)).is_none());
        assert!(qwen4_moe_heads_live_key_count(0, Qwen4MoeHeadsGraphInputs { decode_rows: 0, ..inputs(8, true, 32_768) }).is_none());
        assert!(qwen4_moe_heads_working_set(0, true, Qwen4MoeHeadsGraphInputs { decode_rows: 0, ..inputs(8, true, 32_768) }).is_none());
        for (ctx, exp_short) in [
            (2_051u64, 1usize),
            (4_096, 1),
            (4_097, 2),
            (8_192, 2),
            (8_193, 3),
            (16_384, 3),
            (16_385, 4),
            (32_768, 4),
            (65_536, 4),
            (131_072, 4),
            (1_048_576, 4),
        ] {
            assert_eq!(
                qwen4_moe_heads_short_stride_rungs(ctx, default_chunk, QWEN_DECODE_ROWS),
                exp_short,
                "default chunk=16384 ctx={ctx}"
            );
        }
        // Custom `KV_DECODE_RESERVE_CHUNK` values at 1M context (including sub-page chunks
        // `1, 2, 3, 255`, 256-row rounding boundary `1533 -> 1534`, exact half-chunk tail
        // boundary `4098 / 4099 -> 4100` where `floor256(2050 + 4098) + 2048 = 8192` vs
        // `+ 2049 = 8193` separates `(chunk / 2) - 1` from `chunk / 2`, `20480 -> 20736`,
        // and the 131K floor cap at 6 rungs).
        for (chunk, exp_short) in [
            (1u64, 1usize),
            (2, 1),
            (3, 1),
            (255, 1),
            (256, 1),
            (1_024, 1),
            (1_533, 1),
            (1_534, 2),
            (2_048, 2),
            (4_096, 2),
            (4_098, 2),
            (4_099, 2),
            (4_100, 3),
            (8_192, 3),
            (16_384, 4),
            (20_480, 4),
            (20_736, 5),
            (24_576, 5),
            (32_768, 5),
            (65_536, 6),
            (131_072, 6),
            (262_144, 6),
        ] {
            assert_eq!(
                qwen4_moe_heads_short_stride_rungs(1_048_576, chunk, QWEN_DECODE_ROWS),
                exp_short,
                "ctx=1M chunk={chunk}"
            );
        }

        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| -> anyhow::Result<()> {
            // 1. Measured baseline cases stay at exact #42286 248/242 W1 -> 344/338 soft -> 372/362 hard.
            for (label, cfg) in [
                ("C=8 off <=4096", inputs(8, false, 4_096)),
                ("C=8 drafts <=4096", inputs(8, true, 4_096)),
                ("C=16 off <=4096", inputs(16, false, 4_096)),
                ("C=16 drafts short", inputs(16, true, 2_051)),
            ] {
                let r0 = qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, 0, false, cfg)?;
                let r1 = qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, 1, false, cfg)?;
                assert_eq!((r0.base_bytes, r0.bytes), (344 << 20, 372 << 20), "{label} rank 0");
                assert_eq!((r1.base_bytes, r1.bytes), (338 << 20, 362 << 20), "{label} rank 1");
                assert!(qwen4_moe_heads_exact_unqualified_warning(cfg).is_none(), "{label} is inside measured regime");
            }

            // 2. Review #5654 (<=4096) and Review #5659 (#1641, reservation-chunk short strides
            //    64..512 at 32K/1M) GraphKey coverage points all fit strictly under soft_cap:
            let review_cases = [
                ("no_drafts_C64_short", inputs(64, false, 2_051), [5_248u64, 5_120], [640u64, 624], [668u64, 648], true),
                ("no_drafts_C32_4096", inputs(32, false, 4_096), [2_944, 2_880], [360, 352], [388, 376], true),
                ("drafts_C16_4096", inputs(16, true, 4_096), [3_035, 2_970], [370, 362], [398, 386], false),
                ("drafts_C32_short", inputs(32, true, 2_051), [3_813, 3_720], [466, 454], [494, 478], true),
                // Review #5659 (#1641) CPU counts with default KV_DECODE_RESERVE_CHUNK = 16,384:
                // drafts C=8 32K (~502 MiB), drafts C=16 32K (~640 MiB), drafts C=16 1M (~865 MiB),
                // no drafts C=16 1M (~393 MiB), no drafts C=64 1M (~1575 MiB).
                ("drafts_C8_32K", inputs(8, true, 32_768), [4_121, 4_070], [504, 496], [532, 520], true),
                ("drafts_C16_32K", inputs(16, true, 32_768), [5_255, 5_190], [642, 632], [670, 656], true),
                ("drafts_C16_1M", inputs(16, true, 1_048_576), [7_105, 7_040], [868, 858], [896, 882], true),
                ("no_drafts_C16_1M", inputs(16, false, 1_048_576), [3_232, 3_200], [394, 390], [422, 414], true),
                ("no_drafts_C64_1M", inputs(64, false, 1_048_576), [12_928, 12_800], [1_576, 1_558], [1_604, 1_582], true),
                // Custom KV_DECODE_RESERVE_CHUNK scaling at 32K / 64K:
                ("drafts_C16_32K_chunk1024", inputs_with_chunk(16, true, 32_768, 1_024), [4_145, 4_080], [506, 498], [534, 522], true),
                ("drafts_C16_32K_chunk4096", inputs_with_chunk(16, true, 32_768, 4_096), [4_515, 4_450], [552, 542], [580, 566], true),
                ("drafts_C16_64K_chunk32768", inputs_with_chunk(16, true, 65_536, 32_768), [5_995, 5_930], [732, 724], [760, 748], true),
            ];
            for (label, cfg, exp_keys, exp_soft_mib, exp_hard_mib, expect_warn) in review_cases {
                for rank in 0..2 {
                    let keys = qwen4_moe_heads_exact_key_count(rank, cfg).unwrap();
                    assert_eq!(keys, exp_keys[rank], "{label} rank {rank} keys");
                    let needed = keys * QWEN4_MOE_HEADS_EXACT_BYTES_PER_GRAPH[rank];
                    let res = qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, rank, false, cfg)?;
                    assert_eq!(res.base_bytes, exp_soft_mib[rank] << 20, "{label} rank {rank} soft");
                    assert_eq!(res.bytes, exp_hard_mib[rank] << 20, "{label} rank {rank} hard");
                    assert!(res.base_bytes >= needed, "{label} rank {rank}: soft {} < needed {needed}", res.base_bytes);
                }
                assert_eq!(qwen4_moe_heads_exact_unqualified_warning(cfg).is_some(), expect_warn, "{label} warning");
            }

            // 3. Monotonic scaling across C=8, 16, 32, 64, context doublings, and reserve chunks,
            //    with soft_cap >= needed everywhere and [UNQUALIFIED_WORK] iff C > 16 or ctx > 4096.
            for drafts in [false, true] {
                for ctx in [2_051u64, 4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 1_048_576] {
                    let mut prev = [0u64; 2];
                    for c in [8usize, 16, 32, 64] {
                        let cfg = inputs(c, drafts, ctx);
                        let warn = qwen4_moe_heads_exact_unqualified_warning(cfg);
                        assert_eq!(warn.is_some(), c > 16 || ctx > 4_096, "drafts={drafts} ctx={ctx} C={c}");
                        if let Some(w) = warn {
                            assert_eq!(w.area, "decode_graph_reserve");
                            assert_eq!(w.family, "qwen4_moe");
                            assert!(w.cell.contains(&format!("C={c}/ctx={ctx}")), "{}", w.cell);
                        }
                        for rank in 0..2 {
                            let keys = qwen4_moe_heads_exact_key_count(rank, cfg).unwrap();
                            let needed = keys * QWEN4_MOE_HEADS_EXACT_BYTES_PER_GRAPH[rank];
                            let res = qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, rank, false, cfg)?;
                            assert!(res.base_bytes >= needed, "drafts={drafts} ctx={ctx} C={c} rank={rank}");
                            assert!(res.bytes >= prev[rank], "non-monotonic reserve at drafts={drafts} ctx={ctx} C={c} rank={rank}");
                            prev[rank] = res.bytes;
                            // Bucketed mode scales cleanly by bucketed key count with 24 MiB headroom
                            // (`capture_growth = 12 MiB`) and stays strictly smaller than exact rows.
                            let live_keys = qwen4_moe_heads_live_key_count(rank, cfg).unwrap();
                            let live_needed = live_keys * QWEN4_MOE_HEADS_LIVE_BYTES_PER_GRAPH[rank];
                            let live = qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, rank, true, cfg)?;
                            assert_eq!(live.growth_headroom, Some(24 << 20), "drafts={drafts} ctx={ctx} C={c} rank={rank}");
                            assert!(live.base_bytes >= live_needed, "drafts={drafts} ctx={ctx} C={c} rank={rank} live soft < needed");
                            assert!(live.bytes < res.bytes, "drafts={drafts} ctx={ctx} C={c} rank={rank}: live {} must stay below exact {}", live.bytes, res.bytes);
                        }
                    }
                    // Context doubling never shrinks reserve.
                    if ctx > 4_096 {
                        let short = qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, 0, false, inputs(16, drafts, 4_096))?;
                        let long = qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, 0, false, inputs(16, drafts, ctx))?;
                        assert!(long.bytes >= short.bytes, "drafts={drafts} ctx={ctx}");
                        if drafts {
                            assert!(long.bytes > short.bytes, "drafts=true ctx={ctx} must scale above 4096");
                        }
                    }
                }
            }
            // 4. Explicit bucketed (`live = true`, #1679) key-count & reserve table covering
            //    4K baseline, 32K measured (`#43051` `a3_bon_1g` / `a5_bon_plain`), 1M extrapolation,
            //    concurrency (`C=8..64`), and custom `KV_DECODE_RESERVE_CHUNK`, with
            //    `capture_growth = 12 MiB` (`growth_headroom = 24 MiB`) everywhere and
            //    `[UNQUALIFIED_WORK]` emitted iff `C > 16 || ctx > 32,768`.
            let live_cases = [
                ("C=8_plain_4096", inputs(8, false, 4_096), [273u64, 270], [132u64, 132], [156u64, 156], false),
                ("C=8_drafts_4096", inputs(8, true, 4_096), [830, 820], [132, 132], [156, 156], false),
                ("C=16_plain_4096", inputs(16, false, 4_096), [364, 360], [132, 132], [156, 156], false),
                ("C=16_drafts_4096", inputs(16, true, 4_096), [881, 870], [132, 132], [156, 156], false),
                ("C=16_plain_32K", inputs(16, false, 32_768), [604, 600], [132, 132], [156, 156], false),
                ("C=16_drafts_32K_chunk1024", inputs_with_chunk(16, true, 32_768, 1_024), [1_211, 1_200], [148, 150], [172, 174], false),
                ("C=16_drafts_32K_chunk4096", inputs_with_chunk(16, true, 32_768, 4_096), [1_321, 1_310], [162, 164], [186, 188], false),
                ("C=16_drafts_32K", inputs(16, true, 32_768), [1_541, 1_530], [188, 192], [212, 216], false),
                ("C=16_drafts_64K_chunk32768", inputs_with_chunk(16, true, 65_536, 32_768), [1_761, 1_750], [216, 218], [240, 242], true),
                ("C=16_plain_1M", inputs(16, false, 1_048_576), [804, 800], [132, 132], [156, 156], true),
                ("C=16_drafts_1M", inputs(16, true, 1_048_576), [2_091, 2_080], [256, 260], [280, 284], true),
                ("C=32_drafts_32K", inputs(32, true, 32_768), [1_763, 1_750], [216, 218], [240, 242], true),
                ("C=64_plain_32K", inputs(64, false, 32_768), [1_208, 1_200], [148, 150], [172, 174], true),
                ("C=64_drafts_32K", inputs(64, true, 32_768), [1_985, 1_970], [242, 246], [266, 270], true),
                ("C=64_plain_1M", inputs(64, false, 1_048_576), [1_608, 1_600], [196, 200], [220, 224], true),
                ("C=64_drafts_1M", inputs(64, true, 1_048_576), [2_735, 2_720], [334, 340], [358, 364], true),
            ];
            for (label, cfg, exp_keys, exp_soft_mib, exp_hard_mib, expect_warn) in live_cases {
                for rank in 0..2 {
                    let ws = qwen4_moe_heads_working_set(rank, true, cfg).unwrap();
                    assert_eq!((ws.step_growth, ws.capture_growth), (12 << 20, 12 << 20), "{label} rank {rank} growth");
                    let keys = qwen4_moe_heads_live_key_count(rank, cfg).unwrap();
                    assert_eq!(keys, exp_keys[rank], "{label} rank {rank} live keys");
                    let needed = keys * QWEN4_MOE_HEADS_LIVE_BYTES_PER_GRAPH[rank];
                    let res = qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, rank, true, cfg)?;
                    assert_eq!(res.base_bytes, exp_soft_mib[rank] << 20, "{label} rank {rank} live soft");
                    assert_eq!(res.growth_headroom, Some(24 << 20), "{label} rank {rank} live headroom");
                    assert_eq!(res.bytes, exp_hard_mib[rank] << 20, "{label} rank {rank} live hard");
                    assert!(res.base_bytes >= needed, "{label} rank {rank}: live soft {} < needed {needed}", res.base_bytes);
                }
                let warn = qwen4_moe_heads_live_unqualified_warning(cfg);
                assert_eq!(warn.is_some(), expect_warn, "{label} live warning");
                if let Some(w) = warn {
                    assert_eq!(w.area, "decode_graph_reserve");
                    assert_eq!(w.family, "qwen4_moe");
                    assert!(w.cell.starts_with("2xRTX/heads/live/"), "{}", w.cell);
                    if cfg.decode_reserve_chunk == default_chunk {
                        assert!(!w.cell.contains("/chunk="), "{}", w.cell);
                    } else {
                        assert!(w.cell.contains(&format!("/chunk={}", cfg.decode_reserve_chunk)), "{}", w.cell);
                    }
                }
            }
            // Monotonicity across KV_DECODE_RESERVE_CHUNK at 32K / 64K / 1M context (exact and live).
            for ctx in [32_768u64, 65_536, 1_048_576] {
                let mut prev = [0u64; 2];
                let mut prev_live = [0u64; 2];
                for chunk in [256u64, 1_024, 2_048, 4_096, 8_192, 16_384, 32_768, 65_536, 262_144] {
                    let cfg = inputs_with_chunk(16, true, ctx, chunk);
                    let warn = qwen4_moe_heads_exact_unqualified_warning(cfg).unwrap();
                    if chunk == default_chunk {
                        assert!(!warn.cell.contains("/chunk="), "{}", warn.cell);
                    } else {
                        assert!(warn.cell.contains(&format!("/chunk={chunk}")), "{}", warn.cell);
                    }
                    for rank in 0..2 {
                        let res = qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, rank, false, cfg)?;
                        assert!(res.bytes >= prev[rank], "non-monotonic reserve at ctx={ctx} chunk={chunk} rank={rank}");
                        prev[rank] = res.bytes;
                        let live = qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, rank, true, cfg)?;
                        assert!(live.bytes >= prev_live[rank], "non-monotonic live reserve at ctx={ctx} chunk={chunk} rank={rank}");
                        prev_live[rank] = live.bytes;
                    }
                }
            }
            Ok(())
        })
    }

    #[test]
    fn qwen_owner_segments_match_cutover_and_exit() {
        assert_eq!(qwen_graph_segments(&[0; 48]), Some(vec![49]));
        for cut in [1, 24, 47] {
            let owners: Vec<_> = (0..48).map(|layer| usize::from(layer >= cut)).collect();
            let segments = qwen_graph_segments(&owners).unwrap();
            assert_eq!(segments, vec![cut as u64 + 1, (48 - cut) as u64]);
            assert_eq!(segments.iter().sum::<u64>(), 49);
        }
    }

    #[test]
    fn qwen_exact_row_soft_caps_cover_every_resolved_shape() {
        use cuteafd_loader_placement::placement::graph_reserve::resolve_working_set;
        assert_eq!(QwenGraphShapeKey::resolve(1, false), QwenGraphShapeKey::Single0Spark);
        assert_eq!(QwenGraphShapeKey::resolve(1, true), QwenGraphShapeKey::SingleSparks);
        assert_eq!(QwenGraphShapeKey::resolve(2, false), QwenGraphShapeKey::Dual0Spark);
        assert_eq!(QwenGraphShapeKey::resolve(2, true), QwenGraphShapeKey::DualSparks);
        for key in [QwenGraphShapeKey::Single0Spark, QwenGraphShapeKey::SingleSparks] {
            let ws = qwen_working_set(key, 0).expect("single rank 0");
            assert_eq!(ws, SINGLE_WORKING_SET, "{key:?}");
            let r = resolve_working_set(None, None, None, 0, ws).unwrap();
            assert_eq!((r.base_bytes, r.growth_headroom, r.bytes, r.source),
                (126 << 20, Some(8 << 20), 134 << 20, "working-set reserve"), "{key:?}");
            assert_eq!(qwen_working_set(key, 1), None, "{key:?}");
        }
        for key in [QwenGraphShapeKey::Dual0Spark, QwenGraphShapeKey::DualSparks] {
            let ws0 = qwen_working_set(key, 0).expect("dual rank 0");
            let ws1 = qwen_working_set(key, 1).expect("dual rank 1");
            assert_eq!((ws0, ws1), (DUAL_WORKING_SET[0], DUAL_WORKING_SET[1]), "{key:?}");
            let r0 = resolve_working_set(None, None, None, 0, ws0).unwrap();
            let r1 = resolve_working_set(None, None, None, 1, ws1).unwrap();
            assert_eq!((r0.base_bytes, r0.growth_headroom, r0.bytes, r0.source),
                (112 << 20, Some(4 << 20), 116 << 20, "working-set reserve"), "{key:?} rank 0");
            assert_eq!((r1.base_bytes, r1.growth_headroom, r1.bytes, r1.source),
                (112 << 20, Some(8 << 20), 120 << 20, "working-set reserve"), "{key:?} rank 1");
            assert_eq!(qwen_working_set(key, 2), None, "{key:?}");
        }
    }

    #[test]
    fn qwen_owner_cache_preserves_global_totals_and_mtp_home() {
        let mut config = crate::plan::testing::qwen4_config(48);
        config["text_config"]["mtp_num_hidden_layers"] = serde_json::json!(1);
        let mut cfg = crate::families::qwen4::Qwen4Config::from_hf(&config).unwrap();
        cfg.ple_layers = vec![1];
        for cut in [1, 2, 24, 47] {
            let owners: Vec<_> = (0..48).map(|layer| usize::from(layer >= cut)).collect();
            for (mtp, kv_format) in [false, true].into_iter().flat_map(|mtp|
                [cuteafd_core::GqaRowServingLayout::Bf16, cuteafd_core::GqaRowServingLayout::Fp8]
                    .into_iter().map(move |format| (mtp, format))) {
                let whole = crate::serving_capacity::qwen_cache_geometry(&cfg, 48, mtp, kv_format).unwrap();
                let placed = qwen_cache_geometry_placed(&cfg, &owners, mtp, kv_format).unwrap();
                assert_eq!(placed.placement, cuteafd_loader_placement::serving_capacity::KvPlacement::PartitionedLayers);
                assert_eq!(placed.ranks.iter().map(|rank| rank.persistent_unit_bytes).sum::<u64>(), whole.ranks[0].persistent_unit_bytes);
                assert_eq!(placed.ranks.iter().map(|rank| rank.active_state_per_sequence_bytes).sum::<u64>(), whole.ranks[0].active_state_per_sequence_bytes);
                assert_eq!(placed.ranks.iter().map(|rank| rank.retained_mark_bytes).sum::<u64>(), whole.ranks[0].retained_mark_bytes);
                assert_eq!(placed.ranks.iter().map(|rank| rank.speculative_replay_bytes).sum::<u64>(), whole.ranks[0].speculative_replay_bytes);
                assert_eq!(placed.ranks[0].fixed_state_bytes, whole.ranks[0].fixed_state_bytes);
                assert_eq!(placed.ranks[1].fixed_state_bytes, 3 * 64 * 4);
                let no_mtp = qwen_cache_geometry_placed(&cfg, &owners, false, kv_format).unwrap();
                assert_eq!(placed.ranks[1], no_mtp.ranks[1]);
            }
        }
    }

    #[test]
    fn qwen_owner_segments_refuse_unsupported_topologies() {
        for owners in [vec![], vec![1], vec![0, 2], vec![0, 1, 0], vec![0, 1, 0, 1]] {
            assert!(qwen_graph_segments(&owners).is_none());
        }
    }

    #[test]
    fn qwen4_moe_graph_calibration_is_distinct_from_flashnext_and_fails_closed() {
        use cuteafd_loader_placement::{placement::graph_reserve::resolve_working_set, placement::graph_reserve::Error as ReserveError};
        // 40-layer Qwen4 MoE produces 41 segments (distinct from FlashNext's 48 -> 49).
        assert_eq!(qwen_graph_segments(&[0; 40]), Some(vec![41]));
        for cut in [1, 20, 39] {
            let owners: Vec<_> = (0..40).map(|layer| usize::from(layer >= cut)).collect();
            let segments = qwen_graph_segments(&owners).unwrap();
            assert_eq!(segments, vec![cut as u64 + 1, (40 - cut) as u64]);
            assert_eq!(segments.iter().sum::<u64>(), 41);
        }
        // Measured SM120 bootstrap mean is distinct from FlashNext's EXL3 constant.
        assert_eq!(QWEN4_MOE_GRAPH_BYTES_PER_GRAPH, 149_797);
        assert_ne!(QWEN4_MOE_GRAPH_BYTES_PER_GRAPH, QWEN_GRAPH_BYTES_PER_GRAPH);

        // Single0Spark and SingleSparks rank 0 resolve their calibrated SM120 working sets
        // (soft 134 MiB, growth headroom 4 MiB, hard 138 MiB), strictly distinct from FlashNext (126/8/134 MiB).
        for (key, expected_ws) in [
            (QwenGraphShapeKey::Single0Spark, MOE_SINGLE_WORKING_SET),
            (QwenGraphShapeKey::SingleSparks, MOE_SINGLE_SPARKS_WORKING_SET),
        ] {
            let ws = qwen4_moe_working_set(key, 0).expect("single rank 0 calibrated");
            assert_eq!(ws, expected_ws, "{key:?}");
            assert_ne!(ws, SINGLE_WORKING_SET, "{key:?}");
            assert_eq!((ws.w1, ws.step_growth, ws.capture_growth), (39_845_888, 8_388_608, 2_097_152), "{key:?}");
            let resolved = resolve_working_set(None, None, None, 0, ws).unwrap();
            assert_eq!(
                (resolved.base_bytes, resolved.growth_headroom, resolved.bytes, resolved.source),
                (134 << 20, Some(4 << 20), 138 << 20, "working-set reserve"),
                "{key:?}",
            );
            assert_eq!((resolved.base_bytes, resolved.bytes), (140_509_184, 144_703_488), "{key:?}");
            cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
                let live = qwen4_moe_resolve_reserve(key, 0).unwrap();
                assert_eq!(live, resolved, "{key:?}");
                let flash = qwen_resolve_reserve(key, 0).unwrap();
                assert_ne!(
                    (live.base_bytes, live.growth_headroom, live.bytes),
                    (flash.base_bytes, flash.growth_headroom, flash.bytes),
                    "{key:?}",
                );
            });
            // Explicit user total overrides keep the calibrated 4 MiB growth headroom;
            // working-set layouts reject extra keys.
            let user = resolve_working_set(Some("256MiB"), None, None, 0, ws).unwrap();
            assert_eq!((user.base_bytes, user.growth_headroom, user.bytes), (252 << 20, Some(4 << 20), 256 << 20), "{key:?}");
            assert_eq!(
                resolve_working_set(None, Some("16MiB"), None, 0, ws),
                Err(ReserveError::WorkingSetExtra { key: "GPU_GRAPH_RESERVE_EXTRA" }),
                "{key:?}",
            );
        }

        // Dual0Spark (#6820) and DualSparks (#6862) ranks 0 and 1 return their exact
        // per-rank measurements on the measured 12/28 cut and the cut-safe cross-census
        // upper bound (134/8/142 MiB) on any other cut or when cut is omitted, staying
        // strictly distinct from FlashNext (and DualSparks rank 0 distinct from Dual0Spark rank 0).
        for (key, measured_cut, expected_ws, expected_reserves) in [
            (
                QwenGraphShapeKey::Dual0Spark,
                QWEN4_MOE_DUAL_0SPARK_MEASURED_CUT,
                MOE_DUAL_MEASURED_CUT_12,
                [(104u64 << 20, 4u64 << 20, 108u64 << 20), (122u64 << 20, 8u64 << 20, 130u64 << 20)],
            ),
            (
                QwenGraphShapeKey::DualSparks,
                QWEN4_MOE_DUAL_SPARKS_MEASURED_CUT,
                MOE_DUAL_SPARKS_MEASURED_CUT_12,
                [(106u64 << 20, 8u64 << 20, 114u64 << 20), (122u64 << 20, 8u64 << 20, 130u64 << 20)],
            ),
        ] {
            for (rank, (expected_soft, expected_headroom, expected_hard)) in expected_reserves.into_iter().enumerate() {
                let dual_ws = qwen4_moe_working_set_for_cut(key, rank, Some(measured_cut))
                    .expect("dual measured cut=12 rank must be calibrated");
                assert_eq!(dual_ws, expected_ws[rank], "{key:?} rank {rank}");
                assert_ne!(dual_ws, qwen_working_set(key, rank).unwrap(), "{key:?} rank {rank}");
                let dual_res = resolve_working_set(None, None, None, rank, dual_ws).unwrap();
                assert_eq!(
                    (dual_res.base_bytes, dual_res.growth_headroom, dual_res.bytes, dual_res.source),
                    (expected_soft, Some(expected_headroom), expected_hard, "working-set reserve"),
                    "{key:?} rank {rank}",
                );
                let user = resolve_working_set(Some("256MiB"), None, None, rank, dual_ws).unwrap();
                assert_eq!(
                    (user.base_bytes, user.growth_headroom, user.bytes),
                    ((256u64 << 20) - expected_headroom, Some(expected_headroom), 256u64 << 20),
                    "{key:?} rank {rank}",
                );
                cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
                    let live = qwen4_moe_resolve_reserve_for_cut(key, rank, Some(measured_cut)).unwrap();
                    assert_eq!(live, dual_res, "{key:?} rank {rank}");
                    let flash = qwen_resolve_reserve(key, rank).unwrap();
                    assert_ne!(
                        (live.base_bytes, live.growth_headroom, live.bytes),
                        (flash.base_bytes, flash.growth_headroom, flash.bytes),
                        "{key:?} rank {rank}",
                    );
                    // Any non-12/28 cut or cut-unaware lookup uses the cut-safe upper bound (134/8/142 MiB).
                    for other_cut in [None, Some(1), Some(20), Some(28), Some(39)] {
                        let safe_ws = qwen4_moe_working_set_for_cut(key, rank, other_cut).unwrap();
                        assert_eq!(safe_ws, MOE_DUAL_ANY_CUT_WORKING_SET, "{key:?} rank {rank} cut {other_cut:?}");
                        let safe = qwen4_moe_resolve_reserve_for_cut(key, rank, other_cut).unwrap();
                        assert_eq!(
                            (safe.base_bytes, safe.growth_headroom, safe.bytes, safe.source),
                            (134 << 20, Some(8 << 20), 142 << 20, "working-set reserve"),
                            "{key:?} rank {rank} cut {other_cut:?}",
                        );
                    }
                    assert_eq!(
                        qwen4_moe_working_set(key, rank),
                        Some(MOE_DUAL_ANY_CUT_WORKING_SET),
                        "{key:?} rank {rank}",
                    );
                });
            }
        }
        // DualSparks rank 0 (#6862: 106/8/114 MiB) is strictly distinct from Dual0Spark rank 0 (#6820: 104/4/108 MiB).
        assert_ne!(MOE_DUAL_SPARKS_MEASURED_CUT_12[0], MOE_DUAL_MEASURED_CUT_12[0]);
        assert_eq!(
            (
                MOE_DUAL_SPARKS_MEASURED_CUT_12[0].w1,
                MOE_DUAL_SPARKS_MEASURED_CUT_12[0].step_growth,
                MOE_DUAL_SPARKS_MEASURED_CUT_12[0].capture_growth,
            ),
            (10_485_760, 6_291_456, 4_194_304),
        );
        assert_eq!(
            (
                MOE_DUAL_SPARKS_MEASURED_CUT_12[1].w1,
                MOE_DUAL_SPARKS_MEASURED_CUT_12[1].step_growth,
                MOE_DUAL_SPARKS_MEASURED_CUT_12[1].capture_growth,
            ),
            (27_262_976, 8_388_608, 4_194_304),
        );
        // MOE_DUAL_ANY_CUT_WORKING_SET dominates every component across all four SM120 censuses.
        for ws in [
            MOE_SINGLE_WORKING_SET,
            MOE_SINGLE_SPARKS_WORKING_SET,
            MOE_DUAL_MEASURED_CUT_12[0],
            MOE_DUAL_MEASURED_CUT_12[1],
            MOE_DUAL_SPARKS_MEASURED_CUT_12[0],
            MOE_DUAL_SPARKS_MEASURED_CUT_12[1],
        ] {
            assert!(MOE_DUAL_ANY_CUT_WORKING_SET.w1 >= ws.w1);
            assert!(MOE_DUAL_ANY_CUT_WORKING_SET.step_growth >= ws.step_growth);
            assert!(MOE_DUAL_ANY_CUT_WORKING_SET.capture_growth >= ws.capture_growth);
        }

        // Out-of-range coordinator ranks across all four shapes fail closed with Uncalibrated.
        for (key, rank) in [
            (QwenGraphShapeKey::Single0Spark, 1),
            (QwenGraphShapeKey::SingleSparks, 1),
            (QwenGraphShapeKey::Dual0Spark, 2),
            (QwenGraphShapeKey::DualSparks, 2),
        ] {
            for cut in [None, Some(12)] {
                assert_eq!(qwen4_moe_working_set_for_cut(key, rank, cut), None, "{key:?} rank {rank} cut {cut:?}");
                let err = qwen4_moe_resolve_reserve_for_cut(key, rank, cut).unwrap_err();
                assert_eq!(err, crate::serving_capacity::GraphCensusError::Uncalibrated { key, rank }, "{key:?} rank {rank} cut {cut:?}");
                let err = err.to_string();
                assert!(err.contains("Qwen4 MoE") && err.contains("uncalibrated"), "{err}");
            }
            assert_eq!(qwen4_moe_working_set(key, rank), None, "{key:?} rank {rank}");
            assert_eq!(
                qwen4_moe_resolve_reserve(key, rank),
                Err(crate::serving_capacity::GraphCensusError::Uncalibrated { key, rank }),
            );
        }
    }

    #[test]
    fn qwen4_moe_trial_reserve_bounds_cap_and_shape_and_preserves_calibration_boundaries() {
        for (key, rank) in [
            (QwenGraphShapeKey::Single0Spark, 0usize),
            (QwenGraphShapeKey::SingleSparks, 0),
            (QwenGraphShapeKey::Dual0Spark, 0),
            (QwenGraphShapeKey::Dual0Spark, 1),
            (QwenGraphShapeKey::DualSparks, 0),
            (QwenGraphShapeKey::DualSparks, 1),
        ] {
            for cap in [1u64, 512 << 20, 2 << 30, QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX] {
                let resolved = qwen4_moe_resolve_trial_reserve(key, rank, cap).unwrap();
                assert_eq!(resolved.bytes, cap, "{key:?} rank {rank}");
                assert_eq!(resolved.base_bytes, cap, "{key:?} rank {rank}");
                assert_eq!(resolved.effective_extra_bytes, 0, "{key:?} rank {rank}");
                assert_eq!(resolved.growth_headroom, None, "{key:?} rank {rank}");
                assert_eq!(resolved.source, "golden graph-census trial cap", "{key:?} rank {rank}");
                // Trial cap never mutates the calibrated table across any of the four shapes
                // or weakens fail-closed out-of-range rank checks.
                assert_eq!(qwen4_moe_working_set(QwenGraphShapeKey::Single0Spark, 0), Some(MOE_SINGLE_WORKING_SET));
                assert_eq!(qwen4_moe_working_set(QwenGraphShapeKey::SingleSparks, 0), Some(MOE_SINGLE_SPARKS_WORKING_SET));
                for (dual_key, cut, expected_pair) in [
                    (QwenGraphShapeKey::Dual0Spark, QWEN4_MOE_DUAL_0SPARK_MEASURED_CUT, MOE_DUAL_MEASURED_CUT_12),
                    (QwenGraphShapeKey::DualSparks, QWEN4_MOE_DUAL_SPARKS_MEASURED_CUT, MOE_DUAL_SPARKS_MEASURED_CUT_12),
                ] {
                    assert_eq!(
                        qwen4_moe_working_set_for_cut(dual_key, 0, Some(cut)),
                        Some(expected_pair[0]),
                    );
                    assert_eq!(
                        qwen4_moe_working_set_for_cut(dual_key, 1, Some(cut)),
                        Some(expected_pair[1]),
                    );
                    assert_eq!(
                        qwen4_moe_working_set(dual_key, 0),
                        Some(MOE_DUAL_ANY_CUT_WORKING_SET),
                    );
                    assert_eq!(
                        qwen4_moe_working_set(dual_key, 1),
                        Some(MOE_DUAL_ANY_CUT_WORKING_SET),
                    );
                }
                for (bad_key, bad_rank) in [
                    (QwenGraphShapeKey::Single0Spark, 1),
                    (QwenGraphShapeKey::SingleSparks, 1),
                    (QwenGraphShapeKey::Dual0Spark, 2),
                    (QwenGraphShapeKey::DualSparks, 2),
                ] {
                    assert_eq!(qwen4_moe_working_set(bad_key, bad_rank), None);
                    assert_eq!(
                        qwen4_moe_resolve_reserve(bad_key, bad_rank),
                        Err(crate::serving_capacity::GraphCensusError::Uncalibrated { key: bad_key, rank: bad_rank }),
                    );
                }
            }
            // Fail closed on 0 or > 4 GiB for every trial-eligible (shape, rank).
            for bad_cap in [0u64, QWEN4_MOE_GRAPH_CENSUS_TRIAL_CAP_MAX + 1, 8 << 30] {
                let err = qwen4_moe_resolve_trial_reserve(key, rank, bad_cap).unwrap_err();
                assert!(matches!(err, crate::serving_capacity::GraphCensusError::Reserve { .. }), "{key:?} rank {rank} cap {bad_cap}: {err}");
            }
        }
        // Fail closed on out-of-range coordinator ranks across all four shapes.
        for (key, rank) in [
            (QwenGraphShapeKey::Single0Spark, 1),
            (QwenGraphShapeKey::SingleSparks, 1),
            (QwenGraphShapeKey::Dual0Spark, 2),
            (QwenGraphShapeKey::DualSparks, 2),
        ] {
            let err = qwen4_moe_resolve_trial_reserve(key, rank, 1 << 30).unwrap_err();
            assert!(matches!(err, crate::serving_capacity::GraphCensusError::Reserve { .. }), "{key:?} rank {rank}: {err}");
        }
    }
}

/// Partition the authoritative cache geometry by whole-layer owner, while
/// retaining logical global unit ids. Commit tables exist on each owner;
/// the deferred MTP id buffer and MTP pools remain on the head's owner0.
pub fn qwen_cache_geometry_placed(cfg: &crate::families::qwen4::Qwen4Config, owners: &[usize], mtp: bool,
    kv_format: cuteafd_core::GqaRowServingLayout)
    -> anyhow::Result<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry> {
    qwen_cache_geometry_placed_rows(cfg, owners, mtp, kv_format, QWEN_DECODE_ROWS)
}

pub fn qwen_cache_geometry_placed_rows(cfg: &crate::families::qwen4::Qwen4Config, owners: &[usize], mtp: bool,
    kv_format: cuteafd_core::GqaRowServingLayout, decode_rows: usize)
    -> anyhow::Result<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry> {
    qwen_cache_geometry_placed_rows_inner(cfg, owners, mtp, kv_format, decode_rows, false)
}

/// Crate-private BMS candidate placed geometry admitting rotated `i4mr` while keeping `i8:i4mr` fail-closed.
pub fn qwen_cache_geometry_placed_rows_bms_candidate(cfg: &crate::families::qwen4::Qwen4Config, owners: &[usize], mtp: bool,
    kv_format: cuteafd_core::GqaRowServingLayout, decode_rows: usize)
    -> anyhow::Result<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry> {
    qwen_cache_geometry_placed_rows_inner(cfg, owners, mtp, kv_format, decode_rows, true)
}

fn qwen_cache_geometry_placed_rows_inner(cfg: &crate::families::qwen4::Qwen4Config, owners: &[usize], mtp: bool,
    kv_format: cuteafd_core::GqaRowServingLayout, decode_rows: usize, allow_rotated_i4mr: bool)
    -> anyhow::Result<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry> {
    use cuteafd_loader_placement::{serving_capacity::KvPlacement, serving_capacity::RankCacheGeometry};
    let segments = qwen_graph_segments(owners).ok_or_else(|| anyhow::anyhow!("invalid Qwen cache owners"))?;
    anyhow::ensure!(owners.len() <= cfg.layers, "Qwen cache owner count exceeds the backbone");
    let cap = crate::families::qwen4::decode_capacity(decode_rows) as u64;
    let rows_fn = if allow_rotated_i4mr {
        crate::serving_capacity::qwen_cache_geometry_rows_bms_candidate
    } else {
        crate::serving_capacity::qwen_cache_geometry_rows
    };
    let mut geometry = rows_fn(cfg, owners.len(), mtp, kv_format, decode_rows)?;
    if segments.len() == 1 { return Ok(geometry); }
    let mut ranks = vec![RankCacheGeometry::default(); 2];
    let mut previous = RankCacheGeometry::default();
    let add = |dst: &mut u64, bytes: u64| -> anyhow::Result<()> {
        *dst = dst.checked_add(bytes).ok_or_else(|| anyhow::anyhow!("Qwen owner cache overflow"))?;
        Ok(())
    };
    for (layer, &owner) in owners.iter().enumerate() {
        let current = rows_fn(cfg, layer + 1, false, kv_format, decode_rows)?.ranks[0];
        let rank = &mut ranks[owner];
        add(&mut rank.persistent_unit_bytes, current.persistent_unit_bytes - previous.persistent_unit_bytes)?;
        add(&mut rank.active_state_per_sequence_bytes,
            current.active_state_per_sequence_bytes - previous.active_state_per_sequence_bytes)?;
        add(&mut rank.retained_mark_bytes, current.retained_mark_bytes - previous.retained_mark_bytes)?;
        add(&mut rank.speculative_replay_bytes, current.speculative_replay_bytes - previous.speculative_replay_bytes)?;
        previous = current;
    }
    let all = geometry.ranks[0];
    add(&mut ranks[0].persistent_unit_bytes, all.persistent_unit_bytes - previous.persistent_unit_bytes)?;
    add(&mut ranks[0].active_state_per_sequence_bytes,
        all.active_state_per_sequence_bytes - previous.active_state_per_sequence_bytes)?;
    add(&mut ranks[0].retained_mark_bytes, all.retained_mark_bytes - previous.retained_mark_bytes)?;
    ranks[0].pool_metadata_unit_bytes = all.pool_metadata_unit_bytes;
    ranks[0].fixed_state_bytes = all.fixed_state_bytes;
    ranks[1].fixed_state_bytes = 3 * cap * 4;
    geometry.placement = KvPlacement::PartitionedLayers;
    geometry.ranks = ranks;
    Ok(geometry)
}

/// Each physical request of one Qwen step workspace. The typed groups
/// mirror WorkspaceFactory's retained allocations and keep maps/scratch
/// separate from the router and activation aggregate payload owners.
pub struct QwenWorkspaceRequests {
    pub activation: Vec<u64>,
    pub router_sampler: Vec<u64>,
    pub program_scratch: u64,
    pub index_scratch: u64,
    pub record_map: u64,
    pub pool_map: u64,
}

impl QwenWorkspaceRequests {
    /// Every physical request except the pool-scaled record/pool page maps, for
    /// callers that model `record-page-map` and `pool-page-map` as separate page curves.
    pub fn non_table_requests(&self) -> Vec<u64> {
        self.activation.iter().chain(&self.router_sampler).copied()
            .chain([self.program_scratch, self.index_scratch]).collect()
    }

    pub fn non_table_bytes(&self) -> u64 {
        self.activation.iter().chain(&self.router_sampler).sum::<u64>()
            + self.program_scratch + self.index_scratch
    }

    /// Every physical request, for one aggregate owner whose payload is `bytes()`.
    pub fn requests(&self) -> Vec<u64> {
        self.activation.iter().chain(&self.router_sampler).copied()
            .chain([self.program_scratch, self.index_scratch, self.record_map, self.pool_map]).collect()
    }

    pub fn bytes(&self) -> u64 {
        self.activation.iter().chain(&self.router_sampler).sum::<u64>()
            + self.program_scratch + self.index_scratch + self.record_map + self.pool_map
    }
}

/// Every buffer has a 256-byte allocation minimum. The maps grow with the
/// record pool; decode has one map row per step row.
#[allow(clippy::too_many_arguments)]
pub fn qwen_workspace_requests(cfg: &crate::families::qwen4::Qwen4Config, t: u64, decode: bool, logit_rows: u64,
    pages: u64, mapped_ple_row_bytes: Option<u64>, scratch: u64, topk_scratch: u64) -> QwenWorkspaceRequests {
    workspace_requests(cfg, t, t, decode, logit_rows, pages, mapped_ple_row_bytes, scratch, topk_scratch, false)
}

/// The slot-owned planes of one step workspace at `rows`: the two hyper-connection streams,
/// the injection row, `x`, `delta`, `shared`, and the per-slot mapped PLE gather ring.
/// A unit prefill slot sizes these at its whole span, every other plane at the unit rows.
pub struct QwenSlotPlanes {
    pub streams: [u64; 2],
    pub inject: u64,
    pub x: u64,
    pub delta: u64,
    pub shared: u64,
    pub ple_ring: Option<u64>,
}

impl QwenSlotPlanes {
    pub fn new(cfg: &crate::families::qwen4::Qwen4Config, rows: u64, mapped_ple_row_bytes: Option<u64>) -> Self {
        let a = |bytes: u64| bytes.max(256);
        let h = cfg.hidden as u64;
        let stream = a(rows * 4 * h * 2);
        Self { streams: [stream, stream], inject: a(rows * 4 * 2), x: a(rows * h * 2), delta: a(rows * h * 2),
            shared: a(rows * h * 2),
            ple_ring: mapped_ple_row_bytes.map(|width| a(rows * cfg.ple_rows() as u64 * width)) }
    }

    pub fn bytes(&self) -> u64 {
        self.streams.iter().sum::<u64>() + self.inject + self.x + self.delta + self.shared + self.ple_ring.unwrap_or(0)
    }
}

/// `qwen_workspace_requests` with its slot-owned planes sized at `slot_rows`. `heads`: the workspace also
/// holds this GPU's FP32 attention partial and its MoE payload, and `shared` is an FP32 partial.
#[allow(clippy::too_many_arguments)]
fn workspace_requests(cfg: &crate::families::qwen4::Qwen4Config, t: u64, slot_rows: u64, decode: bool,
    logit_rows: u64, pages: u64, mapped_ple_row_bytes: Option<u64>, scratch: u64, topk_scratch: u64, heads_split: bool)
    -> QwenWorkspaceRequests {
    use crate::families::qwen4::head_split::{ATTENTION_LINK_BYTES, MOE_LINK_BYTES};
    let a = |bytes: u64| bytes.max(256);
    let mut slot = QwenSlotPlanes::new(cfg, slot_rows, mapped_ple_row_bytes);
    if heads_split { slot.shared = a(slot_rows * cfg.hidden as u64 * 4); }
    let h = cfg.hidden as u64;
    let table_rows = if decode { t } else { 1 };
    let pool_pages = pages / QWEN_UNIT_PAGES as u64;
    let ple_rows = cfg.ple_rows() as u64;
    let (heads, hd) = (cfg.heads as u64, cfg.head_dim as u64);
    let blocks = (cfg.index_budget / 4) as u64;
    let topk = cfg.topk as u64;
    let mut activation = vec![slot.streams[0], slot.streams[1], slot.inject, slot.x, slot.delta, slot.shared,
        a(t * h * 2), a(t * 8), a(t * 12), a(t * 12), a(t * 8), a(t * 4), a(t * 4), a(t * 8),
        a((t * 4).max(crate::families::qwen4::index_metadata_minimum(decode) as u64)),
        a(t * ple_rows * 8),
        a(t * heads * hd * 2), a(t * heads * hd * 2), a(t * cfg.index_heads as u64 * 128 * 2), a(t * heads * hd * 2),
        a(t * blocks * 4), a(t * 2112 * 4), a(t * 4)];
    if !decode { activation.push(a(t * 4)); }
    if decode && cfg.architecture == crate::families::qwen4::config::Qwen4Architecture::Moe {
        // The next attention site's normed streams, `add_post_norm` to `hc_normed` (#552 stage 3).
        activation.push(a(t * 4 * h * 2));
    }
    if let Some(ring) = slot.ple_ring {
        activation.extend([a(t * ple_rows * 8), ring]);
    }
    if heads_split { activation.extend([ATTENTION_LINK_BYTES, MOE_LINK_BYTES].map(|width| a(slot_rows * h * width))); }
    QwenWorkspaceRequests {
        activation,
        router_sampler: vec![a(logit_rows * cfg.vocab_size as u64 * 4), a(t * cfg.experts as u64 * 4),
            a(t * topk * 4), a(t * topk * 4), a(t * (h + h / 32)), a(t * 4),
            a(logit_rows * 8), a(t * 4), a(logit_rows * 8), 4 << 20],
        program_scratch: a(scratch),
        index_scratch: a(topk_scratch),
        record_map: a(table_rows * pages * 4),
        pool_map: a(table_rows * pool_pages * 4),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn qwen_workspace_bytes(cfg: &crate::families::qwen4::Qwen4Config, t: u64, decode: bool, logit_rows: u64,
    pages: u64, mapped_ple_row_bytes: Option<u64>, scratch: u64, topk_scratch: u64) -> u64 {
    qwen_workspace_requests(cfg, t, decode, logit_rows, pages, mapped_ple_row_bytes, scratch, topk_scratch).bytes()
}

/// Unit-owned live rows (including per-slot device PLE gather ring) plus
/// hook-local scratch; retained terminal rows feed the canonical MTP without
/// keeping a whole span of every intermediate plane.
pub fn qwen_unit_workspace_bytes(cfg: &crate::families::qwen4::Qwen4Config, shape: cuteafd_loader_placement::serving_capacity::PrefillShape,
    terminal_rows: u64, logit_rows: u64, mapped: Option<u64>, scratch: u64, topk: u64) -> u64 {
    let unit = shape.unit_rows;
    let h = cfg.hidden as u64;
    let slot_bytes = |rows: u64| QwenSlotPlanes::new(cfg, rows, mapped).bytes();
    qwen_workspace_bytes(cfg, unit, false, logit_rows, 0, mapped, scratch, topk)
        - slot_bytes(unit) + slot_bytes(shape.slot_rows()) + terminal_rows * 4 * h * 2
}

/// Each physical request of the step workspace one Qwen4 MoE slot allocates
/// (`engine.rs` `WorkspaceFactory::create`), summing exactly to the planes
/// `qwen_workspace_bytes` (single-wave decode or prefill) or
/// `qwen_unit_workspace_bytes` (multi-wave or terminal-retaining unit prefill) prices.
/// A unit slot sizes its slot-owned planes (the two hyper-connection streams, the
/// injection row, `x`, `delta`, `shared` and the per-slot PLE gather ring) at
/// `unit_rows * waves`; `terminal_rows` adds the retained MTP terminal streams.
#[allow(clippy::too_many_arguments)]
pub fn qwen_step_workspace_requests(cfg: &crate::families::qwen4::Qwen4Config, rows: u64, waves: u64,
    decode: bool, terminal_rows: u64, mapped: Option<u64>, scratch: u64, topk: u64) -> QwenWorkspaceRequests {
    step_workspace_requests(cfg, rows, waves, decode, terminal_rows, mapped, scratch, topk, false)
}

/// [`qwen_step_workspace_requests`] for one GPU of `ATTENTION_PLACEMENT=heads`: widens `shared`
/// to FP32 and adds the FP32 attention partial and BF16 MoE payload planes.
#[allow(clippy::too_many_arguments)]
pub fn qwen_step_workspace_requests_heads(cfg: &crate::families::qwen4::Qwen4Config, rows: u64, waves: u64,
    decode: bool, terminal_rows: u64, mapped: Option<u64>, scratch: u64, topk: u64) -> QwenWorkspaceRequests {
    step_workspace_requests(cfg, rows, waves, decode, terminal_rows, mapped, scratch, topk, true)
}

#[allow(clippy::too_many_arguments)]
fn step_workspace_requests(cfg: &crate::families::qwen4::Qwen4Config, rows: u64, waves: u64, decode: bool, terminal_rows: u64,
    mapped: Option<u64>, scratch: u64, topk: u64, heads_split: bool) -> QwenWorkspaceRequests {
    let h = cfg.hidden as u64;
    let slot_rows = if !decode && (waves > 1 || terminal_rows > 0) {
        cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: rows, waves }.slot_rows()
    } else { rows };
    let mut requests = workspace_requests(cfg, rows, slot_rows, decode, if decode { rows } else { 1 }, 0, mapped,
        scratch, topk, heads_split);
    if terminal_rows > 0 {
        requests.activation.push(terminal_rows * 4 * h * 2);
    }
    requests
}

/// The largest scratch among the programs one Qwen step launches at `cap`
/// (`m64` / `m128` / `m4096`), and the index top-k scratch, from the program manifest.
pub fn qwen_step_scratch(manifest: &serde_json::Value, decode: bool, ple_fp8: bool,
    kv_format: cuteafd_core::GqaRowServingLayout) -> (u64, u64) {
    qwen_step_scratch_rows(manifest, decode, QWEN_DECODE_ROWS, ple_fp8, kv_format)
}

pub fn qwen_step_scratch_rows(manifest: &serde_json::Value, decode: bool, decode_rows: usize, ple_fp8: bool,
    kv_format: cuteafd_core::GqaRowServingLayout) -> (u64, u64) {
    qwen_step_scratch_for_ple(manifest, decode, decode_rows, Some(ple_fp8), kv_format, StepPrograms::Whole)
}

/// Which attention, GDN and shared-expert programs one step workspace's scratch serves.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StepPrograms {
    Whole,
    Half,
    /// GPU 0's halves and the whole MTP layer.
    HalfAndMtp,
}

fn qwen_step_scratch_for_ple(manifest: &serde_json::Value, decode: bool, decode_rows: usize, ple_fp8: Option<bool>,
    kv_format: cuteafd_core::GqaRowServingLayout, programs: StepPrograms) -> (u64, u64) {
    let cap = if !decode { "m4096" } else if decode_rows <= QWEN_DECODE_ROWS { "m64" } else { "m128" };
    let suffix = kv_format.program_suffix();
    let scratch = |name: &str| manifest["programs"].as_array().into_iter().flatten()
        .find(|p| p["name"] == name).and_then(|p| p["scratch_bytes_at_capacity"]["scratch"].as_u64()).unwrap_or(0);
    let mut names: Vec<String> = ["qwen4_hc_pre", "qwen4_hc_post_pre", "qwen4_head", "qwen4_mtp_feedback"].map(Into::into).to_vec();
    if programs != StepPrograms::Half {
        names.extend(["qwen4_shared".into(), format!("qwen4_gdn_{cap}"), format!("qwen4_attn_projection_{cap}"),
            format!("qwen4_gdn_w8_{cap}"), format!("qwen4_attn_projection_w8_{cap}"), format!("qwen4_attn_o_w8_{cap}"),
            format!("qwen4_sparse_gqa{suffix}_{cap}"), format!("qwen4_attn_o_{cap}")]);
    }
    if programs != StepPrograms::Whole { names.extend(crate::families::qwen4::head_split::programs(kv_format)
        .into_iter().filter(|name| !name.ends_with(if decode { "_m4096" } else { "_m64" }))); }
    if let Some(fp8) = ple_fp8 {
        names.push(crate::families::qwen4::flash_ple_program(fp8, decode).into());
    }
    (names.iter().map(|n| scratch(n)).max().unwrap_or(0), scratch(&format!("qwen4_index_topk_{cap}")))
}

/// Qwen's KV admission inputs, shared by serve-qwen4 and `cuteafd plan`:
/// pool bytes per token and every byte the coordinator GPU still allocates
/// beside the pool after its weights, PLE table and resident experts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QwenAdmission {
    pub per_token: u64,
    /// (category, group, bytes): step workspaces, state, replay, marks,
    /// probe logits, lazily loaded experts.
    pub items: Vec<(cuteafd_core::memory_layout::Category, &'static str, u64)>,
    /// Kept free: allocator slack and growth (`max(--headroom, 3 GiB)`).
    pub headroom: u64,
}

impl QwenAdmission {
    pub fn fixed(&self) -> u64 { self.items.iter().map(|i| i.2).sum::<u64>() + self.headroom }
}

pub struct QwenAdmissionInputs<'a> {
    pub cfg: &'a crate::families::qwen4::Qwen4Config,
    pub layers: usize,
    pub mtp: bool,
    pub kv_format: cuteafd_core::GqaRowServingLayout,
    pub manifest: Option<&'a serde_json::Value>,
    pub prefill_rows: u64,
    pub prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
    pub slots: u64,
    pub mark_bytes: u64,
    /// Mapped PLE table: row bytes and whether rows are FP8.
    pub ple: Option<(u64, bool)>,
    /// Lazily loaded EXL3 expert window (peak), 0 when experts are resident.
    pub future_expert_bytes: u64,
    pub headroom: u64,
    /// Admitted decode/verify row budget (`64` or `128`).
    pub decode_rows: usize,
}

impl QwenAdmissionInputs<'_> {
    pub fn decode_capacity(&self) -> usize {
        crate::families::qwen4::decode_capacity(if self.decode_rows == 0 { QWEN_DECODE_ROWS } else { self.decode_rows })
    }
}

/// The physical requests of each step workspace `qwen_admission` charges, keyed
/// by its item group. The admission prices each of these items as the sum of
/// its requests, so an aggregate owner's SM120 backing reads this same list.
pub fn qwen_admission_step_requests(inputs: &QwenAdmissionInputs<'_>) -> Vec<(&'static str, QwenWorkspaceRequests)> {
    let decode_rows = inputs.decode_capacity();
    let mapped = inputs.ple.map(|p| p.0);
    let ple_fp8 = inputs.ple.is_some_and(|p| p.1);
    let scratch = |decode: bool, ple: Option<bool>| inputs.manifest
        .map_or((0, 0), |m| qwen_step_scratch_for_ple(m, decode, decode_rows, ple, inputs.kv_format, StepPrograms::Whole));
    let step = |rows: u64, waves: u64, decode: bool, terminal: u64, mapped: Option<u64>, ple_fp8: bool| {
        let (scratch, topk) = scratch(decode, mapped.map(|_| ple_fp8));
        qwen_step_workspace_requests(inputs.cfg, rows, waves, decode, terminal, mapped, scratch, topk)
    };
    // Page tables follow the pool (`per_token`), so every map here is its 256 B minimum.
    let mut steps = vec![("decode step", step(decode_rows as u64, 1, true, 0, mapped, ple_fp8))];
    match inputs.prefill_shape {
        Some(shape) => {
            let terminal = if inputs.mtp { inputs.prefill_rows } else { 0 };
            steps.push(("prefill step", step(shape.unit_rows, shape.waves, false, terminal, mapped, ple_fp8)));
            if inputs.mtp {
                // Native MTP layer 0 never executes PLE; omit unused PLE gather ring and scratch.
                steps.push(("prefill MTP step", step(shape.unit_rows, 1, false, 0, None, false)));
            }
        }
        None => steps.push(("prefill step", step(inputs.prefill_rows.max(1), 1, false, 0, mapped, ple_fp8))),
    }
    steps
}

/// [`qwen_admission_step_requests`] of one GPU of the head split; `inputs` carry that GPU's MTP, PLE and
/// manifest and the whole model's geometry. The MTP layer keeps its whole width, so a workspace it shares
/// with the target (decode, and prefill without units) has whole attention planes.
pub fn qwen_heads_step_requests(inputs: &QwenAdmissionInputs<'_>) -> anyhow::Result<Vec<(&'static str, QwenWorkspaceRequests)>> {
    let (whole, half) = (inputs.cfg, inputs.cfg.tp2_half()?);
    let decode_rows = inputs.decode_capacity();
    let scratch = |decode: bool, ple: Option<bool>, programs| inputs.manifest
        .map_or((0, 0), |m| qwen_step_scratch_for_ple(m, decode, decode_rows, ple, inputs.kv_format, programs));
    let target = |rows: u64, waves: u64, decode: bool, terminal: u64, with_mtp: bool| {
        let (cfg, programs) = if with_mtp { (whole, StepPrograms::HalfAndMtp) } else { (&half, StepPrograms::Half) };
        let (bytes, topk) = scratch(decode, inputs.ple.map(|p| p.1), programs);
        step_workspace_requests(cfg, rows, waves, decode, terminal, inputs.ple.map(|p| p.0), bytes, topk, true)
    };
    let mut steps = vec![("decode step", target(decode_rows as u64, 1, true, 0, inputs.mtp))];
    match inputs.prefill_shape {
        Some(shape) => {
            steps.push(("prefill step", target(shape.unit_rows, shape.waves, false, if inputs.mtp { inputs.prefill_rows } else { 0 }, false)));
            if inputs.mtp {
                let (bytes, topk) = scratch(false, None, StepPrograms::Whole);
                steps.push(("prefill MTP step", qwen_step_workspace_requests(whole, shape.unit_rows, 1, false, 0, None, bytes, topk)));
            }
        }
        None => steps.push(("prefill step", target(inputs.prefill_rows.max(1), 1, false, 0, inputs.mtp))),
    }
    Ok(steps)
}

pub fn qwen_admission(inputs: &QwenAdmissionInputs<'_>) -> Result<QwenAdmission, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
    qwen_admission_inner(inputs, false)
}

/// Crate-private BMS candidate admission admitting rotated `i4mr` while keeping `i8:i4mr` fail-closed.
pub fn qwen_admission_bms_candidate(inputs: &QwenAdmissionInputs<'_>) -> Result<QwenAdmission, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
    qwen_admission_inner(inputs, true)
}

fn qwen_admission_inner(inputs: &QwenAdmissionInputs<'_>, allow_rotated_i4mr: bool) -> Result<QwenAdmission, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
    use cuteafd_core::memory_layout::Category;
    let decode_rows = inputs.decode_capacity();
    let geometry = if allow_rotated_i4mr {
        crate::serving_capacity::qwen_cache_geometry_rows_bms_candidate(inputs.cfg, inputs.layers, inputs.mtp, inputs.kv_format, decode_rows)?
    } else {
        crate::serving_capacity::qwen_cache_geometry_rows(inputs.cfg, inputs.layers, inputs.mtp, inputs.kv_format, decode_rows)?
    };
    let rank = &geometry.ranks[0];
    let unit = geometry.logical_unit_rows;
    // Prefill owns one page table and decode one per row, each with four
    // record page ids plus one pool page id per allocation unit.
    let separate_mtp = inputs.prefill_shape.is_some() && inputs.mtp;
    let tables_per_unit = (1 + decode_rows as u64 + u64::from(separate_mtp)) * 5 * 4;
    let per_token = (rank.persistent_unit_bytes + rank.pool_metadata_unit_bytes + tables_per_unit).div_ceil(unit);
    let steps = qwen_admission_step_requests(inputs);
    let workspace = |group: &str| steps.iter().find(|(name, _)| *name == group).map_or(0, |(_, step)| step.bytes());
    let items = vec![
        (Category::Workspace, "decode step", workspace("decode step")),
        (Category::Workspace, "prefill step", workspace("prefill step")),
        (Category::Workspace, "prefill MTP step", workspace("prefill MTP step")),
        (Category::Kv, "state", rank.active_state_per_sequence_bytes * inputs.slots + rank.fixed_state_bytes
            + rank.speculative_replay_bytes),
        (Category::Prefix, "marks", inputs.mark_bytes),
        (Category::Experts, "lazy EXL3 window", inputs.future_expert_bytes),
    ].into_iter().filter(|i| i.2 > 0).collect();
    Ok(QwenAdmission { per_token, items, headroom: inputs.headroom })
}

#[cfg(test)]
mod tests {
    use crate::serving_capacity::qwen_step_scratch;
    use cuteafd_core::GqaRowServingLayout;

    #[test]
    fn serving_head_charge_remains_one_prefill_and_64_decode_rows() {
        use crate::{serving_capacity::qwen_admission, serving_capacity::qwen_workspace_bytes, serving_capacity::QwenAdmissionInputs};
        let cfg = crate::families::qwen4::Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(48)).unwrap();
        for rows in [64, 512, 4096, 8256] {
            let admission = qwen_admission(&QwenAdmissionInputs {
                cfg: &cfg, layers: 48, mtp: false, kv_format: GqaRowServingLayout::Fp8,
                manifest: None, prefill_rows: rows, prefill_shape: None, slots: 8,
                mark_bytes: 0, ple: None, future_expert_bytes: 0, headroom: 0, decode_rows: 64,
            }).unwrap();
            for (name, capacity, decode, head_rows) in [
                ("prefill step", rows, false, 1), ("decode step", 64, true, 64),
            ] {
                let actual = admission.items.iter().find(|item| item.1 == name).unwrap().2;
                assert_eq!(actual, qwen_workspace_bytes(&cfg, capacity, decode, head_rows, 0, None, 0, 0));
            }
        }
    }

    #[test]
    fn unit_workspace_scales_only_live_planes_and_retained_terminal_rows() {
        use crate::{serving_capacity::qwen_unit_workspace_bytes, serving_capacity::qwen_workspace_bytes};
        use cuteafd_loader_placement::serving_capacity::PrefillShape;
        let cfg = crate::families::qwen4::Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(48)).unwrap();
        let h = cfg.hidden as u64;
        let ple_rows = cfg.ple_rows() as u64;
        for mapped in [None, Some(160u64)] {
            for rows in [512, 1024, 2048, 2752, 4096] {
                let base = qwen_workspace_bytes(&cfg, rows, false, 1, 0, mapped, 12345, 6789);
                let extra_slot = rows * (2 * 4 * h * 2 + 4 * 2 + 3 * h * 2 + mapped.map_or(0, |w| ple_rows * w));
                for waves in 1..=4 {
                    let shape = PrefillShape { unit_rows: rows, waves }.validate().unwrap();
                    let slot_bytes = qwen_unit_workspace_bytes(&cfg, shape, 0, 1, mapped, 12345, 6789);
                    assert_eq!(slot_bytes, base + (waves - 1) * extra_slot);
                    for terminal in [4096, shape.slot_rows(), 16384] {
                        assert_eq!(qwen_unit_workspace_bytes(&cfg, shape, terminal, 1, mapped, 12345, 6789),
                            slot_bytes + terminal * 4 * h * 2);
                    }
                }
            }
        }
        assert_eq!(cuteafd_loader_placement::serving_capacity::prefill_return_bytes(2, 2048, 4, 2048), 4
            * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(2 * 2048 * 2048 * 2).unwrap());
    }

    /// The unit-prefill step requests resize exactly the named slot planes, whatever their
    /// position: against single-wave requests, the planes that change are the unit-row slot
    /// planes going out and the span-row slot planes coming in, and the total matches the
    /// independently derived per-wave slot growth. A request reorder that resized another
    /// plane would change these multisets.
    #[test]
    fn unit_step_requests_resize_only_the_named_slot_planes() {
        use crate::{serving_capacity::qwen_step_workspace_requests, serving_capacity::qwen_unit_workspace_bytes, serving_capacity::qwen_workspace_bytes, serving_capacity::QwenSlotPlanes};
        use cuteafd_loader_placement::serving_capacity::PrefillShape;
        use std::collections::BTreeMap;
        let cfg = crate::families::qwen4::Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json")).unwrap()).unwrap();
        let (h, ple_rows) = (cfg.hidden as u64, cfg.ple_rows() as u64);
        let counts = |values: &[u64]| values.iter().fold(BTreeMap::<u64, i64>::new(), |mut map, &value| {
            *map.entry(value).or_default() += 1; map });
        let planes = |slot: &QwenSlotPlanes| [&slot.streams[..], &[slot.inject, slot.x, slot.delta, slot.shared],
            slot.ple_ring.as_slice()].concat();
        for mapped in [None, Some(160u64)] {
            for rows in [64u64, 2048, 2752, 4096] {
                let single = qwen_step_workspace_requests(&cfg, rows, 1, false, 0, mapped, 12345, 6789);
                let base = qwen_workspace_bytes(&cfg, rows, false, 1, 0, mapped, 12345, 6789);
                assert_eq!(single.bytes(), base);
                let extra_slot = rows * (2 * 4 * h * 2 + 4 * 2 + 3 * h * 2 + mapped.map_or(0, |w| ple_rows * w));
                for waves in 1..=4u64 {
                    for terminal in [0, rows * waves] {
                        if waves == 1 && terminal == 0 { continue; }
                        let shape = PrefillShape { unit_rows: rows, waves };
                        let step = qwen_step_workspace_requests(&cfg, rows, waves, false, terminal, mapped, 12345, 6789);
                        let mut activation = step.activation.clone();
                        if terminal > 0 {
                            assert_eq!(activation.pop(), Some(terminal * 4 * h * 2), "terminal streams come last");
                        }
                        assert_eq!(activation.len(), single.activation.len());
                        let mut delta = counts(&activation);
                        for (value, count) in counts(&single.activation) {
                            *delta.entry(value).or_default() -= count;
                        }
                        delta.retain(|_, count| *count != 0);
                        let mut expected = counts(&planes(&QwenSlotPlanes::new(&cfg, shape.slot_rows(), mapped)));
                        for (value, count) in counts(&planes(&QwenSlotPlanes::new(&cfg, rows, mapped))) {
                            *expected.entry(value).or_default() -= count;
                        }
                        expected.retain(|_, count| *count != 0);
                        assert_eq!(delta, expected, "{rows} x {waves} terminal {terminal} mapped {mapped:?}");
                        assert_eq!(step.router_sampler, single.router_sampler);
                        assert_eq!(step.bytes(), base + (waves - 1) * extra_slot + terminal * 4 * h * 2);
                        assert_eq!(step.bytes(), qwen_unit_workspace_bytes(&cfg, shape, terminal, 1, mapped, 12345, 6789));
                    }
                }
            }
        }
    }

    #[test]
    fn unit_mtp_scratch_and_page_tables_are_admitted_separately() {
        use crate::{serving_capacity::qwen_admission, serving_capacity::qwen_workspace_bytes, serving_capacity::QwenAdmissionInputs};
        use cuteafd_loader_placement::serving_capacity::PrefillShape;
        let mut config = crate::plan::testing::qwen4_config(48);
        config["text_config"]["mtp_num_hidden_layers"] = serde_json::json!(1);
        let cfg = crate::families::qwen4::Qwen4Config::from_hf(&config).unwrap();
        let mut inputs = QwenAdmissionInputs { cfg: &cfg, layers: 48, mtp: true, kv_format: GqaRowServingLayout::Fp8,
            manifest: None, prefill_rows: 4096, prefill_shape: None, slots: 8, mark_bytes: 0,
             ple: Some((160, true)), future_expert_bytes: 0, headroom: 0, decode_rows: 64 };
        let legacy = qwen_admission(&inputs).unwrap();
        inputs.prefill_shape = Some(PrefillShape { unit_rows: 2048, waves: 2 });
        let units = qwen_admission(&inputs).unwrap();
        let bytes = |name| units.items.iter().find(|item| item.1 == name).unwrap().2;
        assert_eq!(bytes("prefill MTP step"), qwen_workspace_bytes(&cfg, 2048, false, 1, 0, None, 0, 0));
        let geometry = crate::serving_capacity::qwen_cache_geometry(&cfg, 48, true, GqaRowServingLayout::Fp8).unwrap();
        let rank = &geometry.ranks[0];
        let pool_bytes = rank.persistent_unit_bytes + rank.pool_metadata_unit_bytes;
        assert_eq!(legacy.per_token, (pool_bytes + 65 * 5 * 4).div_ceil(geometry.logical_unit_rows));
        assert_eq!(units.per_token, (pool_bytes + 66 * 5 * 4).div_ceil(geometry.logical_unit_rows));
        inputs.mtp = false;
        let no_mtp = qwen_admission(&inputs).unwrap();
        assert!(!no_mtp.items.iter().any(|item| item.1 == "prefill MTP step"));
        assert_eq!(bytes("prefill step") - no_mtp.items.iter().find(|item| item.1 == "prefill step").unwrap().2,
            4096 * 4 * cfg.hidden as u64 * 2);
    }

    #[test]
    fn scratch_admission_selects_the_kv_format_and_capacity() {
        let mut programs = Vec::new();
        for (cap, factor) in [("m64", 1_u64), ("m4096", 10)] {
            for (stem, bytes) in [("attn_projection", 300), ("attn_projection_w8", 400),
                ("sparse_gqa", 500), ("sparse_gqa_kv_fp8", 800),
                ("sparse_gqa_kv_i8", 900), ("sparse_gqa_kv_i8_i4", 1000),
                ("sparse_gqa_kv_i4", 1100), ("index_topk", 200)] {
                programs.push(serde_json::json!({"name": format!("qwen4_{stem}_{cap}"),
                    "scratch_bytes_at_capacity": {"scratch": bytes * factor}}));
            }
        }
        let manifest = serde_json::json!({"programs": programs});
        for (decode, factor) in [(true, 1), (false, 10)] {
            assert_eq!(qwen_step_scratch(&manifest, decode, false, GqaRowServingLayout::Bf16),
                (500 * factor, 200 * factor));
            assert_eq!(qwen_step_scratch(&manifest, decode, false, GqaRowServingLayout::Fp8),
                (800 * factor, 200 * factor));
            for (format, scratch) in [(GqaRowServingLayout::I8, 900),
                (GqaRowServingLayout::I8I4, 1000), (GqaRowServingLayout::I4, 1100)] {
                assert_eq!(qwen_step_scratch(&manifest, decode, false, format),
                    (scratch * factor, 200 * factor));
            }
        }
    }

    #[test]
    fn admission_step_requests_omit_ple_scratch_when_ple_is_absent_or_mtp_only() {
        use crate::{serving_capacity::qwen_admission_step_requests, serving_capacity::QwenAdmissionInputs};
        use cuteafd_loader_placement::serving_capacity::PrefillShape;
        let cfg = crate::families::qwen4::Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(48)).unwrap();
        let manifest = serde_json::json!({
            "programs": [
                {"name": "qwen4_hc_pre", "scratch_bytes_at_capacity": {"scratch": 1000}},
                {"name": "qwen4_ple_fp8_decode", "scratch_bytes_at_capacity": {"scratch": 6000}},
                {"name": "qwen4_ple_bf16_decode", "scratch_bytes_at_capacity": {"scratch": 4500}},
                {"name": "qwen4_ple_fp8", "scratch_bytes_at_capacity": {"scratch": 5000}},
                {"name": "qwen4_ple_bf16", "scratch_bytes_at_capacity": {"scratch": 4000}},
            ]
        });
        let scratch_of = |ple: Option<(u64, bool)>, group: &str| {
            qwen_admission_step_requests(&QwenAdmissionInputs {
                cfg: &cfg, layers: 48, mtp: true, kv_format: GqaRowServingLayout::Fp8,
                manifest: Some(&manifest), prefill_rows: 4096,
                prefill_shape: Some(PrefillShape { unit_rows: 2048, waves: 2 }),
                slots: 8, mark_bytes: 0, ple, future_expert_bytes: 0, headroom: 0, decode_rows: 64,
            }).into_iter().find(|(name, _)| *name == group).unwrap().1.program_scratch
        };
        assert_eq!(scratch_of(Some((160, true)), "decode step"), 6000);
        assert_eq!(scratch_of(Some((320, false)), "decode step"), 4500);
        assert_eq!(scratch_of(Some((160, true)), "prefill step"), 5000);
        assert_eq!(scratch_of(Some((320, false)), "prefill step"), 4000);
        assert_eq!(scratch_of(None, "decode step"), 1000);
        assert_eq!(scratch_of(None, "prefill step"), 1000);
        // Standalone MTP prefill step omits PLE scratch even when target rank owns PLE.
        assert_eq!(scratch_of(Some((160, true)), "prefill MTP step"), 1000);
        assert_eq!(scratch_of(Some((320, false)), "prefill MTP step"), 1000);
    }
}
