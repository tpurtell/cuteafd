//! The `history` policy keeps the leading drafts while the cumulative product of
//! their calibrated per-position acceptance probabilities stays above one cut,
//! plus one explore (#2460, TJ 2026-11-23). Every per-token score (trained heads
//! and raw candidate probabilities alike) is calibrated by one online
//! per-position Platt fit trained on verifier-reached positions. Token-only
//! drafters multiply their rolling per-position acceptance history, with a
//! server prior fading over the first three request rounds. History copies keep
//! their per-position rule.
//!
//! A scored drafter's pass covers at most half as many requests as rows are free
//! to verify drafts ([`ROWS_PER_BLOCK`], #1589), and any drafter's as many as it
//! holds; above that they draft in turn, the longest waiting first.
//!
//! Plan before drafting, refine from the actual scores, optionally extend with
//! an agreeing copy, then settle the verify-row budget by highest next score
//! while preserving each request's prefix. Learn only from target-judged rows.
use serde::Serialize;
use std::collections::{HashMap, VecDeque};

/// Verify rounds of a request's own history.
pub const REQUEST_WINDOW: usize = 8;
/// Rounds that reached a position, server wide.
pub const SERVER_WINDOW: usize = 256;
/// Initial server pseudo-rounds before request-local evidence takes over.
/// V4.1 full-trace card-order replay (20 requests/content):
/// fade | prose tokens/rows | code-after-prose tokens/rows | mixed tokens/rows
/// none | 1.97/6.77         | 4.96/6.61                    | 2.84/6.93
/// 8    | 1.71/1.99         | 4.68/5.58                    | 2.50/3.20
/// 3    | 1.70/1.84         | 4.65/5.41                    | 2.47/2.96
/// 1    | 1.70/1.73         | 4.64/5.36                    | 2.43/2.77
pub const PRIOR_STRENGTH: f64 = 8.;
/// Completed verify rounds until server influence is exactly zero.
pub const FADE_ROUNDS: u64 = 3;
/// A neural prefix is kept while the product of its calibrated probabilities is
/// above this; a copy position while its own probability is (#2460: one cut for
/// every family and score source).
pub const KEEP_CUT: f64 = 0.3;
/// `DRAFT_POLICY=clamped` (TJ, 2026-11-23, "the fitted ratio rule"): the same
/// calibrated product keep as `history`, but each round's cut is
/// `clamp(K / (x + M), LO, HI)`, where `x` is the round's non-row time per
/// request over its per-row time, learned online per context band from the
/// engine's own round times (see [`RoundCost`]). Refit approved by TJ on
/// 2026-11-23 over the #2460 fixed-7 replay of 2026-11-22
/// (`peerswarm.state/caches/speculation-dataset/2026-11-22/analysis4/refit.txt`,
/// `refit_clamped.py`): full product sweep 0.1..0.9, measured-table pricing,
/// 25/25/30/20 context mix, six scored families; score 0.9911 of the per-cell
/// best cut, held-out (fit 4 families, score 2, 15 rotations) mean 0.9898.
/// Replaces the first fit K = 3.8, M = 2, LO = 0.3, HI = 0.6 (sweep edge at
/// 0.6). Second refit (#2460, 2026-11-23) on the live 7-card A/B traces: round
/// time is concave in rows (C8-C16 save 0.2-1.8 ms per removed row against the
/// band line's 0.6-4.3), so the line overprices rows at high concurrency and
/// K = 3.4, HI = 0.7 cut drafts that paid (Qwen4 C8 0.92). K = 2, HI = 0.45
/// scores worst card 0.996, mean 1.0095 of `history` in counterfactual replay
/// (error vs the measured A/B -0.009 +- 0.029). A refit changes these four.
pub mod clamped {
    pub const K: f64 = 2.;
    pub const M: f64 = 1.;
    pub const LO: f64 = 0.3;
    pub const HI: f64 = 0.45;
    /// Rounds a context band needs before its line sets the cut (before that: [`super::KEEP_CUT`]).
    pub const WARM_ROUNDS: u32 = 32;
    // The fit's x: (N / requests) / e, with (N, e) the OLS line of round time
    // against verify rows through the band's per-row-count medians.
}

/// Free verify rows for each request in a scored drafter's pass (#1589). The scores
/// come out of the pass, so a pass over everybody drafts blocks that no row is left
/// for. A drafted request fills about two rows with every row it wants (LFM3 2.4,
/// Ling-3.3 1.9 at 16 requests), and a longer pass costs more than its choice of
/// better drafts gains. With 64 decode rows every request drafts up to 21 at once,
/// with 128 up to 42.
pub const ROWS_PER_BLOCK: usize = 2;

/// Weight [`PassRatio`]'s averages keep per new round of a kind: about the last ten
/// count, enough to even out single rounds and few enough to follow new texts.
const PASS_DECAY: f64 = 0.9;
/// While rows are short, every so many rounds are of the kind that pays less: one in 32
/// costs under 1 % and still notices a change within a few hundred rounds.
pub const PASS_PROBE: u64 = 32;

/// Server rate of a neural position nobody has reached yet.
pub const NEURAL_COLD_RATE: f64 = 1.;
/// Server rate of an unreached copy position: below KEEP_CUT=0.3 so a
/// cold agreeing copy verifies only its explored first row, never all 32.
pub const COPY_COLD_RATE: f64 = 0.25;

/// What a drafter reports per drafted position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum HeadScore {
    /// No per-token score; use position history.
    None,
    /// The head's raw logit.
    Logit,
    /// The head's sigmoid.
    Probability,
    /// Raw, uncalibrated probability from the drafter's token selector.
    CandidateProbability,
}

impl HeadScore {
    /// Every per-token score gets the online per-position calibration.
    fn scored(self) -> bool { !matches!(self, Self::None) }
}

/// Everything a drafter declares to the policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrafterSpec {
    /// Native block: the most positions one draft pass proposes.
    pub block: usize,
    pub head: HeadScore,
    /// Most copy positions a history copy may add past the neural draft.
    pub copy: usize,
}

/// `DRAFT_POLICY` and the `DRAFT_LENGTH` measurement override.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftControl {
    History,
    /// Verify this many positions every round (capped by block, room and rows).
    Fixed(usize),
    /// Verify no drafts.
    Off,
}

impl DraftControl {
    pub fn label(self) -> String {
        match self {
            Self::History => "history".into(),
            Self::Fixed(n) => format!("fixed {n}"),
            Self::Off => "off".into(),
        }
    }
}

/// One request's verified round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftOutcome {
    pub id: u64,
    /// Drafted positions the target verified (anchor excluded).
    pub proposed: usize,
    /// Leading drafted positions the target accepted.
    pub accepted: usize,
    /// Verification stopped for a reason other than a miss.
    pub censored: bool,
}

/// Which estimate a position belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Track {
    Neural,
    Copy,
}

/// Why a speculative draft proposal was truncated by the request grammar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TruncationReason {
    #[default]
    None,
    StopToken,
    GrammarViolation,
    Terminated,
    ShadowError,
}

/// Which draft source held the first grammar-rejected position before settlement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TruncatedSource {
    #[default]
    None,
    Neural,
    Copy,
}

/// One planned position as the policy saw it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct PositionTrace {
    pub track: Track,
    /// Zero-based position within its track.
    pub position: usize,
    /// Per-position history estimate, whether used for planning or not.
    pub p: f64,
    /// Per-token score used by scored drafters.
    pub score: Option<f64>,
    /// The request's accepted and reached rounds at this position.
    pub accepted: u32,
    pub reached: u32,
    /// The server rate and how many rounds it rests on.
    pub server: f64,
    pub server_reached: u32,
    /// Verified past the stop.
    pub explore: bool,
    /// Raw head score and its calibrated probability, where the drafter has a head.
    pub head: Option<f32>,
    pub calibrated: Option<f64>,
    /// What the target said: accepted, rejected, or not reached.
    pub outcome: Option<bool>,
}

/// One request's round.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RequestTrace {
    pub id: u64,
    /// HTTP identity attached by the serving adapter, absent in offline replays.
    pub request_id: Option<String>,
    pub room: usize,
    /// Leading neural positions above the cut.
    pub keep: usize,
    /// Neural and copy positions granted under the row budget.
    pub neural: usize,
    pub copy: usize,
    pub proposed: usize,
    pub accepted_drafts: usize,
    pub censored: bool,
    pub truncation_reason: TruncationReason,
    pub grammar_truncated_at: Option<usize>,
    pub grammar_truncated_source: TruncatedSource,
    pub positions: Vec<PositionTrace>,
}

/// One observed round, for `SPECULATION_TRACE`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RoundTrace {
    pub policy: String,
    pub block: usize,
    /// Request rounds observed so far, and how many of them verified at most one
    /// draft although they had room for more: the share a card reads to tell a
    /// short-drafting workload from a locked estimate.
    pub rounds: u64,
    pub short_rounds: u64,
    pub short_share: f64,
    /// Explores judged and accepted so far.
    pub explored: u64,
    pub explore_accepted: u64,
    pub requests: Vec<RequestTrace>,
}

/// Lifetime counters for `/v1/stats`.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct DraftHistoryStats {
    /// Request rounds observed.
    pub rounds: u64,
    pub verified_drafts: u64,
    pub accepted_drafts: u64,
    /// Request rounds that verified at most one draft although they had room for more.
    pub short_rounds: u64,
    /// Explore positions verified, and how many the target accepted.
    pub explored: u64,
    pub explore_accepted: u64,
    /// Positions the row budget removed from plans.
    pub budget_cut: u64,
    /// Request rounds that waited for a later draft pass because rows were short.
    pub waited: u64,
    /// Rounds without a draft pass because it would have cost more than its tokens are worth.
    pub skipped_passes: u64,
    /// Request rounds by verified draft count.
    pub length_histogram: Vec<u64>,
    pub position_reached: Vec<u64>,
    pub position_accepted: Vec<u64>,
    pub copy_reached: Vec<u64>,
    pub copy_accepted: Vec<u64>,
}

impl DraftHistoryStats {
    /// Share of request rounds that verified at most one draft with room for more.
    pub fn short_share(&self) -> f64 {
        if self.rounds == 0 { 0. } else { self.short_rounds as f64 / self.rounds as f64 }
    }
}

/// The last `SERVER_WINDOW` outcomes of one position.
#[derive(Clone, Debug)]
struct Window {
    bits: [u64; SERVER_WINDOW / 64],
    len: usize,
    next: usize,
    ones: usize,
}

impl Window {
    fn new() -> Self { Self { bits: [0; SERVER_WINDOW / 64], len: 0, next: 0, ones: 0 } }

    fn push(&mut self, accepted: bool) {
        let (word, bit) = (self.next / 64, 1u64 << (self.next % 64));
        if self.len == SERVER_WINDOW {
            self.ones -= usize::from(self.bits[word] & bit != 0);
        } else {
            self.len += 1;
        }
        if accepted {
            self.bits[word] |= bit;
            self.ones += 1;
        } else {
            self.bits[word] &= !bit;
        }
        self.next = (self.next + 1) % SERVER_WINDOW;
    }

    fn rate(&self, cold: f64) -> f64 {
        if self.len == 0 { cold } else { self.ones as f64 / self.len as f64 }
    }
}

/// Online Platt scaling `p = sigmoid(a * logit + b)` by a Newton step on the
/// log-loss with a decayed information matrix (a running fit over the last
/// few hundred reached positions).
#[derive(Clone, Copy, Debug)]
struct Platt {
    theta: [f64; 2],
    information: [[f64; 2]; 2],
}

const PLATT_DECAY: f64 = 0.998;
const PLATT_PRIOR: f64 = 2.;

impl Platt {
    fn new() -> Self { Self { theta: [1., 0.], information: [[PLATT_PRIOR, 0.], [0., PLATT_PRIOR]] } }

    fn apply(&self, logit: f64) -> f64 {
        let z = self.theta[0] * logit + self.theta[1];
        1. / (1. + (-z).exp())
    }

    fn observe(&mut self, logit: f64, accepted: bool) {
        let x = [logit, 1.];
        let p = self.apply(logit);
        let outcome = f64::from(u8::from(accepted));
        let curvature = (p * (1. - p)).max(0.02);
        for i in 0..2 {
            for j in 0..2 {
                self.information[i][j] = PLATT_DECAY * self.information[i][j] + curvature * x[i] * x[j];
            }
            // Stay well conditioned when one direction is unexcited (a constant score).
            self.information[i][i] = self.information[i][i].max(1e-3);
        }
        let [[a, b], [c, d]] = self.information;
        let determinant = a * d - b * c;
        if !(determinant.is_finite() && determinant > 1e-12) { return; }
        let gradient = [(outcome - p) * x[0], outcome - p];
        let step = [(d * gradient[0] - b * gradient[1]) / determinant,
            (a * gradient[1] - c * gradient[0]) / determinant];
        // Slope in [0, 3]: calibration may flatten a head, never invert it.
        self.theta[0] = (self.theta[0] + step[0].clamp(-1., 1.)).clamp(0., 3.);
        self.theta[1] = (self.theta[1] + step[1].clamp(-2., 2.)).clamp(-8., 8.);
    }
}

/// One verify round of a request: positions reached and accepted per track.
#[derive(Clone, Copy, Debug, Default)]
struct Round {
    reached: [u8; 2],
    accepted: [u8; 2],
}

/// A position's inputs at plan time.
#[derive(Clone, Copy, Debug)]
struct Planned {
    p: f64,
    score: Option<f64>,
    /// The engine's online calibration of this position's per-token score.
    calibrated: Option<f64>,
    accepted: u32,
    reached: u32,
    server: f64,
    server_reached: u32,
}

/// Grammar truncation recorded before budget settlement.
#[derive(Clone, Copy, Debug)]
struct GrammarTruncation {
    /// 0-based overall draft index (across `[neural..., copy...]`) that was rejected.
    position: usize,
    /// Track (`NEURAL` or `COPY`) containing `position`.
    track: usize,
    /// 0-based index within `track`.
    track_pos: usize,
    source: TruncatedSource,
    reason: TruncationReason,
}

/// A request's plan between `plan` and `observe`.
#[derive(Clone, Debug, Default)]
struct Pending {
    room: usize,
    keep: usize,
    /// Planned positions per track, and how many of them the budget granted.
    planned: [Vec<Planned>; 2],
    granted: [usize; 2],
    head: Vec<f32>,
    grammar_truncation: Option<GrammarTruncation>,
    /// The blocks of the round's draft pass, 0 without one, if [`PassRatio`] chose.
    pass: Option<usize>,
}

#[derive(Clone, Debug, Default)]
struct Request {
    completed_rounds: u64,
    /// Its place in the queue for a draft pass, taken in the first round in which it could draft
    /// and again, at the end, with each pass. 0 before the first.
    place: u64,
    rounds: VecDeque<Round>,
    pending: Option<Pending>,
}

impl Request {
    fn prior_strength(&self) -> f64 {
        PRIOR_STRENGTH * (FADE_ROUNDS.saturating_sub(self.completed_rounds) as f64 / FADE_ROUNDS as f64)
    }

    /// (accepted, reached) rounds of `position` in the request's window.
    fn counts(&self, track: usize, position: usize) -> (u32, u32) {
        let (mut accepted, mut reached) = (0, 0);
        for round in &self.rounds {
            reached += u32::from(usize::from(round.reached[track]) > position);
            accepted += u32::from(usize::from(round.accepted[track]) > position);
        }
        (accepted, reached)
    }
}

const NEURAL: usize = 0;
const COPY: usize = 1;
const SCORE_BINS: usize = 8;

fn score_bin(kind: HeadScore, score: f32) -> usize {
    let raw = match kind {
        HeadScore::Probability | HeadScore::CandidateProbability => f64::from(score),
        _ => 1. / (1. + (-f64::from(score)).exp()),
    };
    ((raw * SCORE_BINS as f64) as usize).min(SCORE_BINS - 1)
}

/// The neural keep cut each round uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CutRule {
    /// `history`: [`KEEP_CUT`] every round.
    #[default]
    Fixed,
    /// `clamped`: `clamp(K / (x + M), LO, HI)` from the online round cost.
    Clamped,
}

/// Context bands of the online round cost (committed context in tokens).
pub const COST_BANDS: [usize; 4] = [2048, 12288, 49152, usize::MAX];

fn band_of(context: usize) -> usize { COST_BANDS.iter().position(|&edge| context < edge).unwrap_or(COST_BANDS.len() - 1) }

/// Online round cost per context band, as the clamped fit defines it (main,
/// 2026-11-23, `analysis3/fit_clamped.py`): an ordinary least-squares line
/// t = N + e*rows through the band's round-time table, one point per verify-row
/// count. Each point is an exponentially decayed mean of that row count's
/// recent round times, so the line follows the engine's current behaviour and
/// common row counts do not outweigh rare ones. No time tables, no per-card
/// constants. `x = (N / requests) / e`.
#[derive(Clone, Debug)]
pub struct RoundCost {
    bands: Vec<[Point; COST_ROWS]>,
    rounds: [u32; 4],
}

/// Row counts the table tracks (wider rounds share the last point).
pub const COST_ROWS: usize = 128;

#[derive(Clone, Copy, Debug, Default)]
struct Point {
    /// Decayed sum of round seconds and decayed weight at this row count.
    sum: f64,
    weight: f64,
}

/// Weight a row count's earlier rounds keep per new round at that count.
const COST_DECAY: f64 = 0.9;
/// A row count enters the line once it has this much weight.
const COST_POINT_WEIGHT: f64 = 2.;

impl Default for RoundCost {
    fn default() -> Self { Self { bands: vec![[Point::default(); COST_ROWS]; 4], rounds: [0; 4] } }
}

impl RoundCost {
    /// One measured round of `rows` verify rows (anchors included) taking
    /// `seconds`, at its requests' mean committed `context`.
    pub fn observe(&mut self, context: usize, rows: usize, seconds: f64) {
        if rows == 0 || !(seconds.is_finite() && seconds > 0.) { return; }
        let band = band_of(context);
        let point = &mut self.bands[band][rows.min(COST_ROWS) - 1];
        point.sum = COST_DECAY * point.sum + seconds;
        point.weight = COST_DECAY * point.weight + 1.;
        self.rounds[band] = self.rounds[band].saturating_add(1);
    }

    /// (N, e) of the band's line, once warm and with a positive intercept and slope.
    pub fn line(&self, context: usize) -> Option<(f64, f64)> {
        let band = band_of(context);
        if self.rounds[band] < clamped::WARM_ROUNDS { return None; }
        let points: Vec<(f64, f64)> = self.bands[band].iter().enumerate()
            .filter(|(_, p)| p.weight >= COST_POINT_WEIGHT)
            .map(|(i, p)| ((i + 1) as f64, p.sum / p.weight)).collect();
        if points.len() < 2 { return None; }
        let n = points.len() as f64;
        let (mx, my) = (points.iter().map(|p| p.0).sum::<f64>() / n, points.iter().map(|p| p.1).sum::<f64>() / n);
        let sxx: f64 = points.iter().map(|p| (p.0 - mx).powi(2)).sum();
        if sxx <= 0. { return None; }
        let e = points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>() / sxx;
        let intercept = my - e * mx;
        (e > 0. && intercept > 0. && e.is_finite() && intercept.is_finite()).then_some((intercept, e))
    }

    /// The round's non-row time per request over its per-row time.
    pub fn ratio(&self, context: usize, requests: usize) -> Option<f64> {
        let (intercept, e) = self.line(context)?;
        Some(intercept / requests.max(1) as f64 / e)
    }

    /// The `clamped` cut for a round: [`KEEP_CUT`] until the band's line exists.
    pub fn cut(&self, context: usize, requests: usize) -> f64 {
        self.ratio(context, requests).map_or(KEEP_CUT,
            |x| (clamped::K / (x + clamped::M)).clamp(clamped::LO, clamped::HI))
    }
}

/// Whether a draft pass pays while rows are short (#1627). It does if the tokens it adds, as a
/// share of the one token each request gets anyway, are at least the time it adds, as a share
/// of a round without one. Shares, because the rounds measured last had other request counts:
/// tokens per second of a round with 20 requests say nothing about one with 40. The tokens
/// are kept per block, because a pass has more blocks once requests finish and rows get free.
/// Its time is taken as measured last, though it grows a little with the blocks: a larger pass
/// can look too cheap, which the next passes correct at once, and a smaller one too dear, which
/// plain rounds and the next probe correct.
/// Scaling the time by the blocks as well would cancel out and expect the old pass's tokens again.
/// Index 0 is a round without a pass, 1 one with a pass.
#[derive(Clone, Debug, Default)]
struct PassRatio {
    /// Decayed sums: rounds, their seconds, and the blocks and accepted drafts of the passes.
    weight: [f64; 2],
    seconds: [f64; 2],
    blocks: f64,
    accepted: f64,
    rounds: u64,
}

impl PassRatio {
    /// Whether the next round of `requests` has its pass of `blocks`: one of each kind first, then the kind
    /// that pays, and the other one every [`PASS_PROBE`] rounds.
    fn pass(&self, requests: usize, blocks: usize) -> bool {
        if self.weight.contains(&0.) { return self.weight[1] == 0.; }
        let [plain, drafted] = [0, 1].map(|kind| self.seconds[kind] / self.weight[kind]);
        let tokens = self.accepted / self.blocks * blocks as f64;
        let pays = tokens / requests as f64 >= drafted / plain - 1.;
        pays != (self.rounds % PASS_PROBE == 0)
    }

    /// One round it chose, with a pass of `blocks` or, at 0, without one.
    fn observe(&mut self, blocks: usize, accepted: usize, seconds: f64) {
        if !(seconds.is_finite() && seconds > 0.) { return; }
        let kind = usize::from(blocks > 0);
        self.weight[kind] = PASS_DECAY * self.weight[kind] + 1.;
        self.seconds[kind] = PASS_DECAY * self.seconds[kind] + seconds;
        if blocks > 0 {
            self.blocks = PASS_DECAY * self.blocks + blocks as f64;
            self.accepted = PASS_DECAY * self.accepted + accepted as f64;
        }
        self.rounds += 1;
    }
}

/// The policy and all of its state: one per serving process.
#[derive(Clone, Debug)]
pub struct DraftHistory {
    spec: DrafterSpec,
    control: DraftControl,
    server: [Vec<Window>; 2],
    platt: Vec<Platt>,
    requests: HashMap<u64, Request>,
    stats: DraftHistoryStats,
    rule: CutRule,
    cost: RoundCost,
    /// The neural keep cut of the round being planned.
    round_cut: f64,
    calibration_round: u64,
    last_judged: Vec<[u64; SCORE_BINS]>,
    /// The most requests one draft pass holds.
    batch: usize,
    /// The last place given out in the queue for a draft pass.
    last_place: u64,
    ratio: PassRatio,
}

impl DraftHistory {
    pub fn new(spec: DrafterSpec, control: DraftControl) -> Self {
        let control = match control {
            DraftControl::Fixed(n) => DraftControl::Fixed(n.min(spec.block)),
            other => other,
        };
        Self {
            spec, control,
            server: [vec![Window::new(); spec.block], vec![Window::new(); spec.copy]],
            platt: if spec.head.scored() { vec![Platt::new(); spec.block] } else { Vec::new() },
            requests: HashMap::new(),
            rule: CutRule::Fixed, cost: RoundCost::default(), round_cut: KEEP_CUT,
            calibration_round: 0, batch: usize::MAX, last_place: 0, ratio: PassRatio::default(),
            last_judged: if control == DraftControl::History && spec.head.scored() {
                vec![[0; SCORE_BINS]; spec.block]
            } else { Vec::new() },
            stats: DraftHistoryStats {
                length_histogram: vec![0; spec.block + spec.copy + 1],
                position_reached: vec![0; spec.block], position_accepted: vec![0; spec.block],
                copy_reached: vec![0; spec.copy], copy_accepted: vec![0; spec.copy],
                ..Default::default()
            },
        }
    }

    pub fn spec(&self) -> DrafterSpec { self.spec }

    /// `DRAFT_POLICY=clamped`: the per-round cut follows the online round cost.
    pub fn with_cut_rule(mut self, rule: CutRule) -> Self { self.rule = rule; self }
    pub fn cut_rule(&self) -> CutRule { self.rule }

    /// The drafter's pass holds at most `batch` requests. More than that draft in turn, with any drafter.
    /// A batch of none is a mistake: [`DraftControl::Off`] turns drafting off.
    pub fn with_batch(mut self, batch: usize) -> Self {
        assert!(batch > 0, "a draft pass holds at least one request");
        self.batch = batch;
        self
    }

    /// The neural keep cut the last planned round used.
    pub fn round_cut(&self) -> f64 { self.round_cut }

    /// Feed one measured round to the online cost (`clamped` only reads it).
    pub fn observe_cost(&mut self, context: usize, rows: usize, seconds: f64) {
        self.cost.observe(context, rows, seconds);
    }

    /// Feed one measured round to the choice whether a pass pays, before [`Self::observe`].
    /// Rounds it did not choose do not count.
    pub fn observe_pass(&mut self, outcomes: &[DraftOutcome], seconds: f64) {
        let chosen = outcomes.iter().find_map(|outcome| self.requests.get(&outcome.id)?.pending.as_ref()?.pass);
        if let Some(blocks) = chosen {
            self.ratio.observe(blocks, outcomes.iter().map(|outcome| outcome.accepted).sum(), seconds);
        }
    }

    /// Set the round's cut before planning it: `context` is its requests' mean
    /// committed context.
    pub fn begin_round(&mut self, context: usize, requests: usize) {
        self.round_cut = match self.rule {
            CutRule::Fixed => KEEP_CUT,
            CutRule::Clamped => self.cost.cut(context, requests),
        };
    }
    pub fn control(&self) -> DraftControl { self.control }
    pub fn stats(&self) -> &DraftHistoryStats { &self.stats }

    /// The most positions any request can verify in one round.
    pub fn max_positions(&self) -> usize {
        match self.control {
            DraftControl::History => self.spec.block + self.spec.copy,
            DraftControl::Fixed(n) => n,
            DraftControl::Off => 0,
        }
    }

    fn cold(track: usize) -> f64 { if track == NEURAL { NEURAL_COLD_RATE } else { COPY_COLD_RATE } }

    fn position(&self, request: &Request, track: usize, position: usize) -> Planned {
        let (accepted, reached) = request.counts(track, position);
        let window = &self.server[track][position];
        let server = window.rate(Self::cold(track));
        let prior = request.prior_strength();
        let denominator = f64::from(reached) + prior;
        // Unknown after the fade: stop here and explore this position.
        let p = if denominator == 0. { 0. } else { (f64::from(accepted) + prior * server) / denominator };
        Planned { p, score: None, calibrated: None,
            accepted, reached, server, server_reached: window.len as u32 }
    }

    /// The history estimate for `id` at a neural position now.
    pub fn probability(&self, id: u64, position: usize) -> f64 {
        static NEW: std::sync::OnceLock<Request> = std::sync::OnceLock::new();
        let request = self.requests.get(&id).unwrap_or_else(|| NEW.get_or_init(Request::default));
        self.position(request, NEURAL, position).p
    }

    /// Positions of a track to verify: the leading kept ones plus one explore.
    /// A neural track keeps while the product of its history estimates stays
    /// above the cut; a copy track while each position's own estimate does.
    fn track_plan(&self, request: &Request, track: usize, limit: usize) -> (Vec<Planned>, usize) {
        let mut planned = Vec::with_capacity(limit.min(8));
        let (mut keep, mut product) = (0, 1.);
        for position in 0..limit {
            let entry = self.position(request, track, position);
            planned.push(entry);
            product = if track == NEURAL { product * entry.p } else { entry.p };
            let cut = if track == NEURAL { self.round_cut } else { KEEP_CUT };
            if product > cut { keep += 1; } else { break; }
        }
        (planned, keep)
    }

    /// Whose turn the draft pass is, of the requests with room and a possible block: the
    /// first in the queue, as many as the pass holds and, with a scored drafter, the free
    /// rows are enough for. Whoever arrives or drafts goes to its end, so with `n` such
    /// requests and `k` blocks everybody drafts within `n / k` passes, rounded up.
    /// If rows are short, [`PassRatio`] says whether the round has a pass, and its blocks come
    /// back too, 0 without one; then everybody keeps their place.
    fn turns(&mut self, requests: &[(u64, usize)], max_rows: usize, scored: bool, has_block: impl Fn(usize) -> bool)
        -> (Vec<bool>, Option<usize>) {
        let free = if scored { max_rows.saturating_sub(requests.len()) / ROWS_PER_BLOCK } else { usize::MAX };
        let mut blocks = free.min(self.batch);
        let mut order = Vec::with_capacity(requests.len());
        for (i, &(id, room)) in requests.iter().enumerate() {
            if room == 0 || !has_block(i) { continue; }
            let request = self.requests.entry(id).or_default();
            if request.place == 0 {
                self.last_place += 1;
                request.place = self.last_place;
            }
            order.push((request.place, i));
        }
        order.sort_unstable();
        let chosen = blocks > 0 && order.len() > free;
        if chosen && !self.ratio.pass(requests.len(), blocks) {
            blocks = 0;
            self.stats.skipped_passes += 1;
        }
        self.stats.waited += order.len().saturating_sub(blocks) as u64;
        order.truncate(blocks);
        let mut turns = vec![false; requests.len()];
        for (_, i) in order {
            turns[i] = true;
            self.last_place += 1;
            self.requests.entry(requests[i].0).or_default().place = self.last_place;
        }
        (turns, chosen.then_some(blocks))
    }

    /// Plan each request's neural draft before the draft pass. `requests` are
    /// (identity, room): the most drafts the request may verify this round.
    /// `max_rows` is the round's verify-row budget, anchors included. Returns
    /// the drafts to ask the drafter for, in request order. With per-token
    /// scores the budget decides here who drafts, and after the pass how much of it is verified.
    pub fn plan(&mut self, requests: &[(u64, usize)], max_rows: usize) -> Vec<usize> {
        self.plan_where(requests, max_rows, |_| true)
    }

    /// [`Self::plan`] with a drafter that has no block for some requests, e.g. at the end of
    /// its positions: `has_block(i)` says whether request `i` can get one. Without one it
    /// takes no turn from the others, but keeps its room for a history copy.
    pub fn plan_where(&mut self, requests: &[(u64, usize)], max_rows: usize, has_block: impl Fn(usize) -> bool) -> Vec<usize> {
        let scored = self.control == DraftControl::History && self.spec.head.scored();
        let mut depths = Vec::with_capacity(if scored { requests.len() } else { 0 });
        let (turns, pass) = self.turns(requests, max_rows, scored, has_block);
        for (&(id, room), turn) in requests.iter().zip(turns) {
            let request = self.requests.remove(&id).unwrap_or_default();
            let limit = if turn { room.min(self.spec.block) } else { 0 };
            let (planned, keep) = match self.control {
                DraftControl::Off => (Vec::new(), 0),
                DraftControl::History if scored => {
                    ((0..limit).map(|position| self.position(&request, NEURAL, position)).collect(), 0)
                }
                DraftControl::History => self.track_plan(&request, NEURAL, limit),
                DraftControl::Fixed(n) => {
                    let n = n.min(limit);
                    ((0..n).map(|position| self.position(&request, NEURAL, position)).collect(), n)
                }
            };
            let granted = planned.len();
            if scored { depths.push(granted); }
            let pending = Pending { room, keep, planned: [planned, Vec::new()],
                granted: [granted, 0], pass, ..Default::default() };
            self.requests.insert(id, Request { pending: Some(pending), ..request });
        }
        // Score the candidates before spending any verify rows.
        if scored { return depths; }
        let ids: Vec<u64> = requests.iter().map(|&(id, _)| id).collect();
        self.settle(&ids, max_rows)
    }

    /// Cut the proposal to its keep prefix (calibrated product above the cut)
    /// and one explore. Token-only drafters keep their history-based plan.
    pub fn refine(&mut self, id: u64, drafted: usize, scores: Option<&[f32]>) -> usize {
        let Some(pending) = self.requests.get_mut(&id).and_then(|request| request.pending.as_mut()) else { return 0 };
        let planned = &mut pending.planned[NEURAL];
        planned.truncate(drafted);
        if self.spec.head.scored() {
            let scores = scores.unwrap_or_default();
            pending.head = scores[..scores.len().min(planned.len())].to_vec();
            for (position, (entry, &score)) in planned.iter_mut().zip(scores).enumerate() {
                if !score.is_finite() { continue; }
                let calibrated = self.platt[position].apply(logit(self.spec.head, score));
                entry.calibrated = Some(calibrated);
                entry.score = Some(calibrated);
            }
            if self.control == DraftControl::History {
                let (mut product, cut) = (1., self.round_cut);
                pending.keep = planned.iter().take_while(|entry| {
                    product *= entry.score.unwrap_or(0.);
                    product > cut
                }).count();
                planned.truncate(pending.keep + 1);
            }
        }
        pending.granted[NEURAL] = planned.len();
        pending.granted[NEURAL]
    }

    /// A history copy agrees with every neural position still planned for `id`
    /// and offers `available` more tokens. Returns how many of them to verify.
    pub fn extend_copy(&mut self, id: u64, available: usize) -> usize {
        if self.control != DraftControl::History { return 0; }
        let Some(mut request) = self.requests.remove(&id) else { return 0 };
        let mut count = 0;
        if let Some(room) = request.pending.as_ref().map(|pending| pending.room.saturating_sub(pending.granted[NEURAL])) {
            let (planned, _) = self.track_plan(&request, COPY, available.min(self.spec.copy).min(room));
            count = planned.len();
            let pending = request.pending.as_mut().expect("checked above");
            pending.granted[COPY] = count;
            pending.planned[COPY] = planned;
        }
        self.requests.insert(id, request);
        count
    }

    /// Atomically clamp `id`'s pending plan (`keep`, `granted`, `planned`,
    /// `head`, and saved copy suffixes) to `kept_len` total drafts after grammar
    /// truncation and BEFORE budget settlement (`settle` / `settle_with_padding`),
    /// so freed `DECODE_ROWS` immediately redistribute to sibling requests and
    /// rejected explores never consume sibling capacity.
    ///
    /// Returns which draft source (`neural`, `copy`, or `none`) held the first
    /// rejected token before settlement.
    pub fn trim_grammar_truncated(
        &mut self,
        id: u64,
        kept_len: usize,
        reason: TruncationReason,
    ) -> TruncatedSource {
        let Some(pending) = self.requests.get_mut(&id).and_then(|request| request.pending.as_mut()) else {
            return TruncatedSource::None;
        };
        let pre_neural = pending.granted[NEURAL];
        let pre_copy = pending.granted[COPY];
        let pre_total = pre_neural + pre_copy;
        if kept_len >= pre_total {
            return TruncatedSource::None;
        }
        let (source, track, track_pos) = if kept_len < pre_neural {
            (TruncatedSource::Neural, NEURAL, kept_len)
        } else {
            (TruncatedSource::Copy, COPY, kept_len - pre_neural)
        };
        let new_neural = kept_len.min(pre_neural);
        let new_copy = kept_len.saturating_sub(new_neural).min(pre_copy);
        pending.granted = [new_neural, new_copy];
        pending.planned[NEURAL].truncate(new_neural);
        pending.planned[COPY].truncate(new_copy);
        pending.head.truncate(new_neural);
        pending.keep = pending.keep.min(new_neural);
        pending.grammar_truncation = Some(GrammarTruncation {
            position: kept_len,
            track,
            track_pos,
            source,
            reason,
        });
        source
    }

    /// Settle kept drafts, then add one scored stop if the verifier has room.
    /// Prefer the least recently judged position/score bins;
    /// among equally stale bins, prefer stops closest to the keep cut.
    pub fn settle_with_padding(&mut self, ids: &[u64], max_rows: usize,
        bucket: impl Fn(usize) -> Option<usize>) -> Vec<usize> {
        if self.control != DraftControl::History || self.last_judged.is_empty() {
            return self.settle(ids, max_rows);
        }
        let mut stops = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            let Some(pending) = self.requests.get_mut(&id).and_then(|request| request.pending.as_mut()) else { continue };
            let k = pending.keep;
            if pending.granted[NEURAL] <= k { continue; }
            if let Some(&raw) = pending.head.get(k).filter(|score| score.is_finite()) {
                let bin = score_bin(self.spec.head, raw);
                let joint = pending.planned[NEURAL][..=k].iter().map(|p| p.score.unwrap_or(0.)).product::<f64>();
                stops.push((i, pending.planned[NEURAL][k], self.last_judged[k][bin], (joint - self.round_cut).abs(),
                    std::mem::take(&mut pending.planned[COPY])));
            }
            pending.granted = [k, 0];
            pending.planned[NEURAL].truncate(k);
            // A copy suffix had agreed with the original neural proposal.
            pending.planned[COPY].clear();
        }
        let mut granted = self.settle(ids, max_rows);
        let rows = ids.len() + granted.iter().sum::<usize>();
        if rows >= max_rows || stops.is_empty() { return granted; }
        // The smallest verify shapes are bandwidth-bound; only protect
        // crossings into larger buckets, where the padding becomes expensive.
        if let (Some(before), Some(after)) = (bucket(rows), bucket(rows + 1)) {
            if after > 8 && after > before { return granted; }
        }
        let best = stops.into_iter().filter(|(i, _, _, _, _)| {
            let p = self.requests[&ids[*i]].pending.as_ref().expect("excluded stop");
            p.granted[NEURAL] == p.keep
        }).min_by(|(i, _, a, da, _), (j, _, b, db, _)| a.cmp(b).then_with(|| da.total_cmp(db))
            .then_with(|| ids[*i].cmp(&ids[*j])));
        if let Some((i, stop, _, _, mut copy)) = best {
            // The chosen stop still supports its agreeing copy. Keep only
            // what fits after the kept drafts and within the admitted shape.
            let limit = bucket(rows + 1).map_or(max_rows, |shape| shape.min(max_rows));
            copy.truncate(limit - (rows + 1));
            let p = self.requests.get_mut(&ids[i]).and_then(|r| r.pending.as_mut()).expect("eligible stop");
            p.planned[NEURAL].push(stop);
            p.granted[NEURAL] += 1;
            p.granted[COPY] = copy.len();
            granted[i] += 1 + copy.len();
            p.planned[COPY] = copy;
        }
        granted
    }

    /// Fit the round into `max_rows` verify rows (one anchor per request plus
    /// its drafts): positions are granted across requests by probability,
    /// highest first, each request keeping a prefix of its plan; equal
    /// probabilities go to the request with fewer drafts so far, then to the
    /// older one. Returns each request's drafts.
    pub fn settle(&mut self, ids: &[u64], max_rows: usize) -> Vec<usize> {
        let wanted: Vec<[usize; 2]> = ids.iter().map(|id| self.requests.get(id)
            .and_then(|request| request.pending.as_ref()).map_or([0, 0], |pending| pending.granted)).collect();
        let total: usize = wanted.iter().map(|w| w[0] + w[1]).sum();
        let budget = max_rows.saturating_sub(ids.len());
        if total <= budget { return wanted.iter().map(|w| w[0] + w[1]).collect(); }
        let probability = |index: usize, taken: usize| {
            let pending = self.requests[&ids[index]].pending.as_ref().expect("wanted positions have a plan");
            if taken < wanted[index][NEURAL] {
                let entry = &pending.planned[NEURAL][taken];
                if self.control == DraftControl::History && self.spec.head.scored() {
                    entry.score.unwrap_or(0.)
                } else { entry.p }
            } else { pending.planned[COPY][taken - wanted[index][NEURAL]].p }
        };
        let mut granted = vec![0usize; ids.len()];
        for _ in 0..budget {
            let next = (0..ids.len()).filter(|&i| granted[i] < wanted[i][0] + wanted[i][1])
                .max_by(|&a, &b| probability(a, granted[a]).total_cmp(&probability(b, granted[b]))
                    .then_with(|| granted[b].cmp(&granted[a])).then_with(|| ids[b].cmp(&ids[a])));
            let Some(next) = next else { break };
            granted[next] += 1;
        }
        self.stats.budget_cut += (total - granted.iter().sum::<usize>()) as u64;
        for ((id, &granted), wanted) in ids.iter().zip(&granted).zip(&wanted) {
            let pending = self.requests.get_mut(id).and_then(|request| request.pending.as_mut())
                .expect("wanted positions have a plan");
            pending.granted = [granted.min(wanted[NEURAL]), granted.saturating_sub(wanted[NEURAL])];
            pending.planned[NEURAL].truncate(pending.granted[NEURAL]);
            pending.planned[COPY].truncate(pending.granted[COPY]);
        }
        granted
    }

    /// Learn from one verified round. With `trace`, also return what every
    /// planned position looked like and what became of it.
    pub fn observe(&mut self, outcomes: &[DraftOutcome], trace: bool) -> Option<RoundTrace> {
        if !self.last_judged.is_empty() { self.calibration_round += 1; }
        let mut requests = Vec::with_capacity(if trace { outcomes.len() } else { 0 });
        for outcome in outcomes {
            let mut request = self.requests.remove(&outcome.id).unwrap_or_default();
            // A round the policy did not plan (a caller's own fixed shape) is all neural.
            let pending = request.pending.take().unwrap_or_else(|| Pending {
                room: outcome.proposed, keep: outcome.proposed.min(self.spec.block),
                granted: [outcome.proposed.min(self.spec.block), 0], ..Default::default() });
            let proposed = outcome.proposed.min(pending.granted[NEURAL] + pending.granted[COPY]);
            let accepted = outcome.accepted.min(proposed);
            // The position after the accepted prefix was judged unless the round was censored.
            let judged = (accepted + usize::from(!outcome.censored)).min(proposed);
            let neural = proposed.min(pending.granted[NEURAL]);
            let reached = [judged.min(neural), judged.saturating_sub(neural)];
            let kept = [accepted.min(neural), accepted.saturating_sub(neural)];
            for track in [NEURAL, COPY] {
                for position in 0..reached[track] {
                    let hit = position < kept[track];
                    self.server[track][position].push(hit);
                    let (reached, accepted) = if track == NEURAL {
                        (&mut self.stats.position_reached, &mut self.stats.position_accepted)
                    } else { (&mut self.stats.copy_reached, &mut self.stats.copy_accepted) };
                    reached[position] += 1;
                    accepted[position] += u64::from(hit);
                    if track == NEURAL && self.spec.head.scored() {
                        if let Some(&score) = pending.head.get(position).filter(|score| score.is_finite()) {
                            self.platt[position].observe(logit(self.spec.head, score), hit);
                            if let Some(bins) = self.last_judged.get_mut(position) {
                                bins[score_bin(self.spec.head, score)] = self.calibration_round;
                            }
                        }
                    }
                }
            }
            let explores = self.control == DraftControl::History;
            if explores && reached[NEURAL] > pending.keep {
                self.stats.explored += 1;
                self.stats.explore_accepted += u64::from(kept[NEURAL] > pending.keep);
            }
            self.stats.rounds += 1;
            self.stats.verified_drafts += proposed as u64;
            self.stats.accepted_drafts += accepted as u64;
            self.stats.short_rounds += u64::from(proposed <= 1 && pending.room.min(self.spec.block) > 1);
            if let Some(bucket) = self.stats.length_histogram.get_mut(proposed) { *bucket += 1; }
            if request.rounds.len() == REQUEST_WINDOW { request.rounds.pop_front(); }
            request.completed_rounds = request.completed_rounds.saturating_add(1);
            let mut req_reached = reached;
            if let Some(trunc) = pending.grammar_truncation {
                // Record a mid-generation GrammarViolation as a miss ONLY when
                // generation actually reached the truncation boundary (all kept
                // drafts accepted and round not censored), and ONLY inside this
                // request's own REQUEST_WINDOW so server-wide / Platt estimates
                // for unconstrained requests are never polluted. Benign StopToken
                // and Terminated truncations are never penalized.
                if trunc.reason == TruncationReason::GrammarViolation
                    && !outcome.censored
                    && proposed == trunc.position
                    && accepted == trunc.position
                {
                    req_reached[trunc.track] = req_reached[trunc.track].max(trunc.track_pos + 1);
                }
            }
            request.rounds.push_back(Round {
                reached: req_reached.map(|n| n.min(u8::MAX as usize) as u8),
                accepted: kept.map(|n| n.min(u8::MAX as usize) as u8),
            });
            if trace {
                let mut positions = Vec::with_capacity(proposed);
                for (track, label) in [(NEURAL, Track::Neural), (COPY, Track::Copy)] {
                    for (position, planned) in pending.planned[track].iter().enumerate() {
                        let head = if track == NEURAL { pending.head.get(position).copied() } else { None };
                        positions.push(PositionTrace { track: label, position, p: planned.p, score: planned.score,
                            accepted: planned.accepted, reached: planned.reached, server: planned.server,
                            server_reached: planned.server_reached,
                            explore: explores && if track == NEURAL { position >= pending.keep }
                                else { position + 1 == pending.planned[COPY].len() && planned.p <= KEEP_CUT },
                            head, calibrated: planned.calibrated,
                            outcome: (position < reached[track]).then_some(position < kept[track]) });
                    }
                }
                requests.push(RequestTrace { id: outcome.id, request_id: None, room: pending.room, keep: pending.keep,
                    neural: pending.granted[NEURAL], copy: pending.granted[COPY],
                    proposed, accepted_drafts: accepted, censored: outcome.censored,
                    truncation_reason: pending.grammar_truncation.map_or(TruncationReason::None, |t| t.reason),
                    grammar_truncated_at: pending.grammar_truncation.map(|t| t.position),
                    grammar_truncated_source: pending.grammar_truncation.map_or(TruncatedSource::None, |t| t.source),
                    positions });
            }
            self.requests.insert(outcome.id, request);
        }
        trace.then(|| RoundTrace { policy: self.control.label(), block: self.spec.block,
            rounds: self.stats.rounds, short_rounds: self.stats.short_rounds, short_share: self.stats.short_share(),
            explored: self.stats.explored, explore_accepted: self.stats.explore_accepted,
            requests })
    }

    /// Forget a finished request.
    pub fn release(&mut self, id: u64) { self.requests.remove(&id); }

    /// Server-wide state for `/v1/stats`.
    pub fn snapshot(&self) -> serde_json::Value {
        let track = |track: usize, reached: &[u64], accepted: &[u64]| -> Vec<serde_json::Value> {
            self.server[track].iter().enumerate().map(|(position, window)| serde_json::json!({
                "position": position + 1, "window_rate": window.rate(Self::cold(track)), "window_rounds": window.len,
                "reached": reached[position], "accepted": accepted[position],
                "calibration": (track == NEURAL && self.spec.head.scored())
                    .then(|| self.platt[position].theta),
            })).collect()
        };
        serde_json::json!({
            "policy": self.control.label(), "block": self.spec.block, "head": self.spec.head,
            "copy_positions": self.spec.copy, "request_window": REQUEST_WINDOW, "server_window": SERVER_WINDOW,
            "prior_strength": PRIOR_STRENGTH, "fade_rounds": FADE_ROUNDS, "active_requests": self.requests.len(),
            "rounds": self.stats.rounds, "verified_drafts": self.stats.verified_drafts,
            "accepted_drafts": self.stats.accepted_drafts, "short_rounds": self.stats.short_rounds,
            "short_share": self.stats.short_share(),
            "explored": self.stats.explored, "explore_accepted": self.stats.explore_accepted,
            "budget_cut": self.stats.budget_cut, "waited": self.stats.waited,
            "skipped_passes": self.stats.skipped_passes,
            "length_histogram": self.stats.length_histogram,
            "positions": track(NEURAL, &self.stats.position_reached, &self.stats.position_accepted),
            "copy": track(COPY, &self.stats.copy_reached, &self.stats.copy_accepted),
        })
    }
}

fn logit(kind: HeadScore, score: f32) -> f64 {
    let score = f64::from(score);
    match kind {
        HeadScore::Probability | HeadScore::CandidateProbability => {
            let p = score.clamp(1e-6, 1. - 1e-6);
            (p / (1. - p)).ln()
        }
        HeadScore::Logit => score.clamp(-30., 30.),
        HeadScore::None => unreachable!("no per-token score"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(block: usize) -> DraftHistory {
        DraftHistory::new(DrafterSpec { block, head: HeadScore::None, copy: 0 }, DraftControl::History)
    }

    fn outcome(id: u64, proposed: usize, accepted: usize) -> DraftOutcome {
        DraftOutcome { id, proposed, accepted, censored: false }
    }

    /// Deterministic uniform draws in [0, 1).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        /// Leading positions of `n` accepted at `rate` each.
        fn accepted(&mut self, n: usize, rate: f64) -> usize {
            (0..n).take_while(|_| self.next() < rate).count()
        }
    }

    #[test]
    fn a_cold_server_drafts_the_whole_block() {
        let mut policy = policy(7);
        assert_eq!(policy.plan(&[(1, 7), (2, 3), (3, 0)], 64), [7, 3, 0]);
        assert_eq!(policy.probability(9, 6), 1.);
    }

    #[test]
    fn probability_is_the_request_window_shrunk_to_the_server_rate() {
        let mut policy = policy(4);
        // Another request teaches the server: position 0 accepted 3 of 4, position 1 1 of 3.
        for accepted in [2, 1, 1, 0] {
            policy.plan(&[(9, 4)], 64);
            policy.observe(&[outcome(9, 4, accepted)], false);
        }
        assert_eq!(policy.probability(1, 0), 0.75);
        assert!((policy.probability(1, 1) - 1. / 3.).abs() < 1e-12);
        // Request 1 accepts position 0 twice and misses it once.
        for accepted in [1, 0, 1] {
            policy.plan(&[(1, 1)], 64);
            policy.observe(&[outcome(1, 1, accepted)], false);
        }
        assert_eq!(policy.requests[&1].prior_strength(), 0.);
        assert!((policy.probability(1, 0) - 2. / 3.).abs() < 1e-12);
    }

    #[test]
    fn each_position_is_judged_alone_and_the_stop_is_explored() {
        let mut policy = policy(7);
        // Position 2 misses every time it is reached; positions 0 and 1 never do.
        for _ in 0..REQUEST_WINDOW {
            policy.plan(&[(1, 7)], 64);
            policy.observe(&[outcome(1, 7, 2)], false);
        }
        assert!(policy.probability(1, 0) > KEEP_CUT && policy.probability(1, 1) > KEEP_CUT);
        assert!(policy.probability(1, 2) <= KEEP_CUT);
        // Two kept positions plus the explored stop; nothing past it.
        assert_eq!(policy.plan(&[(1, 7)], 64), [3]);
        let trace = policy.observe(&[outcome(1, 3, 2)], true).unwrap();
        let positions = &trace.requests[0].positions;
        assert_eq!(positions.iter().map(|p| p.explore).collect::<Vec<_>>(), [false, false, true]);
        assert_eq!(positions.iter().map(|p| p.outcome).collect::<Vec<_>>(), [Some(true), Some(true), Some(false)]);
        // Position 2 was explored from the second round on: one miss already puts it under the cut.
        assert_eq!((policy.stats().explored, policy.stats().explore_accepted), (8, 0));
    }

    #[test]
    fn server_prior_fades_exactly_to_zero_and_unknown_positions_explore() {
        let mut policy = policy(7);
        assert_eq!(Request::default().prior_strength(), 8.);
        for round in 0..12 {
            policy.plan(&[(1, 1)], 64);
            policy.observe(&[outcome(1, 1, 1)], false);
            let request = &policy.requests[&1];
            if round + 1 >= FADE_ROUNDS as usize { assert_eq!(request.prior_strength(), 0.); }
        }
        assert_eq!(policy.probability(1, 1), 0., "unreached suffix must not inherit the server after fade");
        assert_eq!(policy.plan(&[(1, 7)], 64), [2], "one known position plus unknown explore");
    }

    #[test]
    fn prose_request_overcomes_code_conditioned_server_within_its_window() {
        let mut policy = policy(7);
        for _ in 0..40 {
            policy.plan(&[(9, 7)], 64);
            policy.observe(&[outcome(9, 7, 7)], false);
        }
        // First position always agrees; each subsequent position agrees with
        // probability .3. This deterministic ten-round cycle reaches P2 on
        // every round and accepts it exactly three times.
        let accepted = [1, 1, 2, 1, 1, 2, 1, 1, 2, 1];
        let mut shortened = None;
        for round in 0..REQUEST_WINDOW {
            let depth = policy.plan(&[(1, 7)], 64)[0];
            policy.observe(&[outcome(1, depth, accepted[round].min(depth))], false);
            if policy.plan(&[(1, 7)], 64)[0] <= 3 { shortened = Some(round + 1); break; }
        }
        assert!(shortened.is_some(), "code-conditioned prior prevents request adaptation");
    }

    #[test]
    fn a_suppressed_position_recovers_within_the_request_window() {
        let mut policy = policy(5);
        for _ in 0..REQUEST_WINDOW {
            policy.plan(&[(1, 5)], 64);
            policy.observe(&[outcome(1, 5, 1)], false);
        }
        // Position 1 is suppressed for the request and for the server.
        assert_eq!(policy.plan(&[(1, 5)], 64), [2]);
        policy.observe(&[outcome(1, 2, 1)], false);
        // The drafter turns good: every explore of position 1 is now accepted.
        let mut rounds = 0;
        loop {
            let length = policy.plan(&[(1, 5)], 64)[0];
            if policy.requests[&1].pending.as_ref().unwrap().keep >= 2 { policy.observe(&[outcome(1, length, length)], false); break; }
            assert_eq!(length, 2);
            policy.observe(&[outcome(1, length, length)], false);
            rounds += 1;
            assert!(rounds <= REQUEST_WINDOW, "position 1 still suppressed after a full window");
        }
        // And the block refills one explored position at a time.
        for _ in 0..REQUEST_WINDOW {
            let length = policy.plan(&[(1, 5)], 64)[0];
            policy.observe(&[outcome(1, length, length)], false);
        }
        assert_eq!(policy.plan(&[(1, 5)], 64), [5]);
    }

    #[test]
    fn rounds_without_a_reach_age_out_of_the_request_window() {
        let mut policy = policy(4);
        for _ in 0..REQUEST_WINDOW {
            policy.plan(&[(1, 4)], 64);
            policy.observe(&[outcome(1, 4, 0)], false);
        }
        assert_eq!(policy.requests[&1].counts(NEURAL, 0), (0, 8));
        // Eight rounds with no room (no drafts) push the misses out.
        for _ in 0..REQUEST_WINDOW {
            assert_eq!(policy.plan(&[(1, 0)], 64), [0]);
            policy.observe(&[outcome(1, 0, 0)], false);
        }
        assert_eq!(policy.requests[&1].counts(NEURAL, 0), (0, 0));
    }

    #[test]
    fn no_request_stays_at_one_draft_when_real_acceptance_is_high() {
        for block in [3, 5, 7, 8, 16] {
            let mut policy = policy(block);
            let mut rng = Rng(block as u64);
            // Start from the worst state: every window says position 0 always misses.
            for _ in 0..SERVER_WINDOW {
                policy.plan(&[(1, block)], 64);
                policy.observe(&[outcome(1, block, 0)], false);
            }
            assert_eq!(policy.plan(&[(1, block)], 64), [1]);
            policy.observe(&[outcome(1, 1, 0)], false);
            let (mut short, mut drafts, mut fixed) = (0, 0, 0);
            let rounds = 2000;
            for round in 0..rounds {
                let length = policy.plan(&[(1, block)], 64)[0];
                let run = rng.accepted(block, 0.92);
                policy.observe(&[outcome(1, length, run.min(length))], false);
                if round >= 400 {
                    short += usize::from(length <= 1);
                    drafts += run.min(length);
                    fixed += run;
                }
            }
            assert!(short * 50 < rounds - 400, "block {block}: {short} short rounds");
            // The product rule verifies the prefix whose estimated survival stays above the
            // cut: native blocks keep nearly every accepted token, a 16-wide block gives up
            // its unlikely tail (0.92^k falls under 0.3 past k = 14, sooner on noisy windows).
            let floor = if block <= 8 { 0.97 } else { 0.8 };
            assert!(drafts as f64 >= floor * fixed as f64, "block {block}: kept {drafts} of {fixed}");
        }
    }

    #[test]
    fn the_server_window_rolls() {
        let mut policy = policy(2);
        for _ in 0..SERVER_WINDOW {
            policy.plan(&[(1, 1)], 64);
            policy.observe(&[outcome(1, 1, 0)], false);
            policy.release(1);
        }
        assert_eq!(policy.probability(2, 0), 0.);
        for round in 1..=SERVER_WINDOW {
            policy.plan(&[(1, 1)], 64);
            policy.observe(&[outcome(1, 1, 1)], false);
            policy.release(1);
            assert!((policy.probability(2, 0) - round as f64 / SERVER_WINDOW as f64).abs() < 1e-12);
        }
        assert_eq!(policy.server[NEURAL][0].len, SERVER_WINDOW);
        // Position 1 was never reached: still cold.
        assert_eq!(policy.server[NEURAL][1].len, 0);
        assert_eq!(policy.stats().position_reached, [2 * SERVER_WINDOW as u64, 0]);
    }

    #[test]
    fn censored_rounds_and_unreached_positions_are_not_misses() {
        let mut policy = policy(5);
        policy.plan(&[(1, 5)], 64);
        // Accepted two, then a stop token: position 2 was never judged.
        policy.observe(&[DraftOutcome { id: 1, proposed: 5, accepted: 2, censored: true }], false);
        assert_eq!(policy.stats().position_reached, [1, 1, 0, 0, 0]);
        assert_eq!(policy.stats().position_accepted, [1, 1, 0, 0, 0]);
        policy.plan(&[(1, 5)], 64);
        // A real miss at position 2: positions 3 and 4 stay unreached.
        policy.observe(&[outcome(1, 5, 2)], false);
        assert_eq!(policy.stats().position_reached, [2, 2, 1, 0, 0]);
        assert_eq!(policy.stats().position_accepted, [2, 2, 0, 0, 0]);
        assert_eq!(policy.requests[&1].counts(NEURAL, 2), (0, 1));
        assert_eq!(policy.requests[&1].counts(NEURAL, 3), (0, 0));
        // Grammar truncation: only what was verified is booked.
        policy.plan(&[(1, 5)], 64);
        policy.observe(&[outcome(1, 1, 1)], false);
        assert_eq!(policy.stats().position_reached, [3, 2, 1, 0, 0]);
    }

    #[test]
    fn trained_head_keeps_while_the_calibrated_product_clears_the_cut_and_explores_the_stop() {
        let spec = DrafterSpec { block: 4, head: HeadScore::Probability, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        assert_eq!(policy.plan(&[(1, 4)], 64), [4]);
        // Each position clears 0.3 alone, but 0.7 * 0.6 = 0.42 > 0.3 and 0.42 * 0.6 = 0.252 does not.
        assert_eq!(policy.refine(1, 4, Some(&[0.7, 0.6, 0.6, 0.99])), 3);
        let trace = policy.observe(&[outcome(1, 3, 2)], true).unwrap();
        let req = &trace.requests[0];
        assert_eq!((req.keep, req.proposed), (2, 3));
        let explore = &req.positions[2];
        assert!(explore.explore && explore.calibrated.unwrap() > KEEP_CUT, "the stop is the product, not the token");
        assert_eq!(explore.outcome, Some(false));
        assert_eq!(policy.stats().explored, 1);
    }

    #[test]
    fn raw_probability_is_calibrated_online_on_reached_positions_and_keyed_by_product() {
        let spec = DrafterSpec { block: 4, head: HeadScore::CandidateProbability, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        // A cold calibration is the identity: 0.9 * 0.5 = 0.45 keeps two, 0.45 * 0.6 = 0.27 stops.
        assert_eq!(policy.plan(&[(1, 4)], 64), [4]);
        assert_eq!(policy.refine(1, 4, Some(&[0.9, 0.5, 0.6, 0.99])), 3);
        policy.observe(&[outcome(1, 3, 0)], false);
        // Overconfident 0.9 that the target keeps rejecting at position 0.
        for _ in 0..64 {
            assert_eq!(policy.plan(&[(1, 4)], 64), [4]);
            policy.refine(1, 4, Some(&[0.9; 4]));
            policy.observe(&[outcome(1, 1, 0)], false);
        }
        // Only reached positions train: position 0 was judged every round, position 3 never.
        assert!(policy.platt[0].theta != [1., 0.] && policy.platt[3].theta == [1., 0.]);
        assert_eq!(policy.plan(&[(1, 4)], 64), [4]);
        // Calibrated 0.9 at position 0 is now under the cut: nothing kept, only the explore.
        assert_eq!(policy.refine(1, 4, Some(&[0.9, 0.99, 0.99, 0.99])), 1);
        let trace = policy.observe(&[outcome(1, 1, 0)], true).unwrap();
        let first = &trace.requests[0].positions[0];
        assert!(first.calibrated.unwrap() < KEEP_CUT && first.score == first.calibrated);
        assert!((first.head.unwrap() - 0.9).abs() < 1e-6, "the raw score stays in the trace");
    }

    /// Rounds whose time is exactly `base + per_row * rows` at each listed row count.
    fn feed(cost: &mut RoundCost, context: usize, base: f64, per_row: f64, rows: &[usize], repeats: usize) {
        for _ in 0..repeats { for &r in rows { cost.observe(context, r, base + per_row * r as f64); } }
    }

    #[test]
    fn round_cost_is_cold_until_warm_then_recovers_the_line_per_band() {
        let mut cost = RoundCost::default();
        // Cold: no line, the history cut.
        assert_eq!((cost.ratio(0, 8), cost.cut(0, 8)), (None, KEEP_CUT));
        // One row count alone never identifies a line, however many rounds.
        feed(&mut cost, 0, 0.040, 0.002, &[64], 100);
        assert_eq!(cost.cut(0, 8), KEEP_CUT);
        // Two row counts, warm: N = 40 ms, e = 2 ms/row.
        feed(&mut cost, 0, 0.040, 0.002, &[8, 32], 20);
        let (intercept, slope) = cost.line(0).unwrap();
        assert!((intercept - 0.040).abs() < 1e-9 && (slope - 0.002).abs() < 1e-9);
        // x = (N / n) / e: 20 at C1, 2.5 at C8.
        assert!((cost.ratio(0, 1).unwrap() - 20.).abs() < 1e-6 && (cost.ratio(0, 8).unwrap() - 2.5).abs() < 1e-6);
        // Bands are independent: 128K is still cold.
        assert_eq!(cost.cut(131_072, 8), KEEP_CUT);
    }

    #[test]
    fn clamped_cut_is_k_over_x_plus_m_within_its_clamps() {
        let mut cost = RoundCost::default();
        feed(&mut cost, 40_000, 0.040, 0.002, &[8, 32, 64], 20);
        let expect = |n: usize| (clamped::K / ((0.040 / n as f64) / 0.002 + clamped::M)).clamp(clamped::LO, clamped::HI);
        for n in [1, 2, 4, 8, 16] { assert!((cost.cut(40_000, n) - expect(n)).abs() < 1e-9, "C{n}"); }
        // C1: x = 20, 2 / 21 < LO, so the cut is LO. C16: x = 1.25, 2 / 2.25 > HI, so HI.
        assert_eq!((cost.cut(40_000, 1), cost.cut(40_000, 16)), (clamped::LO, clamped::HI));
        assert!(cost.cut(40_000, 4) > clamped::LO && cost.cut(40_000, 4) < clamped::HI);
    }

    #[test]
    fn round_cost_follows_a_changed_regime() {
        let mut cost = RoundCost::default();
        feed(&mut cost, 0, 0.040, 0.002, &[8, 32], 40);
        feed(&mut cost, 0, 0.040, 0.008, &[8, 32], 40);
        // Forty rounds per point at decay 0.9 forget the old slope.
        assert!((cost.line(0).unwrap().1 - 0.008).abs() < 1e-4);
    }

    #[test]
    fn clamped_keeps_by_the_same_product_against_the_round_cut() {
        let spec = DrafterSpec { block: 4, head: HeadScore::Probability, copy: 0 };
        let mut fixed = DraftHistory::new(spec, DraftControl::History);
        let mut clamped = DraftHistory::new(spec, DraftControl::History).with_cut_rule(CutRule::Clamped);
        let scores = [0.9, 0.6, 0.7, 0.6];
        // Cold clamped is exactly history: cut 0.3, 0.9*0.6*0.7 = 0.378 > 0.3 keeps three.
        for policy in [&mut fixed, &mut clamped] {
            policy.begin_round(0, 8);
            assert_eq!(policy.plan(&[(1, 4)], 64), [4]);
            assert_eq!(policy.refine(1, 4, Some(&scores)), 4);
            policy.observe(&[outcome(1, 4, 4)], false);
        }
        // Warm the cost so C8 lands on HI = 0.45: 0.9*0.6 = 0.54 > 0.45, *0.7 = 0.378 < 0.45.
        for r in [8, 32, 64] { for _ in 0..20 { clamped.observe_cost(0, r, 0.010 + 0.002 * r as f64); } }
        clamped.begin_round(0, 8);
        assert_eq!(clamped.round_cut(), clamped::HI);
        assert_eq!(clamped.plan(&[(1, 4)], 64), [4]);
        assert_eq!(clamped.refine(1, 4, Some(&scores)), 3, "two kept plus the explore");
        // history ignores the cost entirely.
        for r in [8, 32, 64] { for _ in 0..20 { fixed.observe_cost(0, r, 0.010 + 0.002 * r as f64); } }
        fixed.begin_round(0, 8);
        assert_eq!(fixed.round_cut(), KEEP_CUT);
    }

    #[test]
    fn settle_ranks_next_scored_token_and_preserves_prefixes() {
        for (head, a, b) in [(HeadScore::CandidateProbability, [0.6, 0.99], [0.9, 0.8]),
            (HeadScore::Logit, [0., 4.], [2., 1.])] {
            let mut policy = DraftHistory::new(DrafterSpec { block: 2, head, copy: 0 }, DraftControl::History);
            assert_eq!(policy.plan(&[(1, 2), (2, 2)], 64), [2, 2]);
            assert_eq!(policy.refine(1, 2, Some(&a)), 2);
            assert_eq!(policy.refine(2, 2, Some(&b)), 2);
            assert_eq!(policy.settle(&[1, 2], 4), [0, 2]);
        }
    }

    /// One round of a scored drafter as a serve loop runs it: plan, scores, settle, verify, observe.
    /// Returns what the pass drafted and what was verified.
    fn scored_round(policy: &mut DraftHistory, rng: &mut Rng, requests: &[(u64, usize)], rows: usize)
        -> (Vec<usize>, Vec<usize>) {
        let depths = policy.plan(requests, rows);
        for (&(id, _), &depth) in requests.iter().zip(&depths) {
            let scores: Vec<f32> = (0..depth).map(|_| (0.3 + 0.7 * rng.next()) as f32).collect();
            policy.refine(id, depth, Some(&scores));
        }
        let ids: Vec<u64> = requests.iter().map(|&(id, _)| id).collect();
        let granted = policy.settle_with_padding(&ids, rows, |_| None);
        assert!(ids.len() + granted.iter().sum::<usize>() <= rows.max(ids.len()));
        assert!(granted.iter().zip(&depths).all(|(granted, depth)| granted <= depth));
        let outcomes: Vec<_> = ids.iter().zip(&granted).map(|(&id, &n)| outcome(id, n, rng.accepted(n, 0.7))).collect();
        policy.observe(&outcomes, false);
        (depths, granted)
    }

    fn scored(block: usize) -> DraftHistory {
        DraftHistory::new(DrafterSpec { block, head: HeadScore::CandidateProbability, copy: 0 }, DraftControl::History)
    }

    #[test]
    fn everybody_drafts_a_whole_block_while_two_rows_are_free_for_each() {
        for (rows, most) in [(64, 21), (128, 42)] {
            let (mut policy, mut rng) = (scored(15), Rng(7));
            for round in 0..200 {
                for requests in [1, 8, 16, most] {
                    // Rooms differ, and one request has none.
                    let requests: Vec<_> = (0..requests).map(|id| (id as u64, if id == 5 { 0 } else { 1 + (id + round) % 20 })).collect();
                    let (depths, _) = scored_round(&mut policy, &mut rng, &requests, rows);
                    assert_eq!(depths, requests.iter().map(|&(_, room)| room.min(15)).collect::<Vec<_>>());
                }
            }
            assert_eq!(policy.stats().waited, 0);
            assert!(policy.plan(&(0..=most).map(|id| (id as u64, 15)).collect::<Vec<_>>(), rows).contains(&0));
        }
    }

    #[test]
    fn a_pass_covers_half_as_many_requests_as_free_rows_and_nobody_starves() {
        // At one free row for two or more requests no pass is worth its time.
        for (rows, requests, blocks) in [(64, 24, 20), (64, 32, 16), (64, 40, 12), (64, 62, 1), (64, 63, 0), (64, 64, 0), (64, 80, 0),
            (128, 40, 40), (128, 48, 40), (128, 64, 32), (128, 128, 0)] {
            let (mut policy, mut rng) = (scored(5), Rng(11));
            let active: Vec<_> = (0..requests as u64).map(|id| (id, 5)).collect();
            let (mut last, mut drafts, mut turns) = (vec![0; requests], vec![0; requests], vec![0; requests]);
            for round in 1..=1000 {
                let (depths, granted) = scored_round(&mut policy, &mut rng, &active, rows);
                assert_eq!(depths.iter().filter(|&&depth| depth == 5).count(), blocks, "{rows} rows, {requests} requests");
                assert_eq!(depths.iter().filter(|&&depth| depth == 0).count(), requests - blocks);
                for i in 0..requests {
                    if depths[i] > 0 { last[i] = round; turns[i] += 1; }
                    drafts[i] += granted[i];
                    if blocks > 0 { assert!(round - last[i] < requests.div_ceil(blocks), "request {i} waits since round {}", last[i]); }
                }
            }
            assert_eq!(policy.stats().waited, 1000 * (requests - blocks) as u64);
            if blocks > 0 {
                let (first, last) = (turns.iter().min().unwrap(), turns.iter().max().unwrap());
                assert!(last - first <= 1, "{rows} rows, {requests} requests: {first} to {last} turns");
                let (least, most) = (drafts.iter().min().unwrap(), drafts.iter().max().unwrap());
                assert!(*least > 0 && *most < 3 * least, "{rows} rows, {requests} requests: {least} to {most} drafts");
            }
        }
    }

    /// Plays `rounds` rounds in which one without a pass takes `plain` ms, a pass `pass` ms more, and each pass
    /// adds `drafts` accepted tokens. Returns which rounds had a pass; every pass is one of the turn rule's own.
    fn passes(policy: &mut DraftHistory, requests: usize, rows: usize, rounds: usize, plain: f64, pass: f64, drafts: usize) -> Vec<bool> {
        let active: Vec<_> = (0..requests as u64).map(|id| (id, 5)).collect();
        let blocks = ((rows - requests) / ROWS_PER_BLOCK).min(requests);
        (0..rounds).map(|_| {
            let depths = policy.plan(&active, rows);
            let drafting = depths.iter().filter(|&&depth| depth > 0).count();
            assert!(drafting == 0 || drafting == blocks);
            let mut left = drafts;
            let outcomes: Vec<_> = active.iter().zip(&depths).map(|(&(id, _), &depth)| {
                let n = depth.min(left);
                left -= n;
                policy.refine(id, depth, Some(&vec![0.9; depth]));
                outcome(id, n, n)
            }).collect();
            policy.observe_pass(&outcomes, (plain + if drafting > 0 { pass } else { 0. }) / 1e3);
            policy.observe(&outcomes, false);
            drafting > 0
        }).collect()
    }
    fn count(passes: &[bool]) -> usize { passes.iter().filter(|&&pass| pass).count() }

    #[test]
    fn a_pass_that_costs_more_than_it_brings_runs_only_as_a_probe() {
        // LFM3 at 40 requests: 15 more tokens are 38 %, 1.5 ms on top of 2.9 are 52 %.
        let mut policy = scored(5);
        let tried = passes(&mut policy, 40, 64, 3200, 2.9, 1.5, 15);
        assert_eq!(tried[..2], [true, false]);
        assert!((100..=101).contains(&count(&tried)), "{}", count(&tried));
        assert_eq!(policy.stats().skipped_passes as usize, 3200 - count(&tried));
        // Ling-3.3: 38 % more tokens for 19 % more time.
        let kept = count(&passes(&mut scored(5), 40, 64, 3200, 52., 10., 15));
        assert!((3099..=3100).contains(&kept), "{kept}");
    }

    #[test]
    fn a_new_count_is_judged_at_once_with_the_blocks_its_pass_has() {
        // Two accepted drafts in three blocks: 8 tokens at 40 requests with 12 blocks, 13 at 24 with 20.
        // Half a round more time is too much for 8 of 40 and worth it for 13 of 24. 330 rounds end between two probes.
        let mut policy = scored(5);
        assert!(count(&passes(&mut policy, 40, 64, 330, 2.9, 1.45, 8)) <= 11);
        assert_eq!(count(&passes(&mut policy, 24, 64, 20, 2.9, 1.45, 13)), 20);
        let mut policy = scored(5);
        assert!(count(&passes(&mut policy, 24, 64, 330, 2.9, 1.45, 13)) >= 318);
        assert_eq!(count(&passes(&mut policy, 40, 64, 20, 2.9, 1.45, 8)), 0);
    }

    #[test]
    fn a_larger_pass_that_looked_too_cheap_is_given_up_without_a_probe() {
        // At 24 requests the pass takes far longer than its last ones at 40 did, more than its tokens are worth.
        let mut policy = scored(5);
        assert!(count(&passes(&mut policy, 40, 64, 330, 2.9, 0.5, 8)) >= 318);
        let after = passes(&mut policy, 24, 64, 20, 2.9, 2.5, 13);
        assert!(after[0] && !after[10..].contains(&true), "{after:?}");
    }

    #[test]
    fn new_drafts_and_low_counts_do_not_mislead_it() {
        let mut policy = scored(5);
        passes(&mut policy, 40, 64, 320, 2.9, 1.5, 15);
        // Rounds of a low count, fast without a pass, do not make drafting look better at a high one:
        // tokens per second over both counts did that.
        passes(&mut policy, 22, 64, 64, 2.8, 1.9, 26);
        assert!(count(&passes(&mut policy, 40, 64, 64, 2.9, 1.5, 15)) <= 3);
        // The texts get easier: a few probes show it.
        passes(&mut policy, 40, 64, 320, 2.9, 1.5, 30);
        assert!(count(&passes(&mut policy, 40, 64, 320, 2.9, 1.5, 30)) >= 310);
    }

    #[test]
    fn a_pass_is_never_skipped_while_rows_are_enough_or_nothing_is_timed() {
        for (rows, requests) in [(64, 1), (64, 16), (64, 21), (128, 40), (128, 42)] {
            let mut policy = scored(5);
            assert_eq!(count(&passes(&mut policy, requests, rows, 200, 1., 100., 0)), 200);
            assert_eq!(policy.stats().skipped_passes, 0);
        }
        // A full batch leaves requests out too, but no row is short.
        assert_eq!(scored(5).with_batch(16).turns(&(0..20).map(|id| (id, 5)).collect::<Vec<_>>(), 64, true, |_| true).1, None);
        // Without round times every round drafts.
        let (mut policy, active) = (scored(5), (0..40).map(|id| (id, 5)).collect::<Vec<_>>());
        for _ in 0..100 { assert!(scored_round(&mut policy, &mut Rng(3), &active, 64).0.contains(&5)); }
    }

    #[test]
    fn rounds_without_a_pass_cost_nobody_their_place() {
        let active: Vec<_> = (0..40).map(|id| (id, 5)).collect();
        let (mut policy, mut passes) = (scored(5), Vec::new());
        for _ in 0..400 {
            let depths = policy.plan(&active, 64);
            let drafting: Vec<_> = (0..40).filter(|&i| depths[i] > 0).collect();
            let drafted = !drafting.is_empty();
            if drafted { passes.push(drafting); }
            let outcomes: Vec<_> = active.iter().map(|&(id, _)| outcome(id, 0, 0)).collect();
            policy.observe_pass(&outcomes, if drafted { 0.02 } else { 0.01 });
            policy.observe(&outcomes, false);
        }
        // Twelve a pass: everybody drafts within any four, however many rounds lie between them.
        assert!(passes.len() >= 10 && policy.stats().skipped_passes > 350);
        for four in passes.windows(4) { assert!((0..40).all(|i| four.iter().any(|pass| pass.contains(&i)))); }
    }

    #[test]
    fn a_turn_follows_the_wait_through_arrivals_and_requests_without_room() {
        let mut policy = scored(4);
        // Two blocks for three requests with room. The fourth never drafts and takes no turn.
        let mut requests = vec![(1, 4), (2, 4), (3, 4), (4, 0)];
        assert_eq!(policy.plan(&requests, 8), [4, 4, 0, 0]);
        assert_eq!(policy.plan(&requests, 8), [4, 0, 4, 0]);
        assert_eq!(policy.plan(&requests, 8), [0, 4, 4, 0]);
        // The first in the queue finishes. A new request takes its slot, not its place.
        policy.release(1);
        requests[0] = (9, 4);
        assert_eq!(policy.plan(&requests, 8), [0, 4, 4, 0]);
        assert_eq!(policy.plan(&requests, 8), [4, 4, 0, 0]);
        // With enough rows everybody drafts again.
        assert_eq!(policy.plan(&requests, 64), [4, 4, 4, 0]);
        // A pass that holds one request gives each its turn.
        let mut narrow = scored(4).with_batch(1);
        assert_eq!([(); 3].map(|()| narrow.plan(&requests, 64)), [[4, 0, 0, 0], [0, 4, 0, 0], [0, 0, 4, 0]]);
        // A fixed length measures what it says: only the budget and the pass's size cut it.
        let mut fixed = DraftHistory::new(policy.spec(), DraftControl::Fixed(1));
        assert_eq!(fixed.plan(&requests, 7), [1, 1, 1, 0]);
        let mut fixed = fixed.with_batch(2);
        assert_eq!([(); 2].map(|()| fixed.plan(&requests, 64)), [[1, 1, 0, 0], [1, 0, 1, 0]]);
    }

    #[test]
    #[should_panic(expected = "a draft pass holds at least one request")]
    fn a_batch_of_none_is_refused() { let _ = scored(4).with_batch(0); }

    #[test]
    fn newcomers_never_overtake_a_waiting_request() {
        // One block, and every round the other request is a new one, before or after the old one in the list.
        for old in [0, 1] {
            let mut policy = scored(4);
            let mut waited = 0;
            for round in 0..1000 {
                let mut requests = [(1, 4); 2];
                requests[1 - old].0 = 1000 + round;
                let depths = policy.plan(&requests, 4);
                assert_eq!(depths.iter().filter(|&&depth| depth > 0).count(), 1);
                waited = if depths[old] > 0 { 0 } else { waited + 1 };
                assert!(waited < 2, "round {round}: the old request waits for {waited} rounds");
                policy.release(1000 + round);
            }
        }
        // Any churn: whoever stays drafts within `requests / blocks` rounds from its first one on.
        for (rows, count, churn) in [(64, 24, 20), (64, 40, 12), (64, 40, 39), (64, 60, 30), (128, 64, 40)] {
            let (mut policy, mut rng) = (scored(5), Rng(5));
            let blocks: usize = (rows - count) / ROWS_PER_BLOCK;
            let (mut next, mut longest) = (count as u64, 0);
            let mut active: Vec<(u64, usize)> = (0..count as u64).map(|id| (id, 0)).collect();
            for round in 0..1000 {
                let depths = policy.plan(&active.iter().map(|&(id, _)| (id, 5)).collect::<Vec<_>>(), rows);
                assert_eq!(depths.iter().filter(|&&depth| depth > 0).count(), blocks);
                for ((_, waited), &depth) in active.iter_mut().zip(&depths) {
                    *waited = if depth > 0 { 0 } else { *waited + 1 };
                    longest = longest.max(*waited);
                    assert!(*waited < count.div_ceil(blocks), "{rows} rows, {count} requests, round {round}");
                }
                for _ in 0..churn {
                    // The first request always stays. A new one takes a random place in the list.
                    let gone = 1 + (rng.next() * (count - 1) as f64) as usize;
                    if active[gone].0 == 0 { continue; }
                    policy.release(active.remove(gone).0);
                    active.insert((rng.next() * count as f64) as usize, (next, 0));
                    next += 1;
                }
            }
            assert!(longest > 0);
        }
    }

    #[test]
    fn a_request_without_a_block_takes_no_turn_and_keeps_its_copies() {
        // 40 requests, 64 rows, 12 blocks. The 12 oldest are past the drafter's last position.
        let spec = DrafterSpec { block: 5, head: HeadScore::Probability, copy: 8 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        let requests: Vec<_> = (0..40).map(|id| (id, 5)).collect();
        policy.plan_where(&requests[..12], 64, |_| false);
        let mut waited = [0; 40];
        for _ in 0..1000 {
            let depths = policy.plan_where(&requests, 64, |i| i >= 12);
            assert_eq!(depths[..12], [0; 12]);
            assert_eq!(depths[12..].iter().filter(|&&depth| depth == 5).count(), 12);
            for i in 12..40 {
                waited[i] = if depths[i] > 0 { 0 } else { waited[i] + 1 };
                assert!(waited[i] < 28_usize.div_ceil(12), "request {i}");
            }
            assert_eq!(policy.extend_copy(0, 8), 1, "its room is still there for a copy");
        }
        assert_eq!(policy.stats().waited, 1000 * 16);
        // 21 of them no longer wait although more are active.
        assert_eq!(policy.plan_where(&requests, 82, |i| i >= 19).iter().filter(|&&depth| depth > 0).count(), 21);
        // A block becomes possible later: the request queues up there, behind the one that waits already.
        let mut policy = scored(4);
        let two = [(1, 4), (2, 4)];
        assert_eq!(policy.plan_where(&two, 4, |i| i == 1), [0, 4]);
        assert_eq!(policy.plan_where(&two, 4, |i| i == 1), [0, 4]);
        assert_eq!([(); 3].map(|()| policy.plan(&two, 4)), [[0, 4], [4, 0], [0, 4]]);
    }

    #[test]
    fn unscored_mtp_ignores_scores() {
        let mut policy = policy(4);
        for _ in 0..REQUEST_WINDOW {
            let proposed = policy.plan(&[(1, 4)], 64)[0];
            policy.observe(&[outcome(1, proposed, 1)], false);
        }
        assert_eq!(policy.plan(&[(1, 4)], 64), [2]);
        assert_eq!(policy.refine(1, 2, Some(&[0.9, 0.01])), 2);
    }

    #[test]
    fn head_calibration_trains_on_reached_positions_only() {
        let spec = DrafterSpec { block: 3, head: HeadScore::Logit, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::Fixed(3));
        let before = policy.platt[2].theta;
        // An overconfident head at position 0: says 0.88, accepted half the time.
        for round in 0..400 {
            policy.plan(&[(1, 3)], 64);
            policy.refine(1, 3, Some(&[2., 2., 2.]));
            policy.observe(&[outcome(1, 3, round % 2)], false);
        }
        let calibrated = policy.platt[0].apply(2.);
        assert!((calibrated - 0.5).abs() < 0.1, "calibrated {calibrated}");
        // Position 1 was reached on accepted rounds only and always missed; position 2 never.
        assert!(policy.platt[1].apply(2.) < 0.2);
        assert_eq!(policy.platt[2].theta, before);
    }

    #[test]
    fn the_row_budget_goes_to_the_most_probable_positions() {
        let mut policy = policy(4);
        // Request 1 accepts everything, request 2 only position 0, request 3 nothing.
        for _ in 0..REQUEST_WINDOW {
            policy.plan(&[(1, 4), (2, 4), (3, 4)], 64);
            policy.observe(&[outcome(1, 4, 4), outcome(2, 4, 1), outcome(3, 4, 0)], false);
        }
        let requests = [(1, 4), (2, 4), (3, 4)];
        // Unbound: 4 kept, 1 kept + explore, explore alone.
        assert_eq!(policy.plan(&requests, 64), [4, 2, 1]);
        policy.observe(&[outcome(1, 4, 4), outcome(2, 2, 1), outcome(3, 1, 0)], false);
        // Three anchors plus five drafts: the explores (lowest probability) go first.
        assert_eq!(policy.plan(&requests, 8), [4, 1, 0]);
        policy.observe(&[outcome(1, 4, 4), outcome(2, 1, 1), outcome(3, 0, 0)], false);
        // Allocate by probability, not a fixture-specific cross-position rank.
        let mut unbounded = policy.clone();
        let wanted = unbounded.plan(&requests, 64);
        let granted = policy.plan(&requests, 6);
        assert_eq!(granted.iter().sum::<usize>(), 3);
        // Only each prefix's next row is eligible: a later p=1 cannot
        // outrank another request before its lower-p predecessor is granted.
        let mut replayed = vec![0usize; requests.len()];
        for _ in 0..granted.iter().sum::<usize>() {
            let eligible: Vec<_> = requests.iter().enumerate().filter(|(index, _)| replayed[*index] < wanted[*index])
                .map(|(index, &(id, _))| (index, unbounded.probability(id, replayed[index]))).collect();
            let best = eligible.iter().map(|(_, p)| *p).fold(f64::NEG_INFINITY, f64::max);
            let chosen = eligible.iter().filter(|(index, p)| *p == best && replayed[*index] < granted[*index])
                .min_by_key(|(index, _)| (replayed[*index], requests[*index].0))
                .expect("granted prefix must include a highest-probability eligible row").0;
            assert!(eligible.iter().all(|(_, p)| best >= *p));
            replayed[chosen] += 1;
        }
        assert_eq!(replayed, granted);
        let cut = policy.stats().budget_cut;
        assert!(cut >= 4);
        policy.observe(&[outcome(1, 2, 2), outcome(2, 1, 1), outcome(3, 0, 0)], false);
        // Anchors alone.
        assert_eq!(policy.plan(&requests, 3), [0, 0, 0]);
        // Equal probabilities alternate, the older request first.
        let mut policy = self::policy(4);
        assert_eq!(policy.plan(&[(7, 4), (5, 4)], 5), [1, 2]);
    }

    #[test]
    fn fixed_and_off_ignore_history_but_keep_recording_it() {
        let spec = DrafterSpec { block: 7, head: HeadScore::None, copy: 32 };
        let mut fixed = DraftHistory::new(spec, DraftControl::Fixed(9));
        assert_eq!(fixed.control(), DraftControl::Fixed(7));
        for _ in 0..REQUEST_WINDOW {
            assert_eq!(fixed.plan(&[(1, 7), (2, 3)], 64), [7, 3]);
            assert_eq!(fixed.extend_copy(1, 32), 0);
            fixed.observe(&[outcome(1, 7, 0), outcome(2, 3, 0)], false);
        }
        assert_eq!(fixed.stats().position_reached[0], 16);
        assert_eq!(fixed.stats().explored, 0);
        // The row budget still caps a fixed width.
        assert_eq!(fixed.plan(&(0..16).map(|id| (id, 7)).collect::<Vec<_>>(), 24).iter().sum::<usize>(), 8);
        let mut off = DraftHistory::new(spec, DraftControl::Off);
        assert_eq!(off.plan(&[(1, 7)], 64), [0]);
        assert_eq!(off.max_positions(), 0);
    }

    #[test]
    fn copies_are_a_second_track_that_starts_at_one_explored_position() {
        let spec = DrafterSpec { block: 4, head: HeadScore::None, copy: 32 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        let mut lengths = Vec::new();
        for _ in 0..40 {
            assert_eq!(policy.plan(&[(1, 64)], 64), [4]);
            assert_eq!(policy.refine(1, 4, None), 4);
            let copy = policy.extend_copy(1, 32);
            lengths.push(copy);
            assert_eq!(policy.settle(&[1], 64), [4 + copy]);
            policy.observe(&[outcome(1, 4 + copy, 4 + copy)], false);
        }
        assert_eq!(lengths[0], 1);
        assert!(lengths.windows(2).all(|pair| pair[1] >= pair[0] && pair[1] <= pair[0] + 1), "{lengths:?}");
        assert_eq!(*lengths.last().unwrap(), 32);
        assert_eq!(policy.stats().copy_reached[0], 40);
        // A neural miss leaves the copy track untouched.
        policy.plan(&[(1, 64)], 64);
        policy.extend_copy(1, 32);
        policy.settle(&[1], 64);
        let before = policy.stats().copy_reached.clone();
        policy.observe(&[outcome(1, 36, 2)], false);
        assert_eq!(policy.stats().copy_reached, before);
        // Copy rejections shorten the copy, never the neural draft.
        for _ in 0..REQUEST_WINDOW {
            policy.plan(&[(1, 64)], 64);
            let copy = policy.extend_copy(1, 32);
            policy.settle(&[1], 64);
            policy.observe(&[outcome(1, 4 + copy, 4)], false);
        }
        assert_eq!(policy.plan(&[(1, 64)], 64), [4]);
        assert_eq!(policy.extend_copy(1, 32), 1);
        // The copy shares the round's row budget and the request's room.
        assert_eq!(policy.settle(&[1], 5), [4]);
        policy.observe(&[outcome(1, 4, 4)], false);
        policy.plan(&[(1, 4)], 64);
        assert_eq!(policy.extend_copy(1, 32), 0);
    }

    #[test]
    fn interleaved_lanes_keep_their_own_plans() {
        let mut policy = policy(5);
        assert_eq!(policy.plan(&[(1, 5)], 64), [5]);
        assert_eq!(policy.plan(&[(2, 2)], 64), [2]);
        policy.observe(&[outcome(1, 5, 5)], false);
        let trace = policy.observe(&[outcome(2, 2, 0)], true).unwrap();
        assert_eq!((trace.requests[0].room, trace.requests[0].neural), (2, 2));
        policy.release(1);
        policy.release(2);
        assert!(policy.requests.is_empty());
    }

    #[test]
    fn shared_explore_adds_only_one_exact_row_and_drops_dependent_copy_suffixes() {
        let spec = DrafterSpec { block: 3, head: HeadScore::Logit, copy: 2 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        let ids = [31, 11, 21, 41, 51];
        assert_eq!(policy.plan(&ids.map(|id| (id, 5)), 64), [3; 5]);
        for id in ids {
            assert_eq!(policy.refine(id, 3, Some(&[8., -4., -8.])), 2);
            assert_eq!(policy.extend_copy(id, 2), 1);
        }
        let granted = policy.settle_with_padding(&ids, 64, |_| None);
        assert_eq!(granted, [1, 3, 1, 1, 1]);
        let trace = policy.observe(&ids.into_iter().zip(granted).map(|(id, n)| outcome(id, n, 1)).collect::<Vec<_>>(), true).unwrap();
        assert_eq!(trace.policy, "history");
        assert_eq!(policy.stats().position_reached, [5, 1, 0]);
    }

    #[test]
    fn warm_clamped_uses_the_same_single_explore_budget() {
        let spec = DrafterSpec { block: 3, head: HeadScore::Probability, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::History).with_cut_rule(CutRule::Clamped);
        for rows in [8, 32, 64] {
            for _ in 0..20 { policy.observe_cost(0, rows, 0.010 + 0.002 * rows as f64); }
        }
        policy.begin_round(0, 8);
        assert_eq!(policy.round_cut(), clamped::HI);
        let ids = [2, 1];
        assert_eq!(policy.plan(&[(2, 3), (1, 3)], 64), [3; 2]);
        for id in ids { assert_eq!(policy.refine(id, 3, Some(&[0.9, 0.45, 0.4])), 2); }
        assert_eq!(policy.settle_with_padding(&ids, 64, |_| None), [1, 2]);
    }

    #[test]
    fn shared_explore_keeps_token_only_identical_to_history() {
        let mut baseline = policy(3);
        let mut shared = policy(3);
        let requests = [(21, 3), (11, 3)];
        for _ in 0..8 {
            let expected = baseline.plan(&requests, 64);
            assert_eq!(shared.plan(&requests, 64), expected);
            assert_eq!(shared.settle_with_padding(&[21, 11], 64, |_| Some(64)), expected);
            let observed = [outcome(21, expected[0], 0), outcome(11, expected[1], 0)];
            shared.observe(&observed, false);
            baseline.observe(&observed, false);
        }
        assert_eq!(shared.stats(), baseline.stats());
    }

    #[test]
    fn shared_explore_prefers_staleness_then_cut_distance_and_checks_padding() {
        let spec = DrafterSpec { block: 3, head: HeadScore::Logit, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        let ids = [1, 2, 3];
        let requests = ids.map(|id| (id, 3));
        let plan = |policy: &mut DraftHistory| {
            policy.plan(&requests, 64);
            for (id, stop) in [(1, -8.), (2, -1.8), (3, -1.)] {
                assert_eq!(policy.refine(id, 3, Some(&[8., stop, -8.])), 2);
            }
        };
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 7, |rows| Some(rows.next_multiple_of(4))), [1, 1, 2]);
        policy.observe(&[outcome(1, 1, 1), outcome(2, 1, 1), outcome(3, 2, 1)], false);
        assert_eq!(policy.last_judged[1][score_bin(HeadScore::Logit, -1.)], 1);
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 7, |rows| Some(rows.next_multiple_of(4))), [1, 2, 1]);
        policy.last_judged[1][score_bin(HeadScore::Logit, -1.8)] = 1;
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 7, |rows| Some(rows.next_multiple_of(4))), [2, 1, 1]);
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 64, |rows| Some(rows.next_multiple_of(4))), [2, 1, 1]);
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 64, Some), [2, 1, 1]);
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 64, |rows| Some(if rows <= 6 { 8 } else { 16 })), [1; 3]);
        plan(&mut policy);
        assert_eq!(policy.settle_with_padding(&ids, 6, |rows| Some(rows.next_multiple_of(4))), [1; 3]);
        policy.plan(&[(1, 3)], 64);
        assert_eq!(policy.refine(1, 3, Some(&[-8., -8., -8.])), 1);
        assert_eq!(policy.settle_with_padding(&[1], 64, |rows| Some(rows.next_multiple_of(4))), [1]);
    }

    #[test]
    fn trace_records_probability_counts_explore_and_head() {
        let spec = DrafterSpec { block: 3, head: HeadScore::Logit, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        for _ in 0..4 {
            policy.plan(&[(1, 3)], 64);
            assert_eq!(policy.refine(1, 3, Some(&[3., -2., 0.])), 2);
            policy.observe(&[outcome(1, 2, 1)], false);
        }
        assert_eq!(policy.plan(&[(1, 3)], 64), [3]);
        assert_eq!(policy.refine(1, 3, Some(&[3., -2., 0.])), 2);
        let trace = policy.observe(&[outcome(1, 2, 2)], true).unwrap();
        let value = serde_json::to_value(&trace).unwrap();
        assert_eq!(value["policy"], "history");
        let explore = &value["requests"][0]["positions"][1];
        assert_eq!(explore["track"], "neural");
        assert_eq!((explore["accepted"].as_u64(), explore["reached"].as_u64()), (Some(0), Some(4)));
        assert_eq!(explore["server"], 0.);
        assert_eq!(explore["server_reached"], 4);
        assert_eq!(explore["p"], 0.);
        assert_eq!(explore["explore"], true);
        assert_eq!(explore["head"], -2.);
        assert_eq!(explore["score"], explore["calibrated"]);
        assert!(explore["calibrated"].as_f64().unwrap() < KEEP_CUT);
        assert_eq!(explore["outcome"], true);
        let snapshot = policy.snapshot();
        assert_eq!(snapshot["positions"][0]["reached"], 5);
        assert_eq!(snapshot["explored"], 5);
        assert_eq!((value["rounds"].as_u64(), value["short_rounds"].as_u64()), (Some(5), Some(0)));
        assert_eq!(value["short_share"], 0.);
        assert_eq!(snapshot["short_share"], 0.);
    }

    #[test]
    fn trim_grammar_truncated_reclaims_rejected_explore_and_saved_copy_under_tight_budget() {
        // Scored drafter with copy extension: both requests keep 2 neural + 1 explore + 1 cold copy.
        let spec = DrafterSpec { block: 4, head: HeadScore::Logit, copy: 4 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        assert_eq!(policy.plan(&[(1, 8), (2, 8)], 64), [4, 4]);
        // Request 1: pos 0,1 kept (logit 8), pos 2 is explore stop (logit -4), plus 1 copy token.
        assert_eq!(policy.refine(1, 4, Some(&[8., 8., -4., -8.])), 3);
        assert_eq!(policy.extend_copy(1, 4), 1);
        // Request 2: pos 0,1 kept (logit 8), pos 2 is explore stop (logit -4), plus 1 copy token.
        assert_eq!(policy.refine(2, 4, Some(&[8., 8., -4., -8.])), 3);
        assert_eq!(policy.extend_copy(2, 4), 1);

        // Grammar rejects request 1's explore position (index 2): must drop explore AND copy suffix.
        assert_eq!(
            policy.trim_grammar_truncated(1, 2, TruncationReason::GrammarViolation),
            TruncatedSource::Neural
        );
        // Tight DECODE_ROWS = 8 (2 anchors + 6 draft rows):
        // Req 1 wants 2 (no explore, no copy); Req 2 wants 2 kept + 1 explore + 1 copy = 4.
        // Without trimming, Req 1's older id (1 < 2) would have stolen the single explore slot!
        let granted = policy.settle_with_padding(&[1, 2], 8, |_| None);
        assert_eq!(granted, [2, 4], "sibling must win freed explore + copy rows immediately");
        let trace = policy.observe(&[outcome(1, 2, 2), outcome(2, 4, 4)], true).unwrap();
        assert_eq!(trace.requests[0].truncation_reason, TruncationReason::GrammarViolation);
        assert_eq!(trace.requests[0].grammar_truncated_at, Some(2));
        assert_eq!(trace.requests[0].grammar_truncated_source, TruncatedSource::Neural);
        assert_eq!(trace.requests[1].truncation_reason, TruncationReason::None);
        assert_eq!(trace.requests[1].grammar_truncated_at, None);
        assert_eq!(trace.requests[1].grammar_truncated_source, TruncatedSource::None);

        // Next round: grammar rejects request 1 at position 0 (all drafts + copy gone).
        // Tight DECODE_ROWS = 6 (2 anchors + 4 draft rows): ALL 4 draft rows go to sibling 2.
        assert_eq!(policy.plan(&[(1, 8), (2, 8)], 64), [4, 4]);
        assert_eq!(policy.refine(1, 4, Some(&[8., 8., 8., 8.])), 4);
        assert!(policy.extend_copy(1, 4) >= 1);
        assert_eq!(policy.refine(2, 4, Some(&[8., 8., 8., 8.])), 4);
        assert_eq!(policy.trim_grammar_truncated(1, 0, TruncationReason::GrammarViolation), TruncatedSource::Neural);
        assert_eq!(policy.settle_with_padding(&[1, 2], 6, |_| None), [0, 4]);
        policy.observe(&[outcome(1, 0, 0), outcome(2, 4, 4)], false);

        // Truncation inside the copy suffix clamps saved copy before settle_with_padding.
        // Warm copy track for request 2 while giving Platt[2] a matching negative example
        // on request 3 so `-4.0` stays below `round_cut` as an explore stop.
        for _ in 0..8 {
            policy.plan(&[(2, 16), (3, 4)], 64);
            let n2 = policy.refine(2, 4, Some(&[8., 8., 8., 8.]));
            let c2 = policy.extend_copy(2, 8);
            let n3 = policy.refine(3, 4, Some(&[8., 8., -4., -8.]));
            let g = policy.settle_with_padding(&[2, 3], 64, |_| None);
            assert_eq!(g[0], n2 + c2);
            assert_eq!(g[1], n3);
            policy.observe(&[outcome(2, g[0], g[0]), outcome(3, g[1], 2)], false);
        }
        policy.plan(&[(2, 16)], 64);
        assert_eq!(policy.refine(2, 4, Some(&[8., 8., -4., -8.])), 3);
        let full_copy = policy.extend_copy(2, 8);
        assert!(full_copy >= 3, "warmed copy should propose >= 3 tokens, got {full_copy}");
        // Keep neural (3) + 1 copy token = 4 total; reject copy index 1 (overall index 4).
        assert_eq!(
            policy.trim_grammar_truncated(2, 4, TruncationReason::GrammarViolation),
            TruncatedSource::Copy
        );
        let granted = policy.settle_with_padding(&[2], 64, |_| None);
        assert_eq!(granted, [4], "saved copy suffix must be clamped to 1 before explore grant");
        let trace = policy.observe(&[outcome(2, 4, 4)], true).unwrap();
        assert_eq!(trace.requests[0].grammar_truncated_at, Some(4));
        assert_eq!(trace.requests[0].grammar_truncated_source, TruncatedSource::Copy);
    }

    #[test]
    fn grammar_violation_accounts_request_locally_only_when_reached_and_stop_token_never_penalizes() {
        let mut policy = policy(4);
        // Repeated k = 0 GrammarViolation shrinks unscored request 1's depth to 1,
        // without polluting server-wide estimates for unconstrained request 2.
        for _ in 0..FADE_ROUNDS {
            let planned = policy.plan(&[(1, 4)], 64);
            assert_eq!(planned, [4]);
            assert_eq!(policy.trim_grammar_truncated(1, 0, TruncationReason::GrammarViolation), TruncatedSource::Neural);
            assert_eq!(policy.settle(&[1], 64), [0]);
            policy.observe(&[outcome(1, 0, 0)], false);
        }
        assert_eq!(policy.plan(&[(1, 4)], 64), [1], "repeated k=0 grammar misses must shrink request depth");
        assert_eq!(policy.stats().position_reached[0], 0, "grammar misses must not pollute global stats");
        assert_eq!(policy.probability(99, 0), NEURAL_COLD_RATE, "unconstrained siblings stay unpolluted");
        policy.observe(&[outcome(1, 1, 1)], false);

        // Benign StopToken truncation does NOT penalize a warmed request's acceptance or depth.
        for _ in 0..FADE_ROUNDS {
            assert_eq!(policy.plan(&[(2, 4)], 64), [4]);
            policy.observe(&[outcome(2, 4, 4)], false);
        }
        assert_eq!(policy.requests[&2].counts(NEURAL, 0), (3, 3));
        for _ in 0..3 {
            assert_eq!(policy.plan(&[(2, 4)], 64), [4]);
            assert_eq!(policy.trim_grammar_truncated(2, 0, TruncationReason::StopToken), TruncatedSource::Neural);
            assert_eq!(policy.settle(&[2], 64), [0]);
            policy.observe(&[outcome(2, 0, 0)], false);
        }
        assert_eq!(policy.requests[&2].counts(NEURAL, 0), (3, 3), "StopToken must not record any miss");
        assert_eq!(policy.plan(&[(2, 4)], 64), [4], "StopToken must not shrink planned depth");
        policy.observe(&[outcome(2, 4, 4)], false);

        // Partial acceptance (target rejects pos 1 before reaching grammar violation at pos 3):
        // must NOT charge a miss at pos 3!
        let mut p_partial = self::policy(5);
        assert_eq!(p_partial.plan(&[(10, 5)], 64), [5]);
        assert_eq!(p_partial.trim_grammar_truncated(10, 3, TruncationReason::GrammarViolation), TruncatedSource::Neural);
        assert_eq!(p_partial.settle(&[10], 64), [3]);
        p_partial.observe(&[outcome(10, 3, 1)], false);
        assert_eq!(p_partial.requests[&10].counts(NEURAL, 0), (1, 1));
        assert_eq!(p_partial.requests[&10].counts(NEURAL, 1), (0, 1));
        assert_eq!(p_partial.requests[&10].counts(NEURAL, 2), (0, 0));
        assert_eq!(p_partial.requests[&10].counts(NEURAL, 3), (0, 0), "unreached violation at pos 3 must not be charged");

        // Full acceptance reaching pos 2 (kept=2, accepted=2, !censored): charges pos 2 locally only!
        let mut p_full = self::policy(5);
        assert_eq!(p_full.plan(&[(11, 5)], 64), [5]);
        assert_eq!(p_full.trim_grammar_truncated(11, 2, TruncationReason::GrammarViolation), TruncatedSource::Neural);
        assert_eq!(p_full.settle(&[11], 64), [2]);
        p_full.observe(&[outcome(11, 2, 2)], false);
        assert_eq!(p_full.requests[&11].counts(NEURAL, 2), (0, 1), "reached violation at pos 2 charged locally");
        assert_eq!(p_full.stats().position_reached[2], 0, "server-wide pos 2 must remain untouched");

        // Censored round at k = 0 does NOT charge a miss.
        let mut p_censored = self::policy(5);
        assert_eq!(p_censored.plan(&[(12, 5)], 64), [5]);
        assert_eq!(p_censored.trim_grammar_truncated(12, 0, TruncationReason::GrammarViolation), TruncatedSource::Neural);
        assert_eq!(p_censored.settle(&[12], 64), [0]);
        p_censored.observe(&[DraftOutcome { id: 12, proposed: 0, accepted: 0, censored: true }], false);
        assert_eq!(p_censored.requests[&12].counts(NEURAL, 0), (0, 0), "censored round must not charge a miss");

        // Budget-cut below truncation (kept=3, settled to 1, accepted=1): pos 3 not reached -> no charge!
        let mut p_budget = self::policy(5);
        assert_eq!(p_budget.plan(&[(13, 5), (14, 5)], 64), [5, 5]);
        assert_eq!(p_budget.trim_grammar_truncated(13, 3, TruncationReason::GrammarViolation), TruncatedSource::Neural);
        // Tight budget 4 -> 2 anchors + 2 drafts -> request 13 gets 1, request 14 gets 1.
        assert_eq!(p_budget.settle(&[13, 14], 4), [1, 1]);
        p_budget.observe(&[outcome(13, 1, 1), outcome(14, 1, 1)], false);
        assert_eq!(p_budget.requests[&13].counts(NEURAL, 3), (0, 0), "budget-cut before pos 3 must not charge pos 3");
    }
}
