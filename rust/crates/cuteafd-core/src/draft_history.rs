//! The `history` policy keeps the leading drafts while the cumulative product of
//! their calibrated per-position acceptance probabilities stays above one cut,
//! plus one explore (#2460, TJ 2026-11-23). Every per-token score (trained heads
//! and raw candidate probabilities alike) is calibrated by one online
//! per-position Platt fit trained on verifier-reached positions. Token-only
//! drafters multiply their rolling per-position acceptance history, with a
//! server prior fading over the first three request rounds. History copies keep
//! their per-position rule.
//!
//! Plan before drafting, refine from the actual scores, optionally extend with
//! an agreeing copy, then settle the verify-row budget by highest next score
//! while preserving each request's prefix. Learn only from target-judged rows.
//!
//! When the engine feeds measured round timings (`observe_timing`), an online
//! delivered-throughput gate tracks each `(context_band, concurrency_bucket)`
//! cell's effective emitted tokens/second with drafting against a directly
//! measured anchor-only (`k = 0`) baseline, pausing drafting before the draft
//! pass when drafting regresses delivered tok/s and periodically re-probing to
//! recover when the workload shifts (#1113).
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

/// Online delivered-throughput gate for `DRAFT_POLICY=history` and `clamped` (#1113).
///
/// Tracks each `(context_band, concurrency_bucket)` cell independently so high
/// concurrency pausing never affects lower concurrencies (e.g., C16 pausing leaves
/// C1/C4 at full speed immediately). Compares an unbiased rolling ratio EMA of
/// effective delivered tokens/sec with drafting against directly measured
/// anchor-only (`k = 0`) rounds, using Empirical-Bayes shrunk per-request harmonic
/// mean (steady-state renewal throughput) and lower-quartile user protection.
pub mod throughput {
    /// Power-of-two concurrency buckets: `1`, `2`, `3..=4`, `5..=8`, `9..=16`, `17..=32`, `33+`.
    pub const CONCURRENCY_BUCKETS: usize = 7;
    /// Exponential decay for the rolling `(tokens, seconds)` ratio accumulators.
    pub const DECAY: f64 = 0.90;
    /// Exponential decay for each request's running accepted-draft rate (~25-round window).
    pub const REQUEST_RATE_DECAY: f64 = 0.96;
    /// Shrinkage pseudo-rounds toward the batch mean (eliminates small-sample Jensen bias
    /// while converging fast enough within a 4-round re-probe).
    pub const REQUEST_SHRINK_K: f64 = 2.0;
    /// Pause drafting at `C >= 2` when effective speculative tok/s falls below this multiple of plain tok/s.
    pub const PAUSE_MARGIN: f64 = 1.05;
    /// Pause drafting at `C == 1` only when single-user tok/s is genuinely slower than plain decode.
    pub const C1_PAUSE_MARGIN: f64 = 0.98;
    /// Resume after a re-probe clears this multiple of plain tok/s (hysteresis prevents chatter).
    pub const RESUME_MARGIN: f64 = 1.10;
    /// For batches of `C >= 4`, lower-quartile (`P25`) user tok/s must stay above this share of plain tok/s.
    pub const P25_FLOOR: f64 = 0.96;
    /// Speculative rounds at `C >= 2` before measuring the initial anchor-only baseline.
    pub const MIN_SPEC_ROUNDS: u32 = 8;
    /// Speculative rounds at `C == 1` before allowing a fast-path baseline probe on near-zero acceptance.
    pub const C1_MIN_SPEC_ROUNDS: u32 = 16;
    /// Earlier baseline probe at `C >= 2` when draft overhead alone already exceeds acceptance gain.
    pub const FAST_PROBE_ROUNDS: u32 = 3;
    /// Active speculative rounds between periodic anchor-only baseline refreshes (`C >= 2`).
    pub const REFRESH_PLAIN_ROUNDS: u32 = 128;
    /// Initial paused plain rounds before re-probing whether drafting pays again.
    pub const INIT_BACKOFF: u32 = 24;
    /// Maximum paused plain rounds between re-probes (bounds recovery latency on workload shifts).
    pub const MAX_BACKOFF: u32 = 96;
    /// Speculative rounds per re-probe wave.
    pub const PROBE_SPEC_ROUNDS: u8 = 4;
    /// Abort a losing re-probe early after this many rounds if clearly below plain tok/s.
    pub const EARLY_ABORT_ROUNDS: u8 = 2;
    /// Early-abort threshold relative to plain tok/s.
    pub const EARLY_ABORT_RATIO: f64 = 0.92;
}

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
    /// Request rounds whose drafts were paused by the online throughput gate.
    pub throughput_paused_rounds: u64,
    /// Request rounds spent probing plain or speculative throughput.
    pub throughput_probe_rounds: u64,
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

/// Role assigned to a round by the online delivered-throughput gate at `plan` time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum GateRole {
    #[default]
    ActiveSpec,
    SpecProbe,
    /// First round of a two-round plain baseline probe (discarded while GPU clocks settle).
    PlainProbeSettle,
    /// Second round of a plain baseline probe (recorded as ground-truth anchor-only tok/s).
    PlainProbeMeasure,
    PausedPlain,
    /// Caller supplied zero draft room for every active request (e.g. `no_speculation` probes).
    CallerPlain,
}

impl GateRole {
    fn is_spec(self) -> bool { matches!(self, Self::ActiveSpec | Self::SpecProbe) }
    fn is_gate_plain(self) -> bool {
        matches!(self, Self::PlainProbeSettle | Self::PlainProbeMeasure | Self::PausedPlain)
    }
    fn is_probe(self) -> bool {
        matches!(self, Self::SpecProbe | Self::PlainProbeSettle | Self::PlainProbeMeasure)
    }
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
    gate_role: GateRole,
    gate_band: u8,
    gate_bucket: u8,
}

#[derive(Clone, Debug, Default)]
struct Request {
    completed_rounds: u64,
    rounds: VecDeque<Round>,
    pending: Option<Pending>,
    /// Decayed speculative round weight and accepted drafts for renewal-throughput tracking.
    spec_weight: f64,
    spec_accepted: f64,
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

fn concurrency_bucket(requests: usize) -> usize {
    match requests {
        0 | 1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        9..=16 => 4,
        17..=32 => 5,
        _ => 6,
    }
}

#[derive(Clone, Copy, Debug)]
struct GateCell {
    spec_tok: f64,
    spec_sec: f64,
    spec_rounds: u32,
    plain_tok: f64,
    plain_sec: f64,
    plain_rounds: u32,
    paused: bool,
    pending_plain: u8,
    plain_probe_in_flight: u8,
    pending_spec: u8,
    since_plain: u32,
    since_spec: u32,
    pause_backoff: u32,
    reprobe_tok: f64,
    reprobe_sec: f64,
    reprobe_seen: u8,
    reprobe_closed: bool,
}

impl Default for GateCell {
    fn default() -> Self {
        Self {
            spec_tok: 0., spec_sec: 0., spec_rounds: 0,
            plain_tok: 0., plain_sec: 0., plain_rounds: 0,
            paused: false, pending_plain: 0, plain_probe_in_flight: 0, pending_spec: 0,
            since_plain: 0, since_spec: 0,
            pause_backoff: throughput::INIT_BACKOFF,
            reprobe_tok: 0., reprobe_sec: 0., reprobe_seen: 0, reprobe_closed: true,
        }
    }
}

impl GateCell {
    fn spec_tps(&self) -> Option<f64> {
        (self.spec_rounds > 0 && self.spec_sec > 0.).then(|| self.spec_tok / self.spec_sec)
    }
    fn plain_tps(&self) -> Option<f64> {
        (self.plain_rounds > 0 && self.plain_sec > 0.).then(|| self.plain_tok / self.plain_sec)
    }
}

/// Online delivered-throughput gate partitioned by `(context_band, concurrency_bucket)`.
#[derive(Clone, Debug)]
struct ThroughputGate {
    cells: [[GateCell; throughput::CONCURRENCY_BUCKETS]; COST_BANDS.len()],
}

impl Default for ThroughputGate {
    fn default() -> Self {
        Self { cells: [[GateCell::default(); throughput::CONCURRENCY_BUCKETS]; COST_BANDS.len()] }
    }
}

impl ThroughputGate {
    fn plan_round(&mut self, band: usize, requests: usize) -> GateRole {
        if requests == 0 { return GateRole::CallerPlain; }
        let bucket = concurrency_bucket(requests);
        let cell = &mut self.cells[band][bucket];
        cell.plain_probe_in_flight = cell.plain_probe_in_flight.saturating_sub(1);
        if cell.pending_plain > 0 {
            cell.pending_plain -= 1;
            if cell.pending_plain > 0 {
                cell.plain_probe_in_flight = 4;
                cell.since_plain = 0;
                return GateRole::PlainProbeSettle;
            }
            return GateRole::PlainProbeMeasure;
        }
        if cell.pending_spec > 0 {
            cell.pending_spec -= 1;
            return GateRole::SpecProbe;
        }
        if cell.paused {
            if cell.since_spec >= cell.pause_backoff {
                cell.since_spec = 0;
                cell.reprobe_tok = 0.;
                cell.reprobe_sec = 0.;
                cell.reprobe_seen = 0;
                cell.reprobe_closed = false;
                cell.pending_spec = throughput::PROBE_SPEC_ROUNDS.saturating_sub(1);
                return GateRole::SpecProbe;
            }
            return GateRole::PausedPlain;
        }
        if requests >= 2 && cell.plain_probe_in_flight == 0
            && cell.plain_rounds == 0 && cell.spec_rounds >= throughput::MIN_SPEC_ROUNDS {
            cell.pending_plain = 1;
            cell.plain_probe_in_flight = 4;
            cell.since_plain = 0;
            return GateRole::PlainProbeSettle;
        }
        if requests >= 2 && cell.plain_probe_in_flight == 0
            && cell.plain_rounds > 0 && cell.since_plain >= throughput::REFRESH_PLAIN_ROUNDS {
            cell.pending_plain = 1;
            cell.plain_probe_in_flight = 4;
            cell.since_plain = 0;
            return GateRole::PlainProbeSettle;
        }
        GateRole::ActiveSpec
    }

    fn observe_spec(&mut self, band: usize, bucket: usize, requests: usize, role: GateRole,
        effective_tokens_per_req: f64, round_seconds: f64, draft_seconds: f64) {
        let cell = &mut self.cells[band][bucket];
        cell.spec_tok = throughput::DECAY * cell.spec_tok + effective_tokens_per_req;
        cell.spec_sec = throughput::DECAY * cell.spec_sec + round_seconds;
        cell.spec_rounds = cell.spec_rounds.saturating_add(1);
        cell.since_plain = cell.since_plain.saturating_add(1);
        cell.since_spec = 0;

        if role == GateRole::SpecProbe {
            if cell.reprobe_closed { return; }
            cell.reprobe_tok += effective_tokens_per_req;
            cell.reprobe_sec += round_seconds;
            cell.reprobe_seen = cell.reprobe_seen.saturating_add(1);
            if let Some(plain_tps) = cell.plain_tps() {
                let reprobe_tps = cell.reprobe_tok / cell.reprobe_sec;
                if cell.reprobe_seen == throughput::EARLY_ABORT_ROUNDS
                    && reprobe_tps < plain_tps * throughput::EARLY_ABORT_RATIO {
                    cell.pending_spec = 0;
                    cell.paused = true;
                    cell.reprobe_closed = true;
                    cell.pause_backoff = cell.pause_backoff.saturating_mul(2).min(throughput::MAX_BACKOFF);
                } else if cell.reprobe_seen >= throughput::PROBE_SPEC_ROUNDS {
                    cell.reprobe_closed = true;
                    if reprobe_tps >= plain_tps * throughput::RESUME_MARGIN {
                        cell.paused = false;
                        cell.pause_backoff = throughput::INIT_BACKOFF;
                        cell.spec_tok = cell.reprobe_tok;
                        cell.spec_sec = cell.reprobe_sec;
                    } else {
                        cell.paused = true;
                        cell.pause_backoff = cell.pause_backoff.saturating_mul(2).min(throughput::MAX_BACKOFF);
                    }
                }
            }
            return;
        }

        let (min_spec, pause_margin) = if requests <= 1 {
            (throughput::C1_MIN_SPEC_ROUNDS, throughput::C1_PAUSE_MARGIN)
        } else {
            (throughput::MIN_SPEC_ROUNDS, throughput::PAUSE_MARGIN)
        };
        if let (Some(spec_tps), Some(plain_tps)) = (cell.spec_tps(), cell.plain_tps()) {
            if cell.spec_rounds >= min_spec && spec_tps < plain_tps * pause_margin {
                cell.paused = true;
                cell.since_spec = 0;
            }
        } else if cell.plain_rounds == 0 && cell.pending_plain == 0 && cell.plain_probe_in_flight == 0
            && draft_seconds.is_finite() && draft_seconds > 0. && round_seconds > draft_seconds {
            let (need, bound_scale) = if requests <= 1 {
                (throughput::C1_MIN_SPEC_ROUNDS, 0.95)
            } else {
                (throughput::FAST_PROBE_ROUNDS, 1.0)
            };
            let non_draft_tps = 1. / (round_seconds - draft_seconds);
            if cell.spec_rounds >= need && cell.spec_tps().is_some_and(|tps| tps < non_draft_tps * bound_scale) {
                cell.pending_plain = 2;
            }
        }
    }

    fn observe_plain(&mut self, band: usize, bucket: usize, role: GateRole, round_seconds: f64) {
        if role == GateRole::PlainProbeSettle { return; }
        let cell = &mut self.cells[band][bucket];
        cell.plain_tok = throughput::DECAY * cell.plain_tok + 1.;
        cell.plain_sec = throughput::DECAY * cell.plain_sec + round_seconds;
        cell.plain_rounds = cell.plain_rounds.saturating_add(1);
        cell.since_plain = 0;
        if role == GateRole::PlainProbeMeasure {
            cell.plain_probe_in_flight = 0;
            let pause_margin = if bucket == 0 { throughput::C1_PAUSE_MARGIN } else { throughput::PAUSE_MARGIN };
            if cell.spec_rounds >= throughput::FAST_PROBE_ROUNDS {
                if let (Some(spec_tps), Some(plain_tps)) = (cell.spec_tps(), cell.plain_tps()) {
                    if spec_tps < plain_tps * pause_margin {
                        cell.paused = true;
                        cell.since_spec = 0;
                    }
                }
            }
        } else if role == GateRole::PausedPlain {
            cell.since_spec = cell.since_spec.saturating_add(1);
        }
    }

    fn is_paused(&self, context: usize, requests: usize) -> bool {
        if requests == 0 { return false; }
        self.cells[band_of(context)][concurrency_bucket(requests)].paused
    }

    fn paused_cells(&self) -> Vec<serde_json::Value> {
        let mut out = Vec::new();
        for (band, row) in self.cells.iter().enumerate() {
            for (bucket, cell) in row.iter().enumerate() {
                if cell.paused {
                    out.push(serde_json::json!({
                        "context_band": band,
                        "concurrency_bucket": bucket,
                        "spec_tps": cell.spec_tps(),
                        "plain_tps": cell.plain_tps(),
                    }));
                }
            }
        }
        out
    }
}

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
    /// Mean committed context of the round being planned.
    round_context: usize,
    /// The neural keep cut of the round being planned.
    round_cut: f64,
    throughput: ThroughputGate,
    calibration_round: u64,
    last_judged: Vec<[u64; SCORE_BINS]>,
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
            rule: CutRule::Fixed, cost: RoundCost::default(), round_context: 0, round_cut: KEEP_CUT,
            throughput: ThroughputGate::default(),
            calibration_round: 0,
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

    /// The neural keep cut the last planned round used.
    pub fn round_cut(&self) -> f64 { self.round_cut }

    /// Whether the online delivered-throughput gate is currently pausing drafting
    /// for rounds at this committed `context` and active request count.
    pub fn throughput_paused(&self, context: usize, requests: usize) -> bool {
        self.control == DraftControl::History && self.throughput.is_paused(context, requests)
    }

    /// Feed one measured round to the online cost (`clamped` only reads it).
    pub fn observe_cost(&mut self, context: usize, rows: usize, seconds: f64) {
        self.cost.observe(context, rows, seconds);
    }

    /// Feed one measured round's wall-clock timing to the online cost model and
    /// delivered-throughput gate. Must be called before [`Self::observe`] so the
    /// round's planned gate role is still attached to its pending requests.
    pub fn observe_timing(&mut self, outcomes: &[DraftOutcome], context: usize,
        round_seconds: f64, draft_seconds: f64) {
        let rows: usize = outcomes.iter().map(|o| o.proposed + 1).sum();
        self.cost.observe(context, rows, round_seconds);
        if self.control != DraftControl::History || outcomes.is_empty()
            || !(round_seconds.is_finite() && round_seconds > 0.) {
            return;
        }
        let Some((role, band, bucket)) = outcomes.iter().find_map(|o| {
            self.requests.get(&o.id).and_then(|r| r.pending.as_ref())
                .map(|p| (p.gate_role, usize::from(p.gate_band), usize::from(p.gate_bucket)))
        }) else {
            return;
        };
        if role == GateRole::CallerPlain {
            return;
        }
        if role.is_spec() {
            let count = outcomes.len();
            let batch_acc = outcomes.iter().map(|o| o.accepted as f64).sum::<f64>() / count as f64;
            let effective = if count == 1 {
                if let Some(request) = self.requests.get_mut(&outcomes[0].id) {
                    request.spec_weight = throughput::REQUEST_RATE_DECAY * request.spec_weight + 1.;
                    request.spec_accepted = throughput::REQUEST_RATE_DECAY * request.spec_accepted
                        + outcomes[0].accepted as f64;
                }
                1. + batch_acc
            } else {
                let mut taus = Vec::with_capacity(count);
                let mut inv_sum = 0.;
                for outcome in outcomes {
                    let tau = if let Some(request) = self.requests.get_mut(&outcome.id) {
                        request.spec_weight = throughput::REQUEST_RATE_DECAY * request.spec_weight + 1.;
                        request.spec_accepted = throughput::REQUEST_RATE_DECAY * request.spec_accepted
                            + outcome.accepted as f64;
                        1. + (request.spec_accepted + throughput::REQUEST_SHRINK_K * batch_acc)
                            / (request.spec_weight + throughput::REQUEST_SHRINK_K)
                    } else {
                        1. + batch_acc
                    };
                    inv_sum += 1. / tau;
                    taus.push(tau);
                }
                let hmean = count as f64 / inv_sum;
                if count >= 4 {
                    taus.sort_by(f64::total_cmp);
                    let p25 = taus[count / 4];
                    hmean.min(p25 * (throughput::PAUSE_MARGIN / throughput::P25_FLOOR))
                } else {
                    hmean
                }
            };
            self.throughput.observe_spec(band, bucket, count, role, effective, round_seconds, draft_seconds);
        } else if role.is_gate_plain() {
            self.throughput.observe_plain(band, bucket, role, round_seconds);
        }
    }

    /// Set the round's cut before planning it: `context` is its requests' mean
    /// committed context.
    pub fn begin_round(&mut self, context: usize, requests: usize) {
        self.round_context = context;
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

    /// Plan each request's neural draft before the draft pass. `requests` are
    /// (identity, room): the most drafts the request may verify this round.
    /// `max_rows` is the round's verify-row budget, anchors included. Returns
    /// the drafts to ask the drafter for, in request order. With per-token
    /// scores the verify budget is applied only after the draft pass.
    pub fn plan(&mut self, requests: &[(u64, usize)], max_rows: usize) -> Vec<usize> {
        let band = band_of(self.round_context);
        let bucket = concurrency_bucket(requests.len());
        let gate_role = if self.control != DraftControl::History || self.spec.block == 0 {
            GateRole::CallerPlain
        } else if requests.iter().all(|&(_, room)| room == 0) {
            GateRole::CallerPlain
        } else {
            self.throughput.plan_round(band, requests.len())
        };
        if gate_role.is_gate_plain() {
            for &(id, room) in requests {
                let request = self.requests.remove(&id).unwrap_or_default();
                let pending = Pending { room, gate_role, gate_band: band as u8, gate_bucket: bucket as u8,
                    ..Default::default() };
                self.requests.insert(id, Request { pending: Some(pending), ..request });
            }
            return vec![0; requests.len()];
        }
        let scored = self.control == DraftControl::History && self.spec.head.scored();
        let mut depths = Vec::with_capacity(if scored { requests.len() } else { 0 });
        for &(id, room) in requests {
            let request = self.requests.remove(&id).unwrap_or_default();
            let limit = room.min(self.spec.block);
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
                granted: [granted, 0], gate_role, gate_band: band as u8, gate_bucket: bucket as u8,
                ..Default::default() };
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
            self.stats.throughput_paused_rounds += u64::from(pending.gate_role == GateRole::PausedPlain);
            self.stats.throughput_probe_rounds += u64::from(pending.gate_role.is_probe());
            if let Some(bucket) = self.stats.length_histogram.get_mut(proposed) { *bucket += 1; }
            if !pending.gate_role.is_gate_plain() {
                if request.rounds.len() == REQUEST_WINDOW { request.rounds.pop_front(); }
                request.completed_rounds = request.completed_rounds.saturating_add(1);
                request.rounds.push_back(Round { reached: reached.map(|n| n as u8), accepted: kept.map(|n| n as u8) });
            }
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
                    proposed, accepted_drafts: accepted, censored: outcome.censored, positions });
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
            "budget_cut": self.stats.budget_cut,
            "throughput_paused_rounds": self.stats.throughput_paused_rounds,
            "throughput_probe_rounds": self.stats.throughput_probe_rounds,
            "throughput_paused_cells": self.throughput.paused_cells(),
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
            assert_eq!(policy.plan(&[(1, 2), (2, 2)], 4), [2, 2]);
            assert_eq!(policy.refine(1, 2, Some(&a)), 2);
            assert_eq!(policy.refine(2, 2, Some(&b)), 2);
            assert_eq!(policy.settle(&[1, 2], 4), [0, 2]);
        }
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

    fn draw_mean_acc(rng: &mut Rng, mean_acc: f64) -> usize {
        if mean_acc <= 0. { return 0; }
        let lo = mean_acc.floor() as usize;
        let frac = mean_acc - lo as f64;
        lo + usize::from(rng.next() < frac)
    }

    /// Simulates a warmed fixed-length batch (`wave 0` warm-up + `wave 1` measured)
    /// against an exact `(verify_ms, draft_ms)` latency model.
    fn sim_warmed_batch(
        spec: DrafterSpec,
        control: DraftControl,
        accs: &[f64],
        target_tokens: usize,
        time_ms: impl Fn(usize, usize) -> (f64, f64),
    ) -> (f64, DraftHistory) {
        let mut policy = DraftHistory::new(spec, control);
        let mut rng = Rng(0x1113_2026_1222);
        let mut next_id = 1u64;
        let mut measured_agg = 0.;
        for wave in 0..2 {
            let mut rem = vec![target_tokens; accs.len()];
            let ids: Vec<u64> = (0..accs.len()).map(|_| { let id = next_id; next_id += 1; id }).collect();
            let mut total_s = 0.;
            while rem.iter().any(|&r| r > 0) {
                let live: Vec<usize> = (0..accs.len()).filter(|&i| rem[i] > 0).collect();
                let reqs: Vec<(u64, usize)> = live.iter().map(|&i| (ids[i], rem[i].saturating_sub(1).min(spec.block))).collect();
                policy.begin_round(256, reqs.len());
                let depths = policy.plan(&reqs, 64);
                let drafted_seqs = depths.iter().filter(|&&d| d > 0).count();
                let (v_ms, d_ms) = time_ms(live.len(), drafted_seqs);
                let round_s = (v_ms + d_ms) / 1e3;
                let draft_s = d_ms / 1e3;
                total_s += round_s;
                let mut outcomes = Vec::with_capacity(live.len());
                for (&i, &depth) in live.iter().zip(&depths) {
                    if depth > 0 {
                        let proposed = depth.min(((accs[i] * 2.2 + 0.8).round() as usize).max(1));
                        let accepted = draw_mean_acc(&mut rng, accs[i]).min(proposed);
                        if spec.head.scored() {
                            let scores = vec![0.8f32; depth];
                            policy.refine(ids[i], depth, Some(&scores));
                        }
                        rem[i] = rem[i].saturating_sub(1 + accepted);
                        outcomes.push(outcome(ids[i], proposed, accepted));
                    } else {
                        rem[i] = rem[i].saturating_sub(1);
                        outcomes.push(outcome(ids[i], 0, 0));
                    }
                }
                policy.observe_timing(&outcomes, 256, round_s, draft_s);
                policy.observe(&outcomes, false);
            }
            for id in ids { policy.release(id); }
            if wave == 1 {
                measured_agg = (accs.len() * target_tokens) as f64 / total_s;
            }
        }
        (measured_agg, policy)
    }

    #[test]
    fn throughput_gate_matches_32081_fitq_and_bf16_curves() {
        // Exact Job #32081 measured step-time models (ms): (verify_ms, draft_ms).
        let fitq_time = |_c: usize, m: usize| -> (f64, f64) {
            if m == 0 { (36.65, 0.) } else { (38.0 + 0.24 * m as f64, 1.0 + 2.33 * m as f64) }
        };
        let bf16_time = |_c: usize, m: usize| -> (f64, f64) {
            if m == 0 { (51.77, 0.) } else { (51.6 + if m >= 8 { 0.14 } else { 0.05 } * m as f64, 1.3 + 2.00 * m as f64) }
        };
        let spec = DrafterSpec { block: 15, head: HeadScore::CandidateProbability, copy: 0 };

        // Job #32081 per-request accepted drafts per cycle (B13=C4, B15=C8, B17=C16).
        let fitq_c4 = [1.86, 1.54, 0.70, 0.40];
        let fitq_c16 = [2.56, 1.91, 1.91, 1.35, 1.32, 1.19, 0.90, 0.30,
            0.84, 0.84, 0.67, 0.65, 0.65, 0.54, 0.47, 0.36];
        let bf16_c4 = [1.86, 1.50, 0.76, 0.37];
        let bf16_c8 = [2.02, 1.42, 1.05, 0.93, 0.90, 0.86, 0.70, 0.34];
        let bf16_c16 = [2.48, 1.91, 1.91, 1.29, 1.25, 1.13, 1.08, 0.42,
            0.80, 0.78, 0.72, 0.60, 0.60, 0.57, 0.34, 0.27];

        // C1 code & prose: full speedup, zero throughput pauses, zero probes!
        for (accs, tf, min_ratio) in [(&[2.43][..], &fitq_time as &dyn Fn(usize, usize) -> (f64, f64), 2.8),
            (&[0.45][..], &fitq_time, 1.20), (&[2.19][..], &bf16_time, 2.8), (&[0.44][..], &bf16_time, 1.25)] {
            let (off, _) = sim_warmed_batch(spec, DraftControl::Off, accs, 320, tf);
            let (hist, pol) = sim_warmed_batch(spec, DraftControl::History, accs, 320, tf);
            assert!(hist / off >= min_ratio, "C1 ratio {:.2}x < {min_ratio:.2}x", hist / off);
            assert_eq!((pol.stats().throughput_paused_rounds, pol.stats().throughput_probe_rounds), (0, 0));
        }

        // C4 FITQ & BF16 + C8 BF16: preserve full speedup (never paused).
        for (accs, tf, min_ratio) in [(&fitq_c4[..], &fitq_time as &dyn Fn(usize, usize) -> (f64, f64), 1.05),
            (&bf16_c4[..], &bf16_time, 1.15), (&bf16_c8[..], &bf16_time, 1.04)] {
            let (off, _) = sim_warmed_batch(spec, DraftControl::Off, accs, 160, tf);
            let (hist, pol) = sim_warmed_batch(spec, DraftControl::History, accs, 160, tf);
            assert!(hist / off >= min_ratio, "ratio {:.2}x < {min_ratio:.2}x", hist / off);
            assert_eq!(pol.stats().throughput_paused_rounds, 0);
        }

        // C16 FITQ mixed: unguarded fixed-depth crashes to ~0.70x; gated history recovers >= 0.94x!
        let (fitq_off16, _) = sim_warmed_batch(spec, DraftControl::Off, &fitq_c16, 160, fitq_time);
        let (fitq_fixed16, _) = sim_warmed_batch(spec, DraftControl::Fixed(15), &fitq_c16, 160, fitq_time);
        let (fitq_hist16, fitq_pol16) = sim_warmed_batch(spec, DraftControl::History, &fitq_c16, 160, fitq_time);
        eprintln!("32081 sim FITQ C16: off={fitq_off16:.1} fixed={fitq_fixed16:.1} ({:.2}x) hist={fitq_hist16:.1} ({:.2}x) paused_rounds={}",
            fitq_fixed16 / fitq_off16, fitq_hist16 / fitq_off16, fitq_pol16.stats().throughput_paused_rounds);
        assert!(fitq_fixed16 / fitq_off16 < 0.75, "baseline must reproduce 32081 regression: {:.2}x", fitq_fixed16 / fitq_off16);
        assert!(fitq_hist16 / fitq_off16 >= 0.94, "FITQ C16 recovered only {:.2}x", fitq_hist16 / fitq_off16);
        assert!(fitq_pol16.stats().throughput_paused_rounds > 0);
        assert!(fitq_pol16.throughput_paused(256, 16));

        // C16 BF16 mixed: lifts over unguarded fixed-depth regression.
        let (bf16_off16, _) = sim_warmed_batch(spec, DraftControl::Off, &bf16_c16, 160, bf16_time);
        let (bf16_fixed16, _) = sim_warmed_batch(spec, DraftControl::Fixed(15), &bf16_c16, 160, bf16_time);
        let (bf16_hist16, bf16_pol16) = sim_warmed_batch(spec, DraftControl::History, &bf16_c16, 160, bf16_time);
        eprintln!("32081 sim BF16 C16: off={bf16_off16:.1} fixed={bf16_fixed16:.1} ({:.2}x) hist={bf16_hist16:.1} ({:.2}x) paused_rounds={}",
            bf16_fixed16 / bf16_off16, bf16_hist16 / bf16_off16, bf16_pol16.stats().throughput_paused_rounds);
        assert!(bf16_hist16 > bf16_fixed16, "BF16 C16 hist {bf16_hist16:.1} should beat unguarded {bf16_fixed16:.1}");
        assert!(bf16_hist16 / bf16_off16 >= 0.89, "BF16 C16 ratio {:.2}x", bf16_hist16 / bf16_off16);

        // C8 FITQ mixed: unguarded ~0.88x -> gated history recovers >= 0.94x.
        let fitq_c8 = [2.10, 1.50, 1.15, 0.85, 0.60, 0.45, 0.35, 0.25];
        let (fitq_off8, _) = sim_warmed_batch(spec, DraftControl::Off, &fitq_c8, 160, fitq_time);
        let (fitq_fixed8, _) = sim_warmed_batch(spec, DraftControl::Fixed(15), &fitq_c8, 160, fitq_time);
        let (fitq_hist8, fitq_pol8) = sim_warmed_batch(spec, DraftControl::History, &fitq_c8, 160, fitq_time);
        eprintln!("32081 sim FITQ C8:  off={fitq_off8:.1} fixed={fitq_fixed8:.1} ({:.2}x) hist={fitq_hist8:.1} ({:.2}x) paused_rounds={}",
            fitq_fixed8 / fitq_off8, fitq_hist8 / fitq_off8, fitq_pol8.stats().throughput_paused_rounds);
        assert!(fitq_hist8 > fitq_fixed8 && fitq_hist8 / fitq_off8 >= 0.92,
            "FITQ C8 hist {fitq_hist8:.1} ({:.2}x) vs fixed {fitq_fixed8:.1}", fitq_hist8 / fitq_off8);

        // C16 FITQ ALL-CODE: NO hardcoded concurrency cutoff — stays active and delivers >= 1.45x!
        let all_code = [2.43; 16];
        let (code_hist16, code_pol16) = sim_warmed_batch(spec, DraftControl::History, &all_code, 160, fitq_time);
        eprintln!("32081 sim FITQ C16 all-code: off={fitq_off16:.1} hist={code_hist16:.1} ({:.2}x) paused={}",
            code_hist16 / fitq_off16, code_pol16.throughput_paused(256, 16));
        assert!(code_hist16 / fitq_off16 >= 1.45, "all-code C16 ratio {:.2}x", code_hist16 / fitq_off16);
        assert!(!code_pol16.throughput_paused(256, 16));
    }

    #[test]
    fn throughput_gate_preserves_moe_high_concurrency_and_resists_single_noisy_request() {
        let spec = DrafterSpec { block: 7, head: HeadScore::Logit, copy: 0 };
        // Spark MoE model (concave verify rows, modest dSpark cost): C16 genuinely wins.
        let moe_time = |c: usize, m: usize| -> (f64, f64) {
            let rows = if m == 0 { c } else { c + m * 3 };
            let v = 12.0 + 5.8 * (rows as f64).sqrt();
            let d = if m == 0 { 0. } else { 3.0 + 0.18 * m as f64 };
            (v, d)
        };
        let moe_c16 = [3.4, 3.0, 2.8, 2.6, 2.5, 2.3, 2.1, 2.0, 1.9, 1.8, 1.6, 1.5, 1.4, 1.3, 1.1, 0.9];
        let (off, _) = sim_warmed_batch(spec, DraftControl::Off, &moe_c16, 160, moe_time);
        let (fixed, _) = sim_warmed_batch(spec, DraftControl::Fixed(7), &moe_c16, 160, moe_time);
        let (hist, pol) = sim_warmed_batch(spec, DraftControl::History, &moe_c16, 160, moe_time);
        assert!(hist >= fixed * 0.98 && hist > off * 1.05, "MoE C16 hist {hist:.1} vs fixed {fixed:.1}, off {off:.1}");
        assert!(!pol.throughput_paused(256, 16));

        // Adversarial batch: 15 high-acceptance code requests + 1 near-zero noise request.
        // P25 and harmonic mean must keep drafting active instead of letting 1 request pause 15.
        let mut adv = [3.0; 16];
        adv[15] = 0.05;
        let (_, adv_pol) = sim_warmed_batch(spec, DraftControl::History, &adv, 160, moe_time);
        assert!(!adv_pol.throughput_paused(256, 16), "single noisy request must not pause 15 code requests");
    }

    #[test]
    fn throughput_gate_recovers_instantly_on_c16_to_c1_drop_and_reprobes_prose_to_code_shift() {
        let spec = DrafterSpec { block: 15, head: HeadScore::CandidateProbability, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        let ids16: Vec<(u64, usize)> = (1..=16).map(|id| (id, 15)).collect();

        // Phase 1: C16 low-acceptance prose (tpc = 1.4, T_spec = 80 ms vs T_plain = 37 ms -> 0.65x).
        for _ in 0..20 {
            policy.begin_round(256, 16);
            let depths = policy.plan(&ids16, 64);
            let drafted = depths.iter().any(|&d| d > 0);
            let (round_s, draft_s) = if drafted { (0.080, 0.038) } else { (0.037, 0.) };
            let outcomes: Vec<_> = ids16.iter().enumerate()
                .map(|(i, &(id, _))| outcome(id, if drafted { 2 } else { 0 }, usize::from(drafted && i % 3 == 0)))
                .collect();
            policy.observe_timing(&outcomes, 256, round_s, draft_s);
            policy.observe(&outcomes, false);
        }
        assert!(policy.throughput_paused(256, 16), "C16 prose must pause drafting");
        policy.begin_round(256, 16);
        assert_eq!(policy.plan(&ids16, 64), vec![0; 16], "paused C16 must skip drafting");
        let plain_out: Vec<_> = ids16.iter().map(|&(id, _)| outcome(id, 0, 0)).collect();
        policy.observe_timing(&plain_out, 256, 0.037, 0.);
        policy.observe(&plain_out, false);

        // Phase 2: Concurrency drops C16 -> C1. Bucket 0 is independent -> drafts on round 1!
        policy.begin_round(256, 1);
        assert_eq!(policy.plan(&[(99, 15)], 64), vec![15], "C1 must draft immediately despite paused C16");
        let c1_out = [outcome(99, 5, 3)];
        policy.observe_timing(&c1_out, 256, 0.043, 0.0033);
        policy.observe(&c1_out, false);
        assert!(!policy.throughput_paused(256, 1));

        // Phase 3: C16 switches to high-acceptance code (acc = 3 -> tpc = 4.0, 4/80ms = 50 > 1/37ms = 27).
        // Periodic re-probe must detect the shift and unpause within MAX_BACKOFF rounds.
        let code_ids: Vec<(u64, usize)> = (101..=116).map(|id| (id, 15)).collect();
        let mut resumed_at = None;
        for step in 0..=(throughput::MAX_BACKOFF as usize + throughput::PROBE_SPEC_ROUNDS as usize + 4) {
            policy.begin_round(256, 16);
            let depths = policy.plan(&code_ids, 64);
            let drafted = depths.iter().any(|&d| d > 0);
            let (round_s, draft_s) = if drafted { (0.080, 0.038) } else { (0.037, 0.) };
            let outcomes: Vec<_> = code_ids.iter()
                .map(|&(id, _)| outcome(id, if drafted { 5 } else { 0 }, if drafted { 3 } else { 0 }))
                .collect();
            policy.observe_timing(&outcomes, 256, round_s, draft_s);
            policy.observe(&outcomes, false);
            if !policy.throughput_paused(256, 16) {
                resumed_at = Some(step);
                break;
            }
        }
        assert!(resumed_at.is_some(), "paused C16 must re-enable drafting once workload shifts to code");
        policy.begin_round(256, 16);
        assert_eq!(policy.plan(&code_ids, 64), vec![15; 16]);
    }

    #[test]
    fn throughput_gate_ignores_fixed_off_untimed_and_caller_plain_rounds() {
        let spec = DrafterSpec { block: 7, head: HeadScore::Probability, copy: 0 };
        let ids16: Vec<(u64, usize)> = (1..=16).map(|id| (id, 7)).collect();

        // Fixed control never pauses even under catastrophic draft cost.
        let mut fixed = DraftHistory::new(spec, DraftControl::Fixed(7));
        for _ in 0..40 {
            fixed.begin_round(256, 16);
            let depths = fixed.plan(&ids16, 128);
            assert_eq!(depths, vec![7; 16]);
            let outcomes: Vec<_> = ids16.iter().map(|&(id, _)| outcome(id, 7, 0)).collect();
            fixed.observe_timing(&outcomes, 256, 0.100, 0.060);
            fixed.observe(&outcomes, false);
        }
        assert!(!fixed.throughput_paused(256, 16));
        assert_eq!(fixed.stats().throughput_paused_rounds, 0);

        // CallerPlain (room == 0, e.g. spec_lossless no_speculation arm) never perturbs C1 drafting.
        let mut history = DraftHistory::new(spec, DraftControl::History);
        for _ in 0..32 {
            history.begin_round(256, 1);
            assert_eq!(history.plan(&[(1, 0)], 64), vec![0]);
            let out = [outcome(1, 0, 0)];
            history.observe_timing(&out, 256, 0.037, 0.);
            history.observe(&out, false);
        }
        assert!(!history.throughput_paused(256, 1));
        history.begin_round(256, 1);
        assert_eq!(history.plan(&[(2, 7)], 64), vec![7]);
    }

    #[test]
    fn throughput_gate_preserves_unscored_request_history_and_handles_interleaved_lanes() {
        // Token-only (MTP/Markov) requests must keep their learned acceptance window across pauses.
        let spec = DrafterSpec { block: 4, head: HeadScore::None, copy: 0 };
        let mut policy = DraftHistory::new(spec, DraftControl::History);
        let ids8: Vec<(u64, usize)> = (1..=8).map(|id| (id, 4)).collect();
        // Warm 8 requests with 2 accepted drafts per round, but very slow draft cost so C8 pauses.
        for _ in 0..16 {
            policy.begin_round(256, 8);
            let depths = policy.plan(&ids8, 64);
            let drafted = depths.iter().any(|&d| d > 0);
            let outcomes: Vec<_> = ids8.iter().zip(&depths)
                .map(|(&(id, _), &d)| outcome(id, d, d.min(2))).collect();
            policy.observe_timing(&outcomes, 256, if drafted { 0.120 } else { 0.030 }, if drafted { 0.090 } else { 0. });
            policy.observe(&outcomes, false);
        }
        assert!(policy.throughput_paused(256, 8));
        // Run 12 paused rounds (> REQUEST_WINDOW = 8): request history must NOT age out!
        for _ in 0..12 {
            policy.begin_round(256, 8);
            assert_eq!(policy.plan(&ids8, 64), vec![0; 8]);
            let outcomes: Vec<_> = ids8.iter().map(|&(id, _)| outcome(id, 0, 0)).collect();
            policy.observe_timing(&outcomes, 256, 0.030, 0.);
            policy.observe(&outcomes, false);
        }
        assert!(policy.probability(1, 0) > KEEP_CUT && policy.probability(1, 1) > KEEP_CUT,
            "request acceptance window must survive paused rounds");

        // Interleaved 2-lane pipelining: lane 0 and lane 1 both plan before either observes.
        let mut two_lane = DraftHistory::new(DrafterSpec { block: 7, head: HeadScore::Logit, copy: 0 }, DraftControl::History);
        let lane0: Vec<(u64, usize)> = (1..=8).map(|id| (id, 7)).collect();
        let lane1: Vec<(u64, usize)> = (101..=108).map(|id| (id, 7)).collect();
        for _ in 0..40 {
            two_lane.begin_round(256, 8);
            let d0 = two_lane.plan(&lane0, 64);
            two_lane.begin_round(256, 8);
            let d1 = two_lane.plan(&lane1, 64);
            let o0: Vec<_> = lane0.iter().zip(&d0).map(|(&(id, _), &d)| outcome(id, d.min(2), 0)).collect();
            let o1: Vec<_> = lane1.iter().zip(&d1).map(|(&(id, _), &d)| outcome(id, d.min(2), 0)).collect();
            let drafted0 = d0.iter().any(|&d| d > 0);
            let drafted1 = d1.iter().any(|&d| d > 0);
            two_lane.observe_timing(&o0, 256, if drafted0 { 0.090 } else { 0.035 }, if drafted0 { 0.055 } else { 0. });
            two_lane.observe(&o0, false);
            two_lane.observe_timing(&o1, 256, if drafted1 { 0.090 } else { 0.035 }, if drafted1 { 0.055 } else { 0. });
            two_lane.observe(&o1, false);
        }
        assert!(two_lane.throughput_paused(256, 8));
        let snap = two_lane.snapshot();
        assert!(snap["throughput_paused_rounds"].as_u64().unwrap() > 0);
        assert!(!snap["throughput_paused_cells"].as_array().unwrap().is_empty());
    }
}
