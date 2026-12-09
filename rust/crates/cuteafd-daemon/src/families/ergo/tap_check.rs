//! Pass/fail rules of Ergo's two dSpark hardware checks (#530 PLAN §9.2a), fixed
//! here, with their tests, before any run.
//!
//! Tap site: the engine's `LayerExit(l)` tap rows against reference exits of
//! the same tokens. The relative error is glmf-golden's layer check
//! (`similarity`: ‖ours − theirs‖ / ‖theirs‖), judged against the reference's own
//! layer-to-layer difference d(l) = min(rel_l2(ref(l−1), ref(l)),
//! rel_l2(ref(l+1), ref(l))). A tap passes when its error is at most
//! [`TAP_SITE_MARGIN`] · d(l). A neighbouring exit is about d(l) away, so a tap
//! taken one layer early or late fails, while quantized-expert and KV noise
//! below half a layer's change passes. It is not bitwise: the engine serves
//! quantized experts and KV, and the reference is the BF16 checkpoint.
//!
//! Drafter oracle: the engine drafter and the pinned reference
//! (python/reference/families/ergo/dspark.py) draft on the same tap rows. This is
//! a kernel oracle, not a quality gate.
use anyhow::{Result, ensure};

/// Largest tap error, as a fraction of the reference's layer-to-layer difference.
pub(crate) const TAP_SITE_MARGIN: f64 = 0.5;
/// Fewest anchors, in percent, whose first draft equals the reference's.
pub(crate) const ORACLE_FIRST_DRAFT_MIN_PERCENT: usize = 95;
/// Lowest final-norm cosine of any anchor's block rows against the reference.
pub(crate) const ORACLE_HIDDEN_COSINE_MIN: f64 = 0.995;
/// Largest confidence error on rows whose previous token agrees.
pub(crate) const ORACLE_CONFIDENCE_MAX_ERROR: f64 = 0.02;

/// `(cosine, ‖a − b‖ / ‖b‖)` in f64, as glmf-golden's layer check computes it.
pub(crate) fn similarity(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut dot, mut na, mut nb, mut diff) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        na += x * x;
        nb += y * y;
        diff += (x - y) * (x - y);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(f64::MIN_POSITIVE), diff.sqrt() / nb.sqrt().max(f64::MIN_POSITIVE))
}

/// Refuse a non-finite value: f64 `min`/`max` would silently skip a NaN.
fn finite(values: &[f32], what: &str) -> Result<()> {
    match values.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(at) => anyhow::bail!("{what}: non-finite value {} at element {at}", values[at]),
    }
}

/// Little-endian BF16 bytes as f32.
pub(crate) fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TapVerdict {
    pub layer: usize,
    /// rel_l2(engine(l), ref(l)).
    pub error: f64,
    /// d(l): the nearer neighbouring reference exit.
    pub step: f64,
    pub cosine: f64,
    pub pass: bool,
}

/// Judge the engine's `LayerExit(layer)` rows against the reference exits of
/// `layer - 1`, `layer` and `layer + 1` (all `[rows, hidden]` BF16 bytes).
pub(crate) fn judge_tap(layer: usize, engine: &[u8], previous: &[u8], exit: &[u8], next: &[u8]) -> Result<TapVerdict> {
    ensure!(!exit.is_empty() && [engine, previous, next].iter().all(|v| v.len() == exit.len()),
        "Ergo tap check layer {layer}: engine and reference exits differ in extent");
    let (engine, previous, exit, next) = (bf16s(engine), bf16s(previous), bf16s(exit), bf16s(next));
    for (values, what) in [(&engine, "engine tap"), (&previous, "reference exit l-1"), (&exit, "reference exit l"),
        (&next, "reference exit l+1")] {
        finite(values, &format!("Ergo tap check layer {layer} {what}"))?;
    }
    let (cosine, error) = similarity(&engine, &exit);
    let step = similarity(&previous, &exit).1.min(similarity(&next, &exit).1);
    ensure!(step.is_finite() && step > 0.0 && error.is_finite() && cosine.is_finite(),
        "Ergo tap check layer {layer}: degenerate reference (layer step {step}, error {error}, cosine {cosine})");
    Ok(TapVerdict { layer, error, step, cosine, pass: error <= TAP_SITE_MARGIN * step })
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct OracleScore {
    pub anchors: usize,
    pub identical: usize,
    pub first: usize,
    pub worst_cosine: f64,
    pub confidence_error: f64,
}

impl OracleScore {
    pub(crate) fn new() -> Self {
        Self { worst_cosine: 1.0, ..Self::default() }
    }

    /// One anchor: engine vs reference drafts, confidences and final-norm rows.
    /// Every slice must be complete (`depth` drafts and confidences, equal
    /// nonempty hidden rows) and finite; an incomplete or non-finite anchor
    /// fails the oracle instead of being scored on its overlap.
    pub(crate) fn record(&mut self, depth: usize, ours: &[u32], theirs: &[u32], our_confidence: &[f32],
        their_confidence: &[f32], our_hidden: &[f32], their_hidden: &[f32]) -> Result<()> {
        ensure!(depth > 0 && [ours.len(), theirs.len(), our_confidence.len(), their_confidence.len()]
            .iter().all(|&n| n == depth), "Ergo draft oracle anchor is incomplete: drafts {}/{}, confidence {}/{}, \
            depth {depth}", ours.len(), theirs.len(), our_confidence.len(), their_confidence.len());
        ensure!(!their_hidden.is_empty() && our_hidden.len() == their_hidden.len(),
            "Ergo draft oracle final-norm rows differ in extent: {} vs {}", our_hidden.len(), their_hidden.len());
        for (values, what) in [(our_confidence, "engine confidence"), (their_confidence, "reference confidence"),
            (our_hidden, "engine final-norm rows"), (their_hidden, "reference final-norm rows")] {
            finite(values, &format!("Ergo draft oracle {what}"))?;
        }
        self.anchors += 1;
        self.identical += usize::from(ours == theirs);
        self.first += usize::from(ours.first().is_some() && ours.first() == theirs.first());
        self.worst_cosine = self.worst_cosine.min(similarity(our_hidden, their_hidden).0);
        for k in 0..depth {
            if k > 0 && ours[k - 1] != theirs[k - 1] {
                break;
            }
            let error = f64::from((our_confidence[k] - their_confidence[k]).abs());
            self.confidence_error = self.confidence_error.max(error);
        }
        Ok(())
    }

    pub(crate) fn pass(&self) -> bool {
        self.anchors > 0
            && self.first * 100 >= ORACLE_FIRST_DRAFT_MIN_PERCENT * self.anchors
            && self.worst_cosine >= ORACLE_HIDDEN_COSINE_MIN
            && self.confidence_error <= ORACLE_CONFIDENCE_MAX_ERROR
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| super::super::draft::bf16_rne(*v).to_le_bytes()).collect()
    }

    /// A residual stream whose layers each add a distinct update of relative size ~0.2.
    fn stream(layers: usize, width: usize) -> Vec<Vec<f32>> {
        let mut state: Vec<f32> = (0..width).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        let mut out = vec![state.clone()];
        for l in 1..layers {
            for (i, v) in state.iter_mut().enumerate() {
                *v += 0.4 * (((i * (l + 3) * 13 % 97) as f32 - 48.0) / 48.0);
            }
            out.push(state.clone());
        }
        out
    }

    #[test]
    fn similarity_matches_glmf_layer_check() {
        let (cosine, rel) = similarity(&[1.0, 0.0], &[1.0, 0.0]);
        assert_eq!((cosine, rel), (1.0, 0.0));
        let (cosine, rel) = similarity(&[3.0, 4.0], &[0.0, 5.0]);
        assert!((cosine - 0.8).abs() < 1e-12 && (rel - (10f64).sqrt() / 5.0).abs() < 1e-12);
    }

    #[test]
    fn the_right_exit_passes_and_a_neighbouring_exit_fails() -> Result<()> {
        let s = stream(4, 4096);
        let (prev, exit, next) = (bytes(&s[0]), bytes(&s[1]), bytes(&s[2]));
        // Exact, and with noise of a tenth of the layer step: pass.
        assert!(judge_tap(1, &exit, &prev, &exit, &next)?.pass);
        let noisy: Vec<f32> = s[1].iter().zip(&s[2]).map(|(a, b)| a + 0.1 * (b - a)).collect();
        let v = judge_tap(1, &bytes(&noisy), &prev, &exit, &next)?;
        assert!(v.pass && v.error < 0.2 * v.step, "{v:?}");
        // Off by one in either direction: fail.
        assert!(!judge_tap(1, &prev, &prev, &exit, &next)?.pass);
        assert!(!judge_tap(1, &next, &prev, &exit, &next)?.pass);
        // Noise of 0.6 of the step toward the next exit: fail (margin 0.5).
        let far: Vec<f32> = s[1].iter().zip(&s[2]).map(|(a, b)| a + 0.6 * (b - a)).collect();
        assert!(!judge_tap(1, &bytes(&far), &prev, &exit, &next)?.pass);
        Ok(())
    }

    #[test]
    fn mismatched_extents_and_degenerate_neighbours_refuse() {
        let s = stream(3, 64);
        let (a, b) = (bytes(&s[0]), bytes(&s[1]));
        assert!(judge_tap(1, &a[..64], &a, &b, &a).is_err());
        assert!(judge_tap(1, &b, &b, &b, &b).is_err());
    }

    #[test]
    fn oracle_passes_only_inside_every_bound() -> Result<()> {
        let hidden = vec![1.0f32; 16];
        let drafts = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let confidence = [0.5f32; 8];
        let mut score = OracleScore::new();
        for _ in 0..20 {
            score.record(8, &drafts, &drafts, &confidence, &confidence, &hidden, &hidden)?;
        }
        assert!(score.pass());
        assert_eq!((score.identical, score.first), (20, 20));
        // One first-draft miss in 20 is 95%: pass; two is 90%: fail.
        let other = [9u32, 2, 3, 4, 5, 6, 7, 8];
        for (misses, pass) in [(1, true), (2, false)] {
            let mut mixed = OracleScore::new();
            for i in 0..20 {
                mixed.record(8, if i < misses { &other } else { &drafts }, &drafts, &confidence, &confidence,
                    &hidden, &hidden)?;
            }
            assert_eq!((mixed.first, mixed.pass()), (20 - misses, pass));
        }
        // A confidence error past 0.02 on an agreeing row fails; past a divergence it is not counted.
        let mut off = OracleScore::new();
        let mut shifted = confidence;
        shifted[3] = 0.53;
        off.record(8, &drafts, &drafts, &shifted, &confidence, &hidden, &hidden)?;
        assert!(!off.pass());
        let mut diverged = OracleScore::new();
        let branch = [1u32, 2, 0, 4, 5, 6, 7, 8];
        diverged.record(8, &branch, &drafts, &shifted, &confidence, &hidden, &hidden)?;
        assert!(diverged.confidence_error < 1e-9 && diverged.pass());
        // A final-norm cosine below 0.995 fails.
        let mut bent = OracleScore::new();
        let tilted: Vec<f32> = (0..16).map(|i| if i < 2 { -1.0 } else { 1.0 }).collect();
        bent.record(8, &drafts, &drafts, &confidence, &confidence, &tilted, &hidden)?;
        assert!(bent.worst_cosine < ORACLE_HIDDEN_COSINE_MIN && !bent.pass());
        assert!(!OracleScore::new().pass());
        Ok(())
    }

    /// Review #1482 B2: a NaN never hides behind min/max, and a short anchor is
    /// refused rather than scored on its overlap.
    #[test]
    fn non_finite_or_incomplete_inputs_refuse() {
        let s = stream(4, 256);
        let (prev, exit, next) = (bytes(&s[0]), bytes(&s[1]), bytes(&s[2]));
        let mut poisoned = s[1].clone();
        poisoned[17] = f32::NAN;
        assert!(judge_tap(1, &bytes(&poisoned), &prev, &exit, &next).is_err());
        assert!(judge_tap(1, &exit, &bytes(&poisoned), &exit, &next).is_err());
        let mut inf = s[2].clone();
        inf[3] = f32::INFINITY;
        assert!(judge_tap(1, &exit, &prev, &exit, &bytes(&inf)).is_err());
        let (hidden, drafts, confidence) = (vec![1.0f32; 16], [1u32, 2, 3, 4, 5, 6, 7, 8], [0.5f32; 8]);
        let mut score = OracleScore::new();
        assert!(score.record(8, &drafts[..7], &drafts, &confidence, &confidence, &hidden, &hidden).is_err());
        assert!(score.record(8, &drafts, &drafts, &confidence[..7], &confidence, &hidden, &hidden).is_err());
        assert!(score.record(8, &drafts, &drafts, &confidence, &confidence, &hidden[..8], &hidden).is_err());
        assert!(score.record(8, &drafts, &drafts, &confidence, &confidence, &[], &[]).is_err());
        let mut nan_confidence = confidence;
        nan_confidence[7] = f32::NAN;
        assert!(score.record(8, &drafts, &drafts, &nan_confidence, &confidence, &hidden, &hidden).is_err());
        let mut nan_hidden = hidden.clone();
        nan_hidden[0] = f32::NAN;
        assert!(score.record(8, &drafts, &drafts, &confidence, &confidence, &hidden, &nan_hidden).is_err());
        assert_eq!(score, OracleScore::new(), "a refused anchor changes nothing");
    }
}
