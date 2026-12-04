//! Whether one decode measurement ran throttled: its own request interval's
//! power-cap and thermal seconds, SM clock and power limit, from the
//! `interval` summary every `/v1/thermal` window carries per GPU
//! (`cuteafd_core::thermal`, the same gpu-powerd or NVML samples as the whole-run
//! window). A throttled or unknown cell is flagged and left out of A/B pairs.
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A GPU is throttled once it spent this share of its reason-covered interval
/// with a power-cap, thermal or power-brake reason active.
pub const THROTTLED_FRACTION: f64 = 0.1;

/// Slack when comparing covered seconds with the window (both rounded to ms).
const COVERAGE_TOLERANCE_S: f64 = 0.005;

/// What a measurement's interval establishes.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Every GPU's samples span the whole window, all with a reason mask, and
    /// stay under the threshold.
    #[default]
    Clean,
    /// Some GPU reached the threshold.
    Throttled,
    /// No GPU reached it, but some GPU's interval is not fully reason-covered
    /// (a sampler gap, a window before the first sample, or a maskless
    /// reading): it cannot be called clean.
    Unknown,
}

/// One measurement's throttle record: the verdict over every GPU, and the GPU
/// with the highest throttled share.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Throttle {
    pub verdict: Verdict,
    /// That GPU's seconds of the interval its samples cover.
    pub covered_s: f64,
    /// Of those, seconds whose reading carried a reason mask.
    pub reason_covered_s: f64,
    /// Seconds with any throttle reason active.
    pub throttle_s: f64,
    /// `throttle_s / reason_covered_s`.
    pub fraction: f64,
    /// Reasons active on any GPU during the interval (`sw_power_cap`, ...).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<u64>,
    /// Lowest per-GPU time-weighted mean SM clock over the interval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_clock_mean_mhz: Option<f64>,
    /// Lowest per-GPU time-weighted mean power limit over the interval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_limit_mean_w: Option<f64>,
}

/// The throttle record of a `/v1/thermal` window, or `None` when the server has
/// no sampler or predates per-interval summaries. A GPU whose interval no sample
/// covers, or whose samples leave part of the window (`seconds`) uncovered or
/// without a reason mask, makes the record unknown unless another GPU is
/// already throttled.
pub fn of(window: Option<&Value>) -> Option<Throttle> {
    let window = window?;
    let gpus = window["gpus"].as_array()?;
    let span = window["seconds"].as_f64();
    let mut worst: Option<Throttle> = None;
    let (mut any_throttled, mut incomplete, mut any_interval) = (false, false, false);
    let mut reasons: Vec<String> = Vec::new();
    let (mut clock, mut limit): (Option<f64>, Option<f64>) = (None, None);
    let min = |current: Option<f64>, value: Option<f64>| match (current, value) {
        (Some(a), Some(b)) => Some(a.min(b)), (a, b) => a.or(b) };
    for gpu in gpus {
        let interval = &gpu["interval"];
        if !interval.is_object() { continue; }
        any_interval = true;
        let covered = interval["covered_s"].as_f64().unwrap_or(0.0);
        let reason_covered = interval["reason_covered_s"].as_f64().unwrap_or(0.0);
        let seconds = interval["throttle_s"].as_object();
        let any = seconds.and_then(|s| s.get("any")).and_then(Value::as_f64).unwrap_or(0.0);
        for (name, value) in seconds.into_iter().flatten() {
            if name != "any" && value.as_f64().is_some_and(|v| v > 0.0) && !reasons.contains(name) {
                reasons.push(name.clone());
            }
        }
        clock = min(clock, interval["sm_clock_mean_mhz"].as_f64());
        limit = min(limit, interval["power_limit_mean_w"].as_f64());
        // Known throttle seconds over known seconds: missing masks never dilute it.
        let fraction = if reason_covered > 0.0 { any / reason_covered } else { 0.0 };
        any_throttled |= reason_covered > 0.0 && fraction >= THROTTLED_FRACTION;
        let needed = span.map_or(covered, |s| s.max(covered));
        incomplete |= covered <= 0.0 || reason_covered + COVERAGE_TOLERANCE_S < needed;
        if worst.as_ref().is_none_or(|w| fraction > w.fraction) {
            worst = Some(Throttle { covered_s: covered, reason_covered_s: reason_covered, throttle_s: any,
                fraction: (fraction * 1000.0).round() / 1000.0, gpu: gpu["index"].as_u64(), ..Throttle::default() });
        }
    }
    if !any_interval { return None; }
    let mut out = worst?;
    out.verdict = if any_throttled { Verdict::Throttled } else if incomplete { Verdict::Unknown } else { Verdict::Clean };
    reasons.sort();
    out.reasons = reasons;
    out.sm_clock_mean_mhz = clock;
    out.power_limit_mean_w = limit;
    Some(out)
}

impl Throttle {
    pub fn throttled(&self) -> bool { self.verdict == Verdict::Throttled }
}

/// Whether a measurement is known to have run throttled.
pub fn throttled(record: Option<&Throttle>) -> bool {
    record.is_some_and(Throttle::throttled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn gpu(index: u64, covered: f64, reason_covered: f64, any: f64) -> Value {
        let (clock, limit) = if any > 0.0 { (1800.0, 400.0) } else { (2740.0, 520.0) };
        json!({"index": index, "interval": {"covered_s": covered, "reason_covered_s": reason_covered,
            "sm_clock_mean_mhz": clock, "power_limit_mean_w": limit,
            "throttle_s": {"sw_power_cap": any, "sw_thermal": 0.0, "hw_thermal": 0.0, "hw_power_brake": 0.0, "any": any}}})
    }

    /// A window as long as its first GPU's coverage, so only masks matter.
    fn verdict(gpus: Vec<Value>) -> Throttle {
        let seconds = gpus[0]["interval"]["covered_s"].clone();
        of(Some(&json!({"seconds": seconds, "gpus": gpus}))).unwrap()
    }

    #[test]
    fn any_gpu_over_the_threshold_throttles_and_the_worst_is_by_share() {
        // gpu1 capped for the whole 1.4 s request, gpu0 free.
        let t = verdict(vec![gpu(0, 1.4, 1.4, 0.0), gpu(1, 1.4, 1.4, 1.4)]);
        assert!(t.throttled() && throttled(Some(&t)));
        assert_eq!((t.gpu, t.throttle_s, t.fraction), (Some(1), 1.4, 1.0));
        assert_eq!(t.reasons, ["sw_power_cap"]);
        assert_eq!((t.sm_clock_mean_mhz, t.power_limit_mean_w), (Some(1800.0), Some(400.0)));
        // Unequal coverage: 0.9 of 10 s (9%) has more seconds, 0.2 of 1 s (20%) the higher share.
        let t = verdict(vec![gpu(0, 10.0, 10.0, 0.9), gpu(1, 1.0, 1.0, 0.2)]);
        assert_eq!((t.verdict, t.gpu, t.fraction), (Verdict::Throttled, Some(1), 0.2));
        // Partly capped (1.5 of 3 s) throttles; a 3% blip and an uncapped interval are clean.
        assert!(verdict(vec![gpu(0, 3.0, 3.0, 1.5)]).throttled());
        let light = verdict(vec![gpu(0, 3.0, 3.0, 0.1)]);
        assert_eq!(light.verdict, Verdict::Clean);
        let free = verdict(vec![gpu(0, 2.7, 2.7, 0.0)]);
        assert!(free.verdict == Verdict::Clean && free.reasons.is_empty());
    }

    #[test]
    fn missing_reason_masks_make_a_cell_unknown_not_clean() {
        // 1 s known capped of 11 s covered: 100% of what is known, so throttled.
        assert!(verdict(vec![gpu(0, 11.0, 1.0, 1.0)]).throttled());
        // 1 s known clean of 11 s: unknown, not clean.
        let t = verdict(vec![gpu(0, 11.0, 1.0, 0.0)]);
        assert_eq!(t.verdict, Verdict::Unknown);
        assert!(!t.throttled());
        // One GPU with no coverage at all leaves a clean partner unknown.
        assert_eq!(verdict(vec![gpu(0, 1.4, 1.4, 0.0), gpu(1, 0.0, 0.0, 0.0)]).verdict, Verdict::Unknown);
        assert_eq!(serde_json::to_value(&t).unwrap()["verdict"], "unknown");
    }

    #[test]
    fn samples_must_span_the_whole_window_to_be_clean() {
        let window = |seconds: f64, covered: f64| of(Some(&json!({"seconds": seconds,
            "gpus": [gpu(0, covered, covered, 0.0)]}))).unwrap().verdict;
        // Rounding slack only: still clean.
        assert_eq!(window(3.0, 2.998), Verdict::Clean);
        // A sampler pause or a window before the first sample leaves seconds
        // no reading holds: fully masked and unthrottled where sampled, yet unknown.
        assert_eq!(window(8.0, 4.5), Verdict::Unknown);
        assert_eq!(window(3.0, 1.0), Verdict::Unknown);
        // A throttled share of the sampled part still throttles.
        let partial = json!({"seconds": 8.0, "gpus": [gpu(0, 4.5, 4.5, 1.0)]});
        assert!(of(Some(&partial)).unwrap().throttled());
    }

    #[test]
    fn nothing_is_claimed_without_a_sampler_or_an_interval_summary() {
        assert_eq!(of(None), None);
        assert_eq!(of(Some(&Value::Null)), None);
        // An older server's window: no `interval`.
        assert_eq!(of(Some(&json!({"gpus": [{"index": 0, "throttle_s": {"sw_power_cap": 5.0}}]}))), None);
        assert!(!throttled(None));
    }
}
