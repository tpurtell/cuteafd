//! Whether one decode measurement ran throttled: its own request interval's
//! power-cap and thermal seconds, SM clock and power limit, from the
//! `interval` summary every `/v1/thermal` window carries per GPU
//! (`cuteafd_core::thermal`, the same gpu-powerd or NVML samples as the whole-run
//! window). A throttled cell is flagged on the card and left out of A/B pairs.
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A measurement is throttled once any GPU spent this share of its interval
/// with a power-cap, thermal or power-brake reason active.
pub const THROTTLED_FRACTION: f64 = 0.1;

/// One measurement's throttle record (the worst GPU's).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Throttle {
    /// Seconds of the measurement interval the samples cover.
    pub covered_s: f64,
    /// Seconds with any throttle reason active, on the worst GPU.
    pub throttle_s: f64,
    /// `throttle_s / covered_s`.
    pub fraction: f64,
    pub throttled: bool,
    /// Reasons active on any GPU during the interval (`sw_power_cap`, ...).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
    /// The worst GPU (most throttle seconds).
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
/// no sampler, predates per-interval summaries, or no sample covers the interval.
pub fn of(window: Option<&Value>) -> Option<Throttle> {
    let gpus = window?["gpus"].as_array()?;
    let mut out: Option<Throttle> = None;
    let mut reasons: Vec<String> = Vec::new();
    let (mut clock, mut limit): (Option<f64>, Option<f64>) = (None, None);
    for gpu in gpus {
        let interval = &gpu["interval"];
        let covered = interval["covered_s"].as_f64().filter(|c| *c > 0.0);
        let (Some(covered), Some(seconds)) = (covered, interval["throttle_s"].as_object()) else { continue };
        let any = seconds.get("any").and_then(Value::as_f64).unwrap_or(0.0);
        for (name, value) in seconds {
            if name != "any" && value.as_f64().is_some_and(|v| v > 0.0) && !reasons.contains(name) {
                reasons.push(name.clone());
            }
        }
        let min = |current: Option<f64>, value: Option<f64>| match (current, value) {
            (Some(a), Some(b)) => Some(a.min(b)), (a, b) => a.or(b) };
        clock = min(clock, interval["sm_clock_mean_mhz"].as_f64());
        limit = min(limit, interval["power_limit_mean_w"].as_f64());
        let fraction = any / covered;
        if out.as_ref().is_none_or(|worst| any > worst.throttle_s) {
            out = Some(Throttle { covered_s: covered, throttle_s: any, fraction: (fraction * 1000.0).round() / 1000.0,
                throttled: fraction >= THROTTLED_FRACTION, gpu: gpu["index"].as_u64(), ..Throttle::default() });
        }
    }
    let mut out = out?;
    reasons.sort();
    out.reasons = reasons;
    out.sm_clock_mean_mhz = clock;
    out.power_limit_mean_w = limit;
    Some(out)
}

/// Whether a measurement is known to have run throttled.
pub fn throttled(record: Option<&Throttle>) -> bool {
    record.is_some_and(|t| t.throttled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn gpu(index: u64, covered: f64, any: f64, power_cap: f64, clock: f64, limit: f64) -> Value {
        json!({"index": index, "interval": {"covered_s": covered, "sm_clock_mean_mhz": clock, "power_limit_mean_w": limit,
            "throttle_s": {"sw_power_cap": power_cap, "sw_thermal": 0.0, "hw_thermal": 0.0, "hw_power_brake": 0.0, "any": any}}})
    }

    #[test]
    fn the_worst_gpu_decides_and_the_threshold_is_a_share_of_the_interval() {
        // gpu1 capped for the whole 1.4 s request, gpu0 free.
        let window = json!({"gpus": [gpu(0, 1.4, 0.0, 0.0, 2740.0, 520.0), gpu(1, 1.4, 1.4, 1.4, 1800.0, 400.0)]});
        let t = of(Some(&window)).unwrap();
        assert!(t.throttled && throttled(Some(&t)));
        assert_eq!((t.gpu, t.throttle_s, t.fraction), (Some(1), 1.4, 1.0));
        assert_eq!(t.reasons, ["sw_power_cap"]);
        assert_eq!((t.sm_clock_mean_mhz, t.power_limit_mean_w), (Some(1800.0), Some(400.0)));
        // Partly capped: 1.5 of 3 s is throttled; 0.1 of 3 s (3%) is not.
        assert!(of(Some(&json!({"gpus": [gpu(0, 3.0, 1.5, 1.5, 2250.0, 460.0)]}))).unwrap().throttled);
        let light = of(Some(&json!({"gpus": [gpu(0, 3.0, 0.1, 0.1, 2700.0, 520.0)]}))).unwrap();
        assert!(!light.throttled && light.fraction < THROTTLED_FRACTION);
        // Uncapped.
        let free = of(Some(&json!({"gpus": [gpu(0, 2.7, 0.0, 0.0, 2700.0, 520.0)]}))).unwrap();
        assert!(!free.throttled && free.reasons.is_empty() && free.throttle_s == 0.0);
    }

    #[test]
    fn unknown_without_a_sampler_or_an_interval_summary() {
        assert_eq!(of(None), None);
        assert_eq!(of(Some(&Value::Null)), None);
        // An older server's window: no `interval`, so nothing is claimed.
        assert_eq!(of(Some(&json!({"gpus": [{"index": 0, "throttle_s": {"sw_power_cap": 5.0}}]}))), None);
        assert_eq!(of(Some(&json!({"gpus": [{"index": 0, "interval": {"covered_s": 0.0, "throttle_s": null}}]}))), None);
        assert!(!throttled(None));
        let t = Throttle { throttled: true, ..Throttle::default() };
        assert_eq!(serde_json::to_value(&t).unwrap()["throttled"], true);
    }
}
