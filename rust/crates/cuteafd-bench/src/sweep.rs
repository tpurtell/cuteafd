//! A client-side code-decode sweep at chosen concurrency levels, run by
//! `cuteafd bench smoke` against a launched server after (or instead of) its
//! profile: one untimed warm wave and one measured wave per level, in the
//! order given, then optionally C1 again ("post-load C1": single-stream decode
//! after the widest level has filled workspaces, graphs and pools, which the
//! draft-policy gates read). It runs in the driver's own binary, so both arms
//! of an A/B measure the same workload whatever their server builds contain.
use crate::client::Client;
use crate::panels::common::{aggregate, expert_usage_interval, graph_interval, mapped_interval, median, phase_counters, plain, wave, wave_cold, Timed};
use crate::panels::speed::CONTENT;
use crate::text::{corpus, decode_nonce, nonce};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Output tokens per request (the concurrency panel's width).
pub const TOKENS: u64 = 192;
/// Upper bound for a sweep's per-request output length.
pub const MAX_TOKENS: u64 = 8192;
/// `tokens == 0` requests no output budget: the body omits `max_tokens` and the
/// server's own output default bounds the request (a KV-reservation admission
/// probe: the lifetime is the whole server default, not the sweep's width).
pub const OMIT_TOKENS: u64 = 0;
/// Default coordinator-host window CPU PSI percent threshold above which a
/// timed sweep window is marked dirty.
pub const DEFAULT_WINDOW_CPU_PSI_MAX_PCT: f64 = 5.0;
/// Default graph-capture count delta threshold above which a timed sweep window
/// is marked dirty.
pub const DEFAULT_WINDOW_CAPTURES_MAX: u64 = 20;
/// Upper bound on additional re-measurements for a dirty timed window.
pub const MAX_DIRTY_WINDOW_RETRIES: u32 = 10;
/// Upper bound on timed repeats per concurrency level per pass.
pub const MAX_LEVEL_REPEATS: u32 = 11;

fn default_cpu_psi_max_pct() -> Option<f64> { Some(DEFAULT_WINDOW_CPU_PSI_MAX_PCT) }
fn default_captures_max() -> Option<u64> { Some(DEFAULT_WINDOW_CAPTURES_MAX) }
fn default_level_repeats() -> u32 { 1 }

/// Per-window contamination thresholds, bounded retries, and per-level repeat count.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WindowPolicy {
    /// Maximum coordinator-host window CPU PSI percent before a timed window is marked dirty.
    /// `None` disables the CPU PSI dirty check.
    #[serde(default = "default_cpu_psi_max_pct")]
    pub cpu_psi_max_pct: Option<f64>,
    /// Maximum graph capture count delta before a timed window is marked dirty.
    /// `None` disables the graph-capture dirty check.
    #[serde(default = "default_captures_max")]
    pub captures_max: Option<u64>,
    /// Maximum additional retries for a dirty timed window (`0..=MAX_DIRTY_WINDOW_RETRIES`).
    #[serde(default)]
    pub dirty_retries: u32,
    /// Timed windows measured per concurrency level per pass (`1..=MAX_LEVEL_REPEATS`, default 1).
    #[serde(default = "default_level_repeats")]
    pub level_repeats: u32,
}

impl Default for WindowPolicy {
    fn default() -> Self {
        Self {
            cpu_psi_max_pct: default_cpu_psi_max_pct(),
            captures_max: default_captures_max(),
            dirty_retries: 0,
            level_repeats: 1,
        }
    }
}

impl WindowPolicy {
    pub fn validate(&self) -> Result<()> {
        if let Some(psi) = self.cpu_psi_max_pct {
            anyhow::ensure!(psi.is_finite() && (0.0..=100.0).contains(&psi),
                "window cpu_psi_max_pct must be finite and within 0..=100, got {psi}");
        }
        anyhow::ensure!(self.dirty_retries <= MAX_DIRTY_WINDOW_RETRIES,
            "dirty_retries must be 0..={MAX_DIRTY_WINDOW_RETRIES}, got {}", self.dirty_retries);
        anyhow::ensure!((1..=MAX_LEVEL_REPEATS).contains(&self.level_repeats),
            "level_repeats must be 1..={MAX_LEVEL_REPEATS}, got {}", self.level_repeats);
        Ok(())
    }

    /// Whether this policy combined with `post_load_repeat` can send cold streaming
    /// requests carrying [`crate::client::COLD_HEADER`] (`x-cuteafd-bench-cold: 1`),
    /// which the server only honours on authorised requests (never on a keyless server).
    pub fn requires_cold_auth(&self, post_load_repeat: bool) -> bool {
        self.dirty_retries > 0 || (post_load_repeat && self.level_repeats > 1)
    }

    /// Describes why [`Self::requires_cold_auth`] is true, for actionable fail-closed errors.
    pub(crate) fn cold_auth_reason(&self, post_load_repeat: bool) -> Option<String> {
        let mut triggers = Vec::new();
        if self.dirty_retries > 0 {
            triggers.push(format!("dirty_retries={}", self.dirty_retries));
        }
        if post_load_repeat && self.level_repeats > 1 {
            triggers.push(format!("post_load_repeat with level_repeats={}", self.level_repeats));
        }
        (!triggers.is_empty()).then(|| triggers.join(" and "))
    }
}

/// One raw reading of `/proc/pressure/cpu` (`some` line).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CpuPsiReading {
    pub total_us: Option<u64>,
    pub avg10: Option<f64>,
}

/// Coordinator-host CPU PSI and graph-capture provenance over one timed window.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct WindowHealth {
    /// Exact window CPU PSI percent from `/proc/pressure/cpu` `some total=` delta
    /// divided by window wall duration (`delta_us / (wall_s * 1e6) * 100.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_cpu_psi_pct: Option<f64>,
    /// Raw `some total=` delta in microseconds across the timed window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_psi_total_delta_us: Option<u64>,
    /// Wall duration in seconds over which `window_cpu_psi_pct` was computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_wall_s: Option<f64>,
    /// Peak `some avg10` snapshot observed at the window boundaries (context & fallback).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_psi_avg10: Option<f64>,
    /// Effective CPU PSI percent judged against `cpu_psi_max_pct`
    /// (`window_cpu_psi_pct` when available, else `fabric.host_load`, else `cpu_psi_avg10`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_cpu_psi_pct: Option<f64>,
    /// Graph capture count delta over the timed window (`None` when unavailable).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_captures_delta: Option<u64>,
    /// Decode window only: the captures judged against `captures_max`, those in
    /// decode/verify cycles ([`decode_captures_delta`]); prefill captures are excluded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_captures_delta: Option<u64>,
    /// True when any configured contamination threshold was exceeded.
    #[serde(default)]
    pub dirty: bool,
    /// Structured reasons why `dirty` is true (e.g. `["cpu_psi>5.0%", "graph_captures>20"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dirty_reasons: Vec<String>,
}

/// One timed decode attempt within a window (0 = initial, 1..=N = bounded retries).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct WindowAttempt {
    pub attempt: u32,
    pub aggregate_tok_s: f64,
    pub per_request_tok_s: f64,
    pub ttft_s: f64,
    pub errors: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requests: Vec<crate::report::StreamTiming>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_counters: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throttle: Option<crate::throttle::Throttle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fabric: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mapped_tables: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_usage: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<Value>,
    pub window_health: WindowHealth,
}

/// One timed window within a `--level-repeats K` concurrency level (`window` is 1-based `1..=K`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct LevelWindow {
    pub window: u32,
    pub aggregate_tok_s: f64,
    pub per_request_tok_s: f64,
    pub ttft_s: f64,
    pub errors: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requests: Vec<crate::report::StreamTiming>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throttle: Option<crate::throttle::Throttle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fabric: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mapped_tables: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_usage: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<Value>,
    pub window_health: WindowHealth,
    #[serde(default)]
    pub contaminated: bool,
    pub selected_attempt: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attempts: Vec<WindowAttempt>,
}

/// Aggregation provenance across `K > 1` timed windows of one concurrency level.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct LevelWindowSummary {
    pub total_windows: u32,
    pub clean_windows: u32,
    pub dirty_windows: u32,
    /// 0-based indices into `Point::windows` that entered the median calculation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub used_windows: Vec<u32>,
    /// 0-based index into `Point::windows` closest to the median (source of representative provenance).
    pub selected_window: u32,
    /// Total timed attempts executed across all `K` windows of this level.
    pub total_attempts: u32,
}

/// One timed cold-prefill attempt within a window (0 = initial, 1..=N = bounded retries).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct PrefillAttempt {
    pub attempt: u32,
    pub prompt_tokens: u64,
    pub tok_s: f64,
    pub ttft_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fabric: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mapped_tables: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_usage: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<Value>,
    pub window_health: WindowHealth,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Point {
    pub c: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requests: Vec<crate::report::StreamTiming>,
    /// `levels`, `post_load` (C1 after the widest level) or `post_load_repeat` (that C1 re-sending the levels C1's prompts).
    pub phase: String,
    pub aggregate_tok_s: f64,
    pub per_request_tok_s: f64,
    pub ttft_s: f64,
    pub errors: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// SHA-256 of the timed wave's exact request texts (`text::prompts_sha256`;
    /// C1: that one request's text), fixed per [`Sweep::decode_prompts`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_sha256: Option<String>,
    /// SHA-256 of the timed wave's exact generated outputs (`text::outputs_sha256`),
    /// for like-for-like output-text verification across matched A/B arms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_counters: Option<Value>,
    /// GPU throttle report over the timed wave (`/v1/thermal`; absent without one).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal: Option<Value>,
    /// Whether this cell ran throttled, from `thermal`'s per-interval summary (`crate::throttle`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throttle: Option<crate::throttle::Throttle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fabric: Option<Value>,
    /// Mapped-table counters over the timed wave alone.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mapped_tables: Vec<Value>,
    /// Approximate phase deltas from asynchronous device snapshots.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_usage: Option<Value>,
    /// Graph capture and cache counters over the timed band alone
    /// (`common::graph_interval`; `zero_captures` is the steady-state check).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sustained: Option<crate::sustained::Window>,
    /// Host CPU PSI and graph-capture contamination classification for the selected window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_health: Option<WindowHealth>,
    /// True when every timed attempt (and every level repeat, when `K > 1`) remained dirty.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub contaminated: bool,
    /// 0-based selected attempt index for `K == 1` (or for the representative window when `K > 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_attempt: Option<u32>,
    /// All attempts (initial + retries) for `K == 1`, preserved for full auditability.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attempts: Vec<WindowAttempt>,
    /// Configured repeat count `K` when `K > 1`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level_repeats: Option<u32>,
    /// Clean/dirty window counts and median provenance when `K > 1`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level_summary: Option<LevelWindowSummary>,
    /// All `K` per-repeat windows (each with its own `attempts`) when `K > 1`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub windows: Vec<LevelWindow>,
}

/// One cold prefill at a chosen length (after one untimed warm request there).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct PrefillPoint {
    /// Requested prompt tokens.
    pub length: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<crate::report::PrefillShape>,
    pub prompt_tokens: u64,
    pub tok_s: f64,
    pub ttft_s: f64,
    /// Idle time after the ordinary warm request, outside the timed interval.
    #[serde(default)]
    pub idle_seconds: f64,
    /// GPU throttle report over the timed request (`/v1/thermal`; absent without one).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fabric: Option<Value>,
    /// Mapped-table counters over the timed request alone (`/v1/stats` before and after).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mapped_tables: Vec<Value>,
    /// Approximate phase deltas from asynchronous device snapshots.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_usage: Option<Value>,
    /// Graph capture and cache counters over the timed band alone
    /// (`common::graph_interval`; `zero_captures` is the steady-state check).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_health: Option<WindowHealth>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub contaminated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_attempt: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attempts: Vec<PrefillAttempt>,
}

/// Explicit cold C1 prose cells; omitted seeds retain the original corpus seed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct C1Options {
    pub contexts: Vec<u64>,
    #[serde(default = "c1_default_seeds")]
    pub seeds: Vec<u64>,
}

fn c1_default_seeds() -> Vec<u64> { vec![4242] }

impl C1Options {
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(!self.contexts.is_empty() && self.contexts.iter().all(|n| *n <= 213_000),
            "C1 contexts must be nonempty and within 0..=213000 reference tokens");
        anyhow::ensure!(!self.seeds.is_empty() && self.seeds.len() <= 32,
            "C1 corpus seeds must contain 1..=32 values");
        anyhow::ensure!(self.seeds.iter().collect::<std::collections::HashSet<_>>().len() == self.seeds.len(),
            "C1 corpus seeds must be distinct");
        anyhow::ensure!(self.contexts.iter().collect::<std::collections::HashSet<_>>().len() == self.contexts.len(),
            "C1 contexts must be distinct");
        Ok(())
    }
}

/// How the prefill points run beyond their lengths.
#[derive(Default)]
pub struct PrefillOptions<'a> {
    /// The timed request re-sends its warm-up's corpus behind a fresh leading
    /// nonce (no prefix-cache reuse): table rows the warm-up read are the same.
    pub repeat: bool,
    pub idle_seconds: f64,
    /// A cold purge (e.g. `nest drop-caches`), run before each point's warm-up
    /// and again before its timed request.
    pub purge: Option<&'a dyn Fn() -> Result<()>>,
}

impl PrefillOptions<'_> {
    pub fn idle_duration(&self) -> Result<std::time::Duration> {
        std::time::Duration::try_from_secs_f64(self.idle_seconds)
            .context("prefill idle seconds must be finite, nonnegative and representable")
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Sweep {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_content: Option<String>,
    /// The fixed decode prompt set (`text::DECODE_PROMPTS`) behind the decode
    /// points. Absent on earlier sweeps, whose decode prompts carried a random
    /// (or process-seeded) nonce and so differed between launches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_prompts: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prelude: Option<Value>,
    pub points: Vec<Point>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prefill: Vec<PrefillPoint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_prefill: Vec<crate::report::SkippedPrefill>,
    /// GPU throttle report per phase (`prefill`, `decode`), warm-ups included: the
    /// sustained heat each phase built up, next to the timed points' own windows.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub thermal: serde_json::Map<String, Value>,
    /// The verify-shape sweep (smoke `sweep_verify`), instead of decode points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify: Option<crate::sweep_verify::VerifySweep>,
    /// Per timed band (`prefill <length>`, `<phase> C<c>`): graph captures in
    /// it and whether it was capture-free; see [`Sweep::graph_bands`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub graph_bands: Vec<Value>,
    /// Same-server repeat (smoke `sweep_passes`): this sweep's 1-based pass.
    /// The top level of a multi-pass `sweep.json` is the final pass (the
    /// headline), so it carries the final pass number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass: Option<u32>,
    /// Every pass of a multi-pass sweep, in order, the final one included;
    /// empty for a single pass.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub passes: Vec<Sweep>,
    /// Configured window-health / retry / repeat policy, when non-default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_policy: Option<WindowPolicy>,
}

impl Sweep {
    /// One sweep from same-server passes: a single pass unchanged, otherwise
    /// the final pass (headline speed) with every pass kept under `passes`.
    /// Each pass, its graph bands and its fabric phases (`pass<k>/<phase>`)
    /// are labelled with the pass number.
    pub fn from_passes(mut passes: Vec<Sweep>) -> Option<Sweep> {
        if passes.len() <= 1 {
            return passes.pop();
        }
        for (index, sweep) in passes.iter_mut().enumerate() {
            let pass = index as u32 + 1;
            sweep.pass = Some(pass);
            for band in &mut sweep.graph_bands {
                band["pass"] = serde_json::json!(pass);
            }
            let label_phase = |phase: &mut Value| {
                if let Some(name) = phase["name"].as_str().map(|name| format!("pass{pass}/{name}")) {
                    phase["name"] = Value::String(name);
                }
            };
            for point in &mut sweep.points {
                if let Some(phase) = point.fabric.as_mut() { label_phase(phase); }
                for attempt in &mut point.attempts {
                    if let Some(phase) = attempt.fabric.as_mut() { label_phase(phase); }
                }
                for window in &mut point.windows {
                    if let Some(phase) = window.fabric.as_mut() { label_phase(phase); }
                    for attempt in &mut window.attempts {
                        if let Some(phase) = attempt.fabric.as_mut() { label_phase(phase); }
                    }
                }
            }
            for prefill in &mut sweep.prefill {
                if let Some(phase) = prefill.fabric.as_mut() { label_phase(phase); }
                for attempt in &mut prefill.attempts {
                    if let Some(phase) = attempt.fabric.as_mut() { label_phase(phase); }
                }
            }
        }
        let mut headline = passes.last().cloned().expect("two or more passes");
        headline.passes = passes;
        Some(headline)
    }

    /// The sweeps a reader should walk for per-pass evidence: every pass, or
    /// this sweep alone.
    pub fn each_pass(&self) -> Vec<&Sweep> {
        if self.passes.is_empty() { vec![self] } else { self.passes.iter().collect() }
    }

    /// Fabric phases of every pass's selected timed windows.
    pub fn fabric_phases(&self) -> Vec<crate::fabric::Phase> {
        let mut out = Vec::new();
        for sweep in self.each_pass() {
            for point in &sweep.points {
                if !point.windows.is_empty() {
                    let indices: Vec<usize> = match &point.level_summary {
                        Some(summary) if !summary.used_windows.is_empty() => summary.used_windows.iter()
                            .map(|&i| i as usize).filter(|&i| i < point.windows.len()).collect(),
                        _ => (0..point.windows.len()).collect(),
                    };
                    for idx in indices {
                        if let Some(phase) = point.windows[idx].fabric.as_ref()
                            .and_then(|v| serde_json::from_value::<crate::fabric::Phase>(v.clone()).ok()) {
                            out.push(phase);
                        }
                    }
                } else if let Some(phase) = point.fabric.as_ref()
                    .and_then(|v| serde_json::from_value::<crate::fabric::Phase>(v.clone()).ok()) {
                    out.push(phase);
                }
            }
            for prefill in &sweep.prefill {
                if let Some(phase) = prefill.fabric.as_ref()
                    .and_then(|v| serde_json::from_value::<crate::fabric::Phase>(v.clone()).ok()) {
                    out.push(phase);
                }
            }
        }
        out
    }

    /// Graph bands of every pass (labelled with `pass` when there are several).
    pub fn pass_graph_bands(&self) -> Vec<Value> {
        self.each_pass().into_iter().flat_map(|sweep| sweep.graph_bands.iter().cloned()).collect()
    }

    /// One row per timed band that has graph counters: its label, process
    /// captures, device-cache captures, misses and eager runs, and
    /// `zero_captures` (null when the counters were unavailable).
    /// Each row also names the sites that moved and the band's throttle summary
    /// (`common::graph_band`).
    pub fn graph_bands(&self) -> Vec<Value> {
        use crate::panels::common::graph_band;
        self.prefill.iter().filter_map(|p| p.graph.as_ref().map(|g| graph_band(format!("prefill {}", p.length), g, p.thermal.as_ref())))
            .chain(self.points.iter().filter_map(|p| p.graph.as_ref().map(|g| graph_band(format!("{} C{}", p.phase, p.c), g, p.thermal.as_ref()))))
            .collect()
    }

    /// Aggregate decode tok/s at `c` in `phase`.
    pub fn rate(&self, c: usize, phase: &str) -> Option<f64> {
        self.points.iter().find(|p| p.c == c && p.phase == phase).map(|p| p.aggregate_tok_s)
    }
}

/// Parses `1,16` (levels 1..=256, no repeats).
pub fn parse_levels(text: &str) -> Result<Vec<usize>, String> {
    let mut levels = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let level: usize = part.parse().map_err(|_| format!("concurrency level {part:?} is not a number"))?;
        if !(1..=256).contains(&level) {
            return Err(format!("concurrency level {level} is outside 1..=256"));
        }
        if levels.contains(&level) {
            return Err(format!("concurrency level {level} repeats"));
        }
        levels.push(level);
    }
    if levels.is_empty() {
        return Err("no concurrency levels".into());
    }
    Ok(levels)
}

/// Called once, just before the sweep's first timed request (after its first
/// untimed warm-up): `cuteafd bench smoke` opens an entry's measurement window
/// (e.g. a profiler's capture range) there.
pub type OnTimed<'a> = Option<Box<dyn FnOnce() -> Result<()> + 'a>>;

fn timed(on_timed: &mut OnTimed) -> Result<()> {
    on_timed.take().map_or(Ok(()), |open| open())
}

/// The exact request prompts of one C1 measurement, kept so a later point can re-send them.
#[derive(Debug, Clone, PartialEq)]
struct Prompts {
    warm: Vec<String>,
    timed: Vec<String>,
}

impl Prompts {
    /// Fixed tags: one distinct prompt per request of the warm-up and timed
    /// waves, the same in every launch for the same `scope` (sweep pass and
    /// phase), so a greedy decode emits the same text and drafts alike.
    fn fixed(scope: &str, c: usize) -> Prompts {
        let wave = |role: &str| (0..c).map(|i| format!("[{}] {}",
            decode_nonce(&format!("{scope}/c{c}/{role}/s{i}")), CONTENT[0].1)).collect();
        Prompts { warm: wave("warm"), timed: wave("timed") }
    }
}

/// Labels of one sweep pass's decode phase: passes on one server stay distinct.
fn scope(pass: u32, phase: &str) -> String {
    format!("sweep/p{pass}/{phase}")
}

/// Deterministic prompt scope for repeat `repeat_idx` (0-based) within `(pass, phase)`.
/// Repeat 0 uses the exact existing `sweep/p{pass}/{phase}` scope so single-repeat
/// runs retain byte-identical prompts and hashes.
fn repeat_scope(base_scope: &str, repeat_idx: u32) -> String {
    if repeat_idx == 0 { base_scope.to_string() } else { format!("{base_scope}/r{repeat_idx}") }
}

/// Whether `url` targets the local host (`127.*`, `localhost`, `::1`), so local
/// `/proc/pressure/cpu` reflects the coordinator host.
pub fn is_loopback_url(url: &str) -> bool {
    let rest = url.strip_prefix("http://").or_else(|| url.strip_prefix("https://")).unwrap_or(url);
    let authority = rest.split('/').next().unwrap_or("");
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost") || host == "::1" || host == "127.0.0.1" || host.starts_with("127.")
}

/// Read `/proc/pressure/cpu` `some` line (`total=` us and `avg10=`) relative to `root`.
pub fn read_cpu_psi_from_root(root: &std::path::Path) -> CpuPsiReading {
    let Ok(text) = std::fs::read_to_string(root.join("proc/pressure/cpu")) else {
        return CpuPsiReading::default();
    };
    CpuPsiReading {
        total_us: cuteafd_transport::traffic::psi_some_total_us(&text),
        avg10: cuteafd_transport::traffic::psi_some_avg10(&text),
    }
}

/// Compute exact window CPU PSI delta microseconds and percentage from two cumulative readings.
pub fn compute_window_cpu_psi_pct(before_us: Option<u64>, after_us: Option<u64>, wall_s: f64) -> (Option<u64>, Option<f64>) {
    let delta_us = after_us.zip(before_us).and_then(|(after, before)| after.checked_sub(before));
    let pct = delta_us
        .filter(|_| wall_s.is_finite() && wall_s > 0.0)
        .map(|delta| (delta as f64) / (wall_s * 1e6) * 100.0);
    (delta_us, pct)
}

/// Graph capture delta over one timed window (`None` when graph telemetry is absent/unavailable).
pub fn graph_captures_delta(graph: Option<&Value>) -> Option<u64> {
    let graph = graph?;
    if graph.get("available").and_then(Value::as_bool) == Some(false) {
        return None;
    }
    let process = graph.get("captures").and_then(Value::as_u64);
    let device = graph.get("devices").and_then(Value::as_array)
        .filter(|devices| !devices.is_empty())
        .and_then(|devices| devices.iter().try_fold(0u64, |sum, d| {
            sum.checked_add(d.get("totals")?.get("captures")?.as_u64()?)
        }));
    match (process, device) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    }
}

/// Captures outside prefill cycles over one timed window: every device's
/// `by_cycle` captures except `prefill`. A decode window's prefill captures (an
/// exact-row arm capturing each new prompt length) precede its first token and
/// do not slow the decode it times. Without per-device cycle counters, the
/// whole window delta ([`graph_captures_delta`]).
pub fn decode_captures_delta(graph: Option<&Value>) -> Option<u64> {
    let graph = graph?;
    if graph.get("available").and_then(Value::as_bool) == Some(false) {
        return None;
    }
    let devices = graph.get("devices").and_then(Value::as_array).filter(|devices| !devices.is_empty());
    devices.and_then(|devices| devices.iter().try_fold(0u64, |sum, device| {
        device.get("by_cycle")?.as_object()?.iter()
            .filter(|(cycle, _)| cycle.as_str() != "prefill")
            .try_fold(sum, |sum, (_, counters)| sum.checked_add(counters.get("captures").and_then(Value::as_u64).unwrap_or(0)))
    })).or_else(|| graph_captures_delta(Some(graph)))
}

/// Which graph captures a timed window is judged on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureScope {
    /// Every capture in the window (prefill windows, sustained refill).
    All,
    /// Decode/verify-cycle captures only ([`decode_captures_delta`]): closed decode waves.
    Decode,
}

fn format_psi_threshold(threshold: f64) -> String {
    if (threshold * 10.0).fract().abs() < 1e-9 {
        format!("{threshold:.1}")
    } else {
        format!("{threshold}")
    }
}

/// Classify a timed window as clean or dirty from its PSI readings, fabric host load, and graph delta.
pub fn evaluate_window_health(
    psi_before: CpuPsiReading,
    psi_after: CpuPsiReading,
    wall_s: f64,
    fabric: Option<&Value>,
    graph: Option<&Value>,
    policy: &WindowPolicy,
    scope: CaptureScope,
) -> WindowHealth {
    let (cpu_psi_total_delta_us, window_cpu_psi_pct) =
        compute_window_cpu_psi_pct(psi_before.total_us, psi_after.total_us, wall_s);
    let peak_local_avg10 = match (psi_before.avg10, psi_after.avg10) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let fabric_load = fabric.and_then(|f| f.get("host_load"));
    let fabric_avg10 = fabric_load.and_then(|l| l.get("cpu_some_avg10")).and_then(Value::as_f64);
    let fabric_window_pct = fabric_load.and_then(|l| l.get("cpu_some_window_pct")).and_then(Value::as_f64);
    let cpu_psi_avg10 = peak_local_avg10.or(fabric_avg10);
    let effective_cpu_psi_pct = window_cpu_psi_pct.or(fabric_window_pct).or(cpu_psi_avg10);
    let captures = graph_captures_delta(graph);
    let decode_captures = (scope == CaptureScope::Decode).then(|| decode_captures_delta(graph)).flatten();
    let judged = if scope == CaptureScope::Decode { decode_captures } else { captures };
    let mut dirty_reasons = Vec::new();
    if let (Some(psi), Some(max_psi)) = (effective_cpu_psi_pct, policy.cpu_psi_max_pct) {
        if psi > max_psi {
            dirty_reasons.push(format!("cpu_psi>{}%", format_psi_threshold(max_psi)));
        }
    }
    if let (Some(delta), Some(max_captures)) = (judged, policy.captures_max) {
        if delta > max_captures {
            dirty_reasons.push(format!("graph_captures>{max_captures}"));
        }
    }
    WindowHealth {
        window_cpu_psi_pct,
        cpu_psi_total_delta_us,
        window_wall_s: (wall_s.is_finite() && wall_s > 0.0).then_some(wall_s),
        cpu_psi_avg10,
        effective_cpu_psi_pct,
        graph_captures_delta: captures,
        decode_captures_delta: decode_captures,
        dirty: !dirty_reasons.is_empty(),
        dirty_reasons,
    }
}

/// True statistical median (average of middle two for even lengths; middle for odd).
pub fn statistical_median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    }
}

/// Deterministic contamination rank for selecting the least-contaminated attempt when all attempts are dirty.
fn dirty_rank(health: &WindowHealth, policy: &WindowPolicy) -> (usize, u64, u64) {
    let reason_count = health.dirty_reasons.len();
    let capture_excess = match (health.decode_captures_delta.or(health.graph_captures_delta), policy.captures_max) {
        (Some(delta), Some(max_c)) => delta.saturating_sub(max_c),
        _ => 0,
    };
    let psi_key = health.effective_cpu_psi_pct
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map_or(u64::MAX, |v| (v * 1_000_000.0).round() as u64);
    (reason_count, capture_excess, psi_key)
}

/// Choose the winning attempt index and whether the window remains contaminated.
/// Prefers the first clean attempt; if all attempts are dirty, picks the least-contaminated
/// attempt (breaking ties by latest attempt) and returns `contaminated = true`.
pub fn select_health_index<'a>(
    healths: impl Iterator<Item = &'a WindowHealth>,
    policy: &WindowPolicy,
) -> (usize, bool) {
    let items: Vec<&WindowHealth> = healths.collect();
    if let Some(clean_idx) = items.iter().position(|h| !h.dirty) {
        return (clean_idx, false);
    }
    let mut best_idx = 0usize;
    let mut best_key = (usize::MAX, u64::MAX, u64::MAX);
    for (idx, health) in items.iter().enumerate() {
        let key = dirty_rank(health, policy);
        if key <= best_key {
            best_key = key;
            best_idx = idx;
        }
    }
    (best_idx, true)
}

fn worst_throttle(windows: &[&LevelWindow], fallback: Option<crate::throttle::Throttle>) -> Option<crate::throttle::Throttle> {
    let throttled = windows.iter()
        .filter_map(|w| w.throttle.as_ref())
        .filter(|t| t.verdict == crate::throttle::Verdict::Throttled)
        .max_by(|a, b| a.fraction.total_cmp(&b.fraction));
    if let Some(t) = throttled {
        return Some(t.clone());
    }
    let unknown = windows.iter()
        .filter_map(|w| w.throttle.as_ref())
        .find(|t| t.verdict == crate::throttle::Verdict::Unknown);
    if let Some(t) = unknown {
        return Some(t.clone());
    }
    fallback
}

/// Aggregate `K` timed windows of one concurrency level into a single `Point`.
/// When clean windows exist, the median is taken over clean windows only; when all `K`
/// windows remained contaminated after retries, all `K` windows enter the median and
/// `Point::contaminated` is set to `true`. All `K` windows remain in `Point::windows` when `K > 1`.
fn aggregate_level_point(
    c: usize,
    phase: &str,
    c1: Option<(u64, u64)>,
    mut windows: Vec<LevelWindow>,
) -> Point {
    assert!(!windows.is_empty(), "aggregate_level_point requires at least one window");
    if windows.len() == 1 {
        let w = windows.remove(0);
        let selected = w.attempts.get(w.selected_attempt as usize);
        return Point {
            c,
            requests: w.requests,
            phase: phase.into(),
            aggregate_tok_s: w.aggregate_tok_s,
            per_request_tok_s: w.per_request_tok_s,
            ttft_s: w.ttft_s,
            errors: w.errors,
            context: c1.map(|x| x.0),
            seed: c1.map(|x| x.1),
            prompt_sha256: w.prompt_sha256,
            output_sha256: w.output_sha256,
            prompt_tokens: selected.and_then(|a| a.prompt_tokens),
            cached_tokens: selected.and_then(|a| a.cached_tokens),
            draft_counters: selected.and_then(|a| a.draft_counters.clone()),
            thermal: w.thermal,
            throttle: w.throttle,
            fabric: w.fabric,
            mapped_tables: w.mapped_tables,
            expert_usage: w.expert_usage,
            graph: w.graph,
            sustained: None,
            window_health: Some(w.window_health),
            contaminated: w.contaminated,
            selected_attempt: Some(w.selected_attempt),
            attempts: w.attempts,
            level_repeats: None,
            level_summary: None,
            windows: Vec::new(),
        };
    }

    let clean_indices: Vec<usize> = windows.iter().enumerate()
        .filter(|(_, w)| !w.contaminated)
        .map(|(i, _)| i)
        .collect();
    let (used_indices, contaminated) = if !clean_indices.is_empty() {
        (clean_indices, false)
    } else {
        ((0..windows.len()).collect(), true)
    };
    let used: Vec<&LevelWindow> = used_indices.iter().map(|&i| &windows[i]).collect();
    let agg_vals: Vec<f64> = used.iter().map(|w| w.aggregate_tok_s).collect();
    let per_vals: Vec<f64> = used.iter().map(|w| w.per_request_tok_s).collect();
    let ttft_vals: Vec<f64> = used.iter().map(|w| w.ttft_s).collect();
    let med_agg = statistical_median(&agg_vals);
    let med_per = statistical_median(&per_vals);
    let med_ttft = statistical_median(&ttft_vals);

    let rep_idx = *used_indices.iter().min_by(|&&a, &&b| {
        let da = (windows[a].aggregate_tok_s - med_agg).abs();
        let db = (windows[b].aggregate_tok_s - med_agg).abs();
        da.total_cmp(&db).then_with(|| {
            let pa = windows[a].window_health.effective_cpu_psi_pct.unwrap_or(f64::INFINITY);
            let pb = windows[b].window_health.effective_cpu_psi_pct.unwrap_or(f64::INFINITY);
            pa.total_cmp(&pb)
        }).then_with(|| a.cmp(&b))
    }).expect("used_indices is nonempty");

    let rep = &windows[rep_idx];
    let throttle = worst_throttle(&used, rep.throttle.clone());
    // Deterministic prompt/output digests across all K ordered windows so two matched
    // arms compare identical identities regardless of which repeat landed at the median.
    let prompt_hashes: Option<Vec<String>> = windows.iter().map(|w| w.prompt_sha256.clone()).collect();
    let prompt_sha256 = prompt_hashes.map(|h| crate::text::prompts_sha256(&h));
    let output_hashes: Option<Vec<String>> = windows.iter().map(|w| w.output_sha256.clone()).collect();
    let output_sha256 = output_hashes.map(|h| crate::text::prompts_sha256(&h));

    let total_windows = windows.len() as u32;
    let clean_windows = windows.iter().filter(|w| !w.contaminated).count() as u32;
    let dirty_windows = total_windows - clean_windows;
    let total_attempts = windows.iter().map(|w| w.attempts.len().max(1) as u32).sum();
    let summary = LevelWindowSummary {
        total_windows,
        clean_windows,
        dirty_windows,
        used_windows: used_indices.iter().map(|&i| i as u32).collect(),
        selected_window: rep_idx as u32,
        total_attempts,
    };
    let selected = rep.attempts.get(rep.selected_attempt as usize);
    Point {
        c,
        requests: rep.requests.clone(),
        phase: phase.into(),
        aggregate_tok_s: med_agg,
        per_request_tok_s: med_per,
        ttft_s: med_ttft,
        errors: used.iter().map(|w| w.errors).sum(),
        context: c1.map(|x| x.0),
        seed: c1.map(|x| x.1),
        prompt_sha256,
        output_sha256,
        prompt_tokens: selected.and_then(|a| a.prompt_tokens),
        cached_tokens: selected.and_then(|a| a.cached_tokens),
        draft_counters: selected.and_then(|a| a.draft_counters.clone()),
        thermal: rep.thermal.clone(),
        throttle,
        fabric: rep.fabric.clone(),
        mapped_tables: rep.mapped_tables.clone(),
        expert_usage: rep.expert_usage.clone(),
        graph: rep.graph.clone(),
        sustained: None,
        window_health: Some(rep.window_health.clone()),
        contaminated,
        selected_attempt: Some(rep.selected_attempt),
        attempts: Vec::new(),
        level_repeats: Some(total_windows),
        level_summary: Some(summary),
        windows,
    }
}

/// Default local `/proc/pressure/cpu` sampler (only when targeting loopback).
fn default_psi_sampler(url: &str) -> Box<dyn FnMut() -> CpuPsiReading> {
    let local = is_loopback_url(url);
    Box::new(move || {
        if local { read_cpu_psi_from_root(std::path::Path::new("/")) } else { CpuPsiReading::default() }
    })
}

/// A sweep's fixed prompts are scoped by its pass and width, so the pass must be
/// 1-based and no width may repeat (a repeat would re-send the same prompts).
fn check_scope(pass: u32, levels: &[usize]) -> Result<()> {
    if pass == 0 {
        bail!("sweep pass is 1-based, got 0");
    }
    if let Some((i, c)) = levels.iter().enumerate().find(|&(i, c)| levels[..i].contains(c)) {
        bail!("sweep concurrency level {c} repeats (position {}): each width has one fixed prompt set per pass", i + 1);
    }
    Ok(())
}

/// One sustained point at width `c`. Its throttle verdict covers the
/// steady-state window its rate is computed over (first completion to last
/// refill), mapped onto the thermal clock, not the fill and drain around it.
fn sustained_point(client: &Client, c: usize, concurrency: &crate::sustained::Options, tokens: u64,
    policy: &WindowPolicy, psi_sampler: &mut dyn FnMut() -> CpuPsiReading) -> Result<Point> {
    let thermal_mark = client.thermal_mark();
    let fabric_mark = client.fabric_mark();
    let counters = phase_counters(client);
    // The thermal clock at a local instant: the mark's `now_s` paired with the
    // instant its reply arrived (off by at most that request's latency).
    let clock = client.thermal_mark().map(|now| (now, std::time::Instant::now()));
    let psi_before = psi_sampler();
    let wall_start = std::time::Instant::now();
    let (window, origin) = crate::sustained::run_timed(client, c, concurrency, tokens)?;
    let wall_s = wall_start.elapsed().as_secs_f64();
    let psi_after = psi_sampler();
    let steady = clock.and_then(|(now, at)| {
        let zero = now + origin.checked_duration_since(at)?.as_secs_f64();
        client.thermal_between(zero + window.start_s, zero + window.end_s)
    });
    let after = phase_counters(client);
    let thermal = client.thermal_since(thermal_mark);
    let fabric = client.fabric_since(fabric_mark, &format!("sustained/c{c}"), true).map(|p| serde_json::json!(p));
    let graph = graph_interval(counters.graph.as_ref(), after.graph.as_ref());
    let window_health = evaluate_window_health(psi_before, psi_after, wall_s, fabric.as_ref(), graph.as_ref(), policy, CaptureScope::All);
    let contaminated = window_health.dirty;
    Ok(Point { c, phase: "sustained".into(), aggregate_tok_s: window.tok_s(),
        per_request_tok_s: window.per_request_tok_s(), ttft_s: window.ttft_s(),
        throttle: crate::throttle::of(steady.as_ref()), thermal, fabric,
        mapped_tables: mapped_interval(&counters.mapped_tables, &after.mapped_tables),
        expert_usage: expert_usage_interval(counters.expert_usage.as_ref(), after.expert_usage.as_ref()),
        graph, sustained: Some(window), window_health: Some(window_health), contaminated, ..Point::default() })
}

/// Measures concurrency `c` in pass `pass` using the default window policy; kept for direct tests.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn measure(client: &Client, pass: u32, c: usize, phase: &str, repeat: Option<&Prompts>, tokens: u64, on_timed: &mut OnTimed,
    c1: Option<(u64, u64)>) -> Result<(Point, Prompts)> {
    let mut sampler = default_psi_sampler(&client.base);
    measure_with_policy(client, pass, c, phase, repeat, tokens, on_timed, c1, &WindowPolicy::default(), &mut *sampler)
}

/// Measures concurrency `c` in pass `pass` under `policy` (per-window CPU PSI / graph-capture
/// dirty detection, bounded early-stop retries reusing the exact deterministic prompt set, and
/// optional `K = policy.level_repeats` per-level repeats aggregated by median).
#[allow(clippy::too_many_arguments)]
fn measure_with_policy(
    client: &Client,
    pass: u32,
    c: usize,
    phase: &str,
    repeat: Option<&Prompts>,
    tokens: u64,
    on_timed: &mut OnTimed,
    c1: Option<(u64, u64)>,
    policy: &WindowPolicy,
    psi_sampler: &mut dyn FnMut() -> CpuPsiReading,
) -> Result<(Point, Prompts)> {
    if c1.is_some() && policy.level_repeats > 1 {
        bail!(
            "level_repeats > 1 is not supported with sweep_c1 (got level_repeats={}; use level_repeats=1 or distinct C1 corpus seeds)",
            policy.level_repeats,
        );
    }
    let base_scope = scope(pass, phase);
    let prompts_r0 = c1.map(|(context, seed)| context_prompts(&base_scope, context, seed))
        .or_else(|| repeat.cloned()).unwrap_or_else(|| Prompts::fixed(&base_scope, c));
    // Every attempt (attempt 0 and every dirty retry) at every concurrency uses the
    // exact same CLI streaming `/v1/chat/completions` path (`wave` / `wave_cold`),
    // never `/v1/bench/probe`, so timings stay strictly like-for-like across attempts
    // and A/B arms. Cold attempts carry `COLD_HEADER` to bypass prefix-cache lookup
    // and retention even for concurrent C4/C8/C16 waves.
    let batch = |texts: &[String], cold: bool| -> Vec<Result<Timed>> {
        let bodies = texts.iter().map(|text| plain(client, text, tokens)).collect();
        if cold {
            wave_cold(client, bodies)
        } else {
            wave(client, bodies)
        }
    };
    // Cold/repeated measurements and EVERY dirty retry must report zero cached tokens
    // so a warm prefix-cache hit is never silently blended into a cold A/B comparison.
    let uncached = |results: Vec<Result<Timed>>, cold_required: bool, retry_attempt: Option<u32>| -> Result<Vec<Result<Timed>>> {
        if cold_required {
            if let Some(hit) = results.iter().flatten().map(|r| r.chat.timing.cached_tokens).find(|&n| n > 0) {
                if let Some(attempt) = retry_attempt {
                    bail!(
                        "C{c} {phase}: dirty retry attempt {attempt} reported {hit} cached tokens; \
                        cold retries require zero prefix-cache reuse (server must honour {} or run with PREFIX_CACHE_ENTRIES=0)",
                        crate::client::COLD_HEADER,
                    );
                }
                bail!("C{c} {phase}: a repeated request reported {hit} cached tokens; cold/repeated measurements require zero prefix-cache reuse");
            }
        }
        Ok(results)
    };
    // Prime each width once: graphs, workspaces and mapped tables.
    uncached(batch(&prompts_r0.warm, false), repeat.is_some() || c1.is_some(), None)?
        .into_iter().collect::<Result<Vec<_>>>().with_context(|| format!("C{c} warm-up"))?;
    timed(on_timed)?;

    debug_assert!(c1.is_none() || policy.level_repeats == 1);
    let repeat_count = policy.level_repeats;
    let mut windows = Vec::with_capacity(repeat_count as usize);
    for repeat_idx in 0..repeat_count {
        let timed_prompts: Vec<String> = if repeat_idx == 0 {
            prompts_r0.timed.clone()
        } else if let Some(rep) = repeat {
            rep.timed.clone()
        } else {
            Prompts::fixed(&repeat_scope(&base_scope, repeat_idx), c).timed
        };
        let prompt_sha = crate::text::prompts_sha256(&timed_prompts);
        let fabric_phase_name = if repeat_count > 1 {
            format!("{phase}/c{c}/r{}", repeat_idx + 1)
        } else {
            format!("{phase}/c{c}")
        };

        let mut attempts = Vec::new();
        for attempt in 0..=policy.dirty_retries {
            let mark = client.thermal_mark();
            let fabric_mark = client.fabric_mark();
            let counters = phase_counters(client);
            let before = c1.and_then(|_| client.decode_counters());
            // The throttle verdict's own bounds hug the timed wave: the broad `thermal`
            // window above also spans the fabric and counter queries around it.
            let timed_mark = client.thermal_mark();
            let psi_before = psi_sampler();
            let wall_start = std::time::Instant::now();
            // Retries (and repeats of `post_load_repeat`) re-send the exact same
            // deterministic prompts for `(pass, phase, c, repeat_idx)` through `wave_cold`
            // (same `/v1/chat/completions` streaming path, with `COLD_HEADER`) so attempt > 0
            // never reuses attempt 0's cached KV prefix at any concurrency. Attempt 0 stays on
            // plain `wave` (including `c1_context`, whose fresh prompts are still checked by
            // `uncached`) so keyless servers remain compatible whenever `dirty_retries == 0`
            // (and `level_repeats == 1` for `post_load_repeat`); `run_configured` fails closed
            // up front without an API key whenever a configuration can send `COLD_HEADER`.
            let cold = attempt > 0 || (repeat.is_some() && repeat_idx > 0);
            let timed_results = batch(&timed_prompts, cold);
            let wall_s = wall_start.elapsed().as_secs_f64();
            let psi_after = psi_sampler();
            let timed_thermal = client.thermal_since(timed_mark);
            let results = uncached(timed_results, cold || repeat.is_some() || c1.is_some(), (attempt > 0).then_some(attempt))?;
            let draft_counters = draft_delta(before.as_ref(), c1.and_then(|_| client.decode_counters()).as_ref());
            let after = phase_counters(client);
            let mapped_tables = mapped_interval(&counters.mapped_tables, &after.mapped_tables);
            let expert_usage = expert_usage_interval(counters.expert_usage.as_ref(), after.expert_usage.as_ref());
            let graph = graph_interval(counters.graph.as_ref(), after.graph.as_ref());
            let fabric = client.fabric_since(fabric_mark, &fabric_phase_name, true).map(|p| serde_json::json!(p));
            let thermal = client.thermal_since(mark);
            let errors = results.iter().filter(|r| r.is_err()).count();
            let ok: Vec<Timed> = results.into_iter().filter_map(Result::ok).collect();
            if ok.is_empty() {
                bail!("C{c} {phase}: every request failed");
            }
            let output_sha = if errors == 0 {
                let pairs: Vec<(&str, &str)> = ok.iter()
                    .map(|r| (r.chat.content.as_str(), r.chat.reasoning.as_str()))
                    .collect();
                Some(crate::text::outputs_sha256(&pairs))
            } else {
                None
            };
            let mut per: Vec<f64> = ok.iter().map(|r| r.chat.timing.decode_tok_s()).collect();
            let mut ttft: Vec<f64> = ok.iter().map(|r| r.chat.timing.ttft_s).collect();
            let window_health = evaluate_window_health(psi_before, psi_after, wall_s, fabric.as_ref(), graph.as_ref(), policy, CaptureScope::Decode);
            let dirty = window_health.dirty;
            if dirty && attempt < policy.dirty_retries {
                eprintln!(
                    "sweep pass {pass} {phase} C{c} w{}/{} attempt {} dirty ({}; psi={:?}, decode captures={:?}); retrying ({}/{})",
                    repeat_idx + 1, repeat_count, attempt,
                    window_health.dirty_reasons.join(", "),
                    window_health.effective_cpu_psi_pct,
                    window_health.decode_captures_delta,
                    attempt + 1, policy.dirty_retries,
                );
            }
            attempts.push(WindowAttempt {
                attempt,
                aggregate_tok_s: aggregate(&ok),
                per_request_tok_s: median(&mut per),
                ttft_s: median(&mut ttft),
                errors,
                requests: ok.iter().map(|r| r.chat.timing.clone()).collect(),
                prompt_sha256: Some(prompt_sha.clone()),
                output_sha256: output_sha,
                prompt_tokens: c1.map(|_| ok[0].chat.timing.prompt_tokens),
                cached_tokens: c1.map(|_| ok[0].chat.timing.cached_tokens),
                draft_counters,
                thermal,
                throttle: crate::throttle::of(timed_thermal.as_ref()),
                fabric,
                mapped_tables,
                expert_usage,
                graph,
                window_health,
            });
            // Stop immediately on the first clean attempt (no sleeps, no idle waits).
            if !dirty {
                break;
            }
        }

        let (selected_idx, contaminated) = select_health_index(attempts.iter().map(|a| &a.window_health), policy);
        let selected = &attempts[selected_idx];
        windows.push(LevelWindow {
            window: repeat_idx + 1,
            aggregate_tok_s: selected.aggregate_tok_s,
            per_request_tok_s: selected.per_request_tok_s,
            ttft_s: selected.ttft_s,
            errors: selected.errors,
            requests: selected.requests.clone(),
            prompt_sha256: selected.prompt_sha256.clone(),
            output_sha256: selected.output_sha256.clone(),
            thermal: selected.thermal.clone(),
            throttle: selected.throttle.clone(),
            fabric: selected.fabric.clone(),
            mapped_tables: selected.mapped_tables.clone(),
            expert_usage: selected.expert_usage.clone(),
            graph: selected.graph.clone(),
            window_health: selected.window_health.clone(),
            contaminated,
            selected_attempt: selected.attempt,
            attempts,
        });
    }

    let point = aggregate_level_point(c, phase, c1, windows);
    Ok((point, prompts_r0))
}

fn context_prompts(scope: &str, context: u64, seed: u64) -> Prompts {
    let material = if context == 0 { String::new() } else { corpus(seed, context as usize) };
    let prompt = |role: &str| format!("[{}] {}\n\n{}",
        decode_nonce(&format!("{scope}/ctx{context}/seed{seed}/{role}")), material, CONTENT[1].1);
    Prompts { warm: vec![prompt("warm")], timed: vec![prompt("timed")] }
}

fn draft_delta(before: Option<&Value>, after: Option<&Value>) -> Option<Value> {
    let delta = |key: &str| after?[key].as_u64()?.checked_sub(before?[key].as_u64()?);
    let rounds = delta("verification_rounds")?;
    let accepted = delta("accepted_drafts")?;
    let drafted = delta("drafted_tokens")?;
    let mut counters = serde_json::json!({"rounds": rounds, "accepted": accepted, "drafted": drafted,
        "accepted_per_step": (rounds > 0).then(|| accepted as f64 / rounds as f64)});
    if let Some(passes) = delta("draft_verify_passes") {
        counters["draft_verify_passes"] = serde_json::json!(passes);
        counters["acceptance_rate"] = serde_json::json!((drafted > 0).then(|| accepted as f64 / drafted as f64));
        counters["acceptance_length"] = serde_json::json!((passes > 0).then(|| 1.0 + accepted as f64 / passes as f64));
    }
    Some(counters)
}

/// Cold prefill at each length using default window policy; kept for direct tests.
#[cfg(test)]
fn prefill(client: &Client, lengths: &[u64], max_context: u64, options: &PrefillOptions, on_timed: &mut OnTimed,
    skipped: &mut Vec<crate::report::SkippedPrefill>)
    -> Result<Vec<PrefillPoint>> {
    let mut sampler = default_psi_sampler(&client.base);
    prefill_with_policy(client, lengths, max_context, options, on_timed, skipped, &WindowPolicy::default(), &mut *sampler)
}

#[allow(clippy::too_many_arguments)]
fn prefill_with_policy(
    client: &Client,
    lengths: &[u64],
    max_context: u64,
    options: &PrefillOptions,
    on_timed: &mut OnTimed,
    skipped: &mut Vec<crate::report::SkippedPrefill>,
    policy: &WindowPolicy,
    psi_sampler: &mut dyn FnMut() -> CpuPsiReading,
) -> Result<Vec<PrefillPoint>> {
    let idle = options.idle_duration()?;
    let ask = |words: usize, seed: u64| -> Result<crate::client::Chat> {
        client.chat(plain(client, &format!("[{}] Summarize in one word.\n\n{}", nonce(), corpus(seed, words)), 1), None)
    };
    let (a, b) = (ask(300, 101)?, ask(900, 101)?);
    let slope = (b.timing.prompt_tokens as f64 - a.timing.prompt_tokens as f64) / 600.0;
    let intercept = a.timing.prompt_tokens as f64 - slope * 300.0;
    let (slope, intercept) = if slope.is_finite() && slope > 0.3 { (slope, intercept) } else { (1.0, 20.0) };
    let purge = || options.purge.map_or(Ok(()), |purge| purge());
    let mut points = Vec::new();
    let unit = client.prefill_unit_rows()?;
    let tail = crate::prefill::tail_tokens(unit)?;
    let mut requested = lengths.to_vec();
    if requested.contains(&crate::prefill::CARD_TOKENS) && !requested.contains(&tail) { requested.push(tail); }
    for length in requested {
        let words = ((length as f64 - intercept) / slope).max(64.0) as usize;
        let (warm_seed, timed_seed) = prefill_seeds(length, options.repeat);
        let diagnostic = length == tail && !lengths.contains(&length);
        let sized = crate::prefill::prompts(client, (warm_seed, timed_seed), words, length,
            max_context, "Summarize in one word.", diagnostic);
        let (warm_text, timed_text) = match sized {
            Ok(prompts) => prompts,
            Err(error) if diagnostic => {
                skipped.push(crate::report::SkippedPrefill { requested_tokens: length,
                    label: "8K w/tail".into(), reason: format!("{error:#}"), });
                continue;
            }
            Err(error) => return Err(error),
        };
        purge().with_context(|| format!("{length}-token prefill purge before warm-up"))?;
        let warm = client.chat(plain(client, &warm_text.text, 1), None)
            .with_context(|| format!("{length}-token prefill warm-up"))?;
        crate::prefill::validate(warm_text.tokens, warm.timing.prompt_tokens)?;
        if !idle.is_zero() { std::thread::sleep(idle); }
        timed(on_timed)?;
        let prompt_sha = crate::text::prompt_sha256(&timed_text.text);
        let mut attempts = Vec::new();
        for attempt in 0..=policy.dirty_retries {
            purge().with_context(|| format!("{length}-token prefill purge before the timed request"))?;
            let mark = client.thermal_mark();
            let fabric_mark = client.fabric_mark();
            let counters = phase_counters(client);
            let psi_before = psi_sampler();
            let wall_start = std::time::Instant::now();
            // Retries re-send the exact same cold prompt without advancing the nonce sequence.
            let chat = client.chat(plain(client, &timed_text.text, 1),
                Some(cuteafd_api::openai::probe::ProbeSpec { cold: true, ..Default::default() }))
                .with_context(|| format!("{length}-token prefill"))?;
            let wall_s = wall_start.elapsed().as_secs_f64();
            let psi_after = psi_sampler();
            let after = phase_counters(client);
            let mapped_tables = mapped_interval(&counters.mapped_tables, &after.mapped_tables);
            let expert_usage = expert_usage_interval(counters.expert_usage.as_ref(), after.expert_usage.as_ref());
            let graph = graph_interval(counters.graph.as_ref(), after.graph.as_ref());
            let thermal = client.thermal_since(mark);
            let fabric = client.fabric_since(fabric_mark, &format!("prefill/{length}"), true).map(|p| serde_json::json!(p));
            let t = chat.timing;
            anyhow::ensure!(t.cached_tokens == 0, "{length}-token cold prefill reused {} cached tokens", t.cached_tokens);
            crate::prefill::validate(timed_text.tokens, t.prompt_tokens)?;
            let window_health = evaluate_window_health(psi_before, psi_after, wall_s, fabric.as_ref(), graph.as_ref(), policy, CaptureScope::All);
            let dirty = window_health.dirty;
            if dirty && attempt < policy.dirty_retries {
                eprintln!(
                    "sweep prefill {length} attempt {attempt} dirty ({}; psi={:?}, captures={:?}); retrying ({}/{})",
                    window_health.dirty_reasons.join(", "),
                    window_health.effective_cpu_psi_pct,
                    window_health.graph_captures_delta,
                    attempt + 1, policy.dirty_retries,
                );
            }
            attempts.push(PrefillAttempt {
                attempt,
                prompt_tokens: t.prompt_tokens,
                tok_s: t.prefill_tok_s(),
                ttft_s: t.ttft_s,
                prompt_sha256: Some(prompt_sha.clone()),
                thermal,
                fabric,
                mapped_tables,
                expert_usage,
                graph,
                window_health,
            });
            if !dirty {
                break;
            }
        }
        let (selected_idx, contaminated) = select_health_index(attempts.iter().map(|a| &a.window_health), policy);
        let selected = &attempts[selected_idx];
        points.push(PrefillPoint {
            length,
            label: (length == tail).then(|| "8K w/tail".into()),
            shape: Some(crate::prefill::shape(selected.prompt_tokens, unit)),
            prompt_tokens: selected.prompt_tokens,
            tok_s: selected.tok_s,
            ttft_s: selected.ttft_s,
            idle_seconds: options.idle_seconds,
            thermal: selected.thermal.clone(),
            fabric: selected.fabric.clone(),
            mapped_tables: selected.mapped_tables.clone(),
            expert_usage: selected.expert_usage.clone(),
            graph: selected.graph.clone(),
            prompt_sha256: selected.prompt_sha256.clone(),
            window_health: Some(selected.window_health.clone()),
            contaminated,
            selected_attempt: Some(selected.attempt),
            attempts,
        });
    }
    Ok(points)
}

/// Corpus seeds of one length's warm-up and timed request: the same text when
/// `repeat` (only the leading nonce differs), different texts otherwise.
fn prefill_seeds(length: u64, repeat: bool) -> (u64, u64) {
    (200 + length, if repeat { 200 + length } else { 300 + length })
}

/// Parses `8192,32768` (prompt lengths 256..=1M tokens).
pub fn parse_lengths(text: &str) -> Result<Vec<u64>, String> {
    let lengths: Vec<u64> = text.split(',').map(str::trim).filter(|p| !p.is_empty())
        .map(|p| p.parse::<u64>().map_err(|_| format!("prefill length {p:?} is not a number")))
        .collect::<Result<_, _>>()?;
    if lengths.is_empty() || lengths.iter().any(|l| !(256..=1 << 20).contains(l)) {
        return Err("prefill lengths must be 256..=1048576 tokens".into());
    }
    Ok(lengths)
}

/// Runs the sweep against `url`; `api_key` is the server's bearer key. `pass`
/// (1-based) scopes the fixed decode prompts: the same pass sends the same
/// prompts in every launch, so each sweep against one running server needs its
/// own pass or it re-sends (and may reuse the cached prefix of) an earlier one's.
pub fn run(url: &str, api_key: Option<&str>, pass: u32, levels: &[usize], post_load_c1: bool, post_load_repeat: bool,
    prefill_lengths: &[u64]) -> Result<Sweep> {
    run_windowed(url, api_key, pass, levels, post_load_c1, post_load_repeat, prefill_lengths, &PrefillOptions::default(), false,
        TOKENS, None)
}

/// [`run`], calling `on_timed` once just before the first timed request. `tokens`
/// is each decode request's output length ([`TOKENS`] by default, [`OMIT_TOKENS`]
/// to omit the budget entirely; longer runs give a profiled wave more decode
/// steps at every width).
#[allow(clippy::too_many_arguments)]
pub fn run_windowed(url: &str, api_key: Option<&str>, pass: u32, levels: &[usize], post_load_c1: bool,
    post_load_repeat: bool, prefill_lengths: &[u64], prefill_options: &PrefillOptions, fabric: bool, tokens: u64,
    on_timed: OnTimed) -> Result<Sweep> {
    run_configured(url, api_key, pass, levels, post_load_c1, post_load_repeat, prefill_lengths,
        prefill_options, fabric, tokens, on_timed, None, &Default::default(), &WindowPolicy::default())
}

/// Ordinary sweep plus separate sustained points, configured like the server panel.
/// `pass` is this sweep's 1-based same-server pass: it scopes the fixed decode prompts.
#[allow(clippy::too_many_arguments)]
pub fn run_concurrency_windowed(url: &str, api_key: Option<&str>, pass: u32, levels: &[usize], post_load_c1: bool,
    post_load_repeat: bool, prefill_lengths: &[u64], prefill_options: &PrefillOptions, fabric: bool, tokens: u64,
    on_timed: OnTimed, options: &crate::sustained::Options) -> Result<Sweep> {
    run_concurrency_windowed_with_policy(url, api_key, pass, levels, post_load_c1, post_load_repeat, prefill_lengths,
        prefill_options, fabric, tokens, on_timed, options, &WindowPolicy::default())
}

/// [`run_concurrency_windowed`] with an explicit [`WindowPolicy`] (PSI/capture dirty thresholds,
/// bounded retries, and per-level repeats).
#[allow(clippy::too_many_arguments)]
pub fn run_concurrency_windowed_with_policy(url: &str, api_key: Option<&str>, pass: u32, levels: &[usize], post_load_c1: bool,
    post_load_repeat: bool, prefill_lengths: &[u64], prefill_options: &PrefillOptions, fabric: bool, tokens: u64,
    on_timed: OnTimed, options: &crate::sustained::Options, policy: &WindowPolicy) -> Result<Sweep> {
    run_configured(url, api_key, pass, levels, post_load_c1, post_load_repeat, prefill_lengths,
        prefill_options, fabric, tokens, on_timed, None, options, policy)
}

#[allow(clippy::too_many_arguments)]
pub fn run_verify_windowed(url: &str, api_key: Option<&str>, options: &crate::sweep_verify::VerifyOptions,
    fabric: bool, on_timed: OnTimed) -> Result<Sweep> {
    options.validate()?;
    let key = api_key.map(cuteafd_api::openai::auth::ApiKey::new).transpose().map_err(anyhow::Error::msg)?;
    let mut client = Client::new(url, None, Arc::new(AtomicBool::new(false))).with_api_key(key).with_fabric(fabric);
    client.discover().context("verify sweep: /v1/models")?;
    let prelude = client.warm_prelude(TOKENS)?;
    let verify = crate::sweep_verify::run(&client, options, on_timed)?;
    let mut sweep = Sweep { prelude: Some(prelude), ..Sweep::default() };
    if let Some(window) = verify.thermal.clone() {
        eprintln!("sweep verify GPU throttle: {}", cuteafd_core::thermal::describe(&window));
        sweep.thermal.insert("verify".into(), window);
    }
    sweep.verify = Some(verify);
    Ok(sweep)
}

/// `pass` is this sweep's 1-based same-server pass: it scopes the fixed decode prompts.
#[allow(clippy::too_many_arguments)]
pub fn run_c1_windowed(url: &str, api_key: Option<&str>, pass: u32, options: &C1Options,
    fabric: bool, tokens: u64, on_timed: OnTimed) -> Result<Sweep> {
    run_c1_windowed_with_policy(url, api_key, pass, options, fabric, tokens, on_timed, &WindowPolicy::default())
}

#[allow(clippy::too_many_arguments)]
pub fn run_c1_windowed_with_policy(url: &str, api_key: Option<&str>, pass: u32, options: &C1Options,
    fabric: bool, tokens: u64, on_timed: OnTimed, policy: &WindowPolicy) -> Result<Sweep> {
    options.validate()?;
    run_configured(url, api_key, pass, &[1], false, false, &[], &PrefillOptions::default(),
        fabric, tokens, on_timed, Some(options), &Default::default(), policy)
}

/// A level wider than the server's admitted concurrency is not a C-wide decode
/// wave: the requests past the limit wait in the HTTP admission queue, and fail
/// with 429 once its wait budget expires before a slot frees. Refuse such a
/// level before any traffic, naming the launch setting that admits it. A server
/// that reports no concurrency setting is not checked.
fn check_admitted_levels(levels: &[usize], settings: &[crate::report::Setting]) -> Result<()> {
    let admitted = settings.iter().find(|s| s.name == "concurrency" || s.name == "max-sequences")
        .and_then(|s| s.value.as_deref()?.parse::<usize>().ok());
    let (Some(admitted), Some(&widest)) = (admitted, levels.iter().max()) else { return Ok(()) };
    if widest > admitted {
        bail!("sweep level C{widest} exceeds the server's admitted concurrency {admitted}: \
            the extra requests would queue for HTTP admission instead of decoding as one C{widest} wave; \
            launch with CONCURRENCY >= {widest} or drop the level");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_configured(url: &str, api_key: Option<&str>, pass: u32, levels: &[usize], post_load_c1: bool,
    post_load_repeat: bool, prefill_lengths: &[u64], prefill_options: &PrefillOptions, fabric: bool, tokens: u64,
    mut on_timed: OnTimed, c1: Option<&C1Options>, concurrency: &crate::sustained::Options, policy: &WindowPolicy) -> Result<Sweep> {
    if tokens > MAX_TOKENS {
        bail!("sweep tokens must be {OMIT_TOKENS} (omit max_tokens) or 1..={MAX_TOKENS}, got {tokens}");
    }
    policy.validate()?;
    prefill_options.idle_duration()?;
    check_scope(pass, levels)?;
    if post_load_repeat && !(post_load_c1 && levels.contains(&1)) {
        bail!("post_load_repeat needs post_load_c1 and a levels list that includes 1 (it replays the levels C1)");
    }
    if c1.is_some() && policy.level_repeats > 1 {
        bail!(
            "level_repeats > 1 is not supported with sweep_c1 (got level_repeats={}; use level_repeats=1 or distinct C1 corpus seeds)",
            policy.level_repeats,
        );
    }
    if levels.is_empty() && policy.level_repeats > 1 {
        bail!("level_repeats > 1 requires non-empty levels (got level_repeats={})", policy.level_repeats);
    }
    if api_key.is_none() {
        if let Some(reason) = policy.cold_auth_reason(post_load_repeat) {
            bail!(
                "sweep configuration ({reason}) can send {}: 1, which the server only honours on authorised requests; \
                pass --api-key (or set API_KEY_FILE / CUTEAFD_API_KEY) against a server configured with an API key, \
                or use dirty_retries=0 (and level_repeats=1 for post_load_repeat) on a keyless server",
                crate::client::COLD_HEADER,
            );
        }
    }
    let key = api_key.map(cuteafd_api::openai::auth::ApiKey::new).transpose().map_err(anyhow::Error::msg)?;
    let mut client = Client::new(url, None, Arc::new(AtomicBool::new(false))).with_api_key(key).with_fabric(fabric);
    let _subscription = client.fabric_subscription();
    let record = client.discover().context("sweep: /v1/models")?;
    check_admitted_levels(levels, &client.server_settings()?)?;
    let prelude = client.warm_prelude(if tokens == 0 { TOKENS } else { tokens })?;
    let mut psi_sampler = default_psi_sampler(url);
    let mut sweep = Sweep { prompt_content: Some(crate::text::PROMPT_CONTENT.into()),
        decode_prompts: Some(crate::text::DECODE_PROMPTS.into()), prelude: Some(prelude),
        window_policy: (*policy != WindowPolicy::default()).then(|| policy.clone()), ..Sweep::default() };
    if !prefill_lengths.is_empty() {
        let max_context = record["max_context_tokens"].as_u64().unwrap_or(8192);
        let mark = client.thermal_mark();
        sweep.prefill = prefill_with_policy(&client, prefill_lengths, max_context, prefill_options,
            &mut on_timed, &mut sweep.skipped_prefill, policy, &mut *psi_sampler)?;
        if let Some(window) = client.thermal_since(mark) { sweep.thermal.insert("prefill".into(), window); }
    }
    let mark = client.thermal_mark();
    let mut c1_prompts = None;
    if let Some(options) = c1 {
        for &context in &options.contexts {
            for &seed in &options.seeds {
                sweep.points.push(measure_with_policy(&client, pass, 1, "c1_context", None, tokens, &mut on_timed,
                    Some((context, seed)), policy, &mut *psi_sampler)?.0);
            }
        }
    }
    for &c in levels.iter().filter(|_| c1.is_none()) {
        let (point, prompts) = measure_with_policy(&client, pass, c, "levels", None, tokens, &mut on_timed,
            None, policy, &mut *psi_sampler)?;
        if c == 1 && post_load_repeat { c1_prompts = Some(prompts); }
        sweep.points.push(point);
    }
    if post_load_c1 {
        let (phase, repeat) = if post_load_repeat { ("post_load_repeat", c1_prompts.as_ref()) } else { ("post_load", None) };
        sweep.points.push(measure_with_policy(&client, pass, 1, phase, repeat, tokens, &mut on_timed,
            None, policy, &mut *psi_sampler)?.0);
    }
    // Preserve the closed points' nonce sequence and post-load state by running
    // all sustained points afterward, not between existing measurements.
    if concurrency.sustained {
        for &c in levels.iter().filter(|_| c1.is_none()) {
            client.check()?;
            sweep.points.push(sustained_point(&client, c, concurrency, tokens, policy, &mut *psi_sampler)?);
        }
    }
    // A configured sustained sweep that measured no sustained point must fail
    // loudly, not pass on its closed points alone.
    if concurrency.sustained && !sweep.points.iter().any(|point| point.phase == "sustained") {
        bail!("sustained concurrency was requested but the external sweep produced no sustained point \
            (sustained needs a non-empty `levels` list and no sweep_c1)");
    }
    if !levels.is_empty() || post_load_c1 {
        if let Some(window) = client.thermal_since(mark) { sweep.thermal.insert("decode".into(), window); }
    }
    for (phase, window) in &sweep.thermal {
        eprintln!("sweep {phase} GPU throttle: {}", cuteafd_core::thermal::describe(window));
    }
    sweep.graph_bands = sweep.graph_bands();
    for band in &sweep.graph_bands {
        eprintln!("sweep {} graph captures: {} process, {} device cache, {} misses, {} eager runs (zero_captures={})",
            band["band"].as_str().unwrap_or(""), band["captures"], band["device_captures"], band["misses"],
            band["eager_runs"], band["zero_captures"]);
    }
    Ok(sweep)
}

#[cfg(test)]
mod tests {
    #[test]
    fn levels_above_the_admitted_concurrency_are_refused_before_traffic() {
        use crate::report::Setting;
        let setting = |name: &str, value: &str| Setting { name: name.into(), value: Some(value.into()),
            source: "resolved".into(), ..Setting::default() };
        // The Ergo #320 card: C40 against the default 16 slots.
        let error = super::check_admitted_levels(&[1, 5, 8, 16, 40], &[setting("max-sequences", "16")])
            .unwrap_err().to_string();
        assert!(error.contains("C40") && error.contains("admitted concurrency 16") && error.contains("CONCURRENCY >= 40"), "{error}");
        assert!(super::check_admitted_levels(&[1, 5, 8, 16, 40], &[setting("max-sequences", "40")]).is_ok());
        assert!(super::check_admitted_levels(&[1, 16], &[setting("concurrency", "16")]).is_ok());
        assert!(super::check_admitted_levels(&[1, 16], &[setting("concurrency", "8")]).is_err());
        // No reported concurrency (fixture or older server), or no levels: unchecked.
        assert!(super::check_admitted_levels(&[1, 64], &[setting("prefill-units", "2752")]).is_ok());
        assert!(super::check_admitted_levels(&[1, 64], &[]).is_ok());
        assert!(super::check_admitted_levels(&[], &[setting("max-sequences", "16")]).is_ok());
    }

    use super::*;

    #[test]
    fn c1_corpus_seeds_default_and_explicit_prompts() {
        let default: C1Options = serde_json::from_value(serde_json::json!({"contexts": [0, 42000]})).unwrap();
        assert_eq!(default.seeds, [4242]);
        default.validate().unwrap();
        let explicit: C1Options = serde_json::from_value(serde_json::json!({"contexts": [256, 42000], "seeds": [4244, 4247, 4250, 4253]})).unwrap();
        explicit.validate().unwrap();
        let prompts: Vec<_> = explicit.seeds.iter().map(|&seed| context_prompts("sweep/p1/c1_context", 42000, seed)).collect();
        for (i, prompt) in prompts.iter().enumerate() {
            assert!(prompt.timed[0].contains(&corpus(explicit.seeds[i], 42000)));
            assert!(prompt.timed[0].ends_with(CONTENT[1].1));
            assert_ne!(prompt.warm, prompt.timed);
            for (j, other) in prompts.iter().enumerate().skip(i + 1) {
                assert_ne!(corpus(explicit.seeds[i], 42000), corpus(explicit.seeds[j], 42000));
                assert_ne!(prompt.timed, other.timed);
            }
        }
        for seeds in [vec![], vec![1, 1], (0..33).collect()] {
            assert!(C1Options { contexts: vec![42000], seeds }.validate().is_err());
        }
        let counters = draft_delta(Some(&serde_json::json!({"verification_rounds": 10, "accepted_drafts": 4, "drafted_tokens": 20})),
            Some(&serde_json::json!({"verification_rounds": 14, "accepted_drafts": 7, "drafted_tokens": 40}))).unwrap();
        assert_eq!(counters["accepted_per_step"], 0.75);
        let point = Point { seed: Some(4244), prompt_sha256: Some("hash".into()), draft_counters: Some(counters), ..Point::default() };
        let exported = serde_json::to_value(point).unwrap();
        assert_eq!(exported["seed"], 4244);
        assert_eq!(exported["prompt_sha256"], "hash");
        assert_eq!(exported["draft_counters"]["accepted_per_step"], 0.75);
    }

    #[test]
    fn draft_length_uses_sequence_passes_and_bonus_not_batch_rounds() {
        let before = serde_json::json!({"verification_rounds":10,"drafted_tokens":20,
            "accepted_drafts":4,"draft_verify_passes":5});
        let after = serde_json::json!({"verification_rounds":12,"drafted_tokens":40,
            "accepted_drafts":16,"draft_verify_passes":9});
        let delta = draft_delta(Some(&before), Some(&after)).unwrap();
        assert_eq!(delta["acceptance_length"], 4.0);
        assert_eq!(delta["acceptance_rate"], 0.6);
        assert_eq!(delta["accepted_per_step"], 6.0);
        assert!(draft_delta(Some(&before), Some(&before)).unwrap()["acceptance_length"].is_null());
    }

    #[test]
    fn levels_parse_in_order_and_refuse_nonsense() {
        assert_eq!(parse_levels("1,16").unwrap(), vec![1, 16]);
        assert_eq!(parse_levels(" 16 , 8,1").unwrap(), vec![16, 8, 1]);
        for bad in ["", "0", "1,1", "x", "300"] {
            assert!(parse_levels(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn prefill_lengths_parse_and_bound() {
        assert_eq!(parse_lengths("8192,32768").unwrap(), vec![8192, 32768]);
        for bad in ["", "100", "x", "2000000"] {
            assert!(parse_lengths(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn repeat_reuses_prompts_and_wide_levels_stay_fresh() {
        let c1 = Prompts::fixed(&scope(1, "levels"), 1);
        assert_ne!(c1.warm, c1.timed);
        // The repeat takes the stored prompts verbatim.
        let again = Some(&c1).cloned().unwrap();
        assert_eq!(again, c1);
        assert_eq!(again.warm[0].as_bytes(), c1.warm[0].as_bytes());
        assert_eq!(again.timed[0].as_bytes(), c1.timed[0].as_bytes());
        // Wider levels draw distinct tags per request and per wave.
        let wide = Prompts::fixed(&scope(1, "levels"), 16);
        let all: std::collections::HashSet<&String> = wide.warm.iter().chain(&wide.timed).collect();
        assert_eq!(all.len(), 32);
        assert!(c1.warm.iter().chain(&c1.timed).all(|p| !all.contains(p)));
    }

    #[test]
    fn sweep_c1_prompts_are_launch_stable_and_distinct_within_one_server() {
        // The same pass and phase in two launches: the same texts, so the same
        // greedy output and draft acceptance, whatever CUTEAFD_BENCH_NONCE_SEED says.
        let first = Prompts::fixed(&scope(1, "levels"), 1);
        let _ = nonce();
        assert_eq!(Prompts::fixed(&scope(1, "levels"), 1), first);
        let tag = crate::text::decode_nonce("sweep/p1/levels/c1/timed/s0");
        assert_eq!(first.timed, vec![format!("[{tag}] {}", CONTENT[0].1)]);
        // Every phase, pass and C1 context cell of one server gets its own tags.
        let mut seen = std::collections::HashSet::new();
        for pass in 1..=3 {
            for prompts in [Prompts::fixed(&scope(pass, "levels"), 1), Prompts::fixed(&scope(pass, "levels"), 8),
                Prompts::fixed(&scope(pass, "post_load"), 1), context_prompts(&scope(pass, "c1_context"), 0, 4242),
                context_prompts(&scope(pass, "c1_context"), 42000, 4242), context_prompts(&scope(pass, "c1_context"), 42000, 4244)] {
                for text in prompts.warm.iter().chain(&prompts.timed) {
                    assert!(seen.insert(text[..text.find(']').unwrap()].to_string()), "{text}");
                }
            }
        }
        // None collides with the basic card's own fixed prompts on the same server.
        for (content, prompt) in crate::baseline::CONTENT {
            let card = crate::baseline::card_decode_text(0, content, prompt);
            assert!(!seen.contains(&card[..card.find(']').unwrap()]));
        }
        let point = Point { prompt_sha256: Some(crate::text::prompts_sha256(&first.timed)), ..Point::default() };
        assert_eq!(point.prompt_sha256.as_deref(), Some(crate::text::prompt_sha256(&first.timed[0]).as_str()));
        let sweep = Sweep { decode_prompts: Some(crate::text::DECODE_PROMPTS.into()), ..Sweep::default() };
        assert_eq!(serde_json::to_value(&sweep).unwrap()["decode_prompts"], crate::text::DECODE_PROMPTS);
    }

    #[test]
    fn direct_sweeps_refuse_repeated_widths_and_pass_zero_before_any_request() {
        // An unreachable server: each refusal must come before discovery.
        for (pass, levels) in [(1u32, &[1usize, 8, 1][..]), (1, &[8, 8][..]), (0, &[1][..])] {
            let err = run("http://127.0.0.1:1", None, pass, levels, false, false, &[]).unwrap_err().to_string();
            assert!(err.contains("repeats") || err.contains("1-based"), "{err}");
        }
        check_scope(1, &[1, 8, 16]).unwrap();
        // Two direct sweeps on one server, passes 1 and 2: no prompt in common.
        let (one, two) = (Prompts::fixed(&scope(1, "levels"), 1), Prompts::fixed(&scope(2, "levels"), 1));
        assert!(one.warm.iter().chain(&one.timed).all(|p| !two.warm.contains(p) && !two.timed.contains(p)));
    }

    #[test]
    fn a_points_throttle_window_hugs_its_timed_wave() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::sync::atomic::Ordering;
        use std::sync::Mutex;
        use serde_json::json;
        // A fake server logging every request: each thermal mark answers the next
        // `now_s` (1, 2, ...), and a window reports its own `from` as `covered_s`,
        // so the point's throttle record names the mark it was taken from.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let log = Arc::new(Mutex::new(Vec::<String>::new()));
        let (stop, seen) = (done.clone(), log.clone());
        let server = std::thread::spawn(move || {
            let mut marks = 0.0;
            while !stop.load(Ordering::Relaxed) {
                let (mut socket, _) = match listener.accept() {
                    Ok(connection) => connection,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(1)); continue;
                    }
                    Err(e) => panic!("{e}"),
                };
                socket.set_nonblocking(false).unwrap();
                socket.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
                let mut reader = BufReader::new(&mut socket);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let path = line.split_whitespace().nth(1).unwrap().to_string();
                let mut length = 0;
                loop {
                    line.clear(); reader.read_line(&mut line).unwrap();
                    if line == "\r\n" { break; }
                    if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse::<usize>().unwrap();
                    }
                }
                let mut bytes = vec![0; length]; reader.read_exact(&mut bytes).unwrap();
                seen.lock().unwrap().push(path.clone());
                let (status, kind, reply) = match path.as_str() {
                    "/v1/chat/completions" => {
                        let event = json!({"choices":[{"delta":{"content":"OK"}, "finish_reason":"stop"}],
                            "usage":{"prompt_tokens":20, "completion_tokens":1}});
                        ("200 OK", "text/event-stream", format!("data: {event}\n\ndata: [DONE]\n\n"))
                    }
                    "/v1/thermal" => {
                        marks += 1.0;
                        ("200 OK", "application/json", json!({"available": true, "now_s": marks}).to_string())
                    }
                    p if p.starts_with("/v1/thermal?from=") => {
                        let from: f64 = p["/v1/thermal?from=".len()..].parse().unwrap();
                        let interval = json!({"covered_s": from, "reason_covered_s": from, "throttle_s": {"any": 0.0}});
                        ("200 OK", "application/json", json!({"window": {"gpus": [{"index": 0, "interval": interval}]}}).to_string())
                    }
                    "/v1/stats" => ("200 OK", "application/json", "{}".into()),
                    _ => ("404 Not Found", "application/json", "{}".into()),
                };
                write!(socket, "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()).unwrap();
            }
        });
        let client = Client::new(&format!("http://{address}"), None, Default::default());
        let mut hook: OnTimed = None;
        let (point, _) = measure(&client, 1, 1, "levels", None, 8, &mut hook, None).unwrap();
        done.store(true, Ordering::Relaxed);
        server.join().unwrap();
        let log = log.lock().unwrap().clone();
        // The throttle record came from the mark answered right before the timed
        // chat; its window was read right after it, with nothing in between.
        let mark = point.throttle.as_ref().expect("throttle record").covered_s;
        let opened = log.iter().enumerate().filter(|(_, p)| *p == "/v1/thermal").nth(mark as usize - 1).unwrap().0;
        let closed = log.iter().position(|p| *p == format!("/v1/thermal?from={mark}")).unwrap();
        assert_eq!(&log[opened + 1..closed], ["/v1/chat/completions"], "{log:?}");
        // The broad window (the point's `thermal`) still spans the queries around it.
        assert_eq!(mark, 2.0, "{log:?}");
        assert_eq!(log.iter().filter(|p| p.starts_with("/v1/thermal?from=")).count(), 2, "{log:?}");
    }

    #[test]
    fn a_sustained_points_throttle_window_is_its_steady_state_window() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::sync::atomic::Ordering;
        use std::sync::Mutex;
        use std::time::{Duration, Instant};
        use serde_json::json;
        // A fake server on its own thermal clock (seconds since it started): each
        // chat takes 100 ms, and it notes when each chat arrived and was answered.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let chats = Arc::new(Mutex::new(Vec::<(f64, f64)>::new()));
        let windows = Arc::new(Mutex::new(Vec::<(f64, Option<f64>)>::new()));
        let marks = Arc::new(Mutex::new(Vec::<f64>::new()));
        let queried = Arc::new(Mutex::new(Vec::<f64>::new()));
        let (stop, seen_chats, seen_windows) = (done.clone(), chats.clone(), windows.clone());
        let (seen_marks, seen_queries) = (marks.clone(), queried.clone());
        let server = std::thread::spawn(move || {
            let zero = Instant::now();
            while !stop.load(Ordering::Relaxed) {
                let (mut socket, _) = match listener.accept() {
                    Ok(connection) => connection,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(1)); continue;
                    }
                    Err(e) => panic!("{e}"),
                };
                socket.set_nonblocking(false).unwrap();
                socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut reader = BufReader::new(&mut socket);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let path = line.split_whitespace().nth(1).unwrap().to_string();
                let mut length = 0;
                loop {
                    line.clear(); reader.read_line(&mut line).unwrap();
                    if line == "\r\n" { break; }
                    if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse::<usize>().unwrap();
                    }
                }
                let mut bytes = vec![0; length]; reader.read_exact(&mut bytes).unwrap();
                let now = || zero.elapsed().as_secs_f64();
                let (status, kind, reply) = match path.as_str() {
                    "/v1/chat/completions" => {
                        let arrived = now();
                        std::thread::sleep(Duration::from_millis(100));
                        seen_chats.lock().unwrap().push((arrived, now()));
                        let event = json!({"choices":[{"delta":{"content":"OK"}, "finish_reason":"stop"}],
                            "usage":{"prompt_tokens":20, "completion_tokens":4}});
                        ("200 OK", "text/event-stream", format!("data: {event}\n\ndata: [DONE]\n\n"))
                    }
                    "/v1/thermal" => {
                        let at = now();
                        seen_marks.lock().unwrap().push(at);
                        ("200 OK", "application/json", json!({"available": true, "now_s": at}).to_string())
                    }
                    p if p.starts_with("/v1/thermal?from=") => {
                        seen_queries.lock().unwrap().push(now());
                        let query = &p["/v1/thermal?from=".len()..];
                        let (from, to) = match query.split_once("&to=") {
                            Some((from, to)) => (from.parse::<f64>().unwrap(), Some(to.parse::<f64>().unwrap())),
                            None => (query.parse::<f64>().unwrap(), None),
                        };
                        seen_windows.lock().unwrap().push((from, to));
                        let seconds = to.unwrap_or_else(now) - from;
                        let interval = json!({"covered_s": seconds, "reason_covered_s": seconds, "throttle_s": {"any": 0.0}});
                        ("200 OK", "application/json",
                         json!({"window": {"seconds": seconds, "gpus": [{"index": 0, "interval": interval}]}}).to_string())
                    }
                    "/v1/stats" => ("200 OK", "application/json", "{}".into()),
                    _ => ("404 Not Found", "application/json", "{}".into()),
                };
                write!(socket, "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()).unwrap();
            }
        });
        let client = Client::new(&format!("http://{address}"), None, Default::default());
        // One worker over a pool of four: fill is request 0 until it completes,
        // steady state runs to request 3's send, drain is request 3 itself.
        let options = crate::sustained::Options { sustained: true, multiplier: 4 };
        let mut psi = || CpuPsiReading::default();
        let point = sustained_point(&client, 1, &options, 8, &WindowPolicy::default(), &mut psi).unwrap();
        done.store(true, Ordering::Relaxed);
        server.join().unwrap();
        let chats = chats.lock().unwrap().clone();
        let windows = windows.lock().unwrap().clone();
        assert_eq!(chats.len(), 4);
        let steady: Vec<_> = windows.iter().filter_map(|&(from, to)| Some((from, to?))).collect();
        assert_eq!(steady.len(), 1, "{windows:?}");
        let (from, to) = steady[0];
        // The client maps its own timeline onto the server's thermal clock from a
        // mark taken just before the run, so the bounds' absolute values drift
        // with scheduling delay under load. Assert only what holds whatever the
        // delay: the mark never lands after the run's start, so each bound is at
        // or before its true position, and every bound is separated from the
        // fill and drain by the server's own 100 ms per request.
        let window = point.sustained.as_ref().unwrap();
        let mark = *marks.lock().unwrap().last().unwrap();
        let query = queried.lock().unwrap()[0];
        // Fill: the window opens after request 0 completed (>= 100 ms in).
        assert!(window.start_s >= 0.1, "{window:?}");
        assert!(from >= mark + window.start_s - 1e-9, "from {from} mark {mark} {window:?}");
        // Steady state spans the two requests between the first completion and
        // the last send.
        assert!(window.elapsed_s >= 0.2, "{window:?}");
        // Drain: the window closes before request 3 (>= 100 ms) finished and the
        // query was made.
        assert!(to <= query - 0.1 + 1e-9, "to {to} vs window query at {query}");
        assert!(from < to);
        // Server order is fill, steady state, drain.
        assert!(chats.windows(2).all(|pair| pair[0].1 <= pair[1].0 + 1e-9), "{chats:?}");
        assert!((to - from - window.elapsed_s).abs() < 1e-6);
        let throttle = point.throttle.as_ref().unwrap();
        assert_eq!(throttle.verdict, crate::throttle::Verdict::Clean);
        assert!((throttle.covered_s - window.elapsed_s).abs() < 1e-6);
        // The broad window still spans the whole point.
        assert!(windows.iter().any(|&(from, to)| to.is_none() && from < chats[0].0));
    }

    #[test]
    fn repeat_needs_post_load_c1_and_level_one() {
        for (levels, c1) in [(&[1usize, 16][..], false), (&[16][..], true)] {
            let err = run("http://127.0.0.1:1", None, 1, levels, c1, true, &[]).unwrap_err().to_string();
            assert!(err.contains("post_load_repeat needs post_load_c1"), "{err}");
        }
    }

    #[test]
    fn prefill_repeat_resends_the_warm_up_corpus() {
        let (warm, timed) = prefill_seeds(8192, true);
        assert_eq!(warm, timed);
        assert_eq!(corpus(warm, 512), corpus(timed, 512));
        let (warm, timed) = prefill_seeds(8192, false);
        assert_ne!(corpus(warm, 512), corpus(timed, 512));
        assert_ne!(prefill_seeds(8192, true), prefill_seeds(65536, true));
    }

    #[test]
    fn exact_prefill_rejects_streamed_warm_and_timed_usage_mismatches() {
        use std::io::{BufRead, BufReader, Read, Write};
        use serde_json::json;
        use std::sync::atomic::Ordering;

        // No mismatch skips the exact target but accepts a neighboring diagnostic
        // count, then checks an explicitly requested tail still fails strictly.
        for mismatch_at in [Some(3), Some(4), None] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let done = Arc::new(AtomicBool::new(false));
            let stop = done.clone();
            let chats = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let chats_srv = chats.clone();
            let server = std::thread::spawn(move || {
                let mut handlers = Vec::new();
                while let Ok((socket, _)) = listener.accept() {
                    if stop.load(Ordering::Relaxed) { break; }
                    let stop_conn = stop.clone();
                    let chats_conn = chats_srv.clone();
                    handlers.push(std::thread::spawn(move || {
                        let _ = socket.set_nodelay(true);
                        socket.set_read_timeout(Some(std::time::Duration::from_millis(200))).unwrap();
                        let mut writer = socket.try_clone().unwrap();
                        let mut reader = BufReader::new(socket);
                        let mut line = String::new();
                        let mut bytes = Vec::new();
                        loop {
                            line.clear();
                            match reader.read_line(&mut line) {
                                Ok(0) => break,
                                Ok(_) => {}
                                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                                    if stop_conn.load(Ordering::Relaxed) { break; }
                                    continue;
                                }
                                Err(_) if stop_conn.load(Ordering::Relaxed) => break,
                                Err(e) => panic!("{e}"),
                            }
                            let path = line.split_whitespace().nth(1).unwrap().to_string();
                            let mut length = 0;
                            let mut aborted = false;
                            loop {
                                line.clear();
                                let n = loop {
                                    match reader.read_line(&mut line) {
                                        Ok(n) => break n,
                                        Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                                            if stop_conn.load(Ordering::Relaxed) { aborted = true; break 0; }
                                        }
                                        Err(_) if stop_conn.load(Ordering::Relaxed) => { aborted = true; break 0; }
                                        Err(e) => panic!("{e}"),
                                    }
                                };
                                if aborted || n == 0 { aborted = true; break; }
                                if line == "\r\n" { break; }
                                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                                    length = value.trim().parse::<usize>().unwrap();
                                }
                            }
                            if aborted { break; }
                            bytes.resize(length, 0);
                            let mut filled = 0;
                            while filled < length {
                                match reader.read(&mut bytes[filled..]) {
                                    Ok(0) => { aborted = true; break; }
                                    Ok(n) => filled += n,
                                    Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                                        if stop_conn.load(Ordering::Relaxed) { aborted = true; break; }
                                    }
                                    Err(_) if stop_conn.load(Ordering::Relaxed) => { aborted = true; break; }
                                    Err(e) => panic!("{e}"),
                                }
                            }
                            if aborted { break; }
                            let body: Value = if bytes.is_empty() { Value::Null } else { serde_json::from_slice(&bytes).unwrap() };
                            let chat_body = if path == "/v1/bench/probe" { &body["body"] } else { &body };
                            let count = || {
                                let len = chat_body["messages"][0]["content"].as_str().unwrap().chars().count() as u64;
                                let n = if len <= 200 { len * 40 } else { 8000 + (len - 200) };
                                if mismatch_at.is_none() && n >= 8296 { n + 1 } else { n }
                            };
                            let (kind, reply) = match path.as_str() {
                                "/v1/bench/count_tokens" => ("application/json", json!({"input_tokens": count(), "exact_token_count": true}).to_string()),
                                "/v1/bench/status" => ("application/json", json!({"settings":[{
                                    "name":"prefill-units", "value":"2752", "source":"resolved"
                                }]}).to_string()),
                                "/v1/chat/completions" => {
                                    let n_chats = chats_conn.fetch_add(1, Ordering::SeqCst) + 1;
                                    assert_eq!(body["stream"], true);
                                    let actual = count();
                                    if (3..=4).contains(&n_chats) { assert_eq!(actual, crate::prefill::CARD_TOKENS); }
                                    let reported = if Some(n_chats) == mismatch_at { 8310 } else { actual };
                                    let event = json!({"choices":[{"delta":{"content":"OK"}, "finish_reason":"stop"}],
                                        "usage":{"prompt_tokens":reported, "completion_tokens":1}});
                                    ("text/event-stream", format!("data: {event}\n\ndata: [DONE]\n\n"))
                                }
                                "/v1/bench/probe" => {
                                    let n_chats = chats_conn.fetch_add(1, Ordering::SeqCst) + 1;
                                    assert_eq!(body["spec"]["cold"], true);
                                    let actual = count();
                                    if (3..=4).contains(&n_chats) { assert_eq!(actual, crate::prefill::CARD_TOKENS); }
                                    let reported = if Some(n_chats) == mismatch_at { 8310 } else { actual };
                                    let chat = crate::client::Chat { timing: crate::report::StreamTiming {
                                        prompt_tokens: reported, completion_tokens: 1, ..Default::default()
                                    }, ..Default::default() };
                                    ("application/json", serde_json::to_string(&chat).unwrap())
                                }
                                "/v1/stats" | "/v1/thermal" => ("application/json", "{}".into()),
                                _ => panic!("unexpected request {path}"),
                            };
                            if write!(writer, "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{reply}", reply.len()).is_err() {
                                break;
                            }
                            if writer.flush().is_err() { break; }
                        }
                    }));
                }
                for h in handlers { h.join().unwrap(); }
                chats_srv.load(Ordering::SeqCst)
            });
            let client = Client::new(&format!("http://{address}"), None, Default::default());
            let mut hook: OnTimed = None;
            let mut skipped = Vec::new();
            let result = prefill(&client, &[crate::prefill::CARD_TOKENS], 32768,
                &PrefillOptions::default(), &mut hook, &mut skipped);
            let shutdown = || {
                done.store(true, Ordering::Relaxed);
                let _ = std::net::TcpStream::connect(address);
            };
            if let Some(mismatch_at) = mismatch_at {
                drop(client);
                shutdown();
                assert_eq!(server.join().unwrap(), mismatch_at);
                let error = result.unwrap_err().to_string();
                assert!(error.contains("requested 8192 prompt tokens but server reported 8310"), "{error}");
                assert!(skipped.is_empty());
            } else {
                let points = result.unwrap();
                assert_eq!(points.len(), 2);
                assert_eq!(points[0].prompt_tokens, crate::prefill::CARD_TOKENS);
                assert!(skipped.is_empty());
                assert_eq!(points[1].length, 8296);
                assert!(matches!(points[1].prompt_tokens, 8295 | 8297));
                assert_eq!(points[1].shape, Some(crate::prefill::shape(points[1].prompt_tokens, 2752)));
                let sweep = Sweep { prefill: points, skipped_prefill: skipped, ..Default::default() };
                let json = serde_json::to_value(&sweep).unwrap();
                assert!(json.get("skipped_prefill").is_none());
                assert!(matches!(json["prefill"][1]["prompt_tokens"].as_u64(), Some(8295 | 8297)));
                // Explicit user-requested lengths remain strict, even at the diagnostic length.
                let error = prefill(&client, &[8296], 32768, &PrefillOptions::default(), &mut hook,
                    &mut Vec::new()).unwrap_err().to_string();
                assert!(error.contains("16 deterministic corpus variants"), "{error}");
                drop(client);
                shutdown();
                assert_eq!(server.join().unwrap(), 8);
            }
        }
    }

    #[test]
    fn prefill_idle_defaults_to_zero_and_rejects_invalid_durations() {
        assert!(PrefillOptions::default().idle_duration().unwrap().is_zero());
        for idle_seconds in [-1.0, f64::NAN, f64::INFINITY, f64::MAX] {
            let options = PrefillOptions { idle_seconds, ..Default::default() };
            assert!(options.idle_duration().is_err());
        }
        let options = PrefillOptions { idle_seconds: 1.5, ..Default::default() };
        assert_eq!(options.idle_duration().unwrap(), std::time::Duration::from_millis(1500));
        let point = PrefillPoint { idle_seconds: options.idle_seconds, ..Default::default() };
        assert_eq!(serde_json::to_value(point).unwrap()["idle_seconds"], 1.5);
    }

    #[test]
    fn on_timed_fires_once() {
        let count = std::cell::Cell::new(0);
        let mut hook: OnTimed = Some(Box::new(|| { count.set(count.get() + 1); Ok(()) }));
        timed(&mut hook).unwrap();
        timed(&mut hook).unwrap();
        assert_eq!(count.get(), 1);
        let mut failing: OnTimed = Some(Box::new(|| anyhow::bail!("refused")));
        assert!(timed(&mut failing).is_err());
        timed(&mut None).unwrap();
    }

    #[test]
    fn rate_looks_up_level_and_phase() {
        let sweep = Sweep { points: vec![
            Point { c: 1, phase: "levels".into(), aggregate_tok_s: 50.0, ..Point::default() },
            Point { c: 1, phase: "post_load".into(), aggregate_tok_s: 48.0, ..Point::default() }], ..Sweep::default() };
        assert_eq!(sweep.rate(1, "levels"), Some(50.0));
        assert_eq!(sweep.rate(1, "post_load"), Some(48.0));
        assert_eq!(sweep.rate(16, "levels"), None);
    }

    #[test]
    fn graph_bands_label_each_timed_band_and_export() {
        let clean = serde_json::json!({"available": true, "captures": 0, "zero_captures": true,
            "devices": [{"device": 0, "totals": {"captures": 0, "misses": 0, "eager_runs": 0}},
                        {"device": 1, "totals": {"captures": 0, "misses": 1, "eager_runs": 1}}]});
        let dirty = serde_json::json!({"available": true, "captures": 2, "zero_captures": false,
            "devices": [{"device": 0, "totals": {"captures": 2, "misses": 2, "eager_runs": 0}}]});
        let sweep = Sweep { prefill: vec![PrefillPoint { length: 8192, graph: Some(dirty), ..Default::default() }],
            points: vec![Point { c: 16, phase: "levels".into(), graph: Some(clean), ..Point::default() },
                         Point { c: 1, phase: "post_load".into(), ..Point::default() }], ..Sweep::default() };
        let bands = sweep.graph_bands();
        assert_eq!(bands.len(), 2, "a point without counters has no band");
        assert_eq!(bands[0]["band"], "prefill 8192");
        assert_eq!((bands[0]["captures"].as_u64(), bands[0]["device_captures"].as_u64()), (Some(2), Some(2)));
        assert_eq!(bands[0]["zero_captures"], false);
        assert_eq!(bands[1]["band"], "levels C16");
        assert_eq!((bands[1]["misses"].as_u64(), bands[1]["eager_runs"].as_u64()), (Some(1), Some(1)));
        assert_eq!(bands[1]["zero_captures"], true);
        let exported = serde_json::to_value(&sweep.points[0]).unwrap();
        assert_eq!(exported["graph"]["zero_captures"], true);
        assert!(serde_json::to_value(&sweep.points[1]).unwrap().get("graph").is_none());
    }

    #[test]
    fn same_server_passes_keep_every_pass_and_headline_the_last() {
        let graph = |captures: u64| serde_json::json!({"available": true, "captures": captures, "zero_captures": captures == 0,
            "devices": [{"device": 0, "totals": {"captures": captures, "misses": captures, "eager_runs": 0}}]});
        let pass = |tok_s: f64, captures: u64| {
            let mut sweep = Sweep { points: vec![Point { c: 1, phase: "levels".into(), aggregate_tok_s: tok_s,
                graph: Some(graph(captures)), fabric: Some(serde_json::json!({"name": "levels/c1", "timed": true, "ports": [], "assessments": []})),
                ..Point::default() }], ..Sweep::default() };
            sweep.graph_bands = sweep.graph_bands();
            sweep
        };
        let single = Sweep::from_passes(vec![pass(50.0, 3)]).unwrap();
        assert_eq!(single, pass(50.0, 3), "one pass is today's sweep, unlabelled");
        assert!(single.passes.is_empty() && single.pass.is_none());
        assert_eq!(single.each_pass().len(), 1);
        assert!(Sweep::from_passes(vec![]).is_none());

        let sweep = Sweep::from_passes(vec![pass(50.0, 3), pass(55.0, 0)]).unwrap();
        assert_eq!((sweep.pass, sweep.rate(1, "levels")), (Some(2), Some(55.0)), "the headline is the final pass");
        assert_eq!(sweep.passes.len(), 2);
        assert_eq!(sweep.passes[0].pass, Some(1));
        assert_eq!(sweep.passes[0].rate(1, "levels"), Some(50.0));
        let bands = sweep.pass_graph_bands();
        assert_eq!(bands.len(), 2, "one band per pass, not the headline twice");
        assert_eq!((bands[0]["pass"].as_u64(), bands[0]["captures"].as_u64()), (Some(1), Some(3)));
        assert_eq!((bands[1]["pass"].as_u64(), bands[1]["zero_captures"].as_bool()), (Some(2), Some(true)));
        let phases: Vec<String> = sweep.fabric_phases().into_iter().map(|p| p.name).collect();
        assert_eq!(phases, ["pass1/levels/c1", "pass2/levels/c1"]);
        let round: Sweep = serde_json::from_value(serde_json::to_value(&sweep).unwrap()).unwrap();
        assert_eq!(round, sweep);
        assert!(serde_json::to_value(&single).unwrap().get("passes").is_none(), "single-pass sweep.json is unchanged");
    }

    #[test]
    fn psi_delta_and_dirty_predicate_exact_semantics() {
        let root = std::env::temp_dir().join(format!("sweep-psi-test-{}", std::process::id()));
        std::fs::create_dir_all(root.join("proc/pressure")).unwrap();
        std::fs::write(root.join("proc/pressure/cpu"),
            "some avg10=1.25 avg60=0.50 avg300=0.10 total=1000000\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n").unwrap();
        let before = read_cpu_psi_from_root(&root);
        assert_eq!(before, CpuPsiReading { total_us: Some(1_000_000), avg10: Some(1.25) });
        std::fs::write(root.join("proc/pressure/cpu"),
            "some avg10=2.50 avg60=0.50 avg300=0.10 total=1100000\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n").unwrap();
        let after_boundary = read_cpu_psi_from_root(&root);
        std::fs::remove_dir_all(&root).unwrap();

        let policy = WindowPolicy::default();
        let clean_graph = serde_json::json!({"available": true, "captures": 20, "zero_captures": false,
            "devices": [{"device": 0, "totals": {"captures": 20}}]});
        // Exactly 100_000 us / 2.0 s = 5.0% and captures == 20: strict `>` means clean.
        let boundary = evaluate_window_health(before, after_boundary, 2.0, None, Some(&clean_graph), &policy, CaptureScope::All);
        assert_eq!(boundary.cpu_psi_total_delta_us, Some(100_000));
        assert!((boundary.window_cpu_psi_pct.unwrap() - 5.0).abs() < 1e-9);
        assert_eq!(boundary.cpu_psi_avg10, Some(2.50));
        assert_eq!(boundary.graph_captures_delta, Some(20));
        assert!(!boundary.dirty && boundary.dirty_reasons.is_empty(), "{boundary:?}");

        // 125_000 us / 2.0 s = 6.25% (> 5.0%) AND captures = 21 (> 20): both reasons recorded.
        let after_dirty = CpuPsiReading { total_us: Some(1_125_000), avg10: Some(3.0) };
        let dirty_graph = serde_json::json!({"available": true, "captures": 10,
            "devices": [{"device": 0, "totals": {"captures": 11}}, {"device": 1, "totals": {"captures": 10}}]});
        let both = evaluate_window_health(before, after_dirty, 2.0, None, Some(&dirty_graph), &policy, CaptureScope::All);
        assert!((both.window_cpu_psi_pct.unwrap() - 6.25).abs() < 1e-9);
        assert_eq!(both.graph_captures_delta, Some(21));
        assert!(both.dirty);
        assert_eq!(both.dirty_reasons, vec!["cpu_psi>5.0%", "graph_captures>20"]);

        // Disabled thresholds (`None`) never mark dirty, while raw metrics stay recorded.
        let disabled = WindowPolicy { cpu_psi_max_pct: None, captures_max: None, dirty_retries: 0, level_repeats: 1 };
        let off = evaluate_window_health(before, after_dirty, 2.0, None, Some(&dirty_graph), &disabled, CaptureScope::All);
        assert!(!off.dirty && off.dirty_reasons.is_empty());
        assert!((off.window_cpu_psi_pct.unwrap() - 6.25).abs() < 1e-9);
        assert_eq!(off.graph_captures_delta, Some(21));

        // Counter reset (after < before) yields None window_cpu_psi_pct rather than wraparound;
        // unavailable graph yields None rather than 0.
        let reset = CpuPsiReading { total_us: Some(500_000), avg10: Some(1.0) };
        let unavail_graph = serde_json::json!({"available": false, "reason": "no start sample"});
        let unknown = evaluate_window_health(before, reset, 2.0, None, Some(&unavail_graph), &policy, CaptureScope::All);
        assert_eq!(unknown.cpu_psi_total_delta_us, None);
        assert_eq!(unknown.window_cpu_psi_pct, None);
        assert_eq!(unknown.effective_cpu_psi_pct, Some(1.25)); // falls back to avg10
        assert_eq!(unknown.graph_captures_delta, None);
        assert!(!unknown.dirty);

        // Zero-tolerance captures threshold (`Some(0)`): 1 capture is dirty, 0 is clean.
        let strict_cap = WindowPolicy { captures_max: Some(0), ..WindowPolicy::default() };
        let one_cap = serde_json::json!({"available": true, "captures": 1, "devices": []});
        let strict = evaluate_window_health(before, before, 1.0, None, Some(&one_cap), &strict_cap, CaptureScope::All);
        assert!(strict.dirty && strict.dirty_reasons == vec!["graph_captures>0"]);
    }

    #[test]
    fn decode_windows_judge_only_decode_and_verify_captures() {
        // #383: an exact-row arm captures ~142 prefill graphs at each new prompt length;
        // they precede the first token, so a decode window stays clean on them.
        let idle = CpuPsiReading { total_us: Some(1_000_000), avg10: Some(0.1) };
        let policy = WindowPolicy::default();
        let graph = |prefill: u64, verify: u64| serde_json::json!({"available": true, "captures": prefill + verify,
            "devices": [{"device": 0, "totals": {"captures": prefill + verify},
                         "by_cycle": {"prefill": {"captures": prefill}, "verify": {"captures": verify, "hits": 9}}},
                        {"device": 1, "totals": {"captures": 0}, "by_cycle": {"decode": {"hits": 4}}}]});
        let prefill_only = graph(142, 0);
        let decode = evaluate_window_health(idle, idle, 2.0, None, Some(&prefill_only), &policy, CaptureScope::Decode);
        assert_eq!((decode.graph_captures_delta, decode.decode_captures_delta), (Some(142), Some(0)));
        assert!(!decode.dirty, "{decode:?}");
        // Prefill and sustained windows still judge every capture.
        let all = evaluate_window_health(idle, idle, 2.0, None, Some(&prefill_only), &policy, CaptureScope::All);
        assert_eq!(all.decode_captures_delta, None);
        assert_eq!(all.dirty_reasons, vec!["graph_captures>20"]);
        // Captures in verify cycles still dirty a decode window.
        let verify = evaluate_window_health(idle, idle, 2.0, None, Some(&graph(142, 21)), &policy, CaptureScope::Decode);
        assert_eq!(verify.decode_captures_delta, Some(21));
        assert_eq!(verify.dirty_reasons, vec!["graph_captures>20"]);
        // Without per-device cycle counters, the whole delta is judged.
        let flat = serde_json::json!({"available": true, "captures": 30, "devices": [{"device": 0, "totals": {"captures": 30}}]});
        assert_eq!(decode_captures_delta(Some(&flat)), Some(30));
        assert_eq!(decode_captures_delta(Some(&serde_json::json!({"available": false}))), None);
    }

    #[test]
    fn window_policy_serde_preserves_explicit_null_and_validates() {
        let disabled = WindowPolicy { cpu_psi_max_pct: None, captures_max: None, dirty_retries: 2, level_repeats: 3 };
        let encoded = serde_json::to_value(&disabled).unwrap();
        assert!(encoded.get("cpu_psi_max_pct").unwrap().is_null());
        assert!(encoded.get("captures_max").unwrap().is_null());
        let decoded: WindowPolicy = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, disabled);
        // Empty JSON object deserializes to default policy (5.0%, 20 captures, 0 retries, 1 repeat).
        let empty: WindowPolicy = serde_json::from_str("{}").unwrap();
        assert_eq!(empty, WindowPolicy::default());
        disabled.validate().unwrap();
        for bad in [
            WindowPolicy { cpu_psi_max_pct: Some(-0.1), ..WindowPolicy::default() },
            WindowPolicy { cpu_psi_max_pct: Some(100.1), ..WindowPolicy::default() },
            WindowPolicy { cpu_psi_max_pct: Some(f64::NAN), ..WindowPolicy::default() },
            WindowPolicy { dirty_retries: MAX_DIRTY_WINDOW_RETRIES + 1, ..WindowPolicy::default() },
            WindowPolicy { level_repeats: 0, ..WindowPolicy::default() },
            WindowPolicy { level_repeats: MAX_LEVEL_REPEATS + 1, ..WindowPolicy::default() },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        assert!(is_loopback_url("http://127.0.0.1:8000"));
        assert!(is_loopback_url("http://localhost:8000/v1"));
        assert!(is_loopback_url("http://[::1]:8000"));
        assert!(!is_loopback_url("http://10.55.0.1:8000"));
    }

    /// Spawn a minimal local mock server that records every `/v1/chat/completions` prompt body,
    /// varies per-wave sleep duration (to control `aggregate_tok_s`), and increments `/v1/stats`
    /// `graph_captures` according to a scripted schedule.
    fn spawn_scripted_sweep_server(
        chat_delays_ms: Vec<u64>,
        stats_captures: Vec<u64>,
    ) -> (std::net::SocketAddr, Arc<AtomicBool>, Arc<std::sync::Mutex<Vec<String>>>, std::thread::JoinHandle<()>) {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::sync::atomic::Ordering;
        use std::sync::Mutex;
        use serde_json::json;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let prompts = Arc::new(Mutex::new(Vec::<String>::new()));
        let (stop, seen) = (done.clone(), prompts.clone());
        let server = std::thread::spawn(move || {
            let mut chat_idx = 0usize;
            let mut stats_idx = 0usize;
            while !stop.load(Ordering::Relaxed) {
                let (mut socket, _) = match listener.accept() {
                    Ok(connection) => connection,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(1)); continue;
                    }
                    Err(e) => panic!("{e}"),
                };
                socket.set_nonblocking(false).unwrap();
                socket.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
                let mut reader = BufReader::new(&mut socket);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let path = line.split_whitespace().nth(1).unwrap().to_string();
                let mut length = 0;
                loop {
                    line.clear(); reader.read_line(&mut line).unwrap();
                    if line == "\r\n" { break; }
                    if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse::<usize>().unwrap();
                    }
                }
                let mut bytes = vec![0; length]; reader.read_exact(&mut bytes).unwrap();
                let (status, kind, reply) = match path.as_str() {
                    "/v1/chat/completions" => {
                        let body: Value = serde_json::from_slice(&bytes).unwrap();
                        let prompt = body["messages"][0]["content"].as_str().unwrap_or("").to_string();
                        seen.lock().unwrap().push(prompt);
                        let delay = chat_delays_ms.get(chat_idx).copied().unwrap_or(5);
                        chat_idx += 1;
                        let first = json!({"choices":[{"delta":{"content":"hello "}}]});
                        let second = json!({"choices":[{"delta":{"content":"world"}, "finish_reason":"stop"}],
                            "usage":{"prompt_tokens":20, "completion_tokens":11}});
                        // Write SSE chunks with a controlled decode delay so aggregate_tok_s is deterministic.
                        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                        socket.write_all(header.as_bytes()).unwrap();
                        let c1 = format!("data: {first}\n\n");
                        write!(socket, "{:x}\r\n{c1}\r\n", c1.len()).unwrap();
                        socket.flush().unwrap();
                        std::thread::sleep(std::time::Duration::from_millis(delay));
                        let c2 = format!("data: {second}\n\ndata: [DONE]\n\n");
                        write!(socket, "{:x}\r\n{c2}\r\n0\r\n\r\n", c2.len()).unwrap();
                        socket.flush().unwrap();
                        continue;
                    }
                    "/v1/stats" => {
                        let caps = stats_captures.get(stats_idx).copied()
                            .unwrap_or_else(|| stats_captures.last().copied().unwrap_or(0));
                        stats_idx += 1;
                        let body = json!({
                            "graph_captures": caps,
                            "graph_capture_sites": [],
                            "graph_cache": [{"device": 0, "cycles": {"decode": {"captures": caps}},
                                "update_sites": {}, "epochs": {"completed": [1], "boundary_drains": 0,
                                "boundary_wait_us": 0, "event_pending_cycles": 0}, "charged": 0}],
                            "graph_missing_variants": []
                        });
                        ("200 OK", "application/json", body.to_string())
                    }
                    "/v1/thermal" => ("200 OK", "application/json", json!({"available": false}).to_string()),
                    _ => ("404 Not Found", "application/json", "{}".into()),
                };
                write!(socket, "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()).unwrap();
            }
        });
        (address, done, prompts, server)
    }

    #[test]
    fn bounded_retry_stops_on_first_clean_and_preserves_identical_prompt_and_output_hashes() {
        use std::sync::atomic::Ordering;
        // 1 warm chat + 2 timed chats (attempt 0 dirty by captures=25, attempt 1 clean captures=0).
        // Retries cap is 3, so attempt 2 must NOT run.
        let (addr, done, prompts, server) = spawn_scripted_sweep_server(
            vec![2, 10, 10],
            vec![0, 25, 25, 25], // attempt 0 delta=25 (>20 dirty), attempt 1 delta=0 (clean)
        );
        let client = Client::new(&format!("http://{addr}"), None, Default::default());
        let policy = WindowPolicy { cpu_psi_max_pct: Some(5.0), captures_max: Some(20), dirty_retries: 3, level_repeats: 1 };
        let mut psi_calls = 0usize;
        let mut psi = || {
            psi_calls += 1;
            CpuPsiReading { total_us: Some(1_000_000), avg10: Some(0.5) } // 0% PSI delta
        };
        let mut hook: OnTimed = None;
        let (point, _) = measure_with_policy(&client, 1, 1, "levels", None, 8, &mut hook, None, &policy, &mut psi).unwrap();
        done.store(true, Ordering::Relaxed);
        server.join().unwrap();

        let sent = prompts.lock().unwrap().clone();
        assert_eq!(sent.len(), 3, "1 warm + 2 timed attempts (early stop after clean attempt 1)");
        assert_ne!(sent[0], sent[1], "warm and timed prompts are distinct");
        assert_eq!(sent[1], sent[2], "retry attempt 1 re-sent the exact same timed prompt as attempt 0");
        assert_eq!(point.attempts.len(), 2);
        assert!(point.attempts[0].window_health.dirty);
        assert_eq!(point.attempts[0].window_health.dirty_reasons, vec!["graph_captures>20"]);
        assert!(!point.attempts[1].window_health.dirty);
        assert_eq!(point.selected_attempt, Some(1));
        assert!(!point.contaminated);
        assert_eq!(point.prompt_sha256, point.attempts[0].prompt_sha256);
        assert_eq!(point.prompt_sha256, point.attempts[1].prompt_sha256);
        assert_eq!(point.output_sha256, point.attempts[0].output_sha256);
        assert_eq!(point.output_sha256, point.attempts[1].output_sha256);
        assert_eq!(psi_calls, 4);
    }

    #[test]
    fn bounded_retry_caps_at_n_and_flags_contaminated_picking_least_contaminated() {
        use std::sync::atomic::Ordering;
        // 1 warm + 3 timed attempts (dirty_retries = 2 -> 1 + 2 = 3 attempts), ALL dirty by CPU PSI:
        // attempt 0: 500_000 us delta (huge PSI) + captures=30 (2 reasons)
        // attempt 1: 150_000 us delta (lower PSI) + captures=0 (1 reason) -> LEAST contaminated!
        // attempt 2: 400_000 us delta (higher PSI) + captures=0 (1 reason)
        let (addr, done, prompts, server) = spawn_scripted_sweep_server(
            vec![2, 10, 10, 10],
            vec![0, 30, 30, 30, 30, 30],
        );
        let client = Client::new(&format!("http://{addr}"), None, Default::default());
        let policy = WindowPolicy { cpu_psi_max_pct: Some(5.0), captures_max: Some(20), dirty_retries: 2, level_repeats: 1 };
        let readings = vec![
            CpuPsiReading { total_us: Some(1_000_000), avg10: Some(15.0) },
            CpuPsiReading { total_us: Some(1_500_000), avg10: Some(15.0) },
            CpuPsiReading { total_us: Some(2_000_000), avg10: Some(8.0) },
            CpuPsiReading { total_us: Some(2_050_000), avg10: Some(8.0) },
            CpuPsiReading { total_us: Some(3_000_000), avg10: Some(12.0) },
            CpuPsiReading { total_us: Some(3_400_000), avg10: Some(12.0) },
        ];
        let mut idx = 0usize;
        let mut psi = || { let r = readings[idx]; idx += 1; r };
        let mut hook: OnTimed = None;
        let (point, _) = measure_with_policy(&client, 1, 1, "levels", None, 8, &mut hook, None, &policy, &mut psi).unwrap();
        done.store(true, Ordering::Relaxed);
        server.join().unwrap();

        let sent = prompts.lock().unwrap().clone();
        assert_eq!(sent.len(), 4, "1 warm + 3 attempts (1 + 2 retries)");
        assert_eq!(sent[1], sent[2]);
        assert_eq!(sent[1], sent[3]);
        assert_eq!(point.attempts.len(), 3);
        assert!(point.attempts.iter().all(|a| a.window_health.dirty));
        assert!(point.contaminated, "all attempts dirty must flag contaminated=true");
        assert_eq!(point.selected_attempt, Some(1), "attempt 1 had 1 dirty reason and lowest PSI");
        assert_eq!(point.window_health.as_ref().unwrap(), &point.attempts[1].window_health);
    }

    #[test]
    fn level_repeats_odd_and_even_median_clean_vs_mixed_and_all_dirty() {
        let make_win = |idx: u32, tok_s: f64, dirty: bool, psi: f64, prompt: &str, out: &str| LevelWindow {
            window: idx + 1,
            aggregate_tok_s: tok_s,
            per_request_tok_s: tok_s,
            ttft_s: 0.1 * (idx as f64 + 1.0),
            prompt_sha256: Some(prompt.into()),
            output_sha256: Some(out.into()),
            window_health: WindowHealth {
                effective_cpu_psi_pct: Some(psi),
                dirty,
                dirty_reasons: if dirty { vec!["cpu_psi>5.0%".into()] } else { vec![] },
                ..WindowHealth::default()
            },
            contaminated: dirty,
            selected_attempt: 0,
            attempts: vec![WindowAttempt {
                attempt: 0,
                aggregate_tok_s: tok_s,
                prompt_sha256: Some(prompt.into()),
                output_sha256: Some(out.into()),
                window_health: WindowHealth { effective_cpu_psi_pct: Some(psi), dirty, ..WindowHealth::default() },
                ..WindowAttempt::default()
            }],
            ..LevelWindow::default()
        };

        // Odd K=3, all clean: median of [100, 120, 110] == 110.
        let odd = aggregate_level_point(4, "levels", None, vec![
            make_win(0, 100.0, false, 1.0, "p0", "o0"),
            make_win(1, 120.0, false, 1.0, "p1", "o1"),
            make_win(2, 110.0, false, 1.0, "p2", "o2"),
        ]);
        assert_eq!(odd.aggregate_tok_s, 110.0);
        assert!(!odd.contaminated);
        assert_eq!(odd.level_repeats, Some(3));
        let s = odd.level_summary.as_ref().unwrap();
        assert_eq!((s.total_windows, s.clean_windows, s.dirty_windows, s.selected_window), (3, 3, 0, 2));
        assert_eq!(odd.windows.len(), 3);

        // Even K=4, all clean: median of [100, 140, 110, 130] == (110 + 130) / 2 == 120.
        let even = aggregate_level_point(4, "levels", None, vec![
            make_win(0, 100.0, false, 1.0, "p0", "o0"),
            make_win(1, 140.0, false, 1.0, "p1", "o1"),
            make_win(2, 110.0, false, 1.0, "p2", "o2"),
            make_win(3, 130.0, false, 1.0, "p3", "o3"),
        ]);
        assert_eq!(even.aggregate_tok_s, 120.0);
        assert!(!even.contaminated);
        assert_eq!(even.level_summary.as_ref().unwrap().used_windows, vec![0, 1, 2, 3]);

        // Mixed K=3 (1 dirty at 60, 2 clean at 100 and 120): median uses clean only -> (100+120)/2 = 110,
        // and dirty_windows == 1 is preserved in level_summary + windows (zero silent hiding).
        let mixed = aggregate_level_point(4, "levels", None, vec![
            make_win(0, 60.0, true, 18.0, "p0", "o0"),
            make_win(1, 100.0, false, 1.0, "p1", "o1"),
            make_win(2, 120.0, false, 1.5, "p2", "o2"),
        ]);
        assert_eq!(mixed.aggregate_tok_s, 110.0);
        assert!(!mixed.contaminated);
        let ms = mixed.level_summary.as_ref().unwrap();
        assert_eq!((ms.total_windows, ms.clean_windows, ms.dirty_windows), (3, 2, 1));
        assert_eq!(ms.used_windows, vec![1, 2]);
        assert!(mixed.windows[0].contaminated);

        // All K=3 dirty: contaminated=true, median across all 3 = 80.
        let all_dirty = aggregate_level_point(4, "levels", None, vec![
            make_win(0, 70.0, true, 18.0, "p0", "o0"),
            make_win(1, 90.0, true, 12.0, "p1", "o1"),
            make_win(2, 80.0, true, 15.0, "p2", "o2"),
        ]);
        assert_eq!(all_dirty.aggregate_tok_s, 80.0);
        assert!(all_dirty.contaminated);
        assert_eq!(all_dirty.level_summary.as_ref().unwrap().clean_windows, 0);
        assert_eq!(all_dirty.level_summary.as_ref().unwrap().dirty_windows, 3);

        // Deterministic repeat scopes: r=0 matches legacy scope, r=1,2 are distinct and stable across arms.
        assert_eq!(repeat_scope("sweep/p1/levels", 0), "sweep/p1/levels");
        assert_eq!(repeat_scope("sweep/p1/levels", 1), "sweep/p1/levels/r1");
        assert_eq!(repeat_scope("sweep/p1/levels", 2), "sweep/p1/levels/r2");
        let p0 = Prompts::fixed(&repeat_scope("sweep/p1/levels", 0), 4);
        let p1 = Prompts::fixed(&repeat_scope("sweep/p1/levels", 1), 4);
        assert_eq!(p0, Prompts::fixed("sweep/p1/levels", 4));
        assert_ne!(p0.timed, p1.timed);
        // Order-sensitive prompt_sha256 & output_sha256 match across arms even when median picks different repeat.
        let arm_a = aggregate_level_point(4, "levels", None, vec![
            make_win(0, 100.0, false, 1.0, "p0", "o0"),
            make_win(1, 110.0, false, 1.0, "p1", "o1"),
            make_win(2, 120.0, false, 1.0, "p2", "o2"),
        ]);
        let arm_b = aggregate_level_point(4, "levels", None, vec![
            make_win(0, 120.0, false, 1.0, "p0", "o0"),
            make_win(1, 130.0, false, 1.0, "p1", "o1"),
            make_win(2, 125.0, false, 1.0, "p2", "o2"),
        ]);
        assert_eq!(arm_a.level_summary.as_ref().unwrap().selected_window, 1);
        assert_eq!(arm_b.level_summary.as_ref().unwrap().selected_window, 2);
        assert_eq!(arm_a.prompt_sha256, arm_b.prompt_sha256, "K-repeat prompt identity is arm-invariant");
        assert_eq!(arm_a.output_sha256, arm_b.output_sha256, "K-repeat output identity matches when all K outputs match");
    }

    #[test]
    fn measure_k_repeats_with_arm_asymmetric_retry_preserves_matched_identities() {
        use std::sync::atomic::Ordering;
        // Arm A: K=3, repeat 0 clean (delta 0), repeat 1 attempt 0 dirty (delta 25) -> retry clean (delta 0), repeat 2 clean (delta 0).
        // Stats calls: 2 per timed attempt -> 8 stats calls for 4 attempts.
        let (addr_a, done_a, prompts_a, server_a) = spawn_scripted_sweep_server(
            vec![2, 10, 20, 15, 12], // warm, r0a0, r1a0(dirty), r1a1(clean), r2a0
            vec![0, 0, 0, 25, 25, 25, 25, 25],
        );
        let client_a = Client::new(&format!("http://{addr_a}"), None, Default::default());
        let policy = WindowPolicy { cpu_psi_max_pct: Some(5.0), captures_max: Some(20), dirty_retries: 2, level_repeats: 3 };
        let mut psi_clean = || CpuPsiReading { total_us: Some(1_000_000), avg10: Some(0.5) };
        let mut hook_a: OnTimed = None;
        let (pt_a, _) = measure_with_policy(&client_a, 1, 1, "levels", None, 8, &mut hook_a, None, &policy, &mut psi_clean).unwrap();
        done_a.store(true, Ordering::Relaxed);
        server_a.join().unwrap();

        // Arm B: K=3, all 3 repeats clean on attempt 0 (0 retries).
        let (addr_b, done_b, prompts_b, server_b) = spawn_scripted_sweep_server(
            vec![2, 12, 10, 15], // warm, r0a0, r1a0, r2a0
            vec![0, 0, 0, 0, 0, 0],
        );
        let client_b = Client::new(&format!("http://{addr_b}"), None, Default::default());
        let mut hook_b: OnTimed = None;
        let (pt_b, _) = measure_with_policy(&client_b, 1, 1, "levels", None, 8, &mut hook_b, None, &policy, &mut psi_clean).unwrap();
        done_b.store(true, Ordering::Relaxed);
        server_b.join().unwrap();

        let sent_a = prompts_a.lock().unwrap().clone();
        let sent_b = prompts_b.lock().unwrap().clone();
        assert_eq!(sent_a.len(), 5, "Arm A: 1 warm + r0a0 + r1a0 + r1a1 + r2a0");
        assert_eq!(sent_b.len(), 4, "Arm B: 1 warm + r0a0 + r1a0 + r2a0");
        // Arm A's retry on r1 re-sent the exact same prompt as r1a0 and Arm B's r1a0!
        assert_eq!(sent_a[0], sent_b[0], "same warm prompt");
        assert_eq!(sent_a[1], sent_b[1], "same r0 prompt");
        assert_eq!(sent_a[2], sent_a[3], "Arm A r1 retry reused exact r1 prompt");
        assert_eq!(sent_a[2], sent_b[2], "Arm A r1 matches Arm B r1");
        assert_eq!(sent_a[4], sent_b[3], "same r2 prompt");

        assert_eq!(pt_a.windows.len(), 3);
        assert_eq!(pt_a.windows[1].attempts.len(), 2);
        assert_eq!(pt_a.windows[1].selected_attempt, 1);
        assert_eq!(pt_a.level_summary.as_ref().unwrap().total_attempts, 4);
        assert_eq!(pt_b.level_summary.as_ref().unwrap().total_attempts, 3);
        assert!(!pt_a.contaminated && !pt_b.contaminated);
        assert_eq!(pt_a.prompt_sha256, pt_b.prompt_sha256, "asymmetric dirty retry preserves matched prompt_sha256");
        assert_eq!(pt_a.output_sha256, pt_b.output_sha256, "asymmetric dirty retry preserves matched output_sha256");
        for r in 0..3 {
            assert_eq!(pt_a.windows[r].prompt_sha256, pt_b.windows[r].prompt_sha256);
            assert_eq!(pt_a.windows[r].output_sha256, pt_b.windows[r].output_sha256);
        }
    }

    #[test]
    fn prefill_dirty_retry_reuses_same_cold_prompt_and_purges_before_each_attempt() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::sync::atomic::Ordering;
        use std::sync::Mutex;
        use serde_json::json;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let probes = Arc::new(Mutex::new(Vec::<String>::new()));
        let (stop, seen_probes) = (done.clone(), probes.clone());
        let server = std::thread::spawn(move || {
            let stats_caps = [0u64, 25, 25, 25];
            let mut stats_idx = 0usize;
            while !stop.load(Ordering::Relaxed) {
                let (mut socket, _) = match listener.accept() {
                    Ok(connection) => connection,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(1)); continue;
                    }
                    Err(e) => panic!("{e}"),
                };
                socket.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
                let mut reader = BufReader::new(&mut socket);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let path = line.split_whitespace().nth(1).unwrap().to_string();
                let mut length = 0;
                loop {
                    line.clear(); reader.read_line(&mut line).unwrap();
                    if line == "\r\n" { break; }
                    if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse::<usize>().unwrap();
                    }
                }
                let mut bytes = vec![0; length]; reader.read_exact(&mut bytes).unwrap();
                let body: Value = if bytes.is_empty() { Value::Null } else { serde_json::from_slice(&bytes).unwrap() };
                let chat_body = if path == "/v1/bench/probe" { &body["body"] } else { &body };
                let count = || 17 + chat_body["messages"][0]["content"].as_str().unwrap().chars().count() as u64 / 3;
                let (kind, reply) = match path.as_str() {
                    "/v1/bench/count_tokens" => ("application/json", json!({"input_tokens": count(), "exact_token_count": true}).to_string()),
                    "/v1/bench/status" => ("application/json", json!({"settings":[{"name":"prefill-units", "value":"256", "source":"resolved"}]}).to_string()),
                    "/v1/chat/completions" => {
                        let event = json!({"choices":[{"delta":{"content":"OK"}, "finish_reason":"stop"}],
                            "usage":{"prompt_tokens":count(), "completion_tokens":1}});
                        ("text/event-stream", format!("data: {event}\n\ndata: [DONE]\n\n"))
                    }
                    "/v1/bench/probe" => {
                        assert_eq!(body["spec"]["cold"], true);
                        seen_probes.lock().unwrap().push(chat_body["messages"][0]["content"].as_str().unwrap().to_string());
                        let chat = crate::client::Chat { timing: crate::report::StreamTiming {
                            prompt_tokens: count(), completion_tokens: 1, ttft_s: 0.2, ..Default::default()
                        }, ..Default::default() };
                        ("application/json", serde_json::to_string(&chat).unwrap())
                    }
                    "/v1/stats" => {
                        let caps = stats_caps.get(stats_idx).copied().unwrap_or(25);
                        stats_idx += 1;
                        ("application/json", json!({"graph_captures": caps, "graph_capture_sites": [], "graph_cache": [], "graph_missing_variants": []}).to_string())
                    }
                    "/v1/thermal" => ("application/json", json!({"available": false}).to_string()),
                    _ => panic!("unexpected {path}"),
                };
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}", reply.len()).unwrap();
            }
        });
        let client = Client::new(&format!("http://{addr}"), None, Default::default());
        let purges = std::cell::Cell::new(0u32);
        let purge_fn = || -> Result<()> { purges.set(purges.get() + 1); Ok(()) };
        let options = PrefillOptions { repeat: false, idle_seconds: 0.0, purge: Some(&purge_fn) };
        let policy = WindowPolicy { cpu_psi_max_pct: Some(5.0), captures_max: Some(20), dirty_retries: 2, level_repeats: 1 };
        let mut psi = || CpuPsiReading { total_us: Some(1_000_000), avg10: Some(0.5) };
        let mut hook: OnTimed = None;
        let mut skipped = Vec::new();
        let pts = prefill_with_policy(&client, &[512], 4096, &options, &mut hook, &mut skipped, &policy, &mut psi).unwrap();
        done.store(true, Ordering::Relaxed);
        server.join().unwrap();

        let sent = probes.lock().unwrap().clone();
        assert_eq!(sent.len(), 2, "attempt 0 dirty (captures=25), attempt 1 clean (captures=0)");
        assert_eq!(sent[0], sent[1], "prefill retry re-sent exact same cold prompt");
        assert_eq!(purges.get(), 3, "purge before warm-up, before attempt 0, and before attempt 1");
        assert_eq!(pts.len(), 1);
        assert_eq!(pts[0].attempts.len(), 2);
        assert_eq!(pts[0].selected_attempt, Some(1));
        assert!(!pts[0].contaminated);
        assert_eq!(pts[0].prompt_sha256, pts[0].attempts[0].prompt_sha256);
        assert_eq!(pts[0].prompt_sha256, pts[0].attempts[1].prompt_sha256);
    }

    /// Stateful mock server simulating real prefix caching: any prompt sent to
    /// `/v1/chat/completions` without `COLD_HEADER: 1` is cached; subsequent
    /// requests for the same prompt report `cached_tokens = 72` unless
    /// `cold_mode == ColdHeaderMode::Honour && COLD_HEADER == "1"`. In
    /// `ColdHeaderMode::Reject403`, any `COLD_HEADER: 1` request returns HTTP 403
    /// (keyless server lockout). Any `/v1/bench/probe` call panics to prove
    /// decode retries never switch measurement paths.
    #[derive(Debug, Clone)]
    struct RecordedChat {
        prompt: String,
        cold_header: bool,
        auth_header: Option<String>,
        cached_tokens: u64,
        received_at: std::time::Instant,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum ColdHeaderMode {
        Honour,
        Ignore,
        Reject403,
        /// Mirrors real `http::lockout`: honours `COLD_HEADER: 1` iff `Authorization: Bearer <key>`
        /// matches, otherwise returns HTTP 403.
        RequireAuth(&'static str),
    }

    fn spawn_prefix_caching_sweep_server(
        cold_mode: ColdHeaderMode,
        stats_captures: Vec<u64>,
        chat_delay_ms: u64,
    ) -> (
        std::net::SocketAddr,
        Arc<AtomicBool>,
        Arc<std::sync::Mutex<Vec<RecordedChat>>>,
        std::thread::JoinHandle<()>,
    ) {
        spawn_prefix_caching_sweep_server_opts(cold_mode, true, stats_captures, chat_delay_ms)
    }

    fn spawn_prefix_caching_sweep_server_opts(
        cold_mode: ColdHeaderMode,
        prefix_cache: bool,
        stats_captures: Vec<u64>,
        chat_delay_ms: u64,
    ) -> (
        std::net::SocketAddr,
        Arc<AtomicBool>,
        Arc<std::sync::Mutex<Vec<RecordedChat>>>,
        std::thread::JoinHandle<()>,
    ) {
        spawn_prefix_caching_sweep_server_with_gate(cold_mode, prefix_cache, stats_captures, chat_delay_ms, None)
    }

    fn spawn_prefix_caching_sweep_server_with_gate(
        cold_mode: ColdHeaderMode,
        prefix_cache: bool,
        stats_captures: Vec<u64>,
        chat_delay_ms: u64,
        concurrent_chats: Option<usize>,
    ) -> (
        std::net::SocketAddr,
        Arc<AtomicBool>,
        Arc<std::sync::Mutex<Vec<RecordedChat>>>,
        std::thread::JoinHandle<()>,
    ) {
        use std::collections::HashSet;
        use std::io::{BufRead, BufReader, Read, Write};
        use std::sync::atomic::Ordering;
        use std::sync::Mutex;
        use serde_json::json;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let log = Arc::new(Mutex::new(Vec::<RecordedChat>::new()));
        let cache = Arc::new(Mutex::new(HashSet::<String>::new()));
        let stats_idx = Arc::new(Mutex::new(0usize));
        let chat_arrived = Arc::new(std::sync::Condvar::new());
        let (stop, seen) = (done.clone(), log.clone());
        let server = std::thread::spawn(move || {
            let mut workers = Vec::new();
            while !stop.load(Ordering::Relaxed) {
                let (socket, _) = match listener.accept() {
                    Ok(connection) => connection,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(1)); continue;
                    }
                    Err(e) => panic!("{e}"),
                };
                let seen = seen.clone();
                let cache = cache.clone();
                let stats_idx = stats_idx.clone();
                let chat_arrived = chat_arrived.clone();
                let stats_captures = stats_captures.clone();
                workers.push(std::thread::spawn(move || {
                    let mut socket = socket;
                    socket.set_nonblocking(false).unwrap();
                    socket.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
                    let mut reader = BufReader::new(&mut socket);
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    let path = line.split_whitespace().nth(1).unwrap().to_string();
                    let mut length = 0usize;
                    let mut cold_header = false;
                    let mut auth_header = None;
                    loop {
                        line.clear();
                        reader.read_line(&mut line).unwrap();
                        if line == "\r\n" { break; }
                        let lower = line.to_lowercase();
                        if let Some(value) = lower.strip_prefix("content-length:") {
                            length = value.trim().parse::<usize>().unwrap();
                        }
                        if lower.trim_end() == format!("{}: 1", crate::client::COLD_HEADER) {
                            cold_header = true;
                        }
                        if let Some((name, value)) = line.split_once(':') {
                            if name.eq_ignore_ascii_case("authorization") {
                                auth_header = Some(value.trim().to_string());
                            }
                        }
                    }
                    let mut bytes = vec![0; length];
                    reader.read_exact(&mut bytes).unwrap();
                    let (status, kind, reply) = match path.as_str() {
                        "/v1/models" => (
                            "200 OK",
                            "application/json",
                            json!({"data": [{"id": "mock-model", "max_context_tokens": 8192}]}).to_string(),
                        ),
                        "/v1/bench/prelude" => (
                            "200 OK",
                            "application/json",
                            json!({
                                "schema": crate::prelude::SCHEMA,
                                "complete": true,
                                "server_instance": "mock-instance",
                                "requests": vec![json!({}); crate::prelude::ROUNDS * 3],
                            }).to_string(),
                        ),
                        "/v1/bench/status" => (
                            "200 OK",
                            "application/json",
                            json!({"server_instance": "mock-instance"}).to_string(),
                        ),
                        "/v1/chat/completions" => {
                            let reject = cold_header && match cold_mode {
                                ColdHeaderMode::Reject403 => true,
                                ColdHeaderMode::RequireAuth(expected) => {
                                    auth_header.as_deref() != Some(format!("Bearer {expected}").as_str())
                                }
                                ColdHeaderMode::Honour | ColdHeaderMode::Ignore => false,
                            };
                            if reject {
                                let reply = json!({"error":{"message":"benchmark control requires authorisation"}}).to_string();
                                write!(socket, "HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                                    reply.len()).unwrap();
                                return;
                            }
                            let body: Value = serde_json::from_slice(&bytes).unwrap();
                            let prompt = body["messages"][0]["content"].as_str().unwrap_or("").to_string();
                            let bypass = cold_header && matches!(cold_mode, ColdHeaderMode::Honour | ColdHeaderMode::RequireAuth(_));
                            let cached_tokens = {
                                let mut cached = cache.lock().unwrap();
                                if !prefix_cache || bypass {
                                    0
                                } else if cached.contains(&prompt) {
                                    72
                                } else {
                                    cached.insert(prompt.clone());
                                    0
                                }
                            };
                            {
                                let mut records = seen.lock().unwrap();
                                records.push(RecordedChat {
                                    prompt, cold_header, auth_header, cached_tokens,
                                    received_at: std::time::Instant::now(),
                                });
                                chat_arrived.notify_all();
                            }
                            let first = json!({"choices":[{"delta":{"content":"hello "}}]});
                            let second = json!({"choices":[{"delta":{"content":"world"}, "finish_reason":"stop"}],
                                "usage":{"prompt_tokens":72, "completion_tokens":11,
                                         "prompt_tokens_details":{"cached_tokens":cached_tokens}}});
                            let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                            socket.write_all(header.as_bytes()).unwrap();
                            let c1 = format!("data: {first}\n\n");
                            write!(socket, "{:x}\r\n{c1}\r\n", c1.len()).unwrap();
                            socket.flush().unwrap();
                            // Neither request can finish until every member of this wave has
                            // arrived. A generous watchdog diagnoses accidental serialization.
                            if let Some(count) = concurrent_chats {
                                let (records, _) = chat_arrived.wait_timeout_while(
                                    seen.lock().unwrap(),
                                    std::time::Duration::from_secs(30),
                                    |records| records.len() < count,
                                ).unwrap();
                                assert!(records.len() >= count, "concurrent wave did not arrive");
                            }
                            if chat_delay_ms > 0 {
                                std::thread::sleep(std::time::Duration::from_millis(chat_delay_ms));
                            }
                            let c2 = format!("data: {second}\n\ndata: [DONE]\n\n");
                            write!(socket, "{:x}\r\n{c2}\r\n0\r\n\r\n", c2.len()).unwrap();
                            socket.flush().unwrap();
                            return;
                        }
                        "/v1/bench/probe" => panic!("decode sweep must use streaming /v1/chat/completions, never /v1/bench/probe"),
                        "/v1/stats" => {
                            let mut idx = stats_idx.lock().unwrap();
                            let caps = stats_captures.get(*idx).copied()
                                .unwrap_or_else(|| stats_captures.last().copied().unwrap_or(0));
                            *idx += 1;
                            let body = json!({
                                "graph_captures": caps,
                                "graph_capture_sites": [],
                                "graph_cache": [{"device": 0, "cycles": {"decode": {"captures": caps}},
                                    "update_sites": {}, "epochs": {"completed": [1], "boundary_drains": 0,
                                    "boundary_wait_us": 0, "event_pending_cycles": 0}, "charged": 0}],
                                "graph_missing_variants": []
                            });
                            ("200 OK", "application/json", body.to_string())
                        }
                        "/v1/thermal" => ("200 OK", "application/json", json!({"available": false}).to_string()),
                        _ => ("404 Not Found", "application/json", "{}".into()),
                    };
                    write!(socket, "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                        reply.len()).unwrap();
                }));
            }
            for worker in workers {
                worker.join().unwrap();
            }
        });
        (address, done, log, server)
    }

    #[test]
    fn wave_cold_records_send_offset_before_request_completion_for_concurrent_waves() {
        use std::sync::atomic::Ordering;
        let (addr, done, log, server) = spawn_prefix_caching_sweep_server_with_gate(
            ColdHeaderMode::Honour, true, vec![], 0, Some(2),
        );
        let client = Client::new(&format!("http://{addr}"), None, Default::default());
        let bodies = vec![plain(&client, "prompt-a", 8), plain(&client, "prompt-b", 8)];
        let results: Vec<Timed> = wave_cold(&client, bodies).into_iter().collect::<Result<Vec<_>>>().unwrap();
        done.store(true, Ordering::Relaxed);
        server.join().unwrap();
        assert_eq!(results.len(), 2);
        let start = crate::panels::common::LAST_WAVE_START.get().expect("wave start");
        let seen = log.lock().unwrap();
        assert_eq!(seen.len(), 2);
        for (timed, prompt) in results.iter().zip(["prompt-a", "prompt-b"]) {
            let request = seen.iter().find(|r| r.prompt == prompt).expect("request received");
            // The send offset must precede the server's receipt of the request,
            // independent of how long either thread was descheduled. Both responses
            // are gated on both arrivals, so request completion cannot satisfy this.
            assert!(timed.sent >= 0.0 && timed.sent <= (request.received_at - start).as_secs_f64(),
                "send offset {} was not captured before arrival of {prompt}", timed.sent);
            assert_eq!(timed.chat.content, "hello world");
            assert_eq!(timed.chat.timing.completion_tokens, 11);
            assert_eq!(timed.chat.timing.cached_tokens, 0);
        }
        assert!(seen.iter().all(|r| r.cold_header && r.cached_tokens == 0));
    }

    #[test]
    fn c1_context_warmup_and_attempt0_omit_cold_header_for_keyless_servers_and_enforce_uncached() {
        use std::sync::atomic::Ordering;

        // 1. Keyless server (rejects COLD_HEADER with 403) + default dirty_retries=0:
        //    warm-up and attempt 0 stay on plain `wave` (no COLD_HEADER) and succeed.
        {
            let (addr, done, log, server) = spawn_prefix_caching_sweep_server(ColdHeaderMode::Reject403, vec![0, 0], 5);
            let client = Client::new(&format!("http://{addr}"), None, Default::default());
            let policy = WindowPolicy::default();
            assert_eq!(policy.dirty_retries, 0);
            let mut psi = || CpuPsiReading { total_us: Some(1_000_000), avg10: Some(0.5) };
            let mut hook: OnTimed = None;
            let (pt, _) = measure_with_policy(&client, 1, 1, "c1_context", None, 8, &mut hook, Some((64, 4242)), &policy, &mut psi).unwrap();
            done.store(true, Ordering::Relaxed);
            server.join().unwrap();

            let seen = log.lock().unwrap().clone();
            assert_eq!(seen.len(), 2, "c1_context default: 1 warm + 1 timed attempt");
            assert!(seen.iter().all(|r| !r.cold_header && r.cached_tokens == 0), "{seen:?}");
            assert_eq!(pt.selected_attempt, Some(0));
            assert_eq!(pt.cached_tokens, Some(0));
            assert!(!pt.contaminated);
        }

        // 2. Even when dirty_retries=2 is passed to `measure_with_policy`, a clean attempt 0
        //    of c1_context still omits COLD_HEADER (only retries send it; `run_configured`
        //    enforces an API key up front whenever dirty_retries > 0).
        {
            let (addr, done, log, server) = spawn_prefix_caching_sweep_server(ColdHeaderMode::Reject403, vec![0, 0], 5);
            let client = Client::new(&format!("http://{addr}"), None, Default::default());
            let policy = WindowPolicy { cpu_psi_max_pct: Some(5.0), captures_max: Some(20), dirty_retries: 2, level_repeats: 1 };
            let mut psi = || CpuPsiReading { total_us: Some(1_000_000), avg10: Some(0.5) };
            let mut hook: OnTimed = None;
            let (pt, _) = measure_with_policy(&client, 1, 1, "c1_context", None, 8, &mut hook, Some((64, 4242)), &policy, &mut psi).unwrap();
            done.store(true, Ordering::Relaxed);
            server.join().unwrap();

            let seen = log.lock().unwrap().clone();
            assert_eq!(seen.len(), 2);
            assert!(seen.iter().all(|r| !r.cold_header && r.cached_tokens == 0), "{seen:?}");
            assert_eq!(pt.selected_attempt, Some(0));
            assert!(!pt.contaminated);
        }

        // 3. Even though attempt 0 uses plain `wave`, `uncached` still fails closed if
        //    the server reports cached_tokens > 0 for c1_context attempt 0.
        {
            let (addr, done, _log, server) = spawn_prefix_caching_sweep_server(ColdHeaderMode::Reject403, vec![0, 0], 2);
            let client = Client::new(&format!("http://{addr}"), None, Default::default());
            let prompts = context_prompts(&scope(1, "c1_context"), 64, 4242);
            // Pre-populate only the timed prompt in the server's prefix cache.
            client.chat(plain(&client, &prompts.timed[0], 8), None).unwrap();
            let policy = WindowPolicy::default();
            let mut psi = || CpuPsiReading { total_us: Some(1_000_000), avg10: Some(0.5) };
            let mut hook: OnTimed = None;
            let err = measure_with_policy(&client, 1, 1, "c1_context", None, 8, &mut hook, Some((64, 4242)), &policy, &mut psi)
                .unwrap_err().to_string();
            done.store(true, Ordering::Relaxed);
            server.join().unwrap();
            assert!(err.contains("reported 72 cached tokens"), "{err}");
        }
    }

    #[test]
    fn dirty_retries_stay_cold_on_streaming_path_across_c1_levels_post_load_and_post_load_repeat() {
        use std::sync::atomic::Ordering;
        let policy = WindowPolicy { cpu_psi_max_pct: Some(5.0), captures_max: Some(20), dirty_retries: 2, level_repeats: 1 };

        // 1. c1_context: warm-up and attempt 0 (dirty) use plain streaming `wave` (no COLD_HEADER);
        //    attempt 1 (dirty retry) uses streaming `wave_cold` (COLD_HEADER: 1) on /v1/chat/completions
        //    (never /v1/bench/probe) and enforces cached_tokens == 0.
        {
            let (addr, done, log, server) = spawn_prefix_caching_sweep_server(ColdHeaderMode::Honour, vec![0, 25, 25, 25], 5);
            let client = Client::new(&format!("http://{addr}"), None, Default::default());
            let mut psi = || CpuPsiReading { total_us: Some(1_000_000), avg10: Some(0.5) };
            let mut hook: OnTimed = None;
            let (pt, _) = measure_with_policy(&client, 1, 1, "c1_context", None, 8, &mut hook, Some((64, 4242)), &policy, &mut psi).unwrap();
            done.store(true, Ordering::Relaxed);
            server.join().unwrap();

            let seen = log.lock().unwrap().clone();
            assert_eq!(seen.len(), 3, "c1_context: 1 warm + 2 timed attempts");
            assert!(!seen[0].cold_header && seen[0].cached_tokens == 0, "c1 warm-up omits COLD_HEADER: {seen:?}");
            assert!(!seen[1].cold_header && seen[1].cached_tokens == 0, "c1 attempt 0 omits COLD_HEADER: {seen:?}");
            assert!(seen[2].cold_header && seen[2].cached_tokens == 0, "c1 dirty retry sends COLD_HEADER: {seen:?}");
            assert_eq!(seen[1].prompt, seen[2].prompt);
            assert_eq!(pt.selected_attempt, Some(1));
            assert_eq!(pt.cached_tokens, Some(0));
            assert!(!pt.contaminated);
        }

        // 2. Non-C1 levels C4: attempt 0 caches all 4 prompts on the server and is dirty;
        //    attempt 1 re-sends the exact same 4 prompts concurrently with COLD_HEADER -> 0 cached tokens.
        {
            let (addr, done, log, server) = spawn_prefix_caching_sweep_server(ColdHeaderMode::Honour, vec![0, 25, 25, 25], 5);
            let client = Client::new(&format!("http://{addr}"), None, Default::default());
            let mut psi = || CpuPsiReading { total_us: Some(1_000_000), avg10: Some(0.5) };
            let mut hook: OnTimed = None;
            let (pt, _) = measure_with_policy(&client, 1, 4, "levels", None, 8, &mut hook, None, &policy, &mut psi).unwrap();
            done.store(true, Ordering::Relaxed);
            server.join().unwrap();

            let seen = log.lock().unwrap().clone();
            assert_eq!(seen.len(), 12, "C4: 4 warm + 4 attempt0 + 4 attempt1");
            assert!(seen[..8].iter().all(|r| !r.cold_header && r.cached_tokens == 0), "warm & attempt0 non-cold");
            assert!(seen[8..12].iter().all(|r| r.cold_header && r.cached_tokens == 0), "attempt1 retry must be cold");
            let mut a0_prompts: Vec<_> = seen[4..8].iter().map(|r| r.prompt.clone()).collect();
            let mut a1_prompts: Vec<_> = seen[8..12].iter().map(|r| r.prompt.clone()).collect();
            a0_prompts.sort();
            a1_prompts.sort();
            assert_eq!(a0_prompts, a1_prompts, "C4 retry must re-send identical prompts");
            assert_eq!(pt.selected_attempt, Some(1));
            assert!(!pt.contaminated);
            assert_eq!(pt.prompt_sha256, pt.attempts[0].prompt_sha256);
            assert_eq!(pt.output_sha256, pt.attempts[0].output_sha256);
            assert!(pt.requests.iter().all(|r| r.cached_tokens == 0));
        }

        // 3. post_load AND post_load_repeat: attempt 0 caches the prompt and is dirty;
        //    attempt 1 sends COLD_HEADER, reports cached_tokens == 0, and passes `uncached`.
        for (phase, with_repeat) in [("post_load", false), ("post_load_repeat", true)] {
            let (addr, done, log, server) = spawn_prefix_caching_sweep_server(ColdHeaderMode::Honour, vec![0, 25, 25, 25], 5);
            let client = Client::new(&format!("http://{addr}"), None, Default::default());
            let mut psi = || CpuPsiReading { total_us: Some(1_000_000), avg10: Some(0.5) };
            let mut hook: OnTimed = None;
            let rep_prompts = Prompts::fixed(&scope(1, "levels"), 1);
            let repeat = with_repeat.then_some(&rep_prompts);
            let (pt, _) = measure_with_policy(&client, 1, 1, phase, repeat, 8, &mut hook, None, &policy, &mut psi).unwrap();
            done.store(true, Ordering::Relaxed);
            server.join().unwrap();

            let seen = log.lock().unwrap().clone();
            assert_eq!(seen.len(), 3, "{phase}: 1 warm + 2 timed attempts");
            assert!(!seen[0].cold_header && seen[0].cached_tokens == 0);
            assert!(!seen[1].cold_header && seen[1].cached_tokens == 0);
            assert!(seen[2].cold_header && seen[2].cached_tokens == 0);
            assert_eq!(seen[1].prompt, seen[2].prompt);
            assert_eq!(pt.selected_attempt, Some(1));
            assert!(!pt.contaminated);
        }
    }

    #[test]
    fn dirty_retry_fails_closed_when_server_ignores_cold_header_and_returns_cached_tokens() {
        use std::sync::atomic::Ordering;
        let policy = WindowPolicy { cpu_psi_max_pct: Some(5.0), captures_max: Some(20), dirty_retries: 2, level_repeats: 1 };
        let rep_prompts = Prompts::fixed(&scope(1, "levels"), 1);

        for (c, phase, repeat, c1) in [
            (4usize, "levels", None, None),
            (1usize, "post_load", None, None),
            (1usize, "post_load_repeat", Some(&rep_prompts), None),
            (1usize, "c1_context", None, Some((64u64, 4242u64))),
        ] {
            let (addr, done, _log, server) = spawn_prefix_caching_sweep_server(ColdHeaderMode::Ignore, vec![0, 25, 25, 25], 2);
            let client = Client::new(&format!("http://{addr}"), None, Default::default());
            let mut psi = || CpuPsiReading { total_us: Some(1_000_000), avg10: Some(0.5) };
            let mut hook: OnTimed = None;
            let err = measure_with_policy(&client, 1, c, phase, repeat, 8, &mut hook, c1, &policy, &mut psi)
                .unwrap_err().to_string();
            done.store(true, Ordering::Relaxed);
            server.join().unwrap();
            assert!(err.contains("dirty retry attempt 1 reported 72 cached tokens"), "{phase} C{c}: {err}");
        }
    }

    #[test]
    fn cold_auth_fails_closed_before_any_http_request_when_api_key_missing() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Counting TCP listener: any attempted HTTP connection increments `hits`.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let done = Arc::new(AtomicBool::new(false));
        let hits = Arc::new(AtomicUsize::new(0));
        let (stop, counter) = (done.clone(), hits.clone());
        let acceptor = std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((_socket, _)) => { counter.fetch_add(1, Ordering::SeqCst); }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    Err(e) => panic!("{e}"),
                }
            }
        });

        let retry_policy = WindowPolicy { dirty_retries: 1, level_repeats: 1, ..WindowPolicy::default() };
        let err = run_concurrency_windowed_with_policy(
            &url, None, 1, &[1], false, false, &[], &PrefillOptions::default(), false, 8,
            None, &Default::default(), &retry_policy,
        ).unwrap_err().to_string();
        assert!(err.contains("--api-key") && err.contains(crate::client::COLD_HEADER) && err.contains("dirty_retries=1"), "{err}");

        let prefill_retry_policy = WindowPolicy { dirty_retries: 2, level_repeats: 1, ..WindowPolicy::default() };
        let err = run_concurrency_windowed_with_policy(
            &url, None, 1, &[], false, false, &[512], &PrefillOptions::default(), false, 8,
            None, &Default::default(), &prefill_retry_policy,
        ).unwrap_err().to_string();
        assert!(err.contains("--api-key") && err.contains(crate::client::COLD_HEADER) && err.contains("dirty_retries=2"), "{err}");

        let c1_opts = C1Options { contexts: vec![64], seeds: vec![4242] };
        let err = run_c1_windowed_with_policy(&url, None, 1, &c1_opts, false, 8, None, &retry_policy)
            .unwrap_err().to_string();
        assert!(err.contains("--api-key") && err.contains(crate::client::COLD_HEADER) && err.contains("dirty_retries=1"), "{err}");

        // post_load_repeat + level_repeats > 1 with dirty_retries == 0 still sends COLD_HEADER on repeat_idx > 0.
        let repeat_policy = WindowPolicy { dirty_retries: 0, level_repeats: 2, ..WindowPolicy::default() };
        let err = run_concurrency_windowed_with_policy(
            &url, None, 1, &[1, 4], true, true, &[], &PrefillOptions::default(), false, 8,
            None, &Default::default(), &repeat_policy,
        ).unwrap_err().to_string();
        assert!(err.contains("--api-key") && err.contains(crate::client::COLD_HEADER)
            && err.contains("post_load_repeat with level_repeats=2"), "{err}");

        // Both triggers present: both are named in the error.
        let both_policy = WindowPolicy { dirty_retries: 2, level_repeats: 3, ..WindowPolicy::default() };
        let err = run_concurrency_windowed_with_policy(
            &url, None, 1, &[1, 4], true, true, &[], &PrefillOptions::default(), false, 8,
            None, &Default::default(), &both_policy,
        ).unwrap_err().to_string();
        assert!(err.contains("--api-key") && err.contains(crate::client::COLD_HEADER)
            && err.contains("dirty_retries=2") && err.contains("post_load_repeat with level_repeats=3"), "{err}");

        done.store(true, Ordering::Relaxed);
        acceptor.join().unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 0, "fail-closed auth check must fire before any HTTP request");
    }

    #[test]
    fn c1_sweep_with_level_repeats_gt_1_fails_closed_before_any_http_request() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Counting TCP listener: any attempted HTTP connection increments `hits`.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let done = Arc::new(AtomicBool::new(false));
        let hits = Arc::new(AtomicUsize::new(0));
        let (stop, counter) = (done.clone(), hits.clone());
        let acceptor = std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((_socket, _)) => { counter.fetch_add(1, Ordering::SeqCst); }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    Err(e) => panic!("{e}"),
                }
            }
        });

        let c1_opts = C1Options { contexts: vec![64], seeds: vec![4242] };
        for (api_key, policy) in [
            (Some("test-key"), WindowPolicy { dirty_retries: 0, level_repeats: 3, ..WindowPolicy::default() }),
            (None, WindowPolicy { dirty_retries: 0, level_repeats: 3, ..WindowPolicy::default() }),
            (Some("test-key"), WindowPolicy { dirty_retries: 2, level_repeats: 2, ..WindowPolicy::default() }),
        ] {
            let err = run_c1_windowed_with_policy(&url, api_key, 1, &c1_opts, false, 8, None, &policy)
                .unwrap_err().to_string();
            assert!(
                err.contains("level_repeats > 1") && err.contains("sweep_c1")
                    && err.contains(&format!("level_repeats={}", policy.level_repeats)),
                "{err}",
            );
        }

        // Prefill-only sweep with level_repeats > 1 also fails closed before any HTTP request.
        let prefill_repeat_policy = WindowPolicy { dirty_retries: 0, level_repeats: 2, ..WindowPolicy::default() };
        let err = run_concurrency_windowed_with_policy(
            &url, Some("test-key"), 1, &[], false, false, &[512], &PrefillOptions::default(), false, 8,
            None, &Default::default(), &prefill_repeat_policy,
        ).unwrap_err().to_string();
        assert!(err.contains("level_repeats > 1") && err.contains("non-empty levels"), "{err}");

        // Direct measure_with_policy also refuses c1 + level_repeats > 1 instead of silently clamping.
        let client = Client::new(&url, None, Default::default());
        let mut psi = || CpuPsiReading { total_us: Some(1_000_000), avg10: Some(0.5) };
        let mut hook: OnTimed = None;
        let err = measure_with_policy(
            &client, 1, 1, "c1_context", None, 8, &mut hook, Some((64, 4242)), &prefill_repeat_policy, &mut psi,
        ).unwrap_err().to_string();
        assert!(err.contains("level_repeats > 1") && err.contains("sweep_c1"), "{err}");

        done.store(true, Ordering::Relaxed);
        acceptor.join().unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 0, "fail-closed sweep_c1 level_repeats check must fire before any HTTP request");
    }

    #[test]
    fn keyless_sweeps_without_cold_header_succeed_and_authorised_sweeps_send_cold_header() {
        use std::sync::atomic::Ordering;

        // 1. Keyless c1_context with dirty_retries == 0 succeeds against a server rejecting COLD_HEADER with 403.
        {
            let (addr, done, log, server) = spawn_prefix_caching_sweep_server(ColdHeaderMode::Reject403, vec![0, 0], 2);
            let policy = WindowPolicy { cpu_psi_max_pct: None, captures_max: Some(20), dirty_retries: 0, level_repeats: 1 };
            let c1 = C1Options { contexts: vec![64], seeds: vec![4242] };
            let sweep = run_c1_windowed_with_policy(&format!("http://{addr}"), None, 1, &c1, false, 8, None, &policy).unwrap();
            done.store(true, Ordering::Relaxed);
            server.join().unwrap();
            assert_eq!(sweep.points.len(), 1);
            assert_eq!(sweep.points[0].phase, "c1_context");
            let seen = log.lock().unwrap();
            assert_eq!(seen.len(), 2);
            assert!(seen.iter().all(|r| !r.cold_header && r.auth_header.is_none() && r.cached_tokens == 0), "{seen:?}");
        }

        // 2. Keyless levels + post_load (post_load_repeat == false) with level_repeats == 3 and dirty_retries == 0
        //    succeeds without ever sending COLD_HEADER.
        {
            let (addr, done, log, server) = spawn_prefix_caching_sweep_server(ColdHeaderMode::Reject403, vec![0], 2);
            let policy = WindowPolicy { cpu_psi_max_pct: None, captures_max: Some(20), dirty_retries: 0, level_repeats: 3 };
            let sweep = run_concurrency_windowed_with_policy(
                &format!("http://{addr}"), None, 1, &[1, 2], true, false, &[], &PrefillOptions::default(),
                false, 8, None, &Default::default(), &policy,
            ).unwrap();
            done.store(true, Ordering::Relaxed);
            server.join().unwrap();
            assert_eq!(sweep.points.len(), 3);
            assert!(sweep.points.iter().all(|p| p.windows.len() == 3 && !p.contaminated));
            let seen = log.lock().unwrap();
            assert!(seen.iter().all(|r| !r.cold_header && r.auth_header.is_none()), "{seen:?}");
        }

        // 3. Keyless post_load_repeat with level_repeats == 1 and dirty_retries == 0 succeeds
        //    on a keyless PREFIX_CACHE_ENTRIES=0 server without sending COLD_HEADER.
        {
            let (addr, done, log, server) = spawn_prefix_caching_sweep_server_opts(ColdHeaderMode::Reject403, false, vec![0], 2);
            let policy = WindowPolicy { cpu_psi_max_pct: None, captures_max: Some(20), dirty_retries: 0, level_repeats: 1 };
            let sweep = run_concurrency_windowed_with_policy(
                &format!("http://{addr}"), None, 1, &[1], true, true, &[], &PrefillOptions::default(),
                false, 8, None, &Default::default(), &policy,
            ).unwrap();
            done.store(true, Ordering::Relaxed);
            server.join().unwrap();
            assert_eq!(sweep.points.len(), 2);
            assert_eq!(sweep.points[1].phase, "post_load_repeat");
            let seen = log.lock().unwrap();
            assert_eq!(seen.len(), 4, "levels(warm+timed) + post_load_repeat(warm+timed)");
            assert!(seen.iter().all(|r| !r.cold_header && r.auth_header.is_none()), "{seen:?}");
        }

        // 4. Authorised post_load_repeat with level_repeats == 2 sends COLD_HEADER + Bearer key on repeat 1.
        {
            let (addr, done, log, server) = spawn_prefix_caching_sweep_server_opts(
                ColdHeaderMode::RequireAuth("test-key"), false, vec![0], 2,
            );
            let policy = WindowPolicy { cpu_psi_max_pct: None, captures_max: Some(20), dirty_retries: 0, level_repeats: 2 };
            let sweep = run_concurrency_windowed_with_policy(
                &format!("http://{addr}"), Some("test-key"), 1, &[1], true, true, &[], &PrefillOptions::default(),
                false, 8, None, &Default::default(), &policy,
            ).unwrap();
            done.store(true, Ordering::Relaxed);
            server.join().unwrap();
            assert_eq!(sweep.points.len(), 2);
            assert_eq!(sweep.points[1].phase, "post_load_repeat");
            assert_eq!(sweep.points[1].windows.len(), 2);
            let seen = log.lock().unwrap();
            // levels: warm + r0 + r1 (3); post_load_repeat: warm + r0 + r1(cold) (3)
            assert_eq!(seen.len(), 6);
            assert!(seen[..5].iter().all(|r| !r.cold_header), "{seen:?}");
            assert!(seen[5].cold_header && seen[5].auth_header.as_deref() == Some("Bearer test-key"), "{seen:?}");
        }

        // 5. Authorised dirty_retries > 0 on levels and c1_context sends COLD_HEADER + Bearer key on retries.
        {
            let (addr, done, log, server) = spawn_prefix_caching_sweep_server(
                ColdHeaderMode::RequireAuth("test-key"), vec![0, 25, 25, 25], 2,
            );
            let policy = WindowPolicy { cpu_psi_max_pct: None, captures_max: Some(20), dirty_retries: 2, level_repeats: 1 };
            let sweep = run_concurrency_windowed_with_policy(
                &format!("http://{addr}"), Some("test-key"), 1, &[2], false, false, &[], &PrefillOptions::default(),
                false, 8, None, &Default::default(), &policy,
            ).unwrap();
            done.store(true, Ordering::Relaxed);
            server.join().unwrap();
            assert_eq!(sweep.points.len(), 1);
            assert_eq!(sweep.points[0].selected_attempt, Some(1));
            assert!(!sweep.points[0].contaminated);
            let seen = log.lock().unwrap();
            assert_eq!(seen.len(), 6, "C2: 2 warm + 2 attempt0 + 2 cold retry");
            assert!(seen[..4].iter().all(|r| !r.cold_header), "{seen:?}");
            assert!(seen[4..6].iter().all(|r| r.cold_header && r.auth_header.as_deref() == Some("Bearer test-key")
                && r.cached_tokens == 0), "{seen:?}");
        }
        {
            let (addr, done, log, server) = spawn_prefix_caching_sweep_server(
                ColdHeaderMode::RequireAuth("test-key"), vec![0, 25, 25, 25], 2,
            );
            let policy = WindowPolicy { cpu_psi_max_pct: None, captures_max: Some(20), dirty_retries: 2, level_repeats: 1 };
            let c1 = C1Options { contexts: vec![64], seeds: vec![4242] };
            let sweep = run_c1_windowed_with_policy(
                &format!("http://{addr}"), Some("test-key"), 1, &c1, false, 8, None, &policy,
            ).unwrap();
            done.store(true, Ordering::Relaxed);
            server.join().unwrap();
            assert_eq!(sweep.points.len(), 1);
            assert_eq!(sweep.points[0].selected_attempt, Some(1));
            assert!(!sweep.points[0].contaminated);
            let seen = log.lock().unwrap();
            assert_eq!(seen.len(), 3, "c1_context: 1 warm + 1 attempt0 + 1 cold retry");
            assert!(!seen[0].cold_header && !seen[1].cold_header, "{seen:?}");
            assert!(seen[2].cold_header && seen[2].auth_header.as_deref() == Some("Bearer test-key")
                && seen[2].cached_tokens == 0, "{seen:?}");
        }
    }
}
