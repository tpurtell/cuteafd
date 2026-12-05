//! A client-side code-decode sweep at chosen concurrency levels, run by
//! `cuteafd bench smoke` against a launched server after (or instead of) its
//! profile: one untimed warm wave and one measured wave per level, in the
//! order given, then optionally C1 again ("post-load C1": single-stream decode
//! after the widest level has filled workspaces, graphs and pools, which the
//! draft-policy gates read). It runs in the driver's own binary, so both arms
//! of an A/B measure the same workload whatever their server builds contain.
use crate::client::Client;
use crate::panels::common::{aggregate, expert_usage_interval, graph_interval, mapped_interval, median, phase_counters, plain, wave, Timed};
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
            let fabric = sweep.points.iter_mut().filter_map(|p| p.fabric.as_mut())
                .chain(sweep.prefill.iter_mut().filter_map(|p| p.fabric.as_mut()));
            for phase in fabric {
                if let Some(name) = phase["name"].as_str().map(|name| format!("pass{pass}/{name}")) {
                    phase["name"] = Value::String(name);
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

    /// Fabric phases of every pass's timed points.
    pub fn fabric_phases(&self) -> Vec<crate::fabric::Phase> {
        self.each_pass().into_iter().flat_map(|sweep| sweep.points.iter().filter_map(|p| p.fabric.as_ref())
            .chain(sweep.prefill.iter().filter_map(|p| p.fabric.as_ref())))
            .filter_map(|p| serde_json::from_value::<crate::fabric::Phase>(p.clone()).ok()).collect()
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
fn sustained_point(client: &Client, c: usize, concurrency: &crate::sustained::Options, tokens: u64) -> Result<Point> {
    let thermal_mark = client.thermal_mark();
    let fabric_mark = client.fabric_mark();
    let counters = phase_counters(client);
    // The thermal clock at a local instant: the mark's `now_s` paired with the
    // instant its reply arrived (off by at most that request's latency).
    let clock = client.thermal_mark().map(|now| (now, std::time::Instant::now()));
    let (window, origin) = crate::sustained::run_timed(client, c, concurrency, tokens)?;
    let steady = clock.and_then(|(now, at)| {
        let zero = now + origin.checked_duration_since(at)?.as_secs_f64();
        client.thermal_between(zero + window.start_s, zero + window.end_s)
    });
    let after = phase_counters(client);
    let thermal = client.thermal_since(thermal_mark);
    Ok(Point { c, phase: "sustained".into(), aggregate_tok_s: window.tok_s(),
        per_request_tok_s: window.per_request_tok_s(), ttft_s: window.ttft_s(),
        throttle: crate::throttle::of(steady.as_ref()), thermal,
        fabric: client.fabric_since(fabric_mark, &format!("sustained/c{c}"), true).map(|p| serde_json::json!(p)),
        mapped_tables: mapped_interval(&counters.mapped_tables, &after.mapped_tables),
        expert_usage: expert_usage_interval(counters.expert_usage.as_ref(), after.expert_usage.as_ref()),
        graph: graph_interval(counters.graph.as_ref(), after.graph.as_ref()),
        sustained: Some(window), ..Point::default() })
}

/// Measures concurrency `c` in pass `pass`; `repeat` re-sends those prompts instead of
/// this phase's own fixed ones. Returns the point and the prompts used.
#[allow(clippy::too_many_arguments)]
fn measure(client: &Client, pass: u32, c: usize, phase: &str, repeat: Option<&Prompts>, tokens: u64, on_timed: &mut OnTimed,
    c1: Option<(u64, u64)>) -> Result<(Point, Prompts)> {
    let scope = scope(pass, phase);
    let prompts = c1.map(|(context, seed)| context_prompts(&scope, context, seed))
        .or_else(|| repeat.cloned()).unwrap_or_else(|| Prompts::fixed(&scope, c));
    let batch = |texts: &[String]| -> Vec<Result<Timed>> {
        wave(client, texts.iter().map(|text| plain(client, text, tokens)).collect())
    };
    // A repeat only means something if nothing came from the prefix cache.
    let uncached = |results: Vec<Result<Timed>>| -> Result<Vec<Result<Timed>>> {
        if repeat.is_some() || c1.is_some() {
            if let Some(hit) = results.iter().flatten().map(|r| r.chat.timing.cached_tokens).find(|&n| n > 0) {
                bail!("C{c} {phase}: a repeated request reported {hit} cached tokens; cold/repeated measurements require zero prefix-cache reuse");
            }
        }
        Ok(results)
    };
    // Prime each width first: graphs, workspaces and mapped tables.
    uncached(batch(&prompts.warm))?.into_iter().collect::<Result<Vec<_>>>().with_context(|| format!("C{c} warm-up"))?;
    timed(on_timed)?;
    let mark = client.thermal_mark();
    let fabric_mark = client.fabric_mark();
    let counters = phase_counters(client);
    let before = c1.and_then(|_| client.decode_counters());
    // The throttle verdict's own bounds hug the timed wave: the broad `thermal`
    // window above also spans the fabric and counter queries around it.
    let timed_mark = client.thermal_mark();
    let timed_results = batch(&prompts.timed);
    let timed_thermal = client.thermal_since(timed_mark);
    let results = uncached(timed_results)?;
    let draft_counters = draft_delta(before.as_ref(), c1.and_then(|_| client.decode_counters()).as_ref());
    let after = phase_counters(client);
    let mapped_tables = mapped_interval(&counters.mapped_tables, &after.mapped_tables);
    let expert_usage = expert_usage_interval(counters.expert_usage.as_ref(), after.expert_usage.as_ref());
    let graph = graph_interval(counters.graph.as_ref(), after.graph.as_ref());
    let fabric = client.fabric_since(fabric_mark, &format!("{phase}/c{c}"), true).map(|p| serde_json::json!(p));
    let thermal = client.thermal_since(mark);
    let errors = results.iter().filter(|r| r.is_err()).count();
    let ok: Vec<Timed> = results.into_iter().filter_map(Result::ok).collect();
    if ok.is_empty() {
        bail!("C{c} {phase}: every request failed");
    }
    let mut per: Vec<f64> = ok.iter().map(|r| r.chat.timing.decode_tok_s()).collect();
    let mut ttft: Vec<f64> = ok.iter().map(|r| r.chat.timing.ttft_s).collect();
    let point = Point { c, requests: ok.iter().map(|r| r.chat.timing.clone()).collect(), phase: phase.into(), aggregate_tok_s: aggregate(&ok), per_request_tok_s: median(&mut per),
        ttft_s: median(&mut ttft), errors, throttle: crate::throttle::of(timed_thermal.as_ref()), thermal, fabric, mapped_tables, expert_usage, graph,
        context: c1.map(|x| x.0), seed: c1.map(|x| x.1),
        prompt_sha256: Some(crate::text::prompts_sha256(&prompts.timed)),
        prompt_tokens: c1.map(|_| ok[0].chat.timing.prompt_tokens),
        cached_tokens: c1.map(|_| ok[0].chat.timing.cached_tokens), draft_counters, sustained: None };
    Ok((point, prompts))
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

/// Cold prefill at each length: fit tokens per reference token from two short
/// requests as an initial estimate, then size exactly through the served tokenizer.
/// Per length one untimed warm request and one measured request
/// with a fresh prefix (it must reuse no cached tokens). With `options.repeat`
/// the measured request re-sends the warm-up's corpus behind a fresh nonce;
/// with `options.purge` the purge runs before the warm-up and again before the
/// measured request, so both start from the same cold state.
fn prefill(client: &Client, lengths: &[u64], max_context: u64, options: &PrefillOptions, on_timed: &mut OnTimed,
    skipped: &mut Vec<crate::report::SkippedPrefill>)
    -> Result<Vec<PrefillPoint>> {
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
        purge().with_context(|| format!("{length}-token prefill purge before the timed request"))?;
        let mark = client.thermal_mark();
        let fabric_mark = client.fabric_mark();
        let counters = phase_counters(client);
        let chat = client.chat(plain(client, &timed_text.text, 1),
            Some(cuteafd_api::openai::probe::ProbeSpec { cold: true, ..Default::default() }))
            .with_context(|| format!("{length}-token prefill"))?;
        let after = phase_counters(client);
        let mapped_tables = mapped_interval(&counters.mapped_tables, &after.mapped_tables);
        let expert_usage = expert_usage_interval(counters.expert_usage.as_ref(), after.expert_usage.as_ref());
        let graph = graph_interval(counters.graph.as_ref(), after.graph.as_ref());
        let thermal = client.thermal_since(mark);
        let fabric = client.fabric_since(fabric_mark, &format!("prefill/{length}"), true).map(|p| serde_json::json!(p));
        let t = chat.timing;
        anyhow::ensure!(t.cached_tokens == 0, "{length}-token cold prefill reused {} cached tokens", t.cached_tokens);
        crate::prefill::validate(timed_text.tokens, t.prompt_tokens)?;
        points.push(PrefillPoint { length, label: (length == tail).then(|| "8K w/tail".into()),
            shape: Some(crate::prefill::shape(t.prompt_tokens, unit)), prompt_tokens: t.prompt_tokens, tok_s: t.prefill_tok_s(), ttft_s: t.ttft_s,
            idle_seconds: options.idle_seconds, thermal, fabric, mapped_tables, expert_usage, graph });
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
        prefill_options, fabric, tokens, on_timed, None, &Default::default())
}

/// Ordinary sweep plus separate sustained points, configured like the server panel.
/// `pass` is this sweep's 1-based same-server pass: it scopes the fixed decode prompts.
#[allow(clippy::too_many_arguments)]
pub fn run_concurrency_windowed(url: &str, api_key: Option<&str>, pass: u32, levels: &[usize], post_load_c1: bool,
    post_load_repeat: bool, prefill_lengths: &[u64], prefill_options: &PrefillOptions, fabric: bool, tokens: u64,
    on_timed: OnTimed, options: &crate::sustained::Options) -> Result<Sweep> {
    run_configured(url, api_key, pass, levels, post_load_c1, post_load_repeat, prefill_lengths,
        prefill_options, fabric, tokens, on_timed, None, options)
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
    options.validate()?;
    run_configured(url, api_key, pass, &[1], false, false, &[], &PrefillOptions::default(),
        fabric, tokens, on_timed, Some(options), &Default::default())
}

#[allow(clippy::too_many_arguments)]
fn run_configured(url: &str, api_key: Option<&str>, pass: u32, levels: &[usize], post_load_c1: bool,
    post_load_repeat: bool, prefill_lengths: &[u64], prefill_options: &PrefillOptions, fabric: bool, tokens: u64,
    mut on_timed: OnTimed, c1: Option<&C1Options>, concurrency: &crate::sustained::Options) -> Result<Sweep> {
    if tokens > MAX_TOKENS {
        bail!("sweep tokens must be {OMIT_TOKENS} (omit max_tokens) or 1..={MAX_TOKENS}, got {tokens}");
    }
    prefill_options.idle_duration()?;
    check_scope(pass, levels)?;
    if post_load_repeat && !(post_load_c1 && levels.contains(&1)) {
        bail!("post_load_repeat needs post_load_c1 and a levels list that includes 1 (it replays the levels C1)");
    }
    let key = api_key.map(cuteafd_api::openai::auth::ApiKey::new).transpose().map_err(anyhow::Error::msg)?;
    let mut client = Client::new(url, None, Arc::new(AtomicBool::new(false))).with_api_key(key).with_fabric(fabric);
    let _subscription = client.fabric_subscription();
    let record = client.discover().context("sweep: /v1/models")?;
    let prelude = client.warm_prelude(if tokens == 0 { TOKENS } else { tokens })?;
    let mut sweep = Sweep { prompt_content: Some(crate::text::PROMPT_CONTENT.into()),
        decode_prompts: Some(crate::text::DECODE_PROMPTS.into()), prelude: Some(prelude), ..Sweep::default() };
    if !prefill_lengths.is_empty() {
        let max_context = record["max_context_tokens"].as_u64().unwrap_or(8192);
        let mark = client.thermal_mark();
        sweep.prefill = prefill(&client, prefill_lengths, max_context, prefill_options, &mut on_timed, &mut sweep.skipped_prefill)?;
        if let Some(window) = client.thermal_since(mark) { sweep.thermal.insert("prefill".into(), window); }
    }
    let mark = client.thermal_mark();
    let mut c1_prompts = None;
    if let Some(options) = c1 {
        for &context in &options.contexts {
            for &seed in &options.seeds {
                sweep.points.push(measure(&client, pass, 1, "c1_context", None, tokens, &mut on_timed,
                    Some((context, seed)))?.0);
            }
        }
    }
    for &c in levels.iter().filter(|_| c1.is_none()) {
        let (point, prompts) = measure(&client, pass, c, "levels", None, tokens, &mut on_timed, None)?;
        if c == 1 && post_load_repeat { c1_prompts = Some(prompts); }
        sweep.points.push(point);
    }
    if post_load_c1 {
        let (phase, repeat) = if post_load_repeat { ("post_load_repeat", c1_prompts.as_ref()) } else { ("post_load", None) };
        sweep.points.push(measure(&client, pass, 1, phase, repeat, tokens, &mut on_timed, None)?.0);
    }
    // Preserve the closed points' nonce sequence and post-load state by running
    // all sustained points afterward, not between existing measurements.
    if concurrency.sustained {
        for &c in levels.iter().filter(|_| c1.is_none()) {
            client.check()?;
            sweep.points.push(sustained_point(&client, c, concurrency, tokens)?);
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
        let point = sustained_point(&client, 1, &options, 8).unwrap();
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
            listener.set_nonblocking(true).unwrap();
            let address = listener.local_addr().unwrap();
            let done = Arc::new(AtomicBool::new(false));
            let stop = done.clone();
            let server = std::thread::spawn(move || {
                let mut chats = 0;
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
                    let count = || {
                        let n = 17 + chat_body["messages"][0]["content"].as_str().unwrap().chars().count() as u64 / 3;
                        if mismatch_at.is_none() && n >= 8296 { n + 1 } else { n }
                    };
                    let (kind, reply) = match path.as_str() {
                        "/v1/bench/count_tokens" => ("application/json", json!({"input_tokens": count(), "exact_token_count": true}).to_string()),
                        "/v1/bench/status" => ("application/json", json!({"settings":[{
                            "name":"prefill-units", "value":"2752", "source":"resolved"
                        }]}).to_string()),
                        "/v1/chat/completions" => {
                            chats += 1;
                            assert_eq!(body["stream"], true);
                            let actual = count();
                            if (3..=4).contains(&chats) { assert_eq!(actual, crate::prefill::CARD_TOKENS); }
                            let reported = if Some(chats) == mismatch_at { 8310 } else { actual };
                            let event = json!({"choices":[{"delta":{"content":"OK"}, "finish_reason":"stop"}],
                                "usage":{"prompt_tokens":reported, "completion_tokens":1}});
                            ("text/event-stream", format!("data: {event}\n\ndata: [DONE]\n\n"))
                        }
                        "/v1/bench/probe" => {
                            chats += 1;
                            assert_eq!(body["spec"]["cold"], true);
                            let actual = count();
                            if (3..=4).contains(&chats) { assert_eq!(actual, crate::prefill::CARD_TOKENS); }
                            let reported = if Some(chats) == mismatch_at { 8310 } else { actual };
                            let chat = crate::client::Chat { timing: crate::report::StreamTiming {
                                prompt_tokens: reported, completion_tokens: 1, ..Default::default()
                            }, ..Default::default() };
                            ("application/json", serde_json::to_string(&chat).unwrap())
                        }
                        "/v1/stats" | "/v1/thermal" => ("application/json", "{}".into()),
                        _ => panic!("unexpected request {path}"),
                    };
                    write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}", reply.len()).unwrap();
                }
                chats
            });
            let client = Client::new(&format!("http://{address}"), None, Default::default());
            let mut hook: OnTimed = None;
            let mut skipped = Vec::new();
            let result = prefill(&client, &[crate::prefill::CARD_TOKENS], 32768,
                &PrefillOptions::default(), &mut hook, &mut skipped);
            if let Some(mismatch_at) = mismatch_at {
                done.store(true, Ordering::Relaxed);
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
                done.store(true, Ordering::Relaxed);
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
}
