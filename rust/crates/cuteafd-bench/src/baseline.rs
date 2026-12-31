//! The mandatory baseline: the basic card (C1 decode on code, prose and JSON
//! with thinking off; C1 code and C4/C8/C16 aggregate tok/s with a distinct prompt per stream; 8K prefill rate
//! and TTFT) and quick quality (logit
//! fidelity against eight sealed published windows, prefix-cache restore exactness,
//! lossless speculation, chat-template round trip, C1 vs C4 divergence).
//! Budgeted to about three minutes so Release smoke fits five with the load.
//! C1 reuses the code measurement; wider levels use short warmed waves, within admission.
use crate::client::{Chat, Client};
use crate::panels::{common, speed, Progress, Rates};
use crate::report::{
    now_rfc3339, BasicCard, Baseline, Check, CheckStatus, ConcurrentRate, ConcurrentTiming, ContentRate,
    PrefillRate, Quality, ServerInfo, StreamTiming,
};
use crate::text::{corpus, nonce};
use anyhow::{Context, Result};
use cuteafd_api::openai::probe::{ProbeRecord, ProbeSpec};
use serde_json::{json, Value};
use std::time::Instant;

/// Decode tokens per content type.
const DECODE_TOKENS: u64 = 320;
/// Short waves keep the mandatory scaling sweep within the smoke budget.
const SWEEP_TOKENS: u64 = 160;
/// Output limit of the template check's replies.
const REPLY_TOKENS: u64 = 2048;
/// The prefill case's prompt length.
const PREFILL_TOKENS: u64 = crate::prefill::CARD_TOKENS;

pub const CONTENT: [(&str, &str); 3] = [
    ("code", "Write a complete Python module that implements a thread-safe LRU cache with per-entry TTL expiry, \
        a background janitor thread, hit/miss statistics and a full pytest test suite. Output only the code."),
    ("prose", "Write a long, richly detailed short story about a lighthouse keeper on a remote northern island \
        who finds a message in a bottle that seems to predict the weather. Use vivid description and dialogue."),
    ("json", "Output a JSON array of 40 fictional customer records. Each record has: id (integer), name, email, \
        city, country, signup_date (YYYY-MM-DD), plan (free, pro or team), monthly_spend (number) and tags (an \
        array of two to four strings). Output only the JSON array."),
];

fn messages(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

pub(crate) fn plain(client: &crate::client::Client, text: &str, max_tokens: u64) -> Value {
    crate::request::thinking_off(&client.configuration, json!({"messages": messages(text), "max_tokens": max_tokens, "temperature": 0, "thinking": {"type": "disabled"}}))
}

/// Expected seconds of the whole baseline at `rates`.
pub fn estimate_s(rates: &Rates, info: &ServerInfo) -> f64 {
    let decode = 3.0 * rates.seconds(60.0, DECODE_TOKENS as f64);
    let prefill = rates.seconds(PREFILL_TOKENS as f64 + 1600.0, 4.0);
    let fidelity = 4096.0 / rates.decode_tok_s + 24000.0 / rates.prefill_tok_s + 8.0 * 0.15;
    let cache = rates.seconds(6.0 * cache_prompt_tokens(cache_minimum_tokens(info)) as f64, 30.0)
        + rates.seconds((HOST_SHARED + HOST_OWN) as f64, (HOST_ANSWER + 2 * TURN_TOKENS) as f64);
    let spec = rates.seconds(200.0, 2.0 * 128.0 * 1.6);
    let template = 2.0 * rates.seconds(400.0, 400.0);
    let c4 = rates.seconds(500.0, 2.0 * 64.0);
    decode + concurrent_estimate_s(rates, info) + prefill + fidelity + cache + spec + template + c4 + 4.0
}

fn concurrent_levels(info: &ServerInfo) -> Vec<usize> {
    let limit = common::concurrency(info);
    info.card_levels().iter().copied().filter(|width| *width <= limit).collect()
}

fn concurrent_estimate_s(rates: &Rates, info: &ServerInfo) -> f64 {
    // C1 is already measured above; warm-up and timed waves at each wider level.
    concurrent_levels(info).into_iter().filter(|width| *width > 1).map(|width| {
        let width = width as f64;
        2.0 * rates.seconds(120.0 * width, SWEEP_TOKENS as f64) * (1.0 + 0.08 * width)
    }).sum()
}

/// The leading tag of one card speed request: fixed per server-instance
/// baseline attempt (0 for the first) and request role, never random, so the
/// same card measures the same text in every launch (see `text::decode_nonce`).
fn card_tag(attempt: u64, role: &str) -> String {
    crate::text::decode_nonce(&format!("card/a{attempt}/{role}"))
}

/// The exact text of one content's timed C1 decode request on a card.
pub(crate) fn card_decode_text(attempt: u64, content: &str, prompt: &str) -> String {
    format!("[{}] {prompt}", card_tag(attempt, &format!("decode/{content}")))
}

/// The exact texts of one card wave at `width` (wave 0 timed, 1 warm-up).
pub(crate) fn card_wave_texts(attempt: u64, width: usize, wave_index: usize) -> Vec<String> {
    speed::distinct_texts(width, wave_index, |stream| card_tag(attempt, &format!("c{width}/wave{wave_index}/s{stream}")))
}

fn concurrent_rate(results: Vec<common::Timed>, warmup_s: f64, prompts: &str, prompt_sha256: String,
    throttle: Option<crate::throttle::Throttle>) -> ConcurrentRate {
    let mut per: Vec<_> = results.iter().map(|r| r.chat.timing.decode_tok_s()).collect();
    let first = results.iter().map(common::Timed::first).fold(f64::INFINITY, f64::min);
    let last = results.iter().map(common::Timed::last).fold(0.0, f64::max);
    ConcurrentRate { width: results.len(), aggregate_tok_s: common::aggregate(&results),
        per_stream_median_tok_s: common::median(&mut per), decode_s: (last - first).max(0.0), warmup_s,
        runs: results.into_iter().map(|r| ConcurrentTiming { sent_s: r.sent, timing: r.chat.timing }).collect(),
        prompts: Some(prompts.into()), prompt_sha256: Some(prompt_sha256), throttle }
}

struct Run<'a> {
    client: &'a Client,
    info: &'a ServerInfo,
    progress: &'a Progress,
    max_context: u64,
    /// This server instance's baseline attempt, 0 for the first: it scopes the
    /// fixed speed prompts so a rerun reuses no cached prefix.
    attempt: u64,
    baseline: Baseline,
}

impl Run<'_> {
    fn step(&self, fraction: f64, label: &str) {
        self.progress.step(fraction, label);
    }

    fn publish(&self) {
        if let Ok(value) = serde_json::to_value(&self.baseline) {
            self.progress.partial(value);
        }
    }

    fn setting(&self, name: &str) -> Option<&str> {
        self.info.configuration.settings.iter().find(|s| s.name == name).and_then(|s| s.value.as_deref())
    }

    fn check(&mut self, id: &'static str, title: &str, run: impl FnOnce(&mut Self, &mut Check) -> Result<()>) {
        let started = Instant::now();
        let mut check = Check::new(id, title);
        if let Err(error) = crate::text::with_nonce_stream(id, || run(self, &mut check)) {
            if error.downcast_ref::<crate::client::Cancelled>().is_some() {
                check.status = CheckStatus::Pending;
                check.summary = "cancelled".into();
            } else {
                check.status = CheckStatus::Fail;
                check.summary = format!("{error:#}");
            }
        }
        check.seconds = started.elapsed().as_secs_f64();
        self.baseline.quality.checks.push(check);
        self.baseline.quality.settle();
        self.publish();
    }
}

/// Probe record of a chat, or an error naming what is missing.
pub(crate) fn probe_of(chat: &Chat) -> Result<&ProbeRecord> {
    chat.probe.as_ref().context("no probe record")
}

/// Whether the engine honoured the probe at all.
pub(crate) fn honoured(record: &ProbeRecord) -> bool {
    record.engine.is_some()
}

fn unsupported(check: &mut Check) {
    check.status = CheckStatus::Unsupported;
    check.summary = "this engine does not run benchmark probes yet".into();
}

fn decode_content(run: &mut Run<'_>) -> Result<()> {
    let client = run.client;
    for (i, (content, prompt)) in CONTENT.iter().enumerate() {
        run.step(0.04 + 0.08 * i as f64, &format!("C1 decode · {content}"));
        let fabric_mark = client.fabric_mark();
        let before = common::draft_counters(client);
        let text = card_decode_text(run.attempt, content, prompt);
        let prompt_sha256 = crate::text::prompt_sha256(&text);
        // This request's own throttle window: a capped C1 is flagged, not averaged away.
        let thermal_mark = client.thermal_mark();
        let chat = client.chat(plain(client, &text, DECODE_TOKENS), None)
            .with_context(|| format!("{content} decode"))?;
        let throttle = crate::throttle::of(client.thermal_since(thermal_mark).as_ref());
        let after = common::draft_counters(client);
        if let Some(phase) = client.fabric_since(fabric_mark, &format!("decode/{content}/c1"), true) {
            run.baseline.fabric.push(phase);
        }
        if *content == "code" {
            run.baseline.card.concurrency.push(concurrent_rate(vec![common::Timed { sent: 0.0, chat: chat.clone() }],
                run.baseline.card.warmup_s.unwrap_or_default(), "code", prompt_sha256.clone(), throttle.clone()));
        }
        run.baseline.card.decode.push(ContentRate { content: content.to_string(), tok_s: chat.timing.decode_tok_s(),
            runs: vec![chat.timing], acceptance: common::acceptance(before, after), prompt_sha256: Some(prompt_sha256),
            throttle });
        run.publish();
    }
    Ok(())
}

/// `attempt` counts this server instance's earlier baseline runs (0 for the first).
#[allow(clippy::too_many_arguments)]
pub fn run(client: &Client, info: &ServerInfo, progress: &Progress, run_id: &str, fingerprint: &str,
    max_context: u64, max_output: u64, attempt: u64) -> Result<Baseline> {
    let started = Instant::now();
    let kv = crate::context::kv().unwrap_or_default();
    let from_settings = crate::report::Capacity::from_settings(info);
    let capacity = crate::report::Capacity { kv_tokens: kv.tokens.or(from_settings.kv_tokens), max_tokens: kv.max_tokens, kv_pages: kv.pages,
        kv_format: kv.format, max_requests: from_settings.max_requests, max_context: Some(max_context),
        max_output: Some(max_output), host_cache_bytes: kv.host_bytes.or(from_settings.host_cache_bytes) };
    let mut run = Run {
        client, info, progress, max_context, attempt,
        baseline: Baseline { fingerprint: fingerprint.into(), run_id: run_id.into(), created: now_rfc3339(),
            card: BasicCard { thinking: Some(info.configuration.thinking_label().into()), capacity: Some(capacity),
                decode_prompts: Some(crate::text::DECODE_PROMPTS.into()), ..BasicCard::default() }, quality: Quality { core_dtype: info.mc_core_dtype(), ..Quality::default() }, seconds: 0.0, thermal: None, fabric: vec![] },
    };
    // Warm-up: first-use workspaces, graphs and tables (untimed), and a two-point
    // fit of tokens per reference token for the prefill case. Fixed tags, like
    // the timed requests: draft-policy state entering C1 is the same every launch.
    run.step(0.01, "warm-up");
    let warmup = Instant::now();
    let mut fit = Vec::new();
    for words in [300usize, 900] {
        let text = format!("[{}] Summarize in one word.\n\n{}", card_tag(attempt, &format!("warmup/fit{words}")), corpus(99, words));
        let chat = client.chat(plain(client, &text, 8), None).context("warm-up request")?;
        fit.push((words as f64, chat.timing.prompt_tokens as f64));
    }
    client.chat(plain(client, &format!("[{}] {}", card_tag(attempt, "warmup/decode"), CONTENT[0].1), 32), None)
        .context("warm-up decode")?;
    run.baseline.card.warmup_s = Some(warmup.elapsed().as_secs_f64());
    decode_content(&mut run)?;
    // One untimed warm wave per width primes graphs, tables and first-use workspaces.
    let levels = concurrent_levels(info);
    anyhow::ensure!(!levels.is_empty(), "server admits no concurrent sequences");
    for (i, width) in levels.iter().copied().filter(|width| *width > 1).enumerate() {
        run.step(0.28 + 0.035 * i as f64, &format!("C{width} warm-up"));
        let warmup = Instant::now();
        speed::send_wave(client, &card_wave_texts(attempt, width, 1), SWEEP_TOKENS).into_iter().collect::<Result<Vec<_>>>()
            .with_context(|| format!("C{width} warm-up"))?;
        let warmup_s = warmup.elapsed().as_secs_f64();
        client.check()?;
        let fabric_mark = client.fabric_mark();
        let texts = card_wave_texts(attempt, width, 0);
        let thermal_mark = client.thermal_mark();
        let batch = speed::send_wave(client, &texts, SWEEP_TOKENS).into_iter().collect::<Result<Vec<_>>>()
            .with_context(|| format!("C{width} decode"))?;
        let throttle = crate::throttle::of(client.thermal_since(thermal_mark).as_ref());
        if let Some(phase) = client.fabric_since(fabric_mark, &format!("decode/distinct/c{width}"), true) {
            run.baseline.fabric.push(phase);
        }
        run.baseline.card.concurrency.push(concurrent_rate(batch, warmup_s, speed::DISTINCT_PROMPTS,
            crate::text::prompts_sha256(&texts), throttle));
        run.publish();
    }
    // The fit is only an initial estimate; the served tokenizer determines length.
    let (slope, intercept) = match fit.as_slice() {
        [(w0, t0), (w1, t1)] if w1 > w0 && t1 > t0 => ((t1 - t0) / (w1 - w0), t0 - (t1 - t0) / (w1 - w0) * w0),
        _ => (1.0, 20.0),
    };
    run.baseline.card.prompt_token_ratio = Some(slope);
    let unit = crate::prefill::unit_rows(&info.configuration.settings)?;
    for (label, target, tail) in [("8K prefill", PREFILL_TOKENS, false),
        ("8K w/tail", crate::prefill::tail_tokens(unit)?, true)] {
        run.step(if tail { 0.45 } else { 0.40 }, label);
        let estimate = ((target as f64 - intercept) / slope).max(64.0) as usize;
        let instruction = "Reply with the single word OK.";
        let sized = crate::prefill::prompts(client, (98, 99), estimate, target, max_context, instruction, tail);
        let Some((warm, text)) = card_prefill_prompts(&mut run.baseline.card, target, tail, sized)? else {
            run.publish();
            continue;
        };
        let chat = client.chat(plain(client, &warm.text, 1), None).with_context(|| format!("{label} warm-up"))?;
        crate::prefill::validate(warm.tokens, chat.timing.prompt_tokens)?;
        // A cold probe primes this exact route without retaining the prefix.
        let probe = client.chat(plain(client, &text.text, 1), Some(ProbeSpec { cold: true, ..ProbeSpec::default() }))
            .with_context(|| format!("{label} route warm-up"))?;
        crate::prefill::validate(text.tokens, probe.timing.prompt_tokens)?;
        let fabric_mark = client.fabric_mark();
        // Template preambles can share cached pages despite distinct user nonces.
        // Cold timing excludes both lookup and prompt-end snapshot storage.
        let chat = client.chat(plain(client, &text.text, 1), Some(ProbeSpec { cold: true, ..ProbeSpec::default() }))
            .with_context(|| label.to_string())?;
        if let Some(phase) = client.fabric_since(fabric_mark, if tail { "prefill/8k-tail" } else { "prefill/8k" }, true) {
            run.baseline.fabric.push(phase);
        }
        let t = chat.timing;
        crate::prefill::validate(text.tokens, t.prompt_tokens)?;
        anyhow::ensure!(t.cached_tokens == 0, "{label} cold prefill reused {} cached tokens", t.cached_tokens);
        let rate = PrefillRate { requested_tokens: target, prompt_tokens: t.prompt_tokens,
            shape: Some(crate::prefill::shape(t.prompt_tokens, unit)), tok_s: t.prefill_tok_s(), ttft_s: t.ttft_s, runs: vec![t] };
        if tail { run.baseline.card.prefill_tail = Some(rate); }
        else { run.baseline.card.prefill = Some(rate); }
        run.publish();
    }
    // Quick quality.
    run.step(0.50, "logit fidelity");
    run.check("fidelity", "Logit fidelity", fidelity);
    run.step(0.62, "prefix-cache restore");
    run.check("cache_exact", "Prefix-cache restore", cache_exact);
    run.step(0.74, "lossless speculation");
    run.check("spec_lossless", "Speculation lossless", spec_lossless);
    run.step(0.82, "chat-template round trip");
    run.check("template", "Template round trip", template);
    run.step(0.90, "C1 vs C4");
    run.check("c1_c4", "C1 vs C4 divergence", c1_c4);
    batch_variant_speculation(&mut run.baseline.quality);
    run.baseline.seconds = started.elapsed().as_secs_f64();
    run.baseline.quality.settle();
    run.step(1.0, "baseline done");
    run.publish();
    Ok(run.baseline)
}

fn card_prefill_prompts(card: &mut crate::report::BasicCard, target: u64, diagnostic: bool,
    sized: Result<(crate::prefill::SizedPrompt, crate::prefill::SizedPrompt)>)
    -> Result<Option<(crate::prefill::SizedPrompt, crate::prefill::SizedPrompt)>> {
    match sized {
        Ok(prompts) => Ok(Some(prompts)),
        Err(error) if diagnostic => {
            card.skipped_prefill.push(crate::report::SkippedPrefill {
                label: "8K w/tail".into(), requested_tokens: target, reason: format!("{error:#}"),
            });
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

fn fidelity(run: &mut Run<'_>, check: &mut Check) -> Result<()> {
    if let Err(reason) = crate::fidelity_match::resolve(&run.info.checkpoint(),
        run.info.configuration.snapshot.as_deref().map(std::path::Path::new)) {
        check.status = CheckStatus::Unsupported;
        check.summary = reason.to_string();
        return Ok(());
    }
    let scored = crate::panels::fidelity::score(run.client, run.info, "quick", "decode", run.progress,
        0.50, 0.11, run.max_context)?;
    let verdict = crate::fidelity::verdict(&scored);
    let f = &verdict.generated;
    check.set("kl", f.kl); check.set("top1", f.top1); check.set("nll", f.nll);
    check.set("ref_nll", f.ref_nll); check.set("positions", f.positions as u64);
    check.set("missing", scored.score.missing as u64);
    check.set("kl_max", verdict.kl_max); check.set("top1_min", verdict.top1_min);
    check.set("confident_top1", json!(f.confident_top1)); check.set("top3_contained", f.top3_contained);
    check.set("dataset", json!(scored.dataset));
    if let Some(selection) = &scored.reference_selection {
        check.set("reference_match", selection.reference_match.as_str());
        check.set("reference_root", selection.reference_root.as_str());
        check.set("resolved_chain", json!(selection.resolved_chain));
        check.set("text_checkpoint", json!(selection.text_checkpoint));
    }
    check.set("quick_subset", "bench-v1:legacy,a00,a04,a08,a20,c00,d00,e00");
    check.set("per_window", json!(crate::panels::fidelity::window_summaries(&scored)));
    check.set("verdict", json!(verdict));
    check.set("precision", json!(scored.precision));
    check.set("run", json!(scored));
    check.status = if verdict.pass { CheckStatus::Pass } else { CheckStatus::Fail };
    crate::quality::apply_fidelity(run.info, check);
    check.summary = format!("KL {:.3} · top-1 {:.1}% · {} generated / 4096 total rows · 8 windows",
        f.kl, 100.0 * f.top1, f.positions);
    if scored.dataset.as_ref().is_some_and(|d| d["qualification"] == "reference") {
        check.summary.push_str(" · reference");
    } else if scored.dataset.as_ref().is_some_and(|d| d["qualification"] == "reference-only qualified") {
        check.summary.push_str(" · reference-only qualified");
    }
    if let Some(note) = scored.dataset.as_ref().and_then(crate::fidelity_dataset::recipe_deviation_note) {
        check.summary.push_str(" · ");
        check.summary.push_str(note);
    }
    Ok(())
}

/// The probe record of one request.
fn probed(client: &Client, body: Value, spec: ProbeSpec) -> Result<ProbeRecord> {
    let chat = client.chat(body, Some(spec))?;
    probe_of(&chat).cloned()
}

/// Whether `a` and `b` recorded byte-identical rows at every position both hold:
/// (positions compared, positions that differ).
fn compare_rows(a: &ProbeRecord, b: &ProbeRecord) -> (usize, Vec<usize>) {
    let mut compared = 0;
    let mut differ = Vec::new();
    for row in &b.rows {
        if let Some(other) = a.rows.iter().find(|r| r.position == row.position) {
            compared += 1;
            if other.hash != row.hash {
                differ.push(row.position);
            }
        }
    }
    (compared, differ)
}

/// Restore exactness, against the state each snapshot was taken from (drafts off, same chunking).
///
/// Prompt end: a prompt computed and retained, then asked again (a whole hit): its rows must equal
/// the first request's.
///
/// Turn end: a 24-token turn records its own rows; the same prompt asked for one token more is a
/// whole hit on that prompt snapshot, so its 25 rows come from the restored prompt state and plain
/// decode steps and must equal the turn's; then the turn's tokens again are a whole hit on the turn
/// snapshot, whose rows (the retained logits, then a decode step on the restored state) must equal
/// the reference's at those positions. Neither side recomputes a prefill: a cold recompute is
/// reported, not gated, because prefill kernels with unordered reductions (Spark FP32 atomics) are
/// not bit-reproducible run to run, which is a property of the kernels, not of the cache.
///
/// From the host: see [`cache_host`].
fn cache_exact(run: &mut Run<'_>, check: &mut Check) -> Result<()> {
    cache_exact_fixture(run.client, run.info, check, None)?;
    if matches!(check.status, CheckStatus::Pass | CheckStatus::Info | CheckStatus::Fail) {
        let ids = cache_continuation(run, check, cache_minimum_tokens(run.info))?;
        if check.status != CheckStatus::Skipped {
            cache_host(run.client, check, &ids, |body, spec| {
                let chat = run.client.chat(body, Some(spec))?;
                Ok((probe_of(&chat)?.clone(), common::prefix_source(&chat).as_deref() == Some("host")))
            })?;
        }
    }
    Ok(())
}

/// One ordinary chat image or audio clip, not pre-expanded token ids.
pub(crate) fn cache_fixture(body: &Value) -> Result<Value> {
    let messages = body["messages"].as_array().context("cache_exact fixture requires messages")?;
    anyhow::ensure!(messages.len() == 1 && messages[0]["role"] == "user", "cache_exact needs one user fixture message");
    let content = messages[0]["content"].as_array().context("cache_exact fixture requires content parts")?;
    anyhow::ensure!(content.iter().all(|p| matches!(p["type"].as_str(), Some("text" | "image_url" | "input_audio"))),
        "cache_exact supports text, image_url or input_audio parts");
    let mut media = content.iter().filter(|p| p["type"] != "text");
    let fixture = media.next().context("cache_exact needs one image or audio clip")?.clone();
    anyhow::ensure!(media.next().is_none(), "cache_exact needs exactly one image or audio clip");
    Ok(fixture)
}

fn cache_body(client: &Client, text: &str, max_tokens: u64, fixture: Option<&Value>) -> Value {
    let mut body = plain(client, text, max_tokens);
    if let Some(fixture) = fixture {
        body["messages"][0]["content"] = json!([fixture, {"type": "text", "text": text}]);
    }
    body
}

pub(crate) fn cache_exact_fixture(client: &Client, info: &ServerInfo, check: &mut Check, fixture: Option<&Value>) -> Result<()> {
    cache_exact_with(client, info, check, fixture, |body, spec| probed(client, body, spec))
}

fn cache_exact_with(client: &Client, info: &ServerInfo, check: &mut Check, fixture: Option<&Value>,
    mut request: impl FnMut(Value, ProbeSpec) -> Result<ProbeRecord>) -> Result<()> {
    if info.setting("prefix-cache-entries").is_some_and(|v| v == "0") {
        check.status = CheckStatus::Skipped;
        check.summary = "prefix cache off (--prefix-cache-entries 0)".into();
        return Ok(());
    }
    let body = |text: &str, n| cache_body(client, text, n, fixture);
    let rows = |n: usize| ProbeSpec { no_speculation: true, record_rows: n, top_k: 1, ..ProbeSpec::default() };
    // Prompt end: the first request computes and retains, the second restores it whole.
    let minimum = cache_minimum_tokens(info);
    let (text, turn_text) = cache_prompts(minimum);
    let first = request(body(&text, 2), rows(2))?;
    if !honoured(&first) {
        unsupported(check);
        return Ok(());
    }
    if let Some(fixture) = fixture { cache_bound(&first, fixture)?; }
    let restored = request(body(&text, 2), rows(2))?;
    check.set("prompt_reference_tokens", cache_prompt_tokens(minimum) as u64);
    check.set("minimum_prompt_tokens", minimum as u64);
    check.set("prompt_tokens", restored.prompt_ids.len() as u64);
    if !cache_coverage(check, "prompt", restored.prompt_ids.len(), minimum) { return Ok(()); }
    // Turn end. Long enough to clear the cache's minimum snapshot size and several units; the
    // answer runs past 25 tokens, so the turn ends at its length limit and the turn snapshot is
    // followed by a decode step.
    let turn = request(body(&turn_text, TURN_TOKENS as u64), rows(TURN_TOKENS))?;
    if let Some(fixture) = fixture { cache_bound(&turn, fixture)?; }
    check.set("turn_prompt_tokens", turn.prompt_ids.len() as u64);
    if !cache_coverage(check, "turn prompt", turn.prompt_ids.len(), minimum) { return Ok(()); }
    let reference = request(body(&turn_text, TURN_TOKENS as u64 + 1), rows(TURN_TOKENS + 1))?;
    let mut ids = turn.prompt_ids.clone();
    ids.extend(&turn.generated[..turn.generated.len().saturating_sub(1)]);
    // The turn's own generated ids are the prompt, so it is not comparable between arms.
    let (again_body, again_spec) = cache_replay(client, ids, &turn, fixture, rows(2))?;
    let again = request(again_body, again_spec)?;
    let cold = request(body(&turn_text, 1), ProbeSpec { cold: true, ..rows(1) })?;
    if let Some(fixture) = fixture {
        for record in [&restored, &reference, &again, &cold] { cache_bound(record, fixture)?; }
        check.set("fixture_type", fixture["type"].clone());
        check.set("encodes", json!([("prompt", &first), ("prompt_restore", &restored), ("turn", &turn),
            ("turn_prompt_restore", &reference), ("turn_restore", &again), ("cold", &cold)].map(|(phase, r)|
            json!({"phase": phase, "encoded": r.encoded, "encode_ms": r.encode_ms}))));
    }
    let verdict = Restores::judge(&first, &restored, &turn, &reference, &again, &cold);
    check.set("prompt_restored", restored.cached_tokens as u64);
    check.set("prompt_rows_compared", verdict.prompt.compared as u64);
    check.set("turn_tokens", again.prompt_ids.len() as u64);
    check.set("turn_restored", again.cached_tokens as u64);
    check.set("turn_rows_compared", verdict.turn.compared as u64);
    check.set("turn_prompt_rows_compared", verdict.turn_prompt.compared as u64);
    check.set("cold_rows_identical", u64::from(verdict.cold_identical == Some(true)));
    check.status = verdict.status();
    check.summary = verdict.summary();
    Ok(())
}

/// Responses strip image URLs and may carry response-only input_key. Restore the
/// verified source from our original fixture, in the spec only (never duplicated in chat).
fn cache_replay(client: &Client, ids: Vec<u32>, turn: &ProbeRecord, fixture: Option<&Value>, mut spec: ProbeSpec)
    -> Result<(Value, ProbeSpec)> {
    spec.prompt_ids = Some(ids);
    spec.output_dependent = true;
    spec.media = turn.media.clone();
    spec.audio = turn.audio.clone();
    let mut body = cache_body(client, "cache probe", 2, fixture);
    if let Some(fixture) = fixture.filter(|f| f["type"] == "image_url") {
        let source: cuteafd_api::openai::probe::ProbeImageUrl = serde_json::from_value(fixture["image_url"].clone()).context("cache_exact image_url source")?;
        for span in &mut spec.media {
            span.image_url = Some(source.clone());
            span.input_key = None;
        }
        body = plain(client, "cache probe", 2);
    }
    Ok((body, spec))
}

fn cache_bound(record: &ProbeRecord, fixture: &Value) -> Result<()> {
    let image = fixture["type"] == "image_url";
    anyhow::ensure!(if image { record.media.len() == 1 && record.audio.is_empty() }
        else { record.audio.len() == 1 && record.media.is_empty() }, "cache_exact fixture was not bound by the engine");
    Ok(())
}

/// Exercise a short fresh prefill immediately after a multi-unit prompt. Whole
/// hits above only decode and cannot catch a leaked prefill staging-reuse flag.
/// Returns the input ids it tokenized.
fn cache_continuation(run: &mut Run<'_>, check: &mut Check, minimum: usize) -> Result<Vec<u32>> {
    let client = run.client;
    let text = format!("[{}] Read these notes.\n\n{}", nonce(), corpus(73, cache_prompt_tokens(minimum)));
    let discovery = probed(client, plain(client, &text, 1), ProbeSpec {
        no_speculation: true, record_rows: 1, ..ProbeSpec::default() })?;
    if !cache_coverage(check, "continuation seed", discovery.prompt_ids.len(), minimum) { return Ok(discovery.prompt_ids); }
    // A suffix has no discovery-prefix hit and ends on exactly three units,
    // rather than a short last call that clears reuse before the test.
    let seed_ids = cache_seed_ids(&discovery.prompt_ids, minimum)?;
    let seed = probed(client, plain(client, "cache continuation seed", 1), ProbeSpec {
        no_speculation: true, prompt_ids: Some(seed_ids), record_rows: 1, ..ProbeSpec::default() })?;
    let ids = cache_continuation_ids(&seed.prompt_ids)?;
    let probe = |cold| ProbeSpec { cold, no_speculation: true, prompt_ids: Some(ids.clone()),
        record_rows: 1, top_k: usize::MAX, ..ProbeSpec::default() };
    let warm = probed(client, plain(client, "cache continuation", 1), probe(false))?;
    let cold = probed(client, plain(client, "cache continuation", 1), probe(true))?;
    let repeat = probed(client, plain(client, "cache continuation", 1), probe(true))?;
    let fresh = warm.prompt_ids.len().saturating_sub(warm.cached_tokens);
    let covered = continuation_covered(&seed, &warm, minimum);
    check.set("continuation_seed_tokens", seed.prompt_ids.len() as u64);
    check.set("continuation_seed_cached_tokens", seed.cached_tokens as u64);
    check.set("continuation_seed_final_units", json!(seed.last_prefill_units));
    check.set("continuation_final_units", json!(warm.last_prefill_units));
    check.set("continuation_cached_tokens", warm.cached_tokens as u64);
    check.set("continuation_fresh_tokens", fresh as u64);
    check.set("continuation_covered", covered);
    check.set("continuation_vs_cold", continuation_rows(&warm, &cold)?);
    check.set("continuation_cold_noise", continuation_rows(&cold, &repeat)?);
    if !covered {
        check.summary.push_str(" · short fresh continuation path not covered");
        if check.status == CheckStatus::Pass { check.status = CheckStatus::Info; }
    }
    Ok(discovery.prompt_ids)
}

/// Text the short request and the long turn share: whole KV pages in every family (64 to 512 tokens each).
const HOST_SHARED: usize = 1024;
/// The last rows of that text, which the short request decodes and the turn prefills.
const HOST_DECODED: usize = 32;
/// Answer of the short request: past the shared text, so its snapshot is no start of the turn's prompt.
const HOST_ANSWER: usize = HOST_DECODED + 8;
/// Text of its own behind the shared one, so the turn prefills in a wide step.
const HOST_OWN: usize = 2048;

/// A turn restored whole from the host tier gives its own rows, also when an earlier request computed the
/// same leading pages in another way (#1726, #1732).
///
/// A short request decodes the last rows of the shared text. The turn goes on from the short request's
/// prompt at most, so it prefills those rows itself. Then the turn's prompt is asked again with its device
/// snapshots dropped. If the host kept the short request's pages for the turn, the rows differ.
fn cache_host(client: &Client, check: &mut Check, text: &[u32],
    mut request: impl FnMut(Value, ProbeSpec) -> Result<(ProbeRecord, bool)>) -> Result<()> {
    let prompt = HOST_SHARED - HOST_DECODED;
    // From the second id on: the nonce comes early, so no earlier request has this start.
    let text = text.get(1..1 + prompt + HOST_OWN).context("host restore text is too short")?;
    let mut ask = |ids: Vec<u32>, tokens: usize, from_host, output_dependent| request(
        plain(client, "cache host", tokens as u64), ProbeSpec { no_speculation: true, prompt_ids: Some(ids), from_host,
            output_dependent, record_rows: tokens, top_k: 1, ..ProbeSpec::default() });
    let (short, _) = ask(text[..prompt].to_vec(), HOST_ANSWER, false, false)?;
    // Two tokens past the shared text, then another text.
    let mut ids = [&short.prompt_ids[..], &short.generated].concat();
    ids.truncate(HOST_SHARED + 2);
    ids.extend(&text[prompt..]);
    let (turn, _) = ask(ids.clone(), TURN_TOKENS, false, true)?;
    let (again, host) = ask(ids, TURN_TOKENS, true, true)?;
    let verdict = HostRestore::judge(&short, &turn, &again, host);
    check.set("host_covered", verdict.covered());
    check.set("host_restored", if host { again.cached_tokens as u64 } else { 0 });
    check.set("host_rows_compared", verdict.restore.compared as u64);
    check.set("host_turn_cached_tokens", turn.cached_tokens as u64);
    check.summary.push_str(&format!(" · from the host: {}", verdict.describe()));
    if verdict.failed() { check.status = CheckStatus::Fail; }
    Ok(())
}

/// The turn from the host tier against the turn itself.
#[derive(Debug)]
struct HostRestore {
    restore: Restore,
    /// The host tier served it, not a device snapshot.
    host: bool,
    /// Leading rows the short request decoded and the turn computed itself.
    own: usize,
}

impl HostRestore {
    fn judge(short: &ProbeRecord, turn: &ProbeRecord, again: &ProbeRecord, host: bool) -> Self {
        // The last generated token has no row.
        let written = short.prompt_ids.iter().chain(&short.generated[..short.generated.len().saturating_sub(1)]);
        let common = written.zip(&turn.prompt_ids).take_while(|(a, b)| a == b).count();
        let shared = if common >= HOST_SHARED { HOST_SHARED } else { 0 };
        Self { restore: Restore::of(turn, again), host, own: shared.saturating_sub(turn.cached_tokens.max(short.prompt_ids.len())) }
    }

    fn failed(&self) -> bool { self.host && self.restore.failed() }

    /// Why equal rows would not prove that the turn got its own pages back; `None` when they do.
    fn gap(&self) -> Option<&'static str> {
        if !self.host {
            Some("no restore from the host tier")
        } else if self.own == 0 {
            Some("the turn computed none of the shared pages itself")
        } else if !self.restore.hit {
            Some("the prompt did not come back whole")
        } else if self.restore.compared < 2 {
            Some("fewer than two rows compared")
        } else {
            None
        }
    }

    fn covered(&self) -> bool { self.gap().is_none() }

    fn describe(&self) -> String {
        match self.gap() {
            Some(reason) if !self.failed() => format!("not covered, {reason} ({})", self.restore.describe()),
            _ => self.restore.describe(),
        }
    }
}

fn cache_seed_ids(discovered: &[u32], minimum: usize) -> Result<Vec<u32>> {
    anyhow::ensure!(minimum >= 128 && discovered.len() > minimum, "seed needs a distinct suffix of at least {minimum} input ids");
    let suffix = &discovered[discovered.len() - minimum..];
    anyhow::ensure!(suffix[0] != discovered[0], "seed suffix must start outside the discovery prefix");
    Ok(suffix.to_vec())
}

fn continuation_covered(seed: &ProbeRecord, warm: &ProbeRecord, minimum: usize) -> bool {
    seed.prompt_ids.len() == minimum && seed.cached_tokens == 0
        && seed.last_prefill_units.is_some_and(|units| units >= 2)
        && warm.cached_tokens == minimum && warm.prompt_ids.len() == minimum + 64
        && warm.last_prefill_units == Some(1)
}

fn cache_continuation_ids(prefix: &[u32]) -> Result<Vec<u32>> {
    anyhow::ensure!(prefix.len() >= 128, "continuation seed is too short");
    let mut ids = prefix.to_vec();
    // Reuse input text ids, not generated output: both arms see the same input.
    ids.extend_from_slice(&prefix[prefix.len() - 128..prefix.len() - 64]);
    Ok(ids)
}

/// KL(cold || warm) from complete vocabulary log-probabilities, not a top-k
/// approximation. Retain scalar evidence only; three full rows stay local.
fn continuation_rows(warm: &ProbeRecord, cold: &ProbeRecord) -> Result<Value> {
    anyhow::ensure!(warm.prompt_ids == cold.prompt_ids, "continuation prompts differ");
    let at = cold.prompt_ids.len();
    let a = warm.rows.iter().find(|row| row.position == at).context("warm continuation row missing")?;
    let b = cold.rows.iter().find(|row| row.position == at).context("cold continuation row missing")?;
    anyhow::ensure!(a.finite && b.finite && !a.top.is_empty() && a.top.len() == b.top.len(),
        "continuation rows are incomplete or non-finite");
    let values: std::collections::HashMap<_, _> = a.top.iter().copied().collect();
    let mut kl = 0.0;
    let mut mass = 0.0;
    for &(token, lp) in &b.top {
        let q = *values.get(&token).context("continuation vocabularies differ")?;
        let p = f64::from(lp).exp();
        mass += p;
        if p > 0.0 { kl += p * (f64::from(lp) - f64::from(q)); }
    }
    anyhow::ensure!((mass - 1.0).abs() < 1e-4 && kl.is_finite(), "continuation row is not a full distribution");
    Ok(json!({"rows": 1, "vocab": b.top.len(), "kl": kl.max(0.0),
        "top1": u8::from(a.argmax == b.argmax), "warm_argmax": a.argmax,
        "cold_argmax": b.argmax, "byte_identical": a.hash == b.hash}))
}

// Leave room for model/reference tokenizer differences above three 2752-row units.
const CACHE_PROMPT_TOKENS: usize = 10240;
/// Three units of the default 2752-row prefill.
const CACHE_DEFAULT_MINIMUM: usize = 3 * 2752;

/// Reference tokens that clear `minimum` model tokens by the same margin as the default.
fn cache_prompt_tokens(minimum: usize) -> usize {
    CACHE_PROMPT_TOKENS + minimum.saturating_sub(CACHE_DEFAULT_MINIMUM)
}

fn cache_minimum_tokens(info: &ServerInfo) -> usize {
    let positive = |name| info.setting(name).and_then(|s| s.parse::<usize>().ok()).filter(|n| *n > 0);
    // Qwen's explicit unit override takes precedence over its span-sized prefill-rows.
    positive("prefill-units").or_else(|| positive("prefill-rows"))
        .map_or(CACHE_DEFAULT_MINIMUM, |rows| rows.saturating_mul(3))
}

fn cache_coverage(check: &mut Check, name: &str, actual: usize, minimum: usize) -> bool {
    if actual >= minimum { return true; }
    check.status = CheckStatus::Skipped;
    check.summary = format!("multi-unit coverage missing: {name} has {actual} tokens, needs at least {minimum}");
    false
}

fn cache_prompts(minimum: usize) -> (String, String) {
    let tokens = cache_prompt_tokens(minimum);
    (format!("[{}] Read the notes and answer in one word.\n\n{}", nonce(), corpus(31, tokens)),
        format!("[{}] Here are some notes.\n\n{}\n\nCount from one to forty in words, separated by commas.",
            nonce(), corpus(57, tokens)))
}

/// Generated tokens of the turn-end case's turn.
const TURN_TOKENS: usize = 24;

/// One restore compared with the rows it must reproduce.
#[derive(Debug, Default, Clone, PartialEq)]
struct Restore {
    /// The request restored its whole prompt from a snapshot.
    hit: bool,
    restored: usize,
    tokens: usize,
    compared: usize,
    differ: Vec<usize>,
}

impl Restore {
    /// `restored`'s rows against `source`'s at every position both hold.
    fn of(source: &ProbeRecord, restored: &ProbeRecord) -> Self {
        let (compared, differ) = compare_rows(source, restored);
        Self { hit: !restored.prompt_ids.is_empty() && restored.cached_tokens == restored.prompt_ids.len(),
            restored: restored.cached_tokens, tokens: restored.prompt_ids.len(), compared, differ }
    }

    fn failed(&self) -> bool {
        self.hit && !self.differ.is_empty()
    }

    fn exact(&self, rows: usize) -> bool {
        self.hit && self.differ.is_empty() && self.compared >= rows
    }

    fn describe(&self) -> String {
        if !self.hit {
            format!("no whole restore ({}/{})", self.restored, self.tokens)
        } else if !self.differ.is_empty() {
            format!("{} restored, rows DIFFER at {:?}", self.tokens, self.differ)
        } else {
            format!("{} restored, {} rows byte-identical", self.tokens, self.compared)
        }
    }
}

/// The prefix-cache check's verdict.
#[derive(Debug)]
struct Restores {
    prompt: Restore,
    /// The turn's prompt asked for one token more, from its prompt snapshot, against the turn.
    turn_prompt: Restore,
    /// The turn's tokens from the turn snapshot, against that reference.
    turn: Restore,
    /// The reference emitted the turn's tokens first.
    reproduced: bool,
    /// Whether a cold recompute of the turn's prompt gave the turn's first row bit for bit.
    cold_identical: Option<bool>,
}

impl Restores {
    fn judge(first: &ProbeRecord, restored: &ProbeRecord, turn: &ProbeRecord, reference: &ProbeRecord,
        again: &ProbeRecord, cold: &ProbeRecord) -> Self {
        let (compared, differ) = compare_rows(turn, cold);
        let turn_prompt = Restore::of(turn, reference);
        // Without a prompt restore the reference recomputed the prefill: only the turn's own
        // (retained) row is a fair comparison then.
        let turn_source = if turn_prompt.hit { reference } else { turn };
        Self {
            prompt: Restore::of(first, restored),
            turn: Restore::of(turn_source, again),
            turn_prompt,
            reproduced: !turn.generated.is_empty() && reference.generated.starts_with(&turn.generated),
            cold_identical: (compared > 0).then_some(differ.is_empty()),
        }
    }

    fn status(&self) -> CheckStatus {
        if self.prompt.failed() || self.turn_prompt.failed() || self.turn.failed()
            || (self.turn_prompt.hit && !self.reproduced) {
            CheckStatus::Fail
        } else if self.prompt.exact(2) && self.turn_prompt.exact(2) && self.turn.exact(2) {
            CheckStatus::Pass
        } else {
            CheckStatus::Info
        }
    }

    fn summary(&self) -> String {
        let mut summary = format!("prompt end: {} · turn end: {}", self.prompt.describe(), self.turn.describe());
        if !self.turn_prompt.hit || self.turn_prompt.failed() {
            summary.push_str(&format!(" · turn's prompt: {}", self.turn_prompt.describe()));
        }
        if self.turn_prompt.hit && !self.reproduced {
            summary.push_str(" · the turn's greedy text did not reproduce from its prompt snapshot");
        }
        if self.prompt.compared < 2 || self.turn.compared < 2 {
            summary.push_str(" (no decode rows recorded after a restore)");
        }
        match self.cold_identical {
            Some(true) => summary.push_str(" · cold recompute identical"),
            Some(false) => summary.push_str(" · cold recompute differs (prefill not bit-reproducible; not a cache defect)"),
            None => {}
        }
        summary
    }
}

fn quality_diagnostic_probe() -> ProbeSpec {
    ProbeSpec { pair_exempt:true,..ProbeSpec::default() }
}

fn spec_lossless(run: &mut Run<'_>, check: &mut Check) -> Result<()> {
    let Some(speculator) = run.info.configuration.speculator.clone() else {
        check.status = CheckStatus::Skipped;
        check.summary = "no speculator".into();
        return Ok(());
    };
    const TOKENS: u64 = 128;
    let tag = nonce();
    let text = format!("[{tag}] {}", CONTENT[0].1);
    let spec = |off: bool| ProbeSpec { cold: true, no_speculation: off, record_rows: TOKENS as usize, top_k: 2,
        ..quality_diagnostic_probe() };
    let on = run.client.chat(plain(run.client, &text, TOKENS), Some(spec(false)))?;
    let on_record = probe_of(&on)?;
    if !honoured(on_record) {
        unsupported(check);
        return Ok(());
    }
    let off = run.client.chat(plain(run.client, &text, TOKENS), Some(spec(true)))?;
    let off_record = probe_of(&off)?;
    let (a, b) = (&on_record.generated, &off_record.generated);
    let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    check.set("tokens", a.len() as u64);
    check.set("identical_prefix", same as u64);
    check.set("speculator", speculator.clone());
    check.set("decode_tok_s_on", on.timing.decode_tok_s());
    check.set("decode_tok_s_off", off.timing.decode_tok_s());
    let rates = format!("({} vs {} tok/s)", crate::render::rate(on.timing.decode_tok_s()),
        crate::render::rate(off.timing.decode_tok_s()));
    // Whether one-row decoding is reproducible at all: the same request again
    // without drafts, always (#533: drafts-off nondeterminism hid behind
    // on/off agreement). Rows that differ here are run-to-run nondeterminism,
    // not anything a verify does.
    let again = run.client.chat(plain(run.client, &text, TOKENS), Some(spec(true)))?;
    let again_record = probe_of(&again)?;
    let same_again = b.iter().zip(&again_record.generated).take_while(|(x, y)| x == y).count();
    let repeat = RowNoise::between(again_record, off_record, off_record.prompt_ids.len() + same_again);
    check.set("repeat_identical_prefix", same_again as u64);
    check.set("repeat_rows_identical", repeat.identical as u64);
    check.set("repeat_noise_max", repeat.max);
    if let Some(row) = repeat.first_differing {
        check.set("repeat_first_differing_row", row as u64);
    }
    let repeat_note = format!("; drafts off twice: {same_again} of {} tokens identical, {} of {} rows byte-identical, \
        up to {:.3} nats", b.len(), repeat.identical, repeat.compared, repeat.max);
    let decode_repeats = same_again == b.len() && again_record.generated.len() == b.len()
        && repeat.identical == repeat.compared;
    if a == b {
        if decode_repeats {
            check.status = CheckStatus::Pass;
            check.summary = format!("{speculator}: {} greedy tokens identical with drafts on and off {rates}{repeat_note}", a.len());
        } else {
            // Plain decode must reproduce itself; agreement with drafts on cannot excuse it.
            check.set("replay", replay(&run.info.configuration, &tag, &text, TOKENS, off_record));
            check.status = CheckStatus::Fail;
            check.summary = format!("{speculator}: drafts on and off agree, but plain decode does not repeat {rates}{repeat_note}");
        }
        return Ok(());
    }
    // Any divergence keeps what replays it (the verdict below may still pass a near tie).
    check.set("replay", replay(&run.info.configuration, &tag, &text, TOKENS, off_record));
    // Evidence for numerics vs state: how far the drafted run's rows already
    // were from the one-row run's on the identical prefix. A flip within that
    // noise is rounding; noise that is zero until a point and then grows
    // points at state (KV or recurrent rows a verify left behind).
    let noise = RowNoise::between(on_record, off_record, off_record.prompt_ids.len() + same);
    noise.record(check);
    check.set("prefix_noise_rows", json!(&noise.rows));
    // Verify rows and single-row steps may round differently: a flip where the
    // top two candidates are within rounding of each other is a tie, not a loss.
    let position = off_record.prompt_ids.len() + same;
    let margins = (top_two_margin(off_record, position), top_two_margin(on_record, position));
    check.set("divergence_margin_off", margins.0);
    check.set("divergence_margin_on", margins.1);
    let tie = match margins {
        (Some(x), Some(y)) => x.min(y) < TIE_NATS,
        (Some(x), None) | (None, Some(x)) => x < TIE_NATS,
        _ => false,
    };
    if let Some(m) = margins.0.or(margins.1) {
        check.set("divergence_margin", m);
    }
    check.status = flip_verdict(tie, decode_repeats, &noise);
    check.summary = if tie {
        format!("{speculator}: identical up to token {same} of {}, then a near-tie flips \
            (top-two margin {:.3} nats) {rates}{}{repeat_note}", a.len().max(b.len()), margins.0.or(margins.1).unwrap_or(0.0),
            noise.describe())
    } else {
        format!("{speculator}: greedy output diverges at token {same} of {}{} {rates}{}{}{}",
            a.len().max(b.len()), margins.0.or(margins.1).map(|m| format!(" (top-two margin {m:.3} nats)"))
                .unwrap_or_default(), noise.describe(), repeat_note,
            if check.status == CheckStatus::Info { " · not gated: verify rounding (plain decode repeats exactly, \
                drafted rows already differed before the flip)" } else { "" })
    };
    Ok(())
}

/// Log-probability margin between the top two candidates of the row predicting `position`.
pub(crate) fn top_two_margin(record: &ProbeRecord, position: usize) -> Option<f64> {
    record.rows.iter().find(|r| r.position == position)
        .and_then(|r| (r.top.len() >= 2).then(|| f64::from(r.top[0].1 - r.top[1].1)))
}

/// What replays one probed request exactly: the nonce, the request text and the prompt ids the
/// engine ran. Random nonces are otherwise lost, so every lossless failure keeps this.
pub(crate) fn replay(configuration: &crate::report::Configuration, nonce: &str, text: &str, max_tokens: u64, record: &ProbeRecord) -> Value {
    crate::request::thinking_off(configuration, json!({"nonce": nonce, "text": text, "max_tokens": max_tokens, "thinking": "disabled", "temperature": 0,
        "prompt_ids": record.prompt_ids}))
}

/// The lossless verdict for a drafts-on vs drafts-off flip.
///
/// A near tie passes. Otherwise the flip is verify rounding, reported but not
/// gated, when plain decoding is deterministic (`decode_repeats`: the
/// drafts-off rerun reproduced every token and row byte for byte) and the
/// drafted rows already differed from one-row decode before the flip by at
/// most [`TIE_NATS`] nats. Larger pre-flip drift is not rounding evidence.
/// It fails when plain decoding
/// does not repeat (the comparison proves nothing) or when the rows were
/// byte-identical up to the flip (a sudden change points at state, not
/// rounding).
fn flip_verdict(tie: bool, decode_repeats: bool, noise: &RowNoise) -> CheckStatus {
    if tie {
        CheckStatus::Pass
    } else if decode_repeats && noise.compared > 0 && noise.identical < noise.compared
        && noise.max.is_finite() && noise.max <= TIE_NATS {
        CheckStatus::Info
    } else {
        CheckStatus::Fail
    }
}

/// Per-row difference between two greedy runs' recorded rows over their
/// identical prefix: the log-probability of the (shared) top token.
#[derive(Debug, PartialEq, serde::Serialize)]
pub(crate) struct RowNoiseSample {
    generated_index: usize,
    position: usize,
    delta: f64,
    hash_exact: bool,
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct RowNoise {
    pub(crate) compared: usize,
    pub(crate) identical: usize,
    pub(crate) max: f64,
    pub(crate) median: f64,
    /// Generated-token index of the first row more than 0.01 nats apart.
    pub(crate) first_over: Option<usize>,
    /// Generated-token index of the first row whose bytes differ.
    pub(crate) first_differing: Option<usize>,
    pub(crate) rows: Vec<RowNoiseSample>,
}

impl RowNoise {
    /// Rows predicting positions before `end` that both records hold.
    pub(crate) fn between(a: &ProbeRecord, b: &ProbeRecord, end: usize) -> Self {
        let start = b.prompt_ids.len();
        let mut deltas = Vec::new();
        let mut noise = RowNoise::default();
        for row in b.rows.iter().filter(|r| r.position >= start && r.position < end) {
            let Some(other) = a.rows.iter().find(|r| r.position == row.position) else { continue };
            let (Some(x), Some(y)) = (row.top.first(), other.top.first()) else { continue };
            if x.0 != y.0 {
                continue;
            }
            noise.compared += 1;
            noise.identical += usize::from(row.hash == other.hash);
            if row.hash != other.hash && noise.first_differing.is_none() {
                noise.first_differing = Some(row.position.saturating_sub(start));
            }
            let delta = f64::from((x.1 - y.1).abs());
            if delta > 0.01 && noise.first_over.is_none() {
                noise.first_over = Some(row.position.saturating_sub(start));
            }
            noise.rows.push(RowNoiseSample {
                generated_index: row.position - start,
                position: row.position,
                delta,
                hash_exact: row.hash == other.hash,
            });
            deltas.push(delta);
        }
        deltas.sort_by(f64::total_cmp);
        noise.max = deltas.last().copied().unwrap_or(0.0);
        noise.median = deltas.get(deltas.len() / 2).copied().unwrap_or(0.0);
        noise
    }

    fn record(&self, check: &mut Check) {
        if self.compared == 0 {
            return;
        }
        check.set("prefix_rows_compared", self.compared as u64);
        check.set("prefix_rows_identical", self.identical as u64);
        check.set("prefix_noise_max", self.max);
        check.set("prefix_noise_median", self.median);
        if let Some(at) = self.first_over {
            check.set("prefix_noise_first_over_0_01", at as u64);
        }
    }

    pub(crate) fn describe(&self) -> String {
        if self.compared == 0 {
            return String::new();
        }
        format!("; before it {} of {} rows byte-identical, top-token log-prob differs by up to {:.3} nats \
            (median {:.4}){}", self.identical, self.compared, self.max, self.median,
            self.first_over.map(|at| format!(", first over 0.01 at token {at}")).unwrap_or_default())
    }
}

/// Top-two log-probability margin under which a greedy flip counts as a tie.
const TIE_NATS: f64 = 0.05;

/// Top-two margin under which a speculation flip is kernel noise: drafts are verified
/// as several rows of one request, a different kernel shape than one-row decode.
const VERIFY_NOISE_NATS: f64 = 0.5;

/// A modest-margin flip may be reported only with bounded pre-flip drift.
/// Missing evidence or drift above [`TIE_NATS`] keeps the failure; a small
/// margin alone cannot establish that speculative state is sound.
fn batch_variant_speculation(quality: &mut Quality) {
    let batch_variant = quality.checks.iter().any(|c| c.id == "c1_c4" && c.status == CheckStatus::Info
        && c.metrics.get("identical").and_then(|v| v.as_u64()).is_some_and(|n| n < 4));
    let Some(check) = quality.checks.iter_mut().find(|c| c.id == "spec_lossless" && c.status == CheckStatus::Fail)
    else { return };
    let margin = check.metrics.get("divergence_margin").and_then(|v| v.as_f64());
    let noise = check.metrics.get("prefix_noise_max").and_then(|v| v.as_f64());
    let count = |key| check.metrics.get(key).and_then(|v| v.as_u64());
    let repeats = count("tokens").is_some_and(|n| n > 0
        && count("repeat_identical_prefix") == Some(n) && count("repeat_rows_identical") == Some(n));
    let differing_prefix = count("prefix_rows_compared").is_some_and(|n| n > 0
        && count("prefix_rows_identical").is_some_and(|identical| identical < n));
    if repeats && differing_prefix && margin.is_some_and(|m| m < VERIFY_NOISE_NATS)
        && noise.is_some_and(|n| n.is_finite() && n <= TIE_NATS) {
        check.status = CheckStatus::Info;
        check.summary = format!("{} · not gated: under {VERIFY_NOISE_NATS} nats{}", check.summary,
            if batch_variant { "; C4 differs from C1 too" } else { "" });
    }
}

/// How a reply came back in the next prompt of its conversation.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum Returned {
    /// Token for token, and from the cache.
    Same,
    /// Token for token, behind another opening than the template gives a new answer: the cache ends there.
    Reopened,
    /// Token for token but without its reasoning, which the template leaves out of an earlier answer: the
    /// cache ends there.
    Unreasoned,
    /// Not from the cache, as far as the tokens are the same.
    Uncached,
    /// Differently, after the token limit cut it: the template closes or drops what was open.
    Cut,
    /// With other tokens.
    Changed,
    /// Differently, and nothing tells whether only the reasoning is missing.
    Unjudged,
}

/// Where a reply's tokens hold the reasoning and the visible answer.
#[derive(Debug)]
struct Parts {
    reasoning: std::ops::Range<usize>,
    answer: std::ops::Range<usize>,
    /// Of the tokens before the answer: whether it is a marker of the tokenizer (an added token) or white space.
    markers: Vec<bool>,
}

impl Parts {
    /// Both texts as the server parsed them, found from the end in what the tokens decode to.
    fn find(reply: &[u32], reasoning: &str, answer: &str, decode: impl Fn(&[u32]) -> Result<String>,
        added: impl Fn(u32, &str) -> bool) -> Result<Self> {
        let find = |name: &str, text: &str, limit: usize| {
            let text = text.trim();
            anyhow::ensure!(!text.is_empty(), "the reply has no {name}");
            let holds = |start: usize, end: usize| anyhow::Ok(decode(&reply[start..end])?.trim_start().starts_with(text));
            for start in (0..limit).rev() {
                if !holds(start, limit)? { continue; }
                for end in start + 1..limit { if holds(start, end)? { return Ok(start..end); } }
                return Ok(start..limit);
            }
            anyhow::bail!("the reply's tokens do not show where its {name} is")
        };
        let answer = find("answer", answer, reply.len())?;
        let markers = reply[..answer.start].iter().map(|&id| {
            let text = decode(&[id])?;
            Ok(text.trim().is_empty() || added(id, &text))
        }).collect::<Result<_>>()?;
        Ok(Self { reasoning: find("reasoning", reasoning, answer.start)?, answer, markers })
    }
}

/// A reply and the next prompt, which repeats it.
#[derive(Debug, serde::Serialize)]
struct RoundTrip {
    returned: Returned,
    prompt_tokens: usize,
    reply_tokens: usize,
    /// Tokens of the prompt, then of the reply, that the next prompt repeats.
    prompt_same: usize,
    reply_same: usize,
    cached_tokens: usize,
    /// The ids from the first difference on.
    wrote: Vec<u32>,
    rendered: Vec<u32>,
    /// Why a difference is not judged.
    #[serde(skip_serializing_if = "Option::is_none")]
    unjudged: Option<String>,
}

/// The token limit explains a difference only where the reply ends: its last tokens may merge differently, and
/// the template closes or drops what was open. Where this many tokens in a row come back later, the reply goes on.
/// Fewer than this many tokens at the prompt's end also count as the opening of the new answer.
const GOES_ON: usize = 8;

impl RoundTrip {
    /// The last token of a reply is never run, so no cache holds it. Unless the token limit `cut` the
    /// reply, that is a stop token, and a template may end the turn with another one. `parts` is set for
    /// a reply whose reasoning a template may leave out.
    ///
    /// Decided in this order:
    /// 1. `Changed`: the prompt differs before the opening of the new answer, whatever follows.
    /// 2. The whole reply is back: `Reopened` behind another opening, else `Uncached` or `Same`.
    /// 3. The whole answer is back without its reasoning: `Uncached` or `Unreasoned`.
    /// 4. `Cut`: the limit cut the reply, and it differs only at its end.
    /// 5. `Unjudged`: the answer was not found, or more than reasoning and markers is missing before it.
    /// 6. `Changed`: everything else.
    fn judge(first: &ProbeRecord, next: &ProbeRecord, cut: bool, caching: bool, parts: Option<Result<Parts>>) -> Self {
        let common = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
        let (prompt, reply) = (&first.prompt_ids[..], &first.generated[..]);
        let prompt_same = common(prompt, &next.prompt_ids);
        let prompt_changed = prompt.len() - prompt_same >= GOES_ON;
        let reply_same = if prompt_changed { 0 } else { common(reply, &next.prompt_ids[prompt_same..]) };
        let needed = if cut { reply.len() } else { reply.len().saturating_sub(1) };
        let ended = |wrote: &[u32], rendered: &[u32]| cut
            && !wrote.windows(GOES_ON).any(|run| rendered.windows(GOES_ON).any(|other| run == other));
        // All of the reasoning may be missing, and the markers around it, but nothing of the visible answer.
        let turn = [prompt, reply].concat();
        let from = common(&turn, &next.prompt_ids);
        let unreasoned = parts.and_then(|parts| parts.map(|Parts { reasoning, answer, markers }| {
            if from > prompt.len() + reasoning.start { return None; }
            let goes_on = |end: usize| (reasoning.end..=answer.start).find(|&at| next.prompt_ids[from..].starts_with(&reply[at..end]));
            let Some(at) = goes_on(answer.end.max(needed)) else {
                return goes_on(answer.start + 1).filter(|at| {
                    let same = common(&reply[*at..], &next.prompt_ids[from..]);
                    ended(&reply[at + same..], &next.prompt_ids[from + same..])
                }).map(|_| Returned::Cut);
            };
            let known = (from.saturating_sub(prompt.len())..reasoning.start).chain(reasoning.end..at).all(|i| markers[i]);
            Some(if known { Returned::Unreasoned } else { Returned::Unjudged })
        }).transpose());
        let unjudged = match &unreasoned {
            Some(Err(error)) => Some(format!("{error:#}")),
            Some(Ok(Returned::Unjudged)) => Some("more than the reasoning and known markers is missing before the answer".into()),
            _ => None,
        };
        let returned = if prompt_changed { Returned::Changed } else if reply_same > 0 && reply_same >= needed {
            if prompt_same < prompt.len() { Returned::Reopened }
            else if caching && next.cached_tokens + 1 < prompt.len() + reply.len() { Returned::Uncached }
            else { Returned::Same }
        } else if matches!(unreasoned, Some(Ok(Returned::Unreasoned))) {
            if caching && from >= prompt.len() && next.cached_tokens < prompt.len() { Returned::Uncached }
            else { Returned::Unreasoned }
        } else if ended(&reply[reply_same..], &next.prompt_ids[prompt_same + reply_same..])
            || matches!(unreasoned, Some(Ok(Returned::Cut))) { Returned::Cut }
        else if unjudged.is_some() { Returned::Unjudged } else { Returned::Changed };
        let ids = |ids: &[u32], from: usize| ids[from..].iter().take(4).copied().collect();
        Self { returned, prompt_tokens: prompt.len(), reply_tokens: reply.len(), prompt_same, reply_same,
            cached_tokens: next.cached_tokens,
            wrote: if prompt_same < prompt.len() && reply_same == 0 { ids(prompt, prompt_same) } else { ids(reply, reply_same) },
            rendered: ids(&next.prompt_ids, prompt_same + reply_same),
            unjudged: unjudged.filter(|_| returned == Returned::Unjudged) }
    }

    fn describe(&self) -> String {
        let total = self.prompt_tokens + self.reply_tokens;
        let cached = format!("{} of {total} tokens cached", self.cached_tokens);
        let differs = if self.prompt_same < self.prompt_tokens && self.reply_same == 0 {
            format!("the prompt before the reply differs from token {} of {total} on", self.prompt_same)
        } else {
            format!("differs from token {} of {total} on, the reply's {} of {}",
                self.prompt_tokens + self.reply_same, self.reply_same, self.reply_tokens)
        };
        match self.returned {
            Returned::Same => format!("identical ({cached})"),
            Returned::Reopened => format!("identical, but the template opens an earlier answer differently ({cached})"),
            Returned::Unreasoned => format!("identical, but the template leaves out earlier reasoning ({cached})"),
            Returned::Uncached => format!("identical, but NOT FROM THE CACHE ({cached})"),
            Returned::Cut => format!("cut at the token limit, {differs}: not judged ({cached})"),
            Returned::Unjudged => format!("not judged, {}: {differs} ({cached})", self.unjudged.as_deref().unwrap_or("?")),
            Returned::Changed => format!("OTHER TOKENS: {differs}, wrote {:?}, rendered {:?} ({cached})",
                self.wrote, self.rendered),
        }
    }
}

/// Send the conversation again with the reply and `after`, everything else that shapes the prompt
/// unchanged. `None` when the engine runs no probes.
fn round_trip(run: &Run<'_>, mut body: Value, first: &Chat, after: Vec<Value>) -> Result<Option<RoundTrip>> {
    let messages = body["messages"].as_array_mut().expect("array");
    messages.push(first.assistant_message());
    messages.extend(after);
    body["max_tokens"] = json!(1);
    // The prompt repeats the model's own reply, so it is not comparable between arms.
    let second = run.client.chat(body, Some(common::output_dependent()))?;
    let (written, next) = (probe_of(first)?, probe_of(&second)?);
    if !honoured(written) || !honoured(next) { return Ok(None); }
    let caching = run.setting("prefix-cache-entries") != Some("0");
    let cut = first.timing.finish_reason.as_deref() == Some("length");
    // Every template keeps the reasoning of a turn that is still calling tools. A cut inside the reasoning leaves
    // no answer to find.
    let unanswered = cut && first.content.trim().is_empty();
    let parts = (first.tool_calls.is_empty() && !first.reasoning.trim().is_empty() && !unanswered).then(|| {
        let snapshot = run.info.configuration.snapshot.as_deref().context("the server names no snapshot to read its tokenizer from")?;
        let tokenizer = cuteafd_loader_io::cached_tokenizer(snapshot.as_ref()).context("no tokenizer to find the answer with")?;
        Parts::find(&written.generated, &first.reasoning, &first.content, |ids| Ok(tokenizer.decode_ids(ids, false)?.text),
            |id, text| tokenizer.added_token_ids(&[text]).contains(&id))
    });
    Ok(Some(RoundTrip::judge(written, next, cut, caching, parts)))
}

/// A tool call after reasoning, and an answer in paragraphs, must come back in the next prompt with
/// the tokens the model wrote: the prefix cache is lost from the first other token on. A family that
/// declares no tool support (`/v1/models` `supports_tools: false`) must refuse the tool request instead.
fn template(run: &mut Run<'_>, check: &mut Check) -> Result<()> {
    let tools = json!([{"type": "function", "function": {"name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}]);
    let mut body = json!({"messages": messages(&format!("[{}] What is the weather in Paris right now? Use the get_weather tool.",
            nonce())), "tools": tools, "max_tokens": REPLY_TOKENS, "temperature": 0,
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "thinking": {"type": "enabled"}, "reasoning_effort": "low"});
    // Kimi's template states the choice behind the last message, where the next prompt has the reply.
    if run.info.family.as_deref().is_some_and(|family| family.starts_with("kimi")) {
        body.as_object_mut().expect("object").remove("tool_choice");
    }
    let mut trips = Vec::new();
    let (mut summary, thought) = if run.client.configuration.supports_tools == Some(false) {
        body["max_tokens"] = json!(16);
        // A server may refuse these for their own sake.
        for key in ["tool_choice", "thinking", "reasoning_effort"] { body.as_object_mut().expect("object").remove(key); }
        let refused = match run.client.chat(body, Some(quality_diagnostic_probe())) {
            Ok(_) => false,
            Err(error) => match error.downcast_ref::<crate::client::UpstreamHttpError>() {
                Some(rejection) if rejection.code == 400 => true,
                _ => return Err(error),
            },
        };
        check.set("tools_refused", refused as u64);
        if !refused {
            check.status = CheckStatus::Fail;
            check.summary = "declares no tool support but accepted a tool request".into();
            return Ok(());
        }
        ("tools refused (text-only)".to_string(), true)
    } else {
        let first = run.client.chat(body.clone(), Some(quality_diagnostic_probe()))?;
        let reasoning_chars = first.reasoning.chars().count() as u64;
        check.set("reasoning_chars", reasoning_chars);
        let Some(call) = first.tool_calls.first() else {
            let content_chars = first.content.chars().count() as u64;
            check.set("content_chars", content_chars);
            check.status = CheckStatus::Fail;
            check.summary = format!("no tool call in {} tokens (finish {}, reasoning={reasoning_chars} content={content_chars})",
                first.timing.completion_tokens, first.timing.finish_reason.as_deref().unwrap_or("?"));
            return Ok(());
        };
        let arguments: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap_or(""))
            .context("tool arguments are not JSON")?;
        anyhow::ensure!(call["function"]["name"] == "get_weather", "called {}", call["function"]["name"]);
        anyhow::ensure!(arguments["city"].is_string(), "arguments {arguments} lack the city");
        let results = first.tool_calls.iter().map(|call| json!({"role": "tool", "tool_call_id": call["id"],
            "content": "{\"temperature_c\": 18, \"conditions\": \"cloudy\"}"})).collect();
        trips.push(("tool call", round_trip(run, body, &first, results)?));
        let thought = !first.reasoning.trim().is_empty();
        (format!("tool call parsed · {}", if thought { "reasoning kept" } else { "no reasoning" }), thought)
    };
    let mut body = plain(run.client, &format!("[{}] Explain how a refrigerator keeps food cold, in six short paragraphs \
        with a blank line between them. Then give a list of three key points.", nonce()), REPLY_TOKENS);
    if !run.client.configuration.supports_thinking_off() { body["reasoning_effort"] = json!("low"); }
    let first = run.client.chat(body.clone(), Some(quality_diagnostic_probe()))?;
    let after = vec![json!({"role": "user", "content": "Thanks. Go on."})];
    trips.push(("paragraphs", round_trip(run, body, &first, after)?));
    for (name, trip) in &trips {
        summary.push_str(&format!(" · {name}: {}", trip.as_ref().map_or("not compared (no probes)".into(), RoundTrip::describe)));
        check.set(&name.replace(' ', "_"), serde_json::to_value(trip)?);
    }
    let any = |wanted: &[Returned]| trips.iter().flat_map(|(_, trip)| trip).any(|trip| wanted.contains(&trip.returned));
    check.status = if any(&[Returned::Changed, Returned::Uncached]) { CheckStatus::Fail }
        else if !thought || any(&[Returned::Cut, Returned::Unjudged]) || trips.iter().any(|(_, trip)| trip.is_none()) { CheckStatus::Info }
        else { CheckStatus::Pass };
    check.summary = summary;
    Ok(())
}

fn c1_c4(run: &mut Run<'_>, check: &mut Check) -> Result<()> {
    let text = format!("[{}] {}", nonce(), CONTENT[1].1);
    let probe = || Some(ProbeSpec { cold: true, record_rows: 64, top_k: 2, ..quality_diagnostic_probe() });
    let one = run.client.chat(plain(run.client, &text, 64), probe())?;
    let client = run.client.clone();
    let four: Vec<Result<Chat>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4).map(|_| {
            let client = client.clone();
            let text = text.clone();
            scope.spawn(move || client.chat(plain(&client, &text, 64), probe()))
        }).collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("thread panicked")))).collect()
    });
    let reference = output_of(&one);
    let mut identical = 0;
    let mut first_divergence: Option<usize> = None;
    // Row noise against C1 over the earliest-diverging output's identical prefix.
    let mut noise = RowNoise::default();
    for chat in &four {
        let chat = chat.as_ref().map_err(|e| anyhow::anyhow!("{e:#}"))?;
        let other = output_of(chat);
        if other == reference {
            identical += 1;
        } else {
            let at = reference.iter().zip(&other).take_while(|(a, b)| a == b).count();
            if first_divergence.is_none_or(|d| at < d) {
                if let (Some(a), Some(b)) = (chat.probe.as_ref().filter(|r| honoured(r)),
                    one.probe.as_ref().filter(|r| honoured(r))) {
                    noise = RowNoise::between(a, b, b.prompt_ids.len() + at);
                }
            }
            first_divergence = Some(first_divergence.map_or(at, |d: usize| d.min(at)));
        }
    }
    noise.record(check);
    check.status = CheckStatus::Info;
    check.set("identical", identical as u64);
    if let Some(at) = first_divergence {
        check.set("first_divergence", at as u64);
    }
    let unit = if one.probe.as_ref().is_some_and(honoured) { "tokens" } else { "characters" };
    check.summary = match first_divergence {
        None => format!("4 of 4 concurrent greedy outputs identical to C1 ({} {unit})", reference.len()),
        Some(at) => format!("{identical} of 4 identical to C1; first divergence at {unit} {at}{}", noise.describe()),
    };
    Ok(())
}

/// Generated token ids when the probe recorded them, else the text's characters.
fn output_of(chat: &Chat) -> Vec<u32> {
    match chat.probe.as_ref().filter(|r| honoured(r)) {
        Some(record) => record.generated.clone(),
        None => chat.content.chars().map(|c| c as u32).collect(),
    }
}

/// A timing summary for logs.
pub fn describe(timing: &StreamTiming) -> String {
    format!("{} prompt, {} out, ttft {:.3}s, decode {:.1} tok/s", timing.prompt_tokens, timing.completion_tokens,
        timing.ttft_s, timing.decode_tok_s())
}

#[cfg(test)]
mod tests {
    #[test]
    fn quality_diagnostic_probes_are_exempt_from_matched_speed_prompts() {
        let diagnostic=super::quality_diagnostic_probe();
        assert!(diagnostic.pair_exempt);
        for spec in [cuteafd_api::openai::probe::ProbeSpec { cold:true,no_speculation:true,
                record_rows:128,top_k:2,..super::quality_diagnostic_probe() },
            cuteafd_api::openai::probe::ProbeSpec { cold:true,record_rows:64,top_k:2,
                ..super::quality_diagnostic_probe() }] {
            assert!(spec.pair_exempt);
        }
        let source=include_str!("baseline.rs").split("#[cfg(test)]").next().unwrap();
        for (start,end) in [("fn spec_lossless(","/// What replays"),("fn template(","fn c1_c4("),
            ("fn c1_c4(","#[cfg(test)]")] {
            let body=source.split(start).nth(1).unwrap().split(end).next().unwrap();
            assert!(body.contains("quality_diagnostic_probe()"),"{start}");
        }
    }

    #[test]
    fn prefill_tail_sizing_failure_is_recorded_but_card_8k_stays_strict() {
        let mut card = crate::report::BasicCard::default();
        let error = || Err(anyhow::anyhow!("no exact 8296-token prefill after 16 variants"));
        assert!(super::card_prefill_prompts(&mut card, 8296, true, error()).unwrap().is_none());
        assert!(card.prefill_tail.is_none());
        let json = serde_json::to_value(&card).unwrap();
        assert_eq!(json["skipped_prefill"][0]["requested_tokens"], 8296);
        assert_eq!(json["skipped_prefill"][0]["label"], "8K w/tail");
        assert!(json["skipped_prefill"][0]["reason"].as_str().unwrap().contains("16 variants"));
        assert!(super::card_prefill_prompts(&mut card, 8192, false, error()).is_err());
        assert_eq!(card.skipped_prefill.len(), 1);
    }

    use super::*;
    use crate::report::Check;

    /// A fake server for the card's three C1 decodes: `/v1/stats` around each
    /// request (draft counters when `counters`), and with `thermal` a sampler whose
    /// per-interval summary shows the prose request power-capped throughout.
    fn content_fixture(counters: bool, thermal: bool) -> Vec<ContentRate> {
        use std::io::{Read, Write};
        use std::sync::{Arc, atomic::AtomicBool};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let mut chats = 0usize;
            for _ in 0..CONTENT.len() * (4 + usize::from(thermal)) {
                let (mut socket, _) = listener.accept().unwrap();
                socket.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
                let mut request = Vec::new();
                while !request.ends_with(b"\r\n\r\n") {
                    let mut byte = [0];
                    socket.read_exact(&mut byte).unwrap();
                    request.push(byte[0]);
                }
                let headers = String::from_utf8(request).unwrap();
                let chat = headers.starts_with("POST /v1/chat/completions ");
                let length = headers.lines().find_map(|line| line.split_once(':')
                    .filter(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                    .map(|(_, value)| value.trim().parse::<usize>().unwrap())).unwrap_or(0);
                let mut body = vec![0; length];
                socket.read_exact(&mut body).unwrap();
                let response = if chat {
                    let body: Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(body["max_tokens"], DECODE_TOKENS);
                    let (content, prompt) = CONTENT[chats];
                    // The exact fixed text of a first attempt, in every launch.
                    assert_eq!(body["messages"][0]["content"], card_decode_text(0, content, prompt));
                    chats += 1;
                    "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n".to_string()
                } else if headers.starts_with("GET /v1/thermal?from=") {
                    // The request just served: prose (the second) ran capped for all of it.
                    let capped = chats == 2;
                    let (any, clock, limit) = if capped { (1.4, 1800.0, 400.0) } else { (0.0, 2740.0, 520.0) };
                    json!({"now_s": 12.0, "available": true, "window": {"from_s": 10.0, "to_s": 11.4, "seconds": 1.4,
                        "gpus": [{"index": 0, "interval": {"covered_s": 1.4, "reason_covered_s": 1.4, "sm_clock_mean_mhz": clock,
                            "power_limit_mean_w": limit,
                            "throttle_s": {"sw_power_cap": any, "sw_thermal": 0.0, "hw_thermal": 0.0, "hw_power_brake": 0.0, "any": any}}}]}})
                        .to_string()
                } else if headers.starts_with("GET /v1/thermal ") {
                    if thermal { json!({"now_s": 10.0, "available": true}).to_string() } else { "{}".into() }
                } else {
                    assert!(headers.starts_with("GET /v1/stats "), "{headers}");
                    if counters {
                        json!({"totals": {"drafted_tokens": 100 + 8 * chats, "accepted_drafts": 20 + 6 * chats}}).to_string()
                    } else { "{}".into() }
                };
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    if chat { "text/event-stream" } else { "application/json" }, response.len(), response).unwrap();
            }
        });
        let client = Client::new(&base, None, Arc::new(AtomicBool::new(false)));
        let mut run = Run { client: &client, info: &ServerInfo::default(), progress: &Progress::default(),
            max_context: 32768, attempt: 0, baseline: Baseline { fingerprint: String::new(), run_id: String::new(),
                created: now_rfc3339(), card: BasicCard::default(), quality: Quality::default(),
                seconds: 0.0, thermal: None, fabric: vec![] } };
        decode_content(&mut run).unwrap();
        server.join().unwrap();
        assert_eq!(run.baseline.card.decode.len(), CONTENT.len());
        if thermal {
            // C1 (the code request) is also the card's first concurrency point.
            assert_eq!(run.baseline.card.concurrency[0].throttle, run.baseline.card.decode[0].throttle);
        }
        run.baseline.card.decode
    }

    fn content_acceptance_fixture(counters: bool) -> Vec<ContentRate> {
        content_fixture(counters, false)
    }

    #[test]
    fn each_card_decode_records_its_own_throttle_window() {
        let decode = content_fixture(true, true);
        let flags: Vec<_> = decode.iter().map(|d| d.throttle.as_ref().map(|t| t.verdict)).collect();
        use crate::throttle::Verdict;
        assert_eq!(flags, [Some(Verdict::Clean), Some(Verdict::Throttled), Some(Verdict::Clean)]);
        let prose = decode[1].throttle.as_ref().unwrap();
        assert_eq!((prose.throttle_s, prose.sm_clock_mean_mhz, prose.power_limit_mean_w), (1.4, Some(1800.0), Some(400.0)));
        assert_eq!(serde_json::to_value(&decode[1]).unwrap()["throttle"]["verdict"], "throttled");
        // No sampler: nothing is claimed either way.
        assert!(content_fixture(true, false).iter().all(|d| d.throttle.is_none()));
    }

    #[test]
    fn content_acceptance_records_each_timed_request_counter_delta() {
        for rate in content_acceptance_fixture(true) {
            assert_eq!(rate.acceptance, Some(0.75));
            assert_eq!(serde_json::to_value(&rate).unwrap()["acceptance"], 0.75);
        }
    }

    #[test]
    fn card_decode_records_each_fixed_prompt_identity() {
        let decode = content_acceptance_fixture(true);
        for (rate, (content, prompt)) in decode.iter().zip(CONTENT) {
            assert_eq!(rate.content, content);
            let identity = crate::text::prompt_sha256(&card_decode_text(0, content, prompt));
            assert_eq!(rate.prompt_sha256.as_deref(), Some(identity.as_str()));
            assert_eq!(serde_json::to_value(rate).unwrap()["prompt_sha256"], identity);
        }
    }

    #[test]
    fn card_speed_prompts_are_launch_stable_and_never_share_a_prefix_in_one_instance() {
        // Two launches of the same card: a fresh process computes the same texts.
        let launch = |attempt| {
            let mut texts: Vec<String> = CONTENT.iter().map(|(c, p)| card_decode_text(attempt, c, p)).collect();
            for width in [4usize, 8, 16] {
                texts.extend(card_wave_texts(attempt, width, 0));
                texts.extend(card_wave_texts(attempt, width, 1));
            }
            texts
        };
        assert_eq!(launch(0), launch(0));
        let code = card_decode_text(0, "code", CONTENT[0].1);
        assert_eq!(code, format!("[{}] {}", crate::text::decode_nonce("card/a0/decode/code"), CONTENT[0].1));
        // Neither CUTEAFD_BENCH_NONCE_SEED nor the order of other requests moves it.
        let _ = crate::text::nonce();
        assert_eq!(card_decode_text(0, "code", CONTENT[0].1), code);
        // Every request of one attempt leads with its own tag, and a rerun on the
        // same instance (attempt 1) shares none of them.
        let tag = |text: &String| text[..text.find(']').unwrap()].to_string();
        let first: std::collections::HashSet<_> = launch(0).iter().map(tag).collect();
        assert_eq!(first.len(), launch(0).len());
        assert!(launch(1).iter().map(tag).all(|t| !first.contains(&t)));
        let mut card = BasicCard { decode_prompts: Some(crate::text::DECODE_PROMPTS.into()), ..BasicCard::default() };
        assert_eq!(serde_json::to_value(&card).unwrap()["decode_prompts"], crate::text::DECODE_PROMPTS);
        card.decode_prompts = None;
        assert!(serde_json::to_value(&card).unwrap().get("decode_prompts").is_none());
    }

    #[test]
    fn content_acceptance_is_absent_without_server_counters() {
        for rate in content_acceptance_fixture(false) {
            assert_eq!(rate.acceptance, None);
        }
    }

    #[test]
    fn media_cache_fixture_rejects_ambiguous_or_missing_inputs() {
        for part in [json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}),
            json!({"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}})] {
            let body = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "notes"}, part]}]});
            assert_eq!(cache_fixture(&body).unwrap(), part);
            let mut twice = body.clone();
            twice["messages"][0]["content"].as_array_mut().unwrap().push(part);
            assert!(cache_fixture(&twice).is_err());
        }
        for body in [json!({"messages": []}), json!({"messages": [{"role": "user", "content": "text"}]}),
            json!({"messages": [{"role": "user", "content": [{"type": "video_url"}]}]})] {
            assert!(cache_fixture(&body).is_err());
        }
    }

    #[test]
    fn media_cache_fixtures_exercise_prompt_and_turn_exactness() {
        use cuteafd_api::openai::probe::{ProbeAudio, ProbeMedia};
        use std::sync::{Arc, atomic::AtomicBool};
        let client = Client::new("http://unused", None, Arc::new(AtomicBool::new(false)));
        let n = 9000;
        for image in [true, false] {
            for corrupt in [None, Some(1), Some(4)] {
                let fixture = if image { json!({"type": "image_url", "image_url": {"url": "fixture", "detail": "low"}}) }
                    else { json!({"type": "input_audio", "input_audio": {"data": "fixture", "format": "wav"}}) };
                let mut index = 0;
                let mut check = Check::new("cache_exact", "media");
                cache_exact_with(&client, &ServerInfo::default(), &mut check, Some(&fixture), |body, spec| {
                    let i = index; index += 1;
                    if image && i == 4 {
                        assert_eq!(body["messages"][0]["content"], "cache probe", "expanded image source belongs only in spec");
                    } else { assert_eq!(body["messages"][0]["content"][0], fixture); }
                    assert!(spec.no_speculation);
                    assert_eq!(spec.cold, i == 5);
                    assert_eq!(spec.output_dependent, i == 4);
                    assert_eq!(spec.prompt_ids.is_some(), i == 4);
                    let prompt = if i == 4 { n + TURN_TOKENS - 1 } else { n };
                    let count = [2, 2, TURN_TOKENS, TURN_TOKENS + 1, 2, 1][i];
                    assert_eq!(spec.record_rows, count);
                    let mut record = ProbeRecord { engine: Some("test".into()), prompt_ids: vec![1; prompt],
                        cached_tokens: if matches!(i, 1 | 3 | 4) { prompt } else { 0 },
                        generated: (prompt..prompt + count).map(|v| v as u32).collect(),
                        encoded: Some(i == 0), encode_ms: Some(if i == 0 { 2.5 } else { 0.0 }), ..Default::default() };
                    if image {
                        record.media = vec![ProbeMedia { start: 1, len: 2, kind: "image".into(), key: "ab".repeat(32),
                            grid: [1, 2, 4], identity: None, input_key: None, fixture: None, image_url: None }];
                    } else {
                        record.audio = vec![ProbeAudio { start: 1, len: 2, key: "ab".repeat(32), samples: 3840, pcm_sha256: "cd".repeat(32) }];
                    }
                    if i == 4 {
                        assert_eq!(spec.prompt_ids.as_ref().unwrap().len(), prompt);
                        let mut expected = record.media.clone();
                        if image { expected[0].image_url = Some(serde_json::from_value(fixture["image_url"].clone()).unwrap()); }
                        assert_eq!(spec.media, expected);
                        assert_eq!(spec.audio, record.audio);
                        spec.validate_media_geometries(cuteafd_core::media::ImageTokenGeometry::MERGED,
                            cuteafd_core::media::AudioTokenGeometry::PcmPatches { samples_per_token: 1920 }).unwrap();
                    }
                    if image { record.media[0].input_key = Some("ef".repeat(32)); }
                    for position in prompt..prompt + count {
                        record.rows.push(cuteafd_api::openai::probe::ProbeRow {
                            position, hash: if corrupt == Some(i) && position == prompt + 1 { "bad".into() }
                                else { position.to_string() }, ..Default::default() });
                    }
                    Ok(record)
                }).unwrap();
                assert_eq!(index, 6);
                assert_eq!(check.status, if corrupt.is_some() { CheckStatus::Fail } else { CheckStatus::Pass }, "{}", check.summary);
                assert_eq!(check.metrics["prompt_rows_compared"], 2);
                assert_eq!(check.metrics["turn_rows_compared"], 2);
            }
            assert!(cache_bound(&ProbeRecord::default(), &if image { json!({"type": "image_url"}) }
                else { json!({"type": "input_audio"}) }).is_err());
        }
    }

    #[test]
    fn short_continuation_keeps_the_prefix_and_appends_only_input_text_ids() {
        let prefix: Vec<_> = (0..10240).collect();
        let ids = cache_continuation_ids(&prefix).unwrap();
        assert_eq!(&ids[..prefix.len()], &prefix);
        assert_eq!(&ids[prefix.len()..], &prefix[prefix.len() - 128..prefix.len() - 64]);
        assert!(cache_continuation_ids(&[1; 127]).is_err());
    }

    #[test]
    fn continuation_coverage_requires_actual_multi_unit_final_call_and_fresh_seed() {
        let discovered: Vec<u32> = (0..9592).collect();
        let ids = cache_seed_ids(&discovered, 8256).unwrap();
        assert_eq!(ids.len(), 8256);
        assert_eq!(ids[0], 1336);
        assert!(cache_seed_ids(&[1; 9000], 8256).is_err());
        assert!(cache_seed_ids(&discovered, discovered.len()).is_err());
        let mut seed = ProbeRecord { prompt_ids: ids, last_prefill_units: Some(3), ..ProbeRecord::default() };
        let mut warm = ProbeRecord { prompt_ids: cache_continuation_ids(&seed.prompt_ids).unwrap(),
            cached_tokens: 8256, last_prefill_units: Some(1), ..ProbeRecord::default() };
        assert!(continuation_covered(&seed, &warm, 8256));
        for units in [None, Some(0), Some(1)] {
            seed.last_prefill_units = units;
            assert!(!continuation_covered(&seed, &warm, 8256));
        }
        seed.last_prefill_units = Some(3);
        seed.cached_tokens = 1;
        assert!(!continuation_covered(&seed, &warm, 8256));
        seed.cached_tokens = 0;
        warm.last_prefill_units = None;
        assert!(!continuation_covered(&seed, &warm, 8256));
        warm.last_prefill_units = Some(1);
        warm.cached_tokens -= 1;
        assert!(!continuation_covered(&seed, &warm, 8256));
    }

    #[test]
    fn continuation_kl_distinguishes_gross_drift_from_cold_noise() {
        use cuteafd_api::openai::probe::summarize;
        let record = |logits: &[f32]| ProbeRecord { prompt_ids: vec![1, 2],
            rows: vec![summarize(2, logits, usize::MAX, &[])], ..ProbeRecord::default() };
        let cold = record(&[0.0, 6.0, -4.0]);
        let noise = continuation_rows(&record(&[0.0001, 6.0, -4.0]), &cold).unwrap();
        assert_eq!(noise["top1"], 1);
        assert!(noise["kl"].as_f64().unwrap() < 1e-5);
        let missing = continuation_rows(&record(&[6.0, 0.0, -4.0]), &cold).unwrap();
        assert_eq!(missing["top1"], 0);
        assert!(missing["kl"].as_f64().unwrap() > 5.0);
        let mut incomplete = cold.clone();
        incomplete.rows[0].top.truncate(1);
        assert!(continuation_rows(&incomplete, &cold).is_err());
    }

    #[test]
    fn cache_prompts_cover_three_largest_prefill_units() {
        assert_eq!(cache_prompt_tokens(CACHE_DEFAULT_MINIMUM), CACHE_PROMPT_TOKENS);
        // 4096-row units (V4, Qwen) need 12288 model tokens; 10240 reference tokens gave 10173.
        for minimum in [CACHE_DEFAULT_MINIMUM, 3 * 4096] {
            let tokens = cache_prompt_tokens(minimum);
            assert_eq!(tokens - minimum, CACHE_PROMPT_TOKENS - CACHE_DEFAULT_MINIMUM);
            let (prompt, turn) = cache_prompts(minimum);
            for (text, seed) in [(prompt, 31), (turn, 57)] {
                let body = corpus(seed, tokens);
                assert!(text.contains(&body));
                assert!(body.len() > corpus(seed, minimum).len());
            }
        }
    }

    #[test]
    fn cache_coverage_requires_three_actual_model_units() {
        use crate::report::Setting;
        let mut info = ServerInfo::default();
        assert_eq!(cache_minimum_tokens(&info), 8256);
        for value in ["0", "auto", ""] {
            info.configuration.settings = vec![Setting { name: "prefill-rows".into(), value: Some(value.into()),
                ..Setting::default() }];
            assert_eq!(cache_minimum_tokens(&info), 8256);
        }
        info.configuration.settings = vec![Setting { name: "prefill-rows".into(), value: Some("4096".into()),
            ..Setting::default() }];
        assert_eq!(cache_minimum_tokens(&info), 12288);
        info.configuration.settings.push(Setting { name: "prefill-units".into(), value: Some("2752".into()),
            ..Setting::default() });
        let minimum = cache_minimum_tokens(&info);
        assert_eq!(minimum, 8256);
        for name in ["prompt", "turn prompt"] {
            let mut check = Check::new("cache_exact", "Prefix cache exactness");
            assert!(!cache_coverage(&mut check, name, 8121, minimum));
            assert_eq!(check.status, CheckStatus::Skipped);
            assert!(check.summary.contains("8121"));
            assert!(check.summary.contains("8256"));
            assert!(cache_coverage(&mut Check::new("cache_exact", "Prefix cache exactness"), name, minimum, minimum));
        }
    }

    #[test]
    fn concurrent_levels_respect_admission_and_card_memory() {
        use crate::report::Setting;
        let mut info = ServerInfo::default();
        assert_eq!(concurrent_levels(&info), vec![1, 4, 8]);
        for name in ["concurrency", "max-sequences"] {
            for (limit, levels) in [(0, vec![]), (1, vec![1]), (4, vec![1, 4]), (6, vec![1, 4]),
                (8, vec![1, 4, 8]), (16, vec![1, 4, 8, 16])] {
                info.configuration.settings = vec![Setting { name: name.into(), value: Some(limit.to_string()),
                    ..Setting::default() }];
                assert_eq!(concurrent_levels(&info), levels);
            }
        }
        info.configuration.settings.push(Setting { name: "coordinator-gpu-budget-gib".into(), value: Some("32".into()),
            ..Setting::default() });
        assert_eq!(concurrent_levels(&info), vec![1, 4, 8]);
        info.configuration.settings.pop();
        info.hardware.gpus.push(crate::report::Gpu { used: true, memory_mib: Some(32 * 1024), ..Default::default() });
        assert_eq!(concurrent_levels(&info), vec![1, 4, 8]);
    }

    #[test]
    fn estimate_includes_warm_and_timed_sweep_batches() {
        use crate::report::Setting;
        let rates = Rates { decode_tok_s: 50.0, prefill_tok_s: 1500.0, measured: true };
        let mut info = ServerInfo::default();
        info.configuration.settings = vec![Setting { name: "concurrency".into(), value: Some("16".into()),
            ..Setting::default() }];
        let expected: f64 = [4.0, 8.0, 16.0].into_iter().map(|width|
            2.0 * rates.seconds(width * 120.0, SWEEP_TOKENS as f64) * (1.0 + 0.08 * width)).sum();
        assert!((concurrent_estimate_s(&rates, &info) - expected).abs() < 1e-9);
        let full = estimate_s(&rates, &info);
        info.configuration.settings[0].value = Some("0".into());
        assert!((full - estimate_s(&rates, &info) - expected).abs() < 1e-9);
    }

    #[test]
    fn concurrent_rate_matches_sweep_and_preserves_batch_clock() {
        let timed = |sent, ttft_s, decode_s, completion_tokens| common::Timed { sent,
            chat: Chat { timing: StreamTiming { ttft_s, decode_s, completion_tokens,
                ..StreamTiming::default() }, ..Chat::default() } };
        let results = vec![timed(0.0, 1.0, 4.0, 321), timed(0.5, 1.5, 2.0, 161)];
        let expected = common::aggregate(&results);
        let rate = concurrent_rate(results, 9.0, speed::DISTINCT_PROMPTS, "wavehash".into(), None);
        assert_eq!(rate.width, 2);
        assert_eq!(rate.prompt_sha256.as_deref(), Some("wavehash"));
        assert_eq!((rate.prompts.as_deref(), rate.prompt_label()), (Some("distinct-v1"), "distinct prompts"));
        assert_eq!(rate.aggregate_tok_s, expected);
        // 320 + 160 emitted decode tokens over [1, 5], not a sum of stream rates.
        assert_eq!(rate.aggregate_tok_s, 120.0);
        assert_eq!(rate.per_stream_median_tok_s, 80.0);
        assert_eq!(rate.decode_s, 4.0);
        assert_eq!(rate.warmup_s, 9.0);
        assert_eq!(rate.runs[1].sent_s, 0.5);
        assert_eq!(rate.runs[1].timing.completion_tokens, 161);
    }

    #[test]
    fn row_noise_compares_the_shared_top_token_over_the_identical_prefix() {
        use cuteafd_api::openai::probe::ProbeRow;
        let row = |position, hash: &str, top: Vec<(u32, f32)>| ProbeRow { position, hash: hash.into(), top,
            ..ProbeRow::default() };
        let off = ProbeRecord { prompt_ids: vec![0; 10], rows: vec![row(10, "a", vec![(5, -0.1), (6, -2.0)]),
            row(11, "b", vec![(7, -0.5), (8, -1.0)]), row(12, "c", vec![(9, -0.2), (1, -3.0)]),
            row(13, "d", vec![(2, -0.3), (3, -0.4)])], ..ProbeRecord::default() };
        let on = ProbeRecord { prompt_ids: vec![0; 10], rows: vec![row(10, "a", vec![(5, -0.1), (6, -2.0)]),
            row(11, "x", vec![(7, -0.505), (8, -1.0)]), row(12, "y", vec![(9, -0.3), (1, -3.0)]),
            row(13, "z", vec![(3, -0.3), (2, -0.4)])], ..ProbeRecord::default() };
        // Position 13 is the flip: it is outside the identical prefix.
        let noise = RowNoise::between(&on, &off, 13);
        assert_eq!((noise.compared, noise.identical, noise.first_over, noise.first_differing), (3, 1, Some(2), Some(1)));
        assert!((noise.max - 0.1).abs() < 1e-6 && (noise.median - 0.005).abs() < 1e-6, "{noise:?}");
        assert!(noise.describe().contains("1 of 3 rows byte-identical"));
        assert_eq!(RowNoise::between(&on, &ProbeRecord::default(), 13).describe(), "");
    }

    #[test]
    fn a_divergence_keeps_what_replays_it() {
        let record = ProbeRecord { prompt_ids: vec![3, 1, 4], ..ProbeRecord::default() };
        let text = format!("[{}] {}", "0a1b2c3d4e", CONTENT[0].1);
        assert_eq!(replay(&crate::report::Configuration::default(), "0a1b2c3d4e", &text, 128, &record), json!({"nonce": "0a1b2c3d4e", "text": text,
            "max_tokens": 128, "thinking": "disabled", "temperature": 0, "prompt_ids": [3, 1, 4]}));
    }

    #[test]
    fn prefix_noise_diagnostic_contains_only_compared_positions_and_numbers() {
        use cuteafd_api::openai::probe::ProbeRow;
        let row = |position, token, probability, hash: &str| ProbeRow {
            position, hash: hash.into(), top: vec![(token, probability)], ..ProbeRow::default()
        };
        let off = ProbeRecord { prompt_ids: vec![777; 10], rows: vec![
            row(9, 900, -0.5, "prompt"), row(10, 901, -0.5, "same"),
            row(11, 902, -0.5, "off"), row(12, 903, -0.5, "flip"),
            row(13, 904, -0.5, "after"),
        ], ..ProbeRecord::default() };
        let on = ProbeRecord { prompt_ids: off.prompt_ids.clone(), rows: vec![
            row(9, 900, -0.75, "prompt-other"), row(10, 901, -0.5, "same"),
            row(11, 902, -0.75, "on"), row(12, 905, -0.5, "different-top"),
            row(13, 904, -0.75, "after-other"),
        ], ..ProbeRecord::default() };
        let noise = RowNoise::between(&on, &off, 13);
        let mut check = Check::default();
        check.set("prefix_noise_rows", json!(&noise.rows));
        assert_eq!(check.metrics["prefix_noise_rows"], json!([
            {"generated_index": 0, "position": 10, "delta": 0.0, "hash_exact": true},
            {"generated_index": 1, "position": 11, "delta": 0.25, "hash_exact": false},
        ]));
        assert_eq!(noise.compared, noise.rows.len());
        assert_eq!((noise.max, noise.median), (0.25, 0.25));
    }

    /// A record of `prompt` prompt ids with `cached` restored, rows `(position, hash)` and `generated`.
    fn record(prompt: usize, cached: usize, rows: &[(usize, &str)], generated: &[u32]) -> ProbeRecord {
        use cuteafd_api::openai::probe::ProbeRow;
        ProbeRecord { engine: Some("test".into()), prompt_ids: vec![1; prompt], cached_tokens: cached,
            rows: rows.iter().map(|&(position, hash)| ProbeRow { position, hash: hash.into(), ..ProbeRow::default() })
                .collect(),
            generated: generated.to_vec(), ..ProbeRecord::default() }
    }

    /// Prompt end at 100 (rows 100, 101); a 3-token turn at 50 (rows 50..53), its reference (one
    /// token more, rows 50..54), the turn's tokens again from the turn snapshot (rows 52, 53) and a
    /// cold recompute (row 50).
    fn restores(reference_cached: usize, reference_rows: &[(usize, &str)], again_rows: &[(usize, &str)],
        cold_row: &str) -> Restores {
        let first = record(100, 0, &[(100, "p0"), (101, "p1")], &[7, 8]);
        let restored = record(100, 100, &[(100, "p0"), (101, "p1")], &[7, 8]);
        let turn = record(50, 0, &[(50, "t0"), (51, "t1"), (52, "t2")], &[4, 5, 6]);
        let reference = record(50, reference_cached, reference_rows, &[4, 5, 6, 9]);
        let again = record(52, 52, again_rows, &[6, 9]);
        let cold = record(50, 0, &[(50, cold_row)], &[4]);
        Restores::judge(&first, &restored, &turn, &reference, &again, &cold)
    }

    const REFERENCE: [(usize, &str); 4] = [(50, "t0"), (51, "t1"), (52, "t2"), (53, "t3")];

    #[test]
    fn turn_end_restores_compare_with_their_snapshot_not_a_cold_recompute() {
        // A cold prefill that rounds differently (Spark FP32 atomics) is reported, not a failure.
        let verdict = restores(50, &REFERENCE, &[(52, "t2"), (53, "t3")], "cold");
        assert_eq!(verdict.status(), CheckStatus::Pass, "{verdict:?}");
        assert_eq!((verdict.turn.compared, verdict.turn_prompt.compared), (2, 3));
        assert!(verdict.summary().contains("turn end: 52 restored, 2 rows byte-identical"), "{}", verdict.summary());
        assert!(verdict.summary().contains("cold recompute differs"), "{}", verdict.summary());
        assert!(restores(50, &REFERENCE, &[(52, "t2"), (53, "t3")], "t0").summary().contains("cold recompute identical"));
    }

    #[test]
    fn turn_end_state_that_restores_inexactly_fails() {
        // The retained row is right but the decode step on the restored state is not.
        let verdict = restores(50, &REFERENCE, &[(52, "t2"), (53, "bad")], "t0");
        assert_eq!(verdict.status(), CheckStatus::Fail);
        assert!(verdict.summary().contains("rows DIFFER at [53]"), "{}", verdict.summary());
        // The turn's prompt restored inexactly: its decode rows differ from the turn's own.
        let verdict = restores(50, &[(50, "t0"), (51, "x"), (52, "y"), (53, "z")], &[(52, "y"), (53, "z")], "t0");
        assert_eq!(verdict.status(), CheckStatus::Fail);
        assert!(verdict.summary().contains("turn's prompt: 50 restored, rows DIFFER at [51, 52]"), "{}", verdict.summary());
    }

    #[test]
    fn without_a_prompt_restore_the_turn_compares_with_its_own_row() {
        // The reference recomputed its prefill (no hit) and rounded differently: the turn snapshot
        // is judged on the row the turn itself produced, and the check stays informational.
        let verdict = restores(0, &[(50, "c0"), (51, "c1"), (52, "c2"), (53, "c3")], &[(52, "t2"), (53, "t3")], "c0");
        assert_eq!(verdict.status(), CheckStatus::Info, "{verdict:?}");
        assert_eq!((verdict.turn.compared, verdict.turn.differ.len()), (1, 0));
        let verdict = restores(0, &[(50, "c0")], &[(52, "bad"), (53, "t3")], "c0");
        assert_eq!(verdict.status(), CheckStatus::Fail);
    }

    /// The three requests of the host check on a scripted engine. `cached`: rows the turn took from the
    /// device; `row`: the hash of the turn's third row after the restore.
    fn host_check(cached: usize, host: bool, answer: usize, row: &str) -> (Check, Vec<ProbeSpec>) {
        host_check_rows(cached, host, answer, row, TURN_TOKENS, 0)
    }

    /// [`host_check`] with `rows` rows recorded after the restore, which leaves out `missing` prompt tokens.
    fn host_check_rows(cached: usize, host: bool, answer: usize, row: &str, rows: usize, missing: usize) -> (Check, Vec<ProbeSpec>) {
        let client = Client::new("http://unused", None, std::sync::Arc::default());
        let mut check = Check::new("cache_exact", "host");
        check.status = CheckStatus::Pass;
        check.summary = "prompt end: 9 restored".into();
        let mut specs = Vec::new();
        let text: Vec<u32> = (0..9000).collect();
        cache_host(&client, &mut check, &text, |_, spec| {
            let ids = spec.prompt_ids.clone().unwrap();
            let (at, i) = (ids.len(), specs.len());
            let count = [answer, spec.record_rows, rows][i];
            let recorded: Vec<_> = (0..count).map(|n| (at + n, if i == 2 && n == 2 { row } else { "t" })).collect();
            let mut answered = record(at, [0, cached, at - missing][i], &recorded, &(20_000..20_000 + count as u32).collect::<Vec<_>>());
            answered.prompt_ids = ids;
            specs.push(spec);
            Ok((answered, i == 2 && host))
        }).unwrap();
        (check, specs)
    }

    #[test]
    fn a_turn_restored_from_the_host_must_give_its_own_rows() {
        let (check, specs) = host_check(HOST_SHARED - HOST_DECODED, true, HOST_ANSWER, "t");
        assert_eq!(check.status, CheckStatus::Pass, "{}", check.summary);
        assert_eq!(check.metrics["host_covered"], true);
        assert!(check.summary.starts_with("prompt end: 9 restored · from the host: 3074 restored, 24 rows"), "{}", check.summary);
        // The short request writes the shared pages; the turn leaves its answer behind them and before its end.
        let ids = |i: usize| specs[i].prompt_ids.as_ref().unwrap();
        assert_eq!(ids(0)[..], ids(1)[..HOST_SHARED - HOST_DECODED]);
        assert_eq!(ids(1)[HOST_SHARED - HOST_DECODED..HOST_SHARED + 2], (20_000..20_034).collect::<Vec<u32>>());
        assert_ne!(ids(1)[HOST_SHARED + 2], 20_034);
        assert_eq!(ids(1), ids(2));
        assert_eq!(specs.iter().map(|s| s.from_host).collect::<Vec<_>>(), [false, false, true]);
        assert!(specs.iter().all(|s| s.no_speculation && !s.cold));
        // Other bits after the restore.
        let (check, _) = host_check(0, true, HOST_ANSWER, "other");
        assert_eq!(check.status, CheckStatus::Fail);
        assert!(check.summary.contains("from the host: 3074 restored, rows DIFFER at [3076]"), "{}", check.summary);
    }

    #[test]
    fn a_host_restore_that_proves_nothing_is_reported_as_not_covered() {
        // No host tier; the turn took the shared pages from the device; the short answer ended too early.
        for (cached, host, answer) in [(0, false, HOST_ANSWER), (HOST_SHARED, true, HOST_ANSWER), (0, true, 5)] {
            let (check, _) = host_check(cached, host, answer, "t");
            assert_eq!((check.status, &check.metrics["host_covered"]), (CheckStatus::Pass, &json!(false)), "{}", check.summary);
            assert!(check.summary.contains("not covered"), "{}", check.summary);
        }
        for (rows, missing, reason) in [(0, 0, Some("fewer than two rows compared")), (1, 0, Some("fewer than two rows compared")),
            (2, 0, None), (TURN_TOKENS, 1, Some("the prompt did not come back whole"))] {
            let (check, _) = host_check_rows(0, true, HOST_ANSWER, "t", rows, missing);
            assert_eq!((check.status, &check.metrics["host_covered"]), (CheckStatus::Pass, &json!(reason.is_none())), "{}", check.summary);
            assert_eq!(check.metrics["host_rows_compared"], rows);
            let line = check.summary.split("from the host: ").nth(1).unwrap();
            match reason {
                Some(reason) => assert!(line.starts_with(&format!("not covered, {reason} (")), "{line}"),
                None => assert_eq!(line, "3074 restored, 2 rows byte-identical"),
            }
        }
        // Rows that differ after a device restore are the other verdicts' business, after a host restore never fine.
        assert_eq!(host_check(0, false, HOST_ANSWER, "other").0.status, CheckStatus::Pass);
        assert_eq!(host_check(HOST_SHARED, true, HOST_ANSWER, "other").0.status, CheckStatus::Fail);
    }

    fn check(id: &str, status: CheckStatus, metrics: Value) -> Check {
        Check { id: id.into(), status, metrics: metrics.as_object().cloned().unwrap_or_default(), ..Check::default() }
    }

    #[test]
    fn a_flip_after_verify_rounding_is_informational_only_when_decode_repeats() {
        let noise = |compared, identical| RowNoise { compared, identical, max: 0.001, median: 0.0001,
            ..RowNoise::default() };
        // A near tie passes whatever else holds.
        assert_eq!(flip_verdict(true, false, &noise(0, 0)), CheckStatus::Pass);
        // Deterministic decode, and drafted rows differed before the flip: rounding.
        assert_eq!(flip_verdict(false, true, &noise(30, 2)), CheckStatus::Info);
        // Plain decode does not repeat: the comparison proves nothing.
        assert_eq!(flip_verdict(false, false, &noise(30, 2)), CheckStatus::Fail);
        // Byte-identical rows up to a large flip: state, not rounding.
        assert_eq!(flip_verdict(false, true, &noise(30, 30)), CheckStatus::Fail);
        // A flip at the first token leaves no pre-flip evidence.
        assert_eq!(flip_verdict(false, true, &noise(0, 0)), CheckStatus::Fail);
        for max in [0.050001, 0.4, f64::INFINITY, f64::NAN] {
            let noisy = RowNoise { max, ..noise(30, 2) };
            assert_eq!(flip_verdict(false, true, &noisy), CheckStatus::Fail);
        }
        assert_eq!(flip_verdict(false, true, &RowNoise { max: TIE_NATS, ..noise(30, 2) }), CheckStatus::Info);
    }

    #[test]
    fn small_speculation_flips_are_reported_not_gated() {
        let quality = |margin: f64, identical: u64, noise: Option<f64>| {
            let mut q = Quality::default();
            q.checks.push(check("spec_lossless", CheckStatus::Fail,
                json!({"divergence_margin": margin, "prefix_noise_max": noise,
                    "tokens": 128, "repeat_identical_prefix": 128, "repeat_rows_identical": 128,
                    "prefix_rows_compared": 30, "prefix_rows_identical": 2})));
            q.checks.push(check("c1_c4", CheckStatus::Info, json!({"identical": identical})));
            batch_variant_speculation(&mut q);
            q.checks[0].status
        };
        assert_eq!(quality(0.28, 0, Some(0.001)), CheckStatus::Info);
        assert_eq!(quality(0.12, 4, Some(TIE_NATS)), CheckStatus::Info);
        assert_eq!(quality(1.2, 0, Some(0.001)), CheckStatus::Fail);
        assert_eq!(quality(0.12, 0, Some(0.4)), CheckStatus::Fail);
        assert_eq!(quality(0.12, 0, Some(0.050001)), CheckStatus::Fail);
        assert_eq!(quality(0.12, 0, None), CheckStatus::Fail);
        for (compared, identical) in [(0, 0), (30, 30)] {
            let mut q = Quality::default();
            q.checks.push(check("spec_lossless", CheckStatus::Fail, json!({
                "divergence_margin": 0.12, "prefix_noise_max": 0.001,
                "tokens": 128, "repeat_identical_prefix": 128, "repeat_rows_identical": 128,
                "prefix_rows_compared": compared, "prefix_rows_identical": identical
            })));
            batch_variant_speculation(&mut q);
            assert_eq!(q.checks[0].status, CheckStatus::Fail);
        }
        for repeats in [0, 127] {
            let mut q = Quality::default();
            q.checks.push(check("spec_lossless", CheckStatus::Fail, json!({
                "divergence_margin": 0.12, "prefix_noise_max": 0.001,
                "tokens": 128, "repeat_identical_prefix": repeats, "repeat_rows_identical": repeats,
                "prefix_rows_compared": 30, "prefix_rows_identical": 2
            })));
            batch_variant_speculation(&mut q);
            assert_eq!(q.checks[0].status, CheckStatus::Fail);
        }
    }

    #[test]
    fn template_uses_2048_budget_and_diagnoses_missing_tool_call() {
        use std::io::{BufRead, BufReader, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || (0..4).map(|i| {
            let (mut s, _) = listener.accept().unwrap();
            let (mut r, mut len, mut line) = (BufReader::new(s.try_clone().unwrap()), 0usize, String::new());
            while r.read_line(&mut line).unwrap() > 2 {
                if let Some((_, v)) = line.split_once(':').filter(|(k, _)| k.eq_ignore_ascii_case("content-length")) { len = v.trim().parse().unwrap(); }
                line.clear();
            }
            let mut body = vec![0; len]; r.read_exact(&mut body).unwrap();
            let (st, ct, resp) = if i == 1 { ("400 Bad Request", "application/json", "{}") } else { ("200 OK", "text/event-stream",
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\",\"content\":\"ans\"},\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2048}}\n\ndata: [DONE]\n\n") };
            write!(s, "HTTP/1.1 {st}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len()).unwrap();
            serde_json::from_slice::<Value>(&body).unwrap()
        }).collect::<Vec<_>>());
        let mut client = Client::new(&format!("http://{addr}"), None, std::sync::Arc::default()).with_local_probes();
        let run_one = |client: &Client| {
            let mut check = Check::new("template", "Template round trip");
            let mut run = Run { client, info: &ServerInfo::default(), progress: &Progress::default(), max_context: 32768, attempt: 0,
                baseline: Baseline { fingerprint: String::new(), run_id: String::new(), created: now_rfc3339(),
                    card: BasicCard::default(), quality: Quality::default(), seconds: 0.0, thermal: None, fabric: vec![] } };
            template(&mut run, &mut check).unwrap();
            check
        };
        let fail = run_one(&client);
        assert_eq!((fail.status, fail.metrics["reasoning_chars"].as_u64(), fail.metrics["content_chars"].as_u64()), (CheckStatus::Fail, Some(5), Some(3)));
        assert!(fail.summary.contains("reasoning=5 content=3"), "{}", fail.summary);
        client.configuration.supports_tools = Some(false);
        let unprobed = run_one(&client);
        assert_eq!(unprobed.status, CheckStatus::Info, "{}", unprobed.summary);
        let bodies = server.join().unwrap();
        assert_eq!((bodies[0]["max_tokens"].as_u64(), bodies[2]["max_tokens"].as_u64()), (Some(2048), Some(2048)));
        // Only the tools can be what the server refuses.
        let mut keys: Vec<_> = bodies[1].as_object().unwrap().keys().map(String::as_str)
            .filter(|key| ["tools", "tool_choice", "thinking", "reasoning_effort"].contains(key)).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["tools"]);
    }

    /// What the scripted model and its server do with a reply.
    #[derive(Clone, Copy, PartialEq)]
    enum Script {
        /// The tokenizer's own tokens.
        Good,
        /// A full stop and a paragraph break as two tokens, where the tokenizer has one.
        Split,
        /// The answer stops at the token limit inside a tool call, which the server drops.
        CutCall,
        /// The reasoning, split like `Split`, stops at the token limit before any answer.
        CutThought,
        /// The template leaves the opening of a new answer out of earlier ones.
        Reopened,
        /// The template leaves out the reasoning of an earlier answer without a tool call.
        Unreasoned,
        /// The cache keeps nothing.
        Uncached,
    }

    /// Bytes as tokens, except for a full stop with a paragraph break.
    fn tokens(text: &str) -> Vec<u32> {
        let mut parts = text.split(".\n\n");
        let mut ids: Vec<u32> = parts.next().unwrap().bytes().map(u32::from).collect();
        for part in parts {
            ids.push(STOP_BREAK);
            ids.extend(part.bytes().map(u32::from));
        }
        ids
    }
    const STOP_BREAK: u32 = 300;
    const END: u32 = 301;
    const OPEN: [u32; 2] = [302, 303];

    /// A checkpoint's template: the instruction of a forced tool stands before the messages, or behind them (Kimi).
    fn rendered(body: &Value, script: Script, choice_last: bool) -> Vec<u32> {
        let choice = body.get("tool_choice").map_or(vec![], |choice| tokens(&choice.to_string()));
        let mut ids = if choice_last { vec![] } else { choice.clone() };
        for message in body["messages"].as_array().unwrap() {
            let text = |key: &str| message[key].as_str().unwrap_or("").to_string();
            if message["role"] == "assistant" && script != Script::Reopened { ids.extend(OPEN); }
            if script != Script::Unreasoned || message.get("tool_calls").is_some() { ids.extend(tokens(&text("reasoning_content"))); }
            ids.extend(tokens(&text("content")));
            if let Some(call) = message["tool_calls"].get(0) { ids.extend(tokens(call["function"]["arguments"].as_str().unwrap())); }
            ids.push(END);
        }
        if choice_last { ids.extend(choice); }
        ids.extend(OPEN);
        ids
    }

    /// The template check against a scripted engine: its verdict and the requests it sent.
    fn scripted_template(script: Script, family: &str) -> (Check, Vec<Value>) {
        use std::io::{BufRead, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let kimi = family == "kimi_k3";
        let server = std::thread::spawn(move || {
            let mut written: Vec<u32> = Vec::new();
            (0..4).map(|_| {
                let (mut socket, _) = listener.accept().unwrap();
                let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
                let (mut id, mut length) = (String::new(), 0usize);
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" { break; }
                    let lower = line.to_lowercase();
                    if let Some(v) = lower.strip_prefix(&format!("{}:", cuteafd_api::openai::probe::HEADER)) { id = v.trim().into(); }
                    if let Some(v) = lower.strip_prefix("content-length:") { length = v.trim().parse().unwrap(); }
                }
                let mut bytes = vec![0; length];
                reader.read_exact(&mut bytes).unwrap();
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                let prompt = rendered(&body, script, kimi);
                let probe = cuteafd_api::openai::probe::registry().claim(&id).expect("registered probe");
                let (delta, finish, reply) = if body["max_tokens"] == 1 {
                    (json!({"content": "x"}), "length", vec![120])
                } else if body.get("tools").is_some() {
                    let arguments = "{\"city\":\"Paris\"}";
                    (json!({"reasoning_content": "Paris.", "tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                        "function": {"name": "get_weather", "arguments": arguments}}]}), "tool_calls",
                        [tokens("Paris."), tokens(arguments), vec![END]].concat())
                } else {
                    let text = "Cold air sinks.\n\nHeat leaves.\n\nDone";
                    let mut reply = tokens(text);
                    match script {
                        Script::Split | Script::CutThought => reply = reply.into_iter().flat_map(|id| if id == STOP_BREAK { vec![46, 10, 10] }
                            else { vec![id] }).collect(),
                        Script::CutCall => reply.extend([400, 401, 402]),
                        _ => {}
                    }
                    let cut = matches!(script, Script::CutCall | Script::CutThought);
                    if !cut { reply.push(END); }
                    if script == Script::Unreasoned { reply.splice(..0, tokens("Cold.")); }
                    let (reasoning, content) = match script {
                        Script::Unreasoned => ("Cold.", text),
                        Script::CutThought => (text, ""),
                        _ => ("", text),
                    };
                    (json!({"reasoning_content": reasoning, "content": content}), if cut { "length" } else { "stop" }, reply)
                };
                let cached = if script == Script::Uncached { 0 } else {
                    written.iter().zip(&prompt).take_while(|(a, b)| a == b).count().min(written.len().saturating_sub(1))
                };
                probe.admitted("scripted", &prompt, cached);
                for &token in &reply { probe.token(token); }
                written = [prompt, reply].concat();
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {}\n\ndata: [DONE]\n\n",
                    json!({"choices": [{"delta": delta, "finish_reason": finish}]})).unwrap();
                body
            }).collect::<Vec<_>>()
        });
        let client = Client::new(&format!("http://{addr}"), None, std::sync::Arc::default()).with_local_probes();
        let info = ServerInfo { family: Some(family.into()), ..ServerInfo::default() };
        let mut check = Check::new("template", "Template round trip");
        let mut run = Run { client: &client, info: &info, progress: &Progress::default(), max_context: 32768, attempt: 0,
            baseline: Baseline { fingerprint: String::new(), run_id: String::new(), created: now_rfc3339(),
                card: BasicCard::default(), quality: Quality::default(), seconds: 0.0, thermal: None, fabric: vec![] } };
        template(&mut run, &mut check).unwrap();
        (check, server.join().unwrap())
    }

    #[test]
    fn template_passes_when_replies_come_back_token_for_token() {
        // The choice shapes the prompt, so both requests carry it; behind the messages it can never repeat.
        for (family, choice) in [("step5", true), ("kimi_k3", false)] {
            let (check, bodies) = scripted_template(Script::Good, family);
            assert_eq!(check.status, CheckStatus::Pass, "{}", check.summary);
            for reply in ["tool_call", "paragraphs"] {
                let trip = &check.metrics[reply];
                assert_eq!(trip["returned"], "same", "{trip}");
                let count = |key: &str| trip[key].as_u64().unwrap();
                assert_eq!(count("cached_tokens") + 1, count("prompt_tokens") + count("reply_tokens"));
            }
            for body in &bodies[..2] { assert_eq!(body.get("tool_choice").is_some(), choice, "{family}"); }
            // Nothing but the messages and the output limit differs between the two requests of a conversation.
            for pair in bodies.chunks(2) {
                let [mut a, mut b] = [pair[0].clone(), pair[1].clone()];
                for body in [&mut a, &mut b] { for key in ["messages", "max_tokens"] { body.as_object_mut().unwrap().remove(key); } }
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn template_fails_where_a_reply_comes_back_with_other_tokens() {
        let (check, _) = scripted_template(Script::Split, "hy4_flash");
        assert_eq!(check.status, CheckStatus::Fail, "{}", check.summary);
        let trip = &check.metrics["paragraphs"];
        assert_eq!((&trip["returned"], &trip["reply_same"]), (&json!("changed"), &json!("Cold air sinks".len())), "{trip}");
        assert_eq!((&trip["wrote"], &trip["rendered"]), (&json!([46, 10, 10, 72]), &json!([STOP_BREAK, 72, 101, 97])));
        let from = trip["prompt_tokens"].as_u64().unwrap() + 14;
        assert!(check.summary.contains(&format!("paragraphs: OTHER TOKENS: differs from token {from} of")), "{}", check.summary);
        assert_eq!(check.metrics["tool_call"]["returned"], "same");
    }

    /// Small ids as words, two of them as the markers of the reasoning.
    fn words(ids: &[u32]) -> Result<String> {
        Ok(ids.iter().map(|id| match *id { 302 => "<think>".into(), 303 => "</think>".into(), 304 => "\n\n".into(),
            END => "<end>".into(), id => format!("w{id} ") }).collect())
    }

    fn parts(reply: &[u32], reasoning: &str, answer: &str) -> Result<Parts> {
        Parts::find(reply, reasoning, answer, words, |id, _| [302, 303, END].contains(&id))
    }

    #[test]
    fn template_accepts_missing_reasoning_but_no_missing_answer() {
        let record = |prompt_ids: &[u32], generated: &[u32], cached_tokens: usize| ProbeRecord { prompt_ids: prompt_ids.into(),
            generated: generated.into(), cached_tokens, ..ProbeRecord::default() };
        let (think, close, gap) = (302, 303, 304);
        // The reasoning 7 8 9, then the answer 20 to 23; the prompt has three tokens.
        let first = record(&[1, 2, think], &[7, 8, 9, close, gap, 20, 21, 22, 23, END], 0);
        let found = parts(&first.generated, "w7 w8 w9", "w20 w21 w22 w23").unwrap();
        assert_eq!((found.reasoning, found.answer), (0..3, 5..9));
        use Returned::{Changed, Uncached, Unreasoned};
        for (next, cached, returned) in [
            // The template closes the block at once, writes the close alone (V4.1), or neither marker (Qwen3.5).
            (&[1, 2, think, close, gap, 20, 21, 22, 23, END, 5][..], 3, Unreasoned),
            (&[1, 2, close, gap, 20, 21, 22, 23, END, 5], 0, Unreasoned),
            (&[1, 2, 20, 21, 22, 23, END, 5], 0, Unreasoned),
            // The prompt before the reasoning is still expected from the cache.
            (&[1, 2, think, close, gap, 20, 21, 22, 23, END, 5], 0, Uncached),
            // Answer tokens lost at its start, in its middle and at its end, or split differently.
            (&[1, 2, think, 21, 22, 23, END, 5], 3, Changed),
            (&[1, 2, think, close, gap, 21, 22, 23, END, 5], 3, Changed),
            (&[1, 2, think, close, gap, 20, 22, 23, END, 5], 3, Changed),
            (&[1, 2, think, close, gap, 20, 21, 22, END, 5], 3, Changed),
            (&[1, 2, think, close, gap, 20, 30, 23, END, 5], 3, Changed),
            // Only a part of the reasoning is missing.
            (&[1, 2, think, 7, close, gap, 20, 21, 22, 23, END, 5], 3, Changed),
            (&[1, 2, think, 9, close, gap, 20, 21, 22, 23, END, 5], 3, Changed),
        ] {
            let trip = RoundTrip::judge(&first, &record(next, &[120], cached), false, true,
                Some(parts(&first.generated, "w7 w8 w9", "w20 w21 w22 w23")));
            assert_eq!(trip.returned, returned, "{next:?}: {}", trip.describe());
        }
        // One token of reasoning and no marker: the answer's first token is no marker either.
        let first = record(&[1, 2, 3], &[7, 20, 21, END], 0);
        for (next, returned) in [(&[1, 2, 3, 21, END, 5][..], Changed), (&[1, 2, 3, 20, 21, END, 5], Unreasoned)] {
            let parts = parts(&first.generated, "w7", "w20 w21");
            let trip = RoundTrip::judge(&first, &record(next, &[120], 3), false, true, Some(parts));
            assert_eq!(trip.returned, returned, "{next:?}: {}", trip.describe());
        }
    }

    #[test]
    fn template_needs_the_last_visible_token_of_every_reply() {
        use Returned::{Changed, Cut, Reopened, Same, Uncached, Unreasoned};
        let (close, other_end) = (303, 305);
        let judge = |cut: bool, next: &[u32], cached_tokens: usize, thought: bool| {
            let mut generated = vec![7, close, 20, 21, 22];
            if !cut { generated.push(END); }
            let parts = thought.then(|| parts(&generated, "w7", "w20 w21 w22"));
            let first = ProbeRecord { prompt_ids: vec![1, 2, 3], generated, ..ProbeRecord::default() };
            RoundTrip::judge(&first, &ProbeRecord { prompt_ids: next.into(), cached_tokens, ..ProbeRecord::default() }, cut, true, parts).returned
        };
        for cut in [false, true] {
            // All that comes from the cache: the prompt and the reply without its last token.
            let all = if cut { 7 } else { 8 };
            // What stands before the answer: all of it, no reasoning, also no opening, only no opening.
            for (before, cached, whole) in [(&[1, 2, 3, 7, close][..], all, Same), (&[1, 2, 3, close], 3, Unreasoned),
                (&[1, 2, close], 0, Unreasoned), (&[1, 2, 7, close], 0, Reopened)] {
                let lost = if cut { Cut } else { Changed };
                for (answer, returned) in [(&[20, 21, 22, END, 5][..], whole), (&[20, 21, 22, other_end, 5], whole),
                    (&[20, 21, END, 5], lost), (&[20, 21, 5], lost)] {
                    let next = [before, answer].concat();
                    // Only a missing reasoning needs to be known as such.
                    for thought in [true, false] {
                        if !thought && whole == Unreasoned { continue; }
                        assert_eq!(judge(cut, &next, cached, thought), returned, "cut {cut}, thought {thought}, {next:?}");
                    }
                    if returned == whole && cached > 0 {
                        assert_eq!(judge(cut, &next, cached - 1, true), Uncached, "cut {cut}, {next:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn template_excuses_a_cut_reply_only_at_its_end() {
        use Returned::{Changed, Cut};
        let (think, close, gap, other) = (302, 303, 304, 90);
        let judge = |reply: &[u32], next: &[&[u32]], parts: Option<Result<Parts>>| {
            let first = ProbeRecord { prompt_ids: vec![1, 2, think], generated: reply.into(), ..ProbeRecord::default() };
            RoundTrip::judge(&first, &ProbeRecord { prompt_ids: next.concat(), cached_tokens: 3, ..ProbeRecord::default() }, true, true, parts).returned
        };
        let text: Vec<u32> = (20..40).collect();
        let (first, middle) = ([&[other][..], &text[1..]].concat(), [&text[..9], &[other], &text[10..]].concat());
        let last = [&text[..18], &[other]].concat();
        let (open, end) = (&[1, 2, think][..], &[END, 5][..]);

        // One text, an answer without reasoning or an unfinished reasoning, which the template closes.
        for tail in [end, &[close, gap, END, 5]] {
            for (back, returned) in [(&first, Changed), (&middle, Changed), (&last, Cut)] {
                assert_eq!(judge(&text, &[open, back, tail], None), returned, "{back:?}, {tail:?}");
            }
        }
        // The template drops the unfinished reasoning, with a closed block, the opening alone, or no opening.
        for next in [&[1, 2, think, close, gap, END, 5][..], &[1, 2, think, END, 5], &[1, 2, END, 5]] {
            assert_eq!(judge(&text, &[next], None), Cut, "{next:?}");
        }
        // The server drops an open tool call, however long.
        let called = [&text[..], &(400..430).collect::<Vec<_>>()[..]].concat();
        for (back, returned) in [(&text, Cut), (&first, Changed), (&middle, Changed)] {
            assert_eq!(judge(&called, &[open, back, end], None), returned, "{back:?}");
        }
        // The template drops the finished reasoning before a cut answer.
        let reply = [&[7, 8, 9, close, gap][..], &text[..]].concat();
        let answer = words(&text).unwrap();
        for (back, returned) in [(&first, Changed), (&middle, Changed), (&last, Cut)] {
            for before in [&[1, 2, think, close, gap][..], &[1, 2]] {
                let parts = parts(&reply, "w7 w8 w9", &answer).unwrap();
                assert_eq!(judge(&reply, &[before, back, end], Some(Ok(parts))), returned, "{before:?}, {back:?}");
            }
        }
    }

    #[test]
    fn template_fails_every_early_prompt_change() {
        use Returned::{Changed, Cut, Reopened, Unreasoned};
        // The prompt ends with the opening of the new answer, 302 303; its third token comes back differently.
        let prompt: Vec<u32> = (1..=20).chain(OPEN).collect();
        let early = [&prompt[..2], &[90], &prompt[3..]].concat();
        let judge = |cut: bool, reply: &[u32], next: &[&[u32]], parts: Option<Result<Parts>>| {
            let first = ProbeRecord { prompt_ids: prompt.clone(), generated: reply.into(), ..ProbeRecord::default() };
            RoundTrip::judge(&first, &ProbeRecord { prompt_ids: next.concat(), ..ProbeRecord::default() }, cut, false, parts)
        };
        let (long, short) = ((30..60).collect::<Vec<u32>>(), vec![30, 31, 32]);
        for text in [&long, &short] {
            for cut in [false, true] {
                let reply = [&text[..], if cut { &[] } else { &[END] }].concat();
                // The reply comes back in full, without its last token, or not at all; the prompt changed or mostly gone.
                for back in [&text[..], &text[..text.len() - 1], &[]] {
                    for before in [&early[..], &prompt[..2]] {
                        let trip = judge(cut, &reply, &[before, back, &[END, 5]], None);
                        assert_eq!(trip.returned, Changed, "cut {cut}, {before:?}, {back:?}");
                        assert!(trip.describe().contains("the prompt before the reply differs from token 2 of"), "{}", trip.describe());
                    }
                }
                // The opening of the new answer is the prompt's last seven tokens at most.
                for (kept, returned) in [(14, Changed), (15, Reopened), (20, Reopened)] {
                    assert_eq!(judge(cut, &reply, &[&prompt[..kept], text, &[END, 5]], None).returned, returned, "cut {cut}, {kept}");
                }
            }
            // The opening is left out with the unfinished reasoning.
            assert_eq!(judge(true, text, &[&prompt[..20], &[END, 5]], None).returned, Cut);
        }
        // The template leaves out the reasoning (7); the answer comes back in full or without its last token.
        for (cut, reply) in [(false, &[7, 303, 30, 31, 32, END][..]), (true, &[7, 303, 30, 31, 32])] {
            for (answer, kept) in [(&[30, 31, 32][..], Unreasoned), (&[30, 31], if cut { Cut } else { Changed })] {
                for (before, returned) in [(&early[..], Changed), (&prompt[..2], Changed), (&prompt[..20], kept)] {
                    let next = [before, &[303], answer, &[END, 5]];
                    let trip = judge(cut, reply, &next, Some(parts(reply, "w7", "w30 w31 w32")));
                    assert_eq!(trip.returned, returned, "cut {cut}, {next:?}");
                    // Also where the answer cannot be found.
                    if before.len() != 20 { assert_eq!(judge(cut, reply, &next, Some(parts(reply, "w7", "other"))).returned, Changed); }
                }
            }
        }
    }

    #[test]
    fn template_does_not_judge_an_answer_it_cannot_find() {
        let record = |prompt_ids: &[u32], generated: &[u32]| ProbeRecord { prompt_ids: prompt_ids.into(),
            generated: generated.into(), cached_tokens: 3, ..ProbeRecord::default() };
        let first = record(&[1, 2, 3], &[7, 303, 20, 21, END]);
        // The server's answer is not in the tokens, or lacks the first word (20), which is no marker.
        for (answer, next, reason) in [("another text", &[1, 2, 3, 20, 21, END, 5][..], "the reply's tokens do not show where its answer is"),
            ("w21", &[1, 2, 3, 21, END, 5], "more than the reasoning and known markers is missing before the answer")] {
            let trip = RoundTrip::judge(&first, &record(next, &[120]), false, true, Some(parts(&first.generated, "w7", answer)));
            assert_eq!(trip.returned, Returned::Unjudged);
            assert!(trip.describe().starts_with(&format!("not judged, {reason}")), "{}", trip.describe());
        }
        // Without a snapshot to read the tokenizer from, the whole check gives no verdict either.
        let (check, _) = scripted_template(Script::Unreasoned, "hy4_flash");
        assert_eq!((check.status, &check.metrics["paragraphs"]["returned"]), (CheckStatus::Info, &json!("unjudged")), "{}", check.summary);
        assert!(check.summary.contains("not judged, the server names no snapshot"), "{}", check.summary);
    }

    #[test]
    fn template_judges_cut_replies_reopened_answers_and_lost_caches() {
        for (script, returned, status) in [(Script::CutCall, "cut", CheckStatus::Info), (Script::CutThought, "changed", CheckStatus::Fail),
            (Script::Reopened, "reopened", CheckStatus::Pass), (Script::Uncached, "uncached", CheckStatus::Fail)] {
            let (check, _) = scripted_template(script, "hy4_flash");
            assert_eq!((check.status, &check.metrics["paragraphs"]["returned"]), (status, &json!(returned)), "{}", check.summary);
        }
    }
}
