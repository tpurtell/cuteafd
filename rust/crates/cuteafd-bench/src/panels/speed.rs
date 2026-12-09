//! Speed panels: decode by content type, the concurrency sweep, the prefill
//! matrix, decode against retained context, prefix-cache behaviour.
use super::common::{self, aggregate, plain, sized_prompt, table, wave};
use super::{Ctx, Panel, Rates};
use crate::report::ServerInfo;
use crate::text::{corpus, nonce};
use anyhow::{Context, Result};
use cuteafd_api::openai::probe::ProbeSpec;
use serde_json::{json, Value};

/// Eight kinds of output, thinking off.
pub const CONTENT: [(&str, &str); 8] = [
    ("code", "Write a complete Python module that implements a thread-safe LRU cache with per-entry TTL expiry, \
        a background janitor thread, hit/miss statistics and a full pytest test suite. Output only the code."),
    ("prose", "Write a long, richly detailed short story about a lighthouse keeper on a remote northern island who \
        finds a message in a bottle that seems to predict the weather. Use vivid description and dialogue."),
    ("json", "Output a JSON array of 40 fictional customer records with id, name, email, city, country, \
        signup_date, plan, monthly_spend and tags. Output only the JSON array."),
    ("math", "Solve step by step, showing every intermediate calculation: a train leaves at 9:14 travelling 87 km/h, \
        a second leaves the same station at 10:02 at 113 km/h on the same track. When and where does the second catch \
        the first? Then repeat the analysis for speeds 95 and 121 km/h."),
    ("chat", "hey! i'm planning a weekend trip to Lisbon with two friends, we like food, music and walking. any tips \
        on neighbourhoods, what to eat, and how to get around? keep it friendly and detailed."),
    ("translation", "Translate into French, keeping the tone: 'The committee met on Tuesday to review the budget. \
        After a long discussion, members agreed to postpone the purchase of new equipment until spring, citing rising \
        costs and uncertain demand. The chair thanked everyone and asked for written proposals by Friday.' Then \
        translate the same text into German and Spanish."),
    ("summary", "Summarize, in detail and with headings, the main causes, events and consequences of the industrial \
        revolution in Britain, covering technology, labour, cities, trade and politics."),
    ("table", "Produce a markdown table of 30 programming languages with columns: name, year, paradigm, typing, \
        main use, notable feature. Then add a short note under the table."),
];

const DECODE_TOKENS: u64 = 256;

/// Request styles of the concurrent waves, thinking off: code, prose, JSON,
/// lists, tables, SQL, dialogue and worked numbers.
const STYLES: [&str; 16] = [
    "Explain {topic} to a curious fourteen-year-old, with one concrete example.",
    "Write a short story in which {topic} changes the main character's day.",
    "Write a Python module about {topic} with type hints, docstrings and three pytest tests. Output only the code.",
    "Compare two competing approaches to {topic} and say when you would choose each.",
    "Give a numbered, step-by-step plan for a beginner getting started with {topic}.",
    "Summarize the history of {topic} in four paragraphs.",
    "Write a dialogue between a sceptic and an expert about {topic}.",
    "Return a JSON object listing five common misconceptions about {topic}, each with a correction. Output only the JSON.",
    "List the twelve most important terms in {topic}, each with a one-line definition.",
    "Write a friendly email recommending that a colleague learn about {topic}, and explain why.",
    "Design a five-day lesson plan that teaches {topic}, day by day.",
    "Describe a realistic problem involving {topic} and work through its solution with numbers.",
    "Write a product description for an imaginary gadget built around {topic}.",
    "Write a SQL schema and four example queries for an app that tracks {topic}. Output only the SQL.",
    "Produce a markdown table of ten facts about {topic} with columns fact, field and confidence.",
    "Argue for, then against, the claim that {topic} matters more than people think.",
];

const TOPICS: [&str; 24] = [
    "the Rust borrow checker", "tidal energy", "medieval castles", "coral reefs", "sorting algorithms",
    "coffee brewing", "black holes", "supply chains", "learning a second language", "suspension bridges",
    "index funds", "vaccines", "origami", "rocket propulsion", "electric cars", "honeybees", "typography",
    "glaciers", "neural networks", "fermentation", "the Silk Road", "home networking", "marathon training",
    "recycling",
];

/// Prompt-set version for the existing C1..C32 protocol (also used by cards).
/// Keep those exact prompts and their version comparable to historical runs.
pub const DISTINCT_PROMPTS: &str = "distinct-v1";
/// C64 extends the distinct set; it has its own version and digest.
const DISTINCT_PROMPTS_C64: &str = "distinct-v2";

fn concurrency_prompts(width: usize) -> &'static str {
    if width == 64 { DISTINCT_PROMPTS_C64 } else { DISTINCT_PROMPTS }
}

/// Stream `stream` of wave `wave` gets its own style and topic. Neighbouring
/// streams differ in both, and up to 64 streams of one wave never repeat a
/// pair, so a wave routes and drafts like independent users rather than N
/// copies of one request (which share their experts and drafts).
pub(crate) fn distinct_prompt(wave: usize, stream: usize) -> String {
    let (style, topic) = distinct_pair(wave, stream);
    STYLES[style].replace("{topic}", TOPICS[topic])
}

/// Style and topic indices of [`distinct_prompt`]. The old pair repeats every
/// lcm(16, 24) = 48 streams, so shift its topic by one for streams 48..63.
/// The timed/warm-up topic residues for a given style, modulo 8, differ by
/// two; the extra shift introduces a separate residue in each wave. Thus both
/// waves have 64 distinct prompts with no intersections and the original
/// C1..C32 prompts remain unchanged.
fn distinct_pair(wave: usize, stream: usize) -> (usize, usize) {
    ((stream + wave) % STYLES.len(), (stream * 7 + wave * 5 + stream / 48) % TOPICS.len())
}

/// The request texts of one concurrent wave of `width` streams with distinct
/// prompts, shared by the concurrency panel and the basic card. Waves 0 (timed)
/// and 1 (warm-up) use different sets. `tag(stream)` leads each stream's text:
/// a random [`nonce`], or a fixed `crate::text::decode_nonce` where the rate
/// must compare across launches.
pub(crate) fn distinct_texts(width: usize, wave_index: usize, tag: impl Fn(usize) -> String) -> Vec<String> {
    (0..width).map(|i| format!("[{}] {}", tag(i), distinct_prompt(wave_index, i))).collect()
}

/// Sends one wave of request texts at once, thinking off.
pub(crate) fn send_wave(client: &crate::client::Client, texts: &[String], tokens: u64) -> Vec<Result<common::Timed>> {
    wave(client, texts.iter().map(|text| plain(client, text, tokens)).collect())
}

/// [`distinct_texts`] with random nonces, sent as one wave.
fn distinct_batch(client: &crate::client::Client, width: usize, tokens: u64, wave_index: usize)
    -> Vec<Result<common::Timed>> {
    send_wave(client, &distinct_texts(width, wave_index, |_| nonce()), tokens)
}

/// Decode-only settings; omitted fields preserve the historical greedy body.
#[derive(Debug, Clone, Default, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct DecodeOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contents: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
}

impl DecodeOptions {
    pub fn parse(value: &Value) -> Result<Self> {
        let options: Self = serde_json::from_value(value.clone())?;
        if options.temperature.is_some_and(|v| !v.is_finite() || !(0.0..=2.0).contains(&v)) {
            anyhow::bail!("temperature must be in 0..=2");
        }
        if options.top_p.is_some_and(|v| !v.is_finite() || v <= 0.0 || v > 1.0) {
            anyhow::bail!("top_p must be in (0, 1]");
        }
        if let Some(contents) = &options.contents {
            let mut seen = std::collections::HashSet::new();
            if contents.is_empty() || contents.iter().any(|c|
                !CONTENT.iter().any(|(name, _)| name == c) || !seen.insert(c)) {
                anyhow::bail!("contents must be unique names from code,prose,json,math,chat,translation,summary,table");
            }
        }
        Ok(options)
    }

    fn body(&self, client: &crate::client::Client, prompt: &str, tokens: u64) -> Value {
        let mut body = plain(client, prompt, tokens);
        if let Some(temperature) = self.temperature { body["temperature"] = json!(temperature); }
        if let Some(top_p) = self.top_p { body["top_p"] = json!(top_p); }
        if let Some(seed) = self.seed { body["seed"] = json!(seed); }
        body
    }

    pub(crate) fn sampling(&self) -> Value {
        let mut settings = json!({"temperature": self.temperature.unwrap_or(0.0)});
        if let Some(top_p) = self.top_p { settings["top_p"] = json!(top_p); }
        if let Some(seed) = self.seed { settings["seed"] = json!(seed); }
        settings
    }
}

pub struct DecodeContent;
pub struct Concurrency;
pub struct DraftMix;
pub struct Prefill;
pub struct Retained;
pub struct PrefixCache;
pub static DECODE_CONTENT: DecodeContent = DecodeContent;
pub static CONCURRENCY: Concurrency = Concurrency;
pub static DRAFT_MIX: DraftMix = DraftMix;
pub static PREFILL: Prefill = Prefill;
pub static RETAINED: Retained = Retained;
pub static PREFIX_CACHE: PrefixCache = PrefixCache;

impl Panel for DecodeContent {
    fn id(&self) -> &'static str { "decode_content" }
    fn title(&self) -> &'static str { "Decode by content" }
    fn description(&self) -> &'static str {
        "C1 decode tok/s on eight kinds of output (thinking off), with draft acceptance where the server reports it."
    }
    fn estimate_s(&self, rates: &Rates, _info: &ServerInfo) -> f64 {
        8.0 * rates.seconds(120.0, DECODE_TOKENS as f64)
    }
    fn run(&self, ctx: &Ctx<'_>) -> Result<Value> {
        let options = ctx.panel_config.map(DecodeOptions::parse).transpose()?.unwrap_or_default();
        let contents: Vec<_> = CONTENT.iter().filter(|(name, _)| options.contents.as_ref()
            .is_none_or(|contents| contents.iter().any(|c| c == name))).collect();
        let mut rows = Vec::new();
        for (i, (content, prompt)) in contents.iter().copied().enumerate() {
            ctx.progress.step(i as f64 / contents.len() as f64, *content);
            let fabric_mark = ctx.client.fabric_mark();
            let table_before = common::mapped_counters(ctx.client);
            let before = common::draft_counters(ctx.client);
            let chat = ctx.client.chat(options.body(ctx.client, &format!("[{}] {prompt}", nonce()), DECODE_TOKENS), None)
                .with_context(|| format!("{content} decode"))?;
            let after = common::draft_counters(ctx.client);
            let acceptance = common::acceptance(before, after);
            rows.push(json!({"content": content, "tok_s": chat.timing.decode_tok_s(),
                "tokens": chat.timing.completion_tokens, "ttft_s": chat.timing.ttft_s, "acceptance": acceptance,
                "request": chat.timing,
                "mapped_tables": common::mapped_interval(&table_before, &common::mapped_counters(ctx.client)),
                "fabric": ctx.client.fabric_since(fabric_mark, &format!("{}/{}", self.id(), i), true)}));
            let row = rows.last_mut().expect("decode row");
            if ctx.panel_config.is_some() { row["sampling"] = options.sampling(); }
            if let Some(length) = common::acceptance_length(before, after) { row["acceptance_length"] = json!(length); }
            ctx.progress.partial(json!({"rows": rows}));
        }
        let has_length = rows.iter().any(|row| row.get("acceptance_length").is_some());
        let mut columns = vec!["content", "tok/s", "tokens", "TTFT ms", "acceptance"];
        if has_length { columns.push("acceptance length"); }
        let table_rows = rows.iter().map(|r| {
            let mut cells = vec![r["content"].clone(), r["tok_s"].clone(), r["tokens"].clone(),
                json!(r["ttft_s"].as_f64().unwrap_or(0.0) * 1e3), r["acceptance"].clone()];
            if has_length { cells.push(r["acceptance_length"].clone()); }
            cells
        }).collect();
        let mut result = json!({"rows": rows, "table": table(&columns, table_rows)});
        if ctx.panel_config.is_some() { result["sampling"] = options.sampling(); }
        Ok(result)
    }
}

impl Concurrency {
    fn levels(info: &ServerInfo) -> Vec<usize> {
        let limit = common::concurrency(info).max(1);
        [1usize, 2, 4, 8, 16, 32, 64].into_iter().filter(|&c| c <= limit).collect()
    }
}

impl Panel for Concurrency {
    fn id(&self) -> &'static str { "concurrency" }
    fn title(&self) -> &'static str { "Concurrency sweep" }
    fn description(&self) -> &'static str {
        "Aggregate and per-request decode tok/s and TTFT from C1 to C64 (up to the server's concurrency), a \
         distinct prompt per stream, thinking off."
    }
    fn estimate_s(&self, rates: &Rates, info: &ServerInfo) -> f64 {
        Self::levels(info).iter().map(|&c| 2.0 * rates.seconds(120.0 * c as f64, 192.0) * (1.0 + 0.08 * c as f64)).sum()
    }
    fn run(&self, ctx: &Ctx<'_>) -> Result<Value> {
        let levels = Self::levels(ctx.info);
        let options = ctx.panel_config.map(crate::sustained::Options::parse).transpose()?.unwrap_or_default();
        let mut points = Vec::new();
        for (i, &c) in levels.iter().enumerate() {
            ctx.progress.step(i as f64 / levels.len() as f64, format!("C{c}"));
            ctx.client.check()?;
            // Prime each width before measuring: graphs, workspaces and mapped tables.
            distinct_batch(ctx.client, c, 192, 1).into_iter().collect::<Result<Vec<_>>>()
                .with_context(|| format!("C{c} warm-up"))?;
            ctx.client.check()?;
            let fabric_mark = ctx.client.fabric_mark();
            let table_before = common::mapped_counters(ctx.client);
            let results = distinct_batch(ctx.client, c, 192, 0);
            let errors = results.iter().filter(|r| r.is_err()).count();
            let ok: Vec<_> = results.into_iter().filter_map(Result::ok).collect();
            let mut per: Vec<f64> = ok.iter().map(|r| r.chat.timing.decode_tok_s()).collect();
            let mut ttft: Vec<f64> = ok.iter().map(|r| r.chat.timing.ttft_s).collect();
            // Emitted tokens over the measured interval: the exact denominator for
            // per-token counters (mapped-table reads), since EOS can shorten requests.
            let tokens: u64 = ok.iter().map(|r| r.chat.timing.completion_tokens).sum();
            points.push(json!({"c": c, "aggregate_tok_s": aggregate(&ok), "per_request_tok_s": common::median(&mut per),
                "ttft_s": common::median(&mut ttft), "errors": errors, "tokens": tokens, "prompts": concurrency_prompts(c),
                "mapped_tables": common::mapped_interval(&table_before, &common::mapped_counters(ctx.client)),
                "fabric": ctx.client.fabric_since(fabric_mark, &format!("{}/{}", self.id(), i), true)}));
            ctx.progress.partial(json!({"points": points}));
        }
        if options.sustained {
            for &c in &levels {
                ctx.progress.step(0.5, format!("sustained C{c}"));
                let thermal_mark = ctx.client.thermal_mark();
                let fabric_mark = ctx.client.fabric_mark();
                let window = crate::sustained::run(ctx.client, c, &options, 192)?;
                points.push(json!({"c": c, "phase": "sustained", "aggregate_tok_s": window.tok_s(),
                    "per_request_tok_s": window.per_request_tok_s(), "ttft_s": window.ttft_s(),
                    "sustained": window, "errors": 0,
                    "thermal": ctx.client.thermal_since(thermal_mark),
                    "fabric": ctx.client.fabric_since(fabric_mark, &format!("sustained/c{c}"), true)}));
                ctx.progress.partial(json!({"points": points}));
            }
        }
        let rows = points.iter().map(|p| vec![json!(if p["phase"] == "sustained" { format!("sustained C{}", p["c"]) } else { format!("C{}", p["c"]) }), p["aggregate_tok_s"].clone(),
            p["per_request_tok_s"].clone(), json!(p["ttft_s"].as_f64().unwrap_or(0.0) * 1e3), p["errors"].clone()]).collect();
        Ok(json!({"points": points, "table": table(&["concurrency", "aggregate tok/s", "per request tok/s", "TTFT ms",
            "errors"], rows)}))
    }
}

/// The fixture module a copy-heavy request rewrites.
const REWRITE_SOURCE: &str = "ledger/money.py";
const MIX_TOKENS: u64 = 256;

impl Panel for DraftMix {
    fn id(&self) -> &'static str { "draft_mix" }
    fn title(&self) -> &'static str { "Draft mix" }
    fn description(&self) -> &'static str {
        "C16 aggregate decode tok/s on heterogeneous prompts (the eight content kinds, two waves), and C1 decode \
         tok/s and tokens per verification round rewriting a fixture module (copy-heavy), thinking off."
    }
    fn estimate_s(&self, rates: &Rates, _info: &ServerInfo) -> f64 {
        2.0 * rates.seconds(120.0 * 16.0, MIX_TOKENS as f64) * 2.3 + 2.0 * rates.seconds(1500.0, 1200.0)
    }
    fn run(&self, ctx: &Ctx<'_>) -> Result<Value> {
        let width = common::concurrency(ctx.info).clamp(1, 16);
        let mut waves = Vec::new();
        for wave_index in 0..2 {
            ctx.progress.step(0.4 * wave_index as f64, format!("C{width} mixed, wave {}", wave_index + 1));
            let bodies = (0..width).map(|i| plain(ctx.client, &format!("[{}] {}", nonce(), CONTENT[(i + wave_index) % CONTENT.len()].1),
                MIX_TOKENS)).collect();
            let fabric_mark = ctx.client.fabric_mark();
            let results = wave(ctx.client, bodies);
            let errors = results.iter().filter(|r| r.is_err()).count();
            let ok: Vec<_> = results.into_iter().filter_map(Result::ok).collect();
            let mut per: Vec<f64> = ok.iter().map(|r| r.chat.timing.decode_tok_s()).collect();
            waves.push(json!({"c": width, "aggregate_tok_s": aggregate(&ok), "per_request_tok_s": common::median(&mut per),
                "errors": errors,
                "fabric": ctx.client.fabric_since(fabric_mark, &format!("draft_mix/wave/{wave_index}"), true)}));
            ctx.progress.partial(json!({"waves": waves}));
        }
        let source = crate::panels::agentic::fixture(REWRITE_SOURCE).context("rewrite fixture missing")?;
        let mut rewrites = Vec::new();
        for pass in 0..2 {
            ctx.progress.step(0.8 + 0.1 * pass as f64, format!("rewrite {}", pass + 1));
            let prompt = format!("[{}] Rewrite this Python module exactly as it is, adding a one-line comment \
                `# reviewed` at the very top and changing nothing else. Output only the code.\n\n```python\n{source}```",
                nonce());
            let fabric_mark = ctx.client.fabric_mark();
            let before = common::round_counters(ctx.client);
            let drafts = common::draft_counters(ctx.client);
            let chat = ctx.client.chat(plain(ctx.client, &prompt, 1600u64.min(ctx.max_output)), None).context("rewrite decode")?;
            let after = common::round_counters(ctx.client);
            let per_round = before.zip(after).and_then(|((r0, t0), (r1, t1))| (r1 > r0).then(|| (t1 - t0) / (r1 - r0)));
            rewrites.push(json!({"tok_s": chat.timing.decode_tok_s(), "tokens": chat.timing.completion_tokens,
                "tokens_per_round": per_round,
                "acceptance": common::acceptance(drafts, common::draft_counters(ctx.client)),
                "fabric": ctx.client.fabric_since(fabric_mark, &format!("draft_mix/rewrite/{pass}"), true)}));
            ctx.progress.partial(json!({"waves": waves, "rewrite": rewrites}));
        }
        let mut rows: Vec<Vec<Value>> = waves.iter().enumerate().map(|(i, w)| vec![json!(format!("C{} mixed {}", w["c"], i + 1)),
            w["aggregate_tok_s"].clone(), w["per_request_tok_s"].clone(), Value::Null]).collect();
        rows.extend(rewrites.iter().enumerate().map(|(i, r)| vec![json!(format!("C1 rewrite {}", i + 1)), r["tok_s"].clone(),
            r["tok_s"].clone(), r["tokens_per_round"].clone()]));
        Ok(json!({"waves": waves, "rewrite": rewrites,
            "table": table(&["workload", "aggregate tok/s", "per request tok/s", "tokens/round"], rows)}))
    }
}

impl Prefill {
    fn lengths(max_context: u64) -> Vec<u64> {
        common::doublings(1024, max_context.saturating_sub(512).min(131_072))
    }
}

impl Panel for Prefill {
    fn id(&self) -> &'static str { "prefill" }
    fn title(&self) -> &'static str { "Prefill matrix" }
    fn description(&self) -> &'static str {
        "TTFT and prefill tok/s from 1K to 128K tokens (up to the context limit), cold and with the prompt cached \
         except its last 256 tokens."
    }
    fn estimate_s(&self, rates: &Rates, _info: &ServerInfo) -> f64 {
        Self::lengths(131_072).iter().map(|&l| rates.seconds(l as f64 * 2.15, 3.0) + 1.0).sum()
    }
    fn run(&self, ctx: &Ctx<'_>) -> Result<Value> {
        let lengths = Self::lengths(ctx.max_context);
        let unit = crate::prefill::unit_rows(&ctx.info.configuration.settings)?;
        let mut points = Vec::new();
        for (i, &target) in lengths.iter().enumerate() {
            ctx.progress.step(i as f64 / lengths.len() as f64, format!("{}K", target / 1024));
            // Warm each length without retaining a prefix or charging its fabric traffic.
            let warm = sized_prompt(ctx, 2000 + i as u64, target, "Reply with the single word OK.");
            ctx.client.chat(plain(ctx.client, &warm, 1), Some(ProbeSpec { cold: true, ..ProbeSpec::default() }))
                .with_context(|| format!("{target}-token prefill warm-up"))?;
            let text = sized_prompt(ctx, 1000 + i as u64, target, "Reply with the single word OK.");
            // Cold: a fresh prompt; its ids come back for the cached run.
            let fabric_mark = ctx.client.fabric_mark();
            let cold = ctx.client.chat(plain(ctx.client, &text, 1), Some(ProbeSpec { cold: true, ..ProbeSpec::default() }))?;
            let ids = cold.probe.as_ref().filter(|r| r.engine.is_some()).map(|r| r.prompt_ids.clone());
            let mut point = json!({"target": target, "prompt_tokens": cold.timing.prompt_tokens,
                "shape": crate::prefill::shape(cold.timing.prompt_tokens, unit),
                "cold_ttft_s": cold.timing.ttft_s, "cold_tok_s": cold.timing.prefill_tok_s(),
                "fabric": ctx.client.fabric_since(fabric_mark, &format!("prefill/{target}/cold"), true)});
            if let Some(ids) = ids.filter(|ids| ids.len() > 512) {
                // Cached: retain all but the last 256 tokens, then send the whole prompt.
                let cut = ids.len() - 256;
                ctx.client.chat(plain(ctx.client, "prefix", 1), Some(ProbeSpec { prompt_ids: Some(ids[..cut].to_vec()),
                    ..ProbeSpec::default() }))?;
                let fabric_mark = ctx.client.fabric_mark();
                let cached = ctx.client.chat(plain(ctx.client, "prefix", 1), Some(ProbeSpec { prompt_ids: Some(ids.clone()),
                    ..ProbeSpec::default() }))?;
                point["cached_fabric"] = json!(ctx.client.fabric_since(fabric_mark, &format!("prefill/{target}/cached"), true));
                point["cached_tokens"] = json!(cached.timing.cached_tokens);
                point["cached_ttft_s"] = json!(cached.timing.ttft_s);
            }
            points.push(point);
            ctx.progress.partial(json!({"points": points}));
        }
        let rows = points.iter().map(|p| vec![p["prompt_tokens"].clone(),
            json!(p["cold_ttft_s"].as_f64().unwrap_or(0.0) * 1e3), p["cold_tok_s"].clone(),
            p.get("cached_tokens").cloned().unwrap_or(Value::Null),
            json!(p["cached_ttft_s"].as_f64().map(|v| v * 1e3))]).collect();
        Ok(json!({"points": points, "table": table(&["prompt tokens", "cold TTFT ms", "cold tok/s", "cached tokens",
            "cached TTFT ms"], rows)}))
    }
}

impl Retained {
    fn contexts(max_context: u64) -> Vec<u64> {
        let mut out = vec![0];
        // 256K: the agentic floor, where token-split attention's halved indexer scan shows (PLAN
        // v3 attention placement, decision 8); servers below it skip the point.
        out.extend([4096u64, 16_384, 65_536, 131_072, 262_144].into_iter().filter(|&c| c + 512 <= max_context));
        out
    }
}

impl Panel for Retained {
    fn id(&self) -> &'static str { "retained" }
    fn title(&self) -> &'static str { "Decode vs retained context" }
    fn description(&self) -> &'static str {
        "C1 decode tok/s after 0, 4K, 16K, 64K, 128K and 256K tokens of context (up to the limit), thinking off."
    }
    fn estimate_s(&self, rates: &Rates, _info: &ServerInfo) -> f64 {
        Self::contexts(131_072 + 512).iter().map(|&c| rates.seconds(c as f64, 160.0) * 1.2).sum()
    }
    fn run(&self, ctx: &Ctx<'_>) -> Result<Value> {
        let contexts = Self::contexts(ctx.max_context);
        let mut points = Vec::new();
        for (i, &context) in contexts.iter().enumerate() {
            ctx.progress.step(i as f64 / contexts.len() as f64, format!("{}K context", context / 1024));
            let question = format!("Ignore the notes. {}", CONTENT[1].1);
            let text = if context == 0 { format!("[{}] {question}", nonce()) }
                else { sized_prompt(ctx, 2000 + i as u64, context, &question) };
            let fabric_mark = ctx.client.fabric_mark();
            let chat = ctx.client.chat(plain(ctx.client, &text, 160), None)?;
            points.push(json!({"context": context, "prompt_tokens": chat.timing.prompt_tokens,
                "decode_tok_s": chat.timing.decode_tok_s(), "ttft_s": chat.timing.ttft_s,
                "tokens": chat.timing.completion_tokens,
                "fabric": ctx.client.fabric_since(fabric_mark, &format!("retained/{context}"), true)}));
            ctx.progress.partial(json!({"points": points}));
        }
        let rows = points.iter().map(|p| vec![p["prompt_tokens"].clone(), p["decode_tok_s"].clone(),
            json!(p["ttft_s"].as_f64().unwrap_or(0.0) * 1e3), p["tokens"].clone()]).collect();
        Ok(json!({"points": points, "table": table(&["context tokens", "decode tok/s", "TTFT ms", "tokens"], rows)}))
    }
}

impl Panel for PrefixCache {
    fn id(&self) -> &'static str { "prefix_cache" }
    fn title(&self) -> &'static str { "Prefix cache" }
    fn description(&self) -> &'static str {
        "A six-turn conversation: per turn the prompt, the tokens restored from the cache, TTFT against a cold \
         prefill of the same prompt."
    }
    fn estimate_s(&self, rates: &Rates, _info: &ServerInfo) -> f64 {
        6.0 * (rates.seconds(1500.0, 64.0) + rates.seconds(3000.0, 1.0))
    }
    fn run(&self, ctx: &Ctx<'_>) -> Result<Value> {
        let mut history = vec![json!({"role": "system", "content": format!("[{}] You are a concise assistant. \
            Reference notes follow.\n\n{}", nonce(), corpus(4242, 700))})];
        let mut turns = Vec::new();
        let tiers_before = common::prefix_tier_counters(ctx.client);
        for turn in 1..=6 {
            ctx.progress.step((turn - 1) as f64 / 6.0, format!("turn {turn}"));
            history.push(json!({"role": "user", "content": format!("Question {turn}: {} Answer in three sentences.",
                corpus(turn as u64 * 77, 120))}));
            let body = super::context_load::body(&ctx.info.configuration, json!(history), 64);
            // From turn 2 the history carries the model's own answers, so the
            // prompt is model-determined and differs between arms by design.
            let derived = turn > 1;
            let fabric_mark = ctx.client.fabric_mark();
            let chat = ctx.client.chat(body.clone(), derived.then(common::output_dependent))?;
            let fabric = ctx.client.fabric_since(fabric_mark, &format!("prefix_cache/{turn}/cached"), true);
            let mut cold_body = body.clone();
            cold_body["max_tokens"] = json!(1);
            let fabric_mark = ctx.client.fabric_mark();
            let cold = ctx.client.chat(cold_body,
                Some(ProbeSpec { cold: true, output_dependent: derived, ..ProbeSpec::default() }))?;
            let supported = cold.probe.as_ref().is_some_and(|r| r.engine.is_some());
            turns.push(json!({"turn": turn, "prompt_tokens": chat.timing.prompt_tokens,
                "cached_tokens": chat.timing.cached_tokens, "ttft_s": chat.timing.ttft_s,
                "source": common::prefix_source(&chat),
                "cold_ttft_s": supported.then_some(cold.timing.ttft_s), "fabric": fabric,
                "cold_fabric": ctx.client.fabric_since(fabric_mark, &format!("prefix_cache/{turn}/cold"), true)}));
            history.push(chat.assistant_message());
            ctx.progress.partial(json!({"turns": turns}));
        }
        let tiers = common::prefix_tier_interval(tiers_before.as_ref(), common::prefix_tier_counters(ctx.client).as_ref());
        let rows = turns.iter().map(|t| vec![t["turn"].clone(), t["prompt_tokens"].clone(), t["cached_tokens"].clone(),
            t["source"].clone(), json!(t["ttft_s"].as_f64().unwrap_or(0.0) * 1e3),
            json!(t["cold_ttft_s"].as_f64().map(|v| v * 1e3))]).collect();
        Ok(json!({"turns": turns, "tiers": tiers,
            "table": table(&["turn", "prompt", "cached", "source", "TTFT ms", "cold TTFT ms"], rows)}))
    }
}

pub static SHARED_PREFIX: SharedPrefix = SharedPrefix;
pub struct SharedPrefix;

fn identical_prompts(c: usize) -> Vec<String> {
    let prompt = format!("[{}] {}", nonce(), CONTENT[0].1);
    vec![prompt; c]
}

fn identical_bodies(client: &crate::client::Client, c: usize, tokens: u64) -> Vec<Value> {
    identical_prompts(c).iter().map(|prompt| plain(client, prompt, tokens)).collect()
}

fn prefix_card_options(limit: usize) -> super::context_load::Options {
    super::context_load::Options {
        lengths: vec![32768],
        levels: [1, 4, 16].into_iter().filter(|&c| c <= limit).collect(),
        suffix_tokens: 0,
    }
}

fn prefix_card_record(identical: &[Value], retained: Value) -> Value {
    let points: Vec<_> = identical.iter().cloned().map(|mut p| {
        p["kind"] = json!("identical");
        p
    }).chain(retained["points"].as_array().into_iter().flatten().cloned().map(|mut p| {
        p["kind"] = json!("cached follow-up");
        p
    })).collect();
    let rows = points.iter().map(|p| vec![p["kind"].clone(), p["c"].clone(),
        p["aggregate_tok_s"].clone(), p["per_request_tok_s"].clone(),
        json!(p["ttft_s"].as_f64().map(|s| s * 1e3)), p["end_to_end_s"].clone()]).collect();
    json!({"identical": identical, "retained": retained, "points": points,
        "table": table(&["case", "C", "aggregate tok/s", "median tok/s", "TTFT ms", "end-to-end s"], rows)})
}

impl Panel for SharedPrefix {
    fn id(&self) -> &'static str { "shared_prefix" }
    fn title(&self) -> &'static str { "Shared-prefix release guard" }
    fn description(&self) -> &'static str {
        "Identical full prompts at C4/C16, then fresh follow-up suffixes over a retained 32K base at C1/C4/C16. Warm before timing; cached follow-ups emit up to 512 tokens."
    }
    fn estimate_s(&self, rates: &Rates, info: &ServerInfo) -> f64 {
        let limit = common::concurrency(info).max(1);
        let shared = [4, 16].into_iter().filter(|&c| c <= limit)
            .map(|c| 2.0 * rates.seconds(120.0 * c as f64, 192.0) * (1.0 + 0.08 * c as f64)).sum::<f64>();
        shared + rates.seconds(32768.0, 1.0) + 6.0 * rates.seconds(128.0, 512.0)
    }
    fn run(&self, ctx: &Ctx<'_>) -> Result<Value> {
        let limit = common::concurrency(ctx.info).max(1);
        let mut identical = Vec::new();
        for c in [4, 16].into_iter().filter(|&c| c <= limit) {
            wave(ctx.client, identical_bodies(ctx.client, c, 192.min(ctx.max_output)))
                .into_iter().collect::<Result<Vec<_>>>()?;
            let timed = wave(ctx.client, identical_bodies(ctx.client, c, 192.min(ctx.max_output)))
                .into_iter().collect::<Result<Vec<_>>>()?;
            let mut ttft: Vec<_> = timed.iter().map(|r| r.chat.timing.ttft_s).collect();
            let mut per: Vec<_> = timed.iter().map(|r| r.chat.timing.decode_tok_s()).collect();
            let mut total: Vec<_> = timed.iter().map(|r| r.chat.timing.total_s).collect();
            identical.push(json!({"c": c, "aggregate_tok_s": aggregate(&timed),
                "per_request_tok_s": common::median(&mut per), "ttft_s": common::median(&mut ttft),
                "end_to_end_s": common::median(&mut total),
                "requests": timed.iter().map(|r| &r.chat.timing).collect::<Vec<_>>()}));
            ctx.progress.partial(json!({"identical": identical}));
        }
        let options = prefix_card_options(limit);
        let retained_ctx = Ctx { context_load: &options, ..*ctx };
        let retained = super::context_load::CONTEXT_LOAD.run_with_output(&retained_ctx, 512)?;
        let record = prefix_card_record(&identical, retained);
        ctx.progress.partial(record.clone());
        let points = record["retained"]["points"].as_array();
        if let Some(point) = points.and_then(|points| points.iter().find(|p| p["status"] != "ok")) {
            let error = point["request_errors"][0]["error"].as_str()
                .or_else(|| point["reason"].as_str()).unwrap_or("retained prefix was not reused");
            anyhow::bail!("shared-prefix release guard: retained {} tokens C{} ({}): {error}",
                point["context"], point["c"], point["status"]);
        }
        anyhow::ensure!(points.is_some_and(|points| !points.is_empty()),
            "shared-prefix release guard requires successful retained-prefix points: no points recorded");
        Ok(record)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn decode_sampling_preserves_default_bytes_and_sets_explicit_fields() {
        let client = crate::client::Client::new("http://127.0.0.1:1", None, std::sync::Arc::default());
        let original = plain(&client, "test", 256);
        let default = DecodeOptions::default().body(&client, "test", 256);
        assert_eq!(serde_json::to_vec(&default).unwrap(), serde_json::to_vec(&original).unwrap());
        assert_eq!(original, json!({"messages":[{"role":"user","content":"test"}],
            "max_tokens":256,"temperature":0,"thinking":{"type":"disabled"}}));
        let options = DecodeOptions::parse(&json!({"contents":["code"],"temperature":1.0,"top_p":0.95,"seed":42})).unwrap();
        let mut sampled = original;
        sampled["temperature"] = json!(1.0);
        sampled["top_p"] = json!(0.95);
        sampled["seed"] = json!(42);
        assert_eq!(options.body(&client, "test", 256), sampled);
        assert_eq!(options.sampling(), json!({"temperature":1.0,"top_p":0.95,"seed":42}));
        assert_eq!(options.contents.unwrap(), vec!["code"]);
    }

    #[test]
    fn release_guard_covers_identical_and_retained_followup_cells() {
        let warm = identical_prompts(16);
        let timed = identical_prompts(16);
        assert!(warm.iter().all(|p| p == &warm[0]));
        assert!(timed.iter().all(|p| p == &timed[0]));
        assert_ne!(warm[0], timed[0]);
        let options = prefix_card_options(16);
        assert_eq!(options.lengths, vec![32768]);
        assert_eq!(options.levels, vec![1, 4, 16]);
        assert_eq!(prefix_card_options(4).levels, vec![1, 4]);
        assert_eq!(prefix_card_options(1).levels, vec![1]);
        assert!(options.validate().is_ok());
    }

    #[test]
    fn release_guard_records_cached_c1_latency_and_decode() {
        let retained = json!({"points": [{"c": 1, "status": "ok", "max_tokens": 512,
            "aggregate_tok_s": 100.0, "per_request_tok_s": 100.0,
            "ttft_s": 0.2, "end_to_end_s": 5.32}]});
        let record = prefix_card_record(&[], retained.clone());
        assert_eq!(record["retained"], retained);
        assert_eq!(record["points"][0]["kind"], "cached follow-up");
        assert_eq!(record["table"]["rows"][0], json!(["cached follow-up", 1, 100.0, 100.0, 200.0, 5.32]));
        let request = super::super::context_load::request(&crate::report::Configuration::default(),
            &json!([]), "card", "timed", 1, 0, 512, 0);
        assert_eq!(request["max_tokens"], 512);
    }

    #[test]
    fn concurrency_ladder_is_bounded_by_the_server_limit() {
        let ladder = [1, 2, 4, 8, 16, 32, 64];
        for setting in ["concurrency", "max-sequences"] {
            for limit in 1..=128 {
                let mut info = ServerInfo::default();
                info.configuration.settings.push(crate::report::Setting {
                    name: setting.into(), value: Some(limit.to_string()), ..Default::default()
                });
                assert_eq!(Concurrency::levels(&info),
                    ladder.into_iter().filter(|&c| c <= limit).collect::<Vec<_>>());
            }
        }
        // Preserve the legacy default fallback before configuration is reported.
        assert_eq!(Concurrency::levels(&ServerInfo::default()), vec![1, 2, 4, 8]);
    }

    #[test]
    fn concurrent_waves_give_every_stream_its_own_prompt() {
        for wave_index in 0..2 {
            for width in [2usize, 4, 8, 16, 32, 64] {
                let pairs: HashSet<_> = (0..width).map(|i| distinct_pair(wave_index, i)).collect();
                let prompts: HashSet<_> = (0..width).map(|i| distinct_prompt(wave_index, i)).collect();
                assert_eq!((pairs.len(), prompts.len()), (width, width), "wave {wave_index} C{width}");
            }
            for stream in 0..63 {
                let (a, b) = (distinct_pair(wave_index, stream), distinct_pair(wave_index, stream + 1));
                assert!(a.0 != b.0 && a.1 != b.1, "neighbours {stream} share a style or topic");
            }
        }
        let timed: HashSet<_> = (0..64).map(|i| distinct_pair(0, i)).collect();
        assert!((0..64).all(|i| !timed.contains(&distinct_pair(1, i))), "warm-up repeats a timed prompt");
        assert!((0..64).all(|i| !distinct_prompt(0, i).contains("{topic}")));
    }

    #[test]
    fn distinct_prompt_set_changes_only_with_its_version() {
        // Each point records a version; bump the corresponding version with
        // its digest if any of the prompts in that set change.
        for (width, version, expected) in [(32, "distinct-v1", 0x39f4_4664_1a12_c590u64),
            (64, "distinct-v2", 0x00f0_c55d_5181_6a56u64)] {
            let digest = (0..2).flat_map(|w| (0..width).map(move |i| distinct_prompt(w, i)))
                .flat_map(|p| p.into_bytes().into_iter().chain([b'\n']))
                .fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
            assert_eq!((concurrency_prompts(width), digest), (version, expected));
        }
    }
}
