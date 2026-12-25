//! A blocking OpenAI client for the server's own API: streamed chat requests
//! timed the way a user sees them (SSE arrival times), optional benchmark
//! probes, and the bench token that passes the lockout.
use crate::report::StreamTiming;
use anyhow::{bail, Context, Result};
use cuteafd_api::openai::probe::{self, ProbeRecord, ProbeSpec};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Header carrying the active run's token past the lockout.
pub const BENCH_HEADER: &str = "x-cuteafd-bench";
/// Header requesting a cold (no prefix-cache lookup or retention) benchmark
/// chat completion on the ordinary `/v1/chat/completions` streaming path.
/// Authorised by the server's benchmark control credential in [`crate::http::lockout`].
pub const COLD_HEADER: &str = "x-cuteafd-bench-cold";

#[derive(Clone)]
pub struct Client {
    pub base: String,
    pub model: String,
    pub configuration: crate::report::Configuration,
    agent: ureq::Agent,
    fabric_enabled: bool,
    local_probes: bool,
    token: Option<String>,
    api_key: Option<cuteafd_api::openai::auth::ApiKey>,
    cancel: Arc<AtomicBool>,
}

/// Renew an off-path observation lease for a long standalone sweep.
pub(crate) struct FabricSubscription {
    stop: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl Drop for FabricSubscription {
    fn drop(&mut self) {
        let (stop, wake) = &*self.stop;
        *stop.lock().unwrap() = true;
        wake.notify_one();
        if let Some(thread) = self.thread.take() { let _ = thread.join(); }
    }
}

/// One completed chat request.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct Chat {
    pub timing: StreamTiming,
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<Value>,
    pub usage: Value,
    pub probe: Option<ProbeRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub raw_choices: Vec<Value>,
    /// Canonical served model ID reported by the SSE response stream, when present.
    #[serde(skip)]
    pub(crate) served_model: Option<String>,
}

#[derive(Debug, thiserror::Error)]
#[error("benchmark cancelled")]
pub struct Cancelled;

/// An upstream rejection retains its status through the benchmark API.
#[derive(Debug, thiserror::Error)]
#[error("HTTP {code}: {body}")]
pub struct UpstreamHttpError {
    pub code: u16,
    pub body: String,
}

/// `input_tokens` from a count reply that vouches for an exact count.
fn exact_count(reply: &Value) -> Result<u64> {
    anyhow::ensure!(reply["exact_token_count"].as_bool() == Some(true),
        "exact prefill requires an exact token count; count endpoint returned an estimated or unverified count");
    reply["input_tokens"].as_u64().context("count endpoint omitted input_tokens")
}

#[derive(Clone, Copy, PartialEq)]
enum ChatMode {
    Normal,
    Cold,
    Diagnostic,
    AdmissionReceipt,
}

impl Client {
    pub fn new(base: &str, token: Option<String>, cancel: Arc<AtomicBool>) -> Self {
        let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10))
            .timeout_read(Duration::from_secs(900)).build();
        Self { configuration: crate::report::Configuration::default(), base: base.trim_end_matches('/').to_string(), model: String::new(), agent, token, cancel, api_key: None, fabric_enabled: false, local_probes: false }
    }

    pub fn with_api_key(mut self, key: Option<cuteafd_api::openai::auth::ApiKey>) -> Self {
        self.api_key = key;
        self
    }
    /// Only the server's own loopback clients share its process-local probe registry.
    pub(crate) fn with_local_probes(mut self) -> Self {
        self.local_probes = true;
        self
    }

    pub fn with_fabric(mut self, enabled: bool) -> Self {
        self.fabric_enabled = enabled;
        self
    }

    fn authorize(&self, mut request: ureq::Request) -> ureq::Request {
        if let Some(key) = &self.api_key { request = request.set("Authorization", &key.authorization()); }
        else if let Some(token) = &self.token { request = request.set("Authorization", &format!("Bearer {token}")); }
        request
    }
    /// The run's lockout token (subprocesses pass it as their API key).
    pub fn token(&self) -> Option<&str> {
        self.token.as_deref()
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    pub fn check(&self) -> Result<()> {
        if self.cancelled() { Err(Cancelled.into()) } else { Ok(()) }
    }

    pub(crate) fn get(&self, path: &str) -> Result<Value> {
        let response = self.authorize(self.agent.get(&format!("{}{path}", self.base))).call()
            .with_context(|| format!("GET {path}"))?;
        Ok(response.into_json()?)
    }

    /// Ask this serving instance for its once-per-launch conditioning receipt.
    pub(crate) fn warm_prelude(&self, tokens: u64) -> Result<Value> {
        self.server_prelude(tokens, false)?.context("timed benchmark requires this server's warm prelude endpoint")
    }

    fn server_prelude(&self, tokens: u64, allow_legacy: bool) -> Result<Option<Value>> {
        let response = match self.authorize(self.agent.post(&format!("{}/v1/bench/prelude", self.base)))
            .timeout(Duration::from_secs(900)).send_json(json!({"tokens":tokens})) {
            Ok(response) => response,
            Err(ureq::Error::Status(404, _)) if allow_legacy => return Ok(None),
            Err(error) => return Err(error).context("timed benchmark requires this server's warm prelude endpoint"),
        };
        let receipt: Value = response.into_json()?;
        crate::prelude::validate(&receipt)?;
        let status = self.get("/v1/bench/status")?;
        anyhow::ensure!(status["server_instance"] == receipt["server_instance"], "warm prelude belongs to a different server instance");
        Ok(Some(receipt))
    }

    /// Frozen servers lack the endpoint; replay the same conditioning traffic.
    pub(crate) fn matched_prelude(&mut self, tokens: u64) -> Result<(Value, &'static str)> {
        anyhow::ensure!((1..=crate::sweep::MAX_TOKENS).contains(&tokens), "invalid matched prelude token limit");
        if let Some(receipt) = self.server_prelude(tokens, true)? {
            anyhow::ensure!(receipt["tokens"] == tokens, "server conditioned with a different token limit");
            return Ok((receipt, "server-v1"));
        }
        self.discover()?;
        let mut receipt = crate::prelude::run(self, tokens)?;
        receipt["tokens"] = json!(tokens);
        receipt["rounds"] = json!(crate::prelude::ROUNDS);
        receipt["complete"] = json!(true);
        Ok((receipt, "client-v1"))
    }

    /// The served model id and its `/v1/models` record; sets `self.model`.
    pub fn discover(&mut self) -> Result<Value> {
        let models = self.get("/v1/models")?;
        let record = models["data"].get(0).cloned().context("/v1/models lists no model")?;
        self.configuration.supports_thinking_off = record["supports_thinking_off"].as_bool();
        self.configuration.supports_tools = record["supports_tools"].as_bool();
        self.model = record["id"].as_str().context("model id")?.to_string();
        Ok(record)
    }

    pub fn model_record(&self) -> Result<Value> {
        let models = self.get("/v1/models")?;
        models["data"].as_array().and_then(|records| records.iter()
            .find(|record| record["id"].as_str() == Some(self.model.as_str())))
            .cloned().context("served model is no longer advertised")
    }

    /// Exact prompt tokens of `body` as the served chat route will prepare it:
    /// the server's own chat count (`/v1/bench/count_tokens`), gateway on or
    /// off. A server from before that route answers 404; only then fall back
    /// to the gateway's Messages count, whose single-user mapping is exact
    /// for these bodies.
    pub fn count_chat_tokens(&self, body: &Value) -> Result<u64> {
        crate::request::validate(&self.configuration, body)?;
        // The body the chat request sends: the served model id, as `chat` sets it.
        let mut chat = body.clone();
        chat["model"] = json!(self.model);
        let mut request = self.authorize(self.agent.post(&format!("{}/v1/bench/count_tokens", self.base)));
        if let Some(token) = &self.token { request = request.set(BENCH_HEADER, token); }
        self.check()?;
        let reply: Value = match request.send_json(chat) {
            Ok(response) => response.into_json()?,
            Err(ureq::Error::Status(404, _)) => return self.count_messages_tokens(body),
            Err(error) => return Err(anyhow::Error::new(error).context("exact chat count /v1/bench/count_tokens")),
        };
        exact_count(&reply)
    }

    /// Single-user benchmark bodies map identically to Messages, including
    /// thinking. Reject other shapes rather than losing template fields.
    fn count_messages_tokens(&self, body: &Value) -> Result<u64> {
        let messages = body["messages"].as_array().context("count requires messages")?;
        anyhow::ensure!(messages.len() == 1 && messages[0]["role"] == "user"
            && messages[0]["content"].is_string(), "exact count only supports a single text user message");
        anyhow::ensure!(body.as_object().context("chat body")?.keys().all(|k|
            matches!(k.as_str(), "messages" | "thinking" | "max_tokens" | "temperature")),
            "exact count cannot translate this chat template's fields");
        // The Messages default differs from Chat's; always send the switch.
        let count = json!({"model": self.model, "messages": messages, "max_tokens": 1,
            "thinking": body.get("thinking").cloned().unwrap_or(json!({"type":"enabled"}))});
        let mut request = self.authorize(self.agent.post(&format!("{}/v1/messages/count_tokens", self.base)));
        if let Some(token) = &self.token { request = request.set(BENCH_HEADER, token); }
        self.check()?;
        let reply: Value = request.send_json(count).context("exact count endpoint /v1/messages/count_tokens")?
            .into_json()?;
        exact_count(&reply)
    }

    /// The serving instance's launch settings from `/v1/bench/status`; a server
    /// that reports none (an older or fixture server) yields an empty list.
    pub fn server_settings(&self) -> Result<Vec<crate::report::Setting>> {
        let status = self.get("/v1/bench/status").context("server settings")?;
        match status.get("settings") {
            None | Some(Value::Null) => Ok(Vec::new()),
            Some(settings) => Ok(serde_json::from_value(settings.clone())?),
        }
    }

    pub fn prefill_unit_rows(&self) -> Result<u64> {
        let status = self.get("/v1/bench/status").context("prefill unit metadata")?;
        let settings: Vec<crate::report::Setting> = serde_json::from_value(status["settings"].clone())?;
        crate::prefill::unit_rows(&settings)
    }

    /// HTTP media probes bypass the older in-process ProbeSpec registration shape.
    pub fn media_probe(&self, mut body: Value, spec: Value) -> Result<Value> {
        self.check()?;
        crate::request::validate(&self.configuration, &body)?;
        body["model"] = json!(self.model);
        body["stream"] = json!(false);
        let mut request = self.agent.post(&format!("{}/v1/bench/probe", self.base))
            .set("content-type", "application/json");
        if let Some(token) = &self.token {
            request = request.set(BENCH_HEADER, token).set("Authorization", &format!("Bearer {token}"));
        }
        match self.authorize(request).send_json(serde_json::json!({"body": body, "spec": spec})) {
            Ok(response) => Ok(response.into_json()?),
            Err(ureq::Error::Status(code, response)) => {
                let detail = response.into_string().unwrap_or_default();
                bail!("media probe HTTP {code}: {}", detail.chars().take(400).collect::<String>());
            }
            Err(error) => Err(error).context("media probe request"),
        }
    }

    /// Short, bounded reads for the in-wave pool observer.
    pub fn pool_observation(&self) -> Value {
        let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(2))
            .timeout_read(Duration::from_secs(2)).build();
        let get = |path: &str| self.authorize(agent.get(&format!("{}{path}", self.base)))
            .call().ok().and_then(|r| r.into_json::<Value>().ok()).unwrap_or(Value::Null);
        let stats = get("/v1/stats");
        let console = get("/v1/console/snapshot");
        json!({"active": stats["active"], "prefilling": stats["prefilling"], "queued": stats["queued"],
            "prefix_cache": stats["prefix_cache"], "console": console["g"]})
    }

    pub(crate) fn fabric_subscription(&self) -> Option<FabricSubscription> {
        if !self.fabric_enabled { return None; }
        let stop = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let (client, signal) = (self.clone(), stop.clone());
        let thread = std::thread::Builder::new().name("fabric-lease".into()).spawn(move || {
            cuteafd_transport::traffic::background_priority();
            loop {
                let _ = client.fabric();
                let (stop, wake) = &*signal;
                let stopped = wake.wait_timeout_while(stop.lock().unwrap(), Duration::from_secs(1), |stop| !*stop).unwrap().0;
                if *stopped || client.cancelled() { break; }
            }
        }).ok()?;
        Some(FabricSubscription { stop, thread: Some(thread) })
    }

    /// Cached 1 Hz observations; no sysfs or peer I/O in this HTTP handler.
    pub fn fabric(&self) -> Option<cuteafd_transport::traffic::Snapshot> {
        if !self.fabric_enabled { return None; }
        let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_millis(200))
            .timeout_read(Duration::from_millis(300)).build();
        self.authorize(agent.get(&format!("{}/v1/fabric", self.base))).call().ok()?.into_json().ok()
    }

    /// Decode counters are sampled outside the timed request.
    pub fn decode_counters(&self) -> Option<Value> {
        self.get("/v1/console/snapshot").ok()?.get("g")?.get("totals").cloned()
    }

    /// Wait outside request timing for a new 1 Hz observation on each known
    /// host. This excludes the preceding warm-up and includes the final work;
    /// rates describe the sampled envelope, including idle boundary padding.
    pub fn fabric_mark(&self) -> Option<cuteafd_transport::traffic::Snapshot> {
        let mut before = self.fabric()?;
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if self.cancel.load(Ordering::Relaxed) || Instant::now() >= deadline { return None; }
            let after = self.fabric()?;
            if after.hosts.keys().any(|name| !before.hosts.contains_key(name)) {
                before = after;
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
            let fresh = !after.hosts.is_empty() && after.hosts.values().all(|h| !h.incarnation.is_empty() && h.sampled_s > 0.0)
                && after.hosts.values().any(|h| !h.ports.is_empty()) && before.hosts.iter().all(|(name, b)| after.hosts.get(name)
                .is_none_or(|a| a.incarnation != b.incarnation || a.sampled_s > b.sampled_s));
            let storage_ready = after.hosts.values().all(|h| h.sources.get("sparknest")
                .is_none_or(|s| !matches!(s.status.as_str(), "waiting" | "stale")));
            if fresh && storage_ready { return Some(after); }
            if Instant::now() >= deadline { return None; }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    pub fn fabric_since(&self, before: Option<cuteafd_transport::traffic::Snapshot>, name: &str, timed: bool)
        -> Option<crate::fabric::Phase> {
        let phase = crate::fabric::interval(name, timed, &before?, &self.fabric_mark()?);
        if phase.ports.is_empty() { return None; }
        // Logging runs after timing and remains best-effort for older servers.
        if let Ok(value) = serde_json::to_value(&phase) {
            let request = self.authorize(self.agent.post(&format!("{}/v1/fabric/phase", self.base)))
                .timeout(Duration::from_secs(2));
            let _ = request.send_json(value);
        }
        Some(phase)
    }

    pub fn stats(&self) -> Result<Value> {
        self.get("/v1/stats")
    }

    /// The server's report clock (`/v1/thermal` `now_s`): the query time a window is
    /// measured on. A GPU's sample time is `current.gpus[].sampled_s` and is not this
    /// mark. `None` when the server has no throttle report (older build, or no NVML).
    pub fn thermal_mark(&self) -> Option<f64> {
        let value = self.get("/v1/thermal").ok()?;
        value["available"].as_bool().filter(|a| *a)?;
        value["now_s"].as_f64()
    }

    /// The GPU throttle summary since `from` (a [`Self::thermal_mark`]) until now.
    pub fn thermal_since(&self, from: Option<f64>) -> Option<Value> {
        let value = self.get(&format!("/v1/thermal?from={}", from?)).ok()?;
        value.get("window").cloned().filter(|w| !w.is_null())
    }

    /// The GPU throttle summary over `[from, to]` on the thermal clock.
    pub fn thermal_between(&self, from: f64, to: f64) -> Option<Value> {
        let value = self.get(&format!("/v1/thermal?from={from}&to={to}")).ok()?;
        value.get("window").cloned().filter(|w| !w.is_null())
    }

    /// A streamed chat completion. `body` needs no `model` or `stream`;
    /// `probe` registers benchmark diagnostics for this request.
    pub fn chat(&self, body: Value, probe: Option<ProbeSpec>) -> Result<Chat> {
        if !self.local_probes {
            if let Some(spec) = &probe {
                // Register in the serving process, not this external CLI's registry.
                // The HTTP probe returns timings measured by that process's streamed client.
                return serde_json::from_value(self.media_probe(body, serde_json::to_value(spec)?)?)
                    .context("remote benchmark probe response");
            }
        }
        self.chat_inner(body, probe, ChatMode::Normal)
    }

    /// A streamed cold chat completion (no prefix-cache lookup or retention) on
    /// the ordinary `/v1/chat/completions` path. Unlike `chat(..., Some(cold))`
    /// on external clients, this never routes through `/v1/bench/probe` or its
    /// single-run lock, so single-stream and concurrent waves share the exact
    /// same streaming measurement path.
    pub fn chat_cold(&self, body: Value) -> Result<Chat> {
        if self.local_probes {
            return self.chat_inner(body, Some(ProbeSpec { cold: true, ..Default::default() }), ChatMode::Normal);
        }
        self.chat_inner(body, None, ChatMode::Cold)
    }

    pub(crate) fn chat_diagnostic(&self, body: Value) -> Result<Chat> {
        self.chat_inner(body, None, ChatMode::Diagnostic)
    }

    /// Observe admission without changing cache or speculation policy. A remote
    /// probe would use the serialized probe endpoint and invalidate concurrency.
    pub(crate) fn chat_with_receipt(&self, body: Value) -> Result<Chat> {
        anyhow::ensure!(self.local_probes, "admission receipts need the in-server client");
        self.chat_inner(body, Some(ProbeSpec::default()), ChatMode::AdmissionReceipt)
    }

    fn chat_inner(&self, mut body: Value, probe: Option<ProbeSpec>, mode: ChatMode) -> Result<Chat> {
        self.check()?;
        crate::request::validate(&self.configuration, &body)?;
        body["model"] = json!(self.model);
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
        let mut request = self.agent.post(&format!("{}/v1/chat/completions", self.base))
            .set("content-type", "application/json");
        if let Some(token) = &self.token {
            request = request.set(BENCH_HEADER, token);
        }
        if mode == ChatMode::Cold {
            request = request.set(COLD_HEADER, "1");
        }
        let registered = probe.map(|spec| probe::registry().register(spec));
        if let Some((id, _)) = &registered {
            request = request.set(probe::HEADER, id);
        }
        let sent = std::time::SystemTime::now();
        let started = Instant::now();
        let response = match self.authorize(request).send_string(&body.to_string()) {
            Ok(response) => response,
            Err(ureq::Error::Status(code, response)) => {
                let mut bytes = Vec::new();
                let _ = response.into_reader().take(4097).read_to_end(&mut bytes);
                let truncated = bytes.len() > 4096;
                bytes.truncate(4096);
                let mut text = String::from_utf8_lossy(&bytes).into_owned();
                if truncated { text.push_str(" [truncated]"); }
                return Err(UpstreamHttpError { code, body: text }.into());
            }
            Err(error) => return Err(error).context("chat request"),
        };
        let mut chat = Chat::default();
        let mut response_id = None;
        let (mut first, mut last, mut reasoning_end) = (None::<f64>, None::<f64>, None::<f64>);
        let mut finish_reason = None;
        let mut tool_calls: Vec<Value> = Vec::new();
        let receipt = mode == ChatMode::AdmissionReceipt;
        if receipt {
            anyhow::ensure!(response.status() == 200 && response.content_type() == "text/event-stream",
                "expected HTTP 200 event stream for admission receipt");
        }
        let mut lines = BufReader::new(response.into_reader()).lines();
        let mut done = false;
        while let Some(line) = lines.next() {
            if self.cancelled() {
                // Dropping the reader closes the connection: the server stops this request.
                return Err(Cancelled.into());
            }
            let line = line.context("reading the event stream")?;
            let Some(data) = line.strip_prefix("data: ") else { continue };
            if data == "[DONE]" {
                if receipt {
                    anyhow::ensure!(lines.next().transpose()?.as_deref() == Some(""), "partial DONE event");
                    for remaining in lines.by_ref() {
                        anyhow::ensure!(remaining?.trim().is_empty(), "unexpected event after DONE");
                    }
                }
                done = true;
                break;
            }
            let at = started.elapsed().as_secs_f64();
            let event: Value = serde_json::from_str(data).with_context(|| format!("event {data}"))?;
            if let Some(error) = event.get("error") {
                bail!("stream error: {error}");
            }
            if let Some(served) = event["model"].as_str().filter(|s| !s.is_empty()) {
                chat.served_model = Some(served.to_owned());
            }
            if let Some(usage) = event.get("usage").filter(|u| !u.is_null()) {
                // The final usage chunk has the same ID as the streamed tokens,
                // including when speculation is off. Never retain arbitrary IDs.
                response_id = event["id"].as_str().and_then(|id| id.strip_prefix("chatcmpl-"))
                    .and_then(|suffix| uuid::Uuid::parse_str(suffix).ok());
                chat.usage = usage.clone();
            }
            let Some(choice) = event["choices"].get(0) else { continue };
            if mode == ChatMode::Diagnostic { chat.raw_choices.push(choice.clone()); }
            let delta = &choice["delta"];
            let mut produced = false;
            if let Some(text) = delta["reasoning_content"].as_str().filter(|t| !t.is_empty()) {
                chat.reasoning.push_str(text);
                produced = true;
            }
            let mut answer = false;
            if let Some(text) = delta["content"].as_str().filter(|t| !t.is_empty()) {
                chat.content.push_str(text);
                produced = true;
                answer = true;
            }
            if let Some(calls) = delta["tool_calls"].as_array().filter(|c| !c.is_empty()) {
                merge_tool_calls(&mut tool_calls, calls);
                produced = true;
                answer = true;
            }
            if produced {
                first.get_or_insert(at);
                last = Some(at);
            }
            if answer && !chat.reasoning.is_empty() {
                reasoning_end.get_or_insert(at);
            }
            if let Some(reason) = choice["finish_reason"].as_str() {
                finish_reason = Some(reason.to_string());
                last.get_or_insert(at);
            }
        }
        anyhow::ensure!(!receipt || done, "event stream ended before DONE");
        let total = started.elapsed().as_secs_f64();
        let usage = &chat.usage;
        let number = |v: &Value| v.as_u64().unwrap_or(0);
        let cycles = usage["speculation"]["cycles"].as_u64().filter(|&n| n > 0);
        chat.timing = StreamTiming {
            request_window: response_id.and_then(|id| Some(crate::report::RequestWindow {
                request_id: format!("chatcmpl-{id}"),
                sent_unix_us: sent.duration_since(std::time::UNIX_EPOCH).ok()?.as_micros().try_into().ok()?,
            })),
            opening: if chat.reasoning.is_empty() { &chat.content } else { &chat.reasoning }.chars().take(120).collect(),
            tokens_per_cycle: cycles.map(|n| number(&usage["completion_tokens"]).saturating_sub(1) as f64 / n as f64),
            speculation: usage.get("speculation").filter(|v| v.is_object()).cloned(),
            cycles_unavailable: cycles.is_none().then(|| "speculation did not run or server omitted request-local counters".into()),
            prompt_tokens: number(&usage["prompt_tokens"]),
            completion_tokens: number(&usage["completion_tokens"]),
            cached_tokens: usage.get("prompt_cache_hit_tokens").map(number)
                .unwrap_or_else(|| number(&usage["prompt_tokens_details"]["cached_tokens"])),
            reasoning_tokens: number(&usage["completion_tokens_details"]["reasoning_tokens"]),
            ttft_s: first.unwrap_or(total),
            total_s: total,
            decode_s: match (first, last) { (Some(a), Some(b)) => (b - a).max(0.0), _ => 0.0 },
            reasoning_end_s: reasoning_end,
            finish_reason,
        };
        chat.tool_calls = tool_calls;
        if let Some((_, probe)) = &registered {
            if probe.spec.record_state && probe.record().engine.as_deref() == Some("deepseek_v41") {
                probe.wait_state()?;
            }
        }
        chat.probe = registered.map(|(_, probe)| probe.record());
        Ok(chat)
    }
}

impl Chat {
    /// Replay the model's actual turn, including reasoning-only length cuts.
    pub(crate) fn assistant_message(&self) -> Value {
        let mut message = json!({"role": "assistant", "content": self.content});
        if !self.reasoning.is_empty() {
            message["reasoning_content"] = json!(self.reasoning);
        }
        if !self.tool_calls.is_empty() {
            message["tool_calls"] = json!(self.tool_calls);
        }
        message
    }
}

/// Streamed tool-call deltas assembled by index.
fn merge_tool_calls(calls: &mut Vec<Value>, deltas: &[Value]) {
    for delta in deltas {
        let index = delta["index"].as_u64().unwrap_or(calls.len() as u64) as usize;
        while calls.len() <= index {
            calls.push(json!({"id": "", "type": "function", "function": {"name": "", "arguments": ""}}));
        }
        let call = &mut calls[index];
        if let Some(id) = delta["id"].as_str() {
            call["id"] = json!(id);
        }
        if let Some(name) = delta["function"]["name"].as_str() {
            let joined = format!("{}{}", call["function"]["name"].as_str().unwrap_or(""), name);
            call["function"]["name"] = json!(joined);
        }
        if let Some(arguments) = delta["function"]["arguments"].as_str() {
            let joined = format!("{}{}", call["function"]["arguments"].as_str().unwrap_or(""), arguments);
            call["function"]["arguments"] = json!(joined);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The chat count goes to the server's own route; only a server from
    /// before it (404) is counted through the gateway's Messages route.
    #[test]
    fn chat_count_uses_the_bench_route_and_falls_back_only_on_not_found() {
        use std::io::Write;
        for (code, fallback) in [(200u16, false), (404, true), (500, false)] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let worker = std::thread::spawn(move || {
                let mut paths = Vec::new();
                for _ in 0..if fallback { 2 } else { 1 } {
                    let (mut socket, _) = listener.accept().unwrap();
                    socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                    let mut reader = BufReader::new(socket.try_clone().unwrap());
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
                    let mut body = vec![0; length]; reader.read_exact(&mut body).unwrap();
                    let body: Value = serde_json::from_slice(&body).unwrap();
                    // Both counts name the served model, as the chat request does.
                    assert_eq!(body["model"], "served-model", "{path}");
                    let status = if path == "/v1/bench/count_tokens" { code } else { 200 };
                    let reply = json!({"input_tokens": if path == "/v1/bench/count_tokens" { 8192 } else { 8191 },
                        "exact_token_count": true}).to_string();
                    write!(socket, "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                        reply.len()).unwrap();
                    paths.push(path);
                }
                paths
            });
            let mut client = Client::new(&format!("http://{address}"), None, Arc::new(AtomicBool::new(false)));
            client.model = "served-model".into();
            let body = json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":1,"temperature":0});
            let counted = client.count_chat_tokens(&body);
            let paths = worker.join().unwrap();
            match code {
                200 => assert_eq!((counted.unwrap(), paths), (8192, vec!["/v1/bench/count_tokens".to_string()])),
                404 => assert_eq!((counted.unwrap(), paths),
                    (8191, vec!["/v1/bench/count_tokens".to_string(), "/v1/messages/count_tokens".to_string()])),
                _ => assert!(counted.is_err() && paths == ["/v1/bench/count_tokens"]),
            }
        }
    }

    #[test]
    fn discover_reads_the_declared_tool_support() {
        use std::io::Write;
        for (record, expected) in [(r#"{"id":"m","supports_tools":false}"#, Some(false)),
            (r#"{"id":"m","supports_tools":true}"#, Some(true)), (r#"{"id":"m"}"#, None)] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let body = format!(r#"{{"data":[{record}]}}"#);
            let worker = std::thread::spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(socket.try_clone().unwrap());
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap() > 2 { line.clear(); }
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()).unwrap();
            });
            let mut client = Client::new(&format!("http://{address}"), None, Arc::new(AtomicBool::new(false)));
            client.discover().unwrap();
            worker.join().unwrap();
            assert_eq!(client.configuration.supports_tools, expected, "{record}");
        }
    }

    #[test]
    fn matched_prelude_replays_the_server_sequence_only_on_endpoint_not_found() {
        use std::io::Write;
        for (code, expected_path) in [(200, Some("server-v1")), (404, Some("client-v1")), (500, None)] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let worker = std::thread::spawn(move || {
                let serve = |method: &str, path: &str, code: u16, reply: &str| {
                    let (mut socket, _) = listener.accept().unwrap();
                    socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                    let mut reader = BufReader::new(socket.try_clone().unwrap());
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    assert!(line.starts_with(&format!("{method} {path} ")), "unexpected request: {line}");
                    let mut length = 0;
                    loop {
                        line.clear();
                        assert!(reader.read_line(&mut line).unwrap() > 0);
                        if line == "\r\n" { break; }
                        if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
                            length = value.trim().parse::<usize>().unwrap();
                        }
                    }
                    let mut body = vec![0; length];
                    reader.read_exact(&mut body).unwrap();
                    write!(socket, "HTTP/1.1 {code} fixture\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}", reply.len()).unwrap();
                    if body.is_empty() { Value::Null } else { serde_json::from_slice(&body).unwrap() }
                };
                let tokens = 192;
                let receipt = json!({"schema":crate::prelude::SCHEMA,"tokens":tokens,"complete":true,
                    "requests":vec![Value::Null;6],"server_instance":"fixed"});
                let body = serve("POST", "/v1/bench/prelude", code, &receipt.to_string());
                assert_eq!(body["tokens"], tokens);
                if code == 200 {
                    serve("GET", "/v1/bench/status", 200, r#"{"server_instance":"fixed"}"#);
                } else if code == 404 {
                    serve("GET", "/v1/models", 200, r#"{"data":[{"id":"model","supports_thinking_off":true}]}"#);
                    let mut requests = 0;
                    for round in 0..crate::prelude::ROUNDS {
                        for (kind, prompt) in crate::baseline::CONTENT {
                            serve("GET", "/v1/stats", 200, "{}");
                            serve("GET", "/v1/console/snapshot", 200, "{}");
                            let body = serve("POST", "/v1/chat/completions", 200,
                                "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n");
                            assert_eq!(body["messages"][0]["content"], format!("[cuteafd-bench-prelude-v1-{round}-{kind}] {prompt}"));
                            assert_eq!(body["max_tokens"], tokens);
                            assert_eq!(body["temperature"], 0);
                            requests += 1;
                            serve("GET", "/v1/stats", 200, "{}");
                            serve("GET", "/v1/console/snapshot", 200, "{}");
                        }
                    }
                    assert_eq!(requests, 6);
                    serve("GET", "/v1/stats", 200, "{}");
                }
            });
            let mut client = Client::new(&format!("http://{address}"), None, Default::default());
            let result = client.matched_prelude(192);
            worker.join().unwrap();
            if let Some(path) = expected_path {
                let (receipt, actual_path) = result.unwrap();
                assert_eq!(actual_path, path);
                assert_eq!(receipt["requests"].as_array().unwrap().len(), 6);
            } else {
                assert!(result.unwrap_err().to_string().contains("requires this server's warm prelude endpoint"));
            }
        }
    }

    #[test]
    fn assistant_replay_preserves_reasoning_and_tool_calls_without_inventing_text() {
        let mut chat = Chat::default();
        chat.reasoning = "Let me check".into();
        assert_eq!(chat.assistant_message(), json!({"role": "assistant", "content": "", "reasoning_content": "Let me check"}));
        chat.content = "OK".into();
        chat.tool_calls = vec![json!({"id": "call", "type": "function", "function": {"name": "lookup", "arguments": "{}"}})];
        let replay = chat.assistant_message();
        assert_eq!(replay["content"], "OK");
        assert_eq!(replay["reasoning_content"], "Let me check");
        assert_eq!(replay["tool_calls"], json!(chat.tool_calls));
        assert_eq!(Chat { content: "OK".into(), ..Default::default() }.assistant_message(),
            json!({"role": "assistant", "content": "OK"}));
    }

    #[test]
    fn fabric_mark_waits_for_new_peers_to_advance() {
        use std::io::Write;
        use cuteafd_transport::traffic::{HostSample, PortSample, Snapshot};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let worker = std::thread::spawn(move || {
            for step in 0..4 {
                let mut sample = Snapshot::default();
                for (name, time) in [("coordinator", step as f64), ("peer", (step as f64 - 1.0).max(0.0))] {
                    if time > 0.0 {
                        sample.hosts.insert(name.into(), HostSample { incarnation: name.into(), sampled_s: time,
                            ports: vec![PortSample { device: "nic".into(), port: 1, ..Default::default() }], ..Default::default() });
                    }
                }
                let body = serde_json::to_vec(&sample).unwrap();
                let (mut socket, _) = listener.accept().unwrap();
                socket.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                let mut reader = BufReader::new(socket.try_clone().unwrap());
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" { break; }
                }
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
                socket.write_all(&body).unwrap();
            }
        });
        let client = Client::new(&base, None, Arc::new(AtomicBool::new(false))).with_fabric(true);
        let mark = client.fabric_mark().unwrap();
        assert_eq!(mark.hosts["peer"].sampled_s, 2.0);
        worker.join().unwrap();
    }

    #[test]
    fn fabric_is_opt_in_without_http_or_background_work() {
        let client = Client::new("not-a-url", None, Arc::new(AtomicBool::new(false)));
        assert!(client.fabric().is_none());
        assert!(client.fabric_mark().is_none());
        assert!(client.fabric_subscription().is_none());
    }

    #[test]
    fn chat_rejection_has_a_typed_upstream_status() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut request = Vec::new();
            let mut byte = [0];
            while !request.ends_with(b"\r\n\r\n") {
                socket.read_exact(&mut byte).unwrap();
                request.push(byte[0]);
            }
            let headers = String::from_utf8(request).unwrap();
            let length: usize = headers.lines().find_map(|line| line.split_once(':')
                .filter(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                .map(|(_, value)| value.trim().parse().unwrap())).unwrap();
            let mut body = vec![0; length];
            socket.read_exact(&mut body).unwrap();
            socket.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 26\r\nConnection: close\r\n\r\nvision encoder unavailable").unwrap();
        });
        let client = Client::new(&base, None, Arc::new(AtomicBool::new(false)));
        let error = client.chat(json!({"messages": []}), None).unwrap_err();
        server.join().unwrap();
        let upstream = error.downcast_ref::<UpstreamHttpError>().unwrap();
        assert_eq!(upstream.code, 503);
        assert_eq!(upstream.body, "vision encoder unavailable");
    }

    #[test]
    fn remote_cold_probe_bypasses_a_warm_template_prefix() {
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            for cold in [false, true] {
                let (mut socket, _) = listener.accept().unwrap();
                socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut reader = BufReader::new(socket.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert!(line.starts_with(if cold { "POST /v1/bench/probe " } else { "POST /v1/chat/completions " }));
                let mut length = 0;
                loop {
                    line.clear(); reader.read_line(&mut line).unwrap();
                    if line == "\r\n" { break; }
                    assert!(!line.to_lowercase().starts_with("x-cuteafd-probe:"), "remote registry IDs cannot cross processes");
                    if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse::<usize>().unwrap();
                    }
                }
                let mut bytes = vec![0; length]; reader.read_exact(&mut bytes).unwrap();
                let request: Value = serde_json::from_slice(&bytes).unwrap();
                let body = if cold { &request["body"] } else { &request };
                assert_eq!(body["messages"][0]["content"], "shared template prefix: request");
                let reply = if cold {
                    assert_eq!(request["spec"]["cold"], true);
                    let spec: ProbeSpec = serde_json::from_value(request["spec"].clone()).unwrap();
                    // The remote server has its own registry and registers the received spec.
                    let registry = probe::ProbeRegistry::default();
                    let (id, pending) = registry.register(spec);
                    let claimed = registry.claim(&id).unwrap();
                    assert!(claimed.spec.cold);
                    claimed.admitted("remote", &[1; 256], 0);
                    serde_json::to_string(&Chat { timing: StreamTiming {
                        prompt_tokens: 256, completion_tokens: 1, cached_tokens: 0,
                        ttft_s: 0.25, total_s: 0.25, ..Default::default()
                    }, content: "cold".into(), probe: Some(pending.record()), ..Default::default() }).unwrap()
                } else {
                    "data: {\"choices\":[{\"delta\":{\"content\":\"warm\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":256,\"completion_tokens\":1,\"speculation\":{\"request_id\":\"warm-request\",\"proposed\":3,\"accepted\":0,\"cycles\":2},\"prompt_tokens_details\":{\"cached_tokens\":192}}}\n\ndata: [DONE]\n\n".into()
                };
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    if cold { "application/json" } else { "text/event-stream" }, reply.len(), reply).unwrap();
            }
        });
        let client = Client::new(&base, None, Arc::new(AtomicBool::new(false)));
        let body = json!({"messages":[{"role":"user","content":"shared template prefix: request"}]});
        let warm = client.chat(body.clone(), None).unwrap();
        assert_eq!(warm.timing.cached_tokens, 192);
        assert_eq!(warm.timing.opening,"warm");
        assert_eq!(warm.timing.speculation.as_ref().unwrap()["request_id"],"warm-request");
        assert_eq!(warm.timing.tokens_per_cycle,Some(0.));
        assert_eq!(warm.timing.cycles_unavailable,None);
        let cold = client.chat(body, Some(ProbeSpec { cold: true, ..Default::default() })).unwrap();
        assert_eq!(cold.timing.cached_tokens, 0);
        assert_eq!(cold.timing.ttft_s, 0.25);
        assert!(cold.timing.request_window.is_none(), "legacy probe");
        assert!(cold.probe.unwrap().cold);
        server.join().unwrap();
    }

    #[test]
    fn media_probe_uses_http_token_and_model() {
        use std::io::Read;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let worker = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut reader = BufReader::new(&mut socket);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert!(line.starts_with("POST /v1/bench/probe "));
            let (mut length, mut auth) = (0usize, false);
            loop {
                line.clear(); reader.read_line(&mut line).unwrap();
                if line == "\r\n" { break; }
                if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
                if line.to_lowercase().starts_with("x-cuteafd-bench: secret") { auth = true; }
            }
            assert!(auth);
            let mut bytes = vec![0; length]; reader.read_exact(&mut bytes).unwrap();
            let request: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(request["body"]["model"], "model");
            assert_eq!(request["body"]["stream"], false);
            assert_eq!(request["spec"]["media"][0]["key"], "key");
            drop(reader);
            use std::io::Write;
            socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}").unwrap();
        });
        let mut client = Client::new(&format!("http://{address}"), Some("secret".into()), Arc::new(AtomicBool::new(false)));
        client.model = "model".into();
        client.media_probe(json!({"messages": []}), json!({"media": [{"key":"key"}]})).unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn chat_cold_uses_streaming_chat_path_with_cold_header() {
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let id = uuid::Uuid::new_v4();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert!(line.starts_with("POST /v1/chat/completions "), "unexpected request: {line}");
            let (mut length, mut cold, mut auth) = (0usize, false, false);
            loop {
                line.clear();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" { break; }
                let lower = line.to_lowercase();
                if let Some(value) = lower.strip_prefix("content-length:") {
                    length = value.trim().parse::<usize>().unwrap();
                }
                if lower.trim_end() == format!("{COLD_HEADER}: 1") { cold = true; }
                if lower.trim_end() == "authorization: bearer bench-key" { auth = true; }
                assert!(!lower.starts_with("x-cuteafd-probe:"), "external client must not send local probe IDs");
            }
            assert!(cold, "chat_cold must send {COLD_HEADER}: 1");
            assert!(auth, "chat_cold must authorize with API key");
            let mut bytes = vec![0; length];
            reader.read_exact(&mut bytes).unwrap();
            let request: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(request["stream"], true);
            let event = json!({"choices":[{"delta":{"content":"cold"},"finish_reason":"stop"}]});
            let usage = json!({"id":format!("chatcmpl-{id}"),"choices":[],
                "usage":{"prompt_tokens":72,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":0}}});
            let reply = format!("data: {event}\n\ndata: {usage}\n\ndata: [DONE]\n\n");
            write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()).unwrap();
        });
        let key = cuteafd_api::openai::auth::ApiKey::new("bench-key").unwrap();
        let client = Client::new(&base, None, Arc::new(AtomicBool::new(false))).with_api_key(Some(key));
        let now = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_micros() as u64;
        let before = now();
        let chat = client.chat_cold(json!({"messages":[{"role":"user","content":"prompt"}]})).unwrap();
        server.join().unwrap();
        let timing: StreamTiming = serde_json::from_value(json!(chat.timing)).unwrap();
        let window = timing.request_window.unwrap();
        assert_eq!(window.request_id, format!("chatcmpl-{id}"));
        assert!((before..=now()).contains(&window.sent_unix_us));
        assert_eq!(chat.content, "cold");
        assert_eq!(chat.timing.prompt_tokens, 72);
        assert_eq!(chat.timing.cached_tokens, 0);
    }

    #[test]
    fn tool_call_deltas_merge_by_index() {
        let mut calls = Vec::new();
        merge_tool_calls(&mut calls, &[json!({"index": 0, "id": "c1", "function": {"name": "get_", "arguments": "{\"ci"}})]);
        merge_tool_calls(&mut calls, &[json!({"index": 0, "function": {"name": "weather", "arguments": "ty\": 1}"}})]);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], "{\"city\": 1}");
        assert_eq!(calls[0]["id"], "c1");
    }
}
