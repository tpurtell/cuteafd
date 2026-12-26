//! Pre-endpoint in-process multi-model sidecar router.
//!
//! Sits in front of all four serving surfaces (`/v1/chat/completions`,
//! `/v1/messages` + `/v1/messages/count_tokens`, `/v1/responses` + subroutes,
//! and `/v1/models` + `/v1/models/{id}`), dispatching requests that name a
//! registered sidecar model or alias directly to that sidecar's in-process
//! router before primary model handling.
//!
//! Design contracts:
//! - Sidecar names/aliases match **first**, ahead of the primary `ModelMap`
//!   (even when primary `accept_any` / official-model-names mode is enabled).
//! - Unhealthy/faulted sidecars fail closed with **HTTP 503 Service
//!   Unavailable** in the endpoint's wire format (OpenAI or Anthropic JSON) and
//!   **never** fall through to the primary model.
//! - Primary requests bypass sidecar execution with zero behavior change; when
//!   no sidecars are configured, the middleware is not mounted at all.
//! - Usage accounting (`crate::usage::track`) wraps the primary server once, so
//!   each proxied sidecar request shares that single `UsageHandle` and is
//!   counted exactly once.
//! - `GET /v1/models` merges the primary model first (`"role": "primary"`),
//!   followed by healthy sidecar entries (`"role": "sidecar_llm"`), with each
//!   model reporting its own accurate `context_window`, `max_output_tokens`,
//!   and `capabilities`.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
    sync::Arc,
    time::Duration,
};

use anyhow::{bail, ensure, Result};
use axum::{
    body::{to_bytes, Body},
    extract::{rejection::BytesRejection, DefaultBodyLimit, FromRequest, Request, State},
    http::{header, HeaderMap, Method, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tower::{Layer as _, ServiceExt};

use crate::{
    audio_transcriptions::{
        self, TranscriptionBackend, TranscriptionResponseFormat, MAX_INFLIGHT_ASR_REQUESTS,
        MAX_MULTIPART_BODY_BYTES, MAX_PROMPT_BYTES,
    },
    gateway::{
        ErrorKind, GatewayError, ModelMap, SessionStore, Transcriber, TranscriptEvent,
        TranscriptStream, TranscriptionRequest as RealtimeTranscriptionRequest, TurnGate,
    },
    openai::{
        health::HealthWitness, model_record_for, router_for_model_with_sessions, ConsoleHub,
        GatewayMount, ModelProfile, NativeLimits, NativeRequest, SharedStats,
    },
    usage::{Details, UsageHandle},
};

/// In-process request extension inserted ONLY by `cuteafd-bench`'s lockout
/// middleware after verifying the internal active-run `BENCH_HEADER` token,
/// allowing `/v1/bench/probe` loopback probes to target registered sidecars
/// while external client traffic stays blocked by `TurnGate`.
#[derive(Debug, Clone, Copy)]
pub struct InternalBenchAuthorized;

/// Serving role advertised in `/v1/models` when sidecars are enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarRole {
    SidecarLlm,
    SidecarAsr,
    SidecarTts,
}

impl SidecarRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SidecarLlm => "sidecar_llm",
            Self::SidecarAsr => "sidecar_asr",
            Self::SidecarTts => "sidecar_tts",
        }
    }
}

/// One in-process sidecar engine registered behind the shared gateway.
#[derive(Clone)]
pub struct SidecarEntry {
    /// Canonical served model ID (e.g. `LiquidAI/LFM3-1.7B-NVFP4` or `Qwen/Qwen3-ASR-0.6B`).
    pub model_id: String,
    /// Exact short aliases (e.g. `lfm3`, `qwen3-asr`) and/or trailing-`*` prefix patterns
    /// (e.g. `claude-haiku-*`).
    pub aliases: Vec<String>,
    /// Role reported in `/v1/models` (`"sidecar_llm"` or `"sidecar_asr"`).
    pub role: SidecarRole,
    /// Per-sidecar health witness; a fault here returns HTTP 503 on sidecar
    /// routes without affecting primary `/health`.
    pub health: HealthWitness,
    /// Produces this sidecar's own `/v1/models` JSON entry (never copied from
    /// the primary model).
    pub model_record: Arc<dyn Fn() -> Value + Send + Sync>,
    /// Optional per-sidecar stats snapshot exposed under primary `/v1/stats`.
    pub stats: Option<Arc<dyn Fn() -> Value + Send + Sync>>,
    /// Responses `SessionStore` bound to this sidecar's gateway (shared with
    /// the primary gateway and consulted for ID-based Responses routing).
    pub sessions: SessionStore,
    /// In-process Axum router handling `/v1/chat/completions`, `/v1/messages`,
    /// `/v1/messages/count_tokens`, `/v1/responses`, `/v1/responses/input_tokens`,
    /// and `/v1/responses/compact` directly over an LLM sidecar engine.
    pub router: Router,
    /// Optional ASR transcription backend for `SidecarRole::SidecarAsr` entries
    /// (serves `POST /v1/audio/transcriptions` directly without double-parsing multipart).
    pub asr_backend: Option<Arc<dyn TranscriptionBackend>>,
    /// Optional streaming TTS synthesizer for `SidecarRole::SidecarTts` entries
    /// (wires `/v1/realtime` audio output directly in-process with zero HTTP loopback).
    pub tts_synthesizer: Option<Arc<dyn crate::gateway::Synthesizer>>,
}

impl std::fmt::Debug for SidecarEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SidecarEntry")
            .field("model_id", &self.model_id)
            .field("aliases", &self.aliases)
            .field("role", &self.role)
            .finish()
    }
}

impl SidecarEntry {
    /// Build an in-process sidecar entry from a native engine queue, limits,
    /// and profile. Mounts the sidecar's own `Gateway` (Chat, Messages,
    /// Responses) without outer auth or usage middleware so the primary
    /// server's outer `require_key` and `usage::track` apply exactly once.
    #[allow(clippy::too_many_arguments)]
    pub fn from_native_engine(
        queue: mpsc::Sender<NativeRequest>,
        limits: NativeLimits,
        stats: SharedStats,
        wait: Duration,
        mut profile: ModelProfile,
        aliases: Vec<String>,
        snapshot: Option<std::path::PathBuf>,
        stats_extra: Option<Arc<dyn Fn() -> Value + Send + Sync>>,
    ) -> Self {
        let model_id = profile.id.clone();
        let queue_check = queue.clone();
        let base_health = profile.engine_health.clone();
        let health = HealthWitness(Arc::new(move || {
            base_health
                .as_ref()
                .and_then(HealthWitness::reason)
                .or_else(|| queue_check.is_closed().then(|| "sidecar scheduler stopped".into()))
        }));
        profile.engine_health = Some(health.clone());
        profile.sidecars = None;

        // Accept the sidecar's canonical ID plus all configured aliases on its
        // own ModelMap, with `accept_any = false` so unknown IDs never silently
        // misroute.
        let mut model_map = ModelMap::single(model_id.clone());
        for alias in &aliases {
            if alias != &model_id {
                model_map.aliases.push((alias.clone(), model_id.clone()));
                if !alias.ends_with('*') && !model_map.listed.contains(alias) {
                    model_map.listed.push(alias.clone());
                }
            }
        }
        if profile.gateway.is_none() {
            profile.gateway = Some(Arc::new(GatewayMount {
                models: model_map,
                snapshot,
                search: None,
                transcriber: None,
                synthesizer: None,
                gate: None,
                origins: Default::default(),
            }));
        }

        let record_profile = profile.clone();
        let model_record: Arc<dyn Fn() -> Value + Send + Sync> =
            Arc::new(move || gateway_model_entry(&record_profile, limits));

        let stats_cell = stats.clone();
        let stats_provider: Arc<dyn Fn() -> Value + Send + Sync> = Arc::new(move || {
            let mut out = stats_cell
                .lock()
                .map(|guard| guard.clone())
                .unwrap_or(Value::Null);
            if !out.is_object() {
                out = json!({});
            }
            if let Some(extra) = &stats_extra {
                if let (Some(dst), Value::Object(src)) = (out.as_object_mut(), extra()) {
                    for (k, v) in src {
                        dst.insert(k, v);
                    }
                }
            }
            out
        });

        let sessions = SessionStore::default();
        let router = router_for_model_with_sessions(
            queue,
            limits,
            stats,
            wait,
            ConsoleHub::disabled(),
            profile,
            Some(sessions.clone()),
        );

        Self {
            model_id,
            aliases,
            role: SidecarRole::SidecarLlm,
            health,
            model_record,
            stats: Some(stats_provider),
            sessions,
            router,
            asr_backend: None,
            tts_synthesizer: None,
        }
    }

    /// Build an in-process ASR sidecar entry serving `POST /v1/audio/transcriptions`
    /// under `"role": "sidecar_asr"`. Chat/Messages/Responses POSTs naming this model
    /// are rejected with HTTP 400.
    #[allow(clippy::too_many_arguments)]
    pub fn from_asr_backend(
        model_id: String,
        aliases: Vec<String>,
        pool_tokens: usize,
        max_new_tokens: usize,
        health: HealthWitness,
        stats: Option<Arc<dyn Fn() -> Value + Send + Sync>>,
        backend: Arc<dyn TranscriptionBackend>,
    ) -> Self {
        let record_id = model_id.clone();
        let model_record: Arc<dyn Fn() -> Value + Send + Sync> = Arc::new(move || {
            let owner = record_id
                .split_once('/')
                .map_or("cuteafd", |(owner, _)| owner);
            json!({
                "id": record_id,
                "object": "model",
                "type": "model",
                "display_name": record_id,
                "created": 0,
                "created_at": "1970-01-01T00:00:00Z",
                "owned_by": owner,
                "context_window": pool_tokens,
                "max_context_tokens": pool_tokens,
                "max_input_tokens": pool_tokens,
                "max_output_tokens": max_new_tokens,
                "max_tokens": max_new_tokens,
                "capabilities": {
                    "audio_transcription": true,
                    "streaming_transcription": true,
                    "timestamps": true,
                    "timestamp_granularities": ["segment"],
                    "max_audio_seconds": cuteafd_loader_io::media::audio::ASR_MAX_UPLOAD_SECONDS
                },
                "lifecycle": "active",
                "deprecated_at": null,
                "retires_at": null,
                "line": null
            })
        });
        Self {
            model_id,
            aliases,
            role: SidecarRole::SidecarAsr,
            health,
            model_record,
            stats,
            sessions: SessionStore::default(),
            router: Router::new(),
            asr_backend: Some(backend),
            tts_synthesizer: None,
        }
    }

    /// Build an in-process text-to-speech sidecar entry (`POST /v1/audio/speech`).
    /// Advertised with `"role": "sidecar_tts"` in `/v1/models` and isolated from
    /// primary `/health` and chat/messages/responses endpoints.
    #[allow(clippy::too_many_arguments)]
    pub fn from_tts_engine(
        model_id: String,
        aliases: Vec<String>,
        health: HealthWitness,
        voices: Vec<String>,
        languages: Vec<String>,
        backend: Arc<dyn crate::speech::SpeechBackend>,
        stats: Option<Arc<dyn Fn() -> Value + Send + Sync>>,
    ) -> Self {
        let record_id = model_id.clone();
        let owner = model_id
            .split_once('/')
            .map_or("cuteafd", |(o, _)| o)
            .to_owned();
        let model_record: Arc<dyn Fn() -> Value + Send + Sync> = Arc::new(move || {
            json!({
                "id": record_id,
                "object": "model",
                "type": "model",
                "display_name": record_id,
                "owned_by": owner,
                "context_window": Value::Null,
                "max_output_tokens": Value::Null,
                "capabilities": {
                    "speech": true,
                    "vision": false,
                    "audio": false,
                    "json_schema": false,
                    "strict_tools": false,
                },
                "sample_rate": crate::speech::SPEECH_SAMPLE_RATE,
                "response_formats": ["wav", "pcm", "g711_ulaw", "g711_alaw", "flac", "mp3", "opus", "aac"],
                "response_format_sample_rates": {
                    "wav": 24000, "pcm": 24000, "g711_ulaw": 8000, "g711_alaw": 8000,
                    "flac": 24000, "mp3": 24000, "opus": 48000, "aac": 24000
                },
                "max_input_chars": crate::speech::SPEECH_MAX_INPUT_CHARS,
                "voices": voices,
                "languages": languages,
            })
        });
        let router = crate::speech::router(model_id.clone(), backend, health.clone());
        Self {
            model_id,
            aliases,
            role: SidecarRole::SidecarTts,
            health,
            model_record,
            stats,
            sessions: SessionStore::default(),
            router,
            asr_backend: None,
            tts_synthesizer: None,
        }
    }

    /// Attach an in-process `/v1/realtime` [`crate::gateway::Synthesizer`]
    /// backed by this TTS sidecar engine.
    pub fn with_tts_synthesizer(
        mut self,
        synthesizer: Arc<dyn crate::gateway::Synthesizer>,
    ) -> Self {
        self.tts_synthesizer = Some(synthesizer);
        self
    }

    /// Exact (non-wildcard) aliases advertised alongside the canonical ID.
    pub fn exact_aliases(&self) -> impl Iterator<Item = &str> {
        self.aliases
            .iter()
            .map(String::as_str)
            .filter(|alias| !alias.ends_with('*') && *alias != self.model_id)
    }

    /// Build a normalized `/v1/models` entry for `advertised_id` from this
    /// sidecar's own metadata, tagged with `"role": self.role.as_str()`.
    pub fn normalized_model_entry(&self, advertised_id: &str) -> Value {
        normalize_sidecar_model_entry((self.model_record)(), advertised_id, &self.model_id, self.role)
    }
}

/// Produce the combined OpenAI + Anthropic `/v1/models` JSON entry for a
/// native engine profile & limits (matching `gateway::models_routes`).
fn gateway_model_entry(profile: &ModelProfile, limits: NativeLimits) -> Value {
    let owner = profile.id.split_once('/').map_or("cuteafd", |(owner, _)| owner);
    let context = limits.context();
    let max_output = limits.output();
    let mut entry = json!({
        "id": profile.id,
        "object": "model",
        "type": "model",
        "display_name": profile.id,
        "created": 0,
        "created_at": "1970-01-01T00:00:00Z",
        "owned_by": owner,
        "context_window": context,
        "max_output_tokens": max_output,
        "max_input_tokens": context,
        "max_tokens": max_output,
        "capabilities": null,
        "lifecycle": "active",
        "deprecated_at": null,
        "retires_at": null,
        "line": null
    });
    let extra = model_record_for(profile, limits);
    if let (Some(dst), Value::Object(src)) = (entry.as_object_mut(), extra) {
        for (key, value) in src {
            if key != "id" {
                dst.insert(key, value);
            }
        }
    }
    entry
}

fn normalize_sidecar_model_entry(
    mut value: Value,
    advertised_id: &str,
    canonical_id: &str,
    role: SidecarRole,
) -> Value {
    if !value.is_object() {
        value = json!({});
    }
    let obj = value.as_object_mut().expect("JSON object");
    let owner = obj
        .get("owned_by")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| canonical_id.split_once('/').map_or("cuteafd", |(o, _)| o).to_owned());
    let context = obj
        .get("context_window")
        .or_else(|| obj.get("max_context_tokens"))
        .or_else(|| obj.get("max_input_tokens"))
        .cloned()
        .unwrap_or(Value::Null);
    let max_output = obj
        .get("max_output_tokens")
        .or_else(|| obj.get("max_tokens"))
        .cloned()
        .unwrap_or(Value::Null);
    obj.insert("id".into(), json!(advertised_id));
    obj.entry("object").or_insert_with(|| json!("model"));
    obj.entry("type").or_insert_with(|| json!("model"));
    obj.insert("display_name".into(), json!(advertised_id));
    obj.entry("created").or_insert_with(|| json!(0));
    obj.entry("created_at").or_insert_with(|| json!("1970-01-01T00:00:00Z"));
    obj.insert("owned_by".into(), json!(owner));
    obj.insert("context_window".into(), context.clone());
    obj.entry("max_context_tokens").or_insert_with(|| context.clone());
    obj.insert("max_input_tokens".into(), context);
    obj.insert("max_output_tokens".into(), max_output.clone());
    obj.insert("max_tokens".into(), max_output);
    obj.entry("lifecycle").or_insert_with(|| json!("active"));
    obj.entry("deprecated_at").or_insert(Value::Null);
    obj.entry("retires_at").or_insert(Value::Null);
    obj.entry("line").or_insert(Value::Null);
    obj.insert("role".into(), json!(role.as_str()));
    value
}

/// Validated registry of in-process sidecars mounted in front of primary routes.
#[derive(Debug)]
pub struct SidecarRouter {
    entries: Vec<SidecarEntry>,
}

impl SidecarRouter {
    pub fn new(entries: Vec<SidecarEntry>) -> Result<Self> {
        let mut seen_ids = HashSet::new();
        let mut seen_patterns: BTreeMap<String, String> = BTreeMap::new();
        for entry in &entries {
            validate_model_token(&entry.model_id, "sidecar model_id", false)?;
            ensure!(
                seen_ids.insert(entry.model_id.clone()),
                "duplicate sidecar model_id {:?}",
                entry.model_id
            );
            if let Some(other) = seen_patterns.insert(entry.model_id.clone(), entry.model_id.clone()) {
                bail!(
                    "sidecar model_id {:?} collides with alias for {:?}",
                    entry.model_id,
                    other
                );
            }
            for alias in &entry.aliases {
                validate_model_token(alias, "sidecar alias", true)?;
                if alias == &entry.model_id {
                    continue;
                }
                if let Some(other) = seen_patterns.get(alias) {
                    ensure!(
                        other == &entry.model_id,
                        "ambiguous sidecar alias {:?} mapped to both {:?} and {:?}",
                        alias,
                        other,
                        entry.model_id
                    );
                } else {
                    seen_patterns.insert(alias.clone(), entry.model_id.clone());
                }
            }
        }
        Ok(Self { entries })
    }

    /// Fail closed if any configured sidecar canonical ID or alias pattern
    /// would shadow the primary model's own served ID.
    pub fn validate_primary_id(&self, primary_id: &str) -> Result<()> {
        if let Some(hit) = self.resolve(primary_id) {
            bail!(
                "sidecar {:?} (aliases {:?}) collides with primary served model {:?}",
                hit.model_id,
                hit.aliases,
                primary_id
            );
        }
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[SidecarEntry] {
        &self.entries
    }

    pub fn has_asr(&self) -> bool {
        self.entries.iter().any(|e| e.role == SidecarRole::SidecarAsr)
    }

    pub fn has_tts(&self) -> bool {
        self.entries.iter().any(|e| e.role == SidecarRole::SidecarTts)
    }

    /// Return the in-process `/v1/realtime` synthesizer attached to a registered
    /// TTS sidecar, if any.
    pub fn tts_synthesizer(&self) -> Option<Arc<dyn crate::gateway::Synthesizer>> {
        self.entries
            .iter()
            .filter(|e| e.role == SidecarRole::SidecarTts)
            .find_map(|e| e.tts_synthesizer.clone())
    }

    /// Build an in-process `/v1/realtime` [`Transcriber`] backed directly by the
    /// registered [`SidecarRole::SidecarAsr`] engine (zero HTTP loopback hop).
    /// Returns `None` when no ASR sidecar is registered.
    pub fn realtime_transcriber(
        self: &Arc<Self>,
        gate: Option<TurnGate>,
        accept_any_model: bool,
    ) -> Option<Arc<dyn Transcriber>> {
        if !self.has_asr() {
            return None;
        }
        Some(Arc::new(SidecarTranscriber::new(
            Arc::clone(self),
            gate,
            accept_any_model,
        )))
    }

    /// Return the shared Responses [`SessionStore`] when all LLM sidecars share one
    /// (always true for a single LLM sidecar alongside any ASR/TTS sidecars), allowing
    /// the primary gateway to bind the exact same store so Responses IDs resolve
    /// seamlessly across gateways.
    pub fn shared_sessions(&self) -> Option<SessionStore> {
        let mut llm_entries = self
            .entries
            .iter()
            .filter(|e| e.role == SidecarRole::SidecarLlm);
        let first = llm_entries.next()?;
        if llm_entries.all(|e| e.sessions.ptr_eq(&first.sessions)) {
            Some(first.sessions.clone())
        } else {
            None
        }
    }

    /// Locate the sidecar whose Responses `SessionStore` holds `response_id`
    /// (fallback when multiple sidecars use distinct stores).
    pub fn entry_owning_response(&self, response_id: &str) -> Option<&SidecarEntry> {
        self.entries
            .iter()
            .find(|entry| entry.sessions.response(response_id).is_some())
    }

    /// Resolve a requested model name against configured sidecars:
    /// 1. Exact canonical `model_id` match
    /// 2. Exact non-wildcard alias match
    /// 3. Longest prefix wildcard (`prefix*`) match
    pub fn resolve(&self, requested: &str) -> Option<&SidecarEntry> {
        if requested.is_empty() {
            return None;
        }
        if let Some(entry) = self.entries.iter().find(|e| e.model_id == requested) {
            return Some(entry);
        }
        if let Some(entry) = self.entries.iter().find(|e| {
            e.aliases
                .iter()
                .any(|alias| !alias.ends_with('*') && alias == requested)
        }) {
            return Some(entry);
        }
        let mut best: Option<(usize, &SidecarEntry)> = None;
        for entry in &self.entries {
            for alias in &entry.aliases {
                if let Some(prefix) = alias.strip_suffix('*') {
                    if requested.starts_with(prefix)
                        && best.is_none_or(|(len, _)| prefix.len() > len)
                    {
                        best = Some((prefix.len(), entry));
                    }
                }
            }
        }
        best.map(|(_, entry)| entry)
    }

    /// Structured per-sidecar status & telemetry snapshot for `/v1/stats`.
    pub fn stats_snapshot(&self) -> Value {
        let mut map = serde_json::Map::new();
        for entry in &self.entries {
            let reason = entry.health.reason();
            let mut item = json!({
                "model_id": entry.model_id,
                "aliases": entry.aliases,
                "role": entry.role.as_str(),
                "healthy": reason.is_none(),
                "reason": reason,
            });
            if let Some(provider) = &entry.stats {
                let extra = provider();
                if let (Some(dst), Value::Object(src)) = (item.as_object_mut(), extra) {
                    for (k, v) in src {
                        dst.entry(k).or_insert(v);
                    }
                }
            }
            let key = entry
                .exact_aliases()
                .next()
                .unwrap_or(&entry.model_id)
                .to_owned();
            map.insert(key, item);
        }
        Value::Object(map)
    }
}

fn validate_model_token(token: &str, kind: &str, allow_trailing_star: bool) -> Result<()> {
    ensure!(!token.is_empty(), "{kind} must not be empty");
    ensure!(
        !token.chars().any(char::is_whitespace),
        "{kind} {token:?} must not contain whitespace"
    );
    if allow_trailing_star {
        if let Some(prefix) = token.strip_suffix('*') {
            ensure!(
                !prefix.is_empty(),
                "{kind} '*' wildcard is too broad and would hijack the primary model"
            );
            ensure!(
                !prefix.contains('*'),
                "{kind} {token:?} may only use '*' as a trailing suffix"
            );
        } else {
            ensure!(
                !token.contains('*'),
                "{kind} {token:?} may only use '*' as a trailing suffix"
            );
        }
    } else {
        ensure!(
            !token.contains('*'),
            "{kind} {token:?} must not contain '*'"
        );
    }
    Ok(())
}

/// Default wall-clock cap for a single `/v1/realtime` in-process ASR utterance.
pub const DEFAULT_REALTIME_TRANSCRIPTION_TIMEOUT: Duration = Duration::from_secs(120);

/// In-process `/v1/realtime` [`Transcriber`] backed directly by a registered
/// [`SidecarRole::SidecarAsr`] entry on [`SidecarRouter`] (zero HTTP loopback).
#[derive(Clone)]
pub struct SidecarTranscriber {
    router: Arc<SidecarRouter>,
    gate: Option<TurnGate>,
    accept_any_model: bool,
    timeout: Duration,
}

impl SidecarTranscriber {
    pub fn new(
        router: Arc<SidecarRouter>,
        gate: Option<TurnGate>,
        accept_any_model: bool,
    ) -> Self {
        Self {
            router,
            gate,
            accept_any_model,
            timeout: DEFAULT_REALTIME_TRANSCRIPTION_TIMEOUT,
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    fn resolve_asr_entry(&self, requested: Option<&str>) -> Result<&SidecarEntry, GatewayError> {
        let default_asr = || {
            self.router
                .entries()
                .iter()
                .find(|entry| entry.role == SidecarRole::SidecarAsr)
        };
        let requested = requested.map(str::trim).filter(|m| !m.is_empty());
        match requested {
            None => default_asr().ok_or_else(|| {
                GatewayError::new(ErrorKind::Overloaded, "no ASR sidecar configured")
                    .with_code("sidecar_unavailable")
            }),
            Some(name) => {
                if let Some(entry) = self.router.resolve(name) {
                    if entry.role != SidecarRole::SidecarAsr {
                        return Err(GatewayError::invalid(format!(
                            "model '{}' has role '{}' and does not support audio transcription",
                            entry.model_id,
                            entry.role.as_str()
                        ))
                        .with_param("input_audio_transcription.model"));
                    }
                    return Ok(entry);
                }
                if self.accept_any_model {
                    if let Some(entry) = default_asr() {
                        tracing::debug!(
                            requested_model = name,
                            served_asr_model = %entry.model_id,
                            "mapping realtime transcription model to in-process ASR sidecar"
                        );
                        return Ok(entry);
                    }
                }
                Err(GatewayError::invalid(format!(
                    "unknown ASR transcription model '{name}'; check GET /v1/models for sidecar_asr models"
                ))
                .with_param("input_audio_transcription.model"))
            }
        }
    }
}

async fn wait_realtime_cancel(rx: &mut tokio::sync::watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
    std::future::pending::<()>().await;
}

fn record_realtime_asr_usage_error(
    usage: Option<UsageHandle>,
    model_requested: Option<String>,
    model_served: Option<String>,
    err: &GatewayError,
) {
    if let Some(usage) = usage {
        usage.details(Details {
            model_requested,
            model_served,
            stream: false,
            n_audio: Some(1),
            ..Default::default()
        });
        if err.kind == ErrorKind::Overloaded {
            usage.engine_error(err.code.as_deref().unwrap_or("sidecar_unavailable"));
        }
        usage.finished(err.status());
    }
}

fn record_realtime_asr_usage_cancelled(
    usage: Option<UsageHandle>,
    model_requested: Option<String>,
    model_served: Option<String>,
) {
    if let Some(usage) = usage {
        usage.details(Details {
            model_requested,
            model_served,
            stream: false,
            n_audio: Some(1),
            ..Default::default()
        });
        usage.stop("cancelled");
    }
}

impl Transcriber for SidecarTranscriber {
    fn transcribe_stream(
        &self,
        req: RealtimeTranscriptionRequest,
    ) -> futures::future::BoxFuture<'static, Result<TranscriptStream, GatewayError>> {
        let this = self.clone();
        Box::pin(async move {
            let mut cancel = req.cancel;
            let mut usage = req.usage;
            let requested_model = req
                .model
                .as_deref()
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(str::to_owned);
            if *cancel.borrow() {
                record_realtime_asr_usage_cancelled(usage.take(), requested_model, None);
                return Ok(Box::pin(futures::stream::empty()) as TranscriptStream);
            }
            let entry = match this.resolve_asr_entry(requested_model.as_deref()) {
                Ok(entry) => entry,
                Err(err) => {
                    record_realtime_asr_usage_error(usage.take(), requested_model, None, &err);
                    return Err(err);
                }
            };
            let served_model = entry.model_id.clone();
            let model_requested_eff = requested_model.unwrap_or_else(|| served_model.clone());
            if let Some(retry) = this.gate.as_ref().and_then(|gate| gate()) {
                let err = GatewayError::new(
                    ErrorKind::Overloaded,
                    format!("a benchmark is running on this server; retry in about {retry} s"),
                )
                .with_code("benchmark_active");
                record_realtime_asr_usage_error(
                    usage.take(),
                    Some(model_requested_eff),
                    Some(served_model),
                    &err,
                );
                return Err(err);
            }
            if let Some(reason) = entry.health.reason() {
                let err = GatewayError::new(
                    ErrorKind::Overloaded,
                    format!("sidecar model '{}' is unavailable: {reason}", entry.model_id),
                )
                .with_code("sidecar_unavailable");
                record_realtime_asr_usage_error(
                    usage.take(),
                    Some(model_requested_eff),
                    Some(served_model),
                    &err,
                );
                return Err(err);
            }
            let Some(backend) = entry.asr_backend.clone() else {
                let err = GatewayError::new(
                    ErrorKind::Overloaded,
                    format!(
                        "sidecar model '{}' ASR backend not initialized",
                        entry.model_id
                    ),
                )
                .with_code("sidecar_unavailable");
                record_realtime_asr_usage_error(
                    usage.take(),
                    Some(model_requested_eff),
                    Some(served_model),
                    &err,
                );
                return Err(err);
            };
            let prompt = match req.prompt {
                Some(p) if !p.is_empty() => {
                    if p.len() > MAX_PROMPT_BYTES {
                        let err = GatewayError::invalid(format!(
                            "prompt field exceeds {MAX_PROMPT_BYTES} byte limit"
                        ))
                        .with_param("input_audio_transcription.prompt");
                        record_realtime_asr_usage_error(
                            usage.take(),
                            Some(model_requested_eff),
                            Some(served_model),
                            &err,
                        );
                        return Err(err);
                    }
                    Some(p)
                }
                _ => None,
            };
            let language = req.language.and_then(|lang| {
                let trimmed = lang.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            });
            // Empty or sub-minimum (< 10 ms) realtime clips (for example a muted client
            // hitting `idle_timeout_ms` via `drain_idle`) complete cleanly with an empty
            // transcript rather than failing the realtime turn repeatedly.
            match audio_transcriptions::realtime_audio_is_below_min_duration(&req.audio, &req.format) {
                Ok(true) => {
                    if let Some(usage) = usage.take() {
                        usage.details(Details {
                            model_requested: Some(model_requested_eff),
                            model_served: Some(served_model),
                            stream: false,
                            n_audio: Some(1),
                            stop_reason: Some("stop".into()),
                            ..Default::default()
                        });
                        usage.tokens(0, 0, 0, 0);
                        usage.finished(200);
                    }
                    let stream = futures::stream::once(async move {
                        Ok(TranscriptEvent::Completed {
                            text: String::new(),
                            language,
                            truncated: false,
                        })
                    });
                    return Ok(Box::pin(stream) as TranscriptStream);
                }
                Ok(false) => {}
                Err(err) => {
                    record_realtime_asr_usage_error(
                        usage.take(),
                        Some(model_requested_eff),
                        Some(served_model),
                        &err,
                    );
                    return Err(err);
                }
            }
            let wav_bytes = match audio_transcriptions::realtime_audio_to_wav(&req.audio, &req.format) {
                Ok(wav) => wav,
                Err(err) => {
                    record_realtime_asr_usage_error(
                        usage.take(),
                        Some(model_requested_eff),
                        Some(served_model),
                        &err,
                    );
                    return Err(err);
                }
            };
            let asr_req = audio_transcriptions::TranscriptionRequest {
                audio_bytes: wav_bytes,
                format: cuteafd_loader_io::media::audio::AudioFormat::Wav,
                filename: Some(format!("{}.wav", req.item_id)),
                model: served_model.clone(),
                language,
                prompt,
                temperature: 0.0,
                stream: Default::default(),
                response_format: TranscriptionResponseFormat::Json,
            };
            let health = entry.health.clone();
            let timeout = this.timeout;
            let stream = async_stream::try_stream! {
                if *cancel.borrow() {
                    record_realtime_asr_usage_cancelled(
                        usage.take(),
                        Some(model_requested_eff),
                        Some(served_model),
                    );
                    return;
                }
                let outcome = {
                    let fut = backend.transcribe(asr_req);
                    tokio::pin!(fut);
                    let sleep = tokio::time::sleep(timeout);
                    tokio::pin!(sleep);
                    tokio::select! {
                        biased;
                        _ = wait_realtime_cancel(&mut cancel) => {
                            record_realtime_asr_usage_cancelled(
                                usage.take(),
                                Some(model_requested_eff),
                                Some(served_model),
                            );
                            return;
                        }
                        _ = &mut sleep => {
                            Err(GatewayError::new(
                                ErrorKind::Overloaded,
                                format!(
                                    "in-process ASR transcription timed out after {:.1}s",
                                    timeout.as_secs_f64()
                                ),
                            )
                            .with_code("transcription_timeout"))
                        }
                        res = &mut fut => res,
                    }
                };
                match outcome {
                    Ok(out) => {
                        if *cancel.borrow() {
                            record_realtime_asr_usage_cancelled(
                                usage.take(),
                                Some(model_requested_eff),
                                Some(served_model),
                            );
                            return;
                        }
                        if let Some(usage) = usage.take() {
                            usage.details(Details {
                                model_requested: Some(model_requested_eff),
                                model_served: Some(served_model),
                                stream: false,
                                n_audio: Some(1),
                                stop_reason: Some(out.finish_reason.clone()),
                                ..Default::default()
                            });
                            usage.tokens(out.prompt_tokens, 0, out.output_tokens, 0);
                            usage.finished(200);
                        }
                        yield TranscriptEvent::Completed {
                            text: out.text,
                            language: out.language,
                            truncated: out.truncated,
                        };
                    }
                    Err(mut err) => {
                        if err.kind == ErrorKind::Overloaded
                            && err.code.is_none()
                            && health.reason().is_some()
                        {
                            err.code = Some("sidecar_unavailable".into());
                        }
                        record_realtime_asr_usage_error(
                            usage.take(),
                            Some(model_requested_eff),
                            Some(served_model),
                            &err,
                        );
                        Err(err)?;
                    }
                }
            };
            Ok(Box::pin(stream) as TranscriptStream)
        })
    }
}

/// State attached to the pre-endpoint sidecar middleware layer.
#[derive(Clone)]
pub(crate) struct SidecarMiddlewareState {
    router: Arc<SidecarRouter>,
    max_body_bytes: usize,
    primary_models: Arc<dyn Fn() -> Vec<Value> + Send + Sync>,
    gate: Option<TurnGate>,
    asr_upload_sem: Arc<tokio::sync::Semaphore>,
}

impl SidecarMiddlewareState {
    pub(crate) fn new(
        router: Arc<SidecarRouter>,
        max_body_bytes: usize,
        primary_models: Arc<dyn Fn() -> Vec<Value> + Send + Sync>,
        gate: Option<TurnGate>,
    ) -> Self {
        Self {
            router,
            max_body_bytes,
            primary_models,
            gate,
            asr_upload_sem: Arc::new(tokio::sync::Semaphore::new(MAX_INFLIGHT_ASR_REQUESTS)),
        }
    }
}

#[derive(Deserialize)]
struct ModelPeek<'a> {
    #[serde(borrow, default)]
    model: Option<Cow<'a, str>>,
    #[serde(default)]
    stream: Option<bool>,
}

fn is_model_post_route(path: &str) -> bool {
    matches!(
        path,
        "/v1/chat/completions"
            | "/v1/messages"
            | "/v1/messages/count_tokens"
            | "/v1/responses"
            | "/v1/responses/input_tokens"
            | "/v1/responses/compact"
    )
}

fn is_generation_post_route(path: &str) -> bool {
    matches!(
        path,
        "/v1/chat/completions" | "/v1/messages" | "/v1/responses" | "/v1/responses/compact"
    )
}

/// Extract `:id` for ID-based OpenAI Responses endpoints (`GET/DELETE /v1/responses/:id`,
/// `POST /v1/responses/:id/cancel`, `GET /v1/responses/:id/input_items`).
fn responses_id_route<'a>(method: &Method, path: &'a str) -> Option<&'a str> {
    let rest = path.strip_prefix("/v1/responses/")?;
    if rest.is_empty() {
        return None;
    }
    if *method == Method::POST {
        let id = rest.strip_suffix("/cancel")?;
        return (!id.is_empty() && !id.contains('/')).then_some(id);
    }
    if *method == Method::GET {
        if let Some(id) = rest.strip_suffix("/input_items") {
            return (!id.is_empty() && !id.contains('/')).then_some(id);
        }
        return (!rest.contains('/') && rest != "compact" && rest != "input_tokens").then_some(rest);
    }
    if *method == Method::DELETE {
        return (!rest.contains('/') && rest != "compact" && rest != "input_tokens").then_some(rest);
    }
    None
}

fn is_anthropic_endpoint(path: &str, headers: &HeaderMap) -> bool {
    path.starts_with("/v1/messages")
        || (path.starts_with("/v1/models")
            && (headers.contains_key("anthropic-version") || headers.contains_key("x-api-key")))
}

/// Fail-closed HTTP `503 Service Unavailable` formatted for OpenAI or Anthropic
/// clients (always status 503 — never 529 and never falling through to primary).
pub fn sidecar_unavailable_response(
    path: &str,
    headers: &HeaderMap,
    requested_model: &str,
    reason: &str,
) -> Response {
    let message = format!("sidecar model '{requested_model}' is unavailable: {reason}");
    if is_anthropic_endpoint(path, headers) {
        let request_id = format!("req_{}", uuid::Uuid::new_v4().simple());
        let body = json!({
            "type": "error",
            "error": {
                "type": "overloaded_error",
                "message": message,
            },
            "request_id": request_id,
        });
        let mut response = (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response();
        response
            .headers_mut()
            .insert("request-id", request_id.parse().unwrap());
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
        response
    } else {
        let body = json!({
            "error": {
                "message": message,
                "type": "server_error",
                "param": "model",
                "code": "sidecar_unavailable",
            }
        });
        let mut response = (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response();
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
        response
    }
}

fn protocol_error_response(path: &str, headers: &HeaderMap, error: GatewayError) -> Response {
    if is_anthropic_endpoint(path, headers) {
        error.anthropic_response()
    } else {
        error.openai_response()
    }
}

fn ensure_request_id(mut response: Response) -> Response {
    if !response.headers().contains_key("request-id") {
        let id = format!("req_{}", uuid::Uuid::new_v4().simple());
        response
            .headers_mut()
            .insert("request-id", id.parse().unwrap());
    }
    response
}

/// Pre-endpoint middleware installed ahead of `health::require_ready` and all
/// `/v1/*` handlers whenever one or more sidecars are registered.
pub(crate) async fn route_middleware(
    State(state): State<SidecarMiddlewareState>,
    request: Request,
    next: Next,
) -> Response {
    if state.router.is_empty() {
        return next.run(request).await;
    }
    let method = request.method().clone();
    let path = request.uri().path().to_owned();

    if method == Method::GET && path == "/v1/models" {
        return handle_models_list(&state, request).await;
    }
    if method == Method::GET && path.starts_with("/v1/models/") {
        let raw_id = &path["/v1/models/".len()..];
        if !raw_id.is_empty() {
            return handle_model_one(&state.router, raw_id, request, next).await;
        }
    }
    if method == Method::POST && path == "/v1/audio/transcriptions" {
        return handle_audio_transcriptions_post(&state, request).await;
    }
    if method == Method::POST && path == "/v1/audio/speech" && state.router.has_tts() {
        return handle_audio_speech_post(&state, request).await;
    }
    if method == Method::POST && is_model_post_route(&path) {
        return handle_model_post(&state, &path, request, next).await;
    }
    if let Some(response_id) = responses_id_route(&method, &path) {
        if state.router.shared_sessions().is_none() {
            if let Some(entry) = state.router.entry_owning_response(response_id) {
                return entry
                    .router
                    .clone()
                    .oneshot(request)
                    .await
                    .expect("infallible sidecar router");
            }
        }
    }

    next.run(request).await
}

async fn read_body_with_limit(body: Body, limit: usize) -> Result<bytes::Bytes, BytesRejection> {
    // Reuse Axum's exact `Bytes::from_request` + `DefaultBodyLimit` path so
    // `LengthLimitError` maps strictly to `StatusCode::PAYLOAD_TOO_LARGE`
    // while non-limit stream/transport read failures map to `BAD_REQUEST`.
    let req = Request::new(body);
    let svc = DefaultBodyLimit::max(limit).layer(tower::service_fn(|req: Request| async move {
        Ok::<_, std::convert::Infallible>(bytes::Bytes::from_request(req, &()).await)
    }));
    svc.oneshot(req).await.expect("infallible body reader")
}

async fn handle_model_post(
    state: &SidecarMiddlewareState,
    path: &str,
    request: Request,
    next: Next,
) -> Response {
    let (parts, body) = request.into_parts();
    let bytes = match read_body_with_limit(body, state.max_body_bytes).await {
        Ok(bytes) => bytes,
        Err(err) if err.status() == StatusCode::PAYLOAD_TOO_LARGE => {
            return protocol_error_response(
                path,
                &parts.headers,
                GatewayError::new(
                    ErrorKind::RequestTooLarge,
                    format!("request body exceeds {} byte limit", state.max_body_bytes),
                ),
            );
        }
        Err(err) => {
            let response = protocol_error_response(
                path,
                &parts.headers,
                GatewayError::invalid(format!("failed to read request body: {}", err.body_text())),
            );
            return if is_anthropic_endpoint(path, &parts.headers) {
                ensure_request_id(response)
            } else {
                response
            };
        }
    };
    let peek = serde_json::from_slice::<ModelPeek<'_>>(&bytes).ok();
    let requested = peek.as_ref().and_then(|p| p.model.as_deref());
    let stream = peek.as_ref().and_then(|p| p.stream).unwrap_or(false);

    if let Some(requested_model) = requested {
        if let Some(entry) = state.router.resolve(requested_model) {
            if entry.role == SidecarRole::SidecarAsr {
                let err = GatewayError::invalid(format!(
                    "model '{}' is an audio transcription model (sidecar_asr); use POST /v1/audio/transcriptions",
                    entry.model_id
                ));
                let response = protocol_error_response(path, &parts.headers, err);
                return if is_anthropic_endpoint(path, &parts.headers) {
                    ensure_request_id(response)
                } else {
                    response
                };
            }
            if entry.role == SidecarRole::SidecarTts {
                if let Some(usage) = parts.extensions.get::<UsageHandle>() {
                    usage.details(Details {
                        model_requested: Some(requested_model.to_owned()),
                        model_served: Some(entry.model_id.clone()),
                        stream,
                        ..Default::default()
                    });
                }
                let err = GatewayError::invalid(format!(
                    "model '{requested_model}' is a text-to-speech sidecar model and only supports POST /v1/audio/speech"
                ));
                let response = protocol_error_response(path, &parts.headers, err);
                return if is_anthropic_endpoint(path, &parts.headers) {
                    ensure_request_id(response)
                } else {
                    response
                };
            }
            if is_generation_post_route(path)
                && parts.extensions.get::<InternalBenchAuthorized>().is_none()
            {
                if let Some(retry) = state.gate.as_ref().and_then(|gate| gate()) {
                    if let Some(usage) = parts.extensions.get::<UsageHandle>() {
                        usage.details(Details {
                            model_requested: Some(requested_model.to_owned()),
                            model_served: Some(entry.model_id.clone()),
                            stream,
                            ..Default::default()
                        });
                        usage.engine_error("benchmark_active");
                    }
                    let err = GatewayError::new(
                        ErrorKind::Overloaded,
                        format!("a benchmark is running on this server; retry in about {retry} s"),
                    );
                    let response = protocol_error_response(path, &parts.headers, err);
                    return if is_anthropic_endpoint(path, &parts.headers) {
                        ensure_request_id(response)
                    } else {
                        response
                    };
                }
            }
            if let Some(reason) = entry.health.reason() {
                if let Some(usage) = parts.extensions.get::<UsageHandle>() {
                    usage.details(Details {
                        model_requested: Some(requested_model.to_owned()),
                        model_served: Some(entry.model_id.clone()),
                        stream,
                        ..Default::default()
                    });
                    usage.engine_error("sidecar_unavailable");
                }
                return sidecar_unavailable_response(path, &parts.headers, requested_model, &reason);
            }
            let headers_snapshot = parts.headers.clone();
            let requested_owned = requested_model.to_owned();
            let req = Request::from_parts(parts, Body::from(bytes));
            let mut response = entry
                .router
                .clone()
                .oneshot(req)
                .await
                .expect("infallible sidecar router");
            // If the sidecar faulted concurrently during dispatch, ensure
            // every protocol (including Anthropic /v1/messages) sees HTTP 503.
            if (response.status() == StatusCode::SERVICE_UNAVAILABLE
                || response.status().as_u16() == 529)
                && entry.health.reason().is_some()
            {
                let reason = entry
                    .health
                    .reason()
                    .unwrap_or_else(|| "sidecar unavailable".into());
                return sidecar_unavailable_response(path, &headers_snapshot, &requested_owned, &reason);
            }
            // Fail-closed HTTP 503 + Retry-After: 1 on elastic sidecar cold-wake
            // stage timeout or KV-pressure preemption (never falling through to primary).
            // Elastic wake/preemption failures emit `NativeFailure::ElasticUnavailable`,
            // which already produces HTTP 503 + Retry-After: 1 + Anthropic error JSON on
            // `/v1/messages`, leaving ordinary non-elastic 529 overload responses untouched.
            if response.status() == StatusCode::SERVICE_UNAVAILABLE
                && !response.headers().contains_key(header::RETRY_AFTER)
            {
                response
                    .headers_mut()
                    .insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
            }
            return response;
        }
    }

    next.run(Request::from_parts(parts, Body::from(bytes))).await
}

async fn handle_audio_transcriptions_post(
    state: &SidecarMiddlewareState,
    request: Request,
) -> Response {
    // Bound concurrent ASR multipart buffering + execution before reading the body so
    // excess uploads fail fast with HTTP 503 + Retry-After: 1 instead of growing host RAM.
    let Ok(_asr_permit) = state.asr_upload_sem.clone().try_acquire_owned() else {
        if let Some(usage) = request.extensions().get::<UsageHandle>() {
            usage.engine_error("asr_queue_full");
        }
        let mut err = GatewayError::new(
            ErrorKind::Overloaded,
            "ASR transcription queue is full; retry shortly",
        );
        err.retry_after = Some(header::HeaderValue::from_static("1"));
        return err.openai_response();
    };
    let (parts, body) = request.into_parts();
    let max_bytes = MAX_MULTIPART_BODY_BYTES;
    let bytes = match to_bytes(body, max_bytes).await {
        Ok(bytes) => bytes,
        Err(_) => {
            return GatewayError::new(
                ErrorKind::RequestTooLarge,
                format!("transcription request body exceeds {} byte limit", max_bytes),
            )
            .openai_response();
        }
    };
    let req = match audio_transcriptions::parse_transcription_request(&parts.headers, &bytes) {
        Ok(req) => req,
        Err(err) => return err.openai_response(),
    };
    // Release raw multipart upload buffer immediately; `req` owns the extracted audio bytes.
    drop(bytes);
    let usage = parts.extensions.get::<UsageHandle>().cloned();
    let Some(entry) = state.router.resolve(&req.model) else {
        return GatewayError::invalid(format!(
            "unknown ASR transcription model '{}'; check GET /v1/models for sidecar_asr models",
            req.model
        ))
        .openai_response();
    };
    if entry.role != SidecarRole::SidecarAsr {
        return GatewayError::invalid(format!(
            "model '{}' has role '{}' and does not support POST /v1/audio/transcriptions",
            entry.model_id,
            entry.role.as_str()
        ))
        .openai_response();
    }
    let stream = matches!(req.stream, audio_transcriptions::TranscriptionStream::Requested);
    if let Some(retry) = state.gate.as_ref().and_then(|gate| gate()) {
        if let Some(u) = &usage {
            u.details(Details {
                model_requested: Some(req.model.clone()),
                model_served: Some(entry.model_id.clone()),
                stream,
                n_audio: Some(1),
                ..Default::default()
            });
            u.engine_error("benchmark_active");
        }
        return GatewayError::new(
            ErrorKind::Overloaded,
            format!("a benchmark is running on this server; retry in about {retry} s"),
        )
        .openai_response();
    }
    if let Some(reason) = entry.health.reason() {
        if let Some(u) = &usage {
            u.details(Details {
                model_requested: Some(req.model.clone()),
                model_served: Some(entry.model_id.clone()),
                stream,
                n_audio: Some(1),
                ..Default::default()
            });
            u.engine_error("sidecar_unavailable");
        }
        return sidecar_unavailable_response(
            "/v1/audio/transcriptions",
            &parts.headers,
            &req.model,
            &reason,
        );
    }
    let Some(backend) = entry.asr_backend.clone() else {
        return sidecar_unavailable_response(
            "/v1/audio/transcriptions",
            &parts.headers,
            &req.model,
            "ASR backend not initialized",
        );
    };
    if stream {
        return audio_transcriptions::stream_transcription(
            entry.model_id.clone(), backend, req, usage, _asr_permit,
        );
    }
    let response = audio_transcriptions::execute_transcription(
        &entry.model_id,
        backend,
        req,
        usage,
    )
    .await;
    if response.status() == StatusCode::SERVICE_UNAVAILABLE && entry.health.reason().is_some() {
        let reason = entry
            .health
            .reason()
            .unwrap_or_else(|| "sidecar unavailable".into());
        return sidecar_unavailable_response(
            "/v1/audio/transcriptions",
            &parts.headers,
            &entry.model_id,
            &reason,
        );
    }
    response
}

async fn handle_audio_speech_post(state: &SidecarMiddlewareState, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let speech_body_limit = state.max_body_bytes.min(crate::speech::SPEECH_MAX_BODY_BYTES);
    let bytes = match read_body_with_limit(body, speech_body_limit).await {
        Ok(bytes) => bytes,
        Err(err) if err.status() == StatusCode::PAYLOAD_TOO_LARGE => {
            return protocol_error_response(
                "/v1/audio/speech",
                &parts.headers,
                GatewayError::new(
                    ErrorKind::RequestTooLarge,
                    format!("request body exceeds {speech_body_limit} byte limit"),
                ),
            );
        }
        Err(err) => {
            return crate::speech::speech_invalid_request(
                None,
                format!(
                    "failed to read request body for /v1/audio/speech: {}",
                    err.body_text()
                ),
            );
        }
    };
    let peek = match serde_json::from_slice::<ModelPeek<'_>>(&bytes) {
        Ok(peek) => peek,
        Err(err) => {
            return crate::speech::speech_invalid_request(
                None,
                format!("invalid JSON body for /v1/audio/speech: {err}"),
            );
        }
    };
    let Some(requested_model) = peek.model.as_deref().filter(|m| !m.trim().is_empty()) else {
        return crate::speech::speech_invalid_request(
            Some("model"),
            "missing required field 'model' for /v1/audio/speech",
        );
    };
    let Some(entry) = state.router.resolve(requested_model) else {
        return crate::speech::speech_invalid_request(
            Some("model"),
            format!("model '{requested_model}' is not a configured text-to-speech sidecar model"),
        );
    };
    if entry.role != SidecarRole::SidecarTts {
        return crate::speech::speech_invalid_request(
            Some("model"),
            format!(
                "model '{requested_model}' is a '{}' model and does not support POST /v1/audio/speech",
                entry.role.as_str()
            ),
        );
    }
    if let Some(retry) = state.gate.as_ref().and_then(|gate| gate()) {
        if let Some(usage) = parts.extensions.get::<UsageHandle>() {
            usage.details(Details {
                model_requested: Some(requested_model.to_owned()),
                model_served: Some(entry.model_id.clone()),
                ..Default::default()
            });
            usage.engine_error("benchmark_active");
        }
        let err = GatewayError::new(
            ErrorKind::Overloaded,
            format!("a benchmark is running on this server; retry in about {retry} s"),
        );
        return err.openai_response();
    }
    if let Some(reason) = entry.health.reason() {
        if let Some(usage) = parts.extensions.get::<UsageHandle>() {
            usage.details(Details {
                model_requested: Some(requested_model.to_owned()),
                model_served: Some(entry.model_id.clone()),
                ..Default::default()
            });
            usage.engine_error("sidecar_unavailable");
        }
        return sidecar_unavailable_response(
            "/v1/audio/speech",
            &parts.headers,
            requested_model,
            &reason,
        );
    }
    let req = Request::from_parts(parts, Body::from(bytes));
    entry
        .router
        .clone()
        .oneshot(req)
        .await
        .expect("infallible sidecar tts router")
}

#[derive(Default)]
struct ModelsPage {
    limit: Option<usize>,
    before_id: Option<String>,
    after_id: Option<String>,
}

fn parse_models_page(query: Option<&str>) -> Result<ModelsPage, ()> {
    let mut page = ModelsPage::default();
    let Some(query) = query else { return Ok(page) };
    if query.is_empty() {
        return Ok(page);
    }
    for (key, value) in url::form_urlencoded::parse(query.as_bytes()) {
        match key.as_ref() {
            "limit" => {
                page.limit = Some(value.parse::<usize>().map_err(|_| ())?);
            }
            "before_id" => {
                page.before_id = Some(value.into_owned());
            }
            "after_id" => {
                page.after_id = Some(value.into_owned());
            }
            _ => {}
        }
    }
    Ok(page)
}

async fn handle_models_list(state: &SidecarMiddlewareState, request: Request) -> Response {
    let sidecars = &state.router;
    let headers = request.headers().clone();
    let page = match parse_models_page(request.uri().query()) {
        Ok(page) => page,
        Err(()) => {
            return ensure_request_id(protocol_error_response(
                "/v1/models",
                &headers,
                GatewayError::invalid("invalid model pagination parameters"),
            ));
        }
    };
    let anthropic = headers.contains_key("anthropic-version");
    let limit = page.limit.unwrap_or(if anthropic { 20 } else { 1000 });
    if !(1..=1000).contains(&limit) || (page.before_id.is_some() && page.after_id.is_some()) {
        return ensure_request_id(protocol_error_response(
            "/v1/models",
            &headers,
            GatewayError::invalid("limit must be 1..1000; use before_id or after_id, not both"),
        ));
    }

    // Read primary's complete unpaginated model registry directly (no 1,000-entry
    // HTTP page cap) so pagination runs accurately over all primary + sidecar IDs.
    let primary_data = (state.primary_models)();

    let mut merged: Vec<Value> = Vec::with_capacity(primary_data.len() + sidecars.entries().len() * 2);
    let mut seen_ids: HashSet<String> = HashSet::new();

    for (index, mut item) in primary_data.into_iter().enumerate() {
        let Some(id) = item.get("id").and_then(Value::as_str).map(str::to_owned) else {
            continue;
        };
        if !seen_ids.insert(id.clone()) {
            continue;
        }
        // Entry 0 is always the primary served model. Later alias entries that
        // are routed to a sidecar must report that sidecar's own metadata and
        // role (or be omitted if that sidecar is currently unhealthy), never
        // the primary model's limits.
        if index > 0 {
            if let Some(sidecar) = sidecars.resolve(&id) {
                if sidecar.health.reason().is_none() {
                    merged.push(sidecar.normalized_model_entry(&id));
                }
                continue;
            }
        }
        if let Some(obj) = item.as_object_mut() {
            obj.insert("role".into(), json!("primary"));
        }
        merged.push(item);
    }

    for sidecar in sidecars.entries() {
        if sidecar.health.reason().is_some() {
            continue;
        }
        if seen_ids.insert(sidecar.model_id.clone()) {
            merged.push(sidecar.normalized_model_entry(&sidecar.model_id));
        }
        for alias in sidecar.exact_aliases() {
            if seen_ids.insert(alias.to_owned()) {
                merged.push(sidecar.normalized_model_entry(alias));
            }
        }
    }

    let (mut start, mut end) = (0usize, merged.len());
    if let Some(cursor) = page.after_id.as_deref() {
        let Some(pos) = merged
            .iter()
            .position(|m| m.get("id").and_then(Value::as_str) == Some(cursor))
        else {
            return ensure_request_id(protocol_error_response(
                "/v1/models",
                &headers,
                GatewayError::invalid("unknown after_id cursor"),
            ));
        };
        start = pos + 1;
    }
    let before = page.before_id.is_some();
    if let Some(cursor) = page.before_id.as_deref() {
        let Some(pos) = merged
            .iter()
            .position(|m| m.get("id").and_then(Value::as_str) == Some(cursor))
        else {
            return ensure_request_id(protocol_error_response(
                "/v1/models",
                &headers,
                GatewayError::invalid("unknown before_id cursor"),
            ));
        };
        end = pos;
    }
    let has_more = end.saturating_sub(start) > limit;
    if before {
        start = end.saturating_sub(limit).max(start);
    } else {
        end = (start + limit).min(end);
    }
    let slice = &merged[start..end];
    let first_id = slice
        .first()
        .and_then(|m| m.get("id"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let last_id = slice
        .last()
        .and_then(|m| m.get("id"))
        .and_then(Value::as_str)
        .map(str::to_owned);

    let payload = json!({
        "object": "list",
        "data": slice,
        "has_more": has_more,
        "first_id": first_id,
        "last_id": last_id,
    });
    ensure_request_id(Json(payload).into_response())
}

async fn handle_model_one(
    sidecars: &SidecarRouter,
    raw_id: &str,
    request: Request,
    next: Next,
) -> Response {
    let headers = request.headers().clone();
    let decoded = percent_encoding::percent_decode_str(raw_id).decode_utf8_lossy();
    if let Some(sidecar) = sidecars.resolve(&decoded) {
        if let Some(reason) = sidecar.health.reason() {
            return sidecar_unavailable_response(request.uri().path(), &headers, &decoded, &reason);
        }
        return ensure_request_id(Json(sidecar.normalized_model_entry(&decoded)).into_response());
    }

    let response = next.run(request).await;
    if !response.status().is_success() {
        return response;
    }
    let (parts, body) = response.into_parts();
    let Ok(bytes) = to_bytes(body, 4 << 20).await else {
        return Response::from_parts(parts, Body::empty());
    };
    let Ok(mut payload) = serde_json::from_slice::<Value>(&bytes) else {
        return Response::from_parts(parts, Body::from(bytes));
    };
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("role".into(), json!("primary"));
    }
    let mut out = Json(payload).into_response();
    if let Some(req_id) = parts.headers.get("request-id") {
        out.headers_mut().insert("request-id", req_id.clone());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        openai::{
            chat::lfm3::{Lfm3Encoding, Lfm3TokenIds},
            router_for_model, InferenceChunk, InferenceFinishReason, MediaCapabilities,
            ModelEncoding, NativeLimits, PromptUsage,
        },
        usage::{Counters, Middleware as UsageMiddleware, Record, UsageSink},
    };
    use axum::{body::Body, http::Request as HttpRequest};
    use futures::StreamExt;
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Mutex,
    };

    const LFM3_ID: &str = "LiquidAI/LFM3-1.7B-NVFP4";
    const PRIMARY_ID: &str = "deepseek-ai/DeepSeek-V4.1-Flash";

    #[derive(Default)]
    struct TestUsageSink {
        records: Mutex<Vec<Record>>,
        counters: Counters,
    }

    impl UsageSink for TestUsageSink {
        fn record(&self, record: Record) {
            self.counters.recorded.fetch_add(1, Ordering::Relaxed);
            self.records.lock().unwrap().push(record);
        }
        fn counters(&self) -> &Counters {
            &self.counters
        }
    }

    fn lfm3_encoding() -> ModelEncoding {
        let template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant: ";
        let enc = Lfm3Encoding::new(
            template,
            Lfm3TokenIds {
                eos: vec![2],
                think_close: 3,
                tool_call: [4, 5],
                turn_markers: vec![],
            },
            None,
        )
        .unwrap();
        ModelEncoding::Lfm3(Arc::new(enc))
    }

    fn spawn_echo_worker(
        mut rx: mpsc::Receiver<NativeRequest>,
        reply: &'static str,
        count: Arc<AtomicUsize>,
    ) {
        tokio::spawn(async move {
            while let Some(job) = rx.recv().await {
                count.fetch_add(1, Ordering::SeqCst);
                let _ = job.events.send(Ok(InferenceChunk::Ready {
                    system_fingerprint: None,
                    prompt_usage: PromptUsage {
                        prompt_tokens: 12,
                        prompt_cache_hit_tokens: 0,
                    },
                }));
                let _ = job.events.send(Ok(InferenceChunk::Text {
                    content: reply.to_owned(),
                    content_tokens: 4,
                }));
                let _ = job.events.send(Ok(InferenceChunk::Finish {
                    finish_reason: InferenceFinishReason::Stop,
                }));
            }
        });
    }

    struct Harness {
        app: Router,
        primary_calls: Arc<AtomicUsize>,
        sidecar_calls: Arc<AtomicUsize>,
        primary_fault: Arc<Mutex<Option<String>>>,
        sidecar_fault: Arc<Mutex<Option<String>>>,
        usage_sink: Arc<TestUsageSink>,
        _sidecar_snapshot: tempfile::TempDir,
    }

    fn build_harness(sidecar_aliases: Vec<String>) -> Harness {
        let primary_calls = Arc::new(AtomicUsize::new(0));
        let sidecar_calls = Arc::new(AtomicUsize::new(0));
        let primary_fault: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let sidecar_fault: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let sidecar_snapshot = tempfile::tempdir().unwrap();
        cuteafd_loader_io::tokenizer::testing::write_kimi_tokenizer(sidecar_snapshot.path());

        let (p_tx, p_rx) = mpsc::channel(16);
        let (s_tx, s_rx) = mpsc::channel(16);
        spawn_echo_worker(p_rx, "from-primary", primary_calls.clone());
        spawn_echo_worker(s_rx, "from-lfm3-sidecar", sidecar_calls.clone());

        let mut sidecar_profile = ModelProfile::new(LFM3_ID, lfm3_encoding());
        sidecar_profile.capabilities = MediaCapabilities {
            vision: false,
            audio: false,
            vision_refusal: None,
        };
        let sf = sidecar_fault.clone();
        sidecar_profile.engine_health = Some(HealthWitness(Arc::new(move || sf.lock().unwrap().clone())));
        let sidecar_limits = NativeLimits::new(65_536, 16_384).unwrap();
        let sidecar_entry = SidecarEntry::from_native_engine(
            s_tx,
            sidecar_limits,
            Arc::new(Mutex::new(json!({"pool_tokens": 65536}))),
            Duration::from_secs(5),
            sidecar_profile,
            sidecar_aliases,
            Some(sidecar_snapshot.path().to_path_buf()),
            Some(Arc::new(|| json!({"memory": {"other_bytes": 0}}))),
        );
        let sidecar_router = Arc::new(SidecarRouter::new(vec![sidecar_entry]).unwrap());
        sidecar_router.validate_primary_id(PRIMARY_ID).unwrap();

        let mut primary_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        primary_profile.capabilities = MediaCapabilities {
            vision: true,
            audio: false,
            vision_refusal: None,
        };
        let pf = primary_fault.clone();
        primary_profile.engine_health = Some(HealthWitness(Arc::new(move || pf.lock().unwrap().clone())));
        primary_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::official_names(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        primary_profile = primary_profile.with_sidecars(sidecar_router);

        let primary_limits = NativeLimits::new(262_144, 65_536).unwrap();
        let router = router_for_model(
            p_tx,
            primary_limits,
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            primary_profile,
        );
        let usage_sink = Arc::new(TestUsageSink::default());
        let app = router.layer(axum::middleware::from_fn_with_state(
            UsageMiddleware::new(usage_sink.clone()),
            crate::usage::track,
        ));

        Harness {
            app,
            primary_calls,
            sidecar_calls,
            primary_fault,
            sidecar_fault,
            usage_sink,
            _sidecar_snapshot: sidecar_snapshot,
        }
    }

    async fn json_body(response: Response) -> Value {
        let bytes = to_bytes(response.into_body(), 4 << 20).await.unwrap();
        serde_json::from_slice(&bytes).unwrap_or_else(|e| {
            panic!("invalid JSON ({e}): {}", String::from_utf8_lossy(&bytes))
        })
    }

    fn post_json(uri: &str, body: Value) -> HttpRequest<Body> {
        HttpRequest::post(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    #[tokio::test]
    async fn routes_full_id_short_alias_and_wildcard_across_all_endpoints_and_counts_usage_once() {
        let h = build_harness(vec!["lfm3".into(), "claude-haiku-*".into()]);

        // 1. /v1/chat/completions via full ID, short alias, and wildcard alias
        for (i, model) in [LFM3_ID, "lfm3", "claude-haiku-4-5"].into_iter().enumerate() {
            let resp = h
                .app
                .clone()
                .oneshot(post_json(
                    "/v1/chat/completions",
                    json!({
                        "model": model,
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 8,
                        "thinking": {"type": "disabled"}
                    }),
                ))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "chat model={model}");
            let body = json_body(resp).await;
            assert_eq!(body["choices"][0]["message"]["content"], "from-lfm3-sidecar");
            assert_eq!(h.sidecar_calls.load(Ordering::SeqCst), i + 1);
            assert_eq!(h.primary_calls.load(Ordering::SeqCst), 0);
        }

        // 2. /v1/messages via short alias & wildcard alias
        for model in [LFM3_ID, "lfm3", "claude-haiku-5-5"] {
            let resp = h
                .app
                .clone()
                .oneshot(post_json(
                    "/v1/messages",
                    json!({
                        "model": model,
                        "max_tokens": 8,
                        "thinking": {"type": "disabled"},
                        "messages": [{"role": "user", "content": "hi"}]
                    }),
                ))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "messages model={model}");
            let body = json_body(resp).await;
            assert_eq!(body["content"][0]["text"], "from-lfm3-sidecar");
        }
        assert_eq!(h.sidecar_calls.load(Ordering::SeqCst), 6);
        assert_eq!(h.primary_calls.load(Ordering::SeqCst), 0);

        // 3. /v1/messages/count_tokens routes to sidecar (does not touch primary)
        let resp = h
            .app
            .clone()
            .oneshot(post_json(
                "/v1/messages/count_tokens",
                json!({"model": "lfm3", "messages": [{"role": "user", "content": "hello world"}]}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_body(resp).await;
        assert!(body["input_tokens"].as_u64().unwrap() > 0);
        assert_eq!(h.primary_calls.load(Ordering::SeqCst), 0);

        // 4. /v1/responses via short alias & wildcard alias
        for model in [LFM3_ID, "lfm3", "claude-haiku-4-5"] {
            let resp = h
                .app
                .clone()
                .oneshot(post_json(
                    "/v1/responses",
                    json!({
                        "model": model,
                        "input": "hi",
                        "max_output_tokens": 16,
                        "reasoning": {"effort": "none"}
                    }),
                ))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "responses model={model}");
            let body = json_body(resp).await;
            assert_eq!(body["output"][0]["content"][0]["text"], "from-lfm3-sidecar");
        }
        assert_eq!(h.sidecar_calls.load(Ordering::SeqCst), 9);
        assert_eq!(h.primary_calls.load(Ordering::SeqCst), 0);

        // 5. Non-sidecar models still route cleanly to primary across all endpoints
        for (uri, payload) in [
            (
                "/v1/chat/completions",
                json!({
                    "model": PRIMARY_ID,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 8,
                    "thinking": {"type": "disabled"}
                }),
            ),
            (
                "/v1/messages",
                json!({
                    "model": "claude-opus-5-5",
                    "max_tokens": 8,
                    "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": "hi"}]
                }),
            ),
            (
                "/v1/responses",
                json!({
                    "model": "gpt-6.1-sol",
                    "input": "hi",
                    "max_output_tokens": 16,
                    "reasoning": {"effort": "none"}
                }),
            ),
        ] {
            let resp = h.app.clone().oneshot(post_json(uri, payload)).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "primary {uri}");
            let body = json_body(resp).await;
            let text = body["choices"][0]["message"]["content"]
                .as_str()
                .or_else(|| body["content"][0]["text"].as_str())
                .or_else(|| body["output"][0]["content"][0]["text"].as_str())
                .unwrap();
            assert_eq!(text, "from-primary");
        }
        assert_eq!(h.primary_calls.load(Ordering::SeqCst), 3);
        assert_eq!(h.sidecar_calls.load(Ordering::SeqCst), 9);

        // 6. Verify single usage counting: 9 sidecar inference + 1 count_tokens + 3 primary = 13 total records
        let records = h.usage_sink.records.lock().unwrap();
        assert_eq!(records.len(), 13, "each request must be counted exactly once");
        let sidecar_records: Vec<_> = records
            .iter()
            .filter(|r| r.model_served.as_deref() == Some(LFM3_ID))
            .collect();
        assert_eq!(sidecar_records.len(), 10, "all sidecar calls attributed to LFM3 once");
        let primary_records: Vec<_> = records
            .iter()
            .filter(|r| r.model_served.as_deref() == Some(PRIMARY_ID))
            .collect();
        assert_eq!(primary_records.len(), 3, "primary calls attributed to primary once");
    }

    #[tokio::test]
    async fn faulted_sidecar_fails_closed_with_503_per_protocol_and_never_falls_through_to_primary() {
        let h = build_harness(vec!["lfm3".into(), "claude-haiku-*".into()]);
        *h.sidecar_fault.lock().unwrap() = Some("lfm3 graph drain fault".into());

        // Primary /health MUST remain 200 OK even when sidecar is dead!
        let health = h
            .app
            .clone()
            .oneshot(HttpRequest::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::OK);

        // OpenAI /v1/chat/completions -> 503 OpenAI error JSON
        let chat = h
            .app
            .clone()
            .oneshot(post_json(
                "/v1/chat/completions",
                json!({"model": "lfm3", "messages": [{"role": "user", "content": "hi"}]}),
            ))
            .await
            .unwrap();
        assert_eq!(chat.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(chat.headers().get(header::RETRY_AFTER).unwrap(), "1");
        let chat_body = json_body(chat).await;
        assert_eq!(chat_body["error"]["code"], "sidecar_unavailable");
        assert!(chat_body["error"]["message"].as_str().unwrap().contains("lfm3 graph drain fault"));

        // OpenAI /v1/responses -> 503 OpenAI error JSON
        let responses = h
            .app
            .clone()
            .oneshot(post_json(
                "/v1/responses",
                json!({"model": LFM3_ID, "input": "hi"}),
            ))
            .await
            .unwrap();
        assert_eq!(responses.status(), StatusCode::SERVICE_UNAVAILABLE);
        let resp_body = json_body(responses).await;
        assert_eq!(resp_body["error"]["code"], "sidecar_unavailable");

        // Anthropic /v1/messages & /v1/messages/count_tokens -> 503 Anthropic error JSON
        for (uri, payload) in [
            (
                "/v1/messages",
                json!({"model": "claude-haiku-4-5", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/messages/count_tokens",
                json!({"model": "lfm3", "messages": [{"role": "user", "content": "hi"}]}),
            ),
        ] {
            let msg = h.app.clone().oneshot(post_json(uri, payload)).await.unwrap();
            assert_eq!(msg.status(), StatusCode::SERVICE_UNAVAILABLE, "{uri}");
            assert!(msg.headers().contains_key("request-id"));
            let body = json_body(msg).await;
            assert_eq!(body["type"], "error");
            assert_eq!(body["error"]["type"], "overloaded_error");
        }

        // GET /v1/models/lfm3 -> 503, never primary
        let one = h
            .app
            .clone()
            .oneshot(HttpRequest::get("/v1/models/lfm3").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(one.status(), StatusCode::SERVICE_UNAVAILABLE);

        // Primary model was NEVER invoked by any failed sidecar call
        assert_eq!(h.primary_calls.load(Ordering::SeqCst), 0);

        // Primary model still serves cleanly while sidecar is down!
        let primary_ok = h
            .app
            .clone()
            .oneshot(post_json(
                "/v1/chat/completions",
                json!({"model": PRIMARY_ID, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
            ))
            .await
            .unwrap();
        assert_eq!(primary_ok.status(), StatusCode::OK);
        assert_eq!(h.primary_calls.load(Ordering::SeqCst), 1);

        // Conversely: if primary faults, sidecar still serves cleanly!
        *h.sidecar_fault.lock().unwrap() = None;
        *h.primary_fault.lock().unwrap() = Some("primary wire failed".into());
        let sidecar_ok = h
            .app
            .clone()
            .oneshot(post_json(
                "/v1/chat/completions",
                json!({"model": "lfm3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
            ))
            .await
            .unwrap();
        assert_eq!(sidecar_ok.status(), StatusCode::OK);
        assert_eq!(h.sidecar_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn merged_models_reports_distinct_per_model_limits_capabilities_and_roles() {
        let h = build_harness(vec!["lfm3".into(), "claude-haiku-*".into()]);

        let resp = h
            .app
            .clone()
            .oneshot(HttpRequest::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_body(resp).await;
        let data = body["data"].as_array().unwrap();

        // Primary model is ALWAYS first with its own 262,144 context & vision=true
        assert_eq!(data[0]["id"], PRIMARY_ID);
        assert_eq!(data[0]["role"], "primary");
        assert_eq!(data[0]["context_window"], 262_144);
        assert_eq!(data[0]["max_output_tokens"], 65_536);
        assert_eq!(data[0]["capabilities"]["vision"], true);

        // Sidecar canonical ID & short alias carry LFM3's OWN 65,536 context & vision=false!
        for id in [LFM3_ID, "lfm3", "claude-haiku-4-5"] {
            let entry = data
                .iter()
                .find(|m| m["id"] == id)
                .unwrap_or_else(|| panic!("missing {id} in /v1/models: {data:?}"));
            assert_eq!(entry["role"], "sidecar_llm", "id={id}");
            assert_eq!(entry["context_window"], 65_536, "id={id}");
            assert_eq!(entry["max_context_tokens"], 65_536, "id={id}");
            assert_eq!(entry["max_output_tokens"], 16_384, "id={id}");
            assert_eq!(entry["capabilities"]["vision"], false, "id={id}");
        }

        // Single-model lookup preserves slash IDs and distinct limits
        let one = h
            .app
            .clone()
            .oneshot(
                HttpRequest::get(format!("/v1/models/{LFM3_ID}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(one.status(), StatusCode::OK);
        let one_body = json_body(one).await;
        assert_eq!(one_body["id"], LFM3_ID);
        assert_eq!(one_body["role"], "sidecar_llm");
        assert_eq!(one_body["context_window"], 65_536);
        assert_eq!(one_body["capabilities"]["vision"], false);

        // /v1/stats surfaces sidecar status and memory telemetry
        let stats_resp = h
            .app
            .clone()
            .oneshot(HttpRequest::get("/v1/stats").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(stats_resp.status(), StatusCode::OK);
        let stats_body = json_body(stats_resp).await;
        assert_eq!(stats_body["sidecars"]["lfm3"]["model_id"], LFM3_ID);
        assert_eq!(stats_body["sidecars"]["lfm3"]["healthy"], true);
        assert_eq!(stats_body["sidecars"]["lfm3"]["memory"]["other_bytes"], 0);

        // When sidecar is faulted, GET /v1/models still returns 200 with primary and omits dead sidecar
        *h.sidecar_fault.lock().unwrap() = Some("dead".into());
        let degraded = h
            .app
            .clone()
            .oneshot(HttpRequest::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(degraded.status(), StatusCode::OK);
        let degraded_body = json_body(degraded).await;
        let degraded_data = degraded_body["data"].as_array().unwrap();
        assert_eq!(degraded_data[0]["id"], PRIMARY_ID);
        assert!(!degraded_data.iter().any(|m| m["id"] == LFM3_ID || m["id"] == "lfm3" || m["id"] == "claude-haiku-4-5"));
    }

    #[tokio::test]
    async fn streaming_sse_delivers_incrementally_and_client_disconnect_cancels_sidecar_request() {
        let (p_tx, _p_rx) = mpsc::channel(4);
        let (s_tx, mut s_rx) = mpsc::channel::<NativeRequest>(4);
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancelled_worker = cancelled.clone();
        let (chunk1_sent_tx, chunk1_sent_rx) = tokio::sync::oneshot::channel();
        let (release_chunk2_tx, release_chunk2_rx) = tokio::sync::oneshot::channel::<()>();

        tokio::spawn(async move {
            let job = s_rx.recv().await.unwrap();
            let _ = job.events.send(Ok(InferenceChunk::Ready {
                system_fingerprint: None,
                prompt_usage: PromptUsage { prompt_tokens: 4, prompt_cache_hit_tokens: 0 },
            }));
            let _ = job.events.send(Ok(InferenceChunk::Text {
                content: "chunk-one-🦀".into(),
                content_tokens: 2,
            }));
            let _ = chunk1_sent_tx.send(());
            // Wait until either the test releases chunk 2 or the downstream
            // client disconnects (closing `job.events`).
            tokio::select! {
                _ = job.events.closed() => {
                    cancelled_worker.store(true, Ordering::SeqCst);
                }
                _ = release_chunk2_rx => {
                    let _ = job.events.send(Ok(InferenceChunk::Text {
                        content: "chunk-two".into(),
                        content_tokens: 2,
                    }));
                    let _ = job.events.send(Ok(InferenceChunk::Finish {
                        finish_reason: InferenceFinishReason::Stop,
                    }));
                }
            }
        });

        let sidecar_profile = ModelProfile::new(LFM3_ID, lfm3_encoding());
        let sidecar = SidecarEntry::from_native_engine(
            s_tx,
            NativeLimits::new(65_536, 16_384).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            sidecar_profile,
            vec!["lfm3".into()],
            None,
            None,
        );
        let sidecars = Arc::new(SidecarRouter::new(vec![sidecar]).unwrap());
        let mut primary_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        primary_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::single(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        primary_profile = primary_profile.with_sidecars(sidecars);
        let app = router_for_model(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            primary_profile,
        );

        let resp = app
            .oneshot(post_json(
                "/v1/chat/completions",
                json!({"model": "lfm3", "stream": true, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp
            .headers()
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("text/event-stream"));

        chunk1_sent_rx.await.unwrap();
        let mut stream = resp.into_body().into_data_stream();
        let mut seen = String::new();
        while !seen.contains("chunk-one-🦀") {
            let frame = tokio::time::timeout(Duration::from_secs(2), stream.next())
                .await
                .expect("chunk 1 must stream incrementally before chunk 2")
                .expect("stream frame")
                .unwrap();
            seen.push_str(std::str::from_utf8(&frame).unwrap());
        }
        assert!(seen.contains("chunk-one-🦀"));

        // Simulate client disconnect by dropping the response stream while
        // keeping `release_chunk2_tx` alive so the worker only exits via
        // `job.events.closed()`.
        drop(stream);
        for _ in 0..50 {
            if cancelled.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            cancelled.load(Ordering::SeqCst),
            "dropping downstream SSE body must cancel in-process sidecar generation"
        );
        drop(release_chunk2_tx);
    }

    #[tokio::test]
    async fn unconfigured_default_off_keeps_identical_behavior_without_role_field() {
        let (p_tx, p_rx) = mpsc::channel(4);
        let calls = Arc::new(AtomicUsize::new(0));
        spawn_echo_worker(p_rx, "primary-only", calls.clone());
        let profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        assert!(profile.sidecars.is_none());
        let app = router_for_model(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            profile,
        );
        let resp = app
            .clone()
            .oneshot(HttpRequest::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_body(resp).await;
        assert_eq!(body["data"].as_array().unwrap().len(), 1);
        assert!(body["data"][0].get("role").is_none());

        let stats = app
            .oneshot(HttpRequest::get("/v1/stats").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let stats_body = json_body(stats).await;
        assert!(stats_body.get("sidecars").is_none());
    }

    #[test]
    fn registry_rejects_collisions_and_wildcards() {
        let dummy = |id: &str, aliases: Vec<&str>| SidecarEntry {
            model_id: id.into(),
            aliases: aliases.into_iter().map(str::to_owned).collect(),
            role: SidecarRole::SidecarLlm,
            health: HealthWitness::default(),
            model_record: Arc::new(|| json!({})),
            stats: None,
            sessions: SessionStore::default(),
            router: Router::new(),
            asr_backend: None,
            tts_synthesizer: None,
        };
        assert!(SidecarRouter::new(vec![dummy(LFM3_ID, vec!["*"])]).is_err());
        assert!(SidecarRouter::new(vec![dummy(LFM3_ID, vec!["bad*mid"])]).is_err());
        assert!(SidecarRouter::new(vec![dummy(LFM3_ID, vec!["has space"])]).is_err());
        assert!(SidecarRouter::new(vec![dummy(LFM3_ID, vec!["lfm3"]), dummy(LFM3_ID, vec![])]).is_err());
        assert!(SidecarRouter::new(vec![
            dummy(LFM3_ID, vec!["fast"]),
            dummy("other/model", vec!["fast"]),
        ])
        .is_err());
        let valid = SidecarRouter::new(vec![dummy(LFM3_ID, vec!["lfm3", "claude-haiku-*"])]).unwrap();
        assert!(valid.validate_primary_id(LFM3_ID).is_err());
        assert!(valid.validate_primary_id("lfm3").is_err());
        assert!(valid.validate_primary_id(PRIMARY_ID).is_ok());
    }

    #[tokio::test]
    async fn models_list_merges_past_1000_primary_aliases_without_truncating() {
        let (p_tx, _p_rx) = mpsc::channel(4);
        let (s_tx, _s_rx) = mpsc::channel(4);
        let sidecar_entry = SidecarEntry::from_native_engine(
            s_tx,
            NativeLimits::new(65_536, 16_384).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ModelProfile::new(LFM3_ID, lfm3_encoding()),
            vec!["lfm3".into()],
            None,
            None,
        );
        let sidecars = Arc::new(SidecarRouter::new(vec![sidecar_entry]).unwrap());

        let mut models = ModelMap::single(PRIMARY_ID);
        let custom_names = (0..1050)
            .map(|i| format!("custom-alias-{i:04}"))
            .collect::<Vec<_>>()
            .join("\n");
        models.apply_names_file(&custom_names).unwrap();

        let mut primary_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        primary_profile.gateway = Some(Arc::new(GatewayMount {
            models,
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        primary_profile = primary_profile.with_sidecars(sidecars);
        let app = router_for_model_with_sessions(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            primary_profile,
            None,
        );

        // Page 1 (default OpenAI limit=1000): must report has_more=true rather
        // than silently truncating primary entries past 1,000.
        let page1_resp = app
            .clone()
            .oneshot(HttpRequest::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(page1_resp.status(), StatusCode::OK);
        let page1 = json_body(page1_resp).await;
        assert_eq!(page1["data"].as_array().unwrap().len(), 1000);
        assert_eq!(page1["has_more"], true);
        let last_id = page1["last_id"].as_str().unwrap().to_owned();

        // Page 2 via after_id must reach the remaining 51 primary IDs PLUS both sidecar IDs!
        let page2_resp = app
            .oneshot(
                HttpRequest::get(format!("/v1/models?after_id={last_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(page2_resp.status(), StatusCode::OK);
        let page2 = json_body(page2_resp).await;
        let ids: Vec<&str> = page2["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert_eq!(page2["has_more"], false);
        assert!(ids.contains(&"custom-alias-1049"), "late primary alias must not be dropped");
        assert!(ids.contains(&LFM3_ID), "sidecar canonical ID must appear on page 2");
        assert!(ids.contains(&"lfm3"), "sidecar alias must appear on page 2");
    }

    #[tokio::test]
    async fn benchmark_gate_blocks_sidecar_generation_turns_across_protocols() {
        let primary_calls = Arc::new(AtomicUsize::new(0));
        let sidecar_calls = Arc::new(AtomicUsize::new(0));
        let (p_tx, p_rx) = mpsc::channel(8);
        let (s_tx, s_rx) = mpsc::channel(8);
        spawn_echo_worker(p_rx, "from-primary", primary_calls.clone());
        spawn_echo_worker(s_rx, "from-lfm3-sidecar", sidecar_calls.clone());

        let snapshot = tempfile::tempdir().unwrap();
        cuteafd_loader_io::tokenizer::testing::write_kimi_tokenizer(snapshot.path());
        let sidecar_entry = SidecarEntry::from_native_engine(
            s_tx,
            NativeLimits::new(65_536, 16_384).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ModelProfile::new(LFM3_ID, lfm3_encoding()),
            vec!["lfm3".into()],
            Some(snapshot.path().to_path_buf()),
            None,
        );
        let sidecars = Arc::new(SidecarRouter::new(vec![sidecar_entry]).unwrap());

        let gate_active = Arc::new(AtomicBool::new(true));
        let gate_flag = gate_active.clone();
        let gate: TurnGate = Arc::new(move || gate_flag.load(Ordering::Acquire).then_some(42));

        let mut primary_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        primary_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::official_names(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: Some(gate),
            origins: Default::default(),
        }));
        primary_profile = primary_profile.with_sidecars(sidecars);
        let app = router_for_model_with_sessions(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            primary_profile,
            None,
        );

        // While benchmark gate is active, sidecar generation turns across all 3
        // protocols MUST be refused without invoking the sidecar worker.
        for (uri, expected_status, payload) in [
            (
                "/v1/chat/completions",
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"model": "lfm3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "thinking": {"type": "disabled"}}),
            ),
            (
                "/v1/messages",
                StatusCode::from_u16(529).unwrap(),
                json!({"model": "lfm3", "max_tokens": 8, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/responses",
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"model": "lfm3", "input": "hi", "max_output_tokens": 16, "reasoning": {"effort": "none"}}),
            ),
        ] {
            let resp = app.clone().oneshot(post_json(uri, payload)).await.unwrap();
            assert_eq!(resp.status(), expected_status, "gated {uri}");
            let body = json_body(resp).await;
            assert!(
                body["error"]["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains("benchmark is running"),
                "expected benchmark refusal on {uri}: {body}"
            );
        }
        assert_eq!(sidecar_calls.load(Ordering::SeqCst), 0);
        assert_eq!(primary_calls.load(Ordering::SeqCst), 0);

        // Non-generation count_tokens remains allowed (matches Gateway::count_tokens).
        let count_resp = app
            .clone()
            .oneshot(post_json(
                "/v1/messages/count_tokens",
                json!({"model": "lfm3", "messages": [{"role": "user", "content": "hello"}]}),
            ))
            .await
            .unwrap();
        assert_eq!(count_resp.status(), StatusCode::OK);

        // Once the benchmark gate clears, sidecar generation succeeds on all 3 protocols.
        gate_active.store(false, Ordering::Release);
        for (uri, payload) in [
            (
                "/v1/chat/completions",
                json!({"model": "lfm3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "thinking": {"type": "disabled"}}),
            ),
            (
                "/v1/messages",
                json!({"model": "lfm3", "max_tokens": 8, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/responses",
                json!({"model": "lfm3", "input": "hi", "max_output_tokens": 16, "reasoning": {"effort": "none"}}),
            ),
        ] {
            let resp = app.clone().oneshot(post_json(uri, payload)).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "ungated {uri}");
        }
        assert_eq!(sidecar_calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn responses_store_retrieve_input_items_cancel_and_delete_work_for_sidecar_ids() {
        let h = build_harness(vec!["lfm3".into()]);

        // 1. Create a stored response via sidecar alias.
        let created_resp = h
            .app
            .clone()
            .oneshot(post_json(
                "/v1/responses",
                json!({
                    "model": "lfm3",
                    "input": "hello sidecar responses",
                    "store": true,
                    "max_output_tokens": 16,
                    "reasoning": {"effort": "none"}
                }),
            ))
            .await
            .unwrap();
        assert_eq!(created_resp.status(), StatusCode::OK);
        let created = json_body(created_resp).await;
        let resp_id = created["id"].as_str().expect("response id").to_owned();
        assert_eq!(created["output"][0]["content"][0]["text"], "from-lfm3-sidecar");
        assert_eq!(h.sidecar_calls.load(Ordering::SeqCst), 1);
        assert_eq!(h.primary_calls.load(Ordering::SeqCst), 0);

        // 2. GET /v1/responses/:id retrieves the sidecar response (never 404).
        let fetched_resp = h
            .app
            .clone()
            .oneshot(
                HttpRequest::get(format!("/v1/responses/{resp_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(fetched_resp.status(), StatusCode::OK);
        let fetched = json_body(fetched_resp).await;
        assert_eq!(fetched["id"], resp_id);
        assert_eq!(fetched["output"][0]["content"][0]["text"], "from-lfm3-sidecar");

        // 3. GET /v1/responses/:id/input_items succeeds on the stored ID.
        let items_resp = h
            .app
            .clone()
            .oneshot(
                HttpRequest::get(format!("/v1/responses/{resp_id}/input_items"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(items_resp.status(), StatusCode::OK);
        let items = json_body(items_resp).await;
        assert!(!items["data"].as_array().unwrap().is_empty());

        // 4. POST /v1/responses/:id/cancel finds the ID (400 non-background, NOT 404).
        let cancel_resp = h
            .app
            .clone()
            .oneshot(
                HttpRequest::post(format!("/v1/responses/{resp_id}/cancel"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cancel_resp.status(), StatusCode::BAD_REQUEST);
        let cancel_body = json_body(cancel_resp).await;
        assert!(cancel_body["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("background"));

        // 5. Chained turn via previous_response_id resolves the stored sidecar response.
        let follow_resp = h
            .app
            .clone()
            .oneshot(post_json(
                "/v1/responses",
                json!({
                    "model": "lfm3",
                    "previous_response_id": resp_id,
                    "input": "follow-up",
                    "max_output_tokens": 16,
                    "reasoning": {"effort": "none"}
                }),
            ))
            .await
            .unwrap();
        assert_eq!(follow_resp.status(), StatusCode::OK);
        assert_eq!(h.sidecar_calls.load(Ordering::SeqCst), 2);

        // 6. DELETE /v1/responses/:id removes it, then subsequent GET returns 404.
        let del_resp = h
            .app
            .clone()
            .oneshot(
                HttpRequest::delete(format!("/v1/responses/{resp_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_resp.status(), StatusCode::OK);
        let del = json_body(del_resp).await;
        assert_eq!(del["deleted"], true);

        let missing_resp = h
            .app
            .clone()
            .oneshot(
                HttpRequest::get(format!("/v1/responses/{resp_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing_resp.status(), StatusCode::NOT_FOUND);
    }

    struct FakeAsrBackend {
        calls: Arc<AtomicUsize>,
        truncate: Arc<AtomicBool>,
    }

    impl TranscriptionBackend for FakeAsrBackend {
        fn transcribe(
            &self,
            req: audio_transcriptions::TranscriptionRequest,
        ) -> futures::future::BoxFuture<'static, Result<audio_transcriptions::TranscriptionOutput, GatewayError>>
        {
            let calls = self.calls.clone();
            let truncate = self.truncate.load(Ordering::SeqCst);
            Box::pin(async move {
                calls.fetch_add(1, Ordering::SeqCst);
                if req.prompt.as_deref() == Some("fail") {
                    req.stream.publish_chunk("partial");
                    return Err(GatewayError::invalid("bad audio"));
                }
                let lang = req.language.clone().unwrap_or_else(|| "English".into());
                Ok(audio_transcriptions::TranscriptionOutput {
                    segments: vec![audio_transcriptions::TranscriptionSegment {
                        start: 0.0, end: 1.5,
                        text: format!("transcribed:{lang}:{}", req.prompt.as_deref().unwrap_or_default()),
                    }],
                    text: format!("transcribed:{lang}:{}", req.prompt.unwrap_or_default()),
                    language: Some(lang),
                    duration_seconds: 1.5,
                    prompt_tokens: 42,
                    output_tokens: if truncate { 512 } else { 7 },
                    truncated: truncate,
                    finish_reason: if truncate { "length" } else { "stop" }.into(),
                    compute_start_ms: Some(1_700_000_000_100),
                    compute_end_ms: Some(1_700_000_000_250),
                })
            })
        }
    }

    fn post_multipart(
        uri: &str,
        boundary: &str,
        fields: &[(&str, Option<&str>, Option<&str>, &[u8])],
    ) -> HttpRequest<Body> {
        let mut body = Vec::new();
        for (name, filename, ct, bytes) in fields {
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            match filename {
                Some(f) => body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"; filename=\"{f}\"\r\n")
                        .as_bytes(),
                ),
                None => body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"\r\n").as_bytes(),
                ),
            }
            if let Some(ct) = ct {
                body.extend_from_slice(format!("Content-Type: {ct}\r\n").as_bytes());
            }
            body.extend_from_slice(b"\r\n");
            body.extend_from_slice(bytes);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        HttpRequest::post(uri)
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .unwrap()
    }

    #[tokio::test]
    async fn asr_sidecar_routes_transcriptions_rejects_chat_isolates_503_and_coexists_with_lfm3() {
        const ASR_ID: &str = "Qwen/Qwen3-ASR-0.6B";
        let primary_calls = Arc::new(AtomicUsize::new(0));
        let lfm3_calls = Arc::new(AtomicUsize::new(0));
        let asr_calls = Arc::new(AtomicUsize::new(0));
        let asr_fault: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let asr_truncate = Arc::new(AtomicBool::new(false));
        let sidecar_snapshot = tempfile::tempdir().unwrap();
        cuteafd_loader_io::tokenizer::testing::write_kimi_tokenizer(sidecar_snapshot.path());

        let (p_tx, p_rx) = mpsc::channel(16);
        let (l_tx, l_rx) = mpsc::channel(16);
        spawn_echo_worker(p_rx, "from-primary", primary_calls.clone());
        spawn_echo_worker(l_rx, "from-lfm3", lfm3_calls.clone());

        let lfm3_profile = ModelProfile::new(LFM3_ID, lfm3_encoding());
        let lfm3_entry = SidecarEntry::from_native_engine(
            l_tx,
            NativeLimits::new(65_536, 16_384).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            lfm3_profile,
            vec!["lfm3".into()],
            Some(sidecar_snapshot.path().to_path_buf()),
            None,
        );

        let af = asr_fault.clone();
        let asr_entry = SidecarEntry::from_asr_backend(
            ASR_ID.into(),
            vec!["qwen3-asr".into(), "whisper-1".into()],
            8192,
            512,
            HealthWitness(Arc::new(move || af.lock().unwrap().clone())),
            Some(Arc::new(|| json!({"memory": {"other_bytes": 0}}))),
            Arc::new(FakeAsrBackend {
                calls: asr_calls.clone(),
                truncate: asr_truncate.clone(),
            }),
        );

        let sidecar_router = Arc::new(SidecarRouter::new(vec![lfm3_entry, asr_entry]).unwrap());
        assert!(
            sidecar_router.shared_sessions().is_some(),
            "ASR sidecar must not break LFM3 shared Responses SessionStore"
        );
        sidecar_router.validate_primary_id(PRIMARY_ID).unwrap();

        let mut primary_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        primary_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::single(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        primary_profile = primary_profile.with_sidecars(sidecar_router);
        let app = router_for_model(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            primary_profile,
        );

        // 1. /v1/models lists primary, sidecar_llm, and sidecar_asr (canonical + exact aliases).
        let models_resp = app
            .clone()
            .oneshot(HttpRequest::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(models_resp.status(), StatusCode::OK);
        let models = json_body(models_resp).await;
        let data = models["data"].as_array().unwrap();
        assert!(data.iter().any(|m| m["id"] == PRIMARY_ID && m["role"] == "primary"));
        assert!(data.iter().any(|m| m["id"] == LFM3_ID && m["role"] == "sidecar_llm"));
        assert!(data.iter().any(|m| m["id"] == ASR_ID && m["role"] == "sidecar_asr" && m["context_window"] == 8192));
        assert!(data.iter().any(|m| m["id"] == "whisper-1" && m["role"] == "sidecar_asr"));

        for id in [ASR_ID, "qwen3-asr", "whisper-1"] {
            let model = data.iter().find(|m| m["id"] == id).unwrap();
            assert_eq!(model["capabilities"]["max_audio_seconds"], 1200, "{id}");
        }

        // 2. POST /v1/audio/transcriptions succeeds for canonical ID, short alias, and custom alias.
        let wav = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00";
        for model in [ASR_ID, "qwen3-asr", "whisper-1"] {
            let resp = app
                .clone()
                .oneshot(post_multipart(
                    "/v1/audio/transcriptions",
                    "B1",
                    &[
                        ("model", None, None, model.as_bytes()),
                        ("file", Some("clip.wav"), Some("audio/wav"), wav),
                        ("language", None, None, b"en"),
                        ("prompt", None, None, b"domain"),
                    ],
                ))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "model={model}");
            assert_eq!(resp.headers().get("x-cuteafd-truncated").unwrap(), "false");
            assert_eq!(
                resp.headers().get("x-cuteafd-asr-compute-start-ms").unwrap(),
                "1700000000100"
            );
            assert_eq!(
                resp.headers().get("x-cuteafd-asr-compute-end-ms").unwrap(),
                "1700000000250"
            );
            let body = json_body(resp).await;
            assert_eq!(body, json!({"text": "transcribed:en:domain"}));
        }
        assert_eq!(asr_calls.load(Ordering::SeqCst), 3);

        // 3. Truncation marker surfaced in both JSON body and headers.
        asr_truncate.store(true, Ordering::SeqCst);
        let trunc_resp = app
            .clone()
            .oneshot(post_multipart(
                "/v1/audio/transcriptions",
                "B1",
                &[
                    ("model", None, None, b"qwen3-asr"),
                    ("file", Some("clip.wav"), Some("audio/wav"), wav),
                ],
            ))
            .await
            .unwrap();
        assert_eq!(trunc_resp.status(), StatusCode::OK);
        assert_eq!(trunc_resp.headers().get("x-cuteafd-truncated").unwrap(), "true");
        assert_eq!(trunc_resp.headers().get("x-cuteafd-finish-reason").unwrap(), "length");
        let trunc_body = json_body(trunc_resp).await;
        assert_eq!(trunc_body["truncated"], true);
        assert_eq!(trunc_body["finish_reason"], "length");

        // Verbose output uses the backend's detected language and decoded duration.
        for truncated in [true, false] {
            asr_truncate.store(truncated, Ordering::SeqCst);
            let resp = app
                .clone()
                .oneshot(post_multipart(
                    "/v1/audio/transcriptions",
                    "B1",
                    &[
                        ("model", None, None, b"qwen3-asr"),
                        ("file", Some("clip.wav"), Some("audio/wav"), wav),
                        ("response_format", None, None, b"verbose_json"),
                    ],
                ))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let mut expected = json!({
                "task": "transcribe",
                "language": "English",
                "duration": 1.5,
                "text": "transcribed:English:",
            });
            if truncated {
                expected["truncated"] = json!(true);
                expected["finish_reason"] = json!("length");
            }
            assert_eq!(json_body(resp).await, expected);
        }
        let response = app.clone().oneshot(post_multipart(
            "/v1/audio/transcriptions",
            "B1",
            &[
                ("model", None, None, b"qwen3-asr"),
                ("file", Some("clip.wav"), Some("audio/wav"), wav),
                ("timestamp_granularities[]", None, None, b"segment"),
                ("response_format", None, None, b"verbose_json"),
            ],
        )).await.unwrap();
        assert_eq!(json_body(response).await["segments"], json!([
            {"id": 0, "start": 0.0, "end": 1.5, "text": "transcribed:English:"}
        ]));
        asr_truncate.store(true, Ordering::SeqCst);
        for (format, mime, expected) in [
            ("srt", "application/x-subrip; charset=utf-8",
             "1\n00:00:00,000 --> 00:00:01,500\ntranscribed:English:&lt;x&gt;&amp;  --&gt;\n\n"),
            ("vtt", "text/vtt; charset=utf-8",
             "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\ntranscribed:English:&lt;x&gt;&amp;  --&gt;\n\n"),
        ] {
            for stream in [true, false] {
                let response = app.clone().oneshot(post_multipart(
                    "/v1/audio/transcriptions",
                    "B1",
                    &[
                        ("model", None, None, b"qwen3-asr"),
                        ("file", Some("clip.wav"), Some("audio/wav"), wav),
                        ("response_format", None, None, format.as_bytes()),
                        ("prompt", None, None, b"<x>&\n\n-->"),
                        ("stream", None, None, if stream { b"true" } else { b"false" }),
                    ],
                )).await.unwrap();
                if stream {
                    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                    continue;
                }
                assert_eq!(response.status(), StatusCode::OK);
                assert_eq!(response.headers()[header::CONTENT_TYPE], mime);
                assert_eq!(response.headers()["x-cuteafd-truncated"], "true");
                assert_eq!(to_bytes(response.into_body(), 8192).await.unwrap(), expected);
            }
        }
        // A backend without partial results must emit just the authoritative final.
        for fail in [false, true] {
            asr_truncate.store(true, Ordering::SeqCst);
            let response = app.clone().oneshot(post_multipart(
                "/v1/audio/transcriptions",
                "B1",
                &[
                    ("model", None, None, b"qwen3-asr"),
                    ("file", Some("clip.wav"), Some("audio/wav"), wav),
                    ("stream", None, None, b"true"),
                    ("response_format", None, None, b"verbose_json"),
                    ("prompt", None, None, if fail { b"fail" } else { b"ok" }),
                ],
            )).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()[header::CONTENT_TYPE], "text/event-stream");
            let bytes = to_bytes(response.into_body(), 8192).await.unwrap();
            let events: Vec<Value> = std::str::from_utf8(&bytes).unwrap().lines()
                .filter_map(|line| line.strip_prefix("data:"))
                .map(|data| serde_json::from_str(data).unwrap()).collect();
            if fail {
                assert_eq!(events.len(), 2);
                assert_eq!(events[0], json!({"type":"transcript.text.delta","delta":"partial"}));
                assert_eq!(events[1]["type"], "error");
                assert_eq!(events[1]["error"]["message"], "bad audio");
            } else {
                assert_eq!(events, vec![json!({
                    "type":"transcript.text.done", "text":"transcribed:English:ok",
                    "task":"transcribe", "language":"English", "duration":1.5,
                    "truncated":true, "finish_reason":"length"
                })]);
            }
        }
        asr_truncate.store(false, Ordering::SeqCst);

        // 4. Plain text response_format returns text/plain.
        let text_resp = app
            .clone()
            .oneshot(post_multipart(
                "/v1/audio/transcriptions",
                "B1",
                &[
                    ("model", None, None, b"qwen3-asr"),
                    ("file", Some("clip.wav"), Some("audio/wav"), wav),
                    ("response_format", None, None, b"text"),
                ],
            ))
            .await
            .unwrap();
        assert_eq!(text_resp.status(), StatusCode::OK);
        let text_bytes = to_bytes(text_resp.into_body(), 1 << 20).await.unwrap();
        assert_eq!(std::str::from_utf8(&text_bytes).unwrap(), "transcribed:English:");

        // 5. Chat / Messages / Responses POSTs naming an ASR model return HTTP 400.
        for (uri, payload) in [
            (
                "/v1/chat/completions",
                json!({"model": "qwen3-asr", "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/messages",
                json!({"model": ASR_ID, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/responses",
                json!({"model": "whisper-1", "input": "hi"}),
            ),
        ] {
            let resp = app.clone().oneshot(post_json(uri, payload)).await.unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "uri={uri}");
        }

        // 6. Faulted ASR returns HTTP 503 with sidecar_unavailable + Retry-After: 1
        // while primary /health and primary/LFM3 chat remain 200 OK.
        *asr_fault.lock().unwrap() = Some("asr worker faulted".into());
        let fail_resp = app
            .clone()
            .oneshot(post_multipart(
                "/v1/audio/transcriptions",
                "B1",
                &[
                    ("model", None, None, b"qwen3-asr"),
                    ("file", Some("clip.wav"), Some("audio/wav"), wav),
                ],
            ))
            .await
            .unwrap();
        assert_eq!(fail_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(fail_resp.headers().get(header::RETRY_AFTER).unwrap(), "1");
        let fail_body = json_body(fail_resp).await;
        assert_eq!(fail_body["error"]["code"], "sidecar_unavailable");

        let health_resp = app
            .clone()
            .oneshot(HttpRequest::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(health_resp.status(), StatusCode::OK);

        // Faulted ASR is hidden from /v1/models while primary + LFM3 stay listed.
        let models_after = json_body(
            app.clone()
                .oneshot(HttpRequest::get("/v1/models").body(Body::empty()).unwrap())
                .await
                .unwrap(),
        )
        .await;
        assert!(!models_after["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["role"] == "sidecar_asr"));
    }

    #[tokio::test]
    async fn asr_route_enforces_65mib_cap_and_bounds_concurrent_uploads() {
        struct BlockingAsrBackend {
            started: Arc<tokio::sync::Notify>,
            release: Arc<tokio::sync::Notify>,
        }
        impl TranscriptionBackend for BlockingAsrBackend {
            fn transcribe(
                &self,
                req: audio_transcriptions::TranscriptionRequest,
            ) -> futures::future::BoxFuture<
                'static,
                Result<audio_transcriptions::TranscriptionOutput, GatewayError>,
            > {
                let started = self.started.clone();
                let release = self.release.clone();
                Box::pin(async move {
                    req.stream.publish_chunk("ok");
                    started.notify_one();
                    release.notified().await;
                    Ok(audio_transcriptions::TranscriptionOutput {
                        segments: Vec::new(),
                        text: "ok".into(),
                        language: Some("English".into()),
                        duration_seconds: 1.0,
                        prompt_tokens: 1,
                        output_tokens: 1,
                        truncated: false,
                        finish_reason: "stop".into(),
                        compute_start_ms: Some(1_700_000_001_000),
                        compute_end_ms: Some(1_700_000_001_050),
                    })
                })
            }
        }

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let (p_tx, p_rx) = mpsc::channel(4);
        spawn_echo_worker(p_rx, "from-primary", Arc::new(AtomicUsize::new(0)));
        let asr_entry = SidecarEntry::from_asr_backend(
            "Qwen/Qwen3-ASR-0.6B".into(),
            vec!["qwen3-asr".into()],
            8192,
            512,
            HealthWitness(Arc::new(|| None)),
            None,
            Arc::new(BlockingAsrBackend {
                started: started.clone(),
                release: release.clone(),
            }),
        );
        let sidecar_router = Arc::new(SidecarRouter::new(vec![asr_entry]).unwrap());
        let mut primary_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        primary_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::single(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        primary_profile = primary_profile.with_sidecars(sidecar_router);
        // Primary with media preparer sets max_body_bytes = 256 MiB; ASR route must still cap at 65 MiB.
        let sink = Arc::new(crate::usage::tests::Sink::default());
        let app = router_for_model(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            primary_profile,
        )
        .layer(axum::middleware::from_fn_with_state(
            UsageMiddleware::new(sink.clone()),
            crate::usage::track,
        ));

        // 1. Body exceeding MAX_MULTIPART_BODY_BYTES (65 MiB) is rejected with 413.
        let oversized = vec![b'x'; MAX_MULTIPART_BODY_BYTES + 1];
        let oversized_resp = app
            .clone()
            .oneshot(
                HttpRequest::post("/v1/audio/transcriptions")
                    .header(header::CONTENT_TYPE, "multipart/form-data; boundary=B1")
                    .body(Body::from(oversized))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(oversized_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        // 2. Filling MAX_INFLIGHT_ASR_REQUESTS causes the next concurrent request to fail fast
        //    with HTTP 503 + Retry-After: 1 before buffering.
        let wav = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00";
        // The first delta arrives while the backend is still waiting. Keep
        // the stream open for the admission test, then cancel by dropping it.
        use futures::StreamExt;
        let streaming_request = || post_multipart(
            "/v1/audio/transcriptions",
            "B1",
            &[
                ("model", None, None, b"qwen3-asr"),
                ("file", Some("clip.wav"), Some("audio/wav"), wav),
                ("stream", None, None, b"1"),
            ],
        );
        let mut stream = app.clone().oneshot(streaming_request()).await.unwrap()
            .into_body().into_data_stream();
        let first = stream.next().await.unwrap().unwrap();
        assert!(std::str::from_utf8(&first).unwrap().contains("transcript.text.delta"));
        started.notified().await;
        let mut handles = Vec::new();
        for _ in 1..MAX_INFLIGHT_ASR_REQUESTS {
            let app_c = app.clone();
            let req = post_multipart(
                "/v1/audio/transcriptions",
                "B1",
                &[
                    ("model", None, None, b"qwen3-asr"),
                    ("file", Some("clip.wav"), Some("audio/wav"), wav),
                ],
            );
            handles.push(tokio::spawn(async move {
                app_c.oneshot(req).await.unwrap()
            }));
            started.notified().await;
        }

        let overload_resp = app
            .clone()
            .oneshot(post_multipart(
                "/v1/audio/transcriptions",
                "B1",
                &[
                    ("model", None, None, b"qwen3-asr"),
                    ("file", Some("clip.wav"), Some("audio/wav"), wav),
                ],
            ))
            .await
            .unwrap();
        assert_eq!(overload_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(overload_resp.headers().get(header::RETRY_AFTER).unwrap(), "1");

        // Each pending backend future owns a release handle. A detached
        // transcriber would keep it alive after the HTTP stream disappears.
        let pending = Arc::strong_count(&release);
        drop(stream);
        assert_eq!(Arc::strong_count(&release), pending - 1);
        let replacement = app.clone().oneshot(streaming_request()).await.unwrap();
        assert_eq!(replacement.status(), StatusCode::OK);
        drop(replacement);
        {
            let rows = sink.0.lock().unwrap();
            let streams: Vec<_> = rows.iter().filter(|r| r.stream).collect();
            assert_eq!(streams.len(), 2); // mid-inference and before first body poll
            for row in streams {
                assert_eq!(row.model_requested.as_deref(), Some("qwen3-asr"));
                assert_eq!(row.model_served.as_deref(), Some("Qwen/Qwen3-ASR-0.6B"));
                assert_eq!(row.n_audio, Some(1));
                assert_eq!(row.outcome, "cancelled");
                assert_eq!(row.stop_reason.as_deref(), Some("cancelled"));
                assert!(row.error_class.is_none());
            }
        }
        release.notify_waiters();
        for h in handles {
            assert_eq!(h.await.unwrap().status(), StatusCode::OK);
        }
    }

    #[tokio::test]
    async fn asr_route_survives_downstream_router_merges_and_accepts_over_2mib_uploads() {
        // Reproduces live server `api.app()` mounting (`cuteafd_usage::http::mount_with_live`
        // + `console_gate::Gate::mount`) which merges sub-routers with their own default
        // fallbacks onto `router_for_model`. `/v1/audio/transcriptions` MUST remain a real
        // matched route wrapped by `sidecar::route_middleware` and accept uploads > 2 MiB
        // (Axum's default body limit) up to `MAX_MULTIPART_BODY_BYTES`.
        const PRIMARY_ID: &str = "primary/model";
        const ASR_ID: &str = "Qwen/Qwen3-ASR-0.6B";
        let (p_tx, mut p_rx) = mpsc::channel(8);
        tokio::spawn(async move { while p_rx.recv().await.is_some() {} });

        let calls = Arc::new(AtomicUsize::new(0));
        let asr_entry = SidecarEntry::from_asr_backend(
            ASR_ID.into(),
            vec!["qwen3-asr".into()],
            8192,
            4096,
            HealthWitness(Arc::new(|| None)),
            None,
            Arc::new(FakeAsrBackend {
                calls: calls.clone(),
                truncate: Arc::new(AtomicBool::new(false)),
            }),
        );
        let sidecar_router = Arc::new(SidecarRouter::new(vec![asr_entry]).unwrap());
        let mut primary_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        primary_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::single(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        primary_profile = primary_profile.with_sidecars(sidecar_router);
        let base = router_for_model(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            primary_profile,
        );

        // Simulate `mount_console`: merge a layered sub-router (whose default fallback
        // rejects unauthenticated calls) AND a plain sub-router with Axum's default 404.
        let layered_usage = Router::new()
            .route("/console/usage/summary", axum::routing::get(|| async { StatusCode::OK }))
            .layer(axum::middleware::from_fn(|_req: Request, _next: Next| async {
                StatusCode::UNAUTHORIZED.into_response()
            }));
        let plain_gate = Router::new()
            .route("/console/unlock", axum::routing::get(|| async { StatusCode::OK }));
        let app = base.merge(layered_usage).merge(plain_gate);

        // 3 MiB WAV upload (> Axum's 2 MiB DefaultBodyLimit, well within 64 MiB ASR limit).
        let mut big_wav = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00".to_vec();
        big_wav.resize(3 << 20, 0u8);
        let resp = app
            .oneshot(post_multipart(
                "/v1/audio/transcriptions",
                "B-BIG",
                &[
                    ("model", None, None, b"qwen3-asr"),
                    ("file", Some("big.wav"), Some("audio/wav"), &big_wav),
                ],
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_body(resp).await;
        assert_eq!(body["text"], "transcribed:English:");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    struct StubSpeechBackend {
        calls: Arc<AtomicUsize>,
    }

    impl crate::speech::SpeechBackend for StubSpeechBackend {
        fn synthesize(&self, req: crate::speech::ValidatedSpeechRequest) -> crate::speech::SpeechFuture {
            let calls = self.calls.clone();
            Box::pin(async move {
                if let Some(v) = req.voice.as_deref() {
                    if v == "unknown_voice" {
                        return Err(crate::speech::SpeechError::BadRequest {
                            param: "voice",
                            message: "unknown voice".into(),
                        });
                    }
                }
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(crate::speech::SpeechOutput {
                    pcm_i16: vec![100, -100, 200, -200],
                    sample_rate: crate::speech::SPEECH_SAMPLE_RATE,
                    text_tokens: 4,
                    codec_frames: 2,
                    hit_max_frames: false,
                })
            })
        }
    }

    #[tokio::test]
    async fn tts_sidecar_routes_speech_validates_strict_400_isolates_503_and_merges_models() {
        const TTS_ID: &str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice";

        let primary_calls = Arc::new(AtomicUsize::new(0));
        let lfm3_calls = Arc::new(AtomicUsize::new(0));
        let tts_calls = Arc::new(AtomicUsize::new(0));
        let tts_fault: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        let (p_tx, p_rx) = mpsc::channel(8);
        let (s_tx, s_rx) = mpsc::channel(8);
        spawn_echo_worker(p_rx, "from-primary", primary_calls.clone());
        spawn_echo_worker(s_rx, "from-lfm3", lfm3_calls.clone());

        let lfm3_entry = SidecarEntry::from_native_engine(
            s_tx,
            NativeLimits::new(65_536, 16_384).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ModelProfile::new(LFM3_ID, lfm3_encoding()),
            vec!["lfm3".into()],
            None,
            None,
        );
        let tf = tts_fault.clone();
        let tts_entry = SidecarEntry::from_tts_engine(
            TTS_ID.into(),
            vec!["qwen3-tts".into(), "tts-1".into(), "tts-1-hd".into()],
            HealthWitness(Arc::new(move || tf.lock().unwrap().clone())),
            vec!["vivian".into(), "eric".into(), "dylan".into()],
            vec!["english".into(), "chinese".into()],
            Arc::new(StubSpeechBackend {
                calls: tts_calls.clone(),
            }),
            Some(Arc::new(|| json!({"memory": {"other_bytes": 0}}))),
        );
        let sidecars = Arc::new(SidecarRouter::new(vec![lfm3_entry, tts_entry]).unwrap());
        // Co-resident TTS sidecar must preserve LFM3's shared Responses SessionStore.
        assert!(sidecars.shared_sessions().is_some());

        let mut primary_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        primary_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::official_names(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        primary_profile = primary_profile.with_sidecars(sidecars);
        let app = router_for_model(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            primary_profile,
        );

        // 1. Default response_format=wav returns RIFF WAVE 24kHz mono PCM16.
        let wav_resp = app
            .clone()
            .oneshot(post_json(
                "/v1/audio/speech",
                json!({"model": "tts-1", "input": "Hello world.", "voice": "vivian"}),
            ))
            .await
            .unwrap();
        assert_eq!(wav_resp.status(), StatusCode::OK);
        assert_eq!(wav_resp.headers().get(header::CONTENT_TYPE).unwrap(), "audio/wav");
        let wav_bytes = to_bytes(wav_resp.into_body(), 1 << 20).await.unwrap();
        assert_eq!(&wav_bytes[0..4], b"RIFF");
        assert_eq!(&wav_bytes[8..12], b"WAVE");
        assert_eq!(wav_bytes.len(), 44 + 8);
        assert_eq!(tts_calls.load(Ordering::SeqCst), 1);

        // 2. response_format=pcm returns raw s16le bytes.
        let pcm_resp = app
            .clone()
            .oneshot(post_json(
                "/v1/audio/speech",
                json!({"model": TTS_ID, "input": "Hi", "voice": "vivian", "response_format": "pcm"}),
            ))
            .await
            .unwrap();
        assert_eq!(pcm_resp.status(), StatusCode::OK);
        assert_eq!(pcm_resp.headers().get(header::CONTENT_TYPE).unwrap(), "audio/pcm");
        let pcm_bytes = to_bytes(pcm_resp.into_body(), 1 << 20).await.unwrap();
        assert_eq!(pcm_bytes.len(), 8);
        assert_eq!(tts_calls.load(Ordering::SeqCst), 2);

        for (format, mime) in [("g711_ulaw", "audio/pcmu"), ("g711_alaw", "audio/pcma")] {
            let resp = app.clone().oneshot(post_json(
                "/v1/audio/speech",
                json!({"model": TTS_ID, "input": "Hi", "voice": "vivian", "response_format": format}),
            )).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(resp.headers()[header::CONTENT_TYPE], mime);
            assert_eq!(to_bytes(resp.into_body(), 10).await.unwrap().len(), 2);
        }

        // 3. Strict 400 validation across unsupported formats, speed, empty, >4096, instructions, sse.
        for bad in [
            json!({"model": "qwen3-tts", "input": "Hi", "voice": "vivian", "response_format": "wma"}),
            json!({"model": "qwen3-tts", "input": "Hi", "voice": "vivian", "speed": 0.24}),
            json!({"model": "qwen3-tts", "input": "Hi", "voice": "vivian", "speed": 4.01}),
            json!({"model": "qwen3-tts", "input": "   ", "voice": "vivian"}),
            json!({"model": "qwen3-tts", "input": "x".repeat(4097), "voice": "vivian"}),
            json!({"model": "qwen3-tts", "input": "Hi", "voice": "vivian", "instructions": "whisper"}),
            json!({"model": "qwen3-tts", "input": "Hi", "voice": "vivian", "stream_format": "sse"}),
            json!({"model": "lfm3", "input": "Hi", "voice": "vivian"}),
            json!({"model": PRIMARY_ID, "input": "Hi", "voice": "vivian"}),
        ] {
            let resp = app
                .clone()
                .oneshot(post_json("/v1/audio/speech", bad.clone()))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "expected 400 for {bad}");
            let body = json_body(resp).await;
            assert_eq!(body["error"]["type"], "invalid_request_error");
        }
        assert_eq!(tts_calls.load(Ordering::SeqCst), 4);

        // 3b. Oversized speech body (> SPEECH_MAX_BODY_BYTES) returns JSON 413 consistently
        // at the shared middleware + speech router limit (never Axum plain-text 413).
        let huge_speech = HttpRequest::post("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(format!(
                r#"{{"model":"qwen3-tts","input":"{}"}}"#,
                "x".repeat(crate::speech::SPEECH_MAX_BODY_BYTES + 256)
            )))
            .unwrap();
        let resp_413 = app.clone().oneshot(huge_speech).await.unwrap();
        assert_eq!(resp_413.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body_413 = json_body(resp_413).await;
        assert!(body_413["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains(&crate::speech::SPEECH_MAX_BODY_BYTES.to_string()));

        // 4. Chat/Messages/Responses naming the TTS model MUST return 400 and NEVER invoke primary!
        for (uri, payload) in [
            (
                "/v1/chat/completions",
                json!({"model": "qwen3-tts", "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/messages",
                json!({"model": "tts-1", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/responses",
                json!({"model": TTS_ID, "input": "hi"}),
            ),
        ] {
            let resp = app.clone().oneshot(post_json(uri, payload)).await.unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "expected 400 on {uri}");
        }
        assert_eq!(primary_calls.load(Ordering::SeqCst), 0);

        // 5. /v1/models lists primary, sidecar_llm, and sidecar_tts together.
        let models = json_body(
            app.clone()
                .oneshot(HttpRequest::get("/v1/models").body(Body::empty()).unwrap())
                .await
                .unwrap(),
        )
        .await;
        let data = models["data"].as_array().unwrap();
        assert_eq!(data[0]["role"], "primary");
        for id in [TTS_ID, "qwen3-tts", "tts-1", "tts-1-hd"] {
            let entry = data.iter().find(|m| m["id"] == id).unwrap();
            assert_eq!(entry["role"], "sidecar_tts");
            assert_eq!(entry["capabilities"]["speech"], true);
            assert_eq!(entry["sample_rate"], 24_000);
            let formats = entry["response_formats"].as_array().unwrap();
            assert_eq!(formats.len(), 8);
            for format in ["wav", "pcm", "g711_ulaw", "g711_alaw", "flac", "mp3", "opus", "aac"] {
                assert!(formats.contains(&json!(format)));
                let hz = match format {
                    "g711_ulaw" | "g711_alaw" => 8000,
                    "opus" => 48000,
                    _ => 24000,
                };
                assert_eq!(entry["response_format_sample_rates"][format], hz);
            }
        }

        // 6. Faulted TTS returns 503 sidecar_unavailable while primary /health stays 200 and LLM routes work!
        *tts_fault.lock().unwrap() = Some("tts stream drain fault".into());
        let speech_503 = app
            .clone()
            .oneshot(post_json(
                "/v1/audio/speech",
                json!({"model": "qwen3-tts", "input": "Hi", "voice": "vivian"}),
            ))
            .await
            .unwrap();
        assert_eq!(speech_503.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(speech_503.headers().get(header::RETRY_AFTER).unwrap(), "1");
        let body_503 = json_body(speech_503).await;
        assert_eq!(body_503["error"]["code"], "sidecar_unavailable");

        let health = app
            .clone()
            .oneshot(HttpRequest::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::OK);

        let lfm3_ok = app
            .clone()
            .oneshot(post_json(
                "/v1/chat/completions",
                json!({"model": "lfm3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "thinking": {"type": "disabled"}}),
            ))
            .await
            .unwrap();
        assert_eq!(lfm3_ok.status(), StatusCode::OK);
        assert_eq!(lfm3_calls.load(Ordering::SeqCst), 1);

        let primary_ok = app
            .clone()
            .oneshot(post_json(
                "/v1/chat/completions",
                json!({"model": PRIMARY_ID, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
            ))
            .await
            .unwrap();
        assert_eq!(primary_ok.status(), StatusCode::OK);
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn sidecar_middleware_maps_only_length_limit_to_413_and_stream_errors_to_400() {
        const TTS_ID: &str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice";

        let primary_calls = Arc::new(AtomicUsize::new(0));
        let tts_calls = Arc::new(AtomicUsize::new(0));
        let (p_tx, p_rx) = mpsc::channel(8);
        spawn_echo_worker(p_rx, "from-primary", primary_calls.clone());

        let tts_entry = SidecarEntry::from_tts_engine(
            TTS_ID.into(),
            vec!["qwen3-tts".into()],
            HealthWitness(Arc::new(|| None)),
            vec!["vivian".into()],
            vec!["english".into()],
            Arc::new(StubSpeechBackend {
                calls: tts_calls.clone(),
            }),
            None,
        );
        let sidecars = Arc::new(SidecarRouter::new(vec![tts_entry]).unwrap());
        let primary_profile =
            ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41).with_sidecars(sidecars);
        let app = router_for_model(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            primary_profile,
        );

        // 1. Oversized /v1/audio/speech body (> SPEECH_MAX_BODY_BYTES) -> OpenAI JSON 413.
        let huge = HttpRequest::post("/v1/audio/speech")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(format!(
                r#"{{"model":"qwen3-tts","input":"{}"}}"#,
                "x".repeat(crate::speech::SPEECH_MAX_BODY_BYTES + 64)
            )))
            .unwrap();
        let resp_413 = app.clone().oneshot(huge).await.unwrap();
        assert_eq!(resp_413.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body_413 = json_body(resp_413).await;
        assert!(body_413["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains(&crate::speech::SPEECH_MAX_BODY_BYTES.to_string()));

        // 2. Non-length-limit stream failure before reaching the cap on /v1/audio/speech -> JSON 400 (NOT 413!).
        let broken_speech_body = Body::from_stream(futures::stream::once(async {
            Err::<bytes::Bytes, _>(std::io::Error::new(
                std::io::ErrorKind::ConnectionReset,
                "client reset before body cap",
            ))
        }));
        let resp_speech_err = app
            .clone()
            .oneshot(
                HttpRequest::post("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(broken_speech_body)
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_speech_err.status(), StatusCode::BAD_REQUEST);
        let body_speech_err = json_body(resp_speech_err).await;
        assert_eq!(body_speech_err["error"]["type"], "invalid_request_error");
        assert!(body_speech_err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("failed to read request body for /v1/audio/speech"));

        // 3. Same non-length-limit stream failure on /v1/chat/completions -> JSON 400 (NOT 413!).
        let broken_chat_body = Body::from_stream(futures::stream::once(async {
            Err::<bytes::Bytes, _>(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "truncated request stream",
            ))
        }));
        let resp_chat_err = app
            .clone()
            .oneshot(
                HttpRequest::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(broken_chat_body)
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_chat_err.status(), StatusCode::BAD_REQUEST);
        let body_chat_err = json_body(resp_chat_err).await;
        assert_eq!(body_chat_err["error"]["type"], "invalid_request_error");
        assert!(body_chat_err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("failed to read request body"));

        // 4. Same non-length-limit stream failure on Anthropic /v1/messages ->
        // Anthropic JSON 400 envelope + `request-id` response header.
        let broken_messages_body = Body::from_stream(futures::stream::once(async {
            Err::<bytes::Bytes, _>(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "truncated anthropic request stream",
            ))
        }));
        let resp_msg_err = app
            .oneshot(
                HttpRequest::post("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(broken_messages_body)
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_msg_err.status(), StatusCode::BAD_REQUEST);
        let req_id = resp_msg_err
            .headers()
            .get("request-id")
            .expect("/v1/messages stream error must include request-id header")
            .to_str()
            .unwrap()
            .to_owned();
        assert!(
            req_id.starts_with("req_"),
            "unexpected request-id header value: {req_id:?}"
        );
        let body_msg_err = json_body(resp_msg_err).await;
        assert_eq!(body_msg_err["type"], "error");
        assert_eq!(body_msg_err["error"]["type"], "invalid_request_error");
        assert_eq!(body_msg_err["request_id"], req_id);
        assert!(body_msg_err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("failed to read request body"));
        assert_eq!(tts_calls.load(Ordering::SeqCst), 0);
        assert_eq!(primary_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn tts_route_survives_downstream_router_merges() {
        // Reproduces live server `api.app()` mounting (`cuteafd_usage::http::mount_with_live`
        // + `console_gate::Gate::mount` + `/bench`) which merges sub-routers with their own
        // default fallbacks onto `router_for_model`. `/v1/audio/speech` MUST remain a matched
        // route wrapped by `sidecar::route_middleware` when TTS is enabled, and MUST return
        // HTTP 404 when TTS is NOT enabled (both with no sidecars and with LLM-only sidecars).
        const TTS_ID: &str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice";
        let merge_downstream = |base: Router| {
            let layered_usage = Router::new()
                .route("/console/usage/summary", axum::routing::get(|| async { StatusCode::OK }))
                .layer(axum::middleware::from_fn(|_req: Request, _next: Next| async {
                    StatusCode::UNAUTHORIZED.into_response()
                }));
            let plain_gate = Router::new()
                .route("/console/unlock", axum::routing::get(|| async { StatusCode::OK }));
            base.route("/bench", axum::routing::get(|| async { StatusCode::OK }))
                .merge(layered_usage)
                .merge(plain_gate)
        };

        // 1. With TTS enabled: POST /v1/audio/speech survives downstream merges (wav + pcm).
        let (p_tx, mut p_rx) = mpsc::channel(8);
        tokio::spawn(async move { while p_rx.recv().await.is_some() {} });
        let calls = Arc::new(AtomicUsize::new(0));
        let tts_entry = SidecarEntry::from_tts_engine(
            TTS_ID.into(),
            vec!["qwen3-tts".into(), "tts-1".into()],
            HealthWitness(Arc::new(|| None)),
            vec!["vivian".into(), "ryan".into()],
            vec!["english".into()],
            Arc::new(StubSpeechBackend {
                calls: calls.clone(),
            }),
            None,
        );
        let sidecars = Arc::new(SidecarRouter::new(vec![tts_entry]).unwrap());
        assert!(sidecars.has_tts());
        let mut primary_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        primary_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::single(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        primary_profile = primary_profile.with_sidecars(sidecars);
        let app = merge_downstream(router_for_model(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            primary_profile,
        ));

        let wav_resp = app
            .clone()
            .oneshot(post_json(
                "/v1/audio/speech",
                json!({"model": "qwen3-tts", "input": "Hello after merge.", "voice": "ryan"}),
            ))
            .await
            .unwrap();
        assert_eq!(wav_resp.status(), StatusCode::OK);
        assert_eq!(wav_resp.headers().get(header::CONTENT_TYPE).unwrap(), "audio/wav");
        let wav_bytes = to_bytes(wav_resp.into_body(), 1 << 20).await.unwrap();
        assert_eq!(&wav_bytes[0..4], b"RIFF");
        assert_eq!(&wav_bytes[8..12], b"WAVE");
        assert_eq!(wav_bytes.len(), 44 + 8);

        let pcm_resp = app
            .oneshot(post_json(
                "/v1/audio/speech",
                json!({
                    "model": "qwen3-tts",
                    "input": "PCM after merge.",
                    "voice": "ryan",
                    "response_format": "pcm",
                }),
            ))
            .await
            .unwrap();
        assert_eq!(pcm_resp.status(), StatusCode::OK);
        assert_eq!(pcm_resp.headers().get(header::CONTENT_TYPE).unwrap(), "audio/pcm");
        let pcm_bytes = to_bytes(pcm_resp.into_body(), 1 << 20).await.unwrap();
        assert_eq!(pcm_bytes.len(), 8);
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // 2. Without sidecars at all: POST /v1/audio/speech returns 404.
        let (p_tx_no_sidecar, mut p_rx_no_sidecar) = mpsc::channel(8);
        tokio::spawn(async move { while p_rx_no_sidecar.recv().await.is_some() {} });
        let mut no_sidecar_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        no_sidecar_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::single(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        let app_no_sidecar = merge_downstream(router_for_model(
            p_tx_no_sidecar,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            no_sidecar_profile,
        ));
        let resp_no_sidecar = app_no_sidecar
            .oneshot(post_json(
                "/v1/audio/speech",
                json!({"model": "qwen3-tts", "input": "No TTS configured."}),
            ))
            .await
            .unwrap();
        assert_eq!(resp_no_sidecar.status(), StatusCode::NOT_FOUND);

        // 3. With LLM-only sidecar (no TTS): POST /v1/audio/speech returns 404 both
        // before and after downstream merges.
        let (p_tx_llm, mut p_rx_llm) = mpsc::channel(8);
        tokio::spawn(async move { while p_rx_llm.recv().await.is_some() {} });
        let (s_tx_llm, mut s_rx_llm) = mpsc::channel(8);
        tokio::spawn(async move { while s_rx_llm.recv().await.is_some() {} });
        let lfm3_entry = SidecarEntry::from_native_engine(
            s_tx_llm,
            NativeLimits::new(65_536, 16_384).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ModelProfile::new(LFM3_ID, lfm3_encoding()),
            vec!["lfm3".into()],
            None,
            None,
        );
        let llm_only_sidecars = Arc::new(SidecarRouter::new(vec![lfm3_entry]).unwrap());
        assert!(!llm_only_sidecars.has_tts());
        let mut llm_only_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        llm_only_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::single(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        llm_only_profile = llm_only_profile.with_sidecars(llm_only_sidecars);
        let base_llm_only = router_for_model(
            p_tx_llm,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            llm_only_profile,
        );
        let resp_llm_only_bare = base_llm_only
            .clone()
            .oneshot(post_json(
                "/v1/audio/speech",
                json!({"model": "qwen3-tts", "input": "No TTS sidecar."}),
            ))
            .await
            .unwrap();
        assert_eq!(resp_llm_only_bare.status(), StatusCode::NOT_FOUND);
        let resp_llm_only_merged = merge_downstream(base_llm_only)
            .oneshot(post_json(
                "/v1/audio/speech",
                json!({"model": "qwen3-tts", "input": "No TTS sidecar."}),
            ))
            .await
            .unwrap();
        assert_eq!(resp_llm_only_merged.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn tts_sidecar_auto_wires_realtime_synthesizer_and_streams_pcm_through_middleware() {
        use crate::gateway::{
            audio_chunk_stream_from_receiver, AudioChunk, AudioChunkStream, SynthesisRequest,
            Synthesizer,
        };
        use futures::SinkExt;
        use tokio_tungstenite::tungstenite::Message as WsMsg;

        const TTS_ID: &str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice";

        struct StreamingTtsStub {
            gate: Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
            synth_calls: Arc<AtomicUsize>,
            barge_cancelled: Arc<AtomicBool>,
        }

        impl crate::speech::SpeechBackend for StreamingTtsStub {
            fn synthesize(
                &self,
                _req: crate::speech::ValidatedSpeechRequest,
            ) -> crate::speech::SpeechFuture {
                Box::pin(async {
                    Ok(crate::speech::SpeechOutput {
                        pcm_i16: vec![1, 2, 3, 4],
                        sample_rate: crate::speech::SPEECH_SAMPLE_RATE,
                        text_tokens: 2,
                        codec_frames: 2,
                        hit_max_frames: false,
                    })
                })
            }

            fn synthesize_stream(
                &self,
                _req: crate::speech::ValidatedSpeechRequest,
            ) -> crate::speech::SpeechStreamFuture {
                let gate = self.gate.lock().unwrap().take();
                Box::pin(async move {
                    let (tx, rx) = mpsc::channel(4);
                    tokio::spawn(async move {
                        let _ = tx
                            .send(Ok(crate::speech::SpeechChunk {
                                pcm_i16: vec![1, 2],
                                sample_rate: crate::speech::SPEECH_SAMPLE_RATE,
                                text_tokens: 1,
                                codec_frames: 1,
                                hit_max_frames: false,
                            }))
                            .await;
                        if let Some(g) = gate {
                            let _ = g.await;
                        }
                        let _ = tx
                            .send(Ok(crate::speech::SpeechChunk {
                                pcm_i16: vec![3, 4],
                                sample_rate: crate::speech::SPEECH_SAMPLE_RATE,
                                text_tokens: 1,
                                codec_frames: 1,
                                hit_max_frames: false,
                            }))
                            .await;
                    });
                    Ok(rx)
                })
            }
        }

        impl Synthesizer for StreamingTtsStub {
            fn synthesize_stream(
                &self,
                req: SynthesisRequest,
                mut text_rx: mpsc::Receiver<String>,
                mut cancel: tokio::sync::watch::Receiver<bool>,
            ) -> futures::future::BoxFuture<'static, Result<AudioChunkStream, GatewayError>> {
                let call = self.synth_calls.fetch_add(1, Ordering::SeqCst);
                let barge_cancelled = self.barge_cancelled.clone();
                Box::pin(async move {
                    let (tx, rx) = mpsc::channel(8);
                    tokio::spawn(async move {
                        let mut seq = 0u64;
                        let mut buf = String::new();
                        let mut watch_open = true;
                        loop {
                            let next = tokio::select! {
                                biased;
                                res = cancel.changed(), if watch_open && !*cancel.borrow() => {
                                    match res {
                                        Ok(()) if *cancel.borrow() => {
                                            barge_cancelled.store(true, Ordering::SeqCst);
                                            return;
                                        }
                                        Ok(()) => continue,
                                        Err(_) => {
                                            watch_open = false;
                                            continue;
                                        }
                                    }
                                }
                                item = text_rx.recv() => item,
                            };
                            match next {
                                Some(delta) => {
                                    buf.push_str(&delta);
                                    if buf.contains('.') {
                                        let _ = tx
                                            .send(Ok(AudioChunk {
                                                generation_id: req.generation_id,
                                                seq,
                                                bytes: vec![(call as u8) + 1; 480],
                                                duration_ms: 10,
                                            }))
                                            .await;
                                        seq += 1;
                                        buf.clear();
                                    }
                                }
                                None => {
                                    if !buf.trim().is_empty() && !*cancel.borrow() {
                                        let _ = tx
                                            .send(Ok(AudioChunk {
                                                generation_id: req.generation_id,
                                                seq,
                                                bytes: vec![0x22; 480],
                                                duration_ms: 10,
                                            }))
                                            .await;
                                    }
                                    return;
                                }
                            }
                        }
                    });
                    Ok(audio_chunk_stream_from_receiver(rx, || {}))
                })
            }
        }

        let (gate_tx, gate_rx) = tokio::sync::oneshot::channel();
        let synth_calls = Arc::new(AtomicUsize::new(0));
        let barge_cancelled = Arc::new(AtomicBool::new(false));
        let stub = Arc::new(StreamingTtsStub {
            gate: Mutex::new(Some(gate_rx)),
            synth_calls: synth_calls.clone(),
            barge_cancelled: barge_cancelled.clone(),
        });

        let tts_entry_speech_only = SidecarEntry::from_tts_engine(
            "Qwen/Qwen3-TTS-SpeechOnly".into(),
            vec!["tts-speech-only".into()],
            HealthWitness(Arc::new(|| None)),
            vec!["vivian".into()],
            vec!["english".into()],
            stub.clone(),
            None,
        );
        let tts_entry = SidecarEntry::from_tts_engine(
            TTS_ID.into(),
            vec!["qwen3-tts".into()],
            HealthWitness(Arc::new(|| None)),
            vec!["vivian".into()],
            vec!["english".into()],
            stub.clone(),
            None,
        )
        .with_tts_synthesizer(stub);
        // Verify SidecarRouter::tts_synthesizer() finds the synthesizer on a later
        // TTS entry even when an earlier TTS entry serves only /v1/audio/speech.
        let sidecars = Arc::new(SidecarRouter::new(vec![tts_entry_speech_only, tts_entry]).unwrap());
        assert!(sidecars.tts_synthesizer().is_some());

        // Primary worker emitting a two-sentence reply (turn 1) and a long stalled turn (turn 2 for barge-in).
        let (p_tx, mut p_rx) = mpsc::channel::<NativeRequest>(8);
        let turn_num = Arc::new(AtomicUsize::new(0));
        let turn_num_w = turn_num.clone();
        tokio::spawn(async move {
            while let Some(job) = p_rx.recv().await {
                let n = turn_num_w.fetch_add(1, Ordering::SeqCst);
                let _ = job.events.send(Ok(InferenceChunk::Ready {
                    system_fingerprint: None,
                    prompt_usage: PromptUsage {
                        prompt_tokens: 4,
                        prompt_cache_hit_tokens: 0,
                    },
                }));
                let _ = job.events.send(Ok(InferenceChunk::Text {
                    content: "</think>Sentence one.".into(),
                    content_tokens: 2,
                }));
                if n == 0 {
                    let _ = job.events.send(Ok(InferenceChunk::Text {
                        content: " Sentence two.".into(),
                        content_tokens: 2,
                    }));
                    let _ = job.events.send(Ok(InferenceChunk::Finish {
                        finish_reason: InferenceFinishReason::Stop,
                    }));
                } else {
                    // Keep stream open until client cancels via response.cancel!
                    job.events.closed().await;
                }
            }
        });

        let mut primary_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        primary_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::single(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        primary_profile = primary_profile.with_sidecars(sidecars);
        let app = router_for_model(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            primary_profile,
        );

        // 1. Streaming PCM passes straight through sidecar::route_middleware without buffering!
        let resp = app
            .clone()
            .oneshot(post_json(
                "/v1/audio/speech",
                json!({"model": "qwen3-tts", "input": "One. Two.", "response_format": "pcm"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let mut body = resp.into_body();
        let f0 = tokio::time::timeout(Duration::from_secs(2), async {
            use http_body::Body as _;
            std::future::poll_fn(|cx| std::pin::Pin::new(&mut body).poll_frame(cx)).await
        })
        .await
        .expect("chunk 0 must stream through sidecar middleware before chunk 1 gate opens")
        .unwrap()
        .unwrap()
        .into_data()
        .unwrap();
        assert_eq!(f0.as_ref(), &crate::speech::encode_raw_pcm16_le(&[1, 2]));
        gate_tx.send(()).unwrap();
        let f1 = tokio::time::timeout(Duration::from_secs(5), async {
            use http_body::Body as _;
            std::future::poll_fn(|cx| std::pin::Pin::new(&mut body).poll_frame(cx)).await
        })
        .await
        .expect("chunk 1 must stream promptly after gate release")
        .unwrap()
        .unwrap()
        .into_data()
        .unwrap();
        assert_eq!(f1.as_ref(), &crate::speech::encode_raw_pcm16_le(&[3, 4]));

        // 2. Real `/v1/realtime` WebSocket session synthesizes audio deltas via auto-wired sidecar Synthesizer!
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let url = format!("ws://{addr}/v1/realtime?model={PRIMARY_ID}");
        let (mut ws, _) =
            tokio::time::timeout(Duration::from_secs(5), tokio_tungstenite::connect_async(&url))
                .await
                .expect("realtime websocket connect timed out")
                .unwrap();
        // session.created
        let created: Value = serde_json::from_str(
            &tokio::time::timeout(Duration::from_secs(5), ws.next())
                .await
                .expect("session.created timed out")
                .unwrap()
                .unwrap()
                .into_text()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(created["type"], "session.created");

        // Enable GA audio output modality with OpenAI voice alias.
        ws.send(WsMsg::Text(
            json!({
                "type": "session.update",
                "session": {
                    "output_modalities": ["audio"],
                    "audio": {
                        "input": {"turn_detection": null},
                        "output": {"voice": "alloy", "format": {"type": "audio/pcm", "rate": 24000}}
                    }
                }
            })
            .to_string(),
        ))
        .await
        .unwrap();
        let updated: Value = serde_json::from_str(
            &tokio::time::timeout(Duration::from_secs(5), ws.next())
                .await
                .expect("session.updated timed out")
                .unwrap()
                .unwrap()
                .into_text()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(updated["type"], "session.updated");

        ws.send(WsMsg::Text(
            json!({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Hello realtime TTS!"}]
                }
            })
            .to_string(),
        ))
        .await
        .unwrap();
        // Wait for conversation.item.added + conversation.item.done
        for _ in 0..2 {
            let _ = tokio::time::timeout(Duration::from_secs(5), ws.next())
                .await
                .expect("conversation.item event timed out")
                .unwrap()
                .unwrap();
        }

        ws.send(WsMsg::Text(json!({"type": "response.create"}).to_string()))
            .await
            .unwrap();

        let mut audio_deltas = 0usize;
        let mut got_done = false;
        while let Some(Ok(WsMsg::Text(txt))) =
            tokio::time::timeout(Duration::from_secs(5), ws.next())
                .await
                .unwrap()
        {
            let ev: Value = serde_json::from_str(&txt).unwrap();
            match ev["type"].as_str() {
                Some("response.output_audio.delta") => audio_deltas += 1,
                Some("response.done") => {
                    assert_eq!(
                        ev["response"]["status"], "completed",
                        "unexpected response.done: {ev}"
                    );
                    got_done = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(got_done);
        assert_eq!(
            audio_deltas, 2,
            "multi-sentence realtime response must stream 2 audio delta chunks"
        );
        assert_eq!(synth_calls.load(Ordering::SeqCst), 1);

        // 3. Barge-in `response.cancel` cancels the in-flight sidecar synthesizer cleanly!
        ws.send(WsMsg::Text(json!({"type": "response.create"}).to_string()))
            .await
            .unwrap();
        // Wait for the first audio delta of turn 2 before sending response.cancel.
        while let Some(Ok(WsMsg::Text(txt))) =
            tokio::time::timeout(Duration::from_secs(5), ws.next())
                .await
                .unwrap()
        {
            let ev: Value = serde_json::from_str(&txt).unwrap();
            if ev["type"] == "response.output_audio.delta" {
                break;
            }
        }
        ws.send(WsMsg::Text(json!({"type": "response.cancel"}).to_string()))
            .await
            .unwrap();
        let mut got_cancelled = false;
        while let Some(Ok(WsMsg::Text(txt))) =
            tokio::time::timeout(Duration::from_secs(5), ws.next())
                .await
                .unwrap()
        {
            let ev: Value = serde_json::from_str(&txt).unwrap();
            if ev["type"] == "response.done" {
                assert_eq!(ev["response"]["status"], "cancelled");
                got_cancelled = true;
                break;
            }
        }
        assert!(got_cancelled);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !barge_cancelled.load(Ordering::SeqCst) {
            assert!(std::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        server.abort();

        // 4. Without TTS sidecar, `/v1/realtime` refuses `output_modalities: ["audio"]` cleanly.
        let (p_tx_off, mut p_rx_off) = mpsc::channel::<NativeRequest>(4);
        tokio::spawn(async move { while p_rx_off.recv().await.is_some() {} });
        let mut off_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        off_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::single(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        let app_off = router_for_model(
            p_tx_off,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            off_profile,
        );
        let listener_off = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_off = listener_off.local_addr().unwrap();
        let server_off = tokio::spawn(async move {
            let _ = axum::serve(listener_off, app_off).await;
        });
        let (mut ws_off, _) = tokio::time::timeout(
            Duration::from_secs(5),
            tokio_tungstenite::connect_async(&format!("ws://{addr_off}/v1/realtime?model={PRIMARY_ID}")),
        )
        .await
        .expect("off-mode realtime connect timed out")
        .unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(5), ws_off.next())
            .await
            .expect("off-mode session.created timed out")
            .unwrap()
            .unwrap();
        ws_off
            .send(WsMsg::Text(
                json!({
                    "type": "session.update",
                    "session": {"output_modalities": ["audio"]}
                })
                .to_string(),
            ))
            .await
            .unwrap();
        let err_ev: Value = serde_json::from_str(
            &tokio::time::timeout(Duration::from_secs(5), ws_off.next())
                .await
                .expect("off-mode error event timed out")
                .unwrap()
                .unwrap()
                .into_text()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(err_ev["type"], "error");
        assert!(err_ev["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("no Synthesizer configured"));
        server_off.abort();
    }

    #[tokio::test]
    async fn elastic_unavailable_maps_to_503_on_anthropic_messages_while_ordinary_overload_stays_529() {
        use crate::openai::NativeFailure;

        let (p_tx, mut p_rx) = mpsc::channel(8);
        tokio::spawn(async move { while p_rx.recv().await.is_some() {} });

        // Sidecar worker replies with ElasticUnavailable when prompt contains "elastic",
        // and ordinary non-elastic Unavailable otherwise.
        let (s_tx, mut s_rx) = mpsc::channel::<NativeRequest>(8);
        tokio::spawn(async move {
            while let Some(req) = s_rx.recv().await {
                if req.prompt.contains("elastic") {
                    let _ = req.events.send(Err(NativeFailure::ElasticUnavailable(
                        "LFM3 elastic sidecar stage wake timed out after 2000 ms".into(),
                    )));
                } else {
                    let _ = req.events.send(Err(NativeFailure::Unavailable(
                        "ordinary sidecar queue overloaded".into(),
                    )));
                }
            }
        });

        let sidecar_entry = SidecarEntry::from_native_engine(
            s_tx,
            NativeLimits::new(65_536, 16_384).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ModelProfile::new(LFM3_ID, lfm3_encoding()),
            vec!["lfm3".into()],
            None,
            None,
        );
        let sidecars = Arc::new(SidecarRouter::new(vec![sidecar_entry]).unwrap());

        let mut primary_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        primary_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::official_names(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        primary_profile = primary_profile.with_sidecars(sidecars);
        let app = router_for_model_with_sessions(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            primary_profile,
            None,
        );

        // 1. Healthy elastic sidecar wake timeout on Anthropic `/v1/messages` -> HTTP 503
        //    with Anthropic error JSON body, `request-id`, and `Retry-After: 1`.
        let elastic_resp = app
            .clone()
            .oneshot(post_json(
                "/v1/messages",
                json!({
                    "model": "lfm3",
                    "max_tokens": 8,
                    "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": "trigger elastic wake timeout"}]
                }),
            ))
            .await
            .unwrap();
        assert_eq!(elastic_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            elastic_resp
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("1")
        );
        assert!(elastic_resp.headers().contains_key("request-id"));
        let elastic_body = json_body(elastic_resp).await;
        assert_eq!(elastic_body["type"], "error");
        assert_eq!(elastic_body["error"]["type"], "overloaded_error");
        assert!(
            elastic_body["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("stage wake timed out"),
            "unexpected elastic error body: {elastic_body}"
        );
        assert!(elastic_body["request_id"].as_str().unwrap_or("").starts_with("req_"));

        // 2. Ordinary non-elastic `NativeFailure::Unavailable` on `/v1/messages` -> stays HTTP 529!
        let overload_resp = app
            .clone()
            .oneshot(post_json(
                "/v1/messages",
                json!({
                    "model": "lfm3",
                    "max_tokens": 8,
                    "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": "ordinary overload check"}]
                }),
            ))
            .await
            .unwrap();
        assert_eq!(overload_resp.status(), StatusCode::from_u16(529).unwrap());
        let overload_body = json_body(overload_resp).await;
        assert_eq!(overload_body["type"], "error");
        assert_eq!(overload_body["error"]["type"], "overloaded_error");
        assert!(
            overload_body["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("ordinary sidecar queue overloaded"),
            "unexpected ordinary overload body: {overload_body}"
        );

        // 3. OpenAI `/v1/chat/completions` elastic wake timeout also returns 503 + Retry-After: 1.
        let chat_resp = app
            .oneshot(post_json(
                "/v1/chat/completions",
                json!({
                    "model": "lfm3",
                    "max_tokens": 8,
                    "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": "trigger elastic wake timeout"}]
                }),
            ))
            .await
            .unwrap();
        assert_eq!(chat_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            chat_resp
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("1")
        );
    }

    #[tokio::test]
    async fn anthropic_streaming_resolves_delayed_cold_wake_before_200_sse_without_waiting_for_first_token() {
        use crate::openai::{InferenceChunk, NativeFailure, PromptUsage};
        use futures::StreamExt;

        let (p_tx, mut p_rx) = mpsc::channel(8);
        tokio::spawn(async move { while p_rx.recv().await.is_some() {} });

        // Gate controlling when post-Ready preemption fires (proves HTTP 200 SSE commits
        // immediately on `Ready` without waiting for any generated token, and that a later
        // preemption still arrives on the SSE error path).
        let (preempt_tx, preempt_rx) = tokio::sync::oneshot::channel::<()>();
        let preempt_rx = Arc::new(Mutex::new(Some(preempt_rx)));

        let (s_tx, mut s_rx) = mpsc::channel::<NativeRequest>(8);
        let preempt_rx_worker = Arc::clone(&preempt_rx);
        tokio::spawn(async move {
            while let Some(req) = s_rx.recv().await {
                if req.prompt.contains("delayed-wake-timeout") {
                    // Simulate slow cold wake that times out asynchronously before `Ready`.
                    tokio::time::sleep(Duration::from_millis(35)).await;
                    let _ = req.events.send(Err(NativeFailure::ElasticUnavailable(
                        "LFM3 elastic sidecar stage wake timed out after 2000 ms".into(),
                    )));
                } else if req.prompt.contains("delayed-ordinary-overload") {
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    let _ = req.events.send(Err(NativeFailure::Unavailable(
                        "ordinary sidecar queue overloaded".into(),
                    )));
                } else if req.prompt.contains("wake-then-preempt") {
                    // Delayed cold wake succeeds -> sends `Ready` (NO generated token yet!),
                    // then waits for test handshake before emitting a post-commit preemption.
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    let _ = req.events.send(Ok(InferenceChunk::Ready {
                        system_fingerprint: None,
                        prompt_usage: PromptUsage {
                            prompt_tokens: 17,
                            prompt_cache_hit_tokens: 0,
                        },
                    }));
                    let gate = preempt_rx_worker.lock().unwrap().take();
                    if let Some(rx) = gate {
                        let _ = rx.await;
                    }
                    let _ = req.events.send(Err(NativeFailure::ElasticUnavailable(
                        "LFM3 elastic sidecar evicted mid-decode under urgent primary KV pressure"
                            .into(),
                    )));
                }
            }
        });

        let sidecar_entry = SidecarEntry::from_native_engine(
            s_tx,
            NativeLimits::new(65_536, 16_384).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ModelProfile::new(LFM3_ID, lfm3_encoding()),
            vec!["lfm3".into()],
            None,
            None,
        );
        let sidecars = Arc::new(SidecarRouter::new(vec![sidecar_entry]).unwrap());

        let mut primary_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        primary_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::official_names(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        primary_profile = primary_profile.with_sidecars(sidecars);
        let app = router_for_model_with_sessions(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            primary_profile,
            None,
        );

        // 1. Streaming Anthropic `/v1/messages` with a DELAYED cold-wake failure BEFORE `Ready`:
        //    MUST still return HTTP 503 + `Retry-After: 1` + `request-id` + Anthropic JSON error
        //    (never committing HTTP 200 SSE prematurely!).
        let delayed_fail = app
            .clone()
            .oneshot(post_json(
                "/v1/messages",
                json!({
                    "model": "lfm3",
                    "stream": true,
                    "max_tokens": 8,
                    "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": "delayed-wake-timeout"}]
                }),
            ))
            .await
            .unwrap();
        assert_eq!(delayed_fail.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            delayed_fail
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("1")
        );
        assert!(delayed_fail.headers().contains_key("request-id"));
        let delayed_body = json_body(delayed_fail).await;
        assert_eq!(delayed_body["type"], "error");
        assert_eq!(delayed_body["error"]["type"], "overloaded_error");
        assert!(
            delayed_body["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("stage wake timed out"),
            "unexpected delayed streaming error body: {delayed_body}"
        );
        assert!(delayed_body["request_id"].as_str().unwrap_or("").starts_with("req_"));

        // 2. Streaming Anthropic `/v1/messages` with DELAYED ordinary overload -> stays HTTP 529.
        let delayed_529 = app
            .clone()
            .oneshot(post_json(
                "/v1/messages",
                json!({
                    "model": "lfm3",
                    "stream": true,
                    "max_tokens": 8,
                    "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": "delayed-ordinary-overload"}]
                }),
            ))
            .await
            .unwrap();
        assert_eq!(delayed_529.status(), StatusCode::from_u16(529).unwrap());

        // 3. Streaming OpenAI `/v1/chat/completions` with DELAYED wake failure -> HTTP 503 + Retry-After: 1.
        let delayed_chat = app
            .clone()
            .oneshot(post_json(
                "/v1/chat/completions",
                json!({
                    "model": "lfm3",
                    "stream": true,
                    "max_tokens": 8,
                    "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": "delayed-wake-timeout"}]
                }),
            ))
            .await
            .unwrap();
        assert_eq!(delayed_chat.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            delayed_chat
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("1")
        );

        // 4. Streaming Anthropic `/v1/messages` where cold wake succeeds (`Ready`) with NO token
        //    emitted yet: HTTP 200 SSE headers + `message_start` + `ping` MUST arrive immediately
        //    without waiting for the first generated token, AND a subsequent post-commit
        //    preemption MUST be delivered as an SSE `event: error` frame.
        let stream_resp = tokio::time::timeout(
            Duration::from_secs(2),
            app.oneshot(post_json(
                "/v1/messages",
                json!({
                    "model": "lfm3",
                    "stream": true,
                    "max_tokens": 8,
                    "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": "wake-then-preempt"}]
                }),
            )),
        )
        .await
        .expect("SSE headers must resolve on Ready without waiting for first generated token")
        .unwrap();
        assert_eq!(stream_resp.status(), StatusCode::OK);
        assert!(stream_resp.headers().contains_key("request-id"));
        let mut body_stream = stream_resp.into_body().into_data_stream();

        let mut opening = String::new();
        for expected in ["message_start", "ping"] {
            let chunk = tokio::time::timeout(Duration::from_secs(2), body_stream.next())
                .await
                .unwrap_or_else(|_| panic!("timed out waiting for {expected} before first token"))
                .expect("stream ended before opening SSE frames")
                .unwrap();
            let text = String::from_utf8_lossy(&chunk);
            assert!(
                text.contains(expected),
                "expected {expected} SSE frame, got: {text:?}"
            );
            opening.push_str(&text);
        }
        assert!(
            opening.contains("\"input_tokens\":17"),
            "message_start must carry prompt input_tokens from Ready: {opening}"
        );

        // Now trigger post-commit preemption while SSE stream is open.
        preempt_tx.send(()).unwrap();
        let mut tail = String::new();
        while let Some(chunk) =
            tokio::time::timeout(Duration::from_secs(2), body_stream.next())
                .await
                .expect("timed out waiting for post-commit SSE error")
        {
            tail.push_str(&String::from_utf8_lossy(&chunk.unwrap()));
        }
        assert!(
            tail.contains("event: error")
                && tail.contains("\"overloaded_error\"")
                && tail.contains("evicted mid-decode"),
            "post-commit preemption must emit Anthropic SSE error event, got: {tail:?}"
        );
    }

    #[tokio::test]
    async fn sidecar_transcriber_direct_options_cancellation_timeout_and_fault_isolation() {
        use futures::StreamExt;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        const ASR_ID: &str = "Qwen/Qwen3-ASR-0.6B";

        struct RecordingAsrBackend {
            seen: Arc<Mutex<Vec<audio_transcriptions::TranscriptionRequest>>>,
            block_until: Option<Arc<tokio::sync::Notify>>,
            dropped: Arc<AtomicUsize>,
            fail_overloaded: Arc<AtomicBool>,
        }

        struct DropWatch(Arc<AtomicUsize>);
        impl Drop for DropWatch {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        impl TranscriptionBackend for RecordingAsrBackend {
            fn transcribe(
                &self,
                req: audio_transcriptions::TranscriptionRequest,
            ) -> futures::future::BoxFuture<
                'static,
                Result<audio_transcriptions::TranscriptionOutput, GatewayError>,
            > {
                let seen = Arc::clone(&self.seen);
                let block = self.block_until.clone();
                let dropped = Arc::clone(&self.dropped);
                let fail_overloaded = self.fail_overloaded.load(Ordering::SeqCst);
                Box::pin(async move {
                    let _drop = DropWatch(dropped);
                    seen.lock().unwrap().push(req.clone());
                    if let Some(notify) = block {
                        notify.notified().await;
                    }
                    if fail_overloaded {
                        return Err(GatewayError::new(
                            ErrorKind::Overloaded,
                            "worker crashed",
                        ));
                    }
                    // Verify WAV header parses cleanly through the real 16 kHz resampler!
                    let pcm_16k = cuteafd_loader_io::media::audio::decode_asr_16k(
                        &req.audio_bytes,
                        req.format,
                        cuteafd_loader_io::media::audio::AudioDecodeLimits::default(),
                    )
                    .map_err(|e| GatewayError::invalid(e.to_string()))?;
                    Ok(audio_transcriptions::TranscriptionOutput {
                        segments: Vec::new(),
                        text: format!(
                            "samples={}:lang={}:prompt={}",
                            pcm_16k.len(),
                            req.language.as_deref().unwrap_or("auto"),
                            req.prompt.as_deref().unwrap_or("")
                        ),
                        language: req.language,
                        duration_seconds: pcm_16k.len() as f64 / 16_000.0,
                        prompt_tokens: 20,
                        output_tokens: 4,
                        truncated: false,
                        finish_reason: "stop".into(),
                        compute_start_ms: None,
                        compute_end_ms: None,
                    })
                })
            }
        }

        let fault = Arc::new(Mutex::new(None::<String>));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let dropped = Arc::new(AtomicUsize::new(0));
        let fail_overloaded = Arc::new(AtomicBool::new(false));
        let f = fault.clone();

        let (s_tx, mut s_rx) = mpsc::channel(4);
        tokio::spawn(async move { while s_rx.recv().await.is_some() {} });
        let lfm3_entry = SidecarEntry::from_native_engine(
            s_tx,
            NativeLimits::new(65_536, 16_384).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ModelProfile::new(LFM3_ID, lfm3_encoding()),
            vec!["lfm3".into()],
            None,
            None,
        );
        let asr_entry = SidecarEntry::from_asr_backend(
            ASR_ID.into(),
            vec!["qwen3-asr".into()],
            8192,
            512,
            HealthWitness(Arc::new(move || f.lock().unwrap().clone())),
            None,
            Arc::new(RecordingAsrBackend {
                seen: seen.clone(),
                block_until: None,
                dropped: dropped.clone(),
                fail_overloaded: fail_overloaded.clone(),
            }),
        );

        // Router with NO ASR sidecar returns None for realtime_transcriber.
        let llm_only = Arc::new(SidecarRouter::new(vec![lfm3_entry.clone()]).unwrap());
        assert!(llm_only.realtime_transcriber(None, true).is_none());

        let router = Arc::new(SidecarRouter::new(vec![lfm3_entry, asr_entry]).unwrap());
        let transcriber = router
            .realtime_transcriber(None, true)
            .expect("ASR sidecar must build realtime Transcriber");

        // 1. 24 kHz PCM16 (0.25 s = 6,000 samples -> 4,000 samples @ 16 kHz) with whisper-1 fallback + language/prompt + usage token preservation.
        let usage_sink = Arc::new(crate::usage::tests::Sink::default());
        let usage_parent = UsageHandle::new(
            crate::usage::Record {
                rid: "ws_conn_1".into(),
                ts_ms: 0,
                protocol: "realtime_session".into(),
                ..Default::default()
            },
            usage_sink.clone(),
        );
        let usage_child = usage_parent.child("audio_transcriptions");
        usage_child.session("sess_direct_1".into(), "explicit");
        let pcm_24k = vec![0x10u8, 0x04].repeat(6_000);
        let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let mut stream = transcriber
            .transcribe_stream(RealtimeTranscriptionRequest {
                item_id: "item_24k".into(),
                format: "pcm16".into(),
                audio: pcm_24k,
                model: Some("whisper-1".into()),
                language: Some("en".into()),
                prompt: Some("CuteAFD".into()),
                cancel: cancel_rx,
                usage: Some(usage_child),
            })
            .await
            .unwrap();
        let ev = stream.next().await.unwrap().unwrap();
        assert_eq!(
            ev,
            TranscriptEvent::Completed {
                text: "samples=4000:lang=en:prompt=CuteAFD".into(),
                language: Some("en".into()),
                truncated: false,
            }
        );
        assert!(stream.next().await.is_none());
        {
            let rows = usage_sink.0.lock().unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].protocol, "audio_transcriptions");
            assert_eq!(rows[0].model_requested.as_deref(), Some("whisper-1"));
            assert_eq!(rows[0].model_served.as_deref(), Some(ASR_ID));
            assert_eq!(rows[0].tokens_in, Some(20));
            assert_eq!(rows[0].tokens_out, Some(4));
            assert_eq!(rows[0].n_audio, Some(1));
            assert_eq!(rows[0].session_id.as_deref(), Some("sess_direct_1"));
            assert_eq!(rows[0].stop_reason.as_deref(), Some("stop"));
            assert_eq!(rows[0].outcome, "ok");
        }

        // 1b. Empty and sub-minimum (<10 ms) clips complete cleanly with "" without invoking the GPU backend.
        let calls_before_empty = seen.lock().unwrap().len();
        for (item_id, fmt, audio) in [
            ("item_empty_24k", "pcm16", vec![]),
            ("item_short_24k", "pcm16", vec![0u8; 200 * 2]),
            ("item_empty_ulaw", "g711_ulaw", vec![]),
            ("item_short_ulaw", "g711_ulaw", vec![0x80u8; 40]),
        ] {
            let (_ce, cancel_empty) = tokio::sync::watch::channel(false);
            let u_empty = usage_parent.child("audio_transcriptions");
            let mut s_empty = transcriber
                .transcribe_stream(RealtimeTranscriptionRequest {
                    item_id: item_id.into(),
                    format: fmt.into(),
                    audio,
                    model: Some("qwen3-asr".into()),
                    language: Some("en".into()),
                    prompt: None,
                    cancel: cancel_empty,
                    usage: Some(u_empty),
                })
                .await
                .unwrap();
            assert_eq!(
                s_empty.next().await.unwrap().unwrap(),
                TranscriptEvent::Completed {
                    text: String::new(),
                    language: Some("en".into()),
                    truncated: false,
                },
                "empty/short clip {item_id} must return empty transcript cleanly"
            );
            assert!(s_empty.next().await.is_none());
        }
        assert_eq!(
            seen.lock().unwrap().len(),
            calls_before_empty,
            "empty/sub-minimum clips must short-circuit without calling the ASR backend"
        );
        // Odd-byte PCM16 still fails closed with InvalidRequest.
        let (_co, cancel_odd) = tokio::sync::watch::channel(false);
        assert_eq!(
            transcriber
                .transcribe_stream(RealtimeTranscriptionRequest {
                    item_id: "item_odd".into(),
                    format: "pcm16".into(),
                    audio: vec![1, 2, 3],
                    model: Some("qwen3-asr".into()),
                    language: None,
                    prompt: None,
                    cancel: cancel_odd,
                    usage: None,
                })
                .await
                .err()
                .expect("odd-byte PCM16 must still fail closed")
                .kind,
            ErrorKind::InvalidRequest
        );

        // 2. 16 kHz PCM16 (0.25 s = 4,000 samples -> identity 4,000 samples @ 16 kHz) with model=None.
        let pcm_16k = vec![0x20u8, 0x02].repeat(4_000);
        let (_c2, cancel_rx2) = tokio::sync::watch::channel(false);
        let mut stream_16k = transcriber
            .transcribe_stream(RealtimeTranscriptionRequest {
                item_id: "item_16k".into(),
                format: "pcm16_16k".into(),
                audio: pcm_16k,
                model: None,
                language: None,
                prompt: None,
                cancel: cancel_rx2,
                usage: None,
            })
            .await
            .unwrap();
        let ev16 = stream_16k.next().await.unwrap().unwrap();
        assert_eq!(
            ev16,
            TranscriptEvent::Completed {
                text: "samples=4000:lang=auto:prompt=".into(),
                language: None,
                truncated: false,
            }
        );

        // 3. Passing a non-ASR sidecar model ("lfm3") fails closed with InvalidRequest.
        let (_c3, cancel_rx3) = tokio::sync::watch::channel(false);
        let err_wrong_role = transcriber
            .transcribe_stream(RealtimeTranscriptionRequest {
                item_id: "item_bad_role".into(),
                format: "pcm16".into(),
                audio: vec![0u8; 960],
                model: Some("lfm3".into()),
                language: None,
                prompt: None,
                cancel: cancel_rx3,
                usage: None,
            })
            .await
            .err()
            .expect("non-ASR sidecar must be rejected");
        assert_eq!(err_wrong_role.kind, ErrorKind::InvalidRequest);

        // 4. With accept_any_model=false, unregistered model names fail closed.
        let strict = SidecarTranscriber::new(Arc::clone(&router), None, false);
        let (_c4, cancel_rx4) = tokio::sync::watch::channel(false);
        let err_unknown = strict
            .transcribe_stream(RealtimeTranscriptionRequest {
                item_id: "item_unknown".into(),
                format: "pcm16".into(),
                audio: vec![0u8; 960],
                model: Some("whisper-1".into()),
                language: None,
                prompt: None,
                cancel: cancel_rx4,
                usage: None,
            })
            .await
            .err()
            .expect("unknown model must fail when accept_any_model=false");
        assert_eq!(err_unknown.kind, ErrorKind::InvalidRequest);

        // 5. Benchmark TurnGate blocks transcription cleanly with Overloaded + benchmark_active.
        let gated = SidecarTranscriber::new(
            Arc::clone(&router),
            Some(Arc::new(|| Some(15))),
            true,
        );
        let (_c5, cancel_rx5) = tokio::sync::watch::channel(false);
        let err_gate = gated
            .transcribe_stream(RealtimeTranscriptionRequest {
                item_id: "item_gate".into(),
                format: "pcm16".into(),
                audio: vec![0u8; 960],
                model: Some("qwen3-asr".into()),
                language: None,
                prompt: None,
                cancel: cancel_rx5,
                usage: None,
            })
            .await
            .err()
            .expect("active benchmark gate must refuse transcription");
        assert_eq!(err_gate.kind, ErrorKind::Overloaded);
        assert_eq!(err_gate.code.as_deref(), Some("benchmark_active"));

        // 6. Faulted ASR sidecar returns Overloaded + sidecar_unavailable.
        *fault.lock().unwrap() = Some("asr cuda fault".into());
        let (_c6, cancel_rx6) = tokio::sync::watch::channel(false);
        let err_fault = transcriber
            .transcribe_stream(RealtimeTranscriptionRequest {
                item_id: "item_fault".into(),
                format: "pcm16".into(),
                audio: vec![0u8; 960],
                model: Some("qwen3-asr".into()),
                language: None,
                prompt: None,
                cancel: cancel_rx6,
                usage: None,
            })
            .await
            .err()
            .expect("faulted ASR must fail closed");
        assert_eq!(err_fault.kind, ErrorKind::Overloaded);
        assert_eq!(err_fault.code.as_deref(), Some("sidecar_unavailable"));
        *fault.lock().unwrap() = None;

        // 7. Cancellation and timeout drop the underlying backend future immediately!
        let gate_notify = Arc::new(tokio::sync::Notify::new());
        let cancel_drops = Arc::new(AtomicUsize::new(0));
        let blocking_entry = SidecarEntry::from_asr_backend(
            ASR_ID.into(),
            vec!["qwen3-asr".into()],
            8192,
            512,
            HealthWitness(Arc::new(|| None)),
            None,
            Arc::new(RecordingAsrBackend {
                seen: Arc::new(Mutex::new(Vec::new())),
                block_until: Some(gate_notify.clone()),
                dropped: cancel_drops.clone(),
                fail_overloaded: Arc::new(AtomicBool::new(false)),
            }),
        );
        let blocking_router = Arc::new(SidecarRouter::new(vec![blocking_entry]).unwrap());
        let blocking_transcriber =
            SidecarTranscriber::new(blocking_router, None, true).with_timeout(Duration::from_millis(40));

        // 7a. Explicit cancel flips -> future drops immediately, stream closes cleanly.
        let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let mut cancel_stream = blocking_transcriber
            .transcribe_stream(RealtimeTranscriptionRequest {
                item_id: "item_cancel".into(),
                format: "pcm16".into(),
                audio: vec![0u8; 960],
                model: None,
                language: None,
                prompt: None,
                cancel: cancel_rx,
                usage: None,
            })
            .await
            .unwrap();
        let next_handle = tokio::spawn(async move { cancel_stream.next().await });
        tokio::time::sleep(Duration::from_millis(10)).await;
        cancel_tx.send(true).unwrap();
        assert!(next_handle.await.unwrap().is_none());
        assert_eq!(cancel_drops.load(Ordering::SeqCst), 1);

        // 7b. Timeout fires -> future drops immediately, stream returns transcription_timeout.
        let (_keep_tx, timeout_rx) = tokio::sync::watch::channel(false);
        let mut timeout_stream = blocking_transcriber
            .transcribe_stream(RealtimeTranscriptionRequest {
                item_id: "item_timeout".into(),
                format: "pcm16".into(),
                audio: vec![0u8; 960],
                model: None,
                language: None,
                prompt: None,
                cancel: timeout_rx,
                usage: None,
            })
            .await
            .unwrap();
        let timeout_err = timeout_stream
            .next()
            .await
            .unwrap()
            .expect_err("expected timeout error");
        assert_eq!(timeout_err.kind, ErrorKind::Overloaded);
        assert_eq!(timeout_err.code.as_deref(), Some("transcription_timeout"));
        assert_eq!(cancel_drops.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn realtime_websocket_uses_in_process_asr_sidecar_with_zero_http_loopback() {
        use base64::{engine::general_purpose::STANDARD, Engine};
        use futures::{SinkExt, StreamExt};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio_tungstenite::tungstenite::Message;
        const ASR_ID: &str = "Qwen/Qwen3-ASR-0.6B";

        struct RealtimeFakeAsr {
            calls: Arc<AtomicUsize>,
        }
        impl TranscriptionBackend for RealtimeFakeAsr {
            fn transcribe(
                &self,
                req: audio_transcriptions::TranscriptionRequest,
            ) -> futures::future::BoxFuture<
                'static,
                Result<audio_transcriptions::TranscriptionOutput, GatewayError>,
            > {
                let calls = Arc::clone(&self.calls);
                Box::pin(async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    let pcm_16k = cuteafd_loader_io::media::audio::decode_asr_16k(
                        &req.audio_bytes,
                        req.format,
                        cuteafd_loader_io::media::audio::AudioDecodeLimits::default(),
                    )
                    .map_err(|e| GatewayError::invalid(e.to_string()))?;
                    Ok(audio_transcriptions::TranscriptionOutput {
                        segments: Vec::new(),
                        text: format!(
                            "heard {} samples ({})",
                            pcm_16k.len(),
                            req.language.as_deref().unwrap_or("auto")
                        ),
                        language: req.language,
                        duration_seconds: pcm_16k.len() as f64 / 16_000.0,
                        prompt_tokens: 16,
                        output_tokens: 4,
                        truncated: false,
                        finish_reason: "stop".into(),
                        compute_start_ms: None,
                        compute_end_ms: None,
                    })
                })
            }
        }

        // Primary mock engine echoing back the transcribed user message text!
        let (p_tx, mut p_rx) = mpsc::channel::<NativeRequest>(8);
        let seen_prompts = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_clone = Arc::clone(&seen_prompts);
        tokio::spawn(async move {
            while let Some(req) = p_rx.recv().await {
                seen_clone.lock().unwrap().push(req.prompt.clone());
                let _ = req.events.send(Ok(InferenceChunk::Ready {
                    system_fingerprint: None,
                    prompt_usage: PromptUsage {
                        prompt_tokens: 10,
                        prompt_cache_hit_tokens: 0,
                    },
                }));
                let _ = req.events.send(Ok(InferenceChunk::Text {
                    content: "ack".into(),
                    content_tokens: 1,
                }));
                let _ = req.events.send(Ok(InferenceChunk::Finish {
                    finish_reason: InferenceFinishReason::Stop,
                }));
            }
        });

        let asr_calls = Arc::new(AtomicUsize::new(0));
        let asr_entry = SidecarEntry::from_asr_backend(
            ASR_ID.into(),
            vec!["qwen3-asr".into()],
            8192,
            512,
            HealthWitness(Arc::new(|| None)),
            Some(Arc::new(|| json!({"memory": {"other_bytes": 0}}))),
            Arc::new(RealtimeFakeAsr {
                calls: Arc::clone(&asr_calls),
            }),
        );
        let sidecar_router = Arc::new(SidecarRouter::new(vec![asr_entry]).unwrap());

        let mut profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::official_names(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: sidecar_router.realtime_transcriber(None, true),
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        profile = profile.with_sidecars(sidecar_router);

        let usage_sink = Arc::new(crate::usage::tests::Sink::default());
        let app = router_for_model(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            profile,
        )
        .layer(axum::middleware::from_fn_with_state(
            crate::usage::Middleware::new(usage_sink.clone()),
            crate::usage::track,
        ));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let url = format!("ws://{addr}/v1/realtime?model={PRIMARY_ID}");
        let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();

        async fn recv_json(
            ws: &mut tokio_tungstenite::WebSocketStream<
                tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
            >,
        ) -> Value {
            while let Some(Ok(msg)) = ws.next().await {
                if let Message::Text(t) = msg {
                    return serde_json::from_str::<Value>(&t).unwrap();
                }
            }
            panic!("websocket closed unexpectedly");
        }

        // 1. session.created
        let created = recv_json(&mut ws).await;
        assert_eq!(created["type"], "session.created");

        // 2. Configure manual commit + explicit transcription (GA schema, 24 kHz pcm16).
        ws.send(Message::Text(
            json!({
                "type": "session.update",
                "session": {
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 24000},
                            "turn_detection": null,
                            "transcription": {
                                "model": "qwen3-asr",
                                "language": "en",
                                "prompt": "CuteAFD"
                            }
                        }
                    }
                }
            })
            .to_string(),
        ))
        .await
        .unwrap();
        assert_eq!(recv_json(&mut ws).await["type"], "session.updated");

        // 3. Append 200 ms of 24 kHz mono PCM16 (4,800 samples = 9,600 bytes -> 3,200 @ 16 kHz) and commit.
        let pcm_24k = vec![0x00u8, 0x10].repeat(4_800);
        ws.send(Message::Text(
            json!({
                "type": "input_audio_buffer.append",
                "audio": STANDARD.encode(&pcm_24k)
            })
            .to_string(),
        ))
        .await
        .unwrap();
        ws.send(Message::Text(
            json!({"type": "input_audio_buffer.commit"}).to_string(),
        ))
        .await
        .unwrap();

        // Collect events until conversation.item.input_audio_transcription.completed arrives!
        let mut completed_transcript = None;
        for _ in 0..8 {
            let ev = tokio::time::timeout(Duration::from_secs(5), recv_json(&mut ws))
                .await
                .expect("timed out waiting for realtime transcription event");
            if ev["type"] == "conversation.item.input_audio_transcription.completed" {
                completed_transcript = Some(ev["transcript"].as_str().unwrap().to_owned());
                break;
            }
        }
        assert_eq!(
            completed_transcript.as_deref(),
            Some("heard 3200 samples (en)")
        );
        assert_eq!(asr_calls.load(Ordering::SeqCst), 1);

        // 4. Trigger response.create -> primary LLM receives the exact in-process transcript!
        ws.send(Message::Text(json!({"type": "response.create"}).to_string()))
            .await
            .unwrap();
        let mut response_done = false;
        for _ in 0..16 {
            let ev = tokio::time::timeout(Duration::from_secs(5), recv_json(&mut ws))
                .await
                .expect("timed out waiting for realtime response.done");
            if ev["type"] == "response.done" {
                assert_eq!(ev["response"]["status"], "completed");
                response_done = true;
                break;
            }
        }
        assert!(response_done, "expected response.done after audio turn");
        {
            let prompts = seen_prompts.lock().unwrap();
            assert_eq!(prompts.len(), 1);
            assert!(
                prompts[0].contains("heard 3200 samples (en)"),
                "primary prompt must contain in-process ASR transcript: {:?}",
                prompts[0]
            );
        }

        // 5. Switch to 8 kHz G.711 u-law (200 ms = 1,600 bytes -> 3,200 @ 16 kHz) and transcribe cleanly.
        ws.send(Message::Text(
            json!({
                "type": "session.update",
                "session": {
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcmu"},
                            "turn_detection": null,
                            "transcription": {
                                "model": "whisper-1",
                                "language": "zh"
                            }
                        }
                    }
                }
            })
            .to_string(),
        ))
        .await
        .unwrap();
        assert_eq!(recv_json(&mut ws).await["type"], "session.updated");
        ws.send(Message::Text(
            json!({
                "type": "input_audio_buffer.append",
                "audio": STANDARD.encode(vec![0x80u8; 1_600])
            })
            .to_string(),
        ))
        .await
        .unwrap();
        ws.send(Message::Text(
            json!({"type": "input_audio_buffer.commit"}).to_string(),
        ))
        .await
        .unwrap();
        let mut g711_transcript = None;
        for _ in 0..8 {
            let ev = tokio::time::timeout(Duration::from_secs(5), recv_json(&mut ws))
                .await
                .expect("timed out waiting for G.711 realtime transcription");
            if ev["type"] == "conversation.item.input_audio_transcription.completed" {
                g711_transcript = Some(ev["transcript"].as_str().unwrap().to_owned());
                break;
            }
        }
        assert_eq!(
            g711_transcript.as_deref(),
            Some("heard 3200 samples (zh)")
        );
        assert_eq!(asr_calls.load(Ordering::SeqCst), 2);

        // 5b. Verify UsageSink recorded independent `audio_transcriptions` rows preserving
        // exact ASR prompt_tokens (16) and output_tokens (4) for both realtime turns!
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let count = usage_sink
                    .0
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|r| r.protocol == "audio_transcriptions")
                    .count();
                if count >= 2 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("expected 2 audio_transcriptions usage rows from /v1/realtime");
        {
            let rows = usage_sink.0.lock().unwrap();
            let asr_rows: Vec<_> = rows
                .iter()
                .filter(|r| r.protocol == "audio_transcriptions")
                .collect();
            assert_eq!(asr_rows.len(), 2);
            assert_eq!(asr_rows[0].model_requested.as_deref(), Some("qwen3-asr"));
            assert_eq!(asr_rows[0].model_served.as_deref(), Some(ASR_ID));
            assert_eq!(asr_rows[0].tokens_in, Some(16));
            assert_eq!(asr_rows[0].tokens_out, Some(4));
            assert_eq!(asr_rows[0].n_audio, Some(1));
            assert_eq!(asr_rows[0].session_source.as_deref(), Some("explicit"));
            assert_eq!(asr_rows[0].outcome, "ok");
            assert_eq!(asr_rows[1].model_requested.as_deref(), Some("whisper-1"));
            assert_eq!(asr_rows[1].model_served.as_deref(), Some(ASR_ID));
            assert_eq!(asr_rows[1].tokens_in, Some(16));
            assert_eq!(asr_rows[1].tokens_out, Some(4));
            assert_eq!(asr_rows[1].outcome, "ok");
        }

        ws.close(None).await.unwrap();
        server_task.abort();

        // 6. Without an ASR sidecar, GatewayMount.transcriber stays None and /v1/realtime
        // emits transcription_not_configured when transcription is requested.
        let (p_tx_off, mut p_rx_off) = mpsc::channel::<NativeRequest>(4);
        tokio::spawn(async move { while p_rx_off.recv().await.is_some() {} });
        let mut off_profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        off_profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::official_names(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        let off_app = router_for_model(
            p_tx_off,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            off_profile,
        );
        let off_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let off_addr = off_listener.local_addr().unwrap();
        let off_task = tokio::spawn(async move {
            axum::serve(off_listener, off_app).await.unwrap();
        });
        let (mut off_ws, _) =
            tokio_tungstenite::connect_async(format!("ws://{off_addr}/v1/realtime?model={PRIMARY_ID}"))
                .await
                .unwrap();
        assert_eq!(recv_json(&mut off_ws).await["type"], "session.created");
        off_ws
            .send(Message::Text(
                json!({
                    "type": "session.update",
                    "session": {
                        "audio": {
                            "input": {
                                "turn_detection": null,
                                "transcription": {"model": "whisper-1"}
                            }
                        }
                    }
                })
                .to_string(),
            ))
            .await
            .unwrap();
        assert_eq!(recv_json(&mut off_ws).await["type"], "session.updated");
        off_ws
            .send(Message::Text(
                json!({
                    "type": "input_audio_buffer.append",
                    "audio": STANDARD.encode(vec![0x00u8, 0x10].repeat(2_400))
                })
                .to_string(),
            ))
            .await
            .unwrap();
        off_ws
            .send(Message::Text(
                json!({"type": "input_audio_buffer.commit"}).to_string(),
            ))
            .await
            .unwrap();
        let mut saw_not_configured = false;
        for _ in 0..8 {
            let ev = tokio::time::timeout(Duration::from_secs(5), recv_json(&mut off_ws))
                .await
                .expect("timed out waiting for transcription_not_configured");
            if ev["type"] == "conversation.item.input_audio_transcription.failed" {
                assert_eq!(ev["error"]["code"], "transcription_not_configured");
                saw_not_configured = true;
                break;
            }
        }
        assert!(saw_not_configured, "expected transcription_not_configured when ASR sidecar is off");
        off_ws.close(None).await.unwrap();
        off_task.abort();
    }

    #[tokio::test(start_paused = true)]
    async fn realtime_muted_idle_timeout_commit_returns_empty_transcript_cleanly() {
        use futures::{SinkExt, StreamExt};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio_tungstenite::tungstenite::Message;
        const ASR_ID: &str = "Qwen/Qwen3-ASR-0.6B";

        tokio::time::resume();

        struct CountingAsr(Arc<AtomicUsize>);
        impl TranscriptionBackend for CountingAsr {
            fn transcribe(
                &self,
                _req: audio_transcriptions::TranscriptionRequest,
            ) -> futures::future::BoxFuture<
                'static,
                Result<audio_transcriptions::TranscriptionOutput, GatewayError>,
            > {
                self.0.fetch_add(1, Ordering::SeqCst);
                Box::pin(async {
                    panic!("muted idle_timeout_ms empty commit must short-circuit without calling ASR backend")
                })
            }
        }

        let (p_tx, mut p_rx) = mpsc::channel::<NativeRequest>(8);
        tokio::spawn(async move {
            while let Some(req) = p_rx.recv().await {
                let _ = req.events.send(Ok(InferenceChunk::Ready {
                    system_fingerprint: None,
                    prompt_usage: PromptUsage {
                        prompt_tokens: 4,
                        prompt_cache_hit_tokens: 0,
                    },
                }));
                let _ = req.events.send(Ok(InferenceChunk::Text {
                    content: "still here".into(),
                    content_tokens: 2,
                }));
                let _ = req.events.send(Ok(InferenceChunk::Finish {
                    finish_reason: InferenceFinishReason::Stop,
                }));
            }
        });

        let calls = Arc::new(AtomicUsize::new(0));
        let asr_entry = SidecarEntry::from_asr_backend(
            ASR_ID.into(),
            vec!["qwen3-asr".into()],
            8192,
            512,
            HealthWitness(Arc::new(|| None)),
            None,
            Arc::new(CountingAsr(Arc::clone(&calls))),
        );
        let sidecar_router = Arc::new(SidecarRouter::new(vec![asr_entry]).unwrap());
        let mut profile = ModelProfile::new(PRIMARY_ID, ModelEncoding::DeepseekV41);
        profile.gateway = Some(Arc::new(GatewayMount {
            models: ModelMap::official_names(PRIMARY_ID),
            snapshot: None,
            search: None,
            transcriber: sidecar_router.realtime_transcriber(None, true),
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        profile = profile.with_sidecars(sidecar_router);
        let app = router_for_model(
            p_tx,
            NativeLimits::new(262_144, 65_536).unwrap(),
            Arc::new(Mutex::new(json!({}))),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            profile,
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let (mut ws, _) = tokio_tungstenite::connect_async(format!(
            "ws://{addr}/v1/realtime?model={PRIMARY_ID}"
        ))
        .await
        .unwrap();

        async fn recv_json(
            ws: &mut tokio_tungstenite::WebSocketStream<
                tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
            >,
        ) -> Value {
            while let Some(Ok(msg)) = ws.next().await {
                if let Message::Text(t) = msg {
                    return serde_json::from_str::<Value>(&t).unwrap();
                }
            }
            panic!("websocket closed unexpectedly");
        }

        assert_eq!(recv_json(&mut ws).await["type"], "session.created");
        // Muted client configures server_vad with idle_timeout_ms=6000 + create_response=true
        // and sends NO audio bytes before the idle timer fires.
        ws.send(Message::Text(
            json!({
                "type": "session.update",
                "session": {
                    "audio": {
                        "input": {
                            "turn_detection": {
                                "type": "server_vad",
                                "idle_timeout_ms": 6000,
                                "create_response": true
                            },
                            "transcription": {
                                "model": "qwen3-asr",
                                "language": "en"
                            }
                        }
                    }
                }
            })
            .to_string(),
        ))
        .await
        .unwrap();
        assert_eq!(recv_json(&mut ws).await["type"], "session.updated");

        tokio::time::pause();
        tokio::time::advance(Duration::from_millis(6200)).await;
        tokio::time::resume();

        let mut saw_timeout = false;
        let mut saw_empty_transcript = false;
        let mut saw_response_done = false;
        for _ in 0..24 {
            let ev = tokio::time::timeout(Duration::from_secs(5), recv_json(&mut ws))
                .await
                .expect("timed out waiting for muted idle_timeout_ms events");
            match ev["type"].as_str().unwrap_or("") {
                "input_audio_buffer.timeout_triggered" => saw_timeout = true,
                "conversation.item.input_audio_transcription.failed" => {
                    panic!("muted idle_timeout_ms commit must NOT fail transcription: {ev}");
                }
                "conversation.item.input_audio_transcription.completed" => {
                    assert_eq!(ev["transcript"], "");
                    saw_empty_transcript = true;
                }
                "response.done" => {
                    assert_eq!(ev["response"]["status"], "completed");
                    saw_response_done = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_timeout, "expected input_audio_buffer.timeout_triggered");
        assert!(
            saw_empty_transcript,
            "expected empty completed transcript on muted idle_timeout_ms"
        );
        assert!(
            saw_response_done,
            "expected response.done to complete cleanly after muted idle_timeout_ms"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        ws.close(None).await.unwrap();
        server_task.abort();
    }
}
