//! Multi-protocol API gateway: protocol front ends over one session/turn
//! model and a pluggable backend (PLAN.md "v3 API gateway and sessions").
//!
//! ```text
//!  Anthropic Messages ─┐                         ┌─ Upstream (OpenAI/Anthropic-compatible HTTP)
//!  OpenAI Responses ───┼─ TurnRequest/TurnEvent ─┤
//!  OpenAI Realtime ────┘   + SessionStore        └─ Engine (phase B)
//! ```
//!
//! The existing `/v1/chat/completions` path (`crate::openai`) is untouched;
//! the gateway router is mounted beside it.
use std::sync::Arc;

use axum::Router;

pub mod anthropic;
pub mod auth;
pub mod backend;
mod driver;
pub mod error;
pub mod models;
pub mod realtime;
pub mod record;
pub mod responses;
pub mod search;
pub mod session;
pub mod turn;
pub mod upstream;

#[cfg(test)]
pub(crate) mod testing;

pub use backend::{Backend, BackendCapabilities, ModelInfo, TurnStream};
pub use error::{ErrorKind, GatewayError};
pub use models::ModelMap;
pub use realtime::audio::{
    audio_chunk_stream_from_receiver, next_audio_chunk, AudioChunk, AudioChunkStream,
    SynthesisRequest, Synthesizer, Transcriber, TranscriptEvent, TranscriptStream,
    TranscriptionRequest,
};
pub use search::SearchProvider;
pub use session::SessionStore;
pub use turn::{TurnEvent, TurnRequest};

/// Admission check consulted before every gateway turn, including turns on
/// already-open Responses and Realtime sockets: `Some(retry_s)` refuses the
/// turn as busy. Serving installs the in-server benchmark's lockout here.
pub type TurnGate = Arc<dyn Fn() -> Option<u64> + Send + Sync>;

/// Everything a front end needs.
pub struct Gateway {
    pub backend: Arc<dyn Backend>,
    pub models: ModelMap,
    pub sessions: SessionStore,
    /// Hosted web search; `None` makes hosted search tools a clear 400.
    pub search: Option<Arc<dyn SearchProvider>>,
    /// Streaming speech-to-text transcriber for `/v1/realtime` input audio.
    pub transcriber: Option<Arc<dyn Transcriber>>,
    /// Streaming text-to-speech synthesizer for `/v1/realtime` audio output.
    pub synthesizer: Option<Arc<dyn Synthesizer>>,
    /// Bounded reference/page cache and accounting for Codex standalone web.run.
    pub standalone_search: responses::SearchCache,
    /// Refuses turns while something else owns the engine (a benchmark run).
    pub gate: Option<TurnGate>,
    /// Cross-site WebSocket protection: see [`websocket_origin`].
    pub origins: OriginPolicy,
}

/// Which browser origins may open Responses and Realtime sockets. Browsers
/// send no CORS preflight for WebSockets, so without this any page a user
/// visits could drive the model on a keyless server.
#[derive(Clone, Default)]
pub struct OriginPolicy {
    /// The server's API key; a cross-origin upgrade that presents it is allowed.
    pub key: Option<crate::openai::auth::ApiKey>,
    /// Exact origins allowed without a key (`--gateway-allow-origin`).
    pub allowed: Vec<String>,
}

impl OriginPolicy {
    /// No `Origin` (CLIs, SDKs), a same-origin page, a listed origin, or a
    /// request carrying the server key.
    pub fn admits(&self, headers: &axum::http::HeaderMap) -> bool {
        let Some(origin) = headers.get(axum::http::header::ORIGIN).and_then(|v| v.to_str().ok()) else {
            return headers.get(axum::http::header::ORIGIN).is_none();
        };
        let host = headers.get(axum::http::header::HOST).and_then(|v| v.to_str().ok());
        let origin_host = origin.split_once("://").map(|(_, rest)| rest.trim_end_matches('/'));
        (host.is_some() && origin_host == host)
            || self.allowed.iter().any(|allowed| allowed.trim_end_matches('/') == origin)
            || self.key.as_ref().is_some_and(|key| auth::accepts(key, headers))
    }
}

/// Refuse cross-origin Responses/Realtime upgrades the [`OriginPolicy`] does not admit.
async fn websocket_origin(axum::extract::State(gateway): axum::extract::State<Arc<Gateway>>,
    request: axum::extract::Request, next: axum::middleware::Next) -> axum::response::Response {
    use axum::response::IntoResponse;
    let upgrade = request.headers().contains_key(axum::http::header::UPGRADE);
    if upgrade && !gateway.origins.admits(request.headers()) {
        return GatewayError::new(ErrorKind::PermissionDenied,
            "cross-origin WebSocket refused: send the API key or start the server with --gateway-allow-origin")
            .openai_response().into_response();
    }
    next.run(request).await
}

impl Gateway {
    pub fn new(backend: Arc<dyn Backend>, models: ModelMap) -> Self {
        Self {
            backend,
            models,
            sessions: SessionStore::default(),
            search: None,
            transcriber: None,
            synthesizer: None,
            standalone_search: responses::SearchCache::default(),
            gate: None,
            origins: OriginPolicy::default(),
        }
    }

    pub fn with_search(mut self, provider: Arc<dyn SearchProvider>) -> Self {
        self.search = Some(provider);
        self
    }

    pub fn with_transcriber(mut self, transcriber: Arc<dyn Transcriber>) -> Self {
        self.transcriber = Some(transcriber);
        self
    }

    pub fn with_synthesizer(mut self, synthesizer: Arc<dyn Synthesizer>) -> Self {
        self.synthesizer = Some(synthesizer);
        self
    }

    /// Resolve the requested model and run one turn, executing hosted tools.
    /// `turn.requested_model` must be set; `turn.model` is filled here.
    pub async fn run(self: &Arc<Self>, mut turn: TurnRequest) -> Result<TurnStream, GatewayError> {
        if let Some(retry) = self.gate.as_ref().and_then(|gate| gate()) {
            return Err(GatewayError::new(ErrorKind::Overloaded,
                format!("a benchmark is running on this server; retry in about {retry} s")));
        }
        turn.model = self.models.resolve(&turn.requested_model)?;
        let usage = turn.usage.clone();
        if let Some(usage) = &usage { usage.served_model(&turn.model); }
        let stream = driver::run(self.clone(), turn).await?;
        Ok(driver::account_stream(stream, usage, false))
    }

    /// Prompt tokens for `turn` (exact when the backend can count).
    pub async fn count_tokens(self: &Arc<Self>, mut turn: TurnRequest) -> Result<u32, GatewayError> {
        turn.model = self.models.resolve(&turn.requested_model)?;
        if let Some(spec) = turn.hosted.web_search.take() { turn.offer(search::tool_spec(&spec)); }
        let usage = turn.usage.clone();
        if let Some(usage) = &usage { usage.served_model(&turn.model); }
        let tokens = self.backend.count_tokens(turn).await?;
        if let Some(usage) = usage { usage.tokens(tokens.into(), 0, 0, 0); }
        Ok(tokens)
    }
}

/// Every gateway route: Anthropic Messages, OpenAI Responses, Realtime and
/// the shared model listing. Merge it beside the chat-completions router, or
/// serve it alone with an upstream backend (`cuteafd gateway`).
pub fn router(gateway: Arc<Gateway>) -> Router {
    let sockets = Router::new()
        .merge(responses::routes(gateway.clone()))
        .merge(realtime::routes(gateway.clone()))
        .layer(axum::middleware::from_fn_with_state(gateway.clone(), websocket_origin));
    Router::new()
        .merge(anthropic::routes(gateway.clone()))
        .merge(sockets)
        .merge(models_routes(gateway))
        // Claude Code's connectivity probe; outside /v1, so no key needed.
        .route("/api/hello", axum::routing::get(|| async { axum::http::StatusCode::OK }))
}

/// Format one `/v1/models` entry carrying both OpenAI and Anthropic fields plus
/// engine metadata. Shared by `models_routes` and the pre-endpoint sidecar merger.
fn model_entry(model: &ModelInfo, metadata: Option<&serde_json::Value>) -> serde_json::Value {
    use serde_json::{json, Value};
    let mut entry = json!({"id": model.id, "object": "model", "type": "model", "display_name": model.id,
        "created": 0, "created_at": "1970-01-01T00:00:00Z", "owned_by": model.owned_by,
        "context_window": model.context_tokens, "max_output_tokens": model.max_output_tokens,
        "max_input_tokens": model.context_tokens, "max_tokens": model.max_output_tokens,
        "capabilities": null, "lifecycle": "active", "deprecated_at": null, "retires_at": null, "line": null});
    // Engine metadata (chat-route fields) for every id that runs the served model.
    if let (Some(entry), Some(Value::Object(extra))) = (entry.as_object_mut(), metadata) {
        for (key, value) in extra { if key != "id" { entry.insert(key.clone(), value.clone()); } }
    }
    entry
}

/// Complete unpaginated `/v1/models` entries for `gateway` (without the 1,000-entry
/// HTTP page cap) so the pre-endpoint sidecar merger never drops later primary IDs.
pub(crate) fn all_model_entries(gateway: &Gateway) -> Vec<serde_json::Value> {
    let models = gateway.models.listing(&gateway.backend.models());
    let metadata = gateway.backend.model_metadata();
    models
        .iter()
        .map(|model| model_entry(model, metadata.as_ref()))
        .collect()
}

/// `GET /v1/models` and `GET /v1/models/{id}` in a shape both protocols
/// accept: OpenAI fields (`object`, `owned_by`, `created`) and Anthropic
/// fields (`type`, `display_name`, `created_at`, paging) side by side.
fn models_routes(gateway: Arc<Gateway>) -> Router {
    use axum::{extract::{Path, Query, State}, http::HeaderMap, response::{IntoResponse, Response}, routing::get, Json};
    #[derive(serde::Deserialize, Default)]
    struct Page { limit: Option<usize>, before_id: Option<String>, after_id: Option<String> }
    fn error_response(error: GatewayError, headers: &HeaderMap) -> Response {
        anthropic::with_request_id(if headers.contains_key("anthropic-version") || headers.contains_key("x-api-key") {
            error.anthropic_response()
        } else { error.openai_response() })
    }
    use serde_json::{json, Value};
    async fn list(State(gateway): State<Arc<Gateway>>, headers: HeaderMap, page: Result<Query<Page>, axum::extract::rejection::QueryRejection>) -> Response {
        let page = match page { Ok(Query(page)) => page, Err(_) => return error_response(GatewayError::invalid("invalid model pagination parameters"), &headers) };
        // Anthropic pages (default 20); OpenAI's listing has no paging, so its
        // clients (Codex, SDKs, Home Assistant) get every model.
        let anthropic = headers.contains_key("anthropic-version");
        let limit = page.limit.unwrap_or(if anthropic { 20 } else { 1000 });
        if !(1..=1000).contains(&limit) || (page.before_id.is_some() && page.after_id.is_some()) {
            return error_response(GatewayError::invalid("limit must be 1..1000; use before_id or after_id, not both"), &headers);
        }
        let models = gateway.models.listing(&gateway.backend.models());
        let (mut start, mut end) = (0, models.len());
        if let Some(cursor) = page.after_id {
            let Some(i) = models.iter().position(|m| m.id == cursor) else { return error_response(GatewayError::invalid("unknown after_id cursor"), &headers) };
            start = i + 1;
        }
        let before = page.before_id.is_some();
        if let Some(cursor) = page.before_id {
            let Some(i) = models.iter().position(|m| m.id == cursor) else { return error_response(GatewayError::invalid("unknown before_id cursor"), &headers) };
            end = i;
        }
        let has_more = end - start > limit;
        if before { start = end.saturating_sub(limit).max(start); } else { end = (start + limit).min(end); }
        let page = &models[start..end];
        let metadata = gateway.backend.model_metadata();
        let data: Vec<Value> = page.iter().map(|model| model_entry(model, metadata.as_ref())).collect();
        anthropic::with_request_id(Json(json!({"object": "list", "data": data, "has_more": has_more,
            "first_id": page.first().map(|m| m.id.clone()), "last_id": page.last().map(|m| m.id.clone())})).into_response())
    }
    async fn one(State(gateway): State<Arc<Gateway>>, Path(id): Path<String>, headers: HeaderMap) -> Response {
        match gateway.models.resolve(&id) {
            Ok(served) => {
                let listing = gateway.models.listing(&gateway.backend.models());
                let base = listing.iter().find(|m| m.id == served).cloned().unwrap_or_else(|| listing[0].clone());
                anthropic::with_request_id(Json(model_entry(&ModelInfo { id, ..base }, gateway.backend.model_metadata().as_ref())).into_response())
            }
            Err(error) => error_response(error, &headers),
        }
    }
    Router::new()
        .route("/v1/models", get(list))
        .route("/v1/models/:id", get(one))
        .with_state(gateway)
}
