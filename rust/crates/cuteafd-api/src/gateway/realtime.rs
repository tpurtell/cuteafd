//! GA and beta Realtime WebSocket front end with non-blocking streaming ASR
//! and full-duplex bounded-backpressure TTS. No WebRTC.
use super::{
    error::ErrorKind,
    record::Tape,
    session::{Position, Session, SessionOp},
    turn::{Item, Part, Role, StopReason, TurnEvent},
    Gateway, GatewayError,
};
use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Query, State,
    },
    http::HeaderMap,
    response::{IntoResponse, Response as HttpResponse},
    routing::{get, post},
    Router,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    sync::Arc,
};
use tokio::sync::Mutex;
pub mod audio;
mod protocol;
mod response;
#[cfg(test)]
mod tests;
use protocol::{id, invalid, string};

const TRANSCRIPTION_CHANNEL_CAP: usize = 64;
const TTS_TEXT_CHANNEL_CAP: usize = 32;
const MAX_AUDIO_PARTS_PER_ITEM: usize = 16;
const MAX_INFLIGHT_TRANSCRIPTIONS: usize = 32;
const MAX_PENDING_VAD_COMMITS: usize = 4;

pub fn routes(gateway: Arc<Gateway>) -> Router {
    Router::new()
        .route("/v1/realtime", get(upgrade))
        .route("/v1/realtime/client_secrets", post(no_secrets))
        .route("/v1/realtime/sessions", post(no_secrets))
        .route("/v1/realtime/transcription_sessions", post(no_secrets))
        .route("/v1/realtime/calls", post(no_webrtc))
        .with_state(gateway)
}
async fn no_secrets() -> HttpResponse {
    GatewayError::unsupported("ephemeral credential minting is not configured; connect with the configured gateway API key").openai_response()
}
async fn no_webrtc() -> HttpResponse {
    GatewayError::unsupported("WebRTC SDP calls are not supported; use GET /v1/realtime WebSocket")
        .openai_response()
}
#[derive(Deserialize)]
struct Connect {
    model: Option<String>,
    intent: Option<String>,
}
async fn upgrade(
    State(gateway): State<Arc<Gateway>>,
    drain: Option<axum::Extension<crate::shutdown::Drain>>,
    Query(query): Query<Connect>,
    headers: HeaderMap,
    tape: Tape,
    usage: Option<crate::usage::UsageHandle>,
    ws: WebSocketUpgrade,
) -> HttpResponse {
    let transcription = match query.intent.as_deref() {
        None => false,
        Some("transcription") => true,
        _ => return invalid("intent", "only transcription intent is supported").openai_response(),
    };
    let model = query.model.unwrap_or_else(|| {
        gateway
            .models
            .listing(&gateway.backend.models())
            .first()
            .map(|m| m.id.clone())
            .unwrap_or_default()
    });
    if let Err(e) = gateway.models.resolve(&model) {
        return e.openai_response();
    }
    let protocols = headers
        .get("sec-websocket-protocol")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let beta = headers
        .get("openai-beta")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.split(',').any(|v| v.trim() == "realtime=v1"))
        || protocols
            .split(',')
            .any(|v| v.trim() == "openai-beta.realtime-v1");
    let drain = drain.map(|axum::Extension(drain)| drain);
    let session = drain.as_ref().map(crate::shutdown::Drain::session);
    ws.protocols(["realtime"])
        .max_message_size(32 * 1024 * 1024)
        .on_upgrade(move |socket| async move {
            let work = serve(socket, gateway, model, beta, transcription, tape, usage, drain);
            match session {
                Some(session) => session.run(work).await,
                None => work.await,
            }
        })
        .into_response()
}

type TranscriptionKey = (String, usize);

#[derive(Debug, Clone, PartialEq, Eq)]
enum TranscriptionState {
    Pending,
    Completed { text: String },
    Failed { code: String, message: String },
}

struct ActiveTranscription {
    rx: tokio::sync::mpsc::Receiver<Result<audio::TranscriptEvent, GatewayError>>,
    cancel: tokio::sync::watch::Sender<bool>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for ActiveTranscription {
    fn drop(&mut self) {
        let _ = self.cancel.send(true);
        self.task.abort();
    }
}

struct PendingResponse {
    id: String,
    overrides: Value,
    required_transcriptions: Vec<TranscriptionKey>,
    explicit_input: bool,
    from_vad: bool,
}

struct PendingVadCommit {
    item_id: String,
    format: String,
    audio: Vec<u8>,
    create_response: bool,
}

struct Connection {
    gateway: Arc<Gateway>,
    session: Arc<Mutex<Session>>,
    session_id: String,
    config: Value,
    beta: bool,
    transcription: bool,
    conversation_id: String,
    tape: Tape,
    audio: audio::Buffer,
    active: Option<response::Response>,
    cancel: Option<tokio::sync::watch::Receiver<bool>>,
    idle: Option<tokio::time::Instant>,
    usage: Option<crate::usage::UsageHandle>,
    turn_usage: Option<crate::usage::UsageHandle>,
    next_generation_id: u64,
    transcriptions: BTreeMap<TranscriptionKey, ActiveTranscription>,
    transcription_states: HashMap<TranscriptionKey, TranscriptionState>,
    pending_vad_commits: VecDeque<PendingVadCommit>,
    pending_response: Option<PendingResponse>,
    poll_cursor: usize,
}

async fn wait_cancelled(rx: &mut tokio::sync::watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
}

async fn next_transcription(
    transcriptions: &mut BTreeMap<TranscriptionKey, ActiveTranscription>,
    cursor: &mut usize,
) -> (
    TranscriptionKey,
    Option<Result<audio::TranscriptEvent, GatewayError>>,
) {
    if transcriptions.is_empty() {
        return std::future::pending().await;
    }
    std::future::poll_fn(|cx| {
        let len = transcriptions.len();
        if len == 0 {
            return std::task::Poll::Pending;
        }
        let start = *cursor % len;
        for (idx, (key, active)) in transcriptions.iter_mut().enumerate().skip(start) {
            if let std::task::Poll::Ready(item) = active.rx.poll_recv(cx) {
                *cursor = (idx + 1) % len;
                return std::task::Poll::Ready((key.clone(), item));
            }
        }
        if start > 0 {
            for (idx, (key, active)) in transcriptions.iter_mut().enumerate().take(start) {
                if let std::task::Poll::Ready(item) = active.rx.poll_recv(cx) {
                    *cursor = (idx + 1) % len;
                    return std::task::Poll::Ready((key.clone(), item));
                }
            }
        }
        std::task::Poll::Pending
    })
    .await
}

fn truncate_transcript(
    transcript: &mut Option<String>,
    end_ms: u32,
    total_bytes: usize,
    bytes_per_ms: usize,
) {
    if let Some(text) = transcript.as_mut() {
        let total_ms = total_bytes / bytes_per_ms;
        let keep_chars = if total_ms == 0 {
            0
        } else {
            let chars = text.chars().count() as u64;
            ((chars * end_ms as u64) / total_ms as u64) as usize
        };
        if let Some((byte_idx, _)) = text.char_indices().nth(keep_chars) {
            text.truncate(byte_idx);
        }
    }
}

fn normalize_tts_error(mut err: GatewayError) -> GatewayError {
    if err.code.is_none() && err.kind == ErrorKind::Overloaded {
        err = err.with_code("sidecar_unavailable");
    }
    err
}

async fn send(socket: &mut WebSocket, tape: &Tape, mut event: Value) -> bool {
    event["event_id"] = json!(id("event"));
    let text = event.to_string();
    tape.frame("server", &text);
    socket.send(Message::Text(text)).await.is_ok()
}

async fn serve(
    mut socket: WebSocket,
    gateway: Arc<Gateway>,
    model: String,
    beta: bool,
    transcription: bool,
    tape: Tape,
    usage: Option<crate::usage::UsageHandle>,
    drain: Option<crate::shutdown::Drain>,
) {
    let session = gateway.sessions.create("sess");
    let session_id = session.lock().await.id.clone();
    let mut config = protocol::defaults(&model, beta, transcription);
    config["id"] = json!(session_id.0);
    let mut c = Connection {
        gateway,
        session,
        session_id: session_id.0.clone(),
        config,
        beta,
        transcription,
        conversation_id: id("conv"),
        tape,
        audio: audio::Buffer::default(),
        active: None,
        cancel: None,
        idle: None,
        usage,
        turn_usage: None,
        next_generation_id: 0,
        transcriptions: BTreeMap::new(),
        transcription_states: HashMap::new(),
        pending_vad_commits: VecDeque::new(),
        pending_response: None,
        poll_cursor: 0,
    };
    if let Some(usage) = &c.usage {
        usage.session(session_id.0.clone(), "explicit");
        usage.details(crate::usage::Details {
            model_requested: Some(model.clone()),
            stream: true,
            ..Default::default()
        });
        usage.served_model(&c.gateway.models.resolve(&model).unwrap_or(model));
    }
    let initial = if beta && transcription {
        "transcription_session.created"
    } else {
        "session.created"
    };
    if !send(
        &mut socket,
        &c.tape,
        json!({"type":initial,"session":c.config}),
    )
    .await
    {
        c.gateway.sessions.close(&session_id);
        return;
    }
    if beta
        && !send(
            &mut socket,
            &c.tape,
            json!({"type":"conversation.created","conversation":{"id":c.conversation_id,"object":"realtime.conversation"}}),
        )
        .await
    {
        c.gateway.sessions.close(&session_id);
        return;
    }
    enum Next {
        Socket(Option<Result<Message, axum::Error>>),
        Turn(Option<Result<TurnEvent, GatewayError>>),
        TtsInit(Result<audio::AudioChunkStream, GatewayError>),
        Audio(Option<Result<audio::AudioChunk, GatewayError>>),
        TtsPermit(
            Result<
                tokio::sync::mpsc::OwnedPermit<String>,
                tokio::sync::mpsc::error::SendError<()>,
            >,
        ),
        Transcription(
            TranscriptionKey,
            Option<Result<audio::TranscriptEvent, GatewayError>>,
        ),
        Cancel,
        Idle,
        Expire,
        Shutdown,
    }
    let expires = tokio::time::Instant::now() + std::time::Duration::from_secs(3600);
    loop {
        let stopping = drain.as_ref().is_some_and(crate::shutdown::Drain::is_stopping);
        if stopping && c.active.is_none() && c.pending_response.is_none() {
            break;
        }
        if let Some(active) = c.active.as_mut() {
            if active.llm_done.is_none() {
                if let Some(tts) = active.tts.as_mut() {
                    tts.ensure_reserve();
                }
            }
        }
        let poll_tts_permit = c.active.as_ref().is_some_and(|a| {
            a.llm_done.is_none() && a.tts.as_ref().is_some_and(|t| t.reserve.is_some())
        });
        let poll_turn = c.active.as_ref().is_some_and(|a| {
            a.llm_done.is_none()
                && a.tts
                    .as_ref()
                    .is_none_or(|t| t.tx.is_none() || t.permit.is_some())
        });
        let poll_transcriptions = !c.transcriptions.is_empty();
        let poll_cancel = c.cancel.is_some();
        let idle_deadline = if stopping { None } else { c.idle };

        let (turn_stream, tts_init, audio_rx, tts_reserve) = match c.active.as_mut() {
            Some(active) => {
                let turn_stream = if poll_turn {
                    Some(&mut active.stream)
                } else {
                    None
                };
                let (tts_init, audio_rx, tts_reserve) = match active.tts.as_mut() {
                    Some(tts) => (
                        tts.init.as_mut(),
                        tts.rx.as_mut(),
                        if poll_tts_permit {
                            tts.reserve.as_mut()
                        } else {
                            None
                        },
                    ),
                    None => (None, None, None),
                };
                (turn_stream, tts_init, audio_rx, tts_reserve)
            }
            None => (None, None, None, None),
        };

        let next = tokio::select! {
            biased;
            _ = async { match &drain { Some(drain) => drain.monitor_stopped().await, None => std::future::pending().await } }, if !stopping => Next::Shutdown,
            message = socket.next(), if !stopping => Next::Socket(message),
            _ = async { if let Some(cancel) = c.cancel.as_mut() { let _ = cancel.changed().await; } else { std::future::pending::<()>().await; } }, if poll_cancel => Next::Cancel,
            res = async { if let Some(fut) = tts_init { fut.as_mut().await } else { std::future::pending().await } } => Next::TtsInit(res),
            chunk = async { if let Some(rx) = audio_rx { rx.next().await } else { std::future::pending().await } } => Next::Audio(chunk),
            (key, event) = next_transcription(&mut c.transcriptions, &mut c.poll_cursor), if poll_transcriptions => Next::Transcription(key, event),
            permit = async { if let Some(fut) = tts_reserve { fut.as_mut().await } else { std::future::pending().await } } => Next::TtsPermit(permit),
            event = async { if let Some(stream) = turn_stream { stream.next().await } else { std::future::pending().await } } => Next::Turn(event),
            _ = async { if let Some(deadline) = idle_deadline { tokio::time::sleep_until(deadline).await } else { std::future::pending().await } } => Next::Idle,
            _ = tokio::time::sleep_until(expires) => Next::Expire,
        };
        let events = match next {
            Next::Shutdown => continue,
            Next::Socket(Some(Ok(Message::Text(text)))) => {
                c.tape.frame("client", &text);
                match serde_json::from_str::<Value>(&text) {
                    Ok(v) => {
                        let event_id = v.get("event_id").and_then(Value::as_str);
                        match c.client(&v).await {
                            Ok(events) => events,
                            Err(e) => {
                                let code = if e.code.is_some() {
                                    None
                                } else if e.message.contains("active response") {
                                    Some("conversation_already_has_active_response")
                                } else if e.message.contains("no response") {
                                    Some("response_cancel_not_active")
                                } else {
                                    None
                                };
                                vec![protocol::error(e, event_id, code)]
                            }
                        }
                    }
                    Err(_) => vec![protocol::error(
                        invalid("event", "malformed JSON"),
                        None,
                        Some("invalid_json"),
                    )],
                }
            }
            Next::Socket(Some(Ok(Message::Binary(bytes)))) => {
                c.tape
                    .frame("client", &format!("[binary:{}]", STANDARD.encode(bytes)));
                vec![protocol::error(
                    invalid("event", "Realtime client events must be JSON text frames"),
                    None,
                    None,
                )]
            }
            Next::Socket(Some(Ok(Message::Ping(bytes)))) => {
                c.tape
                    .frame("client", &format!("[ping:{}]", STANDARD.encode(&bytes)));
                c.tape
                    .frame("server", &format!("[pong:{}]", STANDARD.encode(&bytes)));
                if socket.send(Message::Pong(bytes)).await.is_err() {
                    break;
                }
                continue;
            }
            Next::Socket(Some(Ok(Message::Pong(bytes)))) => {
                c.tape
                    .frame("client", &format!("[pong:{}]", STANDARD.encode(&bytes)));
                continue;
            }
            Next::Socket(Some(Ok(Message::Close(_)))) => {
                c.tape.frame("client", "[close]");
                break;
            }
            Next::Socket(_) | Next::Expire => break,
            Next::TtsInit(Ok(audio_stream)) => {
                if let Some(tts) = c.active.as_mut().and_then(|a| a.tts.as_mut()) {
                    tts.init = None;
                    if !tts.audio_done {
                        tts.rx = Some(audio_stream);
                    }
                }
                vec![]
            }
            Next::TtsInit(Err(err)) => {
                let err = normalize_tts_error(err);
                if err.code.as_deref() == Some("evicted_for_primary_kv") {
                    c.finish_evicted().await
                } else {
                    if let Some(tts) = c.active.as_mut().and_then(|a| a.tts.as_mut()) {
                        tts.abort();
                    }
                    c.bump_generation();
                    let mut events = vec![protocol::error(err.clone(), None, err.code.as_deref())];
                    events.extend(c.finish(None, Some(err)).await);
                    events
                }
            }
            Next::TtsPermit(res) => {
                if let Some(tts) = c.active.as_mut().and_then(|a| a.tts.as_mut()) {
                    tts.reserve = None;
                    match res {
                        Ok(permit) => tts.permit = Some(permit),
                        Err(_) => {
                            // Synthesizer dropped text_rx early; stop gating LLM turn.
                            tts.tx = None;
                        }
                    }
                }
                vec![]
            }
            Next::Audio(Some(Ok(chunk))) => {
                let matches_active = c.active.as_ref().is_some_and(|a| {
                    a.generation_id == chunk.generation_id
                        && a.tts.as_ref().is_some_and(|t| !t.audio_done)
                });
                if !matches_active {
                    // Discard stale chunks from superseded/cancelled generations or when idle.
                    vec![]
                } else {
                    let events = c.active.as_mut().unwrap().event_audio(chunk);
                    c.sync_output().await;
                    events
                }
            }
            Next::Audio(Some(Err(err))) => {
                let err = normalize_tts_error(err);
                if err.code.as_deref() == Some("evicted_for_primary_kv") {
                    c.finish_evicted().await
                } else {
                    if let Some(tts) = c.active.as_mut().and_then(|a| a.tts.as_mut()) {
                        tts.abort();
                    }
                    c.bump_generation();
                    let mut events = vec![protocol::error(err.clone(), None, err.code.as_deref())];
                    events.extend(c.finish(None, Some(err)).await);
                    events
                }
            }
            Next::Audio(None) => {
                let ready_stop = if let Some(active) = c.active.as_mut() {
                    if let Some(tts) = active.tts.as_mut() {
                        tts.rx = None;
                        tts.audio_done = true;
                        tts.close_input();
                    }
                    active.llm_done.take()
                } else {
                    None
                };
                if let Some(stop) = ready_stop {
                    c.finish(Some(stop), None).await
                } else {
                    vec![]
                }
            }
            Next::Turn(Some(Ok(TurnEvent::Done { stop }))) => {
                let wait_for_audio = if let Some(active) = c.active.as_mut() {
                    if let Some(tts) = active.tts.as_mut() {
                        // Drop OwnedPermit, pending reserve_owned, AND tx before awaiting audio EOF!
                        tts.close_input();
                        if !tts.audio_done {
                            active.llm_done = Some(stop.clone());
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                if wait_for_audio {
                    vec![]
                } else {
                    c.finish(Some(stop), None).await
                }
            }
            Next::Turn(Some(Ok(event))) => {
                let events = c.active.as_mut().unwrap().event_turn(event);
                c.sync_output().await;
                events
            }
            Next::Turn(Some(Err(e))) => c.finish(None, Some(e)).await,
            Next::Turn(None) => {
                c.finish(
                    None,
                    Some(GatewayError::upstream("backend stream ended without Done")),
                )
                .await
            }
            Next::Transcription(key, event) => c.handle_transcription(key, event).await,
            Next::Cancel => c.finish(Some(StopReason::Cancelled), None).await,
            Next::Idle => {
                c.idle = None;
                let settings =
                    audio::settings(&c.config, c.beta).expect("validated session audio config");
                if c.vad_commit_budget(&settings) == 0 {
                    c.arm_idle();
                    vec![]
                } else {
                    let (item_id, bytes, start, end) = c.audio.drain_idle(&settings);
                    let mut events = vec![
                        json!({"type":"input_audio_buffer.timeout_triggered","item_id":item_id,"audio_start_ms":start,"audio_end_ms":end}),
                    ];
                    let create_response = settings.vad.as_ref().is_some_and(|v| v.create_response);
                    events.extend(
                        c.commit_or_queue_vad(
                            item_id,
                            settings.format.clone(),
                            bytes,
                            create_response,
                            &settings,
                            None,
                            false,
                        )
                        .await,
                    );
                    events
                }
            }
        };
        let mut open = true;
        for event in events {
            if !send(&mut socket, &c.tape, event).await {
                open = false;
                break;
            }
        }
        if !open {
            break;
        }
    }
    if drain
        .as_ref()
        .is_some_and(crate::shutdown::Drain::is_stopping)
    {
        crate::shutdown::close_socket(&mut socket).await;
    }
    // Cancel all active transcription streams cleanly on socket close/drop.
    c.pending_response = None;
    c.transcriptions.clear();
    c.pending_vad_commits.clear();
    // Retain the final partial contents for any shared holders before closing.
    c.finish(Some(StopReason::Cancelled), None).await;
    c.cancel.take();
    c.session.lock().await.running = None;
    c.gateway.sessions.close(&session_id);
}

impl Connection {
    fn bump_generation(&mut self) -> u64 {
        self.next_generation_id += 1;
        self.next_generation_id
    }

    fn item_events(&self, item_id: &str, item: &Item, previous: Option<String>) -> Vec<Value> {
        let item = protocol::wire_item(item_id, item, "completed", self.beta);
        let mut events = vec![
            json!({"type":if self.beta {"conversation.item.created"} else {"conversation.item.added"},"previous_item_id":previous,"item":item}),
        ];
        if !self.beta {
            events.push(json!({"type":"conversation.item.done","item":item}));
        }
        events
    }

    fn will_spawn_transcription(&self, settings: &audio::Settings) -> bool {
        let wants_transcription = settings.transcription || self.transcription;
        self.gateway.transcriber.is_some()
            && (wants_transcription || !self.gateway.backend.capabilities().audio_in)
    }

    fn check_transcription_capacity(
        &self,
        incoming: usize,
        settings: &audio::Settings,
    ) -> Result<(), GatewayError> {
        if incoming == 0 || !self.will_spawn_transcription(settings) {
            return Ok(());
        }
        let current = self
            .transcriptions
            .len()
            .saturating_add(self.pending_vad_commits.len());
        if current.saturating_add(incoming) > MAX_INFLIGHT_TRANSCRIPTIONS {
            return Err(GatewayError::new(
                ErrorKind::Overloaded,
                format!(
                    "too many concurrent input audio transcriptions in flight (max {MAX_INFLIGHT_TRANSCRIPTIONS})"
                ),
            )
            .with_code("too_many_transcriptions"));
        }
        Ok(())
    }

    fn vad_commit_budget(&self, settings: &audio::Settings) -> usize {
        if !self.will_spawn_transcription(settings) {
            return usize::MAX;
        }
        let pending_free = MAX_PENDING_VAD_COMMITS.saturating_sub(self.pending_vad_commits.len());
        if !self.pending_vad_commits.is_empty() {
            pending_free
        } else {
            MAX_INFLIGHT_TRANSCRIPTIONS
                .saturating_sub(self.transcriptions.len())
                .saturating_add(pending_free)
        }
    }

    async fn commit_or_queue_vad(
        &mut self,
        item_id: String,
        format: String,
        audio: Vec<u8>,
        create_response: bool,
        settings: &audio::Settings,
        event_id: Option<&str>,
        deferred_replay: bool,
    ) -> Vec<Value> {
        if self.will_spawn_transcription(settings)
            && (!self.pending_vad_commits.is_empty()
                || self.transcriptions.len() >= MAX_INFLIGHT_TRANSCRIPTIONS)
        {
            self.pending_vad_commits.push_back(PendingVadCommit {
                item_id,
                format,
                audio,
                create_response,
            });
            return vec![];
        }
        let mut events = match self
            .commit_with_format(item_id, format, audio, settings)
            .await
        {
            Ok(e) => e,
            Err(e) => return vec![protocol::error(e, event_id, None)],
        };
        let suppress_for_implicit_pending =
            deferred_replay && self.pending_response.as_ref().is_some_and(|p| !p.explicit_input);
        if create_response && !self.transcription && !suppress_for_implicit_pending {
            match self.start_or_queue_response(&json!({}), true).await {
                Ok(e) => events.extend(e),
                Err(e) => events.push(protocol::error(e, event_id, None)),
            }
        }
        events
    }

    async fn handle_vad_activities(
        &mut self,
        activities: Vec<audio::Activity>,
        settings: &audio::Settings,
        event_id: Option<&str>,
        deferred_replay: bool,
    ) -> Vec<Value> {
        let mut events = vec![];
        let create_response = settings.vad.as_ref().is_some_and(|v| v.create_response);
        let interrupt_response = settings.vad.as_ref().is_some_and(|v| v.interrupt_response);
        for activity in activities {
            match activity {
                audio::Activity::Started { item_id, start_ms } => {
                    events.push(json!({"type":"input_audio_buffer.speech_started","item_id":item_id,"audio_start_ms":start_ms}));
                    if interrupt_response {
                        if self.active.is_some() {
                            events.extend(self.finish(Some(StopReason::Cancelled), None).await);
                        } else if let Some(pending) = self.pending_response.take() {
                            events.extend(self.cancel_pending_response(pending).await);
                        }
                    }
                }
                audio::Activity::Stopped {
                    item_id,
                    end_ms,
                    audio,
                } => {
                    events.push(json!({"type":"input_audio_buffer.speech_stopped","item_id":item_id,"audio_end_ms":end_ms}));
                    events.extend(
                        self.commit_or_queue_vad(
                            item_id,
                            settings.format.clone(),
                            audio,
                            create_response,
                            settings,
                            event_id,
                            deferred_replay,
                        )
                        .await,
                    );
                }
            }
        }
        events
    }

    async fn drain_pending_vad_commits(&mut self) -> Vec<Value> {
        let Ok(settings) = audio::settings(&self.config, self.beta) else {
            return vec![];
        };
        let mut events = vec![];
        let mut any_create_response = false;
        while !self.pending_vad_commits.is_empty() {
            if self.will_spawn_transcription(&settings)
                && self.transcriptions.len() >= MAX_INFLIGHT_TRANSCRIPTIONS
            {
                break;
            }
            let next = self.pending_vad_commits.pop_front().unwrap();
            match self
                .commit_with_format(next.item_id, next.format, next.audio, &settings)
                .await
            {
                Ok(e) => {
                    events.extend(e);
                    any_create_response |= next.create_response;
                }
                Err(e) => events.push(protocol::error(e, None, None)),
            }
        }
        if any_create_response
            && !self.transcription
            && !self.pending_response.as_ref().is_some_and(|p| !p.explicit_input)
        {
            match self.start_or_queue_response(&json!({}), true).await {
                Ok(re) => events.extend(re),
                Err(e) => events.push(protocol::error(e, None, None)),
            }
        }
        let available = self.vad_commit_budget(&settings);
        if available > 0 && (settings.vad.is_some() || self.audio.has_deferred_stop()) {
            let (activities, _) = self.audio.drain_ready_vad(&settings, available);
            if !activities.is_empty() {
                events.extend(
                    self.handle_vad_activities(activities, &settings, None, true)
                        .await,
                );
            }
        }
        if self.idle.is_none() {
            self.arm_idle();
        }
        events
    }

    async fn try_start_pending_response(&mut self) -> Vec<Value> {
        let Some(mut pending) = self.pending_response.take() else {
            return vec![];
        };
        if !pending.explicit_input && !self.gateway.backend.capabilities().audio_in {
            let remaining = {
                let session = self.session.lock().await;
                let mut keys = Vec::new();
                for stored in &session.items {
                    for key in self.pending_transcriptions_for_item(&stored.id, &stored.item) {
                        if !keys.contains(&key) {
                            keys.push(key);
                        }
                    }
                }
                keys
            };
            if !remaining.is_empty()
                || !self.pending_vad_commits.is_empty()
                || self.audio.has_deferred_stop()
            {
                pending.required_transcriptions = remaining;
                self.pending_response = Some(pending);
                return vec![];
            }
        }
        match self.start(&pending.overrides, Some(pending.id)).await {
            Ok(e) => e,
            Err(e) => vec![protocol::error(e, None, None)],
        }
    }

    fn maybe_spawn_transcription(
        &mut self,
        item_id: &str,
        content_index: usize,
        format: String,
        bytes: Vec<u8>,
        settings: &audio::Settings,
    ) -> Vec<Value> {
        let caps = self.gateway.backend.capabilities();
        let wants_transcription = settings.transcription || self.transcription;
        if let Some(transcriber) = self.gateway.transcriber.clone() {
            // Run transcriber when explicitly requested OR when primary lacks audio_in.
            if !wants_transcription && caps.audio_in {
                return vec![];
            }
            let (tx, rx) = tokio::sync::mpsc::channel(TRANSCRIPTION_CHANNEL_CAP);
            let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
            let mut task_cancel = cancel_rx.clone();
            let usage = self.usage.as_ref().map(|u| {
                let child = u.child("audio_transcriptions");
                child.session(self.session_id.clone(), "explicit");
                child
            });
            let req = audio::TranscriptionRequest {
                item_id: item_id.to_owned(),
                format,
                audio: bytes,
                model: settings
                    .transcription_config
                    .as_ref()
                    .map(|c| c.model.clone()),
                language: settings
                    .transcription_config
                    .as_ref()
                    .and_then(|c| c.language.clone()),
                prompt: settings
                    .transcription_config
                    .as_ref()
                    .and_then(|c| c.prompt.clone()),
                cancel: cancel_rx,
                usage,
            };
            let task = tokio::spawn(async move {
                let stream = tokio::select! {
                    biased;
                    _ = wait_cancelled(&mut task_cancel) => return,
                    res = transcriber.transcribe_stream(req) => res,
                };
                let mut stream = match stream {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                };
                loop {
                    let next = tokio::select! {
                        biased;
                        _ = wait_cancelled(&mut task_cancel) => break,
                        item = stream.next() => item,
                    };
                    match next {
                        Some(ev) => {
                            if tx.send(ev).await.is_err() {
                                break;
                            }
                        }
                        None => break,
                    }
                }
            });
            let key = (item_id.to_owned(), content_index);
            self.transcription_states
                .insert(key.clone(), TranscriptionState::Pending);
            self.transcriptions.insert(
                key,
                ActiveTranscription {
                    rx,
                    cancel: cancel_tx,
                    task,
                },
            );
            vec![]
        } else if wants_transcription {
            vec![json!({
                "type": "conversation.item.input_audio_transcription.failed",
                "item_id": item_id,
                "content_index": content_index,
                "error": {
                    "type": "server_error",
                    "code": "transcription_not_configured",
                    "message": "No Transcriber configured for audio input"
                }
            })]
        } else {
            vec![]
        }
    }

    async fn handle_transcription(
        &mut self,
        key: TranscriptionKey,
        event: Option<Result<audio::TranscriptEvent, GatewayError>>,
    ) -> Vec<Value> {
        if !self.transcriptions.contains_key(&key) {
            return vec![];
        }
        let (item_id, content_index) = key.clone();
        match event {
            Some(Ok(audio::TranscriptEvent::Delta(delta))) => {
                vec![json!({
                    "type": "conversation.item.input_audio_transcription.delta",
                    "item_id": item_id,
                    "content_index": content_index,
                    "delta": delta,
                })]
            }
            Some(Ok(audio::TranscriptEvent::Completed {
                text,
                language,
                truncated,
            })) => {
                self.transcriptions.remove(&key);
                self.transcription_states.insert(
                    key.clone(),
                    TranscriptionState::Completed { text: text.clone() },
                );
                if truncated {
                    tracing::warn!(item_id = %item_id, content_index, ?language, "realtime transcription truncated at max output tokens");
                }
                // Populate transcript on the stored session item so wire_item / retrieve see it.
                {
                    let mut session = self.session.lock().await;
                    if let Ok(idx) = session.index_of(&item_id) {
                        if let Item::Message { content, .. } = &mut session.items[idx].item {
                            if let Some(Part::Audio { transcript, .. }) =
                                content.get_mut(content_index)
                            {
                                *transcript = Some(text.clone());
                            }
                        }
                    }
                }
                let mut events = vec![json!({
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": item_id,
                    "content_index": content_index,
                    "transcript": text,
                })];
                if let Some(pending) = self.pending_response.as_mut() {
                    pending.required_transcriptions.retain(|k| k != &key);
                }
                events.extend(self.drain_pending_vad_commits().await);
                if self
                    .pending_response
                    .as_ref()
                    .is_some_and(|p| p.required_transcriptions.is_empty())
                {
                    events.extend(self.try_start_pending_response().await);
                }
                events
            }
            Some(Err(err)) => self.fail_transcription(key, err).await,
            None => {
                let err = GatewayError::upstream("transcription stream ended without completion")
                    .with_code("transcription_failed");
                self.fail_transcription(key, err).await
            }
        }
    }

    async fn fail_transcription(
        &mut self,
        key: TranscriptionKey,
        err: GatewayError,
    ) -> Vec<Value> {
        let (item_id, content_index) = key.clone();
        self.transcriptions.remove(&key);
        let code = err.code.clone().unwrap_or_else(|| {
            if err.kind == ErrorKind::Overloaded {
                "sidecar_unavailable".into()
            } else {
                "transcription_failed".into()
            }
        });
        let message = err.message.clone();
        self.transcription_states.insert(
            key.clone(),
            TranscriptionState::Failed {
                code: code.clone(),
                message: message.clone(),
            },
        );
        let mut events = vec![json!({
            "type": "conversation.item.input_audio_transcription.failed",
            "item_id": item_id,
            "content_index": content_index,
            "error": {
                "type": err.openai_type(),
                "code": code,
                "message": message,
            }
        })];
        let depends = self
            .pending_response
            .as_ref()
            .is_some_and(|p| p.required_transcriptions.iter().any(|k| k == &key));
        if depends {
            let pending = self.pending_response.take().unwrap();
            let dep_err = GatewayError::new(
                err.kind,
                format!("input audio transcription failed for item '{item_id}' part {content_index}: {message}"),
            )
            .with_code(code);
            events.extend(self.fail_pending_response(pending, dep_err).await);
        }
        events.extend(self.drain_pending_vad_commits().await);
        events
    }

    async fn fail_pending_response(
        &mut self,
        pending: PendingResponse,
        error: GatewayError,
    ) -> Vec<Value> {
        let config = protocol::updated(
            &self.config,
            &pending.overrides,
            self.beta,
            true,
            self.gateway.synthesizer.is_some(),
        )
        .unwrap_or_else(|_| self.config.clone());
        let previous_item_id = self
            .session
            .lock()
            .await
            .items
            .last()
            .map(|item| item.id.clone());
        let generation_id = self.bump_generation();
        let mut active = response::Response {
            id: pending.id,
            generation_id,
            conversation_id: if pending.overrides["conversation"] == "none" {
                None
            } else {
                Some(self.conversation_id.clone())
            },
            metadata: pending
                .overrides
                .get("metadata")
                .cloned()
                .unwrap_or(Value::Null),
            output: vec![],
            usage: Default::default(),
            stream: Box::pin(futures::stream::empty()) as super::TurnStream,
            llm_done: None,
            tts: None,
            audio_out: false,
            audio_format: "pcm16".into(),
            beta: self.beta,
            previous_item_id,
            config,
        };
        let mut events = vec![
            json!({"type":"response.created","response":active.object("in_progress", Value::Null)}),
        ];
        events.extend(active.finish_turn(None, Some(error)));
        self.arm_idle();
        events
    }

    async fn cancel_pending_response(&mut self, pending: PendingResponse) -> Vec<Value> {
        let config = protocol::updated(
            &self.config,
            &pending.overrides,
            self.beta,
            true,
            self.gateway.synthesizer.is_some(),
        )
        .unwrap_or_else(|_| self.config.clone());
        let previous_item_id = self
            .session
            .lock()
            .await
            .items
            .last()
            .map(|item| item.id.clone());
        let generation_id = self.bump_generation();
        let mut active = response::Response {
            id: pending.id,
            generation_id,
            conversation_id: if pending.overrides["conversation"] == "none" {
                None
            } else {
                Some(self.conversation_id.clone())
            },
            metadata: pending
                .overrides
                .get("metadata")
                .cloned()
                .unwrap_or(Value::Null),
            output: vec![],
            usage: Default::default(),
            stream: Box::pin(futures::stream::empty()) as super::TurnStream,
            llm_done: None,
            tts: None,
            audio_out: false,
            audio_format: "pcm16".into(),
            beta: self.beta,
            previous_item_id,
            config,
        };
        let mut events = vec![
            json!({"type":"response.created","response":active.object("in_progress", Value::Null)}),
        ];
        events.extend(active.finish_turn(Some(StopReason::Cancelled), None));
        self.arm_idle();
        events
    }

    async fn client(&mut self, event: &Value) -> Result<Vec<Value>, GatewayError> {
        match string(event, "type")? {
            "session.update" | "transcription_session.update" => {
                if event["type"] == "transcription_session.update"
                    && !(self.beta && self.transcription)
                {
                    return Err(invalid(
                        "type",
                        "transcription_session.update requires a beta transcription session",
                    ));
                }
                let config = protocol::updated(
                    &self.config,
                    &event["session"],
                    self.beta,
                    false,
                    self.gateway.synthesizer.is_some(),
                )?;
                if !self.audio.is_empty()
                    && audio::settings(&config, self.beta)?.format
                        != audio::settings(&self.config, self.beta)?.format
                {
                    return Err(invalid(
                        "audio.input.format",
                        "clear or commit audio before changing format",
                    ));
                }
                self.config = config;
                self.idle = None;
                self.arm_idle();
                self.session.lock().await.system =
                    self.config["instructions"].as_str().map(str::to_owned);
                let mut events = vec![
                    json!({"type":if self.beta && self.transcription {"transcription_session.updated"} else {"session.updated"},"session":self.config}),
                ];
                events.extend(self.drain_pending_vad_commits().await);
                Ok(events)
            }
            "conversation.item.create" => {
                let settings = audio::settings(&self.config, self.beta)?;
                let item = protocol::parse_item(&event["item"], &settings.format)?;
                let item_id = event["item"].get("id").map_or_else(
                    || Ok(id("item")),
                    |v| {
                        v.as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| invalid("item.id", "id must be a string"))
                    },
                )?;
                let position = match event.get("previous_item_id") {
                    None | Some(Value::Null) => Position::End,
                    Some(v) if v == "root" => Position::Start,
                    Some(v) => Position::After {
                        item_id: v
                            .as_str()
                            .ok_or_else(|| invalid("previous_item_id", "must be a string"))?
                            .into(),
                    },
                };
                let mut decoded_audio_parts: Vec<(usize, String, Vec<u8>)> = Vec::new();
                if let Item::Message {
                    role: Role::User,
                    content,
                } = &item
                {
                    let audio_count = content
                        .iter()
                        .filter(|p| matches!(p, Part::Audio { .. }))
                        .count();
                    if audio_count > MAX_AUDIO_PARTS_PER_ITEM {
                        return Err(GatewayError::invalid(format!(
                            "too many input audio parts in one item (max {MAX_AUDIO_PARTS_PER_ITEM})"
                        ))
                        .with_param("item.content"));
                    }
                    self.check_transcription_capacity(audio_count, &settings)?;
                    decoded_audio_parts.reserve(audio_count);
                    for (content_index, part) in content.iter().enumerate() {
                        if let Part::Audio { format, data, .. } = part {
                            let bytes = audio::decode(data, format)?;
                            decoded_audio_parts.push((content_index, format.clone(), bytes));
                        }
                    }
                }
                let mut session = self.session.lock().await;
                session.apply_with_item_id(
                    SessionOp::Insert {
                        position,
                        item: item.clone(),
                    },
                    item_id.clone(),
                )?;
                let index = session.index_of(&item_id)?;
                let previous = index.checked_sub(1).map(|i| session.items[i].id.clone());
                drop(session);
                let mut events = self.item_events(&item_id, &item, previous);
                for (content_index, format, bytes) in decoded_audio_parts {
                    events.extend(self.maybe_spawn_transcription(
                        &item_id,
                        content_index,
                        format,
                        bytes,
                        &settings,
                    ));
                }
                Ok(events)
            }
            "conversation.item.retrieve" => {
                let item_id = string(event, "item_id")?;
                let session = self.session.lock().await;
                let index = session.index_of(item_id)?;
                let live = self
                    .active
                    .as_ref()
                    .and_then(|r| r.output.iter().find(|o| o.id == item_id));
                let wire = match live {
                    Some(o) => protocol::wire_item(item_id, &o.snapshot_item(), o.status, self.beta),
                    None => {
                        protocol::wire_item(item_id, &session.items[index].item, "completed", self.beta)
                    }
                };
                Ok(vec![
                    json!({"type":"conversation.item.retrieved","item":wire}),
                ])
            }
            "conversation.item.delete" => {
                let item_id = string(event, "item_id")?;
                self.session.lock().await.apply(SessionOp::Delete {
                    item_id: item_id.into(),
                })?;
                // Cancel all active transcriptions belonging to this deleted item immediately.
                self.transcriptions.retain(|(id, _), _| id != item_id);
                self.transcription_states.retain(|(id, _), _| id != item_id);
                let mut events = vec![
                    json!({"type":"conversation.item.deleted","item_id":item_id}),
                ];
                // Update or fail/cancel a queued PendingResponse waiting on the deleted item.
                let pending_action = if let Some(pending) = self.pending_response.as_mut() {
                    if pending
                        .required_transcriptions
                        .iter()
                        .any(|(id, _)| id == item_id)
                    {
                        if pending.explicit_input {
                            Some(Err(GatewayError::not_found(format!(
                                "referenced item '{item_id}' was deleted"
                            ))
                            .with_param("item_id")))
                        } else if pending.from_vad
                            && pending
                                .required_transcriptions
                                .iter()
                                .all(|(id, _)| id == item_id)
                        {
                            Some(Ok(true)) // cancel
                        } else {
                            pending
                                .required_transcriptions
                                .retain(|(id, _)| id != item_id);
                            if pending.required_transcriptions.is_empty() {
                                Some(Ok(false)) // ready to start
                            } else {
                                None
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                match pending_action {
                    Some(Err(err)) => {
                        let pending = self.pending_response.take().unwrap();
                        events.extend(self.fail_pending_response(pending, err).await);
                        events.extend(self.drain_pending_vad_commits().await);
                    }
                    Some(Ok(true)) => {
                        let pending = self.pending_response.take().unwrap();
                        events.extend(self.cancel_pending_response(pending).await);
                        events.extend(self.drain_pending_vad_commits().await);
                    }
                    Some(Ok(false)) | None => {
                        events.extend(self.drain_pending_vad_commits().await);
                        if self
                            .pending_response
                            .as_ref()
                            .is_some_and(|p| p.required_transcriptions.is_empty())
                        {
                            events.extend(self.try_start_pending_response().await);
                        }
                    }
                }
                Ok(events)
            }
            "conversation.item.truncate" => self.truncate_item(event).await,
            "input_audio_buffer.append" => {
                let settings = audio::settings(&self.config, self.beta)?;
                let budget = self.vad_commit_budget(&settings);
                if settings.vad.is_some() && budget == 0 {
                    return Err(GatewayError::new(
                        ErrorKind::Overloaded,
                        format!(
                            "too many concurrent input audio transcriptions in flight (max {MAX_INFLIGHT_TRANSCRIPTIONS})"
                        ),
                    )
                    .with_code("too_many_transcriptions"));
                }
                let (activities, _paused) =
                    self.audio
                        .append_with_limit(string(event, "audio")?, &settings, budget)?;
                if self.audio.speaking()
                    || !activities.is_empty()
                    || self.active.is_some()
                    || self.pending_response.is_some()
                    || !self.pending_vad_commits.is_empty()
                    || self.audio.has_deferred_stop()
                {
                    self.idle = None;
                } else if self.idle.is_none() {
                    self.arm_idle();
                }
                let event_id = event.get("event_id").and_then(Value::as_str);
                let events = self
                    .handle_vad_activities(activities, &settings, event_id, false)
                    .await;
                if !self.audio.speaking()
                    && self.active.is_none()
                    && self.pending_response.is_none()
                    && self.pending_vad_commits.is_empty()
                    && !self.audio.has_deferred_stop()
                    && self.idle.is_none()
                {
                    self.arm_idle();
                }
                Ok(events)
            }
            "input_audio_buffer.commit" => {
                let settings = audio::settings(&self.config, self.beta)?;
                self.check_transcription_capacity(1, &settings)?;
                let (id, bytes) = self.audio.commit(&settings)?;
                self.commit(id, bytes).await
            }
            "input_audio_buffer.clear" => {
                self.audio.clear();
                Ok(vec![json!({"type":"input_audio_buffer.cleared"})])
            }
            "response.create" => {
                if self.transcription {
                    return Err(invalid(
                        "type",
                        "transcription sessions cannot generate responses",
                    ));
                }
                self.start_or_queue_response(event.get("response").unwrap_or(&json!({})), false)
                    .await
            }
            "response.cancel" => {
                if let Some(active) = self.active.as_ref() {
                    if let Some(requested) = event.get("response_id") {
                        if requested != &active.id {
                            return Err(invalid(
                                "response_id",
                                "response_id does not match active response",
                            ));
                        }
                    }
                    self.session.lock().await.apply(SessionOp::Cancel)?;
                    Ok(self.finish(Some(StopReason::Cancelled), None).await)
                } else if let Some(pending) = self.pending_response.as_ref() {
                    if let Some(requested) = event.get("response_id") {
                        if requested != &pending.id {
                            return Err(invalid(
                                "response_id",
                                "response_id does not match active response",
                            ));
                        }
                    }
                    let pending = self.pending_response.take().unwrap();
                    // Cancel only this queued response's wait; leave item-level
                    // transcriptions running so subsequent responses can reuse them.
                    Ok(self.cancel_pending_response(pending).await)
                } else {
                    Err(invalid("response_id", "no response is in progress"))
                }
            }
            "output_audio_buffer.clear" => Err(GatewayError::unsupported(
                "output_audio_buffer.clear is only available over WebRTC and SIP, not WebSocket",
            )
            .with_param("type")),
            _ => Err(invalid("type", "unknown Realtime client event type")),
        }
    }

    async fn truncate_item(&mut self, event: &Value) -> Result<Vec<Value>, GatewayError> {
        let item_id = string(event, "item_id")?;
        let content_index = event["content_index"]
            .as_u64()
            .ok_or_else(|| invalid("content_index", "must be a non-negative integer"))?
            as usize;
        let end = event["audio_end_ms"]
            .as_u64()
            .filter(|n| *n <= u32::MAX as u64)
            .ok_or_else(|| {
                invalid("audio_end_ms", "must be a non-negative 32-bit integer")
            })? as u32;

        // Check whether item_id targets an active, unfinished output item.
        let active_target = self.active.as_ref().and_then(|active| {
            if active.conversation_id.is_none() {
                return None;
            }
            active
                .output
                .iter()
                .position(|o| o.id == item_id && !o.finished)
        });

        if let Some(k) = active_target {
            // STEP 1: Validate completely BEFORE cancelling TTS or dropping any stream!
            let (bytes_per_ms, total_bytes, keep) = {
                let active = self.active.as_ref().unwrap();
                let output = &active.output[k];
                let Item::Message {
                    role: Role::Assistant,
                    content,
                } = &output.item
                else {
                    return Err(invalid(
                        "item_id",
                        "only assistant audio messages can be truncated",
                    ));
                };
                let Some(Part::Audio { format, .. }) = content.get(content_index) else {
                    return Err(invalid(
                        "content_index",
                        "only audio content can be truncated, not text",
                    ));
                };
                let bytes_per_ms = audio::bytes_per_ms(format);
                let total_bytes = output.audio_bytes.len();
                let keep = end as usize * bytes_per_ms;
                if keep > total_bytes {
                    return Err(invalid(
                        "audio_end_ms",
                        "cannot truncate beyond audio duration",
                    ));
                }
                (bytes_per_ms, total_bytes, keep)
            };

            // STEP 2: Validation succeeded — cancel TTS, bump generation, trim audio + transcript,
            // sync to session, and finalize cleanly with zero resurrection!
            if let Some(active) = self.active.as_mut() {
                if let Some(tts) = active.tts.as_mut() {
                    tts.abort();
                }
                let output = &mut active.output[k];
                output.audio_bytes.truncate(keep);
                if let Item::Message { content, .. } = &mut output.item {
                    if let Some(Part::Audio { transcript, .. }) = content.get_mut(content_index) {
                        truncate_transcript(transcript, end, total_bytes, bytes_per_ms);
                    }
                }
            }
            self.bump_generation();
            let mut events = vec![
                json!({"type":"conversation.item.truncated","item_id":item_id,"content_index":content_index,"audio_end_ms":end}),
            ];
            events.extend(self.finish(Some(StopReason::Cancelled), None).await);
            return Ok(events);
        }

        // Branch 2: Older/historical finalized item in session — leave active generation untouched!
        let mut session = self.session.lock().await;
        let index = session.index_of(item_id)?;
        let (bytes_per_ms, total_bytes, keep, mut bytes) = {
            let Item::Message {
                role: Role::Assistant,
                content,
            } = &session.items[index].item
            else {
                return Err(invalid(
                    "item_id",
                    "only assistant audio messages can be truncated",
                ));
            };
            let Some(Part::Audio { format, data, .. }) = content.get(content_index) else {
                return Err(invalid(
                    "content_index",
                    "only audio content can be truncated, not text",
                ));
            };
            let bytes = audio::decode_stored(data, format)?;
            let bytes_per_ms = audio::bytes_per_ms(format);
            let total_bytes = bytes.len();
            let keep = end as usize * bytes_per_ms;
            if keep > total_bytes {
                return Err(invalid(
                    "audio_end_ms",
                    "cannot truncate beyond audio duration",
                ));
            }
            (bytes_per_ms, total_bytes, keep, bytes)
        };
        bytes.truncate(keep);
        session.apply(SessionOp::Truncate {
            item_id: item_id.into(),
            content_index,
            keep_chars: None,
            audio_end_ms: Some(end),
        })?;
        let Item::Message { content, .. } = &mut session.items[index].item else {
            unreachable!()
        };
        let Part::Audio {
            data, transcript, ..
        } = &mut content[content_index]
        else {
            unreachable!()
        };
        truncate_transcript(transcript, end, total_bytes, bytes_per_ms);
        *data = STANDARD.encode(bytes);
        Ok(vec![
            json!({"type":"conversation.item.truncated","item_id":item_id,"content_index":content_index,"audio_end_ms":end}),
        ])
    }

    async fn commit(
        &mut self,
        item_id: String,
        bytes: Vec<u8>,
    ) -> Result<Vec<Value>, GatewayError> {
        let settings = audio::settings(&self.config, self.beta)?;
        self.check_transcription_capacity(1, &settings)?;
        self.commit_with_format(item_id, settings.format.clone(), bytes, &settings)
            .await
    }

    async fn commit_with_format(
        &mut self,
        item_id: String,
        format: String,
        bytes: Vec<u8>,
        settings: &audio::Settings,
    ) -> Result<Vec<Value>, GatewayError> {
        if bytes.len() > audio::max_bytes_for_format(&format) {
            return Err(audio::audio_limit_error(&format));
        }
        if self.will_spawn_transcription(settings)
            && self.transcriptions.len() >= MAX_INFLIGHT_TRANSCRIPTIONS
        {
            return Err(GatewayError::new(
                ErrorKind::Overloaded,
                format!(
                    "too many concurrent input audio transcriptions in flight (max {MAX_INFLIGHT_TRANSCRIPTIONS})"
                ),
            )
            .with_code("too_many_transcriptions"));
        }
        let item = Item::Message {
            role: Role::User,
            content: vec![Part::Audio {
                format: format.clone(),
                data: STANDARD.encode(&bytes),
                transcript: None,
            }],
        };
        let mut session = self.session.lock().await;
        let previous = session.items.last().map(|i| i.id.clone());
        session.apply_with_item_id(
            SessionOp::Insert {
                position: Position::End,
                item: item.clone(),
            },
            item_id.clone(),
        )?;
        drop(session);
        let mut events = vec![
            json!({"type":"input_audio_buffer.committed","item_id":item_id,"previous_item_id":previous}),
        ];
        events.extend(self.item_events(&item_id, &item, previous));
        events.extend(self.maybe_spawn_transcription(&item_id, 0, format, bytes, settings));
        Ok(events)
    }

    fn pending_transcriptions_for_item(
        &self,
        item_id: &str,
        item: &Item,
    ) -> Vec<TranscriptionKey> {
        let mut keys = Vec::new();
        if let Item::Message {
            role: Role::User,
            content,
        } = item
        {
            for (content_index, part) in content.iter().enumerate() {
                if matches!(part, Part::Audio { .. }) {
                    let key = (item_id.to_owned(), content_index);
                    if matches!(
                        self.transcription_states.get(&key),
                        Some(TranscriptionState::Pending)
                    ) {
                        keys.push(key);
                    }
                }
            }
        }
        keys
    }

    async fn start_or_queue_response(
        &mut self,
        overrides: &Value,
        from_vad: bool,
    ) -> Result<Vec<Value>, GatewayError> {
        if self.active.is_some() || self.pending_response.is_some() {
            return Err(invalid(
                "response",
                "conversation already has an active response",
            ));
        }
        // Validate overrides synchronously before queuing so schema errors report immediately.
        let config = protocol::updated(
            &self.config,
            overrides,
            self.beta,
            true,
            self.gateway.synthesizer.is_some(),
        )?;
        let caps = self.gateway.backend.capabilities();
        let mut pending_keys = Vec::new();
        if let Some(input) = overrides.get("input") {
            let arr = input
                .as_array()
                .ok_or_else(|| invalid("response.input", "input must be an array"))?;
            let format = audio::settings(&config, self.beta)?.format;
            let session = self.session.lock().await;
            for item in arr {
                if item["type"] == "item_reference" {
                    let ref_id = string(item, "id")?;
                    let idx = session.index_of(ref_id)?;
                    if !caps.audio_in {
                        for key in
                            self.pending_transcriptions_for_item(ref_id, &session.items[idx].item)
                        {
                            if !pending_keys.contains(&key) {
                                pending_keys.push(key);
                            }
                        }
                    }
                } else {
                    let _ = protocol::parse_item(item, &format)?;
                }
            }
        } else if !caps.audio_in {
            let session = self.session.lock().await;
            for stored in &session.items {
                for key in self.pending_transcriptions_for_item(&stored.id, &stored.item) {
                    if !pending_keys.contains(&key) {
                        pending_keys.push(key);
                    }
                }
            }
        }
        if !caps.audio_in && !pending_keys.is_empty() {
            self.idle = None;
            self.pending_response = Some(PendingResponse {
                id: id("resp"),
                overrides: overrides.clone(),
                required_transcriptions: pending_keys,
                explicit_input: overrides.get("input").is_some(),
                from_vad,
            });
            return Ok(vec![]);
        }
        self.start(overrides, None).await
    }

    async fn start(
        &mut self,
        overrides: &Value,
        preset_id: Option<String>,
    ) -> Result<Vec<Value>, GatewayError> {
        let usage = self.usage.as_ref().map(|u| u.child("realtime"));
        if let Some(scope) = &usage {
            scope.session(self.session.lock().await.id.0.clone(), "explicit");
        }
        let result = self.start_accounted(overrides, usage.clone(), preset_id).await;
        if let (Err(error), Some(scope)) = (&result, usage) {
            scope.finished(error.status());
        }
        result
    }

    /// Project a single session item into what the primary backend sees.
    /// - `Role::Assistant` `Part::Audio { transcript: Some(t), .. }` -> `Part::Text { text: t }`
    ///   so Turn 2 works on text-only primary models.
    /// - `Role::User` `Part::Audio`:
    ///   - If `caps.audio_in == true`: preserved verbatim!
    ///   - If `caps.audio_in == false`:
    ///     - `Completed { text }` -> `Part::Text { text }`
    ///     - `Failed { code, message }` -> excluded from implicit history (`explicit_ref == false`),
    ///       or explicit error when referenced via `item_reference` (`explicit_ref == true`)!
    fn project_item(
        &self,
        item_id: Option<&str>,
        item: &Item,
        audio_in: bool,
        explicit_ref: bool,
    ) -> Result<Option<Item>, GatewayError> {
        let Item::Message { role, content } = item else {
            return Ok(Some(item.clone()));
        };
        match role {
            Role::Assistant => {
                let projected: Vec<Part> = content
                    .iter()
                    .map(|p| match p {
                        Part::Audio {
                            transcript: Some(t),
                            ..
                        } => Part::Text { text: t.clone() },
                        other => other.clone(),
                    })
                    .collect();
                Ok(Some(Item::Message {
                    role: *role,
                    content: projected,
                }))
            }
            Role::User if !audio_in => {
                let mut projected = Vec::with_capacity(content.len());
                for (content_index, part) in content.iter().enumerate() {
                    match part {
                        Part::Audio { transcript, .. } => {
                            let state = item_id.and_then(|id| {
                                self.transcription_states
                                    .get(&(id.to_owned(), content_index))
                            });
                            match state {
                                Some(TranscriptionState::Completed { text }) => {
                                    projected.push(Part::Text { text: text.clone() });
                                }
                                Some(TranscriptionState::Failed { code, message }) => {
                                    if explicit_ref {
                                        let ref_id = item_id.unwrap_or("<unknown>");
                                        return Err(GatewayError::invalid(format!(
                                            "referenced audio item '{ref_id}' part {content_index} failed transcription: {message}"
                                        ))
                                        .with_code(code.clone()));
                                    }
                                    // Implicit history replay: isolate failed audio parts so
                                    // healthy parts/turns in the same session succeed.
                                }
                                _ => {
                                    if let Some(t) = transcript {
                                        projected.push(Part::Text { text: t.clone() });
                                    } else {
                                        projected.push(part.clone());
                                    }
                                }
                            }
                        }
                        other => projected.push(other.clone()),
                    }
                }
                if projected.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(Item::Message {
                        role: *role,
                        content: projected,
                    }))
                }
            }
            _ => Ok(Some(item.clone())),
        }
    }

    async fn start_accounted(
        &mut self,
        overrides: &Value,
        usage: Option<crate::usage::UsageHandle>,
        preset_id: Option<String>,
    ) -> Result<Vec<Value>, GatewayError> {
        if self.active.is_some() {
            return Err(invalid(
                "response",
                "conversation already has an active response",
            ));
        }
        let config = protocol::updated(
            &self.config,
            overrides,
            self.beta,
            true,
            self.gateway.synthesizer.is_some(),
        )?;
        let audio_settings = audio::settings(&config, self.beta)?;
        let caps = self.gateway.backend.capabilities();
        let session = self.session.lock().await;
        let mut projection_error: Option<GatewayError> = None;
        let items = if let Some(input) = overrides.get("input") {
            let input = input
                .as_array()
                .ok_or_else(|| invalid("response.input", "input must be an array"))?;
            let mut items = vec![];
            for item in input {
                if item["type"] == "item_reference" {
                    let ref_id = string(item, "id")?;
                    let idx = session.index_of(ref_id)?;
                    match self.project_item(Some(ref_id), &session.items[idx].item, caps.audio_in, true)
                    {
                        Ok(Some(projected)) => items.push(projected),
                        Ok(None) => {}
                        Err(e) => {
                            projection_error = Some(e);
                            break;
                        }
                    }
                } else {
                    let parsed = protocol::parse_item(item, &audio_settings.format)?;
                    match self.project_item(None, &parsed, caps.audio_in, true) {
                        Ok(Some(projected)) => items.push(projected),
                        Ok(None) => {}
                        Err(e) => {
                            projection_error = Some(e);
                            break;
                        }
                    }
                }
            }
            items
        } else {
            let mut items = Vec::with_capacity(session.items.len());
            for stored in &session.items {
                if let Some(projected) =
                    self.project_item(Some(&stored.id), &stored.item, caps.audio_in, false)?
                {
                    items.push(projected);
                }
            }
            items
        };
        let mut turn = protocol::turn(&config, self.beta, items)?;
        turn.session = Some(session.id.clone());
        turn.tape = self.tape.clone();
        super::driver::account_request(&mut turn, usage.clone(), overrides, true);
        if let Some(scope) = &usage {
            // The turn as the backend sees it: the realtime log has no single wire request.
            scope.log_request(|| {
                json!({"type":"realtime.turn","conversation_id":self.conversation_id,
                "model":turn.requested_model,"instructions":turn.system,"tools":turn.tools,"items":turn.items})
            });
        }
        self.turn_usage = usage;
        drop(session);

        let generation_id = self.bump_generation();
        let has_audio = turn.items.iter().any(|i| {
            matches!(i, Item::Message { content, .. } if content.iter().any(|p| matches!(p, Part::Audio { .. })))
        });
        let has_image = turn.items.iter().any(|i| {
            matches!(i, Item::Message { content, .. } if content.iter().any(|p| matches!(p, Part::Image { .. })))
        });
        let audio_out = protocol::audio_out_enabled(&config, self.beta);

        let mut tts_init_error: Option<GatewayError> = None;
        let mut active_tts: Option<response::ActiveTts> = None;

        let stream_res = if let Some(err) = projection_error {
            Err(err)
        } else if has_audio && !caps.audio_in {
            Err(GatewayError::unsupported(
                "backend lacks audio_in capability; configure an audio-capable backend",
            ))
        } else if has_image && !caps.vision {
            Err(GatewayError::unsupported("backend lacks vision capability"))
        } else {
            if audio_out {
                if let Some(synthesizer) = self.gateway.synthesizer.clone() {
                    let (tts_tx, text_rx) =
                        tokio::sync::mpsc::channel::<String>(TTS_TEXT_CHANNEL_CAP);
                    let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
                    let req = audio::SynthesisRequest {
                        generation_id,
                        voice: audio_settings.voice.clone(),
                        language: None,
                        format: audio_settings.output_format.clone(),
                    };
                    // Poll synthesizer stream initialization concurrently in `serve()`
                    // so providers awaiting the first text chunk cannot deadlock and
                    // cancellation/barge-in/disconnect/expiry remain immediately responsive.
                    let init = synthesizer.synthesize_stream(req, text_rx, cancel_rx);
                    active_tts = Some(response::ActiveTts {
                        tx: Some(tts_tx),
                        permit: None,
                        reserve: None,
                        init: Some(init),
                        rx: None,
                        cancel: cancel_tx,
                        audio_done: false,
                    });
                } else {
                    tts_init_error = Some(GatewayError::unsupported(
                        "audio output is unavailable: no Synthesizer configured; request [\"text\"]",
                    ));
                }
            }
            if let Some(err) = tts_init_error.clone() {
                Err(err)
            } else {
                let gateway = self.gateway.clone();
                let stream = async_stream::try_stream! {
                    tracing::info!(protocol = "realtime", transport = "websocket", items = turn.items.len(), "gateway turn");
                    let mut upstream = gateway.run(turn).await?;
                    while let Some(event) = upstream.next().await {
                        yield event?;
                    }
                };
                Ok(Box::pin(stream) as super::TurnStream)
            }
        };

        let (stream, error) = match stream_res {
            Ok(s) => (s, None),
            Err(e) => (
                Box::pin(futures::stream::empty()) as super::TurnStream,
                Some(e),
            ),
        };
        let previous_item_id = self
            .session
            .lock()
            .await
            .items
            .last()
            .map(|item| item.id.clone());
        let active = response::Response {
            id: preset_id.unwrap_or_else(|| id("resp")),
            generation_id,
            conversation_id: if overrides["conversation"] == "none" {
                None
            } else {
                Some(self.conversation_id.clone())
            },
            metadata: overrides.get("metadata").cloned().unwrap_or(Value::Null),
            output: vec![],
            usage: Default::default(),
            stream,
            llm_done: None,
            tts: active_tts,
            audio_out,
            audio_format: audio_settings.output_format,
            beta: self.beta,
            previous_item_id,
            config,
        };
        let mut events = vec![
            json!({"type":"response.created","response":active.object("in_progress", Value::Null)}),
        ];
        let (tx, rx) = tokio::sync::watch::channel(false);
        self.session.lock().await.running = Some(tx);
        self.cancel = Some(rx);
        self.active = Some(active);
        self.idle = None;
        if let Some(e) = error {
            if let Some(tts_err) = tts_init_error {
                events.push(protocol::error(
                    tts_err.clone(),
                    None,
                    tts_err.code.as_deref(),
                ));
            }
            events.extend(self.finish(None, Some(e)).await);
        }
        Ok(events)
    }

    async fn sync_output(&mut self) {
        let Some(active) = &mut self.active else {
            return;
        };
        if active.conversation_id.is_none() {
            return;
        }
        if !active
            .output
            .iter()
            .any(|o| !o.synced_final && (!o.published || o.finished))
        {
            return;
        }
        let mut session = self.session.lock().await;
        for output in &mut active.output {
            if output.synced_final || (output.published && !output.finished) {
                continue;
            }
            let exists = session.items.iter().any(|i| i.id == output.id);
            // A client may delete an announced output item during generation.
            if output.published && !exists {
                continue;
            }
            // Keep raw audio bytes solely on `Output::audio_bytes` while live;
            // initial publish registers the item shell without base64-encoding
            // audio per chunk, and `Response::finish` materializes the final
            // base64 payload into `output.item` once before final sync.
            let item = output.item.clone();
            let op = if exists {
                SessionOp::Edit {
                    item_id: output.id.clone(),
                    item,
                }
            } else {
                SessionOp::Append { items: vec![item] }
            };
            let outcome = if matches!(op, SessionOp::Append { .. }) {
                session.apply_with_item_id(op, output.id.clone())
            } else {
                session.apply(op)
            };
            if let Err(e) = outcome {
                tracing::warn!(error=%e, "Realtime history update failed");
            } else {
                output.published = true;
                output.synced_final = output.finished;
            }
        }
    }

    async fn finish(
        &mut self,
        stop: Option<StopReason>,
        error: Option<GatewayError>,
    ) -> Vec<Value> {
        self.cancel = None;
        let Some(active) = self.active.as_mut() else {
            return vec![];
        };
        let mut bumped = false;
        if let Some(tts) = active.tts.as_mut() {
            if !tts.audio_done
                || matches!(stop, Some(StopReason::Cancelled))
                || error.is_some()
            {
                tts.abort();
                bumped = true;
            } else {
                tts.close_input();
            }
        }
        let usage = self.turn_usage.take();
        if let Some(usage) = &usage {
            usage.tokens(
                active.usage.input_tokens.into(),
                active.usage.cached_input_tokens.into(),
                active.usage.output_tokens.into(),
                active.usage.reasoning_tokens.into(),
            );
            if matches!(stop, Some(StopReason::Cancelled)) {
                usage.stop("cancelled");
            }
            if let Some(error) = &error {
                usage.engine_error(error.anthropic_type());
            }
            usage.finished(if error.is_some() { 500 } else { 200 });
        }
        let events = active.finish_turn(stop, error);
        if let Some(usage) = usage {
            if let Some(done) = events.iter().rev().find(|e| e["type"] == "response.done") {
                usage.log_response(|| done["response"].clone());
            }
        }
        self.sync_output().await;
        self.active.take();
        if bumped {
            self.bump_generation();
        }
        let mut session = self.session.lock().await;
        session.running = None;
        drop(session);
        self.arm_idle();
        events
    }

    async fn finish_evicted(&mut self) -> Vec<Value> {
        self.cancel = None;
        let Some(active) = self.active.as_mut() else {
            return vec![];
        };
        if let Some(tts) = active.tts.as_mut() {
            tts.abort();
        }
        let response_id = active.id.clone();
        let evicted_generation_id = active.generation_id;
        let usage = self.turn_usage.take();
        if let Some(usage) = &usage {
            usage.tokens(
                active.usage.input_tokens.into(),
                active.usage.cached_input_tokens.into(),
                active.usage.output_tokens.into(),
                active.usage.reasoning_tokens.into(),
            );
            usage.stop("evicted");
            usage.engine_error("evicted_for_primary_kv");
            usage.finished(503);
        }
        let mut events = vec![json!({
            "type": "response.cancelled",
            "response_id": response_id,
            "response_generation_id": evicted_generation_id,
            "reason": "evicted",
        })];
        events.extend(active.finish_turn_evicted());
        if let Some(usage) = usage {
            if let Some(done) = events.iter().rev().find(|e| e["type"] == "response.done") {
                usage.log_response(|| done["response"].clone());
            }
        }
        self.sync_output().await;
        self.active.take();
        self.bump_generation();
        let mut session = self.session.lock().await;
        session.running = None;
        drop(session);
        self.arm_idle();
        events
    }

    fn arm_idle(&mut self) {
        if self.audio.speaking()
            || self.active.is_some()
            || self.pending_response.is_some()
            || !self.pending_vad_commits.is_empty()
            || self.audio.has_deferred_stop()
        {
            self.idle = None;
            return;
        }
        self.idle = audio::settings(&self.config, self.beta)
            .ok()
            .and_then(|s| s.vad)
            .and_then(|v| v.idle_timeout_ms)
            .map(|ms| tokio::time::Instant::now() + std::time::Duration::from_millis(ms));
    }
}
