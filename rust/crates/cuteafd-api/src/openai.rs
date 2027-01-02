//! Official V4.1 protocol conversion and bounded handoff to a CUDA owner.
use axum::{
    body::Body,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
pub use deepseek_recipe::stream::{InferenceChunk, InferenceFinishReason, PromptUsage};
use deepseek_recipe::{
    openai::ChatCompletionRequest,
    request::{ConversionOptions, ProtocolRequest},
    response::ProtocolResponse,
    util::append_delta::AppendDelta,
};
use deepseek_recipe_encoding::{v4::dsv4::DeepseekV4Encoding, PromptEncoding};
use deepseek_recipe_core::conversation::ReasoningEffort;
use cuteafd_core::TargetSamplingParams;
use futures::StreamExt;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

/// The original V4.1 checkpoint's id: the served name when no snapshot names one.
pub const MODEL: &str = "deepseek-ai/DeepSeek-V4.1-Flash";
pub use chat::deepseek::v41_turns::V41Turns;

/// The Hugging Face repository id a hub snapshot path names
/// (`.../models--ORG--NAME/snapshots/REV`).
pub fn snapshot_model_id(snapshot: &std::path::Path) -> Option<String> {
    snapshot.ancestors().find_map(|dir| {
        let name = dir.file_name()?.to_str()?.strip_prefix("models--")?;
        let (org, model) = name.split_once("--")?;
        Some(format!("{org}/{model}"))
    })
}

/// DeepSeek V4/V4.1 `<｜end▁of▁sentence｜>`.
pub const DEEPSEEK_EOS_TOKEN_ID: u32 = 1;
/// DeepSeek V4/V4.1 `</think>`.
const DEEPSEEK_THINK_CLOSE_TOKEN_ID: u32 = 128_822;

/// Prompt rendering and output parsing a served model uses.
#[derive(Debug, Clone)]
pub enum ModelEncoding {
    DeepseekV4,
    DeepseekV41,
    /// GLM 5.x: the checkpoint's chat template and GLM XML tool calls.
    Glm(Arc<glm5::GlmEncoding>),
    /// Qwen 3.8 Flash Next: the checkpoint's chat template and Qwen3-Coder XML tool calls.
    Qwen(Arc<qwen4::QwenEncoding>),
    /// LiquidAI LFM3: checkpoint chat template with BOS / preserved thinking and XML tool calls.
    Lfm3(Arc<lfm3::Lfm3Encoding>),
    Qwen4Moe(Arc<qwen4_moe::Qwen4MoeEncoding>),
    Kimi(Arc<kimi::KimiEncoding>),
    Step5(Arc<step5::Step5Encoding>),
    /// Muse Spark: the checkpoint's template and recipient-addressed messages.
    Muse(Arc<muse::MuseEncoding>),
    /// Mistral instruct (native Tekken or HF template), `[THINK]` reasoning
    /// and `[TOOL_CALLS]name[ARGS]{json}` calls.
    Mistral(Arc<mistral::MistralEncoding>),
    MiniMax(Arc<minimax::MiniMaxEncoding>),
    Inkling(Arc<inkling2::InklingEncoding>),
    /// Hy4-flash: checkpoint chat template, `<think:opensource>` reasoning and `:opensource` XML tool calls.
    Hy4Flash(Arc<hy4_flash::Hy4Encoding>),
    Ernie55Flash(Arc<ernie55_flash::ErnieEncoding>),
    /// Ling-3.3-flash: native role template, implicit reasoning close and GLM XML.
    Ling3(Arc<ling3::LingEncoding>),
    Ergo(Arc<ergo::ErgoEncoding>),
}

impl ModelEncoding {
    pub fn requires_generated_token_ids(&self) -> bool { matches!(self, Self::Qwen4Moe(_)) }

    /// Whether the active chat renderer can render a thinking-off request.
    pub fn supports_thinking_off(&self) -> bool {
        match self {
            Self::Step5(encoding) => encoding.supports_thinking_off(),
            Self::Mistral(encoding) => encoding.supports_thinking_off(),
            Self::MiniMax(encoding) => encoding.supports_thinking_off(),
            _ => true,
        }
    }

    /// Whether chat accepts tool definitions; advertised on `/v1/models` so
    /// clients need not infer it from a rejection. Every family renders and
    /// parses its checkpoint's tool protocol.
    pub fn supports_tools(&self) -> bool { true }

    /// Native chat supports JSON-schema answers and strict tool schemas on
    /// every tool-capable encoding: the shared builder constructs constraints
    /// and validates complete outputs. Text-only encodings refuse both.
    /// This is path availability, not a claim that every schema compiles or
    /// that a model has passed a generated-output quality probe.
    pub fn supports_structured_outputs(&self) -> bool {
        self.supports_tools()
    }

    /// The checkpoint's end-of-sequence token ids.
    pub fn eos_token_ids(&self) -> Vec<u32> {
        match self {
            Self::DeepseekV4 | Self::DeepseekV41 => vec![DEEPSEEK_EOS_TOKEN_ID],
            Self::Glm(encoding) => encoding.tokens().eos.clone(),
            Self::Qwen(encoding) => encoding.tokens().eos.clone(),
            Self::Lfm3(encoding) => encoding.tokens().eos.clone(),
            Self::Qwen4Moe(encoding) => encoding.stop_token_ids().to_vec(),
            Self::Kimi(encoding) => encoding.eos_token_ids(),
            Self::Step5(encoding) => encoding.tokens().eos.clone(),
            Self::Muse(encoding) => encoding.tokens().eos.clone(),
            Self::Mistral(encoding) => encoding.tokens().eos.clone(),
            Self::MiniMax(encoding) => encoding.tokens().eos.clone(),
            Self::Inkling(encoding) => encoding.tokens().eos.clone(),
            Self::Hy4Flash(encoding) => encoding.tokens().eos.clone(),
            Self::Ernie55Flash(encoding) => encoding.eos_token_ids(),
            Self::Ling3(encoding) => encoding.tokens().eos.clone(),
            Self::Ergo(encoding) => encoding.tokens().eos.clone(),
        }
    }

    fn reasoning_close(&self, tools_declared: bool) -> Option<constraints::ReasoningClose> {
        use constraints::ReasoningClose::{Text, Token, Glm, Hy4};
        Some(match self {
            Self::DeepseekV4 | Self::DeepseekV41 => Text(DEEPSEEK_THINK_CLOSE_TOKEN_ID, "</think>"),
            Self::Glm(encoding) => Glm(encoding.tokens().think_close, tools_declared),
            Self::Qwen(encoding) => Text(encoding.tokens().think_close, qwen4::parser::THINK_CLOSE),
            Self::Lfm3(encoding) => Text(encoding.tokens().think_close, lfm3::parser::THINK_CLOSE),
            Self::Step5(encoding) => Text(encoding.tokens().think_close, qwen4::parser::THINK_CLOSE),
            Self::Hy4Flash(encoding) => Hy4(encoding.tokens().think_close),
            Self::Ernie55Flash(encoding) => Text(encoding.think_close_token_id(), ernie55_flash::THINK_END),
            Self::Ergo(encoding) => Text(encoding.tokens().think_close, ergo::THINK_CLOSE),
            Self::Qwen4Moe(_) => Token(qwen4_moe::output::THINK_CLOSE),
            // Separate channel grammars below.
            Self::Kimi(_) | Self::Mistral(_) | Self::MiniMax(_) | Self::Inkling(_) |
            Self::Ling3(_) | Self::Muse(_) => return None,
        })
    }
}

/// Availability is explicit so a template can never stand in for an encoder.
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct MediaCapabilities {
    pub vision: bool,
    pub audio: bool,
    /// Why no encoder is loaded, when `VISION` alone cannot change that.
    #[serde(skip)]
    pub vision_refusal: Option<&'static str>,
}

static MEDIA_INPUT_POLICY: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
/// Restrict inputs according to launcher policy; enabling never creates a capability.
pub fn set_media_input_policy(vision: bool, audio: bool) {
    let _ = MEDIA_INPUT_POLICY.set((vision, audio));
}

/// Startup owners follow the same explicit input policy as request validation.
pub fn vision_input_enabled() -> bool {
    MEDIA_INPUT_POLICY.get().map_or(true, |policy| policy.0)
}

/// The served model's public id, prompt encoding and EOS token ids.
#[derive(Debug, Clone)]
pub struct ModelProfile {
    /// Carry a server-generated receipt to engines that trace first prefill dispatch.
    pub trace_prefill: bool,
    /// Process diagnostics collected only by `/v1/stats` on a blocking worker.
    pub stats_diagnostics: Option<fn(&mut Value)>,
    pub expert_usage: cuteafd_core::expert_usage::Reader,
    /// What the admin routes read and steer; `None` answers that there is no online paging.
    pub expert_paging: Option<Arc<dyn ExpertPaging>>,
    pub literal_tokens: Arc<cuteafd_loader_io::LiteralTokens>,
    pub engine_health: Option<health::HealthWitness>,
    /// Live readiness for remote vision; absent on existing local serving paths.
    pub vision_health: Option<Arc<std::sync::atomic::AtomicBool>>,
    pub media_preparer: Option<Arc<media::MediaPreparer>>,
    /// Fidelity feature overrides only; never advertises a loaded vision encoder.
    pub probe_media_preparer: Option<Arc<media::MediaPreparer>>,
    pub grouped_images: bool,
    paired_video: bool,
    ling_video: Option<media::LingVideo>,
    pub audio_preparer: Option<Arc<media::audio::AudioPreparer>>,
    pub audio_health: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Loaded encoder capabilities, not checkpoint metadata or requested placement.
    pub capabilities: MediaCapabilities,
    pub id: String,
    pub encoding: ModelEncoding,
    /// Token ids that end generation. Requests carry these (plus any
    /// family turn markers) in `NativeRequest::stop_token_ids`.
    pub eos_token_ids: Vec<u32>,
    /// Mount the API gateway (Messages, Responses, Realtime) over this engine.
    pub gateway: Option<Arc<GatewayMount>>,
    /// V4.1 thinking-history rule, chosen from the served checkpoint's lineage.
    pub v41_turns: V41Turns,
    /// The serving snapshot whose tokenizer `with_tokenizer` loaded: the exact
    /// chat count (`BENCH_COUNT_PATH`) encodes with it, gateway on or off.
    pub tokenizer_snapshot: Option<std::path::PathBuf>,
    /// Optional in-process multi-model sidecar router mounted ahead of all
    /// `/v1/*` inference and `/v1/models` routes (`None` when off: zero overhead).
    pub sidecars: Option<Arc<crate::sidecar::SidecarRouter>>,
}

/// How the serving router mounts the gateway front ends over its engine.
pub struct GatewayMount {
    pub models: crate::gateway::ModelMap,
    /// Tokenizer snapshot for exact `count_tokens`.
    pub snapshot: Option<std::path::PathBuf>,
    pub search: Option<Arc<dyn crate::gateway::SearchProvider>>,
    /// Streaming speech-to-text transcriber for `/v1/realtime` input audio.
    pub transcriber: Option<Arc<dyn crate::gateway::Transcriber>>,
    /// Streaming text-to-speech synthesizer for `/v1/realtime` audio output.
    pub synthesizer: Option<Arc<dyn crate::gateway::Synthesizer>>,
    /// Refuses gateway turns while the in-server benchmark owns the engine.
    pub gate: Option<crate::gateway::TurnGate>,
    /// Which browser origins may open Responses/Realtime sockets.
    pub origins: crate::gateway::OriginPolicy,
}

impl std::fmt::Debug for GatewayMount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GatewayMount").field("models", &self.models).field("snapshot", &self.snapshot)
            .field("search", &self.search.as_ref().map(|s| s.name().to_owned()))
            .field("transcriber", &self.transcriber.is_some())
            .field("synthesizer", &self.synthesizer.is_some())
            .field("gate", &self.gate.is_some()).finish()
    }
}

impl ModelProfile {
    /// A profile whose EOS ids come from `encoding`.
    pub fn new(id: impl Into<String>, encoding: ModelEncoding) -> Self {
        let eos_token_ids = encoding.eos_token_ids();
        let capabilities = MediaCapabilities { vision: matches!(encoding, ModelEncoding::DeepseekV41), audio: false, vision_refusal: None };
        Self { trace_prefill: false, stats_diagnostics: None, expert_usage: Default::default(), expert_paging: None, id: id.into(), encoding, eos_token_ids, capabilities, engine_health: None, media_preparer: None, probe_media_preparer: None, grouped_images: false, paired_video: false, ling_video: None, vision_health: None,
            audio_preparer: None, audio_health: None, gateway: None, v41_turns: V41Turns::default(), tokenizer_snapshot: None, sidecars: None,
            literal_tokens: Arc::new(cuteafd_loader_io::LiteralTokens::new([
                "<｜deepseek_image｜>", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>",
                "<｜User｜>", "<｜Assistant｜>", "<｜System｜>", "<think>", "</think>", "｜DSML｜",
                "<|image_pad|>", "<|image|>", "<|audio_pad|>", "<|im_start|>", "<|im_end|>",
                kimi::OPEN, kimi::CLOSE, kimi::SEP, kimi::END,
            ].into_iter().map(str::to_owned))) }
    }

    /// Load the complete added-token vocabulary, including non-special media
    /// markers. Serving installs this independently of gateway availability.
    pub fn with_tokenizer(mut self, snapshot: &std::path::Path) -> anyhow::Result<Self> {
        self.literal_tokens = Arc::new(cuteafd_loader_io::LiteralTokens::from_snapshot(snapshot)?);
        self.tokenizer_snapshot = Some(snapshot.to_path_buf());
        Ok(self)
    }

    /// Select the V4.1 history rule from the checkpoint's own lineage.
    pub fn with_v41_turns(mut self, turns: V41Turns) -> Self {
        self.v41_turns = turns;
        self
    }

    /// Attach an in-process multi-model sidecar router ahead of `/v1/*` routes.
    pub fn with_sidecars(mut self, sidecars: Arc<crate::sidecar::SidecarRouter>) -> Self {
        self.sidecars = Some(sidecars);
        self
    }

    /// Install only after the matching encoder is loaded and ready. A processor
    /// alone must never be advertised as a vision deployment.
    pub fn with_loaded_vision(mut self, preparer: Arc<media::MediaPreparer>) -> Self {
        self.paired_video = false;
        self.ling_video = None;
        self.media_preparer = Some(preparer);
        self.capabilities.vision = true;
        self
    }

    /// GLM-5.4 video uses image rows inside timestamped video spans.
    /// Call only after the pair-capable tower has been admitted.
    pub fn with_glm54_video(mut self, snapshot: &std::path::Path) -> anyhow::Result<Self> {
        anyhow::ensure!(self.capabilities.vision && !self.grouped_images
            && matches!(&self.encoding, ModelEncoding::Glm(_))
            && self.media_preparer.as_ref().is_some_and(|p| p.config().family == cuteafd_loader_io::media::ImageFamily::Glm54),
            "GLM-5.4 video requires a loaded GLM-5.4 vision encoder");
        media::glm54::validate_processor(snapshot)?;
        self.paired_video = true;
        Ok(self)
    }

    /// The Ling-3.3 backend installs its temporal pair decoder after tower admission.
    pub fn with_ling_video(mut self, decode: media::LingVideo) -> anyhow::Result<Self> {
        anyhow::ensure!(self.capabilities.vision && !self.grouped_images
            && matches!(&self.encoding, ModelEncoding::Ling3(_))
            && self.media_preparer.as_ref().is_some_and(|p| p.config().family == cuteafd_loader_io::media::ImageFamily::LingStill),
            "Ling video requires a loaded Ling vision encoder");
        self.ling_video = Some(decode);
        Ok(self)
    }

    /// Opt in only after loading a tower that accepts temporal pairs.
    pub fn with_glimmer_video(mut self, snapshot: &std::path::Path) -> anyhow::Result<Self> {
        anyhow::ensure!(self.capabilities.vision && !self.grouped_images
            && matches!(&self.encoding, ModelEncoding::Muse(encoding) if encoding.is_glimmer())
            && self.media_preparer.as_ref().is_some_and(|p| p.config().family == cuteafd_loader_io::media::ImageFamily::Muse),
            "Glimmer video requires a loaded Muse-Glimmer vision encoder");
        media::glimmer::validate_processor(snapshot)?;
        self.paired_video = true;
        Ok(self)
    }

    /// Refuse images with `reason`, if there is one, instead of the advice to set `VISION`.
    pub fn without_vision(mut self, reason: Option<&'static str>) -> Self {
        self.capabilities.vision_refusal = reason;
        self
    }

    pub fn with_grouped_vision(mut self, preparer: Arc<media::MediaPreparer>) -> Self {
        self.grouped_images=true; self.with_loaded_vision(preparer)
    }

    pub fn with_probe_media(mut self, preparer: Arc<media::MediaPreparer>) -> Self {
        self.probe_media_preparer = Some(preparer);
        self
    }

    pub fn with_loaded_audio(mut self, preparer: Arc<media::audio::AudioPreparer>, health: Arc<std::sync::atomic::AtomicBool>) -> Self {
        self.audio_preparer = Some(preparer);
        self.audio_health = Some(health);
        self.capabilities.audio = true;
        self
    }

    /// Token ids that end generation for one request.
    fn stop_token_ids(&self, tools_declared: bool) -> Vec<u32> {
        match &self.encoding {
            ModelEncoding::Glm(_) | ModelEncoding::Qwen(_) | ModelEncoding::Lfm3(_) | ModelEncoding::Step5(_) | ModelEncoding::Mistral(_) | ModelEncoding::MiniMax(_) | ModelEncoding::Inkling(_) | ModelEncoding::Hy4Flash(_) => {
                let mut ids = match &self.encoding {
                    ModelEncoding::Glm(encoding) => encoding.stop_token_ids(tools_declared),
                    ModelEncoding::Qwen(encoding) => encoding.stop_token_ids(tools_declared),
                    ModelEncoding::Lfm3(encoding) => encoding.stop_token_ids(tools_declared),
                    ModelEncoding::Step5(encoding) => encoding.stop_token_ids(tools_declared),
                    ModelEncoding::Mistral(encoding) => encoding.stop_token_ids(tools_declared),
                    ModelEncoding::MiniMax(encoding) => encoding.stop_token_ids(tools_declared),
                    ModelEncoding::Inkling(encoding) => encoding.stop_token_ids(tools_declared),
                    ModelEncoding::Hy4Flash(encoding) => encoding.stop_token_ids(tools_declared),
                    _ => unreachable!(),
                };
                ids.extend(&self.eos_token_ids);
                ids.sort_unstable();
                ids.dedup();
                ids
            }
            ModelEncoding::Muse(encoding) => {
                let mut ids = encoding.stop_token_ids();
                ids.extend(&self.eos_token_ids);
                ids.sort_unstable();
                ids.dedup();
                ids
            }
            ModelEncoding::DeepseekV4 | ModelEncoding::DeepseekV41 | ModelEncoding::Kimi(_) | ModelEncoding::Qwen4Moe(_) => self.eos_token_ids.clone(),
            ModelEncoding::Ernie55Flash(encoding) => encoding.stop_token_ids(tools_declared),
            ModelEncoding::Ling3(encoding) => {
                let mut ids = encoding.stop_token_ids(tools_declared);
                ids.extend(&self.eos_token_ids);
                ids.sort_unstable();
                ids.dedup();
                ids
            }
            ModelEncoding::Ergo(encoding) => encoding.stop_token_ids(tools_declared),
        }
    }
}

impl Default for ModelProfile {
    fn default() -> Self {
        Self::new(MODEL, ModelEncoding::DeepseekV41)
    }
}
pub mod auth;
pub mod health;
mod limits;
mod admission;
mod prefill_timing;
pub use prefill_timing::{first_prefill, PrefillTiming};
use prefill_timing::{ChatReceipt, Receipt};
mod constraints;
mod schemas;
mod tools;
pub mod chat;
use chat::json_answer::JsonAnswer;
use chat::{deepseek, ergo, ernie55_flash, glm5, hy4_flash, inkling2, kimi, lfm3, ling3, muse, mistral, minimax, qwen4, qwen4_moe, step5};
pub use constraints::NativeConstraint;
mod images;
pub mod media;
mod literals;
pub mod console;
mod expert_paging;
pub use expert_paging::{ExpertPaging, PagingRefused};
mod expert_usage;
mod memory;
pub use memory::publish_memory_inventory;
pub use console::ConsoleHub;
pub mod probe;
pub mod engine;
#[cfg(test)]
mod unicode_tests;
pub use limits::{NativeLimits, DEFAULT_MAX_OUTPUT_TOKENS, MAX_CONTEXT_TOKENS};
#[derive(Debug, Clone)]
pub enum NativeFailure {
    BadRequest(String),
    /// The prompt does not fit the context or the KV pool: a bad request that
    /// keeps its numbers for protocols that report them.
    PromptTooLong(cuteafd_core::PromptTooLong),
    Unavailable(String),
    /// Elastic VMM sidecar wake timeout, preemption, or eviction unavailability:
    /// maps to HTTP 503 + `Retry-After: 1` across all protocols (including
    /// Anthropic `/v1/messages`) without altering ordinary 529 overload responses.
    ElasticUnavailable(String),
    Retry(String),
    Worker(String),
}
impl std::fmt::Display for NativeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadRequest(message)
            | Self::Unavailable(message)
            | Self::ElasticUnavailable(message)
            | Self::Retry(message)
            | Self::Worker(message) => f.write_str(message),
            Self::PromptTooLong(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for NativeFailure {}
impl NativeFailure {
    fn rejection(self) -> Rejection {
        match self {
            Self::BadRequest(message) => Rejection::bad(message),
            Self::PromptTooLong(error) => Rejection { too_long: Some((error.tokens, error.maximum)), ..Rejection::bad(error) },
            Self::Unavailable(message) => Rejection::unavailable(message).retry(),
            Self::ElasticUnavailable(message) => Rejection::elastic_unavailable(message),
            Self::Retry(message) => Rejection::new(StatusCode::TOO_MANY_REQUESTS, message).retry(),
            Self::Worker(message) => Rejection::new(StatusCode::INTERNAL_SERVER_ERROR, message),
        }
    }
    /// Map worker failures to `503 Service Unavailable` with the recorded terminal health
    /// reason when the engine is already terminally unhealthy, while preserving `500` for
    /// genuine unexpected internal errors on a healthy engine and preserving client/retry
    /// statuses (`400`, `429`, transient `503 + Retry-After`).
    fn rejection_with_health(self, recorded_health: &health::HealthWitness) -> Rejection {
        if matches!(self, Self::Worker(_)) {
            if let Some(reason) = recorded_health.reason() {
                return Rejection::terminal_unavailable(reason);
            }
        }
        self.rejection()
    }
    /// A prompt outside `1..max_context` tokens.
    pub fn prompt_outside(tokens: usize, max_context: usize) -> Self {
        let detail = format!("prompt of {tokens} tokens is outside 1..{max_context}");
        if tokens == 0 { return Self::BadRequest(detail); }
        Self::prompt_too_long(tokens, max_context.saturating_sub(1), detail)
    }
    /// A prompt longer than the `maximum` that fits, refused with the check's own text.
    pub fn prompt_too_long(tokens: usize, maximum: usize, detail: impl Into<String>) -> Self {
        Self::PromptTooLong(cuteafd_core::PromptTooLong::new(tokens, maximum, detail))
    }
    /// An oversized prompt's maximum also respects the `rows` one sequence may hold.
    pub fn within(self, rows: usize) -> Self {
        match self {
            Self::PromptTooLong(error) => Self::PromptTooLong(error.within(rows)),
            other => other,
        }
    }
    /// A refusal the client caused, keeping an oversized prompt's numbers.
    pub fn bad_request(error: anyhow::Error) -> Self {
        let detail = format!("{error:#}");
        let long = error.chain().find_map(|cause| cause.downcast_ref::<cuteafd_core::PromptTooLong>()
            .or_else(|| match cause.downcast_ref::<cuteafd_loader_io::media::MediaError>() {
                Some(cuteafd_loader_io::media::MediaError::TooLong(long)) => Some(long),
                _ => None,
            }));
        match long {
            Some(long) => Self::PromptTooLong(long.clone().with_detail(detail)),
            None => Self::BadRequest(detail),
        }
    }
    fn sse_error(self) -> String {
        if matches!(self, Self::Retry(_)) {
            format!("data: {}\n\n", retry_error_body(self))
        } else { sse_error(self) }
    }
    /// Preserve request faults while leaving tokenizer loading and internal span bugs as 500s.
    pub fn from_admission_error(error: anyhow::Error) -> Self {
        if let Some(failure) = error.downcast_ref::<Self>() { return failure.clone(); }
        if error.downcast_ref::<cuteafd_loader_io::PromptEncodingError>().is_some() {
            Self::BadRequest(format!("{error:#}"))
        } else {
            Self::Worker(format!("{error:#}"))
        }
    }
}
impl From<String> for NativeFailure {
    fn from(message: String) -> Self { Self::Worker(message) }
}
impl From<&str> for NativeFailure {
    fn from(message: &str) -> Self { Self::Worker(message.into()) }
}
/// Silence after which a streamed response sends an SSE comment line.
const SSE_KEEPALIVE: std::time::Duration =
    std::time::Duration::from_millis(if cfg!(test) { 50 } else { 15_000 });

/// Request-local prefix tier, published before the engine emits Ready.
#[derive(Clone, Debug, Default)]
pub struct PrefixCacheSource {
    tier: Arc<std::sync::atomic::AtomicU8>,
    /// The renderer will replace the last control token on the next user turn.
    unstable_tail: bool,
}
impl PrefixCacheSource {
    /// Mark before a template control token that changes on a follow-up.
    pub fn before_last_token() -> Self {
        Self { unstable_tail: true, ..Self::default() }
    }

    pub fn prompt_mark(&self, len: usize) -> usize {
        if self.unstable_tail && len > 1 { len - 1 } else { len }
    }

    pub fn set(&self, cached: usize, host: bool) {
        self.tier.store(if cached == 0 { 0 } else if host { 2 } else { 1 }, std::sync::atomic::Ordering::Release);
    }
    pub fn name(&self) -> &'static str {
        match self.tier.load(std::sync::atomic::Ordering::Acquire) { 1 => "device", 2 => "host", _ => "miss" }
    }
}

/// Request-local finish detail, published with the terminal usage.
///
/// The engine sets `repetition` when the loop guard aborts a reply. The detail
/// is additive: when unset, `usage.finish_detail` is absent, so every existing
/// response stays byte-identical.
#[derive(Clone, Debug)]
pub struct FinishDetail {
    detail: Arc<std::sync::atomic::AtomicU8>,
    /// 0-based generated token index of the first suppressed stop/EOS token
    /// (or terminated grammar), or `usize::MAX` if none occurred.
    first_suppressed_stop: Arc<std::sync::atomic::AtomicUsize>,
}
impl Default for FinishDetail {
    fn default() -> Self {
        Self {
            detail: Arc::new(std::sync::atomic::AtomicU8::new(0)),
            first_suppressed_stop: Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX)),
        }
    }
}
impl FinishDetail {
    /// Mark the reply as ended by the repetition guard.
    pub fn set_repetition(&self) {
        self.detail.store(1, std::sync::atomic::Ordering::Release);
    }
    /// The detail name, or `None` when no detail was set.
    pub fn name(&self) -> Option<&'static str> {
        match self.detail.load(std::sync::atomic::Ordering::Acquire) { 1 => Some("repetition"), _ => None }
    }
    /// Record that a model stop/EOS token (or finished grammar) was suppressed
    /// at 0-based generated token index `token_index`.
    pub fn note_suppressed_stop(&self, token_index: usize) {
        self.first_suppressed_stop.fetch_min(token_index, std::sync::atomic::Ordering::Release);
    }
    /// 0-based generated token index of the first suppressed stop, if any.
    pub fn first_suppressed_stop(&self) -> Option<usize> {
        let index = self.first_suppressed_stop.load(std::sync::atomic::Ordering::Acquire);
        (index != usize::MAX).then_some(index)
    }
}

pub struct NativeRequest {
    pub prefill_timing: Option<Box<PrefillTiming>>,
    pub prompt: String,
    pub literal_spans: cuteafd_loader_io::LiteralSpans,
    pub constraint: Option<NativeConstraint>,
    pub images: Vec<cuteafd_loader_io::V41Image>,
    /// Generic-family media, in template order. V4.1 only uses `images`.
    pub image_groups: Vec<cuteafd_loader_io::media::PreparedImageGroup>,
    pub media: Vec<Arc<cuteafd_loader_io::media::PreparedImage>>,
    pub audio: Vec<Arc<cuteafd_loader_io::media::audio::PreparedAudio>>,
    pub max_tokens: usize,
    /// Client `ignore_eos`: keep generating past model stop/EOS tokens.
    pub ignore_eos: bool,
    /// Client `min_tokens`: suppress model stop/EOS tokens until this many tokens have been generated.
    pub min_tokens: usize,
    /// Resolved target-sampling parameters. `TargetSamplingParams::greedy()`
    /// keeps the legacy device-argmax route; anything else selects from the
    /// full vocabulary through the shared exact sampler.
    pub sampling: TargetSamplingParams,
    /// Token ids that end generation: the profile's EOS ids plus, for GLM,
    /// its turn markers (and `<tool_call>` when no tools are declared).
    /// DeepSeek engines keep their built-in EOS handling.
    pub stop_token_ids: Vec<u32>,
    pub events: mpsc::UnboundedSender<Result<InferenceChunk, NativeFailure>>,
    /// Benchmark diagnostics for this request (`probe::HEADER`); `None` for every ordinary client.
    pub probe: Option<Arc<probe::Probe>>,
    pub usage: Option<crate::usage::UsageHandle>,
    pub prefix_cache_source: PrefixCacheSource,
    /// Set by the engine when the loop guard aborts the reply.
    pub finish_detail: FinishDetail,
}
impl NativeRequest {
    /// The single encoding boundary for every family's rendered chat requests.
    pub fn encode_prompt(&self, tokenizer: &cuteafd_loader_io::LoadedTokenizer) -> anyhow::Result<Vec<u32>> {
        tokenizer.encode_prompt(&self.prompt, &self.literal_spans)
    }

    /// Resolved EOS / minimum-length suppression policy for this request.
    pub const fn stop_policy(&self) -> cuteafd_core::StopPolicy {
        cuteafd_core::StopPolicy {
            ignore_eos: self.ignore_eos,
            min_tokens: self.min_tokens,
        }
    }
}
/// Serving statistics the CUDA owner publishes (a JSON object; `null` until the first publish).
pub type SharedStats = Arc<Mutex<Value>>;
#[derive(Clone)]
pub(crate) struct NativeState {
    queue: mpsc::Sender<NativeRequest>,
    limits: NativeLimits,
    images: images::ImageDecoder,
    stats: SharedStats,
    tables: cuteafd_loader_io::MappedTableStatsReader,
    admission: admission::Admission,
    recorded_health: health::HealthWitness,
    profile: Arc<ModelProfile>,
}
impl NativeState {
    pub(crate) fn submitter(&self) -> Submitter {
        Submitter {
            queue: self.queue.clone(),
            admission: self.admission.clone(),
            images: self.images.clone(),
            recorded_health: self.recorded_health.clone(),
        }
    }
}
pub fn router(queue: mpsc::Sender<NativeRequest>) -> Router {
    router_with_limits(queue, NativeLimits::default())
}
pub fn router_with_limits(queue: mpsc::Sender<NativeRequest>, limits: NativeLimits) -> Router {
    router_with_limits_and_stats(queue, limits, Arc::new(Mutex::new(Value::Null)))
}
pub fn router_with_limits_and_stats(queue: mpsc::Sender<NativeRequest>, limits: NativeLimits, stats: SharedStats) -> Router {
    router_with_admission(queue, limits, stats, std::time::Duration::from_secs(25))
}
pub fn router_with_admission(queue: mpsc::Sender<NativeRequest>, limits: NativeLimits,
    stats: SharedStats, wait: std::time::Duration) -> Router {
    router_with_console(queue, limits, stats, wait, ConsoleHub::disabled())
}
/// The serving router plus the live console at `/` fed by `console`.
pub fn router_with_console(queue: mpsc::Sender<NativeRequest>, limits: NativeLimits,
    stats: SharedStats, wait: std::time::Duration, console: Arc<ConsoleHub>) -> Router {
    router_for_model(queue, limits, stats, wait, console, ModelProfile::default())
}
/// The serving router for `profile` (its model id and prompt encoding).
pub fn router_for_model(queue: mpsc::Sender<NativeRequest>, limits: NativeLimits,
    stats: SharedStats, wait: std::time::Duration, console: Arc<ConsoleHub>, profile: ModelProfile) -> Router {
    router_for_model_with_sessions(queue, limits, stats, wait, console, profile, None)
}

/// Internal builder allowing an in-process sidecar and primary gateway to share
/// one Responses [`crate::gateway::SessionStore`].
pub(crate) fn router_for_model_with_sessions(
    queue: mpsc::Sender<NativeRequest>,
    limits: NativeLimits,
    stats: SharedStats,
    wait: std::time::Duration,
    console: Arc<ConsoleHub>,
    profile: ModelProfile,
    shared_sessions: Option<crate::gateway::SessionStore>,
) -> Router {
    let mut profile = profile;
    if let Some(&(vision, audio)) = MEDIA_INPUT_POLICY.get() {
        profile.capabilities.vision &= vision;
        profile.capabilities.audio &= audio;
    }
    let health_queue = queue.clone();
    let engine_health = profile.engine_health.clone();
    let recorded_health = engine_health.clone().unwrap_or_else(|| health::HealthWitness(Arc::new(|| None)));
    let witness = health::HealthWitness(Arc::new(move || {
        engine_health.as_ref().and_then(health::HealthWitness::reason)
            .or_else(|| health_queue.is_closed().then(|| "scheduler stopped".into()))
    }));
    profile.engine_health = Some(witness.clone());
    let tables = cuteafd_loader_io::MappedTableStatsReader::registered();
    let admission = admission::Admission::new(queue.max_capacity(), wait);
    let images = images::ImageDecoder::new(queue.max_capacity());
    let expert_routes = expert_usage::routes(console.clone(), profile.expert_usage.clone());
    let paging_routes = expert_paging::routes(console.clone(), profile.expert_paging.clone());
    let memory_routes = memory::routes(console.clone(), stats.clone(), profile.stats_diagnostics);
    let console_routes = Router::new()
        .route("/", get(console::page))
        .route("/v1/console", get(console::socket))
        .route("/v1/console/events", get(console::events))
        .route("/v1/console/snapshot", get(console::snapshot))
        .route("/assets/cuteafd-ui.css", get(console::ui_css))
        .route("/assets/cuteafd-ui.js", get(console::ui_js))
        .route("/assets/cuteafd-logo.svg", get(console::logo))
        .route("/assets/cuteafd-mark.svg", get(console::mark))
        .with_state(console);
    let max_body_bytes = if profile.media_preparer.is_some() || profile.probe_media_preparer.is_some() || profile.audio_preparer.is_some() { 256 << 20 } else { images::BODY_BYTES };
    let body_limit = axum::extract::DefaultBodyLimit::max(max_body_bytes);
    let mount = profile.gateway.clone();
    let sidecars = profile.sidecars.clone();
    let state = NativeState { queue, limits, images, stats, tables, admission, recorded_health: recorded_health.clone(), profile: Arc::new(profile) };
    let mut routes = Router::new()
        .route("/health", get(health))
        .route("/v1/stats", get(stats_route))
        .route("/v1/thermal", get(thermal_route))
        .route("/v1/fabric", get(|| async { Json(cuteafd_transport::traffic::subscribed_snapshot()) }))
        .route("/v1/fabric/phase", post(|Json(phase): Json<cuteafd_transport::traffic::PhaseLog>| async move {
            if phase.name.len() > 128 || phase.ports.len() > 256 { return StatusCode::BAD_REQUEST; }
            let _ = tokio::task::spawn_blocking(move || cuteafd_transport::traffic::publish_phase(phase)).await;
            StatusCode::NO_CONTENT
        }).layer(axum::extract::DefaultBodyLimit::max(64 * 1024)))
        .route("/v1/chat/completions", post(chat))
        .route(BENCH_COUNT_PATH, post(bench_count));
    // With the gateway mounted, its listing (OpenAI and Anthropic fields,
    // official aliases) owns /v1/models; the served model's entry keeps the
    // chat route's fields, so existing readers see the same record first.
    if mount.is_none() { routes = routes.route("/v1/models", get(models)); }
    let mut router = routes.layer(body_limit).with_state(state.clone()).merge(console_routes).merge(expert_routes).merge(paging_routes).merge(memory_routes);
    let sessions_to_use = shared_sessions.or_else(|| sidecars.as_ref().and_then(|s| s.shared_sessions()));
    let (primary_models, primary_gate): (
        Arc<dyn Fn() -> Vec<Value> + Send + Sync>,
        Option<crate::gateway::TurnGate>,
    ) = if let Some(mount) = mount {
        let backend = engine::backend(state.clone(), mount.snapshot.clone());
        let mut gateway = crate::gateway::Gateway::new(backend, mount.models.clone());
        if let Some(sessions) = sessions_to_use {
            gateway.sessions = sessions;
        }
        if let Some(search) = &mount.search { gateway = gateway.with_search(search.clone()); }
        let transcriber = mount.transcriber.clone().or_else(|| {
            sidecars
                .as_ref()
                .and_then(|s| s.realtime_transcriber(mount.gate.clone(), mount.models.accept_any))
        });
        if let Some(transcriber) = transcriber { gateway = gateway.with_transcriber(transcriber); }
        let synthesizer = mount
            .synthesizer
            .clone()
            .or_else(|| sidecars.as_ref().and_then(|s| s.tts_synthesizer()));
        if let Some(synthesizer) = synthesizer { gateway = gateway.with_synthesizer(synthesizer); }
        let gate = mount.gate.clone();
        gateway.gate = gate.clone();
        gateway.origins = mount.origins.clone();
        let gateway = Arc::new(gateway);
        let gw_models = gateway.clone();
        router = router.merge(crate::gateway::router(gateway).layer(body_limit));
        (Arc::new(move || crate::gateway::all_model_entries(&gw_models)), gate)
    } else {
        let st = state.clone();
        (Arc::new(move || vec![model_record(&st)]), None)
    };
    let router = router.layer(axum::middleware::from_fn_with_state(recorded_health, health::require_ready));
    if let Some(sidecars) = sidecars {
        let has_asr = sidecars.has_asr();
        let has_tts = sidecars.has_tts();
        let middleware = crate::sidecar::SidecarMiddlewareState::new(
            sidecars,
            max_body_bytes,
            primary_models,
            primary_gate,
        );
        // Register sidecar audio endpoints as matched routes BEFORE layering
        // `sidecar::route_middleware` so subsequent `Router::merge(...)` calls in
        // `api.app()` (usage/console/bench) cannot overwrite Axum's default fallback
        // router and detach `sidecar::route_middleware` on live HTTP servers.
        let router = if has_asr {
            router.route(
                "/v1/audio/transcriptions",
                post(|| async { StatusCode::NOT_FOUND }),
            )
        } else {
            router
        };
        let router = if has_tts {
            router.route(
                "/v1/audio/speech",
                post(|| async {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "TTS sidecar middleware bypassed",
                    )
                }),
            )
        } else {
            router
        };
        router.layer(axum::middleware::from_fn_with_state(middleware, crate::sidecar::route_middleware))
    } else {
        router
    }
}

/// The chat route's `/v1/models` record for `profile` and `limits`.
pub fn model_record_for(profile: &ModelProfile, limits: NativeLimits) -> Value {
    let owner = profile.id.split_once('/').map_or("cuteafd", |(owner, _)| owner);
    let mut model = json!({"id":profile.id,"object":"model","owned_by":owner,
        "supports_thinking_off":profile.encoding.supports_thinking_off(),
        "supports_tools":profile.encoding.supports_tools(),
        "capabilities":profile.capabilities,"max_context_tokens":limits.context(),"max_output_tokens":limits.output()});
    let structured = json!(profile.encoding.supports_structured_outputs());
    model["capabilities"]["json_schema"] = structured.clone();
    model["capabilities"]["strict_tools"] = structured;
    if let ModelEncoding::Glm(encoding) = &profile.encoding {
        if let Some(provenance) = encoding.template_provenance() {
            model["chat_template"] = json!(provenance);
        }
    }
    model
}

/// The chat route's `/v1/models` record for the served model.
pub(crate) fn model_record(state: &NativeState) -> Value {
    model_record_for(&state.profile, state.limits)
}
// The daemon's background reporter publishes here; HTTP never probes or locks
// the allocator, and no family scheduler needs to carry these process stats.
static HOST_HEAP: std::sync::RwLock<Value> = std::sync::RwLock::new(Value::Null);

pub fn publish_host_heap(value: Value) {
    *HOST_HEAP.write().unwrap_or_else(|e| e.into_inner()) = value;
}

async fn stats_route(State(state): State<NativeState>) -> Json<Value> {
    // Model-sized diagnostics never run on the serving thread or async reactor.
    tokio::task::spawn_blocking(move || collect_stats(&state)).await.expect("stats worker panicked")
}

fn collect_stats(state: &NativeState) -> Json<Value> {
    let mut value = state.stats.lock().map(|stats| stats.clone()).unwrap_or(Value::Null);
    if !value.is_object() { value = json!({}); }
    if let Some(collect) = state.profile.stats_diagnostics { collect(&mut value); }
    refresh_mapped_tables(&mut value, &state.tables);
    let object = value.as_object_mut().unwrap();
    object.insert("host_heap".into(), HOST_HEAP.read().unwrap_or_else(|e| e.into_inner()).clone());
    // The family's admitted page geometry, the same planner record `/console/memory` shows: a
    // pool's token count is `pages x tokens_per_page`, and page sizes differ between families.
    if let Some(geometry) = memory::kv_geometry() { object.insert("kv_geometry".into(), geometry); }
    object.extend(state.admission.metrics().as_object().unwrap().clone());
    object.insert("expert_usage".into(), state.profile.expert_usage.snapshot());
    object.insert("http_queue_len".into(), json!(state.queue.max_capacity() - state.queue.capacity()));
    let thermal = cuteafd_core::thermal::current();
    if !thermal.is_null() { object.insert("thermal".into(), thermal); }
    let push = cuteafd_core::push_outcome::current();
    if !push.is_null() { object.insert("weight_push".into(), push); }
    if let Some(sidecars) = &state.profile.sidecars {
        object.insert("sidecars".into(), sidecars.stats_snapshot());
    }
    Json(value)
}
/// GPU throttle report over `[from, to]` seconds on the report clock (`now_s` in the reply).
/// Without `from`, the reply carries only the current readings and the clock, so a client can
/// mark a phase's start and later ask for exactly that interval. `current.queried_s` is when
/// those readings were read; each GPU's `sampled_s` is the time of the sample they came from
/// (`null` when that GPU has no sample yet). Window bounds stay on `now_s`.
#[derive(serde::Deserialize)]
struct ThermalWindow { from: Option<f64>, to: Option<f64> }
async fn thermal_route(axum::extract::Query(q): axum::extract::Query<ThermalWindow>) -> Json<Value> {
    let now = cuteafd_core::thermal::now_s();
    let mut value = json!({"now_s": now, "available": cuteafd_core::thermal::active(),
        "current": cuteafd_core::thermal::current(),
        // Spark GPUs ride the fabric observation (lease-gated: this read renews it).
        "sparks": tokio::task::spawn_blocking(|| cuteafd_transport::traffic::peer_gpus(true)).await.unwrap_or_default()});
    if let Some(from) = q.from {
        value["window"] = cuteafd_core::thermal::window(from, q.to.unwrap_or(now).min(now));
    }
    Json(value)
}
// Preserve scheduler-published interval/device diagnostics; refresh only the
// cumulative counters and backend metadata, including before the first publish.
fn refresh_mapped_tables(value: &mut Value, reader: &cuteafd_loader_io::MappedTableStatsReader) {
    let tables = reader.snapshot();
    if tables.is_empty() { return; }
    let fresh = tables.into_iter().map(|table| {
        let mut entry = value["mapped_tables"].as_array().and_then(|cached| cached.iter()
            .find(|entry| entry["name"].as_str() == Some(&table.name)))
            .cloned().filter(Value::is_object).unwrap_or_else(|| json!({}));
        entry["name"] = json!(table.name);
        entry["backend"] = json!(table.backend);
        entry["accounting"] = json!(table.accounting);
        entry["cumulative"] = json!(table.cumulative);
        entry
    }).collect::<Vec<_>>();
    value["mapped_tables"] = json!(fresh);
}

async fn models(State(state): State<NativeState>) -> Json<Value> {
    Json(json!({"object":"list","data":[model_record(&state)]}))
}
async fn health(State(state): State<NativeState>) -> Response {
    if let Some(reason) = state.profile.engine_health.as_ref().and_then(health::HealthWitness::reason) {
        return health::unavailable(reason);
    }
    let vision = state.profile.vision_health.as_ref().map(|h| h.load(Ordering::Acquire));
    let audio = state.profile.audio_health.as_ref().map(|h| h.load(Ordering::Acquire));
    let status = if state.queue.is_closed() || vision == Some(false) || audio == Some(false) {
        StatusCode::SERVICE_UNAVAILABLE
    } else { StatusCode::OK };
    let mut readiness = serde_json::Map::new();
    readiness.insert("status".into(), json!(if status == StatusCode::OK { "ok" } else { "unavailable" }));
    if status != StatusCode::OK { readiness.insert("reason".into(), json!("media encoder failed")); }
    if let Some(healthy) = vision { readiness.insert("vision".into(), json!(if healthy { "ready" } else { "failed" })); }
    if let Some(healthy) = audio { readiness.insert("audio".into(), json!(if healthy { "ready" } else { "failed" })); }
    (status, Json(Value::Object(readiness))).into_response()
}
fn error_body(message: impl ToString) -> Value {
    // Bound upstream parse/validation details before they reach the response
    // body: serde invalid-type errors echo the full offending string (e.g. a
    // 100 KB string in a wrongly-typed field). Same class as the JsonRejection
    // echo fixed in lib.rs (upstream vLLM #49239). This router is the
    // production serving path (mounted by the daemon) — verified live on the
    // fleet 2026-09-15.
    let message = crate::error::bounded_error_detail(&message.to_string());
    json!({"error":{"message":message,"type":"native_v41_error"}})
}
fn error(status: StatusCode, message: impl ToString) -> Response {
    let body = if status == StatusCode::TOO_MANY_REQUESTS { retry_error_body(message) } else { error_body(message) };
    (status, Json(body)).into_response()
}
fn retry_error_body(message: impl ToString) -> Value {
    let mut body = error_body(message);
    body["error"]["type"] = json!("rate_limit_error");
    body["error"]["code"] = json!("retry");
    body["error"]["status"] = json!(429);
    body
}
fn sse_error(message: impl ToString) -> String {
    // Keep the HTTP error envelope and bound, with JSON escaping so a worker
    // message containing newlines cannot inject SSE frames.
    format!("data: {}\n\n", error_body(message))
}

static NEXT_TARGET_SEED: AtomicU64 = AtomicU64::new(0);

fn generated_target_seed() -> u64 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    now ^ NEXT_TARGET_SEED.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed)
}

/// Resolve the served target-sampling parameters from the raw request body.
///
/// `top_k`, `min_p` and the signed `seed` are not part of the pinned
/// `deepseek-recipe` adapter, so they are read here. `top_p`/`temperature` are
/// also re-read so one validator owns the whole sampling contract.
///
/// Greedy is the served default: an absent or zero `temperature` keeps the
/// legacy argmax route and ignores the other filters. Once sampling is opted
/// into, unspecified filters are disabled (`top_p = 1`, no `top_k`,
/// `min_p = 0`) rather than silently inheriting a truncation.
fn request_target_sampling(body: &Value) -> Result<TargetSamplingParams, String> {
    let number = |name: &str| -> Result<Option<f64>, String> {
        match body.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_f64()
                .map(Some)
                .ok_or_else(|| format!("{name} must be a finite number")),
        }
    };
    let temperature = number("temperature")?.unwrap_or(0.0) as f32;
    let top_p = number("top_p")?.unwrap_or(1.0) as f32;
    let min_p = number("min_p")?.unwrap_or(0.0) as f32;
    let top_k = match body.get("top_k") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let k = value
                .as_i64()
                .ok_or_else(|| "top_k must be an integer".to_owned())?;
            if k == 0 || k == -1 {
                None
            } else if k < 0 {
                return Err("top_k must be -1, 0, or a positive integer".to_owned());
            } else {
                Some(k as usize)
            }
        }
    };
    let seed = match body.get("seed") {
        None | Some(Value::Null) => generated_target_seed(),
        Some(value) => {
            let seed = value
                .as_i64()
                .ok_or_else(|| "seed must be an integer".to_owned())?;
            TargetSamplingParams::seed_from_i64(seed)
        }
    };
    TargetSamplingParams::new(temperature, top_p, top_k, min_p, seed)
        .map_err(|error| error.to_string())
}
type PlainGenerator = <<ChatCompletionRequest as ProtocolRequest>::Response as ProtocolResponse>::ChunkGenerator;
type ChatGenerator = Tapped<PlainGenerator>;
pub(crate) type ChatChunk = <PlainGenerator as deepseek_recipe::stream::ChunkGenerator>::Chunk;
type ChatChunks = std::pin::Pin<Box<dyn futures::Stream<Item = Result<ChatChunk, deepseek_recipe::stream::StreamError>> + Send>>;

/// A family whose prompt is the checkpoint's own chat template.
enum Templated {
    Glm(Arc<glm5::GlmEncoding>),
    Qwen(Arc<qwen4::QwenEncoding>),
    Lfm3(Arc<lfm3::Lfm3Encoding>),
    Qwen4Moe(Arc<qwen4_moe::Qwen4MoeEncoding>),
    Kimi(Arc<kimi::KimiEncoding>),
    Step5(Arc<step5::Step5Encoding>),
    Muse(Arc<muse::MuseEncoding>),
    Mistral(Arc<mistral::MistralEncoding>),
    MiniMax(Arc<minimax::MiniMaxEncoding>),
    Inkling(Arc<inkling2::InklingEncoding>),
    /// Hy4-flash: checkpoint chat template, `<think:opensource>` reasoning and `:opensource` XML tool calls.
    Hy4Flash(Arc<hy4_flash::Hy4Encoding>),
    Ernie55Flash(Arc<ernie55_flash::ErnieEncoding>),
    /// Ling-3.3-flash: native role template, implicit reasoning close and GLM XML.
    Ling3(Arc<ling3::LingEncoding>),
    Ergo(Arc<ergo::ErgoEncoding>),
}

impl Templated {
    /// The request's thinking switch and, for GLM, the effort its template
    /// renders under the server's off form. Qwen's template reads
    /// `reasoning_effort` from the request itself.
    fn thinking(&self, body: &Value) -> Result<glm5::GlmThinking, String> {
        match self {
            Self::Ernie55Flash(_) => ernie55_flash::thinking(body),
            Self::Glm(encoding) => glm5::resolve_glm_thinking(body, encoding.thinking_off()),
            Self::Qwen4Moe(_) => qwen4_moe::Options::from_chat(body).and_then(|o| o.thinking())
                .map(|enabled| glm5::GlmThinking { enabled, effort: None }).map_err(|e| e.to_string()),
            Self::Qwen(_) | Self::Lfm3(_) | Self::Ling3(_) | Self::Kimi(_) | Self::Ergo(_) => Ok(glm5::GlmThinking { enabled: glm5::resolve_thinking(body)?, effort: None }),
            Self::Step5(_) => Ok(glm5::GlmThinking { enabled: step5::prompt::resolve_thinking(body)?, effort: None }),
            Self::Muse(_) => {
                let enabled = glm5::resolve_thinking(body)?;
                if enabled { muse::prompt::template_effort(body)?; }
                Ok(glm5::GlmThinking { enabled, effort: None })
            }
            Self::Mistral(encoding) => encoding.thinking(body),
            Self::MiniMax(_) => minimax::prompt::resolve_thinking(body),
            Self::Inkling(_) => {
                let effort = inkling2::prompt::effort(body)?;
                Ok(glm5::GlmThinking { enabled: effort != "none" && effort.as_f64() != Some(0.0), effort: None })
            }
            Self::Hy4Flash(_) => {
                let effort = hy4_flash::prompt::effort(body)?;
                Ok(glm5::GlmThinking { enabled: effort != "no_think", effort: None })
            }
        }
    }
}

/// The family's generated-text parser in front of the OpenAI chunk generator.
enum OutputProcessor {
    Ernie55Flash(glm5::GlmStreamProcessor<ChatGenerator, JsonAnswer<ernie55_flash::ErnieOutputParser>>),
    Ergo(glm5::GlmStreamProcessor<ChatGenerator, JsonAnswer<ergo::ErgoOutputParser>>),
    Inkling(glm5::GlmStreamProcessor<ChatGenerator, inkling2::InklingOutputParser>),
    Hy4Flash(glm5::GlmStreamProcessor<ChatGenerator, hy4_flash::Hy4OutputParser>),
    Deepseek(glm5::GlmStreamProcessor<ChatGenerator, JsonAnswer<deepseek::parser::DeepseekOutputParser>>),
    Glm(glm5::GlmStreamProcessor<ChatGenerator>),
    Qwen(glm5::GlmStreamProcessor<ChatGenerator, JsonAnswer<qwen4::QwenOutputParser>>),
    Lfm3(glm5::GlmStreamProcessor<ChatGenerator, JsonAnswer<lfm3::Lfm3OutputParser>>),
    Qwen4Moe(glm5::GlmStreamProcessor<ChatGenerator, qwen4_moe::output::OutputParser>),
    Kimi(glm5::GlmStreamProcessor<ChatGenerator, kimi::KimiOutputParser>),
    Step5(glm5::GlmStreamProcessor<ChatGenerator, JsonAnswer<step5::Step5OutputParser>>),
    Muse(glm5::GlmStreamProcessor<ChatGenerator, muse::MuseOutputParser>),
    Mistral(glm5::GlmStreamProcessor<ChatGenerator, mistral::MistralOutputParser>),
    MiniMax(glm5::GlmStreamProcessor<ChatGenerator, minimax::MiniMaxOutputParser>),
}

impl OutputProcessor {
    fn process(self, input: impl futures::Stream<Item = InferenceChunk> + Send + 'static) -> ChatChunks {
        match self {
            Self::Ernie55Flash(processor) => Box::pin(processor.process(input)),
            Self::Ergo(processor) => Box::pin(processor.process(input)),
            Self::Deepseek(processor) => Box::pin(processor.process(input)),
            Self::Glm(processor) => Box::pin(processor.process(input)),
            Self::Qwen(processor) => Box::pin(processor.process(input)),
            Self::Lfm3(processor) => Box::pin(processor.process(input)),
            Self::Qwen4Moe(processor) => Box::pin(processor.process(input)),
            Self::Kimi(processor) => Box::pin(processor.process(input)),
            Self::Step5(processor) => Box::pin(processor.process(input)),
            Self::Muse(processor) => Box::pin(processor.process(input)),
            Self::Mistral(processor) => Box::pin(processor.process(input)),
            Self::MiniMax(processor) => Box::pin(processor.process(input)),
            Self::Inkling(processor) => Box::pin(processor.process(input)),
            Self::Hy4Flash(processor) => Box::pin(processor.process(input)),
        }
    }
}

/// A request failure before the first engine chunk: HTTP status and message.
/// The chat route renders it as its own error body; the gateway backend maps
/// it onto a `GatewayError`.
#[derive(Debug)]
pub(crate) struct Rejection {
    pub status: StatusCode,
    pub message: String,
    /// Clients may retry after a second (queue full, engine busy).
    pub retry: bool,
    /// An oversized prompt's tokens and the longest prompt accepted.
    pub too_long: Option<(usize, usize)>,
    /// Preserve HTTP 503 on Anthropic `/v1/messages` (elastic sidecar wake/preemption).
    pub preserve_503: bool,
    /// The OpenAI strict-schema rejection keeps its own response shape.
    response: Option<Response>,
}

impl Rejection {
    fn new(status: StatusCode, message: impl ToString) -> Self {
        Self { status, message: message.to_string(), retry: false, too_long: None, preserve_503: false, response: None }
    }
    fn retry(mut self) -> Self { self.retry = true; self }
    fn bad(message: impl ToString) -> Self { Self::new(StatusCode::BAD_REQUEST, message) }
    fn visual_media(error: anyhow::Error) -> Self {
        if error.is::<media::VideoRgbBusy>() {
            return Self::unavailable(error).retry();
        }
        match error.downcast_ref::<media::video::DecoderUnavailable>() {
            Some(reason) => Self::unavailable(reason),
            None => Self::bad(error),
        }
    }
    fn unavailable(message: impl ToString) -> Self { Self::new(StatusCode::SERVICE_UNAVAILABLE, message) }
    fn elastic_unavailable(message: impl ToString) -> Self {
        Self { retry: true, preserve_503: true, ..Self::new(StatusCode::SERVICE_UNAVAILABLE, message) }
    }
    /// Structured terminal-engine `503 Service Unavailable` matching `health::require_ready`
    /// (`{"status":"unavailable","reason":"..."}`) for chat while exposing `SERVICE_UNAVAILABLE`
    /// + bounded reason to the gateway backend.
    fn terminal_unavailable(reason: String) -> Self {
        let reason = crate::error::bounded_error_detail(&reason);
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: reason.clone(),
            retry: false,
            too_long: None,
            preserve_503: false,
            response: Some(health::unavailable(reason)),
        }
    }
    fn into_response(self) -> Response {
        if let Some(response) = self.response { return response; }
        let mut response = error(self.status, &self.message);
        if self.retry {
            response.headers_mut().insert(axum::http::header::RETRY_AFTER, axum::http::HeaderValue::from_static("1"));
        }
        response
    }
}

/// Sources a request needs prepared before it reaches the engine.
struct MediaWork {
    /// V4.1 images rendered by the recipe encoder.
    images: Vec<deepseek_recipe_core::multimodal::ImageSource>,
    /// Generic-family images, in template order.
    media: Vec<media::MediaSource>,
    videos: Vec<usize>,
    audio: Vec<(String, cuteafd_loader_io::media::audio::AudioFormat)>,
}

/// A chat request after protocol conversion and prompt rendering: everything
/// the engine needs, before admission. Built only by [`build`], shared by the
/// chat route and the gateway engine backend.
pub(crate) struct Built {
    prefix_cache_source: PrefixCacheSource,
    receipt: Option<Receipt>,
    prompt: String,
    literal_spans: cuteafd_loader_io::LiteralSpans,
    constraint: Option<NativeConstraint>,
    max_tokens: usize,
    ignore_eos: bool,
    min_tokens: usize,
    sampling: TargetSamplingParams,
    stop_token_ids: Vec<u32>,
    processor: OutputProcessor,
    validator: tools::CompletionValidator,
    work: MediaWork,
    probe: Option<Arc<probe::Probe>>,
    streaming: bool,
    include_usage: bool,
    id: String,
    model: String,
    /// Client stop strings (the parser ends on them; the gateway reports which).
    pub(crate) stop_sequences: Vec<String>,
    tap: Arc<Mutex<Tap>>,
    /// The request-local finish detail, shared with the engine.
    finish_detail: FinishDetail,
}

impl Built {
    /// The rendered prompt text (before media placeholder expansion).
    pub(crate) fn prompt(&self) -> &str { &self.prompt }
    /// Byte spans encoded without the added-token vocabulary.
    #[cfg(test)]
    pub(crate) fn literal_spans(&self) -> &[std::ops::Range<usize>] { &self.literal_spans }
    /// Whether any image or audio source must be prepared.
    pub(crate) fn has_media(&self) -> bool {
        !self.work.images.is_empty() || !self.work.media.is_empty() || !self.work.audio.is_empty()
    }
}

/// Validate and render one chat request body for `profile`. Synchronous and
/// free of side effects except claiming a benchmark probe.
pub(crate) fn build(profile: &ModelProfile, limits: NativeLimits, headers: &axum::http::HeaderMap, body: Value)
    -> Result<Built, Rejection> {
    build_with_receipt(profile, limits, headers, body, None, false, None)
}

/// Where a request body holds the tools its prompt head defines, while they
/// are not the `tools` the model may call. Never read from a client.
const HEAD_TOOLS: &str = "cuteafd_head_tools";

/// `head_tools`, when given, is what the head of the prompt defines in place of
/// the body's `tools`; parsers and grammars follow `tools`.
fn build_with_receipt(profile: &ModelProfile, limits: NativeLimits, headers: &axum::http::HeaderMap, mut body: Value,
    head_tools: Option<Value>, late: bool, receipt: Option<Receipt>) -> Result<Built, Rejection> {
    if let Some(fields) = body.as_object_mut() {
        // No family emits token probabilities. Strip inactive client defaults
        // before family conversion and reject requests before claiming a probe.
        for (param, disabled) in [("logprobs", Value::Bool(false)), ("top_logprobs", Value::from(0))] {
            if fields.remove(param).is_some_and(|value| !value.is_null() && value != disabled) {
                let message = format!("{param} is not supported by Chat Completions");
                let error = crate::error::invalid_request(&message, Some(param));
                return Err(Rejection {
                    response: Some(error.into_response()),
                    ..Rejection::bad(message)
                });
            }
        }
        fields.remove(HEAD_TOOLS);
        fields.extend(head_tools.map(|tools| (HEAD_TOOLS.to_owned(), tools)));
    }
    if matches!(profile.encoding, ModelEncoding::Ernie55Flash(_)) {
        ernie55_flash::prepare_request(&mut body).map_err(Rejection::bad)?;
    }
    if matches!(profile.encoding, ModelEncoding::MiniMax(_)) {
        minimax::vision::validate_policy(&body).map_err(|message| Rejection {
            status:StatusCode::BAD_REQUEST,message:message.clone(),retry:false,too_long:None,preserve_503:false,
            response:Some((StatusCode::BAD_REQUEST,Json(json!({"error":{
                "message":message,"type":"invalid_request_error","param":"max_pixels"}}))).into_response()),
        })?;
    }
    images::guard_media(profile.paired_video || profile.ling_video.is_some(), &mut body, profile.capabilities).map_err(Rejection::bad)?;
    let probe = headers.get(probe::HEADER).and_then(|v| v.to_str().ok()).and_then(|id| probe::registry().claim(id));
    let probe_preparer = probe.as_ref().filter(|p| p.spec.feature_scoring())
        .and(profile.probe_media_preparer.as_ref());
    if let Some(p) = &probe {
        // Spans are checked against the loaded processor's geometry (what serving
        // expands); without a processor there is no geometry and media is refused below.
        let geometry = profile.media_preparer.as_ref().or(probe_preparer).map(|p| p.config().token_geometry());
        let audio = profile.audio_preparer.as_ref().map(|p| p.geometry())
            .unwrap_or(cuteafd_core::media::AudioTokenGeometry::MimoRvq);
        let checked = match geometry {
            Some(geometry) => p.spec.validate_media_geometries(geometry, audio),
            None => p.spec.validate_audio_geometry(audio),
        };
        if let Err(message) = checked {
            p.fail(format!("{message:#}"));
            return Err(Rejection::bad(message));
        }
        if !p.spec.media.is_empty() && ((!profile.capabilities.vision || profile.media_preparer.is_none())
            && probe_preparer.is_none() || matches!(profile.encoding, ModelEncoding::DeepseekV41)) {
            p.fail("probe media requires a loaded encoder");
            return Err(Rejection::bad("probe media requires a loaded encoder"));
        }
        if !p.spec.audio.is_empty() && (!profile.capabilities.audio || profile.audio_preparer.is_none()) {
            p.fail("probe audio requires a loaded encoder");
            return Err(Rejection::bad("probe audio requires a loaded encoder"));
        }
    }
    let v41_isolated = matches!(profile.encoding, ModelEncoding::DeepseekV41)
        && profile.v41_turns.isolates_control_tokens();
    let mut shield = literals::Shield::new(&body);
    build_shielded(profile, limits, probe, body, v41_isolated, late, &mut shield, receipt).map_err(|mut err| {
        err.message = shield.unescape(&err.message);
        err
    })
}

/// Chat `tools` as the chat conversion reads them.
fn head_definitions(tools: Value) -> Result<Vec<deepseek_recipe_core::tools::ToolDefinition>, Rejection> {
    if tools.as_array().is_some_and(Vec::is_empty) { return Ok(Vec::new()); }
    let request: ChatCompletionRequest = serde_json::from_value(json!({"model":"", "messages":[{"role":"user","content":""}], "tools":tools}))
        .map_err(Rejection::bad)?;
    Ok(request.convert(ConversionOptions::default()).map_err(Rejection::bad)?.conversation.tools)
}

fn build_shielded(
    profile: &ModelProfile,
    limits: NativeLimits,
    probe: Option<Arc<probe::Probe>>,
    mut body: Value,
    v41_isolated: bool,
    late: bool,
    shield: &mut literals::Shield,
    receipt: Option<Receipt>,
) -> Result<Built, Rejection> {
    let v41_image_escape = if v41_isolated {
        deepseek::v41_turns::escape_recipe_image_token(&mut body)
    } else {
        None
    };
    let head_tools = body.as_object_mut().and_then(|fields| fields.remove(HEAD_TOOLS));
    let tekken = match &profile.encoding {
        ModelEncoding::Mistral(encoding) => encoding.tekken_settings(),
        _ => None,
    };
    let arg_mode = match &profile.encoding {
        ModelEncoding::DeepseekV41
            if profile.v41_turns == deepseek::v41_turns::V41Turns::DropCompleted =>
        {
            literals::JsonArgMode::DoubleEncodedObject
        }
        ModelEncoding::Mistral(_) => literals::JsonArgMode::StringAndObject,
        _ => literals::JsonArgMode::ObjectOnly,
    };
    // Kimi shields while rendering. Tekken, ERNIE and DeepSeek V4.1 1214's
    // isolated renderer keep every non-control segment one uninterrupted
    // literal run, as their checkpoints encode it; marker-only spans would
    // split those BPE runs at marker boundaries. Ergo shields the final
    // template inputs, including tool definitions, without touching tool-result ids.
    if !v41_isolated && tekken.is_none() && !matches!(profile.encoding, ModelEncoding::Kimi(_) | ModelEncoding::Ernie55Flash(_) | ModelEncoding::Ergo(_) | ModelEncoding::Qwen4Moe(_)) {
        shield.messages(&mut body, &profile.literal_tokens, arg_mode);
    }
    let audio_sources = if profile.capabilities.audio {
        if profile.audio_preparer.is_none() { return Err(Rejection::unavailable("audio processor unavailable")); }
        media::audio::take_audio_sources(&mut body).map_err(Rejection::bad)?
    } else { Vec::new() };
    if probe.as_ref().is_some_and(|p| !p.spec.audio.is_empty() && p.spec.audio.len() != audio_sources.len()) {
        return Err(Rejection::bad("probe audio count differs from input_audio sources"));
    }
    if !audio_sources.is_empty() && profile.audio_health.as_ref().is_none_or(|h| !h.load(Ordering::Acquire)) {
        return Err(Rejection::unavailable("audio encoder unavailable"));
    }
    let (media_sources, videos) = match &profile.media_preparer {
        Some(preparer) => media::extract_sources(&body, preparer.limits.images, profile.paired_video || profile.ling_video.is_some()).map_err(Rejection::bad)?,
        None => (Vec::new(), Vec::new()),
    };
    if (!media_sources.is_empty() || probe.as_ref().is_some_and(|p| !p.spec.media.is_empty()))
        && profile.vision_health.as_ref().is_some_and(|h| !h.load(Ordering::Acquire)) {
        return Err(Rejection::unavailable("vision encoder unavailable"));
    }
    if !matches!(profile.encoding, ModelEncoding::DeepseekV41) && profile.capabilities.vision
        && profile.media_preparer.is_none() {
        return Err(Rejection::unavailable("vision image processor unavailable"));
    }
    let media_sources = if let Some(p) = probe.as_ref().filter(|p| !p.spec.media.is_empty()) {
        if !media_sources.is_empty() {
            return Err(Rejection::bad("probe media sources must not also appear in chat content"));
        }
        p.spec.media.iter().map(|span| {
            let source = span.image_url.as_ref().expect("validated probe source");
            media::MediaSource { url: source.url.clone(), low: source.detail.as_deref() == Some("low") }
        }).collect()
    } else { media_sources };
    // Families rendered from the checkpoint's own chat template.
    let glm = match &profile.encoding {
        ModelEncoding::Ernie55Flash(encoding) => Some(Templated::Ernie55Flash(encoding.clone())),
        ModelEncoding::Ling3(encoding) => Some(Templated::Ling3(encoding.clone())),
        ModelEncoding::Ergo(encoding) => Some(Templated::Ergo(encoding.clone())),
        ModelEncoding::Glm(encoding) => Some(Templated::Glm(encoding.clone())),
        ModelEncoding::Qwen(encoding) => Some(Templated::Qwen(encoding.clone())),
        ModelEncoding::Lfm3(encoding) => Some(Templated::Lfm3(encoding.clone())),
        ModelEncoding::Qwen4Moe(encoding) => Some(Templated::Qwen4Moe(encoding.clone())),
        ModelEncoding::Kimi(encoding) => Some(Templated::Kimi(encoding.clone())),
        ModelEncoding::Step5(encoding) => Some(Templated::Step5(encoding.clone())),
        ModelEncoding::Muse(encoding) => Some(Templated::Muse(encoding.clone())),
        ModelEncoding::Mistral(encoding) => Some(Templated::Mistral(encoding.clone())),
        ModelEncoding::MiniMax(encoding) => Some(Templated::MiniMax(encoding.clone())),
        ModelEncoding::Inkling(encoding) => Some(Templated::Inkling(encoding.clone())),
        ModelEncoding::Hy4Flash(encoding) => Some(Templated::Hy4Flash(encoding.clone())),
        ModelEncoding::DeepseekV4 | ModelEncoding::DeepseekV41 => None,
    };
    let assistance = match body.get("tool_decoding_assistance") {
        // glmrt constrained GLM tool calls only when strict or required.
        None | Some(Value::Null) => glm.is_none(),
        Some(Value::Bool(value)) => *value,
        _ => return Err(Rejection::bad("tool_decoding_assistance must be boolean")),
    };
    let response_format = body.get("response_format").cloned().filter(|v| !v.is_null());
    // The adapter crate deserializes `response_format.json_schema` into a
    // fieldless "accepted and ignored" variant, so the schema is only available
    // in the raw body. Enforce the OpenAI strict-mode subset here, before any
    // backend admission and independently of the thinking mode, reusing the
    // same validator as the OpenAI-compat `validate_request` path.
    if let Some(format) = response_format.as_ref() {
        if format.get("type").and_then(Value::as_str) == Some("json_schema") {
            if let Some(definition) = format.get("json_schema") {
                let strict = match definition.get("strict") {
                    None | Some(Value::Null) => false,
                    Some(Value::Bool(strict)) => *strict,
                    _ => return Err(Rejection::bad("response_format.json_schema.strict must be boolean")),
                };
                if strict {
                    if let Some(schema) = definition.get("schema") {
                        if let Err(rejection) = crate::schema::validate_strict_json_schema(
                            schema,
                            "response_format.json_schema.schema",
                        ) {
                            let message = rejection.message.clone();
                            return Err(Rejection { status: rejection.status, message, retry: false, too_long: None, preserve_503: false, response: Some(rejection.into_response()) });
                        }
                    }
                }
            }
        }
    }
    // The recipe rejects its regex variant, while native XGrammar supports it.
    // Keep the original format for enforcement and render it as ordinary text.
    if response_format.as_ref().and_then(|v| v.get("type")).and_then(Value::as_str) == Some("regex") {
        body["response_format"] = json!({"type":"text"});
    }
    if let ModelEncoding::Ling3(encoding) = &profile.encoding {
        encoding.sampling_defaults(&mut body);
    }
    let sampling = request_target_sampling(&body).map_err(Rejection::bad)?;
    let ignore_eos = match body.get("ignore_eos") {
        None | Some(Value::Null) => false,
        Some(value) => value.as_bool().ok_or_else(|| Rejection::bad("ignore_eos must be a boolean"))?,
    };
    let min_tokens = match body.get("min_tokens") {
        None | Some(Value::Null) => 0usize,
        Some(value) => value
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| Rejection::bad("min_tokens must be a non-negative integer"))?,
    };
    // V4.1's checkpoint encoder also takes a numeric budget (1-100), which the
    // adapter's enum cannot parse: take it out here and apply it after rendering.
    let v41_budget = v41_numeric_effort(&mut body, &profile.encoding).map_err(Rejection::bad)?;
    // The adapter's `seed` field is `u64`; cuteafd keeps the signed convention,
    // so drop it after resolution to keep a negative seed from failing serde.
    if let Some(object) = body.as_object_mut() {
        object.remove("seed");
    }
    // GLM renders the checkpoint template from the request itself; the
    // adapter below still validates it and owns tools and sampling options.
    let glm_request = match glm.map(|encoding| (encoding.thinking(&body), encoding)) {
        None => None,
        Some((Ok(thinking), encoding)) => {
            let mut raw = body.clone();
            if let Some(tools) = &head_tools { raw["tools"] = tools.clone(); }
            Some((encoding, raw, thinking))
        }
        Some((Err(message), _)) => return Err(Rejection::bad(message)),
    };
    if !videos.is_empty() {
        if probe.is_some() && matches!(profile.encoding, ModelEncoding::Glm(_)) {
            return Err(Rejection::bad("GLM-5.4 video probes are unsupported"));
        }
        if profile.ling_video.is_some() && (media_sources.len() != 1 || probe.is_some()) {
            return Err(Rejection::bad("Ling video accepts one clip without images or probes"));
        }
        // The native template retained the original parts. The text adapter only validates the envelope.
        media::glimmer::strip_adapter_video(&mut body);
    }
    // Clients written for vLLM/SGLang send `enable_thinking` (top level or in
    // `chat_template_kwargs`) instead of `thinking.type`; honour it for every
    // template when `thinking` itself is absent.
    let enable_thinking = match (body.get("thinking").filter(|v| !v.is_null()), glm_request.is_none()) {
        (None, true) => match glm5::resolve_thinking(&body) {
            Ok(thinking) if body.get("enable_thinking").filter(|v| !v.is_null()).is_some()
                || body.get("chat_template_kwargs").and_then(|v| v.get("enable_thinking")).filter(|v| !v.is_null()).is_some()
                || body.get("chat_template_kwargs").and_then(|v| v.get("thinking")).and_then(Value::as_bool).is_some()
                => Some(thinking),
            Ok(_) => None,
            Err(message) => return Err(Rejection::bad(message)),
        },
        _ => None,
    };
    if !audio_sources.is_empty() {
        if glm_request.is_none() { return Err(Rejection::bad("audio requires a checkpoint chat template")); }
        media::audio::strip_adapter_audio(&mut body);
    }
    if glm_request.is_some() {
        if let Some(kind) = body.get("thinking").and_then(Value::as_str).map(str::to_owned) {
            body["thinking"] = json!({"type": kind.to_ascii_lowercase()});
        }
    }
    // The adapter only accepts a subset of named efforts; Inkling already validated
    // and retained its native numeric/named value in glm_request.
    if matches!(&glm_request, Some((Templated::Inkling(_) | Templated::Qwen4Moe(_), _, _))) {
        if let Some(object) = body.as_object_mut() { object.remove("reasoning_effort"); }
    }
    if matches!(&glm_request, Some((Templated::Qwen4Moe(_), _, _))) {
        if let Some(object) = body.as_object_mut() { object.remove("thinking"); }
    }
    if tekken.is_some() {
        mistral::tekken::prepare_adapter(&mut body).map_err(Rejection::bad)?;
    } else if matches!(profile.encoding, ModelEncoding::Mistral(_)) {
        mistral::prompt::prepare_adapter_messages(&mut body, false).map_err(Rejection::bad)?;
    }
    let mut parsed: ChatCompletionRequest = serde_json::from_value(body).map_err(Rejection::bad)?;
    let include_usage = parsed.include_usage();
    let parallel = parsed.parallel_tool_calls.unwrap_or(true);
    let selection = tools::Selection::extract(&mut parsed);
    // Native serving defaults to thinking at the adapter's high effort. Explicit
    // thinking/effort settings retain the official conversion precedence.
    let mut converted = parsed.convert(ConversionOptions::default().with_default_thinking_mode(true))
        .map_err(Rejection::bad)?;
    if let Some(marker) = v41_image_escape.as_deref() {
        deepseek::v41_turns::unescape_recipe_image_token_tools(&mut converted.conversation.tools, marker);
    }
    let declared_tools = converted.conversation.tools.clone();
    selection.apply(&mut converted.conversation.tools).map_err(Rejection::bad)?;
    if let Some((_, _, thinking)) = &glm_request {
        converted.conversation.thinking_mode = thinking.enabled;
    }
    if let Some(thinking) = enable_thinking {
        converted.conversation.thinking_mode = thinking;
    }
    // `convert` derives the stream parser's starting stage from the thinking
    // mode before the overrides above can change it; a stale stage delivers the
    // answer's leading text as reasoning_content.
    converted.parsing_options.reasoning_initial_stage = converted.conversation.thinking_mode
        .then_some(deepseek_recipe::stream::state_machine::ReasoningStage::Start);
    // The served id, or (with the gateway mounted) any id its model map
    // lists or accepts, so every id /v1/models advertises also works here.
    // Responses echo the id the client sent, as the gateway's do.
    let requested = converted.model.clone().unwrap_or_default();
    let model = if requested == profile.id { requested } else {
        match profile.gateway.as_ref().filter(|_| !requested.is_empty()).map(|mount| mount.models.resolve(&requested)) {
            Some(Ok(served)) if served == profile.id => requested,
            _ => return Err(Rejection::bad(format!("model must be {}", profile.id))),
        }
    };
    let requested_max = converted.inference_options.max_tokens;
    let max_tokens = limits.requested_output(requested_max).map_err(Rejection::bad)?;
    if let Some(requested_max) = requested_max {
        if min_tokens > requested_max as usize {
            return Err(Rejection::bad(format!(
                "min_tokens ({min_tokens}) cannot exceed max_tokens ({requested_max})"
            )));
        }
    }
    if min_tokens > max_tokens {
        return Err(Rejection::bad(format!(
            "min_tokens ({min_tokens}) exceeds server max_output_tokens limit ({max_tokens})"
        )));
    }
    let structured_response_format = response_format
        .as_ref()
        .and_then(|v| v.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|kind| matches!(kind, "json_object" | "json_schema" | "regex"));
    if structured_response_format && (min_tokens > 0 || ignore_eos) {
        return Err(Rejection::bad(
            "structured response_format cannot be combined with min_tokens or ignore_eos",
        ));
    }
    // Tekken retains the user's schema in the prompt even when the
    // output grammar permits any JSON object or array.
    let tekken_format = if tekken.is_some() {
        mistral::tekken::grammar_override(response_format.as_ref()).map_err(Rejection::bad)?
    } else { None };
    let output_format = tekken_format.as_ref().or(response_format.as_ref());
    let response_validator = constraints::response_validator(output_format).map_err(Rejection::bad)?;
    let tool_constraints = {
        let syntax = match &glm_request {
            Some((Templated::Glm(_), _, _)) => tools::ToolSyntax::GlmXml,
            Some((Templated::Ling3(_), _, _)) => tools::ToolSyntax::LingXml,
            Some((Templated::Qwen4Moe(_), _, _)) => tools::ToolSyntax::Qwen4Moe,
            Some((Templated::Qwen(encoding), _, _)) => tools::ToolSyntax::QwenXml(encoding.call_form()),
            Some((Templated::Lfm3(_), _, _)) => tools::ToolSyntax::QwenXml(lfm3::CALL_FORM),
            Some((Templated::Step5(_), _, _)) => tools::ToolSyntax::QwenXml(step5::CALL_FORM),
            Some((Templated::Kimi(_), _, _)) => tools::ToolSyntax::KimiXtml,
            Some((Templated::Muse(_), _, _)) => tools::ToolSyntax::MuseAtem,
            Some((Templated::Mistral(_), _, _)) => tools::ToolSyntax::MistralCalls,
            Some((Templated::MiniMax(_), _, _)) => tools::ToolSyntax::MiniMaxXml,
            Some((Templated::Inkling(encoding), _, _)) => tools::ToolSyntax::InklingJson { sort_nested: encoding.sorts_nested() },
            Some((Templated::Hy4Flash(encoding), _, _)) => tools::ToolSyntax::Hy4Xml(encoding.tokens().tools),
            Some((Templated::Ernie55Flash(_), _, _)) => tools::ToolSyntax::ErnieXml,
            Some((Templated::Ergo(_), _, _)) => tools::ToolSyntax::ErgoJson,
            None if matches!(profile.encoding, ModelEncoding::DeepseekV4) => tools::ToolSyntax::DsmlV4,
            None => tools::ToolSyntax::Dsml,
        };
        tools::ToolConstraints::new(&converted.conversation.tools,
            converted.conversation.tool_choice, selection.required, parallel,
            assistance || response_format.as_ref().is_some_and(|v| v["type"] != "text"), syntax).map_err(Rejection::bad)?
    };
    let tools_declared = !converted.conversation.tools.is_empty();
    let constraint = match (&profile.encoding, profile.encoding.reasoning_close(tools_declared)) {
        (ModelEncoding::Inkling(_), _) => constraints::inkling_response_constraint(response_format.clone(), tool_constraints.as_ref()),
        (ModelEncoding::Ling3(encoding), _) => constraints::ling_response_constraint(response_format.clone(),
            converted.conversation.thinking_mode, tool_constraints.as_ref(),
            encoding.tokens().think_close),
        (ModelEncoding::Muse(_), _) if !converted.conversation.thinking_mode =>
            constraints::response_constraint(response_format.clone(), tool_constraints.as_ref(), None),
        (ModelEncoding::Muse(_), _) => constraints::muse_response_constraint(response_format.clone(), tool_constraints.as_ref()),
        (ModelEncoding::Mistral(_), _) if !converted.conversation.thinking_mode =>
            constraints::response_constraint(output_format.cloned(), tool_constraints.as_ref(), None),
        (ModelEncoding::Mistral(encoding), _) => constraints::mistral_response_constraint(output_format.cloned(),
            tool_constraints.as_ref(), encoding.tokens().think),
        (ModelEncoding::MiniMax(_), _) if !converted.conversation.thinking_mode =>
            constraints::response_constraint(response_format.clone(), tool_constraints.as_ref(), None),
        (ModelEncoding::MiniMax(encoding), _) => constraints::minimax_response_constraint(response_format.clone(),
            tool_constraints.as_ref(), encoding.tokens().think),
        (_, Some(close)) => constraints::response_constraint(response_format.clone(), tool_constraints.as_ref(),
            converted.conversation.thinking_mode.then_some(close)),
        (_, None) => constraints::kimi_response_constraint(response_format.clone(), converted.conversation.thinking_mode,
            tool_constraints.as_ref()),
    }.map_err(Rejection::bad)?;
    let streaming = converted.stream;
    let tools_offered = tools_declared && converted.conversation.tool_choice != deepseek_recipe_core::tools::ToolChoice::None;
    let stop_token_ids = profile.stop_token_ids(if matches!(profile.encoding, ModelEncoding::Ling3(_)) {
        tools_offered
    } else {
        tools_declared
    });
    // Streamed requests let parsers produce incremental deltas; the shared
    // CompletionValidator passes them through only for declared constrained
    // non-fallback tools and holds buffered/unconstrained/fallback calls
    // atomically until complete and validated.
    let stream_args = streaming;
    let stop_sequences = converted.parsing_options.stop_sequences.clone();
    let stop_policy = cuteafd_core::StopPolicy { ignore_eos, min_tokens };
    // When min_tokens > 0, defer client stop-string matching to GlmStreamProcessor so
    // stop strings never terminate generation while generated < min_tokens (vLLM parity).
    let parser_stops: Vec<String> = if min_tokens > 0 { Vec::new() } else { stop_sequences.clone() };
    let processor_stops: Vec<String> = if min_tokens > 0 { stop_sequences.clone() } else { Vec::new() };
    let id = receipt.as_ref().map_or_else(prefill_timing::completion_id, |r| r.id().to_owned());
    let tap = Arc::new(Mutex::new(Tap::default()));
    // Created here so the engine and the response renderer share one handle.
    let finish_detail = FinishDetail::default();
    let generator = Tapped { inner: ChatCompletionRequest::chunk_generator(&converted, id.clone(), model.clone())
        .with_include_usage(!streaming || include_usage), tap: tap.clone() };
    let expanded_media_probe = probe.as_ref().is_some_and(|p| !p.spec.media.is_empty() || !p.spec.audio.is_empty());
    let mut direct_literals = None;
    let mut unstable_tail = false;
    let mut glm_request = glm_request;
    let mut response_format = response_format;
    // Shield tool schemas and response_format on prompt-rendering copies only,
    // after validation, ToolConstraints, and output parsers captured originals.
    // Ergo, Kimi, and Ling3 shield them in render_literals; Tekken, ERNIE and Qwen4Moe
    // emit direct literal spans.
    let prompt_tools_shielded = tekken.is_none() && glm_request.as_mut().is_some_and(|(encoding, raw, _)| {
        if matches!(
            encoding,
            Templated::Ergo(_)
                | Templated::Ernie55Flash(_)
                | Templated::Qwen4Moe(_)
                | Templated::Kimi(_)
                | Templated::Ling3(_)
        ) {
            return false;
        }
        shield.tools(raw, &profile.literal_tokens);
        shield.response_format(&mut response_format, &profile.literal_tokens);
        true
    });
    // The tools the head of the prompt defines.
    let prompt_tools = match head_tools {
        Some(tools) => {
            let mut tools = head_definitions(tools)?;
            if let Some(marker) = v41_image_escape.as_deref() {
                deepseek::v41_turns::unescape_recipe_image_token_tools(&mut tools, marker);
            }
            tools
        }
        None => declared_tools,
    };
    let prompt_tools_offered = !prompt_tools.is_empty()
        && converted.conversation.tool_choice != deepseek_recipe_core::tools::ToolChoice::None;
    let mut prompt_tool_names: Vec<String> = prompt_tools.iter().map(|tool| {
        if prompt_tools_shielded { shield.literal(&tool.name, &profile.literal_tokens) } else { tool.name.clone() }
    }).collect();
    if let Some((_, raw, _)) = &mut glm_request {
        if late {
            engine::late_tools::apply(&profile.encoding, raw, &mut prompt_tool_names);
        } else if matches!(&profile.encoding, ModelEncoding::Qwen(enc) if enc.message_tools) {
            for message in raw["messages"].as_array_mut().into_iter().flatten() {
                if let Some(fields) = message.as_object_mut() { fields.remove("cuteafd_message_tools"); }
            }
        }
    }
    let (prompt, image_sources, processor) = match glm_request {
        Some((Templated::Ergo(encoding), raw, thinking)) => {
            let offered = tools_declared && converted.conversation.tool_choice != deepseek_recipe_core::tools::ToolChoice::None;
            let tool_names = if prompt_tools_offered { prompt_tool_names } else { Vec::new() };
            let prompt = encoding.render_literals(&raw, thinking.enabled, &tool_names,
                &mut |text| shield.literal(text, &profile.literal_tokens)).map_err(Rejection::bad)?;
            let parser = ergo::ErgoOutputParser::with_stream_args(ergo::ErgoParserOptions {
                thinking: thinking.enabled,
                tools: offered.then(|| converted.conversation.tools.clone()),
                stop_sequences: parser_stops.clone(),
            }, stream_args).with_stop_policy(stop_policy);
            let parser = JsonAnswer::new(parser, response_validator.is_some(),
                thinking.enabled.then_some(ergo::THINK_CLOSE), &parser_stops);
            (prompt, Vec::new(), OutputProcessor::Ergo(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        Some((Templated::Ernie55Flash(encoding), raw, thinking)) => {
            let (prompt, spans) = encoding.render(&raw, &thinking).map_err(Rejection::bad)?;
            direct_literals = Some(spans);
            let parser = ernie55_flash::ErnieOutputParser::with_stream_args(ernie55_flash::ErnieParserOptions {
                thinking: thinking.enabled,
                tools: (tools_declared && converted.conversation.tool_choice != deepseek_recipe_core::tools::ToolChoice::None)
                    .then(|| converted.conversation.tools.clone()),
                stop_sequences: parser_stops.clone() }, stream_args).map_err(Rejection::bad)?
                .with_stop_policy(stop_policy);
            let parser = JsonAnswer::new(parser, response_validator.is_some(),
                thinking.enabled.then_some(ernie55_flash::THINK_END), &parser_stops);
            (prompt, Vec::new(), OutputProcessor::Ernie55Flash(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        Some((Templated::Qwen4Moe(encoding), raw, thinking)) => {
            let mut options = qwen4_moe::Options::from_chat(&raw).map_err(Rejection::bad)?;
            if prompt_tools_offered {
                options.tools = raw["tools"].as_array().cloned();
            }
            // Native probe ids already contain image rows, irrespective of chat template.
            let prompt = if expanded_media_probe {
                String::new()
            } else {
                let (prompt, spans) = encoding.render_chat(
                    raw["messages"].as_array().ok_or_else(|| Rejection::bad("messages must be an array"))?,
                    &options,
                ).map_err(Rejection::bad)?;
                direct_literals = Some(spans);
                prompt
            };
            let permitted = if tools_offered { converted.conversation.tools.iter().map(|tool| tool.name.clone()).collect() }
                else { Vec::new() };
            let outcomes = tool_constraints
                .as_ref()
                .map(|constraints| constraints.outcomes().clone())
                .unwrap_or_default();
            let parser = qwen4_moe::output::OutputParser::new(&encoding, thinking.enabled, parser_stops.clone())
                .with_tools(permitted, parallel)
                .with_stream_args(stream_args, outcomes)
                .with_schemas(converted.conversation.tools.iter().map(|tool| (tool.name.clone(), tool.parameters.clone())))
                .with_stop_policy(stop_policy);
            (prompt, Vec::new(), OutputProcessor::Qwen4Moe(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        Some((Templated::Kimi(encoding), raw, thinking)) => {
            let prompt = if expanded_media_probe { String::new() } else {
                encoding.render_literals(&raw, thinking.enabled, &mut |text| shield.literal(text, &profile.literal_tokens)).map_err(Rejection::bad)?
            };
            let parser = kimi::KimiOutputParser::with_stream_args(kimi::KimiParserOptions { thinking:thinking.enabled,
                tools:(tools_declared && converted.conversation.tool_choice != deepseek_recipe_core::tools::ToolChoice::None)
                    .then(|| converted.conversation.tools.clone()),
                stop_sequences: parser_stops.clone() }, stream_args).with_stop_policy(stop_policy);
            (prompt, Vec::new(), OutputProcessor::Kimi(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        Some((Templated::Ling3(encoding), raw, thinking)) => {
            let options = glm5::GlmPromptOptions {
                thinking: thinking.enabled, reasoning_effort: None, response_format,
                tool_names: if prompt_tools_offered { prompt_tool_names } else { Vec::new() },
            };
            let prompt = if expanded_media_probe { String::new() } else {
                encoding.render_literals(&raw, &options, &mut |text| shield.literal(text, &profile.literal_tokens))
                    .map_err(Rejection::bad)?
            };
            let parser = glm5::GlmOutputParser::with_stream_args(glm5::GlmParserOptions {
                thinking: thinking.enabled, tools: tools_offered.then(|| converted.conversation.tools.clone()),
                stop_sequences: parser_stops.clone(), id: id.clone() }, stream_args).with_ling_roles()
                .with_json_answer(response_validator.is_some())
                .with_stop_policy(stop_policy);
            (prompt, Vec::new(), OutputProcessor::Glm(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        Some((Templated::Glm(encoding), raw, thinking)) => {
            let options = glm5::GlmPromptOptions { thinking: thinking.enabled, reasoning_effort: thinking.effort,
                tool_names: prompt_tool_names,
                response_format };
            // Native probe ids already contain image rows, irrespective of chat template.
            let prompt = if expanded_media_probe { String::new() } else {
                encoding.render(&raw, &options).map_err(Rejection::bad)?
            };
            let parser = glm5::GlmOutputParser::with_stream_args(glm5::GlmParserOptions { thinking: thinking.enabled,
                tools: tools_declared.then(|| converted.conversation.tools.clone()),
                stop_sequences: parser_stops.clone(), id: id.clone() }, stream_args)
                .with_json_answer(response_validator.is_some())
                .with_stop_policy(stop_policy);
            (prompt, Vec::new(), OutputProcessor::Glm(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        Some((Templated::Step5(encoding), raw, thinking)) => {
            let options = step5::Step5PromptOptions {
                tool_names: prompt_tool_names,
                response_format };
            let prompt = if expanded_media_probe { String::new() } else {
                encoding.render(&raw, &options).map_err(Rejection::bad)?
            };
            let parser = step5::Step5OutputParser::with_stream_args(step5::Step5ParserOptions {
                thinking: thinking.enabled,
                tools: tools_declared.then(|| converted.conversation.tools.clone()),
                stop_sequences: parser_stops.clone() }, stream_args).with_stop_policy(stop_policy);
            let parser = JsonAnswer::new(parser, response_validator.is_some(),
                thinking.enabled.then_some(qwen4::parser::THINK_CLOSE), &parser_stops);
            (prompt, Vec::new(), OutputProcessor::Step5(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        Some((Templated::Muse(encoding), raw, thinking)) => {
            let options = muse::MusePromptOptions {
                tool_names: prompt_tool_names,
                response_format };
            let prompt = if expanded_media_probe { String::new() } else {
                encoding.render(&raw, &options).map_err(Rejection::bad)?
            };
            let parser = muse::MuseOutputParser::with_stream_args(muse::MuseParserOptions {
                prefilled_user: !thinking.enabled,
                tools: (tools_declared && converted.conversation.tool_choice != deepseek_recipe_core::tools::ToolChoice::None)
                    .then(|| converted.conversation.tools.clone()),
                stop_sequences: parser_stops.clone() }, stream_args).with_stop_policy(stop_policy);
            (prompt, Vec::new(), OutputProcessor::Muse(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        Some((Templated::Mistral(encoding), raw, _thinking)) => {
            let options = mistral::MistralPromptOptions {
                tool_names: prompt_tool_names,
                response_format };
            let prompt = if expanded_media_probe { String::new() } else {
                let (prompt, spans) = encoding.render_prompt(&raw, &options).map_err(Rejection::bad)?;
                direct_literals = spans;
                prompt
            };
            let parser = mistral::MistralOutputParser::with_stream_args(mistral::MistralParserOptions {
                tools: tools_declared.then(|| converted.conversation.tools.clone()),
                stop_sequences: parser_stops.clone() }, stream_args).with_stop_policy(stop_policy);
            (prompt, Vec::new(), OutputProcessor::Mistral(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        Some((Templated::Inkling(encoding), raw, _thinking)) => {
            let options = inkling2::InklingPromptOptions {
                tool_names: prompt_tool_names };
            let prompt = encoding.render(&raw, &options).map_err(Rejection::bad)?;
            let parser = inkling2::InklingOutputParser::with_stream_args(inkling2::InklingParserOptions {
                tools: (tools_declared && converted.conversation.tool_choice != deepseek_recipe_core::tools::ToolChoice::None)
                    .then(|| converted.conversation.tools.clone()),
                stop_sequences: parser_stops.clone() }, stream_args).with_stop_policy(stop_policy);
            (prompt, Vec::new(), OutputProcessor::Inkling(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        Some((Templated::Hy4Flash(encoding), raw, thinking)) => {
            let options = hy4_flash::Hy4PromptOptions {
                tool_names: prompt_tool_names };
            let prompt = if expanded_media_probe { String::new() } else {
                encoding.render(&raw, &options).map_err(Rejection::bad)?
            };
            let parser = hy4_flash::Hy4OutputParser::with_stream_args(hy4_flash::Hy4ParserOptions {
                thinking: thinking.enabled,
                tools: (tools_declared && converted.conversation.tool_choice != deepseek_recipe_core::tools::ToolChoice::None)
                    .then(|| converted.conversation.tools.clone()),
                stop_sequences: parser_stops.clone(),
                id: id.clone() }, stream_args).with_json_answer(response_validator.is_some())
                .with_stop_policy(stop_policy);
            (prompt, Vec::new(), OutputProcessor::Hy4Flash(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        Some((Templated::MiniMax(encoding), raw, _thinking)) => {
            let options = minimax::MiniMaxPromptOptions {
                tool_names: prompt_tool_names };
            let prompt = encoding.render(&raw, &options).map_err(Rejection::bad)?;
            let parser = minimax::MiniMaxOutputParser::new(minimax::MiniMaxParserOptions {
                tools: tools_declared.then(|| converted.conversation.tools.clone()),
                stop_sequences: parser_stops.clone() }).with_stop_policy(stop_policy);
            (prompt, Vec::new(), OutputProcessor::MiniMax(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        Some((Templated::Qwen(encoding), raw, thinking)) => {
            let options = qwen4::QwenPromptOptions { thinking: thinking.enabled,
                tool_names: prompt_tool_names,
                response_format };
            // Native probe ids already contain image rows, irrespective of chat template.
            let prompt = if expanded_media_probe { String::new() } else {
                encoding.render(&raw, &options).map_err(Rejection::bad)?
            };
            let parser = qwen4::QwenOutputParser::with_stream_args(qwen4::QwenParserOptions { thinking: thinking.enabled,
                tools: tools_declared.then(|| converted.conversation.tools.clone()),
                stop_sequences: parser_stops.clone() }, stream_args).with_stop_policy(stop_policy).with_call_form(encoding.call_form());
            let parser = JsonAnswer::new(parser, response_validator.is_some(),
                thinking.enabled.then_some(qwen4::parser::THINK_CLOSE), &parser_stops);
            (prompt, Vec::new(), OutputProcessor::Qwen(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        Some((Templated::Lfm3(encoding), raw, thinking)) => {
            let options = lfm3::Lfm3PromptOptions { thinking: thinking.enabled,
                tool_names: prompt_tool_names,
                response_format };
            let prompt = if expanded_media_probe { String::new() } else {
                encoding.render(&raw, &options).map_err(Rejection::bad)?
            };
            let parser = lfm3::Lfm3OutputParser::with_stream_args(lfm3::Lfm3ParserOptions { thinking: thinking.enabled,
                tools: tools_declared.then(|| converted.conversation.tools.clone()),
                stop_sequences: parser_stops.clone() }, stream_args).with_stop_policy(stop_policy);
            let parser = JsonAnswer::new(parser, response_validator.is_some(),
                thinking.enabled.then_some(lfm3::parser::THINK_CLOSE), &parser_stops);
            (prompt, Vec::new(), OutputProcessor::Lfm3(glm5::GlmStreamProcessor::new(generator, parser)
                .with_stop_policy(stop_policy, processor_stops.clone())
                .with_finish_detail(finish_detail.clone())))
        }
        None => {
            let json_answer = response_validator.is_some() && !converted.parsing_options.tool_call_initial_stage;
            let mut parsing_options = converted.parsing_options;
            if min_tokens > 0 {
                parsing_options.stop_sequences.clear();
            }
            let parser = deepseek::parser::DeepseekOutputParser::with_stream_args(parsing_options, stream_args);
            let parser = JsonAnswer::new(parser, json_answer,
                converted.conversation.thinking_mode.then_some(deepseek_recipe::stream::state_machine::REASONING_END_LABEL),
                &parser_stops);
            if expanded_media_probe {
                // Supplied native ids already contain image rows; do not render another prompt.
                (String::new(), Vec::new(), OutputProcessor::Deepseek(glm5::GlmStreamProcessor::new(generator, parser)
                    .with_stop_policy(stop_policy, processor_stops.clone())
                    .with_finish_detail(finish_detail.clone())))
            } else {
            converted.conversation.tools = prompt_tools;
            unstable_tail = matches!(profile.encoding, ModelEncoding::DeepseekV41)
                && profile.v41_turns.drops_reasoning(&converted.conversation);
            if !v41_isolated {
                shield.tool_definitions(&mut converted.conversation.tools, &profile.literal_tokens);
            }
            let rendered = if matches!(profile.encoding, ModelEncoding::DeepseekV4) {
                DeepseekV4Encoding::new().render_conversation(&converted.conversation)
            } else if v41_isolated {
                let budget = converted.conversation.thinking_mode.then(|| {
                    v41_budget.unwrap_or_else(|| v41_effort_budget(converted.conversation.reasoning_effort))
                });
                let isolated = deepseek::v41_turns::render_isolated(
                    &converted.conversation,
                    budget,
                    v41_image_escape.as_deref(),
                );
                direct_literals = Some(isolated.literal_spans);
                deepseek_recipe_encoding::RenderedPrompt {
                    prompt: isolated.prompt,
                    image_sources: isolated.image_sources,
                }
            } else {
                let mut rendered = deepseek::v41_turns::render(&converted.conversation, profile.v41_turns)
                    .map_err(Rejection::bad)?;
                if converted.conversation.thinking_mode {
                    let budget = v41_budget.unwrap_or_else(|| v41_effort_budget(converted.conversation.reasoning_effort));
                    rendered.prompt = v41_set_effort_budget(rendered.prompt, budget);
                }
                rendered
            };
            (rendered.prompt, rendered.image_sources,
                OutputProcessor::Deepseek(glm5::GlmStreamProcessor::new(generator, parser)
                    .with_stop_policy(stop_policy, processor_stops.clone())
                    .with_finish_detail(finish_detail.clone())))
            }
        }
    };
    // Rendered sources own the image payloads needed by preprocessing. Do not
    // retain another copy of their data URLs throughout the generated response.
    drop(converted.conversation);
    let validator = tools::CompletionValidator::new(response_validator, tool_constraints, streaming);
    if !image_sources.is_empty() && profile.vision_health.as_ref().is_some_and(|h| !h.load(Ordering::Acquire)) {
        return Err(Rejection::unavailable("vision encoder unavailable"));
    }
    if image_sources.len() > cuteafd_loader_io::V41_MAX_IMAGES {
        return Err(Rejection::bad("at most 16 images are supported"));
    }
    let (prompt, literal_spans) = if let Some(spans) = direct_literals { (prompt, spans) }
        else { shield.finish(prompt, matches!(profile.encoding, ModelEncoding::DeepseekV41)) };
    let prefix_cache_source = if unstable_tail { PrefixCacheSource::before_last_token() } else { PrefixCacheSource::default() };
    Ok(Built { prefix_cache_source, receipt, prompt, literal_spans, constraint, max_tokens, ignore_eos, min_tokens, sampling, stop_token_ids, processor, validator,
        work: MediaWork { images: image_sources, media: media_sources, videos, audio: audio_sources },
        probe, streaming, include_usage, id, model, stop_sequences, tap, finish_detail })
}

/// Prepared media for one request (decoded on blocking threads).
struct Prepared {
    video_prompts: Vec<String>,
    image_groups: Vec<cuteafd_loader_io::media::PreparedImageGroup>,
    images: Vec<cuteafd_loader_io::V41Image>,
    media: Vec<Arc<cuteafd_loader_io::media::PreparedImage>>,
    audio: Vec<Arc<cuteafd_loader_io::media::audio::PreparedAudio>>,
}

impl Prepared {
    fn image_tokens(&self) -> usize { self.media.iter().map(|image| image.tokens).sum() }
    fn audio_tokens(&self) -> usize { self.audio.iter().map(|clip| clip.geometry.tokens).sum() }
}

/// Decode and encode the request's image and audio sources. The queue permit
/// (when held) bounds waiters while the decoders run.
async fn prepare_media(profile: &ModelProfile, decoder: &images::ImageDecoder, work: MediaWork,
    probe: Option<&Arc<probe::Probe>>) -> Result<Prepared, Rejection> {
    let MediaWork { images: image_sources, media: media_sources, videos, audio: audio_sources } = work;
    let images = if image_sources.is_empty() { Vec::new() } else {
        // A C16 burst should wait here instead of imposing a hidden C4 image limit.
        let slot = decoder.slots.clone().acquire_owned().await
            .map_err(|_| Rejection::unavailable("image preparation is closed"))?;
        let decoder = decoder.clone();
        match tokio::task::spawn_blocking(move || {
            let _slot = slot;
            decoder.decode(image_sources)
        }).await {
            Ok(Ok(images)) => images,
            Ok(Err(e)) => return Err(Rejection::bad(format!("{e:#}"))),
            Err(e) => return Err(Rejection::new(StatusCode::INTERNAL_SERVER_ERROR, e)),
        }
    };
    let ling_video = profile.ling_video.filter(|_| !videos.is_empty());
    let grouped=profile.grouped_images && probe.is_none_or(|p|p.spec.media.is_empty());
    let (media,image_groups,video_prompts) = if media_sources.is_empty() { (Vec::new(),Vec::new(),Vec::new()) } else {
        let preparer = profile.media_preparer.as_ref().or_else(|| probe.filter(|p| p.spec.feature_scoring())
            .and(profile.probe_media_preparer.as_ref())).expect("validated media preparer").clone();
        let slot = preparer.slots.clone().acquire_owned().await
            .map_err(|_| Rejection::unavailable("image preparation is closed"))?;
        let hashes = probe.map(|p| p.spec.media.iter()
            .map(|span| span.fixture.as_ref().map(|f| f.sha256.clone())).collect::<Vec<_>>()).unwrap_or_default();
        match tokio::task::spawn_blocking(move || {
            let _slot = slot;
            if let Some(decode) = ling_video {
                let (prompt, pairs) = preparer.prepare_ling_video(&media_sources[0].url, decode)?;
                return Ok((pairs, Vec::new(), vec![prompt]));
            }
            if grouped {
                let groups=preparer.prepare_groups(&media_sources)?;
                let images=groups.iter().flat_map(|g|g.images.iter().cloned()).collect();
                Ok::<_,anyhow::Error>((images,groups,Vec::new()))
            } else {
                let (prepared, prompts) = preparer.prepare_visual(&media_sources, &hashes, &videos)?;
                Ok((prepared.images, Vec::new(), prompts))
            }
        }).await {
            Ok(Ok(prepared)) => prepared,
            Ok(Err(message)) => return Err(Rejection::visual_media(message)),
            Err(message) => return Err(Rejection::new(StatusCode::INTERNAL_SERVER_ERROR, message)),
        }
    };
    let audio = if audio_sources.is_empty() { Vec::new() } else {
        let preparer = profile.audio_preparer.as_ref().expect("sources require audio preparer").clone();
        let slot = preparer.slots.clone().acquire_owned().await
            .map_err(|_| Rejection::unavailable("media preparation is closed"))?;
        match tokio::task::spawn_blocking(move || {
            let _slot = slot;
            let sources = audio_sources.iter().map(|(data, format)| media::audio::AudioSource { data, format: *format }).collect::<Vec<_>>();
            preparer.prepare(&sources)
        }).await {
            Ok(Ok(prepared)) => prepared.clips,
            Ok(Err(message)) => return Err(Rejection::bad(message)),
            Err(message) => return Err(Rejection::new(StatusCode::INTERNAL_SERVER_ERROR, message)),
        }
    };
    Ok(Prepared { image_groups, images, media, audio, video_prompts })
}

/// Shared engine-facing state the chat route and the gateway backend submit through.
#[derive(Clone)]
pub(crate) struct Submitter {
    queue: mpsc::Sender<NativeRequest>,
    admission: admission::Admission,
    images: images::ImageDecoder,
    recorded_health: health::HealthWitness,
}

/// A request the engine accepted: its protocol chunk stream plus what the
/// response renderers need around it.
pub(crate) struct Running {
    pub(crate) chunks: std::pin::Pin<Box<dyn futures::Stream<Item = anyhow::Result<ChatChunk>> + Send>>,
    /// Set when the engine failed or disconnected; checked before success frames.
    pub(crate) failure: Arc<Mutex<Option<NativeFailure>>>,
    pub(crate) recorded_health: health::HealthWitness,
    pub(crate) image_tokens: usize,
    pub(crate) audio_tokens: usize,
    prefix_cache_source: PrefixCacheSource,
    finish_detail: FinishDetail,
    usage: Option<crate::usage::UsageHandle>,
    /// The engine's prompt accounting at admission, before any output.
    pub(crate) prompt_usage: Option<PromptUsage>,
    /// The prompt usage and matched client stop string, observed as the
    /// generator sees them.
    pub(crate) tap: Arc<Mutex<Tap>>,
    streaming: bool,
    include_usage: bool,
    id: String,
    model: String,
}

/// What the gateway reads from the chunk generator's input that the chat
/// chunk itself does not carry.
#[derive(Debug, Default, Clone)]
pub(crate) struct Tap {
    pub prompt: PromptUsage,
    /// The client stop string the parser ended on.
    pub stop_sequence: Option<String>,
}

/// Wraps the chat chunk generator to observe prompt usage and the stop sequence.
pub(crate) struct Tapped<G> { inner: G, tap: Arc<Mutex<Tap>> }

impl<G: deepseek_recipe::stream::ChunkGenerator> deepseek_recipe::stream::ChunkGenerator for Tapped<G> where G::Chunk: Send {
    type Chunk = G::Chunk;
    async fn generate(&mut self, chunk: deepseek_recipe::stream::OutputChunk) -> Vec<Self::Chunk> {
        use deepseek_recipe::stream::OutputChunk;
        match &chunk {
            OutputChunk::Start { usage, .. } => self.tap.lock().unwrap().prompt = *usage,
            OutputChunk::Finish { stop_sequence, .. } => self.tap.lock().unwrap().stop_sequence = stop_sequence.clone(),
            _ => {}
        }
        self.inner.generate(chunk).await
    }
}

impl Submitter {
    /// Admit, prepare media, hand the job to the engine and wait for its first
    /// chunk, so admission and engine failures keep their HTTP status.
    /// `chat_accounting` records chat-protocol tokens and stop reasons on the
    /// handle; the gateway accounts its own turns from their events instead.
    pub(crate) async fn submit(&self, profile: &ModelProfile, built: Built, usage: Option<crate::usage::UsageHandle>,
        chat_accounting: bool) -> Result<Running, Rejection> {
        let Built { prefix_cache_source, receipt, prompt, literal_spans, constraint, max_tokens, ignore_eos, min_tokens, sampling, stop_token_ids, processor, mut validator, work, probe,
            streaming, include_usage, id, model, tap, finish_detail, .. } = built;
        if let Some(reason) = self.recorded_health.reason() {
            return Err(Rejection::terminal_unavailable(reason));
        }
        let queue_started = std::time::Instant::now();
        let permit = match self.admission.reserve(self.queue.clone()).await {
            Ok(permit) => permit,
            Err(admission::Rejected::Closed) => {
                return Err(self.recorded_health.reason().map_or_else(
                    || Rejection::new(StatusCode::SERVICE_UNAVAILABLE, "worker queue is closed"),
                    Rejection::terminal_unavailable,
                ));
            }
            Err(admission::Rejected::Full) => {
                if let Some(reason) = self.recorded_health.reason() {
                    return Err(Rejection::terminal_unavailable(reason));
                }
                return Err(Rejection::new(StatusCode::TOO_MANY_REQUESTS, "request queue is full").retry());
            }
            Err(admission::Rejected::Timeout) => {
                if let Some(reason) = self.recorded_health.reason() {
                    return Err(Rejection::terminal_unavailable(reason));
                }
                return Err(Rejection::new(StatusCode::TOO_MANY_REQUESTS, "request queue wait budget expired").retry());
            }
        };
        let permit_wait = queue_started.elapsed();
        if let Some(scope) = &usage { scope.queued(permit_wait.as_secs_f64() * 1000.); }
        let prepared = prepare_media(profile, &self.images, work, probe.as_ref()).await?;
        if let Some(reason) = self.recorded_health.reason() {
            return Err(Rejection::terminal_unavailable(reason));
        }
        let (prompt, literal_spans) = media::glimmer::expand_marker(prompt, literal_spans, &prepared.video_prompts,
            if profile.ling_video.is_some() { "<|video_pad|>" } else { "<|video|>" })
            .map_err(Rejection::bad)?;
        let (image_tokens, audio_tokens) = (prepared.image_tokens(), prepared.audio_tokens());
        // Unbounded on purpose: inference threads send without ever blocking, so a
        // client that stops reading cannot stall the shared scheduler. A request's
        // backlog is bounded by its own max_tokens.
        let (events, mut receive) = mpsc::unbounded_channel();
        if let Some(scope) = &usage { scope.finish_detail(finish_detail.clone()); }
        let job = NativeRequest {
            prefill_timing: receipt.map(|r| r.enqueue(permit_wait)),
            prefix_cache_source: prefix_cache_source.clone(),
            finish_detail: finish_detail.clone(),
            audio: prepared.audio,
            image_groups: prepared.image_groups,
            media: prepared.media,
            prompt,
            literal_spans,
            constraint,
            images: prepared.images,
            max_tokens,
            ignore_eos,
            min_tokens,
            sampling,
            stop_token_ids,
            events,
            probe,
            usage: usage.clone(),
        };
        permit.send(job);
        // Admission errors must retain their cause and HTTP status, including for
        // SSE, before a protocol processor can turn early EOF into a finish chunk.
        let first = match receive.recv().await {
            Some(Ok(chunk)) => chunk,
            Some(Err(failure)) => return Err(failure.rejection_with_health(&self.recorded_health)),
            None => {
                return Err(self.recorded_health.reason().map_or_else(
                    || Rejection::new(StatusCode::INTERNAL_SERVER_ERROR, "native worker ended without completion"),
                    Rejection::terminal_unavailable,
                ));
            }
        };
        let prompt_usage = match &first {
            InferenceChunk::Ready { prompt_usage, .. } => Some(*prompt_usage),
            _ => None,
        };
        // Never let a failed/disconnected backend be converted to a successful EOF.
        let failure = Arc::new(Mutex::new(None::<NativeFailure>));
        let input_failure = failure.clone();
        let input_health = self.recorded_health.clone();
        let input_usage = usage.clone().filter(|_| chat_accounting);
        let input = async_stream::stream! {
            account_chunk(&input_usage, &first);
            let mut finished = matches!(first, InferenceChunk::Finish { .. });
            yield first;
            while !finished {
                let Some(event) = receive.recv().await else { break; };
                match event {
                    Ok(chunk) => {
                        account_chunk(&input_usage, &chunk);
                        finished = matches!(chunk,InferenceChunk::Finish { .. });
                        yield chunk;
                        if finished { break; }
                    }
                    Err(message) => { if let Some(scope) = &input_usage { scope.engine_error("worker"); } *input_failure.lock().unwrap() = Some(message); break; }
                }
            }
            if !finished {
                if let Some(scope) = &input_usage { scope.engine_error("unexpected_eof"); }
                input_failure.lock().unwrap().get_or_insert_with(|| {
                    input_health
                        .reason()
                        .map(NativeFailure::Worker)
                        .unwrap_or_else(|| "native worker ended without completion".into())
                });
            }
        };
        let chunks = processor.process(input);
        let response_usage = usage.clone();
        let output_usage = usage.filter(|_| chat_accounting);
        let chunks = async_stream::stream! {
            futures::pin_mut!(chunks);
            while let Some(chunk) = chunks.next().await {
                match chunk {
                    Ok(chunk) => {
                        if let Some(scope) = &output_usage {
                            // Meter generated tokens and finish reason even if validation rejects the chunk.
                            account_output(scope, &chunk);
                        }
                        if validator.enabled() {
                            let ready = match validator.step(chunk) {
                                Ok(ready) => ready,
                                Err(e) => {
                                    if let Some(scope) = &output_usage { scope.engine_error("output_validation"); }
                                    yield Err(e); return;
                                }
                            };
                            for chunk in ready {
                                yield Ok(chunk);
                            }
                        } else {
                            yield Ok(chunk);
                        }
                    }
                    Err(e) => { if let Some(scope) = &output_usage { scope.engine_error("output_parser"); } yield Err(anyhow::anyhow!(e.to_string())); return; }
                }
            }
        };
        Ok(Running { prefix_cache_source, finish_detail, usage: response_usage, chunks: Box::pin(chunks), failure, recorded_health: self.recorded_health.clone(), image_tokens, audio_tokens, prompt_usage, tap, streaming, include_usage, id, model })
    }
}

/// Exact prompt tokens the engine will admit for `built`: the tokenized
/// prompt plus each image's expanded rows, as V4.1 native admission counts
/// them. Families whose media expand past the API
/// (encoder-prepared images and audio) refuse rather than undercount.
pub(crate) async fn count_prompt(state: &NativeState, built: Built, snapshot: std::path::PathBuf) -> Result<u32, Rejection> {
    count_built(&state.images, built, snapshot).await
}

/// The benchmark's exact chat count, served beside `/v1/chat/completions`
/// with the same API-key guard (`auth::key_exempt` leaves it guarded).
pub const BENCH_COUNT_PATH: &str = "/v1/bench/count_tokens";

/// Exact prompt tokens of a Chat Completions body, prepared as this route's
/// own `/v1/chat/completions` prepares it: the same `build` (profile, chat
/// template, literal spans, limits) and the serving snapshot's tokenizer the
/// scheduler encodes with. Independent of the gateway; enables no Messages
/// behavior. Without the serving tokenizer it refuses rather than estimate.
async fn bench_count(State(state): State<NativeState>, headers: axum::http::HeaderMap, Json(body): Json<Value>) -> Response {
    // A probe is single-use and overrides prompt ids: never claim it for a count.
    if headers.contains_key(probe::HEADER) {
        return Rejection::bad("exact chat count does not take a probe").into_response();
    }
    let Some(snapshot) = state.profile.tokenizer_snapshot.clone() else {
        return Rejection::bad("exact chat count needs the serving snapshot tokenizer; refusing an estimated count").into_response();
    };
    let built = match build(&state.profile, state.limits, &headers, body) {
        Ok(built) => built,
        Err(rejection) => return rejection.into_response(),
    };
    match count_built(&state.images, built, snapshot).await {
        Ok(tokens) => Json(json!({"input_tokens": tokens, "exact_token_count": true})).into_response(),
        Err(rejection) => rejection.into_response(),
    }
}

async fn count_built(decoder: &images::ImageDecoder, built: Built, snapshot: std::path::PathBuf) -> Result<u32, Rejection> {
    let Built { prompt, literal_spans, work, .. } = built;
    if !work.media.is_empty() || !work.audio.is_empty() {
        return Err(Rejection::bad("count_tokens with image or audio input is not supported for this model yet (its media rows are counted by the encoder)"));
    }
    let images = if work.images.is_empty() { Vec::new() } else {
        let slot = decoder.slots.clone().acquire_owned().await
            .map_err(|_| Rejection::unavailable("image preparation is closed"))?;
        let decoder = decoder.clone();
        match tokio::task::spawn_blocking(move || { let _slot = slot; decoder.decode(work.images) }).await {
            Ok(Ok(images)) => images,
            Ok(Err(e)) => return Err(Rejection::bad(format!("{e:#}"))),
            Err(e) => return Err(Rejection::new(StatusCode::INTERNAL_SERVER_ERROR, e)),
        }
    };
    let ids = tokio::task::spawn_blocking(move || cuteafd_loader_io::encode_tokenizer_prompt(&snapshot, &prompt, &literal_spans))
        .await.map_err(|e| Rejection::new(StatusCode::INTERNAL_SERVER_ERROR, e))?
        .map_err(|e| Rejection::new(StatusCode::INTERNAL_SERVER_ERROR, format!("token counting failed: {e:#}")))?;
    // Without images every id is text (as the scheduler, which expands only
    // supplied images); `V41_IMAGE_TOKEN_ID` is ordinary text in other vocabularies.
    if images.is_empty() {
        return u32::try_from(ids.len()).map_err(|_| Rejection::bad("prompt too long"));
    }
    // Each placeholder becomes the image's full span (`V41VisionPrompt::expand`).
    let placeholders = ids.iter().filter(|&&id| id == cuteafd_loader_io::V41_IMAGE_TOKEN_ID).count();
    if placeholders != images.len() { return Err(Rejection::bad("image placeholder count differs from supplied images")); }
    let count = ids.len() + images.iter().map(|image| image.grid().tokens() - 1).sum::<usize>();
    u32::try_from(count).map_err(|_| Rejection::bad("prompt too long"))
}

async fn chat(ChatReceipt(receipt): ChatReceipt, State(state): State<NativeState>, headers: axum::http::HeaderMap,
    usage: Option<crate::usage::UsageHandle>, Json(body): Json<Value>) -> Response {
    if let Some(usage) = &usage {
        usage.details(crate::usage::Details {
            model_requested: body["model"].as_str().map(str::to_owned),
            model_served: Some(state.profile.id.clone()),
            stream: body["stream"].as_bool().unwrap_or(false),
            n_items: body["messages"].as_array().map(|v| v.len() as u64),
            n_tools: body["tools"].as_array().map(|v| v.len() as u64),
            n_images: Some(count_parts(&body["messages"], "image_url")),
            n_audio: Some(count_parts(&body["messages"], "input_audio")),
            ..Default::default()
        });
        if let Some(key) = body["prompt_cache_key"].as_str().or_else(|| body["user"].as_str()) {
            usage.cache_session(key);
        }
    }
    let built = match build_with_receipt(&state.profile, state.limits, &headers, body, None, false, receipt) {
        Ok(built) => built,
        Err(rejection) => return rejection.into_response(),
    };
    let running = match state.submitter().submit(&state.profile, built, usage, true).await {
        Ok(running) => running,
        Err(rejection) => return rejection.into_response(),
    };
    respond(running).await
}

/// Render an accepted request as Chat Completions SSE or JSON.
async fn respond(running: Running) -> Response {
    let Running { chunks, failure, recorded_health, image_tokens, audio_tokens, prefix_cache_source, finish_detail, usage: request_usage, streaming, include_usage, id, model, .. } = running;
    if streaming {
        let stream = async_stream::stream! {
            let mut chunks = chunks;
            let mut usage_chunk = None;
            loop {
                // A comment line keeps proxies and clients from timing out while
                // nothing is emitted: a long prefill, or a tool call the parser
                // holds back until it is complete.
                let chunk = match tokio::time::timeout(SSE_KEEPALIVE, chunks.next()).await {
                    Ok(Some(chunk)) => chunk,
                    Ok(None) => break,
                    Err(_) => { yield Ok::<String, std::convert::Infallible>(": keepalive\n\n".to_owned()); continue; }
                };
                let failed = failure.lock().unwrap().clone();
                if let Some(message) = failed {
                    yield Ok(message.sse_error()); return;
                }
                match chunk {
                    Ok(chunk) => {
                        let mut value = serde_json::to_value(&chunk).unwrap();
                        add_media_usage(&mut value, image_tokens, audio_tokens);
                        add_prefix_source(&mut value, &prefix_cache_source);
                        add_finish_detail(&mut value, &finish_detail);
                        if include_usage {
                            let taken = value.get_mut("usage").map(Value::take);
                            if let Some(usage) = taken.filter(Value::is_object) {
                                // Spec-shaped clients discard usage on chunks with choices.
                                usage_chunk = Some(json!({
                                    "id": value["id"], "object": value["object"],
                                    "created": value["created"], "model": value["model"],
                                    "system_fingerprint": value["system_fingerprint"],
                                    "choices": [], "usage": usage,
                                }));
                            }
                        }
                        yield Ok(format!("data: {}\n\n", serde_json::to_string(&value).unwrap()));
                    },
                    Err(e) => { yield Ok(sse_error(e)); return; }
                }
            }
            let failed = failure.lock().unwrap().clone();
            if let Some(message) = failed { yield Ok(message.sse_error()); return; }
            if let Some(mut usage) = usage_chunk {
                if final_speculation_ready(request_usage.as_ref()).await {
                    add_speculation_usage(&mut usage, request_usage.as_ref());
                }
                add_finish_detail(&mut usage, &finish_detail);
                yield Ok(format!("data: {}\n\n", serde_json::to_string(&usage).unwrap()));
            }
            yield Ok("data: [DONE]\n\n".to_owned());
        };
        return (
            [
                ("content-type", "text/event-stream"),
                ("cache-control", "no-cache"),
            ],
            Body::from_stream(stream),
        )
            .into_response();
    }
    type ChatResponse = <ChatCompletionRequest as ProtocolRequest>::Response;
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let mut response = ChatResponse::new(id, model, created, 0, 0);
    let mut chunks = chunks;
    while let Some(chunk) = chunks.next().await {
        match chunk {
            Ok(chunk) => response.append(chunk),
            Err(e) => {
                let message = failure.lock().unwrap().clone().unwrap_or_else(|| NativeFailure::Worker(e.to_string()));
                return message.rejection_with_health(&recorded_health).into_response();
            }
        }
    }
    if let Some(message) = failure.lock().unwrap().clone() {
        return message.rejection_with_health(&recorded_health).into_response();
    }
    let speculation_ready = final_speculation_ready(request_usage.as_ref()).await;
    let mut value = serde_json::to_value(response).expect("chat response serializes");
    add_media_usage(&mut value, image_tokens, audio_tokens);
    add_prefix_source(&mut value, &prefix_cache_source);
    add_finish_detail(&mut value, &finish_detail);
    if speculation_ready { add_speculation_usage(&mut value, request_usage.as_ref()); }
    Json(value).into_response()
}

async fn final_speculation_ready(usage: Option<&crate::usage::UsageHandle>) -> bool {
    if let Some(scope) = usage {
        if let Err(error) = scope.wait_retired().await {
            tracing::warn!(request_id=scope.rid(), %error, "omitting incomplete speculation usage");
            return false;
        }
    }
    true
}

fn add_speculation_usage(response: &mut Value, usage: Option<&crate::usage::UsageHandle>) {
    if let Some(counters) = usage.and_then(crate::usage::UsageHandle::speculation) {
        if let Some(usage) = response.get_mut("usage").and_then(Value::as_object_mut) {
            usage.insert("speculation".into(), counters);
        }
    }
}

fn count_parts(items: &Value, kind: &str) -> u64 {
    items.as_array().into_iter().flatten().filter_map(|v| v["content"].as_array())
        .flatten().filter(|p| p["type"] == kind).count() as u64
}
fn account_chunk(usage: &Option<crate::usage::UsageHandle>, chunk: &InferenceChunk) {
    let Some(usage) = usage else { return };
    match chunk {
        InferenceChunk::Ready { prompt_usage, .. } => usage.prompt_tokens(
            prompt_usage.prompt_tokens as u64, prompt_usage.prompt_cache_hit_tokens as u64),
        _ => (),
    }
}
fn account_output(scope: &crate::usage::UsageHandle, chunk: &ChatChunk) {
    use deepseek_recipe::openai::chat_completion::response::ChatCompletionFinishReason as Finish;
    if let Some(Some(u)) = &chunk.usage {
        scope.tokens(u.prompt_tokens as u64, u.prompt_tokens_details.cached_tokens as u64,
            u.completion_tokens as u64,
            u.completion_tokens_details.as_ref().map_or(0, |d| d.reasoning_tokens as u64));
    }
    if let Some(reason) = chunk.choices.first().and_then(|c| c.finish_reason) {
        scope.stop(match reason { Finish::Stop => "stop", Finish::Length => "length",
            Finish::ContentFilter => "content_filter", Finish::ToolCalls => "tool_calls",
            Finish::InsufficientSystemResource => "insufficient_system_resource", Finish::Aborted => "cancelled" });
    }
}

fn add_prefix_source(response: &mut Value, source: &PrefixCacheSource) {
    if let Some(usage) = response.get_mut("usage").and_then(Value::as_object_mut) {
        usage.insert("prefix_cache_source".into(), json!(source.name()));
    }
}

#[cfg(test)]
#[test]
fn prefix_source_is_request_local_and_additive_in_usage() {
    let source = PrefixCacheSource::default();
    let other = PrefixCacheSource::default();
    for (cached, host, expected) in [(0, false, "miss"), (9, false, "device"), (9, true, "host")] {
        source.clone().set(cached, host);
        let mut value = json!({"usage": {"prompt_tokens": 12}, "choices": []});
        add_prefix_source(&mut value, &source);
        assert_eq!(value["usage"]["prefix_cache_source"], expected);
        assert_eq!(value["usage"]["prompt_tokens"], 12);
        assert_eq!(other.name(), "miss");
        let mut delta = json!({"choices": []});
        add_prefix_source(&mut delta, &source);
        assert!(delta.get("usage").is_none(), "stream deltas must not gain usage");
    }
}

/// Add `usage.finish_detail` only when the engine set one, so a normal finish
/// keeps every existing golden byte-identical.
fn add_finish_detail(response: &mut Value, detail: &FinishDetail) {
    let Some(name) = detail.name() else { return };
    if let Some(usage) = response.get_mut("usage").and_then(Value::as_object_mut) {
        usage.insert("finish_detail".into(), json!(name));
    }
}

#[cfg(test)]
#[test]
fn finish_detail_is_additive_in_usage_and_absent_by_default() {
    let detail = FinishDetail::default();
    let other = FinishDetail::default();
    // Unset: no key at all, so every existing golden stays byte-identical.
    let mut value = json!({"usage": {"prompt_tokens": 12}, "choices": []});
    add_finish_detail(&mut value, &detail);
    assert!(value["usage"].get("finish_detail").is_none());
    assert_eq!(value["usage"]["prompt_tokens"], 12);
    // Set: additive, and request-local.
    detail.set_repetition();
    add_finish_detail(&mut value, &detail);
    assert_eq!(value["usage"]["finish_detail"], "repetition");
    assert_eq!(value["usage"]["prompt_tokens"], 12);
    assert_eq!(detail.name(), Some("repetition"));
    assert_eq!(other.name(), None);
    // A stream delta without usage never gains one.
    let mut delta = json!({"choices": []});
    add_finish_detail(&mut delta, &detail);
    assert!(delta.get("usage").is_none(), "stream deltas must not gain usage");
}

fn add_media_usage(response: &mut Value, image_tokens: usize, audio_tokens: usize) {
    if image_tokens == 0 && audio_tokens == 0 { return; }
    if let Some(usage) = response.get_mut("usage").and_then(Value::as_object_mut) {
        let details = usage.entry("prompt_tokens_details").or_insert_with(|| json!({}));
        if let Some(details) = details.as_object_mut() {
            // Keep image-only responses unchanged; add only present modalities.
            if image_tokens > 0 { details.insert("image_tokens".into(), json!(image_tokens)); }
            if audio_tokens > 0 { details.insert("audio_tokens".into(), json!(audio_tokens)); }
        }
    }
}

/// V4.1 reasoning-effort budgets from the checkpoint's own encoder
/// (`encoding/encoding.py`: low 25, high 50, xhigh 75, max 100, default high).
/// The recipe crate renders 50/75/75/100 with 75 by default.
fn v41_effort_budget(effort: Option<ReasoningEffort>) -> u8 {
    match effort {
        Some(ReasoningEffort::Low) => 25,
        None | Some(ReasoningEffort::High) => 50,
        Some(ReasoningEffort::Xhigh) => 75,
        Some(ReasoningEffort::Max) => 100,
    }
}

/// Removes an integer `reasoning_effort` (top level or `chat_template_kwargs`)
/// for V4.1 and returns it; a named level stays for the adapter.
fn v41_numeric_effort(body: &mut Value, encoding: &ModelEncoding) -> Result<Option<u8>, String> {
    if !matches!(encoding, ModelEncoding::DeepseekV41) {
        return Ok(None);
    }
    let mut budget = None;
    let top = body.get("reasoning_effort").cloned();
    let kwargs = body.get("chat_template_kwargs").and_then(|v| v.get("reasoning_effort")).cloned();
    for (value, nested) in [(top, false), (kwargs, true)] {
        let Some(Value::Number(number)) = value else { continue };
        let Some(number) = number.as_u64().filter(|n| (1..=100).contains(n)) else {
            return Err("reasoning_effort must be low, high, xhigh, max, none or an integer 1-100".into());
        };
        budget.get_or_insert(number as u8);
        if nested {
            if let Some(kwargs) = body.get_mut("chat_template_kwargs").and_then(Value::as_object_mut) {
                kwargs.remove("reasoning_effort");
            }
        } else if let Some(object) = body.as_object_mut() {
            object.remove("reasoning_effort");
            // A numeric budget asks for thinking, like a named level does.
            if object.get("thinking").map_or(true, Value::is_null) {
                object.insert("thinking".into(), json!({"type": "enabled"}));
            }
        }
    }
    Ok(budget)
}

/// Rewrites the budget in the rendered `Reasoning Effort: N (range 1-100` prefix.
pub(crate) fn v41_set_effort_budget(prompt: String, budget: u8) -> String {
    const PREFIX: &str = "Reasoning Effort: ";
    let Some(start) = prompt.find(PREFIX).map(|i| i + PREFIX.len()) else { return prompt };
    let digits = prompt[start..].bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 || !prompt[start + digits..].starts_with(" (range 1-100") {
        return prompt;
    }
    format!("{}{budget}{}", &prompt[..start], &prompt[start + digits..])
}

#[cfg(test)]
mod cancel_storm_tests;
#[cfg(test)]
mod tests {
    use super::*;
    use tower::ServiceExt;
    fn request(stream: bool) -> axum::http::Request<Body> {
        axum::http::Request::post("/v1/chat/completions").header("content-type","application/json").body(Body::from(json!({"model":MODEL,"messages":[{"role":"user","content":"What is 2 + 2? Answer with just the number."}],"thinking":{"type":"disabled"},"temperature":0,"max_tokens":16,"stream":stream}).to_string())).unwrap()
    }
    #[tokio::test]
    async fn stats_collect_diagnostics_lazily_off_the_request_thread() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CALLS: AtomicU64 = AtomicU64::new(0);
        static CURRENT: AtomicU64 = AtomicU64::new(5);
        thread_local! { static REQUEST_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
        fn diagnostics(value: &mut Value) {
            REQUEST_THREAD.with(|here| assert!(!here.get(), "diagnostics ran on HTTP reactor"));
            CALLS.fetch_add(1, Ordering::SeqCst);
            value["graph_cache"] = json!([{"charged": CURRENT.load(Ordering::SeqCst)}]);
            value["graph_captures"] = json!(CURRENT.load(Ordering::SeqCst));
            value["memory_reconciliation"] = json!({"first_request": null});
        }
        REQUEST_THREAD.with(|here| here.set(true));
        let (tx, _rx) = mpsc::channel(4);
        let published = Arc::new(Mutex::new(json!({"requests": 2, "verify": {"output_tokens": 17}})));
        let mut profile = ModelProfile::default();
        profile.stats_diagnostics = Some(diagnostics);
        let app = router_for_model(tx, NativeLimits::default(), published.clone(),
            std::time::Duration::from_secs(25), ConsoleHub::disabled(), profile);
        assert_eq!(CALLS.load(Ordering::SeqCst), 0);
        let mut keys = None;
        for current in [5, 9] {
            CURRENT.store(current, Ordering::SeqCst);
            let response = app.clone().oneshot(axum::http::Request::get("/v1/stats")
                .body(Body::empty()).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let value: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(value["graph_cache"][0]["charged"], current);
            assert_eq!(value["graph_captures"], current);
            assert_eq!(value["requests"], 2);
            assert_eq!(value["verify"]["output_tokens"], 17);
            let current_keys = value.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
            if let Some(keys) = &keys { assert_eq!(keys, &current_keys); }
            keys = Some(current_keys);
        }
        assert_eq!(CALLS.load(Ordering::SeqCst), 2);
        assert!(published.lock().unwrap().get("graph_cache").is_none());
        REQUEST_THREAD.with(|here| here.set(false));
    }

    #[tokio::test]
    async fn stats_read_live_tables_before_first_publish_and_after_idle_batch() {
        use cuteafd_loader_io::{MappedTable, RowFormat, TablePart};
        let file = tempfile::NamedTempFile::new().unwrap();
        file.as_file().set_len(4096).unwrap();
        // SAFETY: the test owns the file and keeps its length fixed while mapped.
        let table = unsafe { MappedTable::open(&[TablePart { path: file.path().into(),
            offset: 0, rows: 4 }], RowFormat::of(cuteafd_core::DType::U8, 16).unwrap()).unwrap() };
        let name = format!("stats-live-{}", file.path().display());
        table.name_stats(name.clone());
        for profile in [ModelProfile::default(),
            ModelProfile::new("test-qwen", ModelEncoding::Qwen(Arc::new(qwen4::fixtures::encoding())))] {
            let (tx, _rx) = mpsc::channel(4);
            let cached = Arc::new(Mutex::new(Value::Null));
            let app = router_for_model(tx, NativeLimits::default(), cached.clone(),
                std::time::Duration::from_secs(25), ConsoleHub::disabled(), profile);
            for expected in [table.stats().snapshot().gathers, table.stats().snapshot().gathers + 1] {
                let response = app.clone().oneshot(axum::http::Request::get("/v1/stats")
                    .body(Body::empty()).unwrap()).await.unwrap();
                let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
                let value: Value = serde_json::from_slice(&body).unwrap();
                let entry = value["mapped_tables"].as_array().unwrap().iter()
                    .find(|entry| entry["name"] == name).unwrap();
                assert!(matches!(entry["backend"].as_str(), Some("mincore-routed" | "mmap-fallback")));
                assert_eq!(entry["cumulative"]["gathers"], expected);
                assert_eq!(value["http_queue_len"], 0);
                assert!(value.get("host_heap").is_some());
                if cached.lock().unwrap().is_null() {
                    assert_eq!(entry["cumulative"]["rows"], expected * 2);
                } else {
                    assert_eq!(value["family_marker"], "unchanged");
                    assert_eq!(entry["interval"]["gathers"], 77);
                    assert_eq!(entry["host_wide_device_reads"][0]["bytes"], 123);
                }
                // No scheduler publication is necessary after recording a batch.
                table.stats().record_gather(2, 32, std::time::Duration::from_micros(3), [0; 3]);
                *cached.lock().unwrap() = json!({"family_marker":"unchanged",
                    "mapped_tables":[{"name":name,"backend":"stale","cumulative":{"gathers":0},
                        "interval":{"gathers":77},"host_wide_device_reads":[{"device":"test","bytes":123}]}]});
            }
        }
    }

    #[tokio::test]
    async fn stats_without_tables_preserve_published_family_fields() {
        let heap = json!({"allocator":"glibc", "scope":"all_arenas", "live_bytes":1234});
        publish_host_heap(heap.clone());
        let published = json!({"family":"qwen4", "active":0, "nested":{"tokens":12}});
        let (queue, _receive) = mpsc::channel(4);
        let state = NativeState { queue, limits: NativeLimits::default(),
            images: images::ImageDecoder::new(4), stats: Arc::new(Mutex::new(published.clone())),
            tables: cuteafd_loader_io::MappedTableStatsReader::default(),
            admission: admission::Admission::new(4, std::time::Duration::from_secs(25)),
            recorded_health: Default::default(),
            profile: Arc::new(ModelProfile::default()) };
        let Json(value) = stats_route(State(state)).await;
        for (key, expected) in published.as_object().unwrap() { assert_eq!(&value[key], expected); }
        assert_eq!(value["http_queue_len"], 0);
        assert!(value.get("mapped_tables").is_none());
        assert_eq!(value["host_heap"], heap);
    }

    #[tokio::test]
    async fn audio_request_prepares_pcm_without_payload_in_prompt_and_fails_closed() {
        use base64::Engine;
        let snapshot = std::path::Path::new("/mnt/sparknest/hf-home/hub/models--XiaomiMiMo--MiMo-V2.6-Flash-MOPD/snapshots/2479e2d0029eca9a34cc7e7f55a121925f81908e");
        if !snapshot.exists() { return; }
        let mut wav = Vec::new();
        wav.extend(b"RIFF"); wav.extend(48036u32.to_le_bytes()); wav.extend(b"WAVEfmt ");
        wav.extend(16u32.to_le_bytes()); wav.extend(1u16.to_le_bytes()); wav.extend(1u16.to_le_bytes());
        wav.extend(24000u32.to_le_bytes()); wav.extend(48000u32.to_le_bytes());
        wav.extend(2u16.to_le_bytes()); wav.extend(16u16.to_le_bytes()); wav.extend(b"data");
        wav.extend(48000u32.to_le_bytes()); wav.resize(48044, 0);
        let data = base64::engine::general_purpose::STANDARD.encode(wav);
        let encoding = Arc::new(qwen4::QwenEncoding::from_snapshot(snapshot).unwrap());
        for streaming in [false, true] {
            let health = Arc::new(std::sync::atomic::AtomicBool::new(true));
            let profile = ModelProfile::new("mimo-audio-test", ModelEncoding::Qwen(encoding.clone()))
                .with_loaded_audio(Arc::new(media::audio::AudioPreparer::new(
                    cuteafd_loader_io::media::EncoderId([1;32]), Arc::new(tokio::sync::Semaphore::new(1)))), health.clone());
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(25), ConsoleHub::disabled(), profile);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                assert_eq!(job.audio.len(), 1); assert_eq!(job.audio[0].pcm.len(), 24000);
                assert_eq!(job.audio[0].geometry.tokens, 7);
                assert!(job.media.is_empty());
                assert_eq!(job.prompt, "<|im_start|>user\nbefore<|mimo_audio_start|><|audio_pad|><|mimo_audio_end|>after<|im_end|><|im_start|>assistant\n<think></think>");
                for event in [InferenceChunk::Ready {system_fingerprint:None,
                    prompt_usage:PromptUsage {prompt_tokens:20,prompt_cache_hit_tokens:0}},
                    InferenceChunk::Finish {finish_reason:InferenceFinishReason::Stop}] {
                    job.events.send(Ok(event)).unwrap();
                }
                rx
            });
            let mut body = json!({"model":"mimo-audio-test","enable_thinking":false,"max_tokens":8,
                "stream":streaming,"messages":[{"role":"user","content":[
                    {"type":"text","text":"before"},{"type":"input_audio","input_audio":{"data":data,"format":"wav"}},
                    {"type":"text","text":"after"}]}]});
            if streaming { body["stream_options"] = json!({"include_usage":true}); }
            let request = || axum::http::Request::post("/v1/chat/completions").header("content-type","application/json")
                .body(Body::from(body.to_string())).unwrap();
            let response = app.clone().oneshot(request()).await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
            let usage: Value = if streaming {
                std::str::from_utf8(&bytes).unwrap().split("data: ")
                    .filter_map(|s| s.trim_end().parse::<Value>().ok()).find(|v| v["choices"] == json!([])).unwrap()
            } else { serde_json::from_slice(&bytes).unwrap() };
            assert_eq!(usage["usage"]["prompt_tokens_details"]["audio_tokens"], 7);
            assert!(usage["usage"]["prompt_tokens_details"]["image_tokens"].is_null());
            let mut rx = worker.await.unwrap();
            health.store(false, Ordering::Release);
            assert_eq!(app.clone().oneshot(request()).await.unwrap().status(), StatusCode::SERVICE_UNAVAILABLE);
            assert!(rx.try_recv().is_err());
            assert_eq!(app.oneshot(axum::http::Request::get("/health").body(Body::empty()).unwrap()).await.unwrap().status(),
                StatusCode::SERVICE_UNAVAILABLE);
        }
    }
    #[tokio::test]
    async fn chat_logprobs_rejected_before_submission() {
        let profile = ModelProfile::new("step5-test", ModelEncoding::Step5(Arc::new(step5::fixtures::encoding())));
        let request = json!({"model": "step5-test", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8});
        let build_request = |options: Value| {
            let mut body = request.clone();
            body.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
            build(&profile, NativeLimits::default(), &Default::default(), body)
        };
        for options in [
            json!({}), json!({"logprobs": null, "top_logprobs": null}),
            json!({"logprobs": false, "top_logprobs": 0}),
        ] {
            build_request(options).unwrap();
        }
        for (options, param) in [
            (json!({"logprobs": true}), "logprobs"),
            (json!({"logprobs": true, "top_logprobs": 5, "stream": true}), "logprobs"),
            (json!({"top_logprobs": 1}), "top_logprobs"),
            (json!({"logprobs": false, "top_logprobs": 2}), "top_logprobs"),
        ] {
            let response = build_request(options).err().expect("unsupported option accepted").into_response();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let bytes = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["error"]["type"], "invalid_request_error");
            assert_eq!(body["error"]["param"], param);
            assert!(body["error"]["message"].as_str().unwrap().contains(param));
        }
    }

    #[tokio::test]
    async fn step5_thinking_off_closes_think_and_supports_json_and_tools() {
        for extra in [
            json!({"thinking": {"type": "disabled"}}),
            json!({"thinking": "disabled"}),
            json!({"enable_thinking": false}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"chat_template_kwargs": {"thinking": false}}),
            json!({"reasoning_effort": "none"}),
        ] {
            for streaming in [false, true] {
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    assert!(job.prompt.ends_with("<|im_start|>assistant\n<think></think>"), "{}", job.prompt);
                    assert!(!job.prompt.contains("Reasoning:"), "{}", job.prompt);
                    let grammar: Value = serde_json::from_str(&job.constraint.expect("JSON constraint").0).unwrap();
                    assert_eq!(grammar["format"]["type"], "ds41_json_schema", "{grammar}");
                    for event in [
                        InferenceChunk::Ready { system_fingerprint: None,
                            prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                        InferenceChunk::Text { content: "{\"ok\":true}".into(), content_tokens: 4 },
                        InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                    ] { job.events.send(Ok(event)).unwrap(); }
                });
                let profile = ModelProfile::new("step5-test", ModelEncoding::Step5(Arc::new(step5::fixtures::encoding())));
                assert!(profile.encoding.supports_thinking_off());
                let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
                let mut body = json!({
                    "model": "step5-test",
                    "messages": [{"role": "user", "content": "Return JSON."}],
                    "response_format": {"type": "json_schema", "json_schema": {
                        "name": "ok", "strict": true,
                        "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}},
                            "required": ["ok"], "additionalProperties": false}}},
                    "max_tokens": 16,
                    "stream": streaming,
                });
                body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
                let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
                assert_eq!(status, StatusCode::OK, "{extra}: {}", String::from_utf8_lossy(&bytes));
                if streaming {
                    let text = std::str::from_utf8(&bytes).unwrap();
                    assert!(!text.contains("\"reasoning_content\":\""), "{extra}: {text}");
                    assert!(text.contains("ok") && text.ends_with("data: [DONE]\n\n"), "{extra}: {text}");
                } else {
                    let result: Value = serde_json::from_slice(&bytes).unwrap();
                    assert!(result["choices"][0]["message"]["reasoning_content"].as_str().is_none_or(str::is_empty));
                    assert_eq!(result["choices"][0]["message"]["content"], "{\"ok\":true}");
                }
                worker.await.unwrap();
            }
        }
        // Tools with thinking off parse directly without expecting </think>.
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let worker = tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            assert!(job.prompt.ends_with("<|im_start|>assistant\n<think></think>"));
            let grammar: Value = serde_json::from_str(&job.constraint.expect("required tool constraint").0).unwrap();
            assert!(!grammar.to_string().contains("</think>"), "{grammar}");
            for event in [
                InferenceChunk::Ready { system_fingerprint: None,
                    prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                InferenceChunk::Text {
                    content: "<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>".into(),
                    content_tokens: 8,
                },
                InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
            ] { job.events.send(Ok(event)).unwrap(); }
        });
        let profile = ModelProfile::new("step5-test", ModelEncoding::Step5(Arc::new(step5::fixtures::encoding())));
        let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
            std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
        let body = json!({
            "model": "step5-test",
            "messages": [{"role": "user", "content": "Weather?"}],
            "thinking": {"type": "disabled"},
            "tool_choice": "required",
            "tools": [{"type": "function", "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
            }}],
            "max_tokens": 32,
        });
        let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
            .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let result: Value = serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap();
        assert_eq!(result["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(result["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "lookup");
        worker.await.unwrap();
    }

    #[tokio::test]
    async fn step5_two_turn_thinking_off_keeps_turn_one_as_exact_prefix() {
        let send = |body: Value| async move {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                let prompt = job.prompt.clone();
                for event in [
                    InferenceChunk::Ready { system_fingerprint: None,
                        prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                    InferenceChunk::Text { content: "A1".into(), content_tokens: 1 },
                    InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                ] { job.events.send(Ok(event)).unwrap(); }
                prompt
            });
            let profile = ModelProfile::new("step5-test", ModelEncoding::Step5(Arc::new(step5::fixtures::encoding())));
            let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
            let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let result: Value = serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap();
            (worker.await.unwrap(), result["choices"][0]["message"]["content"].as_str().unwrap().to_owned())
        };
        let (turn1, answer1) = send(json!({
            "model": "step5-test",
            "messages": [{"role": "user", "content": "Q1"}],
            "thinking": {"type": "disabled"},
            "max_tokens": 16,
        })).await;
        assert_eq!(answer1, "A1");
        let (turn2, _) = send(json!({
            "model": "step5-test",
            "messages": [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": answer1},
                {"role": "user", "content": "Q2"},
            ],
            "thinking": {"type": "disabled"},
            "max_tokens": 16,
        })).await;
        assert!(turn1.ends_with("<|im_start|>assistant\n<think></think>"), "{turn1}");
        assert!(turn2.starts_with(&format!("{turn1}A1<|im_end|>\n<|im_start|>user\nQ2")),
            "turn1:\n{turn1}\nturn2:\n{turn2}");
        assert!(turn2.ends_with("<|im_start|>assistant\n<think></think>"), "{turn2}");
    }

    #[tokio::test]
    async fn step5_dispatch_uses_own_prompt_stops_and_reasoning_parser() {
        for streaming in [false, true] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                assert!(job.prompt.starts_with(step5::BOS));
                assert!(job.prompt.ends_with("<|im_start|>assistant\n<think>"));
                assert!(job.stop_token_ids.contains(&128_007));
                assert!(job.stop_token_ids.contains(&128_008));
                assert!(!job.stop_token_ids.contains(&248_046));
                for event in [
                    InferenceChunk::Ready { system_fingerprint: None,
                        prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                    InferenceChunk::Text { content: "Plan</think>Answer".into(), content_tokens: 4 },
                    InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                ] { job.events.send(Ok(event)).unwrap(); }
            });
            let profile = ModelProfile::new("step5-test", ModelEncoding::Step5(Arc::new(step5::fixtures::encoding())));
            assert_eq!(engine::system_placement(&profile), engine::SystemPlacement::Anywhere);
            assert!(!profile.capabilities.vision && !profile.capabilities.audio);
            let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
            let body = json!({"model": "step5-test", "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 8, "stream": streaming});
            let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
            if streaming {
                let text = std::str::from_utf8(&bytes).unwrap();
                assert!(text.contains("reasoning_content") && text.contains("Plan") && text.contains("Answer"));
                assert!(text.ends_with("data: [DONE]\n\n"));
            } else {
                let result: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(result["choices"][0]["message"]["reasoning_content"], "Plan");
                assert_eq!(result["choices"][0]["message"]["content"], "Answer");
            }
            worker.await.unwrap();
        }
    }

    #[tokio::test]
    async fn muse_thinking_off_renders_and_streams_visible_content() {
        for thinking in [json!("disabled"), json!({"type":"disabled"})] {
            for streaming in [false, true] {
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    assert!(job.prompt.ends_with("<|start|>assistant to=user<|message|>"));
                    for event in [
                        InferenceChunk::Ready { system_fingerprint: None,
                            prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                        InferenceChunk::Text { content: "Direct ".into(), content_tokens: 1 },
                        InferenceChunk::Text { content: "answer".into(), content_tokens: 1 },
                        InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                    ] { job.events.send(Ok(event)).unwrap(); }
                });
                let profile = ModelProfile::new("muse-test", ModelEncoding::Muse(Arc::new(muse::fixtures::encoding())));
                assert!(profile.encoding.supports_thinking_off());
                let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
                let mut body = json!({"model":"muse-test", "messages":[{"role":"user","content":"Hi"}],
                    "thinking":thinking, "max_tokens":8, "stream":streaming});
                if streaming { body["stream_options"] = json!({"include_usage":true}); }
                let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
                let values: Vec<Value> = if streaming {
                    std::str::from_utf8(&bytes).unwrap().lines().filter_map(|line| line.strip_prefix("data: "))
                        .filter(|line| *line != "[DONE]").map(|line| serde_json::from_str(line).unwrap()).collect()
                } else { vec![serde_json::from_slice(&bytes).unwrap()] };
                let content: String = values.iter().filter_map(|v| {
                    let message = if streaming { &v["choices"][0]["delta"] } else { &v["choices"][0]["message"] };
                    assert!(message["reasoning_content"].as_str().is_none_or(str::is_empty));
                    message["content"].as_str()
                }).collect();
                assert_eq!(content, "Direct answer");
                let usage = values.iter().find_map(|v| v.get("usage").filter(|v| !v.is_null())).unwrap();
                assert_eq!(usage["completion_tokens"], 2);
                assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap_or(0), 0);
                worker.await.unwrap();
            }
        }
    }

    #[tokio::test]
    async fn muse_thinking_off_refuses_tools_before_admission() {
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let profile = ModelProfile::new("muse-test", ModelEncoding::Muse(Arc::new(muse::fixtures::encoding())));
        let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
            std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
        let body = json!({"model":"muse-test", "messages":[{"role":"user","content":"Weather?"}],
            "thinking":{"type":"disabled"}, "tools":[{"type":"function","function":{"name":"weather",
                "parameters":{"type":"object","properties":{}}}}]});
        let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
            .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        assert!(std::str::from_utf8(&bytes).unwrap().contains("cannot be combined with tools"));
        assert!(rx.try_recv().is_err());
    }

    /// Muse renders its own prompt, stops at its EOS ids and routes the
    /// recipient-addressed messages: reasoning, content and a released call.
    #[tokio::test]
    async fn muse_dispatch_routes_recipients_and_tool_calls() {
        for streaming in [false, true] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                assert!(job.prompt.starts_with("<|begin_of_text|><|start|>system<|message|>"));
                assert!(job.prompt.ends_with("<|start|>assistant") && job.prompt.contains("Reasoning strength: 32."));
                assert_eq!(job.stop_token_ids, vec![200_001, 200_008]);
                assert!(job.constraint.is_none());
                let text = " to=self<|message|>Plan<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>\
                    <|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                    <atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
                for event in [
                    InferenceChunk::Ready { system_fingerprint: None,
                        prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                    InferenceChunk::Text { content: text.into(), content_tokens: 30 },
                    InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                ] { job.events.send(Ok(event)).unwrap(); }
            });
            let profile = ModelProfile::new("muse-test", ModelEncoding::Muse(Arc::new(muse::fixtures::encoding())));
            assert_eq!(engine::system_placement(&profile), engine::SystemPlacement::Anywhere);
            let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
            let body = json!({"model": "muse-test", "messages": [{"role": "user", "content": "Weather?"}],
                "reasoning_effort": "medium", "max_tokens": 64, "stream": streaming,
                "tools": [{"type": "function", "function": {"name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]});
            let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
            if streaming {
                let text = std::str::from_utf8(&bytes).unwrap();
                assert!(text.contains("reasoning_content") && text.contains("Checking.") && text.contains("get_weather"));
                assert!(text.contains("\"finish_reason\":\"tool_calls\""));
            } else {
                let result: Value = serde_json::from_slice(&bytes).unwrap();
                let message = &result["choices"][0]["message"];
                assert_eq!((message["reasoning_content"].as_str(), message["content"].as_str()), (Some("Plan"), Some("Checking.")));
                assert_eq!(message["tool_calls"][0]["function"]["name"], "get_weather");
                assert_eq!(serde_json::from_str::<Value>(message["tool_calls"][0]["function"]["arguments"].as_str().unwrap())
                    .unwrap(), json!({"city": "Oslo"}));
                assert_eq!(result["choices"][0]["finish_reason"], "tool_calls");
            }
            worker.await.unwrap();
        }
    }

    /// Constrained Muse requests carry the native recipient-turn grammar:
    /// strict or required tools (atem `muse_tool_schema` tags), assistance and
    /// structured response formats; unconstrained ones carry none. Thinking off
    /// starts directly in the constrained answer body.
    #[tokio::test]
    async fn muse_constrained_requests_carry_the_native_turn_grammar() {
        let weather = json!({"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}});
        let mut strict = weather.clone();
        strict["function"]["strict"] = json!(true);
        let send = |extra: Value| async move {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let profile = ModelProfile::new("muse-test", ModelEncoding::Muse(Arc::new(muse::fixtures::encoding())));
            let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
            let mut body = json!({"model": "muse-test", "messages": [{"role": "user", "content": "Reply in JSON"}],
                "max_tokens": 8});
            for (key, value) in extra.as_object().unwrap() { body[key] = value.clone(); }
            let task = tokio::spawn(app.oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()));
            let job = tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv()).await.ok().flatten();
            let response = if job.is_none() { task.await.ok().and_then(Result::ok) } else { task.abort(); None };
            let status = response.map(|response| response.status());
            (job.map(|job| job.constraint.map(|c| c.0)), status)
        };
        for extra in [json!({"tools": [weather.clone()], "tool_choice": "required"}), json!({"tools": [strict.clone()]}),
            json!({"tools": [weather.clone()], "tool_decoding_assistance": true}),
            json!({"response_format": {"type": "json_object"}})] {
            let (job, status) = send(extra.clone()).await;
            let grammar = job.flatten().unwrap_or_else(|| panic!("{extra}: no native constraint (status {status:?})"));
            assert!(grammar.contains(" to=self<|message|>") && grammar.contains("<|eom|><|start|>assistant"), "{extra}");
            if extra.get("tools").is_some() {
                assert!(grammar.contains("muse_tool_schema") && grammar.contains(" to=get_weather<|message|>"), "{extra}");
            }
        }
        let (job, _) = send(json!({"tools": [weather]})).await;
        assert_eq!(job, Some(None), "plain auto tools stay unconstrained");
        let (job, status) = send(json!({"enable_thinking": false})).await;
        assert_eq!(job, Some(None), "thinking off is unconstrained without a response format: {status:?}");
        let (job, _) = send(json!({"thinking":{"type":"disabled"}, "response_format":{"type":"json_object"}})).await;
        let grammar: Value = serde_json::from_str(&job.flatten().expect("direct JSON constraint")).unwrap();
        assert_eq!(grammar["format"]["type"], "ds41_json_schema");
        assert_eq!(grammar["format"]["json_schema"]["type"], "object");
    }

    #[tokio::test]
    async fn mistral_dispatch_renders_checkpoint_prompt_and_parses_reasoning_and_calls() {
        for streaming in [false, true] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                assert!(job.prompt.starts_with("<s>[AVAILABLE_TOOLS]"), "{}", job.prompt);
                assert!(job.prompt.ends_with("[MODEL_SETTINGS]{\"reasoning_effort\": \"medium\"}[/MODEL_SETTINGS][INST]Weather?[/INST]"));
                assert!(job.stop_token_ids.contains(&2) && job.stop_token_ids.contains(&3));
                assert!(!job.stop_token_ids.contains(&9) && !job.stop_token_ids.contains(&34));
                for event in [
                    InferenceChunk::Ready { system_fingerprint: None,
                        prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                    InferenceChunk::Text { content: "[THINK]Plan[/THINK]".into(), content_tokens: 3 },
                    InferenceChunk::Text { content: "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}".into(), content_tokens: 8 },
                    InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                ] { job.events.send(Ok(event)).unwrap(); }
            });
            let profile = ModelProfile::new("ml4-test", ModelEncoding::Mistral(Arc::new(mistral::fixtures::encoding())));
            assert_eq!(engine::system_placement(&profile), engine::SystemPlacement::Anywhere);
            let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
            let body = json!({"model": "ml4-test", "messages": [{"role": "user", "content": "Weather?"}],
                "reasoning_effort": "medium", "max_tokens": 64, "stream": streaming,
                "tools": [{"type": "function", "function": {"name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]});
            let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
            if streaming {
                let text = std::str::from_utf8(&bytes).unwrap();
                assert!(text.contains("reasoning_content") && text.contains("get_weather") && text.contains("tool_calls"));
            } else {
                let result: Value = serde_json::from_slice(&bytes).unwrap();
                let choice = &result["choices"][0];
                assert_eq!(choice["message"]["reasoning_content"], "Plan");
                assert_eq!(choice["finish_reason"], "tool_calls");
                assert_eq!(choice["message"]["tool_calls"][0]["function"]["name"], "get_weather");
                let arguments: Value = serde_json::from_str(choice["message"]["tool_calls"][0]["function"]["arguments"]
                    .as_str().unwrap()).unwrap();
                assert_eq!(arguments, json!({"city": "Paris"}));
            }
            worker.await.unwrap();
        }
    }

    #[tokio::test]
    async fn inkling_dispatch_renders_native_effort_and_parses_channels_and_parallel_calls() {
        for streaming in [false, true] {
            for effort in [json!("none"), json!("max"), json!(0.15)] {
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
                let expected = if effort == "none" { "0" } else if effort == "max" { "0.99" } else { "0.15" };
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    assert!(job.prompt.contains(&format!("Thinking effort level: {expected}<|end_message|>")), "{}", job.prompt);
                    assert!(job.prompt.ends_with("<|message_user|><|content_text|>Read files<|end_message|>"));
                    assert_eq!(job.stop_token_ids, vec![200006]);
                    let wire = concat!("<|message_model|><|content_thinking|>Plan\n<|end_message|>",
                        "<|message_model|><|content_text|>Opening files.\n<|end_message|>",
                        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"README.md\"}}<|end_message|>",
                        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"lib.rs\"}}<|end_message|>");
                    // Real engines commonly strip the sampled EOS token, but no channel marker.
                    for byte in wire.as_bytes() {
                        job.events.send(Ok(InferenceChunk::Text { content: char::from(*byte).to_string(), content_tokens: 1 })).unwrap();
                    }
                    job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop })).unwrap();
                });
                let profile = ModelProfile::new("inkling-test", ModelEncoding::Inkling(Arc::new(inkling2::fixtures::encoding())));
                assert!(profile.encoding.supports_thinking_off());
                assert_eq!(engine::system_placement(&profile), engine::SystemPlacement::Anywhere);
                let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
                let body = json!({"model":"inkling-test", "messages":[{"role":"user", "content":"Read files"}],
                    "reasoning_effort":effort, "max_tokens":1024, "stream":streaming,
                    "tools":[{"type":"function", "function":{"name":"read_file", "parameters":{
                        "type":"object", "properties":{"path":{"type":"string"}}}}}]});
                let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
                assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
                if streaming {
                    let text = std::str::from_utf8(&bytes).unwrap();
                    assert!(text.contains("reasoning_content") && text.contains("read_file") && text.contains("tool_calls"));
                } else {
                    let result: Value = serde_json::from_slice(&bytes).unwrap();
                    let choice = &result["choices"][0];
                    assert_eq!(choice["message"]["reasoning_content"], "Plan\n");
                    assert_eq!(choice["message"]["content"], "Opening files.\n");
                    assert_eq!(choice["finish_reason"], "tool_calls");
                    assert_eq!(choice["message"]["tool_calls"].as_array().unwrap().len(), 2);
                    for (index, path) in ["README.md", "lib.rs"].into_iter().enumerate() {
                        assert_eq!(choice["message"]["tool_calls"][index]["function"]["name"], "read_file");
                        let args: Value = serde_json::from_str(choice["message"]["tool_calls"][index]["function"]["arguments"].as_str().unwrap()).unwrap();
                        assert_eq!(args, json!({"path":path}));
                    }
                }
                worker.await.unwrap();
            }
        }
    }

    #[tokio::test]
    async fn inkling_length_cuts_and_boundary_noise_preserve_http_finish_reason() {
        for streaming in [false, true] {
            for (wire, backend_finish, finish, text, reasoning) in [
                ("<|message_model|><|content_text|>The hist", InferenceFinishReason::Length, "length", "The hist", ""),
                ("<|message_model|><|content_thinking|>The hist", InferenceFinishReason::Length, "length", "", "The hist"),
                ("\n<|content_text|>Hi<|end_message|>\n<|message_model|><|content_text|>there<|content_model_end_sampling|>",
                    InferenceFinishReason::Stop, "stop", "Hithere", ""),
            ] {
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    job.events.send(Ok(InferenceChunk::Text { content: wire.into(), content_tokens: 8 })).unwrap();
                    let _ = job.events.send(Ok(InferenceChunk::Finish { finish_reason: backend_finish }));
                });
                let profile = ModelProfile::new("inkling-test", ModelEncoding::Inkling(Arc::new(inkling2::fixtures::encoding())));
                let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
                let body = json!({"model":"inkling-test", "messages":[{"role":"user", "content":"Hi"}],
                    "stream":streaming, "max_tokens":8});
                let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
                assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
                if streaming {
                    let response = std::str::from_utf8(&bytes).unwrap();
                    assert!(response.contains("data: [DONE]"), "{response}");
                    let events: Vec<Value> = response.split("\n\n").filter_map(|frame| frame.strip_prefix("data: "))
                        .filter_map(|data| serde_json::from_str(data).ok()).collect();
                    let content: String = events.iter().filter_map(|event| event["choices"][0]["delta"]["content"].as_str()).collect();
                    let thought: String = events.iter().filter_map(|event| event["choices"][0]["delta"]["reasoning_content"].as_str()).collect();
                    assert_eq!((content.as_str(), thought.as_str()), (text, reasoning));
                    assert!(events.iter().any(|event| event["choices"][0]["finish_reason"] == finish));
                } else {
                    let value: Value = serde_json::from_slice(&bytes).unwrap();
                    assert_eq!(value["choices"][0]["finish_reason"], finish);
                    assert_eq!(value["choices"][0]["message"]["content"].as_str().unwrap_or(""), text);
                    assert_eq!(value["choices"][0]["message"]["reasoning_content"].as_str().unwrap_or(""), reasoning);
                }
                worker.await.unwrap();
            }
        }
    }

    #[tokio::test]
    async fn inkling_complete_call_cut_before_channel_end_returns_length_not_error() {
        for streaming in [false, true] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                job.events.send(Ok(InferenceChunk::Text { content:
                    "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\": \"README.md\"}}".into(), content_tokens:8 })).unwrap();
                let _ = job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length }));
            });
            let profile = ModelProfile::new("inkling-test", ModelEncoding::Inkling(Arc::new(inkling2::fixtures::encoding())));
            let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
            let body = json!({"model":"inkling-test", "messages":[{"role":"user", "content":"Read"}],
                "stream":streaming, "max_tokens":8, "tools":[{"type":"function", "function":{"name":"read_file", "parameters":{"type":"object"}}}]});
            let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
            if streaming {
                let text = std::str::from_utf8(&bytes).unwrap();
                assert!(text.contains("data: [DONE]") && text.contains("\"finish_reason\":\"length\""), "{text}");
                assert!(text.contains("read_file"), "{text}");
            } else {
                let value: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(value["choices"][0]["finish_reason"], "length");
                let call = &value["choices"][0]["message"]["tool_calls"][0];
                assert_eq!(call["function"]["name"], "read_file");
                assert_eq!(call["function"]["arguments"], r#"{"path": "README.md"}"#);
            }
            worker.await.unwrap();
        }
    }

    #[tokio::test]
    async fn minimax_pixel_override_returns_typed_400_before_admission() {
        let (tx,mut rx)=mpsc::channel::<NativeRequest>(1);
        let profile=ModelProfile::new("minimax-test",ModelEncoding::MiniMax(Arc::new(minimax::fixtures::encoding())));
        let app=router_for_model(tx,NativeLimits::default(),Arc::new(Mutex::new(Value::Null)),
            std::time::Duration::from_secs(5),ConsoleHub::disabled(),profile);
        let body=json!({"model":"minimax-test","messages":[{"role":"user","content":"describe"}],
            "mm_processor_kwargs":{"max_pixels":451584}});
        let response=app.oneshot(axum::http::Request::post("/v1/chat/completions")
            .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(),StatusCode::BAD_REQUEST);
        let bytes=axum::body::to_bytes(response.into_body(),1<<20).await.unwrap();
        let value:Value=serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["error"]["type"],"invalid_request_error");
        assert!(value["error"]["message"].as_str().unwrap().contains("max_pixels"));
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn inkling_malformed_or_truncated_output_is_an_error_not_a_partial_call() {
        for streaming in [false, true] {
            for wire in ["<|message_model|>read_file<|content_invoke_tool_json|>{bad}<|end_message|>",
                "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{}"] {
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    job.events.send(Ok(InferenceChunk::Text { content: wire.into(), content_tokens: 5 })).unwrap();
                    let _ = job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length }));
                });
                let profile = ModelProfile::new("inkling-test", ModelEncoding::Inkling(Arc::new(inkling2::fixtures::encoding())));
                let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
                let body = json!({"model":"inkling-test", "messages":[{"role":"user", "content":"Read"}],
                    "stream":streaming, "tools":[{"type":"function", "function":{"name":"read_file", "parameters":{"type":"object"}}}]});
                let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
                if streaming {
                    assert_eq!(status, StatusCode::OK);
                    let text = std::str::from_utf8(&bytes).unwrap();
                    assert!(text.contains("native_v41_error") && text.contains("Inkling"), "{text}");
                    assert!(!text.contains("data: [DONE]") && !text.contains("\"finish_reason\":\"tool_calls\""), "{text}");
                } else {
                    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{}", String::from_utf8_lossy(&bytes));
                    let value: Value = serde_json::from_slice(&bytes).unwrap();
                    assert!(value["error"]["message"].as_str().unwrap().contains("Inkling"));
                }
                worker.await.unwrap();
            }
        }
    }

    #[tokio::test]
    async fn minimax_dispatch_renders_checkpoint_prompt_and_parses_reasoning_and_calls() {
        for streaming in [false, true] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                assert!(job.prompt.starts_with("]~!b[]~b]system\n"), "{}", job.prompt);
                assert!(job.prompt.ends_with("]~b]ai\n"));
                assert!(job.stop_token_ids.contains(&200020) && job.stop_token_ids.contains(&200019));
                assert!(!job.stop_token_ids.contains(&200058) && !job.stop_token_ids.contains(&200059));
                for event in [
                    InferenceChunk::Ready { system_fingerprint: None,
                        prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                    InferenceChunk::Text { content: "<mm:think>Plan</mm:think>".into(), content_tokens: 3 },
                    InferenceChunk::Text { content: "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[<city>Paris]<]minimax[>[</city>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>".into(), content_tokens: 8 },
                    InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                ] { job.events.send(Ok(event)).unwrap(); }
            });
            let profile = ModelProfile::new("minimax-test", ModelEncoding::MiniMax(Arc::new(minimax::fixtures::encoding())));
            assert_eq!(engine::system_placement(&profile), engine::SystemPlacement::Anywhere);
            let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
            let body = json!({"model": "minimax-test", "messages": [{"role": "user", "content": "Weather?"}],
                "reasoning_effort": "medium", "max_tokens": 64, "stream": streaming,
                "tools": [{"type": "function", "function": {"name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]});
            let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
            if streaming {
                let text = std::str::from_utf8(&bytes).unwrap();
                assert!(text.contains("reasoning_content") && text.contains("get_weather") && text.contains("tool_calls"));
            } else {
                let result: Value = serde_json::from_slice(&bytes).unwrap();
                let choice = &result["choices"][0];
                assert_eq!(choice["message"]["reasoning_content"], "Plan");
                assert_eq!(choice["finish_reason"], "tool_calls");
                assert_eq!(choice["message"]["tool_calls"][0]["function"]["name"], "get_weather");
                let arguments: Value = serde_json::from_str(choice["message"]["tool_calls"][0]["function"]["arguments"]
                    .as_str().unwrap()).unwrap();
                assert_eq!(arguments, json!({"city": "Paris"}));
            }
            worker.await.unwrap();
        }
    }

    #[tokio::test]
    async fn mistral_thinking_off_renders_empty_think_and_supports_json_and_tools() {
        for (kind, make_encoding) in [
            ("template", mistral::fixtures::encoding as fn() -> mistral::MistralEncoding),
            ("tekken", mistral::fixtures::tekken_encoding as fn() -> mistral::MistralEncoding),
        ] {
            for extra in [
                json!({"thinking": {"type": "disabled"}}),
                json!({"thinking": "disabled"}),
                json!({"enable_thinking": false}),
                json!({"chat_template_kwargs": {"enable_thinking": false}}),
                json!({"chat_template_kwargs": {"thinking": false}}),
                json!({"reasoning_effort": "none"}),
            ] {
                for streaming in [false, true] {
                    let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
                    let worker = tokio::spawn(async move {
                        let job = rx.recv().await.unwrap();
                        assert!(job.prompt.contains("\"reasoning_effort\": \"low\""), "{kind}: {}", job.prompt);
                        assert!(job.prompt.ends_with("[/INST][THINK][/THINK]"), "{kind}: {}", job.prompt);
                        let grammar: Value = serde_json::from_str(&job.constraint.expect("JSON constraint").0).unwrap();
                        assert_eq!(grammar["format"]["type"], "ds41_json_schema", "{kind}: {grammar}");
                        for event in [
                            InferenceChunk::Ready { system_fingerprint: None,
                                prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                            InferenceChunk::Text { content: "{\"ok\":true}".into(), content_tokens: 4 },
                            InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                        ] { job.events.send(Ok(event)).unwrap(); }
                    });
                    let profile = ModelProfile::new("ml4-test", ModelEncoding::Mistral(Arc::new(make_encoding())));
                    assert!(profile.encoding.supports_thinking_off(), "{kind}");
                    let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                        std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
                    let mut body = json!({
                        "model": "ml4-test",
                        "messages": [{"role": "user", "content": "Return JSON."}],
                        "response_format": {"type": "json_schema", "json_schema": {
                            "name": "ok", "strict": true,
                            "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}},
                                "required": ["ok"], "additionalProperties": false}}},
                        "max_tokens": 16,
                        "stream": streaming,
                    });
                    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
                    let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                        .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
                    let status = response.status();
                    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
                    assert_eq!(status, StatusCode::OK, "{kind}/{extra}: {}", String::from_utf8_lossy(&bytes));
                    if streaming {
                        let text = std::str::from_utf8(&bytes).unwrap();
                        assert!(!text.contains("\"reasoning_content\":\""), "{kind}/{extra}: {text}");
                        assert!(text.contains("ok") && text.ends_with("data: [DONE]\n\n"), "{kind}/{extra}: {text}");
                    } else {
                        let result: Value = serde_json::from_slice(&bytes).unwrap();
                        assert!(result["choices"][0]["message"]["reasoning_content"].as_str().is_none_or(str::is_empty));
                        assert_eq!(result["choices"][0]["message"]["content"], "{\"ok\":true}");
                    }
                    worker.await.unwrap();
                }
            }

            // Required tool call with thinking off starts directly at [TOOL_CALLS] without optional [THINK].
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                assert!(job.prompt.ends_with("[/INST][THINK][/THINK]"), "{kind}: {}", job.prompt);
                let grammar: Value = serde_json::from_str(&job.constraint.expect("tool constraint").0).unwrap();
                assert!(!grammar.to_string().contains("\"token\":34"), "{kind}: {grammar}");
                for event in [
                    InferenceChunk::Ready { system_fingerprint: None,
                        prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                    InferenceChunk::Text { content: "[TOOL_CALLS]lookup[ARGS]{\"city\":\"Oslo\"}".into(), content_tokens: 6 },
                    InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                ] { job.events.send(Ok(event)).unwrap(); }
            });
            let profile = ModelProfile::new("ml4-test", ModelEncoding::Mistral(Arc::new(make_encoding())));
            let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
            let body = json!({
                "model": "ml4-test",
                "messages": [{"role": "user", "content": "Weather?"}],
                "thinking": {"type": "disabled"},
                "tool_choice": "required",
                "tools": [{"type": "function", "function": {
                    "name": "lookup",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
                }}],
                "max_tokens": 32,
            });
            let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{kind}");
            let result: Value = serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap();
            assert_eq!(result["choices"][0]["finish_reason"], "tool_calls", "{kind}");
            assert_eq!(result["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "lookup", "{kind}");
            worker.await.unwrap();
        }
    }

    #[tokio::test]
    async fn mistral_two_turn_thinking_off_shares_prefix_up_to_empty_think() {
        for (kind, make_encoding) in [
            ("template", mistral::fixtures::encoding as fn() -> mistral::MistralEncoding),
            ("tekken", mistral::fixtures::tekken_encoding as fn() -> mistral::MistralEncoding),
        ] {
            let send = |body: Value| async move {
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    let prompt = job.prompt.clone();
                    for event in [
                        InferenceChunk::Ready { system_fingerprint: None,
                            prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                        InferenceChunk::Text { content: "A1".into(), content_tokens: 1 },
                        InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                    ] { job.events.send(Ok(event)).unwrap(); }
                    prompt
                });
                let profile = ModelProfile::new("ml4-test", ModelEncoding::Mistral(Arc::new(make_encoding())));
                let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
                let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
                assert_eq!(response.status(), StatusCode::OK, "{kind}");
                let result: Value = serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap();
                (worker.await.unwrap(), result["choices"][0]["message"]["content"].as_str().unwrap().to_owned())
            };
            let (turn1, answer1) = send(json!({
                "model": "ml4-test",
                "messages": [{"role": "user", "content": "Q1"}],
                "thinking": {"type": "disabled"},
                "max_tokens": 16,
            })).await;
            assert_eq!(answer1, "A1", "{kind}");
            let (turn2, _) = send(json!({
                "model": "ml4-test",
                "messages": [
                    {"role": "user", "content": "Q1"},
                    {"role": "assistant", "content": answer1},
                    {"role": "user", "content": "Q2"},
                ],
                "thinking": {"type": "disabled"},
                "max_tokens": 16,
            })).await;
            let base = turn1.strip_suffix("[THINK][/THINK]").unwrap_or_else(|| panic!("{kind}: {turn1}"));
            assert!(base.ends_with("[/INST]"), "{kind}: {turn1}");
            assert!(!turn2.starts_with(&turn1), "{kind}: history must not repeat empty [THINK][/THINK]: {turn2}");
            assert_eq!(turn2, format!("{base}A1</s>[INST]Q2[/INST][THINK][/THINK]"), "{kind}");
        }
    }

    #[tokio::test]
    async fn minimax_thinking_off_renders_think_close_and_supports_json_and_tools() {
        for extra in [
            json!({"thinking": {"type": "disabled"}}),
            json!({"thinking": "disabled"}),
            json!({"enable_thinking": false}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"chat_template_kwargs": {"thinking": false}}),
            json!({"reasoning_effort": "none"}),
        ] {
            for streaming in [false, true] {
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    assert!(job.prompt.ends_with("]~b]ai\n</mm:think>"), "{}", job.prompt);
                    assert!(!job.prompt.contains("<effort>"), "{}", job.prompt);
                    let grammar: Value = serde_json::from_str(&job.constraint.expect("JSON constraint").0).unwrap();
                    assert_eq!(grammar["format"]["type"], "ds41_json_schema", "{grammar}");
                    for event in [
                        InferenceChunk::Ready { system_fingerprint: None,
                            prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                        InferenceChunk::Text { content: "{\"ok\":true}".into(), content_tokens: 4 },
                        InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                    ] { job.events.send(Ok(event)).unwrap(); }
                });
                let profile = ModelProfile::new("minimax-test", ModelEncoding::MiniMax(Arc::new(minimax::fixtures::encoding())));
                assert!(profile.encoding.supports_thinking_off());
                let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
                let mut body = json!({
                    "model": "minimax-test",
                    "messages": [{"role": "user", "content": "Return JSON."}],
                    "response_format": {"type": "json_schema", "json_schema": {
                        "name": "ok", "strict": true,
                        "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}},
                            "required": ["ok"], "additionalProperties": false}}},
                    "max_tokens": 16,
                    "stream": streaming,
                });
                body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
                let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
                assert_eq!(status, StatusCode::OK, "{extra}: {}", String::from_utf8_lossy(&bytes));
                if streaming {
                    let text = std::str::from_utf8(&bytes).unwrap();
                    assert!(!text.contains("\"reasoning_content\":\""), "{extra}: {text}");
                    assert!(text.contains("ok") && text.ends_with("data: [DONE]\n\n"), "{extra}: {text}");
                } else {
                    let result: Value = serde_json::from_slice(&bytes).unwrap();
                    assert!(result["choices"][0]["message"]["reasoning_content"].as_str().is_none_or(str::is_empty));
                    assert_eq!(result["choices"][0]["message"]["content"], "{\"ok\":true}");
                }
                worker.await.unwrap();
            }
        }
        // Required tool call with thinking off starts directly at XML tool call without optional <mm:think>.
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let worker = tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            assert!(job.prompt.ends_with("]~b]ai\n</mm:think>"));
            let grammar: Value = serde_json::from_str(&job.constraint.expect("tool constraint").0).unwrap();
            assert!(!grammar.to_string().contains("200059") && !grammar.to_string().contains("200060"), "{grammar}");
            for event in [
                InferenceChunk::Ready { system_fingerprint: None,
                    prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                InferenceChunk::Text {
                    content: "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"lookup\">]<]minimax[>[<city>Oslo]<]minimax[>[</city>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>".into(),
                    content_tokens: 8,
                },
                InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
            ] { job.events.send(Ok(event)).unwrap(); }
        });
        let profile = ModelProfile::new("minimax-test", ModelEncoding::MiniMax(Arc::new(minimax::fixtures::encoding())));
        let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
            std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
        let body = json!({
            "model": "minimax-test",
            "messages": [{"role": "user", "content": "Weather?"}],
            "thinking": {"type": "disabled"},
            "tool_choice": "required",
            "tools": [{"type": "function", "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
            }}],
            "max_tokens": 32,
        });
        let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
            .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let result: Value = serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap();
        assert_eq!(result["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(result["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "lookup");
        worker.await.unwrap();
    }

    #[tokio::test]
    async fn minimax_two_turn_thinking_off_keeps_turn_one_as_exact_prefix() {
        let send = |body: Value| async move {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                let prompt = job.prompt.clone();
                for event in [
                    InferenceChunk::Ready { system_fingerprint: None,
                        prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 } },
                    InferenceChunk::Text { content: "A1".into(), content_tokens: 1 },
                    InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                ] { job.events.send(Ok(event)).unwrap(); }
                prompt
            });
            let profile = ModelProfile::new("minimax-test", ModelEncoding::MiniMax(Arc::new(minimax::fixtures::encoding())));
            let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5), ConsoleHub::disabled(), profile);
            let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let result: Value = serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap();
            (worker.await.unwrap(), result["choices"][0]["message"]["content"].as_str().unwrap().to_owned())
        };
        let (turn1, answer1) = send(json!({
            "model": "minimax-test",
            "messages": [{"role": "user", "content": "Q1"}],
            "thinking": {"type": "disabled"},
            "max_tokens": 16,
        })).await;
        assert_eq!(answer1, "A1");
        let (turn2, _) = send(json!({
            "model": "minimax-test",
            "messages": [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": answer1},
                {"role": "user", "content": "Q2"},
            ],
            "thinking": {"type": "disabled"},
            "max_tokens": 16,
        })).await;
        assert!(turn1.ends_with("]~b]ai\n</mm:think>"), "{turn1}");
        assert!(turn2.starts_with(&format!("{turn1}A1[e~[\n]~b]user\nQ2")),
            "turn1:\n{turn1}\nturn2:\n{turn2}");
        assert!(turn2.ends_with("]~b]ai\n</mm:think>"), "{turn2}");
    }

    #[tokio::test]
    async fn request_local_speculation_usage_matches_records_for_json_and_sse() {
        for streaming in [false, true] { for speculative in [false, true] {
            let sink = Arc::new(crate::usage::tests::Sink::default());
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                if let Some(usage) = &job.usage {
                    usage.round(if speculative { 5 } else { 0 }, if speculative { 3 } else { 0 });
                    usage.round(if speculative { 3 } else { 0 }, if speculative { 2 } else { 0 });
                }
                for event in [InferenceChunk::Ready { system_fingerprint: None,
                    prompt_usage: PromptUsage { prompt_tokens: 18, prompt_cache_hit_tokens: 0 } },
                    InferenceChunk::Text { content: "answer".into(), content_tokens: 8 },
                    InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop }] {
                    job.events.send(Ok(event)).unwrap();
                }
            });
            let app = router(tx).layer(axum::middleware::from_fn_with_state(
                crate::usage::Middleware::new(sink.clone()), crate::usage::track));
            let mut body = json!({"model":MODEL,"messages":[{"role":"user","content":"Hi"}],"max_tokens":16,
                "thinking":{"type":"disabled"},"stream":streaming});
            if streaming { body["stream_options"] = json!({"include_usage":true}); }
            let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(),1<<20).await.unwrap();
            assert_eq!(status,StatusCode::OK,"{}",String::from_utf8_lossy(&bytes));
            worker.await.unwrap();
            let value: Value = if streaming {
                std::str::from_utf8(&bytes).unwrap().split("data: ")
                    .filter_map(|s| s.trim().parse::<Value>().ok()).find(|v| v["choices"] == json!([])).unwrap()
            } else { serde_json::from_slice(&bytes).unwrap() };
            let rows = sink.0.lock().unwrap();
            assert_eq!(rows.len(),1);
            if speculative {
                let s = &value["usage"]["speculation"];
                assert_eq!(s["request_id"],rows[0].rid);
                assert_eq!(s["proposed"],8); assert_eq!(s["accepted"],5); assert_eq!(s["cycles"],2);
                assert_eq!(s["proposed"].as_u64(),rows[0].draft_proposed);
                assert_eq!(s["accepted"].as_u64(),rows[0].draft_accepted);
                assert_eq!(s["cycles"].as_u64(),rows[0].rounds);
            } else { assert!(value["usage"].get("speculation").is_none()); }
        } }
    }

    #[tokio::test]
    async fn strict_tool_validation_failure_meters_tokens_stop_reason_and_error_class() {
        let invalid_call = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"n\" string=\"true\">not-an-int</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        for (streaming, include_usage) in [(false, false), (true, false), (true, true)] {
            let sink = Arc::new(crate::usage::tests::Sink::default());
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                for event in [
                    InferenceChunk::Ready {
                        system_fingerprint: None,
                        prompt_usage: PromptUsage { prompt_tokens: 18, prompt_cache_hit_tokens: 5 },
                    },
                    InferenceChunk::Text { content: invalid_call.into(), content_tokens: 12 },
                    InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                ] {
                    let _ = job.events.send(Ok(event));
                }
            });
            let app = router(tx).layer(axum::middleware::from_fn_with_state(
                crate::usage::Middleware::new(sink.clone()),
                crate::usage::track,
            ));
            let mut body = json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "Use lookup."}],
                "thinking": {"type": "disabled"},
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "properties": {"n": {"type": "integer"}},
                            "required": ["n"],
                            "additionalProperties": false
                        }
                    }
                }],
                "stream": streaming,
            });
            if include_usage {
                body["stream_options"] = json!({"include_usage": true});
            }
            let response = app
                .oneshot(
                    axum::http::Request::post("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            worker.await.unwrap();
            if streaming {
                assert_eq!(status, StatusCode::OK, "streaming={streaming} include_usage={include_usage}");
                terminal_sse_error(&bytes);
            } else {
                assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "buffered validation failure must return 500");
            }
            let rows = sink.0.lock().unwrap();
            assert_eq!(rows.len(), 1, "streaming={streaming} include_usage={include_usage}");
            let record = &rows[0];
            assert_eq!(record.tokens_in, Some(18));
            assert_eq!(record.tokens_cached, Some(5));
            assert_eq!(record.tokens_out, Some(12));
            assert_eq!(record.tokens_reasoning, Some(0));
            assert_eq!(record.stop_reason.as_deref(), Some("tool_calls"));
            assert_eq!(record.error_class.as_deref(), Some("output_validation"));
            assert_eq!(record.outcome, "engine_error");
        }
    }

    #[tokio::test]
    async fn streaming_include_usage_emits_spec_shaped_usage_chunk() {
        let profiles = [ModelProfile::default(),
            ModelProfile::new("test-dsv4", ModelEncoding::DeepseekV4),
            ModelProfile::new("test-glm", ModelEncoding::Glm(Arc::new(glm5::fixtures::encoding()))),
            ModelProfile::new("test-qwen", ModelEncoding::Qwen(Arc::new(qwen4::fixtures::encoding())))];
        for profile in profiles {
            for include_usage in [true, false] {
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    for event in [
                        InferenceChunk::Ready { system_fingerprint: Some("fp-test".into()),
                            prompt_usage: PromptUsage { prompt_tokens: 18, prompt_cache_hit_tokens: 7 } },
                        InferenceChunk::Text { content: "4".into(), content_tokens: 1 },
                        InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                    ] { job.events.send(Ok(event)).unwrap(); }
                });
                let body = json!({"model": profile.id, "messages": [{"role": "user", "content": "2+2?"}],
                    "thinking": {"type": "disabled"}, "max_tokens": 16, "stream": true,
                    "stream_options": {"include_usage": include_usage}});
                let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(25), ConsoleHub::disabled(), profile.clone());
                let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
                assert_eq!(response.status(), StatusCode::OK, "{}", profile.id);
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
                let text = std::str::from_utf8(&bytes).unwrap();
                assert!(text.ends_with("data: [DONE]\n\n"));
                let events: Vec<Value> = text.split("data: ")
                    .filter_map(|s| s.trim_end().parse::<Value>().ok()).collect();
                let finish = events.iter().find(|e| e["choices"][0]["finish_reason"] == "stop").unwrap();
                let usage_chunks: Vec<_> = events.iter().filter(|e| e["choices"] == json!([])).collect();
                if include_usage {
                    assert!(finish["usage"].is_null());
                    assert_eq!(usage_chunks.len(), 1);
                    assert_eq!(events.last().unwrap(), usage_chunks[0]);
                    let usage = &usage_chunks[0]["usage"];
                    assert_eq!(usage["prompt_tokens"], 18);
                    assert_eq!(usage["completion_tokens"], 1);
                    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 7);
                    assert_eq!(usage["prompt_cache_hit_tokens"], 7);
                } else {
                    assert!(usage_chunks.is_empty());
                    assert_eq!(finish["usage"]["prompt_tokens_details"]["cached_tokens"], 7);
                }
                worker.await.unwrap();
            }
        }
    }

    pub(super) fn terminal_sse_error(bytes: &[u8]) -> Value {
        terminal_sse_error_type(bytes, "native_v41_error")
    }
    fn terminal_sse_error_type(bytes: &[u8], error_type: &str) -> Value {
        let text = std::str::from_utf8(bytes).unwrap();
        assert!(!text.split("\n\n").any(|frame| frame == "data: [DONE]"),
            "failed streams must not finish successfully: {text}");
        let frames: Vec<Value> = text.split("\n\n")
            .filter_map(|frame| frame.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).unwrap()).collect();
        assert!(!frames.is_empty(), "failed streams must include an error frame: {text}");
        assert_eq!(frames.iter().filter(|frame| frame.get("error").is_some()).count(), 1);
        assert!(!frames.iter().any(|frame| frame["choices"].as_array().is_some_and(|choices|
            choices.iter().any(|choice| !choice["finish_reason"].is_null()))),
            "failed streams must not emit a success finish chunk: {text}");
        let last = frames.last().unwrap();
        assert_eq!(last["error"]["type"], error_type);
        last.clone()
    }
    fn strict_schema_body(thinking_disabled: bool, schema: Value) -> Body {
        let mut body = json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "Return x."}],
            "temperature": 0,
            "max_tokens": 16,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "strict_probe", "strict": true, "schema": schema}}
        });
        if thinking_disabled {
            body["thinking"] = json!({"type": "disabled"});
        }
        Body::from(body.to_string())
    }

    #[tokio::test]
    async fn strict_schema_subset_is_rejected_before_admission_in_every_thinking_mode() {
        // `strict: true` without `required` is not a valid OpenAI strict schema.
        let invalid = json!({"type": "object", "properties": {"x": {"type": "string"}},
            "additionalProperties": false});
        for thinking_disabled in [false, true] {
            let (tx, _rx) = mpsc::channel::<NativeRequest>(1);
            let request = axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(strict_schema_body(thinking_disabled, invalid.clone()))
                .unwrap();
            let response = router(tx).oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST,
                "thinking_disabled={thinking_disabled} must still reject");
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["error"]["type"], "invalid_request_error");
            assert_eq!(value["error"]["param"], "response_format.json_schema.schema");
        }
    }

    /// The rendered DeepSeek prompt for one request body (the worker side
    /// answers with an immediate stop).
    async fn rendered_prompt(extra: Value) -> String {
        let mut body = json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}],
            "temperature": 0, "max_tokens": 4});
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let worker = tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap();
            job.events.send(Ok(InferenceChunk::Finish {
                finish_reason: InferenceFinishReason::Stop })).unwrap();
            job.prompt
        });
        let request = axum::http::Request::post("/v1/chat/completions")
            .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
        let response = router(tx).oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        worker.await.unwrap()
    }

    #[tokio::test]
    async fn remote_vision_failure_rejects_images_but_keeps_text_and_live_health() {
        use cuteafd_loader_io::{media::EncoderId, media::ImageFamily, media::ProcessorConfig};
        use std::sync::atomic::AtomicBool;
        let preparer = Arc::new(media::MediaPreparer::new(ProcessorConfig::for_family(ImageFamily::Mimo),
            EncoderId([1; 32]), media::ImageUrlFetch::Off, 1).unwrap());
        let healthy = Arc::new(AtomicBool::new(true));
        let mut profile = ModelProfile::new(MODEL, ModelEncoding::Qwen(Arc::new(qwen4::fixtures::encoding())))
            .with_loaded_vision(preparer);
        profile.vision_health = Some(healthy.clone());
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
            std::time::Duration::from_secs(1), ConsoleHub::disabled(), profile);
        let response = app.clone().oneshot(axum::http::Request::get("/health").body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        healthy.store(false, Ordering::Release);
        let response = app.clone().oneshot(axum::http::Request::get("/health").body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let bytes = axum::body::to_bytes(response.into_body(), 1024).await.unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap()["vision"], "failed");
        for stream in [false, true] {
            let body = json!({"model": MODEL, "messages":[{"role":"user","content":[{"type":"image_url",
                "image_url":{"url":"data:image/png;base64,not-decoded"}}]}],"stream":stream});
            let response = app.clone().oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            let bytes = axum::body::to_bytes(response.into_body(), 1024).await.unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap()["error"]["message"], "vision encoder unavailable");
            assert!(rx.try_recv().is_err(), "failed vision never reaches admission");
        }
        let worker = tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            assert!(job.media.is_empty());
            job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap();
            job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop })).unwrap();
        });
        let body = json!({"model": MODEL, "messages":[{"role":"user","content":"hello"}],"max_tokens":1});
        let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
            .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        worker.await.unwrap();
    }

    #[tokio::test]
    async fn v41_vision_failure_without_generic_preparer_rejects_images() {
        let healthy = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut profile = ModelProfile::default();
        assert!(profile.media_preparer.is_none());
        profile.vision_health = Some(healthy);
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
            std::time::Duration::from_secs(1), ConsoleHub::disabled(), profile);
        for stream in [false, true] {
            let body = json!({"model": MODEL, "messages":[{"role":"user","content":[{"type":"image_url",
                "image_url":{"url":"data:image/png;base64,not-decoded"}}]}],"stream":stream});
            let response = app.clone().oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert!(rx.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn encoder_failure_during_admission_keeps_503_for_streams() {
        for stream in [false, true] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                job.events.send(Err(NativeFailure::Unavailable("vision encoder unavailable".into()))).unwrap();
            });
            let body = json!({"model": MODEL, "messages":[{"role":"user","content":"hello"}],"stream":stream});
            let response = router(tx).oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            worker.await.unwrap();
        }
    }

    #[tokio::test]
    async fn image_geometry_admission_is_400_for_json_and_streams() {
        for stream in [false,true] {
            let (tx,mut rx)=mpsc::channel::<NativeRequest>(1);
            let message="media feature geometry or byte length is invalid";
            let worker=tokio::spawn(async move {
                let job=rx.recv().await.unwrap();
                job.events.send(Err(NativeFailure::BadRequest(message.into()))).unwrap();
            });
            let body=json!({"model":MODEL,"messages":[{"role":"user","content":"describe image"}],"stream":stream});
            let response=router(tx).oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(),StatusCode::BAD_REQUEST);
            assert!(!response.headers().contains_key(axum::http::header::RETRY_AFTER));
            let bytes=axum::body::to_bytes(response.into_body(),1024).await.unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap()["error"]["message"],message);
            worker.await.unwrap();
        }
    }
    #[tokio::test]
    async fn media_admission_permanent_400_and_pressure_503_retry_after() {
        for stream in [false, true] {
            for permanent in [false, true] {
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
                let message = if permanent { "image needs 5 bytes > media cache capacity 4" }
                    else { "embedding cache budget exhausted: need 4 bytes, 0 free of 8" };
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    let failure = if permanent { NativeFailure::BadRequest(message.into()) }
                        else { NativeFailure::Unavailable(message.into()) };
                    job.events.send(Err(failure)).unwrap();
                });
                let body = json!({"model": MODEL, "messages":[{"role":"user","content":"hello"}],"stream":stream});
                let response = router(tx).oneshot(axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
                assert_eq!(response.status(), if permanent { StatusCode::BAD_REQUEST } else { StatusCode::SERVICE_UNAVAILABLE });
                if permanent { assert!(!response.headers().contains_key(axum::http::header::RETRY_AFTER)); }
                else { assert_eq!(response.headers()[axum::http::header::RETRY_AFTER], "1"); }
                let bytes = axum::body::to_bytes(response.into_body(), 1024).await.unwrap();
                assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap()["error"]["message"], message);
                worker.await.unwrap();
            }
        }
    }

    #[tokio::test]
    async fn encoder_failure_503_retains_precise_source_geometry_reason() {
        let (tx,mut rx)=mpsc::channel::<NativeRequest>(1);
        let reason="vision encoder unavailable: tower does not support source/content geometry";
        let worker=tokio::spawn(async move {
            let job=rx.recv().await.unwrap();
            job.events.send(Err(NativeFailure::Unavailable(reason.into()))).unwrap();
        });
        let body=json!({"model":MODEL,"messages":[{"role":"user","content":"check"}],"max_tokens":1});
        let response=router(tx).oneshot(axum::http::Request::post("/v1/chat/completions")
            .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(),StatusCode::SERVICE_UNAVAILABLE);
        let bytes=axum::body::to_bytes(response.into_body(),4096).await.unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap()["error"]["message"],reason);
        worker.await.unwrap();
    }

    #[tokio::test]
    async fn expanded_audio_probe_binds_ordinary_sources_without_chat_rendering() {
        use base64::Engine;
        use cuteafd_loader_io::media::EncoderId;
        let mut wav = Vec::new();
        wav.extend(b"RIFF"); wav.extend(48036u32.to_le_bytes()); wav.extend(b"WAVEfmt ");
        wav.extend(16u32.to_le_bytes()); wav.extend(1u16.to_le_bytes()); wav.extend(1u16.to_le_bytes());
        wav.extend(24000u32.to_le_bytes()); wav.extend(48000u32.to_le_bytes()); wav.extend(2u16.to_le_bytes());
        wav.extend(16u16.to_le_bytes()); wav.extend(b"data"); wav.extend(48000u32.to_le_bytes()); wav.resize(48044,0);
        let source = base64::engine::general_purpose::STANDARD.encode(wav);
        let preparer = Arc::new(media::audio::AudioPreparer::new(EncoderId([1;32]), Arc::new(tokio::sync::Semaphore::new(1))));
        let clip = preparer.prepare(&[media::audio::AudioSource { data: &source, format: cuteafd_loader_io::media::audio::AudioFormat::Wav }]).unwrap().clips.remove(0);
        let spec = probe::ProbeSpec { prompt_ids: Some(vec![1;11]), audio: vec![probe::ProbeAudio { start:2,len:7,samples:24000,
            key: clip.key.0.iter().map(|v| format!("{v:02x}")).collect(), pcm_sha256:"ab".repeat(32) }], ..Default::default() };
        for source_present in [false,true] {
            let (id, _probe) = probe::registry().register(spec.clone());
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let expected = clip.key;
            let worker = source_present.then(|| tokio::spawn(async move {
                let job = rx.recv().await.unwrap(); assert!(job.prompt.is_empty() && job.media.is_empty());
                assert_eq!(job.audio.len(),1); assert_eq!(job.audio[0].key,expected);
                job.events.send(Ok(InferenceChunk::Ready { system_fingerprint:None,
                    prompt_usage:PromptUsage {prompt_tokens:11,prompt_cache_hit_tokens:0} })).unwrap();
                job.events.send(Ok(InferenceChunk::Finish {finish_reason:InferenceFinishReason::Length})).unwrap();
            }));
            let profile = ModelProfile::new(MODEL,ModelEncoding::Qwen(Arc::new(qwen4::fixtures::encoding())))
                .with_loaded_audio(preparer.clone(),Arc::new(std::sync::atomic::AtomicBool::new(true)));
            let app = router_for_model(tx,NativeLimits::default(),Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(1),ConsoleHub::disabled(),profile);
            let content = if source_present { json!([{"type":"input_audio","input_audio":{"data":source,"format":"wav"}}]) } else { json!("probe") };
            let body = json!({"model":MODEL,"messages":[{"role":"user","content":content}],"max_tokens":1});
            let response = app.oneshot(axum::http::Request::post("/v1/chat/completions").header(probe::HEADER,id)
                .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(),if source_present {StatusCode::OK} else {StatusCode::BAD_REQUEST});
            if let Some(worker) = worker { worker.await.unwrap(); }
        }
    }
    #[tokio::test]
    async fn fidelity_preparer_never_enables_public_vision_or_ordinary_image_chat() {
        use base64::Engine;
        use sha2::{Digest, Sha256};
        use cuteafd_loader_io::{media::EncoderId, media::ImageFamily, media::ProcessorConfig};
        let preparer = Arc::new(media::MediaPreparer::new(ProcessorConfig::for_family(ImageFamily::Mimo),
            EncoderId([1; 32]), media::ImageUrlFetch::Off, 1).unwrap());
        let bytes = include_bytes!("openai/fixtures/black.png");
        let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes));
        let image = preparer.prepare(&[media::MediaSource { url: url.clone(), low: false }]).unwrap().images.remove(0);
        let spec = probe::ProbeSpec { cold: true, no_speculation: true, score_from: Some(image.tokens + 1),
            prompt_ids: Some(vec![1; image.tokens + 3]),
            media: vec![probe::ProbeMedia { start: 1, len: image.tokens, kind: "image".into(),
                key: image.key.0.iter().map(|v| format!("{v:02x}")).collect(),
                grid: [image.grid.t, image.grid.h, image.grid.w], identity: None, input_key: None,
                fixture: Some(probe::ProbeFixture { path: "image.png".into(), sha256: format!("{:x}", Sha256::digest(bytes)) }),
                image_url: Some(probe::ProbeImageUrl { url: url.clone(), detail: None }) }], ..Default::default() };
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("tokenizer_config.json"), json!({"added_tokens_decoder":{
            "163587":{"content":kimi::OPEN},"163588":{"content":kimi::CLOSE},
            "163589":{"content":kimi::SEP},"163586":{"content":kimi::END}}}).to_string()).unwrap();
        std::fs::write(root.path().join("generation_config.json"), "{\"eos_token_id\":163586}").unwrap();
        std::fs::write(root.path().join("config.json"), "{\"model_type\":\"kimi_k3\"}").unwrap();
        for encoding in [ModelEncoding::Kimi(Arc::new(kimi::KimiEncoding::from_snapshot(root.path()).unwrap())),
            ModelEncoding::MiniMax(Arc::new(minimax::fixtures::encoding()))] {
        let profile = ModelProfile::new(MODEL, encoding).with_probe_media(preparer.clone());
        assert!(!profile.capabilities.vision && profile.media_preparer.is_none());
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
            std::time::Duration::from_secs(1), ConsoleHub::disabled(), profile);
        let response = app.clone().oneshot(axum::http::Request::get("/v1/models").body(Body::empty()).unwrap()).await.unwrap();
        let models: Value = serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap();
        assert_eq!(models["data"][0]["capabilities"]["vision"], false);
        let normal = json!({"model":MODEL,"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":url}}, {"type":"text","text":"describe"}]}],"max_tokens":1});
        let response = app.clone().oneshot(axum::http::Request::post("/v1/chat/completions")
            .header("content-type","application/json").body(Body::from(normal.to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(rx.try_recv().is_err());
        let body = json!({"model":MODEL,"messages":[{"role":"user","content":"probe"}],"max_tokens":1});
        for index in 0..4 {
            let mut invalid = spec.clone();
            match index { 0 => invalid.cold = false, 1 => invalid.no_speculation = false,
                2 => invalid.score_from = None, _ => invalid.media[0].fixture = None }
            let (id, _probe) = probe::registry().register(invalid);
            let response = app.clone().oneshot(axum::http::Request::post("/v1/chat/completions")
                .header(probe::HEADER,id).header("content-type","application/json")
                .body(Body::from(body.to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(rx.try_recv().is_err());
        }
        let image = image.clone();
        let worker = tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            assert!(job.probe.as_ref().unwrap().spec.feature_scoring());
            assert_eq!(job.media[0].key, image.key);
            job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap();
            job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })).unwrap();
        });
        let (id, _probe) = probe::registry().register(spec.clone());
        let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
            .header(probe::HEADER,id).header("content-type","application/json")
            .body(Body::from(body.to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        worker.await.unwrap();
        }
    }

    #[tokio::test]
    async fn grouped_step_image_chat_preserves_local_global_jobs_at_api_boundary() {
        use base64::Engine;
        use cuteafd_loader_io::{media::EncoderId, media::ImageFamily, media::ProcessorConfig};
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(896,812,image::Rgb([83;3]))
            .write_to(&mut png,image::ImageFormat::Png).unwrap();
        let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png.into_inner()));
        let preparer = Arc::new(media::MediaPreparer::new(ProcessorConfig::for_family(ImageFamily::Step5),
            EncoderId([4;32]), media::ImageUrlFetch::Off, 1).unwrap());
        let profile = ModelProfile::new(MODEL, ModelEncoding::Step5(Arc::new(step5::fixtures::encoding())))
            .with_grouped_vision(preparer);
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let worker = tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            assert_eq!(job.image_groups.len(),1);
            assert_eq!(job.image_groups[0].source,[896,812]);
            assert!(job.image_groups[0].fragments.is_empty());
            assert_eq!(job.media.iter().map(|i| i.tokens).collect::<Vec<_>>(),[81,81,81,81,169]);
            assert_eq!(job.prompt.matches("<im_patch>").count(),1);
            job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                prompt_usage: PromptUsage { prompt_tokens: 506, prompt_cache_hit_tokens: 0 } })).unwrap();
            job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })).unwrap();
        });
        let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
            std::time::Duration::from_secs(1), ConsoleHub::disabled(), profile);
        let body = json!({"model":MODEL,"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":url}},{"type":"text","text":"describe"}]}],"max_tokens":1});
        let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
            .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(),StatusCode::OK);
        worker.await.unwrap();
    }

    #[tokio::test]
    async fn expanded_media_probe_prepares_sources_without_chat_rendering() {
        use base64::Engine;
        use cuteafd_loader_io::{media::EncoderId, media::ImageFamily, media::ProcessorConfig};
        let preparer = Arc::new(media::MediaPreparer::new(ProcessorConfig::for_family(ImageFamily::Mimo),
            EncoderId([1; 32]), media::ImageUrlFetch::Off, 1).unwrap());
        let bytes = include_bytes!("openai/fixtures/black.png");
        let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes));
        let image = preparer.prepare(&[media::MediaSource { url: url.clone(), low: false }]).unwrap().images.remove(0);
        let key: String = image.key.0.iter().map(|v| format!("{v:02x}")).collect();
        let spec = probe::ProbeSpec { prompt_ids: Some(vec![1; image.tokens + 2]),
            media: vec![probe::ProbeMedia { start: 1, len: image.tokens, kind: "image".into(), key,
                grid: [image.grid.t, image.grid.h, image.grid.w], identity: None, input_key: None, fixture: None,
                image_url: Some(probe::ProbeImageUrl { url, detail: None }) }], ..Default::default() };
        for encoding in [ModelEncoding::DeepseekV4,
            ModelEncoding::Qwen(Arc::new(qwen4::fixtures::encoding())),
            ModelEncoding::Glm(Arc::new(glm5::fixtures::encoding()))] {
            let image = image.clone();
            let (id, _probe) = probe::registry().register(spec.clone());
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                assert!(job.prompt.is_empty() && job.images.is_empty());
                assert_eq!(job.media.len(), 1); assert_eq!(job.media[0].key, image.key);
                job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                    prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap();
                job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })).unwrap();
            });
            let profile = ModelProfile::new(MODEL, encoding).with_loaded_vision(preparer.clone());
            let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(1), ConsoleHub::disabled(), profile);
            let body = json!({"model":MODEL,"messages":[{"role":"user","content":"probe"}],"max_tokens":1});
            let response = app.oneshot(axum::http::Request::post("/v1/chat/completions").header(probe::HEADER, id)
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            let status = response.status();
            if status != StatusCode::OK {
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
                worker.abort();
                panic!("expanded media rejected: {status}: {}", String::from_utf8_lossy(&bytes));
            }
            worker.await.unwrap();
        }
    }

    #[tokio::test]
    #[ignore = "requires CUTEAFD_TEST_MEDIA_REQUEST and CUTEAFD_TEST_MEDIA_SNAPSHOT"]
    async fn replay_native_media_probe_request_without_gpu() {
        use cuteafd_loader_io::{media::EncoderId, media::ImageFamily, media::ProcessorConfig};
        let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_TEST_MEDIA_SNAPSHOT").unwrap());
        let request: Value = serde_json::from_slice(&std::fs::read(
            std::env::var_os("CUTEAFD_TEST_MEDIA_REQUEST").unwrap()).unwrap()).unwrap();
        let spec: probe::ProbeSpec = serde_json::from_value(request["spec"].clone()).unwrap();
        spec.validate_media_geometry(ImageFamily::Mimo.token_geometry()).unwrap();
        let expected = spec.clone();
        let (id, _probe) = probe::registry().register(spec);
        let preparer = Arc::new(media::MediaPreparer::new(ProcessorConfig::from_snapshot(&snapshot,
            ImageFamily::Mimo).unwrap(), EncoderId([1; 32]), media::ImageUrlFetch::Off, 1).unwrap());
        let profile = ModelProfile::new(request["body"]["model"].as_str().unwrap(),
            ModelEncoding::Qwen(Arc::new(qwen4::QwenEncoding::from_snapshot(&snapshot).unwrap())))
            .with_loaded_vision(preparer);
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let worker = tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            assert!(job.prompt.is_empty() && job.images.is_empty());
            assert_eq!(job.probe.as_ref().unwrap().spec.prompt_ids, expected.prompt_ids);
            assert_eq!(job.media.len(), expected.media.len());
            for (image, span) in job.media.iter().zip(&expected.media) {
                assert_eq!([image.grid.t, image.grid.h, image.grid.w], span.grid);
                assert_eq!(image.tokens, span.len);
            }
            job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap();
            job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })).unwrap();
        });
        let app = router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
            std::time::Duration::from_secs(1), ConsoleHub::disabled(), profile);
        let response = app.oneshot(axum::http::Request::post("/v1/chat/completions").header(probe::HEADER, id)
            .header("content-type", "application/json").body(Body::from(request["body"].to_string())).unwrap()).await.unwrap();
        let status = response.status();
        if status != StatusCode::OK {
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            worker.abort();
            panic!("replayed media rejected: {status}: {}", String::from_utf8_lossy(&bytes));
        }
        worker.await.unwrap();
    }

    #[tokio::test]
    async fn native_still_image_chat_uses_grouped_preparation_and_off_rejects() {
        use base64::Engine;
        use cuteafd_loader_io::{media::EncoderId, media::ImageFamily, media::ProcessorConfig};
        let preparer=Arc::new(media::MediaPreparer::new(ProcessorConfig::for_family(ImageFamily::MiniMax),
            EncoderId([1;32]),media::ImageUrlFetch::Off,1).unwrap());
        let root=tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("tokenizer_config.json"),json!({"added_tokens_decoder":{
            "163587":{"content":kimi::OPEN},"163588":{"content":kimi::CLOSE},
            "163589":{"content":kimi::SEP},"163586":{"content":kimi::END}}}).to_string()).unwrap();
        std::fs::write(root.path().join("generation_config.json"),"{\"eos_token_id\":163586}").unwrap();
        std::fs::write(root.path().join("config.json"),"{\"model_type\":\"kimi_k3\"}").unwrap();
        let encodings=[ModelEncoding::Kimi(Arc::new(kimi::KimiEncoding::from_snapshot(root.path()).unwrap())),
            ModelEncoding::MiniMax(Arc::new(minimax::fixtures::encoding()))];
        let url=format!("data:image/png;base64,{}",base64::engine::general_purpose::STANDARD.encode(include_bytes!("openai/fixtures/black.png")));
        for encoding in encodings {
            for enabled in [false,true] {
                for image in [false,true] {
                    let (tx,mut rx)=mpsc::channel::<NativeRequest>(1);
                    let mut profile=ModelProfile::new(MODEL,encoding.clone());
                    if enabled {profile=profile.with_grouped_vision(preparer.clone());}
                    let app=router_for_model(tx,NativeLimits::default(),Arc::new(Mutex::new(Value::Null)),
                        std::time::Duration::from_secs(1),ConsoleHub::disabled(),profile);
                    let worker_encoding=encoding.clone();
                    let worker=if enabled||!image {Some(tokio::spawn(async move {
                        let job=rx.recv().await.unwrap();
                        if image {
                            assert_eq!(job.image_groups.len(),1);assert_eq!(job.media.len(),1);
                            assert_eq!(job.image_groups[0].images[0].key,job.media[0].key);
                            assert!(job.prompt.contains(if matches!(worker_encoding,ModelEncoding::Kimi(_)){"<|media_pad|>"}else{"]<]image[>["}));
                        }else{assert!(job.media.is_empty()&&job.image_groups.is_empty());}
                        job.events.send(Ok(InferenceChunk::Ready {system_fingerprint:None,prompt_usage:PromptUsage {
                            prompt_tokens:1,prompt_cache_hit_tokens:0}})).unwrap();
                        job.events.send(Ok(InferenceChunk::Finish {finish_reason:InferenceFinishReason::Length})).unwrap();
                    }))}else{None};
                    let content=if image {json!([{"type":"image_url","image_url":{"url":url}},
                        {"type":"text","text":"What is in the image?"}])}else{json!("What is in the image?")};
                    let body=json!({"model":MODEL,"messages":[{"role":"user","content":content}],"max_tokens":1});
                    let response=app.oneshot(axum::http::Request::post("/v1/chat/completions")
                        .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
                    assert_eq!(response.status(),if enabled||!image {StatusCode::OK}else{StatusCode::BAD_REQUEST});
                    if let Some(worker)=worker {worker.await.unwrap();}
                }
            }
        }
    }

    #[tokio::test]
    async fn enable_thinking_selects_the_deepseek_thinking_mode() {
        let official_off = rendered_prompt(json!({"thinking": {"type": "disabled"}})).await;
        let official_on = rendered_prompt(json!({"thinking": {"type": "enabled"}})).await;
        assert_ne!(official_off, official_on);
        assert_eq!(rendered_prompt(json!({"enable_thinking": false})).await, official_off);
        assert_eq!(rendered_prompt(json!({"chat_template_kwargs": {"enable_thinking": false}})).await, official_off);
        assert_eq!(rendered_prompt(json!({"enable_thinking": true})).await, official_on);
        // `thinking` keeps precedence over the template kwarg.
        assert_eq!(rendered_prompt(json!({"thinking": {"type": "enabled"}, "enable_thinking": false})).await, official_on);
    }

    #[tokio::test]
    async fn a_client_that_stops_reading_never_blocks_the_inference_thread() {
        // The worker emits far more events than any bounded channel holds while
        // nobody reads the response body; its sends must all complete.
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let worker = tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap();
            for _ in 0..10_000 {
                job.events.send(Ok(InferenceChunk::Text { content: "x".into(), content_tokens: 1 })).unwrap();
            }
            job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })).unwrap();
        });
        let response = router(tx).oneshot(request(true)).await.unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), worker).await
            .expect("inference sends blocked on an unread stream").unwrap();
        drop(response);
    }

    #[tokio::test]
    async fn silent_streams_send_keepalive_comments() {
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap();
            tokio::time::sleep(SSE_KEEPALIVE * 4).await;
            job.events.send(Ok(InferenceChunk::Text { content: "4".into(), content_tokens: 1 })).unwrap();
            job.events.send(Ok(InferenceChunk::Finish {
                finish_reason: InferenceFinishReason::Stop })).unwrap();
        });
        let response = router(tx).oneshot(request(true)).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains(": keepalive\n\n"), "{text}");
        assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    }

    #[tokio::test]
    async fn valid_strict_schema_is_not_newly_rejected() {
        let valid = json!({"type": "object", "properties": {"x": {"type": "string"}},
            "required": ["x"], "additionalProperties": false});
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let worker = tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            assert!(job.constraint.is_some());
            job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap();
            job.events.send(Ok(InferenceChunk::Text {
                content: "{\"x\":\"a\"}".into(), content_tokens: 5 })).unwrap();
            job.events.send(Ok(InferenceChunk::Finish {
                finish_reason: InferenceFinishReason::Stop })).unwrap();
        });
        let request = axum::http::Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(strict_schema_body(false, valid)).unwrap();
        let response = router(tx).oneshot(request).await.unwrap();
        assert_ne!(response.status(), StatusCode::BAD_REQUEST);
        worker.await.unwrap();
    }

    #[tokio::test]
    async fn output_limits_reach_worker_and_model_metadata() {
        for (limits, requested, expected) in [
            (NativeLimits::default(), None, 131_072),
            (NativeLimits::default(), Some(8192), 8192),
            (NativeLimits::default(), Some(u32::MAX), 131_072),
            (NativeLimits::new(256, 128).unwrap(), None, 128),
            (NativeLimits::new(256, 128).unwrap(), Some(8192), 128),
            (NativeLimits::new(256, 128).unwrap(), Some(8), 8),
        ] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let app = router_with_limits(tx, limits);
            let response = app.clone().oneshot(axum::http::Request::get("/v1/models")
                .body(Body::empty()).unwrap()).await.unwrap();
            let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["data"][0]["max_context_tokens"], limits.context());
            assert_eq!(value["data"][0]["max_output_tokens"], limits.output());
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                assert_eq!(job.max_tokens, expected);
                job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                    prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap();
                job.events.send(Ok(InferenceChunk::Finish {
                    finish_reason: InferenceFinishReason::Length,
                })).unwrap();
            });
            let body = json!({"model":MODEL,"messages":[{"role":"user","content":"Count."}],
                "max_tokens":requested});
            let response = app.oneshot(axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            worker.await.unwrap();
        }
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let body = json!({"model":MODEL,"messages":[{"role":"user","content":"Count."}],"max_tokens":0});
        let response = router(tx).oneshot(axum::http::Request::post("/v1/chat/completions")
            .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(rx.try_recv().is_err());
    }
    #[tokio::test]
    async fn thinking_defaults_high_and_honors_explicit_overrides() {
        for (options, score) in [
            (json!({}), Some(50)),
            (json!({"thinking":{"type":"enabled"}}), Some(50)),
            (json!({"reasoning_effort":"low"}), Some(25)),
            (json!({"reasoning_effort":"high"}), Some(50)),
            (json!({"reasoning_effort":"xhigh"}), Some(75)),
            (json!({"reasoning_effort":"max"}), Some(100)),
            (json!({"reasoning_effort":37}), Some(37)),
            (json!({"chat_template_kwargs":{"reasoning_effort":90}}), Some(90)),
            (json!({"reasoning_effort":"none"}), None),
            (json!({"thinking":{"type":"disabled"},"reasoning_effort":"max"}), None),
        ] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                if let Some(score) = score {
                    assert!(job.prompt.contains(&format!("Reasoning Effort: {score} (range 1-100")));
                    assert!(job.prompt.ends_with("<think>"));
                } else {
                    assert!(!job.prompt.contains("Reasoning Effort:"));
                    assert!(job.prompt.ends_with("</think>"));
                }
                job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                    prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap();
                job.events.send(Ok(InferenceChunk::Text {
                    content: if score.is_some() { "Compute. </think>4" } else { "4" }.into(),
                    content_tokens: 1,
                })).unwrap();
                job.events.send(Ok(InferenceChunk::Finish {
                    finish_reason: InferenceFinishReason::Stop,
                })).unwrap();
            });
            let mut body = json!({"model":MODEL,"messages":[{"role":"user","content":"2+2?"}],
                "max_tokens":16,"stream":false});
            body.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
            let request = axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
            let response = router(tx).oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["choices"][0]["message"]["content"], "4");
            if score.is_some() {
                assert_eq!(value["choices"][0]["message"]["reasoning_content"], "Compute. ");
            }
            worker.await.unwrap();
        }
    }
    #[tokio::test]
    async fn official_prompt_and_both_response_modes() {
        for streaming in [false, true] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                assert_eq!(job.prompt,"<｜begin▁of▁sentence｜><｜User｜>What is 2 + 2? Answer with just the number.<｜Assistant｜></think>");
                assert_eq!(job.max_tokens, 16);
                for event in [
                    InferenceChunk::Ready {
                        system_fingerprint: None,
                        prompt_usage: PromptUsage {
                            prompt_tokens: 18,
                            prompt_cache_hit_tokens: 0,
                        },
                    },
                    InferenceChunk::Text {
                        content: "4".into(),
                        content_tokens: 1,
                    },
                    InferenceChunk::Finish {
                        finish_reason: InferenceFinishReason::Stop,
                    },
                ] {
                    job.events.send(Ok(event)).unwrap();
                }
            });
            let response = router(tx).oneshot(request(streaming)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
                .await
                .unwrap();
            if streaming {
                let text = std::str::from_utf8(&body).unwrap();
                assert!(text.contains("\"content\":\"4\""));
                assert!(text.ends_with("data: [DONE]\n\n"));
            } else {
                let value: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(value["choices"][0]["message"]["content"], "4");
                assert_eq!(value["usage"]["prompt_tokens"], 18);
            }
            worker.await.unwrap();
        }
    }
    #[tokio::test]
    async fn admission_errors_preserve_status_and_cause_before_json_or_sse() {
        for streaming in [false, true] {
            for bad_request in [false, true] {
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    let message = "required parameter has incompatible value constraints: nx".to_string();
                    job.events.send(Err(if bad_request { NativeFailure::BadRequest(message) }
                        else { NativeFailure::Worker(message) })).unwrap();
                });
                let body = json!({"model":MODEL,"messages":[{"role":"user","content":"Call lookup."}],
                    "tools":[{"type":"function","function":{"name":"lookup","strict":true,
                        "parameters":{"type":"object","properties":{"nx":{"const":1}},"required":["nx"]}}}],
                    "tool_choice":"required","stream":streaming});
                let request = axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
                let response = router(tx).oneshot(request).await.unwrap();
                assert_eq!(response.status(), if bad_request { StatusCode::BAD_REQUEST }
                    else { StatusCode::INTERNAL_SERVER_ERROR });
                let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                let value: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(value["error"]["message"], "required parameter has incompatible value constraints: nx");
                worker.await.unwrap();
            }
        }
    }
    #[tokio::test]
    async fn request_retry_retains_429_before_and_after_ready_for_json_and_sse() {
        for streaming in [false, true] {
            for ready in [false, true] {
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    if ready { job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                        prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap(); }
                    job.events.send(Err(NativeFailure::Retry("decode lane full; retry the request".into()))).unwrap();
                });
                let response = router(tx).oneshot(request(streaming)).await.unwrap();
                assert_eq!(response.status(), if streaming && ready { StatusCode::OK } else { StatusCode::TOO_MANY_REQUESTS });
                if !(streaming && ready) { assert_eq!(response.headers()["retry-after"], "1"); }
                let body = axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                let value: Value = if streaming && ready { terminal_sse_error_type(&body, "rate_limit_error") } else { serde_json::from_slice(&body).unwrap() };
                assert_eq!(value["error"]["code"], "retry");
                assert_eq!(value["error"]["status"], 429);
                assert_eq!(value["error"]["type"], "rate_limit_error");
                worker.await.unwrap();
            }
        }
    }

    #[tokio::test]
    async fn late_worker_failure_is_not_replaced_by_required_tool_validation() {
        for streaming in [false, true] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                    prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap();
                job.events.send(Err(NativeFailure::Worker("late execution failure".into()))).unwrap();
            });
            let body = json!({"model":MODEL,"messages":[{"role":"user","content":"Call lookup."}],
                "tools":[{"type":"function","function":{"name":"lookup","strict":true,
                    "parameters":{"type":"object","properties":{"n":{"const":1}},"required":["n"]}}}],
                "tool_choice":"required","stream":streaming});
            let request = axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
            let response = router(tx).oneshot(request).await.unwrap();
            if streaming {
                assert_eq!(response.status(), StatusCode::OK);
                let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                assert_eq!(terminal_sse_error(&bytes)["error"]["message"], "late execution failure");
            } else {
                assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
                let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
                let value: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(value["error"]["message"], "late execution failure");
            }
        }
    }
    #[tokio::test]
    async fn late_worker_errors_and_disconnects_end_with_an_error_data_frame() {
        let escaped = "worker said \"failed\" \\\r\n\ndata: [DONE]\n\nevent: injected\0".to_owned();
        let oversized = format!("backend detail: {}END_OF_UNBOUNDED_DETAIL", "界\n\"\\".repeat(5000));
        for message in [None, Some(escaped), Some(oversized)] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker_message = message.clone();
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                    prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap();
                job.events.send(Ok(InferenceChunk::Text { content: "Partial output.".into(), content_tokens: 2 })).unwrap();
                if let Some(message) = worker_message {
                    job.events.send(Err(NativeFailure::Worker(message))).unwrap();
                }
                // Dropping the sender without Finish is also a worker failure.
            });
            let response = router(tx).oneshot(request(true)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["content-type"], "text/event-stream");
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            let error = terminal_sse_error(&bytes);
            let detail = error["error"]["message"].as_str().unwrap();
            match message {
                None => assert_eq!(detail, "native worker ended without completion"),
                Some(message) if message.chars().count() <= 512 => assert_eq!(detail, message),
                Some(_) => {
                    assert!(detail.starts_with("backend detail: "));
                    assert!(detail.ends_with("... (truncated)"));
                    assert!(detail.chars().count() < 530);
                    assert!(!detail.contains("END_OF_UNBOUNDED_DETAIL"));
                    assert!(bytes.len() < 8192, "error detail escaped beyond the response bound");
                }
            }
            worker.await.unwrap();
        }
    }
    #[tokio::test]
    async fn a_failed_stream_does_not_abort_a_sibling_stream() {
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(2);
        let worker = tokio::spawn(async move {
            let failed = rx.recv().await.unwrap();
            let healthy = rx.recv().await.unwrap();
            for job in [&failed, &healthy] {
                job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                    prompt_usage: PromptUsage { prompt_tokens: 1, prompt_cache_hit_tokens: 0 } })).unwrap();
            }
            failed.events.send(Err(NativeFailure::Worker("one request failed".into()))).unwrap();
            healthy.events.send(Ok(InferenceChunk::Text { content: "4".into(), content_tokens: 1 })).unwrap();
            healthy.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop })).unwrap();
        });
        let app = router(tx);
        let (failed, healthy) = tokio::join!(app.clone().oneshot(request(true)), app.oneshot(request(true)));
        let failed = axum::body::to_bytes(failed.unwrap().into_body(), 1 << 20);
        let healthy = axum::body::to_bytes(healthy.unwrap().into_body(), 1 << 20);
        let (failed, healthy) = tokio::join!(failed, healthy);
        assert_eq!(terminal_sse_error(&failed.unwrap())["error"]["message"], "one request failed");
        let healthy = String::from_utf8(healthy.unwrap().to_vec()).unwrap();
        assert!(healthy.contains("\"content\":\"4\""));
        assert!(healthy.ends_with("data: [DONE]\n\n"));
        assert!(!healthy.contains("\"error\""));
        worker.await.unwrap();
    }
    #[tokio::test]
    async fn worker_error_and_missing_finish_are_not_success() {
        for explicit_error in [false, true] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                if explicit_error {
                    job.events
                        .send(Err("execution failed".into()))
                        
                        .unwrap();
                }
            });
            let response = router(tx).oneshot(request(false)).await.unwrap();
            assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        }
    }

    #[tokio::test]
    async fn terminal_engine_health_returns_503_on_submit_and_inflight_pre_ready_while_healthy_error_stays_500() {
        let terminal_reason = "scheduler stopped: opening Spark rank 3 session: Connection refused";

        // (a) Submitting a request after terminal health is already recorded returns 503 with
        //     structured JSON carrying the recorded terminal health reason (both via router
        //     middleware and directly via `Submitter::submit`).
        {
            let failed = Arc::new(Mutex::new(Some(terminal_reason.to_owned())));
            let health_state = failed.clone();
            let mut profile = ModelProfile::default();
            profile.engine_health = Some(health::HealthWitness(Arc::new(move || {
                health_state.lock().unwrap().clone()
            })));
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(2);
            let app = router_for_model(
                tx.clone(),
                NativeLimits::default(),
                Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5),
                ConsoleHub::disabled(),
                profile.clone(),
            );
            for streaming in [false, true] {
                let response = app.clone().oneshot(request(streaming)).await.unwrap();
                assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
                let body: Value = serde_json::from_slice(
                    &axum::body::to_bytes(response.into_body(), 4096).await.unwrap(),
                )
                .unwrap();
                assert_eq!(body, json!({"status": "unavailable", "reason": terminal_reason}));
            }
            assert!(rx.try_recv().is_err(), "terminal health must reject before queueing");

            // Direct Submitter::submit check (covers races where terminal health is recorded
            // right after require_ready middleware passed).
            let submitter = Submitter {
                queue: tx,
                admission: admission::Admission::new(2, std::time::Duration::from_secs(5)),
                images: images::ImageDecoder::new(2),
                recorded_health: profile.engine_health.clone().unwrap(),
            };
            let built = build(
                &profile,
                NativeLimits::default(),
                &axum::http::HeaderMap::new(),
                json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "stream": true}),
            )
            .unwrap();
            let rejection = submitter.submit(&profile, built, None, false).await.err().unwrap();
            assert_eq!(rejection.status, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(rejection.message, terminal_reason);
            let response = rejection.into_response();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            let body: Value = serde_json::from_slice(
                &axum::body::to_bytes(response.into_body(), 4096).await.unwrap(),
            )
            .unwrap();
            assert_eq!(body, json!({"status": "unavailable", "reason": terminal_reason}));
        }

        // (b) An in-flight pre-Ready request whose worker stops with terminal health recorded
        //     returns 503 (never 500) for both explicit NativeFailure::Worker and channel drop
        //     (None), across both streaming and non-streaming requests.
        for streaming in [false, true] {
            for send_worker_error in [false, true] {
                let failed = Arc::new(Mutex::new(None::<String>));
                let health_state = failed.clone();
                let mut profile = ModelProfile::default();
                profile.engine_health = Some(health::HealthWitness(Arc::new(move || {
                    health_state.lock().unwrap().clone()
                })));
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(2);
                let worker_health = failed.clone();
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    // Simulate run_scheduler recording terminal health before draining/dropping.
                    *worker_health.lock().unwrap() = Some(terminal_reason.to_owned());
                    if send_worker_error {
                        let _ = job.events.send(Err(NativeFailure::Worker(
                            "serve loop stopped: opening Spark rank 3 session".into(),
                        )));
                    }
                    // Otherwise drop `job` and `rx` without sending Ready.
                });
                let app = router_for_model(
                    tx,
                    NativeLimits::default(),
                    Arc::new(Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(5),
                    ConsoleHub::disabled(),
                    profile,
                );
                let response = app.oneshot(request(streaming)).await.unwrap();
                assert_eq!(
                    response.status(),
                    StatusCode::SERVICE_UNAVAILABLE,
                    "streaming={streaming} send_worker_error={send_worker_error}"
                );
                let body: Value = serde_json::from_slice(
                    &axum::body::to_bytes(response.into_body(), 4096).await.unwrap(),
                )
                .unwrap();
                assert_eq!(body, json!({"status": "unavailable", "reason": terminal_reason}));
                worker.await.unwrap();
            }
        }

        // (c) Genuine unexpected internal worker errors while engine health is still healthy
        //     must still return 500 Internal Server Error (both explicit Worker error and drop).
        for streaming in [false, true] {
            for send_worker_error in [false, true] {
                let mut profile = ModelProfile::default();
                profile.engine_health = Some(health::HealthWitness(Arc::new(|| None)));
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(2);
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    if send_worker_error {
                        let _ = job.events.send(Err(NativeFailure::Worker(
                            "unexpected internal kernel error".into(),
                        )));
                    }
                });
                let app = router_for_model(
                    tx,
                    NativeLimits::default(),
                    Arc::new(Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(5),
                    ConsoleHub::disabled(),
                    profile,
                );
                let response = app.oneshot(request(streaming)).await.unwrap();
                assert_eq!(
                    response.status(),
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "healthy engine worker error must stay 500 (streaming={streaming} send_worker_error={send_worker_error})"
                );
                let body: Value = serde_json::from_slice(
                    &axum::body::to_bytes(response.into_body(), 4096).await.unwrap(),
                )
                .unwrap();
                let expected = if send_worker_error {
                    "unexpected internal kernel error"
                } else {
                    "native worker ended without completion"
                };
                assert_eq!(body["error"]["message"], expected);
                worker.await.unwrap();
            }
        }
    }

    #[tokio::test]
    async fn ignore_eos_and_min_tokens_reach_native_request_and_default_off() {
        for streaming in [false, true] {
            for (extra, max_tokens, expected_ignore, expected_min) in [
                (json!({"ignore_eos": true, "min_tokens": 200}), Some(200), true, 200usize),
                (json!({"ignore_eos": true, "min_tokens": 0}), Some(8), true, 0usize),
                (json!({"min_tokens": 64}), None, false, 64usize),
                (json!({"ignore_eos": null, "min_tokens": null}), Some(8), false, 0usize),
                (json!({}), Some(8), false, 0usize),
            ] {
                let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
                let worker = tokio::spawn(async move {
                    let job = rx.recv().await.unwrap();
                    assert_eq!(job.ignore_eos, expected_ignore);
                    assert_eq!(job.min_tokens, expected_min);
                    for event in [
                        InferenceChunk::Ready {
                            system_fingerprint: None,
                            prompt_usage: PromptUsage { prompt_tokens: 12, prompt_cache_hit_tokens: 0 },
                        },
                        InferenceChunk::Text { content: "ok".into(), content_tokens: 1 },
                        InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                    ] {
                        job.events.send(Ok(event)).unwrap();
                    }
                });
                let profile = ModelProfile::default();
                let app = router_for_model(
                    tx,
                    NativeLimits::default(),
                    Arc::new(Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(5),
                    ConsoleHub::disabled(),
                    profile,
                );
                let mut body = json!({
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "Hi"}],
                    "stream": streaming,
                });
                if let Some(max) = max_tokens {
                    body["max_tokens"] = json!(max);
                }
                if let Some(object) = body.as_object_mut() {
                    if let Some(extra) = extra.as_object() {
                        for (key, value) in extra {
                            object.insert(key.clone(), value.clone());
                        }
                    }
                }
                let response = app
                    .oneshot(
                        axum::http::Request::post("/v1/chat/completions")
                            .header("content-type", "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                let _ = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
                worker.await.unwrap();
            }
        }
    }

    #[tokio::test]
    async fn ignore_eos_and_min_tokens_reject_invalid_values() {
        let cases = [
            ("ignore_eos", json!("yes"), 8),
            ("ignore_eos", json!(1), 8),
            ("min_tokens", json!(-1), 8),
            ("min_tokens", json!(1.5), 8),
            ("min_tokens", json!("10"), 8),
            ("min_tokens", json!(true), 8),
            ("min_tokens", json!(9), 8),
            ("min_tokens", json!(200), 8),
        ];
        for (field, value, max_tokens) in cases {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let app = router_for_model(
                tx,
                NativeLimits::default(),
                Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5),
                ConsoleHub::disabled(),
                ModelProfile::default(),
            );
            let mut body = json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": max_tokens,
            });
            body[field] = value.clone();
            let response = app
                .oneshot(
                    axum::http::Request::post("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "{field}={value} max_tokens={max_tokens}"
            );
            assert!(rx.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn min_tokens_error_distinguishes_client_max_tokens_from_server_limit() {
        let limits = NativeLimits::new(262_144, 131_072).unwrap();
        let cases: &[(Option<u32>, usize, &str)] = &[
            (Some(8), 9, "min_tokens (9) cannot exceed max_tokens (8)"),
            (
                Some(200_000),
                200_000,
                "min_tokens (200000) exceeds server max_output_tokens limit (131072)",
            ),
            (
                None,
                200_000,
                "min_tokens (200000) exceeds server max_output_tokens limit (131072)",
            ),
            (
                Some(200_000),
                250_000,
                "min_tokens (250000) cannot exceed max_tokens (200000)",
            ),
        ];
        for &(max_tokens, min_tokens, expected) in cases {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let app = router_for_model(
                tx,
                limits,
                Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5),
                ConsoleHub::disabled(),
                ModelProfile::default(),
            );
            let mut body = json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hi"}],
                "min_tokens": min_tokens,
            });
            if let Some(max) = max_tokens {
                body["max_tokens"] = json!(max);
            }
            let response = app
                .oneshot(
                    axum::http::Request::post("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            let text = String::from_utf8(bytes.to_vec()).unwrap();
            assert!(text.contains(expected), "expected `{expected}` in `{text}`");
            assert!(rx.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn chat_completions_skips_client_stop_below_min_tokens_then_stops_at_or_above() {
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let worker = tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            assert_eq!(job.min_tokens, 3);
            assert!(job.ignore_eos);
            for event in [
                InferenceChunk::Ready {
                    system_fingerprint: None,
                    prompt_usage: PromptUsage { prompt_tokens: 4, prompt_cache_hit_tokens: 0 },
                },
                InferenceChunk::Text { content: "STOP".into(), content_tokens: 1 },
                InferenceChunk::Text { content: " one ".into(), content_tokens: 1 },
                InferenceChunk::Text { content: "STOP".into(), content_tokens: 1 },
                InferenceChunk::Text { content: " two ".into(), content_tokens: 1 },
                InferenceChunk::Text { content: "STOP".into(), content_tokens: 1 },
                InferenceChunk::Text { content: " ignored".into(), content_tokens: 1 },
                InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length },
            ] {
                let _ = job.events.send(Ok(event));
            }
        });
        let app = router_for_model(
            tx,
            NativeLimits::default(),
            Arc::new(Mutex::new(Value::Null)),
            std::time::Duration::from_secs(5),
            ConsoleHub::disabled(),
            ModelProfile::default(),
        );
        let body = json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"type": "disabled"},
            "max_tokens": 16,
            "min_tokens": 3,
            "ignore_eos": true,
            "stop": ["STOP"],
        });
        let response = app
            .oneshot(
                axum::http::Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let payload: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(payload["choices"][0]["message"]["content"], "STOP one STOP two ");
        assert_eq!(payload["choices"][0]["finish_reason"], "stop");
        worker.await.unwrap();
    }

    #[tokio::test]
    async fn structured_response_format_rejects_min_tokens_and_ignore_eos_while_text_succeeds() {
        let json_object = json!({"type": "json_object"});
        let json_schema = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}},
                    "required": ["a"],
                    "additionalProperties": false
                }
            }
        });
        let regex_fmt = json!({"type": "regex", "regex": "[a-z]+"});

        // 1. Structured response_format + min_tokens > 0 or ignore_eos: true -> 400 Bad Request.
        for (format, extra) in [
            (&json_object, json!({"min_tokens": 50})),
            (&json_schema, json!({"min_tokens": 50})),
            (&regex_fmt, json!({"min_tokens": 10})),
            (&json_object, json!({"ignore_eos": true})),
            (&json_schema, json!({"ignore_eos": true})),
            (&regex_fmt, json!({"ignore_eos": true})),
            (&json_object, json!({"ignore_eos": true, "min_tokens": 50})),
        ] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let app = router_for_model(
                tx,
                NativeLimits::default(),
                Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5),
                ConsoleHub::disabled(),
                ModelProfile::default(),
            );
            let mut body = json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "Return JSON."}],
                "thinking": {"type": "disabled"},
                "max_tokens": 64,
                "response_format": format,
            });
            for (k, v) in extra.as_object().unwrap() {
                body[k] = v.clone();
            }
            let response = app
                .oneshot(
                    axum::http::Request::post("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            let text = String::from_utf8(bytes.to_vec()).unwrap();
            assert!(
                text.contains("structured response_format cannot be combined with min_tokens or ignore_eos"),
                "unexpected error body: {text}"
            );
            assert!(rx.try_recv().is_err(), "rejected request must not reach worker");
        }

        // 2. response_format: {type: "text"} + min_tokens / ignore_eos still succeeds normally.
        for (extra, expected_ignore, expected_min) in [
            (json!({"min_tokens": 12}), false, 12usize),
            (json!({"ignore_eos": true}), true, 0usize),
            (json!({"ignore_eos": true, "min_tokens": 12}), true, 12usize),
        ] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                assert_eq!(job.ignore_eos, expected_ignore);
                assert_eq!(job.min_tokens, expected_min);
                for event in [
                    InferenceChunk::Ready {
                        system_fingerprint: None,
                        prompt_usage: PromptUsage { prompt_tokens: 4, prompt_cache_hit_tokens: 0 },
                    },
                    InferenceChunk::Text { content: "plain".into(), content_tokens: 1 },
                    InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length },
                ] {
                    job.events.send(Ok(event)).unwrap();
                }
            });
            let app = router_for_model(
                tx,
                NativeLimits::default(),
                Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5),
                ConsoleHub::disabled(),
                ModelProfile::default(),
            );
            let mut body = json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hi"}],
                "thinking": {"type": "disabled"},
                "max_tokens": 32,
                "response_format": {"type": "text"},
            });
            for (k, v) in extra.as_object().unwrap() {
                body[k] = v.clone();
            }
            let response = app
                .oneshot(
                    axum::http::Request::post("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{body}");
            worker.await.unwrap();
        }

        // 3. Normal structured output (min_tokens=0, ignore_eos=false) still validates via
        //    CompletionValidator: valid JSON succeeds, corrupted JSON fails with 500.
        for (output, expected_status) in [
            ("{\"a\":1}", StatusCode::OK),
            ("{\"a\":1} trailing", StatusCode::INTERNAL_SERVER_ERROR),
        ] {
            let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
            let output_owned = output.to_owned();
            let worker = tokio::spawn(async move {
                let job = rx.recv().await.unwrap();
                assert!(!job.ignore_eos);
                assert_eq!(job.min_tokens, 0);
                for event in [
                    InferenceChunk::Ready {
                        system_fingerprint: None,
                        prompt_usage: PromptUsage { prompt_tokens: 4, prompt_cache_hit_tokens: 0 },
                    },
                    InferenceChunk::Text { content: output_owned, content_tokens: 5 },
                    InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop },
                ] {
                    let _ = job.events.send(Ok(event));
                }
            });
            let app = router_for_model(
                tx,
                NativeLimits::default(),
                Arc::new(Mutex::new(Value::Null)),
                std::time::Duration::from_secs(5),
                ConsoleHub::disabled(),
                ModelProfile::default(),
            );
            let body = json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "Return JSON."}],
                "thinking": {"type": "disabled"},
                "max_tokens": 32,
                "min_tokens": 0,
                "ignore_eos": false,
                "response_format": json_object,
            });
            let response = app
                .oneshot(
                    axum::http::Request::post("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), expected_status, "output={output}");
            worker.await.unwrap();
        }
    }
}
