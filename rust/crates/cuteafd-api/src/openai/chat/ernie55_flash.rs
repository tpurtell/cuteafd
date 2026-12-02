//! ERNIE 5.5 chatv2p3, text-only qualification. The released checkpoint ships
//! a source-aware Python renderer, not a Jinja template. This native adapter
//! accepts its pinned text protocol, with no Python in serving.
use anyhow::{ensure, Context, Result};
use cuteafd_loader::{LiteralSpans, LiteralTokens};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{path::Path, sync::Arc};
use super::glm5::{GlmThinking, GlmStop, TextParser};
use deepseek_recipe::stream::OutputChunk;

const MASK: &str = "<|ERNIE_MASK|>";
const START: &str = "<|ernie:im_start|>";
const END: &str = "<|ernie:im_end|>";
const THINK: &str = "<ernie:think>";
const THINK_END: &str = "</ernie:think>";
const CALL: &str = "<ernie:tool_call>";
const CALL_END: &str = "</ernie:tool_call>";

/// Verified source closure of the implemented rendering contract. Changing
/// checkpoint encoding requires fresh CPU token parity, not a fallback template.
const SOURCES: &[(&str, &str)] = &[
    ("encoding_ernie.py", "0b353d1eb330574cab7704c7a09323fefb0b1b0b594db151f96b67848e3d1912"),
    ("tokenization_ernie.py", "50dde281b9913278cee68ba587398ebb500343447687f67e4ffe06df83098ec2"),
    ("decoding_ernie.py", "0ff13c80fcc8c10237c259d8bcd04e7b854ee940605bd84421c9eb89e7092b97"),
    ("tokenizer.json", "20e7c81f36fdfb90db664583fc6426d5c2ac6d6bcaf631c910941a8d8f30f2d9"),
    ("tokenizer_config.json", "3643352cfb6ea8efbd6dd2b1240570e0527ea31c36bc17f8bfdee6970fd1384b"),
    ("generation_config.json", "094c1db050f9ed46b7f54628b5bffea633a65ee1a50a6ba292e6c005278d956e"),
];

#[derive(Debug)]
pub struct ErnieEncoding {
    eos: Vec<u32>,
    think_close: u32,
    /// `<ernie:tool_call>`, `</ernie:tool_call>`: end the turn when no tools are declared.
    tool_call: [u32; 2],
    literal_tokens: Arc<LiteralTokens>,
}

impl ErnieEncoding {
    pub fn from_snapshot(snapshot: &Path) -> Result<Self> {
        for &(name, digest) in SOURCES {
            let bytes = std::fs::read(snapshot.join(name))
                .with_context(|| format!("reading ERNIE chat source {name}"))?;
            ensure!(format!("{:x}", Sha256::digest(bytes)) == digest,
                "ERNIE chat source {name} differs from the verified renderer/tokenizer");
        }
        let generation: Value = serde_json::from_slice(&std::fs::read(snapshot.join("generation_config.json"))?)?;
        let eos: Vec<u32> = serde_json::from_value(generation["eos_token_id"].clone())?;
        let tokenizer: Value = serde_json::from_slice(&std::fs::read(snapshot.join("tokenizer.json"))?)?;
        let added = tokenizer["added_tokens"].as_array().context("ERNIE added-token vocabulary")?;
        ensure!(added.iter().all(|t| ["single_word", "lstrip", "rstrip", "normalized"].iter()
            .all(|key| t[*key].as_bool() == Some(false))), "ERNIE added-token rules must be literal");
        let id = |spelling: &str| -> Result<u32> {
            let id = added.iter().find(|t| t["content"] == spelling).and_then(|t| t["id"].as_u64())
                .with_context(|| format!("ERNIE lacks {spelling}"))?;
            Ok(u32::try_from(id)?)
        };
        ensure!(eos == [id(MASK)?, id(END)?] && eos == [2, 8], "ERNIE EOS contract");
        let think_close = id(THINK_END)?;
        let tool_call = [id(CALL)?, id(CALL_END)?];
        Ok(Self { eos, think_close, tool_call, literal_tokens: Arc::new(LiteralTokens::new(
            added.iter().filter_map(|t| t["content"].as_str().map(str::to_owned)))) })
    }

    pub fn eos_token_ids(&self) -> Vec<u32> { self.eos.clone() }

    /// Token ids that end generation: EOS, and the tool-call markers when the
    /// request declares no tools (text-only ERNIE always refuses tools).
    pub fn stop_token_ids(&self, tools_declared: bool) -> Vec<u32> {
        stop_token_ids(&self.eos, self.tool_call, tools_declared)
    }
    pub fn think_close_token_id(&self) -> u32 { self.think_close }

    /// The ordinary BPE run is uninterrupted by renderer boundaries, even if
    /// caller text contains an added-token spelling. Only actual control
    /// tokens introduced by the renderer split a run. Shared encode_prompt
    /// encodes these whole literal ranges with added-token matching disabled.
    pub fn render(&self, body: &Value, thinking: &GlmThinking) -> std::result::Result<(String, LiteralSpans), String> {
        let segments = render_segments(body, thinking)?;
        Ok(segments.prompt(self.literal_tokens.as_ref()))
    }
}

/// Only the qualified text-message surface is accepted. Do not substitute a
/// tool syntax, media template, schema instruction or continuation.
pub(crate) fn validate_text_request(body: &Value) -> std::result::Result<(), String> {
    let refuse = |what: &str| Err(format!("ERNIE text chat does not support {what}"));
    if let Some(tools) = body.get("tools").filter(|v| !v.is_null()) {
        if !tools.as_array().is_some_and(Vec::is_empty) { return refuse("tools"); }
    }
    for key in ["functions", "function_call"] {
        if body.get(key).is_some_and(|v| !v.is_null()) { return refuse(key); }
    }
    if let Some(choice) = body.get("tool_choice").filter(|v| !v.is_null()) {
        if !matches!(choice.as_str(), Some("none" | "auto")) { return refuse("tool choice"); }
    }
    if let Some(format) = body.get("response_format").filter(|v| !v.is_null()) {
        if format["type"] != "text" { return refuse("structured response format"); }
    }
    let kwargs = body.get("chat_template_kwargs").filter(|v| !v.is_null());
    if kwargs.is_some_and(|v| !v.as_object().is_some_and(|fields|
        fields.keys().all(|k| matches!(k.as_str(), "enable_thinking" | "reasoning_effort")))) {
        return refuse("chat template overrides");
    }
    for key in ["continue_final_message", "system_settings", "agent_storage", "examples", "options",
        "chat_template", "clear_thinking"] {
        if body.get(key).is_some_and(|v| !v.is_null() && v != false) { return refuse(key); }
    }
    let messages = body["messages"].as_array().filter(|m| !m.is_empty())
        .ok_or("ERNIE messages must be a nonempty array")?;
    for message in messages {
        if !matches!(message["role"].as_str(), Some("system" | "user" | "assistant")) {
            return refuse("message role");
        }
        if message.get("tool_calls").is_some_and(|v| !v.is_null() && !v.as_array().is_some_and(Vec::is_empty))
            || message.get("tool_call_id").is_some_and(|v| !v.is_null()) {
            return refuse("tool history");
        }
        text_content(&message["content"])?;
    }
    Ok(())
}

pub(crate) fn thinking(body: &Value) -> std::result::Result<GlmThinking, String> {
    // Do not inherit GLM's lowercasing or its "none" effort alias. The
    // checkpoint's effort vocabulary is exactly low/medium/high; use an
    // explicit thinking switch to disable reasoning. Even an off request
    // refuses an invalid explicit effort rather than silently normalizing it.
    let effort = body.get("reasoning_effort").filter(|v| !v.is_null())
        .or_else(|| body.get("chat_template_kwargs").and_then(|v| v.get("reasoning_effort")).filter(|v| !v.is_null()))
        .map(|v| v.as_str().filter(|effort| matches!(*effort, "low" | "medium" | "high"))
            .ok_or("ERNIE reasoning_effort must be exactly low, medium or high (use an explicit thinking switch to disable)"))
        .transpose()?.unwrap_or("high");
    let enabled = super::glm5::resolve_thinking(body)?;
    Ok(GlmThinking { enabled, effort: enabled.then(|| effort.to_owned()) })
}

fn text_content(value: &Value) -> std::result::Result<String, String> {
    match value {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => {
            let mut text = String::new();
            for part in parts {
                if part["type"] != "text" { return Err("ERNIE text chat refuses non-text content".into()); }
                text.push_str(part["text"].as_str().ok_or("ERNIE text block needs a string")?);
            }
            Ok(text)
        }
        _ => Err("ERNIE message content must be text".into()),
    }
}

#[derive(Debug, Default)]
struct Segments(Vec<(String, bool)>);

impl Segments {
    fn append(&mut self, text: &str, control: bool) {
        if text.is_empty() { return; }
        if let Some((last, _)) = self.0.last_mut().filter(|(_, kind)| *kind == control) {
            last.push_str(text);
        } else {
            self.0.push((text.into(), control));
        }
    }
    fn ctrl(&mut self, text: &str) { self.append(text, true); }
    fn literal(&mut self, text: &str) { self.append(text, false); }
    #[cfg(test)]
    fn text(&self) -> String { self.0.iter().map(|(text, _)| text.as_str()).collect() }

    fn prompt(self, tokens: &LiteralTokens) -> (String, LiteralSpans) {
        let mut prompt = String::new();
        let mut spans = Vec::new();
        let mut ordinary = 0;
        for (text, control) in self.0 {
            let offset = prompt.len();
            if control {
                for marker in tokens.spans(&text, false) {
                    let start = offset + marker.start;
                    if ordinary < start { spans.push(ordinary..start); }
                    ordinary = offset + marker.end;
                }
            }
            prompt.push_str(&text);
        }
        if ordinary < prompt.len() { spans.push(ordinary..prompt.len()); }
        (prompt, spans)
    }
}

fn render_segments(body: &Value, thinking: &GlmThinking) -> std::result::Result<Segments, String> {
    validate_text_request(body)?;
    let messages = body["messages"].as_array().expect("validated");
    let mut out = Segments::default();
    out.ctrl(MASK);
    out.ctrl(START);
    out.ctrl("system\n");
    if messages[0]["role"] == "system" {
        out.ctrl("<ernie:system_setting>");
        if messages[0]["content"].is_string() || messages[0]["content"].is_array() {
            out.ctrl("\n");
            out.literal(&text_content(&messages[0]["content"])?);
        }
        out.ctrl("\n</ernie:system_setting>\n");
    }
    out.ctrl("<ernie:global_setting>");
    if thinking.enabled {
        let effort = thinking.effort.as_deref().unwrap_or("high");
        if !matches!(effort, "low" | "medium" | "high") { return Err("ERNIE invalid reasoning effort".into()); }
        out.ctrl("\nreasoning_effort=");
        out.literal(effort);
    }
    out.ctrl("\n</ernie:global_setting>");
    out.ctrl(END);
    out.ctrl("\n");

    let first = usize::from(messages[0]["role"] == "system");
    for (index, message) in messages.iter().enumerate().skip(first) {
        let role = message["role"].as_str().expect("validated");
        let content = text_content(&message["content"])?;
        out.ctrl(START);
        out.ctrl(role);
        out.ctrl("\n");
        if role == "assistant" {
            let explicit = message["thoughts"].as_str().or_else(|| message["reasoning_content"].as_str());
            let (reasoning, content) = if let Some(reasoning) = explicit { (reasoning, content.as_str()) }
                else if let Some(first) = content.find(THINK_END) {
                    let start = content[..first].rfind(THINK).map_or(0, |i| i + THINK.len());
                    let last = content.rfind(THINK_END).expect("first present") + THINK_END.len();
                    (&content[start..first], &content[last..])
                } else { ("", content.as_str()) };
            out.ctrl(THINK);
            if thinking.enabled && !reasoning.trim_matches(|c: char| c.is_whitespace() || matches!(c, '\u{001c}'..='\u{001f}')).is_empty() { out.literal(reasoning); }
            out.ctrl(THINK_END);
            out.literal(content);
        } else {
            out.literal(&content);
        }
        out.ctrl(END);
        // Official renderer strips only outer newlines of the message block.
        if index + 1 != messages.len() { out.ctrl("\n"); }
    }
    out.ctrl("\n");
    out.ctrl(START);
    out.ctrl("assistant\n");
    out.ctrl(THINK);
    if !thinking.enabled { out.ctrl(THINK_END); }
    Ok(out)
}

/// Incremental text protocol parser. The shared engine emits text chunks, so
/// generated marker-looking strings have the same interpretation as the
/// checkpoint's official string-completion parser (ID-source-preserving
/// completion parsing is not claimed). Stop sequences apply to visible text.
/// EOS markers received in reasoning are errors; if the engine strips EOS,
/// a terminal reasoning-only string is indistinguishable from truncation at
/// this text-parser boundary and is returned as incomplete reasoning.
pub struct ErnieOutputParser {
    reasoning: bool,
    pending: String,
    stops: Vec<String>,
    stop: Option<GlmStop>,
    error: Option<String>,
}

impl ErnieOutputParser {
    pub fn new(thinking: bool, mut stops: Vec<String>) -> Self {
        stops.retain(|s| !s.is_empty());
        Self { reasoning: thinking, pending: String::new(), stops, stop: None, error: None }
    }

    fn emit(&self, text: String, out: &mut Vec<OutputChunk>) {
        if text.is_empty() { return; }
        out.push(if self.reasoning { OutputChunk::Reasoning { content: text } }
            else { OutputChunk::Raw { content: text } });
    }

    fn drain(&mut self, finish: bool) -> Vec<OutputChunk> {
        use super::stream_args::held_prefix;
        let mut out = Vec::new();
        while !self.pending.is_empty() && self.stop.is_none() && self.error.is_none() {
            let markers = [THINK_END, THINK, END, MASK, START, CALL, CALL_END];
            let stops = if self.reasoning { &[][..] } else { self.stops.as_slice() };
            let found = markers.iter().copied().map(|m| (m, false))
                .chain(stops.iter().map(|s| (s.as_str(), true)))
                .filter_map(|(marker, client)| self.pending.find(marker).map(|first| (first, marker, client)))
                .min_by_key(|(at, _, _)| *at)
                .map(|(first, marker, client)| (first, marker.to_owned(), client));
            if let Some((first, marker, client)) = found {
                let text: String = self.pending.drain(..first).collect();
                self.emit(text, &mut out);
                self.pending.drain(..marker.len());
                if client {
                    self.stop = Some(GlmStop::Sequence(marker));
                } else if self.reasoning && marker == THINK_END {
                    self.reasoning = false;
                } else if !self.reasoning && matches!(marker.as_str(), END | MASK) {
                    self.stop = Some(GlmStop::Marker(marker));
                    if !self.pending.trim().is_empty() {
                        self.error = Some("ERNIE unexpected text after assistant end".into());
                    }
                } else if matches!(marker.as_str(), CALL | CALL_END) {
                    // Text-only serving policy, not tool-decoding parity: tools
                    // are refused on input, so a generated call marker ends the
                    // turn as a plain stop. Text before it is kept; the marker
                    // and everything after it are dropped, never parsed or sent
                    // as tool_calls.
                    self.stop = Some(GlmStop::Marker(marker));
                    self.pending.clear();
                } else {
                    self.error = Some(format!("ERNIE unexpected generated protocol marker {marker}"));
                }
                continue;
            }
            let held = if finish { 0 } else {
                markers.iter().copied().chain(stops.iter().map(String::as_str))
                    .map(|marker| held_prefix(&self.pending, marker)).max().unwrap_or(0)
            };
            let bytes = self.pending.len() - held;
            if bytes == 0 { break; }
            let text: String = self.pending.drain(..bytes).collect();
            self.emit(text, &mut out);
        }
        out
    }
}

fn stop_token_ids(eos: &[u32], tool_call: [u32; 2], tools_declared: bool) -> Vec<u32> {
    let mut ids = eos.to_vec();
    if !tools_declared { ids.extend(tool_call); }
    ids.sort_unstable();
    ids.dedup();
    ids
}

impl TextParser for ErnieOutputParser {
    fn push(&mut self, text: &str) -> Vec<OutputChunk> {
        if self.stop.is_some() || self.error.is_some() { return vec![]; }
        self.pending.push_str(text);
        self.drain(false)
    }
    fn finish(&mut self) -> Vec<OutputChunk> { self.drain(true) }
    fn stop(&self) -> Option<&GlmStop> { self.stop.as_ref() }
    fn tool_calls(&self) -> usize { 0 }
    fn error(&self) -> Option<String> { self.error.clone() }
}

#[cfg(test)]
mod tests;
