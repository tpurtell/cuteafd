//! ERNIE 5.5 chatv2p3. The checkpoint ships a source-aware Python renderer
//! (`encoding_ernie.py`) and completion parser (`decoding_ernie.py`), not a
//! Jinja template. This native adapter implements their protocol, including
//! tools, tool results and tool calls, with no Python in serving. Startup checks
//! the checkpoint structurally: protocol spellings in the shipped renderer and
//! parser, the added-token vocabulary and the EOS contract.
pub mod parser;

use anyhow::{ensure, Context, Result};
use cuteafd_loader::{LiteralSpans, LiteralTokens};
use serde_json::Value;
use std::{path::Path, sync::Arc};
use super::glm5::GlmThinking;
pub use parser::{ErnieOutputParser, ErnieParserOptions};

const MASK: &str = "<|ERNIE_MASK|>";
const START: &str = "<|ernie:im_start|>";
const END: &str = "<|ernie:im_end|>";
const THINK: &str = "<ernie:think>";
const THINK_END: &str = "</ernie:think>";
const CALL: &str = "<ernie:tool_call>";
const CALL_END: &str = "</ernie:tool_call>";
const OUTPUT: &str = "<ernie:tool_output>";
const OUTPUT_END: &str = "</ernie:tool_output>";
const SYSTEM_SETTING: [&str; 2] = ["<ernie:system_setting>", "</ernie:system_setting>"];
const GLOBAL_SETTING: [&str; 2] = ["<ernie:global_setting>", "</ernie:global_setting>"];
const TOOL_LIST: [&str; 2] = ["<ernie:tool_list>", "</ernie:tool_list>"];
const INVOKE: &str = "<invoke name=\"";
const PARAMETER: &str = "<parameter name=\"";
const PARAMETER_END: &str = "</parameter>";
const INVOKE_END: &str = "</invoke>";

/// Every control token the renderer emits and the parser reads: each must be
/// one distinct literal added token.
const CONTROLS: [&str; 15] = [MASK, START, END, THINK, THINK_END, CALL, CALL_END, OUTPUT, OUTPUT_END,
    SYSTEM_SETTING[0], SYSTEM_SETTING[1], GLOBAL_SETTING[0], GLOBAL_SETTING[1], TOOL_LIST[0], TOOL_LIST[1]];

/// Constants the native port shares with the shipped renderer, by name.
const RENDERER_CONSTANTS: [(&str, &str); 9] = [("MASK", MASK), ("START", START), ("END", END), ("THINK", THINK),
    ("THINK_END", THINK_END), ("CALL", CALL), ("CALL_END", CALL_END), ("OUTPUT", OUTPUT), ("OUTPUT_END", OUTPUT_END)];
/// The shipped parser's call grammar (`decoding_ernie.py`), verbatim.
const PARSER_PATTERNS: [&str; 2] = [r#"<invoke\s+name="([^"]+)">"#, r#"<parameter\s+name="([^"]+)">"#];

#[derive(Debug)]
pub struct ErnieEncoding {
    eos: Vec<u32>,
    think_close: u32,
    /// `<ernie:tool_call>`, `</ernie:tool_call>`: end the turn when no tools are declared.
    tool_call: [u32; 2],
    literal_tokens: Arc<LiteralTokens>,
}

impl ErnieEncoding {
    /// Validate the checkpoint's own files structurally, as other families
    /// compile their template: the renderer's protocol spellings and effort
    /// vocabulary, the parser's call grammar, the tokenizer class and its
    /// literal added tokens, and the generation EOS pair.
    pub fn from_snapshot(snapshot: &Path) -> Result<Self> {
        let text = |name: &str| std::fs::read_to_string(snapshot.join(name))
            .with_context(|| format!("reading ERNIE {name}"));
        let json = |name: &str| -> Result<Value> {
            serde_json::from_str(&text(name)?).with_context(|| format!("parsing ERNIE {name}"))
        };
        let config = json("tokenizer_config.json")?;
        ensure!(config["tokenizer_class"] == "ErnieChatTokenizer", "ERNIE tokenizer class must be ErnieChatTokenizer");
        ensure!(config.get("chat_template").is_none() && !snapshot.join("chat_template.jinja").exists(),
            "ERNIE checkpoint carries a Jinja chat template; this adapter implements its Python renderer protocol");
        ensure!(config["eos_token"] == END, "ERNIE tokenizer eos_token must be {END}");
        let renderer = text("encoding_ernie.py")?;
        for (name, spelling) in RENDERER_CONSTANTS {
            ensure!(python_constant(&renderer, name) == Some(spelling),
                "ERNIE renderer {name} differs from the implemented protocol ({spelling})");
        }
        ensure!(python_constant(&renderer, "REASONING_EFFORTS") == Some(r#"("low", "medium", "high")"#),
            "ERNIE renderer reasoning efforts differ from low/medium/high");
        let decoder = text("decoding_ernie.py")?;
        for pattern in PARSER_PATTERNS {
            ensure!(decoder.contains(pattern), "ERNIE parser call grammar differs ({pattern})");
        }
        let tokenizer = json("tokenizer.json")?;
        let added = tokenizer["added_tokens"].as_array().context("ERNIE added-token vocabulary")?;
        for key in ["bos_token", "pad_token"] {
            let spelling = config[key].as_str().with_context(|| format!("ERNIE tokenizer {key}"))?;
            ensure!(added.iter().any(|t| t["content"] == spelling), "ERNIE tokenizer lacks its {key} {spelling}");
        }
        Self::new(added, &json("generation_config.json")?["eos_token_id"])
    }

    /// From the tokenizer's added tokens and the generation EOS ids.
    pub(crate) fn new(added: &[Value], eos: &Value) -> Result<Self> {
        ensure!(added.iter().all(|t| ["single_word", "lstrip", "rstrip", "normalized"].iter()
            .all(|key| t[*key].as_bool() == Some(false))), "ERNIE added-token rules must be literal");
        let id = |spelling: &str| -> Result<u32> {
            let id = added.iter().find(|t| t["content"] == spelling).and_then(|t| t["id"].as_u64())
                .with_context(|| format!("ERNIE lacks {spelling}"))?;
            Ok(u32::try_from(id)?)
        };
        let mut ids = CONTROLS.iter().map(|marker| id(marker)).collect::<Result<Vec<_>>>()?;
        for marker in CONTROLS {
            ensure!(added.iter().filter(|t| t["content"] == marker).count() == 1, "ERNIE declares {marker} more than once");
        }
        ids.sort_unstable();
        ids.dedup();
        ensure!(ids.len() == CONTROLS.len(), "ERNIE control tokens must have distinct ids");
        let eos: Vec<u32> = serde_json::from_value(eos.clone()).context("ERNIE eos_token_id list")?;
        ensure!(eos == [id(MASK)?, id(END)?], "ERNIE generation EOS must be [{MASK}, {END}]");
        let think_close = id(THINK_END)?;
        let tool_call = [id(CALL)?, id(CALL_END)?];
        Ok(Self { eos, think_close, tool_call, literal_tokens: Arc::new(LiteralTokens::new(
            added.iter().filter_map(|t| t["content"].as_str().map(str::to_owned)))) })
    }

    pub fn eos_token_ids(&self) -> Vec<u32> { self.eos.clone() }

    /// Token ids that end generation: EOS, and the tool-call markers when the
    /// request declares no tools.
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

/// `NAME = <value>` at the start of a line of the shipped renderer, with
/// string quotes removed.
fn python_constant<'a>(source: &'a str, name: &str) -> Option<&'a str> {
    source.lines().find_map(|line| line.strip_prefix(name)?.trim_start().strip_prefix('=').map(str::trim))
        .map(|value| value.strip_prefix('"').and_then(|v| v.strip_suffix('"')).unwrap_or(value))
}

/// Chat Completions `developer` is ERNIE's `system` role (leading: the system
/// setting; later: a system turn). Then validate the qualified surface.
pub(crate) fn prepare_request(body: &mut Value) -> std::result::Result<(), String> {
    for message in body.get_mut("messages").and_then(Value::as_array_mut).into_iter().flatten() {
        if message["role"] == "developer" { message["role"] = "system".into(); }
    }
    validate_request(body)
}

/// The renderer surface this adapter implements. Media (no execution owner),
/// legacy functions, continuation and ERNIE-only system extras are refused.
pub(crate) fn validate_request(body: &Value) -> std::result::Result<(), String> {
    let refuse = |what: &str| Err(format!("ERNIE chat does not support {what}"));
    if let Some(tools) = body.get("tools").filter(|v| !v.is_null()) {
        if !tools.as_array().is_some_and(|tools| tools.iter().all(Value::is_object)) {
            return Err("ERNIE tools must be a list of tool schema objects".into());
        }
    }
    for key in ["functions", "function_call"] {
        if body.get(key).is_some_and(|v| !v.is_null()) { return refuse(key); }
    }
    if let Some(parallel) = body.get("parallel_tool_calls").filter(|v| !v.is_null()) {
        if !parallel.is_boolean() { return Err("parallel_tool_calls must be boolean".into()); }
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
        let role = message["role"].as_str();
        if !matches!(role, Some("system" | "user" | "assistant" | "tool")) { return refuse("message role"); }
        if let Some(calls) = message.get("tool_calls").filter(|v| !v.is_null()) {
            if role != Some("assistant") { return refuse("tool calls outside assistant messages"); }
            for call in calls.as_array().ok_or("ERNIE tool_calls must be an array")? {
                arguments(call)?;
            }
        }
        if message.get("tool_call_id").is_some_and(|v| !v.is_null()) && role != Some("tool") {
            return refuse("tool_call_id outside tool messages");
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
                if part["type"] != "text" { return Err("ERNIE chat refuses non-text content".into()); }
                text.push_str(part["text"].as_str().ok_or("ERNIE text block needs a string")?);
            }
            Ok(text)
        }
        _ => Err("ERNIE message content must be text".into()),
    }
}

/// A historical call's name and argument object (`function` or the call
/// itself; arguments as a JSON object or its JSON string), as the renderer
/// reads them.
fn arguments(call: &Value) -> std::result::Result<(&str, serde_json::Map<String, Value>), String> {
    let function = call.get("function").filter(|f| !f.is_null()).unwrap_or(call);
    let name = function["name"].as_str().ok_or("ERNIE tool call needs a string function name")?;
    let arguments = match &function["arguments"] {
        Value::String(text) => serde_json::from_str::<Value>(text)
            .map_err(|error| format!("ERNIE tool call arguments are not JSON: {error}"))?,
        value => value.clone(),
    };
    match arguments {
        Value::Object(arguments) => Ok((name, arguments)),
        _ => Err("ERNIE tool call arguments must be a JSON object or its JSON string".into()),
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
    fn extend(&mut self, other: Segments) {
        for (text, control) in other.0 { self.append(&text, control); }
    }
    #[cfg(test)]
    fn text(&self) -> String { self.0.iter().map(|(text, _)| text.as_str()).collect() }

    /// The renderer's `_strip_newlines`: outer newlines of the whole run.
    fn strip_newlines(mut self) -> Self {
        while let Some((text, _)) = self.0.first_mut() {
            let kept = text.trim_start_matches('\n').len();
            text.drain(..text.len() - kept);
            if !text.is_empty() { break; }
            self.0.remove(0);
        }
        while let Some((text, _)) = self.0.last_mut() {
            text.truncate(text.trim_end_matches('\n').len());
            if !text.is_empty() { break; }
            self.0.pop();
        }
        self
    }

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
    validate_request(body)?;
    let messages = body["messages"].as_array().expect("validated");
    let tools = body["tools"].as_array().map(Vec::as_slice).unwrap_or_default();
    let mut out = Segments::default();
    out.ctrl(MASK);
    out.ctrl(START);
    out.ctrl("system\n");
    if messages[0]["role"] == "system" {
        out.ctrl(SYSTEM_SETTING[0]);
        if messages[0]["content"].is_string() || messages[0]["content"].is_array() {
            out.ctrl("\n");
            out.literal(&text_content(&messages[0]["content"])?);
        }
        out.ctrl("\n");
        out.ctrl(SYSTEM_SETTING[1]);
        out.ctrl("\n");
    }
    out.ctrl(GLOBAL_SETTING[0]);
    if thinking.enabled {
        let effort = thinking.effort.as_deref().unwrap_or("high");
        if !matches!(effort, "low" | "medium" | "high") { return Err("ERNIE invalid reasoning effort".into()); }
        out.ctrl("\nreasoning_effort=");
        out.literal(effort);
    }
    // The renderer's `options.parallel_tool_calls`; Chat Completions spells it at top level.
    if !tools.is_empty() && body["parallel_tool_calls"] != false {
        out.ctrl("\nparallel_tool_calls=True");
    }
    out.ctrl("\n");
    out.ctrl(GLOBAL_SETTING[1]);
    if !tools.is_empty() {
        out.ctrl("\n");
        out.ctrl(TOOL_LIST[0]);
        out.ctrl("\n[");
        let declared: Vec<String> = tools.iter().map(super::glm5::template::python_json_sorted).collect();
        out.literal(&declared.join(", "));
        out.ctrl("]\n");
        out.ctrl(TOOL_LIST[1]);
    }
    out.ctrl(END);
    out.ctrl("\n");
    out.extend(render_messages(messages, thinking)?.strip_newlines());
    out.ctrl("\n");
    out.ctrl(START);
    out.ctrl("assistant\n");
    out.ctrl(THINK);
    if !thinking.enabled { out.ctrl(THINK_END); }
    Ok(out)
}

/// The renderer's `messages`: a leading system message is the system setting.
fn render_messages(messages: &[Value], thinking: &GlmThinking) -> std::result::Result<Segments, String> {
    let mut out = Segments::default();
    let role = |index: usize| messages.get(index).and_then(|m| m["role"].as_str());
    for (index, message) in messages.iter().enumerate() {
        let content = text_content(&message["content"])?;
        match role(index).expect("validated") {
            "system" if index == 0 => {}
            role @ ("user" | "system") => {
                out.ctrl(START);
                out.ctrl(role);
                out.ctrl("\n");
                out.literal(&content);
                out.ctrl(END);
                out.ctrl("\n");
            }
            "assistant" => assistant(&mut out, message, &content, thinking)?,
            "tool" => {
                if index == 0 || role(index - 1) != Some("tool") {
                    out.ctrl(START);
                    out.ctrl("tool");
                }
                out.ctrl("\n");
                out.ctrl(OUTPUT);
                out.literal(&content);
                out.ctrl(OUTPUT_END);
                if role(index + 1) != Some("tool") {
                    out.ctrl(END);
                    out.ctrl("\n");
                }
            }
            _ => unreachable!("validated role"),
        }
    }
    Ok(out)
}

fn assistant(out: &mut Segments, message: &Value, content: &str, thinking: &GlmThinking) -> std::result::Result<(), String> {
    let explicit = message["thoughts"].as_str().or_else(|| message["reasoning_content"].as_str());
    let (reasoning, content) = if let Some(reasoning) = explicit { (reasoning, content) }
        else if let Some(first) = content.find(THINK_END) {
            let start = content[..first].rfind(THINK).map_or(0, |i| i + THINK.len());
            let last = content.rfind(THINK_END).expect("first present") + THINK_END.len();
            (&content[start..first], &content[last..])
        } else { ("", content) };
    out.ctrl(START);
    out.ctrl("assistant\n");
    out.ctrl(THINK);
    // Python's str.strip() also removes the ASCII separators U+001C..U+001F.
    if thinking.enabled && !reasoning.trim_matches(|c: char| c.is_whitespace() || matches!(c, '\u{001c}'..='\u{001f}')).is_empty() {
        out.literal(reasoning);
    }
    out.ctrl(THINK_END);
    out.literal(content);
    let calls = message["tool_calls"].as_array().map(Vec::as_slice).unwrap_or_default();
    if !calls.is_empty() {
        out.ctrl(CALL);
        out.ctrl("\n");
        for call in calls {
            let (name, arguments) = arguments(call)?;
            out.ctrl(INVOKE);
            out.literal(name);
            out.ctrl("\">");
            let mut keys: Vec<&String> = arguments.keys().collect();
            keys.sort();
            for key in keys {
                out.ctrl(PARAMETER);
                out.literal(key);
                out.ctrl("\">");
                match &arguments[key] {
                    Value::String(value) => out.literal(value),
                    value => out.literal(&super::glm5::template::python_json_sorted(value)),
                }
                out.ctrl(PARAMETER_END);
            }
            out.ctrl(INVOKE_END);
            out.ctrl("\n");
        }
        out.ctrl(CALL_END);
    }
    out.ctrl(END);
    out.ctrl("\n");
    Ok(())
}

fn stop_token_ids(eos: &[u32], tool_call: [u32; 2], tools_declared: bool) -> Vec<u32> {
    let mut ids = eos.to_vec();
    if !tools_declared { ids.extend(tool_call); }
    ids.sort_unstable();
    ids.dedup();
    ids
}

#[cfg(test)]
pub(crate) mod fixtures {
    use serde_json::Value;
    /// The official renderer and parser's own outputs (`fixtures/generate_tools.py`).
    pub fn tool_goldens() -> Value { serde_json::from_str(include_str!("ernie55_flash/fixtures/tool_goldens.json")).unwrap() }
    /// The checkpoint's protocol added tokens and EOS, exported by the generator.
    pub fn encoding() -> super::ErnieEncoding {
        let goldens = tool_goldens();
        super::ErnieEncoding::new(goldens["added_tokens"].as_array().unwrap(), &goldens["eos"]).unwrap()
    }
}

#[cfg(test)]
mod tests;
