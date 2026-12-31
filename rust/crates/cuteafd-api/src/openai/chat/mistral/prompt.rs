//! OpenAI requests mapped to the Mistral checkpoint template's own context.
//!
//! The template reads `tools`, `response_format` (rendered into
//! `[MODEL_SETTINGS]` as the provider does) and `reasoning_effort`
//! (low/medium/high, default high). When thinking is disabled, the renderer
//! selects `"low"` for `[MODEL_SETTINGS]` and appends `[THINK][/THINK]` after
//! the generation prompt. `mistral_common` renders `tool_choice` identically
//! for every value, so selection is enforced by constrained decoding only.
use std::borrow::Cow;

use serde_json::{json, Value};

use crate::openai::chat::glm5::prompt::{reasoning_effort, thinking_alias, thinking_switch, GlmThinking};

#[derive(Debug, Clone)]
pub struct MistralPromptOptions {
    pub tool_names: Vec<String>,
    pub response_format: Option<Value>,
}

/// Resolve Mistral template thinking and effort. Thinking-off requests select
/// the lowest valid effort (`"low"`) so `[MODEL_SETTINGS]` stays valid and the
/// renderer appends `[THINK][/THINK]`.
pub fn resolve_thinking(body: &Value) -> Result<GlmThinking, String> {
    let switch = thinking_switch(body)?.or_else(|| thinking_alias(body));
    let effort = reasoning_effort(body)?;
    let enabled = switch.unwrap_or(effort.as_deref() != Some("none"));
    if !enabled {
        return Ok(GlmThinking { enabled: false, effort: Some("low".to_owned()) });
    }
    match effort {
        None => Ok(GlmThinking { enabled: true, effort: None }),
        Some(effort) if matches!(effort.as_str(), "low" | "medium" | "high") => {
            Ok(GlmThinking { enabled: true, effort: Some(effort) })
        }
        Some(effort) => Err(format!(
            "reasoning_effort must be one of low, medium, high for this checkpoint, got {effort}"
        )),
    }
}

/// Whether `message` is an assistant turn carrying no text, no reasoning, and no tool calls.
/// Malformed fields (such as non-array `tool_calls`, non-string reasoning, or unsupported
/// content chunks like `image_url`) return `false` so the renderer still rejects them.
fn is_empty_assistant(message: &Value) -> bool {
    if message["role"] != "assistant" {
        return false;
    }
    let no_calls = match message.get("tool_calls") {
        None | Some(Value::Null) => true,
        Some(Value::Array(calls)) => calls.is_empty(),
        _ => false,
    };
    let no_reasoning = ["reasoning", "reasoning_content"].into_iter().all(|key| match message.get(key) {
        None | Some(Value::Null) => true,
        Some(Value::String(text)) => text.is_empty(),
        _ => false,
    });
    let no_content = match message.get("content") {
        None | Some(Value::Null) => true,
        Some(Value::String(text)) => text.is_empty(),
        Some(Value::Array(chunks)) => chunks.iter().all(|chunk| match chunk["type"].as_str() {
            Some("text") => chunk["text"].as_str().is_some_and(str::is_empty),
            Some("thinking") => match chunk.get("thinking") {
                Some(Value::String(text)) => text.is_empty(),
                Some(Value::Array(items)) => items.iter().all(|item| {
                    item["type"] == "text" && item["text"].as_str().is_some_and(str::is_empty)
                }),
                _ => false,
            },
            _ => false,
        }),
        _ => false,
    };
    no_calls && no_reasoning && no_content
}

/// Drop empty assistant turns from conversation history before rendering.
///
/// Clients often record a cancelled or `max_tokens`-truncated assistant turn
/// with empty content (and stripped reasoning) and send it back on every later
/// turn, which both Tekken v15 and Mistral HF templates reject with HTTP 400.
/// Dropping non-trailing empty assistant turns keeps the sequence valid (both
/// renderers aggregate adjacent user turns into one `[INST]…[/INST]` block
/// with `\n\n`), preserves trailing-assistant rejection, and refuses an empty
/// assistant wedged between tool results of one call batch.
pub fn drop_empty_assistants(body: &Value) -> Cow<'_, Value> {
    let Some(messages) = body["messages"].as_array() else {
        return Cow::Borrowed(body);
    };
    if messages.len() < 2 || !messages[..messages.len() - 1].iter().any(is_empty_assistant) {
        return Cow::Borrowed(body);
    }
    let last = messages.len() - 1;
    let mut kept = Vec::with_capacity(messages.len());
    for (index, message) in messages.iter().enumerate() {
        if index < last && is_empty_assistant(message) {
            let between_tools = kept.last().is_some_and(|prev: &Value| prev["role"] == "tool")
                && messages[index + 1..]
                    .iter()
                    .find(|next| !is_empty_assistant(next))
                    .is_some_and(|next| next["role"] == "tool");
            if !between_tools {
                continue;
            }
        }
        kept.push(message.clone());
    }
    if kept.len() == messages.len() {
        return Cow::Borrowed(body);
    }
    let mut body = body.clone();
    body["messages"] = Value::Array(kept);
    Cow::Owned(body)
}

/// Normalize Mistral message shapes on the shared protocol adapter's validation
/// copy (`deepseek-recipe` rejects `content: null` without `tool_calls`, empty
/// `tool_calls: []`, `thinking` content chunks, and adjacent assistant messages
/// before tool results). The renderer uses the untouched original request.
pub(crate) fn prepare_adapter_messages(body: &mut Value, map_developer: bool) -> Result<(), String> {
    let messages = body
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .ok_or("messages must be an array")?;
    for group in messages.chunk_by_mut(|a, b| a["role"] == "assistant" && b["role"] == "assistant") {
        if map_developer && group[0]["role"] == "developer" {
            group[0]["role"] = json!("system");
        }
        if group[0]["role"] != "assistant" {
            continue;
        }
        // The adapter expects results immediately after each call batch.
        // Mistral templates and Tekken group adjacent assistant messages into one batch.
        let mut calls = vec![];
        for message in group.iter_mut() {
            if let Some(chunks) = message["content"].as_array_mut() {
                chunks.retain(|c| c["type"] != "thinking");
            }
            if message["content"].is_null() {
                message["content"] = json!("");
            }
            if let Some(value) = message.get_mut("tool_calls") {
                match value.take() {
                    Value::Null => {}
                    Value::Array(list) => calls.extend(list),
                    _ => return Err("tool_calls must be an array".into()),
                }
            }
        }
        if !calls.is_empty() {
            group.last_mut().unwrap()["tool_calls"] = Value::Array(calls);
        }
    }
    Ok(())
}

/// Every Mistral generation refuses a system message right after an answer or a
/// tool result, but takes one after a user turn. An empty user turn in front
/// keeps the text between its own `[SYSTEM_PROMPT]` control tokens, which
/// shielded user and tool text cannot produce, and leaves the prompt before it as it was.
pub fn seat_system_messages(body: &Value) -> Cow<'_, Value> {
    let refused = |pair: &[Value]| matches!(pair[0]["role"].as_str(), Some("assistant" | "tool"))
        && matches!(pair[1]["role"].as_str(), Some("system" | "developer"));
    if !body["messages"].as_array().is_some_and(|messages| messages.windows(2).any(refused)) {
        return Cow::Borrowed(body);
    }
    let mut body = body.clone();
    if let Some(messages) = body["messages"].as_array_mut() {
        for at in (1..messages.len()).rev() {
            if refused(&messages[at - 1..=at]) { messages.insert(at, json!({"role": "user", "content": ""})); }
        }
    }
    Cow::Owned(body)
}

pub fn template_context(body: &Value, options: &MistralPromptOptions, bos: &str, eos: &str) -> Result<Value, String> {
    let thinking = resolve_thinking(body)?;
    template_context_with(body, options, &thinking, bos, eos)
}

pub(crate) fn template_context_with(
    body: &Value,
    options: &MistralPromptOptions,
    thinking: &GlmThinking,
    bos: &str,
    eos: &str,
) -> Result<Value, String> {
    let raw = body.get("messages").and_then(Value::as_array).ok_or("messages must be an array")?;
    if raw.is_empty() { return Err("messages must not be empty".into()); }
    let messages = raw.iter().enumerate().map(|(index, message)| template_message(message, index))
        .collect::<Result<Vec<_>, _>>()?;
    let mut context = json!({"messages": messages, "bos_token": bos, "eos_token": eos, "add_generation_prompt": true});
    if !options.tool_names.is_empty() {
        let tools = body.get("tools").and_then(Value::as_array).ok_or("tools must be an array")?;
        context["tools"] = Value::Array(tools.iter().filter(|tool| tool["function"]["name"].as_str()
            .is_some_and(|name| options.tool_names.iter().any(|wanted| wanted == name))).cloned().collect());
    }
    if let Some(format) = options.response_format.as_ref().filter(|format| format["type"] != "regex") {
        context["response_format"] = format.clone();
    }
    if let Some(effort) = &thinking.effort { context["reasoning_effort"] = Value::String(effort.clone()); }
    Ok(context)
}

/// The fields the template reads. Tool-call arguments that are a JSON string
/// become the value it holds, so the template's `tojson` spells them as the
/// provider does (`mistral_common` re-serializes them); text that is not JSON
/// (a length-cut call) renders verbatim.
fn template_message(message: &Value, index: usize) -> Result<Value, String> {
    let object = message.as_object().ok_or_else(|| format!("messages[{index}] must be an object"))?;
    let mut out = serde_json::Map::new();
    for key in ["role", "content", "reasoning_content", "reasoning", "tool_call_id", "name"] {
        if let Some(value) = object.get(key).filter(|value| !value.is_null()) {
            out.insert(key.into(), value.clone());
        }
    }
    if !out.contains_key("content") { out.insert("content".into(), Value::Null); }
    if let Some(calls) = object.get("tool_calls").filter(|v| !v.is_null()) {
        let calls = calls.as_array().ok_or_else(|| format!("messages[{index}].tool_calls must be an array"))?;
        let converted = calls.iter().enumerate().map(|(call_index, call)| {
            let path = format!("messages[{index}].tool_calls[{call_index}]");
            let function = call.get("function").and_then(Value::as_object)
                .ok_or_else(|| format!("{path}.function must be an object"))?;
            let name = function.get("name").and_then(Value::as_str)
                .ok_or_else(|| format!("{path}.function.name must be a string"))?;
            let arguments = match function.get("arguments") {
                None | Some(Value::Null) => Value::String(String::new()),
                Some(Value::String(text)) => serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.clone())),
                Some(value) => value.clone(),
            };
            let mut out = json!({"type": "function", "function": {"name": name, "arguments": arguments}});
            if let Some(id) = call.get("id") { out["id"] = id.clone(); }
            Ok(out)
        }).collect::<Result<Vec<_>, String>>()?;
        out.insert("tool_calls".into(), Value::Array(converted));
    }
    Ok(Value::Object(out))
}
