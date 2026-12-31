//! Preserve the checkpoint's role mapping and recursive XML argument rendering.
use serde_json::{json, Value};
use crate::openai::chat::glm5::prompt::{reasoning_effort, resolve_thinking as resolve_thinking_flag, GlmThinking};

#[derive(Debug, Clone, Default)]
pub struct MiniMaxPromptOptions {
    pub tool_names: Vec<String>,
}

/// Resolve MiniMax thinking and optional template effort. When thinking is
/// disabled, effort is dropped so invalid values (`"none"`, `"minimal"`) never
/// reach the template, and the renderer appends `</mm:think>`.
pub fn resolve_thinking(body: &Value) -> Result<GlmThinking, String> {
    let enabled = resolve_thinking_flag(body)?;
    let effort = reasoning_effort(body)?;
    if !enabled {
        return Ok(GlmThinking { enabled: false, effort: None });
    }
    let effort = effort.filter(|e| !matches!(e.as_str(), "none" | "minimal"));
    Ok(GlmThinking { enabled: true, effort })
}

pub fn template_context(body: &Value, options: &MiniMaxPromptOptions) -> Result<Value, String> {
    let thinking = resolve_thinking(body)?;
    template_context_with(body, options, &thinking)
}

pub(crate) fn template_context_with(
    body: &Value,
    options: &MiniMaxPromptOptions,
    thinking: &GlmThinking,
) -> Result<Value, String> {
    let raw = body.get("messages").and_then(Value::as_array).ok_or("messages must be an array")?;
    if raw.is_empty() { return Err("messages must not be empty".into()); }
    let mut messages = raw.clone();
    for (index, message) in messages.iter_mut().enumerate() {
        if !message.is_object() { return Err(format!("messages[{index}] must be an object")); }
        if message["content"].is_null() { message["content"] = Value::Null; }
        if let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) {
            for part in parts {
                if part["type"]=="image_url" { *part=json!({"type":"image"}); }
            }
        }
        if let Some(calls) = message.get_mut("tool_calls").filter(|v| !v.is_null()) {
            for call in calls.as_array_mut().ok_or("tool_calls must be an array")? {
                let args = &mut call["function"]["arguments"];
                if let Some(text) = args.as_str() {
                    *args = serde_json::from_str(text).map_err(|error| format!("invalid MiniMax tool-call arguments: {error}"))?;
                }
                if !args.is_object() { return Err("MiniMax tool-call arguments must be an object".into()); }
            }
        }
    }
    let tools: Vec<_> = body["tools"].as_array().into_iter().flatten().filter(|tool| {
        tool["function"]["name"].as_str().is_some_and(|name| options.tool_names.iter().any(|want| want == name))
    }).cloned().collect();
    let mut context = json!({"messages": messages, "tools": tools, "add_generation_prompt": true});
    if let Some(effort) = &thinking.effort { context["reasoning_effort"] = Value::String(effort.clone()); }
    Ok(context)
}
