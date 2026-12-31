//! OpenAI requests mapped to the Step-5 checkpoint's own template context.
use serde_json::{json, Value};
use crate::openai::chat::glm5::prompt::{reasoning_effort, response_format_instruction, template_message};

#[derive(Debug, Clone)]
pub struct Step5PromptOptions {
    pub tool_names: Vec<String>,
    pub response_format: Option<Value>,
}

/// Resolve thinking using the uniform OpenAI switch precedence. When disabled,
/// the renderer closes the generation prompt's `<think>` with `</think>`.
pub fn resolve_thinking(body: &Value) -> Result<bool, String> {
    crate::openai::chat::glm5::prompt::resolve_thinking(body)
}

pub fn template_context(body: &Value, options: &Step5PromptOptions, bos: &str) -> Result<Value, String> {
    let thinking = resolve_thinking(body)?;
    template_context_with(body, options, thinking, bos)
}

pub(crate) fn template_context_with(
    body: &Value,
    options: &Step5PromptOptions,
    thinking: bool,
    bos: &str,
) -> Result<Value, String> {
    let effort = reasoning_effort(body)?;
    let raw = body.get("messages").and_then(Value::as_array).ok_or("messages must be an array")?;
    if raw.is_empty() { return Err("messages must not be empty".into()); }
    let mut messages = raw.iter().enumerate().map(|(index, message)| {
        let mut message = template_message(message, index)?;
        if let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) {
            for part in parts {
                if matches!(part.get("type").and_then(Value::as_str), Some("image_url" | "input_image")) {
                    part["type"] = Value::String("image".into());
                }
            }
        }
        Ok(message)
    }).collect::<Result<Vec<_>, String>>()?;
    let mut instructions = Vec::new();
    if let Some(text) = options.response_format.as_ref().and_then(response_format_instruction) {
        instructions.push(text);
    }
    if !instructions.is_empty() {
        messages.insert(0, json!({"role": "system", "content": instructions.join("\n\n")}));
    }
    let mut context = json!({"messages": messages, "bos_token": bos, "add_generation_prompt": true});
    if !options.tool_names.is_empty() {
        let tools = body.get("tools").and_then(Value::as_array).ok_or("tools must be an array")?;
        context["tools"] = Value::Array(tools.iter().filter(|tool| tool["function"]["name"].as_str()
            .is_some_and(|name| options.tool_names.iter().any(|wanted| wanted == name))).cloned().collect());
    }
    if thinking {
        if let Some(effort) = effort.filter(|e| e != "none") {
            context["reasoning_effort"] = Value::String(effort);
        }
    }
    let preserve = body.get("preserve_thinking").filter(|v| !v.is_null()).or_else(||
        body.get("chat_template_kwargs").and_then(|v| v.get("preserve_thinking")).filter(|v| !v.is_null()));
    if let Some(value) = preserve {
        if !value.is_boolean() { return Err("preserve_thinking must be boolean".into()); }
        context["preserve_thinking"] = value.clone();
    }
    Ok(context)
}
