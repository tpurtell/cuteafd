//! Native Tekken v15. Only the renderer inserts control tokens. Each
//! ordinary field is encoded in one piece, including any literal markers.
use super::MistralPromptOptions;
use crate::openai::chat::glm5::{prompt::thinking_switch, template::python_json};
use crate::openai::constraints::compile_schema;
use cuteafd_loader_io::{tokenizer::tekken::Settings, LiteralSpans};
use serde_json::{json, Value};
use std::collections::HashMap;

#[derive(Default, Debug)]
pub struct Rendered {
    pub text: String,
    pub literals: LiteralSpans,
}

impl Rendered {
    fn literal(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let start = self.text.len();
        self.text.push_str(text);
        // Adjacent text chunks are one BPE field. Control markers always
        // create a gap between independent fields.
        if let Some(last) = self.literals.last_mut().filter(|r| r.end == start) {
            last.end = self.text.len();
        } else {
            self.literals.push(start..self.text.len());
        }
    }

    fn wrapped(&mut self, open: &'static str, text: &str, close: &'static str) {
        self.text.push_str(open);
        self.literal(text);
        self.text.push_str(close);
    }

    fn emit_parts(&mut self, parts: &[Part]) {
        for part in parts {
            match part {
                Part::Text(text) => self.literal(text),
                // Image control marker is emitted outside `LiteralSpans` so Tekken
                // encodes it to control token ID 10 (`[IMG]`) while shielding literal "[IMG]" text.
                Part::Image => self.text.push_str("[IMG]"),
            }
        }
    }

    fn wrapped_parts(&mut self, open: &'static str, parts: &[Part], close: &'static str) {
        self.text.push_str(open);
        self.emit_parts(parts);
        self.text.push_str(close);
    }

    fn assistant_text(&mut self, before: usize, text: &str) {
        // Separate text runs across messages, never within a chunked message
        // or at a thinking/tool boundary.
        if !text.is_empty() && self.text.len() == before && self.literals.last().is_some_and(|r| r.end == before) {
            self.literal("\n\n");
        }
        self.literal(text);
    }

    fn assistant(&mut self, message: &Value) -> Result<(), String> {
        let before = self.text.len();
        let reasoning = message["reasoning"].as_str();
        let content = message["reasoning_content"].as_str();
        if reasoning.is_some() && content.is_some() && reasoning != content {
            return Err("reasoning_content and reasoning must agree".into());
        }
        let flat = content.or(reasoning).filter(|s| !s.is_empty());
        if let Some(text) = flat {
            self.wrapped("[THINK]", text, "[/THINK]");
        }
        match &message["content"] {
            Value::Null => {}
            Value::String(text) => self.assistant_text(before, text),
            Value::Array(chunks) => {
                for chunk in chunks {
                    match chunk["type"].as_str() {
                        Some("thinking") if flat.is_some() => return Err("duplicate assistant reasoning".into()),
                        Some("thinking") => self.wrapped("[THINK]", field(chunk, "thinking")?, "[/THINK]"),
                        Some("text") => self.assistant_text(before, field(chunk, "text")?),
                        _ => return Err("unsupported assistant content".into()),
                    }
                }
            }
            _ => return Err("invalid assistant content".into()),
        }
        if before == self.text.len() && message["tool_calls"].as_array().is_none_or(Vec::is_empty) {
            return Err("empty assistant message".into());
        }
        Ok(())
    }

    fn calls(&mut self, calls: &[&Value], results: &[Value]) -> Result<(), String> {
        // v13+ pairs replies by ID and emits them in request order. The
        // reserved [CALL_ID] token is never emitted in either direction.
        let mut by_id = HashMap::new();
        for (idx, result) in results.iter().enumerate() {
            if result["role"] != "tool" || by_id.insert(field(result, "tool_call_id")?, (idx, result)).is_some() {
                return Err("expected distinct tool replies".into());
            }
        }
        let mut ordered = Vec::with_capacity(calls.len());
        for call in calls {
            let id = field(call, "id")?;
            if id.is_empty() || id == "null" {
                return Err("invalid tool call ID".into());
            }
            let (orig_idx, result) = by_id.remove(id).ok_or("duplicate or unmatched tool call ID")?;
            ordered.push((orig_idx, result));
            let function = &call["function"];
            self.text.push_str("[TOOL_CALLS]");
            self.literal(field(function, "name")?);
            self.text.push_str("[ARGS]");
            let args = &function["arguments"];
            let parsed = match args.as_str() {
                Some("") => json!({}),
                Some(text) => serde_json::from_str(text).unwrap_or_else(|_| args.clone()),
                None => args.clone(),
            };
            self.literal(&python_json(&parsed, false));
        }
        self.text.push_str("</s>");
        let mut parsed_results = Vec::with_capacity(ordered.len());
        let mut last_image_orig_idx: Option<usize> = None;
        for (orig_idx, result) in ordered {
            let mut parts = content_parts(result, true)?;
            // Inherit `mistral_common` v15 `force_img_first=True` per tool result.
            force_img_first(&mut parts);
            if parts.iter().any(|p| matches!(p, Part::Image)) {
                if last_image_orig_idx.is_some_and(|prev| orig_idx < prev) {
                    return Err("multimodal tool results must be ordered to match tool_calls".into());
                }
                last_image_orig_idx = Some(orig_idx);
            }
            parsed_results.push(parts);
        }
        for parts in &parsed_results {
            self.wrapped_parts("[TOOL_RESULTS]", parts, "[/TOOL_RESULTS]");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Part {
    Text(String),
    Image,
}

fn field<'a>(obj: &'a Value, key: &str) -> Result<&'a str, String> {
    obj[key].as_str().ok_or_else(|| format!("{key} must be a string"))
}

fn content(message: &Value) -> Result<String, String> {
    match &message["content"] {
        Value::String(s) => Ok(s.clone()),
        Value::Array(chunks) => chunks
            .iter()
            .map(|chunk| {
                if chunk["type"] != "text" {
                    return Err("expected text content".into());
                }
                field(chunk, "text")
            })
            .collect(),
        _ => Err("expected message content".into()),
    }
}

fn content_parts(message: &Value, allow_images: bool) -> Result<Vec<Part>, String> {
    match &message["content"] {
        Value::String(s) => Ok(if s.is_empty() { vec![] } else { vec![Part::Text(s.clone())] }),
        Value::Array(chunks) => {
            let mut parts: Vec<Part> = Vec::new();
            let mut pending = String::new();
            for chunk in chunks {
                match chunk["type"].as_str() {
                    Some("text") => pending.push_str(field(chunk, "text")?),
                    Some("image" | "image_url") if allow_images => {
                        if !pending.is_empty() {
                            parts.push(Part::Text(std::mem::take(&mut pending)));
                        }
                        parts.push(Part::Image);
                    }
                    _ => {
                        return Err(if allow_images {
                            "expected text or image_url content".into()
                        } else {
                            "expected text content".into()
                        });
                    }
                }
            }
            if !pending.is_empty() {
                parts.push(Part::Text(pending));
            }
            Ok(parts)
        }
        _ => Err("expected message content".into()),
    }
}

/// Match `mistral_common` v15 (`force_img_first=True`): when a 2-part user turn or tool
/// result has `[text, image]`, emit `[IMG]` before the text.
fn force_img_first(parts: &mut [Part]) {
    if parts.len() == 2 && matches!(parts[0], Part::Text(_)) && matches!(parts[1], Part::Image) {
        parts.swap(0, 1);
    }
}

/// Aggregate consecutive user messages matching `mistral_common` v15 / `mistral_large4.jinja`:
/// adjacent text chunks within one message join directly; text runs across consecutive user
/// messages join with `\n\n`; a 2-part `[text, image]` user turn reorders image first.
fn aggregate_user_parts(group: &[&Value]) -> Result<Vec<Part>, String> {
    let mut parts: Vec<Part> = Vec::new();
    let mut text_runs: Vec<String> = Vec::new();
    let flush_runs = |runs: &mut Vec<String>, out: &mut Vec<Part>| {
        let non_empty: Vec<&str> = runs.iter().map(String::as_str).filter(|s| !s.is_empty()).collect();
        if !non_empty.is_empty() {
            out.push(Part::Text(non_empty.join("\n\n")));
        }
        runs.clear();
    };
    for message in group {
        let msg_parts = content_parts(message, true)?;
        let mut msg_text = String::new();
        for part in msg_parts {
            match part {
                Part::Text(t) => msg_text.push_str(&t),
                Part::Image => {
                    if !msg_text.is_empty() {
                        text_runs.push(std::mem::take(&mut msg_text));
                    }
                    flush_runs(&mut text_runs, &mut parts);
                    parts.push(Part::Image);
                }
            }
        }
        if !msg_text.is_empty() {
            text_runs.push(msg_text);
        }
    }
    flush_runs(&mut text_runs, &mut parts);
    force_img_first(&mut parts);
    Ok(parts)
}

fn any_json() -> Value {
    json!({"anyOf":[{"type":"object"},{"type":"array"}]})
}

/// The vendor keeps a non-strict schema as prompt guidance. Both the
/// grammar and completion validator enforce only the object/array shape.
pub fn grammar_override(format: Option<&Value>) -> Result<Option<Value>, String> {
    let Some(format) = format else { return Ok(None) };
    match field(format, "type")? {
        "json_object" => {}
        "json_schema" if format["json_schema"]["strict"] != true => {
            compile_schema(&format["json_schema"]["schema"]).map_err(|e| e.to_string())?;
        }
        _ => return Ok(None),
    }
    Ok(Some(
        json!({"type":"json_schema","json_schema":{"schema":any_json(),"strict":false}}),
    ))
}

fn available_tools(body: &Value, options: &MistralPromptOptions) -> Result<Vec<Value>, String> {
    let mut tools = vec![];
    if options.tool_names.is_empty() {
        return Ok(tools);
    }
    for tool in body["tools"].as_array().ok_or("tools must be an array")? {
        let f = &tool["function"];
        let name = field(f, "name")?;
        if options.tool_names.iter().any(|s| s == name) {
            let parameters = match &f["parameters"] {
                Value::Null => json!({}),
                value @ Value::Object(_) => value.clone(),
                _ => return Err("tool parameters must be an object".into()),
            };
            tools.push(json!({"type":"function","function":{"name":name,
                "description":f["description"].as_str().unwrap_or_default(),"parameters":parameters}}));
        }
    }
    Ok(tools)
}

pub fn effort(body: &Value, settings: &Settings) -> Result<String, String> {
    let allowed = &settings.reasoning_effort;
    // The checkpoint accepts JSON null as default, not the string "none".
    let effort = match &body["reasoning_effort"] {
        Value::Null => &allowed.default,
        Value::String(s) if allowed.values.contains(s) => s,
        _ => {
            return Err(format!(
                "Tekken reasoning_effort must be one of {}",
                allowed.values.join(", ")
            ))
        }
    };
    if thinking_switch(body)? == Some(false) || body["chat_template_kwargs"]["thinking"] == false {
        return Err("Tekken v15 does not support disabling thinking".into());
    }
    Ok(effort.clone())
}

// The shared protocol adapter has no developer role or thinking chunks.
// Only normalize its validation copy. The renderer uses the original request.
pub fn prepare_adapter(body: &mut Value) -> Result<(), String> {
    if let Some(object) = body.as_object_mut() {
        object.remove("reasoning_effort");
        object.remove("thinking");
        // The recipe requires "JSON" in the user's message. Tekken supplies
        // that instruction through [MODEL_SETTINGS] and the native grammar.
        if object
            .get("response_format")
            .is_some_and(|f| f["type"] == "json_object")
        {
            object.remove("response_format");
        }
    }
    let messages = body
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .ok_or("messages must be an array")?;
    for group in messages.chunk_by_mut(|a, b| a["role"] == "assistant" && b["role"] == "assistant") {
        if group[0]["role"] == "developer" {
            group[0]["role"] = json!("system");
        }
        if group[0]["role"] != "assistant" {
            continue;
        }
        // The adapter expects results immediately after each call batch.
        // Tekken groups adjacent assistant messages into one batch.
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

pub fn render(body: &Value, options: &MistralPromptOptions, settings: &Settings) -> Result<Rendered, String> {
    let effort = effort(body, settings)?;
    // Sort only setting keys. Nested JSON preserves the user's property order.
    let mut model = json!({});
    if let Some(format) = &options.response_format {
        match field(format, "type")? {
            "text" | "regex" => {}
            "json_object" => model["json_schema"] = any_json(),
            "json_schema" => {
                let schema = &format["json_schema"]["schema"];
                if !schema.is_object() {
                    return Err("response_format.json_schema.schema must be an object".into());
                }
                model["json_schema"] = schema.clone();
            }
            _ => return Err("unsupported response format".into()),
        }
    }
    model["reasoning_effort"] = Value::String(effort);
    let tools = Value::Array(available_tools(body, options)?);
    let mut out = Rendered {
        text: "<s>".into(),
        ..Default::default()
    };
    let mut first = true;
    let mut messages = body["messages"]
        .as_array()
        .ok_or("messages must be an array")?
        .as_slice();
    if messages.is_empty() || messages.last().is_some_and(|m| m["role"] == "assistant") {
        return Err("expected a nonempty conversation ending with user, system or tool".into());
    }
    while let Some((message, rest)) = messages.split_first() {
        messages = rest;
        match field(message, "role")? {
            "system" | "developer" => out.wrapped("[SYSTEM_PROMPT]", &content(message)?, "[/SYSTEM_PROMPT]"),
            "user" => {
                if first {
                    if tools.as_array().is_some_and(|t| !t.is_empty()) {
                        out.wrapped("[AVAILABLE_TOOLS]", &python_json(&tools, false), "[/AVAILABLE_TOOLS]");
                    }
                    out.wrapped("[MODEL_SETTINGS]", &python_json(&model, false), "[/MODEL_SETTINGS]");
                    first = false;
                }
                let mut user_group = vec![message];
                while let Some((next, remaining)) = messages.split_first().filter(|(m, _)| m["role"] == "user") {
                    user_group.push(next);
                    messages = remaining;
                }
                let parts = aggregate_user_parts(&user_group)?;
                out.wrapped_parts("[INST]", &parts, "[/INST]");
            }
            "assistant" => {
                let mut calls = vec![];
                let mut current = message;
                loop {
                    out.assistant(current)?;
                    match &current["tool_calls"] {
                        Value::Null => {}
                        Value::Array(list) => calls.extend(list),
                        _ => return Err("tool_calls must be an array".into()),
                    }
                    let Some((next, rest)) = messages.split_first().filter(|(m, _)| m["role"] == "assistant") else {
                        break;
                    };
                    current = next;
                    messages = rest;
                }
                // Serving mode requires all replies, even at the end of history.
                let (results, remaining) = messages.split_at_checked(calls.len()).ok_or("missing tool replies")?;
                out.calls(&calls, results)?;
                if remaining
                    .first()
                    .is_some_and(|m| matches!(m["role"].as_str(), Some("system" | "developer")))
                {
                    return Err("unexpected system message after assistant or tool".into());
                }
                messages = remaining;
            }
            _ => return Err("unexpected message role or unmatched tool reply".into()),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepseek_recipe::openai::ChatCompletionRequest;

    fn test_settings() -> Settings {
        serde_json::from_value(json!({
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": false,
                "default": "high",
                "values": ["low", "high", "max"]
            },
            "json_schema": {
                "type": "json_schema"
            }
        }))
        .unwrap()
    }

    fn test_options() -> MistralPromptOptions {
        MistralPromptOptions {
            tool_names: vec![],
            response_format: None,
        }
    }

    fn img_part() -> Value {
        json!({
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC"}
        })
    }

    #[test]
    fn multimodal_user_render_matches_v15_and_shields_literal_img() {
        let settings = test_settings();
        let opts = test_options();

        // Image then text: [IMG] outside literal spans, text inside literal spans.
        let body = json!({
            "messages": [{"role": "user", "content": [img_part(), {"type": "text", "text": "What is this?"}]}]
        });
        let rendered = render(&body, &opts, &settings).unwrap();
        assert_eq!(
            rendered.text,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST][IMG]What is this?[/INST]"
        );
        let img_pos = rendered.text.find("[IMG]").unwrap();
        assert!(
            rendered.literals.iter().all(|r| r.end <= img_pos || r.start >= img_pos + 5),
            "control [IMG] must lie outside literal spans: {:?}",
            rendered.literals
        );
        let text_pos = rendered.text.find("What is this?").unwrap();
        assert!(
            rendered.literals.iter().any(|r| r.start <= text_pos && r.end >= text_pos + "What is this?".len()),
            "user text must lie inside literal spans"
        );

        // Text then image (2-part user turn) reorders to [IMG] first.
        let reordered = json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Describe:"}, img_part()]}]
        });
        let rendered = render(&reordered, &opts, &settings).unwrap();
        assert_eq!(
            rendered.text,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST][IMG]Describe:[/INST]"
        );

        // Two images + literal "[IMG]" text: real images outside literals, literal "[IMG]" shielded inside literals.
        let multi = json!({
            "messages": [{
                "role": "user",
                "content": [
                    img_part(),
                    {"type": "text", "text": "literal [IMG] versus"},
                    img_part(),
                    {"type": "text", "text": "Compare."}
                ]
            }]
        });
        let rendered = render(&multi, &opts, &settings).unwrap();
        assert_eq!(
            rendered.text,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST][IMG]literal [IMG] versus[IMG]Compare.[/INST]"
        );
        let lit_text = "literal [IMG] versus";
        let lit_pos = rendered.text.find(lit_text).unwrap();
        assert!(
            rendered.literals.iter().any(|r| r.start <= lit_pos && r.end >= lit_pos + lit_text.len()),
            "literal [IMG] inside text must remain inside literal spans"
        );
        let unshielded_imgs: Vec<usize> = rendered
            .text
            .match_indices("[IMG]")
            .map(|(idx, _)| idx)
            .filter(|&idx| rendered.literals.iter().all(|r| idx < r.start || idx >= r.end))
            .collect();
        assert_eq!(unshielded_imgs.len(), 2, "exactly two real [IMG] control markers");

        // Consecutive user messages join text across messages with \n\n and keep image boundaries.
        let consecutive = json!({
            "messages": [
                {"role": "user", "content": "First"},
                {"role": "user", "content": [{"type": "text", "text": "Second"}, img_part()]}
            ]
        });
        let rendered = render(&consecutive, &opts, &settings).unwrap();
        assert_eq!(
            rendered.text,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST][IMG]First\n\nSecond[/INST]"
        );
    }

    #[test]
    fn multimodal_tool_results_and_role_rejections() {
        let settings = test_settings();
        let opts = test_options();

        // System / developer / assistant reject images.
        for role in ["system", "developer", "assistant"] {
            let body = json!({
                "messages": [
                    {"role": role, "content": [img_part(), {"type": "text", "text": "hi"}]},
                    {"role": "user", "content": "next"}
                ]
            });
            assert!(render(&body, &opts, &settings).is_err(), "{role} must reject image_url");
        }

        // In-order multimodal tool result succeeds and emits [IMG] outside literal spans.
        let mut tool_body = json!({
            "model": "nemochonk",
            "messages": [
                {"role": "user", "content": "Fetch chart"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "chart", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": [
                    img_part(),
                    {"type": "text", "text": "Chart ready"}
                ]}
            ]
        });
        let rendered = render(&tool_body, &opts, &settings).unwrap();
        assert!(rendered.text.ends_with("[TOOL_RESULTS][IMG]Chart ready[/TOOL_RESULTS]"));
        let img_pos = rendered.text.rfind("[IMG]").unwrap();
        assert!(rendered.literals.iter().all(|r| r.end <= img_pos || r.start >= img_pos + 5));

        // prepare_adapter + ChatCompletionRequest deserialization works for multimodal user and tool turns.
        let mut user_body = json!({
            "model": "nemochonk",
            "messages": [{"role": "user", "content": [img_part(), {"type": "text", "text": "What is this?"}]}]
        });
        prepare_adapter(&mut user_body).unwrap();
        let _: ChatCompletionRequest = serde_json::from_value(user_body).unwrap();

        prepare_adapter(&mut tool_body).unwrap();
        let _: ChatCompletionRequest = serde_json::from_value(tool_body).unwrap();

        // Reordered multi-image tool results fail closed rather than misaligning with extracted image order.
        let reordered_tools = json!({
            "messages": [
                {"role": "user", "content": "Compare two charts"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "chart", "arguments": "{\"id\":1}"}},
                    {"id": "c2", "type": "function", "function": {"name": "chart", "arguments": "{\"id\":2}"}}
                ]},
                {"role": "tool", "tool_call_id": "c2", "content": [img_part()]},
                {"role": "tool", "tool_call_id": "c1", "content": [img_part()]}
            ]
        });
        let err = render(&reordered_tools, &opts, &settings).unwrap_err();
        assert!(err.contains("ordered to match tool_calls"), "{err}");

        // Finding #5: text-first [text, image] tool result swaps to [IMG]text (force_img_first=True),
        // matching [image, text] tool results.
        let text_first_tool = json!({
            "messages": [
                {"role": "user", "content": "Fetch chart"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "chart", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": [
                    {"type": "text", "text": "Chart ready"},
                    img_part()
                ]}
            ]
        });
        let rendered_tf = render(&text_first_tool, &opts, &settings).unwrap();
        assert!(
            rendered_tf.text.ends_with("[TOOL_RESULTS][IMG]Chart ready[/TOOL_RESULTS]"),
            "text-first tool result must emit [IMG] first: {}",
            rendered_tf.text
        );
        let tf_img_pos = rendered_tf.text.rfind("[IMG]").unwrap();
        assert!(rendered_tf.literals.iter().all(|r| r.end <= tf_img_pos || r.start >= tf_img_pos + 5));
        let tf_txt_pos = rendered_tf.text.rfind("Chart ready").unwrap();
        assert!(rendered_tf.literals.iter().any(|r| r.start <= tf_txt_pos && r.end >= tf_txt_pos + "Chart ready".len()));

        // Finding #6: reordering only text-only tool results while keeping image-bearing tool
        // results in matching relative order stays valid (images remain aligned with [IMG] markers).
        let text_moved_tools = json!({
            "messages": [
                {"role": "user", "content": "Compare charts and status"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "chart", "arguments": "{\"id\":1}"}},
                    {"id": "c2", "type": "function", "function": {"name": "chart", "arguments": "{\"id\":2}"}},
                    {"id": "c3", "type": "function", "function": {"name": "status", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "c3", "content": "ok"},
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "first"}, img_part()]},
                {"role": "tool", "tool_call_id": "c2", "content": [img_part(), {"type": "text", "text": "second"}]}
            ]
        });
        let rendered_tm = render(&text_moved_tools, &opts, &settings).unwrap();
        assert!(
            rendered_tm.text.ends_with(
                "[TOOL_RESULTS][IMG]first[/TOOL_RESULTS][TOOL_RESULTS][IMG]second[/TOOL_RESULTS][TOOL_RESULTS]ok[/TOOL_RESULTS]"
            ),
            "text-only tool move with preserved image relative order must succeed: {}",
            rendered_tm.text
        );

        // Image-bearing tool results swapped across a text-only result still fail closed.
        let images_swapped_with_text = json!({
            "messages": [
                {"role": "user", "content": "Compare charts and status"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "chart", "arguments": "{\"id\":1}"}},
                    {"id": "c2", "type": "function", "function": {"name": "chart", "arguments": "{\"id\":2}"}},
                    {"id": "c3", "type": "function", "function": {"name": "status", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "c2", "content": [img_part()]},
                {"role": "tool", "tool_call_id": "c3", "content": "ok"},
                {"role": "tool", "tool_call_id": "c1", "content": [img_part()]}
            ]
        });
        let err = render(&images_swapped_with_text, &opts, &settings).unwrap_err();
        assert!(err.contains("ordered to match tool_calls"), "{err}");
    }
}
