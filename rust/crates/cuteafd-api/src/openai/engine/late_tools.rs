//! Apply Messages tool discoveries only to the checkpoint's rendering copy.
//! The chat adapter still validates the ordinary text fallback and the grammar
//! still follows the live tools. Definitions here have already been shielded
//! as content parts (Kimi shields its own declarations during rendering).
use super::{json, ModelEncoding, Value};

pub(super) fn supported(encoding: &ModelEncoding) -> bool {
    match encoding {
        ModelEncoding::Qwen(enc) => enc.message_tools,
        ModelEncoding::Kimi(_) | ModelEncoding::Hy4Flash(_) | ModelEncoding::Lfm3(_) => true,
        ModelEncoding::Glm(enc) => enc.tool_references,
        _ => false,
    }
}

pub(in crate::openai) fn apply(encoding: &ModelEncoding, raw: &mut Value, names: &mut Vec<String>) {
    let Some(messages) = raw["messages"].as_array_mut() else { return };
    if !messages.iter().any(|m| m["content"].as_array().is_some_and(|parts|
        parts.iter().any(|p| p.get("cuteafd_definition").is_some()))) { return; }
    if matches!(encoding, ModelEncoding::Kimi(_) | ModelEncoding::Qwen(_)) {
        system_declarations(messages, matches!(encoding, ModelEncoding::Kimi(_)));
        return;
    }
    if matches!(encoding, ModelEncoding::Hy4Flash(_)) {
        for message in messages.iter_mut().filter(|m| m["role"] == "tool") {
            for part in message["content"].as_array_mut().into_iter().flatten() {
                if let Some(tool) = part.get_mut("cuteafd_definition") {
                    *part = json!({"type":"tool_search_output","tools":[tool.take()]});
                }
            }
        }
        return;
    }

    let glm = matches!(encoding, ModelEncoding::Glm(_));
    let mut tools = raw["tools"].as_array().cloned().unwrap_or_default();
    let head = tools.len();
    // GLM defines its reference macro inside the head's tools conditional.
    if glm && head == 0 { return; }
    for message in raw["messages"].as_array_mut().unwrap().iter_mut().filter(|m| m["role"] == "tool") {
        let Some(parts) = message["content"].as_array_mut() else { continue };
        for part in parts.iter_mut() {
            let Some(mut tool) = part.as_object_mut().and_then(|p| p.remove("cuteafd_definition")) else { continue };
            let name = tool["function"]["name"].as_str().unwrap().to_owned();
            // Lookup tables are append-only, even when the live definition
            // changes or disappears. Never revise an earlier reference.
            if let Some(index) = tools.iter().position(|t| t["function"]["name"] == name) {
                if index >= head { tool["function"]["defer_loading"] = json!(true); }
                if tools[index] != tool { continue; }
            } else {
                tool["function"]["defer_loading"] = json!(true);
                tools.push(tool);
                names.push(name.clone());
            }
            *part = json!({"type":"tool_reference","name":name});
        }
        // GLM dispatches on the first part of each output. Give adjacent
        // references one block, and keep mixed text/media in order.
        let reference = |p: &Value| p["type"] == "tool_reference";
        if glm && parts.iter().any(reference) && !parts.iter().all(reference) {
            let outputs = parts.chunk_by(|a, b| reference(a) == reference(b))
                .map(|run| json!({"output":run})).collect();
            *parts = outputs;
        }
    }
    if tools.len() != head { raw["tools"] = Value::Array(tools); }
}

// Keep a complete run of parallel results together so Kimi can still match
// and sort them by call id. A declaration replaces a system addition in place.
fn system_declarations(messages: &mut Vec<Value>, kimi: bool) {
    let mut pending = Vec::new();
    let mut out = Vec::with_capacity(messages.len());
    let flush = |out: &mut Vec<Value>, pending: &mut Vec<Value>| {
        if pending.is_empty() { return; }
        let mut declaration = json!({"role":"system","content":""});
        declaration[if kimi { "tools" } else { "cuteafd_message_tools" }] = Value::Array(std::mem::take(pending));
        out.push(declaration);
    };
    for mut message in messages.drain(..) {
        let result = message["role"] == "tool";
        if !result { flush(&mut out, &mut pending); }
        if let Some(parts) = message["content"].as_array_mut() {
            if result {
                parts.retain_mut(|p| {
                    if let Some(tool) = p.get_mut("cuteafd_definition") {
                        pending.push(tool.take());
                        false
                    } else { true }
                });
                if parts.is_empty() { message["content"] = json!(""); }
            } else if parts.iter().any(|p| p.get("cuteafd_definition").is_some()) {
                for part in parts.drain(..) {
                    if let Some(tool) = part.get("cuteafd_definition") {
                        pending.push(tool.clone());
                    } else {
                        flush(&mut out, &mut pending);
                        out.push(json!({"role":"system","content":[part]}));
                    }
                }
                continue;
            }
        }
        out.push(message);
    }
    flush(&mut out, &mut pending);
    *messages = out;
}
