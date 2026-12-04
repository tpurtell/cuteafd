use super::{Segment, as_text, data, protocol, python_json, whitespace};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::HashMap;

pub(super) fn tool_definitions(tools: &[Value], out: &mut Vec<Segment>) -> Result<()> {
    out.push(protocol("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"));
    for tool in tools {
        ensure!(tool.is_object(), "expected Qwen4 tool schema object");
        let schema = if tool["type"] == "function" && tool.get("function").is_some() {
            tool.clone()
        } else {
            json!({"type": "function", "function": tool.get("function").unwrap_or(tool)})
        };
        out.extend([data(&python_json(&schema, false)), protocol("\n")]);
    }
    out.extend([
        protocol("</tools>\n\nIf you choose to call a function, use exactly this format:\n"),
        protocol("<tool_call>\n"),
        data("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"),
        protocol("</tool_call>"),
    ]);
    Ok(())
}

pub(super) fn calls(calls: &Value, out: &mut Vec<Segment>) -> Result<()> {
    if calls.is_null() {
        return Ok(());
    }
    for call in calls.as_array().context("tool_calls must be an array")? {
        ensure!(call.is_object(), "expected tool call object");
        let function = call.get("function").filter(|v| v.is_object()).unwrap_or(call);
        let name =
            function.get("name").map(Value::as_str).unwrap_or(Some("")).context("expected tool name string")?;
        let mut body = format!("<function={name}>\n");
        let arguments = &function["arguments"];
        let parsed;
        let arguments = match arguments.as_str() {
            Some(raw) if raw.trim_matches(whitespace).is_empty() => &Value::Null,
            Some(raw) => {
                parsed = serde_json::from_str(raw).context("invalid tool arguments JSON")?;
                &parsed
            }
            None => arguments,
        };
        let objects = match arguments {
            Value::Array(list) => list.as_slice(),
            Value::Object(_) => std::slice::from_ref(arguments),
            Value::Null
                if function["arguments"].is_null()
                    || function["arguments"].as_str().is_some_and(|s| s.trim_matches(whitespace).is_empty()) =>
            {
                &[]
            }
            _ => anyhow::bail!("expected tool arguments object or list of objects"),
        };
        for object in objects {
            for (key, value) in object.as_object().context("expected object in tool argument list")? {
                body.push_str(&format!("<parameter={key}>\n{}\n</parameter>\n", as_text(value)));
            }
        }
        body.push_str("</function>\n");
        out.extend([protocol("<tool_call>\n"), Segment::Data(body), protocol("</tool_call>")]);
    }
    Ok(())
}

fn id(value: &Value) -> Result<Option<String>> {
    Ok(match value {
        Value::Null => None,
        Value::Bool(b) => Some(if *b { "True" } else { "False" }.to_owned()),
        Value::String(_) | Value::Number(_) => Some(as_text(value)),
        _ => anyhow::bail!("tool call identifiers must be scalar"),
    })
}

/// Stable-sort a consecutive result run only when every result resolves to a call
/// in the most recent assistant turn. Other roles retain their positions.
pub(super) fn ordered_messages(messages: &[Value]) -> Result<Vec<&Value>> {
    let mut result = Vec::with_capacity(messages.len());
    let mut positions = HashMap::new();
    let mut index = 0;
    while index < messages.len() {
        let message = &messages[index];
        if message["role"] == "assistant" {
            positions.clear();
            if !message["tool_calls"].is_null() {
                for (n, call) in
                    message["tool_calls"].as_array().context("tool_calls must be an array")?.iter().enumerate()
                {
                    if let Some(key) = id(&call["id"])? {
                        positions.entry(key).or_insert(n);
                    }
                }
            }
        }
        if message["role"] != "tool" {
            result.push(message);
            index += 1;
            continue;
        }
        let start = index;
        while index < messages.len() && messages[index]["role"] == "tool" {
            index += 1;
        }
        let mut run = Vec::with_capacity(index - start);
        for m in &messages[start..index] {
            let key = id(m.get("tool_call_id").unwrap_or(&m["id"]))?;
            let position = key.and_then(|key| positions.get(&key).copied());
            run.push((position, m));
        }
        if run.iter().all(|(position, _)| position.is_some()) {
            run.sort_by_key(|(position, _)| *position);
        }
        result.extend(run.into_iter().map(|(_, m)| m));
    }
    Ok(result)
}
