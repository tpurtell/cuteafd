//! Canonical tool grammar for the ID-delimited Qwen4 parser. JSON-encode
//! parameter values, including strings like "123" that would otherwise be
//! interpreted as numbers by the checkpoint's json.loads.
use super::output::{TOOL_CLOSE, TOOL_OPEN};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

/// XGrammar can widen unsupported JSON Schema assertions. Only hand it
/// property schemas whose semantics this tool grammar can enforce.
fn check_property(schema: &Value) -> Result<()> {
    if schema.is_boolean() {
        return Ok(());
    }
    let obj = schema
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("invalid Qwen4 property schema"))?;
    ensure!(
        obj.keys().all(|k| matches!(
            k.as_str(),
            "type"
                | "enum"
                | "const"
                | "items"
                | "properties"
                | "required"
                | "additionalProperties"
                | "description"
                | "title"
        )),
        "unsupported Qwen4 property schema"
    );
    if let Some(properties) = obj.get("properties") {
        for value in properties
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("invalid Qwen4 nested properties"))?
            .values()
        {
            check_property(value)?;
        }
    }
    for key in ["items", "additionalProperties"] {
        if let Some(child) = obj.get(key) {
            check_property(child)?;
        }
    }
    Ok(())
}

pub(crate) fn function(name: &str, schema: &Value) -> Result<Value> {
    ensure!(
        !name.is_empty() && !name.contains(['>', '\r', '\n']),
        "unsupported Qwen4 function name"
    );
    let schema = schema
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("Qwen4 tool parameters must be an object schema"))?;
    ensure!(
        schema.keys().all(|k| matches!(
            k.as_str(),
            "type"
                | "properties"
                | "required"
                | "additionalProperties"
                | "title"
                | "description"
                | "$schema"
                | "$defs"
                | "definitions"
        )),
        "unsupported Qwen4 root tool schema"
    );
    ensure!(
        schema.get("type").is_none_or(|v| v == "object"),
        "Qwen4 tool parameters must describe an object"
    );
    let required = schema
        .get("required")
        .map(|v| {
            v.as_array()
                .ok_or_else(|| anyhow::anyhow!("invalid required list"))
        })
        .transpose()?;
    let properties = schema
        .get("properties")
        .map(|v| {
            v.as_object()
                .ok_or_else(|| anyhow::anyhow!("invalid properties"))
        })
        .transpose()?;
    if let Some(keys) = required {
        ensure!(
            keys.iter().all(|k| k
                .as_str()
                .is_some_and(|n| properties.is_some_and(|p| p.contains_key(n)))),
            "Qwen4 tool grammar requires declared properties for required keys"
        );
    }
    let mut elements =
        vec![json!({"type":"const_string", "value":format!("\n<function={name}>\n")})];
    for (key, spec) in properties.into_iter().flatten() {
        ensure!(
            !key.contains(['>', '\r', '\n']),
            "unsupported Qwen4 XML parameter name"
        );
        check_property(spec)?;
        let param = json!({"type":"tag", "begin":format!("<parameter={key}>\n"),
            "content":{"type":"json_schema","json_schema":spec}, "end":"\n</parameter>\n"});
        elements.push(
            if required.is_some_and(|keys| keys.iter().any(|k| k == key)) {
                param
            } else {
                json!({"type":"optional","content":param})
            },
        );
    }
    elements.push(json!({"type":"const_string","value":"</function>\n"}));
    Ok(json!({"type":"sequence","elements":elements}))
}

pub(crate) fn calls(functions: Vec<Value>, parallel: bool) -> (Value, Value) {
    let call = json!({"type":"tag","begin":{"type":"token","token":TOOL_OPEN},"end":{"type":"token","token":TOOL_CLOSE},
        "content":{"type":"or","elements":functions}});
    let required = if parallel {
        json!({"type":"plus","content":call})
    } else {
        call.clone()
    };
    let optional = json!({"type":"token_triggered_tags","trigger_tokens":[TOOL_OPEN],"tags":[call],
        "at_least_one":false,"stop_after_first":!parallel});
    (required, optional)
}
