//! Canonical tool grammar for the ID-delimited Qwen4 parser. JSON-encode
//! parameter values, including strings like "123" that would otherwise be
//! interpreted as numbers by the checkpoint's json.loads.
use super::output::{TOOL_CLOSE, TOOL_OPEN};
use anyhow::{Result, ensure};
use serde_json::{Map, Value, json};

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
                | "default"
                | "examples"
                | "$comment"
                | "minimum"
                | "maximum"
                | "exclusiveMinimum"
                | "exclusiveMaximum"
                | "pattern"
                | "minLength"
                | "maxLength"
                | "minItems"
                | "maxItems"
                | "anyOf"
        )),
        "unsupported Qwen4 property schema"
    );
    if let Some(pattern) = obj.get("pattern").and_then(Value::as_str) {
        ensure!(
            regex::Regex::new(pattern).is_ok(),
            "pattern outside regular-expression subset"
        );
    }
    if let Some(branches) = obj.get("anyOf").and_then(Value::as_array) {
        ensure!(
            obj.keys().all(|k| matches!(
                k.as_str(),
                "anyOf" | "title" | "description" | "default" | "examples" | "$comment"
            )),
            "combined anyOf assertions"
        );
        for branch in branches {
            check_property(branch)?;
        }
    }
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

pub(crate) struct FunctionGrammar {
    pub format: Value,
    /// `true` when `declared_parameters` built an ordered parameter grammar;
    /// `false` when it fell back to unconstrained `any_text`.
    pub constrained: bool,
}

pub(crate) fn function(name: &str, schema: &Value) -> Result<FunctionGrammar> {
    ensure!(
        !name.is_empty() && !name.contains(['>', '\r', '\n']),
        "unsupported Qwen4 function name"
    );
    let schema = schema
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("Qwen4 tool parameters must be an object schema"))?;
    ensure!(
        schema.get("type").is_none_or(|v| v == "object"),
        "Qwen4 tool parameters must describe an object"
    );
    match declared_parameters(name, schema) {
        Ok(format) => Ok(FunctionGrammar {
            format,
            constrained: true,
        }),
        Err(reason) => {
            // Keep this function's native envelope and leave its argument text
            // unconstrained. The API validates strict calls before emitting them.
            tracing::warn!(tool = name, %reason, "Qwen4 tool argument decoding is unconstrained for this schema");
            Ok(FunctionGrammar {
                format: json!({"type":"tag","begin":format!("\n<function={name}>\n"),"content":{"type":"any_text"},"end":"</function>\n"}),
                constrained: false,
            })
        }
    }
}

fn declared_parameters(name: &str, schema: &Map<String, Value>) -> Result<Value> {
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
    let required = schema
        .get("required")
        .map(|v| {
            v.as_array()
                .ok_or_else(|| anyhow::anyhow!("invalid required list"))
        })
        .transpose()?;
    let mut properties = schema
        .get("properties")
        .map(|v| {
            v.as_object()
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("invalid properties"))
        })
        .transpose()?
        .unwrap_or_default();
    // Required names can take their schema from additionalProperties.
    for key in required.into_iter().flatten() {
        let name = key
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("invalid required name"))?;
        if !properties.contains_key(name) {
            let extra = schema
                .get("additionalProperties")
                .cloned()
                .unwrap_or(Value::Bool(true));
            ensure!(
                extra != Value::Bool(false),
                "required property disallowed by additionalProperties"
            );
            properties.insert(name.to_owned(), extra);
        }
    }
    ensure!(
        !properties.is_empty() || schema.get("additionalProperties") == Some(&Value::Bool(false)),
        "open parameter object has no declared keys"
    );
    let mut elements =
        vec![json!({"type":"const_string", "value":format!("\n<function={name}>\n")})];
    for (key, spec) in &properties {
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
    // The official encoder appends consecutive calls without a separator.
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
