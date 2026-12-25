//! Tool grammar for the ID-delimited Qwen4 parser. The template writes strings
//! raw and other values as JSON, so the grammar offers raw text wherever
//! [`parameter_value`] reads it back as that string. Text it would read as
//! something else (a quoted string, or a number beside a string) has to be a
//! JSON string, which the parser accepts for every string parameter.
use super::output::{PARAMETER_END, TOOL_CLOSE, TOOL_OPEN, parameter_value};
use crate::openai::{constraints::compile_schema, tools::schema_kinds};
use anyhow::{Result, ensure};
use regex::Regex;
use serde_json::{Map, Value, json};
use std::sync::LazyLock;

/// Patterns whose matches contain neither a quote nor a line break: literals,
/// `\d`, `\w` and classes of letters, digits and plain punctuation.
static PLAIN_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\A(?:\\[dw./+*?()\[\]{}|$^-]|\[-?(?:[A-Za-z0-9]-[A-Za-z0-9]|\\[dw./+-]|[\w .:/@,;%#+])+-?\]|[\w :/@,;%#+*?{}()|^$-])*\z").unwrap()
});

/// The values `schema` lists (as TypeScript's unions do), if it lists all it
/// admits. Other keywords may still exclude some of them.
fn listed(schema: &Value) -> Option<Vec<Value>> {
    if let Some(value) = schema.get("const") { return Some(vec![value.clone()]); }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) { return Some(values.clone()); }
    match schema.get("type").and_then(Value::as_str) {
        Some("null") => return Some(vec![Value::Null]),
        Some("boolean") => return Some(vec![json!(true), json!(false)]),
        _ => {}
    }
    let branches = schema.get("anyOf").or_else(|| schema.get("oneOf"))?.as_array()?;
    Some(branches.iter().map(listed).collect::<Option<Vec<_>>>()?.concat())
}

/// `schema` with the lists of its branches cut to the values each branch
/// admits: the JSON grammar does not look at the keywords beside a list.
/// Alternatives left without a value go; `None` if none is left.
fn narrowed(schema: &Value) -> Option<Value> {
    let mut narrow = schema.clone();
    for key in ["anyOf", "oneOf"] {
        let Some(branches) = narrow.get_mut(key).and_then(Value::as_array_mut) else { continue };
        *branches = branches.iter().filter_map(|branch| {
            let constant = branch.get("const").map(std::slice::from_ref);
            let Some(values) = constant.or_else(|| branch.get("enum")?.as_array().map(Vec::as_slice)) else { return narrowed(branch) };
            let Ok(validator) = compile_schema(branch) else { return Some(branch.clone()) };
            let values: Vec<_> = values.iter().filter(|value| validator.is_valid(value)).collect();
            (!values.is_empty()).then(|| json!({"enum": values}))
        }).collect();
        if branches.is_empty() { return None; }
    }
    Some(narrow)
}

/// Whether `schema` has only a type and keywords that say nothing about text.
fn plain(schema: &Value) -> bool {
    schema.as_object().is_none_or(|object| object.keys().all(|key| matches!(key.as_str(),
        "type" | "items" | "properties" | "required" | "additionalProperties" | "minItems" | "maxItems"
            | "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum"
            | "title" | "description" | "default" | "examples" | "$comment")))
}

/// The content between a parameter's tags.
fn value(schema: &Value) -> Value {
    let as_json = json!({"type":"ds41_json_schema", "strict":true, "separators":[", ", ": "], "json_schema":narrowed(schema).unwrap_or_else(|| schema.clone())});
    let kinds = schema_kinds(schema, schema, 0);
    let admits = |kind| kinds.as_ref().is_none_or(|kinds| kinds.contains(kind));
    if !admits("string") {
        return as_json;
    }
    if let Some(mut members) = listed(schema) {
        if let Ok(validator) = compile_schema(schema) { members.retain(|member| validator.is_valid(member)); }
        let raw = |member: &Value| {
            let text = match member {
                Value::String(text) if text.contains(PARAMETER_END) || text.ends_with('\r') => return None,
                Value::String(text) => text.clone(),
                Value::Array(_) | Value::Object(_) => return None,
                scalar => scalar.to_string(),
            };
            let read = parameter_value(&text, Some(schema)).ok()?;
            (serde_json::from_str::<Value>(read.get()).ok()? == *member).then(|| json!({"type":"const_string", "value":text}))
        };
        if members.is_empty() {
            return as_json;
        }
        return json!({"type":"or", "elements":members.iter().map(|member| raw(member).unwrap_or_else(||
            json!({"type":"ds41_json_schema", "strict":true, "separators":[", ", ": "], "json_schema":{"const":member}}))).collect::<Vec<_>>()});
    }
    let text = json!({"type":"any_text", "excludes":[PARAMETER_END]});
    let only_text = kinds.as_ref().is_some_and(|kinds| kinds.len() == 1);
    let (shortest, longest) = (schema.get("minLength").and_then(Value::as_u64).unwrap_or(0), schema.get("maxLength").and_then(Value::as_u64));
    if let Some(pattern) = schema.get("pattern").and_then(Value::as_str) {
        return if only_text && shortest == 0 && longest.is_none() && PLAIN_PATTERN.is_match(pattern) {
            json!({"type":"regex", "pattern":pattern})
        } else {
            as_json
        };
    }
    if shortest > 0 || longest.is_some() {
        if !only_text || longest.is_some_and(|longest| longest < shortest.max(1)) {
            return as_json;
        }
        // The counted characters stay on one line, away from the closing tag.
        let raw = match longest {
            Some(longest) => json!({"type":"regex", "pattern":format!("[^\"\\n\\r][^\\n\\r]{{{},{}}}", shortest.max(1) - 1, longest - 1)}),
            None => json!({"type":"sequence", "elements":[
                {"type":"regex", "pattern":format!("[^\"\\n][^\\n]{{{0},{0}}}", shortest - 1)}, text]}),
        };
        let mut elements = vec![raw, as_json];
        if shortest == 0 { elements.push(json!({"type":"const_string", "value":""})); }
        return json!({"type":"or", "elements":elements});
    }
    // Raw text needs a branch that admits any string, and no branch in doubt.
    let branches = schema.get("anyOf").and_then(Value::as_array).map_or(std::slice::from_ref(schema), Vec::as_slice);
    let any_string = |branch: &Value| plain(branch) && schema_kinds(branch, branch, 0).is_none_or(|kinds| kinds.contains("string"));
    if !branches.iter().any(any_string) || !branches.iter().all(|branch| plain(branch) || listed(branch).is_some()) {
        return as_json;
    }
    if only_text {
        return text;
    }
    // A raw word of JSON may be read as a value that no branch admits.
    let Ok(validator) = compile_schema(schema) else { return as_json };
    let admitted = |word: &&str| parameter_value(word, Some(schema)).ok()
        .and_then(|read| serde_json::from_str(read.get()).ok()).is_some_and(|value: Value| validator.is_valid(&value));
    if !["true", "false", "null"].iter().all(admitted) {
        return as_json;
    }
    // Raw text must not start like a value of another admitted kind.
    let starts: String = [("number", "\\-0-9"), ("array", "\\["), ("object", "{")].into_iter()
        .filter(|(kind, _)| admits(kind)).map(|(_, starts)| starts).collect();
    if starts.is_empty() {
        return text;
    }
    json!({"type":"or", "elements":[as_json, {"type":"const_string", "value":""},
        {"type":"sequence", "elements":[{"type":"regex", "pattern":format!("[^\\n{starts}]")}, text]}]})
}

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
                | "oneOf"
        )),
        "unsupported Qwen4 property schema"
    );
    if let Some(pattern) = obj.get("pattern").and_then(Value::as_str) {
        ensure!(
            regex::Regex::new(pattern).is_ok(),
            "pattern outside regular-expression subset"
        );
    }
    if obj.contains_key("oneOf") {
        // The grammar takes any branch, which is the same if no two share a value.
        let values = listed(schema).ok_or_else(|| anyhow::anyhow!("oneOf without listed values"))?;
        ensure!(
            values.iter().enumerate().all(|(at, value)| !values[..at].contains(value)),
            "oneOf with overlapping branches"
        );
    }
    if let Some(branches) = obj.get("anyOf").or_else(|| obj.get("oneOf")).and_then(Value::as_array) {
        ensure!(
            obj.contains_key("anyOf") != obj.contains_key("oneOf") && obj.keys().all(|k| matches!(
                k.as_str(),
                "anyOf" | "oneOf" | "title" | "description" | "default" | "examples" | "$comment"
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
    /// `true` when `declared_parameters` built an ordered parameter grammar
    /// (enabling per-parameter argument streaming on streamed requests);
    /// `false` when it fell back to unconstrained `any_text` (held atomically).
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
            "content":value(spec), "end":"\n</parameter>\n"});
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
