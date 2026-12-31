//! What a tool's schema says about a parameter that the model writes as raw text.
use super::{chat::glm5::template::python_json, constraints::compile_schema, tools::{schema_kinds, value_kind}};
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::{json, Value};
use std::collections::HashSet;

/// How to read a parameter's text.
pub(crate) enum Declared<'a> {
    /// Always text.
    Text,
    /// Text or another value: see [`mixed_value`].
    Mixed(&'a Value, &'a Value),
    /// JSON.
    Json,
    /// The schema says nothing about the type.
    Untyped,
}

impl<'a> Declared<'a> {
    pub fn of(schema: &'a Value, root: &'a Value) -> Self {
        match schema_kinds(schema, root, 0) {
            Some(kinds) if !kinds.contains("string") => Self::Json,
            Some(kinds) if kinds.len() == 1 => Self::Text,
            Some(_) => Self::Mixed(schema, root),
            None if ["type", "anyOf", "oneOf", "allOf", "enum", "const"].iter().any(|key| schema.get(*key).is_some()) => Self::Json,
            None => Self::Untyped,
        }
    }

    /// Parameter `key` of `tool`; `None` if it is not declared.
    pub fn parameter(tools: &'a [ToolDefinition], tool: &str, key: &str) -> Option<Self> {
        let root = &tools.iter().find(|definition| definition.name == tool)?.parameters;
        let (mut object, mut seen) = (root, HashSet::new());
        loop {
            if let Some(schema) = object.get("properties").and_then(|properties| properties.get(key)) {
                return Some(Self::of(schema, root));
            }
            object = match object.get("$ref").and_then(Value::as_str).and_then(|r| r.strip_prefix('#')) {
                Some(pointer) => root.pointer(pointer).filter(|_| seen.insert(pointer))?,
                None => match object.get("allOf")?.as_array()?.as_slice() { [only] => only, _ => return None },
            };
        }
    }
}

/// The value that `text` stands for where the schema admits text and other
/// values: the value that a template writes like this, if the schema admits it,
/// else the text. With `python` the template writes `None`, `True` and `False`;
/// JSON's words still count, as in the official parsers.
pub(crate) fn mixed_value(text: &str, schema: &Value, root: &Value, python: bool) -> Value {
    let word = match text {
        "None" if python => Some(Value::Null),
        "True" if python => Some(json!(true)),
        "False" if python => Some(json!(false)),
        _ => None,
    };
    word.or_else(|| serde_json::from_str(text).ok().filter(|value: &Value| !value.is_string() && python_json(value, false) == text))
        .filter(|value| admits(schema, root, value))
        .unwrap_or_else(|| text.into())
}

fn admits(schema: &Value, root: &Value, value: &Value) -> bool {
    let mut scoped = schema.clone();
    if let Some(object) = scoped.as_object_mut() {
        for keyword in ["$schema", "$defs", "definitions"] {
            if let Some(value) = root.get(keyword) { object.entry(keyword).or_insert_with(|| value.clone()); }
        }
    }
    match compile_schema(&scoped) {
        Ok(validator) => validator.is_valid(value),
        Err(_) => schema_kinds(schema, root, 0).is_none_or(|kinds| kinds.contains(value_kind(value))),
    }
}

/// `schema` with every list of values cut to the ones that the keywords beside
/// it admit, which the grammars do not look at. Alternatives left without a
/// value go; `None` if none is left. Elsewhere a schema without a value stays
/// as it is: a grammar without any token would break the turn.
pub(crate) fn narrowed(schema: &Value) -> Option<Value> {
    let Some(object) = schema.as_object() else { return Some(schema.clone()) };
    let mut narrow = object.clone();
    let constant = object.get("const").map(std::slice::from_ref);
    if let Some(values) = constant.or_else(|| object.get("enum")?.as_array().map(Vec::as_slice)) {
        if let Ok(validator) = compile_schema(schema) {
            let admitted: Vec<_> = values.iter().filter(|value| validator.is_valid(value)).collect();
            if admitted.is_empty() { return None; }
            if admitted.len() < values.len() { narrow.insert("enum".into(), json!(admitted)); }
        }
    }
    for key in ["anyOf", "oneOf"] {
        let Some(branches) = narrow.get_mut(key).and_then(Value::as_array_mut) else { continue };
        *branches = branches.iter().filter_map(narrowed).collect();
        if branches.is_empty() { return None; }
    }
    let shrink = |child: &mut Value| if let Some(narrow) = narrowed(child) { *child = narrow; };
    for (key, child) in &mut narrow {
        match (key.as_str(), child) {
            ("properties" | "patternProperties" | "$defs" | "definitions", Value::Object(children)) => children.values_mut().for_each(shrink),
            ("allOf" | "prefixItems", Value::Array(children)) => children.iter_mut().for_each(shrink),
            ("items" | "additionalProperties", child) => shrink(child),
            _ => {}
        }
    }
    Some(Value::Object(narrow))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_is_read_where_the_schema_admits_it() {
        let root = json!({"$defs": {"note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "thread": {"anyOf": [{"type": "string"}, {"type": "null"}, {"$ref": "#/$defs/thread"}]}}});
        let read = |text: &str, schema: Value, python| mixed_value(text, &schema, &root, python);
        let (optional, count) = (json!({"$ref": "#/$defs/note"}), json!({"type": ["string", "integer"]}));
        for (text, schema, python, value) in [
            ("null", &optional, false, Value::Null), ("None", &optional, false, json!("None")), ("None", &optional, true, Value::Null),
            ("null", &optional, true, Value::Null), (" null", &optional, false, json!(" null")), ("true", &optional, true, json!("true")),
            ("True", &optional, true, json!("True")), ("\"null\"", &optional, false, json!("\"null\"")),
            ("42", &count, false, json!(42)), ("1.5", &count, false, json!("1.5")), ("042", &count, false, json!("042")),
            // A number that the next prompt would write as 100000.0.
            ("1e5", &json!({"type": ["string", "number"]}), false, json!("1e5")),
            ("True", &json!({"type": ["string", "boolean"]}), true, json!(true)),
            ("false", &json!({"anyOf": [{"type": "string"}, {"const": true}]}), false, json!("false")),
            ("{\"a\": 1}", &json!({"type": ["string", "object"]}), false, json!({"a": 1})),
            ("{\"a\":1}", &json!({"type": ["string", "object"]}), false, json!("{\"a\":1}")),
            ("[1, 2]", &json!({"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}), false, json!("[1, 2]")),
            // A reference that leads back to itself.
            ("null", &json!({"$ref": "#/$defs/thread"}), false, Value::Null),
            // A reference that leads nowhere.
            ("null", &json!({"anyOf": [{"type": "string"}, {"type": "null"}, {"$ref": "#/nowhere", "type": "integer"}]}), false, Value::Null),
        ] {
            assert_eq!(read(text, schema.clone(), python), value, "{text} for {schema}, python {python}");
        }
    }

    #[test]
    fn lists_keep_the_values_that_their_own_schema_admits() {
        let odd = json!({"anyOf": [{"type": "integer"}, {"type": "string", "const": true}]});
        let plain = json!({"anyOf": [{"type": "integer"}]});
        let nothing = json!({"type": "string", "const": true});
        for (schema, narrow) in [
            (odd.clone(), Some(plain.clone())),
            (json!({"type": "array", "items": odd}), Some(json!({"type": "array", "items": plain}))),
            (json!({"properties": {"k": odd}, "$defs": {"d": odd}}), Some(json!({"properties": {"k": plain}, "$defs": {"d": plain}}))),
            (json!({"type": "string", "enum": ["a", "long"], "maxLength": 1}), Some(json!({"type": "string", "enum": ["a"], "maxLength": 1}))),
            // What stands beside the list stays: the kind of the root, and definitions, which others refer to.
            (json!({"type": "object", "properties": {"k": {"maxLength": 1}}, "enum": [{"k": "a"}, {"k": "long"}], "$defs": {"d": odd}}),
                Some(json!({"type": "object", "properties": {"k": {"maxLength": 1}}, "enum": [{"k": "a"}], "$defs": {"d": plain}}))),
            (json!({"type": "string", "enum": ["a", "b"], "description": "x"}), Some(json!({"type": "string", "enum": ["a", "b"], "description": "x"}))),
            (json!({"oneOf": [{"anyOf": [nothing]}]}), None),
            (json!({"properties": {"k": nothing}}), Some(json!({"properties": {"k": nothing}}))),
            (json!(true), Some(json!(true))),
        ] {
            assert_eq!(narrowed(&schema), narrow, "{schema}");
        }
    }

    /// Every parser of raw values, with streaming on and off, cut at each character.
    #[test]
    fn text_or_another_value_arrives_alike_in_every_family() {
        use crate::openai::chat::*;
        use deepseek_recipe::stream::OutputChunk;
        let definition = ToolDefinition { name: "f".into(), description: None, strict: None, parameters: json!({"type": "object",
            "properties": {"note": {"$ref": "#/$defs/note"}, "size": {"type": ["string", "integer"]}, "text": {"type": "string"},
                "list": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
                "odd": {"anyOf": [{"type": "integer"}, {"anyOf": [{"type": "string", "const": true}]}]}},
            "$defs": {"note": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}) };
        let tools = Some(vec![definition]);
        let python = qwen4::CallForm { style: "qwen_lines_python", ..Default::default() };
        let joined = qwen4::CallForm { style: "qwen_joined", line: "", after_reasoning: "", separator: "" };
        let qwen = |form, stream| Box::new(qwen4::QwenOutputParser::with_stream_args(qwen4::QwenParserOptions {
            tools: tools.clone(), ..Default::default() }, stream).with_call_form(form)) as Box<dyn glm5::TextParser>;
        let glm = |stream| glm5::GlmOutputParser::with_stream_args(glm5::GlmParserOptions { tools: tools.clone(), ..Default::default() }, stream);
        // Before the call, before a name, before and after a value, after the call; and what null looks like.
        type Form = ([&'static str; 5], &'static str);
        let lines: Form = (["<tool_call>\n<function=f>\n", "<parameter=", ">\n", "\n</parameter>\n", "</function>\n</tool_call>"], "null");
        let tags: Form = (["<tool_call>f", "<arg_key>", "</arg_key><arg_value>", "</arg_value>", "</tool_call>"], "null");
        for stream in [false, true] {
            let families: Vec<(&str, Form, Box<dyn glm5::TextParser>)> = vec![
                ("qwen", lines, qwen(Default::default(), stream)),
                ("qwen, python", (lines.0, "None"), qwen(python, stream)),
                ("mimo", (["<tool_call><function=f>", "<parameter=", ">", "</parameter>", "</function></tool_call>"], "null"), qwen(joined, stream)),
                ("step5", (["r</think><tool_call>\n<function=f>\n", lines.0[1], lines.0[2], lines.0[3], lines.0[4]], "None"),
                    Box::new(step5::Step5OutputParser::with_stream_args(step5::Step5ParserOptions { thinking: true, tools: tools.clone(), ..Default::default() }, stream))),
                ("glm", tags, Box::new(glm(stream))),
                ("ling", tags, Box::new(glm(stream).with_ling_roles())),
                ("muse", ([" to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n", "<atem:parameter name=\"", "\">", "</atem:parameter>\n",
                    "</atem:invoke>\n</atem:function_calls>"], "null"),
                    Box::new(muse::MuseOutputParser::with_stream_args(muse::MuseParserOptions { tools: tools.clone(), ..Default::default() }, stream))),
                ("hy4", (["<tool_calls:opensource><tool_call:opensource>f", "<arg_key:opensource>", "</arg_key:opensource><arg_value:opensource>",
                    "</arg_value:opensource>", "</tool_call:opensource></tool_calls:opensource>"], "null"),
                    Box::new(hy4_flash::Hy4OutputParser::with_stream_args(hy4_flash::Hy4ParserOptions { tools: tools.clone(), ..Default::default() }, stream))),
            ];
            for (name, ([open, key, value, close, end], null), mut parser) in families {
                let mut wire = open.to_owned();
                for (parameter, text) in [("note", null), ("size", "42"), ("text", "null"), ("list", "[it\"s] none"), ("odd", "42")] {
                    wire += &[key, parameter, value, text, close].concat();
                }
                let mut chunks: Vec<_> = (wire + end).chars().flat_map(|c| parser.push(&c.to_string())).collect();
                chunks.extend(parser.finish());
                let arguments: String = chunks.iter().map(|chunk| match chunk {
                    OutputChunk::ToolCall { arguments, .. } => arguments.as_str(),
                    OutputChunk::ToolArgumentsDelta { content } => content.as_str(),
                    _ => "",
                }).collect();
                assert_eq!(serde_json::from_str::<Value>(&arguments).unwrap_or_else(|error| panic!("{name}: {error}: {chunks:?}")),
                    json!({"note": null, "size": 42, "text": "null", "list": "[it\"s] none", "odd": 42}), "{name}, streaming {stream}");
            }
        }
    }
}
