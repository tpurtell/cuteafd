use anyhow::{ensure, Context, Result};
use deepseek_recipe_core::tools::{ToolChoice, ToolDefinition};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub(super) struct Selection { pub required: bool, name: Option<String> }
impl Selection {
    pub fn extract(request: &mut deepseek_recipe::openai::ChatCompletionRequest) -> Self {
        use deepseek_recipe::openai::chat_completion::request::{ChatCompletionToolChoiceOption as Choice, ChatCompletionToolChoiceMode as Mode};
        let (required, name) = match request.tool_choice.as_ref() {
            Some(Choice::Named(choice)) => (true, Some(choice.function.name.clone())),
            Some(Choice::Mode(Mode::Required)) => (true, None),
            _ => (false, None),
        };
        // Leave the assistant outside the calls block so it can think first.
        // Native constraints enforce selection after the reasoning terminator.
        if required { request.tool_choice = Some(Choice::Mode(Mode::Auto)); }
        Self { required, name }
    }
    /// The tool a named `tool_choice` selected.
    pub fn name(&self) -> Option<&str> { self.name.as_deref() }
    pub fn apply(&self, tools: &mut Vec<ToolDefinition>) -> Result<()> {
        if let Some(name) = &self.name {
            ensure!(tools.iter().any(|tool| &tool.name == name), "tool_choice: no tool named '{name}' was specified");
            tools.retain(|tool| &tool.name == name);
        }
        ensure!(!self.required || !tools.is_empty(), "required tool_choice needs at least one tool");
        Ok(())
    }
}

/// Tool-call markup a model family emits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolSyntax {
    /// DeepSeek V4/V4.1 `<｜DSML｜ calls>` blocks (engine-side schema grammar).
    Dsml,
    /// GLM `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`
    /// (XGrammar's native `glm_xml` JSON-schema style, as glmrt served it).
    GlmXml,
    /// Qwen3-Coder `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`
    /// (XGrammar's `qwen_xml` style, as its `qwen_3_5` structural tag).
    QwenXml,
    Qwen4Moe,
    /// Kimi XTML; assisted decoding uses its native JSON-object call form.
    KimiXtml,
    /// Muse `<atem:function_calls>` in a tool-addressed message
    /// (`muse_tool_schema`, the project's native atem parameter grammar).
    MuseAtem,
    /// Mistral `[TOOL_CALLS]NAME[ARGS]{json}`, calls back to back.
    MistralCalls,
    /// MiniMax namespaced recursive XML; never another family's grammar.
    MiniMaxXml,
    /// Inkling native channel containing {name, args}.
    InklingJson,
    /// Ergo <ctrl3>{"name":...,"arguments":{...}}<ctrl4>, repeated calls.
    ErgoJson,
    /// Hy4 / Hy4-flash `<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource></tool_call:opensource></tool_calls:opensource>`
    /// delimited by resolved added-token IDs so XGrammar never allows BPE-spelled XML tags.
    Hy4Xml(super::chat::hy4_flash::Hy4ToolTokens),
    /// ERNIE `<ernie:tool_call>\n<invoke name="NAME"><parameter name="k">v</parameter></invoke>\n</ernie:tool_call>`:
    /// raw string values, JSON otherwise (XGrammar's `minimax_xml` parameter style).
    ErnieXml,
}

/// Per-tool grammar enforcement outcome decided during constraint construction.
/// Drives shared [`CompletionValidator`] atomic emission across every family
/// instead of syntax-specific checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolGrammarOutcome {
    /// Declared tool grammar enforces the call envelope and argument schema
    /// without falling back to unconstrained text. Streamed requests may emit
    /// incremental argument deltas.
    Constrained,
    /// No tool grammar was generated for this request (`format: None`).
    Unconstrained,
    /// A request constraint or strict schema was requested, but this tool's
    /// argument decoding fell back to unconstrained or non-schema decoding
    /// (for example Qwen4 MoE `any_text`, MiniMax optional schema fallback, or
    /// Hy4 regex-only syntax).
    Fallback,
}

impl ToolGrammarOutcome {
    /// Whether calls with this grammar outcome must be held and validated
    /// atomically before any tool-call delta leaves the API.
    pub fn is_atomic(self) -> bool {
        !matches!(self, Self::Constrained)
    }
}

pub(super) struct ToolConstraints {
    pub required: bool,
    /// At least one tool call: the required branch, or the tool alternative
    /// to a response format.
    pub format: Option<Value>,
    /// Free text until a call trigger, then tool calls only.
    pub triggered: Option<Value>,
    parallel: bool,
    outcomes: BTreeMap<String, ToolGrammarOutcome>,
    validators: BTreeMap<String, Option<jsonschema::JSONSchema>>,
}

/// The template's `esc_header`: a recipient name as the header prints it.
pub(super) fn muse_header(name: &str) -> String {
    name.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
        .replace("<audio>", "< audio>").replace(['\r', '\n'], " ")
}

/// The template's `esc_attr`: a name as the invoke attribute prints it.
pub(super) fn muse_attribute(name: &str) -> String {
    muse_header(name).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;")
        .replace('<', "&lt;").replace('>', "&gt;")
}

/// Optional non-strict assistance may fall back to native parsing for schema
/// forms the recursive XML grammar cannot represent. Other families widen a
/// non-strict schema to an unrestricted object; MiniMax cannot pair arbitrary
/// additional XML names, so it keeps the declaration but omits that grammar.
fn minimax_schema_supported(schema: &Value) -> bool {
    let Some(object) = schema.as_object() else { return schema == &Value::Bool(true) };
    if ["oneOf", "allOf", "patternProperties", "propertyNames", "dependentRequired", "dependentSchemas",
        "if", "then", "else", "not", "contains", "minContains", "maxContains", "uniqueItems", "multipleOf", "unevaluatedProperties"]
        .iter().any(|key| object.contains_key(*key)) { return false; }
    for primary in ["$ref", "anyOf", "enum", "const"] {
        if !object.contains_key(primary) { continue; }
        if object.keys().any(|key| key != primary && !["title", "description", "default", "examples", "$defs", "definitions",
            "$schema", "$id", "$comment", "deprecated"].contains(&key.as_str())
            && !(key == "type" && matches!(primary, "enum" | "const"))) { return false; }
        if let Some(kind) = object.get("type").and_then(Value::as_str) {
            let matches = |value: &Value| match kind {
                "string" => value.is_string(), "boolean" => value.is_boolean(), "number" => value.is_number(),
                "integer" => value.as_f64().is_some_and(|n| n.fract() == 0.0), "null" => value.is_null(), _ => false,
            };
            if object.get("enum").and_then(Value::as_array).is_some_and(|values| values.iter().any(|v| !matches(v)))
                || object.get("const").is_some_and(|v| !matches(v)) { return false; }
        }
    }
    if object.get("type").and_then(Value::as_array).is_some_and(|types| types.iter().any(|t| t == "object" || t == "array")) {
        return false;
    }
    if let Some(branches) = object.get("anyOf").and_then(Value::as_array) {
        if branches.iter().any(|branch| branch.get("$ref").is_some() || matches!(branch["type"].as_str(), Some("object" | "array"))
            || (branch["type"] != "null" && !minimax_schema_supported(branch))) { return false; }
    }
    if object.contains_key("format") && object.contains_key("pattern") { return false; }
    if object.get("type").is_some_and(|v| v == "null") { return false; }
    let properties = object.get("properties").and_then(Value::as_object);
    if let Some(required) = object.get("required").and_then(Value::as_array) {
        for name in required {
            let Some(property) = name.as_str().and_then(|name| properties.and_then(|p| p.get(name))) else { return false };
            if property["type"] == "null" || property.get("const") == Some(&Value::Null) { return false; }
        }
    }
    if object.get("minProperties").and_then(Value::as_u64).is_some_and(|n| n as usize > properties.map_or(0, |p| p.len())) {
        return false;
    }
    if properties.is_some_and(|p| p.values().any(|v| !minimax_schema_supported(v))) { return false; }
    if object.get("items").is_some_and(|v| !minimax_schema_supported(v)) { return false; }
    if object.get("prefixItems").and_then(Value::as_array).is_some_and(|items| items.iter().any(|v| !minimax_schema_supported(v))) { return false; }
    // Refs, container constants and enums need native resolution/validation;
    // optional non-strict mode conservatively leaves them unconstrained.
    if object.contains_key("$ref") || object.get("const").is_some_and(|v| v.is_array() || v.is_object()) { return false; }
    if object.get("enum").and_then(Value::as_array).is_some_and(|v| v.iter().any(|v| v.is_array() || v.is_object())) { return false; }
    true
}

/// JSON kinds a schema admits (`None`: any), for ERNIE's raw/JSON parameters.
fn ernie_kinds(schema: &Value, root: &Value, depth: usize) -> Option<std::collections::BTreeSet<&'static str>> {
    let kind = |value: &Value| match value {
        Value::Null => "null", Value::Bool(_) => "boolean", Value::Number(_) => "number",
        Value::String(_) => "string", Value::Array(_) => "array", Value::Object(_) => "object",
    };
    let object = match schema {
        Value::Bool(false) => return Some(Default::default()),
        Value::Object(object) if depth < 32 => object,
        _ => return None,
    };
    if let Some(target) = object.get("$ref").and_then(Value::as_str).and_then(|r| r.strip_prefix('#')).and_then(|r| root.pointer(r)) {
        return ernie_kinds(target, root, depth + 1);
    }
    if let Some(value) = object.get("const") { return Some([kind(value)].into()); }
    if let Some(values) = object.get("enum").and_then(Value::as_array) { return Some(values.iter().map(kind).collect()); }
    match object.get("type") {
        Some(Value::String(name)) => return Some([name_kind(name)].into()),
        Some(Value::Array(names)) => return Some(names.iter().filter_map(Value::as_str).map(name_kind).collect()),
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = object.get(key).and_then(Value::as_array) {
            let mut kinds = std::collections::BTreeSet::new();
            for branch in branches { kinds.extend(ernie_kinds(branch, root, depth + 1)?); }
            return Some(kinds);
        }
    }
    if let Some(branches) = object.get("allOf").and_then(Value::as_array) {
        return branches.iter().filter_map(|branch| ernie_kinds(branch, root, depth + 1))
            .reduce(|kinds, other| kinds.intersection(&other).copied().collect());
    }
    None
}

fn name_kind(name: &str) -> &'static str {
    match name { "integer" | "number" => "number", "string" => "string", "boolean" => "boolean",
        "null" => "null", "array" => "array", "object" => "object", _ => "unknown" }
}

/// ERNIE writes a string parameter raw and others as JSON, and its decoder
/// rejects a value both readings satisfy. A grammar cannot keep a string
/// branch from spelling a JSON value, so constrained decoding refuses any
/// declared parameter that admits a string beside another kind (or anything).
fn ernie_unresolvable(parameters: &Value) -> Option<String> {
    let properties = parameters.get("properties").and_then(Value::as_object)?;
    properties.iter().find(|(_, property)| ernie_kinds(property, parameters, 0)
        .is_none_or(|kinds| kinds.contains("string") && kinds.len() > 1)).map(|(name, _)| name.clone())
}

/// A root `patternProperties` pattern that matches a declared parameter (or
/// does not compile): the grammar could not keep its constraint.
fn ernie_pattern_overlap(parameters: &Value) -> Option<String> {
    let patterns = parameters.get("patternProperties").and_then(Value::as_object)?;
    let names: Vec<&String> = parameters.get("properties").and_then(Value::as_object).into_iter().flatten().map(|(k, _)| k).collect();
    patterns.keys().find(|pattern| regex::Regex::new(pattern)
        .map_or(true, |regex| names.iter().any(|name| regex.is_match(name)))).cloned()
}

/// The grammar's parameter object: the tool's own schema, declared names only
/// (a valid subset; the decoder resolves undeclared names without a schema).
/// Root `patternProperties` and `additionalProperties` then govern no emitted
/// name, so dropping them loses nothing; overlapping patterns are refused.
fn ernie_grammar_schema(parameters: &Value) -> Value {
    let mut schema = if parameters.is_object() { parameters.clone() } else { json!({}) };
    let object = schema.as_object_mut().expect("object");
    object.entry("type").or_insert_with(|| json!("object"));
    object.entry("properties").or_insert_with(|| json!({}));
    object.insert("additionalProperties".into(), json!(false));
    object.remove("patternProperties");
    schema
}

impl ToolConstraints {
    pub fn new(tools: &[ToolDefinition], choice: ToolChoice, required: bool, parallel: bool, assistance: bool,
        syntax: ToolSyntax) -> Result<Option<Self>> {
        if tools.is_empty() || choice == ToolChoice::None { return Ok(None); }
        let mut outcomes = BTreeMap::new();
        let mut validators = BTreeMap::new();
        let mut tags = Vec::new();
        let mut strict_requested = false;
        let optional_minimax_fallback = syntax == ToolSyntax::MiniMaxXml && !required
            && !tools.iter().any(|tool| tool.strict.unwrap_or(false))
            && tools.iter().any(|tool| !minimax_schema_supported(&tool.parameters));
        let constrained = !optional_minimax_fallback
            && (assistance || required || tools.iter().any(|tool| tool.strict.unwrap_or(false)));
        for tool in tools {
            let strict = tool.strict.unwrap_or(false);
            strict_requested |= strict;
            if syntax == ToolSyntax::ErnieXml && constrained {
                if let Some(pattern) = ernie_pattern_overlap(&tool.parameters) {
                    anyhow::bail!("tool {}: patternProperties {pattern:?} applies to declared parameters, which ERNIE's \
                        constrained grammar cannot express; declare those constraints on the parameters", tool.name);
                }
                if let Some(name) = ernie_unresolvable(&tool.parameters) {
                    anyhow::bail!("tool {}: parameter {name} admits a string and another JSON type, which ERNIE's \
                        decoder cannot tell apart under constrained decoding; give it one type", tool.name);
                }
            }
            let schema = if syntax == ToolSyntax::ErnieXml { ernie_grammar_schema(&tool.parameters) }
                else if strict || syntax == ToolSyntax::MiniMaxXml { tool.parameters.clone() }
                else { json!({"type":"object", "additionalProperties":true}) };
            let validator = if strict { Some(super::constraints::compile_schema(&tool.parameters)
                .with_context(|| format!("invalid parameters for tool {}", tool.name))?) } else { None };
            validators.insert(tool.name.clone(), validator);
            let mut outcome = if optional_minimax_fallback {
                ToolGrammarOutcome::Fallback
            } else if constrained {
                ToolGrammarOutcome::Constrained
            } else {
                ToolGrammarOutcome::Unconstrained
            };
            tags.push(match syntax {
                ToolSyntax::ErgoJson => {
                    let args = if schema.get("type").is_none() && schema.as_object().is_some_and(|s| s.is_empty()) {
                        json!({"type":"object"})
                    } else { schema };
                    json!({"type":"tag", "begin":"<ctrl3>",
                        "content":{"type":"ds41_json_schema", "strict":true, "json_schema":{
                            "type":"object", "properties":{"name":{"const":tool.name}, "arguments":args},
                            "required":["name","arguments"], "additionalProperties":false}},
                        "end":"<ctrl4>"})
                }
                ToolSyntax::InklingJson => {
                    // xgrammar v0.2.3 widens multi-branch allOf to any JSON.
                    // Explicit parameter schemas are already validated as objects;
                    // only the absent-parameters {} default needs its native type.
                    let args = if schema.get("type").is_none() { json!({"type":"object"}) } else { schema };
                    json!({"type":"tag",
                        "begin":format!("<|message_model|>{}<|content_invoke_tool_json|>", tool.name),
                        "content":{"type":"ds41_json_schema", "strict":true, "json_schema":{
                            "type":"object", "properties":{"name":{"const":tool.name}, "args":args},
                            "required":["name", "args"], "additionalProperties":false}},
                        "end":"<|end_message|>"})
                }
                ToolSyntax::MiniMaxXml => json!({"type":"tag",
                    "begin":format!("]<]minimax[>[<invoke name=\"{}\">", tool.name),
                    "content":{"type":"minimax_tool_schema", "strict":true, "json_schema":schema},
                    "end":"]<]minimax[>[</invoke>"}),
                ToolSyntax::KimiXtml => json!({"type":"tag",
                    "begin":format!("<|open|>call tool=\"{}\" index=\"", tool.name.replace('&', "&amp;").replace('"', "&quot;")),
                    "content":{"type":"sequence", "elements":[
                        {"type":"regex", "pattern":"[1-9][0-9]*"},
                        {"type":"const_string", "value":"\"<|sep|><|open|>json type=\"object\"<|sep|>"},
                        {"type":"ds41_json_schema", "strict":strict, "json_schema":schema},
                        {"type":"const_string", "value":"<|close|>json<|sep|>"}]},
                    "end":"<|close|>call<|sep|>"}),
                ToolSyntax::Dsml => json!({"type":"tag", "begin":format!("<｜DSML｜ invoke name=\"{}\">", tool.name),
                    "content":{"type":"ds41_tool_schema", "strict":strict, "json_schema":schema},
                    "end":"</｜DSML｜ invoke>"}),
                ToolSyntax::GlmXml => {
                    // An absent parameter schema converts to `{}`; glmrt
                    // constrained such tools to zero arguments.
                    let schema = if strict && schema.as_object().is_some_and(|object| object.is_empty()) {
                        json!({"type":"object", "properties":{}, "required":[], "additionalProperties":false})
                    } else { schema };
                    json!({"type":"tag", "begin":format!("<tool_call>{}", tool.name),
                        "content":{"type":"json_schema", "json_schema":schema, "style":"glm_xml", "any_order":false},
                        "end":"</tool_call>"})
                }
                ToolSyntax::ErnieXml => json!({"type":"tag", "begin":format!("<invoke name=\"{}\">", tool.name),
                    "content":{"type":"json_schema", "json_schema":schema, "style":"minimax_xml", "any_order":false},
                    "end":"</invoke>"}),
                ToolSyntax::Hy4Xml(_) => {
                    // Hy4 uses a token-delimited tag regex rather than a JSON-schema argument grammar.
                    if constrained {
                        outcome = ToolGrammarOutcome::Fallback;
                    }
                    json!({"type":"const_string", "value":tool.name})
                }
                // The JSON object closes the call: the next call, or the end of the turn, follows it.
                ToolSyntax::MistralCalls => json!({"type":"tag", "begin":format!("[TOOL_CALLS]{}[ARGS]", tool.name),
                    "content":{"type":"ds41_json_schema", "strict":strict, "json_schema":schema}, "end":""}),
                ToolSyntax::Qwen4Moe if constrained => {
                    let built = super::chat::qwen4_moe::grammar::function(&tool.name, &tool.parameters)?;
                    if !built.constrained {
                        outcome = ToolGrammarOutcome::Fallback;
                    }
                    built.format
                }
                ToolSyntax::Qwen4Moe => Value::Null,
                ToolSyntax::QwenXml => json!({"type":"tag", "begin":format!("<tool_call>\n<function={}>\n", tool.name),
                    "content":{"type":"json_schema", "json_schema":schema, "style":"qwen_xml", "any_order":false},
                    "end":"\n</function>\n</tool_call>"}),
                // One tool message (the template's render_atem), opened after `<|start|>assistant`.
                ToolSyntax::MuseAtem => json!({"type":"tag",
                    "begin":format!(" to={}<|message|><atem:function_calls>\n<atem:invoke name=\"{}\">\n",
                        muse_header(&tool.name), muse_attribute(&tool.name)),
                    "content":{"type":"muse_tool_schema", "strict":strict, "json_schema":schema},
                    "end":"</atem:invoke>\n</atem:function_calls>"}),
            });
            outcomes.insert(tool.name.clone(), outcome);
        }
        if optional_minimax_fallback || !(assistance || strict_requested || required) {
            return Ok(Some(Self { required, format: None, triggered: None, parallel, outcomes, validators }));
        }
        let (format, triggered) = match syntax {
            ToolSyntax::ErgoJson => (
                json!({"type":"tags_with_separator", "tags":tags, "separator":"", "at_least_one":true,
                    "stop_after_first":!parallel}),
                json!({"type":"triggered_tags", "triggers":["<ctrl3>"], "tags":tags, "at_least_one":false,
                    "stop_after_first":!parallel}),
            ),
            ToolSyntax::InklingJson => {
                let calls = json!({"type":"tags_with_separator", "tags":tags, "separator":"",
                    "at_least_one":true, "stop_after_first":!parallel});
                (calls.clone(), calls)
            }
            ToolSyntax::MiniMaxXml => {
                let calls = json!({"type":"tag", "begin":"]<]minimax[>[<tool_call>\n",
                    "content":{"type":"tags_with_separator", "tags":tags, "separator":"\n",
                        "at_least_one":true, "stop_after_first":!parallel},
                    "end":"\n]<]minimax[>[</tool_call>"});
                let triggered = json!({"type":"triggered_tags", "triggers":["]<]minimax[>[<tool_call>"],
                    "tags":[calls.clone()], "at_least_one":false, "stop_after_first":true});
                (calls, triggered)
            }
            // Parallel calls are consecutive tool messages; the response
            // composition (`muse_response_constraint`) owns the optional branch.
            ToolSyntax::MuseAtem => {
                let calls = json!({"type":"tags_with_separator", "tags":tags, "separator":"<|eom|><|start|>assistant",
                    "at_least_one":true, "stop_after_first":!parallel});
                (calls.clone(), calls)
            }
            ToolSyntax::KimiXtml => {
                let calls = json!({"type":"tag", "begin":"<|open|>tools<|sep|>",
                    "content":{"type":"tags_with_separator", "tags":tags, "separator":"",
                        "at_least_one":true, "stop_after_first":!parallel},
                    "end":"<|close|>tools<|sep|>"});
                // XTML response composition owns the optional/required branch.
                (calls.clone(), calls)
            }
            ToolSyntax::Dsml => {
                let calls = json!({"type":"tag",
                    "begin":"<｜DSML｜ calls>",
                    "content":{"type":"sequence", "elements":[
                        {"type":"regex", "pattern":"[ \\n\\t]{0,16}"},
                        {"type":"tags_with_separator", "tags":tags, "separator":"\n", "at_least_one":true, "stop_after_first":!parallel},
                        {"type":"regex", "pattern":"[ \\n\\t]{0,16}"}]},
                    "end":"</｜DSML｜ calls>"});
                let triggered = json!({"type":"triggered_tags", "triggers":["<｜DSML｜ calls>"],
                    "tags":[calls.clone()], "at_least_one":false, "stop_after_first":true});
                (calls, triggered)
            }
            ToolSyntax::GlmXml => (
                json!({"type":"tags_with_separator", "tags":tags, "separator":"", "at_least_one":true,
                    "stop_after_first":!parallel}),
                json!({"type":"triggered_tags", "triggers":["<tool_call>"], "tags":tags, "at_least_one":false,
                    "stop_after_first":!parallel}),
            ),
            ToolSyntax::Hy4Xml(tokens) => {
                use super::chat::hy4_flash::{TOOL_CALLS_OPEN, TOOL_CALL_OPEN};
                let names = if tags.len() == 1 {
                    tags.into_iter().next().expect("non-empty tools")
                } else {
                    json!({"type":"or", "elements":tags})
                };
                let arg_pair = json!({"type":"sequence", "elements":[
                    {"type":"tag",
                        "begin":{"type":"token", "token":tokens.arg_key[0]},
                        "content":{"type":"regex", "pattern":"[^<]+"},
                        "end":{"type":"token", "token":tokens.arg_key[1]}},
                    {"type":"tag",
                        "begin":{"type":"token", "token":tokens.arg_value[0]},
                        "content":{"type":"regex", "pattern":"[^<]*"},
                        "end":{"type":"token", "token":tokens.arg_value[1]}},
                ]});
                let call = json!({"type":"tag",
                    "begin":{"type":"token", "token":tokens.tool_call[0]},
                    "content":{"type":"sequence", "elements":[
                        names,
                        {"type":"star", "content":arg_pair},
                    ]},
                    "end":{"type":"token", "token":tokens.tool_call[1]}});
                let calls_content = if parallel {
                    json!({"type":"plus", "content":call})
                } else {
                    call
                };
                let calls = json!({"type":"tag",
                    "begin":{"type":"token", "token":tokens.tool_calls[0]},
                    "content":calls_content,
                    "end":{"type":"token", "token":tokens.tool_calls[1]}});
                // Exclude both XML tool-call openers in free text so BPE-spelled
                // `<tool_calls:opensource>` / `<tool_call:opensource>` (and stray
                // `<tool_call:opensource>` tokens) cannot sneak past the grammar while
                // canonical `tokens.tool_calls[0]` enters `optional(calls)`.
                let triggered = json!({"type":"sequence", "elements":[
                    {"type":"any_text", "excludes":[TOOL_CALLS_OPEN, TOOL_CALL_OPEN]},
                    {"type":"optional", "content":calls.clone()},
                ]});
                (calls, triggered)
            }
            // The checkpoint encoder ends each invoke with a newline inside the block.
            ToolSyntax::ErnieXml => {
                let calls = json!({"type":"tag", "begin":"<ernie:tool_call>\n",
                    "content":{"type":"tags_with_separator", "tags":tags, "separator":"\n",
                        "at_least_one":true, "stop_after_first":!parallel},
                    "end":"\n</ernie:tool_call>"});
                let triggered = json!({"type":"triggered_tags", "triggers":["<ernie:tool_call>"],
                    "tags":[calls.clone()], "at_least_one":false, "stop_after_first":true});
                (calls, triggered)
            }
            ToolSyntax::MistralCalls => (
                json!({"type":"tags_with_separator", "tags":tags, "separator":"", "at_least_one":true,
                    "stop_after_first":!parallel}),
                json!({"type":"triggered_tags", "triggers":["[TOOL_CALLS]"], "tags":tags, "at_least_one":false,
                    "stop_after_first":!parallel}),
            ),
            ToolSyntax::Qwen4Moe => super::chat::qwen4_moe::grammar::calls(tags, parallel),
            ToolSyntax::QwenXml => (
                json!({"type":"tags_with_separator", "tags":tags, "separator":"\n", "at_least_one":true,
                    "stop_after_first":!parallel}),
                json!({"type":"triggered_tags", "triggers":["<tool_call>\n<function="], "tags":tags,
                    "at_least_one":false, "stop_after_first":!parallel}),
            ),
        };
        Ok(Some(Self { required, format: Some(format), triggered: Some(triggered), parallel, outcomes, validators }))
    }

    /// Grammar outcome for a declared tool, or `None` if undeclared.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn grammar_outcome(&self, name: &str) -> Option<ToolGrammarOutcome> {
        self.outcomes.get(name).copied()
    }

    /// Per-tool grammar outcomes decided during constraint construction.
    pub fn outcomes(&self) -> &BTreeMap<String, ToolGrammarOutcome> {
        &self.outcomes
    }

    /// Whether a call to `name` must be held and validated atomically before
    /// leaving the API. Only declared constrained non-fallback tools may stream
    /// incremental argument deltas.
    pub fn is_atomic(&self, name: &str) -> bool {
        self.outcomes.get(name).copied().map_or(true, ToolGrammarOutcome::is_atomic)
    }

    fn validate(&self, calls: &BTreeMap<u64, Call>, reason: &str) -> Result<()> {
        ensure!(self.parallel || calls.len() <= 1, "native response violated parallel_tool_calls=false");
        if !matches!(reason, "stop" | "tool_calls") {
            // A call cut at `max_tokens` (finish `length`) may have streamed
            // argument deltas that cannot be retracted. Ignore only a trailing
            // incomplete call so the validator does not fail the response.
            // Malformed and truncated arguments are indistinguishable here;
            // earlier calls still obey the index, schema and parallel rules.
            let count = calls.len() - usize::from(calls.last_key_value()
                .is_some_and(|(_, call)| unique_json(&call.arguments).is_err()));
            let complete: BTreeMap<u64, Call> = calls.iter()
                .take(count)
                .map(|(index, call)| (*index, Call { name: call.name.clone(), arguments: call.arguments.clone() }))
                .collect();
            // A truncated response is not a protocol violation: an omitted or
            // partial call is expected, so `required` does not apply here.
            if complete.is_empty() { return Ok(()); }
            return self.validate_complete(&complete, reason, false);
        }
        self.validate_complete(calls, reason, true)
    }
    fn validate_complete(&self, calls: &BTreeMap<u64, Call>, reason: &str, required: bool) -> Result<()> {
        if calls.is_empty() {
            ensure!(reason != "tool_calls", "native response claimed tool_calls without a call");
            ensure!(!(required && self.required), "native response omitted a required tool call");
            return Ok(());
        }
        ensure!(!required || reason == "tool_calls", "native response emitted tool calls without tool_calls finish");
        for (expected, (index, call)) in calls.iter().enumerate() {
            ensure!(*index == expected as u64, "native tool call indices are not contiguous");
            self.validate_call(call)?;
        }
        Ok(())
    }
    fn validate_call(&self, call: &Call) -> Result<()> {
        let validator = self.validators.get(&call.name)
            .with_context(|| format!("native response selected an unavailable tool: {}", call.name))?;
        let value = unique_json(&call.arguments).context("native tool arguments are not a complete JSON object")?;
        ensure!(value.is_object(), "native tool arguments must be an object");
        if let Some(validator) = validator {
            ensure!(validator.is_valid(&value), "native arguments do not satisfy the schema for tool {}", call.name);
        }
        Ok(())
    }
}

#[derive(Default)]
struct Call { name: String, arguments: String }

struct HeldCall {
    index: u64,
    chunk: super::ChatChunk,
}

fn finish_reason_str(reason: deepseek_recipe::openai::chat_completion::response::ChatCompletionFinishReason) -> &'static str {
    use deepseek_recipe::openai::chat_completion::response::ChatCompletionFinishReason as Reason;
    match reason {
        Reason::Stop => "stop",
        Reason::Length => "length",
        Reason::ContentFilter => "content_filter",
        Reason::InsufficientSystemResource => "insufficient_system_resource",
        Reason::ToolCalls => "tool_calls",
        Reason::Aborted => "aborted",
    }
}

fn append_held_arguments(held: &mut super::ChatChunk, index: u64, arguments: &str) -> Result<()> {
    use deepseek_recipe::openai::chat_completion::response::ChatCompletionToolCallDelta as Delta;
    for choice in &mut held.choices {
        if let Some(deltas) = choice.delta.tool_calls.as_mut() {
            for delta in deltas {
                if let Delta::Start { index: start_index, call } = delta {
                    if u64::from(*start_index) == index {
                        call.function.arguments.push_str(arguments);
                        return Ok(());
                    }
                }
            }
        }
    }
    anyhow::bail!("held atomic tool call {index} missing start delta");
}

/// Accumulate constrained answers and tool arguments (never reasoning), and
/// hold buffered, unconstrained, strict-fallback, or undeclared tool calls
/// atomically until complete and validated before any tool-call delta leaves
/// the API. Validation precedes successful finish chunks in both buffered and
/// SSE paths.
pub(super) struct CompletionValidator {
    response: Option<jsonschema::JSONSchema>,
    tools: Option<ToolConstraints>,
    streaming: bool,
    content: String,
    calls: BTreeMap<u64, Call>,
    held: Option<HeldCall>,
}
impl CompletionValidator {
    pub fn new(response: Option<jsonschema::JSONSchema>, tools: Option<ToolConstraints>, streaming: bool) -> Self {
        Self { response, tools, streaming, content: String::new(), calls: BTreeMap::new(), held: None }
    }
    pub fn enabled(&self) -> bool { self.response.is_some() || self.tools.is_some() }

    fn should_hold_atomic(&self, name: &str) -> bool {
        let Some(tools) = &self.tools else { return false; };
        !self.streaming || tools.is_atomic(name)
    }

    fn flush_held(&mut self, out: &mut Vec<super::ChatChunk>) -> Result<()> {
        let Some(held) = self.held.take() else { return Ok(()); };
        if let Some(tools) = &self.tools {
            let call = self.calls.get(&held.index).context("held tool call missing state")?;
            tools.validate_call(call)?;
        }
        out.push(held.chunk);
        Ok(())
    }

    /// Process one protocol chunk and return the validated chunk(s) ready to
    /// leave the API. Declared constrained non-fallback calls stream
    /// incrementally; buffered, unconstrained, fallback, and undeclared calls
    /// are coalesced and validated atomically before emission.
    pub fn step(&mut self, chunk: super::ChatChunk) -> Result<Vec<super::ChatChunk>> {
        use deepseek_recipe::openai::chat_completion::response::ChatCompletionToolCallDelta as Delta;
        let mut out = Vec::new();
        let single_tool_delta = chunk.choices.len() == 1
            && chunk.choices[0].finish_reason.is_none()
            && chunk.choices[0].delta.role.is_none()
            && chunk.choices[0].delta.content.as_ref().and_then(|v| v.as_deref()).is_none_or(str::is_empty)
            && chunk.choices[0].delta.reasoning_content.as_ref().and_then(|v| v.as_deref()).is_none_or(str::is_empty)
            && chunk.choices[0].delta.tool_calls.as_ref().is_some_and(|deltas| deltas.len() == 1);

        if single_tool_delta && self.tools.is_some() {
            match &chunk.choices[0].delta.tool_calls.as_ref().unwrap()[0] {
                Delta::Start { index, call } => {
                    let idx = u64::from(*index);
                    if let Some(tools) = &self.tools {
                        ensure!(tools.parallel || self.calls.is_empty() || self.calls.contains_key(&idx),
                            "native response violated parallel_tool_calls=false");
                    }
                    if self.held.as_ref().is_some_and(|held| held.index != idx) {
                        self.flush_held(&mut out)?;
                    }
                    let entry = self.calls.entry(idx).or_default();
                    entry.name.push_str(&call.function.name);
                    entry.arguments.push_str(&call.function.arguments);
                    let name = entry.name.clone();
                    if self.should_hold_atomic(&name) {
                        if let Some(held) = self.held.as_mut().filter(|held| held.index == idx) {
                            append_held_arguments(&mut held.chunk, idx, &call.function.arguments)?;
                        } else {
                            self.held = Some(HeldCall { index: idx, chunk });
                        }
                    } else {
                        out.push(chunk);
                    }
                    return Ok(out);
                }
                Delta::Arguments { index, function } => {
                    let idx = u64::from(*index);
                    if self.held.as_ref().is_some_and(|held| held.index != idx) {
                        self.flush_held(&mut out)?;
                    }
                    let entry = self.calls.entry(idx).or_default();
                    entry.arguments.push_str(&function.arguments);
                    let name = entry.name.clone();
                    if let Some(held) = self.held.as_mut().filter(|held| held.index == idx) {
                        append_held_arguments(&mut held.chunk, idx, &function.arguments)?;
                    } else if self.should_hold_atomic(&name) {
                        if let Some(tools) = &self.tools {
                            tools.validate_call(self.calls.get(&idx).expect("call inserted"))?;
                        }
                        out.push(chunk);
                    } else {
                        out.push(chunk);
                    }
                    return Ok(out);
                }
            }
        }

        let has_finish = chunk.choices.iter().any(|choice| choice.finish_reason.is_some());
        let has_visible_text = chunk.choices.iter().any(|choice| {
            choice.delta.content.as_ref().and_then(|v| v.as_deref()).is_some_and(|s| !s.is_empty())
                || choice.delta.reasoning_content.as_ref().and_then(|v| v.as_deref()).is_some_and(|s| !s.is_empty())
        });
        let has_tool_calls = chunk.choices.iter().any(|choice| {
            choice.delta.tool_calls.as_ref().is_some_and(|deltas| !deltas.is_empty())
        });
        if !has_finish && (has_visible_text || has_tool_calls) {
            self.flush_held(&mut out)?;
        }

        for choice in &chunk.choices {
            if self.response.is_some() {
                if let Some(Some(text)) = &choice.delta.content {
                    self.content.push_str(text);
                }
            }
            if let Some(tools) = &self.tools {
                for delta in choice.delta.tool_calls.iter().flatten() {
                    let (idx, name_part, args_part) = match delta {
                        Delta::Start { index, call } => (u64::from(*index), Some(call.function.name.as_str()), call.function.arguments.as_str()),
                        Delta::Arguments { index, function } => (u64::from(*index), None, function.arguments.as_str()),
                    };
                    let call = self.calls.entry(idx).or_default();
                    if let Some(name) = name_part { call.name.push_str(name); }
                    call.arguments.push_str(args_part);
                    if !has_finish && (!self.streaming || tools.is_atomic(&call.name)) {
                        tools.validate_call(call)?;
                    }
                }
            }
            if let Some(reason) = choice.finish_reason {
                let reason_str = finish_reason_str(reason);
                if let Some(tools) = &self.tools {
                    if !matches!(reason_str, "stop" | "tool_calls") {
                        // A held atomic call cut off by length/content_filter/abort never
                        // reached the client; drop the incomplete tail so buffered
                        // truncation semantics are preserved without partial JSON leakage.
                        let drop_incomplete = self.held.as_ref().is_some_and(|held| {
                            self.calls.get(&held.index)
                                .is_some_and(|call| unique_json(&call.arguments).is_err())
                        });
                        if drop_incomplete {
                            if let Some(held) = self.held.take() {
                                self.calls.remove(&held.index);
                            }
                        }
                    }
                    tools.validate(&self.calls, reason_str)?;
                }
                if reason_str == "stop" {
                    if let Some(validator) = &self.response {
                        super::constraints::validate_complete(validator, &self.content)?;
                    }
                }
            }
        }
        if has_finish {
            if let Some(held) = self.held.take() {
                out.push(held.chunk);
            }
        }
        out.push(chunk);
        Ok(out)
    }
}

// serde_json::Value normally keeps the last duplicate property. Reject duplicates
// recursively, including escaped aliases, before validating argument schemas.
pub(super) fn unique_json(text: &str) -> Result<Value> {
    use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
    struct Unique(Value);
    struct UniqueVisitor;
    impl<'de> Deserialize<'de> for Unique {
        fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
            d.deserialize_any(UniqueVisitor)
        }
    }
    impl<'de> Visitor<'de> for UniqueVisitor {
        type Value = Unique;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str("JSON with unique object keys") }
        fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<Unique,E> { Ok(Unique(v.into())) }
        fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Unique,E> { Ok(Unique(v.into())) }
        fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Unique,E> { Ok(Unique(v.into())) }
        fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Unique,E> {
            serde_json::Number::from_f64(v).map(|v| Unique(v.into())).ok_or_else(|| E::custom("non-finite JSON number"))
        }
        fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Unique,E> { Ok(Unique(v.into())) }
        fn visit_unit<E: de::Error>(self) -> std::result::Result<Unique,E> { Ok(Unique(Value::Null)) }
        fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> std::result::Result<Unique,A::Error> {
            let mut values = Vec::new();
            while let Some(Unique(value)) = a.next_element()? { values.push(value); }
            Ok(Unique(values.into()))
        }
        fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> std::result::Result<Unique,A::Error> {
            let mut values = serde_json::Map::new();
            while let Some(key) = a.next_key::<String>()? {
                if values.contains_key(&key) { return Err(de::Error::custom("duplicate JSON property")); }
                let Unique(value) = a.next_value()?;
                values.insert(key, value);
            }
            Ok(Unique(Value::Object(values)))
        }
    }
    Ok(serde_json::from_str::<Unique>(text)?.0)
}

#[cfg(test)]
#[path = "tools_atomicity_tests.rs"]
mod atomicity_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::*;
    use axum::{body::{Body, to_bytes}, http::{Request, StatusCode}};
    use tower::ServiceExt;

    #[test]
    fn muse_zero_argument_constraint_matches_rendered_template_bytes() {
        let tool = ToolDefinition { name: "refresh".into(), description: None,
            parameters: json!({"type":"object","properties":{},"additionalProperties":false}), strict: Some(true) };
        let constraints = ToolConstraints::new(&[tool], ToolChoice::Auto, true, false, true,
            ToolSyntax::MuseAtem).unwrap().unwrap();
        let tag = &constraints.format.as_ref().unwrap()["tags"][0];
        let bytes = format!("{}{}", tag["begin"].as_str().unwrap(), tag["end"].as_str().unwrap());
        let template = crate::openai::chat::glm5::template::ChatTemplate::new(include_str!(
            "chat/muse/fixtures/muse_spark.jinja")).unwrap();
        let rendered = template.render(&json!({"bos_token":"", "add_generation_prompt":false,
            "messages":[{"role":"assistant","tool_calls":[{"function":{"name":"refresh","arguments":{}}}]}]})).unwrap();
        let rendered = rendered.split_once("<|start|>assistant").unwrap().1;
        let rendered = rendered.split_once("<|eot|>").unwrap().0;
        assert_eq!(bytes.as_bytes(), rendered.as_bytes());
        assert_eq!(bytes.as_bytes(), b" to=refresh<|message|><atem:function_calls>\n<atem:invoke name=\"refresh\">\n</atem:invoke>\n</atem:function_calls>");
    }

    #[test]
    fn zero_argument_tags_keep_other_family_delimiters() {
        for (syntax, begin, end) in [
            (ToolSyntax::Dsml, "<｜DSML｜ invoke name=\"refresh\">", "</｜DSML｜ invoke>"),
            (ToolSyntax::GlmXml, "<tool_call>refresh", "</tool_call>"),
            (ToolSyntax::QwenXml, "<tool_call>\n<function=refresh>\n", "\n</function>\n</tool_call>"),
            (ToolSyntax::KimiXtml, "<|open|>call tool=\"refresh\" index=\"", "<|close|>call<|sep|>"),
            (ToolSyntax::MistralCalls, "[TOOL_CALLS]refresh[ARGS]", ""),
        ] {
            let tool = ToolDefinition { name:"refresh".into(), description:None,
                parameters:json!({"type":"object","properties":{},"additionalProperties":false}), strict:Some(true) };
            let constraints = ToolConstraints::new(&[tool], ToolChoice::Auto, true, false, true, syntax).unwrap().unwrap();
            let format = constraints.format.as_ref().unwrap();
            let tags = match syntax {
                ToolSyntax::Dsml => &format["content"]["elements"][1]["tags"],
                ToolSyntax::KimiXtml => &format["content"]["tags"],
                _ => &format["tags"],
            };
            assert_eq!(tags[0]["begin"].as_str().unwrap().as_bytes(), begin.as_bytes(), "{syntax:?}");
            assert_eq!(tags[0]["end"].as_str().unwrap().as_bytes(), end.as_bytes(), "{syntax:?}");
        }
    }

    #[test]
    fn arguments_reject_duplicate_and_escaped_alias_keys_recursively() {
        for invalid in [r#"{"x":1,"x":2}"#, r#"{"x":1,"\u0078":2}"#,
            r#"{"a":[{"x":1,"x":2}]}"#, "{} garbage", "[NaN]"] {
            assert!(unique_json(invalid).is_err(), "{invalid}");
        }
        let valid = r#"{"a":[true,null,-1,1.25,"台北",{"x":2}],"x":1}"#;
        assert_eq!(unique_json(valid).unwrap(), serde_json::from_str::<Value>(valid).unwrap());
    }

    #[test]
    fn assistance_opt_out_cannot_disable_explicit_constraints() {
        let mut definitions = vec![ToolDefinition { name:"lookup".into(), description:None,
            parameters:json!({"type":"object","properties":{"s":{"type":"string","pattern":"^x+$","maxLength":1}}}), strict:Some(false) }];
        assert!(ToolConstraints::new(&definitions,ToolChoice::Auto,false,true,false,ToolSyntax::Dsml).unwrap().unwrap().format.is_none());
        assert!(ToolConstraints::new(&definitions,ToolChoice::Auto,true,true,false,ToolSyntax::Dsml).unwrap().unwrap().format.is_some());
        definitions[0].strict=Some(true);
        let tools=ToolConstraints::new(&definitions,ToolChoice::Auto,false,true,false,ToolSyntax::Dsml).unwrap().unwrap();
        assert!(tools.format.is_some());
        let mut calls=BTreeMap::new();
        calls.insert(0,Call { name:"lookup".into(),arguments:r#"{"s":"xx"}"#.into() });
        assert!(tools.validate(&calls,"tool_calls").is_err());
        calls.get_mut(&0).unwrap().arguments=r#"{"s":"x"}"#.into();
        assert!(tools.validate(&calls,"tool_calls").is_ok());
    }

    fn invoke(name: &str, parameters: &str) -> String {
        format!("<｜DSML｜ invoke name=\"{name}\">\n{parameters}\n</｜DSML｜ invoke>")
    }
    fn parameter(name: &str, value: &str, string: bool) -> String {
        format!("<｜DSML｜ parameter name=\"{name}\" string=\"{string}\">{value}</｜DSML｜ parameter>")
    }
    fn block(calls: &[String]) -> String {
        format!("<｜DSML｜ calls>\n{}\n</｜DSML｜ calls>", calls.join("\n"))
    }
    #[tokio::test]
    async fn tool_policy_and_completion_validation_cover_json_and_character_sse() {
        let schema = json!({"type":"object","properties":{"n":{"const":42}},"required":["n"],"additionalProperties":false});
        let good_call = invoke("lookup", &parameter("n", "42", false));
        let bad_type = invoke("lookup", &parameter("n", "42", true));
        let duplicate = invoke("lookup", &format!("{}\n{}", parameter("n", "42", false), parameter("n", "42", false)));
        let scenarios = vec![
            ("required-valid", json!("required"), false, block(&[good_call.clone()]), true, false),
            ("named-valid", json!({"type":"function","function":{"name":"lookup"}}), false, block(&[good_call.clone()]), true, false),
            ("auto-valid", json!("auto"), true, block(&[good_call.clone()]), true, false),
            ("auto-answer", json!("auto"), false, "Done.".into(), true, false),
            ("required-missing", json!("required"), false, "Done.".into(), false, false),
            ("strict-type", json!("auto"), false, block(&[bad_type]), false, false),
            ("strict-duplicate", json!("auto"), false, block(&[duplicate]), false, false),
            ("unknown-name", json!("auto"), false, block(&[invoke("unknown", &parameter("n","42",false))]), false, false),
            ("parallel-disabled", json!("auto"), false, block(&[good_call.clone(),good_call.clone()]), false, false),
            ("parallel-enabled", json!("auto"), true, block(&[good_call.clone(),good_call.clone()]), true, false),
            ("parallel-truncated-disabled", json!("auto"), false,
                format!("<｜DSML｜ calls>\n{}\n<｜DSML｜ invoke name=\"lookup\">", good_call), false, true),
            ("parallel-truncated-enabled", json!("auto"), true,
                format!("<｜DSML｜ calls>\n{}\n<｜DSML｜ invoke name=\"lookup\">", good_call), true, true),
            ("truncated", json!("required"), false, "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">".into(), true, true),
        ];
        for (name, choice, parallel, text, valid, truncated) in scenarios {
            for thinking in [false, true] {
                for streaming in [false, true] {
                    let valid = valid || (!streaming && name == "parallel-truncated-disabled");
                    let (queue, mut receive) = tokio::sync::mpsc::channel::<NativeRequest>(1);
                    let text = if thinking { format!("I will choose carefully.\n</think>{text}") } else { text.clone() };
                    let audit_text = text.clone();
                    let worker = tokio::spawn(async move {
                        let job = receive.recv().await.unwrap();
                        let grammar = job.constraint.unwrap();
                        assert!(grammar.0.contains("ds41_tool_schema"));
                        if let Ok(directory) = std::env::var("CUTEAFD_TOOL_GRAMMAR_AUDIT") {
                            let file = std::path::Path::new(&directory).join(format!("{name}-{thinking}-{streaming}.json"));
                            std::fs::write(file, serde_json::to_vec_pretty(&json!({"name":format!("{name}-{thinking}-{streaming}"),
                                "grammar":serde_json::from_str::<Value>(&grammar.0).unwrap(), "text":audit_text,
                                "expected":valid && !truncated})).unwrap()).unwrap();
                        }
                        if job.events.send(Ok(InferenceChunk::Ready { system_fingerprint:None,
                            prompt_usage:PromptUsage { prompt_tokens:1,prompt_cache_hit_tokens:0 } })).is_err() { return; }
                        for character in text.chars() {
                            if job.events.send(Ok(InferenceChunk::Text { content:character.to_string(),content_tokens:1 })).is_err() { return; }
                        }
                        let _ = job.events.send(Ok(InferenceChunk::Finish { finish_reason:if truncated { InferenceFinishReason::Length } else { InferenceFinishReason::Stop } }));
                    });
                    let mut body = json!({"model":MODEL,"messages":[{"role":"user","content":"Use lookup."}],"stream":streaming,
                        "tools":[{"type":"function","function":{"name":"lookup","parameters":schema,"strict":true}}],
                        "tool_choice":choice,"parallel_tool_calls":parallel,"tool_decoding_assistance":false});
                    if !thinking { body["thinking"] = json!({"type":"disabled"}); }
                    let request = Request::post("/v1/chat/completions").header("content-type","application/json").body(Body::from(body.to_string())).unwrap();
                    let response = router(queue).oneshot(request).await.unwrap();
                    if !valid && !streaming { assert_eq!(response.status(),StatusCode::INTERNAL_SERVER_ERROR,"{name}/{thinking}"); }
                    else { assert_eq!(response.status(),StatusCode::OK,"{name}/{thinking}"); }
                    let bytes = to_bytes(response.into_body(),1<<20).await;
                    if !valid && streaming {
                        crate::openai::tests::terminal_sse_error(&bytes.unwrap());
                    }
                    else {
                        let bytes = bytes.unwrap_or_else(|error| panic!("{name}/{thinking}: {error}"));
                        let text = String::from_utf8_lossy(&bytes);
                        if valid {
                            assert!(!text.contains("\"error\""), "{name}/{thinking}: unexpected error: {text}");
                        }
                        if truncated {
                            // A truncated response is a 200 whose stream ends with
                            // `length`; an SSE `error` inside it would still pass a
                            // status-only check, so assert on the body.
                            assert!(text.contains("\"finish_reason\":\"length\""),
                                "{name}/{thinking}: a truncated response must finish with length: {text}");
                        }
                    }
                    worker.await.unwrap();
                }
            }
        }
    }

    #[tokio::test]
    async fn stop_with_calls_is_a_terminal_sse_error() {
        invalid_protocol_finish_is_terminal("{}", None, deepseek_recipe::stream::FinishReason::Stop).await;
    }

    #[tokio::test]
    async fn length_with_nontrailing_incomplete_call_is_a_terminal_sse_error() {
        invalid_protocol_finish_is_terminal("{", Some("{"), deepseek_recipe::stream::FinishReason::Length).await;
    }

    async fn invalid_protocol_finish_is_terminal(arguments: &str, second: Option<&str>,
        reason: deepseek_recipe::stream::FinishReason) {
        // Inject inconsistent terminal protocol chunks to guard the validator contract,
        // then drive the real SSE responder rather than asserting its helper.
        let tool = ToolDefinition { name: "lookup".into(), description: None,
            parameters: json!({"type":"object"}), strict: None };
        let mut validator = CompletionValidator::new(None,
            ToolConstraints::new(&[tool], ToolChoice::Auto, false, true, false, ToolSyntax::Dsml).unwrap(),
            true);
        use deepseek_recipe::stream::{ChunkGenerator, OutputChunk, CompletionUsage};
        use deepseek_recipe::openai::chat_completion::response::ChatCompletionChunkGenerator;
        let mut generator = ChatCompletionChunkGenerator::new("test".into(), MODEL.into(), false, false);
        let mut chunks = generator.generate(OutputChunk::ToolCall {
            tool_name: "lookup".into(), arguments: arguments.into(),
        }).await;
        if let Some(arguments) = second {
            chunks.extend(generator.generate(OutputChunk::ToolCall {
                tool_name: "lookup".into(), arguments: arguments.into(),
            }).await);
        }
        chunks.extend(generator.generate(OutputChunk::Finish {
            reason, stop_sequence: None, usage: CompletionUsage::default(),
        }).await);
        let mut validated = Vec::new();
        for chunk in chunks {
            match validator.step(chunk) {
                Ok(ready) => validated.extend(ready.into_iter().map(Ok)),
                Err(error) => {
                    validated.push(Err(error));
                    break;
                }
            }
        }
        let response = respond(Running { chunks: Box::pin(futures::stream::iter(validated)),
            failure: Default::default(), recorded_health: Default::default(), image_tokens: 0, audio_tokens: 0,
            prefix_cache_source: Default::default(), finish_detail: Default::default(), usage: None,
            tap: Default::default(), streaming: true, include_usage: false, id: "test".into(), model: MODEL.into(),
        }).await;
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        crate::openai::tests::terminal_sse_error(&bytes);
    }

    #[test]
    fn hy4_xml_constraints_emit_resolved_token_ids_never_raw_xml_strings() {
        use super::super::chat::hy4_flash::Hy4ToolTokens;

        let custom = Hy4ToolTokens {
            tool_calls: [300_035, 300_036],
            tool_call: [300_033, 300_034],
            arg_key: [300_040, 300_041],
            arg_value: [300_042, 300_043],
        };
        let weather = ToolDefinition {
            name: "get_weather".into(),
            description: Some("Current weather".into()),
            parameters: json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}),
            strict: Some(true),
        };
        let time = ToolDefinition {
            name: "get_time".into(),
            description: None,
            parameters: json!({"type":"object","properties":{}}),
            strict: None,
        };

        for (tools, parallel) in [
            (vec![weather.clone()], false),
            (vec![weather.clone(), time.clone()], true),
        ] {
            let tc = ToolConstraints::new(
                &tools,
                ToolChoice::Auto,
                true,
                parallel,
                true,
                ToolSyntax::Hy4Xml(custom),
            )
            .unwrap()
            .unwrap();
            let format = tc.format.as_ref().expect("required format");
            let triggered = tc.triggered.as_ref().expect("triggered format");

            // No raw Hy4 XML tag strings anywhere in the serialized calls grammar.
            let serialized = format.to_string();
            for raw in [
                "<tool_calls:opensource>",
                "</tool_calls:opensource>",
                "<tool_call:opensource>",
                "</tool_call:opensource>",
                "<arg_key:opensource>",
                "</arg_key:opensource>",
                "<arg_value:opensource>",
                "</arg_value:opensource>",
            ] {
                assert!(
                    !serialized.contains(raw),
                    "Hy4Xml calls grammar must emit token IDs, not raw string {raw}: {serialized}"
                );
            }

            // Outer <tool_calls:opensource>...</tool_calls:opensource> uses token IDs.
            assert_eq!(format["type"], "tag");
            assert_eq!(format["begin"], json!({"type":"token","token":custom.tool_calls[0]}));
            assert_eq!(format["end"], json!({"type":"token","token":custom.tool_calls[1]}));

            // Inner <tool_call:opensource>...</tool_call:opensource> uses token IDs.
            let call = if parallel {
                assert_eq!(format["content"]["type"], "plus");
                &format["content"]["content"]
            } else {
                &format["content"]
            };
            assert_eq!(call["type"], "tag");
            assert_eq!(call["begin"], json!({"type":"token","token":custom.tool_call[0]}));
            assert_eq!(call["end"], json!({"type":"token","token":custom.tool_call[1]}));

            let elements = call["content"]["elements"].as_array().unwrap();
            assert_eq!(elements.len(), 2);
            if tools.len() == 1 {
                assert_eq!(elements[0], json!({"type":"const_string","value":"get_weather"}));
            } else {
                assert_eq!(
                    elements[0],
                    json!({"type":"or","elements":[
                        {"type":"const_string","value":"get_weather"},
                        {"type":"const_string","value":"get_time"},
                    ]})
                );
            }

            // Inner <arg_key>/<arg_value> pairs also use token IDs.
            let arg_pair = &elements[1]["content"]["elements"];
            assert_eq!(elements[1]["type"], "star");
            assert_eq!(arg_pair[0]["begin"], json!({"type":"token","token":custom.arg_key[0]}));
            assert_eq!(arg_pair[0]["content"], json!({"type":"regex","pattern":"[^<]+"}));
            assert_eq!(arg_pair[0]["end"], json!({"type":"token","token":custom.arg_key[1]}));
            assert_eq!(arg_pair[1]["begin"], json!({"type":"token","token":custom.arg_value[0]}));
            assert_eq!(arg_pair[1]["content"], json!({"type":"regex","pattern":"[^<]*"}));
            assert_eq!(arg_pair[1]["end"], json!({"type":"token","token":custom.arg_value[1]}));

            // Optional auto branch pairs `any_text` excluding both XML openers with
            // `optional(calls)` so spelled openers are refused while canonical
            // `tool_calls[0]` enters the token-delimited calls block.
            assert_eq!(triggered["type"], "sequence");
            assert_eq!(
                triggered["elements"],
                json!([
                    {
                        "type": "any_text",
                        "excludes": ["<tool_calls:opensource>", "<tool_call:opensource>"],
                    },
                    {
                        "type": "optional",
                        "content": format,
                    }
                ])
            );
        }
    }

    #[tokio::test]
    async fn hy4_router_composes_token_delimited_tool_constraints_with_reasoning() {
        use super::super::chat::hy4_flash::{fixtures, Hy4Encoding, Hy4TokenIds, Hy4ToolTokens};

        let custom_ids = Hy4TokenIds {
            eos: vec![400_025],
            think_open: 400_029,
            think_close: 400_030,
            tools: Hy4ToolTokens {
                tool_calls: [400_035, 400_036],
                tool_call: [400_033, 400_034],
                arg_key: [400_040, 400_041],
                arg_value: [400_042, 400_043],
            },
            turn_markers: vec![400_000, 400_001],
        };
        let encoding = Arc::new(Hy4Encoding::new(fixtures::TEMPLATE, custom_ids.clone()).unwrap());
        let tool = json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Current weather",
                "parameters": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
            }
        });
        let strict_tool = json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Current weather",
                "strict": true,
                "parameters": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}
            }
        });

        let capture_constraint = |body: Value| {
            let encoding = encoding.clone();
            async move {
                let (tx, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
                let profile = ModelProfile::new("hy4-test", ModelEncoding::Hy4Flash(encoding));
                let app = router_for_model(
                    tx,
                    NativeLimits::default(),
                    Arc::new(std::sync::Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(10),
                    ConsoleHub::disabled(),
                    profile,
                );
                let payload = body.to_string();
                let payload_for_err = payload.clone();
                let task = tokio::spawn(async move {
                    app.oneshot(
                        Request::post("/v1/chat/completions")
                            .header("content-type", "application/json")
                            .body(Body::from(payload))
                            .unwrap(),
                    )
                    .await
                    .unwrap()
                });
                let Some(job) = rx.recv().await else {
                    let resp = task.await.unwrap();
                    let status = resp.status();
                    let bytes = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
                    panic!("request rejected ({status}): {} for body {payload_for_err}", String::from_utf8_lossy(&bytes));
                };
                let spec: Value = serde_json::from_str(&job.constraint.unwrap().0).unwrap();
                task.abort();
                let _ = task.await;
                spec
            }
        };

        // 1. Named tool choice with thinking enabled (matches baseline.rs template audit).
        let named = capture_constraint(json!({
            "model": "hy4-test",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [tool.clone()],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "thinking": {"type": "enabled"},
            "reasoning_effort": "low"
        }))
        .await;
        assert_eq!(named["format"]["type"], "sequence");
        assert_eq!(
            named["format"]["elements"][0],
            json!({"type":"any_tokens","exclude_tokens":[custom_ids.think_close]})
        );
        assert_eq!(
            named["format"]["elements"][1],
            json!({"type":"token","token":custom_ids.think_close})
        );
        assert_eq!(
            named["format"]["elements"][2]["begin"],
            json!({"type":"token","token":custom_ids.tools.tool_calls[0]})
        );

        // 2a. Auto with tool_decoding_assistance uses sequence([any_text(excludes), optional(calls)]).
        let assisted = capture_constraint(json!({
            "model": "hy4-test",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [tool.clone()],
            "tool_choice": "auto",
            "tool_decoding_assistance": true
        }))
        .await;
        let auto_body = &assisted["format"]["elements"][2];
        assert_eq!(auto_body["type"], "sequence");
        assert_eq!(
            auto_body["elements"][0],
            json!({"type":"any_text","excludes":["<tool_calls:opensource>","<tool_call:opensource>"]})
        );
        assert_eq!(auto_body["elements"][1]["type"], "optional");
        assert_eq!(
            auto_body["elements"][1]["content"]["begin"],
            json!({"type":"token","token":custom_ids.tools.tool_calls[0]})
        );

        // 2b. Auto with a strict tool (assistance=false) uses the same opener-excluding sequence.
        let auto_strict = capture_constraint(json!({
            "model": "hy4-test",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [strict_tool],
            "tool_choice": "auto",
            "tool_decoding_assistance": false
        }))
        .await;
        let strict_body = &auto_strict["format"]["elements"][2];
        assert_eq!(strict_body["type"], "sequence");
        assert_eq!(
            strict_body["elements"][0],
            json!({"type":"any_text","excludes":["<tool_calls:opensource>","<tool_call:opensource>"]})
        );
        assert_eq!(strict_body["elements"][1]["type"], "optional");
        assert_eq!(
            strict_body["elements"][1]["content"]["begin"],
            json!({"type":"token","token":custom_ids.tools.tool_calls[0]})
        );

        // 3. thinking disabled (no_think) + required starts directly at the tool_calls token tag.
        let no_think = capture_constraint(json!({
            "model": "hy4-test",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [tool.clone()],
            "tool_choice": "required",
            "thinking": {"type": "disabled"}
        }))
        .await;
        assert_eq!(no_think["format"]["type"], "tag");
        assert_eq!(
            no_think["format"]["begin"],
            json!({"type":"token","token":custom_ids.tools.tool_calls[0]})
        );

        // 4. Auto + response_format=json_object composes OR(ds41_json_schema, token-delimited calls).
        let or_json = capture_constraint(json!({
            "model": "hy4-test",
            "messages": [{"role": "user", "content": "Weather in Paris? Reply in JSON."}],
            "tools": [tool.clone()],
            "tool_choice": "auto",
            "response_format": {"type": "json_object"}
        }))
        .await;
        let body = &or_json["format"]["elements"][2];
        assert_eq!(body["type"], "or");
        assert_eq!(body["elements"][0]["type"], "ds41_json_schema");
        assert_eq!(
            body["elements"][1]["begin"],
            json!({"type":"token","token":custom_ids.tools.tool_calls[0]})
        );

        // 5. Auto + response_format=json_schema composes OR(ds41_json_schema, token-delimited calls).
        let or_schema = capture_constraint(json!({
            "model": "hy4-test",
            "messages": [{"role": "user", "content": "Weather in Paris? Reply in JSON."}],
            "tools": [tool],
            "tool_choice": "auto",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "weather_reply",
                    "strict": true,
                    "schema": {"type":"object","properties":{"summary":{"type":"string"}},"required":["summary"],"additionalProperties":false}
                }
            }
        }))
        .await;
        let schema_body = &or_schema["format"]["elements"][2];
        assert_eq!(schema_body["type"], "or");
        assert_eq!(schema_body["elements"][0]["type"], "ds41_json_schema");
        assert_eq!(
            schema_body["elements"][1]["begin"],
            json!({"type":"token","token":custom_ids.tools.tool_calls[0]})
        );
    }

}
