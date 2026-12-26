//! Incremental ERNIE completion parser: `<ernie:think>` reasoning, visible
//! content, and `<ernie:tool_call>` blocks of
//! `<invoke name="N"><parameter name="k">v</parameter></invoke>` calls, the
//! checkpoint's `decoding_ernie.py` grammar.
//!
//! Arguments resolve exactly as the checkpoint decoder's schema mode
//! (`_resolve_arguments`): each raw value is a string candidate, plus its JSON
//! value when that is not a string; candidates are filtered by the property's
//! schema, at most 256 combinations remain, and exactly one combination must
//! satisfy the tool's whole parameter schema. No match and ambiguity are
//! rejected, strict or not, except where the official parser gives up on a
//! declared parameter: there the JSON value counts if the encoder writes it
//! like this, else the text. Schemas use the decoder's dialect: the declared
//! `$schema`, else Draft 2020-12, with `format` an annotation. Parity holds
//! for local `#/$defs/...` and `#/definitions/...` references only: a tool
//! whose parameters use any other `$ref`, `$id` or anchor scoping, nested
//! definitions beside references, or the Draft 3/4 dialect (legacy `id`
//! scoping) is refused, since a detached property validator would not resolve
//! it as the decoder's root-scoped `evolve` does.
//!
//! The shared engine emits text chunks, so generated marker-looking strings
//! have the same interpretation as the checkpoint's string-completion parser
//! (ID-source-preserving parsing is not claimed). Chunk boundaries are
//! immaterial. A call is released only once its `</invoke>` closes and its
//! arguments resolve uniquely, so no value streams before it is decided.
//!
//! Not official parity, deliberately: where the official parser raises (a
//! malformed block, an unknown tool, unresolvable or ambiguous arguments),
//! the unreleased block text is returned as content, as other families do,
//! instead of failing the response; text after a closed block is content
//! rather than an error. A block cut by the length limit is dropped from
//! content, as the official parser keeps it out of `content`. Client stop
//! sequences apply to visible text only.
use deepseek_recipe::stream::OutputChunk;
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::Value;

use super::{CALL, CALL_END, END, INVOKE_END, MASK, PARAMETER_END, START, THINK, THINK_END};
use crate::openai::chat::glm5::{template::python_json_sorted, GlmStop, TextParser};
use crate::openai::chat::stream_args::{held_prefix, name_is_readable, ArgStream};

const MARKERS: [&str; 7] = [THINK_END, THINK, END, MASK, START, CALL, CALL_END];

#[derive(Debug, Clone, Default)]
pub struct ErnieParserOptions {
    /// The generation prompt left `<ernie:think>` open: output starts as reasoning.
    pub thinking: bool,
    /// Declared tools when calls are allowed. Without them a call marker ends
    /// the turn as a plain stop, the marker and everything after it dropped.
    pub tools: Option<Vec<ToolDefinition>>,
    pub stop_sequences: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Reasoning,
    Content,
    /// Inside `<ernie:tool_call>`, between calls.
    Block,
    /// Inside `<invoke ...>`, between parameters.
    Invoke,
    /// A malformed block: its text is content up to its close.
    Lost,
}

#[derive(Debug)]
struct Call {
    name: String,
    /// Raw parameter values in generated order.
    raw: Vec<(String, String)>,
}

/// A tool's parameter schema and each declared property's, compiled as the
/// checkpoint decoder validates them (`validator.evolve(schema=prop)` keeps
/// the root's references).
struct Schema {
    root: jsonschema::JSONSchema,
    properties: Vec<(String, jsonschema::JSONSchema)>,
}

impl std::fmt::Debug for Schema {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.debug_struct("Schema").finish_non_exhaustive() }
}

fn compile(schema: &Value, dialect: Option<&Value>) -> Result<jsonschema::JSONSchema, String> {
    let mut options = jsonschema::JSONSchema::options();
    // jsonschema's validator_for: the declared dialect, else the latest.
    if dialect.is_none() { options.with_draft(jsonschema::Draft::Draft202012); }
    // Python jsonschema asserts no formats without a FormatChecker.
    options.should_validate_formats(false);
    // Python compares objects in any key order, this validator in the written one: the template's.
    let sorted = crate::openai::tools::sorted_properties(schema, true);
    let compiled = options.compile(&sorted).map_err(|error| error.to_string());
    compiled
}

/// A reference layout the detached property validators cannot resolve as
/// the root does: any `$ref` other than a local `$defs`/`definitions`
/// pointer, and any `$id` or anchor (they change the resolution scope).
/// Property-name maps and literal values are data, not schema keywords.
pub(super) fn unsupported_reference(schema: &Value) -> Option<String> {
    match schema {
        Value::Array(items) => items.iter().find_map(unsupported_reference),
        Value::Object(object) => object.iter().find_map(|(key, value)| match key.as_str() {
            "$id" => Some(format!("$id {value}")),
            "$anchor" | "$dynamicAnchor" | "$dynamicRef" | "$recursiveAnchor" | "$recursiveRef" => Some(key.clone()),
            "$ref" => (!value.as_str().is_some_and(|r| r.starts_with("#/$defs/") || r.starts_with("#/definitions/")))
                .then(|| format!("$ref {value}")),
            "enum" | "const" | "default" | "examples" => None,
            "properties" | "patternProperties" | "$defs" | "definitions" | "dependentSchemas" =>
                value.as_object().and_then(|map| map.values().find_map(unsupported_reference)),
            _ => unsupported_reference(value),
        }),
        _ => None,
    }
}

/// Definitions anywhere below the root. Property validators copy the root's
/// definitions only where a subschema has none, so a nested set could shadow
/// what a reference resolves to; any schema key spelled that way counts.
pub(super) fn nested_definitions(schema: &Value) -> bool {
    fn below(value: &Value) -> bool {
        match value {
            Value::Object(object) => object.contains_key("$defs") || object.contains_key("definitions") || object.values().any(below),
            Value::Array(items) => items.iter().any(below),
            _ => false,
        }
    }
    match schema {
        Value::Object(object) => object.values().any(below),
        Value::Array(items) => items.iter().any(below),
        _ => false,
    }
}

impl Schema {
    fn new(tool: &ToolDefinition) -> Result<Self, String> {
        let root = &tool.parameters;
        let legacy = root.get("$schema").and_then(Value::as_str).is_some_and(|d| d.contains("draft-04") || d.contains("draft-03"));
        let shadowed = root.to_string().contains("\"$ref\"") && nested_definitions(root);
        if let Some(found) = unsupported_reference(root)
            .or_else(|| legacy.then(|| "Draft 3/4 legacy id scoping".to_owned()))
            .or_else(|| shadowed.then(|| "definitions below the root beside references".to_owned())) {
            return Err(format!("ERNIE tool {} parameters use an unsupported reference layout ({found}); \
                use root-level local #/$defs/ or #/definitions/ references without $id or anchors", tool.name));
        }
        let dialect = root.get("$schema");
        let invalid = |error: String| format!("ERNIE tool {} parameters are not a valid JSON schema: {error}", tool.name);
        let properties = root.get("properties").and_then(Value::as_object).into_iter().flatten()
            .map(|(key, property)| {
                let mut scoped = property.clone();
                if let Some(object) = scoped.as_object_mut() {
                    for keyword in ["$schema", "$defs", "definitions"] {
                        if let Some(value) = root.get(keyword) { object.entry(keyword).or_insert_with(|| value.clone()); }
                    }
                }
                Ok((key.clone(), compile(&scoped, dialect).map_err(invalid)?))
            }).collect::<Result<_, String>>()?;
        Ok(Self { root: compile(root, dialect).map_err(invalid)?, properties })
    }

    /// The decoder's `_resolve_arguments` in schema mode, first with one
    /// reading of each declared parameter.
    fn resolve(&self, raw: &[(String, String)]) -> Result<serde_json::Map<String, Value>, &'static str> {
        let candidates: Vec<Vec<Value>> = raw.iter().map(|(key, value)| {
            let mut values = vec![Value::String(value.clone())];
            // String parameters are emitted raw; only non-string JSON is a
            // second interpretation. NaN and Infinity are not JSON here either.
            // It comes first if the encoder writes it that way.
            if let Ok(parsed) = serde_json::from_str::<Value>(value) {
                let first = python_json_sorted(&parsed) == *value;
                if !parsed.is_string() { values.insert(usize::from(!first), parsed); }
            }
            if let Some((_, property)) = self.properties.iter().find(|(name, _)| name == key) {
                values.retain(|value| property.is_valid(value));
            }
            values
        }).collect();
        let declared = |key: &String| self.properties.iter().any(|(name, _)| name == key);
        let first = raw.iter().zip(&candidates).map(|((key, _), values)|
            if declared(key) { values.iter().take(1).cloned().collect() } else { values.clone() }).collect();
        self.combine(raw, first).or_else(|_| self.combine(raw, candidates))
    }

    fn combine(&self, raw: &[(String, String)], candidates: Vec<Vec<Value>>) -> Result<serde_json::Map<String, Value>, &'static str> {
        let possibilities = candidates.iter().try_fold(1usize, |total, values| total.checked_mul(values.len()));
        if possibilities.is_none_or(|total| total > 256) { return Err("too many unresolved argument types"); }
        let mut valid = None;
        let mut index = vec![0; candidates.len()];
        if candidates.iter().all(|values| !values.is_empty()) {
            loop {
                let candidate: serde_json::Map<String, Value> = raw.iter().zip(&index)
                    .zip(&candidates).map(|(((key, _), &at), values)| (key.clone(), values[at].clone())).collect();
                if self.root.is_valid(&Value::Object(candidate.clone())) {
                    if valid.is_some() { return Err("ambiguous string/JSON argument types"); }
                    valid = Some(candidate);
                }
                // Next combination, last parameter fastest (itertools.product).
                let Some(at) = (0..index.len()).rev().find(|&at| index[at] + 1 < candidates[at].len()) else { break };
                index[at] += 1;
                index[at + 1..].iter_mut().for_each(|i| *i = 0);
            }
        }
        valid.ok_or("arguments do not match the tool schema")
    }
}

/// A tag `<TAG\s+name="VALUE">` at the start of `text`.
enum Open<'a> { Found(&'a str, usize), Partial, Invalid }

fn open<'a>(text: &'a str, tag: &str) -> Open<'a> {
    let Some(rest) = text.strip_prefix(tag) else {
        return if tag.starts_with(text) { Open::Partial } else { Open::Invalid };
    };
    let spaced = rest.trim_start();
    if spaced.len() == rest.len() { return if rest.is_empty() { Open::Partial } else { Open::Invalid }; }
    if spaced.is_empty() { return Open::Partial; }
    let Some(quoted) = spaced.strip_prefix("name=\"") else {
        return if "name=\"".starts_with(spaced) { Open::Partial } else { Open::Invalid };
    };
    let Some(close) = quoted.find('"') else { return Open::Partial };
    let after = &quoted[close + 1..];
    if close == 0 { return Open::Invalid; }
    if after.is_empty() { return Open::Partial; }
    if !after.starts_with('>') { return Open::Invalid; }
    Open::Found(&quoted[..close], text.len() - after.len() + 1)
}

#[derive(Debug)]
pub struct ErnieOutputParser {
    options: ErnieParserOptions,
    schemas: Vec<(String, Schema)>,
    mode: Mode,
    pending: String,
    /// Block text since the block opened or its last released call.
    raw: String,
    call: Option<Call>,
    block_calls: usize,
    /// After a block closed: whitespace before the turn's end is not content.
    after_block: bool,
    calls: usize,
    stop: Option<GlmStop>,
    error: Option<String>,
    done: bool,
    stream_args: ArgStream,
    /// Model stop/EOS markers are currently suppressed (`ignore_eos` or `< min_tokens`).
    stop_suppressed: bool,
    /// Request enabled `ignore_eos` or `min_tokens > 0`: post-EOS protocol markers
    /// (such as `<|ernie:im_start|>`) are dropped instead of failing the response.
    allow_post_stop_markers: bool,
    /// True once a suppressed stop occurred; subsequent tool-call markers are
    /// ignored so post-EOS continuations never emit new tool calls.
    saw_suppressed_stop: bool,
}

impl ErnieOutputParser {
    pub fn new(options: ErnieParserOptions) -> Result<Self, String> { Self::with_stream_args(options, false) }

    /// Refuses a declared tool whose parameters the decoder could not validate.
    pub fn with_stream_args(mut options: ErnieParserOptions, stream_args: bool) -> Result<Self, String> {
        options.stop_sequences.retain(|s| !s.is_empty());
        let mode = if options.thinking { Mode::Reasoning } else { Mode::Content };
        let schemas = options.tools.iter().flatten().map(|tool| Ok((tool.name.clone(), Schema::new(tool)?)))
            .collect::<Result<_, String>>()?;
        Ok(Self { options, schemas, mode, pending: String::new(), raw: String::new(), call: None, block_calls: 0,
            after_block: false, calls: 0, stop: None, error: None, done: false, stream_args: ArgStream::new(stream_args),
            stop_suppressed: false, allow_post_stop_markers: false, saw_suppressed_stop: false })
    }

    pub fn with_stop_policy(mut self, policy: cuteafd_core::StopPolicy) -> Self {
        self.stop_suppressed = policy.eos_stop_suppressed(0);
        self.allow_post_stop_markers = policy.ignore_eos || policy.min_tokens > 0;
        self
    }

    pub fn on_suppressed_stop(&mut self) -> Vec<OutputChunk> {
        self.saw_suppressed_stop = true;
        self.allow_post_stop_markers = true;
        let mut out = Vec::new();
        if matches!(self.mode, Mode::Block | Mode::Invoke) {
            self.lose("suppressed stop during ERNIE tool block", &mut out);
            self.mode = Mode::Content;
        }
        out
    }

    fn emit(&self, text: String, out: &mut Vec<OutputChunk>) {
        if text.is_empty() { return; }
        out.push(if self.mode == Mode::Reasoning { OutputChunk::Reasoning { content: text } }
            else { OutputChunk::Raw { content: text } });
    }

    fn take(&mut self, bytes: usize) -> String {
        let text: String = self.pending.drain(..bytes).collect();
        if matches!(self.mode, Mode::Block | Mode::Invoke) { self.raw.push_str(&text); }
        text
    }

    /// The first protocol marker in the pending text, if any.
    fn marker(&self) -> Option<(usize, &'static str)> {
        MARKERS.iter().filter_map(|m| self.pending.find(m).map(|at| (at, *m))).min_by_key(|(at, _)| *at)
    }

    fn end(&mut self, stop: GlmStop) {
        self.stop = Some(stop);
        self.done = true;
        self.pending.clear();
    }

    fn fail(&mut self, error: String) {
        self.error = Some(error);
        self.done = true;
    }

    fn step(&mut self, finish: bool, out: &mut Vec<OutputChunk>) -> bool {
        if self.done || self.error.is_some() { return false; }
        match self.mode {
            Mode::Reasoning | Mode::Content => self.step_text(finish, out),
            Mode::Block => self.step_block(finish, out),
            Mode::Invoke => self.step_invoke(finish, out),
            Mode::Lost => self.step_lost(finish, out),
        }
    }

    fn step_text(&mut self, finish: bool, out: &mut Vec<OutputChunk>) -> bool {
        if self.pending.is_empty() { return false; }
        let reasoning = self.mode == Mode::Reasoning;
        let stops = if reasoning { &[][..] } else { self.options.stop_sequences.as_slice() };
        let found = MARKERS.iter().map(|m| (*m, false))
            .chain(stops.iter().map(|s| (s.as_str(), true)))
            .filter_map(|(marker, client)| self.pending.find(marker).map(|at| (at, marker.to_owned(), client)))
            .min_by_key(|(at, _, _)| *at);
        let Some((at, marker, client)) = found else {
            if self.after_block && self.pending.trim().is_empty() {
                if finish { self.pending.clear(); }
                return false;
            }
            let held = if finish { 0 } else {
                MARKERS.iter().copied().chain(stops.iter().map(String::as_str))
                    .map(|marker| held_prefix(&self.pending, marker)).max().unwrap_or(0)
            };
            let bytes = self.pending.len() - held;
            if bytes == 0 { return false; }
            if self.after_block && self.pending[..bytes].trim().is_empty() { return false; }
            self.after_block = false;
            let text = self.take(bytes);
            self.emit(text, out);
            return true;
        };
        let text = self.take(at);
        if !(self.after_block && text.trim().is_empty()) {
            self.after_block = false;
            self.emit(text, out);
        }
        self.pending.drain(..marker.len());
        let tools = self.options.tools.is_some();
        match marker.as_str() {
            _ if client => self.end(GlmStop::Sequence(marker)),
            THINK_END if reasoning => self.mode = Mode::Content,
            END | MASK => {
                if self.stop_suppressed {
                    // Stop suppressed: drop the turn-end marker and keep streaming.
                    self.saw_suppressed_stop = true;
                } else if !reasoning || self.allow_post_stop_markers {
                    let trailing = !self.pending.trim().is_empty();
                    self.end(GlmStop::Marker(marker));
                    if trailing && !self.allow_post_stop_markers {
                        self.fail("ERNIE unexpected text after assistant end".into());
                    }
                } else {
                    self.fail(format!("ERNIE unexpected generated protocol marker {marker} in reasoning"));
                }
            }
            CALL | CALL_END if self.saw_suppressed_stop => {}
            // No tools declared: a generated call marker ends the turn as a
            // plain stop unless stop is suppressed.
            CALL | CALL_END if !tools => {
                if !self.stop_suppressed {
                    self.end(GlmStop::Marker(marker));
                }
            }
            CALL if !reasoning => {
                self.mode = Mode::Block;
                self.raw = marker;
                self.block_calls = 0;
            }
            _ if self.stop_suppressed || self.allow_post_stop_markers => {
                // Post-EOS / min_tokens continuation: drop unexpected protocol
                // markers (e.g. `<|ernie:im_start|>`, repeated `<ernie:think>`).
            }
            _ => self.fail(format!("ERNIE unexpected generated protocol marker {marker}{}",
                if reasoning { " in reasoning" } else { "" })),
        }
        true
    }

    /// Skip whitespace, then expect `<invoke ...>` or the block's close.
    fn step_block(&mut self, finish: bool, out: &mut Vec<OutputChunk>) -> bool {
        let space = self.pending.len() - self.pending.trim_start().len();
        if space > 0 { self.take(space); }
        if self.pending.is_empty() { return finish && self.truncated(); }
        if self.pending.starts_with(CALL_END) {
            if self.block_calls == 0 { return self.lose("empty tool-call block", out); }
            self.take(CALL_END.len());
            self.raw.clear();
            self.mode = Mode::Content;
            self.after_block = true;
            return true;
        }
        if CALL_END.starts_with(self.pending.as_str()) { return finish && self.truncated(); }
        let limit = self.marker().map_or(self.pending.len(), |(at, _)| at);
        match open(&self.pending[..limit], "<invoke") {
            Open::Found(name, length) => {
                let name = name.to_owned();
                if !name_is_readable(&name, self.options.tools.as_deref()) {
                    return self.lose("undeclared or unreadable tool name", out);
                }
                self.take(length);
                self.call = Some(Call { name, raw: Vec::new() });
                self.mode = Mode::Invoke;
                true
            }
            Open::Partial if limit == self.pending.len() => finish && self.truncated(),
            _ => self.lose("expected an invoke tag", out),
        }
    }

    /// Skip whitespace, then expect a whole `<parameter ...>v</parameter>` or `</invoke>`.
    fn step_invoke(&mut self, finish: bool, out: &mut Vec<OutputChunk>) -> bool {
        let space = self.pending.len() - self.pending.trim_start().len();
        if space > 0 { self.take(space); }
        if self.pending.is_empty() { return finish && self.truncated(); }
        if self.pending.starts_with(INVOKE_END) {
            let call = self.call.as_ref().expect("an invoke is open");
            let schema = &self.schemas.iter().find(|(name, _)| *name == call.name).expect("declared tool").1;
            let arguments = match schema.resolve(&call.raw) {
                Ok(arguments) => Value::Object(arguments).to_string(),
                Err(reason) => return self.lose(reason, out),
            };
            self.take(INVOKE_END.len());
            let call = self.call.take().expect("an invoke is open");
            self.calls += 1;
            if self.stream_args.enabled() {
                self.stream_args.begin(out);
                self.stream_args.call(&call.name, out);
                self.stream_args.delta(&arguments, out);
            } else {
                out.push(OutputChunk::ToolCall { tool_name: call.name, arguments });
            }
            self.block_calls += 1;
            self.raw.clear();
            self.mode = Mode::Block;
            return true;
        }
        let limit = self.marker().map_or(self.pending.len(), |(at, _)| at);
        let complete = limit < self.pending.len();
        let (key, length) = match open(&self.pending[..limit], "<parameter") {
            Open::Found(key, length) => (key.to_owned(), length),
            Open::Partial if !complete => return finish && self.truncated(),
            _ if INVOKE_END.starts_with(self.pending.as_str()) => return finish && self.truncated(),
            _ => return self.lose("expected a parameter or closing invoke tag", out),
        };
        let Some(end) = self.pending[length..limit].find(PARAMETER_END) else {
            return if complete { self.lose("missing closing parameter tag", out) } else { finish && self.truncated() };
        };
        if self.call.as_ref().expect("an invoke is open").raw.iter().any(|(name, _)| *name == key) {
            return self.lose("duplicate parameter", out);
        }
        let value = self.pending[length..length + end].to_owned();
        self.take(length + end + PARAMETER_END.len());
        self.call.as_mut().expect("an invoke is open").raw.push((key, value));
        true
    }

    /// Where the official parser raises (not parity, see the module note):
    /// nothing of the call has been released, so its block text is content.
    fn lose(&mut self, reason: &str, out: &mut Vec<OutputChunk>) -> bool {
        tracing::warn!(reason, "malformed ERNIE tool block returned as content");
        self.call = None;
        self.mode = Mode::Lost;
        let raw = std::mem::take(&mut self.raw);
        self.emit(raw, out);
        true
    }

    /// Malformed block text is content through its `</ernie:tool_call>`.
    fn step_lost(&mut self, finish: bool, out: &mut Vec<OutputChunk>) -> bool {
        if self.pending.is_empty() { return false; }
        if let Some((at, marker)) = self.marker() {
            let through = if marker == CALL_END { at + marker.len() } else { at };
            let text = self.take(through);
            self.emit(text, out);
            self.mode = Mode::Content;
            return true;
        }
        let held = if finish { 0 } else { MARKERS.iter().map(|m| held_prefix(&self.pending, m)).max().unwrap_or(0) };
        let bytes = self.pending.len() - held;
        if bytes == 0 { return false; }
        let text = self.take(bytes);
        self.emit(text, out);
        true
    }

    /// The output ended inside a block (length limit): the official parser
    /// keeps unparsed call text out of content.
    fn truncated(&mut self) -> bool {
        self.pending.clear();
        self.raw.clear();
        self.call = None;
        self.done = true;
        false
    }
}

impl TextParser for ErnieOutputParser {
    fn push(&mut self, text: &str) -> Vec<OutputChunk> {
        if self.done || self.error.is_some() { return vec![]; }
        self.pending.push_str(text);
        let mut out = Vec::new();
        while self.step(false, &mut out) {}
        out
    }
    fn finish(&mut self) -> Vec<OutputChunk> {
        let mut out = Vec::new();
        while self.step(true, &mut out) {}
        if matches!(self.mode, Mode::Block | Mode::Invoke) && !self.done { self.truncated(); }
        out
    }
    fn stop(&self) -> Option<&GlmStop> { self.stop.as_ref() }
    fn tool_calls(&self) -> usize { self.calls }
    fn error(&self) -> Option<String> { self.error.clone() }
    fn set_stop_suppressed(&mut self, suppressed: bool) {
        self.stop_suppressed = suppressed;
        if suppressed {
            self.allow_post_stop_markers = true;
        }
    }
    fn on_suppressed_stop(&mut self) -> Vec<OutputChunk> {
        ErnieOutputParser::on_suppressed_stop(self)
    }
}
