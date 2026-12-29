//! Original token IDs delimit reasoning and tools. An ordinary BPE sequence
//! spelling a delimiter is model text, even if decoded fragments look identical.
//!
//! Tool-call streaming is **per-parameter** (not per-token) and is selected by
//! the chosen tool's [`ToolGrammarOutcome`]:
//!
//! - **Buffered requests (`stream_args = false`, all tools):** Hold the entire
//!   call until `TOOL_CLOSE`, canonicalize with `parse_call`, and publish one
//!   [`OutputChunk::ToolCall`]. Length-cut incomplete calls stay absent.
//! - **Streamed, constrained declared-parameter calls (`stream_args = true` and
//!   [`ToolGrammarOutcome::Constrained`]):** Wait until `\r?\n<function=NAME>\r?\n`
//!   closes, verify the name is readable, permitted, allowed by `parallel`, and
//!   constrained, then start the shared [`ArgStream`] sequence (`ToolCallBegin`,
//!   `ToolCall { tool_name, "" }`, `ToolArgumentsDelta("{")`). At each complete
//!   `\r?\n</parameter>`, canonicalize the value with `parameter_value` and emit
//!   its canonical JSON `"key":value` delta (prefixed with `,` after the first
//!   parameter) while retaining canonical assembled arguments. Emit `"}"` only
//!   at valid call close (`</function>\r?\n` followed by `TOOL_CLOSE`).
//! - **Streamed, unconstrained, or grammar-fallback (`any_text`, including
//!   strict fallback) calls:** Hold the entire call until `TOOL_CLOSE` without
//!   emitting any begin/name/delta event before selecting the grammar branch.
//!   Preserve last-value-wins duplicate keys and raw-string/JSON coercion via
//!   `parse_call`; [`CompletionValidator`](crate::openai::tools::CompletionValidator)
//!   validates the completed call atomically before any delta leaves the API.
use super::Qwen4MoeEncoding;
use crate::openai::chat::glm5::{GlmStop, processor::TextParser};
use crate::openai::chat::stream_args::{ArgStream, name_is_readable};
use crate::openai::tools::{ToolGrammarOutcome, schema_kinds};
use anyhow::{Context, Result, bail};
use deepseek_recipe::stream::OutputChunk;
use indexmap::IndexMap;
use regex::Regex;
use serde_json::{Value, value::RawValue};
use std::collections::BTreeMap;
use std::sync::LazyLock;

pub(crate) const THINK_CLOSE: u32 = 248069;
pub(crate) const TOOL_OPEN: u32 = 248058;
pub(crate) const TOOL_CLOSE: u32 = 248059;

const FUNCTION_PREFIX: &str = "<function=";
const FUNCTION_END: &str = "</function>";
const PARAMETER_PREFIX: &str = "<parameter=";
pub(super) const PARAMETER_END: &str = "\n</parameter>";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Reasoning,
    Content,
    Call,
    AfterCall,
}

#[derive(Debug)]
enum CallState {
    /// Accumulating bytes until `\r?\n<function=NAME>\r?\n` selects per-parameter
    /// streaming (`Streaming`) or atomic buffering until `TOOL_CLOSE` (`Hold`).
    Prefix { scan_from: usize },
    /// Buffered call: parsed atomically by `parse_call` at `TOOL_CLOSE`.
    Hold,
    /// Eligible constrained declared-parameter call: streams canonical JSON
    /// `"key":value` deltas at each complete `</parameter>` and `}` at `TOOL_CLOSE`.
    Streaming(StreamingCall),
}

impl Default for CallState {
    fn default() -> Self {
        Self::Prefix { scan_from: 0 }
    }
}

#[derive(Debug)]
enum StreamStage {
    BetweenParams {
        saw_newline: bool,
    },
    InParamName {
        name_start: usize,
        scan_from: usize,
    },
    InParamValue {
        key: String,
        value_start: usize,
        scan_from: usize,
    },
    AfterFunctionClose,
}

#[derive(Debug)]
struct StreamingCall {
    name: String,
    cursor: usize,
    stage: StreamStage,
    /// Canonical assembled arguments in emission order (matches buffered `parse_call`).
    args: IndexMap<String, Box<RawValue>>,
}

enum Newline {
    Found(usize),
    Pending,
    NoMatch,
}

fn consume_newline(s: &str) -> Newline {
    if s.starts_with('\n') {
        Newline::Found(1)
    } else if s.starts_with("\r\n") {
        Newline::Found(2)
    } else if s.is_empty() || s == "\r" {
        Newline::Pending
    } else {
        Newline::NoMatch
    }
}

static CALL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)\A\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n\z").unwrap()
});
static PARAM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)(?:^|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>").unwrap()
});

// Use raw JSON numbers so Python's arbitrary-size integers stay exact on the
// OpenAI wire. Object deserialization also gives Python's last-key-wins rule.
fn json_argument(raw: &RawValue, depth: usize) -> Result<Box<RawValue>> {
    if depth > 128 {
        bail!("tool argument exceeds supported JSON nesting");
    }
    let text = raw.get();
    let normalized = match text.as_bytes()[0] {
        b'{' => {
            let mut values: IndexMap<String, Box<RawValue>> = serde_json::from_str(text)?;
            for value in values.values_mut() {
                *value = json_argument(value, depth + 1)?;
            }
            serde_json::to_string(&values)?
        }
        b'[' => {
            let mut values: Vec<Box<RawValue>> = serde_json::from_str(text)?;
            for value in &mut values {
                *value = json_argument(value, depth + 1)?;
            }
            serde_json::to_string(&values)?
        }
        b'-' | b'0'..=b'9' if text.contains(['.', 'e', 'E']) => {
            let number: f64 = text.parse()?;
            if !number.is_finite() {
                bail!("nonfinite tool argument");
            }
            serde_json::to_string(&number)?
        }
        _ => return Ok(raw.to_owned()),
    };
    Ok(RawValue::from_string(normalized)?)
}

/// The value a parameter's text stands for. Without a `schema` this is the
/// official parser: JSON, else the text. Under a schema that admits strings,
/// JSON counts only as a string or as another kind the schema admits, so a
/// city named `12345` stays text.
pub(super) fn parameter_value(text: &str, schema: Option<&Value>) -> Result<Box<RawValue>> {
    if let Some(schema) = schema {
        let kinds = schema_kinds(schema, schema, 0);
        let admits = |kind| kinds.as_ref().is_none_or(|kinds| kinds.contains(kind));
        if admits("string") {
            let value = if text.trim() == text { serde_json::from_str::<&RawValue>(text).ok() } else { None };
            return match value {
                Some(raw) if admits(match raw.get().as_bytes()[0] {
                    b'"' => "string", b'{' => "object", b'[' => "array", b't' | b'f' => "boolean", b'n' => "null", _ => "number",
                }) => json_argument(raw, 0),
                _ => Ok(RawValue::from_string(serde_json::to_string(text)?)?),
            };
        }
    }
    if let Ok(raw) = serde_json::from_str::<&RawValue>(text) {
        return json_argument(raw, 0);
    }
    // json.loads permits NaN and Infinity, including inside containers. Only
    // reject those when the surrounding input would actually parse as JSON.
    static PYTHON_NUMBER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#""(?:\\.|[^"\\])*"|-?Infinity|NaN"#).unwrap());
    if text.contains("NaN") || text.contains("Infinity") {
        let replaced = PYTHON_NUMBER.replace_all(text, |c: &regex::Captures<'_>| {
            if c[0].starts_with('"') {
                c[0].to_string()
            } else {
                "null".to_owned()
            }
        });
        if replaced != text && serde_json::from_str::<&RawValue>(&replaced).is_ok() {
            bail!("nonfinite tool argument");
        }
    }
    Ok(RawValue::from_string(serde_json::to_string(text)?)?)
}

/// `schemas` are the parameters of the tools whose call a grammar shaped.
fn parse_call(body: &str, schemas: &BTreeMap<String, Value>) -> Result<OutputChunk> {
    let captures = CALL
        .captures(body)
        .context("invalid tool-call function/parameter markup")?;
    let mut args = IndexMap::new();
    for parameter in PARAM.captures_iter(&captures[2]) {
        args.insert(parameter[1].to_owned(), parameter_value(&parameter[2], parameter_schema(schemas, &captures[1], &parameter[1]))?);
    }
    Ok(OutputChunk::ToolCall {
        tool_name: captures[1].to_owned(),
        arguments: serde_json::to_string(&args)?,
    })
}

fn parameter_schema<'a>(schemas: &'a BTreeMap<String, Value>, tool: &str, key: &str) -> Option<&'a Value> {
    let parameters = schemas.get(tool)?;
    parameters.get("properties").and_then(|properties| properties.get(key))
        .or_else(|| parameters.get("additionalProperties"))
}

pub struct OutputParser {
    phase: Phase,
    decoder: cuteafd_loader_io::StreamingTokenDecoder,
    call: String,
    call_state: CallState,
    calls: usize,
    permitted_calls: Option<Vec<String>>,
    parallel: bool,
    stream_args: ArgStream,
    outcomes: BTreeMap<String, ToolGrammarOutcome>,
    schemas: BTreeMap<String, Value>,
    stops: Vec<String>,
    visible: String,
    stopped: Option<GlmStop>,
    stop_suppressed: bool,
    allow_post_stop_markers: bool,
    saw_suppressed_stop: bool,
    error: Option<String>,
}

impl OutputParser {
    pub fn new(encoding: &Qwen4MoeEncoding, thinking: bool, stops: Vec<String>) -> Self {
        Self {
            phase: if thinking {
                Phase::Reasoning
            } else {
                Phase::Content
            },
            decoder: encoding.tokenizer.stream_decoder(false),
            call: String::new(),
            call_state: CallState::default(),
            calls: 0,
            permitted_calls: None,
            parallel: true,
            stream_args: ArgStream::new(false),
            outcomes: BTreeMap::new(),
            schemas: BTreeMap::new(),
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            visible: String::new(),
            stopped: None,
            stop_suppressed: false,
            allow_post_stop_markers: false,
            saw_suppressed_stop: false,
            error: None,
        }
    }

    pub fn with_stop_policy(mut self, policy: cuteafd_core::StopPolicy) -> Self {
        self.stop_suppressed = policy.eos_stop_suppressed(0);
        self.allow_post_stop_markers = policy.ignore_eos || policy.min_tokens > 0;
        self
    }

    pub fn with_tools(mut self, names: Vec<String>, parallel: bool) -> Self {
        self.permitted_calls = Some(names);
        self.parallel = parallel;
        self
    }

    /// Enable per-parameter streaming on streamed requests, keyed by the
    /// per-tool [`ToolGrammarOutcome`] decided during constraint construction.
    /// Only tools classified [`ToolGrammarOutcome::Constrained`] stream
    /// incrementally at each `</parameter>`; unconstrained, fallback
    /// (`any_text`), undeclared, and buffered calls are held until `TOOL_CLOSE`.
    pub(in crate::openai) fn with_stream_args(
        mut self,
        stream_args: bool,
        outcomes: BTreeMap<String, ToolGrammarOutcome>,
    ) -> Self {
        self.stream_args = ArgStream::new(stream_args);
        self.outcomes = outcomes;
        self
    }

    /// The declared parameters by tool; they tell text from other values in the
    /// calls of tools classified [`ToolGrammarOutcome::Constrained`] so far.
    pub(in crate::openai) fn with_schemas(mut self, schemas: impl IntoIterator<Item = (String, Value)>) -> Self {
        self.schemas = schemas.into_iter()
            .filter(|(name, _)| self.outcomes.get(name) == Some(&ToolGrammarOutcome::Constrained)).collect();
        self
    }

    fn content(&mut self, text: &str, flush: bool, output: &mut Vec<OutputChunk>) {
        self.visible.push_str(text);
        let end = if let Some((idx, stop)) = self
            .stops
            .iter()
            .filter_map(|s| self.visible.find(s).map(|i| (i, s)))
            .min_by_key(|(i, _)| *i)
        {
            self.stopped = Some(GlmStop::Sequence(stop.clone()));
            idx
        } else if flush {
            self.visible.len()
        } else {
            let keep = self
                .stops
                .iter()
                .flat_map(|s| s.char_indices().skip(1).map(|(n, _)| &s[..n]))
                .filter(|prefix| self.visible.ends_with(prefix))
                .map(str::len)
                .max()
                .unwrap_or(0);
            self.visible.len() - keep
        };
        if end > 0 {
            output.push(OutputChunk::Raw {
                content: self.visible.drain(..end).collect(),
            });
        }
        if self.stopped.is_some() {
            self.visible.clear();
        }
    }

    fn step_prefix(&mut self, output: &mut Vec<OutputChunk>) -> Result<bool> {
        if !self.stream_args.enabled() || (!self.parallel && self.calls > 0) {
            self.call_state = CallState::Hold;
            return Ok(false);
        }
        let CallState::Prefix { scan_from } = &mut self.call_state else {
            return Ok(false);
        };
        let s = self.call.as_str();
        let after_nl = match consume_newline(s) {
            Newline::Found(n) => &s[n..],
            Newline::Pending => return Ok(false),
            Newline::NoMatch => {
                self.call_state = CallState::Hold;
                return Ok(false);
            }
        };
        let prefix_offset = s.len() - after_nl.len();
        if !after_nl.starts_with(FUNCTION_PREFIX) {
            if FUNCTION_PREFIX.starts_with(after_nl) {
                return Ok(false);
            }
            self.call_state = CallState::Hold;
            return Ok(false);
        }
        let name_start = prefix_offset + FUNCTION_PREFIX.len();
        let scan = (*scan_from).max(name_start);
        let Some(rel) = self.call[scan..].find(['>', '<', '\r', '\n']) else {
            *scan_from = self.call.len();
            return Ok(false);
        };
        let delim_pos = scan + rel;
        if self.call.as_bytes()[delim_pos] != b'>' {
            self.call_state = CallState::Hold;
            return Ok(false);
        }
        *scan_from = delim_pos;
        let after_gt = &self.call[delim_pos + 1..];
        let header_end = match consume_newline(after_gt) {
            Newline::Found(n) => delim_pos + 1 + n,
            Newline::Pending => return Ok(false),
            Newline::NoMatch => {
                self.call_state = CallState::Hold;
                return Ok(false);
            }
        };
        let name = self.call[name_start..delim_pos].to_owned();
        let permitted = self
            .permitted_calls
            .as_ref()
            .is_none_or(|names| names.iter().any(|allowed| allowed == &name));
        let constrained = self.outcomes.get(&name) == Some(&ToolGrammarOutcome::Constrained);
        if !name_is_readable(&name, None) || name.contains('\r') || !permitted || !constrained {
            self.call_state = CallState::Hold;
            return Ok(false);
        }
        self.stream_args.begin(output);
        self.stream_args.call(&name, output);
        self.stream_args.delta("{", output);
        self.call_state = CallState::Streaming(StreamingCall {
            name,
            cursor: header_end,
            stage: StreamStage::BetweenParams { saw_newline: true },
            args: IndexMap::new(),
        });
        Ok(true)
    }

    fn step_streaming(&mut self, output: &mut Vec<OutputChunk>) -> Result<bool> {
        let CallState::Streaming(streaming) = &mut self.call_state else {
            return Ok(false);
        };
        let rest = &self.call[streaming.cursor..];
        match &mut streaming.stage {
            StreamStage::BetweenParams { saw_newline } => {
                if rest.is_empty() || rest == "\r" {
                    return Ok(false);
                }
                if let Newline::Found(n) = consume_newline(rest) {
                    streaming.cursor += n;
                    *saw_newline = true;
                    return Ok(true);
                }
                if let Some(after_end) = rest.strip_prefix(FUNCTION_END) {
                    return match consume_newline(after_end) {
                        Newline::Found(n) => {
                            streaming.cursor += FUNCTION_END.len() + n;
                            streaming.stage = StreamStage::AfterFunctionClose;
                            Ok(true)
                        }
                        Newline::Pending => Ok(false),
                        Newline::NoMatch => bail!("invalid tool-call function/parameter markup"),
                    };
                }
                if *saw_newline && rest.starts_with(PARAMETER_PREFIX) {
                    streaming.cursor += PARAMETER_PREFIX.len();
                    let name_start = streaming.cursor;
                    streaming.stage = StreamStage::InParamName {
                        name_start,
                        scan_from: name_start,
                    };
                    return Ok(true);
                }
                if FUNCTION_END.starts_with(rest)
                    || (*saw_newline && PARAMETER_PREFIX.starts_with(rest))
                {
                    return Ok(false);
                }
                bail!("invalid tool-call function/parameter markup");
            }
            StreamStage::InParamName {
                name_start,
                scan_from,
            } => {
                let slice = &self.call[*scan_from..];
                let Some(rel) = slice.find(['>', '\r', '\n']) else {
                    *scan_from = self.call.len();
                    return Ok(false);
                };
                let delim_pos = *scan_from + rel;
                if self.call.as_bytes()[delim_pos] != b'>' {
                    bail!("invalid tool-call function/parameter markup");
                }
                *scan_from = delim_pos;
                let after_gt = &self.call[delim_pos + 1..];
                match consume_newline(after_gt) {
                    Newline::Found(n) => {
                        let key = self.call[*name_start..delim_pos].to_owned();
                        let value_start = delim_pos + 1 + n;
                        streaming.cursor = value_start;
                        streaming.stage = StreamStage::InParamValue {
                            key,
                            value_start,
                            scan_from: value_start,
                        };
                        Ok(true)
                    }
                    Newline::Pending => Ok(false),
                    Newline::NoMatch => bail!("invalid tool-call function/parameter markup"),
                }
            }
            StreamStage::InParamValue {
                key,
                value_start,
                scan_from,
            } => {
                let slice = &self.call[*scan_from..];
                let Some(found) = slice.find(PARAMETER_END) else {
                    // Retain up to `PARAMETER_END.len() - 1` trailing bytes so a closing
                    // delimiter split across token boundaries is still matched on the next
                    // push, backing up to a valid UTF-8 boundary without crossing `*scan_from`.
                    let keep = PARAMETER_END.len() - 1;
                    let mut next = self.call.len().saturating_sub(keep).max(*scan_from);
                    while !self.call.is_char_boundary(next) {
                        next -= 1;
                    }
                    *scan_from = next;
                    return Ok(false);
                };
                let end_pos = *scan_from + found;
                let raw_slice = &self.call[*value_start..end_pos];
                let raw_value = raw_slice.strip_suffix('\r').unwrap_or(raw_slice);
                let canonical = parameter_value(raw_value, parameter_schema(&self.schemas, &streaming.name, key))?;
                if streaming.args.contains_key(key) {
                    bail!(
                        "duplicate parameter `{key}` in constrained Qwen4 tool call `{}`",
                        streaming.name
                    );
                }
                let key_json = serde_json::to_string(key)?;
                let piece = if streaming.args.is_empty() {
                    format!("{key_json}:{}", canonical.get())
                } else {
                    format!(",{key_json}:{}", canonical.get())
                };
                self.stream_args.delta(&piece, output);
                let key = std::mem::take(key);
                streaming.args.insert(key, canonical);
                streaming.cursor = end_pos + PARAMETER_END.len();
                streaming.stage = StreamStage::BetweenParams { saw_newline: false };
                Ok(true)
            }
            StreamStage::AfterFunctionClose => {
                if !rest.is_empty() {
                    bail!("invalid tool-call function/parameter markup");
                }
                Ok(false)
            }
        }
    }

    fn advance_call(&mut self, output: &mut Vec<OutputChunk>) -> Result<()> {
        loop {
            let progressed = match self.call_state {
                CallState::Prefix { .. } => self.step_prefix(output)?,
                CallState::Hold => false,
                CallState::Streaming(_) => self.step_streaming(output)?,
            };
            if !progressed {
                return Ok(());
            }
        }
    }

    fn part(&mut self, text: &str, flush: bool, output: &mut Vec<OutputChunk>) -> Result<()> {
        match self.phase {
            Phase::Content => self.content(text, flush, output),
            Phase::Reasoning if !text.is_empty() => output.push(OutputChunk::Reasoning {
                content: text.to_owned(),
            }),
            Phase::Call => {
                if !text.is_empty() {
                    self.call.push_str(text);
                    self.advance_call(output)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn flush(&mut self, output: &mut Vec<OutputChunk>) -> Result<()> {
        let tail = self.decoder.finish()?.unwrap_or_default();
        self.part(&tail, true, output)
    }

    fn end(&mut self, output: &mut Vec<OutputChunk>) -> Result<()> {
        if self.phase == Phase::Call {
            if self.allow_post_stop_markers {
                let tail = std::mem::take(&mut self.call);
                self.call_state = CallState::default();
                self.phase = Phase::Content;
                self.part(&tail, true, output)?;
                let _ = self.decoder.finish();
                return Ok(());
            }
            bail!("incomplete assistant block: missing </tool_call> control ID");
        }
        self.flush(output)?;
        match self.phase {
            Phase::Reasoning if !self.allow_post_stop_markers => {
                bail!("incomplete assistant block: missing </think> control ID")
            }
            Phase::Call => unreachable!(),
            _ => Ok(()),
        }
    }

    fn consume(&mut self, id: u32) -> Result<Vec<OutputChunk>> {
        let mut out = Vec::new();
        if self.stopped.is_some() || self.error.is_some() {
            return Ok(out);
        }
        let no_tools = self.permitted_calls.as_ref().is_some_and(Vec::is_empty);
        let relaxed = self.stop_suppressed || self.allow_post_stop_markers;
        match (self.phase, id) {
            (_, 248046 | 248044) if self.stop_suppressed => {
                self.saw_suppressed_stop = true;
                if self.phase == Phase::AfterCall {
                    self.phase = Phase::Content;
                }
            }
            (_, 248046 | 248044) => {
                self.end(&mut out)?;
                if self.stopped.is_none() {
                    self.stopped = Some(GlmStop::Marker("EOS".into()));
                }
            }
            (Phase::Reasoning, THINK_CLOSE) => {
                self.flush(&mut out)?;
                self.phase = Phase::Content;
            }
            (_, THINK_CLOSE) if relaxed => {}
            (_, TOOL_OPEN | TOOL_CLOSE) if self.saw_suppressed_stop || (no_tools && relaxed) => {}
            (Phase::Content | Phase::AfterCall, TOOL_OPEN) => {
                self.flush(&mut out)?;
                if self.stopped.is_some() {
                    return Ok(out);
                }
                self.call.clear();
                self.call_state = CallState::default();
                self.phase = Phase::Call;
            }
            (Phase::Call, TOOL_CLOSE) => {
                self.flush(&mut out)?;
                match std::mem::take(&mut self.call_state) {
                    CallState::Streaming(streaming) => {
                        if !matches!(streaming.stage, StreamStage::AfterFunctionClose)
                            || streaming.cursor != self.call.len()
                        {
                            if relaxed {
                                self.call.clear();
                                self.calls += 1;
                                self.phase = Phase::Content;
                                return Ok(out);
                            }
                            bail!("invalid tool-call function/parameter markup");
                        }
                        debug_assert_eq!(
                            serde_json::to_string(&streaming.args).ok(),
                            parse_call(&self.call, &self.schemas).ok().and_then(|chunk| match chunk {
                                OutputChunk::ToolCall {
                                    tool_name,
                                    arguments,
                                } if tool_name == streaming.name => Some(arguments),
                                _ => None,
                            })
                        );
                        self.stream_args.delta("}", &mut out);
                    }
                    CallState::Prefix { .. } | CallState::Hold => {
                        match parse_call(&self.call, &self.schemas) {
                            Ok(call) => {
                                let rejected = if let OutputChunk::ToolCall { tool_name, .. } = &call {
                                    if self
                                        .permitted_calls
                                        .as_ref()
                                        .is_some_and(|names| !names.contains(tool_name))
                                    {
                                        Some(format!("undeclared Qwen4 tool: {tool_name}"))
                                    } else if !self.parallel && self.calls > 0 {
                                        Some("parallel_tool_calls=false".to_owned())
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                if let Some(msg) = rejected {
                                    if relaxed {
                                        let raw = std::mem::take(&mut self.call);
                                        self.phase = Phase::Content;
                                        self.part(&raw, false, &mut out)?;
                                        return Ok(out);
                                    }
                                    bail!("{msg}");
                                }
                                out.push(call);
                            }
                            Err(_) if relaxed => {
                                let raw = std::mem::take(&mut self.call);
                                self.phase = Phase::Content;
                                self.part(&raw, false, &mut out)?;
                                return Ok(out);
                            }
                            Err(err) => return Err(err),
                        }
                    }
                }
                self.call.clear();
                self.calls += 1;
                self.phase = Phase::AfterCall;
            }
            // The official parser searches only for another real opening ID after a call.
            (Phase::AfterCall, _) => {}
            _ => {
                if let Some(piece) = self.decoder.step(id)? {
                    self.part(&piece, false, &mut out)?;
                }
            }
        }
        Ok(out)
    }
}

impl TextParser for OutputParser {
    fn push(&mut self, _: &str) -> Vec<OutputChunk> {
        self.error = Some("Qwen4 MoE parser requires original generated token IDs".into());
        Vec::new()
    }
    fn push_token(&mut self, id: u32) -> Option<Vec<OutputChunk>> {
        Some(self.consume(id).unwrap_or_else(|error| {
            self.error = Some(error.to_string());
            Vec::new()
        }))
    }
    fn finish_length(&mut self) -> Vec<OutputChunk> {
        // A generation budget may expire at any token. Flush visible bytes and
        // reasoning, and discard the remaining unclosed portion of any open call.
        let mut output = Vec::new();
        if self.error.is_some() {
            return output;
        }
        if self.phase == Phase::Call {
            if matches!(self.call_state, CallState::Streaming(_)) {
                self.calls += 1;
            }
            self.call.clear();
            self.call_state = CallState::default();
            let _ = self.decoder.finish();
            return output;
        }
        if let Err(error) = self.flush(&mut output) {
            self.error = Some(error.to_string());
        }
        output
    }

    fn finish(&mut self) -> Vec<OutputChunk> {
        let mut out = Vec::new();
        if self.stopped.is_none() && self.error.is_none() {
            if let Err(error) = self.end(&mut out) {
                self.error = Some(error.to_string());
            }
        }
        out
    }
    fn stop(&self) -> Option<&GlmStop> {
        self.stopped.as_ref()
    }
    fn expects_eos_finish(&self) -> bool {
        // Only the two EOS IDs set Marker. A client string sets Sequence.
        matches!(self.stopped, Some(GlmStop::Marker(_)))
    }
    fn tool_calls(&self) -> usize {
        self.calls
    }
    fn error(&self) -> Option<String> {
        self.error.clone()
    }
    fn set_stop_suppressed(&mut self, suppressed: bool) {
        self.stop_suppressed = suppressed;
        if suppressed {
            self.allow_post_stop_markers = true;
        }
    }
    fn on_suppressed_stop(&mut self) -> Vec<OutputChunk> {
        self.saw_suppressed_stop = true;
        self.allow_post_stop_markers = true;
        if self.phase == Phase::AfterCall {
            self.phase = Phase::Content;
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn python_json_arguments() {
        assert_eq!(
            parameter_value("NaN in prose", None).unwrap().get(),
            r#""NaN in prose""#
        );
        assert_eq!(parameter_value(r#"["NaN"]"#, None).unwrap().get(), r#"["NaN"]"#);
        assert!(parameter_value(r#"{"n":-Infinity}"#, None).is_err());
        assert!(parameter_value("1e999", None).is_err());
        let ordered = r#"{"b":1,"a":2,"b":3}"#;
        assert_eq!(parameter_value(ordered, None).unwrap().get(), r#"{"b":3,"a":2}"#);
        let nested = format!("{}1{}", "[".repeat(130), "]".repeat(130));
        assert!(parameter_value(&nested, None).unwrap_err().to_string().contains("nesting"));
        let input = r#"{"n":0,"n":[18446744073709551615123]}"#;
        assert_eq!(
            parameter_value(input, None).unwrap().get(),
            r#"{"n":[18446744073709551615123]}"#
        );
    }

    #[test]
    fn declared_strings_keep_text_that_looks_like_json() {
        let read = |schema: Value, text: &str| parameter_value(text, Some(&schema)).unwrap().get().to_owned();
        let string = serde_json::json!({"type": "string"});
        for (text, value) in [("12345", r#""12345""#), ("true", r#""true""#), ("Paris", r#""Paris""#),
            ("\"Paris\"", r#""Paris""#), ("{\"a\": 1}", r#""{\"a\": 1}""#), ("NaN", r#""NaN""#)] {
            assert_eq!(read(string.clone(), text), value, "{text}");
        }
        let optional = serde_json::json!({"type": ["string", "null"]});
        assert_eq!((read(optional.clone(), "null"), read(optional.clone(), "\"null\""), read(optional, "7")),
            ("null".into(), r#""null""#.into(), r#""7""#.into()));
        assert_eq!(read(serde_json::json!({}), "7"), "7");
        assert_eq!(read(serde_json::json!({"type": "integer"}), "7"), "7");
    }

    fn bytes(s: &str) -> Vec<u32> {
        s.bytes().map(u32::from).collect()
    }

    fn call_ids(body: &str, closed: bool) -> Vec<u32> {
        let mut ids = vec![TOOL_OPEN];
        ids.extend(bytes(body));
        if closed {
            ids.push(TOOL_CLOSE);
        }
        ids
    }

    fn assembled_calls(chunks: &[OutputChunk]) -> Vec<(String, String)> {
        let mut calls: Vec<(String, String)> = Vec::new();
        for chunk in chunks {
            match chunk {
                OutputChunk::ToolCallBegin => {}
                OutputChunk::ToolCall {
                    tool_name,
                    arguments,
                } => calls.push((tool_name.clone(), arguments.clone())),
                OutputChunk::ToolArgumentsDelta { content } => {
                    calls
                        .last_mut()
                        .expect("delta follows ToolCall")
                        .1
                        .push_str(content);
                }
                _ => {}
            }
        }
        calls
    }

    fn run_parser(
        enc: &Qwen4MoeEncoding,
        ids: &[u32],
        tools: Vec<&str>,
        parallel: bool,
        stream_args: bool,
        outcomes: BTreeMap<String, ToolGrammarOutcome>,
        length_finish: bool,
    ) -> (Vec<OutputChunk>, usize, Option<String>) {
        let mut parser = OutputParser::new(enc, false, vec![])
            .with_tools(tools.into_iter().map(str::to_owned).collect(), parallel)
            .with_stream_args(stream_args, outcomes);
        let mut chunks = Vec::new();
        for &id in ids {
            chunks.extend(parser.push_token(id).unwrap());
            if parser.error().is_some() || parser.stop().is_some() {
                break;
            }
        }
        if parser.error().is_none() {
            if length_finish {
                chunks.extend(parser.finish_length());
            } else {
                chunks.extend(parser.finish());
            }
        }
        (chunks, parser.tool_calls(), parser.error())
    }

    #[test]
    fn per_parameter_streaming_emits_at_parameter_close_and_matches_buffered_byte_for_byte() {
        let enc = super::super::fixtures::encoding();
        let outcomes = BTreeMap::from([
            ("weather".to_owned(), ToolGrammarOutcome::Constrained),
            ("ping".to_owned(), ToolGrammarOutcome::Constrained),
        ]);

        // 1. Multi-parameter call: verify exact per-parameter emission cadence (not per-token)
        //    and exact byte parity with buffered mode across escaped text, Unicode, literal
        //    `</parameter>` inside a JSON string, large arbitrary-precision integers, floats,
        //    nested duplicate keys, and CRLF line endings.
        for nl in ["\n", "\r\n"] {
            let header = format!("{nl}<function=weather>{nl}");
            let p1 = format!(
                "<parameter=city>{nl}\"台北\\n</parameter>\\t\\\"ok\\\"\"{nl}</parameter>"
            );
            let p2 = format!("{nl}<parameter=big>{nl}9007199254740993123456789{nl}</parameter>");
            let p3 = format!(
                "{nl}<parameter=meta>{nl}{{\"b\":1,\"a\":[1.00,true,null],\"b\":2}}{nl}</parameter>"
            );
            let close_fn = format!("{nl}</function>{nl}");
            let full_body = format!("{header}{p1}{p2}{p3}{close_fn}");
            let ids = call_ids(&full_body, true);

            let (buffered, b_calls, b_err) = run_parser(
                &enc,
                &ids,
                vec!["weather", "ping"],
                true,
                false,
                outcomes.clone(),
                false,
            );
            assert_eq!(b_err, None);
            assert_eq!(b_calls, 1);

            let mut parser = OutputParser::new(&enc, false, vec![])
                .with_tools(vec!["weather".into(), "ping".into()], true)
                .with_stream_args(true, outcomes.clone());
            let mut streamed = Vec::new();

            // TOOL_OPEN emits nothing.
            assert!(parser.push_token(TOOL_OPEN).unwrap().is_empty());

            // Header bytes emit nothing until the closing newline of `<function=weather>\r?\n`.
            let header_ids = bytes(&header);
            for &id in &header_ids[..header_ids.len() - 1] {
                assert!(parser.push_token(id).unwrap().is_empty());
            }
            let open_chunks = parser.push_token(*header_ids.last().unwrap()).unwrap();
            assert_eq!(
                open_chunks,
                vec![
                    OutputChunk::ToolCallBegin,
                    OutputChunk::ToolCall {
                        tool_name: "weather".into(),
                        arguments: String::new(),
                    },
                    OutputChunk::ToolArgumentsDelta {
                        content: "{".into(),
                    },
                ]
            );
            streamed.extend(open_chunks);

            // Parameter 1 emits NOTHING mid-value; emits canonical JSON only on `>` of `</parameter>`.
            let p1_ids = bytes(&p1);
            for &id in &p1_ids[..p1_ids.len() - 1] {
                assert!(
                    parser.push_token(id).unwrap().is_empty(),
                    "mid-parameter token must not emit per-token delta"
                );
            }
            let p1_chunks = parser.push_token(*p1_ids.last().unwrap()).unwrap();
            assert_eq!(
                p1_chunks,
                vec![OutputChunk::ToolArgumentsDelta {
                    content: r#""city":"台北\n</parameter>\t\"ok\"""#.into(),
                }]
            );
            streamed.extend(p1_chunks);

            // Parameter 2 emits `,` separator + exact large integer digits at `</parameter>`.
            let p2_ids = bytes(&p2);
            for &id in &p2_ids[..p2_ids.len() - 1] {
                assert!(parser.push_token(id).unwrap().is_empty());
            }
            let p2_chunks = parser.push_token(*p2_ids.last().unwrap()).unwrap();
            assert_eq!(
                p2_chunks,
                vec![OutputChunk::ToolArgumentsDelta {
                    content: r#","big":9007199254740993123456789"#.into(),
                }]
            );
            streamed.extend(p2_chunks);

            // Parameter 3 normalizes nested duplicate keys and float formatting.
            let p3_ids = bytes(&p3);
            for &id in &p3_ids[..p3_ids.len() - 1] {
                assert!(parser.push_token(id).unwrap().is_empty());
            }
            let p3_chunks = parser.push_token(*p3_ids.last().unwrap()).unwrap();
            assert_eq!(
                p3_chunks,
                vec![OutputChunk::ToolArgumentsDelta {
                    content: r#","meta":{"b":2,"a":[1.0,true,null]}"#.into(),
                }]
            );
            streamed.extend(p3_chunks);

            // `</function>\r?\n` holds `}` until `TOOL_CLOSE` verifies the native close ID.
            for id in bytes(&close_fn) {
                assert!(parser.push_token(id).unwrap().is_empty());
            }
            let close_chunks = parser.push_token(TOOL_CLOSE).unwrap();
            assert_eq!(
                close_chunks,
                vec![OutputChunk::ToolArgumentsDelta {
                    content: "}".into(),
                }]
            );
            streamed.extend(close_chunks);
            streamed.extend(parser.finish());
            assert_eq!(parser.error(), None);
            assert_eq!(parser.tool_calls(), 1);
            assert_eq!(
                assembled_calls(&streamed),
                assembled_calls(&buffered),
                "streamed and buffered arguments must be byte-identical (nl={nl:?})"
            );
        }

        // 2. Zero-parameter constrained call (`{}`).
        let zero_ids = call_ids("\n<function=ping>\n</function>\n", true);
        let (buffered, _, b_err) = run_parser(
            &enc,
            &zero_ids,
            vec!["ping"],
            true,
            false,
            outcomes.clone(),
            false,
        );
        let (streamed, s_calls, s_err) =
            run_parser(&enc, &zero_ids, vec!["ping"], true, true, outcomes, false);
        assert_eq!(b_err, None);
        assert_eq!(s_err, None);
        assert_eq!(s_calls, 1);
        assert_eq!(assembled_calls(&streamed), vec![("ping".into(), "{}".into())]);
        assert_eq!(assembled_calls(&streamed), assembled_calls(&buffered));
    }

    #[test]
    fn unconstrained_fallback_undeclared_and_non_parallel_calls_hold_atomically() {
        let enc = super::super::fixtures::encoding();
        let body = concat!(
            "\n<function=fb>\n",
            "<parameter=x>\nfirst\n</parameter>\n",
            "<parameter=x>\nsecond\n</parameter>\n",
            "</function>\n"
        );
        let ids = call_ids(body, true);

        // Both Unconstrained and Fallback hold until TOOL_CLOSE and preserve last-value-wins + raw string.
        for outcome in [ToolGrammarOutcome::Unconstrained, ToolGrammarOutcome::Fallback] {
            let outcomes = BTreeMap::from([("fb".to_owned(), outcome)]);
            let mut parser = OutputParser::new(&enc, false, vec![])
                .with_tools(vec!["fb".into()], true)
                .with_stream_args(true, outcomes);
            for &id in &ids[..ids.len() - 1] {
                assert!(
                    parser.push_token(id).unwrap().is_empty(),
                    "{outcome:?} must not emit begin/name/delta before TOOL_CLOSE"
                );
            }
            let out = parser.push_token(TOOL_CLOSE).unwrap();
            assert_eq!(
                out,
                vec![OutputChunk::ToolCall {
                    tool_name: "fb".into(),
                    arguments: r#"{"x":"second"}"#.into(),
                }]
            );
            assert_eq!(parser.error(), None);
            assert_eq!(parser.tool_calls(), 1);
        }

        // Undeclared or unreadable names emit zero chunks before rejecting at TOOL_CLOSE.
        let constrained = BTreeMap::from([("weather".to_owned(), ToolGrammarOutcome::Constrained)]);
        for (bad_body, expected_err) in [
            (
                "\n<function=other>\n<parameter=x>\n1\n</parameter>\n</function>\n",
                "undeclared Qwen4 tool",
            ),
            (
                "\n<function=>\n<parameter=x>\n1\n</parameter>\n</function>\n",
                "undeclared Qwen4 tool",
            ),
            (
                "\n<function=wea<ther>\n<parameter=x>\n1\n</parameter>\n</function>\n",
                "undeclared Qwen4 tool",
            ),
            (
                "\n<function=wea\nther>\n<parameter=x>\n1\n</parameter>\n</function>\n",
                "undeclared Qwen4 tool",
            ),
            ("garbage without function tag", "invalid tool-call"),
        ] {
            let ids = call_ids(bad_body, true);
            let (chunks, calls, err) = run_parser(
                &enc,
                &ids,
                vec!["weather"],
                true,
                true,
                constrained.clone(),
                false,
            );
            assert!(
                chunks.is_empty(),
                "rejected call `{bad_body:?}` leaked chunks: {chunks:?}"
            );
            assert_eq!(calls, 0);
            assert!(
                err.as_deref().is_some_and(|e| e.contains(expected_err)),
                "unexpected error for `{bad_body:?}`: {err:?}"
            );
        }

        // Disallowed second call under parallel=false emits zero chunks for Call 1 before failing.
        let mut two = call_ids("\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n</function>\n", true);
        two.extend(call_ids("\n<function=weather>\n<parameter=city>\n\"Oslo\"\n</parameter>\n</function>\n", true));
        let (chunks, calls, err) =
            run_parser(&enc, &two, vec!["weather"], false, true, constrained, false);
        assert_eq!(calls, 1);
        assert_eq!(
            assembled_calls(&chunks),
            vec![("weather".into(), r#"{"city":"Taipei"}"#.into())],
            "disallowed Call 1 must leak zero deltas"
        );
        assert!(err.unwrap().contains("parallel_tool_calls=false"));
    }

    #[test]
    fn constrained_streaming_rejects_malformed_control_sequences_duplicates_and_nonfinite_numbers() {
        let enc = super::super::fixtures::encoding();
        let outcomes = BTreeMap::from([("weather".to_owned(), ToolGrammarOutcome::Constrained)]);
        let nested = format!("{}1{}", "[".repeat(130), "]".repeat(130));
        let cases = vec![
            (
                "duplicate-key",
                call_ids(
                    "\n<function=weather>\n<parameter=x>\n1\n</parameter>\n<parameter=x>\n2\n</parameter>\n</function>\n",
                    true,
                ),
                "duplicate parameter",
            ),
            (
                "missing-function-close",
                call_ids("\n<function=weather>\n<parameter=x>\n1\n</parameter>\n", true),
                "invalid tool-call",
            ),
            (
                "missing-parameter-close",
                call_ids("\n<function=weather>\n<parameter=x>\n1", true),
                "invalid tool-call",
            ),
            (
                "missing-newline-between-params",
                call_ids(
                    "\n<function=weather>\n<parameter=a>\n1\n</parameter><parameter=b>\n2\n</parameter>\n</function>\n",
                    true,
                ),
                "invalid tool-call",
            ),
            (
                "stray-text-between-params",
                call_ids(
                    "\n<function=weather>\n<parameter=a>\n1\n</parameter>\nSTRAY\n</function>\n",
                    true,
                ),
                "invalid tool-call",
            ),
            (
                "trailing-bytes-after-function-close",
                call_ids("\n<function=weather>\n</function>\nextra", true),
                "invalid tool-call",
            ),
            (
                "nonfinite-overflow",
                call_ids("\n<function=weather>\n<parameter=x>\n1e999\n</parameter>\n</function>\n", true),
                "nonfinite",
            ),
            (
                "nonfinite-nan",
                call_ids("\n<function=weather>\n<parameter=x>\nNaN\n</parameter>\n</function>\n", true),
                "nonfinite",
            ),
            (
                "nonfinite-nested-inf",
                call_ids(
                    "\n<function=weather>\n<parameter=x>\n{\"n\":-Infinity}\n</parameter>\n</function>\n",
                    true,
                ),
                "nonfinite",
            ),
            (
                "excessive-nesting",
                call_ids(
                    &format!("\n<function=weather>\n<parameter=x>\n{nested}\n</parameter>\n</function>\n"),
                    true,
                ),
                "nesting",
            ),
            (
                "eos-before-tool-close",
                {
                    let mut ids = call_ids(
                        "\n<function=weather>\n<parameter=x>\n1\n</parameter>\n</function>\n",
                        false,
                    );
                    ids.push(248046);
                    ids
                },
                "missing </tool_call> control ID",
            ),
        ];

        for (label, ids, expected_err) in cases {
            let (chunks, _, err) = run_parser(
                &enc,
                &ids,
                vec!["weather"],
                true,
                true,
                outcomes.clone(),
                false,
            );
            assert!(
                err.as_deref().is_some_and(|e| e.contains(expected_err)),
                "{label}: expected `{expected_err}`, got {err:?}"
            );
            // None of these malformed/invalid calls may emit the closing brace `}`.
            for (_, args) in assembled_calls(&chunks) {
                assert!(
                    serde_json::from_str::<serde_json::Value>(&args).is_err(),
                    "{label}: malformed streamed call emitted complete JSON `{args}`"
                );
            }
        }
    }

    #[test]
    fn finish_length_handles_truncation_at_every_stage_for_constrained_and_held_calls() {
        let enc = super::super::fixtures::encoding();
        let outcomes = BTreeMap::from([
            ("weather".to_owned(), ToolGrammarOutcome::Constrained),
            ("fb".to_owned(), ToolGrammarOutcome::Fallback),
        ]);

        // Cut before `<function=weather>\n` closes -> 0 chunks, 0 calls.
        let cut_header = call_ids("\n<function=wea", false);
        let (chunks, calls, err) = run_parser(
            &enc,
            &cut_header,
            vec!["weather"],
            true,
            true,
            outcomes.clone(),
            true,
        );
        assert_eq!(err, None);
        assert!(chunks.is_empty());
        assert_eq!(calls, 0);

        // Cut between parameters -> first parameter streamed without `}`, no error.
        let cut_between = call_ids("\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n", false);
        let (chunks, calls, err) = run_parser(
            &enc,
            &cut_between,
            vec!["weather"],
            true,
            true,
            outcomes.clone(),
            true,
        );
        assert_eq!(err, None);
        assert_eq!(calls, 1);
        assert_eq!(
            assembled_calls(&chunks),
            vec![("weather".into(), r#"{"city":"Taipei""#.into())]
        );

        // Cut inside param 2 value (including mid-UTF-8 byte of '台') -> only param 1 streamed, no error.
        let mut cut_value = call_ids(
            "\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n<parameter=note>\n\"",
            false,
        );
        cut_value.push(u32::from("台".as_bytes()[0]));
        let (chunks, calls, err) = run_parser(
            &enc,
            &cut_value,
            vec!["weather"],
            true,
            true,
            outcomes.clone(),
            true,
        );
        assert_eq!(err, None);
        assert_eq!(calls, 1);
        assert_eq!(
            assembled_calls(&chunks),
            vec![("weather".into(), r#"{"city":"Taipei""#.into())]
        );

        // Cut after `</function>\n` before `TOOL_CLOSE` -> no `}`, no error.
        let cut_before_close = call_ids(
            "\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n</function>\n",
            false,
        );
        let (chunks, calls, err) = run_parser(
            &enc,
            &cut_before_close,
            vec!["weather"],
            true,
            true,
            outcomes.clone(),
            true,
        );
        assert_eq!(err, None);
        assert_eq!(calls, 1);
        assert_eq!(
            assembled_calls(&chunks),
            vec![("weather".into(), r#"{"city":"Taipei""#.into())]
        );

        // Fallback and buffered calls truncated before TOOL_CLOSE emit zero chunks.
        for (stream_args, name) in [(true, "fb"), (false, "weather")] {
            let cut_held = call_ids(
                &format!("\n<function={name}>\n<parameter=x>\n\"ok\"\n</parameter>\n</function>\n"),
                false,
            );
            let (chunks, calls, err) = run_parser(
                &enc,
                &cut_held,
                vec!["weather", "fb"],
                true,
                stream_args,
                outcomes.clone(),
                true,
            );
            assert_eq!(err, None);
            assert!(chunks.is_empty());
            assert_eq!(calls, 0);
        }
    }

    fn run_chunked_parts(
        enc: &Qwen4MoeEncoding,
        chunks_in: &[&str],
        tools: Vec<&str>,
        outcomes: BTreeMap<String, ToolGrammarOutcome>,
    ) -> (Vec<OutputChunk>, usize, Option<String>) {
        let mut parser = OutputParser::new(enc, false, vec![])
            .with_tools(tools.into_iter().map(str::to_owned).collect(), true)
            .with_stream_args(true, outcomes);
        let mut out = Vec::new();
        out.extend(parser.push_token(TOOL_OPEN).unwrap());
        for &piece in chunks_in {
            if let Err(err) = parser.part(piece, false, &mut out) {
                parser.error = Some(err.to_string());
                break;
            }
        }
        if parser.error().is_none() {
            out.extend(parser.push_token(TOOL_CLOSE).unwrap());
        }
        if parser.error().is_none() {
            out.extend(parser.finish());
        }
        (out, parser.tool_calls(), parser.error())
    }

    #[test]
    fn large_parameter_value_streams_in_linear_scan_window_and_matches_buffered() {
        let enc = super::super::fixtures::encoding();
        let outcomes = BTreeMap::from([("write_file".to_owned(), ToolGrammarOutcome::Constrained)]);

        // Build >64 KiB JSON string + >64 KiB raw text packed with near-match `\n</paramete `
        // fragments to exercise incremental scanning across >130k single-byte token pushes.
        let json_unit = r#"line 台北🚀 </parameter>\n</paramete> \"quoted\" "#;
        let mut large_json_inner = String::with_capacity(70_000);
        while large_json_inner.len() < 65_536 {
            large_json_inner.push_str(json_unit);
        }
        let large_json = format!("\"{large_json_inner}\"");

        let raw_unit = "chunk-台北🚀\n</paramete \r</parameter> inline</parameter> ";
        let mut large_raw = String::with_capacity(70_000);
        while large_raw.len() < 65_536 {
            large_raw.push_str(raw_unit);
        }

        let header = "\n<function=write_file>\n";
        let p1 = format!("<parameter=content>\n{large_json}\n</parameter>");
        let p2 = format!("\n<parameter=notes>\r\n{large_raw}\r\n</parameter>");
        let close_fn = "\n</function>\n";
        let full_body = format!("{header}{p1}{p2}{close_fn}");

        let expected = parse_call(&full_body, &BTreeMap::new()).expect("buffered parse_call succeeds");
        let OutputChunk::ToolCall {
            tool_name: expected_name,
            arguments: expected_args,
        } = expected
        else {
            panic!("expected ToolCall chunk");
        };

        let mut parser = OutputParser::new(&enc, false, vec![])
            .with_tools(vec!["write_file".into()], true)
            .with_stream_args(true, outcomes.clone());
        let mut streamed = Vec::new();
        assert!(parser.push_token(TOOL_OPEN).unwrap().is_empty());
        for id in bytes(header) {
            streamed.extend(parser.push_token(id).unwrap());
        }

        // Feed both 64 KiB parameters 1 byte per token and assert the incremental scan window
        // stays strictly O(1) (<= (PARAMETER_END.len() - 1) + 3 bytes for UTF-8 char backoff).
        let max_tail = (PARAMETER_END.len() - 1) + 3;
        for param in [&p1, &p2] {
            let param_ids = bytes(param);
            let mut prev_scan_from = 0usize;
            let mut in_value_steps = 0usize;
            for &id in &param_ids[..param_ids.len() - 1] {
                let emitted = parser.push_token(id).unwrap();
                assert!(emitted.is_empty(), "mid-parameter token emitted unexpectedly");
                if let CallState::Streaming(streaming) = &parser.call_state {
                    if let StreamStage::InParamValue {
                        value_start,
                        scan_from,
                        ..
                    } = streaming.stage
                    {
                        in_value_steps += 1;
                        assert!(scan_from >= value_start);
                        assert!(scan_from >= prev_scan_from);
                        assert!(parser.call.is_char_boundary(scan_from));
                        assert!(
                            parser.call.len() - scan_from <= max_tail,
                            "scan tail {} exceeded O(1) bound {max_tail} at call len {}",
                            parser.call.len() - scan_from,
                            parser.call.len()
                        );
                        prev_scan_from = scan_from;
                    }
                }
            }
            assert!(in_value_steps > 65_536);
            let done_chunks = parser.push_token(*param_ids.last().unwrap()).unwrap();
            assert_eq!(done_chunks.len(), 1, "parameter must emit exactly one delta on close");
            streamed.extend(done_chunks);
        }

        for id in bytes(close_fn) {
            assert!(parser.push_token(id).unwrap().is_empty());
        }
        streamed.extend(parser.push_token(TOOL_CLOSE).unwrap());
        streamed.extend(parser.finish());
        assert_eq!(parser.error(), None);
        assert_eq!(parser.tool_calls(), 1);
        assert_eq!(
            assembled_calls(&streamed),
            vec![(expected_name, expected_args)]
        );

        // Verify `Prefix` and `InParamName` also advance their scan cursors in O(1) per token.
        let long_name = "k".repeat(4096);
        let mut name_parser = OutputParser::new(&enc, false, vec![])
            .with_tools(vec!["write_file".into()], true)
            .with_stream_args(true, outcomes.clone());
        assert!(name_parser.push_token(TOOL_OPEN).unwrap().is_empty());
        for id in bytes(&format!("\n<function={long_name}")) {
            assert!(name_parser.push_token(id).unwrap().is_empty());
            if let CallState::Prefix { scan_from } = name_parser.call_state {
                if name_parser.call.len() > 1 + FUNCTION_PREFIX.len() {
                    assert_eq!(scan_from, name_parser.call.len());
                }
            }
        }

        let mut param_name_parser = OutputParser::new(&enc, false, vec![])
            .with_tools(vec!["write_file".into()], true)
            .with_stream_args(true, outcomes);
        assert!(param_name_parser.push_token(TOOL_OPEN).unwrap().is_empty());
        for id in bytes(header) {
            let _ = param_name_parser.push_token(id).unwrap();
        }
        for id in bytes(&format!("<parameter={long_name}")) {
            assert!(param_name_parser.push_token(id).unwrap().is_empty());
            if let CallState::Streaming(streaming) = &param_name_parser.call_state {
                if let StreamStage::InParamName { scan_from, .. } = streaming.stage {
                    assert_eq!(scan_from, param_name_parser.call.len());
                }
            }
        }
        for id in bytes(">\n1\n</parameter>\n</function>\n") {
            let _ = param_name_parser.push_token(id).unwrap();
        }
        let close = param_name_parser.push_token(TOOL_CLOSE).unwrap();
        assert_eq!(
            close,
            vec![OutputChunk::ToolArgumentsDelta {
                content: "}".into()
            }]
        );
        assert_eq!(param_name_parser.error(), None);
    }

    #[test]
    fn multibyte_utf8_preceding_split_parameter_end_handles_char_boundaries() {
        let enc = super::super::fixtures::encoding();
        let outcomes = BTreeMap::from([("echo".to_owned(), ToolGrammarOutcome::Constrained)]);

        // Include raw text ending directly in 4-byte emoji / 3-byte CJK (so `len - keep` lands
        // inside every interior UTF-8 continuation byte while scanning the closing tag), JSON
        // strings, and a value beginning immediately with a 4-byte emoji at `value_start`.
        let values = [
            "🚀",
            "台北🚀",
            "prefix-ascii-台北漢😀🚀",
            "\"台北漢😀🚀\"",
        ];

        for nl in ["\n", "\r\n"] {
            let delim = format!("{nl}</parameter>");
            for val in values {
                let header = format!("{nl}<function=echo>{nl}<parameter=msg>{nl}");
                let suffix = format!("{nl}</function>{nl}");
                let full_body = format!("{header}{val}{delim}{suffix}");
                let OutputChunk::ToolCall {
                    tool_name: exp_name,
                    arguments: exp_args,
                } = parse_call(&full_body, &BTreeMap::new()).expect("buffered parse_call succeeds")
                else {
                    panic!("expected ToolCall chunk");
                };
                let expected = vec![(exp_name, exp_args)];

                // 1. 1-byte token-by-token via `push_token` (hits every non-boundary byte inside
                //    4-byte emoji and 3-byte CJK while advancing across the split delimiter).
                let ids = call_ids(&full_body, true);
                let (streamed, calls, err) = run_parser(
                    &enc,
                    &ids,
                    vec!["echo"],
                    true,
                    true,
                    outcomes.clone(),
                    false,
                );
                assert_eq!(err, None, "1-byte split failed for val={val:?}, nl={nl:?}");
                assert_eq!(calls, 1);
                assert_eq!(assembled_calls(&streamed), expected);

                // 2. Every exact 2-piece split across `\r\n</parameter>` and `\n</parameter>`
                //    (including `\r` | `\n`, `\n` | `</parameter>`, mid-tag, and `</parameter` | `>`).
                for split in 1..delim.len() {
                    let (d1, d2) = delim.split_at(split);
                    let (streamed, calls, err) = run_chunked_parts(
                        &enc,
                        &[&header, val, d1, d2, &suffix],
                        vec!["echo"],
                        outcomes.clone(),
                    );
                    assert_eq!(
                        err, None,
                        "2-piece split {split} failed for val={val:?}, nl={nl:?}"
                    );
                    assert_eq!(calls, 1);
                    assert_eq!(assembled_calls(&streamed), expected);
                }

                // 3. 1-char splits across the value + 2-byte splits across the ASCII delimiter.
                let mut pieces: Vec<&str> = vec![&header];
                for (idx, ch) in val.char_indices() {
                    pieces.push(&val[idx..idx + ch.len_utf8()]);
                }
                let mut pos = 0;
                while pos < delim.len() {
                    let next = (pos + 2).min(delim.len());
                    pieces.push(&delim[pos..next]);
                    pos = next;
                }
                pieces.push(&suffix);
                let (streamed, calls, err) =
                    run_chunked_parts(&enc, &pieces, vec!["echo"], outcomes.clone());
                assert_eq!(
                    err, None,
                    "1-char + 2-byte split failed for val={val:?}, nl={nl:?}"
                );
                assert_eq!(calls, 1);
                assert_eq!(assembled_calls(&streamed), expected);
            }
        }
    }

    #[test]
    fn literal_closing_tag_inside_parameter_value_does_not_false_close_or_miss_real_close() {
        let enc = super::super::fixtures::encoding();
        let outcomes = BTreeMap::from([("emit".to_owned(), ToolGrammarOutcome::Constrained)]);

        for nl in ["\n", "\r\n"] {
            let header = format!("{nl}<function=emit>{nl}");
            let p1 = format!(
                "<parameter=json_str>{nl}\"a</parameter>b\\n</parameter>c\\r\\n</parameter></parameter>\\n</paramete\"{nl}</parameter>"
            );
            let p2 = format!(
                "{nl}<parameter=raw_txt>{nl}alpha</parameter>beta</parameter>gamma\n</paramete\n</parameterx>\r</parameter>omega{nl}</parameter>"
            );
            let close_fn = format!("{nl}</function>{nl}");
            let full_body = format!("{header}{p1}{p2}{close_fn}");
            let OutputChunk::ToolCall {
                tool_name: exp_name,
                arguments: exp_args,
            } = parse_call(&full_body, &BTreeMap::new()).expect("buffered parse_call succeeds")
            else {
                panic!("expected ToolCall chunk");
            };

            let mut parser = OutputParser::new(&enc, false, vec![])
                .with_tools(vec!["emit".into()], true)
                .with_stream_args(true, outcomes.clone());
            let mut streamed = Vec::new();
            assert!(parser.push_token(TOOL_OPEN).unwrap().is_empty());
            for id in bytes(&header) {
                streamed.extend(parser.push_token(id).unwrap());
            }

            // Feed each parameter 1 byte at a time: none of the literal/near-match `</parameter>`
            // sequences may trigger an early close, and the real closing `>` must emit immediately.
            for param in [&p1, &p2] {
                let ids = bytes(param);
                for (i, &id) in ids[..ids.len() - 1].iter().enumerate() {
                    let out = parser.push_token(id).unwrap();
                    assert!(
                        out.is_empty(),
                        "false close at byte {i} of param (nl={nl:?}): {out:?}"
                    );
                }
                let emitted = parser.push_token(*ids.last().unwrap()).unwrap();
                assert_eq!(
                    emitted.len(),
                    1,
                    "missed real close on final `>` (nl={nl:?})"
                );
                streamed.extend(emitted);
            }

            for id in bytes(&close_fn) {
                assert!(parser.push_token(id).unwrap().is_empty());
            }
            streamed.extend(parser.push_token(TOOL_CLOSE).unwrap());
            streamed.extend(parser.finish());
            assert_eq!(parser.error(), None);
            assert_eq!(parser.tool_calls(), 1);
            assert_eq!(assembled_calls(&streamed), vec![(exp_name, exp_args)]);
        }

        // An unescaped `\n</parameter>` terminates the parameter (matching `PARAM`'s non-greedy
        // regex); any trailing text and second `\n</parameter>` fails closed without emitting `}`.
        let ids = call_ids(
            "\n<function=emit>\n<parameter=raw_txt>\nline1\n</parameter>\nline2\n</parameter>\n</function>\n",
            true,
        );
        let (chunks, _, err) = run_parser(&enc, &ids, vec!["emit"], true, true, outcomes, false);
        assert!(
            err.as_deref().is_some_and(|e| e.contains("invalid tool-call")),
            "expected invalid tool-call error, got {err:?}"
        );
        for (_, args) in assembled_calls(&chunks) {
            assert!(serde_json::from_str::<serde_json::Value>(&args).is_err());
        }
    }

    #[test]
    fn ignore_eos_keeps_qwen4_moe_token_parser_open_across_eos_ids() {
        let enc = super::super::fixtures::encoding();
        // Without ignore_eos: EOS (248046) in Content immediately sets GlmStop::Marker("EOS").
        let mut normal = OutputParser::new(&enc, false, Vec::new());
        let mut out = Vec::new();
        for id in bytes("hi").into_iter().chain([248046]).chain(bytes("more")) {
            out.extend(normal.push_token(id).unwrap());
        }
        assert!(matches!(normal.stop(), Some(GlmStop::Marker(_))));
        assert_eq!(normal.error(), None);
        let text: String = out
            .iter()
            .filter_map(|c| match c {
                OutputChunk::Raw { content } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "hi");

        // With ignore_eos: both EOS IDs (248046, 248044) are ignored without stopping or
        // erroring even during Reasoning, and subsequent tokens continue streaming until Length.
        let mut ignored = OutputParser::new(&enc, true, Vec::new())
            .with_stop_policy(cuteafd_core::StopPolicy { ignore_eos: true, min_tokens: 0 });
        let mut out = Vec::new();
        for id in bytes("plan")
            .into_iter()
            .chain([248046, THINK_CLOSE])
            .chain(bytes("hi"))
            .chain([248044])
            .chain(bytes("more"))
        {
            out.extend(ignored.push_token(id).unwrap());
        }
        assert!(ignored.stop().is_none(), "ignore_eos must not halt Qwen4MoE parser");
        assert_eq!(ignored.error(), None);
        out.extend(ignored.finish_length());
        let answer: String = out
            .iter()
            .filter_map(|c| match c {
                OutputChunk::Raw { content } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(answer, "himore");

        // With no tools declared and ignore_eos=true (or below min_tokens): TOOL_OPEN/TOOL_CLOSE
        // after EOS do not crash the parser, and min_tokens suppresses EOS before the threshold.
        let mut min_p = OutputParser::new(&enc, false, vec![])
            .with_tools(vec![], true)
            .with_stop_policy(cuteafd_core::StopPolicy { ignore_eos: false, min_tokens: 3 });
        let mut out = Vec::new();
        for id in [b'a' as u32, 248046, TOOL_OPEN, b'b' as u32, TOOL_CLOSE] {
            out.extend(min_p.push_token(id).unwrap());
        }
        assert_eq!(min_p.error(), None);
        assert_eq!(min_p.stop(), None);
        min_p.set_stop_suppressed(false);
        out.extend(min_p.push_token(b'c' as u32).unwrap());
        out.extend(min_p.push_token(248046).unwrap());
        out.extend(min_p.finish());
        assert_eq!(min_p.error(), None);
        assert!(matches!(min_p.stop(), Some(GlmStop::Marker(_))));
        let text: String = out
            .iter()
            .filter_map(|c| match c {
                OutputChunk::Raw { content } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "abc");
    }
}
