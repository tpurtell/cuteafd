//! Incremental ERNIE completion parser: `<ernie:think>` reasoning, visible
//! content, and `<ernie:tool_call>` blocks of
//! `<invoke name="N"><parameter name="k">v</parameter></invoke>` calls, the
//! checkpoint's `decoding_ernie.py` grammar. A parameter value is the raw
//! string when the tool's schema admits a string (strings win scalar unions,
//! as for MiniMax), and JSON otherwise.
//!
//! The shared engine emits text chunks, so generated marker-looking strings
//! have the same interpretation as the checkpoint's string-completion parser
//! (ID-source-preserving parsing is not claimed). Chunk boundaries are
//! immaterial. Each call is released when its `</invoke>` closes; with
//! argument streaming its name streams at `<invoke ...>` and each argument at
//! its `</parameter>`. Where the official parser raises, a call that has not
//! streamed is returned as content (with the rest of its block), as other
//! families do; one that has streamed fails the response. A block cut by the
//! length limit is dropped from content, as the official parser keeps it out
//! of `content`. Client stop sequences apply to visible text only.
use deepseek_recipe::stream::OutputChunk;
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::Value;

use super::{CALL, CALL_END, END, INVOKE_END, MASK, PARAMETER_END, START, THINK, THINK_END};
use crate::openai::chat::glm5::{GlmStop, TextParser};
use crate::openai::chat::minimax::parser::accepts_string;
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
    keys: Vec<String>,
    /// The JSON arguments assembled so far, from `{`.
    arguments: String,
    streamed: bool,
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
}

impl ErnieOutputParser {
    pub fn new(options: ErnieParserOptions) -> Self { Self::with_stream_args(options, false) }

    pub fn with_stream_args(mut options: ErnieParserOptions, stream_args: bool) -> Self {
        options.stop_sequences.retain(|s| !s.is_empty());
        let mode = if options.thinking { Mode::Reasoning } else { Mode::Content };
        Self { options, mode, pending: String::new(), raw: String::new(), call: None, block_calls: 0,
            after_block: false, calls: 0, stop: None, error: None, done: false, stream_args: ArgStream::new(stream_args) }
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
            END | MASK if !reasoning => {
                let trailing = !self.pending.trim().is_empty();
                self.end(GlmStop::Marker(marker));
                if trailing { self.fail("ERNIE unexpected text after assistant end".into()); }
            }
            // No tools declared: a generated call marker ends the turn as a
            // plain stop. Text before it is kept; the marker and everything
            // after it are dropped, never parsed or sent as tool_calls.
            CALL | CALL_END if !tools => self.end(GlmStop::Marker(marker)),
            CALL if !reasoning => {
                self.mode = Mode::Block;
                self.raw = marker;
                self.block_calls = 0;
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
                let streamed = self.stream_args.enabled();
                if streamed {
                    self.calls += 1;
                    self.stream_args.begin(out);
                    self.stream_args.call(&name, out);
                    self.stream_args.delta("{", out);
                }
                self.call = Some(Call { name, keys: Vec::new(), arguments: "{".into(), streamed });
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
            self.take(INVOKE_END.len());
            let mut call = self.call.take().expect("an invoke is open");
            call.arguments.push('}');
            if call.streamed {
                self.stream_args.delta("}", out);
            } else {
                self.calls += 1;
                out.push(OutputChunk::ToolCall { tool_name: call.name, arguments: call.arguments });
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
        let call = self.call.as_ref().expect("an invoke is open");
        if call.keys.contains(&key) { return self.lose("duplicate parameter", out); }
        let raw = &self.pending[length..length + end];
        let Some(value) = self.value(&call.name, &key, raw) else { return self.lose("parameter value does not match its schema type", out) };
        let fragment = format!("{}{}:{}", if call.keys.is_empty() { "" } else { "," },
            Value::String(key.clone()), value);
        self.take(length + end + PARAMETER_END.len());
        let call = self.call.as_mut().expect("an invoke is open");
        call.keys.push(key);
        call.arguments.push_str(&fragment);
        if call.streamed { self.stream_args.delta(&fragment, out); }
        true
    }

    /// A raw value: a string where the schema admits one, else JSON.
    fn value(&self, tool: &str, key: &str, raw: &str) -> Option<Value> {
        let schema = self.options.tools.as_deref().unwrap_or_default().iter()
            .find(|t| t.name == tool).map(|t| &t.parameters)?;
        let property = schema["properties"].get(key).unwrap_or(&Value::Null);
        if accepts_string(property, schema, 0) { return Some(Value::String(raw.to_owned())); }
        serde_json::from_str::<Value>(raw).ok()
    }

    /// Where the official parser raises. A streamed call cannot be retracted
    /// and fails the response; otherwise the unreleased block text is content.
    fn lose(&mut self, reason: &str, out: &mut Vec<OutputChunk>) -> bool {
        if self.call.as_ref().is_some_and(|call| call.streamed) {
            self.fail(format!("ERNIE malformed tool call: {reason}"));
            return false;
        }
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
    /// keeps unparsed call text out of content. A streamed call stays counted.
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
}
