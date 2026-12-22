//! Ergo's response_template separates reasoning, text and repeated JSON calls.
//! Non-streamed responses hold each call until `<ctrl4>` closes; streamed
//! responses emit `ToolCallBegin`, `ToolCall`, and `ToolArgumentsDelta` once
//! `"name"` and `"arguments":{` open cleanly while still validating the full
//! envelope before completing the call.
use deepseek_recipe::stream::OutputChunk;
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::Value;
use crate::openai::chat::{
    glm5::{parser::GlmStop, TextParser},
    stream_args::{ArgStream, held_prefix, name_is_readable},
};
use super::{CALL, CALL_CLOSE, END, EOS, THINK, THINK_CLOSE, TURN};

#[derive(Debug, Clone, Default)]
pub struct ErgoParserOptions {
    pub thinking: bool,
    pub tools: Option<Vec<ToolDefinition>>,
    pub stop_sequences: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode { Reasoning, Content, Call, Done }

#[derive(Debug, Default)]
struct JsonScan {
    depth: i32,
    in_string: bool,
    escape: bool,
    started: bool,
}

impl JsonScan {
    /// Scan `text`, returning the byte offset just past the closing brace of
    /// the first complete JSON object, or `None` while it remains open.
    fn scan(&mut self, text: &str) -> Option<usize> {
        for (index, byte) in text.bytes().enumerate() {
            if self.in_string {
                if self.escape {
                    self.escape = false;
                } else if byte == b'\\' {
                    self.escape = true;
                } else if byte == b'"' {
                    self.in_string = false;
                }
                continue;
            }
            match byte {
                b'"' => self.in_string = true,
                b'{' => {
                    self.depth += 1;
                    self.started = true;
                }
                b'}' => {
                    self.depth -= 1;
                    if self.started && self.depth == 0 {
                        return Some(index + 1);
                    }
                }
                _ => {}
            }
        }
        None
    }
}

#[derive(Debug, Default)]
struct StreamingCall {
    scan: JsonScan,
    assembled: String,
    arguments_closed: bool,
}

#[derive(Debug, Default)]
enum CallState {
    #[default]
    Prefix,
    Hold,
    Streaming(StreamingCall),
}

enum HeaderMatch {
    Pending,
    Streaming { name: String, args_start: usize },
    FallbackHold,
}

fn ws_len(s: &str) -> usize {
    s.len() - s.trim_start().len()
}

fn parse_json_str(s: &str, at: usize) -> Result<Option<(String, usize)>, ()> {
    if at >= s.len() {
        return Ok(None);
    }
    if !s[at..].starts_with('"') {
        return Err(());
    }
    let mut de = serde_json::Deserializer::from_str(&s[at..]).into_iter::<String>();
    match de.next() {
        Some(Ok(val)) => Ok(Some((val, at + de.byte_offset()))),
        Some(Err(err)) if err.is_eof() => Ok(None),
        _ => Err(()),
    }
}

fn parse_streaming_call_header(s: &str) -> HeaderMatch {
    let mut i = ws_len(s);
    if i == s.len() {
        return HeaderMatch::Pending;
    }
    if !s[i..].starts_with('{') {
        return HeaderMatch::FallbackHold;
    }
    i += 1 + ws_len(&s[i + 1..]);
    let (key, next_i) = match parse_json_str(s, i) {
        Ok(Some(v)) => v,
        Ok(None) => return HeaderMatch::Pending,
        Err(()) => return HeaderMatch::FallbackHold,
    };
    if key != "name" {
        return HeaderMatch::FallbackHold;
    }
    i = next_i + ws_len(&s[next_i..]);
    if i == s.len() {
        return HeaderMatch::Pending;
    }
    if !s[i..].starts_with(':') {
        return HeaderMatch::FallbackHold;
    }
    i += 1 + ws_len(&s[i + 1..]);
    let (name, next_i) = match parse_json_str(s, i) {
        Ok(Some(v)) => v,
        Ok(None) => return HeaderMatch::Pending,
        Err(()) => return HeaderMatch::FallbackHold,
    };
    i = next_i + ws_len(&s[next_i..]);
    if i == s.len() {
        return HeaderMatch::Pending;
    }
    if !s[i..].starts_with(',') {
        return HeaderMatch::FallbackHold;
    }
    i += 1 + ws_len(&s[i + 1..]);
    let (key2, next_i) = match parse_json_str(s, i) {
        Ok(Some(v)) => v,
        Ok(None) => return HeaderMatch::Pending,
        Err(()) => return HeaderMatch::FallbackHold,
    };
    if key2 != "arguments" {
        return HeaderMatch::FallbackHold;
    }
    i = next_i + ws_len(&s[next_i..]);
    if i == s.len() {
        return HeaderMatch::Pending;
    }
    if !s[i..].starts_with(':') {
        return HeaderMatch::FallbackHold;
    }
    i += 1 + ws_len(&s[i + 1..]);
    if i == s.len() {
        return HeaderMatch::Pending;
    }
    if !s[i..].starts_with('{') {
        return HeaderMatch::FallbackHold;
    }
    HeaderMatch::Streaming { name, args_start: i }
}

fn extract_raw_arguments_slice(obj_str: &str) -> Option<String> {
    let mut i = ws_len(obj_str);
    if !obj_str[i..].starts_with('{') {
        return None;
    }
    i += 1;
    loop {
        i += ws_len(&obj_str[i..]);
        if obj_str[i..].starts_with('}') {
            return None;
        }
        let (key, after_key) = parse_json_str(obj_str, i).ok().flatten()?;
        i = after_key + ws_len(&obj_str[after_key..]);
        if !obj_str[i..].starts_with(':') {
            return None;
        }
        i += 1 + ws_len(&obj_str[i + 1..]);
        if key == "arguments" {
            if !obj_str[i..].starts_with('{') {
                return None;
            }
            let mut scan = JsonScan::default();
            let end = scan.scan(&obj_str[i..])?;
            return Some(obj_str[i..i + end].to_owned());
        }
        let mut de = serde_json::Deserializer::from_str(&obj_str[i..]).into_iter::<Value>();
        de.next()?.ok()?;
        i += de.byte_offset();
        i += ws_len(&obj_str[i..]);
        if obj_str[i..].starts_with(',') {
            i += 1;
        }
    }
}

#[derive(Debug)]
pub struct ErgoOutputParser {
    options: ErgoParserOptions,
    mode: Mode,
    pending: String,
    call: CallState,
    calls: usize,
    stop: Option<GlmStop>,
    error: Option<String>,
    stream_args: ArgStream,
    stop_suppressed: bool,
    allow_post_stop_markers: bool,
    saw_suppressed_stop: bool,
}

impl ErgoOutputParser {
    pub fn new(options: ErgoParserOptions) -> Self {
        Self::with_stream_args(options, false)
    }

    /// [`Self::new`] with incremental argument streaming controlled explicitly.
    pub fn with_stream_args(mut options: ErgoParserOptions, stream_args: bool) -> Self {
        options.stop_sequences.retain(|sequence| !sequence.is_empty());
        let mode = if options.thinking { Mode::Reasoning } else { Mode::Content };
        Self {
            options,
            mode,
            pending: String::new(),
            call: CallState::Prefix,
            calls: 0,
            stop: None,
            error: None,
            stream_args: ArgStream::new(stream_args),
            stop_suppressed: false,
            allow_post_stop_markers: false,
            saw_suppressed_stop: false,
        }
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
        if self.mode == Mode::Call && !matches!(self.call, CallState::Streaming(_)) {
            self.recover_or_fail("suppressed stop during Ergo tool call", true, &mut out);
        }
        out
    }

    fn recover_or_fail(&mut self, message: impl Into<String>, emit_pending: bool, out: &mut Vec<OutputChunk>) {
        if self.stop_suppressed || self.allow_post_stop_markers {
            self.mode = Mode::Content;
            self.call = CallState::Prefix;
            if emit_pending {
                let text = std::mem::take(&mut self.pending);
                self.emit(text, out);
            } else {
                self.pending.clear();
            }
        } else {
            self.fail(message);
        }
    }

    fn emit(&self, content: String, out: &mut Vec<OutputChunk>) {
        if !content.is_empty() {
            out.push(if self.mode == Mode::Reasoning { OutputChunk::Reasoning { content } }
                else { OutputChunk::Raw { content } });
        }
    }

    fn fail(&mut self, message: impl Into<String>) {
        self.error = Some(message.into());
        self.mode = Mode::Done;
        self.call = CallState::Prefix;
        self.pending.clear();
    }

    fn call_hold(&mut self, finishing: bool, out: &mut Vec<OutputChunk>) -> bool {
        // Parse JSON before looking for the closer, so delimiter spellings
        // inside a JSON string are not mistaken for structural markers.
        // Avoid reparsing on every ordinary argument fragment.
        if !finishing && !self.pending.contains(CALL_CLOSE) { return false; }
        let mut stream = serde_json::Deserializer::from_str(&self.pending).into_iter::<Value>();
        let value = match stream.next() {
            Some(Ok(value)) => value,
            Some(Err(error)) if !finishing && error.is_eof() => return false,
            _ if finishing => { self.recover_or_fail("truncated or invalid Ergo tool call", true, out); return false; }
            Some(Err(_)) => { self.recover_or_fail("invalid Ergo tool call JSON", true, out); return false; }
            None => return false,
        };
        let obj_end = stream.byte_offset();
        let rest = self.pending[obj_end..].trim_start();
        if !rest.starts_with(CALL_CLOSE) {
            if !finishing && CALL_CLOSE.starts_with(rest) { return false; }
            self.recover_or_fail("missing Ergo tool call closing marker", true, out);
            return false;
        }
        let consumed = self.pending.len() - rest.len() + CALL_CLOSE.len();
        let name = value["name"].as_str().filter(|name| name_is_readable(name, self.options.tools.as_deref()));
        let args = value["arguments"].as_object();
        if let (Some(name), Some(args)) = (name, args) {
            if value.as_object().is_some_and(|obj| obj.len() == 2) {
                let arguments = extract_raw_arguments_slice(&self.pending[..obj_end])
                    .unwrap_or_else(|| Value::Object(args.clone()).to_string());
                out.push(OutputChunk::ToolCall { tool_name: name.into(), arguments });
                self.pending.drain(..consumed);
                self.calls += 1;
                self.call = CallState::Prefix;
                self.mode = Mode::Content;
                return true;
            }
        }
        self.recover_or_fail("invalid or undeclared Ergo tool call", true, out);
        false
    }

    fn call_streaming(&mut self, mut streaming: StreamingCall, finishing: bool, out: &mut Vec<OutputChunk>) -> bool {
        if !streaming.arguments_closed {
            if self.pending.is_empty() {
                if finishing {
                    self.calls += 1;
                    self.recover_or_fail("truncated or invalid Ergo tool call", false, out);
                } else {
                    self.call = CallState::Streaming(streaming);
                }
                return false;
            }
            let closed = streaming.scan.scan(&self.pending);
            let emit = closed.unwrap_or(self.pending.len());
            let fragment: String = self.pending.drain(..emit).collect();
            streaming.assembled.push_str(&fragment);
            if closed.is_some() {
                // Hold the closing `}` until the outer `}<ctrl4>` envelope closes,
                // matching Kimi/GLM/Qwen/Muse/DeepSeek so a truncated or malformed
                // outer envelope remains incomplete for CompletionValidator.
                let prefix = &fragment[..fragment.len().saturating_sub(1)];
                self.stream_args.delta(prefix, out);
                if !serde_json::from_str::<Value>(&streaming.assembled).is_ok_and(|v| v.is_object()) {
                    self.calls += 1;
                    self.recover_or_fail("invalid Ergo tool call JSON", false, out);
                    return false;
                }
                streaming.arguments_closed = true;
                self.call = CallState::Streaming(streaming);
                return true;
            }
            self.stream_args.delta(&fragment, out);
            if finishing {
                self.calls += 1;
                self.recover_or_fail("truncated or invalid Ergo tool call", false, out);
            } else {
                self.call = CallState::Streaming(streaming);
            }
            return false;
        }
        let trimmed = self.pending.trim_start();
        if trimmed.is_empty() {
            if finishing {
                self.calls += 1;
                self.recover_or_fail("truncated or invalid Ergo tool call", false, out);
            } else {
                self.call = CallState::Streaming(streaming);
            }
            return false;
        }
        if !trimmed.starts_with('}') {
            self.calls += 1;
            self.recover_or_fail("invalid or undeclared Ergo tool call", false, out);
            return false;
        }
        let after_brace = trimmed[1..].trim_start();
        if !after_brace.starts_with(CALL_CLOSE) {
            if !finishing && CALL_CLOSE.starts_with(after_brace) {
                self.call = CallState::Streaming(streaming);
                return false;
            }
            self.calls += 1;
            self.recover_or_fail("missing Ergo tool call closing marker", false, out);
            return false;
        }
        let consumed = self.pending.len() - after_brace.len() + CALL_CLOSE.len();
        self.pending.drain(..consumed);
        self.stream_args.delta("}", out);
        self.calls += 1;
        self.call = CallState::Prefix;
        self.mode = Mode::Content;
        true
    }

    fn call(&mut self, finishing: bool, out: &mut Vec<OutputChunk>) -> bool {
        match std::mem::take(&mut self.call) {
            CallState::Hold => self.call_hold(finishing, out),
            CallState::Streaming(streaming) => self.call_streaming(streaming, finishing, out),
            CallState::Prefix => {
                if !self.stream_args.enabled() {
                    self.call = CallState::Hold;
                    return self.call_hold(finishing, out);
                }
                match parse_streaming_call_header(&self.pending) {
                    HeaderMatch::Pending => {
                        if finishing {
                            self.recover_or_fail("truncated or invalid Ergo tool call", true, out);
                        } else {
                            self.call = CallState::Prefix;
                        }
                        false
                    }
                    HeaderMatch::FallbackHold => {
                        self.call = CallState::Hold;
                        self.call_hold(finishing, out)
                    }
                    HeaderMatch::Streaming { name, args_start } => {
                        if !name_is_readable(&name, self.options.tools.as_deref()) {
                            self.call = CallState::Hold;
                            return self.call_hold(finishing, out);
                        }
                        self.pending.drain(..args_start);
                        self.stream_args.begin(out);
                        self.stream_args.call(&name, out);
                        self.call = CallState::Streaming(StreamingCall::default());
                        true
                    }
                }
            }
        }
    }

    fn step(&mut self, finishing: bool, out: &mut Vec<OutputChunk>) -> bool {
        if self.mode == Mode::Done { return false; }
        if self.mode == Mode::Call { return self.call(finishing, out); }
        // Kind 0: reasoning delimiters, 1: call start, 2: turn stop, 3: client stop.
        let mut markers = vec![(THINK, 0), (THINK_CLOSE, 0), (CALL, 1), (CALL_CLOSE, 2),
            (TURN, 2), (END, 2), (EOS, 2)];
        if self.mode == Mode::Content {
            markers.extend(self.options.stop_sequences.iter().map(|s| (s.as_str(), 3)));
        }
        let found = markers.iter().filter_map(|(marker, kind)| self.pending.find(marker)
            .map(|at| (at, marker.len(), *kind, (*marker).to_owned())))
            .min_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
        if let Some((at, len, kind, marker)) = found {
            let content: String = self.pending.drain(..at).collect();
            self.emit(content, out);
            self.pending.drain(..len);
            match kind {
                0 if marker == THINK_CLOSE => self.mode = Mode::Content,
                0 if self.mode == Mode::Reasoning => {},
                0 if self.stop_suppressed || self.allow_post_stop_markers => {}
                0 => self.fail("unexpected Ergo reasoning opener after content"),
                1 if self.saw_suppressed_stop => {}
                1 if self.mode == Mode::Content && self.options.tools.is_some() => self.mode = Mode::Call,
                1 if self.mode == Mode::Reasoning && self.options.tools.is_some() => {
                    if !(self.stop_suppressed || self.allow_post_stop_markers) {
                        self.fail("Ergo tool call before reasoning close");
                    }
                }
                2 if self.saw_suppressed_stop && marker == CALL_CLOSE => {}
                3 => {
                    self.mode = Mode::Done;
                    self.stop = Some(GlmStop::Sequence(marker));
                    self.pending.clear();
                }
                _ => {
                    if !self.stop_suppressed {
                        self.mode = Mode::Done;
                        self.stop = Some(GlmStop::Marker(marker));
                        self.pending.clear();
                    } else {
                        self.saw_suppressed_stop = true;
                    }
                }
            }
            return true;
        }
        let keep = if finishing { 0 } else { markers.iter().map(|(m, _)| held_prefix(&self.pending, m)).max().unwrap_or(0) };
        let len = self.pending.len() - keep;
        if len > 0 {
            let content: String = self.pending.drain(..len).collect();
            self.emit(content, out);
        }
        false
    }
}

impl TextParser for ErgoOutputParser {
    fn push(&mut self, text: &str) -> Vec<OutputChunk> {
        if self.mode == Mode::Done { return Vec::new(); }
        self.pending.push_str(text);
        let mut out = Vec::new();
        while self.step(false, &mut out) {}
        out
    }
    fn finish(&mut self) -> Vec<OutputChunk> {
        let mut out = Vec::new();
        while self.step(true, &mut out) {}
        self.mode = Mode::Done;
        out
    }
    fn finish_length(&mut self) -> Vec<OutputChunk> {
        let mut out = Vec::new();
        while self.mode != Mode::Done && self.mode != Mode::Call && self.step(true, &mut out) {}
        if self.mode == Mode::Call {
            if matches!(self.call, CallState::Streaming(_)) {
                self.calls += 1;
            }
            self.call = CallState::Prefix;
            self.pending.clear();
        }
        self.mode = Mode::Done;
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
        ErgoOutputParser::on_suppressed_stop(self)
    }
}
