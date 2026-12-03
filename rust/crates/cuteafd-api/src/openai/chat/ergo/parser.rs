//! Ergo's response_template separates reasoning, text and repeated JSON calls.
//! Calls are held until complete, including in streams; a malformed or
//! truncated call never becomes partial JSON in API tool arguments.
use deepseek_recipe::stream::OutputChunk;
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::Value;
use crate::openai::chat::{glm5::{parser::GlmStop, TextParser}, stream_args::{held_prefix, name_is_readable}};
use super::{CALL, CALL_CLOSE, END, EOS, THINK, THINK_CLOSE, TURN};

#[derive(Debug, Clone, Default)]
pub struct ErgoParserOptions {
    pub thinking: bool,
    pub tools: Option<Vec<ToolDefinition>>,
    pub stop_sequences: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode { Reasoning, Content, Call, Done }

#[derive(Debug)]
pub struct ErgoOutputParser {
    options: ErgoParserOptions,
    mode: Mode,
    pending: String,
    calls: usize,
    stop: Option<GlmStop>,
    error: Option<String>,
}

impl ErgoOutputParser {
    pub fn new(mut options: ErgoParserOptions) -> Self {
        options.stop_sequences.retain(|sequence| !sequence.is_empty());
        let mode = if options.thinking { Mode::Reasoning } else { Mode::Content };
        Self { options, mode, pending: String::new(), calls: 0, stop: None, error: None }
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
        self.pending.clear();
    }

    fn call(&mut self, finishing: bool, out: &mut Vec<OutputChunk>) -> bool {
        // Parse JSON before looking for the closer, so delimiter spellings
        // inside a JSON string are not mistaken for structural markers.
        // Avoid reparsing on every ordinary argument fragment.
        if !finishing && !self.pending.contains(CALL_CLOSE) { return false; }
        let mut stream = serde_json::Deserializer::from_str(&self.pending).into_iter::<Value>();
        let value = match stream.next() {
            Some(Ok(value)) => value,
            Some(Err(error)) if !finishing && error.is_eof() => return false,
            _ if finishing => { self.fail("truncated or invalid Ergo tool call"); return false; }
            Some(Err(_)) => { self.fail("invalid Ergo tool call JSON"); return false; }
            None => return false,
        };
        let rest = self.pending[stream.byte_offset()..].trim_start();
        if !rest.starts_with(CALL_CLOSE) {
            if !finishing && CALL_CLOSE.starts_with(rest) { return false; }
            self.fail("missing Ergo tool call closing marker");
            return false;
        }
        let consumed = self.pending.len() - rest.len() + CALL_CLOSE.len();
        let name = value["name"].as_str().filter(|name| name_is_readable(name, self.options.tools.as_deref()));
        let args = value["arguments"].as_object();
        if let (Some(name), Some(args)) = (name, args) {
            if value.as_object().is_some_and(|obj| obj.len() == 2) {
                out.push(OutputChunk::ToolCall { tool_name: name.into(), arguments: Value::Object(args.clone()).to_string() });
                self.pending.drain(..consumed);
                self.calls += 1;
                self.mode = Mode::Content;
                return true;
            }
        }
        self.fail("invalid or undeclared Ergo tool call");
        false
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
                0 => self.fail("unexpected Ergo reasoning opener after content"),
                1 if self.mode == Mode::Content && self.options.tools.is_some() => self.mode = Mode::Call,
                1 if self.mode == Mode::Reasoning && self.options.tools.is_some() => self.fail("Ergo tool call before reasoning close"),
                _ => {
                    self.mode = Mode::Done;
                    self.stop = Some(if kind == 3 { GlmStop::Sequence(marker) } else { GlmStop::Marker(marker) });
                    self.pending.clear();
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
    fn stop(&self) -> Option<&GlmStop> { self.stop.as_ref() }
    fn tool_calls(&self) -> usize { self.calls }
    fn error(&self) -> Option<String> { self.error.clone() }
}
