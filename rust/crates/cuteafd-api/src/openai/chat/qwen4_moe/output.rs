//! Original token IDs delimit reasoning and tools. An ordinary BPE sequence
//! spelling a delimiter is model text, even if decoded fragments look identical.
use super::Qwen4MoeEncoding;
use crate::openai::chat::glm5::{GlmStop, processor::TextParser};
use anyhow::{Context, Result, bail};
use deepseek_recipe::stream::OutputChunk;
use regex::Regex;
use serde_json::value::RawValue;
use indexmap::IndexMap;
use std::sync::LazyLock;

const THINK_CLOSE: u32 = 248069;
pub(crate) const TOOL_OPEN: u32 = 248058;
pub(crate) const TOOL_CLOSE: u32 = 248059;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Reasoning,
    Content,
    Call,
    AfterCall,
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

fn parameter_value(text: &str) -> Result<Box<RawValue>> {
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

fn parse_call(body: &str) -> Result<OutputChunk> {
    let captures = CALL
        .captures(body)
        .context("invalid tool-call function/parameter markup")?;
    let mut args = IndexMap::new();
    for parameter in PARAM.captures_iter(&captures[2]) {
        args.insert(parameter[1].to_owned(), parameter_value(&parameter[2])?);
    }
    Ok(OutputChunk::ToolCall {
        tool_name: captures[1].to_owned(),
        arguments: serde_json::to_string(&args)?,
    })
}

pub struct OutputParser {
    phase: Phase,
    decoder: cuteafd_loader::StreamingTokenDecoder,
    call: String,
    calls: usize,
    permitted_calls: Option<Vec<String>>,
    parallel: bool,
    stops: Vec<String>,
    visible: String,
    stopped: Option<GlmStop>,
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
            calls: 0,
            permitted_calls: None,
            parallel: true,
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            visible: String::new(),
            stopped: None,
            error: None,
        }
    }

    pub fn with_tools(mut self, names: Vec<String>, parallel: bool) -> Self {
        self.permitted_calls = Some(names);
        self.parallel = parallel;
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

    fn part(&mut self, text: &str, flush: bool, output: &mut Vec<OutputChunk>) {
        match self.phase {
            Phase::Content => self.content(text, flush, output),
            Phase::Reasoning if !text.is_empty() => output.push(OutputChunk::Reasoning {
                content: text.to_owned(),
            }),
            Phase::Call => self.call.push_str(text),
            _ => {}
        }
    }

    fn flush(&mut self, output: &mut Vec<OutputChunk>) -> Result<()> {
        let tail = self.decoder.finish()?.unwrap_or_default();
        self.part(&tail, true, output);
        Ok(())
    }

    fn end(&mut self, output: &mut Vec<OutputChunk>) -> Result<()> {
        self.flush(output)?;
        match self.phase {
            Phase::Reasoning => bail!("incomplete assistant block: missing </think> control ID"),
            Phase::Call => bail!("incomplete assistant block: missing </tool_call> control ID"),
            _ => Ok(()),
        }
    }

    fn consume(&mut self, id: u32) -> Result<Vec<OutputChunk>> {
        let mut out = Vec::new();
        if self.stopped.is_some() {
            return Ok(out);
        }
        match (self.phase, id) {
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
            (Phase::Content | Phase::AfterCall, TOOL_OPEN) => {
                self.flush(&mut out)?;
                self.phase = Phase::Call;
            }
            (Phase::Call, TOOL_CLOSE) => {
                self.flush(&mut out)?;
                let call = parse_call(&self.call)?;
                if let OutputChunk::ToolCall { tool_name, .. } = &call {
                    if self
                        .permitted_calls
                        .as_ref()
                        .is_some_and(|names| !names.contains(tool_name))
                    {
                        bail!("undeclared Qwen4 tool: {tool_name}");
                    }
                    if !self.parallel && self.calls > 0 {
                        bail!("parallel_tool_calls=false");
                    }
                }
                out.push(call);
                self.call.clear();
                self.calls += 1;
                self.phase = Phase::AfterCall;
            }
            // The official parser searches only for another real opening ID after a call.
            (Phase::AfterCall, _) => {}
            _ => {
                if let Some(piece) = self.decoder.step(id)? {
                    self.part(&piece, false, &mut out);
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
        // reasoning, and discard an incomplete call that has no valid JSON wire form.
        let mut output = Vec::new();
        if let Err(error) = self.flush(&mut output) {
            self.error = Some(error.to_string());
        }
        output
    }

    fn finish(&mut self) -> Vec<OutputChunk> {
        let mut out = Vec::new();
        if self.stopped.is_none() {
            if let Err(error) = self.end(&mut out) {
                self.error = Some(error.to_string());
            }
        }
        out
    }
    fn stop(&self) -> Option<&GlmStop> {
        self.stopped.as_ref()
    }
    fn tool_calls(&self) -> usize {
        self.calls
    }
    fn error(&self) -> Option<String> {
        self.error.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn python_json_arguments() {
        assert_eq!(
            parameter_value("NaN in prose").unwrap().get(),
            r#""NaN in prose""#
        );
        assert_eq!(parameter_value(r#"["NaN"]"#).unwrap().get(), r#"["NaN"]"#);
        assert!(parameter_value(r#"{"n":-Infinity}"#).is_err());
        assert!(parameter_value("1e999").is_err());
        let ordered = r#"{"b":1,"a":2,"b":3}"#;
        assert_eq!(parameter_value(ordered).unwrap().get(), r#"{"b":3,"a":2}"#);
        let nested = format!("{}1{}", "[".repeat(130), "]".repeat(130));
        assert!(parameter_value(&nested).unwrap_err().to_string().contains("nesting"));
        let input = r#"{"n":0,"n":[18446744073709551615123]}"#;
        assert_eq!(
            parameter_value(input).unwrap().get(),
            r#"{"n":[18446744073709551615123]}"#
        );
    }
}
