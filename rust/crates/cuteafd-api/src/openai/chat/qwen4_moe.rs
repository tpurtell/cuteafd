//! The official Qwen4 MoE text chat protocol has per-segment BPE boundaries.
//! Only protocol segments recognize checkpoint control symbols.
use anyhow::{Context, Result, bail, ensure};
use cuteafd_loader::LoadedTokenizer;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;

pub(crate) mod output;
pub(crate) mod grammar;
mod tools;
use super::glm5::template::python_json;
use tools::{calls, ordered_messages, tool_definitions};

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Off,
    Low,
    High,
    Xhigh,
}

impl Effort {
    fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    pub reasoning_effort: Option<Effort>,
    pub enable_thinking: Option<bool>,
    pub preserve_thinking: Option<bool>,
    pub add_generation_prompt: Option<bool>,
    pub tools: Option<Vec<Value>>,
}

impl Options {
    fn effort(&self) -> Result<Effort> {
        match (self.enable_thinking, self.reasoning_effort) {
            (Some(false), None | Some(Effort::Off)) => Ok(Effort::Off),
            (Some(false), Some(_)) | (Some(true), Some(Effort::Off)) => {
                bail!("conflicting Qwen4 thinking controls")
            }
            (_, effort) => Ok(effort.unwrap_or(Effort::High)),
        }
    }
}

#[derive(Debug, PartialEq)]
enum Segment {
    Data(String),
    Protocol(String),
}

fn protocol(text: &str) -> Segment {
    Segment::Protocol(text.to_owned())
}
fn data(text: &str) -> Segment {
    Segment::Data(text.to_owned())
}

fn as_text(value: &Value) -> String {
    value.as_str().map(str::to_owned).unwrap_or_else(|| python_json(value, false))
}

const IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

fn content(value: &Value) -> Result<Vec<Segment>> {
    match value {
        Value::Null => Ok(Vec::new()),
        Value::Array(parts) => parts
            .iter()
            .map(|part| {
                if let Some(s) = part.as_str() {
                    return Ok(data(s));
                }
                match part["type"].as_str() {
                    Some("text") => Ok(data(
                        part.get("text")
                            .map(Value::as_str)
                            .unwrap_or(Some(""))
                            .context("text part requires a string")?,
                    )),
                    // Matches official `encoding_qwen4.py::_render_content` (lines 702-705).
                    Some("image" | "image_url") => Ok(protocol(IMAGE_PLACEHOLDER)),
                    other => bail!(
                        "Qwen4 MoE supports text and image content parts; unsupported type {other:?}"
                    ),
                }
            })
            .collect(),
        value => Ok(vec![data(&as_text(value))]),
    }
}

fn reasoning(value: &Value) -> Result<String> {
    match value {
        Value::Null => Ok(String::new()),
        Value::Array(parts) => {
            let mut text = String::new();
            for part in parts {
                if part.is_object() && (part["type"].is_null() || part["type"] == "text") {
                    if let Some(s) = part.get("text") {
                        text.push_str(s.as_str().context("reasoning text must be a string")?);
                    }
                } else {
                    text.push_str(&as_text(part));
                }
            }
            Ok(text)
        }
        value => Ok(as_text(value)),
    }
}

// Python str.strip also treats the four C0 information separators as whitespace.
fn whitespace(ch: char) -> bool {
    ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch)
}

fn render(messages: &[Value], options: &Options) -> Result<Vec<Segment>> {
    let effort = options.effort()?;
    let system = format!("Reasoning effort is set to {}.", effort.name());
    let mut result = vec![protocol("<|im_start|>system\n"), data(&system)];
    if let Some(tools) = options.tools.as_deref().filter(|t| !t.is_empty()) {
        result.push(protocol("\n\n"));
        tool_definitions(tools, &mut result)?;
    }
    result.push(protocol("<|im_end|>\n"));
    let messages = ordered_messages(messages)?;
    let last_user = messages.iter().rposition(|m| m["role"] == "user");
    for (i, message) in messages.into_iter().enumerate() {
        let role = message["role"].as_str().context("missing Qwen4 message role")?;
        let role = if role == "developer" { "system" } else { role };
        ensure!(matches!(role, "user" | "system" | "assistant" | "tool"), "unsupported Qwen4 role {role:?}");
        result.push(protocol(&format!("<|im_start|>{role}\n")));
        let mut parts = content(&message["content"])?;
        if role == "assistant" {
            result.push(protocol("<think>"));
            if options.preserve_thinking != Some(false) || !last_user.is_some_and(|u| i < u) {
                let reasoning = reasoning(message.get("reasoning_content").unwrap_or(&message["reasoning"]))?;
                result.push(data(reasoning.trim_matches(whitespace)));
            }
            result.push(protocol("</think>"));
            // Matches `encoding_qwen4.py` (lines 410-425): trim outer data-text
            // boundaries and stop at the first non-empty media/protocol segment.
            for seg in &mut parts {
                match seg {
                    Segment::Protocol(s) if !s.is_empty() => break,
                    Segment::Protocol(_) => {}
                    Segment::Data(s) if s.is_empty() => {}
                    Segment::Data(s) => {
                        *s = s.trim_start_matches(whitespace).to_owned();
                        if !s.is_empty() {
                            break;
                        }
                    }
                }
            }
            for seg in parts.iter_mut().rev() {
                match seg {
                    Segment::Protocol(s) if !s.is_empty() => break,
                    Segment::Protocol(_) => {}
                    Segment::Data(s) if s.is_empty() => {}
                    Segment::Data(s) => {
                        s.truncate(s.trim_end_matches(whitespace).len());
                        if !s.is_empty() {
                            break;
                        }
                    }
                }
            }
        }
        result.extend(parts);
        match role {
            "assistant" => {
                calls(&message["tool_calls"], &mut result)?;
                result.extend([protocol("<|im_end|>"), protocol("\n")]);
            }
            "tool" => result.push(protocol("\n<|im_end|>\n")),
            _ => result.push(protocol("<|im_end|>\n")),
        }
    }
    if options.add_generation_prompt != Some(false) {
        result.extend([protocol("<|im_start|>assistant\n"), protocol("<think>")]);
        if effort == Effort::Off {
            result.push(protocol("</think>"));
        }
    }
    Ok(result)
}

/// Text-only encoder for `qwen4_moe`. Serving admission is separate.
pub struct Qwen4MoeEncoding {
    tokenizer: std::sync::Arc<LoadedTokenizer>,
    stop_token_ids: Vec<u32>,
}

impl Qwen4MoeEncoding {
    pub fn from_snapshot(snapshot: &Path) -> Result<Self> {
        let source = std::fs::read(snapshot.join("encoding_qwen4.py"))?;
        ensure!(
            format!("{:x}", Sha256::digest(source))
                == "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
            "unrecognized Qwen4 chat encoding source"
        );
        let model: Value = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
        ensure!(
            model["model_type"] == "qwen4_moe" && snapshot.join("tokenization_qwen4.py").is_file(),
            "expected native Qwen4 MoE tokenizer"
        );
        let tokenizer = LoadedTokenizer::from_tiktoken_snapshot(snapshot)?;
        let stop_token_ids = tokenizer.added_token_ids(&["<|im_end|>", "<|endoftext|>"]);
        let generation: Value = serde_json::from_slice(&std::fs::read(snapshot.join("generation_config.json"))?)?;
        ensure!(
            stop_token_ids == [248046, 248044] && generation["eos_token_id"] == json!(stop_token_ids),
            "Qwen4 generation EOS IDs differ from checkpoint tokenizer"
        );
        let delimiters = tokenizer.added_token_ids(&["</think>", "<tool_call>", "</tool_call>"]);
        ensure!(delimiters == [248069, 248058, 248059], "unexpected Qwen4 output control IDs");
        Ok(Self { tokenizer: std::sync::Arc::new(tokenizer), stop_token_ids })
    }

    pub fn stop_token_ids(&self) -> &[u32] {
        &self.stop_token_ids
    }

    pub fn encode(&self, messages: &[Value], options: &Options) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        for segment in render(messages, options)? {
            match segment {
                Segment::Data(s) if s.is_empty() => {}
                Segment::Data(s) => ids.extend(self.tokenizer.encode_ordinary(&s)?),
                Segment::Protocol(s) => ids.extend(self.tokenizer.encode_ids(&s)?),
            }
        }
        Ok(ids)
    }
}

impl std::fmt::Debug for Qwen4MoeEncoding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4MoeEncoding").field("stop_token_ids", &self.stop_token_ids).finish_non_exhaustive()
    }
}

impl Options {
    pub(crate) fn from_chat(body: &Value) -> Result<Self> {
        let kwargs = &body["chat_template_kwargs"];
        ensure!(kwargs.is_null() || kwargs.is_object(), "chat_template_kwargs must be an object");
        if let Some(kwargs) = kwargs.as_object() {
            ensure!(kwargs.keys().all(|k| matches!(k.as_str(), "enable_thinking" | "preserve_thinking" | "reasoning_effort" | "add_generation_prompt")),
                "unsupported Qwen4 chat_template_kwargs option");
            ensure!(kwargs.get("add_generation_prompt").is_none_or(|v| v.as_bool() == Some(true)), "Qwen4 completion requires the assistant generation prefix");
        }
        let mut fields = serde_json::Map::new();
        for key in ["reasoning_effort", "enable_thinking", "preserve_thinking"] {
            let top = body.get(key).filter(|v| !v.is_null());
            let nested = kwargs.get(key).filter(|v| !v.is_null());
            ensure!(top.is_none() || nested.is_none() || top == nested, "conflicting {key} settings");
            if let Some(value) = top.or(nested) { fields.insert(key.into(), value.clone()); }
        }
        if let Some(thinking) = body.get("thinking").filter(|v| !v.is_null()) {
            ensure!(thinking.as_object().is_none_or(|v| v.keys().all(|key| key == "type")),
                "unsupported Qwen4 thinking controls");
            let kind = thinking.as_str().or_else(|| thinking["type"].as_str());
            let enabled = match kind {
                Some("enabled" | "adaptive") => true,
                Some("disabled") => false,
                _ => bail!("invalid Qwen4 thinking setting"),
            };
            ensure!(fields.get("enable_thinking").is_none_or(|s| s == &json!(enabled)), "conflicting thinking switches");
            fields.insert("enable_thinking".into(), json!(enabled));
        }
        let options: Self = serde_json::from_value(Value::Object(fields))?;
        options.effort()?;
        Ok(options)
    }

    pub(crate) fn thinking(&self) -> Result<bool> { Ok(self.effort()? != Effort::Off) }
}

impl Qwen4MoeEncoding {
    /// Preserve every BPE boundary in the native request's (text, literal ranges)
    /// representation. Empty ranges split consecutive protocol segments.
    pub(crate) fn render_chat(&self, messages: &[Value], options: &Options) -> Result<(String, cuteafd_loader::LiteralSpans)> {
        let mut text = String::new();
        let mut spans = Vec::new();
        for part in render(messages, options)? {
            match part {
                Segment::Data(value) => {
                    let start = text.len();
                    text.push_str(&value);
                    spans.push(start..text.len());
                }
                Segment::Protocol(value) => {
                    text.push_str(&value);
                    spans.push(text.len()..text.len());
                }
            }
        }
        Ok((text, spans))
    }
}

#[cfg(test)]
pub(crate) mod fixtures {
    use super::*;
    use std::sync::Arc;

    /// Byte-tokenizer Qwen4 MoE fixture matching the contract tests.
    pub fn encoding() -> Qwen4MoeEncoding {
        let temp = tempfile::tempdir().unwrap();
        cuteafd_loader::plan::testing::write_kimi_tokenizer(temp.path());
        let tokenizer = Arc::new(LoadedTokenizer::from_tiktoken_snapshot(temp.path()).unwrap());
        Qwen4MoeEncoding {
            tokenizer,
            stop_token_ids: vec![248046, 248044],
        }
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod api_tests;

#[cfg(test)]
mod contract_tests;
