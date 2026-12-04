//! The official Qwen4 MoE text chat protocol has per-segment BPE boundaries.
//! Only protocol segments recognize checkpoint control symbols.
use anyhow::{Context, Result, bail, ensure};
use cuteafd_loader::LoadedTokenizer;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;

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

fn content(value: &Value) -> Result<Vec<String>> {
    match value {
        Value::Null => Ok(Vec::new()),
        Value::Array(parts) => parts
            .iter()
            .map(|part| {
                if let Some(s) = part.as_str() {
                    return Ok(s.to_owned());
                }
                ensure!(part["type"] == "text", "Qwen4 text reference requires a text content part");
                Ok(part
                    .get("text")
                    .map(Value::as_str)
                    .unwrap_or(Some(""))
                    .context("text part requires a string")?
                    .to_owned())
            })
            .collect(),
        value => Ok(vec![as_text(value)]),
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
            for s in &mut parts {
                *s = s.trim_start_matches(whitespace).to_owned();
                if !s.is_empty() {
                    break;
                }
            }
            for s in parts.iter_mut().rev() {
                s.truncate(s.trim_end_matches(whitespace).len());
                if !s.is_empty() {
                    break;
                }
            }
        }
        result.extend(parts.into_iter().map(Segment::Data));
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
    tokenizer: LoadedTokenizer,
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
        Ok(Self { tokenizer, stop_token_ids })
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

#[cfg(test)]
mod tests;
