//! LiquidAI LFM3 chat template rendering (`bos_token`, `preserve_thinking`)
//! and incremental ChatML / `<think>` / XML tool-call parsing.
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::path::Path;

pub use super::qwen4::parser::{self, QwenOutputParser as Lfm3OutputParser, QwenParserOptions as Lfm3ParserOptions};
pub use super::qwen4::prompt::{resolve_thinking, template_context, QwenPromptOptions as Lfm3PromptOptions, QwenToolChoice as Lfm3ToolChoice};
pub use super::qwen4::ChatTemplate;

/// LFM3's template writes Qwen's tags, with nothing before a call and an empty line between two.
pub const CALL_FORM: super::qwen4::CallForm =
    super::qwen4::CallForm { style: "qwen_lines", line: "\n", after_reasoning: "", separator: "\n\n" };

/// Special-token ids an LFM3 checkpoint's API contract depends on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lfm3TokenIds {
    /// `generation_config.eos_token_id` (`<|im_end|>`).
    pub eos: Vec<u32>,
    /// `</think>`: the constrained-decoding reasoning terminator.
    pub think_close: u32,
    /// `<tool_call>`, `</tool_call>`: end the turn when no tools are declared.
    pub tool_call: [u32; 2],
    /// Further turn markers: `<|im_start|>`, `<tool_response>`, `</tool_response>`.
    pub turn_markers: Vec<u32>,
}

impl Lfm3TokenIds {
    /// Default LFM3 NVFP4 special-token ids.
    pub fn lfm3() -> Self {
        Self {
            eos: vec![124_900],
            think_close: 124_902,
            tool_call: [125_019, 125_020],
            turn_markers: vec![124_899, 125_021, 125_022],
        }
    }
}

/// An LFM3 checkpoint's prompt template, BOS token, and stop contract.
#[derive(Debug)]
pub struct Lfm3Encoding {
    template: ChatTemplate,
    tokens: Lfm3TokenIds,
    bos_token: Option<String>,
}

impl Lfm3Encoding {
    pub fn new(template_source: impl Into<String>, tokens: Lfm3TokenIds, bos_token: Option<String>) -> Result<Self> {
        anyhow::ensure!(!tokens.eos.is_empty(), "LFM3 EOS token list must not be empty");
        let template = ChatTemplate::new(template_source).context("compile LFM3 chat template")?;
        Ok(Self { template, tokens, bos_token })
    }

    /// Load `chat_template.jinja` (or `tokenizer_config.json`'s `chat_template`),
    /// `generation_config.json`'s EOS/BOS ids and the special tokens from `tokenizer.json`.
    pub fn from_snapshot(snapshot: &Path) -> Result<Self> {
        let tokenizer_config = read_json(&snapshot.join("tokenizer_config.json")).ok();
        let template = match std::fs::read_to_string(snapshot.join("chat_template.jinja")) {
            Ok(source) => source,
            Err(_) => match tokenizer_config.as_ref().and_then(|c| c["chat_template"].as_str()) {
                Some(source) => source.to_owned(),
                None => bail!("{} has no chat template", snapshot.display()),
            },
        };
        let tokenizer = read_json(&snapshot.join("tokenizer.json"))?;
        let added = tokenizer["added_tokens"].as_array().context("tokenizer.json added_tokens")?;
        let id = |content: &str| -> Result<u32> {
            added
                .iter()
                .find(|token| token["content"] == content)
                .and_then(|token| token["id"].as_u64())
                .map(|id| id as u32)
                .with_context(|| format!("tokenizer.json has no {content} token"))
        };
        let generation = read_json(&snapshot.join("generation_config.json"))
            .or_else(|_| read_json(&snapshot.join("config.json")))?;
        let eos = match &generation["eos_token_id"] {
            Value::Number(id) => vec![id.as_u64().context("eos_token_id")? as u32],
            Value::Array(ids) => ids
                .iter()
                .map(|id| id.as_u64().map(|id| id as u32))
                .collect::<Option<Vec<_>>>()
                .context("eos_token_id must be integers")?,
            _ => match tokenizer_config.as_ref().and_then(|c| token_content(&c["eos_token"])) {
                Some(eos) => std::iter::once(eos)
                    .chain(["<|endoftext|>"])
                    .filter_map(|content| id(content).ok())
                    .collect(),
                None => bail!("{} has no eos_token_id", snapshot.display()),
            },
        };
        let bos_token = generation["bos_token_id"]
            .as_u64()
            .and_then(|bos| {
                added
                    .iter()
                    .find(|token| token["id"].as_u64() == Some(bos))
                    .and_then(|token| token["content"].as_str())
                    .map(str::to_owned)
            })
            .or_else(|| {
                tokenizer_config
                    .as_ref()
                    .and_then(|c| token_content(&c["bos_token"]).map(str::to_owned))
            });
        let tokens = Lfm3TokenIds {
            eos,
            think_close: id(parser::THINK_CLOSE)?,
            tool_call: [id(parser::TOOL_CALL)?, id(parser::TOOL_CALL_END)?],
            turn_markers: ["<|im_start|>", "<tool_response>", "</tool_response>"]
                .into_iter()
                .filter_map(|marker| id(marker).ok())
                .collect(),
        };
        Self::new(template, tokens, bos_token)
    }

    pub fn tokens(&self) -> &Lfm3TokenIds {
        &self.tokens
    }

    /// Render the prompt for an OpenAI chat request body.
    pub fn render(&self, body: &Value, options: &Lfm3PromptOptions) -> Result<String, String> {
        let mut context = template_context(body, options)?;
        if let Some(token) = &self.bos_token {
            context["bos_token"] = Value::String(token.clone());
        }
        let preserve = body
            .get("preserve_thinking")
            .filter(|v| !v.is_null())
            .or_else(|| body.pointer("/chat_template_kwargs/preserve_thinking").filter(|v| !v.is_null()));
        if let Some(preserve) = preserve {
            context["preserve_thinking"] = Value::Bool(
                preserve
                    .as_bool()
                    .ok_or("chat_template_kwargs.preserve_thinking must be a boolean")?,
            );
        }
        self.template
            .render(&context)
            .map_err(|error| format!("chat template: {error:#}"))
    }

    /// Token ids that end generation: EOS, turn markers, and tool-call markers when no tools are declared.
    pub fn stop_token_ids(&self, tools_declared: bool) -> Vec<u32> {
        let mut ids = self.tokens.eos.clone();
        ids.extend(&self.tokens.turn_markers);
        if !tools_declared {
            ids.extend(self.tokens.tool_call);
        }
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

fn token_content(value: &Value) -> Option<&str> {
    value
        .as_str()
        .or_else(|| value.get("content").and_then(Value::as_str))
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))
}

#[cfg(test)]
mod tests;
