//! Amazon Ergo's checkpoint-native chat template and control-token protocol.
//! The official MXFP4 and MC views share the BF16 tokenizer/template.
mod parser;
pub use parser::{ErgoOutputParser, ErgoParserOptions};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;
use super::glm5::template::ChatTemplate;

pub const TURN: &str = "<ctrl0>";
pub const THINK: &str = "<ctrl1>";
pub const THINK_CLOSE: &str = "<ctrl2>";
pub const CALL: &str = "<ctrl3>";
pub const CALL_CLOSE: &str = "<ctrl4>";
pub const END: &str = "<ctrl100>";
pub const EOS: &str = "<eos>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErgoTokenIds {
    pub eos: Vec<u32>,
    pub turn: u32,
    pub think: u32,
    pub think_close: u32,
    pub call: [u32; 2],
}

#[derive(Debug)]
pub struct ErgoEncoding {
    template: ChatTemplate,
    tokens: ErgoTokenIds,
}

impl ErgoEncoding {
    pub fn new(source: impl Into<String>, tokens: ErgoTokenIds) -> Result<Self> {
        ensure!(!tokens.eos.is_empty(), "Ergo EOS required");
        Ok(Self { template: ChatTemplate::new(source).context("compile Ergo chat template")?, tokens })
    }

    pub fn from_snapshot(snapshot: &Path) -> Result<Self> {
        let read = |name: &str| -> Result<Value> {
            serde_json::from_slice(&std::fs::read(snapshot.join(name))?)
                .with_context(|| format!("parse Ergo {name}"))
        };
        let tokenizer = read("tokenizer.json")?;
        let added = tokenizer["added_tokens"].as_array().context("Ergo tokenizer added_tokens")?;
        let id = |marker: &str| -> Result<u32> {
            let mut tokens = added.iter().filter(|token| token["content"] == marker);
            let token = tokens.next().with_context(|| format!("Ergo tokenizer missing {marker}"))?;
            ensure!(tokens.next().is_none() && token["special"] == true, "Ergo marker {marker} must be a unique special token");
            Ok(u32::try_from(token["id"].as_u64().context("Ergo token ID")?)?)
        };
        let generation = read("generation_config.json")?;
        let eos = match &generation["eos_token_id"] {
            Value::Array(ids) => ids.iter().map(|v| Ok(u32::try_from(v.as_u64().context("Ergo EOS id")?)?))
                .collect::<Result<Vec<_>>>()?,
            v => vec![u32::try_from(v.as_u64().context("Ergo EOS id")?)?],
        };
        ensure!(eos.contains(&id(END)?) && eos.contains(&id(EOS)?), "Ergo generation EOS must include both native turn ends");
        let tokens = ErgoTokenIds { eos, turn: id(TURN)?, think: id(THINK)?, think_close: id(THINK_CLOSE)?,
            call: [id(CALL)?, id(CALL_CLOSE)?] };
        Self::new(std::fs::read_to_string(snapshot.join("chat_template.jinja"))?, tokens)
    }

    pub fn tokens(&self) -> &ErgoTokenIds { &self.tokens }

    pub fn stop_token_ids(&self, tools_declared: bool) -> Vec<u32> {
        let mut ids = self.tokens.eos.clone();
        ids.push(self.tokens.turn);
        if !tools_declared { ids.extend(self.tokens.call); }
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    pub fn render(&self, body: &Value, thinking: bool, tool_names: &[String]) -> Result<String, String> {
        self.render_literals(body, thinking, tool_names, &mut str::to_owned)
    }

    /// Keep caller literals distinct from the template's structural control tokens.
    pub(crate) fn render_literals(&self, body: &Value, thinking: bool, tool_names: &[String],
        literal: &mut impl FnMut(&str) -> String) -> Result<String, String> {
        let mut messages = body["messages"].as_array().ok_or("messages must be an array")?.clone();
        if messages.is_empty() { return Err("messages must not be empty".into()); }
        for message in &mut messages {
            let object = message.as_object_mut().ok_or("Ergo message must be an object")?;
            for field in ["content", "reasoning_content"] {
                if let Some(value) = object.get_mut(field) {
                    match value {
                        Value::String(text) => *text = literal(text),
                        Value::Array(parts) => for part in parts {
                            if let Value::String(text) = part { *text = literal(text); }
                            else if part["type"] == "text" {
                                if let Some(Value::String(text)) = part.get_mut("text") { *text = literal(text); }
                            }
                        },
                        _ => {}
                    }
                }
            }
            if let Some(calls) = object.get_mut("tool_calls").filter(|v| !v.is_null()) {
                for call in calls.as_array_mut().ok_or("tool_calls must be an array")? {
                    let function = call.get_mut("function").and_then(Value::as_object_mut).ok_or("tool call function must be an object")?;
                    // Leave call ids untouched: the template reorders results by id.
                    if let Some(Value::String(name)) = function.get_mut("name") { *name = literal(name); }
                    if let Some(args) = function.get_mut("arguments") {
                        // The template keeps JSON strings verbatim.
                        if let Value::String(text) = args {
                            if !text.is_empty() {
                                let parsed: Value = serde_json::from_str(text).map_err(|e| format!("Ergo tool arguments: {e}"))?;
                                if !parsed.is_object() { return Err("Ergo tool arguments must be a JSON object".into()); }
                                *text = literal(text);
                            }
                        } else if args.is_object() { shield_json(args, literal); }
                        else if !args.is_null() { return Err("Ergo tool arguments must be a JSON object".into()); }
                    }
                }
            }
        }
        let mut tools: Vec<_> = body["tools"].as_array().into_iter().flatten().filter(|tool| {
            tool["function"]["name"].as_str().is_some_and(|name| tool_names.iter().any(|n| n == name))
        }).cloned().collect();
        for tool in &mut tools { shield_json(tool, literal); }
        self.template.render(&json!({"messages": messages, "tools": tools,
            "enable_thinking": thinking, "add_generation_prompt": true}))
            .map_err(|error| format!("Ergo chat template: {error:#}"))
    }
}

fn shield_json(value: &mut Value, literal: &mut impl FnMut(&str) -> String) {
    match value {
        Value::String(text) => *text = literal(text),
        Value::Array(items) => for item in items { shield_json(item, literal); },
        Value::Object(entries) => for (key, mut value) in std::mem::take(entries) {
            shield_json(&mut value, literal);
            entries.insert(literal(&key), value);
        },
        _ => {}
    }
}

#[cfg(test)]
pub(crate) mod fixtures {
    // Exact template shared by the pinned official BF16 and MXFP4 snapshots.
    pub fn encoding() -> super::ErgoEncoding {
        super::ErgoEncoding::new(include_str!("ergo/fixtures/ergo.jinja"), super::ErgoTokenIds {
            eos: vec![1,248], turn: 7, think: 8, think_close: 9, call: [10,11],
        }).unwrap()
    }
}

#[cfg(test)]
mod tests;
