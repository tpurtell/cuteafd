//! Ling-3.2-flash chat protocol from the checkpoint's standalone Jinja template.
//! The embedded tokenizer template has a different thinking default; the
//! official `chat_template.jinja` is authoritative. No loader/serve activation.
use anyhow::{Context, Result, ensure};
use serde_json::{json, Value};
use std::path::Path;

use super::glm5::{ChatTemplate, GlmPromptOptions, GlmToolChoice};
use super::glm5::prompt::{response_format_instruction, template_message};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LingTokenIds {
    pub eos: Vec<u32>,
    pub think_close: u32,
    pub tool_call: [u32; 2],
    pub turn_markers: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
struct Sampling {
    temperature: f32,
    top_p: f32,
    top_k: usize,
}

#[derive(Debug)]
pub struct LingEncoding {
    template: ChatTemplate,
    tokens: LingTokenIds,
    sampling: Sampling,
}

const TURN_MARKERS: &[(&str, bool)] = &[("<|startoftext|>", true), ("<role>", true),
    ("</role>", true), ("<tool_response>", false), ("</tool_response>", false)];

impl LingEncoding {
    pub fn from_snapshot(snapshot: &Path) -> Result<Self> {
        let read = |name: &str| -> Result<Value> {
            serde_json::from_slice(&std::fs::read(snapshot.join(name)).with_context(|| format!("read Ling {name}"))?)
                .with_context(|| format!("parse Ling {name}"))
        };
        let config = read("config.json")?;
        ensure!(config["model_type"] == "bailing_moe_v3_vl", "not a Ling-3 checkpoint");
        let tokenizer = read("tokenizer.json")?;
        let added = tokenizer["added_tokens"].as_array().context("Ling tokenizer added_tokens")?;
        let id = |name: &str, special: bool| -> Result<u32> {
            let mut found = added.iter().filter(|token| token["content"] == name);
            let token = found.next().with_context(|| format!("Ling tokenizer missing {name}"))?;
            ensure!(found.next().is_none() && token["special"] == special,
                "Ling tokenizer marker {name} must be unique with special={special}");
            let id = u32::try_from(token["id"].as_u64().context("Ling token ID")?)?;
            ensure!(added.iter().filter(|token| token["id"].as_u64() == Some(u64::from(id))).count() == 1,
                "Ling tokenizer marker {name} has an aliased ID");
            Ok(id)
        };
        // The XML/think delimiters must survive ordinary generated text decoding.
        for marker in ["<think>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"] {
            id(marker, false)?;
        }
        let generation = read("generation_config.json")?;
        let mut eos = generation["eos_token_id"].as_array().context("Ling generation EOS array")?
            .iter().map(|v| Ok(u32::try_from(v.as_u64().context("Ling EOS ID")?)?))
            .collect::<Result<Vec<_>>>()?;
        eos.sort_unstable();
        let mut expected = vec![id("<|endoftext|>", true)?, id("<|role_end|>", true)?];
        expected.sort_unstable();
        ensure!(eos == expected, "Ling generation EOS must name exactly endoftext and role_end");
        let tokens = LingTokenIds { eos, think_close: id("</think>", false)?,
            tool_call: [id("<tool_call>", false)?, id("</tool_call>", false)?],
            turn_markers: TURN_MARKERS.iter().map(|(token, special)| id(token, *special)).collect::<Result<_>>()? };
        let source = std::fs::read_to_string(snapshot.join("chat_template.jinja"))
            .context("read Ling standalone chat_template.jinja (required; embedded template defaults differ)")?;
        Self::new(source, tokens, &generation)
    }

    fn new(source: String, tokens: LingTokenIds, generation: &Value) -> Result<Self> {
        let temperature = generation["temperature"].as_f64().context("Ling generation temperature")? as f32;
        let top_p = generation["top_p"].as_f64().context("Ling generation top_p")? as f32;
        let top_k = usize::try_from(generation["top_k"].as_u64().context("Ling generation top_k")?)?;
        ensure!(generation["do_sample"] == true, "Ling generation_config must select sampling");
        cuteafd_core::TargetSamplingParams::new(temperature, top_p, Some(top_k), 0., 0)?;
        Ok(Self { template: ChatTemplate::new(source).context("compile Ling chat template")?, tokens,
            sampling: Sampling { temperature, top_p, top_k } })
    }

    pub fn tokens(&self) -> &LingTokenIds { &self.tokens }

    pub fn stop_token_ids(&self, tools_declared: bool) -> Vec<u32> {
        let mut ids = self.tokens.eos.clone();
        ids.extend(&self.tokens.turn_markers);
        if !tools_declared { ids.extend(self.tokens.tool_call); }
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Ling opts into its own checkpoint defaults; explicit request values
    /// (notably temperature=0 and top_k=0) still win. Other encodings are unchanged.
    pub(crate) fn sampling_defaults(&self, body: &mut Value) {
        let Some(object) = body.as_object_mut() else { return };
        for (name, value) in [("temperature", json!(self.sampling.temperature)),
            ("top_p", json!(self.sampling.top_p)), ("top_k", json!(self.sampling.top_k))] {
            if object.get(name).is_none_or(Value::is_null) {
                object.insert(name.to_owned(), value);
            }
        }
    }

    pub fn render(&self, body: &Value, options: &GlmPromptOptions) -> Result<String, String> {
        self.render_literals(body, options, &mut str::to_owned)
    }

    pub(crate) fn render_literals(&self, body: &Value, options: &GlmPromptOptions,
        literal: &mut impl FnMut(&str) -> String) -> Result<String, String> {
        let raw = body["messages"].as_array().ok_or("messages must be an array")?;
        if raw.is_empty() { return Err("messages must not be empty".into()); }
        let mut messages = raw.iter().enumerate().map(|(index, msg)| template_message(msg, index))
            .collect::<Result<Vec<_>, _>>()?;
        for message in &mut messages {
            if let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) {
                // The upstream template recognizes HF image parts, while the API
                // accepts OpenAI image_url. Only the validated media path can
                // reach rendering; the actual tower is a separate owner.
                for part in parts {
                    if part["type"] == "image_url" { *part = json!({"type":"image"}); }
                }
            }
        }
        let mut instructions = Vec::new();
        if let Some(instruction) = options.response_format.as_ref().and_then(response_format_instruction) {
            instructions.push(literal(&instruction));
        }
        if !options.tool_names.is_empty() {
            match &options.tool_choice {
                GlmToolChoice::Auto => {}
                GlmToolChoice::Required => instructions.push("You must call at least one provided function.".to_owned()),
                GlmToolChoice::Named(name) => instructions.push(format!("You must call the function {}.", literal(name))),
            }
        }
        if !instructions.is_empty() {
            // Preserve the first vendor system message and its explicit
            // thinking instruction, if any.
            let at = usize::from(messages[0]["role"] == "system");
            messages.insert(at, json!({"role":"system","content":instructions.join("\n")}));
        }
        let tools: Vec<_> = body["tools"].as_array().into_iter().flatten()
            .filter(|tool| tool["function"]["name"].as_str().is_some_and(|name|
                options.tool_names.iter().any(|selected| selected == name)))
            .cloned().map(|mut tool| { shield_json(&mut tool, literal); tool }).collect();
        let boolean = |name: &str, default: bool| -> Result<bool, String> {
            for value in [body.get(name), body.get("chat_template_kwargs").and_then(|v| v.get(name))] {
                match value {
                    None | Some(Value::Null) => {}
                    Some(Value::Bool(value)) => return Ok(*value),
                    Some(_) => return Err(format!("{name} must be boolean")),
                }
            }
            Ok(default)
        };
        let context = json!({"messages": messages, "tools": tools, "add_generation_prompt": true,
            "enable_thinking": options.thinking, "preserve_thinking": boolean("preserve_thinking", true)?,
            "add_vision_id": boolean("add_vision_id", false)?});
        self.template.render(&context).map_err(|error| format!("Ling chat template: {error:#}"))
    }
}

fn shield_json(value: &mut Value, literal: &mut impl FnMut(&str) -> String) {
    match value {
        Value::String(text) => *text = literal(text),
        Value::Array(values) => values.iter_mut().for_each(|v| shield_json(v, literal)),
        Value::Object(entries) => for (key, mut value) in std::mem::take(entries) {
            shield_json(&mut value, literal);
            entries.insert(literal(&key), value);
        },
        _ => {}
    }
}

#[cfg(test)]
pub(crate) mod tests;
