//! A forced tool call must be written the way the checkpoint's own template
//! writes it: the next request renders the whole conversation again, and the
//! prefix cache ends at the first token that differs. Every checkpoint of the
//! example configs is checked, so a new family joins with its first config.
use super::*;
use anyhow::Context;
use axum::{body::Body, http::Request};
use cuteafd_api::openai::{self, chat::*, ModelEncoding, ModelProfile, NativeLimits, V41Turns};
use cuteafd_loader_io::LoadedTokenizer;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use tower::ServiceExt;

/// The variant's name; a new variant does not compile until it is listed here,
/// and the test below fails until a checkpoint covers it.
macro_rules! encodings {
    ($($variant:ident),*) => {
        const ENCODINGS: &[&str] = &[$(stringify!($variant)),*];
        fn variant(encoding: &ModelEncoding) -> &'static str {
            match encoding { $(ModelEncoding::$variant { .. } => stringify!($variant)),* }
        }
    };
}
encodings!(DeepseekV4, DeepseekV41, Glm, Qwen, Lfm3, Qwen4Moe, Kimi, Step5, Muse, Mistral, MiniMax,
    Inkling, Hy4Flash, Ernie55Flash, Ling3, Ergo);

/// Installed checkpoints whose example config is missing or names one that is not installed.
const FURTHER: &[&str] = &["zai-org/GLM-5.4-BF16", "inclusionAI/Ling-3.2-flash"];

fn encoding(model_type: &str, root: &Path) -> Result<ModelEncoding> {
    Ok(match model_type {
        "deepseek_v4" => ModelEncoding::DeepseekV4,
        "deepseek_v41" => ModelEncoding::DeepseekV41,
        "glm_moe_dsa" | "glm5_next" | "glm_loop" => ModelEncoding::Glm(Arc::new(glm5::GlmEncoding::from_snapshot(root)?)),
        "qwen3_5" | "qwen4_exp" | "mimo_v2" => ModelEncoding::Qwen(Arc::new(qwen4::QwenEncoding::from_snapshot(root)?)),
        "qwen4_moe" => ModelEncoding::Qwen4Moe(Arc::new(qwen4_moe::Qwen4MoeEncoding::from_snapshot(root)?)),
        "lfm3" => ModelEncoding::Lfm3(Arc::new(lfm3::Lfm3Encoding::from_snapshot(root)?)),
        "kimi_k3" | "kimi_k31" => ModelEncoding::Kimi(Arc::new(kimi::KimiEncoding::from_snapshot(root)?)),
        "step5_vl" => ModelEncoding::Step5(Arc::new(step5::Step5Encoding::from_snapshot(root)?)),
        "muse_spark" | "muse_glimmer" => ModelEncoding::Muse(Arc::new(muse::MuseEncoding::from_snapshot(root)?)),
        "mistral_large4" | "nemochonk" => ModelEncoding::Mistral(Arc::new(mistral::MistralEncoding::from_snapshot(root)?)),
        "minimax_m3_vl" => ModelEncoding::MiniMax(Arc::new(minimax::MiniMaxEncoding::from_snapshot(root)?)),
        "inkling2" | "inkling2_loop" => ModelEncoding::Inkling(Arc::new(inkling2::InklingEncoding::from_snapshot(root)?)),
        "hy_v4_vl" | "hy_v4_flash" => ModelEncoding::Hy4Flash(Arc::new(hy4_flash::Hy4Encoding::from_snapshot(root)?)),
        "ernie5_5_moe" => ModelEncoding::Ernie55Flash(Arc::new(ernie55_flash::ErnieEncoding::from_snapshot(root)?)),
        "bailing_moe_v3_vl" => ModelEncoding::Ling3(Arc::new(ling3::LingEncoding::from_snapshot(root)?)),
        "ergo" => ModelEncoding::Ergo(Arc::new(ergo::ErgoEncoding::from_snapshot(root)?)),
        other => anyhow::bail!("model type {other}: name its encoding here"),
    })
}

/// Each example config's checkpoint: repository and pinned revision.
fn checkpoints() -> Result<BTreeMap<String, Option<String>>> {
    let configs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/configs");
    let mut found: BTreeMap<String, Option<String>> = FURTHER.iter().map(|name| (name.to_string(), None)).collect();
    for entry in std::fs::read_dir(&configs)? {
        let path = entry?.path();
        if path.extension().is_none_or(|e| e != "config") { continue; }
        let text = std::fs::read_to_string(&path)?;
        let key = |key: &str| text.lines().find_map(|line| line.strip_prefix(key)).map(|v| v.trim().to_owned());
        let name = key("MODEL_ID=").with_context(|| format!("{} has no MODEL_ID", path.display()))?;
        let revision = key("MODEL_REVISION=");
        let known = found.entry(name).or_default();
        *known = revision.or(known.take());
    }
    Ok(found)
}

/// What decides a prompt's form; two checkpoints that share it are one case.
fn template(root: &Path) -> Result<Vec<u8>> {
    use sha2::Digest;
    let mut names: Vec<_> = std::fs::read_dir(root)?.filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|path| path.file_name().and_then(|n| n.to_str())
            .is_some_and(|n| n == "chat_template.jinja" || (n.starts_with("encoding_") && n.ends_with(".py"))))
        .collect();
    names.sort();
    let mut hash = sha2::Sha256::new();
    for name in names { hash.update(std::fs::read(name)?); }
    Ok(hash.finalize().to_vec())
}

struct Family<'a> {
    name: String,
    profile: ModelProfile,
    tokenizer: Arc<LoadedTokenizer>,
    compiler: Compiler<'a>,
}

struct Turn { prompt: Vec<u32>, constraint: Option<NativeConstraint>, stops: Vec<u32> }

/// Where the reply to `prompt` starts in the `next` one. Kimi's prompt for a
/// required call ends in a note that moves on with the conversation; there the
/// reply follows the same opening of the assistant's turn.
fn reply_start(prompt: &[u32], next: &[u32]) -> Option<usize> {
    let same = prompt.iter().zip(next).take_while(|(a, b)| a == b).count();
    if same == prompt.len() { return Some(same); }
    (1..=prompt.len()).rev().find_map(|length| {
        let opening = &prompt[prompt.len() - length..];
        (0..=same).rev().find(|&at| next[at..].starts_with(opening)).map(|at| at + length)
    })
}

impl Family<'_> {
    /// The prompt, grammar and stops of `body`; with a reply, also the message our parser makes of it.
    async fn send(&self, body: &Value, reply: Option<&[u32]>) -> Result<(Turn, Value)> {
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let app = openai::router_for_model(tx, NativeLimits::default(), Arc::new(std::sync::Mutex::new(Value::Null)),
            std::time::Duration::from_secs(25), openai::ConsoleHub::disabled(), self.profile.clone());
        let mut task = tokio::spawn(app.oneshot(Request::post("/v1/chat/completions")
            .header("content-type", "application/json").body(Body::from(body.to_string()))?));
        let request = tokio::select! {
            biased;
            Some(request) = rx.recv() => request,
            refusal = &mut task => {
                let bytes = axum::body::to_bytes(refusal??.into_body(), 1 << 20).await?;
                anyhow::bail!("refused: {}", String::from_utf8_lossy(&bytes));
            }
        };
        let turn = Turn { prompt: request.encode_prompt(&self.tokenizer)?, constraint: request.constraint.clone(),
            stops: request.stop_token_ids.clone() };
        let Some(reply) = reply else {
            task.abort();
            return Ok((turn, Value::Null));
        };
        let send = |chunk| { let _ = request.events.send(Ok(chunk)); };
        send(openai::InferenceChunk::Ready { system_fingerprint: None,
            prompt_usage: openai::PromptUsage { prompt_tokens: turn.prompt.len(), prompt_cache_hit_tokens: 0 } });
        if self.profile.encoding.requires_generated_token_ids() {
            for &token_id in reply { send(openai::InferenceChunk::Token { token_id }); }
        } else {
            // The engine keeps the final stop token to itself.
            let visible = &reply[..reply.len() - 1];
            send(openai::InferenceChunk::Text { content: self.tokenizer.decode_ids(visible, false)?.text,
                content_tokens: reply.len() });
        }
        send(openai::InferenceChunk::Finish { finish_reason: openai::InferenceFinishReason::Stop });
        let bytes = axum::body::to_bytes(task.await??.into_body(), 1 << 20).await?;
        let answer: Value = serde_json::from_slice(&bytes)?;
        let message = answer.pointer("/choices/0/message").cloned().with_context(|| format!("no message: {answer}"))?;
        Ok((turn, message))
    }

    fn text(&self, ids: &[u32]) -> String {
        self.tokenizer.decode_ids(ids, false).map_or_else(|e| e.to_string(), |t| t.text)
    }

    /// `body` with the assistant's `message` and a result for each of its calls.
    fn next(body: &Value, message: &Value) -> Value {
        let mut next = body.clone();
        let messages = next["messages"].as_array_mut().expect("messages");
        messages.push(message.clone());
        for call in message["tool_calls"].as_array().into_iter().flatten() {
            messages.push(json!({"role": "tool", "tool_call_id": call["id"], "content": "done"}));
        }
        next
    }

    /// Whether `grammar` accepts `reply` whole; else where it stops.
    fn refusal(&mut self, grammar: &NativeConstraint, reply: &[u32]) -> Result<Option<usize>> {
        let mut state = self.compiler.matcher(grammar).context(NO_GRAMMAR)?;
        Ok(reply.iter().position(|&id| state.accept(id).is_err()))
    }

    /// Parse `reply`, send it back and compare the tokens; `Err` names the difference.
    async fn round_trip(&self, body: &Value, reply: &[u32]) -> Result<()> {
        let (turn, message) = self.send(body, Some(reply)).await?;
        let next = self.send(&Self::next(body, &message), None).await?.0.prompt;
        let next = &next[reply_start(&turn.prompt, &next).context("the prompt itself changes")?..];
        let same = reply.iter().zip(next).take_while(|(a, b)| a == b).count();
        let near = |ids: &[u32]| self.text(&ids[same.min(ids.len())..ids.len().min(same + 6)]);
        ensure!(same == reply.len(), "comes back as {:?} instead of {:?} after {:?}", near(next), near(reply),
            self.text(&reply[same.saturating_sub(8)..same]));
        Ok(())
    }
}

/// `mixed`: with a parameter that is text or null, which ERNIE's grammar refuses by design.
fn tools(strict: bool, mixed: bool) -> Value {
    let string = json!({"type": "string"});
    let mut tools = json!([
        {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": string,
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"], "additionalProperties": false}},
        {"name": "record", "parameters": {"type": "object", "properties": {
            "text": string, "count": {"type": "integer"}, "ratio": {"type": "number"}, "done": {"type": "boolean"},
            "note": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "tags": {"type": "array", "items": string},
            "place": {"type": "object", "properties": {"name": string, "floor": {"type": "integer"}},
                "required": ["name", "floor"], "additionalProperties": false}}, "additionalProperties": false}},
        {"name": "refresh", "parameters": {"type": "object", "properties": {}, "additionalProperties": false}},
    ]);
    if !mixed { tools[1]["parameters"]["properties"].as_object_mut().expect("properties").shift_remove("note"); }
    for tool in tools.as_array_mut().expect("tools") {
        if strict { tool["strict"] = json!(true); }
        *tool = json!({"type": "function", "function": tool.take()});
    }
    tools
}

/// The calls of one reply each, by what they cover.
fn replies() -> Vec<(&'static str, Vec<(&'static str, Value)>)> {
    let text = |text: &str| vec![("record", json!({"text": text}))];
    vec![
        ("text", vec![("get_weather", json!({"city": "Paris", "unit": "celsius"}))]),
        ("no arguments", vec![("refresh", json!({}))]),
        ("several calls", vec![("get_weather", json!({"city": "Paris", "unit": "celsius"})), ("refresh", json!({})),
            ("get_weather", json!({"city": "Oslo", "unit": "fahrenheit"}))]),
        ("other types", vec![("record", json!({"text": "a", "count": -3, "ratio": 0.25, "done": true,
            "tags": ["x", "y z"], "place": {"name": "Bar \"Zoe\"", "floor": 2}}))]),
        ("markup in an object", vec![("record", json!({"tags": ["<b>x</b>", "a < b && c > d"],
            "place": {"name": "<div class=\"a\">\n  it's</div>", "floor": 1}}))]),
        ("empty values", vec![("record", json!({"text": "", "tags": []}))]),
        ("optional text", vec![("record", json!({"note": "see page 3"}))]),
        ("line breaks", text("def f():\n    return 1\n\n\nprint(f())")),
        ("quotes", text("say \"hi\", it's C:\\new")),
        ("markup", text("a < b && c > d <b>bold</b> & more")),
        ("unicode", text("Zürich 台北 🙂")),
        ("digits", text("12345")),
        ("a date", text("2026-12-25")),
        ("a word of JSON", text("true")),
        ("a JSON object", text("{\"a\": [1, 2]}")),
    ]
}

/// Text that may not come back, or not be allowed at all; it must never arrive changed.
fn hard_texts() -> Vec<&'static str> {
    vec!["\"quoted\"", " spaces around ", "\nlines around\n", "null", "a</parameter>b", "a\n</parameter>\nb",
        "a<parameter=x>b", "a</function>b", "a<tool_call>b", "a</arg_value>b", "a<arg_key>b", "a</｜DSML｜ parameter>b", "a</atem:parameter>b", "a</tool_call>b", "a<|im_end|>b", "a<ctrl4>b"]
}

/// A schema this family's grammar cannot express: the request is refused.
const NO_GRAMMAR: &str = "no grammar for this schema";

/// Parameters `k` whose schema lists or shapes the values, with the values to write.
fn shaped() -> Vec<(Value, Vec<Value>)> {
    let separators = json!({"type": "string", "enum": [", ", ";", "a, b", "\", \""]});
    let mut shaped = vec![
        (separators.clone(), vec![json!(", "), json!(";"), json!("a, b"), json!("\", \"")]),
        (json!({"type": "array", "items": separators}), vec![json!([", ", ";"]), json!(["\", \"", "a, b"])]),
        (json!({"type": "array", "items": {}}), vec![json!([]), json!([1, [2, ", "], {"a": ", ", "b": null}])]),
        (json!({"type": "object", "additionalProperties": true}), vec![json!({"a": [1, 2], "b": {"c": ", "}})]),
        (json!({"type": "object", "properties": {", ": {"type": "string"}, "a, b": {"type": "integer"}},
            "required": [", ", "a, b"], "additionalProperties": false}), vec![json!({", ": "x", "a, b": 1})]),
        (json!({"type": "array", "items": {"enum": ["text/plain", "a: b"]}}), vec![json!(["text/plain", "a: b"])]),
        (json!({"type": "number", "enum": [0.1, 2.5, 3]}), vec![json!(0.1), json!(2.5), json!(3)]),
        (json!({"type": "array", "enum": [[1, 2], [0.1, -3]]}), vec![json!([1, 2]), json!([0.1, -3])]),
        (json!({"type": "object", "const": {"lat": 1, "at": {"b": [1, 2], "a": ", "}}}), vec![json!({"lat": 1, "at": {"b": [1, 2], "a": ", "}})]),
    ];
    // A listed text that holds markup must not end the parameter or the call.
    for text in hard_texts() {
        let listed = json!({"type": "string", "enum": [text, "ok"]});
        shaped.push((listed.clone(), vec![json!(text)]));
        shaped.push((json!({"type": "array", "items": listed}), vec![json!([text])]));
    }
    shaped
}

struct Mode { label: String, body: Value, reasoning: &'static str, content: &'static str }

fn modes(name: &str, thinking_off: bool, mixed: bool) -> Vec<Mode> {
    let mut modes = Vec::new();
    for (thinking, strict, choice, content) in [(true, false, "required", ""), (true, true, "required", ""),
        (false, false, "required", ""), (false, true, "required", ""), (true, true, "auto", "Let me look."), (true, true, "auto", "")] {
        if !thinking && !thinking_off { continue; }
        let mut body = json!({"model": name, "max_tokens": 2048, "temperature": 0, "tools": tools(strict, mixed),
            "tool_choice": choice, "thinking": {"type": if thinking { "enabled" } else { "disabled" }},
            "messages": [{"role": "user", "content": "[0123456789] What is the weather in Paris right now? Use the tools."}]});
        if thinking { body["reasoning_effort"] = json!("low"); }
        modes.push(Mode { label: format!("{choice}{}{}{}", if thinking { "" } else { ", thinking off" },
            if strict { ", strict" } else { "" }, if content.is_empty() { "" } else { ", text first" }),
            body, reasoning: if thinking { "The user wants the weather." } else { "" }, content });
    }
    modes
}

fn message(mode: &Mode, calls: &[(&str, Value)]) -> Value {
    let calls: Vec<Value> = calls.iter().enumerate().map(|(i, (name, arguments))| json!({"id": format!("call_{i}"),
        "type": "function", "function": {"name": name, "arguments": arguments.to_string()}})).collect();
    let mut message = json!({"role": "assistant", "content": mode.content, "tool_calls": calls});
    if !mode.reasoning.is_empty() { message["reasoning_content"] = json!(mode.reasoning); }
    message
}

fn arguments(message: &Value) -> Vec<(String, Value)> {
    message["tool_calls"].as_array().into_iter().flatten().map(|call| {
        let function = &call["function"];
        (function["name"].as_str().unwrap_or_default().to_owned(),
            serde_json::from_str(function["arguments"].as_str().unwrap_or_default()).unwrap_or(Value::Null))
    }).collect()
}

impl Family<'_> {
    /// The template's own tokens for a reply with `calls`, through the stop token.
    async fn canonical(&self, mode: &Mode, calls: &[(&str, Value)]) -> Result<(Turn, Vec<u32>)> {
        let first = self.send(&mode.body, None).await?.0;
        let next = self.send(&Self::next(&mode.body, &message(mode, calls)), None).await?.0.prompt;
        let start = reply_start(&first.prompt, &next).context("the prompt itself changes")?;
        let end = next[start..].iter().position(|id| first.stops.contains(id)).context("no stop after the reply")?;
        Ok((first, next[start..=start + end].to_vec()))
    }

    async fn check(&mut self, mode: &Mode, calls: &[(&str, Value)]) -> Result<()> {
        let (first, reply) = self.canonical(mode, calls).await?;
        let grammar = first.constraint.context("no grammar")?;
        if let Some(at) = self.refusal(&grammar, &reply)? {
            anyhow::bail!("the grammar refuses {:?} after {:?}", self.text(&reply[at..reply.len().min(at + 4)]),
                self.text(&reply[at.saturating_sub(12)..at]));
        }
        let back = arguments(&self.send(&mode.body, Some(&reply)).await?.1);
        let sent: Vec<_> = calls.iter().map(|(name, value)| (name.to_string(), value.clone())).collect();
        ensure!(back == sent, "arrives as {back:?}");
        self.round_trip(&mode.body, &reply).await
    }

    /// Change the template's reply by one blank or quote at a time. What the
    /// grammar still accepts must come back whole as well, except inside the
    /// reasoning and the text argument `free`, which a damaged end marker extends.
    async fn check_changes(&mut self, mode: &Mode, calls: &[(&str, Value)], free: &str) -> Result<Vec<String>> {
        let (first, reply) = self.canonical(mode, calls).await?;
        let grammar = first.constraint.context("no grammar")?;
        let (stop, body) = reply.split_last().context("empty reply")?;
        let wire = self.text(body);
        // Start after the token that ends the reasoning.
        let start = if mode.reasoning.is_empty() { 0 } else {
            let end = wire.find(mode.reasoning).context("no reasoning")? + mode.reasoning.len();
            end + self.text(&self.tokenizer.encode_ids(&wire[end..])?[..1]).len()
        };
        let text = wire.find(free).map(|at| at..=at + free.len()).context("no text argument")?;
        let mut found = Vec::new();
        for (at, char) in wire.char_indices().filter(|(at, _)| *at >= start && !text.contains(at)).chain([(wire.len(), 'x')]) {
            let mut changes: Vec<String> = ["\n", " ", "\""].iter().map(|add| format!("{}{add}{}", &wire[..at], &wire[at..])).collect();
            if matches!(char, ' ' | '\n' | '"') { changes.push(format!("{}{}", &wire[..at], &wire[at + 1..])); }
            for changed in changes {
                let mut ids = self.tokenizer.encode_ids(&changed)?;
                ids.push(*stop);
                if self.refusal(&grammar, &ids)?.is_some() { continue; }
                if let Err(error) = self.round_trip(&mode.body, &ids).await {
                    if let Ok((_, parsed)) = self.send(&mode.body, Some(&ids)).await {
                        let arguments = arguments(&parsed);
                        if parsed["reasoning_content"].as_str().unwrap_or_default() != mode.reasoning
                            || arguments.first().is_some_and(|(_, value)| value["text"] != free) { continue; }
                    }
                    found.push(format!("the grammar allows {:?}: {error:#}", &changed[start..]));
                }
            }
        }
        Ok(found)
    }
}

fn open<'a>(library: &'a NativeLibrary, name: &str, root: &Path, config: &Value, encoding: ModelEncoding) -> Result<Family<'a>> {
    let vocab = config["vocab_size"].as_u64().or(config["text_config"]["vocab_size"].as_u64()).context("vocab_size")? as usize;
    let eos = encoding.eos_token_ids();
    let mut profile = ModelProfile::new(name, encoding).with_tokenizer(root)?;
    if matches!(profile.encoding, ModelEncoding::DeepseekV41) {
        profile = profile.with_v41_turns(V41Turns::for_lineage(["deepseek-ai/DeepSeek-V4.1-Flash-1214"]));
    }
    Ok(Family { profile, tokenizer: cuteafd_loader_io::cached_tokenizer(root)?,
        compiler: Compiler::with_vocab(library, root.join("tokenizer.json"), vocab, eos), name: name.to_owned() })
}

/// This checkout's grammars, and the installed checkpoints.
fn installed() -> Result<(NativeLibrary, PathBuf)> {
    let home = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").context("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required")?;
    let folder = tempfile::tempdir()?;
    let path = folder.path().join("libcuteafd_native.so");
    std::fs::write(&path, cuteafd_test_grammar::LIBRARY)?;
    // SAFETY: this repository's own library, built without devices.
    Ok((unsafe { NativeLibrary::load(path)? }, home.into()))
}

/// Qwen4 writes text without quotes: what each schema's grammar lets through,
/// and the argument it arrives as (`None`: refused).
#[tokio::test]
async fn qwen4_text_and_other_values_stay_apart() -> Result<()> {
    let (library, home) = installed()?;
    let name = "Qwen/Qwen4-35B-A3B-FP8";
    let revision = checkpoints()?.remove(name).flatten().context("no pinned Qwen4 revision")?;
    let root = home.join("hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots").join(revision);
    let config: Value = serde_json::from_slice(&std::fs::read(root.join("config.json"))?)?;
    let mut family = open(&library, name, &root, &config, encoding("qwen4_moe", &root)?)?;
    let some = |value: Value| Some(value);
    let cases: Vec<(Value, Vec<(&str, Option<Value>)>)> = vec![
        (json!({"type": "string"}), vec![("Paris", some(json!("Paris"))), ("12345", some(json!("12345"))), ("true", some(json!("true"))),
            ("", some(json!(""))), ("\"Paris\"", some(json!("Paris"))), ("\"\\\"Paris\\\"\"", some(json!("\"Paris\""))),
            ("{\"a\": 1}", some(json!("{\"a\": 1}"))), ("a\n\nb </function> <parameter=x>", some(json!("a\n\nb </function> <parameter=x>")))]),
        (json!({"anyOf": [{"type": "string"}, {"type": "null"}]}), vec![("null", some(Value::Null)), ("\"null\"", some(json!("null"))),
            ("42", some(json!("42"))), ("see page 3", some(json!("see page 3")))]),
        (json!({"type": ["string", "integer"]}), vec![("42", some(json!(42))), ("\"42\"", some(json!("42"))), ("42 rooms", None),
            ("rooms: 42", some(json!("rooms: 42"))), ("\"42 rooms\"", some(json!("42 rooms")))]),
        (json!({"type": ["string", "object"]}), vec![("{\"a\": 1}", some(json!({"a": 1}))), ("{broken", None), ("7 {a}", some(json!("7 {a}")))]),
        (json!({}), vec![("Paris", some(json!("Paris"))), ("42", some(json!(42))), ("[1, 2]", some(json!([1, 2])))]),
        (json!({"type": "integer"}), vec![("5", some(json!(5))), ("\"5\"", None), ("five", None)]),
        (json!({"type": "string", "enum": ["a", "1"]}), vec![("a", some(json!("a"))), ("1", some(json!("1"))), ("b", None)]),
        (json!({"enum": ["1", 1]}), vec![("1", some(json!(1))), ("\"1\"", some(json!("1")))]),
        (json!({"enum": ["celsius", null]}), vec![("celsius", some(json!("celsius"))), ("null", some(Value::Null)), ("kelvin", None)]),
        (json!({"enum": ["a", "\"b\"", [1, 2]]}), vec![("a", some(json!("a"))), ("\"\\\"b\\\"\"", some(json!("\"b\""))), ("\"b\"", None), ("[1, 2]", some(json!([1, 2])))]),
        (json!({"type": "string", "pattern": "^[A-Z]{2}\\d+$"}), vec![("AB12", some(json!("AB12"))), ("ab", None)]),
        (json!({"type": "string", "pattern": "^.+@.+$"}), vec![("\"a@b\"", some(json!("a@b"))), ("a@b", None)]),
        (json!({"type": "string", "minLength": 1}), vec![("x", some(json!("x"))), ("x\ny", some(json!("x\ny"))), ("\"x\"", some(json!("x"))), ("", None), ("\"\"", None)]),
        (json!({"type": "string", "maxLength": 3}), vec![("abc", some(json!("abc"))), ("abcd", None)]),
    ];
    for (schema, texts) in cases {
        let body = json!({"model": name, "max_tokens": 256, "tool_choice": "required", "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Go."}], "tools": [{"type": "function", "function": {"name": "f", "strict": true,
                "parameters": {"type": "object", "properties": {"k": schema}, "required": ["k"], "additionalProperties": false}}}]});
        let turn = family.send(&body, None).await?.0;
        let grammar = turn.constraint.context("no grammar")?;
        for (text, expected) in texts {
            let mut reply = family.tokenizer.encode_ids(&format!("<tool_call>\n<function=f>\n<parameter=k>\n{text}\n</parameter>\n</function>\n</tool_call>"))?;
            reply.push(turn.stops[0]);
            let arrived = match family.refusal(&grammar, &reply)? {
                Some(_) => None,
                None => Some(arguments(&family.send(&body, Some(&reply)).await?.1)[0].1["k"].clone()),
            };
            assert_eq!(arrived, expected, "{schema}: {text:?}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn forced_calls_come_back_as_written() -> Result<()> {
    let (library, home) = installed()?;
    let only = std::env::var("FORCED_CALLS_ONLY").ok();
    let (mut seen, mut covered, mut failures) = (BTreeSet::new(), BTreeSet::new(), Vec::new());
    for (name, revision) in checkpoints()? {
        if only.as_ref().is_some_and(|only| !name.contains(only.as_str())) { continue; }
        let snapshots = home.join(format!("hub/models--{}/snapshots", name.replace('/', "--")));
        let root = match revision {
            Some(revision) => Some(snapshots.join(revision)).filter(|root| root.exists()),
            None => std::fs::read_dir(&snapshots).ok().and_then(|mut entries| entries.next()?.ok()).map(|e| e.path()),
        };
        let Some(root) = root else { println!("{name}: not installed, skipped"); continue };
        let config = ["config.json", "params.json"].iter().find_map(|file| std::fs::read(root.join(file)).ok()).context("no config")?;
        let config: Value = serde_json::from_slice(&config)?;
        let model_type = config["model_type"].as_str().unwrap_or("nemochonk");
        if !seen.insert((model_type.to_owned(), template(&root)?)) { continue; }
        let encoding = encoding(model_type, &root).with_context(|| name.clone())?;
        covered.insert(variant(&encoding));
        // Qwen4's official parser also takes the quotes off text that is a JSON string.
        let json_text = matches!(encoding, ModelEncoding::Qwen4Moe { .. });
        // MiniMax's grammar lets untyped values be text only.
        let untyped_text = matches!(encoding, ModelEncoding::MiniMax { .. });
        let thinking_off = encoding.supports_thinking_off();
        let mut family = open(&library, &name, &root, &config, encoding)?;
        let before = failures.len();
        let refused = |body: Value| { let family = &family; async move { family.send(&body, None).await.err() } };
        let mixed = match refused(modes(&name, thinking_off, true)[0].body.clone()).await {
            Some(error) => { println!("  note {name}, text or null: {error:#}"); false }
            None => true,
        };
        let mut offered = Vec::new();
        for mode in modes(&name, thinking_off, mixed) {
            match refused(mode.body.clone()).await {
                Some(error) if mode.reasoning.is_empty() => println!("  note {name}, {}: {error:#}", mode.label),
                _ => offered.push(mode),
            }
        }
        for mode in &offered {
            for (label, calls) in replies() {
                if !mixed && label == "optional text" { continue; }
                if let Err(error) = family.check(mode, &calls).await {
                    failures.push(format!("{name}, {}, {label}: {error:#}", mode.label));
                }
            }
            for (key, value) in hard_texts().into_iter().flat_map(|text| [("text", json!(text)), ("tags", json!([text]))]).chain(mixed.then_some(("note", Value::Null))) {
                let calls = [("record", json!({key: value}))];
                let Err(error) = family.check(mode, &calls).await else { continue };
                let as_sent = !value.is_null() && !value.to_string().contains("<|") && !(json_text && value == "\"quoted\"");
                let line = format!("{name}, {}, {value}: {error:#}", mode.label);
                if as_sent && line.contains("arrives as") { failures.push(line); } else { println!("  note {line}"); }
            }
        }
        for mode in offered.iter_mut().filter(|mode| mode.body["tool_choice"] == "required"
            && mode.body["tools"][0]["function"]["strict"] == true) {
            let calls = [("record", json!({"text": "a b", "count": 3, "done": true, "tags": ["x", "y"], "place": {"name": "z", "floor": 2}})),
                ("refresh", json!({}))];
            match family.check_changes(mode, &calls, "a b").await {
                Ok(found) => failures.extend(found.into_iter().map(|f| format!("{name}, {}: {f}", mode.label))),
                Err(error) => failures.push(format!("{name}, {}, changes: {error:#}", mode.label)),
            }
            for (schema, values) in shaped() {
                mode.body["tools"] = json!([{"type": "function", "function": {"name": "pick", "strict": true, "parameters":
                    {"type": "object", "properties": {"k": schema}, "required": ["k"], "additionalProperties": false}}}]);
                for value in values {
                    let Err(error) = family.check(mode, &[("pick", json!({"k": value}))]).await else { continue };
                    let line = format!("{name}, {}, {value} of {schema}: {error:#}", mode.label);
                    let hard = hard_texts().iter().any(|text| value == *text || value == json!([text]));
                    let allowed = line.contains(NO_GRAMMAR) || (hard && !line.contains("arrives as")) || value.to_string().contains("<|")
                        || (json_text && value.as_str().is_some_and(|text| text.starts_with('"')))
                        || (untyped_text && (schema["items"] == json!({}) || schema["additionalProperties"] == true));
                    if allowed { println!("  note {line}"); } else { failures.push(line); }
                }
            }
        }
        println!("{}: {} failures", family.name, failures.len() - before);
    }
    let missing: Vec<_> = ENCODINGS.iter().filter(|name| !covered.contains(*name)).collect();
    ensure!(only.is_some() || missing.is_empty(), "no installed checkpoint for {missing:?}");
    ensure!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    Ok(())
}
