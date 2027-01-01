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
const FURTHER: &[&str] = &["zai-org/GLM-5.4-BF16", "inclusionAI/Ling-3.3-flash", "baidu/ERNIE-5.5-Flash-Preview-BF16", "tencent/Hy4"];

/// Checkpoints whose template writes `None`, `True` and `False`.
const PYTHON_WORDS: &[&str] = &["Qwen/Qwen3.5-9B", "stepfun-ai/Step-5-Preview"];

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

/// Whether the files that a tokenizer and a template need can be read; a host
/// that is down can take the only copy with it.
fn readable(root: &Path) -> std::io::Result<()> {
    for entry in std::fs::read_dir(root)? {
        let path = entry?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if ["config.json", "params.json", "generation_config", "tokenizer", "tekken", "chat_template", "encoding_"].iter()
            .any(|start| name.starts_with(start)) && path.is_file() { std::fs::read(&path)?; }
    }
    Ok(())
}

struct Family<'a> {
    name: String,
    profile: ModelProfile,
    tokenizer: Arc<LoadedTokenizer>,
    compiler: Compiler<'a>,
}

struct Turn { prompt: Vec<u32>, constraint: Option<NativeConstraint>, stops: Vec<u32> }

impl Family<'_> {
    /// Where the reply to `prompt` starts in the `next` one, which must repeat `prompt` from its first token.
    /// Two official encodings drop a prompt-only tail: Kimi closes a `required` call with a note in front of the
    /// assistant's opening, and Mistral/NemoChonk thinking-off appends `[THINK][/THINK]` behind the snapshot
    /// boundary at `[/INST]`.
    fn reply_start(&self, prompt: &[u32], next: &[u32]) -> Result<usize> {
        let same = prompt.iter().zip(next).take_while(|(a, b)| a == b).count();
        if same == prompt.len() { return Ok(same); }
        if matches!(self.profile.encoding, ModelEncoding::Kimi(_)) {
            let moved = (1..=prompt.len()).rev().find_map(|length| {
                let opening = &prompt[prompt.len() - length..];
                (0..=same).rev().find(|&at| next[at..].starts_with(opening)).map(|at| (at, prompt.len() - length))
            });
            if let Some((at, end)) = moved.filter(|(at, end)| at < end) {
                let gone = self.text(&prompt[at..end]);
                if gone.contains("The system is invoked with `tool_choice=required`.") && gone.matches("<|end_of_msg|>").count() == 1 {
                    return Ok(at + prompt.len() - end);
                }
            }
        }
        if let ModelEncoding::Mistral(encoding) = &self.profile.encoding {
            if prompt[same..] == encoding.tokens().think {
                return Ok(same);
            }
        }
        let near = |ids: &[u32]| self.text(&ids[same.min(ids.len())..ids.len().min(same + 8)]);
        anyhow::bail!("the next prompt repeats {same} of {} tokens, then has {:?} instead of {:?}", prompt.len(), near(next), near(prompt))
    }

    /// The prompt, grammar and stops of `body`; with a reply, also the message our parser makes of it.
    async fn send(&self, body: &Value, reply: Option<&[u32]>) -> Result<(Turn, Value)> {
        let (turn, answer) = self.post("/v1/chat/completions", body, reply).await?;
        if reply.is_none() { return Ok((turn, answer)); }
        let message = answer.pointer("/choices/0/message").cloned().with_context(|| format!("no message: {answer}"))?;
        Ok((turn, message))
    }

    async fn post(&self, path: &str, body: &Value, reply: Option<&[u32]>) -> Result<(Turn, Value)> {
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let app = openai::router_for_model(tx, NativeLimits::default(), Arc::new(std::sync::Mutex::new(Value::Null)),
            std::time::Duration::from_secs(25), openai::ConsoleHub::disabled(), self.profile.clone());
        let mut task = tokio::spawn(app.oneshot(Request::post(path)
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
        Ok((turn, serde_json::from_slice(&bytes)?))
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
        self.same_tokens(&turn.prompt, &next, reply)
    }

    /// Whether the `next` prompt repeats `reply` after `prompt`.
    fn same_tokens(&self, prompt: &[u32], next: &[u32], reply: &[u32]) -> Result<()> {
        let next = &next[self.reply_start(prompt, next)?..];
        let same = reply.iter().zip(next).take_while(|(a, b)| a == b).count();
        let near = |ids: &[u32]| self.text(&ids[same.min(ids.len())..ids.len().min(same + 6)]);
        ensure!(same == reply.len(), "comes back as {:?} instead of {:?} after {:?}", near(next), near(reply),
            self.text(&reply[same.saturating_sub(8)..same]));
        Ok(())
    }
}

fn tools(strict: bool) -> Value {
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

/// Parameters, the arguments that must arrive, and ones the grammar must refuse.
struct Shape { parameters: Value, good: Vec<Value>, bad: Vec<Value> }

/// `quotes`: this family's grammar wants quotes around text that may be read as another value.
fn shapes(quotes: bool) -> Vec<Shape> {
    let object = |key: &str, schema: Value| json!({"type": "object", "properties": {key: schema}, "required": [key], "additionalProperties": false});
    let shape = |schema: Value, good: Vec<Value>, bad: Vec<Value>| Shape { parameters: object("k", schema),
        good: good.into_iter().map(|value| json!({"k": value})).collect(), bad: bad.into_iter().map(|value| json!({"k": value})).collect() };
    let separators = json!({"type": "string", "enum": [", ", ";", "a, b", "\", \""]});
    let colors = json!([{"const": "red"}, {"type": "string", "const": "blue"}]);
    let nullable = json!({"type": ["boolean", "null"]});
    let string = json!({"type": "string"});
    let odd = json!({"anyOf": [{"type": "integer"}, {"anyOf": [{"type": "string", "const": true}]}]});
    let mut shapes = vec![
        shape(separators.clone(), vec![json!(", "), json!(";"), json!("a, b"), json!("\", \"")], vec![json!(",")]),
        shape(json!({"type": "array", "items": separators}), vec![json!([", ", ";"]), json!(["\", \"", "a, b"])], vec![json!([","])]),
        shape(json!({"type": "array", "items": {}}), vec![json!([]), json!([1, [2, ", "], {"a": ", ", "b": null}])], vec![]),
        shape(json!({"type": "object", "additionalProperties": true}), vec![json!({"a": [1, 2], "b": {"c": ", "}})], vec![]),
        shape(json!({"type": "object", "properties": {", ": {"type": "string"}, "a, b": {"type": "integer"}},
            "required": [", ", "a, b"], "additionalProperties": false}), vec![json!({", ": "x", "a, b": 1})], vec![]),
        shape(json!({"type": "array", "items": {"enum": ["text/plain", "a: b"]}}), vec![json!(["text/plain", "a: b"])], vec![]),
        shape(json!({"type": "number", "enum": [0.1, 2.5, 3]}), vec![json!(0.1), json!(2.5), json!(3)], vec![json!(2)]),
        shape(json!({"type": "array", "enum": [[1, 2], [0.1, -3]]}), vec![json!([1, 2]), json!([0.1, -3])], vec![json!([1])]),
        shape(json!({"type": "object", "const": {"lat": 1, "at": {"b": [1, 2], "a": ", "}}}), vec![json!({"lat": 1, "at": {"b": [1, 2], "a": ", "}})], vec![]),
        // Null and booleans, which some templates write as Python's words, but not inside JSON.
        shape(json!({"type": "null"}), vec![Value::Null], vec![]),
        shape(json!({"type": ["integer", "null"]}), vec![Value::Null, json!(3)], vec![json!(true)]),
        shape(nullable.clone(), vec![Value::Null, json!(true), json!(false)], vec![json!(1)]),
        shape(json!({"type": "array", "items": nullable}), vec![json!([null, true, false])], vec![json!([1])]),
        shape(object("a", nullable), vec![json!({"a": null}), json!({"a": true})], vec![json!({"a": 1})]),
        shape(json!({"type": "string"}), vec![json!("None"), json!("True")], vec![]),
        // Unions of constants, as TypeScript and Zod write them.
        shape(json!({"anyOf": colors}), vec![json!("red"), json!("blue")], vec![json!("green")]),
        shape(json!({"oneOf": colors}), vec![json!("red"), json!("blue")], vec![json!("green")]),
        shape(json!({"anyOf": [{"enum": ["a", "b"]}, {"type": "string", "const": "c"}]}), vec![json!("b"), json!("c")], vec![json!("d")]),
        // Keywords beside a list and unions inside unions narrow the text as well.
        shape(json!({"type": "string", "enum": ["a", "long"], "maxLength": 1}), vec![json!("a")], vec![json!("long")]),
        shape(json!({"anyOf": [{"oneOf": colors}, {"type": "string", "pattern": "^a$"}]}), vec![], vec![json!("green")]),
        shape(json!({"anyOf": [{"type": "string"}, {"anyOf": [{"const": true}, {"type": "integer"}]}]}), vec![], vec![json!(false)]),
        // Listed values that their own branch does not admit.
        shape(json!({"anyOf": [{"type": "string"}, {"type": "string", "enum": [true, false, "x"]}]}), if quotes { vec![] } else { vec![json!("x"), json!("true")] }, vec![json!(true), json!(false)]),
        shape(odd.clone(), vec![json!(42)], vec![json!(true)]),
        shape(json!({"type": "array", "items": odd}), vec![json!([42])], vec![json!([true])]),
        shape(object("a", odd), vec![json!({"a": 42})], vec![json!({"a": true})]),
        // Text or another value: what the template writes without a type comes back with the declared one.
        shape(json!({"anyOf": [string, {"type": "null"}]}), vec![Value::Null, json!("see page 3"), json!("42"), json!("true")], vec![]),
        shape(json!({"type": ["string", "null"]}), vec![Value::Null, json!("a\nb"), json!("Null")], vec![]),
        shape(json!({"enum": ["celsius", null]}), vec![Value::Null, json!("celsius")], vec![json!("kelvin")]),
        shape(json!({"type": ["string", "integer"]}), vec![json!(42), json!(-3), json!("true"), json!("rooms: 42")], vec![]),
        shape(json!({"type": ["string", "boolean"]}), vec![json!(true), json!(false), json!("yes")], vec![]),
        shape(json!({"anyOf": [string, {"type": "array", "items": string}]}), vec![json!(["x", "y z"]), json!([]), json!("x, y")], vec![]),
        shape(json!({"anyOf": [string, object("a", json!({"type": "integer"}))]}), vec![json!({"a": 1}), json!("a: 1")], vec![]),
        shape(json!({"anyOf": [string, {"const": 42}]}), vec![json!(42), json!("rooms: 42")], vec![]),
        // The other value behind a reference, beside a long limit, and as the only text of its pattern.
        Shape { parameters: with_note(json!({"anyOf": [string, {"$ref": "#/$defs/note"}]})),
            good: vec![json!({"k": null}), json!({"k": "see page 3"})], bad: vec![] },
        shape(optional_text(500), vec![Value::Null, json!(""), json!("nulls"), json!("<a<b<c<d<e"), json!("a <b> ".repeat(40))], vec![json!("x".repeat(501))]),
        shape(json!({"anyOf": [{"type": "string", "pattern": "^null$"}, {"type": "null"}]}), vec![Value::Null], vec![json!("x")]),
        shape(json!({"anyOf": [{"const": "null"}, {"type": "null"}]}), vec![Value::Null], vec![json!("x")]),
        shape(json!({"enum": ["true", true, "x"]}), vec![json!(true), json!("x")], vec![json!("y")]),
        shape(json!({"type": "string", "minLength": 1}), vec![json!("a b")], vec![json!("")]),
        shape(json!({"type": "string", "pattern": "^a.*b$"}), vec![json!("a, b")], vec![json!("ba")]),
        shape(json!({"type": "string", "maxLength": 3}), vec![json!("a<b"), json!("")], vec![json!("abcd")]),
        shape(json!({"type": "string", "minLength": 2, "maxLength": 5000}), vec![json!("if a < b: <i>x")], vec![json!("a")]),
        shape(json!({"type": "string", "maxLength": 256}), vec![json!("a < b")], vec![]),
        shape(json!({"type": "string", "minLength": 200}), vec![json!("a < b".repeat(50))], vec![json!("a")]),
        shape(json!({"type": "string", "format": "date-time"}), vec![json!("2026-12-25T10:00:00Z")], vec![]),
        shape(json!({"type": "string", "format": "email"}), vec![json!("a@example.com")], vec![]),
        shape(json!({"type": "string", "format": "uri"}), vec![json!("https://example.com/a?b=c")], vec![]),
        Shape { parameters: json!({"type": "object", "const": {"x": 1}}), good: vec![json!({"x": 1})], bad: vec![] },
    ];
    for key in ["a\"b", "a&b", "a&amp;b", "a>b", "a b", "名", "", " x ", "x\t", "x\u{a0}"] {
        shapes.push(Shape { parameters: object(key, json!({"type": "string"})), good: vec![json!({key: "x"})], bad: vec![] });
    }
    // Markup in a value, whatever its schema, must not end the parameter or the call.
    for text in hard_texts() {
        let listed = json!({"type": "string", "enum": [text, "ok"]});
        shapes.push(shape(listed.clone(), vec![json!(text)], vec![]));
        shapes.push(shape(json!({"type": "array", "items": listed}), vec![json!([text])], vec![]));
        shapes.push(shape(json!({"type": "array", "const": [text]}), vec![json!([text])], vec![]));
    }
    shapes.push(shape(json!({"type": "string", "minLength": 1}),
        hard_texts().into_iter().map(|text| json!(text)).collect(), vec![]));
    shapes.push(shape(json!({"type": "string", "pattern": "^a.*b$"}), hard_texts().into_iter()
        .filter(|text| text.starts_with('a') && text.ends_with('b') && !text.contains('\n')).map(|text| json!(text)).collect(), vec![]));
    shapes
}

/// Parameter `k` with a definition of `note`, which is null through a union that refers to itself inside an object.
fn with_note(schema: Value) -> Value {
    json!({"type": "object", "properties": {"k": schema}, "required": ["k"], "additionalProperties": false, "$defs": {
        "note": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/thread"}]},
        "thread": {"type": "object", "properties": {"next": {"$ref": "#/$defs/note"}}, "required": ["next"], "additionalProperties": false}}})
}

fn optional_text(longest: usize) -> Value {
    json!({"anyOf": [{"type": "string", "maxLength": longest}, {"type": "null"}]})
}

struct Mode { label: String, body: Value, reasoning: &'static str, content: &'static str }

fn modes(name: &str, thinking_off: bool) -> Vec<Mode> {
    let mut modes = Vec::new();
    for (thinking, strict, choice, content) in [(true, false, "required", ""), (true, true, "required", ""),
        (false, false, "required", ""), (false, true, "required", ""), (true, true, "auto", "Let me look."), (true, true, "auto", "")] {
        if !thinking && !thinking_off { continue; }
        let mut body = json!({"model": name, "max_tokens": 2048, "temperature": 0, "tools": tools(strict),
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
        let reply = self.canonical_with(&first, mode, calls).await?;
        Ok((first, reply))
    }

    async fn canonical_with(&self, first: &Turn, mode: &Mode, calls: &[(&str, Value)]) -> Result<Vec<u32>> {
        let next = self.send(&Self::next(&mode.body, &message(mode, calls)), None).await?.0.prompt;
        let start = self.reply_start(&first.prompt, &next)?;
        let end = next[start..].iter().position(|id| first.stops.contains(id)).context("no stop after the reply")?;
        Ok(next[start..=start + end].to_vec())
    }

    async fn check_with(&mut self, first: &Turn, mode: &Mode, calls: &[(&str, Value)]) -> Result<()> {
        let reply = self.canonical_with(first, mode, calls).await?;
        let grammar = first.constraint.as_ref().context("no grammar")?;
        if let Some(at) = self.refusal(grammar, &reply)? {
            anyhow::bail!("the grammar refuses {:?} after {:?}", self.text(&reply[at..reply.len().min(at + 4)]),
                self.text(&reply[at.saturating_sub(12)..at]));
        }
        let (turn, message) = self.send(&mode.body, Some(&reply)).await?;
        let back = arguments(&message);
        let sent: Vec<_> = calls.iter().map(|(name, value)| (name.to_string(), value.clone())).collect();
        ensure!(back == sent, "arrives as {back:?}");
        let next = self.send(&Self::next(&mode.body, &message), None).await?.0.prompt;
        self.same_tokens(&turn.prompt, &next, &reply)
    }

    /// A turn that calls a tool with the tool choice `first`, then one with `second`.
    async fn check_choices(&self, mode: &Mode, first: &Value, second: &Value) -> Result<()> {
        let mut mode = Mode { label: String::new(), body: mode.body.clone(), ..*mode };
        mode.body["tool_choice"] = first.clone();
        let (turn, reply) = self.canonical(&mode, &[("get_weather", json!({"city": "Paris", "unit": "celsius"}))]).await?;
        let mut next = Self::next(&mode.body, &self.send(&mode.body, Some(&reply)).await?.1);
        next["tool_choice"] = second.clone();
        self.same_tokens(&turn.prompt, &self.send(&next, None).await?.0.prompt, &reply)
    }

    /// A call, with the tool choice `first`, of a tool that a search loaded through the Messages API
    /// (Claude Code's tool search): the reply a declared tool gets must fit too. The next turn has the choice `second`.
    async fn check_loaded(&mut self, mode: &Mode, first: Value, second: Value) -> Result<()> {
        let call = [("get_weather", json!({"city": "Paris", "unit": "celsius"}))];
        let find = json!({"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]});
        let weather = &mode.body["tools"][0]["function"];
        let ask = "What is the weather in Paris right now?";
        let mut declared = Mode { label: mode.label.clone(), body: mode.body.clone(), ..*mode };
        declared.body["tools"] = json!([{"type": "function", "function": {"name": "find", "parameters": find}}, mode.body["tools"][0]]);
        declared.body["messages"] = json!([{"role": "user", "content": ask},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_find", "type": "function",
                "function": {"name": "find", "arguments": "{\"query\": \"weather\"}"}}]},
            {"role": "tool", "tool_call_id": "call_find", "content": "get_weather"}]);
        let reply = self.canonical(&declared, &call).await?.1;
        let mut body = json!({"model": mode.body["model"], "max_tokens": 2048, "thinking": mode.body["thinking"], "tool_choice": first,
            "tools": [{"name": "find", "input_schema": find},
                {"name": "get_weather", "input_schema": weather["parameters"], "strict": true, "defer_loading": true}],
            "messages": [{"role": "user", "content": ask},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "call_find", "name": "find", "input": {"query": "weather"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_find",
                    "content": [{"type": "tool_reference", "tool_name": "get_weather"}]}]}]});
        if !mode.reasoning.is_empty() { body["thinking"]["budget_tokens"] = json!(1024); }
        let (turn, answer) = self.post("/v1/messages", &body, Some(&reply)).await?;
        if let Some(at) = self.refusal(turn.constraint.as_ref().context("no grammar")?, &reply)? {
            anyhow::bail!("the grammar refuses {:?} after {:?}", self.text(&reply[at..reply.len().min(at + 4)]),
                self.text(&reply[at.saturating_sub(12)..at]));
        }
        let used = answer["content"].as_array().into_iter().flatten().find(|block| block["type"] == "tool_use")
            .with_context(|| format!("no call: {answer}"))?;
        ensure!(used["name"] == call[0].0 && used["input"] == call[0].1, "arrives as {used}");
        let result = json!([{"type": "tool_result", "tool_use_id": used["id"], "content": "done"}]);
        let messages = body["messages"].as_array_mut().expect("messages");
        messages.push(json!({"role": "assistant", "content": answer["content"]}));
        messages.push(json!({"role": "user", "content": result}));
        body["tool_choice"] = second;
        let next = self.post("/v1/messages", &body, None).await?.0.prompt;
        self.same_tokens(&turn.prompt, &next, &reply)
    }

    /// Where a parameter is text or null (true, false) and the template writes Python's word, JSON's word
    /// would come back rewritten: a strict grammar must take the first and refuse the second.
    /// `python`: whether this template writes Python's words, which it then has to do in every case.
    async fn check_words(&mut self, mode: &Mode, python: bool) -> Result<Vec<String>> {
        let either = |kind: &str| json!({"type": ["string", kind]});
        let cases = [(Value::Null, either("null"), "None"), (json!(true), either("boolean"), "True"), (json!(false), either("boolean"), "False"),
            (Value::Null, json!({"anyOf": [{"type": "string"}, {"$ref": "#/$defs/note"}]}), "None"),
            (Value::Null, optional_text(500), "None"),
            (Value::Null, json!({"anyOf": [{"type": "string", "pattern": "^null$"}, {"type": "null"}]}), "None"),
            (Value::Null, json!({"anyOf": [{"const": "null"}, {"type": "null"}]}), "None"),
            (Value::Null, json!({"enum": ["null", null]}), "None"), (json!(true), json!({"enum": ["true", true, "x"]}), "True"),
            (json!(false), json!({"anyOf": [{"const": "false"}, {"type": "boolean"}]}), "False")];
        let (mut seen, all, mut found) = (0, cases.len(), Vec::new());
        for (value, schema, word) in cases {
            let mut body = mode.body.clone();
            body["tools"] = json!([{"type": "function", "function": {"name": "pick", "strict": true, "parameters": with_note(schema.clone())}}]);
            let mode = Mode { label: mode.label.clone(), body, ..*mode };
            let (turn, reply) = self.canonical(&mode, &[("pick", json!({"k": value}))]).await?;
            let (stop, body) = reply.split_last().context("empty reply")?;
            let mut wire = self.text(body);
            let Some(at) = wire.rfind(word) else { continue };
            seen += 1;
            let grammar = turn.constraint.context("no grammar")?;
            match self.refusal(&grammar, &reply) {
                Ok(None) => {}
                Ok(Some(_)) => found.push(format!("{schema}: the grammar refuses {word}")),
                Err(error) => { found.push(format!("{schema}: {error:#}")); continue; }
            }
            wire.replace_range(at..at + word.len(), &value.to_string());
            let mut ids = self.tokenizer.encode_ids(&wire)?;
            ids.push(*stop);
            if self.refusal(&grammar, &ids)?.is_none() { found.push(format!("{schema}: the grammar allows {value}")); }
        }
        if seen != if python { all } else { 0 } { found.push(format!("{seen} of {all} values written in Python's words")); }
        Ok(found)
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
        // Qwen 3.x's template puts a line break behind the reasoning, which the parser keeps.
        let reasoning = self.send(&mode.body, Some(&reply)).await?.1["reasoning_content"].clone();
        let text = wire.find(free).map(|at| at..=at + free.len()).context("no text argument")?;
        // From behind the null of `note` to the name of the next argument.
        let note = ["null", "None"].iter().find_map(|word| Some(wire.find(word)? + word.len()))
            .and_then(|at| Some(at..at + wire[at..].find("tags")?)).unwrap_or_default();
        let mut found = Vec::new();
        for (at, char) in wire.char_indices().filter(|(at, _)| *at >= start && !text.contains(at)).chain([(wire.len(), 'x')]) {
            let mut changes: Vec<String> = ["\n", " ", "\""].iter().map(|add| format!("{}{add}{}", &wire[..at], &wire[at..])).collect();
            if matches!(char, ' ' | '\n' | '"') { changes.push(format!("{}{}", &wire[..at], &wire[at + 1..])); }
            for changed in changes {
                let mut ids = self.tokenizer.encode_ids(&changed)?;
                ids.push(*stop);
                if self.refusal(&grammar, &ids)?.is_some() { continue; }
                if let Err(error) = self.round_trip(&mode.body, &ids).await {
                    if let Ok((turn, parsed)) = self.send(&mode.body, Some(&ids)).await {
                        let arguments = arguments(&parsed);
                        if parsed["reasoning_content"] != reasoning
                            || arguments.first().is_some_and(|(_, value)| value["text"] != free) { continue; }
                        // `null` with a broken closing tag is a longer text: it is written alike, if in other tokens.
                        if note.contains(&at) && arguments.first().is_some_and(|(_, value)| value["note"].is_string()) {
                            let next = self.send(&Self::next(&mode.body, &parsed), None).await?.0.prompt;
                            if self.text(&next[self.reply_start(&turn.prompt, &next)?..]).starts_with(&self.text(&ids)) { continue; }
                        }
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
    profile.gateway = Some(Arc::new(openai::GatewayMount { models: cuteafd_api::gateway::ModelMap::official_names(name.to_owned()),
        snapshot: Some(root.to_owned()), search: None, transcriber: None, synthesizer: None, gate: None, origins: Default::default() }));
    if matches!(profile.encoding, ModelEncoding::DeepseekV41) {
        profile = profile.with_v41_turns(V41Turns::for_lineage(["deepseek-ai/DeepSeek-V4.1-Flash-1214"]));
    }
    Ok(Family { profile, tokenizer: cuteafd_loader_io::cached_tokenizer(root)?,
        compiler: Compiler::with_vocab(library, root.join("tokenizer.json"), vocab, eos), name: name.to_owned() })
}

/// This checkout's grammars. One copy for the whole process: copies share the
/// library's C++ statics, which end with the first one that is closed.
static LIBRARY: std::sync::LazyLock<NativeLibrary> = std::sync::LazyLock::new(|| {
    let folder = tempfile::tempdir().expect("a folder for the grammar library");
    let path = folder.path().join("libcuteafd_native.so");
    std::fs::write(&path, cuteafd_test_grammar::LIBRARY).expect("write the grammar library");
    // SAFETY: this repository's own library, built without devices.
    unsafe { NativeLibrary::load(path) }.expect("load the grammar library")
});

fn hf_home() -> Result<PathBuf> {
    std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").map(PathBuf::from).context("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required")
}

/// Qwen4 writes text without quotes: what each schema's grammar lets through,
/// and the argument it arrives as (`None`: refused).
#[tokio::test]
async fn qwen4_text_and_other_values_stay_apart() -> Result<()> {
    let home = hf_home()?;
    let name = "Qwen/Qwen4-35B-A3B-FP8";
    let revision = checkpoints()?.remove(name).flatten().context("no pinned Qwen4 revision")?;
    let root = home.join("hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots").join(revision);
    let config: Value = serde_json::from_slice(&std::fs::read(root.join("config.json"))?)?;
    let mut family = open(&LIBRARY, name, &root, &config, encoding("qwen4_moe", &root)?)?;
    let some = |value: Value| Some(value);
    let cases: Vec<(Value, Vec<(&str, Option<Value>)>)> = vec![
        (json!({"type": "string"}), vec![("Paris", some(json!("Paris"))), ("12345", some(json!("12345"))), ("true", some(json!("true"))),
            ("", some(json!(""))), ("\"Paris\"", some(json!("Paris"))), ("\"\\\"Paris\\\"\"", some(json!("\"Paris\""))),
            ("{\"a\": 1}", some(json!("{\"a\": 1}"))), ("a\n\nb </function> <parameter=x>", some(json!("a\n\nb </function> <parameter=x>")))]),
        (json!({"anyOf": [{"type": "string"}, {"type": "null"}]}), vec![("null", some(Value::Null)), ("\"null\"", some(json!("null"))),
            ("42", some(json!("42"))), ("see page 3", some(json!("see page 3")))]),
        (optional_text(3), vec![("null", some(Value::Null)), ("\"abc\"", some(json!("abc"))), ("\"null\"", None), ("\"abcd\"", None)]),
        (json!({"type": ["string", "integer"]}), vec![("42", some(json!(42))), ("\"42\"", some(json!("42"))), ("42 rooms", None),
            ("rooms: 42", some(json!("rooms: 42"))), ("\"42 rooms\"", some(json!("42 rooms")))]),
        (json!({"type": ["string", "object"]}), vec![("{\"a\": 1}", some(json!({"a": 1}))), ("{broken", None), ("7 {a}", some(json!("7 {a}")))]),
        (json!({}), vec![("Paris", some(json!("Paris"))), ("42", some(json!(42))), ("[1, 2]", some(json!([1, 2])))]),
        (json!({"type": "integer"}), vec![("5", some(json!(5))), ("\"5\"", None), ("five", None)]),
        (json!({"type": "string", "enum": ["a", "1"]}), vec![("a", some(json!("a"))), ("1", some(json!("1"))), ("b", None)]),
        (json!({"enum": ["1", 1]}), vec![("1", some(json!(1))), ("\"1\"", some(json!("1")))]),
        (json!({"enum": ["celsius", null]}), vec![("celsius", some(json!("celsius"))), ("null", some(Value::Null)), ("kelvin", None)]),
        (json!({"enum": ["a", "\"b\"", [1, 2]]}), vec![("a", some(json!("a"))), ("\"\\\"b\\\"\"", some(json!("\"b\""))), ("\"b\"", None), ("[1, 2]", some(json!([1, 2])))]),
        (json!({"anyOf": [{"type": "string"}, {"const": true}]}), vec![("\"red\"", some(json!("red"))), ("true", some(json!(true))),
            ("\"false\"", some(json!("false"))), ("false", None)]),
        (json!({"anyOf": [{"type": "string"}, {"type": "string", "enum": [true, false, "x"]}]}), vec![("\"x\"", some(json!("x"))),
            ("\"red\"", some(json!("red"))), ("\"false\"", some(json!("false"))), ("false", None), ("true", None)]),
        (json!({"anyOf": [{"type": "string"}, {"type": "string", "enum": [null, "x"]}]}), vec![("\"null\"", some(json!("null"))), ("null", None)]),
        (json!({"anyOf": [{"type": "string"}, {"type": "string", "const": true}]}), vec![("\"true\"", some(json!("true"))), ("true", None)]),
        (json!({"anyOf": [{"type": "integer"}, {"anyOf": [{"type": "string", "const": true}]}]}), vec![("42", some(json!(42))), ("true", None)]),
        // No possible value: the request still gets a grammar.
        (json!({"anyOf": [{"anyOf": [{"type": "string", "const": true}]}]}), vec![("42", None)]),
        (json!({"anyOf": [{"type": "string"}, {"type": "boolean"}]}), vec![("red", some(json!("red"))), ("false", some(json!(false)))]),
        (json!({"anyOf": [{"enum": ["a", "b"]}, {"type": "null"}]}), vec![("a", some(json!("a"))), ("null", some(Value::Null)), ("c", None)]),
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

async fn check_checkpoint(
    library: &NativeLibrary,
    name: &str,
    root: &Path,
    config: &Value,
    model_type: &str,
) -> Result<(&'static str, String, Vec<String>)> {
    use std::fmt::Write;
    let encoding = encoding(model_type, root).with_context(|| name.to_owned())?;
    let kind = variant(&encoding);
    // Qwen4's official parser also takes the quotes off text that is a JSON string.
    let json_text = matches!(encoding, ModelEncoding::Qwen4Moe { .. });
    // MiniMax's grammar lets untyped values be text only.
    let untyped_text = matches!(encoding, ModelEncoding::MiniMax { .. });
    let escapes_names = matches!(encoding, ModelEncoding::DeepseekV4 | ModelEncoding::DeepseekV41);
    let values_unknown = matches!(encoding, ModelEncoding::Hy4Flash { .. });
    let thinking_off = encoding.supports_thinking_off();
    let mut family = open(library, name, root, config, encoding)?;
    let (mut notes, mut failures) = (String::new(), Vec::new());
    let mut offered: Vec<(Mode, Turn)> = Vec::new();
    for mode in modes(name, thinking_off) {
        match family.send(&mode.body, None).await {
            Err(error) if mode.reasoning.is_empty() => {
                let _ = writeln!(notes, "  note {name}, {}: {error:#}", mode.label);
            }
            Ok((first, _)) => offered.push((mode, first)),
            Err(error) => {
                failures.push(format!("{name}, {}: {error:#}", mode.label));
            }
        }
    }
    for (mode, first) in &offered {
        for (label, calls) in replies() {
            if let Err(error) = family.check_with(first, mode, &calls).await {
                failures.push(format!("{name}, {}, {label}: {error:#}", mode.label));
            }
        }
        for (key, value) in hard_texts().into_iter().flat_map(|text| [("text", json!(text)), ("tags", json!([text]))]) {
            let calls = [("record", json!({key: value}))];
            let Err(error) = family.check_with(first, mode, &calls).await else { continue };
            let as_sent = !value.to_string().contains("<|") && !(json_text && value == "\"quoted\"");
            let line = format!("{name}, {}, {value}: {error:#}", mode.label);
            if as_sent && (line.contains("arrives as") || line.contains("no message")) { failures.push(line); }
            else { let _ = writeln!(notes, "  note {line}"); }
        }
    }
    for (mode, _) in offered.iter().filter(|(mode, _)| mode.body["tool_choice"] == "required"
        && mode.body["tools"][0]["function"]["strict"] == true) {
        let mut calls = [("record", json!({"text": "a b", "count": 3, "done": true, "note": null, "tags": ["x", "y"], "place": {"name": "z", "floor": 2}})),
            ("refresh", json!({}))];
        // MiniMax's template leaves out an argument that is null.
        if untyped_text { calls[0].1.as_object_mut().expect("arguments").shift_remove("note"); }
        match family.check_changes(mode, &calls, "a b").await {
            Ok(found) => failures.extend(found.into_iter().map(|f| format!("{name}, {}: {f}", mode.label))),
            Err(error) => failures.push(format!("{name}, {}, changes: {error:#}", mode.label)),
        }
    }
    if let Some((mode, _)) = offered.iter().find(|(mode, _)| mode.body["tool_choice"] == "required"
        && mode.body["tools"][0]["function"]["strict"] == true) {
        match family.check_words(mode, PYTHON_WORDS.contains(&name)).await {
            Ok(found) => failures.extend(found.into_iter().map(|f| format!("{name}, {}, words: {f}", mode.label))),
            Err(error) => failures.push(format!("{name}, {}, words: {error:#}", mode.label)),
        }
    }
    if let Some((first_mode, _)) = offered.first() {
        for tool in ["", " pick", "pick\t"] {
            let mut body = first_mode.body.clone();
            body["tools"] = json!([{"type": "function", "function": {"name": tool, "parameters": {"type": "object"}}}]);
            if family.send(&body, None).await.is_ok() { failures.push(format!("{name}: a tool may be named {tool:?}")); }
        }
    }
    for (mode, _) in offered.iter().filter(|(mode, _)| mode.body["tool_choice"] == "required" && !mode.reasoning.is_empty()) {
        let strict = mode.body["tools"][0]["function"]["strict"] == true;
        for Shape { parameters, good, bad } in shapes(json_text) {
            // Without `strict` a constant root or an odd parameter name is not part of the grammar.
            if !strict && parameters["properties"].get("k").is_none() { continue; }
            let mut body = mode.body.clone();
            body["tools"] = json!([{"type": "function", "function": {"name": "pick", "strict": strict, "parameters": parameters}}]);
            let mode = Mode { label: mode.label.clone(), body, ..*mode };
            let shape_first = family.send(&mode.body, None).await.map(|(turn, _)| turn);
            for (arguments, wanted) in good.into_iter().map(|a| (a, true)).chain(bad.into_iter().map(|a| (a, false))) {
                let result = match &shape_first {
                    Ok(first) => family.check_with(first, &mode, &[("pick", arguments.clone())]).await,
                    Err(error) => Err(anyhow::anyhow!("{error:#}")),
                };
                let line = format!("{name}, {}, {arguments} of {parameters}: {}", mode.label,
                    result.as_ref().map_or_else(|error| format!("{error:#}"), |()| "allowed".into()));
                let refused = line.contains(NO_GRAMMAR) || line.contains("the grammar refuses") || line.contains("refused:");
                if !wanted {
                    // Without `strict` only Qwen4's grammar knows the schema; Hy4's knows an argument's form, not its values.
                    // Read as another value, such as the text "false", it is one the schema admits.
                    if !refused && !line.contains("arrives as") && (strict || json_text) && !values_unknown { failures.push(line); }
                    continue;
                }
                if result.is_ok() { continue; }
                let value = &arguments["k"];
                // DeepSeek's grammar escapes blanks and quotes in a name, which its parser reads back.
                let escaped_name = escapes_names && refused && parameters["properties"].as_object()
                    .is_some_and(|names| names.keys().any(|name| name.contains([' ', '"', '\t'])));
                let hard = hard_texts().iter().any(|text| *value == *text || *value == json!([text]));
                // An odd parameter name may refuse the request as well.
                let odd_name = parameters["properties"].get("k").is_none();
                let allowed = line.contains(NO_GRAMMAR) || (odd_name && line.contains("refused:")) || (hard && (refused || line.contains("comes back as"))) || arguments.to_string().contains("<|")
                    || escaped_name || (json_text && value.as_str().is_some_and(|text| text.starts_with('"')))
                    // Qwen4's grammar keeps text with a complex pattern or a format, or with a limit beside another type, in quotes.
                    || (json_text && refused && value.is_string() && (["pattern", "format"].iter().any(|key| parameters["properties"]["k"].get(key).is_some())
                        || parameters["properties"]["k"]["anyOf"][0].get("maxLength").is_some()))
                    || (untyped_text && (arguments.to_string().contains("null") || parameters["properties"]["k"]["items"] == json!({})
                        || parameters["properties"]["k"]["additionalProperties"] == true));
                if allowed { let _ = writeln!(notes, "  note {line}"); } else { failures.push(line); }
            }
        }
    }
    for (mode, _) in offered.iter().filter(|(mode, _)| mode.body["tool_choice"] == "required"
        && mode.body["tools"][0]["function"]["strict"] == true) {
        let (named, any, auto) = (json!({"type": "tool", "name": "get_weather"}), json!({"type": "any"}), json!({"type": "auto"}));
        for (first, second) in [(&named, &auto), (&auto, &named), (&any, &auto), (&auto, &any)] {
            if let Err(error) = family.check_loaded(mode, first.clone(), second.clone()).await {
                failures.push(format!("{name}, {}, loaded tool, {first} then {second}: {error:#}", mode.label));
            }
        }
    }
    for (mode, _) in offered.iter().filter(|(mode, _)| mode.body["tool_choice"] == "required") {
        let named = json!({"type": "function", "function": {"name": "get_weather"}});
        let (required, auto) = (json!("required"), json!("auto"));
        for (first, second) in [(&named, &auto), (&auto, &named), (&required, &auto), (&auto, &required)] {
            if let Err(error) = family.check_choices(mode, first, second).await {
                failures.push(format!("{name}, {}, {first} then {second}: {error:#}", mode.label));
            }
        }
    }
    let _ = writeln!(notes, "{}: {} failures", family.name, failures.len());
    for failure in &failures { let _ = writeln!(notes, "  FAILED {failure}"); }
    Ok((kind, notes, failures))
}

#[test]
fn forced_calls_come_back_as_written() -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let home = hf_home()?;
    let only = std::env::var("FORCED_CALLS_ONLY").ok();
    let (mut seen, mut tasks, mut unreadable) = (BTreeSet::new(), Vec::new(), false);
    for (name, revision) in checkpoints()? {
        if only.as_ref().is_some_and(|only| !only.split(',').any(|part| name.contains(part))) { continue; }
        let snapshots = home.join(format!("hub/models--{}/snapshots", name.replace('/', "--")));
        let root = match revision {
            Some(revision) => Some(snapshots.join(revision)).filter(|root| root.exists()),
            None => std::fs::read_dir(&snapshots).ok().and_then(|mut entries| entries.next()?.ok()).map(|e| e.path()),
        };
        let Some(root) = root else { println!("{name}: not installed, skipped"); continue };
        if let Err(error) = readable(&root) { println!("{name}: {error}, skipped"); unreadable = true; continue; }
        let config = ["config.json", "params.json"].iter().find_map(|file| std::fs::read(root.join(file)).ok()).context("no config")?;
        let config: Value = serde_json::from_slice(&config)?;
        let model_type = config["model_type"].as_str().unwrap_or("nemochonk").to_owned();
        if !seen.insert((model_type.clone(), template(&root)?)) { continue; }
        tasks.push((name, root, config, model_type));
    }
    // Load the shared grammar library once on the main thread before fanning out.
    let library = &*LIBRARY;
    // Each checkpoint owns an isolated Family + XGrammar CompilerHandle (4 internal compiler
    // threads), so bounded work-stealing eliminates the ~8m single-thread tail while keeping
    // total CPU concurrency polite alongside sibling nextest workers.
    let workers = tasks.len().min(
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).div_ceil(10).clamp(2, 6),
    ).max(1);
    let next = AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Option<Result<(&'static str, String, Vec<String>)>>>> =
        (0..tasks.len()).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()
                    .expect("forced_calls tokio runtime");
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some((name, root, config, model_type)) = tasks.get(idx) else { break };
                    let outcome = rt.block_on(check_checkpoint(library, name, root, config, model_type));
                    *results[idx].lock().unwrap() = Some(outcome);
                }
            });
        }
    });
    let (mut covered, mut failures) = (BTreeSet::new(), Vec::new());
    for slot in results {
        let (kind, notes, found) = slot.into_inner().unwrap().expect("checkpoint ran")?;
        print!("{notes}");
        covered.insert(kind);
        failures.extend(found);
    }
    let missing: Vec<_> = ENCODINGS.iter().filter(|name| !covered.contains(*name)).collect();
    if !missing.is_empty() { println!("not checked: {missing:?}"); }
    ensure!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    ensure!(only.is_some() || unreadable || missing.is_empty(), "no installed checkpoint for {missing:?}");
    Ok(())
}
