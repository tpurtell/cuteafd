use super::*;
use crate::openai::{build, ModelEncoding, ModelProfile, NativeLimits};
use deepseek_recipe::stream::OutputChunk;
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::json;
use std::sync::Arc;
use super::super::glm5::{GlmOutputParser, GlmParserOptions, GlmStop};

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/goldens.json")).unwrap()
}

pub(crate) fn encoding() -> LingEncoding {
    with_template(include_str!("fixtures/chat_template.jinja"))
}

fn with_template(template: &str) -> LingEncoding {
    let source = fixture();
    let id = |name: &str| source["markers"][name]["id"].as_u64().unwrap() as u32;
    LingEncoding::new(template.to_owned(),
        LingTokenIds { eos: vec![id("<|endoftext|>"), id("<|role_end|>")],
            think_close: id("</think>"), tool_call: [id("<tool_call>"), id("</tool_call>")],
            turn_markers: TURN_MARKERS.iter().map(|(name, _)| id(name)).collect() },
        &source["generation"]).unwrap()
}

fn options(thinking: bool, names: Vec<String>) -> GlmPromptOptions {
    GlmPromptOptions { thinking, reasoning_effort: None, tool_names: names,
        response_format: None }
}

fn compare_goldens(encoding: &LingEncoding) {
    compare_cases(encoding, fixture());
}

fn compare_cases(encoding: &LingEncoding, archive: Value) {
    for case in archive["cases"].as_array().unwrap() {
        let mut body = case["kwargs"].clone();
        body["messages"] = case["messages"].clone();
        body["tools"] = case["tools"].clone();
        // Chat API tool-call arguments arrive as a JSON string; the authentic
        // upstream Jinja oracle takes their decoded object.
        for message in body["messages"].as_array_mut().unwrap() {
            if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for call in calls { call["function"]["arguments"] = json!(call["function"]["arguments"].to_string()); }
            }
        }
        let names = body["tools"].as_array().unwrap().iter()
            .map(|tool| tool["function"]["name"].as_str().unwrap().to_owned()).collect();
        let thinking = super::super::glm5::resolve_thinking(&body).unwrap();
        assert_eq!(encoding.render(&body, &options(thinking, names)).unwrap(),
            case["prompt"].as_str().unwrap(), "{}", case["name"]);
    }
}

#[test]
fn authentic_standalone_jinja_matches_minijinja() {
    compare_goldens(&encoding());
}

#[test]
fn defaults_and_client_overrides_stay_ling_only() {
    let profile = ModelProfile::new("ling-test", ModelEncoding::Ling3(Arc::new(encoding())));
    let mut body = json!({"model":"ling-test","messages":[{"role":"user","content":"Hello"}]});
    let built = build(&profile, NativeLimits::default(), &Default::default(), body.clone()).unwrap();
    assert!(built.prompt.ends_with("<role>ASSISTANT</role>\n<think>"));
    assert_eq!(built.sampling.temperature(), 1.);
    assert_eq!(built.sampling.top_p(), 0.95);
    assert_eq!(built.sampling.top_k(), Some(20));
    assert!(built.stop_token_ids.contains(&156892));
    assert!(built.stop_token_ids.contains(&156895));
    assert!(built.stop_token_ids.contains(&156896)); // tools disabled
    body["chat_template_kwargs"] = json!({"enable_thinking":false,"preserve_thinking":false});
    body["temperature"] = json!(0.);
    body["top_p"] = json!(1.);
    body["top_k"] = json!(0);
    let built = build(&profile, Default::default(), &Default::default(), body.clone()).unwrap();
    assert!(built.prompt.ends_with("<role>ASSISTANT</role>\n<think></think>"));
    assert_eq!(built.sampling.temperature(), 0.);
    assert_eq!(built.sampling.top_p(), 1.);
    assert_eq!(built.sampling.top_k(), None);
    body["chat_template_kwargs"]["preserve_thinking"] = json!("not-bool");
    assert!(build(&profile, Default::default(), &Default::default(), body).is_err());
}

#[test]
fn xml_implicit_think_close_is_chunk_invariant_and_schema_typed() {
    let tools = vec![ToolDefinition { name: "lookup".into(), description: None, strict: None,
        parameters: json!({"type":"object","properties":{
            "query":{"type":"string"}, "limit":{"type":"integer"}, "exact":{"type":"boolean"},
            "tags":{"type":"array"}
        }}) }];
    let output = "Need lookup.<tool_call>lookup\n<arg_key>query</arg_key>\n<arg_value>123 中文 \"raw\"</arg_value>\n<arg_key>limit</arg_key>\n<arg_value>2</arg_value>\n<arg_key>exact</arg_key>\n<arg_value>true</arg_value>\n<arg_key>tags</arg_key>\n<arg_value>[\"x\",\"y\"]</arg_value>\n</tool_call><|role_end|>not assistant";
    for stream in [false, true] {
        for (index, _) in output.char_indices() {
            let mut parser = GlmOutputParser::with_stream_args(GlmParserOptions { thinking: true,
                tools: Some(tools.clone()), ..Default::default() }, stream).with_ling_roles();
            let chunks: Vec<_> = parser.push(&output[..index]).into_iter()
                .chain(parser.push(&output[index..])).chain(parser.finish()).collect();
            let mut reasoning = String::new();
            let mut name = None;
            let mut starts = 0;
            let mut arguments = String::new();
            for chunk in chunks {
                match chunk {
                    OutputChunk::Reasoning { content } => reasoning.push_str(&content),
                    OutputChunk::ToolCallBegin => starts += 1,
                    OutputChunk::ToolCall { tool_name, arguments: first } => { name = Some(tool_name); arguments.push_str(&first); }
                    OutputChunk::ToolArgumentsDelta { content } => arguments.push_str(&content),
                    other => panic!("unexpected chunk at split {index}: {other:?}"),
                }
            }
            assert_eq!(starts, usize::from(stream));
            assert_eq!(reasoning, "Need lookup.");
            assert_eq!(name.as_deref(), Some("lookup"));
            assert_eq!(serde_json::from_str::<Value>(&arguments).unwrap(), json!({
                "query":"123 中文 \"raw\"","limit":2,"exact":true,"tags":["x","y"]}));
            assert_eq!(parser.stop(), Some(&GlmStop::Marker("<|role_end|>".into())));
        }
    }
}

#[test]
fn explicit_reasoning_and_role_stops_remain_separate_from_content() {
    for (thinking, text) in [(true, "private plan</think>Answer<role>HUMAN"), (false, "Answer<|role_end|>extra")] {
        let mut parser = GlmOutputParser::new(GlmParserOptions { thinking, ..Default::default() }).with_ling_roles();
        let mut chunks = Vec::new();
        for c in text.chars() { chunks.extend(parser.push(&c.to_string())); }
        chunks.extend(parser.finish());
        let (mut reasoning, mut answer) = (String::new(), String::new());
        for chunk in chunks {
            match chunk {
                OutputChunk::Reasoning { content } => reasoning.push_str(&content),
                OutputChunk::Raw { content } => answer.push_str(&content),
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(reasoning, if thinking { "private plan" } else { "" });
        assert_eq!(answer, "Answer");
    }
}

#[test]
fn structured_and_assisted_calls_cannot_bypass_reasoning_boundary() {
    let profile = ModelProfile::new("ling-test", ModelEncoding::Ling3(Arc::new(encoding())));
    let body = json!({"model":"ling-test","messages":[{"role":"user","content":"Look up Taipei"}],
        "tools":[{"type":"function","function":{"name":"lookup","strict":true,"parameters":{
            "type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}],
        "tool_choice":"required"});
    let built = build(&profile, Default::default(), &Default::default(), body.clone()).unwrap();
    assert!(!built.stop_token_ids.contains(&156896));
    let grammar: Value = serde_json::from_str(&built.constraint.unwrap().0).unwrap();
    assert_eq!(grammar["format"]["elements"][0]["excludes"], json!([
        "</think>", "<|endoftext|>", "<|role_end|>", "<|startoftext|>", "<role>", "</role>",
        "<tool_response>", "</tool_response>", "<tool_call>"]));
    assert_eq!(grammar["format"]["elements"][1]["type"], "or");
    assert!(grammar.to_string().contains("\"style\":\"ling\""));
    let mut disabled = body.clone();
    disabled["tool_choice"] = json!("none");
    disabled["messages"][0]["content"] = json!("Reply in JSON.");
    disabled["response_format"] = json!({"type":"json_object"});
    let built = build(&profile, Default::default(), &Default::default(), disabled).unwrap();
    assert!(!built.prompt.contains("<tools>"));
    assert!(built.stop_token_ids.contains(&156896));
    let grammar: Value = serde_json::from_str(&built.constraint.unwrap().0).unwrap();
    let excludes = grammar["format"]["elements"][0]["excludes"].as_array().unwrap();
    assert!(excludes.contains(&json!("<tool_call>")) && excludes.contains(&json!("</tool_call>")));
}

#[test]
#[ignore = "requires pinned installed authentic Ling snapshot (CUTEAFD_LING_SNAPSHOT)"]
fn installed_snapshot_binds_tokens_template_and_literals() {
    let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_LING_SNAPSHOT").unwrap());
    let encoding = LingEncoding::from_snapshot(&snapshot).unwrap();
    assert_eq!(encoding.tokens(), super::tests::encoding().tokens());
    compare_goldens(&encoding);
    let profile = ModelProfile::new("ling-test", ModelEncoding::Ling3(Arc::new(encoding))).with_tokenizer(&snapshot).unwrap();
    let body = json!({"model":"ling-test","messages":[{"role":"user","content":"Literal <role> <|role_end|> text."}]});
    let built = build(&profile, Default::default(), &Default::default(), body).unwrap();
    assert!(!built.literal_spans.is_empty());
    assert!(built.prompt.contains("Literal <role> <|role_end|> text."));
}

#[test]
fn archived_container_xml_keeps_reasoning_and_terminal_deltas_separate() {
    let archive = fixture();
    let case = archive["cases"].as_array().unwrap().iter().find(|c| c["name"] == "tool_history").unwrap();
    let prompt = case["prompt"].as_str().unwrap();
    let xml = &prompt[prompt.rfind("<tool_call>").unwrap()..];
    let xml = &xml[..xml.find("</tool_call>").unwrap() + "</tool_call>".len()];
    let reason = case["messages"][1]["reasoning_content"].as_str().unwrap();
    let original = &case["messages"][1]["tool_calls"][0]["function"]["arguments"];
    let mut expected = original.clone();
    // Include a literal backslash, escaped quotes and a complete nested
    // invocation. Only the outer close can commit this argument.
    expected["tags"] = json!([original["tags"], {"quoted":xml, "escaped":xml.to_string() + "\\"}]);
    let call = xml.replace(r#"["x", "y"]"#, &expected["tags"].to_string());
    check_container_splits(case, reason, &call, &expected, r#"中文 \""#);

    // An invalid JSON escape falls back to the full raw value. The quote
    // directly after the embedded tag must still close the nested string.
    let malformed = r#"["\</arg_value>"]"#;
    expected["tags"] = json!(malformed);
    let call = xml.replace(r#"["x", "y"]"#, malformed);
    check_container_splits(case, reason, &call, &expected, r#"\</arg_val"#);
}

#[test]
fn mixed_xml_distinguishes_literal_text_from_json_at_every_split() {
    let array = json!({"type":"array","items":{"type":"string"}});
    for (text, raw, expected, cut) in [
        (json!({"const":"x"}), r#"["</arg_value>"]"#, json!(["</arg_value>"]), "</arg_val"),
        (json!({"const":"x"}), "x", json!("x"), "<arg_value>x"),
        (json!({"type":"string"}), r#"["unfinished"#, json!(r#"["unfinished"#), "unfinished"),
        (json!({"type":"string"}), r#"{"unfinished"#, json!(r#"{"unfinished"#), "unfinished"),
        (json!({"enum":["x", " [\""]}), " [\"", json!(" [\""), "<arg_value> ["),
    ] {
        let schema = json!({"anyOf":[text, array]});
        let case = json!({"tools":[{"function":{"parameters":{"type":"object","properties":{"tags":schema}}}}]});
        let call = format!("<tool_call>lookup\n<arg_key>tags</arg_key>\n<arg_value>{raw}</arg_value>\n</tool_call>");
        check_container_splits(&case, "Lookup.", &call, &json!({"tags":expected}), cut);
    }
}

fn check_container_splits(case: &Value, reason: &str, call: &str, expected: &Value, nested_cut: &str) {
    let tool = ToolDefinition { name: "lookup".into(), description: None, strict: None,
        parameters: case["tools"][0]["function"]["parameters"].clone() };
    for stream in [false, true] {
        for close in ["", "</think>"] {
            let start = format!("{reason}{close}");
            let wire = format!("{start}{call}<|role_end|>");
            let cuts = [
                wire.len(),
                start.len() + call.find(nested_cut).unwrap() + nested_cut.len(),
                start.len() + call.rfind("</arg_val").unwrap() + "</arg_val".len(),
                start.len() + call.rfind("</tool_ca").unwrap() + "</tool_ca".len(),
            ];
            for end in cuts {
                let text = &wire[..end];
                for split in text.char_indices().map(|(i, _)| i).chain([end]) {
                    let mut parser = GlmOutputParser::with_stream_args(GlmParserOptions {
                        thinking: true, tools: Some(vec![tool.clone()]), ..Default::default()
                    }, stream).with_ling_roles();
                    let mut chunks = parser.push(&text[..split]);
                    chunks.extend(parser.push(&text[split..]));
                    chunks.extend(parser.finish());
                    assert!(parser.finish().is_empty() && parser.push(&wire[end..]).is_empty());
                    let (mut thought, mut prose, mut args) = (String::new(), String::new(), String::new());
                    let (mut begins, mut calls) = (0, 0);
                    for chunk in chunks {
                        match chunk {
                            OutputChunk::Reasoning { content } => thought.push_str(&content),
                            OutputChunk::Raw { content } => prose.push_str(&content),
                            OutputChunk::ToolCallBegin => begins += 1,
                            OutputChunk::ToolCall { tool_name, arguments } => {
                                assert_eq!(tool_name, "lookup");
                                calls += 1;
                                args.push_str(&arguments);
                            }
                            OutputChunk::ToolArgumentsDelta { content } => args.push_str(&content),
                            other => panic!("unexpected {other:?}"),
                        }
                    }
                    assert_eq!(thought, reason);
                    assert_eq!(begins, usize::from(stream));
                    assert_eq!(calls, parser.tool_calls());
                    if end == wire.len() {
                        assert_eq!(parser.stop(), Some(&GlmStop::Marker("<|role_end|>".into())));
                        assert_eq!(calls, 1);
                        assert_eq!(args, expected.to_string());
                        assert!(prose.is_empty());
                    } else if stream {
                        // Already-sent deltas cannot be withdrawn. They
                        // must remain an incomplete prefix, never valid JSON.
                        assert_eq!(calls, 1);
                        assert!(prose.is_empty() && expected.to_string().starts_with(&args));
                        assert!(serde_json::from_str::<Value>(&args).is_err());
                    } else {
                        assert_eq!(calls, 0);
                        assert!(args.is_empty());
                        assert_eq!(prose, &text[start.len()..]);
                    }
                }
            }
        }
    }
}

#[test]
fn stop_policy_continues_past_ling_role_and_eos_markers() {
    let ignore = cuteafd_core::StopPolicy { ignore_eos: true, min_tokens: 0 };
    let mut parser = GlmOutputParser::new(GlmParserOptions {
        thinking: false,
        tools: None,
        stop_sequences: vec![],
        id: "ling".into(),
    })
    .with_ling_roles()
    .with_stop_policy(ignore);
    let mut chunks = parser.push("alpha<|role_end|><role>USER</role>beta<|endoftext|>gamma");
    chunks.extend(parser.finish());
    assert_eq!(parser.stop(), None);
    let content: String = chunks
        .iter()
        .filter_map(|c| match c {
            OutputChunk::Raw { content } => Some(content.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(content, "alphaUSERbetagamma");
}

#[test]
fn ling33_parallel_tool_responses_match_transformers() {
    let encoding = with_template(include_str!("fixtures/ling33.jinja"));
    compare_goldens(&encoding);
    compare_cases(&encoding, serde_json::from_str(include_str!("fixtures/ling33.json")).unwrap());
}

#[tokio::test]
async fn ling33_gateway_routes_render_native_turns() -> Result<()> {
    use crate::{gateway::ModelMap, openai::{self, GatewayMount}};
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;

    let model = "inclusionAI/Ling-3.3-flash";
    let encoding = with_template(include_str!("fixtures/ling33.jinja"));
    let mut profile = ModelProfile::new(model, ModelEncoding::Ling3(Arc::new(encoding)));
    profile.gateway = Some(Arc::new(GatewayMount {
        models: ModelMap::official_names(profile.id.clone()), snapshot: None, search: None,
        transcriber: None, synthesizer: None, gate: None, origins: Default::default(),
    }));
    let limits = NativeLimits::default();
    assert_eq!(limits.output_for_prompt(1_048_575, 16)?, 1);
    assert!(limits.output_for_prompt(1_048_576, 16).is_err());
    assert!(limits.output_for_prompt(1_048_577, 16).is_err());
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let app = openai::router_for_model(tx, limits, Arc::new(std::sync::Mutex::new(Value::Null)),
        std::time::Duration::from_secs(10), openai::ConsoleHub::disabled(), profile);
    let messages = json!({"model":model,"max_tokens":16,"messages":[
        {"role":"user","content":"Compare"},
        {"role":"assistant","content":[
            {"type":"tool_use","id":"a","name":"get","input":{"n":0}},
            {"type":"tool_use","id":"b","name":"get","input":{"n":1}}]},
        {"role":"user","content":[
            {"type":"tool_result","tool_use_id":"b","content":"second result"},
            {"type":"tool_result","tool_use_id":"a","content":"first result"}]}]});
    let responses = json!({"model":model,"store":false,"input":"Compare","max_output_tokens":16,
        "tools":[{"type":"function","name":"get","strict":true,"parameters":{"type":"object",
            "properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false}}],
        "tool_choice":{"type":"function","name":"get"}});
    for (path, body) in [("/v1/messages", messages), ("/v1/responses", responses)] {
        let mut task = tokio::spawn(app.clone().oneshot(Request::post(path).header("content-type","application/json")
            .body(Body::from(body.to_string()))?));
        let request = tokio::select! {
            request = rx.recv() => request.context("no request")?,
            reply = &mut task => {
                let reply = reply??;
                anyhow::bail!("{path}: {}", String::from_utf8_lossy(&axum::body::to_bytes(reply.into_body(), 65536).await?));
            }
        };
        task.abort();
        assert!(request.prompt.contains("<role>HUMAN</role>Compare"));
        if path == "/v1/messages" {
            assert!(request.prompt.find("first result").unwrap() < request.prompt.find("second result").unwrap());
        } else {
            assert!(request.constraint.unwrap().0.contains("\"style\":\"ling\""));
        }
    }
    // A plain HTTP GET must reach the WebSocket upgrade extractor.
    let reply = app.oneshot(Request::get("/v1/realtime").body(Body::empty())?).await?;
    assert_eq!(reply.status(), axum::http::StatusCode::BAD_REQUEST);
    Ok(())
}

#[test]
fn ling33_video_url_preserves_the_native_video_placeholder() {
    let encoding = with_template(include_str!("fixtures/ling33.jinja"));
    let render = |part: Value| encoding.render(&json!({"messages":[{"role":"user","content":[part]}]}),
        &options(false, vec![])).unwrap();
    let prompt = render(json!({"type":"video_url","video_url":{"url":"file.mp4"}}));
    assert_eq!(prompt, render(json!({"type":"video"})));
    assert_eq!(prompt.matches("<|video_start|><|video_pad|><|video_end|>").count(), 1);
}

#[test]
fn ling33_video_requires_loaded_opt_in_and_one_unmixed_source() -> Result<()> {
    use crate::openai::media::{ImageUrlFetch, MediaPreparer};
    use cuteafd_loader_io::media::{EncoderId, ImageFamily, ProcessorConfig};
    let encoding = with_template(include_str!("fixtures/ling33.jinja"));
    let profile = ModelProfile::new("ling33", ModelEncoding::Ling3(Arc::new(encoding)))
        .with_loaded_vision(Arc::new(MediaPreparer::new(ProcessorConfig::for_family(ImageFamily::LingStill),
            EncoderId([1; 32]), ImageUrlFetch::Off, 1)?));
    let video = json!({"type":"video_url","video_url":{"url":"https://example.com/clip.mp4"}});
    let body = |content: Value| json!({"model":"ling33","messages":[{"role":"user","content":content}]});
    let request = |p: &ModelProfile, parts| build(p, Default::default(), &Default::default(), body(parts));
    assert!(request(&profile, json!([video])).is_err());
    let profile = profile.with_ling_video(|_, _, _| unreachable!("build does not decode media"))?;
    let built = request(&profile, json!([video, {"type":"text","text":"Describe."}]))
        .map_err(|e| anyhow::anyhow!(e.message))?;
    assert_eq!(built.work.videos, [0]);
    assert!(built.prompt.contains("<|video_start|><|video_pad|><|video_end|>"));
    for second in [video.clone(), json!({"type":"image_url","image_url":{"url":"https://example.com/photo.jpg"}})] {
        assert!(request(&profile, json!([video, second])).is_err());
    }
    Ok(())
}
