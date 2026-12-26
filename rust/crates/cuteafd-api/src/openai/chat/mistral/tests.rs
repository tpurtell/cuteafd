use super::{fixtures::{encoding, GOLDENS}, *};
use crate::openai::chat::glm5::processor::TextParser;
use deepseek_recipe::stream::OutputChunk;
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::{json, Value};

fn options(body: &Value) -> MistralPromptOptions {
    MistralPromptOptions { tool_names: body["tools"].as_array().into_iter().flatten()
        .map(|tool| tool["function"]["name"].as_str().unwrap().to_owned()).collect(),
        response_format: body.get("response_format").cloned() }
}

#[test]
fn own_template_matches_transformers_and_mistral_common_goldens() {
    let goldens: Vec<Value> = serde_json::from_str(GOLDENS).unwrap();
    assert!(goldens.len() >= 12 && goldens.iter().filter(|c| c["name"].as_str().unwrap().contains("image")).count() == 3);
    for case in goldens {
        let body = &case["request"];
        assert_eq!(encoding().render(body, &options(body)).unwrap(), case["expected"].as_str().unwrap(), "{}", case["name"]);
    }
}

#[test]
fn reasoning_only_retained_turn_obeys_official_v15_nonempty_constraint() {
    let mut body = json!({"messages": [{"role": "user", "content": "Reply OK"},
        {"role": "assistant", "content": ""}, {"role": "user", "content": "Next"}]});
    // mistral_common 1.13.1 InstructTokenizerV15 rejects the same empty turn.
    assert!(encoding().render(&body, &options(&body)).unwrap_err().contains("Assistant message must have"));
    body["messages"][1]["reasoning_content"] = json!("Let me check");
    assert_eq!(encoding().render(&body, &options(&body)).unwrap(),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Reply OK[/INST][THINK]Let me check[/THINK]</s>[INST]Next[/INST]");
}

#[test]
#[ignore = "manual archive check, install retired mistralai/Mistral-Large-4-1T-A52B@f12dabdc"]
fn served_snapshot_is_recognized_and_matches_the_fixture_when_present() {
    let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required")).join("hub/models--mistralai--Mistral-Large-4-1T-A52B/snapshots/f12dabdc0c1e99e7f7924461a6f308859b05af4d");
    assert!(snapshot.exists(), "required installed snapshot missing: {}", snapshot.display());
    assert!(MistralEncoding::recognizes(&snapshot).unwrap());
    assert_eq!(std::fs::read_to_string(snapshot.join("chat_template.jinja")).unwrap(), fixtures::TEMPLATE);
    assert_eq!(MistralEncoding::from_snapshot(&snapshot).unwrap().tokens(), encoding().tokens());
}

#[test]
fn synthetic_mistral_large4_snapshot_matches_fixture_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let controls = [
        (1, "<s>"), (2, "</s>"), (3, "[INST]"), (4, "[/INST]"), (5, "[AVAILABLE_TOOLS]"),
        (6, "[/AVAILABLE_TOOLS]"), (7, "[TOOL_RESULTS]"), (8, "[/TOOL_RESULTS]"), (9, "[TOOL_CALLS]"),
        (17, "[SYSTEM_PROMPT]"), (18, "[/SYSTEM_PROMPT]"), (32, "[ARGS]"),
        (34, "[THINK]"), (35, "[/THINK]"), (36, "[MODEL_SETTINGS]"), (37, "[/MODEL_SETTINGS]"),
    ];
    std::fs::write(dir.path().join("chat_template.jinja"), fixtures::TEMPLATE).unwrap();
    std::fs::write(dir.path().join("tokenizer_config.json"),
        json!({"bos_token": "<s>", "eos_token": "</s>"}).to_string()).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), json!({"added_tokens": controls.into_iter()
        .map(|(id, content)| json!({"id": id, "content": content, "special": true})).collect::<Vec<_>>()}).to_string()).unwrap();
    assert!(MistralEncoding::recognizes(dir.path()).unwrap());
    assert_eq!(MistralEncoding::from_snapshot(dir.path()).unwrap().tokens(), encoding().tokens());
}

#[test]
fn recognition_reads_the_checkpoint_not_a_family_switch() {
    let dir = tempfile::tempdir().unwrap();
    let added = |names: &[&str]| json!({"added_tokens": names.iter().enumerate()
        .map(|(id, name)| json!({"id": id, "content": name, "special": true})).collect::<Vec<_>>()});
    std::fs::write(dir.path().join("chat_template.jinja"), fixtures::TEMPLATE).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), added(&["<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]",
        "[ARGS]", "[THINK]", "[/THINK]"]).to_string()).unwrap();
    assert!(MistralEncoding::recognizes(dir.path()).unwrap());
    // A GLM-style tokenizer under the same template is not this contract.
    std::fs::write(dir.path().join("tokenizer.json"), added(&["<think>", "</think>", "<tool_call>"]).to_string()).unwrap();
    assert!(!MistralEncoding::recognizes(dir.path()).unwrap());
    // Nor is a Mistral tokenizer whose template never emits the call grammar.
    std::fs::write(dir.path().join("tokenizer.json"), added(&["[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]",
        "[THINK]", "[/THINK]"]).to_string()).unwrap();
    std::fs::write(dir.path().join("chat_template.jinja"), "{{ bos_token }}[INST]{{ messages[0].content }}[/INST]").unwrap();
    assert!(!MistralEncoding::recognizes(dir.path()).unwrap());
}

#[test]
fn effort_and_stops_follow_the_checkpoint_contract() {
    let tokens = encoding();
    assert!(!tokens.supports_thinking_off());
    let body = json!({"messages": [{"role": "user", "content": "Hi"}]});
    assert_eq!(tokens.render(&body, &options(&body)).unwrap(),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]");
    let mut low = body.clone();
    low["chat_template_kwargs"] = json!({"reasoning_effort": "LOW"});
    assert!(tokens.render(&low, &options(&low)).unwrap().contains("\"reasoning_effort\": \"low\""));
    for extra in [json!({"enable_thinking": false}), json!({"thinking": {"type": "disabled"}}),
        json!({"reasoning_effort": "none"}), json!({"reasoning_effort": "minimal"}), json!({"reasoning_effort": "max"}),
        json!({"chat_template_kwargs": {"thinking": false}})] {
        let mut request = body.clone();
        request.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        assert!(tokens.render(&request, &options(&request)).is_err(), "{extra}");
    }
    let without = tokens.stop_token_ids(false);
    let with = tokens.stop_token_ids(true);
    for id in [2, 3, 4, 7, 17, 36] { assert!(without.contains(&id) && with.contains(&id), "{id}"); }
    assert!(without.contains(&9) && without.contains(&32));
    assert!(!with.contains(&9) && !with.contains(&32) && !with.contains(&34) && !with.contains(&35));
}

fn weather() -> ToolDefinition {
    ToolDefinition { name: "get_weather".into(), description: None, strict: None,
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}) }
}

fn run(text: &str, tools: bool, split: usize) -> (String, String, Vec<(String, String)>, usize) {
    let mut parser = MistralOutputParser::new(MistralParserOptions {
        tools: tools.then(|| vec![weather()]), stop_sequences: Vec::new() });
    let mut chunks = parser.push(&text[..split]);
    chunks.extend(parser.push(&text[split..]));
    chunks.extend(parser.finish());
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    for chunk in chunks {
        match chunk {
            OutputChunk::Reasoning { content: text } => reasoning.push_str(&text),
            OutputChunk::Raw { content: text } => content.push_str(&text),
            OutputChunk::ToolCall { tool_name, arguments } => calls.push((tool_name, arguments)),
            OutputChunk::ToolArgumentsDelta { content: text } => calls.last_mut().unwrap().1.push_str(&text),
            OutputChunk::ToolCallBegin => {}
            other => panic!("unexpected {other:?}"),
        }
    }
    (reasoning, content, calls, parser.tool_calls())
}

fn splits(text: &str) -> impl Iterator<Item = usize> + '_ {
    text.char_indices().map(|(index, _)| index).chain([text.len()])
}

#[test]
fn reasoning_content_and_calls_are_independent_of_chunking() {
    let text = "[THINK]Need é weather.[/THINK]Checking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"台北\", \"n\": [1, {\"a\": \"}\"}]}[TOOL_CALLS]get_weather[ARGS]{}";
    for split in splits(text) {
        let (reasoning, content, calls, count) = run(text, true, split);
        assert_eq!(reasoning, "Need é weather.");
        assert_eq!(content, "Checking.");
        assert_eq!(calls, [("get_weather".into(), "{\"city\": \"台北\", \"n\": [1, {\"a\": \"}\"}]}".into()),
            ("get_weather".into(), "{}".into())], "split {split}");
        assert_eq!(count, 2);
    }
}

#[test]
fn answers_without_thinking_start_as_content() {
    for split in splits("Just 4.") {
        let (reasoning, content, calls, _) = run("Just 4.", true, split);
        assert_eq!((reasoning.as_str(), content.as_str(), calls.len()), ("", "Just 4.", 0));
    }
}

#[test]
fn unreadable_calls_return_as_content_and_never_count() {
    for (text, expected) in [
        ("A [TOOL_CALLS]get_weather{\"city\": 1}", "A [TOOL_CALLS]get_weather{\"city\": 1}"),
        ("A [TOOL_CALLS][ARGS]{}", "A [TOOL_CALLS][ARGS]{}"),
        ("A [TOOL_CALLS]get_weather[ARGS]not json", "A [TOOL_CALLS]get_weather[ARGS]not json"),
        ("A [TOOL_CALLS]get_weather[ARGS]{\"city\": \"x\"", "A [TOOL_CALLS]get_weather[ARGS]{\"city\": \"x\""),
        ("A [TOOL_CALLS]get_weather[ARGS][1]", "A [TOOL_CALLS]get_weather[ARGS][1]"),
    ] {
        for split in splits(text) {
            let (_, content, calls, count) = run(text, true, split);
            assert_eq!((content.as_str(), calls.len(), count), (expected, 0, 0), "{text} @ {split}");
        }
    }
}

#[test]
fn undeclared_tools_and_turn_markers_end_the_output() {
    let mut parser = MistralOutputParser::new(MistralParserOptions { tools: None, stop_sequences: vec!["STOP".into()] });
    let chunks = parser.push("Answer[TOOL_CALLS]get_weather[ARGS]{}");
    assert!(matches!(parser.stop(), Some(crate::openai::chat::glm5::parser::GlmStop::Marker(m)) if m == TOOL_CALLS));
    assert!(matches!(&chunks[..], [OutputChunk::Raw { content }] if content == "Answer"));
    let mut parser = MistralOutputParser::new(MistralParserOptions { tools: Some(vec![weather()]), stop_sequences: vec!["STOP".into()] });
    let chunks = parser.push("[THINK]no STOP here[/THINK]ok STOP more");
    assert!(matches!(parser.stop(), Some(crate::openai::chat::glm5::parser::GlmStop::Sequence(s)) if s == "STOP"));
    assert_eq!(chunks.iter().filter(|c| matches!(c, OutputChunk::Raw { .. })).count(), 1);
}

#[test]
fn text_after_a_parsed_call_is_dropped() {
    let text = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"x\"} trailing words";
    for split in splits(text) {
        let (_, content, calls, count) = run(text, true, split);
        assert_eq!((content.as_str(), calls.len(), count), ("", 1, 1), "{split}");
    }
}

// ------------------------------------------------------- streamed args

mod streamed_args {
    use super::*;

    /// The assembled arguments of a parse: the `ToolCall` opener's bytes plus
    /// every `ToolArgumentsDelta`, exactly as a client concatenates them.
    fn assembled(chunks: &[OutputChunk]) -> String {
        let mut text = String::new();
        for chunk in chunks {
            match chunk {
                OutputChunk::ToolCall { arguments, .. } => text.push_str(arguments),
                OutputChunk::ToolArgumentsDelta { content } => text.push_str(content),
                _ => {}
            }
        }
        text
    }

    fn parse_streaming(text: &str, streaming: bool) -> (Vec<OutputChunk>, usize) {
        let mut parser = MistralOutputParser::with_stream_args(MistralParserOptions {
            tools: Some(vec![weather()]), stop_sequences: Vec::new() }, streaming);
        let mut chunks = Vec::new();
        for character in text.chars() {
            chunks.extend(parser.push(&character.to_string()));
        }
        chunks.extend(parser.finish());
        (chunks, parser.tool_calls())
    }

    /// Every two-way split, including one inside the closing brace, must stream
    /// the same bytes the hold path assembles.
    fn assert_streamed_matches_hold(shape: &str, text: &str) {
        let (hold, hold_calls) = parse_streaming(text, false);
        let (streamed, streamed_calls) = parse_streaming(text, true);
        assert_eq!((hold_calls, streamed_calls), (1, 1), "{shape}");
        assert_eq!(assembled(&streamed), assembled(&hold), "{shape}: streamed == held, byte for byte");
        for split in text.char_indices().map(|(index, _)| index).chain([text.len()]) {
            let mut parser = MistralOutputParser::with_stream_args(MistralParserOptions {
                tools: Some(vec![weather()]), stop_sequences: Vec::new() }, true);
            let mut chunks = parser.push(&text[..split]);
            chunks.extend(parser.push(&text[split..]));
            chunks.extend(parser.finish());
            assert_eq!(assembled(&chunks), assembled(&hold), "{shape}: split at {split}");
        }
        // A buffering constructor would pass every check above; prove a delta
        // actually arrives before the call closes.
        let close = text.rfind('}').expect("the object closes");
        let mut parser = MistralOutputParser::with_stream_args(MistralParserOptions {
            tools: Some(vec![weather()]), stop_sequences: Vec::new() }, true);
        let mut saw_delta_before_close = false;
        for (index, character) in text.char_indices() {
            let chunks = parser.push(&character.to_string());
            if index < close
                && chunks.iter().any(|chunk| matches!(chunk, OutputChunk::ToolArgumentsDelta { .. }))
            {
                saw_delta_before_close = true;
            }
        }
        parser.finish();
        assert!(saw_delta_before_close, "{shape}: a delta must arrive before the call closes");
    }

    #[test]
    fn arguments_stream_byte_for_byte() {
        assert_streamed_matches_hold("one call", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Taipei\"}");
    }

    /// The whitespace between `[ARGS]` and `{` is not part of the arguments in
    /// hold mode, so it must not be streamed either.
    #[test]
    fn whitespace_before_the_object_is_not_streamed() {
        let text = "[TOOL_CALLS]get_weather[ARGS]   {\"city\": \"Oslo\"}";
        assert_streamed_matches_hold("leading whitespace", text);
        let (streamed, _) = parse_streaming(text, true);
        assert_eq!(assembled(&streamed), "{\"city\": \"Oslo\"}");
    }

    #[test]
    fn a_chunk_boundary_inside_the_closing_brace_does_not_leak() {
        assert_streamed_matches_hold("split close", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"台北\"}");
    }

    /// A call cut off before its object closes is content in hold mode; the
    /// streamed call is counted and left incomplete.
    #[test]
    fn a_truncated_call_fails_the_streamed_call() {
        let text = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Oslo\"";
        let (hold, hold_calls) = parse_streaming(text, false);
        assert_eq!(hold_calls, 0);
        assert!(hold.iter().any(|chunk| matches!(chunk, OutputChunk::Raw { .. })));
        let (streamed, streamed_calls) = parse_streaming(text, true);
        assert_eq!(streamed_calls, 1);
        assert!(serde_json::from_str::<Value>(&assembled(&streamed)).is_err());
    }
}

#[test]
fn stop_policy_continues_past_mistral_tool_markers_without_tools() {
    use crate::openai::chat::glm5::TextParser;
    use deepseek_recipe::stream::OutputChunk;

    let ignore = cuteafd_core::StopPolicy { ignore_eos: true, min_tokens: 0 };
    let mut parser = MistralOutputParser::new(MistralParserOptions {
        tools: None,
        stop_sequences: vec![],
    })
    .with_stop_policy(ignore);
    let mut chunks = parser.push(&format!("alpha{TOOL_CALLS}beta{ARGS}gamma"));
    chunks.extend(parser.finish());
    assert_eq!(parser.stop(), None);
    let content: String = chunks
        .iter()
        .filter_map(|c| match c {
            OutputChunk::Raw { content } => Some(content.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(content, "alphabetagamma");
}

#[test]
fn late_system_messages_keep_their_own_tokens_and_the_cached_prefix() {
    let settings = serde_json::from_value(json!({"reasoning_effort": {"type": "enum", "accepts_none": false,
        "default": "high", "values": ["low", "high", "max"]}, "json_schema": {"type": "json_schema"}})).unwrap();
    let tekken = MistralEncoding { renderer: Renderer::Tekken(settings), tokens: encoding().tokens };
    let user = json!({"role": "user", "content": "Go"});
    let answer = json!({"role": "assistant", "content": "Done"});
    let system = |text: &str| json!({"role": "system", "content": text});
    let calls = |ids: &[&str]| json!({"role": "assistant", "content": "", "tool_calls": ids.iter()
        .map(|id| json!({"id": id, "type": "function", "function": {"name": "f", "arguments": "{}"}})).collect::<Vec<_>>()});
    let result = |id: &str| json!({"role": "tool", "tool_call_id": id, "content": id});
    for encoding in [encoding(), tekken] {
        let render = |messages: &[Value]| {
            let body = json!({"messages": messages});
            encoding.render(&body, &options(&body))
        };
        for (name, history, tail) in [
            ("user", vec![user.clone(), system("S")], "[INST]Go[/INST][SYSTEM_PROMPT]S[/SYSTEM_PROMPT]"),
            ("answer", vec![user.clone(), answer.clone(), system("S")], "Done</s>[INST][/INST][SYSTEM_PROMPT]S[/SYSTEM_PROMPT]"),
            ("tool result", vec![user.clone(), calls(&["a"]), result("a"), system("S")],
                "[TOOL_RESULTS]a[/TOOL_RESULTS][INST][/INST][SYSTEM_PROMPT]S[/SYSTEM_PROMPT]"),
            ("two in a row", vec![user.clone(), calls(&["a"]), result("a"), system("S"), system("T")],
                "[TOOL_RESULTS]a[/TOOL_RESULTS][INST][/INST][SYSTEM_PROMPT]S[/SYSTEM_PROMPT][SYSTEM_PROMPT]T[/SYSTEM_PROMPT]"),
            ("parallel results", vec![user.clone(), calls(&["a", "b"]), result("a"), result("b"), system("S")],
                "[TOOL_RESULTS]a[/TOOL_RESULTS][TOOL_RESULTS]b[/TOOL_RESULTS][INST][/INST][SYSTEM_PROMPT]S[/SYSTEM_PROMPT]"),
        ] {
            let prompt = render(&history).unwrap();
            assert!(prompt.ends_with(tail), "{name}: {prompt}");
            for next in [vec![answer.clone(), user.clone()], vec![calls(&["c"]), result("c"), system("U")], vec![user.clone()]] {
                let longer = render(&[history.clone(), next].concat()).unwrap();
                assert!(longer.starts_with(&prompt), "{name}: {longer}");
            }
        }
        assert!(render(&[user.clone(), calls(&["a", "b"]), result("a"), system("S"), result("b")]).is_err(),
            "a system message between the results of one call batch is refused, not dropped");
    }
}
