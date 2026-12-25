use super::fixtures::{encoding, GOLDENS, TEMPLATE};
use super::*;
use crate::openai::chat::glm5::parser::GlmStop;
use deepseek_recipe::stream::OutputChunk;
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::{json, Value};

fn goldens() -> Vec<Value> { serde_json::from_str(GOLDENS).unwrap() }

/// The pinned transformers renderer's output (`muse-template-goldens.py`).
#[test]
fn checkpoint_template_matches_transformers_goldens() {
    let template = ChatTemplate::new(TEMPLATE).unwrap();
    for case in goldens() {
        let rendered = template.render(&case["context"]).unwrap_or_else(|error| panic!("{}: {error:#}", case["name"]));
        assert_eq!(rendered, case["expected"].as_str().unwrap(), "{}", case["name"]);
    }
}

/// The OpenAI request a client would send for a golden context.
fn request_for(context: &Value) -> Value {
    let mut messages = context["messages"].clone();
    for message in messages.as_array_mut().unwrap() {
        for call in message.get_mut("tool_calls").and_then(Value::as_array_mut).into_iter().flatten() {
            call["function"]["arguments"] = Value::String(serde_json::to_string(&call["function"]["arguments"]).unwrap());
        }
    }
    let mut body = json!({"model": "meta-models/Muse-Spark-Open-816B-A42B", "messages": messages});
    for key in ["tools", "reasoning_effort"] {
        if let Some(value) = context.get(key) { body[key] = value.clone(); }
    }
    body
}

fn options(body: &Value) -> MusePromptOptions {
    MusePromptOptions { tool_names: body["tools"].as_array().into_iter().flatten()
        .map(|tool| tool["function"]["name"].as_str().unwrap().to_owned()).collect(),
        tool_choice: MuseToolChoice::Auto, response_format: None }
}

/// Requests convert to the golden contexts: rendered at the golden's date,
/// the prompt is byte-identical.
#[test]
fn openai_requests_render_the_golden_prompts() {
    for case in goldens() {
        let body = request_for(&case["context"]);
        let mut context = prompt::template_context(&body, &options(&body), "<|begin_of_text|>").unwrap();
        context["current_date"] = case["context"]["current_date"].clone();
        context["add_generation_prompt"] = case["context"]["add_generation_prompt"].clone();
        let rendered = ChatTemplate::new(TEMPLATE).unwrap().render(&context).unwrap();
        assert_eq!(rendered, case["expected"].as_str().unwrap(), "{}", case["name"]);
    }
}

#[test]
fn efforts_map_onto_the_template_and_thinking_off_prefills_user() {
    let encoding = encoding();
    let render = |extra: Value| {
        let mut body = json!({"messages": [{"role": "user", "content": "Hi"}]});
        for (key, value) in extra.as_object().unwrap() { body[key] = value.clone(); }
        encoding.render(&body, &options(&body))
    };
    assert!(render(json!({})).unwrap().contains("Reasoning strength: 512."));
    assert!(render(json!({"reasoning_effort": "minimal"})).unwrap().contains("Reasoning strength: 8."));
    assert!(render(json!({"reasoning_effort": "MEDIUM"})).unwrap().contains("Reasoning strength: 32."));
    assert!(render(json!({"reasoning_effort": "max"})).unwrap().contains("Reasoning strength: 512."));
    assert!(render(json!({"reasoning_effort": "bogus"})).unwrap_err().contains("not one of"));
    let conflict = render(json!({"thinking":{"type":"enabled"},"reasoning_effort":"none"})).unwrap_err();
    assert!(conflict.contains("thinking is enabled") && conflict.contains("reasoning_effort is \"none\""));
    for extra in [json!({"thinking":"disabled"}), json!({"thinking":{"type":"disabled"}}),
        json!({"reasoning_effort":"none"}), json!({"enable_thinking":false})] {
        assert!(render(extra).unwrap().ends_with("<|start|>assistant to=user<|message|>"));
    }
    let prompt = render(json!({})).unwrap();
    assert!(prompt.starts_with("<|begin_of_text|><|start|>system<|message|>") && prompt.ends_with("<|start|>assistant"));
}

#[test]
fn thinking_off_ignores_effort_and_refuses_an_unexpected_generation_header() {
    let request = |extra: Value| {
        let mut body = json!({"messages":[{"role":"user","content":"Hi"}], "thinking":{"type":"disabled"}});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };
    let plain = request(json!({}));
    let expected = encoding().render(&plain, &options(&plain)).unwrap();
    for extra in [json!({"reasoning_effort":"low"}), json!({"reasoning_effort":"high"}),
        json!({"chat_template_kwargs":{"reasoning_effort":"medium"}})] {
        let body = request(extra);
        assert_eq!(encoding().render(&body, &options(&body)).unwrap(), expected);
    }
    let changed = MuseEncoding::new("{{ bos_token }}<|start|>assistant changed",
        encoding().tokens().clone(), "<|begin_of_text|>".into()).unwrap();
    assert_eq!(changed.render(&plain, &options(&plain)).unwrap_err(),
        "Muse chat template did not leave an assistant generation header to pre-fill");
}

#[test]
fn thinking_off_rendered_prefix_matches_final_history_and_parses_split_text() {
    let body = json!({"messages":[{"role":"user","content":"Hi"}], "thinking":{"type":"disabled"}});
    let prompt = encoding().render(&body, &options(&body)).unwrap();
    assert!(prompt.ends_with("<|start|>assistant to=user<|message|>"));
    let history = json!({"messages":[{"role":"user","content":"Hi"},
        {"role":"assistant","content":"Hello!"}, {"role":"user","content":"Again"}]});
    assert!(encoding().render(&history, &options(&history)).unwrap()
        .contains("<|start|>assistant to=user<|message|>Hello!<|eot|>"));
    for width in [1, 2, 7, 100] {
        let mut parser = MuseOutputParser::new(MuseParserOptions { prefilled_user: true,
            ..Default::default() });
        let chars: Vec<char> = "Hello!<|eot|>ignored".chars().collect();
        let mut output = Vec::new();
        for part in chars.chunks(width) { output.extend(parser.push(&part.iter().collect::<String>())); }
        output.extend(parser.finish());
        let result = project(output, &parser);
        assert_eq!(result.content, "Hello!");
        assert!(result.reasoning.is_empty() && result.calls.is_empty());
        assert_eq!(result.stop, Some(GlmStop::Marker(END_OF_TURN.into())));
    }
}

#[test]
fn tool_choice_joins_the_leading_system_message() {
    let body = json!({"messages": [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Go"}],
        "tools": [{"type": "function", "function": {"name": "a"}}, {"type": "function", "function": {"name": "b"}}]});
    let options = MusePromptOptions { tool_names: vec!["b".into()], tool_choice: MuseToolChoice::Required,
        response_format: Some(json!({"type": "json_object"})) };
    let context = prompt::template_context(&body, &options, "").unwrap();
    assert_eq!(context["messages"].as_array().unwrap().len(), 2);
    assert_eq!(context["messages"][0]["content"],
        "Be terse.\n\nReturn only one valid JSON object with no surrounding prose or markdown.\n\nYou must call at least one provided function.");
    assert_eq!(context["tools"], json!([{"type": "function", "function": {"name": "b"}}]));
}

#[test]
fn stop_tokens_are_the_generation_config_eos() {
    assert_eq!(encoding().stop_token_ids(), vec![200_001, 200_008]);
}

#[test]
fn served_snapshot_matches_the_fixture_when_present() {
    let snapshots = std::path::Path::new(
        "/mnt/sparknest/hf-home/hub/models--meta-models--Muse-Spark-Open-816B-A42B/snapshots");
    let mut entries = std::fs::read_dir(snapshots).expect("installed Muse snapshots");
    let snapshot = entries.next().expect("installed Muse snapshot").expect("read installed Muse snapshot");
    let snapshot = snapshot.path();
    assert_eq!(std::fs::read_to_string(snapshot.join("chat_template.jinja")).unwrap(), TEMPLATE);
    assert_eq!(MuseEncoding::from_snapshot(&snapshot).unwrap().tokens(), encoding().tokens());
}

// ---------------------------------------------------------------- parser

fn tool(name: &str, parameters: Value) -> ToolDefinition {
    ToolDefinition { name: name.into(), description: None, parameters, strict: None }
}

fn tools() -> Vec<ToolDefinition> {
    vec![tool("get_weather", json!({"type": "object", "properties": {"city": {"type": "string"},
        "days": {"type": "integer"}, "detail": {"type": "object"}, "exact": {"type": "boolean"}}})),
        tool("write_file", json!({"type": "object", "properties": {"path": {"type": "string"},
            "text": {"type": "string"}, "tags": {"type": "array"}}}))]
}

#[derive(Debug, Default, PartialEq)]
struct Projection { reasoning: String, content: String, calls: Vec<(String, Value)>, stop: Option<GlmStop>, count: usize }

fn project(chunks: Vec<OutputChunk>, parser: &MuseOutputParser) -> Projection {
    let mut out = Projection::default();
    let mut arguments: Option<(String, String)> = None;
    let flush = |arguments: &mut Option<(String, String)>, out: &mut Projection| {
        if let Some((name, text)) = arguments.take() { out.calls.push((name, serde_json::from_str(&text).unwrap())); }
    };
    for chunk in chunks {
        match chunk {
            OutputChunk::Reasoning { content } => out.reasoning.push_str(&content),
            OutputChunk::Raw { content } => out.content.push_str(&content),
            OutputChunk::ToolCall { tool_name, arguments: first } => {
                flush(&mut arguments, &mut out);
                arguments = Some((tool_name, first));
            }
            OutputChunk::ToolArgumentsDelta { content } => arguments.as_mut().unwrap().1.push_str(&content),
            OutputChunk::ToolCallBegin => {}
            other => panic!("unexpected {other:?}"),
        }
    }
    flush(&mut arguments, &mut out);
    out.stop = parser.stop().cloned();
    out.count = parser.tool_calls();
    out
}

/// Every split of the text (whole, per char, and in pairs) parses the same.
fn parse(text: &str, tools: Option<Vec<ToolDefinition>>, stops: &[&str]) -> Projection {
    let make = || MuseOutputParser::new(MuseParserOptions { tools: tools.clone(), prefilled_user: false,
        stop_sequences: stops.iter().map(|s| s.to_string()).collect() });
    let mut whole = make();
    let mut chunks = whole.push(text);
    chunks.extend(whole.finish());
    let expected = project(chunks, &whole);
    for size in [1usize, 2, 7] {
        let mut parser = make();
        let chars: Vec<char> = text.chars().collect();
        let mut chunks = Vec::new();
        for piece in chars.chunks(size) { chunks.extend(parser.push(&piece.iter().collect::<String>())); }
        chunks.extend(parser.finish());
        assert_eq!(project(chunks, &parser), expected, "split {size}");
    }
    expected
}

#[test]
fn reasoning_commentary_and_answer_route_by_recipient() {
    let text = " to=self<|message|>think hard<|eom|><|start|>assistant to=commentary<|message|>Working on it.<|eom|>\
        <|start|>assistant to=user<|message|>The answer is 4.<|eot|>";
    let parsed = parse(text, None, &[]);
    assert_eq!(parsed.reasoning, "think hard");
    assert_eq!(parsed.content, "Working on it.\n\nThe answer is 4.");
    assert_eq!(parsed.stop, Some(GlmStop::Marker("<|eot|>".into())));
    // The engine usually stops at <|eot|> itself (a stop token): finish closes the message.
    let parsed = parse(" to=self<|message|>x<|eom|><|start|>assistant to=user<|message|>Done.", None, &[]);
    assert_eq!((parsed.reasoning.as_str(), parsed.content.as_str(), parsed.stop), ("x", "Done.", None));
}

#[test]
fn tool_messages_release_typed_calls() {
    let text = " to=self<|message|>need weather<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>\
        <|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
        <atem:parameter name=\"city\">台北</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n\
        <atem:parameter name=\"detail\">{\"wind\": true}</atem:parameter>\n<atem:parameter name=\"exact\">false</atem:parameter>\n\
        </atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=write_file<|message|><atem:function_calls>\n\
        <atem:invoke name=\"write_file\">\n<atem:parameter name=\"path\">/tmp/a&lt;b&gt;.txt</atem:parameter>\n\
        <atem:parameter name=\"text\">line 1\n  \"2\"</atem:parameter>\n<atem:parameter name=\"tags\">[\"x\"]</atem:parameter>\n\
        </atem:invoke>\n</atem:function_calls>";
    let parsed = parse(text, Some(tools()), &[]);
    assert_eq!(parsed.reasoning, "need weather");
    assert_eq!(parsed.content, "Checking.");
    assert_eq!(parsed.calls, vec![
        ("get_weather".into(), json!({"city": "台北", "days": 3, "detail": {"wind": true}, "exact": false})),
        // Values are the raw text (only attribute names are escaped by the template).
        ("write_file".into(), json!({"path": "/tmp/a&lt;b&gt;.txt", "text": "line 1\n  \"2\"", "tags": ["x"]})),
    ]);
    assert_eq!(parsed.count, 2);
}

#[test]
fn unreadable_tool_messages_return_as_content() {
    for (body, reason) in [
        ("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Oslo", "unclosed"),
        ("<atem:function_calls>\n<atem:invoke name=\"nope\">\n</atem:invoke>\n</atem:function_calls>", "undeclared"),
        ("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">a</atem:parameter>\n\
          <atem:parameter name=\"city\">b</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", "duplicate"),
        ("just text", "no block"),
    ] {
        let text = format!(" to=get_weather<|message|>{body}");
        let parsed = parse(&text, Some(tools()), &[]);
        assert_eq!((parsed.count, parsed.calls.len()), (0, 0), "{reason}");
        assert_eq!(parsed.content, body.trim(), "{reason}");
    }
}

#[test]
fn tool_messages_without_tools_and_stop_sequences_end_the_output() {
    let parsed = parse(" to=user<|message|>Hi<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>",
        None, &[]);
    assert_eq!((parsed.content.as_str(), parsed.stop), ("Hi", Some(GlmStop::Marker("to=get_weather".into()))));
    let parsed = parse(" to=self<|message|>STOP here<|eom|><|start|>assistant to=user<|message|>a STOP b", None, &["STOP"]);
    assert_eq!((parsed.reasoning.as_str(), parsed.content.as_str()), ("STOP here", "a "));
    assert_eq!(parsed.stop, Some(GlmStop::Sequence("STOP".into())));
}

#[test]
fn content_after_a_call_is_dropped() {
    let text = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
        <atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>\
        <|start|>assistant to=user<|message|>after<|eot|>";
    let parsed = parse(text, Some(tools()), &[]);
    assert_eq!((parsed.count, parsed.content.as_str()), (1, ""));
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
        let mut parser = MuseOutputParser::with_stream_args(MuseParserOptions {
            tools: Some(tools()), prefilled_user: false, stop_sequences: Vec::new() }, streaming);
        let mut chunks = Vec::new();
        for character in text.chars() {
            chunks.extend(parser.push(&character.to_string()));
        }
        chunks.extend(parser.finish());
        (chunks, parser.tool_calls())
    }

    /// Every two-way split, including one inside a close tag, must stream the
    /// same bytes the hold path assembles.
    fn assert_streamed_matches_hold(shape: &str, text: &str) {
        let (hold, hold_calls) = parse_streaming(text, false);
        let (streamed, streamed_calls) = parse_streaming(text, true);
        assert_eq!((hold_calls, streamed_calls), (1, 1), "{shape}");
        assert_eq!(assembled(&streamed), assembled(&hold), "{shape}: streamed == held, byte for byte");
        for split in text.char_indices().map(|(index, _)| index).chain([text.len()]) {
            let mut parser = MuseOutputParser::with_stream_args(MuseParserOptions {
                tools: Some(tools()), prefilled_user: false, stop_sequences: Vec::new() }, true);
            let mut chunks = parser.push(&text[..split]);
            chunks.extend(parser.push(&text[split..]));
            chunks.extend(parser.finish());
            assert_eq!(assembled(&chunks), assembled(&hold), "{shape}: split at {split}");
        }
        // A buffering constructor would pass every check above; prove a delta
        // actually arrives before the call closes.
        let close = text.find("</atem:function_calls>").expect("the block closes");
        let mut parser = MuseOutputParser::with_stream_args(MuseParserOptions {
            tools: Some(tools()), prefilled_user: false, stop_sequences: Vec::new() }, true);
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
    fn string_parameters_stream_byte_for_byte() {
        assert_streamed_matches_hold("two strings", concat!(" to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Taipei</atem:parameter>\n",
            "<atem:parameter name=\"detail\">{\"wind\": true}</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>"));
    }

    #[test]
    fn a_chunk_boundary_inside_the_close_tag_does_not_leak() {
        assert_streamed_matches_hold("split close tag", concat!(" to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Oslo</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>"));
    }

    /// A typed (non-string) value that spans several pushes is buffered until
    /// its close tag, so it is typed from the whole value, not a fragment.
    #[test]
    fn typed_parameters_spanning_chunks_keep_their_type() {
        let text = concat!(" to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"days\">3</atem:parameter>\n",
            "<atem:parameter name=\"exact\">false</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>");
        assert_streamed_matches_hold("typed", text);
        let (streamed, calls) = parse_streaming(text, true);
        assert_eq!(calls, 1);
        assert_eq!(serde_json::from_str::<Value>(&assembled(&streamed)).unwrap(),
            json!({"days": 3, "exact": false}));
    }

    /// A duplicated parameter is an error in hold mode; the streamed call is
    /// counted and left incomplete so the validator rejects it.
    #[test]
    fn a_duplicated_parameter_fails_the_streamed_call() {
        let text = concat!(" to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">a</atem:parameter>\n",
            "<atem:parameter name=\"city\">b</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>");
        let (hold, hold_calls) = parse_streaming(text, false);
        assert_eq!(hold_calls, 0);
        assert!(hold.iter().any(|chunk| matches!(chunk, OutputChunk::Raw { .. })));
        let (streamed, streamed_calls) = parse_streaming(text, true);
        assert_eq!(streamed_calls, 1);
        assert!(serde_json::from_str::<Value>(&assembled(&streamed)).is_err(),
            "the streamed arguments must stay incomplete");
    }

    /// A block that never closes is content in hold mode; the streamed call is
    /// counted and left incomplete.
    #[test]
    fn an_unclosed_block_fails_the_streamed_call() {
        let text = concat!(" to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Oslo</atem:parameter>\n",
            "</atem:invoke>");
        let (_hold, hold_calls) = parse_streaming(text, false);
        assert_eq!(hold_calls, 0);
        let (streamed, streamed_calls) = parse_streaming(text, true);
        assert_eq!(streamed_calls, 1);
        assert!(serde_json::from_str::<Value>(&assembled(&streamed)).is_err());
    }

    /// Trailing text after the block is content in hold mode; the streamed call
    /// is counted and left incomplete.
    #[test]
    fn trailing_text_fails_the_streamed_call() {
        let text = concat!(" to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Oslo</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls> trailing");
        let (_hold, hold_calls) = parse_streaming(text, false);
        assert_eq!(hold_calls, 0);
        let (streamed, streamed_calls) = parse_streaming(text, true);
        assert_eq!(streamed_calls, 1);
        assert!(serde_json::from_str::<Value>(&assembled(&streamed)).is_err());
    }

    /// An unreadable name is never streamed as a call; it comes back as content
    /// in both modes.
    #[test]
    fn an_unreadable_name_streams_no_arguments() {
        let text = concat!(" to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"nope\">\n",
            "<atem:parameter name=\"city\">Oslo</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>");
        let (hold, hold_calls) = parse_streaming(text, false);
        let (streamed, streamed_calls) = parse_streaming(text, true);
        assert_eq!((hold_calls, streamed_calls), (0, 0));
        assert_eq!(assembled(&streamed), assembled(&hold));
        assert_eq!(assembled(&streamed), "");
    }

    /// Text before a parameter tag is content in hold mode; the streamed call
    /// must not skip it and emit a valid empty-argument call.
    #[test]
    fn text_before_a_parameter_is_not_a_call() {
        let text = concat!(" to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter>Oslo</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>");
        let (hold, hold_calls) = parse_streaming(text, false);
        assert_eq!(hold_calls, 0);
        assert!(hold.iter().any(|chunk| matches!(chunk, OutputChunk::Raw { .. })));
        let (streamed, streamed_calls) = parse_streaming(text, true);
        assert_eq!(streamed_calls, 1);
        assert!(serde_json::from_str::<Value>(&assembled(&streamed)).is_err(),
            "the streamed arguments must stay incomplete");
    }

    /// Attribute names (keys) are XML-unescaped in both modes.
    #[test]
    fn escaped_keys_are_unescaped_in_both_modes() {
        let text = concat!(" to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"a&amp;b\">1</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>");
        assert_streamed_matches_hold("escaped key", text);
        let (streamed, _) = parse_streaming(text, true);
        assert_eq!(serde_json::from_str::<Value>(&assembled(&streamed)).unwrap(), json!({"a&b": 1}));
    }
}

fn glimmer_snapshot() -> &'static Path {
    let snapshot = Path::new("/mnt/sparknest/hf-home/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa");
    assert!(snapshot.is_dir(), "missing Glimmer checkpoint at {}", snapshot.display());
    snapshot
}

#[test]
fn glimmer_without_template_schema_support_uses_system_instruction() {
    // Keep the real Glimmer identity and vocabulary, substituting only the
    // pinned Spark template, which has no response_format variable.
    let snapshot = glimmer_snapshot();
    let dir = tempfile::tempdir().unwrap();
    for file in ["config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json"] {
        std::fs::copy(snapshot.join(file), dir.path().join(file)).unwrap();
    }
    std::fs::write(dir.path().join("chat_template.jinja"), TEMPLATE).unwrap();
    let glimmer = MuseEncoding::from_snapshot(dir.path()).unwrap();
    assert!(glimmer.is_glimmer());
    let body = json!({"messages":[{"role":"user","content":"Reply in JSON."}]});
    let mut options = options(&body);
    options.response_format = Some(json!({"type":"json_schema","json_schema":{"name":"answer",
        "schema":{"type":"object","description":"schema <|eot|>"}}}));
    let prompt = glimmer.render(&body, &options).unwrap();
    let (system, _) = prompt.split_once(END_OF_TURN).unwrap();
    assert!(system.contains("Return only one valid JSON object matching the JSON Schema named answer: "));
    assert_eq!(prompt.matches("schema < |eot|>").count(), 1);
}

#[test]
fn glimmer_checkpoint_renders_native_schema_and_tool_history() {
    let snapshot = glimmer_snapshot();
    let glimmer = MuseEncoding::from_snapshot(snapshot).unwrap();
    assert!(glimmer.is_glimmer());
    assert_eq!(glimmer.tokens(), encoding().tokens());
    let body = json!({"messages":[{"role":"user","content":"Look up Paris."},
        {"role":"assistant","reasoning_content":"Check.", "tool_calls":[{"id":"a","type":"function",
            "function":{"name":"weather","arguments":"{\"city\":\"Paris\"}"}}]},
        {"role":"tool","tool_call_id":"a","content":"sunny"}],
        "tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],
        "reasoning_effort":"medium"});
    let mut options = options(&body);
    options.response_format = Some(json!({"type":"json_schema","json_schema":{"name":"answer",
        "schema":{"type":"object","description":"schema <|eot|>"}}}));
    let rendered = glimmer.render(&body, &options).unwrap();
    assert!(rendered.contains("Knowledge cutoff: 2026-02-28."));
    assert!(rendered.contains("Tool Use Constraints:"));
    assert!(rendered.contains("Reasoning strength: 32."));
    assert!(rendered.contains("<|start|>assistant to=self<|message|>Check.<|eom|>"));
    assert!(rendered.contains("<atem:parameter name=\"city\">Paris</atem:parameter>"));
    assert!(rendered.contains("<|start|>tool weather<|message|>"));
    assert!(rendered.ends_with("<|eot|><|start|>assistant"));
    assert!(rendered.contains("output must adhere to the following json schema: "));
    assert_eq!(rendered.matches("schema < |eot|>").count(), 1);
    assert_eq!(encoding().render(&body, &options).unwrap().matches("schema < |eot|>").count(), 1);

    use crate::openai::{build, ModelEncoding, ModelProfile};
    let profile = ModelProfile::new("glimmer", ModelEncoding::Muse(std::sync::Arc::new(glimmer)))
        .with_tokenizer(snapshot).unwrap();
    let send = |extra: Value| {
        let mut request = json!({"model":"glimmer","messages":[{"role":"user","content":"Weather?"}]});
        request.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        build(&profile, Default::default(), &Default::default(), request)
            .unwrap_or_else(|e| panic!("{}", e.message))
    };
    let job = send(json!({"response_format":options.response_format}));
    assert_eq!(job.stop_token_ids, vec![200_001, 200_008]);
    assert!(job.prompt().contains("output must adhere to the following json schema: "));
    assert!(job.constraint.unwrap().0.contains(" to=user<|message|>"));
    let tool = send(json!({"tools":body["tools"],"tool_choice":"required"}));
    assert!(tool.constraint.unwrap().0.contains(" to=weather<|message|>"));
}

#[test]
fn stop_policy_continues_past_eot_and_tool_header_without_tools() {
    use super::{END_OF_MESSAGE, END_OF_TEXT, END_OF_TURN, MESSAGE, START};
    use deepseek_recipe::stream::OutputChunk;

    let ignore = cuteafd_core::StopPolicy { ignore_eos: true, min_tokens: 0 };
    let wire = format!(
        " to=user{MESSAGE}Hi{END_OF_MESSAGE}{START}assistant to=get_weather{MESSAGE}more{END_OF_TURN}after{END_OF_TEXT}end"
    );
    for step in [1usize, 5, wire.len()] {
        let mut parser = MuseOutputParser::new(MuseParserOptions {
            prefilled_user: false,
            tools: None,
            stop_sequences: vec![],
        })
        .with_stop_policy(ignore);
        let mut chunks = Vec::new();
        let chars: Vec<char> = wire.chars().collect();
        for win in chars.chunks(step) {
            let s: String = win.iter().collect();
            chunks.extend(parser.push(&s));
        }
        chunks.extend(parser.finish());
        assert_eq!(parser.stop(), None, "step={step}");
        assert_eq!(parser.tool_calls(), 0, "step={step}");
        let content: String = chunks
            .iter()
            .filter_map(|c| match c {
                OutputChunk::Raw { content } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, "Hi\n\nmoreafterend", "step={step}");
    }
}
