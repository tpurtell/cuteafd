use super::*;
use deepseek_recipe::stream::OutputChunk;
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::json;
use crate::openai::{chat::glm5::{GlmStop, TextParser}, ModelEncoding, ModelProfile, NativeLimits, build};

fn goldens() -> Value { serde_json::from_str(include_str!("fixtures/goldens.json")).unwrap() }
use super::fixtures::tool_goldens;

fn body(case: &Value) -> Value {
    let mut body = json!({"model":"ernie-test", "messages":case["messages"]});
    body.as_object_mut().unwrap().extend(case["options"].as_object().unwrap().clone());
    body
}

/// A tool golden case as a Chat Completions body: the renderer's
/// `options.parallel_tool_calls` is the request's top-level field.
fn tool_body(case: &Value) -> Value {
    let mut body = json!({"model":"ernie-test", "messages":case["messages"], "tools":case["tools"]});
    for (key, value) in case["options"].as_object().unwrap() {
        if key == "options" { body["parallel_tool_calls"] = value["parallel_tool_calls"].clone(); }
        else { body[key] = value.clone(); }
    }
    body
}

fn expected_segments(case: &Value) -> Segments {
    // The official training renderer also keeps assistant-mask boundaries;
    // inference coalesces those when the origin trust bit is identical.
    let mut expected = Segments::default();
    for segment in case["segments"].as_array().unwrap() {
        expected.append(segment["text"].as_str().unwrap(), segment["control"].as_bool().unwrap());
    }
    expected
}

fn definitions(tools: &Value) -> Vec<ToolDefinition> {
    tools.as_array().unwrap().iter().map(|tool| ToolDefinition {
        name: tool["function"]["name"].as_str().unwrap().into(),
        description: tool["function"]["description"].as_str().map(str::to_owned),
        parameters: tool["function"]["parameters"].clone(), strict: tool["function"]["strict"].as_bool(),
    }).collect()
}

#[test]
fn official_ernie_render_and_source_segments() {
    for case in goldens()["cases"].as_array().unwrap() {
        let body = body(case);
        let segments = render_segments(&body, &thinking(&body).unwrap()).unwrap();
        assert_eq!(segments.text(), case["prompt"].as_str().unwrap(), "{}", case["name"]);
        // The pinned renderer's control/source distinction is part of the
        // protocol, not just its flattened string.
        assert_eq!(segments.0, expected_segments(case).0, "{}", case["name"]);
    }
}

/// Tools, parallel-call setting, tool-call history (string and object
/// arguments), consecutive tool results, mid-conversation system turns and
/// marker spellings inside tool data, against the checkpoint's renderer.
#[test]
fn official_ernie_tool_render_and_source_segments() {
    for case in tool_goldens()["cases"].as_array().unwrap() {
        let body = tool_body(case);
        let segments = render_segments(&body, &thinking(&body).unwrap()).unwrap();
        assert_eq!(segments.text(), case["prompt"].as_str().unwrap(), "{}", case["name"]);
        assert_eq!(segments.0, expected_segments(case).0, "{}", case["name"]);
    }
}

/// `developer` renders exactly as the renderer's `system` (leading: the system
/// setting; later: a system turn).
#[test]
fn ernie_developer_role_renders_as_system() {
    let text_cases = goldens()["cases"].as_array().unwrap().iter().map(|case| (body(case), case.clone())).collect::<Vec<_>>();
    let tool_cases = tool_goldens()["cases"].as_array().unwrap().iter().map(|case| (tool_body(case), case.clone())).collect::<Vec<_>>();
    let mut seen = 0;
    for (mut body, case) in text_cases.into_iter().chain(tool_cases) {
        let mut replaced = false;
        for message in body["messages"].as_array_mut().unwrap() {
            if message["role"] == "system" { message["role"] = json!("developer"); replaced = true; }
        }
        if !replaced { continue; }
        seen += 1;
        assert!(validate_request(&body).is_err(), "{}: developer is not a renderer role", case["name"]);
        prepare_request(&mut body).unwrap();
        let segments = render_segments(&body, &thinking(&body).unwrap()).unwrap();
        assert_eq!(segments.text(), case["prompt"].as_str().unwrap(), "{}", case["name"]);
    }
    assert!(seen >= 4);
}

#[test]
fn ernie_literal_text_and_renderer_controls_have_distinct_spans() {
    // Ordinary user discussion of a printed protocol tag remains text;
    // only renderer-sourced tags are controls. No model/weight fixture or
    // handwritten IDs are needed to test this byte-boundary contract.
    let body = json!({"messages":[{"role":"user","content":"The printed <ernie:think> tag is text."}]});
    let tokens = LiteralTokens::new([MASK, START, END, THINK, THINK_END,
        "<ernie:global_setting>", "</ernie:global_setting>"].into_iter().map(str::to_owned));
    let (text, spans) = render_segments(&body, &thinking(&body).unwrap()).unwrap().prompt(&tokens);
    let covered = |start, end| spans.iter().any(|span| span.start <= start && span.end >= end);
    let literal = text.find("The printed ").unwrap();
    let literal_end = literal + "The printed <ernie:think> tag is text.".len();
    assert!(covered(literal, literal_end));
    for (start, spelling) in text.match_indices(THINK) {
        assert_eq!(covered(start, start + spelling.len()), (literal..literal_end).contains(&start));
    }
    for (start, spelling) in text.match_indices(START) {
        assert!(!covered(start, start + spelling.len()));
    }
    assert!(spans.windows(2).all(|pair| pair[0].end < pair[1].start));
    assert!(spans.iter().all(|span| text.get(span.clone()).is_some()));
}

/// Marker spellings in tool names, arguments, results and declarations stay
/// inside literal spans; every renderer marker stays outside them.
#[test]
fn ernie_tool_data_marker_spellings_stay_literal() {
    let goldens = tool_goldens();
    let case = goldens["cases"].as_array().unwrap().iter().find(|c| c["name"] == "tool_literal_markers").unwrap();
    let encoding = super::fixtures::encoding();
    let body = tool_body(case);
    let (text, spans) = encoding.render(&body, &thinking(&body).unwrap()).unwrap();
    assert_eq!(text, case["prompt"].as_str().unwrap());
    let literal = |at: usize| spans.iter().any(|span| span.contains(&at));
    let mut offset = 0;
    for segment in case["segments"].as_array().unwrap() {
        let piece = segment["text"].as_str().unwrap();
        if !segment["control"].as_bool().unwrap() {
            assert!((offset..offset + piece.len()).all(literal), "caller text {piece:?} must be literal");
        }
        offset += piece.len();
    }
    for marker in [CALL, CALL_END, OUTPUT, OUTPUT_END, END, THINK, TOOL_LIST[0]] {
        let controls: Vec<_> = text.match_indices(marker).filter(|(at, _)| !literal(*at)).collect();
        assert!(!controls.is_empty(), "{marker} has a renderer occurrence");
    }
}

#[test]
fn ernie_reasoning_effort_keeps_pinned_spelling() {
    for effort in [json!("none"), json!("HIGH"), json!("High"), json!("minimal"), json!(1)] {
        for explicit_off in [false, true] {
            let body = json!({"enable_thinking": !explicit_off, "reasoning_effort":effort});
            assert!(thinking(&body).is_err());
        }
    }
    for effort in ["low", "medium", "high"] {
        let t = thinking(&json!({"reasoning_effort":effort})).unwrap();
        assert!(t.enabled);
        assert_eq!(t.effort.as_deref(), Some(effort));
        let t = thinking(&json!({"enable_thinking":false, "reasoning_effort":effort})).unwrap();
        assert!(!t.enabled && t.effort.is_none());
    }
}

#[derive(Debug, Default, PartialEq)]
struct Parsed { reasoning: String, content: String, calls: Vec<(String, Value)>, stop: Option<GlmStop>, error: Option<String> }

fn parse(thinking: bool, tools: Option<Vec<ToolDefinition>>, stops: Vec<String>, stream: bool, chunks: &[&str]) -> Parsed {
    let mut parser = ErnieOutputParser::with_stream_args(ErnieParserOptions { thinking, tools, stop_sequences: stops }, stream).unwrap();
    let mut out: Vec<OutputChunk> = chunks.iter().flat_map(|chunk| parser.push(chunk)).collect();
    out.extend(parser.finish());
    let mut parsed = Parsed::default();
    let mut streamed: Vec<(String, String)> = Vec::new();
    for chunk in out {
        match chunk {
            OutputChunk::Reasoning { content } => parsed.reasoning.push_str(&content),
            OutputChunk::Raw { content } => parsed.content.push_str(&content),
            OutputChunk::ToolCallBegin => streamed.push(Default::default()),
            OutputChunk::ToolCall { tool_name, arguments } if stream => {
                let call = streamed.last_mut().expect("begin precedes a streamed call");
                assert!(call.0.is_empty() && arguments.is_empty());
                call.0 = tool_name;
            }
            OutputChunk::ToolCall { tool_name, arguments } => parsed.calls.push((tool_name, serde_json::from_str(&arguments).unwrap())),
            OutputChunk::ToolArgumentsDelta { content } => streamed.last_mut().expect("a streamed call").1.push_str(&content),
            other => panic!("unexpected parser output {other:?}"),
        }
    }
    parsed.calls.extend(streamed.into_iter().filter_map(|(name, arguments)|
        serde_json::from_str(&arguments).ok().map(|arguments| (name, arguments))));
    if parsed.calls.len() != parser.tool_calls() {
        assert!(stream, "hold mode counts exactly the released calls");
    }
    parsed.stop = parser.stop().cloned();
    parsed.error = parser.error();
    parsed
}

fn splits(text: &str) -> impl Iterator<Item = (&str, &str)> {
    (0..=text.len()).filter(|&i| text.is_char_boundary(i)).map(|i| text.split_at(i))
}

#[test]
fn official_ernie_generated_text_all_split_boundaries() {
    for case in goldens()["outputs"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        for (head, tail) in splits(text) {
            let parsed = parse(case["thinking"].as_bool().unwrap(), None, vec![], false, &[head, tail]);
            assert_eq!(parsed.reasoning, case["reasoning"].as_str().unwrap(), "{} at {}", case["name"], head.len());
            assert_eq!(parsed.content, case["content"].as_str().unwrap(), "{} at {}", case["name"], head.len());
            assert_eq!(parsed.stop.is_some(), case["complete"].as_bool().unwrap());
            assert!(parsed.error.is_none() && parsed.calls.is_empty(), "{} at {}", case["name"], head.len());
        }
    }
}

/// Representative tag/delimiter/structural boundaries for a tool completion.
fn boundary_splits(text: &str) -> Vec<(&str, &str)> {
    let mut points = std::collections::BTreeSet::from([0usize, text.len()]);
    for frac in [text.len() / 4, text.len() / 2, (text.len() * 3) / 4] {
        let mut p = frac;
        while p < text.len() && !text.is_char_boundary(p) { p += 1; }
        points.insert(p);
    }
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '<' | '>' | '|' | '\n') {
            points.insert(idx);
            let next = idx + ch.len_utf8();
            if next <= text.len() { points.insert(next); }
            if ch == '<' && next < text.len() {
                if let Some(after) = text[next..].chars().next() {
                    points.insert(next + after.len_utf8());
                }
            }
        }
    }
    points.into_iter().map(|i| text.split_at(i)).collect()
}

/// The checkpoint parser's verdicts for tool calls, at chunk boundaries,
/// with argument streaming off and on: malformed blocks, and schema-mode
/// resolution of enums, unions, nullable, nested, constrained and loose
/// (non-strict) parameters, including the official no-match and ambiguity
/// refusals. Where the official parser raises, no call is released and the
/// block is returned as content (deliberately not parity).
#[test]
fn official_ernie_tool_completions_all_split_boundaries() {
    for case in tool_goldens()["outputs"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let text = case["text"].as_str().unwrap();
        let tools = Some(definitions(&case["tools"]));
        let thinking = case["thinking"].as_bool().unwrap();
        // Run exhaustive every-character splits on representative multi-call,
        // markup-in-string, and malformed cases, and tag/marker boundary splits
        // across all 39 goldens so every schema/markup edge is covered without
        // recompiling JSON schemas 12,000+ times in debug mode.
        let full_char_sweep = matches!(
            name,
            "two_calls_thinking_off" | "string_with_markup" | "malformed_unclosed_parameter"
        );
        let case_splits: Vec<(&str, &str)> = if full_char_sweep {
            splits(text).collect()
        } else {
            boundary_splits(text)
        };
        let expected: Option<Vec<(String, Value)>> = case.get("error").is_none().then(|| {
            case["tool_calls"].as_array().unwrap().iter()
                .map(|c| (c["name"].as_str().unwrap().to_owned(), c["arguments"].clone())).collect()
        });
        for stream in [false, true] {
            for &(head, tail) in &case_splits {
                let at = format!("{name} at {} stream={stream}", head.len());
                let parsed = parse(thinking, tools.clone(), vec![], stream, &[head, tail]);
                // The official parser gives up on these declared parameters.
                let decided = match name {
                    "schema_nullable_null_ambiguous" => Some(("label", Value::Null)),
                    "schema_union_digits_ambiguous" => Some(("code", json!(42))),
                    _ => None,
                };
                if let Some((key, value)) = decided {
                    assert_eq!((parsed.content.as_str(), parsed.calls.len(), &parsed.calls[0].1[key]), ("", 1, &value), "{at}");
                    continue;
                }
                if case.get("error").is_some() {
                    // Official CompletionParseError: never a released call.
                    let content = text.trim_end_matches(END).trim_end_matches(MASK);
                    assert_eq!((parsed.content.as_str(), parsed.calls.len(), parsed.error.as_deref()), (content, 0, None),
                        "{at}: official {}", case["message"]);
                    assert!(matches!(parsed.stop, Some(GlmStop::Marker(_))), "{at}");
                    continue;
                }
                assert!(parsed.error.is_none(), "{at}: {:?}", parsed.error);
                assert_eq!(parsed.reasoning, case["reasoning"].as_str().unwrap(), "{at}");
                assert_eq!(parsed.content, case["content"].as_str().unwrap(), "{at}");
                assert_eq!(parsed.stop.is_some(), case["complete"].as_bool().unwrap(), "{at}");
                assert_eq!(&parsed.calls, expected.as_ref().unwrap(), "{at}");
            }
        }
    }
}

/// A call is released whole at `</invoke>`, once its arguments resolve
/// uniquely; streaming never sends a value before it is decided.
#[test]
fn ernie_tool_calls_release_once_resolved() {
    let tools = definitions(&tool_goldens()["outputs"][0]["tools"]);
    let pieces = ["Checking.", "<ernie:tool_call>\n<invoke name=\"get_weather\">",
        "<parameter name=\"city\">Paris</parameter>", "<parameter name=\"days\">3</parameter>",
        "</invoke>\n</ernie:tool_call>", "<|ernie:im_end|>"];
    for stream in [false, true] {
        let mut parser = ErnieOutputParser::with_stream_args(ErnieParserOptions { thinking: false,
            tools: Some(tools.clone()), stop_sequences: vec![] }, stream).unwrap();
        let outputs: Vec<Vec<OutputChunk>> = pieces.iter().map(|piece| parser.push(piece)).collect();
        assert!(matches!(outputs[0].as_slice(), [OutputChunk::Raw { content }] if content == "Checking."));
        assert!(outputs[1..4].iter().all(Vec::is_empty), "stream={stream}: nothing before the call resolves");
        let arguments = match (stream, outputs[4].as_slice()) {
            (false, [OutputChunk::ToolCall { tool_name, arguments }]) if tool_name == "get_weather" => arguments,
            (true, [OutputChunk::ToolCallBegin, OutputChunk::ToolCall { tool_name, arguments: empty },
                OutputChunk::ToolArgumentsDelta { content }]) if tool_name == "get_weather" && empty.is_empty() => content,
            (_, other) => panic!("stream={stream}: {other:?}"),
        };
        assert_eq!(serde_json::from_str::<Value>(arguments).unwrap(), json!({"city":"Paris","days":3}));
        assert!(outputs[5].is_empty() && parser.finish().is_empty());
        assert_eq!(parser.tool_calls(), 1);
        assert!(matches!(parser.stop(), Some(GlmStop::Marker(m)) if m == END));
    }
}

#[test]
fn ernie_tool_blocks_with_text_around_them() {
    let tools = Some(definitions(&tool_goldens()["outputs"][0]["tools"]));
    let call = "<ernie:tool_call>\n<invoke name=\"get_weather\"><parameter name=\"city\">Oslo</parameter></invoke>\n</ernie:tool_call>";
    // Text before is content; whitespace between the block and the end is not.
    let parsed = parse(false, tools.clone(), vec![], false, &[format!("Let me look.{call}\n \n{END}").as_str()]);
    assert_eq!((parsed.content.as_str(), parsed.calls.len()), ("Let me look.", 1));
    // Text after a block (the official parser raises) stays content, and a
    // later block still parses.
    for stream in [false, true] {
        let text = format!("A{call}\nB{call}{END}");
        for (head, tail) in splits(&text) {
            let parsed = parse(false, tools.clone(), vec![], stream, &[head, tail]);
            assert_eq!((parsed.content.as_str(), parsed.calls.len(), parsed.error), ("A\nB", 2, None), "at {}", head.len());
        }
    }
    // Client stop sequences end visible text but never cut inside a block.
    let parsed = parse(false, tools.clone(), vec!["Oslo".into()], false, &[format!("{call}Oslo{END}").as_str()]);
    assert_eq!((parsed.calls.len(), parsed.content.as_str()), (1, ""));
    assert!(matches!(parsed.stop, Some(GlmStop::Sequence(s)) if s == "Oslo"));
    // A call inside reasoning is a protocol error when tools are declared.
    let parsed = parse(true, tools, vec![], false, &[format!("think{call}").as_str()]);
    assert!(parsed.error.is_some_and(|e| e.contains("in reasoning")));
}

/// An unresolvable call is content in both modes (nothing streamed yet), and
/// a declared schema the decoder could not validate refuses the request.
#[test]
fn ernie_unresolved_calls_are_content_and_invalid_schemas_refused() {
    let tools = Some(definitions(&tool_goldens()["outputs"][0]["tools"]));
    let text = "<ernie:tool_call>\n<invoke name=\"get_weather\"><parameter name=\"days\">soon</parameter></invoke>\n</ernie:tool_call>";
    for stream in [false, true] {
        let parsed = parse(false, tools.clone(), vec![], stream, &[text, END]);
        assert_eq!((parsed.content.as_str(), parsed.calls.len(), parsed.error), (text, 0, None), "stream={stream}");
    }
    let refused = |parameters: Value| {
        let tool = ToolDefinition { name: "f".into(), description: None, parameters, strict: None };
        ErnieOutputParser::new(ErnieParserOptions { tools: Some(vec![tool]), ..Default::default() }).unwrap_err()
    };
    assert!(refused(json!({"type":5})).contains("not a valid JSON schema"));
    // Only local $defs/definitions references resolve as the decoder's
    // root-scoped property validators do; other layouts are refused.
    for parameters in [
        json!({"type":"object","$id":"https://example.com/tool","properties":{"a":{"type":"string"}}}),
        json!({"type":"object","properties":{"a":{"$id":"inner","type":"string"}}}),
        json!({"type":"object","properties":{"a":{"type":"string"},"b":{"$ref":"#/properties/a"}}}),
        json!({"type":"object","properties":{"a":{"$ref":"other.json#/x"}}}),
        json!({"type":"object","$defs":{"s":{"$anchor":"s","type":"string"}},"properties":{"a":{"$ref":"#s"}}}),
        // A property-local set could shadow the root's for a detached validator.
        json!({"type":"object","$defs":{"m":{"type":"string"}},
            "properties":{"a":{"$ref":"#/$defs/m","$defs":{"m":{"type":"integer"}}}}}),
        // Draft 4 scopes by the legacy `id`.
        json!({"$schema":"http://json-schema.org/draft-04/schema#","type":"object",
            "properties":{"a":{"id":"inner","type":"string"}}}),
    ] {
        assert!(refused(parameters.clone()).contains("unsupported reference layout"), "{parameters}");
    }
    // Property names and literal values that look like keywords are data.
    let tool = ToolDefinition { name: "f".into(), description: None, strict: None, parameters: json!({"type":"object",
        "definitions":{"k":{"type":"string"}},"properties":{"$id":{"$ref":"#/definitions/k"}}}) };
    ErnieOutputParser::new(ErnieParserOptions { tools: Some(vec![tool]), ..Default::default() }).unwrap();
    // Nested definitions without any reference resolve nothing differently.
    let tool = ToolDefinition { name: "f".into(), description: None, strict: None, parameters: json!({"type":"object",
        "properties":{"a":{"type":"string","$defs":{"unused":{"type":"integer"}}}}}) };
    ErnieOutputParser::new(ErnieParserOptions { tools: Some(vec![tool]), ..Default::default() }).unwrap();
    assert!(super::parser::unsupported_reference(&json!({"properties":{"x":{"const":{"$ref":"y","$id":"z"},
        "enum":[{"$ref":"w"}],"default":{"$id":"v"}}}})).is_none());
}

#[test]
fn ernie_refuses_unqualified_surfaces_and_stops_only_on_answer() {
    for unsupported in [
        json!({"functions":[{"name":"legacy"}]}),
        json!({"function_call":"auto"}),
        json!({"continue_final_message":true}),
        json!({"system_settings":"extra"}),
        json!({"tools":{"type":"function"}}),
        json!({"parallel_tool_calls":"yes"}),
        json!({"messages":[{"role":"assistant","content":"a","tool_calls":[{"id":"a"}]}]}),
        json!({"messages":[{"role":"assistant","content":"a","tool_calls":[{"id":"a","type":"function",
            "function":{"name":"f","arguments":"[1]"}}]}]}),
        json!({"messages":[{"role":"user","content":"a","tool_calls":[]}]}),
        json!({"messages":[{"role":"user","content":"a","tool_call_id":"x"}]}),
        json!({"messages":[{"role":"function","content":"a"}]}),
        json!({"chat_template_kwargs":{"unsupported":true}}),
        json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}),
    ] {
        let mut body = json!({"messages":[{"role":"user","content":"A"}]});
        body.as_object_mut().unwrap().extend(unsupported.as_object().unwrap().clone());
        assert!(prepare_request(&mut body).is_err(), "{unsupported}");
    }
    for supported in [
        json!({"tools":[{"type":"function","function":{"name":"a"}}], "tool_choice":"required"}),
        json!({"response_format":{"type":"json_object"}}),
        json!({"messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":"A"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":"a","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"c","content":"done"}]}),
    ] {
        let mut body = json!({"messages":[{"role":"user","content":"A"}]});
        body.as_object_mut().unwrap().extend(supported.as_object().unwrap().clone());
        prepare_request(&mut body).unwrap();
    }
    let mut parser = ErnieOutputParser::new(ErnieParserOptions { thinking: true, tools: None, stop_sequences: vec!["STOP".into()] }).unwrap();
    assert_eq!(parser.push("STOP</ernie:think>answerST").len(), 2);
    assert!(parser.stop().is_none());
    assert!(parser.push("OPtail").is_empty());
    assert!(matches!(parser.stop(), Some(GlmStop::Sequence(s)) if s == "STOP"));
    // Other generated protocol markers stay errors.
    let parsed = parse(false, None, vec![], false, &["answer<|ernie:im_start|>"]);
    assert!(parsed.error.is_some());
    let parsed = parse(true, None, vec![], false, &["reasoning<|ernie:im_end|>"]);
    assert!(parsed.error.is_some());
}

/// With no tools declared the engine stops at either call marker; the parser's
/// clean stop below is the backstop (e.g. a marker split across chunks).
#[test]
fn ernie_stop_ids_add_the_call_markers_when_no_tools_are_declared() {
    let (eos, calls) = ([2u32, 8], [11u32, 12]);
    assert_eq!(super::stop_token_ids(&eos, calls, false), vec![2, 8, 11, 12]);
    assert_eq!(super::stop_token_ids(&eos, calls, true), vec![2, 8]);
}

/// No tools declared: a generated call marker ends the turn as a plain stop,
/// keeping the text before it and dropping the marker and everything after.
#[test]
fn ernie_generated_call_markers_end_a_turn_without_tools() {
    for marker in [CALL, CALL_END] {
        let (head, tail) = marker.split_at(7);
        for chunks in [
            vec!["visible ", marker, "{\"name\":\"f\"}"],
            vec!["visible ", head, tail, "trailing"],
            vec![&format!("visible {marker}trailing text")[..]],
        ] {
            let parsed = parse(false, None, vec![], false, &chunks);
            assert_eq!((parsed.reasoning.as_str(), parsed.content.as_str(), parsed.error, parsed.calls.len()),
                ("", "visible ", None, 0), "{chunks:?}");
            assert!(matches!(parsed.stop, Some(GlmStop::Marker(ref m)) if m == marker), "{chunks:?}");
        }
        let parsed = parse(true, None, vec![], false, &["thought ", head, tail, " after"]);
        assert_eq!((parsed.reasoning.as_str(), parsed.content.as_str(), parsed.error), ("thought ", "", None));
        assert!(matches!(parsed.stop, Some(GlmStop::Marker(ref m)) if m == marker));
    }
}

fn fixture_profile() -> ModelProfile {
    ModelProfile::new("ernie-test", ModelEncoding::Ernie55Flash(Arc::new(super::fixtures::encoding())))
}

/// Tools, tool choice and response formats compose through the shared
/// structural-tag path with ERNIE's call syntax and think-close token.
#[test]
fn ernie_constraints_use_the_shared_structural_tag_path() {
    let profile = fixture_profile();
    let encoding = super::fixtures::encoding();
    let think_close = encoding.think_close_token_id();
    let goldens = tool_goldens();
    let weather = &goldens["cases"][0]["tools"][0];
    let request = |extra: Value| {
        let mut body = json!({"model":"ernie-test","messages":[{"role":"user","content":"Weather? Answer in JSON."}]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        build(&profile, NativeLimits::default(), &axum::http::HeaderMap::new(), body)
            .unwrap_or_else(|e| panic!("{extra}: {}", e.message))
    };
    let format = |built: &crate::openai::Built| -> Value {
        serde_json::from_str::<Value>(&built.constraint.as_ref().expect("a constraint").0).unwrap()["format"].take()
    };
    // Tools without assistance: no grammar, and the call markers are not stops.
    let auto = request(json!({"tools":[weather]}));
    assert!(auto.constraint.is_none());
    assert_eq!(auto.stop_token_ids, encoding.eos_token_ids());
    assert!(auto.prompt().contains("<ernie:tool_list>") && auto.prompt().contains("parallel_tool_calls=True"));
    let plain = request(json!({}));
    assert_eq!(plain.stop_token_ids, encoding.stop_token_ids(false));
    assert_eq!(plain.stop_token_ids.len(), 4);
    // Required: reasoning to </ernie:think>, then the call block only.
    let required = format(&request(json!({"tools":[weather],"tool_choice":"required","parallel_tool_calls":false})));
    assert_eq!(required["elements"][1], json!({"type":"token","token":think_close}));
    let calls = &required["elements"][2];
    assert_eq!((calls["begin"].as_str(), calls["end"].as_str()), (Some("<ernie:tool_call>\n"), Some("\n</ernie:tool_call>")));
    assert_eq!(calls["content"]["stop_after_first"], true);
    let tag = &calls["content"]["tags"][0];
    assert_eq!((tag["begin"].as_str(), tag["end"].as_str()), (Some("<invoke name=\"get_weather\">"), Some("</invoke>")));
    assert_eq!(tag["content"]["style"], "ernie");
    // Named choice keeps only that tool's tag.
    let named = format(&request(json!({"tools":[weather, tool_goldens()["cases"][0]["tools"][1]],
        "tool_choice":{"type":"function","function":{"name":"search"}}})));
    assert_eq!(named["elements"][2]["content"]["tags"].as_array().unwrap().len(), 1);
    // Strict schema answer with thinking off: the schema alone.
    let schema = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false});
    let answer = format(&request(json!({"thinking":{"type":"disabled"},
        "response_format":{"type":"json_schema","json_schema":{"name":"r","strict":true,"schema":schema}}})));
    assert_eq!(answer, json!({"type":"ds41_json_schema","strict":true,"json_schema":schema}));
    // Optional tools beside a JSON answer: the answer or a triggered block.
    let either = format(&request(json!({"tools":[weather],"response_format":{"type":"json_object"}})));
    assert_eq!(either["elements"][2]["type"], "or");
    assert_eq!(either["elements"][2]["elements"][1]["begin"], "<ernie:tool_call>\n");
    // The grammar is the tool's own schema with declared names only, strict or not.
    assert_eq!(tag["content"]["json_schema"]["additionalProperties"], false);
    assert_eq!(tag["content"]["json_schema"]["properties"], weather["function"]["parameters"]["properties"]);
    // A parameter may admit a string beside another kind.
    for property in [json!({"type":["string","null"]}), json!({"anyOf":[{"type":"string"},{"type":"integer"}]}),
        json!({"enum":["a", 1]}), json!({})] {
        let tool = json!({"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"p":property}}}});
        let grammar = format(&request(json!({"tools":[tool],"tool_choice":"required"})));
        assert_eq!(grammar["elements"][2]["content"]["tags"][0]["content"]["json_schema"]["properties"]["p"], property);
    }
    // Root patternProperties: refused when a pattern governs a declared
    // parameter (or does not compile); dropped losslessly otherwise.
    for (pattern, refused) in [("^ci", true), ("[", true), ("^x-", false)] {
        let parameters = json!({"type":"object","properties":{"city":{"type":"string","maxLength":20}},
            "patternProperties":{pattern:{"type":"integer"}}});
        let tool = json!({"type":"function","function":{"name":"f","parameters":parameters}});
        let body = json!({"model":"ernie-test","messages":[{"role":"user","content":"Go"}],"tools":[tool],"tool_choice":"required"});
        match build(&profile, NativeLimits::default(), &axum::http::HeaderMap::new(), body) {
            // An invalid pattern is already refused as an invalid schema.
            Err(error) => assert!(refused && (error.message.contains("patternProperties") || error.message.contains("regex")),
                "{pattern}: {}", error.message),
            Ok(built) => {
                assert!(!refused, "{pattern}");
                let grammar = format(&built)["elements"][2]["content"]["tags"][0]["content"]["json_schema"].clone();
                assert_eq!(grammar["properties"], parameters["properties"], "declared constraints kept");
            }
        }
    }
    // A regex format is enforced, never rendered.
    let regex = request(json!({"response_format":{"type":"regex","regex":"[0-9]+"}}));
    assert_eq!(format(&regex)["elements"][2], json!({"type":"regex","pattern":"[0-9]+"}));
}

/// Structured outputs are validated before the finish chunk: a strict
/// tool's arguments and a JSON-schema answer.
#[tokio::test]
async fn ernie_structured_outputs_are_validated_through_the_chat_path() {
    use crate::openai::{router_for_model, ConsoleHub, InferenceChunk, InferenceFinishReason, NativeRequest, PromptUsage};
    use tower::ServiceExt;
    // OpenAI strict mode: every property required, no additional ones.
    let schema = json!({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer","maximum":5}},
        "required":["city","days"],"additionalProperties":false});
    let tools = json!([{"type":"function","function":{"name":"get_weather","strict":true,"parameters":schema}}]);
    for (extra, reply, ok, path) in [
        (json!({"tools":tools,"tool_choice":"required"}),
            "</ernie:think><ernie:tool_call>\n<invoke name=\"get_weather\"><parameter name=\"city\">Oslo</parameter><parameter name=\"days\">2</parameter></invoke>\n</ernie:tool_call><|ernie:im_end|>",
            true, "/choices/0/message/tool_calls/0/function/arguments"),
        (json!({"tools":tools,"tool_choice":"required"}),
            "</ernie:think><ernie:tool_call>\n<invoke name=\"get_weather\"><parameter name=\"city\">Oslo</parameter><parameter name=\"days\">9</parameter></invoke>\n</ernie:tool_call><|ernie:im_end|>",
            false, ""),
        (json!({"response_format":{"type":"json_schema","json_schema":{"name":"r","strict":true,"schema":schema}}}),
            "</ernie:think>{\"city\":\"Oslo\",\"days\":2}<|ernie:im_end|>", true, "/choices/0/message/content"),
        (json!({"response_format":{"type":"json_schema","json_schema":{"name":"r","strict":true,"schema":schema}}}),
            "</ernie:think>{\"city\":\"Oslo\",\"days\":9}<|ernie:im_end|>", false, ""),
    ] {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
        let app = router_for_model(tx, NativeLimits::default(), Arc::new(std::sync::Mutex::new(Value::Null)),
            std::time::Duration::from_secs(25), ConsoleHub::disabled(), fixture_profile());
        let mut body = json!({"model":"ernie-test","messages":[{"role":"user","content":"Weather?"}]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let task = tokio::spawn(app.oneshot(axum::http::Request::post("/v1/chat/completions")
            .header("content-type", "application/json").body(axum::body::Body::from(body.to_string())).unwrap()));
        let Some(request) = rx.recv().await else {
            let response = task.await.unwrap().unwrap();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            panic!("{extra}: refused before the engine: {}", String::from_utf8_lossy(&bytes));
        };
        assert!(request.constraint.is_some(), "{extra}");
        request.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
            prompt_usage: PromptUsage { prompt_tokens: 10, prompt_cache_hit_tokens: 0 } })).unwrap();
        for piece in reply.split_inclusive('>') {
            request.events.send(Ok(InferenceChunk::Text { content: piece.into(), content_tokens: 1 })).unwrap();
        }
        request.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop })).unwrap();
        let response = task.await.unwrap().unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let text = String::from_utf8_lossy(&bytes);
        if ok {
            assert_eq!(status, axum::http::StatusCode::OK, "{text}");
            let result: Value = serde_json::from_slice(&bytes).unwrap();
            let value = result.pointer(path).and_then(Value::as_str).and_then(|v| serde_json::from_str::<Value>(v).ok())
                .unwrap_or_else(|| panic!("{extra}: {text}"));
            assert_eq!(value["city"], "Oslo", "{text}");
        } else {
            assert!(!status.is_success(), "{reply}: {text}");
        }
    }
}

/// Startup validates the shipped renderer, parser and tokenizer structurally:
/// the real snapshot passes, and each protocol change is refused.
#[test]
#[ignore = "requires the installed pinned ERNIE tokenizer/chat snapshot"]
fn installed_ernie_structural_validation_refuses_protocol_changes() -> Result<()> {
    let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_SNAPSHOT")?);
    let encoding = ErnieEncoding::from_snapshot(&snapshot)?;
    let fixture = super::fixtures::encoding();
    assert_eq!((encoding.eos_token_ids(), encoding.think_close_token_id(), encoding.stop_token_ids(false)),
        (fixture.eos_token_ids(), fixture.think_close_token_id(), fixture.stop_token_ids(false)));
    let files = ["encoding_ernie.py", "decoding_ernie.py", "tokenizer.json", "tokenizer_config.json", "generation_config.json"];
    let mutate = |file: &str, edit: &dyn Fn(String) -> String| -> Result<String> {
        let copy = tempfile::tempdir()?;
        for name in files {
            let text = std::fs::read_to_string(snapshot.join(name))?;
            std::fs::write(copy.path().join(name), if name == file { edit(text) } else { text })?;
        }
        Ok(format!("{:#}", ErnieEncoding::from_snapshot(copy.path()).expect_err("protocol change accepted")))
    };
    assert!(mutate("encoding_ernie.py", &|s| s.replace("CALL = \"<ernie:tool_call>\"", "CALL = \"<tool_call>\""))?.contains("CALL"));
    assert!(mutate("encoding_ernie.py", &|s| s.replace("(\"low\", \"medium\", \"high\")", "(\"low\", \"high\")"))?.contains("efforts"));
    assert!(mutate("decoding_ernie.py", &|s| s.replace("<parameter\\s+name=", "<param\\s+name="))?.contains("grammar"));
    assert!(mutate("tokenizer_config.json", &|s| s.replace("ErnieChatTokenizer", "Other"))?.contains("class"));
    assert!(mutate("tokenizer.json", &|s| s.replace("<ernie:tool_output>", "<ernie:tool_out>"))?.contains("tool_output"));
    assert!(mutate("generation_config.json", &|s| s.replace("\"eos_token_id\": [", "\"eos_token_id\": [9, "))?.contains("EOS"));
    Ok(())
}

/// Actual official checkpoint token identity, including injected marker
/// spellings in caller text. No model weights, GPU, or runtime Python.
#[test]
#[ignore = "requires the installed pinned ERNIE tokenizer/chat snapshot"]
fn installed_ernie_official_token_ids_match_api_build() -> Result<()> {
    let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_SNAPSHOT")?);
    let encoding = Arc::new(ErnieEncoding::from_snapshot(&snapshot)?);
    let profile = ModelProfile::new("ernie-test", ModelEncoding::Ernie55Flash(encoding.clone())).with_tokenizer(&snapshot)?;
    for body in [
        json!({"model":"ernie-test","messages":[{"role":"user","content":"A"}],"reasoning_effort":"none"}),
        json!({"model":"ernie-test","messages":[{"role":"user","content":"A"}],"functions":[{"name":"legacy"}]}),
    ] {
        let error = match build(&profile, NativeLimits::default(), &axum::http::HeaderMap::new(), body) {
            Ok(_) => anyhow::bail!("unsupported ERNIE request accepted"),
            Err(error) => error,
        };
        assert_eq!(error.status, axum::http::StatusCode::BAD_REQUEST);
    }
    assert!(profile.encoding.supports_tools());
    let cases = goldens();
    assert_eq!(json!(encoding.eos_token_ids()), cases["eos"]);
    for case in cases["cases"].as_array().unwrap() {
        let body = body(case);
        let built = build(&profile, NativeLimits::default(), &axum::http::HeaderMap::new(), body)
            .map_err(|e| anyhow::anyhow!("{}: {:?}", case["name"], e))?;
        assert_eq!(built.prompt(), case["prompt"].as_str().unwrap(), "{}", case["name"]);
        let ids = cuteafd_loader_io::encode_tokenizer_prompt(&snapshot, built.prompt(), &built.literal_spans)?;
        assert_eq!(json!(ids), case["ids"], "{}", case["name"]);
        // No tools: EOS plus both tool-call markers, which end the turn.
        assert_eq!(built.stop_token_ids, encoding.stop_token_ids(false));
        let eos: Vec<u32> = serde_json::from_value(cases["eos"].clone())?;
        assert!(eos.iter().all(|id| built.stop_token_ids.contains(id)) && built.stop_token_ids.len() == eos.len() + 2);
        assert!(built.constraint.is_none() && !built.has_media());
    }
    // Tool prompts through the API equal the renderer's, and every renderer
    // marker encodes as its single added token.
    let added: Vec<u32> = tool_goldens()["added_tokens"].as_array().unwrap().iter().map(|t| t["id"].as_u64().unwrap() as u32).collect();
    for case in tool_goldens()["cases"].as_array().unwrap() {
        // Chat Completions carries arguments as a JSON string (the renderer also takes objects).
        if case["name"] == "tool_object_arguments" { continue; }
        let built = build(&profile, NativeLimits::default(), &axum::http::HeaderMap::new(), tool_body(case))
            .map_err(|e| anyhow::anyhow!("{}: {:?}", case["name"], e))?;
        assert_eq!(built.prompt(), case["prompt"].as_str().unwrap(), "{}", case["name"]);
        let ids = cuteafd_loader_io::encode_tokenizer_prompt(&snapshot, built.prompt(), &built.literal_spans)?;
        let controls: usize = case["segments"].as_array().unwrap().iter().filter(|s| s["control"] == true)
            .map(|s| tool_goldens()["added_tokens"].as_array().unwrap().iter()
                .map(|t| s["text"].as_str().unwrap().matches(t["content"].as_str().unwrap()).count()).sum::<usize>()).sum();
        assert_eq!(ids.iter().filter(|id| added.contains(id)).count(), controls, "{}", case["name"]);
        assert_eq!(built.stop_token_ids, encoding.stop_token_ids(true));
    }
    Ok(())
}

#[test]
fn stop_policy_continues_past_eos_and_post_eos_protocol_markers_without_error() {
    use crate::openai::chat::glm5::TextParser;
    use deepseek_recipe::stream::OutputChunk;

    // Default policy still fails on unexpected `<|ernie:im_start|>` after content.
    let mut strict = ErnieOutputParser::new(ErnieParserOptions {
        thinking: false,
        tools: None,
        stop_sequences: vec![],
    })
    .unwrap();
    let _ = strict.push(&format!("Hello{START}user\nnext"));
    assert!(strict.error().is_some());

    // ignore_eos=true: drops END, MASK, START, THINK, CALL/CALL_END (no tools) cleanly.
    let ignore = cuteafd_core::StopPolicy { ignore_eos: true, min_tokens: 0 };
    let wire = format!(
        "plan{THINK_END}first{END}{START}user\nhi{MASK}{THINK}again{CALL}x{CALL_END}tail"
    );
    for step in [1usize, 5, wire.len()] {
        let mut parser = ErnieOutputParser::new(ErnieParserOptions {
            thinking: true,
            tools: None,
            stop_sequences: vec![],
        })
        .unwrap()
        .with_stop_policy(ignore);
        let mut chunks = Vec::new();
        let chars: Vec<char> = wire.chars().collect();
        for win in chars.chunks(step) {
            let s: String = win.iter().collect();
            chunks.extend(parser.push(&s));
        }
        chunks.extend(parser.finish());
        assert_eq!(parser.error(), None, "step={step}");
        assert_eq!(parser.stop(), None, "step={step}");
        let text: String = chunks
            .iter()
            .filter_map(|c| match c {
                OutputChunk::Raw { content } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "firstuser\nhiagainxtail", "step={step}");
    }

    // min_tokens>0: once min_tokens passes (`set_stop_suppressed(false)`), `<|ernie:im_start|>`
    // still drops without error, while a later `END` terminates cleanly.
    let mut min_parser = ErnieOutputParser::new(ErnieParserOptions {
        thinking: false,
        tools: None,
        stop_sequences: vec![],
    })
    .unwrap()
    .with_stop_policy(cuteafd_core::StopPolicy { ignore_eos: false, min_tokens: 2 });
    let mut out = min_parser.push(&format!("a{END}{START}b"));
    assert_eq!(min_parser.error(), None);
    assert_eq!(min_parser.stop(), None);
    min_parser.set_stop_suppressed(false);
    out.extend(min_parser.push(&format!("{START}c{END}trailing")));
    out.extend(min_parser.finish());
    assert_eq!(min_parser.error(), None);
    assert!(matches!(min_parser.stop(), Some(GlmStop::Marker(m)) if m == END));
    let text: String = out
        .iter()
        .filter_map(|c| match c {
            OutputChunk::Raw { content } => Some(content.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "abc");
}
