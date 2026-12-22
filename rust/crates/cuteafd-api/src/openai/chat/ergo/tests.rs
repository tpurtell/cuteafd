use super::{fixtures::encoding, *};
use crate::openai::{build, ModelEncoding, ModelProfile, NativeLimits, chat::glm5::TextParser};
use deepseek_recipe::stream::OutputChunk;
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::{Value, json};
use std::sync::Arc;

fn goldens() -> Value { serde_json::from_str(include_str!("fixtures/goldens.json")).unwrap() }
fn names(body: &Value) -> Vec<String> {
    body["tools"].as_array().into_iter().flatten()
        .map(|tool| tool["function"]["name"].as_str().unwrap().to_owned()).collect()
}

#[test]
fn native_template_matches_pinned_vendor_prompt_bytes() {
    let encoding = encoding();
    for case in goldens()["cases"].as_array().unwrap() {
        let body = &case["body"];
        let prompt = encoding.render(body, case["thinking"].as_bool().unwrap(), &names(body)).unwrap();
        assert_eq!(prompt, case["prompt"].as_str().unwrap(), "{}", case["name"]);
    }
}

fn definitions() -> Vec<ToolDefinition> {
    ["lookup", "refresh"].into_iter().map(|name| ToolDefinition {
        name: name.into(), description: None, parameters: json!({"type":"object"}), strict: None,
    }).collect()
}

#[test]
fn vendor_history_calls_parse_at_every_split_and_keep_unicode_and_order() {
    let goldens = goldens();
    let prompt = goldens["cases"].as_array().unwrap().iter().find(|c| c["name"] == "tools_history")
        .unwrap()["prompt"].as_str().unwrap();
    // Actual Jinja2-rendered assistant turn from the historical messages.
    let text = prompt.split_once("Assistant<ctrl0><ctrl1>").unwrap().1.split_once("<ctrl100>").unwrap().0;
    for cut in text.char_indices().map(|(i,_)| i).chain([text.len()]) {
        let mut parser = ErgoOutputParser::new(ErgoParserOptions { thinking: true, tools: Some(definitions()), stop_sequences: Vec::new() });
        let mut chunks = parser.push(&text[..cut]);
        chunks.extend(parser.push(&text[cut..]));
        chunks.extend(parser.push(END));
        chunks.extend(parser.finish());
        assert!(parser.error().is_none(), "cut={cut} {:?}", parser.error());
        let (mut thinking, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for chunk in chunks {
            match chunk {
                OutputChunk::Reasoning { content } => thinking.push_str(&content),
                OutputChunk::Raw { content: raw } => content.push_str(&raw),
                OutputChunk::ToolCall { tool_name, arguments } => calls.push((tool_name, serde_json::from_str::<Value>(&arguments).unwrap())),
                _ => panic!("unexpected output chunk"),
            }
        }
        assert_eq!(thinking, "Plan. ");
        assert_eq!(content, "Checking ");
        assert_eq!(calls, vec![("lookup".into(), json!({"query":"a","count":2})), ("refresh".into(), json!({}))]);
        assert_eq!(parser.tool_calls(), 2);
        assert!(parser.stop().is_some());
    }
}

#[test]
fn malformed_truncated_unknown_and_disabled_tools_do_not_emit_calls() {
    for text in [
        "<ctrl3>{\"name\":\"lookup\",\"arguments\":{",
        "<ctrl3>{\"name\":\"other\",\"arguments\":{}}<ctrl4>",
        "<ctrl3>{\"name\":\"lookup\",\"arguments\":[1]}<ctrl4>",
        "<ctrl3>{\"name\":\"lookup\",\"arguments\":{}}<ctrl100>",
    ] {
        let mut parser = ErgoOutputParser::new(ErgoParserOptions { tools: Some(definitions()), ..Default::default() });
        assert!(parser.push(text).is_empty());
        assert!(parser.finish().is_empty());
        assert_eq!(parser.tool_calls(), 0);
        assert!(parser.error().is_some(), "{text}");
    }
    let mut parser = ErgoOutputParser::new(ErgoParserOptions::default());
    assert!(parser.push("<ctrl3>{\"name\":\"lookup\",\"arguments\":{}}<ctrl4>").is_empty());
    assert_eq!(parser.tool_calls(), 0);
    assert!(parser.stop().is_some());
}

#[test]
fn tool_literals_and_stop_delimiters_survive_split_streaming() {
    let mut parser = ErgoOutputParser::new(ErgoParserOptions { tools: Some(definitions()),
        stop_sequences: vec!["END".into()], ..Default::default() });
    let mut chunks = parser.push("<ctrl3>{\"name\":\"lookup\",\"arguments\":{\"query\":\"<ctrl4>");
    chunks.extend(parser.push(" Ω\"}}<ctrl4>tailE"));
    chunks.extend(parser.push("NDdiscarded"));
    assert!(parser.error().is_none());
    assert_eq!(parser.tool_calls(), 1);
    match &chunks[0] {
        OutputChunk::ToolCall { arguments, .. } => assert_eq!(serde_json::from_str::<Value>(arguments).unwrap()["query"], "<ctrl4> Ω"),
        _ => panic!("tool call missing"),
    }
    assert!(matches!(&chunks[1], OutputChunk::Raw { content } if content == "tail"));
    assert!(matches!(parser.stop(), Some(crate::openai::chat::glm5::parser::GlmStop::Sequence(s)) if s == "END"));
}

#[test]
fn shared_request_builder_uses_native_tokens_and_tool_grammar() {
    let profile = ModelProfile::new("ergo-test", ModelEncoding::Ergo(Arc::new(encoding())));
    let request = |extra: Value| {
        let mut body = json!({"model":"ergo-test", "messages":[{"role":"user","content":"Look up Taipei. Answer in JSON."}]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        build(&profile, NativeLimits::default(), &axum::http::HeaderMap::new(), body)
            .unwrap_or_else(|e| panic!("{}",e.message))
    };
    let plain = request(json!({"enable_thinking":false}));
    assert!(plain.prompt().ends_with("Assistant<ctrl0><ctrl1><ctrl2>"));
    assert_eq!(plain.stop_token_ids, vec![1,7,10,11,248]);
    let tool = json!({"type":"function","function":{"name":"lookup","strict":true,
        "parameters":{"type":"object","properties":{"query":{"type":"string"}},
            "required":["query"],"additionalProperties":false}}});
    let required = request(json!({"tools":[tool],"tool_choice":"required","parallel_tool_calls":false}));
    assert!(required.prompt().ends_with("Assistant<ctrl0><ctrl1>"));
    assert!(required.prompt().contains("The tool definition is:"));
    assert_eq!(required.stop_token_ids, vec![1,7,248]);
    let wire: Value = serde_json::from_str(&required.constraint.as_ref().unwrap().0).unwrap();
    let elements = &wire["format"]["elements"];
    assert_eq!(elements[1]["token"], 9);
    let tag = &elements[2]["tags"][0];
    assert_eq!(tag["begin"], CALL);
    assert_eq!(tag["end"], CALL_CLOSE);
    assert_eq!(tag["content"]["json_schema"]["properties"]["name"]["const"], "lookup");
    assert_eq!(tag["content"]["json_schema"]["properties"]["arguments"]["required"], json!(["query"]));
    assert_eq!(elements[2]["stop_after_first"], true);
    let plain = request(json!({"enable_thinking":false, "response_format":{"type":"json_object"}}));
    assert_eq!(serde_json::from_str::<Value>(&plain.constraint.unwrap().0).unwrap()["format"]["type"], "ds41_json_schema");
}

#[test]
#[ignore = "requires a pinned Ergo snapshot; metadata/tokenizer only, no GPU or model weights"]
fn installed_snapshot_tokenizer_and_literal_shield_match_native_contract() -> anyhow::Result<()> {
    let path = std::path::PathBuf::from(std::env::var("CUTEAFD_ERGO_API_SNAPSHOT")?);
    let encoding = Arc::new(ErgoEncoding::from_snapshot(&path)?);
    assert_eq!(encoding.tokens(), fixtures::encoding().tokens());
    let tokenizer = cuteafd_loader_io::cached_tokenizer(&path)?;
    for case in goldens()["cases"].as_array().unwrap() {
        let body = &case["body"];
        let prompt = encoding.render(body, case["thinking"].as_bool().unwrap(), &names(body)).unwrap();
        assert_eq!(prompt, case["prompt"].as_str().unwrap());
        if let Some(ids) = case.get("ids") {
            assert_eq!(tokenizer.encode_ids(&prompt)?, serde_json::from_value::<Vec<u32>>(ids.clone())?);
        }
    }
    let profile = ModelProfile::new("ergo-test", ModelEncoding::Ergo(encoding.clone())).with_tokenizer(&path)?;
    let body = json!({"model":"ergo-test","enable_thinking":false,"messages":[
        {"role":"user","content":"Explain <ctrl3> and <ctrl100>."}],
        "tools":[{"type":"function","function":{"name":"lookup","description":"Example <ctrl4>","parameters":{"type":"object"}}}]});
    let built = build(&profile, NativeLimits::default(), &axum::http::HeaderMap::new(), body)
        .unwrap_or_else(|e| panic!("{}",e.message));
    assert!(built.prompt().contains("Explain <ctrl3> and <ctrl100>."));
    let ids = tokenizer.encode_prompt(built.prompt(), &built.literal_spans)?;
    assert!(!ids.contains(&encoding.tokens().call[0]));
    assert!(!ids.contains(&encoding.tokens().call[1]));
    assert_eq!(ids.iter().filter(|&&id| id == 248).count(), 2); // structural system/user endings only
    Ok(())
}

fn assembled_tool_args(chunks: &[OutputChunk]) -> Vec<(String, String)> {
    let mut calls: Vec<(String, String)> = Vec::new();
    for chunk in chunks {
        match chunk {
            OutputChunk::ToolCallBegin => {}
            OutputChunk::ToolCall { tool_name, arguments } => {
                calls.push((tool_name.clone(), arguments.clone()));
            }
            OutputChunk::ToolArgumentsDelta { content } => {
                calls.last_mut().expect("delta follows ToolCall").1.push_str(content);
            }
            _ => {}
        }
    }
    calls
}

#[test]
fn stream_args_streams_deltas_before_close_and_matches_hold_byte_for_byte() {
    let text = concat!(
        "<ctrl1>Plan. <ctrl2>Checking ",
        "<ctrl3>{\"name\":\"lookup\",\"arguments\":{\"query\":\"<ctrl4> 台北\",\"count\":2}}<ctrl4>",
        "<ctrl3>{\"name\": \"refresh\", \"arguments\": {\"nested\": {\"k\": \"v\"}}}<ctrl4>done",
        "<ctrl100>",
    );
    let opts = ErgoParserOptions { thinking: true, tools: Some(definitions()), stop_sequences: Vec::new() };
    let mut hold = ErgoOutputParser::with_stream_args(opts.clone(), false);
    let mut hold_chunks = hold.push(text);
    hold_chunks.extend(hold.finish());
    assert!(hold.error().is_none());
    let hold_calls = assembled_tool_args(&hold_chunks);
    assert_eq!(hold.tool_calls(), 2);

    // Every single-cut split and single-character stream matches hold byte-for-byte.
    for cut in text.char_indices().map(|(i, _)| i).chain([text.len()]) {
        let mut streamed = ErgoOutputParser::with_stream_args(opts.clone(), true);
        let mut chunks = streamed.push(&text[..cut]);
        chunks.extend(streamed.push(&text[cut..]));
        chunks.extend(streamed.finish());
        assert!(streamed.error().is_none(), "cut={cut} {:?}", streamed.error());
        assert_eq!(streamed.tool_calls(), 2);
        assert_eq!(assembled_tool_args(&chunks), hold_calls, "cut={cut}");
    }

    // Prove argument deltas actually stream before the first `<ctrl4>` closes the call.
    let close = text.find("<ctrl4>done").unwrap();
    let mut incremental = ErgoOutputParser::with_stream_args(opts, true);
    let mut saw_delta_before_close = false;
    let mut chunks = Vec::new();
    for (idx, ch) in text.char_indices() {
        let step = incremental.push(&ch.to_string());
        if idx < close && step.iter().any(|c| matches!(c, OutputChunk::ToolArgumentsDelta { .. })) {
            saw_delta_before_close = true;
        }
        chunks.extend(step);
    }
    chunks.extend(incremental.finish());
    assert!(saw_delta_before_close);
    assert_eq!(assembled_tool_args(&chunks), hold_calls);
}

#[test]
fn stream_args_handles_undeclared_names_and_truncated_calls_safely() {
    let opts = ErgoParserOptions { tools: Some(definitions()), ..Default::default() };

    // Undeclared tool name never leaks ToolCallBegin / ToolCall / deltas and errors cleanly.
    let undeclared = "<ctrl3>{\"name\":\"other\",\"arguments\":{\"x\":1}}<ctrl4>";
    let mut p_un = ErgoOutputParser::with_stream_args(opts.clone(), true);
    let mut chunks = Vec::new();
    for ch in undeclared.chars() {
        chunks.extend(p_un.push(&ch.to_string()));
    }
    chunks.extend(p_un.finish());
    assert!(chunks.is_empty());
    assert_eq!(p_un.tool_calls(), 0);
    assert!(p_un.error().is_some());

    // Truncated streamed call fails cleanly and keeps tool_calls == 1 so finish/validator handles it.
    let truncated = "<ctrl3>{\"name\":\"lookup\",\"arguments\":{\"query\":\"abc";
    let mut p_tr = ErgoOutputParser::with_stream_args(opts.clone(), true);
    let mut tr_chunks = Vec::new();
    for ch in truncated.chars() {
        tr_chunks.extend(p_tr.push(&ch.to_string()));
    }
    tr_chunks.extend(p_tr.finish());
    assert!(tr_chunks.iter().any(|c| matches!(c, OutputChunk::ToolCallBegin)));
    assert!(tr_chunks.iter().any(|c| matches!(c, OutputChunk::ToolArgumentsDelta { .. })));
    assert!(p_tr.error().is_some());
    assert_eq!(p_tr.tool_calls(), 1);

    // Extra outer keys after arguments close are rejected and never receive a closing brace.
    let extra = "<ctrl3>{\"name\":\"lookup\",\"arguments\":{},\"extra\":1}<ctrl4>";
    let mut p_ex = ErgoOutputParser::with_stream_args(opts.clone(), true);
    let mut ex_chunks = p_ex.push(extra);
    ex_chunks.extend(p_ex.finish());
    assert!(p_ex.error().is_some());
    assert_eq!(p_ex.tool_calls(), 1);
    let assembled = assembled_tool_args(&ex_chunks);
    assert_eq!(assembled.len(), 1);
    assert!(serde_json::from_str::<Value>(&assembled[0].1).is_err(),
        "outer envelope error must leave streamed arguments incomplete: {:?}", assembled);

    // Length truncation mid-call clears pending call state without protocol error in both modes.
    for stream_args in [false, true] {
        let mut p_len = ErgoOutputParser::with_stream_args(opts.clone(), stream_args);
        let mut len_chunks = p_len.push(truncated);
        len_chunks.extend(p_len.finish_length());
        assert!(p_len.error().is_none(), "stream_args={stream_args} {:?}", p_len.error());
        if !stream_args {
            assert!(assembled_tool_args(&len_chunks).is_empty());
        } else {
            let args = assembled_tool_args(&len_chunks);
            assert_eq!(args.len(), 1);
            assert!(serde_json::from_str::<Value>(&args[0].1).is_err());
        }
    }
}

#[test]
fn multiline_tool_descriptions_and_whitespace_added_tokens_keep_valid_json() {
    let encoding = Arc::new(encoding());
    let mut profile = ModelProfile::new("ergo-test", ModelEncoding::Ergo(encoding.clone()));
    profile.literal_tokens = Arc::new(cuteafd_loader_io::LiteralTokens::new(
        ["\n", "\n\n", "\t", "\t\t", TURN, THINK, THINK_CLOSE, CALL, CALL_CLOSE, END, EOS]
            .into_iter()
            .map(str::to_owned),
    ));
    let body = json!({
        "model": "ergo-test",
        "enable_thinking": false,
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "First line.\nSecond line.\n\n\t\tIndented <ctrl4>",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Param line 1\nParam line 2",
                            "enum": ["a\nb", "c\t\td"],
                            "default": "a\nb"
                        }
                    }
                }
            }
        }],
        "messages": [
            {"role": "user", "content": "Makefile:\n\t\tcc -O2 main.c"},
            {"role": "assistant", "content": "Checking:\n\t\tresult", "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "lookup", "arguments": "{\"query\":\"a\\t\\tb\"}"}
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "out:\n\t\tok"},
            {"role": "user", "content": "Done.\t\tNow finish."}
        ]
    });
    let expected = encoding.render(&body, false, &["lookup".to_owned()]).unwrap();
    let built = build(&profile, NativeLimits::default(), &axum::http::HeaderMap::new(), body)
        .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(built.prompt(), expected);
    let json_block = built
        .prompt()
        .split_once("```json\n")
        .and_then(|(_, rest)| rest.split_once("\n```"))
        .map(|(block, _)| block)
        .expect("Ergo tool JSON fence");
    let parsed: Value = serde_json::from_str(json_block).expect("tool definition must be valid JSON");
    assert_eq!(
        parsed[0]["function"]["description"],
        "First line.\nSecond line.\n\n\t\tIndented <ctrl4>"
    );
    // Only real control spellings are shielded; `\n`, `\n\n`, `\t`, and `\t\t`
    // in both tool JSON and message/tool-result/assistant text stay unshielded.
    assert_eq!(
        built.literal_spans().iter().map(|r| &built.prompt()[r.clone()]).collect::<Vec<_>>(),
        vec!["<ctrl4>"]
    );
}

#[test]
fn stop_policy_continues_past_eos_and_ctrl1_without_error() {
    use crate::openai::chat::glm5::TextParser;
    use deepseek_recipe::stream::OutputChunk;

    // Default policy still fails on `<ctrl1>` after content.
    let mut strict = ErgoOutputParser::new(ErgoParserOptions {
        thinking: false,
        tools: None,
        stop_sequences: vec![],
    });
    let _ = strict.push(&format!("answer{THINK}again"));
    assert!(strict.error().is_some());

    // ignore_eos=true: drops `<eos>`, `<end>`, `<turn>`, `<ctrl1>` in content, and `<ctrl3>`/`<ctrl4>`.
    let ignore = cuteafd_core::StopPolicy { ignore_eos: true, min_tokens: 0 };
    let wire = format!("plan{THINK_CLOSE}hello{EOS}{THINK}second{TURN}{END}{CALL}more{CALL_CLOSE}!");
    for step in [1usize, 4, wire.len()] {
        let mut parser = ErgoOutputParser::new(ErgoParserOptions {
            thinking: true,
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
        assert_eq!(parser.error(), None, "step={step}");
        assert_eq!(parser.stop(), None, "step={step}");
        let text: String = chunks
            .iter()
            .filter_map(|c| match c {
                OutputChunk::Raw { content } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "hellosecondmore!", "step={step}");
    }

    // min_tokens>0: after min_tokens clears (`set_stop_suppressed(false)`), `<ctrl1>` still
    // drops without error while `<eos>` terminates cleanly.
    let mut min_p = ErgoOutputParser::new(ErgoParserOptions {
        thinking: false,
        tools: None,
        stop_sequences: vec![],
    })
    .with_stop_policy(cuteafd_core::StopPolicy { ignore_eos: false, min_tokens: 2 });
    let mut out = min_p.push(&format!("a{EOS}{THINK}b"));
    assert_eq!(min_p.error(), None);
    assert_eq!(min_p.stop(), None);
    min_p.set_stop_suppressed(false);
    out.extend(min_p.push(&format!("{THINK}c{EOS}ignored")));
    out.extend(min_p.finish());
    assert_eq!(min_p.error(), None);
    assert!(matches!(min_p.stop(), Some(crate::openai::chat::glm5::GlmStop::Marker(m)) if m == EOS));
    let text: String = out
        .iter()
        .filter_map(|c| match c {
            OutputChunk::Raw { content } => Some(content.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "abc");
}
