use super::*;
use serde_json::json;
use crate::openai::{ModelEncoding, ModelProfile, NativeLimits, build};

fn goldens() -> Value { serde_json::from_str(include_str!("fixtures/goldens.json")).unwrap() }

fn body(case: &Value) -> Value {
    let mut body = json!({"model":"ernie-test", "messages":case["messages"]});
    body.as_object_mut().unwrap().extend(case["options"].as_object().unwrap().clone());
    body
}

#[test]
fn official_ernie_render_and_source_segments() {
    for case in goldens()["cases"].as_array().unwrap() {
        let body = body(case);
        let segments = render_segments(&body, &thinking(&body).unwrap()).unwrap();
        assert_eq!(segments.text(), case["prompt"].as_str().unwrap(), "{}", case["name"]);
        // The pinned renderer's control/source distinction is part of the
        // protocol, not just its flattened string.
        // The official training renderer also keeps assistant-mask boundaries;
        // inference coalesces those when the origin trust bit is identical.
        let mut expected = Segments::default();
        for segment in case["segments"].as_array().unwrap() {
            expected.append(segment["text"].as_str().unwrap(), segment["control"].as_bool().unwrap());
        }
        assert_eq!(segments.0, expected.0, "{}", case["name"]);
    }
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

#[test]
fn official_ernie_generated_text_all_split_boundaries() {
    for case in goldens()["outputs"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        for split in (0..=text.len()).filter(|&i| text.is_char_boundary(i)) {
            let mut parser = ErnieOutputParser::new(case["thinking"].as_bool().unwrap(), vec![]);
            let chunks = parser.push(&text[..split]).into_iter()
                .chain(parser.push(&text[split..])).chain(parser.finish());
            let (mut reasoning, mut answer) = (String::new(), String::new());
            for chunk in chunks {
                match chunk {
                    OutputChunk::Reasoning { content } => reasoning.push_str(&content),
                    OutputChunk::Raw { content } => answer.push_str(&content),
                    _ => panic!("unexpected text parser output"),
                }
            }
            assert_eq!(reasoning, case["reasoning"].as_str().unwrap(), "{} at {split}", case["name"]);
            assert_eq!(answer, case["content"].as_str().unwrap(), "{} at {split}", case["name"]);
            assert_eq!(parser.stop().is_some(), case["complete"].as_bool().unwrap());
            assert!(parser.error().is_none(), "{} at {split}", case["name"]);
        }
    }
}

#[test]
fn ernie_refuses_unqualified_surfaces_and_stops_only_on_answer() {
    for unsupported in [
        json!({"tools":[{"type":"function","function":{"name":"a"}}]}),
        json!({"response_format":{"type":"json_object"}}),
        json!({"functions":[{"name":"legacy"}]}),
        json!({"function_call":"auto"}),
        json!({"continue_final_message":true}),
        json!({"messages":[{"role":"assistant","content":"a","tool_calls":[{"id":"a"}]}]}),
        json!({"chat_template_kwargs":{"unsupported":true}}),
        json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}),
        json!({"messages":[{"role":"tool","content":"data"}]}),
    ] {
        let mut body = json!({"messages":[{"role":"user","content":"A"}]});
        body.as_object_mut().unwrap().extend(unsupported.as_object().unwrap().clone());
        assert!(validate_text_request(&body).is_err());
    }
    let mut parser = ErnieOutputParser::new(true, vec!["STOP".into()]);
    assert_eq!(parser.push("STOP</ernie:think>answerST").len(), 2);
    assert!(parser.stop().is_none());
    assert!(parser.push("OPtail").is_empty());
    assert!(matches!(parser.stop(), Some(GlmStop::Sequence(s)) if s == "STOP"));
    // Other generated protocol markers stay errors.
    let mut parser = ErnieOutputParser::new(false, vec![]);
    parser.push("answer<|ernie:im_start|>");
    assert!(parser.error().is_some());
    let mut parser = ErnieOutputParser::new(true, vec![]);
    parser.push("reasoning<|ernie:im_end|>");
    assert!(parser.error().is_some());
}

/// With no tools declared the engine stops at either call marker; the parser's
/// clean stop below is the backstop (e.g. a marker split across chunks).
#[test]
fn ernie_stop_ids_add_the_call_markers_when_no_tools_are_declared() {
    let (eos, calls) = ([2u32, 8], [11u32, 12]);
    assert_eq!(super::stop_token_ids(&eos, calls, false), vec![2, 8, 11, 12]);
    assert_eq!(super::stop_token_ids(&eos, calls, true), vec![2, 8]);
}

/// Text-only serving: a generated call marker ends the turn as a plain stop,
/// keeping the text before it and dropping the marker and everything after.
#[test]
fn ernie_generated_call_markers_end_a_text_only_turn() {
    let collect = |thinking: bool, chunks: &[&str]| {
        let mut parser = ErnieOutputParser::new(thinking, vec![]);
        let mut out: Vec<OutputChunk> = chunks.iter().flat_map(|chunk| parser.push(chunk)).collect();
        out.extend(parser.finish());
        let (mut reasoning, mut answer) = (String::new(), String::new());
        for chunk in out {
            match chunk {
                OutputChunk::Reasoning { content } => reasoning.push_str(&content),
                OutputChunk::Raw { content } => answer.push_str(&content),
                _ => panic!("unexpected text parser output"),
            }
        }
        (reasoning, answer, parser.stop().cloned(), parser.error(), parser.tool_calls())
    };
    for marker in ["<ernie:tool_call>", "</ernie:tool_call>"] {
        let (head, tail) = marker.split_at(7);
        for chunks in [
            vec!["visible ", marker, "{\"name\":\"f\"}"],
            vec!["visible ", head, tail, "trailing"],
            vec![&format!("visible {marker}trailing text")[..]],
        ] {
            let (reasoning, answer, stop, error, calls) = collect(false, &chunks);
            assert_eq!((reasoning.as_str(), answer.as_str(), error, calls), ("", "visible ", None, 0), "{chunks:?}");
            assert!(matches!(stop, Some(GlmStop::Marker(ref m)) if m == marker), "{chunks:?}");
        }
        // In reasoning, before any visible text.
        let (reasoning, answer, stop, error, calls) = collect(true, &["thought ", head, tail, " after"]);
        assert_eq!((reasoning.as_str(), answer.as_str(), error, calls), ("thought ", "", None, 0));
        assert!(matches!(stop, Some(GlmStop::Marker(ref m)) if m == marker));
        // After reasoning ended, in the visible answer.
        let (reasoning, answer, stop, error, _) = collect(true, &["thought</ernie:think>", "answer", marker, "x"]);
        assert_eq!((reasoning.as_str(), answer.as_str(), error), ("thought", "answer", None));
        assert!(matches!(stop, Some(GlmStop::Marker(ref m)) if m == marker));
    }
    // A normal end is unchanged.
    let (reasoning, answer, stop, error, _) = collect(true, &["thought</ernie:think>answer<|ernie:im_end|>"]);
    assert_eq!((reasoning.as_str(), answer.as_str(), error), ("thought", "answer", None));
    assert!(matches!(stop, Some(GlmStop::Marker(ref m)) if m == "<|ernie:im_end|>"));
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
        // Declared text-only (`supports_tools`): a tool request is still refused.
        json!({"model":"ernie-test","messages":[{"role":"user","content":"A"}],"tools":[{"type":"function",
            "function":{"name":"get_weather","parameters":{"type":"object","properties":{}}}}]}),
    ] {
        let error = match build(&profile, NativeLimits::default(), &axum::http::HeaderMap::new(), body) {
            Ok(_) => anyhow::bail!("unsupported ERNIE request accepted"),
            Err(error) => error,
        };
        assert_eq!(error.status, axum::http::StatusCode::BAD_REQUEST);
    }
    assert!(!profile.encoding.supports_tools());
    let cases = goldens();
    assert_eq!(json!(encoding.eos_token_ids()), cases["eos"]);
    for case in cases["cases"].as_array().unwrap() {
        let body = body(case);
        let built = build(&profile, NativeLimits::default(), &axum::http::HeaderMap::new(), body)
            .map_err(|e| anyhow::anyhow!("{}: {:?}", case["name"], e))?;
        assert_eq!(built.prompt(), case["prompt"].as_str().unwrap(), "{}", case["name"]);
        let ids = cuteafd_loader::encode_tokenizer_prompt(&snapshot, built.prompt(), &built.literal_spans)?;
        assert_eq!(json!(ids), case["ids"], "{}", case["name"]);
        // Text-only: EOS plus both tool-call markers, which end the turn.
        assert_eq!(built.stop_token_ids, encoding.stop_token_ids(false));
        let eos: Vec<u32> = serde_json::from_value(cases["eos"].clone())?;
        assert!(eos.iter().all(|id| built.stop_token_ids.contains(id)) && built.stop_token_ids.len() == eos.len() + 2);
        assert!(built.constraint.is_none() && !built.has_media());
    }
    Ok(())
}
