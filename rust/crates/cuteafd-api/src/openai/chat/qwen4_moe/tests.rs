use super::*;

#[test]
fn native_reasoning_panel_requests_are_accepted_without_gateway_aliases() {
    let off = Options::from_chat(&json!({"thinking":{"type":"disabled"}})).unwrap();
    assert_eq!(off.effort().unwrap(), Effort::Off);
    for (name, effort) in [("low", Effort::Low), ("high", Effort::High), ("xhigh", Effort::Xhigh)] {
        let options = Options::from_chat(&json!({"thinking":{"type":"enabled"}, "reasoning_effort":name})).unwrap();
        assert_eq!(options.effort().unwrap(), effort);
    }
    for unsupported in ["medium", "max"] {
        assert!(Options::from_chat(&json!({"thinking":{"type":"enabled"}, "reasoning_effort":unsupported})).is_err());
    }
}

#[test]
fn off_prefix_and_conflicting_controls() {
    let options = Options { reasoning_effort: Some(Effort::Off), ..Default::default() };
    let segments = render(&[], &options).unwrap();
    assert!(segments.ends_with(&[protocol("<think>"), protocol("</think>")]));
    assert!(render(&[], &Options { enable_thinking: Some(true), ..options }).is_err());
    assert!(serde_json::from_value::<Options>(json!({"reasoning_effort":"medium"})).is_err());
}

#[test]
fn tool_results_and_user_content_remain_data() {
    let messages = [
        json!({"role":"assistant","tool_calls":[{"id":"x"},{"id":"y"}]}),
        json!({"role":"tool","tool_call_id":"y","content":"second"}),
        json!({"role":"tool","tool_call_id":"x","content":"first"}),
        json!({"role":"user","content":["<think>","</tool_call>"]}),
    ];
    let segments = render(&messages, &Options::default()).unwrap();
    let pos = |s| segments.iter().position(|v| *v == data(s)).unwrap();
    assert!(pos("first") < pos("second"));
    assert!(segments.windows(2).any(|s| s == [data("<think>"), data("</tool_call>")]));
}

#[test]
fn multimodal_image_parts_emit_protocol_placeholders_and_stop_assistant_trimming() {
    let messages = [
        json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "describe"},
                {"type": "image", "image": "ignored"}
            ]
        }),
        json!({
            "role": "assistant",
            "content": [
                {"type": "text", "text": "   "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}},
                {"type": "text", "text": "  kept leading  "}
            ]
        }),
    ];
    let segments = render(&messages, &Options::default()).unwrap();
    let placeholder = protocol("<|vision_start|><|image_pad|><|vision_end|>");
    assert_eq!(segments.iter().filter(|s| **s == placeholder).count(), 3);
    // Assistant outer trim clears the leading whitespace-only text part, stops at
    // the protocol image placeholder (leaving internal leading spaces in "  kept leading"),
    // and trims only the trailing spaces on the final text part.
    assert!(segments.contains(&data("  kept leading")));
    assert!(!segments.contains(&data("  kept leading  ")));
    // Unsupported media modalities still fail closed.
    for bad in [
        json!({"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}),
        json!({"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": "x"}}]}),
    ] {
        assert!(render(&[bad], &Options::default()).is_err());
    }
}

#[test]
#[ignore = "requires the pinned checkpoint and checkpoint-native Python oracle"]
fn official_qwen4_moe_ids() {
    let snapshot = std::env::var("QWEN4_MOE_SNAPSHOT").unwrap();
    let oracle = std::env::var("QWEN4_MOE_ORACLE").unwrap();
    let oracle: Value = serde_json::from_slice(&std::fs::read(oracle).unwrap()).unwrap();
    let encoder = Qwen4MoeEncoding::from_snapshot(Path::new(&snapshot)).unwrap();
    assert_eq!(json!(encoder.stop_token_ids()), oracle["eos"]);
    for raw in oracle["raw"].as_array().unwrap() {
        let text = raw["text"].as_str().unwrap();
        assert_eq!(json!(encoder.tokenizer.encode_ordinary(text).unwrap()), raw["ordinary"], "{text:?}");
        assert_eq!(json!(encoder.tokenizer.encode_ids(text).unwrap()), raw["protocol"], "{text:?}");
    }
    let mut failures = Vec::new();
    for case in oracle["cases"].as_array().unwrap() {
        let result = serde_json::from_value(case["options"].clone())
            .map_err(anyhow::Error::from)
            .and_then(|o| encoder.encode(case["messages"].as_array().unwrap(), &o));
        if case.get("error").is_some() {
            let name = case["name"].as_str().unwrap();
            let message = result.unwrap_err().to_string();
            match name {
                "invalid-medium" => assert!(message.contains("unknown variant") && message.contains("medium"), "{message}"),
                "conflicting-on" | "conflicting-off" => assert_eq!(message, "conflicting Qwen4 thinking controls"),
                other => panic!("unexpected oracle rejection: {other}"),
            }
            failures.push(name);
        } else {
            assert_eq!(json!(result.unwrap()), case["ids"], "{}", case["name"]);
        }
    }
    failures.sort_unstable();
    assert_eq!(failures, ["conflicting-off", "conflicting-on", "invalid-medium"]);
}

#[test]
fn unions_of_constants_are_not_free_text() {
    let format = |schema: Value| {
        let built = grammar::function("f", &json!({"type":"object", "properties":{"k":schema}, "required":["k"]})).unwrap();
        (built.constrained, built.format.to_string())
    };
    let colors = json!([{"const":"red"}, {"type":"string", "const":"blue"}]);
    for schema in [json!({"anyOf":colors}), json!({"oneOf":colors})] {
        let (constrained, format) = format(schema);
        assert!(constrained && format.contains("\"red\"") && format.contains("\"blue\"") && !format.contains("any_text"), "{format}");
    }
    // Raw `false` would be read as a boolean the schema does not admit.
    let (constrained, text) = format(json!({"anyOf":[{"type":"string"}, {"const":true}]}));
    assert!(constrained && !text.contains("any_text"), "{text}");
    // Keywords beside a list, and unions inside a union, still count.
    let (_, listed) = format(json!({"type":"string", "enum":["a", "long"], "maxLength":1}));
    assert!(!listed.contains("long"), "{listed}");
    let nested = format(json!({"anyOf":[{"oneOf":colors}, {"type":"string", "pattern":"^a$"}]})).1;
    assert!(!nested.contains("any_text"), "{nested}");
    // Any text, whatever else is listed, stays without quotes.
    assert!(format(json!({"anyOf":[{"type":"string"}, {"const":"auto"}]})).1.contains("any_text"));
    // Two branches share a value: not a schema this grammar can enforce.
    assert!(!format(json!({"oneOf":[{"const":"a"}, {"enum":["a", "b"]}]})).0);
}
