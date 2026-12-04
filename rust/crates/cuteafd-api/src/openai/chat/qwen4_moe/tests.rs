use super::*;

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
