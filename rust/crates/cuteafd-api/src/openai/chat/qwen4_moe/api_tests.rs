use super::*;
use crate::openai::chat::glm5::processor::TextParser;
use crate::openai::{
    ConsoleHub, InferenceChunk, InferenceFinishReason, ModelEncoding, ModelProfile, NativeLimits,
    NativeRequest, build, router_for_model,
};
use axum::{
    body::{Body, to_bytes},
    http::Request,
};
use deepseek_recipe::stream::OutputChunk;
use std::sync::{Arc, Mutex};
use tower::ServiceExt;

fn fixture() -> (Value, Arc<Qwen4MoeEncoding>, ModelProfile) {
    let oracle: Value =
        serde_json::from_slice(&std::fs::read(std::env::var("QWEN4_MOE_ORACLE").unwrap()).unwrap())
            .unwrap();
    let enc = Arc::new(
        Qwen4MoeEncoding::from_snapshot(Path::new(&std::env::var("QWEN4_MOE_SNAPSHOT").unwrap()))
            .unwrap(),
    );
    let profile = ModelProfile::new("q4", ModelEncoding::Qwen4Moe(enc.clone()));
    (oracle, enc, profile)
}

#[test]
#[ignore = "requires the pinned checkpoint and checkpoint-native Python oracle"]
fn official_qwen4_moe_request_ids() {
    let (oracle, enc, profile) = fixture();
    let build_request = |body| build(&profile, NativeLimits::default(), &Default::default(), body);
    assert!(profile.encoding.requires_generated_token_ids());
    if let Ok(dir) = std::env::var("QWEN4_MOE_GRAMMAR_OUT") {
        std::fs::write(
            Path::new(&dir).join("grammar-tokenizer.json"),
            enc.tokenizer.grammar_tokenizer_json().unwrap(),
        )
        .unwrap();
    }
    for case in oracle["cases"].as_array().unwrap().iter().filter(|c| {
        matches!(
            c["name"].as_str(),
            Some(
                "default-high"
                    | "low"
                    | "off"
                    | "xhigh"
                    | "official-readme"
                    | "invalid-medium"
                    | "conflicting-off"
                    | "conflicting-on"
            )
        )
    }) {
        let body = json!({"model":"q4","messages":case["messages"],"chat_template_kwargs":case["options"]});
        let built = build_request(body);
        if case.get("error").is_some() {
            assert!(built.is_err(), "{}", case["name"]);
        } else {
            let built = built.unwrap();
            assert_eq!(built.stop_token_ids, [248046, 248044]);
            assert_eq!(
                json!(
                    enc.tokenizer
                        .encode_prompt(&built.prompt, &built.literal_spans)
                        .unwrap()
                ),
                case["ids"]
            );
        }
    }
    let history = oracle["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "api-tool-history")
        .unwrap();
    let options = &history["options"];
    let body = json!({"model":"q4","messages":history["messages"],"tools":options["tools"],
        "reasoning_effort":options["reasoning_effort"],"chat_template_kwargs":{"preserve_thinking":true}});
    let built = build_request(body).unwrap();
    assert_eq!(
        json!(
            enc.tokenizer
                .encode_prompt(&built.prompt, &built.literal_spans)
                .unwrap()
        ),
        history["ids"]
    );
    for kwargs in [
        json!({"reasoning_effort":"medium"}),
        json!({"add_generation_prompt":false}),
        json!({"unknown":true}),
    ] {
        let body = json!({"model":"q4","messages":[{"role":"user","content":"go"}],"chat_template_kwargs":kwargs});
        assert!(build_request(body).is_err());
    }
}

#[test]
#[ignore = "requires the pinned checkpoint and checkpoint-native Python oracle"]
fn official_qwen4_moe_output_ids() {
    let (oracle, enc, _) = fixture();
    for case in oracle["outputs"].as_array().unwrap() {
        let mut parser =
            output::OutputParser::new(&enc, case["thinking"].as_bool().unwrap(), vec![]);
        let mut chunks = Vec::new();
        for id in case["generated_ids"].as_array().unwrap() {
            chunks.extend(parser.push_token(id.as_u64().unwrap() as u32).unwrap());
            if parser.error().is_some() || parser.stop().is_some() {
                break;
            }
        }
        if parser.error().is_none() {
            chunks.extend(parser.finish());
        }
        assert_eq!(
            parser.error().as_deref(),
            case["error"].as_str(),
            "{}",
            case["name"]
        );
        if case.get("error").is_some() {
            continue;
        }
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for chunk in chunks {
            match chunk {
            OutputChunk::Raw { content:part } => content.push_str(&part),
            OutputChunk::Reasoning { content:part } => reasoning.push_str(&part),
            OutputChunk::ToolCall { tool_name,arguments } => calls.push(json!({"name":tool_name,"arguments":serde_json::from_str::<Value>(&arguments).unwrap()})),
            _ => {}
        }
        }
        let reference = &case["response"];
        assert_eq!(content, reference["content"].as_str().unwrap_or(""));
        assert_eq!(reasoning, reference["reasoning_content"].as_str().unwrap());
        assert_eq!(json!(calls), reference["tool_calls"]);
    }
    let mut parser = output::OutputParser::new(&enc, false, vec!["STOP".to_owned()]);
    let mut rendered = String::new();
    for id in enc.tokenizer.encode_ordinary("before STOP after").unwrap() {
        for chunk in parser.push_token(id).unwrap() {
            if let OutputChunk::Raw { content } = chunk {
                rendered.push_str(&content);
            }
        }
    }
    assert_eq!(rendered, "before ");
    assert!(parser.stop().is_some());
    for stop_token in [248046, 248044] {
        let mut parser = output::OutputParser::new(&enc, false, vec![]);
        assert!(parser.push_token(stop_token).unwrap().is_empty());
        assert!(parser.stop().is_some());
        assert!(parser.push_token(0).unwrap().is_empty());
    }
    let mut parser = output::OutputParser::new(&enc, false, vec![]);
    parser.push("text");
    assert!(
        parser
            .error()
            .unwrap()
            .contains("original generated token IDs")
    );
}

#[tokio::test]
#[ignore = "requires the pinned checkpoint and checkpoint-native Python oracle"]
async fn official_qwen4_moe_tool_requests() {
    let (oracle, _, profile) = fixture();
    let build_request = |body| build(&profile, NativeLimits::default(), &Default::default(), body);
    let schema = json!({"type":"object","properties":{"code":{"type":"string"}},"required":["code"],"additionalProperties":false});
    let tool = json!({"type":"function","function":{"name":"weather","parameters":schema}});
    let message = json!([{"role":"user","content":"Look it up."}]);
    let body = json!({"model":"q4","messages":message,"reasoning_effort":"off","tools":[tool]});
    for (name, choice, thinking) in [
        ("required", "required", false),
        ("auto", "auto", false),
        ("thinking", "required", true),
    ] {
        let mut constrained = body.clone();
        constrained["tool_choice"] = json!(choice);
        constrained["tool_decoding_assistance"] = json!(true);
        constrained["reasoning_effort"] = if thinking {
            json!("high")
        } else {
            json!("off")
        };
        let grammar = build_request(constrained).unwrap().constraint.unwrap();
        if let Ok(dir) = std::env::var("QWEN4_MOE_GRAMMAR_OUT") {
            std::fs::write(
                Path::new(&dir).join(format!("grammar-{name}.json")),
                grammar.0,
            )
            .unwrap();
        }
    }

    for (name, format) in [
        (
            "json",
            json!({"type":"json_schema","json_schema":{"name":"reply","strict":true,"schema":schema}}),
        ),
        ("regex", json!({"type":"regex","regex":"OK"})),
    ] {
        let request = json!({"model":"q4","messages":message,"reasoning_effort":"off","response_format":format});
        let grammar = build_request(request).unwrap().constraint.unwrap();
        if let Ok(dir) = std::env::var("QWEN4_MOE_GRAMMAR_OUT") {
            std::fs::write(
                Path::new(&dir).join(format!("grammar-{name}.json")),
                grammar.0,
            )
            .unwrap();
        }
    }
    let mut unsupported = body.clone();
    unsupported["tool_choice"] = json!("required");
    unsupported["tools"][0]["function"]["parameters"] =
        json!({"type":"object","oneOf":[{"required":["x"]},{"required":["y"]}]});
    let fallback = build_request(unsupported).unwrap().constraint.unwrap();
    assert!(fallback.0.contains("any_text"));
    let mut bounds = body.clone();
    bounds["tool_choice"] = json!("required");
    bounds["tools"][0]["function"]["parameters"] = json!({"type":"object","required":["code"],
        "additionalProperties":{"type":"integer","minimum":2,"maximum":4}});
    let additional = build_request(bounds).unwrap().constraint.unwrap();
    let mut pattern = body.clone();
    pattern["tool_choice"] = json!("required");
    pattern["tools"][0]["function"]["parameters"]["properties"]["code"] =
        json!({"type":"string","pattern":"^[A-Z]{2}$","default":"OK"});
    let pattern = build_request(pattern).unwrap().constraint.unwrap();
    if let Ok(dir) = std::env::var("QWEN4_MOE_GRAMMAR_OUT") {
        for (name, grammar) in [
            ("fallback", fallback),
            ("additional", additional),
            ("pattern", pattern),
        ] {
            std::fs::write(
                Path::new(&dir).join(format!("grammar-{name}.json")),
                grammar.0,
            )
            .unwrap();
        }
    }
    let mut named = body.clone();
    named["tools"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type":"function","function":{"name":"another","parameters":{}}}));
    named["tool_choice"] = json!({"type":"function","function":{"name":"weather"}});
    assert!(
        build_request(named.clone())
            .err()
            .unwrap()
            .message
            .contains("parameters")
    );
    named["tools"][1]["function"]["parameters"] = json!({"type":"object","properties":{}});
    let selected = build_request(named).unwrap();
    assert!(selected.prompt.contains("another"));
    assert!(!selected.constraint.unwrap().0.contains("another"));

    let case = oracle["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "two-calls")
        .unwrap();
    for stream in [false, true] {
        let (queue, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
        let ids = serde_json::from_value::<Vec<u32>>(case["generated_ids"].clone()).unwrap();
        let worker = tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            assert_eq!(job.stop_token_ids, [248046, 248044]);
            for token_id in ids {
                job.events.send(Ok(InferenceChunk::Token { token_id })).unwrap();
                if job.stop_token_ids.contains(&token_id) {
                    job.events
                        .send(Ok(InferenceChunk::Finish {
                            finish_reason: InferenceFinishReason::Stop,
                        }))
                        .unwrap();
                    return;
                }
            }
            panic!("two-calls oracle did not reach a stop token");
        });
        let app = router_for_model(
            queue,
            NativeLimits::default(),
            Arc::new(Mutex::new(Value::Null)),
            std::time::Duration::from_secs(5),
            ConsoleHub::disabled(),
            profile.clone(),
        );
        let mut request = body.clone();
        request["stream"] = json!(stream);
        let response = app
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(request.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        assert_eq!(status, 200, "{text}");
        if stream {
            let choices: Vec<Value> = text
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|line| *line != "[DONE]")
                .map(|line| serde_json::from_str::<Value>(line).unwrap()["choices"][0].clone())
                .collect();
            assert!(
                choices.iter().any(|c| c["finish_reason"] == "tool_calls"),
                "{text}"
            );
            let indices = choices
                .iter()
                .filter_map(|c| c["delta"]["tool_calls"][0]["index"].as_u64())
                .collect::<Vec<_>>();
            assert_eq!(indices, [0, 1], "{text}");
        } else {
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            let choice = &value["choices"][0];
            assert_eq!(choice["finish_reason"], "tool_calls");
            assert_eq!(choice["message"]["content"], case["response"]["content"]);
            for (actual, expected) in choice["message"]["tool_calls"]
                .as_array()
                .unwrap()
                .iter()
                .zip(case["response"]["tool_calls"].as_array().unwrap())
            {
                assert_eq!(actual["function"]["name"], expected["name"]);
                if expected["arguments"].get("big").is_some() {
                    assert!(
                        actual["function"]["arguments"]
                            .as_str()
                            .unwrap()
                            .contains("9007199254740993123456789")
                    );
                }
                assert_eq!(
                    serde_json::from_str::<Value>(
                        actual["function"]["arguments"].as_str().unwrap()
                    )
                    .unwrap(),
                    expected["arguments"]
                );
            }
            assert_eq!(choice["message"]["tool_calls"].as_array().unwrap().len(), 2);
        }
        worker.await.unwrap();
    }
}
