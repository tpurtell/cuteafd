//! Transport and policy unit tests. The repository's byte tokenizer lets the
//! test split ordinary marker spellings and UTF-8 at every byte. Exact model
//! tokenization is exercised separately by the checkpoint differential tests.
use super::*;
use crate::openai::{
    InferenceChunk, InferenceFinishReason, ModelEncoding, ModelProfile, NativeLimits, build,
};
use futures::StreamExt;
use std::sync::Arc;

fn profile() -> ModelProfile {
    let temp = tempfile::tempdir().unwrap();
    cuteafd_loader::plan::testing::write_kimi_tokenizer(temp.path());
    let tokenizer = Arc::new(LoadedTokenizer::from_tiktoken_snapshot(temp.path()).unwrap());
    ModelProfile::new(
        "fixture",
        ModelEncoding::Qwen4Moe(Arc::new(Qwen4MoeEncoding {
            tokenizer,
            stop_token_ids: vec![248046, 248044],
        })),
    )
}

fn request() -> Value {
    json!({"model":"fixture","messages":[{"role":"user","content":"run"}],"reasoning_effort":"off",
        "tools":[{"type":"function","function":{"name":"look","parameters":{"type":"object"}}}]})
}

fn text(s: &str) -> Vec<u32> {
    s.bytes().map(u32::from).collect()
}

fn call(name: &str, value: &str) -> Vec<u32> {
    let mut ids = vec![output::TOOL_OPEN];
    ids.extend(text(&format!(
        "\n<function={name}>\n<parameter=x>\n{value}\n</parameter>\n</function>\n"
    )));
    ids.push(output::TOOL_CLOSE);
    ids
}

async fn run(
    profile: &ModelProfile,
    request: Value,
    ids: Vec<u32>,
    finish_reason: InferenceFinishReason,
) -> (Vec<Value>, Option<String>) {
    let mut built = build(
        profile,
        NativeLimits::default(),
        &Default::default(),
        request,
    )
    .unwrap();
    let events = ids
        .into_iter()
        .map(|token_id| InferenceChunk::Token { token_id })
        .chain([InferenceChunk::Finish { finish_reason }]);
    let mut output = built.processor.process(futures::stream::iter(events));
    let mut chunks = Vec::new();
    while let Some(next) = output.next().await {
        let chunk = match next {
            Ok(value) => serde_json::to_value(value).unwrap(),
            Err(e) => return (chunks, Some(e.to_string())),
        };
        if let Err(e) = built.validator.observe(&chunk) {
            return (chunks, Some(e.to_string()));
        }
        if let Some(choice) = chunk["choices"].as_array().and_then(|v| v.first()) {
            chunks.push(choice.clone());
        }
    }
    (chunks, None)
}

fn field(chunks: &[Value], key: &str) -> String {
    chunks
        .iter()
        .filter_map(|c| c["delta"][key].as_str())
        .collect()
}

fn count(chunks: &[Value]) -> usize {
    chunks
        .iter()
        .filter_map(|c| c["delta"]["tool_calls"].as_array())
        .map(Vec::len)
        .sum()
}

#[test]
fn effort_and_switches_use_request_validation() {
    let profile = profile();
    for (effort, switch, valid) in [
        ("off", false, true),
        ("high", true, true),
        ("low", true, true),
        ("xhigh", true, true),
        ("off", true, false),
        ("low", false, false),
        ("high", false, false),
        ("xhigh", false, false),
        ("medium", true, false),
        ("max", true, false),
    ] {
        let mut body = request();
        body["reasoning_effort"] = json!(effort);
        body["chat_template_kwargs"] = json!({"enable_thinking":switch});
        let result = build(&profile, NativeLimits::default(), &Default::default(), body);
        if valid {
            assert!(result.is_ok(), "{effort}/{switch}");
        } else {
            assert_eq!(result.err().unwrap().status, 400);
        }
    }
    for override_ in [
        json!({"chat_template_kwargs":{"reasoning_effort":"low"}}),
        json!({"thinking":{"type":"enabled"}}),
        json!({"enable_thinking":true,"chat_template_kwargs":{"enable_thinking":false}}),
    ] {
        let mut body = request();
        body.as_object_mut()
            .unwrap()
            .extend(override_.as_object().unwrap().clone());
        assert_eq!(
            build(&profile, NativeLimits::default(), &Default::default(), body)
                .err()
                .unwrap()
                .status,
            400
        );
    }
}

#[tokio::test]
async fn budget_flushes_visible_text_and_suppresses_incomplete_calls() {
    let p = profile();
    let mut reasoning = request();
    reasoning["reasoning_effort"] = json!("high");
    let mut cut = call("look", "42");
    cut.pop();
    let mut partial = text("before ");
    partial.extend(cut);
    let mut visible = request();
    visible["stop"] = json!(["STOP"]);
    for (body, ids, key, expected) in [
        (
            reasoning.clone(),
            text("考慮 </think>"),
            "reasoning_content",
            "考慮 </think>",
        ),
        (visible, text("finish ST"), "content", "finish ST"),
        (request(), partial, "content", "before "),
    ] {
        let (chunks, error) = run(&p, body, ids, InferenceFinishReason::Length).await;
        assert_eq!(error, None);
        assert_eq!(field(&chunks, key), expected);
        assert_eq!(count(&chunks), 0);
        assert_eq!(chunks.last().unwrap()["finish_reason"], "length");
    }
    for eos in [248046, 248044] {
        let (_, error) = run(
            &p,
            reasoning.clone(),
            vec![eos],
            InferenceFinishReason::Stop,
        )
        .await;
        assert!(error.unwrap().contains("missing </think> control ID"));
        let (_, error) = run(
            &p,
            request(),
            vec![output::TOOL_OPEN, eos],
            InferenceFinishReason::Stop,
        )
        .await;
        assert!(error.unwrap().contains("missing </tool_call> control ID"));
    }
}

#[tokio::test]
async fn original_ids_and_request_tool_policy() {
    let p = profile();
    let mut ids = text("<tool_call>");
    ids.extend(call("look", "1"));
    ids.extend(text("discard </tool_call>\n"));
    ids.extend(call("look", "2"));
    let (chunks, error) = run(&p, request(), ids.clone(), InferenceFinishReason::Stop).await;
    assert_eq!(error, None);
    assert_eq!(field(&chunks, "content"), "<tool_call>");
    assert_eq!(count(&chunks), 2);
    assert_eq!(chunks.last().unwrap()["finish_reason"], "tool_calls");
    let mut single = request();
    single["parallel_tool_calls"] = json!(false);
    let (chunks, error) = run(&p, single, ids, InferenceFinishReason::Stop).await;
    assert_eq!(count(&chunks), 1);
    assert!(error.unwrap().contains("parallel_tool_calls=false"));
    let mut none = request();
    none["tool_choice"] = json!("none");
    for (body, name) in [(none, "look"), (request(), "missing")] {
        let (chunks, error) = run(&p, body, call(name, "1"), InferenceFinishReason::Stop).await;
        assert_eq!(count(&chunks), 0);
        assert!(error.unwrap().contains("undeclared Qwen4 tool"));
    }
}

#[tokio::test]
async fn valid_fallback_schemas_keep_strict_calls_validated() {
    let p = profile();
    let mut body = request();
    body["tools"][0]["function"]["strict"] = json!(true);
    body["tools"][0]["function"]["parameters"] = json!({"type":"object",
        "oneOf":[{"properties":{"x":{"const":3}}}],"additionalProperties":false,
        "properties":{"x":{"type":"integer"}},"required":["x"]});
    let (chunks, error) = run(
        &p,
        body.clone(),
        call("look", "3"),
        InferenceFinishReason::Stop,
    )
    .await;
    assert_eq!(error, None);
    assert_eq!(count(&chunks), 1);
    let (chunks, error) = run(&p, body, call("look", "4"), InferenceFinishReason::Stop).await;
    assert_eq!(count(&chunks), 0);
    assert!(error.unwrap().contains("do not satisfy the schema"));
}
