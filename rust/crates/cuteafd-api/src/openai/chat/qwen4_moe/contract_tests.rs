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
    ModelProfile::new(
        "fixture",
        ModelEncoding::Qwen4Moe(Arc::new(super::fixtures::encoding())),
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
        let value = match next {
            Ok(value) => value,
            Err(e) => return (chunks, Some(e.to_string())),
        };
        let ready = if built.validator.enabled() {
            match built.validator.step(value) {
                Ok(ready) => ready,
                Err(e) => return (chunks, Some(e.to_string())),
            }
        } else {
            vec![value]
        };
        for value in ready {
            let chunk = serde_json::to_value(value).unwrap();
            if let Some(choice) = chunk["choices"].as_array().and_then(|v| v.first()) {
                chunks.push(choice.clone());
            }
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
async fn budget_buffered_flushes_visible_text_and_suppresses_incomplete_calls() {
    let p = profile();
    let mut reasoning = request();
    reasoning["stream"] = json!(false);
    reasoning["reasoning_effort"] = json!("high");
    let mut cut = call("look", "42");
    cut.pop();
    let mut partial = text("before ");
    partial.extend(cut);
    let mut visible = request();
    visible["stream"] = json!(false);
    visible["stop"] = json!(["STOP"]);
    let mut unconstrained = request();
    unconstrained["stream"] = json!(false);
    // Constrained declared-parameter tool under stream=false must also suppress incomplete calls.
    let constrained = json!({
        "model": "fixture",
        "stream": false,
        "messages": [{"role": "user", "content": "run"}],
        "reasoning_effort": "off",
        "tool_decoding_assistance": true,
        "tools": [{
            "type": "function",
            "function": {
                "name": "look",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                    "required": ["x"],
                    "additionalProperties": false
                }
            }
        }]
    });
    for (body, ids, key, expected) in [
        (
            reasoning.clone(),
            text("考慮 </think>"),
            "reasoning_content",
            "考慮 </think>",
        ),
        (visible, text("finish ST"), "content", "finish ST"),
        (unconstrained.clone(), partial.clone(), "content", "before "),
        (constrained.clone(), partial, "content", "before "),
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
        for body in [unconstrained.clone(), constrained.clone()] {
            let (_, error) = run(
                &p,
                body,
                vec![output::TOOL_OPEN, eos],
                InferenceFinishReason::Stop,
            )
            .await;
            assert!(error.unwrap().contains("missing </tool_call> control ID"));
        }
    }
}

#[tokio::test]
async fn budget_streamed_flushes_visible_text_and_applies_outcome_truncation_contract() {
    let p = profile();
    let mut reasoning = request();
    reasoning["stream"] = json!(true);
    reasoning["reasoning_effort"] = json!("high");
    let mut visible = request();
    visible["stream"] = json!(true);
    visible["stop"] = json!(["STOP"]);
    let mut unconstrained = request();
    unconstrained["stream"] = json!(true);
    let fallback = json!({
        "model": "fixture",
        "stream": true,
        "messages": [{"role": "user", "content": "run"}],
        "reasoning_effort": "off",
        "tools": [{
            "type": "function",
            "function": {
                "name": "look",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "oneOf": [{"properties": {"x": {"const": 42}}, "required": ["x"]}]
                }
            }
        }]
    });
    let constrained = json!({
        "model": "fixture",
        "stream": true,
        "messages": [{"role": "user", "content": "run"}],
        "reasoning_effort": "off",
        "tool_decoding_assistance": true,
        "tools": [{
            "type": "function",
            "function": {
                "name": "look",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "integer"},
                        "y": {"type": "string"}
                    },
                    "required": ["x"],
                    "additionalProperties": false
                }
            }
        }]
    });

    let mut cut_before_close = call("look", "42");
    cut_before_close.pop();
    let mut partial = text("before ");
    partial.extend(cut_before_close.clone());

    // Streamed reasoning, stop-prefix, unconstrained, and fallback cutoffs emit zero tool deltas.
    for (body, ids, key, expected) in [
        (
            reasoning.clone(),
            text("考慮 </think>"),
            "reasoning_content",
            "考慮 </think>",
        ),
        (visible, text("finish ST"), "content", "finish ST"),
        (unconstrained.clone(), partial.clone(), "content", "before "),
        (fallback.clone(), partial.clone(), "content", "before "),
    ] {
        let (chunks, error) = run(&p, body, ids, InferenceFinishReason::Length).await;
        assert_eq!(error, None);
        assert_eq!(field(&chunks, key), expected);
        assert_eq!(count(&chunks), 0);
        assert_eq!(chunks.last().unwrap()["finish_reason"], "length");
    }

    // Streamed constrained declared-parameter call cut before `<function=...>\n` emits zero deltas.
    let mut cut_header = text("before ");
    cut_header.push(output::TOOL_OPEN);
    cut_header.extend(text("\n<function=lo"));
    let (chunks, error) = run(&p, constrained.clone(), cut_header, InferenceFinishReason::Length).await;
    assert_eq!(error, None);
    assert_eq!(field(&chunks, "content"), "before ");
    assert_eq!(count(&chunks), 0);
    assert_eq!(chunks.last().unwrap()["finish_reason"], "length");

    // Streamed constrained call cut between parameters, inside a value, or before TOOL_CLOSE
    // retains already-emitted parameter deltas without closing `}`, finishing cleanly with `length`.
    for (label, raw_body) in [
        ("between-params", "\n<function=look>\n<parameter=x>\n42\n</parameter>\n"),
        (
            "inside-value",
            "\n<function=look>\n<parameter=x>\n42\n</parameter>\n<parameter=y>\n\"par",
        ),
        (
            "before-tool-close",
            "\n<function=look>\n<parameter=x>\n42\n</parameter>\n</function>\n",
        ),
    ] {
        let mut ids = text("before ");
        ids.push(output::TOOL_OPEN);
        ids.extend(text(raw_body));
        let (chunks, error) = run(&p, constrained.clone(), ids, InferenceFinishReason::Length).await;
        assert_eq!(error, None, "{label}");
        assert_eq!(field(&chunks, "content"), "before ", "{label}");
        let args: String = chunks
            .iter()
            .flat_map(|c| c["delta"]["tool_calls"].as_array().into_iter().flatten())
            .filter_map(|d| d["function"]["arguments"].as_str())
            .collect();
        assert_eq!(args, r#"{"x":42"#, "{label}: expected partial streamed prefix without `}}`");
        assert_eq!(chunks.last().unwrap()["finish_reason"], "length", "{label}");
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
        for body in [unconstrained.clone(), fallback.clone(), constrained.clone()] {
            let mut open_then_eos = vec![output::TOOL_OPEN];
            open_then_eos.extend(text("\n<function=look>\n<parameter=x>\n42\n</parameter>\n"));
            open_then_eos.push(eos);
            let (_, error) = run(&p, body, open_then_eos, InferenceFinishReason::Stop).await;
            assert!(error.unwrap().contains("missing </tool_call> control ID"));
        }
    }
}

#[tokio::test]
async fn tool_eos_keeps_receiver_until_finish_unless_the_client_disconnects() {
    for disconnect in [false, true] {
        let p = profile();
        let built = build(&p, NativeLimits::default(), &Default::default(), request()).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let input = async_stream::stream! {
            while let Some(chunk) = rx.recv().await { yield chunk; }
        };
        let mut output = built.processor.process(input);
        for token_id in call("look", "1").into_iter().chain([248046]) {
            tx.send(InferenceChunk::Token { token_id }).unwrap();
        }
        // Pause the scheduler between EOS and Finish. Drain all available deltas.
        while let std::task::Poll::Ready(next) = futures::poll!(output.next()) {
            let chunk = next.expect("premature end").unwrap();
            assert!(chunk.choices.iter().all(|choice| choice.finish_reason.is_none()));
        }
        let finish = InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop };
        if disconnect {
            drop(output);
            assert!(tx.send(finish).is_err());
        } else {
            tx.send(finish).expect("completed tool call must accept the scheduler finish");
            drop(tx);
            let mut reasons = Vec::new();
            while let Some(chunk) = output.next().await {
                for choice in chunk.unwrap().choices {
                    if let Some(reason) = choice.finish_reason { reasons.push(serde_json::to_value(reason).unwrap()); }
                }
            }
            assert_eq!(reasons, vec![json!("tool_calls")]);
        }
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
    assert_eq!(count(&chunks), 0);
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

#[test]
fn qwen4_moe_api_gates_media_by_loaded_vision_and_renders_image_placeholders() {
    use base64::Engine;
    use cuteafd_loader_io::{media::EncoderId, media::ImageFamily, media::ProcessorConfig};
    let text_only = profile();
    let png = include_bytes!("../../fixtures/black.png");
    let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png));
    let img_body = json!({
        "model": "fixture",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url.clone()}},
                {"type": "text", "text": "what is this?"}
            ]
        }],
        "reasoning_effort": "off"
    });
    // Text-only profile (capabilities.vision == false) must reject image requests.
    assert!(build(&text_only, NativeLimits::default(), &Default::default(), img_body.clone()).is_err());

    // When a vision encoder is loaded, image_url renders the official placeholder as
    // protocol tokens and forwards the extracted media source into MediaWork.
    let preparer = Arc::new(
        crate::openai::media::MediaPreparer::new(
            ProcessorConfig::for_family(ImageFamily::Qwen),
            EncoderId([7u8; 32]),
            crate::openai::media::ImageUrlFetch::Off,
            1,
        )
        .unwrap(),
    );
    let vision = profile().with_loaded_vision(preparer.clone());
    let built = build(&vision, NativeLimits::default(), &Default::default(), img_body).unwrap();
    assert!(built.has_media());
    assert!(built.prompt().contains("<|vision_start|><|image_pad|><|vision_end|>"));
    assert!(built.prompt().contains("what is this?"));

    // Expanded media probe skips chat rendering when vision is loaded and fails when unloaded.
    let image = preparer
        .prepare(&[crate::openai::media::MediaSource { url: url.clone(), low: false }])
        .unwrap()
        .images
        .remove(0);
    let key: String = image.key.0.iter().map(|v| format!("{v:02x}")).collect();
    let spec = crate::openai::probe::ProbeSpec {
        prompt_ids: Some(vec![1; image.tokens + 2]),
        media: vec![crate::openai::probe::ProbeMedia {
            start: 1,
            len: image.tokens,
            kind: "image".into(),
            key,
            grid: [image.grid.t, image.grid.h, image.grid.w],
            identity: None,
            input_key: None,
            fixture: None,
            image_url: Some(crate::openai::probe::ProbeImageUrl { url, detail: None }),
        }],
        ..Default::default()
    };
    let probe_body = json!({"model": "fixture", "messages": [{"role": "user", "content": "probe"}], "reasoning_effort": "off"});
    let (id_fail, _p1) = crate::openai::probe::registry().register(spec.clone());
    let mut headers_fail = axum::http::HeaderMap::new();
    headers_fail.insert(crate::openai::probe::HEADER, id_fail.parse().unwrap());
    assert!(build(&text_only, NativeLimits::default(), &headers_fail, probe_body.clone()).is_err());

    let (id_ok, _p2) = crate::openai::probe::registry().register(spec);
    let mut headers_ok = axum::http::HeaderMap::new();
    headers_ok.insert(crate::openai::probe::HEADER, id_ok.parse().unwrap());
    let probe_built = build(&vision, NativeLimits::default(), &headers_ok, probe_body).unwrap();
    assert!(probe_built.prompt().is_empty() && probe_built.has_media());
}

mod http_streaming_tests {
    use super::*;
    use crate::openai::{
        ConsoleHub, GatewayMount, NativeRequest, PromptUsage, router_for_model,
    };
    use axum::{
        body::{Body, to_bytes},
        http::{Request, StatusCode},
    };
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::time::Duration;
    use tokio::sync::{mpsc, oneshot};
    use tower::ServiceExt;

    fn gateway_profile() -> ModelProfile {
        let mut p = profile();
        p.gateway = Some(Arc::new(GatewayMount {
            models: crate::gateway::ModelMap::single("fixture"),
            snapshot: None,
            search: None,
            transcriber: None,
            synthesizer: None,
            gate: None,
            origins: Default::default(),
        }));
        p
    }

    fn weather_schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "big": {"type": "integer"},
                "meta": {"type": "object"}
            },
            "required": ["city"],
            "additionalProperties": false
        })
    }

    fn oneof_schema() -> Value {
        json!({
            "type": "object",
            "oneOf": [
                {"properties": {"x": {"type": "string"}}, "required": ["x"], "additionalProperties": false},
                {"properties": {"y": {"type": "boolean"}}, "required": ["y"], "additionalProperties": false}
            ]
        })
    }

    fn call_tokens(body: &str, closed: bool) -> Vec<u32> {
        let mut ids = vec![output::TOOL_OPEN];
        ids.extend(text(body));
        if closed {
            ids.push(output::TOOL_CLOSE);
        }
        ids
    }

    fn sse_events(bytes: &[u8]) -> Vec<Value> {
        std::str::from_utf8(bytes)
            .unwrap()
            .split("\n\n")
            .filter_map(|frame| frame.lines().find_map(|line| line.strip_prefix("data: ")))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str(data).unwrap())
            .collect()
    }

    fn chat_tool_deltas(events: &[Value]) -> Vec<&Value> {
        events
            .iter()
            .flat_map(|event| {
                event["choices"][0]["delta"]["tool_calls"]
                    .as_array()
                    .into_iter()
                    .flatten()
            })
            .collect()
    }

    fn assembled_chat_calls(events: &[Value]) -> BTreeMap<u64, (String, String, String)> {
        let mut out: BTreeMap<u64, (String, String, String)> = BTreeMap::new();
        for delta in chat_tool_deltas(events) {
            let idx = delta["index"].as_u64().unwrap();
            let entry = out.entry(idx).or_default();
            if let Some(id) = delta["id"].as_str() {
                entry.0 = id.to_owned();
            }
            if let Some(name) = delta["function"]["name"].as_str() {
                entry.1.push_str(name);
            }
            if let Some(args) = delta["function"]["arguments"].as_str() {
                entry.2.push_str(args);
            }
        }
        out
    }

    fn responses_has_tool_leak(events: &[Value]) -> bool {
        events.iter().any(|event| {
            event["item"]["type"] == "function_call"
                || event["type"] == "response.function_call_arguments.delta"
                || event["type"] == "response.function_call_arguments.done"
        })
    }

    async fn send_tokens(
        path: &str,
        body: Value,
        token_ids: Vec<u32>,
        finish: InferenceFinishReason,
    ) -> (StatusCode, Vec<u8>, bool) {
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let saw_constraint = Arc::new(Mutex::new(false));
        let saw_constraint_worker = saw_constraint.clone();
        let worker = tokio::spawn(async move {
            let Some(job) = rx.recv().await else { return; };
            *saw_constraint_worker.lock().unwrap() = job.constraint.is_some();
            let _ = job.events.send(Ok(InferenceChunk::Ready {
                system_fingerprint: None,
                prompt_usage: PromptUsage {
                    prompt_tokens: 10,
                    prompt_cache_hit_tokens: 0,
                },
            }));
            for token_id in token_ids {
                if job.events.send(Ok(InferenceChunk::Token { token_id })).is_err() {
                    return;
                }
            }
            let _ = job.events.send(Ok(InferenceChunk::Finish {
                finish_reason: finish,
            }));
        });
        let app = router_for_model(
            tx,
            NativeLimits::default(),
            Arc::new(Mutex::new(Value::Null)),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            gateway_profile(),
        );
        let response = tokio::time::timeout(
            Duration::from_secs(3),
            app.oneshot(
                Request::post(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            ),
        )
        .await
        .unwrap_or_else(|_| panic!("{path}: timed out waiting for HTTP response headers"))
        .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap().to_vec();
        worker.await.unwrap();
        let constrained = *saw_constraint.lock().unwrap();
        (status, bytes, constrained)
    }

    async fn run_paused_stream(
        path: &str,
        body: Value,
        before_pause: Vec<u32>,
        after_pause: Vec<u32>,
        finish: InferenceFinishReason,
        wait_for_paused_substring: Option<&str>,
    ) -> (Vec<u8>, Vec<u8>) {
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let (paused_tx, paused_rx) = oneshot::channel::<()>();
        let (resume_tx, resume_rx) = oneshot::channel::<()>();
        let worker = tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            let _ = job.events.send(Ok(InferenceChunk::Ready {
                system_fingerprint: None,
                prompt_usage: PromptUsage {
                    prompt_tokens: 10,
                    prompt_cache_hit_tokens: 0,
                },
            }));
            for token_id in before_pause {
                if job.events.send(Ok(InferenceChunk::Token { token_id })).is_err() {
                    return;
                }
            }
            let _ = paused_tx.send(());
            let _ = resume_rx.await;
            for token_id in after_pause {
                if job.events.send(Ok(InferenceChunk::Token { token_id })).is_err() {
                    return;
                }
            }
            let _ = job.events.send(Ok(InferenceChunk::Finish {
                finish_reason: finish,
            }));
        });
        let app = router_for_model(
            tx,
            NativeLimits::default(),
            Arc::new(Mutex::new(Value::Null)),
            Duration::from_secs(5),
            ConsoleHub::disabled(),
            gateway_profile(),
        );
        let response = tokio::time::timeout(
            Duration::from_secs(3),
            app.oneshot(
                Request::post(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            ),
        )
        .await
        .unwrap_or_else(|_| panic!("{path}: timed out waiting for HTTP response headers"))
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{path}");
        let mut stream = response.into_body().into_data_stream();

        // Wait until the worker has emitted every pre-pause token and is blocked on `resume_rx`.
        tokio::time::timeout(Duration::from_secs(30), paused_rx)
            .await
            .unwrap_or_else(|_| panic!("{path}: timed out waiting for worker pause"))
            .unwrap();
        let mut before_bytes = Vec::new();
        if let Some(needle) = wait_for_paused_substring {
            tokio::time::timeout(Duration::from_secs(30), async {
                while !String::from_utf8_lossy(&before_bytes).contains(needle) {
                    let next = stream
                        .next()
                        .await
                        .expect("stream closed before expected paused delta")
                        .unwrap();
                    before_bytes.extend_from_slice(&next);
                }
            })
            .await
            .unwrap_or_else(|_| {
                panic!(
                    "{path}: timed out waiting for `{needle}` while generation paused; saw: {}",
                    String::from_utf8_lossy(&before_bytes)
                )
            });
        } else {
            // Drain any immediately available opening frames (and keepalives) up to
            // a bounded deadline so the test proves zero tool deltas leave the API
            // while generation is paused before TOOL_CLOSE.
            let deadline = tokio::time::Instant::now() + Duration::from_millis(80);
            while let Ok(Some(next)) = tokio::time::timeout_at(deadline, stream.next()).await {
                before_bytes.extend_from_slice(&next.unwrap());
            }
        }

        let _ = resume_tx.send(());
        let mut full_bytes = before_bytes.clone();
        tokio::time::timeout(Duration::from_secs(30), async {
            while let Some(next) = stream.next().await {
                full_bytes.extend_from_slice(&next.unwrap());
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "{path}: timed out draining stream after resume; saw: {}",
                String::from_utf8_lossy(&full_bytes)
            )
        });
        tokio::time::timeout(Duration::from_secs(30), worker)
            .await
            .unwrap_or_else(|_| panic!("{path}: timed out waiting for worker join"))
            .unwrap();
        (before_bytes, full_bytes)
    }

    #[tokio::test]
    async fn constrained_streaming_delivers_parameter_deltas_while_paused_and_matches_buffered_on_chat_and_responses() {
        let part1 = concat!(
            "\n<function=weather>\n",
            "<parameter=city>\n\"台北\\n\\\"ok\\\"\"\n</parameter>"
        );
        let part2 = concat!(
            "\n<parameter=big>\n9007199254740993123456789\n</parameter>",
            "\n<parameter=meta>\n{\"b\":1,\"a\":1.00,\"b\":2}\n</parameter>",
            "\n</function>\n"
        );
        let mut before_pause = vec![output::TOOL_OPEN];
        before_pause.extend(text(part1));
        let mut after_pause = text(part2);
        after_pause.push(output::TOOL_CLOSE);
        let mut all_tokens = before_pause.clone();
        all_tokens.extend_from_slice(&after_pause);

        let expected_args =
            r#"{"city":"台北\n\"ok\"","big":9007199254740993123456789,"meta":{"b":2,"a":1.0}}"#;

        let chat_tools = json!([{
            "type": "function",
            "function": {"name": "weather", "strict": true, "parameters": weather_schema()}
        }]);
        let resp_tools = json!([{
            "type": "function",
            "name": "weather",
            "strict": true,
            "parameters": weather_schema()
        }]);

        // 1. Buffered Chat Completions reference bytes.
        let (status, buf_chat_bytes, constrained) = send_tokens(
            "/v1/chat/completions",
            json!({
                "model": "fixture",
                "stream": false,
                "reasoning_effort": "off",
                "tools": chat_tools,
                "messages": [{"role": "user", "content": "Weather?"}]
            }),
            all_tokens.clone(),
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(constrained);
        let buf_chat: Value = serde_json::from_slice(&buf_chat_bytes).unwrap();
        assert_eq!(buf_chat["choices"][0]["finish_reason"], "tool_calls");
        let buf_chat_args = buf_chat["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap();
        assert_eq!(buf_chat_args, expected_args);

        // 2. Streamed Chat Completions SSE paused right after parameter 1 closes:
        //    client MUST receive parameter 1 bytes BEFORE parameter 2 or TOOL_CLOSE is sent.
        let (paused_chat, full_chat) = run_paused_stream(
            "/v1/chat/completions",
            json!({
                "model": "fixture",
                "stream": true,
                "reasoning_effort": "off",
                "tools": chat_tools,
                "messages": [{"role": "user", "content": "Weather?"}]
            }),
            before_pause.clone(),
            after_pause.clone(),
            InferenceFinishReason::Stop,
            Some("台北"),
        )
        .await;
        let paused_chat_events = sse_events(&paused_chat);
        let paused_calls = assembled_chat_calls(&paused_chat_events);
        assert_eq!(paused_calls.len(), 1);
        assert_eq!(paused_calls[&0].1, "weather");
        assert_eq!(paused_calls[&0].2, r#"{"city":"台北\n\"ok\"""#);

        let full_chat_events = sse_events(&full_chat);
        let full_calls = assembled_chat_calls(&full_chat_events);
        assert_eq!(full_calls.len(), 1);
        assert_eq!(full_calls[&0].2, buf_chat_args);
        assert_eq!(
            full_chat_events.last().unwrap()["choices"][0]["finish_reason"],
            "tool_calls"
        );

        // 3. Buffered Responses reference bytes.
        let (status, buf_resp_bytes, constrained) = send_tokens(
            "/v1/responses",
            json!({
                "model": "fixture",
                "stream": false,
                "store": false,
                "reasoning": {"effort": "none"},
                "input": "Weather?",
                "tools": resp_tools
            }),
            all_tokens.clone(),
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(constrained);
        let buf_resp: Value = serde_json::from_slice(&buf_resp_bytes).unwrap();
        assert_eq!(buf_resp["status"], "completed");
        let buf_resp_call = buf_resp["output"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "function_call")
            .unwrap();
        assert_eq!(buf_resp_call["arguments"].as_str().unwrap(), expected_args);

        // 4. Streamed Responses SSE paused right after parameter 1 closes:
        //    client MUST receive `response.function_call_arguments.delta` BEFORE resume.
        let (paused_resp, full_resp) = run_paused_stream(
            "/v1/responses",
            json!({
                "model": "fixture",
                "stream": true,
                "store": false,
                "reasoning": {"effort": "none"},
                "input": "Weather?",
                "tools": resp_tools
            }),
            before_pause,
            after_pause,
            InferenceFinishReason::Stop,
            Some("台北"),
        )
        .await;
        let paused_resp_events = sse_events(&paused_resp);
        let paused_resp_args: String = paused_resp_events
            .iter()
            .filter(|e| e["type"] == "response.function_call_arguments.delta")
            .filter_map(|e| e["delta"].as_str())
            .collect();
        assert_eq!(paused_resp_args, r#"{"city":"台北\n\"ok\"""#);

        let full_resp_events = sse_events(&full_resp);
        let full_resp_args: String = full_resp_events
            .iter()
            .filter(|e| e["type"] == "response.function_call_arguments.delta")
            .filter_map(|e| e["delta"].as_str())
            .collect();
        assert_eq!(full_resp_args, expected_args);
        let done_event = full_resp_events
            .iter()
            .find(|e| e["type"] == "response.function_call_arguments.done")
            .unwrap();
        assert_eq!(done_event["arguments"].as_str().unwrap(), expected_args);
        assert_eq!(full_resp_events.last().unwrap()["type"], "response.completed");

        // 5. Paused Fallback (`oneOf`, strict) and Unconstrained calls MUST expose zero
        //    tool-call deltas while paused before TOOL_CLOSE on both Chat and Responses.
        for (label, chat_tool, resp_tool, call_body, expected_held) in [
            (
                "strict-fallback",
                json!({"type":"function","function":{"name":"fb","strict":true,"parameters":oneof_schema()}}),
                json!({"type":"function","name":"fb","strict":true,"parameters":oneof_schema()}),
                "\n<function=fb>\n<parameter=x>\nfirst\n</parameter>\n<parameter=x>\nsecond\n</parameter>\n</function>\n",
                r#"{"x":"second"}"#,
            ),
            (
                "unconstrained",
                json!({"type":"function","function":{"name":"weather","parameters":weather_schema()}}),
                json!({"type":"function","name":"weather","parameters":weather_schema()}),
                "\n<function=weather>\n<parameter=city>\nfirst\n</parameter>\n<parameter=city>\nTaipei\n</parameter>\n</function>\n",
                r#"{"city":"Taipei"}"#,
            ),
        ] {
            let held_before = call_tokens(call_body, false);
            let held_after = vec![output::TOOL_CLOSE];

            let (paused, full) = run_paused_stream(
                "/v1/chat/completions",
                json!({
                    "model": "fixture",
                    "stream": true,
                    "reasoning_effort": "off",
                    "tools": [chat_tool],
                    "messages": [{"role": "user", "content": "Call tool."}]
                }),
                held_before.clone(),
                held_after.clone(),
                InferenceFinishReason::Stop,
                None,
            )
            .await;
            assert!(
                chat_tool_deltas(&sse_events(&paused)).is_empty(),
                "{label}: held chat call leaked deltas while paused: {}",
                String::from_utf8_lossy(&paused)
            );
            let full_events = sse_events(&full);
            let full_deltas = chat_tool_deltas(&full_events);
            assert_eq!(full_deltas.len(), 1, "{label}: expected 1 atomic delta");
            assert_eq!(full_deltas[0]["function"]["arguments"], expected_held, "{label}");

            let (paused, full) = run_paused_stream(
                "/v1/responses",
                json!({
                    "model": "fixture",
                    "stream": true,
                    "store": false,
                    "reasoning": {"effort": "none"},
                    "input": "Call tool.",
                    "tools": [resp_tool]
                }),
                held_before,
                held_after,
                InferenceFinishReason::Stop,
                None,
            )
            .await;
            assert!(
                !responses_has_tool_leak(&sse_events(&paused)),
                "{label}: held responses call leaked events while paused: {}",
                String::from_utf8_lossy(&paused)
            );
            let full_events = sse_events(&full);
            let arg_deltas: Vec<&Value> = full_events
                .iter()
                .filter(|e| e["type"] == "response.function_call_arguments.delta")
                .collect();
            assert_eq!(arg_deltas.len(), 1, "{label}: expected 1 atomic responses delta");
            assert_eq!(arg_deltas[0]["delta"], expected_held, "{label}");
            assert_eq!(full_events.last().unwrap()["type"], "response.completed", "{label}");
        }
    }

    #[tokio::test]
    async fn length_cutoff_preserves_ids_and_earlier_complete_calls_and_still_validates_completed_calls() {
        let chat_tools = json!([{
            "type": "function",
            "function": {"name": "weather", "strict": true, "parameters": weather_schema()}
        }]);
        let resp_tools = json!([{
            "type": "function",
            "name": "weather",
            "strict": true,
            "parameters": weather_schema()
        }]);
        let complete_call0 = call_tokens(
            "\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n<parameter=big>\n7\n</parameter>\n</function>\n",
            true,
        );

        // 1. Valid Call 0 + truncated Call 1 (both between parameters and inside a parameter value).
        for (label, call1_raw) in [
            (
                "between-params",
                "\n<function=weather>\n<parameter=city>\n\"Oslo\"\n</parameter>\n",
            ),
            (
                "inside-value",
                "\n<function=weather>\n<parameter=city>\n\"Oslo\"\n</parameter>\n<parameter=big>\n99",
            ),
        ] {
            let mut ids = complete_call0.clone();
            ids.extend(call_tokens(call1_raw, false));

            let (status, bytes, _) = send_tokens(
                "/v1/chat/completions",
                json!({
                    "model": "fixture",
                    "stream": true,
                    "reasoning_effort": "off",
                    "tools": chat_tools,
                    "messages": [{"role": "user", "content": "Two cities?"}]
                }),
                ids.clone(),
                InferenceFinishReason::Length,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "chat {label}");
            let events = sse_events(&bytes);
            assert!(
                !String::from_utf8_lossy(&bytes).contains("\"error\""),
                "chat {label} unexpected error: {}",
                String::from_utf8_lossy(&bytes)
            );
            let calls = assembled_chat_calls(&events);
            assert_eq!(calls.len(), 2, "chat {label}: both calls keep indices and IDs");
            assert!(!calls[&0].0.is_empty() && !calls[&1].0.is_empty());
            assert_ne!(calls[&0].0, calls[&1].0);
            assert_eq!(calls[&0].2, r#"{"city":"Taipei","big":7}"#, "chat {label}");
            assert_eq!(calls[&1].2, r#"{"city":"Oslo""#, "chat {label}");
            assert_eq!(
                events.last().unwrap()["choices"][0]["finish_reason"],
                "length",
                "chat {label}"
            );

            let (status, bytes, _) = send_tokens(
                "/v1/responses",
                json!({
                    "model": "fixture",
                    "stream": true,
                    "store": false,
                    "reasoning": {"effort": "none"},
                    "input": "Two cities?",
                    "tools": resp_tools
                }),
                ids,
                InferenceFinishReason::Length,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "responses {label}");
            let events = sse_events(&bytes);
            let last = events.last().unwrap();
            assert_eq!(last["type"], "response.incomplete", "responses {label}");
            assert_eq!(
                last["response"]["incomplete_details"]["reason"],
                "max_output_tokens",
                "responses {label}"
            );
            let output_calls: Vec<&Value> = last["response"]["output"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|item| item["type"] == "function_call")
                .collect();
            assert_eq!(output_calls.len(), 2, "responses {label}");
            assert_ne!(output_calls[0]["call_id"], output_calls[1]["call_id"]);
            assert_eq!(output_calls[0]["arguments"], r#"{"city":"Taipei","big":7}"#);
            assert_eq!(output_calls[1]["arguments"], r#"{"city":"Oslo""#);
        }

        // 2. Complete INVALID Call 0 + truncated Call 1 at `length` MUST still be rejected.
        let mut invalid_then_cut = call_tokens(
            "\n<function=weather>\n<parameter=big>\n7\n</parameter>\n</function>\n",
            true,
        );
        invalid_then_cut.extend(call_tokens(
            "\n<function=weather>\n<parameter=city>\n\"Oslo\"\n</parameter>\n",
            false,
        ));
        let (status, bytes, _) = send_tokens(
            "/v1/chat/completions",
            json!({
                "model": "fixture",
                "stream": true,
                "reasoning_effort": "off",
                "tools": chat_tools,
                "messages": [{"role": "user", "content": "Two cities?"}]
            }),
            invalid_then_cut.clone(),
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        crate::openai::tests::terminal_sse_error(&bytes);

        let (status, bytes, _) = send_tokens(
            "/v1/responses",
            json!({
                "model": "fixture",
                "stream": true,
                "store": false,
                "reasoning": {"effort": "none"},
                "input": "Two cities?",
                "tools": resp_tools
            }),
            invalid_then_cut,
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let events = sse_events(&bytes);
        assert!(
            events.iter().any(|e| e["type"] == "response.failed"),
            "invalid completed call before length cutoff must fail responses: {events:?}"
        );
    }

    #[tokio::test]
    async fn mixed_constrained_and_fallback_parallel_tools_enforce_per_tool_policy_on_chat_and_responses() {
        let chat_tools = json!([
            {"type": "function", "function": {"name": "weather", "strict": true, "parameters": weather_schema()}},
            {"type": "function", "function": {"name": "fb", "strict": true, "parameters": oneof_schema()}}
        ]);
        let resp_tools = json!([
            {"type": "function", "name": "weather", "strict": true, "parameters": weather_schema()},
            {"type": "function", "name": "fb", "strict": true, "parameters": oneof_schema()}
        ]);

        let weather_call = call_tokens(
            "\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n<parameter=big>\n9007199254740993123456789\n</parameter>\n</function>\n",
            true,
        );
        // Valid fallback with duplicate keys + raw string -> last-value-wins `"ok"`.
        let fb_valid = call_tokens(
            "\n<function=fb>\n<parameter=x>\nfirst\n</parameter>\n<parameter=x>\nok\n</parameter>\n</function>\n",
            true,
        );
        // Invalid strict fallback (`x` must be string, not integer 4).
        let fb_invalid = call_tokens(
            "\n<function=fb>\n<parameter=x>\n4\n</parameter>\n</function>\n",
            true,
        );
        // Malformed strict fallback (missing `</function>\n`).
        let fb_malformed = call_tokens(
            "\n<function=fb>\n<parameter=x>\n\"ok\"\n</parameter>\n",
            true,
        );

        // Case A: Constrained Call 0 + valid Fallback Call 1 (both Chat SSE/buffered and Responses SSE).
        let mut mixed_ok = weather_call.clone();
        mixed_ok.extend_from_slice(&fb_valid);
        let (status, buf_bytes, _) = send_tokens(
            "/v1/chat/completions",
            json!({
                "model": "fixture", "stream": false, "reasoning_effort": "off",
                "tools": chat_tools, "messages": [{"role": "user", "content": "Call both."}]
            }),
            mixed_ok.clone(),
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let buf: Value = serde_json::from_slice(&buf_bytes).unwrap();
        let buf_calls = buf["choices"][0]["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(buf_calls.len(), 2);

        let (status, sse_bytes, _) = send_tokens(
            "/v1/chat/completions",
            json!({
                "model": "fixture", "stream": true, "reasoning_effort": "off",
                "tools": chat_tools, "messages": [{"role": "user", "content": "Call both."}]
            }),
            mixed_ok.clone(),
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let events = sse_events(&sse_bytes);
        let deltas = chat_tool_deltas(&events);
        let call0_delta_count = deltas.iter().filter(|d| d["index"] == 0).count();
        let call1_delta_count = deltas.iter().filter(|d| d["index"] == 1).count();
        assert!(call0_delta_count > 2, "constrained Call 0 must stream incrementally, got {call0_delta_count}");
        assert_eq!(call1_delta_count, 1, "fallback Call 1 must emit atomically as 1 delta");
        let assembled = assembled_chat_calls(&events);
        assert_eq!(assembled[&0].2, buf_calls[0]["function"]["arguments"].as_str().unwrap());
        assert_eq!(assembled[&1].2, buf_calls[1]["function"]["arguments"].as_str().unwrap());
        assert_eq!(assembled[&1].2, r#"{"x":"ok"}"#);
        assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");

        let (status, resp_bytes, _) = send_tokens(
            "/v1/responses",
            json!({
                "model": "fixture", "stream": true, "store": false,
                "reasoning": {"effort": "none"}, "input": "Call both.", "tools": resp_tools
            }),
            mixed_ok,
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let resp_events = sse_events(&resp_bytes);
        assert_eq!(resp_events.last().unwrap()["type"], "response.completed");
        let resp_out = resp_events.last().unwrap()["response"]["output"].as_array().unwrap();
        let fc: Vec<&Value> = resp_out.iter().filter(|i| i["type"] == "function_call").collect();
        assert_eq!(fc.len(), 2);
        assert_eq!(fc[0]["arguments"], buf_calls[0]["function"]["arguments"]);
        assert_eq!(fc[1]["arguments"], r#"{"x":"ok"}"#);

        // Case B: Constrained Call 0 + invalid strict Fallback Call 1:
        //         Call 0 streams at index 0; Call 1 exposes ZERO deltas and fails cleanly.
        let mut mixed_bad_second = weather_call.clone();
        mixed_bad_second.extend_from_slice(&fb_invalid);
        let (status, bytes, _) = send_tokens(
            "/v1/chat/completions",
            json!({
                "model": "fixture", "stream": true, "reasoning_effort": "off",
                "tools": chat_tools, "messages": [{"role": "user", "content": "Call both."}]
            }),
            mixed_bad_second.clone(),
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let events = sse_events(&bytes);
        let deltas = chat_tool_deltas(&events);
        assert!(deltas.iter().all(|d| d["index"] == 0), "invalid fallback Call 1 leaked: {deltas:?}");
        crate::openai::tests::terminal_sse_error(&bytes);

        let (status, bytes, _) = send_tokens(
            "/v1/responses",
            json!({
                "model": "fixture", "stream": true, "store": false,
                "reasoning": {"effort": "none"}, "input": "Call both.", "tools": resp_tools
            }),
            mixed_bad_second,
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let events = sse_events(&bytes);
        let added_calls: Vec<&Value> = events
            .iter()
            .filter(|e| e["type"] == "response.output_item.added" && e["item"]["type"] == "function_call")
            .collect();
        assert_eq!(added_calls.len(), 1, "invalid fallback Call 1 must not open an output item");
        assert_eq!(added_calls[0]["item"]["name"], "weather");
        assert!(events.iter().any(|e| e["type"] == "response.failed"));

        // Case C: Invalid strict Fallback Call 0 + valid Constrained Call 1:
        //         Invalid Call 0 rejects BEFORE exposing Call 0 OR Call 1.
        let mut mixed_bad_first = fb_invalid;
        mixed_bad_first.extend_from_slice(&weather_call);
        let (status, bytes, _) = send_tokens(
            "/v1/chat/completions",
            json!({
                "model": "fixture", "stream": true, "reasoning_effort": "off",
                "tools": chat_tools, "messages": [{"role": "user", "content": "Call both."}]
            }),
            mixed_bad_first.clone(),
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(chat_tool_deltas(&sse_events(&bytes)).is_empty());
        crate::openai::tests::terminal_sse_error(&bytes);

        let (status, bytes, _) = send_tokens(
            "/v1/responses",
            json!({
                "model": "fixture", "stream": true, "store": false,
                "reasoning": {"effort": "none"}, "input": "Call both.", "tools": resp_tools
            }),
            mixed_bad_first,
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let events = sse_events(&bytes);
        assert!(!responses_has_tool_leak(&events));
        assert!(events.iter().any(|e| e["type"] == "response.failed"));

        // Case D: Valid Fallback Call 0 + valid Constrained Call 1: both succeed.
        let mut fb_then_weather = fb_valid;
        fb_then_weather.extend_from_slice(&weather_call);
        let (status, bytes, _) = send_tokens(
            "/v1/chat/completions",
            json!({
                "model": "fixture", "stream": true, "reasoning_effort": "off",
                "tools": chat_tools, "messages": [{"role": "user", "content": "Call both."}]
            }),
            fb_then_weather,
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let events = sse_events(&bytes);
        let assembled = assembled_chat_calls(&events);
        assert_eq!(assembled.len(), 2);
        assert_eq!(assembled[&0].1, "fb");
        assert_eq!(assembled[&0].2, r#"{"x":"ok"}"#);
        assert_eq!(assembled[&1].1, "weather");
        assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");

        // Case E: Malformed strict Fallback exposes ZERO deltas on Chat SSE and Responses SSE.
        let (status, bytes, _) = send_tokens(
            "/v1/chat/completions",
            json!({
                "model": "fixture", "stream": true, "reasoning_effort": "off",
                "tools": chat_tools, "messages": [{"role": "user", "content": "Call fb."}]
            }),
            fb_malformed.clone(),
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(chat_tool_deltas(&sse_events(&bytes)).is_empty());
        crate::openai::tests::terminal_sse_error(&bytes);

        let (status, bytes, _) = send_tokens(
            "/v1/responses",
            json!({
                "model": "fixture", "stream": true, "store": false,
                "reasoning": {"effort": "none"}, "input": "Call fb.", "tools": resp_tools
            }),
            fb_malformed,
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let events = sse_events(&bytes);
        assert!(!responses_has_tool_leak(&events));
        assert!(events.iter().any(|e| e["type"] == "response.failed"));
    }

    #[tokio::test]
    async fn invalid_complete_calls_nonfinite_numbers_and_malformed_control_sequences_cannot_finish_successfully() {
        let chat_tools = json!([
            {"type": "function", "function": {"name": "weather", "strict": true, "parameters": weather_schema()}},
            {"type": "function", "function": {"name": "fb", "strict": true, "parameters": oneof_schema()}}
        ]);
        let resp_tools = json!([
            {"type": "function", "name": "weather", "strict": true, "parameters": weather_schema()},
            {"type": "function", "name": "fb", "strict": true, "parameters": oneof_schema()}
        ]);

        let invalid_cases: Vec<(&str, Vec<u32>, bool, bool)> = vec![
            (
                "complete-constrained-schema-invalid",
                call_tokens("\n<function=weather>\n<parameter=big>\n7\n</parameter>\n</function>\n", true),
                true,
                false,
            ),
            (
                "constrained-nonfinite-overflow",
                call_tokens(
                    "\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n<parameter=big>\n1e999\n</parameter>\n</function>\n",
                    true,
                ),
                true,
                false,
            ),
            (
                "constrained-nonfinite-nan",
                call_tokens(
                    "\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n<parameter=meta>\n{\"n\":NaN}\n</parameter>\n</function>\n",
                    true,
                ),
                true,
                false,
            ),
            (
                "fallback-nonfinite-infinity",
                call_tokens("\n<function=fb>\n<parameter=x>\n{\"n\":-Infinity}\n</parameter>\n</function>\n", true),
                true,
                true,
            ),
            (
                "constrained-missing-function-close",
                call_tokens("\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n", true),
                true,
                false,
            ),
            (
                "constrained-missing-parameter-close",
                call_tokens("\n<function=weather>\n<parameter=city>\n\"Taipei\"", true),
                true,
                false,
            ),
            (
                "constrained-trailing-after-function-close",
                call_tokens(
                    "\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n</function>\nextra",
                    true,
                ),
                true,
                false,
            ),
            (
                // Buffered `parse_call` preserves official regex extraction, while constrained
                // streaming fails closed on stray text between parameters.
                "constrained-stray-between-params",
                call_tokens(
                    "\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\nGARBAGE\n</function>\n",
                    true,
                ),
                false,
                false,
            ),
            (
                // Buffered `parse_call` preserves official last-value-wins duplicates, while
                // constrained streaming fails closed because the first parameter was already sent.
                "constrained-duplicate-key",
                call_tokens(
                    "\n<function=weather>\n<parameter=city>\n\"A\"\n</parameter>\n<parameter=city>\n\"B\"\n</parameter>\n</function>\n",
                    true,
                ),
                false,
                false,
            ),
            (
                "constrained-eos-before-tool-close",
                {
                    let mut ids = call_tokens(
                        "\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n</function>\n",
                        false,
                    );
                    ids.push(248046);
                    ids
                },
                true,
                false,
            ),
        ];

        for (label, ids, buffered_rejects, must_leak_zero_deltas) in invalid_cases {
            if buffered_rejects {
                // Buffered Chat Completions -> 500
                let (status, _, _) = send_tokens(
                    "/v1/chat/completions",
                    json!({
                        "model": "fixture", "stream": false, "reasoning_effort": "off",
                        "tools": chat_tools, "messages": [{"role": "user", "content": "Run."}]
                    }),
                    ids.clone(),
                    InferenceFinishReason::Stop,
                )
                .await;
                assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "buffered {label}");
            }

            // Streamed Chat Completions SSE -> terminal SSE error, never successful finish
            let (status, bytes, _) = send_tokens(
                "/v1/chat/completions",
                json!({
                    "model": "fixture", "stream": true, "reasoning_effort": "off",
                    "tools": chat_tools, "messages": [{"role": "user", "content": "Run."}]
                }),
                ids.clone(),
                InferenceFinishReason::Stop,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "chat sse {label}");
            let events = sse_events(&bytes);
            assert!(
                !events.iter().any(|e| matches!(
                    e["choices"][0]["finish_reason"].as_str(),
                    Some("stop" | "tool_calls")
                )),
                "chat sse {label}: invalid call must not finish successfully: {events:?}"
            );
            if must_leak_zero_deltas {
                assert!(chat_tool_deltas(&events).is_empty(), "chat sse {label} leaked deltas");
            }
            crate::openai::tests::terminal_sse_error(&bytes);

            // Streamed Responses SSE -> response.failed, never response.completed
            let (status, bytes, _) = send_tokens(
                "/v1/responses",
                json!({
                    "model": "fixture", "stream": true, "store": false,
                    "reasoning": {"effort": "none"}, "input": "Run.", "tools": resp_tools
                }),
                ids,
                InferenceFinishReason::Stop,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "responses sse {label}");
            let events = sse_events(&bytes);
            assert!(
                events.iter().any(|e| e["type"] == "response.failed"),
                "responses sse {label}: expected response.failed, got {events:?}"
            );
            assert!(
                !events.iter().any(|e| e["type"] == "response.completed"),
                "responses sse {label}: invalid call must not complete: {events:?}"
            );
            if must_leak_zero_deltas {
                assert!(!responses_has_tool_leak(&events), "responses sse {label} leaked tool");
            }
        }

        // Literal control-token text spelled with ordinary BPE tokens stays ordinary
        // content and argument string data while real control IDs delimit the call.
        let mut literal_and_call = text("literal <tool_call> </tool_call> </think>");
        literal_and_call.extend(call_tokens(
            "\n<function=weather>\n<parameter=city>\n\"<tool_call></tool_call></think>\"\n</parameter>\n</function>\n",
            true,
        ));
        let (status, bytes, _) = send_tokens(
            "/v1/chat/completions",
            json!({
                "model": "fixture", "stream": true, "reasoning_effort": "off",
                "tools": chat_tools, "messages": [{"role": "user", "content": "Run."}]
            }),
            literal_and_call,
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let events = sse_events(&bytes);
        let content: String = events
            .iter()
            .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(content, "literal <tool_call> </tool_call> </think>");
        let assembled = assembled_chat_calls(&events);
        assert_eq!(assembled[&0].2, r#"{"city":"<tool_call></tool_call></think>"}"#);
        assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
    }

    #[tokio::test]
    async fn assisted_required_and_zero_arg_constrained_tools_stream_per_parameter_on_chat_and_responses() {
        let non_strict_chat = json!([
            {"type": "function", "function": {"name": "weather", "parameters": weather_schema()}},
            {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}, "additionalProperties": false}}},
            {"type": "function", "function": {"name": "open_obj", "parameters": {"type": "object"}}}
        ]);
        let non_strict_resp = json!([
            {"type": "function", "name": "weather", "parameters": weather_schema()},
            {"type": "function", "name": "ping", "parameters": {"type": "object", "properties": {}, "additionalProperties": false}},
            {"type": "function", "name": "open_obj", "parameters": {"type": "object"}}
        ]);

        // 1. Chat with `tool_decoding_assistance: true` (non-strict): declared-parameter
        //    `weather` streams while paused; open-object `open_obj` falls back to `any_text`
        //    and holds atomically.
        let before = call_tokens("\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>", false);
        let mut after = text("\n</function>\n");
        after.push(output::TOOL_CLOSE);
        let (paused, full) = run_paused_stream(
            "/v1/chat/completions",
            json!({
                "model": "fixture", "stream": true, "reasoning_effort": "off",
                "tool_decoding_assistance": true, "tools": non_strict_chat,
                "messages": [{"role": "user", "content": "Weather?"}]
            }),
            before.clone(),
            after.clone(),
            InferenceFinishReason::Stop,
            Some("Taipei"),
        )
        .await;
        assert_eq!(assembled_chat_calls(&sse_events(&paused))[&0].2, r#"{"city":"Taipei""#);
        assert_eq!(assembled_chat_calls(&sse_events(&full))[&0].2, r#"{"city":"Taipei"}"#);

        let open_before = call_tokens("\n<function=open_obj>\n<parameter=k>\nraw val\n</parameter>\n</function>\n", false);
        let (paused, full) = run_paused_stream(
            "/v1/chat/completions",
            json!({
                "model": "fixture", "stream": true, "reasoning_effort": "off",
                "tool_decoding_assistance": true, "tools": non_strict_chat,
                "messages": [{"role": "user", "content": "Open?"}]
            }),
            open_before,
            vec![output::TOOL_CLOSE],
            InferenceFinishReason::Stop,
            None,
        )
        .await;
        assert!(chat_tool_deltas(&sse_events(&paused)).is_empty());
        assert_eq!(assembled_chat_calls(&sse_events(&full))[&0].2, r#"{"k":"raw val"}"#);

        // 2. Responses with `tool_choice: "required"` (non-strict): `weather` streams while paused.
        let (paused, full) = run_paused_stream(
            "/v1/responses",
            json!({
                "model": "fixture", "stream": true, "store": false,
                "reasoning": {"effort": "none"}, "input": "Weather?",
                "tool_choice": "required", "tools": non_strict_resp
            }),
            before,
            after,
            InferenceFinishReason::Stop,
            Some("Taipei"),
        )
        .await;
        let paused_args: String = sse_events(&paused)
            .iter()
            .filter(|e| e["type"] == "response.function_call_arguments.delta")
            .filter_map(|e| e["delta"].as_str())
            .collect();
        assert_eq!(paused_args, r#"{"city":"Taipei""#);
        let full_events = sse_events(&full);
        assert_eq!(full_events.last().unwrap()["type"], "response.completed");

        // 3. Zero-parameter constrained tool (`ping`) emits `{}` identically across buffered,
        //    Chat SSE, and Responses SSE.
        let ping_ids = call_tokens("\n<function=ping>\n</function>\n", true);
        let (status, buf_bytes, _) = send_tokens(
            "/v1/chat/completions",
            json!({
                "model": "fixture", "stream": false, "reasoning_effort": "off",
                "tool_choice": {"type": "function", "function": {"name": "ping"}},
                "tools": non_strict_chat,
                "messages": [{"role": "user", "content": "Ping."}]
            }),
            ping_ids.clone(),
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let buf: Value = serde_json::from_slice(&buf_bytes).unwrap();
        assert_eq!(buf["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{}");

        let (status, sse_bytes, _) = send_tokens(
            "/v1/chat/completions",
            json!({
                "model": "fixture", "stream": true, "reasoning_effort": "off",
                "tool_choice": {"type": "function", "function": {"name": "ping"}},
                "tools": non_strict_chat,
                "messages": [{"role": "user", "content": "Ping."}]
            }),
            ping_ids.clone(),
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(assembled_chat_calls(&sse_events(&sse_bytes))[&0].2, "{}");

        let (status, resp_bytes, _) = send_tokens(
            "/v1/responses",
            json!({
                "model": "fixture", "stream": true, "store": false,
                "reasoning": {"effort": "none"}, "input": "Ping.",
                "tool_choice": {"type": "function", "name": "ping"},
                "tools": non_strict_resp
            }),
            ping_ids,
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let resp_events = sse_events(&resp_bytes);
        let resp_args: String = resp_events
            .iter()
            .filter(|e| e["type"] == "response.function_call_arguments.delta")
            .filter_map(|e| e["delta"].as_str())
            .collect();
        assert_eq!(resp_args, "{}");
        assert_eq!(resp_events.last().unwrap()["type"], "response.completed");
    }
}
