use super::*;
use crate::openai::{
    chat::{ergo, ernie55_flash, glm5, hy4_flash, kimi, mistral, muse, qwen4, qwen4_moe, step5},
    router_for_model, ConsoleHub, GatewayMount, InferenceChunk, InferenceFinishReason,
    ModelEncoding, ModelProfile, NativeLimits, NativeRequest, PromptUsage,
};
use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
};
use deepseek_recipe::{
    openai::chat_completion::response::ChatCompletionChunkGenerator,
    stream::{ChunkGenerator, CompletionUsage, FinishReason, OutputChunk},
};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tower::ServiceExt;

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

fn responses_has_tool_leak(events: &[Value]) -> bool {
    events.iter().any(|event| {
        event["item"]["type"] == "function_call"
            || event["type"] == "response.function_call_arguments.delta"
            || event["type"] == "response.function_call_arguments.done"
    })
}

fn lookup_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": false
    })
}

fn lookup_tool(strict: bool) -> ToolDefinition {
    ToolDefinition {
        name: "lookup".into(),
        description: Some("Look up a city.".into()),
        parameters: lookup_schema(),
        strict: Some(strict),
    }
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

fn oneof_tool(name: &str, strict: bool) -> ToolDefinition {
    ToolDefinition {
        name: name.into(),
        description: Some("Fallback schema tool.".into()),
        parameters: oneof_schema(),
        strict: Some(strict),
    }
}

struct FamilyCase {
    name: &'static str,
    encoding: fn() -> ModelEncoding,
    thinking_off: bool,
    valid_call: &'static str,
    truncated_call: &'static str,
    malformed_call: &'static str,
    parallel_truncated: Option<&'static str>,
    streams_when_constrained: bool,
}

fn eight_audited_families() -> Vec<FamilyCase> {
    vec![
        FamilyCase {
            name: "ergo",
            encoding: || ModelEncoding::Ergo(Arc::new(ergo::fixtures::encoding())),
            thinking_off: true,
            valid_call: r#"<ctrl3>{"name":"lookup","arguments":{"city":"Taipei"}}<ctrl4><ctrl100>"#,
            truncated_call: r#"<ctrl3>{"name":"lookup","arguments":{"city":"Tai"#,
            malformed_call: r#"<ctrl3>{"name":"lookup","arguments":{"city":"Taipei"},"extra":1}<ctrl4><ctrl100>"#,
            parallel_truncated: Some(
                r#"<ctrl3>{"name":"lookup","arguments":{"city":"Taipei"}}<ctrl4><ctrl3>{"name":"lookup","arguments":{"city":"Os"#,
            ),
            streams_when_constrained: true,
        },
        FamilyCase {
            name: "ernie",
            encoding: || ModelEncoding::Ernie55Flash(Arc::new(ernie55_flash::fixtures::encoding())),
            thinking_off: true,
            valid_call: "<ernie:tool_call>\n<invoke name=\"lookup\"><parameter name=\"city\">Taipei</parameter></invoke>\n</ernie:tool_call>",
            truncated_call: "<ernie:tool_call>\n<invoke name=\"lookup\"><parameter name=\"city\">Tai",
            malformed_call: "<ernie:tool_call>\n<invoke name=\"lookup\"><parameter name=\"city\">Taipei</ernie:tool_call>",
            parallel_truncated: None,
            // ERNIE buffers each `<invoke>` to resolve raw-string vs JSON parameter values.
            streams_when_constrained: false,
        },
        FamilyCase {
            name: "kimi",
            encoding: || ModelEncoding::Kimi(Arc::new(kimi::fixture_encoding())),
            thinking_off: true,
            valid_call: "<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"lookup\" index=\"1\"<|sep|><|open|>argument key=\"city\" type=\"string\"<|sep|>Taipei<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>",
            truncated_call: "<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"lookup\" index=\"1\"<|sep|><|open|>argument key=\"city\" type=\"string\"<|sep|>Tai",
            malformed_call: "<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"lookup\" index=\"1\"<|sep|><|open|>json type=\"object\"<|sep|>{\"city\":\"Taipei\"}<|close|>json<|sep|><|close|>tools<|sep|><|close|>message<|sep|>",
            parallel_truncated: Some(
                "<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"lookup\" index=\"1\"<|sep|><|open|>argument key=\"city\" type=\"string\"<|sep|>Taipei<|close|>argument<|sep|><|close|>call<|sep|><|open|>call tool=\"lookup\" index=\"2\"<|sep|><|open|>argument key=\"city\" type=\"string\"<|sep|>Os",
            ),
            streams_when_constrained: true,
        },
        FamilyCase {
            name: "glm5",
            encoding: || ModelEncoding::Glm(Arc::new(glm5::fixtures::encoding())),
            thinking_off: true,
            valid_call: "<tool_call>lookup<arg_key>city</arg_key><arg_value>Taipei</arg_value></tool_call>",
            truncated_call: "<tool_call>lookup<arg_key>city</arg_key><arg_value>Tai",
            malformed_call: "<tool_call>lookup<arg_key>city</arg_key>Taipei</tool_call>",
            parallel_truncated: Some(
                "<tool_call>lookup<arg_key>city</arg_key><arg_value>Taipei</arg_value></tool_call><tool_call>lookup<arg_key>city</arg_key><arg_value>Os",
            ),
            streams_when_constrained: true,
        },
        FamilyCase {
            name: "step5",
            encoding: || ModelEncoding::Step5(Arc::new(step5::fixtures::encoding())),
            thinking_off: false,
            valid_call: "Plan.</think><tool_call>\n<function=lookup>\n<parameter=city>\nTaipei\n</parameter>\n</function>\n</tool_call>",
            truncated_call: "Plan.</think><tool_call>\n<function=lookup>\n<parameter=city>\nTai",
            malformed_call: "Plan.</think><tool_call>\n<function=lookup>\n<parameter=city>\nTaipei\n</function>\n</tool_call>",
            parallel_truncated: Some(
                "Plan.</think><tool_call>\n<function=lookup>\n<parameter=city>\nTaipei\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=lookup>\n<parameter=city>\nOs",
            ),
            streams_when_constrained: true,
        },
        FamilyCase {
            name: "muse",
            encoding: || ModelEncoding::Muse(Arc::new(muse::fixtures::encoding())),
            thinking_off: false,
            valid_call: " to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n<atem:parameter name=\"city\">Taipei</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
            truncated_call: " to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n<atem:parameter name=\"city\">Tai",
            malformed_call: " to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n<atem:parameter name=\"city\">Taipei</atem:parameter>\n</atem:invoke>\ntrailing<|eot|>",
            parallel_truncated: Some(
                " to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n<atem:parameter name=\"city\">Taipei</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n<atem:parameter name=\"city\">Os",
            ),
            streams_when_constrained: true,
        },
        FamilyCase {
            name: "mistral",
            encoding: || ModelEncoding::Mistral(Arc::new(mistral::fixtures::encoding())),
            thinking_off: false,
            valid_call: r#"[TOOL_CALLS]lookup[ARGS]{"city":"Taipei"}"#,
            truncated_call: r#"[TOOL_CALLS]lookup[ARGS]{"city":"Tai"#,
            malformed_call: r#"[TOOL_CALLS]lookup[ARGS]{bad}"#,
            parallel_truncated: Some(
                r#"[TOOL_CALLS]lookup[ARGS]{"city":"Taipei"}[TOOL_CALLS]lookup[ARGS]{"city":"Os"#,
            ),
            streams_when_constrained: true,
        },
        FamilyCase {
            name: "qwen",
            encoding: || ModelEncoding::Qwen(Arc::new(qwen4::fixtures::encoding())),
            thinking_off: true,
            valid_call: "<tool_call>\n<function=lookup>\n<parameter=city>\nTaipei\n</parameter>\n</function>\n</tool_call>",
            truncated_call: "<tool_call>\n<function=lookup>\n<parameter=city>\nTai",
            malformed_call: "<tool_call>\n<function=lookup>\n<parameter=city>\nTaipei\n</function>\n</tool_call>",
            parallel_truncated: Some(
                "<tool_call>\n<function=lookup>\n<parameter=city>\nTaipei\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=lookup>\n<parameter=city>\nOs",
            ),
            streams_when_constrained: true,
        },
    ]
}

fn profile_with_gateway(name: &str, encoding: ModelEncoding) -> ModelProfile {
    let mut profile = ModelProfile::new(name, encoding);
    profile.gateway = Some(Arc::new(GatewayMount {
        models: crate::gateway::ModelMap::single(name),
        snapshot: None,
        search: None,
        transcriber: None,
        synthesizer: None,
        gate: None,
        origins: Default::default(),
    }));
    profile
}

async fn send_scripted_text(
    profile: ModelProfile,
    path: &str,
    body: Value,
    reply: &str,
    finish: InferenceFinishReason,
    characterwise: bool,
) -> (StatusCode, Vec<u8>, bool) {
    let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
    let reply = reply.to_owned();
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
        let parts: Vec<String> = if characterwise {
            reply.chars().map(|ch| ch.to_string()).collect()
        } else {
            vec![reply]
        };
        for content in parts {
            if job
                .events
                .send(Ok(InferenceChunk::Text {
                    content,
                    content_tokens: 1,
                }))
                .is_err()
            {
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
        std::time::Duration::from_secs(5),
        ConsoleHub::disabled(),
        profile,
    );
    let request = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap().to_vec();
    worker.await.unwrap();
    let constrained = *saw_constraint.lock().unwrap();
    (status, bytes, constrained)
}

async fn send_scripted_tokens(
    profile: ModelProfile,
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
        std::time::Duration::from_secs(5),
        ConsoleHub::disabled(),
        profile,
    );
    let request = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap().to_vec();
    worker.await.unwrap();
    let constrained = *saw_constraint.lock().unwrap();
    (status, bytes, constrained)
}

fn qwen4_moe_call_tokens(name: &str, param: &str, value: &str, closed: bool) -> Vec<u32> {
    let mut ids = vec![qwen4_moe::output::TOOL_OPEN];
    let body = if closed {
        format!("\n<function={name}>\n<parameter={param}>\n{value}\n</parameter>\n</function>\n")
    } else {
        format!("\n<function={name}>\n<parameter={param}>\n{value}")
    };
    ids.extend(body.bytes().map(u32::from));
    if closed {
        ids.push(qwen4_moe::output::TOOL_CLOSE);
    }
    ids
}

#[test]
fn grammar_outcome_classifies_constrained_unconstrained_and_fallback_across_all_syntaxes() {
    let tool = lookup_tool(false);
    let strict_tool = lookup_tool(true);
    for syntax in [
        ToolSyntax::ErgoJson,
        ToolSyntax::ErnieXml,
        ToolSyntax::KimiXtml,
        ToolSyntax::GlmXml,
        ToolSyntax::QwenXml(Default::default()),
        ToolSyntax::MuseAtem,
        ToolSyntax::MistralCalls,
        ToolSyntax::Dsml,
        ToolSyntax::InklingJson { sort_nested: true },
        ToolSyntax::MiniMaxXml,
    ] {
        let unconstrained = ToolConstraints::new(&[tool.clone()], ToolChoice::Auto, false, true, false, syntax)
            .unwrap()
            .unwrap();
        assert!(unconstrained.format.is_none(), "{syntax:?}");
        assert_eq!(unconstrained.grammar_outcome("lookup"), Some(ToolGrammarOutcome::Unconstrained), "{syntax:?}");
        assert!(unconstrained.is_atomic("lookup"), "{syntax:?}");
        assert!(unconstrained.is_atomic("undeclared"), "{syntax:?}");
        assert_eq!(unconstrained.grammar_outcome("undeclared"), None);

        let assisted = ToolConstraints::new(&[tool.clone()], ToolChoice::Auto, false, true, true, syntax)
            .unwrap()
            .unwrap();
        assert!(assisted.format.is_some(), "{syntax:?}");
        assert_eq!(assisted.grammar_outcome("lookup"), Some(ToolGrammarOutcome::Constrained), "{syntax:?}");
        assert!(!assisted.is_atomic("lookup"), "{syntax:?}");

        let strict = ToolConstraints::new(&[strict_tool.clone()], ToolChoice::Auto, false, true, false, syntax)
            .unwrap()
            .unwrap();
        assert!(strict.format.is_some(), "{syntax:?}");
        assert_eq!(strict.grammar_outcome("lookup"), Some(ToolGrammarOutcome::Constrained), "{syntax:?}");
        assert!(!strict.is_atomic("lookup"), "{syntax:?}");
    }

    // MiniMax optional fallback on unsupported schema marks Fallback (atomic).
    let mm_fallback = ToolConstraints::new(
        &[oneof_tool("fallback_tool", false)],
        ToolChoice::Auto,
        false,
        true,
        true,
        ToolSyntax::MiniMaxXml,
    )
    .unwrap()
    .unwrap();
    assert!(mm_fallback.format.is_none());
    assert_eq!(mm_fallback.grammar_outcome("fallback_tool"), Some(ToolGrammarOutcome::Fallback));
    assert!(mm_fallback.is_atomic("fallback_tool"));

    // Hy4 uses regex-only tag syntax (no JSON-schema grammar): constrained requests classify as Fallback (atomic).
    let hy4_unconstrained = ToolConstraints::new(
        &[tool.clone()],
        ToolChoice::Auto,
        false,
        true,
        false,
        ToolSyntax::Hy4Xml(hy4_flash::Hy4TokenIds::hy4_flash().tools),
    )
    .unwrap()
    .unwrap();
    assert_eq!(hy4_unconstrained.grammar_outcome("lookup"), Some(ToolGrammarOutcome::Unconstrained));
    assert!(hy4_unconstrained.is_atomic("lookup"));

    let hy4_strict = ToolConstraints::new(
        &[strict_tool.clone()],
        ToolChoice::Auto,
        false,
        true,
        false,
        ToolSyntax::Hy4Xml(hy4_flash::Hy4TokenIds::hy4_flash().tools),
    )
    .unwrap()
    .unwrap();
    assert!(hy4_strict.format.is_some());
    assert_eq!(hy4_strict.grammar_outcome("lookup"), Some(ToolGrammarOutcome::Fallback));
    assert!(hy4_strict.is_atomic("lookup"));

    // Qwen4Moe: unconstrained vs constrained declared-parameters vs strict-fallback any_text,
    // including mixed tools within the same request.
    let moe_unconstrained = ToolConstraints::new(
        &[tool.clone()],
        ToolChoice::Auto,
        false,
        true,
        false,
        ToolSyntax::Qwen4Moe,
    )
    .unwrap()
    .unwrap();
    assert_eq!(moe_unconstrained.grammar_outcome("lookup"), Some(ToolGrammarOutcome::Unconstrained));
    assert!(moe_unconstrained.is_atomic("lookup"));

    let moe_mixed = ToolConstraints::new(
        &[strict_tool, oneof_tool("fallback_tool", true)],
        ToolChoice::Auto,
        false,
        true,
        true,
        ToolSyntax::Qwen4Moe,
    )
    .unwrap()
    .unwrap();
    assert!(moe_mixed.format.is_some());
    assert_eq!(moe_mixed.grammar_outcome("lookup"), Some(ToolGrammarOutcome::Constrained));
    assert!(!moe_mixed.is_atomic("lookup"));
    assert_eq!(moe_mixed.grammar_outcome("fallback_tool"), Some(ToolGrammarOutcome::Fallback));
    assert!(moe_mixed.is_atomic("fallback_tool"));
}

#[tokio::test]
async fn validator_step_enforces_shared_outcome_contract_for_incremental_atomic_and_mixed_tools() {
    async fn make_chunks(calls: Vec<(&str, Vec<&str>)>, finish: FinishReason) -> Vec<crate::openai::ChatChunk> {
        let mut gen = ChatCompletionChunkGenerator::new("test".into(), "fixture".into(), false, false);
        let mut out = Vec::new();
        for (name, parts) in calls {
            out.extend(
                gen.generate(OutputChunk::ToolCall {
                    tool_name: name.into(),
                    arguments: String::new(),
                })
                .await,
            );
            for part in parts {
                out.extend(
                    gen.generate(OutputChunk::ToolArgumentsDelta {
                        content: part.into(),
                    })
                    .await,
                );
            }
        }
        out.extend(
            gen.generate(OutputChunk::Finish {
                reason: finish,
                stop_sequence: None,
                usage: CompletionUsage::default(),
            })
            .await,
        );
        out
    }

    // 1. Constrained non-fallback (Qwen4Moe declared parameters): streaming emits incrementally,
    //    buffered holds and coalesces atomically.
    let constrained_tc = ToolConstraints::new(
        &[lookup_tool(true)],
        ToolChoice::Auto,
        false,
        true,
        true,
        ToolSyntax::Qwen4Moe,
    )
    .unwrap();
    let mut chunks = make_chunks(
        vec![("lookup", vec![r#"{"city":"#, r#""Taipei"}"#])],
        FinishReason::ToolCalls,
    )
    .await;
    let finish_chunk = chunks.pop().unwrap();
    let mut streaming_val = CompletionValidator::new(None, constrained_tc, true);
    let mut emitted_before_finish = 0usize;
    for chunk in chunks {
        emitted_before_finish += streaming_val.step(chunk).unwrap().len();
    }
    assert_eq!(emitted_before_finish, 3, "constrained streaming emits Start + each delta immediately");
    assert_eq!(streaming_val.step(finish_chunk).unwrap().len(), 1);

    let buffered_tc = ToolConstraints::new(
        &[lookup_tool(true)],
        ToolChoice::Auto,
        false,
        true,
        true,
        ToolSyntax::Qwen4Moe,
    )
    .unwrap();
    let mut chunks = make_chunks(
        vec![("lookup", vec![r#"{"city":"#, r#""Taipei"}"#])],
        FinishReason::ToolCalls,
    )
    .await;
    let finish_chunk = chunks.pop().unwrap();
    let mut buffered_val = CompletionValidator::new(None, buffered_tc, false);
    for chunk in chunks {
        assert!(buffered_val.step(chunk).unwrap().is_empty(), "buffered call stays held");
    }
    let final_ready = buffered_val.step(finish_chunk).unwrap();
    assert_eq!(final_ready.len(), 2, "buffered call flushes one coalesced Start chunk + Finish");

    // 2. Strict-fallback (Qwen4Moe oneOf -> any_text): valid call emits atomically;
    //    invalid strict args reject BEFORE emitting any delta.
    for (parts, valid) in [
        (vec![r#"{"x":"#, r#""ok"}"#], true),
        (vec![r#"{"x":"#, r#"4}"#], false),
    ] {
        let tc = ToolConstraints::new(
            &[oneof_tool("fb", true)],
            ToolChoice::Auto,
            false,
            true,
            true,
            ToolSyntax::Qwen4Moe,
        )
        .unwrap();
        let mut validator = CompletionValidator::new(None, tc, true);
        let chunks = make_chunks(vec![("fb", parts)], FinishReason::ToolCalls).await;
        let mut emitted = Vec::new();
        let mut err = None;
        for chunk in chunks {
            match validator.step(chunk) {
                Ok(ready) => emitted.extend(ready),
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        assert_eq!(err.is_none(), valid, "valid={valid} err={err:?}");
        let emitted_values: Vec<Value> = emitted.iter().map(|c| serde_json::to_value(c).unwrap()).collect();
        let deltas = chat_tool_deltas(&emitted_values);
        if valid {
            assert_eq!(deltas.len(), 1, "strict-fallback valid call emits as one atomic delta");
            assert_eq!(deltas[0]["function"]["arguments"], r#"{"x":"ok"}"#);
        } else {
            assert!(deltas.is_empty(), "strict-fallback invalid call leaked deltas: {deltas:?}");
        }
    }

    // 3. Mixed request: Constrained Tool A streams incrementally; Fallback Tool B is atomic and
    //    rejects invalid strict args with zero Tool B delta leakage.
    let mixed_tc = ToolConstraints::new(
        &[lookup_tool(true), oneof_tool("fb", true)],
        ToolChoice::Auto,
        false,
        true,
        true,
        ToolSyntax::Qwen4Moe,
    )
    .unwrap();
    let mut mixed_val = CompletionValidator::new(None, mixed_tc, true);
    let mixed_chunks = make_chunks(
        vec![
            ("lookup", vec![r#"{"city":"#, r#""Taipei"}"#]),
            ("fb", vec![r#"{"x":"#, r#"4}"#]),
        ],
        FinishReason::ToolCalls,
    )
    .await;
    let mut emitted = Vec::new();
    let mut failed = false;
    for chunk in mixed_chunks {
        match mixed_val.step(chunk) {
            Ok(ready) => emitted.extend(ready),
            Err(_) => {
                failed = true;
                break;
            }
        }
    }
    assert!(failed, "invalid strict-fallback second call must fail");
    let emitted_values: Vec<Value> = emitted.iter().map(|c| serde_json::to_value(c).unwrap()).collect();
    let deltas = chat_tool_deltas(&emitted_values);
    assert_eq!(deltas.len(), 3, "constrained first tool streamed incrementally (Start + 2 deltas)");
    assert!(
        deltas.iter().all(|d| d["index"] == 0),
        "invalid strict-fallback second tool must leak zero deltas: {deltas:?}"
    );

    // 4. Unconstrained parallel_tool_calls=false fails on Call 1 Start BEFORE leaking Call 0.
    let no_parallel_tc = ToolConstraints::new(
        &[lookup_tool(false)],
        ToolChoice::Auto,
        false,
        false,
        false,
        ToolSyntax::GlmXml,
    )
    .unwrap();
    let mut no_parallel_val = CompletionValidator::new(None, no_parallel_tc, true);
    let two_calls = make_chunks(
        vec![
            ("lookup", vec![r#"{"city":"Taipei"}"#]),
            ("lookup", vec![r#"{"city":"Oslo"}"#]),
        ],
        FinishReason::ToolCalls,
    )
    .await;
    let mut emitted = Vec::new();
    let mut err_msg = String::new();
    for chunk in two_calls {
        match no_parallel_val.step(chunk) {
            Ok(ready) => emitted.extend(ready),
            Err(e) => {
                err_msg = e.to_string();
                break;
            }
        }
    }
    assert!(err_msg.contains("parallel_tool_calls=false"), "{err_msg}");
    assert!(emitted.is_empty(), "Call 0 must not leak before parallel_tool_calls=false failure");

    // 5. Length truncation on held strict-fallback call:
    //    - incomplete JSON tail is dropped cleanly (Ok, zero tool-call chunks);
    //    - complete but schema-invalid JSON is still rejected (Err, zero tool-call chunks).
    for (parts, expect_ok) in [
        (vec![r#"{"x":"#, r#""unclosed"#], true),
        (vec![r#"{"x":"#, r#"4}"#], false),
    ] {
        let tc = ToolConstraints::new(
            &[oneof_tool("fb", true)],
            ToolChoice::Auto,
            false,
            true,
            true,
            ToolSyntax::Qwen4Moe,
        )
        .unwrap();
        let mut validator = CompletionValidator::new(None, tc, true);
        let chunks = make_chunks(vec![("fb", parts)], FinishReason::Length).await;
        let mut emitted = Vec::new();
        let mut err = None;
        for chunk in chunks {
            match validator.step(chunk) {
                Ok(ready) => emitted.extend(ready),
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        assert_eq!(err.is_none(), expect_ok, "expect_ok={expect_ok} err={err:?}");
        let emitted_values: Vec<Value> = emitted.iter().map(|c| serde_json::to_value(c).unwrap()).collect();
        assert!(chat_tool_deltas(&emitted_values).is_empty(), "zero tool deltas should leak on length");
    }
}

#[tokio::test]
async fn constrained_non_fallback_streams_incrementally_across_families() {
    let tools = json!([{
        "type": "function",
        "function": {"name": "lookup", "parameters": lookup_schema()}
    }]);
    for family in eight_audited_families()
        .into_iter()
        .filter(|family| family.streams_when_constrained)
    {
        let model_id = format!("test-{}", family.name);
        let mut body = json!({
            "model": model_id,
            "stream": true,
            "tools": tools,
            "tool_decoding_assistance": true,
            "messages": [{"role": "user", "content": "Weather in Taipei?"}]
        });
        if family.thinking_off {
            body["thinking"] = json!({"type": "disabled"});
        }
        let (status, bytes, constrained) = send_scripted_text(
            profile_with_gateway(&model_id, (family.encoding)()),
            "/v1/chat/completions",
            body,
            family.valid_call,
            InferenceFinishReason::Stop,
            true,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", family.name);
        assert!(constrained, "{} with assistance=true must attach a constraint", family.name);
        let events = sse_events(&bytes);
        let deltas = chat_tool_deltas(&events);
        assert!(
            deltas.len() > 2,
            "{}: constrained non-fallback call should stream incrementally, got {} deltas",
            family.name,
            deltas.len()
        );
        let args: String = deltas
            .iter()
            .filter_map(|delta| delta["function"]["arguments"].as_str())
            .collect();
        assert_eq!(
            serde_json::from_str::<Value>(&args).unwrap(),
            json!({"city": "Taipei"}),
            "{}",
            family.name
        );
        assert_eq!(
            events.last().unwrap()["choices"][0]["finish_reason"],
            "tool_calls",
            "{}",
            family.name
        );
    }
}

#[tokio::test]
async fn unconstrained_emits_atomically_and_blocks_malformed_leakage_across_all_eight_families() {
    let chat_tools = json!([{
        "type": "function",
        "function": {"name": "lookup", "parameters": lookup_schema()}
    }]);
    let responses_tools = json!([{
        "type": "function",
        "name": "lookup",
        "parameters": lookup_schema()
    }]);

    for family in eight_audited_families() {
        let model_id = format!("test-{}", family.name);

        // 1. Valid unconstrained call: Chat (buffered + SSE) and Responses (buffered + SSE).
        for streaming in [false, true] {
            let mut chat_body = json!({
                "model": model_id,
                "stream": streaming,
                "tools": chat_tools,
                "messages": [{"role": "user", "content": "Weather in Taipei?"}]
            });
            if family.thinking_off {
                chat_body["thinking"] = json!({"type": "disabled"});
            }
            let (status, bytes, constrained) = send_scripted_text(
                profile_with_gateway(&model_id, (family.encoding)()),
                "/v1/chat/completions",
                chat_body,
                family.valid_call,
                InferenceFinishReason::Stop,
                true,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "chat valid {}/stream={streaming}", family.name);
            assert!(!constrained, "chat valid {} should be unconstrained", family.name);
            if streaming {
                let events = sse_events(&bytes);
                let deltas = chat_tool_deltas(&events);
                assert_eq!(
                    deltas.len(),
                    1,
                    "{}: unconstrained chat stream must emit 1 atomic tool_calls delta, got {}",
                    family.name,
                    deltas.len()
                );
                assert_eq!(deltas[0]["function"]["name"], "lookup", "{}", family.name);
                assert_eq!(
                    serde_json::from_str::<Value>(deltas[0]["function"]["arguments"].as_str().unwrap()).unwrap(),
                    json!({"city": "Taipei"}),
                    "{}",
                    family.name
                );
                assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "tool_calls", "{}", family.name);
            } else {
                let value: Value = serde_json::from_slice(&bytes).unwrap();
                let call = &value["choices"][0]["message"]["tool_calls"][0];
                assert_eq!(call["function"]["name"], "lookup", "{}", family.name);
                assert_eq!(
                    serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(),
                    json!({"city": "Taipei"}),
                    "{}",
                    family.name
                );
                assert_eq!(value["choices"][0]["finish_reason"], "tool_calls", "{}", family.name);
            }

            let mut resp_body = json!({
                "model": model_id,
                "stream": streaming,
                "store": false,
                "input": "Weather in Taipei?",
                "tools": responses_tools
            });
            if family.thinking_off {
                resp_body["reasoning"] = json!({"effort": "none"});
            }
            let (status, bytes, constrained) = send_scripted_text(
                profile_with_gateway(&model_id, (family.encoding)()),
                "/v1/responses",
                resp_body,
                family.valid_call,
                InferenceFinishReason::Stop,
                true,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "responses valid {}/stream={streaming}", family.name);
            assert!(!constrained, "responses valid {} should be unconstrained", family.name);
            if streaming {
                let events = sse_events(&bytes);
                let arg_deltas: Vec<&Value> = events
                    .iter()
                    .filter(|event| event["type"] == "response.function_call_arguments.delta")
                    .collect();
                assert_eq!(
                    arg_deltas.len(),
                    1,
                    "{}: unconstrained Responses stream must emit 1 atomic arguments delta, got {}",
                    family.name,
                    arg_deltas.len()
                );
                assert_eq!(
                    serde_json::from_str::<Value>(arg_deltas[0]["delta"].as_str().unwrap()).unwrap(),
                    json!({"city": "Taipei"}),
                    "{}",
                    family.name
                );
                assert_eq!(events.last().unwrap()["type"], "response.completed", "{}", family.name);
            } else {
                let value: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(value["status"], "completed", "{}", family.name);
                let call = value["output"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|item| item["type"] == "function_call")
                    .unwrap_or_else(|| panic!("{}: missing function_call in {value}", family.name));
                assert_eq!(call["name"], "lookup", "{}", family.name);
                assert_eq!(
                    serde_json::from_str::<Value>(call["arguments"].as_str().unwrap()).unwrap(),
                    json!({"city": "Taipei"}),
                    "{}",
                    family.name
                );
            }
        }

        // 2. Malformed unconstrained call (character-wise SSE): zero leaked partial tool deltas
        //    on both Chat Completions and Responses API.
        let mut bad_chat = json!({
            "model": model_id,
            "stream": true,
            "tools": chat_tools,
            "messages": [{"role": "user", "content": "Weather in Taipei?"}]
        });
        if family.thinking_off {
            bad_chat["thinking"] = json!({"type": "disabled"});
        }
        let (status, bytes, _) = send_scripted_text(
            profile_with_gateway(&model_id, (family.encoding)()),
            "/v1/chat/completions",
            bad_chat,
            family.malformed_call,
            InferenceFinishReason::Stop,
            true,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "malformed chat {}", family.name);
        let events = sse_events(&bytes);
        assert!(
            chat_tool_deltas(&events).is_empty(),
            "{}: malformed unconstrained chat call leaked tool_calls deltas: {:?}",
            family.name,
            events
        );
        if family.name != "ernie" {
            crate::openai::tests::terminal_sse_error(&bytes);
        }

        let mut bad_resp = json!({
            "model": model_id,
            "stream": true,
            "store": false,
            "input": "Weather in Taipei?",
            "tools": responses_tools
        });
        if family.thinking_off {
            bad_resp["reasoning"] = json!({"effort": "none"});
        }
        let (status, bytes, _) = send_scripted_text(
            profile_with_gateway(&model_id, (family.encoding)()),
            "/v1/responses",
            bad_resp,
            family.malformed_call,
            InferenceFinishReason::Stop,
            true,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "malformed responses {}", family.name);
        let events = sse_events(&bytes);
        assert!(
            !responses_has_tool_leak(&events),
            "{}: malformed unconstrained responses call leaked function_call events: {:?}",
            family.name,
            events
        );
        if family.name != "ernie" {
            assert!(
                events.iter().any(|event| event["type"] == "response.failed"),
                "{}: expected response.failed, got {:?}",
                family.name,
                events
            );
        }
    }
}

#[tokio::test]
async fn strict_fallback_emits_atomically_without_partial_leakage_on_chat_and_responses() {
    // 1. Qwen4Moe strict-fallback (`oneOf` -> `any_text` fallback):
    //    valid call emits atomically; invalid strict call rejects with zero leaked deltas.
    let moe_chat_tools = json!([{
        "type": "function",
        "function": {"name": "fb", "strict": true, "parameters": oneof_schema()}
    }]);
    let moe_resp_tools = json!([{
        "type": "function",
        "name": "fb",
        "strict": true,
        "parameters": oneof_schema()
    }]);
    for (value, valid) in [("ok", true), ("4", false)] {
        let tokens = qwen4_moe_call_tokens("fb", "x", value, true);
        for streaming in [false, true] {
            let chat_body = json!({
                "model": "test-qwen4-moe",
                "stream": streaming,
                "reasoning_effort": "off",
                "tools": moe_chat_tools,
                "messages": [{"role": "user", "content": "Call fb."}]
            });
            let (status, bytes, constrained) = send_scripted_tokens(
                profile_with_gateway(
                    "test-qwen4-moe",
                    ModelEncoding::Qwen4Moe(Arc::new(qwen4_moe::fixtures::encoding())),
                ),
                "/v1/chat/completions",
                chat_body,
                tokens.clone(),
                InferenceFinishReason::Stop,
            )
            .await;
            assert!(constrained, "strict-fallback still carries structural tag constraint");
            if valid {
                assert_eq!(status, StatusCode::OK);
                if streaming {
                    let events = sse_events(&bytes);
                    let deltas = chat_tool_deltas(&events);
                    assert_eq!(deltas.len(), 1);
                    assert_eq!(
                        serde_json::from_str::<Value>(deltas[0]["function"]["arguments"].as_str().unwrap()).unwrap(),
                        json!({"x": "ok"})
                    );
                    assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
                } else {
                    let payload: Value = serde_json::from_slice(&bytes).unwrap();
                    assert_eq!(payload["choices"][0]["finish_reason"], "tool_calls");
                    assert_eq!(
                        serde_json::from_str::<Value>(
                            payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
                                .as_str()
                                .unwrap()
                        )
                        .unwrap(),
                        json!({"x": "ok"})
                    );
                }
            } else if streaming {
                assert_eq!(status, StatusCode::OK);
                let events = sse_events(&bytes);
                assert!(chat_tool_deltas(&events).is_empty(), "strict-fallback leaked deltas: {events:?}");
                crate::openai::tests::terminal_sse_error(&bytes);
            } else {
                assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
            }

            let resp_body = json!({
                "model": "test-qwen4-moe",
                "stream": streaming,
                "store": false,
                "reasoning": {"effort": "none"},
                "input": "Call fb.",
                "tools": moe_resp_tools
            });
            let (status, bytes, constrained) = send_scripted_tokens(
                profile_with_gateway(
                    "test-qwen4-moe",
                    ModelEncoding::Qwen4Moe(Arc::new(qwen4_moe::fixtures::encoding())),
                ),
                "/v1/responses",
                resp_body,
                tokens.clone(),
                InferenceFinishReason::Stop,
            )
            .await;
            assert!(constrained);
            if valid {
                assert_eq!(status, StatusCode::OK);
                if streaming {
                    let events = sse_events(&bytes);
                    let arg_deltas: Vec<&Value> = events
                        .iter()
                        .filter(|e| e["type"] == "response.function_call_arguments.delta")
                        .collect();
                    assert_eq!(arg_deltas.len(), 1);
                    assert_eq!(
                        serde_json::from_str::<Value>(arg_deltas[0]["delta"].as_str().unwrap()).unwrap(),
                        json!({"x": "ok"})
                    );
                    assert_eq!(events.last().unwrap()["type"], "response.completed");
                } else {
                    let payload: Value = serde_json::from_slice(&bytes).unwrap();
                    assert_eq!(payload["status"], "completed");
                }
            } else if streaming {
                assert_eq!(status, StatusCode::OK);
                let events = sse_events(&bytes);
                assert!(!responses_has_tool_leak(&events), "strict-fallback leaked responses tool: {events:?}");
                assert!(events.iter().any(|e| e["type"] == "response.failed"));
            } else {
                assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
            }
        }
    }

    // 2. Hy4Flash strict-fallback (regex-only grammar): valid call succeeds atomically,
    //    invalid strict call (missing required `city`) rejects with zero leaked deltas.
    let hy4_chat_tools = json!([{
        "type": "function",
        "function": {"name": "lookup", "strict": true, "parameters": lookup_schema()}
    }]);
    let hy4_resp_tools = json!([{
        "type": "function",
        "name": "lookup",
        "strict": true,
        "parameters": lookup_schema()
    }]);
    let hy4_valid = "Plan.</think:opensource><tool_calls:opensource><tool_call:opensource>lookup<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Taipei</arg_value:opensource></tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜>";
    let hy4_invalid = "Plan.</think:opensource><tool_calls:opensource><tool_call:opensource>lookup<arg_key:opensource>wrong</arg_key:opensource><arg_value:opensource>Taipei</arg_value:opensource></tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜>";
    for (reply, valid) in [(hy4_valid, true), (hy4_invalid, false)] {
        let chat_body = json!({
            "model": "test-hy4",
            "stream": true,
            "tools": hy4_chat_tools,
            "messages": [{"role": "user", "content": "Weather?"}]
        });
        let (status, bytes, constrained) = send_scripted_text(
            profile_with_gateway("test-hy4", ModelEncoding::Hy4Flash(Arc::new(hy4_flash::fixtures::encoding()))),
            "/v1/chat/completions",
            chat_body,
            reply,
            InferenceFinishReason::Stop,
            true,
        )
        .await;
        assert!(constrained);
        assert_eq!(status, StatusCode::OK);
        let events = sse_events(&bytes);
        if valid {
            assert_eq!(chat_tool_deltas(&events).len(), 1);
            assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
        } else {
            assert!(chat_tool_deltas(&events).is_empty());
            crate::openai::tests::terminal_sse_error(&bytes);
        }

        let resp_body = json!({
            "model": "test-hy4",
            "stream": true,
            "store": false,
            "input": "Weather?",
            "tools": hy4_resp_tools
        });
        let (status, bytes, constrained) = send_scripted_text(
            profile_with_gateway("test-hy4", ModelEncoding::Hy4Flash(Arc::new(hy4_flash::fixtures::encoding()))),
            "/v1/responses",
            resp_body,
            reply,
            InferenceFinishReason::Stop,
            true,
        )
        .await;
        assert!(constrained);
        assert_eq!(status, StatusCode::OK);
        let events = sse_events(&bytes);
        if valid {
            assert_eq!(events.last().unwrap()["type"], "response.completed");
        } else {
            assert!(!responses_has_tool_leak(&events));
            assert!(events.iter().any(|e| e["type"] == "response.failed"));
        }
    }
}

#[tokio::test]
async fn length_truncation_preserves_buffered_and_atomic_stream_semantics_across_families() {
    let chat_tools = json!([{
        "type": "function",
        "function": {"name": "lookup", "parameters": lookup_schema()}
    }]);
    let responses_tools = json!([{
        "type": "function",
        "name": "lookup",
        "parameters": lookup_schema()
    }]);

    // 1. All 8 audited families: unconstrained mid-call truncation at `length` in both
    //    buffered and streaming Chat Completions + Responses API.
    for family in eight_audited_families() {
        let model_id = format!("test-{}", family.name);
        for streaming in [false, true] {
            let mut chat_body = json!({
                "model": model_id,
                "stream": streaming,
                "tools": chat_tools,
                "messages": [{"role": "user", "content": "Weather in Taipei?"}]
            });
            if family.thinking_off {
                chat_body["thinking"] = json!({"type": "disabled"});
            }
            let (status, bytes, _) = send_scripted_text(
                profile_with_gateway(&model_id, (family.encoding)()),
                "/v1/chat/completions",
                chat_body,
                family.truncated_call,
                InferenceFinishReason::Length,
                true,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "chat length {}/stream={streaming}", family.name);
            if streaming {
                let text = std::str::from_utf8(&bytes).unwrap();
                assert!(!text.contains("\"error\""), "chat length {} emitted error: {text}", family.name);
                let events = sse_events(&bytes);
                assert!(
                    chat_tool_deltas(&events).is_empty(),
                    "chat length {} leaked partial tool_calls deltas: {events:?}",
                    family.name
                );
                assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "length", "{}", family.name);
            } else {
                let value: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(value["choices"][0]["finish_reason"], "length", "{}", family.name);
                assert!(
                    value["choices"][0]["message"]["tool_calls"].is_null(),
                    "buffered length {} should not emit partial tool_calls: {value}",
                    family.name
                );
            }

            let mut resp_body = json!({
                "model": model_id,
                "stream": streaming,
                "store": false,
                "input": "Weather in Taipei?",
                "tools": responses_tools
            });
            if family.thinking_off {
                resp_body["reasoning"] = json!({"effort": "none"});
            }
            let (status, bytes, _) = send_scripted_text(
                profile_with_gateway(&model_id, (family.encoding)()),
                "/v1/responses",
                resp_body,
                family.truncated_call,
                InferenceFinishReason::Length,
                true,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "responses length {}/stream={streaming}", family.name);
            if streaming {
                let events = sse_events(&bytes);
                assert!(
                    !responses_has_tool_leak(&events),
                    "responses length {} leaked partial function_call: {events:?}",
                    family.name
                );
                let last = events.last().unwrap();
                assert_eq!(last["type"], "response.incomplete", "{}", family.name);
                assert_eq!(last["response"]["incomplete_details"]["reason"], "max_output_tokens", "{}", family.name);
            } else {
                let value: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(value["status"], "incomplete", "{}", family.name);
                assert_eq!(value["incomplete_details"]["reason"], "max_output_tokens", "{}", family.name);
                assert!(
                    !value["output"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|item| item["type"] == "function_call"),
                    "responses buffered length {} leaked partial function_call: {value}",
                    family.name
                );
            }
        }

        // 2. Parallel calls where Call 0 completed and Call 1 truncated at `length`:
        //    Call 0 is preserved atomically, Call 1 is dropped cleanly, finish_reason == "length".
        if let Some(parallel_text) = family.parallel_truncated {
            let mut chat_body = json!({
                "model": model_id,
                "stream": true,
                "tools": chat_tools,
                "messages": [{"role": "user", "content": "Weather in Taipei and Oslo?"}]
            });
            if family.thinking_off {
                chat_body["thinking"] = json!({"type": "disabled"});
            }
            let (status, bytes, _) = send_scripted_text(
                profile_with_gateway(&model_id, (family.encoding)()),
                "/v1/chat/completions",
                chat_body,
                parallel_text,
                InferenceFinishReason::Length,
                true,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "parallel length {}", family.name);
            let events = sse_events(&bytes);
            let deltas = chat_tool_deltas(&events);
            assert_eq!(
                deltas.len(),
                1,
                "{}: parallel length must emit only completed Call 0 atomically, got {:?}",
                family.name,
                deltas
            );
            assert_eq!(deltas[0]["index"], 0, "{}", family.name);
            assert_eq!(
                serde_json::from_str::<Value>(deltas[0]["function"]["arguments"].as_str().unwrap()).unwrap(),
                json!({"city": "Taipei"}),
                "{}",
                family.name
            );
            assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "length", "{}", family.name);
        }
    }

    // 3. Strict-fallback (`Qwen4Moe` `oneOf` + `Hy4Flash` strict) truncated mid-call at `length`.
    let moe_truncated = qwen4_moe_call_tokens("fb", "x", "partial", false);
    for streaming in [false, true] {
        let body = json!({
            "model": "test-qwen4-moe",
            "stream": streaming,
            "reasoning_effort": "off",
            "tools": [{"type": "function", "function": {"name": "fb", "strict": true, "parameters": oneof_schema()}}],
            "messages": [{"role": "user", "content": "Call fb."}]
        });
        let (status, bytes, _) = send_scripted_tokens(
            profile_with_gateway(
                "test-qwen4-moe",
                ModelEncoding::Qwen4Moe(Arc::new(qwen4_moe::fixtures::encoding())),
            ),
            "/v1/chat/completions",
            body,
            moe_truncated.clone(),
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        if streaming {
            let events = sse_events(&bytes);
            assert!(chat_tool_deltas(&events).is_empty());
            assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "length");
        } else {
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["choices"][0]["finish_reason"], "length");
            assert!(value["choices"][0]["message"]["tool_calls"].is_null());
        }
    }

    let hy4_truncated = "Plan.</think:opensource><tool_calls:opensource><tool_call:opensource>lookup<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tai";
    for streaming in [false, true] {
        let body = json!({
            "model": "test-hy4",
            "stream": streaming,
            "tools": [{"type": "function", "function": {"name": "lookup", "strict": true, "parameters": lookup_schema()}}],
            "messages": [{"role": "user", "content": "Weather?"}]
        });
        let (status, bytes, _) = send_scripted_text(
            profile_with_gateway("test-hy4", ModelEncoding::Hy4Flash(Arc::new(hy4_flash::fixtures::encoding()))),
            "/v1/chat/completions",
            body,
            hy4_truncated,
            InferenceFinishReason::Length,
            true,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        if streaming {
            let events = sse_events(&bytes);
            assert!(chat_tool_deltas(&events).is_empty());
            assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "length");
        } else {
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["choices"][0]["finish_reason"], "length");
            assert!(value["choices"][0]["message"]["tool_calls"].is_null());
        }
    }
}
