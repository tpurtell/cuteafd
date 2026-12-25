//! Installed-checkpoint parity through the same request builder, output
//! processor and validator as chat completions.
use super::MistralEncoding;
use crate::gateway::turn::{Item, Part, Role, TurnRequest};
use crate::openai::{
    self, build, Built, InferenceChunk, InferenceFinishReason, ModelEncoding, ModelProfile, NativeLimits, PromptUsage,
};
use cuteafd_loader_io::{cached_tokenizer, LoadedTokenizer};
use deepseek_recipe::{
    openai::ChatCompletionRequest, request::ProtocolRequest, response::ProtocolResponse,
    util::append_delta::AppendDelta,
};
use futures::StreamExt;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{path::PathBuf, sync::Arc};

async fn complete(mut built: Built, output: &str) -> anyhow::Result<Value> {
    let mut input = vec![InferenceChunk::Ready {
        system_fingerprint: None,
        prompt_usage: PromptUsage::default(),
    }];
    input.extend(output.chars().map(|ch| InferenceChunk::Text {
        content: ch.to_string(),
        content_tokens: 1,
    }));
    input.push(InferenceChunk::Finish {
        finish_reason: InferenceFinishReason::Stop,
    });
    let mut chunks = built.processor.process(futures::stream::iter(input));
    type ChatResponse = <ChatCompletionRequest as ProtocolRequest>::Response;
    let mut response = ChatResponse::new(built.id, built.model, 0, 0, 0);
    while let Some(chunk) = chunks.next().await {
        for checked in built.validator.step(chunk.unwrap())? {
            response.append(checked);
        }
    }
    Ok(serde_json::to_value(response)?)
}

async fn check_parser(case: &Value, tokenizer: &LoadedTokenizer, built: Built) {
    let tokens: Vec<u32> = serde_json::from_value(case["assistant_tokens"].clone()).unwrap();
    assert_eq!(tokens.last(), Some(&2));
    assert!(!tokens.contains(&33));
    let output = tokenizer.decode_ids(&tokens[..tokens.len() - 1], false).unwrap().text;
    let response = complete(built, &output).await.unwrap();
    assert_eq!(response["choices"][0]["finish_reason"], "tool_calls", "{response}");
    let calls = response["choices"][0]["message"]["tool_calls"].as_array().unwrap();
    let expected = case["request"]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find_map(|m| m["tool_calls"].as_array())
        .unwrap();
    assert_eq!(calls.len(), expected.len());
    let args = |call: &Value| serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap();
    for (actual, expected) in calls.iter().zip(expected) {
        assert_eq!(actual["function"]["name"], expected["function"]["name"]);
        assert_eq!(
            args(actual),
            if expected["function"]["arguments"] == "" {
                json!({})
            } else {
                args(expected)
            }
        );
    }
}

#[tokio::test]
async fn vendor_tekken_v15() {
    // Regenerate with scripts/qualify/nemochonk/tekken-goldens.py.
    let g: Value = serde_json::from_str(include_str!("fixtures/tekken_v15.json")).unwrap();
    let hub =
        PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").expect("installed HF home")).join("hub");
    let snapshots = g["snapshots"].as_array().unwrap();
    assert_eq!(snapshots.len(), 2);
    for relative in snapshots {
        let path = &hub.join(relative.as_str().unwrap());
        for absent in ["chat_template.jinja", "tokenizer.json", "tokenizer_config.json"] {
            assert!(!path.join(absent).exists());
        }
        assert!(MistralEncoding::recognizes(path).unwrap());
        let encoding = MistralEncoding::from_snapshot(path).unwrap();
        assert!(encoding.tekken_settings().is_some());
        let profile = ModelProfile::new(
            openai::snapshot_model_id(path).unwrap(),
            ModelEncoding::Mistral(Arc::new(encoding)),
        )
        .with_tokenizer(path)
        .unwrap();
        assert!(!profile.encoding.supports_thinking_off());
        let tokenizer = cached_tokenizer(path).unwrap();
        let mut names: Vec<_> = (0..1000).map(|id| format!("<SPECIAL_{id}>")).collect();
        for (name, id) in g["controls"].as_object().unwrap() {
            names[id.as_u64().unwrap() as usize] = name.clone();
        }
        let names: Vec<_> = names.iter().map(String::as_str).collect();
        assert_eq!(tokenizer.added_token_ids(&names), (0..1000).collect::<Vec<_>>());
        for case in g["plain"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let tokens = tokenizer.encode_ordinary(text).unwrap();
            assert_eq!(json!(tokens), case["tokens"], "{text}");
            assert_eq!(tokenizer.decode_ids(&tokens, false).unwrap().text, text);
        }
        // Hash the length-prefixed ID sequences to keep the 4096 vendor
        // expectations compact and preserve boundaries between examples.
        let seeds: Vec<String> = serde_json::from_value(g["mixed"]["seeds"].clone()).unwrap();
        let mut digest = Sha256::new();
        for a in &seeds {
            for b in &seeds {
                for c in &seeds {
                    let tokens = tokenizer.encode_ordinary(&format!("{a}{b}{c}")).unwrap();
                    digest.update((tokens.len() as u32).to_le_bytes());
                    for token in tokens {
                        digest.update(token.to_le_bytes());
                    }
                }
            }
        }
        assert_eq!(format!("{:x}", digest.finalize()), g["mixed"]["sha256"]);
        let grammar: Value = serde_json::from_str(&tokenizer.grammar_tokenizer_json().unwrap()).unwrap();
        let vocab = grammar["model"]["vocab"].as_object().unwrap();
        assert_eq!(vocab.len(), 262144);
        for (id, name) in names.iter().enumerate() {
            assert_eq!(vocab[*name], id);
        }
        let request = |body| build(&profile, NativeLimits::default(), &Default::default(), body);
        for switch in [
            json!({"thinking":{"type":"disabled"}}),
            json!({"enable_thinking":false}),
            json!({"chat_template_kwargs":{"thinking":false}}),
        ] {
            let mut body = g["cases"]["default"]["request"].clone();
            body["model"] = json!(profile.id);
            body.as_object_mut()
                .unwrap()
                .extend(switch.as_object().unwrap().clone());
            assert!(request(body)
                .err()
                .unwrap()
                .message
                .contains("does not support disabling thinking"));
        }
        for (value, mapped) in [
            ("low", "low"),
            ("high", "high"),
            ("max", "max"),
            ("medium", "high"),
            ("minimal", "low"),
            ("xhigh", "max"),
            ("none", "none"),
        ] {
            let mut turn = TurnRequest {
                items: vec![Item::Message {
                    role: Role::User,
                    content: vec![Part::text("Hello")],
                }],
                ..Default::default()
            };
            turn.reasoning.effort = Some(value.into());
            for enabled in [None, Some(true)] {
                turn.reasoning.enabled = enabled;
                let body = openai::engine::chat_body(&turn, &profile).unwrap();
                assert_eq!(body["reasoning_effort"], mapped);
                assert_eq!(request(body).is_ok(), mapped != "none");
            }
        }
        let mut counts = [0; 4];
        for (name, case) in g["cases"].as_object().unwrap() {
            let mut body = case["request"].clone();
            body["model"] = json!(profile.id);
            let result = request(body.clone());
            if case.get("error").is_some() {
                assert_eq!(
                    result.err().map(|e| e.status.as_u16()),
                    Some(400),
                    "expected rejection for {name}"
                );
                counts[1] += 1;
                continue;
            }
            let built = result.unwrap_or_else(|e| panic!("{name}: {e:?}"));
            assert_eq!(built.prompt(), case["rendered"], "{name}");
            let tokens = tokenizer.encode_prompt(built.prompt(), built.literal_spans()).unwrap();
            assert_eq!(json!(tokens), case["tokens"], "{name}");
            if !case["grammar"].is_null() {
                let constraint: Value = serde_json::from_str(&built.constraint.as_ref().unwrap().0).unwrap();
                let grammar = &constraint["format"]["elements"][1]["json_schema"];
                assert_eq!(grammar, &case["grammar"], "{name}");
                let validator = crate::openai::constraints::compile_schema(grammar).unwrap();
                for sample in case["validation"].as_array().unwrap() {
                    assert_eq!(validator.is_valid(&sample["value"]), sample["valid"], "{name}");
                    let checked = complete(request(body.clone()).unwrap(), &sample["value"].to_string()).await;
                    assert_eq!(checked.is_ok(), sample["valid"], "{name}: {checked:?}");
                    counts[2] += 1;
                }
            }
            if case.get("assistant_tokens").is_some() {
                check_parser(case, &tokenizer, built).await;
                body["stream"] = json!(true);
                check_parser(case, &tokenizer, request(body).unwrap()).await;
                counts[3] += 1;
            }
            counts[0] += 1;
        }
        assert_eq!(counts, [39, 15, 18, 5]);
        println!(
            "{} 1000 controls, 4119 BPE, {} chat prompts, {} rejections, {} grammar and {} parser passes",
            path.display(),
            counts[0],
            counts[1],
            counts[2],
            counts[3]
        );
    }
}
