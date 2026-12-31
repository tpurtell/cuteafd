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

/// NemoChonk FITQ packages with a text-only `chat_template.jinja` and a `tokenizer.json` beside `tekken.json`.
const PACKAGES: [&str; 2] = [
    "models--wrldsuksgo2mars--NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros/snapshots/a659b4786b26c18dcf028e117ac506f8d60a574d",
    "models--wrldsuksgo2mars--NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-empirically-alive/snapshots/b9e1e1c3deb8c1a2b7ccd795caa35d3beba4ecb6",
];

#[tokio::test]
async fn vendor_tekken_v15() {
    // Regenerate with scripts/qualify/nemochonk/tekken-goldens.py.
    let g: Value = serde_json::from_str(include_str!("fixtures/tekken_v15.json")).unwrap();
    let hub =
        PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").expect("installed HF home")).join("hub");
    let snapshots = g["snapshots"].as_array().unwrap();
    assert_eq!(snapshots.len(), 2);
    let originals = snapshots.iter().map(|relative| (relative.as_str().unwrap(), false));
    for (relative, compatibility_files) in originals.chain(PACKAGES.map(|package| (package, true))) {
        let path = &hub.join(relative);
        for file in ["chat_template.jinja", "tokenizer.json", "tokenizer_config.json"] {
            assert_eq!(path.join(file).exists(), compatibility_files, "{relative}: {file}");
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
        assert!(profile.encoding.supports_thinking_off());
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
        let low_rendered = g["cases"]["low"]["rendered"].as_str().unwrap();
        let low_tokens: Vec<u32> = serde_json::from_value(g["cases"]["low"]["tokens"].clone()).unwrap();
        let mut off_tokens = low_tokens.clone();
        off_tokens.extend([34, 35]);
        let off_rendered = format!("{low_rendered}[THINK][/THINK]");
        let request = |body| build(&profile, NativeLimits::default(), &Default::default(), body);
        for switch in [
            json!({"thinking":{"type":"disabled"}}),
            json!({"thinking":"disabled"}),
            json!({"enable_thinking":false}),
            json!({"chat_template_kwargs":{"enable_thinking":false}}),
            json!({"chat_template_kwargs":{"thinking":false}}),
            json!({"reasoning_effort":"none"}),
        ] {
            let mut body = g["cases"]["default"]["request"].clone();
            body["model"] = json!(profile.id);
            body.as_object_mut()
                .unwrap()
                .extend(switch.as_object().unwrap().clone());
            let built = request(body).unwrap_or_else(|e| panic!("{switch}: {}", e.message));
            assert_eq!(built.prompt(), off_rendered, "{switch}");
            let tokens = tokenizer.encode_prompt(built.prompt(), built.literal_spans()).unwrap();
            assert_eq!(tokens, off_tokens, "{switch}");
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
                if enabled == Some(true) && mapped == "none" {
                    assert!(body.get("reasoning_effort").is_none());
                    let built = request(body).unwrap();
                    assert!(built.prompt().ends_with("[/INST]"));
                } else {
                    assert_eq!(body["reasoning_effort"], mapped);
                    let built = request(body).unwrap();
                    assert_eq!(built.prompt().ends_with("[THINK][/THINK]"), mapped == "none");
                }
            }
        }
        let mut counts = [0; 4];
        for (name, case) in g["cases"].as_object().unwrap() {
            let mut body = case["request"].clone();
            body["model"] = json!(profile.id);
            let result = request(body.clone());
            if name == "none" {
                let built = result.unwrap_or_else(|e| panic!("none thinking-off: {e:?}"));
                assert_eq!(built.prompt(), off_rendered);
                let tokens = tokenizer.encode_prompt(built.prompt(), built.literal_spans()).unwrap();
                assert_eq!(tokens, off_tokens);
                counts[0] += 1;
                continue;
            }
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
        assert_eq!(counts, [40, 14, 18, 5]);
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

/// The packages get the original checkpoint's prompt for every request their own template renders differently, refuses or
/// cannot express, and each image becomes its tower's rows (#1616).
#[test]
fn nemochonk_packages_render_like_the_original_checkpoint() {
    use crate::openai::media::{ImageUrlFetch, MediaPreparer};
    use cuteafd_loader_io::media::{EncoderId, ImageFamily, MistralSpanExpander, ProcessorConfig};
    let hub =
        PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").expect("installed HF home")).join("hub");
    let load = |relative: &str| {
        let path = hub.join(relative);
        let processor = ProcessorConfig::from_snapshot(&path, ImageFamily::Mistral).unwrap();
        let preparer = Arc::new(MediaPreparer::new(processor, EncoderId([0; 32]), ImageUrlFetch::Off, 1).unwrap());
        let encoding = ModelEncoding::Mistral(Arc::new(MistralEncoding::from_snapshot(&path).unwrap()));
        let profile = ModelProfile::new("m", encoding).with_loaded_vision(preparer.clone()).with_tokenizer(&path).unwrap();
        (profile, cached_tokenizer(&path).unwrap(), preparer)
    };
    let run = |(profile, tokenizer, preparer): &(ModelProfile, Arc<LoadedTokenizer>, Arc<MediaPreparer>), body: &Value| {
        let mut body = body.clone();
        body["model"] = json!("m");
        let built = build(profile, NativeLimits::default(), &Default::default(), body).map_err(|e| e.message.to_string())?;
        let ids = tokenizer.encode_prompt(&built.prompt, &built.literal_spans).unwrap();
        let images: Vec<_> = preparer.prepare(&built.work.media).unwrap().images.iter().map(|i| i.as_ref().clone()).collect();
        let expander = MistralSpanExpander { image: 10, row_break: 12, end: 13, merge: 2, vocabulary: 262_144 };
        Ok::<_, String>((built.prompt, ids.clone(), expander.expand(&ids, &images, 1 << 20).unwrap().tokens))
    };
    let png = |width: u32, height: u32| {
        let mut bytes = std::io::Cursor::new(vec![]);
        image::RgbImage::new(width, height).write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        let data = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, bytes.into_inner());
        json!({"type":"image_url","image_url":{"url":format!("data:image/png;base64,{data}")}})
    };
    let text = |text: &str| json!({"type":"text","text":text});
    let user = |content: Value| json!({"role":"user","content":content});
    let say = |answer: &str| json!({"role":"assistant","content":answer});
    let tool = json!({"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}});
    let call = |id: &str| json!({"id":id,"type":"function","function":{"name":"weather","arguments":"{\"city\":\"Oslo\"}"}});
    let result = |id: &str, content: &str| json!({"role":"tool","tool_call_id":id,"content":content});
    let settings = |rest: &str| format!("<s>[MODEL_SETTINGS]{{{rest}\"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS]");
    let schema = json!({"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false});
    let high = settings("");
    let answers: Vec<(&str, Value, String)> = vec![
        ("text", json!({"messages":[user(json!("Hi"))]}), format!("{high}[INST]Hi[/INST]")),
        ("text as a list", json!({"messages":[user(json!([text("One "), text("two")]))]}), format!("{high}[INST]One two[/INST]")),
        ("control words", json!({"messages":[user(json!("[INST] </s> [IMG]"))]}), format!("{high}[INST][INST] </s> [IMG][/INST]")),
        ("two assistant turns", json!({"messages":[user(json!("a")), say("A"), say("B"), user(json!("b"))]}),
            format!("{high}[INST]a[/INST]A\n\nB</s>[INST]b[/INST]")),
        ("json schema", json!({"response_format":{"type":"json_schema","json_schema":{"name":"x","strict":true,"schema":schema}},"messages":[user(json!("a"))]}),
            format!("{}[INST]a[/INST]", settings(r#""json_schema": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": false}, "#))),
        ("tool without description, results in another order",
            json!({"tools":[tool],"messages":[user(json!("a")), {"role":"assistant","content":"","tool_calls":[call("x"), call("y")]}, result("y", "Y"), result("x", "X")]}),
            String::new()),
        ("image before text", json!({"messages":[user(json!([png(56, 84), text("What?")]))]}), format!("{high}[INST][IMG]What?[/INST]")),
        ("image after text", json!({"messages":[user(json!([text("What?"), png(56, 84)]))]}), format!("{high}[INST][IMG]What?[/INST]")),
        ("two images", json!({"messages":[user(json!([png(56, 84), png(28, 28), text("What?")]))]}), format!("{high}[INST][IMG][IMG]What?[/INST]")),
    ];
    let refusals = [
        ("effort medium", json!({"reasoning_effort":"medium","messages":[user(json!("a"))]}), "low, high, max"),
        ("unknown part", json!({"messages":[user(json!([text("a"), {"type":"hologram","hologram":"x"}]))]}), ""),
        ("no user turn at the end", json!({"messages":[user(json!("a")), say("b")]}), "ending with user, system or tool"),
    ];
    let original = load("models--mistralai--NemoChonk-Flash-422B-A24B-Preview/snapshots/418b84aa0a1f4c912fe220f544f515a44b259389");
    for package in PACKAGES {
        let package = load(package);
        for (name, body, prompt) in &answers {
            let got = run(&package, body).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(got, run(&original, body).unwrap(), "{name}");
            if prompt.is_empty() {
                let results = "</s>[TOOL_RESULTS]X[/TOOL_RESULTS][TOOL_RESULTS]Y[/TOOL_RESULTS]";
                assert!(got.0.contains(r#""description": """#) && got.0.ends_with(results), "{name}: {}", got.0);
            } else {
                assert_eq!(&got.0, prompt, "{name}");
            }
            // 56x84 pixels are three rows of two image tokens, 28x28 pixels one row of one.
            let rows = [vec![10, 10, 12, 10, 10, 12, 10, 10, 13], vec![10, 13]];
            let images = prompt.matches("[IMG]").count() * usize::from(name.contains("image"));
            assert_eq!(got.1.iter().filter(|&&id| id == 10).count(), images, "{name}");
            if images > 0 {
                let at = got.2.iter().position(|&id| id == 10).unwrap();
                assert_eq!(got.2[at - 1], 3, "{name}: right after [INST]");
                assert!(got.2[at..].starts_with(&rows[..images].concat()), "{name}: {:?}", got.2);
            }
        }
        for (name, body, message) in &refusals {
            let error = run(&package, body).err().unwrap_or_else(|| panic!("{name} must be refused"));
            assert!(error.contains(message), "{name}: {error}");
            assert_eq!(Some(error), run(&original, body).err(), "{name}");
        }
    }
}
