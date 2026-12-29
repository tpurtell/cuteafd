//! Replay a retained tool history through the grammar, both HTTP presentation
//! modes, and the next prompt with the checkpoint's literal-token policy.
use super::*;
use anyhow::Context;
use axum::{body::Body, http::Request};
use cuteafd_api::openai::{
    self,
    chat::{glm5, hy4_flash, ling3},
    ModelEncoding, ModelProfile, NativeLimits,
};
use serde_json::{json, Value};
use tower::ServiceExt;

fn collect(bytes: &[u8], stream: bool) -> Result<Value> {
    if !stream {
        return Ok(serde_json::from_slice::<Value>(bytes)?["choices"][0]["message"].take());
    }
    let s = std::str::from_utf8(bytes)?;
    ensure!(s.trim_end().ends_with("data: [DONE]"), "{s}");
    let (mut text, mut reason, mut name, mut id, mut args) = (
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
    );
    for line in s
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|l| *l != "[DONE]")
    {
        let frame: Value = serde_json::from_str(line)?;
        let delta = &frame["choices"][0]["delta"];
        text.push_str(delta["content"].as_str().unwrap_or_default());
        reason.push_str(delta["reasoning_content"].as_str().unwrap_or_default());
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            assert_eq!(call["index"], 0);
            id.push_str(call["id"].as_str().unwrap_or_default());
            name.push_str(call["function"]["name"].as_str().unwrap_or_default());
            args.push_str(call["function"]["arguments"].as_str().unwrap_or_default());
        }
    }
    let mut message = json!({"role":"assistant","content":text,"reasoning_content":reason});
    if !id.is_empty() || !name.is_empty() || !args.is_empty() {
        message["tool_calls"] =
            json!([{"id":id,"type":"function","function":{"name":name,"arguments":args}}]);
    }
    Ok(message)
}

#[tokio::test]
async fn native_fragmented_json_history() -> Result<()> {
    let (Some(path), Some(home)) = (
        std::env::var_os("CUTEAFD_NATIVE_LIB"),
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME"),
    ) else {
        return Ok(());
    };
    // SAFETY: the CPU library outlives the matchers and compilers below.
    let library = unsafe { NativeLibrary::load(path)? };
    let mut snapshots_tested = 0;
    let traces: Vec<Value> = serde_json::from_str(include_str!(
        "../../../../cuteafd-api/src/openai/chat/glm5/fixtures/glm53_template_goldens.json"
    ))?;
    let trace = &traces
        .iter()
        .find(|v| v["name"] == "tool_round_trip")
        .unwrap()["context"];
    let history = &trace["messages"];
    // The retained template example has optional fields that strict
    // request validation does not accept. Keep its required city schema.
    let mut weather = trace["tools"][0].clone();
    let schema = &mut weather["function"]["parameters"];
    schema["properties"]
        .as_object_mut()
        .unwrap()
        .retain(|k, _| k == "city");
    schema["additionalProperties"] = json!(false);
    enum Family {
        Hy4,
        Glm,
        Ling,
    }
    for (name, rev, family) in [
        (
            "wrldsuksgo2mars--Hy4-EXL3-K4-MC",
            "67346c4bdee2d8694606b4b4db9a96442e8667b7",
            Family::Hy4,
        ),
        (
            "wrldsuksgo2mars--Hy4.1-flash-FITQ2-4bpw",
            "7d8bc1ba62b9ca38286f9c8467dc73ff64d5e779",
            Family::Hy4,
        ),
        (
            "zai-org--GLM-5.3-Flash",
            "eb9eb208eb0d988989d07a6a12d0fdeb5f52574a",
            Family::Glm,
        ),
        (
            "inclusionAI--Ling-3.2-flash",
            "e3042e5f03c61d012b1574a0956bb03b16f464fc",
            Family::Ling,
        ),
    ] {
        let root = PathBuf::from(&home).join(format!("hub/models--{name}/snapshots/{rev}"));
        if !root.exists() {
            continue;
        }
        let (encoding, close, open, call, vocab) = match family {
            Family::Hy4 => (
                ModelEncoding::Hy4Flash(Arc::new(hy4_flash::Hy4Encoding::from_snapshot(&root)?)),
                hy4_flash::THINK_CLOSE,
                hy4_flash::THINK_OPEN,
                concat!(
                    "<tool_calls:opensource><tool_call:opensource>get_weather",
                    "<arg_key:opensource>city</arg_key:opensource>",
                    "<arg_value:opensource>Taipei</arg_value:opensource>",
                    "</tool_call:opensource></tool_calls:opensource>"
                ),
                120832,
            ),
            Family::Glm | Family::Ling => {
                let (encoding, vocab) = if matches!(family, Family::Ling) {
                    (
                        ModelEncoding::Ling3(Arc::new(ling3::LingEncoding::from_snapshot(&root)?)),
                        157184,
                    )
                } else {
                    (
                        ModelEncoding::Glm(Arc::new(glm5::GlmEncoding::from_snapshot(&root)?)),
                        154880,
                    )
                };
                (
                    encoding,
                    "</think>",
                    "<think>",
                    if matches!(family, Family::Ling) {
                        "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Taipei</arg_value>\n</tool_call>"
                    } else {
                        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Taipei</arg_value></tool_call>"
                    },
                    vocab,
                )
            }
        };
        let tokenizer = cuteafd_loader_io::cached_tokenizer(&root)?;
        let eos = encoding.eos_token_ids();
        let mut compiler =
            Compiler::with_vocab(&library, root.join("tokenizer.json"), vocab, eos.clone());
        let profile = ModelProfile::new(name, encoding).with_tokenizer(&root)?;
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let app = openai::router_for_model(
            tx,
            NativeLimits::default(),
            Arc::new(std::sync::Mutex::new(Value::Null)),
            std::time::Duration::from_secs(25),
            openai::ConsoleHub::disabled(),
            profile,
        );
        let payload = &history[5]["tool_calls"][0]["function"]["arguments"];
        let quoted = json!({
            "text": payload["text"],
            "example": format!("{open}{close}{call}"),
            "json": payload.to_string()
        })
        .to_string();
        let mut baseline = vec![];
        for stream in [false, true] {
            let mut user = history[1].clone();
            user["content"] = json!(format!(
                "{} Reply in JSON or call get_weather.",
                user["content"].as_str().unwrap()
            ));
            let mut messages = vec![history[0].clone(), user];
            for (turn, answer) in [call, quoted.as_str(), quoted.as_str()]
                .into_iter()
                .enumerate()
            {
                let body = json!({
                    "model": name, "messages": messages, "tools": [weather], "tool_choice":"auto",
                    "thinking":{"type":"enabled"}, "stream": stream, "response_format":{"type":"json_object"}
                });
                let mut task = tokio::spawn(
                    app.clone().oneshot(
                        Request::post("/v1/chat/completions")
                            .header("content-type", "application/json")
                            .body(Body::from(body.to_string()))?,
                    ),
                );
                let req = tokio::select! {
                    request = tokio::time::timeout(std::time::Duration::from_secs(15),rx.recv()) => request?.context("missing request")?,
                    result = &mut task => {
                        let response=result??;
                        let status=response.status();
                        let bytes=axum::body::to_bytes(response.into_body(),1<<20).await?;
                        anyhow::bail!("{name} turn {turn} rejected {status}: {}",String::from_utf8_lossy(&bytes));
                    }
                };
                let prompt = tokenizer.encode_prompt(&req.prompt, &req.literal_spans)?;
                let prompt_tokens = prompt.len();
                if turn == 2 {
                    assert!(req.prompt.contains(&quoted), "{name}: lost JSON history");
                    assert!(
                        tokenizer.decode_ids(&prompt, false)?.text.contains(&quoted),
                        "{name}: altered JSON history"
                    );
                }
                if !stream {
                    baseline.push(prompt)
                } else {
                    assert_eq!(prompt, baseline[turn], "{name} turn {turn}");
                }
                let mut state =
                    compiler.matcher(req.constraint.as_ref().context("missing grammar")?)?;
                if turn == 0 && !stream {
                    match family {
                        Family::Hy4 => {
                            for marker in [hy4_flash::TOOL_RESPONSE_OPEN, hy4_flash::HY_END] {
                                super::reasoning::check_marker(&state, &tokenizer, marker, false)?;
                            }
                        }
                        Family::Glm | Family::Ling => {
                            let ling = matches!(family, Family::Ling);
                            let role = if ling { "</role>" } else { "<|user|>" };
                            super::reasoning::check_marker(&state, &tokenizer, role, false)?;
                            super::reasoning::check_marker(
                                &state,
                                &tokenizer,
                                "</tool_call>",
                                true,
                            )?;
                            // GLM can discuss an opener in reasoning. Ling can start
                            // a real call here, but cannot continue with arbitrary prose.
                            super::reasoning::check_marker(
                                &state,
                                &tokenizer,
                                "<tool_call>.",
                                !ling,
                            )?;
                        }
                    }
                }
                let reason = history[2]["reasoning_content"].as_str().unwrap();
                // Ling permits an implicit transition to a call from reasoning.
                // The two JSON turns still require the canonical close.
                let close = if turn == 0 && matches!(family, Family::Ling) {
                    ""
                } else {
                    close
                };
                let mut ids = tokenizer.encode_ids(&format!("{reason}{close}"))?;
                if turn == 0 {
                    ids.extend(tokenizer.encode_ids(answer)?);
                } else {
                    for ch in answer.chars() {
                        ids.extend(tokenizer.encode_ids(&ch.to_string())?);
                    }
                }
                for (i, &id) in ids.iter().chain(&eos[..1]).enumerate() {
                    if let Some(mask) = state.mask()? {
                        ensure!(
                            mask[id as usize / 32] & (1 << (id % 32)) != 0,
                            "{name} turn {turn}: masked token {id} at {i}"
                        );
                    }
                    state.accept(id)?;
                }
                assert!(state.terminated());
                let wire = tokenizer.decode_ids(&ids, false)?.text;
                assert_eq!(wire, format!("{reason}{close}{answer}"));
                req.events.send(Ok(openai::InferenceChunk::Ready {
                    system_fingerprint: None,
                    prompt_usage: openai::PromptUsage {
                        prompt_tokens,
                        prompt_cache_hit_tokens: 0,
                    },
                }))?;
                if stream {
                    // Split decoded markup as the transport can, including
                    // canonical single-token tags. Charge each token once.
                    let mut decoder = tokenizer.stream_decoder(false);
                    let mut pending = 0;
                    for &id in &ids {
                        pending += 1;
                        if let Some(piece) = decoder.step(id)? {
                            for ch in piece.chars() {
                                req.events.send(Ok(openai::InferenceChunk::Text {
                                    content: ch.to_string(),
                                    content_tokens: std::mem::take(&mut pending),
                                }))?;
                            }
                        }
                    }
                    assert!(decoder.finish()?.is_none() && pending == 0);
                } else {
                    req.events.send(Ok(openai::InferenceChunk::Text {
                        content: wire,
                        content_tokens: ids.len(),
                    }))?;
                }
                req.events.send(Ok(openai::InferenceChunk::Finish {
                    finish_reason: openai::InferenceFinishReason::Stop,
                }))?;
                let resp = task.await??;
                let status = resp.status();
                let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await?;
                ensure!(
                    status.is_success(),
                    "{name} turn {turn} {status} {}",
                    String::from_utf8_lossy(&bytes)
                );
                let msg = collect(&bytes, stream)?;
                assert_eq!(msg["reasoning_content"], reason, "{name} turn {turn}");
                if turn == 0 {
                    assert_eq!(msg["tool_calls"].as_array().unwrap().len(), 1);
                    let c = &msg["tool_calls"][0];
                    assert!(!c["id"].as_str().unwrap().is_empty());
                    assert_eq!(c["function"]["name"], "get_weather");
                    assert_eq!(c["function"]["arguments"], r#"{"city":"Taipei"}"#);
                    let mut tool = history[4].clone();
                    tool["tool_call_id"] = c["id"].clone();
                    messages.extend([msg, tool]);
                } else {
                    assert!(msg["tool_calls"].is_null());
                    assert_eq!(msg["content"], quoted, "{name} turn {turn}");
                    messages.extend([msg, history[8].clone()]);
                }
                eprintln!(
                    "fragmented {name} stream={stream} turn={turn} tokens={} ok",
                    ids.len()
                );
            }
        }
        snapshots_tested += 1;
    }
    ensure!(
        snapshots_tested > 0,
        "no supported tokenizer snapshots under {home:?}"
    );
    Ok(())
}
