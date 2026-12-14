//! CPU round trip from the serving profile through both HTTP adapters and the
//! scheduler's XGrammar masks. Only model sampling is replaced by replay.
use super::*;
use axum::{body::Body, http::Request};
use cuteafd_api::openai::{self, InferenceChunk, InferenceFinishReason, PromptUsage};
use serde_json::{Value, json};
use tower::ServiceExt;

#[tokio::test]
#[ignore = "requires CUTEAFD_LING_SNAPSHOT and CUTEAFD_NATIVE_LIB (CPU XGrammar)"]
async fn installed_ling_streams_constrained_calls_after_reasoning() -> Result<()> {
    let snapshot = PathBuf::from(std::env::var("CUTEAFD_LING_SNAPSHOT")?);
    let native = std::env::var("CUTEAFD_NATIVE_LIB")?;
    // SAFETY: the loaded library outlives the CPU compiler and all matchers.
    let library = unsafe { cuteafd_ffi::NativeLibrary::load(native)? };
    let cfg = Ling3Config::from_hf(&serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?)?;
    let api = ApiArgs { usage: Some("off".into()), ..Default::default() }.load()?;
    let model = "inclusionAI/Ling-3.2-flash";
    let (profile, eos) = model_profile(&snapshot, model.to_owned())?;
    assert_eq!(eos, [156892, 156895]);
    let tokenizer = cuteafd_loader::cached_tokenizer(&snapshot)?;
    let mut compiler = crate::shared::constraints::Compiler::with_vocab(
        &library, snapshot.join("tokenizer.json"), cfg.vocab, eos);
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let hub = openai::ConsoleHub::disabled();
    let timeout = std::time::Duration::from_secs(30);
    let router = openai::router_for_model(tx, Default::default(), Arc::new(Mutex::new(Value::Null)),
        timeout, hub.clone(), api.serve(profile, &snapshot)?);
    let app = api.app(router, hub);

    let schema = json!({"type":"object","properties":{"code":{"type":"string"},"count":{"type":"integer"}},
        "required":["code","count"],"additionalProperties":false});
    let function = json!({"name":"lookup","strict":true,"parameters":schema});
    let chat = json!({"model":model,"stream":true,"messages":[{"role":"user","content":"Lookup 007"}],
        "tools":[{"type":"function","function":function}],"tool_choice":"required"});
    let mut tool = function;
    tool["type"] = json!("function");
    let responses = json!({"model":model,"stream":true,"store":false,"input":"Lookup 007",
        "reasoning":{"effort":"high","summary":"auto"},"tools":[tool],"tool_choice":"required"});
    for (path, body, stop) in [("/v1/chat/completions", chat, 156895), ("/v1/responses", responses, 156892)] {
        let request = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string()))?;
        let response = tokio::spawn(app.clone().oneshot(request));
        let job = tokio::time::timeout(timeout, rx.recv()).await?.context("no native request")?;
        assert!(job.prompt.contains("<tools>") && job.prompt.ends_with("<role>ASSISTANT</role>\n<think>"));
        assert!(job.stop_token_ids.contains(&stop) && !job.stop_token_ids.contains(&156896));
        let prompt_tokens = job.encode_prompt(&tokenizer)?.len();
        let spec = job.constraint.as_ref().context("required call has no grammar")?;
        let mut grammar = compiler.matcher(spec)?;
        // A call can close reasoning implicitly. Keep the numeric-looking string
        // unquoted in Ling XML and verify its type after streaming.
        let wire = "Plan.<tool_call>lookup\n<arg_key>code</arg_key>\n<arg_value>007</arg_value>\n\
            <arg_key>count</arg_key>\n<arg_value>2</arg_value>\n</tool_call>";
        let mut invalid = compiler.matcher(spec)?;
        assert!(tokenizer.encode_ids(&wire.replace("lookup", "unknown"))?.into_iter()
            .any(|token| invalid.accept(token).is_err()));
        job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
            prompt_usage: PromptUsage { prompt_tokens, prompt_cache_hit_tokens: 0 } }))?;
        let mut decoder = tokenizer.stream_decoder(false);
        for token in tokenizer.encode_ids(wire)?.into_iter().chain([stop]) {
            if let Some(mask) = grammar.mask()? {
                assert_ne!(mask[token as usize / 32] & (1 << (token % 32)), 0, "{path} masked {token}");
            }
            grammar.accept(token)?;
            if token == stop { break; }
            if let Some(content) = decoder.step(token)? {
                job.events.send(Ok(InferenceChunk::Text { content, content_tokens: 1 }))?;
            }
        }
        assert!(grammar.terminated());
        assert!(decoder.finish()?.unwrap_or_default().is_empty());
        job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop }))?;
        drop(job);
        let response = response.await??;
        let status = response.status();
        let text = String::from_utf8(axum::body::to_bytes(response.into_body(), 1 << 20).await?.to_vec())?;
        assert!(status.is_success(), "{path} {text}");
        let events = text.lines().filter_map(|line| line.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]").map(serde_json::from_str).collect::<serde_json::Result<Vec<Value>>>()?;
        let (mut reasoning, mut args) = (String::new(), String::new());
        for event in &events {
            let delta = &event["choices"][0]["delta"];
            match event["type"].as_str() {
                Some("response.reasoning_summary_text.delta") => reasoning.push_str(event["delta"].as_str().unwrap()),
                Some("response.function_call_arguments.delta") => args.push_str(event["delta"].as_str().unwrap()),
                None => {
                    reasoning.push_str(delta["reasoning_content"].as_str().unwrap_or_default());
                    args.push_str(delta["tool_calls"][0]["function"]["arguments"].as_str().unwrap_or_default());
                }
                _ => {}
            }
        }
        assert_eq!(reasoning, "Plan.", "{path} {text}");
        assert_eq!(serde_json::from_str::<Value>(&args)?, json!({"code":"007","count":2}));
        assert!(events.iter().any(|e| e["choices"][0]["finish_reason"] == "tool_calls"
            || e["type"] == "response.completed"), "{path} {text}");
    }
    Ok(())
}
