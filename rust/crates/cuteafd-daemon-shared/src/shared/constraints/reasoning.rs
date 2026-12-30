//! Check the shared reasoning boundary against the actual parser and tokenizer
//! selected by each installed profile. Hy4's tool scenarios live in tests.
use super::*;
use anyhow::Context;
use axum::{body::Body, http::Request};
use cuteafd_api::openai::{self, chat::*, ModelEncoding as Encoding, ModelProfile, NativeLimits};
use serde_json::{json, Value};
use tower::ServiceExt;

/// Check the mask and the matcher separately, with no control token in the spelling.
pub(super) fn check_marker(
    state: &State<'_>,
    tokenizer: &cuteafd_loader_io::LoadedTokenizer,
    marker: &str,
    allowed: bool,
) -> Result<()> {
    let mut ids = Vec::new();
    for c in marker.chars() {
        ids.extend(tokenizer.encode_ids(&c.to_string())?);
    }
    assert_eq!(tokenizer.decode_ids(&ids, false)?.text, marker);
    let mut branch = state.matcher.fork()?;
    let mut bits = state.mask.clone();
    for id in ids {
        let permitted =
            !branch.fill_bitmask(&mut bits)? || bits[id as usize / 32] & (1 << (id % 32)) != 0;
        assert_eq!(
            branch.accept_token(id)?,
            permitted,
            "mask and matcher disagree for {marker}"
        );
        if !permitted {
            ensure!(!allowed, "refused literal {marker}");
            return Ok(());
        }
    }
    ensure!(allowed, "accepted marker {marker} as prose");
    Ok(())
}

#[tokio::test]
async fn native_reasoning_close_matches_parser() -> Result<()> {
    let (Some(path), Some(home)) = (
        std::env::var_os("CUTEAFD_NATIVE_LIB"),
        std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME"),
    ) else {
        return Ok(());
    };
    // SAFETY: the native DSO outlives the local grammar compilers and matchers.
    let library = unsafe { NativeLibrary::load(path)? };
    let mut snapshots_tested = 0;
    for (name, revision) in [
        (
            "deepseek-ai--DeepSeek-V4-Flash-0731",
            "9e165c30e2704aec5d9d593cce3eebd58bbef1cb",
        ),
        (
            "zai-org--GLM-5.3-Flash",
            "eb9eb208eb0d988989d07a6a12d0fdeb5f52574a",
        ),
        (
            "inclusionAI--Ling-3.3-flash",
            "dc830a57e4d00d675978946b7a48f33115a6af6c",
        ),
        (
            "Qwen--Qwen3.8-Flash-Next",
            "de4b8e4d43b917e7706784d8bb445c9af86a3540",
        ),
        (
            "Qwen--Qwen4-35B-A3B",
            "c93e56b88723044caa5fb44d752795e41f7a0cc8",
        ),
        (
            "LiquidAI--LFM3-1.7B",
            "1da06bec6a819da10b54c67e5c90972b46d81871",
        ),
        (
            "stepfun-ai--Step-5-Preview",
            "364b3b03fed2477aa0953fe855a2c4c8c48ee3cc",
        ),
        (
            "wrldsuksgo2mars--Ergo-EXL3-K4-MC",
            "d3406adb334406347a1360670d5501c3f89fb84d",
        ),
        (
            "baidu--ERNIE-5.5-Flash-Preview-BF16",
            "33a9925b17506c5ff57accac2b31a6520c951c4e",
        ),
    ] {
        let snapshot =
            PathBuf::from(&home).join(format!("hub/models--{name}/snapshots/{revision}"));
        if !snapshot.exists() {
            continue;
        }
        eprintln!("checking {name}");
        let p = &snapshot;
        let (encoding, close) = match name {
            "deepseek-ai--DeepSeek-V4-Flash-0731" => (Encoding::DeepseekV4, "</think>"),
            "zai-org--GLM-5.3-Flash" => (
                Encoding::Glm(Arc::new(glm5::GlmEncoding::from_snapshot(p)?)),
                "</think>",
            ),
            "inclusionAI--Ling-3.3-flash" => (
                Encoding::Ling3(Arc::new(ling3::LingEncoding::from_snapshot(p)?)),
                "</think>",
            ),
            "Qwen--Qwen3.8-Flash-Next" => (
                Encoding::Qwen(Arc::new(qwen4::QwenEncoding::from_snapshot(p)?)),
                "</think>",
            ),
            "Qwen--Qwen4-35B-A3B" => (
                Encoding::Qwen4Moe(Arc::new(qwen4_moe::Qwen4MoeEncoding::from_snapshot(p)?)),
                "</think>",
            ),
            "LiquidAI--LFM3-1.7B" => (
                Encoding::Lfm3(Arc::new(lfm3::Lfm3Encoding::from_snapshot(p)?)),
                "</think>",
            ),
            "stepfun-ai--Step-5-Preview" => (
                Encoding::Step5(Arc::new(step5::Step5Encoding::from_snapshot(p)?)),
                "</think>",
            ),
            "wrldsuksgo2mars--Ergo-EXL3-K4-MC" => (
                Encoding::Ergo(Arc::new(ergo::ErgoEncoding::from_snapshot(p)?)),
                "<ctrl2>",
            ),
            "baidu--ERNIE-5.5-Flash-Preview-BF16" => (
                Encoding::Ernie55Flash(Arc::new(ernie55_flash::ErnieEncoding::from_snapshot(p)?)),
                "</ernie:think>",
            ),
            _ => unreachable!(),
        };
        let id_parser = encoding.requires_generated_token_ids();
        let config: Value = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
        let vocab = config["text_config"]["vocab_size"]
            .as_u64()
            .or_else(|| config["vocab_size"].as_u64())
            .context("vocab size")? as usize;
        let mut compiler = Compiler::with_vocab(
            &library,
            snapshot.join("tokenizer.json"),
            vocab,
            encoding.eos_token_ids(),
        );
        let tokenizer = cuteafd_loader_io::cached_tokenizer(p)?;
        let ids = tokenizer.encode_ids(close)?;
        assert_eq!(ids.len(), 1, "{name}");
        let mut spelled = tokenizer.encode_ids("<")?;
        spelled.extend(tokenizer.encode_ids(&close[1..])?);
        assert!(!spelled.contains(&ids[0]) && spelled.len() > 1);
        assert_eq!(tokenizer.decode_ids(&spelled, false)?.text, close);
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let app = openai::router_for_model(
            tx,
            NativeLimits::default(),
            Arc::new(std::sync::Mutex::new(Value::Null)),
            std::time::Duration::from_secs(25),
            openai::ConsoleHub::disabled(),
            ModelProfile::new(name, encoding),
        );
        let body = json!({"model":name,"messages":[{"role":"user","content":"What is 2 + 2?"}],"thinking":{"type":"enabled"},"response_format":{"type":"regex","regex":"4"}});
        let task = tokio::spawn(
            app.oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))?,
            ),
        );
        let job = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv())
            .await?
            .context("no request")?;
        // Bypass the mask deliberately to verify why a spelled close is
        // forbidden for text parsers. Only the MoE parser consumes token IDs.
        if id_parser {
            task.abort();
        } else {
            job.events.send(Ok(openai::InferenceChunk::Ready {
                system_fingerprint: None,
                prompt_usage: openai::PromptUsage {
                    prompt_tokens: tokenizer
                        .encode_prompt(&job.prompt, &job.literal_spans)?
                        .len(),
                    prompt_cache_hit_tokens: 0,
                },
            }))?;
            for id in tokenizer
                .encode_ids("Plan")?
                .iter()
                .chain(&spelled)
                .chain(&tokenizer.encode_ids("4")?)
            {
                job.events.send(Ok(openai::InferenceChunk::Text {
                    content: tokenizer.decode_ids(&[*id], false)?.text,
                    content_tokens: 1,
                }))?;
            }
            job.events.send(Ok(openai::InferenceChunk::Finish {
                finish_reason: openai::InferenceFinishReason::Stop,
            }))?;
            let response = task.await??;
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await?;
            let message = &serde_json::from_slice::<Value>(&bytes)?["choices"][0]["message"];
            assert_eq!(message["reasoning_content"], "Plan", "{name}: {message}");
            assert_eq!(message["content"], "4", "{name}: {message}");
        }
        let spec = job.constraint.context("missing grammar")?;
        let mut state = compiler.matcher(&spec)?;
        assert_eq!(
            state.grammar_kind(),
            GrammarKind::JsonSchema,
            "{name}: non-tool response_format with thinking must classify as JsonSchema"
        );
        assert!(
            state.in_reasoning(),
            "{name}: thinking-enabled constraint must start in reasoning phase"
        );
        if matches!(
            name,
            "zai-org--GLM-5.3-Flash" | "inclusionAI--Ling-3.3-flash"
        ) {
            for stop in ["<tool_call>", "</tool_call>", "<tool_response>"] {
                check_marker(&state, &tokenizer, stop, false)?;
            }
        }
        let last = spelled.pop().unwrap();
        for id in spelled {
            state.accept(id)?;
        }
        let permitted = state
            .mask()?
            .is_none_or(|bits| bits[last as usize / 32] & (1 << (last % 32)) != 0);
        assert_eq!(permitted, id_parser, "{name} spelled final piece");
        assert_eq!(
            state.matcher.fork()?.accept_token(last)?,
            id_parser,
            "{name}"
        );
        // Partial lookalike and ordinary prose must still permit the control ID.
        for id in tokenizer.encode_ids("x>")? {
            state.accept(id)?;
        }
        assert!(state.in_reasoning(), "{name}: still in reasoning before close token");
        state.accept(ids[0])?;
        assert!(!state.in_reasoning(), "{name}: close token must transition to answer phase");
        for id in tokenizer.encode_ids("4")? {
            state.accept(id)?;
        }
        assert!(state.matcher.is_completed()?);
        eprintln!(
            "close verified {name} token={} id_parser={id_parser}",
            ids[0]
        );
        snapshots_tested += 1;
    }
    ensure!(
        snapshots_tested > 0,
        "no supported tokenizer snapshots under {home:?}"
    );
    Ok(())
}
