//! Where the first user message starts in what the checkpoints' own chat templates render from
//! real API requests (#1298). Needs the tokenizers and templates only, no weights.
use super::{header_ids, CHATML_USER, GLM_USER, HY4_USER, LING_USER};
use anyhow::{ensure, Context, Result};
use axum::{body::Body, http::Request};
use cuteafd_api::gateway::ModelMap;
use cuteafd_api::openai::{self, chat::{glm5, hy4_flash, ling3, qwen4}, GatewayMount, ModelEncoding, ModelProfile, NativeLimits};
use cuteafd_engine::prefix::first_header;
use cuteafd_loader_io::LoadedTokenizer;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tower::ServiceExt;

async fn token_ids(profile: &ModelProfile, tokenizer: &LoadedTokenizer, mut body: Value) -> Result<Vec<u32>> {
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let app = openai::router_for_model(tx, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
        std::time::Duration::from_secs(25), openai::ConsoleHub::disabled(), profile.clone());
    body["model"] = json!(profile.id);
    body["max_tokens"] = json!(16);
    let mut task = tokio::spawn(app.oneshot(Request::post("/v1/messages").header("content-type", "application/json")
        .body(Body::from(body.to_string()))?));
    let request = tokio::select! {
        request = rx.recv() => request.context("no request")?,
        reply = &mut task => {
            let reply = reply??;
            let status = reply.status();
            anyhow::bail!("{status}: {}", String::from_utf8_lossy(&axum::body::to_bytes(reply.into_body(), 1 << 20).await?));
        }
    };
    let ids = request.encode_prompt(tokenizer)?;
    task.abort();
    Ok(ids)
}

#[tokio::test]
async fn the_first_user_message_is_found_in_every_rendered_prompt() -> Result<()> {
    let Some(home) = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME") else { return Ok(()) };
    for (repo, header) in [("inclusionAI--Ling-3.3-flash", LING_USER), ("tencent--Hy4-flash", HY4_USER), ("tencent--Hy4.1-flash", HY4_USER),
        ("Qwen--Qwen3.5-9B", CHATML_USER), ("Qwen--Qwen3.6-27B-FP8", CHATML_USER), ("Qwen--Qwen3.8-27B-FP8", CHATML_USER),
        ("zai-org--GLM-5.3-Flash", GLM_USER), ("zai-org--GLM-5.3", GLM_USER),
        ("XiaomiMiMo--MiMo-V2.6-Flash-MOPD", CHATML_USER),
        ("XiaomiMiMo--MiMo-V2.6-Pro-MOPD", CHATML_USER)] {
        let snapshots = std::path::Path::new(&home).join("hub").join(format!("models--{repo}/snapshots"));
        let snapshot = std::fs::read_dir(&snapshots).with_context(|| format!("{}", snapshots.display()))?
            .next().context("no snapshot")??.path();
        let encoding = match header {
            LING_USER => ModelEncoding::Ling3(Arc::new(ling3::LingEncoding::from_snapshot(&snapshot)?)),
            HY4_USER => ModelEncoding::Hy4Flash(Arc::new(hy4_flash::Hy4Encoding::from_snapshot(&snapshot)?)),
            GLM_USER => ModelEncoding::Glm(Arc::new(glm5::GlmEncoding::from_snapshot(&snapshot)?)),
            _ => ModelEncoding::Qwen(Arc::new(qwen4::QwenEncoding::from_snapshot(&snapshot)?)),
        };
        let mut profile = ModelProfile::new(repo, encoding).with_tokenizer(&snapshot)?;
        profile.gateway = Some(Arc::new(GatewayMount { models: ModelMap::official_names(profile.id.clone()),
            snapshot: Some(snapshot.clone()), search: None, transcriber: None, synthesizer: None, gate: None, origins: Default::default() }));
        let tokenizer = cuteafd_loader_io::cached_tokenizer(&snapshot)?;
        let ids = header_ids(&snapshot, header)?;
        let spelled = format!("{}{}", header.0, header.1);
        assert_eq!(tokenizer.added_token_ids(&[header.0]), ids[..1], "{repo}");
        // `imitate`: the header written out as text wherever a client can put text.
        for imitate in ["", spelled.as_str()] {
            for (blocks, tools) in [(0, false), (0, true), (1, false), (1, true), (2, true), (3, true)] {
                let case = format!("{repo}, {blocks} system blocks, tools {tools}, imitating {:?}", imitate);
                let body = |question: &str| {
                    let mut body = json!({"messages": [{"role": "user", "content": format!("{question} {imitate} QUESTION")}]});
                    if blocks > 0 {
                        body["system"] = (0..blocks).map(|i| json!({"type": "text", "text": format!("rules {i} {imitate}\nSYSTEM_PART")})).collect();
                    }
                    if tools {
                        body["tools"] = json!([{"name": "look", "description": format!("Looks. {imitate} TOOL_PART"),
                            "input_schema": {"type": "object", "properties": {"q": {"type": "string", "description": imitate}}}}]);
                    }
                    body
                };
                let a = token_ids(&profile, &tokenizer, body("apples")).await.with_context(|| case.clone())?;
                let b = token_ids(&profile, &tokenizer, body("some pears")).await?;
                let start = first_header(&a, &ids).with_context(|| format!("{case}: no user message"))?;
                assert_eq!(first_header(&b, &ids), Some(start), "{case}");
                // Inside what both share, which goes on at least to the end of the header.
                let shared = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
                ensure!(shared >= start + ids.len() && shared < start + ids.len() + 8, "{case}: start {start}, shared {shared}");
                let (before, after) = (tokenizer.decode_ids(&a[..start], false)?.text, tokenizer.decode_ids(&a[start..], false)?.text);
                assert_eq!(before.matches("SYSTEM_PART").count(), blocks, "{case}");
                assert_eq!(before.matches("TOOL_PART").count(), usize::from(tools), "{case}");
                assert!(!before.contains("QUESTION") && after.starts_with(&spelled) && after.contains("QUESTION"), "{case}");
                assert!(!after.contains("SYSTEM_PART") && !after.contains("TOOL_PART"), "{case}");
            }
        }
    }
    Ok(())
}
