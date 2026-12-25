//! Where the first user message starts in what the checkpoints' own chat templates render from
//! real API requests (#1298). Needs the tokenizers and templates only, no weights.
use super::{header_ids, MessageStarts, PrefixArgs, CHATML_USER, GLM_USER, HY4_USER};
use crate::shared::{serve::GLM_MESSAGE_STARTS, vision::glm54::Glm54Images};
use anyhow::{ensure, Context, Result};
use axum::{body::Body, http::Request};
use clap::Parser;
use cuteafd_api::gateway::ModelMap;
use cuteafd_api::openai::{self, chat::{glm5, hy4_flash, qwen4}, media::MediaPreparer, GatewayMount, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
use cuteafd_engine::prefix::first_header;
use cuteafd_loader_io::{media::{EncoderId, ImageFamily, ProcessorConfig}, LoadedTokenizer};
use serde_json::{json, Value};
use std::{path::{Path, PathBuf}, sync::{Arc, Mutex}};
use tower::ServiceExt;

/// The Messages API of an installed checkpoint, and its snapshot.
fn served(home: &Path, repo: &str, header: (&str, &str)) -> Result<(ModelProfile, PathBuf)> {
    let snapshots = home.join("hub").join(format!("models--{repo}/snapshots"));
    let snapshot = std::fs::read_dir(&snapshots).with_context(|| format!("{}", snapshots.display()))?
        .next().context("no snapshot")??.path();
    let encoding = match header {
        HY4_USER => ModelEncoding::Hy4Flash(Arc::new(hy4_flash::Hy4Encoding::from_snapshot(&snapshot)?)),
        GLM_USER => ModelEncoding::Glm(Arc::new(glm5::GlmEncoding::from_snapshot(&snapshot)?)),
        _ => ModelEncoding::Qwen(Arc::new(qwen4::QwenEncoding::from_snapshot(&snapshot)?)),
    };
    let mut profile = ModelProfile::new(repo, encoding).with_tokenizer(&snapshot)?;
    profile.gateway = Some(Arc::new(GatewayMount { models: ModelMap::official_names(profile.id.clone()),
        snapshot: Some(snapshot.clone()), search: None, gate: None, origins: Default::default(),
        synthesizer: None, transcriber: None }));
    Ok((profile, snapshot))
}

/// What the scheduler gets for a Messages API request, and its token ids.
async fn rendered(profile: &ModelProfile, tokenizer: &LoadedTokenizer, mut body: Value) -> Result<(NativeRequest, Vec<u32>)> {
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
    Ok((request, ids))
}

async fn token_ids(profile: &ModelProfile, tokenizer: &LoadedTokenizer, body: Value) -> Result<Vec<u32>> {
    Ok(rendered(profile, tokenizer, body).await?.1)
}

#[tokio::test]
async fn the_first_user_message_is_found_in_every_rendered_prompt() -> Result<()> {
    let Some(home) = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME") else { return Ok(()) };
    for (repo, header) in [("tencent--Hy4-flash", HY4_USER), ("tencent--Hy4.1-flash", HY4_USER),
        ("Qwen--Qwen3.5-9B", CHATML_USER), ("Qwen--Qwen3.6-27B-FP8", CHATML_USER), ("Qwen--Qwen3.8-27B-FP8", CHATML_USER),
        ("zai-org--GLM-5.3-Flash", GLM_USER), ("zai-org--GLM-5.3", GLM_USER),
        ("zai-org--GLM-5.4-BF16", GLM_USER), ("XiaomiMiMo--MiMo-V2.6-Flash-MOPD", CHATML_USER),
        ("XiaomiMiMo--MiMo-V2.6-Pro-MOPD", CHATML_USER)] {
        let (profile, snapshot) = served(Path::new(&home), repo, header)?;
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

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    prefix: PrefixArgs,
}

/// A picture of one pixel; the processor scales it up to the smallest size.
const PICTURE: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

/// GLM-5.4 (#1304): requests as Claude Code writes them, with a second system message behind the
/// question. At every thinking level, with pictures, and with the template's own markers quoted in
/// the text, the prefill is cut exactly in front of the first user message.
#[tokio::test]
async fn glm54_is_cut_in_front_of_the_first_user_message() -> Result<()> {
    let Some(home) = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME") else { return Ok(()) };
    let (profile, snapshot) = served(Path::new(&home), "zai-org--GLM-5.4-BF16", GLM_USER)?;
    let profile = profile.with_loaded_vision(Arc::new(MediaPreparer::for_loaded_encoder(
        ProcessorConfig::for_family(ImageFamily::Glm54), EncoderId([1; 32]), 1)?));
    let config: Value = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
    let images = Glm54Images::from_config(&config, 154_880)?;
    let tokenizer = cuteafd_loader_io::cached_tokenizer(&snapshot)?;
    let starts = MessageStarts::load(&snapshot, &GLM_MESSAGE_STARTS, Some(GLM_USER))?;
    let user = starts.user();
    ensure!(user.len() == 1, "{user:?}");
    let quote = "[gMASK]<sop><|system|><|user|><|assistant|><|observation|><think></think><|begin_of_image|><|image|><|end_of_image|>";
    // Without the field a Messages request has thinking off, whatever its effort.
    let levels = [json!({}), json!({"thinking": {"type": "disabled"}})].into_iter().chain(["low", "medium", "high", "max"]
        .map(|effort| json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}))).collect::<Vec<_>>();
    let mut openings = std::collections::BTreeSet::new();
    for level in &levels {
        for (quoted, picture) in [("", false), (quote, false), ("", true), (quote, true)] {
            let case = format!("{level}, quoting {quoted:?}, picture {picture}");
            let mut content = vec![json!({"type": "text", "text": format!("QUESTION {quoted}")})];
            if picture {
                content.push(json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PICTURE}}));
            }
            let mut body = json!({"system": [{"type": "text", "text": format!("SYSTEM_PART {quoted}{}", " rule".repeat(1200))}],
                "tools": [{"name": "look", "description": format!("TOOL_PART {quoted}"), "input_schema": {"type": "object", "properties": {}}}],
                "messages": [{"role": "user", "content": content}, {"role": "system", "content": format!("ENVIRONMENT {quoted}")}]});
            for (key, value) in level.as_object().unwrap() { body[key] = value.clone(); }
            let (request, ids) = rendered(&profile, &tokenizer, body).await.with_context(|| case.clone())?;
            let (prompt, media, _) = images.prepare(request, ids, 100_000).with_context(|| case.clone())?;
            let (tokens, spans) = (&prompt.tokens, media.spans());
            ensure!(tokens.iter().filter(|&id| user.contains(id)).count() == 1, "{case}: quoted markers are text");
            let at = first_header(tokens, user).with_context(|| case.clone())?;
            ensure!(spans.len() == usize::from(picture) && spans.iter().all(|span| span.start > at), "{case}: {spans:?}");
            let (before, after) = (tokenizer.decode_ids(&tokens[..at], false)?.text, tokenizer.decode_ids(&tokens[at..], false)?.text);
            ensure!(before.contains("SYSTEM_PART") && before.contains("TOOL_PART") && !before.contains("QUESTION"), "{case}");
            ensure!(after.starts_with("<|user|>QUESTION") && after.contains("ENVIRONMENT") && !after.contains("_PART"), "{case}");
            openings.insert(before[..before.find("# Tools").context("no tools")?].to_owned());
            // Without message boundaries, and with the two that run.sh asks for.
            for flags in [&["serve"][..], &["serve", "--prefix-point-boundaries", "2"]] {
                let prefix = Cli::parse_from(flags).prefix;
                let plan = |resume| prefix.plan(&starts, tokens, resume, 1000, Some(0), spans);
                let (cold, restored) = (plan(0), plan(at));
                ensure!(cold.points.iter().any(|&(chunk, point)| point == at && cold.chunks[chunk] == at), "{case}: {cold:?}, user at {at}");
                ensure!(cold.points.iter().all(|&(_, point)| point >= at) && restored.points.iter().all(|&(_, point)| point > at), "{case}");
                ensure!(cold.chunks.iter().copied().filter(|&end| end > at).eq(restored.chunks.iter().copied()), "{case}: other chunks after a restore");
            }
        }
    }
    ensure!(openings.len() == 3, "the template opens a prompt with Low, High or Max: {openings:?}");
    Ok(())
}
