//! Where the first user message starts in what the checkpoints' own chat templates render from
//! real API requests (#1298). Needs the tokenizers and templates only, no weights.
use super::{header_ids, MessageStarts, PrefixArgs, CHATML_USER, DEEPSEEK_USER, ERGO_USER, ERNIE_USER, GLM_USER, HY4_USER, INKLING_USER, KIMI_USER, LING_USER, MINIMAX_USER, MISTRAL_USER, MUSE_USER};
use crate::shared::{serve::GLM_MESSAGE_STARTS, vision::glm54::Glm54Images};
use anyhow::{ensure, Context, Result};
use axum::{body::Body, http::Request};
use clap::Parser;
use cuteafd_api::gateway::ModelMap;
use cuteafd_api::openai::{self, chat::{ergo, ernie55_flash, glm5, hy4_flash, inkling2, kimi, lfm3, ling3, minimax, mistral, muse, qwen4, qwen4_moe, step5}, media::MediaPreparer, GatewayMount, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
use cuteafd_engine::prefix::first_header;
use cuteafd_loader_io::{media::{EncoderId, ImageFamily, ProcessorConfig}, LoadedTokenizer};
use serde_json::{json, Value};
use std::{path::{Path, PathBuf}, sync::{Arc, Mutex}};
use tower::ServiceExt;

type Load = fn(&Path) -> Result<ModelEncoding>;

fn load_glm(snapshot: &Path) -> Result<ModelEncoding> {
    Ok(ModelEncoding::Glm(Arc::new(glm5::GlmEncoding::from_snapshot(snapshot)?)))
}

/// The Messages API of an installed checkpoint, and its snapshot.
fn served(home: &Path, repo: &str, load: Load) -> Result<(ModelProfile, PathBuf)> {
    let snapshots = home.join("hub").join(format!("models--{repo}/snapshots"));
    let snapshot = std::fs::read_dir(&snapshots).with_context(|| format!("{}", snapshots.display()))?
        .next().context("no snapshot")??.path();
    let mut profile = ModelProfile::new(repo, load(&snapshot)?).with_tokenizer(&snapshot)?;
    if matches!(profile.encoding, ModelEncoding::DeepseekV41) {
        let repo_id = repo.replace("--", "/");
        profile = profile.with_v41_turns(
            cuteafd_api::openai::chat::deepseek::v41_turns::V41Turns::for_lineage([repo_id.as_str()]),
        );
    }
    profile.gateway = Some(Arc::new(GatewayMount { models: ModelMap::official_names(profile.id.clone()),
        snapshot: Some(snapshot.clone()), search: None, transcriber: None, synthesizer: None, gate: None, origins: Default::default() }));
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
    let ling: Load = |path| Ok(ModelEncoding::Ling3(Arc::new(ling3::LingEncoding::from_snapshot(path)?)));
    let hy4: Load = |path| Ok(ModelEncoding::Hy4Flash(Arc::new(hy4_flash::Hy4Encoding::from_snapshot(path)?)));
    let qwen: Load = |path| Ok(ModelEncoding::Qwen(Arc::new(qwen4::QwenEncoding::from_snapshot(path)?)));
    let kimi: Load = |path| Ok(ModelEncoding::Kimi(Arc::new(kimi::KimiEncoding::from_snapshot(path)?)));
    let qwen4_moe: Load = |path| Ok(ModelEncoding::Qwen4Moe(Arc::new(qwen4_moe::Qwen4MoeEncoding::from_snapshot(path)?)));
    let muse: Load = |path| Ok(ModelEncoding::Muse(Arc::new(muse::MuseEncoding::from_snapshot(path)?)));
    let mistral: Load = |path| Ok(ModelEncoding::Mistral(Arc::new(mistral::MistralEncoding::from_snapshot(path)?)));
    let step5: Load = |path| Ok(ModelEncoding::Step5(Arc::new(step5::Step5Encoding::from_snapshot(path)?)));
    let inkling: Load = |path| Ok(ModelEncoding::Inkling(Arc::new(inkling2::InklingEncoding::from_snapshot(path)?)));
    let ernie: Load = |path| Ok(ModelEncoding::Ernie55Flash(Arc::new(ernie55_flash::ErnieEncoding::from_snapshot(path)?)));
    let minimax: Load = |path| Ok(ModelEncoding::MiniMax(Arc::new(minimax::MiniMaxEncoding::from_snapshot(path)?)));
    let lfm3: Load = |path| Ok(ModelEncoding::Lfm3(Arc::new(lfm3::Lfm3Encoding::from_snapshot(path)?)));
    let deepseek: Load = |_| Ok(ModelEncoding::DeepseekV4);
    let deepseek_v41: Load = |_| Ok(ModelEncoding::DeepseekV41);
    let ergo: Load = |path| Ok(ModelEncoding::Ergo(Arc::new(ergo::ErgoEncoding::from_snapshot(path)?)));
    let checkpoints = [
        ("inclusionAI--Ling-3.3-flash", LING_USER, ling),
        ("tencent--Hy4.1-flash", HY4_USER, hy4),
        ("Qwen--Qwen3.5-9B", CHATML_USER, qwen),
        ("Qwen--Qwen3.6-27B-FP8", CHATML_USER, qwen),
        ("Qwen--Qwen3.8-27B-FP8", CHATML_USER, qwen),
        ("zai-org--GLM-5.3-Flash", GLM_USER, load_glm),
        ("zai-org--GLM-5.3", GLM_USER, load_glm),
        ("zai-org--GLM-5.4-BF16", GLM_USER, load_glm),
        ("XiaomiMiMo--MiMo-V2.6-Flash-MOPD", CHATML_USER, qwen),
        ("XiaomiMiMo--MiMo-V2.6-Pro-MOPD", CHATML_USER, qwen),
        ("moonshotai--Kimi-K3", KIMI_USER, kimi),
        ("moonshotai--Kimi-K3.1-Pro", KIMI_USER, kimi),
        ("Qwen--Qwen4-35B-A3B-FP8", CHATML_USER, qwen4_moe),
        ("meta-models--Muse-Spark-Open-816B-A42B", MUSE_USER, muse),
        ("meta-models--Muse-Glimmer-1.5-30B", MUSE_USER, muse),
        ("mistralai--NemoChonk-Nano-95B-A7B-Preview", MISTRAL_USER, mistral),
        ("mistralai--NemoChonk-Flash-422B-A24B-Preview", MISTRAL_USER, mistral),
        ("stepfun-ai--Step-5-Preview", CHATML_USER, step5),
        ("thinkingmachines--Inkling-2-Small", INKLING_USER, inkling),
        ("thinkingmachines--Inkling-2-Mini", INKLING_USER, inkling),
        ("baidu--ERNIE-5.5-Flash-Preview-BF16", ERNIE_USER, ernie),
        ("MiniMaxAI--MiniMax-M3.1-Flash", MINIMAX_USER, minimax),
        ("LiquidAI--LFM3-1.7B", CHATML_USER, lfm3),
        ("tencent--Hy4", HY4_USER, hy4),
        ("deepseek-ai--DeepSeek-V4-Flash-0731", DEEPSEEK_USER, deepseek),
        ("deepseek-ai--DeepSeek-V4-Pro-0813", DEEPSEEK_USER, deepseek),
        ("deepseek-ai--DeepSeek-V4-Flash-Vision-Exp", DEEPSEEK_USER, deepseek),
        ("deepseek-ai--DeepSeek-V4.1-Flash-1214", DEEPSEEK_USER, deepseek_v41),
        ("wrldsuksgo2mars--Ergo-EXL3-K4-MC", ERGO_USER, ergo),
    ];
    for (repo, header, load) in checkpoints {
        let (profile, snapshot) = served(Path::new(&home), repo, load)?;
        let tokenizer = cuteafd_loader_io::cached_tokenizer(&snapshot)?;
        let ids = header_ids(&snapshot, header)?;
        let spelled = format!("{}{}", header.0, header.1);
        // `imitate`: the header written out as text wherever a client can put text.
        for imitate in ["", spelled.as_str()] {
            // Some templates write the effort at the start of the prompt, some behind the system text.
            for (blocks, tools, effort) in [(0, false, None), (0, true, None), (1, false, None), (1, true, None), (2, true, None),
                (3, true, None), (1, true, Some("low")), (1, true, Some("max"))] {
                let case = format!("{repo}, {blocks} system blocks, tools {tools}, effort {effort:?}, imitating {imitate:?}");
                let body = |question: &str| {
                    let mut body = json!({"messages": [{"role": "user", "content": format!("{question} {imitate} QUESTION")}]});
                    if let Some(effort) = effort {
                        body["thinking"] = json!({"type": "adaptive"});
                        body["output_config"] = json!({"effort": effort});
                    }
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
    let (profile, snapshot) = served(Path::new(&home), "zai-org--GLM-5.4-BF16", load_glm)?;
    let profile = profile.with_loaded_vision(Arc::new(MediaPreparer::for_loaded_encoder(
        ProcessorConfig::for_family(ImageFamily::Glm54), EncoderId([1; 32]), 1)?));
    let config: Value = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
    let images = Glm54Images::from_config(&config, 154_880)?;
    let tokenizer = cuteafd_loader_io::cached_tokenizer(&snapshot)?;
    let starts = MessageStarts::load(&snapshot, &GLM_MESSAGE_STARTS, Some(GLM_USER), true)?.with_boundaries_by_default(1);
    let user = &starts.user;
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
            // The server's default is one message boundary.
            for flags in [&["serve"][..], &["serve", "--prefix-point-boundaries", "2"]] {
                let prefix = Cli::parse_from(flags).prefix;
                let plan = |resume| prefix.plan(&starts, tokens, resume, |_| 1000, Some(0), spans);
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

/// Ling-3.3-flash's template writes a batch of tool responses in the order of the calls they answer, which Ling-3.2's
/// does not. A conversation whose responses come in another order still has its first user message where a new
/// conversation with the same system part has it, and a message start in front of every later message.
#[tokio::test]
async fn ling33_tool_responses_out_of_order_leave_the_first_user_message_where_it_is() -> Result<()> {
    let Some(home) = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME") else { return Ok(()) };
    let repo = "inclusionAI--Ling-3.3-flash";
    let snapshots = Path::new(&home).join("hub").join(format!("models--{repo}/snapshots"));
    let snapshot = std::fs::read_dir(&snapshots).with_context(|| format!("{}", snapshots.display()))?.next().context("no snapshot")??.path();
    let mut profile = ModelProfile::new(repo, ModelEncoding::Ling3(Arc::new(ling3::LingEncoding::from_snapshot(&snapshot)?))).with_tokenizer(&snapshot)?;
    profile.gateway = Some(Arc::new(GatewayMount { models: ModelMap::official_names(profile.id.clone()),
        snapshot: Some(snapshot.clone()), search: None, transcriber: None, synthesizer: None, gate: None, origins: Default::default() }));
    let tokenizer = cuteafd_loader_io::cached_tokenizer(&snapshot)?;
    let (ids, role) = (header_ids(&snapshot, LING_USER)?, super::marker_ids(&snapshot, &["<role>"])?);
    let body = |messages: Value| json!({"system": "rules\nSYSTEM_PART", "messages": messages,
        "tools": [{"name": "look", "description": "Looks. TOOL_PART", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}]});
    let question = json!({"role": "user", "content": "apples QUESTION"});
    let calls = json!({"role": "assistant", "content": [{"type": "tool_use", "id": "call_one", "name": "look", "input": {"q": "one"}},
        {"type": "tool_use", "id": "call_two", "name": "look", "input": {"q": "two"}}]});
    let results = |order: [&str; 2]| json!({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": format!("call_{}", order[0]), "content": format!("RESULT_{}", order[0])},
        {"type": "tool_result", "tool_use_id": format!("call_{}", order[1]), "content": format!("RESULT_{}", order[1])},
        {"type": "text", "text": "and now? FOLLOW_UP"}]});
    let new = token_ids(&profile, &tokenizer, body(json!([question.clone()]))).await?;
    let start = first_header(&new, &ids).context("no user message")?;
    let mut rendered = Vec::new();
    for order in [["one", "two"], ["two", "one"]] {
        let turns = token_ids(&profile, &tokenizer, body(json!([question.clone(), calls.clone(), results(order)]))).await?;
        assert_eq!(first_header(&turns, &ids), Some(start), "{order:?}");
        // The whole first message is shared with the new conversation, up to where the template ends it.
        let shared = new.iter().zip(&turns).take_while(|(x, y)| x == y).count();
        ensure!(shared > start + ids.len(), "{order:?}: start {start}, shared {shared}");
        let (before, after) = (tokenizer.decode_ids(&turns[..start], false)?.text, tokenizer.decode_ids(&turns[start..], false)?.text);
        assert!(before.contains("SYSTEM_PART") && before.contains("TOOL_PART") && !before.contains("QUESTION") && !before.contains("RESULT_"), "{order:?}: {before}");
        let place = |what: &str| after.find(what).with_context(|| format!("{order:?}: no {what} in {after}"));
        let (question, one, two, follow) = (place("QUESTION")?, place("RESULT_one")?, place("RESULT_two")?, place("FOLLOW_UP")?);
        // In the order of the calls, whatever order the client sent them in.
        assert!(question < one && one < two && two < follow, "{order:?}: {after}");
        // The system part, the question, the calls, the responses, and the answer to come.
        let starts = turns.iter().filter(|id| role.contains(id)).count();
        assert!(starts >= 5 && turns[start..].iter().filter(|id| role.contains(id)).count() == starts - turns[..start].iter().filter(|id| role.contains(id)).count(), "{order:?}");
        eprintln!("{order:?}: first user message at {start} of {}, {starts} message starts\n{after}", turns.len());
        rendered.push(turns);
    }
    assert_eq!(rendered[0], rendered[1], "the order of the responses changes the prompt");
    Ok(())
}

/// NemoChonk Messages requests without `thinking` run with thinking off (`[/INST][THINK][/THINK]`):
/// verify against the installed checkpoints that thinking-on plans stay unchanged, Turn 1 places a
/// snapshot right behind `[/INST]` matching Turn 2's prefix, and Turn 2 places a snapshot at the
/// last `[INST]` matching a branched follow-up.
#[tokio::test]
async fn nemochonk_messages_thinking_off_preserves_multi_turn_prefix_boundaries() -> Result<()> {
    let Some(home) = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME") else {
        eprintln!("skipping nemochonk_messages_thinking_off_preserves_multi_turn_prefix_boundaries: CUTEAFD_DEPLOYMENT_TEST_HF_HOME is not set");
        return Ok(());
    };
    let mistral: Load = |path| Ok(ModelEncoding::Mistral(Arc::new(mistral::MistralEncoding::from_snapshot(path)?)));
    let prefix = Cli::parse_from(["serve"]).prefix;
    let system = "Reference notes for prefix caching. ".repeat(300);
    for repo in [
        "mistralai--NemoChonk-Nano-95B-A7B-Preview",
        "mistralai--NemoChonk-Flash-422B-A24B-Preview",
    ] {
        let (profile, snapshot) = served(Path::new(&home), repo, mistral)?;
        let tokenizer = cuteafd_loader_io::cached_tokenizer(&snapshot)?;
        let base_starts = MessageStarts::load(&snapshot, &super::MISTRAL_MESSAGE_STARTS, Some(MISTRAL_USER), true)?;
        let starts = MessageStarts::load(&snapshot, &super::MISTRAL_MESSAGE_STARTS, Some(MISTRAL_USER), true)?
            .with_unstable_tail(&snapshot, &super::MISTRAL_THINK_OFF_TAIL)?;
        let tail = super::marker_ids(&snapshot, &super::MISTRAL_THINK_OFF_TAIL)?;
        let inst = super::marker_ids(&snapshot, &super::MISTRAL_MESSAGE_STARTS)?[0];

        // Adaptive thinking stays unchanged (no empty think tail, identical chunks & points).
        let on = token_ids(&profile, &tokenizer, json!({
            "system": &system,
            "messages": [{"role": "user", "content": "Explain prefix reuse."}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low"},
        })).await?;
        ensure!(!on.ends_with(&tail), "{repo}: adaptive thinking ended with empty think block");
        assert_eq!(
            prefix.plan(&starts, &on, 0, |_| 1024, Some(0), &[]),
            prefix.plan(&base_starts, &on, 0, |_| 1024, Some(0), &[]),
            "{repo}: thinking-on plan changed"
        );

        // Messages without `thinking` runs thinking-off and cuts right before `[THINK][/THINK]`.
        let turn1 = token_ids(&profile, &tokenizer, json!({
            "system": &system,
            "messages": [{"role": "user", "content": "Read the notes. Reply OK."}],
        })).await?;
        ensure!(turn1.ends_with(&tail), "{repo}: default Messages prompt missing [THINK][/THINK]");
        let cut1 = turn1.len() - tail.len();
        let plan1 = prefix.plan(&starts, &turn1, 0, |_| 1024, Some(0), &[]);
        ensure!(plan1.points.iter().any(|&(c, p)| p == cut1 && plan1.chunks[c] == cut1), "{repo}: {plan1:?}");

        let turn2 = token_ids(&profile, &tokenizer, json!({
            "system": &system,
            "messages": [
                {"role": "user", "content": "Read the notes. Reply OK."},
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": "OK"},
            ],
        })).await?;
        ensure!(!turn2.starts_with(&turn1) && turn2[..cut1] == turn1[..cut1], "{repo}: turn2 prefix mismatch");
        let plan2 = prefix.plan(&starts, &turn2, cut1, |_| 1024, Some(0), &[]);
        let last_inst = turn2.iter().rposition(|&id| id == inst).context("missing last [INST]")?;
        ensure!(plan2.points.iter().any(|&(c, p)| p == last_inst && plan2.chunks[c] == last_inst), "{repo}: {plan2:?}");

        let branch = token_ids(&profile, &tokenizer, json!({
            "system": &system,
            "messages": [
                {"role": "user", "content": "Read the notes. Reply OK."},
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": "Write a Python LRU cache."},
            ],
        })).await?;
        ensure!(branch[..last_inst] == turn2[..last_inst], "{repo}: branched follow-up missed last [INST] snapshot");
    }
    Ok(())
}
