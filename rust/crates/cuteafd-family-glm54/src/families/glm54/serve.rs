//! `serve-glm54`: the OpenAI API in front of the shared scheduler.
use super::{options::EngineArgs, startup::{with_runtime, Runtime}};
use crate::shared::{
    api, console,
    inventory::{InventoryPhase, RuntimeInventory},
    memory_report,
    qwen::scheduler::{schedule, Backend, Drafts},
    serve::model_id,
};
use anyhow::{Context, Result};
use cuteafd_api::openai::{chat::glm5::{GlmEncoding, GlmThinkingOff}, media::MediaPreparer, router_for_model, ModelEncoding, ModelProfile, NativeRequest};
use cuteafd_loader_glm54::plan::ID;
use std::{sync::{atomic::AtomicBool, Arc, Mutex}, time::Duration};
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Clone, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub engine: EngineArgs,
    #[arg(long, default_value = "0.0.0.0:8000")]
    pub listen: String,
    /// Allow up to 10 ms of waiting per decode iteration for local video pairs.
    #[arg(long)]
    pub video_burst: bool,
    /// Public model id; defaults to the snapshot's Hugging Face id.
    #[arg(long)]
    pub model_id: Option<String>,
    /// How a request without thinking is rendered: `empty` (an empty think block) or `low` (the template's lowest effort).
    #[arg(long, env = "CUTEAFD_GLM_THINKING_OFF", default_value = "empty")]
    pub thinking_off: GlmThinkingOff,
    #[command(flatten)]
    pub decode_share: crate::shared::prefill_share::DecodeShareArgs,
    #[command(flatten)]
    pub loop_abort: crate::shared::loop_abort::LoopAbortArgs,
    #[command(flatten)]
    pub console: console::ConsoleArgs,
    #[command(flatten)]
    pub api: api::ApiArgs,
}

/// What the API learns from the engine when it is ready.
struct Ready {
    context: usize,
    preparer: Option<Arc<MediaPreparer>>,
    health: Option<Arc<AtomicBool>>,
    video_burst: bool,
}

fn video_burst_inactive(video: bool, local: bool, paired: bool, sidecar: bool) -> Option<&'static str> {
    if !video { Some("GLM-5.4 video support is disabled") }
    else if !local { Some("local RTX vision is required") }
    else if sidecar { Some("the scheduler runs as a sidecar") }
    else if paired { Some("the scheduler uses paired GPU turns") }
    else { None }
}

/// Loads the engine and runs it until the API closes.
fn work(args: &ServeArgs, eos: Vec<u32>, receive: &mut mpsc::Receiver<NativeRequest>, stats: &Mutex<serde_json::Value>,
    ready: &mut Option<oneshot::Sender<Result<Ready>>>) -> Result<()> {
    with_runtime(&args.engine, |Runtime { planned, backend, mut media, preparer, health, check_usage }| {
        let engine = &args.engine;
        let primary_turn = crate::shared::gpu_turn::primary_process_gpu_turn(engine.devices().len() > 1);
        let mut video_burst = false;
        if args.video_burst {
            // schedule() also picks up the encoder's turn and the process-wide fallback.
            let paired = primary_turn.is_some() || media.encoder().gpu_turn().is_some()
                || crate::shared::gpu_turn::process_paired_turn().is_some();
            let local = matches!(media.encoder(), crate::shared::qwen::Encoder::Local(_));
            if let Some(reason) = video_burst_inactive(cfg!(feature = "dev-glm54-video"),
                local && preparer.is_some(), paired, console::is_sidecar_scope()) {
                tracing::warn!("--video-burst will have no effect: {reason}");
            } else if let crate::shared::qwen::Encoder::Local(local) = media.encoder_mut() {
                local.enable_video_burst();
                video_burst = true;
            }
        }
        let (prefix, context) = (planned.prefix(&engine.prefix), backend.geometry().max_context);
        backend.enable_decode_share()?;
        let drafts = planned.drafts().map_or(Drafts::None, |depth| Drafts::Neural { depth });
        schedule(&backend, &engine.snapshot, receive, stats, engine.max_sequences, drafts, engine.draft_length, eos, args.decode_share, &prefix,
            args.loop_abort.config(), engine.token_io.token_select, &mut media, preparer.as_deref(),
            primary_turn, || {
                backend.require_live()?;
                backend.check_memory()?;
                check_usage()?;
                memory_report::reconcile::capture("ready");
                RuntimeInventory::measure(backend.library(), &engine.devices(), InventoryPhase::PostLoad, |_| Ok(()))?.record("glm54-serving-loaded", &[]);
                ready.take().context("GLM-5.4 is already initialized")?.send(Ok(Ready { context, preparer: preparer.clone(), health, video_burst }))
                    .map_err(|_| anyhow::anyhow!("the API of GLM-5.4 closed before the engine was ready"))
            })
    })
}

pub async fn run(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    args.engine.check()?;
    args.engine.draft_length.report_inactive(args.engine.draft.is_some() || args.engine.native_depth().is_some());
    let api = args.api.load()?;
    args.engine.saved_use = args.api.saved_use();
    let snapshot = args.engine.snapshot.clone();
    let encoding = ModelEncoding::Glm(Arc::new(GlmEncoding::from_snapshot(&snapshot)?.with_thinking_off(args.thinking_off)));
    let eos = encoding.eos_token_ids();
    let model = args.model_id.clone().or_else(|| model_id(&snapshot)).context("a GLM-5.4 snapshot without a Hugging Face id needs --model-id")?;
    let mut profile = ModelProfile::new(model, encoding);
    profile.expert_usage = args.engine.expert_usage_reader.clone();
    let (queue, mut receive) = mpsc::channel(cuteafd_core::concurrency::queue_depth(args.engine.max_sequences as u64) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let (tx, rx) = oneshot::channel();
    let (worker_args, worker_stats) = (args.clone(), stats.clone());
    let worker = tokio::task::spawn_blocking(move || {
        let mut ready = Some(tx);
        let result = api::run_scheduler(|| work(&worker_args, eos, &mut receive, &worker_stats, &mut ready));
        crate::shared::serve::forward_initialization(result, ready.is_some(), "GLM-5.4 initialization failed", |error| {
            ready.take().expect("pending readiness").send(Err(error)).map_err(|result| result.err().expect("sent an error"))
        })
    });
    let ready = rx.await.context("the GLM-5.4 worker ended before it was ready")??;
    api::serve_ready(worker, ID, || async move {
        let limits = args.engine.prefix.reserve.limits(ready.context)?;
        // Images are only offered once their tower runs.
        if let Some(preparer) = ready.preparer {
            profile = profile.with_loaded_vision(preparer);
            #[cfg(feature = "dev-glm54-video")]
            {
                profile = profile.with_glm54_video(&snapshot)?;
            }
            if ready.video_burst {
                cuteafd_core::unqualified_work::warn_unqualified_work(
                    "glm54_video_burst", ID, "vision=rtx",
                    "bounded video progress during decode awaits live qualification (#1578)",
                );
            }
            profile.vision_health = ready.health;
        }
        let hub = console::hub(args.console.console_text, || Ok(console::Layout::new(ID, profile.id.clone(), snapshot.clone())));
        let router = router_for_model(queue, limits, stats, Duration::from_secs(25), hub.clone(), api.serve(profile, &snapshot)?);
        Ok((loading.ready().await, api.app(router, hub)))
    }).await
}

#[test]
fn video_burst_requires_video_and_unpaired_local_primary() {
    assert_eq!(video_burst_inactive(true, true, false, false), None);
    assert!(video_burst_inactive(false, true, false, false).is_some());
    assert!(video_burst_inactive(true, false, false, false).is_some());
    assert!(video_burst_inactive(true, true, true, false).is_some());
    assert!(video_burst_inactive(true, true, false, true).is_some());
}
