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
}

/// Loads the engine and runs it until the API closes.
fn work(args: &ServeArgs, eos: Vec<u32>, receive: &mut mpsc::Receiver<NativeRequest>, stats: &Mutex<serde_json::Value>,
    ready: &mut Option<oneshot::Sender<Result<Ready>>>) -> Result<()> {
    with_runtime(&args.engine, |Runtime { planned, backend, mut media, preparer, health, check_usage }| {
        if args.video_burst {
            if let crate::shared::qwen::Encoder::Local(local) = media.encoder_mut() {
                local.enable_video_burst();
                cuteafd_core::unqualified_work::warn_unqualified_work(
                    "glm54_video_burst", ID, "vision=rtx",
                    "bounded video progress during decode awaits live qualification (#1578)",
                );
            } else {
                tracing::warn!("--video-burst requires local RTX vision and will have no effect");
            }
        }
        let engine = &args.engine;
        let (prefix, context) = (planned.prefix(&engine.prefix), backend.geometry().max_context);
        backend.enable_decode_share()?;
        let drafts = planned.drafts().map_or(Drafts::None, |depth| Drafts::Neural { depth });
        schedule(&backend, &engine.snapshot, receive, stats, engine.max_sequences, drafts, engine.draft_length, eos, args.decode_share, &prefix,
            args.loop_abort.config(), engine.token_io.token_select, &mut media, preparer.as_deref(),
            crate::shared::gpu_turn::primary_process_gpu_turn(engine.devices().len() > 1), || {
                backend.require_live()?;
                backend.check_memory()?;
                check_usage()?;
                memory_report::reconcile::capture("ready");
                RuntimeInventory::measure(backend.library(), &engine.devices(), InventoryPhase::PostLoad, |_| Ok(()))?.record("glm54-serving-loaded", &[]);
                ready.take().context("GLM-5.4 is already initialized")?.send(Ok(Ready { context, preparer: preparer.clone(), health }))
                    .map_err(|_| anyhow::anyhow!("the API of GLM-5.4 closed before the engine was ready"))
            })
    })
}

pub async fn run(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    args.engine.check()?;
    args.engine.draft_length.report_inactive(args.engine.draft.is_some() || args.engine.native_depth().is_some());
    let api = args.api.load()?;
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
            profile.vision_health = ready.health;
        }
        let hub = console::hub(args.console.console_text, || Ok(console::Layout::new(ID, profile.id.clone(), snapshot.clone())));
        let router = router_for_model(queue, limits, stats, Duration::from_secs(25), hub.clone(), api.serve(profile, &snapshot)?);
        Ok((loading.ready().await, api.app(router, hub)))
    }).await
}
