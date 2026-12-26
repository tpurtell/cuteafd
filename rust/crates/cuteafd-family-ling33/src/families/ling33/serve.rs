//! `serve-ling33`: the OpenAI API in front of the shared scheduler. It serves text, without a drafter and without a prefix
//! cache: every request is computed in full.
use super::{options::EngineArgs, startup::with_runtime};
use crate::shared::{
    api, console,
    inventory::{InventoryPhase, RuntimeInventory},
    memory_report,
    qwen::{scheduler::{schedule, Backend, Drafts}, Encoder},
    serve::model_id,
};
use anyhow::{Context, Result};
use cuteafd_api::openai::{chat::ling3::LingEncoding, router_for_model, ModelEncoding, ModelProfile, NativeRequest};
use cuteafd_engine::media::{EmbeddingCache, MediaAdmission};
use cuteafd_loader_ling33::plan::ID;
use std::{sync::{Arc, Mutex}, time::Duration};
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Clone, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub engine: EngineArgs,
    #[arg(long, default_value = "0.0.0.0:8000")]
    pub listen: String,
    /// Public model id; defaults to the snapshot's Hugging Face id.
    #[arg(long)]
    pub model_id: Option<String>,
    #[command(flatten)]
    pub decode_share: crate::shared::prefill_share::DecodeShareArgs,
    #[command(flatten)]
    pub loop_abort: crate::shared::loop_abort::LoopAbortArgs,
    #[command(flatten)]
    pub console: console::ConsoleArgs,
    #[command(flatten)]
    pub api: api::ApiArgs,
}

/// Loads the engine and runs it until the API closes. `ready` gets the served context once the launch has been checked.
fn work(args: &ServeArgs, eos: Vec<u32>, receive: &mut mpsc::Receiver<NativeRequest>, stats: &Mutex<serde_json::Value>,
    ready: &mut Option<oneshot::Sender<Result<usize>>>) -> Result<()> {
    with_runtime(&args.engine, |runtime| {
        let (engine, backend) = (&args.engine, &runtime.backend);
        let (prefix, context) = (runtime.planned.prefix(&engine.prefix), backend.geometry().max_context);
        // No tower: nothing is encoded and nothing is kept.
        let mut media = MediaAdmission::new(EmbeddingCache::new(0), Encoder::Off, engine.max_sequences);
        schedule(backend, &engine.snapshot, receive, stats, engine.max_sequences, Drafts::None, engine.draft_length, eos, args.decode_share, &prefix,
            args.loop_abort.config(), engine.token_io.token_select, &mut media, None,
            crate::shared::gpu_turn::primary_process_gpu_turn(engine.devices().len() > 1), || {
                backend.require_live()?;
                runtime.check_ready()?;
                memory_report::reconcile::capture("ready");
                RuntimeInventory::measure(backend.library(), &engine.devices(), InventoryPhase::PostLoad, |_| Ok(()))?.record("ling33-serving-loaded", &[]);
                ready.take().context("Ling-3.3 is already initialized")?.send(Ok(context))
                    .map_err(|_| anyhow::anyhow!("the API of Ling-3.3 closed before the engine was ready"))
            })
    })
}

pub async fn run(mut args: ServeArgs, loading: api::LoadingListener) -> Result<()> {
    args.engine.check()?;
    args.engine.draft_length.report_inactive(false);
    let api = args.api.load()?;
    let snapshot = args.engine.snapshot.clone();
    // Ling-3.3-flash has Ling-3.2's chat template, markers and end tokens, and the package carries the model's own files.
    let encoding = ModelEncoding::Ling3(Arc::new(LingEncoding::from_snapshot(&snapshot)?));
    let eos = encoding.eos_token_ids();
    let model = args.model_id.clone().or_else(|| model_id(&snapshot)).context("a Ling-3.3 snapshot without a Hugging Face id needs --model-id")?;
    let mut profile = ModelProfile::new(model, encoding);
    profile.expert_usage = args.engine.expert_usage_reader.clone();
    let (queue, mut receive) = mpsc::channel(cuteafd_core::concurrency::queue_depth(args.engine.max_sequences as u64) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let (tx, rx) = oneshot::channel();
    let (worker_args, worker_stats) = (args.clone(), stats.clone());
    let worker = tokio::task::spawn_blocking(move || {
        let mut ready = Some(tx);
        let result = api::run_scheduler(|| work(&worker_args, eos, &mut receive, &worker_stats, &mut ready));
        crate::shared::serve::forward_initialization(result, ready.is_some(), "Ling-3.3 initialization failed", |error| {
            ready.take().expect("pending readiness").send(Err(error)).map_err(|result| result.err().expect("sent an error"))
        })
    });
    let context = rx.await.context("the Ling-3.3 worker ended before it was ready")??;
    let limits = args.engine.prefix.reserve.limits(context)?;
    let hub = console::hub(args.console.console_text, || Ok(console::Layout::new(ID, profile.id.clone(), snapshot.clone())));
    let router = router_for_model(queue, limits, stats, Duration::from_secs(25), hub.clone(), api.serve(profile, &snapshot)?);
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    memory_report::log("ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = api::serve_http(listener, api.app(router, hub), ID) => served?,
        _ = api::watch_scheduler(&mut worker) => unreachable!(),
    }
    api::finish_scheduler(&mut worker, ID).await
}
