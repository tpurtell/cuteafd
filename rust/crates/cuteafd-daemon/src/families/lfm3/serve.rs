//! Private RTX coordinator entry while the v9 family is under qualification.
use super::{admission, backend::Runtime, engine::Engine, programs};
use crate::shared::{
    api, console,
    draft::length::DraftLength,
    loop_abort::LoopAbortArgs,
    memory::{budget::serving_concurrency, device::Device},
    prefill_share::DecodeShareArgs,
    prefix::{budget::host_memory, PrefixArgs},
    qwen::{scheduler, Encoder},
    token_io::{EmbedPlacement, TokenIoArgs},
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::{chat::qwen4::QwenEncoding, ModelEncoding, ModelProfile, NativeRequest};
use cuteafd_core::{GqaKvFormat, KvPrecision};
use cuteafd_engine::media::{EmbeddingCache, MediaAdmission};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader::{
    families::lfm3::cache::KvFormats, placement::planner::Context as ContextLimit, plan::Checkpoint,
};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};

#[derive(Debug, Clone, clap::Args)]
pub(crate) struct Args {
    #[arg(long)]
    snapshot: PathBuf,
    #[arg(
        long,
        env = "CUTEAFD_NATIVE_LIB",
        default_value = "/opt/cuteafd/lib/libcuteafd_native.so"
    )]
    native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    manifest: PathBuf,
    #[arg(long, default_value_t = 0)]
    device: i32,
    #[arg(long)]
    split_device: Option<i32>,
    #[arg(long)]
    pool_tokens: Option<u64>,
    #[arg(long="max-context-tokens",value_parser=crate::shared::context::parse_tokens::<usize>)]
    max_context: Option<usize>,
    #[arg(long)]
    max_sequences: Option<usize>,
    #[arg(long, default_value = "fp8")]
    gqa_kv_cache: GqaKvFormat,
    #[arg(long, default_value = "fp8")]
    swa_kv_cache: KvPrecision,
    #[arg(long, default_value = "127.0.0.1:8000")]
    listen: String,
    #[arg(long, default_value = "LiquidAI/LFM3-1.7B-NVFP4")]
    model_id: String,
    #[command(flatten)]
    prefix: PrefixArgs,
    #[command(flatten)]
    decode_share: DecodeShareArgs,
    #[command(flatten)]
    loop_abort: LoopAbortArgs,
    #[command(flatten)]
    token_io: TokenIoArgs,
    #[command(flatten)]
    api: api::ApiArgs,
}

pub(crate) async fn run(mut args: Args) -> Result<()> {
    ensure!(
        args.token_io.embed_placement == EmbedPlacement::Gpu,
        "LFM3 ties its on-device embedding and vocabulary head"
    );
    let lanes = serving_concurrency(args.max_sequences, &args.native_lib, args.device)?;
    cuteafd_core::concurrency::validate("lfm3", lanes as u64)?;
    args.prefix.resolve_entries(lanes);
    let formats = KvFormats::resolve(Some(args.gqa_kv_cache), Some(args.swa_kv_cache))?;
    let snapshot = args.snapshot.clone();
    let api = args.api.load()?;
    let encoding = Arc::new(QwenEncoding::from_snapshot(&snapshot)?);
    let eos = encoding.tokens().eos.clone();
    let profile = ModelProfile::new(args.model_id.clone(), ModelEncoding::Qwen(encoding));
    let (queue, mut receiver) = tokio::sync::mpsc::channel::<NativeRequest>(
        cuteafd_core::concurrency::queue_depth(lanes as u64) as usize,
    );
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let worker_stats = Arc::clone(&stats);
    let (send, receive) = tokio::sync::oneshot::channel::<Result<usize>>();
    let boot = args.clone();
    let worker = tokio::task::spawn_blocking(move || -> Result<()> {
        let mut ready = Some(send);
        let result = (|| -> Result<()> {
            cuteafd_bench::context::set_family("lfm3");
            let checkpoint = Checkpoint::open(&boot.snapshot)?;
            let devices = std::iter::once(boot.device)
                .chain(boot.split_device)
                .collect::<Vec<_>>();
            ensure!(
                devices.len() == 1 || devices[0] != devices[1],
                "LFM3 needs distinct RTX ranks"
            );
            // SAFETY: the library survives every engine, copy owner and device stream.
            let library = unsafe { NativeLibrary::load(&boot.native_lib)? };
            library.cuda_set_device(boot.device)?;
            let manifest = programs::manifest(&boot.manifest)?;
            let programs = library.programs()?.with_manifest_value(manifest)?;
            let ceiling = crate::shared::context::checkpoint_context(
                &boot.snapshot,
                &boot.manifest,
                "lfm3",
                boot.max_context.unwrap_or(0),
            )?;
            let context = ContextLimit::resolve(
                ceiling as u64,
                boot.max_context.filter(|&n| n > 0).map(|n| n as u64),
            );
            let metadata = programs.family_metadata("lfm3")?;
            let capacity = |name: &str| -> Result<usize> {
                Ok(usize::try_from(
                    metadata[name].as_u64().context("missing LFM3 row extent")?,
                )?)
            };
            let rows = capacity("prefill_rows")?;
            let heads = capacity("decode_rows")?;
            let mut scratch = 0;
            let mut samples = Vec::new();
            for &id in &devices {
                let device = Device {
                    library: &library,
                    id,
                };
                let gpu = library.cuda_device_info(id)?;
                ensure!(
                    gpu.cuda_available != 0
                        && gpu.integrated == 0
                        && (gpu.compute_capability_major, gpu.compute_capability_minor) == (12, 0),
                    "LFM3 requires a discrete SM120 RTX on every rank"
                );
                let (bytes, free, total) = device.run(|| {
                    let (_, scratch) = programs::RankPrograms::load(
                        &programs,
                        devices.len(),
                        formats,
                        rows,
                        ceiling,
                    )?;
                    crate::shared::inventory::preload_native_modules(&library)?;
                    if devices.len() == 2 {
                        library.tp2_native_initialize()?;
                        library.peer_exchange_initialize()?;
                        library.peer_abort_initialize()?;
                        if cuteafd_loader::serving_capacity::peer_wait_diagnostics() {
                            library.peer_diagnostic_initialize()?;
                        }
                    }
                    let (free, total) = library.cuda_allocatable_memory_info()?;
                    Ok((scratch, free, total))
                })?;
                scratch = scratch.max(bytes);
                samples.push((free as u64, total as u64));
            }
            // No LFM3 working-set census exists yet. Use the common explicit per-rank
            // reserve during qualification. Zero is the measured-data-free eager baseline.
            let graph_policy = (0..devices.len())
                .map(|i| cuteafd_loader::placement::graph_reserve::current(i, false, 0, 0))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let admitted = admission::solve(
                &checkpoint,
                admission::Settings {
                    formats,
                    context,
                    pool: boot.pool_tokens,
                    slots: lanes,
                    rows,
                    head_rows: heads,
                    prefix: &boot.prefix,
                    selector: boot.token_io.token_select,
                    graphs: &graph_policy,
                },
                &samples,
                cuteafd_ffi::coordinator_gpu_budget().map(|cap| cap.0),
                host_memory()?,
                scratch,
            )?;
            cuteafd_loader::placement::reserve::log_plan(&admitted.plan, "lfm3");
            let mut engine = Engine::open(
                &programs,
                &checkpoint,
                &devices,
                formats,
                &admitted.capacity,
            )?;
            engine.enable_graphs(&graph_policy)?;
            let backend =
                Runtime::new(engine, heads, admitted.served_context, admitted.host, false)?;
            let mut media = MediaAdmission::new(EmbeddingCache::new(0), Encoder::Off, 16);
            let length = DraftLength::default();
            length.report_inactive(false);
            cuteafd_bench::context::ResolvedSettings::default()
                .value("prefill-rows", rows)
                .value("max-context-tokens", admitted.served_context)
                .publish();
            scheduler::schedule(
                &backend,
                &boot.snapshot,
                &mut receiver,
                &worker_stats,
                lanes,
                scheduler::Drafts::None,
                length,
                eos,
                boot.decode_share,
                &boot.prefix,
                boot.loop_abort.config(),
                boot.token_io.token_select,
                &mut media,
                None,
                || {
                    backend.engine.drain()?;
                    crate::shared::inventory::startup_probe(
                        &library,
                        &devices,
                        "lfm3/ready",
                        Default::default(),
                    )?;
                    if let Some(send) = ready.take() {
                        let _ = send.send(Ok(admitted.served_context));
                    }
                    Ok(())
                },
            )
        })();
        crate::shared::serve::forward_initialization(
            result,
            ready.is_some(),
            "LFM3 initialization failed",
            |error| {
                ready
                    .take()
                    .expect("pending readiness")
                    .send(Err(error))
                    .map_err(|result| result.unwrap_err())
            },
        )
    });
    let context = receive
        .await
        .context("LFM3 worker exited before readiness")??;
    let limits = args.prefix.reserve.limits(context)?;
    let hub = console::hub(false, || {
        let mut layout = console::Layout::new("lfm3", profile.id.clone(), snapshot.clone());
        layout.hardware = console::hardware(1 + usize::from(args.split_device.is_some()), 0, true);
        layout.concurrency = lanes;
        Ok(layout)
    });
    let router = cuteafd_api::openai::router_for_model(
        queue,
        limits,
        stats,
        Duration::from_secs(25),
        hub.clone(),
        api.serve(profile, &snapshot)?,
    );
    let listener = tokio::net::TcpListener::bind(&args.listen).await?;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    let mut worker = Some(worker);
    tokio::select! {
        result=api::serve_http(listener,api.app(router,hub),"lfm3")=>result?,
        _=api::watch_scheduler(&mut worker)=>unreachable!(),
    }
    api::finish_scheduler(&mut worker, "lfm3").await?;
    Ok(())
}
