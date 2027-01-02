//! Muse Glimmer serving entry. The backend owns device state while the shared scheduler
//! owns admission, request processing, prefix retention and the readiness boundary.
use crate::shared::{
    api, console, prefix::{budget::HostBudget, PrefixArgs},
    qwen::{scheduler::{self, Backend}, Encoder},
    vision::{push::Contribution, still},
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::{self, chat::muse::MuseEncoding, media::MediaPreparer, ModelEncoding,
    ModelProfile, NativeRequest};
use cuteafd_engine::media::{EmbeddingCache, MediaAdmission};
use cuteafd_loader_placement::family_options::{MuseKvFormats, GLIMMER_DEFAULT_KV};
use std::{path::PathBuf, sync::{atomic::AtomicBool, Arc, Mutex}, time::Duration};
use tokio::sync::{mpsc, oneshot};

const FAMILY: &str = "muse_glimmer";

#[derive(Debug, Clone, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)] pub attention: crate::shared::cli::CoreViewArgs,
    #[arg(long)] pub snapshot: PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")] pub native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")] pub manifest: PathBuf,
    #[arg(long, default_value_t = 0)] pub device: i32,
    #[arg(long)] pub split_device: Option<i32>,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)] pub decode_graphs: bool,
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    #[arg(long)] pub pool_tokens: Option<u64>,
    #[arg(long = "max-context-tokens", value_parser = crate::shared::context::parse_tokens::<u64>)]
    pub max_context: Option<u64>,
    #[arg(long, default_value = "0.0.0.0:8000")] pub listen: String,
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u8).range(1..=64))]
    pub max_sequences: u8,
    #[arg(long, default_value = "auto")]
    pub decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    #[arg(long)] pub model_id: Option<String>,
    #[command(flatten)] pub vision: still::Options,
    #[arg(long = "gqa-kv-cache", default_value = GLIMMER_DEFAULT_KV.full.label())]
    pub kv_cache: cuteafd_core::GqaKvFormat,
    #[arg(long, default_value = GLIMMER_DEFAULT_KV.sliding.label())]
    pub swa_kv_cache: cuteafd_core::KvPrecision,
    #[arg(long)] pub prefill_rows: Option<usize>,
    #[arg(long, default_value = "unrestricted")]
    pub prefill_packing: crate::shared::prefill_packing::PackingMode,
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub prefill_waves: Option<u8>,
    #[arg(long = "exl3-prefill", env = "CUTEAFD_EXL3_PREFILL", default_value = "auto")]
    pub fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    /// DFlash-2 drafter snapshot (defaults via launcher to
    /// `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, and also accepts
    /// plain BF16 assistant checkpoints); omit for `SPECULATOR=off`.
    #[arg(long)] pub draft: Option<PathBuf>,
    /// Split DFlash-2 attention/FFN across the active 2x RTX TP2 pair.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub tp2_dflash: bool,
    /// `DRAFT_KV_CACHE`: DFlash-2 windowed ring storage (`fp8` default, `bf16`, `i8`).
    #[arg(long, default_value = "fp8", value_parser = parse_draft_kv)]
    pub draft_kv_cache: cuteafd_core::WindowedPlaneKvLayout,
    /// `DRAFT_BLOCK`: DFlash-2 block size (1 known anchor + `block - 1` masks run through all
    /// 5 drafter layers; `2..=checkpoint_block`). Omit for the family/checkpoint default.
    #[arg(long, value_parser = parse_draft_block)]
    pub draft_block: Option<usize>,
    /// `EXL3_DECODE`: dense FITQ2-K6 decode/verify activation precision (`auto`: INT8 decode
    /// when INT8 decode programs are installed, 16-bit fallback with a warning when none are
    /// installed, refusing partial builds; `exact` forces 16-bit decode; `int8` / `core:int8`
    /// requires INT8 decode).
    #[arg(long = "exl3-decode", env = "CUTEAFD_EXL3_DECODE", default_value = "auto")]
    pub fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Request,
    #[command(flatten)] pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)] pub prefix: PrefixArgs,
    #[command(flatten)] pub loop_abort: crate::shared::loop_abort::LoopAbortArgs,
    #[command(flatten)] pub decode_share: crate::shared::prefill_share::DecodeShareArgs,
    #[command(flatten)] pub token_io: crate::shared::token_io::TokenIoArgs,
    #[command(flatten)] pub console: console::ConsoleArgs,
    #[command(flatten)] pub api: api::ApiArgs,
}

fn parse_draft_kv(
    value: &str,
) -> Result<cuteafd_core::WindowedPlaneKvLayout, cuteafd_core::KvFormatError> {
    cuteafd_core::require_p3c_kv_serving(FAMILY, &Default::default(), Some(value))?;
    value.parse()
}

fn parse_draft_block(value: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .ok()
        .filter(|&n| (2..=128).contains(&n))
        .ok_or_else(|| "draft block must be an integer in 2..=128".into())
}

impl ServeArgs {
    pub(super) fn devices(&self) -> Vec<i32> {
        std::iter::once(self.device).chain(self.split_device).collect()
    }

    pub fn kv_formats(&self) -> Result<MuseKvFormats> {
        resolve_kv(Some(self.kv_cache), Some(self.swa_kv_cache))
    }

    pub(super) fn resolved_decode_rows(&self) -> Result<u32> {
        let draft_length = if self.draft.is_none() {
            Some(0)
        } else {
            let explicit = self.draft_length.draft_length.map(|n| n as u32);
            match self.draft_block {
                Some(block) => {
                    let block_drafts = block.saturating_sub(1) as u32;
                    Some(explicit.map_or(block_drafts, |n| n.min(block_drafts)))
                }
                None => explicit,
            }
        };
        Ok(cuteafd_loader_plan::plan::resolve_decode_rows(
            FAMILY, cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                requested: self.decode_rows.as_option(),
                concurrency: u64::from(self.max_sequences),
                decode_lanes: 1,
                rtx_gpus: self.devices().len(),
                draft_length,
            })?)
    }

    pub fn validate(&self) -> Result<u32> {
        ensure!(
            self.device >= 0 && self.split_device.is_none_or(|d| d >= 0 && d != self.device),
            "Glimmer requires distinct nonnegative coordinator devices"
        );
        cuteafd_core::concurrency::validate(FAMILY, u64::from(self.max_sequences))?;
        ensure!(
            !self.tp2_dflash || (self.split_device.is_some() && self.draft.is_some()),
            "Glimmer TP2 DFlash requires --split-device and --draft"
        );
        cuteafd_core::require_p3c_kv_serving(
            FAMILY,
            &Default::default(),
            Some(self.draft_kv_cache.label()),
        )?;
        self.kv_formats()?;
        let decode_rows = self.resolved_decode_rows()?;
        cuteafd_loader_muse_glimmer::plan::admission::resolve_buckets(
            self.decode_graph_buckets.into(),
            self.devices().len(),
            self.decode_graphs,
            decode_rows,
        )?;
        Ok(decode_rows)
    }
}

pub fn resolve_kv(full: Option<cuteafd_core::GqaKvFormat>, sliding: Option<cuteafd_core::KvPrecision>)
    -> Result<MuseKvFormats> {
    Ok(MuseKvFormats::resolve_for_heads(GLIMMER_DEFAULT_KV, full, sliding, 128)?)
}

pub(super) struct Ready {
    pub push: Contribution,
    encoder: Encoder,
    image: Option<Arc<MediaPreparer>>,
    cache_bytes: usize,
    prefix: PrefixArgs,
}

impl Ready {
    pub(super) fn load(args: &ServeArgs, library: &cuteafd_ffi::NativeLibrary,
        vision: &cuteafd_loader_plan::plan::encoder::EncoderPlacement, prefix_bytes: u64,
        media_bytes: u64) -> Result<Self> {
        let still::Ready { push, encoder, preparer, cache_bytes } = still::Ready::load(
            &args.vision, &args.snapshot, &args.native_lib, library, &args.devices(), Some(vision.clone()),
            cuteafd_loader_io::media::ImageFamily::Muse, media_bytes)?;
        let mut prefix = args.prefix.clone();
        prefix.host_cache_bytes = HostBudget::Bytes(prefix_bytes);
        Ok(Self { push, encoder, image: preparer, cache_bytes, prefix })
    }
}

struct ApiReady {
    context: usize,
    image: Option<Arc<MediaPreparer>>,
    health: Option<Arc<AtomicBool>>,
}

pub(super) struct Requests<'a> {
    receive: &'a mut mpsc::Receiver<NativeRequest>,
    stats: &'a Mutex<serde_json::Value>,
    eos: Vec<u32>,
    initialized: &'a mut Option<oneshot::Sender<Result<ApiReady>>>,
}

pub(super) fn schedule<'a, B: Backend<'a, Encoder = Encoder>>(args: &ServeArgs, requests: Requests<'_>,
    backend: &B, ready: Ready) -> Result<()> {
    let Ready { encoder, image, cache_bytes, prefix, .. } = ready;
    let api = ApiReady {
        context: backend.geometry().max_context, image: image.clone(),
        health: encoder.health_handle() };
    ensure!(api.image.is_some() == api.health.is_some(), "Glimmer vision readiness mismatch");
    let mut media = MediaAdmission::new(EmbeddingCache::new(cache_bytes), encoder, 16);
    let drafts = match &args.draft {
        None => scheduler::Drafts::None,
        Some(snapshot) => {
            let checkpoint_block =
                crate::shared::speculation::dflash::DflashConfig::read(snapshot)?.block;
            let block = cuteafd_loader_muse_glimmer::plan::drafter::resolve_draft_block(
                checkpoint_block,
                args.draft_block,
            )?;
            scheduler::Drafts::Neural { depth: block - 1 }
        }
    };
    scheduler::schedule(backend, &args.snapshot, requests.receive, requests.stats,
        usize::from(args.max_sequences), drafts, args.draft_length, requests.eos,
        args.decode_share, &prefix, args.loop_abort.config(), args.token_io.token_select,
        &mut media, image.as_deref(),
        crate::shared::gpu_turn::primary_process_gpu_turn(args.split_device.is_some()), || {
            crate::shared::inventory::startup_probe(backend.library(), &args.devices(),
                "muse-glimmer-ready", Default::default())?;
            requests.initialized.take().context("Glimmer already initialized")?
                .send(Ok(api)).map_err(|_| anyhow::anyhow!("Glimmer API closed before startup"))
        })
}

pub async fn run(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    args.draft_length.report_inactive(args.draft.is_some());
    if args.draft.is_none() {
        if let Some(block) = args.draft_block {
            tracing::info!("DRAFT_BLOCK={block} ignored: no speculator");
        }
    }
    let decode_rows = args.validate()?;
    let view = args.attention.selected_view.clone().map(Ok)
        .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    args.attention.validate_view(&view)?;
    let codebook =
        cuteafd_loader_placement::plan::fitq_prefill::declared_codebook(&view.config()?);
    args.fitq_prefill
        .check_checkpoint(&args.snapshot, FAMILY, codebook)?;
    args.fitq_prefill.for_decode_rows_up_to(
        decode_rows,
        cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_STRIPED_MAX_ROWS as u32,
    )?;
    args.fitq_decode
        .check_checkpoint(&args.snapshot, FAMILY, codebook)?;
    args.fitq_decode.check_dense_rows_up_to(
        decode_rows as usize,
        cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_STRIPED_MAX_ROWS,
    )?;
    args.attention.selected_view = Some(view);
    args.prefix.resolve_entries(usize::from(args.max_sequences));
    let api = args.api.load()?;
    let snapshot = args.snapshot.clone();
    let encoding = Arc::new(MuseEncoding::from_snapshot(&snapshot)?);
    ensure!(encoding.is_glimmer(), "expected a Muse Glimmer checkpoint");
    let eos = encoding.stop_token_ids();
    let model = args.model_id.clone().or_else(|| crate::shared::serve::model_id(&snapshot))
        .context("Glimmer requires --model-id for a snapshot without HF identity")?;
    let mut profile = ModelProfile::new(model, ModelEncoding::Muse(encoding));
    let (queue, mut receive) = mpsc::channel(
        cuteafd_core::concurrency::queue_depth(u64::from(args.max_sequences)) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let worker_stats = stats.clone();
    let engine_args = args.clone();
    let (tx, rx) = oneshot::channel();
    let worker = tokio::task::spawn_blocking(move || {
        let mut initialized = Some(tx);
        let result = api::run_scheduler(|| super::backend::worker(&engine_args, Requests {
            receive: &mut receive, stats: &worker_stats, eos, initialized: &mut initialized,
        }));
        crate::shared::serve::forward_initialization(result, initialized.is_some(),
            "Glimmer initialization failed", |error| {
                initialized.take().expect("pending readiness").send(Err(error))
                    .map_err(|result| result.err().expect("sent an error"))
            })
    });
    let ready = rx.await.context("Glimmer worker exited before readiness")??;
    let limits = args.prefix.reserve.limits(ready.context)?;
    if let Some(image) = ready.image {
        // Temporal pairs use the same encoder and pixel descriptor as stills.
        profile = profile.with_loaded_vision(image).with_glimmer_video(&snapshot)?;
        profile.vision_health = ready.health;
    }
    let hub = console::hub(args.console.console_text, || Ok(console::Layout::new(FAMILY, profile.id.clone(), snapshot.clone())));
    let router = openai::router_for_model(queue, limits, stats, Duration::from_secs(25),
        hub.clone(), api.serve(profile, &snapshot)?);
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = api::serve_http(listener, api.app(router, hub), FAMILY) => served?,
        _ = api::watch_scheduler(&mut worker) => unreachable!(),
    }
    api::finish_scheduler(&mut worker, FAMILY).await
}
