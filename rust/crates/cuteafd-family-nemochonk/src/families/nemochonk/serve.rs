//! `serve-nemochonk`: NemoChonk text + native 3-step MoE MTP serving through the shared scheduler
//! and native Tekken v15 tokenizer (`ModelEncoding::Mistral`).
use super::{options, startup};
use crate::shared::{
    api::ApiArgs, loop_abort::LoopAbortArgs, prefill_share::DecodeShareArgs, prefix::PrefixArgs,
    token_io::SelectPlacement,
};
use anyhow::{Context, Result};
use cuteafd_api::openai::{
    chat::mistral::MistralEncoding, media::MediaPreparer, ModelEncoding, ModelProfile,
    NativeRequest,
};
use cuteafd_loader_nemochonk::families::nemochonk::{config::NemoChonkConfig, weights::RoutedBackend};
use cuteafd_loader_placement::{
    formats::fp8_experts::ExpertFormat,
    placement::OnboardSetting,
    plan::checkpoint::CheckpointView,
};
use cuteafd_loader_plan::plan::{
    encoder::{EncoderKind, EncoderPlacement},
    PlanInput,
};
use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{atomic::AtomicBool, Arc, Mutex},
};

#[derive(Debug, Clone, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub engine: options::Args,
    #[arg(long)]
    pub snapshot: PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: PathBuf,
    /// Spark expert ranks (empty for 0-Spark RTX-only serving).
    #[arg(long, value_delimiter = ',')]
    pub peers: Vec<SocketAddr>,
    /// KV pool tokens; unset admits the shared 2M pool target.
    #[arg(long)]
    pub pool_tokens: Option<u64>,
    /// RTX expert layers: auto (default-on), all, or an explicit count.
    #[arg(long, default_value = "auto")]
    pub rtx_expert_layers: OnboardSetting,
    #[arg(long, default_value = "127.0.0.1:8000")]
    pub listen: SocketAddr,
    #[arg(long)]
    pub model_id: Option<String>,
    #[command(flatten)]
    pub decode_share: DecodeShareArgs,
    #[command(flatten)]
    pub loop_abort: LoopAbortArgs,
    #[arg(long, value_enum, default_value_t = SelectPlacement::Device)]
    pub token_select: SelectPlacement,
    #[command(flatten)]
    pub api: ApiArgs,
    #[command(flatten)]
    pub console: crate::shared::console::ConsoleArgs,
}

/// Native Tekken v15 profile & EOS tokens (`#968`).
pub fn model_profile(snapshot: &Path, model: String) -> Result<(ModelProfile, Vec<u32>)> {
    let encoding = ModelEncoding::Mistral(Arc::new(MistralEncoding::from_snapshot(snapshot)?));
    let eos = encoding.eos_token_ids();
    Ok((ModelProfile::new(model, encoding), eos))
}

pub(super) fn checked(
    args: &ServeArgs,
    input: &PlanInput,
    cfg: &NemoChonkConfig,
) -> Result<(options::Resolved, PrefixArgs)> {
    args.engine.prefix.reject_spark_placement("NemoChonk")?;
    let checkpoint = input.checkpoint();
    let is_mc = checkpoint.view.as_ref().is_some_and(|v| v.is_mc());
    if let Some(rr) = checkpoint.view.as_ref().and_then(|v| v.reply_ref()) {
        cuteafd_loader_nemochonk::families::nemochonk::reply_ref::validate_reply_ref(cfg, rr)?;
    }
    let has_mtp = cfg.mtp.is_some() && checkpoint.contains_tensor("mtp_linear.weight");
    let catalog = input.expert_catalog().ok();
    let (has_supported_experts, routed_backend) = match catalog {
        Some(c)
            if c.fp8()
                .is_some_and(|t| t.format() == ExpertFormat::Mxfp4 && !t.is_gated()) =>
        {
            (true, RoutedBackend::Mxfp4)
        }
        Some(c) if c.exl3().is_some() => {
            let m = c.exl3().expect("checked exl3");
            (
                true,
                RoutedBackend::Exl3 {
                    codebook: m.codebook(),
                    tiers: m.decoder_tiers().to_vec(),
                },
            )
        }
        _ => (false, RoutedBackend::Mxfp4),
    };
    let resolved = options::resolve_for_checkpoint(
        &args.engine,
        cfg,
        is_mc,
        has_mtp,
        args.peers.len(),
        &routed_backend,
    )?;
    resolved.publish();
    args.engine.draft_length.report_inactive(resolved.mtp > 0);
    let mut prefix = args.engine.prefix.clone();
    prefix.resolve_entries(resolved.concurrency);
    startup::check(
        &resolved,
        &startup::Layout {
            peers: &args.peers,
            onboard: args.rtx_expert_layers,
            routed_layers: cfg.moe_blocks().len(),
            has_supported_experts,
            replies: cuteafd_core::spark_reply::requested(),
        },
    )?;
    Ok((resolved, prefix))
}

fn start(
    args: &ServeArgs,
    input: &PlanInput,
    eos: Vec<u32>,
    receive: &mut tokio::sync::mpsc::Receiver<NativeRequest>,
    stats: &Mutex<serde_json::Value>,
    initialized: impl FnOnce(&NemoChonkConfig, &options::Resolved, usize, startup::ReadyMedia) -> Result<()>,
) -> Result<()> {
    let cfg = NemoChonkConfig::from_params(&input.checkpoint().config)?;
    let (resolved, prefix) = checked(args, input, &cfg)?;
    startup::serve(
        startup::Request {
            args,
            input,
            cfg: &cfg,
            resolved,
            prefix,
        },
        eos,
        receive,
        stats,
        |resolved, onboard, media| initialized(&cfg, resolved, onboard, media),
    )
}

fn vision_label(placement: Option<&EncoderPlacement>) -> String {
    match placement.map(|p| &p.kind) {
        Some(EncoderKind::Rtx { gpu }) => format!("rtx:{gpu}"),
        Some(EncoderKind::Spark { rank }) => {
            let replicas = placement.map_or(0, |p| p.replicas.len());
            if replicas > 0 {
                format!("spark:{rank} (+{replicas} replica)")
            } else {
                format!("spark:{rank}")
            }
        }
        Some(EncoderKind::SparkIdle { host }) => format!("spark-idle:{host}"),
        Some(EncoderKind::Off) | None => "off".into(),
    }
}

fn console_layout(
    args: &ServeArgs,
    model: String,
    eos: Vec<u32>,
    cfg: &NemoChonkConfig,
    resolved: &options::Resolved,
    onboard: usize,
    vision: Option<&EncoderPlacement>,
) -> crate::shared::console::Layout {
    use crate::shared::console::{self, Color, StepGroup};
    let mut layout = console::Layout::new("nemochonk", model, args.snapshot.clone());
    let ranks = resolved.ranks();
    let routed = cfg.moe_blocks().len();
    layout.hardware = console::hardware(ranks, args.peers.len(), onboard > 0);
    layout.extra = serde_json::json!({
        "core_view": resolved.core_mode.label(),
        "routed_layers": routed,
        "rtx_resident_layers": onboard,
        "spark_routed_layers": routed.saturating_sub(onboard),
        "gdp_blocks": cfg.gdp_blocks().len(),
        "dsa_blocks": cfg.dsa_blocks().len(),
        "max_context_tokens": resolved.context,
        "prefill_packing": match resolved.prefill_packing {
            crate::shared::prefill_packing::PackingMode::Unrestricted => "unrestricted",
            crate::shared::prefill_packing::PackingMode::Exact => "exact",
        },
        "dsa_kv_cache": resolved.kv.dsa.label(),
        "draft_kv_cache": resolved.kv.draft.label(),
        "vision": vision_label(vision),
    });
    layout.lanes = 1;
    layout.concurrency = resolved.concurrency;
    layout.eos = eos;
    let mut step = vec![
        ("round.cycle", "step", Color::Target),
        ("verify", "verify", Color::Target),
        ("emit", "emit", Color::Accepted),
        ("commit", "commit", Color::Target),
    ];
    if resolved.mtp > 0 {
        step.insert(1, ("draft", "draft (MTP)", Color::Accepted));
        layout.speculator = Some(console::Speculator {
            name: "MTP".into(),
            positions: resolved.mtp,
            policy: args.engine.draft_length.label(resolved.mtp),
        });
    }
    layout.steps = vec![
        StepGroup::new("Decode step", "host clock", &step),
        StepGroup::admission(false),
    ];
    layout
}

fn check_listener(args: &ServeArgs) -> Result<()> {
    anyhow::ensure!(
        args.listen.ip().is_loopback() || args.api.api_key_file.is_some(),
        "NemoChonk requires --api-key-file for a non-loopback listener"
    );
    Ok(())
}

pub async fn run(args: ServeArgs) -> Result<()> {
    check_listener(&args)?;
    let model = args
        .model_id
        .clone()
        .or_else(|| cuteafd_api::openai::snapshot_model_id(&args.snapshot))
        .context("NemoChonk snapshot needs --model-id")?;
    let api = args.api.load()?;
    let (profile, eos) = model_profile(&args.snapshot, model.clone())?;
    let (queue, mut receive) = tokio::sync::mpsc::channel::<NativeRequest>(
        cuteafd_core::concurrency::queue_depth(u64::from(args.engine.max_sequences)) as usize,
    );
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    type ReadySignal = (
        usize,
        crate::shared::console::Layout,
        Option<Arc<MediaPreparer>>,
        Option<Arc<AtomicBool>>,
    );
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<ReadySignal>>();
    let (worker_args, worker_stats, worker_eos) = (args.clone(), Arc::clone(&stats), eos.clone());
    let worker = tokio::task::spawn_blocking(move || {
        let mut ready = Some(ready_tx);
        let result = (|| {
            cuteafd_bench::context::set_family("nemochonk");
            let view = CheckpointView::select(&worker_args.snapshot, worker_args.engine.core_view)?;
            let input =
                PlanInput::open_view_with_families(&view, cuteafd_loader_nemochonk::FAMILIES)?;
            start(
                &worker_args,
                &input,
                worker_eos,
                &mut receive,
                &worker_stats,
                |cfg, resolved, onboard, media| {
                    let layout = console_layout(
                        &worker_args,
                        model,
                        eos,
                        cfg,
                        resolved,
                        onboard,
                        media.placement.as_ref(),
                    );
                    let _ = ready
                        .take()
                        .context("NemoChonk duplicate readiness")?
                        .send(Ok((resolved.context, layout, media.preparer, media.health)));
                    Ok(())
                },
            )
        })();
        crate::shared::serve::forward_initialization(
            result,
            ready.is_some(),
            "NemoChonk initialization failed",
            |error| {
                ready
                    .take()
                    .expect("pending readiness")
                    .send(Err(error))
                    .map_err(|result| match result {
                        Err(error) => error,
                        Ok(_) => unreachable!("sent error"),
                    })
            },
        )
    });
    let (context, layout, vision_preparer, vision_health) = ready_rx
        .await
        .context("NemoChonk worker exited before readiness")??;
    // Advertise bundled Pixtral 30L vision only after its owner (Spark or RTX) reported ready.
    let profile = match vision_preparer {
        Some(preparer) => {
            let mut profile = profile.with_loaded_vision(preparer);
            profile.vision_health = vision_health;
            profile
        }
        None => profile,
    };
    let limits = args.engine.prefix.reserve.limits(context)?;
    let hub = crate::shared::console::hub(args.console.console_text, || Ok(layout));
    let router = cuteafd_api::openai::router_for_model(
        queue,
        limits,
        stats,
        std::time::Duration::from_secs(25),
        hub.clone(),
        api.serve(profile, &args.snapshot)?,
    );
    let listener = tokio::net::TcpListener::bind(args.listen).await?;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "nemochonk") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "nemochonk").await
}
