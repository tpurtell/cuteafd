//! `serve-ling3`: Ling-3.2-flash text serving through the shared scheduler.
//!
//! The worker thread resolves the launch ([`options::resolve`]), checks it
//! against what the execution runs ([`execution::check_launch`]) and what
//! startup wires ([`startup::check`]), and then builds owners ([`startup::serve`]);
//! readiness is forwarded only after every fallible step, and a startup error
//! reaches the caller typed (`shared::serve::forward_initialization`). The
//! command stays hidden until the family is qualified.
use super::{execution, options, startup};
use crate::shared::{
    api::ApiArgs, loop_abort::LoopAbortArgs, prefill_share::DecodeShareArgs, prefix::PrefixArgs,
    token_io::SelectPlacement,
};
use anyhow::{Context, Result};
use cuteafd_api::openai::{chat::ling3::LingEncoding, ModelEncoding, ModelProfile, NativeRequest};
use cuteafd_loader::{families::ling3::Ling3Config, placement::OnboardSetting, plan::PlanInput};
use std::{net::SocketAddr, path::{Path, PathBuf}, sync::{Arc, Mutex}};

#[derive(Debug, Clone, clap::Args)]
pub(crate) struct ServeArgs {
    #[command(flatten)]
    pub engine: options::Args,
    #[arg(long)]
    pub snapshot: PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: PathBuf,
    /// Spark expert ranks.
    #[arg(long, value_delimiter = ',')]
    pub peers: Vec<SocketAddr>,
    /// KV pool tokens; unset admits the shared pool target.
    #[arg(long)]
    pub pool_tokens: Option<u64>,
    /// RTX expert layers: auto (default-on), all, or a fixed routed-layer count (0 keeps all on Sparks).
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

/// The API profile from the checkpoint's own chat template and its EOS set.
pub(crate) fn model_profile(snapshot: &Path, model: String, api: &crate::shared::api::ApiPolicy)
    -> Result<(ModelProfile, Vec<u32>)> {
    let encoding = ModelEncoding::Ling3(Arc::new(LingEncoding::from_snapshot(snapshot)?));
    let eos = encoding.eos_token_ids();
    Ok((api.serve(ModelProfile::new(model, encoding), snapshot)?, eos))
}

/// Every launch-time decision and refusal, published to the run report; pure CPU.
fn launch(args: &ServeArgs, cfg: &Ling3Config) -> Result<(options::Resolved, PrefixArgs)> {
    let resolved = options::resolve(&args.engine, cfg, args.peers.len())?;
    execution::check_launch(&resolved)?;
    resolved.publish();
    let mut prefix = args.engine.prefix.clone();
    prefix.resolve_entries(resolved.concurrency);
    Ok((resolved, prefix))
}

/// Resolve and check the launch, then build the owners and serve. Nothing loads
/// or allocates before every launch-time refusal has run.
fn start(args: &ServeArgs, input: &PlanInput, eos: Vec<u32>, receive: &mut tokio::sync::mpsc::Receiver<NativeRequest>,
    stats: &Mutex<serde_json::Value>, initialized: impl FnOnce(usize) -> Result<()>) -> Result<()> {
    let cfg = Ling3Config::from_hf(&input.checkpoint().config)?;
    let (resolved, prefix) = launch(args, &cfg)?;
    startup::check(&resolved, &startup::Layout { peers: &args.peers, onboard: args.rtx_expert_layers,
        routed_layers: cfg.routed_layers().len(), format: startup::routed_format(input.expert_catalog()?),
        replies: cuteafd_core::spark_reply::requested() })?;
    startup::serve(startup::Request { args, input, cfg: &cfg, resolved, prefix, eos, receive, stats }, initialized)
}

/// The live console's hardware and step layout.
fn console_layout(args: &ServeArgs, model: String, eos: Vec<u32>) -> crate::shared::console::Layout {
    use crate::shared::console::{self, Color, StepGroup};
    let mut layout = console::Layout::new("ling3", model, args.snapshot.clone());
    let ranks = if args.engine.split_device.is_some() { 2 } else { 1 };
    layout.hardware = console::hardware(ranks, args.peers.len(), false);
    layout.lanes = 1;
    layout.concurrency = usize::from(args.engine.max_sequences);
    layout.eos = eos;
    layout.steps = vec![StepGroup::new("Decode step", "host clock", &[("round.cycle", "step", Color::Target),
        ("verify", "verify", Color::Target), ("emit", "emit", Color::Accepted), ("commit", "commit", Color::Target)]),
        StepGroup::admission(false)];
    layout
}

pub(crate) async fn run(args: ServeArgs) -> Result<()> {
    let model = args.model_id.clone().or_else(|| cuteafd_api::openai::snapshot_model_id(&args.snapshot))
        .context("Ling snapshot needs --model-id")?;
    let api = args.api.load()?;
    // The chat template and EOS set parse before the worker starts; the router binds them at readiness.
    let (profile, eos) = model_profile(&args.snapshot, model.clone(), &api)?;
    let (queue, mut receive) = tokio::sync::mpsc::channel::<NativeRequest>(
        cuteafd_core::concurrency::queue_depth(u64::from(args.engine.max_sequences)) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<usize>>();
    let (worker_args, worker_stats, worker_eos) = (args.clone(), Arc::clone(&stats), eos.clone());
    let worker = tokio::task::spawn_blocking(move || {
        let mut ready = Some(ready_tx);
        let result = (|| {
            cuteafd_bench::context::set_family("ling3");
            let input = PlanInput::open(&worker_args.snapshot)?;
            start(&worker_args, &input, worker_eos, &mut receive, &worker_stats, |context| {
                let _ = ready.take().context("Ling duplicate readiness")?.send(Ok(context));
                Ok(())
            })
        })();
        crate::shared::serve::forward_initialization(result, ready.is_some(), "Ling initialization failed",
            |error| ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result {
                Err(error) => error,
                Ok(_) => unreachable!("sent error"),
            }))
    });
    let context = ready_rx.await.context("Ling worker exited before readiness")??;
    let limits = args.engine.prefix.reserve.limits(context)?;
    let hub = crate::shared::console::hub(args.console.console_text, || Ok(console_layout(&args, model, eos)));
    let router = cuteafd_api::openai::router_for_model(queue, limits, stats, std::time::Duration::from_secs(25),
        hub.clone(), profile);
    let listener = tokio::net::TcpListener::bind(args.listen).await?;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "ling3") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "ling3").await
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(clap::Parser)]
    struct Cmd {
        #[command(flatten)]
        args: ServeArgs,
    }

    #[test]
    fn defaults_are_the_family_standard() -> Result<()> {
        let cmd = Cmd::try_parse_from(["ling3", "--snapshot", "fixture", "--native-lib", "fixture.so"])?;
        assert_eq!(cmd.args.engine.max_sequences, 16);
        assert_eq!(cmd.args.engine.kv_cache.label(), "fp8");
        assert_eq!(cmd.args.rtx_expert_layers, OnboardSetting::Auto);
        assert!(cmd.args.engine.decode_graphs);
        Ok(())
    }

    #[test]
    fn unwired_layouts_are_refused_by_name_before_startup() -> Result<()> {
        use super::startup::{check, Layout, LayoutError};
        use cuteafd_core::spark_reply::{SparkReplyFormat, SparkReplyFormats};
        use cuteafd_loader::families::ling3::routed::LingRoutedFormat;
        let cfg = options::tests::config();
        let routed_layers = cfg.routed_layers().len();
        let peers: Vec<SocketAddr> = (1..=4).map(|rank| SocketAddr::from(([192, 0, 2, rank], 19441))).collect();
        let resolve = |flags: &[&str], sparks: usize| -> Result<options::Resolved> {
            let base = ["ling3", "--snapshot", "fixture", "--native-lib", "fixture.so"];
            let cmd = Cmd::try_parse_from(base.iter().chain(flags))?;
            Ok(options::resolve(&cmd.args.engine, &cfg, sparks)?)
        };
        let wired = Layout { peers: &peers, onboard: OnboardSetting::Auto, routed_layers,
            format: Some(LingRoutedFormat::Exl3K45Mul1), replies: Default::default() };
        let single = resolve(&[], peers.len())?;
        let pair = resolve(&["--split-device", "1"], peers.len())?;
        let compressed = SparkReplyFormats { prefill: Some(SparkReplyFormat::Nvfp4), decode: None };
        // 1x/2x RTX, EXL3 and official FP8, auto/all/0/N onboarding all pass check.
        for (resolved, split_flags) in [(&single, &[][..]), (&pair, &["--split-device", "1"][..])] {
            let mut local_flags = vec!["--decode-rows", "128", "--max-sequences", "32"];
            local_flags.extend_from_slice(split_flags);
            let local_wide = resolve(&local_flags, 0)?;
            assert_eq!(local_wide.ranks(), resolved.ranks());
            for format in [LingRoutedFormat::Exl3K45Mul1, LingRoutedFormat::Fp8] {
                for onboard in [OnboardSetting::Auto, OnboardSetting::All, OnboardSetting::Layers(0), OnboardSetting::Layers(8)] {
                    check(resolved, &Layout { onboard, format: Some(format), ..wired })?;
                }
                // Zero Sparks with auto or all onboarding (including DECODE_ROWS=128 and
                // compressed reply env vars ignored when no Sparks serve) is allowed on TP1 and TP2.
                for onboard in [OnboardSetting::Auto, OnboardSetting::All, OnboardSetting::Layers(routed_layers)] {
                    check(&local_wide, &Layout { peers: &[], onboard, format: Some(format), ..wired })?;
                    check(&local_wide, &Layout { peers: &[], onboard, format: Some(format), replies: compressed, ..wired })?;
                }
            }
        }
        // Zero Sparks with explicit partial onboarding is refused.
        assert_eq!(check(&single, &Layout { peers: &[], onboard: OnboardSetting::Layers(0), ..wired }),
            Err(LayoutError::NoSparks));
        assert_eq!(check(&single, &Layout { peers: &[], onboard: OnboardSetting::Layers(routed_layers - 1), ..wired }),
            Err(LayoutError::NoSparks));
        let repeated = [peers[0], peers[1], peers[0]];
        assert_eq!(check(&single, &Layout { peers: &repeated, ..wired }), Err(LayoutError::RepeatedPeer));
        assert_eq!(check(&single, &Layout { format: None, ..wired }), Err(LayoutError::Experts));
        let wide = resolve(&["--decode-rows", "128", "--max-sequences", "32"], peers.len())?;
        assert_eq!(check(&wide, &wired), Err(LayoutError::DecodeRows { requested: 128, max: 80 }));
        assert_eq!(check(&wide, &Layout { format: Some(LingRoutedFormat::Fp8), ..wired }),
            Err(LayoutError::DecodeRows { requested: 128, max: 64 }));
        assert_eq!(check(&single, &Layout { replies: compressed, ..wired }), Err(LayoutError::Replies));
        // Console layout reports actual coordinator RTX count (1 vs 2) and peer count.
        let one = Cmd::try_parse_from(["ling3", "--snapshot", "fixture", "--native-lib", "fixture.so",
            "--peers", "192.0.2.1:19441,192.0.2.2:19441"])?.args;
        assert_eq!(console_layout(&one, "ling".into(), vec![]).hardware, crate::shared::console::hardware(1, 2, false));
        let two = Cmd::try_parse_from(["ling3", "--snapshot", "fixture", "--native-lib", "fixture.so",
            "--split-device", "1", "--peers", "192.0.2.1:19441,192.0.2.2:19441"])?.args;
        assert_eq!(console_layout(&two, "ling".into(), vec![]).hardware, crate::shared::console::hardware(2, 2, false));
        Ok(())
    }

    #[test]
    fn every_launch_refusal_runs_before_the_native_library_loads() {
        let source = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        let start = source.split_once("fn start(").unwrap().1.split_once("\n}\n").unwrap().0;
        let at = |needle: &str| start.find(needle).unwrap_or_else(|| panic!("start lacks {needle}"));
        assert!(at("launch(args") < at("startup::check(") && at("startup::check(") < at("startup::serve("));
        assert!(!source.contains("NativeLibrary::load"), "only startup loads the library");
        let startup = include_str!("startup.rs");
        let body = startup.split_once("pub(super) fn serve(").unwrap().1;
        let at = |needle: &str| body.find(needle).unwrap_or_else(|| panic!("startup lacks {needle}"));
        let order = ["set_expert_geometry(", "NativeLibrary::load_for_experts(", "InventoryPhase::PreWeight", "place(",
            "SparkAdmission::plan_view(", "RankWeights::load(", "StateLayout::new(", "SparkLink::prepared(", "LingExecution::new(",
            "release_load_staging(", "scheduler::schedule("];
        assert!(order.windows(2).all(|pair| at(pair[0]) < at(pair[1])), "startup order");
    }

    #[test]
    fn launch_publishes_every_cpu_resolved_setting() -> Result<()> {
        let cmd = Cmd::try_parse_from(["ling3", "--snapshot", "fixture", "--native-lib", "fixture.so"])?;
        let cfg = options::tests::config();
        // Placement publishes the pool and the RTX expert layers once the routed owners load.
        let (resolved, prefix) = crate::commands::bench::assert_resolved_family_seam("serve-ling3",
            &["pool-tokens", "rtx-expert-layers"], || launch(&cmd.args, &cfg))?;
        assert_eq!((resolved.decode_rows, resolved.concurrency, resolved.context), (64, 16, 262_144));
        assert_eq!(prefix.prefix_cache_entries, cuteafd_core::concurrency::prefix_entries(16) as usize);
        Ok(())
    }
}
