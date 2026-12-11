//! `serve-ling3`: Ling-3.2-flash text serving through the shared scheduler.
//!
//! The worker thread resolves the launch ([`options::resolve`]), checks it
//! against what the execution runs ([`execution::check_launch`]) and then
//! builds owners; readiness is forwarded only after every fallible step, and a
//! startup error reaches the caller typed (`shared::serve::forward_initialization`).
//!
//! The routed-expert owners are the one missing seam: the Spark worker and RTX
//! owners resolve each layer's SwiGLU class at load (L7c, #505), and their
//! binding is not installed yet. Startup refuses there, naming it, before any
//! device allocation. The command stays hidden until the engine serves.
use super::{execution, options};
use crate::shared::{
    api::ApiArgs, loop_abort::LoopAbortArgs, prefill_share::DecodeShareArgs, prefix::PrefixArgs,
    token_io::SelectPlacement,
};
use anyhow::{Context, Result};
use cuteafd_api::openai::{chat::ling3::LingEncoding, ModelEncoding, ModelProfile};
use cuteafd_loader::{families::ling3::Ling3Config, placement::OnboardSetting, plan::PlanInput};
use std::{net::SocketAddr, path::{Path, PathBuf}, sync::Arc};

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
    /// RTX expert layers: auto, all, or an exact N (onboarding is the default).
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

#[derive(Debug, thiserror::Error)]
pub(crate) enum ServeError {
    #[error("Ling routed-expert owners are not installed: the Spark worker and RTX owners resolve each layer's \
        SwiGLU class (unclamped on layers 4-63, limit 10 on 64-71) at load, which L7c (#505) binds")]
    RoutedOwners,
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

/// Resolve and check the launch, then build the owners. Nothing allocates
/// before every launch-time refusal has run.
fn start(args: &ServeArgs, input: &PlanInput) -> Result<()> {
    let cfg = Ling3Config::from_hf(&input.checkpoint().config)?;
    let _launch = launch(args, &cfg)?;
    Err(ServeError::RoutedOwners.into())
}

pub(crate) async fn run(args: ServeArgs) -> Result<()> {
    let model = args.model_id.clone().or_else(|| cuteafd_api::openai::snapshot_model_id(&args.snapshot))
        .context("Ling snapshot needs --model-id")?;
    let api = args.api.load()?;
    // The chat template and EOS set parse before the worker starts; the router binds them at readiness.
    model_profile(&args.snapshot, model, &api)?;
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<()>>();
    let worker_args = args.clone();
    let worker = tokio::task::spawn_blocking(move || {
        let mut ready = Some(ready_tx);
        let result = (|| {
            cuteafd_bench::context::set_family("ling3");
            let input = PlanInput::open(&worker_args.snapshot)?;
            start(&worker_args, &input)
        })();
        crate::shared::serve::forward_initialization(result, ready.is_some(), "Ling initialization failed",
            |error| ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result {
                Err(error) => error,
                Ok(()) => unreachable!("sent error"),
            }))
    });
    ready_rx.await.context("Ling worker exited before readiness")??;
    worker.await.context("Ling worker panicked")?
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
    fn startup_refuses_at_the_routed_owner_seam_after_launch_checks() {
        let source = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        let launch = source.split_once("fn launch(").unwrap().1.split_once("\n}\n").unwrap().0;
        let start = source.split_once("fn start(").unwrap().1.split_once("\n}\n").unwrap().0;
        let resolve = launch.find("options::resolve(").unwrap();
        let check = launch.find("execution::check_launch(").unwrap();
        assert!(resolve < check, "the execution checks the resolved launch");
        assert!(start.find("launch(args").unwrap() < start.find("ServeError::RoutedOwners").unwrap(),
            "every launch refusal runs before the owner seam");
        assert!(!start.contains("Allocation::new") && !start.contains("NativeLibrary::load"),
            "nothing allocates before the routed owners exist");
        assert!(ServeError::RoutedOwners.to_string().contains("#505"));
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
