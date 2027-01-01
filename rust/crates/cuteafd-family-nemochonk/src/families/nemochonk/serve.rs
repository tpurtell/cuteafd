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
    plan::{checkpoint::CheckpointView, fitq_decode, fitq_prefill},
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
    args.engine.prefix.check_kv_tier(
        crate::shared::prefix::FamilyPrefixCapabilities::for_family("nemochonk"),
        "nemochonk",
        "NemoChonk",
    )?;
    if args.engine.prefix.kv_tier.into_mode().uses_spark() {
        anyhow::ensure!(
            !args.peers.is_empty(),
            "NemoChonk KV_TIER={} requires connected Spark peers (--peers ...; #1521)",
            args.engine.prefix.kv_tier.into_mode().label()
        );
    }
    let checkpoint = input.checkpoint();
    let (default_decode, has_supported_experts, routed_backend, resolved) =
        if let Some(view) = checkpoint.view.as_ref().filter(|v| v.fitq2().is_some()) {
            let catalog = cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2Catalog::open(
                cfg,
                view,
                1 + usize::from(args.engine.split_device.is_some()),
            )?;
            let backend = catalog.routed_backend();
            let mut resolved = options::resolve_for_checkpoint_view(
                &args.engine,
                cfg,
                view,
                catalog.has_mtp,
                args.peers.len(),
                &backend,
            )?;
            if resolved.expert_swap_boundary.is_enabled() {
                let mode = resolved.expert_swap_boundary;
                // NemoChonk FITQ 2.0 `catalog.routed` is unconditionally `SlotPrograms` (slot-ABI).
                let routed_layers = cfg.moe_blocks().len();
                anyhow::ensure!(
                    !matches!(args.rtx_expert_layers, OnboardSetting::All),
                    "NemoChonk EXPERT_SWAP_BOUNDARY={mode} requires at least one Spark-backed remote layer (drop --rtx-expert-layers all)"
                );
                if let OnboardSetting::Layers(p) = args.rtx_expert_layers {
                    anyhow::ensure!(
                        p < routed_layers,
                        "NemoChonk EXPERT_SWAP_BOUNDARY={mode} requires at least one Spark-backed remote layer (--rtx-expert-layers {p} pins all {routed_layers} routed layers)"
                    );
                }
            }
            let path = args.manifest.try_exists()?.then_some(args.manifest.as_path());
            let resolve = |request| catalog.resolve_decode(
                cfg, input, request, path, resolved.devices.len(), args.peers.len(),
                resolved.decode_rows, resolved.mtp > 0,
            );
            let decision = resolve(args.engine.fitq_decode)?;
            decision.log(args.engine.fitq_decode);
            // A broken optional bank must not prevent an explicit 16-bit launch.
            let default = if args.engine.fitq_decode == fitq_decode::Request::AUTO
                || decision.decode == fitq_decode::Decode::INT8
            {
                decision.decode.into()
            } else {
                resolve(fitq_decode::Request::AUTO)
                    .map(|auto| auto.decode.into())
                    .unwrap_or(fitq_decode::Request::AUTO)
            };
            resolved.fitq_decode = decision.decode;
            // The same bank decides the prefill of the routed experts: `auto` names INT8 where its programs are.
            let rows = usize::try_from(resolved.prefill.unit_rows)?.max(resolved.decode_rows);
            let prefill = |request| catalog.resolve_prefill(
                cfg, request, path, resolved.devices.len(), args.peers.len(), rows, decision.decode,
            );
            resolved.fitq_prefill = prefill(args.engine.fitq_prefill)?;
            resolved.default_prefill = if args.engine.fitq_prefill == fitq_prefill::Request::Auto {
                resolved.fitq_prefill
            } else {
                // An incomplete optional routed bank must not prevent explicit exact prefill.
                prefill(fitq_prefill::Request::Auto).unwrap_or(fitq_prefill::Request::Auto)
            };
            resolved.dense_a8_prefill = resolved.fitq_prefill.core() == fitq_prefill::Request::Int8;
            resolved.routed_prefill = cuteafd_loader_nemochonk::placement::families::nemochonk::check_fitq2_prefill(
                resolved.fitq_prefill, &backend, Some(catalog.a8_block),
            )?;
            (default, true, backend, resolved)
        } else {
            let is_mc = checkpoint.view.as_ref().is_some_and(|v| v.is_mc());
            if let Some(rr) = checkpoint.view.as_ref().and_then(|v| v.reply_ref()) {
                cuteafd_loader_nemochonk::families::nemochonk::reply_ref::validate_reply_ref(
                    cfg, rr,
                )?;
            }
            let has_mtp = cuteafd_loader_nemochonk::families::nemochonk::core::checkpoint_has_mtp(&cfg, checkpoint);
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
            (fitq_decode::Request::EXACT, has_supported_experts, routed_backend, resolved)
        };
    let routed_is_fitq = routed_backend
        .codebook()
        .is_some_and(|c| c.is_fitq());
    resolved.publish(default_decode);
    if args.engine.prefix.kv_tier.into_mode().is_enabled() {
        anyhow::ensure!(
            resolved.mtp == 0,
            "NemoChonk KV_TIER={} does not yet support native MTP pooled draft pages; pass --mtp 0 (or use --kv-tier off) (#1521)",
            args.engine.prefix.kv_tier.into_mode().label()
        );
    }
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
            routed_is_fitq,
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

pub(super) fn console_layout(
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
        "exl3_decode": resolved.fitq_decode.to_string(),
        "expert_swap_boundary": resolved.expert_swap_boundary.to_string(),
        "expert_prefill_on_card": resolved.expert_prefill_on_card.to_string(),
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

pub async fn run(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    check_listener(&args)?;
    let model = args
        .model_id
        .clone()
        .or_else(|| cuteafd_api::openai::snapshot_model_id(&args.snapshot))
        .context("NemoChonk snapshot needs --model-id")?;
    let api = args.api.load()?;
    args.engine.saved_use = args.api.saved_use();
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
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "nemochonk") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "nemochonk").await
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use cuteafd_loader_nemochonk::{
        families::nemochonk::config::CoreNumericsMode,
        plan::families::nemochonk::tests::{
            flash_params_json, nano_params_json, write_fitq2_nemochonk_snapshot_with_sha,
            Fitq2FixtureOpts,
        },
    };
    use cuteafd_loader_placement::plan::{checkpoint::CoreView, fitq_prefill};
    use sha2::{Digest, Sha256};

    #[derive(clap::Parser)]
    struct ServeCli {
        #[command(flatten)]
        args: ServeArgs,
    }

    fn sha(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    fn parse_serve(snapshot: &Path, extra: &[&str]) -> ServeArgs {
        let manifest = snapshot.join("no-PROGRAMS.json");
        let mut argv = vec![
            "serve-nemochonk",
            "--manifest",
            manifest.to_str().unwrap(),
            "--snapshot",
            snapshot.to_str().unwrap(),
            "--native-lib",
            "/tmp/fake.so",
            "--host-cache-bytes",
            "0",
        ];
        argv.extend_from_slice(extra);
        ServeCli::try_parse_from(argv).unwrap().args
    }

    #[test]
    fn fitq2_native_serve_checked_end_to_end_and_refusals() {
        // 1. Flash FITQ 2.0 (`fq6` core, valid `reply_ref` keyed by trunk `block_idx` 3..=49).
        let flash_dir = tempfile::tempdir().unwrap();
        let flash_base = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
        let flash_opts = Fitq2FixtureOpts {
            core_code: "fq6",
            reply_ref_layers: Some(flash_base.moe_blocks()),
            ..Default::default()
        };
        let flash_cfg = write_fitq2_nemochonk_snapshot_with_sha(
            flash_dir.path(),
            &flash_params_json(),
            &flash_opts,
            &sha,
        );
        let flash_view = CheckpointView::select(flash_dir.path(), CoreView::Original).unwrap();
        let flash_input =
            PlanInput::open_view_with_families(&flash_view, cuteafd_loader_nemochonk::FAMILIES)
                .unwrap();

        // Even Spark worlds (2, 7) pass `serve::checked` cleanly with Fitq2Native.
        let args_2s = parse_serve(
            flash_dir.path(),
            &["--peers", "127.0.0.1:19000,127.0.0.1:19001"],
        );
        let (res_2s, _) = checked(&args_2s, &flash_input, &flash_cfg).unwrap();
        assert_eq!(res_2s.core_mode, CoreNumericsMode::Fitq2Native { uniform_width: Some(6) });

        let args_7s = parse_serve(
            flash_dir.path(),
            &[
                "--peers",
                "127.0.0.1:19000,127.0.0.1:19001,127.0.0.1:19002,127.0.0.1:19003,127.0.0.1:19004,127.0.0.1:19005,127.0.0.1:19006",
            ],
        );
        checked(&args_7s, &flash_input, &flash_cfg).unwrap();

        // Any 1..=8 Spark Flash world (including odd 3, 5, 6, 7) is accepted under gcd(N, U) (#1505).
        let args_3s = parse_serve(
            flash_dir.path(),
            &["--peers", "127.0.0.1:19000,127.0.0.1:19001,127.0.0.1:19002"],
        );
        checked(&args_3s, &flash_input, &flash_cfg).unwrap();
        let peers_9s = (0..9).map(|i| format!("127.0.0.1:{}", 19000 + i)).collect::<Vec<_>>().join(",");
        let args_9s = parse_serve(flash_dir.path(), &["--peers", &peers_9s]);
        let err_9s = checked(&args_9s, &flash_input, &flash_cfg).unwrap_err();
        assert!(
            format!("{err_9s:#}").contains("at most 8 Spark ranks"),
            "expected >8 Spark world refusal, got {err_9s:#}"
        );

        // Without a bank, automatic routed prefill stays at 16 bits. The dense policy is independent.
        let prefill = |value: &str| {
            let args = parse_serve(flash_dir.path(), &["--peers", "127.0.0.1:19000,127.0.0.1:19001", "--exl3-prefill", value]);
            checked(&args, &flash_input, &flash_cfg).map(|(resolved, _)| (resolved.fitq_prefill.to_string(), resolved.routed_prefill))
        };
        assert_eq!(prefill("auto").unwrap(), ("core:int8,rtx:exact".into(), fitq_prefill::Policy::Exact));
        for named in ["int8", "rtx:int8"] {
            assert_eq!(prefill(named).unwrap(), ("int8".into(), fitq_prefill::Policy::Int8), "{named}");
        }
        assert_eq!(prefill("core:int8").unwrap(), ("core:int8,rtx:exact".into(), fitq_prefill::Policy::Exact));

        // 2. Nano FITQ 2.0 (`plain8` core) on 1x RTX & 2x RTX (0 Sparks) + 4 Sparks passes cleanly.
        let nano_dir = tempfile::tempdir().unwrap();
        let nano_cfg = write_fitq2_nemochonk_snapshot_with_sha(
            nano_dir.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts {
                core_code: "plain8",
                ..Default::default()
            },
            &sha,
        );
        let nano_view = CheckpointView::select(nano_dir.path(), CoreView::Original).unwrap();
        let nano_input =
            PlanInput::open_view_with_families(&nano_view, cuteafd_loader_nemochonk::FAMILIES)
                .unwrap();
        let (res_nano, _) = checked(&parse_serve(nano_dir.path(), &[]), &nano_input, &nano_cfg).unwrap();
        assert_eq!(res_nano.core_mode, CoreNumericsMode::Fitq2Native { uniform_width: Some(8) });
        checked(
            &parse_serve(
                nano_dir.path(),
                &["--peers", "127.0.0.1:19000,127.0.0.1:19001,127.0.0.1:19002,127.0.0.1:19003"],
            ),
            &nano_input,
            &nano_cfg,
        )
        .unwrap();

        // 3. Bad `reply_ref` including MTP block (`52`) fails closed in `serve::checked` (#31478)!
        let bad_rr_dir = tempfile::tempdir().unwrap();
        let mut with_mtp = flash_base.moe_blocks();
        with_mtp.push(flash_base.blocks.len());
        let bad_rr_cfg = write_fitq2_nemochonk_snapshot_with_sha(
            bad_rr_dir.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts {
                reply_ref_layers: Some(with_mtp),
                ..Default::default()
            },
            &sha,
        );
        let bad_rr_view = CheckpointView::select(bad_rr_dir.path(), CoreView::Original).unwrap();
        let bad_rr_input =
            PlanInput::open_view_with_families(&bad_rr_view, cuteafd_loader_nemochonk::FAMILIES)
                .unwrap();
        let rr_err = checked(
            &parse_serve(bad_rr_dir.path(), &["--peers", "127.0.0.1:19000,127.0.0.1:19001"]),
            &bad_rr_input,
            &bad_rr_cfg,
        )
        .unwrap_err();
        assert!(rr_err.to_string().contains("MTP"), "unexpected reply_ref error: {rr_err:#}");

        // 4. Automatic decode checks the same program bank as the planner. The experts decode in INT8 wherever they
        //    run: on 1 and 2 cards with the drafter, with and without Sparks.
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::{
            add_synthetic_nemochonk_fitq2_a8_decode_exports, augment_dense_a8,
            write_synthetic_nemochonk_fitq2_program_bank, Fitq2BankFixtureOpts,
        };
        const PEERS: &str = "127.0.0.1:19000,127.0.0.1:19001";
        const LAUNCHES: [&[&str]; 4] = [
            &[],
            &["--split-device", "1"],
            &["--peers", PEERS],
            &["--peers", PEERS, "--rtx-expert-layers", "0", "--mtp", "0"],
        ];
        let bank = tempfile::tempdir().unwrap();
        let catalog = cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2Catalog::open(
            &flash_cfg, &flash_view, 1,
        ).unwrap();
        let mut manifest = write_synthetic_nemochonk_fitq2_program_bank(
            bank.path(), &flash_cfg, &catalog,
            &Fitq2BankFixtureOpts { rtx_worlds: vec![1, 2], spark_worlds: vec![2], ..Default::default() },
        );
        let auto = |manifest: &Path, launch: &[&str]| {
            let mut args = parse_serve(flash_dir.path(), launch);
            args.manifest = manifest.to_path_buf();
            let (resolved, _) = checked(&args, &flash_input, &flash_cfg).unwrap_or_else(|e| panic!("{launch:?}: {e:#}"));
            assert_eq!(resolved.mtp > 0, !launch.contains(&"--mtp"), "{launch:?}");
            resolved.fitq_decode.to_string()
        };
        for launch in LAUNCHES {
            assert_eq!(auto(&manifest, launch), "exact", "{launch:?}");
        }
        add_synthetic_nemochonk_fitq2_a8_decode_exports(bank.path(), &flash_cfg, &catalog);
        for launch in LAUNCHES {
            assert_eq!(auto(&manifest, launch), "core:exact,rtx:int8", "{launch:?}");
        }
        let complete = manifest.with_file_name("complete.json");
        std::fs::copy(&manifest, &complete).unwrap();
        manifest = complete;
        augment_dense_a8(&manifest, &flash_cfg, &[1, 2]);
        for launch in LAUNCHES {
            assert_eq!(auto(&manifest, launch), "int8", "{launch:?}");
        }
        let mut exact = parse_serve(flash_dir.path(), &["--exl3-decode", "exact"]);
        exact.manifest = manifest.clone();
        assert_eq!(checked(&exact, &flash_input, &flash_cfg).unwrap().0.fitq_decode.to_string(), "exact");

        // Automatic prefill checks that bank too: INT8 for the routed experts once it holds the `m<capacity>-a8`
        // programs, in the cards' layout and in the Sparks'. `exact` stays at 16 bits.
        let prefill = |launch: &[&str], default: &str| {
            let mut args = parse_serve(flash_dir.path(), launch);
            args.manifest = manifest.clone();
            let (result, settings) = cuteafd_bench::context::capture_resolved(|| checked(&args, &flash_input, &flash_cfg));
            let (resolved, _) = result.unwrap_or_else(|e| panic!("{launch:?}: {e:#}"));
            assert_eq!(resolved.routed_prefill == fitq_prefill::Policy::Int8, resolved.fitq_prefill.routed() == fitq_prefill::Request::Int8);
            assert_eq!(resolved.dense_a8_prefill, resolved.fitq_prefill.core() == fitq_prefill::Request::Int8);
            assert_eq!(resolved.default_prefill.to_string(), default);
            let published: Vec<_> = settings.0.iter().filter(|(key, _)| key == "exl3-prefill")
                .map(|(_, value)| value.as_str()).collect();
            let effective = resolved.fitq_prefill.to_string();
            assert_eq!(published, [effective.as_str()]);
            effective
        };
        for launch in LAUNCHES {
            assert_eq!(prefill(launch, "core:int8,rtx:exact"), "core:int8,rtx:exact", "{launch:?}");
        }
        cuteafd_loader_nemochonk::plan::families::nemochonk::tests::add_synthetic_nemochonk_fitq2_a8_prefill_exports(
            bank.path(), &flash_cfg, &catalog,
        );
        for launch in LAUNCHES {
            assert_eq!(prefill(launch, "int8"), "int8", "{launch:?}");
            for mixed in ["int8", "core:exact,rtx:int8", "core:int8,rtx:exact"] {
                assert_eq!(prefill(&[launch, &["--exl3-prefill", mixed]].concat(), "int8"), mixed);
            }
            let exact = [launch, &["--exl3-prefill", "exact"]].concat();
            assert_eq!(prefill(&exact, "int8"), "exact", "{launch:?}");
        }

        // An explicit choice is taken as asked.
        for (label, dir, input, cfg, args, expected) in [
            ("core:int8 1x RTX", nano_dir.path(), &nano_input, &nano_cfg, &["--exl3-decode", "core:int8"][..], "core:int8,rtx:exact"),
            ("core:int8 2x RTX", flash_dir.path(), &flash_input, &flash_cfg, &["--split-device", "1", "--exl3-decode", "core:int8"][..], "core:int8,rtx:exact"),
            ("core:int8 1x RTX + Sparks", flash_dir.path(), &flash_input, &flash_cfg, &["--exl3-decode", "core:int8", "--peers", PEERS][..], "core:int8,rtx:exact"),
            ("core:int8 DECODE_ROWS=128", flash_dir.path(), &flash_input, &flash_cfg, &["--exl3-decode", "core:int8", "--max-sequences", "32", "--decode-rows", "128"][..], "core:int8,rtx:exact"),
            ("rtx:int8 1x RTX", nano_dir.path(), &nano_input, &nano_cfg, &["--exl3-decode", "rtx:int8"][..], "core:exact,rtx:int8"),
            ("rtx:int8 2x RTX", flash_dir.path(), &flash_input, &flash_cfg, &["--split-device", "1", "--exl3-decode", "rtx:int8"][..], "core:exact,rtx:int8"),
            ("rtx:int8 1x RTX + Sparks", flash_dir.path(), &flash_input, &flash_cfg, &["--exl3-decode", "rtx:int8", "--peers", PEERS][..], "core:exact,rtx:int8"),
            ("rtx:int8 DECODE_ROWS=128", flash_dir.path(), &flash_input, &flash_cfg, &["--exl3-decode", "rtx:int8", "--max-sequences", "32", "--decode-rows", "128"][..], "core:exact,rtx:int8"),
            ("int8 1x RTX", nano_dir.path(), &nano_input, &nano_cfg, &["--exl3-decode", "int8"][..], "int8"),
            ("int8 2x RTX", flash_dir.path(), &flash_input, &flash_cfg, &["--split-device", "1", "--exl3-decode", "int8"][..], "int8"),
            ("int8 1x RTX + Sparks", flash_dir.path(), &flash_input, &flash_cfg, &["--exl3-decode", "int8", "--peers", PEERS][..], "int8"),
            ("int8 2x RTX DECODE_ROWS=128", flash_dir.path(), &flash_input, &flash_cfg, &["--split-device", "1", "--exl3-decode", "int8", "--max-sequences", "32", "--decode-rows", "128"][..], "int8"),
        ] {
            let (res, _) = checked(&parse_serve(dir, args), input, cfg)
                .unwrap_or_else(|e| panic!("{label}: {e:#}"));
            assert!(res.mtp > 0, "{label}: the drafter is active");
            assert_eq!(res.fitq_decode.to_string(), expected, "{label}");
        }
    }

    #[test]
    fn fitq2_expert_swap_boundary_serve_checked_enforces_slots_abi_onboard_and_unqualified_warning() {
        use cuteafd_core::expert_cache::ExpertSwapBoundary;
        use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
        use cuteafd_loader_nemochonk::families::nemochonk::fitq2;
        use std::collections::BTreeMap;

        // 1. Slot-ABI FITQ 2.0 snapshot accepts `static` (+ MTP) and `on` (`--mtp 0`),
        //    refuses `--rtx-expert-layers all` and `--rtx-expert-layers <routed_layers>`.
        let slot_dir = tempfile::tempdir().unwrap();
        let slot_cfg = write_fitq2_nemochonk_snapshot_with_sha(
            slot_dir.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts {
                core_code: "fq6",
                routed_codes: vec!["fq1p25", "fq1p75", "fq2"],
                include_mtp: true,
                ..Default::default()
            },
            &sha,
        );
        let slot_view = CheckpointView::select(slot_dir.path(), CoreView::Original).unwrap();
        let slot_input =
            PlanInput::open_view_with_families(&slot_view, cuteafd_loader_nemochonk::FAMILIES)
                .unwrap();

        let (res_static, _) = checked(
            &parse_serve(
                slot_dir.path(),
                &[
                    "--peers", "127.0.0.1:19000,127.0.0.1:19001",
                    "--expert-swap-boundary", "static",
                ],
            ),
            &slot_input,
            &slot_cfg,
        )
        .unwrap();
        assert_eq!(res_static.expert_swap_boundary, ExpertSwapBoundary::Static);

        let (res_on, _) = checked(
            &parse_serve(
                slot_dir.path(),
                &[
                    "--peers", "127.0.0.1:19000,127.0.0.1:19001",
                    "--expert-swap-boundary", "on",
                    "--mtp", "0",
                ],
            ),
            &slot_input,
            &slot_cfg,
        )
        .unwrap();
        assert_eq!(res_on.expert_swap_boundary, ExpertSwapBoundary::On);

        let all_routed = slot_cfg.moe_blocks().len().to_string();
        for bad_onboard in ["all", all_routed.as_str()] {
            let err = checked(
                &parse_serve(
                    slot_dir.path(),
                    &[
                        "--peers", "127.0.0.1:19000,127.0.0.1:19001",
                        "--expert-swap-boundary", "static",
                        "--rtx-expert-layers", bad_onboard,
                    ],
                ),
                &slot_input,
                &slot_cfg,
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("remote layer"),
                "expected remote-layer refusal for --rtx-expert-layers {bad_onboard}, got {err}"
            );
        }

        // 2. Paired-ABI FITQ 2.0 was retired by #1477: NemoChonk `catalog.routed` is now
        //    unconditionally `SlotPrograms` (slot-ABI), so `serve::checked` has no paired-ABI
        //    snapshot to reject.

        // 3. Structured `[UNQUALIFIED_WORK]` warning emitted on startup readiness cites `#1575`.
        let events: Arc<Mutex<Vec<BTreeMap<String, String>>>> = Arc::new(Mutex::new(Vec::new()));
        struct Capture(Arc<Mutex<Vec<BTreeMap<String, String>>>>);
        impl tracing::Subscriber for Capture {
            fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
                meta.target() == UNQUALIFIED_WORK_TARGET
            }
            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                if event.metadata().target() != UNQUALIFIED_WORK_TARGET {
                    return;
                }
                struct V(BTreeMap<String, String>);
                impl tracing::field::Visit for V {
                    fn record_str(&mut self, f: &tracing::field::Field, v: &str) {
                        self.0.insert(f.name().to_owned(), v.to_owned());
                    }
                    fn record_debug(&mut self, f: &tracing::field::Field, v: &dyn std::fmt::Debug) {
                        self.0.insert(f.name().to_owned(), format!("{v:?}"));
                    }
                }
                let mut v = V(BTreeMap::new());
                event.record(&mut v);
                self.0.lock().unwrap().push(v.0);
            }
            fn enter(&self, _: &tracing::span::Id) {}
            fn exit(&self, _: &tracing::span::Id) {}
        }
        for mode in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            for (sparks, mtp) in [(2, false), (2, true), (4, false), (4, true)] {
                let warning = fitq2::expert_swap_unqualified_warning(&slot_cfg, mode, 1, sparks, mtp, false);
                assert!(warning.is_none(), "measured Flash cell: {warning:?}");
                let warning = fitq2::expert_swap_unqualified_warning(&slot_cfg, mode, 1, sparks, mtp, true);
                assert_eq!(warning.is_none(), sparks == 2, "compact layers are measured with 2 Sparks: {warning:?}");
                assert!(warning.is_none_or(|w| w.cell.ends_with("/compact-layers")));
                let warning = fitq2::expert_swap_unqualified_warning(&slot_cfg, mode, 2, sparks, mtp, false)
                    .expect("no 2 RTX cell has been measured");
                assert!(format!("{warning:?}").contains(&format!("/2xRTX+{sparks}xSpark")), "{warning:?}");
            }
        }
        assert!(fitq2::expert_swap_unqualified_warning(&slot_cfg, ExpertSwapBoundary::Off, 2, 3, true, false).is_none());
        tracing::subscriber::with_default(Capture(Arc::clone(&events)), || {
            for mode in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
                fitq2::expert_swap_unqualified_warning(&slot_cfg, mode, 1, 3, true, false)
                    .expect("an unmeasured cell")
                    .emit();
            }
        });
        let captured = events.lock().unwrap();
        assert_eq!(captured.len(), 2);
        for ev in captured.iter() {
            assert_eq!(ev.get("marker").map(String::as_str), Some(UNQUALIFIED_WORK_MARKER));
            assert_eq!(ev.get("area").map(String::as_str), Some("expert_swap_boundary"));
            assert_eq!(ev.get("family").map(String::as_str), Some("nemochonk"));
            assert!(
                ev.get("detail").is_some_and(|d| d.contains("#1575")),
                "startup [UNQUALIFIED_WORK] warning must cite #1575: {ev:?}"
            );
        }
    }
}
