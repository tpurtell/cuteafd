//! Native GPU resources and inference QPs share one owning thread.
pub(super) mod local;
mod backend;
pub mod glmf_fitq2;
mod ergo_mxfp4;
mod census;
mod modules;
pub(super) mod routes;
mod exlr8;
mod pmul1x;
pub mod push;
mod push_fitq2;
pub use push_fitq2::Fitq2SparkGroup;
mod push_fp8;
mod push_native;
mod push_exlr8;
mod push_pmul1x;
mod qwen4_moe;

use cuteafd_loader_placement::plan::checkpoint::Exlr8Codec;
use crate::shared::experts::execution::HostExpertExchange;
use crate::shared::experts::layer::{ExpertLayer, ExpertWeights};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::OfficialV41Catalog;
use cuteafd_transport::expert::{BackboneRequest, SparkWorld};
use std::{path::PathBuf, sync::{mpsc, Arc}, thread};
use cuteafd_core::memory_layout::ArenaTag;

/// Validate and assemble Spark-hosted sidecar worker config from `expertd-native` CLI args.
/// Supports ASR-only, TTS-only, or co-hosted ASR + TTS on one multiplexed `CAFDSC03` listener.
/// Fails closed if any sidecar listener/auth/plan flag is passed without at least one of
/// `--sidecar-asr-snapshot` or `--sidecar-tts-snapshot`, or if ASR/TTS sub-flags are passed
/// without their matching snapshot flag.
pub(crate) fn build_spark_sidecar_config(
    args: &crate::cli::NativeExpertDaemonArgs,
) -> Result<Option<crate::shared::qwen3_asr::SparkSidecarWorkerConfig>> {
    let any_asr_subflag = args.sidecar_asr_model_id.is_some()
        || args.sidecar_asr_pool_tokens.is_some()
        || args.sidecar_asr_max_new_tokens.is_some();
    let any_tts_subflag =
        args.sidecar_tts_model_id.is_some() || args.sidecar_tts_default_voice.is_some();
    let any_sidecar_flag = args.sidecar_only
        || args.sidecar_listen.is_some()
        || args.sidecar_auth_file.is_some()
        || args.sidecar_plan_hash.is_some()
        || args.sidecar_asr_snapshot.is_some()
        || any_asr_subflag
        || args.sidecar_tts_snapshot.is_some()
        || any_tts_subflag;
    if !any_sidecar_flag {
        return Ok(None);
    }
    if any_asr_subflag {
        ensure!(
            args.sidecar_asr_snapshot.is_some(),
            "--sidecar-asr-snapshot is required whenever --sidecar-asr-{{model-id,pool-tokens,max-new-tokens}} is set"
        );
    }
    if any_tts_subflag {
        ensure!(
            args.sidecar_tts_snapshot.is_some(),
            "--sidecar-tts-snapshot is required whenever --sidecar-tts-{{model-id,default-voice}} is set"
        );
    }
    ensure!(
        args.sidecar_asr_snapshot.is_some() || args.sidecar_tts_snapshot.is_some(),
        "at least one of --sidecar-asr-snapshot or --sidecar-tts-snapshot is required whenever --sidecar-only or --sidecar-{{listen,auth-file,plan-hash}} is set"
    );
    let listen = args
        .sidecar_listen
        .clone()
        .context("--sidecar-listen <SPARK_r_LANE_A>:<port> is required for Spark sidecars")?;
    let auth_file = args
        .sidecar_auth_file
        .clone()
        .context("--sidecar-auth-file is required for Spark sidecars")?;
    let plan_hash = cuteafd_transport::sidecar_rpc::parse_hex_32(
        args.sidecar_plan_hash
            .as_deref()
            .context("--sidecar-plan-hash is required for Spark sidecars")?,
    )
    .context("parsing --sidecar-plan-hash")?;
    let asr = args.sidecar_asr_snapshot.clone().map(|asr_snapshot| {
        let model_id = args
            .sidecar_asr_model_id
            .clone()
            .or_else(|| cuteafd_api::openai::snapshot_model_id(&asr_snapshot))
            .unwrap_or_else(|| crate::shared::qwen3_asr::DEFAULT_MODEL_ID.to_owned());
        crate::shared::qwen3_asr::SparkAsrWorkerSpec {
            snapshot: asr_snapshot,
            model_id,
            pool_tokens: args.sidecar_asr_pool_tokens.unwrap_or(8_192),
            max_new_tokens: args
                .sidecar_asr_max_new_tokens
                .unwrap_or(crate::shared::qwen3_asr::DEFAULT_MAX_NEW_TOKENS),
        }
    });
    let tts = if let Some(tts_snapshot) = args.sidecar_tts_snapshot.clone() {
        let model_id = args
            .sidecar_tts_model_id
            .clone()
            .or_else(|| cuteafd_api::openai::snapshot_model_id(&tts_snapshot))
            .unwrap_or_else(|| "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice".to_owned());
        let revision = tts_snapshot
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| {
                (40..=64).contains(&s.len())
                    && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            })
            .map(str::to_owned);
        let default_voice = args
            .sidecar_tts_default_voice
            .clone()
            .unwrap_or_else(|| "vivian".to_owned());
        Some(crate::shared::qwen3_asr::SparkTtsWorkerSpec {
            snapshot: tts_snapshot,
            model_id,
            revision,
            default_voice,
        })
    } else {
        None
    };
    Ok(Some(crate::shared::qwen3_asr::SparkSidecarWorkerConfig {
        listen,
        auth_file,
        plan_hash,
        rank: args.rank as usize,
        world: args.world as usize,
        sidecar_only: args.sidecar_only,
        asr,
        tts,
    }))
}

pub async fn run(args: crate::cli::NativeExpertDaemonArgs) -> Result<()> {
    tracing::info!(target: "cuteafd::fabric", source = "sparknest", status = cuteafd_transport::traffic::storage_status(), "local storage traffic source");
    match cuteafd_transport::fabric::discover() {
        Ok(report) => tracing::info!(target: "cuteafd::fabric", rails = report.rails.use_rails, "{}", report.summary()),
        Err(error) => tracing::warn!(target: "cuteafd::fabric", "fabric discovery failed: {error:#}"),
    }
    let snapshot_for_encoder = args.snapshot.clone();
    let encoder = if args.encoder || args.encoder_only {
        let snap = snapshot_for_encoder
            .as_ref()
            .context("--snapshot is required with --encoder / --encoder-only")?;
        let revision = args
            .encoder_revision
            .clone()
            .or_else(|| snap.file_name().and_then(|s| s.to_str()).map(str::to_owned))
            .context("encoder revision required")?;
        Some(crate::shared::vision::worker::EncoderWorkerConfig {
            listen: args.encoder_listen.clone(),
            plan_hash: crate::shared::vision::worker::parse_plan_hash(
                args.encoder_plan_hash
                    .as_deref()
                    .context("--encoder-plan-hash required")?,
            )?,
            revision,
            max_tokens: args.encoder_max_tokens as usize,
        })
    } else {
        None
    };
    let audio_encoder = if args.audio_encoder || args.audio_encoder_only {
        let snap = snapshot_for_encoder
            .as_ref()
            .context("--snapshot is required with --audio-encoder / --audio-encoder-only")?;
        let revision = args
            .audio_encoder_revision
            .clone()
            .or_else(|| snap.file_name().and_then(|s| s.to_str()).map(str::to_owned))
            .context("audio encoder revision required")?;
        Some(crate::shared::vision::worker::AudioWorkerConfig {
            listen: args.audio_encoder_listen.clone(),
            plan_hash: crate::shared::vision::worker::parse_plan_hash(
                args.audio_encoder_plan_hash
                    .as_deref()
                    .context("--audio-encoder-plan-hash required")?,
            )?,
            revision,
        })
    } else {
        None
    };
    let sidecars = build_spark_sidecar_config(&args)?;
    if args.sidecar_only {
        let sidecar_cfg = sidecars.context("--sidecar-only requires Spark sidecar configuration")?;
        let fatal_wake = crate::shared::qwen3_asr::WorkerFatalWake::new();
        let signal_wake = fatal_wake.clone();
        let signal_task = tokio::spawn(async move {
            #[cfg(unix)]
            {
                let mut sigterm = tokio::signal::unix::signal(
                    tokio::signal::unix::SignalKind::terminate(),
                )
                .ok();
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {
                        tracing::info!("sidecar-only worker received SIGINT; draining cleanly");
                        signal_wake.notify_shutdown();
                    }
                    _ = async {
                        if let Some(ref mut s) = sigterm {
                            s.recv().await;
                        } else {
                            std::future::pending::<()>().await;
                        }
                    } => {
                        tracing::info!("sidecar-only worker received SIGTERM; draining cleanly");
                        signal_wake.notify_shutdown();
                    }
                }
            }
            #[cfg(not(unix))]
            {
                if tokio::signal::ctrl_c().await.is_ok() {
                    tracing::info!("sidecar-only worker received Ctrl-C; draining cleanly");
                    signal_wake.notify_shutdown();
                }
            }
        });
        let res = tokio::task::spawn_blocking(move || -> Result<()> {
            // SAFETY: NativeLibrary stays alive for the --sidecar-only worker's lifetime.
            let library = Arc::new(unsafe { NativeLibrary::load(&args.native_lib)? });
            let device = library.cuda_get_device()?;
            library.cuda_set_device(device)?;
            library.cuda_device_synchronize()?;
            let session_id = cuteafd_transport::worker_selection::generate_worker_session_id();
            let info = library.cuda_device_info(device)?;
            let sm_major = u32::try_from(info.compute_capability_major)?;
            let sm_minor = u32::try_from(info.compute_capability_minor)?;
            let arch = format!("sm_{sm_major}{sm_minor}");
            let device_name = {
                // SAFETY: native info call NUL-terminates fixed-width device name.
                let raw = unsafe { std::ffi::CStr::from_ptr(info.name.as_ptr()) }
                    .to_string_lossy()
                    .trim()
                    .to_owned();
                if raw.is_empty() { format!("cuda:{device}") } else { raw }
            };
            let before_tts = sidecar_cfg.tts.as_ref().map(|_| census::sidecar_memory_bytes());
            let pre_media = library
                .cuda_allocatable_memory_info()
                .context("query --sidecar-only pre-media allocatable memory")?;

            let mut total_reserved = 0u64;
            let mut _vision_server = None;
            let mut _audio_server = None;
            if encoder.is_some() || audio_encoder.is_some() {
                let snap = args
                    .snapshot
                    .as_ref()
                    .context("--snapshot required when co-hosting vision/audio encoders on --sidecar-only")?;
                let view = args
                    .attention
                    .select_with_manifest(snap, args.exlr8_manifest.as_deref())?;
                args.attention.validate_view(&view)?;
                let (v, a, media_reserved) = crate::shared::vision::worker::start_encoders(
                    encoder.as_ref(),
                    audio_encoder.as_ref(),
                    &view,
                    args.native_lib.clone(),
                    args.device_budget_bytes as u64,
                )?;
                _vision_server = v;
                _audio_server = a;
                total_reserved = total_reserved
                    .checked_add(media_reserved)
                    .context("media reservation overflow")?;
            }

            let remaining_budget = (args.device_budget_bytes as u64)
                .checked_sub(total_reserved)
                .context("media reservation exceeds Spark --sidecar-only device budget")?;
            let initial_sample = cuteafd_transport::worker_selection::PreweightMemorySample {
                rank: sidecar_cfg.rank,
                world: sidecar_cfg.world,
                session_id,
                device_id: device,
                device_name: device_name.clone(),
                arch: arch.clone(),
                sm_major,
                sm_minor,
                phase: cuteafd_transport::worker_selection::PreweightSamplePhase::PostMediaPreweight,
                physical_bytes: pre_media.1 as u64,
                free_bytes: pre_media.0 as u64,
                pre_media_free_bytes: Some(pre_media.0 as u64),
                media_reserved_bytes: total_reserved,
                source: format!(
                    "live spark{} --sidecar-only preweight ({arch}, {device_name}, session={session_id:#018x})",
                    sidecar_cfg.rank
                ),
            };
            let running = crate::shared::qwen3_asr::start_spark_sidecars(
                &sidecar_cfg,
                args.native_lib.clone(),
                remaining_budget,
                initial_sample,
                fatal_wake.clone(),
            )?;
            total_reserved = total_reserved
                .checked_add(running.reserved_bytes())
                .context("sidecar reservation overflow")?;
            library.release_sync_h2d_staging()?;
            let (post_free, post_total) = library
                .cuda_allocatable_memory_info()
                .context("query --sidecar-only post-sidecar allocatable memory")?;
            ensure!(
                post_total == pre_media.1,
                "spark{} physical capacity changed across sidecar load ({} -> {})",
                sidecar_cfg.rank,
                pre_media.1,
                post_total
            );
            // Preserve both endpoints in probe provenance even if the coordinator
            // refuses admission and the launcher immediately removes this worker.
            let diagnostics = before_tts.map(|before| format!(
                " interval1_bytes pre=[{before}] post=[{}]", census::sidecar_memory_bytes()
            )).unwrap_or_default();
            let settled_sample = cuteafd_transport::worker_selection::PreweightMemorySample {
                rank: sidecar_cfg.rank,
                world: sidecar_cfg.world,
                session_id,
                device_id: device,
                device_name: device_name.clone(),
                arch: arch.clone(),
                sm_major,
                sm_minor,
                phase: cuteafd_transport::worker_selection::PreweightSamplePhase::PostMediaPreweight,
                physical_bytes: post_total as u64,
                free_bytes: post_free as u64,
                pre_media_free_bytes: Some(pre_media.0 as u64),
                media_reserved_bytes: total_reserved,
                source: format!(
                    "live spark{} --sidecar-only preweight ({arch}, {device_name}, session={session_id:#018x}, allocatable {post_free}/{post_total}){diagnostics}",
                    sidecar_cfg.rank
                ),
            };
            running.update_preweight_sample(settled_sample);
            let probe = running.probe_snapshot();
            for ledger in &probe.sidecar_ledgers {
                ensure!(
                    ledger.other_bytes == 0,
                    "spark{} --sidecar-only ledger {} carries forbidden nonzero other_bytes ({})",
                    sidecar_cfg.rank,
                    ledger.sidecar,
                    ledger.other_bytes
                );
            }
            tracing::info!(
                rank = sidecar_cfg.rank,
                world = sidecar_cfg.world,
                address = %running.address(),
                admitted_bytes = total_reserved,
                rss_bytes = probe.process_rss_bytes,
                other_bytes = 0u64,
                "sidecar-only worker ready"
            );
            match fatal_wake.wait_for_fatal_or_shutdown() {
                Some(reason) => anyhow::bail!("{reason}"),
                None => {
                    drop(running);
                    tracing::info!(
                        rank = sidecar_cfg.rank,
                        "sidecar-only worker drained and stopped cleanly"
                    );
                    Ok(())
                }
            }
        })
        .await
        .context("sidecar-only owner failed")?;
        signal_task.abort();
        return res;
    }
    if args.encoder_only || args.audio_encoder_only {
        let snapshot = args
            .snapshot
            .context("--snapshot is required with --encoder-only / --audio-encoder-only")?;
        return tokio::task::spawn_blocking(move || -> Result<()> {
            let view = args
                .attention
                .select_with_manifest(&snapshot, args.exlr8_manifest.as_deref())?;
            args.attention.validate_view(&view)?;
            let (_vision, _audio, _) = crate::shared::vision::worker::start_encoders(
                encoder.as_ref(),
                audio_encoder.as_ref(),
                &view,
                args.native_lib,
                args.device_budget_bytes as u64,
            )?;
            loop {
                thread::park();
            }
        })
        .await
        .context("encoder-only owner failed")?;
    }
    let snapshot = args
        .snapshot
        .context("--snapshot is required for expert worker mode")?;
    if args.exlr8_manifest.is_none() {
        ensure!(
            args.exlr8_prefill_activations == crate::shared::experts::exlr8::Exlr8PrefillActivations::A16,
            "EXLR8 options require --exlr8-manifest"
        );
    }
    let config = NativeExpertServiceConfig {
        attention: args.attention,
        library: args.native_lib,
        exl3_aot_dir: args.exl3_aot_dir,
        exl3_schedule: args.exl3_schedule,
        fitq_programs: None,
        fp8_package: args.fp8_package,
        snapshot,
        exlr8_manifest: args.exlr8_manifest,
        exlr8_prefill_activations: args.exlr8_prefill_activations,
        rank: args.rank as usize,
        world: args.world as usize,
        model_admission: None,
        selected_layers: None,
        capacity: 0,
        device_budget: args.device_budget_bytes,
        max_frame_bytes: 0,
        rdma_endpoints: 0,
        declared_world: crate::shared::spark_topology::world(args.world as usize)?,
        native_spark_roles: NativeSparkRoles::None,
        bf16_ingress: false,
        ergo_replies: None,
        fitq_slot_class: None,
        encoder,
        audio_encoder,
        sidecars,
    };
    tokio::task::spawn_blocking(move || local::run(config, &args.listen))
        .await
        .context("native local RoCE owner failed")?
}

#[derive(Clone)]
pub struct NativeExpertServiceConfig {
    pub attention: crate::cli::CoreViewArgs,
    pub encoder: Option<crate::shared::vision::worker::EncoderWorkerConfig>,
    pub audio_encoder: Option<crate::shared::vision::worker::AudioWorkerConfig>,
    pub sidecars: Option<crate::shared::qwen3_asr::SparkSidecarWorkerConfig>,
    pub library: PathBuf,
    pub exl3_aot_dir: Option<PathBuf>,
    /// Decode schedule of the EXL3 exports (`m<capacity>` or, for GB10,
    /// the GLM 5.3 Flash `m<capacity>-gb10` siblings; the same bits).
    pub exl3_schedule: crate::shared::experts::exl3::execution::Exl3Schedule,
    /// Routed prefill and decode programs sealed by coordinator admission.
    pub fitq_programs: Option<cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms>,
    /// FP8 package layout directory (default `<libdir>/fp8/fp8-<family>/tp<world>`).
    pub fp8_package: Option<PathBuf>,
    pub snapshot: PathBuf,
    pub exlr8_manifest: Option<String>,
    pub exlr8_prefill_activations: crate::shared::experts::exlr8::Exlr8PrefillActivations,
    pub rank: usize,
    pub world: usize,
    model_admission: Option<cuteafd_transport::worker_selection::ModelAdmission>,
    selected_layers: Option<Vec<usize>>,
    pub capacity: u32,
    pub device_budget: usize,
    pub max_frame_bytes: usize,
    /// Explicit selected-family connection geometry, never inferred from a different family.
    pub rdma_endpoints: usize,
    /// Physical rank world resolved before worker startup.
    pub declared_world: SparkWorld,
    /// Which native Spark TP roles this checkpoint's experts use. Set only
    /// after catalog validation, never from a CLI override.
    native_spark_roles: NativeSparkRoles,
    bf16_ingress: bool,
    /// Ergo's per-phase reply wires, resolved once from the forwarded keys when the worker
    /// opens its checkpoint (`ErgoPartialPolicy::resolve`); `None` for every other family.
    ergo_replies: Option<cuteafd_loader_ergo::families::ergo::replies::ErgoPhases>,
    /// The FITQ 2.0 slot class the coordinator chose; `None`: the one the checkpoint needs.
    fitq_slot_class: Option<cuteafd_loader_io::formats::fitq2::slots::SlotClass>,
}

/// The native Spark TP role family a checkpoint's experts select.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NativeSparkRoles {
    /// EXL3, FP8 and EXLR8 load through their own workers.
    None,
    /// Native MXFP4 W4A8 TP slices at every packaged width.
    Mxfp4,
    /// ModelOpt NVFP4 W4A4 slices (TP3/TP6 roles; TP2 keeps its own layout).
    Nvfp4,
}

impl NativeSparkRoles {
    pub(super) fn of(catalog: &OfficialV41Catalog) -> Self {
        if catalog.exl3().is_some() || catalog.fp8().is_some()
            || catalog.exlr8_codec() == Some(Exlr8Codec::Pmul1xF16K1p5) { Self::None }
        else if catalog.nvfp4().is_some() { Self::Nvfp4 } else { Self::Mxfp4 }
    }
}

/// Native FITQ 2.0 routed-expert Spark worker source.
/// Reads directly from `fitq_manifest.json` + `.fitq` shards and stages via `#1061`
/// into one `ArenaOwner::Fitq2` rank arena (`experts/spark-mount`).
pub(super) struct Fitq2SparkSource {
    pub family: &'static str,
    pub view: cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    pub geometry: cuteafd_core::ExpertGeometry,
    /// Valid routed backbone layer/sublayer IDs -> FITQ 2.0 `layer_prefix`.
    pub layer_prefixes: std::collections::BTreeMap<usize, String>,
    /// The routed exports' `bits`, which name the package: the decoder pair, or the slot class
    /// menu (#1053).
    pub tiers: Vec<usize>,
    /// The routed layout the rank's layers bind (#1053): paired, or per-layer slots.
    pub abi: cuteafd_loader_placement::formats::fitq2::Fitq2RoutedAbi,
    /// Supported Spark world counts (`1..=8`).
    pub supported_worlds: Vec<usize>,
    /// Pre-validated Qwen4 MoE catalog when `family == "qwen4_moe"`.
    pub qwen4_catalog: Option<cuteafd_loader_qwen4::families::qwen4::fitq2::Qwen4Fitq2Catalog>,
}

impl Fitq2SparkSource {
    pub(super) fn open(
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        family: &str,
    ) -> Result<Self> {
        use cuteafd_core::{ExpertActivation, ExpertGeometry};
        use cuteafd_loader_io::{
            formats::fitq2::{check_config, Kind},
            Exl3Codebook,
        };
        use cuteafd_loader_placement::{
            families::deepseek_v41::v41_exl3::{
                decoder_family, V41Exl3Projection, V41Exl3ProjectionKind,
            },
            plan::checkpoint::CoreView,
        };
        use std::collections::BTreeMap;

        let manifest = view
            .fitq2()
            .context("FITQ 2.0 Spark worker requires a FITQ 2.0 checkpoint view")?;
        ensure!(
            !view.is_mc() && view.mode() == CoreView::Original,
            "FITQ 2.0 Spark worker requires original view without MC overlays, got {}",
            view.mode().name()
        );
        let cfg_json = view.config()?;
        check_config(&cfg_json)?;

        match family {
            "qwen4_moe" => {
                let catalog =
                    cuteafd_loader_qwen4::families::qwen4::fitq2::Qwen4Fitq2Catalog::open(view)?;
                let cfg = &catalog.geometry;
                let geometry = ExpertGeometry::QWEN4_MOE;
                ensure!(
                    geometry.hidden as usize == cfg.hidden
                        && geometry.experts as usize == cfg.experts
                        && geometry.topk as usize == cfg.topk
                        && geometry.intermediate as usize == cfg.moe_intermediate
                        && geometry.layers as usize == cfg.layers,
                    "Qwen4 MoE FITQ 2.0 catalog geometry differs from ExpertGeometry::QWEN4_MOE"
                );
                let mut layer_prefixes = BTreeMap::new();
                for (name, rec) in &manifest.records {
                    if !matches!(rec.kind, Kind::Linear { .. }) {
                        continue;
                    }
                    let Some((prefix, _)) = name.split_once(".experts.") else {
                        continue;
                    };
                    if let Ok(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer)) =
                        crate::shared::experts::exl3::fitq2::parse_fitq2_layer_prefix(prefix)
                    {
                        if layer < cfg.layers {
                            if let Some(prev) = layer_prefixes.insert(layer, prefix.to_owned()) {
                                ensure!(
                                    prev == prefix,
                                    "Qwen4 MoE FITQ 2.0 layer {layer} has conflicting prefixes {prev:?} vs {prefix:?}"
                                );
                            }
                        }
                    }
                }
                ensure!(
                    layer_prefixes.len() == cfg.layers,
                    "Qwen4 MoE FITQ 2.0 manifest routed prefixes cover {} of {} layers",
                    layer_prefixes.len(),
                    cfg.layers
                );
                let tiers = catalog.routed.bits().to_vec();
                let abi = catalog.routed.abi();
                let supported_worlds =
                    cuteafd_loader_qwen4::families::qwen4::fitq2::FITQ2_SPARK_WORLDS.to_vec();
                Ok(Self {
                    family: "qwen4_moe",
                    view: view.clone(),
                    geometry,
                    layer_prefixes,
                    tiers,
                    abi,
                    supported_worlds,
                    qwen4_catalog: Some(catalog),
                })
            }
            "nemochonk" => {
                let n_layers = cfg_json
                    .get("n_layers")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok())
                    .context("NemoChonk FITQ 2.0 config missing n_layers")?;
                let moe = cfg_json
                    .get("moe")
                    .and_then(serde_json::Value::as_object)
                    .context("NemoChonk FITQ 2.0 config missing moe object")?;
                let req = |key: &str| -> Result<usize> {
                    moe.get(key)
                        .and_then(serde_json::Value::as_u64)
                        .and_then(|n| usize::try_from(n).ok())
                        .with_context(|| format!("NemoChonk FITQ 2.0 config missing moe.{key}"))
                };
                let num_experts = req("num_experts")?;
                let topk = req("num_experts_per_tok")?;
                let latent = req("expert_latent_dim")?;
                let inter = req("expert_hidden_dim")?;
                ensure!(
                    n_layers > 0 && num_experts > 0 && topk > 0 && latent > 0 && inter > 0,
                    "NemoChonk FITQ 2.0 config has invalid zero MoE geometry"
                );
                let geometry = ExpertGeometry {
                    hidden: u32::try_from(latent)?,
                    experts: u32::try_from(num_experts)?,
                    topk: u32::try_from(topk)?,
                    intermediate: u32::try_from(inter)?,
                    layers: u32::try_from(n_layers)?,
                    activation: ExpertActivation::ClampedRelu2,
                };
                ensure!(
                    geometry.same_shape(&ExpertGeometry::NEMOCHONK_NANO)
                        || geometry.same_shape(&ExpertGeometry::NEMOCHONK_FLASH),
                    "NemoChonk FITQ 2.0 Spark worker requires Nano or Flash geometry, got {geometry:?}"
                );
                let mut layer_prefixes = BTreeMap::new();
                let mut counts_by_sub: BTreeMap<usize, usize> = BTreeMap::new();
                let mut projections = BTreeMap::new();
                for (name, rec) in &manifest.records {
                    let Some(rest) = name.strip_prefix("layers.") else {
                        continue;
                    };
                    let Some((sub_str, tail)) = rest.split_once(".experts.") else {
                        continue;
                    };
                    let sub: usize = sub_str.parse().with_context(|| {
                        format!("NemoChonk FITQ 2.0 invalid routed sublayer in {name:?}")
                    })?;
                    ensure!(
                        sub < n_layers,
                        "NemoChonk FITQ 2.0 routed sublayer {sub} >= n_layers {n_layers}"
                    );
                    let Some((exp_str, leaf)) = tail.split_once('.') else {
                        anyhow::bail!("NemoChonk FITQ 2.0 malformed routed tensor name {name:?}");
                    };
                    let exp: usize = exp_str.parse().with_context(|| {
                        format!("NemoChonk FITQ 2.0 invalid expert index in {name:?}")
                    })?;
                    ensure!(
                        exp < num_experts,
                        "NemoChonk FITQ 2.0 routed expert {exp} >= num_experts {num_experts}"
                    );
                    let (kind, out_f, in_f) = match leaf {
                        "w1.weight" => (V41Exl3ProjectionKind::Up, inter, latent),
                        "w2.weight" => (V41Exl3ProjectionKind::Down, latent, inter),
                        other => anyhow::bail!(
                            "NemoChonk FITQ 2.0 unexpected routed projection leaf {other:?} in {name:?}"
                        ),
                    };
                    let Kind::Linear { marker, .. } = rec.kind else {
                        anyhow::bail!(
                            "{name}: NemoChonk FITQ 2.0 routed expert forbids non-linear storage {:?}",
                            rec.kind
                        );
                    };
                    ensure!(
                        rec.shape == [out_f, in_f],
                        "{name}: NemoChonk FITQ 2.0 routed shape {:?} != [{out_f}, {in_f}]",
                        rec.shape
                    );
                    let bits = marker as usize;
                    ensure!(
                        Exl3Codebook::FitqF32.supports_routed_code(bits),
                        "{name}: unsupported NemoChonk FITQ 2.0 routed marker {marker}"
                    );
                    layer_prefixes.insert(sub, format!("layers.{sub}"));
                    *counts_by_sub.entry(sub).or_default() += 1;
                    let stem = name.strip_suffix(".weight").unwrap_or(name).to_owned();
                    projections.insert(
                        stem.clone(),
                        V41Exl3Projection {
                            name: stem,
                            kind,
                            codebook: Exl3Codebook::FitqF32,
                            bits,
                            input_features: in_f,
                            output_features: out_f,
                        },
                    );
                }
                ensure!(
                    !layer_prefixes.is_empty(),
                    "NemoChonk FITQ 2.0 manifest contains zero routed MoE sublayers"
                );
                let expected_per_sub = num_experts
                    .checked_mul(2)
                    .context("NemoChonk FITQ 2.0 expert projection count overflow")?;
                for (&sub, &count) in &counts_by_sub {
                    ensure!(
                        count == expected_per_sub,
                        "NemoChonk FITQ 2.0 sublayer {sub} has {count} routed projections, expected {expected_per_sub}"
                    );
                }
                let programs = cuteafd_loader_placement::formats::fitq2::fitq2_shared_routed_programs(view, false, || {
                    decoder_family(&projections)
                })?
                .for_family("nemochonk")?;
                let (tiers, abi) = (programs.bits().to_vec(), programs.abi());
                let h128_blocks = inter / 128;
                let supported_worlds: Vec<usize> = (1..=8)
                    .filter(|&w| h128_blocks > 0 && h128_blocks % w == 0)
                    .collect();
                ensure!(
                    !supported_worlds.is_empty(),
                    "NemoChonk FITQ 2.0 intermediate {inter} has no even H128 Spark world"
                );
                Ok(Self {
                    family: "nemochonk",
                    view: view.clone(),
                    geometry,
                    layer_prefixes,
                    tiers,
                    abi,
                    supported_worlds,
                    qwen4_catalog: None,
                })
            }
            "glm5_flash" => {
                let cfg = cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig::from_hf(
                    &cfg_json,
                )?;
                glmf_fitq2::validate_geometry(&cfg)?;
                let programs =
                    cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::routed_programs(
                        view,
                    )?
                    .context("GLM Flash FITQ 2.0 manifest contains zero routed backbone layers")?;
                let mut layer_prefixes = BTreeMap::new();
                for (layer, &is_dense) in cfg.dense.iter().enumerate() {
                    if is_dense {
                        continue;
                    }
                    let short = format!("model.layers.{layer}.mlp");
                    let long = format!("model.language_model.layers.{layer}.mlp");
                    let mut names = [short, long].into_iter().filter(|name| {
                        let prefix = format!("{name}.experts.");
                        manifest
                            .records
                            .range(prefix.clone()..)
                            .next()
                            .is_some_and(|(key, _)| key.starts_with(&prefix))
                    });
                    let prefix = names.next().with_context(|| {
                        format!("GLM Flash FITQ 2.0 routed layer {layer} missing from manifest")
                    })?;
                    ensure!(
                        names.next().is_none(),
                        "GLM Flash FITQ 2.0 routed layer {layer} has conflicting prefixes"
                    );
                    layer_prefixes.insert(layer, prefix);
                }
                ensure!(
                    !layer_prefixes.is_empty(),
                    "GLM Flash FITQ 2.0 config declares zero routed layers"
                );
                Ok(Self {
                    family: "glm5_flash",
                    view: view.clone(),
                    geometry: ExpertGeometry::GLM5_FLASH,
                    layer_prefixes,
                    tiers: programs.bits().to_vec(),
                    abi: programs.abi(),
                    supported_worlds: vec![1, 2, 4, 8],
                    qwen4_catalog: None,
                })
            }
            "hy4_flash" => {
                use cuteafd_loader_hy4::families::hy4_flash::fitq2::{routed, Catalog};
                let catalog = Catalog::open(view)?;
                let programs = catalog.routed_programs()?;
                Ok(Self {
                    family: "hy4_flash",
                    view: view.clone(),
                    geometry: routed::GEOMETRY,
                    layer_prefixes: catalog.experts.keys().map(|&layer| (layer, format!("model.layers.{layer}.mlp"))).collect(),
                    tiers: programs.bits().to_vec(),
                    abi: programs.abi(),
                    supported_worlds: routed::SPARK_WORLDS.to_vec(),
                    qwen4_catalog: None,
                })
            }
            "glm54" => {
                use cuteafd_loader_glm54::families::glm54::{catalog::routed_prefix, routed, Catalog};
                let catalog = Catalog::open(view)?;
                let programs = catalog.routed_programs(view)?.for_family("glm54")?;
                Ok(Self {
                    family: "glm54",
                    view: view.clone(),
                    geometry: routed::GEOMETRY,
                    layer_prefixes: (0..catalog.cfg.layers).filter(|&layer| catalog.cfg.is_moe(layer))
                        .map(|layer| (layer, routed_prefix(layer))).collect(),
                    tiers: programs.bits().to_vec(),
                    abi: programs.abi(),
                    supported_worlds: routed::SPARK_WORLDS.to_vec(),
                    qwen4_catalog: None,
                })
            }
            "ling33" => {
                use cuteafd_loader_ling33::families::ling33::{catalog::{routed_prefix, Catalog}, routed};
                let catalog = Catalog::open(view)?;
                let layers = catalog.cfg.routed_layers();
                // `packages` and `clamp10_package_directory` divide the layers at 64.
                for &layer in &layers {
                    let expected = if layer < 64 { ExpertGeometry::LING33_UNCLAMPED } else { ExpertGeometry::LING33_CLAMP10 };
                    ensure!(catalog.cfg.geometry(layer) == Some(expected), "Ling-3.3-flash layer {layer} does not run {expected:?}");
                }
                let programs = catalog.routed_programs(view)?;
                Ok(Self {
                    family: "ling33",
                    view: view.clone(),
                    geometry: routed::GEOMETRY,
                    layer_prefixes: layers.into_iter().map(|layer| (layer, routed_prefix(layer))).collect(),
                    tiers: programs.bits().to_vec(),
                    abi: programs.abi(),
                    supported_worlds: routed::SPARK_WORLDS.to_vec(),
                    qwen4_catalog: None,
                })
            }
            other => anyhow::bail!(
                "native FITQ 2.0 Spark expert worker does not support family {other:?} \
                 (supported: glm5_flash, glm54, hy4_flash, ling33, qwen4_moe, nemochonk)"
            ),
        }
    }

    /// `(ep_groups, routed_tp)` split for `world` Spark ranks.
    pub(super) fn ep_tp(&self, world: usize) -> Result<(usize, usize)> {
        if self.family == "ling33" {
            return match world {
                1 => Ok((1, 1)),
                2 => Ok((1, 2)),
                4 => Ok((2, 2)),
                6 => anyhow::bail!(
                    "ling33 native FITQ 2.0 Spark worker does not support world=6 \
                     (1280 % 6 != 0 && 512 % 6 != 0); use 2 Sparks (EP1xTP2) or 4 Sparks (EP2xTP2)"
                ),
                _ => anyhow::bail!(
                    "ling33 native FITQ 2.0 Spark worker does not support world={world} \
                     (supported: {:?}); use 2 Sparks (EP1xTP2) or 4 Sparks (EP2xTP2)",
                    self.supported_worlds
                ),
            };
        }
        ensure!(
            self.supported_worlds.contains(&world),
            "{} native FITQ 2.0 Spark worker does not support world={world} (supported: {:?})",
            self.family,
            self.supported_worlds
        );
        if self.family == "qwen4_moe" && world == 8 {
            Ok((2, 4))
        } else {
            Ok((1, world))
        }
    }

    /// Take the slot class the coordinator chose for every rank. This rank runs that one or none.
    fn admit_slot_class(&self, config: &mut NativeExpertServiceConfig,
        class: Option<cuteafd_loader_io::formats::fitq2::slots::SlotClass>) -> Result<()> {
        config.fitq_slot_class = class;
        let Some(class) = class else { return Ok(()) };
        ensure!(self.abi == cuteafd_loader_placement::formats::fitq2::Fitq2RoutedAbi::Slots
            && self.tiers.iter().all(|code| class.menu().contains(code)),
            "FITQ 2.0 slot class {}, which the coordinator chose, does not decode this checkpoint", class.name());
        let packages = self.packages(config)?;
        // Without a selection the rank holds every layer, so every package.
        let held: Vec<&cuteafd_core::ExpertPackage> = match config.selected_layers.as_deref() {
            Some(layers) => cuteafd_core::ExpertPackage::held(&packages, layers).into_iter().map(|(entry, _)| entry).collect(),
            None => packages.iter().collect(),
        };
        for entry in held {
            ensure!(entry.package.is_dir(), "the coordinator runs the experts with FITQ 2.0 slot class {}, and this Spark's build \
                has no such programs: {} is missing", class.name(), entry.package.display());
        }
        Ok(())
    }

    fn package_directory_for_family(
        &self,
        config: &NativeExpertServiceConfig,
        pkg_family: &str,
    ) -> PathBuf {
        let pkg = crate::shared::experts::exl3::package_name_for(
            pkg_family,
            config.fitq_slot_class.map_or(&self.tiers, |class| class.menu()),
            cuteafd_loader_io::Exl3Codebook::FitqF32,
        );
        let layout = format!("tp{}-rank{}", config.world, config.rank);
        crate::shared::experts::exl3::aot_package_layout(
            config.library.parent().unwrap_or(std::path::Path::new(".")),
            &pkg,
            &layout,
        )
    }

    /// Secondary `ling33_clamp10` package directory for Ling-3.3-flash layers `64..72`
    /// (`silu_post_clamp(10.0)`), when using installed packages beside `config.library`.
    #[cfg(test)]
    pub(super) fn clamp10_package_directory(
        &self,
        config: &NativeExpertServiceConfig,
    ) -> Option<Result<PathBuf>> {
        (self.family == "ling33" && config.exl3_aot_dir.is_none())
            .then(|| Ok(self.package_directory_for_family(config, "ling33_clamp10")))
    }

    /// Resolve this rank's local SM121 FITQ 2.0 package layout directory (`tp{world}-rank{rank}`).
    pub(super) fn package_directory(&self, config: &NativeExpertServiceConfig) -> Result<PathBuf> {
        if let Some(dir) = &config.exl3_aot_dir {
            return Ok(dir.clone());
        }
        let pkg_family = if self.family == "ling33" {
            "ling33_unclamped"
        } else {
            self.geometry.family().with_context(|| {
                format!(
                    "{} FITQ 2.0 geometry {:?} has no registered EXL3 package family",
                    self.family, self.geometry
                )
            })?
        };
        Ok(self.package_directory_for_family(config, pkg_family))
    }

    /// The deployment's full list of [`cuteafd_core::ExpertPackage`] entries for this rank
    /// (1 entry for single-activation families; `[Unclamped(L4..63), Clamp10(L64..71)]` for Ling-3.3).
    pub(super) fn packages(
        &self,
        config: &NativeExpertServiceConfig,
    ) -> Result<Vec<cuteafd_core::ExpertPackage>> {
        use cuteafd_core::{ExpertGeometry, ExpertPackage};
        if self.family == "ling33" {
            let unclamped_dir = self.package_directory(config)?;
            let clamp10_dir = match &config.exl3_aot_dir {
                None => self.package_directory_for_family(config, "ling33_clamp10"),
                Some(dir) => {
                    // If `--exl3-aot-dir` points inside a `ling33_unclamped` package tree, resolve the
                    // sibling `ling33_clamp10` layout; otherwise keep `dir` so any active clamp10 layer
                    // fails closed on activation mismatch.
                    let sibling = dir.parent().and_then(|pkg| {
                        let name = pkg.file_name()?.to_str()?;
                        let layout = dir.file_name()?;
                        name.strip_prefix("ling33_unclamped").map(|suffix| {
                            pkg.with_file_name(format!("ling33_clamp10{suffix}")).join(layout)
                        })
                    });
                    sibling.unwrap_or_else(|| dir.clone())
                }
            };
            let unclamped_layers: Vec<usize> = self
                .layer_prefixes
                .keys()
                .copied()
                .filter(|&layer| layer < 64)
                .collect();
            let clamp10_layers: Vec<usize> = self
                .layer_prefixes
                .keys()
                .copied()
                .filter(|&layer| layer >= 64)
                .collect();
            let entries = vec![
                ExpertPackage {
                    geometry: ExpertGeometry::LING33_UNCLAMPED,
                    package: unclamped_dir,
                    layers: unclamped_layers,
                },
                ExpertPackage {
                    geometry: ExpertGeometry::LING33_CLAMP10,
                    package: clamp10_dir,
                    layers: clamp10_layers,
                },
            ];
            ExpertPackage::check(&entries)?;
            return Ok(entries);
        }
        let entries = vec![ExpertPackage {
            geometry: self.geometry,
            package: self.package_directory(config)?,
            layers: self.layer_prefixes.keys().copied().collect(),
        }];
        ExpertPackage::check(&entries)?;
        Ok(entries)
    }

    /// Validate every active entry in `packages` covering `selected_layers` against SM121 `[12, 1]`,
    /// Option-C `fitq2_routed_layout`, `fitq_abi == 1`, output dtype, and per-entry activation/limit,
    /// returning the single consistent `ExpertTileOrder`.
    pub(super) fn validate_packages_and_tile_order(
        &self,
        config: &NativeExpertServiceConfig,
        packages: &[cuteafd_core::ExpertPackage],
        selected_layers: &[usize],
    ) -> Result<cuteafd_loader_placement::formats::fitq2::ExpertTileOrder> {
        cuteafd_core::ExpertPackage::check_cover(packages, selected_layers)?;
        let mut order: Option<cuteafd_loader_placement::formats::fitq2::ExpertTileOrder> = None;
        for (entry, _) in cuteafd_core::ExpertPackage::held(packages, selected_layers) {
            // Both of a deployment's packages have one geometry key: name the directory and the activation.
            let entry_order = self.validate_directory_for_geometry(config, &entry.package, entry.geometry)
                .with_context(|| format!("expert package {} ({:?})", entry.package.display(), entry.geometry.activation))?;
            if let Some(prev) = order {
                ensure!(
                    prev == entry_order,
                    "{} Spark rank {} package {} tile order {entry_order:?} disagrees with {prev:?}",
                    self.family,
                    config.rank,
                    entry.package.display()
                );
            } else {
                order = Some(entry_order);
            }
        }
        order.context("FITQ 2.0 Spark worker had no active expert package for selected layers")
    }

    /// Validate every required capacity manifest inside `directory` against SM121 `[12, 1]`,
    /// Option-C `fitq2_routed_layout`, `fitq_abi == 1`, `output_dtype == "bf16"`, and
    /// no row-addressed segments, returning the single consistent `ExpertTileOrder`.
    /// For `ling33`, validates both `ling33_unclamped` (`L4..63`) and `ling33_clamp10` (`L64..71`).
    #[cfg(test)]
    pub(super) fn validate_package_and_tile_order(
        &self,
        config: &NativeExpertServiceConfig,
        directory: &std::path::Path,
    ) -> Result<cuteafd_loader_placement::formats::fitq2::ExpertTileOrder> {
        let order = self.validate_directory_for_geometry(config, directory, self.geometry)?;
        if let Some(clamp_dir) = self.clamp10_package_directory(config).transpose()? {
            let clamp_order = self.validate_directory_for_geometry(
                config,
                &clamp_dir,
                cuteafd_core::ExpertGeometry::LING33_CLAMP10,
            )?;
            ensure!(
                clamp_order == order,
                "Ling-3.3-flash Spark rank {} clamp10 tile order {clamp_order:?} disagrees with unclamped {order:?}",
                config.rank
            );
        }
        Ok(order)
    }

    fn validate_directory_for_geometry(
        &self,
        config: &NativeExpertServiceConfig,
        directory: &std::path::Path,
        geometry: cuteafd_core::ExpertGeometry,
    ) -> Result<cuteafd_loader_placement::formats::fitq2::ExpertTileOrder> {
        use crate::shared::experts::exl3::{
            execution::{Exl3Epilogue, Exl3Execution, Exl3RowPolicy},
            worker::Exl3Worker,
        };
        use cuteafd_loader_io::Exl3Codebook;
        use cuteafd_loader_placement::{
            formats::fitq2::ExpertTileOrder, placement::rtx_onboard::routed_capacity_manifest,
        };

        let (ep_groups, routed_tp) = self.ep_tp(config.world)?;
        let exports = config.exl3_exports(Exl3Codebook::FitqF32)?;
        let programs = config.fitq_programs.context("FITQ 2.0 Spark worker requires coordinator-sealed FITQ routed program policy")?;
        ensure!(
            Exl3Worker::segments_directory(directory, Exl3Epilogue::Sum, exports.prefill).is_none(),
            "FITQ 2.0 Spark rank {} package {} contains unsupported row-addressed segments; \
             native Option-C FITQ 2.0 supports non-segment programs only",
            config.rank,
            directory.display()
        );
        let expected_output = if geometry.fp32_combined_reply() {
            "fp32"
        } else {
            "bf16"
        };
        let row_policy = Exl3RowPolicy::for_geometry(geometry);
        let caps = programs.capacities(row_policy, config.capacity as usize)?;
        ensure!(
            !caps.is_empty(),
            "FITQ 2.0 Spark worker resolved zero capacities for capacity={}",
            config.capacity
        );

        let codes = if programs.decode.routed() {
            cuteafd_loader_placement::formats::fitq2::fitq2_layer_codes(&self.view)?
        } else {
            Default::default()
        };
        let mut tile_order: Option<ExpertTileOrder> = None;
        for cap in caps {
            let meta = routed_capacity_manifest(directory, Exl3Codebook::FitqF32, cap, programs)?;
            programs.check_codes(cap, &meta, codes.values().flatten().copied())?;
            let order = match meta.get("fitq2_routed_layout").and_then(serde_json::Value::as_str) {
                Some("option_c_input_major") => ExpertTileOrder::InputMajor,
                Some("option_c_n64_major") => ExpertTileOrder::N64Major,
                other => anyhow::bail!(
                    "FITQ 2.0 Spark rank {} m{cap} requires Option-C fitq2_routed_layout \
                     (\"option_c_input_major\" or \"option_c_n64_major\"), got {other:?}",
                    config.rank
                ),
            };
            if self.family == "glm5_flash" {
                ensure!(
                    order == ExpertTileOrder::InputMajor,
                    "GLM Flash FITQ 2.0 Spark rank {} m{cap} requires option_c_input_major, got {order:?}",
                    config.rank
                );
            }
            if let Some(prev) = tile_order {
                ensure!(
                    prev == order,
                    "FITQ 2.0 Spark rank {} m{cap} Option-C tile order {order:?} disagrees with {prev:?}",
                    config.rank
                );
            } else {
                tile_order = Some(order);
            }
            Exl3Execution::validate_fitq2_manifest(
                &meta,
                geometry,
                cap,
                routed_tp,
                ep_groups,
                order,
                [12, 1],
            )?;
            ensure!(
                meta.get("output_dtype").and_then(serde_json::Value::as_str)
                    == Some(expected_output),
                "FITQ 2.0 Spark rank {} m{cap} output_dtype={:?}; expected {expected_output:?}",
                config.rank,
                meta.get("output_dtype")
            );
        }
        tile_order.context("FITQ 2.0 Spark package resolved no tile order")
    }

    /// Build `#1061` [`RoutedLayerStaging`] descriptors and validated [`Fitq2RankPlan`]
    /// (`other_bytes == 0`) for this worker's selected layers.
    pub(super) fn plan_rank_staging(
        &self,
        config: &NativeExpertServiceConfig,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    ) -> Result<(
        Vec<(usize, cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging)>,
        crate::shared::memory::push_exl3::Fitq2RankPlan,
    )> {
        let programs = config.fitq_programs.context("FITQ 2.0 Spark worker requires coordinator-sealed FITQ routed program policy")?;
        let layers = config.resident_layers(self.geometry.layers as usize)?;
        self.stage_rank(&layers, config.world, config.rank, config.device_budget, programs, tile_order)
    }

    fn stage_rank(
        &self,
        layers: &[usize],
        world: usize,
        rank: usize,
        admitted: usize,
        programs: cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    ) -> Result<(
        Vec<(usize, cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging)>,
        crate::shared::memory::push_exl3::Fitq2RankPlan,
    )> {
        let (ep_groups, routed_tp) = self.ep_tp(world)?;
        ensure!(rank < world, "FITQ Spark rank outside world");
        let ep_rank = rank / routed_tp;
        let tp_rank = rank % routed_tp;
        let a8 = programs.staging_policy().routed();
        ensure!(
            !layers.is_empty(),
            "FITQ 2.0 Spark worker has no selected layers to stage"
        );
        let mut owned_plans = Vec::with_capacity(layers.len());
        for &layer in layers {
            let prefix = self.layer_prefixes.get(&layer).with_context(|| {
                format!(
                    "{} FITQ 2.0 Spark worker selected non-routed layer {layer}",
                    self.family
                )
            })?;
            let staged = if let Some(catalog) = &self.qwen4_catalog {
                let width = self.geometry.intermediate as usize / routed_tp;
                let expert_count = self.geometry.experts as usize / ep_groups;
                let part = cuteafd_loader_qwen4::families::qwen4::fitq2::Qwen4Fitq2RankPartition {
                    rank,
                    ep_world: ep_groups,
                    ep_rank,
                    tp_world: routed_tp,
                    tp_rank,
                    width,
                    intermediate_start: tp_rank * width,
                    expert_count,
                    expert_start: ep_rank * expert_count,
                    layout_name: format!("tp{}-rank{}", world, rank),
                };
                cuteafd_loader_qwen4::families::qwen4::fitq2::plan_qwen4_routed_layer_staging(
                    &self.view, catalog, layer, &part, true, a8, tile_order,
                )?
            } else {
                cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging_abi(
                    &self.view,
                    prefix,
                    routed_tp,
                    tp_rank,
                    ep_groups,
                    ep_rank,
                    true,
                    a8,
                    tile_order,
                    self.abi,
                )?
            };
            owned_plans.push((layer, staged));
        }
        let plan_refs: Vec<(usize, &_)> = owned_plans.iter().map(|(l, p)| (*l, p)).collect();
        let rank_plan = crate::shared::memory::push_exl3::Fitq2RankPlan::new(
            &plan_refs,
            world,
            rank,
            self.geometry.experts as usize,
            admitted,
        )?;
        Ok((owned_plans, rank_plan))
    }
}

/// Where a Spark worker reads its routed experts from.
pub(super) enum Experts {
    /// Every catalog-backed format: EXL3, FP8, EXLR8 and native MXFP4/NVFP4.
    Catalog(OfficialV41Catalog),
    /// Qwen4 MoE's own unit-major FP8 inventory. It has no expert catalog.
    Qwen4Moe(cuteafd_loader_qwen4::placement::families::qwen4::moe_experts::mount::ExpertSources),
    /// Native FITQ 2.0 checkpoints (`fitq_manifest.json` + `.fitq` shards, GLM Flash, Qwen4 MoE & NemoChonk).
    Fitq2(Fitq2SparkSource),
}

impl Experts {
    /// The detected family selects the source; native FITQ 2.0 reads `fitq_manifest.json`
    /// directly, while official Qwen4 MoE FP8 opens its unit-major inventory (its MC EXL3
    /// quants read their catalog, #614).
    fn open(config: &NativeExpertServiceConfig, view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        family: &str) -> Result<Self> {
        if view.fitq2().is_some() {
            return Ok(Self::Fitq2(Fitq2SparkSource::open(view, family)?));
        }
        let mut catalog = match family {
            "qwen4_moe" if cuteafd_loader_qwen4::families::qwen4::moe_fp8::Qwen4MoeFp8::publication(&view.config()?)?
                == cuteafd_loader_qwen4::families::qwen4::moe_fp8::Publication::Exl3 =>
                cuteafd_loader::read_expert_catalog_view(view)?,
            "qwen4_moe" => {
                let sources = cuteafd_loader_qwen4::placement::families::qwen4::moe_experts::mount::ExpertSources::open(
                    &config.snapshot)?;
                let cfg = &sources.inventory().geometry;
                let geometry = cuteafd_core::ExpertGeometry::QWEN4_MOE;
                ensure!(geometry.hidden as usize == cfg.hidden && geometry.experts as usize == cfg.experts
                    && geometry.topk as usize == cfg.topk && geometry.intermediate as usize == cfg.moe_intermediate
                    && geometry.layers as usize == cfg.layers,
                    "Qwen4 MoE inventory differs from the Qwen4 MoE expert geometry");
                return Ok(Self::Qwen4Moe(sources));
            }
            "deepseek_v41" => cuteafd_loader_placement::read_official_v41_spark_catalog(&config.snapshot, config.rank, config.world)?,
            "ergo" => cuteafd_loader_ergo::plan::families::ergo::read_ergo_spark_catalog_view(view, config.rank, config.world)?,
            _ => cuteafd_loader::read_expert_catalog_view(view)?,
        };
        cuteafd_loader::expert_catalog_dispatch::select_catalog_draft(&mut catalog, cuteafd_loader_plan::plan::spec::DraftOwnership::None)?;
        Ok(Self::Catalog(catalog))
    }

    fn catalog(&self) -> Option<&OfficialV41Catalog> {
        match self {
            Self::Catalog(catalog) => Some(catalog),
            Self::Qwen4Moe(_) | Self::Fitq2(_) => None,
        }
    }

    fn geometry(&self) -> Result<cuteafd_core::ExpertGeometry> {
        match self {
            Self::Catalog(catalog) => catalog.routed_experts().geometry(),
            Self::Qwen4Moe(_) => Ok(cuteafd_core::ExpertGeometry::QWEN4_MOE),
            Self::Fitq2(source) => Ok(source.geometry),
        }
    }

    /// The launched wire world this checkpoint's Spark experts can serve.
    fn require_wire(&self, world: SparkWorld) -> Result<()> {
        match self {
            Self::Catalog(catalog) => crate::shared::spark_topology::require_wire(world, catalog),
            // Every rank derives its own unit map (`ExpertHome::Spark`, 1..=8 ranks).
            Self::Qwen4Moe(_) => {
                ensure!((1..=8).contains(&world.topology().world_size()), "Qwen4 MoE Spark experts need 1..=8 ranks");
                Ok(())
            }
            Self::Fitq2(source) => {
                let size = world.topology().world_size();
                let _ = source.ep_tp(size)?;
                Ok(())
            }
        }
    }

    fn native_spark_roles(&self) -> NativeSparkRoles {
        self.catalog().map_or(NativeSparkRoles::None, NativeSparkRoles::of)
    }

    fn epilogue(&self) -> crate::shared::experts::exl3::execution::Exl3Epilogue {
        self.catalog().map_or(crate::shared::experts::exl3::execution::Exl3Epilogue::Sum,
            crate::shared::experts::exl3::execution::Exl3Epilogue::for_catalog)
    }

    /// Install the coordinator's selection: routed bounds and the launched topology.
    fn admit_selection(&self, config: &mut NativeExpertServiceConfig,
        selection: &cuteafd_transport::worker_selection::WorkerSelection) -> Result<()> {
        ensure!(matches!(self, Self::Fitq2(_)) || !selection.fitq_programs().is_some_and(|p| p.decode.routed()),
            "Spark INT8 decode requires a native FITQ 2.0 checkpoint");
        match self {
            Self::Catalog(catalog) => local::admit_worker_selection(config, selection, catalog),
            Self::Qwen4Moe(sources) => {
                local::apply_worker_selection(config, selection, 0, sources.inventory().geometry.layers)?;
                let world = config.spark_world()?;
                self.require_wire(world)?;
                ensure!(config.world == world.topology().world_size() && config.rank < config.world,
                    "Spark worker rank/world differs from its declared topology");
                ensure!(config.exlr8_prefill_activations == crate::shared::experts::exlr8::Exlr8PrefillActivations::A16,
                    "EXLR8 prefill activations require an EXLR8 checkpoint");
                Ok(())
            }
            Self::Fitq2(source) => {
                let layers = selection.layers();
                for &layer in &layers {
                    ensure!(
                        source.layer_prefixes.contains_key(&layer),
                        "{} FITQ 2.0 Spark worker selection layer {layer} is not a routed backbone layer",
                        source.family
                    );
                }
                if !layers.is_empty() {
                    let programs = selection.fitq_programs().context(
                        "FITQ 2.0 Spark selection must seal FITQ routed program policy",
                    )?;
                    ensure!(!programs.prefill.routed() || source.family != "nemochonk",
                        "NemoChonk native FITQ 2.0 routed prefill runs A16 only; refusing A8 prefill");
                    crate::shared::experts::exl3::fitq2::check_spark_decode_tiers(
                        source.abi, &source.view, programs, source.tiers.iter().copied(),
                    )?;
                    if programs.staging_policy().routed() {
                        source
                            .view
                            .fitq2()
                            .context("FITQ 2.0 manifest missing")?
                            .a8
                            .require_a8()
                            .context("FITQ 2.0 Spark INT8 rejected by checkpoint manifest")?;
                    }
                }
                local::apply_worker_selection(
                    config,
                    selection,
                    0,
                    source.geometry.layers as usize,
                )?;
                let world = config.spark_world()?;
                self.require_wire(world)?;
                ensure!(
                    config.world == world.topology().world_size() && config.rank < config.world,
                    "Spark worker rank/world differs from its declared topology"
                );
                source.admit_slot_class(config, selection.fitq_slot_class())?;
                ensure!(
                    config.exlr8_manifest.is_none()
                        && config.exlr8_prefill_activations
                            == crate::shared::experts::exlr8::Exlr8PrefillActivations::A16,
                    "FITQ 2.0 Spark worker forbids EXLR8 options"
                );
                Ok(())
            }
        }
    }
}

/// The loader that lands a rank's weights. Push and mount are alternatives:
/// push charges its registered ring and validation scratch at load, mount its
/// staging; both then serve with the identical execution owners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoadPath { Mount, Push }

impl LoadPath {
    fn name(self) -> &'static str {
        match self { Self::Mount => "mount", Self::Push => "push" }
    }
}

/// The one live worker admission every loader runs before it allocates: the
/// load peak of the path taken and the serve peak both fit allocatable memory.
/// Returns the sampled allocatable bytes.
fn admit_worker_peak(library: &NativeLibrary, rank: usize, path: LoadPath, load_peak: usize,
    serve_peak: usize) -> Result<usize> {
    let available = library.cuda_allocatable_memory_info()
        .context("query worker allocatable memory for admission")?.0;
    check_worker_peaks(rank, path, load_peak, serve_peak, available)?;
    Ok(available)
}

fn check_worker_peaks(rank: usize, path: LoadPath, load_peak: usize, serve_peak: usize,
    available: usize) -> Result<()> {
    tracing::info!(rank, path = path.name(), available_bytes = available, load_peak_bytes = load_peak,
        serve_peak_bytes = serve_peak, load_margin_bytes = available as i128 - load_peak as i128,
        serve_margin_bytes = available as i128 - serve_peak as i128,
        "Spark worker live admission margins");
    ensure!(load_peak <= available && serve_peak <= available,
        "Spark worker {} needs {load_peak} bytes at load / {serve_peak} at serve but only {available} bytes are available",
        path.name());
    Ok(())
}

fn load_pmul1x<'a>(library: &'a NativeLibrary, catalog: &OfficialV41Catalog, config: &NativeExpertServiceConfig,
    layers: &[usize], programs: &cuteafd_ffi::pmul1x::RolePrograms, push: Option<&mut std::net::TcpStream>)
    -> Result<(backend::Weights<'a>, usize)> {
    use super::pmul1x::weights::PmulWeights;
    let source = catalog.pmul1x().context("expected selected Kimi PMUL1x source catalog")?;
    use cuteafd_loader_kimi_k3::families::kimi_k3::pmul;
    let required = pmul::uses_push(catalog.snapshot())?;
    ensure!(!required || push.is_some(), "PMUL SparkNest weights require a coordinated push transaction");
    let rank = pmul::spark_rank_source(source, programs, layers, config.world, config.rank, required)?;
    let resident = rank.images.iter().try_fold(0usize, |sum, &bytes| sum.checked_add(usize::try_from(bytes)?)
        .context("PMUL Spark weights overflow"))?;
    let source_owners = rank.suffixes.first().context("missing PMUL source census")?;
    let resident = resident.checked_add(usize::try_from(source_owners.arena_padding)?)
        .context("PMUL physical backing overflow")?;
    let unit_limit = rank.unit_limit;
    ensure!(unit_limit > 0, "PMUL Spark rank has no selected layers");
    let model = config.model_admission.as_ref().context("PMUL Spark worker requires coordinator admission")?;
    model.validate_pmul1x()?;
    let owners = model.executions.workspace_bytes(|extent|
        cuteafd_loader_kimi_k3::families::kimi_k3::spark::pmul_owner_bytes(extent, unit_limit))?
        .context("PMUL Spark execution workspace overflow")?;
    let workspace = usize::try_from(owners.total().context("PMUL Spark workspace sum overflow")?)?;
    let remaining = config.device_budget.checked_sub(resident).context("PMUL Spark arena exceeds budget")?;
    let ready = workspace.checked_add(usize::try_from(source_owners.metadata)?)
        .context("PMUL Spark ready metadata overflow")?;
    let peak = spark_admission_budget(config, resident, 0, 0, usize::try_from(source_owners.load_peak)?, ready)?;
    ensure!(peak.load_peak <= config.device_budget && peak.serve_peak <= config.device_budget,
        "PMUL needs {} load and {} serve bytes, available {}", peak.load_peak, peak.serve_peak, config.device_budget);
    let load_path = if required { LoadPath::Push } else { LoadPath::Mount };
    admit_worker_peak(library, config.rank, load_path, peak.load_peak, peak.serve_peak)?;
    if let Some(stream) = push {
        if let Some(weights) = push_pmul1x::load(library, config, source, programs, layers, resident, &peak, stream)? {
            ensure!(required, "PMUL worker namespace changed after source admission");
            return Ok((backend::Weights::Pmul1x(weights), remaining));
        }
        ensure!(!required, "PMUL SparkNest transaction did not deliver weights");
    }
    let weights = PmulWeights::mount(library, library.cuda_get_device()?, source, layers, config.world, config.rank, programs)?;
    Ok((backend::Weights::Pmul1x(weights), remaining))
}

fn load_weights<'a>(
    library: &'a NativeLibrary,
    catalog: &OfficialV41Catalog,
    config: &NativeExpertServiceConfig,
    modules: &mut modules::WarmModules<'a>,
    push: Option<&mut std::net::TcpStream>,
) -> Result<(backend::Weights<'a>, usize)> {
    let layers = config.resident_layers(catalog.routed_experts().layers)?;
    let first = catalog.routed_experts().first_layer;
    ensure!(layers.iter().all(|&layer| layer >= first),
        "coordinator selected experts before this checkpoint's routed boundary {first}");
    validate_topology(config, catalog)?;
    // Release metadata temporaries after the final topology recheck, before admission.
    cuteafd_ffi::trim_startup_metadata();
    match catalog.exlr8_codec() {
        Some(Exlr8Codec::E4m3V2) => return exlr8::load(library, catalog, config, modules.exlr8()?, push),
        Some(Exlr8Codec::Pmul1xF16K1p5) => return load_pmul1x(library, catalog, config, &layers,
            modules.pmul1x()?.pmul1x_role(cuteafd_ffi::pmul1x::Role::Spark)?, push),
        None => (),
    }
    if catalog.exl3().is_some() { return backend::load_exl3(library, catalog, config, modules, push); }
    if ergo_mxfp4::is_checkpoint(catalog)? { return ergo_mxfp4::load(library, catalog, config, push); }
    if catalog.fp8().is_some() { return backend::load_fp8(library, catalog, config, modules.take_fp8()?, push); }
    log_spark_memory_if_enabled(library, config, "worker startup", None, None);
    // NVFP4 backbone experts load through the format-aware ExpertWeights path.
    let nvfp4 = catalog.nvfp4().is_some();
    let mut resident = 0usize;
    let mut staging = 0usize;
    let mut pinned_host = 0usize;
    let mut read_scratch = 0usize;
    for &layer in &layers {
        let plan = ExpertWeights::plan(library, catalog, config.selection(layer)?)?;
        resident = resident
            .checked_add(plan.resident_bytes)
            .context("resident budget overflow")?;
        staging = staging.max(plan.device_staging_bytes);
        pinned_host = pinned_host.max(plan.pinned_host_bytes);
        read_scratch = read_scratch.max(plan.read_scratch_bytes);
    }
    ensure!(
        resident
            .checked_add(staging)
            .context("loading budget overflow")?
            <= config.device_budget,
        "native TP weights and staging exceed device budget"
    );
    // The workspace is planned from the same layer selection as the load, so a
    // TP2/TP3 topology cannot be budgeted with TP4 scratch.
    let workspace = spark_execution_workspace(config, |live, compiled, staging_rows, extent| {
        let selections = layers.iter().map(|&layer| config.selection(layer)).collect::<Result<Vec<_>>>()?;
        let budget = ExpertWeights::plan_execution_layers(selections, library, compiled, live, nvfp4)?;
        let device = budget.total()?;
        let scratch = budget.scratch_bytes.checked_add(budget.decode_scratch_bytes)
            .and_then(|bytes| bytes.checked_add(budget.small_scratch_bytes))
            .context("native Spark scratch overflow")?;
        let staging = (staging_rows as usize).checked_mul(cuteafd_core::expert_geometry().topk as usize * 8)
            .context("native Spark route staging overflow")?;
        let geometry = cuteafd_core::expert_geometry();
        let waves = if nvfp4 { Default::default() } else {
            let info = config.selection(layers[0])?.select_info(library, compiled, false)?;
            cuteafd_loader_placement::serving_capacity::spark_waves::staging_for_input(extent, geometry,
                info.input_row_bytes()?.try_into()?)?
        };
        let segments = if !nvfp4 && extent.segment_rows().is_some() {
            let path = config.library.parent().context("native library directory")?.join("../share/PROGRAMS.json");
            let manifest = serde_json::from_reader(std::fs::File::open(path)?)?;
            let widths = layers.iter().map(|&layer| config.selection(layer)?.native_shard().map(|shard| shard.width))
                .collect::<Result<Vec<_>>>()?;
            cuteafd_loader_placement::serving_capacity::spark_waves::native_scratch(&manifest, extent, geometry, widths)?
        } else { 0 };
        Ok((scratch + usize::try_from(segments)?, device - scratch + usize::try_from(waves.plane_bytes + waves.table_bytes)?,
            staging + usize::try_from(waves.pinned_per_unit)?))
    })?;
    let workspace = usize::try_from(workspace.total().context("native Spark workspace overflow")?)?;
    ensure!(
        resident
            .checked_add(workspace)
            .context("execution budget overflow")?
            <= config.device_budget,
        "native TP weights and execution workspace exceed device budget"
    );
    // Every layout admits the unified-pool peak before allocation. Pinned host
    // staging, read scratch and exchange storage compete with device weights on
    // GB10.
    if let Some(stream) = push {
        let planned = spark_admission_budget(config, resident, staging, pinned_host, read_scratch, workspace)?;
        if let Some(weights) = push_native::load(library, catalog, config, resident, &planned, stream)? {
            return Ok((backend::Weights::Full(weights), config.device_budget - resident));
        }
    }
    let device = crate::shared::memory::device::Device { library, id: library.cuda_get_device()? };
    let layout = ExpertWeights::arena_layout(device, catalog,
        layers.iter().map(|&layer| config.selection(layer)).collect::<Result<Vec<_>>>()?)?;
    let peak = spark_admission_budget(config, layout.bytes(), staging, pinned_host, read_scratch, workspace)?;
    ensure!(peak.load_peak <= config.device_budget && peak.serve_peak <= config.device_budget,
        "physical expert arena startup peak exceeds configured device budget");
    admit_worker_peak(library, config.rank, LoadPath::Mount, peak.load_peak, peak.serve_peak)?;
    let remaining = config.device_budget.checked_sub(layout.bytes())
        .context("native mount arena exceeds device budget")?;
    let arena = crate::shared::memory::weight_arena::DeviceWeightArena::new(device, layout, ArenaTag::experts("experts/spark-native"))?;
    let weights = super::load_in_rank_order(&layers, config.rank, |_, layer| {
        let started = std::time::Instant::now();
        let weight = ExpertWeights::load_into(
            library,
            catalog,
            config.selection(layer)?,
            config.device_budget,
            &arena,
        )?;

        tracing::info!(
            rank = config.rank,
            layer,
            resident_bytes = weight.budget().resident_bytes,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "native expert layer loaded"
        );
        Ok(weight)
    })?;
    log_spark_memory_if_enabled(library, config, "weights resident", None, None);
    Ok((backend::Weights::Full(weights), remaining))
}

/// Known explicit-topology peak bytes for the two live phases.
pub(crate) struct SparkAdmissionBudget {
    pub(crate) exchange: usize,
    pub(crate) row_indices: usize,
    pub(crate) endpoint_staging: usize,
    pub(crate) rings: usize,
    pub(crate) headroom: usize,
    /// Execution workspace plus serving I/O: everything but the arena and headroom.
    pub(crate) serve_owners: usize,
    /// The most held above the resident weights between their load and the coordinator's
    /// release of the reply-direction arena, when the loader's own staging is gone: the
    /// derivation, or the serving owners plus that arena. Zero without reply directions.
    pub(crate) startup_owners: usize,
    pub(crate) load_peak: usize,
    pub(crate) serve_peak: usize,
}

impl SparkAdmissionBudget {
    /// Adds the Ergo reply-direction owners (RFC #573 C6): `steady` stays resident while
    /// serving, `load` is everything the derivation holds above the weights, and `arena` stays
    /// pinned next to all serving owners until the coordinator has read it at bootstrap.
    fn with_reply_ref(mut self, resident: usize, steady: usize, load: usize, arena: usize) -> Result<Self> {
        if arena == 0 {
            return Ok(self);
        }
        self.serve_owners = self.serve_owners.checked_add(steady).context("Spark serve owners overflow")?;
        self.startup_owners = self.serve_owners.checked_add(arena).context("Spark bootstrap owners overflow")?.max(load);
        self.load_peak = self.load_peak.max(self.startup_peak_for(resident, self.headroom)?);
        self.serve_peak = self.serve_peak_for(resident, self.headroom)?;
        Ok(self)
    }

    /// The peak of the post-load startup step over `resident`, with that arena's headroom.
    fn startup_peak_for(&self, resident: usize, headroom: usize) -> Result<usize> {
        resident.checked_add(self.startup_owners).and_then(|bytes| bytes.checked_add(headroom))
            .context("Spark startup peak overflow")
    }

    /// The same serving owners over the arena a push plan actually lands,
    /// with that arena's own driver headroom.
    fn serve_peak_for(&self, resident: usize, headroom: usize) -> Result<usize> {
        resident.checked_add(self.serve_owners).and_then(|bytes| bytes.checked_add(headroom))
            .context("Spark serve peak overflow")
    }
}

#[cfg(test)]
fn align_up(value: usize, alignment: usize) -> Result<usize> {
    ensure!(alignment > 0, "ring alignment must be non-zero");
    value
        .checked_add(alignment - 1)
        .map(|value| value / alignment * alignment)
        .context("ring slot alignment overflow")
}

/// Registered/mapped RDMA ring bytes the Spark worker pins for `endpoints`
/// persistent ProtocolV2 endpoints. Mirrors the transport's
/// `verbs_host_persistent_rings` rule exactly for the native compact-BF16
/// request shape: one request ring and one response ring per endpoint, each
/// `depth` slots of `align_up(capacity, verbs-host alignment)`, with
/// `capacity = min(max(slot, wire_bytes), max_frame_bytes)`.
///
/// A request whose wire size exceeds the frame budget would be rejected by the
/// transport at connect time, so it fails admission here instead.
#[cfg(test)]
fn spark_ring_bytes(
    capacity: u32,
    max_frame_bytes: usize,
    depth: usize,
    slot_bytes: usize,
    alignment: usize,
    endpoints: usize,
) -> Result<usize> {
    spark_ring_bytes_for_ingress(capacity, max_frame_bytes, depth, slot_bytes, alignment, endpoints, false)
}

#[cfg(test)]
fn spark_ring_bytes_for_ingress(capacity: u32, max_frame_bytes: usize, depth: usize,
    slot_bytes: usize, alignment: usize, endpoints: usize, bf16: bool) -> Result<usize> {
    ensure!((1..=8).contains(&depth), "verbs-host ring depth must be in 1..=8");
    ensure!(endpoints > 0, "at least one RDMA endpoint is required");
    ensure!(slot_bytes > 0, "RDMA ring slot bytes must be non-zero");
    ensure!(max_frame_bytes > 0, "native frame budget must be non-zero");
    let (request_wire, response_wire) = cuteafd_transport::protocol_v2::compact_expert_wire_bytes(
        cuteafd_core::expert_geometry(), capacity, bf16)?;
    ensure!(
        request_wire <= max_frame_bytes && response_wire <= max_frame_bytes,
        "native compact-BF16 wire frames ({request_wire} request / {response_wire} response) \
         exceed the {max_frame_bytes}-byte native frame budget"
    );
    cuteafd_core::expert_geometry().compact_ring_bytes(capacity, max_frame_bytes, depth,
        slot_bytes, alignment, endpoints, bf16).context("registered ring span overflow")
}

fn selected_spark_io(config: &NativeExpertServiceConfig, geometry: cuteafd_core::ExpertGeometry,
    _rings: cuteafd_loader_placement::placement::SparkRingGeometry) -> Result<cuteafd_loader_placement::placement::SparkIoBytes> {
    let working = cuteafd_loader_placement::placement::SparkWorkingSet {
        spark_layers: vec![0], spark_ranks: config.world,
        prefill_lanes: 1, ..Default::default()
    };
    ensure!(working.selected_ranks().contains(&config.rank), "Spark worker rank is not selected");
    let model = config.model_admission.as_ref().context("Spark I/O requires coordinator model admission")?;
    Ok(working.rank_endpoints_io(config.rank, geometry, &model.endpoints, model.rings)?)
}

/// The fallback exchange is shared across endpoints, not sized from the
/// prefill owner's larger scratch/export extent.
fn worker_host_exchange(config: &NativeExpertServiceConfig) -> Result<(HostExpertExchange, Vec<u32>)> {
    let model = config.model_admission.as_ref().context("Spark exchange requires coordinator model admission")?;
    let rows = model.endpoints.iter().map(|endpoint| endpoint.capacity).max()
        .context("Spark exchange requires an admitted endpoint")?;
    Ok((HostExpertExchange::new(rows)?, vec![0; rows as usize]))
}

fn worker_ring_geometry(config: &NativeExpertServiceConfig)
    -> Result<cuteafd_loader_placement::placement::SparkRingGeometry> {
    let model = config.model_admission.as_ref().context("Spark rings require coordinator model admission")?;
    Ok(cuteafd_loader_placement::placement::SparkRingGeometry {
        max_frame_bytes: model.rings.max_frame_bytes, depth: model.rings.depth,
        slot_bytes: model.rings.slot_bytes, endpoints: model.endpoints.len(),
        alignment: model.rings.alignment,
    })
}

/// Ring bytes for this worker's explicit selected topology and frame budget.
fn spark_transport_bytes(config: &NativeExpertServiceConfig) -> Result<usize> {
    let rings = worker_ring_geometry(config)?;
    let bytes = usize::try_from(selected_spark_io(config, cuteafd_core::expert_geometry(),
        rings)?.mapped_rings)?;
    Ok(bytes)
}

fn worker_ring_budget(config: &NativeExpertServiceConfig, geometry: cuteafd_core::ExpertGeometry)
    -> Result<Arc<cuteafd_transport::RingBudget>> {
    let rings = worker_ring_geometry(config)?;
    let limit = usize::try_from(selected_spark_io(config, geometry, rings)?.mapped_rings)?;
    Ok(cuteafd_transport::RingBudget::new(limit))
}

fn spark_runtime_headroom_bytes(
    geometry: cuteafd_core::ExpertGeometry,
    world: usize,
    compiled_capacity: u32,
    resident: usize,
) -> Result<usize> {
    let bytes = cuteafd_core::memory_layout::spark_worker_future_bytes(
        Some((geometry, world, compiled_capacity)),
        u64::try_from(resident)?,
    )
    .context("Spark runtime reserve overflow")?;
    Ok(usize::try_from(bytes)?)
}

/// Future arena metadata and staging only. Process/context occupancy already
/// reduced the live MemAvailable sample and must not be charged a second time.
fn spark_runtime_headroom(config: &NativeExpertServiceConfig,
    geometry: cuteafd_core::ExpertGeometry, resident: usize) -> Result<usize> {
    let executions = &config.model_admission.as_ref()
        .context("Spark runtime allowance requires typed execution admission")?.executions;
    spark_runtime_headroom_bytes(geometry, config.world, executions.compiled_capacity(), resident)
}

/// Query installed packages at each owner's live/export extent. The tuple is
/// device scratch, stream-ordered device I/O and pinned staging per queued unit.
fn spark_execution_workspace(config: &NativeExpertServiceConfig,
    mut plan: impl FnMut(u32, u32, u32, cuteafd_core::OwnerExtent) -> Result<(usize, usize, usize)>)
    -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
    let executions = &config.model_admission.as_ref()
        .context("Spark workspace requires typed execution admission")?.executions;
    executions.validate()?;
    executions.workspace_bytes(|extent| {
        let (scratch, io, pinned) = plan(extent.capacity, extent.compiled, extent.staging_rows, extent)?;
        Ok::<_, anyhow::Error>(cuteafd_core::OwnerBytes { scratch: u64::try_from(scratch)?,
            io: u64::try_from(io)?, pinned_staging: u64::try_from(pinned)? })
    })?.context("Spark execution workspace overflow")
}

fn spark_admission_budget(
    config: &NativeExpertServiceConfig,
    resident: usize,
    staging: usize,
    pinned_host: usize,
    read_scratch: usize,
    workspace: usize,
) -> Result<SparkAdmissionBudget> {
    spark_admission_budget_for_geometry(config, cuteafd_core::expert_geometry(),
        resident, staging, pinned_host, read_scratch, workspace)
}

/// Shared Spark load/serve admission peak calculation used identically by Spark
/// worker preflight (`spark_admission_budget_for_geometry`) and coordinator
/// admission (`SparkAdmission::plan_fitq2`).
///
/// Includes `MemoryPolicy::current().spark_reserve` + SM121 driver overhead via
/// `spark_worker_future_bytes`, and keeps load-only staging/read scratch
/// separate from serve-time transport I/O and execution workspaces.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_spark_admission_budget(
    geometry: cuteafd_core::ExpertGeometry,
    world: usize,
    compiled_capacity: u32,
    io: cuteafd_loader_placement::placement::SparkIoBytes,
    resident: usize,
    staging: usize,
    pinned_host: usize,
    read_scratch: usize,
    workspace: usize,
) -> Result<SparkAdmissionBudget> {
    let (exchange, row_indices) = (usize::try_from(io.host_exchange)?, usize::try_from(io.row_indices)?);
    let rings = usize::try_from(io.mapped_rings)?;
    let endpoint_staging = usize::try_from(io.endpoint_staging)?;
    let headroom = spark_runtime_headroom_bytes(geometry, world, compiled_capacity, resident)?;
    // Backend preflight already sums capacity-specific execution owners,
    // including retained pinned staging; weights and rings stay shared.
    // The loader's pinned buffers and read scratch live only for one layer load;
    // the exchange, row-index scratch and registered rings live while serving.
    let load_peak = resident
        .checked_add(staging)
        .and_then(|bytes| bytes.checked_add(pinned_host))
        .and_then(|bytes| bytes.checked_add(read_scratch))
        .and_then(|bytes| bytes.checked_add(headroom))
        .context("Spark load peak overflow")?;
    let serve_owners = workspace
        .checked_add(exchange)
        .and_then(|bytes| bytes.checked_add(row_indices))
        .and_then(|bytes| bytes.checked_add(rings))
        .and_then(|bytes| bytes.checked_add(endpoint_staging))
        .context("Spark serve peak overflow")?;
    let serve_peak = resident
        .checked_add(serve_owners)
        .and_then(|bytes| bytes.checked_add(headroom))
        .context("Spark serve peak overflow")?;
    Ok(SparkAdmissionBudget { exchange, row_indices, endpoint_staging, rings, headroom, serve_owners,
        startup_owners: 0, load_peak, serve_peak })
}

fn spark_admission_budget_for_geometry(config: &NativeExpertServiceConfig,
    geometry: cuteafd_core::ExpertGeometry, resident: usize, staging: usize,
    pinned_host: usize, read_scratch: usize, workspace: usize) -> Result<SparkAdmissionBudget> {
    let io = selected_spark_io(config, geometry, worker_ring_geometry(config)?)?;
    let executions = &config.model_admission.as_ref()
        .context("Spark runtime allowance requires typed execution admission")?.executions;
    compute_spark_admission_budget(
        geometry,
        config.world,
        executions.compiled_capacity(),
        io,
        resident,
        staging,
        pinned_host,
        read_scratch,
        workspace,
    )
}

/// Startup/load/serve-milestone memory diagnostics: the actual CUDA free/total
/// and one `/proc/meminfo` snapshot (`MemTotal`, `MemFree`, `MemAvailable`,
/// `Cached`, `Mlocked`, `Unevictable`, `SReclaimable`, all in KiB) on the
/// unified GB10 pool. Reclaimable page cache is reported, never added to the
/// permanent footprint; the extra fields separate host-available from UMA free.
///
/// `owned_connections` and `rings` are optional point-in-time observations; the
/// ring peak is an atomic high-water mark that concurrent admissions can raise,
/// so it is reported as a sampled value, not a reservation or a claim.
fn log_spark_memory(
    library: &NativeLibrary,
    config: &NativeExpertServiceConfig,
    stage: &str,
    owned_connections: Option<usize>,
    rings: Option<(usize, usize)>,
) {
    let cuda = library.cuda_physical_memory_info().ok();
    let allocatable = library.cuda_memory_info().ok();
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok();
    let field = |name: &str| -> Option<u64> {
        meminfo.as_deref()?.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            (key.trim() == name).then(|| value.split_whitespace().next()?.parse::<u64>().ok())?
        })
    };
    tracing::info!(
        target: "cuteafd::spark_memory",
        rank = config.rank,
        stage,
        topology = ?config.declared_world.topology(),
        owned_connections = ?owned_connections,
        cuda_free_bytes = cuda.map(|(free, _)| free),
        cuda_free_scope = "raw cudaMemGetInfo; GB10 under-reports reclaimable page cache, use host MemAvailable for admission",
        cuda_total_bytes = cuda.map(|(_, total)| total),
        allocatable_free_bytes = allocatable.map(|(free, _)| free),
        host_mem_total_kib = field("MemTotal"),
        host_mem_free_kib = field("MemFree"),
        host_mem_available_kib = field("MemAvailable"),
        host_mem_cached_kib = field("Cached"),
        host_mem_mlocked_kib = field("Mlocked"),
        host_mem_unevictable_kib = field("Unevictable"),
        host_mem_reclaimable_kib = field("SReclaimable"),
        ring_budget_used_bytes_point_in_time = rings.map(|(used, _)| used),
        ring_budget_peak_bytes_point_in_time = rings.map(|(_, peak)| peak),
        "Spark unified memory state"
    );
}

/// Query and log only when INFO is enabled, so the new serve-time milestones do
/// not pay a `cudaMemGetInfo` plus `/proc/meminfo` read on every connection when
/// diagnostics are off. The guard uses the same explicit target as the emitted
/// event, so a per-target filter cannot let the guard fire while the event is
/// suppressed (or vice versa).
fn log_spark_memory_if_enabled(
    library: &NativeLibrary,
    config: &NativeExpertServiceConfig,
    stage: &str,
    owned_connections: Option<usize>,
    rings: Option<(usize, usize)>,
) {
    if tracing::enabled!(target: "cuteafd::spark_memory", tracing::Level::INFO) {
        log_spark_memory(library, config, stage, owned_connections, rings);
    }
}

#[cfg(test)]
mod tests {
    mod installed_rings;
    use super::*;

    /// The planner's Spark I/O (`plan --layout`) against the worker's own
    /// sample: the expert service's selected rank I/O (per-endpoint rings,
    /// shared intake/exchange/indices) for the typed admission the
    /// coordinator sends it: a bounded decode endpoint and an N-wave prefill endpoint,
    /// and the wire format. MiMo Flash/Pro on their natural minimum
    /// Spark counts, FP8 and BF16 wires.
    // Use the transport allocator independently of the placement ledger. Check
    // both the sum and the lifetime of the per-endpoint registrations.
    fn verify_worker_rings(worker: &NativeExpertServiceConfig, geometry: cuteafd_core::ExpertGeometry) -> u64 {
        let model = worker.model_admission.as_ref().unwrap();
        let rings = model.rings;
        let spans = model.endpoints.iter().map(|ep| {
            let bf16 = ep.ingress != cuteafd_core::SparkIngress::Fp8K32;
            let (request, reply) = cuteafd_transport::protocol_v2::compact_expert_wire_bytes(
                geometry, ep.capacity, bf16).unwrap();
            cuteafd_transport::verbs_host_persistent_ring_bytes(rings.max_frame_bytes, request, reply,
                rings.slot_bytes, rings.alignment, ep.ring_depth.unwrap_or(rings.depth)).unwrap()
        }).collect::<Vec<_>>();
        let expected = spans.iter().sum::<usize>();
        let budget = worker_ring_budget(worker, geometry).unwrap();
        assert_eq!(budget.limit(), expected);
        let short = cuteafd_transport::RingBudget::new(expected - 1);
        let leases = spans.iter().map(|&span| budget.reserve(span).unwrap()).collect::<Vec<_>>();
        assert!(budget.reserve(1).is_err());
        assert!(spans.iter().map(|&span| short.reserve(span)).collect::<Result<Vec<_>>>().is_err());
        drop(leases);
        assert_eq!((budget.used(), budget.peak(), short.used()), (0, expected, 0));
        eprintln!("RINGS {geometry:?} spans={spans:?} total={expected}");
        expected as u64
    }

    #[test]
    fn configured_rings_match_worker_transport() {
        use cuteafd_core::ExpertGeometry as G;
        for (geometry, ranks, bf16, links) in [(G::GLM5, 6, false, 2), (G::GLM5, 6, true, 2),
            (G::STEP5, 4, false, 1), (G::STEP5, 4, true, 1), (G::QWEN4_MOE, 1, true, 1)] {
            for (decode, unit) in [(64, 2752), (128, 4096)] {
                let mut worker = config(ranks, 0);
                worker.capacity = unit;
                worker.rdma_endpoints = links;
                worker.bf16_ingress = bf16;
                set_model(&mut worker, unit, bf16, links);
                let model = worker.model_admission.as_mut().unwrap();
                model.rings = crate::shared::placement::spark_rings(64 << 20).unwrap();
                if links == 2 {
                    model.endpoints[0].capacity = decode;
                }
                verify_worker_rings(&worker, geometry);
            }
        }
    }

    #[test]
    fn mimo_planner_spark_io_equals_worker_sample() {
        use cuteafd_core::memory_layout::DeviceKind;
        use cuteafd_loader::plan::testing as fixture;
        use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::ExpertPlacement, plan::PlanOptions};
        for (pro, ranks) in [(false, 2usize), (true, 4), (true, 6)] {
            let dir = tempfile::tempdir().unwrap();
            let mut cfg = if pro { fixture::mimo_pro_config() } else { fixture::mimo_flash_mopd_config() };
            cfg["max_position_embeddings"] = serde_json::json!(1 << 20);
            fixture::write_snapshot(dir.path(), &cfg, &if pro { fixture::mimo_pro_tensors() }
                else { fixture::mimo_flash_mopd_tensors() }, Some(if pro { 8 } else { 4 }));
            let geometry = if pro { cuteafd_core::ExpertGeometry::MIMO_V26_PRO } else { cuteafd_core::ExpertGeometry::MIMO_V2_FLASH };
            for input in [cuteafd_loader_mimo_v2::families::mimo_v2::MimoExpertInput::Fp8,
                cuteafd_loader_mimo_v2::families::mimo_v2::MimoExpertInput::Bf16] {
                let report = cuteafd_loader::plan::plan(dir.path(), &PlanOptions {
                    placement: ExpertPlacement::Sparks { ranks },
                    layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), pool_tokens: Some(32768), context_tokens: 32768, concurrency: 4, mimo_expert_input: input,
                        onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)), ..Default::default() }),
                    ..Default::default() }).unwrap();
                let capacity = u32::try_from(report.prefill_unit_rows.unwrap()).unwrap();
                let unavailable = pro && ranks == 4;
                if unavailable {
                    // No 512-column Pro package. Still verify endpoint diagnostics
                    // below, and exercise the installed 352/320 widths at TP6.
                    assert!(!report.placement_supported && !report.wip_launchable());
                    assert!(report.memory_layout.as_ref().unwrap().notes.iter()
                        .any(|note| note.contains("missing Spark package recipe: mimop:fp8 TP4")));
                }
                let layout = report.memory_layout.unwrap();
                let sparks = layout.devices.iter().filter(|d| d.kind == DeviceKind::Spark).collect::<Vec<_>>();
                assert_eq!(sparks.len(), ranks, "pro={pro} {input:?}: {}", layout.render());
                for device in sparks {
                    let planned = |group: &str| device.items.iter().find(|i| i.group == group)
                        .unwrap_or_else(|| panic!("pro={pro} {input:?} {}: no {group} {:?}", device.name(), layout.notes)).bytes;
                    if !unavailable {
                        use cuteafd_core::memory_layout::{SPARK_WORKER_PROCESS_RESIDENT_BYTES, SPARK_WORKER_PROCESS_RESIDENT_GROUP};
                        assert_eq!(planned(SPARK_WORKER_PROCESS_RESIDENT_GROUP), SPARK_WORKER_PROCESS_RESIDENT_BYTES);
                        assert!(!device.items.iter().any(|i| i.group == "context+modules"));
                    }
                    // Match the coordinator's heterogeneous decode/prefill endpoint admission.
                    let mut worker = config(ranks, device.index as usize);
                    worker.capacity = capacity;
                    worker.rdma_endpoints = 2;
                    worker.bf16_ingress = input.bf16(false);
                    set_model(&mut worker, capacity, input.bf16(false), 2);
                    worker.model_admission.as_mut().unwrap().endpoints =
                        cuteafd_loader_mimo_v2::families::mimo_v2::admission::spark_endpoints(capacity as usize, input, Default::default())
                            .unwrap().to_vec();
                    let model = worker.model_admission.as_mut().unwrap();
                    model.rings = crate::shared::placement::spark_rings(64 << 20).unwrap();
                    assert_eq!(model.endpoints[0].ring_depth, Some(1));
                    let expected = verify_worker_rings(&worker, geometry);
                    let host = report.host_ledger.as_ref().unwrap().items.iter()
                        .filter(|i| i.group == "mimo/transport/rdma-rings").map(|i| i.bytes).sum::<u64>();
                    assert_eq!(host, expected * ranks as u64, "pro={pro} {input:?}");
                    let rings = worker_ring_geometry(&worker).unwrap();
                    let sample = selected_spark_io(&worker, geometry, rings).unwrap();
                    assert_eq!(planned("rdma rings"), sample.mapped_rings, "pro={pro} {input:?} {}", device.name());
                    if input.bf16(false) {
                        assert_eq!(planned("expert intake"), sample.intake, "pro={pro} {input:?}");
                    } else {
                        assert!(device.items.iter().all(|i| !matches!(i.group.as_str(), "expert intake" | "expert waves")));
                        if unavailable {
                            assert!(device.items.iter().all(|i| i.group != "execution owners"));
                        } else {
                            assert!(planned("execution owners") > sample.intake);
                        }
                    }
                    assert_eq!(planned("host expert exchange"), sample.host_exchange, "pro={pro} {input:?}");
                    assert_eq!(planned("expert row indices"), sample.row_indices, "pro={pro} {input:?}");
                }
            }
        }
    }

    fn test_executions(capacity: u32, compiled_capacity: u32) -> cuteafd_core::SparkExecutions {
        cuteafd_core::SparkExecutions {
            decode: vec![cuteafd_core::DecodeExecution { capacity: capacity.min(80), compiled_capacity }],
            prefill: cuteafd_core::PrefillExecution { capacity, compiled_capacity,
                unit_rows: capacity, buffered_units: 1 },
        }
    }

    fn config(world: usize, rank: usize) -> NativeExpertServiceConfig {
        NativeExpertServiceConfig {
            attention: Default::default(),
            library: PathBuf::from("/native.so"),
            exl3_aot_dir: None,
            exl3_schedule: Default::default(),
            fitq_programs: Default::default(),
            fp8_package: None,
            snapshot: PathBuf::from("/model"),
            exlr8_manifest: None,
            exlr8_prefill_activations: Default::default(),
            rank,
            world,
            model_admission: Some(cuteafd_transport::worker_selection::ModelAdmission {
                executions: test_executions(16, 16),
                endpoints: vec![cuteafd_core::SparkEndpoint { ring_depth: None, capacity: 16,
                    ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None }; 2],
                rings: cuteafd_core::SparkRings { max_frame_bytes: 64 << 20,
                    depth: 8, slot_bytes: 8 << 20, alignment: 4096 }
            }),
            selected_layers: None,
            capacity: 16,
            device_budget: 1 << 40,
            max_frame_bytes: 64 << 20,
            rdma_endpoints: 2,
            declared_world: crate::shared::spark_topology::world(world).unwrap(),
            native_spark_roles: NativeSparkRoles::None,
            bf16_ingress: false,
            ergo_replies: None,
            fitq_slot_class: None,
            encoder: None,
            audio_encoder: None,
            sidecars: None,
        }
    }

    #[test]
    #[ignore = "CPU-only isolated metadata startup RSS; requires CUTEAFD_KIMI_EXL3_SNAPSHOT"]
    fn mounted_worker_metadata_host_rss() -> Result<()> {
        let snapshot = PathBuf::from(std::env::var_os("CUTEAFD_KIMI_EXL3_SNAPSHOT").context("checkpoint")?);
        let sample = |phase: &str| -> Result<(usize, usize)> {
            let status = std::fs::read_to_string("/proc/self/status")?;
            let value = |key| -> Result<usize> {
                Ok(status.lines().find_map(|line| line.strip_prefix(key)).context("missing RSS")?
                    .split_whitespace().next().context("empty RSS")?.parse::<usize>()? * 1024)
            };
            let (rss, peak) = (value("VmRSS:")?, value("VmHWM:")?);
            eprintln!("worker metadata CPU RSS: phase={phase} rss={rss} peak={peak}");
            Ok((rss, peak))
        };
        sample("start")?;
        let inventory = cuteafd_loader_placement::plan::Checkpoint::inventory(&snapshot)?;
        sample("inventory")?;
        let mut catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
        cuteafd_loader::expert_catalog_dispatch::select_catalog_draft(&mut catalog, cuteafd_loader_plan::plan::spec::DraftOwnership::None)?;
        let geometry = catalog.routed_experts().geometry()?;
        cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("run alone"))?;
        drop(inventory);
        sample("catalog_before_native")?;
        let _identity = cuteafd_transport::worker_selection::WorkerIdentity::from_snapshot(&snapshot,
            geometry, SparkWorld::canonical(6)?)?;
        sample("identity")?;
        let mut worker = config(6, 0);
        worker.snapshot = snapshot;
        worker.selected_layers = Some((6..93).collect());
        validate_topology(&worker, &catalog)?;
        sample("topology")?;
        // Worker selection validates once; load_weights validates again immediately before trimming.
        validate_topology(&worker, &catalog)?;
        cuteafd_ffi::trim_startup_metadata();
        let (rss, peak) = sample("startup_complete_trimmed")?;
        ensure!(peak < 2usize << 30, "worker metadata peak exceeds 2 GiB: {peak}");
        ensure!(rss < 512usize << 20, "retained worker metadata exceeds 512 MiB: {rss}");
        Ok(())
    }

    #[test]
    #[ignore = "CPU-only mounted Kimi checkpoint/package planning; run alone with CUTEAFD_KIMI_EXL3_SNAPSHOT and CUTEAFD_KIMI_SPARK_PACKAGE"]
    fn mounted_kimi_all_spark_golden_demand() -> Result<()> {
        use crate::shared::experts::exl3::{execution::Exl3Epilogue, Exl3Weights, worker::Exl3Worker};
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::KIMI_K3)
            .map_err(|_| anyhow::anyhow!("run Kimi demand test alone"))?;
        let snapshot = PathBuf::from(std::env::var_os("CUTEAFD_KIMI_EXL3_SNAPSHOT").context("Kimi snapshot")?);
        let package = PathBuf::from(std::env::var_os("CUTEAFD_KIMI_SPARK_PACKAGE").context("Kimi Spark package")?);
        let mut catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
        cuteafd_loader::expert_catalog_dispatch::select_catalog_draft(&mut catalog, cuteafd_loader_plan::plan::spec::DraftOwnership::None)?;
        let available = std::env::var("CUTEAFD_KIMI_MIN_AVAILABLE").ok().map(|s| s.parse::<usize>()).transpose()?;
        let measured_host = std::env::var("CUTEAFD_KIMI_MEASURED_HOST_BYTES").ok()
            .map(|s| s.parse::<usize>()).transpose()?;
        let mut minimum_onboard = None;
        for onboard in 0..=6 {
            let layers = (1 + onboard..93).collect::<Vec<_>>();
            let mut worst_peak = 0;
            for rank in 0..6 {
                for capacity in [512, 4096] {
                    let mut worker = config(6, rank);
                    worker.capacity = capacity;
                    worker.rdma_endpoints = 1;
                    worker.selected_layers = Some(layers.clone());
                    let model = worker.model_admission.as_mut().unwrap();
                    model.executions = test_executions(capacity, 4096);
                    model.endpoints = vec![cuteafd_core::SparkEndpoint { ring_depth: None, capacity,
                        ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None }];
                    let workspace = Exl3Worker::plan(&package.join(format!("tp6-rank{rank}")), capacity,
                        Default::default(), Exl3Epilogue::Sum)?;
                    let mut resident = 0;
                    let (mut staging, mut pinned, mut scratch) = (0, 0, 0);
                    for &layer in &layers {
                        let plan = Exl3Weights::plan(&catalog, worker.exl3_selection(layer)?)?;
                        resident += plan.resident_bytes;
                        staging = staging.max(plan.device_staging_bytes);
                        pinned = pinned.max(plan.pinned_host_bytes);
                        scratch = scratch.max(plan.read_scratch_bytes);
                    }
                    let peak = spark_admission_budget(&worker, resident, staging, pinned, scratch, workspace)?;
                    let planned_peak = peak.serve_peak.max(peak.load_peak);
                    let measured_host_peak = if let Some(host) = measured_host {
                        planned_peak.checked_sub(peak.headroom).and_then(|bytes| bytes.checked_add(host))
                            .context("measured host forecast overflow")?
                    } else { planned_peak };
                    worst_peak = worst_peak.max(measured_host_peak);
                    eprintln!("Kimi CPU golden demand: onboard={onboard} rank={rank} rows={capacity} layers={} resident={resident} workspace={workspace} exchange={} indices={} rings={} estimated_runtime={} load_peak={} serve_peak={} staging={staging} pinned={pinned} read_scratch={scratch}",
                        layers.len(), peak.exchange, peak.row_indices, peak.rings, peak.headroom, peak.load_peak, peak.serve_peak);
                    assert!(peak.serve_peak >= resident + workspace && peak.load_peak >= resident);
                }
            }
            if let Some(host) = measured_host {
                eprintln!("Kimi CPU measured-host forecast: onboard={onboard} host_bytes={host} worst_peak={worst_peak}");
            }
            if let Some(available) = available {
                let fits = worst_peak.checked_add(4usize << 30).is_some_and(|required| required <= available);
                eprintln!("Kimi CPU fit: onboard={onboard} worst_peak={worst_peak} available={available} margin={} fits_4gib={fits}",
                    available.saturating_sub(worst_peak));
                if fits && minimum_onboard.is_none() { minimum_onboard = Some(onboard); }
            }
        }
        if available.is_some() {
            assert!(minimum_onboard.is_some(), "no proposed onboard count preserves 4 GiB");
            eprintln!("Kimi CPU minimum onboard at sampled availability: {}", minimum_onboard.unwrap());
        }
        Ok(())
    }

    #[test]
    fn worker_refuses_unqualified_recipe_after_selection_before_weight_load() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot};
        let root = tempfile::tempdir()?;
        let (tensors, _) = qwen4_exl3(3, 4);
        write_snapshot(root.path(), &qwen4_config(3), &tensors, None);
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        use cuteafd_transport::worker_selection::{WorkerIdentity, WorkerSelection};
        let admit = |world| -> Result<()> {
            let mut config = config(world, 0);
            // Sparse header fixture and no native library: this is the production
            // admission boundary before package warming or weight allocation.
            assert!(!config.library.exists());
            let identity = WorkerIdentity::from_snapshot(root.path(), catalog.routed_experts().geometry()?,
                config.spark_world()?)?;
            let selection = WorkerSelection::new(identity, &[0, 1, 2])?
                .with_model(config.model_admission.clone().unwrap())?;
            local::admit_worker_selection(&mut config, &selection, &catalog)
        };
        admit(3)?;
        let error = admit(5).unwrap_err();
        assert!(error.downcast_ref::<cuteafd_loader_placement::plan::experts_core::SparkRecipeRefusal>().is_some(),
            "{error:#}");
        Ok(())
    }

    #[test]
    fn exlr8_worker_admits_only_selected_routed_layers_when_supplied() -> Result<()> {
        use cuteafd_transport::worker_selection::{WorkerIdentity, WorkerSelection};
        let Some(snapshot) = std::env::var_os("CUTEAFD_EXLR8_TEST_SNAPSHOT") else { return Ok(()); };
        let snapshot = PathBuf::from(snapshot);
        let mut catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
        cuteafd_loader::expert_catalog_dispatch::select_catalog_draft(&mut catalog, cuteafd_loader_plan::plan::spec::DraftOwnership::None)?;
        let shape = catalog.routed_experts();
        let mut worker = config(4, 0);
        worker.snapshot = snapshot.clone();
        worker.exlr8_manifest = Some("up1".into());
        for endpoint in &mut worker.model_admission.as_mut().unwrap().endpoints {
            endpoint.ingress = cuteafd_core::SparkIngress::Fp8K32;
        }
        let identity = WorkerIdentity::from_snapshot_manifest(&snapshot, shape.geometry()?,
            worker.spark_world()?, Some("up1"))?;
        let selection = |layers: &[usize]| -> Result<WorkerSelection> {
            Ok(WorkerSelection::new(identity.clone(), layers)?
                .with_model(worker.model_admission.clone().unwrap())?)
        };
        let valid = selection(&[shape.first_layer, shape.first_layer + 2])?;
        let idle = selection(&[])?;
        let dense = selection(&[0])?;
        assert!(selection(&[shape.layers]).is_err());
        local::admit_worker_selection(&mut worker, &valid, &catalog)?;
        assert_eq!(worker.resident_layers(shape.layers)?, valid.layers());
        assert!(local::admit_worker_selection(&mut worker, &dense, &catalog).is_err());
        let mut other_world = config(6, 0);
        assert!(local::admit_worker_selection(&mut other_world, &valid, &catalog).is_err());
        // Idle identity acknowledgement intentionally needs no storage recipe.
        local::admit_worker_selection(&mut worker, &idle, &catalog)?;
        assert!(worker.resident_layers(shape.layers)?.is_empty());
        Ok(())
    }

    fn set_model(config: &mut NativeExpertServiceConfig, capacity: u32, bf16: bool, endpoints: usize) {
        config.model_admission = Some(cuteafd_transport::worker_selection::ModelAdmission {
            executions: test_executions(capacity, capacity),
            endpoints: vec![cuteafd_core::SparkEndpoint { ring_depth: None, capacity, ingress: if bf16 {
                cuteafd_core::SparkIngress::Bf16
            } else { cuteafd_core::SparkIngress::Fp8K32 }, partial_reply_bytes: None }; endpoints],
            rings: cuteafd_core::SparkRings { max_frame_bytes: 64 << 20,
                depth: 8, slot_bytes: 8 << 20, alignment: 4096 }
        });
    }

    #[test]
    fn qwen4_moe_fp8_worker_transport_is_additive_only_at_serve() -> Result<()> {
        let mut worker = config(4, 1);
        set_model(&mut worker, 2752, true, 1);
        let geometry = cuteafd_core::ExpertGeometry::QWEN4_MOE;
        let budget = spark_admission_budget_for_geometry(&worker, geometry, 0, 0, 0, 0, 0)?;
        assert_eq!((budget.rings, budget.exchange, budget.row_indices, budget.endpoint_staging),
            (183_468_032, 11_448_320, 11_008, 11_136));
        assert_eq!(budget.load_peak, budget.headroom);
        assert_eq!(budget.serve_peak - budget.headroom, 194_938_496);
        Ok(())
    }

    #[test]
    fn native_worlds_map_every_rank_to_its_spark_tp_shard() {
        for world in [2usize, 3, 4, 5, 6, 7, 8] {
            for rank in 0..world {
                let mut native = config(world, rank);
                native.native_spark_roles = NativeSparkRoles::Mxfp4;
                let selection = native.selection(7).unwrap();
                assert_eq!(selection.layer(), 7);
                if world == 4 {
                    assert_eq!(selection, ExpertLayer::Backbone { layer: 7, rank });
                    continue;
                }
                assert_eq!(selection, ExpertLayer::BackboneSparkTp { layer: 7, rank, world });
                assert_eq!(selection.expert(3),
                    cuteafd_loader_placement::V41ExpertSelection::BackboneTp { layer: 7, expert: 3, rank, world });
                if let Some(role) = match world {
                    2 => Some(crate::shared::spark_topology::SPARK_TP2_ROLE),
                    3 => Some(crate::shared::spark_topology::SPARK_TP3_ROLE),
                    6 => Some(crate::shared::spark_topology::SPARK_TP6_ROLE),
                    _ => None,
                } { assert_eq!(selection.role(), role, "TP{world}"); }
            }
        }
        // NVFP4 serves its TP3/TP6 Spark roles on the canonical wire; TP2 keeps
        // its own layout and TP4 the legacy shard.
        for (world, expected) in [(2, ExpertLayer::BackboneTp2 { layer: 7, rank: 1 }),
            (3, ExpertLayer::BackboneSparkTp { layer: 7, rank: 1, world: 3 }),
            (4, ExpertLayer::Backbone { layer: 7, rank: 1 }),
            (6, ExpertLayer::BackboneSparkTp { layer: 7, rank: 1, world: 6 })] {
            let mut nvfp4 = config(world, 1);
            nvfp4.native_spark_roles = NativeSparkRoles::Nvfp4;
            assert_eq!(nvfp4.selection(7).unwrap(), expected, "NVFP4 TP{world}");
        }
    }

    #[test]
    fn spark_exl3_uses_compressed_shards_for_every_registered_world() {
        for world in [1, 2, 3, 4, 6] {
            for rank in 0..world {
                assert_eq!(config(world, rank).exl3_selection(7).unwrap(),
                    ExpertLayer::BackboneExl3Tp { layer: 7, rank, world });
            }
        }
    }

    #[test]
    fn canonical_tp1_selects_whole_exl3_experts_and_rank_package() {
        let one = config(1, 0);
        assert_eq!(one.selection(7).unwrap(), ExpertLayer::BackboneExl3Tp { layer: 7, rank: 0, world: 1 });
        assert!(one.selection(7).unwrap().role() > 7);
        assert!(one.exl3_directory_for(&[4, 5], cuteafd_loader_io::Exl3Codebook::Mcg, "tp1-rank0").ends_with("tp1-rank0"));
        assert!(one.exl3_directory_for(&[4, 5], cuteafd_loader_io::Exl3Codebook::Mcg, "tp6-compact-rank0").ends_with("tp6-compact-rank0"));
        let mul1 = one.exl3_directory_for(&[4, 5], cuteafd_loader_io::Exl3Codebook::Mul1, "tp1-rank0");
        assert!(mul1.ends_with("tp1-rank0") && mul1.parent().unwrap().file_name().unwrap().to_str().unwrap().ends_with("-mul1"));
        let mut explicit = one;
        explicit.exl3_aot_dir = Some("/custom-export".into());
        assert_eq!(explicit.exl3_directory_for(&[4, 5], cuteafd_loader_io::Exl3Codebook::Mcg, "tp6-compact-rank0"), PathBuf::from("/custom-export"));
        assert_eq!(explicit.exl3_directory_for(&[4, 5], cuteafd_loader_io::Exl3Codebook::Mul1, "tp6-compact-rank0"), PathBuf::from("/custom-export"));
    }

    /// The coordinator's selection as this worker gets it: built from its admitted model, through the
    /// JSON wire form, and applied by the start-up path.
    fn select_prefill(worker: &mut NativeExpertServiceConfig, geometry: cuteafd_core::ExpertGeometry,
        sealed: Option<cuteafd_loader_placement::plan::fitq_prefill::Policy>) -> Result<()> {
        use cuteafd_transport::worker_selection::{WorkerIdentity, WorkerSelection};
        let identity = WorkerIdentity::from_snapshot(&worker.snapshot, geometry, worker.declared_world)?;
        let layers = worker.selected_layers.clone().unwrap_or_default();
        let model = worker.model_admission.clone().context("admitted model")?;
        let mut selection = WorkerSelection::new(identity, &layers)?.with_model(model)?;
        if let Some(sealed) = sealed { selection = selection.with_fitq_prefill(sealed); }
        let selection = serde_json::from_slice(&serde_json::to_vec(&selection)?)?;
        local::apply_worker_selection(worker, &selection, 0, geometry.layers as usize)
    }

    /// The coordinator's selection decides the routed prefill (#830), whatever this rank's package
    /// ships; a FITQ selection without one is refused, and any other then runs exact.
    #[test]
    fn routed_prefill_follows_the_coordinator_selection() -> Result<()> {
        use crate::shared::experts::exl3::execution::Exl3Prefill;
        use cuteafd_loader_io::Exl3Codebook::{FitqF32, Mcg, Mul1};
        use cuteafd_loader_placement::plan::fitq_prefill::Policy;
        let snapshot = tempfile::tempdir()?;
        std::fs::write(snapshot.path().join("config.json"), "{}")?;
        std::fs::write(snapshot.path().join("model.safetensors.index.json"), r#"{"weight_map":{}}"#)?;
        let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
        let mut worker = config(2, 0);
        worker.snapshot = snapshot.path().into();
        assert!(worker.exl3_exports(FitqF32).unwrap_err().to_string().contains("names no FITQ routed program policy"));
        for unsealed in [Mcg, Mul1] { assert_eq!(worker.exl3_exports(unsealed)?.prefill, Exl3Prefill::A16); }
        for (sealed, prefill) in [(Policy::Int8, Exl3Prefill::A8), (Policy::Exact, Exl3Prefill::A16)] {
            select_prefill(&mut worker, geometry, Some(sealed))?;
            for codebook in [FitqF32, Mul1] { assert_eq!(worker.exl3_exports(codebook)?.prefill, prefill); }
        }
        select_prefill(&mut worker, geometry, None)?;
        assert!(worker.exl3_exports(FitqF32).is_err(), "a later selection without a mode leaves none behind");
        assert_eq!(worker.exl3_exports(Mul1)?.prefill, Exl3Prefill::A16);
        Ok(())
    }

    #[test]
    fn unqualified_transport_worlds_are_rejected_before_shard_selection() {
        for world in [0, cuteafd_core::MAX_SPARK_WORLD + 1] {
            assert!(crate::shared::spark_topology::world(world).is_err(), "TP{world}");
        }
        for world in [5, 7, 8] {
            for rank in 0..world {
                assert_eq!(config(world, rank).selection(7).unwrap(),
                    ExpertLayer::BackboneExl3Tp { layer: 7, rank, world });
            }
        }
    }

    #[test]
    fn canonical_selection_is_unchanged_and_world_must_agree() {
        assert_eq!(config(4, 3).selection(2).unwrap(), ExpertLayer::Backbone { layer: 2, rank: 3 });
        assert_eq!(config(2, 1).selection(2).unwrap(), ExpertLayer::BackboneTp2 { layer: 2, rank: 1 });
        // A non-native TP3 selects generic compressed shards.
        assert_eq!(config(3, 2).selection(2).unwrap(), ExpertLayer::BackboneExl3Tp { layer: 2, rank: 2, world: 3 });
        let mut mismatch = config(4, 0);
        mismatch.world = 6;
        assert!(mismatch.spark_world().is_err());
        assert!(config(4, 4).selection(0).is_err());
        for rank in 0..3 {
            assert_eq!(config(3, rank).exl3_selection(7).unwrap(),
                ExpertLayer::BackboneExl3Tp { layer: 7, rank, world: 3 });
            assert!(config(3, rank).exl3_directory_for(&[2, 3], cuteafd_loader_io::Exl3Codebook::Mcg, &format!("tp3-rank{rank}")).ends_with(format!("tp3-rank{rank}")));
        }
        let geometry = cuteafd_core::expert_geometry();
        for family in ["v41", "dsv4f", "dsv4p"] {
            for world in cuteafd_core::tp_units::spark_package_worlds(family, "mxfp4") {
                for rank in 0..world {
                    let mut native = config(world, rank);
                    native.native_spark_roles = NativeSparkRoles::Mxfp4;
                    let layer = native.selection(7).unwrap();
                    let shard = layer.native_shard().unwrap();
                    let artifacts = cuteafd_core::tp_units::native_spark_artifacts(
                        geometry.hidden as usize, geometry.intermediate as usize, world).unwrap();
                    let artifact = artifacts.iter().find(|artifact| artifact.logical == shard.width).unwrap();
                    assert_eq!(layer.role(), artifact.role, "{family} TP{world} rank {rank}");
                }
            }
        }
    }

    /// A compressed shard must never be routable to the native expert family:
    /// that would silently substitute the native weight format for EXL3.
    #[test]
    fn exl3_compact_shard_reports_no_native_role() {
        for rank in 0..3 {
            let shard = config(3, rank).selection(7).unwrap();
            assert_eq!(shard.layer(), 7);
            // Native roles occupy 0..=7; the sentinel is outside that range, so
            // every `info.role == layer.role()` guard fails loudly instead of
            // matching the spark_tp3 native role by accident.
            assert!(shard.role() > 7, "EXL3 shard reported native role {}", shard.role());
            assert_ne!(shard.role(), crate::shared::spark_topology::SPARK_TP3_ROLE);
            assert_eq!(shard, ExpertLayer::BackboneExl3Tp { layer: 7, rank, world: 3 });
        }
    }

    #[test]
    #[should_panic(expected = "never stage native expert weights")]
    fn exl3_compact_shard_cannot_select_native_staging() {
        let _ = ExpertLayer::BackboneExl3Tp { layer: 0, rank: 0, world: 3 }.expert(0);
    }

    /// Both phase peaks include only future allocations, with each disjoint
    /// transient and retained owner charged once.
    #[test]
    fn worker_admission_counts_every_known_transient_exactly() {
        let mut config = config(4, 0);
        config.capacity = 4096;
        set_model(&mut config, 4096, false, 2);
        let headroom = spark_runtime_headroom(&config, cuteafd_core::expert_geometry(), 10).unwrap();
        let rings = spark_transport_bytes(&config).unwrap();
        let budget = spark_admission_budget(&config, 10, 1, 2, 3, 4).unwrap();
        let exchange = HostExpertExchange::bytes_for(4096).unwrap();
        assert_eq!(exchange, 4096 * (2 * 6 * 4 + 5120 * 2));
        assert_eq!(budget.exchange, exchange);
        assert_eq!(budget.row_indices, 4096 * 4);
        assert_eq!(budget.rings, rings);
        assert_eq!(budget.load_peak, 10 + 1 + 2 + 3 + headroom);
        assert_eq!(budget.endpoint_staging, 2 * (128 + 4096 * 4));
        assert_eq!(budget.serve_peak, 10 + 4 + exchange + 4096 * 4 + rings + budget.endpoint_staging + headroom);
        // The registered rings and the 40 MiB host exchange dominate the serve
        // peak at full capacity.
        assert!(budget.serve_peak > budget.load_peak);
        assert!(rings > exchange);
        assert_eq!(HostExpertExchange::bytes_for(16).unwrap(), 16 * (48 + 10240));
    }

    /// Push and mount run the same live admission on the fixture's allocatable
    /// memory: a push whose ring transient fits still refuses when the serve
    /// peak does not, exactly as mount always has.
    #[test]
    fn push_and_mount_refuse_serve_peak_over_live_allocatable() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let mut config = config(4, 0);
        config.capacity = 4096;
        set_model(&mut config, 4096, false, 2);
        let resident = 1 << 20;
        // Serving owners larger than the push ring keep the two peaks apart.
        let admitted = spark_admission_budget(&config, resident, 1, 2, 3, 256 << 20)?;
        let headroom = spark_runtime_headroom(&config, cuteafd_core::expert_geometry(), resident)?;
        let load = push::load_peak(resident, 3, 3, headroom)?;
        let serve = admitted.serve_peak_for(resident, headroom)?;
        assert_eq!(serve, admitted.serve_peak);
        assert!(load < serve, "fixture must separate the push load peak from the serve peak");
        // Live allocatable between the two peaks: the push load fits, serving does not.
        let total = serve * 2;
        fixture.configure_memory_usage(&library, 0, total, total - (serve - 1))?;
        assert_eq!(library.cuda_allocatable_memory_info()?.0, serve - 1);
        let refused = push::admit(&library, 0, &admitted, resident, headroom, load).unwrap_err();
        assert!(format!("{refused:#}").contains("Spark worker push needs"), "{refused:#}");
        let refused = admit_worker_peak(&library, 0, LoadPath::Mount, admitted.load_peak, admitted.serve_peak)
            .unwrap_err();
        assert!(format!("{refused:#}").contains("Spark worker mount needs"), "{refused:#}");
        // Exactly the serve peak admits both paths and reports the sample.
        fixture.configure_memory_usage(&library, 0, total, total - serve)?;
        assert_eq!(push::admit(&library, 0, &admitted, resident, headroom, load)?, serve);
        assert_eq!(admit_worker_peak(&library, 0, LoadPath::Mount, admitted.load_peak, admitted.serve_peak)?,
            serve);
        // The load peak still binds on its own: a load above live memory refuses
        // even when serving would fit.
        assert!(push::admit(&library, 0, &admitted, resident, headroom, serve + 1).is_err());
        assert!(admit_worker_peak(&library, 0, LoadPath::Mount, serve + 1, admitted.serve_peak).is_err());
        // A push arena larger than the mount plan carries its own serve peak.
        assert!(push::admit(&library, 0, &admitted, resident + 1, headroom, load).is_err());
        Ok(())
    }

    /// The push validation scratch is charged against the read scratch the
    /// caller admitted for mount, never against itself.
    #[test]
    fn push_validation_refuses_above_admitted_read_scratch() -> Result<()> {
        let ring = cuteafd_ffi::push_ring::DEFAULT_SLOTS * cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES;
        assert_eq!(push::load_peak(4096, 512, 512, 64)?, 4096 + ring + 512 + 64);
        let refused = push::load_peak(4096, 513, 512, 64).unwrap_err();
        assert!(format!("{refused:#}").contains("only 512 bytes of read scratch"), "{refused:#}");
        Ok(())
    }

    /// Marks `root` as a SparkNest namespace (ADR-064 root identity) whose
    /// safetensors shards carry hosts, so the real push loaders plan an offer.
    pub(super) fn sparknest_namespace(root: &std::path::Path) -> Result<()> {
        let mark = |path: &std::path::Path, name: &std::ffi::CStr, value: &[u8]| -> Result<()> {
            let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())?;
            // SAFETY: both strings are NUL-terminated and live across the call; the
            // value pointer and length describe one live buffer.
            let status = unsafe { libc::setxattr(path.as_ptr(), name.as_ptr(), value.as_ptr().cast(), value.len(), 0) };
            ensure!(status == 0, "setxattr: {}", std::io::Error::last_os_error());
            Ok(())
        };
        mark(root, c"user.sparknest.cluster", br#"{"me":"spark"}"#)?;
        let mut directories = vec![root.to_path_buf()];
        while let Some(directory) = directories.pop() {
            for entry in std::fs::read_dir(directory)? {
                let path = entry?.path();
                if path.is_dir() { directories.push(path); }
                else if path.extension().is_some_and(|e| e == "safetensors") {
                    mark(&path, c"user.sparknest.hosts", b"spark")?;
                }
            }
        }
        Ok(())
    }

    type PushLoad<'l> = dyn Fn(&NativeExpertServiceConfig, &SparkAdmissionBudget, &mut std::net::TcpStream) -> Result<bool> + Sync + 'l;

    /// Every rank offers to one driver, which stops the group. Returns the outcome, each rank's error and how many
    /// offers the driver prepared.
    fn offer_group(configs: &[NativeExpertServiceConfig], budgets: &[SparkAdmissionBudget], load: &PushLoad)
        -> Result<(cuteafd_core::push_outcome::Outcome, Vec<anyhow::Error>, usize)> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let prepared = AtomicUsize::new(0);
        let (outcome, errors) = std::thread::scope(|scope| -> Result<_> {
            let mut drivers = Vec::new();
            let mut workers = Vec::new();
            for (config, admitted) in configs.iter().zip(budgets) {
                let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
                let driver = std::net::TcpStream::connect(listener.local_addr()?)?;
                let (mut worker, _) = listener.accept()?;
                for stream in [&driver, &worker] {
                    stream.set_read_timeout(Some(std::time::Duration::from_secs(30)))?;
                    stream.set_write_timeout(Some(std::time::Duration::from_secs(30)))?;
                }
                drivers.push(driver);
                workers.push(scope.spawn(move || load(config, admitted, &mut worker)));
            }
            let outcome = cuteafd_transport::worker_selection::push::coordinate_outcome(&mut drivers, |offers| {
                prepared.store(offers.len(), Ordering::SeqCst);
                anyhow::bail!("fixture stops the group before any rank joins")
            })?;
            let errors = workers.into_iter().map(|worker| match worker.join() {
                Ok(Ok(pushed)) => panic!("rank finished a push (pushed={pushed}) without a committed group"),
                Ok(Err(error)) => error,
                Err(_) => panic!("rank panicked"),
            }).collect::<Vec<_>>();
            Ok((outcome, errors))
        })?;
        Ok((outcome, errors, prepared.into_inner()))
    }

    /// Two Spark ranks run a real push loader against one group driver over
    /// the offer protocol. `plan` gives a rank's pushed arena and push load
    /// peak. Live allocatable memory covers every load peak; one rank's serve
    /// peak is then one byte over it, then exactly at it.
    fn assert_serve_peak_declines_push_group_before_allocation(
        fixture: &cuteafd_ffi::native_library_lifetime_fixture::Fixture, library: &NativeLibrary,
        snapshot: &std::path::Path, plan: impl Fn(&NativeExpertServiceConfig) -> Result<(usize, usize)>,
        load: impl Fn(&NativeExpertServiceConfig, &SparkAdmissionBudget, &mut std::net::TcpStream) -> Result<bool> + Sync,
    ) -> Result<()> {
        use crate::shared::experts::rtx::push::PushStartupError;
        use cuteafd_core::push_outcome::Outcome;
        let configs = (0..2).map(|rank| {
            let mut config = config(2, rank);
            config.snapshot = snapshot.into();
            config
        }).collect::<Vec<_>>();
        // Each rank's arena, headroom, and serve peak with no execution workspace.
        let mut ranks = Vec::new();
        for config in &configs {
            let (resident, load) = plan(config)?;
            let headroom = spark_runtime_headroom(config, cuteafd_core::expert_geometry(), resident)?;
            let serve = spark_admission_budget(config, resident, 0, 0, 0, 0)?.serve_peak_for(resident, headroom)?;
            ranks.push((resident, headroom, load, serve));
        }
        let available = ranks.iter().map(|&(_, _, load, serve)| load.max(serve)).max().context("no ranks")?;
        // The workspace sets a rank's serve peak to `available + over`.
        let admitted = |rank: usize, over: usize| -> Result<SparkAdmissionBudget> {
            let (resident, headroom, _, serve) = ranks[rank];
            let budget = spark_admission_budget(&configs[rank], resident, 0, 0, 0, available - serve + over)?;
            assert_eq!(budget.serve_peak_for(resident, headroom)?, available + over);
            Ok(budget)
        };
        fixture.configure_memory_usage(library, 0, 2 * available, available)?;
        assert_eq!(library.cuda_allocatable_memory_info()?.0, available);
        let events = fixture.events()?;
        let load = &load;
        for over in [1, 0] {
            let budgets = [admitted(0, 0)?, admitted(1, over)?];
            let (outcome, errors, prepared) = offer_group(&configs, &budgets, load)?;
            // A rank that may not mount names the coordinator's own cause.
            let uncommitted = |error: &anyhow::Error, cause: &str| matches!(error.downcast_ref::<PushStartupError>(),
                Some(PushStartupError::Uncommitted(Some(named))) if named.contains(cause))
                && format!("{error:#}").starts_with(&format!("required coordinator push did not commit ({cause}"));
            let Outcome::Fallback { group: None, failures } = outcome else {
                panic!("over={over}: the group must fall back before it opens: {outcome:?}");
            };
            if over == 1 {
                // The refusal declines the group while planning: the driver never
                // prepares, and the admitted rank leaves Begin uncommitted.
                assert_eq!(prepared, 0, "a declined group was prepared");
                assert_eq!(failures.len(), 1, "{failures:?}");
                let (rank, reason) = &failures[0];
                assert_eq!(*rank, Some(1), "{reason}");
                assert!(reason.contains("Spark worker push needs") && reason.contains(&format!(
                    "/ {} at serve but only {available} bytes are available", available + 1)), "{reason}");
                assert!(format!("{:#}", errors[1]).contains("Spark worker push needs"), "{:#}", errors[1]);
                assert!(uncommitted(&errors[0], "rank 1: no push offer: "), "{:#}", errors[0]);
                assert!(format!("{:#}", errors[0]).contains("Spark worker push needs"), "{:#}", errors[0]);
            } else {
                // Exactly live memory admits: both ranks offer to the driver.
                assert_eq!(prepared, 2, "{failures:?}");
                assert_eq!(failures, vec![(None, "push setup: fixture stops the group before any rank joins".into())]);
                assert!(errors.iter().all(|error| uncommitted(error,
                    "push setup: fixture stops the group before any rank joins")), "{errors:?}");
            }
            // No rank reached receive: no device or host allocation, no memory charged.
            assert_eq!(fixture.events()?, events, "over={over}: a rank allocated before the group committed");
            assert_eq!(library.cuda_allocatable_memory_info()?.0, available);
        }
        Ok(())
    }

    /// FP8 native push (shared by the MXFP4/NVFP4 and Ergo MXFP4 loaders).
    #[test]
    fn fp8_push_group_declines_before_allocation_when_one_serve_peak_exceeds_live_memory() -> Result<()> {
        use cuteafd_loader_placement::{formats::fp8_experts::ExpertFormat, formats::fp8_experts::Slicing};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let root = tempfile::tempdir_in(fixture.directory())?;
        let catalog = crate::shared::memory::push_fp8::tests::fixture(root.path(), ExpertFormat::Fp8Block128, false)?;
        sparknest_namespace(root.path())?;
        let layers = [(1, Slicing::Padded), (2, Slicing::Padded)];
        let plan = |config: &NativeExpertServiceConfig| -> Result<_> {
            crate::shared::memory::push_fp8::RankPlan::new(&catalog, &layers, config.world, config.rank, usize::MAX)
        };
        assert_serve_peak_declines_push_group_before_allocation(&fixture, &library, root.path(), |config| {
            let plan = plan(config)?;
            let headroom = spark_runtime_headroom(config, cuteafd_core::expert_geometry(), plan.layout.bytes())?;
            let coverage = plan.coverage(catalog.fp8().unwrap(), root.path(), config.world, config.rank)?;
            Ok((plan.layout.bytes(), plan.layout.bytes() + headroom + plan.spark_receiver_bytes(&coverage)?))
        }, |config, admitted, stream| {
            let scratch = plan(config)?.host_scratch;
            Ok(push_fp8::load_layers(&library, &catalog, config, &layers, usize::MAX, scratch, admitted, stream)?.is_some())
        })
    }

    /// A pushed rank has to fit with the ring and the scratch of the push, in its configured budget and in what is free. The list
    /// of what has to arrive counts in the budget only: it is there already when free memory is measured. The buffers that a mount
    /// would read with count in neither. Short serving rings make the push the limit.
    #[test]
    fn a_pushed_fp8_rank_is_held_to_the_peak_of_its_push() -> Result<()> {
        use crate::shared::memory::{push_fp8::RankPlan, weight_arena::ExpectedCoverage};
        use cuteafd_core::push_outcome::Outcome;
        use cuteafd_loader_placement::formats::fp8_experts::{ExpertFormat, Slicing};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let root = tempfile::tempdir_in(fixture.directory())?;
        let catalog = crate::shared::memory::push_fp8::tests::fixture(root.path(), ExpertFormat::Nvfp4, false)?;
        sparknest_namespace(root.path())?;
        let layers = [(1, Slicing::Padded), (2, Slicing::Padded)];
        let ring = cuteafd_ffi::push_ring::DEFAULT_SLOTS * cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES;
        for (depth, push_is_limit) in [(8, false), (1, true)] {
            let mut configs = (0..2).map(|rank| {
                let mut config = NativeExpertServiceConfig { snapshot: root.path().into(), ..config(2, rank) };
                config.model_admission.as_mut().unwrap().rings.depth = depth;
                config
            }).collect::<Vec<_>>();
            let (mut budgets, mut peaks, mut live, mut scratch) = (Vec::new(), Vec::new(), Vec::new(), 0);
            for config in &configs {
                let plan = RankPlan::new(&catalog, &layers, config.world, config.rank, usize::MAX)?;
                let resident = plan.layout.bytes();
                let headroom = spark_runtime_headroom(config, cuteafd_core::expert_geometry(), resident)?;
                let admitted = spark_admission_budget(config, resident, 0, 1 << 30, plan.host_scratch, 0)?;
                let lists = ExpectedCoverage::from_plan(&plan.checked(&catalog, root.path(), config.world, config.rank)?, config.rank as u32)?.heap_bytes();
                // The coordinator plans a Spark with the same lists.
                assert_eq!(plan.coverage(catalog.fp8().unwrap(), root.path(), config.world, config.rank)?.heap_bytes(), lists);
                assert!(lists > 0 && plan.host_scratch > 0);
                let (load, serve) = (resident + ring + lists + plan.host_scratch + headroom, admitted.serve_peak_for(resident, headroom)?);
                assert_eq!(load - lists > serve, push_is_limit, "{load} at load, {serve} at serve");
                assert!(admitted.load_peak > load.max(serve));
                scratch = plan.host_scratch;
                budgets.push(admitted);
                peaks.push(load.max(serve));
                live.push((load - lists).max(serve));
            }
            let (free, cap) = (live[0].max(live[1]), budgets[0].load_peak.max(budgets[1].load_peak));
            // Exactly the free memory that the push still needs under a higher configured budget, and one byte less. Then exactly the
            // budget under plenty of memory, and one byte less. The last has no room for the scratch in what the caller admitted.
            for (measured, last, read, offers, refusal) in [(free, cap, cap, true, String::new()),
                (free - 1, cap, cap, false, format!("only {} bytes are available", free - 1)),
                (2 * cap, peaks[1], cap, true, String::new()),
                (2 * cap, peaks[1] - 1, cap, false, format!("only {} bytes are available", peaks[1] - 1)),
                (2 * cap, cap, scratch - 1, false, format!("only {} bytes of read scratch", scratch - 1))] {
                fixture.configure_memory_usage(&library, 0, 2 * measured, measured)?;
                (configs[0].device_budget, configs[1].device_budget) = (cap, last);
                let load = |config: &NativeExpertServiceConfig, admitted: &SparkAdmissionBudget, stream: &mut std::net::TcpStream| {
                    Ok(push_fp8::load_layers(&library, &catalog, config, &layers, usize::MAX, read, admitted, stream)?.is_some())
                };
                let (outcome, errors, prepared) = offer_group(&configs, &budgets, &load)?;
                assert_eq!(prepared, if offers { 2 } else { 0 }, "{errors:?}");
                let Outcome::Fallback { group: None, failures } = outcome else { panic!("the driver stops the group: {outcome:?}") };
                assert_eq!(failures[0].0.is_none(), offers, "{failures:?}");
                assert!(errors.iter().any(|error| format!("{error:#}").contains(&refusal)), "{refusal}: {errors:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn exl3_push_group_declines_before_allocation_when_one_serve_peak_exceeds_live_memory() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let root = tempfile::tempdir_in(fixture.directory())?;
        let (tensors, _) = qwen4_exl3(2, 4);
        let tensors: Vec<_> = tensors.into_iter().filter(|tensor| !tensor.0.contains(".experts.")
            || tensor.0.contains(".experts.0.")).collect();
        let mut model = qwen4_config(2);
        model["text_config"]["num_experts"] = serde_json::json!(1);
        model["text_config"]["num_experts_per_tok"] = serde_json::json!(1);
        write_snapshot(root.path(), &model, &tensors, None);
        sparknest_namespace(root.path())?;
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        let plan = |config: &NativeExpertServiceConfig| -> Result<_> {
            let plan = crate::shared::memory::push_exl3::RankPlan::new(&catalog, &[0, 1], config.world, config.rank,
                usize::MAX)?;
            let budget = crate::shared::experts::layer::ExpertLoadBudget { resident_bytes: plan.layout.bytes(),
                device_staging_bytes: 0, pinned_host_bytes: 0, read_scratch_bytes: plan.validation.bytes() };
            Ok((plan, budget))
        };
        assert_serve_peak_declines_push_group_before_allocation(&fixture, &library, root.path(), |config| {
            let (plan, _) = plan(config)?;
            let headroom = spark_runtime_headroom(config, cuteafd_core::expert_geometry(), plan.layout.bytes())?;
            Ok((plan.layout.bytes(), push::load_peak(plan.layout.bytes(), plan.validation.bytes(),
                plan.validation.bytes(), headroom)?))
        }, |config, admitted, stream| {
            let (_, budget) = plan(config)?;
            Ok(push::load(&library, &catalog, config, &[0, 1], &[budget; 2], usize::MAX, admitted, stream)?.is_some())
        })
    }

    #[test]
    fn exlr8_push_group_declines_before_allocation_when_one_serve_peak_exceeds_live_memory() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let root = tempfile::tempdir_in(fixture.directory())?;
        cuteafd_loader_placement::plan::testing::exlr8::fixture(root.path(), false);
        sparknest_namespace(root.path())?;
        let plan = |config: &NativeExpertServiceConfig| {
            crate::shared::memory::push_exlr8::RankPlan::new(root.path(), "mixed", &[3], config.world, config.rank,
                usize::MAX)
        };
        assert_serve_peak_declines_push_group_before_allocation(&fixture, &library, root.path(), |config| {
            let plan = plan(config)?;
            let headroom = spark_runtime_headroom(config, cuteafd_core::expert_geometry(), plan.layout.bytes())?;
            Ok((plan.layout.bytes(), push::load_peak(plan.layout.bytes(), 0, 0, headroom)?))
        }, |config, admitted, stream| {
            let plan = plan(config)?;
            let budgets = plan.residencies.iter().map(crate::shared::experts::exlr8::Exlr8Weights::plan).collect::<Result<Vec<_>>>()?;
            Ok(push_exlr8::load(&library, config, &plan.residencies, &budgets, usize::MAX, 0, 0, 0, admitted,
                stream)?.is_some())
        })
    }

    /// Native planes and Qwen4 MoE have no CPU push fixture; the protocol tests
    /// above cover the FP8, EXL3 and EXLR8 push loaders.
    #[test]
    fn native_planes_and_qwen4_push_admit_the_serve_peak_before_their_offer() {
        for (name, source) in [("push_native.rs", include_str!("service/push_native.rs")),
            ("qwen4_moe.rs", include_str!("service/qwen4_moe.rs"))] {
            let admit = source.find("push::admit(library, config.rank, admitted,")
                .unwrap_or_else(|| panic!("{name} skips the shared push admission"));
            assert!(source[admit..].contains("Offer {"), "{name} admits after its offer");
        }
    }

    #[test]
    fn kimi_min_worker_peaks_are_charged_but_zero_onboard_exceeds_110_gib() -> Result<()> {
        use cuteafd_core::ExpertGeometry;
        use cuteafd_loader_kimi_k3::families::kimi_k3;
        use cuteafd_loader_placement::placement::SparkWorkingSet;
        let geometry = ExpertGeometry::KIMI_K3;
        let executions = kimi_k3::spark_executions(3, 1024)?;
        let working = SparkWorkingSet { spark_layers: (1..93).collect(), spark_ranks: 6,
            prefill_lanes: 1, ..Default::default() };
        for rank in 0..6 {
            let mut config = config(6, rank);
            assert_eq!(config.declared_world, SparkWorld::canonical(6)?);
            config.capacity = 1024;
            config.device_budget = 110 << 30;
            set_model(&mut config, 1024, false, 1);
            config.model_admission.as_mut().unwrap().executions = executions.clone();
            let workspace = spark_execution_workspace(&config, |_, _, _, extent| {
                let bytes = kimi_k3::spark::owner_bytes(6, extent)?;
                Ok((bytes.scratch as usize, bytes.io as usize, bytes.pinned_staging as usize))
            })?.total().context("workspace overflow")? as usize;
            // Exact Kimi TP6 (3 x 1024) packed workspace from recorded manifests:
            // decode (29,774,948 scratch + 244,736 io + 8,192 pinned) +
            // prefill (336,360,232 shared slab/private/LUT + 11,780,096 staged io/tables + 442,368 pinned).
            assert_eq!(workspace, 378_610_572);
            let resident = 117_692_170_240;
            let budget = spark_admission_budget_for_geometry(&config, geometry, resident,
                0, 44_826_624, 268_435_456, workspace)?;
            let rings = worker_ring_geometry(&config)?;
            let io = working.rank_io(rank, geometry, 1024, false, rings)?;
            let coordinator = resident as u64 + io.mapped_rings
                + io.host_exchange + io.row_indices + io.endpoint_staging
                + kimi_k3::spark::reserve_bytes(6, 3, 1024)?.total()?
                + cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(resident as u64);
            assert_eq!(budget.headroom as u64,
                cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(resident as u64) + 4096);
            assert_eq!(budget.load_peak, resident + 44_826_624 + 268_435_456 + budget.headroom);
            assert_eq!(budget.serve_peak, resident + workspace + budget.exchange + budget.row_indices
                + budget.rings + budget.endpoint_staging + budget.headroom);
            assert_eq!(coordinator - budget.serve_peak as u64,
                cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_BYTES);
            assert!(budget.load_peak > config.device_budget);
            assert!(budget.serve_peak > config.device_budget);
            assert!(budget.load_peak as u64 <= coordinator);
            assert!(budget.serve_peak as u64 <= coordinator);
            let push = super::push::load_peak(resident, 989_184, 268_435_456, budget.headroom)?;
            assert!(push <= coordinator as usize);
            check_worker_peaks(rank, LoadPath::Push, push,
                budget.serve_peak_for(resident, budget.headroom)?, coordinator as usize)?;

        }
        Ok(())
    }

    #[test]
    #[ignore = "CPU-only real Kimi checkpoint/package preflight; requires CUTEAFD_KIMI_EXL3_SNAPSHOT and CUTEAFD_KIMI_SPARK_PACKAGE; run alone"]
    fn mounted_kimi_min_worker_preflight_matches_coordinator() -> Result<()> {
        use crate::shared::experts::exl3::{execution::Exl3Epilogue, Exl3Weights, worker::Exl3Worker};
        use cuteafd_loader_kimi_k3::families::kimi_k3;
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::KIMI_K3)
            .map_err(|_| anyhow::anyhow!("run mounted Kimi preflight alone"))?;
        let snapshot = PathBuf::from(std::env::var_os("CUTEAFD_KIMI_EXL3_SNAPSHOT").context("checkpoint")?);
        let package = PathBuf::from(std::env::var_os("CUTEAFD_KIMI_SPARK_PACKAGE").context("package")?);
        let mut catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
        cuteafd_loader::expert_catalog_dispatch::select_catalog_draft(&mut catalog, cuteafd_loader_plan::plan::spec::DraftOwnership::None)?;
        for rank in 0..6 {
            let mut config = config(6, rank);
            config.snapshot = snapshot.clone();
            config.capacity = 1024;
            config.device_budget = 110 << 30;
            config.selected_layers = Some((1..93).collect());
            set_model(&mut config, 1024, false, 1);
            config.model_admission.as_mut().unwrap().executions = kimi_k3::spark_executions(3, 1024)?;
            let directory = package.join(format!("tp6-rank{rank}"));
            let segments = Exl3Worker::segments_directory(&directory, Exl3Epilogue::Sum, Default::default());
            let workspace = spark_execution_workspace(&config, |capacity, _, rows, extent| {
                let device = Exl3Worker::plan_for_extent(&directory, capacity, Default::default(), Exl3Epilogue::Sum,
                    crate::shared::experts::exl3::execution::Exl3InputFormat::Fp8K32, Some(extent))?;
                let descriptors = if segments.is_some() && extent.segment_rows().is_some() && extent.staged_rows().is_some() {
                    crate::shared::experts::execution::waves::WaveStaging::pinned_bytes(extent)
                } else { 0 };
                Ok((device, 0, rows as usize * 16 * 8 + descriptors))
            })?.total().context("workspace overflow")? as usize;
            let plans = (1..93).map(|layer| Exl3Weights::plan(&catalog, config.exl3_selection(layer)?))
                .collect::<Result<Vec<_>>>()?;
            let resident = plans.iter().map(|plan| plan.resident_bytes).sum::<usize>();
            let peak = spark_admission_budget(&config, resident,
                plans.iter().map(|plan| plan.device_staging_bytes).max().unwrap(),
                plans.iter().map(|plan| plan.pinned_host_bytes).max().unwrap(),
                plans.iter().map(|plan| plan.read_scratch_bytes).max().unwrap(), workspace)?;
            assert_eq!(resident, 117_692_170_240);
            let planned = spark_execution_workspace(&config, |_, _, _, extent| {
                let bytes = kimi_k3::spark::owner_bytes(6, extent)?;
                Ok((bytes.scratch as usize, bytes.io as usize, bytes.pinned_staging as usize))
            })?.total().context("planned workspace overflow")? as usize;
            assert_eq!(workspace, planned);
            assert_eq!(workspace, 378_610_572);
            assert_eq!(peak.load_peak, resident + 44_826_624 + 268_435_456 + peak.headroom);
            assert_eq!(peak.serve_peak, resident + workspace + peak.exchange + peak.row_indices
                + peak.rings + peak.endpoint_staging + peak.headroom);
            eprintln!("Kimi min real metadata preflight rank={rank}: resident={resident} workspace={workspace} load={} serve={} budget={}",
                peak.load_peak, peak.serve_peak, config.device_budget);
        }
        Ok(())
    }

    #[test]
    fn every_worker_charges_only_future_arena_not_resident_process() -> Result<()> {
        use cuteafd_core::ExpertGeometry;
        for geometry in [ExpertGeometry::DEEPSEEK_V41, ExpertGeometry::DEEPSEEK_V4_FLASH,
            ExpertGeometry::DEEPSEEK_V4_PRO, ExpertGeometry::GLM5,
            ExpertGeometry::GLM5_FLASH, ExpertGeometry::MIMO_V2_FLASH, ExpertGeometry::MIMO_V26_PRO,
            ExpertGeometry::QWEN4, ExpertGeometry::MISTRAL_LARGE4, ExpertGeometry::MUSE_SPARK, ExpertGeometry::STEP5] {
            for world in 1..=8 {
                let mut config = config(world, 0);
                config.model_admission.as_mut().unwrap().executions =
                    cuteafd_loader_kimi_k3::families::kimi_k3::spark_executions(3, 1024)?;
                assert_eq!(spark_runtime_headroom(&config, geometry, 0)? as u64,
                    0);
                assert_eq!(spark_runtime_headroom(&config, geometry, 64 << 30)? as u64,
                    cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(64 << 30));
            }
        }
        for (world, rows) in [(4, 1024), (6, 2752), (8, 1024)] {
            let mut config = config(world, 0);
            config.model_admission.as_mut().unwrap().executions =
                cuteafd_loader_kimi_k3::families::kimi_k3::spark_executions(3, rows)?;
            assert_eq!(spark_runtime_headroom(&config, ExpertGeometry::KIMI_K3, 0)? as u64,
                0);
        }
        Ok(())
    }

    #[test]
    fn typed_owner_workspace_charges_one_prefill_scratch_and_retained_staging() -> Result<()> {
        let mut config = config(4, 0);
        let model = config.model_admission.as_mut().unwrap();
        model.executions = cuteafd_core::SparkExecutions::admit(&[64, 80], 4096, 2752, 3,
            &[1, 80, 4096])?;
        let mut queried = Vec::new();
        let workspace = spark_execution_workspace(&config, |live, compiled, staging_rows, _| {
            queried.push((live, compiled, staging_rows));
            Ok((compiled as usize * 10, live as usize * 2, staging_rows as usize * 8))
        })?;
        assert_eq!(queried, [(64, 80, 64), (80, 80, 80), (4096, 4096, 2752)]);
        assert_eq!(workspace.device_bytes, (80 + 80 + 4096) * 10 + (64 + 80 + 4096) * 2);
        assert_eq!(workspace.pinned_bytes, (64 + 80 + 3 * 2752) * 8);
        let one = spark_admission_budget(&config, 10, 1, 2, 3, 4)?;
        config.model_admission.as_mut().unwrap().executions.prefill.buffered_units = 4;
        let four = spark_admission_budget(&config, 10, 1, 2, 3, 4)?;
        assert_eq!(one.serve_peak, four.serve_peak,
            "already-summed execution workspace must not be multiplied by buffered units");
        Ok(())
    }

    #[test]
    fn registered_ring_bytes_match_the_transport_sizing_rule() {
        let alignment = 4096;
        let depth = 8;
        let slot = 8 << 20;
        let max_frame = 64 << 20;
        // At capacity 4096 the wire frames exceed the 8 MiB minimum slot.
        let request_wire = 96 + 4096 * (40 + 6 * 12 + 5280);
        let response_wire = 96 + 4096 * (4 + 5120 * 2);
        let expected = 2 * depth * (align_up(request_wire, alignment).unwrap()
            + align_up(response_wire, alignment).unwrap());
        assert_eq!(
            spark_ring_bytes(4096, max_frame, depth, slot, alignment, 2).unwrap(),
            expected
        );
        assert!(expected > 900 << 20 && expected < 1100 << 20, "{expected}");
        // At small capacity the 8 MiB minimum slot dominates: 2 endpoints x
        // (64 MiB request + 64 MiB response) = 256 MiB.
        assert_eq!(
            spark_ring_bytes(1, max_frame, depth, slot, alignment, 2).unwrap(),
            256 << 20
        );
        assert_eq!(
            spark_ring_bytes(1, max_frame, depth, slot, alignment, 1).unwrap(),
            128 << 20
        );
        // Depth, endpoints, slot and frame budget are validated.
        assert!(spark_ring_bytes(1, max_frame, 0, slot, alignment, 2).is_err());
        assert!(spark_ring_bytes(1, max_frame, 9, slot, alignment, 2).is_err());
        assert!(spark_ring_bytes(1, max_frame, depth, 0, alignment, 2).is_err());
        assert!(spark_ring_bytes(1, max_frame, depth, slot, alignment, 0).is_err());
        assert!(spark_ring_bytes(1, max_frame, depth, slot, 0, 2).is_err());
        // A frame that cannot fit the configured budget fails before connect.
        assert!(spark_ring_bytes(4096, 1 << 20, depth, slot, alignment, 2).is_err());
    }

    #[test]
    fn worker_admission_peak_overflow_is_rejected() {
        let mut config = config(6, 0);
        config.capacity = 16;
        assert!(spark_admission_budget(&config, usize::MAX, 1, 0, 0, 0).is_err());
        assert!(spark_admission_budget(&config, 1, usize::MAX, 1, 1, 1).is_err());
        assert!(spark_admission_budget(&config, 1, 0, 0, 0, usize::MAX).is_err());
        assert!(HostExpertExchange::bytes_for(0).is_err());
        assert!(HostExpertExchange::bytes_for(4097).is_err());
    }

    #[test]
    fn host_exchange_allocation_matches_its_declared_extents() {
        for capacity in [1u32, 16, 80, 256, 1024, 4096] {
            let exchange = HostExpertExchange::new(capacity).unwrap();
            assert_eq!(exchange.ids.len(), capacity as usize * 6);
            assert_eq!(exchange.routing.len(), capacity as usize * 6);
            assert_eq!(exchange.partials.len(), capacity as usize * 5120 * 2);
            assert_eq!(
                HostExpertExchange::bytes_for(capacity).unwrap(),
                capacity as usize * 6 * 8 + capacity as usize * 10240
            );
        }
    }

    #[test]
    fn narrow_prefill_units_allocate_the_planned_host_exchange() -> Result<()> {
        use cuteafd_core::{SparkEndpoint, SparkIngress};
        use cuteafd_loader_placement::placement::SparkWorkingSet;
        let geometry = cuteafd_core::expert_geometry();
        let working = SparkWorkingSet { spark_layers: vec![3], spark_ranks: 6,
            prefill_lanes: 1, ..Default::default() };
        for (unit_rows, waves) in [(256, 3), (2752, 3), (2048, 4)] {
            for bf16 in [false, true] {
                let mut config = config(6, 0);
                config.capacity = 4096;
                config.bf16_ingress = bf16;
                let model = config.model_admission.as_mut().unwrap();
                model.executions = cuteafd_core::SparkExecutions::admit(&[80, 80], 4096,
                    unit_rows, waves, &[80, 4096])?;
                let ingress = if bf16 { SparkIngress::Bf16 } else { SparkIngress::Fp8K32 };
                model.endpoints = vec![SparkEndpoint { ring_depth: None, capacity: 80, ingress, partial_reply_bytes: None },
                    SparkEndpoint { ring_depth: None, capacity: unit_rows, ingress, partial_reply_bytes: None }];
                model.validate(geometry)?;
                let planned = working.rank_endpoints_io(0, geometry, &model.endpoints, model.rings)?;
                let (exchange, indices) = worker_host_exchange(&config)?;
                let actual = exchange.ids.capacity() * std::mem::size_of::<i32>()
                    + exchange.routing.capacity() * std::mem::size_of::<f32>()
                    + exchange.partials.capacity();
                assert_eq!(actual as u64, planned.host_exchange);
                assert_eq!((indices.capacity() * std::mem::size_of::<u32>()) as u64, planned.row_indices);
                assert_eq!(indices.len(), unit_rows as usize);
                assert!(actual < HostExpertExchange::bytes_for(config.capacity)?);
                let budget = spark_admission_budget(&config, 10, 1, 2, 3, 4)?;
                assert_eq!(budget.exchange, actual);
                assert_eq!(budget.row_indices, indices.capacity() * std::mem::size_of::<u32>());
                let mut extents = Vec::new();
                spark_execution_workspace(&config, |live, compiled, staging, _| {
                    extents.push((live, compiled, staging));
                    Ok((compiled as usize, live as usize, staging as usize))
                })?;
                assert_eq!(extents.last(), Some(&(4096, 4096, unit_rows)),
                    "narrow exchange must not shrink the scratch owner");
            }
        }
        Ok(())
    }

    #[test]
    fn step5_two_rank_clients_admit_all_rings_and_shared_staging_before_allocation() -> Result<()> {
        use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress, SparkRings};
        use cuteafd_loader_placement::placement::SparkWorkingSet;
        use cuteafd_transport::worker_selection::ModelAdmission;
        let geometry = ExpertGeometry::STEP5;
        let endpoint = SparkEndpoint { ring_depth: None, capacity: 640, ingress: SparkIngress::Bf16, partial_reply_bytes: None };
        let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8,
            slot_bytes: 8 << 20, alignment: 4096 };
        let working = SparkWorkingSet { spark_layers: (3..91).collect(), spark_ranks: 6,
            prefill_lanes: 1, ..Default::default() };
        for rank in 0..6 {
            let mut config = config(6, rank);
            config.capacity = 640;
            config.bf16_ingress = true;
            config.device_budget = 104 << 30;
            let mut previous = None;
            for clients in [1, 2] {
                let model = ModelAdmission::for_clients(geometry, endpoint, rings, clients, test_executions(endpoint.capacity, 4096))?;
                let forecast = working.rank_endpoints_io(rank, geometry, &model.endpoints, rings)?;
                config.rdma_endpoints = clients;
                config.model_admission = Some(model);
                assert_eq!(selected_spark_io(&config, geometry, worker_ring_geometry(&config)?)?, forecast);
                assert_eq!(forecast.intake, 640 * (4096 * 4 + 8 * 8));
                assert_eq!(forecast.host_exchange, 640 * (4096 * 2 + 8 * 8));
                assert_eq!(forecast.row_indices, 640 * 4);
                assert_eq!(forecast.mapped_rings, clients as u64 * 134217728);
                assert_eq!(forecast.endpoint_staging, clients as u64 * 2688);
                // Retained bytes and maximum load transient from the first
                // diagnostic; runtime residual remains an estimate, not a census.
                let budget = spark_admission_budget_for_geometry(&config, geometry,
                    100965469184, 0, 5033164800, 0, 199584768)?;
                assert!(199584768 >= forecast.intake);
                assert_eq!(budget.rings as u64, forecast.mapped_rings);
                assert_eq!(budget.exchange as u64, forecast.host_exchange);
                assert_eq!(budget.row_indices as u64, forecast.row_indices);
                assert_eq!(budget.endpoint_staging as u64, forecast.endpoint_staging);
                assert_eq!(budget.load_peak, 100965469184 + 5033164800 + budget.headroom);
                assert!(budget.load_peak <= config.device_budget);
                assert!(budget.serve_peak <= config.device_budget);
                assert!(budget.load_peak < 108 << 30 && budget.serve_peak < 108 << 30);
                if let Some(old) = previous {
                    assert_eq!(budget.serve_peak - old, 134217728 + 2688);
                }
                previous = Some(budget.serve_peak);
                let ring_budget = worker_ring_budget(&config, geometry)?;
                let reservations = (0..clients).map(|_| ring_budget.reserve(134217728))
                    .collect::<Result<Vec<_>>>()?;
                assert_eq!(ring_budget.used(), budget.rings);
                assert!(ring_budget.reserve(1).is_err());
                drop(reservations);
                assert_eq!(ring_budget.used(), 0);
            }
        }
        Ok(())
    }

    #[test]
    fn typed_v41_ring_budget_covers_three_or_four_endpoints() {
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
        for device in [1, 2] {
            let mut config = config(4, 0);
            let mut endpoints = vec![cuteafd_core::SparkEndpoint { ring_depth: None, capacity: 1024,
                ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None }; 2];
            endpoints.extend(std::iter::repeat_n(cuteafd_core::SparkEndpoint { ring_depth: None, capacity: 80,
                ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None }, device));
            let model = cuteafd_transport::worker_selection::ModelAdmission {
                executions: test_executions(1024, 1024), endpoints,
                rings: cuteafd_core::SparkRings { max_frame_bytes: 64 << 20,
                    depth: 8, slot_bytes: 8 << 20, alignment: 4096 }
            };
            model.validate(geometry).unwrap();
            let exact = model.ring_bytes(geometry).unwrap();
            config.model_admission = Some(model);
            let budget = worker_ring_budget(&config, geometry).unwrap();
            assert_eq!(budget.limit(), exact);
            let all = budget.reserve(exact).unwrap();
            assert!(budget.reserve(1).is_err());
            drop(all);
            assert_eq!(budget.used(), 0);
        }
    }

    #[test]
    fn v41_replacement_sequence_enforces_budget() {
        {
            for bf16 in [false, true] {
                let mut config = config(3, 0);
                config.capacity = 1024;
                config.bf16_ingress = bf16;
                set_model(&mut config, 1024, bf16, 2);
                let budget = worker_ring_budget(&config, cuteafd_core::ExpertGeometry::DEEPSEEK_V41).unwrap();
                let bytes = spark_ring_bytes_for_ingress(1024, 64 << 20, 8, 8 << 20, 4096, 1, bf16).unwrap();
                let decode = budget.reserve(bytes).unwrap();
                let prefill = budget.reserve(bytes).unwrap();
                assert_eq!(budget.used(), budget.limit());
                assert!(budget.reserve(bytes).is_err());
                drop(decode);
                let replacement = budget.reserve(bytes).unwrap();
                assert_eq!(budget.peak(), 2 * bytes);
                drop((replacement, prefill));
                assert_eq!(budget.used(), 0);
            }
        }
    }

    #[test]
    fn spark_io_equals_actual_transport_allocation_for_every_family() {
        use cuteafd_core::ExpertGeometry as G;
        use cuteafd_loader_placement::{placement::SparkRingGeometry, placement::SparkWorkingSet};
        let cases = [(G::DEEPSEEK_V41, 2), (G::DEEPSEEK_V4_FLASH, 2),
            (G::DEEPSEEK_V4_PRO, 2), (G::GLM5, 4), (G::GLM5_FLASH, 2),
            (G::QWEN4, 1), (G::MIMO_V2_FLASH, 2), (G::MIMO_V26_PRO, 3)];
        let working = SparkWorkingSet { spark_layers: vec![3], spark_ranks: 4,
            prefill_lanes: 3, ..SparkWorkingSet::default() };
        for (geometry, endpoints) in cases {
            for bf16 in [false, true] {
                for capacity in [1, 1024, 2048, 4096] {
                    for depth in [1, 4, 8] {
                        let rings = SparkRingGeometry { max_frame_bytes: 64 << 20, depth,
                            slot_bytes: 8 << 20, alignment: 4096, endpoints };
                        let (request, response) = cuteafd_transport::protocol_v2::compact_expert_wire_bytes(
                            geometry, capacity, bf16).unwrap();
                        let actual = cuteafd_transport::verbs_host_persistent_ring_bytes(
                            rings.max_frame_bytes, request, response, rings.slot_bytes,
                            rings.alignment, rings.depth).unwrap() * endpoints;
                        let planned = working.rank_io(0, geometry, capacity, bf16, rings)
                            .unwrap().mapped_rings;
                        assert_eq!(planned, actual as u64,
                            "geometry={geometry:?} bf16={bf16} capacity={capacity} depth={depth} endpoints={endpoints}");
                        if geometry == G::GLM5 && bf16 && capacity == 4096 && depth == 8 {
                            assert_eq!(actual, 3_239_837_696);
                        }
                    }
                }
            }
        }
    }

    /// CPU geometry/reservation coverage, not a substitute for measured live
    /// registered-memory peaks on each min/max deployment.
    #[test]
    fn selected_endpoint_planner_runtime_and_peak_agree_across_family_layouts() {
        use cuteafd_core::{ExpertGeometry as G, SparkEndpoint, SparkIngress};
        use cuteafd_loader_placement::placement::SparkWorkingSet;
        for geometry in [G::DEEPSEEK_V41, G::DEEPSEEK_V4_FLASH, G::DEEPSEEK_V4_PRO,
            G::GLM5, G::GLM5_FLASH, G::QWEN4, G::MIMO_V2_FLASH, G::MIMO_V26_PRO] {
            for world in [3, 4, 6] {
                for rtx in [1, 2] {
                    let mut config = config(world, 0);
                    config.capacity = 4096;
                    let mut endpoints = vec![SparkEndpoint { ring_depth: None, capacity: 4096,
                        ingress: SparkIngress::Bf16Decode { rows: 80 }, partial_reply_bytes: None }];
                    endpoints.extend(std::iter::repeat_n(SparkEndpoint { ring_depth: None, capacity: 80,
                        ingress: SparkIngress::Fp8K32, partial_reply_bytes: None }, rtx));
                    endpoints.push(SparkEndpoint { ring_depth: Some(2), capacity: 1024, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None });
                    config.model_admission.as_mut().unwrap().endpoints = endpoints.clone();
                    config.model_admission.as_mut().unwrap().executions = test_executions(4096, 4096);
                    let model = config.model_admission.as_ref().unwrap();
                    model.validate(geometry).unwrap();
                    let working = SparkWorkingSet { spark_layers: vec![3], spark_ranks: world,
                        prefill_lanes: 1, ..Default::default() };
                    let planned = working.rank_endpoints_io(0, geometry, &endpoints, model.rings).unwrap();
                    let budget = worker_ring_budget(&config, geometry).unwrap();
                    let mut reservations = Vec::new();
                    for endpoint in endpoints {
                        let (request, response) = endpoint.wire_bytes(geometry).unwrap();
                        let rings = endpoint.resolved_rings(model.rings).unwrap();
                        let actual = cuteafd_transport::verbs_host_persistent_ring_bytes(
                            rings.max_frame_bytes, request, response, rings.slot_bytes,
                            rings.alignment, rings.depth).unwrap();
                        reservations.push(budget.reserve(actual).unwrap());
                    }
                    assert_eq!(budget.limit() as u64, planned.mapped_rings);
                    assert_eq!(budget.used(), budget.limit());
                    assert_eq!(budget.peak(), budget.limit());
                    assert!(budget.reserve(1).is_err());
                    drop(reservations);
                    assert_eq!(budget.used(), 0);
                    assert_eq!(budget.peak() as u64, planned.mapped_rings);
                }
            }
        }
    }

    #[test]
    fn generic_ring_budget_uses_explicit_endpoints_for_every_format() {
        let mut config = config(4, 0);
        config.capacity = 4096;
        set_model(&mut config, 4096, false, 2);
        for geometry in [cuteafd_core::ExpertGeometry::GLM5,
            cuteafd_core::ExpertGeometry::GLM5_FLASH, cuteafd_core::ExpertGeometry::QWEN4] {
            for bf16 in [false, true] {
                config.bf16_ingress = bf16;
                let mut previous = 0;
                for endpoints in [1, 2, 4] {
                    config.rdma_endpoints = endpoints;
                    set_model(&mut config, 4096, bf16, endpoints);
                    let rings = worker_ring_geometry(&config).unwrap();
                    let expected = selected_spark_io(&config, geometry, rings).unwrap().mapped_rings as usize;
                    let budget = worker_ring_budget(&config, geometry).unwrap();
                    assert_eq!(budget.limit(), expected);
                    assert!(expected < usize::MAX);
                    if previous > 0 { assert_eq!(expected, 2 * previous); }
                    previous = expected;
                    assert!(budget.reserve(expected + 1).is_err());
                }
            }
        }
        config.model_admission = None;
        assert!(worker_ring_geometry(&config).is_err());
    }

    /// The runtime ring budget equals the two-endpoint allowance that admission
    /// already charged, and a peer advertising larger negotiated slots (or a
    /// second oversized endpoint) is rejected before any allocation.
    #[test]
    fn runtime_ring_budget_bounds_aggregate_endpoint_advertisements() {
        use cuteafd_transport::RingBudget;
        let mut config = config(4, 0);
        config.capacity = 4096;
        set_model(&mut config, 4096, false, 2);
        let limit = spark_transport_bytes(&config).unwrap();
        // One capacity-sized endpoint is half the allowance; two fit exactly.
        let rings = crate::shared::placement::spark_rings(config.max_frame_bytes).unwrap();
        let planned_endpoint = spark_ring_bytes(
            config.capacity,
            config.max_frame_bytes,
            rings.depth,
            rings.slot_bytes,
            rings.alignment,
            1,
        )
        .unwrap();
        assert_eq!(limit, 2 * planned_endpoint);
        let budget = RingBudget::new(limit);
        // A peer whose advertised rings are larger than the planned allowance
        // cannot even get one endpoint admitted.
        assert!(budget.reserve(limit + 1).is_err());
        assert_eq!(budget.used(), 0);
        // Two endpoints of a larger negotiated size are bounded in aggregate:
        // the first fits, the second is rejected, and dropping the first
        // releases the credit for a compliant peer.
        let oversize = planned_endpoint + (1 << 20);
        assert!(oversize > planned_endpoint && 2 * oversize > limit);
        let first = budget.reserve(oversize).unwrap();
        assert!(budget.reserve(oversize).is_err());
        assert_eq!(budget.used(), oversize);
        drop(first);
        assert_eq!(budget.used(), 0);
        assert!(budget.reserve(planned_endpoint).is_ok());
    }

    #[test]
    fn ergo_native_topology_keeps_generic_package_gate_and_exact_exported_worlds() {
        let dir = tempfile::tempdir().unwrap();
        cuteafd_loader_ergo::plan::testing::write_ergo_mc_snapshot(dir.path());
        let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
            dir.path(),
            cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact,
        )
        .unwrap();
        let catalog = cuteafd_loader_ergo::plan::families::ergo::read_ergo_spark_catalog_view(&view, 0, 6).unwrap();
        let mut cfg = config(6, 0);
        cfg.snapshot = dir.path().to_path_buf();
        cfg.selected_layers = Some((1..64).collect());
        let layers = cfg.resident_layers(catalog.routed_experts().layers).unwrap();
        // Exported EXL3 K45 MUL1 package admits TP6 and refuses unsupported TP3/TP5.
        crate::shared::spark_topology::require_world(cfg.spark_world().unwrap(), &catalog, &layers).unwrap();
        // Native source registry's TP6 is valid only at the header/topology
        // boundary; module loading still requires actual program exports.
        super::validate_topology(&cfg, &catalog).unwrap();
        for unsupported in [3,5] {
            let mut bad = config(unsupported, 0);
            bad.snapshot = dir.path().to_path_buf();
            bad.selected_layers = Some((1..64).collect());
            assert!(crate::shared::spark_topology::require_world(bad.spark_world().unwrap(), &catalog, &layers).is_err());
            assert!(super::validate_topology(&bad, &catalog).is_err());
        }
    }

    #[test]
    fn ergo_native_mxfp4_topology_accepts_only_exported_k32_worlds() {
        let dir = tempfile::tempdir().unwrap();
        cuteafd_loader_placement::plan::testing::write_ergo_mxfp4_snapshot(dir.path());
        let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
            dir.path(), cuteafd_loader_placement::plan::checkpoint::CoreView::Original).unwrap();
        let catalog = cuteafd_loader_ergo::plan::families::ergo::read_ergo_spark_catalog_view(&view, 0, 4).unwrap();
        for ranks in [2usize,3,4,5,6,7,8] {
            let mut cfg = config(ranks, 0);
            cfg.snapshot = dir.path().to_path_buf();
            cfg.selected_layers = Some(vec![1]);
            let layers = cfg.resident_layers(catalog.routed_experts().layers).unwrap();
            assert!(crate::shared::spark_topology::require_world(cfg.spark_world().unwrap(), &catalog, &layers).is_err(),
                "private registry must not authorize generic package TP{ranks}");
            let native = super::validate_topology(&cfg, &catalog);
            assert_eq!(native.is_ok(), [4,6].contains(&ranks), "TP{ranks}: {native:?}");
        }
    }

}

/// Validate format support and exact physical rank identity before allocation.
fn validate_topology(config: &NativeExpertServiceConfig, catalog: &OfficialV41Catalog) -> Result<()> {
    let world = config.spark_world()?;
    let layers = config.resident_layers(catalog.routed_experts().layers)?;
    if catalog.routed_experts().geometry()?.family() == Some("ergo") {
        // Ergo uses the packaged EXL3 K45 MUL1 grouped backend by default on EXL3 TP6
        // (`ERGO_SPARK_EXL3=grouped`), and the source-locked native registry for MXFP4
        // and legacy/non-TP6 EXL3 (`ERGO_SPARK_EXL3=rank`).
        crate::shared::spark_topology::require_wire(world, catalog)?;
        let tp = world.topology().tp() as usize;
        cuteafd_core::resolve_ergo_spark_exl3_mode(catalog.exl3().is_some(), tp)?;
        let headers = cuteafd_loader::plan::files::open_role(catalog.snapshot(),
            cuteafd_loader_plan::plan::files::ReadRole::Spark { rank: 0, world: tp })?;
        cuteafd_loader::plan::experts::checkpoint_ergo_native_recipe(&headers, tp, &layers)?;
    } else {
        crate::shared::spark_topology::require_world(world, catalog, &layers)?;
    }
    ensure!(config.world == world.topology().world_size() && config.rank < config.world,
        "Spark worker rank/world differs from its declared topology");
    if catalog.exlr8_codec() != Some(Exlr8Codec::E4m3V2) {
        ensure!(
            config.exlr8_prefill_activations == crate::shared::experts::exlr8::Exlr8PrefillActivations::A16,
            "EXLR8 prefill activations require an EXLR8 checkpoint"
        );
    }
    Ok(())
}

impl NativeExpertServiceConfig {
    /// The Ergo reply phases this worker resolved when it opened its checkpoint.
    fn ergo_replies(&self) -> Result<cuteafd_loader_ergo::families::ergo::replies::ErgoPhases> {
        self.ergo_replies.context("Ergo reply phases are resolved when the Spark worker opens its checkpoint")
    }

    fn compiled_capacity(&self) -> Result<u32> {
        Ok(self.model_admission.as_ref().context("expert extent requires coordinator model admission")?.compiled_capacity())
    }

    /// Only exact coordinator-selected absolute IDs may become resident.
    pub(super) fn resident_layers(&self, layers: usize) -> Result<Vec<usize>> {
        let selected = self.selected_layers.as_ref().context("expert ownership requires coordinator selection")?;
        ensure!(selected.windows(2).all(|pair| pair[0] < pair[1])
            && selected.iter().all(|&layer| layer < layers),
            "selected worker layers are outside checkpoint or not ordered and unique");
        Ok(selected.clone())
    }

    fn spark_world(&self) -> Result<SparkWorld> {
        ensure!(self.declared_world.topology().world_size() == self.world,
            "Spark worker world differs from its declared topology");
        Ok(self.declared_world)
    }

    /// Every rank holds one TP slice of every expert of its layers and serves
    /// the same canonical request.
    fn selection(&self, layer: usize) -> Result<ExpertLayer> {
        let world = self.spark_world()?.topology().world_size();
        ensure!(self.rank < world, "Spark worker rank is outside its world");
        let rank = self.rank;
        Ok(match (world, self.native_spark_roles) {
            (4, _) => ExpertLayer::Backbone { layer, rank },
            (2, NativeSparkRoles::None | NativeSparkRoles::Nvfp4) => ExpertLayer::BackboneTp2 { layer, rank },
            (_, NativeSparkRoles::Mxfp4 | NativeSparkRoles::Nvfp4) =>
                ExpertLayer::BackboneSparkTp { layer, rank, world },
            (_, NativeSparkRoles::None) => ExpertLayer::BackboneExl3Tp { layer, rank, world },
        })
    }

    fn exl3_selection(&self, layer: usize) -> Result<ExpertLayer> {
        let world = self.spark_world()?.topology().world_size();
        ensure!(self.rank < world, "Spark worker rank is outside its world");
        // Spark EXL3 always uses the compressed-shard variant. Coordinator
        // BackboneTp2 keeps its separate legacy layout and arithmetic.
        Ok(ExpertLayer::BackboneExl3Tp { layer, rank: self.rank, world })
    }

    /// Resolve this rank's EXL3 AOT package for the running checkpoint's
    /// decoder tiers, codebook and family. An explicit --exl3-aot-dir is used verbatim.
    fn exl3_directory_for(
        &self,
        tiers: &[usize],
        codebook: cuteafd_loader_io::Exl3Codebook,
        layout: &str,
    ) -> PathBuf {
        self.exl3_aot_dir.clone().unwrap_or_else(|| {
            crate::shared::experts::exl3::aot_layout_directory_for(&self.library, tiers, codebook, layout)
        })
    }

    /// The export sibling each capacity of a `codebook` checkpoint runs: the programs the
    /// coordinator's plan priced, never one this rank resolves from its own package. FITQ's plan always
    /// seals one; any other checkpoint's only when it is int8 (`SparkAdmission::with_fitq_prefill`).
    pub fn exl3_exports(&self, codebook: cuteafd_loader_io::Exl3Codebook)
        -> Result<crate::shared::experts::exl3::execution::Exl3Exports> {
        ensure!(self.fitq_programs.is_some() || !codebook.is_fitq(),
            "the coordinator's Spark selection names no FITQ routed program policy");
        let programs = self.fitq_programs.unwrap_or_else(|| cuteafd_loader_placement::plan::fitq_prefill::Policy::Exact.into());
        Ok(crate::shared::experts::exl3::execution::Exl3Exports { schedule: self.exl3_schedule,
            prefill: programs.prefill.into(), int8_decode: programs.decode.routed() })
    }

    fn exl3_directory(&self, catalog: &OfficialV41Catalog) -> Result<PathBuf> {
        let layer = *self.resident_layers(catalog.routed_experts().layers)?.first()
            .context("EXL3 package selection requires a resident layer")?;
        let plan = crate::shared::experts::exl3::planned_residency(catalog,
            self.exl3_selection(layer)?)?;
        Ok(self.exl3_directory_for(&plan.tiers, plan.codebook, &plan.aot_layout()))
    }

    fn validate_exl3_residency(&self, catalog: &OfficialV41Catalog, directory: &std::path::Path) -> Result<()> {
        let geometry = catalog.routed_experts().geometry()?;
        for layer in self.resident_layers(catalog.routed_experts().layers)? {
            let plan = crate::shared::experts::exl3::planned_residency(catalog,
                self.exl3_selection(layer)?)?;
            crate::shared::experts::exl3::worker::Exl3Worker::validate_planned_residency(
                directory, self.capacity, self.exl3_exports(plan.codebook)?, &plan, geometry)?;
        }
        Ok(())
    }
}

#[cfg(any(test, feature = "test-support"))]
pub fn assert_push_peak(resident: usize, validation: usize, scratch: usize,
    headroom: usize, peak: usize) -> Result<()> {
    assert_eq!(push::load_peak(resident, validation, scratch, headroom)?, peak);
    check_worker_peaks(0, LoadPath::Push, peak, 0, peak)?;
    assert!(check_worker_peaks(0, LoadPath::Push, peak, 0, peak - 1).is_err());
    Ok(())
}

#[cfg(test)]
mod fitq2_service_tests {
    use super::*;
    use cuteafd_core::{ExpertActivation, ExpertGeometry, Exl3RowPolicy, SparkEndpoint, SparkIngress};
    use cuteafd_loader_io::{
        formats::exl3_storage::{FITQ_Q2K3P5, FITQ_Q3K2P5},
        Exl3Codebook,
    };
    use cuteafd_loader_placement::plan::{
        checkpoint::{CheckpointView, CoreView},
        fitq_prefill::Policy,
    };
    use cuteafd_transport::worker_selection::{ModelAdmission, WorkerIdentity, WorkerSelection};

    pub(super) fn test_service_config(
        snapshot: PathBuf,
        library: PathBuf,
        exl3_aot_dir: Option<PathBuf>,
        world: usize,
        rank: usize,
    ) -> Result<NativeExpertServiceConfig> {
        Ok(NativeExpertServiceConfig {
            attention: crate::cli::CoreViewArgs {
                core_view: CoreView::Original,
                ..Default::default()
            },
            encoder: None,
            audio_encoder: None,
            sidecars: None,
            library,
            exl3_aot_dir,
            exl3_schedule: crate::shared::experts::exl3::execution::Exl3Schedule::Default,
            fitq_programs: None,
            fp8_package: None,
            snapshot,
            exlr8_manifest: None,
            exlr8_prefill_activations: crate::shared::experts::exlr8::Exlr8PrefillActivations::A16,
            rank,
            world,
            model_admission: None,
            selected_layers: None,
            capacity: 64,
            device_budget: 128usize << 30,
            max_frame_bytes: 0,
            rdma_endpoints: 0,
            declared_world: crate::shared::spark_topology::world(world)?,
            native_spark_roles: NativeSparkRoles::None,
            bf16_ingress: true,
            ergo_replies: None,
            fitq_slot_class: None,
        })
    }

    fn write_sm121_fitq2_manifests(
        dir: &std::path::Path,
        geometry: ExpertGeometry,
        tiers: &[usize],
        intermediate: usize,
        experts: usize,
        abi_version: u64,
        compute: [u64; 2],
        tile_order: &str,
    ) -> Result<()> {
        let caps = Exl3RowPolicy::for_geometry(geometry).capacities(64)?;
        let activation = match geometry.activation {
            ExpertActivation::SiluUnclamped => "silu",
            ExpertActivation::ClampedRelu2 => "clamped_relu2",
            _ => "silu",
        };
        for cap in caps {
            let cap_dir = dir.join(format!("m{cap}"));
            std::fs::create_dir_all(&cap_dir)?;
            let routed = cap as usize * geometry.topk as usize;
            let hidden = geometry.hidden as usize;
            let doc = serde_json::json!({
                "schema": "cuteafd.v41-exl3-aot.v1",
                "sparkinfer_revision": "test-rev",
                "compute": compute,
                "sms": 48,
                "capacity": cap,
                "decode_capacity": cap <= crate::shared::experts::exl3::execution::Exl3Prefill::DECODE_ROWS,
                "hidden": hidden,
                "intermediate": intermediate,
                "experts": experts,
                "top_k": geometry.topk,
                "output_dtype": "bf16",
                "activation": activation,
                "codebook": "fitq",
                "fitq_abi": abi_version,
                "fitq2_routed_layout": tile_order,
                "bits": tiers,
                "swiglu_limit": geometry.swiglu_limit(),
                "direct": false,
                "route_block": 8,
                "tile": [64, 256, 64, 256],
                "blocks_per_sm": 1,
                "trellis_lut": { "file": "trellis_lut.bin", "bytes": 4096, "sha256": "00" },
                "objects": [
                    { "label": "v41_exl3_core", "pointer_slots": ["up_suh_ptr"], "scalar_slots": ["active_m"] },
                    { "label": "v41_exl3_sum", "pointer_slots": ["fc2_ptr", "output_ptr"], "scalar_slots": ["active_m"] }
                ],
                "buffers": {
                    "fc2": { "bytes": routed * hidden * 2, "dtype": "torch.float16", "allocation": "fc2", "zero_on_create": false },
                    "output": { "bytes": cap as usize * hidden * 2, "dtype": "torch.bfloat16", "allocation": "output", "zero_on_create": false },
                    "workspace": { "bytes": 1024, "dtype": "torch.int32", "allocation": "workspace", "zero_on_create": true }
                }
            });
            std::fs::write(cap_dir.join("v41_exl3.json"), serde_json::to_vec_pretty(&doc)?)?;
        }
        Ok(())
    }

    fn write_nemochonk_nano_fitq2_snapshot(dir: &std::path::Path, block: Option<u64>, second_code: &str) -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::fixture::{
            generate_sparse_checkpoint, FixtureLinearSpec,
        };
        let geom = ExpertGeometry::NEMOCHONK_NANO;
        let latent = geom.hidden as usize;
        let inter = geom.intermediate as usize;
        let experts = geom.experts as usize;
        let mut linears = Vec::with_capacity(2 * experts * 2);
        for sub in [1usize, 3usize] {
            for e in 0..experts {
                let code = if e % 2 == 0 { "fq2p5" } else { second_code };
                linears.push(FixtureLinearSpec {
                    record_name: format!("layers.{sub}.experts.{e}.w1.weight"),
                    layer: sub as i64,
                    role: "routed_up".into(),
                    shape: [inter, latent],
                    code: code.into(),
                    sign_in: format!("s_{sub}_{e}_in"),
                    shard: 0,
                });
                linears.push(FixtureLinearSpec {
                    record_name: format!("layers.{sub}.experts.{e}.w2.weight"),
                    layer: sub as i64,
                    role: "routed_down".into(),
                    shape: [latent, inter],
                    code: code.into(),
                    sign_in: format!("s_{sub}_{e}_mid"),
                    shard: 0,
                });
            }
        }
        let mut signs = Vec::with_capacity(2 * experts * 2);
        for sub in [1usize, 3usize] {
            for e in 0..experts {
                signs.push((format!("s_{sub}_{e}_in"), latent, sub as i64, 0usize));
                signs.push((format!("s_{sub}_{e}_mid"), inter, sub as i64, 0usize));
            }
        }
        let sign_refs: Vec<(&str, usize, i64, usize)> = signs
            .iter()
            .map(|(n, l, s, o)| (n.as_str(), *l, *s, *o))
            .collect();
        generate_sparse_checkpoint(
            dir,
            1,
            geom.layers as usize,
            Some(block),
            &sign_refs,
            &linears,
            &[],
        );
        let mut cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let obj = cfg.as_object_mut().context("config.json must be object")?;
        obj.insert("n_layers".into(), serde_json::json!(geom.layers));
        obj.insert("dim".into(), serde_json::json!(3072));
        obj.insert("vocab_size".into(), serde_json::json!(131072));
        obj.insert(
            "moe".into(),
            serde_json::json!({
                "num_experts": experts,
                "num_experts_per_tok": geom.topk,
                "expert_latent_dim": latent,
                "expert_hidden_dim": inter
            }),
        );
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
        Ok(())
    }

    /// `Weights::execution` opens the package its rank was admitted with, and that is the package the
    /// deployment preflight looks for on the Spark: for a pair, and for slot packages, whose layers hold
    /// codes that name no package (three codes, or one of them alone). The package root is empty, so
    /// every execution stops at the first manifest and names it, before it touches the library.
    #[test]
    fn fitq2_spark_executions_use_the_admitted_package_the_preflight_checks() -> Result<()> {
        use crate::shared::experts::{exl3::Exl3Weights, service::modules::WarmModules};
        use cuteafd_loader_io::formats::{
            exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2},
            fitq2::slots::SlotClass,
        };
        use cuteafd_loader_placement::{formats::fitq2::ExpertTileOrder, plan::fitq_prefill::Request};
        use cuteafd_loader_plan::plan::{
            deployment::{DeploymentOptions, DeploymentSpec},
            testing::SimulatedHost,
            Family, PlanInput, PlanOptions,
        };
        use cuteafd_loader_qwen4::families::qwen4::fitq2::{
            package_name,
            test_fixture::{
                install_fitq2_program_bank, install_fitq2_slot_program_bank, write_qwen4_fitq2_snapshot,
                Qwen4Fitq2FixtureSpec,
            },
            QWEN4_FITQ2_3BPW_PAIR,
        };
        static FAMILIES: [&dyn Family; 1] = [&cuteafd_loader_qwen4::plan::families::qwen4_moe::QWEN4_MOE];
        let library = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?.load()?;
        let owners = cuteafd_core::SparkExecutions::admit(&[64], 64, 64, 1, &cuteafd_core::EXL3_CAPACITIES)?;

        for slots in [false, true] {
            let snapshot = tempfile::tempdir()?;
            let mut spec = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR);
            if slots {
                spec.routed_codes = vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2];
                spec.layer_routed_codes.insert(1, vec![FITQ_FQ2]);
            }
            write_qwen4_fitq2_snapshot(snapshot.path(), &spec)?;
            let bank = tempfile::tempdir()?;
            let (menu, manifest) = if slots {
                (SlotClass::L.menu(), install_fitq2_slot_program_bank(bank.path(), SlotClass::L, ExpertTileOrder::InputMajor)?)
            } else {
                (&QWEN4_FITQ2_3BPW_PAIR[..],
                    install_fitq2_program_bank(bank.path(), QWEN4_FITQ2_3BPW_PAIR, true, false, 1, true)?)
            };

            // What the launcher's preflight looks for on each Spark.
            let mut layout = SimulatedHost::raptor().layout();
            layout.rtx_bytes = vec![96 << 30];
            layout.spark_bytes = 128 << 30;
            layout.spark_rank_bytes = vec![128 << 30; 8];
            layout.workspace_manifest = Some(manifest);
            layout.fitq_prefill = Request::Auto;
            layout.fitq_decode = cuteafd_loader_placement::plan::fitq_decode::Request::EXACT;
            layout.native_mtp_layers = 0;
            let report = PlanInput::open_with_families(snapshot.path(), &FAMILIES)?.plan_spark_count(
                &PlanOptions {
                    spark_budget_bytes: Some(128 << 30),
                    inventory_host_memory: Some((256 << 30, 192 << 30)),
                    layout: Some(layout),
                    ..Default::default()
                }, 6, Some(2))?;
            let options = DeploymentOptions { rtx_gpus: 1, speculator: "off".into(), ..Default::default() };
            let deployment = DeploymentSpec::from_report(&report, &options)?;
            let checked = deployment.artifact_requirements.spark_packages;
            assert_eq!(checked.keys().collect::<Vec<_>>(), [&format!("exl3/{}", package_name(menu))]);

            let view = CheckpointView::select(snapshot.path(), CoreView::Original)?;
            let root = tempfile::tempdir()?;
            for rank in 0..2 {
                let mut config = test_service_config(snapshot.path().into(),
                    root.path().join("libcuteafd_native.so"), None, 2, rank)?;
                let experts = Experts::open(&config, &view, "qwen4_moe")?;
                let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected the FITQ 2.0 worker") };
                config.selected_layers = Some(vec![0, 1]);
                config.fitq_programs = Some(Policy::Exact.into());
                let admitted = source.package_directory(&config)?;
                let (package, layouts) = checked.iter().next().context("no Spark package to check")?;
                assert_eq!(admitted.join("m1"), root.path().join(package).join(&layouts[rank]));
                let (_, plan) = source.plan_rank_staging(&config, ExpertTileOrder::InputMajor)?;
                let mut modules = WarmModules::Fitq2 {
                    modules: None,
                    packages: source.packages(&config)?,
                    prepared: None,
                };
                assert_eq!(plan.residencies.len(), 2);
                for residency in plan.residencies {
                    let tiers = residency.tiers.clone();
                    let layer = Exl3Weights::fitq2_spark_without_storage(residency, ExpertTileOrder::InputMajor);
                    let weights = backend::Weights::Exl3(std::rc::Rc::new(vec![layer]));
                    for extent in owners.owners() {
                        config.capacity = extent.capacity;
                        let refused = weights.execution(&library, &config, extent.compiled, extent, usize::MAX, &mut modules,
                            experts.epilogue(), None).err().context("an execution without a package")?;
                        assert!(format!("{refused:#}").contains(&format!("{}/m", admitted.display())),
                            "codes {tiers:?}, expected {}: {refused:#}", admitted.display());
                    }
                }
            }
        }
        Ok(())
    }

    /// Start one Spark rank as the worker does, up to its bound execution owners, without peers or an
    /// RTX card: admission, module warm-up, weight mount, then every decode and prefill owner. Run it alone
    /// in a fresh process per rank, with the native library in place beside its `exl3/` packages.
    #[test]
    #[ignore = "requires an SM121 GPU, CUTEAFD_FITQ2_SNAPSHOT (Qwen4 MoE), CUTEAFD_NATIVE_LIB (beside its exl3/ packages), \
        CUTEAFD_FITQ2_WORLD and CUTEAFD_FITQ2_RANK"]
    fn fitq2_spark_worker_starts_on_a_device() -> Result<()> {
        use crate::shared::experts::service::modules::WarmModules;
        use cuteafd_loader_plan::plan::{
            layout::spark_rings_for_ranks,
            spark_executions::{admit_family, SparkBackend},
        };
        let var = |name: &str| std::env::var(name).with_context(|| format!("{name} is not set"));
        let (snapshot, native) = (var("CUTEAFD_FITQ2_SNAPSHOT")?, var("CUTEAFD_NATIVE_LIB")?);
        let (world, rank): (usize, usize) = (var("CUTEAFD_FITQ2_WORLD")?.parse()?, var("CUTEAFD_FITQ2_RANK")?.parse()?);
        let geometry = ExpertGeometry::QWEN4_MOE;
        // SAFETY: this opt-in test loads only operator-selected build artifacts.
        let library = unsafe { NativeLibrary::load_for_experts(&native, geometry)? };
        library.cuda_set_device(0)?;
        let view = CheckpointView::select(std::path::Path::new(&snapshot), CoreView::Original)?;
        let topology = crate::shared::spark_topology::world(world)?;
        let backend = SparkBackend::Exl3(Exl3RowPolicy::for_geometry(geometry));
        let layers = (0..geometry.layers as usize).collect::<Vec<_>>();
        for prefill in [Policy::Exact, Policy::Int8] {
            let executions = admit_family("qwen4_moe", &backend.exports(), Some(backend.decode_handoff_rows(64)), 2752, 3)?;
            let endpoint = SparkEndpoint { ring_depth: None, capacity: executions.capacity(), ingress: SparkIngress::Bf16,
                partial_reply_bytes: None };
            let model = ModelAdmission::for_clients(geometry, endpoint, spark_rings_for_ranks(world)?, 1, executions)?;
            let identity = WorkerIdentity::from_view_programs(&view, geometry, topology, None, None)?;
            let selection = WorkerSelection::new(identity, &layers)?.with_model(model.clone())?.with_fitq_prefill(prefill);
            let mut config = test_service_config(snapshot.clone().into(), native.clone().into(), None, world, rank)?;
            config.device_budget = library.cuda_allocatable_memory_info()?.0;
            let experts = Experts::open(&config, &view, "qwen4_moe")?;
            experts.require_wire(topology)?;
            experts.admit_selection(&mut config, &selection)?;
            let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected the FITQ 2.0 worker") };
            let mut modules = WarmModules::load_fitq2(&library, source, &config, None)?;
            let prepared = modules.take_fitq2_plan()?;
            let tiers = prepared.rank_plan.residencies.iter().map(|r| r.tiers.clone()).collect::<std::collections::BTreeSet<_>>();
            let (weights, mut remaining) = backend::load_fitq2(&library, source, &config, prepared, None)?;
            library.release_sync_h2d_staging()?;
            assert_eq!(weights.layer_ids()?, layers);
            weights.validate_ingress(&library, &model)?;
            let device_bytes = || cuteafd_ffi::memory_ledger::snapshot().total(cuteafd_ffi::memory_ledger::Space::Device, 0);
            // The widest owner consumes the warmed modules, as in the worker.
            let mut extents = model.executions.owners().collect::<Vec<_>>();
            extents.rotate_right(1);
            let mut owners = Vec::new();
            for extent in extents {
                let before = device_bytes();
                let mut owner_config = config.clone();
                owner_config.capacity = extent.capacity;
                let mut execution = weights.execution(&library, &owner_config, extent.compiled, extent, remaining, &mut modules,
                    experts.epilogue(), None)?;
                execution.defer(usize::from(extent.buffered_units), extent.staging_rows as usize, extent.owner)?;
                execution.prepare_waves(extent)?;
                for index in 0..layers.len() { execution.bind_layer(&weights, index)?; }
                remaining = remaining.checked_sub(device_bytes().saturating_sub(before))
                    .context("Spark execution owners exceed admitted workspace")?;
                owners.push(execution);
            }
            println!("rank {rank}/{world} {prefill:?}: {} layers, {} owners, codes {tiers:?}", layers.len(), owners.len());
        }
        Ok(())
    }

    #[test]
    fn spark_int8_decode_enforces_native_blocks_in_admission_and_staging() -> Result<()> {
        use cuteafd_loader_placement::{
            formats::fitq2::ExpertTileOrder,
            placement::SparkWorkingSet,
            plan::{fitq_decode::{NoInt8, RoutedPrograms}, testing::{qwen4_config, qwen4_exl3, write_snapshot}},
        };
        let geometry = ExpertGeometry::NEMOCHONK_NANO;
        let programs = RoutedPrograms { decode: Policy::Int8, ..Policy::Exact.into() };
        let model = ModelAdmission::new(vec![SparkEndpoint { ring_depth: None, capacity: 64,
            ingress: SparkIngress::Bf16, partial_reply_bytes: None }],
            cuteafd_loader_plan::plan::layout::configured_spark_rings()?,
            cuteafd_core::SparkExecutions::admit(&[16, 64], 64, 64, 1, &[1, 16, 64])?)?;

        for block in [Some(128), Some(64), None] {
            let dir = tempfile::tempdir()?;
            write_nemochonk_nano_fitq2_snapshot(dir.path(), block, "fq3p5")?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let mut cfg = test_service_config(dir.path().to_owned(), dir.path().join("libcuteafd_native.so"), None, 2, 0)?;
            let experts = Experts::open(&cfg, &view, "nemochonk")?;
            let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected native FITQ") };
            let id = WorkerIdentity::from_view_programs(&view, geometry, cfg.spark_world()?, None, None)?;
            let selection = WorkerSelection::new(id, &[1])?.with_model(model.clone())?.with_fitq_programs(programs)?;
            let admission = experts.admit_selection(&mut cfg, &selection);
            if block == Some(128) {
                // Check the admitted seal before setting up the direct staging test below.
                let exports = cfg.exl3_exports(cuteafd_loader_io::Exl3Codebook::FitqF32)?;
                assert_eq!(exports.programs(), programs);
                for (lane, caps) in model.executions.decode.iter().zip([&[1, 16][..], &[1, 16, 64]]) {
                    let bound: Vec<_> = exports.capacities(lane.capacity)?.into_iter()
                        .map(|cap| exports.directory(dir.path(), cap)).collect();
                    let expected: Vec<_> = caps.iter().map(|cap| dir.path().join(format!("m{cap}-a8-decode"))).collect();
                    assert_eq!(bound, expected);
                }
            }
            // Even a direct staging caller must enforce the selected decode program's block size.
            cfg.fitq_programs = Some(programs);
            cfg.selected_layers = Some(vec![1]);
            let staged = source.plan_rank_staging(&cfg, ExpertTileOrder::InputMajor);
            if block == Some(128) {
                admission?;
                staged?;
                let plain = tempfile::tempdir()?;
                let (tensors, _) = qwen4_exl3(3, 4);
                write_snapshot(plain.path(), &qwen4_config(3), &tensors, None);
                let catalog = Experts::Catalog(cuteafd_loader::read_expert_catalog(plain.path())?);
                assert!(catalog.admit_selection(&mut cfg, &selection).unwrap_err().to_string().contains("native FITQ"));
            } else {
                for error in [admission.unwrap_err(), staged.err().context("invalid block staged")?] {
                    assert!(format!("{error:#}").contains("a8_block_size=128"), "{error:#}");
                }
            }
        }
        // Class H's own INT8 decode has no fq5 and fq5p5: the Spark refuses it before it reads a weight.
        for code in ["fq5", "fq5p5"] {
            let dir = tempfile::tempdir()?;
            write_nemochonk_nano_fitq2_snapshot(dir.path(), Some(128), code)?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            if code == "fq5" {
                use cuteafd_loader_io::formats::{exl3_storage::FITQ_Q3K5, fitq2::slots::SlotClass};

                let mut cfg = test_service_config(dir.path().to_owned(), dir.path().join("libcuteafd_native.so"), None, 2, 0)?;
                let experts = Experts::open(&cfg, &view, "nemochonk")?;
                let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected native FITQ") };
                assert_eq!(source.tiers, SlotClass::H.menu());
                assert!(!source.tiers.contains(&FITQ_Q3K5));
                let id = WorkerIdentity::from_view_programs(&view, geometry, cfg.spark_world()?, None, None)?;
                let selection = WorkerSelection::new(id, &[1])?;
                let int8 = selection.clone().with_model(model.clone())?.with_fitq_programs(programs)?;
                experts.admit_selection(&mut cfg, &int8)?;
                let (package, order) = (tempfile::tempdir()?, ExpertTileOrder::InputMajor);
                crate::shared::placement::fitq2_fixture::write_spark_fitq2_slot_package(package.path(), geometry, 2, 1,
                    SlotClass::H, order, &[1, 80, 128, 256], "bf16", false)?;
                crate::shared::experts::rtx::exl3::fitq2::fixture::write_slot_a8_decode(package.path(), geometry, 2,
                    [SlotClass::H; 2], order, true)?;
                let err = source.validate_package_and_tile_order(&cfg, package.path()).unwrap_err();
                assert!(err.is::<NoInt8>(), "{err:#}");

                let exact = selection.with_model(ModelAdmission {
                    executions: cuteafd_core::SparkExecutions::admit(&[64], 64, 64, 1, &cuteafd_core::EXL3_CAPACITIES)?,
                    ..model.clone()
                })?.with_fitq_prefill(Policy::Exact);
                experts.admit_selection(&mut cfg, &exact)?;
                let (layers, _) = source.plan_rank_staging(&cfg, ExpertTileOrder::InputMajor)?;
                assert!(layers[0].1.tiers.iter().any(|t| t.marker as usize == FITQ_Q3K5));
            }
        }
        Ok(())
    }

    #[test]
    fn fitq2_spark_worker_opens_admits_and_plans_qwen4_and_nemochonk_and_fails_closed() -> Result<()>
    {
        use cuteafd_loader_qwen4::families::qwen4::fitq2::{
            test_fixture::{write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec},
            QWEN4_FITQ2_3BPW_PAIR,
        };

        // 1. Qwen4 MoE native FITQ 2.0 (3bpw): open, require_wire, admit_selection, tp2 & tp8 EP2xTP4.
        let q_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            q_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let q_view = CheckpointView::select(q_dir.path(), CoreView::Original)?;
        let q_lib = q_dir.path().join("libcuteafd_native.so");
        let mut q_cfg2 = test_service_config(q_dir.path().to_path_buf(), q_lib.clone(), None, 2, 0)?;
        let q_experts = Experts::open(&q_cfg2, &q_view, "qwen4_moe")?;
        let Experts::Fitq2(q_src) = &q_experts else {
            anyhow::bail!("expected Experts::Fitq2 for Qwen4 MoE FITQ 2.0");
        };
        assert_eq!(q_experts.geometry()?, ExpertGeometry::QWEN4_MOE);
        assert_eq!(q_experts.native_spark_roles(), NativeSparkRoles::None);
        assert_eq!(
            q_experts.epilogue(),
            crate::shared::experts::exl3::execution::Exl3Epilogue::Sum
        );
        for ok_w in [1usize, 2, 4, 8] {
            q_experts.require_wire(crate::shared::spark_topology::world(ok_w)?)?;
        }
        for bad_w in [3usize, 5, 6, 7] {
            assert!(q_experts.require_wire(crate::shared::spark_topology::world(bad_w)?).is_err());
        }

        let rings = cuteafd_loader_plan::plan::layout::configured_spark_rings()?;
        let q_exec = cuteafd_core::SparkExecutions::admit(
            &[64],
            64,
            64,
            1,
            &cuteafd_core::EXL3_CAPACITIES,
        )?;
        let q_model = ModelAdmission::new(
            vec![SparkEndpoint {
                ring_depth: None,
                capacity: 64,
                ingress: SparkIngress::Bf16,
                partial_reply_bytes: None,
            }],
            rings,
            q_exec,
        )?;
        let id2 = WorkerIdentity::from_view_programs(
            &q_view,
            ExpertGeometry::QWEN4_MOE,
            crate::shared::spark_topology::world(2)?,
            None,
            None,
        )?;
        let sel2 = WorkerSelection::new(id2.clone(), &[0, 1])?
            .with_model(q_model.clone())?
            .with_fitq_prefill(Policy::Exact);
        q_experts.admit_selection(&mut q_cfg2, &sel2)?;

        // Missing sealed FITQ program policy fails closed.
        let sel_no_prefill = WorkerSelection::new(id2.clone(), &[0])?.with_model(q_model.clone())?;
        let mut q_cfg_bad = test_service_config(q_dir.path().to_path_buf(), q_lib.clone(), None, 2, 0)?;
        assert!(q_experts.admit_selection(&mut q_cfg_bad, &sel_no_prefill).is_err());

        // Invalid layer ID fails closed at selection construction.
        assert!(WorkerSelection::new(id2, &[40]).is_err());

        // Validate SM121 tp2-rank0 package and stage layers with other_bytes == 0.
        let tp2_dir = q_src.package_directory(&q_cfg2)?;
        assert!(tp2_dir.ends_with("exl3/exl3-qwen4moe-kq3k2p5q2k3p5-fitq/tp2-rank0"));
        write_sm121_fitq2_manifests(
            &tp2_dir,
            ExpertGeometry::QWEN4_MOE,
            &[FITQ_Q3K2P5, FITQ_Q2K3P5],
            256,
            256,
            1,
            [12, 1],
            "option_c_input_major",
        )?;
        let order2 = q_src.validate_package_and_tile_order(&q_cfg2, &tp2_dir)?;
        let (staged2, plan2) = q_src.plan_rank_staging(&q_cfg2, order2)?;
        assert_eq!(staged2.len(), 2);
        assert_eq!(plan2.routed_tp, 2);
        assert_eq!(plan2.ep_groups, 1);
        assert!(plan2.resident_bytes > 0);

        // Validate SM121 tp8-rank5 (EP2 x TP4: ep_rank=1, tp_rank=1, experts=128, width=128).
        let mut q_cfg8 = test_service_config(q_dir.path().to_path_buf(), q_lib.clone(), None, 8, 5)?;
        let id8 = WorkerIdentity::from_view_programs(
            &q_view,
            ExpertGeometry::QWEN4_MOE,
            crate::shared::spark_topology::world(8)?,
            None,
            None,
        )?;
        let sel8 = WorkerSelection::new(id8, &[0, 1])?
            .with_model(q_model)?
            .with_fitq_prefill(Policy::Exact);
        q_experts.admit_selection(&mut q_cfg8, &sel8)?;
        let tp8_dir = q_src.package_directory(&q_cfg8)?;
        assert!(tp8_dir.ends_with("exl3/exl3-qwen4moe-kq3k2p5q2k3p5-fitq/tp8-rank5"));
        write_sm121_fitq2_manifests(
            &tp8_dir,
            ExpertGeometry::QWEN4_MOE,
            &[FITQ_Q3K2P5, FITQ_Q2K3P5],
            128,
            128,
            1,
            [12, 1],
            "option_c_input_major",
        )?;
        let order8 = q_src.validate_package_and_tile_order(&q_cfg8, &tp8_dir)?;
        let (staged8, plan8) = q_src.plan_rank_staging(&q_cfg8, order8)?;
        assert_eq!(staged8.len(), 2);
        assert_eq!((plan8.ep_groups, plan8.routed_tp), (2, 4));
        assert!(plan8.resident_bytes < plan2.resident_bytes);

        // Tampered pre-C5/C6 fitq_abi=2 or SM120 compute=[12,0] or segments dir MUST fail closed.
        let bad_pkg = tempfile::tempdir()?;
        write_sm121_fitq2_manifests(
            bad_pkg.path(),
            ExpertGeometry::QWEN4_MOE,
            &[FITQ_Q3K2P5, FITQ_Q2K3P5],
            256,
            256,
            2,
            [12, 1],
            "option_c_input_major",
        )?;
        assert!(q_src.validate_package_and_tile_order(&q_cfg2, bad_pkg.path()).is_err());

        let sm120_pkg = tempfile::tempdir()?;
        write_sm121_fitq2_manifests(
            sm120_pkg.path(),
            ExpertGeometry::QWEN4_MOE,
            &[FITQ_Q3K2P5, FITQ_Q2K3P5],
            256,
            256,
            1,
            [12, 0],
            "option_c_input_major",
        )?;
        assert!(q_src.validate_package_and_tile_order(&q_cfg2, sm120_pkg.path()).is_err());

        let seg_dir = tp2_dir.join(format!("m{}-segments", cuteafd_core::spark_executions::SEGMENT_MAX_ROWS));
        std::fs::create_dir_all(&seg_dir)?;
        std::fs::write(seg_dir.join("v41_exl3.json"), b"{}")?;
        assert!(q_src.validate_package_and_tile_order(&q_cfg2, &tp2_dir).is_err());

        // 2. NemoChonk Nano native FITQ 2.0: sparse sublayers [1, 3], A16-only, fail-closed on non-MoE sublayer & A8.
        let n_dir = tempfile::tempdir()?;
        write_nemochonk_nano_fitq2_snapshot(n_dir.path(), Some(128), "fq3p5")?;
        let n_view = CheckpointView::select(n_dir.path(), CoreView::Original)?;
        let n_lib = n_dir.path().join("libcuteafd_native.so");
        let mut n_cfg = test_service_config(n_dir.path().to_path_buf(), n_lib, None, 2, 0)?;
        let n_experts = Experts::open(&n_cfg, &n_view, "nemochonk")?;
        let Experts::Fitq2(n_src) = &n_experts else {
            anyhow::bail!("expected Experts::Fitq2 for NemoChonk FITQ 2.0");
        };
        assert_eq!(n_experts.geometry()?, ExpertGeometry::NEMOCHONK_NANO);
        let n_exec = cuteafd_core::SparkExecutions::admit(
            &[64],
            64,
            64,
            1,
            &cuteafd_core::EXL3_CAPACITIES,
        )?;
        let n_model = ModelAdmission::new(
            vec![SparkEndpoint {
                ring_depth: None,
                capacity: 64,
                ingress: SparkIngress::Bf16,
                partial_reply_bytes: None,
            }],
            rings,
            n_exec,
        )?;
        let n_id = WorkerIdentity::from_view_programs(
            &n_view,
            ExpertGeometry::NEMOCHONK_NANO,
            crate::shared::spark_topology::world(2)?,
            None,
            None,
        )?;
        let n_sel = WorkerSelection::new(n_id.clone(), &[1, 3])?
            .with_model(n_model.clone())?
            .with_fitq_prefill(Policy::Exact);
        n_experts.admit_selection(&mut n_cfg, &n_sel)?;
        // Non-MoE sublayer 0 and forced Int8 must both fail closed.
        let n_sel_bad_sub = WorkerSelection::new(n_id.clone(), &[0])?
            .with_model(n_model.clone())?
            .with_fitq_prefill(Policy::Exact);
        assert!(n_experts.admit_selection(&mut n_cfg.clone(), &n_sel_bad_sub).is_err());
        let n_sel_a8 = WorkerSelection::new(n_id, &[1])?
            .with_model(n_model)?
            .with_fitq_prefill(Policy::Int8);
        assert!(n_experts.admit_selection(&mut n_cfg.clone(), &n_sel_a8).is_err());

        let n_pkg_dir = n_src.package_directory(&n_cfg)?;
        assert!(n_pkg_dir.ends_with("exl3/exl3-nemochonk_nano-kq3k2p5q2k3p5-fitq/tp2-rank0"));
        write_sm121_fitq2_manifests(
            &n_pkg_dir,
            ExpertGeometry::NEMOCHONK_NANO,
            &[FITQ_Q3K2P5, FITQ_Q2K3P5],
            (ExpertGeometry::NEMOCHONK_NANO.intermediate as usize) / 2,
            ExpertGeometry::NEMOCHONK_NANO.experts as usize,
            1,
            [12, 1],
            "option_c_input_major",
        )?;
        let n_order = n_src.validate_package_and_tile_order(&n_cfg, &n_pkg_dir)?;
        let (n_staged, n_plan) = n_src.plan_rank_staging(&n_cfg, n_order)?;
        assert_eq!(n_staged.len(), 2);
        assert!(n_plan.resident_bytes > 0);
        assert_eq!(Exl3Codebook::FitqF32.marker(), "fitq");

        // 3. Unsupported family with FITQ 2.0 manifest fails closed in Experts::open.
        assert!(Experts::open(&q_cfg2, &q_view, "unknown_family").is_err());
        Ok(())
    }

    #[test]
    fn fitq2_spark_worker_opens_admits_and_plans_glm5_flash_paired_and_slots() -> Result<()> {
        use crate::shared::placement::fitq2_fixture::{
            write_spark_fitq2_package, write_spark_fitq2_slot_package,
        };
        use cuteafd_loader_io::formats::{
            exl3_storage::FITQ_FQ_TIERS,
            fitq2::{
                fixture::{generate_sparse_checkpoint, FixtureLinearSpec},
                slots::SlotClass,
            },
        };
        use cuteafd_loader_placement::formats::fitq2::{ExpertTileOrder, Fitq2RoutedAbi};

        let write_glmf = |dir: &std::path::Path, layer_codes: &[(i64, &[&str])]| -> Result<()> {
            let mut linears = Vec::new();
            for &(layer, codes) in layer_codes {
                for expert in 0..288usize {
                    let code = codes[expert % codes.len()];
                    for (leaf, shape, sign) in [
                        ("gate_proj", [2048, 4096], "hidden"),
                        ("up_proj", [2048, 4096], "hidden"),
                        ("down_proj", [4096, 2048], "intermediate"),
                    ] {
                        linears.push(FixtureLinearSpec {
                            record_name: format!("model.layers.{layer}.mlp.experts.{expert}.{leaf}.weight"),
                            layer,
                            role: "proj".into(),
                            shape,
                            code: code.into(),
                            sign_in: sign.into(),
                            shard: 0,
                        });
                    }
                }
            }
            generate_sparse_checkpoint(
                dir,
                1,
                45,
                Some(Some(128)),
                &[("hidden", 4096, 44, 0), ("intermediate", 2048, 44, 0)],
                &linears,
                &[],
            );
            let path = dir.join("config.json");
            let generated: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
            let mut attention = vec!["linear_attention"; 44];
            attention.push("deepseek_sparse_attention");
            let mut mlp = vec!["dense"; 45];
            for &(layer, _) in layer_codes {
                mlp[layer as usize] = "sparse";
            }
            let config = serde_json::json!({
                "model_type": "glm5_next",
                "quantization_config": generated["quantization_config"],
                "num_hidden_layers": 45,
                "mlp_layer_types": mlp,
                "layer_types": attention,
                "hidden_size": 4096,
                "vocab_size": 8192,
                "intermediate_size": 2048,
                "n_routed_experts": 288,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 2048,
                "swiglu_limit": 10.0,
                "hc_mult": 4,
                "mla_use_nope": true,
                "num_attention_heads": 2,
                "q_lora_rank": 256,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "v_head_dim": 128,
                "index_topk": 64,
                "index_head_dim": 128,
                "index_n_heads": 2,
                "index_kpool": 4,
                "linear_attn_config": {
                    "num_heads": 16,
                    "head_dim": 128,
                    "short_conv_kernel_size": 4,
                    "gate_lower_bound": -5.0
                }
            });
            std::fs::write(path, serde_json::to_vec(&config)?)?;
            Ok(())
        };

        let rings = cuteafd_loader_plan::plan::layout::configured_spark_rings()?;
        let backend = cuteafd_loader_plan::plan::spark_executions::SparkBackend::Exl3(
            Exl3RowPolicy::for_geometry(ExpertGeometry::GLM5_FLASH),
        );
        let exec = cuteafd_loader_plan::plan::spark_executions::admit_family(
            "glm5_flash",
            &backend.exports(),
            Some(backend.decode_handoff_rows(64)),
            256,
            2,
        )?;
        let model = ModelAdmission::for_clients(
            ExpertGeometry::GLM5_FLASH,
            SparkEndpoint {
                ring_depth: None,
                capacity: 256,
                ingress: SparkIngress::Bf16,
                partial_reply_bytes: None,
            },
            rings,
            1,
            exec,
        )?;

        for (label, layer_codes, expected_abi, slot_class, expected_pkg_suffix) in [
            (
                "paired-fq2-fq3",
                &[(43i64, &["fq2", "fq3"][..]), (44, &["fq2"][..])][..],
                Fitq2RoutedAbi::Paired,
                None,
                "exl3/exl3-glmf-kfq2fq3-fitq/tp2-rank0",
            ),
            (
                "slots-class-L-hetero",
                &[(43i64, &["fq1p25", "fq1p75", "fq2"][..]), (44, &["fq2"][..])][..],
                Fitq2RoutedAbi::Slots,
                Some(SlotClass::L),
                "exl3/exl3-glmf-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5-fitq/tp2-rank0",
            ),
            (
                "slots-class-H-hetero-pairs",
                &[(43i64, &["fq2", "fq3"][..]), (44, &["fq4", "fq6"][..])][..],
                Fitq2RoutedAbi::Slots,
                Some(SlotClass::H),
                "exl3/exl3-glmf-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q4k6-fitq/tp2-rank0",
            ),
        ] {
            let dir = tempfile::tempdir()?;
            write_glmf(dir.path(), layer_codes)?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let lib = dir.path().join("libcuteafd_native.so");
            let mut cfg = test_service_config(dir.path().to_path_buf(), lib, None, 2, 0)?;
            cfg.capacity = 256;
            let experts = Experts::open(&cfg, &view, "glm5_flash")?;
            let Experts::Fitq2(src) = &experts else {
                anyhow::bail!("{label}: expected Experts::Fitq2 for glm5_flash");
            };
            assert_eq!(experts.geometry()?, ExpertGeometry::GLM5_FLASH, "{label}");
            assert_eq!(src.abi, expected_abi, "{label}");
            for ok_w in [1usize, 2, 4, 8] {
                experts.require_wire(crate::shared::spark_topology::world(ok_w)?)?;
            }
            for bad_w in [3usize, 5, 6, 7] {
                assert!(experts.require_wire(crate::shared::spark_topology::world(bad_w)?).is_err());
            }
            let id = WorkerIdentity::from_view_programs(
                &view,
                ExpertGeometry::GLM5_FLASH,
                crate::shared::spark_topology::world(2)?,
                None,
                None,
            )?;
            let sel = WorkerSelection::new(id, &[43, 44])?
                .with_model(model.clone())?
                .with_fitq_prefill(Policy::Exact);
            experts.admit_selection(&mut cfg, &sel)?;
            let pkg_dir = src.package_directory(&cfg)?;
            assert!(
                pkg_dir.ends_with(expected_pkg_suffix),
                "{label}: got {} expected suffix {expected_pkg_suffix}",
                pkg_dir.display()
            );
            let caps = [1u32, 80, 128, 256];
            if let Some(class) = slot_class {
                write_spark_fitq2_slot_package(
                    &pkg_dir,
                    ExpertGeometry::GLM5_FLASH,
                    2,
                    1,
                    class,
                    ExpertTileOrder::InputMajor,
                    &caps,
                    "bf16",
                    true,
                )?;
            } else {
                write_spark_fitq2_package(
                    &pkg_dir,
                    ExpertGeometry::GLM5_FLASH,
                    2,
                    1,
                    FITQ_FQ_TIERS,
                    ExpertTileOrder::InputMajor,
                    &caps,
                    "bf16",
                    None,
                    None,
                )?;
            }
            let order = src.validate_package_and_tile_order(&cfg, &pkg_dir)?;
            assert_eq!(order, ExpertTileOrder::InputMajor, "{label}");
            let (staged, plan) = src.plan_rank_staging(&cfg, order)?;
            assert_eq!(staged.len(), 2, "{label}");
            assert_eq!(plan.residencies.len(), 2, "{label}");
            assert!(plan.residencies.iter().all(|r| r.fitq2_abi == expected_abi), "{label}");
            if label == "slots-class-L-hetero" {
                assert_eq!(plan.residencies[0].tiers.len(), 3);
                assert_eq!(plan.residencies[1].tiers.len(), 1);
                // N64-major package must fail closed for GLM Flash.
                let bad_n64 = tempfile::tempdir()?;
                write_spark_fitq2_slot_package(
                    bad_n64.path(),
                    ExpertGeometry::GLM5_FLASH,
                    2,
                    1,
                    SlotClass::L,
                    ExpertTileOrder::N64Major,
                    &caps,
                    "bf16",
                    true,
                )?;
                assert!(src.validate_package_and_tile_order(&cfg, bad_n64.path()).is_err());
            }
        }

        // INT8 decode (#1378), fq5 with class X's program: plan and Spark take the same programs, bytes and layers.
        use crate::shared::{experts::rtx::exl3::fitq2::fixture::write_slot_a8_decode, placement::SparkAdmission};
        use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::{routed_programs, spark_workspace};
        use cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms;
        let (geometry, order) = (ExpertGeometry::GLM5_FLASH, ExpertTileOrder::InputMajor);
        let dir = tempfile::tempdir()?;
        write_glmf(dir.path(), &[(43, &["fq2p5", "fq3", "fq3p5"]), (44, &["fq4", "fq4p5", "fq5"])])?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let routed = routed_programs(&view)?.context("no experts")?;
        for (world, prefill) in [1usize, 2, 4, 8].into_iter().flat_map(|world| [(world, Policy::Int8), (world, Policy::Exact)]) {
            let programs = RoutedPrograms { prefill, decode: Policy::Int8, c6_decode: false };
            let executions = cuteafd_loader_plan::plan::spark_executions::admit_family("glm5_flash",
                &programs.capacities(Exl3RowPolicy::for_geometry(geometry), 4096)?, Some(64), 256, 2)?;
            assert_eq!(executions.decode[0].compiled_capacity, 64);
            let model = ModelAdmission::for_clients(geometry, SparkEndpoint { ring_depth: None, capacity: 256,
                ingress: SparkIngress::Fp8K32, partial_reply_bytes: None }, rings, 1, executions)?;
            for rank in 0..world {
                let at = format!("{world} Sparks, rank {rank}, {prefill} prefill");
                let mut cfg = test_service_config(dir.path().to_path_buf(), dir.path().join("libcuteafd_native.so"), None, world, rank)?;
                (cfg.capacity, cfg.bf16_ingress) = (256, false);
                let experts = Experts::open(&cfg, &view, "glm5_flash")?;
                let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected the FITQ 2.0 worker") };
                let identity = WorkerIdentity::from_view_programs(&view, geometry, crate::shared::spark_topology::world(world)?, None, None)?;
                experts.admit_selection(&mut cfg, &WorkerSelection::new(identity, &[43, 44])?.with_model(model.clone())?
                    .with_fitq_programs(programs)?)?;
                let package = source.package_directory(&cfg)?;
                write_spark_fitq2_slot_package(&package, geometry, world, 1, SlotClass::H, order, &[1, 80, 128, 256], "bf16", true)?;
                write_slot_a8_decode(&package, geometry, world, [SlotClass::H, SlotClass::X], order, true)?;
                assert_eq!(source.validate_package_and_tile_order(&cfg, &package)?, order, "{at}");
                let (_, plan) = source.plan_rank_staging(&cfg, order)?;
                let own = SparkAdmission::fitq2_workspace(&model, geometry, world, 1, rank, &package, programs, order, &plan.residencies)?;
                assert_eq!(own, spark_workspace(routed, world, &model.executions, programs)?, "{at}");
                // A Spark whose own build lacks a program, or fq5 in it, refuses by name.
                std::fs::remove_dir_all(package.join("m16-a8-decode"))?;
                let refusal = || format!("{:#}", source.validate_package_and_tile_order(&cfg, &package).unwrap_err());
                assert!(refusal().contains("m16-a8-decode"), "{at}: {}", refusal());
                write_slot_a8_decode(&package, geometry, world, [SlotClass::H; 2], order, true)?;
                assert!(refusal().contains("slot class H") && refusal().contains("fq5"), "{at}: {}", refusal());
            }
        }
        Ok(())
    }

    /// The coordinator chooses the slot class once. Builds that hold other classes make a Spark run that one or refuse,
    /// never choose for itself.
    #[test]
    fn a_hy4_flash_spark_runs_the_coordinators_slot_class_or_refuses() -> Result<()> {
        hy4_flash_spark_class(|expert| ["fq3", "fq4", "fq4p5"][expert % 3], false)
    }

    /// The same for a package with one width for all experts (#1280).
    #[test]
    fn a_hy4_flash_spark_runs_a_package_of_one_code_by_slot_class() -> Result<()> {
        hy4_flash_spark_class(|_| "fq4", true)
    }

    /// `code` names the code of each expert; they need class H, with the C6 decode if `c6_decode`.
    fn hy4_flash_spark_class(code: impl Fn(usize) -> &'static str, c6_decode: bool) -> Result<()> {
        use cuteafd_core::SparkReplyFormat;
        use cuteafd_loader_hy4::families::hy4_flash::fitq2::{fixture, routed::{self, RoutedBank, RoutedRequest}, Catalog};
        use cuteafd_loader_io::formats::fitq2::slots::{SlotClass::{self, H, L, X}, SlotPrograms};
        use cuteafd_loader_placement::{formats::fitq2::Fitq2RoutedPrograms, plan::{fitq_decode::RoutedPrograms, fitq_prefill::Request}};
        use cuteafd_loader_plan::plan::spark_executions::admit_family;

        let geometry = ExpertGeometry::HY4_FLASH;
        let dir = tempfile::tempdir()?;
        fixture::write_with(dir.path(), |name| {
            let (_, tail) = name.split_once(".mlp.experts.")?;
            Some(code(tail.split('.').next()?.parse().ok()?))
        }, |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Catalog::open(&view)?;
        // Class X has no C6 decode.
        let of = |class| Fitq2RoutedPrograms::Slots(SlotPrograms { class, c6_decode: c6_decode && class != X });
        let build = |name: &str, classes: &[SlotClass], cards: &[usize], sparks: &[usize]| {
            let root = dir.path().join(name);
            std::fs::create_dir_all(&root).unwrap();
            for &class in classes { fixture::write_programs(&root, of(class), cards, sparks); }
            root
        };
        let model = |programs: RoutedPrograms| -> Result<ModelAdmission> {
            let exports = programs.capacities(Exl3RowPolicy::for_geometry(geometry), 4096)?;
            ModelAdmission::for_clients(geometry,
                SparkEndpoint { ring_depth: None, capacity: 4096, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None },
                cuteafd_loader_plan::plan::layout::configured_spark_rings()?, 1,
                admit_family("hy4_flash", &exports, Some(64), 4096, 1)?)
        };
        let admit_programs = |spark: &std::path::Path, class: Option<SlotClass>, programs: RoutedPrograms| -> Result<PathBuf> {
            let mut config = test_service_config(dir.path().to_path_buf(), spark.join("lib.so"), None, 2, 1)?;
            config.capacity = 4096;
            config.bf16_ingress = false;
            let experts = Experts::open(&config, &view, "hy4_flash")?;
            let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected the FITQ 2.0 worker") };
            let identity = WorkerIdentity::from_view_programs(&view, geometry, config.spark_world()?, None, None)?;
            let mut selection = WorkerSelection::new(identity, &[1, 13])?.with_model(model(programs)?)?.with_fitq_programs(programs)?;
            if let Some(class) = class { selection = selection.with_fitq_slot_class(class); }
            experts.admit_selection(&mut config, &selection)?;
            source.package_directory(&config)
        };
        let admit = |spark: &std::path::Path, class| admit_programs(spark, class, Policy::Int8.into());
        let sparks = [(build("spark-h", &[H], &[], &[2]), vec![H]), (build("spark-x", &[X], &[], &[2]), vec![X]),
            (build("spark-hx", &[H, X], &[], &[2]), vec![H, X])];
        for (name, installed, chosen) in [("h", &[H][..], H), ("x", &[X], X), ("hx", &[H, X], H)] {
            let coordinator = build(name, installed, &[1], &[]);
            let bank = RoutedBank::open(&view, &catalog, &RoutedRequest { programs: &coordinator.join("PROGRAMS.json"), cards: 1,
                sparks: 2, rows: 4096, decode_rows: 64, prefill: Request::Auto, decode: Policy::Exact,
                prefill_reply: SparkReplyFormat::Bf16 })?;
            assert_eq!((bank.routed, bank.sparks_installed), (of(chosen), false));
            for (spark, holds) in &sparks {
                let admitted = admit(spark, Some(chosen));
                if holds.contains(&chosen) {
                    assert_eq!(admitted?, spark.join("exl3").join(routed::package_name(of(chosen))).join("tp2-rank1"));
                } else {
                    let error = format!("{:#}", admitted.unwrap_err());
                    assert!(error.contains(&format!("slot class {}", chosen.name())) && error.contains("tp2-rank1 is missing"), "{error}");
                }
            }
        }
        // The class is the coordinator's choice with INT8 decode too (#1246).
        let programs = RoutedPrograms { decode: Policy::Int8, ..Policy::Int8.into() };
        let int8 = |spark: &std::path::Path, class| admit_programs(spark, Some(class), programs);
        for (spark, class) in [(&sparks[0].0, H), (&sparks[1].0, X), (&sparks[2].0, H)] { int8(spark, class)?; }
        // A class that doesn't decode the checkpoint is refused even where it is installed.
        let narrow = build("spark-l", &[L], &[], &[2]);
        assert!(format!("{:#}", admit(&narrow, Some(L)).unwrap_err()).contains("slot class L, which the coordinator chose"));
        // Without a choice it is the class the codes need.
        assert_eq!(admit(&sparks[2].0, None)?, sparks[2].0.join("exl3").join(routed::package_name(of(H))).join("tp2-rank1"));
        Ok(())
    }

    /// Hy4-flash (#1173): coordinator and Spark derive the same package, tile order, sizes and layers from the same
    /// files, on 1, 2 and 4 Sparks, in both prefill precisions and both decode precisions (#1246).
    #[test]
    fn hy4_flash_sparks_and_coordinator_agree() -> Result<()> {
        use crate::shared::{
            experts::rtx::exl3::fitq2::fixture::{write_rtx_slot_package, write_slot_a8_decode},
            placement::fitq2_fixture::write_spark_fitq2_slot_package,
        };
        use cuteafd_core::SparkReplyFormat;
        use cuteafd_loader_hy4::families::hy4_flash::fitq2::{fixture, routed::{self, RoutedBank, RoutedRequest}, Catalog};
        use cuteafd_loader_placement::{formats::fitq2::{ExpertTileOrder, Fitq2RoutedPrograms},
            plan::{fitq_decode::RoutedPrograms, fitq_prefill::Request}};
        use cuteafd_loader_plan::plan::spark_executions::admit_family;

        let geometry = ExpertGeometry::HY4_FLASH;
        let dir = tempfile::tempdir()?;
        fixture::write(dir.path(), |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Catalog::open(&view)?;
        let programs = dir.path().join("PROGRAMS.json");
        std::fs::write(&programs, b"{}")?;
        let routed = catalog.routed_programs()?;
        let Fitq2RoutedPrograms::Slots(slots) = routed else { anyhow::bail!("the fixture has more than two codes") };
        let package = dir.path().join("exl3").join(routed::package_name(routed));
        let caps = Exl3RowPolicy::for_geometry(geometry).capacities(4096)?;
        let order = ExpertTileOrder::InputMajor;
        let classes = [slots.class; 2];
        write_rtx_slot_package(&package.join("rtx-tp1"), geometry, 1, slots.class, order, [12, 0], "fp32", &caps, true, true)?;
        write_slot_a8_decode(&package.join("rtx-tp1"), geometry, 1, classes, order, false)?;
        for world in [1, 2, 4] {
            for rank in 0..world {
                let layout = package.join(format!("tp{world}-rank{rank}"));
                write_spark_fitq2_slot_package(&layout, geometry, world, 1, slots.class, order, &caps, "bf16", true)?;
                write_slot_a8_decode(&layout, geometry, world, classes, order, true)?;
            }
        }

        for (world, decode) in [1usize, 2, 4].into_iter().flat_map(|world| [(world, Policy::Exact), (world, Policy::Int8)]) {
            for (request, prefill) in [(Request::Auto, Policy::Int8), (Request::Int8, Policy::Int8), (Request::Exact, Policy::Exact)] {
                let bank = RoutedBank::open(&view, &catalog, &RoutedRequest { programs: &programs, cards: 1, sparks: world,
                    rows: 4096, decode_rows: 64, prefill: request,
                    decode, prefill_reply: SparkReplyFormat::Bf16 })?;
                assert_eq!(bank.spark_prefill, prefill, "{world} Sparks, {request}");
                let programs = bank.spark_programs();
                assert_eq!(programs, RoutedPrograms { prefill, decode, c6_decode: false });
                let executions = admit_family("hy4_flash", &bank.spark_exports()?, Some(64), 4096, 1)?;
                let model = ModelAdmission::for_clients(geometry,
                    SparkEndpoint { ring_depth: None, capacity: 4096, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None },
                    cuteafd_loader_plan::plan::layout::configured_spark_rings()?, 1, executions)?;
                for rank in 0..world {
                    let library = dir.path().join("libcuteafd_native.so");
                    let mut config = test_service_config(dir.path().to_path_buf(), library, None, world, rank)?;
                    config.capacity = 4096;
                    config.bf16_ingress = false;
                    let experts = Experts::open(&config, &view, "hy4_flash")?;
                    let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected the FITQ 2.0 worker") };
                    assert_eq!(experts.geometry()?, geometry);
                    let identity = WorkerIdentity::from_view_programs(&view, geometry,
                        crate::shared::spark_topology::world(world)?, None, None)?;
                    let selection = WorkerSelection::new(identity, &[1, 13, 41])?.with_model(model.clone())?
                        .with_fitq_programs(programs)?;
                    experts.admit_selection(&mut config, &selection)?;
                    let directory = source.package_directory(&config)?;
                    assert_eq!(directory, bank.spark_dir(rank));
                    let tile_order = source.validate_package_and_tile_order(&config, &directory)?;
                    assert_eq!(tile_order, bank.tile_order);
                    let (staged, plan) = source.plan_rank_staging(&config, tile_order)?;
                    let planned = bank.spark_layers(&view, &catalog, rank, &[1, 13, 41])?;
                    assert_eq!(staged, planned, "{world} Sparks, rank {rank}, {programs:?}");
                    assert_eq!(plan.residencies.len(), 3);
                    let quoted = crate::shared::placement::SparkAdmission::fitq2_tp_workspace(&model, geometry, world, rank,
                        &directory, programs, tile_order)?;
                    assert_eq!(bank.spark_workspace(rank, &model.executions)?, quoted, "{world} Sparks, rank {rank}, {programs:?}");
                    // A Spark whose own build lacks a decode program refuses by its name.
                    if decode == Policy::Int8 {
                        let (export, away) = (directory.join("m16-a8-decode"), directory.join("away"));
                        std::fs::rename(&export, &away)?;
                        let error = format!("{:#}", source.validate_package_and_tile_order(&config, &directory).unwrap_err());
                        assert!(error.contains("m16-a8-decode"), "{world} Sparks, rank {rank}: {error}");
                        std::fs::rename(&away, &export)?;
                    }

                    // Layer 0 has no experts, and a package without a program does not load.
                    let identity = WorkerIdentity::from_view_programs(&view, geometry,
                        crate::shared::spark_topology::world(world)?, None, None)?;
                    let dense = WorkerSelection::new(identity, &[0, 1])?.with_model(model.clone())?.with_fitq_programs(programs)?;
                    assert!(experts.admit_selection(&mut config, &dense).is_err());
                }
                for unsupported in [3usize, 5, 6, 7, 8] {
                    let experts = Experts::open(&test_service_config(dir.path().to_path_buf(), dir.path().join("lib.so"), None, 1, 0)?,
                        &view, "hy4_flash")?;
                    assert!(experts.require_wire(crate::shared::spark_topology::world(unsupported)?).is_err(), "{unsupported}");
                }
            }
        }
        Ok(())
    }

    /// Qwen4 FITQ 2.0 (#1377): plan and Spark take the same programs, tile order, bytes and layers from the same files,
    /// on 1, 2, 4 and 8 Sparks, for a paired and a slot package, decoding in 16 bits and in INT8.
    #[test]
    fn qwen4_fitq2_sparks_and_coordinator_agree() -> Result<()> {
        use cuteafd_core::{expert_geometry::SparkWorkspaceBytes, SparkReplyFormat};
        use cuteafd_loader_io::formats::{exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2}, fitq2::slots::SlotClass};
        use cuteafd_loader_placement::{formats::fitq2::ExpertTileOrder,
            plan::{fitq_decode::Decode, fitq_prefill::Request}};
        use cuteafd_loader_plan::plan::{fitq_bank::package_root_beside, spark_executions::admit_family};
        use cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode;
        use cuteafd_loader_qwen4::families::qwen4::fitq2::{
            test_fixture::{add_int8_decode_experts, install_fitq2_program_bank, install_fitq2_slot_program_bank,
                write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec},
            verify_program_bank, Qwen4Fitq2Catalog, Qwen4Fitq2MemoryTable, Qwen4Fitq2StagingPlan, Qwen4Fitq2Topology,
            QWEN4_FITQ2_3BPW_PAIR};

        let geometry = ExpertGeometry::QWEN4_MOE;
        for slots in [false, true] {
            let (dir, kit) = (tempfile::tempdir()?, tempfile::tempdir()?);
            let manifest = if slots {
                write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec {
                    routed_codes: vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2], ..Qwen4Fitq2FixtureSpec::for_flat(FITQ_FQ1P25) })?;
                install_fitq2_slot_program_bank(kit.path(), SlotClass::L, ExpertTileOrder::InputMajor)?
            } else {
                write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR))?;
                let manifest = install_fitq2_program_bank(kit.path(), QWEN4_FITQ2_3BPW_PAIR, true, true, 1, true)?;
                add_int8_decode_experts(&manifest, QWEN4_FITQ2_3BPW_PAIR)?;
                manifest
            };
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open(&view)?;
            let package = package_root_beside(&manifest, &catalog.package_name())?;
            for (world, routed) in [1usize, 2, 4, 8].into_iter().flat_map(|world| [(world, Policy::Exact), (world, Policy::Int8)]) {
                let at = format!("slots {slots}, {world} Sparks, {routed} decode");
                let topology = Qwen4Fitq2Topology::new(1, world, 38, 40, 2752, 3, 64, MountMode::DirectMount)?
                    .with_decode(&catalog, Decode { core: Policy::Exact, routed })?;
                let bank = verify_program_bank(&catalog, &topology, &manifest, Request::Auto, SparkReplyFormat::Bf16, &[188])
                    .with_context(|| at.clone())?;
                let table = Qwen4Fitq2MemoryTable::build(&catalog, &topology, None, Request::Auto, Some(&manifest),
                    SparkReplyFormat::Bf16)?;
                let staging = Qwen4Fitq2StagingPlan::build(&view, &catalog, &topology, None, bank.resolved_prefill,
                    bank.tile_order)?;
                let programs = topology.spark_programs(bank.resolved_prefill.spark_routed.context("Spark prefill")?);
                assert_eq!((programs.prefill, programs.decode, programs.c6_decode), (Policy::Int8, routed, false), "{at}");
                let executions = admit_family("qwen4_moe", &topology.spark_exports()?, Some(64), 2752, 3)?;
                assert_eq!(executions.decode[0].compiled_capacity, if routed == Policy::Int8 { 64 } else { 80 }, "{at}");
                let model = ModelAdmission::for_clients(geometry,
                    SparkEndpoint { ring_depth: None, capacity: 2752, ingress: SparkIngress::Bf16, partial_reply_bytes: None },
                    cuteafd_loader_plan::plan::layout::configured_spark_rings()?, 1, executions)?;
                for rank in 0..world {
                    let mut config = test_service_config(dir.path().to_path_buf(), kit.path().join("libcuteafd_native.so"),
                        None, world, rank)?;
                    config.capacity = 2752;
                    let experts = Experts::open(&config, &view, "qwen4_moe")?;
                    let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected the FITQ 2.0 worker") };
                    let identity = WorkerIdentity::from_view_programs(&view, geometry,
                        crate::shared::spark_topology::world(world)?, None, None)?;
                    let selection = WorkerSelection::new(identity, &[38, 39])?.with_model(model.clone())?
                        .with_fitq_programs(programs)?;
                    experts.admit_selection(&mut config, &selection)?;
                    let exports = config.exl3_exports(cuteafd_loader_io::Exl3Codebook::FitqF32)?;
                    assert_eq!(exports.programs(), programs, "{at}, rank {rank}");
                    let directory = source.package_directory(&config)?;
                    assert_eq!(directory, package.join(&table.spark_ranks[rank].partition.layout_name));
                    assert_eq!(source.validate_package_and_tile_order(&config, &directory)?, bank.tile_order);
                    let (staged, _) = source.plan_rank_staging(&config, bank.tile_order)?;
                    assert_eq!(staged, staging.spark_routed[rank], "{at}, rank {rank}");
                    let part = &table.spark_ranks[rank].partition;
                    let quoted = crate::shared::placement::SparkAdmission::fitq2_workspace(&model, geometry, part.tp_world,
                        part.ep_world, rank, &directory, programs, bank.tile_order, &[])?;
                    let owners = &table.spark_ranks[rank].owners;
                    assert_eq!(quoted, SparkWorkspaceBytes {
                        device_bytes: owners.iter().map(|owner| owner.scratch_bytes + owner.io_bytes).sum(),
                        pinned_bytes: owners.iter().map(|owner| owner.route_staging_bytes).sum(),
                    }, "{at}, rank {rank}");
                    // A Spark whose own build lacks a decode program refuses by its name.
                    if routed == Policy::Int8 && rank + 1 == world {
                        let (export, away) = (directory.join("m16-a8-decode"), directory.join("away"));
                        std::fs::rename(&export, &away)?;
                        let error = format!("{:#}", source.validate_package_and_tile_order(&config, &directory).unwrap_err());
                        assert!(error.contains("m16-a8-decode"), "{at}, rank {rank}: {error}");
                        std::fs::rename(&away, &export)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Eight Qwen4 Sparks share one request. Each group of four has its own 128 experts, numbered
    /// from zero in the program, but each worker answers under its rank among all eight (#1488).
    #[test]
    fn qwen4_fitq2_eight_sparks_route_to_their_mounted_experts() -> Result<()> {
        use crate::shared::experts::{exl3::fitq2::fitq2_plan_global_experts,
            rtx::exl3::fitq2::fixture::{install_cpu_slot_modules, write_slot_programs}};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_io::formats::{exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2}, fitq2::slots::SlotClass};
        use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
        use cuteafd_loader_qwen4::families::qwen4::fitq2::test_fixture::{write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec};
        use cuteafd_transport::{expert::{BackboneRequest, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
            ExpertProtocolV2Request, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind};

        // The worker installs a process-wide geometry. Keep it out of other families' tests.
        const CHILD: &str = "CUTEAFD_QWEN4_EIGHT_SPARKS_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "shared::experts::service::fitq2_service_tests::qwen4_fitq2_eight_sparks_route_to_their_mounted_experts", "--nocapture"])
                .env(CHILD, "1").output()?;
            ensure!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"),
                "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return Ok(());
        }
        const GEOMETRY: ExpertGeometry = ExpertGeometry::QWEN4_MOE;
        const HALF: u32 = GEOMETRY.experts / 2;
        const TOPK: u32 = GEOMETRY.topk;
        const ROWS: u32 = GEOMETRY.experts / TOPK;
        cuteafd_core::set_expert_geometry(GEOMETRY).map_err(|set| anyhow::anyhow!("geometry {set:?}"))?;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_memory(&library, 0, 96 << 30)?;
        fixture.configure_device_identity(&library, 48, 12, 1, "fixture")?;
        library.cuda_set_device(0)?;
        let dir = tempfile::tempdir_in(fixture.directory())?;
        write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec {
            routed_codes: vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2], ..Qwen4Fitq2FixtureSpec::for_flat(FITQ_FQ1P25) })?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let world = crate::shared::spark_topology::world(8)?;
        let model = ModelAdmission::for_clients(GEOMETRY,
            SparkEndpoint { ring_depth: None, capacity: 64, ingress: SparkIngress::Bf16, partial_reply_bytes: None },
            cuteafd_loader_plan::plan::layout::configured_spark_rings()?, 1,
            cuteafd_core::SparkExecutions::admit(&[64], 64, 64, 1, &cuteafd_core::EXL3_CAPACITIES)?)?;
        let identity = WorkerIdentity::from_view_programs(&view, GEOMETRY, world, None, None)?;
        let programs = Policy::Exact.into();
        let selection = WorkerSelection::new(identity, &[39])?.with_model(model.clone())?.with_fitq_programs(programs)?;
        // Alternate halves within every row and visit each expert exactly once.
        let expert = |route: u32| route / 2 + route % 2 * HALF;
        for rank in 0..8 {
            let mut config = test_service_config(dir.path().into(), dir.path().join("lib.so"), None, 8, rank)?;
            let experts = Experts::open(&config, &view, "qwen4_moe")?;
            let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected the FITQ 2.0 worker") };
            experts.admit_selection(&mut config, &selection)?;
            let layout = source.package_directory(&config)?;
            let local = ExpertGeometry { experts: HALF, ..GEOMETRY };
            write_slot_programs(&layout, local, 4, SlotClass::L, ExpertTileOrder::InputMajor, programs, true, 64)?;
            let directories = programs.capacities(Exl3RowPolicy::active(), 64)?.into_iter()
                .map(|cap| layout.join(programs.export(cap))).collect::<Vec<_>>();
            let handles = install_cpu_slot_modules(&directories, local, 4, SlotClass::L, 2)?;
            let mut modules = modules::WarmModules::load_fitq2(&library, source, &config, None)?;
            let prepared = modules.take_fitq2_plan()?;
            let held = fitq2_plan_global_experts(&prepared.staged_layers[0].1)?;
            let first = rank / 4 * HALF as usize;
            assert!(held.iter().copied().eq(first..first + HALF as usize), "rank {rank}");
            let (weights, budget) = backend::load_fitq2(&library, source, &config, prepared, None)?;
            let executor = world.topology().executor_id(rank)?;
            for extent in model.executions.owners() {
                let mut execution = weights.execution(&library, &config, extent.compiled, extent, budget, &mut modules,
                    experts.epilogue(), None)?;
                let backend::Execution::Exl3(worker) = &mut execution else { anyhow::bail!("expected EXL3") };
                let kind = match extent.owner {
                    cuteafd_core::ExecutionOwner::Decode(_) => ExpertV2SourceKind::Decode,
                    cuteafd_core::ExecutionOwner::Prefill => ExpertV2SourceKind::Prefill,
                };
                let mut request = ExpertProtocolV2Request::new(1, 1, 39, GEOMETRY.hidden, ExpertV2Dtype::Bf16,
                    (0..ROWS).map(|row| ExpertProtocolV2RowDescriptor { row_id: row.into(), source_kind: kind,
                        source_request_id: 1, token_position: row.into(), route_offset: row * TOPK, route_count: TOPK }).collect(),
                    (0..ROWS * TOPK).map(|route| ExpertProtocolV2RouteEntry { row_index: route / TOPK, expert_id: expert(route),
                        gate_weight: 0.125 }).collect(), vec![0; (ROWS * GEOMETRY.row_bytes()) as usize])?;
                request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                let frame = request.encode()?;
                let mut exchange = HostExpertExchange::new(64)?;
                worker.bind_layer(0)?;
                let mut replies = Vec::new();
                worker.execute_host_chunks(&BackboneRequest::parse(&frame, 64)?, executor, &mut exchange, &mut [0; 64],
                    1 << 20, |reply| { replies.push((reply.header.executor_id, reply.header.row_count)); Ok(()) })?;
                worker.synchronize()?;
                assert_eq!(replies, [(executor, ROWS)], "rank {rank}, {kind:?}");
                let mut launches = Vec::new();
                for handle in &handles { launches.extend(Fixture::take_exl3_launches(handle)?.into_iter().filter(|l| l.kind == 'r')); }
                assert_eq!(launches.len(), 1, "rank {rank}, {kind:?}");
                assert_eq!(launches[0].rows, ROWS as usize);
                // Read the worker's retained input after the drain. The program must have taken that very plane.
                let (_, ids) = worker.census_views().into_iter().find(|(name, _)| name == "input.route_ids")
                    .context("missing route ID plane")?;
                assert_eq!(launches[0].ptrs[0], ids.ptr as usize);
                let mut bytes = [0; (ROWS * TOPK) as usize * size_of::<i32>()];
                library.copy_d2h_quiescent(&mut bytes, ids)?;
                for (route, &raw) in bytes.as_chunks::<4>().0.iter().enumerate() {
                    let id = i32::from_ne_bytes(raw);
                    let global = expert(route as u32) as usize;
                    let expected = held.contains(&global).then(|| global - first);
                    let got = (0..HALF as i32).contains(&id).then_some(id as usize);
                    assert_eq!(got, expected, "rank {rank}, {kind:?}, expert {global}");
                }
            }
        }
        Ok(())
    }

    /// A class H package decodes fq5 on a Spark with class X's INT8 program, and is refused by name with class H's own.
    #[test]
    fn a_hy4_flash_spark_asks_its_int8_decode_program_for_the_codes() -> Result<()> {
        use crate::shared::{experts::rtx::exl3::fitq2::fixture::write_slot_a8_decode,
            placement::fitq2_fixture::write_spark_fitq2_slot_package};
        use cuteafd_loader_hy4::families::hy4_flash::fitq2::{fixture, routed::package_name, Catalog};
        use cuteafd_loader_io::formats::fitq2::slots::SlotClass::{H, X};
        use cuteafd_loader_placement::{formats::fitq2::ExpertTileOrder, plan::fitq_decode::RoutedPrograms};

        let geometry = ExpertGeometry::HY4_FLASH;
        for (code, class_h_runs) in [("fq5", false), ("fq4", true)] {
            let dir = tempfile::tempdir()?;
            fixture::write_with(dir.path(), |name| name.contains(".mlp.experts.").then_some(code), |_| {});
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let package = dir.path().join("exl3").join(package_name(Catalog::open(&view)?.routed_programs()?)).join("tp2-rank1");
            let mut config = test_service_config(dir.path().to_path_buf(), dir.path().join("lib.so"), None, 2, 1)?;
            config.capacity = 4096;
            config.bf16_ingress = false;
            config.fitq_programs = Some(RoutedPrograms { decode: Policy::Int8, ..Policy::Int8.into() });
            let experts = Experts::open(&config, &view, "hy4_flash")?;
            let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected the FITQ 2.0 worker") };
            assert_eq!(source.package_directory(&config)?, package);
            let order = ExpertTileOrder::InputMajor;
            write_spark_fitq2_slot_package(&package, geometry, 2, 1, H, order,
                &Exl3RowPolicy::for_geometry(geometry).capacities(4096)?, "bf16", true)?;
            for program in [X, H] {
                write_slot_a8_decode(&package, geometry, 2, [H, program], order, true)?;
                let checked = source.validate_package_and_tile_order(&config, &package);
                if program == X || class_h_runs { assert_eq!(checked?, order); } else {
                    let error = format!("{:#}", checked.unwrap_err());
                    assert!(error.contains("m1-a8-decode") && error.contains("slot class H") && error.contains("fq5"), "{error}");
                }
            }
        }
        Ok(())
    }

    /// Pair programs have no INT8 decode of fq5 and fq5p5, whatever the family. Slot programs answer for themselves.
    #[test]
    fn only_paired_packages_refuse_the_codes_of_int8_decode_by_name() -> Result<()> {
        use crate::shared::experts::exl3::fitq2::check_spark_decode_tiers;
        use cuteafd_loader_hy4::families::hy4_flash::fitq2::fixture;
        use cuteafd_loader_placement::{formats::fitq2::Fitq2RoutedAbi::{Paired, Slots}, plan::fitq_decode::{NoInt8, RoutedPrograms}};

        let int8 = RoutedPrograms { decode: Policy::Int8, ..Policy::Int8.into() };
        for code in ["fq5", "fq5p5"] {
            let dir = tempfile::tempdir()?;
            fixture::write_with(dir.path(), |name| name.contains(".mlp.experts.").then_some(code), |_| {});
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            check_spark_decode_tiers(Slots, &view, int8, [])?;
            let error = check_spark_decode_tiers(Paired, &view, int8, []).unwrap_err();
            assert!(error.is::<NoInt8>() && error.to_string().contains("no fq5 or fq5p5 form"), "{error:#}");
            check_spark_decode_tiers(Paired, &view, Policy::Int8.into(), [])?;
        }
        Ok(())
    }

    /// A GLM-5.4 Spark opens its own copy of the package and derives the layers, programs and sizes the coordinator
    /// planned. The looped layers may be on the cards, so the selection can have a hole.
    #[test]
    fn a_glm54_spark_stages_what_the_coordinator_planned() -> Result<()> {
        // Two codes per layer, and the 3-bit package with one code everywhere.
        for code in [cuteafd_loader_glm54::families::glm54::testing::expert_code, |_| "fq3"] { glm54_spark_stages(code)?; }
        Ok(())
    }

    fn glm54_spark_stages(code: fn(usize) -> &'static str) -> Result<()> {
        use crate::shared::experts::rtx::exl3::fitq2::fixture::write_slot_programs;
        use cuteafd_loader_glm54::families::glm54::{routed::{self, RoutedBank, RoutedRequest}, testing, Catalog};
        use cuteafd_loader_placement::formats::fitq2::Fitq2RoutedPrograms;
        use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill::Request};

        let dir = tempfile::tempdir()?;
        testing::write_experts(dir.path(), code);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Catalog::open(&view)?;
        let routed_programs = catalog.routed_programs(&view)?;
        let Fitq2RoutedPrograms::Slots(slots) = routed_programs else { anyhow::bail!("expected slot programs") };
        let programs = testing::write_programs(dir.path(), routed_programs, &[1], &routed::SPARK_WORLDS);
        let model = ModelAdmission::for_clients(routed::GEOMETRY,
            SparkEndpoint { ring_depth: None, capacity: 4096, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None },
            cuteafd_loader_plan::plan::layout::configured_spark_rings()?, 1, routed::spark_executions(4096, 64, 1)?)?;
        let layers = [3, 25, 54, 77];
        for world in routed::SPARK_WORLDS {
            let bank = RoutedBank::open(&view, &catalog, &RoutedRequest { programs: &programs, cards: 1, sparks: world,
                rows: 4096, decode_rows: 64, prefill: Request::Auto, decode: fitq_decode::Request::AUTO })?;
            for rank in 0..world {
                write_slot_programs(&bank.spark_dir(rank), routed::GEOMETRY, world, slots.class, bank.tile_order,
                    routed::PROGRAMS, true, 4096)?;
                let mut config = test_service_config(dir.path().to_path_buf(), dir.path().join("lib.so"), None, world, rank)?;
                config.capacity = 4096;
                config.bf16_ingress = false;
                let experts = Experts::open(&config, &view, "glm54")?;
                let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected the FITQ 2.0 worker") };
                let select = |layers: &[usize]| -> Result<WorkerSelection> {
                    let identity = WorkerIdentity::from_view_programs(&view, routed::GEOMETRY,
                        crate::shared::spark_topology::world(world)?, None, None)?;
                    WorkerSelection::new(identity, layers)?.with_model(model.clone())?.with_fitq_programs(routed::PROGRAMS)
                };
                experts.admit_selection(&mut config, &select(&layers)?)?;
                assert_eq!(config.fitq_programs, Some(routed::PROGRAMS));
                let directory = source.package_directory(&config)?;
                assert_eq!(directory, bank.spark_dir(rank));
                let order = source.validate_package_and_tile_order(&config, &directory)?;
                assert_eq!(order, bank.tile_order);
                let (staged, _) = source.plan_rank_staging(&config, order)?;
                assert_eq!(staged, bank.spark_layers(&view, rank, &layers)?, "{world} Sparks, rank {rank}");
                let quoted = crate::shared::placement::SparkAdmission::fitq2_tp_workspace(&model, routed::GEOMETRY, world,
                    rank, &directory, routed::PROGRAMS, order)?;
                assert_eq!(bank.spark_workspace(rank, &model.executions)?, quoted);
                // Layer 2 is dense, and layer 80 is a logical number.
                for wrong in [2, 80] { assert!(select(&[wrong]).and_then(|s| experts.admit_selection(&mut config, &s)).is_err()); }
            }
            for unsupported in [1, 3, 8] {
                let experts = Experts::open(&test_service_config(dir.path().to_path_buf(), dir.path().join("lib.so"), None, 1, 0)?,
                    &view, "glm54")?;
                assert!(experts.require_wire(crate::shared::spark_topology::world(unsupported)?).is_err(), "{unsupported}");
            }
        }
        Ok(())
    }

    /// Ling-3.3-flash's fq5 on 1, 2 and 4 Sparks: plan and Spark take class X's INT8 decode in both expert packages, and
    /// both refuse class H's own by name, in whichever package it is.
    #[test]
    fn ling33_sparks_decode_fq5_in_int8_with_the_programs_of_class_x() -> Result<()> {
        use crate::shared::{experts::rtx::exl3::fitq2::fixture::slot_export_manifest,
            placement::{Fitq2SparkPackagesRankInput, SparkAdmission}};
        use cuteafd_loader::plan::testing::{ling33_dense_code_4bpw, write_ling33_stock_package};
        use cuteafd_loader_io::formats::fitq2::slots::{SlotClass::{self, H, X}, SlotKernel};
        use cuteafd_loader_placement::{formats::fitq2::ExpertTileOrder, placement::SparkWorkingSet,
            plan::fitq_decode::{NoInt8, RoutedPrograms}};

        let (geometry, order) = (ExpertGeometry::LING33_UNCLAMPED, ExpertTileOrder::InputMajor);
        let dir = tempfile::tempdir()?;
        write_ling33_stock_package(dir.path(), ling33_dense_code_4bpw, |expert| ["fq4", "fq5"][expert % 2], |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let programs = RoutedPrograms { prefill: Policy::Int8, decode: Policy::Int8, c6_decode: false };
        let caps = programs.capacities(Exl3RowPolicy::for_geometry(geometry), 4096)?;
        let model = ModelAdmission::for_clients(geometry,
            SparkEndpoint { ring_depth: None, capacity: 4096, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None },
            cuteafd_loader_plan::plan::layout::configured_spark_rings()?, 1,
            cuteafd_loader_plan::plan::spark_executions::admit_family("ling33", &caps, Some(64), 4096, 1)?)?;
        let layers = [4, 63, 64, 71];
        for (world, ep, tp) in [(1usize, 1usize, 1usize), (2, 1, 2), (4, 2, 2)] {
            for decode in [[X, X], [H, X], [X, H]] {
                let (mut packages, mut plans) = (Vec::new(), Vec::new());
                for rank in 0..world {
                    let mut cfg = test_service_config(dir.path().to_path_buf(), dir.path().join("lib.so"), None, world, rank)?;
                    (cfg.capacity, cfg.bf16_ingress) = (4096, false);
                    let experts = Experts::open(&cfg, &view, "ling33")?;
                    let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected the FITQ 2.0 worker") };
                    let identity = WorkerIdentity::from_view_programs(&view, geometry, crate::shared::spark_topology::world(world)?, None, None)?;
                    let own = source.packages(&cfg)?;
                    for (package, class) in own.iter().zip(decode) {
                        for &cap in &caps {
                            let kernel = programs.slot_kernel(cap);
                            let class: SlotClass = if kernel == SlotKernel::A8Decode { class } else { H };
                            let mut doc = slot_export_manifest(package.geometry, tp, ep, class, kernel, order, [12, 1], "bf16", cap);
                            doc["bits"] = serde_json::json!(H.menu());
                            if package.geometry == ExpertGeometry::LING33_CLAMP10 { doc["activation"] = "silu_post_clamp".into(); }
                            let out = package.package.join(programs.export(cap));
                            std::fs::create_dir_all(&out)?;
                            std::fs::write(out.join("v41_exl3.json"), serde_json::to_vec(&doc)?)?;
                        }
                    }
                    experts.admit_selection(&mut cfg, &WorkerSelection::new(identity, &layers)?.with_model(model.clone())?
                        .with_fitq_programs(programs)?.with_fitq_slot_class(H))?;
                    let checked = source.validate_packages_and_tile_order(&cfg, &own, &layers);
                    if decode == [X, X] {
                        assert_eq!(checked?, order);
                    } else {
                        let error = checked.unwrap_err();
                        assert!(error.is::<NoInt8>() && format!("{error:#}").contains("fq5"), "{world} Sparks, {decode:?}: {error:#}");
                    }
                    plans.push(source.plan_rank_staging(&cfg, order)?.0.into_iter().map(|(_, plan)| plan).collect::<Vec<_>>());
                    packages.push(own);
                }
                let ranks: Vec<_> = plans.iter().zip(&packages).map(|(plans, packages)|
                    Fitq2SparkPackagesRankInput { plans, packages, device_budget: 128 << 30 }).collect();
                let working = SparkWorkingSet { spark_layers: layers.to_vec(), spark_ranks: world, prefill_lanes: 1, ..Default::default() };
                let planned = SparkAdmission::plan_fitq2_packages(&view, &packages[0], &working, world, model.clone(), programs, &ranks);
                if decode == [X, X] {
                    assert_eq!(planned?.admitted().0, layers);
                } else {
                    let error = planned.err().context("planned fq5 without a program")?;
                    assert!(error.is::<NoInt8>() && format!("{error:#}").contains("fq5"), "{world} Sparks, {decode:?}: {error:#}");
                }
            }
        }
        Ok(())
    }

    /// Ling-3.3-flash FITQ 2.0 Spark worker: EP1xTP1 (1 Spark), EP1xTP2 (2 Sparks),
    /// EP2xTP2 (4 Sparks, `ep_rank = rank / 2`, `tp_rank = rank % 2`), dual-activation
    /// `ling33_unclamped` (`L4..63`, `silu`) + `ling33_clamp10` (`L64..71`, `silu_post_clamp(10.0)`),
    /// and fail-closed 6-Spark refusal.
    #[test]
    fn ling33_spark_ep_tp_dual_activation_and_six_spark_refusal() -> Result<()> {
        use crate::shared::experts::rtx::exl3::fitq2::fixture::slot_export_manifest;
        use cuteafd_loader::plan::testing::{ling33_dense_code_4bpw, ling33_expert_code_4bpw, write_ling33_stock_package};
        use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
        use cuteafd_loader_placement::formats::fitq2::{ExpertTileOrder, RoutedProjectionKind};
        use cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms;
        use cuteafd_loader_plan::plan::spark_executions::admit_family;

        let dir = tempfile::tempdir()?;
        write_ling33_stock_package(dir.path(), ling33_dense_code_4bpw, ling33_expert_code_4bpw, |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let programs = RoutedPrograms { prefill: Policy::Int8, decode: Policy::Int8, c6_decode: false };
        let caps = programs.capacities(Exl3RowPolicy::for_geometry(ExpertGeometry::LING33_UNCLAMPED), 4096)?;
        assert!(!caps.contains(&128), "Ling-3.3 INT8 decode must never require m128: {caps:?}");
        let executions = admit_family("ling33", &caps, Some(64), 4096, 1)?;
        let model = ModelAdmission::for_clients(
            ExpertGeometry::LING33_UNCLAMPED,
            SparkEndpoint { ring_depth: None, capacity: 4096, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None },
            cuteafd_loader_plan::plan::layout::configured_spark_rings()?,
            1,
            executions,
        )?;
        let order = ExpertTileOrder::InputMajor;
        let class = SlotClass::H;

        let write_pkg = |root: &std::path::Path, geometry: ExpertGeometry, tp: usize, ep: usize| -> Result<()> {
            for &cap in &caps {
                let mut doc = slot_export_manifest(geometry, tp, ep, class, programs.slot_kernel(cap), order, [12, 1], "bf16", cap);
                if geometry == ExpertGeometry::LING33_CLAMP10 {
                    doc["activation"] = serde_json::json!("silu_post_clamp");
                }
                let out = root.join(programs.export(cap));
                std::fs::create_dir_all(&out)?;
                std::fs::write(out.join("v41_exl3.json"), serde_json::to_vec(&doc)?)?;
            }
            Ok(())
        };

        for (world, expected_ep, expected_tp) in [(1usize, 1usize, 1usize), (2, 1, 2), (4, 2, 2)] {
            for rank in 0..world {
                let mut config = test_service_config(dir.path().to_path_buf(), dir.path().join("lib.so"), None, world, rank)?;
                config.capacity = 4096;
                config.bf16_ingress = false;
                let experts = Experts::open(&config, &view, "ling33")?;
                let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected FITQ 2.0 worker") };
                assert_eq!(source.ep_tp(world)?, (expected_ep, expected_tp));
                let unclamped_dir = source.package_directory(&config)?;
                let clamp10_dir = source.clamp10_package_directory(&config).unwrap()?;
                write_pkg(&unclamped_dir, ExpertGeometry::LING33_UNCLAMPED, expected_tp, expected_ep)?;
                write_pkg(&clamp10_dir, ExpertGeometry::LING33_CLAMP10, expected_tp, expected_ep)?;

                let select = |layers: &[usize]| -> Result<WorkerSelection> {
                    let identity = WorkerIdentity::from_view_programs(
                        &view,
                        ExpertGeometry::LING33_UNCLAMPED,
                        crate::shared::spark_topology::world(world)?,
                        None,
                        None,
                    )?;
                    Ok(WorkerSelection::new(identity, layers)?
                        .with_model(model.clone())?
                        .with_fitq_programs(programs)?
                        .with_fitq_slot_class(class))
                };
                // Dense layer 3 must be refused; routed layers spanning unclamped (4, 63) and clamp10 (64, 71) succeed.
                assert!(experts.admit_selection(&mut config, &select(&[3])?).is_err());
                experts.admit_selection(&mut config, &select(&[4, 63, 64, 71])?)?;
                assert_eq!(source.validate_package_and_tile_order(&config, &unclamped_dir)?, order);

                let (staged, plan) = source.plan_rank_staging(&config, order)?;
                assert_eq!(staged.len(), 4);
                assert_eq!((plan.ep_groups, plan.routed_tp), (expected_ep, expected_tp));
                let expected_ep_rank = rank / expected_tp;
                let expected_tp_rank = rank % expected_tp;
                let expected_experts = 512 / expected_ep;
                let expected_width = 1280 / expected_tp;
                for (_, layer_plan) in &staged {
                    assert_eq!(layer_plan.experts, expected_experts);
                    cuteafd_loader_placement::formats::fitq2::verify_fitq2_ep_expert_block(
                        layer_plan,
                        expected_ep_rank,
                        expected_ep,
                        512,
                    )?;
                    assert_eq!(layer_plan.local_intermediate, expected_width);
                    assert_eq!(layer_plan.intermediate_start, expected_tp_rank * expected_width);
                    // FITQ writes an expert's gate over its up in one record, and each rank reads its rows of both halves.
                    let start = expected_tp_rank * expected_width;
                    let prefix = format!("{}.experts.{}", layer_plan.layer_prefix, expected_ep_rank * expected_experts);
                    let read: Vec<_> = layer_plan.projections[..3].iter()
                        .map(|p| (p.kind, p.record_name.clone(), p.global_shape, p.s_row_range.clone(), p.in_sign_range.clone())).collect();
                    assert_eq!(read, [
                        (RoutedProjectionKind::Gate, format!("{prefix}.gate_up"), [2560, 4096], start..start + expected_width, 0..4096),
                        (RoutedProjectionKind::Up, format!("{prefix}.gate_up"), [2560, 4096], 1280 + start..1280 + start + expected_width, 0..4096),
                        (RoutedProjectionKind::Down, format!("{prefix}.down"), [4096, 1280], 0..4096, start..start + expected_width),
                    ]);
                }

                // Swapping unclamped activation into clamp10 package must fail closed.
                if world == 4 && rank == 0 {
                    let pkgs = source.packages(&config)?;
                    cuteafd_core::ExpertPackage::check_process(&pkgs, ExpertGeometry::LING33_UNCLAMPED)?;
                    cuteafd_core::ExpertPackage::check_process(&pkgs, ExpertGeometry::LING33_CLAMP10)?;
                    assert!(cuteafd_core::ExpertPackage::check_process(&pkgs, ExpertGeometry::GLM5_FLASH).is_err());
                    assert_eq!(source.validate_packages_and_tile_order(&config, &pkgs, &[4, 63, 64, 71])?, order);

                    write_pkg(&clamp10_dir, ExpertGeometry::LING33_UNCLAMPED, expected_tp, expected_ep)?;
                    assert!(source.validate_package_and_tile_order(&config, &unclamped_dir).is_err());
                    assert!(source.validate_packages_and_tile_order(&config, &pkgs, &[4, 63, 64, 71]).is_err());
                    // When only unclamped layers (4, 63) are selected, Clamp10 isn't bound/checked.
                    assert_eq!(source.validate_packages_and_tile_order(&config, &pkgs, &[4, 63])?, order);
                    write_pkg(&clamp10_dir, ExpertGeometry::LING33_CLAMP10, expected_tp, expected_ep)?;
                }
            }
        }

        // End-to-end 4-Spark EP2xTP2 multi-package SparkAdmission::plan_fitq2_packages vs
        // backend::fitq2_workspace equality: 2 active packages (L4..71) vs 1 active package (L64..71).
        {
            use crate::shared::experts::service::modules::Fitq2PreparedRank;
            use crate::shared::placement::{
                Fitq2RemoteSparkRankInput, Fitq2SparkPackagesRankInput, SparkAdmission,
            };
            use cuteafd_core::ExpertPackage;
            use cuteafd_loader_io::Exl3Codebook;
            use cuteafd_loader_placement::placement::SparkWorkingSet;

            let world = 4usize;
            let budget = 128usize << 30;
            let mut rank_configs = Vec::with_capacity(world);
            let mut rank_pkgs = Vec::with_capacity(world);
            for rank in 0..world {
                let mut cfg = test_service_config(dir.path().to_path_buf(), dir.path().join("lib.so"), None, world, rank)?;
                cfg.capacity = 4096;
                cfg.bf16_ingress = false;
                let experts = Experts::open(&cfg, &view, "ling33")?;
                let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected FITQ 2.0 worker") };
                let identity = WorkerIdentity::from_view_programs(
                    &view,
                    ExpertGeometry::LING33_UNCLAMPED,
                    crate::shared::spark_topology::world(world)?,
                    None,
                    None,
                )?;
                let sel = WorkerSelection::new(identity, &[4, 63, 64, 71])?
                    .with_model(model.clone())?
                    .with_fitq_programs(programs)?
                    .with_fitq_slot_class(class);
                experts.admit_selection(&mut cfg, &sel)?;
                rank_pkgs.push(source.packages(&cfg)?);
                rank_configs.push(cfg);
            }

            let admit_subset = |spark_layers: &[usize]| -> Result<(SparkAdmission, Vec<usize>)> {
                let mut staged_by_rank = Vec::with_capacity(world);
                let mut worker_ws = Vec::with_capacity(world);
                for rank in 0..world {
                    let mut cfg = rank_configs[rank].clone();
                    cfg.selected_layers = Some(spark_layers.to_vec());
                    let experts = Experts::open(&cfg, &view, "ling33")?;
                    let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected FITQ 2.0 worker") };
                    let (staged, rank_plan) = source.plan_rank_staging(&cfg, order)?;
                    let prepared = Fitq2PreparedRank {
                        packages: rank_pkgs[rank].clone(),
                        exports: cfg.exl3_exports(Exl3Codebook::FitqF32)?,
                        staged_layers: staged.clone(),
                        rank_plan,
                    };
                    worker_ws.push(backend::fitq2_workspace(&cfg, &prepared)?);
                    staged_by_rank.push(staged.into_iter().map(|(_, p)| p).collect::<Vec<_>>());
                }
                let working = SparkWorkingSet {
                    rtx_layers: Vec::new(),
                    spark_layers: spark_layers.to_vec(),
                    spark_ranks: world,
                    prefill_lanes: 1,
                };
                let inputs: Vec<Fitq2SparkPackagesRankInput<'_>> = (0..world)
                    .map(|r| Fitq2SparkPackagesRankInput {
                        plans: &staged_by_rank[r],
                        packages: &rank_pkgs[r],
                        device_budget: budget,
                    })
                    .collect();
                let admitted = SparkAdmission::plan_fitq2_packages(
                    &view,
                    &rank_pkgs[0],
                    &working,
                    world,
                    model.clone(),
                    programs,
                    &inputs,
                )?;
                Ok((admitted, worker_ws))
            };

            let (both_adm, both_worker_ws) = admit_subset(&[4, 63, 64, 71])?;
            let (clamp_adm, clamp_worker_ws) = admit_subset(&[64, 71])?;
            let both_owners = both_adm.execution_owners().context("missing 2-pkg owners")?;
            let clamp_owners = clamp_adm.execution_owners().context("missing 1-pkg owners")?;
            for r in 0..world {
                assert_eq!(
                    both_owners[r].total().unwrap() as usize,
                    both_worker_ws[r],
                    "rank {r}: coordinator plan_fitq2_packages and Spark worker fitq2_workspace must agree (2 packages)"
                );
                assert_eq!(
                    clamp_owners[r].total().unwrap() as usize,
                    clamp_worker_ws[r],
                    "rank {r}: coordinator plan_fitq2_packages and Spark worker fitq2_workspace must agree (1 package)"
                );
                assert!(
                    both_owners[r].device_bytes > clamp_owners[r].device_bytes,
                    "rank {r}: 2 active packages must charge private allocations of both ({} vs {})",
                    both_owners[r].device_bytes,
                    clamp_owners[r].device_bytes
                );
                assert_eq!(
                    both_owners[r].pinned_bytes, clamp_owners[r].pinned_bytes,
                    "rank {r}: pinned route staging is shared once across packages"
                );
            }

            // Remote-worker multi-package admission accepts valid entries and fails closed on bad entries.
            let mut staged_all = Vec::with_capacity(world);
            for rank in 0..world {
                let experts = Experts::open(&rank_configs[rank], &view, "ling33")?;
                let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected FITQ 2.0 worker") };
                let (staged, _) = source.plan_rank_staging(&rank_configs[rank], order)?;
                staged_all.push(staged.into_iter().map(|(_, p)| p).collect::<Vec<_>>());
            }
            let working_all = SparkWorkingSet {
                rtx_layers: Vec::new(),
                spark_layers: vec![4, 63, 64, 71],
                spark_ranks: world,
                prefill_lanes: 1,
            };
            let remote_inputs: Vec<Fitq2RemoteSparkRankInput<'_>> = (0..world)
                .map(|r| Fitq2RemoteSparkRankInput {
                    plans: &staged_all[r],
                    workspace_bound: both_owners[r],
                    device_budget: budget,
                })
                .collect();
            SparkAdmission::plan_fitq2_remote_workers_packages(
                &view,
                &rank_pkgs[0],
                &working_all,
                world,
                model.clone(),
                programs,
                &remote_inputs,
            )?;

            // Negative fail-closed tests: uncovered layer, doubly-covered layer, non-activation geometry mismatch.
            let mut uncovered = rank_pkgs[0].clone();
            uncovered[1].layers.retain(|&l| l != 64);
            let err_uncovered = format!(
                "{:#}",
                SparkAdmission::plan_fitq2_remote_workers_packages(
                    &view, &uncovered, &working_all, world, model.clone(), programs, &remote_inputs
                )
                .err()
                .context("expected uncovered layer refusal")?
            );
            assert!(err_uncovered.contains("layer 64"), "uncovered error must name layer 64: {err_uncovered}");

            let mut twice = rank_pkgs[0].clone();
            twice[0].layers.push(64);
            let err_twice = format!(
                "{:#}",
                SparkAdmission::plan_fitq2_remote_workers_packages(
                    &view, &twice, &working_all, world, model.clone(), programs, &remote_inputs
                )
                .err()
                .context("expected doubly-covered layer refusal")?
            );
            assert!(
                err_twice.contains("both cover layer 64"),
                "doubly-covered error must name layer 64: {err_twice}"
            );

            let mut bad_geom = rank_pkgs[0].clone();
            bad_geom[1].geometry = ExpertGeometry { intermediate: 2560, ..ExpertGeometry::LING33_CLAMP10 };
            let err_geom = format!(
                "{:#}",
                SparkAdmission::plan_fitq2_remote_workers_packages(
                    &view, &bad_geom, &working_all, world, model.clone(), programs, &remote_inputs
                )
                .err()
                .context("expected non-activation geometry mismatch refusal")?
            );
            assert!(
                err_geom.contains("differs from") && err_geom.contains("i2560"),
                "geometry mismatch error must name package & geometry: {err_geom}"
            );
            let _ = ExpertPackage::check(&rank_pkgs[0])?;
        }

        // Fail-closed 6-Spark refusal citing 1280 % 6 != 0 && 512 % 6 != 0 and recommending 2 or 4 Sparks.
        let cfg1 = test_service_config(dir.path().to_path_buf(), dir.path().join("lib.so"), None, 1, 0)?;
        let experts = Experts::open(&cfg1, &view, "ling33")?;
        let err6 = format!("{:#}", experts.require_wire(crate::shared::spark_topology::world(6)?).unwrap_err());
        assert!(
            err6.contains("1280 % 6 != 0") && err6.contains("512 % 6 != 0") && err6.contains("2 Sparks") && err6.contains("4 Sparks"),
            "unexpected 6-Spark refusal: {err6}"
        );
        for unsupported in [3usize, 5, 7, 8] {
            assert!(experts.require_wire(crate::shared::spark_topology::world(unsupported)?).is_err(), "{unsupported}");
        }
        Ok(())
    }

    /// Layer, rows, decode.
    type Glm54Call = (usize, usize, bool);

    /// The sums over the ranks of a GLM-5.4 world that replies in BF16.
    fn glm54_spark_sums(library: &NativeLibrary, native: &std::path::Path, world: usize, dir: &std::path::Path, layers: &[usize],
        base: &cuteafd_loader_glm54::families::glm54::live::Rows, calls: &[Glm54Call]) -> Result<Vec<Vec<f32>>> {
        use cuteafd_core::SparkReplyFormat::Bf16;
        let calls = calls.iter().map(|&call| (call, Bf16)).collect::<Vec<_>>();
        let hidden = cuteafd_loader_glm54::families::glm54::routed::GEOMETRY.hidden as usize;
        Ok(glm54_spark_replies(library, native, world, dir, layers, base, &calls)?.iter()
            .map(|ranks| crate::shared::experts::reply::host::sum(Bf16, ranks, hidden)).collect())
    }

    /// The replies `[call][rank]` of a GLM-5.4 world, one rank after the other on one Spark, through the worker's own
    /// loading and execution. A decoded row has to have the same bits at every row count, at every place among the rows,
    /// and in a second call.
    fn glm54_spark_replies(library: &NativeLibrary, native: &std::path::Path, world: usize, dir: &std::path::Path, layers: &[usize],
        base: &cuteafd_loader_glm54::families::glm54::live::Rows, calls: &[(Glm54Call, cuteafd_core::SparkReplyFormat)])
        -> Result<Vec<Vec<Vec<u8>>>> {
        use crate::shared::{experts::{execution::HostExpertExchange, exl3::execution::Exl3Epilogue}, memory::{HostAllocation, TEST}};
        use cuteafd_core::ExecutionOwner;
        use cuteafd_loader_glm54::families::glm54::routed;
        use cuteafd_transport::{expert::{BackboneRequest, SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
            ExpertProtocolV2Request, ExpertProtocolV2RequestView, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor,
            ExpertV2Dtype, ExpertV2SourceKind, ProtocolV2RequestDevicePayload, EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN};

        const HIDDEN: usize = routed::GEOMETRY.hidden as usize;
        let view = CheckpointView::select(dir, CoreView::Original)?;
        let decode_rows = calls.iter().filter(|(call, _)| call.2).map(|(call, _)| call.1).max().unwrap_or(0).max(64);
        let model = ModelAdmission::for_clients(routed::GEOMETRY,
            SparkEndpoint { ring_depth: None, capacity: 4096, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None },
            cuteafd_loader_plan::plan::layout::configured_spark_rings()?, 1, routed::spark_executions(4096, decode_rows, 1)?)?;

        let mut out: Vec<Vec<Vec<u8>>> = vec![Vec::new(); calls.len()];
        for rank in 0..world {
            let mut config = test_service_config(dir.to_path_buf(), native.to_path_buf(), None, world, rank)?;
            config.capacity = 4096;
            config.bf16_ingress = false;
            let experts = Experts::open(&config, &view, "glm54")?;
            let Experts::Fitq2(source) = &experts else { anyhow::bail!("expected the FITQ 2.0 worker") };
            let identity = WorkerIdentity::from_view_programs(&view, routed::GEOMETRY,
                crate::shared::spark_topology::world(world)?, None, None)?;
            experts.admit_selection(&mut config, &WorkerSelection::new(identity, layers)?.with_model(model.clone())?
                .with_fitq_programs(routed::PROGRAMS)?)?;
            let mut modules = super::modules::WarmModules::load_fitq2(library, source, &config, None)?;
            let prepared = modules.take_fitq2_plan()?;
            let (weights, budget) = super::backend::load_fitq2(library, source, &config, prepared, None)?;
            let executor = SparkWorld::canonical(world)?.topology().executor_id(rank)?;
            let mut replies = Vec::new();
            for decode in [false, true] {
                let extent = model.executions.owners().find(|extent| decode == matches!(extent.owner, ExecutionOwner::Decode(0))
                    && (decode || extent.owner == ExecutionOwner::Prefill)).context("no such execution")?;
                let mut config = config.clone();
                config.capacity = extent.capacity;
                let mut execution = weights.execution(library, &config, extent.compiled, extent, budget, &mut modules,
                    Exl3Epilogue::Sum, None)?;
                execution.defer(usize::from(extent.buffered_units), extent.staging_rows as usize, extent.owner)?;
                execution.prepare_waves(extent)?;
                let super::backend::Execution::Exl3(worker) = &mut execution else { anyhow::bail!("not the EXL3 worker") };
                let mut exchange = HostExpertExchange::new(extent.capacity)?;
                for (index, &((layer, count, _), format)) in calls.iter().enumerate().filter(|(_, call)| call.0.2 == decode) {
                    let rows = base.repeated(count);
                    let kind = if decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill };
                    let mut request = ExpertProtocolV2Request::new(900 + index as u64, 17, layer as u32, HIDDEN as u32,
                        ExpertV2Dtype::Fp8E4m3Ue8m0K32,
                        (0..count as u32).map(|row| ExpertProtocolV2RowDescriptor { row_id: u64::from(row), source_kind: kind,
                            source_request_id: 1, token_position: u64::from(row), route_offset: row * 8, route_count: 8 }).collect(),
                        rows.ids.iter().zip(&rows.weights).enumerate().map(|(at, (&expert_id, &gate_weight))|
                            ExpertProtocolV2RouteEntry { row_index: (at / 8) as u32, expert_id, gate_weight }).collect(),
                        rows.wire)?;
                    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                    if format != cuteafd_core::SparkReplyFormat::Bf16 {
                        let formats = cuteafd_core::spark_reply::SparkReplyFormats { prefill: None, decode: Some(format) };
                        ensure!(request.select_combined_reply(formats)?.format == format, "call {index} replies in another format");
                    }
                    let row = format.row_bytes(HIDDEN).context("the width of a reply")?;
                    let encoded = request.encode()?;
                    let mut frame = HostAllocation::new(library, encoded.len(), TEST)?;
                    frame.bytes_mut().copy_from_slice(&encoded);
                    let (start, bytes) = (EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN, count * row);
                    let mut reply = HostAllocation::new(library, start + bytes + 64, TEST)?;
                    reply.bytes_mut().fill(0xa5);
                    let payload = ExpertProtocolV2RequestView::parse(frame.bytes())?;
                    let mapped = ProtocolV2RequestDevicePayload { hidden_payload: cuteafd_ffi::CuteafdDeviceBuffer {
                            ptr: payload.hidden_payload().as_ptr().cast_mut().cast(), bytes: payload.hidden_payload().len(),
                            ..library.cuda_host_buffer_device_alias(frame.buffer)? },
                        execution_lane: 0, response_slot: Some(library.cuda_host_buffer_device_alias(reply.buffer)?) };
                    worker.bind_layer(layers.iter().position(|&resident| resident == layer).context("layer")?)?;
                    let request = BackboneRequest::parse(frame.bytes(), extent.capacity)?;
                    // SAFETY: the frame and the reply outlive the drain below.
                    let served = unsafe { worker.execute_mapped_payload(&request, executor, &mut exchange, mapped)? };
                    worker.flush_staged()?;
                    worker.synchronize()?;
                    worker.complete()?;
                    ensure!(served.is_some(), "rank {rank}: call {index} wasn't served into its reply");
                    let reply = reply.bytes();
                    ensure!(reply[..start].iter().chain(&reply[start + bytes..]).all(|&b| b == 0xa5), "rank {rank}: call {index} wrote past its reply");
                    replies.push((index, reply[start..start + bytes].to_vec()));
                }
            }
            replies.sort_unstable_by_key(|&(index, _)| index);
            for (index, reply) in replies {
                let ((layer, count, decode), format) = calls[index];
                if decode {
                    let first = calls.iter().position(|call| (call.0.0, call.0.2, call.1) == (layer, true, format)).unwrap();
                    let full: &[u8] = if first == index { &reply } else { &out[first][rank] };
                    ensure!(full.starts_with(&reply), "rank {rank}: {count} decode rows in {format}, call {index}, give other bits");
                    // The rows repeat, so each one comes back at other places.
                    let turn = base.count() * format.row_bytes(HIDDEN).unwrap();
                    ensure!(reply.chunks(turn).all(|again| reply.starts_with(again)),
                        "rank {rank}: a row in {format}, call {index}, has other bits at another place");
                }
                out[index].push(reply);
            }
            drop(weights);
            println!("rank {rank} of {world} served {} calls", calls.len());
        }
        Ok(out)
    }

    /// What a Spark launches for a request, with fake programs: decode requests of 65 to 128 rows take two launches of
    /// decode programs, whose rows follow each other in every plane and in the reply. Prefill requests take one, with the
    /// prefill program from 65 rows on.
    #[test]
    fn a_spark_runs_65_to_128_decode_rows_as_two_launches() -> Result<()> {
        use crate::shared::experts::rtx::exl3::fitq2::fixture::{install_cpu_slot_modules, write_slot_programs};
        use cuteafd_core::SparkReplyFormat::Bf16;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_glm54::families::glm54::{live::{self, Rows}, routed::{self, package_name}, testing, Catalog};
        use cuteafd_loader_placement::formats::fitq2::{ExpertTileOrder, Fitq2RoutedPrograms};
        const CHILD: &str = "CUTEAFD_SPARK_LAUNCHES_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "shared::experts::service::fitq2_service_tests::a_spark_runs_65_to_128_decode_rows_as_two_launches", "--nocapture"])
                .env(CHILD, "1").output()?;
            ensure!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"),
                "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return Ok(());
        }
        let geometry = routed::GEOMETRY;
        cuteafd_core::set_expert_geometry(geometry).map_err(|set| anyhow::anyhow!("geometry {set:?}"))?;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_memory(&library, 0, 96 << 30)?;
        fixture.configure_device_identity(&library, 48, 12, 1, "fixture")?;
        let dir = tempfile::tempdir_in(fixture.directory())?;
        testing::write_live(dir.path(), &[], live::three_bits);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let routed_programs = Catalog::open(&view)?.routed_programs(&view)?;
        let Fitq2RoutedPrograms::Slots(slots) = routed_programs else { anyhow::bail!("expected slot programs") };
        testing::write_programs(dir.path(), routed_programs, &[1], &[2]);
        let capacities = routed::PROGRAMS.capacities(cuteafd_core::Exl3RowPolicy::Nearest, 4096)?;
        let modules = (0..2).map(|rank| {
            let layout = dir.path().join("exl3").join(package_name(routed_programs)).join(format!("tp2-rank{rank}"));
            write_slot_programs(&layout, geometry, 2, slots.class, ExpertTileOrder::InputMajor, routed::PROGRAMS, true, 4096)?;
            let directories: Vec<_> = capacities.iter().map(|&capacity| layout.join(routed::PROGRAMS.export(capacity))).collect();
            install_cpu_slot_modules(&directories, geometry, 2, slots.class, 2)
        }).collect::<Result<Vec<_>>>()?;
        // Every rank serves the prefill requests before the decode requests.
        let calls: Vec<_> = [false, true].into_iter().flat_map(|decode| [128usize, 127, 65, 64, 63, 1].map(|rows| (26, rows, decode))).collect();
        glm54_spark_replies(&library, &dir.path().join("lib.so"), 2, dir.path(), &[26], &Rows::new(128, 0),
            &calls.iter().map(|&call| (call, Bf16)).collect::<Vec<_>>())?;
        // The first row and the number of rows of each launch.
        let expected: Vec<(usize, usize)> = calls.iter().flat_map(|&(_, rows, decode)|
            if decode && rows > 64 { vec![(0, 64), (64, rows - 64)] } else { vec![(0, rows)] }).collect();
        let (hidden, pitch) = (geometry.hidden as usize, geometry.hidden as usize * 33 / 32);
        let wire = Fixture::take_exl3_launches(&library)?;
        assert_eq!(wire.len(), 2 * expected.len());
        for (modules, wire) in modules.iter().zip(wire.chunks(expected.len())) {
            // Per program its launches in order, each with its routes, its rows and all other pointers.
            let mut launched = modules.iter().map(|module| {
                let took = Fixture::take_exl3_launches(module)?;
                let routes = took.iter().filter(|call| call.kind == 'r');
                Ok(routes.zip(took.split(|call| call.kind == 'r').skip(1)).map(|(routes, calls)|
                    (routes.ptrs[0], routes.rows, calls.iter().flat_map(|call| call.ptrs.clone()).collect::<Vec<_>>())).collect())
            }).collect::<Result<Vec<std::collections::VecDeque<_>>>>()?;
            let mut start = (0, 0, Vec::new());
            for (wire, &(first, rows)) in wire.iter().zip(&expected) {
                let program = capacities.iter().position(|&capacity| capacity as usize >= rows).unwrap();
                let (routes, count, pointers) = launched[program].pop_front().with_context(|| format!("no launch of {rows} rows"))?;
                assert_eq!((wire.kind, wire.rows, count), ('w', rows, rows));
                if first == 0 {
                    start = (wire.ptrs[0], routes, pointers);
                    continue;
                }
                assert_eq!((wire.ptrs[0] - start.0, routes - start.1), (first * pitch, first * 32));
                // The weights and the reply lie as far behind those of the first launch.
                for step in [first * 32, first * hidden * 2] {
                    assert!(start.2.iter().any(|ptr| pointers.contains(&(ptr + step))), "{rows} rows from {first} on: nothing moved by {step} bytes");
                }
            }
            assert!(launched.iter().all(|left| left.is_empty()), "launches nobody asked for: {launched:?}");
        }
        Ok(())
    }

    /// The number of Sparks and the native library that the environment names.
    fn glm54_spark_setup() -> Result<(usize, PathBuf, NativeLibrary)> {
        let geometry = cuteafd_loader_glm54::families::glm54::routed::GEOMETRY;
        let world = std::env::var("CUTEAFD_SPARK_WORLD").context("set CUTEAFD_SPARK_WORLD")?.parse()?;
        let native = PathBuf::from(std::env::var_os("CUTEAFD_NATIVE_LIB").context("set CUTEAFD_NATIVE_LIB")?);
        if let Err(set) = cuteafd_core::set_expert_geometry(geometry) {
            ensure!(set == geometry, "the process has geometry {set:?}; run these tests without others");
        }
        // SAFETY: these opt-in tests load only the operator's own native library.
        let library = unsafe { NativeLibrary::load(&native)? };
        library.cuda_set_device(0)?;
        Ok((world, native, library))
    }

    /// The sum of the ranks comes as close to the host's reference as INT8 allows, and is far from a reference with a
    /// mistake in it. Everything is printed before the limit judges it.
    #[test]
    #[ignore = "requires an SM121 Spark, CUTEAFD_NATIVE_LIB of a build with GLM-5.4's Spark expert programs beside it, and CUTEAFD_SPARK_WORLD (2 or 4)"]
    fn glm54_spark_ranks_add_up_to_the_reference() -> Result<()> {
        use cuteafd_loader_glm54::families::glm54::{live::{self, error, Mistake, Rows, LIMIT}, testing};
        let (world, native, library) = glm54_spark_setup()?;
        let (dir, layers, base) = (tempfile::tempdir()?, [26, 53, 54], Rows::new(16, 0));
        testing::write_live(dir.path(), &layers, live::code);
        // Layer 26 comes back at the end, as in the second cycle.
        let calls = [(26, 64, true), (26, 1, true), (26, 7, true), (26, 17, true), (26, 33, true), (53, 64, true), (54, 64, true),
            (26, 256, false), (26, 4096, false), (53, 1000, false), (26, 64, true)];
        let sums = glm54_spark_sums(&library, &native, world, dir.path(), &layers, &base, &calls)?;
        let work = tempfile::tempdir()?;
        let (mut largest, mut smallest) = (0f64, f64::INFINITY);
        for layer in layers {
            let want = live::reference(work.path(), layer, &base, None)?;
            for (&(_, rows, decode), sum) in calls.iter().zip(&sums).filter(|(call, _)| call.0 == layer) {
                let error = error(sum, &want);
                largest = largest.max(error);
                println!("{world} Sparks, layer {layer}, {rows} rows, decode {decode}: largest error {error:.5}");
            }
        }
        for mistake in Mistake::ALL {
            let wrong = live::reference(work.path(), 26, &base, Some(mistake))?;
            let errors = [error(&sums[0], &wrong), error(&sums[7], &wrong)];
            smallest = errors.into_iter().fold(smallest, f64::min);
            println!("{world} Sparks, {mistake:?} in the reference of layer 26, errors in decode and prefill: {errors:.5?}");
        }
        println!("{world} Sparks: largest error {largest:.5}, smallest error with a mistake {smallest:.5}, limit {LIMIT}");
        ensure!(largest <= LIMIT && smallest > LIMIT, "the limit {LIMIT} is not between {largest:.5} and {smallest:.5}");
        Ok(())
    }

    /// A row of a step of up to 128 rows has the bits it has alone, wherever the step is cut into two launches, in each
    /// format of the reply. Prefill steps stay one launch.
    #[test]
    #[ignore = "requires an SM121 Spark, CUTEAFD_NATIVE_LIB of a release build with GLM-5.4's Spark programs beside it, and CUTEAFD_SPARK_WORLD (2 or 4)"]
    fn glm54_spark_rows_have_the_same_bits_alone_and_among_128() -> Result<()> {
        use cuteafd_core::SparkReplyFormat::{Bf16, Fp8, Nvfp4};
        use cuteafd_loader_glm54::families::glm54::{live::{self, Rows}, routed::GEOMETRY, testing};
        let hidden = GEOMETRY.hidden as usize;
        let (world, native, library) = glm54_spark_setup()?;
        let (dir, rows) = (tempfile::tempdir()?, Rows::new(128, 0));
        testing::write_live(dir.path(), &[26], live::code);
        let counts = [128usize, 127, 65, 64, 63, 1];
        let calls = [Bf16, Fp8, Nvfp4].into_iter().flat_map(|format| counts.map(|count| ((26, count, true), format))).collect::<Vec<_>>();
        // Within a load the shorter steps are compared with the longest one. The other loads start at another row, so that
        // the cut falls elsewhere, and the first row of each runs alone.
        let mut first = Vec::new();
        for start in [0usize, 1, 37, 64, 127] {
            let [head, tail] = [start..128, 0..start].map(|part| rows.part(part));
            let base = Rows { wire: [head.wire, tail.wire].concat(), values: [head.values, tail.values].concat(),
                ids: [head.ids, tail.ids].concat(), weights: [head.weights, tail.weights].concat() };
            let mut replies = glm54_spark_replies(&library, &native, world, dir.path(), &[26], &base, &calls)?;
            if start == 0 { first = std::mem::take(&mut replies); continue; }
            for (index, &((_, count, _), format)) in calls.iter().enumerate() {
                let width = format.row_bytes(hidden).context("the width of a reply")?;
                let whole = &first[calls.iter().position(|call| call.1 == format).unwrap()];
                for (rank, (got, whole)) in replies[index].iter().zip(whole).enumerate() {
                    for (at, got) in got.chunks_exact(width).enumerate() {
                        let row = (start + at) % 128;
                        ensure!(got == &whole[row * width..][..width], "rank {rank}, {format}: row {row} differs in {count} decode rows from row {start} on");
                    }
                }
            }
            println!("{world} Sparks, from row {start} on: every row as in the first load");
        }
        let work = tempfile::tempdir()?;
        let want = live::reference(work.path(), 26, &rows, None)?;
        let calls = [(26, 128, true), (26, 65, false), (26, 128, false)];
        for (&(_, count, decode), sum) in calls.iter().zip(glm54_spark_sums(&library, &native, world, dir.path(), &[26], &rows, &calls)?) {
            let error = live::check("128 rows", &sum, &want[..count * hidden])?;
            println!("{world} Sparks, {count} rows, decode {decode}: largest error {error:.5}");
        }
        Ok(())
    }

    /// The package with 3 bits everywhere runs the programs of class M. The host can't decode it, so the same matrices in
    /// a package of class H are the reference.
    #[test]
    #[ignore = "requires an SM121 Spark, CUTEAFD_NATIVE_LIB of a build with GLM-5.4's Spark expert programs beside it, and CUTEAFD_SPARK_WORLD (2 or 4)"]
    fn glm54_spark_three_bit_package_gives_what_class_h_gives() -> Result<()> {
        use cuteafd_loader_glm54::families::glm54::{live::{self, error, Rows, LIMIT}, testing};
        let (world, native, library) = glm54_spark_setup()?;
        let (layers, base) = ([26, 53], Rows::new(16, 0));
        let calls = [(26, 64, true), (26, 17, true), (26, 256, false), (26, 4096, false), (53, 64, true)];
        let run = |code: fn(usize) -> &'static str| -> Result<Vec<Vec<f32>>> {
            let dir = tempfile::tempdir()?;
            testing::write_live(dir.path(), &layers, code);
            glm54_spark_sums(&library, &native, world, dir.path(), &layers, &base, &calls)
        };
        let (got, want) = (run(live::three_bits)?, run(live::three_bits_in_class_h)?);
        let errors: Vec<f64> = got.iter().zip(&want).map(|(got, want)| error(got, want)).collect();
        let other = error(&got[0], &want[4]);
        println!("{world} Sparks, class M against class H at {calls:?}: {errors:.5?}, equal bits {:?}; against the other layer \
            {other:.5}", got.iter().zip(&want).map(|(a, b)| a == b).collect::<Vec<_>>());
        ensure!(errors.iter().all(|&error| error <= LIMIT) && other > LIMIT, "class M differs from class H, or two layers don't");
        Ok(())
    }

    /// Compressed decode replies against the BF16 ones of the same load, against the reference, and against what the
    /// format itself loses when the host encodes the BF16 replies. With `CUTEAFD_REPLY_DIR` the replies are kept for
    /// `gpu_adds_the_replies_of_glm54_sparks`. Everything is printed before the limits judge it.
    #[test]
    #[ignore = "requires an SM121 Spark, CUTEAFD_NATIVE_LIB of a release build with GLM-5.4's Spark programs beside it, and CUTEAFD_SPARK_WORLD (2 or 4)"]
    fn glm54_spark_compressed_replies_lose_what_their_format_loses() -> Result<()> {
        use crate::shared::experts::reply::host;
        use cuteafd_core::SparkReplyFormat::{Bf16, Fp8, Nvfp4};
        use cuteafd_loader_glm54::families::glm54::{live::{self, error, Rows}, routed::GEOMETRY, testing};
        let hidden = GEOMETRY.hidden as usize;
        let (world, native, library) = glm54_spark_setup()?;
        let (dir, layers, base) = (tempfile::tempdir()?, [26, 53], Rows::new(16, 0));
        testing::write_live(dir.path(), &layers, live::code);
        let counts = [64usize, 1, 2, 7, 15, 16, 17, 31, 33, 48, 63, 64];
        let calls = [Bf16, Fp8, Nvfp4].into_iter().flat_map(|format| counts.iter().map(move |&rows| ((26, rows, true), format))
            .chain([((53, 64, true), format)])).collect::<Vec<_>>();
        let replies = glm54_spark_replies(&library, &native, world, dir.path(), &layers, &base, &calls)?;
        let of = |layer, format| &replies[calls.iter().position(|call| *call == ((layer, 64, true), format)).unwrap()];
        let (work, keep) = (tempfile::tempdir()?, std::env::var_os("CUTEAFD_REPLY_DIR").map(PathBuf::from));
        let mut wrong = Vec::new();
        for layer in layers {
            let want = live::reference(work.path(), layer, &base, None)?;
            if let Some(keep) = &keep {
                std::fs::write(keep.join(format!("{layer}-reference")), want.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
                for format in [Bf16, Fp8, Nvfp4] {
                    for (rank, reply) in of(layer, format).iter().enumerate() {
                        std::fs::write(keep.join(format!("{world}-{layer}-{format}-{rank}")), reply)?;
                    }
                }
            }
            let plain = host::sum(Bf16, of(layer, Bf16), hidden);
            let largest = of(layer, Bf16).iter().flat_map(|reply| host::decode(Bf16, reply, hidden)).fold(0f32, |most, v| most.max(v.abs()));
            let off = error(&plain, &want);
            println!("{world} Sparks, layer {layer}, bf16: error {off:.5}, largest value of a reply {largest}");
            // What follows compares with the BF16 replies, so a mistake in all three formats shows only here.
            if off > live::LIMIT { wrong.push(format!("layer {layer}, bf16: {off:.5} from the reference")); }
            for (format, added_limit) in [(Fp8, live::FP8_REPLY_LIMIT), (Nvfp4, live::NVFP4_REPLY_LIMIT)] {
                let sum = host::sum(format, of(layer, format), hidden);
                let ideal = of(layer, Bf16).iter().map(|reply| host::encode(format, &host::decode(Bf16, reply, hidden), hidden)).collect::<Vec<_>>();
                let same = ideal.iter().flatten().zip(of(layer, format).iter().flatten()).filter(|(a, b)| a == b).count();
                let (added, least) = (error(&sum, &plain), error(&host::sum(format, &ideal, hidden), &plain));
                println!("{world} Sparks, layer {layer}, {format}: error {:.5}, added to bf16 {added:.5}, by the format alone {least:.5}, \
                    limit {added_limit}; {same} of {} bytes as the host encodes them", error(&sum, &want), ideal.iter().map(Vec::len).sum::<usize>());
                // The Spark compresses the BF16 sum it would have sent, so nothing but the format may be lost.
                if &ideal != of(layer, format) || !(added <= added_limit) { wrong.push(format!("layer {layer}, {format}: {added:.5} against {least:.5}")); }
                // What a reader can get wrong without an error.
                let shifted = of(layer, format).iter().map(|reply| reply.chunks_exact(format.row_bytes(hidden).unwrap()).flat_map(|row| {
                    let (values, scales) = row.split_at(if format == Fp8 { hidden } else { hidden / 2 });
                    [values, &scales[1..], &scales[..1]].concat()
                }).collect::<Vec<u8>>()).collect::<Vec<_>>();
                let turned = of(layer, format).iter().map(|reply| reply.chunks_exact(format.row_bytes(hidden).unwrap()).flat_map(|row| {
                    let (values, scales) = row.split_at(if format == Fp8 { hidden } else { hidden / 2 });
                    let values = if format == Fp8 { values.chunks_exact(2).flat_map(|pair| [pair[1], pair[0]]).collect::<Vec<_>>() }
                        else { values.iter().map(|pair| pair.rotate_left(4)).collect() };
                    [&values[..], scales].concat()
                }).collect::<Vec<u8>>()).collect::<Vec<_>>();
                let mistakes = [("the next block's scale", shifted), ("two neighbours swapped", turned),
                    ("one rank missing", of(layer, format)[1..].to_vec())];
                for (mistake, replies) in mistakes {
                    let error = error(&host::sum(format, &replies, hidden), &plain);
                    println!("{world} Sparks, layer {layer}, {format}, {mistake}: {error:.5}");
                    if error <= added_limit { wrong.push(format!("layer {layer}, {format}, {mistake}: only {error:.5}")); }
                }
            }
        }
        // Zero and tiny blocks through the same programs.
        let calls = [Bf16, Fp8, Nvfp4].map(|format| ((26, 16, true), format));
        let replies = glm54_spark_replies(&library, &native, world, dir.path(), &layers, &Rows::faint(), &calls)?;
        for (rank, plain) in replies[0].iter().enumerate() {
            let values = host::decode(Bf16, plain, hidden);
            for ((_, format), replies) in calls.iter().zip(&replies).skip(1) {
                let (block, edge) = if *format == Fp8 { (32, 448.0 * 2f32.powi(-126) / 2.0) } else { (16, 6.0 / 512.0) };
                let most = values.chunks_exact(block).map(|block| block.iter().fold(0f32, |most, v| most.max(v.abs()))).collect::<Vec<_>>();
                let (zero, tiny) = (most.iter().filter(|&&v| v == 0.0).count(), most.iter().filter(|&&v| v > 0.0 && v <= edge).count());
                let differ = host::encode(*format, &values, hidden).iter().zip(&replies[rank]).filter(|(a, b)| a != b).count();
                println!("{world} Sparks, rank {rank}, {format}: {zero} zero and {tiny} tiny blocks of {}, {differ} bytes differ from the host's", most.len());
                if differ > 0 || zero == 0 || tiny == 0 { wrong.push(format!("rank {rank}, {format}: zero or tiny blocks")); }
            }
        }
        ensure!(wrong.is_empty(), "{}", wrong.join("; "));
        Ok(())
    }

    #[test]
    fn normal_expert_worker_rejects_sidecar_listener_flags_without_asr_snapshot() {
        use crate::cli::test_cli::parse_subcommand;
        use crate::cli::NativeExpertDaemonArgs;

        // 1. Clap rejects --sidecar-listen / --sidecar-auth-file / --sidecar-plan-hash without --sidecar-asr-snapshot.
        let incomplete_cli = parse_subcommand::<NativeExpertDaemonArgs>(
            "expertd-native",
            [
                "cuteafd",
                "expertd-native",
                "--snapshot",
                "/model",
                "--native-lib",
                "/lib.so",
                "--rank",
                "0",
                "--device-budget-bytes",
                "128849018880",
                "--sidecar-listen",
                "10.0.0.1:9103",
                "--sidecar-auth-file",
                "/run/cuteafd/sidecar/auth.key",
                "--sidecar-plan-hash",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            ],
        );
        assert!(
            incomplete_cli.is_err(),
            "CLI must reject --sidecar-listen without --sidecar-asr-snapshot"
        );

        // 1b. Clap also rejects explicit --sidecar-asr-pool-tokens or --sidecar-asr-max-new-tokens
        //     without --sidecar-asr-snapshot!
        for extra_flag in [
            ["--sidecar-asr-pool-tokens", "4096"],
            ["--sidecar-asr-max-new-tokens", "1024"],
        ] {
            let err_cli = parse_subcommand::<NativeExpertDaemonArgs>(
                "expertd-native",
                [
                    "cuteafd",
                    "expertd-native",
                    "--snapshot",
                    "/model",
                    "--native-lib",
                    "/lib.so",
                    "--rank",
                    "0",
                    "--device-budget-bytes",
                    "128849018880",
                    extra_flag[0],
                    extra_flag[1],
                ],
            );
            assert!(
                err_cli.is_err(),
                "CLI must reject {} without --sidecar-asr-snapshot",
                extra_flag[0]
            );
        }

        // 2. Baseline normal expert worker WITHOUT any --sidecar-* flags parses cleanly
        //    (pool_tokens/max_new_tokens defaults do not trip validation), and direct
        //    struct validation (`build_spark_sidecar_config`) fails closed on any stray flag!
        let (_, mut args) = parse_subcommand::<NativeExpertDaemonArgs>(
            "expertd-native",
            [
                "cuteafd",
                "expertd-native",
                "--snapshot",
                "/model",
                "--native-lib",
                "/lib.so",
                "--rank",
                "0",
                "--device-budget-bytes",
                "128849018880",
            ],
        )
        .expect("baseline expert worker parses");
        assert!(args.sidecar_asr_pool_tokens.is_none());
        assert!(args.sidecar_asr_max_new_tokens.is_none());
        assert!(super::build_spark_sidecar_config(&args).unwrap().is_none());

        args.sidecar_asr_pool_tokens = Some(4_096);
        let err_pool = super::build_spark_sidecar_config(&args)
            .unwrap_err()
            .to_string();
        assert!(
            err_pool.contains("--sidecar-asr-snapshot"),
            "unexpected pool error: {err_pool}"
        );
        args.sidecar_asr_pool_tokens = None;

        args.sidecar_asr_max_new_tokens = Some(1_024);
        let err_max = super::build_spark_sidecar_config(&args)
            .unwrap_err()
            .to_string();
        assert!(
            err_max.contains("--sidecar-asr-snapshot"),
            "unexpected max_new error: {err_max}"
        );
        args.sidecar_asr_max_new_tokens = None;

        args.sidecar_listen = Some("10.0.0.1:9103".into());
        let err = super::build_spark_sidecar_config(&args)
            .unwrap_err()
            .to_string();
        assert!(err.contains("--sidecar-asr-snapshot"), "unexpected error: {err}");

        // 3. Complete ASR-only, TTS-only, and co-hosted ASR+TTS configs parse and apply defaults.
        args.sidecar_asr_snapshot = Some(PathBuf::from("/asr"));
        args.sidecar_auth_file = Some(PathBuf::from("/run/cuteafd/sidecar/auth.key"));
        args.sidecar_plan_hash = Some("a".repeat(64));
        let cfg = super::build_spark_sidecar_config(&args).unwrap().unwrap();
        assert!(!cfg.sidecar_only);
        assert_eq!(cfg.listen, "10.0.0.1:9103");
        let asr = cfg.asr.expect("asr spec present");
        assert_eq!(asr.pool_tokens, 8_192);
        assert_eq!(asr.max_new_tokens, 4_096);
        assert!(cfg.tts.is_none());

        // 4. TTS-only --sidecar-only CLI parses cleanly without --sidecar-asr-snapshot!
        let (_, tts_only_args) = parse_subcommand::<NativeExpertDaemonArgs>(
            "expertd-native",
            [
                "cuteafd",
                "expertd-native",
                "--native-lib",
                "/lib.so",
                "--rank",
                "0",
                "--world",
                "1",
                "--device-budget-bytes",
                "128849018880",
                "--sidecar-only",
                "--sidecar-listen",
                "10.0.0.1:9103",
                "--sidecar-auth-file",
                "/run/cuteafd/sidecar/auth.key",
                "--sidecar-plan-hash",
                &"b".repeat(64),
                "--sidecar-tts-snapshot",
                "/snapshots/85e237c12c027371202489a0ec509ded67b5e4b5",
            ],
        )
        .expect("TTS-only --sidecar-only parses cleanly");
        let tts_cfg = super::build_spark_sidecar_config(&tts_only_args)
            .unwrap()
            .unwrap();
        assert!(tts_cfg.sidecar_only);
        assert!(tts_cfg.asr.is_none());
        let tts = tts_cfg.tts.expect("tts spec present");
        assert_eq!(tts.model_id, "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice");
        assert_eq!(
            tts.revision.as_deref(),
            Some("85e237c12c027371202489a0ec509ded67b5e4b5")
        );
        assert_eq!(tts.default_voice, "vivian");

        // 5. Co-hosted ASR + TTS on one Spark worker parses cleanly!
        let (_, both_args) = parse_subcommand::<NativeExpertDaemonArgs>(
            "expertd-native",
            [
                "cuteafd",
                "expertd-native",
                "--native-lib",
                "/lib.so",
                "--rank",
                "0",
                "--world",
                "1",
                "--device-budget-bytes",
                "128849018880",
                "--sidecar-only",
                "--sidecar-listen",
                "10.0.0.1:9103",
                "--sidecar-auth-file",
                "/run/cuteafd/sidecar/auth.key",
                "--sidecar-plan-hash",
                &"c".repeat(64),
                "--sidecar-asr-snapshot",
                "/asr",
                "--sidecar-tts-snapshot",
                "/tts",
                "--sidecar-tts-default-voice",
                "serena",
            ],
        )
        .expect("co-hosted ASR + TTS parses cleanly");
        let both_cfg = super::build_spark_sidecar_config(&both_args).unwrap().unwrap();
        assert!(both_cfg.asr.is_some());
        assert_eq!(both_cfg.tts.as_ref().unwrap().default_voice, "serena");
    }
}
