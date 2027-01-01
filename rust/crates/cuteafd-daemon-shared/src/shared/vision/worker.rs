//! expertd tower startup: reserve the resident ledger before expert allocation.
use super::{
    normalization_lut,
    remote::{EncoderHandshake, EncoderServer},
    EncoderService, TowerSpec,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::vision::VisionLedger;
use cuteafd_loader_io::media::ProcessorConfig;
use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Clone, Debug)]
pub struct EncoderWorkerConfig {
    pub listen: String,
    pub plan_hash: [u8; 32],
    pub revision: String,
    pub max_tokens: usize,
}
pub fn parse_plan_hash(value: &str) -> Result<[u8; 32]> {
    ensure!(
        value.len() == 64 && value.is_ascii(),
        "encoder plan hash must be 64 hexadecimal digits"
    );
    let mut hash = [0; 32];
    for (i, byte) in hash.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[i * 2..i * 2 + 2], 16).context("encoder plan hash")?;
    }
    Ok(hash)
}
/// The image handshake a tower serves (and a coordinator expects): its merged-row
/// capacity in patches, output width, patch/merge geometry and marker rows.
pub fn image_handshake(
    spec: &TowerSpec,
    processor: &ProcessorConfig,
    encoder_id: cuteafd_loader_io::media::EncoderId,
    plan_hash: [u8; 32],
) -> EncoderHandshake {
    EncoderHandshake {
        encoder_id,
        max_patches: spec.native.max_tokens * processor.merge.pow(2),
        max_output_rows: if spec.row_markers()>0 {processor.max_image_tokens as u32} else {spec.native.max_tokens},
        max_canvas_pixels: u64::from(spec.native.max_tokens)
            * u64::from(processor.merge.pow(2))
            * u64::from(processor.patch.pow(2)),
        output_width: spec.native.output_width,
        patch_size: processor.patch,
        merge_size: processor.merge,
        row_markers: spec.row_markers(),
        plan_hash,
    }
}

pub fn architecture(library: &Path) -> Result<u32> {
    // SAFETY: this is the user-selected, architecture-matching native library.
    let library = unsafe { cuteafd_ffi::NativeLibrary::load(library) }?;
    let info = library.cuda_device_info(0)?;
    Ok((info.compute_capability_major * 10 + info.compute_capability_minor) as u32)
}
/// Returns a server only after the tower owner has reported ready. The caller
/// subtracts this exact ledger before any expert weight/workspace admission.
pub fn start(
    config: &EncoderWorkerConfig,
    snapshot: &Path,
    library: PathBuf,
    budget: u64,
) -> Result<(EncoderServer, u64)> {
    let view = CheckpointView::select(snapshot, CoreView::Original)?;
    let preload = TowerSpec::encoder_only_preload(&view.config()?);
    let spec = TowerSpec::from_view(&view, config.max_tokens)?;
    let ledger = super::required_ledger(&library, &spec)?;
    start_spec(config, snapshot, spec, ledger, library, budget, preload)
}

/// Family-owned module references live through the sampled admission and
/// owner startup. An encoder-only Spark has no later expert admission pass.
pub(super) trait LoadedModules {}
pub(super) type Preload = fn(&cuteafd_ffi::NativeLibrary) -> Result<Box<dyn LoadedModules + '_>>;

fn encoder_room(cap: u64, reserve: u64, before_modules: u64, free: u64, modules: Option<u64>) -> Result<u64> {
    use cuteafd_loader_placement::placement::planner as p;
    // GB10 shares RAM with the host. Like the planner, start from available
    // memory, excluding unrelated host use from the engine cap. The context
    // already exists at the first sample, so charge it only to the cap.
    let remaining = cap
        .checked_sub(cuteafd_core::serving_capacity::SM121_CUDA_CONTEXT_BYTES)
        .context("encoder-only Spark cap cannot fit the SM121 context")?;
    // The context and modules are already resident at the final sample.
    // Cap only this process's growth and independently honor whole-host
    // headroom. A host-wide delta can hide module growth behind unrelated frees.
    let charged = modules.context("encoder-only Spark requires NVML process memory samples for module admission")?;
    let ceiling = remaining.checked_sub(charged).context("encoder modules exceed Spark cap")?;
    let physical = free.min(before_modules);
    let budget = p::Budget {
        id: "encoder-only Spark".into(),
        locations: vec![p::Location {
            device: p::Device::Spark(0),
            domain: p::Domain::Device,
        }],
        physical_bytes: physical,
        logical_bytes: ceiling.min(physical),
        headroom: reserve,
        baseline: p::Baseline::Sampled {
            free: physical,
            phase: p::Phase::Load,
            source: "SM121 preweight with encoder modules".into(),
        },
    };
    Ok(budget.available()?)
}

// NativeVision::prepare checks total bytes against admission before allocation.
// Reconcile the actual ownership breakdown before publishing the server.
// Allocation and encode counters describe runtime activity, not reservations.
fn reconcile_vision(admitted: VisionLedger, actual: VisionLedger) -> Result<()> {
    ensure!(
        actual.weights == admitted.weights
            && actual.scratch == admitted.scratch
            && actual.blas_workspace == admitted.blas_workspace,
        "Spark vision ledger differs from admission: admitted {admitted:?}, actual {actual:?}"
    );
    Ok(())
}

fn start_spec(
    config: &EncoderWorkerConfig,
    snapshot: &Path,
    spec: TowerSpec,
    ledger: VisionLedger,
    library: PathBuf,
    budget: u64,
    preload: Option<Preload>,
) -> Result<(EncoderServer, u64)> {
    let admitted_bytes = ledger.total_bytes();
    let sm = architecture(&library)?;
    let id = spec.encoder_id(&config.revision, sm);
    ensure!(
        admitted_bytes <= budget,
        "vision tower admission needs {admitted_bytes} bytes, budget {budget}",
    );
    let processor = spec.processor_from_snapshot(snapshot)?;
    let handshake = image_handshake(&spec, &processor, id, config.plan_hash);
    let service = if let Some(preload) = preload {
        use cuteafd_core::memory_policy::MemoryPolicy;
        use cuteafd_loader_placement::placement::reserve;
        ensure!(sm == 121, "encoder-only Spark requires SM121, got SM{sm}");
        // SAFETY: same selected architecture-matching library as the owner.
        let native = unsafe { cuteafd_ffi::NativeLibrary::load(&library) }?;
        native.cuda_set_device(0)?;
        let nvml = cuteafd_ffi::nvml::Nvml::open().ok();
        let devices = nvml.as_ref().and_then(|n| n.devices().ok());
        let resident = || match devices.as_deref() {
            Some([device]) => device.compute_bytes(),
            _ => None,
        };
        let prior = resident();
        let before = native.cuda_allocatable_memory_info()?.0 as u64;
        let modules = preload(&native)?;
        let free = native.cuda_allocatable_memory_info()?.0 as u64;
        let module_bytes = prior.and_then(|start| resident()?.checked_sub(start));
        let cap = MemoryPolicy::current().spark_cap_bytes(budget).min(budget);
        let reserve = reserve::spark();
        tracing::info!(
            cap, reserve, before_modules = before, after_modules = free, ?module_bytes,
            "encoder-only Spark admission (bytes)"
        );
        let room = encoder_room(cap, reserve, before, free, module_bytes)?;
        require_allocatable(admitted_bytes, room)?;
        let service = EncoderService::start(spec, library, 0, admitted_bytes)?;
        // The owner now retains its own references to the programs.
        drop(modules);
        reconcile_vision(ledger, service.ledger)?;
        service
    } else {
        EncoderService::start(spec, library, 0, admitted_bytes)?
    };
    let server = EncoderServer::start_vision(
        config.listen.parse().context("encoder listen address")?,
        handshake,
        std::sync::Arc::new(service),
        normalization_lut(&processor),
        Duration::from_secs(60),
        processor.family == cuteafd_loader_io::media::ImageFamily::LingStill,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    tracing::info!(address = %server.address, sm, admitted_bytes, "vision encoder ready");
    Ok((server, admitted_bytes))
}

#[derive(Clone, Debug)]
pub struct AudioWorkerConfig {
    pub listen: String,
    pub plan_hash: [u8; 32],
    pub revision: String,
}

pub type V41VisionWorkerStarter =
    fn(&EncoderWorkerConfig, &Path, PathBuf, u64) -> Result<(EncoderServer, u64)>;

static V41_VISION_STARTER: std::sync::OnceLock<V41VisionWorkerStarter> = std::sync::OnceLock::new();

/// Register the DeepSeek V4.1 vision worker starter from the daemon binary crate.
pub fn register_v41_vision_worker(starter: V41VisionWorkerStarter) {
    let _ = V41_VISION_STARTER.set(starter);
}

#[derive(Clone, Copy)]
pub enum WorkerRole {
    EncoderOnly,
    CoHosted,
}

impl WorkerRole {
    fn preload(self, config: &serde_json::Value) -> Option<Preload> {
        match self {
            Self::EncoderOnly => TowerSpec::encoder_only_preload(config),
            Self::CoHosted => None,
        }
    }
}

/// Admit both towers before either owner allocates; ports remain independent.
pub fn start_encoders(
    role: WorkerRole,
    vision: Option<&EncoderWorkerConfig>,
    audio: Option<&AudioWorkerConfig>,
    view: &CheckpointView,
    library: PathBuf,
    budget: u64,
) -> Result<(Option<EncoderServer>, Option<EncoderServer>, u64)> {
    if vision.is_none() && audio.is_none() {
        return Ok((None, None, 0));
    }
    let snapshot = view.snapshot();
    let config = view.config()?;
    let preload = role.preload(&config);
    if preload.is_some() {
        ensure!(audio.is_none() && vision.is_some(), "vision-only Spark requires a single vision tower");
    }
    if config["model_type"].as_str() == Some("deepseek_v41") {
        ensure!(audio.is_none(), "V4.1 audio encoder is unsupported");
        return match vision {
            Some(config) => {
                let starter = V41_VISION_STARTER
                    .get()
                    .context("V4.1 vision encoder starter not registered")?;
                starter(config, snapshot, library, budget)
                    .map(|(server, bytes)| (Some(server), None, bytes))
            }
            None => Ok((None, None, 0)),
        };
    }
    if let (Some(vision), Some(audio)) = (vision, audio) {
        ensure!(
            vision.listen != audio.listen,
            "image/audio encoder listen addresses must differ"
        );
    }
    // Build each tower spec once and reuse it across preflight and owner startup
    // so large FITQ 2.0 / safetensors catalogs are never parsed twice on the worker heap.
    let vision_plan = vision
        .map(|config| -> Result<_> {
            let spec = TowerSpec::from_view(view, config.max_tokens)?;
            let ledger = super::required_ledger(&library, &spec)?;
            Ok((config, spec, ledger))
        })
        .transpose()?;
    let vision_bytes = vision_plan.as_ref().map_or(0, |(_, _, ledger)| ledger.total_bytes());
    let audio_plan = audio
        .map(|config| -> Result<_> {
            let spec = super::audio::BundledAudioSpec::from_snapshot(
                snapshot,
                cuteafd_loader_io::media::audio::MAX_CLIP_SAMPLES,
            )?;
            let admitted = spec.required_bytes(&library)?;
            let reserved = bundled_audio_reservation(spec.geometry(), admitted, budget)?;
            Ok((config, spec, admitted, reserved))
        })
        .transpose()?;
    let audio_bytes = audio_plan.as_ref().map_or(0, |(_, _, _, reserved)| *reserved);
    let reserved = vision_bytes
        .checked_add(audio_bytes)
        .context("media reservation overflow")?;
    ensure!(
        reserved <= budget,
        "media towers need {reserved} bytes including guard, budget {budget}"
    );
    if audio_plan.is_some() {
        // SAFETY: this is the selected architecture-matching native library.
        let native = unsafe { cuteafd_ffi::NativeLibrary::load(&library) }?;
        native.cuda_set_device(0)?;
        let (free, _) = native.cuda_memory_info()?;
        require_allocatable(reserved, free as u64)?;
    }
    match (vision_plan, audio_plan) {
        (Some((image_config, image_spec, _)), Some((audio_config, audio_spec, admitted_audio, _))) => {
            let sm = architecture(&library)?;
            ensure!(sm == 121, "Spark audio worker requires SM121, got SM{sm}");
            let processor = image_spec.processor_from_snapshot(snapshot)?;
            let image_handshake = image_handshake(
                &image_spec,
                &processor,
                image_spec.encoder_id(&image_config.revision, sm),
                image_config.plan_hash,
            );
            let backend = audio_spec.backend(&library)?;
            let audio_handshake =
                audio_spec.handshake(&audio_config.revision, sm, &backend, audio_config.plan_hash);
            let service = std::sync::Arc::new(EncoderService::start_with_audio(
                image_spec,
                library,
                0,
                vision_bytes,
                Some(audio_spec.owner(admitted_audio)),
            )?);
            let image = EncoderServer::start_shared(
                image_config
                    .listen
                    .parse()
                    .context("encoder listen address")?,
                image_handshake,
                service.clone(),
                normalization_lut(&processor),
                Duration::from_secs(60),
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;
            let audio = EncoderServer::start_audio_shared(
                audio_config
                    .listen
                    .parse()
                    .context("audio encoder listen address")?,
                audio_handshake,
                service,
                Duration::from_secs(60),
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;
            tracing::info!(address = %audio.address, sm, admitted_bytes = admitted_audio,
                reserved_bytes = reserved, backend = %backend, "audio encoder ready");
            Ok((Some(image), Some(audio), reserved))
        }
        (vision_plan, audio_plan) => {
            let image = vision_plan
                .map(|(config, spec, ledger)| {
                    start_spec(config, snapshot, spec, ledger, library.clone(), budget, preload)
                        .map(|(server, _)| server)
                })
                .transpose()?;
            let audio = audio_plan
                .map(|(config, spec, admitted, reserved_audio)| {
                    start_audio_spec(config, spec, admitted, reserved_audio, library.clone())
                        .map(|(server, _)| server)
                })
                .transpose()?;
            Ok((image, audio, reserved))
        }
    }
}

pub fn check_cuda_room(library: &Path, device: i32, required: u64) -> Result<()> {
    // SAFETY: selected architecture-matching native library, queried before tower allocation.
    let native = unsafe { cuteafd_ffi::NativeLibrary::load(library) }?;
    native.cuda_set_device(device)?;
    let (free, _) = native.cuda_memory_info()?;
    require_allocatable(required, free as u64)
}

/// Cancellation may follow a failed receiver drain; media owns its allocations independently.
pub fn drain_external_weights(library: &Path, device: i32) -> Result<()> {
    // SAFETY: the same architecture-matching library already owns these media arenas.
    let native = unsafe { cuteafd_ffi::NativeLibrary::load(library) }?;
    native.cuda_set_device(device)?;
    native.cuda_device_synchronize()
}

pub fn require_allocatable(required: u64, free: u64) -> Result<()> {
    ensure!(
        required <= free,
        "media tower allocation needs {required} bytes but only {free} allocatable bytes remain; \
        GB10 uses MemAvailable including reclaimable file cache, discrete RTX uses cudaMemGetInfo; \
        free memory or choose another encoder owner"
    );
    Ok(())
}

const AUDIO_GUARD_BYTES: u64 = 1 << 30;

fn audio_reservation(admitted: u64, budget: u64) -> Result<u64> {
    let reserved = admitted
        .checked_add(AUDIO_GUARD_BYTES)
        .context("audio reservation overflow")?;
    ensure!(
        reserved <= budget,
        "audio tower needs {admitted} bytes plus 1 GiB guard, budget {budget}"
    );
    Ok(reserved)
}

fn bundled_audio_reservation(
    geometry: cuteafd_core::media::AudioTokenGeometry,
    admitted: u64,
    budget: u64,
) -> Result<u64> {
    match geometry {
        cuteafd_core::media::AudioTokenGeometry::MimoRvq => audio_reservation(admitted, budget),
        cuteafd_core::media::AudioTokenGeometry::PcmPatches { .. } => {
            ensure!(
                admitted <= budget,
                "PCM audio ledger needs {admitted} bytes, budget {budget}"
            );
            Ok(admitted)
        }
    }
}

/// Returns the native ledger plus any geometry-specific guard before experts load.
pub fn start_audio(
    config: &AudioWorkerConfig,
    snapshot: &Path,
    library: PathBuf,
    budget: u64,
) -> Result<(EncoderServer, u64)> {
    let spec = super::audio::BundledAudioSpec::from_snapshot(
        snapshot,
        cuteafd_loader_io::media::audio::MAX_CLIP_SAMPLES,
    )?;
    let admitted = spec.required_bytes(&library)?;
    let reserved = bundled_audio_reservation(spec.geometry(), admitted, budget)?;
    start_audio_spec(config, spec, admitted, reserved, library)
}

fn start_audio_spec(
    config: &AudioWorkerConfig,
    spec: super::audio::BundledAudioSpec,
    admitted: u64,
    reserved: u64,
    library: PathBuf,
) -> Result<(EncoderServer, u64)> {
    let sm = architecture(&library)?;
    ensure!(sm == 121, "Spark audio worker requires SM121, got SM{sm}");
    let backend = spec.backend(&library)?;
    let handshake = spec.handshake(&config.revision, sm, &backend, config.plan_hash);
    let service = EncoderService::start_audio(library, 0, spec.owner(admitted))?;
    let server = EncoderServer::start_audio(
        config
            .listen
            .parse()
            .context("audio encoder listen address")?,
        handshake,
        service,
        Duration::from_secs(60),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    tracing::info!(address = %server.address, sm, admitted_bytes = admitted, reserved_bytes = reserved,
        backend = %backend, "audio encoder ready");
    Ok((server, reserved))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_standalone_glimmer_workers_sample_encoder_modules() {
        let config = serde_json::json!({"model_type": "muse_glimmer"});
        assert!(WorkerRole::EncoderOnly.preload(&config).is_some());
        assert!(WorkerRole::CoHosted.preload(&config).is_none());
    }

    #[test]
    fn gb10_encoder_separates_process_modules_from_host_pressure() -> Result<()> {
        use cuteafd_core::serving_capacity::SM121_CUDA_CONTEXT_BYTES as CONTEXT;
        let cap = 12 << 30;
        let reserve = 7 << 20;
        let modules = 2 << 20;
        let before = 80 << 30;
        for free in [before - 11_997_184, before + modules] {
            assert_eq!(encoder_room(cap, reserve, before, free, Some(modules))?,
                cap - CONTEXT - modules - reserve);
        }
        let tight = 6 << 30;
        assert_eq!(encoder_room(cap, reserve, before, tight, Some(modules))?, tight - reserve);
        assert!(encoder_room(cap, reserve, before, reserve - 1, Some(modules)).is_err());
        Ok(())
    }

    #[test]
    fn capped_gb10_encoder_charges_only_context_modules_and_reserve() -> Result<()> {
        use cuteafd_core::serving_capacity::SM121_CUDA_CONTEXT_BYTES as CONTEXT;
        let cap = 12 << 30;
        let reserve = 7 << 20;
        let modules = 2 << 20;
        let expected = cap - CONTEXT - modules - reserve;
        for before in [80 << 30, 100 << 30] {
            let room = encoder_room(cap, reserve, before, before - modules, Some(modules))?;
            assert_eq!(room, expected);
            require_allocatable(expected, room)?;
            assert!(require_allocatable(expected + 1, room).is_err());
        }
        assert!(encoder_room(CONTEXT - 1, 0, cap, cap, Some(modules)).is_err());
        assert!(encoder_room(CONTEXT + modules + reserve - 1, reserve, cap, cap - modules, Some(modules)).is_err());
        Ok(())
    }

    #[test]
    fn gb10_encoder_respects_live_headroom_and_never_credits_host_releases() -> Result<()> {
        let cap = 12 << 30;
        let reserve = 7 << 20;
        let modules = 2 << 20;
        let before = 8 << 30;
        let free = 6 << 30;
        assert_eq!(encoder_room(cap, reserve, before, free, Some(modules))?, free - reserve);
        assert!(encoder_room(cap, reserve, before, reserve - 1, Some(modules)).is_err());
        assert_eq!(
            encoder_room(cap, reserve, cap, cap + 1, Some(modules))?,
            cap - cuteafd_core::serving_capacity::SM121_CUDA_CONTEXT_BYTES - modules - reserve
        );
        Ok(())
    }

    #[test]
    fn gb10_encoder_requires_process_samples_even_when_host_memory_grows() {
        let before = 80 << 30;
        for free in [before - (2 << 20), before, before + (2 << 20)] {
            let err = encoder_room(12 << 30, 0, before, free, None).unwrap_err();
            assert!(err.to_string().contains("NVML process memory"));
        }
    }

    #[test]
    fn vision_reconciliation_rejects_misassigned_bytes_at_equal_total() -> Result<()> {
        let admitted = VisionLedger { weights: 64, scratch: 32, blas_workspace: 8, ..Default::default() };
        reconcile_vision(admitted, VisionLedger { device_allocations: 2, ..admitted })?;
        for actual in [
            VisionLedger { weights: 56, scratch: 40, ..admitted },
            VisionLedger { scratch: 24, blas_workspace: 16, ..admitted },
        ] {
            assert_eq!(actual.total_bytes(), admitted.total_bytes());
            assert!(reconcile_vision(admitted, actual).is_err());
        }
        Ok(())
    }

    #[test]
    fn audio_reservation_keeps_guard_outside_expert_budget() {
        assert_eq!(
            audio_reservation(7, AUDIO_GUARD_BYTES + 7).unwrap(),
            AUDIO_GUARD_BYTES + 7
        );
        assert!(audio_reservation(7, AUDIO_GUARD_BYTES + 6).is_err());
        assert!(audio_reservation(u64::MAX, u64::MAX).is_err());
    }
    #[test]
    fn pcm_reservation_is_exact_and_refuses_short_budget() {
        let geometry = cuteafd_core::media::AudioTokenGeometry::PcmPatches {
            samples_per_token: 1920,
        };
        assert_eq!(bundled_audio_reservation(geometry, 7, 7).unwrap(), 7);
        assert!(bundled_audio_reservation(geometry, 7, 6).is_err());
        assert_eq!(
            bundled_audio_reservation(
                cuteafd_core::media::AudioTokenGeometry::MimoRvq,
                7,
                AUDIO_GUARD_BYTES + 7
            )
            .unwrap(),
            AUDIO_GUARD_BYTES + 7
        );
    }
    #[test]
    fn tower_preflight_requires_allocatable_memory() {
        assert!(require_allocatable(3 << 30, 3 << 30).is_ok());
        assert!(require_allocatable(0, 0).is_ok());
        let error = require_allocatable(3 << 30, 2 << 30)
            .unwrap_err()
            .to_string();
        for text in [
            "cudaMemGetInfo",
            "allocatable",
            "MemAvailable",
            "file cache",
            "another encoder owner",
        ] {
            assert!(error.contains(text), "{error}");
        }
    }

    /// A Mistral Large 4 Spark replica and its coordinator agree on the span handshake:
    /// both build it from the checkpoint (`--encoder-max-tokens` = the plan's span cap).
    #[test]
    fn mistral_replica_and_coordinator_agree_on_the_span_handshake() {
        let dir = tempfile::tempdir().unwrap();
        cuteafd_loader_placement::plan::testing::write_mistral_large4_snapshot(dir.path(), Some(&[1]), true);
        let processor =
            ProcessorConfig::from_snapshot(dir.path(), cuteafd_loader_io::media::ImageFamily::Mistral)
                .unwrap();
        let worker = TowerSpec::from_snapshot(dir.path(), processor.max_image_tokens).unwrap();
        let coordinator = TowerSpec::mistral_large4(
            dir.path(),
            super::super::mistral::merged_capacity(processor.max_image_tokens),
        )
        .unwrap();
        let id = coordinator.encoder_id("rev", 121);
        assert_eq!(worker.encoder_id("rev", 121), id);
        let replica = image_handshake(&worker, &processor, id, [5; 32]);
        let expected = image_handshake(&coordinator, &processor, id, [5; 32]);
        assert_eq!(replica, expected);
        assert_eq!(
            (
                replica.row_markers,
                replica.max_patches,
                replica.output_width
            ),
            (1, 55 * 55 * 4, 6144)
        );
    }

    /// Hardware (matching CUDA container): a Mistral Large 4 replica serves its Pixtral span over
    /// the shared remote channel byte for byte as the same tower encodes it in-process, marker
    /// rows included. `VISION_SNAPSHOT` (official checkpoint) and `VISION_LIBRARY` (vision AOT).
    #[test]
    #[ignore = "requires matching CUDA container, VISION_SNAPSHOT and VISION_LIBRARY"]
    fn mistral_remote_span_matches_the_local_tower() {
        use cuteafd_engine::media::{EncodeJob, EncoderClient};
        let snapshot = std::path::PathBuf::from(std::env::var("VISION_SNAPSHOT").unwrap());
        let library = std::path::PathBuf::from(std::env::var("VISION_LIBRARY").unwrap());
        let processor =
            ProcessorConfig::from_snapshot(&snapshot, cuteafd_loader_io::media::ImageFamily::Mistral)
                .unwrap();
        let config = EncoderWorkerConfig {
            listen: "127.0.0.1:0".into(),
            plan_hash: [9; 32],
            revision: "rev".into(),
            max_tokens: processor.max_image_tokens,
        };
        let (server, _) = start(&config, &snapshot, library.clone(), 64 << 30).unwrap();
        let coordinator = TowerSpec::mistral_large4(
            &snapshot,
            super::super::mistral::merged_capacity(processor.max_image_tokens),
        )
        .unwrap();
        let expected = image_handshake(
            &coordinator,
            &processor,
            coordinator.encoder_id("rev", architecture(&library).unwrap()),
            [9; 32],
        );
        let mut client = super::super::remote::RemoteEncoder::connect(
            vec![server.address],
            expected,
            Duration::from_secs(60),
        )
        .unwrap();
        let (gh, gw) = (16usize, 24usize);
        let rgb: Vec<u8> = (0..gh * 14 * gw * 14 * 3)
            .map(|i| (i * 7 % 251) as u8)
            .collect();
        let rows = cuteafd_ffi::vision::output_rows([gh, gw], true);
        let job = EncodeJob::image(
            cuteafd_core::ImageKey([4; 32]),
            [1, gh as u32, gw as u32],
            rgb.clone().into(),
            rows,
            6144,
        );
        let ticket = client.submit(job).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(120);
        let remote = loop {
            if let Some(result) = client.poll(ticket) {
                break result.unwrap().features;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "remote encode timed out"
            );
            std::thread::sleep(Duration::from_millis(5));
        };
        drop((client, server));
        let mut local = super::super::VitRuntime::load(coordinator, &library, 0, 64 << 30).unwrap();
        let mut output = vec![0u16; rows * 6144];
        local
            .encode_into(&rgb, [gh, gw], &normalization_lut(&processor), &mut output)
            .unwrap();
        let local: Vec<u8> = output.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            &remote[..],
            &local[..],
            "remote and in-process Pixtral spans differ"
        );
    }

    #[test]
    fn hash_parser_fails_closed() {
        assert_eq!(parse_plan_hash(&"ab".repeat(32)).unwrap(), [0xab; 32]);
        for bad in ["f".repeat(63), "z".repeat(64), "é".repeat(32)] {
            assert!(parse_plan_hash(&bad).is_err());
        }
    }
}
