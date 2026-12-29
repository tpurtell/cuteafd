//! Qwen's image request state and local/remote encoder readiness.
use anyhow::{Context, Result};
use cuteafd_api::openai::{media::MediaPreparer, NativeRequest};
use cuteafd_engine::media::{EncodeJob, MediaKeys, RequestMedia};
use cuteafd_loader_io::{media::ImageFamily, media::ProcessorConfig, media::SpanExpander};
use cuteafd_loader_plan::plan::MediaMode;
use std::sync::Arc;
use crate::shared::qwen::scheduler::Prompt;

use crate::shared::qwen::Encoder;

use crate::shared::placement::preweight::{MediaOwner, PostMedia, PreweightRankWitness, SparkPreweight};
use cuteafd_loader_placement::placement::planner::Budget;
use cuteafd_loader_plan::plan::encoder::EncoderPlacement;

/// Reconcile each worker against the same tower owners as the placement solve.
/// Keep both the pre-media budget and the measured intervals for qualification.
pub(super) fn spark_budgets(
    preweight: &SparkPreweight, ranks: usize, serving_encoder: Option<&EncoderPlacement>, cap: Option<u64>,
) -> Result<(Vec<Budget>, Vec<PreweightRankWitness>)> {
    use cuteafd_loader_qwen4::placement::families::qwen4::encoder;

    let mut owners = Vec::new();
    if let Some(placement) = serving_encoder {
        for rank in placement.spark_ranks() {
            let planned = encoder::spark_planned_vision(placement, rank)?;
            let reconcile = move |sample: PostMedia| {
                Ok(encoder::reconcile_spark_post_media_preweight_free(
                    placement, rank, sample.physical_bytes, sample.pre_media_free,
                    sample.post_media_free, sample.media_reserved_bytes,
                )?.reconciled_pre_media_free)
            };
            owners.push((planned, reconcile));
        }
    }
    let media = owners.iter().map(|(planned, reconcile)| MediaOwner {
        rank: planned.rank,
        planned_vision_bytes: Some(planned.total_resident_bytes()),
        planned_native_ledger_bytes: Some(planned.native_ledger_bytes()),
        planned_blas_bytes: Some(planned.blas_bytes),
        planned_vision_driver_page_tables_bytes: Some(planned.driver_page_tables_bytes),
        reconcile,
    }).collect::<Vec<_>>();
    preweight.budgets_with_witness(ranks, &media, cap, cuteafd_loader_placement::placement::reserve::spark())
}

pub(super) fn expert_budget(budget: &Budget, witness: &PreweightRankWitness) -> Result<u64> {
    Ok(budget.available()?.saturating_sub(witness.planned_vision_bytes.unwrap_or(0)))
}

fn vision_config(mode: MediaMode, snapshot: &std::path::Path) -> Result<Option<serde_json::Value>> {
    if mode == MediaMode::Off { return Ok(None); }
    let config: serde_json::Value = cuteafd_loader_io::read_json_file(&snapshot.join("config.json"))?;
    Ok(config.get("vision_config").is_some().then_some(config))
}

pub(super) fn local_vision_gpu(mode: MediaMode, device: i32, split_device: Option<i32>) -> Result<i32> {
    // Explicit CLI indices name CUDA devices; defaults use logical rank policy.
    if let MediaMode::Rtx(Some(gpu)) = mode {
        return Ok(i32::try_from(gpu)?);
    }
    let rank = cuteafd_loader_plan::plan::encoder::rtx_encoder_gpu(mode, false, 1 + usize::from(split_device.is_some()));
    Ok(if rank == 0 { device } else { split_device.context("Qwen vision peer GPU")? })
}

fn cuda_arch_sm(arch: &str) -> Result<u32> {
    arch.strip_prefix("sm_")
        .and_then(|digits| digits.parse::<u32>().ok())
        .with_context(|| format!("invalid CUDA architecture label {arch:?}"))
}

pub(super) struct RemoteVision {
    addresses: Vec<std::net::SocketAddr>,
    plan_hash: [u8; 32],
    revision: String,
    physical_ranks: Option<Vec<usize>>,
}
impl RemoteVision {
    pub fn from_args(args: &super::serve::ServeArgs) -> Result<Option<Self>> {
        let Some(peers) = &args.vision_peers else {
            anyhow::ensure!(
                args.encoder_plan_hash.is_none()
                    && args.encoder_revision.is_none()
                    && args.vision_peer_ranks.is_none(),
                "encoder plan hash/revision/ranks require --vision-peers"
            );
            return Ok(None);
        };
        anyhow::ensure!(matches!(args.vision, MediaMode::Auto | MediaMode::Spark(_)),
            "--vision-peers requires Spark/auto vision placement");
        let addresses = peers.split(',').map(|peer| peer.trim().parse()
            .context("vision peer must be an IP:port")).collect::<Result<Vec<_>>>()?;
        anyhow::ensure!((1..=8).contains(&addresses.len()), "vision needs 1..8 replicas");
        let plan_hash = crate::shared::vision::worker::parse_plan_hash(args.encoder_plan_hash.as_deref()
            .context("--vision-peers requires --encoder-plan-hash")?)?;
        let revision = args.encoder_revision.clone().context("--vision-peers requires --encoder-revision")?;
        anyhow::ensure!(!revision.is_empty(), "encoder revision must not be empty");
        let physical_ranks = if let Some(ranks) = args.vision_peer_ranks.as_deref() {
            let parsed = ranks.split(',').map(|rank| rank.trim().parse::<usize>()
                .context("vision peer rank must be a physical Spark index")).collect::<Result<Vec<_>>>()?;
            anyhow::ensure!(parsed.len() == addresses.len(), "vision peer rank/endpoint counts differ");
            let unique = parsed.iter().copied().collect::<std::collections::BTreeSet<_>>();
            anyhow::ensure!(unique.len() == parsed.len() && parsed.iter().all(|&rank| rank < 8),
                "vision peer ranks must be distinct physical indices in 0..8");
            if let MediaMode::Spark(Some(primary)) = args.vision {
                anyhow::ensure!(parsed[0] == primary, "vision primary differs from the first physical peer rank");
            }
            Some(parsed)
        } else {
            None
        };
        Ok(Some(Self { addresses, plan_hash, revision, physical_ranks }))
    }

    pub(super) fn placement(&self, mode: MediaMode) -> Result<(cuteafd_loader_plan::plan::encoder::EncoderKind, Vec<usize>)> {
        use cuteafd_loader_plan::plan::encoder::EncoderKind;
        if let Some(ranks) = &self.physical_ranks {
            return Ok((EncoderKind::Spark { rank: ranks[0] }, ranks[1..].to_vec()));
        }
        let MediaMode::Spark(Some(rank)) = mode else {
            anyhow::bail!("remote Qwen vision requires planner-resolved physical Spark ranks (--vision-peer-ranks or explicit --vision spark:RANK)");
        };
        anyhow::ensure!(rank < 8 && self.addresses.len() == 1,
            "remote Qwen vision replicas require --vision-peer-ranks");
        Ok((EncoderKind::Spark { rank }, vec![]))
    }
}

fn cache_capacity_warning(cache_bytes: usize, max_tokens: usize, width: usize) -> Result<Option<String>> {
    let required = max_tokens.checked_mul(width).and_then(|n| n.checked_mul(2))
        .context("Qwen maximum image feature byte extent overflow")?;
    Ok((cache_bytes > 0 && cache_bytes < required).then(|| format!(
        "MEDIA_CACHE_BYTES {cache_bytes} is smaller than largest admissible image {required} bytes")))
}

fn warn_cache_capacity(cache_bytes: usize, max_tokens: usize, width: usize) -> Result<()> {
    if let Some(message) = cache_capacity_warning(cache_bytes, max_tokens, width)? {
        tracing::warn!(%message, "Qwen media cache cannot admit every allowed image");
    }
    Ok(())
}

pub(super) fn validated_tower_spec(
    snapshot: &std::path::Path,
    arch: cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture,
    mode: MediaMode,
) -> Result<Option<(crate::shared::vision::TowerSpec, usize)>> {
    use cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture;
    let Some(config) = vision_config(mode, snapshot)? else {
        return Ok(None);
    };
    let max_tokens = cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS;
    // Header-only on the coordinator: remote tower payload stays on its Spark.
    let spec = crate::shared::vision::TowerSpec::qwen_from_config(snapshot, &config, max_tokens)?;
    let width = config["text_config"]["hidden_size"]
        .as_u64()
        .context("Qwen hidden_size")? as usize;
    let expected_width = match arch {
        Qwen4Architecture::Moe => {
            cuteafd_loader_qwen4::placement::families::qwen4::encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH
        }
        Qwen4Architecture::FlashNext => {
            cuteafd_loader_qwen4::placement::families::qwen4::encoder::QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH
        }
    };
    anyhow::ensure!(
        width == expected_width && spec.native.output_width as usize == width,
        "Qwen vision tower output width {} differs from {:?} hidden width {width} (expected {expected_width})",
        spec.native.output_width,
        arch,
    );
    Ok(Some((spec, width)))
}

/// Reconcile the header-derived packed arena and native workspace with
/// the planner before accepting a local or remote encoder placement.
fn tower_bytes(spec: &cuteafd_ffi::vision::VisionSpec, ledger: cuteafd_ffi::vision::VisionLedger) -> Result<(u64, u64)> {
    use cuteafd_loader_qwen4::placement::families::qwen4::encoder;
    let width = spec.output_width as usize;
    let weights = encoder::qwen_vision_weight_bytes(width);
    let scratch = encoder::qwen_vision_scratch_bytes(u64::from(spec.max_tokens), width);
    let actual = ledger.scratch.checked_add(ledger.blas_workspace).context("Qwen vision ledger scratch overflow")?;
    anyhow::ensure!(spec.weight_bytes == weights && ledger.weights == weights && actual == scratch,
        "Qwen vision header {} weights and native ledger ({} weights / {actual} scratch) differ from planner ({weights} / {scratch})",
        spec.weight_bytes, ledger.weights);
    Ok((ledger.weights, actual))
}

pub(super) struct ReadyVision {
    pub push: crate::shared::vision::push::Contribution,
    pub encoder: Encoder,
    pub preparer: Arc<MediaPreparer>,
    pub cache_bytes: usize,
}
impl ReadyVision {
    /// Phase 1 (header-only, zero GPU allocation): resolve the fixed physical encoder
    /// home and exact native ledger bytes before pre-weight CUDA sampling and admission.
    pub fn plan(
        args: &super::EngineArgs,
        arch: cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture,
        mode: MediaMode,
        remote: Option<&RemoteVision>,
    ) -> Result<Option<cuteafd_loader_plan::plan::encoder::EncoderPlacement>> {
        use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
        let Some((spec, _width)) = validated_tower_spec(&args.snapshot, arch, mode)? else {
            return Ok(None);
        };
        let ledger = cuteafd_ffi::vision::NativeVision::required(&args.native_lib, &spec.native)?;
        let (kind, replicas) = if let Some(remote) = remote {
            remote.placement(mode)?
        } else {
            anyhow::ensure!(!matches!(mode, MediaMode::Spark(_)),
                "Spark vision placement requires --vision-peers, --encoder-plan-hash and --encoder-revision");
            if mode == MediaMode::Auto {
                anyhow::ensure!(args.peers.is_none() || args.local_experts,
                    "auto vision with Spark experts requires planner-resolved --vision-peers");
            }
            let device = local_vision_gpu(mode, args.device, args.split_device)?;
            let rank = std::iter::once(args.device).chain(args.split_device).position(|gpu| gpu == device)
                .context("Qwen vision device is outside the target topology")?;
            (EncoderKind::Rtx { gpu: rank }, vec![])
        };
        let (weights, scratch) = tower_bytes(&spec.native, ledger)?;
        Ok(Some(EncoderPlacement {
            kind,
            weights,
            scratch,
            replicas,
            reason: "launcher-resolved bundled encoder".into(),
            shortfall: 0,
        }))
    }

    /// Phase 2 (post-admission): allocate the exact admitted local RTX tower or bind the
    /// remote Spark encoder handshake. Never chooses a fallback device or re-solves.
    pub fn load(
        args: &super::EngineArgs,
        library: &cuteafd_ffi::NativeLibrary,
        arch: cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture,
        mode: MediaMode,
        cache_bytes: usize,
        remote: Option<RemoteVision>,
    ) -> Result<Option<Self>> {
        use cuteafd_loader_plan::plan::encoder::EncoderKind;
        let Some((spec, width)) = validated_tower_spec(&args.snapshot, arch, mode)? else {
            return Ok(None);
        };
        let admitted = args.serving_encoder.as_ref()
            .context("Qwen vision lacks admitted physical owners from ReadyVision::plan")?;
        let processor = ProcessorConfig::from_snapshot(&args.snapshot, ImageFamily::Qwen)?;
        let max_tokens = cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS;
        if let Some(remote) = remote {
            anyhow::ensure!(matches!(mode, MediaMode::Auto | MediaMode::Spark(_)),
                "--vision-peers requires Spark/auto vision placement");
            anyhow::ensure!(matches!(admitted.kind, EncoderKind::Spark { .. }),
                "remote Qwen vision differs from admitted home {:?}", admitted.kind);
            let remote_sm = cuda_arch_sm(cuteafd_core::NodeRole::Expert.expected_cuda_arch())?;
            let id = spec.encoder_id(&remote.revision, remote_sm);
            let preparer = Arc::new(MediaPreparer::for_loaded_encoder(processor.clone(), id, 4)?);
            anyhow::ensure!(preparer.config().max_image_tokens <= max_tokens,
                "Qwen tower capacity is {max_tokens} tokens per image");
            warn_cache_capacity(cache_bytes, preparer.config().max_image_tokens, width)?;
            let expected = crate::shared::vision::worker::image_handshake(&spec, &processor, id, remote.plan_hash);
            anyhow::ensure!(expected.output_width as usize == width, "Qwen tower/LM output width mismatch");
            let encoder = crate::shared::vision::remote::RemoteEncoder::connect(remote.addresses, expected,
                std::time::Duration::from_secs(60))?;
            tracing::info!(cache_bytes, remote_sm, ranks = ?admitted.spark_ranks(), "Qwen remote vision encoder ready");
            return Ok(Some(Self { push: Default::default(), encoder: Encoder::Remote(encoder), preparer, cache_bytes }));
        }
        let EncoderKind::Rtx { gpu: admitted_rank } = admitted.kind else {
            anyhow::bail!("local Qwen vision load disagrees with admitted home {:?}", admitted.kind);
        };
        let gpu = match admitted_rank {
            0 => args.device,
            1 => args.split_device.context("admitted Qwen vision rank 1 lacks --split-device")?,
            other => anyhow::bail!("admitted Qwen vision rank {other} outside coordinator topology"),
        };
        let info = library.cuda_device_info(gpu)?;
        let sm = u32::try_from(info.compute_capability_major * 10 + info.compute_capability_minor)?;
        let revision = args.snapshot.file_name().and_then(|v| v.to_str()).context("snapshot revision")?;
        let preparer = Arc::new(MediaPreparer::for_loaded_encoder(processor.clone(), spec.encoder_id(revision, sm), 4)?);
        anyhow::ensure!(preparer.config().max_image_tokens <= max_tokens,
            "Qwen tower capacity is {max_tokens} tokens per image");
        warn_cache_capacity(cache_bytes, preparer.config().max_image_tokens, width)?;
        let ledger = cuteafd_ffi::vision::NativeVision::required(&args.native_lib, &spec.native)?;
        let (weights, scratch) = tower_bytes(&spec.native, ledger)?;
        anyhow::ensure!((weights, scratch) == (admitted.weights, admitted.scratch),
            "Qwen vision allocation ({weights} weights / {scratch} scratch) differs from admitted physical owners ({} / {})",
            admitted.weights, admitted.scratch);
        library.cuda_set_device(gpu)?;
        let admitted_bytes = admitted.admitted_bytes();
        let loaded = crate::shared::vision::EncoderService::start_coordinator(
            &args.snapshot,
            Some((spec, admitted_bytes)),
            args.native_lib.clone(),
            gpu,
            None,
            crate::shared::gpu_turn::paired_turn(args.split_device.is_some()),
        );
        let restored = library.cuda_set_device(args.device);
        let (service, push) = loaded?;
        restored?;
        tracing::info!(gpu, rank = admitted_rank, admitted_bytes, cache_bytes, sm, "Qwen resident vision encoder allocated");
        Ok(Some(Self {
            push,
            encoder: Encoder::Local(crate::shared::vision::local::LocalEncoder::new(service, &processor, width, max_tokens)),
            preparer,
            cache_bytes,
        }))
    }
}

pub(super) fn prepare(job: NativeRequest, tokens: Vec<u32>, config: &serde_json::Value,
    vocabulary: usize, hidden: usize, max_context: usize) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
    let (tokens, spans) = if config.get("vision_config").is_some() {
        let expander = SpanExpander::from_config(config, vocabulary as u32)?;
        let images = job.media.iter().map(|image| image.as_ref().clone()).collect::<Vec<_>>();
        if job.probe.as_ref().is_some_and(|p| p.spec.prompt_ids.is_some() && !images.is_empty()) {
            let probe = job.probe.as_ref().unwrap();
            probe.spec.validate_media_geometry(cuteafd_loader_io::media::ImageFamily::Qwen.token_geometry())?;
            cuteafd_core::PromptTooLong::check(tokens.len(), max_context, "expanded probe media prompt exceeds context limit")?;
            anyhow::ensure!(probe.spec.media.len() == images.len(), "expanded probe media count differs");
            anyhow::ensure!(tokens.iter().all(|&id| id < expander.vocabulary), "probe token outside vocabulary");
            let mut spans = Vec::with_capacity(images.len());
            for (span, image) in probe.spec.media.iter().zip(&images) {
                let end = span.start.checked_add(span.len).context("probe media extent")?;
                span.verify_image(image)?;
                anyhow::ensure!(span.start > 0 && end < tokens.len() && tokens[span.start - 1] == expander.start
                    && tokens[end] == expander.end && tokens[span.start..end].iter().all(|&id| id == expander.placeholder),
                    "probe image rows/marker boundaries differ");
                spans.push(cuteafd_loader_io::media::MediaSpan { start: span.start, len: span.len, key: image.key.into() });
            }
            anyhow::ensure!(tokens.iter().filter(|&&id| id == expander.placeholder).count()
                == spans.iter().map(|span| span.len).sum::<usize>(), "unbound probe image placeholders");
            (tokens, spans)
        } else {
            let expanded = expander.expand(&tokens, &images, max_context)?;
            (expanded.tokens, expanded.media)
        }
    } else {
        anyhow::ensure!(job.media.is_empty(), "checkpoint has no vision tower");
        (tokens, Vec::new())
    };
    if let Some(probe) = &job.probe {
        anyhow::ensure!(spans.len() == job.media.len(), "probe image count differs");
        let echo = spans.iter().zip(&job.media).enumerate().map(|(i, (span, image))| {
            cuteafd_api::openai::probe::ProbeMedia { start: span.start, len: span.len, kind: "image".into(),
                key: key_hex(span.key), grid: [image.grid.t, image.grid.h, image.grid.w],
                identity: Some(cuteafd_api::openai::probe::ProbeImageIdentity::prepared(image)),
                input_key: probe.spec.media.get(i).filter(|s| s.identity.is_some()).map(|s| s.key.clone()),
                fixture: probe.spec.media.get(i).and_then(|s| s.fixture.clone()), image_url: None }
        }).collect();
        probe.media(echo);
    }
    let media = RequestMedia::new(spans.clone(), hidden, tokens.len())?;
    let keys = MediaKeys::new(&tokens, vocabulary as u32, &spans)?;
    let jobs = job.media.iter().map(|image| EncodeJob::image_with_pixels(image.key, [image.grid.t, image.grid.h, image.grid.w], image.rgb8.clone(), image.pixels, image.tokens, hidden)).collect();
    Ok((Prompt { job, tokens, keys }, media, jobs))
}

pub(super) fn rope_positions(tokens: &[u32], job: &NativeRequest, media: &RequestMedia,
    config: &serde_json::Value) -> Result<cuteafd_loader_io::media::rope::RopePositions> {
    use cuteafd_loader_io::media::rope::{ImageSpan, RopePositions};
    anyhow::ensure!(media.spans().len() == job.media.len(), "Qwen rotary span count differs");
    let images = media.spans().iter().zip(&job.media).map(|(span, image)| ImageSpan {
        start: span.start, grid: [image.grid.t as usize, image.grid.h as usize, image.grid.w as usize],
    }).collect::<Vec<_>>();
    let placeholder = config.get("image_token_id").and_then(|v| v.as_u64()).unwrap_or(248056);
    let merge = config.pointer("/vision_config/spatial_merge_size").and_then(|v| v.as_u64()).unwrap_or(2);
    Ok(RopePositions::new(tokens, &images, u32::try_from(placeholder)?, usize::try_from(merge)?)?)
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct FeatureMetadata {
    schema: String,
    key: String,
    grid: [u32; 3],
    shape: [usize; 2],
    dtype: String,
    sha256: String,
    tower_dtype: String,
    fixture_sha256: String,
    snapshot_identity: serde_json::Value,
}

const FLASH_NEXT_TRANSFORMERS_REVISION: &str = "62d7ebd7de4938e072b7aaeb881593b79dc56835";
const FLASH_NEXT_MODELING_SHA256: &str = "2a44aeadb215acbb5c75939fcc97e9f14bccff5a51c232826427594993f6a760";
const MOE_TRANSFORMERS_REVISION: &str = "29794f6f32e02c53c7ef47e0435fe51e5dd569cb";
const MOE_MODELING_SHA256: &str = "c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164";

fn sha256_file(path: &std::path::Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    Ok(format!("{:x}", Sha256::digest(std::fs::read(path)
        .with_context(|| format!("read {}", path.display()))?)))
}

fn snapshot_identity_for_arch(
    snapshot: &std::path::Path,
    arch: cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture,
) -> Result<serde_json::Value> {
    use cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture;
    use sha2::{Digest, Sha256};
    let revision = snapshot.file_name().and_then(|s| s.to_str()).context("snapshot revision")?;
    match arch {
        Qwen4Architecture::FlashNext => {
            // The official Qwen FlashNext module is bundled from the pinned transformers tree.
            let mut identity = serde_json::json!({
                "snapshot_revision": revision,
                "modeling_sha256": FLASH_NEXT_MODELING_SHA256,
                "transformers_revision": FLASH_NEXT_TRANSFORMERS_REVISION,
            });
            for (key, file) in [
                ("config", "config.json"),
                ("tokenizer", "tokenizer.json"),
                ("preprocessor", "preprocessor_config.json"),
            ] {
                identity[format!("{key}_sha256")] = sha256_file(&snapshot.join(file))?.into();
            }
            Ok(identity)
        }
        Qwen4Architecture::Moe => {
            // Official Qwen4 MoE native checkpoint-python tiktoken tokenizer + processor lock
            // (matches python/reference/qwen_media.py::locked_moe_feature_identity exactly;
            // never reads tokenizer.json).
            let mut tokenizer_files = std::collections::BTreeMap::new();
            for name in [
                "encoding_qwen4.py",
                "tiktoken.model",
                "tokenization_qwen4.py",
                "tokenizer_config.json",
            ] {
                tokenizer_files.insert(name, sha256_file(&snapshot.join(name))?);
            }
            let tokenizer_sha256 = format!("{:x}", Sha256::digest(serde_json::to_vec(&tokenizer_files)?));
            Ok(serde_json::json!({
                "snapshot_revision": revision,
                "transformers_revision": MOE_TRANSFORMERS_REVISION,
                "modeling_sha256": MOE_MODELING_SHA256,
                "config_sha256": sha256_file(&snapshot.join("config.json"))?,
                "tokenizer_kind": "checkpoint_python",
                "tokenizer_files": tokenizer_files,
                "tokenizer_sha256": tokenizer_sha256,
                "preprocessor_sha256": sha256_file(&snapshot.join("preprocessor_config.json"))?,
                "processor_sha256": sha256_file(&snapshot.join("processor_config.json"))?,
                "processing_sha256": sha256_file(&snapshot.join("processing_qwen4.py"))?,
                "video_preprocessor_sha256": sha256_file(&snapshot.join("video_preprocessor_config.json"))?,
            }))
        }
    }
}

#[cfg(test)]
fn snapshot_identity(snapshot: &std::path::Path) -> Result<serde_json::Value> {
    snapshot_identity_for_arch(snapshot, cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture::FlashNext)
}

fn read_bounded(path: &std::path::Path, limit: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let file = std::fs::File::open(path)?;
    anyhow::ensure!(file.metadata()?.len() <= limit as u64, "feature file exceeds bound");
    let mut bytes = Vec::new(); file.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    anyhow::ensure!(bytes.len() <= limit, "feature file exceeds bound");
    Ok(bytes)
}

fn feature_payload(path: &std::path::Path, bytes: usize, sha256: &str, cached: Option<&Arc<[u8]>>) -> Result<Arc<[u8]>> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    if let Some(cached) = cached {
        // Revalidate disk bytes without allocating a second feature-sized payload on a warm hit.
        let mut file = std::fs::File::open(path)?;
        anyhow::ensure!(file.metadata()?.len() == bytes as u64, "reference feature payload length differs");
        let mut hash = Sha256::new(); let mut offset = 0usize; let mut buffer = [0; 8192];
        loop {
            let n = file.read(&mut buffer)?; if n == 0 { break; }
            anyhow::ensure!(offset.checked_add(n).is_some_and(|end| end <= bytes)
                && cached.get(offset..offset + n) == Some(&buffer[..n]), "reference feature payload differs");
            hash.update(&buffer[..n]); offset += n;
        }
        anyhow::ensure!(offset == bytes && format!("{:x}", hash.finalize()) == sha256, "reference feature payload hash differs");
        return Ok(cached.clone());
    }
    let payload = read_bounded(path, bytes)?;
    anyhow::ensure!(payload.len() == bytes && format!("{:x}", Sha256::digest(&payload)) == sha256,
        "reference feature payload length/hash differs");
    anyhow::ensure!(payload.chunks_exact(2).all(|b| (u16::from_le_bytes([b[0], b[1]]) & 0x7f80) != 0x7f80),
        "reference features contain nonfinite BF16 values");
    Ok(Arc::from(payload))
}

/// Strict paired-G4 hook. Only scoring probes bypass the encoder; ordinary
/// generation remains native. Separate cache identities cannot warm native images.
pub(super) fn probe_features(prompt: &Prompt, media: &mut RequestMedia,
    cache: &mut cuteafd_engine::media::EmbeddingCache, snapshot: &std::path::Path,
    arch: cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture) -> Result<()> {
    let Some(probe) = prompt.job.probe.as_ref().filter(|p| p.spec.score_from.is_some() && !p.spec.media.is_empty()) else {
        return Ok(());
    };
    let Some(root) = std::env::var_os("CUTEAFD_MEDIA_FEATURES_DIR") else { return Ok(()); };
    anyhow::ensure!(probe.spec.cold && probe.spec.no_speculation, "feature probes require explicit cold/no_speculation");
    probe.spec.validate_media_geometry(cuteafd_loader_io::media::ImageFamily::Qwen.token_geometry())?;
    apply_probe_features_for_arch(
        prompt, media, cache, &std::path::PathBuf::from(root),
        &snapshot_identity_for_arch(snapshot, arch)?, arch,
    )
}

#[cfg(test)]
fn apply_probe_features(prompt: &Prompt, media: &mut RequestMedia,
    cache: &mut cuteafd_engine::media::EmbeddingCache, root: &std::path::Path, identity: &serde_json::Value) -> Result<()> {
    apply_probe_features_for_arch(
        prompt, media, cache, root, identity,
        cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture::FlashNext,
    )
}

fn apply_probe_features_for_arch(prompt: &Prompt, media: &mut RequestMedia,
    cache: &mut cuteafd_engine::media::EmbeddingCache, root: &std::path::Path, identity: &serde_json::Value,
    arch: cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture) -> Result<()> {
    use cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture;
    use sha2::{Digest, Sha256};
    let probe = prompt.job.probe.as_ref().context("features require a probe")?;
    anyhow::ensure!(probe.spec.cold && probe.spec.no_speculation && probe.spec.score_from.is_some()
        && !probe.spec.media.is_empty(), "features require a cold, speculation-free media scoring probe");
    let root = root.canonicalize()?;
    let mut provenance = Vec::new();
    for span in &probe.spec.media {
        let fixture = span.fixture.as_ref().context("feature probes require fixture identity")?;
        anyhow::ensure!(cuteafd_api::openai::probe::sha256_hex(&span.key), "invalid feature key");
        let metadata_path = root.join(format!("{}.json", span.key)).canonicalize()?;
        let payload_path = root.join(format!("{}.bf16", span.key)).canonicalize()?;
        anyhow::ensure!(metadata_path.starts_with(&root) && payload_path.starts_with(&root), "feature path escapes root");
        let raw = read_bounded(&metadata_path, 64 << 10)?;
        let meta: FeatureMetadata = serde_json::from_slice(&raw)?;
        let valid_tower_dtype = match arch {
            Qwen4Architecture::Moe => meta.tower_dtype == "bf16",
            Qwen4Architecture::FlashNext => matches!(meta.tower_dtype.as_str(), "bf16" | "fp32"),
        };
        anyhow::ensure!(meta.schema == "cuteafd.media.features/1" && meta.key == span.key && meta.grid == span.grid
            && meta.shape == [span.len, media.row_bytes() / 2] && meta.dtype == "bf16-le"
            && valid_tower_dtype
            && cuteafd_api::openai::probe::sha256_hex(&meta.sha256)
            && meta.fixture_sha256 == fixture.sha256 && meta.snapshot_identity == *identity,
            "reference feature metadata differs from prepared request/snapshot");
        let bytes = span.len.checked_mul(media.row_bytes()).context("feature byte extent")?;
        let mut hash = Sha256::new();
        hash.update(b"cuteafd.probe.feature_override/1\0"); hash.update(span.key.as_bytes()); hash.update(&raw);
        let override_key = cuteafd_loader_io::media::ImageKey(hash.finalize().into());
        let image = prompt.job.media.iter().find(|i| key_hex(i.key) == span.key).context("feature span has no prepared image")?;
        // Admission precedes payload allocation, including on a warm override-cache hit.
        let pin = cache.reserve(override_key, bytes)?;
        let payload = feature_payload(&payload_path, bytes, &meta.sha256, pin.features())?;
        let lease = cache.complete(override_key, payload)?;
        media.attach_probe_override(image.key, lease)?; drop(pin);
        provenance.push(serde_json::from_slice::<serde_json::Value>(&raw)?);
    }
    probe.provenance(serde_json::json!({"mode": "reference_features", "probe_only": true,
        "encoder_bypassed": true, "features": provenance}));
    Ok(())
}

fn key_hex(key: impl Into<cuteafd_core::MediaKey>) -> String {
    key.into().bytes().iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::TargetSamplingParams;
    use cuteafd_loader_io::{media::ImageGrid, media::ImageKey, media::PreparedImage};

    #[test]
    fn cache_capacity_warns_without_rejecting_tiny_g7_quota() {
        let required = 1024 * 2560 * 2;
        assert!(cache_capacity_warning(0, 1024, 2560).unwrap().is_none(),
            "zero capacity is encode-with-no-retention and admits every allowed image");
        let warning = cache_capacity_warning(required - 1, 1024, 2560).unwrap().unwrap();
        assert!(warning.contains("5242879") && warning.contains("5242880"));
        assert!(cache_capacity_warning(1, 1024, 2560).unwrap().is_some());
        assert!(cache_capacity_warning(required, 1024, 2560).unwrap().is_none());
        assert!(warn_cache_capacity(2621440, 1024, 2560).is_ok());
        assert!(cache_capacity_warning(usize::MAX, usize::MAX, 2560).is_err());
    }
    #[test]
    fn zero_capacity_probe_features_attach_without_retention() {
        let root = tempfile::tempdir().unwrap();
        let (prompt, mut media, identity) = feature_request();
        let payload = [0u8; 16];
        feature_files(root.path(), &identity, &payload);
        let mut cache = cuteafd_engine::media::EmbeddingCache::new(0);
        apply_probe_features(&prompt, &mut media, &mut cache, root.path(), &identity).unwrap();
        assert!(media.ready(0, prompt.tokens.len()));
        assert_eq!((cache.capacity(), cache.bytes(), cache.len(), cache.hits()), (0, 0, 0, 0));
        assert!(!cache.contains(image().key));
        let mut chunk = cuteafd_engine::media::MediaChunk::default();
        media.write_chunk(2, 6, &mut chunk).unwrap();
        assert_eq!(chunk.features, payload);
    }
    #[test]
    fn remote_options_require_complete_identity_and_valid_placement() {
        use clap::Parser;
        let make = |options: Vec<String>| {
            let mut argv = vec!["cuteafd".into(), "serve-qwen4".into(), "--snapshot".into(), "/not-read".into(),
                "--native-lib".into(), "/not-read.so".into()];
            argv.extend(options);
            let cli = crate::cli::Cli::try_parse_from(argv).unwrap();
            let crate::cli::Commands::ServeQwen4(mut args) = cli.command else { panic!("Qwen command") };
            args.vision = MediaMode::Spark(Some(0));
            args
        };
        assert!(RemoteVision::from_args(&make(vec![])).unwrap().is_none());
        let complete = vec!["--vision-peers".into(), "127.0.0.1:1234,127.0.0.2:1234".into(),
            "--encoder-plan-hash".into(), "ab".repeat(32), "--encoder-revision".into(), "revision".into()];
        let args = make(complete.clone());
        let remote = RemoteVision::from_args(&args).unwrap().unwrap();
        assert_eq!(remote.addresses.len(), 2); assert_eq!(remote.plan_hash, [0xab;32]);
        for bad in ["", "hostname:1234", "127.0.0.1", "127.0.0.1:1234,"] {
            let mut args = make(complete.clone()); args.vision_peers = Some(bad.into());
            assert!(RemoteVision::from_args(&args).is_err());
        }
        let mut args = make(complete.clone()); args.encoder_plan_hash = None;
        assert!(RemoteVision::from_args(&args).is_err());
        let mut args = make(complete.clone()); args.encoder_revision = None;
        assert!(RemoteVision::from_args(&args).is_err());
        let mut args = make(complete); args.vision = MediaMode::Rtx(None);
        assert!(RemoteVision::from_args(&args).is_err());
    }
    fn request(images: Vec<Arc<PreparedImage>>) -> NativeRequest {
        NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(), prefix_cache_source: Default::default(), finish_detail: Default::default(), literal_spans: Vec::new(), prompt: String::new(), constraint: None, images: Vec::new(), media: images, audio: Vec::new(),
            max_tokens: 8, sampling: TargetSamplingParams::default(), stop_token_ids: Vec::new(),
            events: tokio::sync::mpsc::unbounded_channel().0, usage: None, probe: None }
    }
    fn config() -> serde_json::Value {
        serde_json::json!({"vision_config": {}, "image_token_id": 5,
            "vision_start_token_id": 4, "vision_end_token_id": 6})
    }
    fn image() -> Arc<PreparedImage> {
        Arc::new(PreparedImage { key: ImageKey([7; 32]), encoder: cuteafd_loader_io::media::EncoderId([0; 32]), processor: cuteafd_loader_io::media::PreprocessId([0; 32]), grid: ImageGrid { t: 1, h: 4, w: 4 },
            rgb8: Arc::from(vec![0; 4 * 4 * 768]), pixels:cuteafd_core::media::ImagePixels::full(64,64), tokens: 4 })
    }
    fn feature_request() -> (Prompt, RequestMedia, serde_json::Value) {
        use cuteafd_api::openai::probe::{Probe, ProbeSpec, ProbeMedia, ProbeFixture, ProbeImageUrl};
        let tokens = vec![1, 4, 5, 5, 5, 5, 6, 2];
        let spec = ProbeSpec { prompt_ids: Some(tokens.clone()), cold: true, no_speculation: true, score_from: Some(7),
            media: vec![ProbeMedia { start: 2, len: 4, kind: "image".into(), key: "07".repeat(32), grid: [1, 4, 4],
                identity: None, input_key: None, fixture: Some(ProbeFixture { path: "chart.png".into(), sha256: "ab".repeat(32) }),
                image_url: Some(ProbeImageUrl { url: "fixture".into(), detail: None }) }], ..Default::default() };
        let mut job = request(vec![image()]); job.probe = Some(Probe::new(spec));
        let (prompt, media, _) = prepare(job, tokens, &config(), 32, 2, 16).unwrap();
        (prompt, media, serde_json::json!({"snapshot_revision": "test"}))
    }
    fn feature_files(root: &std::path::Path, identity: &serde_json::Value, payload: &[u8]) -> serde_json::Value {
        use sha2::{Digest, Sha256};
        let meta = serde_json::json!({"schema":"cuteafd.media.features/1", "key":"07".repeat(32), "grid":[1,4,4],
            "shape":[4,2], "dtype":"bf16-le", "sha256":format!("{:x}", Sha256::digest(payload)),
            "tower_dtype":"bf16", "fixture_sha256":"ab".repeat(32), "snapshot_identity":identity});
        std::fs::write(root.join(format!("{}.json", "07".repeat(32))), serde_json::to_vec(&meta).unwrap()).unwrap();
        std::fs::write(root.join(format!("{}.bf16", "07".repeat(32))), payload).unwrap();
        meta
    }
    #[test]
    fn feature_override_is_cold_budgeted_and_never_warms_native_keys_or_snapshots() {
        let root = tempfile::tempdir().unwrap();
        let (prompt, mut media, identity) = feature_request();
        let payload = [0u8; 16]; feature_files(root.path(), &identity, &payload);
        let mut cache = cuteafd_engine::media::EmbeddingCache::new(16);
        apply_probe_features(&prompt, &mut media, &mut cache, root.path(), &identity).unwrap();
        assert!(media.ready(0, prompt.tokens.len()));
        assert_eq!(media.spans()[0].key, image().key.into());
        assert!(!cache.contains(image().key), "reference override must never enter the plain-image cache");
        assert_eq!((cache.bytes(), cache.len()), (16, 1));
        assert!(crate::shared::probe::cold(&prompt.job.probe), "scheduler must bypass prefix restore and captures");
        assert!(crate::shared::probe::no_speculation(&prompt.job.probe));
        let provenance = prompt.job.probe.as_ref().unwrap().record().provenance.unwrap();
        assert_eq!(provenance["encoder_bypassed"], true);
        let mut chunk = cuteafd_engine::media::MediaChunk::default();
        media.write_chunk(2, 6, &mut chunk).unwrap();
        assert_eq!(chunk.features, payload);
        drop(media);
        cache.reserve(ImageKey([8; 32]), 16).unwrap();
        assert!(!cache.contains(image().key));
    }
    #[test]
    fn override_admission_bypasses_even_an_unavailable_native_encoder() {
        use cuteafd_engine::media::{EmbeddingCache, MediaAdmission, MediaWaiter, MediaPoll};
        let root = tempfile::tempdir().unwrap(); let (prompt, mut request, identity) = feature_request();
        feature_files(root.path(), &identity, &[0; 16]);
        let mut cache = EmbeddingCache::new(16);
        apply_probe_features(&prompt, &mut request, &mut cache, root.path(), &identity).unwrap();
        let input = image();
        let jobs = vec![EncodeJob::image(input.key, [1,4,4], input.rgb8.clone(), 4, 2)];
        let waiter = MediaWaiter::new(prompt, request, jobs, 0).unwrap();
        let mut admission = MediaAdmission::new(cache, Encoder::Off, 1);
        assert!(admission.enqueue(waiter).is_ok());
        assert!(matches!(admission.poll(|_| false), MediaPoll::Ready(_)));
        assert!(!admission.cache.contains(input.key));
        assert_eq!(admission.stats(0, 0).encodes, 0);
    }
    #[test]
    fn override_requires_scoring_cold_no_speculation_and_safe_complete_files() {
        use cuteafd_api::openai::probe::Probe;
        for field in ["cold", "speculation", "scoring", "fixture"] {
            let root = tempfile::tempdir().unwrap(); let (mut prompt, mut media, identity) = feature_request();
            feature_files(root.path(), &identity, &[0; 16]);
            let mut spec = prompt.job.probe.as_ref().unwrap().spec.clone();
            match field { "cold" => spec.cold = false, "speculation" => spec.no_speculation = false,
                "scoring" => spec.score_from = None, _ => spec.media[0].fixture = None }
            prompt.job.probe = Some(Probe::new(spec));
            let mut cache = cuteafd_engine::media::EmbeddingCache::new(16);
            assert!(apply_probe_features(&prompt, &mut media, &mut cache, root.path(), &identity).is_err());
            assert_eq!(cache.bytes(), 0);
        }
        for mode in ["missing", "json", "oversized", "escape"] {
            let root = tempfile::tempdir().unwrap(); let outside = tempfile::tempdir().unwrap();
            let (prompt, mut media, identity) = feature_request();
            let path = root.path().join(format!("{}.json", "07".repeat(32)));
            match mode {
                "missing" => (), "json" => { feature_files(root.path(), &identity, &[0; 16]); std::fs::write(&path, "{").unwrap(); }
                "oversized" => { feature_files(root.path(), &identity, &[0; 16]); std::fs::write(&path, vec![b' '; (64 << 10) + 1]).unwrap(); }
                _ => { feature_files(outside.path(), &identity, &[0; 16]);
                    #[cfg(unix)] {
                        std::os::unix::fs::symlink(outside.path().join(path.file_name().unwrap()), &path).unwrap();
                        std::os::unix::fs::symlink(outside.path().join(format!("{}.bf16", "07".repeat(32))),
                            root.path().join(format!("{}.bf16", "07".repeat(32)))).unwrap();
                    }
                }
            }
            let mut cache = cuteafd_engine::media::EmbeddingCache::new(16);
            assert!(apply_probe_features(&prompt, &mut media, &mut cache, root.path(), &identity).is_err());
            assert_eq!(cache.bytes(), 0);
        }
    }
    #[test]
    fn feature_metadata_payload_and_admission_fail_closed() {
        for field in ["schema", "key", "grid", "shape", "dtype", "tower_dtype", "fixture_sha256", "snapshot_identity", "unknown"] {
            let root = tempfile::tempdir().unwrap(); let (prompt, mut media, identity) = feature_request();
            let mut meta = feature_files(root.path(), &identity, &[0; 16]); meta[field] = serde_json::json!("wrong");
            std::fs::write(root.path().join(format!("{}.json", "07".repeat(32))), serde_json::to_vec(&meta).unwrap()).unwrap();
            let mut cache = cuteafd_engine::media::EmbeddingCache::new(16);
            assert!(apply_probe_features(&prompt, &mut media, &mut cache, root.path(), &identity).is_err(), "{field}");
            assert_eq!(cache.bytes(), 0); assert!(!media.ready(0, 8));
        }
        for (payload, budget) in [(vec![0; 15], 16), (vec![0; 17], 16), ([0x80, 0x7f].repeat(8), 16), (vec![0; 16], 15)] {
            let root = tempfile::tempdir().unwrap(); let (prompt, mut media, identity) = feature_request();
            feature_files(root.path(), &identity, &payload);
            let mut cache = cuteafd_engine::media::EmbeddingCache::new(budget);
            assert!(apply_probe_features(&prompt, &mut media, &mut cache, root.path(), &identity).is_err());
            drop(media); cache.prune_reservations(); assert_eq!(cache.bytes(), 0);
        }
        let root = tempfile::tempdir().unwrap(); let (prompt, mut media, identity) = feature_request();
        feature_files(root.path(), &identity, &[0; 16]);
        std::fs::write(root.path().join(format!("{}.bf16", "07".repeat(32))), [1; 16]).unwrap();
        let mut cache = cuteafd_engine::media::EmbeddingCache::new(16);
        assert!(apply_probe_features(&prompt, &mut media, &mut cache, root.path(), &identity).is_err());
        drop(media); cache.prune_reservations(); assert_eq!(cache.bytes(), 0);
    }
    #[test]
    fn warm_override_revalidates_without_duplicate_feature_allocation() {
        use sha2::{Digest, Sha256};
        let root = tempfile::tempdir().unwrap(); let path = root.path().join("features");
        let cached: Arc<[u8]> = Arc::from([0; 16]); std::fs::write(&path, &cached).unwrap();
        let hash = format!("{:x}", Sha256::digest(cached.as_ref()));
        let warm = feature_payload(&path, 16, &hash, Some(&cached)).unwrap();
        assert!(Arc::ptr_eq(&warm, &cached));
        std::fs::write(&path, [1; 16]).unwrap();
        assert!(feature_payload(&path, 16, &hash, Some(&cached)).is_err());
        std::fs::write(&path, [0; 15]).unwrap();
        assert!(feature_payload(&path, 16, &hash, Some(&cached)).is_err());
    }
    #[test]
    fn snapshot_identity_binds_actual_snapshot_files() {
        use sha2::{Digest, Sha256};
        let root = tempfile::tempdir().unwrap();
        for file in ["config.json", "tokenizer.json", "modeling_qwen4_exp.py", "preprocessor_config.json"] {
            std::fs::write(root.path().join(file), file).unwrap();
        }
        let before = snapshot_identity(root.path()).unwrap();
        assert_eq!(before["config_sha256"], format!("{:x}", Sha256::digest(b"config.json")));
        std::fs::write(root.path().join("preprocessor_config.json"), "changed").unwrap();
        assert_ne!(snapshot_identity(root.path()).unwrap(), before);
        std::fs::remove_file(root.path().join("tokenizer.json")).unwrap();
        assert!(snapshot_identity(root.path()).is_err());
    }
    #[test]
    fn ordinary_and_generation_requests_never_consult_feature_files() {
        let (mut prompt, mut media, _) = feature_request(); prompt.job.probe = None;
        let mut cache = cuteafd_engine::media::EmbeddingCache::new(16);
        let arch = cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture::FlashNext;
        probe_features(&prompt, &mut media, &mut cache, std::path::Path::new("/does/not/exist"), arch).unwrap();
        let (mut prompt, mut media, _) = feature_request();
        let mut spec = prompt.job.probe.as_ref().unwrap().spec.clone(); spec.score_from = None;
        prompt.job.probe = Some(cuteafd_api::openai::probe::Probe::new(spec));
        probe_features(&prompt, &mut media, &mut cache, std::path::Path::new("/does/not/exist"), arch).unwrap();
        assert_eq!(cache.bytes(), 0);
    }

    #[test]
    fn moe_snapshot_identity_uses_native_tiktoken_and_processor_files_not_tokenizer_json() {
        use cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture;
        use sha2::{Digest, Sha256};
        let root = tempfile::tempdir().unwrap();
        let files = [
            "config.json",
            "encoding_qwen4.py",
            "tiktoken.model",
            "tokenization_qwen4.py",
            "tokenizer_config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "processing_qwen4.py",
            "video_preprocessor_config.json",
        ];
        for file in files {
            std::fs::write(root.path().join(file), file).unwrap();
        }
        // Must succeed WITHOUT tokenizer.json (official Qwen4 MoE has no tokenizer.json).
        let id = snapshot_identity_for_arch(root.path(), Qwen4Architecture::Moe).unwrap();
        assert_eq!(id["transformers_revision"], MOE_TRANSFORMERS_REVISION);
        assert_eq!(id["modeling_sha256"], MOE_MODELING_SHA256);
        assert_eq!(id["tokenizer_kind"], "checkpoint_python");
        assert!(id["tokenizer_files"].get("tokenizer.json").is_none());
        let expected_tok = serde_json::json!({
            "encoding_qwen4.py": format!("{:x}", Sha256::digest(b"encoding_qwen4.py")),
            "tiktoken.model": format!("{:x}", Sha256::digest(b"tiktoken.model")),
            "tokenization_qwen4.py": format!("{:x}", Sha256::digest(b"tokenization_qwen4.py")),
            "tokenizer_config.json": format!("{:x}", Sha256::digest(b"tokenizer_config.json")),
        });
        assert_eq!(id["tokenizer_files"], expected_tok);
        assert_eq!(id["tokenizer_sha256"], format!("{:x}", Sha256::digest(serde_json::to_vec(&expected_tok).unwrap())));
        assert_eq!(id["processor_sha256"], format!("{:x}", Sha256::digest(b"processor_config.json")));
        assert_eq!(id["processing_sha256"], format!("{:x}", Sha256::digest(b"processing_qwen4.py")));
        assert_eq!(id["video_preprocessor_sha256"], format!("{:x}", Sha256::digest(b"video_preprocessor_config.json")));

        // Adding a stray tokenizer.json does not alter MoE identity.
        std::fs::write(root.path().join("tokenizer.json"), "stray").unwrap();
        assert_eq!(snapshot_identity_for_arch(root.path(), Qwen4Architecture::Moe).unwrap(), id);

        // Removing any pinned native tokenizer or processor file fails closed.
        for missing in ["tiktoken.model", "processing_qwen4.py", "processor_config.json"] {
            let saved = std::fs::read(root.path().join(missing)).unwrap();
            std::fs::remove_file(root.path().join(missing)).unwrap();
            assert!(snapshot_identity_for_arch(root.path(), Qwen4Architecture::Moe).is_err(), "{missing}");
            std::fs::write(root.path().join(missing), saved).unwrap();
        }

        // MoE paired feature override rejects non-bf16 tower_dtype (e.g. fp32).
        let feat_dir = tempfile::tempdir().unwrap();
        let (prompt, mut media, _) = feature_request();
        let mut meta = feature_files(feat_dir.path(), &id, &[0; 16]);
        meta["tower_dtype"] = serde_json::json!("fp32");
        std::fs::write(feat_dir.path().join(format!("{}.json", "07".repeat(32))), serde_json::to_vec(&meta).unwrap()).unwrap();
        let mut cache = cuteafd_engine::media::EmbeddingCache::new(16);
        assert!(apply_probe_features_for_arch(&prompt, &mut media, &mut cache, feat_dir.path(), &id, Qwen4Architecture::Moe).is_err());
    }

    #[test]
    fn remote_peer_ranks_and_local_rtx_gpu_match_planner_policy() {
        use clap::Parser;
        use cuteafd_loader_plan::plan::encoder::EncoderKind;
        assert_eq!(cuda_arch_sm(cuteafd_core::NodeRole::Expert.expected_cuda_arch()).unwrap(), 121);
        assert_eq!(local_vision_gpu(MediaMode::Auto, 0, None).unwrap(), 0);
        assert_eq!(local_vision_gpu(MediaMode::Auto, 0, Some(1)).unwrap(), 1);
        assert_eq!(local_vision_gpu(MediaMode::Rtx(Some(0)), 0, Some(1)).unwrap(), 0);

        let parse = |mode: MediaMode, ranks: Option<&str>, peers: &str| {
            let mut argv = vec![
                "cuteafd".to_owned(), "serve-qwen4".into(), "--snapshot".into(), "/not-read".into(),
                "--native-lib".into(), "/not-read.so".into(), "--local-experts".into(),
                "--vision-peers".into(), peers.into(), "--encoder-plan-hash".into(), "ab".repeat(32),
                "--encoder-revision".into(), "rev".into(),
            ];
            if let Some(ranks) = ranks {
                argv.extend(["--vision-peer-ranks".into(), ranks.into()]);
            }
            let cli = crate::cli::Cli::try_parse_from(argv).unwrap();
            let crate::cli::Commands::ServeQwen4(mut args) = cli.command else { panic!("ServeQwen4") };
            args.vision = mode;
            args
        };
        let r = RemoteVision::from_args(&parse(MediaMode::Auto, Some("2"), "127.0.0.1:1234")).unwrap().unwrap();
        assert_eq!(r.placement(MediaMode::Auto).unwrap(), (EncoderKind::Spark { rank: 2 }, vec![]));
        let r2 = RemoteVision::from_args(&parse(MediaMode::Spark(Some(2)), Some("2,5"), "127.0.0.1:1234,127.0.0.2:1234")).unwrap().unwrap();
        assert_eq!(r2.placement(MediaMode::Spark(Some(2))).unwrap(), (EncoderKind::Spark { rank: 2 }, vec![5]));
        for bad in ["2", "2,2", "2,8", "0,2", "bad"] {
            assert!(RemoteVision::from_args(&parse(MediaMode::Spark(Some(2)), Some(bad), "127.0.0.1:1234,127.0.0.2:1234")).is_err(), "{bad}");
        }
        // Auto without explicit --vision-peer-ranks fails closed instead of guessing rank 0.
        let no_rank = RemoteVision::from_args(&parse(MediaMode::Auto, None, "127.0.0.1:1234")).unwrap().unwrap();
        assert!(no_rank.placement(MediaMode::Auto).is_err());
    }
    #[test]
    fn off_vision_never_opens_config_or_tower_payloads() {
        use cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture;
        assert!(vision_config(MediaMode::Off, std::path::Path::new("/does/not/exist")).unwrap().is_none());
        assert!(vision_config(MediaMode::Rtx(None), std::path::Path::new("/does/not/exist")).is_err());
        assert!(
            validated_tower_spec(std::path::Path::new("/does/not/exist"), Qwen4Architecture::Moe, MediaMode::Off)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn validated_tower_spec_checks_arch_width_and_reports_expected_width() {
        use cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture;
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let width = 2048usize;
        let cfg = serde_json::json!({
            "model_type": "qwen4_moe",
            "text_config": {"hidden_size": width, "hc_count": 4},
            "vision_config": {
                "depth": 27, "hidden_size": 1152, "intermediate_size": 4304, "num_heads": 16,
                "num_position_embeddings": 2304, "out_hidden_size": width, "patch_size": 16,
                "temporal_patch_size": 2, "spatial_merge_size": 2,
                "hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": []
            }
        });
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let mut end = 0u64;
        let mut header = serde_json::Map::new();
        let mut add = |name: String, shape: Vec<usize>| {
            let start = end;
            end += shape.iter().product::<usize>() as u64 * 2;
            header.insert(
                format!("model.visual.{name}"),
                serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, end]}),
            );
        };
        add("patch_embed.proj.weight".into(), vec![1152, 3, 2, 16, 16]);
        add("patch_embed.proj.bias".into(), vec![1152]);
        add("pos_embed.weight".into(), vec![2304, 1152]);
        for i in 0..27 {
            for (name, shape) in [
                ("attn.qkv.weight", vec![3456, 1152]), ("attn.qkv.bias", vec![3456]),
                ("attn.proj.weight", vec![1152, 1152]), ("attn.proj.bias", vec![1152]),
                ("mlp.linear_fc1.weight", vec![4304, 1152]), ("mlp.linear_fc1.bias", vec![4304]),
                ("mlp.linear_fc2.weight", vec![1152, 4304]), ("mlp.linear_fc2.bias", vec![1152]),
                ("norm1.weight", vec![1152]), ("norm1.bias", vec![1152]),
                ("norm2.weight", vec![1152]), ("norm2.bias", vec![1152]),
            ] {
                add(format!("blocks.{i}.{name}"), shape);
            }
        }
        for (name, shape) in [
            ("merger.norm.weight", vec![1152]), ("merger.norm.bias", vec![1152]),
            ("merger.linear_fc1.weight", vec![4608, 4608]), ("merger.linear_fc1.bias", vec![4608]),
            ("merger.linear_fc2.weight", vec![width, 4608]), ("merger.linear_fc2.bias", vec![width]),
        ] {
            add(name.into(), shape);
        }
        let bytes = serde_json::to_vec(&header).unwrap();
        let mut f = std::fs::File::create(dir.path().join("vision.safetensors")).unwrap();
        f.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&bytes).unwrap();
        f.set_len(8 + bytes.len() as u64 + end).unwrap();
        let mut map = serde_json::Map::new();
        for name in header.keys() {
            map.insert(name.clone(), serde_json::json!("vision.safetensors"));
        }
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map": map})).unwrap(),
        ).unwrap();

        let (spec, got_width) = validated_tower_spec(dir.path(), Qwen4Architecture::Moe, MediaMode::Auto)
            .unwrap()
            .expect("bundled Moe vision tower");
        assert_eq!((spec.native.output_width as usize, got_width), (2048, 2048));

        let err = validated_tower_spec(dir.path(), Qwen4Architecture::FlashNext, MediaMode::Auto)
            .err()
            .expect("arch width mismatch must fail closed");
        let msg = err.to_string();
        assert!(msg.contains("expected 2560"), "unexpected error: {msg}");
    }
    #[test]
    #[ignore = "CPU only, requires both Qwen FP8 snapshots and a vision-enabled native library"]
    fn installed_qwen_towers_match_planner_and_native_ledger() -> Result<()> {
        use cuteafd_loader_qwen4::{families::qwen4::config::Qwen4Architecture::FlashNext, families::qwen4::config::Qwen4Architecture::Moe};
        let library = std::path::PathBuf::from(std::env::var("CUTEAFD_NATIVE_LIB")?);
        for (arch, key) in [(FlashNext, "CUTEAFD_QWEN4_FLASH_TEST_SNAPSHOT"), (Moe, "CUTEAFD_QWEN4_MOE_FP8_SNAPSHOT")] {
            let root = std::path::PathBuf::from(std::env::var(key)?);
            let (spec, width) = validated_tower_spec(&root, arch, MediaMode::Auto)?.context("missing Qwen tower")?;
            let ledger = cuteafd_ffi::vision::NativeVision::required(&library, &spec.native)?;
            let (weights, scratch) = tower_bytes(&spec.native, ledger)?;
            println!("{arch:?} width={width} depth={} weights={weights} scratch={scratch}", spec.native.depth);
            assert_eq!(ledger.device_allocations, 0);
            assert_eq!(spec.native.depth, 27);
            let mut short = ledger;
            short.scratch -= 1;
            assert!(tower_bytes(&spec.native, short).is_err());
            let mut shifted = ledger;
            shifted.weights += 1;
            shifted.scratch -= 1;
            assert_eq!(shifted.total_bytes(), ledger.total_bytes());
            assert!(tower_bytes(&spec.native, shifted).is_err());
        }
        Ok(())
    }

    #[test]
    fn official_qwen_prompt_rebuilds_rotary_metadata_from_native_ids_not_keys() {
        let config = serde_json::json!({"vision_config": {"spatial_merge_size": 2},
            "image_token_id": 248056, "vision_start_token_id": 248053, "vision_end_token_id": 248054});
        let (prompt, media, jobs) = prepare(request(vec![image()]), vec![10,248053,248056,248054,20],
            &config, 248320, 2560, 32).unwrap();
        let rope = rope_positions(&prompt.tokens, &prompt.job, &media, &config).unwrap();
        assert_eq!(prompt.tokens, [10,248053,248056,248056,248056,248056,248054,20]);
        assert_eq!(rope.at(5).unwrap(), [2,3,3]);
        assert_eq!(rope.at(6).unwrap(), [4;3]);
        assert_eq!(rope.at(8).unwrap(), [6;3]);
        assert_eq!(jobs[0].feature_bytes().unwrap(), 4*2560*2);
        assert_eq!(rope, rope_positions(&prompt.tokens, &prompt.job, &media, &config).unwrap());
        assert!(rope_positions(prompt.keys.tokens(), &prompt.job, &media, &config).is_err());
    }
    #[test]
    fn expanded_image_ids_and_prefix_hints_are_separate() {
        let (prompt, media, jobs) = prepare(request(vec![image()]), vec![1, 4, 5, 6, 2],
            &config(), 32, 2, 16).unwrap();
        assert_eq!(prompt.tokens, [1, 4, 5, 5, 5, 5, 6, 2]);
        assert_eq!(&prompt.keys.tokens()[..2], &[1, 4]);
        assert!(prompt.keys.tokens()[2..6].iter().all(|t| t & (1 << 31) != 0));
        assert_eq!(media.spans()[0].start, 2);
        assert_eq!(media.spans()[0].len, 4);
        assert!(!media.ready(0, 8));
        assert!(media.ready(6, 8));
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].image_input().unwrap().0, [1, 4, 4]);
        assert_eq!(jobs[0].feature_bytes().unwrap(), 16);
    }
    #[test]
    fn generation_probe_echoes_real_expanded_spans_without_sources() {
        let mut job = request(vec![image()]);
        let probe = cuteafd_api::openai::probe::Probe::new(Default::default());
        job.probe = Some(probe.clone());
        prepare(job, vec![1, 4, 5, 6, 2], &config(), 32, 2, 16).unwrap();
        let record = probe.record();
        assert_eq!((record.media[0].start, record.media[0].len, record.media[0].grid), (2, 4, [1, 4, 4]));
        assert_eq!(record.media[0].key, "07".repeat(32));
        assert!(record.media[0].image_url.is_none());
    }
    #[test]
    fn expanded_probe_ids_are_verified_not_expanded_twice() {
        use cuteafd_api::openai::probe::{Probe, ProbeSpec, ProbeMedia, ProbeImageUrl, ProbeFixture};
        let tokens = vec![1, 4, 5, 5, 5, 5, 6, 2];
        let span = ProbeMedia { start: 2, len: 4, kind: "image".into(), key: "07".repeat(32), grid: [1, 4, 4],
            identity: None, input_key: None, fixture: Some(ProbeFixture { path: "chart.png".into(), sha256: "ab".repeat(32) }),
            image_url: Some(ProbeImageUrl { url: "data:image/png;base64,fixture".into(), detail: None }) };
        let run = |span: ProbeMedia, tokens: Vec<u32>| {
            let probe = Probe::new(ProbeSpec { prompt_ids: Some(tokens.clone()), media: vec![span], ..Default::default() });
            let mut job = request(vec![image()]); job.probe = Some(probe.clone());
            prepare(job, tokens, &config(), 32, 2, 16).map(|prepared| (prepared, probe.record()))
        };
        let ((prompt, _, _), record) = run(span.clone(), tokens.clone()).unwrap();
        assert_eq!(prompt.tokens, tokens);
        assert_eq!(record.media[0].fixture, span.fixture);
        assert!(record.media[0].image_url.is_none());
        let mut job = request(vec![image()]);
        job.probe = Some(Probe::new(ProbeSpec { prompt_ids: Some(tokens.clone()), media: vec![span.clone()], ..Default::default() }));
        let Err(long) = prepare(job, tokens.clone(), &config(), 32, 2, 7) else { panic!("8 tokens in 7 rows") };
        let long = long.downcast_ref::<cuteafd_core::PromptTooLong>().unwrap();
        assert_eq!((long.tokens, long.maximum), (8, 6));
        let mut wrong = span.clone(); wrong.key = "08".repeat(32); assert!(run(wrong, tokens.clone()).is_err());
        let mut wrong = span.clone(); wrong.grid = [1, 2, 8]; assert!(run(wrong, tokens.clone()).is_err());
        let mut wrong = tokens.clone(); wrong[3] = 1; assert!(run(span.clone(), wrong).is_err());
        let mut wrong = tokens; wrong[1] = 1; assert!(run(span, wrong).is_err());
        let mut job = request(vec![image()]);
        job.probe = Some(Probe::new(ProbeSpec { prompt_ids: Some(vec![4, 5, 6]), ..Default::default() }));
        assert!(prepare(job, vec![4, 5, 6], &config(), 32, 2, 16).is_err());
    }
    #[test]
    fn text_path_keeps_native_ids_and_rejects_missing_image_rows() {
        let tokens = vec![1, 2, 3];
        let (prompt, media, jobs) = prepare(request(Vec::new()), tokens.clone(), &config(), 32, 2, 16).unwrap();
        assert_eq!(prompt.tokens, tokens);
        assert_eq!(prompt.keys.tokens(), tokens);
        assert!(media.spans().is_empty() && jobs.is_empty());
        assert!(prepare(request(vec![image()]), vec![1, 2], &config(), 32, 2, 16).is_err());
        assert!(prepare(request(vec![image()]), vec![4, 5, 6], &config(), 32, 2, 4).is_err());
        assert!(prepare(request(vec![image()]), vec![4, 5, 6], &serde_json::json!({}), 32, 2, 16).is_err());
    }
}
