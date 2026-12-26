//! Muse Spark serving entry: validated arguments, program preflight, the
//! measured pre-weight inventory and shared admission, then the bring-up:
//! Spark worker admission (the sealed endpoint), every coordinator rank's
//! resident state (and onboarded experts) loaded while the workers admit, the
//! pair's exchange and the Spark link. The shared scheduler then serves the
//! text path over `MuseBackend` (with an optional DFlash2 drafter) behind the OpenAI router with
//! the checkpoint's own chat encoding.
use super::startup;
use crate::shared::inventory::{InventoryPhase, RuntimeInventory};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_muse_spark::{families::muse_spark::core::CoreInventory, families::muse_spark::MuseSparkConfig};
use std::{net::SocketAddr, path::PathBuf, sync::Arc};
use cuteafd_core::memory_layout::ArenaTag;

#[derive(Debug, Clone, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub attention: crate::cli::CoreViewArgs,
    #[arg(long)] pub snapshot: PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")] pub native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")] pub manifest: PathBuf,
    /// The entry coordinator GPU; `--split-device` adds the second of a head-split
    /// pair (attention heads halve), as every family's launcher passes them.
    #[arg(long, default_value_t = 0)] pub device: i32,
    #[arg(long)] pub split_device: Option<i32>,
    /// Bounded decode/verify graph replay; prefill and diagnostics stay eager.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Zero-waste `*d_live_rows` bucketed decode graphs (#649): `auto` buckets
    /// once Muse qualifies, `on` requires them, `off` keeps exact-row graphs.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    /// Spark expert ranks: every expert's intermediate is sliced across them (TP),
    /// each replying per-expert partials the coordinator combines.
    #[arg(long, value_delimiter = ',')] pub peers: Vec<SocketAddr>,
    /// Auto admission grows beyond the selected context floor while memory allows.
    #[arg(long)] pub pool_tokens: Option<u64>,
    /// Served context: auto fits the admitted pool, bounded by the checkpoint maximum; a number pins it.
    #[arg(long = "max-context-tokens", value_parser = crate::shared::context::parse_tokens::<u64>)]
    pub max_context: Option<u64>,
    #[arg(long, default_value = "auto")] pub rtx_expert_layers: cuteafd_loader_placement::placement::Onboard,
    #[arg(long, default_value = "0.0.0.0:8000")] pub listen: String,
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u8).range(1..=64))]
    pub max_sequences: u8,
    /// Per-lane verify-row budget (`auto` = 64; up to 128 on 1 or 2 GPUs).
    #[arg(long, default_value = "auto")]
    pub decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    #[arg(long)] pub model_id: Option<String>,
    #[arg(long, default_value = "auto")] pub vision: cuteafd_loader_plan::plan::MediaMode,
    #[arg(long, default_value = "auto")] pub audio: cuteafd_loader_plan::plan::MediaMode,
    #[arg(long, value_delimiter = ',')] pub vision_peers: Vec<SocketAddr>,
    #[arg(long, requires = "vision_peers")] pub encoder_plan_hash: Option<String>,
    #[arg(long, requires = "vision_peers")] pub encoder_revision: Option<String>,
    #[arg(long, value_delimiter = ',')] pub audio_peers: Vec<SocketAddr>,
    #[arg(long, requires = "audio_peers")] pub audio_encoder_plan_hash: Option<String>,
    #[arg(long, requires = "audio_peers")] pub audio_encoder_revision: Option<String>,
    #[arg(long, value_parser = crate::shared::prefix::parse_bytes)] pub media_cache_bytes: Option<u64>,
    /// Opt in to a DFlash2 drafter snapshot (RadixArk/Muse-Spark-Open-DFlash2); it runs
    /// beside the target head and reads the target's exact head (softcap and multiplier).
    #[arg(long)] pub draft: Option<PathBuf>,
    /// Split DFlash attention/FFN across the active RTX pair; opt-in until qualified.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub tp2_dflash: bool,
    /// Fixed draft depth; absent lets the shared policy choose up to the drafter's block.
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    /// Target full-attention page record (`GQA_KV_CACHE`, default `i8`).
    #[arg(long = "gqa-kv-cache", default_value = "i8", value_parser = parse_target_kv)]
    pub kv_cache: cuteafd_core::GqaRowServingLayout,
    /// Sliding target ring. A direct legacy command that names only the full
    /// format retains its old uniform record on both layer kinds.
    #[arg(long)]
    pub swa_kv_cache: Option<cuteafd_core::KvPrecision>,
    /// `DRAFT_KV_CACHE`: the drafter's ring storage (independent of weight precision).
    #[arg(long, default_value = "fp8", value_parser = parse_draft_kv)]
    pub draft_kv_cache: cuteafd_core::WindowedPlaneKvLayout,
    /// Prefill unit rows, at most 4096; unset follows the shared wave policy.
    #[arg(long)] pub prefill_rows: Option<usize>,
    #[arg(long, default_value = "unrestricted")]
    pub prefill_packing: crate::shared::prefill_packing::PackingMode,
    /// Prefill units in flight on the one Spark transport; unset follows the shared policy.
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub prefill_waves: Option<u8>,
    /// Spark expert partial replies: a request contributing at most this many rows to a
    /// step replies BF16, wider segments NVFP4 (the shared EXL3 worker's reply cutoff).
    /// Must cover the widest verify step; the default keeps decode and verify lossless.
    #[arg(long, default_value_t = cuteafd_loader_muse_spark::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS)]
    pub expert_partial_bf16_max_rows: usize,
    #[command(flatten)] pub prefix: crate::shared::prefix::PrefixArgs,
    #[command(flatten)] pub loop_abort: crate::shared::loop_abort::LoopAbortArgs,
    #[command(flatten)] pub decode_share: crate::shared::prefill_share::DecodeShareArgs,
    #[command(flatten)] pub token_io: crate::shared::token_io::TokenIoArgs,
    #[command(flatten)] pub api: crate::shared::api::ApiArgs,
}

fn parse_draft_kv(value: &str) -> Result<cuteafd_core::WindowedPlaneKvLayout, cuteafd_core::KvFormatError> {
    cuteafd_core::require_p3c_kv_serving("muse_spark", &Default::default(), Some(value))?;
    value.parse()
}

/// Every GQA value, the BMS pages (`i4m`, `i8:i4m`) included; [`ServeArgs::kv_formats`] refuses
/// the RHT-128 ones and the program gate refuses a BMS value this build cannot serve.
fn parse_target_kv(value: &str) -> Result<cuteafd_core::GqaRowServingLayout, cuteafd_core::KvFormatError> {
    use cuteafd_core::PhysicalKvLayout;
    let format = value.parse()?;
    cuteafd_core::GqaRowServingLayout::resolve_with_bms(format)
}

impl ServeArgs {
    /// The coordinator GPUs in rank order.
    pub(super) fn devices(&self) -> Vec<i32> { std::iter::once(self.device).chain(self.split_device).collect() }

    pub(super) fn prefill(&self) -> Result<cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan> {
        use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
        let plan = prefill_shape(self.peers.len(), cuteafd_loader_plan::plan::Family::prefill_limits(
            &cuteafd_loader_muse_spark::plan::families::muse_spark::MUSE_SPARK), PrefillOverrides {
            unit_rows: self.prefill_rows.map(|rows| rows as u64),
            waves: self.prefill_waves.map(u64::from), span_rows: None, reserve_rows: None,
        })?;
        cuteafd_bench::context::ResolvedSettings::prefill(plan).publish();
        Ok(plan)
    }

    pub(super) fn resolved_decode_rows(&self) -> Result<u32> {
        let rows = cuteafd_loader_plan::plan::resolve_decode_rows(
            "muse_spark",
            cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                requested: self.decode_rows.as_option(),
                concurrency: u64::from(self.max_sequences),
                decode_lanes: 1,
                rtx_gpus: self.devices().len(),
                draft_length: self.draft_length.draft_length.map(|n| n as u32),
            },
        )?;
        Ok(rows)
    }

    fn kv_formats(&self) -> Result<cuteafd_loader_muse_spark::families::muse_spark::cache::MuseKvFormats> {
        use cuteafd_core::PhysicalKvLayout;
        use cuteafd_loader_muse_spark::families::muse_spark::cache::MuseKvFormats;
        let sliding = self.swa_kv_cache.or_else(|| self.kv_cache.legacy().map(|layout| layout.format().k));
        Ok(MuseKvFormats::resolve(MuseKvFormats::DEFAULT, Some(self.kv_cache.format()), sliding)?)
    }

    pub(super) fn validate(&self) -> Result<()> {
        self.kv_formats()?;
        cuteafd_core::require_p3c_kv_serving("muse_spark", &Default::default(), Some(self.draft_kv_cache.label()))?;
        cuteafd_core::concurrency::validate("muse_spark", u64::from(self.max_sequences))?;
        let devices = self.devices();
        ensure!(!self.tp2_dflash || (devices.len() == 2 && self.draft.is_some()),
            "Muse TP2 DFlash requires --split-device and --draft");
        cuteafd_loader_muse_spark::placement::families::muse_spark::executor(devices.len())?;
        self.resolved_decode_rows()?;
        ensure!(devices.iter().all(|&device| device >= 0)
            && devices.iter().collect::<std::collections::HashSet<_>>().len() == devices.len(),
            "Muse Spark coordinator devices must be distinct");
        let distinct = self.peers.iter().collect::<std::collections::HashSet<_>>().len();
        // Every Spark world the shared package range data gives the checkpoint's width.
        let worlds = cuteafd_loader_placement::plan::experts_core::spark_worlds(cuteafd_loader_muse_spark::plan::families::muse_spark::PACKAGE, 4096);
        ensure!((self.peers.is_empty() || worlds.contains(&self.peers.len())) && distinct == self.peers.len(),
            "Muse Spark serves its EXL3 TP experts on {worlds:?} distinct Spark endpoints, not {}", self.peers.len());
        ensure!(self.max_context.is_none_or(|context| context == 0 || (1..=1 << 20).contains(&context)),
            "Muse Spark context exceeds the checkpoint's 1M extent");
        self.prefill()?;
        for (name, mode, peers, hash, revision) in [
            ("vision", self.vision, &self.vision_peers, &self.encoder_plan_hash, &self.encoder_revision),
            ("audio", self.audio, &self.audio_peers, &self.audio_encoder_plan_hash, &self.audio_encoder_revision),
        ] {
            use cuteafd_loader_plan::plan::MediaMode;
            let remote = !peers.is_empty();
            ensure!(!remote || matches!(mode, MediaMode::Auto | MediaMode::Spark(_)),
                "Muse {name} encoder peers require auto or Spark placement");
            ensure!(!matches!(mode, MediaMode::Spark(_)) || remote,
                "Muse Spark {name} requires planner-resolved encoder peers");
            ensure!(remote == hash.is_some() && remote == revision.is_some(),
                "Muse {name} encoder peers, plan hash and revision must be supplied together");
            ensure!(peers.len() <= 8 && peers.iter().collect::<std::collections::HashSet<_>>().len() == peers.len(),
                "Muse {name} encoder peers must be distinct and at most eight");
            if let Some(hash) = hash { crate::shared::vision::worker::parse_plan_hash(hash)?; }
            ensure!(revision.as_ref().is_none_or(|revision| !revision.trim().is_empty()),
                "Muse {name} encoder revision cannot be empty");
        }
        ensure!(self.audio_peers.len() <= 1, "Muse audio admits one encoder owner");
        // Admission uses the cutoff to bound each decode/verify segment, so it
        // must cover the widest step even when a phase encoding is explicit.
        cuteafd_loader_muse_spark::families::muse_spark::replies::Cutoff::new(self.expert_partial_bf16_max_rows,
            cuteafd_loader_muse_spark::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS)?;
        ensure!(self.prefix.prefix_partial == crate::shared::prefix::Toggle::Off,
            "Muse Spark serving requires exact prefix frontiers");
        Ok(())
    }
}

/// Bring the engine up and hand `run` the backend and its admitted sequences.
pub(super) fn with_backend<T>(args: &ServeArgs, run: impl FnOnce(&super::backend::MuseBackend<'_, '_>, usize, super::media::Ready) -> Result<T>)
    -> Result<T> {
    ensure!(args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Gpu,
        "Muse Spark keeps its embedding on the entry GPU");
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::MUSE_SPARK)
        .map_err(|_| anyhow::anyhow!("Muse Spark serving needs an isolated process"))?;
    let view = args.attention.selected_view.clone().map(Ok)
        .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    args.attention.validate_view(&view)?;
    let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_muse_spark::FAMILIES, &view, false, false)?;
    let cfg = MuseSparkConfig::from_hf(&checkpoint.config)?;
    cfg.release_geometry()?;
    let decode_rows = args.resolved_decode_rows()?;
    cuteafd_bench::context::set_family(cfg.family_id());
    cuteafd_bench::context::set_resolved("decode-rows", &decode_rows.to_string());
    let formats = args.kv_formats()?;
    cuteafd_bench::context::set_resolved("gqa-kv-cache", formats.full.label());
    cuteafd_bench::context::set_resolved("swa-kv-cache", formats.sliding.label());
    crate::cli::publish_core_view(&view);
    let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
    let device_ids = args.devices();
    let gpus = device_ids.len();
    let manifest = startup::preflight_with_formats(&args.manifest, gpus, formats.full, formats.sliding)?;
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&view, cuteafd_loader_muse_spark::FAMILIES)?;
    // SAFETY: every native owner drops on this worker before the library.
    let library = Arc::new(unsafe { cuteafd_ffi::NativeLibrary::load(&args.native_lib)? });
    let devices = device_ids.iter().map(|&id| crate::shared::memory::device::Device { library: &library, id })
        .collect::<Vec<_>>();
    let programs = devices.iter().map(|device| device.run(|| library.programs()?.with_manifest(&args.manifest)))
        .collect::<Result<Vec<_>>>()?;
    let native_manifest = if core.native.is_empty() { None } else {
        let specs = programs[0].names().map(|name| programs[0].spec(name)).collect::<Result<Vec<_>>>()?;
        Some(cuteafd_loader_placement::placement::inventory::ProgramsManifest::from_specs(specs.into_iter())?)
    };
    let prefill = args.prefill()?;
    let projections = cuteafd_loader_muse_spark::families::muse_spark::weight_layout::projections_with_manifest(
        &cfg, &core, gpus, prefill.unit_rows as usize, decode_rows as usize, native_manifest.as_ref())?;
    // #1554: every module this rank can run is bound before the measured
    // pre-weight sample. The native manifest is empty on the HQA target, so the
    // projection loop that used to live in the sample closure loaded nothing and
    // the family, rotary, K6 and EXL3 package kernels all arrived afterwards,
    // showing up as unattributed growth at Ready. The native loader caches
    // modules per device: binding here costs no further module memory later and
    // the expert packages stay retained for onboarding.
    let local_package = cuteafd_loader_muse_spark::placement::families::muse_spark::local_package(
        &catalog, &args.manifest, gpus, prefill.unit_rows);
    // A missing package is only fatal when the solve onboards layers; the
    // admission edge below reports it with its own error.
    let package_path = match args.rtx_expert_layers {
        // No onboarding means no expert package: never bind modules the rank cannot launch.
        cuteafd_loader_placement::placement::Onboard::Layers(0) => None,
        _ => local_package.as_ref().ok().map(|(path, _)| path.clone()),
    };
    let (expert_modules, live_probe) = preload_modules(&devices, &programs, &projections, prefill.unit_rows,
        package_path.as_deref(), formats.full, formats.sliding, decode_rows as usize)?;
    let inventory = RuntimeInventory::measure(&library, &device_ids, InventoryPhase::PreWeight,
        |_| Ok(()))?;
    crate::shared::inventory::startup_probe(&library, &device_ids, "muse-preweight", Default::default())?;
    let (host_total, host_available) = cuteafd_loader_io::formats::mapped_preload::host_memory()?;
    // The census admission charges: the mode the engine will run, resolved on the
    // package's live twins and route edges (`on` that cannot bucket fails here,
    // before any weight loads; `auto` that will fall back charges exact rows, #693).
    let graph_buckets = super::live_rows::admitted_buckets(args.decode_graph_buckets, args.decode_graphs,
        decode_rows as usize, formats.full, gpus, &live_probe)?;
    let host = cuteafd_loader_muse_spark::placement::families::muse_spark::HostInput {
        total: host_total, available: host_available, reserve: args.prefix.host_cache_headroom_bytes,
        prefix_bytes: match args.prefix.host_cache_bytes {
            crate::shared::prefix::budget::HostBudget::Auto => None,
            crate::shared::prefix::budget::HostBudget::Bytes(bytes) => Some(bytes) },
        prefix_entries: args.prefix.prefix_cache_entries as u64, media_bytes: args.media_cache_bytes,
        device_sampling: args.token_io.token_select == crate::shared::token_io::SelectPlacement::Device };
    let cache = cuteafd_loader_muse_spark::families::muse_spark::cache::MuseCacheLayout::with_formats(
        &cfg, gpus, formats.full, formats.sliding)?;
    let host_active = host.quotas_for_layout(
        &cfg,
        args.max_context.filter(|&tokens| tokens > 0).unwrap_or(cfg.max_position as u64),
        u64::from(args.max_sequences),
        &cache,
    ).map_err(anyhow::Error::msg)?.prefix_bytes > 0;
    let built = startup::admit(startup::Options { decode_graphs: args.decode_graphs, graph_buckets, full_format: formats.full, sliding_format: formats.sliding, host, cfg: &cfg, core: &core, catalog: &catalog,
        manifest: &manifest, projections,
        measured: inventory.gpus.iter().map(|sample| startup::Measured { total_bytes: sample.total_bytes,
            free_bytes: sample.free_bytes, untracked_bytes: sample.context_bytes }).collect(),
        headroom_bytes: cuteafd_loader_placement::placement::reserve::gpu("muse_spark"), spark_ranks: args.peers.len(), prefill: args.prefill()?,
         slots: u64::from(args.max_sequences), decode_rows,
        mark_slots: args.prefix.mark_rule_with_host(usize::from(args.max_sequences), host_active)
            .slots(cuteafd_loader_muse_spark::placement::families::muse_spark::total_mark_bytes(&cfg, gpus, formats) as usize) as u64,
        max_context: args.max_context.filter(|&tokens| tokens > 0),
        pool_tokens: args.pool_tokens.filter(|&tokens| tokens > 0), onboard: args.rtx_expert_layers,

        spark_rank_bytes: cuteafd_loader_placement::serving_capacity::spark_memory::runtime_bytes(&args.peers.iter().map(ToString::to_string).collect::<Vec<_>>())?,
        partial_bf16_max_rows: args.expert_partial_bf16_max_rows,
        partial_reply_formats: cuteafd_core::spark_reply::requested(),
        local: cuteafd_loader_muse_spark::placement::families::muse_spark::local_workspace(&catalog,
            Some(&args.manifest), gpus, args.prefill()?.unit_rows)?,
        drafter: args.draft.as_deref().map(|snapshot| -> Result<_> {
            let config: serde_json::Value = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))
                .with_context(|| format!("Muse drafter config {}", snapshot.display()))?)?;
            let head = core.head_outputs(&cfg);
            let head_device = crate::shared::memory::device::Device { library: &library,
                id: *device_ids.last().context("Muse devices")? };
            let sms = head_device.run(|| library.sm_count())?;
            let drafter = cuteafd_loader_muse_spark::placement::families::muse_spark::drafter_inventory(&cfg, &config,
                usize::from(args.max_sequences), usize::from(args.max_sequences), head, sms as u64,
                args.draft_kv_cache)?;
            if args.tp2_dflash {
                let sms = devices.iter().map(|device| device.run(|| library.sm_count()).map(|sms| sms as u64))
                    .collect::<Result<Vec<_>>>()?;
                drafter.with_tp2(snapshot, &sms, args.draft_kv_cache)
            } else { Ok(drafter) }
        }).transpose()?, media: Some(super::media::inventory(&view,
            args.vision, args.audio, args.vision_peers.len().max(1))?) })?;
    tracing::info!(solve_us = built.solve_us, "Muse shared admission solve");
    if let Some(layout) = drafter_report(&built, &device_ids)? {
        crate::shared::draft::report::publish(layout);
    }
    let placement = &built.placement;
    {
        use sha2::{Digest, Sha256};
        let hash = |path: &std::path::Path| -> Result<String> {
            let mut file = std::fs::File::open(path)?;
            let mut digest = Sha256::new();
            std::io::copy(&mut file, &mut digest)?;
            Ok(format!("{:x}", digest.finalize()))
        };
        let policies = (0..gpus).map(|rank|
            cuteafd_loader_muse_spark::serving_capacity::muse_graphs::policy(gpus, placement.onboard_layers, rank, args.decode_graphs,
                graph_buckets)).collect::<Result<Vec<_>, _>>()?;
        cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
            "memory_reconciliation_provenance": {
                "schema_version": 1, "family": "muse_spark",
                "source_commit": cuteafd_core::build_identity().commit(), "source_dirty": cuteafd_core::build_identity().dirty(),
                "toolchain": crate::shared::BUILD_TOOLCHAIN,
                "native_sha256": hash(library.loaded_path())?, "programs_sha256": hash(&args.manifest)?,
                "layout": format!("snapshot/{}; draft/{:?}; ranks/{}; sparks/{}; C{}; pool/{}",
                    args.snapshot.display(), args.draft, gpus, args.peers.len(), args.max_sequences, placement.pool_tokens),
                "devices": inventory.gpus, "spark_world": args.peers.len(),
                "onboard_layers": built.solved.decisions.onboard_layers,
                "prefill": built.solved.decisions.prefill,
                "graph_basis": { "basis": "bytes", "enabled": args.decode_graphs, "buckets": graph_buckets,
                    "reserve_policy": policies }
            }
        }));
    }
    cuteafd_bench::context::ResolvedSettings::placement(placement).publish();
    cuteafd_bench::context::set_resolved("max-context-tokens", &cuteafd_loader_placement::placement::planner::Context::resolve(cfg.max_position as u64, args.max_context).served(placement.pool_tokens).to_string());
    tracing::info!(placement = %placement.summary(), rtx_expert_layers = placement.onboard_layers,
        pool_tokens = placement.pool_tokens, k6_programs = built.projections.iter().map(|r| r.programs.len()).sum::<usize>(),
        "Muse Spark admitted TP experts with coordinator-combined partials");
    let mut media = super::media::Ready::load(args, &view, &library, &built.media, built.host)?;
    let cutoff = cuteafd_loader_muse_spark::families::muse_spark::replies::Cutoff::with_formats(args.expert_partial_bf16_max_rows,
        cuteafd_loader_muse_spark::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS, cuteafd_core::spark_reply::requested())?;
    let sequences = usize::from(args.max_sequences);
    let spark = super::admission::spark_plan(placement, prefill, cutoff, sequences, args.peers.len(), decode_rows)?;
    let admission_plan = crate::shared::placement::SparkAdmission::plan_view(&view,
        cuteafd_core::ExpertGeometry::MUSE_SPARK, Some(&catalog), &spark.working, args.peers.len(),
        spark.model.clone(), None)?;
    let context = cuteafd_loader_placement::placement::planner::Context::resolve(cfg.max_position as u64, args.max_context).served(placement.pool_tokens);
    // The BF16 token embedding on the entry GPU (single residency; rank 1 gathers over
    // peer access), filled in the background while the layers load.
    let name = "model.language_model.embed_tokens.weight";
    let tensor = checkpoint.tensors.iter().find(|tensor| tensor.meta.name == name)
        .with_context(|| format!("Muse checkpoint lacks {name}"))?;
    let source = crate::shared::token_io::EmbedSource::new(&checkpoint.snapshot, &tensor.shard, &tensor.meta,
        cfg.hidden)?;
    // Onboarded layers (experts on the RTXs): the installed coordinator package, each GPU's
    // half (a pair) or whole layer, loaded after the dense weights inside the same admission window.
    let onboarded = placement.layers.iter().enumerate().filter_map(|(layer, assignment)| matches!(assignment.experts,
        cuteafd_loader_placement::placement::ExpertHome::RtxTp2 | cuteafd_loader_placement::placement::ExpertHome::RtxWhole { .. })
        .then_some(layer)).collect::<Vec<_>>();
    let package = if onboarded.is_empty() { None } else { Some(local_package?.0) };
    let program_refs = programs.iter().collect::<Vec<_>>();
    use crate::shared::experts::rtx::{dense, push::{CoordinatorPush, PushPolicy}};
    let policy = PushPolicy::for_snapshot(&args.snapshot)?;
    let prepared = policy.plan(|| {
        let experts = package.as_ref().map(|package| super::onboard::push_plan(&cfg, placement,
            gpus, &onboarded, usize::try_from(prefill.unit_rows)?, package)).transpose()?;
        if admission_plan.coordinator_pushes() {
            let (push, streams, ranks) = CoordinatorPush::prepare_view(&view, Some(&catalog), gpus, experts)?;
            Ok((push, Some((streams, ranks)), args.peers.len()))
        } else {
            Ok((CoordinatorPush::prepare_alone_view(&view, Some(&catalog), gpus, experts)?, None, 0))
        }
    })?;
    let (push, coordinator, push_sparks) = match prepared {
        Some((push, coordinator, sparks)) => (Some(push), coordinator, sparks),
        None => (None, None, 0),
    };
    let admission = admission_plan.start_with(&args.peers, coordinator)?;
    let streams = devices.iter().map(|&device| crate::shared::memory::device::Stream::new(device).map(std::rc::Rc::new))
        .collect::<Result<Vec<_>>>()?;
    let peer = (gpus == 2).then(|| -> Result<_> {
        let sizes = super::peer::slot_sizes(cfg.hidden, cfg.expert_hidden, cfg.topk,
            usize::try_from(prefill.unit_rows)?, !onboarded.is_empty())?;
        super::peer::MusePeer::new(&library, [0, 1].map(|rank|
            crate::shared::peer_split::RankDevice { device: devices[rank].id, stream: streams[rank].raw }),
            sizes, super::peer::decode_peer_bytes_for_rows(cfg.hidden, cfg.expert_hidden, cfg.topk, decode_rows as usize, !onboarded.is_empty())?)
    }).transpose()?;
    // Drop order is part of the prepared bank lifetime: `sealer` is bound
    // after `ranks`, and before return from load no seal has issued. Once
    // moved into the later-declared backend it drops before MuseEngine, whose
    // terminal teardown drains the streams before the earlier rank backings
    // retire their ordered pinned mirrors. Keep ranks/engine alive in this order.
    let (embedding, ranks, local, draft, sealer) = crate::shared::placement::load_while_admitting(Some(admission), || {
        let load = || -> Result<_> {
            let arenas = devices.iter().enumerate().map(|(rank, &device)| {
                let layers = built.layouts.iter().map(|per_rank| &per_rank[rank]).collect::<Vec<_>>();
                crate::shared::memory::weight_arena::DeviceWeightArena::new(device,
                    cuteafd_loader_muse_spark::families::muse_spark::weight_layout::coordinator_arena(
                        rank, gpus, &built.global, &layers)?, ArenaTag::weights("muse/target"))
            }).collect::<Result<Vec<_>>>()?;
            let (embedding, ranks) = devices[0].run(|| crate::shared::token_io::TokenEmbedding::load_with(&library, source.clone(),
                crate::shared::memory::EmbedPlacement::Gpu, || {
                    devices.iter().zip(&programs).enumerate().map(|(rank, (&device, programs))|
                        super::engine::RankResources::load(device, programs, super::engine::RankLoad { cfg: &cfg,
                            checkpoint: &checkpoint, built: &built, placement, rank, stream: streams[rank].raw, slots: sequences as u64, decode_rows: decode_rows as usize, arena: &arenas[rank],
                            unit_rows: usize::try_from(prefill.unit_rows)?, waves: usize::try_from(prefill.waves)?, span_rows: usize::try_from(prefill.span_rows)?, context }))
                        .collect::<Result<Vec<_>>>()
                }, |name, bytes| crate::shared::memory::weight_arena::weight_allocation(
                    devices[0], Some(&arenas[0]), name, bytes, ArenaTag::weights("muse/target"))))?;
            // Admission names the drafter's home; it joins that GPU's dense
            // rank before the one target/expert push group is planned.
            let draft = match (args.draft.as_deref(), &built.drafter) {
                (Some(snapshot), Some(admitted)) => {
                    let home = usize::from(built.draft_home.context("Muse drafter admission names no home")?);
                    Some(super::draft::MuseDraft::load(
                        programs.get(home).context("Muse drafter programs")?, &cfg,
                        ranks.get(home).context("Muse drafter rank")?,
                        streams.get(home).context("Muse drafter stream")?.raw, snapshot, &embedding, admitted,
                        args.draft_kv_cache, if args.tp2_dflash { Some(peer.as_ref().context("Muse TP2 draft peer")?.shared()) }
                            else { None })?)
                }
                (None, None) => None,
                _ => anyhow::bail!("Muse drafter admission differs from --draft"),
            };
            Ok((embedding, ranks, draft))
        };
        let ((embedding, mut ranks, draft), mut records) = if push.is_some() { dense::recording(load)? }
            else { (load()?, dense::Records::default()) };
        records.extend(media.push.records());
        let pushed = match push {
            Some(push) => {
                let summary = records.summary();
                tracing::info!(class2_bytes = summary.0, operands = summary.1, class3_bytes = summary.2,
                    steps = summary.3, largest_step = summary.4, "Muse coordinator dense push records");
                let dense = dense::plan_records(&args.snapshot, records, &devices, push_sparks);
                let (delivered, ()) = push.receive_with(devices.clone(), Some(&catalog), push_sparks,
                    Some(dense), || ());
                policy.committed(delivered)?
            }
            None => None,
        };
        std::mem::take(&mut media.push).commit()?;
        let local = match &package {
            None => {
                ensure!(pushed.as_ref().is_none_or(|ranks| ranks.iter().all(|rank| rank.len() == 0)),
                    "Muse received unselected onboarded experts");
                Vec::new()
            }
            Some(package) => super::onboard::load(&devices, &streams.iter().map(|stream| stream.raw).collect::<Vec<_>>(),
                &program_refs, &cfg, &catalog, package, placement,
                onboarded.clone(), usize::try_from(prefill.unit_rows)?, expert_modules, pushed)?,
        };
        let seal_streams = streams.iter().map(|stream| stream.raw).collect::<Vec<_>>();
        let sealer = super::engine::bind_prepared(&mut ranks, &seal_streams)?;
        Ok((embedding, ranks, local, draft, sealer))
    })?;
    tracing::info!(layers = ?onboarded, gpus = local.len(), "Muse onboarded expert layers loaded");
    let (intake_row_bytes, _) = cuteafd_loader_muse_spark::placement::families::muse_spark::intake(&cfg, prefill, cutoff,
        sequences, args.peers.len())?;
    let mut engine = super::engine::MuseEngine::connect(&library, &cfg, &ranks, streams, args.peers.clone(),
        super::engine::LinkPlan { spark, cutoff, unit_rows: usize::try_from(prefill.unit_rows)?,
            waves: usize::try_from(prefill.waves)?, intake_row_bytes }, peer)?;
    if let Some(draft) = &draft { draft.prepare_workspace()?; }
    tracing::info!(ranks = engine.ranks.len(), peer = engine.peer.is_some(), vocab = embedding.vocab(),
        placement = %placement.summary(), pool_tokens = placement.pool_tokens, "Muse Spark brought up");
    // The admitted context: the pool clamps an automatic one.
    let served_context = usize::try_from(context.min(placement.pool_tokens))?;
    let pages = usize::try_from(placement.pool_tokens)? / super::step::PAGE_ROWS;
    let streams = engine.streams.iter().map(|stream| stream.raw).collect::<Vec<_>>();
    tracing::info!(drafter = ?args.draft, onboarded = onboarded.len(), "Muse Spark drafter");
    let draft_receipts = if crate::shared::inventory::startup_probe_enabled() {
        draft.as_ref().map(|draft| draft.drafter.allocation_receipts(
            cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&device_ids)?, "muse.drafter"))
            .transpose()?.unwrap_or_default()
    } else { Vec::new() };
    let mut backend = super::backend::MuseBackend::new(&cfg, &ranks, streams, &embedding, &mut engine.link,
        engine.peer.as_ref(), usize::try_from(prefill.unit_rows)?, usize::try_from(prefill.waves)?, sequences,
        served_context, pages, local, draft, super::media::Binding::from_view(&view, cfg.vocab_size)?, args.prefill_packing, built.host.prefix_bytes, sealer)?;
    backend.configure_graphs(args.decode_graphs, args.decode_graph_buckets, graph_buckets, placement.onboard_layers)?;
    let weight_census = if crate::shared::inventory::startup_probe_enabled() {
        use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Lifetime, placement::planner::PhaseOrder};
        use crate::shared::memory::receipts::{Census, Inventory};
        let devices = CoordinatorDevices::new(&device_ids)?;
        let mut owners = Inventory::new(devices, "muse.target", Lifetime::RESIDENT,
            cuteafd_core::memory_layout::Category::Weights, "Muse target weights");
        for (rank, resources) in ranks.iter().enumerate() {
            let mut rank_owners = Inventory::new(devices, &format!("muse.target.rank{rank}"), Lifetime::RESIDENT,
                cuteafd_core::memory_layout::Category::Weights, "Muse target weights");
            resources.globals.inventory(&mut rank_owners)?;
            for (layer, weights) in resources.layers.iter().enumerate() {
                weights.inventory(&mut rank_owners, &format!("layers.{layer}"))?;
            }
            owners.receipts.extend(rank_owners.receipts);
        }
        let mut census = Census::default();
        census.owners(owners.receipts);
        for (rank, resources) in ranks.iter().enumerate() {
            let mut kv = Inventory::new(devices, &format!("muse.kv.rank{rank}"), Lifetime::RESIDENT,
                cuteafd_core::memory_layout::Category::Kv, "Muse target KV backing");
            resources.kv.inventory(&mut kv, &cfg, ranks.len())?;
            census.owners(kv.receipts);
            if let Some(bms) = &resources.kv.bms {
                let mut pinned = Inventory::new(devices, &format!("muse.kv_bms.{rank}.seal_upload"), Lifetime::RESIDENT,
                    cuteafd_core::memory_layout::Category::Staging, cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER);
                for (name, dest) in ["prefill", "commit"].into_iter().zip(bms.seal_views()?) {
                    let mirror = resources.device.run(|| library.ordered_h2d_staging_buffer(dest, backend.streams[rank]))?
                        .context("Muse BMS ordered mirror missing in census")?;
                    pinned.pinned(name, mirror)?;
                }
                census.owners(pinned.receipts);
            }
        }
        census.owners(embedding.allocation_receipts(devices, "muse.target.embedding")?);
        census.owners(draft_receipts);
        census.normalize(PhaseOrder::TARGET_THEN_DRAFT)?;
        tracing::info!("Muse startup named census covers target weights, target KV/scales and drafter; other owners remain in native-live records");
        Some(census)
    } else { None };
    crate::shared::inventory::startup_probe(&library, &device_ids, "muse-backend-ready",
        crate::shared::inventory::StartupEvidence { census: weight_census.as_ref(), ..Default::default() })?;
    // Engine teardown may block while joining exchange workers; preserve the
    // original scheduler error before any backend or native owners unwind.
    // Scheduler-owned selection, cache copies and timing live beside the target head.
    ranks.last().context("Muse scheduler head rank")?.device
        .run(|| run(&backend, sequences, media)).inspect_err(log_worker_error)
}

/// Every module family a Muse coordinator rank can run, bound before the
/// measured pre-weight sample (#1554): the required programs, the shared rotary
/// table builder, the K6 and native projection programs, and — when the layout
/// may onboard expert layers — the retained EXL3 package capacities onboarding
/// reuses. The native loader caches modules per device, so these bindings are
/// the process's whole module footprint and none of them reload later. Also
/// returns what a bucketed decode at `decode_rows` lacks and must check on these
/// programs (`live_rows::Probe`), which admission resolves its census on (#693).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn preload_modules<'a>(devices: &[crate::shared::memory::device::Device<'a>],
    programs: &[cuteafd_ffi::programs::Programs<'a>],
    projections: &[cuteafd_loader_muse_spark::families::muse_spark::weight_layout::RankProjections],
    unit_rows: u64, package: Option<&std::path::Path>,
    full: cuteafd_core::GqaRowServingLayout, sliding: cuteafd_core::GqaRowServingLayout, decode_rows: usize)
    -> Result<(Vec<Option<Vec<crate::shared::experts::exl3::execution::Exl3Modules<'a>>>>, super::live_rows::Probe)> {
    use crate::shared::experts::rtx::{exl3::Exl3Tp2, RtxSelectionPolicy};
    let ranks = devices.len();
    ensure!(programs.len() == ranks && projections.len() == ranks, "Muse preload device count");
    let mut probe = super::live_rows::Probe::default();
    for (rank, device) in devices.iter().enumerate() {
        let rank_programs = programs.get(rank).context("Muse preload programs")?;
        let admitted = projections.get(rank).context("Muse preload projections")?;
        probe.merge(device.run(|| {
            super::programs::bind_with_formats(rank_programs, ranks, full, sliding)?;
            if let Some([seal, rows]) = super::programs::bms_seal_names(ranks, full)? {
                rank_programs.bound(&seal, crate::shared::bms_kernels::SEAL_POINTERS)?;
                rank_programs.bound(&rows, crate::shared::bms_kernels::SEAL_FROM_POINTERS)?;
            }
            rank_programs.program(super::programs::ROPE_TABLES, &["cos", "sin"])?;
            let mut probe = super::device::RankPrograms::probe(rank_programs, ranks, full, sliding, decode_rows)?;
            probe.merge(super::core::CorePrograms::preload(rank_programs, *device, admitted, decode_rows)?);
            Ok(probe)
        }).with_context(|| format!("Muse module preload on GPU {}", device.id))?);
    }
    let Some(package) = package else { return Ok((Vec::new(), probe)); };
    let rows = usize::try_from(unit_rows)?;
    devices.iter().map(|device| {
        let modules = if ranks == 2 {
            Exl3Tp2::preload_tp2_modules(*device, package, rows, cuteafd_core::expert_geometry(),
                RtxSelectionPolicy::CanonicalDecode)?
        } else {
            Exl3Tp2::preload_whole_modules(*device, package, rows, cuteafd_core::expert_geometry(),
                RtxSelectionPolicy::CanonicalDecode)?
        };
        Ok(Some(modules))
    }).collect::<Result<_>>().map(|modules| (modules, probe))
}

fn log_worker_error(error: &anyhow::Error) {
    tracing::error!(error = %format_args!("{error:#}"), "Muse Spark worker failed before teardown");
}

fn worker(args: &ServeArgs, receive: &mut tokio::sync::mpsc::Receiver<cuteafd_api::openai::NativeRequest>,
    stats: &Arc<std::sync::Mutex<serde_json::Value>>, eos: Vec<u32>,
    initialized: impl FnOnce(super::media::ApiReady) -> Result<()>) -> Result<()> {
    use crate::shared::qwen::scheduler::{self, Backend as _};
    with_backend(args, |backend, sequences, ready| {
        let super::media::Ready { encoder, image, audio, cache_bytes, prefix, .. } = ready;
        let api = super::media::ApiReady { context: backend.geometry().max_context, image, audio,
            image_health: encoder.health_handle_for(false), audio_health: encoder.health_handle_for(true) };
        let mut media = cuteafd_engine::media::MediaAdmission::new(cuteafd_engine::media::EmbeddingCache::new(cache_bytes),
            encoder, 16);
        let drafts = match &args.draft {
            None => scheduler::Drafts::None,
            Some(snapshot) => scheduler::Drafts::Neural {
                depth: crate::shared::speculation::dflash::DflashConfig::read(snapshot)?.drafts() },
        };
        scheduler::schedule(backend, &args.snapshot, receive, stats, sequences, drafts, args.draft_length, eos,
            args.decode_share, &prefix, args.loop_abort.config(), args.token_io.token_select, &mut media, None,
            crate::shared::gpu_turn::primary_process_gpu_turn(args.split_device.is_some()),
            || {
                crate::shared::inventory::startup_probe(backend.library(), &args.devices(), "muse-scheduler-ready", Default::default())?;
                initialized(api)
            })
    })
}

pub async fn run(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    args.draft_length.report_inactive(args.draft.is_some());
    use cuteafd_api::openai::{chat::muse::MuseEncoding, ModelEncoding, ModelProfile};
    args.validate()?;
    let view = args.attention.selected_view.clone().map(Ok)
        .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    args.attention.validate_view(&view)?;
    args.attention.selected_view = Some(view);
    args.prefix.resolve_entries(usize::from(args.max_sequences));
    let api = args.api.load()?;
    let snapshot = args.snapshot.clone();
    let encoding = Arc::new(MuseEncoding::from_snapshot(&snapshot)?);
    let eos = encoding.tokens().eos.clone();
    let model = args.model_id.clone().or_else(|| snapshot.ancestors().find_map(|path| {
        let name = path.file_name()?.to_str()?.strip_prefix("models--")?;
        let (organization, model) = name.split_once("--")?;
        Some(format!("{organization}/{model}"))
    })).context("Muse Spark requires --model-id for a snapshot without HF identity")?;
    let profile = ModelProfile::new(model, ModelEncoding::Muse(encoding));
    let (queue, mut receive) = tokio::sync::mpsc::channel(
        cuteafd_core::concurrency::queue_depth(u64::from(args.max_sequences)) as usize);
    let stats = Arc::new(std::sync::Mutex::new(serde_json::Value::Null));
    let worker_stats = stats.clone();
    let engine_args = args.clone();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<super::media::ApiReady>>();
    let handle = tokio::task::spawn_blocking(move || {
        let mut ready = Some(ready_tx);
        let result = worker(&engine_args, &mut receive, &worker_stats, eos, |context| {
            if let Some(ready) = ready.take() { let _ = ready.send(Ok(context)); }
            Ok(())
        });
        crate::shared::serve::forward_initialization(result, ready.is_some(), "Muse Spark initialization failed", |error| {
            ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result { Err(error) => error, Ok(_) => unreachable!("sent an error") })
        })
    });
    let ready = ready_rx.await.context("Muse Spark worker exited before readiness")??;
    let limits = args.prefix.reserve.limits(ready.context)?;
    let profile = ready.install(profile)?;
    let hub = crate::shared::console::hub(false, || Ok(crate::shared::console::Layout::new(
        "muse_spark", profile.id.clone(), snapshot.clone())));
    let router = cuteafd_api::openai::router_for_model(queue, limits, stats, std::time::Duration::from_secs(25),
        hub.clone(), api.serve(profile, &snapshot)?);
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    let mut handle = Some(handle);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "muse_spark") => served?,
        _ = crate::shared::api::watch_scheduler(&mut handle) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut handle, "muse_spark").await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    const PEERS: &str = "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4,127.0.0.1:5,127.0.0.1:6";

    #[test]
    fn tp2_dflash_requires_a_drafter_and_two_distinct_devices() -> Result<()> {
        let mut a = args(&["--peers", PEERS])?;
        assert!(!a.tp2_dflash);
        a.tp2_dflash = true;
        assert!(a.validate().is_err());
        a.draft = Some("/draft".into());
        assert!(a.validate().is_err());
        a.split_device = Some(1);
        a.validate()?;
        a.tp2_dflash = false;
        a.split_device = None;
        a.validate()?;
        Ok(())
    }

    #[test]
    fn worker_error_logs_full_chain_before_owner_teardown() {
        use std::sync::Mutex;
        #[derive(Clone)]
        struct Capture(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Capture {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        struct Owner(Capture);
        impl Drop for Owner {
            fn drop(&mut self) {
                let log = String::from_utf8(self.0.0.lock().unwrap().clone()).unwrap();
                assert!(log.contains("ERROR"), "{log}");
                assert!(log.contains("Muse Spark worker failed before teardown"), "{log}");
                assert!(log.contains("draft round: native launch failed"), "{log}");
            }
        }
        let capture = Capture(Arc::new(Mutex::new(Vec::new())));
        let writer = capture.clone();
        let subscriber = tracing_subscriber::fmt().without_time().with_ansi(false)
            .with_writer(move || writer.clone()).finish();
        cuteafd_core::test_tracing::with_default(subscriber, || {
            let _owner = Owner(capture);
            let original = anyhow::anyhow!("native launch failed").context("draft round");
            let address = (&*original) as *const _;
            let result: Result<()> = Err(original);
            let error = result.inspect_err(log_worker_error).unwrap_err();
            assert!(std::ptr::eq(address, &*error));
            assert_eq!(Ok::<_, anyhow::Error>(17).inspect_err(log_worker_error).unwrap(), 17);
        });
    }

    fn args(extra: &[&str]) -> Result<ServeArgs, clap::Error> {
        let mut argv = vec!["cuteafd", "serve-muse", "--snapshot", "/checkpoint", "--native-lib", "/native.so"];
        argv.extend_from_slice(extra);
        let cli = crate::cli::Cli::try_parse_from(argv)?;
        let crate::cli::Commands::ServeMuse(args) = cli.command else { panic!("Muse command") };
        Ok(args)
    }

    #[test]
    fn target_kv_selection_does_not_change_the_drafter() -> Result<()> {
        use cuteafd_core::{GqaRowKvLayout, GqaRowServingLayout, WindowedPlaneKvLayout};
        assert_eq!(args(&[])?.kv_cache, GqaRowServingLayout::I8);
        assert_eq!(args(&[])?.kv_formats()?, cuteafd_loader_muse_spark::families::muse_spark::cache::MuseKvFormats::DEFAULT);
        assert_eq!(args(&[])?.draft_kv_cache, WindowedPlaneKvLayout::Fp8);
        let selected = args(&["--gqa-kv-cache", "fp8"])?;
        assert_eq!(selected.kv_cache, GqaRowKvLayout::Fp8.into());
        assert_eq!(selected.draft_kv_cache, WindowedPlaneKvLayout::Fp8);
        let selected = args(&["--gqa-kv-cache", "fp8:fp8", "--draft-kv-cache", "bf16"])?;
        assert_eq!(selected.kv_cache, GqaRowKvLayout::Fp8.into());
        assert_eq!(selected.draft_kv_cache, WindowedPlaneKvLayout::Bf16);
        let optin = args(&["--gqa-kv-cache", "i8:i4", "--swa-kv-cache", "i8", "--draft-kv-cache", "i8"])?;
        assert_eq!(optin.kv_cache, GqaRowServingLayout::I8I4);
        assert_eq!(optin.kv_formats()?.sliding, GqaRowServingLayout::I8);
        assert_eq!(optin.draft_kv_cache, WindowedPlaneKvLayout::I8);
        for value in ["i8", "i8:i4", "i4"] { assert!(args(&["--gqa-kv-cache", value]).is_ok(), "{value}"); }
        for value in ["int8", "fp8:bf16", "i8:bf16"] { assert!(args(&["--gqa-kv-cache", value]).is_err(), "{value}"); }
        assert!(args(&["--swa-kv-cache", "i4"]).and_then(|a| a.kv_formats().map_err(|e| clap::Error::raw(clap::error::ErrorKind::InvalidValue, e))).is_err());
        for value in ["i4", "bf16:bf16"] { assert!(args(&["--draft-kv-cache", value]).is_err(), "{value}"); }
        // BMS pages: the full layers take i4m / i8:i4m and the rings keep their own value; the
        // RHT-128 values parse and then refuse (64-dim heads); no BMS value reaches the rings.
        for (value, full) in [("i4m", GqaRowServingLayout::I4m), ("i8:i4m", GqaRowServingLayout::I8I4m)] {
            let bms = args(&["--gqa-kv-cache", value])?;
            assert_eq!(bms.kv_cache, full);
            let formats = bms.kv_formats().map_err(|e| clap::Error::raw(clap::error::ErrorKind::InvalidValue, e))?;
            assert_eq!((formats.full, formats.sliding), (full, GqaRowServingLayout::I8));
        }
        for value in ["i4mr", "i8:i4mr"] {
            let error = args(&["--gqa-kv-cache", value])?.kv_formats().unwrap_err();
            assert!(error.downcast_ref::<cuteafd_loader_muse_spark::families::muse_spark::cache::MuseKvError>().is_some_and(|error|
                matches!(error, cuteafd_loader_muse_spark::families::muse_spark::cache::MuseKvError::Rht128(_))), "{error:#}");
        }
        for value in ["i4m", "i4mr"] { assert!(args(&["--swa-kv-cache", value]).is_err(), "{value}"); }
        assert!(args(&["--kv-cache", "fp8"]).is_err());
        Ok(())
    }

    fn trace_tokens(manifest: &serde_json::Value, id: &str, count: usize) -> Result<Vec<u32>> {
        let windows = manifest["windows"].as_array().context("activation trace windows")?;
        let selected = windows.iter().filter(|window| window["id"].as_str() == Some(id)).collect::<Vec<_>>();
        ensure!(selected.len() == 1, "activation trace needs one matching window id: {id}");
        let tokens = selected[0]["tokens"].as_array().context("activation trace tokens")?;
        ensure!(count > 0 && count <= tokens.len(), "activation trace token count exceeds the selected window");
        tokens[..count].iter().map(|value| Ok(u32::try_from(value.as_u64().context("activation trace token id")?)?))
            .collect()
    }

    #[test]
    fn trace_window_selection_is_an_exact_prefix() -> Result<()> {
        let set = serde_json::json!({"windows": [{"id": "a", "tokens": [1,2,3]}, {"id": "b", "tokens": [9,8,7]}]});
        assert_eq!(trace_tokens(&set, "b", 2)?, [9,8]);
        for (id, count) in [("a", 0), ("a", 4), ("missing", 1)] {
            assert!(trace_tokens(&set, id, count).is_err());
        }
        Ok(())
    }



    #[test]
    #[ignore = "requires sealed Muse exports, two RTX GPUs and four real Spark workers"]
    fn live_tp2_one_token_forward_and_selection() -> Result<()> {
        use crate::shared::{qwen::scheduler::Backend as _, token_io::{RowSelect, SelectBatch, SelectPlacement, TokenSelector}};
        let mut args = args(&["--split-device", "1", "--rtx-expert-layers", "0",
            "--pool-tokens", "16384", "--max-context-tokens", "8192", "--max-sequences", "1"])?;
        args.snapshot = std::env::var("CUTEAFD_GOLDEN_SNAPSHOT")?.into();
        args.native_lib = std::env::var("CUTEAFD_NATIVE_LIB")?.into();
        args.manifest = std::env::var("CUTEAFD_PROGRAM_MANIFEST")?.into();
        args.peers = std::env::var("CUTEAFD_GOLDEN_PEERS")?.split(',').map(str::parse)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        ensure!(args.peers.len() == 4, "TP2 forward check uses four Spark workers");
        args.prefix.resolve_entries(1);
        args.validate()?;
        with_backend(&args, |backend, _, _| {
            let library = backend.library();
            ensure!(library.cuda_get_device()? == 1, "Muse scheduler must enter head device 1");
            let (family, mut pool) = backend.prefix_cache(&args.prefix, 1)?;
            let mut request = pool.admit_cold(&family, 1, 2,
                |pages| super::super::prefix::Placement { pages, slot: 0, len: 0, media: None })?.placement;
            let logits = backend.prefill_device(&mut request, &[1], 1, pool.pool())?
                .context("TP2 one-token forward returned no logits")?;
            // Deliberately select and download from the other device. The shared
            // token I/O must follow the logits stream, not this ambient ordinal.
            crate::shared::memory::device::Device { library, id: 0 }.run(|| {
                let mut selector = TokenSelector::new(library, SelectPlacement::Device, logits.vocab, 1)?;
                let batch = SelectBatch { rows: vec![RowSelect { sampling: cuteafd_core::TargetSamplingParams::greedy(),
                    position: 0, mask: None, logprob: false }] };
                let selected = selector.select(&logits, &batch)?.remove(0)?;
                let row = logits.row_host(library, 0)?;
                ensure!(row.iter().all(|v| v.is_finite()), "TP2 forward logits are nonfinite");
                ensure!(selected.token as usize == cuteafd_core::TargetSamplingParams::greedy()
                    .select_token(&row, None, 0)?, "TP2 device/host selection disagrees");
                ensure!(library.cuda_get_device()? == 0, "shared token I/O did not restore caller device");
                println!("TP2 k_split attention/MoE forward + head1 selection from ambient0 passed; token={}", selected.token);
                Ok(())
            })
        })
    }

    #[test]
    #[ignore = "requires sealed Muse exports, full checkpoint and four real Spark workers"]
    fn live_short_prompt_activation_trace() -> Result<()> {
        use crate::shared::qwen::scheduler::Backend as _;
        let window = std::env::var("CUTEAFD_ACTIVATION_TRACE_WINDOW")?;
        let count: usize = std::env::var("CUTEAFD_ACTIVATION_TRACE_TOKENS")?.parse()?;
        let position: usize = std::env::var("CUTEAFD_ACTIVATION_TRACE_POSITION")?.parse()?;
        ensure!(count <= 513 && position < count, "activation trace needs at most 513 tokens and an in-prefix position");
        let cutoff: usize = std::env::var("CUTEAFD_ACTIVATION_TRACE_BF16_MAX_ROWS")
            .unwrap_or_else(|_| "4096".into()).parse()?;
        ensure!(matches!(cutoff, 64 | 4096), "activation trace partial cutoff must be 64 or 4096");
        let scored_split: bool = std::env::var("CUTEAFD_ACTIVATION_TRACE_SCORED_SPLIT")
            .unwrap_or_else(|_| "false".into()).parse()?;
        ensure!(!scored_split || (count == 513 && (1..count - 1).contains(&position)),
            "scored split trace needs legacy513 and a position in its scored continuation");
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(
            std::path::Path::new(&std::env::var("CUTEAFD_GOLDEN_FIXTURES")?).join("windows.json"))?)?;
        ensure!(manifest["family"] == "muse_spark", "activation trace requires Muse's published text set");
        let tokens = trace_tokens(&manifest, &window, count)?;
        let mut args = args(&[])?;
        args.snapshot = std::env::var("CUTEAFD_GOLDEN_SNAPSHOT")?.into();
        args.native_lib = std::env::var("CUTEAFD_NATIVE_LIB")?.into();
        args.manifest = std::env::var("CUTEAFD_PROGRAM_MANIFEST")?.into();
        args.peers = std::env::var("CUTEAFD_GOLDEN_PEERS")?.split(',').map(str::parse)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        ensure!(args.peers.len() == 4, "short Muse trace uses the smallest four-Spark layout");
        args.max_sequences = 1;
        args.expert_partial_bf16_max_rows = cutoff;
        args.prefix.resolve_entries(1);
        args.validate()?;
        with_backend(&args, |backend, _, _| {
            let (family, mut pool) = backend.prefix_cache(&args.prefix, 1)?;
            let mut request = pool.admit_cold(&family, count, count + 1,
                |pages| super::super::prefix::Placement { pages, slot: 0, len: 0, media: None })?.placement;
            if scored_split {
                // Match score_plan: the final token is a target, not a prefill input.
                backend.prefill_device(&mut request, &tokens[..1], 1, pool.pool())?;
                let logits = backend.prefill_device(&mut request, &tokens[1..count - 1], count - 2, pool.pool())?
                    .context("scored split trace returned no logits")?;
                let row = logits.row_host(backend.library(), position - 1)?;
                ensure!(row.iter().all(|value| value.is_finite()), "scored split trace logits are nonfinite");
                let bytes: Vec<_> = row.iter().flat_map(|value| value.to_le_bytes()).collect();
                let directory = std::path::PathBuf::from(std::env::var("CUTEAFD_ACTIVATION_TRACE_DIR")?)
                    .join(format!("position{position}-prefill"));
                crate::shared::activation_trace::write_bytes(&directory, 61, "native_logits.f32", &bytes)?;
            } else {
                backend.prefill_device(&mut request, &tokens, 0, pool.pool())?;
            }
            backend.library().cuda_device_synchronize()?;
            Ok(())
        })
    }

    #[test]
    fn defaults_are_one_entry_gpu_with_automatic_context_and_onboarding() -> Result<()> {
        let defaults = args(&["--peers", PEERS])?;
        defaults.validate()?;
        assert_eq!(defaults.devices(), [0]);
        assert_eq!(args(&["--peers", PEERS, "--split-device", "1"])?.devices(), [0, 1]);
        assert_eq!(defaults.max_context, None);
        assert_eq!(defaults.pool_tokens, None);
        assert_eq!(defaults.rtx_expert_layers, cuteafd_loader_placement::placement::Onboard::Auto);
        assert_eq!(defaults.max_sequences, 16);
        assert!(defaults.decode_graphs);
        assert!(!args(&["--peers", PEERS, "--decode-graphs", "false"])?.decode_graphs);
        use crate::shared::decode_graph::DecodeGraphBuckets;
        assert_eq!(defaults.decode_graph_buckets, DecodeGraphBuckets::Auto);
        for (value, mode) in [("off", DecodeGraphBuckets::Off), ("on", DecodeGraphBuckets::On)] {
            assert_eq!(args(&["--peers", PEERS, "--decode-graph-buckets", value])?.decode_graph_buckets, mode);
        }
        assert_eq!(defaults.vision, cuteafd_loader_plan::plan::MediaMode::Auto);
        assert_eq!(defaults.audio, cuteafd_loader_plan::plan::MediaMode::Auto);
        assert!(defaults.vision_peers.is_empty() && defaults.audio_peers.is_empty());
        assert_eq!(defaults.expert_partial_bf16_max_rows, 64);
        assert_eq!(cuteafd_core::SparkReplyFormat::resolve(None, true), cuteafd_core::SparkReplyFormat::Nvfp4);
        assert!(args(&["--peers", PEERS, "--spark-prefill-reply-format", "fp8"]).is_ok());
        assert!(args(&["--peers", PEERS, "--spark-prefill-reply-format", "bf16"]).is_ok());
        args(&["--peers", PEERS, "--expert-partial-bf16-max-rows", "4096"])?.validate()?;
        let single = args(&["--peers", PEERS, "--device", "1"])?;
        single.validate()?;
        assert_eq!(single.devices(), [1]);
        for peers in ["127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4", PEERS] {
            args(&["--peers", peers])?.validate()?;
        }
        Ok(())
    }

    #[test]
    fn boot_concurrency_resolves_retention_and_names_native_refusals() -> Result<()> {
        for c in [1u8, 4, 16, 17, 32, 64, 65] {
            let mut args = args(&["--peers", PEERS])?;
            args.max_sequences = c;
            if c > 64 {
                let error = args.validate().unwrap_err().to_string();
                assert!(error.contains("muse_spark") && error.contains("decode program capacity 64"));
                continue;
            }
            args.validate()?;
            args.prefix.resolve_entries(usize::from(c));
            assert_eq!(args.prefix.prefix_cache_entries, 20.max((usize::from(c) * 5).div_ceil(4)));
            assert_eq!(cuteafd_core::concurrency::state_slots(u64::from(c)), u64::from(c));
            assert_eq!(cuteafd_core::concurrency::queue_depth(u64::from(c)), u64::from(c));
        }
        assert_eq!(cuteafd_loader_muse_spark::families::muse_spark::lane::HEAD_ROWS, 64);
        Ok(())
    }

    /// Bring-up order: admission seals the Spark endpoint before the coordinator
    /// loads (onboarded experts inside the same window), the link connects
    /// after the load, and the backend serves the shared scheduler with no
    /// drafter and admitted media, with the readiness callback last.


    #[test]
    fn media_peer_identity_is_validated_before_device_access() -> Result<()> {
        let hash = "ab".repeat(32);
        for tower in ["vision", "audio"] {
            let peers = if tower == "vision" { "--vision-peers" } else { "--audio-peers" };
            let hash_arg = if tower == "vision" { "--encoder-plan-hash" } else { "--audio-encoder-plan-hash" };
            let revision = if tower == "vision" { "--encoder-revision" } else { "--audio-encoder-revision" };
            let mode = if tower == "vision" { "--vision" } else { "--audio" };
            let base = ["--peers", PEERS, peers, "127.0.0.1:19442"];
            let complete = [base.as_slice(), &[hash_arg, hash.as_str(), revision, "checkpoint-revision"]].concat();
            args(&complete)?.validate()?;
            args(&[complete.as_slice(), &[mode, "spark:0"]].concat())?.validate()?;
            for invalid in [base.to_vec(),
                [base.as_slice(), &[hash_arg, hash.as_str()]].concat(),
                [base.as_slice(), &[hash_arg, "bad-hash", revision, "revision"]].concat(),
                [base.as_slice(), &[hash_arg, hash.as_str(), revision, ""]].concat(),
                [complete.as_slice(), &[mode, "off"]].concat(),
                [complete.as_slice(), &[mode, "rtx:0"]].concat(),
                vec!["--peers", PEERS, mode, "spark:0"]] {
                assert!(args(&invalid)?.validate().is_err(), "{tower}: {invalid:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn output_limits_use_the_shared_reservation_args() -> Result<()> {
        let defaults = args(&["--peers", PEERS])?;
        assert_eq!(defaults.prefix.reserve.limits(1 << 20)?.output(), 131_072);
        for value in ["0", "-1"] {
            let uncapped = args(&["--peers", PEERS, "--max-output-tokens", value])?;
            assert_eq!(uncapped.prefix.reserve.limits(1 << 20)?.output_for_prompt(1000, usize::MAX)?,
                (1 << 20) - 1000);
        }
        let capped = args(&["--peers", PEERS, "--max-output-tokens", "4096"])?;
        assert_eq!(capped.prefix.reserve.limits(1 << 20)?.output(), 4096);
        assert!(args(&["--peers", PEERS, "--max-output", "4096"]).is_err());
        Ok(())
    }

    #[test]
    fn packing_defaults_to_unrestricted_and_exact_remains_explicit() -> Result<()> {
        use crate::shared::prefill_packing::PackingMode;
        assert_eq!(args(&["--peers", PEERS])?.prefill_packing, PackingMode::Unrestricted);
        assert_eq!(args(&["--peers", PEERS, "--prefill-packing", "exact"])?.prefill_packing, PackingMode::Exact);
        Ok(())
    }

    #[test]
    fn prefill_shape_is_the_planners() -> Result<()> {
        let shape = args(&["--peers", PEERS])?.prefill()?;
        let planned = cuteafd_loader_placement::serving_capacity::prefill_waves::prefill_shape(6,
            cuteafd_loader_plan::plan::Family::prefill_limits(&cuteafd_loader_muse_spark::plan::families::muse_spark::MUSE_SPARK),
            Default::default())?;
        assert_eq!(shape, planned);
        assert_eq!(args(&["--peers", PEERS, "--prefill-waves", "2"])?.prefill()?.waves, 2);
        Ok(())
    }

    #[test]
    fn unsupported_layouts_refuse_before_any_device_access() -> Result<()> {
        args(&[])?.validate()?;
        let nine = (1..=9).map(|n| format!("127.0.0.1:{n}")).collect::<Vec<_>>().join(",");
        // Worlds 5, 7 and 8 come from the shared range data (#941).
        for world in [5, 7, 8] {
            let peers = (1..=world).map(|n| format!("127.0.0.1:{n}")).collect::<Vec<_>>().join(",");
            args(&["--peers", peers.as_str()])?.validate()?;
        }
        for extra in [vec!["--peers", nine.as_str()], vec!["--peers", "127.0.0.1:1,127.0.0.1:1"],
            vec!["--peers", PEERS, "--device", "1", "--split-device", "1"], vec!["--peers", PEERS, "--split-device", "0"],
            vec!["--peers", PEERS, "--max-context-tokens", "1048577"], vec!["--peers", PEERS, "--max-context-tokens", "0"],
            vec!["--peers", PEERS, "--prefill-rows", "4097"], vec!["--peers", PEERS, "--prefix-partial", "on"],
            vec!["--peers", PEERS, "--expert-partial-bf16-max-rows", "8"]] {
            assert!(args(&extra).is_err() || args(&extra)?.validate().is_err(), "{extra:?}");
        }
        assert!(args(&["--peers", PEERS, "--max-sequences", "65"]).is_err());
        Ok(())
    }

    #[test]
    fn decode_rows_defaults_to_64_and_supports_128_on_one_or_two_gpus() -> Result<()> {
        for split in [vec![], vec!["--split-device", "1"]] {
            let mut base = vec!["--peers", PEERS];
            base.extend_from_slice(&split);
            let auto = args(&base)?;
            assert_eq!(auto.resolved_decode_rows()?, 64);
            let mut r128 = base.clone();
            r128.extend_from_slice(&["--decode-rows", "128"]);
            let wide = args(&r128)?;
            wide.validate()?;
            assert_eq!(wide.resolved_decode_rows()?, 128);
            // C1 demand is 1 * (7 + 1) = 8 -> ceiling 64, so 128 is refused.
            let mut c1 = r128.clone();
            c1.extend_from_slice(&["--max-sequences", "1"]);
            assert!(args(&c1)?.validate().is_err());
            // Above 128 is refused.
            let mut r256 = base.clone();
            r256.extend_from_slice(&["--max-sequences", "32", "--decode-rows", "256"]);
            assert!(args(&r256)?.validate().is_err());
        }
        Ok(())
    }
}

pub(super) fn drafter_report(admitted: &cuteafd_loader_muse_spark::placement::families::muse_spark::AdmittedMuse, devices: &[i32])
    -> Result<Option<crate::shared::draft::report::DrafterLayout>> {
    use crate::shared::draft::report::{self, Kind, Placement};
    let Some(draft) = &admitted.drafter else { return Ok(None); };
    let lead = admitted.draft_home.context("Muse admitted draft head absent")?;
    let placement = if draft.tp2.is_empty() { Placement::Whole } else { Placement::Split };
    Ok(Some(report::from_plan(Kind::Dflash2, placement, lead, devices, &admitted.solved,
        |owner| owner.id.starts_with("muse.drafter."))?))
}
