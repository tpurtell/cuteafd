//! Native text serving through the shared scheduler, sampler and exact prefix cache.
use super::{backend::KimiBackend, startup};
use crate::shared::{prefix::PrefixArgs, qwen::scheduler::{self, Backend}};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::{chat::kimi::KimiEncoding, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
use std::{net::SocketAddr, path::PathBuf, sync::{Arc, Mutex}};
use cuteafd_loader_kimi_k3::families::kimi_k3::COMPILED_CONTEXT;

#[derive(Debug, Clone, clap::Args)]
pub struct ServeArgs {
    /// Bounded decode/verify CUDA graph replay; false runs decode eagerly and charges no reserve.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Zero-waste `*d_live_rows` bucketed decode/verify CUDA graphs (`auto`, `on`, or `off`).
    #[arg(long, value_enum, default_value = "auto")]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    #[command(flatten)] pub media: crate::shared::vision::still::Options,
    #[command(flatten)]
    pub attention: crate::cli::CoreViewArgs,
    /// `MLA_KV_CACHE`: the target's MLA latent records (`content[:rope]`; the RoPE key is BF16
    /// unless `:i8` is given). The drafter's format is separate (`--draft-kv-cache`). Integer
    /// records are refused until this build serves them.
    #[arg(long = "mla-kv-cache", default_value = "fp8", value_parser = cuteafd_core::MlaKvLayout::parse_kimi)] pub kv_cache: cuteafd_core::MlaKvLayout,
    #[arg(long)] pub snapshot: PathBuf,
    /// Published EXLR8 v4 manifest name (e.g. `k1p5`) for native EXLR8 Kimi checkpoints.
    #[arg(long, env = "EXLR8_MANIFEST")] pub exlr8_manifest: Option<String>,
    /// Aggregate executed routed-expert selections on each canonical producer GPU.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set,
        num_args = 0..=1, default_missing_value = "true", require_equals = true)]
    pub expert_usage: bool,
    #[arg(skip)] pub expert_usage_reader: cuteafd_core::expert_usage::Reader,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")] pub native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")] pub manifest: PathBuf,
    #[arg(long, default_value_t = 0)] pub device: i32,
    /// Optional distinct physical peer; absent serves the full model on --device.
    #[arg(long)] pub split_device: Option<i32>,
    /// MLA auto uses context on two devices, whole ownership on one; KDA stays head-split on a pair.
    #[arg(long, env = "CUTEAFD_ATTENTION_PLACEMENT", default_value = "auto",
        value_parser = ["auto", "heads", "context", "layers"])]
    pub attention_placement: String,
    #[arg(long, value_delimiter = ',')] pub peers: Vec<SocketAddr>,
    /// Auto admission grows beyond the selected context floor while memory allows.
    #[arg(long)] pub pool_tokens: Option<u64>,
    /// Served context: auto fits the model maximum and admitted pool; a number pins it.
    #[arg(long = "max-context-tokens", value_parser = crate::shared::context::parse_tokens::<usize>)]
    pub max_context: Option<usize>,
    /// RTX expert layers: auto, all (every routed-expert layer of the target
    /// model), or an exact N.
    #[arg(long, default_value = "auto")] pub rtx_expert_layers: cuteafd_loader_placement::placement::OnboardSetting,
    #[arg(long, default_value = "0.0.0.0:8000")] pub listen: String,
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u8).range(1..=64))]
    pub max_sequences: u8,
    #[arg(long)] pub model_id: Option<String>,
    /// Opt in to a checkpoint-native MLA DFlash2 or GQA block dSpark drafter.
    #[arg(long)] pub draft: Option<PathBuf>,
    /// The drafter's own KV format, separate from the target's: bf16 or fp8, and i8 for MLA
    /// DFlash2 rings only once this build serves Kimi's integer records.
    #[arg(long,default_value="fp8",value_parser=super::draft::parse_kv)] pub draft_kv_cache: cuteafd_core::KvPrecision,
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)] pub draft_fp8: bool,
    /// Split the native draft cache and attention over both physical GPUs.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)] pub tp2_dflash: bool,
    /// Fixed draft depth; absent lets the shared policy choose up to the checkpoint width.
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    /// Prefill unit rows, at most 4096; unset follows the shared wave policy.
    /// The lane holds the exact shared shape (8256 rows for three waves).
    #[arg(long)] pub prefill_rows: Option<usize>,
    /// Prefill units in flight on one transport; unset follows the shared six-Spark policy.
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub prefill_waves: Option<u8>,
    /// Pack already queued prompts, or run unknown arithmetic routes alone in exact mode.
    #[arg(long, value_enum, default_value = "unrestricted")]
    pub prefill_packing: crate::shared::prefill_packing::PackingMode,
    /// Maximum decode/verify batch rows admitted for this launch (`auto`, `64`, or `128`).
    #[arg(long, default_value = "auto")]
    pub decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    #[command(flatten)] pub prefix: PrefixArgs,
    #[command(flatten)] pub decode_share: crate::shared::prefill_share::DecodeShareArgs,
    #[command(flatten)] pub loop_abort: crate::shared::loop_abort::LoopAbortArgs,
    #[command(flatten)] pub token_io: crate::shared::token_io::TokenIoArgs,
    #[command(flatten)] pub api: crate::shared::api::ApiArgs,
}

impl ServeArgs {
    /// The drafter of this launch: startup's, and the one its programs are opened for.
    fn draft_options(&self) -> Option<super::draft::Options> {
        self.draft.as_ref().map(|snapshot| super::draft::Options {
            snapshot: snapshot.clone(), fp8: self.draft_fp8, tp2_dflash: self.tp2_dflash, cache_format: self.kv_cache,
            context_window: self.draft_length.draft_context_window, draft_kv_cache: self.draft_kv_cache })
    }

    /// `admitted` is the engine's resolved context extent (the explicit
    /// --max-context-tokens, else the admitted automatic extent).
    fn api_limits(&self, admitted: usize) -> Result<NativeLimits> {
        self.prefix.reserve.limits(self.max_context.filter(|&tokens| tokens > 0).unwrap_or(admitted).min(admitted))
    }

    pub(super) fn prefill(&self) -> Result<cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan> {
        use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
        let plan = prefill_shape(self.peers.len(), cuteafd_loader_plan::plan::Family::prefill_limits(&cuteafd_loader_kimi_k3::plan::families::kimi::KIMI_K3), PrefillOverrides {
            unit_rows: self.prefill_rows.map(|rows| rows as u64),
            waves: self.prefill_waves.map(u64::from), span_rows: None, reserve_rows: None,
        })?;
        cuteafd_bench::context::ResolvedSettings::prefill(plan).publish();
        Ok(plan)
    }

    fn resolved_decode_rows(&self) -> Result<usize> {
        let gpus = 1 + usize::from(self.split_device.is_some());
        let rows = cuteafd_loader_plan::plan::resolve_decode_rows(
            "kimi_k3",
            cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                requested: self.decode_rows.as_option(),
                concurrency: u64::from(self.max_sequences),
                decode_lanes: 1,
                rtx_gpus: gpus,
                draft_length: self.draft_length.draft_length.map(|n| n as u32),
            },
        )?;
        Ok(usize::try_from(rows)?)
    }

    fn validate(&self) -> Result<()> {
        ensure!(!self.tp2_dflash || (self.draft.is_some() && self.split_device.is_some()),
            "Kimi TP2 DFlash requires a drafter and two coordinator devices");
        ensure!(self.device >= 0 && self.split_device.is_none_or(|peer| peer >= 0 && peer != self.device),
            "Kimi serving requires one device or two distinct coordinator devices");
        ensure!(self.peers.len() <= 8 && self.peers.iter().collect::<std::collections::HashSet<_>>().len() == self.peers.len(),
            "Kimi serving accepts at most eight distinct Spark endpoints");
        ensure!(self.max_context.is_none_or(|context| context == 0 || (1..=COMPILED_CONTEXT).contains(&context)),
            "Kimi context exceeds the compiled 1M extent");
        self.prefill()?;
        // Surface the named integer-KV DECODE_ROWS cap before generic concurrency-demand checks.
        if let Some(rows) = self.decode_rows.as_option().filter(|&rows| rows > 64) {
            let formats = self.resolved_kv_formats()?;
            formats.require_qualified_decode_rows(usize::try_from(rows)?)?;
        }
        self.resolved_decode_rows()?;
        ensure!(self.decode_graph_buckets != crate::shared::decode_graph::DecodeGraphBuckets::On || self.decode_graphs,
            "Kimi --decode-graph-buckets on requires --decode-graphs true");
        ensure!(self.prefix.prefix_partial == crate::shared::prefix::Toggle::Off,
            "Kimi serving requires exact prefix frontiers");
        ensure!(matches!(self.token_io.embed_placement, crate::shared::token_io::EmbedPlacement::Gpu),
            "Kimi serving admits GPU token embeddings only");
        Ok(())
    }

    fn resolved_kv_formats(&self) -> Result<cuteafd_loader_kimi_k3::families::kimi_k3::records::KvFormats> {
        use cuteafd_core::{MlaKvFormat, MlaKvLayout, PhysicalKvLayout, ResolvedMlaDrafter, resolve_active_mla_draft_kv};
        use cuteafd_loader_kimi_k3::{families::kimi_k3::records::DraftKv, families::kimi_k3::records::KvFormats};
        if self.draft.is_some() {
            super::kv_programs::formats(self.kv_cache, self.draft_options().as_ref())
        } else {
            // Drafter OFF (no --draft): accept and ignore any supported DRAFT_KV_CACHE.
            let draft_mla = MlaKvLayout::resolve(MlaKvFormat::content(self.draft_kv_cache))?;
            resolve_active_mla_draft_kv("Kimi", draft_mla, ResolvedMlaDrafter::Absent)?;
            KvFormats::new(self.kv_cache, DraftKv::Absent)
        }
    }

    /// Enforce the shared Kimi integer-KV qualified-setup contract before loading native
    /// libraries or weights. BF16 and FP8 launches are unaffected, and when `--draft` is omitted
    /// a supported `--draft-kv-cache` (including `i8`) is accepted and ignored.
    pub fn validate_integer_kv(
        &self,
        checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
        cfg: &cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config,
    ) -> Result<()> {
        use cuteafd_loader_kimi_k3::families::kimi_k3::records::IntegerKvSetup;
        let formats = self.resolved_kv_formats()?;
        if !formats.is_integer() { return Ok(()); }
        let gpus = 1 + usize::from(self.split_device.is_some());
        let requested = cuteafd_loader_placement::placement::attention::parse(&self.attention_placement)
            .map_err(anyhow::Error::msg)?;
        let attention = cuteafd_loader_kimi_k3::families::kimi_k3::resolve_attention(requested, gpus);
        let decode_rows = match self.decode_rows.as_option() {
            Some(rows) if rows > 64 => usize::try_from(rows)?,
            _ => self.resolved_decode_rows()?,
        };
        let has_split_core = if cfg.dsa.is_some() {
            true
        } else if !checkpoint.tensors.is_empty() {
            cuteafd_loader_kimi_k3::plan::families::kimi::core_inventory(checkpoint)?.has_split_core()
        } else if let Some(view) = checkpoint.view.as_ref() {
            cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory::view_has_split_core(view)?
        } else {
            false
        };
        formats.require_qualified_setup(IntegerKvSetup {
            is_k31: cfg.dsa.is_some(),
            has_split_core,
            gpus,
            attention,
            decode_rows,
        })
    }
}

fn load_target<'a, const RANKS: usize>(args: &ServeArgs,
    library: &'a Arc<cuteafd_ffi::NativeLibrary>, opened: &'a super::kv_programs::Opened<'a>,
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    cfg: &cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config, devices: [i32; RANKS],
    slots: usize, marks: usize, prefill: cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan)
    -> Result<startup::Loaded<'a>> {
    startup::load_opened(library, opened, checkpoint, cfg, cfg,
        startup_options(args, cfg, devices, slots, marks, prefill)?)
}

pub(super) fn startup_options<'a, const RANKS: usize>(args: &'a ServeArgs,
    cfg: &cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config, devices: [i32; RANKS],
    slots: usize, marks: usize, prefill: cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan)
    -> Result<startup::Options<'a, RANKS>> {
    let draft = args.draft_options();
    Ok(startup::Options { token_select: args.token_io.token_select, media: Some(&args.media), role: startup::Role::Serve,
        expert_usage: args.expert_usage, expert_usage_reader: args.expert_usage_reader.clone(),
        cache_format: args.kv_cache, devices, native_lib: &args.native_lib, manifest: &args.manifest,
        attention: cuteafd_loader_placement::placement::attention::parse(&args.attention_placement).map_err(anyhow::Error::msg)?,
        peers: args.peers.clone(), rtx_expert_layers: args.rtx_expert_layers,
        rows: usize::try_from(prefill.span_rows)?, waves: usize::try_from(prefill.waves)?,
        prefill_rows: Some(usize::try_from(prefill.unit_rows)?), slots, marks,
        max_context: args.max_context.filter(|&tokens| tokens > 0).unwrap_or(cfg.max_position),
        context: cuteafd_loader_placement::placement::planner::Context::resolve(cfg.max_position as u64, args.max_context.map(|n| n as u64)),
        pool_tokens: args.pool_tokens.filter(|&tokens| tokens > 0),
        // A selection dump reads back inside the step: serve without startup graphs.
        graphs: crate::shared::selection_dump::shared("kimi_k3")?.is_none(),
        decode_graphs: args.decode_graphs,
        decode_graph_buckets: args.decode_graph_buckets,
        ffn_mode: cuteafd_ffi::KimiFfnMode::default(), hosted_layers: None, draft, verify_rows: 0,
        decode_rows: args.resolved_decode_rows()?, prefix: Some(&args.prefix),
        #[cfg(test)] prove_serve_admission: false,
    })
}

pub async fn run(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    args.draft_length.report_inactive(args.draft.is_some());
    cuteafd_core::concurrency::validate("kimi_k3", args.max_sequences as u64)?;
    args.prefix.resolve_entries(args.max_sequences as usize);
    args.validate()?;
    let api = args.api.load()?;
    let encoding = Arc::new(KimiEncoding::from_snapshot(&args.snapshot)?);
    let eos = encoding.eos_token_ids();
    let model = args.model_id.clone().or_else(|| args.snapshot.ancestors().find_map(|path| {
        let name = path.file_name()?.to_str()?.strip_prefix("models--")?;
        let (organization, model) = name.split_once("--")?;
        Some(format!("{organization}/{model}"))
    })).context("Kimi serving requires --model-id for a snapshot without HF identity")?;
    let mut profile = ModelProfile::new(model, ModelEncoding::Kimi(encoding));
    profile.expert_usage = args.expert_usage_reader.clone();

    let (queue, mut receive) = tokio::sync::mpsc::channel::<NativeRequest>(cuteafd_core::concurrency::queue_depth(args.max_sequences as u64) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let worker_stats = stats.clone();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<(usize,Option<Arc<cuteafd_api::openai::media::MediaPreparer>>,Option<Arc<std::sync::atomic::AtomicBool>>)>>();
    let worker_args = args.clone();
    let worker = tokio::task::spawn_blocking(move || -> Result<()> {
        let mut ready = Some(ready_tx);
        let result = (|| -> Result<()> {
            cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::KIMI_K3)
                .map_err(|_| anyhow::anyhow!("Kimi serving needs an isolated process"))?;
            let view = worker_args.attention.selected_view.clone().map(Ok)
                .unwrap_or_else(|| worker_args.attention.select_with_manifest(
                    &worker_args.snapshot, worker_args.exlr8_manifest.as_deref()))?;
            worker_args.attention.validate_view(&view)?;
            let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_kimi_k3::FAMILIES, &view, false, false)?;
            let cfg = cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config::from_hf(&checkpoint.config)?;
            cfg.release_geometry()?;
            worker_args.validate_integer_kv(&checkpoint, &cfg)?;
            cuteafd_bench::context::set_family(cfg.family_id());
            let view = checkpoint.view.as_ref()
                .context("Kimi serving requires the immutable selected checkpoint view")?;
            crate::cli::publish_core_view(view);
            let concurrency = usize::from(worker_args.max_sequences);
            let slots = cuteafd_core::concurrency::state_slots(concurrency as u64) as usize;
            let prefill = worker_args.prefill()?;
            let physical_ranks = 1 + usize::from(worker_args.split_device.is_some());
            let mark_bytes = super::state::KdaLayout::for_ranks(&cfg, slots, 1, 1, physical_ranks)?.mark_bytes()
                .checked_mul(physical_ranks).context("Kimi prefix mark extent overflow")?;
            let host_total = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()
                .map_or(u64::MAX, |(total, _)| total);
            let host_geom = cuteafd_core::prefix::HostCacheGeometry {
                unit_rows: 64,
                page_bytes: 1,
                mark_bytes: mark_bytes as u64,
                draft_bytes: 0,
                draft_page_bytes: u64::from(worker_args.draft.is_some()),
            };
            let marks = worker_args.prefix.mark_rule_for_host(concurrency, host_geom, host_total).slots(mark_bytes);
            startup::preflight(&checkpoint, &worker_args.manifest, &worker_args.native_lib)?;
            // SAFETY: every native owner drops on this worker before the library.
            let library = Arc::new(unsafe { cuteafd_ffi::NativeLibrary::load(&worker_args.native_lib)? });
            let opened = super::kv_programs::open(&library, &worker_args.manifest,
                super::kv_programs::formats(worker_args.kv_cache, worker_args.draft_options().as_ref())?)?;
            let loaded = match worker_args.split_device {
                Some(peer) => load_target(&worker_args, &library, &opened, &checkpoint, &cfg,
                    [worker_args.device, peer], slots, marks, prefill)?,
                None => load_target(&worker_args, &library, &opened, &checkpoint, &cfg,
                    [worker_args.device], slots, marks, prefill)?,
            };
            let physical_devices = std::iter::once(worker_args.device).chain(worker_args.split_device).collect::<Vec<_>>();
            crate::shared::memory_report::release_load_staging(&library)?;
            loaded.engine.configure_packing(worker_args.prefill_packing)?;
            let backend = KimiBackend::new(&loaded.engine)?.with_media_enabled(loaded.media.preparer.is_some());
            let image=loaded.media.preparer.clone();let health=loaded.media.encoder.health_handle();
            let mut media=cuteafd_engine::media::MediaAdmission::new(cuteafd_engine::media::EmbeddingCache::new(loaded.media.cache_bytes),loaded.media.encoder,16);
            {
                cuteafd_bench::context::set_resolved("prefill-scoring", "streamed");
            }
            // The shared selector allocates on the calling thread's device and
            // consumes logits on the terminal rank's exact producing stream.
            library.cuda_set_device(worker_args.split_device.unwrap_or(worker_args.device))?;
            scheduler::schedule(&backend, &worker_args.snapshot, &mut receive, &worker_stats, concurrency,
                match loaded.engine.native_draft() {
                    Some(draft) => scheduler::Drafts::Neural {
                        depth: draft.drafts() },
                    None => scheduler::Drafts::None,
                }, worker_args.draft_length, eos, worker_args.decode_share, &worker_args.prefix,
                worker_args.loop_abort.config(), worker_args.token_io.token_select,
                &mut media, None,
                crate::shared::gpu_turn::primary_process_gpu_turn(worker_args.split_device.is_some()), || {
                    loaded.engine.require_live()?;
                    crate::shared::inventory::RuntimeInventory::measure(&library,
                        &physical_devices,
                        crate::shared::inventory::InventoryPhase::PostLoad, |_| Ok(()))?
                        .record("kimi_k3-serving-loaded", &loaded.admission_free);
                    if let Some(ready) = ready.take() {
                        let _ = ready.send(Ok((backend.geometry().max_context,image,health)));
                    }
                    Ok(())
                })
        })();
        crate::shared::serve::forward_initialization(result, ready.is_some(), "Kimi initialization failed", |error| {
            ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result { Err(error) => error, Ok(_) => unreachable!("sent an error") })
        })
    });
    let (compiled_context,image,health) = ready_rx.await.context("Kimi worker exited before readiness")??;
    if let Some(image)=image {profile=profile.with_grouped_vision(image);profile.vision_health=health;}
    let limits = args.api_limits(compiled_context)?;
    tracing::info!(api_max_context = limits.context(), compiled_max_context = compiled_context,
        "Kimi API and compiled context limits");
    let snapshot = args.snapshot.clone();
    let hub = crate::shared::console::hub(false, || Ok(crate::shared::console::Layout::new(
        "kimi_k3", profile.id.clone(), snapshot.clone())));
    let router = cuteafd_api::openai::router_for_model(queue, limits, stats, std::time::Duration::from_secs(25),
        hub.clone(), api.serve(profile, &snapshot)?);
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "kimi_k3") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "kimi_k3").await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn args(extra: &[&str]) -> Result<ServeArgs, clap::Error> {
        let mut argv = vec!["cuteafd", "serve-kimi", "--snapshot", "/checkpoint", "--native-lib", "/native.so"];
        argv.extend_from_slice(extra);
        let cli = crate::cli::Cli::try_parse_from(argv)?;
        let crate::cli::Commands::ServeKimi(args) = cli.command else { panic!("Kimi command") };
        Ok(args)
    }

    /// Serve's start, with programs opened for one choice and options for another.
    #[test]
    fn a_start_needs_the_choice_and_table_its_programs_were_opened_with() -> Result<()> {
        use super::super::kv_programs::{self, tests::{entries, manifest, write}};
        use cuteafd_core::MlaKvLayout;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_kimi_k3::{families::kimi_k3::config::KimiK3Config, families::kimi_k3::records::DraftKv, families::kimi_k3::records::KvFormats};
        let snapshot = tempfile::tempdir()?;
        cuteafd_loader_kimi_k3::plan::testing::write_kimi_snapshot(snapshot.path(), true);
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(snapshot.path())?;
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let formats = |target, draft| KvFormats::new(target, draft).unwrap();
        let (i8, fp8) = (MlaKvLayout::I8, MlaKvLayout::Fp8);
        for (opened_for, target) in [(formats(i8, DraftKv::Absent), fp8), (formats(fp8, DraftKv::Absent), i8),
            (formats(fp8, DraftKv::Absent), MlaKvLayout::Bf16), (formats(i8, DraftKv::Block), i8),
            (formats(i8, DraftKv::Mla(fp8)), i8), (formats(fp8, DraftKv::Mla(i8)), fp8)] {
            let programs = entries(opened_for);
            let fixture = Fixture::build_for_tests()?;
            let library = Arc::new(fixture.load()?);
            fixture.register_programs(&library, &programs)?;
            let path = fixture.directory().join("PROGRAMS.json");
            write(&path, &manifest(&programs));
            fixture.record_program_loads(&library)?;
            let mut args = args(&[])?;
            (args.manifest, args.kv_cache) = (path.clone(), target);
            let opened = kv_programs::open(&library, &path, opened_for)?;
            let error = load_target(&args, &library, &opened, &checkpoint, &cfg, [0], 1, 0, args.prefill()?)
                .err().context("a start with another choice must be refused")?;
            assert!(format!("{error:#}").contains("Kimi programs were opened for"), "{opened_for:?}: {error:#}");
            assert!(fixture.loaded_programs(&library, &programs)?.is_empty(), "a program loaded first");
        }
        // The same choice, but the manifest is changed after its programs were opened.
        let chosen = formats(i8, DraftKv::Absent);
        let programs = entries(chosen);
        let fixture = Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        fixture.register_programs(&library, &programs)?;
        let path = fixture.directory().join("PROGRAMS.json");
        write(&path, &manifest(&programs));
        fixture.record_program_loads(&library)?;
        let mut args = args(&[])?;
        (args.manifest, args.kv_cache) = (path.clone(), i8);
        let opened = kv_programs::open(&library, &path, chosen)?;
        let mut other = manifest(&programs);
        other["families"]["other"]["a"] = 2.into();
        write(&path, &other);
        let error = load_target(&args, &library, &opened, &checkpoint, &cfg, [0], 1, 0, args.prefill()?)
            .err().context("a changed manifest must be refused")?;
        assert!(format!("{error:#}").contains("changed after its Kimi programs were opened"), "{error:#}");
        assert!(fixture.loaded_programs(&library, &programs)?.is_empty(), "a program loaded first");
        Ok(())
    }

    #[test]
    fn expert_usage_off_and_skip_have_no_reader_or_native_owners() -> Result<()> {
        assert!(args(&[])?.expert_usage);
        let off = args(&["--expert-usage=false"])?;
        assert!(!off.expert_usage);
        assert_eq!(off.expert_usage_reader.snapshot()["enabled"], false);
        assert!(args(&["--expert-usage"])?.expert_usage);
        assert!(!off.expert_usage_reader.configure(true, true).map_err(anyhow::Error::msg)?);
        assert!(off.expert_usage_reader.require_enabled().is_err());
        Ok(())
    }

    #[test]
    fn core_view_flags_are_explicit_and_reject_removed_flags() -> Result<()> {
        use cuteafd_loader_placement::plan::checkpoint::CoreView;
        assert_eq!(args(&[])?.attention.mode(), CoreView::Original);
        assert_eq!(args(&["--core-view", "k6-compact"])?.attention.mode(), CoreView::K6Compact);
        assert_eq!(args(&["--core-view", "k8-compact"])?.attention.mode(), CoreView::K8Compact);
        assert_eq!(args(&["--core-view", "fp8-compact"])?.attention.mode(), CoreView::Fp8Compact);
        for flag in ["--compact-attention", "--fp8-compact-attention"] { assert!(args(&[flag]).is_err()); }
        Ok(())
    }

    #[test]
    fn attention_selector_defaults_auto_and_preserves_explicit_modes() -> Result<()> {
        assert_eq!(args(&[])?.attention_placement, "auto");
        for value in ["auto", "heads", "context", "layers"] {
            assert_eq!(args(&["--attention-placement", value])?.attention_placement, value);
        }
        assert!(args(&["--attention-placement", "invalid"]).is_err());
        Ok(())
    }

    #[test]
    fn native_draft_is_opt_in_with_explicit_precision_and_fixed_length() -> Result<()> {
        let defaults = args(&[])?;
        assert!(defaults.draft.is_none());
        assert!(!defaults.draft_fp8);
        assert!(!defaults.tp2_dflash);
        assert!(defaults.draft_length.draft_length.is_none());
        for fp8 in ["false", "true"] {
            let selected = args(&["--draft", "/drafter", "--draft-fp8", fp8, "--draft-length", "7"])?;
            assert_eq!(selected.draft.as_deref(), Some(std::path::Path::new("/drafter")));
            assert_eq!(selected.draft_fp8, fp8 == "true");
            assert_eq!(selected.draft_length.draft_length, Some(7));
        }
        for enabled in ["false", "true"] {
            assert_eq!(args(&["--tp2-dflash", enabled])?.tp2_dflash, enabled == "true");
        }
        assert!(args(&["--tp2-dflash"]).is_err());
        assert!(args(&["--draft-fp8"]).is_err());
        assert!(args(&["--draft-length", "1"]).is_ok());
        for depth in ["0", "invalid"] {
            assert!(args(&["--draft", "/drafter", "--draft-length", depth]).is_err());
        }
        Ok(())
    }

    #[test]
    fn context_draft_validation_requires_drafter_and_physical_peer() -> Result<()> {
        let base = ["--tp2-dflash", "true", "--peers", "127.0.0.1:8001"];
        assert!(args(&base)?.validate().is_err());
        let mut selected = base.to_vec();
        selected.extend(["--draft", "/drafter"]);
        assert!(args(&selected)?.validate().is_err());
        selected.extend(["--split-device", "1"]);
        args(&selected)?.validate()?;
        Ok(())
    }

    #[test]
    fn removed_all_row_launch_option_is_unknown() {
        assert!(args(&["--full-prefill-logits"]).is_err());
    }

    #[test]
    fn queued_packing_defaults_unrestricted_and_accepts_exact() -> Result<()> {
        use crate::shared::prefill_packing::PackingMode;
        assert_eq!(args(&[])?.prefill_packing, PackingMode::Unrestricted);
        assert_eq!(args(&["--prefill-packing", "exact"])?.prefill_packing, PackingMode::Exact);
        assert!(args(&["--prefill-packing", "invalid"]).is_err());
        Ok(())
    }

    #[test]
    fn shared_prefill_policy_matches_planner_and_runtime_admission() -> Result<()> {
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_kimi_k3::families::kimi_k3::allocation;
        use cuteafd_loader_plan::{plan, plan::layout::LayoutOptions, plan::ExpertPlacement, plan::PlanOptions};
        let snapshot = tempfile::tempdir()?;
        testing::write_kimi_snapshot(snapshot.path(), true);
        let plan_input = cuteafd_loader::plan::testing::BudgetedPlanInput::open(snapshot.path())?;
        let peers = "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4,127.0.0.1:5,127.0.0.1:6";
        for (extra, expected) in [
            // Unpinned: the fixed three units of the reserve (TJ 2026-10-28).
            (vec![], (2752, 3, 8256)),
            // Units are the 8192-row reserve divided by k.
            (vec!["--prefill-waves", "2"], (4096, 2, 8192)),
            (vec!["--prefill-rows", "4096", "--prefill-waves", "2"], (4096, 2, 8192)),
            (vec!["--prefill-waves", "3"], (2752, 3, 8256)),
            (vec!["--prefill-waves", "4"], (2048, 4, 8192)),
            (vec!["--prefill-rows", "1024", "--prefill-waves", "2"], (1024, 2, 2048)),
        ] {
            let mut argv = vec!["--peers", peers];
            argv.extend(extra);
            let args = args(&argv)?;
            args.validate()?;
            let shape = args.prefill()?;
            assert_eq!((shape.unit_rows, shape.waves, shape.span_rows), expected);
            assert_eq!(allocation::prefill_shape_with(shape.span_rows as usize, shape.waves as usize,
                Some(shape.unit_rows as usize))?, cuteafd_loader_placement::serving_capacity::PrefillShape {
                    unit_rows: shape.unit_rows, waves: shape.waves });
            let options = PlanOptions { placement: ExpertPlacement::Sparks { ranks: 6 },
                layout: Some(LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                    host_cache_bytes: Some(0), prefill_rows: args.prefill_rows.unwrap_or(0) as u64,
                    prefill_lanes: args.prefill_waves.map_or(0, u64::from), ..Default::default() }),
                ..Default::default() };
            let report = plan_input.plan(&options)?;
            assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
                (Some(shape.unit_rows), Some(shape.waves), Some(shape.span_rows)));
        }
        for extra in [vec!["--prefill-rows", "0"], vec!["--prefill-rows", "2753"],
            vec!["--prefill-rows", "4097"], vec!["--prefill-rows", "4096", "--prefill-waves", "4"]] {
            let mut argv = vec!["--peers", peers];
            argv.extend(extra);
            assert!(args(&argv)?.validate().is_err());
        }
        assert!(args(&["--prefill-lanes", "3"]).is_err(), "removed alias stays removed");
        assert_eq!(args(&["--mla-kv-cache", "i4"])?.kv_cache, cuteafd_core::MlaKvLayout::I4);
        Ok(())
    }

    #[test]
    fn production_defaults_and_preflight_reject_unsupported_geometry() -> Result<()> {
        let peers = "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4,127.0.0.1:5,127.0.0.1:6";
        let defaults = args(&["--peers", peers])?;
        defaults.validate()?;
        // Automatic context is independent of core weight precision.
        assert_eq!(defaults.max_context, None);
        assert_eq!(args(&["--peers", peers, "--max-context-tokens", "auto"])?.max_context, Some(0));
        assert_eq!(args(&["--peers", peers, "--max-context-tokens", "524288"])?.max_context, Some(524_288));
        assert_eq!(defaults.kv_cache, cuteafd_core::MlaKvLayout::Fp8);
        assert_eq!(cuteafd_loader_plan::plan::layout::LayoutOptions::default().mla_kv, defaults.kv_cache);
        assert_eq!(args(&["--peers", peers, "--mla-kv-cache", "bf16"])?.kv_cache, cuteafd_core::MlaKvLayout::Bf16);
        assert_eq!(args(&["--peers", peers, "--mla-kv-cache", "fp8"])?.kv_cache, cuteafd_core::MlaKvLayout::Fp8);
        assert_eq!(args(&["--peers", peers, "--mla-kv-cache", "fp8:bf16"])?.kv_cache, cuteafd_core::MlaKvLayout::Fp8);
        for (value, layout) in [
            ("i8", cuteafd_core::MlaKvLayout::I8),
            ("i8:bf16", cuteafd_core::MlaKvLayout::I8),
            ("i8:i8", cuteafd_core::MlaKvLayout::I8RopeI8),
            ("i4", cuteafd_core::MlaKvLayout::I4),
            ("i4:i8", cuteafd_core::MlaKvLayout::I4RopeI8),
        ] {
            assert_eq!(args(&["--peers", peers, "--mla-kv-cache", value])?.kv_cache, layout, "{value}");
        }
        for value in ["int8", "fp8:i8", "fp8:fp8"] {
            assert!(args(&["--peers", peers, "--mla-kv-cache", value]).is_err(), "{value}");
        }
        assert!(args(&["--peers", peers, "--draft-kv-cache", "fp8:fp8"]).is_err());
        assert!(args(&["--peers", peers, "--kv-cache", "fp8"]).is_err());
        assert_eq!(defaults.rtx_expert_layers, cuteafd_loader_placement::placement::OnboardSetting::Auto);
        assert_eq!(defaults.max_sequences, 16);
        assert!(args(&["--peers", peers, "--native-k6"]).is_err());
        assert_eq!(defaults.pool_tokens, None);
        assert_eq!(defaults.api_limits(524_288)?.context(), 524_288);
        assert_eq!(defaults.api_limits(COMPILED_CONTEXT)?.context(), COMPILED_CONTEXT as u32);
        args(&["--peers", peers, "--max-context-tokens", "1048576"])?.validate()?;
        let limited = args(&["--peers", peers, "--max-context-tokens", "262144"])?;
        limited.validate()?;
        let limits = limited.api_limits(COMPILED_CONTEXT)?;
        assert_eq!(limits.context(), 262144);
        assert_eq!(limits.output_for_prompt(262143, 32768)?, 1);
        assert!(limits.output_for_prompt(262144, 1).is_err());
        assert_eq!(args(&["--peers", peers, "--rtx-expert-layers", "3"])?.rtx_expert_layers,
            cuteafd_loader_placement::placement::OnboardSetting::Layers(3));
        assert_eq!(args(&["--peers", peers, "--rtx-expert-layers", "all"])?.rtx_expert_layers,
            cuteafd_loader_placement::placement::OnboardSetting::All);
        args(&["--peers", peers, "--rtx-expert-layers", "auto"])?.validate()?;
        // The Spark cap is the global --spark-memory-cap, not a serve-kimi flag.
        assert!(args(&["--peers", peers, "--spark-budget-gib", "108"]).is_err());
        args(&[])?.validate()?;
        for extra in [["--split-device", "0"], ["--max-context-tokens", "1048577"],
            ["--embedding-placement", "host"], ["--prefix-partial", "on"]] {
            assert!(args(&["--peers", peers, extra[0], extra[1]]).is_err()
                || args(&["--peers", peers, extra[0], extra[1]])?.validate().is_err());
        }
        for budget in ["0", "auto", "1", "32GiB"] {
            args(&["--peers", peers, "--host-cache-bytes", budget])?.validate()?;
        }
        assert!(args(&["--max-sequences", "129"]).is_err());
        assert!(cuteafd_core::concurrency::validate("kimi_k3", 65).is_err());
        assert!(args(&["--speculator", "mtp"]).is_err());
        assert_eq!(args(&["--peers", peers])?.resolved_decode_rows()?, 64);
        assert_eq!(args(&["--peers", peers, "--decode-rows", "auto"])?.resolved_decode_rows()?, 64);
        assert_eq!(args(&["--peers", peers, "--decode-rows", "128"])?.resolved_decode_rows()?, 128);
        assert_eq!(args(&["--peers", peers, "--split-device", "1", "--decode-rows", "128"])?.resolved_decode_rows()?, 128);
        assert!(args(&["--peers", peers, "--decode-rows", "129"])?.validate().is_err());
        Ok(())
    }

    #[test]
    fn direct_serve_kimi_enforces_shared_integer_kv_refusals_and_preserves_float_kv() -> Result<()> {
        use cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config;
        use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView, plan::Checkpoint};

        let k3_bf16_dir = tempfile::tempdir()?;
        cuteafd_loader_kimi_k3::plan::testing::write_kimi_snapshot(k3_bf16_dir.path(), false);
        let k3_bf16_view = CheckpointView::select(k3_bf16_dir.path(), CoreView::Original)?;
        let k3_bf16_cp = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_kimi_k3::FAMILIES, &k3_bf16_view, false, false)?;
        let k3_cfg = KimiK3Config::from_hf(&k3_bf16_cp.config)?;

        let k3_k6_dir = tempfile::tempdir()?;
        cuteafd_loader_kimi_k3::plan::testing::write_kimi_core_snapshot(k3_k6_dir.path(), false);
        let k3_k6_view = CheckpointView::select(k3_k6_dir.path(), CoreView::Original)?;
        let k3_k6_cp = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_kimi_k3::FAMILIES, &k3_k6_view, false, false)?;

        let k31_dir = tempfile::tempdir()?;
        let mut k31_json = cuteafd_loader_placement::plan::testing::kimi_k3_config();
        k31_json["model_type"] = serde_json::json!("kimi_k31");
        k31_json["architectures"] = serde_json::json!(["KimiK31ForConditionalGeneration"]);
        let full_layers = k31_json["text_config"]["linear_attn_config"]["full_attn_layers"].clone();
        k31_json["text_config"]["dsa_config"] = serde_json::json!({
            "dsa_layers": full_layers,
            "index_num_heads": 64,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        });
        std::fs::write(k31_dir.path().join("config.json"), serde_json::to_vec(&k31_json)?)?;
        let k31_view = CheckpointView::select(k31_dir.path(), CoreView::Original)?;
        let k31_cp = Checkpoint { view: Some(k31_view), snapshot: k31_dir.path().to_path_buf(),
            config: k31_json, quantize_config: None, weight_map: Default::default(),
            tensors: vec![], missing_shards: vec![], shard_bytes: 0 };
        let k31_cfg = KimiK3Config::from_hf(&k31_cp.config)?;

        // Minimal DFlash2 drafter config directory for testing --draft + --draft-kv-cache i8.
        let dflash_dir = tempfile::tempdir()?;
        std::fs::write(dflash_dir.path().join("config.json"), serde_json::to_vec(&serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 7168,
            "intermediate_size": 14336,
            "num_hidden_layers": 5,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "rms_norm_eps": 1e-5,
            "vocab_size": 163840,
            "draft_vocab_size": 163840,
            "max_position_embeddings": 1048576,
            "num_target_layers": 93,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "sliding_window": 4096,
            "use_sliding_window": true,
            "is_causal": false,
            "mla_use_output_gate": false,
            "attention_bias": false,
            "hidden_act": "silu",
            "fc_norm": false,
            "rope_parameters": {
                "rope_type": "yarn", "rope_theta": 50000.0, "factor": 32.0,
                "original_max_position_embeddings": 32768, "beta_fast": 32, "beta_slow": 1,
                "mscale": 1.0, "mscale_all_dim": 1.0
            },
            "dflash_config": {
                "attention_mode": "mla",
                "block_size": 8,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [0, 1],
                "mask_token_id": 163592
            }
        }))?)?;
        let dflash_path = dflash_dir.path().to_str().unwrap();
        let dspark_dir = tempfile::tempdir()?;
        std::fs::write(dspark_dir.path().join("config.json"), serde_json::json!({
            "speculators_model_type": "dspark"
        }).to_string())?;
        let dspark_path = dspark_dir.path().to_str().unwrap();

        let peers = "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4,127.0.0.1:5,127.0.0.1:6";

        // Qualified integer setups pass across all 4 target formats, draft i8, and draft_fp8 true|false.
        for kv in ["i8", "i8:i8", "i4", "i4:i8"] {
            args(&["--peers", peers, "--mla-kv-cache", kv])?.validate_integer_kv(&k31_cp, &k31_cfg)?;
            args(&["--peers", peers, "--split-device", "1", "--mla-kv-cache", kv])?.validate_integer_kv(&k31_cp, &k31_cfg)?;
            args(&["--peers", peers, "--split-device", "1", "--attention-placement", "context", "--mla-kv-cache", kv])?
                .validate_integer_kv(&k3_k6_cp, &k3_cfg)?;
            for draft_fp8 in ["true", "false"] {
                args(&["--peers", peers, "--split-device", "1", "--mla-kv-cache", kv,
                    "--draft", dflash_path, "--draft-kv-cache", "i8", "--draft-fp8", draft_fp8])?
                    .validate_integer_kv(&k3_k6_cp, &k3_cfg)?;
            }
        }
        // fp8 target + i8 draft passes on qualified setup with active DFlash2 drafter.
        args(&["--peers", peers, "--split-device", "1", "--mla-kv-cache", "fp8",
            "--draft", dflash_path, "--draft-kv-cache", "i8"])?.validate_integer_kv(&k3_k6_cp, &k3_cfg)?;

        // No --draft (drafter OFF): supported --draft-kv-cache i8 is accepted and ignored on all setups.
        let no_draft_i8 = args(&["--peers", peers, "--split-device", "1", "--decode-rows", "128",
            "--mla-kv-cache", "fp8", "--draft-kv-cache", "i8"])?;
        no_draft_i8.validate()?;
        no_draft_i8.validate_integer_kv(&k3_bf16_cp, &k3_cfg)?;
        // Block dSpark snapshot with --draft-kv-cache i8 refuses mismatched ring format.
        let err = format!("{:#}", args(&["--peers", peers, "--split-device", "1",
            "--mla-kv-cache", "fp8", "--draft", dspark_path, "--draft-kv-cache", "i8"])?
            .validate_integer_kv(&k3_k6_cp, &k3_cfg).unwrap_err());
        assert!(err.contains("block dSpark") && err.contains("DRAFT_KV_CACHE=i8"), "{err}");

        // [NIT 1] --max-sequences 1 --decode-rows 128 --mla-kv-cache i8 surfaces the named integer
        // cap in validate() before generic concurrency-demand checks.
        let err = format!("{:#}", args(&["--peers", peers, "--split-device", "1",
            "--max-sequences", "1", "--decode-rows", "128", "--mla-kv-cache", "i8"])?
            .validate().unwrap_err());
        assert!(err.contains("has not been tested") && err.contains("DECODE_ROWS=128")
            && err.contains("MLA_KV_CACHE=i8"), "{err}");

        // All 4 refusals on target integer formats AND on fp8 target + active DFlash2 i8 draft.
        let kv_vectors: Vec<(Vec<&str>, &str)> = vec![
            (vec!["--mla-kv-cache", "i8"], "MLA_KV_CACHE=i8"),
            (vec!["--mla-kv-cache", "i8:i8"], "MLA_KV_CACHE=i8:i8"),
            (vec!["--mla-kv-cache", "i4"], "MLA_KV_CACHE=i4"),
            (vec!["--mla-kv-cache", "i4:i8"], "MLA_KV_CACHE=i4:i8"),
            (vec!["--mla-kv-cache", "fp8", "--draft", dflash_path, "--draft-kv-cache", "i8"], "DRAFT_KV_CACHE=i8"),
        ];
        for (kv_flags, marker) in &kv_vectors {
            let mut argv = vec!["--peers", peers, "--split-device", "1", "--decode-rows", "128"];
            argv.extend_from_slice(kv_flags);
            let err = format!("{:#}", args(&argv)?.validate_integer_kv(&k31_cp, &k31_cfg).unwrap_err());
            assert!(err.contains("has not been tested") && err.contains("DECODE_ROWS=128") && err.contains(marker), "{err}");

            for placement in ["heads", "layers"] {
                let mut argv = vec!["--peers", peers, "--split-device", "1", "--attention-placement", placement];
                argv.extend_from_slice(kv_flags);
                let err = format!("{:#}", args(&argv)?.validate_integer_kv(&k31_cp, &k31_cfg).unwrap_err());
                assert!(err.contains("has not been tested")
                    && err.contains(&format!("ATTENTION_PLACEMENT={placement}")) && err.contains(marker), "{err}");
            }

            let mut argv = vec!["--peers", peers];
            argv.extend_from_slice(kv_flags);
            let err = format!("{:#}", args(&argv)?.validate_integer_kv(&k3_k6_cp, &k3_cfg).unwrap_err());
            assert!(err.contains("has not been tested") && err.contains("RTX_GPUS=1") && err.contains(marker), "{err}");

            let mut argv = vec!["--peers", peers, "--split-device", "1"];
            argv.extend_from_slice(kv_flags);
            let err = format!("{:#}", args(&argv)?.validate_integer_kv(&k3_bf16_cp, &k3_cfg).unwrap_err());
            assert!(err.contains("has not been tested") && err.contains("original BF16 core") && err.contains(marker), "{err}");
        }

        // Verify env-var channels (`CUTEAFD_ATTENTION_PLACEMENT`, `CUTEAFD_CORE_VIEW`) bind to
        // the exact fields checked by `validate_integer_kv`, so env vars cannot bypass refusals.
        let cmd = <crate::cli::Cli as clap::CommandFactory>::command();
        let serve_cmd = cmd.find_subcommand("serve-kimi").expect("serve-kimi subcommand");
        assert_eq!(serve_cmd.get_arguments().find(|a| a.get_id() == "attention_placement")
            .and_then(|a| a.get_env()).and_then(|s| s.to_str()), Some("CUTEAFD_ATTENTION_PLACEMENT"));
        assert_eq!(serve_cmd.get_arguments().find(|a| a.get_id() == "core_view")
            .and_then(|a| a.get_env()).and_then(|s| s.to_str()), Some("CUTEAFD_CORE_VIEW"));

        // Float KV (fp8 and bf16) allows all 4 setups cleanly.
        for kv in ["fp8", "bf16"] {
            args(&["--peers", peers, "--split-device", "1", "--decode-rows", "128", "--mla-kv-cache", kv])?
                .validate_integer_kv(&k31_cp, &k31_cfg)?;
            for placement in ["heads", "layers"] {
                args(&["--peers", peers, "--split-device", "1", "--attention-placement", placement, "--mla-kv-cache", kv])?
                    .validate_integer_kv(&k31_cp, &k31_cfg)?;
            }
            args(&["--peers", peers, "--mla-kv-cache", kv])?.validate_integer_kv(&k3_k6_cp, &k3_cfg)?;
            args(&["--peers", peers, "--split-device", "1", "--mla-kv-cache", kv])?.validate_integer_kv(&k3_bf16_cp, &k3_cfg)?;
        }
        Ok(())
    }

    #[test]
    fn decode_graph_buckets_defaults_auto_parses_all_modes_and_requires_decode_graphs() -> Result<()> {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        assert_eq!(args(&[])?.decode_graph_buckets, DecodeGraphBuckets::Auto);
        for (value, expected) in [
            ("auto", DecodeGraphBuckets::Auto),
            ("on", DecodeGraphBuckets::On),
            ("off", DecodeGraphBuckets::Off),
        ] {
            let parsed = args(&["--decode-graph-buckets", value])?;
            assert_eq!(parsed.decode_graph_buckets, expected);
            parsed.validate()?;
        }
        assert!(args(&["--decode-graph-buckets", "bogus"]).is_err());
        // `--decode-graph-buckets on` with `--decode-graphs false` fails closed in validate().
        let bad = args(&["--decode-graphs", "false", "--decode-graph-buckets", "on"])?;
        let err = format!("{:#}", bad.validate().unwrap_err());
        assert!(err.contains("--decode-graph-buckets on requires --decode-graphs true"), "{err}");
        // `auto` and `off` are allowed with `--decode-graphs false`.
        for mode in ["auto", "off"] {
            args(&["--decode-graphs", "false", "--decode-graph-buckets", mode])?.validate()?;
        }
        Ok(())
    }
}
