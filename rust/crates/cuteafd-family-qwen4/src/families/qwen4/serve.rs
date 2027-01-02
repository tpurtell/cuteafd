//! OpenAI-compatible API over the Qwen 3.8 Flash Next engine: continuous
//! batching with one prefill per admitted request and one decode-shaped step
//! for every active sequence, verifying native MTP drafts (`--mtp N`) under
//! the shared resource policy. History copies only extend a fully agreeing
//! neural window.
//!
//! Verify-by-replay: a step that verifies drafts runs speculatively (GDN and
//! PLE record each row's replay inputs and keep their state); the accepted
//! rows are then committed in one launch, the placement and n-gram history
//! rewound (K/V records past them are rewritten when those positions come
//! again). With MTP the kept rows' pre-mixer streams wait in the MTP stash
//! for the next cycle's draft step (see `speculate`).
//!
//! Prefix cache (`cuteafd_engine::prefix` over `super::prefix::Qwen4Prefix`):
//! admission restores the deepest retained snapshot whose tokens prefix the
//! prompt (shared units, the copied tail unit, the GDN/PLE state mark; the
//! n-gram history is recomputed from the tokens) and prefills only the rest;
//! a whole-prompt hit takes its first token from the retained logits. The
//! prompt is retained at prompt end (unless it was a whole hit), the
//! conversation at a normal finish (`Turn`; its kept rows are committed to
//! the state first), a prefill whose client left is parked at its last chunk;
//! a decode whose client left is not retained. Drafting hits require canonical
//! MTP history and restore the final pending hidden row with the target mark.
//! `prompt_cache_hit_tokens` reports the restored rows; `/v1/stats` carries
//! the cache's counters.
use super::engine::{Qwen4Engine, DECODE_ROWS};
use super::prefix::Qwen4Prefix;
use super::open;
use crate::shared::{console, experts::cache::{Boundary, Next}, qwen::scheduler::{self, Backend, Drafts}, prefix::HostCopyEngine,
    prefill_share::DecodeShareArgs};
pub use crate::shared::prefix::{PrefixArgs, Toggle};
use cuteafd_ffi::memory_ledger::physical_observation::Scope;
use cuteafd_engine::{media::{EmbeddingCache, MediaAdmission}, prefix::{PrefixCache, PrefixConfig, PrefixFamily}};
use anyhow::{Context, Result};
use cuteafd_api::openai::{chat::{qwen4::QwenEncoding, qwen4_moe::Qwen4MoeEncoding}, ModelEncoding, ModelProfile, NativeRequest};
use cuteafd_loader_qwen4::{families::qwen4::config::Qwen4Architecture, families::qwen4::Qwen4Config};
use std::{path::PathBuf, sync::{Arc, Mutex}, time::Duration};
use tokio::sync::mpsc;

#[derive(Debug, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)]
    pub engine: super::EngineArgs,
    #[arg(long, default_value = "0.0.0.0:8000")]
    pub listen: String,
    /// Active sequences decoding at once; retained snapshots use the prefix budget.
    #[arg(long, default_value_t = 4)]
    pub max_sequences: usize,
    /// Public model id; defaults to the snapshot's Hugging Face id.
    #[arg(long)]
    pub model_id: Option<String>,
    #[command(flatten)]
    pub decode_share: DecodeShareArgs,
    #[command(flatten)]
    pub prefix: PrefixArgs,
    #[command(flatten)]
    pub loop_abort: crate::shared::loop_abort::LoopAbortArgs,
    #[command(flatten)]
    pub console: console::ConsoleArgs,
    #[command(flatten)]
    pub api: crate::shared::api::ApiArgs,
    /// Resolved global vision policy, assigned before dispatch.
    #[arg(skip = cuteafd_loader_plan::plan::MediaMode::Auto)]
    pub vision: cuteafd_loader_plan::plan::MediaMode,
    /// Original operator vision policy, when the launcher selected a concrete encoder.
    #[arg(long, hide = true)]
    pub requested_vision: Option<cuteafd_loader_plan::plan::MediaMode>,
    /// Host embedding-cache quota; default min(8 GiB, 5% RAM).
    #[arg(long, value_parser = crate::shared::prefix::parse_bytes)]
    pub media_cache_bytes: Option<u64>,
    /// Admitted resident Spark encoder endpoints, in replica order.
    #[arg(long)]
    pub vision_peers: Option<String>,
    /// Physical Spark ranks matching `--vision-peers` in replica order (from planner).
    #[arg(long, requires = "vision_peers")]
    pub vision_peer_ranks: Option<String>,
    /// Shared planner admission hash (required with --vision-peers).
    #[arg(long, requires = "vision_peers")]
    pub encoder_plan_hash: Option<String>,
    /// Snapshot revision used in the encoder handshake.
    #[arg(long, requires = "vision_peers")]
    pub encoder_revision: Option<String>,
}

fn model_id(snapshot: &std::path::Path) -> Option<String> {
    snapshot.ancestors().find_map(|dir| {
        let name = dir.file_name()?.to_str()?.strip_prefix("models--")?;
        let (org, model) = name.split_once("--")?;
        Some(format!("{org}/{model}"))
    })
}

/// A launcher may refine Auto or an unpinned encoder to the selected concrete
/// placement, but cannot turn an explicit non-Off intent into an Off intent.
pub fn requested_vision_off(vision: cuteafd_loader_plan::plan::MediaMode, requested: Option<cuteafd_loader_plan::plan::MediaMode>) -> Result<bool> {
    use cuteafd_loader_plan::plan::MediaMode;
    let intent = requested.unwrap_or(vision);
    anyhow::ensure!(match (intent, vision) {
        (MediaMode::Auto, _) => true,
        (MediaMode::Rtx(None), MediaMode::Rtx(_)) | (MediaMode::Spark(None), MediaMode::Spark(_)) => true,
        (intent, resolved) => intent == resolved,
    }, "requested vision policy disagrees with the resolved encoder placement");
    Ok(intent == MediaMode::Off)
}

pub async fn run_serve(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    let _ = super::engram::validate_engram_cli(&args.engine)?;
    args.draft_length.report_inactive(args.engine.mtp > 0 || args.engine.draft.is_some());
    let snapshot: PathBuf = args.engine.snapshot.clone();
    let cfg = Qwen4Config::read(&snapshot)?;
    let family = cfg.family_id();
    let block_drafts = if let Some(snapshot) = &args.engine.draft {
        super::check_draft_target(cfg.architecture, &args.engine)?;
        let parsed = cuteafd_loader_qwen4::families::qwen4::draft_prefix::ParsedDrafter::read(snapshot)?;
        let config = parsed.config();
        super::dflash::check_config(config, cfg.hidden, cfg.vocab_size, cfg.layers)?;
        let drafts = config.block - 1;
        args.engine.parsed_drafter = Some(parsed);
        Some(drafts)
    } else { None };
    if args.engine.kv_format.bms_layout().is_some() {
        anyhow::ensure!(args.engine.mtp == 0,
            "{family} BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR={}",
            if cfg.architecture == Qwen4Architecture::Moe { "dflash2 or off" } else { "off" });
    }
    cuteafd_core::concurrency::validate(family, args.max_sequences as u64)?;
    args.prefix.resolve_entries(args.max_sequences as usize);
    args.prefix.check_kv_tier(
        crate::shared::prefix::FamilyPrefixCapabilities::for_family("qwen4"),
        "qwen4",
        "Qwen4",
    )?;
    let kv_tier_mode = args.prefix.kv_tier.into_mode();
    if kv_tier_mode.is_enabled() {
        anyhow::ensure!(
            args.engine.mtp == 0,
            "{family} KV_TIER={} does not support native MTP (--mtp > 0; set SPECULATOR=off or dflash2; #1521)",
            kv_tier_mode.label()
        );
        anyhow::ensure!(
            !args.api.sidecar.elastic_vmm_config().enabled,
            "{family} KV_TIER={} cannot combine with ELASTIC_VMM=on (use ELASTIC_VMM=off or KV_TIER=off; #1521)",
            kv_tier_mode.label()
        );
        anyhow::ensure!(
            args.prefix.prefix_cache_entries > 0,
            "{family} KV_TIER={} requires PREFIX_CACHE_ENTRIES > 0 (#1521)",
            kv_tier_mode.label()
        );
        anyhow::ensure!(
            args.prefix.host_cache_bytes.enabled(),
            "{family} KV_TIER={} requires positive HOST_CACHE_BYTES for vaulted positional marks (and DDR5 KV when enabled; #1521)",
            kv_tier_mode.label()
        );
        if kv_tier_mode.uses_spark() {
            let peer_count = args
                .engine
                .peers
                .as_deref()
                .map_or(0, |peers| peers.split(',').filter(|p| !p.is_empty()).count());
            anyhow::ensure!(
                !args.engine.local_experts && !args.engine.shared_only && peer_count > 0,
                "{family} KV_TIER={} requires at least one Spark peer (--peers without --local-experts/--shared-only; use KV_TIER=host-ddr5 or KV_TIER=off; #1521)",
                kv_tier_mode.label()
            );
        }
    }
    let api = args.api.load()?;
    let (model_encoding, eos) = match cfg.architecture {
        Qwen4Architecture::FlashNext => {
            let encoding = Arc::new(QwenEncoding::from_snapshot(&snapshot)?);
            let eos = encoding.tokens().eos.clone();
            (ModelEncoding::Qwen(encoding), eos)
        }
        Qwen4Architecture::Moe => {
            let encoding = Arc::new(Qwen4MoeEncoding::from_snapshot(&snapshot)?);
            let eos = encoding.stop_token_ids().to_vec();
            (ModelEncoding::Qwen4Moe(encoding), eos)
        }
    };
    let mut profile = ModelProfile::new(
        args.model_id.clone().or_else(|| model_id(&snapshot)).context("model id")?,
        model_encoding,
    );
    let (queue, receive) = mpsc::channel::<NativeRequest>(cuteafd_core::concurrency::queue_depth(args.max_sequences as u64) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let mut engine_args = args.engine.clone();
    engine_args.requested_vision_off = requested_vision_off(args.vision, args.requested_vision)?;
    engine_args.slots = cuteafd_core::concurrency::state_slots(args.max_sequences as u64) as usize;
    engine_args.elastic_vmm_config = args.api.sidecar.elastic_vmm_config();
    engine_args.saved_use = args.api.saved_use();
    if args.prefix.keeps_draft_for(family) { engine_args.keep_rings()?; }
    if kv_tier_mode.is_enabled() {
        anyhow::ensure!(
            engine_args.mark_ring_bytes == 0,
            "{family} KV_TIER={} does not support warm DFlash2 prefix rings (PREFIX_DRAFT=on; use PREFIX_DRAFT=off or KV_TIER=off; #1521)",
            kv_tier_mode.label()
        );
    }
    cuteafd_bench::context::set_resolved("prefix-draft", if engine_args.mark_ring_bytes > 0 { "on" } else { "off" });
    engine_args.elastic_host_cache_placement = args.prefix.host_cache_placement.into_mode();
    let decode_rows = engine_args.resolved_decode_rows_for(family, args.max_sequences as u64)?;
    cuteafd_bench::context::set_resolved("slots", &engine_args.slots.to_string());
    cuteafd_bench::context::set_resolved("decode-rows", &decode_rows.to_string());
    cuteafd_bench::context::set_resolved("mtp", &engine_args.mtp.min(DECODE_ROWS - 1).to_string());
    let (worker_stats, max_sequences, decode_share) = (stats.clone(), args.max_sequences, args.decode_share);
    let drafts = if let Some(depth) = block_drafts {
        Drafts::Neural { depth }
    } else if engine_args.mtp > 0 {
        Drafts::Neural { depth: engine_args.mtp.min(DECODE_ROWS - 1) }
    } else { Drafts::None };
    let prefix = args.prefix.clone();
    let hub = console::hub(args.console.console_text, || Ok(console_layout(&args, family, &profile.id, drafts, &eos)));
    let vision = args.vision;
    let remote = super::media::RemoteVision::from_args(&args)?;
    let media_cache_bytes = args.media_cache_bytes;
    let worker = tokio::task::spawn_blocking(move ||
        serve_loop(engine_args, receive, ready_tx, worker_stats, max_sequences, drafts, args.draft_length, eos, decode_share, prefix,
            vision, media_cache_bytes, remote, args.loop_abort.config()));
    let (max_context, media) = ready_rx.await.context("engine failed before it was ready")??;
    let limits = args.prefix.reserve.limits(max_context)?;
    if let Some((preparer, health)) = media {
        profile = profile.with_loaded_vision(preparer);
        profile.vision_health = health;
    }
    cuteafd_bench::context::phase("engine loaded");
    let router = cuteafd_api::openai::router_for_model(queue, limits, stats, Duration::from_secs(25),
        hub.clone(), api.serve(profile.clone(), &snapshot)?);
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    // The ready ledger (placement gate): one report at readiness, before any request captures
    // lazy graphs or loads more code.
    crate::shared::memory_report::log("ready");
    let label = match cfg.architecture {
        Qwen4Architecture::FlashNext => "Qwen 3.8 Flash Next API is ready",
        Qwen4Architecture::Moe => "Qwen4 MoE API is ready",
    };
    tracing::info!(listen = %args.listen, model = %profile.id, family, "{label}");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), family) => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, family).await?;
    Ok(())
}

/// What the live console shows for Qwen4 (Flash Next or MoE).
fn console_layout(args: &ServeArgs, family: &'static str, model: &str, drafts: Drafts, eos: &[u32]) -> console::Layout {
    use console::{Color::*, StepGroup};
    let mut layout = console::Layout::new(family, model.into(), args.engine.snapshot.clone());
    let gpus = 1 + usize::from(args.engine.split_device.is_some());
    let sparks = args.engine.peers.as_deref()
        .or(args.engine.engram_peers.as_deref())
        .map_or(0, |peers| peers.split(',').filter(|p| !p.is_empty()).count());
    layout.hardware = console::hardware(gpus, sparks, args.engine.local_experts || args.engine.shared_only);
    layout.concurrency = args.max_sequences;
    layout.eos = eos.to_vec();
    layout.speculator = match drafts {
        Drafts::None => None,
        Drafts::Neural { depth } => Some(console::Speculator {
            name: if args.engine.draft.is_some() { "DFlash2" } else { "MTP" }.into(), positions: depth,
            policy: args.draft_length.label(depth) }),
    };
    layout.steps = vec![
        StepGroup::new("Decode step", "host clock", &[("round.cycle", "step", Target),
            ("draft", "draft plan + MTP / copy drafts", Accepted), ("verify", "verify pass + token selection", Target),
            ("emit", "accept + stream", Ink), ("commit", "commit kept rows + MTP stash", Accepted)]),
        StepGroup::new("Verify pass", "host clock, engine phases", &[
            ("gpu", "GPU until expert exchanges", Rtx), ("experts", "expert exchanges", Spark)]),
        StepGroup::layers(),
        StepGroup::admission(false),
    ];
    layout.layers = Some(console::Layers::host_clock());
    layout
}

type VisionReady = Option<(Arc<cuteafd_api::openai::media::MediaPreparer>, Option<Arc<std::sync::atomic::AtomicBool>>)>;

// RUST_LOG=info,cuteafd::fitq2_memory=trace. Compare device-wide movements
// around native calls with the stage ledgers. Untraced work can move the same
// counters, so these samples must never become admission charges.
fn observe_startup(enabled: bool, stage: &'static str) -> Option<(&'static str, Scope)> {
    if !enabled { return None; }
    Scope::begin(stage).map(|scope| (stage, scope)).map_err(|error| {
        tracing::warn!(%error, stage, "FITQ2 memory observation unavailable");
    }).ok()
}

fn log_startup(observation: Option<(&'static str, Scope)>) {
    let Some((stage, scope)) = observation else { return; };
    match scope.finish() {
        Ok(capture) => {
            let complete_samples = capture.complete_samples();
            let mut count = 0;
            for record in capture.into_log_records() {
                tracing::trace!(target: "cuteafd::fitq2_memory", stage, index = count, %record, "CUDA interval");
                count += 1;
            }
            tracing::trace!(target: "cuteafd::fitq2_memory", stage, count, complete_samples, "CUDA intervals");
        }
        Err(error) => tracing::warn!(%error, stage, "FITQ2 memory observation failed"),
    }
}

#[allow(clippy::too_many_arguments)]
fn serve_loop(mut args: super::EngineArgs, mut receive: mpsc::Receiver<NativeRequest>,
    ready: tokio::sync::oneshot::Sender<Result<(usize, VisionReady)>>, stats: Arc<Mutex<serde_json::Value>>, max_sequences: usize,
    draft: Drafts,
    length: crate::shared::draft::length::DraftLength, eos: Vec<u32>, decode_share: DecodeShareArgs, prefix: PrefixArgs,
    vision: cuteafd_loader_plan::plan::MediaMode, media_cache_bytes: Option<u64>, remote: Option<super::media::RemoteVision>,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig) -> Result<()> {
    let opened = match open(&args) {
        Ok(opened) => opened,
        Err(error) => {
            let _ = ready.send(Err(anyhow::anyhow!("{error:#}")));
            return Ok(());
        }
    };
    if let Err(error) = cuteafd_core::concurrency::validate(opened.cfg.family_id(), max_sequences as u64) {
        let _ = ready.send(Err(anyhow::anyhow!("{error:#}")));
        return Ok(());
    }
    // Keep Auto as the operator requested it. Qualification sees the original
    // vision intent even if the launcher or encoder planner resolved Auto to Off.
    if opened.cfg.architecture == Qwen4Architecture::Moe && !args.requested_vision_off
        && args.decode_graph_buckets == crate::shared::decode_graph::DecodeGraphBuckets::On {
        let _ = ready.send(Err(anyhow::anyhow!("Qwen4 MoE live decode requires explicit vision off")));
        return Ok(());
    }
    use cuteafd_loader_plan::plan::MediaMode;
    // Direct FITQ starts can choose a card only after sampling the loaded programs.
    // A launcher-selected card is already pinned and must stay on that physical device.
    if opened.fitq2.is_some() && remote.is_none() && matches!(vision, MediaMode::Auto | MediaMode::Rtx(None)) {
        args.fitq2_vision = Some((vision, media_cache_bytes));
    } else {
        args.serving_encoder = match super::media::ReadyVision::plan(
            &args, opened.cfg.architecture, vision, remote.as_ref(),
        ) {
            Ok(encoder) => encoder,
            Err(error) => { let _ = ready.send(Err(error)); return Ok(()); }
        };
    }
    let (prefix, bytes) = if args.serving_encoder.is_some() {
        match prefix.with_media_headroom(media_cache_bytes) {
            Ok(resolved) => resolved,
            Err(error) => { let _ = ready.send(Err(error)); return Ok(()); }
        }
    } else {
        (prefix, 0)
    };
    // Two-phase load: local RTX vision is NOT pre-allocated before pre-weight sampling;
    // the shared recipe prices `args.serving_encoder` once, then `ReadyVision::load` runs
    // inside `with_engine_media` immediately after admission succeeds.
    args.planner_media_weights = None;
    args.planner_media_cache_bytes = bytes as u64;
    // The MoE named mark arena is part of the shared solve even with a
    // pinned KV pool. Use the same runtime mark rule before either solve.
    let host_total = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()
        .map_or(u64::MAX, |(total, _)| total);
    let qwen_host_geom = cuteafd_loader_qwen4::placement::families::qwen4::host::prefix_geometry(
        &opened.cfg, opened.cfg.layers, args.mtp > 0, args.kv_format,
    ).ok();
    let effective_rule = match qwen_host_geom {
        Some(geom) => prefix.mark_rule_for_host(max_sequences, cuteafd_core::prefix::HostCacheGeometry {
            mark_bytes: geom.mark_bytes.checked_add(args.mark_ring_bytes).context("Qwen4 host prefix mark overflow")?, ..geom }, host_total),
        None => prefix.mark_rule(max_sequences),
    };
    if args.pool_tokens == 0 || opened.cfg.architecture == Qwen4Architecture::Moe {
        args.planner_mark_rule = Some(effective_rule);
    }
    args.planner_host_prefix = Some((prefix.clone(), max_sequences));
    let prepared = std::cell::RefCell::new(None);
    let mut ready = Some(ready);
    let observe = opened.fitq2.as_ref().is_some_and(|fitq2| fitq2.topology.rtx_ranks == 2)
        && tracing::enabled!(target: "cuteafd::fitq2_memory", tracing::Level::TRACE);
    let startup = observe_startup(observe, "fitq2/workspaces");
    let result = opened.with_engine_media(&args, |admitted| {
        let vision = if admitted.serving_encoder.is_some() {
            super::media::ReadyVision::load(
                admitted, &opened.library, opened.cfg.architecture, vision,
                usize::try_from(admitted.planner_media_cache_bytes)?, remote,
            )?
        } else {
            None
        };
        let records = vision.as_ref().map(|vision| vision.push.records()).unwrap_or_default();
        *prepared.borrow_mut() = vision;
        Ok(records)
    }, |engine| {
        let mut vision = prepared.borrow_mut().take();
        let media_push = vision.as_mut().map(|vision| std::mem::take(&mut vision.push)).unwrap_or_default();
        media_push.commit()?;
        let preparer = vision.as_ref().map(|vision| vision.preparer.clone());
        let bytes = vision.as_ref().map_or(0, |vision| vision.cache_bytes);
        crate::shared::memory::budget::set_media_cache_bytes(bytes as u64);
        let encoder = vision.map_or(crate::shared::qwen::Encoder::Off, |vision| vision.encoder);
        let health = encoder.health_handle();
        let mut media = MediaAdmission::new(EmbeddingCache::new(bytes), encoder, 16);
        anyhow::ensure!(engine.weights.layers.len() == engine.cfg.layers, "serve-qwen4 needs every layer");
        anyhow::ensure!(engine.experts().is_some(),
            "serve-qwen4 needs --peers (or --local-experts) for the routed experts");
        console::layer_classes(engine.weights.layers.iter().enumerate().map(|(layer, _)|
            console::layer_class(false, engine.spark_layer(layer))).collect());
        if matches!(engine.experts(), Some(super::engine::Experts::SharedOnly)) {
            tracing::warn!("serve-qwen4 --shared-only: replies do not match the model (plumbing and cache gates only)");
        }
        engine.prepare_serving_workspaces()?;
        // Keep raw CUDA queries outside graph capture and request execution.
        log_startup(startup);
        crate::shared::memory_report::log("qwen4/workspaces");
        let reserves = engine.configure_graph_cache()?;
        // Report the admitted route, not the original Auto intent (which may
        // resolve to exact graphs before an Auto encoder is selected).
        cuteafd_bench::context::set_resolved("decode-graph-buckets", if engine.bucketed { "on" } else { "off" });
        tracing::info!(reserves = ?reserves, "Qwen graph reserves");
        let drafts = !matches!(draft, Drafts::None);
        engine.warm_decode_graphs(max_sequences, drafts)?;
        engine.prewarm_heads(max_sequences, drafts, prefix.reserve.kv_decode_reserve_chunk as u64)?;
        crate::shared::memory_report::log("qwen4/graphs");
        if let Ok(path) = std::env::var("CUTEAFD_QWEN4_PADDING_TOKENS") {
            let bytes = std::fs::read(&path).with_context(|| format!("Qwen graph parity tokens {path}"))?;
            anyhow::ensure!(bytes.len() % 4 == 0, "Qwen graph parity token file is not U32-aligned");
            let tokens: Vec<_> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            engine.check_decode_graphs(&tokens)?;
        }
        let scheduler = observe_startup(observe, "fitq2/scheduler");
        let _elastic_sidecar_guard = if let Some(elastic) = engine.elastic_vmm() {
            // Spawn independent-thread elastic sidecars AFTER Qwen4 finishes all device
            // allocations and decode-graph prewarm so each sidecar's `DeviceCache` seeds its
            // attach baseline at 0 B rather than attributing Qwen4's post-KV allocations.
            elastic.spawn_sidecars()?;
            let entries = elastic.sidecar_entries();
            if !entries.is_empty() {
                Some(crate::shared::api::append_process_sidecars(entries)?)
            } else {
                None
            }
        } else {
            None
        };
        scheduler::schedule(&Qwen4Backend { engine, opened: &opened }, &args.snapshot, &mut receive, &stats, max_sequences, draft, length, eos,
            decode_share, &prefix, loop_abort, args.token_io.token_select, &mut media, preparer.as_deref(),
            crate::shared::gpu_turn::primary_process_gpu_turn(args.split_device.is_some()), || {
                log_startup(scheduler);
                if let Some(ready) = ready.take() {
                    let _ = ready.send(Ok((engine.max_context, preparer.clone().map(|p| (p, health.clone())))));
                }
                Ok(())
            })
    });
    crate::shared::serve::forward_initialization(result, ready.is_some(), "Qwen initialization failed", |error| {
        ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result { Err(error) => error, Ok(_) => unreachable!("sent an error") })
    })
}

/// The prefix cache over `engine` (always present: with zero entries it is the page allocator),
/// its mark arena sized for `lanes` decoding sequences.
fn prefix_cache<'e, 'a>(engine: &'e Qwen4Engine<'a>, args: &PrefixArgs, lanes: usize)
    -> Result<(Qwen4Prefix<'e, 'a>, PrefixCache<HostCopyEngine<'a>, super::prefix::Frontier>)> {
    let entries = args.prefix_cache_entries;
    let label = match engine.cfg.architecture {
        cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture::Moe => "Qwen4 MoE",
        cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture::FlashNext => "Qwen 3.8 Flash Next",
    };
    anyhow::ensure!(args.prefix_partial == Toggle::Off, "{label} restores exact snapshots only (GDN state)");
    let family = Qwen4Prefix::new(engine, |mark| args.mark_rule_with_host(lanes, engine.host_prefix_config.is_some()).slots(mark))?;
    let kv_tier_mode = args.kv_tier.into_mode();
    let (host, host_bytes) = if kv_tier_mode.uses_spark() {
        let spark_spec = engine
            .spark_kv_tier
            .borrow_mut()
            .take_for_prefix_cache(label)?;
        let cluster_bytes = spark_spec
            .per_rank_arena_bytes
            .saturating_mul(spark_spec.peers.len()) as u64;
        cuteafd_bench::context::ResolvedSettings::default()
            .value("spark-kv-tier-bytes", cluster_bytes)
            .publish();
        // SAFETY: `family.kv_owners()` holds strong `Rc<Allocation>` references to the root
        // 4 KiB-aligned dma-buf KV arenas retained by `RemoteArenaCopyEngine` through drop/quarantine.
        let copy = unsafe {
            crate::shared::prefix::HostTier::build(
                cuteafd_core::remote_arena::HostCachePlacementMode::Spark,
                engine.library,
                &[],
                family.kv_owners(),
                vec![],
                Some(spark_spec),
            )?
        };
        let mut host_cfg = cuteafd_hostcache::config::Config::default();
        host_cfg.bytes = 0;
        let prepared = HostCopyEngine::prepare_for_kv_tier(args.kv_tier, Some((host_cfg, copy)))?;
        let quota = engine.host_prefix_config.as_ref().map_or(0, |c| c.bytes);
        (prepared, quota)
    } else {
        let host = engine.host_prefix_config.clone().map(|config|
            HostCopyEngine::registered_owned(engine.library, family.snapshot_owners()).map(|copy| (config, copy)))
            .transpose()?;
        let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
        let host = HostCopyEngine::prepare_for_kv_tier(args.kv_tier, host)?;
        (host, host_bytes)
    };
    let layout = family.layout();
    let config = PrefixConfig { entries: args.table_entries(&layout, family.slots()), mark_slots: family.slots(), keep_logits: true,
        min_tokens: args.prefix_cache_min_tokens };
    let mut cache = PrefixCache::new(layout, config, host)?;
    if let Some(elastic) = engine.elastic_vmm() {
        cache.set_reclaimer(Some(elastic.reclaimer_box()));
    }
    tracing::info!(family = engine.cfg.family_id(), entries, mark_slots = family.slots(), mark_bytes = family.mark_bytes(), page_bytes = layout.page_bytes,
        pages = layout.pages, page_rows = layout.page_rows, kv_format = %engine.kv_format, host_bytes, points = ?args.points(),
        "{label} prefix cache");
    cuteafd_bench::context::set_kv((layout.pages * layout.page_rows) as u64, Some((layout.pages * layout.page_rows) as u64), layout.pages as u64,
        &cuteafd_engine::prefix::PrefixFamily::record_format(&family).to_string(), host_bytes);
    Ok((family, cache))
}


struct Qwen4Backend<'e, 'a> {
    engine: &'e Qwen4Engine<'a>,
    opened: &'e super::Opened,
}

impl Qwen4Backend<'_, '_> {
    /// The external block drafter (DFlash2) drafts for this launch, instead of native MTP.
    fn block(&self) -> bool { self.engine.dflash().is_some() }
}

impl scheduler::Placement for super::engine::Qwen4Placement {
    fn len(&self) -> usize { self.len }
    fn set_len(&mut self, len: usize) { self.len = len; }
    fn units(&self) -> &[u32] { &self.units }
    fn slot(&self) -> i32 { self.slot }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] { self.media.as_ref().map_or(&[], |media| media.spans()) }
}

impl<'e, 'a> Backend<'a> for Qwen4Backend<'e, 'a> {
    type Placement = super::engine::Qwen4Placement;
    type Draft = super::speculate::MtpSeq;
    type History = cuteafd_loader_qwen4::families::qwen4::NgramHistory;
    type Coordinates = cuteafd_loader_io::media::rope::RopePositions;
    type Encoder = crate::shared::qwen::Encoder;
    type Meta = super::prefix::Frontier;
    type Prefix = Qwen4Prefix<'e, 'a>;

    fn restore_draft(&self, placement: &Self::Placement, frontier: usize, tokens: &[u32],
        draft: &mut Self::Draft) -> Result<()> {
        if self.block() { return super::dflash::restore(self.engine, placement, frontier, draft); }
        super::speculate::restore_pending(self.engine, placement, frontier, tokens.get(frontier).copied(), draft)
    }
    // Only the MoE names a header, so the default below is the MoE's. Flash Next keeps the point in front of the answer;
    // adding this one there needs its own hardware run.
    fn user_header(&self) -> Option<(&str, &str)> {
        (self.engine.cfg.architecture == Qwen4Architecture::Moe).then_some(crate::shared::prefix::CHATML_USER)
    }
    fn shared_start_by_default(&self) -> bool { true }
    // A block drafter's context is complete after every chunk; the MTP must take its open row first.
    fn open_draft_at_points(&self) -> bool { !self.block() }
    fn needs_snapshot_filter(&self, neural: bool) -> bool { neural && !self.block() }
    fn snapshot_compatible(&self, saved: &Self::Meta, frontier: usize, neural: bool) -> bool {
        !neural || self.block() || saved.supports_predictors(frontier)
    }

    fn geometry(&self) -> scheduler::Geometry {
        scheduler::Geometry { family: self.engine.cfg.family_id(), vocab_size: self.engine.cfg.vocab_size,
            max_context: self.engine.max_context, slots: self.engine.slots, decode_rows: self.engine.decode_rows,
            prefill_rows: self.engine.prefill_rows }
    }
    fn library(&self) -> &'a cuteafd_ffi::NativeLibrary { self.engine.library }
    fn profile(&self) -> &std::cell::RefCell<[f64; 2]> { &self.engine.profile }
    fn prefix_cache(&self, args: &PrefixArgs, lanes: usize) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, super::prefix::Frontier>)> {
        prefix_cache(self.engine, args, lanes)
    }
    fn build_kv_tier_runtime(
        &self,
        args: &PrefixArgs,
        family: &Self::Prefix,
        cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
    ) -> Result<Option<crate::shared::kv_paging::KvTierRuntime<'a, HostCopyEngine<'a>, Self::Meta>>>
    {
        let mode = args.kv_tier.into_mode();
        let planned_host_vault = *self.engine.planned_kv_tier_host.borrow();
        if !mode.uses_spark() {
            return crate::shared::kv_paging::build_shared_kv_tier_runtime_with_plan(
                args,
                family,
                cache,
                planned_host_vault,
            );
        }
        let host_quota_bytes = self.engine.host_prefix_config.as_ref().map_or(0, |c| c.bytes);
        anyhow::ensure!(
            host_quota_bytes > 0,
            "Qwen4 KV_TIER={} requires a positive admitted HOST_CACHE_BYTES quota for vaulted positional marks (#1521)",
            mode.label()
        );
        let (fallback_ddr5, mark_host_ddr5) = match mode {
            crate::shared::kv_paging::KvTierMode::SparkDdr5 => {
                // Single shared CudaCopyEngine registering BOTH KV/index arenas AND mark arenas.
                let fb_cuda = crate::shared::prefix::CudaCopyEngine::registered_owned(
                    self.engine.library,
                    family.snapshot_owners(),
                )?;
                (Some((fb_cuda, host_quota_bytes)), None)
            }
            crate::shared::kv_paging::KvTierMode::Spark => {
                // Dedicated CudaCopyEngine registering ONLY mark arenas (KV stays on Spark).
                let mark_cuda = crate::shared::prefix::CudaCopyEngine::registered_owned(
                    self.engine.library,
                    family.mark_owners(),
                )?;
                (None, Some((mark_cuda, host_quota_bytes)))
            }
            _ => (None, None),
        };
        crate::shared::kv_paging::build_shared_kv_tier_runtime_with_spark(
            args,
            family,
            cache,
            crate::shared::kv_paging::SparkKvTierFactoryConfig {
                library: self.engine.library,
                fallback_ddr5,
                mark_host_ddr5,
                explicit_host_budget: matches!(
                    args.host_cache_bytes,
                    crate::shared::prefix::budget::HostBudget::Bytes(_)
                ),
                reserved_vault_slots: 0,
                kv_min_tokens: 0,
                vault_limits: None,
                topology: self.engine.spark_kv_topology.borrow().clone(),
                kv_format: self.engine.kv_format.label(),
                planned_host_vault,
            },
        )
    }
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>)
        -> Result<(scheduler::Prompt, cuteafd_engine::media::RequestMedia, Vec<cuteafd_engine::media::EncodeJob>)> {
        super::media::prepare(job, tokens, &self.opened.checkpoint.config,
            self.engine.cfg.vocab_size, self.engine.cfg.hidden, self.engine.max_context)
    }
    fn probe_features(&self, prompt: &scheduler::Prompt, media: &mut cuteafd_engine::media::RequestMedia,
        cache: &mut EmbeddingCache, snapshot: &std::path::Path) -> Result<()> {
        super::media::probe_features(prompt, media, cache, snapshot, self.engine.cfg.architecture)
    }
    fn coordinates(&self, tokens: &[u32], job: &NativeRequest, media: &cuteafd_engine::media::RequestMedia)
        -> Result<Self::Coordinates> {
        super::media::rope_positions(tokens, job, media, &self.opened.checkpoint.config)
    }
    fn placement(&self, units: Vec<u32>, slot: i32) -> Self::Placement {
        Self::Placement::new(units, slot, super::engine::history_of(&self.engine.cfg, &[]))
    }
    fn bind_request(&self, placement: &mut Self::Placement, coordinates: Self::Coordinates,
        media: cuteafd_engine::media::RequestMedia, tokens: &[u32], resume: usize) -> Result<()> {
        placement.rope = coordinates;
        placement.media = Some(media);
        placement.history = super::engine::history_of(&self.engine.cfg, &tokens[..resume]);
        Ok(())
    }
    fn history(&self, placement: &Self::Placement) -> Self::History { placement.history.clone() }
    fn read_ahead(&self, placement: &Self::Placement, tokens: &[u32], resume: usize, chunk_ends: &[usize])
        -> Option<cuteafd_loader_io::LookaheadHandle> {
        self.engine.read_ahead_ple(&placement.history, tokens, resume, chunk_ends)
    }
    fn prefetch_decode(&self, members: &[(&[u32], &[u32])]) { self.engine.prefetch_ple_decode(members); }
    fn require_live(&self) -> Result<()> { self.engine.require_live() }
    fn log_table_stats(&self, phase: &str) { self.engine.log_table_stats(phase); }
    fn prefill_device(&self, placement: &mut Self::Placement, tokens: &[u32], rows: usize,
        _pool: &cuteafd_engine::prefix::RefPagePool)
        -> Result<Option<crate::shared::token_io::DeviceLogits>> {
        self.engine.prefill_device(placement, tokens, None, None, rows)
    }
    fn streamed_prefill_scoring(&self) -> bool { true }
    fn prefill_scoring(&self, placement: &mut Self::Placement, tokens: &[u32], rows: usize,
        position: usize, probe: &crate::shared::probe::ProbeRef, _pool: &cuteafd_engine::prefix::RefPagePool)
        -> Result<Option<crate::shared::probe::ScoreLogits>> {
        self.engine.prefill_scoring(placement, tokens, rows, position, probe)
    }
    fn packed_limits(&self) -> Option<crate::shared::prefill_packing::Limits> {
        self.engine.packed_limits()
    }
    fn packed_table_budget(&self) -> Option<crate::shared::prefill_packing::TableBudget> {
        Some(self.engine.packed_table_budget())
    }
    fn packed_table_entries(&self, placement: &Self::Placement, _end: usize) -> [usize; 2] {
        placement.packed_table_entries()
    }
    fn prefill_packed(&self, sequences: &mut [scheduler::PrefillSeq<'_, Self::Placement, Self::Draft>],
        _pool: &cuteafd_engine::prefix::RefPagePool,
        on_logits: &mut dyn FnMut(usize, crate::shared::token_io::DeviceLogits)
            -> crate::shared::prefill_packing::MemberOutcome) -> Result<Vec<Result<()>>> {
        self.engine.prefill_packed(sequences, on_logits)
    }
    fn verify_device(&self, sequences: &mut [(&mut Self::Placement, &[u32])], speculative: bool,
        _pool: &cuteafd_engine::prefix::RefPagePool)
        -> Result<Option<crate::shared::token_io::DeviceLogits>> {
        self.engine.verify_device(sequences, speculative)
    }
    fn score_device(&self, sequences: &mut [(&mut Self::Placement, &[u32])],
        _pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Option<crate::shared::token_io::DeviceLogits>> {
        if !self.block() {
            return self.engine.verify_device_ungraphed(sequences, false);
        }
        let appended = sequences.iter().map(|(placement, tokens)|
            Ok((usize::try_from(placement.slot)?, placement.len, tokens.len()))).collect::<Result<Vec<_>>>()?;
        let logits = self.engine.verify_device_ungraphed(sequences, false)?;
        super::dflash::score_rows(self.engine, &appended)?;
        Ok(logits)
    }
    fn verify_bucket_rows(&self, rows: usize, speculative: bool) -> usize {
        self.engine.last_verify_rows(rows, speculative)
    }
    // Exact-row graphs (`DECODE_GRAPH_BUCKETS=off`, or `auto` resolving to exact rows)
    // capture a separate graph set per verify row count; bound every speculative drafter
    // (DFlash2 and native MTP, including history and copy-drafting) via `exact_row_shape`
    // (1..=8 and multiples of 4 above, keeping every anchor: 21 strictly speculative shapes,
    // yielding 22 total widths at C<=8 and 28 at C=16; same shared rule as
    // `nemochonk::scheduler::verify_row_shape`).
    // Note: `Qwen4Backend` also serves Qwen 3.8 Flash Next, whose native MTP verify widths
    // under exact-row graphs are trimmed by this same rule (measured on Qwen4 MoE in
    // #42286/#42351; unmeasured on Qwen 3.8 Flash Next).
    fn verify_row_shape(&self, rows: usize, anchors: usize) -> usize {
        if self.engine.exact_row_graphs() { scheduler::exact_row_shape(rows, anchors) } else { rows }
    }
    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
        self.engine.verify_attention_trace(contexts, rows)
    }
    fn prefill_draft(&self, placement: &Self::Placement, start: usize, chunk: &[u32], next: Option<u32>, draft: &mut Self::Draft)
        -> Result<()> {
        if self.block() { return super::dflash::prefill_chunk(self.engine, placement, start, chunk, next, draft); }
        super::speculate::prefill_chunk(self.engine, placement, start, chunk, next, draft)
    }
    fn draft(&self, sequences: &mut [scheduler::DraftSeq<'_, Self::Placement, Self::Draft>], timing: &mut scheduler::DraftTiming, _selector: &mut crate::shared::token_io::TokenSelector<'_>)
        -> Result<Vec<Vec<u32>>> {
        if self.block() { return super::dflash::draft(self.engine, sequences, timing); }
        super::speculate::draft(self.engine, sequences, timing)
    }
    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        self.engine.dflash().map_or(cuteafd_core::HeadScore::None, |draft| draft.score_source())
    }
    fn configure_draft_scores(&self, traced: bool, scored: bool) {
        if let Some(draft) = self.engine.dflash() { draft.set_score_readback(traced, scored); }
    }
    fn draft_head<'d>(&self, draft: &'d Self::Draft) -> Option<&'d [f32]> {
        self.block().then_some(draft.block.scores.as_slice())
    }
    fn accept(&self, verified: &mut [scheduler::Verified<'_, Self::Placement, Self::Draft, Self::History>],
        speculative: bool) -> Result<()> {
        if self.block() {
            super::dflash::accept(self.engine, verified, speculative)
        } else {
            super::speculate::accept(self.engine, verified, speculative)
        }
    }
    fn at_expert_boundary(&self, at: Boundary) -> Result<Next> { self.engine.at_expert_boundary(at) }
    fn release_expert_map(&self) { self.engine.release_expert_map(); }
    fn bms_sealer(&self) -> Option<&dyn crate::shared::bms_seal::BmsPageSealer> {
        self.engine.bms_sealer()
    }
    fn elastic_vmm_wakeup(&self) -> Option<std::sync::Arc<tokio::sync::Notify>> {
        self.engine.elastic_vmm().map(|e| e.wakeup_notify())
    }
    fn elastic_vmm_idle_poll_interval(&self) -> Option<Duration> {
        self.engine.elastic_vmm().map(|e| e.idle_poll_interval())
    }
    fn poll_elastic_vmm(
        &self,
        cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
        family: &Self::Prefix,
    ) -> Result<()> {
        if let Some(elastic) = self.engine.elastic_vmm() {
            elastic.poll_events(cache, family)?;
        }
        Ok(())
    }
    fn shutdown_elastic_vmm(
        &self,
        cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
        family: &Self::Prefix,
    ) -> Result<()> {
        if let Some(elastic) = self.engine.elastic_vmm() {
            elastic.shutdown(cache, family)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod verify_row_shape_tests {
    use super::Qwen4Backend;
    use crate::families::qwen4::engine::{
        qwen4_moe_head_split_manifest, qwen4_moe_test_config, Qwen4Engine, DECODE_ROWS,
        FLASH_TEST_PROGRAMS,
    };
    use crate::families::qwen4::weights::{MtpFeedback, MtpWeights, Qwen4Head, Qwen4Layer, Qwen4Weights};
    use crate::families::qwen4::Opened;
    use crate::shared::memory::device::{Allocation, Device, Stream};
    use crate::shared::qwen::scheduler::Backend;
    use crate::shared::token_io::{EmbedPlacement, EmbedSource, TokenEmbedding};
    use anyhow::Result;
    use cuteafd_core::GqaRowServingLayout;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
    use cuteafd_loader_qwen4::families::qwen4::{Qwen4Attention, Qwen4Config};
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::PathBuf;
    use std::rc::Rc;
    use std::sync::Arc;

    /// Exercises `Qwen4Backend::verify_row_shape` directly with native MTP (`!backend.block()`,
    /// i.e. `dflash == None`) for both Qwen4 MoE and Qwen 3.8 Flash Next. Re-introducing the
    /// old `self.block() &&` gate at `serve.rs` causes this test to fail immediately.
    #[test]
    fn qwen4_backend_verify_row_shape_bounds_mtp_exact_rows_and_preserves_buckets_on() -> Result<()> {
        let mut moe_cfg = qwen4_moe_test_config()?;
        moe_cfg.ple_layers.clear();
        moe_cfg.mtp_layers = 1;
        let moe_manifest = qwen4_moe_head_split_manifest(&moe_cfg, true, false)?;

        let mut flash_cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(4))?;
        flash_cfg.ple_dim = 2560;
        flash_cfg.ple_layers.clear();
        flash_cfg.mtp_layers = 1;
        let flash_manifest: serde_json::Value =
            serde_json::from_str(&FLASH_TEST_PROGRAMS.replace("248320", &flash_cfg.vocab_size.to_string()))?;

        for (label, cfg, manifest) in [
            ("qwen4_moe", moe_cfg, moe_manifest),
            ("qwen38_flash_next", flash_cfg, flash_manifest),
        ] {
            let entries = manifest["programs"].as_array().expect("programs array");
            let fixture = Fixture::build_for_tests()?;
            let library = Arc::new(fixture.load()?);
            fixture.configure_memory(&library, 0, 96 << 30)?;
            fixture.configure_device_flags(&library, 0)?;
            fixture.register_programs(&library, entries)?;
            let device = Device { library: &library, id: 0 };
            let programs = device.run(|| library.programs()?.with_manifest_value(manifest.clone()))?;
            let stream = Rc::new(Stream::new(device)?);
            let dir = tempfile::tempdir_in(fixture.directory())?;
            let embed_path = dir.path().join(format!("{label}_embedding.bin"));
            std::fs::File::create(&embed_path)?.set_len((cfg.vocab_size * cfg.hidden * 2) as u64)?;
            let source = EmbedSource {
                path: embed_path,
                offset: 0,
                vocab: cfg.vocab_size,
                hidden: cfg.hidden,
                snapshot: None,
                tensor_name: "embedding".into(),
            };
            let (embedding, ()) = device.run(|| TokenEmbedding::load(&library, source, EmbedPlacement::Gpu, || Ok(())))?;
            let one = || Allocation::new(device, 1 << 20, crate::shared::memory::TEST);
            let layers = (0..cfg.layers)
                .map(|i| Qwen4Layer::stand_in(device, cfg.attention[i], false))
                .collect::<Result<Vec<_>>>()?;
            let weights = Qwen4Weights {
                layers,
                peer_layers: Vec::new(),
                mixer: [one()?, one()?, one()?],
                head: Qwen4Head::Bf16(one()?),
                mtp: Some(MtpWeights {
                    layer: Qwen4Layer::stand_in(device, Qwen4Attention::Full, false)?,
                    norm_hidden: one()?,
                    norm_embed: one()?,
                    feedback: MtpFeedback::Fused([one()?, one()?]),
                    mixer: [one()?, one()?, one()?],
                }),
            };
            let ranks = [(device, &programs, Rc::clone(&stream))];
            let mut engine = Qwen4Engine::new_placed_with_decode_rows(
                &library,
                cfg.clone(),
                weights,
                None,
                &[0; 4],
                &ranks,
                8192,
                128,
                None,
                128,
                16,
                DECODE_ROWS,
                GqaRowServingLayout::Fp8,
                embedding,
            )?;
            let opened = Opened {
                checkpoint: Checkpoint {
                    view: None,
                    snapshot: PathBuf::new(),
                    config: serde_json::Value::Null,
                    quantize_config: None,
                    weight_map: BTreeMap::new(),
                    tensors: Vec::new(),
                    missing_shards: Vec::new(),
                    shard_bytes: 0,
                },
                cfg: cfg.clone(),
                library: Arc::clone(&library),
                experts: None,
                moe: None,
                fitq2: None,
            };

            // 1. Exact-row graphs (`use_graphs = true`, `bucketed = false`) with native MTP (`!block()`):
            //    verify_row_shape MUST trim non-multiples of 4 above 8 through `Qwen4Backend::verify_row_shape`.
            engine.use_graphs = true;
            engine.bucketed = false;
            {
                let backend = &Qwen4Backend { engine: &engine, opened: &opened };
                assert!(!backend.block(), "{label}: native MTP must have block() == false");
                assert!(engine.exact_row_graphs(), "{label}: exact_row_graphs must be true");
                // Direct regression checks that fail if `self.block() &&` is reintroduced.
                assert_eq!(backend.verify_row_shape(13, 3), 12, "{label}: MTP exact row 13/3 must trim to 12");
                assert_eq!(backend.verify_row_shape(15, 4), 12, "{label}: MTP exact row 15/4 must trim to 12");
                assert_eq!(backend.verify_row_shape(19, 5), 16, "{label}: MTP exact row 19/5 must trim to 16");
                // Plain decode (`rows == anchors`) is preserved for every concurrency 1..=16.
                for anchors in 1..=16 {
                    assert_eq!(backend.verify_row_shape(anchors, anchors), anchors, "{label} plain anchors={anchors}");
                }
                // C=1..=2 up to 8 rows are untouched.
                for rows in 1..=8 {
                    assert_eq!(backend.verify_row_shape(rows, 1), rows, "{label}");
                    if rows >= 2 {
                        assert_eq!(backend.verify_row_shape(rows, 2), rows, "{label}");
                    }
                }
                // Fixed MTP=3 at C=4 (16), C=8 (32), C=16 (64) are already multiples of 4 -> untouched.
                for (anchors, rows) in [(4, 16), (8, 32), (16, 64)] {
                    assert_eq!(backend.verify_row_shape(rows, anchors), rows, "{label}");
                }
                // C=1..=8 yields exactly 22 total shapes (`{1..=8} U {12, 16, ..., 64}`).
                let shapes_c8: BTreeSet<_> = (1..=8)
                    .flat_map(|anchors| (anchors..=64).map(move |rows| backend.verify_row_shape(rows, anchors)))
                    .collect();
                let expected_c8: BTreeSet<usize> = (1..=8).chain((12..=64).step_by(4)).collect();
                assert_eq!(shapes_c8, expected_c8, "{label} C<=8 shapes");
                assert_eq!(shapes_c8.len(), 22, "{label} C<=8 count");
                // C=1..=16 reaches 28 total shapes (`{1..=16} U {20, 24, ..., 64}`), while strictly
                // speculative shapes (`shaped > anchors`) stay bounded to 21 across all C=1..=64.
                let shapes_c16: BTreeSet<_> = (1..=16)
                    .flat_map(|anchors| (anchors..=64).map(move |rows| backend.verify_row_shape(rows, anchors)))
                    .collect();
                let expected_c16: BTreeSet<usize> = (1..=16).chain((20..=64).step_by(4)).collect();
                assert_eq!(shapes_c16, expected_c16, "{label} C<=16 shapes");
                assert_eq!(shapes_c16.len(), 28, "{label} C<=16 count");
                let strict_spec: BTreeSet<_> = (1..=64)
                    .flat_map(|anchors| {
                        ((anchors + 1)..=64).filter_map(move |rows| {
                            let shaped = backend.verify_row_shape(rows, anchors);
                            assert!(shaped >= anchors && shaped <= rows, "{label} rows={rows} anchors={anchors}");
                            (shaped > anchors).then_some(shaped)
                        })
                    })
                    .collect();
                let expected_strict: BTreeSet<usize> = (2..=8).chain((12..=64).step_by(4)).collect();
                assert_eq!(strict_spec, expected_strict, "{label} strict speculative shapes");
                assert_eq!(strict_spec.len(), 21, "{label} strict speculative count");
            }

            // 2. Bucketed (`buckets=on`) and graphs-off leave every `(rows, anchors)` unmodified.
            for (use_graphs, bucketed, mode_label) in [(true, true, "buckets=on"), (false, false, "graphs=off")] {
                engine.use_graphs = use_graphs;
                engine.bucketed = bucketed;
                let backend = &Qwen4Backend { engine: &engine, opened: &opened };
                assert!(!engine.exact_row_graphs(), "{label} {mode_label}");
                for anchors in 1..=16 {
                    for rows in anchors..=64 {
                        assert_eq!(
                            backend.verify_row_shape(rows, anchors),
                            rows,
                            "{label} {mode_label} rows={rows} anchors={anchors}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_expert_boundaries_cover_off_static_and_on() -> Result<()> {
        use crate::shared::experts::cache::Boundary;
        [Boundary::Land, Boundary::Pump, Boundary::Tick, Boundary::Idle, Boundary::Order].into_iter().try_for_each(expert_boundaries)
    }

    /// An error at `failing` ends the engine.
    fn expert_boundaries(failing: crate::shared::experts::cache::Boundary) -> Result<()> {
        use crate::shared::experts::cache::{test_pull_harness::{assert_online_land_contract, build_single_card_driver}, Boundary};
        use super::super::engine::{Experts, HybridExperts};
        use super::super::expert_cache::PartialExpertCache;
        use std::cell::RefCell;

        let mut cfg = qwen4_moe_test_config()?;
        cfg.ple_layers.clear();
        cfg.mtp_layers = 0;
        let manifest = qwen4_moe_head_split_manifest(&cfg, true, false)?;
        let entries = manifest["programs"].as_array().expect("programs array");
        let fixture = Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        fixture.configure_memory(&library, 0, 96 << 30)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        fixture.register_programs(&library, entries)?;
        let device = Device { library: &library, id: 0 };
        let programs = device.run(|| library.programs()?.with_manifest_value(manifest.clone()))?;
        let stream = Rc::new(Stream::new(device)?);
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let embed_path = dir.path().join("qwen4_land_embedding.bin");
        std::fs::File::create(&embed_path)?.set_len((cfg.vocab_size * cfg.hidden * 2) as u64)?;
        let (embedding, ()) = device.run(|| TokenEmbedding::load(
            &library,
            EmbedSource {
                path: embed_path,
                offset: 0,
                vocab: cfg.vocab_size,
                hidden: cfg.hidden,
                snapshot: None,
                tensor_name: "embedding".into(),
            },
            EmbedPlacement::Gpu,
            || Ok(()),
        ))?;
        let one = || Allocation::new(device, 1 << 20, crate::shared::memory::TEST);
        let layers = (0..cfg.layers)
            .map(|i| Qwen4Layer::stand_in(device, cfg.attention[i], false))
            .collect::<Result<Vec<_>>>()?;
        let weights = Qwen4Weights {
            layers,
            peer_layers: Vec::new(),
            mixer: [one()?, one()?, one()?],
            head: Qwen4Head::Bf16(one()?),
            mtp: None,
        };
        let ranks = [(device, &programs, Rc::clone(&stream))];
        let mut engine = Qwen4Engine::new_placed_with_decode_rows(
            &library, cfg.clone(), weights, None, &[0; 4], &ranks, 8192, 128, None, 128, 16,
            DECODE_ROWS, GqaRowServingLayout::Fp8, embedding,
        )?;
        let opened = Opened {
            checkpoint: Checkpoint {
                view: None, snapshot: PathBuf::new(), config: serde_json::Value::Null,
                quantize_config: None, weight_map: BTreeMap::new(), tensors: Vec::new(),
                missing_shards: Vec::new(), shard_bytes: 0,
            },
            cfg, library: Arc::clone(&library), experts: None, moe: None, fitq2: None,
        };

        // `off`: no partial cache.
        Qwen4Backend { engine: &engine, opened: &opened }.at_expert_boundary(Boundary::Land)?;
        assert!(Qwen4Backend { engine: &engine, opened: &opened }.at_expert_boundary(Boundary::Idle)?.is_empty());

        // `static`: partial cache with `online: None`.
        engine.set_experts(Experts::Hybrid(HybridExperts {
            partial: Some(RefCell::new(PartialExpertCache::for_online_test(device, None)?)),
            local: None, local_layers: Vec::new(), transport: Vec::new(), mtp: None, terminal: None,
        }));
        Qwen4Backend { engine: &engine, opened: &opened }.at_expert_boundary(Boundary::Land)?;
        assert!(Qwen4Backend { engine: &engine, opened: &opened }.at_expert_boundary(Boundary::Idle)?.is_empty());

        // `on`: a live driver.
        let snap = tempfile::tempdir()?;
        let (driver, _drv_stream, data_done) = build_single_card_driver(&library, snap.path(), "qwen4")?;
        let observer = driver.observer();
        engine.set_experts(Experts::Hybrid(HybridExperts {
            partial: Some(RefCell::new(PartialExpertCache::for_online_test(device, Some(driver))?)),
            local: None, local_layers: Vec::new(), transport: Vec::new(), mtp: None, terminal: None,
        }));
        let backend = Qwen4Backend { engine: &engine, opened: &opened };
        assert_online_land_contract(
            "qwen4",
            || engine.online_expert_cache_telemetry().expect("online telemetry"),
            &observer,
            &data_done,
            |at| backend.at_expert_boundary(at),
            || backend.release_expert_map(),
        )?;
        engine.with_expert_map(|map| map.unwrap().fail_next = Some("injected failure".into()));
        let error = backend.at_expert_boundary(failing).unwrap_err();
        assert!(format!("{error:#}").contains("injected failure"), "{failing:?}: {error:#}");
        assert!(engine.require_live().is_err(), "{failing:?}: the engine goes on after an error");
        Ok(())
    }
}

#[cfg(test)]
mod launch_argv_tests {
    use clap::Parser;
    use cuteafd_core::GqaRowServingLayout;
    use cuteafd_loader_placement::plan::checkpoint::CoreView;

    #[test]
    fn qwen4_moe_launcher_argv_parses_across_topologies_and_core_views() {
        let cases: &[(&str, &[&str], Option<i32>, bool, Option<&str>, CoreView, GqaRowServingLayout)] = &[
            (
                "1rtx_local_native_fp8",
                &[
                    "cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/opt/cuteafd/lib/libcuteafd_native.so",
                    "--coordinator-weight-budget-gib", "80", "--listen", "0.0.0.0:8000", "--max-sequences", "8",
                    "--max-context-tokens", "auto", "--max-output-tokens", "131072",
                    "--attention-precision", "bf16", "--embedding-placement", "gpu", "--core-view", "original",
                    "--prefix-cache-entries", "20", "--host-cache-bytes", "auto", "--decode-graphs", "true",
                    "--gqa-kv-cache", "fp8", "--pool-tokens", "0", "--local-experts",
                    "--prefill-rows", "4096", "--prefill-waves", "1",
                ],
                None,
                true,
                None,
                CoreView::Original,
                GqaRowServingLayout::Fp8,
            ),
            (
                "1rtx_6spark_zero_onboard",
                &[
                    "cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/opt/cuteafd/lib/libcuteafd_native.so",
                    "--coordinator-weight-budget-gib", "80",
                    "--peers", "192.0.2.1:19441,192.0.2.2:19441,192.0.2.3:19441,192.0.2.4:19441,192.0.2.5:19441,192.0.2.6:19441",
                    "--listen", "0.0.0.0:8000", "--max-sequences", "8", "--max-context-tokens", "auto",
                    "--max-output-tokens", "131072", "--attention-precision", "bf16", "--embedding-placement", "gpu",
                    "--core-view", "original", "--prefix-cache-entries", "20", "--host-cache-bytes", "auto",
                    "--decode-graphs", "true", "--gqa-kv-cache", "fp8", "--pool-tokens", "0",
                    "--rtx-expert-layers", "0", "--prefill-rows", "4096", "--prefill-waves", "1",
                ],
                None,
                false,
                Some("192.0.2.1:19441,192.0.2.2:19441,192.0.2.3:19441,192.0.2.4:19441,192.0.2.5:19441,192.0.2.6:19441"),
                CoreView::Original,
                GqaRowServingLayout::Fp8,
            ),
            (
                "2rtx_local_mc_k8_compact",
                &[
                    "cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/opt/cuteafd/lib/libcuteafd_native.so",
                    "--coordinator-weight-budget-gib", "80", "--listen", "0.0.0.0:8000", "--max-sequences", "8",
                    "--max-context-tokens", "auto", "--max-output-tokens", "131072",
                    "--attention-precision", "bf16", "--embedding-placement", "gpu", "--core-view", "k8-compact",
                    "--prefix-cache-entries", "20", "--host-cache-bytes", "auto", "--decode-graphs", "true",
                    "--prefill-packing", "unrestricted", "--gqa-kv-cache", "i8", "--pool-tokens", "0",
                    "--device", "0", "--split-device", "1", "--local-experts",
                    "--decode-rows", "64", "--prefill-rows", "4096", "--prefill-waves", "1",
                ],
                Some(1),
                true,
                None,
                CoreView::K8Compact,
                GqaRowServingLayout::I8,
            ),
            (
                "1rtx_local_mc_fp8_compact",
                &[
                    "cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/opt/cuteafd/lib/libcuteafd_native.so",
                    "--coordinator-weight-budget-gib", "80", "--listen", "0.0.0.0:8000", "--max-sequences", "16",
                    "--max-context-tokens", "auto", "--attention-precision", "bf16", "--embedding-placement", "gpu",
                    "--core-view", "fp8-compact", "--gqa-kv-cache", "fp8", "--pool-tokens", "0", "--device", "0",
                    "--local-experts", "--prefill-rows", "4096", "--prefill-waves", "1",
                ],
                None,
                true,
                None,
                CoreView::Fp8Compact,
                GqaRowServingLayout::Fp8,
            ),
        ];
        for &(label, argv, split_device, local_experts, peers, core_view, kv_format) in cases {
            let cli = crate::cli::Cli::try_parse_from(argv).unwrap_or_else(|err| panic!("{label}: {err}"));
            let crate::cli::Commands::ServeQwen4(args) = cli.command else { panic!("{label}: expected ServeQwen4"); };
            assert_eq!(args.engine.split_device, split_device, "{label}");
            assert_eq!(args.engine.local_experts, local_experts, "{label}");
            assert_eq!(args.engine.peers.as_deref(), peers, "{label}");
            assert_eq!(args.engine.core_view, core_view, "{label}");
            assert_eq!(args.engine.kv_format, kv_format, "{label}");
            assert_eq!(args.engine.pool_tokens, 0, "{label}");
            assert_eq!(args.engine.prefill_rows, 4096, "{label}");
            assert_eq!(args.engine.prefill_waves, 1, "{label}");
        }
        // The retired physical-receipt flag no longer parses.
        assert!(crate::cli::Cli::try_parse_from([
            "cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/opt/cuteafd/lib/libcuteafd_native.so",
            "--local-experts", "--qwen4-moe-receipts", "/var/lib/qwen4moe-witness.json",
        ]).is_err());

        // Remote vision with explicit --vision-peer-ranks and zero media cache parses cleanly.
        let hash = "ab".repeat(32);
        let cli = crate::cli::Cli::try_parse_from([
            "cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/opt/cuteafd/lib/libcuteafd_native.so",
            "--peers", "192.0.2.1:19441,192.0.2.2:19441,192.0.2.3:19441",
            "--vision-peers", "192.0.2.3:19442",
            "--vision-peer-ranks", "2",
            "--encoder-plan-hash", &hash,
            "--encoder-revision", "96ea0a8503cae69ab63ba4710bce595e50d2998e",
            "--media-cache-bytes", "0",
        ]).unwrap();
        let crate::cli::Commands::ServeQwen4(args) = cli.command else { panic!("expected ServeQwen4"); };
        assert_eq!(args.vision_peer_ranks.as_deref(), Some("2"));
        assert_eq!(args.media_cache_bytes, Some(0));
    }
}

#[cfg(test)]
mod bucket_vision_intent_tests {
    use super::requested_vision_off;
    use cuteafd_loader_plan::plan::MediaMode::*;

    #[test]
    fn bucket_vision_intent_survives_encoder_fallback() -> anyhow::Result<()> {
        assert!(!requested_vision_off(Off, Some(Auto))?);
        assert!(!requested_vision_off(Rtx(Some(0)), Some(Auto))?);
        assert!(!requested_vision_off(Spark(Some(1)), Some(Spark(None)))?);
        assert!(requested_vision_off(Off, None)?);
        assert!(!requested_vision_off(Auto, None)?);
        assert!(requested_vision_off(Off, Some(Off))?);
        assert!(requested_vision_off(Auto, Some(Off)).is_err());
        assert!(requested_vision_off(Off, Some(Rtx(None))).is_err());
        assert!(requested_vision_off(Rtx(Some(0)), Some(Rtx(Some(1)))).is_err());
        Ok(())
    }

    #[test]
    fn qwen4_prefix_draft_auto_resolves_off_under_kv_tier_while_on_stays_enabled() {
        use clap::Parser;
        use cuteafd_core::prefix::PrefixDraft;
        use cuteafd_daemon_shared::shared::prefix::{KvTierModeArg, PrefixArgs};

        #[derive(Parser)]
        struct PrefixCli {
            #[command(flatten)]
            prefix: PrefixArgs,
        }

        // Default Qwen4 MoE launch with KV_TIER=off keeps PREFIX_DRAFT=auto active.
        let off = PrefixCli::parse_from(["serve-qwen4"]);
        assert_eq!(off.prefix.kv_tier, KvTierModeArg::Off);
        assert_eq!(off.prefix.prefix_draft, PrefixDraft::Auto);
        assert!(off.prefix.keeps_draft_for("qwen4_moe"));

        // With KV_TIER enabled, Qwen4 MoE (draft rings not vaulted) resolves PREFIX_DRAFT=auto to
        // off (cold DFlash2) matching `cuteafd plan`, while explicit `on` still resolves true so
        // startup validation fails closed.
        for mode in ["spark", "spark-ddr5", "host-ddr5"] {
            let auto = PrefixCli::parse_from(["serve-qwen4", "--kv-tier", mode]);
            assert_eq!(auto.prefix.prefix_draft, PrefixDraft::Auto);
            assert!(
                !auto.prefix.keeps_draft_for("qwen4_moe"),
                "KV_TIER={mode} with default PREFIX_DRAFT=auto must resolve off for cold DFlash2"
            );

            let explicit_on = PrefixCli::parse_from([
                "serve-qwen4",
                "--kv-tier",
                mode,
                "--prefix-draft",
                "on",
            ]);
            assert!(
                explicit_on.prefix.keeps_draft_for("qwen4_moe"),
                "KV_TIER={mode} with explicit PREFIX_DRAFT=on must stay true so startup fails closed"
            );
        }
    }
}
