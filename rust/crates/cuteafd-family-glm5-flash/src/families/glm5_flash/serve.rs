//! OpenAI-compatible API over the GLM 5.3 Flash engine via the shared scheduler
//! (`crate::shared::qwen::scheduler`), which owns admission, batching, prefix-point
//! planning, token selection, xgrammar constrained speculation, and stats publication.
//!
//! KDA layers advance recurrent state that a rejected draft cannot simply drop, so a
//! speculative verify step (`GlmfEngine::verify_device(..., true)`) leaves the KDA
//! state at the step's start and records per-row replay inputs, and `GlmfBackend::accept`
//! seals completed BMS pages, replays kept rows (`GlmfEngine::commit`), updates the
//! DFlash2/dSpark drafter context, and ticks the step-boundary online expert cache.
//!
//! Prefix cache (`cuteafd_engine::prefix` over `super::prefix::GlmfPrefix`): exact
//! frontier restores (`ReuseRule::EXACT`) carrying KDA positional marks (`Arena` or
//! `Pool`) and optional host-tier retention.
use super::engine::{with_retirement, GlmfEngine, GlmfPlacement, UNIT_ROWS};
use super::prefix::{GlmfPrefix, PrefixMarks};
use super::Opened;
use crate::shared::console;
use crate::shared::prefill_share::DecodeShareArgs;
use crate::shared::prefix::{HostCopyEngine, PrefixArgs, Toggle};
use crate::shared::probe;
use crate::shared::qwen::scheduler::{self, DraftSeq, DraftState as _, DraftTiming, Drafts, PrefillSeq, Prompt, Verified};
use crate::shared::speculation::dflash::{ContextRow, DraftSeq as DflashSeq, RingSpan, TAP_ROWS};
use crate::shared::token_io::{DeviceLogits, SelectBatch, TokenSelector};
use anyhow::{Context, Result};
use cuteafd_api::openai::chat::glm5::{GlmEncoding, GlmThinkingOff};
use cuteafd_api::openai::{ModelEncoding, ModelProfile, NativeRequest};
use cuteafd_engine::media::{EmbeddingCache, EncodeJob, MediaAdmission, RequestMedia};
use cuteafd_engine::prefix::{PrefixCache, PrefixConfig, PrefixFamily, RefPagePool};
use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

#[derive(Debug, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub engine: super::EngineArgs,
    #[arg(long, default_value = "0.0.0.0:8000")]
    pub listen: String,
    /// Sequences decoding at once (each holds two KDA state slots).
    #[arg(long)]
    pub max_sequences: Option<usize>,
    /// Public model id; defaults to the snapshot's Hugging Face id.
    #[arg(long)]
    pub model_id: Option<String>,
    /// How a request that turns thinking off renders: empty (strictly off,
    /// an empty think block after the default Max effort) or low (the
    /// template's Low effort, think block open, a short plan as reasoning).
    #[arg(long, env = "CUTEAFD_GLM_THINKING_OFF", default_value = "empty")]
    pub thinking_off: GlmThinkingOff,
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)]
    pub decode_share: DecodeShareArgs,
    #[command(flatten)]
    pub prefix: PrefixArgs,
    #[command(flatten)]
    pub loop_abort: crate::shared::loop_abort::LoopAbortArgs,
    /// Resolved global vision policy, assigned before dispatch.
    #[arg(skip = cuteafd_loader_plan::plan::MediaMode::Auto)]
    pub vision: cuteafd_loader_plan::plan::MediaMode,
    /// Explicit vendor template source for vision: cached HF id or snapshot directory.
    #[arg(long)]
    pub chat_template_from: Option<String>,
    /// Host embedding-cache quota; default min(8 GiB, 5% RAM).
    #[arg(long, value_parser = crate::shared::prefix::parse_bytes)]
    pub media_cache_bytes: Option<u64>,
    /// Admitted resident Spark encoder endpoints, in replica order.
    #[arg(long)]
    pub vision_peers: Option<String>,
    /// Physical Spark ranks from the solved media roles, in endpoint order.
    #[arg(long, requires = "vision_peers")]
    pub vision_peer_ranks: Option<String>,
    /// Shared planner admission hash (required with --vision-peers).
    #[arg(long, requires = "vision_peers")]
    pub encoder_plan_hash: Option<String>,
    /// Snapshot revision used in the encoder handshake.
    #[arg(long, requires = "vision_peers")]
    pub encoder_revision: Option<String>,
    #[command(flatten)]
    pub console: console::ConsoleArgs,
    #[command(flatten)]
    pub api: crate::shared::api::ApiArgs,
}

pub use crate::shared::serve::model_id;

/// Automatic vision for a checkpoint that ships a tower but cannot mark images from its own files
/// (`GlmEncoding::vision_template_gap`): text only, with the note to log. An explicit placement, an
/// explicit template source and a checkpoint without a tower are returned as given; serving still
/// refuses an explicit placement its template cannot serve.
pub fn auto_vision(
    mode: cuteafd_loader_plan::plan::MediaMode,
    snapshot: &Path,
    template_from: Option<&str>,
) -> Result<(cuteafd_loader_plan::plan::MediaMode, Option<String>)> {
    use cuteafd_loader_plan::plan::MediaMode;
    if mode != MediaMode::Auto || template_from.is_some() || super::media::vision_config(mode, snapshot)?.is_none() {
        return Ok((mode, None));
    }
    let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
        snapshot,
        cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
    )?;
    auto_vision_view(mode, &view, template_from)
}

pub fn auto_vision_view(
    mode: cuteafd_loader_plan::plan::MediaMode,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    template_from: Option<&str>,
) -> Result<(cuteafd_loader_plan::plan::MediaMode, Option<String>)> {
    use cuteafd_loader_plan::plan::MediaMode;
    if mode != MediaMode::Auto || template_from.is_some() || super::media::vision_config_view(mode, view)?.is_none() {
        return Ok((mode, None));
    }
    Ok(match GlmEncoding::vision_template_gap_with_config(view.snapshot(), &view.config()?)? {
        Some(gap) => (
            MediaMode::Off,
            Some(format!(
                "VISION=auto serves text only (vision off): {gap}; \
                set CHAT_TEMPLATE_FROM=<HF id or snapshot> to the vendor template to serve images"
            )),
        ),
        None => (mode, None),
    })
}

pub(super) fn resolve_serving_capacity(engine_args: &mut super::EngineArgs, max_sequences: usize) {
    engine_args.slots = cuteafd_core::concurrency::state_slots(max_sequences as u64) as usize;
    (engine_args.draft_context_slots, engine_args.draft_sequences) =
        draft_capacity(max_sequences, engine_args.draft_sequences, engine_args.draft_context_slots);
    cuteafd_bench::context::set_resolved("max-sequences", &max_sequences.to_string());
    cuteafd_bench::context::set_resolved(
        "draft-fp8",
        if engine_args.draft.is_some() {
            if engine_args.draft_fp8 == Some(false) { "false" } else { "true" }
        } else {
            "unused"
        },
    );
    cuteafd_bench::context::set_resolved("slots", &engine_args.slots.to_string());
    cuteafd_bench::context::set_resolved("draft-sequences", &engine_args.draft_sequences.to_string());
    cuteafd_bench::context::set_resolved(
        "draft-context-slots",
        &engine_args.draft_context_slots.unwrap_or(0).to_string(),
    );
}

pub(super) fn resolve_decode_rows(
    engine_args: &mut super::EngineArgs,
    max_sequences: usize,
    draft_length: Option<usize>,
) -> Result<u32> {
    let verify_rows = cuteafd_loader_plan::plan::resolve_decode_rows(
        "glm5_flash",
        cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
            // BMS pages (#419 stage 1) have no wide-decode writer: an unset value resolves to 64.
            requested: engine_args
                .decode_rows
                .as_option()
                .or_else(|| engine_args.mla_kv_cache.is_bms().then_some(super::engine::DECODE_ROWS as u32)),
            concurrency: max_sequences as u64,
            decode_lanes: 1,
            rtx_gpus: 1 + usize::from(engine_args.split_device.is_some()),
            draft_length: if engine_args.draft.is_some() {
                draft_length.map(|n| n as u32)
            } else {
                Some(0)
            },
        },
    )?;
    engine_args.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::explicit(verify_rows);
    cuteafd_bench::context::set_resolved("decode-rows", &verify_rows.to_string());
    Ok(verify_rows)
}

pub async fn run_serve(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    args.draft_length.report_inactive(args.engine.draft.is_some());
    let max_sequences =
        crate::shared::memory::budget::serving_concurrency(args.max_sequences, &args.engine.native_lib, args.engine.device)?;
    cuteafd_core::concurrency::validate("glm5_flash", max_sequences as u64)?;
    resolve_decode_rows(&mut args.engine, max_sequences, args.draft_length.draft_length)?;
    args.prefix.resolve_entries(max_sequences);
    let api = args.api.load()?;
    args.engine.saved_use = args.api.saved_use();
    let snapshot: PathBuf = args.engine.snapshot.clone();
    let selected_view = args
        .engine
        .attention
        .selected_view
        .clone()
        .map(Ok)
        .unwrap_or_else(|| args.engine.attention.select(&snapshot))?;
    args.engine.attention.selected_view = Some(selected_view.clone());
    let encoding = if super::media::vision_config_view(args.vision, &selected_view)?.is_none() {
        GlmEncoding::from_snapshot_with_config(&snapshot, &selected_view.config()?)?
    } else {
        GlmEncoding::from_snapshot_for_vision_with_config(
            &snapshot,
            &selected_view.config()?,
            args.chat_template_from.as_deref(),
            None,
        )?
    }
    .with_thinking_off(args.thinking_off);
    if let Some(provenance) = encoding.template_provenance() {
        tracing::info!(chat_template = %serde_json::to_string(provenance)?, "GLM Flash chat template selected");
    }
    let mut profile = ModelProfile::new(
        args.model_id.clone().or_else(|| model_id(&snapshot)).context("model id")?,
        ModelEncoding::Glm(Arc::new(encoding)),
    );
    profile.trace_prefill = true;
    let (queue, receive) =
        mpsc::channel::<NativeRequest>(cuteafd_core::concurrency::queue_depth(max_sequences as u64) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let mut engine_args = args.engine.clone();
    resolve_serving_capacity(&mut engine_args, max_sequences);
    let (worker_stats, decode_share, draft_length) = (stats.clone(), args.decode_share, args.draft_length);
    let prefix = args.prefix.clone();
    let layout = console_layout(&args, &profile.id, max_sequences, None);
    let vision = args.vision;
    let remote = super::media::remote_from_args(&args)?;
    let media_cache_bytes = args.media_cache_bytes;
    let worker = tokio::task::spawn_blocking(move || {
        serve_worker(
            engine_args,
            receive,
            ready_tx,
            worker_stats,
            max_sequences,
            draft_length,
            decode_share,
            prefix,
            vision,
            media_cache_bytes,
            remote,
            layout,
            args.console.console_text,
            args.loop_abort.config(),
        )
    });
    let (max_context, media, hub) = ready_rx.await.context("engine failed before it was ready")??;
    let limits = args.prefix.reserve.limits(max_context)?;
    if let Some((preparer, health)) = media {
        profile = profile.with_loaded_vision(preparer);
        profile.vision_health = health;
    }
    cuteafd_bench::context::phase("engine loaded");
    let router = cuteafd_api::openai::router_for_model(
        queue,
        limits,
        stats,
        Duration::from_secs(25),
        hub.clone(),
        api.serve(profile.clone(), &snapshot)?,
    );
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    // The ready ledger (placement gate): one report at readiness, before any request captures
    // lazy graphs or loads more code.
    crate::shared::memory_report::log("ready");
    tracing::info!(listen = %args.listen, model = %profile.id, "GLM 5.3 Flash API is ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "glm5_flash") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "glm5_flash").await?;
    Ok(())
}

/// What the live console shows for GLM 5.3 Flash.
fn console_layout(
    args: &ServeArgs,
    model: &str,
    max_sequences: usize,
    speculator: Option<console::Speculator>,
) -> console::Layout {
    use console::{Color::*, StepGroup};
    let mut layout = console::Layout::new("glm5_flash", model.into(), args.engine.snapshot.clone());
    let sparks = super::peer_count(args.engine.peers.as_deref());
    layout.hardware = console::hardware(
        1 + usize::from(args.engine.split_device.is_some()),
        sparks,
        args.engine.local_experts,
    );
    layout.split = args.engine.split_device.map(|_| "head split".into());
    layout.concurrency = max_sequences;
    layout.speculator = speculator;
    layout.steps = vec![
        StepGroup::new(
            "Decode step",
            "host clock",
            &[
                ("round.cycle", "step", Target),
                ("draft", "block draft + plan", Accepted),
                ("verify", "verify pass + token selection", Target),
                ("emit", "accept + stream", Ink),
                ("commit", "KDA commit + drafter context", Accepted),
            ],
        ),
        StepGroup::new(
            "Verify pass",
            "host clock, engine phases",
            &[
                ("gpu", "GPU until expert exchanges", Rtx),
                ("experts", "Spark expert exchanges", Spark),
            ],
        ),
        StepGroup::layers(),
        StepGroup::admission(false),
    ];
    layout.layers = Some(console::Layers::host_clock());
    layout
}

type VisionReady = Option<(
    Arc<cuteafd_api::openai::media::MediaPreparer>,
    Option<Arc<std::sync::atomic::AtomicBool>>,
)>;

pub(super) fn open_serving(args: &super::EngineArgs, remote_vision: bool) -> Result<Opened> {
    let target = (args.local_experts || args.peers.is_some()) && args.expert_window.is_none() && !remote_vision;
    super::open_selected(args, target)
}

/// `sparks` hold expert layers.
pub(super) fn fitq2_serving_warning(
    args: &super::EngineArgs,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    sparks: usize,
) -> Result<cuteafd_core::unqualified_work::UnqualifiedWorkWarning> {
    // The engine normalizes a private copy. Use the same activation contract for this launch's identity.
    let mut resolved = args.clone();
    let decode = super::fitq2::runtime::resolve_activations(&mut resolved, view)?.decode;
    Ok(cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::serving_warning(
        view.fitq2().context("missing FITQ manifest")?,
        1 + usize::from(args.split_device.is_some()),
        sparks,
        resolved.resolved_decode_rows().try_into()?,
        resolved.fitq_prefill,
        decode,
    ))
}

/// Emit the structured `[UNQUALIFIED_WORK]` warning for unmeasured `EXPERT_SWAP_BOUNDARY` cells on GLM Flash.
pub(super) fn emit_fitq2_expert_swap_warning(
    args: &super::EngineArgs,
    sparks: usize,
    drafting: bool,
) {
    if let Some(warning) =
        cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::expert_swap_unqualified_warning(
            args.expert_swap_boundary,
            sparks,
            drafting,
        )
    {
        warning.emit();
    }
}

#[allow(clippy::too_many_arguments)]
fn serve_worker(
    mut args: super::EngineArgs,
    mut receive: mpsc::Receiver<NativeRequest>,
    ready: tokio::sync::oneshot::Sender<Result<(usize, VisionReady, Arc<cuteafd_api::openai::ConsoleHub>)>>,
    stats: Arc<Mutex<serde_json::Value>>,
    max_sequences: usize,
    draft_length: crate::shared::draft::length::DraftLength,
    decode_share: DecodeShareArgs,
    prefix: PrefixArgs,
    vision: cuteafd_loader_plan::plan::MediaMode,
    media_cache_bytes: Option<u64>,
    remote: Option<super::media::RemoteVision>,
    mut layout: console::Layout,
    console_text: bool,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig,
) -> Result<()> {
    args.serving_graph_policy = Some((max_sequences, args.draft.is_some()));
    let lanes = max_sequences;
    // Without entries no mark is taken: pool marks keep no unit back and need no room in the pool.
    let marks = args.prefix_marks.with_entries(prefix.prefix_cache_entries);
    if marks != args.prefix_marks {
        tracing::info!("GLM 5.3 Flash prefix cache off (no entries): no prefix marks, no reserved unit");
        args.prefix_marks = marks;
    }
    cuteafd_bench::context::set_resolved(
        "prefix-marks",
        match args.prefix_marks {
            PrefixMarks::Arena => "arena",
            PrefixMarks::Pool => "pool",
        },
    );
    let opened = match open_serving(&args, remote.is_some()).and_then(|opened| {
        args.prefix_rings = args.kept_ring_bytes(prefix.keeps_draft())?;
        cuteafd_bench::context::set_resolved("prefix-draft", if args.prefix_rings[0] > 0 { "on" } else { "off" });
        Ok(opened)
    }) {
        Ok(opened) => opened,
        Err(error) => {
            let _ = ready.send(Err(anyhow::anyhow!("{error:#}")));
            return Ok(());
        }
    };
    // Either KV admission reserves the mark arena `prefix_cache` will allocate (none: marks in pool units),
    // counted once the engine's layout is known (`with_engine`).
    args.mark_arena = match args.prefix_marks {
        PrefixMarks::Arena => {
            let host_total = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()
                .map_or(u64::MAX, |(total, _)| total);
            let index = if args.index_cache == super::engine::IndexCache::Compact
                && !(args.split_device.is_some() && args.attention_placement == "heads")
            {
                cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact
            } else {
                cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys
            };
            let target_mark = cuteafd_loader_glm5_flash::serving_capacity::glm_flash_budget_mark_bytes(
                &opened.cfg,
                args.layers.unwrap_or(opened.cfg.layers),
                index,
                args.kda_state.bytes() as u64,
            )
            .unwrap_or(0);
            let mark_bytes = args
                .prefix_rings
                .iter()
                .try_fold(target_mark, |sum, &rings| sum.checked_add(rings))
                .context("GLM Flash prefix mark overflow")?;
            let host_geom = cuteafd_core::prefix::HostCacheGeometry {
                unit_rows: 256,
                page_bytes: 1,
                mark_bytes,
                draft_bytes: 0,
                draft_page_bytes: 0,
            };
            super::prefix::ArenaMarks::Rule(prefix.mark_rule_for_host(lanes, host_geom, host_total))
        }
        PrefixMarks::Pool => super::prefix::ArenaMarks::None,
    };
    args.serving_spark_peers = remote
        .as_ref()
        .map_or_else(Vec::new, |remote| remote.capacity_peers(args.peers.as_deref()));
    args.serving_encoder = match super::media::ReadyVision::plan(&args, &opened.view, vision, remote.as_ref()) {
        Ok(encoder) => encoder,
        Err(error) => {
            let _ = ready.send(Err(error));
            return Ok(());
        }
    };
    let bytes = if args.serving_encoder.is_some() {
        let (total, _) = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
        usize::try_from(media_cache_bytes.unwrap_or((8 << 30).min(total / 20)))?
    } else {
        0
    };
    args.serving_prefix = Some(prefix.clone());
    args.serving_media_bytes = bytes as u64;
    let prepared = RefCell::new(None);
    let mut ready = Some(ready);
    let result = opened.with_engine_media(
        &args,
        true,
        |split_device| {
            let vision = super::media::ReadyVision::load(
                &args,
                &opened.view,
                &opened.library,
                vision,
                bytes,
                remote,
                split_device.is_some(),
            )?;
            let records = vision.as_ref().map(|vision| vision.push.records()).unwrap_or_default();
            *prepared.borrow_mut() = vision;
            Ok(records)
        },
        |engine| {
            let mut vision = prepared.borrow_mut().take();
            let media_push = vision.as_mut().map(|vision| std::mem::take(&mut vision.push)).unwrap_or_default();
            layout.speculator = engine.drafter.as_ref().map(|draft| console::Speculator {
                name: if matches!(draft, super::dspark::Drafter::Dspark(_)) {
                    "dSpark"
                } else {
                    "DFlash2"
                }
                .into(),
                positions: draft.drafts(),
                policy: draft_length.label(draft.drafts()),
            });
            let mut hub = Some(console::hub(console_text, || Ok(layout)));
            media_push.commit()?;
            let preparer = vision.as_ref().map(|vision| vision.preparer.clone());
            let encoder = vision.map_or(super::media::Encoder::Off, |vision| vision.encoder);
            let health = encoder.health_handle();
            let mut media = MediaAdmission::new(EmbeddingCache::new(bytes), encoder, 16);
            anyhow::ensure!(engine.weights.layers.len() == engine.cfg.layers, "serve-glmf needs every layer");
            anyhow::ensure!(
                engine.has_expert_homes(),
                "serve-glmf needs an admitted home for every routed layer"
            );
            anyhow::ensure!(
                preparer.is_none() || media.encoder().available(),
                "vision encoder unavailable before readiness"
            );
            let _capture_session = crate::shared::decode_graph::CaptureWatch::session();
            let spark = matches!(engine.experts(), Some(super::engine::Experts::Spark { .. }));
            if opened.view.fitq2().is_some() {
                let sparks = if spark {
                    super::peer_count(args.peers.as_deref())
                } else {
                    0
                };
                fitq2_serving_warning(&args, &opened.view, sparks)?.emit();
                emit_fitq2_expert_swap_warning(&args, sparks, engine.drafter.is_some());
                if let Some(warning) = cuteafd_core::tp_units::fitq_unqualified_spark_world_warning(
                    "glm5_flash",
                    cuteafd_core::ExpertGeometry::GLM5_FLASH.intermediate as usize,
                    sparks,
                ) {
                    warning.emit();
                }
            }
            console::layer_classes(
                engine
                    .weights
                    .layers
                    .iter()
                    .map(|l| console::layer_class(l.dense, spark))
                    .collect(),
            );
            let config = opened.view.config()?;
            let backend = GlmfBackend::new(engine, &opened.view, config, (args.prefix_marks, args.mark_arena));
            let drafts = engine
                .drafter
                .as_ref()
                .map_or(Drafts::None, |drafter| Drafts::Neural { depth: drafter.drafts() });
            scheduler::schedule(
                &backend,
                &args.snapshot,
                &mut receive,
                &stats,
                lanes,
                drafts,
                draft_length,
                engine.cfg.eos.clone(),
                decode_share,
                &prefix,
                loop_abort,
                args.token_io.token_select,
                &mut media,
                preparer.as_deref(),
                crate::shared::gpu_turn::process_paired_turn(),
                || {
                    // Ready once the prefix cache and the token selector exist; the API task logs the
                    // ready ledger (every start-up allocation) once it binds.
                    if let Some(ready) = ready.take() {
                        let _ = ready.send(Ok((
                            engine.max_context,
                            preparer.clone().map(|p| (p, health.clone())),
                            hub.take().expect("console hub"),
                        )));
                    }
                    Ok(())
                },
            )
        },
    );
    crate::shared::serve::forward_initialization(result, ready.is_some(), "GLM Flash initialization failed", |error| {
        ready
            .take()
            .expect("pending readiness")
            .send(Err(error))
            .map_err(|result| match result {
                Err(error) => error,
                Ok(_) => unreachable!("sent an error"),
            })
    })
}

/// The drafter's context rings and the most sequences of one draft step, for `max_sequences`
/// sequences: the rings given, or one per sequence the scheduler can hold, with the draft batch
/// at most the rings. Each ring is 2,048 rows x 5 layers x K and V x 1,024 BF16 values
/// (41,943,040 B for DFlash2).
pub fn draft_capacity(
    max_sequences: usize,
    draft_sequences: usize,
    context_slots: Option<usize>,
) -> (Option<usize>, usize) {
    cuteafd_loader_plan::draft_representation::flash_serving_draft_limits(
        max_sequences,
        draft_sequences,
        context_slots,
    )
}

/// A drafter ring for a newly admitted sequence that drafts (`wanted`), counting the admissions
/// that found none (they decode without drafts until they finish).
fn take_ring(free: &mut Vec<usize>, wanted: bool, misses: &mut u64) -> Option<usize> {
    if !wanted {
        return None;
    }
    let slot = free.pop();
    if slot.is_none() {
        *misses += 1;
        tracing::warn!(
            misses = *misses,
            "a drafting request was admitted without a drafter ring: it decodes undrafted"
        );
    }
    slot
}

impl scheduler::Placement for GlmfPlacement {
    fn len(&self) -> usize {
        self.len
    }
    fn set_len(&mut self, len: usize) {
        self.len = len;
    }
    fn units(&self) -> &[u32] {
        &self.units
    }
    fn slot(&self) -> i32 {
        self.slot
    }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] {
        self.media.as_ref().map_or(&[], RequestMedia::spans)
    }
}

/// Per-request draft continuation paired with its optional drafter ring slot.
/// When `--draft-context-slots < max_sequences`, a request admitted without a ring
/// reports `pending_rows() == 0` and decodes undrafted cleanly.
#[derive(Default)]
struct GlmfDraftState {
    inner: crate::shared::draft::state::DraftState,
    ring_slot: Option<usize>,
}

impl GlmfDraftState {
    /// Applies the restored drafter ring state at `frontier`: warm (`Some(first)`)
    /// marks the drafter ready immediately so a whole-prompt hit drafts on step 0;
    /// cold (`None`) waits one target step to fill the assigned ring. MiMo
    /// can already draft from the anchor in an empty ring.
    fn restore_context(&mut self, frontier: usize, context_start: Option<usize>) {
        if let Some(first) = context_start {
            self.inner.valid_from = first;
            self.inner.ready = true;
        } else {
            self.inner.restored(frontier);
        }
    }

    /// Updates `valid_from` after a prefill chunk: uses the drafter's actual ring
    /// start when known (including after warm restore or skipped dead chunks).
    fn finish_prefill(&mut self, start: usize, context_start: Option<usize>, next: Option<u32>) {
        if let Some(first) = context_start {
            self.inner.valid_from = first;
            self.inner.ready = true;
            self.inner.anchor = next;
        } else {
            self.inner.extend(start, next);
        }
    }
}

/// Keep the scheduler index when compacting a mixed batch for the drafter.
fn draft_members(sequences: &mut [DraftSeq<'_, GlmfPlacement, GlmfDraftState>]) -> Vec<(usize, DflashSeq)> {
    let mut wanted = Vec::new();
    for (n, seq) in sequences.iter_mut().enumerate() {
        seq.seq.inner.confidence.clear();
        if seq.depth == 0 {
            continue;
        }
        let Some(slot) = seq.seq.ring_slot else { continue };
        if !seq.seq.inner.ready {
            continue;
        }
        let Some(anchor) = seq.seq.inner.anchor else { continue };
        wanted.push((
            n,
            DflashSeq {
                slot,
                anchor,
                position: seq.placement.len,
                valid_from: seq.seq.inner.valid_from,
            },
        ));
    }
    wanted
}

/// Pair a compacted batch of drafter requests with each sequence's clamped draft depth.
fn draft_batch_inputs(
    sequences: &[DraftSeq<'_, GlmfPlacement, GlmfDraftState>],
    batch: &[(usize, DflashSeq)],
    max_draft: usize,
) -> (Vec<DflashSeq>, Vec<usize>) {
    let mut draft_seqs = Vec::with_capacity(batch.len());
    let mut draft_depths = Vec::with_capacity(batch.len());
    for &(n, seq) in batch {
        draft_seqs.push(seq);
        draft_depths.push(sequences[n].depth.min(max_draft));
    }
    (draft_seqs, draft_depths)
}

/// Write one draft batch back to its original scheduler indices, preserving token/confidence alignment.
fn apply_draft_batch(
    sequences: &mut [DraftSeq<'_, GlmfPlacement, GlmfDraftState>],
    batch: &[(usize, DflashSeq)],
    drafts: Vec<crate::shared::speculation::dflash::Draft>,
    out: &mut [Vec<u32>],
) -> Result<()> {
    anyhow::ensure!(
        drafts.len() == batch.len(),
        "{} drafts for {} sequences",
        drafts.len(),
        batch.len()
    );
    for (&(n, _), mut draft) in batch.iter().zip(drafts) {
        let depth = sequences[n].depth.min(draft.tokens.len());
        draft.tokens.truncate(depth);
        draft.confidence.truncate(depth);
        sequences[n].seq.inner.confidence = draft.confidence;
        out[n] = draft.tokens;
    }
    Ok(())
}

/// What a verify round leaves of the requests that go on or whose turn is retained: a turn snapshot
/// holds the KDA state and the drafter's context at the kept length, so a finished request commits
/// its last rows to both as well.
#[derive(Debug, Default, PartialEq, Eq)]
struct Kept {
    /// KDA slot, first verified row and kept rows.
    commits: Vec<(i32, usize, usize)>,
    context: Vec<ContextRow>,
}

impl Kept {
    fn from_verified(verified: &[Verified<'_, GlmfPlacement, GlmfDraftState, ()>]) -> Self {
        let mut round = Kept::default();
        for v in verified.iter() {
            if let Some((keep, _)) = v.kept {
                let ring = v.neural.then_some(v.seq.ring_slot).flatten();
                round.keep(v.placement.slot, ring, v.first_row, v.start, keep);
            }
        }
        round
    }

    /// `rows` verified rows of a request from verify row `offset` on, at positions from `start` on.
    fn keep(&mut self, kda: i32, ring: Option<usize>, offset: usize, start: usize, rows: usize) {
        self.commits.push((kda, offset, rows));
        self.context.extend(
            ring.into_iter()
                .flat_map(|slot| (0..rows).map(move |r| ContextRow { tap_row: offset + r, slot, position: start + r })),
        );
    }
}

impl scheduler::DraftState for GlmfDraftState {
    fn pending_rows(&self) -> usize {
        if self.ring_slot.is_none() {
            0
        } else {
            self.inner.pending_rows()
        }
    }
    fn close(&mut self, token: u32) {
        self.inner.close(token);
    }
    fn restored(&mut self, frontier: usize) {
        self.inner.restored(frontier);
    }
}

fn check_append(placement: &GlmfPlacement, rows: usize, pool: &RefPagePool) -> Result<()> {
    anyhow::ensure!(rows > 0, "a GLM Flash step without rows for slot {}", placement.slot);
    anyhow::ensure!(
        pool.page_rows() == UNIT_ROWS,
        "GLM Flash cache has pages of {} rows, not units of {UNIT_ROWS}",
        pool.page_rows()
    );
    for unit in placement.len / UNIT_ROWS..(placement.len + rows).div_ceil(UNIT_ROWS) {
        let id = *placement.units.get(unit).with_context(|| {
            format!("GLM Flash slot {} has no unit for row {}", placement.slot, unit * UNIT_ROWS)
        })?;
        anyhow::ensure!(
            (id as usize) < pool.capacity() && pool.refs(id) == 1,
            "GLM Flash would write unit {id}, which others read"
        );
    }
    Ok(())
}

fn first_prefill_sample<T>(seen: &Cell<[bool; 2]>, has_media: bool, sample: impl FnOnce() -> T) -> Option<T> {
    let index = usize::from(has_media);
    let mut kinds = seen.get();
    if kinds[index] {
        return None;
    }
    kinds[index] = true;
    seen.set(kinds);
    Some(sample())
}

fn prefill_memory_sample() -> serde_json::Value {
    use cuteafd_ffi::memory_ledger::{snapshot, Space};
    let runtime = cuteafd_ffi::memory_ledger::current_cuda_memory_snapshot();
    let ledger = snapshot();
    let device = runtime.as_ref().and_then(|r| r["device"].as_i64());
    let tracked =
        device.map(|device| ledger.total(Space::Device, device as i32) + ledger.total(Space::Managed, device as i32));
    serde_json::json!({"cuda_runtime": runtime, "tracked_device_and_managed_bytes": tracked})
}

/// Snapshots with what the drafter's rings in their marks hold.
type GlmfCache<'a> = PrefixCache<HostCopyEngine<'a>, RingSpan>;

/// The prefix cache over `engine` (always present: with zero entries it is the page allocator),
/// its marks in pool units or in the mark arena `arena`, sized by its rule over the engine's own
/// marks: the `engine.mark_slots` the KV admission reserved ([`super::prefix::ArenaMarks::slots_on`]).
fn prefix_cache<'e, 'a>(
    engine: &'e GlmfEngine<'a>,
    args: &PrefixArgs,
    (marks, arena): (PrefixMarks, super::prefix::ArenaMarks),
) -> Result<(GlmfPrefix<'e, 'a>, GlmfCache<'a>)> {
    let args = &args.with_scoring(64, engine.prefill_rows, engine.cfg.vocab_size)?;
    let entries = args.prefix_cache_entries;
    anyhow::ensure!(
        args.prefix_partial == Toggle::Off,
        "GLM 5.3 Flash restores exact snapshots only (KDA state)"
    );
    let family = GlmfPrefix::new(engine, marks, args.keeps_draft(), |mark| arena.slots(mark))?;
    anyhow::ensure!(
        family.slots() == engine.mark_slots,
        "the prefix mark arena holds {} marks of {} B, the KV admission reserved {}",
        family.slots(),
        family.mark_bytes(),
        engine.mark_slots
    );
    let host = engine
        .admitted_host
        .clone()
        .map(|config| {
            HostCopyEngine::registered_with_owners(engine.library, &family.buffers(), family.arena_owners())
                .map(|copy| (config, copy))
        })
        .transpose()?;
    let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
    let layout = family.layout();
    if marks == PrefixMarks::Pool && host.is_none() && entries > 0 {
        tracing::info!(
            "GLM 5.3 Flash pool marks without the host tier: snapshots the pool evicts are dropped \
            (--host-cache-bytes auto keeps them in RAM)"
        );
    }
    let config = PrefixConfig {
        entries: args.table_entries(&layout, family.slots()),
        mark_slots: family.slots(),
        keep_logits: true,
        min_tokens: args.prefix_cache_min_tokens,
    };
    let cache = PrefixCache::new(layout, config, host)?;
    // The pages requests and snapshots share: the pool, without the units pool marks reserve.
    let pages = cache.pool().capacity();
    tracing::info!(
        entries,
        mark_slots = family.slots(),
        mark_bytes = family.mark_bytes(),
        mark_store = ?layout.mark_store,
        page_bytes = layout.page_bytes,
        pages,
        reserved_pages = layout.mark_store.reserved(),
        page_rows = layout.page_rows,
        host_bytes,
        points = ?args.points(),
        "GLM 5.3 Flash prefix cache"
    );
    cuteafd_bench::context::set_kv(
        (pages * layout.page_rows) as u64,
        engine.max_pool_tokens_no_onboard,
        pages as u64,
        &PrefixFamily::record_format(&family).to_string(),
        host_bytes,
    );
    Ok((family, cache))
}

/// Scratch placements are cold, with disjoint units. Release them as one
/// batch so a failed drain or acknowledgement never recycles a subset of
/// the slots. Only retirement failures are terminal. An ordinary probe
/// error still returns every unit and slot to the live scheduler.
fn finish_verify_timing<T>(
    result: Result<T>,
    placements: &[GlmfPlacement],
    free_slots: &mut Vec<i32>,
    retire: impl FnOnce(&[u32]) -> Result<()>,
) -> Result<T> {
    if placements.is_empty() { return result; }
    let units: Vec<_> = placements.iter().flat_map(|p| p.units.iter().copied()).collect();
    if let Err(error) = retire(&units) {
        let slots: Vec<_> = placements.iter().map(|p| p.slot).collect();
        tracing::error!(?slots, error = %format_args!("{error:#}"), "retaining GLM Flash verify-timing scratch");
        return with_retirement(result, Err(error))
            .with_context(|| format!("GLM Flash verify-timing scratch retained for slots {slots:?}"));
    }
    free_slots.extend(placements.iter().map(|p| p.slot));
    result
}

/// The serving decode path the verify-timing probe drives.
struct TimingTarget<'r, 'e, 'a> {
    engine: &'r GlmfEngine<'e>,
    library: &'r cuteafd_ffi::NativeLibrary,
    selector: &'r mut TokenSelector<'a>,
    logits: Option<DeviceLogits>,
}

impl probe::verify_timing::VerifyTarget for TimingTarget<'_, '_, '_> {
    type Placement = GlmfPlacement;
    fn prefill(&mut self, placement: &mut GlmfPlacement, tokens: &[u32]) -> Result<()> {
        self.engine
            .prefill_device(placement, tokens)?
            .context("verify timing needs every layer")?;
        Ok(())
    }
    fn verify(
        &mut self,
        step: &mut [(&mut GlmfPlacement, usize)],
        tokens: &[u32],
        forced: Option<usize>,
    ) -> Result<probe::verify_timing::Buckets> {
        let (logits, buckets) = self.engine.verify_timing_device(step, tokens, forced)?;
        self.logits = Some(logits.context("verify timing needs every layer")?);
        Ok(buckets)
    }
    fn select(&mut self, batch: &SelectBatch) -> Result<usize> {
        Ok(self
            .selector
            .select(self.logits.as_ref().context("selection before a verify")?, batch)?
            .len())
    }
    fn synchronize(&mut self) -> Result<()> {
        self.engine.synchronize()
    }
    fn len(placement: &GlmfPlacement) -> usize {
        placement.len
    }
    // A speculative step leaves the KDA state at the start; a plain one (one row per request)
    // advances it in place, which only changes this scratch slot's later timing inputs.
    fn reset(placement: &mut GlmfPlacement, len: usize) {
        (placement.len, placement.kda_len) = (len, len);
    }
    fn replay_ready(&self) -> bool {
        self.engine.production_replay_ready()
    }
}

/// Sanitize encoder failures before sending them to clients while logging the
/// detailed transport or worker cause server-side.
fn glmf_media_failure(error: cuteafd_engine::media::MediaError) -> cuteafd_api::openai::NativeFailure {
    if let cuteafd_engine::media::MediaError::Encoder(reason) = &error {
        tracing::warn!(%reason, "GLM Flash vision encoder failed");
    }
    super::media::failure(error)
}

/// GLM 5.3 Flash adapter for `crate::shared::qwen::scheduler::Backend`.
struct GlmfBackend<'e, 'a> {
    engine: &'e GlmfEngine<'a>,
    view: &'e cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    config: serde_json::Value,
    marks: (PrefixMarks, super::prefix::ArenaMarks),
    profile: RefCell<[f64; 2]>,
    free_draft_slots: RefCell<Vec<usize>>,
    kda_to_draft_slot: RefCell<Vec<Option<usize>>>,
    ring_misses: Cell<u64>,
    draft_plans: RefCell<Vec<(usize, Vec<usize>)>>,
    first_prefill_seen: Cell<[bool; 2]>,
    memory_boundaries: RefCell<Vec<serde_json::Value>>,
}

impl<'e, 'a> GlmfBackend<'e, 'a> {
    fn new(
        engine: &'e GlmfEngine<'a>,
        view: &'e cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        config: serde_json::Value,
        marks: (PrefixMarks, super::prefix::ArenaMarks),
    ) -> Self {
        let free_draft_slots = engine
            .drafter
            .as_ref()
            .map_or(Vec::new(), |d| (0..d.slots()).rev().collect());
        Self {
            engine,
            view,
            config,
            marks,
            profile: RefCell::new([0.0; 2]),
            free_draft_slots: RefCell::new(free_draft_slots),
            kda_to_draft_slot: RefCell::new(vec![None; engine.slots]),
            ring_misses: Cell::new(0),
            draft_plans: RefCell::new(vec![(0, Vec::new()); engine.slots]),
            first_prefill_seen: Cell::new([false; 2]),
            memory_boundaries: RefCell::new(Vec::new()),
        }
    }

    fn sync_profile(&self) {
        let mut engine_profile = self.engine.profile.borrow_mut();
        let mut out = self.profile.borrow_mut();
        out[0] += engine_profile[0];
        out[1] += engine_profile[1];
        *engine_profile = [0.0; 3];
    }

    fn draft_context_end(&self, slot: i32, start: usize, fallback_end: usize) -> usize {
        if let Ok(index) = usize::try_from(slot) {
            if let Some((end, points)) = self.draft_plans.borrow().get(index) {
                return crate::shared::speculation::next_context_frontier((*end).max(fallback_end), points, start);
            }
        }
        fallback_end
    }
}

impl<'e, 'a> scheduler::Backend<'a> for GlmfBackend<'e, 'a> {
    type Placement = GlmfPlacement;
    type Draft = GlmfDraftState;
    type History = ();
    type Coordinates = ();
    type Encoder = super::media::Encoder;
    type Meta = RingSpan;
    type Prefix = GlmfPrefix<'e, 'a>;

    fn geometry(&self) -> scheduler::Geometry {
        scheduler::Geometry {
            family: "glm5_flash",
            vocab_size: self.engine.cfg.vocab_size,
            max_context: self.engine.max_context,
            slots: self.engine.slots,
            prefill_rows: self.engine.prefill_capacity(),
            decode_rows: self.engine.verify_rows,
        }
    }

    fn message_starts(&self) -> &[&str] {
        &crate::shared::serve::GLM_MESSAGE_STARTS
    }

    fn user_header(&self) -> Option<(&str, &str)> {
        Some(crate::shared::prefix::GLM_USER)
    }

    fn shared_start_by_default(&self) -> bool { true }

    fn system_fingerprint(&self) -> Option<String> {
        Some(self.view.fingerprint().to_owned())
    }

    fn extend_stats(&self, stats: &mut serde_json::Value, idle: bool) {
        stats["draft_ring_misses"] = self.ring_misses.get().into();
        // Idle checkpoints only: never sample the process ledger on the decode hot path.
        if idle {
            use cuteafd_ffi::memory_ledger::{snapshot, Space};
            let ledger = snapshot();
            let devices: Vec<_> = ledger
                .devices()
                .into_iter()
                .map(|device| {
                    serde_json::json!({
                        "device": device,
                        "device_bytes": ledger.total(Space::Device, device),
                        "managed_bytes": ledger.total(Space::Managed, device),
                        "device_by_scope": ledger.by_scope(Space::Device, device),
                        "managed_by_scope": ledger.by_scope(Space::Managed, device),
                    })
                })
                .collect();
            stats["memory_ledger"] = serde_json::json!({
                "devices": devices,
                "cuda_runtime": cuteafd_ffi::memory_ledger::current_cuda_memory_snapshot(),
                "first_prefill_boundaries": self.memory_boundaries.borrow().as_slice(),
                "pinned_bytes": ledger.rows.iter().filter(|r| r.key.space == Space::Pinned).map(|r| r.bytes).sum::<usize>(),
                "scope": "idle live allocations tracked through NativeLibrary; runtime contexts, modules, cuBLAS and graph executables excluded",
            });
        }
    }

    fn supports_verify_timing(&self) -> bool {
        true
    }

    fn run_verify_timing(
        &self,
        family: &GlmfPrefix<'e, 'a>,
        cache: &mut GlmfCache<'a>,
        selector: &mut TokenSelector<'a>,
        free_slots: &mut Vec<i32>,
        tokens: &[u32],
        timing: &cuteafd_api::openai::probe::verify_timing::VerifyTiming,
    ) -> Result<cuteafd_api::openai::probe::verify_timing::VerifyTimingRecord> {
        let mut placements: Vec<GlmfPlacement> = Vec::new();
        let result = (|| -> Result<cuteafd_api::openai::probe::verify_timing::VerifyTimingRecord> {
            let capacity = timing.context + timing.max_rows() + 1;
            anyhow::ensure!(capacity < self.engine.max_context, "verify timing rows exceed the context");
            anyhow::ensure!(
                timing.sequences() <= free_slots.len(),
                "verify timing needs {} KDA slots, {} free",
                timing.sequences(),
                free_slots.len()
            );
            for _ in 0..timing.sequences() {
                let need = cache.pool().need_for(0..cache.pool().pages_for(capacity));
                anyhow::ensure!(
                    cache.pool().fits(need),
                    "verify timing scratch units do not fit the free pool without eviction"
                );
                let kda = free_slots.pop().context("KDA slot")?;
                match cache.admit_cold(family, capacity, capacity, |units| GlmfPlacement::new(units, kda)) {
                    Ok(admitted) => placements.push(admitted.placement),
                    Err(error) => {
                        free_slots.push(kda);
                        return Err(anyhow::anyhow!("{error:#}"));
                    }
                }
            }
            let mut target = TimingTarget {
                engine: self.engine,
                library: self.engine.library,
                selector,
                logits: None,
            };
            let library = target.library;
            probe::verify_timing::run(&mut target, Some(library), "glm5_flash", timing, tokens, &mut placements)
        })();
        finish_verify_timing(result, &placements, free_slots, |units| {
            // Both the submission guard and a failed remote acknowledgement
            // close the engine. The scheduler then fails every pending client.
            self.guard_step_consumer(|| self.engine.synchronize())?;
            for _ in &placements { family.finish_request()?; }
            // PrefixCache drains pending copies before changing any refcount.
            // A failed copy fence is terminal too. Retire compute and links
            // before quarantining the cache to prevent another copy drain.
            if let Err(error) = cache.release(family, units) {
                let shutdown = self.engine.shutdown_submission();
                self.engine.retain_serving_storage();
                return with_retirement(Err(error.into()), shutdown);
            }
            Ok(())
        })
    }

    fn library(&self) -> &'a cuteafd_ffi::NativeLibrary {
        self.engine.library
    }

    fn profile(&self) -> &RefCell<[f64; 2]> {
        &self.profile
    }

    fn prefix_cache(
        &self,
        args: &PrefixArgs,
        _lanes: usize,
    ) -> Result<(GlmfPrefix<'e, 'a>, GlmfCache<'a>)> {
        prefix_cache(self.engine, args, self.marks)
    }

    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        super::media::prepare(
            job,
            tokens,
            &self.config,
            self.engine.cfg.vocab_size,
            self.engine.cfg.hidden,
            self.engine.max_context,
        )
    }

    fn media_failure(
        &self,
        error: cuteafd_engine::media::MediaError,
    ) -> cuteafd_api::openai::NativeFailure {
        glmf_media_failure(error)
    }

    fn probe_features(
        &self,
        prompt: &Prompt,
        media: &mut RequestMedia,
        cache: &mut EmbeddingCache,
        _snapshot: &Path,
    ) -> Result<()> {
        super::media::probe_features(prompt, media, cache, self.view)
    }

    fn coordinates(&self, tokens: &[u32], _job: &NativeRequest, media: &RequestMedia) -> Result<()> {
        anyhow::ensure!(
            media.prompt_len() == tokens.len(),
            "GLM Flash media spans for {} tokens in a prompt of {}",
            media.prompt_len(),
            tokens.len()
        );
        Ok(())
    }

    fn prepare_admit(&self, slot: i32, neural: bool) -> Result<()> {
        // The scheduler still owns the slot and has allocated no KV units.
        // Fail before touching a retained ring, including a stale mapping.
        self.engine.require_live()?;
        let slot_idx = usize::try_from(slot).context("invalid KDA slot")?;
        if let Some(stale) = self.kda_to_draft_slot.borrow_mut().get_mut(slot_idx).and_then(Option::take) {
            self.free_draft_slots.borrow_mut().push(stale);
        }
        let mut misses = self.ring_misses.get();
        let ring = take_ring(
            &mut self.free_draft_slots.borrow_mut(),
            self.engine.drafter.is_some() && neural,
            &mut misses,
        );
        self.ring_misses.set(misses);
        if let (Some(drafter), Some(ring)) = (self.engine.drafter.as_ref(), ring) {
            if let Err(error) = drafter.reset_context(ring) {
                self.free_draft_slots.borrow_mut().push(ring);
                return Err(error);
            }
        }
        if let Some(entry) = self.kda_to_draft_slot.borrow_mut().get_mut(slot_idx) {
            *entry = ring;
        }
        Ok(())
    }

    fn abort_admit(&self, slot: i32) {
        if self.engine.require_live().is_err() { return; }
        if let Ok(slot_idx) = usize::try_from(slot) {
            if let Some(ring) = self.kda_to_draft_slot.borrow_mut().get_mut(slot_idx).and_then(Option::take) {
                self.free_draft_slots.borrow_mut().push(ring);
            }
        }
    }

    fn placement(&self, units: Vec<u32>, slot: i32) -> GlmfPlacement {
        let ring = usize::try_from(slot)
            .ok()
            .and_then(|idx| self.kda_to_draft_slot.borrow().get(idx).copied().flatten());
        GlmfPlacement { ring, ..GlmfPlacement::new(units, slot) }
    }

    fn bind_request(
        &self,
        placement: &mut GlmfPlacement,
        _: (),
        media: RequestMedia,
        tokens: &[u32],
        resume: usize,
    ) -> Result<()> {
        anyhow::ensure!(
            resume <= tokens.len() && placement.len == resume && placement.kda_len == resume,
            "GLM Flash request resumes at {resume}, but slot {} is at len={} kda_len={}",
            placement.slot,
            placement.len,
            placement.kda_len
        );
        placement.media = Some(media);
        if let Ok(slot) = usize::try_from(placement.slot) {
            if let Some(plan) = self.draft_plans.borrow_mut().get_mut(slot) {
                *plan = (tokens.len(), Vec::new());
            }
        }
        Ok(())
    }

    fn history(&self, _: &GlmfPlacement) {}

    fn restore_draft(
        &self,
        placement: &GlmfPlacement,
        frontier: usize,
        _tokens: &[u32],
        draft: &mut GlmfDraftState,
    ) -> Result<()> {
        draft.ring_slot = placement.ring;
        let context = self
            .engine
            .drafter
            .as_ref()
            .zip(placement.ring)
            .map_or(Ok(None), |(drafter, ring)| drafter.context_start(ring, frontier))?;
        draft.restore_context(frontier, context);
        Ok(())
    }

    fn plan_draft_context(&self, placement: &GlmfPlacement, end: usize, points: &[usize]) -> Result<()> {
        let slot = usize::try_from(placement.slot).context("invalid KDA slot")?;
        if let Some(entry) = self.draft_plans.borrow_mut().get_mut(slot) {
            *entry = (end, points.to_vec());
        }
        Ok(())
    }

    fn require_live(&self) -> Result<()> {
        self.engine.require_live()
    }

    fn poll_idle(&self) -> Result<()> {
        crate::shared::decode_graph::CaptureWatch::flush();
        Ok(())
    }

    fn prefill_device(
        &self,
        placement: &mut GlmfPlacement,
        tokens: &[u32],
        logit_rows: usize,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        anyhow::ensure!(
            logit_rows <= 1,
            "GLM Flash serving prefill returns at most one logit row; scoring uses prefill_scoring"
        );
        if tokens.is_empty() {
            return Ok(None);
        }
        check_append(placement, tokens.len(), pool)?;
        let has_media = placement.media.as_ref().is_some_and(|m| !m.spans().is_empty());
        let memory_before = first_prefill_sample(&self.first_prefill_seen, has_media, prefill_memory_sample);
        let draft_end = self.draft_context_end(placement.slot, placement.len, placement.len + tokens.len());
        let media = placement.media.clone();
        let result = self.engine.prefill_draft_chunk(placement, tokens, media.as_ref(), draft_end);
        self.sync_profile();
        if let Some(before) = memory_before {
            let boundary = serde_json::json!({
                "kind": if !has_media { "first-text-prefill" } else { "first-media-prefill" },
                "rows": tokens.len(),
                "success": result.is_ok(),
                "before": before,
                "after": prefill_memory_sample(),
                "scope": "first prefill engine/selection/drafter work on serving thread; no extra synchronization; media encoder preparation precedes this boundary",
            });
            tracing::info!(report = %boundary, "GLM Flash first prefill memory boundary");
            self.memory_boundaries.borrow_mut().push(boundary);
        }
        let logits = result?;
        Ok(if logit_rows > 0 { logits } else { None })
    }

    fn streamed_prefill_scoring(&self) -> bool {
        true
    }

    fn prefill_scoring(
        &self,
        placement: &mut GlmfPlacement,
        tokens: &[u32],
        logit_rows: usize,
        position: usize,
        probe: &probe::ProbeRef,
        pool: &RefPagePool,
    ) -> Result<Option<probe::ScoreLogits>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        check_append(placement, tokens.len(), pool)?;
        let media = match placement.media.clone() {
            Some(media) => media,
            None => RequestMedia::new(Vec::new(), self.engine.cfg.hidden, placement.len + tokens.len())?,
        };
        let out = if logit_rows > 1 {
            self.engine
                .prefill_streamed_scoring(placement, tokens, &media, probe::ScoringRows { consumer: probe, position })?
        } else {
            self.engine
                .prefill_media_device(placement, tokens, &media)?
                .map(probe::ScoreLogits::Device)
        };
        self.sync_profile();
        Ok(out)
    }

    fn packed_limits(&self) -> Option<crate::shared::prefill_packing::Limits> {
        if !self.engine.packs_prefill() {
            return None;
        }
        let limits = self.engine.packed_limits();
        Some(crate::shared::prefill_packing::Limits {
            rows: limits.rows,
            chunk_rows: limits.chunk_rows,
            max_context: limits.max_context,
            taps: limits.taps,
        })
    }

    fn packed_table_budget(&self) -> Option<crate::shared::prefill_packing::TableBudget> {
        if !self.engine.packs_prefill() {
            return None;
        }
        let limits = self.engine.packed_limits();
        Some(crate::shared::prefill_packing::TableBudget([
            limits.table_pages,
            limits.table_pool_pages,
        ]))
    }

    fn packed_table_entries(&self, _placement: &GlmfPlacement, end: usize) -> [usize; 2] {
        super::packing::table_entries(end)
    }

    fn prefill_packed(
        &self,
        sequences: &mut [PrefillSeq<'_, GlmfPlacement, GlmfDraftState>],
        pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> crate::shared::prefill_packing::MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        for seq in sequences.iter() {
            anyhow::ensure!(
                seq.start == seq.placement.len,
                "a packed GLM Flash prompt does not start at its end"
            );
            check_append(seq.placement, seq.tokens.len(), pool)?;
        }
        let rows: usize = sequences.iter().map(|s| s.tokens.len()).sum();
        let memory_before = first_prefill_sample(&self.first_prefill_seen, false, prefill_memory_sample);
        let draft_ends: Vec<usize> = sequences
            .iter()
            .map(|seq| self.draft_context_end(seq.placement.slot, seq.start, seq.start + seq.tokens.len()))
            .collect();
        let pass_result = (|| -> Result<Vec<Result<()>>> {
            let mut packed: Vec<(&mut GlmfPlacement, &[u32])> = sequences
                .iter_mut()
                .map(|seq| (&mut *seq.placement, seq.tokens))
                .collect();
            let (segments, outcomes) = self.engine.prefill_packed_draft_ends(&mut packed, &draft_ends, on_logits)?;
            drop(packed);
            if let Some(drafter) = self.engine.drafter.as_ref() {
                for (((seq, segment), &draft_end), outcome) in
                    sequences.iter_mut().zip(&segments).zip(&draft_ends).zip(&outcomes)
                {
                    if outcome.is_ok() && seq.neural {
                        if let Some(slot) = seq.draft.ring_slot {
                            let n = segment.tap_rows;
                            let end = segment.start + segment.rows;
                            if n > 0 && drafter.retain_context_chunk(end - n..end, draft_end) {
                                drafter.update(
                                    &(0..n)
                                        .map(|r| ContextRow {
                                            tap_row: segment.tap_offset + r,
                                            slot,
                                            position: end - n + r,
                                        })
                                        .collect::<Vec<_>>(),
                                )?;
                            }
                            let context = drafter.context_start(slot, seq.placement.len)?;
                            seq.draft.finish_prefill(segment.start, context, seq.next);
                        }
                    }
                }
            }
            Ok(outcomes)
        })();
        self.sync_profile();
        if let Some(before) = memory_before {
            let boundary = serde_json::json!({
                "kind": "first-text-prefill",
                "rows": rows,
                "packed_prompts": sequences.len(),
                "success": pass_result.as_ref().is_ok_and(|outcomes| outcomes.iter().all(Result::is_ok)),
                "before": before,
                "after": prefill_memory_sample(),
                "scope": "first prefill engine/selection/drafter work on serving thread; no extra synchronization; media encoder preparation precedes this boundary",
            });
            tracing::info!(report = %boundary, "GLM Flash first prefill memory boundary");
            self.memory_boundaries.borrow_mut().push(boundary);
        }
        pass_result
    }

    fn verify_device(
        &self,
        sequences: &mut [(&mut GlmfPlacement, &[u32])],
        speculative: bool,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        for (placement, tokens) in sequences.iter() {
            check_append(placement, tokens.len(), pool)?;
        }
        let tokens: Vec<u32> = sequences.iter().flat_map(|(_, t)| t.iter().copied()).collect();
        let mut rows: Vec<(&mut GlmfPlacement, usize)> = sequences
            .iter_mut()
            .map(|(placement, tokens)| (&mut **placement, tokens.len()))
            .collect();
        let logits = self.engine.verify_device(&mut rows, &tokens, speculative)?;
        self.sync_profile();
        Ok(logits)
    }

    fn score_device(
        &self,
        sequences: &mut [(&mut GlmfPlacement, &[u32])],
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        anyhow::ensure!(sequences.len() == 1, "GLM Flash scoring needs one sequence");
        let (placement, chunk) = &mut sequences[0];
        check_append(placement, chunk.len(), pool)?;
        let start = placement.len;
        let media = placement.media.clone();
        let has_media = media.as_ref().is_some_and(|m| !m.spans().is_empty());
        // Pure-text decode scoring and cold replay use production `verify_device` so captured
        // bucketed `*_live` graphs are exercised; image-bearing steps run eager `verify_media_device`.
        let logits = if !has_media {
            self.engine.verify_device(&mut [(&mut **placement, chunk.len())], chunk, false)?
        } else {
            self.engine.verify_media_device(
                &mut [(&mut **placement, chunk.len())],
                chunk,
                media.as_ref().expect("checked"),
            )?
        };
        self.sync_profile();
        self.engine.seal_committed(&[(&**placement, start)])?;
        self.guard_step_consumer(|| self.engine.tick_online_expert_cache())?;
        Ok(logits)
    }

    fn bms_pages(&self) -> bool {
        self.engine.bms_pages()
    }

    fn verify_bucket_rows(&self, rows: usize, _speculative: bool) -> usize {
        rows
    }

    fn verify_attention_trace(
        &self,
        contexts: &[Vec<usize>],
        rows: usize,
    ) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_vec();
        let index_cache = match self.engine.index_cache {
            super::engine::IndexCache::Keys => "keys",
            super::engine::IndexCache::Compact => "compact",
        };
        crate::shared::speculation_trace::Deferred::new(move || {
            serde_json::json!({
                "kind": "glm5_flash_kda_dsa",
                "index_cache": index_cache,
                "rows": rows,
                "contexts": contexts,
            })
        })
    }

    fn prefill_draft(
        &self,
        placement: &GlmfPlacement,
        start: usize,
        chunk: &[u32],
        next: Option<u32>,
        draft: &mut GlmfDraftState,
    ) -> Result<()> {
        self.guard_step_consumer(|| {
            if let (Some(drafter), Some(slot)) = (self.engine.drafter.as_ref(), draft.ring_slot) {
                let n = chunk.len().min(TAP_ROWS);
                let first = start + chunk.len() - n;
                let draft_end = self.draft_context_end(placement.slot, start, placement.len);
                if n > 0 && drafter.retain_context_chunk(first..first + n, draft_end) {
                    drafter.update(
                        &(0..n)
                            .map(|r| ContextRow {
                                tap_row: r,
                                slot,
                                position: first + r,
                            })
                            .collect::<Vec<_>>(),
                    )?;
                }
                let context = drafter.context_start(slot, placement.len)?;
                draft.finish_prefill(start, context, next);
            }
            Ok(())
        })
    }

    fn draft(
        &self,
        sequences: &mut [DraftSeq<'_, GlmfPlacement, GlmfDraftState>],
        timing: &mut DraftTiming,
        _selector: &mut TokenSelector<'_>,
    ) -> Result<Vec<Vec<u32>>> {
        let Some(drafter) = self.engine.drafter.as_ref() else {
            return Ok(vec![Vec::new(); sequences.len()]);
        };
        let started = Instant::now();
        let wanted = draft_members(sequences);
        let max_draft = drafter.drafts();
        let mut out = vec![Vec::new(); sequences.len()];
        for batch in wanted.chunks(drafter.max_batch_sequences()) {
            let (draft_seqs, draft_depths) = draft_batch_inputs(sequences, batch, max_draft);
            match drafter.draft_device_depths(
                &draft_seqs,
                &draft_depths,
                &self.engine.embedding,
                self.engine.draft_head(),
            ) {
                Ok(drafts) => {
                    apply_draft_batch(sequences, batch, drafts, &mut out)?;
                    timing.steps += 1;
                }
                // Drafts only speed decoding up; the step verifies the next tokens alone.
                Err(error) => {
                    // A terminal peer bridge is not a reusable target-only fallback.
                    drafter.require_live()?;
                    tracing::warn!("{} draft failed: {error:#}", drafter.name());
                }
            }
        }
        timing.seconds += started.elapsed().as_secs_f64();
        Ok(out)
    }

    fn draft_batch_limit(&self) -> Option<usize> {
        self.engine
            .drafter
            .as_ref()
            .map(|drafter| drafter.max_batch_sequences())
    }

    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        self.engine
            .drafter
            .as_ref()
            .map_or(cuteafd_core::HeadScore::None, |drafter| drafter.head_kind())
    }

    fn configure_draft_scores(&self, traced: bool, scored: bool) {
        if let Some(drafter) = self.engine.drafter.as_ref() {
            drafter.set_selector_readback(traced, scored);
        }
    }

    fn draft_head<'d>(&self, draft: &'d GlmfDraftState) -> Option<&'d [f32]> {
        (!draft.inner.confidence.is_empty()).then_some(draft.inner.confidence.as_slice())
    }

    fn accept(&self, verified: &mut [Verified<'_, GlmfPlacement, GlmfDraftState, ()>], speculative: bool) -> Result<()> {
        self.guard_step_consumer(|| {
            for v in verified.iter_mut() {
                if let Some((keep, _)) = v.kept {
                    v.placement.len = v.start + keep;
                }
            }
            // Over BMS pages, seal every page this round's host commits completed (at most one per
            // request: the verify clamp), on the engine stream before the KDA/drafter commit, the next
            // step, a turn snapshot, or any release.
            if self.engine.bms_pages() {
                let bms_commits: Vec<(&GlmfPlacement, usize)> = verified
                    .iter()
                    .filter(|v| v.kept.is_some())
                    .map(|v| (&*v.placement, v.start))
                    .collect();
                if !bms_commits.is_empty() {
                    self.engine.seal_committed(&bms_commits)?;
                }
            }
            // A retained finished turn (`v.finished && v.kept.is_some()`) captures both KDA state and
            // the drafter's rings at its kept length, so commit its last verified rows to both.
            let Kept { commits, context } = Kept::from_verified(verified);
            if speculative {
                self.engine.commit(&commits)?;
                for v in verified.iter_mut() {
                    if let Some((keep, _)) = v.kept {
                        v.placement.len = v.start + keep;
                        v.placement.kda_len = v.placement.len;
                    } else {
                        v.placement.len = v.start;
                    }
                }
            }
            if let Some(drafter) = self.engine.drafter.as_ref() {
                if !context.is_empty() {
                    drafter.update(&context)?;
                }
                for v in verified.iter_mut() {
                    if !v.finished {
                        if let Some((_, next)) = v.neural_kept() {
                            if let Some(slot) = v.seq.ring_slot {
                                if let Some(first) = drafter.context_start(slot, v.placement.len)? {
                                    v.seq.inner.valid_from = first;
                                }
                                v.seq.inner.ready = true;
                                v.seq.inner.anchor = Some(next);
                            }
                        }
                    }
                }
            }
            // Step-boundary online expert cache tick (`#1520` Step 3): zero-stall, no-op in `off`/`static`.
            self.engine.tick_online_expert_cache()?;
            Ok(())
        })
    }

    fn guard_step_consumer<T>(&self, body: impl FnOnce() -> Result<T>) -> Result<T> {
        crate::shared::experts::rtx::pair::submit(
            || self.engine.require_live(), || self.engine.shutdown_submission(), body,
        )
    }

    fn shutdown_elastic_vmm(&self, cache: &mut GlmfCache<'a>, family: &GlmfPrefix<'e, 'a>) -> Result<()> {
        scheduler::retire_serving_queues(
            self.engine.library, cache, family,
            || self.engine.shutdown_submission(), || self.engine.retain_serving_storage(),
        )
    }

    fn cancel(&self, placement: &GlmfPlacement) -> Result<()> {
        // A retained engine rejects cancellation before either the drafter ring
        // or the scheduler's pages and KDA slot can return to a free list.
        self.engine.finish_request()?;
        if let Ok(slot) = usize::try_from(placement.slot) {
            if let Some(ring) = self.kda_to_draft_slot.borrow_mut().get_mut(slot).and_then(Option::take) {
                self.free_draft_slots.borrow_mut().push(ring);
            }
            if let Some(plan) = self.draft_plans.borrow_mut().get_mut(slot) {
                plan.1.clear();
            }
        }
        Ok(())
    }

    fn begin_expert_round(&self) -> Result<()> {
        self.guard_step_consumer(|| {
            self.engine.begin_online_expert_round();
            Ok(())
        })
    }

    fn pump_expert_transfers(&self) -> Result<()> {
        self.guard_step_consumer(|| self.engine.pump_online_expert_transfers())
    }

    fn end_expert_round(&self) {
        self.engine.end_online_expert_round();
    }

    fn land_expert_transfers(&self) -> Result<()> {
        self.guard_step_consumer(|| self.engine.land_online_expert_transfers())
    }
}

#[cfg(test)]
mod memory_diagnostics_tests {
    use super::first_prefill_sample;
    use std::cell::Cell;

    #[test]
    fn samples_each_prefill_kind_once_even_when_query_is_unavailable() {
        let seen = Cell::new([false; 2]);
        let calls = Cell::new(0);
        for has_media in [false, false, true, true, false, true] {
            let before = calls.get();
            let sample = first_prefill_sample(&seen, has_media, || {
                calls.set(calls.get() + 1);
                None::<u64>
            });
            assert_eq!(sample.is_some(), calls.get() != before);
        }
        assert_eq!(calls.get(), 2);
        assert_eq!(seen.get(), [true, true]);
    }
}

#[cfg(test)]
mod ring_tests {
    use super::{draft_capacity, take_ring, ContextRow, Kept};

    #[test]
    fn rings_default_to_one_per_sequence_with_the_draft_batch_within_them() {
        // 16 sequences: 16 rings (4 x 41,943,040 B fewer than the 20 of max(20, 16, 5C/4)).
        assert_eq!(draft_capacity(16, 16, None), (Some(16), 16));
        assert_eq!(draft_capacity(8, 16, None), (Some(8), 8));
        assert_eq!(draft_capacity(64, 16, None), (Some(64), 16));
        assert_eq!(draft_capacity(0, 16, None), (Some(1), 1));
        // Explicit rings stay as given.
        assert_eq!(draft_capacity(16, 16, Some(20)), (Some(20), 16));
        assert_eq!(draft_capacity(4, 16, Some(2)), (Some(2), 16));
    }

    #[test]
    fn a_retained_turn_leaves_its_last_rows_to_the_ring_and_the_recurrent_state() {
        let row = |tap_row, slot, position| ContextRow { tap_row, slot, position };
        let mut round = Kept::default();
        // Request 0 goes on after 2 of its 4 rows, request 2 ended after 3 and keeps its turn, request 3 has no ring.
        round.keep(5, Some(1), 0, 100, 2);
        round.keep(7, Some(0), 6, 2047, 3);
        round.keep(4, None, 9, 30, 1);
        assert_eq!(
            round,
            Kept {
                commits: vec![(5, 0, 2), (7, 6, 3), (4, 9, 1)],
                context: vec![row(0, 1, 100), row(1, 1, 101), row(6, 0, 2047), row(7, 0, 2048), row(8, 0, 2049)],
            }
        );
    }

    #[test]
    fn admissions_without_a_ring_are_counted() {
        let (mut free, mut misses) = (vec![1usize, 0], 0u64);
        assert_eq!(take_ring(&mut free, true, &mut misses), Some(0));
        assert_eq!(take_ring(&mut free, false, &mut misses), None);
        assert_eq!(take_ring(&mut free, true, &mut misses), Some(1));
        assert_eq!(misses, 0);
        assert_eq!(take_ring(&mut free, true, &mut misses), None);
        assert_eq!(misses, 1);
        assert_eq!(take_ring(&mut free, false, &mut misses), None);
        assert_eq!(misses, 1);
    }
}

#[cfg(test)]
mod serve_cli_tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Parse {
        #[command(flatten)]
        serve: ServeArgs,
    }

    fn parse(extra: &[&str]) -> Result<ServeArgs, clap::Error> {
        Parse::try_parse_from(
            ["test", "--snapshot", "/checkpoint", "--native-lib", "/native"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
        .map(|p| p.serve)
    }

    #[test]
    fn shared_packing_option_alone_controls_packed_admission() {
        use crate::shared::prefill_packing::PackingMode;
        assert_eq!(
            parse(&[]).unwrap().engine.prefill_packing.unwrap_or_default(),
            PackingMode::Unrestricted
        );
        for (name, mode) in [("exact", PackingMode::Exact), ("unrestricted", PackingMode::Unrestricted)] {
            assert_eq!(parse(&["--prefill-packing", name]).unwrap().engine.prefill_packing, Some(mode));
        }
        let source = include_str!("serve.rs");
        assert!(source.contains("if !self.engine.packs_prefill()"));
    }

    #[test]
    fn decode_graph_buckets_defaults_to_auto_and_accepts_off_escape_hatch() {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        assert_eq!(parse(&[]).unwrap().engine.decode_graph_buckets, DecodeGraphBuckets::Auto);
        assert_eq!(
            parse(&["--decode-graph-buckets", "off"]).unwrap().engine.decode_graph_buckets,
            DecodeGraphBuckets::Off,
        );
    }
}

#[cfg(test)]
mod scheduler_contract_tests {
    use super::*;
    use crate::shared::qwen::scheduler::Placement as _;

    #[test]
    fn verify_timing_recycles_all_scratch_only_after_successful_retirement() {
        let placements = [GlmfPlacement::new(vec![10, 11], 3), GlmfPlacement::new(vec![12], 2)];
        let mut slots = vec![1];
        let probe = || Err::<(), _>(anyhow::anyhow!("probe failed"));
        let err = finish_verify_timing(probe(), &placements, &mut slots, |units| {
            assert_eq!(units, [10, 11, 12]);
            with_retirement(Err(anyhow::anyhow!("copy drain failed")), Ok(()))
        }).unwrap_err();
        let message = format!("{err:#}");
        for cause in ["slots [3, 2]", "copy drain failed", "probe failed"] {
            assert!(message.contains(cause), "{message}");
        }
        assert_eq!(slots, [1]);
        let err = finish_verify_timing(probe(), &placements, &mut slots, |units| {
            assert_eq!(units, [10, 11, 12]);
            Ok(())
        }).unwrap_err();
        assert_eq!(err.to_string(), "probe failed");
        assert_eq!(slots, [1, 3, 2]);
    }

    #[test]
    fn failed_drain_retains_glmf_owners_and_fails_both_active_and_queued_clients() -> Result<()> {
        use crate::shared::qwen::scheduler::{testing::native_request, Backend};
        use crate::shared::token_io::SelectPlacement;
        use cuteafd_api::openai::{InferenceChunk, NativeFailure};
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};

        let _health = crate::shared::api::scope_engine_health(crate::shared::api::EngineHealth::new());
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        fixture.configure_memory(&library, 0, 1 << 40)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        library.cuda_set_device(0)?;
        let programs = library.programs()?;
        let engine = super::super::engine::prime_tests::fixture_engine(&library, &programs, false)?;
        let weight = engine.weights.norm.buffer.ptr as usize;
        let snapshot = tempfile::tempdir()?;
        auto_vision_tests::chat_files(snapshot.path(), auto_vision_tests::TEXT_ONLY, false, None);
        let tokenizer = snapshot.path().join("tokenizer.json");
        std::fs::write(&tokenizer, std::fs::read_to_string(&tokenizer)?.replace("<boi>", "<|user|>"))?;
        let view = CheckpointView::select(snapshot.path(), CoreView::Original)?;
        let (tx, mut rx) = mpsc::channel(2);
        let (active, mut a) = native_request("<|user|>", 4);
        let (queued, mut b) = native_request("<think>", 4);
        tx.try_send(active)?;
        tx.try_send(queued)?;
        drop(tx);
        let before = fixture.events()?.len();
        // The CPU fixture has no prefill programs. The first real submission
        // fails after Ready, then its rank drain also fails.
        let err = engine.with_serving_owners(&library, |engine| {
            let backend = GlmfBackend::new(engine, &view, view.config()?, (PrefixMarks::Arena, Default::default()));
            let mut media = MediaAdmission::new(EmbeddingCache::new(0), super::super::media::Encoder::Off, 4);
            let mut prefix = PrefixArgs::sidecar_device_only(1);
            prefix.prefix_cache_entries = 0;
            let result = scheduler::schedule(
                &backend, snapshot.path(), &mut rx, &Mutex::new(serde_json::Value::Null), 1,
                Drafts::None, Default::default(), vec![0], DecodeShareArgs { decode_share: 0.2 },
                &prefix, Default::default(), SelectPlacement::Host, &mut media, None, None,
                || fixture.peer_stream_fault(&library, engine.stream),
            );
            assert!(library.is_quarantined_after_failed_drain(), "{result:?}");
            assert!(engine.require_live().is_err());
            assert!(engine.shutdown_submission().is_err(), "retention is irreversible");
            // Check the same cancellation path with a draft ring assigned.
            backend.kda_to_draft_slot.borrow_mut()[0] = Some(0);
            let placement = backend.placement(vec![0], 0);
            assert!(backend.cancel(&placement).is_err());
            backend.abort_admit(0);
            assert!(backend.prepare_admit(0, true).is_err());
            assert_eq!(backend.kda_to_draft_slot.borrow()[0], Some(0));
            assert!(backend.free_draft_slots.borrow().is_empty());
            result
        }).expect_err("failed drain must fail the scheduler");
        assert!(crate::shared::experts::rtx::pair::StepFailure::is_terminal(&err), "{err:#}");
        assert!(err.to_string().contains("serving storage quarantined"), "{err:#}");
        assert!(format!("{err:#}").contains("rank drainage"), "{err:#}");
        let events = fixture.events()?;
        assert_eq!(events[before..].matches('f').count(), 1, "do not retry a failed drain");
        assert!(!fixture.device_frees(&library)?.contains(&weight));
        assert_eq!(Arc::strong_count(&library), 2, "the retained engine must pin its native module");
        for (label, events) in [("active", &mut a), ("queued", &mut b)] {
            let mut ready = false;
            let mut failures = 0;
            while let Ok(event) = events.try_recv() {
                match event {
                    Ok(InferenceChunk::Ready { .. }) => ready = true,
                    Err(NativeFailure::Worker(_)) => failures += 1,
                    _ => panic!("unexpected {label} event during worker failure"),
                }
            }
            assert_eq!(failures, 1, "{label} client must get one Worker error");
            assert_eq!(ready, label == "active", "only the in-flight request should have been admitted");
        }
        Ok(())
    }

    #[test]
    fn serve_delegates_to_shared_qwen_scheduler_without_legacy_loop() {
        let prod = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        assert!(prod.contains("scheduler::schedule("), "glm5_flash must delegate to shared::qwen::scheduler");
        assert!(prod.contains("impl<'e, 'a> scheduler::Backend<'a> for GlmfBackend<'e, 'a>"));
        assert!(!prod.contains("fn serve_loop("), "legacy bespoke serve_loop must be deleted");
        assert!(!prod.contains("async fn decode_round("), "legacy bespoke decode_round must be deleted");
        assert!(!prod.contains("struct Active<"), "legacy bespoke Active state must be deleted");
        assert!(!prod.contains("struct Prefill<"), "legacy bespoke Prefill state must be deleted");
        assert!(!prod.contains(concat!("engine.", "configure_graph_cache(")), "serving must not own a second graph attachment");
        assert_eq!(prod.matches(concat!("memory_report::log", "(")).count(), 1);
        assert!(!prod.contains(concat!("system_fingerprint: ", "None")));
    }

    #[test]
    fn text_decode_scoring_uses_production_verify_device_not_forced_eager() {
        let prod = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        let score = prod
            .split_once("fn score_device(")
            .unwrap()
            .1
            .split_once("fn bms_pages(")
            .unwrap()
            .0;
        assert!(
            score.contains("if !has_media {\n            self.engine.verify_device("),
            "text scoring and cold replay must route through production verify_device so bucketed *_live graphs are exercised"
        );
        assert!(
            score.contains("self.engine.verify_media_device("),
            "image-bearing scoring and cold replay must stay eager on verify_media_device"
        );
        assert!(score.contains("self.engine.seal_committed("));
        assert!(score.contains("self.guard_step_consumer(|| self.engine.tick_online_expert_cache())?"));
        let engine = include_str!("engine.rs");
        let vmd = engine
            .split_once("pub fn verify_media_device(")
            .unwrap()
            .1
            .split_once("pub fn verify_timing_device(")
            .unwrap()
            .0;
        assert!(
            vmd.contains("let has_media = !media.spans().is_empty();")
                && vmd.contains("has_media.then_some(media), has_media"),
            "verify_media_device must only force eager when media spans are present"
        );
    }

    #[test]
    fn accept_preserves_bms_seal_kda_commit_drafter_update_and_online_expert_tick_order() {
        let prod = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        let accept = prod
            .split_once("fn accept(")
            .unwrap()
            .1
            .split_once("fn cancel(")
            .unwrap()
            .0;
        let bms = accept.find("self.engine.seal_committed(").expect("BMS seal");
        let kda = accept.find("self.engine.commit(").expect("KDA commit");
        let draft = accept.find("drafter.update(").expect("drafter update");
        let tick = accept.find("self.engine.tick_online_expert_cache()?").expect("online expert tick");
        assert!(bms < kda && kda < draft && draft < tick);
    }

    #[test]
    fn glmf_placement_and_draft_state_contracts() {
        let mut p = GlmfPlacement::new(vec![2, 5], 3);
        assert_eq!((p.len(), p.slot(), p.units(), p.spans().len()), (0, 3, &[2, 5][..], 0));
        p.set_len(12);
        assert_eq!(p.len(), 12);
        let key = cuteafd_loader_io::media::ImageKey([9; 32]);
        let span = cuteafd_core::MediaSpan { start: 2, len: 4, key: key.into() };
        p.media = Some(RequestMedia::new(vec![span.clone()], 8, 16).unwrap());
        assert_eq!(p.spans(), &[span]);

        // Without a ring slot (ring miss), DraftState never schedules neural drafts.
        let mut no_ring = GlmfDraftState::default();
        no_ring.restored(10);
        no_ring.inner.extend(10, Some(42));
        no_ring.close(42);
        assert_eq!(no_ring.pending_rows(), 0);

        // With a ring slot: cold whole-prompt hit waits 1 step; warm PREFIX_DRAFT restore drafts at once.
        let mut hit = GlmfDraftState { ring_slot: Some(1), ..Default::default() };
        hit.restore_context(64, None);
        hit.close(7);
        assert_eq!(hit.pending_rows(), 0, "cold whole-prompt hit must wait until ring has at least one row");
        hit.finish_prefill(64, Some(64), Some(7));
        assert_eq!(hit.pending_rows(), 1);
        assert_eq!(hit.inner.valid_from, 64);

        let mut warm_hit = GlmfDraftState { ring_slot: Some(1), ..Default::default() };
        warm_hit.restore_context(64, Some(0));
        warm_hit.close(7);
        assert_eq!(warm_hit.pending_rows(), 1, "warm PREFIX_DRAFT whole-prompt hit must draft at once");
        assert_eq!(warm_hit.inner.valid_from, 0);
        // A skipped-chunk prefill updates valid_from to the drafter's actual ring start.
        warm_hit.finish_prefill(64, Some(8000), Some(9));
        assert_eq!((warm_hit.inner.valid_from, warm_hit.inner.anchor, warm_hit.pending_rows()), (8000, Some(9), 1));
    }

    #[test]
    fn mixed_step_keeps_both_kda_commits_but_only_the_assigned_ring_gets_taps() {
        let mut first = GlmfPlacement::new(vec![0], 5);
        let mut second = GlmfPlacement::new(vec![1], 7);
        first.len = 16;
        second.len = 64;
        second.ring = Some(2);
        let mut plain = GlmfDraftState::default();
        plain.finish_prefill(0, None, Some(11));
        let mut warm = GlmfDraftState { ring_slot: second.ring, ..Default::default() };
        warm.restore_context(64, Some(32));
        warm.close(21);
        assert_eq!((plain.pending_rows(), warm.pending_rows()), (0, 1));
        let members = draft_members(&mut [
            DraftSeq { placement: &first, seq: &mut plain, depth: 0 },
            DraftSeq { placement: &second, seq: &mut warm, depth: 2 },
        ]);
        assert_eq!(members.len(), 1);
        let (index, d) = members[0];
        assert_eq!((index, d.slot, d.position, d.valid_from, d.anchor), (1, 2, 64, 32, 21));

        // The first request verifies its anchor. The second retains a finished
        // turn with one accepted draft and one rejected draft.
        let kept = Kept::from_verified(&[
            Verified { placement: &mut first, seq: &mut plain, start: 16, first_row: 0, history: (),
                rows: &[11], kept: Some((1, 12)), finished: false, neural: true },
            Verified { placement: &mut second, seq: &mut warm, start: 64, first_row: 1, history: (),
                rows: &[21, 22, 23], kept: Some((2, 24)), finished: true, neural: true },
        ]);
        assert_eq!(kept.commits, [(5, 0, 1), (7, 1, 2)]);
        assert_eq!(kept.context, [
            ContextRow { tap_row: 1, slot: 2, position: 64 },
            ContextRow { tap_row: 2, slot: 2, position: 65 },
        ]);
    }

    #[test]
    fn draft_batches_forward_clamped_depths_chunk_and_align_outputs() {
        use crate::shared::speculation::dflash::Draft;

        let make_placement = |slot, len, ring| GlmfPlacement { len, ring, ..GlmfPlacement::new(vec![0], slot) };
        let ready_state = |ring, valid_from, anchor| {
            let mut state = GlmfDraftState { ring_slot: Some(ring), ..Default::default() };
            state.restore_context(valid_from + 8, Some(valid_from));
            state.close(anchor);
            state
        };
        let p0 = make_placement(0, 10, Some(0));
        let p1 = make_placement(1, 20, None);
        let p2 = make_placement(2, 30, Some(2));
        let p3 = make_placement(3, 40, Some(3));
        let p4 = make_placement(4, 50, Some(4));
        let mut s0 = ready_state(0, 2, 100);
        let mut s1 = GlmfDraftState::default();
        s1.finish_prefill(0, None, Some(101));
        let mut s2 = ready_state(2, 12, 102);
        s2.inner.confidence = vec![9.0; 3]; // must be cleared even when depth == 0
        let mut s3 = ready_state(3, 22, 103);
        let mut s4 = ready_state(4, 32, 104);

        let mut seqs = [
            DraftSeq { placement: &p0, seq: &mut s0, depth: 3 },
            DraftSeq { placement: &p1, seq: &mut s1, depth: 5 },  // no ring: skipped
            DraftSeq { placement: &p2, seq: &mut s2, depth: 0 },  // depth 0: skipped
            DraftSeq { placement: &p3, seq: &mut s3, depth: 11 }, // clamped to max_draft=7
            DraftSeq { placement: &p4, seq: &mut s4, depth: 1 },
        ];
        let wanted = draft_members(&mut seqs);
        assert_eq!(wanted.iter().map(|&(n, _)| n).collect::<Vec<_>>(), [0, 3, 4]);
        assert!(seqs[2].seq.inner.confidence.is_empty());

        let max_draft = 7;
        let max_batch = 2;
        let mut out = vec![Vec::new(); seqs.len()];
        let mut seen_batches = Vec::new();
        for batch in wanted.chunks(max_batch) {
            let (draft_seqs, draft_depths) = draft_batch_inputs(&seqs, batch, max_draft);
            seen_batches.push((draft_seqs.iter().map(|s| s.slot).collect::<Vec<_>>(), draft_depths.clone()));
            let drafts = draft_depths
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    // Simulate both exact packed output and an oversized full-block fallback.
                    let len = if i == 0 && batch.len() == 2 { max_draft } else { d };
                    Draft {
                        tokens: (0..len).map(|k| (draft_seqs[i].anchor as usize + k + 1) as u32).collect(),
                        features: Vec::new(),
                        confidence: (0..len).map(|k| 1.0 - k as f32 * 0.1).collect(),
                    }
                })
                .collect();
            apply_draft_batch(&mut seqs, batch, drafts, &mut out).unwrap();
        }
        assert_eq!(seen_batches, vec![(vec![0, 3], vec![3, 7]), (vec![4], vec![1])]);
        assert_eq!(out[0], [101, 102, 103]);
        assert_eq!(seqs[0].seq.inner.confidence.len(), 3);
        assert!(out[1].is_empty() && seqs[1].seq.inner.confidence.is_empty());
        assert!(out[2].is_empty() && seqs[2].seq.inner.confidence.is_empty());
        assert_eq!(out[3], [104, 105, 106, 107, 108, 109, 110]);
        assert_eq!(seqs[3].seq.inner.confidence.len(), 7);
        assert_eq!(out[4], [105]);
        assert_eq!(seqs[4].seq.inner.confidence.len(), 1);
    }

    #[test]
    fn prefix_draft_lifecycle_is_preserved_on_shared_scheduler() {
        let prod = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        for required in [
            "args.prefix_rings = args.kept_ring_bytes(prefix.keeps_draft())?;",
            "set_resolved(\"prefix-draft\"",
            "GlmfPrefix::new(engine, marks, args.keeps_draft(),",
            "type Meta = RingSpan;",
            "fn prepare_admit(&self, slot: i32, neural: bool)",
            "drafter.reset_context(ring)",
            "fn abort_admit(&self, slot: i32)",
            "GlmfPlacement { ring, ..GlmfPlacement::new(units, slot) }",
            "drafter.context_start(ring, frontier)",
        ] {
            assert!(prod.contains(required), "glm5_flash/serve.rs missing PREFIX_DRAFT invariant `{required}`");
        }
    }

    #[test]
    fn check_append_rejects_shared_units_and_out_of_bounds_writes() {
        let mut pool = RefPagePool::new(4, UNIT_ROWS);
        let u0 = pool.alloc(2).unwrap();
        let p = GlmfPlacement::new(u0.clone(), 0);
        assert!(check_append(&p, 1, &pool).is_ok());
        assert!(check_append(&p, 0, &pool).is_err());
        assert!(check_append(&p, UNIT_ROWS * 2 + 1, &pool).is_err());
        // Forking shares unit 0 (refs == 2): writing into unit 0 must fail closed.
        let forked = pool.fork(&u0, UNIT_ROWS, 2).unwrap();
        assert_eq!(pool.refs(forked.pages[0]), 2);
        assert_eq!(pool.refs(forked.pages[1]), 1);
        let mut p_fork = GlmfPlacement::new(forked.pages, 1);
        assert!(check_append(&p_fork, 1, &pool).is_err(), "unit 0 is shared");
        p_fork.len = UNIT_ROWS;
        assert!(check_append(&p_fork, 1, &pool).is_ok(), "unit 1 is private");
    }

    #[test]
    fn p2p_fallback_one_card_still_attaches_process_paired_gpu_turn() {
        use crate::shared::gpu_turn::{
            acquire_sidecar_turn, install_process_paired_turn, process_paired_turn, GpuTurn, SchedulerMedia,
        };
        let turn = Arc::new(GpuTurn::new());
        let _guard = install_process_paired_turn(Arc::clone(&turn));
        let resolved = process_paired_turn().expect("1-card P2P fallback must still resolve process_paired_turn");
        assert!(Arc::ptr_eq(&resolved, &turn));
        let _media = SchedulerMedia::new(Some(resolved.as_ref())).unwrap();
        assert!(turn.is_scheduler_attached());
        drop(_media);
        assert!(acquire_sidecar_turn(Some(&turn)).is_err());
    }

    #[test]
    fn packed_table_entries_charge_current_chunk_end_so_long_prompts_pack_together() {
        use super::super::packing;
        use crate::shared::prefill_packing::TableBudget;

        let limits = packing::Limits {
            rows: 4096,
            chunk_rows: 2048,
            table_pages: 2048,
            table_pool_pages: 512,
            taps: None,
            dense_context: 2051,
            max_context: 131_072,
        };
        let budget = TableBudget([limits.table_pages, limits.table_pool_pages]);

        // Two 100K-token prompts whose current chunks end at 2,048 each:
        // full-prompt charging would require 1,563 * 2 = 3,126 > 2,048 record columns,
        // forcing separate passes, whereas current-chunk charging matches `packing::plan`
        // (32 + 32 = 64 <= 2,048 record columns and 8 + 8 = 16 <= 512 pool columns).
        let early_chunks = [(0usize, 2048usize), (0usize, 2048usize)];
        let segments = packing::plan(&early_chunks, &limits).expect("early chunks fit one packed pass");
        let early_entries: Vec<[usize; 2]> = early_chunks
            .iter()
            .map(|&(start, rows)| packing::table_entries(start + rows))
            .collect();
        assert_eq!(early_entries, vec![[32, 8], [32, 8]]);
        assert_eq!(
            early_entries,
            segments.iter().map(|s| [s.page_columns, s.pool_columns]).collect::<Vec<_>>()
        );
        assert!(budget.fits(early_entries));

        // Once both prompts advance to late chunks near 100K, both `TableBudget` and `packing::plan`
        // agree that their staged tables no longer fit together (1,564 * 2 = 3,128 > 2,048).
        let late_chunks = [(100_000usize, 64usize), (100_000usize, 64usize)];
        let late_entries: Vec<[usize; 2]> = late_chunks
            .iter()
            .map(|&(start, rows)| packing::table_entries(start + rows))
            .collect();
        assert!(!budget.fits(late_entries));
        assert!(!packing::fits(&late_chunks, &limits));

        // Structural contract: `GlmfBackend::packed_table_entries` delegates directly to
        // `packing::table_entries(end)` rather than charging full-prompt `prompt_end`.
        let prod = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        assert!(prod.contains("fn packed_table_entries(&self, _placement: &GlmfPlacement, end: usize) -> [usize; 2] {\n        super::packing::table_entries(end)\n    }"));
        assert!(!prod.contains("fn prompt_end("));
    }

    #[test]
    fn glmf_backend_overrides_media_failure_and_sanitizes_encoder_details() {
        use cuteafd_api::openai::NativeFailure;
        use cuteafd_engine::media::MediaError;

        let prod = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        assert!(
            prod.contains("fn media_failure(\n        &self,\n        error: cuteafd_engine::media::MediaError,\n    ) -> cuteafd_api::openai::NativeFailure {\n        glmf_media_failure(error)\n    }"),
            "GlmfBackend must override Backend::media_failure via glmf_media_failure"
        );
        assert!(matches!(
            glmf_media_failure(MediaError::Encoder("remote 10.0.0.2:19441 socket reset".into())),
            NativeFailure::Unavailable(message) if message == "vision encoder unavailable"
        ));
        assert!(matches!(
            glmf_media_failure(MediaError::QueueFull),
            NativeFailure::Unavailable(_)
        ));
        assert!(matches!(
            glmf_media_failure(MediaError::CacheFull { needed: 64, free: 0, capacity: 32 }),
            NativeFailure::Unavailable(_)
        ));
        assert!(matches!(
            glmf_media_failure(MediaError::Spans),
            NativeFailure::BadRequest(_)
        ));
    }

    #[test]
    fn glm5_flash_backend_wires_option_c3_online_expert_round_hooks() {
        let prod = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        let backend = prod
            .split_once("impl<'e, 'a> scheduler::Backend<'a> for GlmfBackend<'e, 'a>")
            .unwrap()
            .1;
        assert!(
            backend.contains("fn begin_expert_round(&self) -> Result<()>")
                && backend.contains("self.engine.begin_online_expert_round();"),
            "GlmfBackend must wire begin_expert_round -> begin_online_expert_round"
        );
        assert!(
            backend.contains("fn pump_expert_transfers(&self) -> Result<()>")
                && backend.contains("self.engine.pump_online_expert_transfers()"),
            "GlmfBackend must wire pump_expert_transfers -> pump_online_expert_transfers"
        );
        assert!(
            backend.contains("fn end_expert_round(&self)")
                && backend.contains("self.engine.end_online_expert_round();"),
            "GlmfBackend must wire end_expert_round -> end_online_expert_round"
        );
        assert!(
            backend.contains("fn land_expert_transfers(&self) -> Result<()>")
                && backend.contains("self.engine.land_online_expert_transfers()"),
            "GlmfBackend must wire land_expert_transfers -> land_online_expert_transfers"
        );
    }

    #[test]
    fn glm5_flash_land_expert_transfers_covers_off_static_and_on() -> Result<()> {
        use crate::shared::{
            experts::cache::test_pull_harness::{
                assert_online_land_contract, build_single_card_driver,
            },
            memory::device::Device,
        };
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
        use scheduler::Backend as _;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        fixture.configure_memory(&library, 0, 1 << 40)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        fixture.immediate_copies(&library)?;
        library.cuda_set_device(0)?;
        let programs = library.programs()?;
        let device = Device { library: &library, id: 0 };
        let snapshot = tempfile::tempdir()?;
        auto_vision_tests::chat_files(snapshot.path(), auto_vision_tests::TEXT_ONLY, false, None);
        let view = CheckpointView::select(snapshot.path(), CoreView::Original)?;
        let config = view.config()?;

        // `off`: `static_partial == None`.
        let mut engine = super::super::engine::prime_tests::fixture_engine(&library, &programs, false)?;
        GlmfBackend::new(&engine, &view, config.clone(), (PrefixMarks::Arena, Default::default()))
            .land_expert_transfers()?;

        // `static`: `static_partial` with `online: None`.
        engine.install_test_static_partial(device, None)?;
        GlmfBackend::new(&engine, &view, config.clone(), (PrefixMarks::Arena, Default::default()))
            .land_expert_transfers()?;

        // `on`: a live driver, and an engine that an error at any boundary ends.
        for failing in ["land", "pump", "tick"] {
            let mut engine = super::super::engine::prime_tests::fixture_engine(&library, &programs, false)?;
            let snap = tempfile::tempdir()?;
            let (driver, _stream, data_done) = build_single_card_driver(&library, snap.path(), "glm5_flash")?;
            let observer = driver.observer();
            engine.install_test_static_partial(device, Some(driver))?;
            let backend = GlmfBackend::new(&engine, &view, config.clone(), (PrefixMarks::Arena, Default::default()));
            assert_online_land_contract(
                "glm5_flash",
                || engine.online_expert_cache_telemetry().expect("online telemetry"),
                &observer,
                &data_done,
                || backend.begin_expert_round(),
                || engine.tick_online_expert_cache(),
                || backend.land_expert_transfers(),
                || backend.end_expert_round(),
            )?;
            engine.fail_next_expert_boundary("injected failure");
            let error = match failing {
                "land" => backend.land_expert_transfers(),
                "pump" => backend.pump_expert_transfers(),
                _ => backend.accept(&mut [], false),
            }.unwrap_err();
            assert!(format!("{error:#}").contains("injected failure"), "{failing}: {error:#}");
            assert!(engine.require_live().is_err(), "{failing}: the engine goes on after an error");
        }
        Ok(())
    }

    #[test]
    fn glm5_flash_serve_emits_expert_swap_unqualified_warning_for_on_plus_draft() {
        use clap::Parser;
        use cuteafd_core::expert_cache::ExpertSwapBoundary;
        use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            engine: super::super::EngineArgs,
        }
        let make = |mode: &str| {
            Cli::try_parse_from([
                "glmf",
                "--snapshot",
                "/tmp/snap",
                "--native-lib",
                "/tmp/lib.so",
                "--expert-swap-boundary",
                mode,
            ])
            .unwrap()
            .engine
        };
        assert_eq!(make("off").expert_swap_boundary, ExpertSwapBoundary::Off);

        #[derive(Default)]
        struct UnqualifiedCapture {
            events: Arc<Mutex<Vec<(tracing::Level, BTreeMap<String, String>)>>>,
        }
        impl UnqualifiedCapture {
            fn take(&self) -> Vec<(tracing::Level, BTreeMap<String, String>)> {
                std::mem::take(&mut *self.events.lock().unwrap())
            }
        }
        struct CaptureSubscriber(Arc<Mutex<Vec<(tracing::Level, BTreeMap<String, String>)>>>);
        impl tracing::Subscriber for CaptureSubscriber {
            fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
                metadata.target() == UNQUALIFIED_WORK_TARGET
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
                struct Visitor(BTreeMap<String, String>);
                impl tracing::field::Visit for Visitor {
                    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                        self.0.insert(field.name().to_owned(), value.to_owned());
                    }
                    fn record_debug(
                        &mut self,
                        field: &tracing::field::Field,
                        value: &dyn std::fmt::Debug,
                    ) {
                        self.0.insert(field.name().to_owned(), format!("{value:?}"));
                    }
                }
                let mut visitor = Visitor(BTreeMap::new());
                event.record(&mut visitor);
                self.0.lock().unwrap().push((*event.metadata().level(), visitor.0));
            }
            fn enter(&self, _: &tracing::span::Id) {}
            fn exit(&self, _: &tracing::span::Id) {}
        }

        let cap = UnqualifiedCapture::default();

        // Qualified 1xRTX+2xSpark cells (`off`, `static` without draft, `on` without draft) MUST
        // emit ZERO `[UNQUALIFIED_WORK]` tracing events through the startup helper.
        tracing::subscriber::with_default(CaptureSubscriber(Arc::clone(&cap.events)), || {
            for (mode, sparks, drafting) in [
                ("off", 2, false),
                ("off", 4, true),
                ("static", 2, false),
                ("on", 2, false),
            ] {
                super::emit_fitq2_expert_swap_warning(&make(mode), sparks, drafting);
            }
        });
        assert!(
            cap.take().is_empty(),
            "off and qualified 1xRTX+2xSpark without drafting must emit ZERO [UNQUALIFIED_WORK] warnings"
        );

        // Unmeasured cells (`on + draft` on 1xRTX+2xSpark, `static + draft` on 1xRTX+2xSpark, and
        // `sparks != 2`) MUST emit actual WARN `[UNQUALIFIED_WORK]` tracing events.
        for (mode, sparks, drafting, expected_cell, require_step4_rt) in [
            ("on", 2, true, "boundary=on/1xRTX+2xSpark+draft", true),
            ("static", 2, true, "boundary=static/1xRTX+2xSpark+draft", false),
            ("static", 1, false, "boundary=static/1xRTX+1xSpark", false),
            ("static", 4, false, "boundary=static/1xRTX+4xSpark", false),
            ("on", 1, false, "boundary=on/1xRTX+1xSpark", false),
            ("on", 4, false, "boundary=on/1xRTX+4xSpark", false),
            ("on", 4, true, "boundary=on/1xRTX+4xSpark+draft", true),
        ] {
            tracing::subscriber::with_default(CaptureSubscriber(Arc::clone(&cap.events)), || {
                super::emit_fitq2_expert_swap_warning(&make(mode), sparks, drafting);
            });
            let events = cap.take();
            assert_eq!(
                events.len(),
                1,
                "mode={mode} sparks={sparks} drafting={drafting} must emit 1 [UNQUALIFIED_WORK] tracing event"
            );
            let (level, fields) = &events[0];
            assert_eq!(*level, tracing::Level::WARN);
            assert_eq!(
                fields.get("marker").map(String::as_str),
                Some(UNQUALIFIED_WORK_MARKER)
            );
            assert_eq!(
                fields.get("area").map(String::as_str),
                Some("expert_swap_boundary")
            );
            assert_eq!(
                fields.get("family").map(String::as_str),
                Some("glm5_flash")
            );
            assert_eq!(fields.get("cell").map(String::as_str), Some(expected_cell));
            let detail = fields.get("detail").map(String::as_str).unwrap_or("");
            assert!(detail.contains("#1520"), "missing #1520 in detail: {detail}");
            if require_step4_rt {
                assert!(
                    detail.contains("R_t"),
                    "on + draft must cite fixed-snapshot R_t gate: {detail}"
                );
            }
        }

        let prod = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        let serve_src = prod
            .split_once("\nfn serve_worker(")
            .unwrap()
            .1
            .split_once("\nfn glmf_media_failure(")
            .unwrap()
            .0;
        assert!(
            serve_src.contains("emit_fitq2_expert_swap_warning(&args, sparks, engine.drafter.is_some());"),
            "serve_worker must invoke emit_fitq2_expert_swap_warning(&args, sparks, engine.drafter.is_some()) directly"
        );
    }
}

#[allow(dead_code)]
pub mod auto_vision_tests {
    #[cfg(test)]
    use super::auto_vision;
    #[cfg(test)]
    use cuteafd_loader_plan::plan::MediaMode;
    use serde_json::json;
    use std::path::Path;

    pub const MARKS_IMAGES: &str = "{% for m in messages %}{% for p in m.content %}{% if p.type in ['image','image_url'] %}<boi><img><eoi>{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endfor %}<think>";
    pub const TEXT_ONLY: &str = "text-only quant reminder<think>";

    /// The chat files of a GLM 5.3 Flash snapshot: an eight-token vocabulary with the image
    /// markers, `template`, and a config with or without a tower and a declared base model.
    pub fn chat_files(path: &Path, template: &str, tower: bool, base: Option<&str>) {
        let markers = [
            "<unk>",
            "<boi>",
            "<img>",
            "<eoi>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<think>",
        ];
        let vocab: serde_json::Map<String, serde_json::Value> = markers
            .iter()
            .enumerate()
            .map(|(id, token)| (token.to_string(), json!(id)))
            .collect();
        let added: Vec<_> = markers
            .iter()
            .enumerate()
            .map(|(id, content)| {
                json!({
                    "id": id,
                    "content": content,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })
            })
            .collect();
        let tokenizer = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}
        });
        std::fs::write(path.join("tokenizer.json"), tokenizer.to_string()).unwrap();
        let mut config = json!({
            "model_type": "glm5_next",
            "vocab_size": 8,
            "image_start_token_id": 1,
            "image_token_id": 2,
            "image_end_token_id": 3,
            "eos_token_id": [0]
        });
        if tower {
            config["vision_config"] = json!({"depth": 24});
        }
        if let Some(base) = base {
            config["base_model"] = json!(base);
        }
        std::fs::write(path.join("config.json"), config.to_string()).unwrap();
        std::fs::write(path.join("chat_template.jinja"), template).unwrap();
    }

    #[cfg(test)]
    #[test]
    fn auto_serves_text_when_the_checkpoint_template_cannot_mark_images() {
        let temp = tempfile::tempdir().unwrap();
        chat_files(temp.path(), TEXT_ONLY, true, None);
        let (mode, note) = auto_vision(MediaMode::Auto, temp.path(), None).unwrap();
        let note = note.unwrap();
        assert_eq!(mode, MediaMode::Off);
        assert!(
            note.contains("vision off")
                && note.contains("does not render image markers")
                && note.contains("no base_model")
                && note.contains("CHAT_TEMPLATE_FROM=")
                && note.contains(&temp.path().display().to_string()),
            "{note}"
        );
        // The resolved mode serves the text template; serving the tower still refuses this checkpoint.
        assert!(super::super::media::vision_config(mode, temp.path()).unwrap().is_none());
        let refused = super::GlmEncoding::from_snapshot_for_vision(temp.path(), None, None)
            .unwrap_err()
            .to_string();
        assert!(
            refused.contains("VISION enabled") && refused.contains("CHAT_TEMPLATE_FROM"),
            "{refused}"
        );
    }

    #[cfg(test)]
    #[test]
    fn explicit_placement_and_an_explicit_template_source_are_left_to_serving() {
        let temp = tempfile::tempdir().unwrap();
        chat_files(temp.path(), TEXT_ONLY, true, None);
        for mode in [
            MediaMode::Spark(None),
            MediaMode::Spark(Some(1)),
            MediaMode::Rtx(None),
            MediaMode::Rtx(Some(0)),
            MediaMode::Off,
        ] {
            assert_eq!(auto_vision(mode, temp.path(), None).unwrap(), (mode, None));
        }
        // The source is not opened here: serve-glmf validates it, as before.
        assert_eq!(
            auto_vision(MediaMode::Auto, temp.path(), Some("vendor/flash")).unwrap(),
            (MediaMode::Auto, None)
        );
        assert_eq!(
            auto_vision(MediaMode::Auto, temp.path(), Some("/does/not/exist")).unwrap(),
            (MediaMode::Auto, None)
        );
    }

    #[cfg(test)]
    #[test]
    fn auto_is_unchanged_for_a_usable_template_a_declared_base_model_and_no_tower() {
        let temp = tempfile::tempdir().unwrap();
        chat_files(temp.path(), MARKS_IMAGES, true, None);
        assert_eq!(auto_vision(MediaMode::Auto, temp.path(), None).unwrap(), (MediaMode::Auto, None));
        // A declared base model is serving's to resolve (or to refuse when it is not downloaded).
        chat_files(temp.path(), TEXT_ONLY, true, Some("vendor/flash"));
        assert_eq!(auto_vision(MediaMode::Auto, temp.path(), None).unwrap(), (MediaMode::Auto, None));
        // No tower: no template is read at all, as on a text-only checkpoint today.
        chat_files(temp.path(), TEXT_ONLY, false, None);
        std::fs::remove_file(temp.path().join("chat_template.jinja")).unwrap();
        std::fs::remove_file(temp.path().join("tokenizer.json")).unwrap();
        assert_eq!(auto_vision(MediaMode::Auto, temp.path(), None).unwrap(), (MediaMode::Auto, None));
        // A tower whose chat files cannot be read is an error here, not a silent text launch.
        chat_files(temp.path(), TEXT_ONLY, true, None);
        std::fs::remove_file(temp.path().join("tokenizer.json")).unwrap();
        assert!(auto_vision(MediaMode::Auto, temp.path(), None).is_err());
    }
}
