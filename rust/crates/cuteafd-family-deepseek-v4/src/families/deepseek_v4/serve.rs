//! OpenAI-compatible serving for DeepSeek V4: continuous batching over the
//! prefill/decode engine, with dSpark speculation on the shared history draft policy.
//!
//! Prefix cache (`cuteafd_engine::prefix` over `super::prefix::Dsv4Prefix`):
//! admission restores the deepest retained snapshot whose tokens prefix the
//! prompt (shared units, the copied tail unit, the window/compressor mark with
//! the dSpark stages' rings) and prefills only the rest; a whole-prompt hit
//! takes its first token from the retained logits. The prompt is retained at
//! prompt end (unless it was a whole hit), the conversation at a normal finish
//! (`Turn`), a prefill whose client left is parked at its last chunk; a decode
//! whose client left is not retained. `prompt_cache_hit_tokens` reports the
//! restored rows; `/v1/stats` carries the cache's counters.
mod draft;

use super::engine::Engine;
use super::pool::Placement;
use super::prefix::Dsv4Prefix;
use super::{with_engine, EngineArgs};
use crate::shared::prefix::HostCopyEngine;
use crate::shared::prefix::{PrefixArgs, Toggle};
use crate::shared::probe;
use crate::shared::{console, prefill_packing, qwen::{scheduler, Encoder}, spark_intake::SparkLink};
use crate::shared::token_io::{DeviceLogits, TokenSelector};
use crate::shared::prefill_share::DecodeShareArgs;
use cuteafd_engine::media::{EmbeddingCache, EncodeJob, MediaAdmission, MediaKeys, RequestMedia};
use cuteafd_engine::prefix::{PrefixCache, PrefixConfig, PrefixFamily, RefPagePool};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::{ModelEncoding, ModelProfile, NativeRequest};
use std::cell::RefCell;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Debug, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)]
    pub engine: EngineArgs,
    #[arg(long, default_value = "0.0.0.0:8000")]
    pub listen: String,
    /// Packed short-prompt arithmetic: unrestricted by default, exact keeps loaded routes.
    #[arg(long, value_enum)]
    pub prefill_packing: Option<crate::shared::prefill_packing::PackingMode>,
    /// Served context: auto fits the admitted pool; a positive count pins it.
    #[arg(long = "max-context-tokens", default_value = "auto", value_parser = crate::shared::context::parse_tokens::<u32>)]
    pub max_context: u32,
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
}

/// "…/models--deepseek-ai--DeepSeek-V4-Flash-0731/snapshots/<rev>" -> "deepseek-ai/DeepSeek-V4-Flash-0731".
fn model_id(snapshot: &Path) -> Option<String> {
    snapshot.ancestors().find_map(|dir| {
        let name = dir.file_name()?.to_str()?.strip_prefix("models--")?;
        let (org, model) = name.split_once("--")?;
        Some(format!("{org}/{model}"))
    })
}

fn eos_token(snapshot: &Path) -> Result<u32> {
    let config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(snapshot.join("generation_config.json"))?)?;
    Ok(config["eos_token_id"].as_u64().context("generation_config.json eos_token_id")? as u32)
}

fn prefix_score_path(position: usize, input_rows: usize) -> probe::ScorePath {
    if position > 0 && input_rows == 1 { probe::ScorePath::Decode } else { probe::ScorePath::Prefill }
}

pub(super) fn resolve_decode_rows(
    engine_args: &mut super::EngineArgs,
    draft_length: Option<usize>,
) -> Result<u32> {
    let verify_rows = cuteafd_loader_plan::plan::resolve_decode_rows(
        "deepseek_v4",
        cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
            requested: engine_args.decode_rows.as_option(),
            concurrency: engine_args.max_sequences as u64,
            decode_lanes: 1,
            rtx_gpus: 1 + usize::from(engine_args.split_device.is_some()),
            draft_length: if engine_args.dspark {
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
    args.draft_length.report_inactive(args.engine.dspark);
    cuteafd_core::concurrency::validate("deepseek_v4", args.engine.max_sequences as u64)?;
    let _verify_rows = resolve_decode_rows(&mut args.engine, args.draft_length.draft_length)?;
    args.prefix.resolve_entries(args.engine.max_sequences);
    let api = args.api.load()?;
    let mut profile = ModelProfile::new(
        args.model_id.clone().or_else(|| model_id(&args.engine.snapshot)).context("model id")?,
        ModelEncoding::DeepseekV4,
    );
    let (queue, receive) = mpsc::channel::<NativeRequest>(cuteafd_core::concurrency::queue_depth(args.engine.max_sequences as u64) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let mut engine_args = args.engine.clone();
    engine_args.max_context = args.max_context as usize;
    profile.expert_usage = engine_args.expert_usage_reader.clone();
    let worker_stats = stats.clone();
    let (max_context, decode_share, prefix) =
        (args.max_context as usize, args.decode_share, args.prefix.clone());
    let hub = console::hub(args.console.console_text, || Ok(console_layout(&args, &profile.id)));
    let packing = args.prefill_packing.unwrap_or_default();
    let worker = tokio::task::spawn_blocking(move ||
        serve_loop(engine_args, args.loop_abort.config(), receive, ready_tx, worker_stats, max_context,
            decode_share, prefix, packing, args.draft_length));
    let max_context = ready_rx.await.context("engine failed before it was ready")??;
    let limits = args.prefix.reserve.limits(max_context)?;
    cuteafd_bench::context::phase("engine loaded");
    let router = cuteafd_api::openai::router_for_model(queue, limits, stats, Duration::from_secs(25),
        hub.clone(), api.serve(profile.clone(), &args.engine.snapshot)?);
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    // The ready ledger (placement gate): one report at readiness, before any request captures
    // lazy graphs or loads more code.
    crate::shared::memory_report::log("ready");
    tracing::info!(listen = %args.listen, model = %profile.id, "DeepSeek V4 API is ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "deepseek_v4") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "deepseek_v4").await?;
    Ok(())
}

/// What the live console shows for DeepSeek V4 Flash / Pro.
fn console_layout(args: &ServeArgs, model: &str) -> console::Layout {
    use console::{Color::*, StepGroup};
    let mut layout = console::Layout::new("deepseek_v4", model.into(), args.engine.snapshot.clone());
    let sparks = args.engine.peers.split(',').filter(|peer| !peer.is_empty()).count();
    layout.hardware = console::hardware(1 + usize::from(args.engine.split_device.is_some()), sparks,
        args.engine.fixed_onboard());
    layout.split = args.engine.split_device.map(|_| "head split".into());
    layout.concurrency = args.engine.max_sequences;
    layout.eos = eos_token(&args.engine.snapshot).ok().into_iter().collect();
    if args.engine.dspark {
        let block = std::fs::read_to_string(args.engine.snapshot.join("config.json")).ok()
            .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
            .and_then(|config| config["dspark_block_size"].as_u64()).unwrap_or(8) as usize;
        layout.speculator = Some(console::Speculator { name: "dSpark".into(), positions: block.clamp(1, 16),
            policy: "history drafts and agreeing copies".into() });
    }
    layout.steps = vec![
        StepGroup::new("Decode step", "host clock", &[("round.cycle", "step", Target),
            ("draft", "dSpark draft", Accepted), ("verify", "verify pass + token selection", Target),
            ("emit", "accept + stream", Ink)]),
        StepGroup::new("Verify pass", "host clock, engine phases", &[
            ("gpu", "route packing", Ink),
            ("experts", "Spark expert exchanges", Spark)]),
        StepGroup::layers(),
        StepGroup::admission(false),
    ];
    layout.layers = Some(console::Layers::host_clock());
    layout
}

#[allow(clippy::too_many_arguments)]
fn serve_loop(
    args: EngineArgs,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig,
    mut receive: mpsc::Receiver<NativeRequest>,
    ready: tokio::sync::oneshot::Sender<Result<usize>>,
    stats: Arc<Mutex<serde_json::Value>>,
    max_context: usize,
    decode_share: DecodeShareArgs,
    prefix: PrefixArgs,
    packing: crate::shared::prefill_packing::PackingMode,
    length: crate::shared::draft::length::DraftLength,
) -> Result<()> {
    let loaded = match super::load(&args) {
        Ok(loaded) => loaded,
        Err(error) => {
            let _ = ready.send(Err(anyhow::anyhow!("{error:#}")));
            return Ok(());
        }
    };
    let mut ready = Some(ready);
    // The mark arena is allocated before local experts fill the device.
    let host_total = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()
        .map_or(u64::MAX, |(total, _)| total);
    let arena = |engine: &super::engine::Engine<'_>| -> Result<usize> {
        let (budget_mark, physical_mark) = Dsv4Prefix::mark_geometry_of(engine)?;
        let host_active = prefix.host_tier_active(
            cuteafd_core::prefix::HostCacheGeometry {
                unit_rows: 512,
                page_bytes: 1,
                mark_bytes: budget_mark as u64,
                draft_bytes: 0,
                draft_page_bytes: 0,
            },
            host_total,
        );
        Ok(mark_slots(engine, &prefix, budget_mark, host_active) * physical_mark)
    };
    let result = with_engine(&loaded, &args, Some(&prefix), arena, |engine, transports, runtime, host_config| {
        if engine.skip_routed {
            tracing::warn!("serve-dsv4 --skip-routed-experts: replies do not match the model (plumbing and cache gates only)");
        }
        if max_context > engine.max_context {
            tracing::warn!(requested = max_context, supported = engine.max_context,
                "--max-context-tokens exceeds the exported programs; requests are limited to the programs' context");
        }
        engine.configure_packing(packing, transports)?;
        let eos = eos_token(&args.snapshot)?;
        let local = engine.local_layers();
        console::layer_classes((0..engine.weights.layers.len()).map(|l| console::layer_class(false, l >= local)).collect());
        let backend = V4Backend {
            engine, runtime, links: RefCell::new(transports), host_config: RefCell::new(host_config),
            eos, drafter: draft::Drafter::default(),
        };
        let slots = engine.shape.sequences;
        let mut media = MediaAdmission::new(EmbeddingCache::new(0), Encoder::Off, slots);
        scheduler::schedule(&backend, &args.snapshot, &mut receive, &stats, slots, draft::mode(engine),
            length, vec![eos], decode_share, &prefix, loop_abort, args.token_io.token_select,
            &mut media, None, crate::shared::gpu_turn::primary_process_gpu_turn(true), || {
                for rank in 0..engine.ranks() {
                    engine.on(rank, || crate::shared::inventory::startup_probe(&loaded.library,
                        &[loaded.library.cuda_get_device()?], "v4/ready", Default::default()))?;
                }
                if let Some(ready) = ready.take() {
                    let _ = ready.send(Ok(engine.max_context));
                }
                Ok(())
            })
    });
    crate::shared::serve::forward_initialization(result, ready.is_some(), "V4 initialization failed", |error| {
        ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result { Err(error) => error, Ok(_) => unreachable!("sent an error") })
    })
}

fn effective_stops(eos: u32, extra: &[u32]) -> Vec<u32> {
    let mut stops = Vec::with_capacity(1 + extra.len());
    stops.push(eos);
    for &id in extra {
        if id != eos {
            stops.push(id);
        }
    }
    stops
}

fn draft_widths(native: usize) -> [usize; 2] { [native.div_ceil(2), native] }

/// Which requests one draft pass of `width` takes, and their room.
fn action_rooms(limits: &[usize], width: usize, rows: usize, start: usize) -> Vec<usize> {
    let mut rooms = vec![0; limits.len()];
    if width == 0 || limits.is_empty() { return rooms; }
    let mut remaining = rows / width;
    // Runtime workspace can fit fewer native than narrow participants. Rotate
    // the subset so workspace exclusion cannot starve an active request.
    for offset in 0..limits.len() {
        let index = (start % limits.len() + offset) % limits.len();
        if limits[index] == 0 || remaining == 0 { continue; }
        rooms[index] = limits[index].min(width);
        remaining -= 1;
    }
    rooms
}

/// Choose the narrowest installed width covering the plan. Even a short
/// grant runs the entire block, so exclude tails before rotating workspace
/// slots. Their zero room leaves the anchor in its original verifier row order.
fn draft_rooms(mut depths: Vec<usize>, starts: &[usize], native: usize, max_context: usize,
    rows: usize, round: usize) -> (usize, Vec<usize>) {
    let longest = depths.iter().copied().max().unwrap_or(0);
    let block = draft_widths(native).into_iter().find(|&width| width >= longest).unwrap_or(native);
    if longest == 0 { return (block, depths); }
    for (depth, &start) in depths.iter_mut().zip(starts) {
        if !super::engine::draft_fits(start, block, max_context) { *depth = 0; }
    }
    (block, action_rooms(&depths, block, rows, round))
}

/// Host staging slots, or legacy retention when this layout cannot use the host tier.
fn mark_slots(engine: &super::engine::Engine<'_>, args: &PrefixArgs, mark: usize, host_active: bool) -> usize {
    let mut rule = args.mark_rule_with_host(engine.shape.sequences, host_active);
    rule.host = cuteafd_loader_deepseek::placement::families::deepseek_v4::host_marks_enabled(
        engine.ranks(), engine.context_kv(), rule.host);
    rule.slots(mark)
}

/// The prefix cache over `engine` (always present: with zero entries it is the unit allocator).
fn prefix_cache<'e, 'a>(engine: &'e super::engine::Engine<'a>, args: &PrefixArgs,
    host_config: Option<cuteafd_hostcache::config::Config>)
    -> Result<(Dsv4Prefix<'e, 'a>, PrefixCache<HostCopyEngine<'a>>)> {
    anyhow::ensure!(args.prefix_partial == Toggle::Off,
        "DeepSeek V4 restores exact snapshots only (window and compressor state)");
    let entries = args.prefix_cache_entries;
    let family = Dsv4Prefix::new(engine, |mark| mark_slots(engine, args, mark, host_config.is_some()))?;
    // The pinned host tier copies through registered `Regions` (1 or 2 GPUs); a heads split keeps
    // its (replicated) state on both GPUs, so it keeps device-resident snapshots only. Under
    // context each unit's C4 pages come from their owner and the replicated bytes from GPU0.
    let host = if !cuteafd_loader_deepseek::placement::families::deepseek_v4::host_marks_enabled(
        engine.ranks(), engine.context_kv(), true) {
        if args.host_cache_bytes.enabled() && args.prefix_cache_entries > 0 {
            tracing::warn!("DeepSeek V4 head split: the prefix cache's host tier is off (device-resident snapshots only)");
        }
        None
    } else {
        // SAFETY of the registration: the engine (and its pools) outlives the cache, which
        // `schedule` drops first.
        host_config.map(|config|
            HostCopyEngine::registered(engine.library, &family.buffers())
                .map(|copy| (config, copy))).transpose()?
    };
    let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
    let layout = family.layout();
    let config = PrefixConfig { entries, mark_slots: family.slots(), keep_logits: true,
        min_tokens: args.prefix_cache_min_tokens };
    let cache = PrefixCache::new(layout, config, host)?;
    tracing::info!(entries, mark_slots = family.slots(), mark_bytes = family.mark_bytes(), page_bytes = layout.page_bytes,
        pages = layout.pages, page_rows = layout.page_rows, host_bytes, points = ?args.points(),
        "DeepSeek V4 prefix cache");
    cuteafd_bench::context::set_kv((layout.pages * layout.page_rows) as u64, None, layout.pages as u64,
        &"compressed C4/C128 + index".to_string(), host_bytes);
    Ok((family, cache))
}

/// Message starts of the DeepSeek V4 chat template: a snapshot right before one is a message boundary.
pub const MESSAGE_STARTS: [&str; 2] = ["<｜User｜>", "<｜Assistant｜>"];

struct V4Backend<'e, 'a, 'link> {
    engine: &'e Engine<'a>,
    runtime: &'e tokio::runtime::Runtime,
    links: RefCell<&'e mut [SparkLink<'link>]>,
    host_config: RefCell<Option<cuteafd_hostcache::config::Config>>,
    eos: u32,
    drafter: draft::Drafter,
}

fn prepare_text(mut job: NativeRequest, tokens: Vec<u32>, eos: u32, vocab: usize, dim: usize)
    -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
    ensure!(job.images.is_empty() && job.media.is_empty() && job.image_groups.is_empty()
        && job.audio.is_empty(), "DeepSeek V4 accepts only text");
    job.stop_token_ids = effective_stops(eos, &job.stop_token_ids);
    let keys = MediaKeys::new(&tokens, vocab.try_into()?, &[])?;
    let media = RequestMedia::new(Vec::new(), dim, tokens.len())?;
    Ok((scheduler::Prompt { job, tokens, keys }, media, Vec::new()))
}

fn require_scoring_prefix(sequences: &[(&mut Placement, &[u32])]) -> Result<()> {
    ensure!(sequences.iter().all(|(p, _)| p.len > 0), "V4 scoring verify requires a committed prefix");
    Ok(())
}

fn table_budget() -> prefill_packing::TableBudget {
    prefill_packing::TableBudget([cuteafd_loader_deepseek::serving_capacity::V4_PACKED_MEMBERS, usize::MAX])
}

impl<'e, 'a> scheduler::Backend<'a> for V4Backend<'e, 'a, '_> {
    type Placement = Placement;
    type Draft = draft::Anchor;
    type History = ();
    type Coordinates = ();
    type Encoder = Encoder;
    type Meta = ();
    type Prefix = Dsv4Prefix<'e, 'a>;

    fn geometry(&self) -> scheduler::Geometry {
        scheduler::Geometry {
            family: "deepseek_v4",
            vocab_size: self.engine.cfg.vocab_size,
            max_context: self.engine.max_context,
            slots: self.engine.shape.sequences,
            prefill_rows: self.engine.prefill_capacity().min(self.engine.max_context),
            decode_rows: self.engine.verify_rows,
        }
    }

    fn library(&self) -> &'a cuteafd_ffi::NativeLibrary { self.engine.library }
    fn message_starts(&self) -> &[&str] { &MESSAGE_STARTS }
    fn user_header(&self) -> Option<(&str, &str)> { Some(crate::shared::prefix::DEEPSEEK_USER) }
    fn profile(&self) -> &RefCell<[f64; 2]> { &self.engine.profile.seconds }

    fn extend_stats(&self, stats: &mut serde_json::Value, _: bool) {
        stats["v4_runtime"] = self.engine.runtime_stats();
    }

    fn prefix_cache(&self, args: &PrefixArgs, _: usize)
        -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>>)> {
        prefix_cache(self.engine, args, self.host_config.take())
    }

    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>)
        -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        prepare_text(job, tokens, self.eos, self.engine.cfg.vocab_size, self.engine.cfg.dim)
    }

    fn probe_features(&self, _: &scheduler::Prompt, _: &mut RequestMedia, _: &mut EmbeddingCache,
        _: &Path) -> Result<()> { Ok(()) }
    fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> { Ok(()) }
    fn placement(&self, units: Vec<u32>, slot: i32) -> Placement { Placement::new(slot as usize, units) }
    fn bind_request(&self, _: &mut Placement, _: (), _: RequestMedia, _: &[u32], _: usize)
        -> Result<()> { Ok(()) }
    fn history(&self, _: &Placement) {}
    fn require_live(&self) -> Result<()> { self.engine.require_live() }

    fn prefill_device(&self, placement: &mut Placement, tokens: &[u32], rows: usize, _: &RefPagePool)
        -> Result<Option<DeviceLogits>> {
        self.engine.prefill_device_completed(placement, tokens, &mut self.links.borrow_mut(), self.runtime, rows)
    }

    fn streamed_prefill_scoring(&self) -> bool { true }

    fn prefill_scoring(&self, placement: &mut Placement, chunk: &[u32], rows: usize,
        position: usize, probe: &probe::ProbeRef, pool: &RefPagePool) -> Result<Option<probe::ScoreLogits>> {
        if prefix_score_path(placement.len, chunk.len()) == probe::ScorePath::Decode {
            Ok(self.score_device(&mut [(placement, chunk)], pool)?.map(probe::ScoreLogits::Device))
        } else if rows > 1 {
            Ok(Some(self.engine.prefill_streamed_scoring(placement, chunk, &mut self.links.borrow_mut(),
                probe::ScoringRows { consumer: probe, position })?))
        } else {
            // A position filter can skip even the last prefix row's download.
            // Complete the chunk before the next scoring step can reuse its state.
            Ok(self.prefill_device(placement, chunk, rows, pool)?.map(probe::ScoreLogits::Device))
        }
    }

    fn packed_limits(&self) -> Option<prefill_packing::Limits> {
        let mut limits = self.engine.packed_limits();
        limits.rows = limits.rows.min(self.engine.prefill_rows).min(self.geometry().prefill_rows);
        // Each member taps min(rows, 128). The table budget bounds their sum by
        // min(prefill_rows, 16 * 128). V4 packed_plan checks the actual tap offsets.
        limits.taps = None;
        Some(limits)
    }
    fn packed_table_budget(&self) -> Option<prefill_packing::TableBudget> { Some(table_budget()) }
    fn packed_table_entries(&self, _: &Placement, _: usize) -> [usize; 2] { [1, 0] }

    fn prefill_packed(&self, sequences: &mut [scheduler::PrefillSeq<'_, Placement, draft::Anchor>],
        _: &RefPagePool, on_logits: &mut dyn FnMut(usize, DeviceLogits) -> prefill_packing::MemberOutcome)
        -> Result<Vec<Result<()>>> {
        let ends: Vec<_> = sequences.iter().map(|s| s.next.is_none()).collect();
        let mut inputs: Vec<_> = sequences.iter_mut().map(|s| (&mut *s.placement, s.tokens)).collect();
        self.engine.prefill_packed(&mut inputs, &mut self.links.borrow_mut(), &ends, on_logits)
    }

    fn verify_device(&self, sequences: &mut [(&mut Placement, &[u32])], speculative: bool,
        _: &RefPagePool) -> Result<Option<DeviceLogits>> {
        let mut links = self.links.borrow_mut();
        // Even an anchor-only dSpark step uses the verifier.
        if speculative || matches!(draft::mode(self.engine), scheduler::Drafts::Neural { .. }) {
            return self.engine.verify_device(sequences, &mut links, self.runtime).map(Some);
        }
        let mut rows = Vec::with_capacity(sequences.len());
        for (placement, tokens) in sequences {
            ensure!(tokens.len() == 1, "ordinary V4 decode requires one token per member");
            rows.push((&mut **placement, tokens[0]));
        }
        self.engine.decode_device(&mut rows, links.first_mut(), self.runtime).map(Some)
    }

    // V4 scoring uses the same bounded graph bank as verify. A cold probe
    // shape outside prewarm may capture on its first use.
    fn score_device(&self, sequences: &mut [(&mut Placement, &[u32])], _: &RefPagePool)
        -> Result<Option<DeviceLogits>> {
        require_scoring_prefix(sequences)?;
        self.engine.verify_device(sequences, &mut self.links.borrow_mut(), self.runtime).map(Some)
    }
    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { self.engine.segment_rows(rows) }
    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_vec();
        crate::shared::speculation_trace::Deferred::new(move ||
            serde_json::json!({"kind":"deepseek_v4", "rows":rows, "contexts":contexts}))
    }

    // Main prefill and packed prefill already populate dSpark's rings.
    fn prefill_draft(&self, _: &Placement, _: usize, _: &[u32], _: Option<u32>, _: &mut draft::Anchor)
        -> Result<()> { Ok(()) }
    fn draft_head_kind(&self) -> cuteafd_core::HeadScore { cuteafd_core::HeadScore::None }
    fn draft(&self, sequences: &mut [scheduler::DraftSeq<'_, Placement, draft::Anchor>],
        timing: &mut scheduler::DraftTiming, _: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
        self.drafter.propose(self.engine, sequences, timing)
    }
    fn accept(&self, verified: &mut [scheduler::Verified<'_, Placement, draft::Anchor, ()>], _: bool)
        -> Result<()> {
        draft::accept(verified);
        Ok(())
    }
    fn cancel(&self, _: &Placement) -> Result<()> {
        // Selection runs outside the verifier's submission guard. On a rank-0
        // drain fault, publish abort before terminal teardown drains both ranks.
        // The original error quarantines this placement even after teardown.
        crate::shared::experts::rtx::pair::submit(
            || self.engine.require_live(),
            || self.engine.shutdown_submission(&mut self.links.borrow_mut()),
            || {
                self.engine.drain_state()?;
                self.engine.require_live()
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_token_scoring_continuations_use_the_decode_link() {
        for position in [1, 127, 128, 8192] {
            assert_eq!(prefix_score_path(position, 1), probe::ScorePath::Decode);
            // One requested logit does not imply a one-token input chunk.
            for rows in [2, 64, 2752, 8192] {
                assert_eq!(prefix_score_path(position, rows), probe::ScorePath::Prefill);
            }
        }
        assert_eq!(prefix_score_path(0, 1), probe::ScorePath::Prefill);
    }

    #[test]
    fn dspark_skips_only_tails_that_cannot_run_the_selected_block() {
        use crate::shared::draft::length::DraftLength;

        // Three positions left allow one verified draft after the anchor
        // and final output. A longer peer forces the full five-row block.
        let length = DraftLength { draft_length: Some(4), ..Default::default() };
        let mut policy = crate::shared::draft::history::Policy::new(length, 5, cuteafd_core::HeadScore::None);
        let depths = policy.plan(&[(1, 1), (2, 62)], 64);
        assert_eq!(depths, [1, 4]);
        assert_eq!(draft_rooms(depths, &[4093, 512], 5, 4096, 64, 0), (5, vec![0, 4]));
        // The same tail fits the narrow block exactly.
        assert_eq!(draft_rooms(vec![1], &[4093], 5, 4096, 64, 0), (3, vec![1]));
        // Rotation starts at the ineligible member. Both eligible requests
        // keep their positions, including the exact fit with a short grant.
        assert_eq!(draft_rooms(vec![4, 1, 2], &[512, 4092, 4091], 5, 4096, 10, 1),
            (5, vec![4, 0, 2]));
    }

    #[test]
    fn action_room_masks_use_runtime_width_capacity_and_skip_ineligible_requests() {
        let limits = [5; 16];
        assert_eq!(action_rooms(&limits, 0, 64, 0), [0; 16]);
        assert_eq!(action_rooms(&limits, 3, 64, 0), [3; 16]);
        assert_eq!(action_rooms(&limits, 5, 64, 0), [vec![5; 12], vec![0; 4]].concat());
        assert_eq!(action_rooms(&[0, 1, 0, 5, 2], 3, 6, 0), [0, 1, 0, 3, 0]);
        assert_eq!(action_rooms(&limits, 5, 4, 0), [0; 16]);
        let rotated = action_rooms(&limits, 5, 64, 4);
        assert!(rotated[..4].iter().all(|&room| room == 0));
        assert!(rotated[4..].iter().all(|&room| room == 5));
        for width in [1, 3, 5] {
            let rooms = action_rooms(&limits, width, 64, 0);
            assert!(rooms.iter().filter(|&&room| room > 0).count() * width <= 64);
        }
    }

    #[test]
    fn text_stops_and_packed_member_limit() {
        let (mut job, _rx) = scheduler::testing::native_request("text", 4);
        job.stop_token_ids = vec![1, 9, 2];
        let (prompt, _, jobs) = prepare_text(job, vec![3], 9, 10, 64).unwrap();
        assert_eq!(prompt.job.stop_token_ids, [9, 1, 2]);
        assert_eq!(prompt.tokens, [3]);
        assert!(jobs.is_empty());
        assert!(table_budget().fits([[1, 0]; 16]));
        assert!(!table_budget().fits([[1, 0]; 17]));
    }

    #[test]
    fn checkpoint_eos_and_request_stops_match_in_constrained_verify_and_decode() -> Result<()> {
        use crate::shared::constraints::{State, TruncationReason};
        use crate::shared::token_io::TracedSelectBatch;

        const VOCAB: usize = 16;
        let snapshot = tempfile::tempdir()?;
        std::fs::write(snapshot.path().join("generation_config.json"), r#"{"eos_token_id":15}"#)?;
        let eos = eos_token(snapshot.path())?;
        let (mut job, _rx) = scheduler::testing::native_request("text", 4);
        job.stop_token_ids = vec![14];
        job.min_tokens = 2;
        let (prompt, _, _) = prepare_text(job, vec![3], eos, VOCAB, 64)?;
        let job = prompt.job;
        assert_eq!(job.stop_token_ids, [15, 14]);

        // Token 1 is ordinary text. Exclude a proposed EOS before verifying
        // the draft, then force it as the next grammar token.
        let mut grammar = State::scripted_for_test(VOCAB, vec![eos], vec![1]);
        let mut proposal = vec![3, 1, eos, 7];
        let report = grammar.truncate_proposal_report(&mut proposal);
        assert_eq!((report.raw_drafts, report.kept_drafts, report.reason), (3, 1, TruncationReason::StopToken));
        let push = |batch: &mut TracedSelectBatch, state: Option<&State<'_>>, input: &[u32], generated: usize| {
            assert_eq!(batch.push_sequence_isolated_with_stop(job.sampling, state, input,
                1 + generated as u64, VOCAB, &job.stop_token_ids, generated, job.stop_policy()), None);
        };
        let mut verify = TracedSelectBatch::new(true);
        push(&mut verify, Some(&grammar), &proposal, 1);
        push(&mut verify, None, &[3], 1);
        assert_eq!(verify.raw_forced_tokens(0), &[Some(1), Some(15)]);
        // The unconstrained sibling masks both stops below min_tokens.
        assert_eq!(verify.batch.rows[2].mask, Some(vec![(1 << 14) - 1]));

        let mut decode = TracedSelectBatch::new(true);
        push(&mut decode, Some(&grammar), &[3], 1);
        grammar.accept(1)?;
        push(&mut decode, Some(&grammar), &[1], 2);
        push(&mut decode, None, &[3], 1);
        assert_eq!(verify.batch.rows.len(), decode.batch.rows.len());
        for (verified, decoded) in verify.batch.rows.iter().zip(&decode.batch.rows) {
            assert_eq!((verified.position, &verified.mask), (decoded.position, &decoded.mask));
        }
        Ok(())
    }

    #[test]
    fn prepare_text_refuses_each_media_channel() -> Result<()> {
        use cuteafd_loader_io::media::{audio, EncoderId, ImageGrid, PreparedImage, PreparedImageGroup, PreprocessId};
        let encoder = EncoderId([1; 32]);
        let processor = PreprocessId([2; 32]);
        let grid = ImageGrid { t: 1, h: 1, w: 1 };
        let rgb8: Arc<[u8]> = vec![127; 14 * 14 * 3].into();
        let image = Arc::new(PreparedImage {
            key: PreparedImage::key_for(encoder, processor, grid, &rgb8),
            encoder, processor, grid, rgb8, pixels: cuteafd_core::media::ImagePixels::full(14, 14), tokens: 1,
        });
        for field in ["images", "media", "image_groups", "audio"] {
            let (mut job, _rx) = scheduler::testing::native_request("text", 4);
            match field {
                "images" => job.images.push(cuteafd_loader_io::V41Image::from_rgb(14, 14, &image.rgb8)?),
                "media" => job.media.push(image.clone()),
                "image_groups" => job.image_groups.push(PreparedImageGroup::single(image.clone(), 1)),
                "audio" => job.audio.push(Arc::new(audio::prepare_pcm(vec![0.25; 1000], encoder)?)),
                _ => unreachable!(),
            }
            let error = prepare_text(job, vec![3], 9, 10, 64).err().expect("media accepted");
            assert_eq!(error.to_string(), "DeepSeek V4 accepts only text", "{field}");
        }
        Ok(())
    }

    #[test]
    fn scoring_verify_requires_a_committed_prefix_for_every_member() {
        let mut live = Placement::new(0, vec![0]);
        live.len = 1;
        let mut cold = Placement::new(1, vec![1]);
        assert!(require_scoring_prefix(&[(&mut live, &[3]), (&mut cold, &[4])]).is_err());
        assert_eq!(cold.len, 0);
        cold.len = 1;
        assert!(require_scoring_prefix(&[(&mut live, &[3]), (&mut cold, &[4])]).is_ok());
    }

    #[test]
    fn model_id_from_snapshot_path() {
        let path = std::path::Path::new("/hub/models--deepseek-ai--DeepSeek-V4-Flash-0731/snapshots/abc");
        assert_eq!(super::model_id(path).as_deref(), Some("deepseek-ai/DeepSeek-V4-Flash-0731"));
    }
}
