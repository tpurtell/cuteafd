//! ERNIE serving through the ordinary shared scheduler and the shared API
//! (chat, tools, constrained decoding and the gateway routes).
use super::executor::startup::{self, Topology};
use crate::shared::{console, prefix::{HostBudget, PrefixArgs, Toggle}, token_io::{EmbedPlacement, SelectPlacement, TokenIoArgs}};
use anyhow::{Context, Result, ensure};
use cuteafd_loader_ernie55_flash::{families::ernie55_flash::Ernie55FlashConfig, families::ernie55_flash::fit, families::ernie55_flash::kv::KvFormats};
use cuteafd_loader_placement::{placement::AttentionPlacement, plan::checkpoint::CoreView, serving_capacity::prefill_waves::PrefillOverrides, serving_capacity::prefill_waves::PrefillPlan, serving_capacity::prefill_waves::prefill_shape};
use cuteafd_loader_plan::{plan::PlanInput, plan::layout::LayoutOptions};
use cuteafd_loader_ernie55_flash::families::ernie55_flash::projections::TargetPrefill;
use cuteafd_loader_placement::formats::mul1_prefill::{Precision, qualification_precision};
use std::{net::SocketAddr, path::PathBuf, sync::{Arc, Mutex}};

#[derive(Debug, Clone, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)] pub attention: crate::cli::CoreViewArgs,
    #[arg(long)] pub snapshot: PathBuf,
    #[arg(long, env="CUTEAFD_NATIVE_LIB")] pub native_lib: PathBuf,
    #[arg(long, default_value="/opt/cuteafd/share/PROGRAMS.json")] pub manifest: PathBuf,
    #[arg(long, default_value_t=0)] pub device: i32,
    #[arg(long)] pub split_device: Option<i32>,
    #[arg(long, value_delimiter=',')] pub peers: Vec<SocketAddr>,
    #[arg(long, default_value="auto", env="CUTEAFD_ATTENTION_PLACEMENT")] pub attention_placement: String,
    #[arg(long)] pub pool_tokens: Option<u64>,
    #[arg(long="max-context-tokens", value_parser=crate::shared::context::parse_tokens::<usize>)] pub max_context: Option<usize>,
    #[arg(long, default_value="auto")] pub rtx_expert_layers: cuteafd_loader_placement::placement::OnboardSetting,
    #[arg(long, default_value_t=16)] pub max_sequences: usize,
    #[arg(long, default_value_t=cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::AUTO)] pub decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    #[arg(long)] pub prefill_rows: Option<usize>,
    #[arg(long)] pub prefill_waves: Option<u8>,
    #[arg(long)] pub prefill_span_rows: Option<usize>,
    #[arg(long, value_enum, default_value="unrestricted")] pub prefill_packing: crate::shared::prefill_packing::PackingMode,
    #[arg(long, default_value=KvFormats::DEFAULT.mla.label())] pub mla_kv_cache: cuteafd_core::MlaKvFormat,
    #[arg(long, default_value="fp8")] pub draft_kv_cache: cuteafd_core::KvPrecision,
    /// Sealed private coordinator artifact bundle; not a public format switch.
    #[arg(long, hide=true)] pub ernie_draft_qualification: Option<PathBuf>,
    /// Private TP1 HTTP qualification only. The environment alone cannot change serving.
    #[arg(long, hide=true)] pub ernie_mul1_qualification: bool,
    #[arg(long, default_value_t=true, action=clap::ArgAction::Set, num_args=0..=1,default_missing_value="true")] pub dspark: bool,
    #[arg(long, action=clap::ArgAction::Set)] pub tp2_dflash: Option<bool>,
    #[arg(long, action=clap::ArgAction::Set)] pub decode_graphs: Option<bool>,
    #[arg(long, value_enum, default_value="auto")]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    #[arg(long, default_value="0.0.0.0:8000")] pub listen: SocketAddr,
    #[arg(long)] pub model_id: Option<String>,
    #[command(flatten)] pub prefix: PrefixArgs,
    #[command(flatten)] pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)] pub decode_share: crate::shared::prefill_share::DecodeShareArgs,
    #[command(flatten)] pub loop_abort: crate::shared::loop_abort::LoopAbortArgs,
    #[command(flatten)] pub token_io: TokenIoArgs,
    #[command(flatten)] pub api: crate::shared::api::ApiArgs,
    #[command(flatten)] pub console: console::ConsoleArgs,
}

pub fn resolve_attention(requested: &str, ranks: usize) -> Result<AttentionPlacement> {
    let mode = cuteafd_loader_placement::placement::attention::parse(requested).map_err(anyhow::Error::msg)?;
    fit::resolve_attention(mode, ranks)
}

impl ServeArgs {
    fn devices(&self) -> Vec<i32> { std::iter::once(self.device).chain(self.split_device).collect() }

    fn split_draft(&self) -> bool {
        self.tp2_dflash.unwrap_or(self.split_device.is_some() && self.dspark)
    }

    fn decode_graphs(&self) -> bool {
        self.decode_graphs.unwrap_or_else(|| fit::default_decode_graphs(self.devices().len(), self.peers.len(), self.dspark, self.split_draft()))
    }

    fn validate_mul1(&self, view: CoreView, precision: Option<Precision>) -> Result<()> {
        ensure!(self.ernie_mul1_qualification == precision.is_some(),
            "ERNIE MUL1 qualification requires both --ernie-mul1-qualification and CUTEAFD_QUALIFY_MUL1_PREFILL=a16|a8");
        if self.ernie_mul1_qualification {
            ensure!(self.listen.ip().is_loopback() && self.split_device.is_none() && !self.peers.is_empty()
                && matches!(view, CoreView::K6Compact | CoreView::K8Compact) && !self.decode_graphs()
                && self.ernie_draft_qualification.is_none(),
                "ERNIE MUL1 qualification requires loopback, TP1 with Sparks, K6/K8 compact, eager decode and no draft qualification");
        }
        Ok(())
    }

    fn validate(&self) -> Result<KvFormats> {
        let devices = self.devices();
        ensure!(!self.split_draft() || (self.dspark && devices.len() == 2),
            "ERNIE TP2_DFLASH=on requires bundled dSpark and two target ranks");
        ensure!(fit::serving_topology(devices.len(), self.peers.len()),
            "ERNIE serving requires 1 RTX + 1–8 Sparks or 2 RTX + 0–8 Sparks");
        ensure!(devices.iter().all(|&id| id >= 0) && (devices.len() == 1 || devices[0] != devices[1])
            && self.peers.iter().copied().collect::<std::collections::BTreeSet<_>>().len() == self.peers.len(), "ERNIE duplicate or invalid physical rank");
        ensure!(self.listen.ip().is_loopback() || self.api.api_key_file.is_some(),
            "ERNIE non-loopback serving requires --api-key-file (or use --listen 127.0.0.1:8000)");
        ensure!(self.token_io.embed_placement == EmbedPlacement::Gpu && self.token_io.token_select == SelectPlacement::Device,
            "ERNIE requires GPU embedding and device token selection");
        ensure!(self.prefix.prefix_partial == Toggle::Off,
            "ERNIE requires exact prefix");
        ensure!(self.draft_length.draft_context_window == 0, "ERNIE dSpark uses its native context ring");
        resolve_attention(&self.attention_placement, devices.len())?;
        cuteafd_core::concurrency::validate("ernie55_flash", self.max_sequences as u64)?;
        let set = cuteafd_core::KvFormatSet { mla: Some(self.mla_kv_cache),
            draft: Some(self.draft_kv_cache), ..Default::default() };
        let formats = if let Some(root) = &self.ernie_draft_qualification {
            let bundle = super::draft_qualification::Bundle::verify(root)?;
            bundle.require_paths(&self.native_lib, &self.manifest)?;
            KvFormats::resolve_with_native(&set, true)?
        } else {
            KvFormats::resolve(&set)?
        };
        ensure!(formats.draft == cuteafd_core::DsparkRingKvLayout::Fp8 || self.dspark,
            "ERNIE BF16 qualification requires the bundled dSpark enabled");
        // #194 owns the six selectable MLA record routes and fails closed
        // on incompatible installed programs in the allocating fit. The
        // bundled dSpark ring and HCA formats remain checkpoint-native.
        Ok(formats)
    }

    fn request(&self, cfg: &Ernie55FlashConfig, view: CoreView, gpu_bytes: Vec<u64>, spark_bytes: Vec<u64>,
        reply_formats: cuteafd_core::spark_reply::SparkReplyFormats) -> Result<(fit::FitRequest, PrefillPlan)> {
        let formats = self.validate()?;
        self.request_with_formats(cfg, view, gpu_bytes, spark_bytes, reply_formats, formats)
    }

    fn request_with_formats(&self, cfg: &Ernie55FlashConfig, view: CoreView, gpu_bytes: Vec<u64>, spark_bytes: Vec<u64>,
        reply_formats: cuteafd_core::spark_reply::SparkReplyFormats, formats: KvFormats) -> Result<(fit::FitRequest, PrefillPlan)> {
        ensure!(gpu_bytes.len() == self.devices().len() && spark_bytes.len() == self.peers.len(),
            "ERNIE physical rank budget count differs from launch");
        ensure!(!self.dspark || cfg.dspark_stages() > 0, "ERNIE checkpoint has no bundled dSpark");
        let prefill = prefill_shape(self.peers.len(), fit::serving_prefill_limits(self.dspark, self.peers.len()),
            PrefillOverrides { unit_rows: self.prefill_rows.map(|n| n as u64),
                waves: self.prefill_waves.map(u64::from), span_rows: self.prefill_span_rows.map(|n| n as u64),
                reserve_rows: None })?;
        let decode_rows = cuteafd_loader_plan::plan::decode_rows::resolve(
            &cuteafd_loader_ernie55_flash::plan::families::ernie55_flash::ERNIE55_FLASH,
            cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                requested: self.decode_rows.as_option(), concurrency: self.max_sequences as u64,
                decode_lanes: 1, rtx_gpus: gpu_bytes.len(),
                draft_length: self.draft_length.draft_length.map(|n| n as u32),
            })?;
        let mut prefix = self.prefix.clone();
        prefix.resolve_entries(self.max_sequences);
        let attention = resolve_attention(&self.attention_placement, gpu_bytes.len())?;
        let layout = LayoutOptions { rtx_bytes: gpu_bytes, spark_rank_bytes: spark_bytes,
            weight_budget_bytes: crate::shared::memory::budget::resident_weight_limit().0,
            ernie_mla_kv: formats.mla, ernie_draft_kv: formats.draft,
            #[cfg(test)] host_memory: Some((256 << 30, 256 << 30)),
            spark_bytes: 0, spark_reply_formats: reply_formats,
            host_cache_bytes: match prefix.host_cache_bytes { HostBudget::Auto => None, HostBudget::Bytes(bytes) => Some(bytes) },
            native_mtp_layers: if self.dspark { cfg.dspark_stages() } else { 0 },
            tp2_dflash: self.split_draft(),
            decode_graphs: self.decode_graphs(), concurrency: self.max_sequences as u64,
            mimo_prefix_entries: prefix.prefix_cache_entries as u64,
            mimo_prefix_mark_bytes: (prefix.prefix_cache_mark_mib as u64).saturating_mul(1 << 20),
            context_tokens: self.max_context.unwrap_or(0) as u64, pool_tokens: self.pool_tokens,
            onboard: Some(self.rtx_expert_layers), ..Default::default() };
        Ok((fit::eager_request_from_layout(cfg, view, &layout, self.peers.len(), decode_rows, prefill, formats, attention)?, prefill))
    }
}

fn device_budgets(args: &ServeArgs, precision: Option<Precision>) -> Result<(Vec<u64>, Option<TargetPrefill>)> {
    // Only device metadata, not allocation or weight/module preload. The
    // allocating fit performs the actual context/module census in startup.
    // SAFETY: private launch supplies the sealed native role.
    let lib = unsafe { cuteafd_ffi::NativeLibrary::load_for_experts(&args.native_lib, cuteafd_core::ExpertGeometry::ERNIE55_FLASH)? };
    let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
    let mut target = None;
    let mut budgets = Vec::new();
    for id in args.devices() {
        let info = lib.cuda_device_info(id)?;
        budgets.push(policy.gpu_cap_bytes(info.total_memory_bytes));
        if let Some(precision) = precision {
            ensure!((info.compute_capability_major, info.compute_capability_minor) == (12, 0),
                "ERNIE MUL1 qualification requires SM120");
            let device = crate::shared::memory::device::Device { library: &lib, id };
            let sms = device.run(|| lib.sm_count())?;
            target = Some(TargetPrefill { sms, precision });
        }
    }
    Ok((budgets, target))
}

pub async fn run(args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    use cuteafd_api::openai::{ModelEncoding, ModelProfile, NativeRequest, chat::ernie55_flash::ErnieEncoding};
    let formats = args.validate()?;
    let view = args.attention.selected_view.clone().map(Ok).unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    args.attention.validate_view(&view)?;
    let precision = qualification_precision()?;
    args.validate_mul1(view.mode(), precision)?;
    crate::cli::publish_core_view(&view);
    let encoding = ModelEncoding::Ernie55Flash(Arc::new(ErnieEncoding::from_snapshot(&args.snapshot)?));
    let eos = encoding.eos_token_ids();
    let model = args.model_id.clone().or_else(|| cuteafd_api::openai::snapshot_model_id(&args.snapshot))
        .context("ERNIE snapshot without HF identity requires --model-id")?;
    let api = args.api.load()?;
    let profile = ModelProfile::new(model, encoding);
    let (queue, mut receive) = tokio::sync::mpsc::channel::<NativeRequest>(
        cuteafd_core::concurrency::queue_depth(args.max_sequences as u64) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let worker_stats = stats.clone();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<(usize, console::Layout)>>();
    let console_model = profile.id.clone();
    let console_eos = eos.clone();
    let worker_args = args.clone();
    let worker = tokio::task::spawn_blocking(move || -> Result<()> {
        let mut ready = Some(ready_tx);
        let result = (|| {
            let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&view, cuteafd_loader_ernie55_flash::FAMILIES)?;
            let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
            cuteafd_bench::context::set_family("ernie55_flash");
            cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::ERNIE55_FLASH)
                .map_err(|previous| anyhow::anyhow!("ERNIE process geometry already fixed to {previous:?}"))?;
            let (gpu_bytes, target_prefill) = device_budgets(&worker_args, precision)?;
            let spark_bytes = if worker_args.peers.is_empty() { Vec::new() } else {
                use cuteafd_loader_placement::serving_capacity::spark_memory;
                let measured = spark_memory::live_bytes(worker_args.peers.len())?
                    .context("ERNIE requires current --spark-memory-samples in peer order")?;
                let cap = cuteafd_core::memory_policy::MemoryPolicy::current().spark_cap;
                ensure!(cap.is_none_or(|cap| measured.iter().all(|&bytes| bytes >= cap)),
                    "ERNIE Spark cap exceeds measured rank capacity");
                spark_memory::runtime_bytes(&worker_args.peers.iter().map(ToString::to_string).collect::<Vec<_>>())?
            };
            let (mut request, prefill) = worker_args.request_with_formats(&cfg, input.checkpoint().core_view(), gpu_bytes, spark_bytes,
                cuteafd_core::spark_reply::requested(), formats)?;
            // The same request drives measured program preload, allocating fit and rank binding.
            request.target_prefill = target_prefill;
            if let Some(target) = target_prefill {
                tracing::info!(?target, "ERNIE private MUL1 prefill qualification");
            }
            let topology = match worker_args.split_device {
                Some(split) => Topology::Pair([worker_args.device, split], &worker_args.peers),
                None => Topology::Spark { coordinator: worker_args.device, peers: &worker_args.peers },
            };
            let context = request.pool.context;
            let rows = request.decode_rows;
            let formats = request.formats;
            let rank_devices = worker_args.devices();
            // SAFETY: private launcher supplies matching native artifacts, the
            // scheduler borrows allocating fit/owners and drains before release.
            unsafe { startup::serve_target(&input, request, topology, &worker_args.native_lib,
                &worker_args.manifest, &mut receive, &worker_stats, worker_args.max_sequences,
                eos, worker_args.draft_length, worker_args.decode_graphs(), worker_args.decode_graph_buckets,
                worker_args.prefill_packing, worker_args.decode_share,
                worker_args.prefix.clone(), worker_args.loop_abort.config(), worker_args.token_io.token_select, |fit| {
                    let served = usize::try_from(context.served(fit.pool_tokens))?;
                    worker_args.prefix.reserve.config(served)?;
                    let layout = &fit.target_ranks;
                    ensure!(!layout.is_empty() && layout.iter().all(|rank| rank.context >= served),
                        "ERNIE allocating context shorter than served context");
                    let mut prefix = worker_args.prefix.clone();
                    prefix.resolve_entries(worker_args.max_sequences);
                    use cuteafd_bench::context::ResolvedSettings;
                    ResolvedSettings::prefill(prefill).value("decode-rows", rows)
                        .value("max-context-tokens", served).value("pool-tokens", fit.pool_tokens)
                        .value("rtx-expert-layers", fit.onboarded).value("prefix-cache-entries", prefix.prefix_cache_entries)
                        .value("mla-kv-cache", formats.mla.label()).value("draft-kv-cache", formats.draft.label())
                        .value("max-sequences", worker_args.max_sequences)
                        .value("decode-graphs", worker_args.decode_graphs())
                        .value("gpu-graph-reserve", if fit.graph_reserve.is_empty() { "0".into() }
                            else { fit.graph_reserve.iter().map(|r| r.bytes.to_string()).collect::<Vec<_>>().join(",") })
                        .publish();
                    cuteafd_bench::context::set_resolved("tp2-dflash", if fit.draft_ranks.len() == 2 { "true" } else { "false" });
                    publish_drafter(fit, &rank_devices)?;
                    let draft_mode = if fit.draft_ranks.is_empty() { "no speculation".into() }
                        else { worker_args.draft_length.label(cfg.dspark_block) };
                    cuteafd_bench::context::set_resolved("draft-mode", &draft_mode);
                    tracing::info!(fit = %serde_json::to_string(&fit.devices)?, pool_tokens = fit.pool_tokens,
                        onboarded = fit.onboarded, "ERNIE allocating fit");
                    let console_layout = console_layout(&worker_args, console_model, console_eos, &cfg,
                        ConsolePlacement::from_fit(fit));
                    let _ = ready.take().context("ERNIE duplicate readiness")?.send(Ok((served, console_layout)));
                    Ok(())
                }) }
        })();
        crate::shared::serve::forward_initialization(result, ready.is_some(), "ERNIE initialization failed", |error|
            ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result {
                Err(error) => error, Ok(_) => unreachable!("sent error") }))
    });
    let (context, console_layout) = ready_rx.await.context("ERNIE worker exited before readiness")??;
    let limits = args.prefix.reserve.limits(context)?;
    let snapshot = args.snapshot;
    let hub = console::hub(args.console.console_text, || Ok(console_layout));
    let router = cuteafd_api::openai::router_for_model(queue, limits, stats,
        std::time::Duration::from_secs(25), hub.clone(), api.serve(profile, &snapshot)?);
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "ernie55_flash") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "ernie55_flash").await?;
    Ok(())
}

/// Read-only summary of the allocating fit. Never infer onboarding or draft
/// ownership from the operator's requested settings (in particular Auto).
struct ConsolePlacement {
    rtx: usize,
    sparks: usize,
    rtx_layers: Vec<usize>,
    spark_layers: Vec<usize>,
    draft_ranks: usize,
}

impl ConsolePlacement {
    fn from_fit(fit: &fit::Fit) -> Self {
        Self {
            rtx: fit.target_ranks.len(),
            sparks: fit.spark.as_ref().map_or(0, |spark| spark.working.spark_ranks),
            rtx_layers: fit.resident_experts.first().map_or_else(Vec::new, |rank| rank.layers.clone()),
            spark_layers: fit.spark.as_ref().map_or_else(Vec::new, |spark| spark.working.spark_layers.clone()),
            draft_ranks: fit.draft_ranks.len(),
        }
    }
}

fn console_layout(args: &ServeArgs, model: String, eos: Vec<u32>, cfg: &Ernie55FlashConfig,
    placement: ConsolePlacement) -> console::Layout {
    use console::{Color::*, StepGroup};
    let mut layout = console::Layout::new("ernie55_flash", model, args.snapshot.clone());
    layout.hardware = console::hardware(placement.rtx, placement.sparks, !placement.rtx_layers.is_empty());
    layout.split = (placement.rtx == 2).then(|| "MLA-DSA layer ownership; HCA heads split + replicated KV".into());
    layout.lanes = 1;
    layout.concurrency = args.max_sequences;
    layout.eos = eos;
    let draft_placement = match placement.draft_ranks {
        0 => "off",
        1 => "whole on rank 0",
        _ => "TP2 split",
    };
    let positions = args.draft_length.effective(cfg.dspark_block);
    if placement.draft_ranks > 0 && positions > 0 {
        layout.speculator = Some(console::Speculator {
            name: format!("dSpark ({draft_placement})"),
            positions,
            policy: args.draft_length.label(cfg.dspark_block),
        });
    }
    // Only the shared scheduler's measured stages. ERNIE does not yet emit
    // separate GPU/exchange or per-layer timings, so don't claim those.
    layout.steps = vec![
        StepGroup::new("Decode step", "host clock", &[
            ("round.cycle", "step", Target), ("draft", "draft + proposal plan", Accepted),
            ("verify", "verify pass + token selection", Target), ("emit", "accept + stream", Ink),
            ("commit", "accepted state + draft context", Accepted),
        ]),
        StepGroup::admission(false),
    ];
    let mut layers = console::Layers::host_clock();
    layers.title = "Layer ownership · per-layer timings not instrumented".into();
    layers.class = (0..cfg.layers).map(|layer|
        console::layer_class(layer < cfg.first_dense, placement.spark_layers.contains(&layer))).collect();
    layout.layers = Some(layers);
    let mla_by_rank: Vec<Vec<usize>> = (0..placement.rtx).map(|rank| {
        cfg.mla_layers().into_iter().filter(|&layer| cfg.mla_owner(layer, placement.rtx) == Some(rank)).collect()
    }).collect();
    layout.extra = serde_json::json!({
        "attention": {
            "mla_dsa_layers_by_rank": mla_by_rank,
            "hca_layers": cfg.hca_layers(),
            "hca_placement": if placement.rtx == 2 { "head split, replicated KV" } else { "whole" },
        },
        "experts": {
            "rtx_layers": placement.rtx_layers,
            "spark_layers": placement.spark_layers,
            "rtx_placement": if placement.rtx == 2 { "balanced TP2" } else { "whole" },
            "spark_ranks": placement.sparks,
        },
        "draft": { "placement": draft_placement, "ranks": placement.draft_ranks },
    });
    layout
}

fn publish_drafter(fit: &fit::Fit, devices: &[i32]) -> Result<()> {
    use cuteafd_bench::report::{DrafterKind, DrafterLayout, DrafterPlacement, DrafterRank};
    if fit.draft_ranks.is_empty() {
        cuteafd_bench::context::set_drafter(DrafterLayout::NONE);
        return Ok(());
    }
    ensure!(fit.draft_ranks.len() <= devices.len(), "ERNIE draft report rank count");
    let ranks = devices.iter().take(fit.draft_ranks.len()).copied().map(DrafterRank::CudaRank).collect::<Vec<_>>();
    // Same named drafter allocation items as the allocating fit, with no guessed bytes.
    let arena_bytes = fit.devices.iter().take(ranks.len()).map(|device|
        device.items.iter().filter(|item| item.category == cuteafd_core::memory_layout::Category::Drafter)
            .map(|item| item.bytes).sum()).collect();
    cuteafd_bench::context::set_drafter(DrafterLayout { kind: DrafterKind::Dspark, lead: ranks.first().copied(),
        placement: Some(if ranks.len() == 1 { DrafterPlacement::Whole } else { DrafterPlacement::Split }),
        ranks, arena_bytes, gpu_uuids: Default::default() });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use cuteafd_loader_placement::placement::OnboardSetting;
    use cuteafd_loader_plan::{plan::Family, plan::family::RuntimeStatus, plan::testing::SimCluster};

    fn cfg() -> Result<Ernie55FlashConfig> {
        Ernie55FlashConfig::from_hf(&serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"))?)
    }

    fn args(extra: &[&str]) -> Result<ServeArgs> {
        let mut argv = vec!["cuteafd", "serve-ernie55f", "--snapshot", "/fixture", "--native-lib", "/native",
            "--prefix-partial", "off"];
        if !extra.contains(&"--max-sequences") { argv.extend(["--max-sequences", "8"]); }
        if !extra.contains(&"--listen") { argv.extend(["--listen", "127.0.0.1:8000"]); }
        argv.extend(extra);
        let crate::cli::Commands::ServeErnie55f(args) = crate::cli::Cli::try_parse_from(argv)?.command
            else { anyhow::bail!("hidden ERNIE command was not parsed") };
        Ok(args)
    }

    #[test]
    fn mul1_qualification_requires_private_tp1_compact_launch() -> Result<()> {
        let a = args(&["--peers", "10.55.0.1:19000", "--decode-graphs", "false"])?;
        a.validate_mul1(CoreView::Original, None)?;
        let precision = Some(Precision::A16);
        assert!(a.validate_mul1(CoreView::K8Compact, precision).is_err());
        let mut a = args(&["--peers", "10.55.0.1:19000", "--decode-graphs", "false", "--ernie-mul1-qualification"])?;
        assert!(a.validate_mul1(CoreView::K8Compact, None).is_err());
        a.validate_mul1(CoreView::K8Compact, precision)?;
        a.validate_mul1(CoreView::K6Compact, Some(Precision::A8))?;
        for view in [CoreView::Original, CoreView::Fp8Compact] {
            assert!(a.validate_mul1(view, precision).is_err());
        }
        a.decode_graphs = Some(true);
        assert!(a.validate_mul1(CoreView::K8Compact, precision).is_err());
        a.decode_graphs = Some(false);
        a.split_device = Some(1);
        assert!(a.validate_mul1(CoreView::K8Compact, precision).is_err());
        a.split_device = None;
        a.listen = "0.0.0.0:8000".parse()?;
        assert!(a.validate_mul1(CoreView::K8Compact, precision).is_err());
        Ok(())
    }

    #[test]
    fn console_layout_reports_admitted_ownership() -> Result<()> {
        let cfg = cfg()?;
        let routed = cfg.routed_layers();
        // Exercise min, max, mixed, no onboard, and no drafter. CLI
        // defaults are deliberately not the source of the admitted placement.
        for (rtx, sparks, onboarded, draft_ranks, hardware, draft_label) in [
            (1, 2, 19, 1, "1×RTX + 2 Spark", "whole on rank 0"),
            (2, 0, routed.len(), 2, "2×RTX, local experts", "TP2 split"),
            (2, 4, 12, 1, "2×RTX + 4 Spark", "whole on rank 0"),
            (1, 4, 0, 0, "1×RTX + 4 Spark", "off"),
        ] {
            let args = args(&["--max-sequences", "16", "--console-text=false", "--draft-length", "3"])?;
            let settings = ConsolePlacement { rtx, sparks, rtx_layers: routed[..onboarded].to_vec(),
                spark_layers: routed[onboarded..].to_vec(), draft_ranks };
            let eos = vec![42, 43];
            let layout = console_layout(&args, "ernie-test".into(), eos, &cfg, settings);
            assert_eq!(layout.eos, vec![42, 43]); // text view receives the same EOS IDs as serving
            let value = layout.json(args.console.console_text);
            assert_eq!(value["family"], "ernie55_flash");
            assert_eq!(value["model"], "ernie-test");
            assert_eq!(value["layout"], hardware);
            assert_eq!(value["lanes"], 1);
            assert_eq!(value["concurrency"], 16);
            assert_eq!(value["text"], false);
            assert_eq!(!value["split"].is_null(), rtx == 2);
            assert_eq!(value["extra"]["attention"]["hca_layers"], serde_json::json!(cfg.hca_layers()));
            assert_eq!(value["extra"]["attention"]["hca_placement"],
                if rtx == 2 { "head split, replicated KV" } else { "whole" });
            let mla = cfg.mla_layers();
            let owners: Vec<Vec<usize>> = (0..rtx).map(|rank|
                mla.iter().copied().skip(rank).step_by(rtx).collect()).collect();
            assert_eq!(value["extra"]["attention"]["mla_dsa_layers_by_rank"], serde_json::json!(owners));
            assert_eq!(value["extra"]["experts"]["rtx_layers"], serde_json::json!(&routed[..onboarded]));
            assert_eq!(value["extra"]["experts"]["spark_layers"], serde_json::json!(&routed[onboarded..]));
            assert_eq!(value["extra"]["experts"]["spark_ranks"], sparks);
            assert_eq!(value["extra"]["experts"]["rtx_placement"], if rtx == 2 { "balanced TP2" } else { "whole" });
            assert_eq!(value["extra"]["draft"]["placement"], draft_label);
            assert_eq!(value["extra"]["draft"]["ranks"], draft_ranks);
            if draft_ranks > 0 {
                assert_eq!(value["speculator"]["name"], format!("dSpark ({draft_label})"));
                assert_eq!(value["speculator"]["positions"], 3.min(cfg.dspark_block));
                assert_eq!(value["speculator"]["policy"], format!("fixed {}", 3.min(cfg.dspark_block)));
            } else {
                assert!(value["speculator"].is_null());
            }
            let classes: Vec<u8> = (0..cfg.layers).map(|layer| if layer < cfg.first_dense { 0 }
                else if layer < cfg.first_dense + onboarded { 2 } else { 1 }).collect();
            assert_eq!(value["layers"]["class"], serde_json::json!(classes));
            let steps: Vec<&str> = layout.steps.iter().flat_map(|group| group.rows.iter().map(|row| row.0.as_str())).collect();
            assert_eq!(steps, ["round.cycle", "draft", "verify", "emit", "commit",
                "prefill.chunk", "prefill.short", "prefill.restore"]);
        }
        Ok(())
    }

    #[test]
    fn ernie_public_default_requires_api_key() -> Result<()> {
        let argv = ["cuteafd", "serve-ernie55f", "--snapshot", "/fixture", "--native-lib", "/native",
            "--prefix-partial", "off", "--split-device", "1"];
        let parse = |extra: &[&str]| -> Result<ServeArgs> {
            let crate::cli::Commands::ServeErnie55f(args) = crate::cli::Cli::try_parse_from(
                argv.into_iter().chain(extra.iter().copied()))?.command
                else { anyhow::bail!("ERNIE command was not parsed") };
            Ok(args)
        };
        let public = parse(&[])?;
        assert_eq!(public.listen, "0.0.0.0:8000".parse::<SocketAddr>()?);
        assert!(public.validate().unwrap_err().to_string().contains("--api-key-file"));
        parse(&["--api-key-file", "/fixture/key"])?.validate()?;
        for addr in ["127.0.0.1:8000", "[::1]:8000"] {
            parse(&["--listen", addr])?.validate()?;
        }
        Ok(())
    }

    #[test]
    fn console_text_and_off_policy_are_independent_of_allocated_drafter() -> Result<()> {
        let cfg = cfg()?;
        let args = args(&["--console-text=true", "--draft-policy", "off"])?;
        let layout = console_layout(&args, "ernie-test".into(), vec![42], &cfg, ConsolePlacement {
            rtx: 2, sparks: 0, rtx_layers: cfg.routed_layers(), spark_layers: vec![], draft_ranks: 2,
        });
        let value = layout.json(args.console.console_text);
        assert_eq!(value["text"], true);
        assert!(value["speculator"].is_null());
        assert_eq!(value["extra"]["draft"]["placement"], "TP2 split");
        Ok(())
    }

    #[test]
    fn ernie_private_launch_settings_match_planner_fit_input() -> Result<()> {
        let cfg = cfg()?;
        for (shape, gpus, sparks) in [
            (vec!["--peers", "10.55.0.1:19000,10.55.0.2:19000"], 1, 2),
            (vec!["--split-device", "1"], 2, 0),
        ] {
            // Min takes the planned waves with the drafter on or off; max holds one unit.
            let arms: &[(bool, &str, &str)] = if sparks == 0 {
                &[(false, "1024", "1"), (true, "128", "1"), (true, "2048", "1"), (true, "2752", "1")]
            } else {
                &[(false, "1024", "1"), (true, "128", "1"), (true, "2752", "1"), (true, "2752", "3"),
                    (false, "2752", "3"), (true, "2048", "4"), (true, "128", "3")]
            };
            // Each arm with retained host off, fixed and automatic.
            for (&(drafter, rows, waves), host) in arms.iter().flat_map(|arm| ["0", "1GiB", "auto"].map(|host| (arm, host))) {
                let mut extra = shape.clone();
                extra.extend(["--decode-graphs", "false", "--dspark", if drafter { "true" } else { "false" }, "--decode-rows", "32",
                    "--prefill-rows", rows, "--prefill-waves", waves, "--prefix-cache-entries", "5",
                    "--prefix-cache-mark-mib", "768", "--max-context-tokens", "32768", "--host-cache-bytes", host,
                    "--pool-tokens", "2097152", "--rtx-expert-layers", "auto", "--core-view", "k8-compact"]);
                let args = args(&extra)?;
                let caps = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus];
                let remote_caps = vec![115 << 30; sparks];
                // The CPU request publishes the resolved prefix entry count.
                // The other serving facts are deliberately withheld until
                // allocating readiness, and the seam asserts that boundary.
                let (served, prefill) = crate::commands::bench::assert_resolved_family_seam(
                    "serve-ernie55f", &["attention-placement", "decode-rows", "max-context-tokens",
                        "pool-tokens", "prefill-rows", "prefill-span-rows", "prefill-waves",
                        "rtx-expert-layers"],
                    || args.request(&cfg, args.attention.core_view, caps.clone(), remote_caps.clone(), Default::default()))?;
                let mut options = SimCluster::rtx_pro(gpus, sparks).host_gib(256,256).plan_options();
                let layout = options.layout.as_mut().unwrap();
                layout.rtx_bytes = caps; layout.spark_bytes = 0; layout.spark_rank_bytes = remote_caps;
                layout.weight_budget_bytes = layout.rtx_bytes[0];
                layout.host_cache_bytes = match host { "0" => Some(0), "1GiB" => Some(1 << 30), _ => None };
                layout.decode_graphs = false;
                layout.concurrency = 8; layout.native_mtp_layers = if drafter { cfg.dspark_stages() } else { 0 };
                layout.tp2_dflash = drafter && gpus == 2;
                layout.mimo_prefix_entries = 5; layout.mimo_prefix_mark_bytes = 768 << 20;
                layout.context_tokens = 32768; layout.pool_tokens = Some(2097152);
                layout.onboard = Some(OnboardSetting::Auto);
                let plan = prefill_shape(sparks, fit::serving_prefill_limits(drafter, sparks), PrefillOverrides {
                    unit_rows: Some(rows.parse()?), waves: Some(waves.parse()?), ..Default::default() })?;
                assert_eq!(prefill, plan);
                let expected = fit::eager_request_from_layout(&cfg, CoreView::K8Compact, layout, sparks, 32, plan, KvFormats::DEFAULT, AttentionPlacement::Layers)?;
                assert_eq!(format!("{served:?}"), format!("{expected:?}"));
                assert_eq!(served.host_cache_enabled, host != "0");
            }
        }
        Ok(())
    }

    #[test]
    fn ernie_row_boundaries_match_planner_request() -> Result<()> {
        let cfg = cfg()?;
        for (shape, gpus, sparks) in [
            (vec!["--peers", "10.55.0.1:19000,10.55.0.2:19000"], 1, 2),
            (vec!["--split-device", "1"], 2, 0),
        ] {
            for rows in [64u32, 65, 96, 128] {
                let rows_arg = rows.to_string();
                let mut extra = shape.clone();
                extra.extend(["--dspark", "true", "--max-sequences", "16", "--decode-rows", &rows_arg,
                    "--core-view", "k8-compact", "--prefill-rows", "1024", "--prefill-waves", "1"]);
                let args = args(&extra)?;
                let (served, _) = args.request(&cfg, args.attention.core_view,
                    vec![96 << 30; gpus], vec![115 << 30; sparks], Default::default())?;
                let planned = cuteafd_loader_plan::plan::resolve_decode_rows("ernie55_flash",
                    cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                        requested: Some(rows), concurrency: 16, decode_lanes: 1,
                        rtx_gpus: gpus, draft_length: None,
                    })?;
                assert_eq!(served.decode_rows, planned);
            }
        }
        Ok(())
    }

    #[test]
    fn ernie_private_retained_host_keeps_auto_placement_and_exact_marks() -> Result<()> {
        use crate::shared::prefix::budget::HostMemory;
        use cuteafd_loader_ernie55_flash::families::ernie55_flash::execution::TargetCacheGeometry;
        use cuteafd_engine::prefix::{FamilyLayout,MarkStore,PageOwners};
        let cfg=cfg()?;
        let memory=HostMemory { total:256<<30, available:256<<30 };
        for (topology,gpus,sparks) in [
            (vec!["--peers","10.55.0.1:19000,10.55.0.2:19000"],1,2),
            (vec!["--split-device","1"],2,0),
        ] {
            for host in ["1GiB","auto"] {
                // Automatic pool and expert layers (the CLI defaults).
                let mut base=topology.clone();
                base.extend(["--decode-graphs","false","--prefix-cache-entries","5","--host-cache-bytes",host,"--dspark","true"]);
                let args=args(&base)?;
                let (request,_)=args.request(&cfg,args.attention.core_view,vec![96<<30;gpus],vec![115<<30;sparks],Default::default())?;
                assert!(request.host_cache_enabled && request.graph_reserve.is_empty());
                assert!(request.pool.requested.is_none() && matches!(request.onboard,cuteafd_loader_placement::placement::Onboard::Auto));
                assert_eq!(request.prefix_mark_slots as u64,cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS);
                let geometry=TargetCacheGeometry::host_geometry(&cfg,gpus,true,KvFormats::DEFAULT)?;
                let layout=FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows:geometry.unit_rows as usize,pages:8192,
                    page_bytes:geometry.page_bytes as usize,mark_bytes:geometry.mark_bytes as usize,
                    draft_bytes:geometry.draft_bytes as usize,draft_page_bytes:0,
                    rule:cuteafd_core::prefix::ReuseRule::EXACT,mark_store:MarkStore::Arena,page_owners:PageOwners::Uniform };
                // The planner's host ledger and the retained adapter resolve the
                // same quota from the same slab geometry and host total.
                let explicit=(host=="1GiB").then_some(1u64<<30);
                let runtime=args.prefix.resolve_host_config_with(layout,32768,8,|| Ok(memory))?.context("host config missing")?;
                assert_eq!(runtime.chunk_bytes,geometry.chunk_bytes().min(runtime.bytes));
                assert_eq!(Ok(runtime.bytes),geometry.resolve(explicit,32768,8,memory.total,geometry.chunk_bytes()));
                assert!(runtime.bytes>0);
            }
        }
        Ok(())
    }

    #[test]
    fn ernie_graphs_with_retained_host_charge_the_layout_working_set() -> Result<()> {
        let cfg=cfg()?;
        for (shape,gpus,sparks) in [
            (vec!["--peers","10.55.0.1:19000,10.55.0.2:19000"],1,2),
            (vec!["--split-device","1"],2,0),
        ] {
            // The automatic shape and the 128 x 1 unit, with the host tier off and on:
            // decode and verify graphs capture neither prefill intake nor host offload.
            for unit in [vec![],vec!["--prefill-rows","128","--prefill-waves","1"]] {
                let mut extra=shape.clone();
                extra.extend(["--core-view","k8-compact","--decode-rows","64","--max-sequences","64","--mla-kv-cache","fp8"]);
                extra.extend(unit);
                let off=args(&[extra.clone(),vec!["--host-cache-bytes","0"]].concat())?;
                let (off,_)=off.request(&cfg,CoreView::K8Compact,vec![96<<30;gpus],vec![115<<30;sparks],Default::default())?;
                extra.extend(["--host-cache-bytes","auto"]);
                let args=args(&extra)?;
                assert!(args.decode_graphs());
                let (request,_)=args.request(&cfg,CoreView::K8Compact,vec![96<<30;gpus],vec![115<<30;sparks],Default::default())?;
                assert!(request.host_cache_enabled && request.pool.requested.is_none());
                assert!(matches!(request.onboard,cuteafd_loader_placement::placement::Onboard::Auto));
                assert_eq!(request.prefix_mark_slots as u64,cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS);
                assert_eq!(request.graph_reserve,off.graph_reserve);
                let layout=cuteafd_loader_ernie55_flash::serving_capacity::ernie55_graphs::ErnieGraphLayout::resolve(gpus,sparks, AttentionPlacement::Layers);
                for (rank,policy) in request.graph_reserve.iter().enumerate() {
                    let census=cuteafd_loader_ernie55_flash::serving_capacity::ernie55_graphs::working_set(layout,rank).context("layout census")?;
                    assert_eq!(*policy,cuteafd_loader_placement::placement::graph_reserve::resolve_working_set(
                        None,None,None,rank,census)?);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ernie_bf16_qualification_refuses_without_capability_and_matches_fit_geometry() -> Result<()> {
        use cuteafd_core::DsparkRingKvLayout;
        let cfg = cfg()?;
        let dir = tempfile::tempdir()?;
        for (gpus, sparks, split) in [(1, 2, false), (2, 0, false), (2, 0, true)] {
            let mut shape = if gpus == 1 { vec!["--peers", "10.55.0.1:19000,10.55.0.2:19000"] }
                else { vec!["--split-device", "1", "--tp2-dflash", if split {"true"} else {"false"}] };
            shape.extend(["--decode-graphs", "false", "--draft-kv-cache", "bf16", "--prefill-rows", "128",
                "--prefill-waves", "1", "--decode-rows", "32", "--max-context-tokens", "32768",
                "--host-cache-bytes", "0", "--prefix-cache-entries", "5", "--prefix-cache-mark-mib", "768",
                "--pool-tokens", "2097152"]);
            let mut a = args(&shape)?;
            assert!(a.validate().is_err());
            a.ernie_draft_qualification = Some(dir.path().to_owned());
            assert!(a.validate().is_err());
            // Pure geometry seam only; actual capability is tested against the
            // sealed native artifact below, not simulated by this test.
            let formats = KvFormats { draft: DsparkRingKvLayout::Bf16, ..KvFormats::DEFAULT };
            let caps = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus];
            let remote = vec![115 << 30; sparks];
            let (served, prefill) = a.request_with_formats(&cfg, CoreView::K8Compact, caps.clone(),
                remote.clone(), Default::default(), formats)?;
            let mut options = SimCluster::rtx_pro(gpus, sparks).host_gib(256,256).plan_options();
            let layout = options.layout.as_mut().unwrap();
            layout.rtx_bytes = caps; layout.spark_bytes = 0; layout.spark_rank_bytes = remote;
            layout.weight_budget_bytes = layout.rtx_bytes[0];
            layout.ernie_mla_kv = formats.mla;
            layout.ernie_draft_kv = formats.draft;
            layout.native_mtp_layers = cfg.dspark_stages();
            layout.tp2_dflash = split;
            layout.decode_graphs = false;
            layout.host_cache_bytes = Some(0);
            layout.mimo_prefix_entries = 5; layout.mimo_prefix_mark_bytes = 768 << 20;
            layout.context_tokens = 32768; layout.pool_tokens = Some(2097152); layout.concurrency = 8;
            layout.onboard = Some(OnboardSetting::Auto);
            let planner = fit::eager_request_from_layout(&cfg, CoreView::K8Compact, layout, sparks, 32, prefill, formats, AttentionPlacement::Layers)?;
            assert_eq!(format!("{served:?}"), format!("{planner:?}"));
            assert_eq!(served.formats.draft, DsparkRingKvLayout::Bf16);
            assert_eq!(served.draft_world(), if split { 2 } else { 1 });
            layout.ernie_draft_kv = DsparkRingKvLayout::Fp8;
            assert!(fit::eager_request_from_layout(&cfg, CoreView::K8Compact, layout, sparks, 32, prefill, formats, AttentionPlacement::Layers).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "CPU only, requires a real sealed #257 coordinator bundle"]
    fn ernie_sealed_bf16_qualification_preflight() -> Result<()> {
        let root = PathBuf::from(std::env::var_os("CUTEAFD_ERNIE_DRAFT_QUALIFICATION").context("qualification bundle")?);
        let mut a = args(&["--split-device", "1", "--draft-kv-cache", "bf16", "--decode-graphs", "false"])?;
        a.native_lib = root.join("libcuteafd_native.so");
        a.manifest = root.join("PROGRAMS.json");
        a.ernie_draft_qualification = Some(root.clone());
        let formats = a.validate()?;
        assert_eq!(formats.draft, cuteafd_core::DsparkRingKvLayout::Bf16);
        let (request, _) = a.request_with_formats(&cfg()?, CoreView::K8Compact,
            vec![96 << 30; 2], vec![], Default::default(), formats)?;
        assert_eq!(request.formats, formats);
        Ok(())
    }

    #[test]
    fn ernie_private_launch_preserves_selected_mla_format() -> Result<()> {
        let cfg = cfg()?;
        let omitted = args(&["--split-device", "1"])?;
        assert_eq!(omitted.validate()?, KvFormats::DEFAULT);
        assert_eq!(omitted.validate()?.mla, cuteafd_core::MlaKvLayout::I8);
        for format in ["fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"] {
            let args = args(&["--split-device", "1", "--decode-graphs", "false", "--mla-kv-cache", format])?;
            let (request, _) = args.request(&cfg, args.attention.core_view, vec![96 << 30; 2], vec![], Default::default())?;
            let expected = KvFormats::resolve(&cuteafd_core::KvFormatSet {
                mla: Some(format.parse()?), ..Default::default()
            })?;
            assert_eq!(request.formats, expected);
        }
        Ok(())
    }

    #[test]
    fn new_topology_and_whole_lead_graph_defaults_are_eager() -> Result<()> {
        let cfg = cfg()?;
        let peers = "10.55.0.1:19000,10.55.0.2:19000,10.55.0.3:19000,10.55.0.4:19000";
        for argv in [vec!["--peers", peers],
            vec!["--split-device", "1", "--peers", peers, "--rtx-expert-layers", "12"],
            vec!["--split-device", "1", "--tp2-dflash", "false"]] {
            let parsed = args(&argv)?;
            assert!(!parsed.decode_graphs());
            let (request, _) = parsed.request(&cfg, CoreView::K8Compact, vec![96 << 30; parsed.devices().len()],
                vec![115 << 30; parsed.peers.len()], Default::default())?;
            assert!(request.graph_reserve.is_empty());
        }
        let mixed = args(&["--split-device", "1", "--peers", peers, "--rtx-expert-layers", "12", "--decode-graphs", "true"])?;
        assert!(mixed.request(&cfg, CoreView::K8Compact, vec![96 << 30; 2], vec![115 << 30; 4], Default::default()).is_err());
        Ok(())
    }

    #[test]
    fn ernie_measured_fp8_graph_admission_is_topology_specific() -> Result<()> {
        let cfg = cfg()?;
        for (shape, gpus, sparks, expected) in [
            (vec!["--peers", "10.55.0.1:19000,10.55.0.2:19000"], 1, 2, vec![(180u64, 188u64)]),
            (vec!["--split-device", "1"], 2, 0, vec![(234u64, 282u64), (232u64, 280u64)]),
        ] {
            let mut extra = shape.clone();
            extra.extend(["--core-view", "k8-compact", "--decode-rows", "64", "--prefill-rows", "128", "--max-sequences", "64", "--mla-kv-cache", "fp8"]);
            let parsed = args(&extra)?;
            let (request, _) = parsed.request(&cfg, CoreView::K8Compact, vec![96 << 30; gpus],
                vec![115 << 30; sparks], Default::default())?;
            assert!(parsed.decode_graphs() && request.pool.requested.is_none());
            assert!(matches!(request.onboard, cuteafd_loader_placement::placement::Onboard::Auto));
            assert_eq!(request.graph_reserve.len(), gpus);
            for (policy, &(soft_mib, hard_mib)) in request.graph_reserve.iter().zip(&expected) {
                assert_eq!(policy.source, "working-set reserve");
                assert_eq!(policy.base_bytes, soft_mib << 20);
                assert_eq!(policy.bytes, hard_mib << 20);
            }
            // Other core views fall back to the topology's family envelope.
            for view in ["original", "k6-compact", "fp8-compact"] {
                let mut fallback_extra = shape.clone();
                fallback_extra.extend(["--core-view", view, "--decode-rows", "64", "--prefill-rows", "128"]);
                let fallback_args = args(&fallback_extra)?;
                let parsed_view = view.parse()?;
                let (fallback_req, _) = fallback_args.request(&cfg, parsed_view, vec![96 << 30; gpus],
                    vec![115 << 30; sparks], Default::default())?;
                assert!(fallback_req.pool.requested.is_none());
                assert!(matches!(fallback_req.onboard, cuteafd_loader_placement::placement::Onboard::Auto));
                for (policy, &(_, hard_mib)) in fallback_req.graph_reserve.iter().zip(&expected) {
                    assert_eq!(policy.source, "family × ranks envelope");
                    assert_eq!(policy.bytes, hard_mib << 20);
                }
            }
        }
        // The automatic shapes (max 2048 x 1, min 2752 x 3) take the layout's working set:
        // 188 MiB on 1 RTX + 2 Sparks, 282/280 MiB on the ranks of 2 RTX.
        for (shape, gpus, sparks, hard_mib, unit, waves) in [
            (vec!["--peers", "10.55.0.1:19000,10.55.0.2:19000"], 1, 2, vec![188u64], 2752, 3),
            (vec!["--split-device", "1"], 2, 0, vec![282, 280], 2048, 1),
        ] {
            let mut extra = shape;
            extra.extend(["--core-view", "k8-compact", "--decode-rows", "64", "--max-sequences", "64", "--mla-kv-cache", "fp8"]);
            let args = args(&extra)?;
            let (request, prefill) = args.request(&cfg, CoreView::K8Compact, vec![96 << 30; gpus],
                vec![115 << 30; sparks], Default::default())?;
            assert_eq!((prefill.unit_rows, prefill.waves), (unit, waves));
            assert_eq!(request.graph_reserve.iter().map(|policy| (policy.source, policy.bytes)).collect::<Vec<_>>(),
                hard_mib.iter().map(|mib| ("working-set reserve", mib << 20)).collect::<Vec<_>>());
        }
        Ok(())
    }

    #[test]
    fn ernie_unmeasured_modes_fall_back_to_envelope_with_auto_fit() -> Result<()> {
        let cfg = cfg()?;
        for extra in [
            vec!["--core-view", "original"],
            vec!["--core-view", "k6-compact"],
            vec!["--core-view", "fp8-compact"],
            vec!["--core-view", "k8-compact", "--dspark", "false"],
            vec!["--core-view", "k8-compact", "--mla-kv-cache", "bf16"],
            vec!["--core-view", "k8-compact"],
            vec!["--core-view", "k8-compact", "--mla-kv-cache", "i8"],
            vec!["--core-view", "k8-compact", "--mla-kv-cache", "i8:i8"],
            vec!["--core-view", "k8-compact", "--mla-kv-cache", "i4"],
            vec!["--core-view", "k8-compact", "--mla-kv-cache", "i4:i8"],
            vec!["--core-view", "k8-compact", "--decode-rows", "32"],
        ] {
            let mut argv = vec!["--split-device", "1"];
            argv.extend(extra.iter().copied());
            let parsed = args(&argv)?;
            assert!(parsed.decode_graphs());
            let (request, _) = parsed.request(&cfg, parsed.attention.core_view, vec![96 << 30; 2],
                vec![], Default::default())?;
            assert!(request.pool.requested.is_none());
            assert!(matches!(request.onboard, cuteafd_loader_placement::placement::Onboard::Auto));
            assert_eq!(
                request.graph_reserve.iter().map(|r| (r.source, r.bytes)).collect::<Vec<_>>(),
                vec![("family × ranks envelope", 282 << 20), ("family × ranks envelope", 280 << 20)],
                "{extra:?}",
            );
        }
        // Invalid sequence/row combinations still fail even with envelope fallback.
        for bad in [
            vec!["--max-sequences", "65"],
            vec!["--max-sequences", "64", "--decode-rows", "32"],
        ] {
            let mut argv = vec!["--split-device", "1", "--core-view", "k8-compact"];
            argv.extend(bad.iter().copied());
            let parsed = args(&argv)?;
            assert!(parsed.request(&cfg, CoreView::K8Compact, vec![96 << 30; 2],
                vec![], Default::default()).is_err(), "{bad:?}");
        }
        // Smaller state banks change captured pointers/extents; they require a new census.
        // Until measured, use the existing unmeasured-family envelope.
        for c in ["1", "4", "16", "17", "32"] {
            // The automatic 2048-row unit and explicit ones alike.
            for rows in [None, Some("64"), Some("128"), Some("4096")] {
                let mut extra = vec!["--split-device", "1", "--core-view", "k8-compact", "--max-sequences", c];
                extra.extend(rows.map(|rows| ["--prefill-rows", rows]).into_iter().flatten());
                let args = args(&extra)?;
                let (request, prefill) = args.request(&cfg, CoreView::K8Compact, vec![96 << 30; 2],
                    vec![], Default::default())?;
                assert_eq!(prefill.unit_rows, rows.map_or(Ok(2048), str::parse::<u64>)?);
                assert_eq!(
                    request.graph_reserve.iter().map(|r| (r.source, r.bytes)).collect::<Vec<_>>(),
                    vec![("family × ranks envelope", 282 << 20), ("family × ranks envelope", 280 << 20)],
                );
            }
        }
        // An eager wider dSpark intake unit is admitted without graphs.
        for rows in ["512", "1024", "4096"] {
            let args = args(&["--split-device", "1", "--core-view", "k8-compact", "--decode-graphs", "false",
                "--prefill-rows", rows])?;
            let (request, prefill) = args.request(&cfg, CoreView::K8Compact, vec![96 << 30; 2],
                vec![], Default::default())?;
            assert_eq!(prefill.unit_rows, rows.parse::<u64>()?);
            assert!(request.drafter && request.graph_reserve.is_empty());
        }
        Ok(())
    }

    #[test]
    fn ernie_exact_packing_keeps_pair_and_spark_prefill_shapes() -> Result<()> {
        let cfg = cfg()?;
        for mut shape in [vec!["--split-device", "1"], vec!["--peers", "10.55.0.1:19000,10.55.0.2:19000"]] {
            let plan = |a: &ServeArgs| a.request(&cfg, a.attention.core_view, vec![96 << 30; a.devices().len()],
                vec![115 << 30; a.peers.len()], Default::default()).map(|(_, prefill)| prefill);
            let default = args(&shape)?;
            shape.extend(["--prefill-packing", "exact"]);
            let exact = args(&shape)?;
            assert_eq!(default.prefill_packing.unattested_route_cap(), None);
            assert_eq!(exact.prefill_packing.unattested_route_cap(), Some(0));
            assert_eq!(plan(&exact)?, plan(&default)?);
        }
        Ok(())
    }

    #[test]
    fn ernie_launch_refuses_unqualified_settings() -> Result<()> {
        let cfg = cfg()?;
        for bad in [
            vec!["--split-device", "0"], vec!["--peers", "10.55.0.1:19000,10.55.0.1:19000"],
            vec!["--split-device", "1", "--listen", "0.0.0.0:8000"],
            vec!["--split-device", "1", "--decode-graphs", "false", "--host-cache-bytes", "1", "--pool-tokens", "2097152", "--rtx-expert-layers", "42"],
            vec!["--split-device", "1", "--decode-graphs", "false", "--host-cache-bytes", "1GiB", "--pool-tokens", "2097152", "--rtx-expert-layers", "19"],
            vec!["--split-device", "1", "--embedding-placement", "host"],
            vec!["--split-device", "1", "--token-select", "host"],
            vec!["--split-device", "1", "--attention-placement", "heads"],
            vec!["--split-device", "1", "--draft-context-window", "64"],
            vec!["--split-device", "1", "--draft-kv-cache", "bf16"],
            vec!["--split-device", "1", "--prefill-waves", "2"],
            vec!["--split-device", "1", "--prefill-rows", "96"],
            vec!["--split-device", "1", "--prefill-rows", "4160"],
            vec!["--split-device", "1", "--prefill-rows", "2048", "--prefill-span-rows", "4096"],
            // Min: waves beyond the exchange and three units beyond the reserve.
            vec!["--peers", "10.55.0.1:19000,10.55.0.2:19000", "--decode-graphs", "false", "--prefill-waves", "5"],
            vec!["--peers", "10.55.0.1:19000,10.55.0.2:19000", "--decode-graphs", "false", "--prefill-rows", "4096", "--prefill-waves", "3"],
        ] {
            let args = args(&bad)?;
            assert!(args.request(&cfg, args.attention.core_view, vec![96 << 30; args.devices().len()],
                vec![115 << 30; args.peers.len()], Default::default()).is_err(), "{bad:?}");
        }
        assert_eq!(cuteafd_loader_ernie55_flash::plan::families::ernie55_flash::ERNIE55_FLASH.runtime(), RuntimeStatus::Serving);
        assert!(crate::commands::family::FAMILIES.iter().any(|(id, _, _)| *id == "ernie55_flash"));
        Ok(())
    }
}
