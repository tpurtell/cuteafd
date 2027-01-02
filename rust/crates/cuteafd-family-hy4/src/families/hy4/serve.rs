//! Hy4 (`hy_v4_vl`) HTTP/request lifecycle (`serve-hy4`) over the shared scheduler
//! and shared contract admission (`Hy4Inputs::admit`).
use super::backend::Hy4Backend;
use super::execution::Hy4Engine;
use super::programs::Hy4Programs;
use crate::shared::{
    experts::rtx::{exl3::Exl3Tp2, RtxSelectionPolicy},
    inventory::{InventoryPhase, RuntimeInventory},
    memory::{device::Device, receipts::Inventory},
    prefix::{budget::HostBudget, PrefixArgs},
    qwen::scheduler::{self, Backend},
    token_io::{EmbedPlacement, SelectPlacement, TokenIoArgs},
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::{chat::hy4_flash::Hy4Encoding, ModelEncoding, ModelProfile, NativeRequest};
use cuteafd_core::memory_layout::Category;
use cuteafd_engine::prefix::PrefixFamily;
use cuteafd_loader_hy4::{families::hy4::admission, families::hy4::admission::Coordinator, families::hy4::admission::FactsRequest, families::hy4::graph_reserve, families::hy4::Hy4Config, placement::families::hy4 as hy4_place, placement::families::hy4::AdmittedHy4, placement::families::hy4::Hy4Inputs};
use cuteafd_loader_placement::{placement::planner::ComponentKind, placement::planner::CoordinatorDevices, placement::planner::Lifetime, placement::planner::Location, placement::planner::Operation, placement::planner::Phase, placement::planner::PrefillShape, placement::planner::Receipt, placement::planner::Recipe, placement::planner::ResolvedPlan, placement::ArchContext, placement::AttentionPlacement, placement::Onboard, plan::Checkpoint};
use cuteafd_core::MlaKvLayout;
use std::{
    collections::BTreeMap,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

#[derive(Debug, Clone, clap::Args)]
pub struct ServeArgs {
    /// Bounded rank-local decode/verify CUDA graph replay; false runs decode eagerly and charges no reserve.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// `DECODE_GRAPH_BUCKETS`: zero-waste `*d_live_rows` bucketed decode/verify graphs (#648).
    /// `on` captures the rank-local target sections at the shared rungs or fails closed; `auto`
    /// keeps exact-row graphs until Hy4 qualifies; `off` keeps exact-row graphs.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    #[command(flatten)]
    pub attention: crate::cli::CoreViewArgs,
    #[arg(long)]
    pub snapshot: PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: PathBuf,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    #[arg(long)]
    pub split_device: Option<i32>,
    #[arg(
        long,
        env = "CUTEAFD_ATTENTION_PLACEMENT",
        default_value = "auto",
        value_parser = ["auto", "heads", "layers", "context"]
    )]
    pub attention_placement: String,
    #[arg(long, value_delimiter = ',')]
    pub peers: Vec<SocketAddr>,
    #[arg(long)]
    pub pool_tokens: Option<u64>,
    /// `MLA_KV_CACHE`: MLA latent records (`content[:rope]`; the RoPE key is BF16 unless `:i8` follows
    /// integer content).
    #[arg(long = "mla-kv-cache", default_value = "fp8", value_parser = cuteafd_core::MlaKvLayout::parse_hy4)]
    pub kv_format: MlaKvLayout,
    #[arg(long = "max-context-tokens", value_parser = crate::shared::context::parse_tokens::<usize>)]
    pub max_context: Option<usize>,
    #[arg(long, default_value = "auto")]
    pub rtx_expert_layers: cuteafd_loader_placement::placement::OnboardSetting,
    #[arg(long, default_value_t = 16)]
    pub max_sequences: usize,
    #[arg(long, default_value = "0.0.0.0:8000")]
    pub listen: String,
    #[arg(long)]
    pub model_id: Option<String>,
    #[arg(long)]
    pub prefill_rows: Option<usize>,
    #[arg(long, default_value = "auto")]
    pub decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=3))]
    pub prefill_waves: Option<u8>,
    #[arg(long, value_enum, default_value = "unrestricted")]
    pub prefill_packing: crate::shared::prefill_packing::PackingMode,
    /// Optional explicit path to `exl3-hy4-k45-mul1/rtx-tp{1,2}` package directory.
    #[arg(long)]
    pub expert_package: Option<PathBuf>,
    /// Run bundled 5-layer DFly2; auto enables it when bundled in the checkpoint.
    #[arg(long, num_args = 0..=1, default_missing_value = "true", require_equals = true)]
    pub dfly2: Option<bool>,
    /// Split DFly2 attention heads and MLP neurons across both RTX GPUs (default on 2x RTX with DFly2).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub tp2_dflash: bool,
    #[arg(skip)]
    pub tp2_dflash_explicit: bool,
    #[command(flatten)]
    pub media: crate::shared::vision::still::Options,
    #[command(flatten)]
    pub prefix: PrefixArgs,
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)]
    pub decode_share: crate::shared::prefill_share::DecodeShareArgs,
    #[command(flatten)]
    pub l2: crate::shared::l2_prefetch::L2PrefetchArgs,
    #[command(flatten)]
    pub loop_abort: crate::shared::loop_abort::LoopAbortArgs,
    #[command(flatten)]
    pub token_io: TokenIoArgs,
    #[command(flatten)]
    pub api: crate::shared::api::ApiArgs,
    #[command(flatten)]
    pub console: crate::shared::console::ConsoleArgs,
    #[arg(
        long,
        default_value_t = true,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true
    )]
    pub expert_usage: bool,
    #[arg(skip)]
    pub expert_usage_reader: cuteafd_core::expert_usage::Reader,
}

impl ServeArgs {
    fn resolved_decode_rows(&self, gpus: usize) -> Result<usize> {
        Ok(cuteafd_loader_plan::plan::resolve_decode_rows(
            "hy4",
            cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                requested: self.decode_rows.as_option(),
                concurrency: self.max_sequences as u64,
                decode_lanes: 1,
                rtx_gpus: gpus,
                draft_length: if self.dfly2.unwrap_or(false) {
                    self.draft_length.draft_length.map(u32::try_from).transpose()?
                } else {
                    Some(0)
                },
            },
        )? as usize)
    }

    fn prefill(&self) -> Result<cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan> {
        use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
        Ok(prefill_shape(
            self.peers.len(),
            cuteafd_loader_plan::plan::Family::prefill_limits(&cuteafd_loader_hy4::plan::families::hy4::HY4),
            PrefillOverrides {
                unit_rows: self.prefill_rows.map(|rows| rows as u64),
                waves: self.prefill_waves.map(u64::from),
                span_rows: None,
                reserve_rows: None,
            },
        )?)
    }
}

pub(super) fn resolve_expert_package(
    native_lib: &Path,
    explicit: Option<&Path>,
    gpus: usize,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
) -> Result<PathBuf> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }
    let exl3 = catalog
        .exl3()
        .context("Hy4 checkpoint has no EXL3 routed expert catalog")?;
    let base = native_lib
        .parent()
        .context("Hy4 native library directory absent")?;
    Ok(base
        .join("exl3")
        .join(exl3.package_name("hy4"))
        .join(format!("rtx-tp{gpus}")))
}

pub(super) fn resolve_attention_placement(
    gpus: usize,
    setting: &str,
) -> Result<(&'static str, AttentionPlacement)> {
    match (gpus, setting) {
        (1, "auto" | "heads") => Ok(("whole", AttentionPlacement::Heads)),
        (1, other) => anyhow::bail!(
            "Hy4 single-GPU serving does not support ATTENTION_PLACEMENT={other}; use auto or heads"
        ),
        (2, "auto" | "context") => Ok(("context", AttentionPlacement::Context)),
        (2, "heads") => Ok(("heads", AttentionPlacement::Heads)),
        (2, other) => anyhow::bail!(
            "Hy4 2-GPU serving does not support ATTENTION_PLACEMENT={other}; use auto/context (ContextSplit default) or explicit heads"
        ),
        _ => anyhow::bail!("Hy4 supports 1 or 2 coordinator GPUs, got {gpus}"),
    }
}

/// Validates Hy4 attention placement, integer MLA KV launch-regime refusals (sharing
/// [`admission::validate_kv_launch`] with the planner), early `PROGRAMS.json` record
/// installation (`hy4_records::require_installed`), and wide (`decode_rows > 64`) installed
/// manifest symbols BEFORE startup or GPU allocations.
pub(super) fn validate_serve_kv_launch(
    kv_format: MlaKvLayout,
    gpus: usize,
    attention_setting: &str,
    dfly2: bool,
    tp2_dflash: bool,
    decode_rows: usize,
    manifest: &Path,
) -> Result<(&'static str, AttentionPlacement)> {
    if gpus == 2 && attention_setting == "layers" && kv_format.int().is_some() {
        admission::validate_kv_launch(kv_format, gpus, AttentionPlacement::Layers, dfly2, tp2_dflash)
            .map_err(|refused| anyhow::anyhow!("{}: {}", refused.what, refused.how))?;
    }
    let (resolved_attention, attention_placement) =
        resolve_attention_placement(gpus, attention_setting)?;
    admission::validate_kv_launch(kv_format, gpus, attention_placement, dfly2, tp2_dflash)
        .map_err(|refused| anyhow::anyhow!("{}: {}", refused.what, refused.how))?;
    let context_split = gpus == 2 && attention_placement == AttentionPlacement::Context;
    let draft_tp = dfly2.then_some(if tp2_dflash { 2 } else { 1 });
    cuteafd_loader_hy4::families::hy4_records::require_hy4_installed(
        Some(manifest),
        kv_format,
        cuteafd_loader_hy4::families::hy4_records::RecordScope {
            gpus,
            context_split,
            draft_tp,
        },
        decode_rows,
    )
    .with_context(|| format!("Hy4 {kv_format} records need their programs"))?;
    if decode_rows > 64 {
        ensure!(
            !kv_format.is_bms(),
            "{}",
            cuteafd_core::BmsError::DecodeRows(decode_rows)
        );
        cuteafd_loader_hy4::families::hy4_records::require_hy4_wide_decode_installed(
            manifest,
            gpus,
            kv_format,
            context_split,
            draft_tp,
            decode_rows,
            &[],
        )
        .with_context(|| format!("Hy4 DECODE_ROWS={decode_rows} requires installed m128 programs"))?;
    }
    Ok((resolved_attention, attention_placement))
}

fn pending_code_allowance(
    sample: &cuteafd_loader_placement::placement::RuntimeSample,
    rank: usize,
    split: bool,
) -> u64 {
    let arch = ArchContext::for_device(&sample.arch, sample.total_bytes);
    let code = cuteafd_loader_placement::placement::inventory::loaded_code_allowance(
        "hy4",
        "exl3",
        split,
        rank as u8,
        arch,
        None,
    );
    let pending = code.pending(sample.context_bytes, arch.context_bytes);
    tracing::info!(
        device = sample.device,
        family = "hy4",
        loaded_code_bytes = code.bytes,
        untracked_bytes = sample.context_bytes,
        basis = ?code.basis,
        pending_bytes = pending,
        "Hy4 loaded code reserved beside admission"
    );
    pending
}

fn publish_provenance(
    args: &ServeArgs,
    runtime: &RuntimeInventory,
    admitted: &AdmittedHy4,
    attention: &str,
    graph_policies: &[cuteafd_loader_placement::placement::graph_reserve::Resolved],
) -> Result<()> {
    use sha2::{Digest, Sha256};
    let hash = |path: &Path| -> Result<String> {
        let mut file = std::fs::File::open(path)?;
        let mut digest = Sha256::new();
        std::io::copy(&mut file, &mut digest)?;
        Ok(format!("{:x}", digest.finalize()))
    };
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_reconciliation_provenance": {
            "schema_version": 1,
            "family": "hy4",
            "source_commit": cuteafd_core::build_identity().commit(),
            "source_dirty": cuteafd_core::build_identity().dirty(),
            "toolchain": crate::shared::BUILD_TOOLCHAIN,
            "native_sha256": hash(&args.native_lib)?,
            "programs_sha256": hash(&args.manifest)?,
            "layout": format!(
                "{} RTX/{} Sparks; {attention}; context/{}; slots/{}",
                runtime.gpus.len(),
                args.peers.len(),
                admitted.solved.served_context(),
                args.max_sequences
            ),
            "devices": runtime.gpus,
            "spark_world": args.peers.len(),
            "onboard_layers": admitted.onboard,
            "prefill": admitted.solved.decisions.prefill,
            "kv_cache": format!("{:?}", args.kv_format),
            "decode_graphs": args.decode_graphs,
            "graph_basis": {
                "basis": "bytes",
                "reserve_policy": graph_policies
            }
        }
    }));
    Ok(())
}

/// Whether admission's allocation `id` is a retained runtime owner that
/// [`reconcile_runtime_inventory`] matches one-to-one against the runtime inventory: the
/// cache, scratch, wave, head and target backings, the BMS writer operands, seal list and
/// their pinned uploads, and the drafter's non-arena owners.
fn retained_owner(id: &str) -> bool {
    id.starts_with("hy4.cache.")
        || id.starts_with("hy4.scratch.")
        || id.starts_with("hy4.wave.")
        || id.starts_with("hy4.head.")
        || id.starts_with("hy4.target.")
        || id.starts_with("hy4.peer.")
        || id.starts_with("hy4.context_exchange.")
        || id.starts_with("hy4.context_staging.")
        || id.starts_with("hy4.bms.")
        || id.starts_with("expert-usage.gpu")
        || (id.starts_with("hy4/dfly2/") && !id.starts_with("hy4/dfly2/gpu"))
}

/// Reconcile every retained target weight arena and request/scratch/cache backing
/// recorded by `Hy4Engine::inventory` against the solved `Hy4Inputs` admission plan.
fn reconcile_runtime_inventory(
    plan: &ResolvedPlan,
    inputs: &Hy4Inputs,
    weight_receipts: &[Receipt],
    retained_receipts: &[Receipt],
) -> Result<()> {
    let mut target_backings = 0usize;
    let mut draft_backings = 0usize;
    for receipt in weight_receipts.iter().filter(|r| r.allocation.view.is_none()) {
        let actual = &receipt.allocation;
        let drafter = actual.id.starts_with("hy4/dfly2/gpu");
        if drafter || actual.id.starts_with("hy4/target/gpu") {
            let planned = plan
                .facts
                .allocations
                .iter()
                .find(|owner| owner.view.is_none() && owner.id == actual.id)
                .with_context(|| format!("Hy4 arena backing not admitted: {}", actual.id))?;
            ensure!(
                actual.bytes == planned.bytes && actual.location == planned.location,
                "Hy4 arena backing {} differs: actual {} != admitted {}",
                actual.id,
                actual.bytes,
                planned.bytes
            );
            if drafter {
                draft_backings += 1;
            } else {
                target_backings += 1;
            }
        }
    }
    ensure!(
        target_backings == inputs.gpus,
        "Hy4 target arena backing count {target_backings} != {} GPUs",
        inputs.gpus
    );
    let expected_draft_backings = inputs.draft.as_ref().map_or(0, |d| d.tp);
    ensure!(
        draft_backings == expected_draft_backings,
        "Hy4 drafter arena backing count {draft_backings} != {expected_draft_backings}"
    );

    let contract = inputs.prepare(&plan.request)?;
    let planned: BTreeMap<&str, &cuteafd_loader_placement::placement::planner::Allocation> = plan
        .facts
        .allocations
        .iter()
        .filter(|a| {
            a.view.is_none()
                && retained_owner(&a.id)
                && a.lifetime.contains(Phase::Ready, contract.phase_order)
        })
        .map(|a| (a.id.as_str(), a))
        .collect();

    let mut actual: BTreeMap<String, &Receipt> = BTreeMap::new();
    for receipt in retained_receipts
        .iter()
        .filter(|r| r.allocation.view.is_none() && r.allocation.location != Location::HOST)
    {
        let stripped = receipt
            .allocation
            .id
            .strip_prefix("retained.")
            .unwrap_or(&receipt.allocation.id);
        let canonical = stripped
            .strip_suffix(".storage.projection_arena")
            .unwrap_or(stripped)
            .to_owned();
        ensure!(
            actual.insert(canonical.clone(), receipt).is_none(),
            "Hy4 duplicate retained backing receipt {canonical}"
        );
    }

    ensure!(
        actual.len() == planned.len(),
        "Hy4 retained owner count differs: missing {:?}, extra {:?}",
        planned.keys().filter(|id| !actual.contains_key(**id)).collect::<Vec<_>>(),
        actual.keys().filter(|id| !planned.contains_key(id.as_str())).collect::<Vec<_>>()
    );

    let pages = plan.pool_tokens.div_ceil(plan.pool_page_rows);
    for (id, receipt) in actual {
        let owner = planned
            .get(id.as_str())
            .with_context(|| format!("Hy4 unadmitted retained owner {id}"))?;
        let curves: Vec<_> = contract
            .components
            .iter()
            .filter_map(|c| match &c.kind {
                ComponentKind::Allocation { template, .. } if template.id == id => Some(&c.bytes),
                _ => None,
            })
            .collect();
        let curve = curves
            .first()
            .with_context(|| format!("Hy4 retained owner {id} missing contract curve"))?;
        ensure!(
            curves.iter().all(|other| *other == *curve),
            "Hy4 retained owner {id} has ambiguous curves"
        );
        let piece = curve
            .0
            .iter()
            .find(|piece| (piece.first..=piece.last).contains(&pages))
            .with_context(|| format!("Hy4 retained owner {id} curve does not cover {pages} pages"))?;
        let payload = pages
            .checked_sub(piece.first)
            .and_then(|p| piece.bytes_per_page.checked_mul(p))
            .and_then(|b| piece.bytes_at_first.checked_add(b))
            .context("Hy4 retained owner payload overflow")?;
        ensure!(
            piece.backings == 1
                && receipt.address != 0
                && receipt.allocation.bytes == payload
                && receipt.allocation.location == owner.location
                && curve.at(pages)? == owner.bytes,
            "Hy4 retained owner {id} differs from admission: actual {}, requested {payload}, charged {}",
            receipt.allocation.bytes,
            owner.bytes
        );
    }
    Ok(())
}

pub async fn run(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    ensure!(cuteafd_loader_placement::formats::mul1_prefill::qualification_precision()?.is_none(),
        "Hy4 MUL1 prefill qualification is restricted to the golden runners");
    cuteafd_core::concurrency::validate("hy4", args.max_sequences as u64)?;
    ensure!(
        args.token_io.embed_placement == EmbedPlacement::Gpu
            && args.token_io.token_select == SelectPlacement::Device,
        "Hy4 serving requires GPU embedding and device token selection"
    );
    ensure!(
        args.peers.len() <= 8
            && args.peers.iter().collect::<std::collections::BTreeSet<_>>().len() == args.peers.len(),
        "Hy4 supports 0..=8 distinct Spark peer endpoints"
    );
    let kv_tier = args.prefix.kv_tier.into_mode();
    if kv_tier.is_enabled() {
        ensure!(
            !args.kv_format.is_bms(),
            "KV_TIER={} is not supported for Hy4 BMS open-page launches (MLA_KV_CACHE={}); family mark-vault KV-tier wiring is not yet implemented for hy4 BMS (#1521)",
            kv_tier.label(),
            args.kv_format
        );
        if kv_tier.uses_spark() {
            ensure!(
                !args.peers.is_empty(),
                "KV_TIER={} on Hy4 requires at least one Spark peer for #1519 Spark KV vaults (got 0 peers; #1521)",
                kv_tier.label()
            );
        }
        if kv_tier.uses_host_ddr5() {
            ensure!(
                args.prefix.host_cache_bytes.enabled(),
                "KV_TIER={} on Hy4 requires a positive HOST_CACHE_BYTES allowance (got 0; #1521)",
                kv_tier.label()
            );
        }
    }
    let gpus = if args.split_device.is_some() { 2 } else { 1 };
    args.resolved_decode_rows(gpus)?;
    if gpus == 2 && args.attention_placement == "layers" && args.kv_format.int().is_some() {
        admission::validate_kv_launch(
            args.kv_format,
            gpus,
            AttentionPlacement::Layers,
            args.dfly2 == Some(true),
            args.tp2_dflash,
        )
        .map_err(|refused| anyhow::anyhow!("{}: {}", refused.what, refused.how))?;
    }
    let _ = resolve_attention_placement(gpus, args.attention_placement.as_str())?;
    if args.dfly2.is_none() {
        let view = args
            .attention
            .selected_view
            .clone()
            .map(Ok)
            .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
        args.dfly2 = Some(cuteafd_loader_hy4::families::hy4::Hy4DflyConfig::bundled(
            &view.config()?,
        ));
        args.attention.selected_view = Some(view);
    }
    if !args.tp2_dflash_explicit {
        args.tp2_dflash = args.dfly2 == Some(true) && gpus == 2;
    }
    ensure!(
        !args.tp2_dflash || (args.dfly2 == Some(true) && gpus == 2),
        "Hy4 --tp2-dflash requires --dfly2 and --split-device"
    );
    let decode_rows = args.resolved_decode_rows(gpus)?;
    let (resolved_attention, attention_placement) = validate_serve_kv_launch(
        args.kv_format,
        gpus,
        args.attention_placement.as_str(),
        args.dfly2 == Some(true),
        args.tp2_dflash,
        decode_rows,
        &args.manifest,
    )?;
    args.prefix.resolve_entries(args.max_sequences);
    let prefill = args.prefill()?;
    cuteafd_bench::context::ResolvedSettings::prefill(prefill)
        .value("decode-rows", decode_rows)
        .value("dfly2", args.dfly2 == Some(true))
        .value("attention-placement", resolved_attention)
        .value("tp2-dflash", if args.tp2_dflash { "on" } else { "off" })
        .value("mla-kv-cache", args.kv_format.label())
        .publish();

    let encoding = ModelEncoding::Hy4Flash(Arc::new(Hy4Encoding::from_snapshot(&args.snapshot)?));
    let eos = encoding.eos_token_ids();
    ensure!(!eos.is_empty(), "Hy4 checkpoint resolved empty EOS set");
    let model = args
        .model_id
        .clone()
        .or_else(|| cuteafd_api::openai::snapshot_model_id(&args.snapshot))
        .context("Hy4 snapshot without HF identity requires --model-id")?;
    let expert_usage = args
        .expert_usage_reader
        .configure(args.expert_usage, false)
        .map_err(anyhow::Error::msg)?;
    let mut profile = ModelProfile::new(model, encoding);
    profile.expert_usage = args.expert_usage_reader.clone();
    let api = args.api.load()?;
    let (queue, mut receive) = tokio::sync::mpsc::channel::<NativeRequest>(
        cuteafd_core::concurrency::queue_depth(args.max_sequences as u64) as usize,
    );
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let worker_stats = stats.clone();
    type Vision = (
        Option<Arc<cuteafd_api::openai::media::MediaPreparer>>,
        Option<Arc<std::sync::atomic::AtomicBool>>,
    );
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<(usize, Vision)>>();
    let worker_args = args.clone();

    let worker = tokio::task::spawn_blocking(move || -> Result<()> {
        let mut ready = Some(ready_tx);
        let result = (|| {
            let view = worker_args
                .attention
                .selected_view
                .clone()
                .map(Ok)
                .unwrap_or_else(|| worker_args.attention.select(&worker_args.snapshot))?;
            worker_args.attention.validate_view(&view)?;
            crate::cli::publish_core_view(&view);
            let checkpoint = Checkpoint::open_view(&view)?;
            let cfg = Hy4Config::from_hf(&checkpoint.config)?;
            cfg.release_geometry()?;
            cuteafd_bench::context::set_family("hy4");
            if let Err(prev) = cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::HY4) {
                ensure!(
                    prev == cuteafd_core::ExpertGeometry::HY4,
                    "Hy4 process geometry already fixed to {prev:?}"
                );
            }

            let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&view, cuteafd_loader_hy4::FAMILIES)?;
            let model = cuteafd_loader_hy4::plan::families::hy4::Model::open(&checkpoint)?;
            let routed_layers = cfg.routed_layers();
            let onboard_req = worker_args.rtx_expert_layers.resolve(routed_layers.len());
            if let Onboard::Layers(n) = onboard_req {
                ensure!(
                    n <= routed_layers.len(),
                    "Hy4 RTX_EXPERT_LAYERS={n} exceeds {} routed layers",
                    routed_layers.len()
                );
            }

            // SAFETY: every device owner retires inside this worker before NativeLibrary drops.
            let library = Arc::new(unsafe { cuteafd_ffi::NativeLibrary::load(&worker_args.native_lib)? });
            let programs = library.programs()?.with_manifest(&worker_args.manifest)?;

            let mut device_ids = vec![worker_args.device];
            if let Some(second) = worker_args.split_device {
                ensure!(second != worker_args.device, "--split-device must differ from --device");
                device_ids.push(second);
            }
            let gpus = device_ids.len();
            if gpus == 2 {
                let probed = crate::shared::peer_split::probed_device(
                    &library,
                    device_ids[0],
                    Some(device_ids[1]),
                )?;
                ensure!(
                    probed == Some(device_ids[1]),
                    "Hy4 TP2 requires bidirectional GPU-to-GPU peer access between devices {} and {}",
                    device_ids[0],
                    device_ids[1]
                );
            }
            let devices: Vec<Device<'_>> = device_ids
                .iter()
                .map(|&id| Device { library: &library, id })
                .collect();
            let unit_rows = usize::try_from(prefill.unit_rows)?;
            let capacity_rows = unit_rows.max(decode_rows);
            let prefill_waves = usize::try_from(prefill.waves)?;

            let context_split = attention_placement == AttentionPlacement::Context;
            let mut preloaded_programs: Vec<Hy4Programs<'_>> = Vec::with_capacity(gpus);
            let pre = RuntimeInventory::measure(&library, &device_ids, InventoryPhase::PreWeight, |_| {
                preloaded_programs.push(Hy4Programs::load(
                    &programs,
                    gpus,
                    worker_args.kv_format,
                    context_split,
                    decode_rows,
                )?);
                Ok(())
            })?;

            let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
            let samples: Vec<(u64, u64, u64)> = pre
                .gpus
                .iter()
                .map(|g| (g.total_bytes, policy.gpu_cap_bytes(g.total_bytes), g.free_bytes))
                .collect();
            let loaded_code: Vec<u64> = pre
                .gpus
                .iter()
                .enumerate()
                .map(|(rank, sample)| pending_code_allowance(sample, rank, gpus == 2))
                .collect();
            let peer_strings: Vec<String> = worker_args.peers.iter().map(ToString::to_string).collect();
            let spark_bytes = if peer_strings.is_empty() {
                Vec::new()
            } else {
                cuteafd_loader_placement::serving_capacity::spark_memory::runtime_bytes(&peer_strings)?
            };
            let kv_tier_mode = worker_args.prefix.kv_tier.into_mode();
            let host = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
            let host_cache_bytes = if kv_tier_mode == crate::shared::kv_paging::KvTierMode::Spark {
                Some(0)
            } else {
                match worker_args.prefix.host_cache_bytes {
                    HostBudget::Auto => None,
                    HostBudget::Bytes(bytes) => Some(bytes),
                }
            };
            let shape = PrefillShape {
                rows: prefill.unit_rows,
                waves: prefill.waves,
            };
            let replies = cuteafd_core::spark_reply::requested();
            let resident_weight_limit = Some(crate::shared::memory::budget::resident_weight_limit());

            let facts_req = FactsRequest {
                checkpoint: &checkpoint,
                catalog: &catalog,
                cfg: &cfg,
                model_core: &model.core,
                dfly2: worker_args.dfly2 == Some(true),
                tp2_dflash: worker_args.tp2_dflash,
                kv_format: worker_args.kv_format,
                manifest_path: Some(&worker_args.manifest),
                coordinator: Coordinator::Measured { samples, loaded_code },
                attention: attention_placement,
                spark_ranks: worker_args.peers.len(),
                spark_bytes,
                prefill: shape,
                decode_rows: u32::try_from(decode_rows)?,
                context_tokens: worker_args.max_context.unwrap_or(0) as u64,
                pool_tokens: worker_args.pool_tokens,
                target_pool_tokens: None,
                sequences: worker_args.max_sequences as u64,
                host,
                host_cache_bytes,
                prefix_entries: worker_args.prefix.prefix_cache_entries as u64,
                prefix_mark_budget: worker_args.prefix.prefix_cache_mark_mib as u64 * (1 << 20),
                prefix_slots: None,
                replies,
                decode_graphs: worker_args.decode_graphs, decode_graph_buckets: worker_args.decode_graph_buckets.into(),
                expert_usage,
                resident_weight_limit,
                vision: worker_args.media.vision,
                vision_replicas: worker_args.media.vision_replicas,
                media_cache_bytes: worker_args.media.media_cache_bytes,
            };
            let mut inputs = admission::gather(&facts_req)
                .map_err(|refused| anyhow::anyhow!("{}: {}", refused.what, refused.how))?;
            if kv_tier_mode.uses_host_ddr5() {
                ensure!(
                    inputs.host_prefix.quota_bytes > 0,
                    "Hy4 KV_TIER={} requires a positive admitted HOST_CACHE_BYTES quota (resolved to 0 B)",
                    kv_tier_mode.label()
                );
            }
            if kv_tier_mode.uses_spark() {
                inputs.dmabuf_kv = true;
            }
            let solve_req = hy4_place::request(
                inputs.context,
                worker_args.pool_tokens,
                onboard_req,
                shape,
                Operation::Serving,
                inputs.resident_weight_limit,
                replies,
            );
            let admitted = inputs.admit(solve_req).map_err(|error| match onboard_req {
                Onboard::Layers(n) => anyhow::anyhow!(
                    "Hy4 RTX_EXPERT_LAYERS={n} refused by shared admission: {error}"
                ),
                Onboard::Auto => anyhow::anyhow!("Hy4 shared admission refused: {error}"),
            })?;
            let spark_kv_plan = if kv_tier_mode.uses_spark() {
                let components = inputs
                    .spark_kv_components()
                    .map_err(|e| anyhow::anyhow!("Hy4 Spark KV-tier component layout failed: {e}"))?;
                Some(cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
                    &admitted.solved,
                    worker_args.peers.len(),
                    cuteafd_loader_hy4::families::hy4_common::PAGE_ROWS as u16,
                    &components,
                    None,
                )?)
            } else {
                None
            };

            cuteafd_loader_placement::placement::reserve::log_plan(&admitted.solved, "hy4");
            let graph_layout = graph_reserve::Layout::resolve(
                gpus, worker_args.peers.len(), attention_placement,
            );
            // The census admission charged (#648): bucketed where the launch resolves buckets.
            let buckets_charged = cuteafd_loader_hy4::families::hy4_common::buckets_charged(
                worker_args.decode_graph_buckets.into(),
                graph_reserve::BUCKETS_QUALIFIED,
                worker_args.decode_graphs,
                decode_rows as u32,
                worker_args.kv_format.is_bms(),
                cuteafd_loader_hy4::families::hy4_common::live_twins_proof(
                    Some(&worker_args.manifest), ["hy4", "hy42"][usize::from(gpus == 2)]).is_ok(),
            );
            let graph_policies: Vec<_> = (0..gpus)
                .map(|rank| {
                    graph_reserve::reserve_policy_for_rows(
                        graph_layout,
                        gpus,
                        rank,
                        decode_rows as u32,
                        worker_args.decode_graphs,
                        buckets_charged,
                    )
                })
                .collect::<std::result::Result<_, _>>()?;
            ensure!(
                graph_policies.iter().map(|policy| policy.bytes).eq(inputs.graph_reserve.iter().copied()),
                "Hy4 graph reserve policies disagreed with admission"
            );
            publish_provenance(&worker_args, &pre, &admitted, resolved_attention, &graph_policies)?;
            let sampled_free: Vec<u64> = pre.gpus.iter().map(|g| g.free_bytes).collect();
            pre.record("hy4", &sampled_free);
            cuteafd_bench::context::ResolvedSettings::placement(&admitted.placement).publish();

            let onboard_count = admitted.onboard;
            let onboarded_layers = routed_layers[..onboard_count].to_vec();
            let spark_layers = routed_layers[onboard_count..].to_vec();
            let pool_tokens = admitted.solved.pool_tokens;
            let chosen_pages = usize::try_from(pool_tokens / admitted.solved.pool_page_rows)?;
            let served_context = usize::try_from(admitted.solved.served_context())?;
            let admitted_context = usize::try_from(inputs.context.maximum)?;
            let host_quota = inputs.host_prefix.quota_bytes;

            // Start the bundled 40-layer ViT owner on its admitted device before the
            // target/Spark push group so its deferred arena lands in the same group.
            let vision_placement = inputs
                .vision
                .as_ref()
                .and_then(|vision| vision.admitted(&admitted.solved));
            let mut media = crate::shared::vision::still::Ready::load(
                &worker_args.media,
                &worker_args.snapshot,
                &worker_args.native_lib,
                &library,
                &device_ids,
                vision_placement,
                cuteafd_loader_io::media::ImageFamily::Hy4,
                inputs.vision.as_ref().map_or(0, |vision| vision.media_cache),
            )?;
            let media_push = std::mem::take(&mut media.push);
            library.cuda_set_device(worker_args.device)?;

            let rtx_plan = if onboarded_layers.is_empty() {
                None
            } else {
                let expert_pkg = resolve_expert_package(
                    &worker_args.native_lib,
                    worker_args.expert_package.as_deref(),
                    gpus,
                    &catalog,
                )?;
                let peak_budgets: Vec<usize> = if gpus == 1 {
                    vec![usize::try_from(admitted.placement.expert_ranges[0].peak_bytes)?]
                } else {
                    let tp2 = admitted
                        .placement
                        .tp2
                        .as_ref()
                        .context("Hy4 missing admitted TP2 expert range")?;
                    vec![usize::try_from(tp2.peak_bytes[0])?, usize::try_from(tp2.peak_bytes[1])?]
                };
                let workspace = if gpus == 1 {
                    Exl3Tp2::whole_workspace_bytes(
                        &expert_pkg,
                        capacity_rows,
                        cuteafd_core::ExpertGeometry::HY4,
                        RtxSelectionPolicy::CanonicalDecode,
                    )?
                } else {
                    let row_policy =
                        crate::shared::experts::exl3::execution::Exl3RowPolicy::for_geometry(
                            cuteafd_core::ExpertGeometry::HY4,
                        );
                    Exl3Tp2::workspace_bytes_for_selection(
                        &expert_pkg,
                        cfg.hidden,
                        capacity_rows,
                        row_policy,
                        RtxSelectionPolicy::CanonicalDecode,
                        Exl3Tp2::input_format_for(cuteafd_core::ExpertGeometry::HY4),
                        crate::shared::experts::exl3::execution::Exl3Prefill::A16,
                    )?
                };
                let payload_budgets: Vec<usize> = peak_budgets
                    .iter()
                    .map(|&peak| {
                        peak.checked_sub(workspace)
                            .context("Hy4 onboarded expert workspace exceeds admitted peak")
                    })
                    .collect::<Result<_>>()?;
                Some((expert_pkg, peak_budgets, payload_budgets))
            };

            let head_rows = capacity_rows.min(hy4_place::DECODE_ROWS as usize);
            let (spark_link, preloaded_weights, onboarded): (
                Option<crate::shared::spark_intake::SparkLink<'_>>,
                Option<Vec<super::weights::Hy4RankWeights<'_>>>,
                Vec<Option<Exl3Tp2<'_>>>,
            ) = if !worker_args.peers.is_empty() && !spark_layers.is_empty() {
                use crate::shared::{
                    experts::{
                        layer::ExpertLayer,
                        rtx::{
                            dense,
                            push::{CoordinatorExperts, CoordinatorPush, PushPolicy, WholeOwner},
                        },
                    },
                    placement::{spark_rings, SparkAdmission},
                    spark_intake::SparkLink,
                };
                use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress};
                use cuteafd_loader_placement::placement::SparkWorkingSet;
                use cuteafd_transport::{
                    expert::{SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
                    worker_selection::ModelAdmission,
                    ExpertV2Dtype, SparkSessionShape, TcpTransportConfig,
                };
                let working = SparkWorkingSet {
                    rtx_layers: onboarded_layers.clone(),
                    spark_layers: spark_layers.clone(),
                    spark_ranks: worker_args.peers.len(),
                    prefill_lanes: hy4_place::LANES,
                };
                let endpoint = SparkEndpoint {
                    ring_depth: None,
                    capacity: u32::try_from(capacity_rows)?,
                    ingress: SparkIngress::Fp8K32,
                    partial_reply_bytes: None,
                };
                let tcp = TcpTransportConfig::default();
                let backend_exec =
                    cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(&catalog)?;
                let executions = cuteafd_loader_plan::plan::spark_executions::admit_family(
                    "hy4",
                    &backend_exec.exports(),
                    Some(decode_rows as u32),
                    prefill.unit_rows,
                    prefill.waves,
                )?;
                let model_adm = ModelAdmission::for_clients(
                    ExpertGeometry::HY4,
                    endpoint,
                    spark_rings(tcp.max_frame_bytes)?,
                    1,
                    executions,
                )?;
                let spark_adm = SparkAdmission::plan_view(
                    &view,
                    ExpertGeometry::HY4,
                    Some(&catalog),
                    &working,
                    worker_args.peers.len(),
                    model_adm,
                )?;

                // Unified SparkNest push group: Spark workers + coordinator dense target
                // weights + bundled ViT arena + onboarded RTX EXL3 experts in one group.
                let policy = PushPolicy::for_snapshot(&checkpoint.snapshot)?;
                let media_records = media_push.records();
                let planned = if spark_adm.coordinator_pushes() {
                    policy.plan(|| -> Result<_> {
                        let (weights, mut records) = dense::recording(|| {
                            super::weights::Hy4RankWeights::record_all(
                                &devices,
                                &programs,
                                &checkpoint,
                                &cfg,
                                capacity_rows,
                                decode_rows,
                                head_rows,
                            )
                        })?;
                        records.extend(media_records);
                        let (operands, steps) = (records.operands.len(), records.steps.len());
                        let dense = dense::plan_records(
                            &checkpoint.snapshot,
                            records,
                            &devices,
                            worker_args.peers.len(),
                        )?;
                        let experts = rtx_plan.as_ref().map(|(_, _, payload_budgets)| {
                            if gpus == 1 {
                                CoordinatorExperts::Whole {
                                    owners: vec![WholeOwner {
                                        rank: 0,
                                        selections: onboarded_layers
                                            .iter()
                                            .map(|&layer| ExpertLayer::BackboneFull { layer })
                                            .collect(),
                                        budget: payload_budgets[0],
                                    }],
                                }
                            } else {
                                CoordinatorExperts::Tp2 {
                                    layers: onboarded_layers.clone(),
                                    budgets: payload_budgets.clone(),
                                }
                            }
                        });
                        let prepared = CoordinatorPush::prepare_view(
                            &view,
                            Some(&catalog),
                            gpus,
                            experts,
                        )?;
                        Ok((prepared, weights, dense, operands, steps))
                    })?
                } else {
                    None
                };
                let (planned, ranks) = match planned {
                    Some(((push, streams, ranks), weights, dense, operands, steps)) => {
                        (Some((push, weights, dense, operands, steps)), Some((streams, ranks)))
                    }
                    None => (None, None),
                };
                let pending = spark_adm.start_with(&worker_args.peers, ranks)?;
                let (weights, pushed) = match planned {
                    Some((push, weights, dense, operands, steps)) => {
                        let started = std::time::Instant::now();
                        let (pushed, ()) = push.receive_with(
                            devices.to_vec(),
                            Some(&catalog),
                            worker_args.peers.len(),
                            Some(Ok(dense)),
                            || (),
                        );
                        let pushed = policy.committed(pushed)?;
                        tracing::info!(
                            pushed = pushed.is_some(),
                            operands,
                            steps,
                            onboard_layers = onboarded_layers.len(),
                            elapsed_ms = started.elapsed().as_millis() as u64,
                            "Hy4 unified SparkNest push group committed"
                        );
                        media_push.commit()?;
                        (weights, pushed)
                    }
                    None => {
                        let weights = super::weights::Hy4RankWeights::load_all(
                            &devices,
                            &programs,
                            &checkpoint,
                            &cfg,
                            capacity_rows,
                            decode_rows,
                            head_rows,
                            media_push,
                        )?;
                        (weights, None)
                    }
                };
                pending.wait()?;
                if pushed.is_some() {
                    super::weights::Hy4RankWeights::finish_kv_b(
                        &weights,
                        &programs,
                        &checkpoint,
                        &cfg,
                    )?;
                }

                let pushed_exl3 = pushed
                    .map(|ranks| {
                        ranks
                            .into_iter()
                            .map(|r| r.exl3())
                            .collect::<Result<Vec<_>>>()
                    })
                    .transpose()?;
                let onboarded: Vec<Option<Exl3Tp2<'_>>> = match &rtx_plan {
                    None => (0..gpus).map(|_| None).collect(),
                    Some((expert_pkg, peak_budgets, _)) => {
                        if gpus == 1 {
                            let w = match pushed_exl3 {
                                Some(mut ranks) => {
                                    ensure!(ranks.len() == 1, "Hy4 pushed whole expert rank count");
                                    Exl3Tp2::pushed_whole_weights(
                                        devices[0],
                                        &catalog,
                                        expert_pkg,
                                        onboarded_layers.clone(),
                                        capacity_rows,
                                        peak_budgets[0],
                                        RtxSelectionPolicy::CanonicalDecode,
                                        ranks.pop().unwrap(),
                                    )?
                                }
                                None => Exl3Tp2::load_whole_weights(
                                    devices[0],
                                    &catalog,
                                    expert_pkg,
                                    onboarded_layers.clone(),
                                    capacity_rows,
                                    peak_budgets[0],
                                    RtxSelectionPolicy::CanonicalDecode,
                                )?,
                            };
                            vec![Some(w.execution()?)]
                        } else {
                            let [w0, w1] = match pushed_exl3 {
                                Some(ranks) => {
                                    let pair = ranks.try_into().map_err(|_| {
                                        anyhow::anyhow!("Hy4 pushed TP2 expert rank count")
                                    })?;
                                    Exl3Tp2::pushed_pair_weights(
                                        [devices[0], devices[1]],
                                        &catalog,
                                        ExpertGeometry::HY4,
                                        [expert_pkg.as_path(), expert_pkg.as_path()],
                                        onboarded_layers.clone(),
                                        capacity_rows,
                                        [peak_budgets[0], peak_budgets[1]],
                                        RtxSelectionPolicy::CanonicalDecode, crate::shared::experts::exl3::execution::Exl3Prefill::A16,
                                        pair,
                                    )?
                                }
                                None => Exl3Tp2::load_pair_weights(
                                    [devices[0], devices[1]],
                                    &catalog,
                                    ExpertGeometry::HY4,
                                    [expert_pkg.as_path(), expert_pkg.as_path()],
                                    onboarded_layers.clone(),
                                    capacity_rows,
                                    [peak_budgets[0], peak_budgets[1]],
                                    RtxSelectionPolicy::CanonicalDecode, crate::shared::experts::exl3::execution::Exl3Prefill::A16,
                                )?,
                            };
                            vec![Some(w0.execution()?), Some(w1.execution()?)]
                        }
                    }
                };

                let geometry = inputs
                    .links
                    .first()
                    .context("Hy4 admitted Spark link geometry absent")?
                    .clone();
                let mut link = devices[0].run(|| {
                    SparkLink::prepared(
                        &library,
                        SparkWorld::canonical(worker_args.peers.len())?,
                        &worker_args.peers,
                        tcp,
                        geometry,
                    )
                })?;
                link.enable_terminal_ownership(Arc::clone(&library))?;
                let mut session = SparkSessionShape::new(
                    u32::try_from(capacity_rows)?,
                    u32::try_from(cfg.hidden)?,
                    u32::try_from(cfg.topk)?,
                    ExpertV2Dtype::Fp8E4m3Ue8m0K32,
                )?;
                session.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                devices[0].run(|| link.bootstrap(&session))?;
                (Some(link), Some(weights), onboarded)
            } else {
                let weights = super::weights::Hy4RankWeights::load_all(
                    &devices,
                    &programs,
                    &checkpoint,
                    &cfg,
                    capacity_rows,
                    decode_rows,
                    head_rows,
                    media_push,
                )?;
                let onboarded = match &rtx_plan {
                    None => (0..gpus).map(|_| None).collect(),
                    Some((expert_pkg, peak_budgets, _)) => {
                        if gpus == 1 {
                            let w = Exl3Tp2::load_whole_weights(
                                devices[0],
                                &catalog,
                                expert_pkg,
                                onboarded_layers.clone(),
                                capacity_rows,
                                peak_budgets[0],
                                RtxSelectionPolicy::CanonicalDecode,
                            )?;
                            vec![Some(w.execution()?)]
                        } else {
                            let [w0, w1] = Exl3Tp2::load_pair_weights(
                                [devices[0], devices[1]],
                                &catalog,
                                cuteafd_core::ExpertGeometry::HY4,
                                [expert_pkg.as_path(), expert_pkg.as_path()],
                                onboarded_layers.clone(),
                                capacity_rows,
                                [peak_budgets[0], peak_budgets[1]],
                                RtxSelectionPolicy::CanonicalDecode, crate::shared::experts::exl3::execution::Exl3Prefill::A16,
                            )?;
                            vec![Some(w0.execution()?), Some(w1.execution()?)]
                        }
                    }
                };
                (None, Some(weights), onboarded)
            };

            library.cuda_set_device(worker_args.device)?;

            let draft_peer_rows = inputs
                .draft
                .as_ref()
                .filter(|d| d.tp == 2)
                .map_or(0, |d| d.draft_rows());
            let mut engine = Hy4Engine::new_serving_with_dmabuf(
                &devices,
                &programs,
                Some(preloaded_programs),
                preloaded_weights,
                Some(&worker_args.manifest),
                &checkpoint,
                cfg.clone(),
                worker_args.kv_format,
                attention_placement,
                unit_rows,
                decode_rows,
                prefill_waves,
                chosen_pages,
                worker_args.max_sequences,
                served_context,
                admitted_context,
                inputs.prefix_mark_slots,
                false,
                onboarded,
                draft_peer_rows,
                Default::default(),
                inputs.target_prefill.as_ref(),
                inputs.dmabuf_kv,
            )?;
            let drafts = if let Some(layout) = inputs.draft.clone() {
                let config = cuteafd_loader_hy4::families::hy4::Hy4DflyConfig::from_hf(
                    &checkpoint.config,
                    "hy4",
                    cfg.layers,
                    cfg.vocab_size,
                )?
                .context("admitted Hy4 DFly2 config is missing")?;
                let depth = config.num_speculative_tokens;
                let draft_tp = layout.tp;
                let drafter = super::draft::Drafter::new(
                    &devices[..draft_tp],
                    &programs,
                    &checkpoint,
                    &cfg,
                    config,
                    layout,
                    worker_args.kv_format,
                    worker_args.max_sequences,
                    decode_rows,
                )?;
                let draft_devices = drafter.owner_devices();
                crate::shared::draft::report::publish(dfly2_report(
                    &draft_devices,
                    &admitted.solved,
                )?);
                engine.attach_drafter(drafter)?;
                scheduler::Drafts::Neural { depth }
            } else {
                scheduler::Drafts::None
            };
            if let Some(link) = spark_link {
                engine.attach_spark(link, onboarded_layers.clone());
            }
            engine.configure_l2_prefetch(&worker_args.l2)?;
            engine.configure_expert_usage(
                inputs.expert_usage.as_ref(),
                worker_args.expert_usage_reader.clone(),
            )?;
            engine.configure_graphs(&graph_policies)?;
            engine.configure_live_buckets(
                worker_args.decode_graph_buckets,
                worker_args.decode_graphs,
                &graph_policies,
                buckets_charged,
                &programs,
            )?;

            let coord_devices = CoordinatorDevices::new(&device_ids)?;
            let mut weights_inv = Inventory::new(
                coord_devices,
                "hy4_weights",
                Lifetime::RESIDENT,
                Category::Weights,
                "Hy4 target weights",
            );
            let mut retained_inv = Inventory::new(
                coord_devices,
                "retained",
                Lifetime::TARGET,
                Category::Workspace,
                "Hy4 retained owners",
            );
            engine.inventory(&mut weights_inv, &mut retained_inv)?;
            reconcile_runtime_inventory(
                &admitted.solved,
                &inputs,
                &weights_inv.receipts,
                &retained_inv.receipts,
            )?;
            crate::shared::memory_report::release_load_staging(&library)?;
            // Enable expert usage before capture-only prewarm so captured graphs record
            // the tally node while executing zero times until real serving begins.
            engine.enable_expert_usage();
            let prewarm_draft_depth = match drafts {
                scheduler::Drafts::Neural { depth } => worker_args.draft_length.effective(depth),
                scheduler::Drafts::None => 0,
            };
            engine.prewarm_graphs(prewarm_draft_depth)?;

            let family = engine.prefix()?;
            let host = (host_quota > 0 && worker_args.prefix.prefix_cache_entries > 0)
                .then(|| {
                    worker_args
                        .prefix
                        .host_config_for(family.layout(), served_context, host_quota)
                })
                .transpose()?;

            cuteafd_bench::context::ResolvedSettings::default()
                .value("expert-usage", expert_usage)
                .value("max-context-tokens", served_context)
                .value("pool-tokens", pool_tokens)
                .value("rtx-expert-layers", onboarded_layers.len())
                .value("prefill-rows", unit_rows)
                .value("prefill-waves", prefill.waves)
                .value("speculator", if worker_args.dfly2 == Some(true) { "dfly2" } else { "off" })
                .publish();

            let mut backend = Hy4Backend::new(
                engine,
                served_context,
                unit_rows,
                worker_args.prefill_packing,
                host,
                &worker_args.snapshot,
                media.preparer.is_some(),
            )?;
            if let Some(spark_kv_plan) = spark_kv_plan {
                backend = backend.with_spark_kv_tier(
                    crate::shared::prefix::SparkKvTierSpec {
                        library: Arc::clone(&library),
                        peers: worker_args.peers.clone(),
                        per_rank_arena_bytes: usize::try_from(spark_kv_plan.per_rank_arena_bytes)?,
                        gpu_ids: device_ids.clone(),
                        shared_ctx: None,
                        timeout: std::time::Duration::from_secs(30),
                    },
                    format!("{gpus}xRTX+{}xSpark", worker_args.peers.len()),
                    host_quota,
                );
            }
            let mut image = media.preparer.clone();
            let mut health = media.encoder.health_handle();
            backend.enable_expert_usage();
            let mut media_admission = cuteafd_engine::media::MediaAdmission::new(
                cuteafd_engine::media::EmbeddingCache::new(media.cache_bytes),
                media.encoder,
                worker_args.max_sequences,
            );
            library.cuda_set_device(worker_args.device)?;
            scheduler::schedule(
                &backend,
                &worker_args.snapshot,
                &mut receive,
                &worker_stats,
                worker_args.max_sequences,
                drafts,
                worker_args.draft_length,
                eos,
                worker_args.decode_share,
                &worker_args.prefix,
                worker_args.loop_abort.config(),
                worker_args.token_io.token_select,
                &mut media_admission,
                None,
                crate::shared::gpu_turn::primary_process_gpu_turn(worker_args.split_device.is_some()),
                || {
                    backend.require_live()?;
                    crate::shared::memory_report::reconcile::capture("ready");
                    RuntimeInventory::measure(&library, &device_ids, InventoryPhase::PostLoad, |_| {
                        Ok(())
                    })?
                    .record("hy4-serving-loaded", &[]);
                    if let Some(ready) = ready.take() {
                        let _ = ready.send(Ok((served_context, (image.take(), health.take()))));
                    }
                    Ok(())
                },
            )
        })();
        crate::shared::serve::forward_initialization(
            result,
            ready.is_some(),
            "Hy4 initialization failed",
            |error| {
                ready
                    .take()
                    .expect("pending readiness")
                    .send(Err(error))
                    .map_err(|r| match r {
                        Err(e) => e,
                        Ok(_) => unreachable!("sent error"),
                    })
            },
        )
    });

    let (context, (image, health)) = ready_rx
        .await
        .context("Hy4 worker exited before readiness")??;
    // Vision is advertised only once the tower owner reported ready.
    let profile = match image {
        Some(image) => {
            let mut profile = profile.with_grouped_vision(image);
            profile.vision_health = health;
            profile
        }
        None => profile,
    };
    let limits = args.prefix.reserve.limits(context)?;
    let snapshot = args.snapshot.clone();
    let hub = crate::shared::console::hub(args.console.console_text, || {
        Ok(crate::shared::console::Layout::new(
            "hy4",
            profile.id.clone(),
            snapshot.clone(),
        ))
    });
    let router = cuteafd_api::openai::router_for_model(
        queue,
        limits,
        stats,
        std::time::Duration::from_secs(25),
        hub.clone(),
        api.serve(profile, &snapshot)?,
    );
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "hy4") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "hy4").await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    #[test]
    fn serve_hy4_cli_and_resolved_seam_match() -> anyhow::Result<()> {
        let argv = [
            "cuteafd",
            "--gpu-memory-cap",
            "97250MiB",
            "serve-hy4",
            "--snapshot",
            "/model",
            "--native-lib",
            "/opt/cuteafd/lib/libcuteafd_native.so",
            "--device",
            "0",
            "--split-device",
            "1",
            "--peers",
            "10.55.0.1:19441,10.55.0.2:19441,10.55.0.3:19441,10.55.0.4:19441",
            "--listen",
            "0.0.0.0:8824",
            "--max-sequences",
            "16",
            "--max-context-tokens",
            "auto",
            "--core-view",
            "k8-compact",
            "--prefill-rows",
            "2048",
            "--prefill-waves",
            "1",
            "--decode-rows",
            "32",
        ];
        let crate::cli::Commands::ServeHy4(mut args) = crate::cli::Cli::try_parse_from(argv)?.command
        else {
            anyhow::bail!("Hy4 command not parsed");
        };
        assert_eq!(
            (args.max_context, args.max_sequences, args.split_device, args.peers.len()),
            (Some(0), 16, Some(1), 4)
        );
        assert_eq!(args.prefill_packing, crate::shared::prefill_packing::PackingMode::Unrestricted);
        let mut exact = argv.to_vec();
        exact.extend(["--prefill-packing", "exact"]);
        let crate::cli::Commands::ServeHy4(exact) = crate::cli::Cli::try_parse_from(exact)?.command
            else { anyhow::bail!("Hy4 command not parsed") };
        assert_eq!(exact.prefill_packing.unattested_route_cap(), Some(0));
        assert_eq!(exact.prefill()?, args.prefill()?);
        crate::commands::bench::assert_resolved_family_seam("serve-hy4", &[], || {
            args.prefix.resolve_entries(args.max_sequences);
            let prefill = args.prefill()?;
            let decode_rows = args.resolved_decode_rows(2)?;
            assert_eq!(decode_rows, 32);
            cuteafd_bench::context::ResolvedSettings::default()
                .value("decode-rows", decode_rows)
                .value("dfly2", args.dfly2 == Some(true))
                .value("tp2-dflash", if args.tp2_dflash { "on" } else { "off" })
                .value("max-context-tokens", 1_048_576)
                .value("pool-tokens", 262_144)
                .value("rtx-expert-layers", 0)
                .value("attention-placement", "context")
                .value("prefill-rows", prefill.unit_rows)
                .value("prefill-waves", prefill.waves)
                .publish();
            Ok(())
        })?;
        Ok(())
    }

    #[test]
    fn attention_placement_defaults_to_context_on_2gpu_and_allows_explicit_heads() -> anyhow::Result<()> {
        use cuteafd_loader_placement::placement::AttentionPlacement;
        assert_eq!(
            super::resolve_attention_placement(1, "auto")?,
            ("whole", AttentionPlacement::Heads)
        );
        assert_eq!(
            super::resolve_attention_placement(1, "heads")?,
            ("whole", AttentionPlacement::Heads)
        );
        assert!(super::resolve_attention_placement(1, "context").is_err());
        assert_eq!(
            super::resolve_attention_placement(2, "auto")?,
            ("context", AttentionPlacement::Context)
        );
        assert_eq!(
            super::resolve_attention_placement(2, "context")?,
            ("context", AttentionPlacement::Context)
        );
        assert_eq!(
            super::resolve_attention_placement(2, "heads")?,
            ("heads", AttentionPlacement::Heads)
        );
        assert!(super::resolve_attention_placement(2, "layers").is_err());
        Ok(())
    }

    #[test]
    fn shared_scheduler_owns_lanes_and_typed_readiness() {
        let source = include_str!("serve.rs").split("#[cfg(test)]").next().unwrap();
        assert!(source.contains("scheduler::schedule("));
        assert!(source.contains("Checkpoint::open_view(&view)?"));
        assert!(source.contains("context::set_family(\"hy4\")"));
        assert!(source.contains("shared::serve::forward_initialization("));
        assert!(source.contains("finish_scheduler(&mut worker"));
        assert!(source.contains("admission::gather(&facts_req)"));
        assert!(source.contains("inputs.admit(solve_req)"));
        assert!(source.contains("engine.inventory(&mut weights_inv, &mut retained_inv)"));
        assert!(source.contains("fault::set_inputs("));
        assert!(source.contains("reserve::log_plan("));
        assert!(
            source.find("Hy4Encoding::from_snapshot").unwrap()
                < source.find("NativeLibrary::load").unwrap()
        );
    }

    #[test]
    fn reconcile_runtime_inventory_accepts_exact_and_rejects_drift() -> anyhow::Result<()> {
        use cuteafd_loader_hy4::families::hy4::execution::IndexTopkScratch;
        use cuteafd_loader_hy4::families::hy4::weight_layout::CoordinatorWeights;
        use cuteafd_loader_hy4::{families::hy4::Hy4Config, families::hy4::Hy4IndexerKind, families::hy4::IndexCacheSchedule};
        use cuteafd_core::MlaKvLayout;
        use cuteafd_loader_hy4::{placement::families::hy4 as hy4_place, placement::families::hy4::Hy4Inputs, placement::families::hy4::LocalPackage, placement::families::hy4::SparkCharge};
        use cuteafd_loader_placement::{placement::planner::Allocation, placement::planner::Baseline, placement::planner::Budget, placement::planner::ComponentKind, placement::planner::Context, placement::planner::Device, placement::planner::Domain, placement::planner::Location, placement::planner::Operation, placement::planner::PrefillShape, placement::planner::Receipt, placement::planner::Recipe};
        use cuteafd_loader_placement::{placement::AttentionPlacement, placement::Onboard, placement::PoolFacts, placement::PoolMemory};
        use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
        use std::collections::BTreeMap;

        let kinds: Vec<Hy4IndexerKind> = (0..78)
            .map(|l| {
                if l == 0 || (l >= 1 && (l - 1) % 4 == 0) {
                    Hy4IndexerKind::Full
                } else {
                    Hy4IndexerKind::Shared
                }
            })
            .collect();
        let cfg = Hy4Config {
            vocab_size: 120_832,
            hidden: 6144,
            layers: 78,
            intermediate: 18_432,
            max_position: 262_144,
            rms_norm_eps: 1e-5,
            qa_kva_eps: 1e-6,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            q_lora_rank: 2048,
            kv_lora_rank: 512,
            qk_nope_dim: 192,
            qk_rope_dim: 64,
            v_head_dim: 256,
            heads: 64,
            rope_theta: 10_000_000.0,
            indexer_heads: 32,
            indexer_head_dim: 128,
            indexer_topk: 2048,
            index_cache: IndexCacheSchedule::from_kinds(kinds)?,
            dense_layer: (0..78).map(|i| i == 0).collect(),
            experts: 256,
            topk: 8,
            moe_intermediate: 2048,
            shared_experts: 1,
            n_group: 1,
            topk_group: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 2.827,
            swiglu_limit: 10.0,
            image_token_id: 120_120,
            video_token_id: 120_124,
            eos: vec![120_025],
        };
        let prefill = PrefillShape { rows: 2048, waves: 3 };
        let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
        let context = Context::resolve(262_144, None);
        let modes = hy4_place::layer_modes(&cfg, 1, AttentionPlacement::Heads);
        let routed = cfg.routed_layers();
        let mut facts = PoolFacts::new(context, None, 64);
        facts.memory = vec![PoolMemory { available_bytes: 96u64 << 30, bytes_per_unit: 48 * 64 * 1024 }];
        let pool = cuteafd_loader_placement::placement::prepare_pool(facts)?;
        let target = CoordinatorWeights {
            rank: 0,
            layers: (0..78).collect(),
            arena: WeightArenaLayout::new(
                "hy4/target/gpu0",
                vec![("lm_head.weight".to_string(), 120_832 * 6144 * 2)],
            )?,
            core: BTreeMap::new(),
            fp8: BTreeMap::new(),
        };
        let inputs = Hy4Inputs {
            vision: None,
            cfg,
            kv_format: MlaKvLayout::Fp8,
            gpus: 1,
            spark_ranks: 4,
            context,
            pool,
            prefill,
            decode_rows: hy4_place::DECODE_ROWS,
            sequences: 16,
            prefix_mark_slots: 0,
            targets: vec![target],
            fused_mul1_head: false,
            target_prefill: None,
            target_mount_load: Default::default(),
            draft: None,
            index_topk: IndexTopkScratch::from_manifest_value(None, 1, false, 262_144)?,
            placement: AttentionPlacement::Heads,
            modes,
            routed: routed.clone(),
            expert_usage: None,
            local: LocalPackage::Missing("synthetic".into()),
            spark: vec![vec![SparkCharge { experts: 1 << 30, owners: 1 << 28, runtime: 1 << 28 }; 4]; routed.len() + 1],
            links: hy4_place::spark_link(0, 4, prefill, replies)?,
            budgets: vec![
                hy4_place::planned_budget(0, 96u64 << 30, 96u64 << 30, 1u64 << 30),
                Budget {
                    id: "spark0".into(),
                    locations: vec![Location { device: Device::Spark(0), domain: Domain::Managed }],
                    physical_bytes: 120u64 << 30,
                    logical_bytes: 120u64 << 30,
                    baseline: Baseline::Forecast { occupied: 0, source: "spark".into(), assumed: false },
                    headroom: 4u64 << 30,
                },
                Budget {
                    id: "spark1".into(),
                    locations: vec![Location { device: Device::Spark(1), domain: Domain::Managed }],
                    physical_bytes: 120u64 << 30,
                    logical_bytes: 120u64 << 30,
                    baseline: Baseline::Forecast { occupied: 0, source: "spark".into(), assumed: false },
                    headroom: 4u64 << 30,
                },
                Budget {
                    id: "spark2".into(),
                    locations: vec![Location { device: Device::Spark(2), domain: Domain::Managed }],
                    physical_bytes: 120u64 << 30,
                    logical_bytes: 120u64 << 30,
                    baseline: Baseline::Forecast { occupied: 0, source: "spark".into(), assumed: false },
                    headroom: 4u64 << 30,
                },
                Budget {
                    id: "spark3".into(),
                    locations: vec![Location { device: Device::Spark(3), domain: Domain::Managed }],
                    physical_bytes: 120u64 << 30,
                    logical_bytes: 120u64 << 30,
                    baseline: Baseline::Forecast { occupied: 0, source: "spark".into(), assumed: false },
                    headroom: 4u64 << 30,
                },
                Budget {
                    id: "host".into(),
                    locations: vec![Location::HOST, Location::PINNED],
                    physical_bytes: 512u64 << 30,
                    logical_bytes: 512u64 << 30,
                    baseline: Baseline::Forecast { occupied: 0, source: "host".into(), assumed: false },
                    headroom: 16u64 << 30,
                },
            ],
            code: vec![256u64 << 20],
            graph_reserve: vec![0],
            host_prefix: cuteafd_loader_placement::placement::planner::serving::HostPrefixOwners {
                quota_bytes: 0,
                chunk_bytes: 1,
            },
            resident_weight_limit: None,
            dmabuf_kv: false,
        };
        let req = hy4_place::request(
            inputs.context,
            None,
            Onboard::Layers(0),
            prefill,
            Operation::Serving,
            None,
            replies,
        );
        let admitted = inputs.admit(req.clone())?;
        let contract = inputs.prepare(&admitted.solved.request)?;
        let pages = admitted.solved.pool_tokens.div_ceil(admitted.solved.pool_page_rows);

        let mut weights_receipts = Vec::new();
        let mut retained_receipts = Vec::new();
        let mut addr = 0x1000_0000u64;
        for alloc in admitted.solved.facts.allocations.iter().filter(|a| a.view.is_none()) {
            if alloc.id.starts_with("hy4/target/gpu") {
                weights_receipts.push(Receipt { allocation: alloc.clone(), address: addr });
                addr += 0x1000;
            } else if alloc.id.starts_with("hy4.cache.")
                || alloc.id.starts_with("hy4.scratch.")
                || alloc.id.starts_with("hy4.wave.")
                || alloc.id.starts_with("hy4.head.")
                || alloc.id.starts_with("hy4.target.")
            {
                let curve = contract
                    .components
                    .iter()
                    .find_map(|c| match &c.kind {
                        ComponentKind::Allocation { template, .. } if template.id == alloc.id => Some(&c.bytes),
                        _ => None,
                    })
                    .expect("contract curve");
                let piece = curve.0.iter().find(|p| (p.first..=p.last).contains(&pages)).unwrap();
                let payload = piece.bytes_at_first + piece.bytes_per_page * (pages - piece.first);
                let mut rec = alloc.clone();
                rec.bytes = payload;
                if rec.id.starts_with("hy4.cache.") || rec.id.starts_with("hy4.head.") {
                    rec.id = format!("retained.{}", rec.id);
                }
                retained_receipts.push(Receipt { allocation: rec, address: addr });
                addr += 0x1000;
            }
        }
        super::reconcile_runtime_inventory(&admitted.solved, &inputs, &weights_receipts, &retained_receipts)?;

        let mut missing = retained_receipts.clone();
        missing.pop();
        assert!(super::reconcile_runtime_inventory(&admitted.solved, &inputs, &weights_receipts, &missing).is_err());

        let mut wrong_size = retained_receipts.clone();
        wrong_size[0].allocation.bytes += 4096;
        assert!(super::reconcile_runtime_inventory(&admitted.solved, &inputs, &weights_receipts, &wrong_size).is_err());

        let mut extra = retained_receipts;
        extra.push(Receipt {
            allocation: Allocation::buffer(
                "retained.hy4.rogue",
                Location::coordinator(0),
                4096,
                cuteafd_loader_placement::placement::planner::Lifetime::TARGET,
                cuteafd_core::memory_layout::Category::Workspace,
                "rogue",
            ),
            address: addr,
        });
        assert!(super::reconcile_runtime_inventory(&admitted.solved, &inputs, &weights_receipts, &extra).is_err());

        // A BMS launch's writer operands, seal list and their pinned uploads are admitted owners
        // the runtime inventory reports: they reconcile exactly, and none may go missing.
        let bms_inputs = Hy4Inputs {
            kv_format: MlaKvLayout::I4mRopeI8,
            ..inputs.clone()
        };
        let bms = bms_inputs.admit(req.clone())?;
        let bms_contract = bms_inputs.prepare(&bms.solved.request)?;
        let bms_pages = bms.solved.pool_tokens.div_ceil(bms.solved.pool_page_rows);
        let (mut bms_weights, mut bms_retained) = (Vec::new(), Vec::new());
        for alloc in bms.solved.facts.allocations.iter().filter(|a| a.view.is_none()) {
            if alloc.id.starts_with("hy4/target/gpu") {
                bms_weights.push(Receipt { allocation: alloc.clone(), address: addr });
            } else if super::retained_owner(&alloc.id)
                && alloc.lifetime.contains(cuteafd_loader_placement::placement::planner::Phase::Ready, bms_contract.phase_order)
            {
                let curve = bms_contract
                    .components
                    .iter()
                    .find_map(|c| match &c.kind {
                        ComponentKind::Allocation { template, .. } if template.id == alloc.id => Some(&c.bytes),
                        _ => None,
                    })
                    .expect("contract curve");
                let piece = curve.0.iter().find(|p| (p.first..=p.last).contains(&bms_pages)).unwrap();
                let mut rec = alloc.clone();
                rec.bytes = piece.bytes_at_first + piece.bytes_per_page * (bms_pages - piece.first);
                bms_retained.push(Receipt { allocation: rec, address: addr });
            } else {
                continue;
            }
            addr += 0x1000;
        }
        let bms_owners = ["operands", "seal_list", "seal_list.upload", "uploads"].map(|owner| format!("hy4.bms.0.{owner}"));
        for id in &bms_owners {
            assert!(bms_retained.iter().any(|r| &r.allocation.id == id), "BMS owner {id} not admitted");
        }
        super::reconcile_runtime_inventory(&bms.solved, &bms_inputs, &bms_weights, &bms_retained)?;
        for id in &bms_owners {
            let without: Vec<_> = bms_retained.iter().filter(|r| &r.allocation.id != id).cloned().collect();
            assert!(super::reconcile_runtime_inventory(&bms.solved, &bms_inputs, &bms_weights, &without).is_err());
        }

        // Fused MUL1 lm_head (TP1 & TP2): planner emits native_head_scratch.{mul1_scratch,mul1_fixed},
        // realizes -206.5 MiB TP1 / -103.3 MiB/rank TP2 savings, and reconciles 1-to-1 with runtime inventory.
        for (gpus, vocab_local, min_saving_mib_per_rank) in [(1usize, 120_832usize, 206.4), (2, 60_416, 103.2)] {
            let head_proj = cuteafd_loader_placement::formats::trellis_core::CoreProjection {
                stem: "lm_head".into(),
                bits: 6,
                codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1,
                shape: [120_832, 6144],
                stored_outputs: 120_832,
                split: cuteafd_loader_placement::formats::trellis_core::CoreSplit::Output,
                source_bytes: 0,
            };
            let mul1_targets = (0..gpus)
                .map(|gpu| {
                    let head_layout = cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout::new(
                        &head_proj,
                        cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output,
                        gpu,
                        gpus,
                    )?;
                    assert_eq!(head_layout.shape, [vocab_local, 6144]);
                    Ok(CoordinatorWeights {
                        rank: gpu,
                        layers: (0..inputs.cfg.layers).collect(),
                        arena: WeightArenaLayout::new(
                            format!("hy4/target/gpu{gpu}"),
                            head_layout.arena_tensors("lm_head")?,
                        )?,
                        core: BTreeMap::from([("lm_head".to_owned(), head_layout)]),
                        fp8: BTreeMap::new(),
                    })
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            let mut base_in = inputs.clone();
            base_in.gpus = gpus;
            base_in.targets = mul1_targets;
            base_in.modes = hy4_place::layer_modes(&base_in.cfg, gpus, AttentionPlacement::Heads);
            base_in.placement = AttentionPlacement::Heads;
            base_in.index_topk = IndexTopkScratch::from_manifest_value(None, gpus, false, 262_144)?;
            let mut budgets = (0..gpus)
                .map(|gpu| hy4_place::planned_budget(gpu as u8, 96u64 << 30, 96u64 << 30, 1u64 << 30))
                .collect::<Vec<_>>();
            budgets.extend(inputs.budgets[1..].iter().cloned());
            base_in.budgets = budgets;
            base_in.code = vec![256u64 << 20; gpus];
            base_in.graph_reserve = vec![0; gpus];
            let mut pfacts = PoolFacts::new(context, None, 128);
            pfacts.memory = vec![PoolMemory { available_bytes: 96u64 << 30, bytes_per_unit: 78 * 64 * 1024 }; gpus];
            base_in.pool = cuteafd_loader_placement::placement::prepare_pool(pfacts)?;
            base_in.fused_mul1_head = false;
            let fused_in = Hy4Inputs { fused_mul1_head: true, ..base_in.clone() };
            let legacy_admitted = base_in.admit(req.clone())?;
            let fused_admitted = fused_in.admit(req.clone())?;
            for gpu in 0..gpus {
                let legacy_id = format!("hy4.target.{gpu}.native_head_scratch");
                let scratch_id = format!("{legacy_id}.mul1_scratch");
                let fixed_id = format!("{legacy_id}.mul1_fixed");
                let legacy_bytes = legacy_admitted.solved.facts.allocations.iter()
                    .find(|a| a.view.is_none() && a.id == legacy_id).unwrap().bytes;
                assert!(fused_admitted.solved.facts.allocations.iter().all(|a| a.id != legacy_id));
                let fused_bytes = fused_admitted.solved.facts.allocations.iter()
                    .filter(|a| a.view.is_none() && (a.id == scratch_id || a.id == fixed_id))
                    .map(|a| a.bytes)
                    .sum::<u64>();
                assert_eq!(
                    fused_admitted.solved.facts.allocations.iter()
                        .filter(|a| a.view.is_none() && (a.id == scratch_id || a.id == fixed_id))
                        .count(),
                    2
                );
                let saving_mib = (legacy_bytes - fused_bytes) as f64 / (1024.0 * 1024.0);
                assert!(saving_mib >= min_saving_mib_per_rank, "hy4 TP{gpus} gpu{gpu}: {saving_mib:.2} MiB");
            }
            let fused_contract = fused_in.prepare(&fused_admitted.solved.request)?;
            let fused_pages = fused_admitted.solved.pool_tokens.div_ceil(fused_admitted.solved.pool_page_rows);
            let (mut fw, mut fr) = (Vec::new(), Vec::new());
            for alloc in fused_admitted.solved.facts.allocations.iter().filter(|a| a.view.is_none()) {
                if alloc.id.starts_with("hy4/target/gpu") {
                    fw.push(Receipt { allocation: alloc.clone(), address: addr });
                } else if super::retained_owner(&alloc.id)
                    && alloc.lifetime.contains(cuteafd_loader_placement::placement::planner::Phase::Ready, fused_contract.phase_order)
                {
                    let curve = fused_contract.components.iter().find_map(|c| match &c.kind {
                        ComponentKind::Allocation { template, .. } if template.id == alloc.id => Some(&c.bytes),
                        _ => None,
                    }).expect("contract curve");
                    let piece = curve.0.iter().find(|p| (p.first..=p.last).contains(&fused_pages)).unwrap();
                    let mut rec = alloc.clone();
                    rec.bytes = piece.bytes_at_first + piece.bytes_per_page * (fused_pages - piece.first);
                    fr.push(Receipt { allocation: rec, address: addr });
                } else {
                    continue;
                }
                addr += 0x1000;
            }
            super::reconcile_runtime_inventory(&fused_admitted.solved, &fused_in, &fw, &fr)?;
        }

        // Review #5437 [IMPORTANT #3]: exercise the REAL `Hy4CacheRank::new_with_dmabuf(.., true)`
        // allocation path across 1-GPU, 2-GPU Heads, and 2-GPU ContextSplit, verifying:
        // (1) real `Hy4CacheRank::inventory()` receipts for `dsa_kv`/`dsa_index` match admitted
        //     bytes and reconcile with `other_bytes == 0` (no curve-synthesized receipts!),
        // (2) 4 KiB dma-buf alignment on every rank's `dsa_kv` and `dsa_index` pools, and
        // (3) live `PrefixFamilyPageMapper::from_family_with_devices(..).component_specs()`
        //     equals `Hy4Inputs::spark_kv_components()` 1-to-1!
        {
            use crate::families::hy4::cache::{Hy4CacheRank, Hy4Prefix};
            use crate::shared::kv_paging::PrefixFamilyPageMapper;
            use crate::shared::memory::device::{Device as DevHandle, Stream};
            use crate::shared::memory::receipts::Inventory;
            use cuteafd_core::remote_arena::{
                DMABUF_AFFINE_OVERALLOC_BYTES, REMOTE_ARENA_DMABUF_ALIGN,
            };
            use cuteafd_engine::prefix::{validate_family_kv_tier_spec, PrefixFamily};
            use cuteafd_loader_placement::placement::planner::{
                CoordinatorDevices, Lifetime,
            };
            use std::rc::Rc;

            let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
            let library = fixture.load()?;
            for gpu in 0..2 {
                fixture.configure_memory(&library, gpu, 2 << 30)?;
            }

            for (gpus, placement, parity, format) in [
                (1usize, AttentionPlacement::Heads, false, MlaKvLayout::Fp8),
                (2usize, AttentionPlacement::Heads, false, MlaKvLayout::Fp8),
                (2usize, AttentionPlacement::Heads, false, MlaKvLayout::I4RopeI8),
                (2usize, AttentionPlacement::Context, true, MlaKvLayout::Fp8),
            ] {
                let dmabuf_targets: Vec<_> = (0..gpus)
                    .map(|gpu| {
                        Ok(CoordinatorWeights {
                            rank: gpu,
                            layers: (0..inputs.cfg.layers).collect(),
                            arena: WeightArenaLayout::new(
                                format!("hy4/target/gpu{gpu}"),
                                vec![("lm_head.weight".to_string(), 120_832 * 6144 * 2)],
                            )?,
                            core: BTreeMap::new(),
                            fp8: BTreeMap::new(),
                        })
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?;
                let mut dmabuf_in = inputs.clone();
                dmabuf_in.gpus = gpus;
                dmabuf_in.kv_format = format;
                dmabuf_in.dmabuf_kv = true;
                dmabuf_in.targets = dmabuf_targets;
                dmabuf_in.placement = placement;
                dmabuf_in.modes = hy4_place::layer_modes(&dmabuf_in.cfg, gpus, placement);
                dmabuf_in.index_topk =
                    IndexTopkScratch::from_manifest_value(None, gpus, parity, 262_144)?;
                let mut budgets = (0..gpus)
                    .map(|gpu| {
                        hy4_place::planned_budget(gpu as u8, 96u64 << 30, 96u64 << 30, 1u64 << 30)
                    })
                    .collect::<Vec<_>>();
                budgets.extend(inputs.budgets[1..].iter().cloned());
                dmabuf_in.budgets = budgets;
                dmabuf_in.code = vec![256u64 << 20; gpus];
                dmabuf_in.graph_reserve = vec![0; gpus];
                let unit_rows = if parity { 128 } else { 64 };
                let mut pfacts = PoolFacts::new(context, Some(256), unit_rows);
                let bytes_per_unit = 78 * format.record_bytes() * 64
                    + 21 * cuteafd_loader_hy4::families::hy4::execution::INDEX_PAGE_BYTES;
                pfacts.memory = vec![PoolMemory {
                    available_bytes: 96u64 << 30, bytes_per_unit: bytes_per_unit as u64,
                }; gpus];
                dmabuf_in.pool = cuteafd_loader_placement::placement::prepare_pool(pfacts)?;

                let dmabuf_req = hy4_place::request(
                    dmabuf_in.context,
                    Some(256),
                    Onboard::Layers(0),
                    prefill,
                    Operation::Serving,
                    None,
                    replies,
                );
                let dmabuf_admitted = dmabuf_in.admit(dmabuf_req)?;
                let dmabuf_contract = dmabuf_in.prepare(&dmabuf_admitted.solved.request)?;
                let dmabuf_pages =
                    dmabuf_admitted.solved.pool_tokens / dmabuf_admitted.solved.pool_page_rows;
                let pages_per_rank = usize::try_from(dmabuf_pages)?;
                assert!(pages_per_rank >= 2, "gpus={gpus} placement={placement:?}");

                // Allocate REAL `Hy4CacheRank::new_with_dmabuf(.., true)` on every rank!
                let dev_ids: Vec<i32> = (0..gpus as i32).collect();
                let mut cache_inv = Inventory::new(
                    CoordinatorDevices::new(&dev_ids)?,
                    "retained",
                    Lifetime::TARGET,
                    cuteafd_core::memory_layout::Category::Workspace,
                    "Hy4 dmabuf cache fixture",
                );
                let mut ranks = Vec::with_capacity(gpus);
                let mut gpu_ranges: Vec<(i32, u64, u64)> = Vec::new();
                for gpu in 0..gpus {
                    let dev = DevHandle { library: &library, id: gpu as i32 };
                    let stream = Rc::new(Stream::new(dev)?);
                    let rank = Rc::new(Hy4CacheRank::new_with_dmabuf(
                        vec![stream],
                        &dmabuf_in.cfg,
                        dmabuf_in.kv_format,
                        pages_per_rank,
                        usize::try_from(dmabuf_in.sequences)?,
                        None,
                        true,
                    )?);
                    assert_eq!(rank.dsa_kv.buffer.ptr as usize % REMOTE_ARENA_DMABUF_ALIGN, 0);
                    assert_eq!(rank.dsa_kv.buffer.bytes % REMOTE_ARENA_DMABUF_ALIGN, 0);
                    assert_eq!(rank.dsa_index.buffer.ptr as usize % REMOTE_ARENA_DMABUF_ALIGN, 0);
                    assert_eq!(rank.dsa_index.buffer.bytes % REMOTE_ARENA_DMABUF_ALIGN, 0);
                    assert_eq!(
                        rank.dsa_kv.raw_buffer().bytes,
                        rank.kv_layers * pages_per_rank * rank.layout.kv_page_bytes
                            + DMABUF_AFFINE_OVERALLOC_BYTES
                    );
                    assert_eq!(
                        rank.dsa_index.raw_buffer().bytes,
                        rank.full_index_layers * pages_per_rank * rank.layout.index_page_bytes
                            + DMABUF_AFFINE_OVERALLOC_BYTES
                    );
                    rank.inventory(&mut cache_inv)?;
                    gpu_ranges.push((
                        gpu as i32,
                        rank.dsa_kv.buffer.ptr as u64,
                        rank.dsa_kv.buffer.bytes as u64,
                    ));
                    gpu_ranges.push((
                        gpu as i32,
                        rank.dsa_index.buffer.ptr as u64,
                        rank.dsa_index.buffer.bytes as u64,
                    ));
                    ranks.push(rank);
                }

                // Feed REAL `Hy4CacheRank::inventory()` receipts for `dsa_kv`/`dsa_index`/`host_tail`
                // directly into `reconcile_runtime_inventory` (zero curve-synthesized KV receipts!).
                let mut dw = Vec::new();
                let mut dr = Vec::new();
                for gpu in 0..gpus {
                    for (suffix, expected_raw) in [
                        (
                            "dsa_kv",
                            (ranks[gpu].kv_layers * pages_per_rank * ranks[gpu].layout.kv_page_bytes
                                + DMABUF_AFFINE_OVERALLOC_BYTES) as u64,
                        ),
                        (
                            "dsa_index",
                            (ranks[gpu].full_index_layers
                                * pages_per_rank
                                * ranks[gpu].layout.index_page_bytes
                                + DMABUF_AFFINE_OVERALLOC_BYTES) as u64,
                        ),
                        (
                            "host_tail",
                            cuteafd_loader_hy4::families::hy4::execution::HOST_TAIL_BYTES as u64,
                        ),
                    ] {
                        let owner_id = format!("hy4.cache.{gpu}.{suffix}");
                        let receipt_id = format!("retained.{owner_id}");
                        let receipt = cache_inv
                            .receipts
                            .iter()
                            .find(|r| r.allocation.id == receipt_id)
                            .unwrap_or_else(|| panic!("missing real inventory receipt {receipt_id}"))
                            .clone();
                        assert_eq!(
                            receipt.allocation.bytes, expected_raw,
                            "gpus={gpus} placement={placement:?} {owner_id}: real inventory bytes must equal exact admitted bytes"
                        );
                        dr.push(receipt);
                    }
                }
                for alloc in dmabuf_admitted
                    .solved
                    .facts
                    .allocations
                    .iter()
                    .filter(|a| a.view.is_none())
                {
                    if alloc.id.starts_with("hy4/target/gpu") {
                        dw.push(Receipt { allocation: alloc.clone(), address: addr });
                    } else if super::retained_owner(&alloc.id)
                        && !alloc.id.ends_with(".dsa_kv")
                        && !alloc.id.ends_with(".dsa_index")
                        && !alloc.id.ends_with(".host_tail")
                        && alloc.lifetime.contains(
                            cuteafd_loader_placement::placement::planner::Phase::Ready,
                            dmabuf_contract.phase_order,
                        )
                    {
                        let curve = dmabuf_contract
                            .components
                            .iter()
                            .find_map(|c| match &c.kind {
                                ComponentKind::Allocation { template, .. }
                                    if template.id == alloc.id =>
                                {
                                    Some(&c.bytes)
                                }
                                _ => None,
                            })
                            .expect("dmabuf contract curve");
                        let piece = curve
                            .0
                            .iter()
                            .find(|p| (p.first..=p.last).contains(&dmabuf_pages))
                            .unwrap();
                        let mut rec = alloc.clone();
                        rec.bytes =
                            piece.bytes_at_first + piece.bytes_per_page * (dmabuf_pages - piece.first);
                        dr.push(Receipt { allocation: rec, address: addr });
                    } else {
                        continue;
                    }
                    addr += 0x1000;
                }
                super::reconcile_runtime_inventory(&dmabuf_admitted.solved, &dmabuf_in, &dw, &dr)?;

                // Build live `Hy4Prefix` + `PrefixFamilyPageMapper` and assert exact 1:1 parity
                // with `Hy4Inputs::spark_kv_components()`!
                let prefix = Hy4Prefix::new(ranks, parity)?;
                // Spark dma-buf exportable owners exclude non-dmabuf `host_tail` (2 buffers/rank),
                // whereas local `CudaCopyEngine` owners include `host_tail` (3 buffers/rank, #1793).
                let kv_bufs: Vec<_> = prefix
                    .kv_snapshot_owners()
                    .iter()
                    .flat_map(|o| o.snapshot_buffers().unwrap())
                    .collect();
                assert_eq!(kv_bufs.len(), 2 * gpus, "gpus={gpus} placement={placement:?}");
                for buf in &kv_bufs {
                    assert_eq!(buf.ptr as usize % REMOTE_ARENA_DMABUF_ALIGN, 0);
                    assert_eq!(buf.bytes % REMOTE_ARENA_DMABUF_ALIGN, 0);
                }
                let all_bufs: usize = prefix
                    .snapshot_owners()
                    .iter()
                    .map(|o| o.snapshot_buffers().unwrap().len())
                    .sum();
                assert_eq!(all_bufs, 3 * gpus, "gpus={gpus} placement={placement:?}");
                assert_eq!(prefix.layout().page_bytes, bytes_per_unit * if parity { 1 } else { gpus });
                validate_family_kv_tier_spec(&prefix.kv_tier_spec(), prefix.layout())
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let mapper = PrefixFamilyPageMapper::from_family_with_devices(&prefix, |r| {
                    gpu_ranges
                        .iter()
                        .find(|&&(_, base, len)| {
                            r.addr >= base && r.addr + r.bytes as u64 <= base + len
                        })
                        .map(|&(dev, _, _)| dev)
                        .ok_or_else(|| {
                            crate::shared::kv_paging::KvPagingError::Rejected(format!(
                                "unmapped Hy4 page segment {r:?}"
                            ))
                        })
                })?;
                let planned = dmabuf_in.spark_kv_components()?;
                assert_eq!(
                    mapper.component_specs(),
                    planned,
                    "gpus={gpus} placement={placement:?}: live mapper components must equal Hy4Inputs::spark_kv_components() 1:1"
                );
                assert_eq!(mapper.device_ids().len(), gpus);
            }
        }
        Ok(())
    }

    #[test]
    fn hy4_tp2_dflash_defaults_on_for_dual_rtx_dfly2_and_honors_explicit_false() -> anyhow::Result<()> {
        use clap::{CommandFactory, FromArgMatches};
        for (argv, expected) in [
            (vec!["cuteafd", "serve-hy4", "--snapshot", "/s", "--native-lib", "/l", "--dfly2", "--split-device", "1"], true),
            (vec!["cuteafd", "serve-hy4", "--snapshot", "/s", "--native-lib", "/l", "--dfly2", "--split-device", "1", "--tp2-dflash", "false"], false),
            (vec!["cuteafd", "serve-hy4", "--snapshot", "/s", "--native-lib", "/l", "--dfly2"], false),
            (vec!["cuteafd", "serve-hy4", "--snapshot", "/s", "--native-lib", "/l", "--split-device", "1"], false),
        ] {
            let matches = crate::cli::Cli::command().try_get_matches_from(&argv)?;
            let mut cli = crate::cli::Cli::from_arg_matches(&matches)?;
            crate::cli::resolve_tp2_dflash(&mut cli.command, &matches)?;
            let crate::cli::Commands::ServeHy4(args) = cli.command else {
                panic!("expected ServeHy4");
            };
            assert_eq!(args.tp2_dflash, expected, "{argv:?}");
        }
        Ok(())
    }

    #[test]
    fn serve_hy4_parses_all_supported_mla_kv_formats_and_keeps_fp8_default() -> anyhow::Result<()> {
        use cuteafd_core::MlaKvLayout;
        let parse = |extra: &[&str]| -> anyhow::Result<super::ServeArgs> {
            let mut argv = vec!["cuteafd", "serve-hy4", "--snapshot", "/s", "--native-lib", "/l"];
            argv.extend_from_slice(extra);
            let crate::cli::Commands::ServeHy4(args) = crate::cli::Cli::try_parse_from(argv)?.command else {
                anyhow::bail!("expected ServeHy4");
            };
            Ok(args)
        };
        assert_eq!(parse(&[])?.kv_format, MlaKvLayout::Fp8);
        for (raw, expected) in [
            ("fp8", MlaKvLayout::Fp8),
            ("fp8:bf16", MlaKvLayout::Fp8),
            ("bf16", MlaKvLayout::Bf16),
            ("bf16:bf16", MlaKvLayout::Bf16),
            ("i8", MlaKvLayout::I8),
            ("i8:bf16", MlaKvLayout::I8),
            ("i8:i8", MlaKvLayout::I8RopeI8),
            ("i4", MlaKvLayout::I4),
            ("i4:bf16", MlaKvLayout::I4),
            ("i4:i8", MlaKvLayout::I4RopeI8),
        ] {
            assert_eq!(parse(&["--mla-kv-cache", raw])?.kv_format, expected, "{raw}");
        }
        for bad in ["int8", "fp8:i8", "bf16:i8", "i8:i4", "i4:i4", ""] {
            assert!(parse(&["--mla-kv-cache", bad]).is_err(), "{bad:?}");
        }
        Ok(())
    }

    #[test]
    fn serve_hy4_decode_graph_buckets_default_auto_and_parse_every_mode() -> anyhow::Result<()> {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        let parse = |extra: &[&str]| -> anyhow::Result<super::ServeArgs> {
            let mut argv = vec!["cuteafd", "serve-hy4", "--snapshot", "/s", "--native-lib", "/l"];
            argv.extend_from_slice(extra);
            let crate::cli::Commands::ServeHy4(args) = crate::cli::Cli::try_parse_from(argv)?.command else {
                anyhow::bail!("expected ServeHy4");
            };
            Ok(args)
        };
        assert_eq!(parse(&[])?.decode_graph_buckets, DecodeGraphBuckets::Auto);
        for (raw, mode) in [("auto", DecodeGraphBuckets::Auto), ("on", DecodeGraphBuckets::On),
            ("off", DecodeGraphBuckets::Off)] {
            assert_eq!(parse(&["--decode-graph-buckets", raw])?.decode_graph_buckets, mode, "{raw}");
        }
        assert!(parse(&["--decode-graph-buckets", "always"]).is_err());
        Ok(())
    }

    #[test]
    fn serve_hy4_kv_launch_refusals_and_early_require_installed_match_admission() -> anyhow::Result<()> {
        use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
        use cuteafd_loader_hy4::{families::hy4::admission, families::hy4::records::record_programs};
        use cuteafd_loader_hy4::families::hy4_records::RecordScope;
        use cuteafd_loader_placement::placement::AttentionPlacement;

        let dir = tempfile::tempdir()?;
        let complete_manifest = dir.path().join("complete-programs.json");
        let empty_manifest = dir.path().join("empty-programs.json");
        std::fs::write(&empty_manifest, r#"{"programs":[]}"#)?;

        // Build complete manifest covering all 40 integer programs.
        let mut entries = Vec::new();
        for &layout in MlaKvLayout::ALL.iter().filter(|l| l.int().is_some()) {
            for (gpus, context_split, draft_tp) in [(1, false, Some(1)), (2, true, Some(2))] {
                for (name, fmt) in record_programs(layout, RecordScope { gpus, context_split, draft_tp }) {
                    entries.push(cuteafd_loader_hy4::families::hy4_records::exported_entry(&name, fmt));
                }
            }
        }
        // Deduplicate hy4_draft_gather_* shared between 1x and 2x scopes.
        let mut seen = std::collections::BTreeSet::new();
        entries.retain(|e| seen.insert(e["name"].as_str().unwrap().to_owned()));
        assert_eq!(entries.len(), 40);
        std::fs::write(&complete_manifest, serde_json::json!({"programs": entries}).to_string())?;

        // 1. Server refusal matrix matches admission::validate_kv_launch for every format/regime.
        for &fmt in MlaKvLayout::ALL {
            let is_int = fmt.int().is_some();
            for (gpus, setting, resolved, dfly2, tp2_dflash, expected_setting) in [
                (1usize, "auto", AttentionPlacement::Heads, false, false, None),
                (1, "heads", AttentionPlacement::Heads, true, false, None),
                (2, "auto", AttentionPlacement::Context, false, false, None),
                (2, "context", AttentionPlacement::Context, true, true, None),
                (2, "heads", AttentionPlacement::Heads, false, false, None),
                (2, "heads", AttentionPlacement::Heads, true, true, None),
                (2, "heads", AttentionPlacement::Heads, true, false, is_int.then_some("TP2_DFLASH=off")),
                // 2x RTX layers (refused for all formats in serve; names format for int KV!)
                (2, "layers", AttentionPlacement::Layers, false, false, Some("ATTENTION_PLACEMENT=layers")),
                (2, "layers", AttentionPlacement::Layers, true, true, Some("ATTENTION_PLACEMENT=layers")),
                // 2x RTX TP2_DFLASH=off + DFly2 + int KV (still accepted for fp8/bf16!)
                (2, "auto", AttentionPlacement::Context, true, false, is_int.then_some("TP2_DFLASH=off")),
                (2, "context", AttentionPlacement::Context, true, false, is_int.then_some("TP2_DFLASH=off")),
            ] {
                let serve_res = super::validate_serve_kv_launch(
                    fmt, gpus, setting, dfly2, tp2_dflash, 64, &complete_manifest,
                );
                let adm_res = admission::validate_kv_launch(fmt, gpus, resolved, dfly2, tp2_dflash);
                match expected_setting {
                    Some(needle) => {
                        let err = format!("{:#}", serve_res.unwrap_err());
                        assert!(err.contains(needle), "{fmt} {gpus}GPU {setting} dfly2={dfly2} tp2={tp2_dflash}: {err}");
                        if is_int {
                            assert!(err.contains(&format!("MLA_KV_CACHE={fmt}")), "must name format: {err}");
                            assert!(adm_res.is_err(), "admission must agree on integer refusal");
                        }
                    }
                    None => {
                        assert!(serve_res.is_ok(), "{fmt} {gpus}GPU {setting} dfly2={dfly2} tp2={tp2_dflash}: {serve_res:?}");
                        assert!(adm_res.is_ok(), "admission must agree on acceptance");
                    }
                }
            }
        }

        // BMS has no Heads path. Refuse before reading even an empty inventory.
        for &fmt in MlaKvLayout::BMS {
            for dfly2 in [false, true] {
                let err = super::validate_serve_kv_launch(fmt, 2, "heads", dfly2, true, 64, &empty_manifest)
                    .unwrap_err().to_string();
                assert!(err.contains(&format!("BMS MLA_KV_CACHE={fmt}")), "{err}");
                assert!(err.contains("ATTENTION_PLACEMENT=heads"), "{err}");
            }
        }

        // 2. Early require_installed catches missing target OR draft integer programs before startup.
        for &fmt in MlaKvLayout::ALL.iter().filter(|l| l.int().is_some()) {
            let err = format!(
                "{:#}",
                super::validate_serve_kv_launch(fmt, 2, "auto", true, true, 64, &empty_manifest).unwrap_err()
            );
            assert!(err.contains("no Hy4 programs") && err.contains(&format!("hy42_draft_attention_{}", fmt.program_tag())), "{fmt}: {err}");
            // Verify target and DFly2 draft records resolve the exact same integer format.
            let scope_records = record_programs(fmt, RecordScope { gpus: 2, context_split: true, draft_tp: Some(2) });
            assert!(scope_records.contains_key(&format!("hy42_mla_dsa_decode_{}", fmt.program_tag())));
            assert!(scope_records.contains_key(&format!("hy42_draft_attention_{}", fmt.program_tag())));
            assert!(scope_records.contains_key(&format!("hy4_draft_gather_{}", fmt.program_tag())));
            assert!(scope_records.values().all(|&f| f == fmt));
        }
        // BF16 and FP8 never require an installed integer manifest at decode_rows=64.
        for fmt in [MlaKvLayout::Fp8, MlaKvLayout::Bf16] {
            super::validate_serve_kv_launch(fmt, 2, "auto", true, true, 64, &empty_manifest)?;
        }

        // 3. Source-order check: anchored inside `run`'s function body so we locate the actual call
        // site (not the helper declaration), proving early validation runs before tokenizer/CUDA/
        // program loading and both target engine and DFly2 drafter receive `worker_args.kv_format`.
        let source = include_str!("serve.rs").split("#[cfg(test)]").next().unwrap();
        let run_body = source
            .split_once("pub async fn run(")
            .expect("serve.rs must define run")
            .1;
        let validate_pos = run_body.find("validate_serve_kv_launch(").unwrap();
        let encoding_pos = run_body.find("Hy4Encoding::from_snapshot").unwrap();
        let native_pos = run_body.find("NativeLibrary::load").unwrap();
        let measure_pos = run_body.find("RuntimeInventory::measure").unwrap();
        assert!(validate_pos < encoding_pos && encoding_pos < native_pos && native_pos < measure_pos);
        assert!(run_body.contains("worker_args.kv_format"));
        assert!(run_body.contains(".value(\"mla-kv-cache\", args.kv_format.label())"));
        Ok(())
    }

    #[test]
    fn serve_wide_decode_128_refuses_narrow_manifest_and_accepts_complete_m128() -> anyhow::Result<()> {
        use cuteafd_core::MlaKvLayout;
        use cuteafd_loader_hy4::families::hy4::records::record_programs;
        use cuteafd_loader_hy4::families::hy4_records::RecordScope;

        let dir = tempfile::tempdir()?;
        let kv_entry = |name: &str, layout: MlaKvLayout| -> serde_json::Value {
            let bytes = layout.record_bytes();
            let geometry = if name.contains("_gather_") {
                serde_json::json!({"row_bytes": bytes, "page_bytes": layout.page_bytes(cuteafd_core::MLA_ROPE_DIMS, 64)})
            } else {
                serde_json::json!({"kv_cache": layout.kernel_kv_cache(true)})
            };
            serde_json::json!({"name": name, "geometry": geometry})
        };
        let mla_ptrs = ["query", "kv_cache", "page_table", "cache_seqlens", "cu_seqlens_q", "attn", "lse", "scratch"]
            .map(|p| serde_json::json!({"name": p}));
        let wide_manifest = |kv: MlaKvLayout, gpus: usize, context_split: bool, draft_tp: Option<usize>| -> serde_json::Value {
            let prefix = if gpus == 1 { "hy4" } else { "hy42" };
            let heads = (64 / gpus) as u64;
            let records = record_programs(kv, RecordScope { gpus, context_split, draft_tp });
            let mut progs: Vec<serde_json::Value> = records
                .iter()
                .map(|(name, layout)| {
                    if name.starts_with(&format!("{prefix}_mla_dsa_decode_")) {
                        serde_json::json!({
                            "name": name,
                            "capacity_rows": 4096,
                            "pointers": mla_ptrs,
                            "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int64"}, {"type": "int32"}],
                            "scratch_bytes_at_capacity": {"scratch": 33_685_504},
                            "geometry": {"kv_cache": layout.kernel_kv_cache(true), "heads": heads, "max_context": 2048, "num_splits": 8}
                        })
                    } else if name.starts_with(&format!("{prefix}_mla_dsa_partial_")) {
                        serde_json::json!({
                            "name": name,
                            "capacity_rows": 4096,
                            "pointers": mla_ptrs,
                            "scalars": [{"type": "int32"}, {"type": "int64"}, {"type": "int32"}],
                            "scratch_bytes_at_capacity": {"scratch": 33_685_504},
                            "geometry": {"kv_cache": layout.kernel_kv_cache(true), "head_count": 32, "num_splits": 8}
                        })
                    } else {
                        kv_entry(name, *layout)
                    }
                })
                .collect();
            progs.push(serde_json::json!({
                "name": format!("{prefix}_router_m128"),
                "capacity_rows": 128,
                "pointers": [{"name": "x"}, {"name": "w"}, {"name": "logits"}],
                "scalars": [{"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": {"hidden": 6144, "experts": 256, "skinny_max_rows": 128, "exact_row_cap": 128}
            }));
            progs.push(serde_json::json!({
                "name": format!("{prefix}_mla_sink_gate_uv_dsa_m128"),
                "capacity_rows": 128,
                "pointers": [{"name": "attn"}, {"name": "w_uv"}, {"name": "gate"}, {"name": "lse"}, {"name": "sink"}, {"name": "out"}],
                "scalars": [{"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": {"heads": heads, "v_head_dim": 256, "kv_lora_rank": 512, "exact_row_cap": 128}
            }));
            progs.push(serde_json::json!({
                "name": format!("{prefix}_index_topk_decode_m128"),
                "capacity_rows": 128,
                "pointers": [{"name": "q_fp8"}, {"name": "weights"}, {"name": "index_k_cache"}, {"name": "page_table"}, {"name": "cache_lengths"}, {"name": "output_indices"}, {"name": "scratch"}],
                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"scratch": 4_194_304},
                "geometry": {"topk": 2048}
            }));
            if context_split {
                progs.push(serde_json::json!({
                    "name": "hy42_scored_index_topk_decode_m128",
                    "capacity_rows": 128,
                    "pointers": [{"name": "q"}, {"name": "weights"}, {"name": "cache"}, {"name": "table"}, {"name": "lengths"}, {"name": "indices"}, {"name": "scores"}, {"name": "scratch"}],
                    "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}, {"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"scratch": 4_194_304},
                    "geometry": {"topk": 2048}
                }));
            }
            serde_json::json!({"programs": progs})
        };

        for (gpus, context_split, dfly2, tp2_dflash) in [
            (1usize, false, false, false),
            (2, true, true, true),
        ] {
            let prefix = if gpus == 1 { "hy4" } else { "hy42" };
            let draft_tp = dfly2.then_some(if tp2_dflash { 2 } else { 1 });
            for kv in [MlaKvLayout::Bf16, MlaKvLayout::Fp8, MlaKvLayout::I8] {
                // Narrow (m64-only) manifest accepted for decode_rows=64, refused for decode_rows=128.
                let narrow_progs: Vec<_> = record_programs(kv, RecordScope { gpus, context_split, draft_tp })
                    .into_iter()
                    .map(|(n, l)| kv_entry(&n, l))
                    .collect();
                let narrow_path = dir.path().join(format!("narrow-g{gpus}-{}.json", kv.program_tag()));
                std::fs::write(&narrow_path, serde_json::json!({"programs": narrow_progs}).to_string())?;
                super::validate_serve_kv_launch(kv, gpus, "auto", dfly2, tp2_dflash, 64, &narrow_path)?;
                let err = format!(
                    "{:#}",
                    super::validate_serve_kv_launch(kv, gpus, "auto", dfly2, tp2_dflash, 128, &narrow_path)
                        .expect_err(&format!("serve-hy4 must refuse narrow manifest at 128 for gpus={gpus} kv={kv}"))
                );
                assert!(err.contains(&format!("{prefix}_router_m128")), "{err}");

                // Complete wide manifest accepted for decode_rows=128.
                let wide_json = wide_manifest(kv, gpus, context_split, draft_tp);
                let wide_path = dir.path().join(format!("wide-g{gpus}-{}.json", kv.program_tag()));
                std::fs::write(&wide_path, wide_json.to_string())?;
                // Manifest geometry checks are independent of this C32 launch's
                // draft demand; the m128 inventory may support other demand.
                super::validate_serve_kv_launch(kv, gpus, "auto", dfly2, tp2_dflash, 128, &wide_path)?;
                for rows in [32usize, 64, 65, 96, 128] {
                    let rows_arg = rows.to_string();
                    let mut argv = vec!["cuteafd", "serve-hy4", "--snapshot", "/fixture", "--native-lib", "/fixture.so",
                        "--max-sequences", "32", "--decode-rows", &rows_arg,
                        if dfly2 { "--dfly2=true" } else { "--dfly2=false" }];
                    if gpus == 2 { argv.extend(["--split-device", "1"]); }
                    let crate::cli::Commands::ServeHy4(args) = crate::cli::Cli::try_parse_from(argv)?.command
                        else { anyhow::bail!("not serve-hy4") };
                    let planned = cuteafd_loader_plan::plan::resolve_decode_rows("hy4",
                        cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                            requested: Some(rows as u32), concurrency: 32, decode_lanes: 1,
                            rtx_gpus: gpus, draft_length: if dfly2 { None } else { Some(0) },
                        });
                    let served = args.resolved_decode_rows(gpus);
                    if !dfly2 && rows > 64 {
                        let error = planned.expect_err("C32 without a drafter exceeds the verify demand");
                        assert!(matches!(error, cuteafd_loader_plan::plan::PlanError::InvalidOption { .. }));
                        assert!(error.to_string().contains("exceeds boot verify demand 64"), "{error}");
                        assert_eq!(served.expect_err("serve must refuse the same boot demand").to_string(), error.to_string());
                        continue;
                    }
                    let admitted = served?;
                    assert_eq!(admitted, planned? as usize);
                    assert_eq!(admitted, rows);
                    if rows <= 64 {
                        super::validate_serve_kv_launch(kv, gpus, "auto", dfly2, tp2_dflash, admitted, &narrow_path)?;
                    } else {
                        super::validate_serve_kv_launch(kv, gpus, "auto", dfly2, tp2_dflash, admitted, &wide_path)?;
                        let error = super::validate_serve_kv_launch(kv, gpus, "auto", dfly2, tp2_dflash, admitted, &narrow_path)
                            .expect_err("wide admission must refuse a narrow manifest");
                        let expected = format!("{prefix}_router_m128");
                        assert!(format!("{error:#}").contains(&expected), "gpus={gpus} rows={rows}: {error:#}");
                    }
                }

                // Dropping index_topk_decode_m128 (and scored on ContextSplit) refuses 128.
                let mut drop_syms = vec![format!("{prefix}_index_topk_decode_m128")];
                if context_split {
                    drop_syms.push("hy42_scored_index_topk_decode_m128".to_string());
                }
                for sym in drop_syms {
                    let mut stripped = wide_json.clone();
                    stripped["programs"].as_array_mut().unwrap().retain(|e| e["name"].as_str() != Some(sym.as_str()));
                    let path = dir.path().join(format!("strip-{sym}.json"));
                    std::fs::write(&path, stripped.to_string())?;
                    let err = format!(
                        "{:#}",
                        super::validate_serve_kv_launch(kv, gpus, "auto", dfly2, tp2_dflash, 128, &path)
                            .expect_err(&format!("dropping {sym} must refuse serve-hy4 at 128"))
                    );
                    assert!(err.contains(&sym), "{err}");
                }
            }
        }
        Ok(())
    }
}

fn dfly2_report(
    draft_devices: &[i32],
    plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
) -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{self, Kind, Placement};
    let placement = if draft_devices.len() > 1 {
        Placement::Split
    } else {
        Placement::Whole
    };
    report::admitted(Kind::Dfly2, placement, 0, draft_devices, plan)
}

#[cfg(test)]
#[test]
fn dfly2_report_does_not_confuse_target_head_split_with_draft_split() -> Result<()> {
    use crate::shared::draft::report::{
        tests::{owner, plan},
        Kind, Placement, Rank,
    };
    let layout = dfly2_report(&[5], &plan(vec![owner(0, 1024)]))?;
    assert_eq!((layout.kind, layout.placement), (Kind::Dfly2, Some(Placement::Whole)));
    assert_eq!(layout.ranks, [Rank::CudaRank(5)]);
    assert_eq!(layout.lead, Some(Rank::CudaRank(5)));
    assert_eq!(layout.arena_bytes, [1024]);
    Ok(())
}

#[cfg(test)]
#[test]
fn dfly2_report_reports_split_for_two_draft_ranks() -> Result<()> {
    use crate::shared::draft::report::{
        tests::{owner, plan},
        Kind, Placement, Rank,
    };
    let layout = dfly2_report(&[5, 2], &plan(vec![owner(0, 2048), owner(1, 1536)]))?;
    assert_eq!((layout.kind, layout.placement), (Kind::Dfly2, Some(Placement::Split)));
    assert_eq!(layout.ranks, [Rank::CudaRank(5), Rank::CudaRank(2)]);
    assert_eq!(layout.lead, Some(Rank::CudaRank(5)));
    assert_eq!(layout.arena_bytes, [2048, 1536]);
    Ok(())
}
