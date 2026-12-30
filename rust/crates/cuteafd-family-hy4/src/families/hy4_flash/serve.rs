//! Hy4-flash HTTP/request lifecycle (`serve-hy4f`) over the shared scheduler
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
use cuteafd_loader_hy4::{families::hy4_flash::admission, families::hy4_flash::admission::Coordinator, families::hy4_flash::admission::Experts, families::hy4_flash::admission::FactsRequest, families::hy4_flash::second_source, families::hy4_flash::Hy4FlashConfig, placement::families::hy4_flash as hy4_place, placement::families::hy4_flash::AdmittedHy4, placement::families::hy4_flash::Hy4Inputs};
use cuteafd_loader_placement::{placement::planner::ComponentKind, placement::planner::CoordinatorDevices, placement::planner::Lifetime, placement::planner::Location, placement::planner::Operation, placement::planner::PrefillShape, placement::planner::Phase, placement::planner::Receipt, placement::planner::Recipe, placement::planner::ResolvedPlan, placement::ArchContext, placement::AttentionPlacement, placement::Onboard, plan::Checkpoint};
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_hy4::families::hy4_flash::{fitq2::{dense::DenseRows, launch::{Launch, LaunchRequest}}, records::KvFormats};
use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill::{self, Policy, Request}};
use super::fitq2::experts::CardExperts;
use std::{
    collections::BTreeMap,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

fn parse_expert_swap_boundary(
    text: &str,
) -> std::result::Result<cuteafd_core::expert_cache::ExpertSwapBoundary, String> {
    text.parse()
        .map_err(|err: cuteafd_core::expert_cache::ExpertSwapBoundaryError| err.to_string())
}

#[derive(Debug, Clone, clap::Args)]
pub struct ServeArgs {
    /// Bounded rank-local decode/verify CUDA graph replay; false runs decode eagerly and charges no reserve.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Zero-waste `*d_live_rows` bucketed target decode graphs (#648): `on` captures the
    /// target sections once per rung or fails closed; unset/`auto` (unqualified) and `off`
    /// keep exact-row graphs.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    #[command(flatten)]
    pub attention: crate::cli::CoreViewArgs,
    #[arg(long)]
    pub snapshot: PathBuf,
    /// Checkpoint a FITQ 2.0 package takes FP8 Engram tables and an unencoded vision tower from
    /// (default: the pinned one).
    #[arg(long)]
    pub engram_snapshot: Option<PathBuf>,
    /// Original operator vision policy, when the launcher selected a concrete placement.
    #[arg(long, hide = true)]
    pub requested_vision: Option<cuteafd_loader_plan::plan::MediaMode>,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: PathBuf,
    /// `EXL3_PREFILL`: what a FITQ 2.0 package prefills with (`auto`: INT8 on the cards and on Sparks when the package ships INT8 programs).
    #[arg(long = "exl3-prefill", env = "CUTEAFD_EXL3_PREFILL", default_value = "auto")]
    pub exl3_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    /// `EXL3_DECODE`: what decode and verify steps of a FITQ 2.0 package run in (`auto`: INT8 in the
    /// dense core and in the experts, each where the launch and the build have it, else 16 bits).
    #[arg(long = "exl3-decode", env = "CUTEAFD_EXL3_DECODE", default_value = "auto")]
    pub exl3_decode: cuteafd_loader_placement::plan::fitq_decode::Request,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    #[arg(long)]
    pub split_device: Option<i32>,
    #[arg(long, env = "CUTEAFD_ATTENTION_PLACEMENT", default_value = "auto",
          value_parser = ["auto", "heads", "layers", "context"])]
    pub attention_placement: String,
    #[arg(long, value_delimiter = ',')]
    pub peers: Vec<SocketAddr>,
    /// Internal launcher-only Spark ranks (HOST:PORT,...) serving Remote Engram FP8 tables.
    /// Allowed with empty `--peers` (table-only Sparks, preserving bundled `dfly2` defaults) or
    /// identically equal in order to `--peers` (hybrid Sparks).
    #[arg(long, value_delimiter = ',', hide = true)]
    pub engram_peers: Vec<SocketAddr>,
    /// Where to place the 4 Engram tables (BF16 ones stay local): auto (Spark RemoteArena when Sparks fit), local
    /// (coordinator mmap), or spark (require Spark RemoteArena).
    #[arg(long, value_enum, default_value_t = crate::shared::cli::EngramPlacementArg::Auto)]
    pub engram_placement: crate::shared::cli::EngramPlacementArg,
    /// Warm mapped local Engram tables into host page cache in the background after readiness.
    #[arg(long, default_value_t = false)]
    pub engram_warm: bool,
    #[arg(long)]
    pub pool_tokens: Option<u64>,
    /// `MLA_KV_CACHE`: the DSA layers' MLA records (`content[:rope]`, default `i8`).
    #[arg(long = "mla-kv-cache", default_value = "i8", value_parser = cuteafd_core::MlaKvLayout::parse_hy4_flash)]
    pub kv_format: MlaKvLayout,
    /// `SWA_KV_CACHE`: the SWA-512 rings' latent (`bf16`, `i8`, or `fp8` with FP8 MLA records), with
    /// the MLA records' RoPE key. Absent, the rings store the MLA record.
    #[arg(long = "swa-kv-cache")]
    pub swa_format: Option<cuteafd_core::KvPrecision>,
    #[arg(long = "max-context-tokens", value_parser = crate::shared::context::parse_tokens::<usize>)]
    pub max_context: Option<usize>,
    #[arg(long, default_value = "auto")]
    pub rtx_expert_layers: cuteafd_loader_placement::placement::OnboardSetting,
    /// Partial-layer expert cache swap boundary (`#1520` / `#1572`): `off` (default, v10 whole-layer
    /// placement), `static` (balanced static partial startup fill overlapped with masked Spark
    /// decode waves; prefill stays unmasked on Sparks), or `on` (step-boundary lossless online
    /// expert swapping over `#1518` pull; speculative drafting is supported under Step 4 Option C3
    /// per-step lossless pinned-map invariance). Unknown values fail closed.
    #[arg(long, env = "EXPERT_SWAP_BOUNDARY", default_value = "off", value_parser = parse_expert_swap_boundary)]
    pub expert_swap_boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    /// Diagnostic test-only byte cap on the `EXPERT_SWAP_BOUNDARY=static|on` partial expert cache arena.
    #[arg(long, hide = true, env = "CUTEAFD_EXPERT_STATIC_BUDGET_BYTES")]
    pub expert_static_budget_bytes: Option<u64>,
    /// Diagnostic test-only JSON map (`{"<layer_id>": [<expert_id>, ...]}`) supplying a per-layer
    /// expert preference permutation for `EXPERT_SWAP_BOUNDARY=static|on`.
    #[arg(long, hide = true, env = "CUTEAFD_EXPERT_STATIC_RANKING_JSON")]
    pub expert_static_ranking_json: Option<PathBuf>,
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
    /// `exact` prefills each request alone, keeping the configured prefill waves.
    #[arg(long, value_enum, default_value = "unrestricted")]
    pub prefill_packing: crate::shared::prefill_packing::PackingMode,
    /// Optional explicit path to `exl3-hy4f-k45-mul1/rtx-tp{1,2}` package directory.
    #[arg(long)]
    pub expert_package: Option<PathBuf>,
    /// Run bundled DFly2; auto enables it for Spark-free serving when present.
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
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set,
        num_args = 0..=1, default_missing_value = "true", require_equals = true)]
    pub expert_usage: bool,
    #[arg(skip)]
    pub expert_usage_reader: cuteafd_core::expert_usage::Reader,
}

impl ServeArgs {
    fn resolved_peers(&self) -> cuteafd_bench::context::ResolvedSettings {
        let csv = |peers: &[SocketAddr]| peers.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
        cuteafd_bench::context::ResolvedSettings::default()
            .value("peers", csv(&self.peers))
            .value("engram-peers", csv(&self.engram_peers))
    }

    /// The DSA and SWA records this launch stores; refused here before anything is loaded.
    fn kv_formats(&self) -> Result<KvFormats> { KvFormats::launch(self.kv_format, self.swa_format) }

    /// Validate KV record pair and attention placement together before any checkpoint or GPU work.
    pub fn validate_kv_and_placement(&self) -> Result<(KvFormats, &'static str, AttentionPlacement)> {
        let formats = self.kv_formats()?;
        let gpus = if self.split_device.is_some() { 2 } else { 1 };
        let (resolved_attention, attention_placement) =
            resolve_attention_placement(gpus, self.attention_placement.as_str())?;
        formats.check_attention_placement(gpus, attention_placement)?;
        Ok((formats, resolved_attention, attention_placement))
    }

    /// Validate KV records against resolved drafter / `TP2_DFLASH` regime before startup.
    pub fn validate_kv_draft_regime(&self, formats: KvFormats, gpus: usize) -> Result<()> {
        formats.check_tp2_dflash(gpus, self.dfly2 == Some(true), self.tp2_dflash)
    }

    /// Validate `EXPERT_SWAP_BOUNDARY` and diagnostic overrides fail-closed before any checkpoint or GPU work.
    pub fn validate_expert_swap_boundary(&self) -> Result<()> {
        use cuteafd_loader_hy4::families::hy4_flash::fitq2::routed::SPARK_WORLDS;
        use cuteafd_loader_placement::placement::OnboardSetting;

        if self.expert_swap_boundary.is_enabled() {
            let mode = self.expert_swap_boundary;
            ensure!(
                self.split_device.is_none(),
                "Hy4-flash EXPERT_SWAP_BOUNDARY={mode} supports 1 coordinator GPU (drop --split-device)"
            );
            ensure!(
                !self.peers.is_empty() && SPARK_WORLDS.contains(&self.peers.len()),
                "Hy4-flash EXPERT_SWAP_BOUNDARY={mode} requires Spark --peers ({SPARK_WORLDS:?}), got {}",
                self.peers.len()
            );
            ensure!(
                !matches!(self.rtx_expert_layers, OnboardSetting::All),
                "Hy4-flash EXPERT_SWAP_BOUNDARY={mode} requires at least one Spark-backed remote layer (drop --rtx-expert-layers all)"
            );
        } else {
            ensure!(
                self.expert_static_budget_bytes.is_none() && self.expert_static_ranking_json.is_none(),
                "--expert-static-budget-bytes and --expert-static-ranking-json require EXPERT_SWAP_BOUNDARY=static or on"
            );
        }
        Ok(())
    }

    /// Optional diagnostic per-layer expert preference permutation loaded from JSON when configured.
    pub fn load_expert_static_ranking(&self) -> Result<Option<BTreeMap<usize, Vec<usize>>>> {
        let Some(path) = &self.expert_static_ranking_json else {
            return Ok(None);
        };
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading --expert-static-ranking-json {}", path.display()))?;
        let parsed: BTreeMap<String, Vec<usize>> = serde_json::from_str(&raw)
            .with_context(|| format!("parsing --expert-static-ranking-json {}", path.display()))?;
        let mut out = BTreeMap::new();
        for (k, v) in parsed {
            let layer_id: usize = k
                .parse()
                .with_context(|| format!("invalid layer key {k:?} in {}", path.display()))?;
            if out.insert(layer_id, v).is_some() {
                anyhow::bail!(
                    "duplicate numeric layer id {layer_id} (key {k:?}) in --expert-static-ranking-json {}",
                    path.display()
                );
            }
        }
        Ok(Some(out))
    }

    fn resolved_decode_rows(&self, gpus: usize) -> Result<usize> {
        Ok(cuteafd_loader_plan::plan::resolve_decode_rows(
            "hy4_flash",
            cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                requested: self.decode_rows.as_option(),
                concurrency: self.max_sequences as u64,
                decode_lanes: 1,
                rtx_gpus: gpus,
                draft_length: if self.dfly2.unwrap_or(false) {
                    self.draft_length.draft_length.map(u32::try_from).transpose()?
                } else { Some(0) },
            },
        )? as usize)
    }

    pub(super) fn prefill(&self) -> Result<cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan> {
        use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
        Ok(prefill_shape(
            self.peers.len(),
            cuteafd_loader_plan::plan::Family::prefill_limits(&cuteafd_loader_hy4::plan::families::hy4_flash::HY4_FLASH),
            PrefillOverrides {
                unit_rows: self.prefill_rows.map(|rows| rows as u64),
                waves: self.prefill_waves.map(u64::from),
                span_rows: None,
                reserve_rows: None,
            },
        )?)
    }
}

fn resolve_expert_package(
    native_lib: &Path,
    explicit: Option<&Path>,
    gpus: usize,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
) -> Result<PathBuf> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }
    let exl3 = catalog.exl3().context("Hy4-flash checkpoint has no EXL3 routed expert catalog")?;
    let base = native_lib.parent().context("Hy4 native library directory absent")?;
    Ok(base.join("exl3").join(exl3.package_name("hy4f")).join(format!("rtx-tp{gpus}")))
}

pub(super) fn validate_serve_manifest(
    formats: KvFormats,
    gpus: usize,
    attention_placement: AttentionPlacement,
    dfly2: bool,
    tp2_dflash: bool,
    decode_rows: usize,
    manifest: &Path,
) -> Result<()> {
    let context_split = gpus == 2 && attention_placement == AttentionPlacement::Context;
    let draft_tp = dfly2.then_some(if tp2_dflash { 2 } else { 1 });
    let records = cuteafd_loader_hy4::families::hy4_flash::records::record_programs_for_rows(
        formats,
        cuteafd_loader_hy4::families::hy4_records::RecordScope {
            gpus,
            context_split,
            draft_tp,
        },
        decode_rows,
    );
    cuteafd_loader_hy4::families::hy4_records::require_installed("Hy4-flash", Some(manifest), &records)
        .with_context(|| format!("Hy4-flash {} / {} records need their programs", formats.dsa, formats.swa))?;
    if decode_rows > 64 {
        ensure!(
            !formats.dsa.is_bms(),
            "{}",
            cuteafd_core::BmsError::DecodeRows(decode_rows)
        );
        cuteafd_loader_hy4::families::hy4_records::require_hy4_flash_wide_decode_installed(
            manifest,
            gpus,
            formats,
            context_split,
            draft_tp,
            decode_rows,
            &[],
        )
        .with_context(|| format!("Hy4-flash DECODE_ROWS={decode_rows} requires installed m128 programs"))?;
    }
    Ok(())
}

pub(super) fn resolve_attention_placement(gpus: usize, setting: &str) -> Result<(&'static str, AttentionPlacement)> {
    match (gpus, setting) {
        (1, "auto" | "heads") => Ok(("whole", AttentionPlacement::Heads)),
        (1, other) => anyhow::bail!(
            "Hy4-flash single-GPU serving does not support ATTENTION_PLACEMENT={other}; use auto or heads"
        ),
        (2, "auto" | "context") => Ok(("context", AttentionPlacement::Context)),
        (2, "heads") => Ok(("heads", AttentionPlacement::Heads)),
        (2, other) => anyhow::bail!(
            "Hy4-flash 2-GPU serving does not support ATTENTION_PLACEMENT={other}; use auto/context (ContextSplit default) or explicit heads"
        ),
        _ => anyhow::bail!("Hy4-flash supports 1 or 2 coordinator GPUs, got {gpus}"),
    }
}

fn pending_code_allowance(
    sample: &cuteafd_loader_placement::placement::RuntimeSample,
    rank: usize,
    split: bool,
) -> u64 {
    let arch = ArchContext::for_device(&sample.arch, sample.total_bytes);
    let code = cuteafd_loader_placement::placement::inventory::loaded_code_allowance(
        "hy4_flash",
        "exl3",
        split,
        rank as u8,
        arch,
        None,
    );
    let pending = code.pending(sample.context_bytes, arch.context_bytes);
    tracing::info!(
        device = sample.device,
        family = "hy4_flash",
        loaded_code_bytes = code.bytes,
        untracked_bytes = sample.context_bytes,
        basis = ?code.basis,
        pending_bytes = pending,
        "Hy4-flash loaded code reserved beside admission"
    );
    pending
}

/// The graph census Hy4-flash admission charged (#648): bucketed only where the installed
/// manifest proves the launch geometry's live twins ([`cuteafd_loader_hy4::families::hy4_common`]).
pub fn flash_buckets_charged(args: &ServeArgs, gpus: usize, decode_rows: usize) -> Result<bool> {
    Ok(cuteafd_loader_hy4::families::hy4_common::buckets_charged(
        args.decode_graph_buckets.into(),
        cuteafd_loader_hy4::serving_capacity::hy4_graphs::BUCKETS_QUALIFIED,
        args.decode_graphs,
        decode_rows as u32,
        args.kv_format.is_bms(),
        cuteafd_loader_hy4::families::hy4_common::live_twins_proof(
            Some(&args.manifest), ["hy4f", "hy4f2"][usize::from(gpus == 2)]).is_ok(),
    ))
}

/// Select the second checkpoint of a FITQ 2.0 package and log what comes from it. Also returns why images are
/// off, if neither checkpoint has a tower. Both follow the operator's vision policy, as the plan did: the
/// launcher's `--vision off` may only mean that the plan found no tower.
fn select_source(args: &ServeArgs, view: cuteafd_loader_placement::plan::checkpoint::CheckpointView)
    -> Result<(cuteafd_loader_placement::plan::checkpoint::CheckpointView, Option<&'static str>)> {
    let vision = args.requested_vision.unwrap_or(args.media.vision);
    let view = second_source::with_source(view, args.engram_snapshot.as_deref(), vision)?;
    if let Some(source) = view.companion() {
        tracing::info!(checkpoint = %view.snapshot().display(), engram_source = source.label(),
            vision_tower = ?second_source::tower(&view)?, "Hy4-flash FP8 Engram tables come from a second checkpoint");
        cuteafd_bench::context::set_resolved("engram-source", &source.label());
    }
    let (_, no_vision) = second_source::vision_mode(&view, vision)?;
    if let Some(reason) = no_vision { tracing::warn!("VISION=auto serves text only: {reason}"); }
    Ok((view, no_vision))
}

/// The checkpoint that must push `view`'s tower on its own: a mounted package may take its tower from SparkNest.
fn tower_pushed_alone(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView) -> Result<Option<&std::path::Path>> {
    use crate::shared::experts::rtx::push::PushPolicy;
    let tower = second_source::tower_snapshot(view)?;
    Ok((PushPolicy::for_snapshot(view.snapshot())? == PushPolicy::Mount
        && PushPolicy::for_snapshot(tower)? == PushPolicy::Required).then_some(tower))
}

/// Charge that push. It ends before the target loads, so only what it takes beyond the target's `mount` staging counts.
fn charge_tower_push(vision: Option<&mut cuteafd_loader_plan::placement::still_encoder::StillEncoder>,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView, gpus: usize, mount: u64) -> Result<()> {
    let (Some(vision), Some(tower)) = (vision, tower_pushed_alone(view)?) else { return Ok(()) };
    let spec = crate::shared::vision::TowerSpec::from_snapshot(tower, vision.inventory.max_output_rows)?;
    vision.load_host = crate::shared::experts::rtx::push::alone_host_bytes(gpus, spec.push_host_staging()?)?.saturating_sub(mount);
    Ok(())
}

/// What the coordinator sends every Spark: FP8 K32 rows in batches of up to `rows`, for programs of the capacities
/// `exports`.
pub(super) fn spark_model(
    exports: &[u32],
    rows: usize,
    decode_rows: usize,
    prefill_rows: u64,
    prefill_waves: u64,
) -> Result<cuteafd_transport::worker_selection::ModelAdmission> {
    use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress};
    let executions = cuteafd_loader_plan::plan::spark_executions::admit_family(
        "hy4_flash",
        exports,
        Some(decode_rows as u32),
        prefill_rows,
        prefill_waves,
    )?;
    cuteafd_transport::worker_selection::ModelAdmission::for_clients(
        ExpertGeometry::HY4_FLASH,
        SparkEndpoint {
            ring_depth: None,
            capacity: u32::try_from(rows)?,
            ingress: SparkIngress::Fp8K32,
            partial_reply_bytes: None,
        },
        crate::shared::placement::spark_rings(cuteafd_transport::TcpTransportConfig::default().max_frame_bytes)?,
        1,
        executions,
    )
}

fn publish_provenance(
    args: &ServeArgs,
    runtime: &RuntimeInventory,
    admitted: &AdmittedHy4,
    attention: &str,
    decode_rows: usize,
) -> Result<()> {
    use sha2::{Digest, Sha256};
    let hash = |path: &Path| -> Result<String> {
        let mut file = std::fs::File::open(path)?;
        let mut digest = Sha256::new();
        std::io::copy(&mut file, &mut digest)?;
        Ok(format!("{:x}", digest.finalize()))
    };
    let graph_layout = cuteafd_loader_hy4::serving_capacity::hy4_graphs::Hy4GraphLayout::resolve(
        runtime.gpus.len(),
        args.peers.len(),
    );
    let buckets_charged = flash_buckets_charged(args, runtime.gpus.len(), decode_rows)?;
    let graph_policies: Vec<_> = (0..runtime.gpus.len())
        .map(|gpu| {
            cuteafd_loader_hy4::serving_capacity::hy4_graphs::reserve_policy_for_rows(
                graph_layout,
                runtime.gpus.len(),
                gpu,
                args.dfly2 == Some(true) && args.tp2_dflash,
                decode_rows as u32,
                args.decode_graphs,
                buckets_charged,
            )
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_reconciliation_provenance": {
            "schema_version": 1,
            "family": "hy4_flash",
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
            "swa_kv_cache": format!("{:?}", args.kv_formats()?.swa),
            "decode_graphs": args.decode_graphs && graph_layout.is_some(),
            "graph_basis": {
                "basis": "bytes",
                "layout": format!("{graph_layout:?}"),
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
pub(super) fn retained_owner(id: &str) -> bool {
    id.starts_with("hy4_flash.cache.")
        || id.starts_with("hy4_flash.scratch.")
        || id.starts_with("hy4_flash.wave.")
        || id.starts_with("hy4_flash.head.")
        || id.starts_with("hy4_flash.target.")
        || id.starts_with("hy4_flash.peer.")
        || id.starts_with("hy4_flash.context_exchange.")
        || id.starts_with("hy4_flash.context_staging.")
        || id.starts_with("hy4_flash.bms.")
        || id.starts_with("expert-usage.gpu")
        || (id.starts_with("hy4_flash/dfly2/") && !id.starts_with("hy4_flash/dfly2/gpu"))
        // `#1572` partial/online expert cache owners: `bitsets`, `split_*`, and `lane_meta_stage`
        // reconcile directly from `PartialExpertCache::inventory`; `pull_area` and `pull_words`
        // live inside `pull_attach::attach` (verified on attach and omitted on static fallback).
        || (id.starts_with("hy4_flash.expert_cache.")
            && !id.ends_with(".pull_area")
            && !id.ends_with(".pull_words"))
}

/// Reconcile every retained target weight arena and request/scratch/cache backing
/// recorded by `Hy4Engine::inventory` against the solved `Hy4Inputs` admission plan.
pub(super) fn reconcile_runtime_inventory(
    plan: &ResolvedPlan,
    inputs: &Hy4Inputs,
    weight_receipts: &[Receipt],
    retained_receipts: &[Receipt],
) -> Result<()> {
    // 1. Target weight arenas: exactly one physical backing per coordinator GPU, matching bytes & location.
    let mut target_backings = 0usize;
    let mut draft_backings = 0usize;
    for receipt in weight_receipts.iter().filter(|r| r.allocation.view.is_none()) {
        let actual = &receipt.allocation;
        let drafter = actual.id.starts_with("hy4_flash/dfly2/gpu");
        if drafter || actual.id.starts_with("hy4_flash/target/gpu") {
            let planned = plan
                .facts
                .allocations
                .iter()
                .find(|owner| owner.view.is_none() && owner.id == actual.id)
                .with_context(|| format!("Hy4-flash target arena backing not admitted: {}", actual.id))?;
            ensure!(
                actual.bytes == planned.bytes && actual.location == planned.location,
                "Hy4-flash target arena backing {} differs: actual {} != admitted {}",
                actual.id,
                actual.bytes,
                planned.bytes
            );
            if drafter { draft_backings += 1; } else { target_backings += 1; }
        }
    }
    ensure!(
        target_backings == inputs.gpus,
        "Hy4-flash target arena backing count {target_backings} != {} GPUs",
        inputs.gpus
    );

    let expected_draft_backings = inputs.draft.as_ref().map_or(0, |d| d.tp);
    ensure!(
        draft_backings == expected_draft_backings,
        "Hy4-flash drafter arena backing count {draft_backings} != {expected_draft_backings}"
    );

    // 2. Retained device backings: cache, packed rank scratch, packed wave scratches, head workspace, native scratch.
    let contract = inputs.prepare(&plan.request)?;
    let planned: BTreeMap<&str, &cuteafd_loader_placement::placement::planner::Allocation> = plan
        .facts
        .allocations
        .iter()
        .filter(|a| a.view.is_none() && retained_owner(&a.id) && a.lifetime.contains(Phase::Ready, contract.phase_order))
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
            "Hy4-flash duplicate retained backing receipt {canonical}"
        );
    }

    ensure!(
        actual.len() == planned.len(),
        "Hy4-flash retained owner count differs: missing {:?}, extra {:?}",
        planned.keys().filter(|id| !actual.contains_key(**id)).collect::<Vec<_>>(),
        actual.keys().filter(|id| !planned.contains_key(id.as_str())).collect::<Vec<_>>()
    );

    let pages = plan.pool_tokens.div_ceil(plan.pool_page_rows);
    for (id, receipt) in actual {
        let owner = planned
            .get(id.as_str())
            .with_context(|| format!("Hy4-flash unadmitted retained owner {id}"))?;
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
            .with_context(|| format!("Hy4-flash retained owner {id} missing contract curve"))?;
        ensure!(
            curves.iter().all(|other| *other == *curve),
            "Hy4-flash retained owner {id} has ambiguous curves"
        );
        let piece = curve
            .0
            .iter()
            .find(|piece| (piece.first..=piece.last).contains(&pages))
            .with_context(|| format!("Hy4-flash retained owner {id} curve does not cover {pages} pages"))?;
        let payload = pages
            .checked_sub(piece.first)
            .and_then(|p| piece.bytes_per_page.checked_mul(p))
            .and_then(|b| piece.bytes_at_first.checked_add(b))
            .context("Hy4-flash retained owner payload overflow")?;
        ensure!(
            piece.backings == 1
                && receipt.address != 0
                && receipt.allocation.bytes == payload
                && receipt.allocation.location == owner.location
                && curve.at(pages)? == owner.bytes,
            "Hy4-flash retained owner {id} differs from admission: actual {}, requested {payload}, charged {}",
            receipt.allocation.bytes,
            owner.bytes
        );
    }
    Ok(())
}

/// What `EXL3_DECODE=auto` comes to for this launch: the core in INT8, and the experts where the launch and the build can.
/// A planned fallback reaches the server as `core:int8,rtx:exact` or `exact`, with the plan's reason. That is `auto`'s
/// own answer; without a reason, 16 bits were asked for by name.
fn decode_default(launch: &Launch) -> Result<fitq_decode::Decode> {
    if launch.decode.fallback_reason().is_some() { return Ok(launch.decode.decode); }
    let routed = launch.bank.auto_decode(&launch.view, launch.dense.rows.decode)?;
    Ok(fitq_decode::Decode { core: Policy::Int8, routed })
}

/// Only the final placement tells us whether the cards' checked expert programs actually run.
/// Older EXL3 checkpoints have no FITQ launch and run at 16 bits in both phases.
fn publish_activations(launch: Option<&Launch>, requested: Request, rtx: bool, sparks: bool) -> Result<()> {
    let core = launch.map_or(Policy::Exact, |l| l.dense.modes.prefill);
    let card = launch.map_or(Policy::Exact, |l| l.bank.programs.prefill);
    let spark = launch.map_or(Policy::Exact, |l| l.bank.spark_prefill);
    let (prefill, default) = fitq_prefill::reported(requested, |request| {
        let Some(launch) = launch else { return Ok(vec![]) };
        let auto = request != requested;
        let mut parts = vec![("core", if auto { request.fitq_core() } else { core })];
        if rtx {
            let policy = if auto && requested.routed() == Request::Exact {
                launch.bank.auto_card_prefill(&launch.view, launch.dense.rows.decode)?
            } else { card };
            parts.push(("rtx", policy));
        }
        if sparks {
            let policy = if auto && requested.routed() == Request::Exact {
                launch.bank.auto_spark_prefill(&launch.view, launch.dense.rows.decode)?
            } else { spark };
            parts.push(("sparks", policy));
        }
        Ok(parts)
    })?;
    cuteafd_bench::context::set_resolved_with_default("exl3-prefill", &prefill, &default);
    let decode = launch.map_or(fitq_decode::Decode::EXACT, |l| l.decode.decode);
    let default = launch.map_or(Ok(fitq_decode::Decode::EXACT), decode_default)?;
    cuteafd_bench::context::set_resolved_with_default("exl3-decode", &decode.to_string(), &default.to_string());

    let core = if core.is_int8() { "INT8 (all rows)" } else { "A16" };
    let experts = |active: bool, policy: Policy| {
        if !active { "unused".to_owned() }
        else { format!("{} prefill programs, {} decode programs", policy, decode.routed) }
    };
    let rtx_experts = experts(rtx, card);
    let spark_experts = experts(sparks, spark);
    if let Some(missing) = launch.filter(|_| rtx).and_then(|l| l.bank.missing_card_a8.as_deref()) {
        tracing::warn!(%requested, %prefill, core, %rtx_experts, %spark_experts, missing = %missing.display(),
            "EXL3 prefill: auto fell back to 16-bit RTX experts because the build lacks INT8 programs");
    } else {
        tracing::info!(%requested, %prefill, core, %rtx_experts, %spark_experts, "EXL3 prefill");
    }
    Ok(())
}

pub async fn run(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    ensure!(cuteafd_loader_placement::formats::mul1_prefill::qualification_precision()?.is_none(),
        "Hy4 MUL1 prefill qualification is restricted to the golden runners");
    cuteafd_core::concurrency::validate("hy4_flash", args.max_sequences as u64)?;
    ensure!(
        args.token_io.embed_placement == EmbedPlacement::Gpu && args.token_io.token_select == SelectPlacement::Device,
        "Hy4-flash serving requires GPU embedding and device token selection"
    );
    args.prefix.check_kv_tier(
        crate::shared::prefix::FamilyPrefixCapabilities::for_family("hy4_flash"),
        "hy4_flash",
        "Hy4-flash",
    )?;
    let kv_tier_mode = args.prefix.kv_tier.into_mode();
    if kv_tier_mode.uses_spark() {
        ensure!(
            !args.peers.is_empty(),
            "Hy4-flash KV_TIER={} requires at least one Spark peer (--peers) (#1521)",
            kv_tier_mode.label()
        );
    }
    let validated_engram = super::engram::validate_engram_cli(&args)?;
    args.validate_expert_swap_boundary()?;
    let gpus = if args.split_device.is_some() { 2 } else { 1 };
    let (formats, resolved_attention, attention_placement) = args.validate_kv_and_placement()?;
    args.resolved_decode_rows(gpus)?;
    // Resolve after the early decode-width and attention checks, but before admission.
    if args.dfly2.is_none() && args.peers.is_empty() {
        let view = args.attention.selected_view.clone().map(Ok)
            .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
        args.dfly2 = Some(cuteafd_loader_hy4::families::hy4_flash::Hy4DflyConfig::bundled(&view.config()?));
        args.attention.selected_view = Some(view);
    }
    if !args.tp2_dflash_explicit {
        args.tp2_dflash = args.dfly2 == Some(true) && gpus == 2;
    }
    ensure!(
        !args.tp2_dflash || (args.dfly2 == Some(true) && gpus == 2),
        "Hy4-flash --tp2-dflash requires --dfly2 and --split-device"
    );
    args.validate_kv_draft_regime(formats, gpus)?;
    args.validate_expert_swap_boundary()?;
    let decode_rows = args.resolved_decode_rows(gpus)?;
    validate_serve_manifest(
        formats,
        gpus,
        attention_placement,
        args.dfly2 == Some(true),
        args.tp2_dflash,
        decode_rows,
        &args.manifest,
    )?;
    args.prefix.resolve_entries(args.max_sequences);
    let encoding = ModelEncoding::Hy4Flash(Arc::new(Hy4Encoding::from_snapshot(&args.snapshot)?));
    let eos = encoding.eos_token_ids();
    ensure!(!eos.is_empty(), "Hy4-flash checkpoint resolved empty EOS set");
    let model = args
        .model_id
        .clone()
        .or_else(|| cuteafd_api::openai::snapshot_model_id(&args.snapshot))
        .context("Hy4-flash snapshot without HF identity requires --model-id")?;
    let expert_usage = args.expert_usage_reader.configure(args.expert_usage, false).map_err(anyhow::Error::msg)?;
    let mut profile = ModelProfile::new(model, encoding);
    profile.expert_usage = args.expert_usage_reader.clone();
    let api = args.api.load()?;
    let (queue, mut receive) = tokio::sync::mpsc::channel::<NativeRequest>(
        cuteafd_core::concurrency::queue_depth(args.max_sequences as u64) as usize,
    );
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let worker_stats = stats.clone();
    // The loaded tower's preparer and health, or why there is none to load.
    type Vision = (Option<Arc<cuteafd_api::openai::media::MediaPreparer>>, Option<Arc<std::sync::atomic::AtomicBool>>,
        Option<&'static str>);
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<(usize, Vision)>>();
    let mut worker_args = args.clone();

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
            let (view, no_vision) = select_source(&worker_args, view)?;
            crate::cli::publish_core_view(&view);
            let checkpoint = Checkpoint::open_view(&view)?;
            let cfg = Hy4FlashConfig::from_hf(&checkpoint.config)?;
            cfg.release_geometry()?;
            cuteafd_bench::context::set_family("hy4_flash");
            if let Err(prev) = cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::HY4_FLASH) {
                ensure!(
                    prev == cuteafd_core::ExpertGeometry::HY4_FLASH,
                    "Hy4-flash process geometry already fixed to {prev:?}"
                );
            }

            let model = cuteafd_loader_hy4::plan::families::hy4_flash::Model::open(&checkpoint)?;
            if worker_args.expert_swap_boundary.is_enabled() {
                ensure!(
                    model.fitq2.is_some(),
                    "Hy4-flash EXPERT_SWAP_BOUNDARY={} requires a FITQ 2.0 checkpoint (EXL3 / non-FITQ2 checkpoints are unsupported)",
                    worker_args.expert_swap_boundary
                );
            }
            let catalog = model.fitq2.is_none().then(|| cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(
                &view, cuteafd_loader_hy4::FAMILIES)).transpose()?;
            if model.fitq2.is_none() {
                worker_args.exl3_decode.check_checkpoint(&checkpoint.snapshot, "hy4_flash", None)?;
            }
            let replies = cuteafd_core::spark_reply::requested();
            let routed_layers = cfg.routed_layers();
            let onboard_req = worker_args.rtx_expert_layers.resolve(routed_layers.len());
            if let Onboard::Layers(n) = onboard_req {
                ensure!(
                    n <= routed_layers.len(),
                    "Hy4-flash RTX_EXPERT_LAYERS={n} exceeds {} routed layers",
                    routed_layers.len()
                );
                if worker_args.expert_swap_boundary.is_enabled() {
                    ensure!(
                        n < routed_layers.len(),
                        "Hy4-flash EXPERT_SWAP_BOUNDARY={} requires at least one Spark-backed remote layer (RTX_EXPERT_LAYERS={n} pins all {})",
                        worker_args.expert_swap_boundary,
                        routed_layers.len()
                    );
                }
            }

            // The programs of a FITQ 2.0 package, checked before anything is loaded.
            let open = |args: &ServeArgs, unit_rows: u64| model.fitq2.clone().map(|catalog| {
                ensure!(args.expert_package.is_none(),
                    "--expert-package names one EXL3 layout; a FITQ 2.0 package takes its programs from beside --manifest");
                Launch::open(&checkpoint, catalog, &LaunchRequest {
                    programs: &args.manifest,
                    gpus,
                    attention: attention_placement,
                    sparks: args.peers.len(),
                    rows: DenseRows { prefill: usize::try_from(unit_rows)?, decode: decode_rows },
                    prefill: args.exl3_prefill,
                    decode: args.exl3_decode,
                    buckets: args.decode_graph_buckets.into(),
                    prefill_reply: replies.prefill(false),
                })
            }).transpose();
            // As in the planner's local pass, keep table peers but recompute prefill and the entire bank
            // without expert peers. A direct server launch need not have gone through the planner.
            let local = |args: &mut ServeArgs| {
                args.engram_peers.clone_from(&validated_engram.engram_peers);
                args.peers.clear();
            };
            if model.fitq2.is_some() && onboard_req == Onboard::Layers(routed_layers.len()) {
                ensure!(
                    !kv_tier_mode.uses_spark(),
                    "Hy4-flash KV_TIER={} cannot run with RTX_EXPERT_LAYERS=all because all-onboarded FITQ 2.0 launches drop Spark peers (#1521)",
                    kv_tier_mode.label()
                );
                local(&mut worker_args);
            }
            let mut prefill = worker_args.prefill()?;
            let mut launch = open(&worker_args, prefill.unit_rows)?;
            let cards_only = match &launch {
                Some(launch) => launch.bank.cards_only_reason(onboard_req, routed_layers.len())?,
                None => None,
            };
            if let Some(why) = &cards_only {
                ensure!(
                    !worker_args.expert_swap_boundary.is_enabled(),
                    "Hy4-flash EXPERT_SWAP_BOUNDARY={} requires Spark expert programs: {why}",
                    worker_args.expert_swap_boundary
                );
                ensure!(
                    !kv_tier_mode.uses_spark(),
                    "Hy4-flash KV_TIER={} requires Spark peers, but Spark launch fell back to cards-only: {why} (#1521)",
                    kv_tier_mode.label()
                );
                tracing::warn!("{why}");
                local(&mut worker_args);
                prefill = worker_args.prefill()?;
                launch = open(&worker_args, prefill.unit_rows)?;
            }
            cuteafd_bench::context::ResolvedSettings::prefill(prefill)
                .value("decode-rows", decode_rows)
                .value("dfly2", worker_args.dfly2 == Some(true))
                .value("attention-placement", resolved_attention)
                .value("tp2-dflash", if worker_args.tp2_dflash { "on" } else { "off" })
                .publish();
            if let Some(launch) = &launch { launch.decode.log(worker_args.exl3_decode); }
            let experts = match (&launch, &catalog) {
                (Some(launch), _) => Experts::Fitq2(launch),
                (None, Some(catalog)) => Experts::Exl3(catalog),
                (None, None) => anyhow::bail!("Hy4-flash checkpoint has no routed experts"),
            };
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
                    "Hy4-flash TP2 requires bidirectional GPU-to-GPU peer access between devices {} and {}",
                    device_ids[0],
                    device_ids[1]
                );
            }
            let devices: Vec<Device<'_>> = device_ids.iter().map(|&id| Device { library: &library, id }).collect();
            let unit_rows = usize::try_from(prefill.unit_rows)?;
            let capacity_rows = unit_rows.max(decode_rows);
            let prefill_waves = usize::try_from(prefill.waves)?;

            // Load coordinator AOT programs inside the pre-weight sample window so their
            // module bytes are measured once and never double-charged.
            let context_split = attention_placement == AttentionPlacement::Context;
            let formats = worker_args.kv_formats()?;
            let parts = cuteafd_loader_hy4::placement::families::hy4_flash::target_parts(gpus, attention_placement);
            let mut preloaded_programs: Vec<Hy4Programs<'_>> = Vec::with_capacity(gpus);
            let pre = RuntimeInventory::measure(&library, &device_ids, InventoryPhase::PreWeight, |_| {
                preloaded_programs.push(Hy4Programs::load(&programs, parts, formats, context_split, decode_rows)?);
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
            let host = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
            let host_cache_bytes = match worker_args.prefix.host_cache_bytes {
                HostBudget::Auto => None,
                HostBudget::Bytes(bytes) => Some(bytes),
            };
            let shape = PrefillShape { rows: prefill.unit_rows, waves: prefill.waves };
            let resident_weight_limit = Some(crate::shared::memory::budget::resident_weight_limit());

            // Shared contract admission: identical `Hy4Inputs::admit` solver as `cuteafd plan --layout`.
            let facts_req = FactsRequest {
                bf16_target_head: crate::shared::target_head::TargetHead::configured().blas_head(true),
                checkpoint: &checkpoint,
                experts,
                cfg: &cfg,
                model_core: &model.core,
                dfly2: worker_args.dfly2 == Some(true),
                tp2_dflash: worker_args.tp2_dflash,
                kv_format: formats.dsa,
                swa_format: formats.swa,
                manifest_path: Some(&worker_args.manifest),
                coordinator: Coordinator::Measured { samples, loaded_code },
                attention: attention_placement,
                spark_ranks: worker_args.peers.len(),
                spark_bytes: spark_bytes.clone(),
                prefill: shape,
                decode_rows: u32::try_from(decode_rows)?,
                context_tokens: worker_args.max_context.unwrap_or(0) as u64,
                pool_tokens: worker_args.pool_tokens,
                target_pool_tokens: None,
                sequences: worker_args.max_sequences as u64,
                host,
                host_cache_bytes,
                prefix_entries: worker_args.prefix.prefix_cache_entries as u64,
                prefix_min_tokens: Some(worker_args.prefix.prefix_cache_min_tokens as u64),
                prefix_mark_budget: worker_args.prefix.prefix_cache_mark_mib as u64 * (1 << 20),
                prefix_slots: None,
                replies,
                decode_graphs: worker_args.decode_graphs, decode_graph_buckets: worker_args.decode_graph_buckets.into(),
                expert_usage,
                resident_weight_limit,
                vision: worker_args.media.vision,
                vision_replicas: worker_args.media.vision_replicas,
                media_cache_bytes: worker_args.media.media_cache_bytes,
                kv_tier: worker_args.prefix.kv_tier.into_plan_mode(),
            };
            let explain_admission = |error: anyhow::Error| match &cards_only {
                Some(why) => error.context(why.clone()),
                None => error,
            };
            let mut inputs = admission::gather(&facts_req)
                .map_err(|refused| explain_admission(anyhow::anyhow!("{}: {}", refused.what, refused.how)))?;
            let mount = inputs.mount_owners().iter().map(|owner| owner.bytes).sum();
            charge_tower_push(inputs.vision.as_mut(), &view, gpus, mount)?;
            let solve_req = hy4_place::request(
                inputs.context,
                worker_args.pool_tokens,
                onboard_req,
                shape,
                Operation::Serving,
                inputs.resident_weight_limit,
                replies,
            );
            let spark_solve_req = solve_req.clone();
            let explicit_host_budget = matches!(
                worker_args.prefix.host_cache_bytes,
                crate::shared::prefix::budget::HostBudget::Bytes(_)
            );
            let swap = if worker_args.expert_swap_boundary.is_enabled() {
                admission::ExpertSwapOptions {
                    boundary: worker_args.expert_swap_boundary,
                    budget_bytes: worker_args.expert_static_budget_bytes,
                    ranking: worker_args.load_expert_static_ranking()?,
                }
            } else {
                admission::ExpertSwapOptions::default()
            };
            if let Some(why) = inputs.unloadable() { tracing::warn!("{why}"); }
            let base_inputs = inputs;
            let admit_hy4 = |refined: cuteafd_loader_hy4::placement::families::hy4_flash::Hy4Inputs| -> Result<(
                cuteafd_loader_hy4::placement::families::hy4_flash::Hy4Inputs,
                AdmittedHy4,
            )> {
                let mut inputs = base_inputs.clone();
                inputs.kv_tier_host = refined.kv_tier_host;
                inputs.host_prefix.quota_bytes = refined.host_prefix.quota_bytes;
                if swap.boundary.is_enabled() {
                    admission::admit_with_boundary(
                        experts,
                        inputs,
                        onboard_req,
                        worker_args.pool_tokens,
                        replies,
                        &swap,
                    )
                    .map_err(explain_admission)
                } else {
                    let solve_req = solve_req.clone();
                    let admitted = inputs.admit(solve_req).map_err(|error| match onboard_req {
                        Onboard::Layers(n) => anyhow::anyhow!(
                            "Hy4-flash RTX_EXPERT_LAYERS={n} refused by shared admission: {error}"
                        ),
                        Onboard::Auto => anyhow::anyhow!("Hy4-flash shared admission refused: {error}"),
                    }).map_err(explain_admission)?;
                    Ok((inputs, admitted))
                }
            };
            let (inputs, admitted) = admit_hy4(base_inputs.clone())?;

            // KV-first Spark admission (`SPARK_ADMISSION_ORDER`): finalize `#1519` Spark KV-tier
            // vaults and exact host mark-vault admission BEFORE evaluating Spark Remote Engram or
            // publishing `ServingOwners`, so presolve capacity never drifts from admitted bytes/chunks.
            let (inputs, admitted, spark_kv_plan) = admission::finalize_kv_tier_host_with_readmit(
                inputs,
                admitted,
                kv_tier_mode.into_plan_mode(),
                explicit_host_budget,
                None,
                admit_hy4,
            )?;

            let engram_mode = worker_args.engram_placement.into_mode();
            let engram_needs_sparks = !cfg.engram_layers.is_empty()
                && !validated_engram.engram_peers.is_empty()
                && engram_mode != cuteafd_core::remote_arena::EngramPlacementMode::Local
                && !(engram_mode == cuteafd_core::remote_arena::EngramPlacementMode::Auto
                    && worker_args.engram_warm);
            let (mut engram_leftovers, engram_sessions, engram_probe_err) = if !engram_needs_sparks {
                (None, None, None)
            } else if !worker_args.peers.is_empty() {
                (
                    Some(super::engram::spark_leftovers_from_solved(
                        &admitted.solved,
                        worker_args.peers.len(),
                    )),
                    None,
                    None,
                )
            } else {
                match super::engram::probe_spark_leftovers(&validated_engram.engram_peers) {
                    Ok((leftovers, sessions)) => (Some(leftovers), Some(sessions), None),
                    Err(err) => (None, None, Some(format!("{err:#}"))),
                }
            };
            if let (Some(kv_plan), Some(leftovers)) = (&spark_kv_plan, &mut engram_leftovers) {
                let kv_deduct = kv_plan
                    .per_rank_arena_bytes
                    .saturating_add(kv_plan.per_rank_registration_bytes)
                    .saturating_add(cuteafd_loader_plan::plan::layout::SPARK_KV_TIER_EXPORT_RING_RESERVE_BYTES);
                for leftover in leftovers.iter_mut() {
                    *leftover = leftover.saturating_sub(kv_deduct);
                }
            }
            let mut engram_plan = super::engram::resolve_runtime_engram_plan(
                &worker_args,
                &checkpoint,
                &cfg,
                gpus,
                engram_leftovers.as_deref(),
                engram_sessions,
                engram_probe_err.as_deref(),
            )?;

            let (mut inputs, mut admitted, local_backup) = if engram_plan.is_spark() {
                let upgraded = admission::upgrade_spark_engram_with_kv_tier(
                    experts,
                    &base_inputs,
                    &inputs,
                    &admitted,
                    spark_solve_req.clone(),
                    onboard_req,
                    worker_args.pool_tokens,
                    replies,
                    &swap,
                    kv_tier_mode.into_plan_mode(),
                    explicit_host_budget,
                    None,
                );
                match upgraded {
                    Ok((spark_inputs, spark_admitted, _)) => {
                        (spark_inputs, spark_admitted, Some((inputs, admitted)))
                    }
                    Err(error) => match engram_plan.requested {
                        cuteafd_core::remote_arena::EngramPlacementMode::Auto => {
                            engram_plan.demote_auto_to_local(format!("{error:#}"));
                            (inputs, admitted, None)
                        }
                        cuteafd_core::remote_arena::EngramPlacementMode::Spark => {
                            return Err(error.context(
                                "ENGRAM_PLACEMENT=spark refused by coordinator host admission",
                            ));
                        }
                        cuteafd_core::remote_arena::EngramPlacementMode::Local => {
                            (inputs, admitted, None)
                        }
                    },
                }
            } else {
                (inputs, admitted, None)
            };

            let onboard_count = admitted.onboard;
            let onboarded_layers = routed_layers[..onboard_count].to_vec();
            let spark_layers = routed_layers[onboard_count..].to_vec();

            // The cards' experts, checked against their programs and the admitted memory.
            let check_cards = |admitted: &AdmittedHy4, layers: &[usize]| -> Result<Vec<CardExperts>> {
                let Some(launch) = &launch else { return Ok(Vec::new()) };
                let budgets = (0..gpus).map(|gpu| Ok(usize::try_from(admitted.solved.budgets[gpu].available()?)?))
                    .collect::<Result<Vec<_>>>()?;
                if let Some(cache) = &admitted.partial_expert_cache {
                    let card = super::fitq2::experts::check_card_partial(
                        &launch.view, &launch.bank, cache, device_ids[0], budgets[0],
                    )?;
                    Ok(vec![card])
                } else {
                    super::fitq2::experts::check_cards(&launch.view, &launch.catalog, &launch.bank, layers, &device_ids, &budgets)
                }
            };
            let mut card_experts = check_cards(&admitted, &onboarded_layers)?;
            let checked_layers = onboarded_layers.len();
            let checked_partial = admitted.partial_expert_cache.is_some();

            // Admit and bootstrap Spark workers for non-onboarded routed layers and/or Spark
            // Remote Engram BEFORE logging final host/device budgets or allocating GPU / THP
            // buffers, so pre-commit `auto` `DeclinedAndReleased` cleanly reconciles `(inputs,
            // admitted)` back to non-THP local + 0 scratch.
            let mut engram_outcome =
                crate::shared::remote_arena_session::SparkEngramAttachOutcome::Inactive;
            let need_spark_experts = !worker_args.peers.is_empty() && !spark_layers.is_empty();
            let engram_active = engram_plan.is_spark();
            let tcp = cuteafd_transport::TcpTransportConfig::default();
            if need_spark_experts || engram_active {
                use crate::shared::placement::SparkAdmission;
                use cuteafd_core::ExpertGeometry;
                use cuteafd_loader_placement::placement::SparkWorkingSet;

                let admission_peers: &[SocketAddr] = if need_spark_experts {
                    &worker_args.peers
                } else {
                    &engram_plan.engram_peers
                };
                let working = SparkWorkingSet {
                    rtx_layers: onboarded_layers.clone(),
                    spark_layers: spark_layers.clone(),
                    spark_ranks: admission_peers.len(),
                    prefill_lanes: hy4_place::LANES,
                };
                use cuteafd_loader_plan::plan::spark_executions::SparkBackend;
                let model_adm = spark_model(
                    &match (&launch, &catalog) {
                        (Some(launch), _) => launch.bank.spark_exports()?,
                        (None, Some(catalog)) => SparkBackend::for_catalog(catalog)?.exports(),
                        (None, None) => anyhow::bail!("Hy4-flash checkpoint has no routed experts"),
                    },
                    capacity_rows,
                    decode_rows,
                    prefill.unit_rows,
                    prefill.waves,
                )?;
                let census = catalog.as_ref().filter(|_| need_spark_experts
                    && tracing::enabled!(target: "cuteafd::spark_memory", tracing::Level::INFO)
                    && std::env::var("CUTEAFD_GRAPH_CENSUS").is_ok_and(|v| v == "1"))
                    .map(|catalog| (catalog, model_adm.clone()));
                let mut admission = match &launch {
                    Some(launch) => {
                        let available = if working.spark_layers.is_empty() {
                            engram_leftovers.as_deref().context("missing Spark Engram budgets")?
                        } else {
                            spark_bytes.as_slice()
                        };
                        let budgets = available.iter().map(|&bytes| Ok(usize::try_from(bytes)?)).collect::<Result<Vec<_>>>()?;
                        let loading: Vec<u64> = if working.spark_layers.is_empty() { Vec::new() } else {
                            inputs.spark[onboard_count].iter().map(|charge| charge.load.clone())
                                .collect::<Result<_, _>>().map_err(anyhow::Error::msg)?
                        };
                        super::fitq2::experts::admit_sparks(&view, &launch.catalog, &launch.bank, &working, model_adm, &budgets, &loading)?
                    }
                    None => SparkAdmission::plan_view(
                        &view,
                        ExpertGeometry::HY4_FLASH,
                        catalog.as_ref(),
                        &working,
                        admission_peers.len(),
                        model_adm,
                    )?,
                };
                if let Some(sessions) = engram_plan.engram_sessions.as_deref() {
                    ensure!(
                        sessions.len() == admission_peers.len(),
                        "Hy4-flash probed Spark session count ({}) differs from peer count ({})",
                        sessions.len(),
                        admission_peers.len()
                    );
                    admission = admission.with_expected_worker_sessions(sessions.to_vec())?;
                }
                if engram_active {
                    let coord_plan = engram_plan
                        .coordinator_plan
                        .take()
                        .context("active Hy4-flash Spark Engram plan missing coordinator push plan")?;
                    admission = admission.with_remote_engram(coord_plan)?;
                }
                let pending = admission.start(admission_peers)?;
                if engram_active {
                    engram_outcome = super::engram::complete_spark_engram_admission(
                        Arc::clone(&library),
                        admission_peers,
                        pending,
                    );
                } else {
                    let completed = pending.wait_with_engram_admission()?;
                    super::engram::ensure_inactive_spark_engram_admission(
                        admission_peers,
                        completed,
                    )?;
                }
                if let Some((catalog, model)) = census {
                    if let Err(error) = crate::families::hy4_common::spark_census::log_flash(
                        catalog, &working, &model, &inputs.spark, admission_peers,
                    ) {
                        tracing::warn!(target: "cuteafd::spark_memory", %error,
                            "Hy4 Flash serving Spark admission census unavailable");
                    }
                }
            }

            let engram_session = super::engram::resolve_live_engram_outcome(
                &mut engram_plan,
                &mut inputs,
                &mut admitted,
                local_backup,
                engram_outcome,
            )?;
            let effective_engram_warm = worker_args.engram_warm && engram_session.is_none();
            let spark_kv_plan = if kv_tier_mode.uses_spark() {
                let components = inputs
                    .spark_kv_components()
                    .map_err(|e| anyhow::anyhow!("Hy4-flash Spark KV-tier component layout failed: {e}"))?;
                let plan = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
                    &admitted.solved,
                    worker_args.peers.len(),
                    cuteafd_loader_hy4::families::hy4_flash::execution::PAGE_ROWS as u16,
                    &components,
                    None,
                )?;
                let expected_host = inputs.exact_kv_tier_host_plan(
                    kv_tier_mode.into_plan_mode(),
                    explicit_host_budget,
                    plan.runtime_capacity_units()?,
                )?;
                ensure!(
                    inputs.kv_tier_host == expected_host,
                    "Hy4-flash KV_TIER={} admitted host vault plan ({:?}) drifted from finalized Spark capacity ({:?})",
                    kv_tier_mode.label(),
                    inputs.kv_tier_host,
                    expected_host
                );
                Some(plan)
            } else {
                None
            };

            cuteafd_loader_placement::placement::reserve::log_plan(&admitted.solved, "hy4_flash");
            if let Some(warning) =
                cuteafd_loader_hy4::families::hy4_flash::fitq2::routed::expert_swap_unqualified_warning(
                    worker_args.expert_swap_boundary,
                    worker_args.peers.len(),
                    inputs.draft.is_some(),
                )
            {
                warning.emit();
            }
            publish_provenance(&worker_args, &pre, &admitted, resolved_attention, decode_rows)?;
            let sampled_free: Vec<u64> = pre.gpus.iter().map(|g| g.free_bytes).collect();
            pre.record("hy4_flash", &sampled_free);
            cuteafd_bench::context::ResolvedSettings::placement(&admitted.placement).publish();

            let onboard_count = admitted.onboard;
            let onboarded_layers = routed_layers[..onboard_count].to_vec();
            if onboarded_layers.len() != checked_layers
                || admitted.partial_expert_cache.is_some() != checked_partial
                || (engram_active && engram_session.is_none())
            {
                card_experts = check_cards(&admitted, &onboarded_layers)?;
            }
            let rtx_experts_active = onboard_count > 0 || admitted.partial_expert_cache.is_some();
            publish_activations(
                launch.as_ref(),
                worker_args.exl3_prefill,
                rtx_experts_active,
                onboard_count < routed_layers.len(),
            )?;
            let pool_tokens = admitted.solved.pool_tokens;
            let chosen_pages = usize::try_from(pool_tokens / admitted.solved.pool_page_rows)?;
            let served_context = usize::try_from(admitted.solved.served_context())?;
            let admitted_context = usize::try_from(inputs.context.maximum)?;
            let mark_slots = inputs.prefix_mark_slots;
            let host_quota = inputs.raw_host_quota_bytes;

            // The bundled ViT owner starts on its admitted device before the target
            // load, so its deferred arena lands in the same dense push group.
            let vision_placement = inputs.vision.as_ref().and_then(|vision| vision.admitted(&admitted.solved));
            let mut media = load_still_vision(
                &worker_args.media,
                &view,
                &worker_args.native_lib,
                &library,
                &device_ids,
                vision_placement,
                inputs.vision.as_ref().map_or(0, |vision| vision.media_cache),
            )?;
            let mut media_push = std::mem::take(&mut media.push);
            if let Some(tower) = tower_pushed_alone(&view)?.filter(|_| !media_push.is_empty()) {
                crate::shared::experts::rtx::push::load_alone_with_media(tower, &devices, std::mem::take(&mut media_push), || Ok(()))?;
            }
            library.cuda_set_device(worker_args.device)?;

            // Use the same ordered reduction on singleton decode and multi-row verify.
            use crate::shared::experts::rtx::push::PushPolicy;
            let mut pushed = None;
            let required = launch.as_ref().map(|l| PushPolicy::for_snapshot(l.view.snapshot())).transpose()?;
            let onboarded: Vec<Option<Exl3Tp2<'_>>> = if let Some(launch) = launch.as_ref().filter(|_| required == Some(PushPolicy::Required)) {
                let (experts, arenas) = super::fitq2::push::cards(&devices, launch, &inputs.targets, card_experts,
                    inputs.target_mount_load.fitq2_lanes)?;
                pushed = Some(arenas);
                experts
            } else if let (Some(launch), Some(cache)) = (&launch, &admitted.partial_expert_cache) {
                let checked = card_experts
                    .into_iter()
                    .next()
                    .context("Hy4-flash partial expert cache missing checked GPU 0 experts")?;
                let lane = super::fitq2::experts::mount_card_partial(
                    devices[0],
                    &launch.view,
                    &launch.bank,
                    checked,
                    cache.workspace_rows,
                )?;
                vec![Some(lane)]
            } else if onboarded_layers.is_empty() {
                (0..gpus).map(|_| None).collect()
            } else if let Some(launch) = &launch {
                super::fitq2::experts::mount_cards(&devices, &launch.view, &launch.bank, card_experts)?
            } else {
                let catalog = catalog.as_ref().context("Hy4-flash checkpoint has no routed experts")?;
                let expert_pkg = resolve_expert_package(
                    &worker_args.native_lib,
                    worker_args.expert_package.as_deref(),
                    gpus,
                    catalog,
                )?;
                let avail: Vec<usize> = (0..gpus)
                    .map(|gpu| Ok(usize::try_from(admitted.solved.budgets[gpu].available()?)?))
                    .collect::<Result<_>>()?;
                if gpus == 1 {
                    let w = Exl3Tp2::load_whole_weights(
                        devices[0],
                        catalog,
                        &expert_pkg,
                        onboarded_layers.clone(),
                        capacity_rows,
                        avail[0],
                        RtxSelectionPolicy::CanonicalDecode,
                    )?;
                    vec![Some(w.execution()?)]
                } else {
                    let [w0, w1] = Exl3Tp2::load_pair_weights(
                        [devices[0], devices[1]],
                        catalog,
                        cuteafd_core::ExpertGeometry::HY4_FLASH,
                        [expert_pkg.as_path(), expert_pkg.as_path()],
                        onboarded_layers.clone(),
                        capacity_rows,
                        [avail[0], avail[1]],
                        RtxSelectionPolicy::CanonicalDecode, crate::shared::experts::exl3::execution::Exl3Prefill::A16,
                    )?;
                    vec![Some(w0.execution()?), Some(w1.execution()?)]
                }
            };

            let partial_cache = if let Some(cache) = &admitted.partial_expert_cache {
                let lane = onboarded
                    .first()
                    .and_then(Option::as_ref)
                    .context("Hy4-flash partial expert cache requires mounted RTX expert lane on GPU 0")?;
                let weights_owner = lane.immutable_weights();
                Some(super::partial_cache::PartialExpertCache::new(
                    &library,
                    devices[0],
                    &cfg,
                    decode_rows,
                    cache,
                    &worker_args.peers,
                    |layer_id| {
                        use crate::shared::experts::rtx::RtxExpertLayer as _;
                        lane.fitq2_swap_target(layer_id)
                    },
                    vec![Box::new(weights_owner)],
                )?)
            } else {
                None
            };

            // Open SparkLink strictly from routed-expert peers (`--peers`) when routed layers
            // actually live on Sparks (never for table-only `--engram-peers`). Attach masked-route
            // staging and optional `#1520` Step 3 route observer BEFORE bootstrap.
            let spark_link = if need_spark_experts {
                use crate::shared::spark_intake::SparkLink;
                use cuteafd_transport::{
                    expert::{SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
                    ExpertV2Dtype, SparkSessionShape,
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
                if partial_cache.is_some() {
                    link.enable_masked_routes()?;
                }
                if let Some(observer) = partial_cache
                    .as_ref()
                    .and_then(super::partial_cache::PartialExpertCache::observer)
                {
                    link.set_route_observer(observer)?;
                }
                let mut session = SparkSessionShape::new(
                    u32::try_from(capacity_rows)?,
                    u32::try_from(cfg.routed_expert_hidden)?,
                    u32::try_from(cfg.topk)?,
                    ExpertV2Dtype::Fp8E4m3Ue8m0K32,
                )?;
                session.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                devices[0].run(|| link.bootstrap(&session))?;
                if launch.is_some() {
                    if let Some(warning) = cuteafd_core::tp_units::fitq_unqualified_spark_world_warning(
                        "hy4_flash",
                        cuteafd_core::ExpertGeometry::HY4_FLASH.intermediate as usize,
                        worker_args.peers.len(),
                    ) {
                        warning.emit();
                    }
                }
                Some(link)
            } else {
                None
            };

            let draft_peer_rows = inputs
                .draft
                .as_ref()
                .filter(|d| d.tp == 2)
                .map_or(0, |d| d.draft_rows());
            let mut engine = Hy4Engine::new_serving_with_engram_and_dmabuf(
                &devices,
                &programs,
                Some(preloaded_programs),
                &checkpoint,
                cfg.clone(),
                formats,
                super::execution::EnginePlacement::Serving(attention_placement),
                unit_rows,
                decode_rows,
                prefill_waves,
                chosen_pages,
                worker_args.max_sequences,
                served_context,
                admitted_context,
                mark_slots,
                false,
                onboarded,
                draft_peer_rows,
                media_push,
                engram_session,
                effective_engram_warm,
                inputs.target_prefill.as_ref(),
                launch.as_ref().map(|launch| &launch.dense),
                pushed,
                inputs.dmabuf_kv,
            )?;
            let drafts = if let Some(layout) = inputs.draft.clone() {
                let config = cuteafd_loader_hy4::families::hy4_flash::Hy4DflyConfig::from_hf(&checkpoint.config, &cfg)?
                    .context("admitted DFly2 config is missing")?;
                let depth = config.num_speculative_tokens;
                let draft_tp = layout.tp;
                let drafter = super::draft::Drafter::new(
                    &devices[..draft_tp],
                    &programs,
                    &checkpoint,
                    &cfg,
                    config,
                    layout,
                    formats.dsa,
                    worker_args.max_sequences,
                    decode_rows,
                )?;
                let draft_devices = drafter.owner_devices();
                crate::shared::draft::report::publish(dfly2_report(&draft_devices, &admitted.solved)?);
                engine.attach_drafter(drafter)?;
                scheduler::Drafts::Neural { depth }
            } else { scheduler::Drafts::None };
            if let Some(link) = spark_link {
                engine.attach_spark(link, onboarded_layers.clone());
            }
            if let Some(partial) = partial_cache {
                engine.attach_partial_cache(partial)?;
            }
            engine.configure_l2_prefetch(&worker_args.l2)?;
            engine.configure_expert_usage(inputs.expert_usage.as_ref(), worker_args.expert_usage_reader.clone())?;
            let graph_layout = cuteafd_loader_hy4::serving_capacity::hy4_graphs::Hy4GraphLayout::resolve(
                gpus,
                worker_args.peers.len(),
            );
            engine.configure_graphs(graph_layout, worker_args.decode_graphs,
                flash_buckets_charged(&worker_args, gpus, decode_rows)?)?;
            engine.configure_live_buckets(worker_args.decode_graph_buckets, &programs)?;

            // Register and reconcile every retained target arena, cache, scratch, wave, and head owner.
            let coord_devices = CoordinatorDevices::new(&device_ids)?;
            let mut weights_inv = Inventory::new(
                coord_devices,
                "hy4_flash_weights",
                Lifetime::RESIDENT,
                Category::Weights,
                "Hy4-flash target weights",
            );
            let mut retained_inv = Inventory::new(
                coord_devices,
                "retained",
                Lifetime::TARGET,
                Category::Workspace,
                "Hy4-flash retained owners",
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
                .then(|| worker_args.prefix.host_config_for(family.layout(), served_context, host_quota))
                .transpose()?;

            worker_args.resolved_peers()
                .value("expert-usage", expert_usage)
                .value("max-context-tokens", served_context)
                .value("pool-tokens", pool_tokens)
                .value("rtx-expert-layers", onboarded_layers.len())
                .value("prefill-rows", unit_rows)
                .value("prefill-waves", prefill.waves)
                .value("speculator", if worker_args.dfly2 == Some(true) { "dfly2" } else { "off" })
                .publish();

            let logits_device = engine.logits_device_id();
            let mut backend = Hy4Backend::new(engine, served_context, unit_rows,
                worker_args.prefill_packing, host, &worker_args.snapshot, media.preparer.is_some())?;
            if let Some(spark_kv_plan) = spark_kv_plan {
                let planned_host_vault = inputs.kv_tier_host.with_context(|| format!(
                    "Hy4-flash KV_TIER={} missing finalized admitted host vault plan",
                    kv_tier_mode.label()
                ))?;
                backend = backend.with_spark_kv_tier(
                    crate::shared::prefix::SparkKvTierSpec {
                        library: Arc::clone(&library),
                        peers: worker_args.peers.clone(),
                        per_rank_arena_bytes: usize::try_from(spark_kv_plan.per_rank_arena_bytes)?,
                        gpu_ids: device_ids.clone(),
                        shared_ctx: None,
                        timeout: std::time::Duration::from_secs(30),
                    },
                    format!("{}xRTX+{}xSpark", device_ids.len(), worker_args.peers.len()),
                    host_quota,
                    Some(planned_host_vault),
                );
            } else if kv_tier_mode.is_enabled() {
                let planned_host_vault = inputs.kv_tier_host.with_context(|| format!(
                    "Hy4-flash KV_TIER={} missing finalized admitted host vault plan",
                    kv_tier_mode.label()
                ))?;
                backend = backend.with_planned_kv_tier_host(planned_host_vault);
            }
            let mut image = media.preparer.clone();
            let mut health = media.encoder.health_handle();
            backend.enable_expert_usage();
            let mut media_admission = cuteafd_engine::media::MediaAdmission::new(
                cuteafd_engine::media::EmbeddingCache::new(media.cache_bytes),
                media.encoder,
                worker_args.max_sequences,
            );
            library.cuda_set_device(logits_device)?;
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
                    RuntimeInventory::measure(&library, &device_ids, InventoryPhase::PostLoad, |_| Ok(()))?
                        .record("hy4_flash-serving-loaded", &[]);
                    if let Some(ready) = ready.take() {
                        let _ = ready.send(Ok((served_context, (image.take(), health.take(), no_vision))));
                    }
                    Ok(())
                },
            )
        })();
        crate::shared::serve::forward_initialization(
            result,
            ready.is_some(),
            "Hy4-flash initialization failed",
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

    let (context, (image, health, no_vision)) = ready_rx
        .await
        .context("Hy4-flash worker exited before readiness")??;
    // Vision is advertised only once the tower owner reported ready.
    let profile = match image {
        Some(image) => {
            let mut profile = profile.with_grouped_vision(image);
            profile.vision_health = health;
            profile
        }
        None => profile.without_vision(no_vision),
    };
    let limits = args.prefix.reserve.limits(context)?;
    let snapshot = args.snapshot.clone();
    let hub = crate::shared::console::hub(args.console.console_text, || {
        Ok(crate::shared::console::Layout::new(
            "hy4_flash",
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
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "hy4_flash") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "hy4_flash").await?;
    Ok(())
}

/// Route Hy4-flash still-tower startup: companion `Tower::Source` loads from the
/// companion snapshot via `Ready::load`, while `Tower::Checkpoint` (including native
/// packed FITQ 2.0 `fq6` `vit.*`, #1619) and `Tower::Missing` load from `&view` via
/// `Ready::load_view`.
#[allow(clippy::too_many_arguments)]
fn load_still_vision(
    options: &crate::shared::vision::still::Options,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    native_lib: &Path,
    library: &cuteafd_ffi::NativeLibrary,
    devices: &[i32],
    placement: Option<cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
    cache_bytes: u64,
) -> Result<crate::shared::vision::still::Ready> {
    if second_source::tower(view)? == second_source::Tower::Source {
        crate::shared::vision::still::Ready::load(
            options,
            second_source::tower_snapshot(view)?,
            native_lib,
            library,
            devices,
            placement,
            cuteafd_loader_io::media::ImageFamily::Hy4Flash,
            cache_bytes,
        )
    } else {
        crate::shared::vision::still::Ready::load_view(
            options,
            view,
            native_lib,
            library,
            devices,
            placement,
            cuteafd_loader_io::media::ImageFamily::Hy4Flash,
            cache_bytes,
        )
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    #[test]
    fn a_plan_without_a_tower_keeps_the_reason_for_images() -> anyhow::Result<()> {
        use cuteafd_loader_hy4::families::hy4_flash::second_source::{test_fixture::{package, source, Vit}, NO_TOWER};
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
        let (dir, tables) = (tempfile::tempdir()?, tempfile::tempdir()?);
        package(dir.path(), Vit::Encoded);
        source(tables.path(), &[]);
        let reason = |vision: &[&str]| -> anyhow::Result<Option<&'static str>> {
            let argv = ["cuteafd", "serve-hy4f", "--snapshot", dir.path().to_str().unwrap(), "--native-lib", "/not-opened.so",
                "--engram-snapshot", tables.path().to_str().unwrap()];
            let crate::cli::Commands::ServeHy4f(mut args) = crate::cli::Cli::try_parse_from(argv.iter().chain(vision))?.command
                else { anyhow::bail!("not serve-hy4f") };
            // The launcher passes the planned mode.
            args.media.vision = cuteafd_loader_plan::plan::MediaMode::Off;
            Ok(super::select_source(&args, CheckpointView::select(dir.path(), CoreView::Original)?)?.1)
        };
        assert_eq!(reason(&["--requested-vision", "auto"])?, Some(NO_TOWER));
        assert_eq!(reason(&["--requested-vision", "off"])?, None);
        assert_eq!(reason(&[])?, None);
        Ok(())
    }

    /// Package and tower may lie in different places. Only a mounted package leaves the tower's push to a group of its own.
    #[test]
    fn a_mounted_package_pushes_a_sparknest_tower_alone() -> anyhow::Result<()> {
        use crate::shared::placement::fitq2_fixture::mark_namespace;
        use cuteafd_loader_hy4::families::hy4_flash::second_source::{test_fixture::{package, source, tower_shapes, Vit}, with_source};
        use cuteafd_loader_placement::{media::still_tower::StillTowerInventory, plan::checkpoint::{CheckpointView, CoreView}};
        use cuteafd_loader_plan::{placement::still_encoder::StillEncoder, plan::{encoder::{EncoderGpuBudget, EncoderHardware}, MediaMode}};
        use crate::shared::experts::rtx::push::ring_bytes;
        use super::Checkpoint;
        for (vit, package_pushed, source_pushed) in [(Vit::Encoded, false, false), (Vit::Encoded, false, true),
            (Vit::Encoded, true, false), (Vit::Encoded, true, true), (Vit::Plain, false, true)] {
            let (dir, tables) = (tempfile::tempdir()?, tempfile::tempdir()?);
            package(dir.path(), vit);
            source(tables.path(), &tower_shapes());
            if package_pushed { mark_namespace(dir.path())?; }
            if source_pushed { mark_namespace(tables.path())?; }
            let view = with_source(CheckpointView::select(dir.path(), CoreView::Original)?, Some(tables.path()),
                MediaMode::Auto)?;
            let alone = matches!(vit, Vit::Encoded) && !package_pushed && source_pushed;
            assert_eq!(super::tower_pushed_alone(&view)?, alone.then_some(tables.path()));

            let checkpoint = Checkpoint::open_view(&view)?;
            let rows = cuteafd_loader_io::media::vision_contracts::hy4_flash::MAX_MERGED_ROWS;
            let hardware = EncoderHardware { v41: false, sparks: vec![],
                gpus: vec![EncoderGpuBudget { free_bytes: u64::MAX, kv_target_bytes: 0 }; 2] };
            let mut vision = StillEncoder::new(StillTowerInventory::from_checkpoint(&checkpoint, rows)?, MediaMode::Auto, 1, &hardware, 0)?;
            let push = 2 * ring_bytes()? as u64;
            for (mount, at_least) in [(0, push), (push - 5, 5), (u64::MAX, 0)] {
                super::charge_tower_push(Some(&mut vision), &view, 2, mount)?;
                assert!(if alone && at_least > 0 { vision.load_host >= at_least } else { vision.load_host == 0 },
                    "{} beside {mount}", vision.load_host);
            }
            super::charge_tower_push(None, &view, 2, 0)?;
        }
        Ok(())
    }

    #[test]
    fn native_fq6_hy4_flash_view_matches_still_tower_admission_and_routes_checkpoint_vs_source() -> anyhow::Result<()> {
        use cuteafd_loader_hy4::families::hy4_flash::second_source::{
            self,
            test_fixture::{package, source, tower_shapes, unrounded, Vit},
        };
        use cuteafd_loader_placement::media::still_tower::StillTowerInventory;
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
        use cuteafd_loader_plan::plan::encoder::{EncoderKind, EncoderPlacement};

        let write_processor_config = |dir: &std::path::Path| -> anyhow::Result<()> {
            let expected = cuteafd_loader_io::media::ProcessorConfig::for_family(
                cuteafd_loader_io::media::ImageFamily::Hy4Flash,
            );
            let doc = serde_json::json!({
                "image_processor": {
                    "image_processor_type": "HYV4VLImageProcessor",
                    "patch_size": 16,
                    "merge_size": 2,
                    "temporal_patch_size": 1,
                    "spatial_patch_size": 1,
                    "image_mean": expected.mean,
                    "image_std": expected.std,
                    "min_pixels": expected.min_pixels,
                    "max_pixels": expected.max_pixels,
                    "size": {
                        "shortest_edge": expected.min_pixels,
                        "longest_edge": expected.max_pixels,
                    },
                    "rescale_factor": 1.0 / 255.0,
                    "resample": 3,
                    "resize_mode": "stretch",
                    "do_convert_rgb": true,
                    "do_normalize": true,
                    "do_rescale": true,
                    "do_resize": true,
                }
            });
            std::fs::write(dir.join("processor_config.json"), serde_json::to_vec(&doc)?)?;
            Ok(())
        };

        // 1. Tower::Checkpoint (native fq6): admission parity + real production routing proves
        //    `load_still_vision` takes `Ready::load_view` (NOT `Ready::load`).
        let dir = tempfile::tempdir()?;
        package(dir.path(), Vit::NativeFq6);
        unrounded(dir.path());
        write_processor_config(dir.path())?;
        let view = second_source::with_source(
            CheckpointView::select(dir.path(), CoreView::Original)?,
            None,
            cuteafd_loader_plan::plan::MediaMode::Auto,
        )?;
        assert_eq!(second_source::tower(&view)?, second_source::Tower::Checkpoint);

        let rows = cuteafd_loader_io::media::vision_contracts::hy4_flash::MAX_MERGED_ROWS;
        let checkpoint = Checkpoint::open_view(&view)?;
        let inv = StillTowerInventory::from_checkpoint(&checkpoint, rows)?;
        let spec_view = crate::shared::vision::TowerSpec::from_view(&view, rows)?;
        let spec_snap = crate::shared::vision::TowerSpec::from_snapshot(dir.path(), rows)?;
        assert!(spec_view.has_native_fq6());
        assert_eq!(spec_view.native.weight_bytes, inv.arena.bytes() as u64);
        assert_eq!(spec_snap.native.weight_bytes, inv.arena.bytes() as u64);
        assert_eq!(inv.decoded_host_bytes, 0);
        assert_eq!(spec_view.decoded_host_bytes(false), 0);
        assert_eq!(
            spec_view.encoder_id("rev-1619", 121),
            spec_snap.encoder_id("rev-1619", 121)
        );

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let sentinel_lib = dir.path().join("sentinel-native-lib-not-present.so");
        let rtx_placement = EncoderPlacement {
            kind: EncoderKind::Rtx { gpu: 0 },
            weights: inv.arena.bytes() as u64,
            scratch: inv.scratch,
            replicas: Vec::new(),
            reason: "test".into(),
            shortfall: 0,
        };

        // Remove `fitq_manifest.json` after selecting `view`: `Ready::load_view` uses the
        // in-memory `view.fitq2()` and reaches `NativeVision::required` (failing on `sentinel_lib`),
        // whereas `Ready::load` tries to re-select from disk and fails on missing `fitq_manifest.json`.
        std::fs::remove_file(dir.path().join("fitq_manifest.json"))?;
        let ckpt_err = format!(
            "{:#}",
            super::load_still_vision(
                &Default::default(),
                &view,
                &sentinel_lib,
                &library,
                &[0],
                Some(rtx_placement.clone()),
                0,
            )
            .err()
            .unwrap()
        );
        assert!(
            ckpt_err.contains("vision library:"),
            "Tower::Checkpoint must route through Ready::load_view past TowerSpec construction into NativeVision::required, got: {ckpt_err}"
        );
        let wrong_ckpt_err = format!(
            "{:#}",
            crate::shared::vision::still::Ready::load(
                &Default::default(),
                second_source::tower_snapshot(&view)?,
                &sentinel_lib,
                &library,
                &[0],
                Some(rtx_placement.clone()),
                cuteafd_loader_io::media::ImageFamily::Hy4Flash,
                0,
            )
            .err()
            .unwrap()
        );
        assert!(
            !wrong_ckpt_err.contains("vision library:"),
            "swapping Tower::Checkpoint to Ready::load must fail before NativeVision::required, got: {wrong_ckpt_err}"
        );

        // 2. Tower::Source (legacy encoded package + companion BF16 tower): real production
        //    routing proves `load_still_vision` takes `Ready::load(companion)` (NOT `Ready::load_view`).
        let (encoded_dir, companion_dir) = (tempfile::tempdir()?, tempfile::tempdir()?);
        package(encoded_dir.path(), Vit::Encoded);
        source(companion_dir.path(), &tower_shapes());
        write_processor_config(encoded_dir.path())?;
        write_processor_config(companion_dir.path())?;
        let source_view = second_source::with_source(
            CheckpointView::select(encoded_dir.path(), CoreView::Original)?,
            Some(companion_dir.path()),
            cuteafd_loader_plan::plan::MediaMode::Auto,
        )?;
        assert_eq!(second_source::tower(&source_view)?, second_source::Tower::Source);

        let src_err = format!(
            "{:#}",
            super::load_still_vision(
                &Default::default(),
                &source_view,
                &sentinel_lib,
                &library,
                &[0],
                Some(rtx_placement.clone()),
                0,
            )
            .err()
            .unwrap()
        );
        assert!(
            src_err.contains("vision library:"),
            "Tower::Source must route through Ready::load(companion) past TowerSpec construction into NativeVision::required, got: {src_err}"
        );
        let wrong_src_err = format!(
            "{:#}",
            crate::shared::vision::still::Ready::load_view(
                &Default::default(),
                &source_view,
                &sentinel_lib,
                &library,
                &[0],
                Some(rtx_placement),
                cuteafd_loader_io::media::ImageFamily::Hy4Flash,
                0,
            )
            .err()
            .unwrap()
        );
        assert!(
            !wrong_src_err.contains("vision library:"),
            "swapping Tower::Source to Ready::load_view must fail before NativeVision::required, got: {wrong_src_err}"
        );
        Ok(())
    }

    #[test]
    fn prefill_log_and_fidelity_settings_use_the_admitted_programs() -> anyhow::Result<()> {
        use super::{publish_activations, AttentionPlacement, Checkpoint, DenseRows, Launch, LaunchRequest, Request};
        use cuteafd_loader_hy4::families::hy4_flash::fitq2::{fixture, Catalog};
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
        use std::sync::{Arc, Mutex};
        use tracing::{span::{Attributes, Id, Record}, Event, Level, Metadata, Subscriber};

        #[derive(Clone, Default)]
        struct Log(Arc<Mutex<Vec<(Level, String)>>>);
        impl Subscriber for Log {
            fn enabled(&self, _: &Metadata<'_>) -> bool { true }
            fn new_span(&self, _: &Attributes<'_>) -> Id { Id::from_u64(1) }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                let mut fields = Vec::new();
                event.record(&mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                    fields.push(format!("{}={value:?}", field.name()));
                });
                self.0.lock().unwrap().push((*event.metadata().level(), fields.join(" ")));
            }
        }
        let report = |launch: Option<&Launch>, requested, rtx, sparks, prefill: &str, decode: &str, level| {
            let log = Log::default();
            let (result, settings) = cuteafd_bench::context::capture_resolved(|| tracing::subscriber::with_default(
                log.clone(), || publish_activations(launch, requested, rtx, sparks)));
            result.unwrap();
            settings.assert_resolved();
            assert_eq!(settings.0, [("exl3-prefill".into(), prefill.into()), ("exl3-decode".into(), decode.into())]);
            let lines = log.0.lock().unwrap();
            assert_eq!(lines.len(), 1);
            assert_eq!(lines[0].0, level);
            lines[0].1.clone()
        };
        let line = report(None, Request::Auto, true, false, "exact", "exact", Level::INFO);
        assert!(line.contains("A16") && !line.contains("INT8"), "{line}");

        let dir = tempfile::tempdir()?;
        let installed = fixture::install(dir.path(), |_| None);
        let checkpoint = Checkpoint::open_view(&installed.view)?;
        let catalog = Arc::new(Catalog::open(&installed.view)?);
        let open = |prefill, buckets| Launch::open(&checkpoint, catalog.clone(), &LaunchRequest {
            programs: &installed.programs, gpus: 1, attention: AttentionPlacement::Heads, sparks: 2,
            rows: DenseRows { prefill: 1024, decode: 64 }, prefill, decode: Default::default(),
            buckets, prefill_reply: cuteafd_core::SparkReplyFormat::Bf16,
        });
        let decode = "int8";
        let launch = open(Request::Auto, BucketsMode::Auto)?;
        let line = report(Some(&launch), Request::Auto, true, true, "int8", decode, Level::INFO);
        assert!(line.contains("INT8 (all rows)") && line.contains("rtx_experts=int8 prefill programs, int8 decode programs")
            && line.contains("spark_experts=int8 prefill programs, int8 decode programs"), "{line}");
        let bucketed = open(Request::Auto, BucketsMode::On)?;
        let line = report(Some(&bucketed), Request::Auto, true, false, "int8", "exact", Level::INFO);
        assert!(line.contains("rtx_experts=int8 prefill programs, exact decode programs"), "{line}");

        // A partial bank refuses auto. Reporting what auto would do must still let exact start.
        let card = launch.bank.card_dir();
        std::fs::remove_dir_all(card.join("m1024-a8"))?;
        assert!(card.join("m256-a8/v41_exl3.json").is_file());
        let error = format!("{:#}", open(Request::Auto, BucketsMode::Auto).unwrap_err());
        assert!(error.contains("only some") && error.contains("rtx-tp1/m1024-a8/v41_exl3.json"), "{error}");
        let exact = open(Request::Exact, BucketsMode::Auto)?;
        report(Some(&exact), Request::Exact, true, false, "exact", decode, Level::INFO);

        std::fs::remove_dir_all(card.join("m256-a8"))?;
        let launch = open(Request::Auto, BucketsMode::Auto)?;
        let line = report(Some(&launch), Request::Auto, true, false, "core:int8,rtx:exact", decode, Level::WARN);
        assert!(line.contains("rtx-tp1/m256-a8/v41_exl3.json"), "{line}");
        report(Some(&launch), Request::Auto, false, true, "int8", decode, Level::INFO);
        report(Some(&open(Request::Exact, BucketsMode::Auto)?), Request::Exact, true, true, "exact", decode, Level::INFO);
        Ok(())
    }

    /// A launch that sets nothing shows no changed decode option, and 16 bits asked for by name do (#1193).
    #[test]
    fn the_decode_default_is_what_auto_runs() -> anyhow::Result<()> {
        use super::{decode_default, AttentionPlacement, Checkpoint, DenseRows, Launch, LaunchRequest, Request};
        use cuteafd_loader_hy4::families::hy4_flash::fitq2::{fixture, Catalog};
        use cuteafd_loader_placement::{plan::fitq_decode, serving_capacity::decode_graph_buckets::BucketsMode};
        use std::sync::Arc;

        let dir = tempfile::tempdir()?;
        let installed = fixture::install(dir.path(), |_| None);
        let checkpoint = Checkpoint::open_view(&installed.view)?;
        let catalog = Arc::new(Catalog::open(&installed.view)?);
        let open = |sparks, decode_rows, decode: &str| Launch::open(&checkpoint, catalog.clone(), &LaunchRequest {
            programs: &installed.programs, gpus: 1, attention: AttentionPlacement::Heads, sparks,
            rows: DenseRows { prefill: 1024, decode: decode_rows }, prefill: Request::Auto,
            decode: decode.parse::<fitq_decode::Request>().unwrap(),
            buckets: BucketsMode::Auto, prefill_reply: cuteafd_core::SparkReplyFormat::Bf16,
        });
        let check = |sparks, rows, auto: &str, others: &[&str]| -> anyhow::Result<()> {
            let launch = open(sparks, rows, "auto")?;
            assert_eq!((launch.decode.decode.to_string(), decode_default(&launch)?.to_string()), (auto.into(), auto.into()));
            for asked in others {
                let launch = open(sparks, rows, asked)?;
                assert_eq!(launch.decode.decode.to_string(), *asked);
                assert_eq!(decode_default(&launch)?.to_string(), auto, "{sparks} Sparks, {rows} rows, {asked}");
            }
            Ok(())
        };
        check(0, 64, "int8", &["int8", "exact", "core:int8,rtx:exact", "core:exact,rtx:int8"])?;
        check(2, 64, "int8", &["int8", "exact", "core:int8,rtx:exact"])?;
        check(0, 128, "int8", &["exact"])?;

        // A build with only some of the programs refuses auto; exact starts and shows as a changed option.
        let card = open(0, 64, "exact")?.bank.card_dir();
        std::fs::remove_dir_all(card.join("m16-a8-decode"))?;
        assert!(open(0, 64, "auto").is_err());
        assert_eq!(decode_default(&open(0, 64, "exact")?)?, fitq_decode::Decode::INT8);
        for capacity in [1, 64] { std::fs::remove_dir_all(card.join(format!("m{capacity}-a8-decode")))?; }
        check(0, 64, "core:int8,rtx:exact", &["exact"])?;
        Ok(())
    }

    #[test]
    fn serve_hy4f_cli_and_resolved_seam_match() -> anyhow::Result<()> {
        let argv = [
            "cuteafd",
            "--gpu-memory-cap",
            "97250MiB",
            "serve-hy4f",
            "--snapshot",
            "/model",
            "--native-lib",
            "/opt/cuteafd/lib/libcuteafd_native.so",
            "--device",
            "0",
            "--split-device",
            "1",
            "--listen",
            "0.0.0.0:8823",
            "--max-sequences",
            "16",
            "--max-context-tokens",
            "auto",
            "--core-view",
            "original",
            "--prefill-rows",
            "2048",
            "--prefill-waves",
            "1",
            "--decode-rows",
            "32",
        ];
        let crate::cli::Commands::ServeHy4f(mut args) = crate::cli::Cli::try_parse_from(argv)?.command else {
            anyhow::bail!("Hy4-flash command not parsed");
        };
        assert_eq!((args.max_context, args.max_sequences, args.split_device), (Some(0), 16, Some(1)));
        crate::commands::bench::assert_resolved_family_seam("serve-hy4f", &[], || {
            args.prefix.resolve_entries(args.max_sequences);
            let prefill = args.prefill()?;
            let decode_rows = args.resolved_decode_rows(2)?;
            assert_eq!(decode_rows, 32);
            super::publish_activations(None, args.exl3_prefill, true, false)?;
            args.resolved_peers()
                .value("decode-rows", decode_rows)
                .value("dfly2", args.dfly2 == Some(true))
                .value("tp2-dflash", if args.tp2_dflash { "on" } else { "off" })
                .value("max-context-tokens", 262144)
                .value("pool-tokens", 262144)
                .value("rtx-expert-layers", 41)
                .value("attention-placement", "heads")
                .value("prefill-rows", prefill.unit_rows)
                .value("prefill-waves", prefill.waves)
                .publish();
            Ok(())
        })?;
        Ok(())
    }

    #[tokio::test]
    async fn serve_hy4f_refuses_wide_decode_before_opening_checkpoint() -> anyhow::Result<()> {
        let ok = ["cuteafd", "serve-hy4f", "--snapshot", "/not-opened", "--native-lib", "/not-opened.so",
            "--decode-rows", "128", "--dfly2=true"];
        for (extra, gpus) in [(&["--attention-placement", "heads"][..], 1), (&["--split-device", "1", "--attention-placement", "context"][..], 2)] {
            let crate::cli::Commands::ServeHy4f(args) = crate::cli::Cli::try_parse_from(ok.iter().chain(extra))?.command
                else { anyhow::bail!("not serve-hy4f") };
            assert_eq!(args.resolved_decode_rows(gpus)?, 128);
        }
        let base = ["cuteafd", "serve-hy4f", "--snapshot", "/not-opened", "--native-lib", "/not-opened.so",
            "--decode-rows", "256", "--dfly2=true", "--max-sequences", "64"];
        // Both packing modes must reach decode validation before opening the checkpoint.
        for extra in [&["--attention-placement", "heads"][..],
            &["--split-device", "1", "--attention-placement", "context", "--prefill-packing", "exact"][..]] {
            let crate::cli::Commands::ServeHy4f(args) = crate::cli::Cli::try_parse_from(base.iter().chain(extra))?.command
                else { anyhow::bail!("not serve-hy4f") };
            let loading = crate::shared::api::LoadingListener::bind("127.0.0.1:0").await.unwrap();
            let error = super::run(args, loading).await.unwrap_err();
            assert!(error.to_string().contains("Hy4-flash split-K decode exports"), "{error}");
        }
        Ok(())
    }

    #[test]
    fn serve_hy4f_exact_prefills_queued_requests_alone() -> anyhow::Result<()> {
        use crate::shared::{prefill_packing::PackingMode, prefill_share::{Chunk, PrefillQueue}};
        let base = ["cuteafd", "serve-hy4f", "--snapshot", "/model", "--native-lib", "/lib.so"];
        for (extra, mode) in [(&[][..], PackingMode::Unrestricted),
            (&["--prefill-packing", "unrestricted"][..], PackingMode::Unrestricted),
            (&["--prefill-packing", "exact"][..], PackingMode::Exact)] {
            let crate::cli::Commands::ServeHy4f(args) =
                crate::cli::Cli::try_parse_from(base.iter().chain(extra))?.command else { anyhow::bail!("not serve-hy4f") };
            assert_eq!(args.prefill_packing, mode);
            let unit = usize::try_from(args.prefill()?.unit_rows)?;
            let cap = args.prefill_packing.unattested_route_cap().unwrap_or(unit);
            let mut queue = PrefillQueue::new(0.0);
            queue.push(16);
            queue.push(32);
            let mut groups = Vec::new();
            let finished = queue.round_packed_excluding(cap, 2, &Default::default(), |&rows| Some(rows),
                |_, _| true, |group| {
                    groups.push(group.len());
                    group.iter().map(|_| Ok(Chunk::Done)).collect()
                });
            assert_eq!(finished.len(), 2);
            match mode {
                PackingMode::Unrestricted => assert_eq!(groups, [2]),
                PackingMode::Exact => assert_eq!(groups, [1, 1]),
            }
        }
        Ok(())
    }

    #[test]
    fn serve_hy4f_spark_peers_cli_parses() -> anyhow::Result<()> {
        for (peers_csv, expected) in [
            ("10.55.0.1:19441", 1usize),
            ("10.55.0.1:19441,10.55.0.2:19441,10.55.0.3:19441,10.55.0.4:19441", 4usize),
        ] {
            let argv = [
                "cuteafd",
                "serve-hy4f",
                "--snapshot",
                "/model",
                "--native-lib",
                "/opt/cuteafd/lib/libcuteafd_native.so",
                "--device",
                "0",
                "--peers",
                peers_csv,
                "--core-view",
                "k6-compact",
                "--rtx-expert-layers",
                "auto",
            ];
            let crate::cli::Commands::ServeHy4f(args) = crate::cli::Cli::try_parse_from(argv)?.command else {
                anyhow::bail!("Hy4-flash Spark CLI not parsed");
            };
            assert_eq!(args.peers.len(), expected);
            assert!(args.split_device.is_none());
        }
        Ok(())
    }

    #[test]
    fn attention_placement_defaults_to_context_on_2gpu_and_allows_explicit_heads() -> anyhow::Result<()> {
        use cuteafd_loader_placement::placement::AttentionPlacement;
        assert_eq!(super::resolve_attention_placement(1, "auto")?, ("whole", AttentionPlacement::Heads));
        assert_eq!(super::resolve_attention_placement(1, "heads")?, ("whole", AttentionPlacement::Heads));
        assert!(super::resolve_attention_placement(1, "context").is_err());
        assert_eq!(super::resolve_attention_placement(2, "auto")?, ("context", AttentionPlacement::Context));
        assert_eq!(super::resolve_attention_placement(2, "context")?, ("context", AttentionPlacement::Context));
        assert_eq!(super::resolve_attention_placement(2, "heads")?, ("heads", AttentionPlacement::Heads));
        assert!(super::resolve_attention_placement(2, "layers").is_err());
        Ok(())
    }

    #[test]
    fn shared_scheduler_owns_lanes_and_typed_readiness() {
        let source = include_str!("serve.rs").split("#[cfg(test)]").next().unwrap();
        assert!(source.contains("scheduler::schedule("));
        assert!(source.contains("worker_args.prefill_packing"));
        assert!(source.contains("Checkpoint::open_view(&view)?"));
        assert!(source.contains("context::set_family(\"hy4_flash\")"));
        assert!(source.contains("shared::serve::forward_initialization("));
        assert!(source.contains("finish_scheduler(&mut worker"));
        assert!(source.contains("admission::gather(&facts_req)"));
        assert!(source.contains("inputs.admit(solve_req)"));
        assert!(source.contains("engine.inventory(&mut weights_inv, &mut retained_inv)"));
        assert!(source.contains("fault::set_inputs("));
        assert!(source.contains("reserve::log_plan("));
        assert!(!source.contains("14u64 << 30"));
        assert!(!source.contains("1u64 << 30"));
        assert!(source.find("Hy4Encoding::from_snapshot").unwrap() < source.find("NativeLibrary::load").unwrap());
    }

    #[test]
    fn reconcile_runtime_inventory_accepts_exact_and_rejects_drift() -> anyhow::Result<()> {
        use cuteafd_loader_hy4::families::hy4_flash::weight_layout::CoordinatorWeights;
        use cuteafd_loader_hy4::families::hy4_flash::Hy4FlashConfig;
        use cuteafd_core::MlaKvLayout;
        use cuteafd_loader_io::formats::mapped_preload::MappedPlacement;
        use cuteafd_loader_hy4::{placement::families::hy4_flash as hy4_place, placement::families::hy4_flash::Hy4Inputs, placement::families::hy4_flash::LocalPackage, placement::families::hy4_flash::SparkCharge};
        use cuteafd_loader_placement::{placement::planner::Allocation, placement::planner::Baseline, placement::planner::Budget, placement::planner::ComponentKind, placement::planner::Context, placement::planner::Device, placement::planner::Domain, placement::planner::Location, placement::planner::Operation, placement::planner::PrefillShape, placement::planner::Receipt, placement::planner::Recipe};
        use cuteafd_loader_placement::{placement::AttentionPlacement, placement::Onboard, placement::PoolFacts, placement::PoolMemory};
        use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
        use std::collections::BTreeMap;

        let cfg = Hy4FlashConfig {
            vocab_size: 120_832,
            hidden: 3072,
            layers: 42,
            intermediate: 13_824,
            max_position: 262_144,
            rms_norm_eps: 1e-5,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            q_lora_rank: 1024,
            kv_lora_rank: 512,
            qk_nope_dim: 192,
            qk_rope_dim: 64,
            v_head_dim: 256,
            sparse_heads: 32,
            swa_heads: 64,
            swa_qk_nope_dim: 192,
            swa_qk_rope_dim: 64,
            swa_v_head_dim: 256,
            sliding_window: 512,
            sparse_rope_theta: 10_000_000.0,
            swa_rope_theta: 10_000.0,
            sparse_layer: (0..42).map(|i| i % 4 == 0).collect(),
            indexer_heads: 16,
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            indexer_group_topk: 512,
            indexer_candidate_topk: 2048,
            dense_layer: (0..42).map(|i| i == 0).collect(),
            experts: 512,
            topk: 16,
            moe_intermediate: 1536,
            routed_expert_hidden: 1536,
            shared_experts: 1,
            n_group: 1,
            topk_group: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 3.998,
            swiglu_limit: 10.0,
            engram_layers: vec![1, 11, 21, 31],
            engram_vocab_sizes: BTreeMap::new(),
            engram_max_ngram_size: 3,
            engram_n_embed_per_ngram: 768,
            engram_n_head_per_ngram: 8,
            engram_pad_id: 120_002,
            engram_seed: 10_007,
            engram_fp8_embedding: true,
            engram_lookup_table_size: 120_818,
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
        facts.memory = vec![PoolMemory { available_bytes: 96u64 << 30, bytes_per_unit: 12 * 64 * 1024 }];
        let pool = cuteafd_loader_placement::placement::prepare_pool(facts)?;
        let target = CoordinatorWeights {
            rank: 0,
            layers: (0..42).collect(),
            arena: WeightArenaLayout::new(
                "hy4_flash/target/gpu0",
                vec![("lm_head.weight".to_string(), 120_832 * 3072 * 2)],
            )?,
            core: BTreeMap::new(),
            fp8: BTreeMap::new(),
        };
        let inputs = Hy4Inputs {
            vision: None,
            cfg,
            kv_format: MlaKvLayout::Fp8,
            swa_format: MlaKvLayout::Fp8,
            gpus: 1,
            spark_ranks: 1,
            context,
            pool,
            prefill,
            decode_rows: hy4_place::DECODE_ROWS,
            sequences: 16,
            prefix_mark_slots: 16,
            targets: vec![target],
            fused_mul1_head: false,
            bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            target_prefill: None,
            fitq2: None,
            target_mount_load: Default::default(),
            draft: None,
            placement: AttentionPlacement::Heads,
            modes,
            routed: routed.clone(),
            expert_usage: None,
            local: LocalPackage::Missing("synthetic".into()),
            spark: vec![vec![SparkCharge { experts: 1 << 30, owners: 1 << 28, runtime: 1 << 28, load: Ok(0) }]; routed.len() + 1],
            links: hy4_place::spark_link(0, 1, prefill, replies)?,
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
            raw_host_quota_bytes: 0,
            host_geometry: cuteafd_core::prefix::HostCacheGeometry {
                unit_rows: 64,
                page_bytes: 0,
                mark_bytes: 0,
                draft_bytes: 0,
                draft_page_bytes: 0,
            },
            prefix_entries: 0,
            prefix_min_tokens: None,
            kv_tier_host: None,
            engram_mapped: MappedPlacement { mapped: 4, ..Default::default() },
            engram_row_cache_bytes: 16 << 20,
            engram_staging_bytes: 32 << 20,
            engram_scratch_bytes: 0,
            resident_weight_limit: None,
            partial_expert_cache: None,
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

        // Synthesize exact receipts matching every admitted target arena and retained device backing.
        let mut weights_receipts = Vec::new();
        let mut retained_receipts = Vec::new();
        let mut addr = 0x1000_0000u64;
        for alloc in admitted.solved.facts.allocations.iter().filter(|a| a.view.is_none()) {
            if alloc.id.starts_with("hy4_flash/target/gpu") {
                weights_receipts.push(Receipt { allocation: alloc.clone(), address: addr });
                addr += 0x1000;
            } else if alloc.id.starts_with("hy4_flash.cache.")
                || alloc.id.starts_with("hy4_flash.scratch.")
                || alloc.id.starts_with("hy4_flash.wave.")
                || alloc.id.starts_with("hy4_flash.head.")
                || alloc.id.starts_with("hy4_flash.target.")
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
                if rec.id.starts_with("hy4_flash.cache.") || rec.id.starts_with("hy4_flash.head.") {
                    rec.id = format!("retained.{}", rec.id);
                }
                retained_receipts.push(Receipt { allocation: rec, address: addr });
                addr += 0x1000;
            }
        }
        super::reconcile_runtime_inventory(&admitted.solved, &inputs, &weights_receipts, &retained_receipts)?;

        // Missing owner must fail.
        let mut missing = retained_receipts.clone();
        missing.pop();
        assert!(super::reconcile_runtime_inventory(&admitted.solved, &inputs, &weights_receipts, &missing).is_err());

        // Wrong-sized owner must fail.
        let mut wrong_size = retained_receipts.clone();
        wrong_size[0].allocation.bytes += 4096;
        assert!(super::reconcile_runtime_inventory(&admitted.solved, &inputs, &weights_receipts, &wrong_size).is_err());

        // Extra unadmitted owner must fail.
        let mut extra = retained_receipts;
        extra.push(Receipt {
            allocation: Allocation::buffer(
                "retained.hy4_flash.rogue",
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
            swa_format: MlaKvLayout::I8RopeI8,
            ..inputs.clone()
        };
        let bms = bms_inputs.admit(req.clone())?;
        let bms_contract = bms_inputs.prepare(&bms.solved.request)?;
        let bms_pages = bms.solved.pool_tokens.div_ceil(bms.solved.pool_page_rows);
        let (mut bms_weights, mut bms_retained) = (Vec::new(), Vec::new());
        for alloc in bms.solved.facts.allocations.iter().filter(|a| a.view.is_none()) {
            if alloc.id.starts_with("hy4_flash/target/gpu") {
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
        let bms_owners = ["operands", "seal_list", "seal_list.upload", "uploads"].map(|owner| format!("hy4_flash.bms.0.{owner}"));
        for id in &bms_owners {
            assert!(bms_retained.iter().any(|r| &r.allocation.id == id), "BMS owner {id} not admitted");
        }
        super::reconcile_runtime_inventory(&bms.solved, &bms_inputs, &bms_weights, &bms_retained)?;
        for id in &bms_owners {
            let without: Vec<_> = bms_retained.iter().filter(|r| &r.allocation.id != id).cloned().collect();
            assert!(super::reconcile_runtime_inventory(&bms.solved, &bms_inputs, &bms_weights, &without).is_err());
        }

        // `#1521` KV_TIER=spark (`dmabuf_kv == true`) adds exactly `DMABUF_AFFINE_OVERALLOC_BYTES`
        // to `dsa_kv` and `dsa_index` and reconciles with `other_bytes == 0`.
        let dmabuf_inputs = Hy4Inputs { dmabuf_kv: true, ..inputs.clone() };
        let dmabuf_admitted = dmabuf_inputs.admit(req.clone())?;
        let dmabuf_contract = dmabuf_inputs.prepare(&dmabuf_admitted.solved.request)?;
        let dmabuf_pages = dmabuf_admitted.solved.pool_tokens.div_ceil(dmabuf_admitted.solved.pool_page_rows);
        let (mut dmabuf_weights, mut dmabuf_retained) = (Vec::new(), Vec::new());
        for alloc in dmabuf_admitted.solved.facts.allocations.iter().filter(|a| a.view.is_none()) {
            if alloc.id.starts_with("hy4_flash/target/gpu") {
                dmabuf_weights.push(Receipt { allocation: alloc.clone(), address: addr });
            } else if super::retained_owner(&alloc.id)
                && alloc.lifetime.contains(cuteafd_loader_placement::placement::planner::Phase::Ready, dmabuf_contract.phase_order)
            {
                let curve = dmabuf_contract
                    .components
                    .iter()
                    .find_map(|c| match &c.kind {
                        ComponentKind::Allocation { template, .. } if template.id == alloc.id => Some(&c.bytes),
                        _ => None,
                    })
                    .expect("dmabuf contract curve");
                let piece = curve.0.iter().find(|p| (p.first..=p.last).contains(&dmabuf_pages)).unwrap();
                let mut rec = alloc.clone();
                rec.bytes = piece.bytes_at_first + piece.bytes_per_page * (dmabuf_pages - piece.first);
                if rec.id.ends_with(".dsa_kv") || rec.id.ends_with(".dsa_index") {
                    assert!(
                        rec.bytes >= cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES as u64,
                        "{} missing dmabuf pad",
                        rec.id
                    );
                }
                dmabuf_retained.push(Receipt { allocation: rec, address: addr });
            } else {
                continue;
            }
            addr += 0x1000;
        }
        super::reconcile_runtime_inventory(&dmabuf_admitted.solved, &dmabuf_inputs, &dmabuf_weights, &dmabuf_retained)?;

        // 2-GPU ContextSplit reconciliation: context_exchange.{0,1} and rank-1 wave metadata are admitted & verified.
        let modes_ctx = hy4_place::layer_modes(&inputs.cfg, 2, AttentionPlacement::Context);
        let mut facts_ctx = PoolFacts::new(context, None, 128);
        facts_ctx.memory = vec![
            PoolMemory { available_bytes: 96u64 << 30, bytes_per_unit: 12 * 64 * 1024 },
            PoolMemory { available_bytes: 96u64 << 30, bytes_per_unit: 12 * 64 * 1024 },
        ];
        let pool_ctx = cuteafd_loader_placement::placement::prepare_pool(facts_ctx)?;
        let targets_ctx = (0..2)
            .map(|gpu| {
                Ok(CoordinatorWeights {
                    rank: gpu,
                    layers: (0..42).collect(),
                    arena: WeightArenaLayout::new(
                        format!("hy4_flash/target/gpu{gpu}"),
                        vec![("lm_head.weight".to_string(), (120_832 / 2) * 3072 * 2)],
                    )?,
                    core: BTreeMap::new(),
                    fp8: BTreeMap::new(),
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let inputs_ctx = Hy4Inputs {
            gpus: 2,
            pool: pool_ctx,
            targets: targets_ctx,
            placement: AttentionPlacement::Context,
            modes: modes_ctx,
            budgets: vec![
                hy4_place::planned_budget(0, 96u64 << 30, 96u64 << 30, 1u64 << 30),
                hy4_place::planned_budget(1, 96u64 << 30, 96u64 << 30, 1u64 << 30),
                inputs.budgets[1].clone(),
                inputs.budgets[2].clone(),
            ],
            code: vec![256u64 << 20, 256u64 << 20],
            graph_reserve: vec![0, 0],
            ..inputs
        };
        let admitted_ctx = inputs_ctx.admit(req)?;
        let contract_ctx = inputs_ctx.prepare(&admitted_ctx.solved.request)?;
        let pages_ctx = admitted_ctx.solved.pool_tokens.div_ceil(admitted_ctx.solved.pool_page_rows);
        let mut w_ctx = Vec::new();
        let mut r_ctx = Vec::new();
        for alloc in admitted_ctx.solved.facts.allocations.iter().filter(|a| a.view.is_none()) {
            if alloc.id.starts_with("hy4_flash/target/gpu") {
                w_ctx.push(Receipt { allocation: alloc.clone(), address: addr });
                addr += 0x1000;
            } else if alloc.id.starts_with("hy4_flash.cache.")
                || alloc.id.starts_with("hy4_flash.scratch.")
                || alloc.id.starts_with("hy4_flash.wave.")
                || alloc.id.starts_with("hy4_flash.head.")
                || alloc.id.starts_with("hy4_flash.target.")
                || alloc.id.starts_with("hy4_flash.peer.")
                || alloc.id.starts_with("hy4_flash.context_exchange.")
                || alloc.id.starts_with("hy4_flash.context_staging.")
            {
                let curve = contract_ctx
                    .components
                    .iter()
                    .find_map(|c| match &c.kind {
                        ComponentKind::Allocation { template, .. } if template.id == alloc.id => Some(&c.bytes),
                        _ => None,
                    })
                    .expect("contract curve");
                let piece = curve.0.iter().find(|p| (p.first..=p.last).contains(&pages_ctx)).unwrap();
                let payload = piece.bytes_at_first + piece.bytes_per_page * (pages_ctx - piece.first);
                let mut rec = alloc.clone();
                rec.bytes = payload;
                if rec.id.starts_with("hy4_flash.cache.") || rec.id.starts_with("hy4_flash.head.") {
                    rec.id = format!("retained.{}", rec.id);
                }
                r_ctx.push(Receipt { allocation: rec, address: addr });
                addr += 0x1000;
            }
        }
        assert!(r_ctx.iter().any(|r| r.allocation.id == "hy4_flash.context_exchange.0"));
        assert!(r_ctx.iter().any(|r| r.allocation.id == "hy4_flash.context_exchange.1"));
        assert!(r_ctx.iter().any(|r| r.allocation.id == "hy4_flash.context_staging.0"));
        assert!(r_ctx.iter().any(|r| r.allocation.id == "hy4_flash.context_staging.1"));
        super::reconcile_runtime_inventory(&admitted_ctx.solved, &inputs_ctx, &w_ctx, &r_ctx)?;

        // Fused MUL1 lm_head (TP1 & TP2): planner emits native_head_scratch.{mul1_scratch,mul1_fixed},
        // realizes -118.0 MiB TP1 / -59.0 MiB/rank TP2 savings, and reconciles 1-to-1 with runtime inventory.
        for (gpus, vocab_local, min_saving_mib_per_rank) in [(1usize, 120_832usize, 117.9), (2, 60_416, 58.9)] {
            let head_proj = cuteafd_loader_placement::formats::trellis_core::CoreProjection {
                stem: "lm_head".into(),
                bits: 6,
                codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1,
                shape: [120_832, 3072],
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
                    assert_eq!(head_layout.shape, [vocab_local, 3072]);
                    Ok(CoordinatorWeights {
                        rank: gpu,
                        layers: (0..42).collect(),
                        arena: WeightArenaLayout::new(
                            format!("hy4_flash/target/gpu{gpu}"),
                            head_layout.arena_tensors("lm_head")?,
                        )?,
                        core: BTreeMap::from([("lm_head".to_owned(), head_layout)]),
                        fp8: BTreeMap::new(),
                    })
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            let mut base_in = inputs_ctx.clone();
            base_in.gpus = gpus;
            base_in.targets = mul1_targets;
            base_in.modes = hy4_place::layer_modes(&base_in.cfg, gpus, AttentionPlacement::Heads);
            base_in.placement = AttentionPlacement::Heads;
            base_in.budgets = if gpus == 1 {
                vec![base_in.budgets[0].clone(), base_in.budgets[2].clone(), base_in.budgets[3].clone()]
            } else {
                base_in.budgets.clone()
            };
            base_in.code = vec![256u64 << 20; gpus];
            base_in.graph_reserve = vec![0; gpus];
            let mut pfacts = PoolFacts::new(context, None, 128);
            pfacts.memory = vec![PoolMemory { available_bytes: 96u64 << 30, bytes_per_unit: 12 * 64 * 1024 }; gpus];
            base_in.pool = cuteafd_loader_placement::placement::prepare_pool(pfacts)?;
            base_in.fused_mul1_head = false;
            let fused_in = Hy4Inputs { fused_mul1_head: true, ..base_in.clone() };
            let legacy_admitted = base_in.admit(hy4_place::request(
                context, None, Onboard::Layers(0), prefill, Operation::Serving, None, replies,
            ))?;
            let fused_admitted = fused_in.admit(hy4_place::request(
                context, None, Onboard::Layers(0), prefill, Operation::Serving, None, replies,
            ))?;
            for gpu in 0..gpus {
                let legacy_id = format!("hy4_flash.target.{gpu}.native_head_scratch");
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
                assert!(saving_mib >= min_saving_mib_per_rank, "hy4_flash TP{gpus} gpu{gpu}: {saving_mib:.2} MiB");
            }
            // Synthesize exact receipts matching Hy4NativeScratch::inventory and reconcile 1-to-1.
            let fused_contract = fused_in.prepare(&fused_admitted.solved.request)?;
            let fused_pages = fused_admitted.solved.pool_tokens.div_ceil(fused_admitted.solved.pool_page_rows);
            let (mut fw, mut fr) = (Vec::new(), Vec::new());
            for alloc in fused_admitted.solved.facts.allocations.iter().filter(|a| a.view.is_none()) {
                if alloc.id.starts_with("hy4_flash/target/gpu") {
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
        Ok(())
    }

    #[test]
    fn hy4f_serve_kv_and_attention_placement_matrix() -> anyhow::Result<()> {
        use clap::Parser;
        use cuteafd_core::MlaKvLayout as Mla;
        use cuteafd_loader_hy4::families::hy4_flash::records::KvFormats;
        use cuteafd_loader_placement::placement::AttentionPlacement as Place;

        let parse = |extra: &[&str]| -> anyhow::Result<(KvFormats, &'static str, Place)> {
            let mut argv = vec!["cuteafd", "serve-hy4f", "--snapshot", "/s", "--native-lib", "/l"];
            argv.extend_from_slice(extra);
            let crate::cli::Commands::ServeHy4f(args) = crate::cli::Cli::try_parse_from(argv)?.command
                else { panic!("expected ServeHy4f") };
            args.validate_kv_and_placement()
        };

        // 1. All 6 accepted (MLA, SWA) pairs resolve to exact physical formats on 1-GPU auto/heads and 2-GPU auto/context.
        let accepted = [
            ("fp8", "fp8", Mla::Fp8, Mla::Fp8),
            ("bf16", "bf16", Mla::Bf16, Mla::Bf16),
            ("i8", "i8", Mla::I8, Mla::I8),
            ("i8:bf16", "i8", Mla::I8, Mla::I8),
            ("i8:i8", "i8", Mla::I8RopeI8, Mla::I8RopeI8),
            ("i4", "i8", Mla::I4, Mla::I8),
            ("i4:bf16", "i8", Mla::I4, Mla::I8),
            ("i4:i8", "i8", Mla::I4RopeI8, Mla::I8RopeI8),
        ];
        for (mla, swa, exp_dsa, exp_swa) in accepted {
            let expected = KvFormats { dsa: exp_dsa, swa: exp_swa };
            for (extra, exp_label, exp_place) in [
                (&["--attention-placement", "auto"][..], "whole", Place::Heads),
                (&["--attention-placement", "heads"][..], "whole", Place::Heads),
                (&["--split-device", "1", "--attention-placement", "auto"][..], "context", Place::Context),
                (&["--split-device", "1", "--attention-placement", "context"][..], "context", Place::Context),
            ] {
                let mut flags = vec!["--mla-kv-cache", mla, "--swa-kv-cache", swa];
                flags.extend_from_slice(extra);
                assert_eq!(parse(&flags)?, (expected, exp_label, exp_place), "MLA={mla} SWA={swa} {extra:?}");
            }
            // Refusal A: 2-GPU heads is allowed for matched BF16/FP8 and refused for integer KV.
            let res = parse(&["--mla-kv-cache", mla, "--swa-kv-cache", swa, "--split-device", "1", "--attention-placement", "heads"]);
            if expected.has_int() {
                let err = res.unwrap_err().to_string();
                assert!(err.contains("2-GPU ATTENTION_PLACEMENT=heads"), "MLA={mla} SWA={swa}: {err}");
            } else {
                assert_eq!(res?, (expected, "heads", Place::Heads), "2-GPU heads non-int MLA={mla} SWA={swa}");
            }
            // Refusal C: 2-GPU active DFly2 + TP2_DFLASH=off is allowed for BF16/FP8 and refused for integer KV;
            // SPECULATOR=off (--dfly2=false) and TP2_DFLASH=on stay accepted for every pair.
            let check_draft = |extra: &[&str]| -> anyhow::Result<()> {
                let mut argv = vec![
                    "cuteafd", "serve-hy4f", "--snapshot", "/s", "--native-lib", "/l",
                    "--mla-kv-cache", mla, "--swa-kv-cache", swa, "--split-device", "1",
                ];
                argv.extend_from_slice(extra);
                let matches = <crate::cli::Cli as clap::CommandFactory>::command().try_get_matches_from(&argv)?;
                let mut cli = <crate::cli::Cli as clap::FromArgMatches>::from_arg_matches(&matches)?;
                crate::cli::resolve_tp2_dflash(&mut cli.command, &matches)?;
                let crate::cli::Commands::ServeHy4f(args) = cli.command else { panic!("expected ServeHy4f") };
                let (formats, _, _) = args.validate_kv_and_placement()?;
                args.validate_kv_draft_regime(formats, 2)
            };
            check_draft(&["--dfly2=false", "--tp2-dflash", "false"])?;
            check_draft(&["--dfly2", "--tp2-dflash", "true"])?;
            let tp2_off = check_draft(&["--dfly2", "--tp2-dflash", "false"]);
            if expected.has_int() {
                let err = tp2_off.unwrap_err().to_string();
                assert!(err.contains("TP2_DFLASH=off"), "MLA={mla} SWA={swa}: {err}");
            } else {
                tp2_off?;
            }
        }

        // Default serve-hy4f (no KV flags) selects i8/i8.
        assert_eq!(parse(&[])?, (KvFormats { dsa: Mla::I8, swa: Mla::I8 }, "whole", Place::Heads));

        // Refusal B: unqualified mixed float (fp8/bf16), mixed integer/non-integer pairs, SWA=i4, and invalid fp8 pairs fail closed.
        for (mla, swa) in [
            ("fp8", "bf16"),
            ("i8", "bf16"), ("i4", "bf16"), ("bf16", "i8"), ("fp8", "i8"),
            ("i8", "fp8"), ("i4", "fp8"), ("bf16", "fp8"),
            ("i8:i8", "bf16"), ("i8:i8", "fp8"), ("i4:i8", "bf16"), ("i4:i8", "fp8"),
            ("fp8", "i4"), ("bf16", "i4"), ("i8", "i4"), ("i4", "i4"), ("i8:i8", "i4"), ("i4:i8", "i4"),
        ] {
            assert!(parse(&["--mla-kv-cache", mla, "--swa-kv-cache", swa]).is_err(),
                "serve-hy4f must refuse MLA={mla} SWA={swa}");
        }
        // Source-order check anchored inside `run`'s function body.
        let source = include_str!("serve.rs").split("#[cfg(test)]").next().unwrap();
        let run_body = source.split_once("pub async fn run(").expect("serve.rs must define run").1;
        let kv_pos = run_body.find("validate_kv_and_placement(").unwrap();
        let draft_pos = run_body.find("validate_kv_draft_regime(").unwrap();
        let manifest_pos = run_body.find("validate_serve_manifest(").unwrap();
        let encoding_pos = run_body.find("Hy4Encoding::from_snapshot").unwrap();
        let native_pos = run_body.find("NativeLibrary::load").unwrap();
        assert!(kv_pos < draft_pos && draft_pos < manifest_pos && manifest_pos < encoding_pos && encoding_pos < native_pos);
        Ok(())
    }

    #[test]
    fn serve_wide_decode_128_refuses_narrow_manifest_including_bf16_and_fp8() -> anyhow::Result<()> {
        use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
        use cuteafd_loader_hy4::{families::hy4_flash::records::record_programs_for_rows, families::hy4_flash::records::KvFormats};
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

        for (gpus, context_split, dfly2, tp2_dflash) in [
            (1usize, false, false, false),
            (2, true, true, true),
        ] {
            let prefix = if gpus == 1 { "hy4f" } else { "hy4f2" };
            let dsa_heads = (32 / gpus) as u64;
            let swa_heads = (64 / gpus) as u64;
            let draft_tp = dfly2.then_some(if tp2_dflash { 2 } else { 1 });
            let attention = if context_split {
                cuteafd_loader_placement::placement::AttentionPlacement::Context
            } else {
                cuteafd_loader_placement::placement::AttentionPlacement::Heads
            };
            let scope = RecordScope { gpus, context_split, draft_tp };
            for formats in [
                KvFormats { dsa: MlaKvLayout::Bf16, swa: MlaKvLayout::Bf16 },
                KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 },
                KvFormats { dsa: MlaKvLayout::I8, swa: MlaKvLayout::I8 },
                KvFormats { dsa: MlaKvLayout::I4, swa: MlaKvLayout::I8 },
            ] {
                let narrow_progs: Vec<_> = record_programs_for_rows(formats, scope, 64)
                    .into_iter()
                    .map(|(n, l)| kv_entry(&n, l))
                    .collect();
                let narrow_path = dir.path().join(format!("narrow-f-g{gpus}-{}-{}.json", formats.dsa.program_tag(), formats.swa.program_tag()));
                std::fs::write(&narrow_path, serde_json::json!({"programs": narrow_progs}).to_string())?;
                super::validate_serve_manifest(formats, gpus, attention, dfly2, tp2_dflash, 64, &narrow_path)?;
                let err = format!(
                    "{:#}",
                    super::validate_serve_manifest(formats, gpus, attention, dfly2, tp2_dflash, 128, &narrow_path)
                        .expect_err(&format!("serve-hy4f must refuse narrow manifest at 128 for gpus={gpus} {formats:?}"))
                );
                let expected_err = if formats.has_int() {
                    format!("{prefix}_mla_swa_decode_{}_m128", formats.swa.program_tag())
                } else {
                    format!("{prefix}_router_m128")
                };
                assert!(err.contains(&expected_err), "{err}");

                // Build complete wide manifest.
                let mut progs: Vec<serde_json::Value> = record_programs_for_rows(formats, scope, 128)
                    .into_iter()
                    .map(|(name, layout)| {
                        if name.starts_with(&format!("{prefix}_mla_dsa_decode_")) {
                            serde_json::json!({
                                "name": name,
                                "capacity_rows": 4096,
                                "pointers": mla_ptrs,
                                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int64"}, {"type": "int32"}],
                                "scratch_bytes_at_capacity": {"scratch": 33_685_504},
                                "geometry": {"kv_cache": layout.kernel_kv_cache(true), "heads": dsa_heads, "max_context": 2048, "num_splits": 8}
                            })
                        } else if name.starts_with(&format!("{prefix}_mla_swa_decode_")) {
                            serde_json::json!({
                                "name": name,
                                "capacity_rows": 128,
                                "pointers": mla_ptrs,
                                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int64"}, {"type": "int32"}],
                                "scratch_bytes_at_capacity": {"scratch": 33_685_504},
                                "geometry": {"kv_cache": layout.kernel_kv_cache(true), "heads": swa_heads, "max_context": 512, "num_splits": 8}
                            })
                        } else if name.starts_with(&format!("{prefix}_mla_dsa_partial_")) {
                            serde_json::json!({
                                "name": name,
                                "capacity_rows": 4096,
                                "pointers": mla_ptrs,
                                "scalars": [{"type": "int32"}, {"type": "int64"}, {"type": "int32"}],
                                "scratch_bytes_at_capacity": {"scratch": 33_685_504},
                                "geometry": {"kv_cache": layout.kernel_kv_cache(true), "head_count": 16, "num_splits": 8}
                            })
                        } else {
                            kv_entry(&name, layout)
                        }
                    })
                    .collect();
                progs.push(serde_json::json!({
                    "name": format!("{prefix}_router_m128"),
                    "capacity_rows": 128,
                    "pointers": [{"name": "x"}, {"name": "w"}, {"name": "logits"}],
                    "scalars": [{"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": {"hidden": 3072, "experts": 512, "skinny_max_rows": 128, "exact_row_cap": 128}
                }));
                progs.push(serde_json::json!({
                    "name": format!("{prefix}_mla_sink_gate_uv_dsa_m128"),
                    "capacity_rows": 128,
                    "pointers": [{"name": "attn"}, {"name": "w_uv"}, {"name": "gate"}, {"name": "lse"}, {"name": "sink"}, {"name": "out"}],
                    "scalars": [{"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": {"heads": dsa_heads, "v_head_dim": 256, "kv_lora_rank": 512, "exact_row_cap": 128}
                }));
                progs.push(serde_json::json!({
                    "name": format!("{prefix}_mla_sink_gate_uv_swa_m128"),
                    "capacity_rows": 128,
                    "pointers": [{"name": "attn"}, {"name": "w_uv"}, {"name": "gate"}, {"name": "lse"}, {"name": "sink"}, {"name": "out"}],
                    "scalars": [{"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": {"heads": swa_heads, "v_head_dim": 256, "kv_lora_rank": 512, "exact_row_cap": 128}
                }));
                let wide_json = serde_json::json!({"programs": progs});
                let wide_path = dir.path().join(format!("wide-f-g{gpus}-{}-{}.json", formats.dsa.program_tag(), formats.swa.program_tag()));
                std::fs::write(&wide_path, wide_json.to_string())?;
                // Manifest geometry checks are independent of this C32 launch's
                // draft demand; the m128 inventory may support other demand.
                super::validate_serve_manifest(formats, gpus, attention, dfly2, tp2_dflash, 128, &wide_path)?;
                for rows in [32usize, 64, 65, 96, 128] {
                    let rows_arg = rows.to_string();
                    let mut argv = vec!["cuteafd", "serve-hy4f", "--snapshot", "/fixture", "--native-lib", "/fixture.so",
                        "--max-sequences", "32", "--decode-rows", &rows_arg,
                        if dfly2 { "--dfly2=true" } else { "--dfly2=false" }];
                    if gpus == 2 { argv.extend(["--split-device", "1"]); }
                    let crate::cli::Commands::ServeHy4f(args) = crate::cli::Cli::try_parse_from(argv)?.command
                        else { anyhow::bail!("not serve-hy4f") };
                    let planned = cuteafd_loader_plan::plan::resolve_decode_rows("hy4_flash",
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
                        super::validate_serve_manifest(formats, gpus, attention, dfly2, tp2_dflash, admitted, &narrow_path)?;
                    } else {
                        super::validate_serve_manifest(formats, gpus, attention, dfly2, tp2_dflash, admitted, &wide_path)?;
                        let error = super::validate_serve_manifest(formats, gpus, attention, dfly2, tp2_dflash, admitted, &narrow_path)
                            .expect_err("wide admission must refuse a narrow manifest");
                        let expected = if formats.has_int() { format!("{prefix}_mla_swa_decode_{}_m128", formats.swa.program_tag()) } else { format!("{prefix}_router_m128") };
                        assert!(format!("{error:#}").contains(&expected), "gpus={gpus} rows={rows}: {error:#}");
                    }
                }

                // Dropping the SWA decode m128 or sink_gate_uv_swa_m128 refuses BF16, FP8, and integer launches.
                for sym in [
                    format!("{prefix}_mla_swa_decode_{}_m128", formats.swa.program_tag()),
                    format!("{prefix}_mla_sink_gate_uv_swa_m128"),
                ] {
                    let mut stripped = wide_json.clone();
                    stripped["programs"].as_array_mut().unwrap().retain(|e| e["name"].as_str() != Some(sym.as_str()));
                    let path = dir.path().join(format!("strip-f-{sym}.json"));
                    std::fs::write(&path, stripped.to_string())?;
                    let err = format!(
                        "{:#}",
                        super::validate_serve_manifest(formats, gpus, attention, dfly2, tp2_dflash, 128, &path)
                            .expect_err(&format!("dropping {sym} must refuse serve-hy4f at 128"))
                    );
                    assert!(err.contains(&sym), "{err}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn hy4f_tp2_dflash_defaults_on_for_dual_rtx_dfly2_and_honors_explicit_false() -> anyhow::Result<()> {
        use clap::{CommandFactory, FromArgMatches};
        for (argv, expected) in [
            (vec!["cuteafd", "serve-hy4f", "--snapshot", "/s", "--native-lib", "/l", "--dfly2", "--split-device", "1"], true),
            (vec!["cuteafd", "serve-hy4f", "--snapshot", "/s", "--native-lib", "/l", "--dfly2", "--split-device", "1", "--tp2-dflash", "false"], false),
            (vec!["cuteafd", "serve-hy4f", "--snapshot", "/s", "--native-lib", "/l", "--dfly2"], false),
            (vec!["cuteafd", "serve-hy4f", "--snapshot", "/s", "--native-lib", "/l", "--split-device", "1"], false),
        ] {
            let matches = crate::cli::Cli::command().try_get_matches_from(&argv)?;
            let mut cli = crate::cli::Cli::from_arg_matches(&matches)?;
            crate::cli::resolve_tp2_dflash(&mut cli.command, &matches)?;
            let crate::cli::Commands::ServeHy4f(args) = cli.command else { panic!("expected ServeHy4f") };
            assert_eq!(args.tp2_dflash, expected, "{argv:?}");
        }
        Ok(())
    }
}

fn dfly2_report(draft_devices: &[i32], plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan)
    -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{self, Kind, Placement};
    // Bound to the actual DraftRank owner devices, never to the target's GPU count.
    let placement = if draft_devices.len() > 1 { Placement::Split } else { Placement::Whole };
    report::admitted(Kind::Dfly2, placement, 0, draft_devices, plan)
}

#[cfg(test)]
#[test]
fn dfly2_report_does_not_confuse_target_head_split_with_draft_split() -> Result<()> {
    use crate::shared::draft::report::{Kind, Placement, Rank, tests::{owner, plan}};
    use cuteafd_loader_placement::placement::AttentionPlacement;
    assert_eq!(resolve_attention_placement(2, "heads")?, ("heads", AttentionPlacement::Heads));
    assert_eq!(resolve_attention_placement(2, "auto")?, ("context", AttentionPlacement::Context));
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
    use crate::shared::draft::report::{Kind, Placement, Rank, tests::{owner, plan}};
    let layout = dfly2_report(&[5, 2], &plan(vec![owner(0, 2048), owner(1, 1536)]))?;
    assert_eq!((layout.kind, layout.placement), (Kind::Dfly2, Some(Placement::Split)));
    assert_eq!(layout.ranks, [Rank::CudaRank(5), Rank::CudaRank(2)]);
    assert_eq!(layout.lead, Some(Rank::CudaRank(5)));
    assert_eq!(layout.arena_bytes, [2048, 1536]);
    Ok(())
}
