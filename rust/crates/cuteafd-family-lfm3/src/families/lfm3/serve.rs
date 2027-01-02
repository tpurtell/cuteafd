//! Private RTX coordinator entry while the v9 family is under qualification.
use super::{admission, backend::Runtime, engine::Engine, programs};
use crate::shared::{
    api, console,
    draft::length::DraftLength,
    inventory::{startup_probe, startup_probe_enabled, InventoryPhase, RuntimeInventory, StartupEvidence},
    loop_abort::LoopAbortArgs,
    prefill_share::DecodeShareArgs,
    prefix::{budget::host_memory, PrefixArgs},
    qwen::{scheduler, Encoder},
    token_io::{EmbedPlacement, SelectPlacement, TokenIoArgs},
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::{chat::lfm3::Lfm3Encoding, ModelEncoding, ModelProfile, NativeRequest};
use cuteafd_core::{GqaKvFormat, KvPrecision};
use cuteafd_engine::media::{EmbeddingCache, MediaAdmission};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_lfm3::{families::lfm3::cache::KvFormats, placement::families::lfm3 as lfm3_placement, plan::families::lfm3::LFM3};
use cuteafd_loader_placement::{placement::planner as p, placement::planner::Context as ContextLimit, plan::Checkpoint, serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillError, serving_capacity::prefill_waves::PrefillOverrides, serving_capacity::prefill_waves::PrefillPlan};
use cuteafd_loader_plan::plan::{deployment::Lfm3Sizing, Family};
use cuteafd_loader_lfm3::{families::lfm3::draft::{self, Drafter}, serving_capacity::lfm3_graphs};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    #[arg(long)]
    snapshot: PathBuf,
    #[arg(
        long,
        env = "CUTEAFD_NATIVE_LIB",
        default_value = "/opt/cuteafd/lib/libcuteafd_native.so"
    )]
    native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    manifest: PathBuf,
    #[arg(long, default_value_t = 0)]
    device: i32,
    #[arg(long)]
    pub split_device: Option<i32>,
    #[arg(
        long,
        env = "CUTEAFD_ATTENTION_PLACEMENT",
        default_value = "auto",
        value_parser = ["auto", "heads", "layers", "context"]
    )]
    attention_placement: String,
    #[arg(long)]
    pool_tokens: Option<u64>,
    #[arg(long="max-context-tokens", value_parser = crate::shared::context::parse_tokens::<usize>)]
    max_context: Option<usize>,
    #[arg(long, default_value_t = 16)]
    max_sequences: usize,
    #[arg(long)]
    prefill_rows: Option<usize>,
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=3))]
    prefill_waves: Option<u8>,
    #[arg(long, value_enum, default_value = "unrestricted")]
    prefill_packing: crate::shared::prefill_packing::PackingMode,
    #[arg(long, default_value_t = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::AUTO)]
    decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    /// Bounded rank-local decode/verify CUDA graph replay; false runs eagerly and charges no reserve.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    decode_graphs: bool,
    /// Zero-waste `*d_live_rows` decode graph buckets (`auto`, `on`, `off`). `on`
    /// pads graphed decode steps to the shared ladder `[1, 4, 8, 16, 32, 48, 64]`
    /// (clamped at the decode width) and runs every program through its `*_live`
    /// twin. `auto` enables the measured native-context TP2 profile when the
    /// programs and layout match. `off` keeps padded graphs.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    #[arg(long, default_value = "bf16")]
    pub attention_precision: cuteafd_core::attention::AttentionPrecision,
    #[arg(long, default_value = "fp8")]
    gqa_kv_cache: GqaKvFormat,
    #[arg(long, default_value = "fp8")]
    swa_kv_cache: KvPrecision,
    /// The DFlash2 drafter's snapshot (LiquidAI/LFM3-1.7B-DFlash2). It runs beside the target on one card; two
    /// cards serve without it.
    #[arg(long)]
    pub draft: Option<std::path::PathBuf>,
    /// `DRAFT_FP8`: the drafter's matrices as FP8 at load (the default) or as stored.
    #[arg(long, action = clap::ArgAction::Set)]
    pub draft_fp8: Option<bool>,
    /// `DRAFT_KV_CACHE`: the drafter's ring storage.
    #[arg(long, default_value = "fp8", value_parser = parse_draft_kv)]
    pub draft_kv_cache: cuteafd_core::WindowedPlaneKvLayout,
    #[arg(long, default_value = "0.0.0.0:8000")]
    listen: String,
    #[arg(long)]
    model_id: Option<String>,
    #[command(flatten)]
    pub prefix: PrefixArgs,
    #[command(flatten)]
    draft_length: DraftLength,
    #[command(flatten)]
    decode_share: DecodeShareArgs,
    #[command(flatten)]
    loop_abort: LoopAbortArgs,
    #[command(flatten)]
    token_io: TokenIoArgs,
    #[command(flatten)]
    pub api: api::ApiArgs,
    #[command(flatten)]
    console: console::ConsoleArgs,
}

fn parse_draft_kv(value: &str) -> Result<cuteafd_core::WindowedPlaneKvLayout, cuteafd_core::KvFormatError> {
    value.parse()
}

impl Args {
    /// The admitted drafter of `--draft`, or the reason it cannot run: two cards, BMS pages, a foreign checkpoint.
    fn drafter(&self, cfg: &cuteafd_loader_lfm3::families::lfm3::Config, formats: KvFormats, sms: usize)
        -> Result<Option<cuteafd_loader_lfm3::families::lfm3::draft::Drafter>> {
        use cuteafd_loader_lfm3::families::lfm3::draft::{DraftRequest, Drafter};
        let Some(snapshot) = self.draft.as_deref() else { return Ok(None) };
        ensure!(formats.full.bms_layout().is_none(), "{}", cuteafd_loader_lfm3::families::lfm3::draft::NO_BMS);
        Drafter::open_at(cfg, &self.snapshot, &DraftRequest {
            snapshot,
            ranks: self.devices().len(),
            context_slots: self.max_sequences,
            sequences: cuteafd_loader_lfm3::families::lfm3::draft::batch_sequences(self.max_sequences),
            fp8: self.draft_fp8,
            kv_cache: self.draft_kv_cache,
            prefix_rings: self.prefix.keeps_draft_for("lfm3"),
            sms,
        })
        .map(Some)
    }

    fn devices(&self) -> Vec<i32> {
        std::iter::once(self.device).chain(self.split_device).collect()
    }

    fn prefill(&self) -> Result<PrefillPlan, PrefillError> {
        prefill_shape(
            0,
            LFM3.prefill_limits(),
            PrefillOverrides {
                unit_rows: self.prefill_rows.map(|rows| rows as u64),
                waves: self.prefill_waves.map(u64::from),
                span_rows: None,
                reserve_rows: None,
            },
        )
    }

    fn resolved_decode_rows(&self, gpus: usize) -> Result<usize> {
        let draft_length = if self.draft.is_some() {
            self.draft_length.draft_length.map(u32::try_from).transpose()?
        } else {
            Some(0)
        };
        Ok(cuteafd_loader_plan::plan::decode_rows::resolve(
            &LFM3,
            cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                requested: self.decode_rows.as_option(),
                concurrency: self.max_sequences as u64,
                decode_lanes: 1,
                rtx_gpus: gpus,
                draft_length,
            },
        )? as usize)
    }

    fn validate_cpu(&mut self) -> Result<(Vec<i32>, KvFormats, PrefillPlan, usize, &'static str)> {
        ensure!(
            self.token_io.embed_placement == EmbedPlacement::Gpu
                && self.token_io.token_select == SelectPlacement::Device,
            "LFM3 requires on-device embedding and device token selection"
        );
        ensure!(
            self.prefix.prefix_partial == crate::shared::prefix::Toggle::Off,
            "LFM3 restores exact snapshots only (convolution state)"
        );
        ensure!(
            self.attention_precision == cuteafd_core::attention::AttentionPrecision::Bf16,
            "LFM3 has no FP8 attention tier: its native full and sliding attention programs are BF16-tier only; use --attention-precision bf16"
        );
        ensure!(
            self.draft_length.draft_context_window == 0,
            "LFM3 has no speculator draft context window"
        );
        let devices = self.devices();
        ensure!(
            self.draft.is_none() || devices.len() == 1,
            "{}",
            cuteafd_loader_lfm3::families::lfm3::draft::ONE_CARD
        );
        ensure!(
            devices.iter().all(|&id| id >= 0) && (devices.len() == 1 || devices[0] != devices[1]),
            "LFM3 needs distinct non-negative RTX ranks"
        );
        let requested_attention = cuteafd_loader_placement::placement::attention::parse(&self.attention_placement)
            .map_err(anyhow::Error::msg)?;
        let placement = lfm3_placement::EXECUTOR.check_attention(
            requested_attention,
            devices.len(),
            devices.len() == 2,
        )?;
        let attention_label = match placement {
            cuteafd_loader_placement::placement::AttentionPlacement::Heads => "heads",
            other => anyhow::bail!("unexpected LFM3 attention placement: {other}"),
        };
        cuteafd_core::concurrency::validate("lfm3", self.max_sequences as u64)?;
        let formats = KvFormats::resolve(Some(self.gqa_kv_cache), Some(self.swa_kv_cache))?;
        ensure!(
            self.draft.is_none() || formats.full.bms_layout().is_none(),
            "{}",
            cuteafd_loader_lfm3::families::lfm3::draft::NO_BMS
        );
        super::validate_bms_decode_rows(formats.full, self.decode_rows.as_option())?;
        self.prefix.resolve_entries(self.max_sequences);
        self.prefix.check_kv_tier(
            crate::shared::prefix::FamilyPrefixCapabilities::for_family("lfm3"),
            "lfm3",
            "LFM3",
        )?;
        let kv_tier_mode = self.prefix.kv_tier.into_mode();
        if kv_tier_mode.is_enabled() {
            ensure!(
                !self.api.sidecar.elastic_vmm_config().enabled,
                "LFM3 KV_TIER={} cannot combine with ELASTIC_VMM=on (#1521)",
                kv_tier_mode.label()
            );
            ensure!(
                self.prefix.prefix_cache_entries > 0,
                "LFM3 KV_TIER={} requires PREFIX_CACHE_ENTRIES > 0 (#1521)",
                kv_tier_mode.label()
            );
            ensure!(
                self.prefix.host_cache_bytes.enabled(),
                "LFM3 KV_TIER={} requires positive HOST_CACHE_BYTES for Host DDR5 KV pages and vaulted positional marks (#1521)",
                kv_tier_mode.label()
            );
        }
        let prefill = self.prefill()?;
        let decode_rows = self.resolved_decode_rows(devices.len())?;
        super::validate_bms_decode_rows(formats.full, Some(u32::try_from(decode_rows)?))?;
        if formats.full.bms_layout().is_some() {
            ensure!(
                self.decode_graph_buckets != crate::shared::decode_graph::DecodeGraphBuckets::On,
                "LFM3 BMS does not support --decode-graph-buckets=on (no *_live BMS twins)"
            );
        }
        cuteafd_bench::context::ResolvedSettings::prefill(prefill)
            .value("decode-rows", decode_rows)
            .value("decode-graphs", self.decode_graphs)
            .value("max-sequences", self.max_sequences)
            .value("gqa-kv-cache", formats.full.label())
            .value("swa-kv-cache", formats.sliding().label())
            .value("attention-placement", attention_label)
            .value("prefix-cache-entries", self.prefix.prefix_cache_entries)
            .publish();
        Ok((devices, formats, prefill, decode_rows, attention_label))
    }
}

fn file_sha256(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut file = std::fs::File::open(path)?;
    let mut digest = Sha256::new();
    std::io::copy(&mut file, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}

fn publish_provenance(
    args: &Args,
    runtime: &RuntimeInventory,
    admitted: &admission::Admitted,
    graph_policy: &[cuteafd_loader_placement::placement::graph_reserve::Resolved],
    formats: KvFormats,
    prefill: PrefillPlan,
    decode_rows: usize,
    attention: &str,
) -> Result<()> {
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_reconciliation_provenance": {
            "schema_version": 1,
            "family": "lfm3",
            "source_commit": cuteafd_core::build_identity().commit(),
            "source_dirty": cuteafd_core::build_identity().dirty(),
            "toolchain": crate::shared::BUILD_TOOLCHAIN,
            "native_sha256": file_sha256(&args.native_lib)?,
            "programs_sha256": file_sha256(&args.manifest)?,
            "layout": format!(
                "{} RTX/0 Sparks; {attention}; context/{}; slots/{}",
                runtime.gpus.len(),
                admitted.served_context,
                args.max_sequences
            ),
            "devices": runtime.gpus,
            "spark_world": 0,
            "prefill": {
                "unit_rows": prefill.unit_rows,
                "waves": prefill.waves,
                "span_rows": prefill.span_rows,
            },
            "decode_rows": decode_rows,
            "gqa_kv_cache": formats.full.label(),
            "swa_kv_cache": formats.sliding().label(),
            "decode_graphs": args.decode_graphs,
            "graph_basis": {
                "basis": "bytes",
                "reserve_policy": graph_policy,
            }
        }
    }));
    Ok(())
}

/// Prefix the engine's retained-owner inventory puts before each admitted owner ID.
const RETAINED: &str = "lfm3.retained.";

/// A drafter owner that the engine keeps on a card after the drafter has loaded. Its host mask row, the pinned
/// staging of its ordered uploads and what exists only while it loads are outside the comparison, on both sides.
fn kept_draft_owner(owner: &p::Allocation) -> bool {
    owner.location.domain == p::Domain::Device
        && matches!(owner.lifetime.last, p::Phase::Warmup | p::Phase::Ready | p::Phase::Growth)
}

/// The owners the plan admits by name and the engine must hold: a weight arena, an `lfm3.r*` device owner, a kept
/// drafter owner.
fn admitted_owner(owner: &p::Allocation) -> bool {
    owner.view.is_none()
        && owner.location.domain == p::Domain::Device
        && (owner.group == "weight arena"
            || owner.id.starts_with("lfm3.r")
            || (owner.id.starts_with("lfm3.draft.") && kept_draft_owner(owner)))
}

/// The receipts that must each be admitted: every owner the engine reports, and of the drafter's those it keeps.
fn retained_owner(owner: &p::Allocation) -> bool {
    owner.view.is_none() && (!owner.id.starts_with("lfm3.draft.") || kept_draft_owner(owner))
}

/// Reconcile the engine's physical device owners against the admitted plan
/// before readiness: every admitted weight arena, `lfm3.r*` device owner and
/// kept drafter owner is retained once, on its admitted GPU, at its admitted
/// bytes, and nothing else is. The alternating peer exchange receives into
/// `peer.recv.{slot}`; its slots together are the admitted `peer.recv` owner.
/// Selector, pinned upload and host owners are outside the engine census.
pub(super) fn reconcile_runtime_inventory(planned: &[p::Allocation], receipts: &[p::Receipt]) -> Result<()> {
    use std::collections::BTreeMap;
    let mut expected = BTreeMap::new();
    for owner in planned.iter().filter(|owner| admitted_owner(owner)) {
        ensure!(
            expected.insert(owner.id.as_str(), (owner.location, owner.bytes)).is_none(),
            "duplicate admitted LFM3 owner {}",
            owner.id
        );
    }
    let mut actual = BTreeMap::<String, (p::Location, u64)>::new();
    for receipt in receipts.iter().filter(|r| retained_owner(&r.allocation)) {
        let owner = &receipt.allocation;
        let id = owner.id.strip_prefix(RETAINED).unwrap_or(&owner.id);
        let id = match id.rsplit_once(".peer.recv.") {
            Some((rank, slot)) if slot.parse::<usize>().is_ok() => format!("{rank}.peer.recv"),
            _ => id.to_string(),
        };
        let (location, bytes) = actual.entry(id.clone()).or_insert((owner.location, 0));
        ensure!(*location == owner.location, "LFM3 retained owner {id} spans GPUs");
        *bytes = bytes
            .checked_add(owner.bytes)
            .context("LFM3 retained owner extent overflow")?;
    }
    let mut drift = Vec::new();
    for (id, &(location, bytes)) in &actual {
        match expected.get(id.as_str()) {
            None => drift.push(format!("{id} retains {bytes} B on {location:?} unadmitted")),
            Some(&(admitted_location, admitted)) if (admitted_location, admitted) != (location, bytes) => {
                drift.push(format!(
                    "{id} retains {bytes} B on {location:?}, admitted {admitted} B on {admitted_location:?}"
                ))
            }
            Some(_) => {}
        }
    }
    for (id, (_, bytes)) in &expected {
        if !actual.contains_key(*id) {
            drift.push(format!("{id} admitted {bytes} B but not retained"));
        }
    }
    ensure!(
        drift.is_empty(),
        "LFM3 runtime inventory differs from admission: {}",
        drift.join("; ")
    );
    Ok(())
}

fn scheduler_drafts(drafter: Option<&Drafter>) -> scheduler::Drafts {
    drafter.map_or(scheduler::Drafts::None, |drafter| scheduler::Drafts::Neural {
        depth: drafter.config.drafts(),
    })
}

/// What the server reports of the DFlash2 drafter (`/v1/stats`, bench reports): whole, on the one card.
pub(super) fn drafter_report(devices: &[i32], plan: &p::ResolvedPlan) -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{admitted, Kind, Placement};
    admitted(Kind::Dflash2, Placement::Whole, 0, devices, plan)
}

fn console_layout(
    args: &Args,
    model: &str,
    eos: &[u32],
    context: usize,
    prefill_rows: usize,
    decode_rows: usize,
    formats: KvFormats,
) -> console::Layout {
    use console::{Color::*, StepGroup};
    let gpus = 1 + usize::from(args.split_device.is_some());
    let mut layout = console::Layout::new("lfm3", model.into(), args.snapshot.clone());
    layout.hardware = console::hardware(gpus, 0, true);
    layout.split = (gpus == 2).then(|| "heads".into());
    layout.lanes = 1;
    layout.concurrency = args.max_sequences;
    layout.eos = eos.to_vec();
    layout.speculator = None;
    layout.steps = vec![
        StepGroup::new(
            "Decode step",
            "host clock",
            &[
                ("round.cycle", "step", Target),
                ("verify", "forward + head + selection", Target),
                ("emit", "accept + stream", Ink),
                ("commit", "commit kept rows", Accepted),
            ],
        ),
        StepGroup::admission(false),
    ];
    layout.extra = serde_json::json!({
        "prefill_rows": prefill_rows,
        "decode_rows": decode_rows,
        "context": context,
        "decode_graphs": args.decode_graphs,
        "gqa_kv_cache": formats.full.label(),
        "swa_kv_cache": formats.sliding().label(),
    });
    layout
}

pub async fn run(mut args: Args, loading: crate::shared::api::LoadingListener) -> Result<()> {
    let (devices, formats, prefill, decode_rows, attention_label) = args.validate_cpu()?;
    let unit_rows = usize::try_from(prefill.unit_rows)?;
    let lanes = args.max_sequences;
    let snapshot = args.snapshot.clone();
    let api = args.api.load()?;
    let encoding = Arc::new(Lfm3Encoding::from_snapshot(&snapshot)?);
    let eos = encoding.tokens().eos.clone();
    let model = args
        .model_id
        .clone()
        .or_else(|| cuteafd_api::openai::snapshot_model_id(&snapshot))
        .context("LFM3 snapshot without HF identity requires --model-id")?;
    let profile = ModelProfile::new(model, ModelEncoding::Lfm3(encoding));
    let (queue, mut receiver) = tokio::sync::mpsc::channel::<NativeRequest>(
        cuteafd_core::concurrency::queue_depth(lanes as u64) as usize,
    );
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let worker_stats = Arc::clone(&stats);
    let (send, receive) = tokio::sync::oneshot::channel::<Result<usize>>();
    let boot = args.clone();
    let worker = tokio::task::spawn_blocking(move || -> Result<()> {
        let mut ready = Some(send);
        let result = (|| -> Result<()> {
            cuteafd_bench::context::set_family("lfm3");
            let checkpoint = Checkpoint::open(&boot.snapshot)?;
            // SAFETY: the library survives every engine, copy owner and device stream.
            let library = Arc::new(unsafe { NativeLibrary::load(&boot.native_lib)? });
            library.cuda_set_device(boot.device)?;
            let manifest = programs::manifest(&boot.manifest)?;
            let ceiling = crate::shared::context::checkpoint_context(
                &boot.snapshot,
                &boot.manifest,
                "lfm3",
                boot.max_context.unwrap_or(0),
            )?;
            let context = ContextLimit::resolve(
                ceiling as u64,
                boot.max_context.filter(|&n| n > 0).map(|n| n as u64),
            );
            use cuteafd_loader_lfm3::serving_capacity::lfm3_graphs;
            use cuteafd_loader_placement::serving_capacity::peer_graph_host_hooks;
            let launch = lfm3_graphs::Launch {
                requested: boot.decode_graph_buckets.into(),
                decode_graphs: boot.decode_graphs,
                ranks: devices.len(),
                formats,
                context: context.maximum,
                prefill_rows: prefill.unit_rows,
                decode_rows,
                pool_tokens: boot.pool_tokens,
                peer_host_hooks: peer_graph_host_hooks(),
                drafter: boot.draft.is_some(),
            };
            let selection = lfm3_graphs::select(&launch, &checkpoint.snapshot, &manifest)?;
            let programs = library.programs()?.with_manifest_value(manifest)?;
            let drafter = boot.drafter(
                &cuteafd_loader_lfm3::families::lfm3::Config::parse(&checkpoint)?,
                formats,
                library.sm_count()?,
            )?;
            cuteafd_bench::context::set_resolved("prefix-draft",
                if drafter.as_ref().is_some_and(|drafter| drafter.mark_rings > 0) { "on" } else { "off" });
            let metadata = programs.family_metadata("lfm3")?;
            let (compiled_rows, compiled_heads) = programs::capacities(metadata)?;
            ensure!(
                unit_rows <= compiled_rows && decode_rows <= compiled_heads,
                "LFM3 requested rows ({unit_rows}) / decode_rows ({decode_rows}) exceed native capacities ({compiled_rows} / {compiled_heads})"
            );
            for &id in &devices {
                let gpu = library.cuda_device_info(id)?;
                ensure!(
                    gpu.cuda_available != 0
                        && gpu.integrated == 0
                        && (gpu.compute_capability_major, gpu.compute_capability_minor) == (12, 0),
                    "LFM3 requires a discrete SM120 RTX on every rank"
                );
            }
            if devices.len() == 2 {
                let probed = crate::shared::peer_split::probed_device(
                    &library,
                    devices[0],
                    Some(devices[1]),
                )?;
                ensure!(
                    probed == Some(devices[1]),
                    "LFM3 TP2 requires bidirectional GPU-to-GPU peer access between {} and {}",
                    devices[0],
                    devices[1]
                );
            }
            // Enforce native ABI and route thresholds before the pre-weight
            // measurement loads the selected modules. The admitted reserve
            // and module inventory must refer to the same graph mode.
            let probe_live = selection.live();
            if probe_live {
                super::live_rows::resolve_launch(
                    crate::shared::decode_graph::DecodeGraphBuckets::On,
                    crate::shared::decode_graph::DecodeGraphState::effective(
                        boot.decode_graphs, selection.reserves.iter().copied(),
                    ),
                    &programs,
                    devices.len(),
                    formats,
                    unit_rows,
                    decode_rows,
                )?;
            }
            let mut scratch = 0;
            let pre = RuntimeInventory::measure(
                &library,
                &devices,
                InventoryPhase::PreWeight,
                |id| {
                    let (rank, bytes) = programs::RankPrograms::load(
                        &programs,
                        devices.len(),
                        formats,
                        unit_rows,
                        ceiling,
                    )?;
                    // Include both replay modules in the same pre-weight sample as the target.
                    if drafter.is_some() {
                        let replay = programs::SpecPrograms::load(&programs, decode_rows)?;
                        if probe_live { replay.bind_live(&programs)?; }
                    }
                    if probe_live {
                        rank.bind_live(&programs, devices.len(), formats)?;
                    }
                    if let Some(layout) = formats.full.bms_layout() {
                        let device = crate::shared::memory::device::Device {
                            library: &library,
                            id,
                        };
                        let owner = crate::shared::bms_kernels::SealOwner::Rows {
                            layout,
                            kv_heads: 4 / devices.len(),
                            k_dim: 128,
                            v_dim: 128,
                        };
                        let _seals = crate::shared::bms_kernels::bind_seals(
                            device,
                            &programs,
                            &format!("lfm3_tp{}", devices.len()),
                            formats.full.program_suffix(),
                            owner,
                        )?;
                    }
                    scratch = scratch.max(bytes);
                    if devices.len() == 2 {
                        library.peer_exchange_initialize()?;
                        library.peer_abort_initialize()?;
                        if cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics() {
                            library.peer_diagnostic_initialize()?;
                        }
                    }
                    Ok(())
                },
            )?;
            let samples: Vec<(u64, u64)> = pre
                .gpus
                .iter()
                .map(|g| (g.free_bytes, g.total_bytes))
                .collect();
            // CUDA retains modules loaded by the probe. Both solves use their
            // measured residency, so a padded retry cannot overstate free bytes.
            let host = host_memory()?;
            let logical = cuteafd_ffi::coordinator_gpu_budget().map(|cap| cap.0);
            let (selected, admitted) = selection.solve(&launch, |candidate| {
                let admitted = admission::solve(
                    &checkpoint,
                    admission::Settings {
                        formats,
                        context,
                        pool: boot.pool_tokens,
                        slots: lanes,
                        rows: unit_rows,
                        head_rows: decode_rows,
                        prefix: &boot.prefix,
                        selector: boot.token_io.token_select,
                        graphs: &candidate.reserves,
                        drafter: drafter.as_ref(),
                    },
                    &samples,
                    logical,
                    host,
                    scratch,
                )?;
                Ok((admitted.plan.pool_tokens, admitted))
            })?;
            let live = selected.live();
            let graph_policy = selected.reserves;
            cuteafd_loader_placement::placement::reserve::log_plan(&admitted.plan, "lfm3");
            publish_provenance(
                &boot,
                &pre,
                &admitted,
                &graph_policy,
                formats,
                prefill,
                decode_rows,
                attention_label,
            )?;
            let sampled_free: Vec<u64> = pre.gpus.iter().map(|g| g.free_bytes).collect();
            pre.record("lfm3", &sampled_free);

            let mut engine = Engine::open(
                &programs,
                &checkpoint,
                &devices,
                formats,
                &admitted.capacity,
                live,
            )?;
            if let Some(drafter) = &drafter {
                engine.attach_drafter(&programs, drafter, live)?;
            }
            reconcile_runtime_inventory(
                &admitted.plan.facts.allocations,
                &engine.inventory(&devices)?.receipts,
            )?;
            if drafter.is_some() {
                crate::shared::draft::report::publish(drafter_report(&devices, &admitted.plan)?);
            }
            crate::shared::memory_report::release_load_staging(&library)?;
            engine.enable_graphs(&graph_policy)?;
            engine.prewarm_graphs(decode_rows)?;
            // `RankPrograms::load` binds all 15 CuTe AOT modules during
            // `RuntimeInventory::measure`, and `prewarm_graphs` runs Pass 0
            // (a 1-token dummy eager step + drain) when decode graphs and
            // `GRAPH_PREWARM` are both enabled. When either is disabled, run
            // `warm_eager_step()` explicitly before readiness so first-launch
            // modules, logit-widen paths, and library workspaces settle before
            // the primary model sizes KV and begins live serving.
            if !engine.graphs_enabled() || !crate::shared::decode_graph::prewarm_enabled() {
                engine.warm_eager_step()?;
            }
            let graph_reserve_str = if graph_policy.iter().all(|r| r.bytes == 0) {
                "0".to_string()
            } else {
                graph_policy
                    .iter()
                    .map(|r| r.bytes.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            };
            cuteafd_bench::context::ResolvedSettings::prefill(prefill)
                .value("decode-rows", decode_rows)
                .value("decode-graphs", boot.decode_graphs)
                .value("decode-graph-buckets", if live { "on" } else { "off" })
                .value("gpu-graph-reserve", graph_reserve_str)
                .value("max-sequences", lanes)
                .value("gqa-kv-cache", formats.full.label())
                .value("swa-kv-cache", formats.sliding().label())
                .value("attention-placement", attention_label)
                .value("prefix-cache-entries", boot.prefix.prefix_cache_entries)
                .value("max-context-tokens", admitted.served_context)
                .value("pool-tokens", admitted.plan.pool_tokens)
                .publish();
            let backend =
                Runtime::new(
                    engine,
                    decode_rows,
                    admitted.served_context,
                    admitted.host,
                    boot.prefill_packing,
                )?
                .with_planned_kv_tier_host(admitted.planned_kv_tier_host);
            let _coverage_session = backend.engine.graph_coverage.session();
            let mut media = MediaAdmission::new(EmbeddingCache::new(0), Encoder::Off, lanes);
            let length = boot.draft_length.clone();
            length.report_inactive(drafter.is_some());
            let drafts = scheduler_drafts(drafter.as_ref());
            scheduler::schedule(
                &backend,
                &boot.snapshot,
                &mut receiver,
                &worker_stats,
                lanes,
                drafts,
                length,
                eos,
                boot.decode_share,
                &boot.prefix,
                boot.loop_abort.config(),
                boot.token_io.token_select,
                &mut media,
                None,
                crate::shared::gpu_turn::primary_process_gpu_turn(boot.split_device.is_some()),
                || {
                    backend.engine.drain()?;
                    crate::shared::memory_report::reconcile::capture("ready");
                    RuntimeInventory::measure(
                        &library,
                        &devices,
                        InventoryPhase::PostLoad,
                        |_| Ok(()),
                    )?
                    .record("lfm3-serving-loaded", &[]);
                    if startup_probe_enabled() {
                        let census = backend.engine.inventory(&devices)?;
                        startup_probe(
                            &library,
                            &devices,
                            "lfm3/ready",
                            StartupEvidence {
                                census: Some(&census),
                                ..Default::default()
                            },
                        )?;
                    }
                    if let Some(send) = ready.take() {
                        let _ = send.send(Ok(admitted.served_context));
                    }
                    Ok(())
                },
            )
        })();
        crate::shared::serve::forward_initialization(
            result,
            ready.is_some(),
            "LFM3 initialization failed",
            |error| {
                ready
                    .take()
                    .expect("pending readiness")
                    .send(Err(error))
                    .map_err(|result| result.unwrap_err())
            },
        )
    });
    let context = receive
        .await
        .context("LFM3 worker exited before readiness")??;
    let limits = args.prefix.reserve.limits(context)?;
    let console_args = args.clone();
    let console_model = profile.id.clone();
    let console_eos = profile.eos_token_ids.clone();
    let hub = console::hub(args.console.console_text, move || {
        Ok(console_layout(
            &console_args,
            &console_model,
            &console_eos,
            context,
            unit_rows,
            decode_rows,
            formats,
        ))
    });
    let router = cuteafd_api::openai::router_for_model(
        queue,
        limits,
        stats,
        Duration::from_secs(25),
        hub.clone(),
        api.serve(profile, &snapshot)?,
    );
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    let mut worker = Some(worker);
    tokio::select! {
        result=api::serve_http(listener,api.app(router,hub),"lfm3")=>result?,
        _=api::watch_scheduler(&mut worker)=>unreachable!(),
    }
    api::finish_scheduler(&mut worker, "lfm3").await?;
    Ok(())
}

/// Configuration for running `LFM3` as an in-process sidecar sharing the
/// primary process's CUDA context, HTTP server, and auth/usage middleware.
#[derive(Debug, Clone)]
pub struct InProcessSidecarSpec {
    pub snapshot: PathBuf,
    pub draft: Option<PathBuf>,
    pub native_lib: PathBuf,
    pub manifest: PathBuf,
    pub device: i32,
    pub model_id: Option<String>,
    pub aliases: Vec<String>,
    pub pool_tokens: u64,
    pub max_sequences: usize,
    pub prefill_rows: Option<usize>,
    pub max_context_tokens: Option<usize>,
    pub gqa_kv_cache: GqaKvFormat,
    pub swa_kv_cache: KvPrecision,
    pub decode_graphs: bool,
    /// Shared paired-RTX GPU turn when co-resident with a 2-GPU TP2 primary
    /// engine (`None` on 1-GPU launches -> zero overhead).
    pub gpu_turn: Option<Arc<crate::shared::gpu_turn::GpuTurn>>,
}

impl InProcessSidecarSpec {
    pub fn from_args(
        args: &api::SidecarArgs,
        native_lib: PathBuf,
        manifest: PathBuf,
        default_device: i32,
    ) -> Result<Self> {
        let snapshot = args
            .lfm3_snapshot
            .clone()
            .context("--sidecar-lfm3-snapshot is required to start the LFM3 sidecar")?;
        let canonical = args.resolved_model_id();
        let aliases = args.resolved_aliases(&canonical)?;
        Ok(Self {
            snapshot,
            draft: args.lfm3_draft.clone(),
            native_lib,
            manifest,
            device: args.lfm3_device.unwrap_or(default_device),
            model_id: Some(canonical),
            aliases,
            pool_tokens: args.lfm3_pool_tokens,
            max_sequences: args.lfm3_max_sequences,
            prefill_rows: args.lfm3_prefill_rows,
            max_context_tokens: args.lfm3_max_context_tokens,
            gqa_kv_cache: args.lfm3_gqa_kv_cache,
            swa_kv_cache: args.lfm3_swa_kv_cache,
            decode_graphs: args.lfm3_decode_graphs,
            gpu_turn: None,
        })
    }

    pub fn with_gpu_turn(
        mut self,
        gpu_turn: Option<Arc<crate::shared::gpu_turn::GpuTurn>>,
    ) -> Self {
        self.gpu_turn = gpu_turn;
        self
    }

    pub fn validate_cpu(&self) -> Result<(KvFormats, PrefillPlan, usize, usize)> {
        ensure!(self.device >= 0, "LFM3 sidecar device must be non-negative");
        ensure!(
            self.pool_tokens >= 64 && self.pool_tokens % 64 == 0,
            "LFM3 sidecar pool_tokens ({}) must be a positive multiple of 64",
            self.pool_tokens
        );
        cuteafd_core::concurrency::validate("lfm3", self.max_sequences as u64)?;
        let formats = KvFormats::resolve(Some(self.gqa_kv_cache), Some(self.swa_kv_cache))?;
        // Unthrottled by default (4096 prefill rows); explicit prefill_rows passes through cleanly.
        let prefill = prefill_shape(
            0,
            LFM3.prefill_limits(),
            PrefillOverrides {
                unit_rows: self.prefill_rows.map(|rows| rows as u64),
                waves: Some(1),
                span_rows: None,
                reserve_rows: None,
            },
        )?;
        let decode_rows = cuteafd_loader_plan::plan::decode_rows::resolve(
            &LFM3,
            cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                requested: None,
                concurrency: self.max_sequences as u64,
                decode_lanes: 1,
                rtx_gpus: 1,
                draft_length: Some(0),
            },
        )? as usize;
        if formats.full.bms_layout().is_some() {
            ensure!(self.draft.is_none(), "{}", cuteafd_loader_lfm3::families::lfm3::draft::NO_BMS);
        }
        super::validate_bms_decode_rows(formats.full, Some(u32::try_from(decode_rows)?))?;
        let max_context = self
            .max_context_tokens
            .unwrap_or_else(|| usize::try_from(self.pool_tokens.min(262_144)).unwrap_or(262_144));
        ensure!(
            max_context >= 64 && max_context as u64 <= self.pool_tokens && max_context <= 262_144,
            "LFM3 sidecar max_context ({max_context}) must be in 64..=min(pool_tokens, 262144)"
        );
        Ok((formats, prefill, decode_rows, max_context))
    }
}

/// The launcher plans a static sidecar before choosing its physical GPU. Startup repeats
/// this same TP1 solve with the selected card's actual free memory and kernel scratch.
struct StaticSidecarPlan {
    launch: lfm3_graphs::Launch,
    selection: lfm3_graphs::Selection,
    context: ContextLimit,
    slots: usize,
    prefix: PrefixArgs,
    drafter: Option<Drafter>,
}

impl StaticSidecarPlan {
    fn new(spec: &InProcessSidecarSpec, checkpoint: &Checkpoint, sms: usize) -> Result<Self> {
        let (formats, prefill, decode_rows, max_context) = spec.validate_cpu()?;
        let ceiling = crate::shared::context::checkpoint_context_config(
            &checkpoint.config, &spec.manifest, "lfm3", max_context,
        )?;
        let context = ContextLimit::resolve(ceiling as u64, Some(max_context as u64));
        let launch = lfm3_graphs::Launch {
            requested: crate::shared::decode_graph::DecodeGraphBuckets::Off.into(),
            decode_graphs: spec.decode_graphs,
            ranks: 1,
            formats,
            context: context.maximum,
            prefill_rows: prefill.unit_rows,
            decode_rows,
            pool_tokens: Some(spec.pool_tokens),
            peer_host_hooks: cuteafd_loader_placement::serving_capacity::peer_graph_host_hooks(),
            drafter: spec.draft.is_some(),
        };
        let selection = lfm3_graphs::static_sidecar(&launch)?;
        let slots = spec.max_sequences;
        let prefix = PrefixArgs::sidecar_device_only(slots);
        let drafter = spec.draft.as_deref().map(|snapshot| {
            let config = cuteafd_loader_lfm3::families::lfm3::Config::parse(checkpoint)?;
            Drafter::open_at(&config, &spec.snapshot, &draft::DraftRequest {
                snapshot,
                ranks: 1,
                context_slots: slots,
                sequences: draft::batch_sequences(slots),
                fp8: None,
                kv_cache: cuteafd_core::WindowedPlaneKvLayout::Fp8,
                prefix_rings: prefix.keeps_draft(),
                sms,
            })
        }).transpose()?;
        Ok(Self { launch, selection, context, slots, prefix, drafter })
    }

    fn admit(&self, checkpoint: &Checkpoint, samples: &[(u64, u64)], logical: Option<u64>,
        host: crate::shared::prefix::budget::HostMemory, scratch: usize) -> Result<admission::Admitted> {
        // Keep the process cap and padding. Primary KV limits do not apply to this pinned pool.
        let mut policy = cuteafd_core::memory_policy::MemoryPolicy::current();
        policy.kv_target = None;
        policy.kv_min = None;
        policy.kv_max = None;
        // A TP1 sidecar always uses the padded graph policy. No TP2 live fallback is needed.
        policy.scoped(|| admission::solve(
            checkpoint,
            admission::Settings {
                formats: self.launch.formats,
                context: self.context,
                pool: self.launch.pool_tokens,
                slots: self.slots,
                rows: usize::try_from(self.launch.prefill_rows)?,
                head_rows: self.launch.decode_rows,
                prefix: &self.prefix,
                selector: SelectPlacement::Device,
                graphs: &self.selection.reserves,
                drafter: self.drafter.as_ref(),
            },
            samples, logical, host, scratch,
        ))
    }
}

/// Price the sidecar in isolation. The launcher deducts its retained owners from
/// each candidate's headroom alongside the primary plan and other sidecars.
pub fn static_sidecar_sizing(
    args: &api::SidecarArgs, layout: &cuteafd_loader_plan::plan::layout::LayoutOptions, physical_sms: &[u32],
) -> Result<Vec<Lfm3Sizing>> {
    use cuteafd_loader_placement::placement::planner::serving::{
        SM120_BLAS_HANDLE_BYTES, SM120_BLAS_INIT_BYTES, SM120_EAGER_BLAS_EXTRA_BYTES,
    };
    let ranks = layout.rtx_bytes.len();
    ensure!(physical_sms.is_empty() || physical_sms.len() == ranks,
        "--sidecar-lfm3-sms needs one SM count per coordinator GPU ({ranks})");
    let manifest_path = layout.workspace_manifest.clone().unwrap_or_else(|| "/opt/cuteafd/share/PROGRAMS.json".into());
    let spec = InProcessSidecarSpec::from_args(args, PathBuf::new(), manifest_path, 0)?;
    let checkpoint = Checkpoint::open(&spec.snapshot)?;
    let manifest = programs::manifest(&spec.manifest)?;
    // Solve against the largest card in isolation so an ineligible smaller
    // candidate cannot veto the larger one. The launcher checks actual headroom.
    let capacity = *layout.rtx_bytes.iter().max().context("LFM3 sidecar needs an RTX")?;
    let (total, available) = cuteafd_loader_plan::plan::layout::recipe_host_memory(layout)?;
    let host = crate::shared::prefix::budget::HostMemory { total, available };
    let mut sizes: Vec<Lfm3Sizing> = Vec::with_capacity(ranks);
    for rank in 0..ranks {
        let sms = physical_sms.get(rank).copied().unwrap_or_else(|| layout.coordinator_sms(rank));
        ensure!(sms > 0, "LFM3 sidecar needs a positive SM count for coordinator {rank}");
        if let Some(size) = sizes.iter().find(|size| size.sms == sms) {
            sizes.push(size.clone());
            continue;
        }
        let plan = StaticSidecarPlan::new(&spec, &checkpoint, sms as usize)?;
        let native = programs::serving_inventory(&manifest, 1, plan.launch.formats,
            plan.drafter.as_ref().map(|_| plan.launch.decode_rows))?;
        ensure!(plan.launch.prefill_rows <= native.rows as u64 && plan.launch.decode_rows <= native.head_rows,
            "LFM3 sidecar rows exceed native capacities");
        let admitted = plan.admit(&checkpoint, &[(capacity, capacity)], None, host, native.scratch_bytes)?;
        let (weights_bytes, kv_bytes, workspace_bytes, graphs_bytes) =
            sidecar_owner_bytes(&admitted.plan, &plan.selection.reserves);
        // The target is pure CuTe. Only the drafter's BF16 vocabulary
        // projection opens a cuBLAS handle, before the primary samples VRAM.
        let dflash2 = plan.drafter.is_some();
        sizes.push(Lfm3Sizing {
            sms,
            pool_tokens: admitted.plan.pool_tokens,
            max_sequences: plan.slots,
            prefill_rows: admitted.capacity.rows,
            dflash2,
            blas_handle_bytes: if dflash2 { SM120_BLAS_HANDLE_BYTES } else { 0 },
            blas_init_bytes: if dflash2 { SM120_BLAS_INIT_BYTES + SM120_EAGER_BLAS_EXTRA_BYTES } else { 0 },
            weights_bytes, kv_bytes, workspace_bytes, graphs_bytes,
        });
    }
    Ok(sizes)
}

fn sidecar_owner_bytes(plan: &p::ResolvedPlan, graph_policy: &[cuteafd_loader_placement::placement::graph_reserve::Resolved])
    -> (u64, u64, u64, u64) {
    use cuteafd_core::memory_layout::Category;
    let mut weights_bytes = 0u64;
    let mut kv_bytes = 0u64;
    let mut workspace_bytes = 0u64;
    for owner in plan.facts.allocations.iter().filter(|owner| {
        // The primary samples after the drafter has retired its load staging.
        retained_owner(owner) && owner.location.domain == p::Domain::Device
    }) {
        match owner.category {
            Category::Weights | Category::Embedding | Category::Experts | Category::Drafter => {
                weights_bytes = weights_bytes.saturating_add(owner.bytes);
            }
            Category::Kv | Category::Prefix => {
                kv_bytes = kv_bytes.saturating_add(owner.bytes);
            }
            _ => {
                workspace_bytes = workspace_bytes.saturating_add(owner.bytes);
            }
        }
    }
    let graphs_bytes: u64 = graph_policy.iter().map(|r| r.bytes).sum();
    (weights_bytes, kv_bytes, workspace_bytes, graphs_bytes)
}

/// Named device owner breakdown derived from an admitted LFM3 plan (`other_bytes == 0`),
/// separating admitted graph reserve (`graphs_bytes`) from actually resident graph bytes.
pub(super) fn sidecar_owner_accounting(
    plan: &p::ResolvedPlan,
    graph_policy: &[cuteafd_loader_placement::placement::graph_reserve::Resolved],
    rank: &super::rank::Rank<'_>,
    graphs_resident_bytes: Option<(u64, u64)>,
    graph_namespace: Option<String>,
) -> crate::shared::memory_report::reconcile::SidecarOwnerAccounting {
    let (weights_bytes, kv_bytes, workspace_bytes, graphs_bytes) = sidecar_owner_bytes(plan, graph_policy);
    // The primary samples after static sidecar warmup. Transfer only retained allocations
    // and resident graphs to sidecar owners. Shared cuBLAS modules stay in that sample.
    let pre_primary_baseline_bytes = weights_bytes
        .saturating_add(kv_bytes)
        .saturating_add(workspace_bytes)
        .saturating_add(graphs_resident_bytes.map_or(0, |(level, _)| level));
    crate::shared::memory_report::reconcile::SidecarOwnerAccounting {
        sidecar: "lfm3".into(),
        device: rank.stream.device.id,
        weights_bytes,
        kv_bytes,
        workspace_bytes,
        graphs_bytes,
        graphs_resident_bytes,
        graph_namespace,
        other_bytes: 0,
        pool_tokens: plan.pool_tokens,
        served_context: usize::try_from(plan.served_context()).unwrap_or(0),
        pre_primary_baseline_bytes,
        // DFlash2 creates its BF16 vocabulary handle before primary admission. Charging
        // EAGER module initialization again would also trim the primary KV pool twice.
        pre_primary_cublas_initialized: rank.spec.as_ref().is_some_and(|spec| spec.drafter.has_blas_vocabulary_head()),
        ..Default::default()
    }
}

/// Live RAII handle for a running in-process LFM3 sidecar.
/// Dropping closes its scheduler queue and releases its memory telemetry guard.
pub struct RunningLfm3Sidecar {
    entry: cuteafd_api::sidecar::SidecarEntry,
    health: api::EngineHealth,
    _telemetry: crate::shared::memory_report::reconcile::SidecarMemoryTelemetryGuard,
    watcher: tokio::task::JoinHandle<()>,
}

impl RunningLfm3Sidecar {
    pub fn entry(&self) -> cuteafd_api::sidecar::SidecarEntry {
        self.entry.clone()
    }

    pub fn health(&self) -> &api::EngineHealth {
        &self.health
    }
}

impl Drop for RunningLfm3Sidecar {
    fn drop(&mut self) {
        self.watcher.abort();
    }
}

/// Retire the in-process LFM3 sidecar backend after `schedule_sidecar` exits.
///
/// Any runtime error, panic, or failed graph drain quarantines both the backend
/// (leaving its GPU buffers, streams, and graph banks leaked in `ManuallyDrop`)
/// AND the sidecar's [`NativeLibrary`] (so `NativeLibrary::drop` never frees
/// H2D staging or `dlclose`s kernels) rather than invoking `cudaFree` /
/// `cudaStreamSynchronize` while the primary model continues serving on the
/// shared CUDA context. Only a clean shutdown drops the backend, taking
/// `GpuTurn::media()` first on 2-GPU TP2 primaries.
fn retire_sidecar_backend<T>(
    mut backend: std::mem::ManuallyDrop<T>,
    library: Option<&NativeLibrary>,
    drain_faulted: bool,
    schedule_ok: bool,
    gpu_turn: Option<&crate::shared::gpu_turn::GpuTurn>,
) -> bool {
    if drain_faulted || !schedule_ok {
        if let Some(lib) = library {
            lib.quarantine_module_after_failed_drain();
        }
        tracing::error!(
            drain_faulted,
            schedule_ok,
            "quarantining LFM3 sidecar GPU storage and native library after fault to protect shared CUDA context"
        );
        return false;
    }
    let _teardown_turn = gpu_turn.map(crate::shared::gpu_turn::GpuTurn::media);
    // SAFETY: schedule exited cleanly and no drain fault occurred; drop once.
    unsafe { std::mem::ManuallyDrop::drop(&mut backend) };
    true
}

/// Bounded stream drain timeout for clean elastic LFM3 sidecar worker retirement (well within
/// the primary coordinator's 5 s deterministic shutdown thread-join budget).
const ELASTIC_RETIRE_DRAIN_TIMEOUT: Duration = Duration::from_millis(500);

/// Retire an elastic LFM3 sidecar worker after `schedule_sidecar` exits:
/// - On clean exit without a prior graph drain fault, runs a deadline-bounded stream drain under
///   `SidecarStreamRegistry::retire_drained`. If that drain times out or fails, `retire_drained`
///   marks the slot `Faulted`, `worker_health` records the failure, and `retire_sidecar_backend`
///   retains/quarantines `backend` (in `ManuallyDrop`) + `library` instead of destroying live CUDA
///   resources still referenced by pending work.
/// - On scheduler error, panic, or prior graph drain fault, marks the slot `Faulted` and
///   quarantines `backend` + `library` immediately.
#[allow(clippy::too_many_arguments)]
fn retire_elastic_sidecar_worker<T, F>(
    stream_registry: &crate::shared::elastic_vmm::SidecarStreamRegistry,
    slot_id: u32,
    backend: std::mem::ManuallyDrop<T>,
    library: Option<&NativeLibrary>,
    worker_health: &api::EngineHealth,
    schedule_result: &Result<()>,
    mut drain_faulted: bool,
    drain_bounded: F,
) -> bool
where
    F: FnOnce(&T) -> Result<()>,
{
    if schedule_result.is_ok() && !drain_faulted {
        if let Err(err) = stream_registry.retire_drained(slot_id, || drain_bounded(&*backend)) {
            drain_faulted = true;
            worker_health.record_failure(format!(
                "elastic LFM3 sidecar retirement stream drain failed: {err:#}"
            ));
            tracing::error!(
                slot_id,
                %err,
                "elastic LFM3 sidecar failed to drain streams during retirement; marking slot faulted and retaining backend"
            );
        }
    } else {
        let reason = match schedule_result {
            Err(err) => format!("elastic LFM3 sidecar stopped with error: {err:#}"),
            Ok(()) => "elastic LFM3 sidecar graph drain faulted".into(),
        };
        stream_registry.mark_faulted(slot_id, reason);
    }
    retire_sidecar_backend(
        backend,
        library,
        drain_faulted,
        schedule_result.is_ok(),
        None,
    )
}

/// Boot an in-process LFM3 sidecar engine BEFORE the primary model loads so
/// both share one CUDA context and the primary model's pre-weight VRAM sample
/// automatically reflects LFM3's exact admitted footprint.
pub async fn spawn_in_process_sidecar(spec: InProcessSidecarSpec) -> Result<RunningLfm3Sidecar> {
    spec.validate_cpu()?;
    let lanes = spec.max_sequences;
    let snapshot = spec.snapshot.clone();
    let encoding = Arc::new(Lfm3Encoding::from_snapshot(&snapshot)?);
    let eos = encoding.tokens().eos.clone();
    let model_id = spec
        .model_id
        .clone()
        .or_else(|| cuteafd_api::openai::snapshot_model_id(&snapshot))
        .context("LFM3 sidecar snapshot without HF identity requires --sidecar-lfm3-model-id")?;
    let mut profile = ModelProfile::new(model_id.clone(), ModelEncoding::Lfm3(encoding));
    profile = profile.with_tokenizer(&snapshot)?;
    let health = api::EngineHealth::new();
    profile.engine_health = Some(health.witness());

    let (queue, mut receiver) = tokio::sync::mpsc::channel::<NativeRequest>(
        cuteafd_core::concurrency::queue_depth(lanes as u64) as usize,
    );
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let worker_stats = Arc::clone(&stats);
    let totals = Arc::new(console::EngineTotals::new());
    let worker_totals = Arc::clone(&totals);
    let worker_health = health.clone();
    let drain_faulted = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let worker_drain_faulted = Arc::clone(&drain_faulted);

    type ReadyPayload = (
        usize,
        crate::shared::memory_report::reconcile::SidecarMemoryTelemetryGuard,
    );
    let (send, receive) = tokio::sync::oneshot::channel::<Result<ReadyPayload>>();
    let boot = spec.clone();

    let worker = tokio::task::spawn_blocking(move || -> Result<()> {
        // Scope all four per-engine boundaries to this sidecar thread:
        // 1. Console totals & event suppression (never touches primary PRODUCER)
        // 2. Per-engine health (never touches primary cuteafd_transport::health)
        // 3. Fatal drain policy (faults sidecar + quarantines storage, never abort())
        // 4. Isolated decode-graph DeviceCache namespace on the shared physical GPU
        let _console_guard = console::scope_sidecar(worker_totals);
        let _health_guard = api::scope_engine_health(worker_health.clone());
        let fault_health = worker_health.clone();
        let fault_flag = worker_drain_faulted.clone();
        let _drain_guard = crate::shared::decode_graph::scope_fatal_drain_policy(
            crate::shared::decode_graph::FatalDrainPolicy::FaultEngine(Arc::new(
                move |site, error| {
                    fault_flag.store(true, std::sync::atomic::Ordering::Release);
                    fault_health.record_failure(format!(
                        "sidecar lfm3 graph drain failed at {site}: {error:#}"
                    ));
                },
            )),
        );
        let _graph_ns_guard =
            crate::shared::decode_graph::device::scope_device_namespace("sidecar/lfm3");

        let mut ready = Some(send);
        let result = (|| -> Result<()> {
            let devices = vec![boot.device];
            let checkpoint = Checkpoint::open(&boot.snapshot)?;
            // SAFETY: library survives every engine, copy owner and device stream on this thread.
            let library = Arc::new(unsafe { NativeLibrary::load(&boot.native_lib)? });
            library.cuda_set_device(boot.device)?;
            let manifest = programs::manifest(&boot.manifest)?;
            let plan = StaticSidecarPlan::new(&boot, &checkpoint, library.sm_count()?)?;
            let formats = plan.launch.formats;
            let decode_rows = plan.launch.decode_rows;
            let unit_rows = usize::try_from(plan.launch.prefill_rows)?;
            let ceiling = usize::try_from(plan.context.maximum)?;
            let programs = library.programs()?.with_manifest_value(manifest)?;
            let metadata = programs.family_metadata("lfm3")?;
            let (compiled_rows, compiled_heads) = programs::capacities(metadata)?;
            ensure!(
                unit_rows <= compiled_rows && decode_rows <= compiled_heads,
                "LFM3 sidecar requested rows ({unit_rows}) / decode_rows ({decode_rows}) exceed native capacities ({compiled_rows} / {compiled_heads})"
            );
            let gpu = library.cuda_device_info(boot.device)?;
            ensure!(
                gpu.cuda_available != 0
                    && gpu.integrated == 0
                    && (gpu.compute_capability_major, gpu.compute_capability_minor) == (12, 0),
                "LFM3 sidecar requires a discrete SM120 RTX GPU (device {})",
                boot.device
            );

            let mut scratch = 0;
            let pre = RuntimeInventory::measure(
                &library,
                &devices,
                InventoryPhase::PreWeight,
                |_| {
                    let (_rank, bytes) =
                        programs::RankPrograms::load(&programs, 1, formats, unit_rows, ceiling)?;
                    if plan.drafter.is_some() {
                        programs::SpecPrograms::load(&programs, decode_rows)?;
                    }
                    scratch = scratch.max(bytes);
                    Ok(())
                },
            )?;
            let samples: Vec<(u64, u64)> = pre
                .gpus
                .iter()
                .map(|g| (g.free_bytes, g.total_bytes))
                .collect();
            let host = host_memory()?;
            let logical = cuteafd_ffi::coordinator_gpu_budget().map(|cap| cap.0);

            let admitted = plan.admit(&checkpoint, &samples, logical, host, scratch)?;
            let live = plan.selection.live();
            let graph_policy = plan.selection.reserves;
            let prefix_args = plan.prefix;
            let drafter = plan.drafter;

            // Tag every LFM3 sidecar device allocation under an explicit owner scope.
            let _ledger_owner = cuteafd_ffi::memory_ledger::owner("sidecar/lfm3");
            let mut engine = Engine::open(
                &programs,
                &checkpoint,
                &devices,
                formats,
                &admitted.capacity,
                live,
            )?;
            if let Some(drafter) = &drafter {
                engine.attach_drafter(&programs, drafter, live)?;
            }
            reconcile_runtime_inventory(
                &admitted.plan.facts.allocations,
                &engine.inventory(&devices)?.receipts,
            )?;
            crate::shared::memory_report::release_load_staging(&library)?;
            engine.enable_graphs(&graph_policy)?;
            engine.prewarm_graphs(decode_rows)?;
            // `RankPrograms::load` binds all 15 CuTe AOT modules during
            // `RuntimeInventory::measure`, and `prewarm_graphs` runs Pass 0
            // (a 1-token dummy eager step + drain) when decode graphs and
            // `GRAPH_PREWARM` are both enabled. When either is disabled, run
            // `warm_eager_step()` explicitly before readiness so first-launch
            // modules, logit-widen paths, and library workspaces settle before
            // the primary model sizes KV and begins live serving.
            if !engine.graphs_enabled() || !crate::shared::decode_graph::prewarm_enabled() {
                engine.warm_eager_step()?;
            }

            let sidecar_graph_resident = crate::shared::decode_graph::device::snapshots_for_namespace("sidecar/lfm3")
                .into_iter()
                .find(|sample| sample.device == boot.device)
                .map(|sample| (sample.level.unwrap_or(sample.charged), sample.charged));
            let accounting = sidecar_owner_accounting(
                &admitted.plan,
                &graph_policy,
                &engine.ranks[0],
                sidecar_graph_resident,
                Some("sidecar/lfm3".into()),
            );
            let total_mib = accounting.total_bytes() / (1 << 20);
            tracing::info!(
                model = %model_id,
                device = boot.device,
                pool_tokens = accounting.pool_tokens,
                served_context = accounting.served_context,
                total_mib,
                dflash2 = drafter.is_some(),
                weights_mib = accounting.weights_bytes / (1 << 20),
                kv_mib = accounting.kv_bytes / (1 << 20),
                graphs_mib = accounting.graphs_bytes / (1 << 20),
                "in-process LFM3 sidecar admitted (shared CUDA context)"
            );
            let telemetry_guard =
                crate::shared::memory_report::reconcile::record_sidecar_owners(accounting)?;
            let mut telemetry_slot = Some(telemetry_guard);

            let backend = std::mem::ManuallyDrop::new(Runtime::new(
                engine,
                decode_rows,
                admitted.served_context,
                admitted.host,
                crate::shared::prefill_packing::PackingMode::Unrestricted,
            )?);
            let mut media = MediaAdmission::new(EmbeddingCache::new(0), Encoder::Off, lanes);
            let length = DraftLength::default();
            let served_context = admitted.served_context;
            let sidecar_turn = boot.gpu_turn.clone();
            let schedule_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                scheduler::schedule_sidecar(
                    &*backend,
                    &boot.snapshot,
                    &mut receiver,
                    &worker_stats,
                    lanes,
                    scheduler_drafts(drafter.as_ref()),
                    length,
                    eos,
                    DecodeShareArgs { decode_share: 0.2 },
                    &prefix_args,
                    LoopAbortArgs::default().config(),
                    SelectPlacement::Device,
                    &mut media,
                    None,
                    sidecar_turn,
                    || {
                        backend.engine.drain()?;
                        if let Some(send) = ready.take() {
                            let guard = telemetry_slot
                                .take()
                                .context("sidecar telemetry guard already moved")?;
                            let _ = send.send(Ok((served_context, guard)));
                        }
                        Ok(())
                    },
                )
            }))
            .unwrap_or_else(|_| {
                worker_health.record_failure("LFM3 sidecar scheduler panicked");
                Err(anyhow::anyhow!("LFM3 sidecar scheduler panicked"))
            });
            // Quarantine LFM3 GPU storage (and NativeLibrary staging/DSO) on ANY
            // runtime fault, panic, or failed drain so destructors never invoke
            // cudaFree/device syncs while the primary model continues serving on
            // the shared CUDA context. On clean TP2 teardown, release both
            // `backend` and `library` while holding `GpuTurn::media()`.
            let retired = retire_sidecar_backend(
                backend,
                Some(&library),
                worker_drain_faulted.load(std::sync::atomic::Ordering::Acquire),
                schedule_result.is_ok(),
                boot.gpu_turn.as_deref(),
            );
            if retired {
                let _library_turn = boot
                    .gpu_turn
                    .as_deref()
                    .map(crate::shared::gpu_turn::GpuTurn::media);
                drop(programs);
                drop(library);
            }
            schedule_result
        })();
        crate::shared::serve::forward_initialization(
            result,
            ready.is_some(),
            "LFM3 sidecar initialization failed",
            |error| {
                ready
                    .take()
                    .expect("pending sidecar readiness")
                    .send(Err(error))
                    .map_err(|result| result.unwrap_err())
            },
        )
    });

    let (context, telemetry_guard) = receive
        .await
        .context("LFM3 sidecar worker exited before readiness")??;
    let limits = cuteafd_api::openai::NativeLimits::new(
        u32::try_from(context).context("LFM3 sidecar context exceeds u32")?,
        cuteafd_api::openai::DEFAULT_MAX_OUTPUT_TOKENS,
    )?;

    let totals_for_stats = Arc::clone(&totals);
    let stats_extra: Arc<dyn Fn() -> serde_json::Value + Send + Sync> = Arc::new(move || {
        serde_json::json!({
            "totals": totals_for_stats.snapshot(),
            "memory": crate::shared::memory_report::reconcile::sidecar_owners_snapshot("lfm3"),
            "graph_cache": crate::shared::decode_graph::device::snapshots_for_namespace("sidecar/lfm3"),
        })
    });

    let entry = cuteafd_api::sidecar::SidecarEntry::from_native_engine(
        queue,
        limits,
        stats,
        Duration::from_secs(25),
        profile,
        spec.aliases,
        Some(snapshot),
        Some(stats_extra),
    );
    let watcher = tokio::spawn(api::watch_sidecar_scheduler(worker, health.clone()));

    Ok(RunningLfm3Sidecar {
        entry,
        health,
        _telemetry: telemetry_guard,
        watcher,
    })
}

/// Prepare an elastic VMM in-process LFM3 sidecar plan purely on CPU (0 B physical GPU VRAM
/// allocated!). Computes exact `sidecar_va["lfm3"]` fixed-offset slices, pinned host weight
/// mirror bytes, and `SidecarSlotSpec`, returning an [`ElasticSidecarPlan`] that `serve-qwen4`
/// binds to `NativeElasticVmmPool::reserve_sidecar` and spawns on its own independent OS thread.
pub fn prepare_elastic_sidecar_plan(
    spec: InProcessSidecarSpec,
    elastic_cfg: crate::shared::elastic_vmm::ElasticVmmConfig,
) -> Result<crate::shared::elastic_vmm::ElasticSidecarPlan> {
    use crate::shared::elastic_vmm::{
        BoundedSidecarThread, ElasticSidecarBinding, ElasticSidecarHandle, ElasticSidecarPlan,
        SidecarPriority, SidecarSlotSpec,
    };
    use cuteafd_loader_lfm3::serving_capacity::lfm3_graphs;
    use cuteafd_loader_placement::serving_capacity::peer_graph_host_hooks;

    ensure!(spec.draft.is_none(), "LFM3 sidecar drafting needs ELASTIC_VMM=off");
    elastic_cfg.validate()?;
    let (formats, prefill, decode_rows, max_context) = spec.validate_cpu()?;
    ensure!(
        formats.full.bms_layout().is_none(),
        "ELASTIC_VMM=on LFM3 sidecar requires non-BMS full KV format (use fp8, bf16, i8, i8:i4, or i4)"
    );
    let unit_rows = usize::try_from(prefill.unit_rows)?;
    let lanes = spec.max_sequences;
    let pages = usize::try_from(spec.pool_tokens / 64)?;
    let checkpoint = Checkpoint::open(&spec.snapshot)?;
    let cfg = cuteafd_loader_lfm3::families::lfm3::Config::parse(&checkpoint)?;
    let manifest = programs::manifest(&spec.manifest)?;
    let inv = programs::inventory(&manifest, 1, formats)?;
    let scratch = inv.scratch_bytes;
    let weights_layout = super::weights::PinnedWeightMirror::plan_layout(&checkpoint, 0, 1)?;
    let cache_layout = super::storage::CacheLayout::new(&cfg, formats, 1, unit_rows, pages, lanes)?;
    let prefix_args = PrefixArgs::sidecar_device_only(lanes);
    let mark_slots = prefix_args
        .mark_rule_with_host(lanes, false)
        .slots(cache_layout.mark_bytes);
    let kv_paged_bytes = cuteafd_loader_lfm3::placement::families::lfm3::full_kv_backing(
        cache_layout.page_bytes,
        cache_layout.pages,
    )?;
    let kv_live_bytes = cache_layout.active;
    let kv_marks_bytes = mark_slots
        .checked_mul(cache_layout.mark_bytes)
        .context("LFM3 elastic mark bytes overflow")?;
    let ws_layout = cuteafd_loader_lfm3::families::lfm3::workspace::workspace_layout(
        0,
        1,
        unit_rows,
        max_context,
        decode_rows,
        formats,
        scratch,
    )?;
    let logits_bytes = decode_rows
        .checked_mul(128_000)
        .and_then(|n| n.checked_mul(4))
        .context("LFM3 elastic logits bytes overflow")?;
    let slices = super::engine::ElasticArenaSlices::compute(
        weights_layout.bytes(),
        kv_paged_bytes,
        kv_live_bytes,
        kv_marks_bytes,
        ws_layout.bytes(),
        logits_bytes,
        elastic_cfg.slab_bytes(),
    )?;

    let ceiling = crate::shared::context::checkpoint_context(
        &spec.snapshot,
        &spec.manifest,
        "lfm3",
        max_context,
    )?;
    let context = ContextLimit::resolve(ceiling as u64, Some(max_context as u64));
    let launch = lfm3_graphs::Launch {
        requested: crate::shared::decode_graph::DecodeGraphBuckets::Off.into(),
        decode_graphs: spec.decode_graphs,
        ranks: 1,
        formats,
        context: context.maximum,
        prefill_rows: prefill.unit_rows,
        decode_rows,
        pool_tokens: Some(spec.pool_tokens),
        peer_host_hooks: peer_graph_host_hooks(),
        drafter: false,
    };
    let selection = lfm3_graphs::select(&launch, &checkpoint.snapshot, &manifest)?;
    let graph_policy = selection.reserves.clone();
    let graphs_bytes: u64 = graph_policy.iter().map(|r| r.bytes).sum();
    let host_mirror_bytes = weights_layout.bytes() as u64;

    let slot_spec = SidecarSlotSpec {
        slot_id: 0,
        sidecar_id: "lfm3".into(),
        priority: SidecarPriority::ActiveLlm,
        slot_bytes: slices.slot_bytes,
        active_weights_bytes: slices.active_weights_bytes,
        active_kv_bytes: slices.active_kv_bytes,
        active_workspace_bytes: slices.active_workspace_bytes,
        static_graph_and_const_bytes: graphs_bytes,
        graphs_bytes,
        graphs_resident_bytes: None,
        graph_namespace: Some("sidecar/lfm3".into()),
        host_weights_mirror_bytes: host_mirror_bytes,
        pool_tokens: spec.pool_tokens,
        served_context: max_context,
    };
    let host_mirror = crate::shared::prefix::budget::SidecarHostMirror {
        sidecar_id: "lfm3".into(),
        bytes: host_mirror_bytes,
    };
    let device = spec.device;

    let spawn = Box::new(move |binding: ElasticSidecarBinding| -> Result<ElasticSidecarHandle> {
        let snapshot = spec.snapshot.clone();
        let encoding = Arc::new(Lfm3Encoding::from_snapshot(&snapshot)?);
        let eos = encoding.tokens().eos.clone();
        let model_id = spec
            .model_id
            .clone()
            .or_else(|| cuteafd_api::openai::snapshot_model_id(&snapshot))
            .context("LFM3 sidecar snapshot without HF identity requires --sidecar-lfm3-model-id")?;
        let mut profile = ModelProfile::new(model_id.clone(), ModelEncoding::Lfm3(encoding));
        profile = profile.with_tokenizer(&snapshot)?;
        let health = api::EngineHealth::new();
        profile.engine_health = Some(health.witness());

        let (queue, mut receiver) = tokio::sync::mpsc::channel::<NativeRequest>(
            cuteafd_core::concurrency::queue_depth(lanes as u64) as usize,
        );
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let worker_stats = Arc::clone(&stats);
        let totals = Arc::new(console::EngineTotals::new());
        let worker_totals = Arc::clone(&totals);
        let worker_health = health.clone();
        let drain_faulted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_drain_faulted = Arc::clone(&drain_faulted);
        let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_notify = Arc::new(tokio::sync::Notify::new());
        let worker_stop_flag = Arc::clone(&stop_flag);
        let worker_stop_notify = Arc::clone(&stop_notify);
        let stop_flag_cb = Arc::clone(&stop_flag);
        let stop_notify_cb = Arc::clone(&stop_notify);
        let active_requests_handle = Arc::clone(&binding.active_requests);
        let activity_seq_handle = Arc::clone(&binding.activity_seq);
        let slot_id = binding.slot_id;
        let sidecar_va_addr = binding.sidecar_va.ptr as usize;
        let sidecar_va_bytes = binding.sidecar_va.bytes;
        let sidecar_va_device_id = binding.sidecar_va.device_id;
        let sidecar_va_flags = binding.sidecar_va.flags;
        let binding_launch_gate = Arc::clone(&binding.launch_gate);
        let binding_wake_tx = binding.wake_tx.clone();
        let binding_stream_registry = binding.stream_registry.clone();
        let binding_config = binding.config;
        let binding_active_requests = Arc::clone(&binding.active_requests);
        let binding_activity_seq = Arc::clone(&binding.activity_seq);
        let binding_admission_lock = Arc::clone(&binding.admission_lock);

        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<()>>(1);
        let boot = spec.clone();
        let slices_worker = slices.clone();
        let weights_layout_worker = weights_layout.clone();
        let graph_policy_worker = graph_policy.clone();
        let prefix_args_worker = prefix_args.clone();

        let thread = BoundedSidecarThread::spawn(
            slot_id,
            move || {
                stop_flag_cb.store(true, std::sync::atomic::Ordering::Release);
                stop_notify_cb.notify_waiters();
            },
            move || {
                // SAFETY: `sidecar_va` is an invariant CUDA virtual address reservation owned by
                // the process's primary CUDA context on `sidecar_va_device_id`; passing its
                // numeric address to this worker thread sharing that context is sound.
                let sidecar_va = cuteafd_ffi::CuteafdDeviceBuffer {
                    ptr: sidecar_va_addr as *mut std::ffi::c_void,
                    bytes: sidecar_va_bytes,
                    device_id: sidecar_va_device_id,
                    flags: sidecar_va_flags,
                };
                let _console_guard = console::scope_sidecar(worker_totals);
                let _health_guard = api::scope_engine_health(worker_health.clone());
                let fault_health = worker_health.clone();
                let fault_flag = worker_drain_faulted.clone();
                let _drain_guard = crate::shared::decode_graph::scope_fatal_drain_policy(
                    crate::shared::decode_graph::FatalDrainPolicy::FaultEngine(Arc::new(
                        move |site, error| {
                            fault_flag.store(true, std::sync::atomic::Ordering::Release);
                            fault_health.record_failure(format!(
                                "sidecar lfm3 elastic graph drain failed at {site}: {error:#}"
                            ));
                        },
                    )),
                );
                let _graph_ns_guard =
                    crate::shared::decode_graph::device::scope_device_namespace("sidecar/lfm3");

                let mut ready = Some(ready_tx);
                let result = (|| -> Result<()> {
                    let checkpoint = Checkpoint::open(&boot.snapshot)?;
                    let cfg = cuteafd_loader_lfm3::families::lfm3::Config::parse(&checkpoint)?;
                    // SAFETY: library survives every engine, copy owner, mirror and stream on this thread.
                    let library = Arc::new(unsafe { NativeLibrary::load(&boot.native_lib)? });
                    library.cuda_set_device(boot.device)?;
                    let manifest = programs::manifest(&boot.manifest)?;
                    let programs = library.programs()?.with_manifest_value(manifest)?;

                    // 1. Load LFM3 packed weights ONCE into pinned host RAM (`sidecar/lfm3/host-weights`).
                    let mirror =
                        super::weights::PinnedWeightMirror::load(&library, &checkpoint, 0, 1)?;
                    tracing::info!(
                        model = %model_id,
                        device = boot.device,
                        mirror_mib = mirror.bytes() / (1 << 20),
                        slot_mib = slices_worker.slot_bytes / (1 << 20),
                        "elastic LFM3 sidecar pinned host weight mirror loaded (0 B physical VRAM while Cold)"
                    );

                    // 2. Open elastic LFM3 engine bound to permanently invariant `sidecar_va["lfm3"]`
                    // with ZERO GPU touches while Cold!
                    let cap = super::engine::Capacity {
                        pages,
                        sequences: lanes,
                        marks: mark_slots,
                        mark_rings: 0,
                        rows: unit_rows,
                        head_rows: decode_rows,
                        context: max_context,
                    };
                    let mut engine = Engine::open_elastic_cold(
                        &programs,
                        &checkpoint,
                        boot.device,
                        formats,
                        &cap,
                        sidecar_va,
                        &slices_worker,
                        weights_layout_worker,
                    )?;
                    engine.enable_graphs(&graph_policy_worker)?;

                    // 3. Dedicated H2D stream + register BOTH compute and H2D streams for bounded fence!
                    let dev = crate::shared::memory::device::Device {
                        library: &library,
                        id: boot.device,
                    };
                    let h2d_stream = std::rc::Rc::new(
                        crate::shared::memory::device::Stream::new(dev)?,
                    );
                    binding_stream_registry.register_streams(
                        slot_id,
                        &[engine.ranks[0].stream.raw, h2d_stream.raw],
                    );

                    let weights_va = cuteafd_ffi::CuteafdDeviceBuffer {
                        ptr: (sidecar_va.ptr as usize + slices_worker.weights.start)
                            as *mut std::ffi::c_void,
                        bytes: slices_worker.weights.len(),
                        ..sidecar_va
                    };
                    let controller = super::backend::ElasticLfm3Controller::new(
                        slot_id,
                        binding_launch_gate,
                        binding_wake_tx,
                        binding_config,
                        binding_active_requests,
                        binding_activity_seq,
                        binding_admission_lock,
                        mirror,
                        weights_va,
                        h2d_stream,
                        cfg,
                        decode_rows,
                        boot.decode_graphs,
                        worker_stop_flag,
                        worker_stop_notify,
                    )?;

                    let backend = std::mem::ManuallyDrop::new(
                        Runtime::new(
                            engine,
                            decode_rows,
                            max_context,
                            None,
                            crate::shared::prefill_packing::PackingMode::Unrestricted,
                        )?
                        .with_elastic_controller(controller),
                    );

                    let mut media =
                        MediaAdmission::new(EmbeddingCache::new(0), Encoder::Off, lanes);
                    let length = DraftLength::default();
                    let schedule_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        scheduler::schedule_sidecar(
                            &*backend,
                            &boot.snapshot,
                            &mut receiver,
                            &worker_stats,
                            lanes,
                            scheduler::Drafts::None,
                            length,
                            eos,
                            DecodeShareArgs { decode_share: 0.2 },
                            &prefix_args_worker,
                            LoopAbortArgs::default().config(),
                            SelectPlacement::Device,
                            &mut media,
                            None,
                            None,
                            || {
                                if let Some(tx) = ready.take() {
                                    let _ = tx.send(Ok(()));
                                }
                                Ok(())
                            },
                        )
                    }))
                    .unwrap_or_else(|_| {
                        worker_health.record_failure("elastic LFM3 sidecar scheduler panicked");
                        Err(anyhow::anyhow!("elastic LFM3 sidecar scheduler panicked"))
                    });
                    let drain_faulted =
                        worker_drain_faulted.load(std::sync::atomic::Ordering::Acquire);
                    let retired = retire_elastic_sidecar_worker(
                        &binding_stream_registry,
                        slot_id,
                        backend,
                        Some(&library),
                        &worker_health,
                        &schedule_result,
                        drain_faulted,
                        |rt| rt.drain_elastic_streams_bounded(ELASTIC_RETIRE_DRAIN_TIMEOUT),
                    );
                    if retired {
                        drop(programs);
                        drop(library);
                    }
                    schedule_result
                })();

                if let Err(err) = result {
                    if let Some(tx) = ready.take() {
                        let _ = tx.send(Err(err));
                    } else {
                        let reason = format!("elastic LFM3 sidecar worker stopped: {err:#}");
                        tracing::error!(%reason);
                        worker_health.record_failure(reason);
                    }
                }
            },
        );

        ready_rx
            .recv()
            .context("elastic LFM3 sidecar worker exited before readiness")??;

        let limits = cuteafd_api::openai::NativeLimits::new(
            u32::try_from(max_context).context("LFM3 sidecar context exceeds u32")?,
            cuteafd_api::openai::DEFAULT_MAX_OUTPUT_TOKENS,
        )?;
        let totals_for_stats = Arc::clone(&totals);
        let stats_extra: Arc<dyn Fn() -> serde_json::Value + Send + Sync> = Arc::new(move || {
            serde_json::json!({
                "totals": totals_for_stats.snapshot(),
                "memory": crate::shared::memory_report::reconcile::sidecar_owners_snapshot("lfm3"),
                "graph_cache": crate::shared::decode_graph::device::snapshots_for_namespace("sidecar/lfm3"),
            })
        });
        let entry = cuteafd_api::sidecar::SidecarEntry::from_native_engine(
            queue,
            limits,
            stats,
            Duration::from_secs(25),
            profile,
            spec.aliases,
            Some(snapshot),
            Some(stats_extra),
        );

        Ok(ElasticSidecarHandle {
            slot_id,
            sidecar_id: "lfm3".into(),
            entry,
            health,
            active_requests: active_requests_handle,
            activity_seq: activity_seq_handle,
            thread,
        })
    });

    Ok(ElasticSidecarPlan {
        slot_id: 0,
        sidecar_id: "lfm3".into(),
        priority: SidecarPriority::ActiveLlm,
        device,
        spec: slot_spec,
        host_mirror,
        pre_primary_cublas_initialized: false,
        spawn,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use cuteafd_loader_plan::plan::family::RuntimeStatus;

    /// The server opens its drafter for every number of requests it accepts, with the plan's sizes.
    #[test]
    fn the_server_admits_its_drafter_at_every_concurrency() -> Result<()> {
        use cuteafd_loader_lfm3::families::lfm3::{testing, Config};
        let root = tempfile::tempdir()?;
        let (target, drafter) = (root.path().join("target"), root.path().join("drafter"));
        testing::write_target(&target);
        testing::write_drafter(&drafter, &cuteafd_loader_plan::draft_physical::lfm3_drafter_config());
        let cfg = Config::parse(&cuteafd_loader_placement::plan::Checkpoint::open(&target)?)?;
        for (requests, batch) in [("1", 1), ("16", 16), ("32", 32), ("33", 32), ("64", 32)] {
            let crate::cli::Commands::ServeLfm3(args) = crate::cli::Cli::try_parse_from(["cuteafd", "serve-lfm3", "--snapshot",
                target.to_str().unwrap(), "--native-lib", "/native.so", "--draft", drafter.to_str().unwrap(),
                "--max-sequences", requests])?.command else { anyhow::bail!("serve-lfm3 command was not parsed") };
            let opened = args.drafter(&cfg, KvFormats::default(), 188).with_context(|| format!("{requests} requests"))?.context("drafter")?;
            assert_eq!((opened.capacity.context_slots, opened.capacity.max_batch_sequences), (args.max_sequences, batch));
        }
        Ok(())
    }

    #[test]
    fn serve_lfm3_defaults_resolve_cpu_settings_and_console_layout() -> Result<()> {
        let argv = [
            "cuteafd",
            "serve-lfm3",
            "--snapshot",
            "/fixture",
            "--native-lib",
            "/native.so",
        ];
        let crate::cli::Commands::ServeLfm3(mut args) =
            crate::cli::Cli::try_parse_from(argv)?.command
        else {
            anyhow::bail!("serve-lfm3 command was not parsed");
        };
        assert!(args.decode_graphs);
        assert_eq!(args.max_sequences, 16);
        assert_eq!(args.listen, "0.0.0.0:8000");
        assert!(args.model_id.is_none());

        let (devices, formats, prefill, decode_rows, attention) =
            crate::commands::bench::assert_resolved_family_seam(
                "serve-lfm3",
                &["max-context-tokens", "pool-tokens"],
                || args.validate_cpu(),
            )?;
        assert_eq!(devices, [0]);
        assert_eq!((prefill.unit_rows, prefill.waves), (4096, 1));
        assert_eq!(decode_rows, 64);
        assert_eq!(attention, "heads");

        let layout = console_layout(
            &args,
            "LiquidAI/LFM3-1.7B-NVFP4",
            &[124_900],
            32768,
            4096,
            decode_rows,
            formats,
        );
        assert_eq!(layout.family, "lfm3");
        assert_eq!(layout.eos, vec![124_900]);
        assert_eq!(layout.lanes, 1);
        assert_eq!(layout.concurrency, 16);
        assert_eq!(layout.split, None);
        assert_eq!(layout.extra["decode_graphs"], true);
        assert!(!layout.steps.is_empty());

        for bad in [
            vec!["--split-device", "0"],
            vec!["--attention-placement", "layers"],
            vec!["--attention-placement", "context"],
            vec!["--prefill-waves", "2"],
            vec!["--attention-precision", "fp8"],
            vec!["--prefix-partial", "on"],
            vec!["--draft-context-window", "128"],
            vec!["--embedding-placement", "host"],
            vec!["--token-select", "host"],
        ] {
            let mut full = argv.to_vec();
            full.extend(bad);
            if let Ok(parsed) = crate::cli::Cli::try_parse_from(&full) {
                let crate::cli::Commands::ServeLfm3(mut bad_args) = parsed.command else {
                    unreachable!();
                };
                assert!(bad_args.validate_cpu().is_err(), "{full:?}");
            }
        }
        assert_eq!(LFM3.runtime(), RuntimeStatus::Serving);

        let parse = |extra: &[&str]| -> Result<Args> {
            let crate::cli::Commands::ServeLfm3(args) =
                crate::cli::Cli::try_parse_from(argv.iter().chain(extra))?.command
            else {
                anyhow::bail!("serve-lfm3 command was not parsed");
            };
            Ok(args)
        };
        // The descriptor's one-wave executor capacity refuses deeper pins in the shared shape.
        for waves in ["2", "3"] {
            let error = parse(&["--prefill-waves", waves])?.prefill().unwrap_err();
            assert!(
                matches!(error, PrefillError::ExecutorCapacity { max_waves: 1, max_unit_rows: 4096, .. }),
                "{error}"
            );
        }
        let error = parse(&["--attention-precision", "fp8"])?.validate_cpu().unwrap_err();
        assert!(format!("{error:#}").contains("LFM3 has no FP8 attention tier"), "{error:#}");
        let mut exact = parse(&["--prefill-packing", "exact"])?;
        // Captured: parallel tests read the process-wide resolved settings.
        cuteafd_bench::context::capture_resolved(|| exact.validate_cpu()).0?;
        assert_eq!(exact.prefill_packing.unattested_route_cap(), Some(0));
        // Opt-in unrotated BMS formats resolve cleanly; rotated and live-bucketed BMS fail closed.
        for bms in ["i4m", "i8:i4m"] {
            let mut bms_args = parse(&["--gqa-kv-cache", bms])?;
            let (_, bms_formats, _, bms_decode, _) =
                cuteafd_bench::context::capture_resolved(|| bms_args.validate_cpu()).0?;
            assert_eq!(bms_formats.full.label(), bms);
            assert_eq!(bms_decode, 64);
            let mut live_bms = parse(&["--gqa-kv-cache", bms, "--decode-graph-buckets", "on"])?;
            assert!(live_bms.validate_cpu().is_err(), "{bms} live buckets must fail closed");
            let mut wide_bms = parse(&["--gqa-kv-cache", bms, "--decode-rows", "128"])?;
            assert!(wide_bms.validate_cpu().is_err(), "{bms} decode_rows=128 must fail closed");
        }
        for bad_bms in ["i4mr", "i8:i4mr"] {
            let mut bad_args = parse(&["--gqa-kv-cache", bad_bms])?;
            assert!(bad_args.validate_cpu().is_err(), "{bad_bms} must fail closed");
        }
        // #1542: DECODE_ROWS=128 is admitted on 1 RTX with a drafter (default remains 64), and refused
        // without a drafter, on 2 RTX, over BMS KV, above 128, or when boot demand falls short.
        for (extra, expected) in [
            (&["--draft", "/drafter"][..], 64usize),
            (&["--draft", "/drafter", "--max-sequences", "8", "--decode-rows", "128"][..], 128),
            (&["--draft", "/drafter", "--max-sequences", "16", "--decode-rows", "128"][..], 128),
            (&["--draft", "/drafter", "--max-sequences", "64", "--decode-rows", "128"][..], 128),
            (&["--draft", "/drafter", "--max-sequences", "16", "--draft-length", "7", "--decode-rows", "128"][..], 128),
        ] {
            let mut ok = parse(extra)?;
            let (_, _, _, rows, _) = cuteafd_bench::context::capture_resolved(|| ok.validate_cpu()).0?;
            assert_eq!(rows, expected, "{extra:?}");
        }
        for (extra, needle) in [
            (&["--max-sequences", "64", "--decode-rows", "128"][..], "exceeds boot verify demand 64"),
            (&["--draft", "/drafter", "--max-sequences", "4", "--decode-rows", "128"][..], "exceeds boot verify demand 64"),
            (&["--draft", "/drafter", "--max-sequences", "16", "--draft-length", "3", "--decode-rows", "128"][..], "exceeds boot verify demand 64"),
            (&["--draft", "/drafter", "--max-sequences", "64", "--decode-rows", "129"][..], "at most 128 rows"),
            (&["--split-device", "1", "--max-sequences", "64", "--decode-rows", "128"][..], "two RTX serves without a drafter"),
            (&["--draft", "/drafter", "--split-device", "1", "--decode-rows", "128"][..], "split by vocabulary rows"),
            (&["--draft", "/drafter", "--gqa-kv-cache", "i4m", "--decode-rows", "128"][..], cuteafd_loader_lfm3::families::lfm3::draft::NO_BMS),
            (&["--gqa-kv-cache", "i4m", "--max-sequences", "64", "--decode-rows", "128"][..], "BMS KV pages need DECODE_ROWS of at most 64 (got 128)"),
        ] {
            let mut bad = parse(extra)?;
            let err = format!("{:#}", bad.validate_cpu().unwrap_err());
            assert!(err.contains(needle), "{extra:?}: {err}");
        }
        let mut target_only_wide = parse(&["--max-sequences", "64", "--decode-rows", "128"])?;
        let target_only_err = format!("{:#}", target_only_wide.validate_cpu().unwrap_err());
        assert!(
            target_only_err.contains("enable drafting or lower DECODE_ROWS")
                && !target_only_err.contains("raise CONCURRENCY"),
            "{target_only_err}"
        );
        Ok(())
    }

    /// Receipts come from the engine's own owner mechanisms on TP2: arena
    /// backings (weights and the workspace) as `weight_view`, plain device
    /// owners under the retained inventory prefix. Physical GPUs 3 and 5 are
    /// logical ranks 0 and 1. Names and extents come from the shared functions
    /// admission uses, so a renamed or resized owner cannot pass here alone.
    #[test]
    fn runtime_inventory_reconciles_every_engine_owner_against_admission() -> Result<()> {
        use crate::shared::memory::{device::WeightArenaBacking, receipts::Inventory, MemoryKind};
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_lfm3::{families::lfm3::reduce_receive_sizes, families::lfm3::workspace::workspace_id};
        use cuteafd_loader_lfm3::placement::families::lfm3::full_kv_backing;
        let gpu = p::Location::coordinator;
        let owner = |id: &str, location, bytes| {
            p::Allocation::buffer(id, location, bytes, p::Lifetime::RESIDENT, Category::Workspace, "test")
        };
        let sizes = reduce_receive_sizes(4096);
        let (slot, slots) = (sizes[0] as u64, sizes.len() as u64);
        // A pool whose request is not 2 MiB-aligned: the admitted owner carries its tail.
        let (page_bytes, pages) = (6_141_056usize, 16_000usize);
        let full = full_kv_backing(page_bytes, pages)? as u64;
        assert!(full > (page_bytes * pages) as u64 && full % (2 << 20) == 0);
        let workspace = 379_745_280u64;
        let mut planned = Vec::new();
        for rank in 0..2u8 {
            planned.push(p::Allocation::buffer(
                format!("lfm3/target/rtx{rank}"),
                gpu(rank),
                1 << 30,
                p::Lifetime::RESIDENT,
                Category::Weights,
                "weight arena",
            ));
            planned.push(owner(&workspace_id(rank.into()), gpu(rank), workspace));
            for (name, bytes) in [("full", full), ("active", 7 << 20), ("marks", 1 << 20),
                ("peer.recv", slots * slot), ("peer.control", 256), ("peer.abort", 256)] {
                planned.push(owner(&format!("lfm3.r{rank}.{name}"), gpu(rank), bytes));
            }
            planned.push(owner(&format!("lfm3.r{rank}.upload.tokens"), p::Location::PINNED, 4096));
        }
        planned.push(owner("lfm3.r0.f32-logits", gpu(0), 64 * 128_000 * 4));
        // Two gathered planes: a full TP2 step alternates them with its parity.
        let gathered = cuteafd_loader_lfm3::families::lfm3::gathered_logit_bytes(64, 128_000).unwrap() as u64;
        assert_eq!(gathered, 2 * 64 * 128_000 * 2);
        planned.push(owner("lfm3.r0.gathered-logits", gpu(0), gathered));
        planned.push(owner("selector.device", gpu(0), 4096));

        let physical = [3, 5];
        let receipts = |skip: &str, extra: Option<&str>| -> Result<Vec<p::Receipt>> {
            let devices = p::CoordinatorDevices::new(&physical)?;
            let mut retained =
                Inventory::new(devices, "lfm3.retained", p::Lifetime::RESIDENT, Category::Workspace, "retained");
            let mut address = 0;
            let mut buffer = |device_id, bytes: u64| {
                address += 1u64 << 40;
                cuteafd_ffi::CuteafdDeviceBuffer { ptr: address as *mut _, bytes: bytes as usize, device_id, flags: 0 }
            };
            for (rank, &device) in physical.iter().enumerate() {
                for (id, bytes, kind, view) in [
                    (format!("lfm3/target/rtx{rank}"), 1u64 << 30, MemoryKind::Weights, format!("r{rank}.embed")),
                    (workspace_id(rank), workspace, MemoryKind::Workspace, workspace_id(rank)),
                ] {
                    if id != skip {
                        let arena = buffer(device, bytes);
                        let backing = WeightArenaBacking { id: &id, buffer: arena, kind };
                        retained.weight_view(&view, cuteafd_ffi::CuteafdDeviceBuffer { bytes: 4096, ..arena }, backing)?;
                    }
                }
                for (name, bytes) in [("full", full), ("active", 7 << 20), ("marks", 1 << 20),
                    ("peer.control", 256), ("peer.abort", 256)] {
                    let name = format!("lfm3.r{rank}.{name}");
                    if name != skip {
                        retained.device(&name, buffer(device, bytes))?;
                    }
                }
                for index in 0..sizes.len() {
                    retained.device(&format!("lfm3.r{rank}.peer.recv.{index}"), buffer(device, slot))?;
                }
            }
            retained.device("lfm3.r0.f32-logits", buffer(3, 64 * 128_000 * 4))?;
            retained.device("lfm3.r0.gathered-logits", buffer(3, gathered))?;
            if let Some(name) = extra {
                retained.device(name, buffer(5, 4096))?;
            }
            Ok(retained.receipts)
        };
        reconcile_runtime_inventory(&planned, &receipts("", None)?)?;

        let error = |planned: &[p::Allocation], receipts: Vec<p::Receipt>| {
            format!("{:#}", reconcile_runtime_inventory(planned, &receipts).unwrap_err())
        };
        // One receive slot charged for every slot allocated.
        let mut single = planned.clone();
        single.iter_mut().find(|o| o.id == "lfm3.r1.peer.recv").unwrap().bytes = slot;
        assert!(error(&single, receipts("", None)?)
            .contains(&format!("lfm3.r1.peer.recv retains {} B", slots * slot)));
        // The bare page request, without the admitted 2 MiB tail, is drift.
        let mut bare = planned.clone();
        bare.iter_mut().find(|o| o.id == "lfm3.r0.full").unwrap().bytes = (page_bytes * pages) as u64;
        assert!(error(&bare, receipts("", None)?).contains(&format!("lfm3.r0.full retains {full} B")));
        assert!(error(&planned, receipts("lfm3.r0.marks", None)?)
            .contains("lfm3.r0.marks admitted 1048576 B but not retained"));
        assert!(error(&planned, receipts("lfm3.r1.workspace", None)?)
            .contains(&format!("lfm3.r1.workspace admitted {workspace} B but not retained")));
        assert!(error(&planned, receipts("", Some("lfm3.r1.scratch"))?)
            .contains("lfm3.r1.scratch retains 4096 B"));
        let mut moved = planned.clone();
        moved.iter_mut().find(|o| o.id == "lfm3.r0.f32-logits").unwrap().location = gpu(1);
        assert!(error(&moved, receipts("", None)?).contains("lfm3.r0.f32-logits retains"));
        Ok(())
    }

    #[test]
    fn run_family_launcher_argv_parses_cleanly() -> Result<()> {
        for tp2 in [false, true] {
            let mut argv = vec![
                "cuteafd",
                "--graph-no-prewarm",
                "--coordinator-weight-budget-gib",
                "24",
                "serve-lfm3",
                "--snapshot",
                "/fixture",
                "--native-lib",
                "/opt/cuteafd/lib/libcuteafd_native.so",
                "--listen",
                "127.0.0.1:8000",
                "--max-sequences",
                "16",
                "--max-context-tokens",
                "auto",
                "--max-output-tokens",
                "131072",
                "--attention-precision",
                "bf16",
                "--embedding-placement",
                "gpu",
                "--vision",
                "off",
                "--audio",
                "off",
                "--prefix-cache-entries",
                "20",
                "--host-cache-bytes",
                "auto",
                "--prefix-cache-mark-mib",
                "512",
                "--decode-graphs",
                "true",
                "--gqa-kv-cache",
                "fp8",
                "--swa-kv-cache",
                "fp8",
                "--prefill-packing",
                "unrestricted",
                "--decode-rows",
                "64",
                "--prefill-rows",
                "4096",
                "--prefill-waves",
                "1",
                "--draft-policy",
                "off",
                "--model-id",
                "LiquidAI/LFM3-1.7B-NVFP4",
            ];
            if tp2 {
                argv.extend(["--device", "0", "--split-device", "1", "--attention-placement", "heads"]);
            }
            let cli = crate::cli::Cli::try_parse_from(argv)?;
            assert!(cli.graph_no_prewarm);
            assert_eq!(cli.coordinator_weight_budget_gib, Some(24.0));
            let crate::cli::Commands::ServeLfm3(mut args) = cli.command else {
                anyhow::bail!("serve-lfm3 command was not parsed");
            };
            // Captured: parallel tests read the process-wide resolved settings.
            let (devices, formats, prefill, decode_rows, attention) =
                cuteafd_bench::context::capture_resolved(|| args.validate_cpu()).0?;
            assert_eq!(devices, if tp2 { vec![0, 1] } else { vec![0] });
            assert_eq!(formats, KvFormats::default());
            assert_eq!((prefill.unit_rows, prefill.waves), (4096, 1));
            assert_eq!(decode_rows, 64);
            assert_eq!(attention, "heads");
            assert_eq!(args.model_id.as_deref(), Some("LiquidAI/LFM3-1.7B-NVFP4"));
        }
        Ok(())
    }

    #[test]
    fn static_sidecar_deployment_counts_drafter_and_keeps_contexts_above_batch_limit() -> Result<()> {
        use cuteafd_loader_lfm3::families::lfm3::testing;
        use cuteafd_loader_plan::plan::layout::LayoutOptions;
        let root = tempfile::tempdir()?;
        let target = root.path().join("target");
        let draft = root.path().join("draft");
        testing::write_target(&target);
        testing::write_drafter(&draft, &cuteafd_loader_plan::draft_physical::lfm3_drafter_config());
        let manifest = programs::synthetic_drafter_manifest(64, 4096);
        let path = root.path().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let layout = LayoutOptions {
            workspace_manifest: Some(path.clone()),
            host_memory: Some((128 << 30, 96 << 30)),
            rtx_bytes: vec![32 << 30, 96 << 30],
            ..Default::default()
        };
        let args = api::SidecarArgs {
            lfm3_snapshot: Some(target.clone()),
            lfm3_max_sequences: 40,
            lfm3_prefill_rows: Some(512),
            ..Default::default()
        };
        let off = static_sidecar_sizing(&args, &layout, &[])?;
        let args = api::SidecarArgs { lfm3_draft: Some(draft), ..args };
        let on = static_sidecar_sizing(&args, &layout, &[])?;
        assert_eq!((on[0].sms, on[1].sms), (170, 188));
        let resident = |s: &Lfm3Sizing| s.weights_bytes + s.workspace_bytes + s.graphs_bytes + s.kv_bytes;
        // Attention scales with the 32 active sequences. FP8 scratch is the
        // maximum across projections (gate/up at 170 SMs, down at 188).
        assert_eq!(on[1].weights_bytes - on[0].weights_bytes, 32 * 532_480);
        assert_eq!(on[1].workspace_bytes - on[0].workspace_bytes, 26_752_000 - 25_695_232);
        assert!(static_sidecar_sizing(&args, &layout, &[188]).is_err());
        let capped = LayoutOptions { rtx_bytes: vec![32 << 30; 2], ..layout };
        let reversed = static_sidecar_sizing(&args, &capped, &[188, 170])?;
        assert_eq!(resident(&reversed[0]), resident(&on[1]));
        assert_eq!(resident(&reversed[1]), resident(&on[0]));
        let (off, on) = (&off[1], &on[1]);
        assert!(!off.dflash2 && on.dflash2);
        assert_eq!((off.blas_handle_bytes, off.blas_init_bytes), (0, 0));
        assert_eq!((on.blas_handle_bytes, on.blas_init_bytes), (64 << 20, 246 << 20));
        assert_eq!((on.pool_tokens, on.max_sequences, on.prefill_rows), (131072, 40, 512));
        let spec = InProcessSidecarSpec::from_args(&args, PathBuf::new(), path, 1)?;
        let checkpoint = Checkpoint::open(&target)?;
        let plan = StaticSidecarPlan::new(&spec, &checkpoint, 188)?;
        let drafter = plan.drafter.as_ref().context("sidecar drafter")?;
        assert_eq!((drafter.capacity.context_slots, drafter.capacity.max_batch_sequences), (40, 32));
        assert!(matches!(scheduler_drafts(Some(drafter)), scheduler::Drafts::Neural { depth: 15 }));
        assert!(on.weights_bytes >= off.weights_bytes + drafter.weight_bytes());
        assert!(on.workspace_bytes > off.workspace_bytes);
        assert!(!plan.prefix.keeps_draft());
        assert_eq!(drafter.mark_rings, 0, "device-only sidecar marks hold only the target");
        assert_eq!(on.kv_bytes, off.kv_bytes);
        eprintln!("static sidecar sizing with drafting off {off:?}, on {on:?}");
        let native = programs::serving_inventory(&manifest, 1, plan.launch.formats,
            plan.drafter.as_ref().map(|_| plan.launch.decode_rows))?;
        let admitted = plan.admit(&checkpoint, &[(90 << 30, 96 << 30)], None,
            crate::shared::prefix::budget::HostMemory { total: 128 << 30, available: 96 << 30 },
            native.scratch_bytes)?;
        assert_eq!(sidecar_owner_bytes(&admitted.plan, &plan.selection.reserves),
            (on.weights_bytes, on.kv_bytes, on.workspace_bytes, on.graphs_bytes));
        Ok(())
    }

    #[test]
    fn in_process_sidecar_spec_defaults_unthrottled_and_validates_cpu_contract() -> Result<()> {
        let mut args = api::SidecarArgs::default();
        args.lfm3_snapshot = Some(PathBuf::from(
            "/hf/hub/models--LiquidAI--LFM3-1.7B-NVFP4/snapshots/cfe4b5eabe33e828256f760f72c0af600ceff0ad",
        ));
        args.lfm3_aliases = vec!["claude-haiku-*=lfm3".into()];
        let spec = InProcessSidecarSpec::from_args(
            &args,
            PathBuf::from("/opt/cuteafd/lib/libcuteafd_native.so"),
            PathBuf::from("/opt/cuteafd/share/PROGRAMS.json"),
            0,
        )?;
        assert_eq!(spec.device, 0);
        assert_eq!(spec.pool_tokens, 131_072);
        assert_eq!(spec.max_sequences, 8);
        assert_eq!(spec.prefill_rows, None, "sidecar runs unthrottled by default");
        assert_eq!(spec.aliases, vec!["lfm3", "claude-haiku-*"]);
        assert!(spec.gpu_turn.is_none(), "1-GPU sidecar defaults to no GpuTurn");

        let shared_turn = Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        let paired_spec = spec.clone().with_gpu_turn(Some(Arc::clone(&shared_turn)));
        assert!(
            Arc::ptr_eq(paired_spec.gpu_turn.as_ref().unwrap(), &shared_turn),
            "InProcessSidecarSpec must carry shared Arc<GpuTurn> intact"
        );
        let cloned_paired = paired_spec.clone();
        assert!(Arc::ptr_eq(
            cloned_paired.gpu_turn.as_ref().unwrap(),
            &shared_turn
        ));
        paired_spec.validate_cpu()?;

        let (formats, prefill, decode_rows, max_context) = spec.validate_cpu()?;
        assert_eq!(formats, KvFormats::default());
        assert_eq!((prefill.unit_rows, prefill.waves), (4096, 1));
        assert_eq!(decode_rows, 64);
        assert_eq!(max_context, 131_072);
        assert!(spec.draft.is_none());
        args.lfm3_draft = Some("/hf/dflash2".into());
        let drafting = InProcessSidecarSpec::from_args(&args, spec.native_lib.clone(), spec.manifest.clone(), 1)?;
        assert_eq!(drafting.draft, args.lfm3_draft);
        assert_eq!(drafting.validate_cpu()?.2, decode_rows);
        let mut bms = drafting;
        bms.gqa_kv_cache = "i4m".parse()?;
        assert!(bms.validate_cpu().unwrap_err().to_string().contains("BMS KV"));

        // Optional explicit prefill chunk passes through cleanly.
        let mut custom = spec.clone();
        custom.prefill_rows = Some(1024);
        custom.pool_tokens = 65_536;
        let (_, prefill_custom, _, ctx_custom) = custom.validate_cpu()?;
        assert_eq!((prefill_custom.unit_rows, prefill_custom.waves), (1024, 1));
        assert_eq!(ctx_custom, 65_536);

        // Invalid pool alignment and negative device fail closed.
        let mut bad_pool = spec.clone();
        bad_pool.pool_tokens = 100;
        assert!(bad_pool.validate_cpu().is_err());
        let mut bad_dev = spec;
        bad_dev.device = -1;
        assert!(bad_dev.validate_cpu().is_err());
        Ok(())
    }

    #[test]
    fn sidecar_backend_quarantines_on_any_runtime_fault_and_takes_turn_on_clean_drop() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct DropCounter(Arc<AtomicUsize>);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        // 1. Any schedule error quarantines storage AND NativeLibrary even when drain_faulted is false.
        let err_fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let err_lib = err_fixture.load().unwrap();
        let err_drops = Arc::new(AtomicUsize::new(0));
        assert!(!retire_sidecar_backend(
            std::mem::ManuallyDrop::new(DropCounter(Arc::clone(&err_drops))),
            Some(&err_lib),
            false,
            false,
            None,
        ));
        assert_eq!(err_drops.load(Ordering::SeqCst), 0);
        assert!(err_lib.is_quarantined_after_failed_drain());
        drop(err_lib);
        assert!(err_fixture.resident().unwrap(), "quarantined sidecar NativeLibrary must not dlclose");

        // 2. Drain fault quarantines storage AND NativeLibrary even when schedule_ok is true.
        let drain_fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let drain_lib = drain_fixture.load().unwrap();
        let drain_drops = Arc::new(AtomicUsize::new(0));
        assert!(!retire_sidecar_backend(
            std::mem::ManuallyDrop::new(DropCounter(Arc::clone(&drain_drops))),
            Some(&drain_lib),
            true,
            true,
            None,
        ));
        assert_eq!(drain_drops.load(Ordering::SeqCst), 0);
        assert!(drain_lib.is_quarantined_after_failed_drain());
        drop(drain_lib);
        assert!(drain_fixture.resident().unwrap(), "drain-faulted sidecar NativeLibrary must not dlclose");

        // 3. Clean exit without drain fault drops cleanly while respecting GpuTurn.
        let clean_fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let clean_lib = clean_fixture.load().unwrap();
        let turn = Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        let scheduler = turn.scheduler().unwrap();
        let clean_drops = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| {
            let scheduler = scheduler;
            let handle = scope.spawn(|| {
                assert!(retire_sidecar_backend(
                    std::mem::ManuallyDrop::new(DropCounter(Arc::clone(&clean_drops))),
                    Some(&clean_lib),
                    false,
                    true,
                    Some(&turn),
                ));
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !turn.has_waiters() {
                assert!(
                    !handle.is_finished() && std::time::Instant::now() < deadline,
                    "retire_sidecar_backend exited or timed out before requesting its teardown turn"
                );
                std::thread::yield_now();
            }
            assert_eq!(
                clean_drops.load(Ordering::SeqCst),
                0,
                "clean teardown must wait for paired primary SchedulerTurn::offer"
            );
            scheduler.offer().unwrap();
            handle.join().unwrap();
        });
        assert_eq!(clean_drops.load(Ordering::SeqCst), 1);
        assert!(!clean_lib.is_quarantined_after_failed_drain());
        drop(clean_lib);
        assert!(!clean_fixture.resident().unwrap());

        // 4. Verify spawn_in_process_sidecar wires warm_eager_step and schedule_sidecar.
        let src = include_str!("serve.rs");
        let spawn = src
            .split_once("pub async fn spawn_in_process_sidecar")
            .unwrap()
            .1
            .split_once("#[cfg(test)]")
            .unwrap()
            .0;
        assert!(spawn.contains("engine.warm_eager_step()?"));
        assert!(spawn.contains("scheduler::schedule_sidecar("));
        assert!(spawn.contains("retire_sidecar_backend("));

        // 5. Verify elastic worker uses deadline-bounded retirement via `retire_elastic_sidecar_worker`
        //    (draining streams before `retire_sidecar_backend` destroys them, never unbounded sync).
        let elastic_spawn = src
            .split_once("pub fn prepare_elastic_sidecar_plan")
            .unwrap()
            .1
            .split_once("#[cfg(test)]")
            .unwrap()
            .0;
        assert!(
            elastic_spawn.contains("retire_elastic_sidecar_worker("),
            "elastic worker must retire through deadline-bounded retire_elastic_sidecar_worker"
        );
        assert!(
            elastic_spawn.contains("drain_elastic_streams_bounded(ELASTIC_RETIRE_DRAIN_TIMEOUT)"),
            "elastic worker retirement drain must be deadline-bounded"
        );
        assert!(
            !elastic_spawn.contains("drain_elastic_streams()"),
            "elastic worker must not use unbounded stream synchronization on retirement"
        );

        // 6. Behavioral proof: retirement drain timeout marks slot Faulted, retains backend
        //    (0 drops) and quarantines NativeLibrary rather than destroying live CUDA resources;
        //    clean bounded drain retires cleanly and drops backend once.
        {
            use crate::shared::elastic_vmm::{
                BoundedFenceResult, RealSidecarStreamFence, SidecarStreamFence, SidecarStreamRegistry,
            };

            // 6a. Retirement timeout -> slot Faulted, backend retained (0 drops), library quarantined.
            let to_fixture =
                cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
            let to_lib = Arc::new(to_fixture.load().unwrap());
            let reg = SidecarStreamRegistry::new();
            reg.register_streams(0, &[0x1234usize as *mut std::ffi::c_void]);
            let health = api::EngineHealth::new();
            let drops = Arc::new(AtomicUsize::new(0));
            let retired = retire_elastic_sidecar_worker(
                &reg,
                0,
                std::mem::ManuallyDrop::new(DropCounter(Arc::clone(&drops))),
                Some(to_lib.as_ref()),
                &health,
                &Ok(()),
                false,
                |_| anyhow::bail!("LFM3 elastic retirement drain timed out after 500 ms"),
            );
            assert!(!retired, "retirement timeout must retain/leak-guard backend");
            assert_eq!(drops.load(Ordering::SeqCst), 0, "backend must NOT be dropped on drain timeout");
            assert!(to_lib.is_quarantined_after_failed_drain());
            assert!(!health.is_healthy(), "worker health must record retirement drain timeout");
            // Subsequent coordinator fence on the slot MUST fail closed (Faulted -> Error -> quarantine slabs)!
            let mut fence = RealSidecarStreamFence::new(Arc::clone(&to_lib), 0, reg.clone());
            let fence_res = fence.fence_sidecar(0, Duration::from_millis(50));
            assert!(
                matches!(fence_res, BoundedFenceResult::Error(ref msg) if msg.contains("faulted")),
                "expected Faulted fence error after retirement timeout, got {fence_res:?}"
            );
            drop(fence);
            drop(to_lib);
            assert!(
                to_fixture.resident().unwrap(),
                "quarantined NativeLibrary must remain resident after retirement timeout"
            );

            // 6b. Clean bounded drain -> slot RetiredDrained, backend dropped cleanly, fence completes.
            let ok_fixture =
                cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
            let ok_lib = Arc::new(ok_fixture.load().unwrap());
            let ok_reg = SidecarStreamRegistry::new();
            ok_reg.register_streams(0, &[0x5678usize as *mut std::ffi::c_void]);
            let ok_health = api::EngineHealth::new();
            let ok_drops = Arc::new(AtomicUsize::new(0));
            let retired_ok = retire_elastic_sidecar_worker(
                &ok_reg,
                0,
                std::mem::ManuallyDrop::new(DropCounter(Arc::clone(&ok_drops))),
                Some(ok_lib.as_ref()),
                &ok_health,
                &Ok(()),
                false,
                |_| Ok(()),
            );
            assert!(retired_ok);
            assert_eq!(ok_drops.load(Ordering::SeqCst), 1);
            assert!(!ok_lib.is_quarantined_after_failed_drain());
            assert!(ok_health.is_healthy());
            let mut ok_fence = RealSidecarStreamFence::new(Arc::clone(&ok_lib), 0, ok_reg);
            assert_eq!(
                ok_fence.fence_sidecar(0, Duration::from_millis(50)),
                BoundedFenceResult::Completed
            );
            drop(ok_fence);
            drop(ok_lib);
            assert!(!ok_fixture.resident().unwrap());
        }
    }
}
