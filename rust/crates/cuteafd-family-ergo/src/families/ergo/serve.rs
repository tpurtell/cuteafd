//! Private Ergo executable lane. Admission is the same typed E1 recipe used
//! by planning; the shared native service starts only after mounting every
//! participating owner. Unsupported modes fail before loading checkpoints.
use super::{
    core::RankCore,
    execution::{Mounted, Rank},
    operators::{CoordinatorCombine, Reply},
    prefix::RankCache,
    scheduler::{self, Shape},
    storage::{LaneStorage, StepStorage},
    weights::RankWeights,
};
use crate::shared::{
    api::ApiArgs,
    experts::rtx::dense::DenseLoad,
    inventory::{InventoryPhase, RuntimeInventory},
    memory::{
        Tag,
        device::{Allocation, Device, Stream},
        weight_arena::DeviceWeightArena,
    },
    placement::SparkAdmission,
    prefix::{HostBudget, PrefixArgs, Reader, Toggle},
    rope::Table,
    spark_intake::SparkLink,
    token_io::{EmbedPlacement, SelectPlacement},
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::{ExpertGeometry, memory_layout::ArenaTag};
use cuteafd_ffi::{NativeLibrary, programs::Programs};
use cuteafd_loader_ergo::{
    families::ergo::{
        ErgoConfig,
        cache::{ErgoCacheLayout, ErgoKvFormats},
        core::CoreInventory,
        lane::LanePlanes,
        replies::{self, ErgoPartialPolicy, ErgoPhases, ReplyInputs},
        weight_layout::{self, GlobalLayout},
    },
    placement::families::ergo as fit,
};
use cuteafd_loader_placement::{
    placement::{
        self, OnboardSetting, PoolFacts, PoolMemory,
        planner::{EmbeddingHome, Operation, PrefillShape},
    },
    serving_capacity::prefill_waves::{PrefillOverrides, PrefillPlan, prefill_shape},
};
use cuteafd_loader_plan::plan::{
    PlanInput,
    decode_rows::{self, DecodeRowsRequest, DecodeRowsSetting},
};
use cuteafd_transport::{
    ExpertV2Dtype, SparkSessionShape, TcpTransportConfig, expert::SparkWorld,
    worker_selection::ModelAdmission,
};
use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

#[derive(Debug, Clone, clap::Args)]
pub struct ServeArgs {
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
    #[arg(long, value_delimiter = ',')]
    pub peers: Vec<SocketAddr>,
    #[arg(long)]
    pub pool_tokens: Option<u64>,
    #[arg(long="max-context-tokens",value_parser=crate::shared::context::parse_tokens::<usize>)]
    pub max_context: Option<usize>,
    #[arg(long, default_value = "auto")]
    pub rtx_expert_layers: OnboardSetting,
    #[arg(long, default_value_t = 16)]
    pub max_sequences: usize,
    #[arg(long,default_value_t=DecodeRowsSetting::AUTO)]
    pub decode_rows: DecodeRowsSetting,
    #[arg(long)]
    pub prefill_rows: Option<usize>,
    #[arg(long)]
    pub prefill_waves: Option<u8>,
    #[arg(long)]
    pub prefill_span_rows: Option<usize>,
    #[arg(long, value_enum, default_value = "unrestricted")]
    pub prefill_packing: crate::shared::prefill_packing::PackingMode,
    #[arg(long, default_value = "i8")]
    pub gqa_kv_cache: cuteafd_core::GqaKvFormat,
    #[arg(long, default_value = "i8")]
    pub swa_kv_cache: cuteafd_core::KvPrecision,
    /// dSpark drafter snapshot (Amazon-FMR/Ergo-dspark); absent serves without speculation.
    #[arg(long)]
    pub draft: Option<PathBuf>,
    /// The drafter's paged K/V planes: `fp8` (default), `bf16` or `i8`.
    #[arg(long, default_value = "fp8")]
    pub draft_kv_cache: cuteafd_core::GqaPlaneKvLayout,
    /// `SPECULATOR_FP8=on`: FP8 drafter body projections (fc, Markov and norms stay BF16).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub draft_fp8: bool,
    #[arg(long,action=clap::ArgAction::Set)]
    pub decode_graphs: Option<bool>,
    /// Zero-waste `*d_live_rows` decode/verify graph buckets (`auto`, `on`, `off`).
    /// `on` captures the shared ladder `[1, 4, 8, 16, 32, 48, 64]` (clamped at the
    /// decode width) with live kernels, failing closed on a missing `*_live`
    /// program or symbol, a static FP8/trellis core or a straddled route. `auto`
    /// (qualified, #651) resolves like `on` up to 64 decode rows and keeps the
    /// padded ladder instead of failing; `off` keeps the padded ladder.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    /// Direct diagnostic daemon flag, not a release launcher option. Physical
    /// reserve observations deliberately perturb timing; ordinary PROFILE=census
    /// continues to use the existing count/trace path.
    #[arg(long, hide = true)]
    pub graph_reserve_census: bool,
    #[arg(long, default_value = "127.0.0.1:8000")]
    pub listen: SocketAddr,
    #[arg(long)]
    pub model_id: Option<String>,
    #[command(flatten)]
    pub prefix: PrefixArgs,
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)]
    pub decode_share: crate::shared::prefill_share::DecodeShareArgs,
    #[command(flatten)]
    pub loop_abort: crate::shared::loop_abort::LoopAbortArgs,
    /// Absent selects the allocating recipe's automatic GPU/host embedding home.
    #[arg(long = "embedding-placement", value_enum)]
    pub embed_placement: Option<EmbedPlacement>,
    #[arg(long,value_enum,default_value_t=SelectPlacement::Device)]
    pub token_select: SelectPlacement,
    #[command(flatten)]
    pub api: ApiArgs,
    #[command(flatten)]
    pub console: crate::shared::console::ConsoleArgs,
}
/// The private observer needs an uncaptured baseline and fresh output paths.
/// Check the actual shared prewarm policy and every planned rank's path before
/// opening any checkpoint or allocating owners. The observer still opens with
/// `create_new` at attach, protecting against races after this read-only check.
fn validate_reserve_census_config(
    prewarm: bool,
    census: bool,
    trace: Option<&Path>,
    control_set: bool,
    ranks: usize,
) -> Result<()> {
    ensure!(!prewarm, "Ergo reserve census requires GRAPH_PREWARM=off");
    let trace = trace.filter(|_| census && !control_set).context(
        "Ergo reserve census requires PROFILE=census + GRAPH_TRACE without an arm switch",
    )?;
    ensure!(
        trace.is_absolute() && trace.file_name().is_some(),
        "Ergo reserve census GRAPH_TRACE must be an absolute file path: {}",
        trace.display()
    );
    ensure!(
        trace.parent().is_some_and(Path::is_dir),
        "Ergo reserve census GRAPH_TRACE parent directory missing: {}",
        trace.display()
    );
    for rank in 0..ranks {
        let output = super::graphs::reserve_census_path(trace, rank);
        match std::fs::symlink_metadata(&output) {
            Ok(_) => anyhow::bail!(
                "Ergo reserve census output already exists; use a fresh GRAPH_TRACE: {}",
                output.display()
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).with_context(|| {
                format!("check Ergo reserve census output {}", output.display())
            }),
        }
    }
    Ok(())
}

impl ServeArgs {
    fn devices(&self) -> Vec<i32> {
        std::iter::once(self.device)
            .chain(self.split_device)
            .collect()
    }
    pub fn decode_graphs(&self) -> bool {
        self.decode_graphs
            .unwrap_or_else(|| fit::default_decode_graphs(self.devices().len(), self.peers.len()))
    }
    fn validate(&self) -> Result<ErgoKvFormats> {
        if self.graph_reserve_census {
            ensure!(self.decode_graphs(), "Ergo reserve census requires decode graphs");
            validate_reserve_census_config(
                crate::shared::decode_graph::prewarm_enabled(),
                crate::shared::decode_graph::census::enabled(),
                std::env::var_os("CUTEAFD_GRAPH_TRACE").as_deref().map(Path::new),
                std::env::var_os("CUTEAFD_GRAPH_CENSUS_CONTROL").is_some(),
                self.devices().len(),
            )?;
        }
        let devices = self.devices();
        ensure!(
            devices.iter().all(|&id| id >= 0) && (devices.len() == 1 || devices[0] != devices[1]),
            "Ergo physical devices"
        );
        ensure!(
            self.peers.len() <= 8
                && self
                    .peers
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    == self.peers.len(),
            "private Ergo lane needs distinct Spark peers"
        );
        if self.decode_graphs() {
            let decode_rows = self
                .decode_rows
                .as_option()
                .unwrap_or(cuteafd_loader_plan::plan::decode_rows::DEFAULT_DECODE_ROWS) as usize;
            for rank in 0..devices.len() {
                let policy = fit::graph_policy_for_rows(devices.len(), rank, true, decode_rows)?;
                ensure!(
                    policy.bytes > 0,
                    "Ergo decode graphs require a positive graph reserve per rank"
                );
            }
        }
        ensure!(
            self.prefix.prefix_partial == Toggle::Off && !self.prefix.mimo_prefix_draft,
            "Ergo requires exact prefix frontiers (draft pages attach through the drafter)"
        );
        ensure!(
            self.draft_length.draft_context_window == 0,
            "Ergo's dSpark drafter keeps its checkpoint window; DRAFT_CONTEXT_WINDOW does not apply"
        );
        ensure!(
            self.draft.is_some() || (self.draft_kv_cache == cuteafd_core::GqaPlaneKvLayout::Fp8 && !self.draft_fp8),
            "--draft-kv-cache and --draft-fp8 need a --draft drafter"
        );
        self.draft_length.report_inactive(self.draft.is_some());
        ensure!(
            self.token_select == SelectPlacement::Device,
            "Ergo device selector required"
        );
        ensure!(
            self.listen.ip().is_loopback() || self.api.api_key_file.is_some(),
            "non-loopback Ergo needs an API key"
        );
        cuteafd_core::concurrency::validate("ergo", self.max_sequences as u64)?;
        Ok(ErgoKvFormats::resolve(
            ErgoKvFormats::DEFAULT,
            Some(self.gqa_kv_cache),
            Some(self.swa_kv_cache),
        )?)
    }
    fn prefill(&self) -> Result<PrefillPlan> {
        Ok(prefill_shape(
            self.peers.len(),
            cuteafd_loader_plan::plan::Family::prefill_limits(
                &cuteafd_loader_ergo::plan::families::ergo::ERGO,
            ),
            PrefillOverrides {
                unit_rows: self.prefill_rows.map(|n| n as u64),
                waves: self.prefill_waves.map(u64::from),
                span_rows: self.prefill_span_rows.map(|n| n as u64),
                reserve_rows: None,
            },
        )?)
    }
}

/// Fail-closed error when `ERGO_SPARK_EXL3=grouped` cannot verify Spark
/// execution-owner workspace receipts from the committed SM121 package census.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
enum ErgoGroupedAdmissionError {
    #[error(
        "Ergo grouped EXL3 Spark admission requires a committed SM121 package census \
         for TP{world} (capacity {capacity}, compiled m{compiled}); refusing admission \
         without verified execution-owner workspace receipts"
    )]
    MissingCensus {
        world: usize,
        capacity: u32,
        compiled: u32,
    },
}

fn resolve_spark_execution_owners(
    is_exl3: bool,
    exl3_mode: cuteafd_core::ErgoSparkExl3Mode,
    world: usize,
    executions: &cuteafd_core::SparkExecutions,
) -> Result<Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>> {
    resolve_spark_execution_owners_with(
        is_exl3,
        exl3_mode,
        world,
        executions,
        fit::grouped_exl3_census_owner_bytes,
    )
}

fn resolve_spark_execution_owners_with<F>(
    is_exl3: bool,
    exl3_mode: cuteafd_core::ErgoSparkExl3Mode,
    world: usize,
    executions: &cuteafd_core::SparkExecutions,
    mut grouped_census_owner: F,
) -> Result<Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>>
where
    F: FnMut(usize, cuteafd_core::OwnerExtent) -> Result<Option<cuteafd_core::OwnerBytes>>,
{
    exl3_mode.validate_ergo(is_exl3, world)?;
    let grouped_exl3 = is_exl3 && exl3_mode == cuteafd_core::ErgoSparkExl3Mode::Grouped;
    let workspace = if grouped_exl3 {
        executions
            .workspace_bytes(|extent| {
                grouped_census_owner(world, extent)?.ok_or_else(|| {
                    anyhow::Error::new(ErgoGroupedAdmissionError::MissingCensus {
                        world,
                        capacity: extent.capacity,
                        compiled: extent.compiled,
                    })
                })
            })?
            .context("Ergo grouped EXL3 Spark execution bytes overflow")?
    } else {
        executions
            .workspace_bytes(|extent| fit::owner_bytes(is_exl3, world, extent))?
            .context("Ergo resolved Spark execution bytes")?
    };
    Ok(vec![workspace; world])
}

/// Adds the reply reference's owners (RFC #573 §6) to each rank's expected receipt: the resident
/// direction table the referenced writer reads, and the pinned arena the coordinator reads it
/// from, which a worker still holds when it reports. Both grow with the served layers, unlike
/// the execution owners; without a referenced phase neither exists.
fn add_reply_ref_owners(
    owners: &mut [cuteafd_core::expert_geometry::SparkWorkspaceBytes],
    policy: ErgoPhases,
    spark_layers: usize,
) -> Result<()> {
    let Some(reply_ref) = cuteafd_loader_ergo::placement::families::ergo::ReplyRefOwners::worker(policy, owners.len())? else {
        return Ok(());
    };
    let layers = u64::try_from(spark_layers)?;
    let (table, arena) = (reply_ref.q(layers)?, reply_ref.arena(layers)?);
    for owner in owners {
        owner.device_bytes = owner.device_bytes.checked_add(table).context("Ergo Spark receipt overflow")?;
        owner.pinned_bytes = owner.pinned_bytes.checked_add(arena).context("Ergo Spark pinned receipt overflow")?;
    }
    Ok(())
}

/// Header-derived Spark admission of an admitted Ergo fit, up to the workers'
/// validated reports and before any transport: every worker receives its
/// selection, loads, builds its owners and reports. serve-ergo and the CPU
/// dry-run (`dry_run_tests`) share it. The link's intake planes land on the
/// admitted Spark home `intake_home`.
#[allow(clippy::too_many_arguments)]
pub(super) fn admit_spark(
    input: &PlanInput,
    spark: &placement::SparkWorkingSet,
    cfg: &ErgoConfig,
    prefill: PrefillPlan,
    decode: usize,
    peers: &[SocketAddr],
    policy: ErgoPhases,
    intake_home: u8,
) -> Result<placement::PreparedSparkLink> {
    let catalog = input.expert_catalog()?;
    let is_exl3 = catalog.exl3().is_some();
    let exl3_mode = cuteafd_core::resolve_ergo_spark_exl3_mode(is_exl3, peers.len())?;
    let input_rows = cuteafd_core::ergo_expert_input();
    input_rows.validate(is_exl3).map_err(anyhow::Error::msg)?;
    let geometry = ExpertGeometry::ERGO;
    let prepared = fit::prepared_spark_link(cfg, prefill, policy, decode, peers.len(), intake_home)?;
    let spec = prepared.geometry();
    let endpoint = spec.endpoints.endpoint;
    tracing::info!(expert_input = input_rows.label(), ingress = ?endpoint.ingress,
        request_row_bytes = endpoint.ingress.request_row_bytes(geometry.hidden as usize),
        "Ergo Spark request rows");
    let executions = fit::spark_executions_for_rows(
        is_exl3,
        prefill.waves,
        prefill.unit_rows,
        u32::try_from(decode)?,
    )?;
    let admission = ModelAdmission::for_clients(
        geometry,
        endpoint,
        spec.endpoints.rings,
        1,
        executions.clone(),
    )?;
    let mut execution_owners = resolve_spark_execution_owners(
        is_exl3,
        exl3_mode,
        peers.len(),
        &executions,
    )?;
    add_reply_ref_owners(&mut execution_owners, policy, spark.spark_layers.len())?;
    let view = input
        .checkpoint()
        .view
        .as_ref()
        .context("Ergo selected checkpoint view absent")?;
    ensure!(
        spark.spark_ranks == peers.len() && !spark.spark_layers.is_empty(),
        "Ergo solved remote world mismatch"
    );
    SparkAdmission::plan_view(
        view,
        geometry,
        Some(catalog),
        spark,
        peers.len(),
        admission,
        None,
    )?
    .with_execution_owners(execution_owners)?
    .select(peers)?;
    Ok(prepared)
}

/// serve-ergo's one resolution of (format, transform) per phase (RFC #573 §1a), from the
/// forwarded keys every Spark worker resolves too and this checkpoint's `reply_ref` entry.
/// A refusal is fatal before any allocation. Also returns what this package serves with every
/// reply key unset, for the reports.
pub(super) fn reply_phases(
    checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    native: cuteafd_loader_ergo::families::ergo::NativeSparkFormat,
    world: usize,
) -> Result<(ErgoPhases, ErgoPhases)> {
    let inputs = ReplyInputs::requested(native, replies::sidecar(checkpoint), world);
    let phases = ErgoPartialPolicy::resolve(inputs)?;
    tracing::info!(target: "cuteafd::spark_reply", prefill = %phases.prefill, decode = %phases.decode,
        reason = ErgoPartialPolicy::prefill_reason(inputs),
        "Ergo Spark replies: the reference applies to prefill replies only");
    Ok((phases, ErgoPartialPolicy::resolve(inputs.omitted())?))
}

fn open_spark<'a>(
    library: &'a Arc<NativeLibrary>,
    device: Device<'a>,
    input: &PlanInput,
    fit: &fit::AdmittedErgo,
    cfg: &ErgoConfig,
    prefill: PrefillPlan,
    decode: usize,
    peers: &[SocketAddr],
    policy: ErgoPhases,
) -> Result<SparkLink<'a>> {
    let is_exl3 = input.expert_catalog()?.exl3().is_some();
    let prepared = admit_spark(input, &fit.spark, cfg, prefill, decode, peers, policy, fit.intake_home)?;
    device.run(|| link_spark_for_backend(library, prepared, peers, is_exl3))
}

/// serve-ergo's post-admission half of `open_spark`: builds the Spark link on the
/// admitted geometry and bootstraps every rank's session (the workers' ready handshake).
/// Runs on the coordinator's current device.
pub(super) fn link_spark<'a>(
    library: &'a Arc<NativeLibrary>,
    prepared: placement::PreparedSparkLink,
    peers: &[SocketAddr],
) -> Result<SparkLink<'a>> {
    link_spark_for_backend(library, prepared, peers, false)
}

pub(super) fn link_spark_for_backend<'a>(
    library: &'a Arc<NativeLibrary>,
    prepared: placement::PreparedSparkLink,
    peers: &[SocketAddr],
    is_exl3: bool,
) -> Result<SparkLink<'a>> {
    let geometry = ExpertGeometry::ERGO;
    let spec = prepared.geometry();
    let endpoint = spec.endpoints.endpoint;
    let mut link = SparkLink::prepared(
        library,
        SparkWorld::canonical(peers.len())?,
        peers,
        TcpTransportConfig {
            max_frame_bytes: spec.endpoints.rings.max_frame_bytes,
            ..Default::default()
        },
        prepared,
    )?;
    let exl3_mode = cuteafd_core::resolve_ergo_spark_exl3_mode(is_exl3, peers.len())?;
    link.set_expect_installed_grouping(geometry.publishes_installed_grouping_for(
        is_exl3,
        peers.len(),
        exl3_mode,
    ))?;
    link.enable_terminal_ownership(Arc::clone(library))?;
    let mut shape = SparkSessionShape::for_geometry(
        endpoint.capacity,
        geometry,
        super::exchange::request_dtype(cuteafd_core::ergo_expert_input()),
    )?;
    shape.flags |= cuteafd_transport::EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REPLIES;
    let (send, recv) = endpoint
        .wire_bytes(geometry)
        .context("Ergo partial endpoint wire geometry")?;
    shape.request_wire_bytes = send;
    shape.response_wire_bytes = recv;
    link.bootstrap(&shape)?;
    Ok(link)
}

pub(super) struct RuntimeRequest<'a> {
    /// Internal qualification only, independent of the public serving policy.
    pub bms_golden: Option<super::golden::BmsGolden>,
    pub target_prefill: Option<cuteafd_loader_placement::formats::mul1_prefill::Precision>,
    pub snapshot: &'a Path,
    pub native_lib: &'a Path,
    pub manifest: &'a Path,
    pub physical: &'a [i32],
    pub peers: &'a [SocketAddr],
    pub pool_tokens: Option<u64>,
    pub max_context: Option<usize>,
    pub rtx_expert_layers: OnboardSetting,
    pub max_sequences: usize,
    pub decode_rows: DecodeRowsSetting,
    pub prefill: PrefillPlan,
    pub packing: crate::shared::prefill_packing::PackingMode,
    pub kv: ErgoKvFormats,
    pub decode_graphs: bool,
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    pub graph_reserve_census: bool,
    pub prefix: &'a PrefixArgs,
    pub embed_placement: Option<EmbedPlacement>,
    pub mark_slots: Option<usize>,
    pub device_sampling: bool,
    pub draft: Option<super::draft::DraftArgs<'a>>,
    /// `ergo-golden --dump-taps`: also capture every tap row the drafter appends.
    pub tap_record: Option<std::rc::Rc<super::draft::TapRecord>>,
}

#[derive(Clone, Copy)]
pub(super) struct MountedMeta {
    pub shape: Shape,
    pub decode: u32,
    pub pool_tokens: u64,
    pub onboarded: usize,
    pub active_sparks: usize,
    pub is_exl3: bool,
}

fn start(
    args: &ServeArgs,
    input: &PlanInput,
    eos: Vec<u32>,
    receive: &mut tokio::sync::mpsc::Receiver<cuteafd_api::openai::NativeRequest>,
    stats: &Mutex<serde_json::Value>,
    initialized: impl FnOnce((usize, usize, usize)) -> Result<()>,
) -> Result<()> {
    let kv = args.validate()?;
    let physical = args.devices();
    let prefill = args.prefill()?;
    let mut prefix = args.prefix.clone();
    prefix.resolve_entries(args.max_sequences);
    let graphs = args.decode_graphs();
    let req = RuntimeRequest {
        bms_golden: None,
        target_prefill: None,
        snapshot: &args.snapshot,
        native_lib: &args.native_lib,
        manifest: &args.manifest,
        physical: &physical,
        peers: &args.peers,
        pool_tokens: args.pool_tokens,
        max_context: args.max_context,
        rtx_expert_layers: args.rtx_expert_layers,
        max_sequences: args.max_sequences,
        decode_rows: args.decode_rows,
        prefill,
        packing: args.prefill_packing,
        kv,
        decode_graphs: graphs,
        decode_graph_buckets: args.decode_graph_buckets,
        graph_reserve_census: args.graph_reserve_census,
        prefix: &prefix,
        embed_placement: args.embed_placement,
        mark_slots: None,
        device_sampling: true,
        draft: args.draft.as_deref().map(|snapshot| super::draft::DraftArgs {
            snapshot,
            kv_cache: args.draft_kv_cache,
            fp8: args.draft_fp8,
        }),
        tap_record: None,
    };
    with_runtime(
        input,
        &req,
        |library, inventory, admitted, shape, active_sparks, prefill, policies| {
            super::ready::publish_inputs(
                &args.snapshot,
                library.loaded_path(),
                &args.manifest,
                inventory,
                admitted,
                shape,
                active_sparks,
                prefill,
                policies,
                graphs,
            )?;
            if args.draft.is_some() {
                crate::shared::draft::report::publish(drafter_report(&physical, &admitted.solved)?);
            }
            inventory.record(
                "ergo",
                &inventory
                    .gpus
                    .iter()
                    .map(|gpu| gpu.free_bytes)
                    .collect::<Vec<_>>(),
            );
            Ok(())
        },
        |_cfg, adapter, library, meta, policies, devices, solved| {
            // Reserve and validate selector/prefix owners on the scheduler's allocator
            // before reporting readiness, not from an estimated second solve.
            publish_resolved_settings(
                prefill,
                meta.decode,
                meta.shape,
                meta.pool_tokens,
                meta.onboarded,
                &prefix,
                policies,
                graphs,
                kv,
                args.draft.is_some().then_some((args.draft_kv_cache, args.draft_fp8)),
            );
            let last = devices.last().copied().context("Ergo scheduler device")?;
            last.run(|| {
                scheduler::schedule(
                    adapter,
                    &args.snapshot,
                    receive,
                    stats,
                    args.max_sequences,
                    eos,
                    &prefix,
                    args.draft_length,
                    args.decode_share,
                    args.loop_abort.config(),
                    args.token_select,
                    crate::shared::gpu_turn::primary_process_gpu_turn(physical.len() > 1),
                    || {
                        super::ready::check_usage(library, &physical, solved)?;
                        initialized((meta.shape.context, meta.onboarded, meta.active_sparks))
                    },
                )
            })
        },
    )
}

pub(super) fn resolve_decode_rows(
    rows: DecodeRowsSetting,
    max_sequences: usize,
    gpus: usize,
    unit: usize,
) -> Result<u32> {
    let decode = decode_rows::resolve(
        &cuteafd_loader_ergo::plan::families::ergo::ERGO,
        DecodeRowsRequest {
            requested: rows.as_option(),
            concurrency: max_sequences as u64,
            decode_lanes: 1,
            rtx_gpus: gpus,
            draft_length: None,
        },
    )?;
    ensure!(
        decode <= cuteafd_loader_ergo::families::ergo::lane::MAX_DECODE_ROWS as u32 && decode as usize <= unit,
        "Ergo decode row allocation outside native capacity"
    );
    Ok(decode)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn with_runtime<T>(
    input: &PlanInput,
    req: &RuntimeRequest<'_>,
    on_admitted: impl FnOnce(
        &Arc<NativeLibrary>,
        &RuntimeInventory,
        &fit::AdmittedErgo,
        Shape,
        usize,
        PrefillPlan,
        &[cuteafd_loader_placement::placement::graph_reserve::Resolved],
    ) -> Result<()>,
    body: impl for<'r, 'l> FnOnce(
        &ErgoConfig,
        &scheduler::Adapter<'r, 'l, Mounted<'r, 'l>>,
        &Arc<NativeLibrary>,
        MountedMeta,
        &[cuteafd_loader_placement::placement::graph_reserve::Resolved],
        &[Device<'l>],
        &cuteafd_loader_placement::placement::planner::ResolvedPlan,
    ) -> Result<T>,
) -> Result<T> {
    refuse_target_head(crate::shared::target_head::TargetHead::configured())?;
    let kv = req.kv;
    let checkpoint = input.checkpoint();
    let cfg = ErgoConfig::from_hf(&checkpoint.config)?;
    cfg.release_geometry()?;
    let catalog = input.expert_catalog()?;
    ensure!(
        catalog.routed_experts().geometry()? == ExpertGeometry::ERGO,
        "Ergo exact expert catalog"
    );
    let is_exl3 = catalog.exl3().is_some();
    let native = cuteafd_loader_ergo::families::ergo::NativeSparkFormat::from_exl3(is_exl3);
    if !req.peers.is_empty() && !native.supports(req.peers.len())
        && matches!(req.rtx_expert_layers.resolve(cfg.routed_layers()),
            placement::Onboard::Layers(n) if n < cfg.routed_layers()) {
        anyhow::bail!("{}", native.refusal(req.peers.len()));
    }
    let reply_formats = cuteafd_core::spark_reply::requested();
    let (policy, omitted) = reply_phases(checkpoint, native, req.peers.len())?;
    ensure!(
        !req.peers.is_empty() || req.rtx_expert_layers != OnboardSetting::Layers(0),
        "Ergo without Spark peers requires local routed experts"
    );

    let physical = req.physical;
    let gpus = physical.len();
    let prefill = req.prefill;
    let unit = usize::try_from(prefill.unit_rows)?;
    let waves = usize::try_from(prefill.waves)?;
    ensure!(
        (1..=4096).contains(&unit) && (1..=3).contains(&waves),
        "Ergo prefill shape outside admitted native lane"
    );
    let decode = resolve_decode_rows(req.decode_rows, req.max_sequences, gpus, unit)?;
    // `--max-context-tokens auto` parses to 0: resolve it with the planner's rule.
    let context = usize::try_from(
        fit::requested_context(cfg.max_position as u64, req.max_context.map(|n| n as u64))
            .map_err(anyhow::Error::msg)?,
    )?;
    let core = CoreInventory::from_checkpoint(&cfg, checkpoint)?;
    let target_mount = weight_layout::target_mount_load(checkpoint, gpus)?;
    let global = GlobalLayout::new(&cfg, &core)?;
    ensure!(
        global.stored_head_outputs(cfg.vocab_size) == cfg.vocab_size,
        "Ergo private native head requires exact stored vocabulary width"
    );
    let manifest = input.programs_manifest(req.manifest)?;
    // The drafter's linked BF16 projections, resolved by role against the installed
    // inventory before any sample, admission or mount.
    req.draft
        .map(|draft| fit::draft::DraftPrograms::resolve(draft.snapshot, req.max_sequences, draft.fp8, &manifest))
        .transpose()
        .context("Ergo dSpark drafter refused (SPECULATOR=off serves without it)")?;
    let local_package = if req.rtx_expert_layers == OnboardSetting::Layers(0) {
        fit::LocalPackage::Missing("explicitly disabled routed RTX experts".into())
    } else {
        let local = fit::local_workspace(catalog, Some(req.manifest), gpus, prefill.unit_rows)?;
        ensure!(
            matches!(local, fit::LocalPackage::Installed(_)),
            "requested native local Ergo routed AOT package absent ({local:?})"
        );
        local
    };
    publish_replies(policy, omitted, reply_formats);

    if let Err(old) = cuteafd_core::set_expert_geometry(ExpertGeometry::ERGO) {
        ensure!(
            old == ExpertGeometry::ERGO,
            "Ergo geometry already set to {old:?}"
        );
    }
    use crate::shared::memory::device::Device as Gpu;
    // SAFETY: private manifest/native artifact and checkpoint have been bound to Ergo geometry.
    let library = Arc::new(unsafe {
        NativeLibrary::load_for_experts(req.native_lib, ExpertGeometry::ERGO)?
    });
    if gpus == 2 {
        ensure!(
            crate::shared::peer_split::probed_device(&library, physical[0], Some(physical[1]))?
                == Some(physical[1]),
            "Ergo requires bidirectional peer access"
        );
    }
    let devices: Vec<_> = physical
        .iter()
        .map(|&id| Gpu {
            library: &library,
            id,
        })
        .collect();
    let package = req.target_prefill.map(|_| input.manifest(req.manifest)).transpose()?;
    let target_prefill = if let (Some(precision), Some(package)) = (req.target_prefill, package.as_deref()) {
        ensure!(gpus == 1, "Ergo MUL1 prefill requires TP1");
        let sms = devices[0].run(|| library.sm_count())?;
        Some(weight_layout::TargetPrefill { sms, precision, package })
    } else { None };
    let projections = weight_layout::projections_for_target(
        &cfg,
        &core,
        gpus,
        unit,
        decode as usize,
        Some(&manifest),
        target_prefill,
    )?;
    let programs: Vec<Programs<'_>> = devices
        .iter()
        .map(|device| device.run(|| match &req.bms_golden {
            Some(package) => library.programs()?.with_manifest_value(package.manifest()),
            None => library.programs()?.with_manifest(req.manifest),
        }))
        .collect::<Result<_>>()?;
    let inventory =
        RuntimeInventory::measure(&library, physical, InventoryPhase::PreWeight, |id| {
            let rank = physical
                .iter()
                .position(|&x| x == id)
                .context("Ergo sample rank")?;
            if gpus == 2 {
                library.peer_exchange_initialize()?;
                library.peer_abort_initialize()?;
                if cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics() {
                    library.peer_diagnostic_initialize()?;
                }
            }
            RankCore::preload(
                &programs[rank],
                devices[rank],
                &cfg,
                &global,
                rank,
                gpus,
                &projections[rank],
                kv.full,
                kv.sliding,
            )?;
            // Admission picks the Spark home after this sample, so every rank
            // that could combine Spark replies holds the combine and wire modules.
            if !req.peers.is_empty() {
                CoordinatorCombine::load(&programs[rank], Reply::spark(policy, true))?;
                CoordinatorCombine::load(&programs[rank], Reply::spark(policy, false))?;
                super::execution::preload_wire(&programs[rank], devices[rank])?;
            }
            if matches!(local_package, fit::LocalPackage::Installed(_)) {
                super::local::LocalRank::preload(&programs[rank], devices[rank], gpus, unit, is_exl3)?;
                if rank == 0 {
                    CoordinatorCombine::load(&programs[rank], Reply::LOCAL)?;
                }
            }
            // The drafter's home (the head rank) links its exact projection programs
            // here, so their modules are measured and a missing one fails before any mount.
            if let Some(draft) = req.draft.filter(|_| rank + 1 == gpus) {
                devices[rank].run(|| crate::shared::speculation::block_dspark::preload_projections(
                    &programs[rank], draft.snapshot, super::draft::matrices(draft.fp8),
                    super::draft::draft_batch(req.max_sequences)))?;
            }
            Ok(())
        })?;
    let mem = cuteafd_core::memory_policy::MemoryPolicy::current();
    let card_bytes: Vec<_> = inventory
        .gpus
        .iter()
        .map(|gpu| mem.gpu_cap_bytes(gpu.total_bytes))
        .collect();
    let mut budgets = inventory
        .gpus
        .iter()
        .enumerate()
        .map(|(rank, gpu)| {
            fit::measured_budget(
                rank as u8,
                gpu.total_bytes,
                card_bytes[rank],
                placement::reserve::gpu("ergo"),
                gpu.free_bytes,
            )
        })
        .collect::<Vec<_>>();
    let spark_bytes = if req.peers.is_empty() {
        vec![]
    } else {
        cuteafd_loader_placement::serving_capacity::spark_memory::runtime_bytes(
            &req.peers
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
        )?
    };
    ensure!(
        spark_bytes.len() == req.peers.len(),
        "Ergo Spark budget world"
    );
    budgets.extend(
        spark_bytes
            .iter()
            .enumerate()
            .map(|(rank, &bytes)| fit::spark_budget(rank as u8, bytes)),
    );
    let cache = if req.bms_golden.is_some() {
        ErgoCacheLayout::for_bms_writer(&cfg, kv.full, kv.sliding, req.max_sequences, decode as usize)?
    } else {
        ErgoCacheLayout::with_formats(&cfg, gpus, kv.full, kv.sliding)?
    };
    let ctx = fit::serving_context(cfg.max_position as u64, req.max_context.map(|n| n as u64));
    // The drafter's exact owners, charged once on the head rank before any allocation.
    let draft_owners = req
        .draft
        .map(|draft| {
            fit::draft::DraftOwners::from_snapshot(draft.snapshot, &cfg, fit::draft::DraftRequest {
                gpus,
                slots: req.max_sequences,
                sms: inventory.gpus[gpus - 1].sms as usize,
                context,
                unit_rows: unit,
                waves,
                decode_rows: decode as usize,
                kv_cache: draft.kv_cache,
                fp8: draft.fp8,
            })
            .context("Ergo dSpark drafter refused (SPECULATOR=off serves without it)")
        })
        .transpose()?;
    let mut facts = PoolFacts::new(ctx, req.pool_tokens, fit::PAGE_ROWS);
    facts.memory = fit::draft::pool_unit_bytes(&cache, draft_owners.as_ref())?
        .into_iter()
        .zip(&card_bytes)
        .map(|(bytes_per_unit, &available_bytes)| PoolMemory {
            available_bytes,
            bytes_per_unit,
        })
        .collect();
    let pool = placement::prepare_pool(facts)?;
    let (host_total, host_available) = cuteafd_loader_io::formats::mapped_preload::host_memory()?;
    let host = fit::HostInput {
        total: host_total,
        available: host_available,
        reserve: req.prefix.host_cache_headroom_bytes,
        prefix_bytes: match req.prefix.host_cache_bytes {
            HostBudget::Auto => None,
            HostBudget::Bytes(bytes) => Some(bytes),
        },
        prefix_entries: req.prefix.prefix_cache_entries as u64,
        device_sampling: req.device_sampling,
    };
    let draft_page_bytes = draft_owners
        .as_ref()
        .map(fit::draft::DraftOwners::page_bytes)
        .transpose()?
        .unwrap_or(0);
    let host_active = host
        .quotas_for_layout(&cfg, context as u64, req.max_sequences as u64, &cache, draft_page_bytes)
        .map_err(anyhow::Error::msg)?
        .prefix_bytes
        > 0;
    let mark_slots = req.mark_slots.unwrap_or_else(|| {
        req.prefix
            .mark_rule_with_host(req.max_sequences, host_active)
            .slots(cache.total_mark_bytes as usize)
    });
    let sparknest = crate::shared::experts::rtx::push::PushPolicy::for_snapshot(&checkpoint.snapshot)?
        == crate::shared::experts::rtx::push::PushPolicy::Required;
    let homes = fit::embedding_homes(
        req.embed_placement.map(|placement| match placement {
            EmbedPlacement::Gpu => EmbeddingHome::Device(0),
            EmbedPlacement::Host => EmbeddingHome::HostPinned,
        }),
        sparknest,
    )
    .map_err(anyhow::Error::msg)?;
    let graphs = req.decode_graphs;
    let graph_physical_sms = [inventory.gpus[0].sms, inventory.gpus.get(1).map_or(0, |gpu| gpu.sms)];
    let production = fit::ProductionInput {
        full_format: kv.full,
        sliding_format: kv.sliding,
        cfg: &cfg,
        core: &core,
        projections,
        catalog,
        budgets,
        host,
        prefill,
        embedding_homes: homes,
        slots: req.max_sequences as u64,
        decode_rows: decode,
        mark_slots: mark_slots as u64,
        context: context as u64,
        pool,
        partial_replies: policy,
        local: local_package,
        fixed: vec![],
        decode_graphs: graphs,
        target_mount,
        draft: draft_owners.clone(),
    };
    let prepared = if req.bms_golden.is_some() {
        production.prepare_bms_golden(&programs[0], req.prefix.mark_rule(req.max_sequences).budget_bytes)?
    } else {
        production.prepare()?
    };
    let admitted = prepared.admit(fit::production_request(
        ctx,
        req.pool_tokens,
        req.rtx_expert_layers.resolve(cfg.routed_layers()),
        PrefillShape {
            rows: prefill.unit_rows,
            waves: prefill.waves,
        },
        Operation::Serving,
        None,
        policy.formats(),
    ))?;
    let onboarded = admitted.placement.onboard_layers;
    let active_sparks = admitted.spark.spark_ranks;
    // The reserve census measures graphs; only a served layout reports what is unmeasured.
    if !req.graph_reserve_census {
        use cuteafd_loader_ergo::plan::families::ergo::measured::{ExpertMath, ServingCell};
        let cell = ServingCell {
            config: &checkpoint.config,
            core: checkpoint.core_view(),
            rtx: gpus,
            sparks: active_sparks,
            drafted: req.draft.is_some(),
            kv,
            replies: policy,
            experts: ExpertMath::selected(native, active_sparks),
        };
        for warning in cell.unmeasured() {
            warning.emit();
        }
    }
    ensure!(
        onboarded <= cfg.routed_layers()
            && (active_sparks == req.peers.len() || active_sparks == 0),
        "Ergo allocating local/remote cover differs"
    );
    let pages = usize::try_from(admitted.placement.pool_tokens / fit::PAGE_ROWS)?;
    let shape = Shape {
        unit_rows: unit,
        waves,
        context: usize::try_from(admitted.solved.served_context())?,
        slots: req.max_sequences,
        decode_rows: decode as usize,
        host_prefix_bytes: admitted.host.prefix_bytes,
    };
    let step = fit::step_tables(unit, shape.decode_rows, context as u64, waves, &cache)?;
    let policies = admitted.graph_policies.clone();
    on_admitted(
        &library,
        &inventory,
        &admitted,
        shape,
        active_sparks,
        prefill,
        &policies,
    )?;
    let mut caches = Vec::new();
    for &device in &devices {
        caches.push(RankCache::allocate(
            device,
            &cfg,
            &admitted.cache,
            req.max_sequences,
            pages,
        )?);
    }
    let mut ranks = Vec::new();
    let (rope_cos, rope_sin) = fit::rope_tables(&cfg, context as u64)?.planes()?;
    for (i, &device) in devices.iter().enumerate() {
        let layouts = admitted
            .layouts
            .iter()
            .map(|layer| &layer[i])
            .collect::<Vec<_>>();
        let arena = DeviceWeightArena::new(
            device,
            weight_layout::coordinator_arena(
                i,
                gpus,
                &admitted.global,
                &layouts,
                admitted.embedding,
            )?,
            ArenaTag::weights("ergo/target"),
        )?;
        let dense = DenseLoad::mount(&library);
        dense.admit_mount(weight_layout::rank_mount_load(
            layouts.iter().flat_map(|l| l.native.values()).chain(
                (i + 1 == gpus)
                    .then_some(admitted.global.head_native.as_ref())
                    .flatten(),
            ),
            target_mount,
        )?)?;
        let stream = Stream::new(device)?;
        let weights = RankWeights::load(
            device,
            &cfg,
            checkpoint,
            i,
            gpus,
            &admitted.global,
            &layouts,
            admitted.embedding,
            &arena,
            &dense,
            stream.raw,
        )?;
        stream.drain()?;
        drop(dense);
        let rank_core = RankCore::load(
            &programs[i],
            device,
            &cfg,
            &admitted.global,
            i,
            gpus,
            &admitted.projections[i],
            kv.full,
            kv.sliding,
            stream.raw,
        )?;
        let lane = LaneStorage::allocate(
            device,
            LanePlanes::with_sliding_format(&cfg, gpus, unit, waves, kv.sliding)?,
        )?;
        let step_storage = StepStorage::allocate(device, step, stream.raw)?;
        let rope = std::rc::Rc::new(upload_rope(device, &rope_cos, &rope_sin)?);
        ranks.push(Rank {
            stream,
            core: rank_core,
            weights,
            lane,
            step: step_storage,
            rope,
        });
    }
    let readers = ranks
        .iter()
        .map(|r| {
            vec![Reader {
                device: r.stream.device.id,
                stream: r.stream.raw,
            }]
        })
        .collect();
    let mut local = Vec::new();
    if onboarded > 0 {
        for (i, &device) in devices.iter().enumerate() {
            if is_exl3 {
                local.push(super::local::LocalRank::mount_exl3(
                    &programs[i],
                    device,
                    catalog,
                    i,
                    gpus,
                    onboarded,
                    unit,
                )?);
            } else {
                let tensors = catalog
                    .fp8()
                    .context("Ergo local requires official MXFP4 tensors")?;
                local.push(super::local::LocalRank::mount(
                    &programs[i],
                    device,
                    tensors,
                    i,
                    gpus,
                    onboarded,
                    unit,
                )?);
            }
        }
    }
    let link = if active_sparks > 0 {
        Some(open_spark(
            &library,
            devices[usize::from(admitted.intake_home)],
            input,
            &admitted,
            &cfg,
            prefill,
            decode as usize,
            req.peers,
            policy,
        )?)
    } else {
        None
    };
    // RFC #573: a referenced phase reads every Spark rank's derived directions once, into the
    // pinned host table on the intake home, before the first unit.
    let reply_ref = match &link {
        Some(_) if policy.reference() => {
            let home = usize::from(admitted.intake_home);
            let view = checkpoint.view.as_ref().context("SPARK_REPLY_TRANSFORM=mean needs the selected checkpoint view")?;
            Some(super::reply_ref::ReplyRefCombine::open(&library, devices[home], &programs[home], view,
                req.peers, onboarded + 1..cfg.layers, waves)?)
        }
        _ => None,
    };
    let selector_owners = admitted
        .solved
        .facts
        .allocations
        .iter()
        .filter(|a| a.id.starts_with("selector."))
        .cloned()
        .collect::<Vec<_>>();
    let (drafter, mounted_draft) = match (req.draft, &draft_owners) {
        (Some(args), Some(owners)) => {
            let home = devices[gpus - 1];
            let embedding = &ranks[0];
            let config = cuteafd_loader_plan::formats::block_dspark::BlockDsparkConfig::read(args.snapshot)?;
            let table = embedding.weights.embedding.as_ref().context("Ergo embedding owner absent")?.buffer();
            let row_bytes = cfg.hidden * 4;
            let mut row = vec![0u8; row_bytes];
            embedding.stream.copy_d2h(&mut row, crate::shared::prefix::view(table,
                config.mask_token as usize * row_bytes, row_bytes)?)?;
            let stream = ranks[gpus - 1].stream.raw;
            let drafter = super::draft::load(&library, &programs[gpus - 1], home, stream, args, owners,
                req.max_sequences, context, usize::try_from(admitted.placement.pool_tokens)?,
                super::draft::mask_row(&row)?)?;
            // `ergo.draft.load.upload` lives only in DraftLoad: free the shared synchronous
            // upload window the drafter grew instead of holding it until the startup seal.
            crate::shared::memory_report::release_load_staging(&library)?;
            let draft_rows = super::draft::draft_batch(req.max_sequences) * config.block;
            let mounted = super::draft::MountedDraft {
                taps: super::draft::TapOwners::allocate(home, stream, cfg.hidden, unit, waves, decode as usize)?,
                input: super::draft::InputOwners::allocate(devices[0], home, draft_rows, cfg.hidden)?,
            };
            (Some(std::rc::Rc::new(drafter)), Some(mounted))
        }
        (None, None) => (None, None),
        _ => anyhow::bail!("Ergo drafter request and admitted owners differ"),
    };
    let mut executor = Mounted::mount(
        &programs,
        &cfg,
        ranks,
        &caches,
        shape,
        step,
        pages,
        link,
        usize::from(admitted.intake_home),
        local,
        policy,
        0,
        graphs.then(|| policies.clone()),
        selector_owners,
        is_exl3,
        mounted_draft,
        reply_ref,
    )?;
    executor.resolve_live_rows(req.decode_graph_buckets, is_exl3)?;
    executor.prewarm_graphs()?;
    library.seal_sync_h2d_staging()?;
    if req.graph_reserve_census {
        executor.start_reserve_census(|| serde_json::json!({
            "checkpoint": checkpoint.view.as_ref().map(|view| view.fingerprint()),
            "programs": cuteafd_loader_ergo::serving_capacity::ergo_graphs::manifest_fingerprint(req.manifest),
            "physical_sms": graph_physical_sms,
            "driver": inventory.gpus.iter().map(|gpu| &gpu.driver).collect::<Vec<_>>(),
            "gpus": gpus, "sparks": active_sparks, "onboard": onboarded,
            "full": kv.full, "sliding": kv.sliding, "decode_rows": decode,
            "slots": req.max_sequences, "context": context,
            "pool_tokens": pool.requested(), "admitted_pool_tokens": admitted.placement.pool_tokens,
            "served_context": shape.context, "prefill_rows": prefill.unit_rows,
            "prefill_waves": prefill.waves, "intake_home": admitted.intake_home,
            "reply_formats": reply_formats,
            "reply_prefill": cuteafd_core::SparkReplyFormat::from(policy.prefill.format),
            "reply_decode": cuteafd_core::SparkReplyFormat::from(policy.decode.format),
            "reply_prefill_reference": policy.prefill.reference,
            "embedding_home": format!("{:?}", admitted.embedding),
            "prefill_span_rows": prefill.span_rows,
        }))?;
    }
    let adapter = scheduler::Adapter::new(&cfg, &caches, readers, executor, shape, req.packing,
        drafter.map(|drafter| {
            let serving = drafter.clone() as std::rc::Rc<dyn super::draft::Drafter + '_>;
            let serving = match &req.tap_record {
                Some(record) => std::rc::Rc::new(super::draft::Recording {
                    inner: serving,
                    record: record.clone(),
                    library: &library,
                }) as std::rc::Rc<dyn super::draft::Drafter + '_>,
                None => serving,
            };
            (serving, super::prefix::PrefixDrafter::dspark(&drafter))
        }))?;
    let _ = req.snapshot;
    body(
        &cfg,
        &adapter,
        &library,
        MountedMeta {
            shape,
            decode,
            pool_tokens: admitted.placement.pool_tokens,
            onboarded,
            active_sparks,
            is_exl3,
        },
        &policies,
        &devices,
        &admitted.solved,
    )
}

/// The omitted prefill format and transform depend on the experts and the package, which the
/// bench capture cannot see: publish the served replies and this package's defaults, and log
/// the replies.
fn publish_replies(phases: ErgoPhases, omitted: ErgoPhases, formats: cuteafd_core::spark_reply::SparkReplyFormats) {
    for [name, value, default] in reply_records(phases, omitted) {
        cuteafd_bench::context::set_resolved_with_default(&name, &value, &default);
    }
    let [prefill, decode] = [phases.prefill, phases.decode]
        .map(|phase| cuteafd_core::SparkReplyFormat::from(phase.format).to_string());
    crate::shared::bench_seam::log_reply_formats(&prefill, &decode, formats);
}

/// The reports' `[name, served value, default]` of the prefill format and the transform.
fn reply_records(phases: ErgoPhases, omitted: ErgoPhases) -> [[String; 3]; 2] {
    let format = |phases: ErgoPhases| cuteafd_core::SparkReplyFormat::from(phases.prefill.format).to_string();
    let transform = |phases: ErgoPhases| if phases.reference() { "mean" } else { "off" }.to_owned();
    [["spark-prefill-reply-format".into(), format(phases), format(omitted)],
        ["spark-reply-transform".into(), transform(phases), transform(omitted)]]
}

/// Ergo's target logits always run its native head program (`core_ops.rs`
/// logits), never the shared BF16 cuBLAS head, so the diagnostic exact
/// route cannot be honoured. Refuse it instead of silently ignoring it.
fn refuse_target_head(head: crate::shared::target_head::TargetHead) -> Result<()> {
    anyhow::ensure!(
        head != crate::shared::target_head::TargetHead::Exact,
        "Ergo refuses TARGET_HEAD=exact: its target logits run the native Ergo head program, not a BF16 cuBLAS head; leave TARGET_HEAD unset (or tensor)"
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn publish_resolved_settings(
    prefill: PrefillPlan,
    decode: u32,
    shape: Shape,
    pool_tokens: u64,
    onboarded: usize,
    prefix: &PrefixArgs,
    policies: &[cuteafd_loader_placement::placement::graph_reserve::Resolved],
    graphs: bool,
    kv: ErgoKvFormats,
    draft: Option<(cuteafd_core::GqaPlaneKvLayout, bool)>,
) {
    let graph_reserve = if !graphs || policies.is_empty() {
        "0".to_string()
    } else {
        policies
            .iter()
            .map(|r| r.bytes.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    cuteafd_bench::context::ResolvedSettings::prefill(prefill)
        .value("decode-rows", decode)
        .value("pool-tokens", pool_tokens)
        .value("max-context-tokens", shape.context)
        .value("rtx-expert-layers", onboarded)
        .value("prefix-cache-entries", prefix.prefix_cache_entries)
        .value("decode-graphs", graphs)
        .value("gpu-graph-reserve", graph_reserve)
        .value("max-sequences", shape.slots)
        .value("gqa-kv-cache", kv.full.label())
        .value("swa-kv-cache", kv.sliding.label())
        .value("draft-mode", if draft.is_some() { "dspark" } else { "no speculation" })
        .value("draft-kv-cache", draft.map_or("off", |(kv, _)| kv.label()))
        .value("draft-fp8", draft.is_some_and(|(_, fp8)| fp8))
        .publish();
}

/// Admitted dSpark drafter projection: whole on the head rank (GPU 0 on 1 RTX,
/// GPU 1 on 2 RTX), including the paged draft K/V planes planned under `Category::Kv`.
fn drafter_report(
    devices: &[i32],
    plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
) -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{self, Kind, Placement};
    let lead = fit::draft::home(devices.len())?;
    report::from_plan(Kind::Dspark, Placement::Whole, lead, devices, plan, |owner| {
        owner.id.starts_with("ergo.draft.kv.")
    })
}

pub async fn run(args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    ensure!(cuteafd_loader_placement::formats::mul1_prefill::qualification_precision()?.is_none(),
        "Ergo MUL1 prefill qualification is restricted to the golden runner");
    let kv = args.validate()?;
    let _ = kv;
    let view = args
        .attention
        .selected_view
        .clone()
        .map(Ok)
        .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    args.attention.validate_view(&view)?;
    crate::cli::publish_core_view(&view);
    let model = args
        .model_id
        .clone()
        .or_else(|| cuteafd_api::openai::snapshot_model_id(&args.snapshot))
        .context("Ergo snapshot needs --model-id")?;
    let api = args.api.load()?;
    let (profile, eos) = scheduler::model_profile(&args.snapshot, model.clone())?;
    let (queue, mut receive) = tokio::sync::mpsc::channel(cuteafd_core::concurrency::queue_depth(
        args.max_sequences as u64,
    ) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let worker_stats = stats.clone();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<(usize, usize, usize)>>();
    let worker_args = args.clone();
    let worker_eos = eos.clone();
    let worker = tokio::task::spawn_blocking(move || {
        let mut ready = Some(ready_tx);
        let result = (|| {
            cuteafd_bench::context::set_family("ergo");
            let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&view, cuteafd_loader_ergo::FAMILIES)?;
            start(
                &worker_args,
                &input,
                worker_eos,
                &mut receive,
                &worker_stats,
                |context| {
                    let _ = ready
                        .take()
                        .context("Ergo duplicate readiness")?
                        .send(Ok(context));
                    Ok(())
                },
            )
        })();
        crate::shared::serve::forward_initialization(
            result,
            ready.is_some(),
            "Ergo initialization failed",
            |error| {
                ready
                    .take()
                    .expect("pending readiness")
                    .send(Err(error))
                    .map_err(|result| match result {
                        Err(error) => error,
                        Ok(_) => unreachable!("sent error"),
                    })
            },
        )
    });
    let (context, onboarded, active_sparks) = ready_rx
        .await
        .context("Ergo worker exited before readiness")??;
    let limits = args.prefix.reserve.limits(context)?;
    let hub = crate::shared::console::hub(args.console.console_text, || {
        super::ready::console_layout(
            model,
            args.snapshot.clone(),
            eos,
            args.devices().len(),
            active_sparks,
            args.max_sequences,
            onboarded,
        )
    });
    let router = cuteafd_api::openai::router_for_model(
        queue,
        limits,
        stats,
        std::time::Duration::from_secs(25),
        hub.clone(),
        api.serve(profile, &args.snapshot)?,
    );
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    crate::shared::memory_report::log("ready");
    let mut worker = Some(worker);
    tokio::select! {
        served=crate::shared::api::serve_http(listener,api.app(router,hub),"ergo")=>served?,
        _=crate::shared::api::watch_scheduler(&mut worker)=>unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "ergo").await
}

#[cfg(test)]
mod tests {
    use super::*;
    /// #812: runs with i8 prefill replies logged prefill=bf16.
    #[test]
    fn startup_log_names_the_served_reply_formats() {
        use cuteafd_core::{spark_reply::SparkReplyFormats, SparkReplyFormat::Bf16};
        use cuteafd_loader_ergo::families::ergo::{replies::SidecarState::{Absent, Ready, Unusable}, NativeSparkFormat::{Exl3, Mxfp4}};
        #[derive(Clone, Default)]
        struct Log(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Log {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let explicit = SparkReplyFormats { prefill: Some(Bf16), decode: None };
        for (formats, experts, sidecar, prefill, transform, defaults) in [
            (SparkReplyFormats::default(), Exl3, Ready, "i6", "mean", ["i6", "mean"]),
            (SparkReplyFormats::default(), Exl3, Absent, "i8", "off", ["i8", "off"]),
            (SparkReplyFormats::default(), Exl3, Unusable, "i8", "off", ["i8", "off"]),
            (SparkReplyFormats::default(), Mxfp4, Absent, "i8", "off", ["i8", "off"]),
            (explicit, Exl3, Ready, "bf16", "off", ["i6", "mean"]),
        ] {
            let inputs = ReplyInputs { formats, experts, transform: None, sidecar,
                spark_exl3: cuteafd_core::ErgoSparkExl3Mode::Rank };
            let phases = ErgoPartialPolicy::resolve(inputs).unwrap();
            let omitted = ErgoPartialPolicy::resolve(inputs.omitted()).unwrap();
            // The card marks a value that differs from what this package serves by default.
            assert_eq!(reply_records(phases, omitted).map(|[_, value, default]| [value, default]),
                [[prefill, defaults[0]], [transform, defaults[1]]]);
            let log = Log::default();
            let writer = log.clone();
            let subscriber = tracing_subscriber::fmt().with_ansi(false).with_writer(move || writer.clone()).finish();
            let (_, published) = cuteafd_core::test_tracing::with_default(subscriber, || {
                cuteafd_bench::context::capture_resolved(|| publish_replies(phases, omitted, formats))
            });
            assert_eq!(published.0, [("spark-prefill-reply-format".to_owned(), prefill.to_owned()),
                ("spark-reply-transform".to_owned(), transform.to_owned())]);
            let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
            let line = format!("resolved Spark reply phase formats prefill={prefill} decode=bf16 prefill_explicit={}",
                formats.prefill.is_some());
            assert!(text.contains(&line), "{text}");
        }
    }

    #[derive(clap::Parser)]
    struct Cmd {
        #[command(flatten)]
        args: ServeArgs,
    }

    /// Review #1482 I3: the drafter's projections resolve against the inventory before
    /// the sample, and link on the head rank inside the PreWeight sample, before
    /// admission and before any target, expert, Spark or drafter mount.
    #[test]
    fn drafter_projections_link_in_the_preweight_sample_before_any_mount() {
        let source = include_str!("serve.rs");
        let body = source.split("pub(super) fn with_runtime<T>(").nth(1).unwrap()
            .split("\nfn refuse_target_head").next().unwrap();
        let at = |needle: &str| body.find(needle).unwrap_or_else(|| panic!("with_runtime lacks {needle}"));
        let sample = &body[at("InventoryPhase::PreWeight")..at("let mem = ")];
        assert!(sample.contains("block_dspark::preload_projections("), "preload sits inside the sample");
        assert!(sample.contains("req.draft.filter(|_| rank + 1 == gpus)"), "only the head rank links, only with a drafter");
        assert!(at("DraftPrograms::resolve(") < at("InventoryPhase::PreWeight"));
        let preload = at("block_dspark::preload_projections(");
        for later in ["DraftOwners::from_snapshot(", ".prepare()?", "prepared.admit(", "RankCache::allocate(",
            "DeviceWeightArena::new(", "RankWeights::load(", "LocalRank::mount", "open_spark(", "super::draft::load("] {
            assert!(preload < at(later), "the drafter links before {later}");
        }
    }
    /// Review #1489 (1): `ergo.draft.load.upload` is charged in DraftLoad only, so the
    /// shared synchronous upload window the drafter grows is freed right after the
    /// drafter loads, before any later owner or the target mount, and not held to Ready.
    /// The loader pins the charge (`draft_upload_window_is_charged_in_draft_load_only`).
    #[test]
    fn drafter_upload_window_is_freed_when_its_draft_load_charge_ends() {
        let source = include_str!("serve.rs");
        let body = source.split("pub(super) fn with_runtime<T>(").nth(1).unwrap()
            .split("\nfn refuse_target_head").next().unwrap();
        let at = |needle: &str| body.find(needle).unwrap_or_else(|| panic!("with_runtime lacks {needle}"));
        let release = at("memory_report::release_load_staging(&library)?;");
        assert!(at("super::draft::load(") < release);
        for later in ["TapOwners::allocate(", "InputOwners::allocate(", "Mounted::mount(", "seal_sync_h2d_staging()"] {
            assert!(release < at(later), "the window is freed before {later}");
        }
    }
    #[test]
    fn target_head_matches_the_native_runtime_head_and_refuses_exact() {
        use crate::shared::target_head::TargetHead;
        refuse_target_head(TargetHead::Tensor).unwrap();
        let refused = refuse_target_head(TargetHead::Exact).unwrap_err().to_string();
        assert!(refused.contains("TARGET_HEAD=exact"), "{refused}");
        // The runtime head is the native projection (`core.rs` -> CoreOps::logits);
        // the planner input therefore carries no BLAS head choice at all.
        let source = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        assert!(!source.contains("BlasHead"));
        assert!(include_str!("core.rs").contains("self.math.logits_live(x, w.buffer, out, rows, live, stream)"));
    }
    #[test]
    fn private_cli_uses_allocating_auto_embedding_onboard_and_decode_graphs_default() -> Result<()> {
        use clap::Parser;
        let base = [
            "ergo",
            "--snapshot",
            "fixture",
            "--native-lib",
            "fixture.so",
        ];
        let automatic = Cmd::try_parse_from(base)?.args;
        assert!(automatic.embed_placement.is_none());
        assert_eq!(automatic.rtx_expert_layers, OnboardSetting::Auto);
        assert!(automatic.decode_graphs.is_none());
        assert!(automatic.decode_graphs());
        assert!(!automatic.graph_reserve_census);
        automatic.validate()?;

        let mut graphs_off = base.to_vec();
        graphs_off.extend(["--decode-graphs", "false"]);
        let disabled = Cmd::try_parse_from(graphs_off)?.args;
        assert_eq!(disabled.decode_graphs, Some(false));
        assert!(!disabled.decode_graphs());
        disabled.validate()?;
        let mut census_off = base.to_vec();
        census_off.extend(["--decode-graphs", "false", "--graph-reserve-census"]);
        let invalid = Cmd::try_parse_from(census_off)?.args;
        assert!(invalid.graph_reserve_census);
        assert!(invalid.validate().unwrap_err().to_string().contains("requires decode graphs"));

        let mut no_text = base.to_vec();
        no_text.extend(["--console-text", "false"]);
        assert!(!Cmd::try_parse_from(no_text)?.args.console.console_text);
        let mut with_host = base.to_vec();
        with_host.extend([
            "--embedding-placement",
            "host",
            "--peers",
            "127.0.0.1:10000,127.0.0.1:10001",
        ]);
        let host = Cmd::try_parse_from(with_host)?.args;
        assert_eq!(host.embed_placement, Some(EmbedPlacement::Host));
        host.validate()?;
        let mut invalid = base.to_vec();
        invalid.extend(["--peers", "127.0.0.1:10000,127.0.0.1:10000"]);
        assert!(Cmd::try_parse_from(invalid)?.args.validate().is_err());

        use crate::shared::prefill_packing::PackingMode;
        assert_eq!(automatic.prefill_packing, PackingMode::Unrestricted);
        let mut exact_packing = base.to_vec();
        exact_packing.extend(["--prefill-packing", "exact"]);
        let exact = Cmd::try_parse_from(exact_packing)?.args;
        assert_eq!(exact.prefill_packing, PackingMode::Exact);
        exact.validate()?;
        // Exact packing keeps the default multi-wave prefill units.
        assert_eq!(exact.prefill()?, automatic.prefill()?);
        Ok(())
    }

    #[test]
    fn private_reserve_census_preflight_rejects_invalid_config_without_creating_files() -> Result<()> {
        // Explicit configuration values keep this CPU test independent of
        // the process-global graph policy and cached census environment.
        let dir = tempfile::tempdir()?;
        let trace = dir.path().join("census.jsonl");
        let validate = |prewarm, census, path, control_set, ranks| {
            validate_reserve_census_config(prewarm, census, path, control_set, ranks)
        };
        assert!(validate(true, true, Some(&trace), false, 1)
            .unwrap_err().to_string().contains("GRAPH_PREWARM=off"));
        for (census, path, control) in [
            (false, Some(trace.as_path()), false),
            (true, None, false),
            (true, Some(trace.as_path()), true),
        ] {
            assert!(validate(false, census, path, control, 1)
                .unwrap_err().to_string().contains("PROFILE=census + GRAPH_TRACE"));
        }
        for path in [Path::new("relative.jsonl"), Path::new("/")] {
            assert!(validate(false, true, Some(path), false, 1)
                .unwrap_err().to_string().contains("absolute file path"));
        }
        let missing = dir.path().join("missing/census.jsonl");
        assert!(validate(false, true, Some(&missing), false, 1)
            .unwrap_err().to_string().contains("parent directory missing"));

        validate(false, true, Some(&trace), false, 2)?;
        assert_eq!(std::fs::read_dir(dir.path())?.count(), 0);
        let rank0 = super::super::graphs::reserve_census_path(&trace, 0);
        let rank1 = super::super::graphs::reserve_census_path(&trace, 1);
        assert_eq!(rank0, dir.path().join("census.ergo-reserve-rank-0.jsonl"));
        assert_eq!(rank1, dir.path().join("census.ergo-reserve-rank-1.jsonl"));
        std::fs::write(&rank1, "prior evidence")?;
        validate(false, true, Some(&trace), false, 1)?;
        assert!(validate(false, true, Some(&trace), false, 2)
            .unwrap_err().to_string().contains("already exists"));
        assert_eq!(std::fs::read_to_string(&rank1)?, "prior evidence");
        std::fs::create_dir(&rank0)?;
        assert!(validate(false, true, Some(&trace), false, 1)
            .unwrap_err().to_string().contains("already exists"));
        assert!(rank0.is_dir());

        // `exists()` would miss a dangling symlink, but create_new refuses it.
        #[cfg(unix)]
        {
            std::fs::remove_dir(&rank0)?;
            std::os::unix::fs::symlink(dir.path().join("missing"), &rank0)?;
            assert!(validate(false, true, Some(&trace), false, 1)
                .unwrap_err().to_string().contains("already exists"));
            assert!(std::fs::symlink_metadata(&rank0)?.file_type().is_symlink());
        }
        Ok(())
    }

    #[test]
    fn run_family_launcher_argv_parses_cleanly() -> Result<()> {
        use clap::Parser;
        let cli = crate::cli::Cli::try_parse_from([
            "cuteafd",
            "--graph-no-prewarm",
            "--coordinator-weight-budget-gib",
            "80",
            "serve-ergo",
            "--snapshot",
            "/fixture",
            "--native-lib",
            "/opt/cuteafd/lib/libcuteafd_native.so",
            "--peers",
            "192.0.2.1:19441,192.0.2.2:19441,192.0.2.3:19441,192.0.2.4:19441,192.0.2.5:19441,192.0.2.6:19441",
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
            "--core-view",
            "k8-compact",
            "--vision",
            "off",
            "--audio",
            "off",
            "--prefix-cache-entries",
            "20",
            "--host-cache-bytes",
            "auto",
            "--prefix-cache-mark-mib",
            "2048",
            "--decode-graphs",
            "true",
            "--prefill-packing",
            "unrestricted",
            "--gqa-kv-cache",
            "i8",
            "--swa-kv-cache",
            "bf16",
            "--rtx-expert-layers",
            "auto",
            "--prefix-partial",
            "off",
            "--device",
            "0",
            "--split-device",
            "1",
            "--decode-rows",
            "32",
            "--prefill-rows",
            "2752",
            "--prefill-waves",
            "3",
            "--prefill-span-rows",
            "8256",
            "--draft-policy",
            "history",
            "--model-id",
            "Amazon-FMR/Ergo",
        ])?;
        assert!(cli.graph_no_prewarm);
        let crate::cli::Commands::ServeErgo(args) = cli.command else {
            anyhow::bail!("expected ServeErgo command");
        };
        let kv = args.validate()?;
        assert_eq!(kv.full, cuteafd_core::GqaRowServingLayout::I8);
        assert_eq!(kv.sliding, cuteafd_core::GqaRowServingLayout::Bf16);
        assert_eq!(args.embed_placement, None);
        assert_eq!(args.prefill_rows, Some(2752));
        assert_eq!(args.prefill_waves, Some(3));
        assert_eq!(args.prefill_span_rows, Some(8256));
        // The launcher's `auto` context serves the checkpoint's position limit.
        assert_eq!(args.max_context, Some(0));
        assert_eq!(fit::requested_context(1 << 20, args.max_context.map(|n| n as u64)), Ok(1 << 20));
        Ok(())
    }

    /// The launcher's dSpark flags (SPECULATOR=dspark, DRAFT_KV_CACHE, SPECULATOR_FP8)
    /// parse and validate; drafter options without a drafter refuse.
    #[test]
    fn drafter_flags_parse_and_refuse_without_a_drafter() -> Result<()> {
        use clap::Parser;
        let base = ["serve-ergo", "--snapshot", "/fixture", "--native-lib", "/native"];
        let parse = |extra: &[&str]| Cmd::try_parse_from(base.iter().chain(extra).copied()).map(|cmd| cmd.args);
        let off = parse(&[])?;
        assert_eq!((off.draft.as_deref(), off.draft_kv_cache, off.draft_fp8),
            (None, cuteafd_core::GqaPlaneKvLayout::Fp8, false));
        off.validate()?;
        for kv in ["fp8", "bf16", "i8"] {
            let on = parse(&["--draft", "/draft", "--draft-kv-cache", kv, "--draft-fp8", "true",
                "--draft-policy", "history"])?;
            assert_eq!(on.draft.as_deref(), Some(Path::new("/draft")));
            assert!(on.draft_fp8);
            on.validate()?;
        }
        assert!(parse(&["--draft-kv-cache", "bf16"])?.validate().is_err());
        assert!(parse(&["--draft-fp8", "true"])?.validate().is_err());
        assert!(parse(&["--draft", "/draft", "--draft-kv-cache", "i4"]).is_err());
        Ok(())
    }

    #[test]
    fn startup_seam_publishes_all_resolved_settings() -> Result<()> {
        use clap::Parser;
        crate::commands::bench::assert_resolved_family_seam("ergo", &[], || {
            let mut args = Cmd::try_parse_from([
                "serve-ergo",
                "--snapshot",
                "/fixture",
                "--native-lib",
                "/native",
            ])?
            .args;
            let kv = args.validate()?;
            args.prefix.resolve_entries(args.max_sequences);
            let prefill = args.prefill()?;
            let policies = vec![fit::graph_policy(1, 0, args.decode_graphs())?];
            let shape = Shape {
                unit_rows: prefill.unit_rows as usize,
                waves: prefill.waves as usize,
                context: 262_144,
                slots: args.max_sequences,
                decode_rows: 64,
                host_prefix_bytes: 0,
            };
            let placement = placement::Placement {
                pool_tokens: 2_097_152,
                pool_limits: placement::PoolLimits(Vec::new()),
                attention_placement: placement::AttentionPlacement::Heads,
                attention_by_kind: Vec::new(),
                peer_row_bytes: 0,
                onboard_layers: 0,
                max_pool_tokens_no_onboard: None,
                layers: Vec::new(),
                movables: Vec::new(),
                expert_ranges: Vec::new(),
                residual: Vec::new(),
                hops: Vec::new(),
                tp2: None,
                draft_experts: None,
                items: Vec::new(),
            };
            cuteafd_bench::context::ResolvedSettings::placement(&placement).publish();
            publish_resolved_settings(
                prefill,
                64,
                shape,
                placement.pool_tokens,
                placement.onboard_layers,
                &args.prefix,
                &policies,
                args.decode_graphs(),
                kv,
                None,
            );
            Ok(())
        })?;
        Ok(())
    }

    /// Device and pinned owner bytes per Spark of grouped TP6 at 3 x 2752 prefill
    /// units and 64 decode rows, from the committed SM121 package census.
    const ERGO_GROUPED_TP6_CENSUS_BYTES: (u64, u64) = (542_924_592, 632_336);

    #[test]
    fn grouped_exl3_admission_uses_the_tp6_census_and_fails_closed_without_one() -> Result<()> {
        use cuteafd_core::ErgoSparkExl3Mode;
        let executions = fit::spark_executions_for_rows(true, 3, 2752, 64)?;
        let make_manifest = |cap: u32| {
            let rot = u64::from(cap) * 8 * 8192 * 2;
            serde_json::json!({
                "schema": "cuteafd.v41-exl3-aot.v1",
                "output_dtype": "bf16",
                "sparkinfer_revision": "test",
                "hidden": 8192,
                "intermediate": 768,
                "experts": 256,
                "capacity": cap,
                "top_k": 8,
                "bits": [4, 5],
                "codebook": "mul1",
                "activation": "relu2",
                "fc2_dtype": "bf16",
                "direct": false,
                "sms": 48,
                "blocks_per_sm": 2,
                "descriptor_rows": 7,
                "native_info_version": 3,
                "trellis_lut": {"bytes": 16},
                "buffers": {
                    "rotation_gate": {"bytes": rot, "allocation": "rotation_gate", "dtype": "torch.float16", "zero_on_create": false},
                    "fc2": {"bytes": rot, "allocation": "rotation_gate", "dtype": "torch.bfloat16", "zero_on_create": false},
                    "output": {"bytes": u64::from(cap) * 8192 * 2, "allocation": "output", "dtype": "torch.bfloat16", "zero_on_create": false},
                },
            })
        };

        // 1. Absent census fails closed with typed MissingCensus (never drops execution owners).
        let absent_err = resolve_spark_execution_owners_with(
            true,
            ErgoSparkExl3Mode::Grouped,
            6,
            &executions,
            |world, extent| fit::grouped_exl3_census_owner_bytes_from(&[], world, extent),
        )
        .unwrap_err();
        assert_eq!(
            absent_err.downcast_ref::<ErgoGroupedAdmissionError>(),
            Some(&ErgoGroupedAdmissionError::MissingCensus {
                world: 6,
                capacity: 64,
                compiled: 80,
            })
        );

        // The bundled census records the SM121 TP6 compact package (#597): the default
        // resolver admits grouped TP6 with the exact owner bytes of those manifests,
        // and still fails closed for worlds it does not record.
        let live = resolve_spark_execution_owners(true, ErgoSparkExl3Mode::Grouped, 6, &executions)?;
        assert_eq!(live.len(), 6);
        assert!(live.iter().all(|w| *w == live[0]));
        assert_eq!((live[0].device_bytes, live[0].pinned_bytes), ERGO_GROUPED_TP6_CENSUS_BYTES);
        let decode = cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Decode(0), capacity: 64,
            compiled: 80, staging_rows: 64, buffered_units: 1 };
        assert!(fit::grouped_exl3_census_owner_bytes(6, decode)?.is_some());
        let live_tp4 = fit::grouped_exl3_census_owner_bytes(4, decode)?;
        assert!(live_tp4.is_none(), "only TP6 is recorded");

        // 2. Incomplete census (present for decode capacities m1/m16/m80, missing prefill m2752)
        // fails closed instead of silently skipping owner reconciliation.
        let incomplete_manifests = [1u32, 16, 80].map(make_manifest);
        let incomplete_census = vec![serde_json::json!({
            "family": "ergo",
            "world": 6,
            "manifests": incomplete_manifests,
        })];
        let incomplete_err = resolve_spark_execution_owners_with(
            true,
            ErgoSparkExl3Mode::Grouped,
            6,
            &executions,
            |world, extent| fit::grouped_exl3_census_owner_bytes_from(&incomplete_census, world, extent),
        )
        .unwrap_err();
        assert!(
            format!("{incomplete_err:#}").contains("lacks capacity m2752")
                || format!("{incomplete_err:#}").contains("lacks capacity m128"),
            "{incomplete_err:#}"
        );

        // Census row lacking manifests array also fails closed.
        let malformed_census = vec![serde_json::json!({ "family": "ergo", "world": 6 })];
        assert!(resolve_spark_execution_owners_with(
            true,
            ErgoSparkExl3Mode::Grouped,
            6,
            &executions,
            |world, extent| fit::grouped_exl3_census_owner_bytes_from(&malformed_census, world, extent),
        )
        .is_err());

        // 3. Complete TP6 census succeeds and returns exact verified owner workspace bytes per rank.
        let complete_manifests = [1u32, 16, 80, 128, 256, 1024, 2048, 2752].map(make_manifest);
        let complete_census = vec![serde_json::json!({
            "family": "ergo",
            "world": 6,
            "manifests": complete_manifests,
        })];
        let grouped_owners = resolve_spark_execution_owners_with(
            true,
            ErgoSparkExl3Mode::Grouped,
            6,
            &executions,
            |world, extent| fit::grouped_exl3_census_owner_bytes_from(&complete_census, world, extent),
        )?;
        assert_eq!(grouped_owners.len(), 6);
        assert!(grouped_owners.iter().all(|w| *w == grouped_owners[0]));
        assert!(grouped_owners[0].device_bytes > 0 && grouped_owners[0].pinned_bytes > 0);
        let expected_grouped = executions
            .workspace_bytes(|extent| {
                fit::grouped_exl3_census_owner_bytes_from(&complete_census, 6, extent)?
                    .context("complete census")
            })?
            .context("grouped overflow")?;
        assert_eq!(grouped_owners[0], expected_grouped);

        // 4. Legacy Rank mode (EXL3 TP6 and TP4) and MXFP4 TP4 remain completely unaffected
        // even when no grouped census exists.
        let rank_tp6 = resolve_spark_execution_owners_with(
            true,
            ErgoSparkExl3Mode::Rank,
            6,
            &executions,
            |_, _| Ok(None),
        )?;
        assert_eq!(rank_tp6.len(), 6);
        assert_eq!(
            rank_tp6[0],
            executions
                .workspace_bytes(|extent| fit::owner_bytes(true, 6, extent))?
                .unwrap()
        );
        let rank_tp4 = resolve_spark_execution_owners_with(
            true,
            ErgoSparkExl3Mode::Rank,
            4,
            &executions,
            |_, _| Ok(None),
        )?;
        assert_eq!(rank_tp4.len(), 4);
        let mxfp4_execs = fit::spark_executions_for_rows(false, 3, 2752, 64)?;
        let mxfp4_tp4 = resolve_spark_execution_owners_with(
            false,
            ErgoSparkExl3Mode::Rank,
            4,
            &mxfp4_execs,
            |_, _| Ok(None),
        )?;
        assert_eq!(mxfp4_tp4.len(), 4);
        Ok(())
    }

    #[test]
    fn ergo_dspark_report_includes_draft_kv_on_the_head_rank_and_serves_after_ready() -> Result<()> {
        use crate::shared::draft::report::{Kind, Placement, Rank, tests::{owner, plan}};
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_placement::{placement::planner as p, placement::planner::Allocation, placement::planner::Lifetime, placement::planner::Location, placement::planner::Phase};
        let draft_kv = |id: &str, rank: u8, bytes: u64| {
            Allocation::buffer(
                id,
                Location::coordinator(rank),
                bytes,
                Lifetime::TARGET,
                Category::Kv,
                "Ergo dSpark paged draft K/V plane (per 64-row target page)",
            )
        };
        let target_kv = |id: &str, rank: u8, bytes: u64| {
            Allocation::buffer(
                id,
                Location::coordinator(rank),
                bytes,
                Lifetime::TARGET,
                Category::Kv,
                "Ergo target K/V",
            )
        };
        let mut load_scratch = owner(0, 64 << 20);
        load_scratch.id = "ergo.draft.load.push.scratch".into();
        load_scratch.lifetime = Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad };

        // 1 RTX: whole on logical rank 0 (physical GPU 5), counting weights + draft KV + exclusive tail.
        let mut weights = owner(0, (2 << 20) + 1);
        weights.id = "ergo.draft.weights".into();
        let mut tp1 = plan(vec![
            weights.clone(),
            draft_kv("ergo.draft.kv.0.k", 0, 128 << 20),
            draft_kv("ergo.draft.kv.0.v", 0, 128 << 20),
            target_kv("ergo.kv.0.k", 0, 512 << 20),
            load_scratch,
        ]);
        tp1.facts.allocation_granularity.push(p::AllocationGranularity {
            id: "ergo.draft.weights.tail".into(),
            location: weights.location,
            lifetime: weights.lifetime,
            evidence: p::GranularityEvidence::Forecast,
            backings: vec![p::GranularityBacking { backing: weights.id, requests: vec![weights.bytes] }],
        });
        let layout = drafter_report(&[5], &tp1)?;
        assert_eq!(layout.kind, Kind::Dspark);
        assert_eq!(layout.placement, Some(Placement::Whole));
        assert_eq!(layout.ranks, [Rank::CudaRank(5)]);
        assert_eq!(layout.lead, Some(Rank::CudaRank(5)));
        assert_eq!(layout.arena_bytes, [(4 << 20) + (256 << 20)]);

        // 2 RTX: whole on the head rank (logical rank 1 -> physical GPU 2), ignoring rank 0 gather/target KV.
        let mut rank0_input = owner(0, 4 << 20);
        rank0_input.id = "ergo.draft.input.f32".into();
        let mut rank1_weights = owner(1, 512 << 20);
        rank1_weights.id = "ergo.draft.weights".into();
        let tp2 = plan(vec![
            rank0_input,
            target_kv("ergo.kv.0.k", 1, 512 << 20),
            rank1_weights,
            draft_kv("ergo.draft.kv.0.k", 1, 64 << 20),
            draft_kv("ergo.draft.kv.0.v", 1, 64 << 20),
        ]);
        let layout = drafter_report(&[5, 2], &tp2)?;
        assert_eq!(layout.kind, Kind::Dspark);
        assert_eq!(layout.placement, Some(Placement::Whole));
        assert_eq!(layout.ranks, [Rank::CudaRank(2)]);
        assert_eq!(layout.lead, Some(Rank::CudaRank(2)));
        assert_eq!(layout.arena_bytes, [(512 + 128) << 20]);

        // api.serve must run after ready_rx.await (and never inside model_profile before startup),
        // so the published layout is visible at readiness.
        let source = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        let run_fn = source.split("pub async fn run(").nth(1).unwrap();
        let compact: String = run_fn.chars().filter(|c| !c.is_whitespace()).collect();
        let ready_await = compact.find("ready_rx.await").expect("run awaits ready_rx");
        let serve = compact.find("api.serve(").expect("run calls api.serve");
        assert!(ready_await < serve, "Ergo must call api.serve after ready_rx.await");
        let scheduler_src = include_str!("scheduler.rs").split("\n#[cfg(test)]").next().unwrap();
        assert!(
            !scheduler_src.contains(".serve("),
            "Ergo model_profile must not call api.serve before startup"
        );
        assert!(source.contains("crate::shared::draft::report::publish(drafter_report("));
        Ok(())
    }
}

#[cfg(test)]
#[path = "dry_run_tests.rs"]
mod dry_run_tests;

#[cfg(test)]
#[path = "dry_run_dev_tests.rs"]
mod dry_run_dev_tests;

/// Uploads the host-built F32 RoPE planes (`cuteafd_loader_ergo::families::ergo::rope`)
/// as the rank's resident cos and sin owners, admitted as `ergo.rope.{gpu}`.
fn upload_rope<'a>(device: Device<'a>, cos: &[u8], sin: &[u8]) -> Result<Table<'a>> {
    let _scope = cuteafd_ffi::memory_ledger::scope("rotary_tables");
    let table = Table {
        cos: Allocation::new(device, cos.len(), Tag::weights("ergo/rotary"))?,
        sin: Allocation::new(device, sin.len(), Tag::weights("ergo/rotary"))?,
    };
    device.run(|| {
        device.library.copy_h2d(table.cos.buffer, cos)?;
        device.library.copy_h2d(table.sin.buffer, sin)
    })?;
    Ok(table)
}
