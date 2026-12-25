//! Ling-3.2-flash serve startup: one measured admission, then the owners it charged.
//!
//! Supports 1 or 2 RTX coordinator GPUs (TP1 whole or TP2 KDA head-split +
//! alternating whole MLA layers), automatic or explicit RTX expert onboarding
//! (FP8 and EXL3 K4 MUL1, TP1 whole and TP2 halves), native NextN MTP on 1 RTX,
//! and 1–8 Spark ranks (plus zero-Spark routing for tiny/synthetic fixtures; full
//! K4/FP8 checkpoints exceed 2×96 GB and require Sparks) hosting EXL3 K4 (BF16
//! ingress, m80 decode / m2752 prefill) or official FP8 (FP8-K32 wire ingress, m64)
//! class banks. [`check`] refuses
//! unsupported layouts by name before the native library loads; [`serve`] then
//! runs the shared order: measure the coordinator GPUs with their programs
//! loaded, solve placement, admit the Sparks, mount target and onboarded expert
//! weights, state and pages, open the exchange and hand the execution to the
//! shared scheduler.
use super::{
    execution::{LingExecution, Mount},
    experts::{RoutedExperts, RtxExperts, SparkExperts, WireQuantizer, SPARK_FP8_ROWS, SPARK_ROWS},
    mtp::MtpPages,
    options::Resolved,
    programs, scheduler, serve::ServeArgs, state::{PageLayout, StateLayout}, weights::RankWeights,
};
use crate::shared::{
    experts::{
        ling_banks::LingBankStore,
        rtx::{
            ling_exl3::{LingExl3, LingExl3Code},
            ling_whole::{LingWhole, LingWholeCode},
            RtxExpertLayer,
        },
    },
    inventory::{InventoryPhase, RuntimeInventory},
    launch_grid::Fp8QuantizeGrid,
    memory::device::{Device, Stream},
    placement::{load_while_admitting, spark_rings, SparkAdmission},
    prefix::{budget::HostBudget, PrefixArgs, Reader},
    spark_intake::SparkLink,
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_core::{memory_policy::MemoryPolicy, prefix::{mark_slots_with_host, HostCacheGeometry}, spark_reply,
    ExpertGeometry, SparkEndpoint, SparkIngress};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_ling3::{
    families::ling3::{
        cache,
        routed::{LingRoutedFormat, LingRoutedRole},
        workspace, Ling3Config,
    },
    placement::families::ling3 as recipe,
    plan::{experts::ling::{ling_bank_recipe, ling_nextn_banks, ling_rank_banks_meta, LingHome, LingRoutedCatalog}, families::ling3 as plan},
};
use cuteafd_loader_placement::{placement, placement::graph_reserve, placement::planner as p, placement::OnboardSetting, placement::SparkWorkingSet, OfficialV41Catalog};
use cuteafd_loader_plan::plan::PlanInput;
use cuteafd_transport::{expert::{SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
    worker_selection::ModelAdmission, ExpertV2Dtype, SparkSessionShape, TcpTransportConfig};
use std::{collections::BTreeSet, rc::Rc, sync::{Arc, Mutex}};

/// The first and only placement version of a launch: Ling never moves an expert while serving.
const PLACEMENT_VERSION: u64 = 1;

/// Detect the Ling routed-expert format from the checkpoint catalog.
pub(super) fn routed_format(catalog: &OfficialV41Catalog) -> Option<LingRoutedFormat> {
    LingRoutedCatalog::from_catalog(catalog).map(LingRoutedCatalog::format)
}

/// Wire ingress and fixed class-bank decode row ceiling for Spark-hosted routed layers.
fn spark_format_contract(format: LingRoutedFormat) -> (SparkIngress, ExpertV2Dtype, usize) {
    let (dtype, rows) = match format {
        LingRoutedFormat::Exl3K45Mul1 => (ExpertV2Dtype::Bf16, SPARK_ROWS),
        LingRoutedFormat::Fp8 => (ExpertV2Dtype::Fp8E4m3Ue8m0K32, SPARK_FP8_ROWS),
    };
    (format.spark_ingress(), dtype, rows)
}

/// A layout whose owners are not bound yet, refused before any device use.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum LayoutError {
    #[error("Ling serves on one or two RTX coordinator GPUs")]
    SplitDevice,
    #[error("Ling without Spark --peers requires onboarding all routed layers onto RTX (--rtx-expert-layers auto or all)")]
    NoSparks,
    #[error("--peers names one Spark endpoint twice")]
    RepeatedPeer,
    #[error("Ling routed experts require an EXL3 K4 MUL1 or official FP8 Ling-3.2-flash checkpoint")]
    Experts,
    #[error("Ling Spark class banks run at most {max} rows: --decode-rows {requested} is refused with Spark experts")]
    DecodeRows { requested: usize, max: usize },
    #[error("Ling Spark class banks reply BF16 sums only: compressed Spark reply formats are refused")]
    Replies,
}

/// Everything about the launch the layout check reads; pure.
#[derive(Clone, Copy)]
pub(super) struct Layout<'a> {
    pub peers: &'a [std::net::SocketAddr],
    pub onboard: OnboardSetting,
    pub routed_layers: usize,
    pub format: Option<LingRoutedFormat>,
    pub replies: spark_reply::SparkReplyFormats,
}

/// Refuse every layout [`serve`] does not build.
pub(super) fn check(resolved: &Resolved, layout: &Layout<'_>) -> Result<(), LayoutError> {
    if !matches!(resolved.ranks(), 1 | 2) { return Err(LayoutError::SplitDevice); }
    let Some(format) = layout.format else { return Err(LayoutError::Experts); };
    if layout.peers.iter().collect::<BTreeSet<_>>().len() != layout.peers.len() { return Err(LayoutError::RepeatedPeer); }
    if layout.peers.is_empty() {
        if matches!(layout.onboard, OnboardSetting::Layers(n) if n < layout.routed_layers) {
            return Err(LayoutError::NoSparks);
        }
        return Ok(());
    }
    let (_, _, max) = spark_format_contract(format);
    if resolved.decode_rows > max { return Err(LayoutError::DecodeRows { requested: resolved.decode_rows, max }); }
    if layout.replies.can_compress() { return Err(LayoutError::Replies); }
    Ok(())
}

/// The retained-prefix owners a launch asks the placement for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefixOwners {
    /// Device-resident KDA marks.
    marks: u64,
    /// Host-tier quota and chunk bytes.
    host: Option<(u64, u64)>,
}

impl PrefixOwners {
    fn resolve(cfg: &Ling3Config, resolved: &Resolved, prefix: &PrefixArgs, host_total: u64) -> Result<Self> {
        let ranks = resolved.ranks();
        let slots = resolved.concurrency as u64;
        let mark_bytes = cache::prefix_mark_bytes(cfg, ranks, resolved.kda_state, resolved.record)?;
        let rule = prefix.mark_rule(resolved.concurrency);
        let page_bytes = (0..ranks).map(|gpu| cache::MlaPages::new(cfg, gpu, ranks, resolved.record).page_bytes()).sum();
        let geometry = HostCacheGeometry { unit_rows: cache::PAGE_ROWS, page_bytes,
            mark_bytes, draft_bytes: 0,
            draft_page_bytes: if resolved.mtp > 0 { cache::mtp_page_bytes(cfg, resolved.record) } else { 0 } };
        let explicit = match prefix.host_cache_bytes { HostBudget::Auto => None, HostBudget::Bytes(bytes) => Some(bytes) };
        let host = if rule.entries == 0 || !rule.host { None } else {
            let chunk = geometry.chunk_bytes();
            let quota = geometry.resolve(explicit, resolved.context as u64, slots, host_total, chunk)
                .context("Ling host prefix quota")?;
            (quota > 0).then(|| (quota, chunk.min(quota)))
        };
        let marks = mark_slots_with_host(slots, rule.entries as u64, mark_bytes, rule.budget_bytes, host.is_some());
        Ok(Self { marks, host })
    }
}

/// Resolve the launch's onboarding pin for the shared placement solver.
fn onboard_pin(setting: OnboardSetting, routed_layers: usize) -> p::Pin<u64> {
    match setting {
        OnboardSetting::Auto => p::Pin::Auto,
        OnboardSetting::All => p::Pin::Exact(routed_layers as u64),
        OnboardSetting::Layers(count) => p::Pin::Exact(count as u64),
    }
}

/// Base placement request. Only startup_inventory may add the bundled still tower.
fn settings(
    args: &ServeArgs,
    cfg: &Ling3Config,
    resolved: &Resolved,
    prefix: PrefixOwners,
    format: LingRoutedFormat,
) -> recipe::Settings {
    let context = resolved.context as u64;
    let pinned = args.engine.max_context.is_some_and(|tokens| tokens > 0);
    let (spark_ingress, _, _) = spark_format_contract(format);
    recipe::Settings {
        target_head: crate::shared::target_head::TargetHead::configured().blas_head(true),
        device_sampling: args.token_select == crate::shared::token_io::SelectPlacement::Device,
        context: p::Context::resolve(context, pinned.then_some(context)),
        pool: args.pool_tokens, target: None, slots: resolved.concurrency as u64, marks: prefix.marks,
        decode_rows: resolved.decode_rows as u64,
        prefill_members: resolved.prefill_members,
        prefill: p::PrefillShape { rows: resolved.prefill.unit_rows, waves: resolved.prefill.waves },
        record: resolved.record, state: resolved.kda_state,
        onboard: onboard_pin(args.rtx_expert_layers, cfg.routed_layers().len()),
        mtp_depth: resolved.mtp, vision: false,
        graphs: resolved.decode_graphs, graph_buckets: resolved.buckets.into(),
        host_prefix: prefix.host, replies: spark_reply::requested(),
        spark_ingress,
        weight_limit: None, peer_diagnostics: cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
    }
}

/// Check the charged layouts against the scheduler before publishing launch inputs.
fn rank_layouts(cfg: &Ling3Config, shape: scheduler::Shape, settings: &recipe::Settings, ranks: usize, pages: usize)
    -> Result<Vec<(StateLayout, PageLayout)>> {
    ensure!(settings.mtp_depth == shape.mtp, "Ling planned NextN replay differs from launch");
    ensure!(settings.prefill.rows == shape.unit_rows as u64 && settings.prefill.waves == shape.waves as u64,
        "Ling planned prefill capacity differs from launch");
    (0..ranks).map(|rank| {
        let state = StateLayout::new(cfg, ranks, settings.state, usize::try_from(settings.slots)?,
            usize::try_from(settings.marks)?, usize::try_from(settings.decode_rows)?, settings.mtp_depth > 0)?;
        let cache = PageLayout::new(cfg, rank, ranks, settings.record, pages)?;
        shape.check_rank(&state, &cache)?;
        Ok((state, cache))
    }).collect()
}

/// The coordinator GPUs' measured budgets, one per Spark rank, then the host's.
fn budgets(gpus: &[cuteafd_core::RuntimeSample], sparks: &[u64], host: (u64, u64), headroom: u64) -> Vec<p::Budget> {
    let (total, available) = host;
    let mut budgets: Vec<p::Budget> = gpus.iter().enumerate().map(|(rank, gpu)| p::Budget {
        id: format!("rtx{rank}"),
        locations: vec![p::Location::coordinator(rank as u8)],
        physical_bytes: gpu.total_bytes,
        logical_bytes: MemoryPolicy::current().gpu_cap_bytes(gpu.total_bytes),
        headroom: placement::reserve::gpu("ling3"),
        baseline: p::Baseline::Sampled { free: gpu.free_bytes, phase: p::Phase::Load,
            source: "Ling pre-weight CUDA sample with its programs loaded".into() },
    }).collect();
    budgets.extend(sparks.iter().enumerate().map(|(rank, &bytes)| recipe::spark_budget(rank as u8, bytes)));
    budgets.push(p::Budget { id: "host".into(), locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: total, logical_bytes: total, headroom: placement::reserve::host(total, headroom),
        baseline: p::Baseline::Sampled { free: available, phase: p::Phase::Load,
            source: "host/cgroup MemAvailable".into() } });
    budgets
}

/// The wire and process geometry, required to be the checkpoint catalog's own.
fn geometry(cfg: &Ling3Config, catalog: &OfficialV41Catalog) -> Result<ExpertGeometry> {
    let geometry = recipe::geometry(cfg);
    let routed = catalog.routed_experts().geometry()?;
    ensure!(routed == geometry, "Ling expert catalog geometry {routed:?} differs from its config {geometry:?}");
    Ok(geometry)
}

/// The one placement solve of a launch, and the executable placement it resolved.
fn place(
    cfg: &Ling3Config,
    facts: &recipe::Inventory,
    settings: &recipe::Settings,
    budgets: Vec<p::Budget>,
) -> Result<(p::ResolvedPlan, placement::Placement, Vec<graph_reserve::Resolved>)> {
    ensure!(settings.vision == facts.vision.is_some(), "Ling vision inventory differs from launch");
    let refused = |refusal: p::Refusal| anyhow::anyhow!("Ling placement refused: {refusal}");
    let solved = recipe::solve(cfg, facts, settings, budgets).map_err(refused)?;
    let placed = recipe::execution(cfg, facts, settings, &solved).map_err(refused)?;
    let reserves = (0..facts.gpus).map(|rank| recipe::graph_policy(cfg, facts, settings, rank, placed.onboard_layers))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok((solved, placed, reserves))
}

/// What every Spark rank is asked to run and hold: class-bank endpoints for the non-onboarded suffix.
fn spark_request(
    geometry: cuteafd_core::ExpertGeometry,
    resolved: &Resolved,
    format: LingRoutedFormat,
    max_frame_bytes: usize,
) -> Result<ModelAdmission> {
    let (ingress, _, _) = spark_format_contract(format);
    let endpoint = SparkEndpoint { ring_depth: None, capacity: u32::try_from(resolved.prefill.unit_rows)?,
        ingress, partial_reply_bytes: None };
    let decode = u32::try_from(resolved.decode_rows)?;
    let executions = match format {
        LingRoutedFormat::Exl3K45Mul1 => plan::spark_executions(decode, resolved.prefill.unit_rows, resolved.prefill.waves)?,
        LingRoutedFormat::Fp8 => plan::spark_executions_fp8(decode, resolved.prefill.unit_rows, resolved.prefill.waves)?,
    };
    ModelAdmission::for_clients(geometry, endpoint, spark_rings(max_frame_bytes)?, 1, executions)
}

enum PreloadedRtxCode<'a> {
    Fp8(LingWholeCode<'a>),
    Exl3(LingExl3Code<'a>),
}

/// Which routed layers' RTX class-bank code modules must load inside `InventoryPhase::PreWeight`
/// so their CUDA module footprint is measured in the pre-weight sample. Returns empty whenever
/// placement is guaranteed to keep `onboard_layers == 0` (e.g. `RTX_EXPERT_LAYERS=0`, or `auto`
/// when the Spark ranks already hold every routed layer).
#[allow(clippy::too_many_arguments)]
fn preload_rtx_layers<'a>(
    onboard: OnboardSetting,
    routed: &'a [usize],
    cfg: &Ling3Config,
    facts: &recipe::Inventory,
    settings: &recipe::Settings,
    spark_bytes: &[u64],
    host: (u64, u64),
    headroom: u64,
) -> Result<&'a [usize]> {
    if spark_bytes.is_empty() {
        return Ok(routed);
    }
    match onboard {
        OnboardSetting::Layers(0) => Ok(&[]),
        OnboardSetting::Layers(n) => {
            ensure!(n <= routed.len(), "RTX_EXPERT_LAYERS={n} exceeds {} routed layers", routed.len());
            Ok(&routed[..n])
        }
        OnboardSetting::All => Ok(routed),
        OnboardSetting::Auto => {
            if recipe::sparks_fit_all_routed(cfg, facts, settings, spark_bytes, host, headroom) {
                Ok(&[])
            } else {
                Ok(routed)
            }
        }
    }
}

/// Emit structured `[UNQUALIFIED_WORK]` warnings for unmeasured #768 cells while leaving the
/// hardware-verified 1-RTX EXL3 K4 Spark-only path silent.
fn emit_unqualified_warnings(ranks: usize, sparks: usize, onboard_layers: usize, format: LingRoutedFormat) {
    let fmt = match format {
        LingRoutedFormat::Exl3K45Mul1 => "exl3-k4",
        LingRoutedFormat::Fp8 => "fp8",
    };
    if ranks > 1 {
        cuteafd_core::unqualified_work::warn_unqualified_work(
            "ling3_tp2",
            "ling3",
            &format!("{ranks}xRTX+{sparks}xSpark/{fmt}"),
            "Ling-3.2-flash 2x RTX TP2 coordinator path is not yet hardware-qualified (#768)",
        );
    }
    if onboard_layers > 0 {
        cuteafd_core::unqualified_work::warn_unqualified_work(
            "ling3_rtx_onboard",
            "ling3",
            &format!("{ranks}xRTX+{sparks}xSpark/onboard={onboard_layers}/{fmt}"),
            "Ling-3.2-flash RTX routed-expert onboarding is not yet hardware-qualified (#768)",
        );
    }
    if format == LingRoutedFormat::Fp8 {
        cuteafd_core::unqualified_work::warn_unqualified_work(
            "ling3_fp8",
            "ling3",
            &format!("{ranks}xRTX+{sparks}xSpark/fp8"),
            "Ling-3.2-flash official FP8 routed experts are not yet hardware-qualified (#768)",
        );
    }
}

/// Every program the launch may bind, the drafter's included.
fn program_names(resolved: &Resolved, cfg: &Ling3Config) -> Result<BTreeSet<String>> {
    let target = programs::programs(resolved, cfg)?;
    let nextn = (resolved.mtp > 0).then(|| programs::mtp_programs(cfg, resolved.decode_rows)).transpose()?;
    Ok(target.all().into_iter().chain(nextn.iter().flat_map(|nextn| nextn.all()))
        .map(|program| program.name().to_owned()).collect())
}

/// The checked checkpoint and launch settings shared by serving and golden runs.
pub(super) struct Request<'a> {
    pub args: &'a ServeArgs,
    pub input: &'a PlanInput,
    pub cfg: &'a Ling3Config,
    pub resolved: Resolved,
    pub prefix: PrefixArgs,
}

fn check_device(info: &cuteafd_ffi::CuteafdCudaDeviceInfo) -> Result<()> {
    ensure!(info.cuda_available != 0 && info.integrated == 0
        && (info.compute_capability_major, info.compute_capability_minor) == (12, 0),
        "Ling requires a discrete SM120 RTX on every coordinator rank");
    Ok(())
}

/// The mounted serving runtime, for the scheduler and the golden.
pub(super) struct Runtime<'r, 'a> {
    pub adapter: &'r scheduler::Adapter<'r, 'a, LingExecution<'a>>,
    /// Includes the context the placement served.
    pub resolved: &'r Resolved,
    pub prefix: &'r PrefixArgs,
    pub onboard_layers: usize,
    /// Run once the caller has allocated its selector and prefix owners.
    pub check_usage: &'r dyn Fn() -> Result<()>,
}

/// Mount one checked launch and keep every backing alive through the callback.
pub(super) fn with_runtime<T>(request: Request<'_>,
    prefetch: Option<&crate::shared::l2_prefetch::L2PrefetchArgs>,
    run: impl for<'r, 'a> FnOnce(Runtime<'r, 'a>) -> Result<T>) -> Result<T> {
    start(request, prefetch, Startup::Runtime(Box::new(run)))
}

/// For the private qualification test binary only. No remote admission, readiness or serving.
/// The coordinator native query cannot attest the Spark library or post-load usage.
pub struct StillQualification {
    pub plan: p::ResolvedPlan,
    pub location: p::Location,
    pub processor: super::media::StillProcessor,
    pub tower: crate::shared::vision::TowerSpec,
}

enum Startup<'s, T> {
    Runtime(Box<dyn for<'r, 'a> FnOnce(Runtime<'r, 'a>) -> Result<T> + 's>),
    Still { revision: &'s str, finish: fn(StillQualification) -> T },
}

/// For the private qualification test binary only. Run in isolation with the same
/// devices and peers as serve. Public serve and golden startup must stay text-only.
pub fn qualify_still(args: &ServeArgs, revision: &str) -> Result<StillQualification> {
    let input = PlanInput::open_with_families(&args.snapshot, cuteafd_loader_ling3::FAMILIES)?;
    let cfg = Ling3Config::from_hf(&input.checkpoint().config)?;
    let (resolved, prefix) = super::serve::checked(args, &input, &cfg)?;
    super::scatter::check_mount(false, resolved.mtp)?;
    start(Request { args, input: &input, cfg: &cfg, resolved, prefix }, None,
        Startup::Still { revision, finish: std::convert::identity })
}

fn startup_inventory<T>(cfg: &Ling3Config, input: &PlanInput, ranks: usize, sparks: usize,
    settings: &mut recipe::Settings, startup: &Startup<'_, T>) -> Result<recipe::Inventory> {
    use cuteafd_loader_plan::plan::MediaMode;
    let mode = match startup {
        Startup::Runtime(_) => MediaMode::Off,
        Startup::Still { .. } => {
            ensure!(settings.mtp_depth == 0, "Ling still qualification requires NextN off");
            MediaMode::Auto
        }
    };
    let facts = plan::media_inventory(cfg, input, settings.mtp_depth > 0, ranks, sparks, mode)?;
    settings.vision = facts.vision.is_some();
    ensure!(mode == MediaMode::Off || settings.vision, "Ling qualification requires a bundled still tower");
    Ok(facts)
}

// The solver moves sampled occupancy from the budget into a named resident allowance.
fn check_still_samples(plan: &p::ResolvedPlan, devices: &[i32], samples: &[cuteafd_core::RuntimeSample]) -> Result<()> {
    ensure!(devices.len() == 2 && samples.len() == devices.len(),
        "Ling still requires two coordinator samples, got {} for devices {devices:?}", samples.len());
    for (rank, gpu) in samples.iter().enumerate() {
        let location = p::Location::coordinator(rank as u8);
        ensure!(gpu.device == devices[rank] && gpu.free_bytes > 0 && gpu.free_bytes < gpu.total_bytes
            && placement::sampled_baseline::charged_once(plan, location, gpu.total_bytes, gpu.free_bytes),
            "Ling still rank {rank} pre-weight CUDA sample missing or differs from plan for device {}: {gpu:?}",
            devices[rank]);
        eprintln!("rtx{rank} pre-weight CUDA sample {gpu:?}");
    }
    Ok(())
}

fn still_owners(facts: &recipe::Inventory, args: &ServeArgs, revision: &str)
    -> Result<(p::Location, super::media::StillProcessor, crate::shared::vision::TowerSpec)> {
    let (location, plan) = facts.vision.as_ref().context("missing Ling still plan")?;
    let sm = match location.device {
        p::Device::Spark(_) => 121,
        p::Device::Coordinator(_) => 120,
        _ => anyhow::bail!("invalid Ling tower location"),
    };
    plan.native_spec(&args.native_lib)?;
    let (processor, tower) = super::media::StillProcessor::load(&args.snapshot, revision, sm, plan.max_output_rows)?;
    Ok((*location, processor, tower))
}

fn start<T>(request: Request<'_>, prefetch: Option<&crate::shared::l2_prefetch::L2PrefetchArgs>,
    startup: Startup<'_, T>) -> Result<T> {
    let Request { args, input, cfg, mut resolved, prefix } = request;
    let checkpoint = input.checkpoint();
    let view = checkpoint.view.as_ref().context("Ling serve needs a selected checkpoint view")?;
    let catalog = input.expert_catalog()?;
    let format = routed_format(catalog).ok_or(LayoutError::Experts)?;
    let geometry = geometry(cfg, catalog)?;
    let ling_programs = programs::programs(&resolved, cfg)?;
    let names = program_names(&resolved, cfg)?;
    let drafting = resolved.mtp > 0;
    let peers = args.peers.as_slice();
    let ranks = resolved.ranks();
    cuteafd_core::set_expert_geometry(geometry).map_err(|previous|
        anyhow::anyhow!("Ling serving needs an isolated process: expert geometry already fixed to {previous:?}"))?;

    // SAFETY: the library outlives every owner below (declared first, dropped last), and the
    // process geometry its expert entry points read was fixed above.
    let library = Arc::new(unsafe { NativeLibrary::load_for_experts(&args.native_lib, geometry)? });
    let physical = resolved.devices.clone();
    for &id in &physical { check_device(&library.cuda_device_info(id)?)?; }
    let devices: Vec<Device<'_>> = physical.iter().map(|&id| Device { library: &library, id }).collect();
    let programs: Vec<cuteafd_ffi::programs::Programs<'_>> = devices.iter()
        .map(|device| device.run(|| library.programs()?.with_manifest(&args.manifest)))
        .collect::<Result<Vec<_>>>()?;
    // The `*_live` twins are optional (`LingExecution::new` reports them when buckets are asked for).
    let live: BTreeSet<&str> = names.iter().map(String::as_str).filter(|name| name.ends_with("_live")).collect();
    for (rank, table) in programs.iter().enumerate() {
        let missing: Vec<&str> = names.iter().map(String::as_str)
            .filter(|name| !live.contains(name) && !table.contains(name)).collect();
        ensure!(missing.is_empty(),
            "the installed package lacks {} Ling programs on rank {rank}: {}", missing.len(), missing.join(", "));
    }
    let host = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
    let prefix_owners = PrefixOwners::resolve(cfg, &resolved, &prefix, host.0)?;
    let mut settings = settings(args, cfg, &resolved, prefix_owners, format);
    // Automatic onboarding must see the same Spark tower charge as the final solve.
    let facts = startup_inventory(cfg, input, ranks, peers.len(), &mut settings, &startup)?;
    let spark_bytes = if peers.is_empty() {
        Vec::new()
    } else {
        let bytes = cuteafd_loader_placement::serving_capacity::spark_memory::runtime_bytes(
            &peers.iter().map(ToString::to_string).collect::<Vec<_>>())?;
        ensure!(bytes.len() == peers.len(), "Ling Spark budgets cover {} of {} ranks", bytes.len(), peers.len());
        bytes
    };
    let routed = cfg.routed_layers();
    let preload_layers = preload_rtx_layers(args.rtx_expert_layers, &routed, cfg, &facts, &settings,
        &spark_bytes, host, prefix.host_cache_headroom_bytes)?;
    let preload_banks = (!preload_layers.is_empty()).then(|| {
        ling_rank_banks_meta(&cfg.routed_meta(), LingRoutedRole::Rtx, format, ranks, preload_layers)
    }).transpose()?;

    let mut nextn_code = None;
    let mut rtx_code: Vec<Option<PreloadedRtxCode<'_>>> = (0..ranks).map(|_| None).collect();
    let inventory = RuntimeInventory::measure(&library, &physical, InventoryPhase::PreWeight, |device_id| {
        let rank = physical.iter().position(|&id| id == device_id)
            .with_context(|| format!("Ling inventory device {device_id} not in launch devices {physical:?}"))?;
        programs[rank].load_matching(|name| names.contains(name))?;
        if rank == 0 && !peers.is_empty() {
            library.v41_compact_reducer()?.require_plane_reduction(u32::try_from(peers.len())?)?;
        }
        if rank == 0 && drafting {
            let banks = ling_nextn_banks(cfg)?;
            let store = LingBankStore::open(&args.manifest, LingRoutedRole::Rtx, &banks)?;
            // SAFETY: the kit is the release share `--manifest` selects, as its programs are.
            nextn_code = Some(unsafe { LingWholeCode::load(devices[0], &store, &banks)? });
        }
        if let Some(banks) = &preload_banks {
            let store = LingBankStore::open(&args.manifest, LingRoutedRole::Rtx, &banks[rank])?;
            rtx_code[rank] = Some(match format {
                LingRoutedFormat::Fp8 => PreloadedRtxCode::Fp8(
                    // SAFETY: authenticated kit banks beside PROGRAMS.json loaded inside pre-weight sample.
                    unsafe { LingWholeCode::load_rank(devices[rank], &store, &banks[rank], ranks, rank)? },
                ),
                LingRoutedFormat::Exl3K45Mul1 => PreloadedRtxCode::Exl3(
                    // SAFETY: authenticated kit banks beside PROGRAMS.json loaded inside pre-weight sample.
                    unsafe { LingExl3Code::load_rank(devices[rank], &store, &banks[rank], ranks, rank)? },
                ),
            });
        }
        Ok(())
    })?;

    let (solved, placed, reserves) = place(cfg, &facts, &settings,
        budgets(&inventory.gpus, &spark_bytes, host, prefix.host_cache_headroom_bytes))?;
    resolved.context = usize::try_from(solved.served_context())?;
    let quota = settings.host_prefix.map_or(0, |(quota, _)| quota);
    let shape = scheduler::Shape::new(&resolved, quota)?;
    let pages = usize::try_from(solved.pool_tokens / cache::PAGE_ROWS)?;
    let layouts = rank_layouts(cfg, shape, &settings, ranks, pages)?;
    let rtx_layers = &routed[..placed.onboard_layers];
    let spark_layers = &routed[placed.onboard_layers..];
    ensure!(spark_layers.is_empty() == peers.is_empty(),
        "Ling placement resolved {} Spark layers with {} Spark peers", spark_layers.len(), peers.len());

    let run = match startup {
        Startup::Runtime(run) => run,
        Startup::Still { revision, finish } => {
            check_still_samples(&solved, &physical, &inventory.gpus)?;
            let (location, processor, tower) = still_owners(&facts, args, revision)?;
            return Ok(finish(StillQualification { plan: solved, location, processor, tower }));
        }
    };
    cuteafd_bench::context::ResolvedSettings::placement(&placed)
        .value("max-context-tokens", resolved.context)
        .value("prefix-cache-entries", prefix.prefix_cache_entries).publish();
    emit_unqualified_warnings(ranks, peers.len(), placed.onboard_layers, format);

    if prefetch.is_some() {
        ensure!(!spark_layers.is_empty(), "Ling --l2-prefetch requires a Spark exchange");
        library.require_l2_prefetch()?;
    }
    let unit_rows = u32::try_from(resolved.prefill.unit_rows)?;
    let config = TcpTransportConfig::default();
    let working = SparkWorkingSet { rtx_layers: rtx_layers.to_vec(), spark_layers: spark_layers.to_vec(),
        spark_ranks: peers.len(), prefill_lanes: 1 };
    super::ready::publish_inputs(args, library.loaded_path(), &inventory, &solved, &resolved, &working, quota, &reserves)?;
    let pending = if spark_layers.is_empty() {
        None
    } else {
        let model = spark_request(geometry, &resolved, format, config.max_frame_bytes)?;
        let admission = SparkAdmission::plan_view(view, geometry, Some(catalog), &working, peers.len(), model, None)?
            .with_execution_owners(recipe::spark_execution_owners(&solved, peers.len(), placed.onboard_layers)?)?;
        Some(admission.start(peers)?)
    };
    let rank_weights = load_while_admitting(pending, || {
        devices.iter().enumerate()
            .map(|(rank, &device)| RankWeights::load(device, checkpoint, cfg, rank, ranks))
            .collect::<Result<Vec<_>>>()
    })?;

    let mut rtx = Vec::new();
    if !rtx_layers.is_empty() {
        let recipe = ling_bank_recipe(
            cfg,
            format,
            LingHome { world: ranks, layers: rtx_layers },
            LingHome { world: peers.len(), layers: spark_layers },
        )?;
        let rtx_banks = recipe.ranks(LingRoutedRole::Rtx);
        for (rank, (&device, preloaded)) in devices.iter().zip(rtx_code.into_iter()).enumerate() {
            let preloaded = preloaded.with_context(|| {
                format!("Ling rank {rank} RTX expert code was not preloaded inside pre-weight inventory")
            })?;
            let budget = device.run(|| library.cuda_allocatable_memory_info())?.0;
            let owner: Box<dyn RtxExpertLayer + '_> = match preloaded {
                PreloadedRtxCode::Fp8(code) => {
                    let tensors = catalog.fp8().context("Ling FP8 RTX onboarding requires FP8 tensors")?;
                    let code = code.rebind(&rtx_banks[rank])?;
                    Box::new(LingWhole::load(code, tensors, budget)?)
                }
                PreloadedRtxCode::Exl3(code) => {
                    let code = code.rebind(&rtx_banks[rank])?;
                    Box::new(LingExl3::load(code, catalog, budget)?)
                }
            };
            let charged = recipe::rtx_expert_workspace(&solved, rank, placed.onboard_layers)?;
            ensure!(
                owner.workspace_bytes() as u64 == charged,
                "Ling rank {rank} RTX expert package needs a {} B workspace, the placement charged {charged}",
                owner.workspace_bytes()
            );
            rtx.push(RtxExperts::new(owner)?);
        }
    } else {
        drop(rtx_code);
    }

    let device0 = devices[0];
    let nextn = nextn_code.map(|code| -> Result<_> {
        let layer = RankWeights::load_mtp(device0, checkpoint, cfg, 1)?;
        let budget = device0.run(|| library.cuda_allocatable_memory_info())?.0;
        let experts = LingWhole::load(code, &plan::read_nextn_experts(checkpoint)?, budget)?;
        let (scratch, output) = workspace::rtx_fp8_workspace(cfg);
        ensure!(experts.workspace_bytes() as u64 == scratch + output, "Ling NextN expert package needs a {} B workspace, \
            the placement charged {}", experts.workspace_bytes(), scratch + output);
        Ok((layer, RtxExperts::new(Box::new(experts))?))
    }).transpose()?;

    let mut streams = Vec::with_capacity(ranks);
    let mut kdas = Vec::with_capacity(ranks);
    let mut mlas = Vec::with_capacity(ranks);
    let mut mounts = Vec::with_capacity(ranks);
    let mut readers = Vec::with_capacity(ranks);
    for (rank, ((&device, weights), reserve)) in devices.iter().zip(rank_weights).zip(reserves).enumerate() {
        let stream = Rc::new(Stream::new(device)?);
        let (state, cache) = &layouts[rank];
        let kda = Rc::new(state.allocate(rank, device, vec![Rc::clone(&stream)])?);
        let mla = Rc::new(cache.allocate(rank, device, shape, state.marks())?);
        mounts.push(Mount { programs: &programs[rank], weights, kda: Rc::clone(&kda), mla: Rc::clone(&mla),
            stream: Rc::clone(&stream), graph_reserve: reserve });
        readers.push(vec![Reader { device: device.id, stream: stream.raw }]);
        streams.push(stream);
        kdas.push(kda);
        mlas.push(mla);
    }

    let spark = if spark_layers.is_empty() {
        None
    } else {
        let (ingress, dtype, _) = spark_format_contract(format);
        let layout = recipe::spark_link(cfg, peers.len(), &settings)
            .map_err(|refusal| anyhow::anyhow!("Ling Spark link: {refusal}"))?.into_iter().next()
            .context("Ling placement has no Spark link")?;
        let mut link = device0.run(|| SparkLink::prepared(&library, SparkWorld::canonical(peers.len())?, peers, config, layout))?;
        link.enable_terminal_ownership(Arc::clone(&library))?;
        let mut shape = SparkSessionShape::for_geometry(unit_rows, geometry, dtype)?;
        shape.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
        device0.run(|| link.bootstrap(&shape))?;
        let quant = if ingress == SparkIngress::Fp8K32 {
            let program = programs[0].program(ling_programs.expert_input_quant.name(), &WireQuantizer::POINTERS)?;
            let grid = Fp8QuantizeGrid::new(device0.run(|| library.sm_count())?, None)?;
            Some(WireQuantizer { program, grid })
        } else {
            None
        };
        Some(SparkExperts::new(link, ingress, quant, PLACEMENT_VERSION, cfg.hidden, cfg.topk, cfg.experts)?)
    };

    let selector_owners = solved.facts.allocations.iter().filter(|a| a.id.starts_with("selector.")).cloned().collect();
    let (nextn_layer, nextn_experts) = match nextn {
        Some((layer, experts)) => (Some(layer), Some(experts)),
        None => (None, None),
    };
    let mut execution = device0.run(|| LingExecution::new(cfg, &resolved, mounts,
        RoutedExperts { rtx, nextn: nextn_experts, spark }, selector_owners, prefetch))?;
    if let Some(owner) = solved.facts.allocations.iter().find(|a|
        a.id == cuteafd_loader_ling3::families::ling3::workspace::IMAGE_UPLOAD_OWNER) {
        execution.mount_scatter(owner)?;
    }
    let mtp = nextn_layer.map(|layer| -> Result<_> {
        let drafts = Rc::new(MtpPages::new(cfg, resolved.record, pages, resolved.concurrency, resolved.context,
            resolved.decode_rows, Rc::clone(&streams[0]))?);
        execution.mount_mtp(&programs[0], layer, Rc::clone(&drafts))?;
        Ok(drafts)
    }).transpose()?;
    crate::shared::memory_report::release_load_staging(&library)?;
    execution.prewarm_graphs()?;
    let owners = scheduler::Owners { kda: kdas, mla: mlas, readers, mtp };
    let adapter = scheduler::Adapter::new(cfg, owners, execution, shape)?;
    // The shared TokenSelector allocates on the calling thread's device and reads logits from the head rank.
    let head = *devices.last().context("Ling head device")?;
    library.cuda_set_device(head.id)?;
    let _keep_streams = streams;
    run(Runtime { adapter: &adapter, resolved: &resolved, prefix: &prefix, onboard_layers: placed.onboard_layers,
        check_usage: &|| super::ready::check_usage(&library, &physical, &solved) })
}

/// Serve until the queue closes. Forward the served context only after scheduler initialization
/// and the post-load memory check both succeed.
pub(super) fn serve(request: Request<'_>, eos: Vec<u32>, receive: &mut tokio::sync::mpsc::Receiver<NativeRequest>,
    stats: &Mutex<serde_json::Value>, initialized: impl FnOnce(&Resolved, usize) -> Result<()>) -> Result<()> {
    let args = request.args;
    with_runtime(request, None, |runtime| {
        scheduler::schedule(runtime.adapter, &args.snapshot, receive, stats, runtime.resolved.concurrency, args.engine.draft_length,
            eos, runtime.prefix, args.decode_share, args.loop_abort.config(), args.token_select,
            crate::shared::gpu_turn::primary_process_gpu_turn(runtime.resolved.ranks() > 1), || {
                (runtime.check_usage)()?;
                initialized(runtime.resolved, runtime.onboard_layers)
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    const GIB: u64 = 1 << 30;

    #[derive(clap::Parser)]
    struct Cmd {
        #[command(flatten)]
        args: ServeArgs,
    }

    fn launch(flags: &[&str], sparks: usize) -> Result<(ServeArgs, Resolved)> {
        let base = ["ling3", "--snapshot", "fixture", "--native-lib", "fixture.so"];
        let args = Cmd::try_parse_from(base.iter().chain(flags))?.args;
        let resolved = super::super::options::resolve(&args.engine, &super::super::options::tests::config(), sparks)?;
        Ok((args, resolved))
    }

    fn rtx6000(device: i32) -> cuteafd_core::RuntimeSample {
        cuteafd_core::RuntimeSample { device, total_bytes: 95 * GIB, free_bytes: 94 * GIB, context_bytes: GIB / 2,
            module_bytes: GIB / 2, sms: 188, arch: "sm_120".into(), driver: "test".into() }
    }

    #[test]
    #[ignore = "requires CUTEAFD_LING_VISION_SNAPSHOT and CUTEAFD_VISION_LIBRARY, no GPU"]
    fn installed_still_startup_charges_the_bundled_tower_only_for_qualification() -> Result<()> {
        // Keep physical device IDs distinct from the plan's coordinator ranks.
        let (mut args, _) = launch(&["--device", "1", "--split-device", "0", "--max-sequences", "16"], 6)?;
        args.snapshot = std::env::var("CUTEAFD_LING_VISION_SNAPSHOT")?.into();
        args.native_lib = std::env::var("CUTEAFD_VISION_LIBRARY")?.into();
        let input = PlanInput::open_with_families(&args.snapshot, cuteafd_loader_ling3::FAMILIES)?;
        let cfg = Ling3Config::from_hf(&input.checkpoint().config)?;
        let resolved = super::super::options::resolve_for(&args.engine, &cfg, 6, true)?;
        let mut request = settings(&args, &cfg, &resolved, PrefixOwners { marks: 0, host: None }, LingRoutedFormat::Fp8);
        let text = Startup::Runtime(Box::new(|_| Ok(())));
        assert!(startup_inventory(&cfg, &input, 2, 6, &mut request, &text)?.vision.is_none());
        assert!(!request.vision);
        let revision = args.snapshot.file_name().and_then(|s| s.to_str()).context("snapshot revision")?;
        let still = Startup::Still { revision, finish: std::convert::identity };
        let facts = startup_inventory(&cfg, &input, 2, 6, &mut request, &still)?;
        assert!(request.vision);
        let (location, processor, tower) = still_owners(&facts, &args, revision)?;
        assert_eq!(location.device, p::Device::Spark(0));
        assert_eq!(processor.preparer().config().max_image_tokens, tower.native.max_tokens as usize);
        let mut samples = [rtx6000(1), rtx6000(0)];
        let (solved, _, _) = place(&cfg, &facts, &request, budgets(&samples,
            &[115 * GIB; 6], (256 * GIB, 200 * GIB), 0))?;
        check_still_samples(&solved, &resolved.devices, &samples)?;
        assert!(check_still_samples(&solved, &resolved.devices, &samples[..1]).is_err());
        assert!(check_still_samples(&solved, &resolved.devices[..1], &samples[..1]).is_err());
        assert!(check_still_samples(&solved, &[0, 1], &samples).is_err());
        samples[1].free_bytes -= 1;
        assert!(check_still_samples(&solved, &resolved.devices, &samples).is_err());
        let owner = |id: &str| solved.facts.allocations.iter().filter(|a| a.id == id)
            .map(|a| (a.location, a.bytes)).collect::<Vec<_>>();
        let (_, plan) = facts.vision.as_ref().unwrap();
        for arena in [&plan.weights, &plan.scratch] {
            assert_eq!(owner(arena.id()), [(location, arena.bytes() as u64)]);
        }
        let uploads = workspace::image_uploads(cfg.hidden, request.prefill.rows, request.prefill.waves)?;
        assert_eq!(owner(workspace::IMAGE_UPLOAD_OWNER), [(p::Location::PINNED, uploads.capacity_bytes()? as u64)]);
        request.mtp_depth = 3;
        assert!(startup_inventory(&cfg, &input, 2, 6, &mut request, &still).is_err());
        Ok(())
    }

    #[test]
    fn coordinator_requires_discrete_sm120() -> Result<()> {
        let mut info = cuteafd_ffi::CuteafdCudaDeviceInfo {
            cuda_available: 1, compute_capability_major: 12, ..Default::default()
        };
        check_device(&info)?;
        info.integrated = 1;
        assert!(check_device(&info).is_err());
        info.integrated = 0;
        info.compute_capability_minor = 1;
        assert!(check_device(&info).is_err());
        info.compute_capability_minor = 0;
        info.cuda_available = 0;
        assert!(check_device(&info).is_err());
        Ok(())
    }

    #[test]
    fn prefix_owners_follow_the_shared_mark_and_host_rules() -> Result<()> {
        let cfg = super::super::options::tests::config();
        for flags in [&[][..], &["--split-device", "1"][..]] {
            let (args, resolved) = launch(flags, 4)?;
            let mut prefix = args.engine.prefix.clone();
            prefix.resolve_entries(resolved.concurrency);
            let tiered = PrefixOwners::resolve(&cfg, &resolved, &prefix, 256 * GIB)?;
            assert_eq!(tiered.marks, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS);
            let (quota, chunk) = tiered.host.expect("the host tier is on by default");
            assert!(chunk > 0 && quota >= chunk && quota % chunk == 0);
            prefix.host_cache_bytes = HostBudget::Bytes(0);
            let device_only = PrefixOwners::resolve(&cfg, &resolved, &prefix, 256 * GIB)?;
            assert!(device_only.host.is_none() && device_only.marks > 0);
            prefix.prefix_cache_entries = 0;
            assert_eq!(PrefixOwners::resolve(&cfg, &resolved, &prefix, 256 * GIB)?, PrefixOwners { marks: 0, host: None });
        }
        // TP1 and TP2 sum to the exact same cluster-wide mark and page bytes.
        let (a1, r1) = launch(&[], 4)?;
        let (a2, r2) = launch(&["--split-device", "1"], 4)?;
        let (mut p1, mut p2) = (a1.engine.prefix.clone(), a2.engine.prefix.clone());
        p1.resolve_entries(r1.concurrency);
        p2.resolve_entries(r2.concurrency);
        assert_eq!(PrefixOwners::resolve(&cfg, &r1, &p1, 256 * GIB)?, PrefixOwners::resolve(&cfg, &r2, &p2, 256 * GIB)?);
        Ok(())
    }

    #[test]
    fn the_placement_request_honors_onboard_setting_and_format_ingress() -> Result<()> {
        let cfg = super::super::options::tests::config();
        let (args, resolved) = launch(&[], 4)?;
        let exl3 = settings(&args, &cfg, &resolved, PrefixOwners { marks: 2, host: None }, LingRoutedFormat::Exl3K45Mul1);
        assert_eq!(exl3.onboard, p::Pin::Auto);
        assert_eq!(exl3.spark_ingress, SparkIngress::Bf16);
        assert!(exl3.mtp_depth == 0 && !exl3.vision && exl3.graphs);
        assert_eq!((exl3.prefill.rows, exl3.prefill.waves, exl3.decode_rows), (2752, 3, 64));
        assert_eq!(exl3.context.pin, p::Pin::Auto, "an unset context follows the pool");

        let fp8_resolved = super::super::options::resolve_for(&args.engine, &cfg, 4, true)?;
        let fp8 = settings(&args, &cfg, &fp8_resolved, PrefixOwners { marks: 2, host: None }, LingRoutedFormat::Fp8);
        assert_eq!(fp8.spark_ingress, SparkIngress::Fp8K32);
        assert_eq!((fp8.prefill.rows, fp8.prefill.waves, fp8.decode_rows), (64, 3, 64));

        let (args, resolved) = launch(&["--rtx-expert-layers", "12", "--max-context-tokens", "8192"], 4)?;
        let pinned = settings(&args, &cfg, &resolved, PrefixOwners { marks: 2, host: None }, LingRoutedFormat::Exl3K45Mul1);
        assert_eq!(pinned.onboard, p::Pin::Exact(12));
        assert_eq!(pinned.context.pin, p::Pin::Exact(8192));

        let (args, resolved) = launch(&["--rtx-expert-layers", "all"], 0)?;
        let all = settings(&args, &cfg, &resolved, PrefixOwners { marks: 2, host: None }, LingRoutedFormat::Exl3K45Mul1);
        assert_eq!(all.onboard, p::Pin::Exact(cfg.routed_layers().len() as u64));
        Ok(())
    }

    #[test]
    fn budgets_cover_both_coordinator_gpus_for_tp2() {
        let single = budgets(&[rtx6000(0)], &[115 * GIB; 4], (256 * GIB, 200 * GIB), 16 * GIB);
        assert_eq!(single.len(), 1 + 4 + 1);
        assert_eq!(single[0].id, "rtx0");
        let pair = budgets(&[rtx6000(0), rtx6000(1)], &[115 * GIB; 4], (256 * GIB, 200 * GIB), 16 * GIB);
        assert_eq!(pair.len(), 2 + 4 + 1);
        assert_eq!((pair[0].id.as_str(), pair[1].id.as_str()), ("rtx0", "rtx1"));
        assert_eq!(pair[1].locations, vec![p::Location::coordinator(1)]);
    }

    #[test]
    fn scheduler_checks_each_rank_against_charged_capacity() -> Result<()> {
        let cfg = super::super::options::tests::config();
        let (args, resolved) = launch(&["--split-device", "1"], 4)?;
        let mut plan = settings(&args, &cfg, &resolved, PrefixOwners { marks: 2, host: None },
            LingRoutedFormat::Exl3K45Mul1);
        let shape = scheduler::Shape::new(&resolved, 0)?;
        let pages = shape.context.div_ceil(cache::PAGE_ROWS as usize);
        let admit = |plan: &recipe::Settings, pages| rank_layouts(&cfg, shape, plan, 2, pages);
        assert_eq!(admit(&plan, pages)?.len(), 2);
        assert!(admit(&plan, pages - 1).is_err());
        plan.record = cuteafd_core::MlaKvLayout::I8;
        assert!(admit(&plan, pages).is_err());
        plan.record = resolved.record;
        plan.decode_rows = 128;
        assert!(admit(&plan, pages).is_err());
        plan.decode_rows = resolved.decode_rows as u64;
        plan.mtp_depth = 3;
        assert!(admit(&plan, pages).is_err());
        plan.mtp_depth = 0;
        plan.prefill.waves += 1;
        assert!(admit(&plan, pages).is_err());
        Ok(())
    }

    /// `--mtp` reaches the placement, the prefix pages and the program set; off asks for nothing.
    #[test]
    fn the_drafter_is_requested_only_with_mtp() -> Result<()> {
        let cfg = super::super::options::tests::config();
        let nextn = programs::mtp_programs(&cfg, 64)?;
        for (flags, depth) in [(&[][..], 0), (&["--mtp", "3"], 3)] {
            let (args, resolved) = launch(flags, 4)?;
            assert_eq!(resolved.mtp, depth);
            assert_eq!(settings(&args, &cfg, &resolved, PrefixOwners { marks: 2, host: None },
                LingRoutedFormat::Exl3K45Mul1).mtp_depth, depth);
            let names = program_names(&resolved, &cfg)?;
            assert!(nextn.all().iter().take(2).all(|program| names.contains(program.name()) == (depth > 0)));
            let quota = |mtp| -> Result<_> {
                let mut resolved = resolved.clone();
                // A full context reaches the automatic quota's cap either way.
                (resolved.mtp, resolved.context) = (mtp, 65_536);
                let mut prefix = args.engine.prefix.clone();
                prefix.resolve_entries(resolved.concurrency);
                Ok(PrefixOwners::resolve(&cfg, &resolved, &prefix, 256 * GIB)?.host.context("host tier")?.0)
            };
            assert!(quota(3)? > quota(0)?, "the host tier holds the drafter's pages beside the target's");
        }
        Ok(())
    }

    #[test]
    fn spark_executions_decode_on_m80_and_prefill_on_the_covering_export() -> Result<()> {
        for (unit, compiled) in [(64, 80), (128, 2752), (2752, 2752)] {
            let executions = plan::spark_executions(64, unit, 3)?;
            assert!(executions.decode.iter().all(|lane| (lane.capacity, lane.compiled_capacity) == (64, 80)));
            assert_eq!((executions.prefill.capacity as u64, executions.prefill.compiled_capacity), (unit, compiled));
        }
        assert!(plan::spark_executions(64, 2816, 3).is_err());
        assert!(plan::spark_executions(128, 2752, 3).is_err(), "no wider decode export exists");
        let fp8 = plan::spark_executions_fp8(64, 64, 3)?;
        assert!(fp8.decode.iter().all(|lane| (lane.capacity, lane.compiled_capacity) == (64, 64)));
        assert_eq!((fp8.prefill.capacity, fp8.prefill.compiled_capacity), (64, 64));
        assert!(plan::spark_executions_fp8(80, 64, 3).is_err());
        assert!(plan::spark_executions_fp8(64, 128, 3).is_err());
        Ok(())
    }

    /// What every rank's worker answers the launch's own selection with, and the coordinator's checks on it.
    fn handshake(selection: &cuteafd_transport::worker_selection::WorkerSelection, ranks: usize, layers: &[usize])
        -> Result<()> {
        use cuteafd_transport::worker_selection::InstalledExpertGrouping;
        let owners = &selection.model().context("typed admission")?.executions;
        let prefill = owners.owners().last().context("prefill owner")?;
        // The handshake reports the prefill owner: m80 groups routes by 8, the wide program by 64.
        let (live, compiled) = (prefill.capacity as usize, prefill.compiled as usize);
        let capacities = [80, 2752].into_iter().filter(|&rows| rows <= compiled).collect::<Vec<_>>();
        let groups = [8, 8, 8, 64, 64, 64][..3 * capacities.len()].to_vec();
        let banks = crate::shared::experts::exl3::worker::Exl3Banks::new(capacities, 4, &[vec![0, 2], vec![1], vec![3]])?;
        let report = |rank, rows| banks.installed_grouping(selection.clone(), rank, rows, &groups);
        let reports = (0..ranks).map(|rank| report(rank, live)).collect::<Result<Vec<_>>>()?;
        let wire: Vec<InstalledExpertGrouping> = serde_json::from_slice(&serde_json::to_vec(&reports)?)?;
        assert_eq!(wire, reports);
        InstalledExpertGrouping::validate_ranks(&wire)?;
        for (rank, installed) in wire.iter().enumerate() {
            for &layer in layers { installed.validate_for(selection.identity(), rank, live, layer..layer + 1)?; }
            assert!(installed.validate_for(selection.identity(), rank, live + 1, layers[0]..layers[0] + 1).is_err());
            for rows in [1, 16, 64] { assert_eq!(installed.group_rows(rows)?, 8, "{rows}"); }
            assert_eq!(installed.group_rows(live)?, if live > 80 { 64 } else { 8 });
            assert!(installed.group_rows(live + 1).is_err(), "rows above the admission");
        }
        // Only the live capacity this launch admitted is reported.
        assert!(report(0, live - 1).is_err());
        let mut mixed = groups.clone();
        mixed[1] = 16;
        assert!(banks.installed_grouping(selection.clone(), 0, live, &mixed).is_err(), "banks group alike");
        assert!(banks.installed_grouping(selection.clone(), 0, live, &[]).is_err());
        if compiled > 80 {
            let wide_only = crate::shared::experts::exl3::worker::Exl3Banks::new(vec![compiled], 4,
                &[vec![0, 2], vec![1], vec![3]])?;
            assert!(wide_only.installed_grouping(selection.clone(), 0, live, &[64; 3]).is_err(), "m80 is missing");
        }
        Ok(())
    }

    #[test]
    fn class_bank_workers_answer_the_launch_selection() -> Result<()> {
        use cuteafd_transport::worker_selection::{WorkerIdentity, WorkerSelection};
        let cfg = super::super::options::tests::config();
        let geometry = cuteafd_core::ExpertGeometry::ling3("once0-v1").map_err(anyhow::Error::msg)?;
        let identity: WorkerIdentity = serde_json::from_value(serde_json::json!({ "checkpoint": "0".repeat(64),
            "geometry": [geometry.hidden, geometry.experts, geometry.topk, geometry.intermediate, geometry.layers],
            "world": 4 }))?;
        let layers = cfg.routed_layers();
        // The rings follow the unit: 16 slots of one request or reply.
        for (flags, rings) in [(&["--prefill-rows", "64"][..], 134_217_728), (&[], 363_823_104)] {
            let (_, resolved) = launch(flags, 4)?;
            let model = spark_request(geometry, &resolved, LingRoutedFormat::Exl3K45Mul1,
                TcpTransportConfig::default().max_frame_bytes)?;
            assert_eq!(model.ring_bytes(geometry)?, rings, "{flags:?}");
            handshake(&WorkerSelection::new(identity.clone(), &layers)?.with_model(model)?, 4, &layers)?;
        }
        // Official FP8 Spark request selects FP8-K32 wire ingress and fixed m64 export.
        let (_, fp8_args_resolved) = launch(&["--prefill-rows", "64"], 4)?;
        let fp8_model = spark_request(geometry, &fp8_args_resolved, LingRoutedFormat::Fp8,
            TcpTransportConfig::default().max_frame_bytes)?;
        assert_eq!(fp8_model.endpoints[0].ingress, SparkIngress::Fp8K32);
        assert_eq!(fp8_model.compiled_capacity(), SPARK_FP8_ROWS as u32);
        Ok(())
    }

    // Replay the pre-capture ledger from #506 run-14626. Pin its pool so a
    // graph allowance cannot change the number of resident MLA pages.
    #[test]
    #[ignore = "needs CUTEAFD_LING3_K4_SNAPSHOT and CUTEAFD_GPU_GRAPH_RESERVE=0"]
    fn installed_k4_ready_without_graph_headroom() -> Result<()> {
        use crate::shared::memory_report::ready::check_sample_bounds;
        let snapshot = std::env::var_os("CUTEAFD_LING3_K4_SNAPSHOT").context("CUTEAFD_LING3_K4_SNAPSHOT")?;
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(std::path::Path::new(&snapshot), cuteafd_loader_ling3::FAMILIES)?;
        let cfg = Ling3Config::from_hf(&input.checkpoint().config)?;
        let sample = cuteafd_core::RuntimeSample { total_bytes: 101_973_491_712, free_bytes: 101_298_995_200,
            context_bytes: 674_496_512, module_bytes: 88_080_384, ..rtx6000(0) };
        let host = (256 * GIB, 200 * GIB);
        for graphs in ["false", "true"] {
            let (args, resolved) = launch(&["--max-sequences", "4", "--decode-graphs", graphs,
                "--prefill-rows", "64", "--rtx-expert-layers", "0"], 4)?;
            let mut prefix = args.engine.prefix.clone();
            prefix.resolve_entries(resolved.concurrency);
            let mut request = settings(&args, &cfg, &resolved, PrefixOwners::resolve(&cfg, &resolved, &prefix, host.0)?,
                LingRoutedFormat::Exl3K45Mul1);
            request.pool = Some(13_011_264);
            let (plan, _, _) = place(&cfg, &plan::header_inventory(&cfg, &input, request.mtp_depth > 0, 1, 4)?, &request,
                budgets(&[sample.clone()], &[115 * GIB; 4], host, prefix.host_cache_headroom_bytes))?;
            assert_eq!(plan.pool_tokens, 13_011_264);
            let charge = |source: &str| plan.facts.allowances.iter().filter(|a|
                a.location == p::Location::coordinator(0) && a.source.starts_with(source)
                && a.lifetime.contains(p::Phase::Ready, plan.facts.phase_order)).map(|a| a.bytes).sum::<u64>();
            assert_eq!(charge("graph reserve:"), 0);
            assert_eq!(charge("ling3/driver-stream-slabs"), 4 << 20);
            assert_eq!(charge(p::SUB_MIB_POOL_GROUP), 1_365_248);
            check_sample_bounds(&plan, 0, 0, 100_257_759_232, 99_531_520_256)?;
            let row = plan.phases.iter().find(|r| r.budget == "rtx0" && r.phase == p::Phase::Ready).unwrap();
            eprintln!("decode_graphs={graphs}, graph reserve 0 B, Ready bound {} B", row.owned + row.opaque);
            assert!(check_sample_bounds(&plan, 0, 0, row.owned + row.opaque + 1, 0).is_err());
        }
        Ok(())
    }

    /// The whole CPU side of a first launch over the installed K4 package: catalog geometry,
    /// the class banks of four ranks and one solve on 1 RTX 6000 + 4 Sparks.
    #[test]
    #[ignore = "needs CUTEAFD_LING3_K4_SNAPSHOT, the installed Ling-3.2-flash-EXL3-K4 package"]
    fn installed_k4_package_places_on_one_rtx_and_four_sparks() -> Result<()> {
        let snapshot = std::env::var_os("CUTEAFD_LING3_K4_SNAPSHOT").context("CUTEAFD_LING3_K4_SNAPSHOT")?;
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(std::path::Path::new(&snapshot), cuteafd_loader_ling3::FAMILIES)?;
        let cfg = Ling3Config::from_hf(&input.checkpoint().config)?;
        let catalog = input.expert_catalog()?;
        assert_eq!(routed_format(catalog), Some(LingRoutedFormat::Exl3K45Mul1));
        let expert_geometry = geometry(&cfg, catalog)?;
        let layers = cfg.routed_layers();
        let routed = LingRoutedCatalog::from_catalog(catalog).context("Ling class banks")?;
        assert_eq!(routed.format().spark_ingress(), SparkIngress::Bf16);
        let banks = routed.spark_banks(4, &layers)?;
        assert_eq!(banks.len(), 4);
        assert!(banks.iter().all(|rank| rank.required().len() == 4), "every rank holds both widths in both classes");
        let suffix_banks = routed.spark_banks(4, &layers[1..])?;
        assert_eq!(suffix_banks[0].layers().count(), layers.len() - 1);
        let (args, resolved) = launch(&["--rtx-expert-layers", "0"], 4)?;
        // Admission expects of each rank exactly the layers and bytes its worker loads.
        let model = spark_request(expert_geometry, &resolved, LingRoutedFormat::Exl3K45Mul1,
            TcpTransportConfig::default().max_frame_bytes)?;
        let working = SparkWorkingSet { rtx_layers: Vec::new(), spark_layers: layers.clone(),
            spark_ranks: 4, prefill_lanes: 1 };
        let admission = SparkAdmission::plan_original_for_test(std::path::Path::new(&snapshot), expert_geometry,
            Some(catalog), &working, 4, model)?;
        let manifest = catalog.exl3().context("EXL3 manifest")?;
        assert_eq!(admission.assignments_for_test().len(), 4);
        for assignment in admission.assignments_for_test() {
            let worker = layers.iter().map(|&layer| Ok(manifest.resident_arena_bytes(
                cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), 4, assignment.rank as usize, true)?))
                .sum::<Result<u64>>()?;
            assert_eq!((assignment.slices.len(), assignment.resident_bytes), (68, worker), "rank {}", assignment.rank);
            assert!(worker < 100 * GIB, "rank {} holds {worker} bytes", assignment.rank);
        }
        handshake(admission.selection_for_test(), 4, &layers)?;
        let mut prefix = args.engine.prefix.clone();
        prefix.resolve_entries(resolved.concurrency);
        let host = (256 * GIB, 200 * GIB);
        let settings = settings(&args, &cfg, &resolved, PrefixOwners::resolve(&cfg, &resolved, &prefix, host.0)?,
            LingRoutedFormat::Exl3K45Mul1);
        let (solved, placed, _) = place(&cfg, &plan::header_inventory(&cfg, &input, settings.mtp_depth > 0, 1, 4)?, &settings,
            budgets(&[rtx6000(0)], &[115 * GIB; 4], host, prefix.host_cache_headroom_bytes))?;
        let shape = scheduler::Shape::new(&resolved, 0)?;
        rank_layouts(&cfg, shape, &settings, 1, usize::try_from(solved.pool_tokens / cache::PAGE_ROWS)?)?;
        let owners = recipe::spark_execution_owners(&solved, 4, 0)?;
        for (assignment, owner) in admission.assignments_for_test().iter().zip(&owners) {
            let id = format!("ling3.spark{}.experts.0", assignment.rank);
            let charged = solved.facts.allocations.iter().find(|a| a.id == id).context("missing expert arena")?;
            assert_eq!(charged.bytes, assignment.resident_bytes);
            assert_eq!(*owner, cuteafd_loader_ling3::families::ling3::workspace::spark_k4_workspace(
                &banks[assignment.rank as usize], &admission.selection_for_test().model().unwrap().executions)?);
        }
        admission.with_execution_owners(owners)?;
        eprintln!("pool {} tokens, served context {}", solved.pool_tokens, solved.served_context());
        assert_eq!(placed.onboard_layers, 0);
        assert_eq!(solved.served_context(), 262_144);
        assert_eq!(recipe::spark_link(&cfg, 4, &settings).map_err(|refusal| anyhow::anyhow!("{refusal}"))?.len(), 1);
        Ok(())
    }

    /// With the drafter on, every owner its mount allocates has exactly the extent the solve
    /// charged, and the solve charges no drafter owner the mount does not allocate.
    #[test]
    #[ignore = "needs CUTEAFD_LING3_K4_SNAPSHOT, the installed Ling-3.2-flash-EXL3-K4 package"]
    fn installed_k4_drafter_owners_are_the_charged_ones() -> Result<()> {
        use crate::shared::{experts::weight_layout, memory::{device::Allocation, weight_arena::DeviceWeightArena, Tag}};
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        let snapshot = std::env::var_os("CUTEAFD_LING3_K4_SNAPSHOT").context("CUTEAFD_LING3_K4_SNAPSHOT")?;
        let input = PlanInput::open_with_families(std::path::Path::new(&snapshot), cuteafd_loader_ling3::FAMILIES)?;
        let cfg = Ling3Config::from_hf(&input.checkpoint().config)?;
        let solve = |flags: &[&str]| -> Result<_> {
            let (args, resolved) = launch(flags, 4)?;
            let mut prefix = args.engine.prefix.clone();
            prefix.resolve_entries(resolved.concurrency);
            let host = (256 * GIB, 200 * GIB);
            let settings = settings(&args, &cfg, &resolved, PrefixOwners::resolve(&cfg, &resolved, &prefix, host.0)?,
                LingRoutedFormat::Exl3K45Mul1);
            let (solved, _, _) = place(&cfg, &plan::header_inventory(&cfg, &input, settings.mtp_depth > 0, 1, 4)?, &settings,
                budgets(&[rtx6000(0)], &[115 * GIB; 4], host, prefix.host_cache_headroom_bytes))?;
            Ok((resolved, settings, solved))
        };
        let drafting = |id: &str| id.starts_with("ling3.mtp.") || id == "ling3.r0.kda.replay";
        let charged = |solved: &p::ResolvedPlan| solved.facts.allocations.iter().filter(|a| drafting(&a.id) && a.bytes > 0)
            .map(|a| (a.id.clone(), a.bytes)).collect::<std::collections::BTreeMap<_, _>>();
        let (_, _, off) = solve(&[])?;
        assert!(charged(&off).is_empty(), "{:?}", charged(&off));
        let (mut resolved, settings, solved) = solve(&["--mtp", "3"])?;
        resolved.context = usize::try_from(solved.served_context())?;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        fixture.configure_memory(&library, 0, 95 << 30)?;
        let device = Device { library: &library, id: 0 };
        let stream = Rc::new(Stream::new(device)?);
        let pages = usize::try_from(solved.pool_tokens / cache::PAGE_ROWS)?;
        let layouts = rank_layouts(&cfg, scheduler::Shape::new(&resolved, 0)?, &settings, 1, pages)?;
        let (kda, _) = &layouts[0];
        let drafts = MtpPages::new(&cfg, resolved.record, pages, resolved.concurrency, resolved.context,
            resolved.decode_rows, Rc::clone(&stream))?;
        let step = super::super::workspace::Workspace::mtp(device, &cfg, resolved.context, resolved.decode_rows,
            usize::try_from(resolved.prefill.unit_rows * resolved.prefill.waves)?)?;
        let (_, layer) = super::super::weights::mtp_arena(&cfg, &super::super::weights::headers(input.checkpoint()), 1)?;
        let experts = plan::read_nextn_experts(input.checkpoint())?;
        let experts = weight_layout::layout(0, "fp8", cuteafd_loader_placement::serving_capacity::fp8_expert_regions(
            &experts.for_coordinator(), &[cfg.mtp_layer()], 1, 0, Slicing::Padded)?)?;
        let mut real = std::collections::BTreeMap::from([
            ("ling3.r0.kda.replay".to_owned(), kda.extents()?.replay as u64),
            // A page pool is charged at the driver's granule; a fixed owner's remainder is its own charge.
            ("ling3.mtp.pages".to_owned(), (drafts.owner().buffer.bytes as u64)
                .next_multiple_of(p::SM120_ALLOCATION_GRANULARITY_BYTES)),
            ("ling3.mtp.scratch".to_owned(), step.bytes() as u64)]);
        // SAFETY: CPU fixture; nothing runs on the stream.
        unsafe { step.reserve_mtp_uploads(&library, stream.raw)? };
        for plane in workspace::MTP_UPLOADS {
            real.insert(format!("ling3.mtp.uploads.{plane}"), step.plane(plane)?.bytes as u64);
        }
        for (id, layout) in [("ling3.mtp.weights", layer), ("ling3.mtp.experts", experts)] {
            let arena = DeviceWeightArena::new(device, layout, super::super::weights::MTP_TAG)?;
            real.insert(id.to_owned(), arena.allocation().buffer.bytes as u64);
        }
        // `with_runtime` refuses an expert package whose workspace is not these two.
        let (scratch, output) = workspace::rtx_fp8_workspace(&cfg);
        for (id, bytes) in [("ling3.mtp.experts.scratch", scratch), ("ling3.mtp.experts.output", output)] {
            real.insert(id.to_owned(), Allocation::new(device, bytes as usize, Tag::workspace(id))?.buffer.bytes as u64);
        }
        let planned = charged(&solved);
        eprintln!("drafter owners {real:?}; pool {} tokens, {} without it", solved.pool_tokens, off.pool_tokens);
        let planned = planned.into_iter().filter(|(id, _)| !id.ends_with(".tail")).collect::<std::collections::BTreeMap<_, _>>();
        assert_eq!(planned, real);
        assert!(solved.pool_tokens < off.pool_tokens);
        Ok(())
    }

    #[test]
    fn unqualified_warnings_fire_for_tp2_onboarding_and_fp8_only() {
        use std::collections::BTreeMap;
        use std::fmt::Debug;
        use tracing::field::{Field, Visit};
        use tracing::span::{Attributes, Id, Record};
        use tracing::{Event, Metadata, Subscriber};

        struct AreaRecorder(Option<String>);
        impl Visit for AreaRecorder {
            fn record_str(&mut self, field: &Field, value: &str) {
                if field.name() == "area" {
                    self.0 = Some(value.to_owned());
                }
            }
            fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
                if field.name() == "area" && self.0.is_none() {
                    self.0 = Some(format!("{value:?}").trim_matches('"').to_owned());
                }
            }
        }
        struct Capture(Arc<Mutex<Vec<(String, String)>>>);
        impl Subscriber for Capture {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                metadata.target() == cuteafd_core::unqualified_work::UNQUALIFIED_WORK_TARGET
            }
            fn new_span(&self, _: &Attributes<'_>) -> Id { Id::from_u64(1) }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                let mut rec = AreaRecorder(None);
                event.record(&mut rec);
                if let Some(area) = rec.0 {
                    self.0.lock().unwrap().push((event.metadata().target().to_owned(), area));
                }
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        let _guard_dispatch = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        let cases: BTreeMap<(usize, usize, usize, bool), Vec<&str>> = BTreeMap::from([
            ((1, 4, 0, false), vec![]),
            ((2, 4, 0, false), vec!["ling3_tp2"]),
            ((1, 2, 16, false), vec!["ling3_rtx_onboard"]),
            ((1, 6, 0, true), vec!["ling3_fp8"]),
            ((2, 4, 12, true), vec!["ling3_tp2", "ling3_rtx_onboard", "ling3_fp8"]),
        ]);
        for ((ranks, sparks, onboard, fp8), expected) in cases {
            let captured = Arc::new(Mutex::new(Vec::new()));
            let format = if fp8 { LingRoutedFormat::Fp8 } else { LingRoutedFormat::Exl3K45Mul1 };
            tracing::subscriber::with_default(Capture(Arc::clone(&captured)), || {
                tracing::callsite::rebuild_interest_cache();
                emit_unqualified_warnings(ranks, sparks, onboard, format);
            });
            let areas: Vec<String> = captured.lock().unwrap().iter().map(|(_, a)| a.clone()).collect();
            assert_eq!(areas, expected, "ranks={ranks} sparks={sparks} onboard={onboard} fp8={fp8}");
        }
    }

    #[test]
    fn rtx_code_preloads_in_preweight_sample_and_checks_workspace_and_fp8_owners() {
        let source = include_str!("startup.rs").split("\n#[cfg(test)]").next().unwrap();
        let body = source.split_once("pub(super) fn with_runtime<T>(").unwrap().1
            .split_once("pub(super) fn serve(").unwrap().0;
        let preweight = body.find("InventoryPhase::PreWeight").unwrap();
        let place_at = body.find("place(").unwrap();
        let exl3_load = body.find("LingExl3Code::load_rank(").unwrap();
        let fp8_load = body.find("LingWholeCode::load_rank(").unwrap();
        assert!(preweight < exl3_load && exl3_load < place_at, "EXL3 code must preload in PreWeight");
        assert!(preweight < fp8_load && fp8_load < place_at, "FP8 code must preload in PreWeight");
        assert!(body.contains("recipe::rtx_expert_workspace("), "onboarded workspace must be verified");
        assert!(body.contains(".with_execution_owners(recipe::spark_execution_owners("),
            "Spark execution owners must be verified unconditionally for K4 and FP8");
    }
}
