//! Ling-3.2-flash serve startup: one measured admission, then the owners it charged.
//!
//! The wired layout is one RTX coordinator with every routed layer on Spark ranks holding the
//! EXL3 K4 class banks. The native NextN drafter (`--mtp`) is whole on the coordinator, its FP8
//! experts included. [`check`] refuses every other layout by name before the native library
//! loads; [`serve`] then runs the shared order: measure the coordinator with its programs loaded,
//! solve placement, admit the Sparks, mount weights, state and pages, open the exchange and hand
//! the execution to the shared scheduler.
use super::{execution::{LingExecution, Mount}, experts::{RoutedExperts, RtxExperts, SparkExperts, SPARK_ROWS},
    mtp::MtpPages, options::Resolved, programs, scheduler, serve::ServeArgs, state::{PageLayout, StateLayout}, weights::RankWeights};
use crate::shared::{
    experts::{ling_banks::LingBankStore, rtx::{ling_whole::{LingWhole, LingWholeCode}, RtxExpertLayer}},
    inventory::{InventoryPhase, RuntimeInventory},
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
use cuteafd_loader::{
    families::ling3::{cache::{self, KdaLayout}, routed::LingRoutedRole, workspace, Ling3Config},
    formats::fp8_experts::Fp8ExpertTensors,
    placement::{self, families::ling3 as recipe, graph_reserve, planner as p, OnboardSetting, SparkWorkingSet},
    plan::{experts::ling_nextn_banks, families::ling3 as plan, PlanInput},
    OfficialV41Catalog,
};
use cuteafd_transport::{expert::{SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
    worker_selection::ModelAdmission, ExpertV2Dtype, SparkSessionShape, TcpTransportConfig};
use std::{collections::BTreeSet, rc::Rc, sync::{Arc, Mutex}};

/// The first and only placement version of a launch: Ling never moves an expert while serving.
const PLACEMENT_VERSION: u64 = 1;

/// A layout whose owners are not bound yet, refused before any device use.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum LayoutError {
    #[error("Ling serves on one RTX coordinator: the two-GPU programs are not exported or qualified (drop --split-device)")]
    SplitDevice,
    #[error("Ling serves with its routed experts on Sparks: --peers is empty, and the RTX expert owners are not bound \
        to serve")]
    NoSparks,
    #[error("--peers names one Spark endpoint twice")]
    RepeatedPeer,
    #[error("Ling keeps every routed layer on the Sparks: --rtx-expert-layers {0} needs the RTX expert owners, which \
        serve does not bind (use auto or 0)")]
    Onboarding(OnboardSetting),
    #[error("Ling Spark experts need the EXL3 K4 checkpoint; the Spark worker has no backend for the official FP8 \
        experts")]
    Experts,
    #[error("Ling Spark class banks run at most {SPARK_ROWS} rows: --decode-rows {0} is refused with Spark experts")]
    DecodeRows(usize),
    #[error("Ling Spark class banks reply BF16 sums only: compressed Spark reply formats are refused")]
    Replies,
}

/// Everything about the launch the layout check reads; pure.
#[derive(Clone, Copy)]
pub(super) struct Layout<'a> {
    pub peers: &'a [std::net::SocketAddr],
    pub onboard: OnboardSetting,
    pub exl3: bool,
    pub replies: spark_reply::SparkReplyFormats,
}

/// Refuse every layout [`serve`] does not build.
pub(super) fn check(resolved: &Resolved, layout: &Layout<'_>) -> Result<(), LayoutError> {
    if resolved.ranks() != 1 { return Err(LayoutError::SplitDevice); }
    if layout.peers.is_empty() { return Err(LayoutError::NoSparks); }
    if layout.peers.iter().collect::<BTreeSet<_>>().len() != layout.peers.len() { return Err(LayoutError::RepeatedPeer); }
    if !matches!(layout.onboard, OnboardSetting::Auto | OnboardSetting::Layers(0)) {
        return Err(LayoutError::Onboarding(layout.onboard));
    }
    if !layout.exl3 { return Err(LayoutError::Experts); }
    if resolved.decode_rows > SPARK_ROWS { return Err(LayoutError::DecodeRows(resolved.decode_rows)); }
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
        let slots = resolved.concurrency as u64;
        let slot_bytes = KdaLayout::new(cfg, 1, resolved.kda_state)?.slot_bytes()?;
        let rule = prefix.mark_rule(resolved.concurrency);
        let marks = mark_slots_with_host(slots, rule.entries as u64, slot_bytes, rule.budget_bytes, rule.host);
        let geometry = HostCacheGeometry { unit_rows: cache::PAGE_ROWS,
            page_bytes: cache::MlaPages::new(cfg, 0, 1, resolved.record).page_bytes(),
            mark_bytes: slot_bytes, draft_bytes: 0,
            draft_page_bytes: if resolved.mtp > 0 { cache::mtp_page_bytes(cfg, resolved.record) } else { 0 } };
        let explicit = match prefix.host_cache_bytes { HostBudget::Auto => None, HostBudget::Bytes(bytes) => Some(bytes) };
        let host = if rule.entries == 0 || !rule.host { None } else {
            let chunk = geometry.chunk_bytes();
            let quota = geometry.resolve(explicit, resolved.context as u64, slots, host_total, chunk)
                .context("Ling host prefix quota overflows")?;
            ensure!(quota > 0, "Ling host prefix quota resolves to zero");
            Some((quota, chunk.min(quota)))
        };
        Ok(Self { marks, host })
    }
}

/// The placement request: every routed layer on the Sparks, the drafter as launched, vision off.
fn settings(args: &ServeArgs, resolved: &Resolved, prefix: PrefixOwners) -> recipe::Settings {
    let context = resolved.context as u64;
    let pinned = args.engine.max_context.is_some_and(|tokens| tokens > 0);
    recipe::Settings {
        device_sampling: args.token_select == crate::shared::token_io::SelectPlacement::Device,
        context: p::Context::resolve(context, pinned.then_some(context)),
        pool: args.pool_tokens, target: None, slots: resolved.concurrency as u64, marks: prefix.marks,
        decode_rows: resolved.decode_rows as u64,
        prefill: p::PrefillShape { rows: resolved.prefill.unit_rows, waves: resolved.prefill.waves },
        record: resolved.record, state: resolved.kda_state, onboard: p::Pin::Exact(0),
        mtp: resolved.mtp > 0, vision: false,
        graphs: resolved.decode_graphs, host_prefix: prefix.host, replies: spark_reply::requested(),
        weight_limit: None, peer_diagnostics: cuteafd_loader::serving_capacity::peer_wait_diagnostics(),
    }
}

/// The coordinator's measured budget, one per Spark rank, then the host's.
fn budgets(gpu: &cuteafd_core::RuntimeSample, sparks: &[u64], host: (u64, u64), headroom: u64) -> Vec<p::Budget> {
    let (total, available) = host;
    let mut budgets = vec![p::Budget { id: "rtx0".into(), locations: vec![p::Location::coordinator(0)],
        physical_bytes: gpu.total_bytes, logical_bytes: MemoryPolicy::current().gpu_cap_bytes(gpu.total_bytes),
        headroom: placement::reserve::gpu("ling3"),
        baseline: p::Baseline::Sampled { free: gpu.free_bytes, phase: p::Phase::Load,
            source: "Ling pre-weight CUDA sample with its programs loaded".into() } }];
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
fn place(cfg: &Ling3Config, input: &PlanInput, settings: &recipe::Settings, sparks: usize, budgets: Vec<p::Budget>)
    -> Result<(p::ResolvedPlan, placement::Placement)> {
    let facts = plan::header_inventory(cfg, input, settings.mtp, 1, sparks)?;
    let refused = |refusal: p::Refusal| anyhow::anyhow!("Ling placement refused: {refusal}");
    let solved = recipe::solve(cfg, &facts, settings, budgets).map_err(refused)?;
    let placed = recipe::execution(cfg, &facts, settings, &solved).map_err(refused)?;
    ensure!(placed.onboard_layers == 0, "Ling placement onboarded {} routed layers", placed.onboard_layers);
    Ok((solved, placed))
}

/// What every Spark rank is asked to run and hold: BF16 endpoints on the class banks, all routed layers.
fn spark_request(cfg: &Ling3Config, geometry: cuteafd_core::ExpertGeometry, resolved: &Resolved, sparks: usize,
    max_frame_bytes: usize) -> Result<(ModelAdmission, SparkWorkingSet)> {
    let endpoint = SparkEndpoint { ring_depth: None, capacity: u32::try_from(resolved.prefill.unit_rows)?,
        ingress: SparkIngress::Bf16, partial_reply_bytes: None };
    let executions = plan::spark_executions(u32::try_from(resolved.decode_rows)?, resolved.prefill.unit_rows,
        resolved.prefill.waves)?;
    let model = ModelAdmission::for_clients(geometry, endpoint, spark_rings(max_frame_bytes)?, 1, executions)?;
    let working = SparkWorkingSet { rtx_layers: Vec::new(), spark_layers: cfg.routed_layers().into_iter().collect(),
        spark_ranks: sparks, prefill_lanes: 1 };
    Ok((model, working))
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
    run: impl for<'r, 'a> FnOnce(Runtime<'r, 'a>) -> Result<T>) -> Result<T> {
    let Request { args, input, cfg, mut resolved, prefix } = request;
    let checkpoint = input.checkpoint();
    let view = checkpoint.view.as_ref().context("Ling serve needs a selected checkpoint view")?;
    let catalog = input.expert_catalog()?;
    let geometry = geometry(cfg, catalog)?;
    let names = program_names(&resolved, cfg)?;
    let drafting = resolved.mtp > 0;
    let peers = args.peers.as_slice();
    cuteafd_core::set_expert_geometry(geometry).map_err(|previous|
        anyhow::anyhow!("Ling serving needs an isolated process: expert geometry already fixed to {previous:?}"))?;

    // SAFETY: the library outlives every owner below (declared first, dropped last), and the
    // process geometry its expert entry points read was fixed above.
    let library = Arc::new(unsafe { NativeLibrary::load_for_experts(&args.native_lib, geometry)? });
    let physical = resolved.devices.clone();
    for &id in &physical { check_device(&library.cuda_device_info(id)?)?; }
    let device = Device { library: &library, id: physical[0] };
    let programs = device.run(|| library.programs()?.with_manifest(&args.manifest))?;
    // The `*_live` twins are optional (`LingExecution::new` reports them when buckets are asked for).
    let live: BTreeSet<&str> = names.iter().map(String::as_str).filter(|name| name.ends_with("_live")).collect();
    let missing: Vec<&str> = names.iter().map(String::as_str)
        .filter(|name| !live.contains(name) && !programs.contains(name)).collect();
    ensure!(missing.is_empty(), "the installed package lacks {} Ling programs: {}", missing.len(), missing.join(", "));
    let mut nextn_code = None;
    let inventory = RuntimeInventory::measure(&library, &physical, InventoryPhase::PreWeight, |_| {
        programs.load_matching(|name| names.contains(name))?;
        library.v41_compact_reducer()?.require_plane_reduction(u32::try_from(peers.len())?)?;
        if drafting {
            let banks = ling_nextn_banks(cfg)?;
            let store = LingBankStore::open(&args.manifest, LingRoutedRole::Rtx, &banks)?;
            // SAFETY: the kit is the release share `--manifest` selects, as its programs are.
            nextn_code = Some(unsafe { LingWholeCode::load(device, &store, &banks)? });
        }
        Ok(())
    })?;

    let host = cuteafd_loader::formats::mapped_preload::host_memory_before_process()?;
    let settings = settings(args, &resolved, PrefixOwners::resolve(cfg, &resolved, &prefix, host.0)?);
    let spark_bytes = cuteafd_loader::serving_capacity::spark_memory::runtime_bytes(
        &peers.iter().map(ToString::to_string).collect::<Vec<_>>())?;
    ensure!(spark_bytes.len() == peers.len(), "Ling Spark budgets cover {} of {} ranks", spark_bytes.len(), peers.len());
    let (solved, placed) = place(cfg, input, &settings, peers.len(),
        budgets(&inventory.gpus[0], &spark_bytes, host, prefix.host_cache_headroom_bytes))?;
    resolved.context = usize::try_from(solved.served_context())?;
    cuteafd_bench::context::ResolvedSettings::placement(&placed)
        .value("max-context-tokens", resolved.context)
        .value("prefix-cache-entries", prefix.prefix_cache_entries).publish();

    let unit_rows = u32::try_from(resolved.prefill.unit_rows)?;
    let config = TcpTransportConfig::default();
    let (model, working) = spark_request(cfg, geometry, &resolved, peers.len(), config.max_frame_bytes)?;
    let reserve = if resolved.decode_graphs {
        graph_reserve::current_envelope_bytes(0, recipe::PROVISIONAL_GRAPHS[0])?
    } else { graph_reserve::disabled(0) };
    let quota = settings.host_prefix.map_or(0, |(quota, _)| quota);
    super::ready::publish_inputs(args, library.loaded_path(), &inventory, &solved, &resolved, &working, quota, reserve)?;
    let pending = SparkAdmission::plan_view(view, geometry, Some(catalog), &working, peers.len(), model, None)?
        .with_execution_owners(recipe::spark_execution_owners(&solved, peers.len(), placed.onboard_layers)?)?
        .start(peers)?;
    let weights = load_while_admitting(Some(pending), || RankWeights::load(device, checkpoint, cfg, 0, 1))?;
    let nextn = nextn_code.map(|code| -> Result<_> {
        let layer = RankWeights::load_mtp(device, checkpoint, cfg, 1)?;
        let budget = device.run(|| library.cuda_allocatable_memory_info())?.0;
        let experts = LingWhole::load(code, &Fp8ExpertTensors::read_ling3_nextn(checkpoint)?, budget)?;
        let (scratch, output) = workspace::rtx_fp8_workspace(cfg);
        ensure!(experts.workspace_bytes() as u64 == scratch + output, "Ling NextN expert package needs a {} B workspace, \
            the placement charged {}", experts.workspace_bytes(), scratch + output);
        Ok((layer, experts))
    }).transpose()?;

    let stream = Rc::new(Stream::new(device)?);
    let kda = Rc::new(StateLayout::new(cfg, 1, resolved.kda_state, resolved.concurrency,
        usize::try_from(settings.marks)?, resolved.decode_rows, drafting)?
        .allocate(0, device, vec![Rc::clone(&stream)])?);
    let pages = usize::try_from(solved.pool_tokens / cache::PAGE_ROWS)?;
    let mla = Rc::new(PageLayout::new(cfg, 0, 1, resolved.record, pages)?.allocate(0, device)?);

    let layout = recipe::spark_link(cfg, peers.len(), &settings)
        .map_err(|refusal| anyhow::anyhow!("Ling Spark link: {refusal}"))?.into_iter().next()
        .context("Ling placement has no Spark link")?;
    let mut link = device.run(|| SparkLink::prepared(&library, SparkWorld::canonical(peers.len())?, peers, config, layout))?;
    link.enable_terminal_ownership(Arc::clone(&library))?;
    let mut shape = SparkSessionShape::for_geometry(unit_rows, geometry, ExpertV2Dtype::Bf16)?;
    shape.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    device.run(|| link.bootstrap(&shape))?;
    let spark = SparkExperts::new(link, SparkIngress::Bf16, PLACEMENT_VERSION, cfg.hidden, cfg.topk, cfg.experts)?;

    let mount = Mount { programs: &programs, weights, kda: Rc::clone(&kda), mla: Rc::clone(&mla),
        stream: Rc::clone(&stream), graph_reserve: reserve };
    let selector_owners = solved.facts.allocations.iter().filter(|a| a.id.starts_with("selector.")).cloned().collect();
    let (nextn, rtx) = match nextn {
        Some((layer, experts)) => (Some(layer), Some(RtxExperts::new(Box::new(experts))?)),
        None => (None, None),
    };
    let mut execution = device.run(|| LingExecution::new(cfg, &resolved, vec![mount],
        RoutedExperts { rtx, spark: Some(spark) }, selector_owners))?;
    let mtp = nextn.map(|layer| -> Result<_> {
        let drafts = Rc::new(MtpPages::new(cfg, resolved.record, pages, resolved.concurrency, resolved.context,
            resolved.decode_rows, Rc::clone(&stream))?);
        execution.mount_mtp(&programs, layer, Rc::clone(&drafts))?;
        Ok(drafts)
    }).transpose()?;
    crate::shared::memory_report::release_load_staging(&library)?;
    execution.prewarm_graphs()?;
    let owners = scheduler::Owners { kda: vec![kda], mla: vec![mla],
        readers: vec![vec![Reader { device: device.id, stream: stream.raw }]], mtp };
    let adapter = scheduler::Adapter::new(cfg, owners, execution, scheduler::Shape::new(&resolved, quota)?)?;
    library.cuda_set_device(device.id)?;
    run(Runtime { adapter: &adapter, resolved: &resolved, prefix: &prefix, onboard_layers: placed.onboard_layers,
        check_usage: &|| super::ready::check_usage(&library, &physical, &solved) })
}

/// Serve until the queue closes. Forward the served context only after scheduler initialization
/// and the post-load memory check both succeed.
pub(super) fn serve(request: Request<'_>, eos: Vec<u32>, receive: &mut tokio::sync::mpsc::Receiver<NativeRequest>,
    stats: &Mutex<serde_json::Value>, initialized: impl FnOnce(&Resolved, usize) -> Result<()>) -> Result<()> {
    let args = request.args;
    with_runtime(request, |runtime| {
        scheduler::schedule(runtime.adapter, &args.snapshot, receive, stats, runtime.resolved.concurrency, args.engine.draft_length,
            eos, runtime.prefix, args.decode_share, args.loop_abort.config(), args.token_select, || {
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

    fn rtx6000() -> cuteafd_core::RuntimeSample {
        cuteafd_core::RuntimeSample { device: 0, total_bytes: 95 * GIB, free_bytes: 94 * GIB, context_bytes: GIB / 2,
            module_bytes: GIB / 2, sms: 188, arch: "sm_120".into(), driver: "test".into() }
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
        let (args, resolved) = launch(&[], 4)?;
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
        Ok(())
    }

    #[test]
    fn the_placement_request_keeps_every_routed_layer_on_the_sparks() -> Result<()> {
        let (args, resolved) = launch(&[], 4)?;
        let request = settings(&args, &resolved, PrefixOwners { marks: 2, host: None });
        assert_eq!(request.onboard, p::Pin::Exact(0));
        assert!(!request.mtp && !request.vision && request.graphs);
        assert_eq!((request.prefill.rows, request.prefill.waves, request.decode_rows), (2752, 3, 64));
        assert_eq!(request.context.pin, p::Pin::Auto, "an unset context follows the pool");
        let (args, resolved) = launch(&["--max-context-tokens", "8192"], 4)?;
        let request = settings(&args, &resolved, PrefixOwners { marks: 2, host: None });
        assert_eq!(request.context.pin, p::Pin::Exact(8192));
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
            assert_eq!(settings(&args, &resolved, PrefixOwners { marks: 2, host: None }).mtp, depth > 0);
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
            let (model, _) = spark_request(&cfg, geometry, &resolved, 4, TcpTransportConfig::default().max_frame_bytes)?;
            assert_eq!(model.ring_bytes(geometry)?, rings, "{flags:?}");
            handshake(&WorkerSelection::new(identity.clone(), &layers)?.with_model(model)?, 4, &layers)?;
        }
        Ok(())
    }

    // Replay the pre-capture ledger from #506 run-14626. Pin its pool so a
    // graph allowance cannot change the number of resident MLA pages.
    #[test]
    #[ignore = "needs CUTEAFD_LING3_K4_SNAPSHOT and CUTEAFD_GPU_GRAPH_RESERVE=0"]
    fn installed_k4_ready_without_graph_headroom() -> Result<()> {
        use crate::shared::memory_report::ready::check_sample_bounds;
        let snapshot = std::env::var_os("CUTEAFD_LING3_K4_SNAPSHOT").context("CUTEAFD_LING3_K4_SNAPSHOT")?;
        let input = PlanInput::open(std::path::Path::new(&snapshot))?;
        let cfg = Ling3Config::from_hf(&input.checkpoint().config)?;
        let sample = cuteafd_core::RuntimeSample { total_bytes: 101_973_491_712, free_bytes: 101_298_995_200,
            context_bytes: 674_496_512, module_bytes: 88_080_384, ..rtx6000() };
        let host = (256 * GIB, 200 * GIB);
        for graphs in ["false", "true"] {
            let (args, resolved) = launch(&["--max-sequences", "4", "--decode-graphs", graphs,
                "--prefill-rows", "64"], 4)?;
            let mut prefix = args.engine.prefix.clone();
            prefix.resolve_entries(resolved.concurrency);
            let mut request = settings(&args, &resolved, PrefixOwners::resolve(&cfg, &resolved, &prefix, host.0)?);
            request.pool = Some(13_011_264);
            let (plan, _) = place(&cfg, &input, &request, 4,
                budgets(&sample, &[115 * GIB; 4], host, prefix.host_cache_headroom_bytes))?;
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
        let input = PlanInput::open(std::path::Path::new(&snapshot))?;
        let cfg = Ling3Config::from_hf(&input.checkpoint().config)?;
        let catalog = input.expert_catalog()?;
        assert!(catalog.exl3().is_some_and(|manifest| manifest.ling3().is_some()));
        let expert_geometry = geometry(&cfg, catalog)?;
        let layers = cfg.routed_layers();
        let banks = crate::shared::spark_topology::ling_spark_banks(catalog, 4, &layers)?.context("Ling class banks")?;
        assert_eq!(banks.len(), 4);
        assert!(banks.iter().all(|rank| rank.required().len() == 4), "every rank holds both widths in both classes");
        assert!(crate::shared::spark_topology::ling_spark_banks(catalog, 4, &layers[1..]).is_err(), "a routed layer without a home");
        let (args, resolved) = launch(&[], 4)?;
        // Admission expects of each rank exactly the layers and bytes its worker loads.
        let (model, working) = spark_request(&cfg, expert_geometry, &resolved, 4, TcpTransportConfig::default().max_frame_bytes)?;
        let admission = SparkAdmission::plan_original_for_test(std::path::Path::new(&snapshot), expert_geometry,
            Some(catalog), &working, 4, model)?;
        let manifest = catalog.exl3().context("EXL3 manifest")?;
        assert_eq!(admission.assignments_for_test().len(), 4);
        for assignment in admission.assignments_for_test() {
            let worker = layers.iter().map(|&layer| Ok(manifest.resident_arena_bytes(
                cuteafd_loader::V41Exl3Layer::Backbone(layer), 4, assignment.rank as usize, true)?))
                .sum::<Result<u64>>()?;
            assert_eq!((assignment.slices.len(), assignment.resident_bytes), (68, worker), "rank {}", assignment.rank);
            assert!(worker < 100 * GIB, "rank {} holds {worker} bytes", assignment.rank);
        }
        handshake(admission.selection_for_test(), 4, &layers)?;
        let mut prefix = args.engine.prefix.clone();
        prefix.resolve_entries(resolved.concurrency);
        let host = (256 * GIB, 200 * GIB);
        let settings = settings(&args, &resolved, PrefixOwners::resolve(&cfg, &resolved, &prefix, host.0)?);
        let (solved, placed) = place(&cfg, &input, &settings, 4,
            budgets(&rtx6000(), &[115 * GIB; 4], host, prefix.host_cache_headroom_bytes))?;
        let owners = recipe::spark_execution_owners(&solved, 4, 0)?;
        for (assignment, owner) in admission.assignments_for_test().iter().zip(&owners) {
            let id = format!("ling3.spark{}.experts.0", assignment.rank);
            let charged = solved.facts.allocations.iter().find(|a| a.id == id).context("missing expert arena")?;
            assert_eq!(charged.bytes, assignment.resident_bytes);
            assert_eq!(*owner, cuteafd_loader::families::ling3::workspace::spark_k4_workspace(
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
        use cuteafd_loader::formats::fp8_experts::Slicing;
        let snapshot = std::env::var_os("CUTEAFD_LING3_K4_SNAPSHOT").context("CUTEAFD_LING3_K4_SNAPSHOT")?;
        let input = PlanInput::open(std::path::Path::new(&snapshot))?;
        let cfg = Ling3Config::from_hf(&input.checkpoint().config)?;
        let solve = |flags: &[&str]| -> Result<_> {
            let (args, resolved) = launch(flags, 4)?;
            let mut prefix = args.engine.prefix.clone();
            prefix.resolve_entries(resolved.concurrency);
            let host = (256 * GIB, 200 * GIB);
            let settings = settings(&args, &resolved, PrefixOwners::resolve(&cfg, &resolved, &prefix, host.0)?);
            let (solved, _) = place(&cfg, &input, &settings, 4,
                budgets(&rtx6000(), &[115 * GIB; 4], host, prefix.host_cache_headroom_bytes))?;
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
        let kda = StateLayout::new(&cfg, 1, resolved.kda_state, resolved.concurrency, usize::try_from(settings.marks)?,
            resolved.decode_rows, true)?;
        let pages = usize::try_from(solved.pool_tokens / cache::PAGE_ROWS)?;
        let drafts = MtpPages::new(&cfg, resolved.record, pages, resolved.concurrency, resolved.context,
            resolved.decode_rows, Rc::clone(&stream))?;
        let step = super::super::workspace::Workspace::mtp(device, &cfg, resolved.context, resolved.decode_rows,
            usize::try_from(resolved.prefill.unit_rows * resolved.prefill.waves)?)?;
        let (_, layer) = super::super::weights::mtp_arena(&cfg, &super::super::weights::headers(input.checkpoint()), 1)?;
        let experts = Fp8ExpertTensors::read_ling3_nextn(input.checkpoint())?;
        let experts = weight_layout::layout(0, "fp8", cuteafd_loader::serving_capacity::fp8_expert_regions(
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
}
