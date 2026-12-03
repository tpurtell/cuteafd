//! Construct a complete ordinary resident pair from the selected checkpoint and
//! the exact fit. The caller's session borrows it while every owner is alive.
use super::{PairExecutor, RankExecutor, RankWeights};
use crate::families::ernie55_flash::experts;
use crate::shared::{inventory::{InventoryPhase, RuntimeInventory},
    memory::device::Device};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader::{
    families::ernie55_flash::{Ernie55FlashConfig, fit},
    placement::rtx_onboard::exl3_rank_package,
    plan::PlanInput,
};
use std::path::Path;

/// Private qualification uses an exact family-scoped WIP program role. A
/// union-role loader will need a selected-program inventory before activation;
/// do not silently charge code for unrelated families.
fn require_private_program_scope(manifest: &serde_json::Value) -> Result<()> {
    let families = manifest["families"].as_object().context("ERNIE program family inventory")?;
    ensure!(families.contains_key("ernie55f") && families.keys().all(|name|
        matches!(name.as_str(), "ernie55f" | "dense_trellis_k6" | "expert_reply")),
        "ERNIE private serving requires a family-scoped native program role");
    Ok(())
}

fn measured_request(request: &fit::FitRequest, inventory: &RuntimeInventory) -> Result<fit::FitRequest> {
    let samples = inventory.gpus.iter().map(|sample| fit::Preweight {
        total: sample.total_bytes, free: sample.free_bytes, modules: sample.module_bytes,
    }).collect();
    request.clone().record_preweight(samples)
}

/// # Safety
/// The native library, program manifest and linked packages are trusted
/// artifacts. The session must finish its borrowed GPU consumers before it
/// returns. Pair teardown drains both streams before weights are released.
pub(crate) unsafe fn with_resident_pair<T>(
    input: &PlanInput,
    request: &fit::FitRequest,
    devices: [i32; 2],
    native_library: &Path,
    program_manifest: &Path,
    session: impl FnOnce(&mut PairExecutor<'_, '_>, &fit::Fit) -> Result<T>,
) -> Result<T> {
    super::super::native::require_target_route()?;
    ensure!(devices[0] >= 0 && devices[1] >= 0 && devices[0] != devices[1]
        && request.gpu_bytes.len() == 2 && request.spark_bytes.is_empty(),
        "ERNIE ordinary resident pair requires two distinct RTX devices and resident target placement");
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(program_manifest)
        .with_context(|| format!("reading ERNIE coordinator manifest {}", program_manifest.display()))?)?;
    crate::families::ernie55_flash::programs::validate_coordinator_source(&manifest)?;
    require_private_program_scope(&manifest)?;
    let checkpoint = input.checkpoint();
    let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
    let catalog = input.expert_catalog()?;
    let inventory = fit::ExpertInventory::read(checkpoint)?;
    let package = exl3_rank_package(catalog, Some(program_manifest), 2)?;
    // SAFETY: the caller supplies trusted native artifacts and the family fixes the expert geometry.
    let library = unsafe { NativeLibrary::load_for_experts(native_library, cuteafd_core::ExpertGeometry::ERNIE55_FLASH)? };
    let devices = devices.map(|id| Device { id, library: &library });
    let programs = [
        devices[0].run(|| library.programs()?.with_manifest_value(manifest.clone()))?,
        devices[1].run(|| library.programs()?.with_manifest_value(manifest))?,
    ];
    let mut target_modules: [Option<experts::PreloadedExpertModules<'_>>; 2] = [None, None];
    let mut draft_modules: [Option<experts::PreloadedExpertModules<'_>>; 2] = [None, None];
    let measured = RuntimeInventory::measure(&library, &[devices[0].id, devices[1].id], InventoryPhase::PreWeight, |id| {
        let rank = usize::from(id == devices[1].id);
        programs[rank].load_all()?;
        target_modules[rank] = Some(experts::preload_local_modules(devices[rank], &package, request.stage_rows, 2)?);
        if request.drafter {
            draft_modules[rank] = Some(experts::preload_local_modules(devices[rank], &package, fit::DRAFT_EXPERT_ROWS, 2)?);
        }
        Ok(())
    })?;
    let request = measured_request(request, &measured)?;
    let solved = fit::solve(&cfg, input, &inventory, &request, Some(program_manifest))
        .map_err(anyhow::Error::msg)?;
    let [left, right] = solved.target_ranks.as_slice() else {
        anyhow::bail!("ERNIE resident fit must describe both target ranks");
    };
    let [expert_left, expert_right] = solved.resident_experts.as_slice() else {
        anyhow::bail!("ERNIE resident fit must describe both expert halves");
    };
    ensure!(left.cache.pages == right.cache.pages && solved.onboarded == cfg.routed_layers().len(),
        "ERNIE resident fit requires a shared logical page pool and all routed layers");
    let transport = solved.transport.context("ERNIE resident fit has no peer ownership")?;
    let rows = request.stage_rows;
    let head_rows = request.decode_rows as usize;
    let [first, second] = target_modules;
    let target_modules = [first.context("missing measured ERNIE target modules for rank 0")?,
        second.context("missing measured ERNIE target modules for rank 1")?];
    let expert_modules = experts::PreparedPairExperts::new(devices, catalog, [&package; 2], [expert_left, expert_right], target_modules)?;
    let weights = [
        RankWeights::load(devices[0], &programs[0], checkpoint, &cfg, 0, 2, rows, left.context, left.static_weights)?,
        RankWeights::load(devices[1], &programs[1], checkpoint, &cfg, 1, 2, rows, right.context, right.static_weights)?,
    ];
    let mut ranks = [
        RankExecutor::new(&weights[0], &programs[0], &cfg, left.cache, head_rows, left.workspace)?,
        RankExecutor::new(&weights[1], &programs[1], &cfg, right.cache, head_rows, right.workspace)?,
    ];
    if request.drafter {
        ensure!(solved.draft_ranks.len() == 2, "ERNIE resident draft rank count");
        for (i, rank) in ranks.iter_mut().enumerate() {
            rank.draft = Some(super::dspark::DraftLane::load(rank, &programs[i], input, &package, &solved.draft_ranks[i], draft_modules[i].take().context("missing measured ERNIE draft modules")?)?);
        }
    }
    let lanes = expert_modules.load()?;
    let mut pair = PairExecutor::new(ranks, lanes, head_rows, transport)?;
    session(&mut pair, &solved)
}

/// Compare the shared scheduler's selector with the allocating fit before it
/// publishes readiness. Pinned landing buffers are accounted on the host.
pub(crate) fn selector_ready(
    selector: &mut crate::shared::token_io::TokenSelector<'_>,
    physical: &[i32],
    planned: &[cuteafd_loader::placement::planner::Allocation],
) -> Result<()> {
    use crate::shared::memory::receipts::Inventory;
    use cuteafd_loader::placement::planner::{CoordinatorDevices, Lifetime, Location};
    ensure!(!planned.is_empty(), "ERNIE serving requires selector admission");
    selector.reserve_sampler()?;
    let mut inventory = Inventory::new(CoordinatorDevices::new(physical)?, "selector",
        Lifetime::RESIDENT, cuteafd_core::memory_layout::Category::Workspace, "ERNIE selector");
    selector.allocation_receipts(&mut inventory, "next")?;
    let mut actual = std::collections::BTreeMap::new();
    for receipt in inventory.receipts.iter().filter(|r| r.allocation.location != Location::HOST) {
        ensure!(actual.insert(receipt.allocation.id.as_str(), receipt).is_none(),
            "duplicate ERNIE selector receipt {}", receipt.allocation.id);
    }
    for owner in planned {
        let id = match owner.id.strip_prefix("selector.next.sampler.") {
            Some(key) => format!("selector.next.sampler.{}", cuteafd_core::target_sampler_receipt_key(key)
                .with_context(|| format!("unmapped ERNIE sampler owner {key}"))?),
            None => owner.id.clone(),
        };
        let receipt = actual.remove(id.as_str()).with_context(|| format!("missing ERNIE selector {id}"))?;
        ensure!(receipt.address != 0 && receipt.allocation.location == owner.location
            && receipt.allocation.bytes == owner.bytes && receipt.allocation.lifetime == owner.lifetime,
            "ERNIE selector ownership differs for {id}");
    }
    ensure!(actual.is_empty(), "unexpected ERNIE selector owners");
    Ok(())
}

pub(crate) fn serving_cache<'a>(
    library: &'a NativeLibrary, family: &super::super::cache::TargetPrefix<'a>, fit: &fit::Fit,
    args: &crate::shared::prefix::PrefixArgs, concurrency: usize,
) -> Result<cuteafd_engine::prefix::PrefixCache<crate::shared::prefix::cuda_copy::CudaCopyEngine<'a>>> {
    use cuteafd_engine::prefix::{PrefixCache, PrefixConfig, PrefixFamily};
    use cuteafd_loader::{families::ernie55_flash::execution::TargetCacheGeometry, placement::planner::Location};
    use crate::shared::prefix::cuda_copy::CudaCopyEngine;
    let layout = family.layout();
    let admitted = fit.target_ranks.first().context("missing ERNIE cache rank")?.cache;
    ensure!(fit.target_ranks.len() == family.rank_count() && fit.target_ranks.iter().all(|r|
        r.cache.pages == layout.pages && r.cache.marks == admitted.marks)
        && layout.host_geometry() == fit.host_geometry
        && fit.host_cache_enabled == (args.prefix_cache_entries > 0 && args.host_cache_bytes.enabled()),
        "ERNIE scheduler cache differs from allocating fit");
    let host = if fit.host_cache_enabled {
        let config = args.resolve_host_config(layout, usize::try_from(fit.served_context)?, concurrency)?
            .context("ERNIE host tier enabled in fit without a resolved quota")?;
        let min = u64::from(config.min_tokens).min(args.prefix_cache_min_tokens.max(1) as u64)
            .max(1).max(layout.page_rows as u64).min(fit.served_context);
        TargetCacheGeometry::validate_host_quota(fit.host_geometry, config.bytes, min)?;
        // The scheduler constructs this cache before its retained selector.
        // Already allocated target/draft/transport pins are sampled from the
        // actual ledger; charge only the exact future selector pins and the
        // deferred score-read extent again, in the one joint host admission.
        let future = fit.selector.iter().filter(|owner| owner.location == Location::PINNED)
            .map(|owner| (owner.id.as_str(), owner.bytes)).collect::<Vec<_>>();
        ensure!(!future.is_empty(), "ERNIE host admission lacks future selector pins");
        crate::shared::memory::budget::admit_host_memory(
            config.bytes, &future, args.scoring_host_bytes, args.host_cache_headroom_bytes)?;
        let copy = CudaCopyEngine::registered_retained(library, vec![], family.snapshot_owners())?;
        Some((config, copy))
    } else { None };
    let cache = PrefixCache::new(layout, PrefixConfig { entries: args.prefix_cache_entries,
        min_tokens: args.prefix_cache_min_tokens, mark_slots: admitted.marks, keep_logits: true }, host)?;
    cuteafd_bench::context::set_resolved("host-cache-bytes",
        &cache.host_config().map_or(0, |config| config.bytes).to_string());
    Ok(cache)
}

/// Execute the scheduler session with its allocating fit and rank zero current.
/// The scheduler creates its sole cache and selector through the backend hooks.
///
/// # Safety
/// The library, manifest and expert payloads must be trusted and compatible.
pub(crate) unsafe fn with_resident_backend<T>(
    input: &PlanInput, request: &fit::FitRequest, devices: [i32; 2],
    native_library: &Path, program_manifest: &Path,
    session: impl FnOnce(&super::backend::TargetBackend<'_, '_, '_>) -> Result<T>,
) -> Result<T> {
    ensure!(request.device_sampling.is_some(), "ERNIE scheduler requires selection admission");
    // SAFETY: caller supplies trusted packages. The backend and rank guard
    // drop before the executor drains and releases any device storage.
    unsafe { with_resident_pair(input, request, devices, native_library, program_manifest, |pair, fit| {
        let device = pair.ranks[0].stream.device;
        let _current = device.enter()?;
        session(&super::backend::TargetBackend::new(pair, fit))
    }) }
}

#[test]
fn resident_selector_reconciles_exact_owners_and_detects_wrong_size() -> Result<()> {
    use crate::shared::token_io::{SelectPlacement, TokenSelector};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader::placement::planner::{Lifetime, Location, serving::SelectorOwners};
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 1, 1 << 30)?;
    library.cuda_set_device(1)?;
    for rows in [1, 64] {
        for (mode, device_sampling) in [(SelectPlacement::Device, true), (SelectPlacement::Host, false)] {
            let mut selector = TokenSelector::new(&library, mode, 201216, rows)?;
            let mut planned = SelectorOwners { location: Location::coordinator(0), capacity: rows,
                vocab: 201216, device_sampling }.allocations("selector.next", Lifetime::RESIDENT)?;
            selector_ready(&mut selector, &[1, 0], &planned)?;
            planned[0].bytes += 4;
            assert!(selector_ready(&mut selector, &[1, 0], &planned).is_err());
        }
    }
    Ok(())
}

/// Run the private ordinary TP2 target on the daemon request channel. Startup
/// sizes the resident cache and selector from the same settings the loop uses.
///
/// # Safety
/// The native library and coordinator and expert packages must be trusted.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn serve_resident(
    input: &PlanInput, request: fit::FitRequest, devices: [i32; 2],
    native_library: &Path, program_manifest: &Path,
    receive: &mut tokio::sync::mpsc::Receiver<cuteafd_api::openai::NativeRequest>,
    stats: &std::sync::Mutex<serde_json::Value>, max_sequences: usize, eos: Vec<u32>,
    decode_share: crate::shared::prefill_share::DecodeShareArgs,
    prefix: crate::shared::prefix::PrefixArgs, loop_abort: crate::shared::loop_abort::LoopAbortConfig,
    select: crate::shared::token_io::SelectPlacement, initialized: impl FnOnce() -> Result<()>,
) -> Result<()> {
    unsafe { serve_target(input, request, Topology::Pair(devices), native_library, program_manifest, receive, stats,
        max_sequences, eos, crate::shared::draft::length::DraftLength::default(), false, decode_share, prefix, loop_abort, select, |_| initialized()) }
}

pub(crate) enum Topology<'p> { Pair([i32; 2]), Spark { coordinator: i32, peers: &'p [std::net::SocketAddr] } }

/// The actual scheduler startup uses the same eager contract as the CPU
/// placement adapter; testable without loading the native library.
pub(crate) fn prepare_eager_request(cfg: &Ernie55FlashConfig, view: cuteafd_loader::plan::checkpoint::CoreView, request: fit::FitRequest,
    max_sequences: usize, prefix: &mut crate::shared::prefix::PrefixArgs,
    select: crate::shared::token_io::SelectPlacement, decode_graphs: bool) -> Result<fit::FitRequest> {
    use crate::shared::{prefix::Toggle, token_io::SelectPlacement};
    ensure!(prefix.prefix_partial == Toggle::Off, "ERNIE requires exact prefix frontiers");
    ensure!(fit::serving_topology(request.gpu_bytes.len(), request.spark_bytes.len()),
        "ERNIE private serving requires 1 RTX + 2 Sparks or 2 RTX + 0 Sparks");
    prefix.resolve_entries(max_sequences);
    request.for_eager_serving(cfg, view, fit::EagerServing {
        concurrency: max_sequences as u64,
        prefix_entries: prefix.prefix_cache_entries as u64,
        prefix_mark_budget: (prefix.prefix_cache_mark_mib as u64).saturating_mul(1 << 20),
        explicit_mark_slots: None,
        host_cache_enabled: prefix.host_cache_bytes.enabled(),
        decode_graphs,
        device_sampling: matches!(select, SelectPlacement::Device),
    })
}

/// # Safety
/// Each private topology retains its native owners for the entire shared scheduler session.
pub(crate) unsafe fn serve_target(
    input: &PlanInput, request: fit::FitRequest, topology: Topology<'_>,
    native_library: &Path, program_manifest: &Path,
    receive: &mut tokio::sync::mpsc::Receiver<cuteafd_api::openai::NativeRequest>,
    stats: &std::sync::Mutex<serde_json::Value>, max_sequences: usize, eos: Vec<u32>,
    draft_length: crate::shared::draft::length::DraftLength,
    decode_graphs: bool,
    decode_share: crate::shared::prefill_share::DecodeShareArgs,
    mut prefix: crate::shared::prefix::PrefixArgs, loop_abort: crate::shared::loop_abort::LoopAbortConfig,
    select: crate::shared::token_io::SelectPlacement, initialized: impl FnOnce(&fit::Fit) -> Result<()>,
) -> Result<()> {
    use crate::shared::qwen::{Encoder, scheduler::{self, Backend}};
    use cuteafd_engine::media::{EmbeddingCache, MediaAdmission};
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let request = prepare_eager_request(&cfg, input.checkpoint().core_view(), request, max_sequences, &mut prefix, select, decode_graphs)?;
    let prefix = prefix.with_scoring(request.decode_rows as usize, request.stage_rows, cfg.vocab)?;
    match &topology {
        Topology::Pair(devices) => ensure!(request.gpu_bytes.len() == 2 && request.spark_bytes.is_empty()
            && devices[0] >= 0 && devices[1] >= 0 && devices[0] != devices[1], "ERNIE private max topology"),
        Topology::Spark { coordinator, peers } => ensure!(*coordinator >= 0
            && request.gpu_bytes.len() == 1 && request.spark_bytes.len() == 2 && peers.len() == 2 && peers[0] != peers[1],
            "ERNIE private min requires one RTX and two distinct Sparks"),
    }
    // SAFETY: the caller supplies trusted artifacts. The blocking scheduler
    // releases the selector and all request placements before pair teardown.
    let physical = match &topology { Topology::Pair(devices) => devices.to_vec(),
        Topology::Spark { coordinator, .. } => vec![*coordinator] };
    let run = |engine: &super::backend::TargetBackend<'_, '_, '_>| {
        let mut media = MediaAdmission::new(EmbeddingCache::new(0), Encoder::Off, max_sequences);
        let draft = if request.drafter { scheduler::Drafts::Neural { depth: cfg.dspark_block } } else { scheduler::Drafts::None };
        scheduler::schedule(engine, &input.checkpoint().snapshot, receive, stats, max_sequences,
            draft, draft_length, eos, decode_share, &prefix,
            loop_abort, select, &mut media, None, || {
                engine.require_live()?;
                prefix.reserve.config(engine.geometry().max_context)?;
                RuntimeInventory::measure(engine.library(), &physical, InventoryPhase::PostLoad, |_| Ok(()))?
                    .record("ernie55-private-eager-loaded", &[]);
                initialized(engine.admitted_fit())
            })
    };
    match topology {
        Topology::Pair(devices) => unsafe { with_resident_backend(input, &request, devices, native_library, program_manifest, run) },
        Topology::Spark { coordinator, peers } => unsafe {
            with_spark_target(input, &request, coordinator, peers, native_library, program_manifest, |spark, fit| {
                let device = spark.rank.stream.device;
                let _current = device.enter()?;
                run(&super::backend::TargetBackend::for_spark(spark, fit))
            })
        }
    }
}

/// # Safety
/// The caller supplies trusted private artifacts and retains the session's
/// borrowed cache and GPU consumers until each pass has drained.
pub(crate) unsafe fn with_spark_target<T>(input: &PlanInput, request: &fit::FitRequest,
    gpu: i32, peers: &[std::net::SocketAddr], native_library: &Path, program_manifest: &Path,
    session: impl FnOnce(&mut super::spark::SparkExecutor<'_, '_>, &fit::Fit) -> Result<T>) -> Result<T> {
    super::super::native::require_target_route()?;
    ensure!(gpu >= 0 && request.gpu_bytes.len() == 1 && request.spark_bytes.len() == peers.len()
        && (1..=8).contains(&peers.len()), "ERNIE eager Spark target topology");
    let manifest = serde_json::from_slice(&std::fs::read(program_manifest)?)?;
    crate::families::ernie55_flash::programs::validate_coordinator_source(&manifest)?;
    require_private_program_scope(&manifest)?;
    let checkpoint = input.checkpoint();
    let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
    let inventory = fit::ExpertInventory::read(checkpoint)?;
    let library = std::sync::Arc::new(unsafe { NativeLibrary::load_for_experts(native_library,
        cuteafd_core::ExpertGeometry::ERNIE55_FLASH)? });
    let device = Device { id: gpu, library: &library };
    let programs = device.run(|| library.programs()?.with_manifest_value(manifest))?;
    let catalog = input.expert_catalog()?;
    let package = exl3_rank_package(catalog, Some(program_manifest), 1)?;
    let mut target_modules = None;
    let mut draft_modules = None;
    let measured = RuntimeInventory::measure(&library, &[gpu], InventoryPhase::PreWeight, |_| {
        programs.load_all()?;
        // Auto onboarding needs the local producer's code before the solver can
        // charge its full physical footprint. Even if no layer is selected,
        // these measured modules stay retained for the session.
        if request.onboard != cuteafd_loader::placement::Onboard::Layers(0) {
            target_modules = Some(experts::preload_local_modules(device, &package, request.stage_rows, 1)?);
        }
        if request.drafter {
            draft_modules = Some(experts::preload_local_modules(device, &package, fit::DRAFT_EXPERT_ROWS, 1)?);
        }
        Ok(())
    })?;
    let request = measured_request(request, &measured)?;
    let solved = fit::solve(&cfg, input, &inventory, &request, Some(program_manifest)).map_err(anyhow::Error::msg)?;
    let [target] = solved.target_ranks.as_slice() else { anyhow::bail!("ERNIE Spark target rank count") };
    let remote = &solved.spark.as_ref().context("ERNIE fit requires remote experts")?.working.spark_layers;
    let link = experts::open(&library, gpu, peers, input, &solved)?;
    let weights = RankWeights::load(device, &programs, checkpoint, &cfg, 0, 1, request.stage_rows,
        target.context, target.static_weights)?;
    let mut rank = RankExecutor::new(&weights, &programs, &cfg, target.cache, request.decode_rows as usize, target.workspace)?;
    if request.drafter {
        let [admitted] = solved.draft_ranks.as_slice() else { anyhow::bail!("ERNIE Spark draft rank count") };
        rank.draft = Some(super::dspark::DraftLane::load(&rank, &programs, input, &package, admitted, draft_modules.context("missing measured ERNIE Spark draft modules")?)?);
    }
    let local = match solved.resident_experts.as_slice() {
        [] => None,
        [owner] => {
            Some(device.run(|| experts::load_resident(device, catalog, &package, owner, target_modules.take().context("missing measured ERNIE Spark target modules")?))?)
        }
        _ => anyhow::bail!("ERNIE Spark target resident expert count"),
    };
    let mut executor = super::spark::SparkExecutor::new(rank, local, link, remote)?;
    let result = session(&mut executor, &solved);
    drop(executor);
    drop(target_modules);
    result
}

#[test]
fn ernie55_flash_measures_native_preload_before_admitting_workers() {
    // Exercise the startup wiring without starting a worker or loading CUDA.
    // The shared PreWeight window owns tp2_native_initialize on the selected GPU.
    let startup = include_str!("startup.rs").split_once("pub(crate) unsafe fn with_spark_target<").unwrap().1
        .split_once("#[test]").unwrap().0;
    let mut next = startup;
    for stage in ["NativeLibrary::load_for_experts", "Device { id: gpu", "RuntimeInventory::measure",
        "&[gpu], InventoryPhase::PreWeight", "programs.load_all()", "preload_local_modules",
        "measured_request(request, &measured)", "fit::solve(", "experts::open(", "RankWeights::load("] {
        next = next.split_once(stage).unwrap_or_else(|| panic!("missing or out-of-order Spark startup step {stage}")).1;
    }
    assert_eq!(startup.matches("RuntimeInventory::measure").count(), 1);
    assert_eq!(startup.matches("measured_request(request, &measured)").count(), 1);
    let inventory = include_str!("../../../shared/inventory.rs");
    assert!(inventory.contains("if phase == InventoryPhase::PreWeight { preload_native_modules(library)?; }"));
}

#[test]
fn eager_request_matches_independent_scheduler_inputs() -> Result<()> {
    use crate::shared::{prefix::PrefixArgs, token_io::SelectPlacement};
    use clap::Parser;
    use cuteafd_loader::{
        families::ernie55_flash::kv::{KvFormats, UNIT_TOKENS},
        placement::{Onboard, PoolFacts, planner::Context},
        plan::testing::SimCluster,
        serving_capacity::prefill_waves::{prefill_shape, PrefillOverrides},
    };
    #[derive(Parser)]
    struct Args { #[command(flatten)] prefix: PrefixArgs }
    let cfg = Ernie55FlashConfig::from_hf(&serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"), "/../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json")))? )?;
    // Retained host off, automatic and fixed; the planner and the scheduler
    // resolve the same two staging marks and keep automatic placement.
    for ((gpus, sparks, drafter, decode_rows, unit_rows, waves, entries, mark_mib), host) in [
        (1, 2, false, 16, 1024, 1, 7, 768),
        (1, 2, true, 32, 128, 1, 5, 512),
        (2, 0, false, 32, 2048, 1, 3, 1024),
        (2, 0, true, 16, 64, 1, 9, 2048),
        (1, 2, true, 64, 1024, 1, 5, 512),
        (2, 0, true, 64, 2752, 1, 3, 1024),
        // The shared depth on min, with and without the drafter.
        (1, 2, true, 64, 2752, 3, 5, 512),
        (1, 2, false, 64, 2752, 3, 5, 512),
    ].into_iter().flat_map(|row| ["0", "auto", "4GiB"].map(|host| (row, host))) {
        let mut prefix = Args::try_parse_from(["test", "--host-cache-bytes", host, "--prefix-partial", "off",
            "--prefix-cache-entries", &entries.to_string(), "--prefix-cache-mark-mib", &mark_mib.to_string()])?.prefix;
        let mut options = SimCluster::rtx_pro(gpus, sparks).host_gib(256, 256).plan_options();
        let layout = options.layout.as_mut().unwrap();
        layout.rtx_bytes = vec![96 << 30; gpus];
        layout.spark_bytes = 115 << 30;
        layout.spark_rank_bytes = vec![115 << 30; sparks];
        layout.host_cache_bytes = match host { "0" => Some(0), "4GiB" => Some(4 << 30), _ => None };
        layout.decode_graphs = false;
        layout.native_mtp_layers = if drafter { cfg.dspark_stages() } else { 0 };
        layout.concurrency = 8;
        layout.mimo_prefix_entries = entries;
        layout.mimo_prefix_mark_bytes = mark_mib << 20;
        layout.context_tokens = 32768;
        layout.pool_tokens = Some(2 << 20);
        layout.target_pool_tokens = Some(3 << 20);
        let prefill = prefill_shape(sparks, fit::serving_prefill_limits(drafter, sparks), PrefillOverrides {
            unit_rows: Some(unit_rows), waves: Some(waves), ..Default::default()
        })?;
        let mut pool = PoolFacts::new(Context::resolve(cfg.max_position, Some(32768)), Some(2 << 20), UNIT_TOKENS);
        pool.target = Some(3 << 20);
        let raw = fit::FitRequest { gpu_bytes: vec![96 << 30; gpus], spark_bytes: vec![115 << 30; sparks],
            drafter, formats: KvFormats::DEFAULT, pool, onboard: Onboard::Auto, decode_rows,
            device_sampling: None, prefill_waves: waves, stage_rows: unit_rows as usize,
            prefix_mark_slots: 0, host_cache_enabled: false, reserve: cuteafd_loader::placement::reserve::gpu_item("ernie55_flash"), preweight: None, graph_reserve: vec![] };
        let mut wider = raw.clone();
        wider.spark_bytes = vec![115 << 30; 4];
        assert!(prepare_eager_request(&cfg, cuteafd_loader::plan::checkpoint::CoreView::K8Compact, wider, 8, &mut prefix.clone(), SelectPlacement::Device, false).is_err());
        assert!(prepare_eager_request(&cfg, cuteafd_loader::plan::checkpoint::CoreView::K8Compact, raw.clone(), 8, &mut prefix.clone(), SelectPlacement::Device, true).is_err());
        assert!(prepare_eager_request(&cfg, cuteafd_loader::plan::checkpoint::CoreView::K8Compact, raw.clone(), 8, &mut prefix.clone(), SelectPlacement::Host, false).is_err());
        let mut partial = prefix.clone();
        partial.prefix_partial = crate::shared::prefix::Toggle::On;
        assert!(prepare_eager_request(&cfg, cuteafd_loader::plan::checkpoint::CoreView::K8Compact, raw.clone(), 8, &mut partial, SelectPlacement::Device, false).is_err());
        let measured = vec![fit::Preweight { total: 96 << 30, free: 95 << 30, modules: 64 << 20 }; gpus];
        let planner = fit::eager_request_from_layout(&cfg, cuteafd_loader::plan::checkpoint::CoreView::K8Compact, layout, sparks, decode_rows, prefill, KvFormats::DEFAULT)?
            .record_preweight(measured.clone())?;
        let scheduler = prepare_eager_request(&cfg, cuteafd_loader::plan::checkpoint::CoreView::K8Compact, raw, 8, &mut prefix, SelectPlacement::Device, false)?
            .record_preweight(measured)?;
        // Both are independently constructed from the user-facing settings,
        // including non-default rows, marks and fixed CPU-only budget fixtures.
        assert_eq!(format!("{planner:?}"), format!("{scheduler:?}"));
        assert_eq!(scheduler.host_cache_enabled, host != "0");
        if scheduler.host_cache_enabled {
            assert_eq!(scheduler.prefix_mark_slots as u64, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS);
        }
    }
    Ok(())
}
