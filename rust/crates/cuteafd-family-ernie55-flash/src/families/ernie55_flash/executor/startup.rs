//! Construct a complete ordinary resident pair from the selected checkpoint and
//! the exact fit. The caller's session borrows it while every owner is alive.
use super::{PairExecutor, RankExecutor, RankWeights};
use crate::families::ernie55_flash::{attribution::{Site, StartupAttribution}, experts};
use crate::shared::{inventory::{InventoryPhase, RuntimeInventory},
    memory::device::Device, prefill_packing::PackingMode};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_ernie55_flash::{families::ernie55_flash::Ernie55FlashConfig, families::ernie55_flash::fit};
use cuteafd_loader_placement::placement::rtx_onboard::exl3_rank_package;
use cuteafd_loader_plan::plan::PlanInput;
use std::path::Path;

fn measured_request(request: &fit::FitRequest, inventory: &RuntimeInventory) -> Result<fit::FitRequest> {
    let samples = inventory.gpus.iter().map(|sample| fit::Preweight {
        total: sample.total_bytes, free: sample.free_bytes, modules: sample.module_bytes,
    }).collect();
    request.clone().record_preweight(samples)
}

use crate::shared::prefix::cuda_copy::StagedChunks;

pub struct StartupOwners {
    pub preweight: cuteafd_ffi::memory_ledger::Snapshot,
    pub slabs: Option<StagedChunks>,
    pub diagnostics: StartupAttribution,
}

/// Every candidate comes from the shared solver. Only the prefix backings are
/// staged here; target, expert and transport allocations follow the final fit.
fn admitting_fit(
    cfg: &Ernie55FlashConfig, input: &PlanInput, experts: &fit::ExpertInventory,
    request: &mut fit::FitRequest, manifest: &Path, library: &std::sync::Arc<NativeLibrary>, devices: &[i32],
    prefix: Option<&crate::shared::prefix::PrefixArgs>,
) -> Result<(fit::Fit, Option<StagedChunks>)> {
    let solve = |request: &fit::FitRequest| fit::solve(cfg, input, experts, request, Some(manifest)).map_err(anyhow::Error::msg);
    let Some(prefix) = prefix.filter(|_| request.host_cache_enabled) else { return Ok((solve(request)?, None)); };
    request.host_mapping = fit::HostMapping::for_staging();
    let mut selected = solve(request)?;
    if selected.host_cache_bytes == 0 {
        return Ok((selected, None));
    }
    let mut staged = StagedChunks::new(library.clone(), devices)?;
    let mut costs = Vec::new();
    let mut inspected = std::collections::BTreeSet::new();
    loop {
        let chunk = selected.host_geometry.chunk_bytes().min(selected.host_cache_bytes);
        ensure!(chunk > 0, "empty retained prefix geometry for staged admission");
        let count = selected.host_cache_bytes / chunk;
        let payload = chunk * count;
        let shape = (usize::try_from(chunk)?, usize::try_from(count)?);
        let complete = staged.matches(shape.0, shape.1);
        staged.retain_compatible(shape.0, shape.1)?;
        let owners = selected.pinned_owners();
        let future = owners.iter().map(|(name, bytes)| (name.as_str(), *bytes)).collect::<Vec<_>>();
        let available = crate::shared::memory::budget::retained_host_capacity(
            staged.bytes(), &future, prefix.scoring_host_bytes, prefix.host_cache_headroom_bytes)?;
        if payload > available {
            request.host_mapping.limit_host_payload(available)?;
            selected = solve(request)?;
            continue;
        }
        if complete {
            ensure!(selected.measured_host_mapping.as_ref() == Some(&costs), "shared fit omitted the live host mapping");
            staged.seal(&costs)?;
            return Ok((selected, Some(staged)));
        }
        for (extent, sample) in staged.fill(shape.1)? {
            if extent == payload { costs.clone_from(&sample); }
            request.host_mapping.record(extent, sample)?;
        }
        request.host_mapping.hold(staged.bytes())?;
        ensure!(inspected.insert((payload, costs.clone())), "prefix mapping costs did not converge for {payload} staged bytes");
        selected = solve(request)?;
    }
}

/// Hash only the two selected artifacts, not paths, arbitrary launch
/// arguments, or environment. Provenance is diagnostic: a failed hash is
/// explicitly unknown and must not change an otherwise admitted launch.
fn artifact_hash(path: &Path, kind: &'static str) -> Option<String> {
    use sha2::{Digest, Sha256};
    let read = || -> Result<String> {
        let mut file = std::fs::File::open(path)?;
        let mut digest = Sha256::new();
        std::io::copy(&mut file, &mut digest)?;
        Ok(format!("{:x}", digest.finalize()))
    };
    match read() {
        Ok(hash) => Some(hash),
        Err(error) => {
            tracing::warn!(artifact = kind, %error, "ERNIE memory reconciliation artifact hash unavailable");
            None
        }
    }
}

/// Publish the one allocating fit, after measured preweight/refit, before
/// constructing resident arenas or admitting remote workers. Ready and First
/// are sampled by the existing shared hooks, never by a family-local sampler.
fn publish_allocating_fit(fit: &fit::Fit, request: &fit::FitRequest, measured: &RuntimeInventory,
    view: cuteafd_loader_placement::plan::checkpoint::CoreView, library: &NativeLibrary, manifest: &Path) {
    use serde_json::json;
    use cuteafd_core::memory_policy::MemoryPolicy;
    let spark_world = fit.spark.as_ref().map_or(0, |spark| spark.working.spark_ranks);
    let onboard_layers: Vec<_> = (0..fit.target_ranks.len()).map(|rank| fit.resident_experts.get(rank)
        .map(|owner| owner.layers.as_slice()).unwrap_or(&[])).collect();
    let prefill = json!({"rows": request.stage_rows, "waves": request.prefill_waves,
        "basis": "admitted ordinary unit capacity"});
    let target_shapes: Vec<_> = fit.target_ranks.iter().enumerate().map(|(rank, target)| json!({
        "rank": rank, "pages": target.cache.pages, "state_slots": target.cache.slots,
        "mark_slots": target.cache.marks, "ordinary_slots": target.workspace.ordinary_slots,
        "owned_mla_layers": target.cache.kv.owned_mla_layers,
        "hca_layers": target.cache.kv.hca_layers, "dspark_stages": target.cache.kv.dspark_stages,
    })).collect();
    let provenance = json!({
        "schema_version": 1, "family": "ernie55_flash",
        "source_commit": cuteafd_core::build_identity().commit(), "source_dirty": cuteafd_core::build_identity().dirty(),
        "toolchain": crate::shared::BUILD_TOOLCHAIN,
        "native_sha256": artifact_hash(library.loaded_path(), "native"),
        "programs_sha256": artifact_hash(manifest, "PROGRAMS manifest"),
        "layout": format!("{}; {} RTX + {spark_world} Sparks; {} dSpark ranks",
            view.name(), fit.target_ranks.len(), fit.draft_ranks.len()),
        "devices": measured.gpus, "device_sample_phase": "after native preload before weight allocation",
        "spark_world": spark_world, "onboard_layers": onboard_layers,
        "spark_layers": fit.spark.as_ref().map(|spark| &spark.working.spark_layers),
        "spark_executions": fit.spark.as_ref().map(|spark| &spark.executions),
        "draft_world": fit.draft_ranks.len(), "draft_whole_outer": fit.draft_ranks.first().map(|draft| draft.whole_outer),
        "prefill": prefill, "decode_rows": request.decode_rows, "target_shapes": target_shapes,
        "pool_tokens": fit.pool_tokens, "context_tokens": fit.served_context,
        "host_cache_bytes": fit.host_cache_bytes, "mla_kv_cache": request.formats.mla.label(),
        "draft_kv_cache": request.formats.draft.label(),
        "graph_basis": "admitted per-rank lazy executable budgets",
        "graph_reserve": fit.graph_reserve, "selected_programs": fit.programs,
    });
    let mut inputs = crate::shared::memory_report::allocating_layout_inputs(&fit.devices,
        provenance, &MemoryPolicy::current());
    inputs["family"] = json!("ernie55_flash");
    inputs["context_tokens"] = json!(fit.served_context);
    inputs["pool_tokens"] = json!(fit.pool_tokens);
    inputs["kv_geometry"] = json!({"pages": fit.target_ranks.first().map(|rank| rank.cache.pages),
        "tokens_per_page": fit.host_geometry.unit_rows, "capacity_tokens": fit.pool_tokens,
        "status": "admitted allocating fit geometry; live occupancy not captured"});
    cuteafd_ffi::memory_ledger::fault::set_inputs(inputs);
}

/// Graph capture state the ERNIE graph banks attach with: decode graphs are on
/// exactly when the fit admitted a per-rank reserve, and an all-zero reserve
/// runs decode eagerly, so `--decode-graph-buckets on` fails closed on it.
fn decode_graph_state(request: &fit::FitRequest) -> crate::shared::decode_graph::DecodeGraphState {
    crate::shared::decode_graph::DecodeGraphState::effective(
        !request.graph_reserve.is_empty(), request.graph_reserve.iter().copied())
}

/// # Safety
/// The native library, program manifest and linked packages are trusted
/// artifacts. The session must finish its borrowed GPU consumers before it
/// returns. Pair teardown drains both streams before weights are released.
pub unsafe fn with_resident_pair<T>(
    input: &PlanInput,
    request: &fit::FitRequest,
    devices: [i32; 2],
    peers: &[std::net::SocketAddr],
    native_library: &Path,
    program_manifest: &Path,
    prefix: Option<&crate::shared::prefix::PrefixArgs>,
    bucket_mode: crate::shared::decode_graph::DecodeGraphBuckets,
    session: impl FnOnce(&mut PairExecutor<'_, '_>, &fit::Fit, StartupOwners) -> Result<T>,
) -> Result<T> {
    super::super::native::require_target_route()?;
    ensure!(devices[0] >= 0 && devices[1] >= 0 && devices[0] != devices[1]
        && request.gpu_bytes.len() == 2 && request.spark_bytes.len() == peers.len(),
        "ERNIE ordinary pair requires two distinct RTX devices and admitted Spark peers");
    let checkpoint = input.checkpoint();
    let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
    let active = cuteafd_loader_ernie55_flash::families::ernie55_flash::programs::active_programs(&cfg, input, request, Some(program_manifest))?;
    let catalog = input.expert_catalog()?;
    let inventory = fit::ExpertInventory::read(checkpoint)?;
    let package = exl3_rank_package(catalog, Some(program_manifest), 2)?;
    let draft_package = request.drafter.then(|| exl3_rank_package(catalog, Some(program_manifest), request.draft_world())).transpose()?;
    // SAFETY: the caller supplies trusted native artifacts and the family fixes the expert geometry.
    let library = std::sync::Arc::new(unsafe { NativeLibrary::load_for_experts(native_library, cuteafd_core::ExpertGeometry::ERNIE55_FLASH)? });
    if request.drafter { library.require_ernie_draft_ring(request.formats.draft)?; }
    let devices = devices.map(|id| Device { id, library: &library });
    let programs = [
        devices[0].run(|| library.programs()?.with_selected_manifest_value((*active.manifest).clone(), &active.ranks[0].names))?,
        devices[1].run(|| library.programs()?.with_selected_manifest_value((*active.manifest).clone(), &active.ranks[1].names))?,
    ];
    let mut target_modules: [Option<experts::PreloadedExpertModules<'_>>; 2] = [None, None];
    let mut draft_modules: [Option<experts::PreloadedExpertModules<'_>>; 2] = [None, None];
    let (measured, initialized) = RuntimeInventory::measure_preweight_initialized(&library, &[devices[0].id, devices[1].id], |id| {
        let rank = usize::from(id == devices[1].id);
        let (loaded, skipped) = programs[rank].load_matching(|name| active.ranks[rank].names.iter().any(|n| n == name))?;
        ensure!(loaded == active.ranks[rank].names.len() && skipped == 0, "ERNIE active rank {rank} preload inventory differs");
        if request.spark_bytes.is_empty() || request.onboard != cuteafd_loader_placement::placement::Onboard::Layers(0) {
            target_modules[rank] = Some(experts::preload_local_modules(devices[rank], &package, request.stage_rows, 2)?);
        }
        if rank < request.draft_world() {
            draft_modules[rank] = Some(experts::preload_local_modules(devices[rank],
                draft_package.as_ref().context("missing ERNIE draft package")?, fit::DRAFT_EXPERT_ROWS, request.draft_world())?);
        }
        Ok(())
    })?;
    let diagnostics = StartupAttribution::from_env(initialized);
    let preweight = cuteafd_ffi::memory_ledger::snapshot();
    diagnostics.preweight(&measured, &preweight);
    let mut request = measured_request(request, &measured)?;
    // The live prefix map is already measured per pin/free by StagedChunks.
    // This outer window observes the entire admission, never adds a charge.
    let (solved, slabs) = diagnostics.observe(&devices.map(|device| device.id), Site::RetainedSlabAdmission, ||
        admitting_fit(&cfg, input, &inventory, &mut request, program_manifest, &library, &devices.map(|device| device.id), prefix))?;
    ensure!(solved.programs == active.ranks, "ERNIE rank program admission differs from measured preload");
    if request.device_sampling.is_some() {
        publish_allocating_fit(&solved, &request, &measured, checkpoint.core_view(), &library, program_manifest);
    }
    let [left, right] = solved.target_ranks.as_slice() else {
        anyhow::bail!("ERNIE resident fit must describe both target ranks");
    };
    ensure!(left.cache.pages == right.cache.pages, "ERNIE pair requires a shared logical page pool");
    let transport = solved.transport.context("ERNIE pair fit has no peer ownership")?;
    let rows = request.stage_rows;
    let head_rows = request.decode_rows as usize;
    let expert_modules = match solved.resident_experts.as_slice() {
        [] => None,
        [expert_left, expert_right] => {
            let [first, second] = &mut target_modules;
            let modules = [first.take().context("missing measured ERNIE target modules for rank 0")?,
                second.take().context("missing measured ERNIE target modules for rank 1")?];
            Some(experts::PreparedPairExperts::new(devices, catalog, [&package; 2], [expert_left, expert_right], modules)?)
        },
        _ => anyhow::bail!("ERNIE pair resident expert owner count"),
    };
    // Rank zero is the only local Spark client. Do not open any transport
    // when auto chooses an entirely resident target.
    let physical = devices.map(|d| d.id);
    let remote = diagnostics.observe(&physical, Site::SparkTransport, ||
        solved.spark.as_ref().map(|spark| -> Result<_> {
            let link = experts::open(&library, devices[0].id, peers, input, &solved)?;
            super::pair_remote::PairRemote::new(link, spark.working.spark_layers.clone())
        }).transpose())?;
    let weights = [
        diagnostics.observe(&physical, Site::TargetWeights { rank: 0 }, ||
            RankWeights::load(devices[0], &programs[0], checkpoint, &cfg, 0, 2, rows, head_rows, left.context, left.static_weights, request.attention, request.target_prefill))?,
        diagnostics.observe(&physical, Site::TargetWeights { rank: 1 }, ||
            RankWeights::load(devices[1], &programs[1], checkpoint, &cfg, 1, 2, rows, head_rows, right.context, right.static_weights, request.attention, request.target_prefill))?,
    ];
    let mut ranks = [
        diagnostics.observe(&physical, Site::TargetExecution { rank: 0 }, ||
            RankExecutor::new(&weights[0], &programs[0], &cfg, left.cache, head_rows, left.workspace, &diagnostics))?,
        diagnostics.observe(&physical, Site::TargetExecution { rank: 1 }, ||
            RankExecutor::new(&weights[1], &programs[1], &cfg, right.cache, head_rows, right.workspace, &diagnostics))?,
    ];
    let context_split = request.attention == cuteafd_loader_placement::placement::AttentionPlacement::Context;
    let resolved = [0, 1].map(|i| ranks[i].resolve_decode_buckets(&programs[i], bucket_mode,
        decode_graph_state(&request), context_split));
    let [left, right] = resolved;
    let (left_live, left_decision) = left?;
    let (right_live, right_decision) = right?;
    let live = pair_live_buckets(bucket_mode, [left_live, right_live])?;
    for (i, rank) in ranks.iter().enumerate() {
        rank.apply_decode_buckets(&programs[i], live.clone())?;
    }
    // Report the joint decision only after the existing pair policy has
    // accepted and applied the same ladder on both ranks.
    let decision = crate::shared::decode_graph::BucketResolution::paired(left_decision, right_decision);
    crate::shared::decode_graph::publish_bucket_resolution(decision);
    // Under ContextSplit each rank seals and writes both parity banks of the layers it owns.
    if context_split {
        for rank in 0..2 { ranks[rank].bind_split_bms(&programs[rank], &ranks[1 - rank])?; }
    }
    if request.drafter {
        ensure!(solved.draft_ranks.len() == request.draft_world() && solved.deferred_ranks.len() == 2,
            "ERNIE pair draft and deferred target ownership");
        for (i, rank) in ranks.iter_mut().enumerate() {
            diagnostics.observe(&physical, Site::DraftExecution { rank: i }, || {
                rank.deferred = Some(std::cell::RefCell::new(super::super::deferred::DeferredHca::new(
                    rank.stream.clone(), i, rank.cfg, head_rows, &solved.deferred_ranks[i])?));
                if let Some(admitted) = solved.draft_ranks.get(i) {
                    rank.draft = Some(super::dspark::DraftLane::load(rank, &programs[i], input,
                        draft_package.as_ref().context("missing ERNIE draft package")?, admitted,
                        draft_modules[i].take().context("missing measured ERNIE draft modules")?, &diagnostics)?);
                    rank.configure_draft_graphs()?;
                }
                Ok(())
            })?;
        }
    }
    let lanes = diagnostics.observe(&physical, Site::ResidentExperts, ||
        expert_modules.map(|modules| modules.load()).transpose())?;
    let mut pair = diagnostics.observe(&physical, Site::PairPeerExchange, ||
        PairExecutor::new(ranks, lanes, remote, head_rows, transport))?;
    for warning in &solved.decode_warnings { warning.emit(); }
    session(&mut pair, &solved, StartupOwners { preweight, slabs, diagnostics })
}

/// Compare the shared scheduler's selector with the allocating fit before it
/// publishes readiness. Pinned landing buffers are accounted on the host.
pub fn selector_ready(
    selector: &mut crate::shared::token_io::TokenSelector<'_>,
    physical: &[i32],
    planned: &[cuteafd_loader_placement::placement::planner::Allocation],
) -> Result<()> {
    use crate::shared::memory::receipts::Inventory;
    use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Lifetime, placement::planner::Location};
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

/// Ready-side physical reconciliation, after retained host and selector
/// owners are constructed but before graph growth. Independent tails here are
/// calculated from the actual ledger requests, not measured driver deltas.
pub fn physical_ready_receipt(fit: &fit::Fit, physical: &[i32],
    selected: Option<(cuteafd_loader_placement::placement::SparkIntakeMode, bool)>,
    preweight: &cuteafd_ffi::memory_ledger::Snapshot) -> Result<()> {
    use cuteafd_ffi::memory_ledger::{self, MeasuredOwner, Snapshot, Space};
    use cuteafd_loader_placement::placement::planner::independent_backing_slack;
    let snapshot = memory_ledger::snapshot();
    let independent = |receipt: &Snapshot, device| -> u64 {
        receipt.granularity.get(&(Space::Device, device)).map_or(0, |g|
            (g.tail - ((g.small_bytes.div_ceil(2 << 20) * (2 << 20)) - g.small_bytes)) as u64)
    };
    let link = (|| -> Result<_> {
        match (&fit.spark, selected) {
            (None, None) => Ok(Vec::new()),
            (Some(spark), Some((mode, pinned))) => Ok(fit::link_backings(spark.link()?.selected(mode, pinned)?)),
            _ => anyhow::bail!("ERNIE Ready Spark candidate unavailable"),
        }
    })();
    let link = match link {
        Ok(owners) => owners,
        Err(error) => {
            tracing::warn!(%error, ?selected, "ERNIE Ready physical receipt incomplete");
            if fit.measured_host_mapping.is_some() { return Err(error); }
            return Ok(());
        }
    };
    let host_chunk = fit.host_geometry.chunk_bytes().min(fit.host_cache_bytes).max(1);
    let chunks = (fit.host_cache_bytes / host_chunk) as usize;
    let mapping_owner = MeasuredOwner::PinnedHostMapping { chunks };
    for (rank, &device) in physical.iter().enumerate() {
        let Some(backings) = fit.physical_backings.get(rank) else {
            ensure!(fit.measured_host_mapping.is_none(), "ERNIE Ready physical inventory lacks rank {rank}");
            tracing::warn!(rank, device, "ERNIE Ready physical inventory lacks rank");
            continue;
        };
        let backings = backings.iter().chain(link.iter().filter(|_| rank == 0));
        let named_tails = backings.map(|backing| Ok((backing.backing.as_str(),
            independent_backing_slack(backing.requests.iter().copied())?)))
            .collect::<Result<Vec<_>>>();
        let named_tails = match named_tails {
            Ok(tails) => tails,
            Err(error) => {
                if fit.measured_host_mapping.is_some() { return Err(error); }
                tracing::warn!(rank, device, %error, "ERNIE Ready physical tail calculation failed");
                continue;
            }
        };
        let expected_tail: u64 = named_tails.iter().map(|(_, bytes)| *bytes).sum();
        let actual_tail = i128::from(independent(&snapshot, device)) - i128::from(independent(preweight, device));
        let expected_map = fit.devices[rank].items.iter().filter(|item|
            item.group == "retained host mapping page tables").map(|item| item.bytes).sum::<u64>();
        let observed_mapping = |s: &Snapshot| s.unclaimed.get(&(Space::Device, device))
            .and_then(|owners| owners.get(&mapping_owner).copied());
        let actual_map = if chunks == 0 { Some(0) } else {
            observed_mapping(&snapshot).map(|bytes| bytes as i128 - observed_mapping(preweight).unwrap_or(0) as i128)
        };
        let actual_map = actual_map.or_else(|| {
            (fit.measured_host_mapping.as_ref().and_then(|costs| costs.get(rank)) == Some(&0)).then_some(0)
        });
        if fit.measured_host_mapping.is_some() {
            ensure!(actual_map == Some(i128::from(expected_map)),
                "live retained prefix mapping differs on device {device}: admitted {expected_map}, ledger {actual_map:?}");
        }
        if i128::from(expected_tail) != actual_tail || actual_map != Some(i128::from(expected_map)) {
            tracing::warn!(rank, device, ?selected, chunks, expected_tail, actual_tail,
                expected_map, ?actual_map, ?named_tails,
                "ERNIE Ready physical receipt differs (mapping is measured; independent tails are ledger-derived)");
        } else {
            tracing::info!(rank, device, ?selected, chunks, expected_tail, actual_tail, expected_map, ?actual_map,
                "ERNIE Ready physical receipt matches");
        }
    }
    Ok(())
}

pub fn serving_cache<'a>(
    library: &'a NativeLibrary, family: &super::super::cache::TargetPrefix<'a>, fit: &fit::Fit,
    args: &crate::shared::prefix::PrefixArgs, concurrency: usize, slabs: Option<StagedChunks>,
) -> Result<cuteafd_engine::prefix::PrefixCache<crate::shared::prefix::HostCopyEngine<'a>>> {
    use cuteafd_engine::prefix::{PrefixCache, PrefixConfig, PrefixFamily};
    use cuteafd_loader_ernie55_flash::families::ernie55_flash::execution::TargetCacheGeometry;
    use cuteafd_loader_placement::placement::planner::Location;
    use crate::shared::prefix::HostCopyEngine;
    let layout = family.layout();
    let admitted = fit.target_ranks.first().context("missing ERNIE cache rank")?.cache;
    let explicit_nonzero = matches!(
        args.host_cache_bytes,
        crate::shared::prefix::HostBudget::Bytes(bytes) if bytes > 0
    );
    ensure!(fit.target_ranks.len() == family.rank_count() && fit.target_ranks.iter().all(|r|
        r.cache.pages == layout.pages && r.cache.marks == admitted.marks)
        && layout.host_geometry() == fit.host_geometry
        && fit.host_cache_enabled == (fit.host_cache_bytes > 0)
        && (!fit.host_cache_enabled || (args.prefix_cache_entries > 0 && args.host_cache_bytes.enabled()))
        && (!explicit_nonzero || args.prefix_cache_entries == 0 || fit.host_cache_enabled),
        "ERNIE scheduler cache differs from allocating fit");
    ensure!(slabs.is_some() == fit.measured_host_mapping.is_some(), "missing or unexpected live prefix slabs");
    let host = if fit.host_cache_enabled {
        let config = args.host_config_for(layout, usize::try_from(fit.served_context)?, fit.host_cache_bytes)?;
        tracing::info!(resolved_bytes = config.bytes, chunk_bytes = config.chunk_bytes,
            served_context = fit.served_context, "retained-prefix host quota from allocating fit");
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
        let mut copy = HostCopyEngine::registered_retained(library, vec![], family.snapshot_owners())?;
        let additional = if let Some(staged) = slabs { copy.adopt(staged)?; 0 } else { config.bytes };
        crate::shared::memory::budget::admit_host_memory(
            additional, &future, args.scoring_host_bytes, args.host_cache_headroom_bytes)?;
        Some((config, copy))
    } else { None };
    let cache = PrefixCache::new(layout, PrefixConfig { entries: args.table_entries(&layout, admitted.marks),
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
pub unsafe fn with_resident_backend<T>(
    input: &PlanInput, request: &fit::FitRequest, devices: [i32; 2], peers: &[std::net::SocketAddr],
    native_library: &Path, program_manifest: &Path, prefix: &crate::shared::prefix::PrefixArgs,
    bucket_mode: crate::shared::decode_graph::DecodeGraphBuckets,
    packing: PackingMode,
    session: impl FnOnce(&super::backend::TargetBackend<'_, '_, '_>) -> Result<T>,
) -> Result<T> {
    ensure!(request.device_sampling.is_some(), "ERNIE scheduler requires selection admission");
    // SAFETY: caller supplies trusted packages. The backend and rank guard
    // drop before the executor drains and releases any device storage.
    unsafe { with_resident_pair(input, request, devices, peers, native_library, program_manifest, Some(prefix), bucket_mode, |pair, fit, preweight| {
        let device = pair.ranks[0].stream.device;
        let _current = device.enter()?;
        session(&super::backend::TargetBackend::new(pair, fit, preweight, packing))
    }) }
}

/// One bucket mode for a TP2 pair: both ranks step on the same ladder in the same
/// live mode. `auto` goes live only when both ranks resolve live (otherwise both keep
/// the padded ladder, as `off` starts); `on` already failed closed on either rank, so a
/// disagreement there is an invariant error.
fn pair_live_buckets(mode: crate::shared::decode_graph::DecodeGraphBuckets,
    [left, right]: [Option<Vec<usize>>; 2]) -> Result<Option<Vec<usize>>> {
    match (left, right) {
        (Some(left), Some(right)) => {
            ensure!(left == right, "ERNIE pair live ladders differ: {left:?} vs {right:?}");
            Ok(Some(left))
        }
        (None, None) => Ok(None),
        (left, _) => {
            ensure!(mode == crate::shared::decode_graph::DecodeGraphBuckets::Auto,
                "ERNIE pair ranks resolved different live-row modes under {mode:?}");
            tracing::warn!(left_live = left.is_some(), "ERNIE auto buckets: one pair rank cannot go live; both keep the padded ladder");
            Ok(None)
        }
    }
}

#[test]
fn pair_bucket_resolution_matches_applied_ladder() -> Result<()> {
    use crate::shared::decode_graph::{BucketReason as R, BucketResolution, DecodeGraphBuckets::Auto, DecodeGraphState};
    use super::super::graphs::resolve_live_bucket_decision;
    let edges = [8, 16, 32, 48];
    let probe = |graphs, missing| resolve_live_bucket_decision(Auto, graphs, false, 64, &edges, true,
        |_| if missing { vec!["rank-twin".into()] } else { Vec::new() });
    for (left, right, reason, owners) in [
        (probe(DecodeGraphState::Captured, false)?, probe(DecodeGraphState::Captured, false)?,
            R::Qualified, [R::Qualified, R::Qualified]),
        (probe(DecodeGraphState::Captured, false)?, probe(DecodeGraphState::Captured, true)?,
            R::MissingLiveExports, [R::Qualified, R::MissingLiveExports]),
        (probe(DecodeGraphState::NoReserve, false)?, probe(DecodeGraphState::Captured, false)?,
            R::ZeroReserve, [R::ZeroReserve, R::Qualified]),
        (probe(DecodeGraphState::NoReserve, false)?, probe(DecodeGraphState::Captured, true)?,
            R::OwnersIneligible, [R::ZeroReserve, R::MissingLiveExports]),
    ] {
        let (left_ladder, left_decision) = left;
        let (right_ladder, right_decision) = right;
        let actual = pair_live_buckets(Auto, [left_ladder, right_ladder])?;
        let decision = BucketResolution::paired(left_decision, right_decision);
        assert_eq!(decision.active(), actual.is_some());
        let json = serde_json::to_value(decision)?;
        assert_eq!(json["reason"], serde_json::to_value(reason)?);
        assert_eq!(json["owner_reasons"], serde_json::to_value(owners)?);
    }
    Ok(())
}

#[test]
fn pair_live_buckets_go_live_only_together() {
    use crate::shared::decode_graph::DecodeGraphBuckets::{Auto, On};
    let ladder = vec![1, 4, 8, 16, 32, 48, 64];
    assert_eq!(pair_live_buckets(Auto, [Some(ladder.clone()), Some(ladder.clone())]).unwrap(), Some(ladder.clone()));
    assert_eq!(pair_live_buckets(Auto, [None, None]).unwrap(), None);
    // Auto never fails where off starts: one rank short of a twin keeps both padded.
    assert_eq!(pair_live_buckets(Auto, [Some(ladder.clone()), None]).unwrap(), None);
    assert_eq!(pair_live_buckets(Auto, [None, Some(ladder.clone())]).unwrap(), None);
    assert!(pair_live_buckets(On, [Some(ladder.clone()), None]).is_err());
    assert!(pair_live_buckets(Auto, [Some(ladder), Some(vec![1, 4, 8])]).is_err());
}

#[test]
fn resident_selector_reconciles_exact_owners_and_detects_wrong_size() -> Result<()> {
    use crate::shared::token_io::{SelectPlacement, TokenSelector};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_placement::{placement::planner::Lifetime, placement::planner::Location, placement::planner::serving::SelectorOwners};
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
pub unsafe fn serve_resident(
    input: &PlanInput, request: fit::FitRequest, devices: [i32; 2],
    native_library: &Path, program_manifest: &Path,
    receive: &mut tokio::sync::mpsc::Receiver<cuteafd_api::openai::NativeRequest>,
    stats: &std::sync::Mutex<serde_json::Value>, max_sequences: usize, eos: Vec<u32>,
    decode_share: crate::shared::prefill_share::DecodeShareArgs,
    prefix: crate::shared::prefix::PrefixArgs, loop_abort: crate::shared::loop_abort::LoopAbortConfig,
    select: crate::shared::token_io::SelectPlacement, initialized: impl FnOnce() -> Result<()>,
) -> Result<()> {
    unsafe { serve_target(input, request, Topology::Pair(devices, &[]), native_library, program_manifest, receive, stats,
        max_sequences, eos, crate::shared::draft::length::DraftLength::default(), false, crate::shared::decode_graph::DecodeGraphBuckets::Off,
        PackingMode::default(), decode_share, prefix, loop_abort, select, |_| initialized()) }
}

pub enum Topology<'p> { Pair([i32; 2], &'p [std::net::SocketAddr]), Spark { coordinator: i32, peers: &'p [std::net::SocketAddr] } }

/// The actual scheduler startup uses the same eager contract as the CPU
/// placement adapter; testable without loading the native library.
pub fn prepare_eager_request(cfg: &Ernie55FlashConfig, view: cuteafd_loader_placement::plan::checkpoint::CoreView, request: fit::FitRequest,
    max_sequences: usize, prefix: &mut crate::shared::prefix::PrefixArgs,
    select: crate::shared::token_io::SelectPlacement, decode_graphs: bool) -> Result<fit::FitRequest> {
    use crate::shared::{prefix::Toggle, token_io::SelectPlacement};
    ensure!(prefix.prefix_partial == Toggle::Off, "ERNIE requires exact prefix frontiers");
    ensure!(fit::serving_topology(request.gpu_bytes.len(), request.spark_bytes.len()),
        "ERNIE serving requires 1 RTX + 1–8 Sparks or 2 RTX + 0–8 Sparks");
    prefix.resolve_entries(max_sequences);
    let host_cache_enabled = prefix.host_cache_bytes.enabled() && request.host_quota.is_some();
    request.for_eager_serving(cfg, view, fit::EagerServing {
        concurrency: max_sequences as u64,
        prefix_entries: prefix.prefix_cache_entries as u64,
        prefix_mark_budget: (prefix.prefix_cache_mark_mib as u64).saturating_mul(1 << 20),
        explicit_mark_slots: None,
        host_cache_enabled,
        decode_graphs,
        device_sampling: matches!(select, SelectPlacement::Device),
    })
}

/// # Safety
/// Each private topology retains its native owners for the entire shared scheduler session.
pub unsafe fn serve_target(
    input: &PlanInput, request: fit::FitRequest, topology: Topology<'_>,
    native_library: &Path, program_manifest: &Path,
    receive: &mut tokio::sync::mpsc::Receiver<cuteafd_api::openai::NativeRequest>,
    stats: &std::sync::Mutex<serde_json::Value>, max_sequences: usize, eos: Vec<u32>,
    draft_length: crate::shared::draft::length::DraftLength,
    decode_graphs: bool,
    bucket_mode: crate::shared::decode_graph::DecodeGraphBuckets,
    packing: PackingMode,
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
        Topology::Pair(devices, peers) => ensure!(request.gpu_bytes.len() == 2 && request.spark_bytes.len() == peers.len()
            && peers.len() <= 8 && peers.iter().copied().collect::<std::collections::BTreeSet<_>>().len() == peers.len()
            && devices[0] >= 0 && devices[1] >= 0 && devices[0] != devices[1], "ERNIE private max topology"),
        Topology::Spark { coordinator, peers } => ensure!(*coordinator >= 0
            && request.gpu_bytes.len() == 1 && request.spark_bytes.len() == peers.len() && (1..=8).contains(&peers.len())
            && peers.iter().copied().collect::<std::collections::BTreeSet<_>>().len() == peers.len(),
            "ERNIE requires one RTX and 1–8 distinct Sparks"),
    }
    // SAFETY: the caller supplies trusted artifacts. The blocking scheduler
    // releases the selector and all request placements before pair teardown.
    let physical = match &topology { Topology::Pair(devices, _) => devices.to_vec(),
        Topology::Spark { coordinator, .. } => vec![*coordinator] };
    let run = |engine: &super::backend::TargetBackend<'_, '_, '_>| {
        let mut media = MediaAdmission::new(EmbeddingCache::new(0), Encoder::Off, max_sequences);
        let draft = if request.drafter { scheduler::Drafts::Neural { depth: cfg.dspark_block } } else { scheduler::Drafts::None };
        scheduler::schedule(engine, &input.checkpoint().snapshot, receive, stats, max_sequences,
            draft, draft_length, eos, decode_share, &prefix,
            loop_abort, select, &mut media, None,
            crate::shared::gpu_turn::primary_process_gpu_turn(physical.len() > 1), || {
                engine.settle_ready()?;
                engine.require_live()?;
                prefix.reserve.config(engine.geometry().max_context)?;
                RuntimeInventory::measure(engine.library(), &physical, InventoryPhase::PostLoad, |_| Ok(()))?
                    .record("ernie55-private-eager-loaded", &[]);
                initialized(engine.admitted_fit())
            })
    };
    match topology {
        Topology::Pair(devices, peers) => unsafe { with_resident_backend(input, &request, devices, peers, native_library, program_manifest, &prefix, bucket_mode, packing, run) },
        Topology::Spark { coordinator, peers } => unsafe {
            with_spark_target(input, &request, coordinator, peers, native_library, program_manifest, &prefix, bucket_mode, |spark, fit, preweight| {
                let device = spark.rank.stream.device;
                let _current = device.enter()?;
                run(&super::backend::TargetBackend::for_spark(spark, fit, preweight, packing))
            })
        }
    }
}

/// # Safety
/// The caller supplies trusted private artifacts and retains the session's
/// borrowed cache and GPU consumers until each pass has drained.
pub unsafe fn with_spark_target<T>(input: &PlanInput, request: &fit::FitRequest,
    gpu: i32, peers: &[std::net::SocketAddr], native_library: &Path, program_manifest: &Path, prefix: &crate::shared::prefix::PrefixArgs,
    bucket_mode: crate::shared::decode_graph::DecodeGraphBuckets,
    session: impl FnOnce(&mut super::spark::SparkExecutor<'_, '_>, &fit::Fit, StartupOwners) -> Result<T>) -> Result<T> {
    super::super::native::require_target_route()?;
    ensure!(gpu >= 0 && request.gpu_bytes.len() == 1 && request.spark_bytes.len() == peers.len()
        && (1..=8).contains(&peers.len()), "ERNIE eager Spark target topology");
    let checkpoint = input.checkpoint();
    let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
    let active = cuteafd_loader_ernie55_flash::families::ernie55_flash::programs::active_programs(&cfg, input, request, Some(program_manifest))?;
    let inventory = fit::ExpertInventory::read(checkpoint)?;
    let library = std::sync::Arc::new(unsafe { NativeLibrary::load_for_experts(native_library,
        cuteafd_core::ExpertGeometry::ERNIE55_FLASH)? });
    if request.drafter { library.require_ernie_draft_ring(request.formats.draft)?; }
    let device = Device { id: gpu, library: &library };
    let programs = device.run(|| library.programs()?.with_selected_manifest_value((*active.manifest).clone(), &active.ranks[0].names))?;
    let catalog = input.expert_catalog()?;
    let package = exl3_rank_package(catalog, Some(program_manifest), 1)?;
    let mut target_modules = None;
    let mut draft_modules = None;
    let (measured, initialized) = RuntimeInventory::measure_preweight_initialized(&library, &[gpu], |_| {
        let (loaded, skipped) = programs.load_matching(|name| active.ranks[0].names.iter().any(|n| n == name))?;
        ensure!(loaded == active.ranks[0].names.len() && skipped == 0, "ERNIE active preload inventory differs");
        // Auto onboarding needs the local producer's code before the solver can
        // charge its full physical footprint. Even if no layer is selected,
        // these measured modules stay retained for the session.
        if request.onboard != cuteafd_loader_placement::placement::Onboard::Layers(0) {
            target_modules = Some(experts::preload_local_modules(device, &package, request.stage_rows, 1)?);
        }
        if request.drafter {
            draft_modules = Some(experts::preload_local_modules(device, &package, fit::DRAFT_EXPERT_ROWS, 1)?);
        }
        Ok(())
    })?;
    let diagnostics = StartupAttribution::from_env(initialized);
    let preweight = cuteafd_ffi::memory_ledger::snapshot();
    diagnostics.preweight(&measured, &preweight);
    let mut request = measured_request(request, &measured)?;
    // The live prefix map is already measured per pin/free by StagedChunks.
    // This outer window observes the entire admission, never adds a charge.
    let (solved, slabs) = diagnostics.observe(&[gpu], Site::RetainedSlabAdmission, ||
        admitting_fit(&cfg, input, &inventory, &mut request, program_manifest, &library, &[gpu], Some(prefix)))?;
    ensure!(solved.programs == active.ranks, "ERNIE rank program admission differs from measured preload");
    if request.device_sampling.is_some() {
        publish_allocating_fit(&solved, &request, &measured, checkpoint.core_view(), &library, program_manifest);
    }
    let [target] = solved.target_ranks.as_slice() else { anyhow::bail!("ERNIE Spark target rank count") };
    let remote = &solved.spark.as_ref().context("ERNIE fit requires remote experts")?.working.spark_layers;
    let link = diagnostics.observe(&[gpu], Site::SparkTransport, ||
        experts::open(&library, gpu, peers, input, &solved))?;
    let weights = diagnostics.observe(&[gpu], Site::TargetWeights { rank: 0 }, ||
        RankWeights::load(device, &programs, checkpoint, &cfg, 0, 1, request.stage_rows,
            request.decode_rows as usize, target.context, target.static_weights, request.attention, request.target_prefill))?;
    let mut rank = diagnostics.observe(&[gpu], Site::TargetExecution { rank: 0 }, ||
        RankExecutor::new(&weights, &programs, &cfg, target.cache, request.decode_rows as usize, target.workspace, &diagnostics))?;
    rank.configure_decode_buckets(&programs, bucket_mode, decode_graph_state(&request),
        request.attention == cuteafd_loader_placement::placement::AttentionPlacement::Context)?;
    if request.drafter {
        let [admitted] = solved.draft_ranks.as_slice() else { anyhow::bail!("ERNIE Spark draft rank count") };
        let [deferred] = solved.deferred_ranks.as_slice() else { anyhow::bail!("ERNIE Spark deferred rank count") };
        diagnostics.observe(&[gpu], Site::DraftExecution { rank: 0 }, || {
            rank.deferred = Some(std::cell::RefCell::new(super::super::deferred::DeferredHca::new(
                rank.stream.clone(), 0, rank.cfg, request.decode_rows as usize, deferred)?));
            rank.draft = Some(super::dspark::DraftLane::load(&rank, &programs, input, &package, admitted, draft_modules.context("missing measured ERNIE Spark draft modules")?, &diagnostics)?);
            rank.configure_draft_graphs()
        })?;
    }
    let local = diagnostics.observe(&[gpu], Site::ResidentExperts, || {
        Ok(match solved.resident_experts.as_slice() {
            [] => None,
            [owner] => {
                Some(device.run(|| experts::load_resident(device, catalog, &package, owner, target_modules.take().context("missing measured ERNIE Spark target modules")?))?)
            }
            _ => anyhow::bail!("ERNIE Spark target resident expert count"),
        })
    })?;
    let mut executor = diagnostics.observe(&[gpu], Site::SparkExecutor, ||
        super::spark::SparkExecutor::new(rank, local, link, remote))?;
    for warning in &solved.decode_warnings { warning.emit(); }
    let result = session(&mut executor, &solved, StartupOwners { preweight, slabs, diagnostics });
    drop(executor);
    drop(target_modules);
    result
}

#[test]
fn ernie_publication_precedes_allocation_and_reuses_shared_ready_and_first() {
    let source = include_str!("startup.rs");
    for (name, next) in [("pub unsafe fn with_resident_pair<", "/// Compare the shared scheduler"),
        ("pub unsafe fn with_spark_target<", "#[test]")] {
        let body = source.split_once(name).unwrap().1.split_once(next).unwrap().0;
        let publish = body.find("publish_allocating_fit(&solved, &request, &measured, checkpoint.core_view(), &library, program_manifest)").unwrap();
        assert!(body.find("RuntimeInventory::measure_preweight_initialized(").unwrap() < publish);
        let measure = body.find("measured_request(request, &measured)").unwrap();
        let admission = body.find("admitting_fit(&cfg, input, &inventory").unwrap();
        assert!(measure < admission && admission < publish);
        assert!(publish < body.find("experts::open(").unwrap());
        assert!(publish < body.find("RankWeights::load(").unwrap());
        if let Some(local) = body.find("PreparedPairExperts::new(") {
            assert!(publish < local);
        }
    }
    let admission = source.split_once("fn admitting_fit(").unwrap().1.split_once("fn artifact_hash(").unwrap().0;
    let mut steps = admission;
    for step in ["fit::solve(", "HostMapping::for_staging()", "let mut selected = solve(request)?",
        "staged.fill(", "request.host_mapping.record(", "request.host_mapping.hold(staged.bytes())?", "selected = solve(request)?"] {
        steps = steps.split_once(step).unwrap_or_else(|| panic!("missing or out-of-order mapping admission step {step}")).1;
    }
    assert!(admission.contains("selected.measured_host_mapping.as_ref() == Some(&costs)"));
    assert!(admission.contains("staged.seal(&costs)?;"));
    assert!(source.contains(r#""native_sha256": artifact_hash(library.loaded_path(), "native")"#));
    let serve = source.split_once("pub unsafe fn serve_target(").unwrap().1
        .split_once("pub unsafe fn with_spark_target<").unwrap().0;
    assert!(serve.find("engine.settle_ready()?").unwrap() < serve.find("initialized(engine.admitted_fit())").unwrap());
    let http = include_str!("../serve.rs");
    assert_eq!(http.matches(r#"memory_report::log("ready")"#).count(), 1);
    assert!(!http.contains("reconcile::capture("));
    assert!(!serve.contains("reconcile::capture("));
}

#[test]
fn ernie_artifact_hash_is_content_identity_or_unknown() -> Result<()> {
    let artifact = tempfile::NamedTempFile::new()?;
    std::fs::write(artifact.path(), b"abc")?;
    assert_eq!(artifact_hash(artifact.path(), "test").as_deref(),
        Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    let missing = artifact.path().with_extension("missing");
    assert!(artifact_hash(&missing, "test").is_none());
    Ok(())
}

// Exercise the actual loader's ISA resolution without loading CUDA.
#[cfg(target_os = "linux")]
#[test]
fn ernie_artifact_hash_identifies_loaded_native_variant() -> Result<()> {
    use cuteafd_ffi::{host_isa, native_library_lifetime_fixture::Fixture};
    use std::io::Write;
    let fixture = Fixture::build_for_tests()?;
    let requested = fixture.module_path();
    let expected = host_isa::selection().isa
        .and_then(|isa| host_isa::variant_path(requested, isa))
        .unwrap_or_else(|| requested.to_path_buf());
    if expected != requested {
        std::fs::create_dir_all(expected.parent().unwrap())?;
        std::fs::copy(requested, &expected)?;
        // Distinguish the two valid CPU DSOs by content, without altering ABI.
        std::fs::OpenOptions::new().append(true).open(&expected)?
            .write_all(b"selected ISA fixture")?;
    }
    let loaded = fixture.load()?;
    assert_eq!(loaded.loaded_path(), expected);
    let actual = artifact_hash(loaded.loaded_path(), "native").unwrap();
    assert_eq!(actual, artifact_hash(&expected, "native").unwrap());
    if expected != requested {
        assert_ne!(actual, artifact_hash(requested, "native").unwrap());
    }
    Ok(())
}

#[test]
fn ernie55_flash_measures_native_preload_before_admitting_workers() -> Result<()> {
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use std::sync::Arc;

    // Exercise the actual shared inventory wrapper with independent private
    // CPU ABI fixtures. A callback changes this fixture's module usage;
    // verify the baseline sample precedes it and native initialization
    // completes before the returned witness/inventory.
    let run = |with_witness: bool| -> Result<_> {
        let fixture = Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        let device = 3;
        let total = 96 << 30;
        let growth = 4096;
        fixture.configure_memory(&library, device, total)?;
        library.cuda_set_device(device)?;
        let mut calls = 0;
        let load = |id| {
            calls += 1;
            assert_eq!(id, device);
            assert_eq!(library.cuda_get_device()?, device);
            assert_eq!(fixture.memory_queries(&library)?, 1, "sample before module load");
            assert_eq!(fixture.native_initializations(&library)?, 0, "native preload follows callback");
            fixture.configure_memory_usage(&library, device, total, growth)
        };
        let (inventory, witness) = if with_witness {
            let (inventory, initialized) = RuntimeInventory::measure_preweight_initialized(&library, &[device], load)?;
            (inventory, Some(initialized))
        } else {
            (RuntimeInventory::measure(&library, &[device], InventoryPhase::PreWeight, load)?, None)
        };
        assert_eq!(calls, 1);
        assert_eq!(fixture.memory_queries(&library)?, 2, "sample after module/native preload");
        assert_eq!(fixture.native_initializations(&library)?, 1);
        assert_eq!(inventory.gpus[0].module_bytes, growth as u64);
        assert_eq!(library.cuda_get_device()?, device);
        if let Some(witness) = witness {
            assert_eq!(witness.physical_sample(device)?, (total - growth, total));
        }
        Ok(inventory.gpus)
    };
    assert_eq!(run(false)?, run(true)?, "witness never changes the PreWeight inventory");
    Ok(())
}

#[test]
fn eager_request_matches_independent_scheduler_inputs() -> Result<()> {
    use crate::shared::{prefix::PrefixArgs, token_io::SelectPlacement};
    use clap::Parser;
    use cuteafd_loader_ernie55_flash::{families::ernie55_flash::kv::KvFormats, families::ernie55_flash::kv::UNIT_TOKENS};
    use cuteafd_loader_placement::{placement::Onboard, placement::PoolFacts, placement::planner::Context, serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    use cuteafd_loader_plan::plan::testing::SimCluster;
    #[derive(Parser)]
    struct Args { #[command(flatten)] prefix: PrefixArgs }
    let cfg = Ernie55FlashConfig::from_hf(&serde_json::from_str(include_str!("../../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"))? )?;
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
        (1, 4, true, 64, 2752, 3, 5, 512),
        (2, 4, true, 64, 2752, 3, 5, 512),
        (2, 4, true, 32, 128, 1, 5, 512),
    ].into_iter().flat_map(|row| ["0", "auto", "4GiB"].map(|host| (row, host))) {
        let mut prefix = Args::try_parse_from(["test", "--host-cache-bytes", host, "--prefix-partial", "off",
            "--prefix-cache-entries", &entries.to_string(), "--prefix-cache-mark-mib", &mark_mib.to_string()])?.prefix;
        let mut options = SimCluster::rtx_pro(gpus, sparks).host_gib(256, 256).plan_options();
        let layout = options.layout.as_mut().unwrap();
        layout.rtx_bytes = vec![96 << 30; gpus];
        layout.weight_budget_bytes = 73 << 30;
        layout.spark_bytes = 115 << 30;
        layout.spark_rank_bytes = vec![115 << 30; sparks];
        layout.host_cache_bytes = match host { "0" => Some(0), "4GiB" => Some(4 << 30), _ => None };
        layout.decode_graphs = false;
        layout.native_mtp_layers = if drafter { cfg.dspark_stages() } else { 0 };
        let draft_tp2 = drafter && gpus == 2 && !(sparks == 4 && waves == 1);
        layout.tp2_dflash = draft_tp2;
        if gpus == 2 && sparks > 0 { layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(12)); }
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
        let raw = fit::FitRequest { target_prefill: None, attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers, gpu_bytes: vec![96 << 30; gpus], spark_bytes: vec![115 << 30; sparks],
            resident_weight_limit: cuteafd_loader_placement::placement::ResidentWeights(73 << 30),
            drafter, draft_tp2, formats: KvFormats::DEFAULT, pool, onboard: if gpus == 2 && sparks > 0 { Onboard::Layers(12) } else { Onboard::Auto }, decode_rows,
            state_slots: 8, device_sampling: None, prefill_waves: waves, stage_rows: unit_rows as usize,
            prefix_mark_slots: 0, host_cache_enabled: false, host_quota: if host == "0" { None } else {
                Some(fit::HostQuota { explicit: (host == "4GiB").then_some(4 << 30),
                    host_total: if host == "auto" { 256 << 30 } else { 0 }, concurrency: 8 })
            }, reserve: cuteafd_loader_placement::placement::reserve::gpu_item("ernie55_flash"), host_mapping: Default::default(),
                preweight: None, graph_reserve: vec![] };
        let mut wider = raw.clone();
        wider.spark_bytes = vec![115 << 30; 9];
        assert!(prepare_eager_request(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact, wider, 8, &mut prefix.clone(), SelectPlacement::Device, false).is_err());
        assert!(prepare_eager_request(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact, raw.clone(), 8, &mut prefix.clone(), SelectPlacement::Device, true).is_err());
        assert!(prepare_eager_request(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact, raw.clone(), 8, &mut prefix.clone(), SelectPlacement::Host, false).is_err());
        let mut partial = prefix.clone();
        partial.prefix_partial = crate::shared::prefix::Toggle::On;
        assert!(prepare_eager_request(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact, raw.clone(), 8, &mut partial, SelectPlacement::Device, false).is_err());
        if gpus == 2 && sparks > 0 {
            let mut refused = raw.clone();
            refused.onboard = Onboard::Layers(42);
            let error = prepare_eager_request(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact,
                refused, 8, &mut prefix.clone(), SelectPlacement::Device, false).unwrap_err();
            assert!(error.to_string().contains("SPARK_COUNT=0"));
            let mut refused_layout = layout.clone();
            refused_layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(42));
            let error = fit::eager_request_from_layout(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact,
                &refused_layout, sparks, decode_rows, prefill, KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers).unwrap_err();
            assert!(error.to_string().contains("SPARK_COUNT=0"));
        }
        let measured = vec![fit::Preweight { total: 96 << 30, free: 95 << 30, modules: 64 << 20 }; gpus];
        let planner = fit::eager_request_from_layout(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact, layout, sparks, decode_rows, prefill, KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers)?
            .record_preweight(measured.clone())?;
        let scheduler = prepare_eager_request(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact, raw, 8, &mut prefix, SelectPlacement::Device, false)?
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
