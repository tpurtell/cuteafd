//! Offline inputs to the same typed allocation recipe that private startup admits.
use super::Model;
use cuteafd_loader_placement::{placement, placement::planner as p, serving_capacity::peer_graph_host_hooks, serving_capacity::peer_wait_diagnostics};
use cuteafd_loader_plan::{plan::layout, plan::layout::LayoutOptions, plan::ExpertPlacement, plan::PlanInput, plan::PlanReport, plan::SolvedPhaseLedger};
use crate::{families::lfm3::programs, placement::families::lfm3 as lfm3_placement, serving_capacity::lfm3_graphs};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    memory_layout::{
        Basis, Category, DeviceKind, DeviceLayout, HostLayout, Item, ItemLifetime, MemoryLayout,
    },
    prefix::HostCacheGeometry,
};

pub(super) fn layout(
    model: &Model,
    input: &PlanInput,
    report: &mut PlanReport,
    opts: &mut LayoutOptions,
    requested: ExpertPlacement,
) -> Result<MemoryLayout> {
    let ranks = opts.rtx_bytes.len();
    ensure!(
        requested.spark_ranks() == 0 && matches!(ranks, 1 | 2),
        "LFM3 requires one or two RTX and zero Sparks"
    );
    ensure!(
        ranks == 1
            || opts.head_split
                && report
                    .requested_attention
                    .is_none_or(|v| v == placement::AttentionPlacement::Heads),
        "LFM3 TP2 requires balanced head and channel sharding"
    );
    ensure!(
        !opts.host_embedding && opts.drafter_bytes == 0 && opts.native_mtp_layers == 0,
        "LFM3 uses a tied device embedding/head and has no bundled drafter"
    );
    let manifest = input.manifest(
        opts.workspace_manifest
            .as_deref()
            .unwrap_or_else(|| std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json")),
    )?;
    let programs::Inventory {
        rows,
        head_rows: heads,
        scratch_bytes: scratch,
        programs: selected,
    } = programs::inventory(&manifest, ranks, opts.lfm3_kv)?;
    let slots = usize::try_from(opts.resolved_concurrency("lfm3"))?;
    ensure!(
        opts.state_slots.is_none_or(|n| n == slots as u64) && opts.prefix_slots.is_none(),
        "LFM3 state slots follow serving concurrency, marks follow the shared prefix budget"
    );
    ensure!(opts.decode_lanes == 1, "LFM3 owns one resident decode lane");
    ensure!(
        opts.decode_rows as usize <= heads,
        "LFM3 decode rows exceed the private program manifest"
    );
    // The descriptor's one-wave limit, capped by the family's compiled rows.
    use cuteafd_loader_plan::plan::family::Family as _;
    let mut limits = super::LFM3.prefill_limits();
    limits.max_unit_rows = limits.max_unit_rows.min(rows as u64);
    let unit_rows = usize::try_from(layout::resolve_prefill(input, report, opts, 0, limits)?.unit_rows)?;
    let ceiling = manifest["capacities"]["max_context"]
        .as_u64()
        .filter(|&n| n > 0)
        .context("LFM3 manifest lacks compiled context")?
        .min(model.config.max_position_embeddings as u64);
    ensure!(
        opts.context_tokens <= ceiling,
        "LFM3 requested context exceeds checkpoint or native programs"
    );
    let context = if opts.context_tokens == 0 {
        ceiling
    } else {
        opts.context_tokens
    };
    let peer_diagnostics = peer_wait_diagnostics();
    let launch = lfm3_graphs::Launch {
        requested: opts.decode_graph_buckets,
        decode_graphs: opts.decode_graphs,
        ranks,
        formats: opts.lfm3_kv,
        context,
        prefill_rows: unit_rows as u64,
        decode_rows: opts.decode_rows as usize,
        pool_tokens: opts.pool_tokens,
        peer_host_hooks: peer_graph_host_hooks(),
    };
    let graph_selection = lfm3_graphs::select(&launch, &input.checkpoint().snapshot, &manifest)?;
    let geometry = model
        .config
        .cache_geometry(opts.lfm3_kv, ranks, unit_rows as u64)?;
    let host_geom = HostCacheGeometry {
        unit_rows: geometry.logical_unit_rows,
        page_bytes: geometry.ranks.iter().map(|r| r.persistent_unit_bytes).sum(),
        mark_bytes: geometry.ranks.iter().map(|r| r.retained_mark_bytes).sum(),
        draft_bytes: 0,
        draft_page_bytes: 0,
    };
    let (total, free) = layout::recipe_host_memory(opts)?;
    let entries = opts.prefix_entries("lfm3");
    let enabled = opts.host_cache_bytes != Some(0);
    let host_prefix = if entries == 0 || !enabled {
        None
    } else {
        let chunk = host_geom.chunk_bytes();
        let quota = host_geom
            .resolve(opts.host_cache_bytes, context, slots as u64, total, chunk)
            .context("LFM3 host prefix quota")?;
        (quota > 0).then(|| (quota, chunk.min(quota)))
    };
    let marks = cuteafd_core::prefix::mark_slots_with_host(
        slots as u64,
        entries,
        host_geom.mark_bytes,
        opts.mimo_prefix_mark_bytes,
        host_prefix.is_some(),
    );
    let host_headroom = cuteafd_loader_placement::placement::reserve::host(total, cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR);
    let measured = opts.measured_cards("lfm3")?;
    let (_, (plan, baseline)) = graph_selection.solve(&launch, |selection| {
        let mut programs = selected.clone();
        programs.names.extend(selection.live_programs.iter().cloned());
        let code = programs.module_bytes();
        let mut budgets = Vec::new();
        let mut baseline = Vec::new();
        match &measured {
            Some(resolved) => {
                for (rank, sample) in resolved.iter().enumerate() {
                    let pending = sample.pending_or_zero();
                    baseline.push((sample.occupied_bytes, pending));
                    budgets.push(p::Budget {
                        id: format!("rtx{rank}"),
                        locations: vec![p::Location::coordinator(rank as u8)],
                        physical_bytes: sample.physical_bytes,
                        logical_bytes: sample.limit_bytes,
                        headroom: placement::reserve::gpu("lfm3"),
                        baseline: p::Baseline::Sampled {
                            free: sample.free_bytes.saturating_sub(pending),
                            phase: p::Phase::Load,
                            source: "earlier start pre-weight sample".into(),
                        },
                    });
                }
            }
            None => {
                for (rank, &capacity) in opts.rtx_bytes.iter().enumerate() {
                    let arch = placement::ArchContext::coordinator(capacity, None);
                    baseline.push((arch.context_bytes, code));
                    budgets.push(p::Budget {
                        id: format!("rtx{rank}"),
                        locations: vec![p::Location::coordinator(rank as u8)],
                        physical_bytes: capacity,
                        logical_bytes: capacity,
                        headroom: placement::reserve::gpu("lfm3"),
                        baseline: p::Baseline::Forecast {
                            occupied: arch.context_bytes + code,
                            source: "SM120 architecture context and selected native program forecast".into(),
                            assumed: true,
                        },
                    });
                }
            }
        }
        budgets.push(p::Budget {
            id: "host".into(),
            locations: vec![p::Location::HOST, p::Location::PINNED],
            physical_bytes: total,
            logical_bytes: total,
            headroom: host_headroom,
            baseline: p::Baseline::Sampled {
                free,
                phase: p::Phase::Load,
                source: "host/cgroup MemAvailable".into(),
            },
        });
        let plan = lfm3_placement::solve(
            input.checkpoint(),
            lfm3_placement::Settings {
                context: p::Context::resolve(context, (opts.context_tokens > 0).then_some(context)),
                formats: opts.lfm3_kv,
                slots,
                rows: unit_rows,
                // The native ceiling is not the allocated head extent. Startup
                // sizes the selector, vocabulary planes and workspace by budget.
                head_rows: launch.decode_rows,
                device_sampling: true,
                peer_diagnostics,
                mark_slots: usize::try_from(marks)?,
                pool: opts.pool_tokens,
                target: opts.target_pool_tokens,
                host_prefix,
                graphs: &selection.reserves,
                weight_limit: placement::ResidentWeights(opts.weight_budget_bytes),
            },
            budgets,
            scratch,
        )?;
        Ok((plan.pool_tokens, (plan, baseline)))
    })?;
    match &measured {
        Some(resolved) => {
            let pending: Vec<u64> = baseline.iter().map(|&(_, code)| code).collect();
            opts.record_measured_card_memory(report, resolved, &pending);
        }
        None => opts.record_planned_card_memory(report, baseline.iter().copied()),
    }
    let mut devices = Vec::new();
    for (rank, (context_bytes, code)) in baseline.into_iter().enumerate() {
        let mut items = plan.items(p::Location::coordinator(rank as u8))?;
        if measured.is_some() {
            items.push(Item::new(
                Category::Runtime,
                "sampled baseline",
                "earlier start",
                context_bytes,
                Basis::Exact,
            ));
            if code > 0 {
                items.push(Item::new(
                    Category::Runtime,
                    "pending LFM3 native modules",
                    "sm_120",
                    code,
                    Basis::Calibrated,
                ));
            }
        } else {
            items.push(Item::new(
                Category::Runtime,
                "CUDA context",
                "sm_120",
                context_bytes,
                Basis::Calibrated,
            ));
            items.push(Item::new(
                Category::Runtime,
                "selected LFM3 native modules",
                "sm_120",
                code,
                Basis::Estimated,
            ));
        }
        items.extend(placement::reserve::gpu_item("lfm3"));
        devices.push(DeviceLayout {
            kind: DeviceKind::Rtx,
            index: rank as u32,
            capacity_bytes: measured.as_ref().map_or(opts.rtx_bytes[rank], |cards| cards[rank].limit_bytes),
            worker_budget_bytes: 0,
            kv_tokens: plan.pool_tokens,
            items,
        });
    }
    let quota = host_prefix.map_or(0, |(n, _)| n);
    let mut host_items = Vec::new();
    for location in [p::Location::HOST, p::Location::PINNED] {
        host_items.extend(
            plan.items(location)?
                .into_iter()
                .filter(|i| i.category != Category::Prefix),
        );
        host_items.extend(
            plan.facts
                .deferred
                .iter()
                .filter(|a| {
                    a.location == location
                        && a.view.is_none()
                        && a.lifetime.contains(p::Phase::Ready, plan.facts.phase_order)
                })
                .map(|a| {
                    Item::new(a.category, &a.group, "", a.bytes, Basis::Exact)
                        .with_lifetime(ItemLifetime::PostReadyReserve)
                }),
        );
    }
    report.host_budget_bytes = quota;
    report.host_ledger = Some(
        HostLayout::new(total, free, host_headroom, quota, host_items)
            .context("LFM3 host ledger overflow")?,
    );
    report.phase_ledger = Some(SolvedPhaseLedger::from(&plan));
    let extent = format!(
        "LFM3 private RTX target with {} token request context, {slots} state slots and {marks} positional marks.",
        plan.served_context()
    );
    Ok(MemoryLayout {
        devices,
        pool_tokens: plan.pool_tokens,
        waste: vec![],
        notes: vec![extent, "CUDA context and module occupancy are forecast. Startup samples these owners before mounting the target.".into()],
    })
}
