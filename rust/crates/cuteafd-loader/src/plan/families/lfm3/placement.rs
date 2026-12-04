//! Offline inputs to the same typed allocation recipe that private startup admits.
use super::Model;
use crate::{
    families::lfm3::{admission, programs},
    placement::{self, planner as p},
    plan::{
        layout::{self, LayoutOptions},
        ExpertPlacement, PlanInput, PlanReport, SolvedPhaseLedger,
    },
};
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
    ensure!(
        opts.prefill_rows == 0
            || (opts.prefill_rows <= rows as u64
                && opts.prefill_rows >= 64
                && opts.prefill_rows % 64 == 0),
        "LFM3 workspace unit rows must be page-aligned in 64..={rows}"
    );
    let unit_rows = if opts.prefill_rows == 0 {
        rows
    } else {
        usize::try_from(opts.prefill_rows)?
    };
    ensure!(
        opts.prefill_waves == 1
            && opts.decode_lanes == 1
            && opts.prefill_lanes <= 1
            && opts.prefill_span_rows.is_none_or(|n| n == unit_rows as u64),
        "LFM3 owns one resident execution lane"
    );
    ensure!(
        opts.decode_rows as usize <= heads,
        "LFM3 decode rows exceed the private program manifest"
    );
    opts.prefill_unit_rows = Some(unit_rows as u64);
    report.prefill_unit_rows = Some(unit_rows as u64);
    report.prefill_waves = Some(1);
    report.prefill_span_rows = Some(unit_rows as u64);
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
    let marks = cuteafd_core::prefix::mark_slots_with_host(
        slots as u64,
        entries,
        host_geom.mark_bytes,
        opts.mimo_prefix_mark_bytes,
        enabled,
    );
    let host_prefix = if entries == 0 || !enabled {
        None
    } else {
        let chunk = host_geom.chunk_bytes();
        let quota = host_geom
            .resolve(opts.host_cache_bytes, context, slots as u64, total, chunk)
            .context("LFM3 host prefix quota overflows")?;
        ensure!(quota > 0, "LFM3 host prefix quota resolves to zero");
        Some((quota, chunk.min(quota)))
    };
    let mut budgets = Vec::new();
    let mut baseline = Vec::new();
    for (rank, &capacity) in opts.rtx_bytes.iter().enumerate() {
        let arch = placement::ArchContext::coordinator(capacity, None);
        let code = selected.module_bytes();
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
    let host_headroom = (8u64 << 30).max(total / 10);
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
    let graphs = (0..ranks)
        .map(|r| crate::serving_capacity::lfm3_graphs::policy(ranks, r, opts.decode_graphs))
        .collect::<Result<Vec<_>, _>>()?;
    let plan = admission::solve(
        input.checkpoint(),
        admission::Settings {
            context: p::Context::resolve(context, (opts.context_tokens > 0).then_some(context)),
            formats: opts.lfm3_kv,
            slots,
            rows: unit_rows,
            head_rows: heads.min(unit_rows),
            device_sampling: true,
            peer_diagnostics: crate::serving_capacity::peer_wait_diagnostics(),
            mark_slots: usize::try_from(marks)?,
            pool: opts.pool_tokens,
            target: opts.target_pool_tokens,
            host_prefix,
            graphs: &graphs,
            weight_limit: placement::ResidentWeights(opts.weight_budget_bytes),
        },
        budgets,
        scratch,
    )?;
    let mut devices = Vec::new();
    for (rank, (context_bytes, code)) in baseline.into_iter().enumerate() {
        let mut items = plan.items(p::Location::coordinator(rank as u8))?;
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
        items.extend(placement::reserve::gpu_item("lfm3"));
        devices.push(DeviceLayout {
            kind: DeviceKind::Rtx,
            index: rank as u32,
            capacity_bytes: opts.rtx_bytes[rank],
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
