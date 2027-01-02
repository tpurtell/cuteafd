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
    if opts.kv_tier.uses_spark() {
        anyhow::bail!(
            "LFM3 KV_TIER={} is not supported (LFM3 is RTX-only with 0 Spark peers; use KV_TIER=host-ddr5 or KV_TIER=off; #1521)",
            opts.kv_tier.label()
        );
    }
    let manifest = input.manifest(
        opts.workspace_manifest
            .as_deref()
            .unwrap_or_else(|| std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json")),
    )?;
    // Before the programs of a BMS layout are asked for: the reason is the drafter or BMS width cap, not a missing program.
    ensure!(opts.lfm3_drafter_snapshot.is_none() || opts.lfm3_kv.full.bms_layout().is_none(),
        "{}", crate::families::lfm3::draft::NO_BMS);
    crate::families::lfm3::validate_bms_decode_rows(opts.lfm3_kv.full, Some(opts.decode_rows))?;
    let programs::Inventory {
        rows,
        head_rows: heads,
        scratch_bytes: scratch,
        programs: selected,
    } = programs::serving_inventory(
        &manifest, ranks, opts.lfm3_kv,
        opts.lfm3_drafter_snapshot.as_ref().map(|_| opts.decode_rows as usize),
    )?;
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
        drafter: opts.lfm3_drafter_snapshot.is_some(),
    };
    // Two cards are refused here by reason: the drafter reads the whole tied table on its own card. Its rings are
    // stored as `DRAFT_KV_CACHE` names them and as FP8 when it names nothing, which is `serve-lfm3`'s default too.
    let drafter = opts.lfm3_drafter_snapshot.as_deref().map(|snapshot| {
        crate::families::lfm3::draft::Drafter::open_at(&model.config, &input.checkpoint().snapshot,
            &crate::families::lfm3::draft::DraftRequest { snapshot, ranks, context_slots: slots,
                sequences: crate::families::lfm3::draft::batch_sequences(slots),
                fp8: opts.lfm3_draft_fp8, kv_cache: opts.windowed_draft_kv.unwrap_or(cuteafd_core::WindowedPlaneKvLayout::Fp8),
                prefix_rings: opts.keeps_draft("lfm3"), sms: opts.coordinator_sms(0) as usize })
    }).transpose()?;
    let graph_selection = lfm3_graphs::select(&launch, &input.checkpoint().snapshot, &manifest)?;
    let geometry = model
        .config
        .cache_geometry(opts.lfm3_kv, ranks, unit_rows as u64)?;
    let host_geom = HostCacheGeometry {
        unit_rows: geometry.logical_unit_rows,
        page_bytes: geometry.ranks.iter().map(|r| r.persistent_unit_bytes).sum(),
        mark_bytes: geometry.ranks.iter().map(|r| r.retained_mark_bytes).sum::<u64>()
            + drafter.as_ref().map_or(0, |drafter| drafter.mark_rings as u64),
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
    if opts.kv_tier.is_enabled() {
        ensure!(
            entries > 0,
            "LFM3 KV_TIER={} requires PREFIX_CACHE_ENTRIES > 0 (#1521)",
            opts.kv_tier.label()
        );
        ensure!(
            host_prefix.is_some(),
            "LFM3 KV_TIER={} requires positive HOST_CACHE_BYTES for Host DDR5 KV pages and vaulted positional marks (#1521)",
            opts.kv_tier.label()
        );
    }
    let host_stages_marks = host_prefix.is_some() && !opts.kv_tier.is_enabled();
    let marks = cuteafd_core::prefix::mark_slots_with_host(
        slots as u64,
        entries,
        host_geom.mark_bytes,
        opts.mimo_prefix_mark_bytes,
        host_stages_marks,
    );
    opts.record_marks(slots as u64, entries, host_geom.mark_bytes, marks, host_stages_marks);
    if opts.kv_tier.is_enabled() {
        ensure!(
            marks > 0,
            "LFM3 KV_TIER={} requires at least 1 device mark slot (got 0; #1521)",
            opts.kv_tier.label()
        );
    }
    let raw_host_quota = host_prefix.map_or(0, |(n, _)| n);
    let kv_tier_host = if opts.kv_tier.is_enabled() {
        Some(
            layout::plan_kv_tier_host_vault_for_plan(
                opts.kv_tier,
                raw_host_quota,
                opts.host_cache_bytes.is_some(),
                0,
                host_geom,
                entries,
                opts.prefix_min_tokens,
            )
            .context("LFM3 KV_TIER host vault sizing")?,
        )
    } else {
        None
    };
    let sampled = opts.measured_cards("lfm3")?;
    let host_headroom = cuteafd_loader_placement::placement::reserve::host(total, cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR);
    let (_, (plan, baseline)) = graph_selection.solve(&launch, |selection| {
        let mut programs = selected.clone();
        programs.names.extend(selection.live_programs.iter().cloned());
        let code = programs.module_bytes();
        let mut budgets = Vec::new();
        let mut baseline = Vec::new();
        if let Some(sampled) = &sampled {
            for card in sampled {
                baseline.push((card.occupied_bytes(), 0));
                budgets.push(cuteafd_loader_plan::plan::card_memory::sampled_coordinator_budget(
                    card.rank, card, placement::reserve::gpu("lfm3"), "LFM3 pre-weight card sample",
                ));
            }
        } else {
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
                kv_tier_host,
                graphs: &selection.reserves,
                drafter: drafter.as_ref(),
                weight_limit: placement::ResidentWeights(opts.weight_budget_bytes),
            },
            budgets,
            scratch,
        )?;
        Ok((plan.pool_tokens, (plan, baseline)))
    })?;
    let mut devices = Vec::new();
    for (rank, (context_bytes, code)) in baseline.into_iter().enumerate() {
        let mut items = plan.items(p::Location::coordinator(rank as u8))?;
        if sampled.is_none() {
            items.push(Item::new(Category::Runtime, "CUDA context", "sm_120", context_bytes, Basis::Calibrated));
            items.push(Item::new(Category::Runtime, "selected LFM3 native modules", "sm_120", code, Basis::Estimated));
        }
        items.extend(placement::reserve::gpu_item("lfm3"));
        devices.push(DeviceLayout {
            kind: DeviceKind::Rtx,
            index: rank as u32,
            capacity_bytes: sampled.as_ref().map_or(opts.rtx_bytes[rank], |s| s[rank].logical_bytes),
            worker_budget_bytes: 0,
            kv_tokens: plan.pool_tokens,
            items,
        });
    }
    let quota = kv_tier_host.map_or(raw_host_quota, |p| p.total_pinned_bytes);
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
    let mut notes = vec![
        extent,
        "CUDA context and module occupancy are forecast. Startup samples these owners before mounting the target.".into(),
    ];
    if opts.kv_tier.is_enabled() {
        let host_summary = kv_tier_host.as_ref().map_or_else(
            || format!("HOST_CACHE_BYTES={:.2} GiB", quota as f64 / (1u64 << 30) as f64),
            layout::format_kv_tier_host_vault_summary,
        );
        notes.push(format!(
            "KV_TIER={}: Host DDR5 KV pages + vaulted positional marks ({host_summary}, {marks} device mark slots, other_bytes=0)",
            opts.kv_tier.label(),
        ));
    }
    Ok(MemoryLayout {
        devices,
        pool_tokens: plan.pool_tokens,
        waste: vec![],
        notes,
    })
}
