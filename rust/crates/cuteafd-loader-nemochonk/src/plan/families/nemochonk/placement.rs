//! NemoChonk `cuteafd plan --layout` over the shared contract planner (`solve_prepared`).
//!
//! Header-exact inventories in, one joint solve out; every owner is named in
//! [`crate::placement::families::nemochonk`]. Zero hardcoded onboard counts, zero
//! topology allowlists, and `other_bytes == 0`.
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{
    Basis, Category, DeviceKind, DeviceLayout, HostLayout, Item, ItemLifetime, MemoryLayout,
};
use cuteafd_loader_placement::placement::{self, planner as p, AttentionPlacement};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use cuteafd_loader_plan::plan::{
    encoder::{EncoderKind, EncoderPlacement},
    layout::LayoutOptions,
    ExpertPlacement, MediaMode, PlanInput, PlanReport, SolvedPhaseLedger,
};

use super::{measured::ServingCell, Model};
use crate::families::nemochonk::{
    cache::{self, DsaPages, GdpLayout, MtpPages},
    config::{CoreNumericsMode, NemoChonkConfig},
    weights, workspace,
};
use crate::placement::families::nemochonk as recipe;

const GIB: f64 = (1u64 << 30) as f64;

fn empty(notes: Vec<String>) -> MemoryLayout {
    MemoryLayout {
        devices: Vec::new(),
        pool_tokens: 0,
        waste: Vec::new(),
        notes,
    }
}

/// Build the header-exact inventories for `gpus` coordinator GPUs and `sparks` Spark ranks.
pub(super) fn inventory(
    model: &Model,
    input: &PlanInput,
    gpus: usize,
    sparks: usize,
) -> Result<recipe::Inventory> {
    header_inventory(model.cfg(), input, model.has_mtp(), gpus, sparks)
}

pub fn header_inventory(
    cfg: &NemoChonkConfig,
    input: &PlanInput,
    mtp: bool,
    gpus: usize,
    sparks: usize,
) -> Result<recipe::Inventory> {
    let core_mode = CoreNumericsMode::from_core_view(cfg, input.checkpoint().core_view())?;
    header_inventory_for(cfg, input, core_mode, mtp, gpus, sparks)
}

pub fn header_inventory_for(
    cfg: &NemoChonkConfig,
    input: &PlanInput,
    core_mode: CoreNumericsMode,
    mtp: bool,
    gpus: usize,
    sparks: usize,
) -> Result<recipe::Inventory> {
    let checkpoint = input.checkpoint();
    ensure!(
        checkpoint.missing_shards.is_empty(),
        "NemoChonk owners are header-exact: {} shards are not readable (first {})",
        checkpoint.missing_shards.len(),
        checkpoint.missing_shards[0]
    );
    let tensors: Vec<(String, Vec<usize>, u64)> = checkpoint
        .tensors
        .iter()
        .map(|t| (t.meta.name.clone(), t.meta.shape.clone(), t.meta.byte_length))
        .collect();
    let targets = (0..gpus)
        .map(|gpu| {
            WeightArenaLayout::new(
                format!("nemochonk.r{gpu}.weights"),
                weights::trunk_core_regions(cfg, &tensors, core_mode, gpu, gpus)?,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let routed = weights::routed_layers(cfg, &tensors, sparks)?;
    let mtp = if mtp {
        weights::mtp_arenas(cfg, &tensors, core_mode)?
    } else {
        None
    };
    let vision = weights::vision_arena(cfg, &tensors)?;
    Ok(recipe::Inventory {
        gpus,
        sparks,
        core_mode,
        targets,
        routed,
        mtp,
        vision,
    })
}

pub(super) fn layout(
    model: &Model,
    input: &PlanInput,
    report: &mut PlanReport,
    opts: &mut LayoutOptions,
    requested: ExpertPlacement,
) -> MemoryLayout {
    match solve(model, input, report, opts, requested) {
        Ok(memory) => memory,
        Err(error) => {
            report.refuse_placement(
                format!("NemoChonk placement refused: {error:#}"),
                "Use more Spark ranks, automatic RTX onboarding, CORE_VIEW=fp8-compact (on checkpoints \
                 with qscale_weight), a smaller KV format, fewer PREFIX_SLOTS, or a larger --spark-memory-cap.",
            );
            empty(vec![format!("{error:#}")])
        }
    }
}

fn solve(
    model: &Model,
    input: &PlanInput,
    report: &mut PlanReport,
    opts: &mut LayoutOptions,
    requested: ExpertPlacement,
) -> Result<MemoryLayout> {
    let cfg = model.cfg();
    let gpus = opts.rtx_bytes.len();
    let sparks = requested.spark_ranks();
    report.bytes_by_owner.clear();
    ensure!(
        matches!(gpus, 1 | 2),
        "NemoChonk runs on 1 or 2 RTX coordinators, not {gpus}"
    );
    let max_sparks = cfg.moe.expert_hidden_dim / weights::slice_block(cfg.moe.expert_hidden_dim, sparks.max(1));
    ensure!(
        sparks <= max_sparks && sparks <= 8,
        "{sparks} Spark ranks exceed the supported MXFP4 slice capacity ({max_sparks}, transport max 8)"
    );
    ensure!(
        !opts.host_embedding,
        "NemoChonk keeps its BF16 embedding on the coordinator GPU"
    );

    let attention = report.requested_attention;
    ensure!(
        attention.is_none_or(|a| a != AttentionPlacement::Context),
        "NemoChonk has no context-split DSA executor (2 RTX split GDP heads and alternate whole DSA owners)"
    );
    ensure!(
        gpus == 1 || attention != Some(AttentionPlacement::Heads),
        "NemoChonk on 2 RTX assigns DSA in alternating whole layers; ATTENTION_PLACEMENT=heads is not an executor (use auto or layers)"
    );
    ensure!(
        gpus == 2 || attention != Some(AttentionPlacement::Layers),
        "NemoChonk on 1 RTX keeps all blocks on GPU 0; ATTENTION_PLACEMENT=layers requires 2 RTX GPUs (use auto or heads)"
    );
    report.attention_placement = if gpus == 1 {
        AttentionPlacement::Heads
    } else {
        AttentionPlacement::Layers
    };
    if opts.inventory {
        return Ok(empty(vec![
            "NemoChonk inventory: run --layout for the joint owner solve".into(),
        ]));
    }

    let limits = super::prefill_limits();
    let prefill = cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, opts, sparks, limits)?;
    report.prefill_reserve_rows = Some(prefill.span_rows);
    let shape = p::PrefillShape {
        rows: prefill.unit_rows,
        waves: prefill.waves,
    };

    let decode_rows = u64::from(opts.decode_rows.max(1));
    cache::check_decode_rows(decode_rows)?;
    let slots = opts.resolved_concurrency("nemochonk");
    cuteafd_core::concurrency::validate("nemochonk", slots)?;
    ensure!(
        opts.state_slots.is_none_or(|n| n == slots),
        "NemoChonk GDP state slots follow CONCURRENCY ({slots})"
    );

    let mtp = opts.native_mtp_layers > 0 && model.has_mtp();
    let inv = inventory(model, input, gpus, sparks)?;
    let kv = opts.nemochonk_kv;

    let ceiling = cfg.max_position_embeddings as u64;
    ensure!(
        opts.context_tokens <= ceiling,
        "requested context {} exceeds NemoChonk max_position_embeddings {ceiling}",
        opts.context_tokens
    );
    let context = if opts.context_tokens == 0 {
        ceiling
    } else {
        opts.context_tokens
    };

    let gdp = GdpLayout::new(cfg, gpus)?;
    let slot_bytes = gdp
        .slot_bytes()?
        .checked_mul(gpus as u64)
        .context("NemoChonk aggregate GDP slot bytes overflow")?;
    let total_dsa_page_bytes: u64 = (0..gpus)
        .map(|gpu| DsaPages::new(cfg, gpu, gpus, kv.dsa).map(|p| p.page_bytes()))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .try_fold(0u64, |sum, b| sum.checked_add(b))
        .context("NemoChonk total DSA page bytes overflow")?;
    let draft_page_bytes = if mtp {
        MtpPages::new(cfg, kv.draft)?.map_or(0, |p| p.page_bytes())
    } else {
        0
    };
    let host_geom = cuteafd_core::prefix::HostCacheGeometry {
        unit_rows: cache::PAGE_ROWS,
        page_bytes: total_dsa_page_bytes,
        mark_bytes: slot_bytes,
        draft_bytes: 0,
        draft_page_bytes,
    };
    let (total, free) = cuteafd_loader_plan::plan::layout::recipe_host_memory(opts)?;
    let entries = opts.prefix_entries("nemochonk");
    let host_prefix_req = recipe::host_prefix_enabled(opts.host_cache_bytes, entries);
    let host_tier = opts.host_cache_bytes != Some(0);
    let marks = opts.prefix_slots.unwrap_or_else(|| {
        cuteafd_core::prefix::mark_slots_with_host(
            slots,
            entries,
            slot_bytes,
            opts.mimo_prefix_mark_bytes,
            host_tier,
        )
    });
    let host_prefix = if entries == 0 || !host_tier {
        None
    } else {
        let chunk = host_geom.chunk_bytes();
        let quota = host_geom
            .resolve(opts.host_cache_bytes, context, slots, total, chunk)
            .context("NemoChonk host prefix quota overflows")?;
        ensure!(quota > 0, "NemoChonk host prefix quota resolves to zero");
        Some((quota, chunk.min(quota)))
    };

    let mut budgets: Vec<p::Budget> = opts
        .rtx_bytes
        .iter()
        .enumerate()
        .map(|(gpu, &bytes)| recipe::planned_budget(gpu as u8, bytes))
        .collect();
    budgets.extend((0..sparks).map(|rank| recipe::spark_budget(rank as u8, opts.spark_capacity(rank))));
    let host_headroom = placement::reserve::host(total, placement::reserve::DEFAULT_HOST_FLOOR);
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

    let onboard = match opts.resolve_onboard(inv.routed.len()) {
        Some(placement::Onboard::Layers(count)) => p::Pin::Exact(count as u64),
        _ => p::Pin::Auto,
    };
    let vision_mode = if inv.vision.is_some() {
        report.vision
    } else {
        MediaMode::Off
    };
    let settings = recipe::Settings {
        device_sampling: true,
        context: p::Context::resolve(context, (opts.context_tokens > 0).then_some(context)),
        pool: opts.pool_tokens,
        target: opts.target_pool_tokens,
        slots,
        marks,
        decode_rows,
        prefill: shape,
        kv,
        onboard,
        mtp,
        vision: vision_mode,
        graphs: opts.decode_graphs,
        host_prefix,
        replies: opts.spark_reply_formats,
        weight_limit: (opts.weight_budget_bytes > 0)
            .then_some(placement::ResidentWeights(opts.weight_budget_bytes)),
        peer_diagnostics: cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
        rtx_expert_workspace: None,
        mtp_expert_workspace: None,
    };
    let (plan, no_onboard) =
        recipe::solve(cfg, &inv, &settings, budgets).map_err(|refusal| anyhow::anyhow!("{refusal}"))?;

    let onboarded = plan
        .decisions
        .onboard_layers
        .iter()
        .flatten()
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let mut devices = Vec::new();
    for gpu in 0..gpus {
        let mut items = plan.items(p::Location::coordinator(gpu as u8))?;
        items.push(Item::new(
            Category::Runtime,
            "CUDA context",
            "sm_120",
            placement::ArchContext::coordinator(opts.rtx_bytes[gpu], None).context_bytes,
            Basis::Estimated,
        ));
        items.extend(placement::reserve::gpu_item("nemochonk"));
        devices.push(DeviceLayout {
            kind: DeviceKind::Rtx,
            index: gpu as u32,
            capacity_bytes: opts.rtx_bytes[gpu],
            worker_budget_bytes: 0,
            kv_tokens: plan.pool_tokens,
            items,
        });
    }
    let mut widest = 0u64;
    for rank in 0..sparks {
        let location = p::Location {
            device: p::Device::Spark(rank as u8),
            domain: p::Domain::Managed,
        };
        let items = plan.items(location)?;
        widest = widest.max(
            items
                .iter()
                .filter(|i| i.category == Category::Experts)
                .map(|i| i.bytes)
                .sum(),
        );
        devices.push(DeviceLayout {
            kind: DeviceKind::Spark,
            index: rank as u32,
            capacity_bytes: opts.spark_capacity(rank),
            worker_budget_bytes: opts.spark_capacity(rank),
            kv_tokens: 0,
            items,
        });
    }

    if let (Some(arena), Some(vis_cfg), Some(loc)) = (
        inv.vision.as_ref(),
        cfg.vision.as_ref(),
        recipe::vision_location(vision_mode, gpus, sparks)
            .map_err(|r| anyhow::anyhow!("{r}"))?,
    ) {
        let (kind, reason) = match loc.device {
            p::Device::Spark(rank) => (
                EncoderKind::Spark { rank: usize::from(rank) },
                "Pixtral 30L placed on Spark 0 first (VISION=auto)",
            ),
            p::Device::Coordinator(gpu) => (
                EncoderKind::Rtx { gpu: usize::from(gpu) },
                "Pixtral 30L placed on coordinator RTX (0-Spark layout)",
            ),
            p::Device::Host => unreachable!(),
        };
        report.encoder = Some(EncoderPlacement {
            kind,
            weights: arena.bytes() as u64,
            scratch: workspace::pixtral_vision_scratch_bytes(
                vis_cfg.max_merged_tokens() as u64,
                cfg.dim,
            )?,
            replicas: vec![],
            reason: reason.into(),
            shortfall: 0,
        });
    }

    let mut host_items = Vec::new();
    for location in [p::Location::HOST, p::Location::PINNED] {
        host_items.extend(
            plan.items(location)?
                .into_iter()
                .filter(|i| i.category != Category::Prefix)
                .map(|item| item.with_lifetime(ItemLifetime::PostReadyReserve)),
        );
    }
    let quota = host_prefix.map_or(0, |(quota, _)| quota);
    report.host_budget_bytes = quota;
    report.host_ledger = Some(
        HostLayout::new(total, free, host_headroom, quota, host_items)
            .context("NemoChonk host ledger overflow")?,
    );
    report.phase_ledger = Some(SolvedPhaseLedger::from(&plan));
    report.onboard_layers = Some(onboarded);
    report.max_pool_tokens_no_onboard = no_onboard;
    report.solver_placement = Some(
        recipe::execution(cfg, &inv, &settings, &plan, no_onboard)
            .map_err(|refusal| anyhow::anyhow!("{refusal}"))?,
    );
    let routed_bytes: u64 = inv.routed.iter().map(|l| l.whole.bytes()).sum();
    report.bytes_by_owner.insert(
        "coordinator trunk core arenas".into(),
        inv.targets.iter().map(|t| t.bytes() as u64).sum(),
    );
    report
        .bytes_by_owner
        .insert("routed MXFP4 expert weights".into(), routed_bytes);
    if let Some((mtp_core, mtp_experts)) = &inv.mtp {
        if mtp {
            report
                .bytes_by_owner
                .insert("MTP core arena".into(), mtp_core.bytes() as u64);
            report
                .bytes_by_owner
                .insert("MTP MXFP4 experts arena".into(), mtp_experts.bytes() as u64);
        }
    }
    report.spark_rank_share = if routed_bytes == 0 {
        0.0
    } else {
        widest as f64 / routed_bytes as f64
    };
    report.solved_spark_expert_layers = Some(
        inv.routed[onboarded..]
            .iter()
            .map(|l| l.sublayer as u32)
            .filter(|_| sparks > 0)
            .collect(),
    );
    report.speculator = Some(if mtp { "mtp" } else { "off" });

    // Emit structured [UNQUALIFIED_WORK] warnings for feasible unmeasured cells (zero topology allowlists).
    let cell = ServingCell {
        cfg,
        core: input.checkpoint().core_view(),
        rtx: gpus,
        sparks,
        concurrency: slots,
        decode_rows,
        drafted: mtp,
        vision: report.encoder.is_some(),
        kv,
    };
    report.unqualified_work_warnings.extend(cell.unmeasured());

    // Memory-admitted sizing result vs shared serving capability admission check
    // (identical to runtime `options::resolve` + `startup::check`).
    let capability = recipe::check_serving_capabilities(&recipe::ServingRequest {
        gpus,
        sparks,
        has_vision: report.encoder.is_some(),
        kv,
        decode_rows,
        decode_graphs: opts.decode_graphs,
        host_prefix_enabled: host_prefix_req,
        spark_replies: opts.spark_reply_formats,
        prefill_waves: shape.waves,
    });
    report.sizing_admitted = report.fits && report.placement_supported;
    report.native_serving_admitted = report.sizing_admitted && capability.is_ok();
    if let Err(refusal) = capability {
        report.hints.push(cuteafd_loader_plan::plan::Hint {
            what: format!("NemoChonk serving capability refusal: {refusal}"),
            how: "adjust launch options to the admitted NemoChonk serving surface (1x/2x RTX text, fp8/bf16 KV, DECODE_ROWS=64|128, DECODE_GRAPHS=on|off, HOST_CACHE_BYTES=0, uncompressed BF16 Spark replies, 1..=3 prefill waves)".into(),
        });
    }

    let bpt = cache::total_kv_bytes_per_token(cfg, kv, mtp)?;
    let notes = vec![
        format!(
            "NemoChonk shared contract (#962/#967): {gpus} RTX ({}), {sparks} Spark ranks; core={} ({}); \
             pool {} tokens ({bpt} B/tok, GQA_KV_CACHE={}, DRAFT_KV_CACHE={}); C{slots} GDP slots + {marks} device marks \
             ({} B/slot); DECODE_ROWS {decode_rows}; {onboarded} of {} routed MoE blocks onboarded ({})",
            if gpus == 1 {
                "every block on rtx0"
            } else {
                "GDP heads split, DSA blocks alternate whole owners, dense/shared FFN TP2"
            },
            input.checkpoint().core_view().name(),
            inv.core_mode.label(),
            plan.pool_tokens,
            kv.dsa.label(),
            kv.draft.label(),
            slot_bytes,
            inv.routed.len(),
            if gpus == 1 { "whole blocks" } else { "TP2 halves" },
        ),
        if sparks > 0 {
            format!(
                "Spark: LayerShard MXFP4 slices of {} remote MoE blocks; widest rank {:.2} GiB",
                inv.routed.len().saturating_sub(onboarded),
                widest as f64 / GIB
            )
        } else {
            "0 Sparks: all routed MXFP4 expert blocks resident on coordinator RTX GPU(s)".into()
        },
        "Sizing only: NemoChonk remains Planned until the M4 native serving engine and M2/M4 kernel censuses land (#962).".into(),
    ];
    Ok(MemoryLayout {
        devices,
        pool_tokens: plan.pool_tokens,
        waste: Vec::new(),
        notes,
    })
}
