//! Ling-3.2-flash `cuteafd plan --layout` over the shared contract planner
//! (#502 L6). Header-exact inventories in, one joint solve out; every owner
//! is named in [`crate::placement::families::ling3`]. Sizing only: the family
//! stays Planned until the kernels and engine land, so `--require-ready` refuses.
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, HostLayout, Item, ItemLifetime, MemoryLayout};

use super::Model;
use crate::{families::ling3::routed::LingRoutedFormat, plan::experts::ling::LingRoutedCatalog};
use crate::{families::ling3::cache, families::ling3::cache::KdaState, families::ling3::weights, families::ling3::Ling3Config};
use cuteafd_loader_placement::{placement, placement::planner as p, placement::AttentionPlacement};
use crate::placement::families::ling3 as recipe;
use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::MediaMode, plan::ExpertPlacement, plan::PlanInput, plan::PlanReport, plan::SolvedPhaseLedger};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

const GIB: f64 = (1u64 << 30) as f64;

fn empty(notes: Vec<String>) -> MemoryLayout {
    MemoryLayout { devices: Vec::new(), pool_tokens: 0, waste: Vec::new(), notes }
}

/// The header-exact inventories for `gpus` coordinator GPUs and `sparks` Spark ranks.
pub(super) fn inventory(model: &Model, input: &PlanInput, gpus: usize, sparks: usize,
    mode: MediaMode) -> Result<recipe::Inventory> {
    media_inventory(model.cfg(), input, model.has_mtp(), gpus, sparks, mode)
}

/// Share the bundled tower policy between offline sizing and private startup qualification.
pub fn media_inventory(cfg: &Ling3Config, input: &PlanInput, mtp: bool, gpus: usize, sparks: usize,
    mode: MediaMode) -> Result<recipe::Inventory> {
    use crate::families::ling3::vision::{is_vision_tensor, LingVisionPlan, MAX_MERGED_ROWS};
    let mut inventory = header_inventory(cfg, input, mtp, gpus, sparks)?;
    let checkpoint = input.checkpoint();
    if mode == MediaMode::Off || (mode == MediaMode::Auto && cfg.vision.is_none()
        && !checkpoint.tensors.iter().any(|t| is_vision_tensor(&t.meta.name))) {
        return Ok(inventory);
    }
    // Size a single encoder. Auto keeps the bundled tower on Spark 0 whenever
    // expert ranks exist. Explicit requests cannot migrate to a different device.
    let location = match mode {
        MediaMode::Auto if sparks == 0 => p::Location::coordinator(0),
        MediaMode::Rtx(gpu) => {
            let gpu = gpu.unwrap_or(0);
            ensure!(gpu < gpus, "Ling vision RTX {gpu} outside {gpus} GPUs");
            p::Location::coordinator(u8::try_from(gpu)?)
        }
        MediaMode::Auto | MediaMode::Spark(_) => {
            let rank = if let MediaMode::Spark(Some(rank)) = mode { rank } else { 0 };
            ensure!(rank < sparks, "Ling vision Spark {rank} outside {sparks} ranks");
            p::Location { device: p::Device::Spark(u8::try_from(rank)?), domain: p::Domain::Managed }
        }
        MediaMode::Off => unreachable!(),
    };
    let tower = LingVisionPlan::from_headers(&checkpoint.config, checkpoint.tensors.iter().map(|t| &t.meta),
        MAX_MERGED_ROWS)?;
    inventory.vision = Some((location, tower));
    Ok(inventory)
}

/// Text inventory shared with serve-ling3.
pub fn header_inventory(cfg: &Ling3Config, input: &PlanInput, mtp: bool, gpus: usize, sparks: usize)
    -> Result<recipe::Inventory> {
    let checkpoint = input.checkpoint();
    ensure!(checkpoint.missing_shards.is_empty(),
        "Ling owners are header-exact: {} shards are not readable (first {})", checkpoint.missing_shards.len(),
        checkpoint.missing_shards[0]);
    let tensors: Vec<(String, Vec<usize>, u64)> = checkpoint.tensors.iter()
        .map(|t| (t.meta.name.clone(), t.meta.shape.clone(), t.meta.byte_length)).collect();
    // The runtime's own arena: fused MLA/KDA operands and the kv_b head split included.
    let targets = (0..gpus).map(|gpu| WeightArenaLayout::new(format!("ling3.r{gpu}.weights"),
        weights::target_regions(cfg, &tensors, gpu, gpus)?.into_iter().map(|region| (region.name, region.bytes))))
        .collect::<Result<Vec<_>>>()?;
    let exl3 = input.expert_catalog()?.exl3();
    let routed = weights::routed_layers(cfg, &tensors, sparks, exl3)?;
    // The runtime's own NextN arenas on the head GPU: the layer fused like a target MLA layer,
    // and its experts' stacked FP8 planes.
    let mtp = mtp.then(|| -> Result<_> {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        let layer = WeightArenaLayout::new("ling3.mtp.weights", weights::mtp_regions(cfg, &tensors, gpus)?
            .into_iter().map(|region| (region.name, region.bytes)))?;
        let experts = super::read_nextn_experts(checkpoint)?.for_coordinator();
        let experts = WeightArenaLayout::new("ling3.mtp.experts", cuteafd_loader_placement::serving_capacity::fp8_expert_regions(&experts,
            &[cfg.mtp_layer()], 1, 0, Slicing::Padded)?)?;
        Ok((layer, experts))
    }).transpose()?;
    Ok(recipe::Inventory { gpus, sparks, targets, routed, mtp, vision: None, spark_k4: exl3.is_some() })
}

pub(super) fn layout(model: &Model, input: &PlanInput, report: &mut PlanReport, opts: &mut LayoutOptions,
    requested: ExpertPlacement) -> MemoryLayout {
    match solve(model, input, report, opts, requested) {
        Ok(memory) => memory,
        Err(error) => {
            report.refuse_placement(format!("Ling-3.2-flash placement refused: {error:#}"),
                "Use more Spark ranks, automatic RTX onboarding, a supported DECODE_ROWS/MLA_KV_CACHE pair, \
                fewer PREFIX_SLOTS or a larger --spark-memory-cap.");
            empty(vec![format!("{error:#}")])
        }
    }
}

fn solve(model: &Model, input: &PlanInput, report: &mut PlanReport, opts: &mut LayoutOptions,
    requested: ExpertPlacement) -> Result<MemoryLayout> {
    let cfg = model.cfg();
    let gpus = opts.rtx_bytes.len();
    let sparks = requested.spark_ranks();
    report.bytes_by_owner.clear();
    ensure!(matches!(gpus, 1 | 2), "Ling-3.2-flash runs on one or two RTX coordinators, not {gpus}");
    ensure!(sparks <= cfg.moe_intermediate / weights::BLOCK,
        "{sparks} Spark ranks exceed the ten 128-row blocks of a routed expert");
    ensure!(!opts.host_embedding, "Ling-3.2-flash keeps its BF16 embedding on the device (host placement is L8, #506)");
    let attention = report.requested_attention;
    ensure!(attention.is_none_or(|a| a != AttentionPlacement::Context),
        "Ling-3.2-flash has no context-split MLA executor (two RTX split KDA heads and alternate whole MLA owners)");
    // One RTX keeps whole-owned layers (`Heads`); two RTX always run KDA head-split with
    // alternating whole MLA layers (`Layers`). Reject explicit mismatches instead of silently rewriting.
    ensure!(gpus == 1 || attention != Some(AttentionPlacement::Heads),
        "Ling-3.2-flash on two RTX places MLA in alternating whole layers; ATTENTION_PLACEMENT=heads is not an executor (leave it automatic or use layers)");
    ensure!(gpus == 2 || attention != Some(AttentionPlacement::Layers),
        "Ling-3.2-flash on one RTX keeps whole-owned layers; ATTENTION_PLACEMENT=layers requires two RTX coordinator GPUs (leave it automatic or use heads)");
    report.attention_placement = if gpus == 1 { AttentionPlacement::Heads } else { AttentionPlacement::Layers };
    if opts.inventory {
        return Ok(empty(vec!["Ling-3.2-flash inventory: run --layout for the joint owner solve".into()]));
    }
    // Use the same catalog as the arena inventory and worker, independent of report labels.
    let format = LingRoutedCatalog::from_catalog(input.expert_catalog()?)
        .context("Ling placement requires routed class-bank metadata")?.format();
    let limits = super::prefill_limits_for(sparks, format == LingRoutedFormat::Fp8);
    let prefill = cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, opts, sparks, limits)?;
    report.prefill_reserve_rows = Some(prefill.span_rows);
    let shape = p::PrefillShape { rows: prefill.unit_rows, waves: prefill.waves };
    let decode_rows = u64::from(opts.decode_rows.max(1));
    cache::check_record(opts.mla_kv, decode_rows)?;
    let slots = opts.resolved_concurrency("ling3");
    cuteafd_core::concurrency::validate("ling3", slots)?;
    ensure!(opts.state_slots.is_none_or(|n| n == slots), "Ling KDA state slots follow CONCURRENCY ({slots})");
    let state = KdaState::from_storage(opts.kda_state).map_err(anyhow::Error::msg)?;
    let mtp = opts.native_mtp_layers > 0 && model.has_mtp();
    let inv = inventory(model, input, gpus, sparks, report.vision)?;
    ensure!(inv.vision.is_none() || opts.vision_replicas == 1, "Ling sizing requires one vision encoder");

    // Context, retained marks and the host prefix tier.
    let ceiling = cfg.max_position;
    ensure!(opts.context_tokens <= ceiling, "requested context {} exceeds Ling's {ceiling}", opts.context_tokens);
    let context = if opts.context_tokens == 0 { ceiling } else { opts.context_tokens };
    let mark_bytes = cache::prefix_mark_bytes(cfg, gpus, state, opts.mla_kv)?;
    let host_geom = cuteafd_core::prefix::HostCacheGeometry { unit_rows: cache::PAGE_ROWS,
        page_bytes: (0..gpus).map(|gpu| cache::MlaPages::new(cfg, gpu, gpus, opts.mla_kv).page_bytes()).sum(),
        mark_bytes, draft_bytes: 0,
        draft_page_bytes: if mtp { cache::mtp_page_bytes(cfg, opts.mla_kv) } else { 0 } };
    let (total, free) = cuteafd_loader_plan::plan::layout::recipe_host_memory(opts)?;
    let entries = opts.prefix_entries("ling3");
    let host_tier = opts.host_cache_bytes != Some(0);
    let host_prefix = if entries == 0 || !host_tier { None } else {
        let chunk = host_geom.chunk_bytes();
        let quota = host_geom.resolve(opts.host_cache_bytes, context, slots, total, chunk)
            .context("Ling host prefix quota")?;
        (quota > 0).then(|| (quota, chunk.min(quota)))
    };
    let marks = opts.prefix_slots.unwrap_or_else(|| cuteafd_core::prefix::mark_slots_with_host(slots, entries,
        mark_bytes, opts.mimo_prefix_mark_bytes, host_prefix.is_some()));

    let measured = opts.measured_cards("ling3")?;
    let mut budgets: Vec<p::Budget> = match &measured {
        Some(resolved) => {
            let pending: Vec<u64> = resolved.iter().map(|s| s.pending_or_zero()).collect();
            opts.record_measured_card_memory(report, resolved, &pending);
            resolved.iter().enumerate().map(|(gpu, sample)| p::Budget {
                id: format!("rtx{gpu}"),
                locations: vec![p::Location::coordinator(gpu as u8)],
                physical_bytes: sample.physical_bytes,
                logical_bytes: sample.limit_bytes,
                headroom: placement::reserve::gpu("ling3"),
                baseline: p::Baseline::Sampled {
                    free: sample.free_bytes.saturating_sub(pending[gpu]),
                    phase: p::Phase::Load,
                    source: "earlier start pre-weight sample".into(),
                },
            }).collect()
        }
        None => {
            opts.record_planned_card_memory(
                report,
                opts.rtx_bytes.iter().map(|&bytes| (placement::ArchContext::coordinator(bytes, None).context_bytes, 0)),
            );
            opts.rtx_bytes.iter().enumerate()
                .map(|(gpu, &bytes)| recipe::planned_budget(gpu as u8, bytes)).collect()
        }
    };
    budgets.extend((0..sparks).map(|rank| recipe::spark_budget(rank as u8, opts.spark_capacity(rank))));
    let host_headroom = placement::reserve::host(total, placement::reserve::DEFAULT_HOST_FLOOR);
    budgets.push(p::Budget { id: "host".into(), locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: total, logical_bytes: total, headroom: host_headroom,
        baseline: p::Baseline::Sampled { free, phase: p::Phase::Load, source: "host/cgroup MemAvailable".into() } });
    let onboard = match opts.resolve_onboard(inv.routed.len()) {
        Some(placement::Onboard::Layers(count)) => p::Pin::Exact(count as u64),
        _ => p::Pin::Auto,
    };
    let settings = recipe::Settings {
        prefill_members: Default::default(),
        device_sampling: true, target_head: opts.bf16_target_head,
        context: p::Context::resolve(context, (opts.context_tokens > 0).then_some(context)),
        pool: opts.pool_tokens, target: opts.target_pool_tokens, slots, marks, decode_rows, prefill: shape,
        record: opts.mla_kv, state, onboard, mtp_depth: if mtp { opts.native_mtp_layers } else { 0 }, vision: inv.vision.is_some(),
        graphs: opts.decode_graphs, graph_buckets: opts.decode_graph_buckets, host_prefix, replies: opts.spark_reply_formats, spark_ingress: format.spark_ingress(),
        weight_limit: (opts.weight_budget_bytes > 0).then_some(placement::ResidentWeights(opts.weight_budget_bytes)),
        peer_diagnostics: cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
    };
    let plan = recipe::solve(cfg, &inv, &settings, budgets).map_err(|refusal| anyhow::anyhow!("{refusal}"))?;

    // Render: the solved owners per device, the host ledger and the report.
    let onboarded = plan.decisions.onboard_layers.iter().flatten().collect::<std::collections::BTreeSet<_>>().len();
    let mut devices = Vec::new();
    for gpu in 0..gpus {
        let mut items = plan.items(p::Location::coordinator(gpu as u8))?;
        if let Some(resolved) = &measured {
            let sample = &resolved[gpu];
            items.push(Item::new(Category::Runtime, "sampled baseline", "earlier start", sample.occupied_bytes, Basis::Exact));
            let pending = sample.pending_or_zero();
            if pending > 0 {
                items.push(Item::new(Category::Runtime, "pending code", "ling3", pending, Basis::Calibrated));
            }
        } else {
            items.push(Item::new(Category::Runtime, "CUDA context", "sm_120",
                placement::ArchContext::coordinator(opts.rtx_bytes[gpu], None).context_bytes, Basis::Estimated));
        }
        items.extend(placement::reserve::gpu_item("ling3"));
        devices.push(DeviceLayout { kind: DeviceKind::Rtx, index: gpu as u32,
            capacity_bytes: measured.as_ref().map_or(opts.rtx_bytes[gpu], |cards| cards[gpu].limit_bytes),
            worker_budget_bytes: 0, kv_tokens: plan.pool_tokens, items });
    }
    let mut widest = 0u64;
    for rank in 0..sparks {
        let location = p::Location { device: p::Device::Spark(rank as u8), domain: p::Domain::Managed };
        let items = plan.items(location)?;
        widest = widest.max(items.iter().filter(|i| i.category == Category::Experts).map(|i| i.bytes).sum());
        devices.push(DeviceLayout { kind: DeviceKind::Spark, index: rank as u32, capacity_bytes: opts.spark_capacity(rank),
            worker_budget_bytes: opts.spark_capacity(rank), kv_tokens: 0, items });
    }
    let mut host_items = Vec::new();
    for location in [p::Location::HOST, p::Location::PINNED] {
        host_items.extend(plan.items(location)?.into_iter().filter(|i| i.category != Category::Prefix)
            .map(|item| item.with_lifetime(ItemLifetime::PostReadyReserve)));
    }
    let quota = host_prefix.map_or(0, |(quota, _)| quota);
    report.host_budget_bytes = quota;
    report.host_ledger = Some(HostLayout::new(total, free, host_headroom, quota, host_items)
        .context("Ling host ledger overflow")?);
    report.phase_ledger = Some(SolvedPhaseLedger::from(&plan));
    report.onboard_layers = Some(onboarded);
    report.solver_placement = Some(recipe::execution(cfg, &inv, &settings, &plan)
        .map_err(|refusal| anyhow::anyhow!("{refusal}"))?);
    let routed_bytes: u64 = inv.routed.iter().map(|l| l.whole.bytes()).sum();
    report.bytes_by_owner.insert("coordinator target arenas".into(), inv.targets.iter().map(|t| t.bytes() as u64).sum());
    report.bytes_by_owner.insert("routed expert weights".into(), routed_bytes);
    if let Some((_, tower)) = &inv.vision {
        report.bytes_by_owner.insert(tower.weights.id().into(), tower.weights.bytes() as u64);
        report.bytes_by_owner.insert(tower.scratch.id().into(), tower.scratch.bytes() as u64);
        let staging = plan.facts.allocations.iter().find(|a|
            a.id == crate::families::ling3::workspace::IMAGE_UPLOAD_OWNER).context("missing Ling image staging")?;
        report.bytes_by_owner.insert(staging.id.clone(), staging.bytes);
    }
    report.spark_rank_share = if routed_bytes == 0 { 0.0 } else { widest as f64 / routed_bytes as f64 };
    report.solved_spark_expert_layers = Some(inv.routed[onboarded..].iter().map(|l| l.layer as u32)
        .filter(|_| sparks > 0).collect());
    // A fit is a memory result; the descriptor stays Planned, so a release launch stays refused.
    report.sizing_admitted = report.fits && report.placement_supported;
    // A WIP launch runs the layouts `serve-ling3` binds owners for (its startup check refuses the rest).
    let package = report.experts.as_ref().map(|experts| experts.package.as_str());
    let supported_package = matches!(package, Some(super::PACKAGE_EXL3 | super::PACKAGE_FP8));
    // Coordinator decode programs are exported only at DECODE_ROWS 64 and 128 (`options::resolve`),
    // distinct from the Spark class-bank export ceiling (`m80` EXL3 / `m64` FP8).
    let sparks_serve = sparks > 0 && onboarded < inv.routed.len();
    let coordinator_decode_shape_ok = matches!(decode_rows, cache::DECODE_ROWS | cache::WIDE_DECODE_ROWS);
    let spark_decode_rows_ok = if !sparks_serve {
        true
    } else if package == Some(super::PACKAGE_FP8) {
        decode_rows <= cuteafd_core::expert_geometry::LingFixed64::FP8_CAPACITY as u64
    } else {
        decode_rows <= cuteafd_core::expert_geometry::LingFixed64::EXL3_CAPACITY as u64
    };
    let replies_ok = !sparks_serve || !settings.replies.can_compress();
    let routed_partition_ok = (sparks == 0 && onboarded == inv.routed.len()) || sparks_serve;
    let mtp_ok = gpus == 1 || settings.mtp_depth == 0;
    let served = matches!(gpus, 1 | 2) && routed_partition_ok && mtp_ok && inv.vision.is_none()
        && coordinator_decode_shape_ok && spark_decode_rows_ok && replies_ok && !settings.record.is_bms()
        && supported_package;
    report.native_serving_admitted = report.sizing_admitted && served;
    let notes = vec![
        format!("Ling-3.2-flash shared contract (#502 L6): {gpus} RTX ({}), {sparks} Spark ranks; pool {} tokens; \
            C{slots} KDA slots + {marks} device marks ({} each); DECODE_ROWS {decode_rows}; MLA_KV_CACHE {}; \
            {onboarded} of {} routed layers onboarded ({})", if gpus == 1 { "every layer on rtx0" }
            else { "KDA heads split, MLA layers alternate whole owners, dense/shared FFN TP2" },
            plan.pool_tokens, mark_bytes, opts.mla_kv.label(), inv.routed.len(),
            if gpus == 1 { "whole layers" } else { "TP2 halves" }),
        format!("Spark: LayerShard slices of routed layers {}..={}; widest rank {:.1} GiB",
            inv.routed.get(onboarded).map_or(cfg.layers, |l| l.layer), cfg.layers - 1, widest as f64 / GIB),
        "Provisional owners include step workspaces, unmeasured graph layouts, Spark execution outside admitted \
            K4/FP8 class banks and vision scratch, until the ling3 programs publish their census (#503/#505/#506/#508/#510).".into(),
        if served { "serve-ling3 binds this layout for WIP launches; Ling-3.2-flash stays Planned until it is qualified (#506)." }
            else { "Sizing only: serve-ling3 binds 1–2 RTX with EXL3 K4 or official FP8 experts (RTX onboarding + Sparks; zero-Spark only fits tiny fixtures; NextN MTP on 1 RTX), no vision, BMS or compressed replies (#506/#508/#768)." }.into(),
    ];
    Ok(MemoryLayout { devices, pool_tokens: plan.pool_tokens, waste: Vec::new(), notes })
}
