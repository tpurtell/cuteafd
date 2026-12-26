//! Kimi physical-owner admission with checkpoint residency and shared native allocation layouts.
use super::{Model, RoutedWeights};
use crate::families::kimi_k3::pmul;
use anyhow::Context;
use crate::{families::kimi_k3::allocation, families::kimi_k3::core};
use crate::{placement::families::kimi, placement::families::kimi::ExpertProfile, placement::families::kimi::FixedOwner, placement::families::kimi::KimiRecipe, placement::families::kimi::SparkOwner, placement::families::kimi::tp2_arenas, placement::families::kimi::whole_arenas};
use cuteafd_loader_placement::placement::*;
use cuteafd_loader_plan::{plan::Component, plan::ExpertPlacement, plan::PlanReport};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout};

const GIB: u64 = 1 << 30;
const COMPILED_CAPACITY: u64 = crate::families::kimi_k3::COMPILED_CONTEXT as u64;
const PAGE: u64 = 64;
const WHOLE: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };
const MODES: &[LayerMode] = &[LayerMode::HeadSplit, LayerMode::ContextSplit,
    LayerMode::Whole { gpu: 0, ffn: FfnMode::Split }, LayerMode::Whole { gpu: 1, ffn: FfnMode::Split }];
/// Prefill lanes the Spark transport serves (one QP endpoint each).
const LANES: u64 = 1;

pub(super) fn layout(model: &Model, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut PlanReport, opts: &mut cuteafd_loader_plan::plan::layout::LayoutOptions,
    requested: ExpertPlacement) -> MemoryLayout {
    if opts.host_embedding {
        report.refuse_placement("Kimi does not support --embedding-placement host".into(),
            "Use --embedding-placement gpu (EMBEDDING=gpu); the serving embedding is GPU-resident.");
        return MemoryLayout { devices: Vec::new(), pool_tokens: 0, waste: Vec::new(), notes: Vec::new() };
    }
    let limits = cuteafd_loader_plan::plan::Family::prefill_limits(&super::KIMI_K3);
    let prefill = match cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, opts, requested.spark_ranks(), limits) {
        Ok(prefill) => prefill,
        Err(error) => return cuteafd_loader_plan::plan::layout::unsupported_prefill(report, error),
    };
    let shape = prefill.units();
    let admitted = shape;
    report.prefill_reserve_rows = Some(prefill.span_rows);
    let rows = prefill.span_rows as usize;
    let unit = prefill.unit_rows as usize;
    let cfg = model.cfg();
    report.tp2_dflash = Some(opts.tp2_dflash);
    let ranks = requested.spark_ranks();
    let gpus = opts.rtx_bytes.len();
    let decode_rows = opts.decode_rows as usize;
    let mut memory = MemoryLayout { devices: Vec::new(), pool_tokens: 0, waste: Vec::new(), notes: vec![
        "Kimi K3 header lower bound: coordinator workspaces/graphs not charged; NOT serving admission".into(),
        "Spark budgets are offline estimates (including an explicit override), not load/steady census-qualified admission".into(),
    ] };
    report.bytes_by_owner.clear();
    // One owner runs whole MLA layers, so its convention is Heads; a pair
    // resolves auto to Context.
    let attention = if gpus == 1 { report.requested_attention.unwrap_or(AttentionPlacement::Heads) }
        else { crate::families::kimi_k3::resolve_attention(report.requested_attention, gpus) };
    report.attention_placement = attention;
    let context = if opts.context_tokens == 0 { cfg.max_position as u64 } else { opts.context_tokens };
    memory.notes.push(format!("Kimi API max context: {context} tokens; compiled max context: {COMPILED_CAPACITY} tokens"));
    if context > COMPILED_CAPACITY {
        report.refuse_placement(format!("Kimi context {context} exceeds compiled capacity {COMPILED_CAPACITY}"),
            "Lower --max-context-tokens to at most 1M; the pool must cover the selected context extent.");
        return memory;
    }
    let context_split = attention == AttentionPlacement::Context;
    if !model.complete {
        report.refuse_placement("Kimi K3 placement cannot infer fit from missing safetensors headers".into(),
            "Place every shard's header locally (nest replicate) or plan from a complete snapshot.");
        return memory;
    }
    let Some(routed_codec) = model.routed else {
        report.refuse_placement("Kimi checkpoint lacks routed expert storage evidence".into(),
            "Provide the routed expert index and headers for the selected core view.");
        return memory;
    };
    let pmul = routed_codec == RoutedWeights::Pmul1xF16K1p5;
    let experts = *model.bytes.get(&Component::RoutedExpert).unwrap_or(&0);
    let routed_layers = cfg.dense.iter().filter(|d| !**d).count() as u64;
    let layer_bytes = experts / routed_layers;
    if !matches!(gpus, 1 | 2) || (gpus == 2 && !opts.head_split) {
        report.refuse_placement("Kimi K3 requires one owner or two GPUs with split KDA and FFNs".into(),
            "Use --rtx 1 or --rtx 2 with head split enabled.");
        return memory;
    }
    let head_rank = gpus - 1;
    let modes = if gpus == 1 { &[WHOLE][..] } else { MODES };
    let requested_pool = opts.pool_tokens.filter(|n| *n > 0);
    let edge = |c| *model.bytes.get(&c).unwrap_or(&0);
    let embedding = edge(Component::Embedding);
    let head = if let Some(head) = model.core.fp8_head().expect("validated FP8 head geometry") {
        head.bytes().expect("validated FP8 head extent")
    } else { model.core.projections.get(core::HEAD_STEM)
        .map_or(edge(Component::LmHead), |p| p.resident_bytes(1).expect("validated core dimensions")) };
    let residency = model.coordinator;
    if !model.core.projections.is_empty() {
        memory.notes.push(format!("Kimi K6 core: {} header-native projections; payload + H128 scale vectors charged without BF16 expansion",
            model.core.projections.len()));
    }
    if model.core.shared_pmul_k2 {
        let shared = cuteafd_loader_placement::plan::exlr8::v4::SharedPmulK2Layout::for_rank(0, gpus).expect("validated TP1/TP2");
        memory.notes.push(format!(
            "Kimi EXLR8-v4 shared experts: {routed_layers} MoE layers native K2 pmul1x-f16 ({} units/rank, {} B/layer/rank, {} B total/rank); packed quantized storage with zero BF16 expansion",
            shared.units.len(),
            shared.bytes(),
            shared.bytes() as u64 * routed_layers,
        ));
    }
    let mla_weights: u64 = model.mla.iter().map(|r| r.split + r.replicated).sum();
    report.bytes_by_owner.insert("coordinator text weights".into(), embedding + head + residency.split + residency.replicated + mla_weights);
    report.bytes_by_owner.insert("routed expert weights".into(), experts);
    let slots = opts.resolved_state_slots("kimi_k3");
    // The one choice of KV records: validate actual drafter config and the shared qualified
    // integer-KV setup contract before manifest loading or context-program admission so untested
    // setups and drafter/ring mismatches surface their named diagnostics first.
    // When no drafter snapshot is present (drafter OFF), any supported DRAFT_KV_CACHE is ignored.
    let formats = match (|| -> anyhow::Result<_> {
        use crate::{families::kimi_k3::records::DraftKv, families::kimi_k3::records::KvFormats, families::kimi_k3::records::resolve_draft_kv_from_snapshot};
        let draft = match opts.kimi_drafter_snapshot.as_deref() {
            None => {
                cuteafd_core::resolve_active_mla_draft_kv(
                    "Kimi", opts.kimi_mla_draft_kv, cuteafd_core::ResolvedMlaDrafter::Absent)?;
                DraftKv::Absent
            }
            Some(snapshot) => resolve_draft_kv_from_snapshot(snapshot, opts.kimi_mla_draft_kv)?,
        };
        KvFormats::new(opts.mla_kv, draft)
    })() {
        Ok(formats) => formats,
        Err(error) => {
            report.refuse_placement(format!("Kimi KV format refused: {error:#}"),
                "Check MLA_KV_CACHE / DRAFT_KV_CACHE and the selected drafter checkpoint.");
            return memory;
        }
    };
    if let Err(error) = formats.require_qualified_setup(crate::families::kimi_k3::records::IntegerKvSetup {
        is_k31: cfg.dsa.is_some(),
        has_split_core: model.core.has_split_core(),
        gpus,
        attention,
        decode_rows,
    }) {
        report.refuse_placement(format!("{error:#}"),
            "Use a qualified Kimi integer KV setup (DECODE_ROWS<=64, 2-RTX auto/context attention, K3.1 or K3 compact core) or bf16/fp8 KV.");
        return memory;
    }
    let path = opts.workspace_manifest.as_deref().unwrap_or_else(||
        std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
    let pmul_programs = if pmul {
        let checked = (|| -> anyhow::Result<_> {
            super::pmul_source(input.checkpoint().view.as_ref().context("PMUL1x selected view")?, opts.spark_reply_formats)?;
            pmul::deployment_programs(path)
        })();
        match checked {
            Ok((rtx, spark, roles)) => {
                report.pmul_roles = Some(roles);
                Some((rtx, spark))
            },
            Err(error) => {
                report.refuse_placement(format!("Kimi PMUL1x role admission refused: {error:#}"),
                    "Supply the matching native union program inventories for the selected roles.");
                return memory;
            }
        }
    } else { None };
    // Header-only diagnostics remain available without installed artifacts. An
    // explicit package or a serving image must supply a complete allocation ledger.
    let manifest = if path.is_file() {
        match input.manifest(path) {
            Ok(value) => Some(value),
            Err(error) => { report.refuse_placement(format!("Kimi package inventory refused: {error:#}"),
                "Supply the matching PROGRAMS.json through --workspace-manifest."); return memory; }
        }
    } else if opts.workspace_manifest.is_some() {
        report.refuse_placement("Kimi explicit workspace manifest is missing".into(), "Supply the installed PROGRAMS.json.");
        return memory;
    } else { None };
    if let Err(error) = match &manifest {
        Some(manifest) => formats.require_installed(manifest),
        None if formats.is_integer() => Err(anyhow::anyhow!("Kimi integer KV records need the installed PROGRAMS.json")),
        None => Ok(()),
    } {
        report.refuse_placement(format!("Kimi KV programs refused: {error:#}"),
            "Use a build that exports these records' Kimi programs, or BF16 or FP8 KV records.");
        return memory;
    }
    let context_layout = if context_split {
        let layout = (|| -> anyhow::Result<_> {
            let manifest = manifest.as_ref().context("Kimi context requires PROGRAMS.json")?;
            let banks = if rows <= decode_rows { 1 } else { rows.div_ceil(unit) };
            crate::families::kimi_k3::context::ContextLayout::from_manifest_for_config_rows(manifest, opts.mla_kv,
                context as usize, unit, banks, &cfg, decode_rows)
        })();
        match layout {
            Ok(layout) => Some(layout),
            Err(error) => {
                report.refuse_placement(format!("Kimi context program admission refused: {error:#}"),
                    &format!("Install PROGRAMS.json with {}.",
                        crate::families::kimi_k3::context::program_names_for_config_rows(opts.mla_kv, &cfg, decode_rows).join(", ")));
                return memory;
            }
        }
    } else { None };
    let context_buffers = context_layout.as_ref().map_or_else(ContextBuffers::default, |layout| layout.buffers());
    if context_split {
        let staging = |extent: u64| 2 * extent.div_ceil(PAGE) * opts.mla_kv.page_bytes(64, PAGE as usize) as u64;
        memory.notes.push(format!("Kimi context gathered-prefill staging per GPU: configured {context} tokens = {} B ({:.4} GiB); \
            compiled cap {COMPILED_CAPACITY} tokens = {} B ({:.4} GiB); two full-history planes, independent of logical pool tokens",
            staging(context), staging(context) as f64 / GIB as f64,
            staging(COMPILED_CAPACITY), staging(COMPILED_CAPACITY) as f64 / GIB as f64));
    }
    let (host_total, host_available) = match cuteafd_loader_plan::plan::layout::planner_host_memory(
        opts.host_memory, cuteafd_loader_plan::plan::layout::HostMemorySample::Raw) {
        Ok(host) => host,
        Err(error) => { report.refuse_placement(format!("Kimi host inventory refused: {error:#}"), "Supply host memory capacity."); return memory; }
    };
    let state = cfg.kda_layers() as u64 * (cfg.kda_state_bytes() + cfg.kda_conv_bytes()) * slots / gpus as u64;
    let mark_bytes = cfg.kda_layers() as u64 * (cfg.kda_state_bytes() + cfg.kda_conv_bytes()) / gpus as u64;
    let host_active = opts.prefix_entries("kimi_k3") > 0 && {
        let geom = cuteafd_core::prefix::HostCacheGeometry {
            unit_rows: PAGE,
            page_bytes: 1,
            mark_bytes: gpus as u64 * mark_bytes,
            draft_bytes: 0,
            draft_page_bytes: u64::from(opts.kimi_drafter_snapshot.is_some()),
        };
        geom.host_tier_active(opts.host_cache_bytes, host_total, geom.chunk_bytes())
    };
    let legacy_marks = opts.prefix_slots.unwrap_or_else(|| cuteafd_core::prefix::mark_slots_with_host(
        opts.resolved_concurrency("kimi_k3"), opts.prefix_entries("kimi_k3"), gpus as u64 * mark_bytes, opts.mimo_prefix_mark_bytes,
        host_active));
    let mut mark_demands = (0..gpus).map(|gpu| Demand::new(gpu as u8, Category::Prefix,
        "Kimi exact KDA marks", mark_bytes, Basis::Formula)).collect::<Vec<_>>();
    let mut fixed = Vec::new();
    for demand in &mark_demands {
        let mut demand = demand.clone();
        let Some(bytes) = demand.bytes.checked_mul(legacy_marks) else {
            report.refuse_placement("Kimi mark reservation overflow".into(), "Reduce prefix retention.");
            return memory;
        };
        demand.bytes = bytes;
        fixed.push(demand);
    }
    // Weight upload extents come from checkpoint geometry, not executable
    // workspace metadata. Header-only forecasts retain the same physical owners.
    let final_tap = (|| -> anyhow::Result<bool> {
        let Some(snapshot) = &opts.kimi_drafter_snapshot else { return Ok(false) };
        let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
        let stream = cuteafd_loader_plan::draft_representation::DraftHiddenStream::from_config(&raw)?;
        Ok(stream == cuteafd_loader_plan::draft_representation::DraftHiddenStream::AttnRes
            && raw["dflash_config"]["target_layer_ids"].as_array().is_some_and(|taps|
                taps.iter().any(|tap| tap.as_u64() == cfg.layers.checked_sub(1).map(|last| last as u64))))
    })();
    let globals = match final_tap.and_then(|final_tap|
        crate::families::kimi_k3::weight_layout::GlobalLayout::ranks_with_core(cfg, &model.core, gpus)?
            .into_iter().map(|layout| layout.with_final_attn_res(cfg, final_tap)).collect::<anyhow::Result<Vec<_>>>()) {
        Ok(value) => value, Err(error) => {
            report.refuse_placement(format!("Kimi packed global inventory refused: {error:#}"), "Check checkpoint global geometry."); return memory;
        }
    };
    for gpu in 0..gpus as u8 {
        fixed.push(globals[usize::from(gpu)].demand().expect("validated global extent"));
        fixed.push(Demand::new(gpu, Category::Kv, format!("KDA FP32 state + BF16 conv, {slots} slots, {} heads", cfg.kda_heads / gpus), state, Basis::Formula));
    }
    let measured = match opts.measured_cards("kimi_k3") {
        Ok(measured) => measured,
        Err(error) => {
            report.refuse_placement(error.to_string(), "Pass a valid PreWeight Kimi K3 card memory sample matching --rtx.");
            return memory;
        }
    };
    let mut baseline = match &measured {
        Some(cards) => cards.iter().map(|c| Baseline::Measured { free_bytes: c.free_bytes }).collect(),
        None => vec![Baseline::Planned { context_bytes: 0, loaded_bytes: 0 }; gpus],
    };
    let mut card_code_bytes = vec![0u64; gpus];
    let mut tp2_workspace = [0; 2];
    let mut pmul_rtx = None;
    let mut shaped = Vec::new();
    if let Some(manifest) = &manifest {
        let extra = (|| -> anyhow::Result<_> {
            // Speculative verify graphs replay at each exact width up to the drafter's block.
            let verify = opts.kimi_drafter_snapshot.as_ref().map(|snapshot| -> anyhow::Result<usize> {
                let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
                if cuteafd_loader_plan::draft_representation::is_dspark(&raw) {
                    Ok(cuteafd_loader_plan::formats::block_dspark::BlockDsparkConfig::from_json(&raw)?.block + 1)
                } else { Ok(cuteafd_loader_plan::formats::dflash::MlaDflashConfig::from_json(&raw)?.block) }
            }).transpose()?.unwrap_or(0);
            let attention_heads = if matches!(attention, AttentionPlacement::Heads | AttentionPlacement::Context)
                && gpus == 2 { 48 } else { 96 };
            let mut demands = allocation::baseline_demands_for_ranks_rows(cfg, manifest, rows, shape, context as usize,
                usize::try_from(slots)?, verify, &model.core, matches!(attention, AttentionPlacement::Heads | AttentionPlacement::Context),
                ranks, gpus, opts.resolved_spark_reply_format(false), attention_heads, decode_rows, opts.decode_graphs)?;
            let mut lane = allocation::NativeLaneLayout::for_ranks_with_decode_rows(cfg, rows, unit, context as usize,
                allocation::NativeScratch::from_manifest_for_config_rows(manifest, cfg, gpus, decode_rows)?, gpus, decode_rows)?;
            if cfg.dsa.is_some() {
                lane = lane.with_sparse_mla_rows(attention_heads, allocation::sparse_mla_chunk_rows(manifest, decode_rows)?)?.with_dsa(cfg,
                    allocation::DsaScratch::from_manifest_rows(manifest, decode_rows)?)?
                    .with_live_projection_rows(attention_heads, gpus)?;
            }
            demands.retain(|d| d.group != "Kimi lane 0 native operands");
            if let Some(context) = &context_layout {
                // Validate the context key inventory; the graph reserve is the
                // configured arena, charged once by the recipe.
                allocation::graphs_with_context(cfg, 1, unit, usize::try_from(slots)?, verify,
                    gpus, |_, _| true, |layer| cfg.attention[layer] == crate::families::kimi_k3::config::KimiAttention::Mla,
                    Some(context.decode()))?;
            }
            let native_manifest = input.programs_manifest(path)?;
            let native = model.core.native_programs(unit, decode_rows, gpus, Some(&native_manifest))?;
            let programs = formats.charged_programs_from_manifest(
                manifest,
                crate::families::kimi_k3::records::ProgramChargeScope {
                    is_k31: cfg.dsa.is_some(),
                    has_split_core: model.core.has_split_core(),
                    gpus,
                    decode_rows,
                },
                &native.programs,
            )?;
            for rank in 0..gpus {
                if let Some(cards) = &measured {
                    let sample = &cards[rank];
                    let arch = sample.arch_context();
                    let code = cuteafd_loader_placement::placement::inventory::loaded_code_allowance("kimik3", "exl3", gpus == 2,
                        rank as u8, arch, Some(&programs));
                    let pending = sample.resolve_pending_code(code, arch.context_bytes);
                    card_code_bytes[rank] = pending;
                    demands.push(allocation::code_demand(rank, pending, gpus)?);
                } else {
                    let arch = ArchContext::for_device("sm_120", opts.rtx_bytes[rank]);
                    let code = cuteafd_loader_placement::placement::inventory::loaded_code_allowance("kimik3", "exl3", gpus == 2,
                        rank as u8, arch, Some(&programs));
                    baseline[rank] = Baseline::Planned { context_bytes: arch.context_bytes, loaded_bytes: 0 };
                    card_code_bytes[rank] = code.bytes;
                    demands.push(allocation::code_demand(rank, code.bytes, gpus)?);
                }
            }
            if model.core.shared_pmul_k2 {
                match cuteafd_ffi::pmul_k2::check_manifest(manifest, gpus)? {
                    cuteafd_ffi::pmul_k2::ManifestStatus::Complete => {}
                    cuteafd_ffi::pmul_k2::ManifestStatus::Absent => {
                        memory.notes.push(format!(
                            "Kimi EXLR8-v4 shared K2 AOT exports (kimi_pmul1x_k2_shared_* for TP{gpus}) absent from {}; memory admission is exact from pmul_k2_contract.py, runtime serve requires #395 AOT exports",
                            path.display()
                        ));
                    }
                }
            }
            if model.core.has_split_core() {
                // The baseline already includes the full peer receive allocation.
                let charges = core::CoreCharges::from_package_with_native_rows(cfg, &model.core, rows, unit,
                    manifest, &native_manifest, gpus, decode_rows)?;
                let mut stages = model.core.split_stages(core::package_lane_extents_with_base(manifest, cfg, rows, unit, gpus, &lane)?,
                    unit, gpus, cfg.dense_intermediate);
                stages.extend(model.core.native_stages_from_manifest(&native_manifest, rows, unit, decode_rows, gpus)?);
                stages.extend(model.core.shared_k2_stages(rows, unit, gpus)?);
                lane = lane.with_core_stages(stages)?;
                for rank in 0..gpus {
                    let extra_requests = charges.projection[rank].as_ref().map(|layout|
                        layout.storage().map(|storage| storage.owners.values().copied().collect::<Vec<_>>()))
                        .transpose()?.unwrap_or_default();
                    shaped.push(kimi::ShapedOwner::Lane { rank: rank as u8, lane: 0,
                        layout: lane.clone(), extra_requests });
                }
            } else {
                if model.core.shared_pmul_k2 {
                    lane = lane.with_core_stages(model.core.shared_k2_stages(rows, unit, gpus)?)?;
                }
                shaped.extend((0..gpus).map(|rank| kimi::ShapedOwner::Lane { rank: rank as u8,
                    lane: 0, layout: lane.clone(), extra_requests: Vec::new() }));
            }
            if opts.onboard != Some(OnboardSetting::Layers(0)) {
                let bytes = match routed_codec {
                    RoutedWeights::Pmul1xF16K1p5 => {
                        let layout = cuteafd_loader_placement::plan::exlr8::residency::pmul1x::PmulRankData::layout(1, gpus, 0)?;
                        let buffers = pmul::RtxBuffers::new(layout.unit_limit(), unit, decode_rows)?;
                        pmul_rtx = Some(buffers);
                        u64::try_from(buffers.bytes()?)?
                    }
                    RoutedWeights::Exl3(codebook) => {
                        let package = allocation::expert_package_for_ranks_codebook(path, gpus, codebook)?;
                        allocation::expert_workspace_for_ranks_with(&package, unit, gpus, |path| input.manifest(path))?
                    }
                };
                tp2_workspace = [bytes; 2];
            }
            Ok(demands)
        })();
        match extra {
            Ok(demands) => {
                fixed.extend(demands);
            },
            Err(error) => { report.refuse_placement(format!("Kimi package admission refused: {error:#}"),
                "Supply the installed program and workspace manifests for the selected expert format."); return memory; }
        }
        memory.notes[0] = "Kimi shared runtime allocation ledger; the bounded graph reserve is charged once as a configured per-device arena".into();
    } else if model.core.has_split_core() {
        report.refuse_placement("Kimi compact core requires installed workspace inventory".into(),
            "Supply the matching PROGRAMS.json through --workspace-manifest.");
        return memory;
    } else {
        // Header-only forecasts have no native workspace inventory. The fixed
        // intake depends only on the prefill shape and transport topology.
        match allocation::spark_demand_on(shape, 0, ranks, head_rank as u8, opts.resolved_spark_reply_format(false)) {
            Ok(demand) => fixed.push(demand),
            Err(error) => {
                report.refuse_placement(format!("Kimi Spark intake refused: {error:#}"),
                    "Supply supported Spark endpoint geometry.");
                return memory;
            }
        }
    }
    let inventory = (|| -> anyhow::Result<_> {
        let catalog = input.expert_catalog()?;
        if ranks == 0 { return Err(kimi::LOCAL_ONLY_REFUSAL.into()); }
        let working = SparkWorkingSet { rtx_layers: vec![], spark_layers: cfg.dense.iter().enumerate()
            .filter_map(|(layer, dense)| (!dense).then_some(layer)).collect(), spark_ranks: ranks, prefill_lanes: LANES };
        let rings = cuteafd_loader_plan::plan::layout::configured_spark_rings()?;
        let endpoints = [cuteafd_core::SparkEndpoint { ring_depth: None, capacity: unit as u32,
            ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None }];
        let budget = opts.spark_capacities(ranks).into_iter().max().unwrap_or(0);
        if let Some((_, programs)) = &pmul_programs {
            let mut spark = pmul::spark_budget(catalog, programs, &working, &endpoints, rings, budget,
                admitted.unit_rows, admitted.waves, decode_rows as u64)?;
            spark.rank_budgets = opts.spark_capacities(ranks);
            let costs = pmul::rtx_costs(catalog, cfg.layers, gpus)?.into_iter().map(|pair| {
                [pair[0], pair.get(1).copied().unwrap_or_default()]
            }).collect();
            return Ok((spark, costs, rings));
        }
        let mut spark = SparkBudgetInventory::exl3(catalog, &working, &endpoints, rings, budget,
            crate::families::kimi_k3::spark::reserve_bytes_for_rows(ranks, admitted.waves, admitted.unit_rows, decode_rows as u64)?)?;
        spark.rank_budgets = opts.spark_capacities(ranks);
        let manifest = catalog.exl3().ok_or_else(|| anyhow::anyhow!("Kimi TP2 requires EXL3 headers"))?;
        let mut costs = vec![[Bytes2::default(); 2]; cfg.layers];
        for &layer in &working.spark_layers {
            for rank in 0..gpus {
                costs[layer][rank].resident = manifest.resident_arena_bytes(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), gpus, rank, false)?;
            }
        }
        Ok((spark, costs, rings))
    })();
    let (spark_budget, costs, rings) = match inventory {
        Ok(value) => value,
        Err(error) => {
            report.refuse_placement(format!("Kimi header inventory refused: {error:#}"), "Provide complete checkpoint headers for the selected routed expert format.");
            return memory;
        }
    };
    let draft = opts.kimi_drafter_snapshot.as_ref().map(|snapshot| -> anyhow::Result<_> {
        use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, draft_representation::GlmDraftRepresentation, formats::dflash::MlaDflashConfig};
        use crate::families::kimi_k3::draft::DraftLayout;
        let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
        let slots = usize::try_from(slots)?;
        // Live admission resolves all drafter variants on the head owner.
        let draft_sms = opts.coordinator_sms(head_rank) as usize;
        let layout = if cuteafd_loader_plan::draft_representation::is_dspark(&raw) {
            anyhow::ensure!(!opts.tp2_dflash,
                "block dSpark uses physical GQA head splits, not TP2_DFLASH");
            // Its rings are GQA planes (`draft_kv_cache`); an integer DRAFT_KV_CACHE names MLA records.
            cuteafd_core::resolve_active_mla_draft_kv(
                "Kimi",
                opts.kimi_mla_draft_kv,
                cuteafd_core::ResolvedMlaDrafter::NonMla { kind: "block dSpark", supported: "GQA planes (bf16, fp8)" },
            )?;
            let representation=if opts.kimi_draft_fp8 { GlmDraftRepresentation::Fp8Only }
                else { GlmDraftRepresentation::Bf16Only };
            if gpus==2 && opts.draft_context_window==0 && cuteafd_loader_plan::formats::block_dspark::BlockDsparkConfig::from_json(&raw)?.window.is_some() {
                let rank=|rank|cuteafd_loader_plan::formats::block_dspark::BlockDsparkRuntimeLayout::for_rank_representation(snapshot,
                    slots,slots.min(8),draft_sms,&format!("kimi/draft/{rank}"),
                    opts.draft_kv_cache,rank,2,head_rank,representation);
                DraftLayout::BlockTp2 { ranks:Box::new([rank(0)?,rank(1)?]),lead:head_rank }
            } else {
                DraftLayout::Block(cuteafd_loader_plan::formats::block_dspark::BlockDsparkRuntimeLayout::with_context(snapshot,
                    slots,slots.min(8),draft_sms,&format!("kimi/draft/{head_rank}"),opts.draft_kv_cache,representation,
                    usize::try_from(context)?,slots.checked_mul(usize::try_from(context)?).context("block draft pool overflow")?,opts.draft_context_window)?)
            }
        } else {
            anyhow::ensure!(opts.draft_context_window==0,"DRAFT_CONTEXT_WINDOW requires a Kimi block DSpark drafter");
            let draft = MlaDflashConfig::from_json(&raw)?;
            anyhow::ensure!(!opts.tp2_dflash || gpus == 2,
                "Kimi TP2 DFlash requires two physical coordinator GPUs");
            let representation = if opts.kimi_draft_fp8 { GlmDraftRepresentation::Fp8Only }
                else { GlmDraftRepresentation::Bf16Only };
            DraftLayout::Mla(draft.serving_runtime_layout(representation, GlmDraftCapacity::new(slots, slots.min(8), draft.block)?,
                usize::try_from(context)?,slots.checked_mul(usize::try_from(context)?).context("draft pool overflow")?,
                draft_sms,0,opts.kimi_mla_draft_kv)?.with_context_split(opts.tp2_dflash)?)
        };
        anyhow::ensure!(layout.draft_kv() == formats.draft(), "Kimi drafter layout differs from the launch's KV records");
        match &layout {
            DraftLayout::Block(local)=>{ local.validate_projection_programs(manifest.as_ref().context("block dSpark requires installed projection inventory")?)?; }
            DraftLayout::BlockTp2 { ranks,.. }=>{ for local in ranks.iter() {
                local.validate_projection_programs(manifest.as_ref().context("block TP2 requires installed projection inventory")?)?;
            } }
            DraftLayout::Mla(_)=>{}
        }
        anyhow::ensure!(layout.target_hidden() == cfg.hidden && layout.target_vocab() == cfg.vocab_size
            && layout.target_taps().iter().all(|&layer| layer < cfg.layers),
            "Kimi drafter target geometry differs from checkpoint");
        fixed.extend(crate::families::kimi_k3::draft::bridge_demands(&layout, rows, gpus)?);
        // A K6 vocabulary head has no BF16 operand to borrow: the drafter owns
        // a head-only K6 scratch on the head rank.
        if let Some(manifest) = &manifest {
            if let Some(mut demand) = crate::families::kimi_k3::core::draft_head_demand(&model.core,
                layout.capacity().block_rows, &manifest["families"]["dense_trellis_k6"])? {
                demand.gpu = head_rank as u8;
                fixed.push(demand);
            }
        }
        if model.core.native.contains_key(core::HEAD_STEM) {
            let programs = input.programs_manifest(path)?;
            if let Some(mut demand) = core::draft_fp8_head_demand(&model.core, &programs)? {
                demand.gpu = head_rank as u8;
                fixed.push(demand);
            }
        }
        for per_mark in layout.window_mark_demands(head_rank as u8)? {
            if legacy_marks>0 {
                let mut total=per_mark.clone();
                total.bytes=total.bytes.checked_mul(legacy_marks).context("Kimi draft mark overflow")?;
                fixed.push(total); mark_demands.push(per_mark);
            }
        }
        Ok(layout)
    }).transpose();
    let draft = match draft {
        Ok(layout) => layout,
        Err(error) => {
            report.refuse_placement(format!("Kimi native MLA draft inventory refused: {error:#}"),
                "Provide a supported MLA DFlash2 checkpoint and matching native representation.");
            return memory;
        }
    };
    let record = opts.mla_kv.page_bytes(64, PAGE as usize) as u64;
    let prefill = cuteafd_loader_placement::placement::planner::PrefillShape { rows: shape.unit_rows, waves: shape.waves };
    let routed = cfg.dense.iter().filter(|dense| !**dense).count();
    let fabricated = (|| -> anyhow::Result<_> {
        use crate::families::kimi_k3::config::KimiAttention;
        use crate::families::kimi_k3::weight_layout::LayerLayout;
        let mut modes = Vec::with_capacity(cfg.layers);
        let mut layer_attention = Vec::with_capacity(cfg.layers);
        let mut records = vec![0u64; gpus];
        let mut records_by_layer = Vec::with_capacity(cfg.layers);
        for layer in 0..cfg.layers {
            let mla = cfg.attention[layer] == KimiAttention::Mla;
            let weights = if gpus == 1 {
                ModeBytes { whole: LayerLayout::ranks_with_core(cfg, layer, WHOLE, &model.core, 1)?[0].bytes()? as u64,
                    split: [0; 2] }
            } else {
                let split = LayerLayout::pair_with_core(cfg, layer, LayerMode::HeadSplit, &model.core)?;
                let mut halves = [0; 2];
                for rank in 0..gpus {
                    halves[rank] = split[rank].attention_bytes()? as u64;
                    let fixed_weights = split[rank].bytes()? as u64 - halves[rank];
                    fixed.push(Demand::new(rank as u8, Category::Weights,
                        format!("Kimi layer {layer} TP2 FFN/residual/router/latent"),
                        fixed_weights, Basis::Exact).with_resident_weights(ResidentWeights(fixed_weights)));
                }
                ModeBytes { split: halves, whole: if mla {
                    LayerLayout::pair_with_core(cfg, layer, LayerMode::Whole { gpu: 0, ffn: FfnMode::Split }, &model.core)?[0].attention_bytes()? as u64
                } else { 0 } }
            };
            // Resolved once here; the recipe never flips a layer to fit.
            let mode = if gpus == 1 { WHOLE } else if mla {
                match attention {
                    AttentionPlacement::Context => LayerMode::ContextSplit,
                    AttentionPlacement::Heads => LayerMode::HeadSplit,
                    AttentionPlacement::Layers => LayerMode::Whole { gpu: 0, ffn: FfnMode::Split },
                }
            } else { LayerMode::HeadSplit };
            if mla {
                let mut units = [0u64; 2];
                match mode {
                    LayerMode::Whole { gpu, .. } => {
                        units[usize::from(gpu)] = record;
                        records[usize::from(gpu)] += record;
                    }
                    _ => for rank in 0..gpus {
                        units[rank] = record;
                        records[rank] += record;
                    },
                }
                records_by_layer.push(units);
            } else {
                records_by_layer.push([0; 2]);
            }
            modes.push(mode);
            layer_attention.push(weights);
        }
        Ok((modes, layer_attention, records, records_by_layer))
    })();
    let (modes, layer_attention, mut records_per_page, records_by_layer) = match fabricated {
        Ok(value) => value,
        Err(error) => { report.refuse_placement(format!("Kimi packed layer inventory refused: {error:#}"),
            "Check checkpoint layer geometry."); return memory; }
    };
    if gpus == 2 && attention == AttentionPlacement::Layers {
        // One page of one MLA layer; the Recipe activates it on its owner.
        records_per_page = vec![record; gpus];
    }
    let onboard = opts.resolve_onboard(routed).unwrap_or(Onboard::Auto);
    let counts: Vec<usize> = match onboard {
        Onboard::Auto => (0..=routed).collect(),
        Onboard::Layers(count) if count <= routed => vec![count],
        Onboard::Layers(count) => {
            report.refuse_placement(format!("Kimi --rtx-expert-layers {count} exceeds {routed} routed layers"),
                "Use a count no greater than the routed layer count.");
            return memory;
        }
    };
    let halves = spark_budget.layers.iter().map(|&layer| costs[layer]).collect::<Vec<_>>();
    let arenas = if gpus == 2 {
        tp2_arenas(&counts, tp2_workspace, &halves)
    } else {
        whole_arenas(&counts, tp2_workspace[0], &halves.iter().map(|pair| pair[0]).collect::<Vec<_>>())
    };
    let arenas = match arenas {
        Ok(value) => value,
        Err(error) => { report.refuse_placement(format!("Kimi expert arena inventory refused: {error}"),
            "Check the routed expert arena costs."); return memory; }
    };
    let mut spark = Vec::new();
    let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0)
        .expect("zero-arena reserve cannot overflow");
    for rank in 0..ranks {
        let Some(owners) = spark_budget.overhead[rank].checked_sub(runtime) else {
            report.refuse_placement("Spark overhead excludes startup reserve".into(),
                "Keep actual owners separate from the replaceable startup reserve.");
            return memory;
        };
        for &count in &counts {
            let active = count < spark_budget.layers.len();
            let load = match spark_budget.load_at(rank, count) {
                Ok(load) => load,
                Err(error) => { report.refuse_placement(format!("Kimi Spark source census: {error:#}"),
                    "Supply the selected rank source inventory."); return memory; }
            };
            let experts = match spark_budget.resident_at(rank, count) {
                Ok(bytes) => bytes,
                Err(error) => { report.refuse_placement(format!("Kimi Spark resident census: {error:#}"),
                    "Supply the selected rank arena extent."); return memory; }
            };
            spark.push(SparkOwner { load, count, rank, experts,
                runtime: if active { runtime } else { 0 },
                overhead: if active { owners } else { 0 } });
        }
    }
    let fixed_owners = fixed.iter().map(FixedOwner::ready).collect::<Vec<_>>();
    if let Some(layout) = context_layout {
        shaped.push(kimi::ShapedOwner::Context { layout });
    }
    let peer_row_bytes = if context_split {
        context_buffers.query_row_bytes.saturating_add(context_buffers.partial_row_bytes)
    } else { 0 };
    let page_rows = if modes.iter().any(|mode| *mode == LayerMode::ContextSplit) { PAGE * 2 } else { PAGE };
    let mut facts = cuteafd_loader_placement::placement::PoolFacts::new(cuteafd_loader_placement::placement::planner::Context::resolve(context, (opts.context_tokens > 0).then_some(opts.context_tokens)),
        requested_pool, PAGE);
    // Whole-layer placements may give all MLA to either owner. Sum memory
    // against the checkpoint's total record slope to bound every legal cut.
    facts.memory = vec![cuteafd_loader_placement::placement::PoolMemory {
        available_bytes: opts.rtx_bytes[..gpus].iter().sum(),
        bytes_per_unit: cfg.mla_layers() as u64 * opts.mla_kv.page_bytes(64, PAGE as usize) as u64,
    }];
    facts.target = opts.target_pool_tokens;
    let pool = match cuteafd_loader_placement::placement::prepare_pool(facts) {
        Ok(pool) => pool,
        Err(error) => { report.refuse_placement(format!("Kimi pool policy: {error}"),
            "Supply consistent KV target, min and max bounds."); return memory; }
    };
    let ceiling = pool.maximum_tokens();
    let maximum_pages = ceiling.div_ceil(page_rows);
    // The drafter's window marks and full-context pages size the host tier below
    // (`kimi::host_prefix_geometry`); an inventory it cannot state refuses here.
    if let Some(Err(error)) = draft.as_ref().map(|layout| layout.window_mark_bytes()
        .and_then(|_| layout.draft_page_bytes())) {
        report.refuse_placement(format!("Kimi draft window inventory refused: {error:#}"),
            "Supply a supported native drafter window layout.");
        return memory;
    }
    let draft_layout = draft.clone();
    let block_tp2 = matches!(draft,Some(crate::families::kimi_k3::draft::DraftLayout::BlockTp2 { .. }));
    let draft = match &draft {
        Some(layout) => match kimi::draft_layout_facts(layout, page_rows, maximum_pages, head_rank as u8) {
            Ok(value) => Some(value),
            Err(error) => { report.refuse_placement(format!("Kimi native MLA draft inventory refused: {error:#}"),
                "Provide a supported MLA DFlash2 checkpoint and matching native representation."); return memory; }
        },
        None => None,
    };
    let first_moe = spark_budget.layers.first().copied().unwrap_or(cfg.layers);
    let mut kinds = Vec::new();
    if cfg.attention.iter().any(|kind| *kind == crate::families::kimi_k3::config::KimiAttention::Mla) {
        kinds.push(AttentionClass::Mla);
    }
    if cfg.attention.iter().any(|kind| *kind != crate::families::kimi_k3::config::KimiAttention::Mla) {
        kinds.push(AttentionClass::Kda);
    }
    let links = match kimi::production_links(head_rank as u8, ranks, LANES, prefill,
        rings, opts.spark_reply_formats) {
        Ok(links) => links,
        Err(error) => { report.refuse_placement(format!("Kimi transport owners refused: {error}"),
            "Supply supported Spark endpoint geometry."); return memory; }
    };
    let pmul_host = if pmul {
        match input.expert_catalog().and_then(|catalog| pmul::coordinator_host(catalog, gpus, &spark_budget.layers)) {
            Ok(owners) => owners,
            Err(error) => { report.refuse_placement(format!("PMUL1x coordinator upload census: {error:#}"),
                "Supply the selected header and host source inventory."); return memory; }
        }
    } else { Vec::new() };
    let mut recipe = KimiRecipe {
        pmul_host, pmul_rtx, pool,
        vision: None,
        expert_usage: kimi::usage_geometry(cfg, opts.expert_usage),
        context, gpus, placement: attention, attention: modes,
        prefill, lanes: LANES, spark_links: ranks > 0,
        hop_spec: HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: cfg.hidden as u64 * 2,
            rows: if manifest.is_some() { unit as u64 } else { 0 },
            lanes: if manifest.is_some() { LANES } else { 0 },
            entry_gpu: 0, head_gpu: head_rank as u8,
            terminal: if gpus == 1 { TerminalHome::AttentionOwner } else { TerminalHome::Replicated } },
        peer_row_bytes, maximum_pages,
        records_per_page, records_by_layer,
        index_bytes_per_page: cfg.dsa.map_or(0, |index| PAGE * (index.head_dim + 4) as u64),
        layer_attention, first_moe,
        kinds,
        experts: Some(ExpertProfile { layers: spark_budget.layers.clone(),
            destination: if gpus == 2 { vec![0, 1] } else { vec![0] },
            counts, rank_sets: if ranks > 0 { vec![(0..ranks as u8).collect()] } else { Vec::new() } }),
        arenas, spark, links, draft, fixed: fixed_owners, shaped, owners: Vec::new(),
    };
    if let Err(error) = recipe.arena_padding(cfg, &model.core) {
        report.refuse_placement(format!("Kimi packed arena inventory refused: {error:#}"),
            "Provide complete selected native weight extents.");
        return memory;
    }
    if let Some(layout) = &draft_layout {
        if let Err(error) = recipe.draft_homes(layout, &model.core) {
            report.refuse_placement(format!("Kimi draft homes refused: {error:#}"), "Supply native full-head geometry.");
            return memory;
        }
    }
    if let Err(error) = recipe.blas_owners(if model.core.get_weight("language_model.lm_head").is_some() {
        cuteafd_loader_placement::placement::planner::serving::BlasHead::Native } else { opts.bf16_target_head }) {
        report.refuse_placement(format!("Kimi BLAS owners refused: {error}"), "Supply supported native head geometry.");
        return memory;
    }
    let occupied: Vec<u64> = match &measured {
        Some(cards) => {
            if manifest.is_none() {
                for (rank, sample) in cards.iter().enumerate() {
                    let pending = sample.pending_or_zero();
                    card_code_bytes[rank] = pending;
                    if pending > 0 {
                        if let Ok(demand) = allocation::code_demand(rank, pending, gpus) {
                            recipe.fixed.push(FixedOwner::ready(&demand));
                        }
                    }
                }
            }
            opts.record_measured_card_memory(report, cards, &card_code_bytes);
            cards.iter().map(|sample| sample.occupied_bytes).collect()
        }
        None => {
            let planned_ctx = (0..gpus).map(|rank| match baseline[rank] {
                cuteafd_loader_placement::placement::Baseline::Planned { context_bytes, loaded_bytes } => {
                    (context_bytes.saturating_add(loaded_bytes), card_code_bytes[rank])
                }
                _ => (0, card_code_bytes[rank]),
            });
            opts.record_planned_card_memory(report, planned_ctx);
            vec![0u64; gpus]
        }
    };
    for (rank, baseline) in baseline.iter().enumerate() {
        if let cuteafd_loader_placement::placement::Baseline::Planned { context_bytes, loaded_bytes } = baseline {
            recipe.fixed.push(FixedOwner { rank: rank as u8, category: Category::Runtime,
                group: allocation::CONTEXT_ESTIMATE.into(), bytes: context_bytes.saturating_add(*loaded_bytes),
                weights: 0, lifetime: cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT, basis: Basis::Estimated });
        }
    }
    let sparks = opts.spark_capacities(ranks);
    let host_quota = (|| -> anyhow::Result<u64> {
        if opts.host_cache_bytes == Some(0) || opts.mimo_prefix_entries == 0 { return Ok(0); }
        let cache = cuteafd_loader_plan::plan::FamilyModel::cache_geometry(model, cuteafd_loader_placement::serving_capacity::CacheOptions {
            coordinator_ranks: gpus, attention_placement: Some(attention), mla_kv: opts.mla_kv, ..Default::default()
        })?.context("Kimi host cache geometry")?;
        let page_bytes = cache.ranks.iter().map(|rank| rank.persistent_unit_bytes).sum::<u64>();
        let mark_bytes = cache.ranks.iter().map(|rank| rank.retained_mark_bytes).sum::<u64>();
        let geometry = kimi::host_prefix_geometry(page_bytes, mark_bytes, draft_layout.as_ref())?;
        anyhow::ensure!(geometry.unit_rows == PAGE as u64, "Kimi host prefix unit rows");
        geometry.resolve(opts.host_cache_bytes, context, opts.resolved_concurrency("kimi_k3"),
            host_total, geometry.chunk_bytes()).context("Kimi retained host prefix quota")
    })();
    let host_quota = match host_quota {
        Ok(bytes) => bytes,
        Err(error) => { report.refuse_placement(format!("Kimi host prefix refused: {error:#}"), "Disable host retention or supply a supported quota."); return memory; }
    };
    recipe.owners.push(kimi::host_prefix_owner(host_quota, maximum_pages));
    let scoring_bytes = match kimi::host_scoring_bytes(rows.min(decode_rows), rows, cfg.vocab_size) {
        Ok(bytes) => bytes,
        Err(error) => { report.refuse_placement(error.to_string(), "Use supported scoring dimensions."); return memory; }
    };
    let (landing, pinned_wave) = match recipe.add_selector(rows.min(decode_rows), cfg.vocab_size, opts.kimi_device_sampling) {
        Ok(bytes) => bytes,
        Err(error) => { report.refuse_placement(error.to_string(), "Use supported selector dimensions."); return memory; }
    };
    recipe.owners.push(kimi::host_scoring_owner(scoring_bytes, maximum_pages));
    recipe.owners.push(kimi::host_upload_owner(maximum_pages));
    match kimi::stream_slab_owners_with_block(gpus,maximum_pages,
        block_tp2) {
        Ok(owners) => recipe.owners.extend(owners),
        Err(error) => { report.refuse_placement(format!("Kimi stream slab owners refused: {error}"),
            "Use supported coordinator stream counts."); return memory; }
    }
    match kimi::native_load_owners(&model.core, gpus, maximum_pages) {
        Ok(owners) => recipe.owners.extend(owners),
        Err(error) => { report.refuse_placement(format!("Kimi native load owners refused: {error:#}"),
            "Supply supported native attention source geometry."); return memory; }
    }
    let card_caps: Vec<(u64, u64)> = match &measured {
        Some(cards) => cards.iter().map(|c| (c.physical_bytes, c.limit_bytes)).collect(),
        None => opts.rtx_bytes.iter().map(|&bytes| (bytes, bytes)).collect(),
    };
    let mut budgets = match kimi::budgets(&card_caps,
        cuteafd_loader_placement::placement::reserve::gpu("kimi_k3"), &occupied, &sparks) {
        Ok(value) => value,
        Err(error) => { report.refuse_placement(format!("Kimi physical budgets refused: {error}"),
            "Check the requested card capacities."); return memory; }
    };
    budgets.push(kimi::host_budget(host_total, host_available));
    recipe.vision = match cuteafd_loader_plan::placement::still_encoder::StillEncoder::planned(input.checkpoint(),
        report.vision, opts.vision_replicas, &budgets,
        opts.media_cache_bytes.unwrap_or((8 << 30).min(host_total / 20))) {
        Ok(vision) => vision,
        Err(error) => { report.refuse_placement(format!("Kimi bundled vision inventory refused: {error:#}"),
            "Supply the bundled MoonViT3d tensors or use --vision off."); return memory; }
    };
    report.host_budget_bytes = host_quota;
    let mut host_items = vec![cuteafd_core::memory_layout::host_table_item("Kimi host scoring logits", scoring_bytes),
        cuteafd_core::memory_layout::host_table_item("Kimi token selector landing", landing),
        cuteafd_core::memory_layout::host_table_item("Kimi reusable H2D staging (estimated)", kimi::HOST_UPLOAD_BYTES)];
    if pinned_wave != 0 {
        host_items.push(cuteafd_core::memory_layout::host_table_item("Kimi target sampler staging", pinned_wave));
    }
    for (lane, link) in recipe.links.iter().enumerate() {
        for (location, &bytes) in link.envelope() {
            if matches!(*location, cuteafd_loader_placement::placement::planner::Location::HOST | cuteafd_loader_placement::placement::planner::Location::PINNED) {
                host_items.push(cuteafd_core::memory_layout::host_table_item(format!("Kimi lane {lane} transport {location:?}"), bytes));
            }
        }
    }
    report.host_ledger = cuteafd_core::memory_layout::HostLayout::new(host_total, host_available,
        cuteafd_loader_placement::placement::reserve::host(host_total, cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR), host_quota, host_items);
    let resolved = recipe.admit(kimi::request(cuteafd_loader_placement::placement::planner::Context::resolve(context, (opts.context_tokens > 0).then_some(opts.context_tokens)), requested_pool, onboard, prefill,
        cuteafd_loader_placement::placement::planner::Operation::Serving, ResidentWeights(opts.weight_budget_bytes), opts.spark_reply_formats), budgets);
    let mut vision_items = vec![Vec::new(); ranks];
    let onboarded = match resolved {
        Ok(selection) => {
            report.encoder = recipe.vision.as_ref().and_then(|vision| vision.admitted(&selection.solved));
            report.phase_ledger = Some(cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&selection.solved));
            for (rank, items) in vision_items.iter_mut().enumerate() {
                *items = selection.solved.items(cuteafd_loader_placement::placement::planner::Location {
                    device: cuteafd_loader_placement::placement::planner::Device::Spark(rank as u8),
                    domain: cuteafd_loader_placement::placement::planner::Domain::Managed }).unwrap_or_default().into_iter()
                    .filter(|item| item.group.starts_with("vision ") || item.group == "PMUL1x retained rank and program identity").collect();
            }
            let served = selection.solved.request.context.served(selection.solved.pool_tokens);
            memory.notes.retain(|note| !note.starts_with("Kimi API max context:"));
            memory.notes.push(format!("Kimi API max context: {served} tokens; compiled max context: {COMPILED_CAPACITY} tokens"));
            if context_split {
                memory.notes.retain(|note| !note.starts_with("Kimi context gathered-prefill staging"));
                let staging = |extent: u64| 2 * extent.div_ceil(PAGE) * opts.mla_kv.page_bytes(64, PAGE as usize) as u64;
                memory.notes.push(format!("Kimi context gathered-prefill staging per GPU: configured {served} tokens = {} B ({:.4} GiB); \
                    compiled cap {COMPILED_CAPACITY} tokens = {} B ({:.4} GiB); two full-history planes, bounded by served context and pool",
                    staging(served), staging(served) as f64 / GIB as f64,
                    staging(COMPILED_CAPACITY), staging(COMPILED_CAPACITY) as f64 / GIB as f64));
            }
            let placed = &selection.placement;
            memory.notes.push(format!("Kimi retained prefix marks are a fixed charge: {legacy_marks} slots per rank"));
            memory.notes.push(format!("Kimi selected RTX expert layers: {}; retained marks: {}", placed.onboard_layers, legacy_marks));
            memory.pool_tokens = placed.pool_tokens;
            report.attention_placement = placed.attention_placement;
            for gpu in 0..gpus {
                let mut device = DeviceLayout { kind: DeviceKind::Rtx, index: gpu as u32, capacity_bytes: opts.rtx_bytes[gpu], worker_budget_bytes: 0,
                    items: placed.items[gpu].clone(), kv_tokens: placed.pool_tokens };
                // The solver subtracts the named reserve from availability, not from its item ledger.
                device.items.extend(cuteafd_loader_placement::placement::reserve::gpu_item("kimi_k3"));
                let owned = placed.layers.iter().enumerate().filter_map(|(layer, assignment)|
                    matches!(assignment.mode, LayerMode::Whole { gpu: owner, .. } if usize::from(owner) == gpu).then_some(layer))
                    .collect::<Vec<_>>();
                let categories = device.by_category();
                memory.notes.push(format!("RTX{gpu}: owned MLA layers {owned:?}; weights {} B, KV/state {} B, total {} B, \
                    reserved {} B, remaining {} B",
                    categories.get(&Category::Weights).unwrap_or(&0) + categories.get(&Category::Embedding).unwrap_or(&0),
                    categories.get(&Category::Kv).unwrap_or(&0), device.used_bytes(), cuteafd_loader_placement::placement::reserve::gpu("kimi_k3"), device.free_bytes()));
                memory.devices.push(device);
            }
            memory.notes.push(format!("MLA latent {} B/token over {} layers; {} placement, KDA and FFNs on {gpus} physical owner(s); \
                pool {} tokens with {} routed layers on RTX ({:.2} GiB each)", opts.mla_kv.page_bytes(64, PAGE as usize) / PAGE as usize * cfg.mla_layers(),
                cfg.mla_layers(), placed.attention_placement, placed.pool_tokens, placed.onboard_layers, layer_bytes as f64 / GIB as f64));
            let onboarded = placed.onboard_layers;
            report.solver_placement = Some(selection.placement);
            onboarded
        }
        Err(error) => {
            report.refuse_placement(format!("Kimi K3 coordinator admission refused: {error}"),
                "Coordinator text weights are 105.7 GiB BF16; free KV room by placement, not a smaller pool floor.");
            return memory;
        }
    };
    // Sparks: resident slices of the routed layers left on them, plus the
    // shared runtime residual, latent-width (3584) I/O and selected expert workspace.
    let working = SparkWorkingSet { rtx_layers: Vec::new(), spark_layers: spark_budget.layers[onboarded..].to_vec(), spark_ranks: ranks, prefill_lanes: LANES };
    if let Some((rtx, spark)) = &pmul_programs {
        // Startup warms coordinator code before solving onboarding. Workers
        // bind the segments pair only for buffered prefill.
        if opts.onboard != Some(OnboardSetting::Layers(0)) {
            report.pmul_artifact_bytes.insert(rtx.role().name(), rtx.artifact_bytes(false));
        }
        if !working.spark_layers.is_empty() {
            report.pmul_artifact_bytes.insert(spark.role().name(), spark.artifact_bytes(admitted.waves > 1));
        }
    }
    for rank in 0..ranks {
        let resident = spark_budget.resident[rank][onboarded..].iter().sum::<u64>();
        let mut device = DeviceLayout { kind: DeviceKind::Spark, index: rank as u32, capacity_bytes: opts.spark_capacity(rank), worker_budget_bytes: opts.spark_capacity(rank),
            kv_tokens: 0, items: vec![Item::new(Category::Experts, if pmul { "PMUL1x packed rank weights, signs, scales and static descriptors" }
                else { "routed experts (balanced H128, replicated 3584 rotations)" },
                model.expert_formats.join("+"), resident, Basis::Exact)] };
        let load = match spark_budget.load_at(rank, onboarded) {
            Ok(load) => load,
            Err(error) => { report.refuse_placement(format!("Kimi Spark source census: {error:#}"),
                "Supply the selected rank source inventory."); return memory; }
        };
        if load.arena_padding != 0 {
            device.items.push(Item::new(Category::Experts, "PMUL1x Spark carveout backing tail",
                "2 MiB physical mapping", load.arena_padding, Basis::Exact));
        }
        let rings = cuteafd_loader_plan::plan::layout::worker_rings(rings, LANES as usize);
        // EXL3 and PMUL both include the intake planes in their execution owners.
        let io = working.rank_io(rank, cuteafd_core::ExpertGeometry::KIMI_K3, unit as u32, false, rings)
            .map(|io| cuteafd_loader_plan::plan::layout::charge_spark_transport(&mut device, io));
        if let Err(error) = io {
            report.refuse_placement(format!("Kimi K3 Spark rank {rank} I/O: {error}"), "Fix the Spark ring geometry.");
        }
        let owners = if pmul && !working.spark_layers.is_empty() {
            (|| -> anyhow::Result<()> {
                let exec = crate::families::kimi_k3::spark::pmul_executions(admitted.waves, admitted.unit_rows, decode_rows as u64)?;
                let limit = cuteafd_loader_plan::plan::layout::spark_slots::pmul_unit_limit(&working, rank)?;
                cuteafd_loader_plan::plan::layout::spark_slots::charge_pmul_owners(&mut device, &exec, limit)
            })()
        } else { kimi_owners(&mut device, &working, admitted.unit_rows, admitted.waves, decode_rows as u64) };
        if let Err(error) = owners {
            report.refuse_placement(format!("Kimi Spark execution owners: {error:#}"), "Use a supported wave count.");
        }
        device.items.extend(vision_items[rank].clone());
        memory.devices.push(device);
    }
    memory.notes.push(format!("Spark budget {} B/rank includes rank-specific header arenas, endpoint I/O, runtime residual and typed execution owners (one prefill scratch, {} x {}-row units)",
        spark_budget.budget, admitted.waves, admitted.unit_rows));
    memory
}

#[cfg(test)]
mod program_tests {
    use super::*;

    #[test]
    fn k31_module_census_keeps_shared_and_native_numerics_in_every_core_view() {
        use crate::{families::kimi_k3::records::DraftKv, families::kimi_k3::records::KvFormats, families::kimi_k3::records::ProgramChargeScope, families::kimi_k3::records::program_families};
        let formats = KvFormats::new(cuteafd_core::MlaKvLayout::Fp8, DraftKv::Absent).unwrap();
        let mut entries = vec![
            serde_json::json!({"name":"kimik3_rmsnorm_h7168", "scratch_bytes_at_capacity":{"scratch":16}}),
            serde_json::json!({"name":"kimik31_index_producer_m64", "scratch_bytes_at_capacity":{"scratch":32}}),
            serde_json::json!({"name":"kimik31_sparse_mla_h96_m64", "scratch_bytes_at_capacity":{"scratch":64}}),
            serde_json::json!({"name":"glmf_index_topk_decode_m64", "scratch_bytes_at_capacity":{"scratch":256}}),
            serde_json::json!({"name":"kimi_pmul1x_k1p5_coordinator_decode_a16"}),
        ];
        // Populate the exact unprefixed split programs for 1x/2x at 64 rows so manifest validation succeeds.
        let mut split_seed = std::collections::BTreeSet::new();
        for gpus in [1usize, 2] {
            for is_k31 in [false, true] {
                split_seed.extend(formats.split_programs(ProgramChargeScope {
                    is_k31, has_split_core: true, gpus, decode_rows: 64,
                }).unwrap());
            }
        }
        for name in split_seed {
            entries.push(serde_json::json!({"name": name, "scratch_bytes_at_capacity": {}}));
        }
        let manifest = serde_json::json!({"programs": entries});
        for dsa in [false, true] {
            let base = ProgramSet::from_manifest(&manifest, program_families(dsa));
            assert_eq!(base.names.len(), 1 + usize::from(dsa) * 2);
            assert_eq!(base.scratch.iter().map(|(_, bytes)| bytes).sum::<u64>(), 16 + u64::from(dsa) * 96);
            assert!(!base.names.iter().any(|name| name.starts_with("glmf_")));
            for has_split_core in [false, true] {
                for gpus in [1usize, 2] {
                    let scope = ProgramChargeScope { is_k31: dsa, has_split_core, gpus, decode_rows: 64 };
                    let expected_split = formats.split_programs(scope).unwrap().len();
                    let programs = formats.charged_programs_from_manifest(&manifest, scope, &[]).unwrap();
                    assert!(programs.names.iter().any(|name| name == "kimik3_rmsnorm_h7168"));
                    for name in ["kimik31_index_producer_m64", "kimik31_sparse_mla_h96_m64"] {
                        assert_eq!(programs.names.iter().any(|selected| selected == name), dsa);
                    }
                    assert_eq!(programs.names.iter().any(|name| name == "mla_rank_norm_kv576_fp8_m4096"),
                        has_split_core && !dsa);
                    assert_eq!(programs.names.iter().any(|name| name == "kda_fused_h96_m64"), gpus == 1);
                    assert_eq!(programs.names.iter().any(|name| name == &format!("kda_core_h{}_m64", 96 / gpus)),
                        has_split_core);
                    assert!(!programs.names.iter().any(|name| name.starts_with("glmf_") || name.starts_with("kimi_pmul1x_")));
                    assert_eq!(programs.names.len(), 1 + usize::from(dsa) * 2 + expected_split);
                }
            }
        }
        // Dropping kda_output_h96 must fail closed for 1-GPU while keeping 2-GPU valid.
        let mut without_out = manifest;
        without_out["programs"].as_array_mut().unwrap().retain(|p| p["name"] != "kda_output_h96");
        let err = formats.charged_programs_from_manifest(&without_out,
            ProgramChargeScope { is_k31: false, has_split_core: false, gpus: 1, decode_rows: 64 }, &[]).unwrap_err();
        assert!(format!("{err:#}").contains("kda_output_h96"), "{err:#}");
        formats.charged_programs_from_manifest(&without_out,
            ProgramChargeScope { is_k31: false, has_split_core: false, gpus: 2, decode_rows: 64 }, &[]).unwrap();
    }
}

/// Kimi's typed owners, the same sum its pre-placement reserve charges.
fn kimi_owners(device: &mut DeviceLayout, working: &SparkWorkingSet, unit_rows: u64, waves: u64, decode_rows: u64) -> anyhow::Result<()> {
    if !working.selected_ranks().contains(&(device.index as usize)) { return Ok(()); }
    crate::families::kimi_k3::spark::charge(device, working.spark_ranks,
        &crate::families::kimi_k3::spark_executions_for_rows(waves, unit_rows, decode_rows)?)
}
