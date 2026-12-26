//! Offline counterpart of the target's exact live allocation recipe.
use super::{
    admission::{self, MarkRule, RuntimeInputs},
    Model,
};
use cuteafd_loader_placement::placement::*;
use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::ExpertPlacement, plan::MediaMode, plan::PlanInput, plan::PlanReport};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout};

#[derive(Debug, thiserror::Error)]
#[error("Step-5 executor does not support {0}")]
struct Unsupported(&'static str);

pub(super) fn layout(
    model: &Model,
    input: &PlanInput,
    report: &mut PlanReport,
    opts: &mut LayoutOptions,
    requested: ExpertPlacement,
) -> Result<MemoryLayout> {
    ensure!(
        model.complete,
        "Step-5 admission requires complete safetensors headers; missing safetensors headers"
    );
    let nvfp4 = model.formats.iter().any(|f| f == "nvfp4-g16-w4a4");
    let exl3 = model.is_exl3();
    let coordinators = opts.rtx_bytes.len();
    let spark_ranks = requested.spark_ranks();
    let format = if exl3 { "exl3" } else if nvfp4 { "nvfp4" } else { "fp8" };
    let package = if exl3 { format!("step5:{}", model.exl3_package().context("Step-5 EXL3 expert tiers")?) }
        else { format!("step5:{format}") };
    if spark_ranks > 0 {
        cuteafd_loader_placement::plan::experts_core::spark_recipe(&package, 1536, spark_ranks)?;
    }
    ensure!(
        exl3 || nvfp4 || model.formats.iter().any(|f| f == "fp8-block128"),
        Unsupported("BF16 routed experts: no native BF16 expert execution kernel; use FP8, NVFP4 or EXL3 expert tensors")
    );
    ensure!(matches!(coordinators, 1 | 2),
        Unsupported("more than two coordinator GPUs; native execution owns one or two ranks"));
    ensure!(
        opts.head_split
            && report
                .requested_attention
                .is_none_or(|a| a == AttentionPlacement::Heads),
        Unsupported("attention placement other than heads: SWA uses split heads and CSA uses whole owners")
    );
    ensure!(
        !opts.host_embedding
            && opts.drafter_bytes == 0
            && report.audio == MediaMode::Off,
        Unsupported("host embedding, external draft or audio owners")
    );
    let shape = cuteafd_loader_plan::plan::layout::resolve_prefill(input, report, opts, spark_ranks,
        cuteafd_loader_plan::plan::Family::prefill_limits(&super::STEP5))?;
    let checked_rows = usize::try_from(shape.unit_rows)?;
    // Hop lanes, return slots and Spark owner units.
    let waves = usize::try_from(shape.waves)?;

    let sequences = usize::try_from(opts.resolved_concurrency("step5"))?;
    ensure!(
        opts.state_slots.is_none_or(|n| n == sequences as u64),
        Unsupported("sequence-slot mismatch")
    );
    ensure!(
        opts.prefix_slots.is_none(),
        Unsupported("explicit prefix slots; use mark entries/budget")
    );
    let context = if opts.context_tokens == 0 {
        model.cfg.max_context
    } else {
        opts.context_tokens
    };
    let path = opts
        .workspace_manifest
        .as_deref()
        .unwrap_or_else(|| std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
    let manifest = input.manifest(path)
        .context("Step-5 native admission requires its matching PROGRAMS.json")?;
    let typed_manifest = input.programs_manifest(path)?;
    let contract = super::coordinator::CoordinatorContract::from_model(input.checkpoint(), model)?;
    let native_selection = super::native::NativeSelection::resolve(&contract, &model.cfg, coordinators,
        opts.native_mtp_layers, checked_rows, Some(&typed_manifest))?;
    ensure!(
        manifest["capacities"]["max_context"] == model.cfg.max_context,
        "Step-5 exports require the checkpoint's 1M compiled extent"
    );
    let prefixes = super::native::program_prefixes(coordinators == 2);
    let mut programs = ProgramSet::from_manifest(&manifest, prefixes);
    programs.names.retain(|name| opts.step5_kv.program_enabled(name));
    programs.scratch.retain(|(name, _)| opts.step5_kv.program_enabled(name));
    native_selection.augment_programs(&mut programs);
    let entries = manifest["programs"]
        .as_array()
        .context("Step-5 program manifest lacks entries")?;
    for prefix in prefixes {
        for op in [
            "hidden_norm",
            "final_norm",
            "residual_bf16",
            "residual_f32",
            "swa_attention",
            "csa_attention",
            "region_compress",
            "region_scores",
            "region_selection",
            "region_commit",
            "sliding_commit",
            "attn_q",
            "attn_kv",
            "attn_gate",
            "attn_out",
            "router",
            "dense_gate_up",
            "dense_down",
            "shared_gate_up",
            "shared_down",
        ] {
            let name = format!("{prefix}_{op}");
            let entry = entries
                .iter()
                .find(|p| p["name"] == name)
                .with_context(|| format!("Step-5 missing native export {name}"))?;
            ensure!(
                entry["capacity_rows"]
                    .as_u64()
                    .is_some_and(|n| n >= checked_rows as u64),
                "Step-5 export {name} cannot hold live rows {checked_rows}"
            );
        }
    }
    let catalog = input.expert_catalog()?;
    let package = match catalog.exl3() {
        Some(manifest) => manifest.package_name("step5"),
        None => catalog.fp8().context("Step-5 requires native FP8, NVFP4 or EXL3 expert headers")?
            .format().package_name("step5"),
    };
    let measured = opts.measured_cards("step5")?;
    let mut code = Vec::new();
    let inventory = Inventory {
        gpus: match &measured {
            Some(resolved) => resolved
                .iter()
                .enumerate()
                .map(|(rank, sample)| {
                    let arch = sample.arch_context();
                    let allowance = inventory::loaded_code_allowance(
                        "step5",
                        &package,
                        coordinators == 2,
                        rank as u8,
                        arch,
                        Some(&programs),
                    );
                    let pending = sample.resolve_pending_code(allowance, arch.context_bytes);
                    code.push(pending);
                    GpuBudget {
                        capacity_bytes: sample.limit_bytes,
                        reserve_bytes: cuteafd_loader_placement::placement::reserve::gpu("step5"),
                        baseline: Baseline::Measured {
                            free_bytes: sample.effective_free_bytes(),
                        },
                    }
                })
                .collect(),
            None => opts
                .rtx_bytes
                .iter()
                .enumerate()
                .map(|(rank, &capacity_bytes)| {
                    let arch = ArchContext::coordinator(capacity_bytes, None);
                    let allowance = inventory::loaded_code_allowance(
                        "step5",
                        &package,
                        coordinators == 2,
                        rank as u8,
                        &arch,
                        Some(&programs),
                    );
                    code.push(allowance.bytes);
                    GpuBudget {
                        capacity_bytes,
                        reserve_bytes: cuteafd_loader_placement::placement::reserve::gpu("step5"),
                        baseline: Baseline::Planned {
                            context_bytes: arch.context_bytes,
                            loaded_bytes: 0,
                        },
                    }
                })
                .collect(),
        },
        spark_ranks,
        peer_access: coordinators == 2,
    };
    match &measured {
        Some(resolved) => opts.record_measured_card_memory(report, resolved, &code),
        None => opts.record_planned_card_memory(
            report,
            opts.rtx_bytes.iter().enumerate().map(|(rank, &cap)| {
                (ArchContext::coordinator(cap, None).context_bytes, code[rank])
            }),
        ),
    }
    let mut inputs = RuntimeInputs { vision: None, spark_owners: Vec::new(), spark_bytes: opts.spark_capacities(spark_ranks), graph_layout: crate::serving_capacity::step5_graphs::Step5GraphLayout::resolve(
            &catalog, &contract, coordinators, spark_ranks), decode_graphs: opts.decode_graphs, host: super::admission::HostInputs::from_contract(&contract, coordinators,
            cuteafd_loader_plan::plan::layout::recipe_host_memory(opts)?, opts.host_cache_bytes, 8 << 30)?, resident_weight_limit: Some(ResidentWeights(opts.weight_budget_bytes)), spark_reply_formats: opts.spark_reply_formats,
                full_format: opts.step5_kv.full, kv_format: opts.step5_kv.sliding, bf16_target_head: opts.bf16_target_head,
        inventory,
        rows: usize::try_from(shape.span_rows)?,
        decode: super::decode::DecodeShape::for_rows(opts.decode_rows as usize)?,
        waves,
        unit: checked_rows,
        sequences,
        context, serving_context: cuteafd_loader_placement::placement::planner::Context::resolve(context, (opts.context_tokens > 0).then_some(opts.context_tokens)),
        requested_pool: opts.pool_tokens, target_pool: opts.target_pool_tokens,
        marks: MarkRule {
            lanes: sequences,
            entries: usize::try_from(opts.prefix_entries("step5"))?,
            budget_bytes: opts.mimo_prefix_mark_bytes,
            host: opts.host_cache_bytes != Some(0),
        },
        peer_diagnostics: false,
        pending_code: code,
        onboard: super::admission::OnboardInputs::new(input.expert_catalog()?, opts.workspace_manifest.as_deref(),
            checked_rows, coordinators, waves, opts.resolve_onboard(catalog.routed_experts().routed_layers()).unwrap_or(Onboard::Auto))?,
    };
    inputs.spark_owners = admission::spark_owners(catalog, &inputs)?;
    inputs.vision = cuteafd_loader_plan::placement::still_encoder::StillEncoder::planned(input.checkpoint(),
        report.vision, opts.vision_replicas, &crate::placement::families::step5::budgets(&inputs)?,
        opts.media_cache_bytes.unwrap_or(256 << 20))?;
    let admitted = admission::admit_mtp_with_contract(input.checkpoint(), &inputs, opts.native_mtp_layers, &contract)?;
    for rank in 0..coordinators {
        let layout = super::coordinator::RankWeightLayout::from_contract(&contract, &model.cfg, rank,
            coordinators, Some(&admitted.ownership))?;
        native_selection.validate_layout(&layout, checked_rows)?;
    }
    let mtp = super::coordinator::RankWeightLayout::mtp_from_contract(input.checkpoint(), &contract,
        opts.native_mtp_layers)?;
    native_selection.validate_layout(&mtp, checked_rows)?;
    report.encoder = inputs.vision.as_ref().and_then(|vision| vision.admitted(&admitted.solved));
    report.phase_ledger = Some(cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&admitted.solved));
    let mut host_items: Vec<_> = [planner::Location::HOST, planner::Location::PINNED].into_iter()
        .map(|location| admitted.solved.items(location)).collect::<Result<Vec<_>, _>>()?
        .into_iter().flatten().filter(|item| item.category != Category::Prefix).collect();
    host_items.extend(admitted.solved.facts.deferred.iter().filter(|owner|
        [planner::Location::HOST, planner::Location::PINNED].contains(&owner.location)
            && owner.view.is_none() && owner.category != Category::Prefix
            && owner.lifetime.contains(planner::Phase::Ready, admitted.solved.facts.phase_order))
        .map(|owner| Item::new(owner.category, &owner.group, "", owner.bytes, Basis::Exact)
            .with_lifetime(cuteafd_core::memory_layout::ItemLifetime::PostReadyReserve)));
    report.host_budget_bytes = admitted.host_cache_bytes;
    report.host_ledger = Some(cuteafd_core::memory_layout::HostLayout::new(inputs.host.memory.0,
        inputs.host.memory.1, cuteafd_loader_placement::placement::reserve::host(inputs.host.memory.0, inputs.host.headroom),
        admitted.host_cache_bytes, host_items).context("Step-5 admitted host ledger overflow")?);
    report.attention_placement = admitted.placement.attention_placement;
    report.bytes_by_owner.clear();
    report.bytes_by_owner.insert(
        "coordinator text weights".into(),
        admitted
            .fixed
            .iter()
            .filter(|d| matches!(d.category, Category::Weights | Category::Embedding))
            .map(|d| d.bytes)
            .sum(),
    );
    let mut memory = MemoryLayout { devices: Vec::new(), pool_tokens: admitted.placement.pool_tokens,
        waste: vec![], notes: vec![format!("Step-5: exact native allocation owners; decode graphs {}; {} native MTP stages; eager prefill; shared packed PE owner", opts.decode_graphs, opts.native_mtp_layers),
            "Offline CUDA/code baseline is estimated; serving must re-admit against pre-weight live samples and native export ABIs".into(),
            format!("{}; {sequences} sequences, request context {}, compiled extent {}",
                if coordinators == 2 { "SWA head split, complete-cost contiguous CSA owners" } else { "Single-device SWA and CSA ownership" },
                admitted.solved.served_context(), model.cfg.max_context)] };
    let csa_owners = (0..coordinators).map(|rank| admitted.placement.layers.iter().enumerate()
        .filter(|(layer, item)| model.cfg.full[*layer]
            && matches!(item.mode, LayerMode::Whole { gpu, .. } if usize::from(gpu) == rank)).count())
        .collect::<Vec<_>>();
    memory.notes.push(format!("Step-5 admitted CSA owners: {csa_owners:?}"));
    for rank in 0..coordinators {
        let mut items = admitted.placement.items[rank].clone();
        if measured.is_none() {
            items.push(Item::new(
                Category::Runtime,
                "CUDA pre-weight baseline",
                "sm_120",
                ArchContext::coordinator(opts.rtx_bytes[rank], None).context_bytes,
                Basis::Calibrated,
            ));
        }
        items.extend(cuteafd_loader_placement::placement::reserve::gpu_item("step5"));
        memory.devices.push(DeviceLayout {
            kind: DeviceKind::Rtx,
            index: rank as u32,
            capacity_bytes: measured.as_ref().map_or(opts.rtx_bytes[rank], |cards| cards[rank].limit_bytes),
            worker_budget_bytes: 0,
            items,
            kv_tokens: memory.pool_tokens,
        });
    }
    // The solver's homes are the plan: onboarded layers leave the Spark working set.
    let rtx_layers = admitted.placement.layers.iter().enumerate()
        .filter(|(_, l)| matches!(l.experts, ExpertHome::RtxWhole { .. } | ExpertHome::RtxTp2))
        .map(|(layer, _)| layer).collect::<Vec<_>>();
    let working = SparkWorkingSet {
        spark_layers: (3..91).filter(|layer| !rtx_layers.contains(layer)).collect(),
        rtx_layers,
        spark_ranks,
        prefill_lanes: 1,
    };
    if let Some(reason) = super::admission::onboarding_unavailable(input.expert_catalog()?, coordinators) {
        memory.notes.push(reason.into());
    }
    if !working.rtx_layers.is_empty() {
        memory.notes.push(format!("Step-5 RTX onboarding: {} routed layers {} {:?}", working.rtx_layers.len(),
            if coordinators == 2 { "split TP2 over both RTX" } else { "whole on the RTX" }, working.rtx_layers));
    }
    let capacity = u32::try_from(shape.unit_rows)?;
    let endpoints = (0..admitted.ownership.routed_endpoints()?)
        .map(|_| admission::spark_endpoint(&catalog, capacity))
        .collect::<Vec<_>>();
    let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(working.selected_ranks().len())?;
    let recipe = (!working.spark_layers.is_empty()).then(|| cuteafd_loader_plan::plan::expert_catalog::checkpoint_spark_recipe_with_family(
        input.checkpoint(), &super::STEP5, spark_ranks, &working.spark_layers)).transpose()?;
    for rank in 0..if working.spark_layers.is_empty() { 0 } else { spark_ranks } {
        let layout = if exl3 { SparkResidentLayout::Exl3 { world: spark_ranks, rank } }
            else { SparkResidentLayout::Fp8 { world: spark_ranks, rank, slicing: recipe.as_ref().context("remote Step-5 package")?.slicing } };
        let assignment = SparkAssignment::from_catalog(&catalog, &working, rank, layout, &endpoints, rings)?;
        ensure!(
            assignment.resident_bytes
                <= opts.spark_capacity(rank),
            "Step-5 {package} TP{spark_ranks} Spark rank {rank} weights exceed allocation budget"
        );
        *report
            .bytes_by_owner
            .entry("routed expert weights".into())
            .or_default() += assignment.resident_bytes;
        let location = planner::Location { device: planner::Device::Spark(rank as u8), domain: planner::Domain::Managed };
        let device = DeviceLayout { kind: DeviceKind::Spark, index: rank as u32,
            capacity_bytes: opts.spark_capacity(rank), worker_budget_bytes: opts.spark_capacity(rank),
            kv_tokens: 0, items: admitted.solved.items(location)? };
        memory.devices.push(device);
    }
    report.solver_placement = Some(admitted.placement);
    Ok(memory)
}
