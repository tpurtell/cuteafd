//! Multi-family EXLR8 native plan coordinator (Layer 3).
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;
use std::path::Path;

use cuteafd_loader_placement::plan::exlr8::{
    dense, native, residency, NativeSelection, SparkRequirements,
};
#[cfg(test)]
use super::exlr8::uncached_census_enabled;
use cuteafd_loader_plan::plan::{
    attention_precision, empty_report,
    exlr8_native_plan::{
        append_spark_devices, append_spark_encoder, bundled_vision_component, native_options,
        native_request, shared_expert_resident, spark_resident_bytes_of, NativePlan,
    },
    family::ExpertContract,
    finalize_media_report, layout as plan_layout, spec::Component, ComponentPlan, ExpertPlacement,
    Hint, Owner, PhaseTimer, PlanInput, PlanOptions, RuntimeStatus, Status,
};

/// Full-forward native admission, deliberately narrower than format inventory.
pub fn native_plan(snapshot: &Path, selected: &str,
    options: &PlanOptions, speculator: &str) -> Result<NativePlan> {
    native_request(selected, options, speculator)?;
    let input = super::open(snapshot)?;
    super::exlr8_native_plan(&input, selected, options, speculator)
}


pub fn native_plan_of(input: &PlanInput, selected: &str,
    options: &PlanOptions, speculator: &str) -> Result<NativePlan> {
    let checkpoint = input.checkpoint();
    let family = super::family_registry::detect(checkpoint).context("EXLR8 family is not recognized")?;
    let (world, gpu_count, attention, mut resolved_layout) = native_options(selected, options, speculator, family.id())?;
    // EXLR8 experts are no EXL3 experts.
    resolved_layout.fitq_prefill.check_checkpoint(&checkpoint.snapshot, family.id(), None)?;
    resolved_layout.fitq_decode.check_checkpoint(&checkpoint.snapshot, family.id(), None)?;
    let model = family.open(checkpoint)?;
    let (layers, first_moe_layer, _) = native::family_geometry(&checkpoint.config)?;
    let snapshot = &checkpoint.snapshot;
    let mut report = empty_report(input, options)?;
    report.family = Some(family.id().into());
    report.attention_precision = Some(attention_precision::resolve(family, options.attention_precision)?);
    report.spec = Some(model.spec().clone());
    report.cache_requirements = cuteafd_loader_plan::serving_capacity::cache_requirements(model.as_ref(), &checkpoint.config)?;
    // Shared encoder admission precedes native dense/expert accounting.
    if let Some(vision) = bundled_vision_component(checkpoint)? {
        report.components.push(vision);
    }
    if family.id() == "glm5" {
        plan_layout::resolve_prefill(input, &mut report, &mut resolved_layout, world, family.prefill_limits())?;
    }
    let catalog_timer = PhaseTimer::new(&input.phases.catalog, &[]);
    let metadata = residency::MetadataInput::open(snapshot, selected)?;
    #[cfg(test)]
    let metadata = if uncached_census_enabled() { metadata.without_census_cache() } else { metadata };
    let set_id = metadata.identity.clone();
    let shared = shared_expert_resident(&metadata, &(first_moe_layer..layers).collect::<Vec<_>>(), gpu_count)?;
    let programs = input.manifest(resolved_layout.workspace_manifest.as_deref()
        .unwrap_or_else(|| Path::new("/opt/cuteafd/share/PROGRAMS.json")))?;
    let records = dense::DenseRecord::inventory(snapshot)?;
    let selection = dense::DenseSelection::from_hf(&checkpoint.config)?;
    let backbone = selection.backbone(&records, layers)?;
    let whole_mla = if family.id() == "glm5" && attention == cuteafd_loader_placement::placement::AttentionPlacement::Layers {
        let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&checkpoint.config)?;
        cuteafd_loader_glm5::placement::families::glm5::attention_owners(&cfg, layers)?.into_iter().enumerate()
            .map(|(layer, rank)| (layer, usize::from(rank))).collect()
    } else { BTreeMap::new() };
    let plans = (0..gpu_count).map(|rank| dense::DensePlan::for_rank_owned(&backbone, gpu_count, rank, &whole_mla))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let activations = dense::programs::resolve_activations(&programs, &checkpoint.config, &records,
        layers, &plans, resolved_layout.exlr8_prefill_pin, resolved_layout.exlr8_prefill_activations)?;
    ensure!(activations == resolved_layout.exlr8_prefill_activations,
        "EXLR8 resolved activation differs from requested layout charge");
    let facts = native::DenseFacts::new(records, selection, layers, shared)?;
    drop(catalog_timer);
    let (memory, placement) = {
        let _timer = PhaseTimer::new(&input.phases.layout, &[]);
        if family.id() == "glm5_flash" {
            let memory = cuteafd_loader_glm5_flash::plan::layout::glm5_flash::native_layout(&mut report, model.as_ref(), input,
                &mut resolved_layout, &facts, &metadata)?;
            let placement = report.solver_placement.clone().context("Flash EXLR8 native placement was refused")?;
            (memory, placement)
        } else {
            cuteafd_loader_glm5::plan::layout::glm5::native_layout_with_metadata(checkpoint, &resolved_layout,
                world, &programs, selected, Some(&metadata), Some(attention), Some(&mut report))?
        }
    };
    let layout = &resolved_layout;
    let catalog_timer = PhaseTimer::new(&input.phases.catalog, &[]);
    let first_spark = first_moe_layer + placement.onboard_layers;
    let selected_world = if first_spark == layers { 0 } else { world };
    let residents = spark_resident_bytes_of(&metadata, &(first_spark..layers).collect::<Vec<_>>(), selected_world)?;
    ensure!(residents.iter().enumerate().all(|(rank, &bytes)| bytes <= layout.spark_capacity(rank)),
        "EXLR8 selected Spark suffix exceeds Spark budget before live workspace admission");
    let mut local_routed = 0u64;
    for layer in first_moe_layer..first_spark {
        for rank in 0..gpu_count {
            local_routed = local_routed.checked_add(metadata.resident_bytes(
                layer, gpu_count, rank, residency::ExpertSet::Routed)? as u64)
                .context("EXLR8 local routed residency overflow")?;
        }
    }
    drop(catalog_timer);
    report.family = Some(family.id().into());
    report.exlr8_prefill_activations = Some(resolved_layout.exlr8_prefill_activations);
    report.spec = Some(model.spec().clone());
    report.cache_requirements = cuteafd_loader_plan::serving_capacity::cache_requirements(model.as_ref(), &checkpoint.config)?;
    if let Some(cache) = report.cache_requirements.as_mut() {
        let concurrency = layout.resolved_concurrency(family.id());
        cache.concurrency = u32::try_from(concurrency)?;
        cache.state_slots = u32::try_from(layout.state_slots.unwrap_or(cuteafd_core::concurrency::state_slots(concurrency)))?;
    }
    let mut components = BTreeMap::<Component, (usize, u64)>::new();
    for record in &facts.records {
        let role = family.classify(model.spec(), &record.tensor)
            .with_context(|| format!("unclassified EXLR8 dense operand {}", record.tensor))?;
        let entry = components.entry(role.component).or_default();
        entry.0 += 1;
        entry.1 = entry.1.checked_add(record.components.iter().map(|c| c.source.bytes as u64).sum())
            .context("EXLR8 dense component bytes overflow")?;
    }
    for (component, bytes) in [(Component::SharedExpert, facts.shared_bytes.iter().sum()),
        (Component::RoutedExpert, residents.iter().sum::<u64>())] {
        let count = if component == Component::RoutedExpert { layers - first_spark }
            else { layers - first_moe_layer };
        components.insert(component, (count, bytes));
    }
    report.components.extend(components.into_iter().map(|(component, (tensors, bytes))| ComponentPlan {
        component, owner: if component == Component::RoutedExpert { Owner::SparkSliced }
            else { Owner::Rtx }, tensors, bytes, formats: BTreeMap::from([("exlr8".into(), tensors)]),
        status: Status::Ready, rejected: 0, rejections: Vec::new(),
    }));
    if placement.onboard_layers > 0 {
        report.components.push(ComponentPlan { component: Component::RoutedExpert,
            owner: Owner::Rtx, tensors: placement.onboard_layers, bytes: local_routed,
            formats: BTreeMap::from([("exlr8".into(), placement.onboard_layers)]),
            status: Status::Ready, rejected: 0, rejections: Vec::new() });
    }
    report.snapshot = snapshot.display().to_string();
    let execution = family.exlr8_execution().check(gpu_count, placement.onboard_layers > 0);
    let adapter_ready = execution.is_ok();
    report.runtime = Some(if adapter_ready { RuntimeStatus::Serving } else { RuntimeStatus::Planned });
    report.native_serving_admitted = adapter_ready;
    report.placement_supported &= adapter_ready;
    report.attention_placement = attention;
    let package = if family.id() == "glm5_flash" { "glmf:exlr8" } else { "glm:exlr8" };
    report.experts = Some(ExpertContract { package: package.into(), block: 128,
        spark_worlds: (1..=8).collect(), local: Ok(format!("{package} coordinator native experts")) });
    if adapter_ready {
        report.hints.push(Hint { what: "EXLR8 native runtime is WIP admitted, not quality-qualified".into(),
            how: "Spark weights and K1/grouped/merged execution owners are admitted by the planner; worker live admission checks the same arena inventory.".into() });
    } else if let Err(error) = execution { report.hints.push(error.hint()); }
    report.placement = if selected_world == 0 { ExpertPlacement::Local }
        else { ExpertPlacement::Sparks { ranks: selected_world } };
    report.min_spark_ranks = Some(selected_world);
    report.spark_ranks = selected_world;
    report.spark_rank_share = residents.iter().copied().max().unwrap_or(0) as f64
        / residents.iter().sum::<u64>().max(1) as f64;
    report.bytes_by_owner = BTreeMap::from([(format!("spark x{selected_world}"), residents.iter().sum()),
        ("rtx".into(), memory.devices.iter().flat_map(|d| &d.items)
            .filter(|i| matches!(i.category, cuteafd_core::memory_layout::Category::Weights
                | cuteafd_core::memory_layout::Category::Embedding | cuteafd_core::memory_layout::Category::Experts)).map(|i| i.bytes).sum())]);
    let mut memory = memory;
    append_spark_devices(&mut memory, layout, &residents)?;
    if selected_world > 0 {
        let executions = plan_layout::spark_executions(input, family.id(), layout, selected_world)?;
        let geometry = input.expert_catalog()?.routed_experts().geometry()?;
        for device in memory.devices.iter_mut().filter(|device| device.kind == cuteafd_core::memory_layout::DeviceKind::Spark) {
            let rank = device.index as usize;
            let units = (first_spark..layers).map(|layer| metadata.admission_geometry(layer, selected_world, rank,
                residency::ExpertSet::Routed).map(|(_, units)| units)).collect::<std::result::Result<Vec<_>, _>>()?
                .into_iter().max().unwrap_or(1);
            let bytes = cuteafd_loader_placement::serving_capacity::spark_waves::exlr8_worker_bytes(&programs, &executions,
                geometry, units, layout.exlr8_prefill_activations)?;
            device.items.retain(|item| item.group != "EXLR8 execution owners");
            device.items.push(cuteafd_core::memory_layout::Item::new(cuteafd_core::memory_layout::Category::Workspace,
                "EXLR8 execution owners", "K1/grouped/merged arenas, staged inputs, tables, pinned routes and fallback",
                bytes, cuteafd_core::memory_layout::Basis::Exact));
        }
    }
    append_spark_encoder(&mut memory, report.encoder.as_ref())?;
    for device in memory.devices.iter().filter(|device| device.kind == cuteafd_core::memory_layout::DeviceKind::Spark) {
        let cap = device.capacity_bytes.min(device.worker_budget_bytes);
        let used = device.used_bytes();
        if used > cap {
            report.refuse_placement(format!("EXLR8 spark{} weights + execution owners need {used} bytes, cap {cap}, shortfall {} bytes",
                device.index, used - cap), "Increase Spark memory or onboard more layers; execution arenas must fit at plan time.");
        }
    }
    let maximum = report.cache_requirements.as_ref().and_then(|cache|
        cache.checkpoint_max_context_tokens).unwrap_or(layout.context_tokens);
    report.memory_policy_lines = cuteafd_loader_placement::placement::reserve::report_layout_lines(&memory,
        family.id(), &layout.rtx_bytes, report.phase_ledger.as_ref().and_then(|ledger| ledger.pool_policy),
        cuteafd_loader_placement::placement::planner::Context::resolve(maximum,
            (layout.context_tokens > 0).then_some(layout.context_tokens)),
        layout.pool_tokens, layout.target_pool_tokens)?;
    report.memory_layout = Some(memory);
    report.solver_placement = Some(placement);
    if !model.contract_admission() {
        let _timer = PhaseTimer::new(&input.phases.admission, &[]);
        plan_layout::charge_host(&mut report, layout, input, true)?;
    }
    finalize_media_report(&mut report, checkpoint, family, model.spec())?;
    Ok(NativePlan { report, selection: NativeSelection { manifest: selected.into(), set_id }, sparks: SparkRequirements { resident_bytes_per_rank: residents,
        k1_workspace: "checked_by_worker_live_admission" } })
}
