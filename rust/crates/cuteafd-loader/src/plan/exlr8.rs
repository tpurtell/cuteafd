//! EXLR8 v2 inventory, weight-only fit and narrow native WIP admission.
//! Unit payloads are range-readable; a selected projection's block scales are
//! charged once per expert/width/rank, not once per owned unit.
use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use super::checkpoint::read_json;
use super::Family;
use super::format::{
    BlockScale, Encoding, RowTiling, ScaleDirection, ScaleEncoding, TrellisCodebook,
};

pub mod residency;
pub mod pmul1x;
pub mod v4;
pub mod dense;
pub mod native;
pub(crate) mod workspace;
pub use workspace::{execution_workspace_from_manifest, execution_workspace, routed_workspace, shared_execution_workspace, shared_workspace, ExecutionVariant, ExecutionWorkspace};

/// Native selection is distinct from the ordinary GLM launch description.
#[derive(Debug, Clone, Serialize)]
pub struct NativeSelection {
    pub manifest: String,
    pub set_id: String,
}

/// Native EXLR8 trellis prefill activations: BF16 (A16, default) or MXFP8 with
/// per-row per-K32 E8M0 scales (A8, ABI version 2 lane records). Decode and
/// verify always keep A16. Shared by the engine launch flag and `cuteafd plan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PrefillActivations {
    #[default]
    A16,
    A8,
}

impl PrefillActivations {
    pub const fn label(self) -> &'static str {
        match self { Self::A16 => "a16", Self::A8 => "a8" }
    }
}

impl std::fmt::Display for PrefillActivations {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(self.label()) }
}

#[derive(Debug, thiserror::Error)]
#[error("unsupported EXLR8 prefill activations {0:?}: expected a16 or a8")]
pub struct PrefillActivationsError(String);

impl std::str::FromStr for PrefillActivations {
    type Err = PrefillActivationsError;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value { "a16" => Ok(Self::A16), "a8" => Ok(Self::A8), _ => Err(PrefillActivationsError(value.into())) }
    }
}

#[derive(Debug, Serialize)]
pub struct SparkRequirements {
    pub resident_bytes_per_rank: Vec<u64>,
    pub k1_workspace: &'static str,
}

pub struct NativePlan {
    pub report: super::PlanReport,
    pub selection: NativeSelection,
    pub sparks: SparkRequirements,
}

/// Full-forward native admission, deliberately narrower than format inventory.
pub fn native_plan(snapshot: &Path, selected: &str,
    options: &super::PlanOptions, speculator: &str) -> Result<NativePlan> {
    native_request(selected, options, speculator)?;
    super::PlanInput::open(snapshot)?.exlr8_native_plan(selected, options, speculator)
}

fn native_request(selected: &str, options: &super::PlanOptions, speculator: &str)
    -> Result<(usize, usize, super::layout::LayoutOptions)> {
    use super::ExpertPlacement;
    ensure!(!selected.is_empty() && selected.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_'),
        "EXLR8 manifest must be a published name, not a path");
    let world = match options.placement {
        ExpertPlacement::Sparks { ranks } if (1..=8).contains(&ranks) => ranks,
        ExpertPlacement::Local => 0,
        _ => anyhow::bail!("EXLR8 native deployment requires canonical Sparks with 1..=8 ranks or local experts"),
    };
    ensure!(matches!(speculator, "off" | "dflash2"), "EXLR8 native deployment supports off or dflash2 speculation");
    let mut layout = options.layout.clone().context("EXLR8 native deployment requires --layout")?;
    // Both native families have the same explicit capacity; defaults resolve after detection.
    if layout.concurrency != 0 { cuteafd_core::concurrency::validate("EXLR8", layout.concurrency)?; }
    let gpu_count = layout.rtx_bytes.len();
    ensure!((1..=2).contains(&gpu_count), "EXLR8 native deployment requires 1..=2 RTX GPUs");
    ensure!(!layout.host_embedding, "EXLR8 requires GPU embedding");
    layout.force_gpu_embedding = true;
    Ok((world, gpu_count, layout))
}

fn native_options(selected: &str, options: &super::PlanOptions, speculator: &str, family: &str)
    -> Result<(usize, usize, crate::placement::AttentionPlacement, super::layout::LayoutOptions)> {
    let (world, gpu_count, mut layout) = native_request(selected, options, speculator)?;
    ensure!(matches!(family, "glm5" | "glm5_flash"), "unsupported EXLR8 native family {family}");
    let concurrency = layout.resolved_concurrency(family);
    cuteafd_core::concurrency::validate(family, concurrency)?;
    if layout.mimo_prefix_entries == u64::MAX {
        layout.mimo_prefix_entries = cuteafd_core::concurrency::prefix_entries(concurrency);
    }
    layout.glm5_drafter_disabled = speculator == "off";
    layout.glmf_drafter_disabled = speculator == "off";
    let default_attention = if gpu_count == 2 { crate::placement::AttentionPlacement::Context }
        else { crate::placement::AttentionPlacement::Heads };
    let attention = options.attention_placement.unwrap_or(default_attention);
    if family == "glm5" {
        ensure!(world > 0, "GLM EXLR8 native deployment requires canonical Sparks with 1..=8 ranks");
        ensure!(attention == crate::placement::AttentionPlacement::Heads
            || (gpu_count == 2 && matches!(attention, crate::placement::AttentionPlacement::Context | crate::placement::AttentionPlacement::Layers)),
            "GLM EXLR8 native deployment requires heads or two-GPU context/layers attention");
    } else {
        ensure!(gpu_count == 2 || attention == crate::placement::AttentionPlacement::Heads,
            "Flash EXLR8 {attention} attention requires two RTX GPUs");
    }
    Ok((world, gpu_count, attention, layout))
}

/// Candidate-local Spark costs consumed by both native solvers. Weights are
/// suffix-dependent; execution arenas are charged only while a rank is used.
pub(crate) fn spark_candidate_bytes(metadata: &residency::MetadataInput, programs: &Value,
    geometry: cuteafd_core::ExpertGeometry, executions: &cuteafd_core::SparkExecutions,
    world: usize, layers: &[usize], activations: PrefillActivations) -> Result<Vec<Vec<u64>>> {
    let mut costs = vec![vec![0; world]; layers.len() + 1];
    let mut weights = vec![0u64; world];
    let mut units = vec![0; world];
    let mut workspaces = BTreeMap::new();
    // Each suffix adds one layer. Execution arenas depend on its widest unit
    // count, not the onboarding count or rank, so validate each width only once.
    for count in (0..layers.len()).rev() {
        for rank in 0..world {
            let (bytes, width) = metadata.admission_geometry(layers[count], world, rank,
                residency::ExpertSet::Routed)?;
            weights[rank] = weights[rank].checked_add(bytes as u64)
                .context("EXLR8 candidate weight sum overflow")?;
            units[rank] = units[rank].max(width);
            let workspace = match workspaces.entry(units[rank]) {
                std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::btree_map::Entry::Vacant(entry) => *entry.insert(
                    crate::serving_capacity::spark_waves::exlr8_worker_bytes(programs, executions,
                        geometry, units[rank], activations)?),
            };
            costs[count][rank] = weights[rank].checked_add(workspace).and_then(|bytes| bytes.checked_add(
                cuteafd_core::memory_layout::spark_runtime_reserve_bytes(weights[rank])?))
                .context("EXLR8 candidate total overflow")?;
        }
    }
    Ok(costs)
}

pub(super) fn native_plan_of(input: &super::PlanInput, selected: &str,
    options: &super::PlanOptions, speculator: &str) -> Result<NativePlan> {
    use super::{ExpertPlacement, Status, RuntimeStatus, spec::Component};
    let checkpoint = input.checkpoint();
    let family = super::family::detect(checkpoint).context("EXLR8 family is not recognized")?;
    let (world, gpu_count, attention, mut resolved_layout) = native_options(selected, options, speculator, family.id())?;
    let model = family.open(checkpoint)?;
    let (layers, first_moe_layer, _) = native::family_geometry(&checkpoint.config)?;
    let snapshot = &checkpoint.snapshot;
    let mut report = super::empty_report(input, options)?;
    report.family = Some(family.id().into());
    report.attention_precision = Some(super::attention_precision::resolve(family, options.attention_precision)?);
    report.spec = Some(model.spec().clone());
    report.cache_requirements = crate::serving_capacity::cache_requirements(model.as_ref(), &checkpoint.config)?;
    // Shared encoder admission precedes native dense/expert accounting.
    if let Some(vision) = bundled_vision_component(checkpoint)? {
        report.components.push(vision);
    }
    if family.id() == "glm5" {
        super::layout::resolve_prefill(input, &mut report, &mut resolved_layout, world, family.prefill_limits())?;
    }
    let catalog_timer = super::PhaseTimer::new(&input.phases.catalog, &[]);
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
    let whole_mla = if family.id() == "glm5" && attention == crate::placement::AttentionPlacement::Layers {
        let cfg = crate::families::glm5::GlmDsaConfig::from_hf(&checkpoint.config)?;
        crate::placement::families::glm5::attention_owners(&cfg, layers)?.into_iter().enumerate()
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
        let _timer = super::PhaseTimer::new(&input.phases.layout, &[]);
        if family.id() == "glm5_flash" {
            let memory = super::layout::glm5_flash::native_layout(&mut report, model.as_ref(), input,
                &mut resolved_layout, &facts, &metadata)?;
            let placement = report.solver_placement.clone().context("Flash EXLR8 native placement was refused")?;
            (memory, placement)
        } else {
            super::layout::glm5::native_layout_with_metadata(checkpoint, &resolved_layout,
                world, &programs, selected, Some(&metadata), Some(attention), Some(&mut report))?
        }
    };
    let layout = &resolved_layout;
    let catalog_timer = super::PhaseTimer::new(&input.phases.catalog, &[]);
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
    report.cache_requirements = crate::serving_capacity::cache_requirements(model.as_ref(), &checkpoint.config)?;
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
    report.components.extend(components.into_iter().map(|(component, (tensors, bytes))| super::ComponentPlan {
        component, owner: if component == Component::RoutedExpert { super::Owner::SparkSliced }
            else { super::Owner::Rtx }, tensors, bytes, formats: BTreeMap::from([("exlr8".into(), tensors)]),
        status: Status::Ready, rejected: 0, rejections: Vec::new(),
    }));
    if placement.onboard_layers > 0 {
        report.components.push(super::ComponentPlan { component: Component::RoutedExpert,
            owner: super::Owner::Rtx, tensors: placement.onboard_layers, bytes: local_routed,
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
    report.experts = Some(super::family::ExpertContract { package: package.into(), block: 128,
        spark_worlds: (1..=8).collect(), local: Ok(format!("{package} coordinator native experts")) });
    if adapter_ready {
        report.hints.push(super::Hint { what: "EXLR8 native runtime is WIP admitted, not quality-qualified".into(),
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
        let executions = super::layout::spark_executions(input, family.id(), layout, selected_world)?;
        let geometry = input.expert_catalog()?.routed_experts().geometry()?;
        for device in memory.devices.iter_mut().filter(|device| device.kind == cuteafd_core::memory_layout::DeviceKind::Spark) {
            let rank = device.index as usize;
            let units = (first_spark..layers).map(|layer| metadata.admission_geometry(layer, selected_world, rank,
                residency::ExpertSet::Routed).map(|(_, units)| units)).collect::<std::result::Result<Vec<_>, _>>()?
                .into_iter().max().unwrap_or(1);
            let bytes = crate::serving_capacity::spark_waves::exlr8_worker_bytes(&programs, &executions,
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
    report.memory_policy_lines = crate::placement::reserve::report_layout_lines(&memory,
        family.id(), &layout.rtx_bytes, report.phase_ledger.as_ref().and_then(|ledger| ledger.pool_policy),
        crate::placement::planner::Context::resolve(maximum,
            (layout.context_tokens > 0).then_some(layout.context_tokens)),
        layout.pool_tokens, layout.target_pool_tokens)?;
    report.memory_layout = Some(memory);
    report.solver_placement = Some(placement);
    if !model.contract_admission() {
        let _timer = super::PhaseTimer::new(&input.phases.admission, &[]);
        super::layout::charge_host(&mut report, layout, input, true)?;
    }
    super::finalize_media_report(&mut report, checkpoint, family, model.spec())?;
    Ok(NativePlan { report, selection: NativeSelection { manifest: selected.into(), set_id }, sparks: SparkRequirements { resident_bytes_per_rank: residents,
        k1_workspace: "checked_by_worker_live_admission" } })
}

pub(super) fn bundled_vision_component(checkpoint: &super::Checkpoint) -> Result<Option<super::ComponentPlan>> {
    let mut tensors = 0usize;
    let mut bytes = 0u64;
    let mut formats = BTreeMap::new();
    for tensor in &checkpoint.tensors {
        if !tensor.meta.name.starts_with("model.visual.") { continue; }
        tensors += 1;
        bytes = bytes.checked_add(tensor.meta.byte_length).context("EXLR8 vision bytes overflow")?;
        *formats.entry(serde_json::to_value(&tensor.meta.dtype)?.as_str()
            .context("EXLR8 vision dtype is not a scalar format")?.to_owned()).or_default() += 1;
    }
    Ok((tensors > 0).then_some(super::ComponentPlan {
        component: super::Component::Vision, owner: super::Owner::Rtx, tensors, bytes, formats,
        status: super::Status::Ready, rejected: 0, rejections: Vec::new(),
    }))
}

fn append_spark_devices(memory: &mut cuteafd_core::memory_layout::MemoryLayout,
    layout: &super::layout::LayoutOptions, residents: &[u64]) -> Result<()> {
    use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item};
    for (rank, &bytes) in residents.iter().enumerate() {
        if !memory.devices.iter().any(|device| device.kind == DeviceKind::Spark && device.index as usize == rank) {
            memory.devices.push(DeviceLayout { kind: DeviceKind::Spark, index: rank as u32,
                capacity_bytes: layout.spark_capacity(rank), worker_budget_bytes: layout.spark_capacity(rank),
                items: Vec::new(), kv_tokens: 0 });
        }
        let device = memory.devices.iter_mut().find(|device|
            device.kind == DeviceKind::Spark && device.index as usize == rank).expect("Spark ledger exists");
        device.items.push(Item::new(Category::Experts, "routed_expert", "exlr8", bytes, Basis::Exact));
        cuteafd_core::memory_layout::charge_spark_runtime(device)
            .context("EXLR8 Spark arena reserve overflow")?;
    }
    Ok(())
}

fn append_spark_encoder(memory: &mut cuteafd_core::memory_layout::MemoryLayout,
    encoder: Option<&super::encoder::EncoderPlacement>) -> Result<()> {
    use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, Item};
    if let Some(encoder) = encoder {
        for rank in encoder.spark_ranks() {
            let device = memory.devices.iter_mut().find(|device|
                device.kind == DeviceKind::Spark && device.index as usize == rank)
                .with_context(|| format!("EXLR8 vision owner Spark{rank} has no device ledger"))?;
            // Flash's joint admission already publishes its tower ledger; GLM's
            // native adapter leaves these charges to this shared finalization.
            for (category, group, bytes, basis) in [
                (Category::Weights, crate::media::still_tower::vision_weight_arena_label(), encoder.weights, Basis::Exact),
                (Category::Workspace, "vision scratch", encoder.scratch, Basis::Formula),
            ] {
                let existing = device.items.iter().filter(|item| item.category == category && item.group == group)
                    .collect::<Vec<_>>();
                ensure!(existing.is_empty() || (existing.len() == 1 && existing[0].bytes == bytes),
                    "EXLR8 vision owner Spark{rank} has inconsistent {group} charges");
                if existing.is_empty() {
                    device.items.push(Item::new(category, group, "bundled encoder", bytes, basis));
                }
            }
        }
    }
    Ok(())
}

fn served_routed_layers(input: &residency::MetadataInput, layers: &[usize]) -> Result<()> {
    let config = input.config.get("text_config").unwrap_or(&input.config);
    let first = number(config, "first_k_dense_replace")?;
    let end = number(config, "num_hidden_layers")?;
    ensure!(layers.iter().all(|&layer| (first..end).contains(&layer))
        && layers.windows(2).all(|pair| pair[0] < pair[1]),
        "EXLR8 target routed layers must be ordered backbone layers, excluding MTP");
    Ok(())
}

/// Format-level native costs. Router ownership is a family fact, not part of an expert arena.
pub fn routed_expert_costs(input: &residency::MetadataInput, layers: &[usize])
    -> Result<Vec<crate::placement::ExpertCost>> {
    use crate::placement::{Bytes2, ExpertCost};
    use residency::ExpertSet;
    served_routed_layers(input, layers)?;
    layers.iter().map(|&layer| {
        let resident = |world, rank| -> Result<Bytes2> {
            Ok(Bytes2 { resident: u64::try_from(input.resident_bytes(layer, world, rank, ExpertSet::Routed)?)?,
                staging: 0 })
        };
        Ok(ExpertCost { whole: resident(1, 0)?, half: [resident(2, 0)?, resident(2, 1)?],
            tp2: true, whole_supported: true, spark_ok: true })
    }).collect()
}

/// Shared-expert arenas summed once per admitted target rank; never include native MTP.
pub fn shared_expert_resident(input: &residency::MetadataInput, layers: &[usize], world: usize) -> Result<Vec<u64>> {
    served_routed_layers(input, layers)?;
    ensure!(matches!(world, 1 | 2), "EXLR8 shared experts require one/two target ranks");
    (0..world).map(|rank| layers.iter().try_fold(0u64, |sum, &layer| {
        let bytes = u64::try_from(input.resident_bytes(layer, world, rank, residency::ExpertSet::Shared)?)?;
        sum.checked_add(bytes).context("EXLR8 shared residency overflow")
    })).collect()
}

/// Physical native residency for precisely the admitted Spark suffix.
pub fn spark_resident_bytes(snapshot: &Path, selected: &str, layers: &[usize], world: usize) -> Result<Vec<u64>> {
    if layers.is_empty() {
        ensure!(world == 0, "EXLR8 empty Spark suffix must select zero ranks");
        return Ok(Vec::new());
    }
    spark_resident_bytes_of(&residency::MetadataInput::open(snapshot, selected)?, layers, world)
}

fn spark_resident_bytes_of(input: &residency::MetadataInput, layers: &[usize], world: usize) -> Result<Vec<u64>> {
    if layers.is_empty() {
        ensure!(world == 0, "EXLR8 empty Spark suffix must select zero ranks");
        return Ok(Vec::new());
    }
    let config = input.config.get("text_config").unwrap_or(&input.config);
    let extent = usize::try_from(config["num_hidden_layers"].as_u64().context("EXLR8 layer extent missing")?)?;
    let first = usize::try_from(config["first_k_dense_replace"].as_u64().context("EXLR8 routed layer start missing")?)?;
    ensure!((1..=8).contains(&world) && layers.first().is_some_and(|&layer| layer >= first)
        && layers.last().copied() == extent.checked_sub(1)
        && layers.windows(2).all(|pair| pair[0] + 1 == pair[1]), "EXLR8 selected Spark suffix/rank geometry");
    (0..world).map(|rank| layers.iter().try_fold(0u64, |sum, &layer| {
        let bytes = input.resident_bytes(layer, world, rank, residency::ExpertSet::Routed)? as u64;
        sum.checked_add(bytes).context("EXLR8 Spark suffix residency overflow")
    })).collect()
}

const FORMAT: &str = "exlr8-v2";
const SCHEME: &str = "exlr8-e4m3-v2";

struct Header {
    value: Value,
    start: u64,
    bytes: u64,
}
impl Header {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut size = [0; 8];
        file.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        ensure!(size <= 64 << 20, "oversized EXLR8 header");
        let mut data = vec![0; size as usize];
        file.read_exact(&mut data)?;
        Ok(Self {
            value: serde_json::from_slice(&data)?,
            start: size + 8,
            bytes: file.metadata()?.len(),
        })
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            self.value["__metadata__"]["format"] == FORMAT,
            "unsupported EXLR8 format {}",
            self.value["__metadata__"]["format"]
        );
        ensure!(
            self.value["__metadata__"]["scheme"] == SCHEME,
            "unsupported EXLR8 scheme {}: add its decoder",
            self.value["__metadata__"]["scheme"]
        );
        Ok(())
    }
    fn extent(&self, name: &str) -> Result<(u64, u64)> {
        let v = &self.value[name];
        let a = v["data_offsets"][0]
            .as_u64()
            .context("missing data offset")?;
        let b = v["data_offsets"][1].as_u64().context("missing data end")?;
        ensure!(
            b >= a && b <= self.bytes.saturating_sub(self.start),
            "invalid EXLR8 tensor extent {name}"
        );
        Ok((self.start + a, b - a))
    }
    fn read(&self, path: &Path, name: &str) -> Result<Vec<u8>> {
        let (offset, length) = self.extent(name)?;
        ensure!(
            length <= 64 << 20,
            "EXLR8 metadata tensor too large: {name}"
        );
        let mut file = File::open(path)?;
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = vec![0; length as usize];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

pub fn recognizes(snapshot: &Path) -> Result<bool> {
    let directory = snapshot.join("experts");
    if !directory.is_dir() {
        return Ok(false);
    }
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        if entry
            .file_name()
            .to_string_lossy()
            .starts_with("exlr8-layer-")
            && entry
                .file_name()
                .to_string_lossy()
                .ends_with(".index.safetensors")
        {
            let header = Header::open(&entry.path())?;
            // A recognized container with a new scheme gets a named refusal in inspect.
            return Ok(header.value["__metadata__"]["format"] == FORMAT);
        }
    }
    Ok(false)
}

/// Native header sources; payload shards are deliberately not scanned.
pub(crate) fn catalog_headers(snapshot: &Path) -> Result<Vec<PathBuf>> {
    let mut headers = dense::inventory_headers(snapshot)?.into_iter()
        .map(|(path, _, _)| path).collect::<Vec<_>>();
    ensure!(!headers.is_empty(), "EXLR8 dense inventory is empty");
    let indices = files(snapshot, "experts")?.into_iter().filter(|path|
        path.file_name().and_then(|name| name.to_str()).is_some_and(|name|
            name.starts_with("exlr8-layer-") && name.ends_with(".index.safetensors")))
        .collect::<Vec<_>>();
    ensure!(!indices.is_empty(), "EXLR8 expert index inventory is empty");
    for path in &indices { Header::open(path)?.validate()?; }
    headers.extend(indices);
    headers.sort();
    Ok(headers)
}

pub(crate) fn inventory(snapshot: &Path, config: Value, needed: impl Fn(&str) -> bool)
    -> Result<super::checkpoint::Checkpoint> {
    use super::checkpoint::{Checkpoint, CheckpointTensor};
    let mut weight_map = BTreeMap::new();
    let mut tensors = Vec::new();
    let mut shard_bytes = 0u64;
    for path in catalog_headers(snapshot)? {
        let shard = path.strip_prefix(snapshot)?.to_str().context("non-UTF8 native shard")?.to_owned();
        shard_bytes = shard_bytes.checked_add(path.metadata()?.len()).context("native inventory overflow")?;
        let native = Header::open(&path)?.value["__metadata__"]["format"] == FORMAT;
        for mut meta in crate::read_safetensors_metadata(&path)? {
            // Local native names repeat across shards; bundled plain vision
            // keeps its qualified HF names for the shared encoder loader.
            let name = if native { format!("{shard}::{}", meta.name) } else { meta.name.clone() };
            ensure!(weight_map.insert(name.clone(), shard.clone()).is_none(),
                "duplicate tensor {name} in native shard {shard}");
            if needed(&name) {
                meta.name = name;
                tensors.push(CheckpointTensor { shard: shard.clone(), meta });
            }
        }
    }
    tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
    Ok(Checkpoint { view: None, snapshot: snapshot.to_path_buf(), config, quantize_config: None,
        weight_map, tensors, missing_shards: Vec::new(), shard_bytes })
}

/// Bundled draft layers come from native index headers, not HF name inference.
pub(crate) fn draft_layers(snapshot: &Path, config: &Value) -> Result<Vec<usize>> {
    let config = config.get("text_config").unwrap_or(config);
    let backbone = number(config, "num_hidden_layers")?;
    let stages = usize::try_from(config["num_nextn_predict_layers"].as_u64().unwrap_or(0))?;
    let first = number(config, "first_k_dense_replace")?;
    let end = backbone.checked_add(stages).context("EXLR8 draft layer overflow")?;
    let mut layers = Vec::new();
    for path in files(snapshot, "experts")?.into_iter().filter(|path|
        path.to_string_lossy().ends_with(".index.safetensors")) {
        let header = Header::open(&path)?;
        header.validate()?;
        let layer: usize = header.value["__metadata__"]["layer"].as_str()
            .context("EXLR8 expert index missing layer")?.parse()?;
        ensure!(path.file_name().and_then(|name| name.to_str()) ==
            Some(format!("exlr8-layer-{layer:03}.index.safetensors").as_str()),
            "EXLR8 native layer filename disagrees with header");
        layers.push(layer);
    }
    layers.sort_unstable();
    ensure!(layers.iter().copied().eq(first..end),
        "EXLR8 native backbone/MTP layer inventory disagrees with config");
    Ok(layers.into_iter().filter(|&layer| layer >= backbone).collect())
}

#[derive(Debug, Clone, Serialize)]
pub struct DenseOperand {
    pub tensor: String,
    pub shard: String,
    pub encoding: Encoding,
    pub scale: Option<BlockScale>,
    pub shape: Vec<usize>,
    pub bytes: u64,
    pub sharded_side: usize,
    pub channels_per_shard: usize,
    pub rotation: Option<String>,
    pub kernel: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RankBytes {
    pub trellis: u64,
    pub channels: u64,
    pub blocks: u64,
    pub signs: u64,
    pub total: u64,
}
impl RankBytes {
    fn empty() -> Self {
        Self {
            trellis: 0,
            channels: 0,
            blocks: 0,
            signs: 0,
            total: 0,
        }
    }
    fn finish(&mut self) {
        self.total = self.trellis + self.channels + self.blocks + self.signs;
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ManifestPlan {
    pub name: String,
    pub version: String,
    pub set_id: String,
    pub routed_bpw: f64,
    pub widths: BTreeMap<usize, u64>,
    pub ranks: BTreeMap<usize, Vec<RankBytes>>,
    pub shared_bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct Fit {
    pub manifest: String,
    pub rtx: usize,
    pub sparks: usize,
    pub rank_bytes: Vec<u64>,
    pub coordinator_bytes: u64,
    pub coordinator_per_gpu_upper_bound: u64,
    pub weights_fit: bool,
}

#[derive(Debug, Serialize)]
pub struct Exlr8Plan {
    pub format: String,
    pub scheme: String,
    pub selected_manifest: String,
    pub manifest_choice: String,
    pub dense_source: String,
    pub dense: Vec<DenseOperand>,
    pub dense_bytes: u64,
    pub manifests: Vec<ManifestPlan>,
    pub fit: Vec<Fit>,
    pub selected_weights_fit: bool,
    pub missing_kernels: Vec<String>,
    pub supported: bool,
    pub notes: Vec<String>,
}
impl Exlr8Plan {
    pub fn render(&self) -> String {
        let mut text = format!("EXLR8 {} / {}: unsupported (planner only)\nManifest: {}\n{}\nCoordinator dense: {} bytes ({})\n",
            self.format, self.scheme, self.selected_manifest, self.manifest_choice, self.dense_bytes, self.dense_source);
        for operand in &self.dense {
            text.push_str(&format!(
                "  {} {:?} {:?} scale={:?}: {} bytes{}\n",
                operand.tensor,
                operand.shape,
                operand.encoding,
                operand.scale,
                operand.bytes,
                operand
                    .kernel
                    .as_ref()
                    .map(|k| format!("; add kernel {k}"))
                    .unwrap_or_default()
            ));
        }
        text.push_str("Weight-only fit (no KV/workspace/drafter admission; 2 RTX conservatively replicates dense):\n");
        for fit in &self.fit {
            text.push_str(&format!("  {} {} RTX + {} Sparks: ranks {:?} bytes; coordinator {} bytes/GPU upper bound; {}\n",
                fit.manifest, fit.rtx, fit.sparks, fit.rank_bytes, fit.coordinator_per_gpu_upper_bound,
                if fit.weights_fit { "weights fit" } else { "does not fit" }));
        }
        for kernel in &self.missing_kernels {
            text.push_str(&format!("unsupported: add kernel {kernel}\n"));
        }
        for note in &self.notes {
            text.push_str(&format!("note: {note}\n"));
        }
        text
    }
}

/// Expert geometry from the family's typed HF configuration reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertGeometry {
    pub hidden: usize,
    pub intermediate: usize,
    pub experts: usize,
    /// Served backbone extent; MTP is validated separately, not charged to DFlash2.
    pub layers: usize,
    pub first: usize,
    pub mtp_layers: usize,
}

impl ExpertGeometry {
    pub fn from_hf(config: &Value) -> Result<Self> {
        match architecture(config)? {
            "glm5" => {
                let cfg = crate::families::glm5::GlmDsaConfig::from_hf(config)?;
                Ok(Self { hidden: cfg.hidden, intermediate: cfg.moe_intermediate,
                    experts: cfg.experts, layers: cfg.layers, first: cfg.first_moe_layer,
                    mtp_layers: cfg.mtp_layers })
            }
            _ => {
                let cfg = crate::families::glm5_flash::GlmNextConfig::from_hf(config)?;
                let first = cfg.dense.iter().position(|&dense| !dense)
                    .context("EXLR8 requires routed layers")?;
                ensure!(cfg.dense[first..].iter().all(|&dense| !dense),
                    "EXLR8 routed layers must follow the dense prefix");
                let text = config.get("text_config").unwrap_or(config);
                let mtp_layers = text.get("num_nextn_predict_layers")
                    .map(|_| number(text, "num_nextn_predict_layers")).transpose()?.unwrap_or(0);
                Ok(Self { hidden: cfg.hidden, intermediate: cfg.moe_intermediate,
                    experts: cfg.experts, layers: cfg.layers, first, mtp_layers })
            }
        }
    }
}

/// Resolve the native EXLR8 family from its checkpoint configuration without tensor reads.
pub fn architecture(config: &Value) -> Result<&'static str> {
    match config["architectures"].as_array().and_then(|a| {
        (a.len() == 1).then(|| a[0].as_str()).flatten()
    }) {
        Some("GlmMoeDsaForCausalLM") => Ok("glm5"),
        Some("Glm5NextForConditionalGeneration") => Ok("glm5_flash"),
        _ => bail!("unsupported EXLR8 architecture {}", config["architectures"]),
    }
}

fn number(config: &Value, key: &str) -> Result<usize> {
    usize::try_from(
        config[key]
            .as_u64()
            .with_context(|| format!("missing geometry {key}"))?,
    )
    .context("geometry overflow")
}

fn files(snapshot: &Path, directory: &str) -> Result<Vec<PathBuf>> {
    let mut files = std::fs::read_dir(snapshot.join(directory))?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    files.retain(|path| path.extension().is_some_and(|ext| ext == "safetensors"));
    files.sort();
    Ok(files)
}

fn source_names(metadata: &Value) -> Result<Option<BTreeMap<String, String>>> {
    metadata.get("source_names").map(|names| {
        let names: BTreeMap<String, String> = serde_json::from_str(
            names.as_str().context("EXLR8 source_names must be JSON text")?)?;
        ensure!(names.values().all(|name| !name.is_empty()), "empty EXLR8 source name");
        Ok(names)
    }).transpose()
}

fn logical_name(metadata: &Value, sources: Option<&BTreeMap<String, String>>,
    layer: Option<usize>, stem: &str, weight: bool) -> Result<String> {
    if let Some(sources) = sources {
        return sources.get(stem).cloned()
            .with_context(|| format!("EXLR8 source_names lacks {stem}"));
    }
    let tail = if weight { format!("{stem}.weight") } else { stem.into() };
    if tail.starts_with("model.") || tail == "lm_head.weight" { return Ok(tail); }
    Ok(match layer {
        Some(layer) => format!("{}{layer}.{tail}",
            metadata["tensor_prefix"].as_str().unwrap_or("model.layers.")),
        None => format!("model.{tail}"),
    })
}

fn dense_operands(snapshot: &Path, layers: usize) -> Result<Vec<DenseOperand>> {
    let mut operands = Vec::new();
    for path in files(snapshot, "dense")? {
        let header = Header::open(&path)?;
        header.validate()?;
        let metadata = &header.value["__metadata__"];
        let layer = metadata["layer"]
            .as_str()
            .map(str::parse::<usize>)
            .transpose()?;
        if layer.is_some_and(|layer| layer >= layers) {
            continue;
        }
        let entries = header
            .value
            .as_object()
            .context("header must be an object")?;
        let sources = source_names(metadata)?;
        let rotations = metadata["rotations"]
            .as_str()
            .unwrap_or("attn_in,q_resid,mlp_in")
            .split(',')
            .collect::<Vec<_>>();
        let mut claimed = BTreeSet::new();
        for name in entries.keys().filter(|name| name.ends_with(".record")) {
            ensure!(
                entries[name]["dtype"] == "I64" && entries[name]["shape"] == serde_json::json!([8]),
                "invalid dense record {name}"
            );
            let data = header.read(&path, name)?;
            ensure!(data.len() == 64, "invalid dense record length {name}");
            let r = data
                .chunks_exact(8)
                .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>();
            ensure!(
                r.iter().all(|v| *v >= 0) && r[1] > 0 && r[2] > 0 && r[4] <= 2,
                "invalid dense record fields {name}: {r:?}"
            );
            let (encoding, suffixes, kernel): (Encoding, &[&str], Option<&str>) = match r[0] {
                1 => {
                    ensure!(
                        (2..=4).contains(&r[3]) && r[6] as usize <= rotations.len(),
                        "invalid dense trellis width/rotation {name}"
                    );
                    (
                        Encoding::Trellis {
                            k: r[3] as usize,
                            codebook: TrellisCodebook::E4M3,
                            rotation: r[6] as usize,
                        },
                        &["trellis", "suh", "svh"],
                        Some("trellis_linear_e4m3_sm120_with_rotation_ids"),
                    )
                }
                2 => (
                    Encoding::Int4 { group: 32 },
                    &["q4", "s4"],
                    Some("int4_g32_linear_sm120"),
                ),
                3 => (
                    Encoding::E4m3,
                    &["fp8", "e8m0"],
                    Some("mxfp8_linear_e8m0_k32_sm120"),
                ),
                4 => (Encoding::E4m3, &["fp8", "scale"], None),
                5 => (
                    Encoding::E4m3,
                    &["fp8", "scale"],
                    Some("fp8_row_embedding_lm_head_sm120"),
                ),
                6 => (Encoding::Bf16, &["bf16"], None),
                7 => (Encoding::F32, &["fp32"], None),
                other => {
                    bail!("unsupported dense encoding {other} in {name}: add its native kernel")
                }
            };
            let stem = name.trim_end_matches(".record");
            let mut bytes = 0;
            for suffix in suffixes {
                let member = format!("{stem}.{suffix}");
                bytes += header.extent(&member)?.1;
                claimed.insert(member);
            }
            let scale = if matches!(r[0], 2..=5) {
                let (suffix, encoding, rows, cols) = match r[0] {
                    2 => ("s4", ScaleEncoding::F16, 1, 32),
                    3 => ("e8m0", ScaleEncoding::Ue8m0, 1, 32),
                    4 => ("scale", ScaleEncoding::F32, 128, 128),
                    _ => ("scale", ScaleEncoding::F32, 1, r[2] as usize),
                };
                Some(BlockScale {
                    tensor: suffix.into(),
                    encoding,
                    direction: ScaleDirection::Multiply,
                    rows: RowTiling::Uniform { rows },
                    cols,
                    grid: serde_json::from_value(
                        entries[&format!("{stem}.{suffix}")]["shape"].clone(),
                    )?,
                })
            } else {
                None
            };
            let tensor = logical_name(metadata, sources.as_ref(), layer, stem, true)?;
            operands.push(DenseOperand {
                tensor,
                shard: path.strip_prefix(snapshot)?.display().to_string(),
                encoding,
                scale,
                shape: vec![r[1] as usize, r[2] as usize],
                bytes,
                sharded_side: r[4] as usize,
                channels_per_shard: r[5] as usize,
                rotation: if r[6] == 0 {
                    None
                } else {
                    Some(rotations[r[6] as usize - 1].trim().to_string())
                },
                kernel: kernel.map(str::to_string),
            });
            claimed.insert(name.clone());
            claimed.insert(format!("{stem}.checksum"));
        }
        for (name, value) in entries {
            if name.starts_with("__") || claimed.contains(name) {
                continue;
            }
            let encoding = match value["dtype"].as_str() {
                Some("BF16") => Encoding::Bf16,
                Some("F32") => Encoding::F32,
                Some("F16") => Encoding::F16,
                other => bail!("unsupported unrecorded dense tensor {name}: {other:?}"),
            };
            let tensor = logical_name(metadata, sources.as_ref(), layer, name, false)?;
            let shape = serde_json::from_value(value["shape"].clone())?;
            operands.push(DenseOperand {
                tensor,
                shard: path.strip_prefix(snapshot)?.display().to_string(),
                encoding,
                scale: None,
                shape,
                bytes: header.extent(name)?.1,
                sharded_side: 0,
                channels_per_shard: 0,
                rotation: None,
                kernel: None,
            });
        }
    }
    Ok(operands)
}

fn width(value: &Value, stored: &BTreeSet<usize>, context: &str) -> Result<usize> {
    let k = value.as_u64().context("manifest width must be unsigned")? as usize;
    ensure!(
        stored.contains(&k) && (2..=4).contains(&k),
        "{context}: manifest requests absent K{k}"
    );
    Ok(k)
}

struct Layer {
    id: usize,
    widths: BTreeSet<usize>,
    shared_widths: BTreeSet<usize>,
}
/// Discover published manifest names; widths and TP1..8 byte inventory come from `inspect`.
pub fn manifest_names(snapshot: &Path) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(snapshot.join("manifests"))? {
        let entry = entry?;
        let filename = entry.file_name();
        let Some(name) = filename.to_str().and_then(|name| name.strip_prefix("exlr8-manifest-"))
            .and_then(|name| name.strip_suffix(".json")) else { continue; };
        manifest_identity(snapshot, name)?;
        names.push(name.to_owned());
    }
    names.sort();
    ensure!(!names.is_empty(), "EXLR8 checkpoint has no published manifests");
    Ok(names)
}

pub(crate) fn manifest_identity(snapshot: &Path, name: &str) -> Result<(Value, String)> {
    use sha2::{Digest, Sha256};
    ensure!(!name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_'),
        "manifest must be a published name, not a path");
    let mut bytes = Vec::new();
    File::open(snapshot.join(format!("manifests/exlr8-manifest-{name}.json")))?
        .take((64 << 20) + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 64 << 20, "oversized EXLR8 manifest");
    let value: Value = serde_json::from_slice(&bytes)?;
    ensure!(value["format"] == "exlr8-v2-manifest" && value["name"] == name,
        "invalid EXLR8 manifest identity");
    let set_id = value["set_id"].as_str().context("missing manifest set_id")?;
    ensure!(set_id.len() == 64 && set_id.bytes().all(|c| c.is_ascii_hexdigit()), "invalid EXLR8 set_id");
    Ok((value, format!("{:x}", Sha256::digest(&bytes))))
}

fn manifest(
    snapshot: &Path,
    name: &str,
    hidden: usize,
    units: usize,
    experts: usize,
    layers: &[Layer],
) -> Result<ManifestPlan> {
    let value = manifest_identity(snapshot, name)?.0;
    let set_id = value["set_id"]
        .as_str()
        .context("missing manifest set_id")?
        .to_owned();
    ensure!(
        set_id.len() == 64 && set_id.bytes().all(|c| c.is_ascii_hexdigit()),
        "invalid EXLR8 set_id"
    );
    let mut ranks = (1..=8)
        .map(|n| (n, vec![RankBytes::empty(); n]))
        .collect::<BTreeMap<_, _>>();
    let mut widths = BTreeMap::new();
    let mut shared_bytes = 0;
    for layer in layers {
        let l = &value["layers"][layer.id.to_string()];
        let mut selected = Vec::new();
        for projection in ["gate", "up", "down"] {
            let rows = l[projection]
                .as_array()
                .with_context(|| format!("missing {projection} layer {}", layer.id))?;
            ensure!(rows.len() == experts, "manifest expert count mismatch");
            for (e, row) in rows.iter().enumerate() {
                if projection != "down" {
                    ensure!(
                        row.as_array().is_some_and(|r| r.len() == units),
                        "manifest unit count mismatch"
                    );
                }
                for u in 0..units {
                    let k = width(
                        if projection == "down" { row } else { &row[u] },
                        &layer.widths,
                        projection,
                    )?;
                    *widths.entry(k).or_insert(0) += 1;
                    selected.push((e, u, projection, k));
                }
            }
            let shared = &l["shared"][projection];
            if projection != "down" {
                ensure!(
                    shared.as_array().is_some_and(|r| r.len() == units),
                    "manifest shared unit count mismatch"
                );
            }
            let mut tiers = BTreeSet::new();
            for u in 0..units {
                let k = width(
                    if projection == "down" {
                        shared
                    } else {
                        &shared[u]
                    },
                    &layer.shared_widths,
                    "shared",
                )?;
                shared_bytes += (hidden * 16 * k + 128 * 2) as u64;
                tiers.insert(k);
            }
            shared_bytes += (tiers.len() * (hidden / 128) * 2) as u64;
        }
        shared_bytes += (2 * hidden) as u64;
        for (&n, sizes) in &mut ranks {
            let mut blocks = BTreeSet::new();
            for &(e, u, projection, k) in &selected {
                let rank = owner(units, e, u, layer.id, n);
                sizes[rank].trellis += (hidden * 16 * k) as u64;
                sizes[rank].channels += 128 * 2;
                if blocks.insert((rank, e, projection, k)) {
                    sizes[rank].blocks += (hidden / 128 * 2) as u64;
                }
            }
            for size in sizes {
                size.signs += (2 * hidden) as u64;
                size.finish();
            }
        }
    }
    let count = widths.values().sum::<u64>();
    ensure!(count > 0, "empty EXLR8 manifest");
    let routed_bpw = widths
        .iter()
        .map(|(k, count)| (*k as u64 * count) as f64)
        .sum::<f64>()
        / count as f64;
    Ok(ManifestPlan {
        name: name.into(),
        version: value["version"]
            .as_str()
            .context("missing manifest version")?
            .into(),
        set_id,
        routed_bpw,
        widths,
        ranks,
        shared_bytes,
    })
}

/// EXLR8 FORMAT.md unit ownership, independent of any precomputed index slice.
pub fn owner(units: usize, expert: usize, unit: usize, layer: usize, ranks: usize) -> usize {
    cuteafd_core::tp_units::unit_owner(cuteafd_core::tp_units::UnitRule::Rotated,
        units, expert, unit, layer, ranks).expect("validated EXLR8 unit geometry")
}

fn geometry(
    snapshot: &Path,
    config: &Value,
    hidden: usize,
    units: usize,
    experts: usize,
    count: usize,
    first: usize,
) -> Result<Vec<Layer>> {
    let mut layers = Vec::new();
    for layer in first..count {
        let path = snapshot.join(format!("experts/exlr8-layer-{layer:03}.index.safetensors"));
        let header = Header::open(&path)?;
        header.validate()?;
        let metadata = &header.value["__metadata__"];
        let text = config.get("text_config").unwrap_or(config);
        for (key, expected) in [
            ("hidden_size", hidden),
            ("moe_intermediate_size", units * 128),
            ("n_routed_experts", experts),
            ("num_hidden_layers", number(text, "num_hidden_layers")?),
            ("first_moe_layer", first),
        ] {
            if let Some(declared) = metadata.get(key) {
                let declared = declared.as_str().context("EXLR8 geometry metadata must be a string")?
                    .parse::<usize>()?;
                ensure!(declared == expected,
                    "EXLR8 geometry {key}: metadata {declared} != config {expected}");
            }
        }
        ensure!(
            header.value["signs.in"]["shape"] == serde_json::json!([hidden])
                && header.value["signs.out"]["shape"] == serde_json::json!([hidden]),
            "EXLR8 hidden signs mismatch"
        );
        let parse_widths = |name: &str| -> Result<BTreeSet<usize>> {
            metadata[name]
                .as_str()
                .context("missing width list")?
                .split(',')
                .map(|k| k.parse::<usize>().context("invalid width"))
                .collect()
        };
        let widths = parse_widths("widths")?;
        let shared_widths = parse_widths("shared_widths")?;
        for (prefix, es, ks) in [("", experts, &widths), ("shared.", 1, &shared_widths)] {
            for &k in ks {
                ensure!((2..=4).contains(&k), "unsupported EXLR8 K{k}: add decoder");
                let index = format!("{prefix}k{k}.index");
                ensure!(
                    header.value[&index]["shape"] == serde_json::json!([es, 3, units, 2]),
                    "EXLR8 index geometry mismatch {index}"
                );
                for (projection, channel, block) in [
                    ("gate", "svh", "su_block"),
                    ("up", "svh", "su_block"),
                    ("down", "suh", "sv_block"),
                ] {
                    ensure!(
                        header.value[format!("{prefix}k{k}.{projection}.{channel}")]["shape"]
                            == serde_json::json!([es, units * 128]),
                        "EXLR8 channel geometry mismatch"
                    );
                    ensure!(
                        header.value[format!("{prefix}k{k}.{projection}.{block}")]["shape"]
                            == serde_json::json!([es, hidden / 128]),
                        "EXLR8 block geometry mismatch"
                    );
                }
                let raw = header.read(&path, &index)?;
                ensure!(
                    raw.len() == es * 3 * units * 2 * 8,
                    "EXLR8 index length mismatch"
                );
                let weight_path =
                    snapshot.join(format!("experts/exlr8-layer-{layer:03}.k{k}.safetensors"));
                let weight = Header::open(&weight_path)?;
                weight.validate()?;
                let bytes = (hidden * 16 * k) as u64;
                let stride = if weight.value["__metadata__"]["pad_halves"] == "true" {
                    bytes.div_ceil(65536) * 65536
                } else {
                    bytes
                };
                for e in 0..es {
                    for p in 0..3 {
                        for u in 0..units {
                            let start = ((e * 3 + p) * units + u) * 16;
                            let offset =
                                u64::from_le_bytes(raw[start..start + 8].try_into().unwrap());
                            let length =
                                u64::from_le_bytes(raw[start + 8..start + 16].try_into().unwrap());
                            let stem = ["gate", "up", "down"][p];
                            let (base, extent) =
                                weight.extent(&format!("{prefix}trellis.{stem}"))?;
                            ensure!(
                                offset == base + (e * units + u) as u64 * stride
                                    && length == bytes
                                    && offset + length <= base + extent,
                                "EXLR8 index range mismatch layer {layer} K{k} e{e} u{u} {stem}"
                            );
                        }
                    }
                }
            }
        }
        layers.push(Layer {
            id: layer,
            widths,
            shared_widths,
        });
    }
    Ok(layers)
}

pub fn inspect(
    snapshot: &Path,
    selected: &str,
    sparks: usize,
    rtx: usize,
    spark_budgets: &[u64],
    coordinator_budget: u64,
) -> Result<Exlr8Plan> {
    ensure!(
        (1..=2).contains(&rtx) && sparks <= 8,
        "EXLR8 layout needs 1-2 RTX and 0-8 Sparks"
    );
    let config = read_json(&snapshot.join("config.json"))?;
    let cfg = ExpertGeometry::from_hf(&config)?;
    let ExpertGeometry { hidden, intermediate, experts, layers: count, first, .. } = cfg;
    ensure!(
        hidden > 0
            && hidden % 128 == 0
            && intermediate > 0
            && intermediate % 128 == 0
            && experts > 0
            && count > first,
        "invalid EXLR8 geometry"
    );
    let layers = geometry(
        snapshot,
        &config,
        hidden,
        intermediate / 128,
        experts,
        count.checked_add(cfg.mtp_layers).context("EXLR8 layer extent overflow")?,
        first,
    )?;
    // Validate checkpoint MTP records, but retain backbone-only serving fit bytes.
    let layers = layers.into_iter().filter(|layer| layer.id < count).collect::<Vec<_>>();
    let dense = dense_operands(snapshot, count)?;
    let dense_source = "checkpoint native EXLR8 records (no BF16 conversion)".to_owned();
    let names = manifest_names(snapshot)?;
    ensure!(names.iter().any(|name| name == selected),
        "EXLR8 selected manifest {selected:?} is absent; published manifests: {}", names.join(", "));
    let mut manifests = Vec::new();
    for name in names {
        manifests.push(manifest(
            snapshot,
            &name,
            hidden,
            intermediate / 128,
            experts,
            &layers,
        )?);
    }
    ensure!(
        manifests.iter().all(|m| m.set_id == manifests[0].set_id),
        "manifest weight set_id mismatch"
    );
    let dense_bytes = dense.iter().map(|d| d.bytes).sum::<u64>();
    let mut fit = Vec::new();
    for manifest in &manifests {
        for rtx in 1..=2 {
            for sparks in 0..=8 {
                let coordinator_bytes = dense_bytes + manifest.shared_bytes;
                let rank_bytes = if sparks == 0 {
                    vec![]
                } else {
                    manifest.ranks[&sparks].iter().map(|r| r.total).collect()
                };
                let local = if sparks == 0 {
                    manifest.ranks[&rtx].iter().map(|r| r.total).max().unwrap()
                } else {
                    0
                };
                let per_gpu = dense_bytes + manifest.shared_bytes.div_ceil(rtx as u64) + local;
                fit.push(Fit {
                    manifest: manifest.name.clone(),
                    rtx,
                    sparks,
                    rank_bytes: rank_bytes.clone(),
                    coordinator_bytes,
                    coordinator_per_gpu_upper_bound: per_gpu,
                    weights_fit: per_gpu <= coordinator_budget
                        && rank_bytes.iter().enumerate().all(|(rank, bytes)| spark_budgets.get(rank).is_some_and(|cap| *bytes <= *cap)),
                });
            }
        }
    }
    let selected_weights_fit = fit
        .iter()
        .find(|f| f.manifest == selected && f.rtx == rtx && f.sparks == sparks)
        .unwrap()
        .weights_fit;
    let mut missing = dense
        .iter()
        .filter_map(|d| d.kernel.clone())
        .collect::<BTreeSet<_>>();
    for manifest in &manifests {
        for k in manifest.widths.keys() {
            missing.insert(format!("exlr8_unit_experts_k{k}_a16_sm121_and_sm120"));
        }
    }
    Ok(Exlr8Plan { format:FORMAT.into(), scheme:SCHEME.into(), selected_manifest:selected.into(),
        manifest_choice:"Published checkpoint manifests are independent width selections; no alias or synthesized mixed-width profile is applied.".into(),
        dense_source, dense, dense_bytes, manifests, fit, selected_weights_fit,
        missing_kernels:missing.into_iter().collect(), supported:false,
        notes:vec![format!("{count} backbone layers and {} checkpoint MTP layers inventoried; DFlash2 serving does not execute MTP. Shared experts remain on coordinator.", cfg.mtp_layers),
            "Rank bytes = selected unit payloads + selected channel vectors + deduplicated projection/width block scales + signs. Index/checksum/error-table staging is not resident weight storage.".into(),
            "Fit is weight-only, not serving admission: no kernels, descriptors, KV, workspaces, graphs or drafter charged. Two-RTX coordinator bound replicates dense and splits shared experts.".into(),
            "TP1..8 inventory is supported; serving admission additionally requires native family adapters and published kernels.".into()] })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;

    #[test]
    fn suffix_candidate_costs_equal_independent_suffix_censuses() -> Result<()> {
        use crate::plan::{spark_executions::{admit_family, SparkBackend}, testing::exlr8};
        let root = tempfile::tempdir()?;
        exlr8::glm_admission_snapshot(root.path());
        let metadata = residency::MetadataInput::open(root.path(), "k4")?;
        let programs = exlr8::glm_admission_programs();
        let geometry = cuteafd_core::ExpertGeometry { hidden: 6144, intermediate: 2048,
            experts: 256, topk: 8, layers: 2, activation: cuteafd_core::ExpertActivation::SiluUnclamped };
        for world in [1, 4, 6, 8] {
            for activations in [PrefillActivations::A16, PrefillActivations::A8] {
                let executions = admit_family("glm5", &SparkBackend::Exlr8.exports(), None, 2752, 3)?;
                // Repeated layer IDs exercise nonempty suffixes without a second
                // checkpoint; the baseline independently sums every suffix.
                let layers = [1, 1, 1];
                let costs = spark_candidate_bytes(&metadata, &programs, geometry, &executions,
                    world, &layers, activations)?;
                for count in 0..=layers.len() {
                    for rank in 0..world {
                        let expected = if count == layers.len() { 0 } else {
                            let facts = layers[count..].iter().map(|&layer|
                                metadata.admission_geometry(layer, world, rank, residency::ExpertSet::Routed))
                                .collect::<std::result::Result<Vec<_>, _>>()?;
                            let weights = facts.iter().map(|(bytes, _)| *bytes as u64).sum::<u64>();
                            let units = facts.iter().map(|(_, units)| *units).max().unwrap();
                            weights + crate::serving_capacity::spark_waves::exlr8_worker_bytes(
                                &programs, &executions, geometry, units, activations)?
                                + cuteafd_core::memory_layout::spark_runtime_reserve_bytes(weights).unwrap()
                        };
                        assert_eq!(costs[count][rank], expected, "world={world} count={count} rank={rank}");
                    }
                }
                assert_eq!(spark_candidate_bytes(&metadata, &programs, geometry, &executions,
                    world, &[], activations)?, vec![vec![0; world]]);
            }
        }
        Ok(())
    }

    #[test]
    fn native_min_max_worker_devices_preserve_residents_and_rtx_layout() {
        use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout, MemoryLayout};
        for (gpus, ranks) in [(1, 4), (2, 6)] {
            for budget in [108u64 << 30, 104u64 << 30] {
                let layout = super::super::layout::LayoutOptions { spark_bytes: budget, ..Default::default() };
                let mut memory = MemoryLayout { devices: (0..gpus).map(|index| DeviceLayout {
                    kind: DeviceKind::Rtx, index, capacity_bytes: 96 << 30, worker_budget_bytes: 0,
                    items: Vec::new(), kv_tokens: 262144,
                }).collect(), pool_tokens: 262144, waste: Vec::new(), notes: Vec::new() };
                let rtx = memory.devices.clone();
                let residents = (0..ranks).map(|rank| (80 << 30) + rank as u64).collect::<Vec<_>>();
                append_spark_devices(&mut memory, &layout, &residents).unwrap();
                assert_eq!(&memory.devices[..gpus as usize], rtx.as_slice());
                assert_eq!(memory.pool_tokens, 262144);
                for (rank, device) in memory.devices[gpus as usize..].iter().enumerate() {
                    assert_eq!(device.index, rank as u32);
                    assert_eq!(device.worker_budget_bytes, budget);
                    assert_eq!(device.capacity_bytes, budget);
                    assert_eq!(device.items.len(), 3);
                    assert_eq!(device.used_bytes(), residents[rank]
                        + cuteafd_core::memory_layout::spark_runtime_reserve_bytes(residents[rank]).unwrap());
                    assert_eq!(device.items[0].bytes, residents[rank]);
                }
                let with_sparks = memory.clone();
                append_spark_devices(&mut memory, &layout, &[]).unwrap();
                assert_eq!(memory, with_sparks);
            }
        }
        let body = include_str!("exlr8.rs").split("pub(super) fn native_plan_of(").nth(1).unwrap()
            .split("fn append_spark_devices(").next().unwrap();
        assert!(body.contains("append_spark_devices(&mut memory, layout, &residents)"));
    }

    #[test]
    fn native_min_vision_weights_and_scratch_are_on_spark_zero() {
        use cuteafd_core::memory_layout::{Category, DeviceKind, MemoryLayout};
        let mut memory = MemoryLayout { devices: Vec::new(), pool_tokens: 2097152,
            waste: Vec::new(), notes: Vec::new() };
        let encoder = super::super::encoder::EncoderPlacement {
            kind: super::super::encoder::EncoderKind::Spark { rank: 0 },
            weights: 1_128_026_176, scratch: 791_907_584, replicas: Vec::new(),
            reason: "bundled tower".into(), shortfall: 0,
        };
        append_spark_devices(&mut memory, &Default::default(), &[105_213_559_040]).unwrap();
        append_spark_encoder(&mut memory, Some(&encoder)).unwrap();
        let device = &memory.devices[0];
        assert_eq!((device.kind, device.index), (DeviceKind::Spark, 0));
        assert_eq!(device.items.len(), 5);
        assert_eq!((device.items[3].category, device.items[3].bytes), (Category::Weights, encoder.weights));
        assert_eq!((device.items[4].category, device.items[4].bytes), (Category::Workspace, encoder.scratch));
        assert_eq!(device.items.iter().map(|item| item.bytes).sum::<u64>(), 107_133_492_800
            + cuteafd_core::memory_layout::spark_runtime_reserve_bytes(105_213_559_040).unwrap());
        assert_eq!(memory.pool_tokens, 2097152);
    }

    #[test]
    fn native_flash_k4_min_merges_tower_and_experts_on_spark_zero() {
        use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout};
        let layout = super::super::layout::LayoutOptions::default();
        let encoder = super::super::encoder::EncoderPlacement {
            kind: super::super::encoder::EncoderKind::Spark { rank: 0 },
            weights: 1_128_026_176, scratch: 791_907_584, replicas: Vec::new(),
            reason: "bundled tower".into(), shortfall: 0,
        };
        // The Flash native adapter returns the admitted tower before EXLR8's
        // shared finalization adds exact routed-expert residency.
        let runtime = 512 << 20;
        let experts = 105_213_559_040;
        let mut memory = MemoryLayout { devices: vec![DeviceLayout {
            kind: DeviceKind::Spark, index: 0, capacity_bytes: layout.spark_capacity(0),
            worker_budget_bytes: layout.spark_capacity(0), kv_tokens: 0,
            items: vec![Item::new(Category::Runtime, "context+modules", "tower only", runtime, Basis::Calibrated),
                Item::new(Category::Weights, crate::media::still_tower::vision_weight_arena_label(), "bundled encoder", encoder.weights, Basis::Exact),
                Item::new(Category::Workspace, "vision scratch", "bundled encoder", encoder.scratch, Basis::Formula)],
        }], pool_tokens: 2097152, waste: Vec::new(), notes: Vec::new() };
        append_spark_devices(&mut memory, &layout, &[experts]).unwrap();
        append_spark_encoder(&mut memory, Some(&encoder)).unwrap();
        assert_eq!(memory.devices.len(), 1);
        let device = &memory.devices[0];
        assert_eq!((device.kind, device.index), (DeviceKind::Spark, 0));
        assert_eq!(device.worker_budget_bytes, layout.spark_capacity(0));
        assert_eq!(device.items.len(), 6);
        assert_eq!(device.items.iter().filter(|item| item.category == Category::Experts)
            .map(|item| item.bytes).sum::<u64>(), experts);
        assert_eq!(device.items.iter().map(|item| item.bytes).sum::<u64>(),
            runtime + encoder.weights + encoder.scratch + experts
            + cuteafd_core::memory_layout::spark_runtime_reserve_bytes(experts).unwrap());
        assert_eq!(memory.pool_tokens, 2097152);
    }

    fn write(path: &Path, metadata: Value, tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)>) {
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".into(), metadata);
        let mut offset = 0;
        for (name, dtype, shape, bytes) in &tensors {
            header.insert(
                (*name).into(),
                json!({"dtype":dtype,"shape":shape,"data_offsets":[offset,offset+bytes.len()]}),
            );
            offset += bytes.len();
        }
        let data = serde_json::to_vec(&header).unwrap();
        let mut file = File::create(path).unwrap();
        file.write_all(&(data.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&data).unwrap();
        for (_, _, _, bytes) in tensors {
            file.write_all(&bytes).unwrap();
        }
    }
    fn metadata() -> Value {
        json!({"format":FORMAT,"scheme":SCHEME})
    }

    #[test]
    fn native_refuses_unqualified_combinations_before_checkpoint_reads() {
        let mut options = super::super::PlanOptions { placement: super::super::ExpertPlacement::Sparks { ranks: 4 },
            layout: Some(super::super::layout::LayoutOptions { host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram),
                rtx_bytes: vec![crate::placement::inventory::PRO_TOTAL_BYTES; 2], ..Default::default() }), ..Default::default() };
        let missing = Path::new("/no-native-checkpoint");
        let error = |o: &super::super::PlanOptions, manifest, draft| native_plan(missing, manifest, o, draft)
            .err().unwrap().to_string();
        for concurrency in [1, 4, 16, 17, 32, 64, 65, 128] {
            options.layout.as_mut().unwrap().concurrency = concurrency;
            if concurrency <= 64 {
                for family in ["glm5", "glm5_flash"] {
                    let (_, _, _, layout) = native_options("up1", &options, "off", family).unwrap();
                    assert_eq!(layout.mimo_prefix_entries, cuteafd_core::concurrency::prefix_entries(concurrency));
                }
            } else {
                assert!(error(&options, "up1", "off").contains("capacity 64"));
            }
        }
        options.layout.as_mut().unwrap().concurrency = 0;
        assert!(!error(&options, "k4", "off").contains("published name"));
        assert!(error(&options, "../bad", "off").contains("manifest"));
        assert!(error(&options, "up1", "mtp").contains("off or dflash2"));
        for gpus in 0..=3 {
            options.layout.as_mut().unwrap().rtx_bytes = vec![96 << 30; gpus];
            assert_eq!(error(&options, "up1", "off").contains("1..=2 RTX"), !(1..=2).contains(&gpus));
            if !(1..=2).contains(&gpus) { continue; }
            for attention in [None, Some(crate::placement::AttentionPlacement::Heads),
                Some(crate::placement::AttentionPlacement::Context), Some(crate::placement::AttentionPlacement::Layers)] {
                options.attention_placement = attention;
                // Explicit Heads and Layers leave the two-GPU Context default unchanged.
                assert_eq!(native_options("up1", &options, "off", "glm5").is_ok(),
                    attention.is_none_or(|a| a == crate::placement::AttentionPlacement::Heads
                        || (gpus == 2 && matches!(a, crate::placement::AttentionPlacement::Context | crate::placement::AttentionPlacement::Layers))));
                assert_eq!(native_options("k4", &options, "off", "glm5_flash").is_ok(),
                    gpus == 2 || attention.is_none_or(|a| a == crate::placement::AttentionPlacement::Heads));
            }
            options.attention_placement = None;
        }
        options.layout.as_mut().unwrap().rtx_bytes = vec![32 << 30; 2];
        options.placement = super::super::ExpertPlacement::Local;
        assert!(native_options("up1", &options, "off", "glm5").is_err());
        let (world, _, _, flash) = native_options("k4", &options, "dflash2", "glm5_flash").unwrap();
        assert_eq!(world, 0);
        assert!(flash.force_gpu_embedding && !flash.glmf_drafter_disabled);
    }

    #[test]
    fn dense_record_encodings_and_rotations_are_native() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        std::fs::create_dir(root.join("dense")).unwrap();
        let mut metadata = metadata();
        metadata["layer"] = json!("0");
        let record = [1i64, 128, 128, 4, 1, 128, 2, 1]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        write(
            &root.join("dense/exlr8-dense-000.safetensors"),
            metadata,
            vec![
                ("self_attn.q_b_proj.record", "I64", vec![8], record),
                (
                    "self_attn.q_b_proj.trellis",
                    "U8",
                    vec![1, 8192],
                    vec![0; 8192],
                ),
                ("self_attn.q_b_proj.suh", "F16", vec![128], vec![0; 256]),
                ("self_attn.q_b_proj.svh", "F16", vec![128], vec![0; 256]),
            ],
        );
        let operands = dense_operands(root, 1).unwrap();
        assert_eq!(operands.len(), 1);
        let operand = &operands[0];
        assert_eq!(operand.tensor, "model.layers.0.self_attn.q_b_proj.weight");
        assert_eq!(
            operand.encoding,
            Encoding::Trellis {
                k: 4,
                codebook: TrellisCodebook::E4M3,
                rotation: 2
            }
        );
        assert_eq!(operand.rotation.as_deref(), Some("q_resid"));
        assert_eq!(operand.bytes, 8192 + 512);
        assert!(operand
            .kernel
            .as_deref()
            .unwrap()
            .contains("trellis_linear"));
    }

    fn fixture_manifest(root: &Path, name: &str, gate: Value) {
        std::fs::create_dir_all(root.join("manifests")).unwrap();
        std::fs::write(
            root.join(format!("manifests/exlr8-manifest-{name}.json")),
            json!({
                "format":"exlr8-v2-manifest","name":name,"version":"test","set_id":"a".repeat(64),
                "layers":{"3":{"gate":gate,"up":[[3,3,3,3]],"down":[4],
                    "shared":{"gate":[3,3,3,3],"up":[3,3,3,3],"down":4}}}
            })
            .to_string(),
        )
        .unwrap();
    }
    fn layer() -> Layer {
        Layer {
            id: 3,
            widths: BTreeSet::from([2, 3, 4]),
            shared_widths: BTreeSet::from([3, 4]),
        }
    }

    #[test]
    fn manifest_mixed_units_count_bytes_and_deduplicate_blocks() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        fixture_manifest(root, "mixed", json!([[2, 3, 4, 2]]));
        let plan = manifest(root, "mixed", 128, 4, 1, &[layer()]).unwrap();
        assert_eq!(plan.routed_bpw, 39.0 / 12.0);
        for n in 1..=7 {
            assert_eq!(
                plan.ranks[&n].iter().map(|r| r.trellis).sum::<u64>(),
                128 * 16 * 39
            );
            assert_eq!(
                plan.ranks[&n].iter().map(|r| r.channels).sum::<u64>(),
                12 * 128 * 2
            );
            assert_eq!(
                plan.ranks[&n].iter().map(|r| r.signs).sum::<u64>(),
                n as u64 * 128 * 2
            );
        }
        // One rank: gate's three tiers + up's K3 + down's K4, each one block scale.
        assert_eq!(plan.ranks[&1][0].blocks, 5 * 2);
        assert_eq!(plan.ranks[&1][0].total, 128 * 16 * 39 + 12 * 256 + 10 + 256);
    }

    #[test]
    fn manifest_rejects_wrong_shapes_absent_widths_and_path_traversal() {
        let tmp = tempfile::tempdir().unwrap();
        fixture_manifest(tmp.path(), "bad", json!([[2, 3, 4]]));
        assert!(manifest(tmp.path(), "bad", 128, 4, 1, &[layer()])
            .unwrap_err()
            .to_string()
            .contains("unit count"));
        fixture_manifest(tmp.path(), "bad", json!([[2, 3, 4, 5]]));
        assert!(manifest(tmp.path(), "bad", 128, 4, 1, &[layer()])
            .unwrap_err()
            .to_string()
            .contains("absent K5"));
        assert!(manifest(tmp.path(), "../bad", 128, 4, 1, &[layer()])
            .unwrap_err()
            .to_string()
            .contains("published name"));
    }

    #[test]
    fn unknown_scheme_has_precise_refusal() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir(temp.path().join("experts")).unwrap();
        let path = temp
            .path()
            .join("experts/exlr8-layer-003.index.safetensors");
        let mut meta = metadata();
        meta["scheme"] = json!("future-scheme");
        write(&path, meta, vec![]);
        assert!(recognizes(temp.path()).unwrap());
        let error = Header::open(&path)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(error.contains("future-scheme") && error.contains("decoder"));
    }

    #[test]
    fn family_geometry_uses_nested_flash_reader_and_mtp_extent() {
        let mut config = super::super::testing::glm5_flash_config(4);
        config["text_config"]["num_nextn_predict_layers"] = json!(1);
        let cfg = ExpertGeometry::from_hf(&config).unwrap();
        assert_eq!((cfg.hidden, cfg.intermediate, cfg.experts, cfg.layers, cfg.first, cfg.mtp_layers),
            (4096, 2048, 288, 4, 1, 1));
        config["text_config"]["layer_types"] = json!([]);
        assert!(ExpertGeometry::from_hf(&config).is_err());
        let glm = super::super::testing::glm5_config();
        let cfg = ExpertGeometry::from_hf(&glm).unwrap();
        assert_eq!(cfg.hidden, 6144);
    }

    #[test]
    fn manifest_discovery_uses_published_names_without_aliases() {
        let root = tempfile::tempdir().unwrap();
        for name in ["k2", "k4", "future-profile"] {
            fixture_manifest(root.path(), name, json!([[3,3,3,3]]));
        }
        assert_eq!(manifest_names(root.path()).unwrap(), ["future-profile", "k2", "k4"]);
        let path = root.path().join("manifests/exlr8-manifest-k4.json");
        let mut value: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        value["name"] = json!("up1");
        std::fs::write(path, value.to_string()).unwrap();
        assert!(manifest_names(root.path()).is_err());
    }

    #[test]
    fn dense_source_names_preserve_flash_vocab_and_qualified_vision_names() {
        let metadata = json!({"source_names": json!({
            "embed_tokens": "model.language_model.embed_tokens.weight",
            "norm.weight": "model.language_model.norm.weight"
        }).to_string()});
        let sources = source_names(&metadata).unwrap().unwrap();
        assert_eq!(logical_name(&metadata, Some(&sources), None, "embed_tokens", true).unwrap(),
            "model.language_model.embed_tokens.weight");
        assert_eq!(logical_name(&metadata, Some(&sources), None, "norm.weight", false).unwrap(),
            "model.language_model.norm.weight");
        assert!(logical_name(&metadata, Some(&sources), None, "missing", true).is_err());
        assert_eq!(logical_name(&json!({}), None, None, "model.visual.blocks.0.norm.weight", false).unwrap(),
            "model.visual.blocks.0.norm.weight");
    }

    #[test]
    fn ownership_rotates_every_layer_and_balances_all_units() {
        for n in 3..=7 {
            for layer in [3, 40, 77] {
                let mut counts = vec![0usize; n];
                for e in 0..257 {
                    for u in 0..16 {
                        counts[owner(16, e, u, layer, n)] += 1;
                    }
                }
                assert_eq!(counts.iter().sum::<usize>(), 257 * 16);
                assert!(counts.iter().max().unwrap() - counts.iter().min().unwrap() <= 1);
            }
        }
        assert_eq!(
            (0..16)
                .filter(|u| owner(16, 256, *u, 40, 6) == 1)
                .collect::<Vec<_>>(),
            vec![5, 11]
        );
    }
}

#[cfg(test)]
std::thread_local! { static UNCACHED_CENSUS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

#[cfg(test)]
fn uncached_census_enabled() -> bool { UNCACHED_CENSUS.with(|enabled| enabled.get()) }

#[cfg(test)]
mod mounted_tests {
    #[test]
    #[ignore = "requires installed GLM EXLR8 snapshot, published PROGRAMS and parity output directory"]
    fn memoized_census_preserves_current_min_max_plan_json_bytes() {
        use crate::plan::{ExpertPlacement, PlanInput, PlanOptions, layout::LayoutOptions};
        let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_EXLR8_TEST_SNAPSHOT").expect("CUTEAFD_EXLR8_TEST_SNAPSHOT"));
        let programs = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").expect("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS"));
        crate::plan::inputs::validate_placement_inputs(&programs).unwrap();
        let output = std::path::PathBuf::from(std::env::var_os("CUTEAFD_EXLR8_PARITY_OUTPUT").expect("CUTEAFD_EXLR8_PARITY_OUTPUT"));
        std::fs::create_dir_all(&output).unwrap();
        struct Reset;
        impl Drop for Reset { fn drop(&mut self) { super::UNCACHED_CENSUS.with(|flag| flag.set(false)); } }
        let _reset = Reset;
        for name in ["exlr8-min", "exlr8-max"] {
            let gpus = if name.ends_with("max") { 2 } else { 1 };
            let options = PlanOptions {
                placement: ExpertPlacement::Sparks { ranks: if gpus == 2 { 6 } else { 4 } },
                attention_placement: Some(if gpus == 2 { crate::placement::AttentionPlacement::Context }
                    else { crate::placement::AttentionPlacement::Heads }),
                layout: Some(LayoutOptions { rtx_bytes: vec![crate::placement::inventory::PRO_TOTAL_BYTES; gpus],
                    host_memory: Some(crate::plan::testing::SimulatedHost { host_ram: (256 << 30, 256 << 30), ..crate::plan::testing::SimulatedHost::raptor() }.host_ram), host_cache_bytes: Some(32 << 30),
                    workspace_manifest: Some(programs.clone()), glm5_drafter_disabled: true, ..Default::default() }),
                ..Default::default()
            };
            let plan = |uncached| {
                super::UNCACHED_CENSUS.with(|flag| flag.set(uncached));
                let start = std::time::Instant::now();
                let input = PlanInput::open(&snapshot).unwrap();
                let native = input.exlr8_native_plan("up1", &options, "off").unwrap();
                let elapsed = start.elapsed();
                assert!(elapsed < std::time::Duration::from_secs(30), "{name}: {elapsed:?}");
                println!("{name} uncached={uncached} wall_seconds={:.6}", elapsed.as_secs_f64());
                // Match the complete `cuteafd plan --json` payload, not a layout projection.
                let bytes = serde_json::to_vec_pretty(&native.report).unwrap();
                let deployment_options = crate::plan::deployment::DeploymentOptions {
                    rtx_gpus: gpus, speculator: "off".into(), ..Default::default()
                };
                let deployment = crate::plan::deployment::DeploymentSpec::from_exlr8(&native, &deployment_options).unwrap();
                let deployment_bytes = serde_json::to_vec_pretty(&deployment).unwrap();
                let arm = if uncached { "uncached" } else { "memoized" };
                std::fs::write(output.join(format!("{name}-{arm}.json")), &bytes).unwrap();
                std::fs::write(output.join(format!("{name}-{arm}-deployment.json")), &deployment_bytes).unwrap();
                (bytes, deployment_bytes)
            };
            let cached = plan(false);
            let uncached = plan(true);
            assert!(cached.0 == uncached.0, "{name}: complete native plan JSON bytes differ");
            assert!(cached.1 == uncached.1, "{name}: complete launcher deployment JSON bytes differ");
        }
    }

    #[test]
    #[ignore = "requires explicit installed-checkpoint input"]
    fn inspect_checkpoint_when_explicitly_supplied() {
        let snapshot = std::env::var_os("CUTEAFD_EXLR8_TEST_SNAPSHOT").expect("set CUTEAFD_EXLR8_TEST_SNAPSHOT for this installed test");
        let root = std::path::Path::new(&snapshot);
        assert!(super::recognizes(root).unwrap());
        let report = super::inspect(root, "bit325", 6, 2, &[100 << 30; 6], 80 << 30).unwrap();
        assert!(!report.supported);
        assert!(report.selected_weights_fit);
        assert_eq!(report.fit.len(), report.manifests.len() * 18);
        assert!(report.dense.iter().any(|d| d.tensor == "lm_head.weight"));
        assert!(report
            .dense
            .iter()
            .any(|d| matches!(d.encoding, super::Encoding::Int4 { group: 32 })));
        for manifest in &report.manifests {
            let total = manifest.ranks[&1][0].trellis;
            for n in 3..=7 {
                assert_eq!(
                    manifest.ranks[&n].iter().map(|r| r.trellis).sum::<u64>(),
                    total
                );
            }
        }
        if let Some(out) = std::env::var_os("CUTEAFD_EXLR8_TEST_REPORT") {
            std::fs::write(&out, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
            std::fs::write(
                std::path::Path::new(&out).with_extension("txt"),
                report.render(),
            )
            .unwrap();
        }
    }
}
