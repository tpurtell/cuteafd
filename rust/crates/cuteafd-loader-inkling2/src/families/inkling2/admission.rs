//! One fact gatherer for Inkling 2 admission (#1930 stage 1). `cuteafd plan
//! --layout` and serving startup both call [`gather`]; they differ only in
//! [`Coordinator`] (a planned card forecast vs one measured CUDA sample per
//! GPU). The result is the shared recipe
//! [`InklingInputs`](crate::placement::families::inkling2::InklingInputs),
//! which `placement::planner::solve` admits. No family code samples memory or
//! sizes a pool here.
use crate::{placement::families::inkling2 as shared, placement::families::inkling2::InklingInputs, placement::families::inkling2::LocalPackage, placement::families::inkling2::SparkCharge};
use cuteafd_loader_placement::{placement::planner::serving, placement::planner::Budget, placement::planner::Context, placement::planner::PrefillShape};
use cuteafd_loader_placement::{placement::ArchContext, placement::ResidentWeights, placement::SparkWorkingSet};
use crate::plan::families::inkling2::ExpertStorage;
use anyhow::Context as _;
use std::{path::Path, sync::Arc};

use super::{experts::{layer_experts, LayerExperts}, weight_layout::CoordinatorWeights, Inkling2Config};

/// A refusal both edges report the same way: what failed and how to fix it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{what}")]
pub struct Refused {
    pub what: String,
    pub how: String,
}

fn refused(what: impl Into<String>, how: impl Into<String>) -> Refused { Refused { what: what.into(), how: how.into() } }

/// The coordinator edge: planned cards or measured samples.
#[derive(Debug, Clone)]
pub enum Coordinator {
    /// Logical caps per GPU and the planner's physical card class.
    Planned { cards: Vec<cuteafd_loader_placement::placement::CoordinatorCard> },
    /// One CUDA sample per GPU before weights: (physical total, logical cap, free).
    Measured { samples: Vec<(u64, u64, u64)>, loaded_code: Vec<u64> },
}

impl Coordinator {
    pub fn gpus(&self) -> usize {
        match self { Self::Planned { cards } => cards.len(), Self::Measured { samples, .. } => samples.len() }
    }
    fn physical(&self, gpu: usize) -> u64 {
        match self { Self::Planned { cards } => cards[gpu].physical_bytes, Self::Measured { samples, .. } => samples[gpu].0 }
    }
    fn budget(&self, gpu: usize) -> Budget {
        match self {
            Self::Planned { cards } => shared::planned_budget(gpu as u8, cards[gpu].physical_bytes,
                cards[gpu].logical_bytes, ArchContext::for_device("sm_120", cards[gpu].physical_bytes).context_bytes),
            Self::Measured { samples, .. } => shared::measured_budget(gpu as u8, samples[gpu].0, samples[gpu].1,
                samples[gpu].2),
        }
    }
}

/// Every operator input admission reads, resolved once by the caller.
pub struct FactsRequest<'a> {
    pub vision: cuteafd_loader_plan::plan::MediaMode,
    pub vision_replicas: usize,
    pub media_cache_bytes: Option<u64>,
    pub checkpoint: &'a cuteafd_loader_placement::plan::Checkpoint,
    pub catalog: &'a cuteafd_loader_placement::OfficialV41Catalog,
    pub cfg: &'a Inkling2Config,
    pub kv_format: cuteafd_core::GqaRowServingLayout,
    pub swa_format: cuteafd_core::GqaRowServingLayout,
    pub drafter: Option<super::draft::Selection>,
    pub manifest_path: Option<&'a Path>,
    pub manifest: Option<Arc<serde_json::Value>>,
    pub coordinator: Coordinator,
    /// The resolved attention placement (`check_attention` on the plan edge,
    /// the launcher's resolved value at serve).
    pub attention: cuteafd_loader_placement::placement::AttentionPlacement,
    pub spark_ranks: usize,
    pub spark_bytes: u64,
    pub prefill: PrefillShape,
    /// `--decode-graphs` (default on): off charges no graph reserve.
    pub decode_graphs: bool,
    /// Whether the launch resolves zero-waste bucketed decode graphs (#650): the engine's
    /// startup decision at serve, [`crate::families::inkling2::buckets_resolved`] when
    /// planning. Charges the bucketed graph census.
    pub decode_graph_buckets: bool,
    /// Admitted per-lane decode/verify row budget (`DECODE_ROWS`, 1..=128).
    pub decode_rows: u32,
    /// Explicit context, or 0 for the checkpoint's maximum.
    pub context_tokens: u64,
    pub pool_tokens: Option<u64>,
    pub target_pool_tokens: Option<u64>,
    pub sequences: u64,
    pub host: (u64, u64),
    pub host_cache_bytes: Option<u64>,
    pub prefix_entries: u64,
    pub prefix_mark_budget: u64,
    pub replies: cuteafd_core::spark_reply::SparkReplyFormats,
    pub head: serving::BlasHead,
    pub expert_usage: bool,
    pub resident_weight_limit: ResidentWeights,
}

/// Slot selection counts distinct retained state; the host slabs and device
/// arenas still contain all physical parts, including replicated state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct MarkInventory {
    physical: u64,
    budget: u64,
}

impl MarkInventory {
    fn add(&mut self, bytes: usize, replicas: usize) -> anyhow::Result<()> {
        self.physical = self.physical.checked_add(u64::try_from(bytes)?).context("Inkling physical mark overflow")?;
        self.budget = self.budget.checked_add(u64::try_from(bytes.checked_sub(replicas)
            .context("Inkling mark replicas exceed physical bytes")?)?).context("Inkling mark budget overflow")?;
        Ok(())
    }
}

fn target_marks(cfg: &Inkling2Config, modes: &[cuteafd_loader_placement::placement::LayerMode],
    swa: cuteafd_core::GqaRowServingLayout) -> anyhow::Result<MarkInventory> {
    use cuteafd_loader_placement::placement::LayerMode;
    anyhow::ensure!(modes.len() == cfg.layers && cfg.local.len() == modes.len(), "Inkling mark layer count");
    let mut marks = MarkInventory::default();
    for (layer, mode) in modes.iter().enumerate() {
        let parts = if matches!(mode, LayerMode::Whole { .. }) { 1 } else { 2 };
        let layout = super::execution::SequenceLayout::with_swa(cfg, cfg.local[layer], parts, swa)?;
        let replicas = (layout.field("attn_conv_history")?.len() + layout.field("mlp_conv_history")?.len()) * (parts - 1);
        let physical = layout.bytes.checked_mul(parts).context("Inkling rank mark bytes overflow")?;
        marks.add(physical, replicas)?;
    }
    Ok(marks)
}

/// BMS candidate mark reconciliation reuses the existing head-partition
/// replica accounting; no BMS layout is admitted by this helper.
pub(super) fn bms_base_mark_bytes(cfg:&Inkling2Config,parts:usize,
    swa:cuteafd_core::GqaRowServingLayout)->anyhow::Result<(u64,u64)> {
    anyhow::ensure!(matches!(parts,1|2),"Inkling BMS mark head partition");
    let modes = shared::layer_modes(cfg,parts,cuteafd_loader_placement::placement::AttentionPlacement::Heads);
    let marks = target_marks(cfg,&modes,swa)?;
    Ok((marks.physical,marks.budget))
}

fn draft_marks(cfg: &crate::families::inkling2::recurrent_draft::RecurrentBlockConfig,
    format: cuteafd_core::GqaPlaneKvLayout, ranks: usize, head: usize) -> anyhow::Result<MarkInventory> {
    let metadata = cfg.window_mark_metadata_bytes()?;
    let mut marks = MarkInventory::default();
    for rank in 0..ranks {
        let bytes = cfg.window_mark_bytes(format, rank, ranks, head)?;
        // Keep the actual K/V shard extent and alignment padding in the
        // budget; only the duplicate header and last feature are removed.
        marks.add(bytes, if rank == head { 0 } else { metadata })?;
    }
    Ok(marks)
}

/// Shared installed executor owners, never a family scratch estimate. Each
/// independently retained native backend owns its scratch/output once.
pub fn local_package(catalog: &cuteafd_loader_placement::OfficialV41Catalog, manifest: Option<&Path>,
    gpus: usize, rows: u64) -> LocalPackage {
    let workspace = || -> anyhow::Result<LocalPackage> {
        anyhow::ensure!((1..=2).contains(&gpus), "Inkling local package requires one or two ranks");
        let routed = catalog.routed_experts();
        let tp2_rows = |wire, partial| {
            (gpus == 2).then(|| cuteafd_loader_placement::serving_capacity::OwnerTp2Rows::with_partial(
                routed.hidden as u64, routed.topk as u64, rows, wire, partial)).transpose()
        };
        let layers = (routed.first_layer..routed.layers).collect::<Vec<_>>();
        let exl3_requests = if catalog.exl3().is_some() { Some(cuteafd_loader_placement::placement::rtx_onboard::expert_workspace_requests(
            catalog, manifest, rows, gpus, "inkling2")?) } else { None };
        // Residency constructs descriptor/load tables; compute every physical
        // layer/rank once, not once for every onboarding prefix containing it.
        let exl3_regions = if let Some(exl3) = catalog.exl3() {
            (0..gpus).map(|gpu| layers.iter().map(|&layer| {
                let layout = exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), gpus, gpu)?;
                let name = if gpus == 1 { format!("BackboneFull {{ layer: {layer} }}.0") }
                    else { format!("BackboneTp2 {{ layer: {layer}, rank: {gpu} }}.0") };
                Ok((name, layout.device_arena_layout()?.1))
            }).collect::<anyhow::Result<Vec<_>>>()).collect::<anyhow::Result<Vec<_>>>()?
        } else { Vec::new() };
        let mut native_requests = std::collections::BTreeMap::<String, (usize, usize)>::new();
        // Keep each validated homogeneous group and its accumulated planes.
        // An ascending prefix can only extend the final group or append one;
        // all preceding layers already passed the same full header validation.
        struct NativeGroup {
            view: cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors,
            layers: Vec<usize>,
            regions: Vec<Vec<(String, usize)>>,
            resolved: usize,
        }
        let mut native_groups = Vec::<NativeGroup>::new();
        let mut backings = vec![Vec::new()];
        for count in 1..=layers.len() {
            let selected = &layers[..count];
            let mut owners = Vec::new();
            if let Some(tensors) = catalog.fp8() {
                let layer = layers[count - 1];
                let format = tensors.layer_format(layer)?;
                // Preserve homogeneous_layers' format, activation and
                // contiguity predicates, and validate the newly added layer.
                if let Some(group) = native_groups.last_mut().filter(|group|
                    group.view.format() == format
                    && group.view.activation(group.layers[0]) == tensors.activation(layer)
                    && group.layers.last().is_some_and(|last| last.checked_add(1) == Some(layer))) {
                    group.view.validate_layer(layer)?;
                    group.layers.push(layer);
                } else {
                    native_groups.push(NativeGroup { view: tensors.for_layer(layer)?, layers: vec![layer],
                        regions: vec![Vec::new(); gpus], resolved: 0 });
                }
                for group in &mut native_groups {
                    let view = &group.view;
                    let key = format!("{:?}", view.format());
                    let (scratch, output) = if let Some(&requests) = native_requests.get(&key) { requests } else {
                        let requests = cuteafd_loader_placement::placement::rtx_onboard::fp8_workspace_requests(view,
                            manifest, rows, gpus, "inkling2")?;
                        let scratch = *requests.first().context("native package scratch absent")?;
                        let (scratch, output, _) = cuteafd_loader_placement::serving_capacity::fp8moe_tp2_workspace(usize::try_from(scratch)?,
                            routed.hidden, usize::try_from(rows)?)?;
                        native_requests.insert(key, (scratch, output));
                        (scratch, output)
                    };
                    for gpu in 0..gpus {
                        if group.resolved < group.layers.len() {
                            group.regions[gpu].extend(cuteafd_loader_placement::serving_capacity::fp8_expert_regions(
                                &view.for_coordinator(), &group.layers[group.resolved..], gpus, gpu,
                                cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(128))?);
                        }
                        let regions = &group.regions[gpu];
                        let id = cuteafd_loader_placement::serving_capacity::expert_weight_arena_id("fp8", gpu as i32, regions)?;
                        owners.push(crate::placement::families::inkling2::LocalBacking { gpu,
                            layers: group.layers.clone(), arena: cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(id, regions.clone())?,
                            workspace: vec![("scratch".into(), scratch as u64), ("output".into(), output as u64)],
                            tp2_rows: tp2_rows(view.format() == cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Mxfp8, 2)? });
                    }
                    group.resolved = group.layers.len();
                }
            } else {
                let requests = exl3_requests.as_ref().context("Inkling EXL3 workspace absent")?;
                for gpu in 0..gpus {
                    let regions = exl3_regions[gpu][..count].to_vec();
                    let id = cuteafd_loader_placement::serving_capacity::expert_weight_arena_id("exl3", gpu as i32, &regions)?;
                    let last = requests.len().checked_sub(1).context("EXL3 output owner absent")?;
                    let workspace = requests.iter().enumerate().map(|(index, &bytes)|
                        (if index == last { "output".into() } else { format!("scratch.{index}") }, bytes)).collect();
                    owners.push(crate::placement::families::inkling2::LocalBacking { gpu, layers: selected.to_vec(),
                        arena: cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(id, regions)?, workspace, tp2_rows: tp2_rows(true, 4)? });
                }
            }
            backings.push(owners);
        }
        Ok(LocalPackage::Installed { backings })
    };
    workspace().unwrap_or_else(|error| LocalPackage::Missing(format!("{error:#}")))
}

/// Spark charges use the shared catalog's physical resident layout, the
/// shared typed-owner census, and endpoint I/O once per rank. Missing census
/// inputs remain explicit errors; no checkpoint-byte fraction sizes scratch.
pub fn spark_charges(catalog: &cuteafd_loader_placement::OfficialV41Catalog, experts: &[LayerExperts], routed: &[usize], ranks: usize,
    prefill: PrefillShape, ingress: cuteafd_core::SparkIngress) -> anyhow::Result<Vec<Vec<SparkCharge>>> {
    spark_charges_for_rows(catalog, experts, routed, ranks, prefill, shared::DECODE_ROWS, ingress)
}

pub fn spark_charges_for_rows(catalog: &cuteafd_loader_placement::OfficialV41Catalog, experts: &[LayerExperts], routed: &[usize], ranks: usize,
    prefill: PrefillShape, decode_rows: u32, ingress: cuteafd_core::SparkIngress) -> anyhow::Result<Vec<Vec<SparkCharge>>> {
    if ranks == 0 { return Ok(vec![Vec::new(); routed.len() + 1]); }
    anyhow::ensure!((2..=8).contains(&ranks), "Inkling 2 Spark worlds are 2..=8 ranks, not {ranks}");
    let exl3 = experts.iter().any(|layer| matches!(layer.storage, Some(ExpertStorage::Exl3 { .. })));
    let executions = shared::spark_executions_for_rows(prefill, exl3, decode_rows)?;
    // The K4/K5 Spark package owns the BF16 reply in shared scratch, including
    // when that scratch aliases the merged-wave slab. Inputs and routes are slot I/O.
    let owns_intake = ingress == cuteafd_core::SparkIngress::Fp8K32 && catalog.fp8().is_none()
        && catalog.exl3().is_some_and(|package| package.codebook() == cuteafd_loader_io::Exl3Codebook::Mcg
            && package.decoder_tiers() == [4, 5]);
    let endpoint = cuteafd_core::SparkEndpoint { ring_depth: None, capacity: u32::try_from(prefill.rows)?,
        ingress, partial_reply_bytes: None };
    let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(ranks)?;
    let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0).context("Spark runtime residual")?;
    let geometry = cuteafd_core::ExpertGeometry::INKLING2;
    let mut suffix_groups = (0..ranks).map(|_| None).collect::<Vec<_>>();
    // Lazily validate the complete native suffix in its original count-zero
    // order. A later suffix only drops entire groups or truncates its first
    // group. Cache plane resolution by rank/layer/slicing because a truncated
    // group may select its package recipe from a different first layer.
    use cuteafd_loader_placement::{formats::fp8_experts::Fp8ExpertTensors, formats::fp8_experts::Slicing};
    type Regions = Vec<(String, usize)>;
    let mut validated_groups = None::<Vec<(Fp8ExpertTensors, Vec<usize>)>>;
    let mut rank_regions = (0..ranks).map(|_| std::collections::BTreeMap::<usize, Vec<(Slicing, Regions)>>::new())
        .collect::<Vec<_>>();
    (0..=routed.len()).map(|count| {
        let working = SparkWorkingSet { rtx_layers: routed[..count].to_vec(), spark_layers: routed[count..].to_vec(),
            spark_ranks: ranks, prefill_lanes: shared::LANES };
        (0..ranks).map(|rank| {
            if count == routed.len() { return Ok(SparkCharge { experts: 0, owners: 0, runtime: 0 }); }
            let io = working.rank_endpoints_io(rank, geometry, &[endpoint], rings)?;
            if count == 0 && catalog.fp8().is_some() {
                suffix_groups[rank] = Some(cuteafd_loader_plan::plan::layout::spark_slots::native_catalog_suffix_groups(
                    catalog, "inkling2", &working, rank)?);
            }
            let workspace = executions.workspace_bytes(|extent| {
                if let Some(groups) = &suffix_groups[rank] {
                    groups.owner_bytes("inkling2", count, extent)
                } else {
                    cuteafd_loader_plan::plan::layout::spark_slots::catalog_owner_bytes(catalog, "inkling2", &working, rank, extent)
                }
            })?.context("Inkling 2 Spark owner sum overflow")?;
            let mut owners = io.serve_owners(workspace)?;
            if !owns_intake {
                owners = owners.checked_add(io.intake).context("Inkling 2 Spark owners")?;
            }
            let resident = if let Some(tensors) = catalog.fp8() {
                // The shared native worker packs all homogeneous groups in
                // one physical arena, in group/projection order.
                if validated_groups.is_none() {
                    validated_groups = Some(tensors.homogeneous_layers(&working.spark_layers)?);
                }
                let first = working.spark_layers[0];
                let mut regions = Vec::new();
                for (view, layers) in validated_groups.as_ref().unwrap() {
                    let kept = &layers[layers.partition_point(|&layer| layer < first)..];
                    let Some(&head) = kept.first() else { continue; };
                    let truncated;
                    let view = if head == layers[0] { view } else {
                        // The group head's metadata determines the native
                        // recipe; do not assume a different head has the
                        // same dynamic-amax flag.
                        truncated = tensors.for_layer_metadata(head)?;
                        &truncated
                    };
                    let format = if view.dynamic_nvfp4() { "nvfp4a4" } else { "mxfp8" };
                    let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe(&format!("inkling2:{format}"),
                        catalog.routed_experts().intermediate, ranks)?;
                    for &layer in kept {
                        let entries = rank_regions[rank].entry(layer).or_default();
                        if let Some((_, cached)) = entries.iter().find(|(slicing, _)| *slicing == recipe.slicing) {
                            regions.extend(cached.iter().cloned());
                        } else {
                            let fresh = cuteafd_loader_placement::serving_capacity::fp8_expert_regions(view, &[layer], ranks, rank, recipe.slicing)?;
                            regions.extend(fresh.iter().cloned());
                            entries.push((recipe.slicing, fresh));
                        }
                    }
                }
                cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("inkling2/spark-residency", regions)?.bytes() as u64
            } else {
                let regions = working.spark_layers.iter().map(|&layer|
                    catalog.exl3_spark_arena_bytes(layer, ranks).map(|bytes| bytes[rank]))
                    .collect::<anyhow::Result<Vec<_>>>()?;
                cuteafd_loader_placement::serving_capacity::PackedWeightRegions::new(regions.into_iter()
                    .map(usize::try_from).collect::<Result<Vec<_>, _>>()?)?.bytes as u64
            };
            Ok(SparkCharge { experts: resident, owners, runtime })
        }).collect()
    }).collect()
}

/// Exact global KV page share per physical rank. Head-split integer records
/// each have their own aligned tail; splitting a full record byte count in half
/// can undercharge I4. Context split retains whole records at half the rows.
pub fn global_page_bytes(cfg: &Inkling2Config, format: cuteafd_core::GqaRowServingLayout,
    mode: cuteafd_loader_placement::placement::LayerMode, page_rows: u64, gpu: usize) -> u64 {
    let record = |heads| format.record_bytes(heads, cfg.head_dim) as u64;
    match mode {
        cuteafd_loader_placement::placement::LayerMode::Whole { gpu: owner, .. } if usize::from(owner) == gpu =>
            page_rows * record(cfg.kv_heads),
        cuteafd_loader_placement::placement::LayerMode::Whole { .. } => 0,
        cuteafd_loader_placement::placement::LayerMode::HeadSplit => page_rows * record(cfg.kv_heads / 2),
        cuteafd_loader_placement::placement::LayerMode::ContextSplit => page_rows / 2 * record(cfg.kv_heads),
    }
}

/// One pool unit's global-layer records on each rank.
pub fn pool_memory(cfg: &Inkling2Config, kv_format: cuteafd_core::GqaRowServingLayout,
    modes: &[cuteafd_loader_placement::placement::LayerMode], page_rows: u64, capacities: &[u64])
    -> Vec<cuteafd_loader_placement::placement::PoolMemory> {
    let rank_unit_bytes = |gpu: usize| -> u64 {
        cfg.local.iter().zip(modes).filter(|(local, _)| !**local)
            .map(|(_, &mode)| global_page_bytes(cfg, kv_format, mode, page_rows, gpu)).sum()
    };
    capacities.iter().enumerate().map(|(gpu, &available_bytes)|
        cuteafd_loader_placement::placement::PoolMemory { available_bytes, bytes_per_unit: rank_unit_bytes(gpu) }).collect()
}

/// The one header-derived inventory used both for code preload and admission.
pub struct SelectedWeights {
    modes: Vec<cuteafd_loader_placement::placement::LayerMode>,
    pub targets: Vec<CoordinatorWeights>,
    pub drafter: Option<(crate::families::inkling2::recurrent_draft::RecurrentBlockConfig,
        Vec<crate::families::inkling2::recurrent_draft::loading::RecurrentWeightLayout>, cuteafd_loader_placement::shared::dense_read::MountLoad)>,
}

impl SelectedWeights {
    pub fn new(checkpoint: &cuteafd_loader_placement::plan::Checkpoint, cfg: &Inkling2Config, gpus: usize,
        attention: cuteafd_loader_placement::placement::AttentionPlacement, draft: bool) -> anyhow::Result<Self> {
        let placement = if gpus == 1 { cuteafd_loader_placement::placement::AttentionPlacement::Heads } else { attention };
        let modes = shared::layer_modes(cfg, gpus, placement);
        let targets = CoordinatorWeights::plan(checkpoint, cfg, gpus, &modes)?;
        let drafter = draft.then(|| super::draft::DraftLayout::select_weights(
            checkpoint.view.as_ref().context("bundled drafter needs selected checkpoint view")?, gpus,
            InklingInputs::head_rank(gpus, &modes))).transpose()?;
        Ok(Self { modes, targets, drafter })
    }

    pub fn compact_programs(&self, manifest: &serde_json::Value, rank: usize, prefill_rows: usize, decode_rows: usize)
        -> anyhow::Result<std::collections::BTreeSet<String>> {
        let target = self.targets.get(rank).context("Inkling target rank missing")?;
        let head_rows = shared::DECODE_ROWS as usize;
        let mut programs = target.trellis_programs(manifest, prefill_rows, head_rows)?;
        programs.extend(target.fp8_programs(manifest, prefill_rows, decode_rows)?.into_keys());
        if let Some((config, draft, _)) = &self.drafter {
            let draft = draft.get(rank).context("Inkling drafter rank missing")?;
            programs.extend(draft.trellis_programs(manifest, super::draft::CONTEXT_ROWS)?);
            programs.extend(draft.fp8_programs(manifest, super::draft::CONTEXT_ROWS)?.into_keys());
            if rank == draft.lead {
                if let Some(stored) = target.stored_head() {
                    programs.extend(super::draft::fold_programs(config.transformer.hidden,
                        config.transformer.markov_rank, stored));
                    if let Some(peer_stored) = self.targets.get(1).and_then(CoordinatorWeights::stored_head) {
                        programs.extend(super::draft::fold_programs(config.transformer.hidden,
                            config.transformer.markov_rank, peer_stored));
                    }
                }
            }
        }
        Ok(programs)
    }
}

/// The launch's selected target and drafter arenas, or the planner's refusal.
pub fn select_weights(checkpoint: &cuteafd_loader_placement::plan::Checkpoint, cfg: &Inkling2Config, gpus: usize,
    attention: cuteafd_loader_placement::placement::AttentionPlacement, draft: bool) -> Result<SelectedWeights, Refused> {
    SelectedWeights::new(checkpoint, cfg, gpus, attention, draft).map_err(|error| refused(
        format!("Inkling 2 target or drafter arena inventory refused: {error:#}"),
        "Provide complete core headers for the selected view."))
}

/// Gather every admitted owner fact into the shared recipe.
pub fn gather_with_weights(request: &FactsRequest<'_>, weights: SelectedWeights) -> Result<InklingInputs, Refused> {
    gather_target(request,weights,None)
}

/// Explicit private candidate path: preprice BMS pages and marks before
/// pool/slot resolution. Public gather remains typed fail-closed.
pub fn gather_bms_with_weights(request:&FactsRequest<'_>,weights:SelectedWeights,
    pinned_revision:&str)->Result<super::bms_plan::PreparedSmall,Refused> {
    use super::{bms_admission::CandidateAdmission,bms_plan};
    let reject=|error:anyhow::Error|refused(format!("private Inkling BMS: {error:#}"),"Use exact linked role and supported candidate geometry.");
    let layout=bms_plan::guard(request.kv_format,request.decode_graphs,request.drafter.map(|d| d.kv_cache),request.vision).map_err(reject)?;
    let gpus=request.coordinator.gpus();
    if !(1..=2).contains(&gpus) || (gpus==2 && request.attention!=cuteafd_loader_placement::placement::AttentionPlacement::Heads) {
        return Err(refused("private Inkling BMS requires whole or pure head TP2","Select Heads."));
    }
    let context=if request.context_tokens==0 {request.cfg.max_position as u64} else {request.context_tokens};
    let candidate=CandidateAdmission::small(request.cfg,gpus,layout,request.swa_format,
        bms_plan::shape(request.sequences,context,request.decode_rows,request.prefill,0,1).map_err(reject)?).map_err(reject)?;
    bms_plan::validate_manifest(&candidate,request.manifest.as_deref(),pinned_revision).map_err(reject)?;
    let inputs=gather_target(request,weights,Some(&candidate))?;
    bms_plan::PreparedSmall::new(inputs,layout).map_err(reject)
}

fn gather_target(request: &FactsRequest<'_>, weights: SelectedWeights,
    candidate:Option<&super::bms_admission::CandidateAdmission>) -> Result<InklingInputs, Refused> {
    let cfg = request.cfg;
    let gpus = request.coordinator.gpus();
    let ranks = request.spark_ranks;
    if !(1..=2).contains(&gpus) {
        return Err(refused(format!("Inkling 2 runs on one RTX or an RTX pair, not {gpus}"), "Use --rtx 1 or --rtx 2."));
    }
    let context = if request.context_tokens == 0 { cfg.max_position as u64 } else { request.context_tokens };
    if context > cfg.max_position as u64 {
        return Err(refused(format!("Inkling 2 context {context} exceeds the checkpoint's {}", cfg.max_position),
            "Lower --max-context-tokens."));
    }
    let shape = request.prefill;
    let decode_rows = request.decode_rows;
    if !(1..=shared::MAX_DECODE_ROWS).contains(&decode_rows) {
        return Err(refused(format!("Inkling 2 decode_rows {decode_rows} exceeds supported 1..={}", shared::MAX_DECODE_ROWS),
            "Set DECODE_ROWS to auto or 1..=128."));
    }
    let routed = (0..cfg.layers).collect::<Vec<_>>();
    let placement = if gpus == 1 { cuteafd_loader_placement::placement::AttentionPlacement::Heads } else { request.attention };
    let parts = if placement == cuteafd_loader_placement::placement::AttentionPlacement::Layers { 1 } else { gpus };
    let bare_default_plan = matches!(request.coordinator, Coordinator::Planned { .. })
        && request.manifest.is_none()
        && (request.kv_format, request.swa_format) == (super::DEFAULT_KV, super::DEFAULT_SWA_KV);
    if candidate.is_none() && !bare_default_plan {
        super::validate_target_records(request.manifest.as_deref(), false, parts, decode_rows as usize,
            request.kv_format, request.swa_format).map_err(|e| refused(e.to_string(), "Install matching Inkling KV exports."))?;
    }
    let body_rows = shape.rows.max(u64::from(decode_rows)) as usize;
    let program_sets = match (&request.coordinator, request.manifest.as_deref()) {
        (Coordinator::Planned { .. }, Some(manifest)) => (0..gpus).map(|rank| {
            let selected = weights.compact_programs(manifest, rank, body_rows, decode_rows as usize)?;
            let mut set = cuteafd_loader_placement::placement::ProgramSet::from_manifest(manifest,
                &["inkling2", "dense_trellis_k6", "native_attention", "inkling_draft", "draft_bf16"]);
            let recurrent = weights.drafter.as_ref().zip(request.drafter).map(|((cfg, _, _), draft)|
                (draft.kv_cache, cfg.transformer.kv_heads / gpus));
            let keep = |name: &str| match cuteafd_core::coordinator_programs::program_namespace(name) {
                Some("inkling2") => super::selected_target_program(name, false, parts, decode_rows as usize, request.kv_format, request.swa_format),
                Some("inkling_draft") => super::selected_draft_program(name, recurrent),
                Some("dense_trellis_k6" | "native_attention") => selected.contains(name),
                Some("draft_bf16") if recurrent.is_none() => {
                    use cuteafd_ffi::draft_projection::ProjectionOutput::F32;
                    let kv = 1024 / parts;
                    [(4608, 6144 / parts), (4608, 768 / parts), (4608, kv), (4608, 48 / parts),
                        (4608, 32 / parts), (4608, 384), (6144 / parts, 4608), (64, 1024)]
                        .into_iter().any(|(k, n)| name == F32.program_name(k, n))
                },
                _ => true,
            };
            set.names.retain(|name| keep(name));
            set.scratch.retain(|(name, _)| keep(name));
            Ok(set)
        }).collect::<anyhow::Result<Vec<_>>>().map_err(|error| refused(format!("Inkling compact program inventory refused: {error:#}"),
            "Install the Inkling native trellis and block-FP8 projection exports."))?,
        _ => Vec::new(),
    };
    let SelectedWeights { modes, targets, drafter } = weights;
    if targets.len() != gpus || drafter.is_some() != request.drafter.is_some() {
        return Err(refused("Inkling selected weights differ from launch geometry", "Prepare the selected view for the launch ranks."));
    }
    let target_fp8_scratch = targets.iter().map(|target| {
        if target.core.is_empty() && target.fp8.is_empty() { return Ok(0); }
        let manifest = request.manifest.as_deref().context("Inkling compact core requires PROGRAMS.json")?;
        target.trellis_programs(manifest, body_rows, decode_rows.min(64) as usize)?;
        target.fp8_scratch(manifest, body_rows, decode_rows as usize)
    }).collect::<anyhow::Result<Vec<_>>>().map_err(|error| refused(format!("Inkling compact program inventory refused: {error:#}"),
        "Install the Inkling native trellis and block-FP8 projection exports."))?;
    let mut mount = targets.iter().map(|target| target.mount_load(request.checkpoint)).collect::<anyhow::Result<Vec<_>>>()
        .map_err(|error| refused(format!("Inkling 2 mount inventory refused: {error:#}"), "Check checkpoint headers."))?;
    let experts = layer_experts(request.checkpoint, cfg).map_err(|error| refused(
        format!("Inkling 2 routed expert inventory refused: {error:#}"),
        "Provide every routed layer's fused MXFP8/NVFP4 headers or per-expert EXL3 modules."))?;
    let storage = experts.iter().map(|layer| layer.storage.expect("inventory names every layer's storage")).collect::<Vec<_>>();
    let catalog = request.catalog;
    let local = local_package(&catalog, request.manifest_path, gpus, shape.rows.max(u64::from(decode_rows)));
    // Mixed native checkpoints (NVFP4 then MXFP8) keep the per-layer native
    // ingress; the link is sized for its widest request row (BF16).
    let first_wire = shared::ingress(storage.first().copied());
    let ingress = if storage.iter().all(|&storage| shared::ingress(Some(storage)) == first_wire) { first_wire }
        else { cuteafd_core::SparkIngress::Native };
    let spark = spark_charges_for_rows(&catalog, &experts, &routed, ranks, shape, decode_rows, ingress)
        .map_err(|error| refused(format!("Inkling 2 Spark inventory refused: {error:#}"),
            "Use a Spark world of 2..=8 ranks."))?;
    let head = InklingInputs::head_rank(gpus, &modes);
    let links = shared::spark_link(head as u8, ranks, shape, request.replies, ingress)
        .map_err(|error| refused(format!("Inkling 2 Spark transport owners refused: {error}"), "Use a supported unit."))?;
    let mut code = Vec::new();
    let mut graph_reserve = Vec::new();
    for gpu in 0..gpus {
        code.push(match &request.coordinator {
            Coordinator::Planned { .. } => cuteafd_loader_placement::placement::inventory::loaded_code_allowance("inkling2", "experts",
                gpus == 2, gpu as u8, ArchContext::for_device("sm_120", request.coordinator.physical(gpu)),
                program_sets.get(gpu)).bytes,
            // The measured sample follows module loading: only what it has not seen.
            Coordinator::Measured { loaded_code, .. } => loaded_code.get(gpu).copied().unwrap_or(0),
        });
        graph_reserve.push(crate::serving_capacity::inkling2_graphs::policy(gpu, gpus, request.decode_graphs,
            request.decode_graph_buckets)
            .map_err(|error| refused(format!("Inkling 2 graph reserve refused: {error}"), "Fix GPU_GRAPH_RESERVE."))?.bytes);
    }
    let mut budgets = (0..gpus).map(|gpu| request.coordinator.budget(gpu)).collect::<Vec<_>>();
    budgets.extend((0..ranks).map(|rank| shared::spark_budget(rank as u8, request.spark_bytes)));
    let (host_total, host_available) = request.host;
    budgets.push(cuteafd_loader_placement::placement::shared_helpers::host_budget(host_total, host_available));
    let page_rows = if modes.iter().any(|mode| *mode == cuteafd_loader_placement::placement::LayerMode::ContextSplit) { 2 * shared::PAGE_ROWS }
        else { shared::PAGE_ROWS };
    // Host prefix pages hold the global layers' K/V; marks hold the rings and
    // conv lags of every layer (byte-identical restores).
    let page_bytes = candidate.map(|c|c.host_page_bytes).unwrap_or_else(||
        pool_memory(cfg, request.kv_format, &modes, page_rows, &vec![0; gpus])
            .iter().map(|rank|rank.bytes_per_unit).sum());
    let mark = if let Some(c)=candidate {
        MarkInventory {physical:c.host_mark_bytes,budget:c.mark_budget_bytes}
    } else {
        target_marks(cfg, &modes, request.swa_format)
            .map_err(|error| refused(format!("Inkling 2 sequence state refused: {error}"), "Check the window geometry."))?
    };
    let draft_mark = request.drafter.zip(drafter.as_ref()).map(|(selection, (config, _, _))|
        draft_marks(config, selection.kv_cache, gpus, head)).transpose()
        .map_err(|error| refused(format!("drafter mark inventory refused: {error:#}"), "Check bundled MTP config."))?
        .unwrap_or_default();
    // Full-context draft pages ride the host tier's own slab class, every rank's segment of a page.
    let draft_page = request.drafter.zip(drafter.as_ref()).map(|(selection, (config, _, _))|
        (0..gpus).map(|rank| config.draft_page_bytes(selection.kv_cache, rank, gpus, head))
            .sum::<anyhow::Result<usize>>()).transpose().map_err(|error|refused(format!("drafter page inventory refused: {error:#}"),"Check bundled MTP config."))?.unwrap_or(0) as u64;
    let host_prefix = if request.host_cache_bytes == Some(0) || request.prefix_entries == 0 {
        serving::HostPrefixOwners { quota_bytes: 0, chunk_bytes: 0 }
    } else {
        let geometry = cuteafd_core::prefix::HostCacheGeometry { unit_rows: page_rows,
            page_bytes, mark_bytes:mark.physical.checked_add(draft_mark.physical)
                .ok_or_else(|| refused("Inkling host marks overflow", "Check combined mark extent."))?,
            draft_bytes: 0, draft_page_bytes: draft_page };
        let quota = geometry.resolve(request.host_cache_bytes, context, request.sequences, host_total,
            geometry.chunk_bytes()).map_err(|error| refused(
                format!("Inkling host prefix cache refused: {error}"),
                "Set HOST_CACHE_BYTES to at least the required minimum, or to 0 to turn it off.",
            ))?;
        serving::HostPrefixOwners { quota_bytes: quota, chunk_bytes: geometry.chunk_bytes().min(quota.max(1)) }
    };
    let push_required = match cuteafd_loader_placement::push_load::namespace(&request.checkpoint.snapshot) {
        Ok(_) => true,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && error.raw_os_error().is_none()
            && request.checkpoint.snapshot.exists() => false,
        Err(error) => return Err(refused(format!("Inkling checkpoint namespace refused: {error}"),
            "Restore SparkNest namespace metadata; required push cannot fall back to mount.")),
    };
    if !push_required {
        if let Some((_, _, draft_mount)) = &drafter {
            // Target and recurrent-body mount readers are serialized.
            for rank in &mut mount { rank.merge(*draft_mount); }
        }
    }
    let capacities = (0..gpus).map(|gpu| request.coordinator.budget(gpu).logical_bytes).collect::<Vec<_>>();
    let mut pool_facts = cuteafd_loader_placement::placement::PoolFacts::new(Context::resolve(context, (request.context_tokens > 0).then_some(request.context_tokens)), request.pool_tokens, page_rows);
    pool_facts.memory = if let Some(c)=candidate {
        c.ranks.iter().zip(&capacities).map(|(rank,&available_bytes)|{
            Ok(cuteafd_loader_placement::placement::PoolMemory {available_bytes,bytes_per_unit:u64::try_from(rank.bms.page_bytes()?)?})
        }).collect::<anyhow::Result<Vec<_>>>().map_err(|error|refused(error.to_string(),"Check BMS rank page geometry."))?
    } else {pool_memory(cfg,request.kv_format,&modes,page_rows,&capacities)};
    pool_facts.target = request.target_pool_tokens;
    let pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts).map_err(|error|
        refused(format!("invalid KV pool policy: {error}"), "Set KV min <= target <= max."))?;
    let vision = cuteafd_loader_plan::placement::still_encoder::StillEncoder::planned(request.checkpoint,
        request.vision, request.vision_replicas, &budgets, request.media_cache_bytes.unwrap_or(256 << 20))
        .map_err(|error| refused(format!("Inkling vision inventory refused: {error:#}"), "Provide the bundled PE tensors."))?;
    let prefix_mark_slots=super::draft::prefix_mark_slots(request.sequences,request.prefix_entries,
        mark.budget,draft_mark.budget,request.prefix_mark_budget,host_prefix.quota_bytes>0)
        .map_err(|error|refused(format!("Inkling prefix slots refused: {error:#}"),"Check combined mark extent."))?;
    let drafter=request.drafter.zip(drafter).map(|(selection, (config, weights, _))| {
        super::draft::DraftLayout::from_weights_for_decode_rows(config,weights,usize::try_from(request.sequences)?,
            usize::try_from(request.sequences)?.min(8),usize::try_from(context)?,usize::try_from(pool.maximum_tokens())?,
            usize::try_from(shape.rows)?,usize::try_from(shape.waves)?,decode_rows as usize,selection.sms,selection.kv_cache,request.manifest.as_deref())
            .map(|layout|shared::Drafter{layout})
    }).transpose().map_err(|error|refused(format!("bundled drafter inventory refused: {error:#}"),"Check MTP tensor headers and exports."))?;
    let target_format=match candidate {
        Some(c)=>super::bms_admission::format_pair(c.ranks[0].layout).map_err(|error|refused(error.to_string(),"Check BMS format."))?.0,
        None=>request.kv_format,
    };
    Ok(InklingInputs { cfg: cfg.clone(), kv_format: target_format, swa_format: request.swa_format, gpus, spark_ranks: ranks,
        context: Context::resolve(context, (request.context_tokens > 0).then_some(request.context_tokens)),
        pool, prefill: shape, decode_rows, sequences: request.sequences, prefix_entries: request.prefix_entries,
        prefix_mark_budget: request.prefix_mark_budget, prefix_mark_slots,
        prefix_mark_bytes: mark.budget.saturating_add(draft_mark.budget), targets, target_fp8_scratch, placement, modes,
        routed: routed.clone(), experts, local, spark, links,
        spark_reply_formats: request.replies, drafter, vision, budgets, code, graph_reserve,
        head: request.head, host_prefix, device_sampling: true,
        expert_usage: request.expert_usage.then(|| cuteafd_core::expert_usage::Geometry { layers: cfg.layers,
            experts: cfg.experts, topk: cfg.topk, routed_layers: routed }),
        resident_weight_limit: Some(request.resident_weight_limit), mount, push_required })
}

#[cfg(test)]
mod mark_tests {
    use super::*;
    use crate::families::inkling2::recurrent_draft::RecurrentBlockConfig;
    use cuteafd_loader_placement::{placement::AttentionPlacement, placement::LayerMode};
    use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout};

    #[test]
    fn combined_mark_budget_counts_hidden_replicas_once_and_keeps_shards() -> anyhow::Result<()> {
        let root = super::super::config::tests::release_config();
        let cfg = Inkling2Config::from_hf(&root)?;
        let draft = RecurrentBlockConfig::from_hf(&root)?;
        for swa in [GqaRowServingLayout::Bf16, GqaRowServingLayout::Fp8, GqaRowServingLayout::I8] {
            for (ranks, placement) in [(1, AttentionPlacement::Heads), (2, AttentionPlacement::Heads),
                (2, AttentionPlacement::Context), (2, AttentionPlacement::Layers)] {
                let modes = shared::layer_modes(&cfg, ranks, placement);
                let target = target_marks(&cfg, &modes, swa)?;
                let mut per_rank = vec![0u64; ranks];
                let mut duplicated = 0;
                for (layer, mode) in modes.iter().enumerate() {
                    let parts = if matches!(mode, LayerMode::Whole { .. }) { 1 } else { 2 };
                    let bytes = super::super::execution::SequenceLayout::with_swa(&cfg, cfg.local[layer], parts, swa)?.bytes as u64;
                    if let LayerMode::Whole { gpu, .. } = mode {
                        per_rank[*gpu as usize] += bytes;
                    } else {
                        per_rank.iter_mut().for_each(|rank| *rank += bytes);
                        duplicated += (2 * (cfg.sconv_kernel - 1) * cfg.hidden * 4) as u64;
                    }
                }
                assert_eq!(target.physical, per_rank.iter().sum::<u64>());
                assert_eq!(target.budget, target.physical - duplicated);
                for format in [GqaPlaneKvLayout::Bf16, GqaPlaneKvLayout::Fp8, GqaPlaneKvLayout::I8] {
                    let head = ranks - 1;
                    let draft_mark = draft_marks(&draft, format, ranks, head)?;
                    let draft_parts = (0..ranks).map(|rank| draft.window_mark_bytes(format, rank, ranks, head))
                        .collect::<anyhow::Result<Vec<_>>>()?;
                    assert_eq!(draft_mark.physical, draft_parts.iter().sum::<usize>() as u64);
                    assert_eq!(draft_mark.budget, draft_mark.physical - (ranks as u64 - 1) * (16 + 2 * cfg.hidden as u64));
                    for (marks, parts) in [(MarkInventory::default(), vec![0; ranks]), (draft_mark, draft_parts)] {
                        let budget = 16 * (target.budget + marks.budget);
                        for (entries, host, slots) in [(20, false, 16), (20, true, 2), (0, false, 0)] {
                            let selected = super::super::draft::prefix_mark_slots(5, entries, target.budget,
                                marks.budget, budget, host)?;
                            assert_eq!(selected, slots);
                            if !host && entries > 0 {
                                let old = super::super::draft::prefix_mark_slots(5, entries, target.physical,
                                    marks.physical, budget, false)?;
                                if target.budget + marks.budget < target.physical + marks.physical {
                                    assert!(old < slots);
                                } else { assert_eq!(old, slots); }
                                // Each rank's actual target and draft arena fits
                                // even when their physical aggregate includes the replicas.
                                assert!(per_rank.iter().zip(&parts).all(|(&t, &d)|
                                    selected as u64 * (t + d as u64) <= budget));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
