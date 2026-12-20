//! Shared native FITQ 2.0 routed-expert residency and streaming rank mount.
//!
//! Family-agnostic binding from `#1061` [`RoutedLayerStaging`] plans straight to
//! executable [`Exl3Weights`] in one admitted rank-wide [`DeviceWeightArena`] with
//! zero legacy `Exl3Catalog`, zero repacking, and zero `"other"` bytes.
//!
//! Supports:
//! - Both gated (`plan.gated == true`: Qwen4 MoE, GLM Flash, etc.) and ungated
//!   (`plan.gated == false`: NemoChonk Nano/Flash `clamped_relu2`) routed layers.
//! - Every validated FITQ 2.0 packed tier marker (`fq0p5..fq6`, flat or paired).
//! - Both [`V41Exl3Layer::Backbone`] trunk layers and [`V41Exl3Layer::Dspark`]
//!   MTP/draft stages.
//! - Both [`ExpertTileOrder::InputMajor`] (`"option_c_input_major"`) and
//!   [`ExpertTileOrder::N64Major`] (`"option_c_n64_major"`) Option-C layouts.
use super::{ArenaOwner, Exl3Weights, ExpertLoadBudget, V41Exl3Layer, V41Exl3Residency, WeightBuffer};
use crate::shared::{
    experts::weight_layout,
    fitq2_staging::{DeviceWeightArenaSink, Fitq2ArenaSink, routed_initial_words, stage_routed_layer},
    memory::{device::Device, weight_arena::DeviceWeightArena},
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::{
    SparkSlice,
    memory_layout::{ArenaTag, arena_class},
};
use cuteafd_loader_io::{
    Exl3Codebook,
    formats::{
        exl3_storage::{fitq_fixed_factor, fitq_srow_header_bytes},
        fitq2::is_packed_fitq2_marker,
    },
};
use cuteafd_loader_placement::{
    V41Exl3ResidentBuffer,
    formats::fitq2::{ExpertTileOrder, RoutedLayerStaging, RoutedProjectionKind},
    plan::checkpoint::CheckpointView,
    serving_capacity::WeightArenaLayout,
};
use std::collections::BTreeSet;

/// Canonical Option-C `fitq2_routed_layout` manifest tag for `tile_order`.
pub const fn routed_layout_name(tile_order: ExpertTileOrder) -> &'static str {
    match tile_order {
        ExpertTileOrder::InputMajor => "option_c_input_major",
        ExpertTileOrder::N64Major => "option_c_n64_major",
    }
}

fn strip_routed_module_suffix(prefix: &str) -> &str {
    for suffix in [".mlp", ".ffn", ".block_sparse_moe"] {
        if let Some(stem) = prefix.strip_suffix(suffix) {
            return stem;
        }
    }
    prefix
}

/// Parse a FITQ 2.0 routed `layer_prefix` into its canonical [`V41Exl3Layer`]
/// identity (`Backbone(layer)` or `Dspark(stage)`).
///
/// Fails closed on ambiguous, malformed, or unrecognized prefixes so callers
/// never rely on slice position to bind a [`RoutedLayerStaging`] to a layer.
pub fn parse_fitq2_layer_prefix(prefix: &str) -> Result<V41Exl3Layer> {
    let stem = strip_routed_module_suffix(prefix);
    // Check MTP/draft prefixes before backbone so `mtp.layers.0` never parses as Backbone(0).
    for mtp_head in [
        "mtp_layers.",
        "mtp.layers.",
        "model.mtp.layers.",
        "mtp_dspark.backbone.layers.",
        "model.dfly_layers.",
        "mtp.",
        "model.mtp.",
    ] {
        if let Some(rest) = stem.strip_prefix(mtp_head) {
            let stage: usize = rest.parse().with_context(|| {
                format!("{prefix}: invalid FITQ 2.0 draft/MTP stage index {rest:?}")
            })?;
            return Ok(V41Exl3Layer::Dspark(stage));
        }
    }
    ensure!(
        !prefix.contains("mtp") && !prefix.contains("dfly"),
        "{prefix}: unrecognized FITQ 2.0 draft/MTP routed layer prefix"
    );
    if let Some(rest) = stem.strip_prefix("layers.") {
        let layer: usize = rest.parse().with_context(|| {
            format!("{prefix}: invalid FITQ 2.0 backbone layer index {rest:?}")
        })?;
        return Ok(V41Exl3Layer::Backbone(layer));
    }
    if let Some((head, rest)) = stem.rsplit_once(".layers.") {
        ensure!(
            matches!(head, "model" | "model.language_model" | "language_model.model"),
            "{prefix}: unrecognized FITQ 2.0 backbone root {head:?}"
        );
        let layer: usize = rest.parse().with_context(|| {
            format!("{prefix}: invalid FITQ 2.0 backbone layer index {rest:?}")
        })?;
        return Ok(V41Exl3Layer::Backbone(layer));
    }
    anyhow::bail!("{prefix}: unrecognized FITQ 2.0 routed layer prefix")
}

fn parse_fitq2_projection_global_expert(
    layer_prefix: &str,
    expected_prefix: &str,
    record_name: &str,
) -> Result<usize> {
    let tail = record_name.strip_prefix(expected_prefix).with_context(|| {
        format!(
            "{layer_prefix}: FITQ 2.0 projection record {record_name} does not belong to layer prefix {layer_prefix}"
        )
    })?;
    let (exp_str, _) = tail.split_once('.').with_context(|| {
        format!(
            "{layer_prefix}: FITQ 2.0 projection record {record_name} lacks expert suffix"
        )
    })?;
    exp_str.parse().with_context(|| {
        format!(
            "{layer_prefix}: FITQ 2.0 projection record {record_name} has invalid global expert index {exp_str:?}"
        )
    })
}

/// Extract and validate the contiguous set of global expert IDs referenced by
/// `plan.projections` and their strict local-to-global identity mapping
/// (`proj.expert == global - block_start`).
pub fn fitq2_plan_global_experts(plan: &RoutedLayerStaging) -> Result<BTreeSet<usize>> {
    ensure!(
        plan.experts > 0,
        "{}: FITQ 2.0 plan must own at least one routed expert",
        plan.layer_prefix
    );
    let expected_prefix = format!("{}.experts.", plan.layer_prefix);
    let expected_projections = plan
        .experts
        .checked_mul(if plan.gated { 3 } else { 2 })
        .context("FITQ 2.0 projection count overflow")?;
    ensure!(
        plan.projections.len() == expected_projections,
        "{}: FITQ 2.0 plan has {} projections, expected {expected_projections}",
        plan.layer_prefix,
        plan.projections.len()
    );
    let mut global_experts = BTreeSet::new();
    let mut seen_roles = BTreeSet::new();
    let mut pairs = Vec::with_capacity(plan.projections.len());
    for proj in &plan.projections {
        ensure!(
            proj.expert < plan.experts,
            "{}: FITQ 2.0 projection {} local expert {} >= {}",
            plan.layer_prefix,
            proj.record_name,
            proj.expert,
            plan.experts
        );
        ensure!(
            plan.gated || proj.kind != RoutedProjectionKind::Gate,
            "{}: ungated FITQ 2.0 projection {} cannot declare Gate role",
            plan.layer_prefix,
            proj.record_name
        );
        ensure!(
            seen_roles.insert((proj.expert, proj.kind)),
            "{}: duplicate FITQ 2.0 projection ({}, {:?})",
            plan.layer_prefix,
            proj.expert,
            proj.kind
        );
        let global_expert = parse_fitq2_projection_global_expert(
            &plan.layer_prefix,
            &expected_prefix,
            &proj.record_name,
        )?;
        global_experts.insert(global_expert);
        pairs.push((global_expert, proj.expert, proj.record_name.as_str()));
    }
    ensure!(
        global_experts.len() == plan.experts,
        "{}: FITQ 2.0 plan references {} distinct global experts, expected {}",
        plan.layer_prefix,
        global_experts.len(),
        plan.experts
    );
    let start = *global_experts
        .first()
        .context("FITQ 2.0 plan has empty global expert set")?;
    let expected_last = start
        .checked_add(plan.experts - 1)
        .context("FITQ 2.0 global expert block overflow")?;
    ensure!(
        global_experts.last() == Some(&expected_last),
        "{}: FITQ 2.0 plan global experts must form contiguous block {start}..{}",
        plan.layer_prefix,
        expected_last + 1
    );
    for (global_expert, local_expert, record_name) in pairs {
        let expected_local = global_expert - start;
        ensure!(
            local_expert == expected_local,
            "{}: FITQ 2.0 projection {record_name} local expert {local_expert} disagrees with \
             contiguous identity index {expected_local} (global={global_expert}, block_start={start})",
            plan.layer_prefix
        );
    }
    Ok(global_experts)
}

/// Verify that `plan` holds the exact contiguous EP expert block
/// `ep_rank * (total_experts / ep_groups) .. (ep_rank + 1) * (total_experts / ep_groups)`
/// with strict identity local-to-global indexing (`proj.expert == global - expected_start`)
/// for every projection and complete coverage of every expert in that block.
pub fn verify_fitq2_ep_expert_block(
    plan: &RoutedLayerStaging,
    ep_rank: usize,
    ep_groups: usize,
    total_experts: usize,
) -> Result<BTreeSet<usize>> {
    ensure!(
        ep_groups > 0 && ep_rank < ep_groups,
        "{}: invalid FITQ 2.0 EP rank {ep_rank} for ep_groups {ep_groups}",
        plan.layer_prefix
    );
    ensure!(
        total_experts > 0 && total_experts % ep_groups == 0,
        "{}: FITQ 2.0 ep_groups {ep_groups} must evenly divide total_experts {total_experts}",
        plan.layer_prefix
    );
    let block_len = total_experts / ep_groups;
    ensure!(
        plan.experts == block_len,
        "{}: FITQ 2.0 plan experts {} differs from EP{ep_groups} block size {block_len} (total {total_experts})",
        plan.layer_prefix,
        plan.experts
    );
    let expected_start = ep_rank
        .checked_mul(block_len)
        .context("FITQ 2.0 EP expert block start overflow")?;
    let expected_end = expected_start
        .checked_add(block_len)
        .context("FITQ 2.0 EP expert block end overflow")?;
    let expected_projections = block_len
        .checked_mul(if plan.gated { 3 } else { 2 })
        .context("FITQ 2.0 projection count overflow")?;
    ensure!(
        plan.projections.len() == expected_projections,
        "{}: FITQ 2.0 plan has {} projections, expected {expected_projections}",
        plan.layer_prefix,
        plan.projections.len()
    );
    let expected_prefix = format!("{}.experts.", plan.layer_prefix);
    let mut seen_globals = BTreeSet::new();
    let mut seen_roles = BTreeSet::new();
    for proj in &plan.projections {
        let global = parse_fitq2_projection_global_expert(
            &plan.layer_prefix,
            &expected_prefix,
            &proj.record_name,
        )?;
        ensure!(
            global >= expected_start && global < expected_end,
            "{}: FITQ 2.0 projection {} global expert {global} outside EP group {ep_rank} block {expected_start}..{expected_end}",
            plan.layer_prefix,
            proj.record_name
        );
        let expected_local = global - expected_start;
        ensure!(
            proj.expert == expected_local,
            "{}: FITQ 2.0 projection {} local expert {} disagrees with contiguous EP group {ep_rank} \
             identity index {expected_local} (global={global}, block={expected_start}..{expected_end})",
            plan.layer_prefix,
            proj.record_name,
            proj.expert
        );
        ensure!(
            plan.gated || proj.kind != RoutedProjectionKind::Gate,
            "{}: ungated FITQ 2.0 projection {} cannot declare Gate role",
            plan.layer_prefix,
            proj.record_name
        );
        ensure!(
            seen_roles.insert((proj.expert, proj.kind)),
            "{}: duplicate FITQ 2.0 projection ({}, {:?}) in EP group {ep_rank} block {expected_start}..{expected_end}",
            plan.layer_prefix,
            proj.expert,
            proj.kind
        );
        seen_globals.insert(global);
    }
    ensure!(
        seen_globals.len() == block_len
            && seen_globals.first() == Some(&expected_start)
            && seen_globals.last() == Some(&(expected_end - 1)),
        "{}: FITQ 2.0 EP group {ep_rank} covers {} of {block_len} experts in {expected_start}..{expected_end}",
        plan.layer_prefix,
        seen_globals.len()
    );
    Ok(seen_globals)
}

/// Verify that `plan` (its `layer_prefix`, every `RoutedProjectionSource::record_name`,
/// and — when `view` is supplied — every manifest record in `view.fitq2()`) belongs
/// strictly to `expected`.
///
/// Follows the documented FITQ 2.0 `rec.layer` convention (`quantization/mcq/fitq2.py`
/// `unit_layer`): backbone layer `l` has `rec.layer == l` (`l < backbone_layers`),
/// and draft/MTP stage `s` has `rec.layer == backbone_layers + s`.
pub fn verify_fitq2_layer_identity(
    expected: V41Exl3Layer,
    plan: &RoutedLayerStaging,
    view: Option<&CheckpointView>,
) -> Result<()> {
    let parsed = parse_fitq2_layer_prefix(&plan.layer_prefix)?;
    ensure!(
        matches!(
            (parsed, expected),
            (V41Exl3Layer::Backbone(a), V41Exl3Layer::Backbone(b))
                | (V41Exl3Layer::Dspark(a), V41Exl3Layer::Dspark(b))
                if a == b
        ),
        "{}: FITQ 2.0 routed plan identity {:?} disagrees with expected layer {:?}",
        plan.layer_prefix,
        parsed,
        expected
    );
    fitq2_plan_global_experts(plan)?;
    if let Some(view) = view {
        let manifest = view
            .fitq2()
            .context("FITQ 2.0 layer verification requires a FITQ 2.0 checkpoint view")?;
        let backbone_layers = cuteafd_loader_placement::formats::fitq2::layers(view)?;
        let expected_layer = match expected {
            V41Exl3Layer::Backbone(layer) => {
                ensure!(
                    layer < backbone_layers,
                    "{}: FITQ 2.0 backbone layer {layer} >= checkpoint backbone layers {backbone_layers}",
                    plan.layer_prefix
                );
                i64::try_from(layer).context("FITQ 2.0 backbone layer index overflow")?
            }
            V41Exl3Layer::Dspark(stage) => {
                let abs = backbone_layers
                    .checked_add(stage)
                    .context("FITQ 2.0 draft/MTP layer index overflow")?;
                i64::try_from(abs).context("FITQ 2.0 draft/MTP layer index overflow")?
            }
        };
        for proj in &plan.projections {
            let rec = manifest.records.get(&proj.record_name).with_context(|| {
                format!(
                    "{}: FITQ 2.0 projection record {} missing from checkpoint manifest",
                    plan.layer_prefix, proj.record_name
                )
            })?;
            ensure!(
                rec.layer == expected_layer,
                "{}: FITQ 2.0 manifest record {} declares layer {}, expected {:?} (manifest layer {expected_layer})",
                plan.layer_prefix,
                proj.record_name,
                rec.layer,
                expected
            );
        }
    }
    Ok(())
}

/// Build the exact executable [`V41Exl3Residency`] for one staged FITQ 2.0 routed
/// layer (zero legacy `Exl3Catalog`, zero repacking).
///
/// Validates layer identity, exact accounting (`other_bytes == 0`), packed FITQ 2.0
/// tier markers, Q-tier row-scale header factors, gated vs ungated `projection_counts`
/// and `gate_suh` presence, and initializes descriptor/scale/header words through the
/// shared [`routed_initial_words`] helper.
pub fn residency_for_fitq2_layer(
    layer: V41Exl3Layer,
    plan: &RoutedLayerStaging,
) -> Result<V41Exl3Residency> {
    verify_fitq2_layer_identity(layer, plan, None)?;
    plan.verify_accounting()?;
    ensure!(
        plan.world > 0 && plan.rank < plan.world,
        "{}: invalid FITQ 2.0 routed rank {} for world {}",
        plan.layer_prefix,
        plan.rank,
        plan.world
    );
    ensure!(
        (1..=1024).contains(&plan.experts)
            && plan.hidden > 0
            && plan.local_intermediate > 0
            && plan.local_intermediate.checked_mul(plan.world) == Some(plan.global_intermediate)
            && plan.rank.checked_mul(plan.local_intermediate) == Some(plan.intermediate_start),
        "{}: invalid FITQ 2.0 routed geometry (experts={}, hidden={}, local_intermediate={}, global_intermediate={}, intermediate_start={}, rank={}, world={})",
        plan.layer_prefix,
        plan.experts,
        plan.hidden,
        plan.local_intermediate,
        plan.global_intermediate,
        plan.intermediate_start,
        plan.rank,
        plan.world
    );
    ensure!(
        !plan.tiers.is_empty(),
        "{}: FITQ 2.0 routed layer has no tiers",
        plan.layer_prefix
    );

    let mut total_gate = 0usize;
    let mut total_up = 0usize;
    let mut total_down = 0usize;
    for (idx, tier) in plan.tiers.iter().enumerate() {
        ensure!(
            tier.tier_index == idx,
            "{}: FITQ 2.0 tier index {} out of order (expected {idx})",
            plan.layer_prefix,
            tier.tier_index
        );
        ensure!(
            is_packed_fitq2_marker(tier.marker),
            "{}: unsupported FITQ 2.0 routed tier marker {}",
            plan.layer_prefix,
            tier.marker
        );
        ensure!(
            tier.tile_order == plan.tile_order,
            "{}: FITQ 2.0 tier {idx} tile order {:?} disagrees with layer {:?}",
            plan.layer_prefix,
            tier.tile_order,
            plan.tile_order
        );
        let expected_header = fitq_srow_header_bytes(tier.marker as usize);
        ensure!(
            tier.srow_header_bytes == expected_header,
            "{}: FITQ 2.0 tier {idx} srow header bytes {} differs from expected {expected_header}",
            plan.layer_prefix,
            tier.srow_header_bytes
        );
        if expected_header > 0 {
            let expected_factor = fitq_fixed_factor(tier.marker as usize).with_context(|| {
                format!(
                    "{}: FITQ 2.0 Q-tier marker {} lacks canonical fixed factor",
                    plan.layer_prefix, tier.marker
                )
            })?;
            ensure!(
                tier.srow_fixed_factor_bits == Some(expected_factor),
                "{}: FITQ 2.0 Q-tier {idx} fixed factor {:?} differs from expected {expected_factor:#x}",
                plan.layer_prefix,
                tier.srow_fixed_factor_bits
            );
        }
        if plan.gated {
            ensure!(
                tier.gate_count == tier.up_count,
                "{}: gated FITQ 2.0 tier {idx} gate_count ({}) != up_count ({})",
                plan.layer_prefix,
                tier.gate_count,
                tier.up_count
            );
        } else {
            ensure!(
                tier.gate_count == 0,
                "{}: ungated FITQ 2.0 tier {idx} carries nonzero gate_count ({})",
                plan.layer_prefix,
                tier.gate_count
            );
        }
        total_gate = total_gate
            .checked_add(tier.gate_count)
            .context("FITQ 2.0 gate expert count overflow")?;
        total_up = total_up
            .checked_add(tier.up_count)
            .context("FITQ 2.0 up expert count overflow")?;
        total_down = total_down
            .checked_add(tier.down_count)
            .context("FITQ 2.0 down expert count overflow")?;
    }

    let has_gate_suh = plan.arena_regions.iter().any(|(name, _)| name == "gate_suh");
    if plan.gated {
        ensure!(
            has_gate_suh && total_gate == plan.experts,
            "{}: gated FITQ 2.0 routed layer requires gate_suh and {} gate experts (got {total_gate})",
            plan.layer_prefix,
            plan.experts
        );
    } else {
        ensure!(
            !has_gate_suh && total_gate == 0,
            "{}: ungated FITQ 2.0 routed layer may not carry gate_suh or gate experts",
            plan.layer_prefix
        );
    }
    ensure!(
        total_up == plan.experts && total_down == plan.experts,
        "{}: FITQ 2.0 routed tier counts (up={total_up}, down={total_down}) differ from experts {}",
        plan.layer_prefix,
        plan.experts
    );

    let expected_descriptor_words = 3usize
        .checked_mul(plan.experts)
        .and_then(|n| n.checked_mul(plan.tiers.len()))
        .context("FITQ 2.0 descriptor extent overflow")?;
    ensure!(
        plan.descriptor_map.len() == expected_descriptor_words
            && plan.global_to_combined.len() == plan.experts
            && plan.dummy_scales.len() == 1
            && plan.unit_scales.len() == plan.experts,
        "{}: FITQ 2.0 descriptor/scale table lengths disagree with {} experts x {} tiers",
        plan.layer_prefix,
        plan.experts,
        plan.tiers.len()
    );

    let mut buffers = plan
        .arena_regions
        .iter()
        .map(|(name, bytes)| V41Exl3ResidentBuffer {
            name: name.clone(),
            bytes: *bytes,
            initial_words: Vec::new(),
        })
        .collect::<Vec<_>>();
    routed_initial_words(plan, |name, words| {
        let buffer = buffers
            .iter_mut()
            .find(|buffer| buffer.name == name)
            .with_context(|| format!("missing FITQ 2.0 region {name}"))?;
        ensure!(
            std::mem::size_of_val(words) <= buffer.bytes,
            "oversized FITQ 2.0 header {name}"
        );
        buffer.initial_words.extend_from_slice(words);
        Ok(())
    })?;

    Ok(V41Exl3Residency {
        layer,
        world: plan.world,
        rank: plan.rank,
        codebook: Exl3Codebook::FitqF32,
        ergo_unit_major: false,
        ling_slice: None,
        ergo_spark_grouped: false,
        intermediate_start: plan.intermediate_start,
        experts: plan.experts,
        intermediate: plan.local_intermediate,
        tiers: plan.tiers.iter().map(|t| t.marker as usize).collect(),
        projection_counts: plan
            .tiers
            .iter()
            .map(|t| [t.gate_count, t.up_count, t.down_count])
            .collect(),
        unit_map: None,
        buffers,
        loads: Vec::new(),
    })
}

/// Build a [`SparkSlice`] from any backbone [`V41Exl3Residency`].
///
/// Shared between legacy EXL3 `RankPlan::new` and native FITQ 2.0 `spark_slice_for_fitq2`.
pub(crate) fn spark_slice_from_residency(residency: &V41Exl3Residency) -> Result<SparkSlice> {
    let V41Exl3Layer::Backbone(layer) = residency.layer else {
        anyhow::bail!("draft/MTP layer cannot be placed in a Spark backbone slice");
    };
    Ok(SparkSlice {
        unit_map: residency.unit_map.as_ref().map(|map| map.fingerprint()),
        layer: u32::try_from(layer)?,
        first: u32::try_from(residency.intermediate_start)?,
        width: u32::try_from(residency.intermediate)?,
        stored_width: u32::try_from(residency.intermediate)?,
        tiers: residency
            .tiers
            .iter()
            .copied()
            .map(u32::try_from)
            .collect::<Result<_, _>>()?,
        projection_counts: residency
            .projection_counts
            .iter()
            .map(|counts| {
                Ok([
                    u32::try_from(counts[0])?,
                    u32::try_from(counts[1])?,
                    u32::try_from(counts[2])?,
                ])
            })
            .collect::<Result<_, std::num::TryFromIntError>>()?,
    })
}

/// Exact [`SparkSlice`] descriptor for a backbone FITQ 2.0 [`V41Exl3Residency`],
/// matching both coordinator Spark admission and Spark worker reporting.
pub fn spark_slice_for_fitq2(residency: &V41Exl3Residency) -> Result<SparkSlice> {
    ensure!(
        residency.codebook == Exl3Codebook::FitqF32,
        "FITQ 2.0 Spark slice requires FitqF32 codebook, got {:?}",
        residency.codebook
    );
    spark_slice_from_residency(residency)
}

/// Qualified `(layer_prefix.buffer_name, bytes)` region list for one rank-wide FITQ 2.0 arena.
pub fn rank_arena_regions<'a>(
    plans: impl IntoIterator<Item = &'a RoutedLayerStaging>,
) -> Vec<(String, usize)> {
    plans
        .into_iter()
        .flat_map(|p| {
            p.arena_regions
                .iter()
                .map(move |(name, bytes)| (format!("{}.{name}", p.layer_prefix), *bytes))
        })
        .collect()
}

/// Exact single rank-wide [`WeightArenaLayout`] covering every plane of `plans`
/// (256B aligned per view, zero duplicate names, zero `"other"` bytes).
pub fn rank_arena_layout(
    device: i32,
    format: &str,
    plans: &[&RoutedLayerStaging],
) -> Result<WeightArenaLayout> {
    ensure!(
        !plans.is_empty(),
        "FITQ 2.0 rank arena layout requires at least one layer"
    );
    let first = plans[0];
    for plan in plans {
        plan.verify_accounting()?;
        ensure!(
            plan.spark == first.spark
                && plan.world == first.world
                && plan.rank == first.rank
                && plan.tile_order == first.tile_order,
            "{}: FITQ 2.0 rank layers must share spark/world/rank/tile_order ({}/{}/{}/{:?} vs {}/{}/{}/{:?})",
            plan.layer_prefix,
            plan.spark,
            plan.world,
            plan.rank,
            plan.tile_order,
            first.spark,
            first.world,
            first.rank,
            first.tile_order
        );
    }
    weight_layout::layout(device, format, rank_arena_regions(plans.iter().copied()))
}

// The shared staging sink expects layer-local names. Qualify them within
// one rank-wide arena, so its coverage check spans every selected layer.
struct LayerSink<'a> {
    prefix: &'a str,
    rank: &'a mut dyn Fitq2ArenaSink,
}

impl Fitq2ArenaSink for LayerSink<'_> {
    fn write_view(&mut self, name: &str, offset: usize, bytes: &[u8]) -> Result<()> {
        self.rank
            .write_view(&format!("{}.{name}", self.prefix), offset, bytes)
    }

    fn zero_view(&mut self, name: &str, offset: usize, len: usize) -> Result<()> {
        self.rank
            .zero_view(&format!("{}.{name}", self.prefix), offset, len)
    }
}

/// Stage all selected FITQ 2.0 routed layers into **one** admitted rank-wide
/// [`DeviceWeightArena`] on an RTX onboarding rank and return ready-to-execute
/// [`Exl3Weights`] handles (zero legacy `Exl3Catalog`, bounded transient host peak).
pub fn mount_fitq2_layers<'a>(
    device: Device<'a>,
    view: &CheckpointView,
    plans: Vec<(RoutedLayerStaging, V41Exl3Residency)>,
    workspace: usize,
    budget: usize,
) -> Result<Vec<Exl3Weights<'a>>> {
    for (p, _) in &plans {
        ensure!(
            !p.spark,
            "{}: RTX FITQ 2.0 mount rejects spark=true staging plan",
            p.layer_prefix
        );
    }
    mount_fitq2_layers_with_tag(
        device,
        view,
        "fitq2",
        ArenaTag::experts("experts/rtx-onboard"),
        plans,
        workspace,
        budget,
    )
}

/// Stage all selected FITQ 2.0 routed layers into **one** admitted rank-wide
/// [`DeviceWeightArena`] on a Spark worker rank (`experts/spark-mount`).
pub fn mount_fitq2_spark_layers<'a>(
    device: Device<'a>,
    view: &CheckpointView,
    plans: Vec<(RoutedLayerStaging, V41Exl3Residency)>,
    workspace: usize,
    budget: usize,
) -> Result<Vec<Exl3Weights<'a>>> {
    for (p, _) in &plans {
        ensure!(
            p.spark,
            "{}: Spark FITQ 2.0 mount rejects spark=false staging plan",
            p.layer_prefix
        );
    }
    mount_fitq2_layers_with_tag(
        device,
        view,
        "spark-fitq2",
        ArenaTag::experts("experts/spark-mount"),
        plans,
        workspace,
        budget,
    )
}

/// Generalized rank-wide FITQ 2.0 mount with explicit arena format label and [`ArenaTag`].
pub fn mount_fitq2_layers_with_tag<'a>(
    device: Device<'a>,
    view: &CheckpointView,
    format: &str,
    tag: ArenaTag<arena_class::Immutable>,
    plans: Vec<(RoutedLayerStaging, V41Exl3Residency)>,
    workspace: usize,
    budget: usize,
) -> Result<Vec<Exl3Weights<'a>>> {
    ensure!(
        !plans.is_empty(),
        "FITQ 2.0 routed mount requires at least one layer"
    );
    ensure!(
        view.fitq2().is_some(),
        "FITQ 2.0 routed mount requires a FITQ 2.0 checkpoint view"
    );

    let mut seen_layers = BTreeSet::new();
    for (p, layout) in &plans {
        verify_fitq2_layer_identity(layout.layer, p, Some(view))?;
        let layer_key = match layout.layer {
            V41Exl3Layer::Backbone(id) => (0u8, id),
            V41Exl3Layer::Dspark(stage) => (1u8, stage),
        };
        ensure!(
            seen_layers.insert(layer_key),
            "{}: duplicate FITQ 2.0 routed layer {:?} in rank mount",
            p.layer_prefix,
            layout.layer
        );
        p.verify_accounting()?;
        ensure!(
            layout.codebook == Exl3Codebook::FitqF32
                && layout.world == p.world
                && layout.rank == p.rank
                && layout.experts == p.experts
                && layout.intermediate == p.local_intermediate
                && layout.intermediate_start == p.intermediate_start
                && layout
                    .tiers
                    .iter()
                    .copied()
                    .eq(p.tiers.iter().map(|t| t.marker as usize))
                && layout
                    .projection_counts
                    .iter()
                    .copied()
                    .eq(p.tiers.iter().map(|t| [t.gate_count, t.up_count, t.down_count]))
                && layout.buffers.len() == p.arena_regions.len()
                && layout
                    .buffers
                    .iter()
                    .zip(&p.arena_regions)
                    .all(|(spec, (name, bytes))| spec.name == *name && spec.bytes == *bytes),
            "{}: FITQ 2.0 residency disagrees with its RoutedLayerStaging plan",
            p.layer_prefix
        );
    }

    let plan_refs: Vec<&RoutedLayerStaging> = plans.iter().map(|(p, _)| p).collect();
    let layout = rank_arena_layout(device.id, format, &plan_refs)?;
    weight_layout::admit(&layout, 0, workspace, budget)?;
    let arena = DeviceWeightArena::new(device, layout, tag)?;
    let mut sink = DeviceWeightArenaSink::new(device, &arena)?;
    for (p, _) in &plans {
        let stats = stage_routed_layer(
            view.snapshot(),
            p,
            &mut LayerSink {
                prefix: &p.layer_prefix,
                rank: &mut sink,
            },
        )?;
        ensure!(
            stats.peak_transient_bytes as u64 <= p.transient_expert_staging_bytes,
            "{}: FITQ 2.0 transient staging peak {} exceeded planned bound {}",
            p.layer_prefix,
            stats.peak_transient_bytes,
            p.transient_expert_staging_bytes
        );
    }
    // Verify the complete upload, then reopen views that retain the arena
    // independently of the short-lived staging borrow.
    drop(sink.into_allocations()?);

    let mut end = 0usize;
    let mut weights = Vec::with_capacity(plans.len());
    for (p, layout) in plans {
        let start = end;
        let mut views = Vec::with_capacity(layout.buffers.len());
        let mut buffers = Vec::with_capacity(layout.buffers.len());
        for spec in &layout.buffers {
            let key = format!("{}.{}", p.layer_prefix, spec.name);
            let view = arena.view(&key, spec.bytes)?;
            let region = arena
                .layout()
                .view(&key)
                .context("missing FITQ 2.0 region")?;
            ensure!(
                region.offset() >= end && region.bytes() == spec.bytes,
                "misplaced FITQ 2.0 plane"
            );
            end = region.offset() + spec.bytes;
            buffers.push(WeightBuffer {
                buffer: view.buffer,
            });
            views.push(view);
        }
        // Charge inter-layer alignment once, to the layer following the gap.
        weights.push(Exl3Weights {
            buffers,
            layout,
            _arena: ArenaOwner::Fitq2 {
                views,
                tile_order: p.tile_order,
                spark: p.spark,
            },
            budget: ExpertLoadBudget {
                resident_bytes: end - start,
                device_staging_bytes: 0,
                pinned_host_bytes: 0,
                read_scratch_bytes: 0,
            },
            fitq_ws_a8_bound: Default::default(),
            fitq_ws_a8_shared_suh: Default::default(),
        });
    }
    ensure!(
        end == arena.layout().bytes(),
        "unbound FITQ 2.0 arena bytes"
    );
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::fitq2_staging::{HostArenaSink, stage_routed_layer};
    use cuteafd_loader_io::formats::{
        exl3_storage::{
            FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q4K6, FITQ_Q_SROW_HEADER_BYTES,
            fitq_fixed_factor,
        },
        fitq2::{
            FITQ2_FQ1_MARKER,
            fixture::{FixtureLinearSpec, generate_custom_checkpoint},
        },
    };
    use cuteafd_loader_placement::{
        formats::fitq2::plan_routed_layer_staging,
        plan::checkpoint::{CheckpointView, CoreView},
    };

    fn lin(
        record_name: &str,
        layer: i64,
        role: &str,
        shape: [usize; 2],
        code: &str,
        sign_in: &str,
        shard: usize,
    ) -> FixtureLinearSpec {
        FixtureLinearSpec {
            record_name: record_name.into(),
            layer,
            role: role.into(),
            shape,
            code: code.into(),
            sign_in: sign_in.into(),
            shard,
        }
    }

    #[test]
    fn residency_covers_gated_ungated_tiers_tile_orders_and_backbone_vs_mtp() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let d = dir.path();
        let signs = [
            ("L0.in", 256usize, 0i64, 0usize),
            ("L0.e0.d", 256, 0, 0),
            ("L0.e1.d", 256, 0, 0),
            ("L1.in", 256, 1, 0),
            ("L1.e0.d", 256, 1, 0),
            ("L1.e1.d", 256, 1, 0),
            ("L2.in", 256, 2, 0),
            ("L2.e0.d", 256, 2, 0),
            ("L2.e1.d", 256, 2, 0),
            ("L3.in", 256, 3, 0),
            ("L3.e0.d", 256, 3, 0),
            ("L3.e1.d", 256, 3, 0),
            ("L4.in", 256, 4, 0),
            ("L4.e0.d", 256, 4, 0),
            ("M0.in", 256, 5, 0),
            ("M0.e0.d", 256, 5, 0),
            ("M0.e1.d", 256, 5, 0),
        ];
        let linears = vec![
            // L0: Qwen4-style gated fq4 + fq6
            lin("model.layers.0.mlp.experts.0.gate_proj.weight", 0, "gate", [256, 256], "fq4", "L0.in", 0),
            lin("model.layers.0.mlp.experts.0.up_proj.weight", 0, "up", [256, 256], "fq4", "L0.in", 0),
            lin("model.layers.0.mlp.experts.0.down_proj.weight", 0, "down", [256, 256], "fq4", "L0.e0.d", 0),
            lin("model.layers.0.mlp.experts.1.gate_proj.weight", 0, "gate", [256, 256], "fq6", "L0.in", 0),
            lin("model.layers.0.mlp.experts.1.up_proj.weight", 0, "up", [256, 256], "fq6", "L0.in", 0),
            lin("model.layers.0.mlp.experts.1.down_proj.weight", 0, "down", [256, 256], "fq6", "L0.e1.d", 0),
            // L1: Qwen4-style gated fq2p5 + fq3p5
            lin("model.layers.1.mlp.experts.0.gate_proj.weight", 1, "gate", [256, 256], "fq2p5", "L1.in", 0),
            lin("model.layers.1.mlp.experts.0.up_proj.weight", 1, "up", [256, 256], "fq2p5", "L1.in", 0),
            lin("model.layers.1.mlp.experts.0.down_proj.weight", 1, "down", [256, 256], "fq2p5", "L1.e0.d", 0),
            lin("model.layers.1.mlp.experts.1.gate_proj.weight", 1, "gate", [256, 256], "fq3p5", "L1.in", 0),
            lin("model.layers.1.mlp.experts.1.up_proj.weight", 1, "up", [256, 256], "fq3p5", "L1.in", 0),
            lin("model.layers.1.mlp.experts.1.down_proj.weight", 1, "down", [256, 256], "fq3p5", "L1.e1.d", 0),
            // L2: GLM Flash-style gated fq2 + fq3
            lin("model.layers.2.mlp.experts.0.gate_proj.weight", 2, "gate", [256, 256], "fq2", "L2.in", 0),
            lin("model.layers.2.mlp.experts.0.up_proj.weight", 2, "up", [256, 256], "fq2", "L2.in", 0),
            lin("model.layers.2.mlp.experts.0.down_proj.weight", 2, "down", [256, 256], "fq2", "L2.e0.d", 0),
            lin("model.layers.2.mlp.experts.1.gate_proj.weight", 2, "gate", [256, 256], "fq3", "L2.in", 0),
            lin("model.layers.2.mlp.experts.1.up_proj.weight", 2, "up", [256, 256], "fq3", "L2.in", 0),
            lin("model.layers.2.mlp.experts.1.down_proj.weight", 2, "down", [256, 256], "fq3", "L2.e1.d", 0),
            // L3: NemoChonk-style ungated fq2p5 + fq3p5
            lin("layers.3.experts.0.up_proj.weight", 3, "up", [256, 256], "fq2p5", "L3.in", 0),
            lin("layers.3.experts.0.down_proj.weight", 3, "down", [256, 256], "fq2p5", "L3.e0.d", 0),
            lin("layers.3.experts.1.up_proj.weight", 3, "up", [256, 256], "fq3p5", "L3.in", 0),
            lin("layers.3.experts.1.down_proj.weight", 3, "down", [256, 256], "fq3p5", "L3.e1.d", 0),
            // L4: Flat gated all-fq6 (tier 0 empty, tier 1 populated)
            lin("model.layers.4.mlp.experts.0.gate_proj.weight", 4, "gate", [256, 256], "fq6", "L4.in", 0),
            lin("model.layers.4.mlp.experts.0.up_proj.weight", 4, "up", [256, 256], "fq6", "L4.in", 0),
            lin("model.layers.4.mlp.experts.0.down_proj.weight", 4, "down", [256, 256], "fq6", "L4.e0.d", 0),
            // MTP stage 0: NemoChonk-style ungated w1/w2 fq2p5 + fq3p5
            lin("mtp_layers.0.experts.0.w1.weight", 5, "w1", [256, 256], "fq2p5", "M0.in", 0),
            lin("mtp_layers.0.experts.0.w2.weight", 5, "w2", [256, 256], "fq2p5", "M0.e0.d", 0),
            lin("mtp_layers.0.experts.1.w1.weight", 5, "w1", [256, 256], "fq3p5", "M0.in", 0),
            lin("mtp_layers.0.experts.1.w2.weight", 5, "w2", [256, 256], "fq3p5", "M0.e1.d", 0),
        ];
        generate_custom_checkpoint(d, 1, 5, Some(Some(128)), &signs, &linears, &[]);
        let view = CheckpointView::select(d, CoreView::Original)?;

        assert_eq!(routed_layout_name(ExpertTileOrder::InputMajor), "option_c_input_major");
        assert_eq!(routed_layout_name(ExpertTileOrder::N64Major), "option_c_n64_major");

        for tile_order in [ExpertTileOrder::InputMajor, ExpertTileOrder::N64Major] {
            // Qwen4 gated fq4 + fq6
            let q46 = plan_routed_layer_staging(&view, "model.layers.0.mlp", 2, 1, false, true, tile_order)?;
            let r46 = residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &q46)?;
            assert_eq!(r46.codebook, Exl3Codebook::FitqF32);
            assert_eq!(r46.tiers, [4, FITQ_Q4K6]);
            assert_eq!(r46.projection_counts, vec![[1, 1, 1], [1, 1, 1]]);
            assert!(r46.buffers.iter().any(|b| b.name == "gate_suh"));
            assert_eq!(r46.world, 2);
            assert_eq!(r46.rank, 1);
            assert_eq!(r46.intermediate, 128);
            assert_eq!(r46.intermediate_start, 128);
            assert!(r46.buffers.iter().find(|b| b.name == "tier0_w13_srow").unwrap().initial_words.is_empty());

            // Qwen4 gated fq2p5 + fq3p5
            let q2535 = plan_routed_layer_staging(&view, "model.layers.1.mlp", 2, 0, false, true, tile_order)?;
            let r2535 = residency_for_fitq2_layer(V41Exl3Layer::Backbone(1), &q2535)?;
            assert_eq!(r2535.tiers, [FITQ_Q3K2P5, FITQ_Q2K3P5]);
            assert_eq!(r2535.projection_counts, vec![[1, 1, 1], [1, 1, 1]]);
            for (t, marker) in [(0, FITQ_Q3K2P5), (1, FITQ_Q2K3P5)] {
                let srow = r2535.buffers.iter().find(|b| b.name == format!("tier{t}_w2_srow")).unwrap();
                assert_eq!(
                    srow.initial_words,
                    vec![0, 0, 0, fitq_fixed_factor(marker).unwrap() as i32]
                );
                assert!(srow.bytes > FITQ_Q_SROW_HEADER_BYTES);
            }

            // GLM Flash gated fq2 + fq3
            let glmf = plan_routed_layer_staging(&view, "model.layers.2.mlp", 2, 0, false, true, tile_order)?;
            let r_glmf = residency_for_fitq2_layer(V41Exl3Layer::Backbone(2), &glmf)?;
            assert_eq!(r_glmf.tiers, [FITQ_FQ2, FITQ_FQ3]);
            assert_eq!(r_glmf.projection_counts, vec![[1, 1, 1], [1, 1, 1]]);

            // NemoChonk ungated fq2p5 + fq3p5 backbone (`layers.3`) AND real MTP (`mtp_layers.0`).
            let nemo = plan_routed_layer_staging(&view, "layers.3", 2, 0, false, true, tile_order)?;
            assert!(!nemo.gated);
            verify_fitq2_layer_identity(V41Exl3Layer::Backbone(3), &nemo, Some(&view))?;
            let r_nemo = residency_for_fitq2_layer(V41Exl3Layer::Backbone(3), &nemo)?;
            assert_eq!(r_nemo.tiers, [FITQ_Q3K2P5, FITQ_Q2K3P5]);
            assert_eq!(r_nemo.projection_counts, vec![[0, 1, 1], [0, 1, 1]]);
            assert!(r_nemo.buffers.iter().all(|b| b.name != "gate_suh"));
            let slice = spark_slice_for_fitq2(&r_nemo)?;
            assert_eq!(slice.layer, 3);
            assert_eq!(slice.width, 128);
            assert_eq!(slice.projection_counts, vec![[0, 1, 1], [0, 1, 1]]);

            let mtp = plan_routed_layer_staging(&view, "mtp_layers.0", 2, 0, false, true, tile_order)?;
            assert!(!mtp.gated);
            verify_fitq2_layer_identity(V41Exl3Layer::Dspark(0), &mtp, Some(&view))?;
            let r_mtp = residency_for_fitq2_layer(V41Exl3Layer::Dspark(0), &mtp)?;
            assert_eq!(r_mtp.tiers, [FITQ_Q3K2P5, FITQ_Q2K3P5]);
            assert_eq!(r_mtp.projection_counts, vec![[0, 1, 1], [0, 1, 1]]);
            assert!(r_mtp.buffers.iter().all(|b| b.name != "gate_suh"));
            assert!(spark_slice_for_fitq2(&r_mtp).is_err());

            // Cross-binding backbone <-> MTP or wrong numeric layer index MUST fail closed!
            assert!(residency_for_fitq2_layer(V41Exl3Layer::Dspark(0), &nemo).is_err());
            assert!(residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &mtp).is_err());
            assert!(residency_for_fitq2_layer(V41Exl3Layer::Backbone(4), &nemo).is_err());
            assert!(residency_for_fitq2_layer(V41Exl3Layer::Dspark(1), &mtp).is_err());

            // Flat gated fq6 (empty tier 0 guard)
            let flat6 = plan_routed_layer_staging(&view, "model.layers.4.mlp", 1, 0, false, false, tile_order)?;
            let r_flat6 = residency_for_fitq2_layer(V41Exl3Layer::Backbone(4), &flat6)?;
            assert_eq!(r_flat6.tiers, [4, FITQ_Q4K6]);
            assert_eq!(r_flat6.projection_counts, vec![[0, 0, 0], [1, 1, 1]]);

            // Low-bit fq1 + fq6: codes below 2 bits are Q codes with the 16-byte unit header
            // (SparkInfer `fitq_q_default_unit`, #1052), so tier 0 carries fp32(unit) / 2.
            let mut low = plan_routed_layer_staging(&view, "model.layers.0.mlp", 1, 0, false, false, tile_order)?;
            let fq1 = FITQ2_FQ1_MARKER as usize;
            low.tiers[0].marker = FITQ2_FQ1_MARKER;
            assert!(low.tiers[0].srow_header_bytes == 0 && residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &low).is_err());
            low.tiers[0].srow_header_bytes = FITQ_Q_SROW_HEADER_BYTES;
            low.tiers[0].srow_fixed_factor_bits = fitq_fixed_factor(fq1);
            let r_low = residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &low)?;
            assert_eq!(r_low.tiers, [fq1, FITQ_Q4K6]);
            assert_eq!(r_low.projection_counts, vec![[1, 1, 1], [1, 1, 1]]);
            let srow = r_low.buffers.iter().find(|b| b.name == "tier0_w2_srow").unwrap();
            assert_eq!(srow.initial_words, vec![0, 0, 0, fitq_fixed_factor(fq1).unwrap() as i32]);
        }

        // Fail-closed checks on corrupted staging plans.
        let mut bad_ungated = plan_routed_layer_staging(
            &view,
            "layers.3",
            1,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        bad_ungated.tiers[0].gate_count = 1;
        assert!(residency_for_fitq2_layer(V41Exl3Layer::Backbone(3), &bad_ungated).is_err());

        let mut bad_marker = plan_routed_layer_staging(
            &view,
            "model.layers.0.mlp",
            1,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        bad_marker.tiers[0].marker = 8; // plain8 is dense-only, never routed
        assert!(residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &bad_marker).is_err());

        let mut bad_order = plan_routed_layer_staging(
            &view,
            "model.layers.0.mlp",
            1,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        bad_order.tiers[0].tile_order = ExpertTileOrder::N64Major;
        assert!(residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &bad_order).is_err());

        // NIT 9: intermediate_start != rank * local_intermediate fails closed.
        let mut bad_offset = plan_routed_layer_staging(
            &view,
            "model.layers.0.mlp",
            2,
            1,
            false,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        bad_offset.intermediate_start = 0;
        assert!(residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &bad_offset).is_err());

        // IMPORTANT 3: tampered projection record belonging to another layer fails closed.
        let mut bad_proj = plan_routed_layer_staging(
            &view,
            "model.layers.0.mlp",
            1,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        bad_proj.projections[0].record_name =
            "model.layers.1.mlp.experts.0.gate_proj.weight".to_owned();
        assert!(residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &bad_proj).is_err());

        Ok(())
    }

    #[test]
    fn mount_fitq2_layers_stages_single_rank_arena_matching_host_oracle() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.strict_device_free(&library, true)?;
        let device = Device {
            library: &library,
            id: 0,
        };

        let dir = tempfile::tempdir_in(fixture.directory())?;
        let d = dir.path();
        let signs = [
            ("L0.in", 256usize, 0i64, 0usize),
            ("L0.e0.d", 256, 0, 0),
            ("L0.e1.d", 256, 0, 0),
            ("L1.in", 256, 1, 0),
            ("L1.e0.d", 256, 1, 0),
            ("L1.e1.d", 256, 1, 0),
        ];
        let linears = vec![
            // Layer 0: gated fq4+fq6
            lin("model.layers.0.mlp.experts.0.gate_proj.weight", 0, "gate", [256, 256], "fq4", "L0.in", 0),
            lin("model.layers.0.mlp.experts.0.up_proj.weight", 0, "up", [256, 256], "fq4", "L0.in", 0),
            lin("model.layers.0.mlp.experts.0.down_proj.weight", 0, "down", [256, 256], "fq4", "L0.e0.d", 0),
            lin("model.layers.0.mlp.experts.1.gate_proj.weight", 0, "gate", [256, 256], "fq6", "L0.in", 0),
            lin("model.layers.0.mlp.experts.1.up_proj.weight", 0, "up", [256, 256], "fq6", "L0.in", 0),
            lin("model.layers.0.mlp.experts.1.down_proj.weight", 0, "down", [256, 256], "fq6", "L0.e1.d", 0),
            // Layer 1: ungated fq2p5+fq3p5
            lin("layers.1.experts.0.up_proj.weight", 1, "up", [256, 256], "fq2p5", "L1.in", 0),
            lin("layers.1.experts.0.down_proj.weight", 1, "down", [256, 256], "fq2p5", "L1.e0.d", 0),
            lin("layers.1.experts.1.up_proj.weight", 1, "up", [256, 256], "fq3p5", "L1.in", 0),
            lin("layers.1.experts.1.down_proj.weight", 1, "down", [256, 256], "fq3p5", "L1.e1.d", 0),
        ];
        generate_custom_checkpoint(d, 1, 2, Some(Some(128)), &signs, &linears, &[]);
        let view = CheckpointView::select(d, CoreView::Original)?;

        for tile_order in [ExpertTileOrder::InputMajor, ExpertTileOrder::N64Major] {
            let p0 = plan_routed_layer_staging(&view, "model.layers.0.mlp", 2, 0, false, true, tile_order)?;
            let p1 = plan_routed_layer_staging(&view, "layers.1", 2, 0, false, true, tile_order)?;
            let r0 = residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &p0)?;
            let r1 = residency_for_fitq2_layer(V41Exl3Layer::Backbone(1), &p1)?;

            let layout = rank_arena_layout(device.id, "fitq2", &[&p0, &p1])?;
            // BLOCKER 1: RTX mount rejects spark=true plans; Spark mount rejects spark=false plans.
            let p0_spark = plan_routed_layer_staging(&view, "model.layers.0.mlp", 2, 0, true, true, tile_order)?;
            let allocs_before = fixture.events()?.matches('D').count();
            assert!(
                mount_fitq2_layers(
                    device,
                    &view,
                    vec![(p0_spark.clone(), residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &p0_spark)?)],
                    4096,
                    layout.bytes() + 4096,
                )
                .is_err()
            );
            assert!(
                mount_fitq2_spark_layers(
                    device,
                    &view,
                    vec![(p0.clone(), residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &p0)?)],
                    4096,
                    layout.bytes() + 4096,
                )
                .is_err()
            );
            assert_eq!(fixture.events()?.matches('D').count(), allocs_before);

            // Spark mount accepts spark=true cleanly.
            let r0_spark = residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &p0_spark)?;
            let mounted_spark = mount_fitq2_spark_layers(
                device,
                &view,
                vec![(p0_spark, r0_spark)],
                4096,
                layout.bytes() + 4096,
            )?;
            assert_eq!(mounted_spark.len(), 1);
            drop(mounted_spark);
            let allocs_before = fixture.events()?.matches('D').count();

            // Undersized budget fails closed before any device allocation.
            assert!(
                mount_fitq2_layers(
                    device,
                    &view,
                    vec![(p0.clone(), residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &p0)?),
                         (p1.clone(), residency_for_fitq2_layer(V41Exl3Layer::Backbone(1), &p1)?)],
                    4096,
                    layout.bytes() + 4095,
                )
                .is_err()
            );
            assert_eq!(fixture.events()?.matches('D').count(), allocs_before);

            let mounted = mount_fitq2_layers(
                device,
                &view,
                vec![(p0.clone(), r0), (p1.clone(), r1)],
                4096,
                layout.bytes() + 4096,
            )?;
            // Exactly ONE device arena allocation across both layers!
            assert_eq!(fixture.events()?.matches('D').count() - allocs_before, 1);
            assert_eq!(mounted.len(), 2);
            assert_eq!(mounted[0].fitq2_tile_order(), Some(tile_order));
            assert_eq!(mounted[1].fitq2_tile_order(), Some(tile_order));
            assert_eq!(
                mounted.iter().map(Exl3Weights::resident_bytes).sum::<usize>(),
                layout.bytes()
            );

            // Receipts account for the single physical backing with zero leak.
            let mut inventory = crate::shared::memory::receipts::Inventory::new(
                cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&[0])?,
                "fitq2-fixture",
                cuteafd_loader_placement::placement::planner::Lifetime::TARGET,
                cuteafd_core::memory_layout::Category::Experts,
                "fitq2 routed fixture",
            );
            for (idx, w) in mounted.iter().enumerate() {
                w.allocation_receipts(&mut inventory, &format!("layer.{idx}"))?;
            }
            weight_layout::assert_receipts(&inventory.receipts, std::slice::from_ref(&layout))?;

            // Byte-for-byte parity against HostArenaSink for every plane of both layers.
            for (plan, weight) in [(&p0, &mounted[0]), (&p1, &mounted[1])] {
                let mut host = HostArenaSink::new(plan.arena_layout("host")?);
                stage_routed_layer(d, plan, &mut host)?;
                host.verify_complete()?;
                for spec in &weight.layout.buffers {
                    let buf = weight.buffer(&spec.name)?;
                    let mut got = vec![0u8; buf.bytes];
                    library.copy_d2h_quiescent(&mut got, buf)?;
                    assert_eq!(
                        got,
                        host.view_bytes(&spec.name)?,
                        "{}.{}: device upload differs from host oracle",
                        plan.layer_prefix,
                        spec.name
                    );
                }
            }
            drop(mounted);
        }
        assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);
        Ok(())
    }

    #[test]
    fn verify_fitq2_ep_expert_block_and_mtp_layer_contract_fail_closed() -> Result<()> {
        use cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging_ep;

        let dir = tempfile::tempdir()?;
        let d = dir.path();
        let signs = [
            ("L0.in", 256usize, 0i64, 0usize),
            ("L0.e0.d", 256, 0, 0),
            ("L0.e1.d", 256, 0, 0),
            ("L0.e2.d", 256, 0, 0),
            ("L0.e3.d", 256, 0, 0),
            ("M0.in", 256, 2, 0),
            ("M0.e0.d", 256, 2, 0),
            // Mis-tagged MTP stage 1 claiming rec.layer = 1 instead of backbone_layers + 1 (= 3).
            ("M1.in", 256, 1, 0),
            ("M1.e0.d", 256, 1, 0),
        ];
        let linears = vec![
            lin("model.layers.0.mlp.experts.0.gate_proj.weight", 0, "gate", [256, 256], "fq4", "L0.in", 0),
            lin("model.layers.0.mlp.experts.0.up_proj.weight", 0, "up", [256, 256], "fq4", "L0.in", 0),
            lin("model.layers.0.mlp.experts.0.down_proj.weight", 0, "down", [256, 256], "fq4", "L0.e0.d", 0),
            lin("model.layers.0.mlp.experts.1.gate_proj.weight", 0, "gate", [256, 256], "fq6", "L0.in", 0),
            lin("model.layers.0.mlp.experts.1.up_proj.weight", 0, "up", [256, 256], "fq6", "L0.in", 0),
            lin("model.layers.0.mlp.experts.1.down_proj.weight", 0, "down", [256, 256], "fq6", "L0.e1.d", 0),
            lin("model.layers.0.mlp.experts.2.gate_proj.weight", 0, "gate", [256, 256], "fq4", "L0.in", 0),
            lin("model.layers.0.mlp.experts.2.up_proj.weight", 0, "up", [256, 256], "fq4", "L0.in", 0),
            lin("model.layers.0.mlp.experts.2.down_proj.weight", 0, "down", [256, 256], "fq4", "L0.e2.d", 0),
            lin("model.layers.0.mlp.experts.3.gate_proj.weight", 0, "gate", [256, 256], "fq6", "L0.in", 0),
            lin("model.layers.0.mlp.experts.3.up_proj.weight", 0, "up", [256, 256], "fq6", "L0.in", 0),
            lin("model.layers.0.mlp.experts.3.down_proj.weight", 0, "down", [256, 256], "fq6", "L0.e3.d", 0),
            // Proper MTP stage 0: backbone_layers (2) + 0 = 2.
            lin("mtp_layers.0.experts.0.w1.weight", 2, "w1", [256, 256], "fq2p5", "M0.in", 0),
            lin("mtp_layers.0.experts.0.w2.weight", 2, "w2", [256, 256], "fq2p5", "M0.e0.d", 0),
            // Mis-tagged MTP stage 1: rec.layer = 1 collides with backbone layer 1 instead of 2 + 1 = 3.
            lin("mtp_layers.1.experts.0.w1.weight", 1, "w1", [256, 256], "fq2p5", "M1.in", 0),
            lin("mtp_layers.1.experts.0.w2.weight", 1, "w2", [256, 256], "fq2p5", "M1.e0.d", 0),
        ];
        generate_custom_checkpoint(d, 1, 2, Some(Some(128)), &signs, &linears, &[]);
        let view = CheckpointView::select(d, CoreView::Original)?;

        let ep0 = plan_routed_layer_staging_ep(
            &view,
            "model.layers.0.mlp",
            2,
            0,
            2,
            0,
            true,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        let ep1 = plan_routed_layer_staging_ep(
            &view,
            "model.layers.0.mlp",
            2,
            0,
            2,
            1,
            true,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert_eq!(
            verify_fitq2_ep_expert_block(&ep0, 0, 2, 4)?,
            BTreeSet::from([0usize, 1])
        );
        assert_eq!(
            verify_fitq2_ep_expert_block(&ep1, 1, 2, 4)?,
            BTreeSet::from([2usize, 3])
        );

        // Swapped EP blocks MUST fail closed.
        assert!(verify_fitq2_ep_expert_block(&ep1, 0, 2, 4).is_err());
        assert!(verify_fitq2_ep_expert_block(&ep0, 1, 2, 4).is_err());

        // Permuted local-to-global mapping within EP0 (`global=0 -> local=1`, `global=1 -> local=0`)
        // MUST fail closed in both `verify_fitq2_ep_expert_block` and `fitq2_plan_global_experts`.
        let mut permuted = ep0.clone();
        for proj in &mut permuted.projections {
            proj.expert = 1 - proj.expert;
        }
        assert!(verify_fitq2_ep_expert_block(&permuted, 0, 2, 4).is_err());
        assert!(fitq2_plan_global_experts(&permuted).is_err());

        // Valid MTP stage 0 passes (`rec.layer == backbone_layers + 0 == 2`).
        let mtp0 = plan_routed_layer_staging(&view, "mtp_layers.0", 1, 0, false, false, ExpertTileOrder::InputMajor)?;
        verify_fitq2_layer_identity(V41Exl3Layer::Dspark(0), &mtp0, Some(&view))?;

        // Mis-tagged MTP stage 1 (`rec.layer == 1` instead of `backbone_layers + 1 == 3`) fails closed.
        let mtp1 = plan_routed_layer_staging(&view, "mtp_layers.1", 1, 0, false, false, ExpertTileOrder::InputMajor)?;
        assert!(verify_fitq2_layer_identity(V41Exl3Layer::Dspark(1), &mtp1, Some(&view)).is_err());

        // Corrupt config missing `num_hidden_layers`/`n_layers` propagates `layers(view)?` error
        // instead of swallowing it.
        let mut cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("config.json"))?)?;
        cfg.as_object_mut().unwrap().remove("num_hidden_layers");
        std::fs::write(d.join("config.json"), serde_json::to_vec(&cfg)?)?;
        let bad_cfg_view = CheckpointView::select(d, CoreView::Original)?;
        assert!(verify_fitq2_layer_identity(V41Exl3Layer::Dspark(0), &mtp0, Some(&bad_cfg_view)).is_err());
        assert!(verify_fitq2_layer_identity(V41Exl3Layer::Backbone(0), &ep0, Some(&bad_cfg_view)).is_err());

        Ok(())
    }
}
