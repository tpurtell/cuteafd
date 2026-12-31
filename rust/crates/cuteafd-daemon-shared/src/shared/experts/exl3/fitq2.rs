//! Shared native FITQ 2.0 routed-expert residency and streaming rank mount.
//!
//! Family-agnostic binding from `#1061` [`RoutedLayerStaging`] plans straight to
//! executable [`Exl3Weights`] in one admitted rank-wide [`DeviceWeightArena`] with
//! zero legacy `Exl3Catalog`, zero repacking, and zero `"other"` bytes.
//!
//! Supports:
//! - Both gated (`plan.gated == true`: Qwen4 MoE, GLM Flash, etc.) and ungated
//!   (`plan.gated == false`: NemoChonk Nano/Flash `clamped_relu2`) routed layers.
//! - Every validated FITQ 2.0 packed code (`fq0p5..fq6`), 1 to 4 of them per layer.
//! - Both [`V41Exl3Layer::Backbone`] trunk layers and [`V41Exl3Layer::Dspark`]
//!   MTP/draft stages.
//! - Both `ExpertTileOrder::InputMajor` (`"option_c_input_major"`) and
//!   `ExpertTileOrder::N64Major` (`"option_c_n64_major"`) Option-C layouts.
use super::{ArenaOwner, Exl3Weights, ExpertLoadBudget, V41Exl3Layer, V41Exl3Residency, WeightBuffer};
use crate::shared::{
    experts::weight_layout,
    fitq2_staging::{DeviceWeightArenaSink, Fitq2ArenaSink, Fitq2Stager, routed_initial_words},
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
    formats::fitq2::{Fitq2RoutedAbi, RoutedLayerStaging, fitq2_slot_tiers},
    plan::checkpoint::CheckpointView,
};
use std::collections::BTreeSet;

pub use cuteafd_loader_placement::formats::fitq2::routed_layout_name;

/// A Spark layout can contain both ordinary and ragged sibling programs. Group
/// layers by the checkpoint summary before pricing, loading or binding programs.
/// An empty selection still has a geometry for idle ranks.
pub(crate) fn spark_packages(
    view: &CheckpointView,
    geometry: cuteafd_core::ExpertGeometry,
    directory: &std::path::Path,
    layers: impl Iterator<Item = usize>,
) -> Vec<cuteafd_core::ExpertPackage> {
    let (compact, uniform): (Vec<_>, Vec<_>) = layers.partition(|layer| {
        view.fitq2().and_then(|m| m.ragged_layer(&format!("layers.{layer}")))
            .is_some_and(|s| s.uses_ragged_storage())
    });
    let entry = |layers, ragged| cuteafd_core::ExpertPackage {
        geometry, package: directory.to_owned(), layers, ragged, decode_only: false,
    };
    if compact.is_empty() { vec![entry(uniform, false)] }
    else if uniform.is_empty() { vec![entry(compact, true)] }
    else { vec![entry(uniform, false), entry(compact, true)] }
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

pub use cuteafd_loader_placement::formats::fitq2::{fitq2_plan_global_experts, verify_fitq2_ep_expert_block};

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
    let global = fitq2_plan_global_experts(plan)?;
    if let Some(view) = view {
        let manifest = view
            .fitq2()
            .context("FITQ 2.0 layer verification requires a FITQ 2.0 checkpoint view")?;
        let summary = manifest.ragged_layer(&plan.layer_prefix);
        ensure!(plan.is_ragged() == summary.is_some_and(|s| s.uses_ragged_storage()),
            "{}: FITQ ragged storage disagrees with the checkpoint", plan.layer_prefix);
        // Cold experts have neither staged projections nor map entries to check below.
        let expected_blocks = summary.filter(|_| plan.is_partial_residency() && plan.is_ragged());
        ensure!(
            plan.layer_wide.as_ref().and_then(|facts| facts.compact_blocks.as_deref())
                == expected_blocks.map(|s| s.blocks.as_slice()),
            "{}: compact expert widths disagree with the checkpoint", plan.layer_prefix
        );
        if let Some(summary) = summary {
            ensure!(summary.full_intermediate() == plan.global_intermediate
                && (!plan.is_ragged() || !plan.is_partial_residency() || plan.world == 1),
                "{}: wrong full intermediate width or compact cache TP", plan.layer_prefix);
            let experts = global.into_iter().collect::<Vec<_>>();
            for p in &plan.projections {
                // The coordinator keeps global expert IDs when it stages a subset.
                let expert = if plan.is_partial_residency() { p.expert } else { experts[p.expert] };
                let blocks = summary.expert_blocks(expert).context("missing ragged expert count")?;
                let shard = cuteafd_loader_io::formats::fitq2::RaggedExpertShard::for_expert(
                    blocks, expert, plan.world, plan.rank,
                )?;
                let width = if plan.is_ragged() { shard.count_neurons() } else { plan.local_intermediate };
                let axis = usize::from(p.kind.is_down());
                let range = if p.kind.is_down() { &p.in_sign_range } else { &p.out_sign_range };
                p.routed_payload_bytes()?;
                ensure!(
                    *range == shard.neuron_range() && p.local_shape[axis] == width
                        && p.global_shape[axis] == blocks * 128
                        && p.global_shape[1 - axis] == plan.hidden && p.local_shape[1 - axis] == plan.hidden,
                    "{}: wrong rank slice for ragged expert {expert}", p.record_name
                );
                if let Some(map) = &plan.ragged_map {
                    let word = *map.get(p.kind.slot() * plan.experts + p.expert)
                        .context("missing FITQ ragged map word")?;
                    let word = usize::try_from(word).context("negative FITQ ragged map word")?;
                    if plan.is_partial_residency() {
                        let tier = plan.tiers.get(p.tier_index).context("missing compact FITQ tier")?;
                        let bits = if plan.experts <= 512 { 9 } else { 10 };
                        let descriptor = plan.descriptor_map.get(p.kind.slot() * plan.experts + p.expert)
                            .context("missing compact FITQ descriptor")?;
                        ensure!(p.tier_slot < 1 << bits && *descriptor >= 0
                            && *descriptor as usize == (p.tier_index << bits) | p.tier_slot,
                            "{}: wrong compact slot descriptor", p.record_name);
                        let row = if p.kind.is_down() {
                            p.tier_slot.checked_mul(plan.hidden)
                        } else {
                            (word >> 12).checked_mul(128)
                        };
                        let srow = row.and_then(|v| v.checked_mul(4))
                            .and_then(|v| v.checked_add(tier.srow_header_bytes));
                        ensure!(srow == Some(p.srow_offset), "{}: wrong compact scale offset", p.record_name);
                    }
                    let bytes_per_block = (plan.hidden / 16).checked_mul(8)
                        .and_then(|v| v.checked_mul(p.tile_bytes)).context("FITQ block size overflow")?;
                    ensure!(
                        word & 0xfff == shard.count_blocks
                            && (word >> 12).checked_mul(bytes_per_block) == Some(p.tiles_offset),
                        "{}: ragged map disagrees with rank slice", p.record_name
                    );
                }
            }
        }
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
        let allow_mtp_minus_one = match expected {
            V41Exl3Layer::Dspark(stage) => {
                let mtp_prefix = format!("mtp_layers.{stage}");
                let dotted_prefix = format!("mtp.layers.{stage}");
                plan.layer_prefix == mtp_prefix
                    || plan.layer_prefix.starts_with(&format!("{mtp_prefix}."))
                    || plan.layer_prefix == dotted_prefix
                    || plan.layer_prefix.starts_with(&format!("{dotted_prefix}."))
            }
            V41Exl3Layer::Backbone(_) => false,
        };
        for proj in &plan.projections {
            let rec = manifest.records.get(&proj.record_name).with_context(|| {
                format!(
                    "{}: FITQ 2.0 projection record {} missing from checkpoint manifest",
                    plan.layer_prefix, proj.record_name
                )
            })?;
            let layer_ok = rec.layer == expected_layer || (allow_mtp_minus_one && rec.layer == -1);
            ensure!(
                layer_ok,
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
    // Validates the exact contiguous H128 range, including uneven ranks.
    plan.verify_accounting()?;
    ensure!(
        (1..=1024).contains(&plan.experts) && plan.hidden > 0,
        "{}: invalid FITQ 2.0 routed geometry (experts={}, hidden={})",
        plan.layer_prefix, plan.experts, plan.hidden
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

    let expected_resident = if let Some(selected) = &plan.resident_experts {
        ensure!(
            !plan.spark,
            "{}: a partial-residency FITQ 2.0 layer is a coordinator's",
            plan.layer_prefix
        );
        ensure!(
            !selected.is_empty()
                && selected.len() < plan.experts
                && selected.len() <= cuteafd_core::expert_cache::V1_MAX_LOCAL_SLOTS_PER_LAYER
                && selected.windows(2).all(|w| w[0] < w[1])
                && selected.iter().all(|&e| e < plan.experts),
            "{}: invalid partial-residency FITQ 2.0 resident_experts",
            plan.layer_prefix
        );
        for (idx, tier) in plan.tiers.iter().enumerate() {
            ensure!(
                tier.gate_count < 512 && tier.up_count < 512 && tier.down_count < 512,
                "{}: partial-residency FITQ 2.0 tier {idx} counts [{}, {}, {}] exceed v1 <512 bound",
                plan.layer_prefix,
                tier.gate_count,
                tier.up_count,
                tier.down_count
            );
        }
        selected.len()
    } else {
        plan.experts
    };
    let has_gate_suh = plan.arena_regions.iter().any(|(name, _)| name == "gate_suh");
    if plan.gated {
        ensure!(
            has_gate_suh && total_gate == expected_resident,
            "{}: gated FITQ 2.0 routed layer requires gate_suh and {} gate experts (got {total_gate})",
            plan.layer_prefix,
            expected_resident
        );
    } else {
        ensure!(
            !has_gate_suh && total_gate == 0,
            "{}: ungated FITQ 2.0 routed layer may not carry gate_suh or gate experts",
            plan.layer_prefix
        );
    }
    ensure!(
        total_up == expected_resident && total_down == expected_resident,
        "{}: FITQ 2.0 routed tier counts (up={total_up}, down={total_down}) differ from expected resident experts {expected_resident}",
        plan.layer_prefix
    );

    // The slot ABI strides descriptors and rotations by E, with every slot a distinct resident code
    // (DESIGN-1053 1.4(i)).
    let markers = plan.tiers.iter().map(|t| t.marker as usize).collect::<BTreeSet<_>>();
    ensure!(
        fitq2_slot_tiers(&markers)?.iter().copied().eq(plan.tiers.iter().map(|t| t.marker as usize))
            && plan.tiers.iter().all(|t| t.gate_count + t.up_count + t.down_count > 0),
        "{}: FITQ 2.0 slot layer tiers must be distinct resident codes in ascending tile bytes",
        plan.layer_prefix
    );
    let expected_descriptor_words = 3usize
        .checked_mul(plan.experts)
        .context("FITQ 2.0 descriptor extent overflow")?;
    let valid_g2c = (plan.global_to_combined.len() == plan.experts
        || plan.global_to_combined.len() == plan.experts + 1)
        && plan.global_to_combined[..plan.experts]
            .iter()
            .copied()
            .eq(0..plan.experts as i32)
        && plan.global_to_combined[plan.experts..]
            .iter()
            .all(|&v| v == -1);
    ensure!(
        plan.descriptor_map.len() == expected_descriptor_words
            && valid_g2c
            && plan.dummy_scales.len() == 1
            && plan.unit_scales.len() == plan.experts,
        "{}: FITQ 2.0 descriptor/scale table lengths disagree with {} experts (g2c len={})",
        plan.layer_prefix,
        plan.experts,
        plan.global_to_combined.len()
    );
    if let Some(ragged_map) = &plan.ragged_map {
        ensure!(
            ragged_map.len() == expected_descriptor_words,
            "{}: invalid FITQ 2.0 ragged_map (len={}, partial={})",
            plan.layer_prefix,
            ragged_map.len(),
            plan.is_partial_residency()
        );
    }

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

    let residency = V41Exl3Residency {
        layer,
        world: plan.world,
        rank: plan.rank,
        ep_groups: plan.ep_groups.max(1),
        ep_rank: plan.ep_rank,
        total_experts: plan.total_experts,
        codebook: Exl3Codebook::FitqF32,
        ergo_unit_major: false,
        ergo_spark_grouped: false,
        fitq2_abi: Fitq2RoutedAbi::Slots,
        partial_residency: plan.is_partial_residency(),
        resident_bitset: plan.is_partial_residency().then(|| plan.resident_bitset()),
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
    };
    if plan.is_ragged() {
        super::execution::validate_slot_layer(
            &residency, plan.gated, &plan.descriptor_map, plan.is_partial_residency(), residency.resident_bitset.as_deref(),
        )?;
        super::execution::validate_ragged_map(&residency, plan.gated, plan.hidden, &plan.descriptor_map)?;
    }
    Ok(residency)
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

pub use cuteafd_loader_placement::formats::fitq2::{rank_arena_layout, rank_arena_regions};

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
    load_fitq2_layers(device, view, format, tag, plans, workspace, budget, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_fitq2_layers<'a>(
    device: Device<'a>,
    view: &CheckpointView,
    format: &str,
    tag: ArenaTag<arena_class::Immutable>,
    plans: Vec<(RoutedLayerStaging, V41Exl3Residency)>,
    workspace: usize,
    budget: usize,
    committed: Option<crate::shared::memory::weight_arena::ReadyArena<'a>>,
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
    if let Some(owner) = committed {
        ensure!(
            owner.device().id == device.id && std::ptr::eq(owner.device().library, device.library),
            "FITQ routed arena belongs to a different device"
        );
        let arena = owner.into_weights(tag)?;
        ensure!(arena.layout() == &layout, "FITQ routed arena differs from admitted layout");
        return bind_fitq2_layers(arena, plans);
    }
    let arena = DeviceWeightArena::new(device, layout, tag)?;
    let mut sink = DeviceWeightArenaSink::new(device, &arena)?;
    let mut stager = Fitq2Stager::new(view.snapshot());
    // The host buffers are kept from layer to layer, so the largest plan covers them all.
    let planned = plans.iter().map(|(p, _)| p.transient_expert_staging_bytes).max().unwrap_or(0);
    for (p, _) in &plans {
        let stats = stager.routed_layer(
            p,
            &mut LayerSink {
                prefix: &p.layer_prefix,
                rank: &mut sink,
            },
        )?;
        ensure!(
            stats.peak_transient_bytes as u64 <= planned,
            "{}: FITQ 2.0 transient staging peak {} exceeded planned bound {}",
            p.layer_prefix,
            stats.peak_transient_bytes,
            planned
        );
    }
    let times = stager.times();
    drop(stager);
    tracing::info!(layers = plans.len(), staged_bytes = times.staged_bytes, read_bytes = times.read_bytes,
        elapsed_seconds = times.elapsed.as_secs_f64(), gb_per_second = times.staged_bytes as f64 / times.elapsed.as_secs_f64().max(1e-9) / 1e9,
        lane_read_seconds = times.reading.as_secs_f64(), lane_convert_seconds = times.converting.as_secs_f64(),
        upload_seconds = times.uploading.as_secs_f64(), wait_seconds = times.waiting.as_secs_f64(),
        "FITQ 2.0 expert load timeline");
    // Verify the complete upload, then reopen views that retain the arena
    // independently of the short-lived staging borrow.
    drop(sink.into_allocations()?);

    bind_fitq2_layers(arena, plans)
}

/// Adopt routed views of a combined draft arena after the sink verified full coverage.
/// The caller accounts for the backing once, including the dense and exact views.
pub(crate) fn bind_appended_draft<'a>(device: Device<'a>, view: &CheckpointView, plan: &RoutedLayerStaging,
    mut staged: crate::shared::fitq2_staging::StagedRoutedLayer<'a>) -> Result<Exl3Weights<'a>> {
    let layer = cuteafd_loader_placement::formats::fitq2::layers(view)?;
    ensure!(staged.layer_prefix == plan.layer_prefix && !plan.spark, "wrong appended draft layer");
    // Appended NextN tensors carry an absolute layer number on disk and stage zero at execution.
    let mut layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer), plan)?;
    let manifest = view.fitq2().context("missing FITQ manifest")?;
    for projection in &plan.projections {
        ensure!(manifest.records.get(&projection.record_name).is_some_and(|r| r.layer == layer as i64),
            "wrong appended draft record {}", projection.record_name);
    }
    layout.layer = V41Exl3Layer::Dspark(0);
    let mut views = Vec::new();
    let mut buffers = Vec::new();
    let mut backing = None;
    for spec in &layout.buffers {
        let allocation = staged.buffers.remove(&spec.name).with_context(|| format!("missing draft view {}", spec.name))?;
        let arena = allocation.weight_backing().context("draft expert outside weight arena")?;
        ensure!(allocation.device.id == device.id && std::ptr::eq(allocation.device.library, device.library)
            && allocation.buffer.bytes == spec.bytes && arena.kind == cuteafd_core::memory_layout::MemoryKind::DrafterWeights
            && *backing.get_or_insert(arena.buffer.ptr) == arena.buffer.ptr, "invalid draft expert view {}", spec.name);
        buffers.push(WeightBuffer { buffer: allocation.buffer });
        views.push(allocation);
    }
    ensure!(staged.buffers.is_empty(), "unbound draft expert views");
    Ok(Exl3Weights { buffers, layout, _arena: ArenaOwner::Fitq2 { views, tile_order: plan.tile_order, spark: false,
        global_intermediate: plan.global_intermediate }, layer_wide: plan.layer_wide.clone(),
        budget: ExpertLoadBudget { resident_bytes: plan.arena_bytes.try_into()?, device_staging_bytes: 0,
            pinned_host_bytes: 0, read_scratch_bytes: 0 },
        fitq_ws_a8_bound: Default::default(), fitq_ws_a8_shared_suh: Default::default() })
}

/// Bind a complete rank only after mounted upload or push initialization has succeeded.
pub(crate) fn bind_fitq2_layers<'a, P: std::borrow::Borrow<RoutedLayerStaging>>(
    arena: DeviceWeightArena<'a>,
    plans: Vec<(P, V41Exl3Residency)>,
) -> Result<Vec<Exl3Weights<'a>>> {
    let mut end = 0usize;
    let mut weights = Vec::with_capacity(plans.len());
    for (p, layout) in plans {
        let p = p.borrow();
        let map = layout.buffers.iter().find(|buffer| buffer.name == "ragged_map");
        ensure!(map.map(|buffer| buffer.initial_words.as_slice()) == p.ragged_map.as_deref(),
            "{}: bound ragged map differs from staged map", p.layer_prefix);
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
                global_intermediate: p.global_intermediate,
            },
            budget: ExpertLoadBudget {
                resident_bytes: end - start,
                device_staging_bytes: 0,
                pinned_host_bytes: 0,
                read_scratch_bytes: 0,
            },
            fitq_ws_a8_bound: Default::default(),
            fitq_ws_a8_shared_suh: Default::default(),
            layer_wide: p.layer_wide.clone(),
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
        formats::fitq2::{ExpertTileOrder, plan_routed_layer_staging},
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
            // L4: Flat gated all-fq6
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

            // Flat gated fq6: its one code is its one tier.
            let flat6 = plan_routed_layer_staging(&view, "model.layers.4.mlp", 1, 0, false, false, tile_order)?;
            let r_flat6 = residency_for_fitq2_layer(V41Exl3Layer::Backbone(4), &flat6)?;
            assert_eq!(r_flat6.tiers, [FITQ_Q4K6]);
            assert_eq!(r_flat6.projection_counts, vec![[1, 1, 1]]);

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

        // Reject an offset outside the planned rank partition.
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
            let p1_spark = plan_routed_layer_staging(&view, "layers.1", 2, 0, true, true, tile_order)?;
            let r1_spark = residency_for_fitq2_layer(V41Exl3Layer::Backbone(1), &p1_spark)?;
            let mounted_spark = mount_fitq2_spark_layers(
                device,
                &view,
                vec![(p0_spark, r0_spark)],
                4096,
                layout.bytes() + 4096,
            )?;
            assert_eq!(mounted_spark.len(), 1);
            drop(mounted_spark);

            // Without its coordinator a Spark gives the arena back before it writes a layer.
            let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
            drop(std::net::TcpStream::connect(listener.local_addr()?)?);
            let (worker, _) = listener.accept()?;
            assert_eq!(worker.peek(&mut [0])?, 0);
            let watch = crate::shared::experts::load_watch::LoadWatch::new(&worker)?;
            let before = fixture.events()?.len();
            let error = mount_fitq2_spark_layers(device, &view, vec![(p1_spark, r1_spark)], 4096, layout.bytes() + 4096)
                .err().context("mounted for nobody")?;
            assert!(error.is::<cuteafd_transport::worker_selection::CoordinatorGone>(), "{error:#}");
            let events = fixture.events()?[before..].to_owned();
            assert_eq!((events.matches('D').count(), events.matches('d').count()), (1, 1), "{events}");
            drop(watch);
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

    /// The INT8 prefill bind checks a layer's rows on the device: one SUH row for every expert, and the FC2 scales
    /// behind the accumulator shift. Both read what the loader put there, after a mount and after a push. This fixture
    /// puts a queued upload on the device when its stream is drained and at no other time, so rows that a loader had
    /// only queued would read as they were before.
    #[test]
    fn int8_prefill_checks_read_the_rows_that_a_mount_and_a_push_loaded() -> Result<()> {
        use super::super::fitq_ws_a8;
        use crate::shared::{
            experts::rtx::exl3::fitq2::target_tag,
            memory::{
                DeviceAllocation, TEST,
                device::Stream,
                push_fitq2::{RoutedPush, RtxSet},
                weight_arena::{ExpectedCoverage, LoadingArena},
            },
        };
        use cuteafd_loader_placement::push_load::{builder::{Builder, test_helpers::land}, namespace};

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        let device = Device { library: &library, id: 0 };
        let (hidden, top_k) = (256usize, 2usize);

        // The fixture itself: a device synchronize lands nothing, a drain of the stream does.
        let queued = vec![0x5au8; 4096];
        let table = DeviceAllocation::new(&library, queued.len(), TEST)?;
        library.copy_h2d(table.buffer, &vec![0; queued.len()])?;
        let stream = Stream::new(device)?;
        // SAFETY: `queued` and `table` outlive the drain below.
        device.run(|| unsafe { library.copy_h2d_async(table.buffer, &queued, stream.raw) })?;
        let mut seen = vec![0xffu8; queued.len()];
        library.cuda_device_synchronize()?;
        library.copy_d2h_quiescent(&mut seen, table.buffer)?;
        assert!(seen.iter().all(|&byte| byte == 0), "the fixture landed an upload before its stream was drained");
        stream.drain()?;
        library.copy_d2h_quiescent(&mut seen, table.buffer)?;
        assert_eq!(seen, queued);
        drop((stream, table));

        // One ungated layer of two experts. `ragged`: the second expert names its own input signs.
        for ragged in [false, true] {
            let dir = tempfile::tempdir_in(fixture.directory())?;
            let d = dir.path();
            let second = if ragged { "L1.e1.in" } else { "L1.in" };
            let mut signs = vec![("L1.in", 256usize, 1i64, 0usize), ("L1.e0.d", 256, 1, 0), ("L1.e1.d", 256, 1, 0)];
            if ragged { signs.push((second, 256, 1, 0)); }
            let linears = vec![
                lin("layers.1.experts.0.up_proj.weight", 1, "up", [256, 256], "fq2p5", "L1.in", 0),
                lin("layers.1.experts.0.down_proj.weight", 1, "down", [256, 256], "fq2p5", "L1.e0.d", 0),
                lin("layers.1.experts.1.up_proj.weight", 1, "up", [256, 256], "fq3p5", second, 0),
                lin("layers.1.experts.1.down_proj.weight", 1, "down", [256, 256], "fq3p5", "L1.e1.d", 0),
            ];
            generate_custom_checkpoint(d, 1, 2, Some(Some(128)), &signs, &linears, &[]);
            let view = CheckpointView::select(d, CoreView::Original)?;
            let plan = plan_routed_layer_staging(&view, "layers.1", 2, 0, false, true, ExpertTileOrder::InputMajor)?;
            let residency = || residency_for_fitq2_layer(V41Exl3Layer::Backbone(1), &plan);

            // What a load has to put on the device: the rows of the two experts differ only in the ragged checkpoint.
            let mut oracle = HostArenaSink::new(plan.arena_layout("host")?);
            stage_routed_layer(d, &plan, &mut oracle)?;
            oracle.verify_complete()?;
            let rows: Vec<u16> = oracle.view_bytes("up_suh")?.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
            assert!(rows.iter().all(|&half| half == 0x3c00 || half == 0xbc00));
            assert_eq!(fitq_ws_a8::uniform_single_suh("up", &rows, hidden).is_err(), ragged);

            // The two checks of the bind, and the shift that the bound gives.
            let check = |weights: &Exl3Weights<'_>, how: &str| -> Result<(f64, i32)> {
                match weights.fitq_ws_a8_one_suh(&library, hidden, false, false) {
                    Ok(()) => ensure!(!ragged, "{how}: experts with different sign_in records bound INT8 prefill"),
                    Err(error) => {
                        let error = format!("{error:#}");
                        ensure!(ragged && error.contains("up SUH row 1 differs from up row 0")
                            && error.contains("sign_in") && error.contains("EXL3_PREFILL=exact"), "{how}: {error}");
                    }
                }
                let bound = weights.fitq_ws_a8_bound(&library, hidden).with_context(|| how.to_owned())?;
                ensure!(bound > 0.0, "{how}: the FC2 scales read as not loaded");
                Ok((bound, fitq_ws_a8::accum_shift(plan.local_intermediate, top_k, bound)?))
            };

            // Mount: the weights exist once every upload of the layer is on the device.
            let bytes = rank_arena_layout(device.id, "fitq2", &[&plan])?.bytes();
            let mounted = mount_fitq2_layers(device, &view, vec![(plan.clone(), residency()?)], 4096, bytes + 4096)?;
            let by_mount = check(&mounted[0], "mount")?;
            drop(mounted);

            // Push: the ring's copies land in a loading arena, which is no arena to bind before they are complete.
            let layers = [&plan];
            let push = RoutedPush::new(&layers, 0)?;
            let (device_bytes, tail) = (push.device_bytes(), push.tail_bytes());
            let set = RtxSet::new(d, vec![plan.clone()].into(), device_bytes, tail, push.pinned_bytes())?;
            crate::shared::placement::fitq2_fixture::mark_namespace(d)?;
            let (root, _) = namespace(d)?;
            let mut builder = Builder::new(&root, vec![(device_bytes + tail) as u64]);
            push.append(&mut builder, d)?;
            let checked = builder.finish()?;
            let image = land(&checked, &root).pop().context("no rank")?;
            let loading = || LoadingArena::new(device, set.named_layout(device.id)?,
                ExpectedCoverage::from_plan(&checked, 0)?, target_tag());
            let early = loading()?.done().err().context("a rank without its rows was done")?;
            assert!(early.to_string().contains("rank Done before all planned bytes completed"), "{early:#}");
            let mut arena = loading()?;
            let stream = Stream::new(device)?;
            // SAFETY: `image` and the arena outlive the drain below.
            device.run(|| unsafe { library.copy_h2d_async(arena.destination(0, device_bytes)?, &image[..device_bytes], stream.raw) })?;
            // As the ring consumer: a fragment counts once its copy has completed.
            stream.drain()?;
            for entry in &checked.plan.entries {
                let pattern = &checked.plan.patterns[entry.pattern as usize];
                for (_, dst) in pattern.runs() {
                    let at = entry.dst_base + dst;
                    if at < device_bytes as u64 {
                        arena.copied(at, pattern.run as u64)?;
                    } else {
                        arena.copy_validation(at, &image[at as usize..at as usize + pattern.run as usize])?;
                    }
                }
            }
            let ready = set.initialize(arena.done()?)?;
            let budget = ready.allocation_buffer().bytes;
            let pushed = load_fitq2_layers(device, &view, "fitq2", target_tag(), vec![(plan.clone(), residency()?)],
                0, budget, Some(ready))?;
            assert_eq!(check(&pushed[0], "push")?, by_mount, "ragged={ragged}");
        }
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

        // Uneven EP3 on 4 experts: groups {0, 3}, {1}, {2} (compiled=2, short groups real=1 with trailing -1).
        let ep3_0 = plan_routed_layer_staging_ep(
            &view, "model.layers.0.mlp", 2, 0, 3, 0, true, false, ExpertTileOrder::InputMajor,
        )?;
        let ep3_1 = plan_routed_layer_staging_ep(
            &view, "model.layers.0.mlp", 2, 0, 3, 1, true, false, ExpertTileOrder::InputMajor,
        )?;
        let ep3_2 = plan_routed_layer_staging_ep(
            &view, "model.layers.0.mlp", 2, 0, 3, 2, true, false, ExpertTileOrder::InputMajor,
        )?;
        assert_eq!(verify_fitq2_ep_expert_block(&ep3_0, 0, 3, 4)?, BTreeSet::from([0usize, 3]));
        assert_eq!(verify_fitq2_ep_expert_block(&ep3_1, 1, 3, 4)?, BTreeSet::from([1usize]));
        assert_eq!(verify_fitq2_ep_expert_block(&ep3_2, 2, 3, 4)?, BTreeSet::from([2usize]));
        assert_eq!(ep3_0.global_to_combined, vec![0, 1]);
        assert_eq!(ep3_1.global_to_combined, vec![0, -1]);
        assert_eq!(ep3_2.global_to_combined, vec![0, -1]);
        // Short group missing trailing -1 fails closed!
        let mut bad_g2c = ep3_2.clone();
        bad_g2c.global_to_combined = vec![0, 0];
        assert!(verify_fitq2_ep_expert_block(&bad_g2c, 2, 3, 4).is_err());
        // Oversized compiled gap (len 3 for real 1) fails closed!
        bad_g2c.global_to_combined = vec![0, -1, -1];
        assert!(verify_fitq2_ep_expert_block(&bad_g2c, 2, 3, 4).is_err());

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

    /// `#1571` regression test across BOTH gated and ungated partial-residency FITQ 2.0 layers,
    /// via BOTH direct mount AND SparkNest push:
    /// - Experts sharing one `sign_in` while uncached slots are zeroed pass `fitq_ws_a8_one_suh`,
    ///   `fitq_ws_a8_bound`, and `accum_shift`. With a cold expert 0, row 0 of the input-sign
    ///   tables, which the programs read for every route, still holds the layer's signs (#1645).
    /// - The bound and shift are those of the complete layer, whichever experts are resident.
    /// - An expert with its own `sign_in` record fails closed, resident or cold.
    #[test]
    fn partial_residency_fitq_ws_a8_checks_mounted_and_pushed_gated_and_ungated() -> Result<()> {
        use super::super::fitq_ws_a8;
        use crate::shared::{
            experts::rtx::exl3::fitq2::target_tag,
            memory::{
                device::Stream,
                push_fitq2::{RoutedPush, RtxSet},
                weight_arena::{ExpectedCoverage, LoadingArena},
            },
        };
        use cuteafd_loader_placement::{
            formats::fitq2::plan_partial_routed_layer_staging,
            push_load::{
                builder::{Builder, test_helpers::land},
                namespace,
            },
        };

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        let device = Device { library: &library, id: 0 };
        let (hidden, top_k) = (256usize, 2usize);

        for gated in [true, false] {
            for (selected, own_sign) in [
                (&[0usize, 1][..], None),
                (&[1usize, 3][..], None),    // expert 0 cold
                (&[0usize, 1][..], Some(1)), // two resident experts disagree
                (&[1usize, 3][..], Some(3)), // expert 0 cold, resident 1 vs 3 disagree
                (&[1usize, 3][..], Some(2)), // only a cold expert disagrees
            ] {
                let dir = tempfile::tempdir_in(fixture.directory())?;
                let d = dir.path();
                let mut signs = vec![
                    ("L1.in", hidden, 1i64, 0usize),
                    ("L1.e0.d", hidden, 1, 0),
                    ("L1.e1.d", hidden, 1, 0),
                    ("L1.e2.d", hidden, 1, 0),
                    ("L1.e3.d", hidden, 1, 0),
                ];
                if own_sign.is_some() {
                    signs.push(("L1.own.in", hidden, 1, 0));
                }
                let mut linears = Vec::new();
                for e in 0..4usize {
                    let code = if e % 2 == 0 { "fq4" } else { "fq6" };
                    let sign_in = if own_sign == Some(e) { "L1.own.in" } else { "L1.in" };
                    let down_sign = format!("L1.e{e}.d");
                    if gated {
                        linears.push(lin(&format!("layers.1.experts.{e}.gate_proj.weight"), 1, "gate", [256, hidden], code, sign_in, 0));
                    }
                    linears.push(lin(&format!("layers.1.experts.{e}.up_proj.weight"), 1, "up", [256, hidden], code, sign_in, 0));
                    linears.push(lin(&format!("layers.1.experts.{e}.down_proj.weight"), 1, "down", [hidden, 256], code, &down_sign, 0));
                }
                generate_custom_checkpoint(d, 1, 2, Some(Some(128)), &signs, &linears, &[]);
                let view = CheckpointView::select(d, CoreView::Original)?;
                let plan = plan_partial_routed_layer_staging(
                    &view,
                    "layers.1",
                    1,
                    0,
                    false,
                    true,
                    ExpertTileOrder::InputMajor,
                    selected,
                )?;
                assert!(plan.is_partial_residency());
                // Cold expert 2 has the largest FC2 row scales of the layer.
                let largest = &plan.layer_wide.as_ref().unwrap().fc2_scales[2].1;
                std::os::unix::fs::FileExt::write_all_at(
                    &std::fs::OpenOptions::new().write(true).open(d.join(&largest.shard))?,
                    &1e4f32.to_le_bytes().repeat(hidden),
                    largest.byte_offset,
                )?;
                let whole = plan_routed_layer_staging(&view, "layers.1", 1, 0, false, true, ExpertTileOrder::InputMajor)?;
                assert!(whole.layer_wide.is_none());
                let whole_layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(1), &whole)?;
                let bytes = rank_arena_layout(device.id, "fitq2", &[&whole])?.bytes();
                let whole = mount_fitq2_layers(device, &view, vec![(whole, whole_layout)], 4096, bytes + 4096)?;
                let whole_bound = whole[0].fitq_ws_a8_bound(&library, hidden)?;
                let whole_row_0 = |name: &str| -> Result<Vec<u16>> {
                    Ok(whole[0].read_suh_table(&library, name)?[..hidden].to_vec())
                };
                let residency = || residency_for_fitq2_layer(V41Exl3Layer::Backbone(1), &plan);

                let check = |weights: &Exl3Weights<'_>, how: &str| -> Result<(f64, i32)> {
                    let how = format!("{how} gated={gated} selected={selected:?} own_sign={own_sign:?}");
                    match weights.fitq_ws_a8_one_suh(&library, hidden, gated, false) {
                        Ok(()) => ensure!(own_sign.is_none(), "{how}: experts with different sign_in records bound"),
                        Err(error) => {
                            let msg = format!("{error:#}");
                            ensure!(
                                own_sign.is_some()
                                    && msg.contains("name different sign_in records")
                                    && msg.contains("EXL3_PREFILL=exact"),
                                "{how}: unexpected error {msg}"
                            );
                        }
                    }
                    if own_sign.is_none() {
                        for name in if gated { &["gate_suh", "up_suh"][..] } else { &["up_suh"] } {
                            ensure!(weights.read_suh_table(&library, name)?[..hidden] == whole_row_0(name)?,
                                "{how}: {name} row 0 is not the layer's input-sign row");
                        }
                    }
                    if selected[0] != 0 {
                        ensure!(weights.read_suh_table(&library, "down_svh")?[..hidden].iter().all(|&half| half == 0),
                            "{how}: only the input signs of cold expert 0 are filled");
                    }
                    let bound = weights.fitq_ws_a8_bound(&library, hidden).with_context(|| how.clone())?;
                    ensure!(bound > 0.0 && bound == whole_bound, "{how}: bound {bound} of the complete layer {whole_bound}");
                    Ok((bound, fitq_ws_a8::accum_shift(plan.local_intermediate, top_k, bound)?))
                };

                // Direct mount path.
                let bytes = rank_arena_layout(device.id, "fitq2", &[&plan])?.bytes();
                let mounted = mount_fitq2_layers(device, &view, vec![(plan.clone(), residency()?)], 4096, bytes + 4096)?;
                let by_mount = check(&mounted[0], "mount")?;
                drop(mounted);

                // SparkNest push path.
                let layers = [&plan];
                let push = RoutedPush::new(&layers, 0)?;
                let (device_bytes, tail) = (push.device_bytes(), push.tail_bytes());
                let set = RtxSet::new(d, vec![plan.clone()].into(), device_bytes, tail, push.pinned_bytes())?;
                crate::shared::placement::fitq2_fixture::mark_namespace(d)?;
                let (root, _) = namespace(d)?;
                let mut builder = Builder::new(&root, vec![(device_bytes + tail) as u64]);
                push.append(&mut builder, d)?;
                let checked = builder.finish()?;
                let image = land(&checked, &root).pop().context("no rank")?;
                let mut arena = LoadingArena::new(
                    device,
                    set.named_layout(device.id)?,
                    ExpectedCoverage::from_plan(&checked, 0)?,
                    target_tag(),
                )?;
                let stream = Stream::new(device)?;
                // SAFETY: `image` and `arena` outlive the stream drain below.
                device.run(|| unsafe {
                    library.copy_h2d_async(arena.destination(0, device_bytes)?, &image[..device_bytes], stream.raw)
                })?;
                stream.drain()?;
                for entry in &checked.plan.entries {
                    let pattern = &checked.plan.patterns[entry.pattern as usize];
                    for (_, dst) in pattern.runs() {
                        let at = entry.dst_base + dst;
                        if at < device_bytes as u64 {
                            arena.copied(at, pattern.run as u64)?;
                        } else {
                            arena.copy_validation(at, &image[at as usize..at as usize + pattern.run as usize])?;
                        }
                    }
                }
                let ready = set.initialize(arena.done()?)?;
                let budget = ready.allocation_buffer().bytes;
                let pushed = load_fitq2_layers(
                    device,
                    &view,
                    "fitq2",
                    target_tag(),
                    vec![(plan.clone(), residency()?)],
                    0,
                    budget,
                    Some(ready),
                )?;
                assert_eq!(check(&pushed[0], "push")?, by_mount, "gated={gated} selected={selected:?} own_sign={own_sign:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn verify_fitq2_layer_identity_accepts_mtp_minus_one_and_rejects_backbone_minus_one() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let d = dir.path();
        let signs = [
            ("L0.in", 256usize, 0i64, 0usize),
            ("L0.e0.d", 256, 0, 0),
            ("M0.in", 256, -1, 0),
            ("M0.e0.d", 256, -1, 0),
        ];
        // Stock `fitq` v2.0.3 emits `rec.layer == -1` on `mtp_layers.0.experts.0.{gate_up,down}`.
        let linears = vec![
            lin("layers.0.experts.0.gate_up", -1, "gate_up", [256, 256], "fq2p5", "L0.in", 0),
            lin("layers.0.experts.0.down", -1, "down", [256, 256], "fq2p5", "L0.e0.d", 0),
            lin("mtp_layers.0.experts.0.gate_up", -1, "gate_up", [256, 256], "fq6", "M0.in", 0),
            lin("mtp_layers.0.experts.0.down", -1, "down", [256, 256], "fq6", "M0.e0.d", 0),
        ];
        generate_custom_checkpoint(d, 1, 2, Some(Some(128)), &signs, &linears, &[]);
        let view = CheckpointView::select(d, CoreView::Original)?;

        let mtp0 = plan_routed_layer_staging(&view, "mtp_layers.0", 1, 0, false, false, ExpertTileOrder::InputMajor)?;
        verify_fitq2_layer_identity(V41Exl3Layer::Dspark(0), &mtp0, Some(&view))?;

        let bb0 = plan_routed_layer_staging(&view, "layers.0", 1, 0, false, false, ExpertTileOrder::InputMajor)?;
        let bb_err = verify_fitq2_layer_identity(V41Exl3Layer::Backbone(0), &bb0, Some(&view)).unwrap_err();
        assert!(format!("{bb_err:#}").contains("declares layer -1"), "{bb_err:#}");
        Ok(())
    }
}
