//! FITQ 2.0 Spark-to-RTX expert export & zero-custom-kernel async DMA repack (`#1520` Step 3).
//!
//! - Spark side: [`Fitq2SparkExportSpec`] computes exact `(buffer_name, offset, bytes)` extents
//!   for every expert `0..E` in a Spark FITQ 2.0 `Slots` + `InputMajor` `Exl3Weights` layer,
//!   feeding `service/pull_export.rs`'s `PerExpert` layout cleanly.
//! - Card side: [`Fitq2RepackPlan`] translates `world` Spark shares concatenated in a `#1518`
//!   pull staging slot into exact 1D (`copy_d2d_async`) and 2D (`copy_d2d_2d_async`) copies into
//!   the target RTX layer's fixed weight-arena slot (`dst_bundle`) and expert-indexed rotation
//!   rows (`gate_suh`, `up_suh`, `down_svh`, `intermediate_rotations`).
//! - Pure-CPU [`Fitq2RepackPlan::execute_cpu`] provides a 100% bit-exact oracle verifiable
//!   against `stage_routed_layer(..., HostArenaSink)` on real multi-code FITQ 2.0 fixtures.

use super::epoch::SlotBundle;
use super::policy::ExpertCodePair;
use crate::shared::experts::exl3::Exl3Weights;
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_io::formats::{
    exl3_storage::fitq_srow_header_bytes,
    fitq2::{fitq2_marker_tile_bytes, is_packed_fitq2_marker},
};
use cuteafd_loader_placement::{
    formats::fitq2::{ExpertTileOrder, Fitq2RoutedAbi},
    V41Exl3Layer, V41Exl3Residency,
};
use std::collections::BTreeMap;
use std::ffi::c_void;

/// One contiguous slice inside a named FITQ 2.0 arena buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2BufferExtent {
    pub buffer_name: String,
    pub offset: usize,
    pub bytes: usize,
}

/// Complete ordered Spark-side export specification for one expert on one Spark rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2ExpertExportSpec {
    pub expert_id: usize,
    pub fc1_marker: u32,
    pub fc2_marker: u32,
    pub total_bytes: usize,
    pub extents: Vec<Fitq2BufferExtent>,
}

/// Complete Spark-side export specification for one FITQ 2.0 backbone layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2SparkLayerExportSpec {
    pub layer_id: u32,
    pub world: usize,
    pub rank: usize,
    /// Number of expert-parallel groups (`1` for pure TP; e.g. `2` for `EP2 x TP2` on 4 Sparks).
    pub ep_groups: usize,
    /// Expert-parallel group index (`0..ep_groups`).
    pub ep_rank: usize,
    /// Total global experts across all EP groups (sum of `fitq_ep_group_size` across `0..ep_groups`).
    pub total_experts: usize,
    pub hidden: usize,
    pub local_intermediate: usize,
    pub gated: bool,
    pub experts: Vec<Fitq2ExpertExportSpec>,
}

/// Exact Spark-side byte length of one expert share on `spark_world` ranks for geometry
/// `(hidden, global_intermediate, gated, fc1_marker, fc2_marker)`.
pub fn fitq2_spark_share_bytes(
    hidden: usize,
    global_intermediate: usize,
    spark_world: usize,
    gated: bool,
    codes: ExpertCodePair,
) -> Result<usize> {
    ensure!(
        spark_world > 0
            && hidden > 0
            && global_intermediate > 0
            && hidden % 16 == 0
            && global_intermediate % spark_world == 0,
        "invalid FITQ 2.0 share geometry (H={hidden}, I={global_intermediate}, world={spark_world})"
    );
    let local_i = global_intermediate / spark_world;
    ensure!(
        local_i % 16 == 0,
        "Spark local_intermediate {local_i} must be a multiple of 16"
    );
    let fc1_tbytes = fitq2_marker_tile_bytes(codes.fc1_marker)
        .with_context(|| format!("unknown FC1 FITQ 2.0 marker {}", codes.fc1_marker))?;
    let fc2_tbytes = fitq2_marker_tile_bytes(codes.fc2_marker)
        .with_context(|| format!("unknown FC2 FITQ 2.0 marker {}", codes.fc2_marker))?;
    let tiles_per_proj = (hidden / 16)
        .checked_mul(local_i / 16)
        .context("FITQ 2.0 tiles_per_proj overflow")?;
    let fc1_tiles = tiles_per_proj
        .checked_mul(fc1_tbytes)
        .context("FITQ 2.0 fc1_tiles overflow")?;
    let fc2_tiles = tiles_per_proj
        .checked_mul(fc2_tbytes)
        .context("FITQ 2.0 fc2_tiles overflow")?;
    let fc1_srow = local_i.checked_mul(4).context("fc1_srow overflow")?;
    let fc2_srow = hidden.checked_mul(4).context("fc2_srow overflow")?;
    let suh_svh = hidden.checked_mul(2).context("suh_svh overflow")?;
    let kinds_len = if gated { 3usize } else { 2usize };
    let inter_rot = kinds_len
        .checked_mul(local_i)
        .and_then(|v| v.checked_mul(2))
        .context("inter_rot overflow")?;

    let mut total = 0usize;
    let mut add = |n: usize| -> Result<()> {
        total = total.checked_add(n).context("FITQ 2.0 share bytes overflow")?;
        Ok(())
    };
    if gated {
        add(fc1_tiles)?; // 1. gate tiles
    }
    add(fc1_tiles)?; // 2. up tiles
    add(fc2_tiles)?; // 3. down tiles
    if gated {
        add(fc1_srow)?; // 4. gate srow
    }
    add(fc1_srow)?; // 5. up srow
    add(fc2_srow)?; // 6. down srow
    if gated {
        add(suh_svh)?; // 7. gate_suh
    }
    add(suh_svh)?; // 8. up_suh
    add(suh_svh)?; // 9. down_svh
    add(inter_rot)?; // 10. intermediate_rotations
    Ok(total)
}

/// Exact total pull staging bytes (`spark_world * share_bytes`) for one expert across all Sparks.
pub fn fitq2_total_pull_bytes(
    hidden: usize,
    global_intermediate: usize,
    spark_world: usize,
    gated: bool,
    codes: ExpertCodePair,
) -> Result<usize> {
    let share = fitq2_spark_share_bytes(hidden, global_intermediate, spark_world, gated, codes)?;
    share
        .checked_mul(spark_world)
        .context("FITQ 2.0 total pull bytes overflow")
}

/// Derive `hidden` from a FITQ 2.0 `Slots` [`V41Exl3Residency`] (`up_suh.bytes / (2 * experts)`).
pub fn fitq2_residency_hidden(layout: &V41Exl3Residency) -> Result<usize> {
    let up_suh = layout
        .buffers
        .iter()
        .find(|b| b.name == "up_suh")
        .context("FITQ 2.0 residency missing up_suh")?;
    let denom = layout
        .experts
        .checked_mul(2)
        .filter(|&d| d > 0)
        .context("invalid FITQ 2.0 expert count")?;
    ensure!(
        up_suh.bytes % denom == 0 && up_suh.bytes > 0,
        "FITQ 2.0 up_suh size {} does not divide 2 * experts ({denom})",
        up_suh.bytes
    );
    Ok(up_suh.bytes / denom)
}

/// Pure-CPU builder for a Spark FITQ 2.0 `Slots` + `InputMajor` layer's per-expert export extents.
///
/// Export order per expert (identical across every Spark rank):
/// 1. `gate` tiles (if gated)
/// 2. `up` tiles
/// 3. `down` tiles
/// 4. `gate_srow` (if gated)
/// 5. `up_srow`
/// 6. `down_srow` (replicated on all Spark ranks)
/// 7. `gate_suh` (if gated, replicated)
/// 8. `up_suh` (replicated)
/// 9. `down_svh` (replicated)
/// 10. `intermediate_rotations` (`kinds_len` rows of `local_I` F16 elements)
pub fn build_fitq2_spark_export_spec(
    layout: &V41Exl3Residency,
    tile_order: ExpertTileOrder,
) -> Result<Fitq2SparkLayerExportSpec> {
    ensure!(
        tile_order == ExpertTileOrder::InputMajor,
        "FITQ 2.0 online expert export requires InputMajor tile order, got {tile_order:?}"
    );
    ensure!(
        layout.fitq2_abi == Fitq2RoutedAbi::Slots && !layout.partial_residency,
        "FITQ 2.0 Spark export requires full-expert Slots ABI residency"
    );
    let V41Exl3Layer::Backbone(layer_id) = layout.layer else {
        bail!("FITQ 2.0 Spark export supports backbone layers only, got {:?}", layout.layer);
    };
    let e = layout.experts;
    let ep_groups = layout.ep_groups.max(1);
    let ep_rank = layout.ep_rank;
    ensure!(
        ep_rank < ep_groups,
        "FITQ 2.0 Spark layer {layer_id} invalid ep_rank {ep_rank} for ep_groups {ep_groups}"
    );
    let total_experts = if layout.total_experts > 0 {
        layout.total_experts
    } else {
        e.checked_mul(ep_groups)
            .context("FITQ 2.0 Spark total_experts overflow")?
    };
    let expected_group_size =
        cuteafd_core::tp_units::fitq_ep_group_size(total_experts, ep_groups, ep_rank).map_err(
            |err| {
                anyhow::anyhow!(
                    "FITQ 2.0 Spark layer {layer_id} invalid EP geometry \
                     (total_experts={total_experts}, ep_groups={ep_groups}, ep_rank={ep_rank}): {err}"
                )
            },
        )?;
    ensure!(
        e == expected_group_size,
        "FITQ 2.0 Spark layer {layer_id} local experts {e} != expected EP group size \
         {expected_group_size} (total_experts={total_experts}, ep_groups={ep_groups}, ep_rank={ep_rank})"
    );
    let local_i = layout.intermediate;
    let hidden = fitq2_residency_hidden(layout)?;
    let gated = layout.buffers.iter().any(|b| b.name == "gate_suh");
    let kinds_len = if gated { 3usize } else { 2usize };
    let descriptor_bits = if e <= 512 { 9u32 } else { 10u32 };
    let local_mask = (1i32 << descriptor_bits) - 1;

    let desc_buf = layout
        .buffers
        .iter()
        .find(|b| b.name == "descriptor_map")
        .context("FITQ 2.0 Spark residency missing descriptor_map")?;
    ensure!(
        desc_buf.initial_words.len() == 3 * e,
        "FITQ 2.0 Spark layer {layer_id} descriptor_map initial_words len {} != {}",
        desc_buf.initial_words.len(),
        3 * e
    );
    let buf_bytes: BTreeMap<&str, usize> = layout
        .buffers
        .iter()
        .map(|b| (b.name.as_str(), b.bytes))
        .collect();
    let check_extent = |name: &str, offset: usize, bytes: usize| -> Result<Fitq2BufferExtent> {
        let cap = *buf_bytes
            .get(name)
            .with_context(|| format!("FITQ 2.0 Spark layer {layer_id} missing buffer {name}"))?;
        ensure!(
            offset.checked_add(bytes).is_some_and(|end| end <= cap),
            "FITQ 2.0 Spark layer {layer_id} extent {name}[{offset}..+{bytes}] exceeds buffer size {cap}"
        );
        Ok(Fitq2BufferExtent {
            buffer_name: name.to_owned(),
            offset,
            bytes,
        })
    };

    let mut experts = Vec::with_capacity(e);
    for eid in 0..e {
        let up_word = desc_buf.initial_words[e + eid] as i32;
        let down_word = desc_buf.initial_words[2 * e + eid] as i32;
        ensure!(
            up_word >= 0 && down_word >= 0,
            "FITQ 2.0 Spark layer {layer_id} expert {eid} must be resident on Spark"
        );
        if gated {
            let gate_word = desc_buf.initial_words[eid] as i32;
            ensure!(
                gate_word == up_word,
                "FITQ 2.0 Spark layer {layer_id} expert {eid} gate/up descriptors differ"
            );
        }
        let fc1_tier = (up_word >> descriptor_bits) as usize;
        let fc1_local = (up_word & local_mask) as usize;
        let fc2_tier = (down_word >> descriptor_bits) as usize;
        let fc2_local = (down_word & local_mask) as usize;
        let fc1_marker = u32::try_from(*layout.tiers.get(fc1_tier).context("invalid fc1_tier")?)?;
        let fc2_marker = u32::try_from(*layout.tiers.get(fc2_tier).context("invalid fc2_tier")?)?;
        ensure!(
            is_packed_fitq2_marker(fc1_marker) && is_packed_fitq2_marker(fc2_marker),
            "FITQ 2.0 Spark layer {layer_id} unsupported markers ({fc1_marker}, {fc2_marker})"
        );

        let fc1_tbytes = fitq2_marker_tile_bytes(fc1_marker)
            .with_context(|| format!("unknown FITQ 2.0 FC1 marker {fc1_marker}"))?;
        let fc2_tbytes = fitq2_marker_tile_bytes(fc2_marker)
            .with_context(|| format!("unknown FITQ 2.0 FC2 marker {fc2_marker}"))?;
        let tiles_per_proj = (hidden / 16)
            .checked_mul(local_i / 16)
            .context("tiles_per_proj overflow")?;
        let fc1_tiles_bytes = tiles_per_proj * fc1_tbytes;
        let fc2_tiles_bytes = tiles_per_proj * fc2_tbytes;
        let gate_count = layout.projection_counts[fc1_tier][0];
        let hdr1 = fitq_srow_header_bytes(fc1_marker as usize);
        let hdr2 = fitq_srow_header_bytes(fc2_marker as usize);
        let w13_name = format!("tier{fc1_tier}_w13");
        let w2_name = format!("tier{fc2_tier}_w2");
        let w13_srow_name = format!("tier{fc1_tier}_w13_srow");
        let w2_srow_name = format!("tier{fc2_tier}_w2_srow");

        let mut extents = Vec::with_capacity(if gated { 10 } else { 7 });
        if gated {
            extents.push(check_extent(
                &w13_name,
                fc1_local * fc1_tiles_bytes,
                fc1_tiles_bytes,
            )?);
        }
        extents.push(check_extent(
            &w13_name,
            (gate_count + fc1_local) * fc1_tiles_bytes,
            fc1_tiles_bytes,
        )?);
        extents.push(check_extent(
            &w2_name,
            fc2_local * fc2_tiles_bytes,
            fc2_tiles_bytes,
        )?);
        if gated {
            extents.push(check_extent(
                &w13_srow_name,
                hdr1 + fc1_local * local_i * 4,
                local_i * 4,
            )?);
        }
        extents.push(check_extent(
            &w13_srow_name,
            hdr1 + (gate_count + fc1_local) * local_i * 4,
            local_i * 4,
        )?);
        extents.push(check_extent(
            &w2_srow_name,
            hdr2 + fc2_local * hidden * 4,
            hidden * 4,
        )?);
        if gated {
            extents.push(check_extent("gate_suh", eid * hidden * 2, hidden * 2)?);
        }
        extents.push(check_extent("up_suh", eid * hidden * 2, hidden * 2)?);
        extents.push(check_extent("down_svh", eid * hidden * 2, hidden * 2)?);
        let inter_bytes = kinds_len * local_i * 2;
        extents.push(check_extent(
            "intermediate_rotations",
            eid * inter_bytes,
            inter_bytes,
        )?);

        let total_bytes: usize = extents.iter().map(|ex| ex.bytes).sum();
        let expected_bytes = fitq2_spark_share_bytes(
            hidden,
            local_i * layout.world,
            layout.world,
            gated,
            ExpertCodePair {
                fc1_marker,
                fc2_marker,
            },
        )?;
        ensure!(
            total_bytes == expected_bytes,
            "FITQ 2.0 Spark layer {layer_id} expert {eid} extent sum {total_bytes} != expected {expected_bytes}"
        );
        let expert_id = cuteafd_core::tp_units::fitq_ep_global_expert(
            total_experts,
            ep_groups,
            ep_rank,
            eid,
        )
        .map_err(|err| {
            anyhow::anyhow!(
                "FITQ 2.0 Spark layer {layer_id} invalid EP global expert mapping \
                 (total_experts={total_experts}, ep_groups={ep_groups}, ep_rank={ep_rank}, local={eid}): {err}"
            )
        })?;
        experts.push(Fitq2ExpertExportSpec {
            expert_id,
            fc1_marker,
            fc2_marker,
            total_bytes,
            extents,
        });
    }

    Ok(Fitq2SparkLayerExportSpec {
        layer_id: u32::try_from(layer_id)?,
        world: layout.world,
        rank: layout.rank,
        ep_groups,
        ep_rank,
        total_experts,
        hidden,
        local_intermediate: local_i,
        gated,
        experts,
    })
}

/// Bind a Spark `Exl3Weights` backbone FITQ 2.0 layer into a `pull_export::Layer` with exact
/// device-buffer extents. Returns `Ok(None)` for non-FITQ2, non-Slots, or non-InputMajor weights.
pub(crate) fn spark_export_layer_for_exl3(
    weight: &Exl3Weights<'_>,
) -> Result<Option<crate::shared::experts::service::pull_export::Layer>> {
    let Some(tile_order) = weight.fitq2_tile_order() else {
        return Ok(None);
    };
    if tile_order != ExpertTileOrder::InputMajor
        || weight.layout.fitq2_abi != Fitq2RoutedAbi::Slots
        || weight.layout.partial_residency
        || !matches!(weight.layout.layer, V41Exl3Layer::Backbone(_))
    {
        return Ok(None);
    }
    let spec = build_fitq2_spark_export_spec(&weight.layout, tile_order)?;
    let mut experts = vec![Vec::new(); spec.total_experts];
    for exp in &spec.experts {
        let mut slices = Vec::with_capacity(exp.extents.len());
        for ext in &exp.extents {
            let buffer = weight.buffer(&ext.buffer_name)?;
            ensure!(
                ext.offset
                    .checked_add(ext.bytes)
                    .is_some_and(|end| end <= buffer.bytes),
                "Spark FITQ 2.0 export slice {}[{}..+{}] exceeds device buffer {}",
                ext.buffer_name,
                ext.offset,
                ext.bytes,
                buffer.bytes
            );
            slices.push((buffer, ext.offset, ext.bytes));
        }
        let slot = experts.get_mut(exp.expert_id).with_context(|| {
            format!(
                "Spark FITQ 2.0 export global expert {} outside total_experts {}",
                exp.expert_id, spec.total_experts
            )
        })?;
        ensure!(
            slot.is_empty(),
            "Spark FITQ 2.0 export duplicate global expert {} in layer {}",
            exp.expert_id,
            spec.layer_id
        );
        *slot = slices;
    }
    Ok(Some(
        crate::shared::experts::service::pull_export::Layer::per_expert(spec.layer_id, experts),
    ))
}

/// Immutable fixed device-buffer descriptors of one RTX TP1 partial FITQ 2.0 layer.
#[derive(Debug, Clone)]
pub struct Fitq2LayerDeviceTarget {
    pub layer_id: usize,
    pub hidden: usize,
    pub global_intermediate: usize,
    pub experts: usize,
    pub gated: bool,
    pub tile_order: ExpertTileOrder,
    pub tiers: Vec<usize>,
    pub projection_counts: Vec<[usize; 3]>,
    pub descriptor_map: CuteafdDeviceBuffer,
    pub gate_suh: Option<CuteafdDeviceBuffer>,
    pub up_suh: CuteafdDeviceBuffer,
    pub down_svh: CuteafdDeviceBuffer,
    pub intermediate_rotations: CuteafdDeviceBuffer,
    pub tier_w13: Vec<CuteafdDeviceBuffer>,
    pub tier_w2: Vec<CuteafdDeviceBuffer>,
    pub tier_w13_srow: Vec<CuteafdDeviceBuffer>,
    pub tier_w2_srow: Vec<CuteafdDeviceBuffer>,
}

impl Fitq2LayerDeviceTarget {
    /// Extract fixed device pointers from an RTX TP1 FITQ 2.0 [`Exl3Weights`].
    pub fn from_rtx_weights(weight: &Exl3Weights<'_>) -> Result<Self> {
        let tile_order = weight
            .fitq2_tile_order()
            .context("Fitq2LayerDeviceTarget requires FITQ 2.0 Exl3Weights")?;
        ensure!(
            tile_order == ExpertTileOrder::InputMajor
                && weight.layout.fitq2_abi == Fitq2RoutedAbi::Slots
                && weight.layout.world == 1
                && weight.layout.rank == 0,
            "FITQ 2.0 online swap target requires TP1 Slots InputMajor RTX weights"
        );
        let V41Exl3Layer::Backbone(layer_id) = weight.layout.layer else {
            bail!("FITQ 2.0 online swap target must be a backbone layer");
        };
        let hidden = fitq2_residency_hidden(&weight.layout)?;
        let gated = weight.buffer("gate_suh").is_ok();
        let num_tiers = weight.layout.tiers.len();
        let mut tier_w13 = Vec::with_capacity(num_tiers);
        let mut tier_w2 = Vec::with_capacity(num_tiers);
        let mut tier_w13_srow = Vec::with_capacity(num_tiers);
        let mut tier_w2_srow = Vec::with_capacity(num_tiers);
        for t in 0..num_tiers {
            tier_w13.push(weight.buffer(&format!("tier{t}_w13"))?);
            tier_w2.push(weight.buffer(&format!("tier{t}_w2"))?);
            tier_w13_srow.push(weight.buffer(&format!("tier{t}_w13_srow"))?);
            tier_w2_srow.push(weight.buffer(&format!("tier{t}_w2_srow"))?);
        }
        Ok(Self {
            layer_id,
            hidden,
            global_intermediate: weight.layout.intermediate,
            experts: weight.layout.experts,
            gated,
            tile_order,
            tiers: weight.layout.tiers.clone(),
            projection_counts: weight.layout.projection_counts.clone(),
            descriptor_map: weight.buffer("descriptor_map")?,
            gate_suh: if gated {
                Some(weight.buffer("gate_suh")?)
            } else {
                None
            },
            up_suh: weight.buffer("up_suh")?,
            down_svh: weight.buffer("down_svh")?,
            intermediate_rotations: weight.buffer("intermediate_rotations")?,
            tier_w13,
            tier_w2,
            tier_w13_srow,
            tier_w2_srow,
        })
    }

    pub fn geometry(&self) -> Fitq2TargetGeometry {
        Fitq2TargetGeometry {
            layer_id: self.layer_id,
            hidden: self.hidden,
            global_intermediate: self.global_intermediate,
            experts: self.experts,
            gated: self.gated,
            tile_order: self.tile_order,
            tiers: self.tiers.clone(),
            projection_counts: self.projection_counts.clone(),
        }
    }

    fn resolve_buffer(&self, target: &Fitq2TargetBuffer) -> Result<CuteafdDeviceBuffer> {
        Ok(match *target {
            Fitq2TargetBuffer::TierW13(t) => *self.tier_w13.get(t).context("missing tier_w13")?,
            Fitq2TargetBuffer::TierW2(t) => *self.tier_w2.get(t).context("missing tier_w2")?,
            Fitq2TargetBuffer::TierW13Srow(t) => {
                *self.tier_w13_srow.get(t).context("missing tier_w13_srow")?
            }
            Fitq2TargetBuffer::TierW2Srow(t) => {
                *self.tier_w2_srow.get(t).context("missing tier_w2_srow")?
            }
            Fitq2TargetBuffer::GateSuh => self.gate_suh.context("missing gate_suh")?,
            Fitq2TargetBuffer::UpSuh => self.up_suh,
            Fitq2TargetBuffer::DownSvh => self.down_svh,
            Fitq2TargetBuffer::IntermediateRotations => self.intermediate_rotations,
        })
    }
}

/// Pure-CPU geometry subset of [`Fitq2LayerDeviceTarget`] for planning & pure-CPU verification.
#[derive(Debug, Clone)]
pub struct Fitq2TargetGeometry {
    pub layer_id: usize,
    pub hidden: usize,
    pub global_intermediate: usize,
    pub experts: usize,
    pub gated: bool,
    pub tile_order: ExpertTileOrder,
    pub tiers: Vec<usize>,
    pub projection_counts: Vec<[usize; 3]>,
}

/// Destination buffer selector inside one RTX FITQ 2.0 layer arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fitq2TargetBuffer {
    TierW13(usize),
    TierW2(usize),
    TierW13Srow(usize),
    TierW2Srow(usize),
    GateSuh,
    UpSuh,
    DownSvh,
    IntermediateRotations,
}

impl Fitq2TargetBuffer {
    pub fn arena_name(self) -> String {
        match self {
            Self::TierW13(t) => format!("tier{t}_w13"),
            Self::TierW2(t) => format!("tier{t}_w2"),
            Self::TierW13Srow(t) => format!("tier{t}_w13_srow"),
            Self::TierW2Srow(t) => format!("tier{t}_w2_srow"),
            Self::GateSuh => "gate_suh".into(),
            Self::UpSuh => "up_suh".into(),
            Self::DownSvh => "down_svh".into(),
            Self::IntermediateRotations => "intermediate_rotations".into(),
        }
    }
}

/// One hardware-DMA repack copy from the concatenated `#1518` pull staging slot to the RTX arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepackCopyOp {
    Copy1D {
        src_offset: usize,
        dst_buffer: Fitq2TargetBuffer,
        dst_offset: usize,
        bytes: usize,
    },
    Copy2D {
        src_offset: usize,
        src_pitch: usize,
        dst_buffer: Fitq2TargetBuffer,
        dst_offset: usize,
        dst_pitch: usize,
        width_bytes: usize,
        height: usize,
    },
}

/// Complete deterministic `TP-Spark -> TP-RTX` FITQ 2.0 repack plan for one expert promotion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2RepackPlan {
    pub layer_id: usize,
    pub expert_id: usize,
    pub spark_world: usize,
    pub total_pull_bytes: usize,
    pub ops: Vec<RepackCopyOp>,
}

impl Fitq2RepackPlan {
    /// Plan the exact 1D/2D DMA copy sequence reassembling `spark_world` concatenated Spark shares
    /// (in rank order `0..spark_world`, as delivered by `#1518` `PullTransport::request`) directly
    /// into RTX TP1 slot `dst_bundle` and expert rotation row `expert_id`.
    pub fn build(
        target: &Fitq2TargetGeometry,
        spark_world: usize,
        expert_id: usize,
        codes: ExpertCodePair,
        dst_bundle: SlotBundle,
        share_bytes_per_rank: &[usize],
    ) -> Result<Self> {
        ensure!(
            target.tile_order == ExpertTileOrder::InputMajor,
            "FITQ 2.0 online repack requires InputMajor tile order, got {:?}",
            target.tile_order
        );
        ensure!(
            spark_world > 0
                && share_bytes_per_rank.len() == spark_world
                && expert_id < target.experts
                && target.global_intermediate % spark_world == 0,
            "invalid FITQ 2.0 repack geometry (world={spark_world}, expert={expert_id}/{}, I={})",
            target.experts,
            target.global_intermediate
        );
        let h = target.hidden;
        let global_i = target.global_intermediate;
        let local_i = global_i / spark_world;
        ensure!(
            h % 16 == 0 && local_i % 16 == 0,
            "FITQ 2.0 repack dimensions must be multiples of 16 (H={h}, local_I={local_i})"
        );
        let expected_fc1 = *target
            .tiers
            .get(dst_bundle.fc1_tier)
            .context("invalid dst_bundle fc1_tier")?;
        let expected_fc2 = *target
            .tiers
            .get(dst_bundle.fc2_tier)
            .context("invalid dst_bundle fc2_tier")?;
        ensure!(
            expected_fc1 == codes.fc1_marker as usize && expected_fc2 == codes.fc2_marker as usize,
            "dst_bundle tiers ({expected_fc1}, {expected_fc2}) disagree with expert codes {codes:?}"
        );
        let gate_count = target.projection_counts[dst_bundle.fc1_tier][0];
        let up_count = target.projection_counts[dst_bundle.fc1_tier][1];
        let down_count = target.projection_counts[dst_bundle.fc2_tier][2];
        ensure!(
            dst_bundle.fc1_local < up_count
                && (!target.gated || dst_bundle.fc1_local < gate_count)
                && dst_bundle.fc2_local < down_count,
            "dst_bundle {dst_bundle:?} out of tier bounds [{gate_count}, {up_count}, {down_count}]"
        );

        let expected_share =
            fitq2_spark_share_bytes(h, global_i, spark_world, target.gated, codes)?;
        for (rank, &bytes) in share_bytes_per_rank.iter().enumerate() {
            ensure!(
                bytes == expected_share,
                "Spark rank {rank} share bytes {bytes} != expected {expected_share}"
            );
        }

        let fc1_tbytes = fitq2_marker_tile_bytes(codes.fc1_marker)
            .with_context(|| format!("unknown FITQ 2.0 FC1 marker {}", codes.fc1_marker))?;
        let fc2_tbytes = fitq2_marker_tile_bytes(codes.fc2_marker)
            .with_context(|| format!("unknown FITQ 2.0 FC2 marker {}", codes.fc2_marker))?;
        let h_tiles = h / 16;
        let global_i_tiles = global_i / 16;
        let local_i_tiles = local_i / 16;

        let fc1_local_row_bytes = local_i_tiles * fc1_tbytes;
        let fc1_global_row_bytes = global_i_tiles * fc1_tbytes;
        let fc1_local_tiles = h_tiles * fc1_local_row_bytes;
        let fc1_global_tiles = h_tiles * fc1_global_row_bytes;

        let fc2_local_tiles = local_i_tiles * h_tiles * fc2_tbytes;
        let fc2_global_tiles = global_i_tiles * h_tiles * fc2_tbytes;

        let fc1_local_srow = local_i * 4;
        let fc1_global_srow = global_i * 4;
        let fc2_srow = h * 4;
        let suh_svh = h * 2;
        let kinds_len = if target.gated { 3usize } else { 2usize };
        let inter_local_row = local_i * 2;
        let inter_global_row = global_i * 2;
        let inter_local_total = kinds_len * inter_local_row;
        let inter_global_total = kinds_len * inter_global_row;

        let hdr1 = fitq_srow_header_bytes(codes.fc1_marker as usize);
        let hdr2 = fitq_srow_header_bytes(codes.fc2_marker as usize);

        let mut ops = Vec::with_capacity(spark_world * 6 + 4);
        for rank in 0..spark_world {
            let mut src = rank * expected_share;
            // 1. gate tiles (if gated): 2D slice [H/16, local_I/16] into [H/16, global_I/16]
            if target.gated {
                ops.push(RepackCopyOp::Copy2D {
                    src_offset: src,
                    src_pitch: fc1_local_row_bytes,
                    dst_buffer: Fitq2TargetBuffer::TierW13(dst_bundle.fc1_tier),
                    dst_offset: dst_bundle.fc1_local * fc1_global_tiles + rank * fc1_local_row_bytes,
                    dst_pitch: fc1_global_row_bytes,
                    width_bytes: fc1_local_row_bytes,
                    height: h_tiles,
                });
                src += fc1_local_tiles;
            }
            // 2. up tiles: 2D slice [H/16, local_I/16] into [H/16, global_I/16]
            ops.push(RepackCopyOp::Copy2D {
                src_offset: src,
                src_pitch: fc1_local_row_bytes,
                dst_buffer: Fitq2TargetBuffer::TierW13(dst_bundle.fc1_tier),
                dst_offset: (gate_count + dst_bundle.fc1_local) * fc1_global_tiles
                    + rank * fc1_local_row_bytes,
                dst_pitch: fc1_global_row_bytes,
                width_bytes: fc1_local_row_bytes,
                height: h_tiles,
            });
            src += fc1_local_tiles;

            // 3. down tiles: contiguous along k_tile = I/16 -> single 1D copy per rank!
            ops.push(RepackCopyOp::Copy1D {
                src_offset: src,
                dst_buffer: Fitq2TargetBuffer::TierW2(dst_bundle.fc2_tier),
                dst_offset: dst_bundle.fc2_local * fc2_global_tiles + rank * fc2_local_tiles,
                bytes: fc2_local_tiles,
            });
            src += fc2_local_tiles;

            // 4. gate_srow (if gated): sharded along I
            if target.gated {
                ops.push(RepackCopyOp::Copy1D {
                    src_offset: src,
                    dst_buffer: Fitq2TargetBuffer::TierW13Srow(dst_bundle.fc1_tier),
                    dst_offset: hdr1 + dst_bundle.fc1_local * fc1_global_srow + rank * fc1_local_srow,
                    bytes: fc1_local_srow,
                });
                src += fc1_local_srow;
            }
            // 5. up_srow: sharded along I
            ops.push(RepackCopyOp::Copy1D {
                src_offset: src,
                dst_buffer: Fitq2TargetBuffer::TierW13Srow(dst_bundle.fc1_tier),
                dst_offset: hdr1
                    + (gate_count + dst_bundle.fc1_local) * fc1_global_srow
                    + rank * fc1_local_srow,
                bytes: fc1_local_srow,
            });
            src += fc1_local_srow;

            // 6. down_srow: replicated across ranks -> copy once from rank 0
            if rank == 0 {
                ops.push(RepackCopyOp::Copy1D {
                    src_offset: src,
                    dst_buffer: Fitq2TargetBuffer::TierW2Srow(dst_bundle.fc2_tier),
                    dst_offset: hdr2 + dst_bundle.fc2_local * fc2_srow,
                    bytes: fc2_srow,
                });
            }
            src += fc2_srow;

            // 7. gate_suh (if gated): replicated -> copy once from rank 0
            if target.gated {
                if rank == 0 {
                    ops.push(RepackCopyOp::Copy1D {
                        src_offset: src,
                        dst_buffer: Fitq2TargetBuffer::GateSuh,
                        dst_offset: expert_id * suh_svh,
                        bytes: suh_svh,
                    });
                }
                src += suh_svh;
            }
            // 8. up_suh: replicated -> copy once from rank 0
            if rank == 0 {
                ops.push(RepackCopyOp::Copy1D {
                    src_offset: src,
                    dst_buffer: Fitq2TargetBuffer::UpSuh,
                    dst_offset: expert_id * suh_svh,
                    bytes: suh_svh,
                });
            }
            src += suh_svh;

            // 9. down_svh: replicated -> copy once from rank 0
            if rank == 0 {
                ops.push(RepackCopyOp::Copy1D {
                    src_offset: src,
                    dst_buffer: Fitq2TargetBuffer::DownSvh,
                    dst_offset: expert_id * suh_svh,
                    bytes: suh_svh,
                });
            }
            src += suh_svh;

            // 10. intermediate_rotations: [kinds_len, local_I] F16 into [kinds_len, global_I]
            ops.push(RepackCopyOp::Copy2D {
                src_offset: src,
                src_pitch: inter_local_row,
                dst_buffer: Fitq2TargetBuffer::IntermediateRotations,
                dst_offset: expert_id * inter_global_total + rank * inter_local_row,
                dst_pitch: inter_global_row,
                width_bytes: inter_local_row,
                height: kinds_len,
            });
            src += inter_local_total;
            ensure!(
                src == (rank + 1) * expected_share,
                "FITQ 2.0 repack share offset accounting mismatch at rank {rank}"
            );
        }

        Ok(Self {
            layer_id: target.layer_id,
            expert_id,
            spark_world,
            total_pull_bytes: spark_world * expected_share,
            ops,
        })
    }

    /// Execute this repack plan purely in host memory (bit-exact oracle for unit tests).
    pub fn execute_cpu(
        &self,
        pull_slot: &[u8],
        dst_buffers: &mut BTreeMap<String, Vec<u8>>,
    ) -> Result<()> {
        ensure!(
            pull_slot.len() >= self.total_pull_bytes,
            "pull slot {} < required {}",
            pull_slot.len(),
            self.total_pull_bytes
        );
        for op in &self.ops {
            match *op {
                RepackCopyOp::Copy1D {
                    src_offset,
                    dst_buffer,
                    dst_offset,
                    bytes,
                } => {
                    let name = dst_buffer.arena_name();
                    let dst = dst_buffers
                        .get_mut(&name)
                        .with_context(|| format!("missing destination buffer {name}"))?;
                    ensure!(
                        src_offset + bytes <= pull_slot.len() && dst_offset + bytes <= dst.len(),
                        "Copy1D bounds error on {name}"
                    );
                    dst[dst_offset..dst_offset + bytes]
                        .copy_from_slice(&pull_slot[src_offset..src_offset + bytes]);
                }
                RepackCopyOp::Copy2D {
                    src_offset,
                    src_pitch,
                    dst_buffer,
                    dst_offset,
                    dst_pitch,
                    width_bytes,
                    height,
                } => {
                    let name = dst_buffer.arena_name();
                    let dst = dst_buffers
                        .get_mut(&name)
                        .with_context(|| format!("missing destination buffer {name}"))?;
                    ensure!(
                        width_bytes <= src_pitch && width_bytes <= dst_pitch,
                        "Copy2D pitch error on {name}"
                    );
                    for row in 0..height {
                        let s = src_offset + row * src_pitch;
                        let d = dst_offset + row * dst_pitch;
                        ensure!(
                            s + width_bytes <= pull_slot.len() && d + width_bytes <= dst.len(),
                            "Copy2D row {row} bounds error on {name}"
                        );
                        dst[d..d + width_bytes].copy_from_slice(&pull_slot[s..s + width_bytes]);
                    }
                }
            }
        }
        Ok(())
    }

    /// Enqueue this repack plan asynchronously on `repack_stream` using hardware DMA
    /// (`copy_d2d_async` + `copy_d2d_2d_async`, zero custom CUDA kernels).
    ///
    /// # Safety
    /// `pull_slot` holds `self.total_pull_bytes` of completed RDMA shares on the same GPU as
    /// `target`; `pull_slot` and `target` remain live and unaliased on `stream` until the
    /// caller's repack completion event queries ready.
    pub unsafe fn enqueue_gpu(
        &self,
        library: &NativeLibrary,
        pull_slot: CuteafdDeviceBuffer,
        target: &Fitq2LayerDeviceTarget,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            pull_slot.bytes >= self.total_pull_bytes,
            "pull slot device buffer {} < required {}",
            pull_slot.bytes,
            self.total_pull_bytes
        );
        for op in &self.ops {
            match *op {
                RepackCopyOp::Copy1D {
                    src_offset,
                    dst_buffer,
                    dst_offset,
                    bytes,
                } => {
                    let dst_base = target.resolve_buffer(&dst_buffer)?;
                    ensure!(
                        src_offset.checked_add(bytes).is_some_and(|e| e <= pull_slot.bytes)
                            && dst_offset.checked_add(bytes).is_some_and(|e| e <= dst_base.bytes),
                        "GPU Copy1D bounds error on {}",
                        dst_buffer.arena_name()
                    );
                    // SAFETY: checked subranges of live device buffers on `stream`.
                    unsafe {
                        let src = CuteafdDeviceBuffer {
                            ptr: pull_slot.ptr.cast::<u8>().add(src_offset).cast(),
                            bytes,
                            ..pull_slot
                        };
                        let dst = CuteafdDeviceBuffer {
                            ptr: dst_base.ptr.cast::<u8>().add(dst_offset).cast(),
                            bytes,
                            ..dst_base
                        };
                        library.copy_d2d_async(dst, src, bytes, stream)?;
                    }
                }
                RepackCopyOp::Copy2D {
                    src_offset,
                    src_pitch,
                    dst_buffer,
                    dst_offset,
                    dst_pitch,
                    width_bytes,
                    height,
                } => {
                    let dst_base = target.resolve_buffer(&dst_buffer)?;
                    let src_span = height
                        .saturating_sub(1)
                        .checked_mul(src_pitch)
                        .and_then(|v| v.checked_add(width_bytes))
                        .context("GPU Copy2D src span overflow")?;
                    let dst_span = height
                        .saturating_sub(1)
                        .checked_mul(dst_pitch)
                        .and_then(|v| v.checked_add(width_bytes))
                        .context("GPU Copy2D dst span overflow")?;
                    ensure!(
                        src_offset.checked_add(src_span).is_some_and(|e| e <= pull_slot.bytes)
                            && dst_offset.checked_add(dst_span).is_some_and(|e| e <= dst_base.bytes),
                        "GPU Copy2D bounds error on {}",
                        dst_buffer.arena_name()
                    );
                    // SAFETY: checked 2D subranges of live device buffers on `stream`.
                    unsafe {
                        let src = CuteafdDeviceBuffer {
                            ptr: pull_slot.ptr.cast::<u8>().add(src_offset).cast(),
                            bytes: pull_slot.bytes - src_offset,
                            ..pull_slot
                        };
                        let dst = CuteafdDeviceBuffer {
                            ptr: dst_base.ptr.cast::<u8>().add(dst_offset).cast(),
                            bytes: dst_base.bytes - dst_offset,
                            ..dst_base
                        };
                        library.copy_d2d_2d_async(
                            dst,
                            dst_pitch,
                            src,
                            src_pitch,
                            width_bytes,
                            height,
                            stream,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
}
