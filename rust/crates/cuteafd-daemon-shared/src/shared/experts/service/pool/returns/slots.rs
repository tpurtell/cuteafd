//! Slot lookup on the same packed weights used by Spark execution.
//! The seal describes the original payload. The bound layer's descriptors
//! identify the two occupied locals that would be vacated together.
use super::{super::Weights, ExpertCodePair, LoadedRank, Return, SlotBundle};
use crate::shared::experts::cache::{
    fitq2_residency_hidden, fitq2_spark_share_bytes_for_local_width,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_placement::{
    formats::fitq2::{ExpertTileOrder, Fitq2RoutedAbi, RoutedProjectionKind},
    V41Exl3Layer,
};
use std::ops::Range;

type Extent = (CuteafdDeviceBuffer, usize, usize);
type Projection = (usize, usize, Extent, Extent);

pub(super) struct Binding {
    pub(super) bundle: SlotBundle,
    pub(super) codes: ExpertCodePair,
}

impl LoadedRank<'_> {
    /// Resolve the physical bundle from the original sealed load. Callers
    /// cannot authorize any overwrite through this read-only check.
    pub(super) fn return_slot(&self, key: Return, extent: &Range<u64>) -> Result<Binding> {
        let rank = &self.verified;
        let layer = rank
            .resident
            .layers()
            .get(&key.layer)
            .context("unknown Spark return layer")?;
        let shares = rank
            .shares
            .get(&key.layer)
            .context("missing uniform Spark shares")?;
        let &(codes, bytes) = shares.get(key.victim).context("unknown Spark victim")?;
        let Weights::Exl3(weights) = &self.weights else {
            anyhow::bail!("missing Spark FITQ weights")
        };
        let weight = weights
            .iter()
            .find(|w| matches!(w.layout.layer, V41Exl3Layer::Backbone(id) if id == key.layer))
            .context("missing bound Spark return layer")?;
        let layout = &weight.layout;
        let descriptors = &layout
            .buffers
            .iter()
            .find(|b| b.name == "descriptor_map")
            .context("missing Spark slot descriptors")?
            .initial_words;
        let mask = layout
            .resident_bitset
            .as_deref()
            .context("expected partial Spark layer")?;
        let resident = |id: usize| {
            mask.get(id / 64)
                .is_some_and(|word| word & (1 << (id % 64)) != 0)
        };
        ensure!(
            layout.partial_residency
                && layout.fitq2_abi == Fitq2RoutedAbi::Slots
                && layout.rank == rank.rank
                && layout.world == rank.world
                && layout.ep_groups == 1
                && layout.ep_rank == 0
                && layout.total_experts == layout.experts
                && weight.fitq2_is_spark() == Some(true)
                && weight.fitq2_tile_order() == Some(ExpertTileOrder::InputMajor)
                && !layer.is_ragged()
                && layout.experts == shares.len()
                && descriptors.as_slice() == layer.descriptor_map()
                && mask == layer.resident().as_slice()
                && shares.get(key.promote) == Some(&(codes, bytes))
                && resident(key.promote)
                && !resident(key.victim)
                && *extent == (0..bytes)
                && bytes <= rank.writeback.stride,
            "incompatible Spark return pair"
        );

        let hidden = fitq2_residency_hidden(layout)?;
        let width = layout.intermediate;
        ensure!(
            u64::try_from(fitq2_spark_share_bytes_for_local_width(
                hidden, width, false, codes
            )?)? == bytes,
            "Spark slot width differs from sealed return"
        );
        let check_buffer = |name: &str, offset: usize, size: usize| -> Result<Extent> {
            let buf = weight.buffer(name)?;
            ensure!(
                buf.device_id == self.device.id
                    && !buf.ptr.is_null()
                    && size != 0
                    && offset.checked_add(size).is_some_and(|end| end <= buf.bytes),
                "Spark return exceeds bound {name}"
            );
            Ok((buf, offset, size))
        };

        let bits = if layout.experts <= 512 { 9 } else { 10 };
        let projection = |kind: RoutedProjectionKind, marker: u32| -> Result<Projection> {
            let row = kind.slot() * layout.experts;
            let word = descriptors[row + key.promote];
            ensure!(
                word >= 0 && descriptors[row + key.victim] == -1,
                "stale Spark return descriptor"
            );
            let tier = word as usize >> bits;
            let local = word as usize & ((1 << bits) - 1);
            let counts = layout
                .projection_counts
                .get(tier)
                .context("missing Spark slot tier")?;
            let sealed = layer
                .tiers()
                .get(tier)
                .context("missing sealed Spark tier")?;
            let source = layer
                .mount()
                .projections()
                .iter()
                .find(|p| p.kind == kind && p.expert == key.promote)
                .context("missing sealed Spark projection")?;
            let shape = if kind.is_down() {
                [hidden, width]
            } else {
                [width, hidden]
            };
            ensure!(
                *counts == [0, sealed.up_count, sealed.down_count]
                    && local < counts[kind.slot()]
                    && layout.tiers.get(tier) == Some(&(marker as usize))
                    && source.marker == marker
                    && source.local_shape == shape
                    && source.tier_index == tier
                    && source.tier_slot == local,
                "incompatible Spark {kind:?} slot or capacity"
            );
            let tiles = check_buffer(
                &source.tiles_buffer,
                source.tiles_offset,
                source.tiles_bytes,
            )?;
            let scales = check_buffer(
                &source.srow_buffer,
                source.srow_offset,
                source.row_scales_bytes,
            )?;
            Ok((tier, local, tiles, scales))
        };
        let (fc1_tier, fc1_local, up, up_scales) =
            projection(RoutedProjectionKind::Up, codes.fc1_marker)?;
        let (fc2_tier, fc2_local, down, down_scales) =
            projection(RoutedProjectionKind::Down, codes.fc2_marker)?;

        // The absolute IDs select both experts' rotations. Tiles and scales
        // instead follow each projection's own compacted tier and local.
        let rotation = |id: usize, name, row| -> Result<Extent> {
            let offset = id
                .checked_mul(row)
                .context("Spark rotation offset overflow")?;
            check_buffer(name, offset, row)
        };
        let signs = hidden.checked_mul(2).context("Spark sign row overflow")?;
        let intermediate = width
            .checked_mul(4)
            .context("Spark rotation row overflow")?;
        let rotations = |id| -> Result<[Extent; 3]> {
            Ok([
                rotation(id, "up_suh", signs)?,
                rotation(id, "down_svh", signs)?,
                rotation(id, "intermediate_rotations", intermediate)?,
            ])
        };
        rotations(key.victim)?;
        let [up_signs, down_signs, inter] = rotations(key.promote)?;
        let payload = [
            up,
            down,
            up_scales,
            down_scales,
            up_signs,
            down_signs,
            inter,
        ];
        let length = payload
            .iter()
            .try_fold(0usize, |n, &(_, _, bytes)| n.checked_add(bytes))
            .context("Spark export length overflow")?;
        ensure!(
            u64::try_from(length)? == bytes,
            "Spark export differs from sealed wire length"
        );
        Ok(Binding {
            bundle: SlotBundle {
                fc1_tier,
                fc1_local,
                fc2_tier,
                fc2_local,
            },
            codes,
        })
    }
}
