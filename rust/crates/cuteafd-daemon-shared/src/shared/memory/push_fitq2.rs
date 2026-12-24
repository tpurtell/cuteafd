//! Post-Done initialization for a dedicated routed FITQ rank in a shared group.
use super::{
    HostAllocation, Tag,
    device::Stream,
    weight_arena::{Coverage, DeliveredArena, ExpectedCoverage, ReadyArena},
};
use crate::shared::fitq2_staging::routed_initial_words;
use anyhow::{Context, Result, ensure};
use cuteafd_loader_io::formats::fitq2::{
    TileWordTransform, fitq2_marker_tile_bytes, stage_tile_words_into, tile_word_transform,
};
use cuteafd_loader_placement::{
    formats::fitq2::{RoutedLayerStaging, rank_arena_layout},
    push_load::builder::{Builder, Destination, Fitq2RoutedSigns},
    serving_capacity::WeightArenaLayout,
};
use std::path::Path;

// Whole tiles only. The extra tile preserves the source during each permutation.
const BLOCK: usize = 64 << 10;

pub struct RoutedPush<'a> {
    layers: &'a [&'a RoutedLayerStaging],
    layout: WeightArenaLayout,
    destination: Destination,
    signs: Fitq2RoutedSigns<'a>,
    pinned: usize,
}

impl<'a> RoutedPush<'a> {
    /// Caller supplies the validated, admitted layer selection in rank arena order.
    pub fn new(layers: &'a [&'a RoutedLayerStaging], group_rank: u32) -> Result<Self> {
        let layout = rank_arena_layout(0, "fitq2", layers)?;
        let destination = Destination {
            rank: group_rank,
            offset: 0,
            bytes: layout.bytes() as u64,
        };
        let signs = Fitq2RoutedSigns::plan(layers, destination)?;
        let mut pinned = signs.scratch_bytes();
        for layer in layers {
            routed_initial_words(layer, |name, words| {
                let bytes = words.len().checked_mul(4).context("descriptor overflow")?;
                let view = layout
                    .view(&format!("{}.{name}", layer.layer_prefix))
                    .context("missing descriptor")?;
                ensure!(bytes <= view.bytes(), "FITQ descriptor exceeds {name}");
                pinned = pinned.max(bytes);
                Ok(())
            })?;
            for p in &layer.projections {
                ensure!(
                    p.tile_bytes > 0
                        && p.tile_bytes <= BLOCK
                        && p.tiles_bytes > 0
                        && p.tiles_bytes % p.tile_bytes == 0
                        && fitq2_marker_tile_bytes(p.marker) == Some(p.tile_bytes)
                        && tile_word_transform(p.marker) == Some(p.word_transform.to_io()),
                    "invalid FITQ tile transform for {}",
                    p.record_name
                );
                if p.word_transform.to_io() != TileWordTransform::Planar {
                    pinned = pinned.max(block_bytes(p.tiles_bytes, p.tile_bytes) + p.tile_bytes);
                }
            }
        }
        Ok(Self {
            layers,
            layout,
            destination,
            signs,
            pinned,
        })
    }

    pub fn device_bytes(&self) -> usize {
        self.layout.bytes()
    }
    pub fn tail_bytes(&self) -> usize {
        self.signs.packed_bytes()
    }
    pub fn pinned_bytes(&self) -> usize {
        self.pinned
    }

    pub fn append(&self, builder: &mut Builder, snapshot: &Path) -> Result<()> {
        builder.fitq2_routed_matrices(snapshot, self.layers, self.destination)?;
        builder.fitq2_routed_signs(snapshot, &self.signs, self.destination.bytes)
    }

    fn offset(
        &self,
        layer: &RoutedLayerStaging,
        name: &str,
        at: usize,
        bytes: usize,
    ) -> Result<usize> {
        let view = self
            .layout
            .view(&format!("{}.{name}", layer.layer_prefix))
            .context("missing FITQ view")?;
        ensure!(
            at.checked_add(bytes).is_some_and(|end| end <= view.bytes()),
            "FITQ range exceeds {name}"
        );
        Ok(view.offset() + at)
    }

    fn check_pinned(&self, admitted_pinned: usize) -> Result<()> {
        ensure!(
            self.pinned <= admitted_pinned,
            "FITQ pinned scratch exceeds admission"
        );
        Ok(())
    }

    /// Check the actual completed footprint independently from the transport
    /// plan. No header, guard, descriptor, rotation or padding may arrive.
    fn verify_delivery(
        &self,
        expected: &ExpectedCoverage,
        device_bytes: usize,
        tail_bytes: usize,
    ) -> Result<()> {
        ensure!(
            device_bytes == self.device_bytes() && tail_bytes == self.tail_bytes(),
            "FITQ rank extent mismatch"
        );
        let mut covered = Coverage::default();
        for layer in self.layers {
            // Tier extents are independent of projection offsets in Builder.
            for tier in &layer.tiers {
                for (plane, tiles, scales) in [
                    ("w13", tier.w13_logical_bytes, tier.w13_srow_logical_bytes),
                    ("w2", tier.w2_logical_bytes, tier.w2_srow_logical_bytes),
                ] {
                    let name = format!("tier{}_{plane}", tier.tier_index);
                    for (view, start, end) in [
                        (name.clone(), 0, tiles),
                        (format!("{name}_srow"), tier.srow_header_bytes, scales),
                    ] {
                        let len = end.checked_sub(start).context("invalid FITQ tier extent")?;
                        if len > 0 {
                            let at = self.offset(layer, &view, start, len)?;
                            expected.record_disjoint(&mut covered, at as u64, len as u64)?;
                        }
                    }
                }
            }
        }
        expected.record_disjoint(
            &mut covered,
            self.destination.bytes,
            self.tail_bytes() as u64,
        )?;
        ensure!(
            expected.complete(&covered),
            "unexpected FITQ delivered bytes"
        );
        Ok(())
    }

    /// Consumes the provisional owner. The caller retains the ready arena
    /// privately until group Commit. No checkpoint reads or device scratch.
    pub fn initialize<'d>(
        &self,
        owner: DeliveredArena<'d>,
        admitted_pinned: usize,
    ) -> Result<ReadyArena<'d>> {
        self.check_pinned(admitted_pinned)?;
        self.verify_delivery(
            owner.footprint(),
            owner.region(0)?.bytes,
            owner.validation().len(),
        )?;
        owner.initialize(|arena| {
            let device = arena.device();
            let stream = Stream::new(device)?;
            let mut scratch = device.run(|| {
                HostAllocation::new(
                    device.library,
                    self.pinned,
                    Tag::staging("shared/fitq2-push"),
                )
            })?;
            let window = scratch.buffer;
            let upload = |at: usize, data: &[u8]| -> Result<()> {
                ensure!(
                    data.as_ptr() == window.ptr.cast::<u8>() && data.len() <= window.bytes,
                    "FITQ upload outside pinned scratch"
                );
                let dst = arena.buffer(at..at + data.len())?;
                device.run(|| device.library.copy_host_buffer_h2d(dst, window, data.len()))
            };
            // zero_padding drains before returning. This includes empty-tier
            // weights and scale guards, even the portion after a Q header.
            arena.zero_padding()?;
            let scratch = scratch.bytes_mut();
            self.signs
                .initialize(arena.validation(), scratch, |dst, data| {
                    upload(dst.offset as usize, data)
                })?;
            for layer in self.layers {
                routed_initial_words(layer, |name, words| {
                    let data = &mut scratch[..words.len() * 4];
                    for (out, word) in data.chunks_exact_mut(4).zip(words) {
                        out.copy_from_slice(&word.to_le_bytes());
                    }
                    upload(self.offset(layer, name, 0, data.len())?, data)
                })?;
                for p in &layer.projections {
                    if p.word_transform.to_io() == TileWordTransform::Planar {
                        continue;
                    }
                    // Both tile orders landed at their final tile positions.
                    // Only the words within a tile still need staging.
                    let at = self.offset(layer, &p.tiles_buffer, p.tiles_offset, p.tiles_bytes)?;
                    let width = block_bytes(p.tiles_bytes, p.tile_bytes);
                    let (block, temp) = scratch.split_at_mut(width);
                    let temp = &mut temp[..p.tile_bytes];
                    for pos in (0..p.tiles_bytes).step_by(width) {
                        let data = &mut block[..width.min(p.tiles_bytes - pos)];
                        let start = at + pos;
                        let src = arena.buffer(start..start + data.len())?;
                        // Synchronous read on a private stream after Done. The
                        // blocking pinned upload completes before reuse.
                        if let Err(error) = stream.copy_d2h(data, src) {
                            stream.drain_or_abort("FITQ pushed tile readback");
                            return Err(error);
                        }
                        for tile in data.chunks_exact_mut(p.tile_bytes) {
                            temp.copy_from_slice(tile);
                            stage_tile_words_into(p.marker, temp, tile)?;
                        }
                        upload(start, data)?;
                    }
                }
            }
            stream.destroy()
        })
    }
}

fn block_bytes(bytes: usize, tile: usize) -> usize {
    bytes.min(BLOCK / tile * tile)
}

#[test]
#[ignore = "requires a real SparkNest Qwen4 FITQ snapshot and the CPU lifetime fixture"]
fn real_fitq2_push_initialize() -> Result<()> {
    use super::{
        device::Device,
        weight_arena::{ArenaLayout, ExpectedCoverage, LoadingArena},
    };
    use crate::shared::fitq2_staging::{HostArenaSink, stage_routed_layer};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_placement::{
        formats::fitq2::{ExpertTileOrder, fitq2_routed_abi, plan_routed_layer_staging_abi},
        plan::checkpoint::{CheckpointView, CoreView},
        push_load::{
            builder::{CheckedPlan, test_helpers::land},
            namespace,
        },
    };
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let hy4 = std::env::var_os("FITQ_HY4_SNAPSHOT");
    let (snapshot, prefix, groups) = match hy4 {
        Some(path) => (path, "model.layers.7.mlp", 8),
        None => (
            std::env::var_os("FITQ_QWEN4_SNAPSHOT").unwrap(),
            "model.language_model.layers.0.mlp",
            1,
        ),
    };
    let snapshot = std::path::PathBuf::from(snapshot);
    let (mount, _) = namespace(&snapshot)?;
    let view = CheckpointView::select(&snapshot, CoreView::Original)?;
    for (rank, spark, order) in [
        (0, false, ExpertTileOrder::InputMajor),
        (1, true, ExpertTileOrder::N64Major),
    ] {
        let layer = plan_routed_layer_staging_abi(
            &view,
            prefix,
            2,
            rank,
            groups,
            0,
            spark,
            false,
            order,
            fitq2_routed_abi(&view)?,
        )?;
        if groups > 1 {
            assert!(
                layer
                    .projections
                    .iter()
                    .any(|p| p.word_transform.to_io() != TileWordTransform::Planar)
            );
        }
        let layers = [&layer];
        let plan = RoutedPush::new(&layers, 0)?;
        let bytes = plan.device_bytes();
        let mut builder = Builder::new(&mount, vec![(bytes + plan.tail_bytes()) as u64]);
        plan.append(&mut builder, &snapshot)?;
        let checked = builder.finish()?;
        let mut image = land(&checked, &mount).pop().unwrap();
        let deliver = |checked: &CheckedPlan| -> Result<DeliveredArena<'_>> {
            let layout = ArenaLayout::new([bytes], bytes)?
                .with_validation(plan.tail_bytes(), plan.tail_bytes())?;
            let mut loading = LoadingArena::new(
                device,
                layout,
                ExpectedCoverage::from_plan(checked, 0)?,
                super::TEST_ARENA,
            )?;
            device.run(|| library.copy_h2d(loading.destination(0, bytes)?, &image[..bytes]))?;
            for entry in checked.plan.entries.iter().rev() {
                let pattern = &checked.plan.patterns[entry.pattern as usize];
                for (_, dst) in pattern.runs() {
                    let at = entry.dst_base + dst;
                    if at < bytes as u64 {
                        loading.copied(at, pattern.run as u64)?;
                    } else {
                        loading.copy_validation(
                            at,
                            &image[at as usize..at as usize + pattern.run as usize],
                        )?;
                    }
                }
            }
            loading.done()
        };
        let Err(err) = plan.initialize(deliver(&checked)?, plan.pinned_bytes() - 1) else {
            anyhow::bail!("initialized without admitted pinned staging")
        };
        assert_eq!(err.to_string(), "FITQ pinned scratch exceeds admission");

        // A matrix-only builder can complete its entire transport footprint,
        // but its empty sign tail must never pass semantic initialization.
        let mut incomplete = Builder::new(&mount, vec![(bytes + plan.tail_bytes()) as u64]);
        incomplete.fitq2_routed_matrices(&snapshot, &layers, plan.destination)?;
        let Err(err) = plan.initialize(deliver(&incomplete.finish()?)?, plan.pinned_bytes()) else {
            anyhow::bail!("initialized a rank with no delivered signs")
        };
        assert!(
            err.to_string()
                .contains("fragment outside checked footprint")
        );

        let ready = plan.initialize(deliver(&checked)?, plan.pinned_bytes())?;
        library.copy_d2h_quiescent(&mut image[..bytes], ready.region(0)?.buffer())?;
        let mut oracle = HostArenaSink::new(layer.arena_layout("mounted")?);
        stage_routed_layer(&snapshot, &layer, &mut oracle)?;
        oracle.verify_complete()?;
        for (name, _) in &layer.arena_regions {
            let expected = oracle.view_bytes(name)?;
            let offset = plan.offset(&layer, name, 0, expected.len())?;
            ensure!(
                &image[offset..offset + expected.len()] == expected,
                "{name} differs from mount"
            );
        }
        eprintln!(
            "FITQ rank={rank} bytes={bytes} tail={} pinned={} transformed_projections={} guards={} headers={}",
            plan.tail_bytes(),
            plan.pinned_bytes(),
            layer
                .projections
                .iter()
                .filter(|p| p.word_transform.to_io() != TileWordTransform::Planar)
                .count(),
            layer.empty_tier_guard_bytes,
            layer.srow_header_bytes
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::{
        formats::{
            fitq2::{ExpertTileOrder, Fitq2RoutedAbi, plan_routed_layer_staging_abi},
            fitq2_writer_fixture::materialize_fitq2_writer_3code,
        },
        plan::checkpoint::{CheckpointView, CoreView},
    };

    fn writer_layer() -> Result<RoutedLayerStaging> {
        let dir = tempfile::tempdir()?;
        materialize_fitq2_writer_3code(dir.path())?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        plan_routed_layer_staging_abi(
            &view,
            "model.layers.0.mlp",
            2,
            1,
            1,
            0,
            true,
            false,
            ExpertTileOrder::InputMajor,
            Fitq2RoutedAbi::Slots,
        )
    }

    #[test]
    fn rejects_invalid_tile_transform() -> Result<()> {
        let mut layer = writer_layer()?;
        RoutedPush::new(&[&layer], 0)?;
        layer.projections[0].tile_bytes += 1;
        let Err(err) = RoutedPush::new(&[&layer], 0) else {
            anyhow::bail!("accepted invalid tile width")
        };
        assert!(err.to_string().contains("invalid FITQ tile transform"));
        Ok(())
    }

    #[test]
    fn rejects_incomplete_or_extra_delivery_and_underadmission() -> Result<()> {
        let layer = writer_layer()?;
        let layers = [&layer];
        let plan = RoutedPush::new(&layers, 0)?;
        // Reconstruct the builder's per-projection destinations independently
        // of the initializer's per-tier checks. No mounted shard reads.
        let mut spans = vec![];
        for p in &layer.projections {
            for (name, offset, len) in [
                (&p.tiles_buffer, p.tiles_offset, p.tiles_bytes),
                (&p.srow_buffer, p.srow_offset, p.row_scales_bytes),
            ] {
                if len == 0 {
                    continue;
                }
                spans.push((plan.offset(&layer, name, offset, len)? as u64, len as u64));
            }
        }
        let (device, tail, pinned) = (plan.device_bytes(), plan.tail_bytes(), plan.pinned_bytes());
        spans.push((device as u64, tail as u64));
        spans.sort_unstable();
        let expected = ExpectedCoverage::spans(&spans);
        plan.check_pinned(pinned)?;
        assert_eq!(
            plan.check_pinned(pinned - 1).unwrap_err().to_string(),
            "FITQ pinned scratch exceeds admission"
        );
        plan.verify_delivery(&expected, device, tail)?;
        for (d, t) in [(device - 1, tail), (device, tail - 1)] {
            let err = plan.verify_delivery(&expected, d, t).unwrap_err();
            assert_eq!(err.to_string(), "FITQ rank extent mismatch");
        }

        for index in [0, spans.len() - 1] {
            let mut missing = spans.clone();
            missing[index].1 = missing[index]
                .1
                .checked_sub(1)
                .context("cannot truncate an empty FITQ span")?;
            let err = plan
                .verify_delivery(&ExpectedCoverage::spans(&missing), device, tail)
                .unwrap_err();
            assert!(
                err.to_string()
                    .contains("fragment outside checked footprint")
            );
        }
        // Descriptors must be generated locally, never delivered.
        spans.push((plan.offset(&layer, "descriptor_map", 0, 1)? as u64, 1));
        spans.sort_unstable();
        let err = plan
            .verify_delivery(&ExpectedCoverage::spans(&spans), device, tail)
            .unwrap_err();
        assert_eq!(err.to_string(), "unexpected FITQ delivered bytes");
        Ok(())
    }
}
