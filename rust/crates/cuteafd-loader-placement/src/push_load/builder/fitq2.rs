//! Packed routed matrices only. Signs, local initializers and word permutations
//! must complete before publication. This module never joins a delivery group.
use super::{Builder, Destination, Source};
use crate::formats::fitq2::{ExpertTileOrder, PhysicalPart, RoutedLayerStaging, rank_arena_layout};
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, path::Path};

impl Builder {
    /// Append one admitted rank arena to the existing group. The group rank
    /// may differ from the layer's TP rank. Discard the builder on any error.
    /// `layers` are the validated staging plans for `snapshot`, in arena order.
    pub fn fitq2_routed_matrices(
        &mut self,
        snapshot: &Path,
        layers: &[&RoutedLayerStaging],
        arena: Destination,
    ) -> Result<()> {
        let layout = rank_arena_layout(0, "fitq2", layers)?;
        ensure!(
            layout.bytes() as u64 == arena.bytes
                && self
                    .arenas
                    .get(arena.rank as usize)
                    .is_some_and(|&capacity| arena
                        .offset
                        .checked_add(arena.bytes)
                        .is_some_and(|end| end <= capacity)),
            "FITQ routed arena size mismatch"
        );
        let snapshot = snapshot.canonicalize()?;
        ensure!(
            crate::push_load::namespace(&snapshot)?.0 == self.mount,
            "wrong FITQ namespace"
        );
        let mount = self.mount.clone();
        let mut files = HashMap::new();
        let mut source = |part: &PhysicalPart| -> Result<Source> {
            if !files.contains_key(&part.shard) {
                let path = snapshot.join(&part.shard).canonicalize()?;
                ensure!(
                    path.starts_with(&mount) && crate::push_load::is_push_shard(&path),
                    "unavailable FITQ push shard {}",
                    part.shard
                );
                let len = path.metadata()?.len();
                files.insert(part.shard.clone(), (path, len));
            }
            let (path, len) = &files[&part.shard];
            ensure!(
                part.byte_offset
                    .checked_add(part.byte_length)
                    .is_some_and(|end| end <= *len),
                "truncated FITQ part {}",
                part.tensor_name
            );
            Ok(Source {
                path: path.clone(),
                offset: part.byte_offset,
                bytes: part.byte_length,
            })
        };
        for layer in layers {
            let destination = |name: &str, offset: usize, bytes: usize| -> Result<Destination> {
                let view = layout
                    .view(&format!("{}.{name}", layer.layer_prefix))
                    .context("missing FITQ routed view")?;
                ensure!(
                    offset
                        .checked_add(bytes)
                        .is_some_and(|end| end <= view.bytes()),
                    "FITQ matrix exceeds {name}"
                );
                Ok(Destination {
                    offset: arena
                        .offset
                        .checked_add((view.offset() + offset) as u64)
                        .context("FITQ destination overflow")?,
                    bytes: bytes as u64,
                    ..arena
                })
            };
            for p in &layer.projections {
                let weights = source(&p.weights_part)?;
                let tiles = destination(&p.tiles_buffer, p.tiles_offset, p.tiles_bytes)?;
                let k = p.k_tile_range.len();
                let n = p.n_tile_range.len();
                let pitch = p.global_shape[0] / 16;
                ensure!(
                    k > 0
                        && n > 0
                        && p.tile_bytes > 0
                        && p.n_tile_range.end <= pitch
                        && p.k_tile_range.end <= p.global_shape[1] / 16
                        && k.checked_mul(n).and_then(|v| v.checked_mul(p.tile_bytes))
                            == Some(p.tiles_bytes),
                    "bad FITQ tile extent for {}",
                    p.record_name
                );
                let stride = pitch
                    .checked_mul(p.tile_bytes)
                    .context("FITQ stride overflow")?;
                let start = p
                    .k_tile_range
                    .start
                    .checked_mul(stride)
                    .and_then(|v| v.checked_add(p.n_tile_range.start * p.tile_bytes))
                    .context("FITQ source overflow")?;
                // Each pattern must be monotone in both address spaces. N64
                // transposes the outer axes, so give each N64 block its own run.
                let width = match p.tile_order {
                    ExpertTileOrder::InputMajor => n,
                    ExpertTileOrder::N64Major => {
                        ensure!(n % 4 == 0, "partial FITQ N64 block");
                        4
                    }
                };
                let row = width * p.tile_bytes;
                for block in 0..n / width {
                    self.rows(
                        &weights,
                        start
                            .checked_add(block * row)
                            .context("FITQ block overflow")? as u64,
                        k.try_into()?,
                        row.try_into()?,
                        stride as u64,
                        row as u64,
                        Destination {
                            offset: tiles
                                .offset
                                .checked_add((block * row * k) as u64)
                                .context("FITQ tile overflow")?,
                            bytes: (row * k) as u64,
                            ..tiles
                        },
                    )?;
                }
                ensure!(
                    p.s_row_range.len().checked_mul(4) == Some(p.row_scales_bytes),
                    "bad FITQ scale extent"
                );
                self.contiguous(
                    &source(&p.s_row_part)?,
                    p.s_row_range
                        .start
                        .checked_mul(4)
                        .context("FITQ scale overflow")? as u64,
                    p.row_scales_bytes as u64,
                    destination(&p.srow_buffer, p.srow_offset, p.row_scales_bytes)?,
                )?;
            }
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires FITQ_QWEN4_SNAPSHOT in a real SparkNest namespace"]
fn real_fitq2_routed_matrices() -> Result<()> {
    use crate::{
        formats::fitq2::plan_routed_layer_staging,
        plan::checkpoint::{CheckpointView, CoreView},
    };
    let snapshot = std::path::PathBuf::from(std::env::var_os("FITQ_QWEN4_SNAPSHOT").unwrap());
    let (mount, _) = crate::push_load::namespace(&snapshot)?;
    let view = CheckpointView::select(&snapshot, CoreView::Original)?;
    for (rank, spark, order) in [
        (0, false, ExpertTileOrder::InputMajor),
        (1, true, ExpertTileOrder::N64Major),
    ] {
        let layer = plan_routed_layer_staging(
            &view,
            "model.language_model.layers.0.mlp",
            2,
            rank,
            spark,
            false,
            order,
        )?;
        let arena = Destination {
            rank: 0,
            offset: 256,
            bytes: layer.arena_bytes,
        };
        let mut b = Builder::new(&mount, vec![arena.offset + arena.bytes]);
        b.fitq2_routed_matrices(&snapshot, &[&layer], arena)?;
        let checked = b.finish()?;
        let bytes: u64 = layer
            .projections
            .iter()
            .map(|p| (p.tiles_bytes + p.row_scales_bytes) as u64)
            .sum();
        assert_eq!(checked.totals.rank_bytes, [bytes]);
        // Verify every planned run against the inverse tile layout. This
        // checks TP source offsets without reading any payload on the mount.
        let layout = rank_arena_layout(0, "fitq2", &[&layer])?;
        let mut entries = checked.plan.entries.iter();
        for p in &layer.projections {
            let base = |name: &str| {
                arena.offset
                    + layout
                        .view(&format!("{}.{name}", layer.layer_prefix))
                        .unwrap()
                        .offset() as u64
            };
            let mut dst = base(&p.tiles_buffer) + p.tiles_offset as u64;
            let mut tile = 0;
            while tile < p.tiles_bytes / p.tile_bytes {
                let entry = entries.next().unwrap();
                let pattern = &checked.plan.patterns[entry.pattern as usize];
                for (source, target) in pattern.runs() {
                    assert_eq!(entry.dst_base + target, dst);
                    let (k, n) = match order {
                        ExpertTileOrder::InputMajor => {
                            (tile / p.n_tile_range.len(), tile % p.n_tile_range.len())
                        }
                        ExpertTileOrder::N64Major => (
                            tile / 4 % p.k_tile_range.len(),
                            tile / 4 / p.k_tile_range.len() * 4,
                        ),
                    };
                    let global = (p.k_tile_range.start + k) * (p.global_shape[0] / 16)
                        + p.n_tile_range.start
                        + n;
                    assert_eq!(
                        entry.src_base + source,
                        p.weights_part.byte_offset + (global * p.tile_bytes) as u64
                    );
                    tile += pattern.run as usize / p.tile_bytes;
                    dst += pattern.run as u64;
                }
            }
            assert_eq!(tile * p.tile_bytes, p.tiles_bytes);
            let scales = entries.next().unwrap();
            assert_eq!(
                scales.src_base,
                p.s_row_part.byte_offset + (p.s_row_range.start * 4) as u64
            );
            assert_eq!(scales.dst_base, base(&p.srow_buffer) + p.srow_offset as u64);
        }
        assert!(entries.next().is_none());
        let mut b = Builder::new(&mount, vec![arena.offset + arena.bytes - 1]);
        assert!(
            b.fitq2_routed_matrices(&snapshot, &[&layer], arena)
                .is_err()
        );
        let mut b = Builder::new(&mount, vec![arena.offset + arena.bytes]);
        assert!(
            b.fitq2_routed_matrices(
                &snapshot,
                &[&layer],
                Destination {
                    bytes: arena.bytes - 1,
                    ..arena
                }
            )
            .is_err()
        );
    }
    Ok(())
}
