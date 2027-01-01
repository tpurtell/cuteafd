//! Packed routed matrices and signs. Local initializers and word permutations
//! must complete before publication. This module never joins a delivery group.
use super::{Builder, Destination, Source};
use crate::formats::fitq2::{ExpertTileOrder, PhysicalPart, RoutedLayerStaging, rank_arena_layout};
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, path::Path};

use cuteafd_loader_io::formats::fitq2::transform::{
    SIGN_POS_F16_BITS, sign_bitset_bytes, unpack_signs_f16_range_into,
};
use std::ops::Range;

/// The signs of one place in the arena, as F16.
pub struct SignWrite {
    packed: usize,
    total: usize,
    selected: Range<usize>,
    bytes: usize,
    filled: bool,
    /// Where they go, from the start of the rank.
    pub at: usize,
}

impl SignWrite {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// From the rank's delivered packed tail into `out`, which has [`Self::bytes`].
    pub fn unpack(&self, tail: &[u8], out: &mut [u8]) -> Result<()> {
        ensure!(out.len() == self.bytes, "bad FITQ sign output");
        let (real, padding) = out.split_at_mut(self.selected.len() * 2);
        if !real.is_empty() {
            let packed = self.packed..self.packed + sign_bitset_bytes(self.total)?;
            let bits = tail.get(packed).context("FITQ signs outside the tail")?;
            unpack_signs_f16_range_into(bits, self.total, self.selected.clone(), real)?;
        }
        // A filled neuron has a neutral rotation. Compact layers leave unused rotations at zero.
        let pad = if self.filled { SIGN_POS_F16_BITS } else { 0 };
        for slot in padding.chunks_exact_mut(2) {
            slot.copy_from_slice(&pad.to_le_bytes());
        }
        Ok(())
    }
}

/// One rank's packed host tail and post-delivery writes into its admitted arena.
/// Build before pricing the group. Only the packed tail enters the wire plan.
pub struct Fitq2RoutedSigns<'a> {
    arena: Destination,
    parts: Vec<&'a PhysicalPart>,
    writes: Vec<SignWrite>,
    packed_bytes: usize,
    scratch_bytes: usize,
}

impl<'a> Fitq2RoutedSigns<'a> {
    pub fn plan(layers: &[&'a RoutedLayerStaging], arena: Destination) -> Result<Self> {
        let layout = rank_arena_layout(0, "fitq2", layers)?;
        ensure!(
            arena.bytes == layout.bytes() as u64 && arena.offset.checked_add(arena.bytes).is_some(),
            "bad FITQ sign arena"
        );
        let mut plan = Self {
            arena,
            parts: vec![],
            writes: vec![],
            packed_bytes: 0,
            scratch_bytes: 0,
        };
        let mut records = HashMap::<_, Range<usize>>::new();
        for layer in layers {
            let mut coverage = HashMap::<&str, Vec<Range<usize>>>::new();
            let first = plan.writes.len();
            for p in &layer.projections {
                p.routed_payload_bytes()?;
                let (input, output) = if p.kind.is_down() {
                    (layer.local_intermediate, layer.hidden)
                } else {
                    (layer.hidden, layer.local_intermediate)
                };
                ensure!(
                    input.checked_mul(2) == Some(p.input_signs_bytes)
                        && output.checked_mul(2) == Some(p.output_signs_bytes)
                        && (!layer.is_ragged() || !p.has_trailing_zero_fill()),
                    "{}: bad FITQ rotation stride",
                    p.record_name
                );
                for (part, total, selected, bytes, targets) in [
                    (
                        &p.in_signs_part,
                        p.global_shape[1],
                        &p.in_sign_range,
                        p.input_signs_bytes,
                        &p.in_signs_destinations,
                    ),
                    (
                        &p.out_signs_part,
                        p.global_shape[0],
                        &p.out_sign_range,
                        p.output_signs_bytes,
                        &p.out_signs_destinations,
                    ),
                ] {
                    ensure!(
                        (!selected.is_empty() || layer.is_ragged())
                            && selected.end <= total
                            && selected.len() <= bytes / 2
                            && sign_bitset_bytes(total)? as u64 == part.byte_length
                            && !targets.is_empty(),
                        "bad FITQ sign extent"
                    );
                    let key = (&part.shard, part.byte_offset, part.byte_length);
                    let packed = if selected.is_empty() {
                        0..0
                    } else {
                        match records.entry(key) {
                            std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                let start = plan.packed_bytes;
                                plan.packed_bytes = start
                                    .checked_add(usize::try_from(part.byte_length)?)
                                    .context("FITQ sign tail overflow")?;
                                plan.parts.push(part);
                                e.insert(start..plan.packed_bytes).clone()
                            }
                        }
                    };
                    plan.scratch_bytes = plan.scratch_bytes.max(bytes);
                    for (name, offset) in targets {
                        let view = layout
                            .view(&format!("{}.{name}", layer.layer_prefix))
                            .context("missing FITQ sign view")?;
                        let end = offset
                            .checked_add(bytes)
                            .context("FITQ sign offset overflow")?;
                        ensure!(end <= view.bytes(), "FITQ signs exceed {name}");
                        coverage.entry(name).or_default().push(*offset..end);
                        plan.writes.push(SignWrite {
                            packed: packed.start,
                            total,
                            selected: selected.clone(),
                            bytes,
                            filled: p.has_trailing_zero_fill(),
                            at: usize::try_from(arena.offset)? + view.offset() + offset,
                        });
                    }
                }
            }
            plan.writes[first..].sort_unstable_by_key(|write| write.at);
            for (name, bytes) in &layer.arena_regions {
                if matches!(
                    name.as_str(),
                    "gate_suh" | "up_suh" | "down_svh" | "intermediate_rotations"
                ) {
                    // A cold Spark layer has no source records. The receiver
                    // clears its full rotation tables with the arena gaps.
                    if layer.spark && layer.resident_experts.as_ref().is_some_and(Vec::is_empty) {
                        ensure!(layer.projections.is_empty(), "cold FITQ layer has projections");
                        continue;
                    }
                    let mut ranges = coverage
                        .remove(name.as_str())
                        .context("missing FITQ sign writes")?;
                    ranges.sort_unstable_by_key(|r| r.start);
                    if let Some(selected) = &layer.resident_experts {
                        let kinds_len = if layer.gated { 3 } else { 2 };
                        let expected: Vec<Range<usize>> = if name == "intermediate_rotations" {
                            let row = layer
                                .local_intermediate
                                .checked_mul(2)
                                .context("FITQ partial sign row overflow")?;
                            selected
                                .iter()
                                .flat_map(|&e| {
                                    (0..kinds_len).map(move |slot_idx| {
                                        let start = (e * kinds_len + slot_idx) * row;
                                        start..start + row
                                    })
                                })
                                .collect()
                        } else {
                            let row = layer
                                .hidden
                                .checked_mul(2)
                                .context("FITQ partial sign row overflow")?;
                            let row_0 = (name != "down_svh" && layer.fills_input_sign_row_0()).then_some(0);
                            row_0
                                .into_iter()
                                .chain(selected.iter().copied())
                                .map(|e| {
                                    let start = e * row;
                                    start..start + row
                                })
                                .collect()
                        };
                        ensure!(
                            ranges == expected
                                && ranges.last().is_none_or(|last| last.end <= *bytes),
                            "incomplete or overlapping partial FITQ signs in {name}"
                        );
                    } else {
                        let mut cursor = 0;
                        for range in ranges {
                            ensure!(range.start == cursor, "FITQ sign gap or overlap in {name}");
                            cursor = range.end;
                        }
                        ensure!(cursor == *bytes, "incomplete FITQ signs in {name}");
                    }
                }
            }
            ensure!(coverage.is_empty(), "unexpected FITQ sign destination");
        }
        Ok(plan)
    }

    pub fn packed_bytes(&self) -> usize {
        self.packed_bytes
    }
    /// Bytes of the largest write.
    pub fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    /// Every place that gets signs, in the order of the arena: a record that several matrices share comes once for each.
    pub fn writes(&self) -> &[SignWrite] {
        &self.writes
    }
}

impl Builder {
    pub fn fitq2_sources(
        &self,
        snapshot: &Path,
    ) -> Result<impl FnMut(&PhysicalPart) -> Result<Source> + use<>> {
        let snapshot = snapshot.canonicalize()?;
        ensure!(
            crate::push_load::namespace(&snapshot)?.0 == self.mount,
            "wrong FITQ namespace"
        );
        let mount = self.mount.clone();
        let mut files = HashMap::new();
        Ok(move |part: &PhysicalPart| -> Result<Source> {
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
        })
    }

    /// Append to the same rank as the routed matrices. The caller reserves
    /// the host-only subrange after all device images before building.
    pub fn fitq2_routed_signs(
        &mut self,
        snapshot: &Path,
        plan: &Fitq2RoutedSigns<'_>,
        tail_offset: u64,
    ) -> Result<()> {
        let mut source = self.fitq2_sources(snapshot)?;
        let arena = plan.arena;
        ensure!(
            tail_offset >= arena.offset + arena.bytes
                && tail_offset
                    .checked_add(plan.packed_bytes as u64)
                    .is_some_and(|end| self
                        .arenas
                        .get(arena.rank as usize)
                        .is_some_and(|&size| end <= size)),
            "invalid FITQ sign tail"
        );
        let mut offset = tail_offset;
        for part in &plan.parts {
            self.contiguous(
                &source(part)?,
                0,
                part.byte_length,
                Destination {
                    rank: arena.rank,
                    offset,
                    bytes: part.byte_length,
                },
            )?;
            offset += part.byte_length;
        }
        Ok(())
    }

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
        let mut source = self.fitq2_sources(snapshot)?;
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
                let (tile_bytes, scale_bytes) = p.routed_payload_bytes()?;
                let scales = source(&p.s_row_part)?;
                let append_scales = |builder: &mut Self| -> Result<()> {
                    if scale_bytes > 0 {
                        builder.contiguous(
                            &scales,
                            p.s_row_range
                                .start
                                .checked_mul(4)
                                .context("FITQ scale overflow")? as u64,
                            scale_bytes as u64,
                            destination(&p.srow_buffer, p.srow_offset, scale_bytes)?,
                        )?;
                    }
                    Ok(())
                };
                if tile_bytes == 0 {
                    append_scales(self)?;
                    continue;
                }
                let weights = source(&p.weights_part)?;
                let tiles = destination(&p.tiles_buffer, p.tiles_offset, tile_bytes)?;
                let k = p.k_tile_range.len();
                let n = p.n_tile_range.len();
                let pitch = p.global_shape[0] / 16;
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
                // Filled projections land compactly in input-major order at the start
                // of their own view. The mount transform expands them in place after Done.
                let width = match p.tile_order {
                    _ if p.has_trailing_zero_fill() => n,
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
                append_scales(self)?;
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
        let signs = Fitq2RoutedSigns::plan(&[&layer], arena)?;
        let start = arena.offset + arena.bytes;
        let end = start + signs.packed_bytes() as u64;
        let mut b = Builder::new(&mount, vec![end]);
        b.fitq2_routed_matrices(&snapshot, &[&layer], arena)?;
        b.fitq2_routed_signs(&snapshot, &signs, start)?;
        let checked = b.finish()?;
        let bytes: u64 = layer
            .projections
            .iter()
            .map(|p| (p.tiles_bytes + p.row_scales_bytes) as u64)
            .sum();
        assert_eq!(
            checked.totals.rank_bytes,
            [bytes + signs.packed_bytes() as u64]
        );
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
        // Replay only the packed tail, in reverse order, from real shards.
        use std::{fs::File, os::unix::fs::FileExt};
        let mut tail = vec![0; signs.packed_bytes()];
        let mut files = HashMap::new();
        for entry in entries.rev() {
            let path = mount.join(&checked.plan.files[entry.file as usize]);
            let file = files
                .entry(path.clone())
                .or_insert_with(|| File::open(path).unwrap());
            let pattern = &checked.plan.patterns[entry.pattern as usize];
            for (src, dst) in pattern.runs() {
                let pos = (entry.dst_base + dst - start) as usize;
                file.read_exact_at(
                    &mut tail[pos..pos + pattern.run as usize],
                    entry.src_base + src,
                )?;
            }
        }
        assert!(
            signs
                .writes()
                .windows(2)
                .all(|two| two[0].at + two[0].bytes() <= two[1].at)
        );
        let mut actual = HashMap::new();
        for write in signs.writes() {
            let mut data = vec![0; write.bytes()];
            write.unpack(&tail, &mut data)?;
            assert!(write.unpack(&tail[..write.packed], &mut data).is_err());
            assert!(actual.insert(write.at as u64, data).is_none());
        }
        let mut unique = HashMap::new();
        for p in &layer.projections {
            for (part, range, dests) in [
                (&p.in_signs_part, &p.in_sign_range, &p.in_signs_destinations),
                (
                    &p.out_signs_part,
                    &p.out_sign_range,
                    &p.out_signs_destinations,
                ),
            ] {
                let path = snapshot.join(&part.shard).canonicalize()?;
                let bits = unique
                    .entry((path.clone(), part.byte_offset))
                    .or_insert_with(|| {
                        let mut bits = vec![0; part.byte_length as usize];
                        files[&path]
                            .read_exact_at(&mut bits, part.byte_offset)
                            .unwrap();
                        bits
                    });
                let expected: Vec<_> = range
                    .clone()
                    .flat_map(|i| {
                        let negative = bits[i / 8] & (1 << (i % 8)) != 0;
                        (if negative { 0xbc00u16 } else { 0x3c00u16 }).to_le_bytes()
                    })
                    .collect();
                for (name, offset) in dests {
                    let base = layout
                        .view(&format!("{}.{name}", layer.layer_prefix))
                        .unwrap()
                        .offset();
                    assert_eq!(
                        actual
                            .remove(&(arena.offset + (base + offset) as u64))
                            .unwrap(),
                        expected
                    );
                }
            }
        }
        assert!(actual.is_empty());
        assert_eq!(unique.values().map(Vec::len).sum::<usize>(), tail.len());
        eprintln!(
            "rank {rank} unique={} packed={} largest={}",
            unique.len(),
            tail.len(),
            signs.scratch_bytes()
        );
        let mut short = Builder::new(&mount, vec![end - 1]);
        assert!(short.fitq2_routed_signs(&snapshot, &signs, start).is_err());
        assert!(
            short
                .fitq2_routed_signs(&snapshot, &signs, start - 1)
                .is_err()
        );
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
