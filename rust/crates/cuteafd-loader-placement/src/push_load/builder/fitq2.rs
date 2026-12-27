//! Packed routed matrices and signs. Local initializers and word permutations
//! must complete before publication. This module never joins a delivery group.
use super::{Builder, Destination, Source};
use crate::formats::fitq2::{ExpertTileOrder, PhysicalPart, RoutedLayerStaging, rank_arena_layout};
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, path::Path};

use cuteafd_loader_io::formats::fitq2::transform::{
    sign_bitset_bytes, unpack_signs_f16_range_into,
};
use std::ops::Range;

struct SignSlice {
    packed: Range<usize>,
    total: usize,
    selected: Range<usize>,
    destinations: Vec<Destination>,
}

/// One rank's packed host tail and post-delivery writes into its admitted arena.
/// Build before pricing the group. Only the packed tail enters the wire plan.
pub struct Fitq2RoutedSigns<'a> {
    arena: Destination,
    parts: Vec<&'a PhysicalPart>,
    slices: Vec<SignSlice>,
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
            slices: vec![],
            packed_bytes: 0,
            scratch_bytes: 0,
        };
        let mut records = HashMap::<_, Range<usize>>::new();
        let mut selections = HashMap::new();
        for layer in layers {
            let mut coverage = HashMap::<&str, Vec<Range<usize>>>::new();
            for p in &layer.projections {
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
                        !selected.is_empty()
                            && selected.end <= total
                            && selected.len().checked_mul(2) == Some(bytes)
                            && sign_bitset_bytes(total)? as u64 == part.byte_length
                            && !targets.is_empty(),
                        "bad FITQ sign extent"
                    );
                    let key = (&part.shard, part.byte_offset, part.byte_length);
                    let packed = match records.entry(key) {
                        std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            let start = plan.packed_bytes;
                            plan.packed_bytes = start
                                .checked_add(usize::try_from(part.byte_length)?)
                                .context("FITQ sign tail overflow")?;
                            plan.parts.push(part);
                            e.insert(start..plan.packed_bytes).clone()
                        }
                    };
                    // Fused gate/up can select distinct ranges of the same record.
                    let index = *selections
                        .entry((packed.start, total, selected.clone()))
                        .or_insert_with(|| {
                            plan.slices.push(SignSlice {
                                packed,
                                total,
                                selected: selected.clone(),
                                destinations: vec![],
                            });
                            plan.slices.len() - 1
                        });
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
                        plan.slices[index].destinations.push(Destination {
                            offset: arena.offset + (view.offset() + offset) as u64,
                            bytes: bytes as u64,
                            ..arena
                        });
                    }
                }
            }
            for (name, bytes) in &layer.arena_regions {
                if matches!(
                    name.as_str(),
                    "gate_suh" | "up_suh" | "down_svh" | "intermediate_rotations"
                ) {
                    let mut ranges = coverage
                        .remove(name.as_str())
                        .context("missing FITQ sign writes")?;
                    ranges.sort_unstable_by_key(|r| r.start);
                    let mut cursor = 0;
                    for range in ranges {
                        ensure!(range.start == cursor, "FITQ sign gap or overlap in {name}");
                        cursor = range.end;
                    }
                    ensure!(cursor == *bytes, "incomplete FITQ signs in {name}");
                }
            }
            ensure!(coverage.is_empty(), "unexpected FITQ sign destination");
        }
        Ok(plan)
    }

    pub fn packed_bytes(&self) -> usize {
        self.packed_bytes
    }
    pub fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    /// Scratch for all signs at once, or `most` bytes of them, at least the largest record.
    pub fn window_bytes(&self, most: usize) -> usize {
        self.slices.iter().map(|slice| slice.selected.len() * 2).sum::<usize>().min(most).max(self.scratch_bytes)
    }

    /// After checked delivery and drain. Up to `most` bytes of signs go into scratch, which may be
    /// larger, and a record above `most` goes alone. Then the writer gets their destinations, each
    /// with its bytes in the slice. It must have consumed the bytes when it returns, including on
    /// failure, since scratch is reused.
    pub fn initialize(
        &self,
        tail: &[u8],
        scratch: &mut [u8],
        most: usize,
        mut write: impl FnMut(&[(Destination, Range<usize>)], &[u8]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            tail.len() == self.packed_bytes && scratch.len() >= self.scratch_bytes,
            "wrong FITQ sign buffer size"
        );
        let most = most.min(scratch.len());
        let mut used = 0;
        let mut writes = Vec::new();
        for slice in &self.slices {
            let bytes = slice.selected.len() * 2;
            if used > 0 && used + bytes > most {
                write(&writes, &scratch[..used])?;
                writes.clear();
                used = 0;
            }
            unpack_signs_f16_range_into(
                &tail[slice.packed.clone()],
                slice.total,
                slice.selected.clone(),
                &mut scratch[used..used + bytes],
            )?;
            writes.extend(slice.destinations.iter().map(|&dst| (dst, used..used + bytes)));
            used += bytes;
        }
        if !writes.is_empty() {
            write(&writes, &scratch[..used])?;
        }
        Ok(())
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

/// The scratch is shared with the tiles and far larger than a batch of signs may be. A record above the limit goes alone.
#[test]
fn sign_batches_keep_their_limit_in_a_large_scratch() -> Result<()> {
    let tail = (0..128u32).map(|i| (i * 37 % 251) as u8).collect::<Vec<_>>();
    let at = |offset| Destination { rank: 0, offset, bytes: 0 };
    let mut next = 0;
    let slices = [64, 64, 512, 64, 32].map(|len| {
        next += len;
        SignSlice { packed: 0..128, total: 1024, selected: next - len..next, destinations: vec![at(2 * (next - len) as u64)] }
    });
    let signs = Fitq2RoutedSigns { arena: at(0), parts: vec![], slices: slices.into(), packed_bytes: 128, scratch_bytes: 1024 };
    let mut want = vec![0; 2 * next];
    unpack_signs_f16_range_into(&tail, 1024, 0..next, &mut want)?;
    for (scratch, most, batches) in [(4096, 256, vec![256, 1024, 192]), (4096, 1 << 20, vec![2 * next]), (1024, 1 << 20, vec![256, 1024, 192])] {
        let (mut found, mut sizes) = (vec![0; 2 * next], vec![]);
        signs.initialize(&tail, &mut vec![0; scratch], most, |writes, data| {
            sizes.push(data.len());
            for (dst, range) in writes { found[dst.offset as usize..][..range.len()].copy_from_slice(&data[range.clone()]); }
            Ok(())
        })?;
        assert_eq!(sizes, batches, "scratch {scratch}, at most {most}");
        assert!(found == want);
    }
    Ok(())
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
        let mut scratch = vec![0; signs.scratch_bytes()];
        assert!(
            signs
                .initialize(&tail[1..], &mut scratch, 1 << 20, |_, _| unreachable!())
                .is_err()
        );
        assert!(
            signs
                .initialize(&tail, &mut scratch[1..], 1 << 20, |_, _| unreachable!())
                .is_err()
        );
        let mut actual = HashMap::new();
        signs.initialize(&tail, &mut scratch, 1 << 20, |writes, data| {
            for (dst, range) in writes {
                assert_eq!(dst.rank, arena.rank);
                assert_eq!(dst.bytes, range.len() as u64);
                assert!(actual.insert(dst.offset, data[range.clone()].to_vec()).is_none());
            }
            Ok(())
        })?;
        // A larger window changes how often the writer is called, not what is written.
        let mut window = vec![0; signs.window_bytes(1 << 20)];
        let (mut calls, mut wide) = (0, HashMap::new());
        signs.initialize(&tail, &mut window, 1 << 20, |writes, data| {
            calls += 1;
            wide.extend(writes.iter().map(|(dst, range)| (dst.offset, data[range.clone()].to_vec())));
            Ok(())
        })?;
        assert!(calls < signs.slices.len() && wide == actual);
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
            "rank {rank} unique={} packed={} scratch={}",
            unique.len(),
            tail.len(),
            scratch.len()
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
