//! SparkNest host-arena push plans for Remote Engram (Decision #163).
//!
//! Reuses [`cuteafd_core::remote_arena::EngramColumnMap`] to pack `[weight|scale]` rows directly
//! into each Spark rank's host-backed RemoteArena with zero SparkNest wire-protocol changes:
//! - **OG non-strided checkpoints** (`weight` and `scale` stored separately): emits two strided
//!   [`CheckedPlan`] passes targeting the same host arena (`Weights` at `+0` with `run = W,
//!   dst_stride = W + S`, then `Scales` at `+W` with `run = S, dst_stride = W + S` — FP8:
//!   `256/8/264`, NVFP4: `128/16/144`). Splitting into two passes keeps every pass's bounding
//!   extents strictly disjoint under `nest_push::plan::Plan::check` on the existing SparkNest hub
//!   while producing a host arena image byte-for-byte identical to M2c's coordinator `RDMA_WRITE`
//!   packer (`EngramTable::pack_row_range`).
//! - **Pre-interleaved checkpoints** (`strided_*`): emits a single contiguous [`CheckedPlan`]
//!   pass directly into the host arena.
//! - **Non-SparkNest / local disk / HF fallback**: [`select_engram_fill_route`] selects
//!   [`EngramFillRoute::CoordinatorRdmaWrite`] whenever the snapshot is outside a SparkNest
//!   namespace or any Engram shard is not pushable, preserving M2c's coordinator `RDMA_WRITE`
//!   fill intact.

use super::{BuildError, Builder, CheckedPlan, Destination, Result, Source, add, invalid, mul};
use crate::{EngramEncoding, EngramTable, OfficialV41Catalog, TablePart};
use cuteafd_core::remote_arena::{EngramColumnAssignment, EngramColumnMap};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Checkpoint source layout for one Engram layer (`layer 1` or `layer 14`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngramLayerSource {
    /// Separate weight and scale tables packed into interleaved `[weight|scale]` rows.
    Paired {
        encoding: EngramEncoding,
        weights: Vec<TablePart>,
        scales: Vec<TablePart>,
    },
    /// Pre-interleaved `[weight|scale]` rows (`strided_*` checkpoint).
    Interleaved {
        encoding: EngramEncoding,
        rows: Vec<TablePart>,
    },
}

impl EngramLayerSource {
    pub fn encoding(&self) -> EngramEncoding {
        match self {
            Self::Paired { encoding, .. } | Self::Interleaved { encoding, .. } => *encoding,
        }
    }

    pub fn is_interleaved(&self) -> bool {
        matches!(self, Self::Interleaved { .. })
    }

    /// Derives source part descriptors from an already-opened [`EngramTable`].
    pub fn from_engram_table(table: &EngramTable) -> Self {
        match table.scales() {
            None => Self::Interleaved {
                encoding: table.encoding(),
                rows: table.weights().parts().to_vec(),
            },
            Some(scales) => Self::Paired {
                encoding: table.encoding(),
                weights: table.weights().parts().to_vec(),
                scales: scales.parts().to_vec(),
            },
        }
    }

    /// Derives all Engram layer sources from an [`OfficialV41Catalog`] (supports pre-interleaved
    /// `strided_*` FP8, OG paired FP8, and OG paired NVFP4).
    pub fn from_v41_catalog(catalog: &OfficialV41Catalog) -> Result<Vec<Self>> {
        let layer_ids = &catalog.config().text().engram_layer_ids;
        if layer_ids.is_empty() {
            return Err(invalid("checkpoint has no Engram layer IDs"));
        }
        let mut sources = Vec::with_capacity(layer_ids.len());
        for &layer in layer_ids {
            if catalog.config().strided_engram() {
                let parts = catalog
                    .config()
                    .engram_parts(layer)
                    .iter()
                    .map(|part| {
                        let tensor = catalog.tensor(&part.tensor)?;
                        if tensor.metadata.shape != [part.rows, 264]
                            || tensor.metadata.byte_length != part.rows as u64 * 264
                        {
                            return Err(invalid("strided Engram part shape or length mismatch"));
                        }
                        Ok(TablePart {
                            path: catalog.snapshot().join(&tensor.shard),
                            offset: tensor.metadata.byte_offset,
                            rows: part.rows as u64,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                sources.push(Self::Interleaved {
                    encoding: EngramEncoding::Fp8,
                    rows: parts,
                });
            } else {
                let w_tensor = catalog.tensor(&format!("layers.{layer}.engram.embed.weight"))?;
                let s_tensor = catalog.tensor(&format!("layers.{layer}.engram.embed.scale"))?;
                if w_tensor.metadata.shape.len() != 2 || s_tensor.metadata.shape.len() != 2 {
                    return Err(invalid("Engram weight/scale tensors must be 2-D"));
                }
                if w_tensor.metadata.shape[0] != s_tensor.metadata.shape[0] {
                    return Err(invalid("Engram weight and scale row counts differ"));
                }
                let encoding = match (w_tensor.metadata.shape[1], s_tensor.metadata.shape[1]) {
                    (256, 8) => EngramEncoding::Fp8,
                    (128, 16) => EngramEncoding::Nvfp4,
                    _ => return Err(invalid("unsupported Engram weight/scale row widths")),
                };
                let rows = w_tensor.metadata.shape[0] as u64;
                if w_tensor.metadata.byte_length != mul(rows, encoding.weight_bytes() as u64)?
                    || s_tensor.metadata.byte_length != mul(rows, encoding.scale_bytes() as u64)?
                {
                    return Err(invalid("Engram tensor byte length differs from rows * width"));
                }
                sources.push(Self::Paired {
                    encoding,
                    weights: vec![TablePart {
                        path: catalog.snapshot().join(&w_tensor.shard),
                        offset: w_tensor.metadata.byte_offset,
                        rows,
                    }],
                    scales: vec![TablePart {
                        path: catalog.snapshot().join(&s_tensor.shard),
                        offset: s_tensor.metadata.byte_offset,
                        rows,
                    }],
                });
            }
        }
        Ok(sources)
    }

    pub fn total_rows(&self) -> Result<u64> {
        match self {
            Self::Interleaved { rows, .. } => sum_part_rows(rows),
            Self::Paired {
                weights, scales, ..
            } => {
                let w_rows = sum_part_rows(weights)?;
                let s_rows = sum_part_rows(scales)?;
                if w_rows != s_rows {
                    return Err(invalid("Engram paired weight and scale row counts differ"));
                }
                Ok(w_rows)
            }
        }
    }

    /// Unique source shard paths referenced by this layer.
    pub fn shard_paths(&self) -> Vec<&Path> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        let slices: [&[TablePart]; 2] = match self {
            Self::Interleaved { rows, .. } => [rows.as_slice(), &[]],
            Self::Paired { weights, scales, .. } => [weights.as_slice(), scales.as_slice()],
        };
        for parts in slices {
            for part in parts {
                if seen.insert(part.path.as_path()) {
                    out.push(part.path.as_path());
                }
            }
        }
        out
    }
}

fn sum_part_rows(parts: &[TablePart]) -> Result<u64> {
    if parts.is_empty() {
        return Err(invalid("Engram source has zero parts"));
    }
    let mut total = 0u64;
    for part in parts {
        if part.rows == 0 {
            return Err(invalid("Engram source part has zero rows"));
        }
        total = add(total, part.rows)?;
    }
    Ok(total)
}

/// Logical role of one SparkNest host-arena push pass for Remote Engram.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramPushPassKind {
    /// Single contiguous pass for pre-interleaved checkpoints.
    Interleaved,
    /// Pass 1 of OG non-strided checkpoints: strided weight bytes at `+0`, `dst_stride = row_bytes`.
    Weights,
    /// Pass 2 of OG non-strided checkpoints: strided scale bytes at `+weight_bytes`, `dst_stride = row_bytes`.
    Scales,
}

/// One validated SparkNest push pass targeting the Spark Engram host arena.
#[derive(Debug)]
pub struct EngramPushPass {
    pub kind: EngramPushPassKind,
    pub plan: CheckedPlan,
}

/// Complete SparkNest host-arena push plan for Remote Engram across all Spark ranks.
#[derive(Debug)]
pub struct EngramHostPushPlan {
    pub encoding: EngramEncoding,
    pub interleaved: bool,
    pub per_rank_arena_bytes: u64,
    pub passes: Vec<EngramPushPass>,
}

impl EngramHostPushPlan {
    /// Total bytes delivered to `rank` across all passes (matches `EngramColumnMap::rank_used_bytes`).
    pub fn rank_total_bytes(&self, rank: usize) -> u64 {
        self.passes
            .iter()
            .filter_map(|pass| pass.plan.totals.rank_bytes.get(rank).copied())
            .sum()
    }

    /// Total payload bytes across all passes and ranks.
    pub fn total_bytes(&self) -> u64 {
        self.passes
            .iter()
            .flat_map(|pass| pass.plan.totals.rank_bytes.iter().copied())
            .sum()
    }
}

/// Selected Spark Remote Engram fill route: SparkNest host-push when available, or M2c
/// coordinator one-sided `RDMA_WRITE` fallback for non-SparkNest / local disk / HF snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngramFillRoute {
    SparkNestPush { mount: PathBuf, host: String },
    CoordinatorRdmaWrite { reason: String },
}

/// Selects between SparkNest host-destination push and M2c coordinator `RDMA_WRITE` fallback
/// using the live SparkNest namespace and shard xattrs.
pub fn select_engram_fill_route(
    snapshot: &Path,
    layers: &[EngramLayerSource],
) -> std::io::Result<EngramFillRoute> {
    select_engram_fill_route_with(
        snapshot,
        layers,
        crate::push_load::namespace(snapshot),
        crate::push_load::is_push_shard,
    )
}

/// Injectable variant of [`select_engram_fill_route`] for deterministic CPU tests.
pub fn select_engram_fill_route_with(
    snapshot: &Path,
    layers: &[EngramLayerSource],
    namespace: std::io::Result<(PathBuf, String)>,
    mut is_push_shard: impl FnMut(&Path) -> bool,
) -> std::io::Result<EngramFillRoute> {
    let Some((mount, host)) = crate::push_load::required_namespace(snapshot, namespace)? else {
        return Ok(EngramFillRoute::CoordinatorRdmaWrite {
            reason: "snapshot is not inside a SparkNest namespace".into(),
        });
    };
    if layers.is_empty() {
        return Ok(EngramFillRoute::CoordinatorRdmaWrite {
            reason: "no Engram layers configured for push".into(),
        });
    }
    let mut shard_count = 0usize;
    for layer in layers {
        for shard in layer.shard_paths() {
            shard_count += 1;
            if !is_push_shard(shard) {
                return Ok(EngramFillRoute::CoordinatorRdmaWrite {
                    reason: format!(
                        "Engram shard {} is not a SparkNest push shard",
                        shard.display()
                    ),
                });
            }
        }
    }
    if shard_count == 0 {
        return Ok(EngramFillRoute::CoordinatorRdmaWrite {
            reason: "no Engram source shards present".into(),
        });
    }
    Ok(EngramFillRoute::SparkNestPush { mount, host })
}

impl Builder {
    /// Emits source-to-host-arena entries for one [`EngramColumnAssignment`] from ordered
    /// [`TablePart`] slices:
    /// - When `row_width == dst_row_stride && dst_field_offset == 0` (pre-interleaved), emits a
    ///   contiguous pattern (`Builder::contiguous`).
    /// - When `row_width < dst_row_stride` (OG non-strided weight or scale field), emits a
    ///   strided pattern (`run = row_width`, `src_stride = row_width`, `dst_stride = dst_row_stride`)
    ///   at `col.remote_base_offset + dst_field_offset`.
    pub fn engram_column(
        &mut self,
        parts: &[TablePart],
        col: &EngramColumnAssignment,
        row_width: u32,
        dst_field_offset: u64,
        dst_row_stride: u64,
    ) -> Result<()> {
        if col.row_count == 0 || row_width == 0 || dst_row_stride == 0 {
            return Err(invalid("Engram column push requires positive rows, width, and stride"));
        }
        let width_u64 = u64::from(row_width);
        if add(dst_field_offset, width_u64)? > dst_row_stride {
            return Err(invalid("Engram field exceeds packed row stride"));
        }
        if col.byte_len != mul(col.row_count, dst_row_stride)? {
            return Err(invalid("Engram column byte_len differs from row_count * row_stride"));
        }
        let rank = u32::try_from(col.rank).map_err(|_| invalid("Engram rank exceeds u32"))?;
        let col_end = add(col.row_start, col.row_count)?;
        let mut part_start = 0u64;
        let mut covered_rows = 0u64;

        for part in parts {
            if part.rows == 0 {
                return Err(invalid("Engram source part has zero rows"));
            }
            let part_end = add(part_start, part.rows)?;
            let overlap_start = col.row_start.max(part_start);
            let overlap_end = col_end.min(part_end);
            if overlap_start < overlap_end {
                let slice_rows = overlap_end - overlap_start;
                let part_local_row = overlap_start - part_start;
                let col_local_row = overlap_start - col.row_start;
                let source = Source {
                    path: part.path.clone(),
                    offset: part.offset,
                    bytes: mul(part.rows, width_u64)?,
                };
                let mut done = 0u64;
                while done < slice_rows {
                    let take = (slice_rows - done).min(u64::from(u32::MAX));
                    let src_rel = mul(add(part_local_row, done)?, width_u64)?;
                    let dst_off = add(
                        add(
                            col.remote_base_offset,
                            mul(add(col_local_row, done)?, dst_row_stride)?,
                        )?,
                        dst_field_offset,
                    )?;
                    let dst_extent = add(mul(take - 1, dst_row_stride)?, width_u64)?;
                    self.rows(
                        &source,
                        src_rel,
                        take as u32,
                        row_width,
                        width_u64,
                        dst_row_stride,
                        Destination {
                            rank,
                            offset: dst_off,
                            bytes: dst_extent,
                        },
                    )?;
                    done += take;
                }
                covered_rows = add(covered_rows, slice_rows)?;
            }
            part_start = part_end;
        }

        if covered_rows != col.row_count {
            return Err(invalid("Engram source parts do not cover assigned column rows"));
        }
        Ok(())
    }
}

/// Builds a checked SparkNest host-arena push plan for all Engram layers and Spark ranks in
/// `column_map` (Decision #163).
pub fn build_engram_host_push_plan(
    mount: &Path,
    column_map: &EngramColumnMap,
    layers: &[EngramLayerSource],
) -> Result<EngramHostPushPlan> {
    if layers.len() != column_map.num_layers() {
        return Err(BuildError::Layout(format!(
            "Engram source layer count {} differs from column map layer count {}",
            layers.len(),
            column_map.num_layers()
        )));
    }
    let encoding = layers[0].encoding();
    let interleaved = layers[0].is_interleaved();
    let row_bytes = encoding.row_bytes();
    if row_bytes != column_map.row_bytes() {
        return Err(BuildError::Layout(format!(
            "Engram encoding {encoding:?} row width {row_bytes} differs from column map row_bytes {}",
            column_map.row_bytes()
        )));
    }
    for (layer_idx, layer) in layers.iter().enumerate() {
        if layer.encoding() != encoding {
            return Err(BuildError::Layout(format!(
                "Engram layer {layer_idx} encoding {:?} differs from layer 0 encoding {encoding:?}",
                layer.encoding()
            )));
        }
        if layer.is_interleaved() != interleaved {
            return Err(BuildError::Layout(format!(
                "Engram layer {layer_idx} mixes interleaved and paired source layouts"
            )));
        }
        let expected_rows = column_map
            .layer_rows(layer_idx)
            .ok_or_else(|| invalid("missing column map layer row count"))?;
        let actual_rows = layer.total_rows()?;
        if actual_rows != expected_rows {
            return Err(BuildError::Layout(format!(
                "Engram layer {layer_idx} has {actual_rows} rows, column map expects {expected_rows}"
            )));
        }
    }

    let per_rank_arena_bytes = column_map.per_rank_arena_bytes() as u64;
    let arenas = vec![per_rank_arena_bytes; column_map.num_ranks()];
    let row_bytes_u64 = row_bytes as u64;

    let passes = if interleaved {
        let mut builder = Builder::new(mount, arenas);
        let row_width = u32::try_from(row_bytes).map_err(|_| invalid("row_bytes exceeds u32"))?;
        for col in column_map.all_columns() {
            let EngramLayerSource::Interleaved { rows, .. } = &layers[col.layer] else {
                unreachable!("validated uniform interleaved layout");
            };
            builder.engram_column(rows, col, row_width, 0, row_bytes_u64)?;
        }
        let plan = builder.finish()?;
        vec![EngramPushPass {
            kind: EngramPushPassKind::Interleaved,
            plan,
        }]
    } else {
        let weight_bytes = encoding.weight_bytes();
        let scale_bytes = encoding.scale_bytes();
        let weight_u32 =
            u32::try_from(weight_bytes).map_err(|_| invalid("weight_bytes exceeds u32"))?;
        let scale_u32 =
            u32::try_from(scale_bytes).map_err(|_| invalid("scale_bytes exceeds u32"))?;
        let mut weight_builder = Builder::new(mount, arenas.clone());
        let mut scale_builder = Builder::new(mount, arenas);
        for col in column_map.all_columns() {
            let EngramLayerSource::Paired {
                weights, scales, ..
            } = &layers[col.layer]
            else {
                unreachable!("validated uniform paired layout");
            };
            weight_builder.engram_column(weights, col, weight_u32, 0, row_bytes_u64)?;
            scale_builder.engram_column(
                scales,
                col,
                scale_u32,
                weight_bytes as u64,
                row_bytes_u64,
            )?;
        }
        vec![
            EngramPushPass {
                kind: EngramPushPassKind::Weights,
                plan: weight_builder.finish()?,
            },
            EngramPushPass {
                kind: EngramPushPassKind::Scales,
                plan: scale_builder.finish()?,
            },
        ]
    };

    let result = EngramHostPushPlan {
        encoding,
        interleaved,
        per_rank_arena_bytes,
        passes,
    };

    // Fail-closed accounting invariant: total planned bytes per rank MUST equal `rank_used_bytes`.
    for rank in 0..column_map.num_ranks() {
        let expected = column_map.rank_used_bytes(rank).unwrap_or(0);
        let planned = result.rank_total_bytes(rank);
        if planned != expected {
            return Err(BuildError::Layout(format!(
                "Engram push plan rank {rank} total {planned} B differs from column map {expected} B"
            )));
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MappedTable, RowFormat};
    use cuteafd_core::DType;
    use cuteafd_core::remote_arena::{ENGRAM_FP8_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES};
    use nest_push::plan::{Dim, Steps};

    fn write_bytes(path: &Path, bytes: &[u8]) {
        std::fs::write(path, bytes).unwrap();
    }

    fn replay_passes_for_rank(
        mount: &Path,
        plan: &EngramHostPushPlan,
        rank: u32,
        arena_len: usize,
    ) -> Vec<u8> {
        let mut arena = vec![0u8; arena_len];
        for pass in &plan.passes {
            for entry in pass.plan.plan.entries.iter().filter(|e| e.rank == rank) {
                let file_path = mount.join(&pass.plan.plan.files[entry.file as usize]);
                let source = std::fs::read(&file_path).unwrap();
                let pattern = &pass.plan.plan.patterns[entry.pattern as usize];
                for (src, dst) in pattern.runs() {
                    let s0 = (entry.src_base + src) as usize;
                    let s1 = s0 + pattern.run as usize;
                    let d0 = (entry.dst_base + dst) as usize;
                    let d1 = d0 + pattern.run as usize;
                    arena[d0..d1].copy_from_slice(&source[s0..s1]);
                }
            }
        }
        arena
    }

    #[test]
    fn paired_fp8_and_nvfp4_plans_match_m2c_row_packer_byte_for_byte_across_ranks() {
        let dir = tempfile::tempdir().unwrap();
        let layer_cols: [&[u64]; 2] = [&[5, 7, 3, 6], &[4, 8, 2, 5]];

        for (encoding, row_bytes, w_dtype, s_dtype) in [
            (
                EngramEncoding::Fp8,
                ENGRAM_FP8_ROW_BYTES,
                DType::F8E4M3,
                DType::F8E8M0,
            ),
            (
                EngramEncoding::Nvfp4,
                ENGRAM_NVFP4_ROW_BYTES,
                DType::U8,
                DType::F8E4M3,
            ),
        ] {
            let map = EngramColumnMap::from_layer_columns(&layer_cols, row_bytes, 3).unwrap();
            let w_bytes = encoding.weight_bytes();
            let s_bytes = encoding.scale_bytes();
            let mut tables = Vec::new();
            let mut sources = Vec::new();

            for layer in 0..2 {
                let rows = map.layer_rows(layer).unwrap();
                let w_path = dir.path().join(format!("{encoding:?}_l{layer}_w.bin"));
                let s_path = dir.path().join(format!("{encoding:?}_l{layer}_s.bin"));
                // Non-zero leading header padding inside each shard file to exercise `part.offset`.
                let w_hdr = 64usize;
                let s_hdr = 32usize;
                let mut w_data = vec![0xEEu8; w_hdr + rows as usize * w_bytes];
                let mut s_data = vec![0xDDu8; s_hdr + rows as usize * s_bytes];
                for r in 0..rows as usize {
                    for b in 0..w_bytes {
                        w_data[w_hdr + r * w_bytes + b] =
                            ((layer * 97 + r * 31 + b * 7 + 1) % 251) as u8;
                    }
                    for b in 0..s_bytes {
                        s_data[s_hdr + r * s_bytes + b] =
                            ((layer * 53 + r * 19 + b * 13 + 3) % 241) as u8;
                    }
                }
                write_bytes(&w_path, &w_data);
                write_bytes(&s_path, &s_data);

                // SAFETY: immutable temp files outlive the MappedTables in this test.
                let wt = unsafe {
                    MappedTable::single(&w_path, w_hdr as u64, rows, RowFormat::of(w_dtype.clone(), w_bytes).unwrap())
                        .unwrap()
                };
                let st = unsafe {
                    MappedTable::single(&s_path, s_hdr as u64, rows, RowFormat::of(s_dtype.clone(), s_bytes).unwrap())
                        .unwrap()
                };
                let table = match encoding {
                    EngramEncoding::Fp8 => EngramTable::new(wt, st).unwrap(),
                    EngramEncoding::Nvfp4 => EngramTable::new_nvfp4(wt, st, 0.25).unwrap(),
                };
                sources.push(EngramLayerSource::from_engram_table(&table));
                tables.push(table);
            }

            let push_plan = build_engram_host_push_plan(dir.path(), &map, &sources).unwrap();
            assert!(!push_plan.interleaved);
            assert_eq!(push_plan.encoding, encoding);
            assert_eq!(push_plan.passes.len(), 2);
            assert_eq!(push_plan.passes[0].kind, EngramPushPassKind::Weights);
            assert_eq!(push_plan.passes[1].kind, EngramPushPassKind::Scales);

            // Verify exact strided Pattern shapes emitted for weights and scales.
            for pat in &push_plan.passes[0].plan.plan.patterns {
                assert_eq!(pat.run as usize, w_bytes);
                assert_eq!(pat.dims.len(), 1);
                assert_eq!(pat.dims[0].src_stride as usize, w_bytes);
                assert_eq!(pat.dims[0].dst_stride as usize, row_bytes);
                assert!(matches!(pat.dims[0].steps, Steps::Count(_)));
            }
            for pat in &push_plan.passes[1].plan.plan.patterns {
                assert_eq!(pat.run as usize, s_bytes);
                assert_eq!(pat.dims.len(), 1);
                assert_eq!(pat.dims[0].src_stride as usize, s_bytes);
                assert_eq!(pat.dims[0].dst_stride as usize, row_bytes);
                assert!(matches!(pat.dims[0].steps, Steps::Count(_)));
            }

            // Replay all ranks and verify every single row matches M2c `EngramTable::pack_row_range`
            // at exact `EngramColumnMap::locate(layer, row)` offsets!
            let rank_arenas: Vec<Vec<u8>> = (0..3u32)
                .map(|r| {
                    let used = map.rank_used_bytes(r as usize).unwrap() as usize;
                    replay_passes_for_rank(dir.path(), &push_plan, r, used)
                })
                .collect();

            for layer in 0..2 {
                let rows = map.layer_rows(layer).unwrap();
                let mut m2c_packed = vec![0u8; rows as usize * row_bytes];
                tables[layer]
                    .pack_row_range(0, rows as usize, &mut m2c_packed, false)
                    .unwrap();
                for row in 0..rows {
                    let loc = map.locate(layer, row).unwrap();
                    let off = loc.remote_offset as usize;
                    let actual = &rank_arenas[loc.rank][off..off + row_bytes];
                    let expected =
                        &m2c_packed[row as usize * row_bytes..(row as usize + 1) * row_bytes];
                    assert_eq!(
                        actual, expected,
                        "{encoding:?} layer {layer} row {row} (rank {}, off {off}) mismatch",
                        loc.rank
                    );
                }
            }
        }
    }

    #[test]
    fn pre_interleaved_multipart_plan_emits_single_contiguous_pass_matching_m2c_packer() {
        let dir = tempfile::tempdir().unwrap();
        // Layer 0 split across two shards mid-column (7 + 9 = 16 rows over columns [5, 6, 5]).
        let layer_cols: [&[u64]; 1] = [&[5, 6, 5]];
        let map = EngramColumnMap::from_layer_columns(&layer_cols, ENGRAM_FP8_ROW_BYTES, 2).unwrap();

        let p0_path = dir.path().join("strided_00000.bin");
        let p1_path = dir.path().join("strided_00001.bin");
        let make_rows = |start_row: usize, count: usize| -> Vec<u8> {
            let mut buf = vec![0u8; count * ENGRAM_FP8_ROW_BYTES];
            for i in 0..count {
                let r = start_row + i;
                for b in 0..ENGRAM_FP8_ROW_BYTES {
                    buf[i * ENGRAM_FP8_ROW_BYTES + b] = ((r * 37 + b * 11 + 5) % 251) as u8;
                }
            }
            buf
        };
        write_bytes(&p0_path, &make_rows(0, 7));
        write_bytes(&p1_path, &make_rows(7, 9));

        let parts = vec![
            TablePart {
                path: p0_path,
                offset: 0,
                rows: 7,
            },
            TablePart {
                path: p1_path,
                offset: 0,
                rows: 9,
            },
        ];
        // SAFETY: immutable temp files live for this test.
        let mt = unsafe {
            MappedTable::open(&parts, RowFormat::of(DType::U8, ENGRAM_FP8_ROW_BYTES).unwrap())
                .unwrap()
        };
        let table = EngramTable::new_strided(mt).unwrap();
        let sources = vec![EngramLayerSource::from_engram_table(&table)];
        let plan = build_engram_host_push_plan(dir.path(), &map, &sources).unwrap();
        assert!(plan.interleaved);
        assert_eq!(plan.passes.len(), 1);
        assert_eq!(plan.passes[0].kind, EngramPushPassKind::Interleaved);
        // Contiguous entries have zero strided dims (single contiguous run per slice).
        for pat in &plan.passes[0].plan.plan.patterns {
            assert!(pat.dims.is_empty(), "expected contiguous run, got {pat:?}");
        }

        let mut expected_all = vec![0u8; 16 * ENGRAM_FP8_ROW_BYTES];
        table.pack_row_range(0, 16, &mut expected_all, false).unwrap();

        let arenas: Vec<Vec<u8>> = (0..2u32)
            .map(|r| {
                replay_passes_for_rank(
                    dir.path(),
                    &plan,
                    r,
                    map.rank_used_bytes(r as usize).unwrap() as usize,
                )
            })
            .collect();
        for row in 0..16u64 {
            let loc = map.locate(0, row).unwrap();
            let off = loc.remote_offset as usize;
            assert_eq!(
                &arenas[loc.rank][off..off + ENGRAM_FP8_ROW_BYTES],
                &expected_all[row as usize * ENGRAM_FP8_ROW_BYTES
                    ..(row as usize + 1) * ENGRAM_FP8_ROW_BYTES]
            );
        }
    }

    #[test]
    fn route_selection_uses_sparknest_push_or_falls_back_to_coordinator_rdma_write() {
        let dir = tempfile::tempdir().unwrap();
        let shard_a = dir.path().join("a.safetensors");
        let shard_b = dir.path().join("b.safetensors");
        write_bytes(&shard_a, &[0u8; 16]);
        write_bytes(&shard_b, &[0u8; 16]);
        let layers = vec![EngramLayerSource::Paired {
            encoding: EngramEncoding::Fp8,
            weights: vec![TablePart {
                path: shard_a.clone(),
                offset: 0,
                rows: 1,
            }],
            scales: vec![TablePart {
                path: shard_b.clone(),
                offset: 0,
                rows: 1,
            }],
        }];

        // Non-SparkNest existing directory -> clean fallback to CoordinatorRdmaWrite.
        let non_ns = select_engram_fill_route_with(
            dir.path(),
            &layers,
            Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "not a SparkNest namespace",
            )),
            |_| true,
        )
        .unwrap();
        assert!(matches!(non_ns, EngramFillRoute::CoordinatorRdmaWrite { .. }));

        // SparkNest namespace where one shard lacks xattr -> clean fallback to CoordinatorRdmaWrite.
        let partial = select_engram_fill_route_with(
            dir.path(),
            &layers,
            Ok((dir.path().to_path_buf(), "spark0".into())),
            |p| p == shard_a.as_path(),
        )
        .unwrap();
        assert!(matches!(partial, EngramFillRoute::CoordinatorRdmaWrite { .. }));

        // SparkNest namespace where all shards are pushable -> SparkNestPush!
        let push = select_engram_fill_route_with(
            dir.path(),
            &layers,
            Ok((dir.path().to_path_buf(), "spark0".into())),
            |_| true,
        )
        .unwrap();
        assert_eq!(
            push,
            EngramFillRoute::SparkNestPush {
                mount: dir.path().to_path_buf(),
                host: "spark0".into(),
            }
        );
    }

    #[test]
    fn invalid_engram_push_plan_inputs_and_overlapping_patterns_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("data.bin");
        write_bytes(&file, &[0u8; 4096]);
        let cols: [&[u64]; 1] = [&[4]];
        let map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 2).unwrap();

        // Row count mismatch fails closed.
        let bad_rows = vec![EngramLayerSource::Interleaved {
            encoding: EngramEncoding::Fp8,
            rows: vec![TablePart {
                path: file.clone(),
                offset: 0,
                rows: 3,
            }],
        }];
        assert!(build_engram_host_push_plan(dir.path(), &map, &bad_rows).is_err());

        // Encoding row width mismatch (NVFP4 source against FP8 map) fails closed.
        let bad_enc = vec![EngramLayerSource::Interleaved {
            encoding: EngramEncoding::Nvfp4,
            rows: vec![TablePart {
                path: file.clone(),
                offset: 0,
                rows: 4,
            }],
        }];
        assert!(build_engram_host_push_plan(dir.path(), &map, &bad_enc).is_err());

        // Single Plan attempting overlapping strided weight+scale entries is rejected by Plan::check.
        let mut builder = Builder::new(dir.path(), vec![4096]);
        let col = map.layer_columns(0).unwrap()[0];
        let part = TablePart {
            path: file,
            offset: 0,
            rows: 4,
        };
        builder
            .engram_column(std::slice::from_ref(&part), &col, 256, 0, 264)
            .unwrap();
        builder
            .engram_column(std::slice::from_ref(&part), &col, 8, 256, 264)
            .unwrap();
        let err = builder.finish().unwrap_err();
        assert!(
            matches!(err, BuildError::Check(nest_push::plan::PlanError::Overlap(0, 1, 0))),
            "expected Overlap error, got {err:?}"
        );

        // Strided pattern whose stride is smaller than run fails closed in Builder::rows.
        let _ = Dim {
            steps: Steps::Count(2),
            src_stride: 256,
            dst_stride: 200,
        };
        let mut b2 = Builder::new(dir.path(), vec![4096]);
        let bad_col = EngramColumnAssignment {
            byte_len: 4 * 264,
            ..col
        };
        assert!(b2.engram_column(&[part], &bad_col, 256, 20, 264).is_err());
    }
}
