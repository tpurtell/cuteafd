//! SparkNest host-arena push plans and Spark-local parallel loaders for Remote Engram
//! (Decision #163, Item #570).
//!
//! Both routes populate the exact same 2 MiB THP Spark host arena layout defined by
//! [`cuteafd_core::remote_arena::EngramColumnMap`] (`[weight|scale]` packed rows: FP8 `256+8=264 B`,
//! NVFP4 `128+16=144 B`) with zero coordinator data plane involvement:
//!
//! - **Pre-interleaved checkpoints (`strided_*`)**:
//!   - SparkNest (`EngramLoadRoute::SparkNestPush`): emits a single 100% contiguous
//!     [`CheckedPlan`] directly into the Spark host arena (zero interleave copy).
//!   - Local/NFS mount (`EngramLoadRoute::SparkLocalMount`): parallel positioned `pread`
//!     directly into the Spark host arena (zero temp buffer, zero interleave copy).
//! - **OG paired checkpoints (`weight` + `scale` stored separately)**:
//!   - SparkNest (`EngramLoadRoute::SparkNestPush`): partitions each column into disjoint
//!     `ENGRAM_PAIRED_BLOCK_ROWS`-row blocks laid out contiguously as `[W_block | S_block]` inside
//!     the column's final arena slice and transfers them in a **single** 100% contiguous SparkNest
//!     pass (eliminating per-row strided fragment overhead), followed by multi-core in-place block
//!     interleaving with bounded per-thread scale scratch (`4 MiB` FP8 / `8 MiB` NVFP4 per thread).
//!   - Local/NFS mount (`EngramLoadRoute::SparkLocalMount`): opens and validates every required
//!     shard upfront (failing closed by shard path on any missing/truncated file), then reads
//!     contiguous weight/scale chunks in parallel with `POSIX_FADV_DONTNEED` cache drop and
//!     interleaves directly into the Spark host arena in a single write pass.

use super::{BuildError, Builder, CheckedPlan, Destination, Result, Source, add, invalid, mul};
use cuteafd_loader_io::TablePart;
use crate::{EngramEncoding, EngramTable, OfficialV41Catalog};
use anyhow::{Context, ensure};
use cuteafd_core::remote_arena::{EngramColumnAssignment, EngramColumnMap};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Rows per contiguous `[W_block | S_block]` block in paired SparkNest host-arena push plans.
///
/// At 524,288 rows (512 Ki):
/// - FP8: `128 MiB` contiguous weights + `4 MiB` contiguous scales per block (`4 MiB` per-thread
///   scratch during parallel in-place interleave, `<= 64 MiB` transient across 16 threads, and
///   ~3,072 total contiguous SparkNest plan entries across 4 Sparks).
/// - NVFP4: `64 MiB` contiguous weights + `8 MiB` contiguous scales per block (`8 MiB` scratch).
pub const ENGRAM_PAIRED_BLOCK_ROWS: u64 = 524_288;

/// Rows per sub-chunk when reading paired shards directly from local disk / NFS on a Spark worker
/// (`4 MiB` weights + `128 KiB` scales per thread for FP8; `2 MiB` + `256 KiB` for NVFP4).
pub const ENGRAM_LOCAL_READ_CHUNK_ROWS: usize = 16_384;

/// Chunk size (bytes) for direct contiguous pre-interleaved (`strided_*`) local reads before
/// issuing `POSIX_FADV_DONTNEED`.
const ENGRAM_LOCAL_INTERLEAVED_READ_BYTES: usize = 8 * 1024 * 1024;

/// Upper bound on concurrent Spark CPU worker threads for Engram parallel interleave / local read,
/// keeping transient scratch tightly bounded (`<= 64 MiB` FP8 / `<= 128 MiB` NVFP4 SparkNest
/// interleave, `<= 66 MiB` mount).
pub const ENGRAM_MAX_LOAD_THREADS: usize = 16;

/// Checkpoint source layout for one per-token Engram / PLE layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngramRowSource {
    /// Separate weight and scale planes packed into interleaved `[weight|scale]` rows
    /// (e.g. DeepSeek V4.1 OG FP8 `256+8=264 B` and NVFP4 `128+16=144 B`).
    Paired {
        weight_bytes: usize,
        scale_bytes: usize,
        weights: Vec<TablePart>,
        scales: Vec<TablePart>,
    },
    /// Single-plane contiguous rows already stored in final wire/arena row layout
    /// (e.g. DeepSeek V4.1 strided FP8 `264 B`, Hy4 Flash FP8 `100 B`,
    /// Qwen4 MoE FP8 `128 B`, Qwen4 Flash Next FP8 `160 B` / BF16 `320 B`).
    SinglePlane {
        row_bytes: usize,
        parts: Vec<TablePart>,
    },
}

/// Backwards-compatible alias for [`EngramRowSource`].
pub type EngramLayerSource = EngramRowSource;

impl EngramRowSource {
    /// Total bytes per packed row stored in the Spark RemoteArena.
    pub fn row_bytes(&self) -> usize {
        match self {
            Self::Paired {
                weight_bytes,
                scale_bytes,
                ..
            } => weight_bytes.saturating_add(*scale_bytes),
            Self::SinglePlane { row_bytes, .. } => *row_bytes,
        }
    }

    /// `(weight_bytes, scale_bytes)` for paired sources, or `None` for single-plane sources.
    pub fn paired_widths(&self) -> Option<(usize, usize)> {
        match self {
            Self::Paired {
                weight_bytes,
                scale_bytes,
                ..
            } => Some((*weight_bytes, *scale_bytes)),
            Self::SinglePlane { .. } => None,
        }
    }

    pub fn is_single_plane(&self) -> bool {
        matches!(self, Self::SinglePlane { .. })
    }

    pub fn is_interleaved(&self) -> bool {
        self.is_single_plane()
    }

    /// Derives source part descriptors from an already-opened [`EngramTable`].
    pub fn from_engram_table(table: &EngramTable) -> Self {
        match table.scales() {
            None => Self::SinglePlane {
                row_bytes: table.row_width(),
                parts: table.weights().parts().to_vec(),
            },
            Some(scales) => Self::Paired {
                weight_bytes: table.weights().row_bytes(),
                scale_bytes: scales.row_bytes(),
                weights: table.weights().parts().to_vec(),
                scales: scales.parts().to_vec(),
            },
        }
    }

    /// Derives a single-plane source from an already-opened [`cuteafd_loader_io::MappedTable`].
    pub fn from_mapped_table(table: &cuteafd_loader_io::MappedTable) -> Self {
        Self::SinglePlane {
            row_bytes: table.row_bytes(),
            parts: table.parts().to_vec(),
        }
    }

    /// Derives a paired Engram source from a validated FITQ 2.0 lookup-table record
    /// (`int8row` `256+2=258 B` or `packedrow (fq6)` `192+2=194 B`).
    pub fn from_fitq2_record(
        snapshot: &Path,
        name: &str,
        record: &cuteafd_loader_io::formats::fitq2::Record,
    ) -> Result<Self> {
        let &[rows, cols] = record.shape.as_slice() else {
            return Err(BuildError::Layout(format!(
                "{name}: FITQ 2.0 Engram record requires 2-D shape"
            )));
        };
        if rows == 0 || cols != 256 {
            return Err(BuildError::Layout(format!(
                "{name}: V4.1 FITQ 2.0 Engram requires positive rows and width 256, found [{rows}, {cols}]"
            )));
        }
        let rows_u64 = rows as u64;
        let shard_path = snapshot.join(&record.shard);
        let scale = record
            .parts
            .get("scale")
            .ok_or_else(|| BuildError::Layout(format!("{name}: missing FITQ 2.0 scale part")))?;
        if scale.shape != [rows] || scale.byte_length != mul(rows_u64, 2)? {
            return Err(BuildError::Layout(format!(
                "{name}: invalid FITQ 2.0 scale shape or byte length"
            )));
        }
        let (encoding, data) = match &record.kind {
            cuteafd_loader_io::formats::fitq2::Kind::Int8Row => {
                let u8_part = record
                    .parts
                    .get("u8")
                    .ok_or_else(|| BuildError::Layout(format!("{name}: missing FITQ 2.0 int8row u8 part")))?;
                if u8_part.shape != [rows, 256] || u8_part.byte_length != mul(rows_u64, 256)? {
                    return Err(BuildError::Layout(format!(
                        "{name}: invalid FITQ 2.0 int8row u8 shape or byte length"
                    )));
                }
                (EngramEncoding::Int8Row, u8_part)
            }
            cuteafd_loader_io::formats::fitq2::Kind::PackedRow { marker, unit_bits } => {
                if *marker != cuteafd_loader_io::formats::fitq2::FITQ2_FQ6_MARKER
                    || *unit_bits != cuteafd_loader_io::formats::fitq2::FITQ2_FQ6_UNIT_BITS
                {
                    return Err(BuildError::Layout(format!(
                        "{name}: unsupported FITQ 2.0 packedrow code/unit (marker={marker}, unit=0x{unit_bits:08x})"
                    )));
                }
                let streams = record
                    .parts
                    .get("streams")
                    .ok_or_else(|| BuildError::Layout(format!("{name}: missing FITQ 2.0 packedrow streams part")))?;
                if streams.shape != [rows, 48] || streams.byte_length != mul(rows_u64, 192)? {
                    return Err(BuildError::Layout(format!(
                        "{name}: invalid FITQ 2.0 packedrow streams shape or byte length"
                    )));
                }
                (EngramEncoding::PackedRowFq6, streams)
            }
            other => {
                return Err(BuildError::Layout(format!(
                    "{name}: unsupported FITQ 2.0 Engram record kind {other:?}"
                )));
            }
        };
        Ok(Self::Paired {
            weight_bytes: encoding.weight_bytes(),
            scale_bytes: encoding.scale_bytes(),
            weights: vec![TablePart {
                path: shard_path.clone(),
                offset: data.byte_offset,
                rows: rows_u64,
            }],
            scales: vec![TablePart {
                path: shard_path,
                offset: scale.byte_offset,
                rows: rows_u64,
            }],
        })
    }

    /// Derives all Engram layer sources from a validated FITQ 2.0 manifest.
    pub fn from_fitq2_manifest(
        snapshot: &Path,
        manifest: &cuteafd_loader_io::formats::fitq2::Manifest,
        layer_ids: &[usize],
    ) -> Result<Vec<Self>> {
        if layer_ids.is_empty() {
            return Err(invalid("checkpoint has no Engram layer IDs"));
        }
        layer_ids
            .iter()
            .map(|&layer| {
                let name = format!("layers.{layer}.engram.embed.weight");
                let record = manifest
                    .records
                    .get(&name)
                    .ok_or_else(|| BuildError::Layout(format!("missing FITQ 2.0 Engram record {name}")))?;
                Self::from_fitq2_record(snapshot, &name, record)
            })
            .collect()
    }

    /// Derives all Engram layer sources from an [`OfficialV41Catalog`] (supports pre-interleaved
    /// `strided_*` FP8, OG paired FP8, OG paired NVFP4, and standalone FITQ 2.0 `int8row` /
    /// `packedrow (fq6)` lookup tables).
    pub fn from_v41_catalog(catalog: &OfficialV41Catalog) -> Result<Vec<Self>> {
        let layer_ids = &catalog.config().text().engram_layer_ids;
        if layer_ids.is_empty() {
            return Err(invalid("checkpoint has no Engram layer IDs"));
        }
        if let Some(fitq2) = catalog.fitq2() {
            return layer_ids
                .iter()
                .map(|&layer| {
                    let (name, record) = fitq2.engram_records.get(&layer).ok_or_else(|| {
                        BuildError::Layout(format!(
                            "missing FITQ 2.0 Engram record for layer {layer}"
                        ))
                    })?;
                    Self::from_fitq2_record(catalog.snapshot(), name, record)
                })
                .collect();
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
                sources.push(Self::SinglePlane {
                    row_bytes: EngramEncoding::Fp8.row_bytes(),
                    parts,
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
                    weight_bytes: encoding.weight_bytes(),
                    scale_bytes: encoding.scale_bytes(),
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
            Self::SinglePlane { parts, .. } => sum_part_rows(parts),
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
            Self::SinglePlane { parts, .. } => [parts.as_slice(), &[]],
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

/// Logical layout of the single contiguous SparkNest host-arena push pass for Remote Engram.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramPushPassKind {
    /// Pre-interleaved checkpoint (`strided_*`): contiguous `[weight|scale]` rows straight into
    /// the Spark host arena (zero interleave copy).
    Interleaved,
    /// Paired (`weight` + `scale`) checkpoint: each column is partitioned into disjoint
    /// `block_rows`-row blocks pushed contiguously as `[W_block | S_block]` into the column's
    /// final arena slice, then interleaved in place across CPU cores.
    PairedBlocks { block_rows: u64 },
}

/// Complete single-pass SparkNest host-arena push plan for Remote Engram across all Spark ranks.
#[derive(Debug)]
pub struct EngramHostPushPlan {
    pub row_bytes: usize,
    pub paired_widths: Option<(usize, usize)>,
    pub interleaved: bool,
    pub per_rank_arena_bytes: u64,
    pub kind: EngramPushPassKind,
    pub plan: CheckedPlan,
}

impl EngramHostPushPlan {
    /// Total bytes delivered to `rank` (matches `EngramColumnMap::rank_used_bytes`).
    pub fn rank_total_bytes(&self, rank: usize) -> u64 {
        self.plan.totals.rank_bytes.get(rank).copied().unwrap_or(0)
    }

    /// Total payload bytes across all ranks.
    pub fn total_bytes(&self) -> u64 {
        self.plan.totals.rank_bytes.iter().copied().sum()
    }
}

/// Selected Spark-side Remote Engram load route: SparkNest host-destination push when the
/// snapshot and all Engram shards live in a SparkNest namespace, or direct parallel Spark-local
/// reads from each Spark's snapshot mount (local disk / NFS) otherwise.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngramLoadRoute {
    SparkNestPush { mount: PathBuf, host: String },
    SparkLocalMount { reason: String },
}

/// Selects between SparkNest host-destination push and direct Spark-local parallel mount reading
/// using the live SparkNest namespace, shard xattrs, and push socket availability.
pub fn select_engram_load_route(
    snapshot: &Path,
    layers: &[EngramLayerSource],
) -> std::io::Result<EngramLoadRoute> {
    let route = select_engram_load_route_with(
        snapshot,
        layers,
        crate::push_load::namespace(snapshot),
        crate::push_load::is_push_shard,
    )?;
    if matches!(route, EngramLoadRoute::SparkNestPush { .. })
        && !crate::push_load::PushClient::default().socket_available()
    {
        return Ok(EngramLoadRoute::SparkLocalMount {
            reason: "SparkNest push socket is unavailable".into(),
        });
    }
    Ok(route)
}

/// Injectable variant of [`select_engram_load_route`] for deterministic CPU tests.
pub fn select_engram_load_route_with(
    snapshot: &Path,
    layers: &[EngramLayerSource],
    namespace: std::io::Result<(PathBuf, String)>,
    mut is_push_shard: impl FnMut(&Path) -> bool,
) -> std::io::Result<EngramLoadRoute> {
    let Some((mount, host)) = crate::push_load::required_namespace(snapshot, namespace)? else {
        return Ok(EngramLoadRoute::SparkLocalMount {
            reason: "snapshot is not inside a SparkNest namespace".into(),
        });
    };
    if layers.is_empty() {
        return Ok(EngramLoadRoute::SparkLocalMount {
            reason: "no Engram layers configured for push".into(),
        });
    }
    let mut shard_count = 0usize;
    for layer in layers {
        for shard in layer.shard_paths() {
            shard_count += 1;
            if !is_push_shard(shard) {
                return Ok(EngramLoadRoute::SparkLocalMount {
                    reason: format!(
                        "Engram shard {} is not a SparkNest push shard",
                        shard.display()
                    ),
                });
            }
        }
    }
    if shard_count == 0 {
        return Ok(EngramLoadRoute::SparkLocalMount {
            reason: "no Engram source shards present".into(),
        });
    }
    Ok(EngramLoadRoute::SparkNestPush { mount, host })
}

impl Builder {
    /// Emits 100% contiguous entries covering `[row_start, row_start + row_count)` of width
    /// `row_width` from ordered `parts` into `[dst_base, dst_base + row_count * row_width)`.
    fn engram_contiguous_slice(
        &mut self,
        parts: &[TablePart],
        row_start: u64,
        row_count: u64,
        row_width: u64,
        rank: u32,
        dst_base: u64,
    ) -> Result<()> {
        if row_count == 0 || row_width == 0 {
            return Err(invalid("Engram contiguous slice requires positive rows and width"));
        }
        let slice_end = add(row_start, row_count)?;
        let mut part_start = 0u64;
        let mut covered_rows = 0u64;

        for part in parts {
            if part.rows == 0 {
                return Err(invalid("Engram source part has zero rows"));
            }
            let part_end = add(part_start, part.rows)?;
            let overlap_start = row_start.max(part_start);
            let overlap_end = slice_end.min(part_end);
            if overlap_start < overlap_end {
                let take_rows = overlap_end - overlap_start;
                let part_local_row = overlap_start - part_start;
                let slice_local_row = overlap_start - row_start;
                let source = Source {
                    path: part.path.clone(),
                    offset: part.offset,
                    bytes: mul(part.rows, row_width)?,
                };
                let src_rel = mul(part_local_row, row_width)?;
                let bytes = mul(take_rows, row_width)?;
                let dst_off = add(dst_base, mul(slice_local_row, row_width)?)?;
                self.contiguous(
                    &source,
                    src_rel,
                    bytes,
                    Destination {
                        rank,
                        offset: dst_off,
                        bytes,
                    },
                )?;
                covered_rows = add(covered_rows, take_rows)?;
            }
            part_start = part_end;
        }

        if covered_rows != row_count {
            return Err(invalid("Engram source parts do not cover assigned column rows"));
        }
        Ok(())
    }

    /// Emits contiguous entries for one pre-interleaved (`strided_*`) column.
    pub fn engram_interleaved_column(
        &mut self,
        parts: &[TablePart],
        col: &EngramColumnAssignment,
        row_bytes: u64,
    ) -> Result<()> {
        if col.row_count == 0 || row_bytes == 0 {
            return Err(invalid("Engram column push requires positive rows and width"));
        }
        if col.byte_len != mul(col.row_count, row_bytes)? {
            return Err(invalid("Engram column byte_len differs from row_count * row_bytes"));
        }
        let rank = u32::try_from(col.rank).map_err(|_| invalid("Engram rank exceeds u32"))?;
        self.engram_contiguous_slice(
            parts,
            col.row_start,
            col.row_count,
            row_bytes,
            rank,
            col.remote_base_offset,
        )
    }

    /// Emits contiguous `[W_block | S_block]` block entries for one paired (`weight` + `scale`)
    /// column, keeping every entry 100% contiguous inside `[col.remote_base_offset, +col.byte_len)`
    /// so all weights and scales transfer in a single SparkNest pass with zero strided fragments.
    pub fn engram_paired_column_blocks(
        &mut self,
        weights: &[TablePart],
        scales: &[TablePart],
        col: &EngramColumnAssignment,
        weight_bytes: u64,
        scale_bytes: u64,
        block_rows: u64,
    ) -> Result<()> {
        if col.row_count == 0 || weight_bytes == 0 || scale_bytes == 0 || block_rows == 0 {
            return Err(invalid(
                "Engram paired block push requires positive rows, field widths, and block_rows",
            ));
        }
        let row_bytes = add(weight_bytes, scale_bytes)?;
        if col.byte_len != mul(col.row_count, row_bytes)? {
            return Err(invalid("Engram column byte_len differs from row_count * row_bytes"));
        }
        let rank = u32::try_from(col.rank).map_err(|_| invalid("Engram rank exceeds u32"))?;
        let mut block_offset = 0u64;
        while block_offset < col.row_count {
            let take = (col.row_count - block_offset).min(block_rows);
            let block_dst = add(col.remote_base_offset, mul(block_offset, row_bytes)?)?;
            let w_len = mul(take, weight_bytes)?;
            let global_row = add(col.row_start, block_offset)?;
            self.engram_contiguous_slice(weights, global_row, take, weight_bytes, rank, block_dst)?;
            self.engram_contiguous_slice(
                scales,
                global_row,
                take,
                scale_bytes,
                rank,
                add(block_dst, w_len)?,
            )?;
            block_offset = add(block_offset, take)?;
        }
        Ok(())
    }
}

fn validate_layer_layout(layer: &EngramLayerSource) -> Result<(usize, Option<(usize, usize)>)> {
    match layer {
        EngramLayerSource::SinglePlane { row_bytes, .. } => {
            if *row_bytes == 0 {
                return Err(invalid("Engram single-plane row_bytes must be positive"));
            }
            Ok((*row_bytes, None))
        }
        EngramLayerSource::Paired {
            weight_bytes,
            scale_bytes,
            ..
        } => {
            if *weight_bytes == 0 || *scale_bytes == 0 {
                return Err(invalid("Engram paired weight_bytes and scale_bytes must be positive"));
            }
            let row_bytes = weight_bytes
                .checked_add(*scale_bytes)
                .ok_or_else(|| invalid("Engram paired row width overflow"))?;
            Ok((row_bytes, Some((*weight_bytes, *scale_bytes))))
        }
    }
}

fn validate_engram_sources_against_map(
    column_map: &EngramColumnMap,
    layers: &[EngramLayerSource],
) -> Result<(usize, Option<(usize, usize)>)> {
    if layers.len() != column_map.num_layers() {
        return Err(BuildError::Layout(format!(
            "Engram source layer count {} differs from column map layer count {}",
            layers.len(),
            column_map.num_layers()
        )));
    }
    let (row_bytes, paired_widths) = validate_layer_layout(&layers[0])?;
    if row_bytes != column_map.row_bytes() {
        return Err(BuildError::Layout(format!(
            "Engram row width {row_bytes} differs from column map row_bytes {}",
            column_map.row_bytes()
        )));
    }
    for (layer_idx, layer) in layers.iter().enumerate() {
        let (layer_row_bytes, layer_paired) = validate_layer_layout(layer)?;
        if layer_row_bytes != row_bytes || layer_paired != paired_widths {
            return Err(BuildError::Layout(format!(
                "Engram layer {layer_idx} layout (row_bytes={layer_row_bytes}, paired={layer_paired:?}) differs from layer 0 (row_bytes={row_bytes}, paired={paired_widths:?})"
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
    Ok((row_bytes, paired_widths))
}

/// Builds a checked single-pass SparkNest host-arena push plan for all Engram layers and Spark
/// ranks in `column_map` using the default [`ENGRAM_PAIRED_BLOCK_ROWS`] block size.
pub fn build_engram_host_push_plan(
    mount: &Path,
    column_map: &EngramColumnMap,
    layers: &[EngramLayerSource],
) -> Result<EngramHostPushPlan> {
    build_engram_host_push_plan_with_block_rows(
        mount,
        column_map,
        layers,
        ENGRAM_PAIRED_BLOCK_ROWS,
    )
}

/// Builds a checked single-pass SparkNest host-arena push plan with an explicit paired `block_rows`.
pub fn build_engram_host_push_plan_with_block_rows(
    mount: &Path,
    column_map: &EngramColumnMap,
    layers: &[EngramLayerSource],
    block_rows: u64,
) -> Result<EngramHostPushPlan> {
    if block_rows == 0 {
        return Err(invalid("Engram paired block_rows must be positive"));
    }
    let (row_bytes, paired_widths) = validate_engram_sources_against_map(column_map, layers)?;
    let interleaved = paired_widths.is_none();
    let per_rank_arena_bytes = column_map.per_rank_arena_bytes() as u64;
    let arenas = vec![per_rank_arena_bytes; column_map.num_ranks()];
    let mut builder = Builder::new(mount, arenas);

    let kind = match paired_widths {
        None => {
            let row_bytes_u64 = row_bytes as u64;
            for col in column_map.all_columns() {
                let EngramLayerSource::SinglePlane { parts, .. } = &layers[col.layer] else {
                    unreachable!("validated uniform single-plane layout");
                };
                builder.engram_interleaved_column(parts, col, row_bytes_u64)?;
            }
            EngramPushPassKind::Interleaved
        }
        Some((w_bytes, s_bytes)) => {
            let weight_bytes = w_bytes as u64;
            let scale_bytes = s_bytes as u64;
            for col in column_map.all_columns() {
                let EngramLayerSource::Paired {
                    weights, scales, ..
                } = &layers[col.layer]
                else {
                    unreachable!("validated uniform paired layout");
                };
                builder.engram_paired_column_blocks(
                    weights,
                    scales,
                    col,
                    weight_bytes,
                    scale_bytes,
                    block_rows,
                )?;
            }
            EngramPushPassKind::PairedBlocks { block_rows }
        }
    };

    let plan = builder.finish()?;
    let result = EngramHostPushPlan {
        row_bytes,
        paired_widths,
        interleaved,
        per_rank_arena_bytes,
        kind,
        plan,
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

/// Interleaves contiguous `weights` (`rows * weight_bytes`) and `scales` (`rows * scale_bytes`)
/// into `dst` (`rows * (weight_bytes + scale_bytes)`) in `[weight | scale]` row order.
pub fn interleave_paired_chunk_into(
    dst: &mut [u8],
    weights: &[u8],
    scales: &[u8],
    rows: usize,
    weight_bytes: usize,
    scale_bytes: usize,
) -> anyhow::Result<()> {
    let row_bytes = weight_bytes
        .checked_add(scale_bytes)
        .context("interleave row width overflow")?;
    ensure!(
        weight_bytes > 0 && scale_bytes > 0,
        "interleave requires positive weight and scale widths"
    );
    ensure!(
        weights.len() == rows.checked_mul(weight_bytes).context("weight len overflow")?,
        "interleave weights length {} != rows ({rows}) * weight_bytes ({weight_bytes})",
        weights.len()
    );
    ensure!(
        scales.len() == rows.checked_mul(scale_bytes).context("scale len overflow")?,
        "interleave scales length {} != rows ({rows}) * scale_bytes ({scale_bytes})",
        scales.len()
    );
    ensure!(
        dst.len() == rows.checked_mul(row_bytes).context("dst len overflow")?,
        "interleave dst length {} != rows ({rows}) * row_bytes ({row_bytes})",
        dst.len()
    );
    if rows == 0 {
        return Ok(());
    }
    match (weight_bytes, scale_bytes) {
        (256, 8) => {
            for ((out, w), s) in dst
                .chunks_exact_mut(264)
                .zip(weights.chunks_exact(256))
                .zip(scales.chunks_exact(8))
            {
                out[..256].copy_from_slice(w);
                out[256..264].copy_from_slice(s);
            }
        }
        (128, 16) => {
            for ((out, w), s) in dst
                .chunks_exact_mut(144)
                .zip(weights.chunks_exact(128))
                .zip(scales.chunks_exact(16))
            {
                out[..128].copy_from_slice(w);
                out[128..144].copy_from_slice(s);
            }
        }
        _ => {
            for ((out, w), s) in dst
                .chunks_exact_mut(row_bytes)
                .zip(weights.chunks_exact(weight_bytes))
                .zip(scales.chunks_exact(scale_bytes))
            {
                out[..weight_bytes].copy_from_slice(w);
                out[weight_bytes..row_bytes].copy_from_slice(s);
            }
        }
    }
    Ok(())
}

/// Converts a single `[W_block(rows * W) | S_block(rows * S)]` buffer in place into
/// `[w[0] | s[0] | w[1] | s[1] | ... | w[rows-1] | s[rows-1]]` using `scale_scratch`
/// (`>= rows * scale_bytes`), with zero heap allocation and zero `unsafe`.
pub fn interleave_paired_block_in_place(
    block: &mut [u8],
    rows: usize,
    weight_bytes: usize,
    scale_bytes: usize,
    scale_scratch: &mut [u8],
) -> anyhow::Result<()> {
    let row_bytes = weight_bytes
        .checked_add(scale_bytes)
        .context("in-place interleave row width overflow")?;
    ensure!(
        weight_bytes > 0 && scale_bytes > 0,
        "in-place interleave requires positive weight and scale widths"
    );
    let expected_len = rows
        .checked_mul(row_bytes)
        .context("in-place interleave block length overflow")?;
    ensure!(
        block.len() == expected_len,
        "in-place interleave block length {} != expected {expected_len}",
        block.len()
    );
    if rows == 0 {
        return Ok(());
    }
    let w_total = rows * weight_bytes;
    let s_total = rows * scale_bytes;
    ensure!(
        scale_scratch.len() >= s_total,
        "in-place interleave scale scratch {} B < required {s_total} B",
        scale_scratch.len()
    );
    let scales = &mut scale_scratch[..s_total];
    scales.copy_from_slice(&block[w_total..expected_len]);

    // Walk backwards from `rows - 1` down to `1`.
    // Invariant before iteration `i`:
    //   - `w[0..=i]` is intact in `block[0 .. (i + 1) * weight_bytes]`.
    //   - Because `dst_w = i * (W + S) >= i * W`, writing `[dst_w .. dst_w + W + S]` never
    //     touches `w[0..i]`.
    //   - Whenever `i * S >= W`, `src_w + W <= dst_w` so source and destination are strictly
    //     disjoint and `split_at_mut(dst_w)` lets LLVM emit non-overlapping SIMD copies.
    let disjoint_start = weight_bytes.div_ceil(scale_bytes);
    match (weight_bytes, scale_bytes) {
        (256, 8) => {
            for i in (disjoint_start.min(rows)..rows).rev() {
                let src_w = i * 256;
                let dst_w = i * 264;
                let (src_part, dst_part) = block.split_at_mut(dst_w);
                dst_part[..256].copy_from_slice(&src_part[src_w..src_w + 256]);
                dst_part[256..264].copy_from_slice(&scales[i * 8..i * 8 + 8]);
            }
            for i in (1..disjoint_start.min(rows)).rev() {
                let src_w = i * 256;
                let dst_w = i * 264;
                block.copy_within(src_w..src_w + 256, dst_w);
                block[dst_w + 256..dst_w + 264].copy_from_slice(&scales[i * 8..i * 8 + 8]);
            }
            // Row 0's weight is already at `0..256`.
            block[256..264].copy_from_slice(&scales[..8]);
        }
        (128, 16) => {
            for i in (disjoint_start.min(rows)..rows).rev() {
                let src_w = i * 128;
                let dst_w = i * 144;
                let (src_part, dst_part) = block.split_at_mut(dst_w);
                dst_part[..128].copy_from_slice(&src_part[src_w..src_w + 128]);
                dst_part[128..144].copy_from_slice(&scales[i * 16..i * 16 + 16]);
            }
            for i in (1..disjoint_start.min(rows)).rev() {
                let src_w = i * 128;
                let dst_w = i * 144;
                block.copy_within(src_w..src_w + 128, dst_w);
                block[dst_w + 128..dst_w + 144].copy_from_slice(&scales[i * 16..i * 16 + 16]);
            }
            // Row 0's weight is already at `0..128`.
            block[128..144].copy_from_slice(&scales[..16]);
        }
        _ => {
            for i in (disjoint_start.min(rows)..rows).rev() {
                let src_w = i * weight_bytes;
                let dst_w = i * row_bytes;
                let (src_part, dst_part) = block.split_at_mut(dst_w);
                dst_part[..weight_bytes].copy_from_slice(&src_part[src_w..src_w + weight_bytes]);
                dst_part[weight_bytes..row_bytes]
                    .copy_from_slice(&scales[i * scale_bytes..(i + 1) * scale_bytes]);
            }
            for i in (1..disjoint_start.min(rows)).rev() {
                let src_w = i * weight_bytes;
                let dst_w = i * row_bytes;
                block.copy_within(src_w..src_w + weight_bytes, dst_w);
                block[dst_w + weight_bytes..dst_w + row_bytes]
                    .copy_from_slice(&scales[i * scale_bytes..(i + 1) * scale_bytes]);
            }
            // Row 0's weight is already at `0..weight_bytes`.
            block[weight_bytes..row_bytes].copy_from_slice(&scales[..scale_bytes]);
        }
    }
    Ok(())
}

/// Summary of parallel in-place paired-block interleaving on one Spark rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramInterleaveStats {
    pub blocks: usize,
    pub rows: u64,
    pub bytes: u64,
    pub threads: usize,
}

fn rank_columns_sorted(
    column_map: &EngramColumnMap,
    rank: usize,
) -> anyhow::Result<Vec<EngramColumnAssignment>> {
    ensure!(
        rank < column_map.num_ranks(),
        "Spark rank {rank} outside Engram column map ({} ranks)",
        column_map.num_ranks()
    );
    let mut cols: Vec<EngramColumnAssignment> = column_map
        .all_columns()
        .filter(|col| col.rank == rank)
        .copied()
        .collect();
    cols.sort_by_key(|col| col.remote_base_offset);
    Ok(cols)
}

/// Interleaves all `[W_block | S_block]` paired blocks delivered to `rank`'s host arena in place
/// across up to `threads` CPU cores (clamped to `1..=ENGRAM_MAX_LOAD_THREADS`), using only a
/// bounded `block_rows * scale_bytes` scratch buffer per worker thread.
pub fn interleave_rank_paired_blocks_parallel(
    arena: &mut [u8],
    column_map: &EngramColumnMap,
    rank: usize,
    weight_bytes: usize,
    scale_bytes: usize,
    block_rows: u64,
    threads: usize,
) -> anyhow::Result<EngramInterleaveStats> {
    ensure!(block_rows > 0, "paired interleave block_rows must be positive");
    ensure!(
        weight_bytes > 0 && scale_bytes > 0,
        "paired interleave requires positive weight_bytes ({weight_bytes}) and scale_bytes ({scale_bytes})"
    );
    let row_bytes = weight_bytes
        .checked_add(scale_bytes)
        .context("paired interleave row width overflow")?;
    ensure!(
        row_bytes == column_map.row_bytes(),
        "Engram paired row_bytes {row_bytes} ({weight_bytes}+{scale_bytes}) differs from column map {}",
        column_map.row_bytes()
    );
    let cols = rank_columns_sorted(column_map, rank)?;
    if cols.is_empty() {
        return Ok(EngramInterleaveStats {
            blocks: 0,
            rows: 0,
            bytes: 0,
            threads: 0,
        });
    }

    // Split `arena` into strictly disjoint `&mut [u8]` block slices upfront (100% safe Rust).
    let mut tasks: Vec<(&mut [u8], usize)> = Vec::new();
    let mut total_rows = 0u64;
    let mut total_bytes = 0u64;
    let mut max_rows = 0usize;
    let mut cursor_byte = 0usize;
    let mut rest = arena;

    for col in &cols {
        let col_base = usize::try_from(col.remote_base_offset)
            .context("Engram column remote_base_offset exceeds usize")?;
        let col_len = usize::try_from(col.byte_len)
            .context("Engram column byte_len exceeds usize")?;
        ensure!(
            col_base >= cursor_byte,
            "overlapping Engram column at offset {col_base} < {cursor_byte} on rank {rank}"
        );
        let gap = col_base - cursor_byte;
        ensure!(
            gap <= rest.len(),
            "Engram column offset {col_base} exceeds rank {rank} arena"
        );
        let (_, after_gap) = rest.split_at_mut(gap);
        ensure!(
            col_len <= after_gap.len(),
            "Engram column [{col_base}, +{col_len}) exceeds rank {rank} arena"
        );
        let (mut col_slice, after_col) = after_gap.split_at_mut(col_len);
        rest = after_col;
        cursor_byte = col_base + col_len;

        let mut remaining_rows = col.row_count;
        while remaining_rows > 0 {
            let take_u64 = remaining_rows.min(block_rows);
            let take = usize::try_from(take_u64).context("paired block row count exceeds usize")?;
            let bytes = take
                .checked_mul(row_bytes)
                .context("paired block byte length overflow")?;
            let (block_slice, tail) = col_slice.split_at_mut(bytes);
            col_slice = tail;
            tasks.push((block_slice, take));
            total_rows += take_u64;
            total_bytes += bytes as u64;
            max_rows = max_rows.max(take);
            remaining_rows -= take_u64;
        }
        debug_assert!(col_slice.is_empty());
    }

    let blocks = tasks.len();
    let worker_count = threads.clamp(1, ENGRAM_MAX_LOAD_THREADS).min(blocks.max(1));
    let scratch_bytes = max_rows
        .checked_mul(scale_bytes)
        .context("paired interleave scratch size overflow")?;

    if worker_count == 1 {
        let mut scratch = vec![0u8; scratch_bytes];
        for (block_slice, rows) in tasks {
            interleave_paired_block_in_place(
                block_slice,
                rows,
                weight_bytes,
                scale_bytes,
                &mut scratch,
            )?;
        }
    } else {
        let queue = Mutex::new(tasks.into_iter());
        let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        let abort = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| {
                    let mut scratch = vec![0u8; scratch_bytes];
                    loop {
                        if abort.load(Ordering::Acquire) {
                            break;
                        }
                        let next = queue.lock().unwrap_or_else(|p| p.into_inner()).next();
                        let Some((block_slice, rows)) = next else {
                            break;
                        };
                        if let Err(err) = interleave_paired_block_in_place(
                            block_slice,
                            rows,
                            weight_bytes,
                            scale_bytes,
                            &mut scratch,
                        ) {
                            abort.store(true, Ordering::Release);
                            let mut slot = first_err.lock().unwrap_or_else(|p| p.into_inner());
                            if slot.is_none() {
                                *slot = Some(err);
                            }
                            break;
                        }
                    }
                });
            }
        });
        if let Some(err) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(err);
        }
    }

    Ok(EngramInterleaveStats {
        blocks,
        rows: total_rows,
        bytes: total_bytes,
        threads: worker_count,
    })
}

/// Validated, pre-opened shard files required by one Spark rank's local-mount Engram load.
pub struct OpenedRankEngramShards {
    rank: usize,
    row_bytes: usize,
    paired_widths: Option<(usize, usize)>,
    files: HashMap<PathBuf, Arc<File>>,
}

impl OpenedRankEngramShards {
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn paired_widths(&self) -> Option<(usize, usize)> {
        self.paired_widths
    }

    pub fn is_interleaved(&self) -> bool {
        self.paired_widths.is_none()
    }

    pub fn shard_count(&self) -> usize {
        self.files.len()
    }
}

fn open_and_check_parts(
    rank: usize,
    parts: &[TablePart],
    row_start: u64,
    row_count: u64,
    row_width: u64,
    files: &mut HashMap<PathBuf, Arc<File>>,
    lengths: &mut HashMap<PathBuf, u64>,
) -> anyhow::Result<()> {
    let slice_end = row_start
        .checked_add(row_count)
        .context("Engram local shard slice end overflow")?;
    let mut part_start = 0u64;
    let mut covered = 0u64;
    for part in parts {
        ensure!(part.rows > 0, "Engram source part has zero rows");
        let part_end = part_start
            .checked_add(part.rows)
            .context("Engram part end overflow")?;
        let overlap_start = row_start.max(part_start);
        let overlap_end = slice_end.min(part_end);
        if overlap_start < overlap_end {
            let file_len = if let Some(&len) = lengths.get(&part.path) {
                len
            } else {
                let file = File::open(&part.path).with_context(|| {
                    format!(
                        "Spark rank {rank} cannot open required Engram shard {}",
                        part.path.display()
                    )
                })?;
                let len = file
                    .metadata()
                    .with_context(|| {
                        format!(
                            "Spark rank {rank} cannot stat required Engram shard {}",
                            part.path.display()
                        )
                    })?
                    .len();
                files.insert(part.path.clone(), Arc::new(file));
                lengths.insert(part.path.clone(), len);
                len
            };
            let local_end = overlap_end - part_start;
            let needed_end = part
                .offset
                .checked_add(
                    local_end
                        .checked_mul(row_width)
                        .context("Engram part byte end overflow")?,
                )
                .context("Engram part offset overflow")?;
            ensure!(
                needed_end <= file_len,
                "Spark rank {rank} required Engram shard {} is truncated ({file_len} B < needed {needed_end} B)",
                part.path.display()
            );
            covered += overlap_end - overlap_start;
        }
        part_start = part_end;
    }
    ensure!(
        covered == row_count,
        "Spark rank {rank} Engram source parts cover {covered} of {row_count} rows"
    );
    Ok(())
}

/// Validates and opens EVERY Engram shard file required by `rank` BEFORE allocating the 2 MiB THP
/// host arena, failing closed by exact shard path on any missing, unreadable, or truncated shard.
pub fn open_and_validate_rank_engram_shards(
    column_map: &EngramColumnMap,
    layers: &[EngramLayerSource],
    rank: usize,
) -> anyhow::Result<OpenedRankEngramShards> {
    let (row_bytes, paired_widths) = validate_engram_sources_against_map(column_map, layers)?;
    let cols = rank_columns_sorted(column_map, rank)?;
    let mut files = HashMap::new();
    let mut lengths = HashMap::new();

    for col in &cols {
        match &layers[col.layer] {
            EngramLayerSource::SinglePlane { parts, .. } => {
                open_and_check_parts(
                    rank,
                    parts,
                    col.row_start,
                    col.row_count,
                    row_bytes as u64,
                    &mut files,
                    &mut lengths,
                )?;
            }
            EngramLayerSource::Paired {
                weight_bytes,
                scale_bytes,
                weights,
                scales,
            } => {
                open_and_check_parts(
                    rank,
                    weights,
                    col.row_start,
                    col.row_count,
                    *weight_bytes as u64,
                    &mut files,
                    &mut lengths,
                )?;
                open_and_check_parts(
                    rank,
                    scales,
                    col.row_start,
                    col.row_count,
                    *scale_bytes as u64,
                    &mut files,
                    &mut lengths,
                )?;
            }
        }
    }

    Ok(OpenedRankEngramShards {
        rank,
        row_bytes,
        paired_widths,
        files,
    })
}

/// Summary of a completed Spark-local parallel mount Engram load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalEngramLoadStats {
    pub blocks: usize,
    pub rows: u64,
    pub bytes: u64,
    pub threads: usize,
    pub interleaved: bool,
}

#[derive(Clone)]
struct ReadRun {
    file: Arc<File>,
    path: PathBuf,
    file_offset: u64,
    byte_len: usize,
}

fn build_read_runs(
    parts: &[TablePart],
    files: &HashMap<PathBuf, Arc<File>>,
    row_start: u64,
    row_count: u64,
    row_width: u64,
) -> anyhow::Result<Vec<ReadRun>> {
    let slice_end = row_start
        .checked_add(row_count)
        .context("Engram local read end overflow")?;
    let mut part_start = 0u64;
    let mut covered = 0u64;
    let mut runs = Vec::new();
    for part in parts {
        let part_end = part_start + part.rows;
        let overlap_start = row_start.max(part_start);
        let overlap_end = slice_end.min(part_end);
        if overlap_start < overlap_end {
            let take_rows = overlap_end - overlap_start;
            let file_offset = part.offset + (overlap_start - part_start) * row_width;
            let byte_len = usize::try_from(take_rows * row_width)
                .context("Engram local read run length exceeds usize")?;
            let file = Arc::clone(files.get(&part.path).with_context(|| {
                format!("missing pre-opened Engram shard {}", part.path.display())
            })?);
            runs.push(ReadRun {
                file,
                path: part.path.clone(),
                file_offset,
                byte_len,
            });
            covered += take_rows;
        }
        part_start = part_end;
    }
    ensure!(
        covered == row_count,
        "Engram local read runs cover {covered} of {row_count} rows"
    );
    Ok(runs)
}

fn drop_file_cache_range(file: &File, offset: u64, length: usize) {
    if length == 0 {
        return;
    }
    // SAFETY: `posix_fadvise(POSIX_FADV_DONTNEED)` only advises the kernel to release clean
    // page-cache pages for this open descriptor; no memory is dereferenced.
    unsafe {
        libc::posix_fadvise(
            file.as_raw_fd(),
            offset as libc::off_t,
            length as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        );
    }
}

fn read_runs_into_exact(
    rank: usize,
    runs: &[ReadRun],
    dst: &mut [u8],
    abort: &AtomicBool,
    chunk_limit: usize,
) -> anyhow::Result<()> {
    let mut dst_pos = 0usize;
    for run in runs {
        let mut done = 0usize;
        while done < run.byte_len {
            if abort.load(Ordering::Acquire) {
                anyhow::bail!("Spark rank {rank} local Engram read aborted after sibling error");
            }
            let take = (run.byte_len - done).min(chunk_limit.max(1));
            let file_off = run.file_offset + done as u64;
            run.file
                .read_exact_at(&mut dst[dst_pos..dst_pos + take], file_off)
                .with_context(|| {
                    format!(
                        "Spark rank {rank} failed reading Engram shard {} at offset {file_off} (+{take} B)",
                        run.path.display()
                    )
                })?;
            drop_file_cache_range(&run.file, file_off, take);
            dst_pos += take;
            done += take;
        }
    }
    ensure!(
        dst_pos == dst.len(),
        "Spark rank {rank} local Engram read wrote {dst_pos} B, expected {} B",
        dst.len()
    );
    Ok(())
}

/// Reads all Engram columns assigned to `opened.rank` directly in parallel from the pre-opened
/// local/NFS shard files into `arena`:
/// - Pre-interleaved (`strided_*`): direct parallel `pread` into `arena` (zero copy / interleave).
/// - Paired (`weight` + `scale`): parallel `pread` into bounded per-thread chunk buffers followed
///   by [`interleave_paired_chunk_into`] directly into `arena` (single DRAM write pass).
///
/// Drops clean OS page cache behind every read slice (`POSIX_FADV_DONTNEED`) so unified-memory
/// Sparks do not double-buffer 47+ GiB of file cache alongside the resident THP arena.
///
/// `wanted` is asked before every block; its error ends the load.
pub fn load_rank_engram_from_opened_shards(
    arena: &mut [u8],
    column_map: &EngramColumnMap,
    layers: &[EngramLayerSource],
    opened: &OpenedRankEngramShards,
    threads: usize,
    wanted: &(dyn Fn() -> anyhow::Result<()> + Sync),
) -> anyhow::Result<LocalEngramLoadStats> {
    let rank = opened.rank;
    let row_bytes = opened.row_bytes;
    let paired_widths = opened.paired_widths;
    let interleaved = paired_widths.is_none();
    let (weight_bytes, scale_bytes) = paired_widths.unwrap_or((0, 0));
    ensure!(
        row_bytes == column_map.row_bytes(),
        "Engram opened shards row_bytes {row_bytes} differs from column map {}",
        column_map.row_bytes()
    );
    let cols = rank_columns_sorted(column_map, rank)?;
    if cols.is_empty() {
        return Ok(LocalEngramLoadStats {
            blocks: 0,
            rows: 0,
            bytes: 0,
            threads: 0,
            interleaved,
        });
    }

    struct LocalBlockTask<'a> {
        dst: &'a mut [u8],
        layer: usize,
        row_start: u64,
        row_count: usize,
    }

    let block_rows = if interleaved {
        ENGRAM_PAIRED_BLOCK_ROWS
    } else {
        ENGRAM_LOCAL_READ_CHUNK_ROWS as u64
    };
    let mut tasks: Vec<LocalBlockTask<'_>> = Vec::new();
    let mut total_rows = 0u64;
    let mut total_bytes = 0u64;
    let mut cursor_byte = 0usize;
    let mut rest = arena;

    for col in &cols {
        let col_base = usize::try_from(col.remote_base_offset)
            .context("Engram column remote_base_offset exceeds usize")?;
        let col_len = usize::try_from(col.byte_len)
            .context("Engram column byte_len exceeds usize")?;
        ensure!(
            col_base >= cursor_byte,
            "overlapping Engram column at offset {col_base} < {cursor_byte} on rank {rank}"
        );
        let gap = col_base - cursor_byte;
        ensure!(
            gap <= rest.len(),
            "Engram column offset {col_base} exceeds rank {rank} arena"
        );
        let (_, after_gap) = rest.split_at_mut(gap);
        ensure!(
            col_len <= after_gap.len(),
            "Engram column [{col_base}, +{col_len}) exceeds rank {rank} arena"
        );
        let (mut col_slice, after_col) = after_gap.split_at_mut(col_len);
        rest = after_col;
        cursor_byte = col_base + col_len;

        let mut offset_rows = 0u64;
        while offset_rows < col.row_count {
            let take_u64 = (col.row_count - offset_rows).min(block_rows);
            let take = usize::try_from(take_u64).context("local read block rows exceeds usize")?;
            let bytes = take
                .checked_mul(row_bytes)
                .context("local read block bytes overflow")?;
            let (block_dst, tail) = col_slice.split_at_mut(bytes);
            col_slice = tail;
            tasks.push(LocalBlockTask {
                dst: block_dst,
                layer: col.layer,
                row_start: col.row_start + offset_rows,
                row_count: take,
            });
            total_rows += take_u64;
            total_bytes += bytes as u64;
            offset_rows += take_u64;
        }
        debug_assert!(col_slice.is_empty());
    }

    let expected_rank_bytes = column_map
        .rank_used_bytes(rank)
        .with_context(|| format!("missing rank_used_bytes for Spark rank {rank}"))?;
    ensure!(
        total_bytes == expected_rank_bytes,
        "Spark rank {rank} local Engram load planned {total_bytes} B != expected {expected_rank_bytes} B"
    );

    let blocks = tasks.len();
    let worker_count = threads.clamp(1, ENGRAM_MAX_LOAD_THREADS).min(blocks.max(1));
    let queue = Mutex::new(tasks.into_iter());
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let abort = AtomicBool::new(false);

    std::thread::scope(|scope| {
        for _ in 0..worker_count {
            scope.spawn(|| {
                let mut w_buf = if interleaved {
                    Vec::new()
                } else {
                    vec![0u8; ENGRAM_LOCAL_READ_CHUNK_ROWS * weight_bytes]
                };
                let mut s_buf = if interleaved {
                    Vec::new()
                } else {
                    vec![0u8; ENGRAM_LOCAL_READ_CHUNK_ROWS * scale_bytes]
                };
                loop {
                    if abort.load(Ordering::Acquire) {
                        break;
                    }
                    let next = queue.lock().unwrap_or_else(|p| p.into_inner()).next();
                    let Some(task) = next else {
                        break;
                    };
                    let step: anyhow::Result<()> = wanted().and_then(|()| match &layers[task.layer] {
                        EngramLayerSource::SinglePlane { parts, .. } => {
                            let runs = build_read_runs(
                                parts,
                                &opened.files,
                                task.row_start,
                                task.row_count as u64,
                                row_bytes as u64,
                            );
                            runs.and_then(|runs| {
                                read_runs_into_exact(
                                    rank,
                                    &runs,
                                    task.dst,
                                    &abort,
                                    ENGRAM_LOCAL_INTERLEAVED_READ_BYTES,
                                )
                            })
                        }
                        EngramLayerSource::Paired {
                            weights, scales, ..
                        } => (|| {
                            let w_len = task.row_count * weight_bytes;
                            let s_len = task.row_count * scale_bytes;
                            let w_runs = build_read_runs(
                                weights,
                                &opened.files,
                                task.row_start,
                                task.row_count as u64,
                                weight_bytes as u64,
                            )?;
                            let s_runs = build_read_runs(
                                scales,
                                &opened.files,
                                task.row_start,
                                task.row_count as u64,
                                scale_bytes as u64,
                            )?;
                            read_runs_into_exact(
                                rank,
                                &w_runs,
                                &mut w_buf[..w_len],
                                &abort,
                                w_len,
                            )?;
                            read_runs_into_exact(
                                rank,
                                &s_runs,
                                &mut s_buf[..s_len],
                                &abort,
                                s_len,
                            )?;
                            interleave_paired_chunk_into(
                                task.dst,
                                &w_buf[..w_len],
                                &s_buf[..s_len],
                                task.row_count,
                                weight_bytes,
                                scale_bytes,
                            )
                        })(),
                    });
                    if let Err(err) = step {
                        abort.store(true, Ordering::Release);
                        let mut slot = first_err.lock().unwrap_or_else(|p| p.into_inner());
                        if slot.is_none() {
                            *slot = Some(err);
                        }
                        break;
                    }
                }
            });
        }
    });

    if let Some(err) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(err);
    }

    Ok(LocalEngramLoadStats {
        blocks,
        rows: total_rows,
        bytes: total_bytes,
        threads: worker_count,
        interleaved,
    })
}

/// Convenience helper combining [`open_and_validate_rank_engram_shards`] and
/// [`load_rank_engram_from_opened_shards`].
pub fn load_rank_engram_from_local_mount(
    arena: &mut [u8],
    column_map: &EngramColumnMap,
    layers: &[EngramLayerSource],
    rank: usize,
    threads: usize,
) -> anyhow::Result<LocalEngramLoadStats> {
    let opened = open_and_validate_rank_engram_shards(column_map, layers, rank)?;
    load_rank_engram_from_opened_shards(arena, column_map, layers, &opened, threads, &|| Ok(()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::{MappedTable, RowFormat};
    use cuteafd_core::DType;
    use cuteafd_core::remote_arena::{ENGRAM_FP8_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES};

    fn write_bytes(path: &Path, bytes: &[u8]) {
        std::fs::write(path, bytes).unwrap();
    }

    fn replay_plan_for_rank(
        mount: &Path,
        plan: &EngramHostPushPlan,
        rank: u32,
        arena_len: usize,
    ) -> Vec<u8> {
        let mut arena = vec![0u8; arena_len];
        for entry in plan.plan.plan.entries.iter().filter(|e| e.rank == rank) {
            let file_path = mount.join(&plan.plan.plan.files[entry.file as usize]);
            let source = std::fs::read(&file_path).unwrap();
            let pattern = &plan.plan.plan.patterns[entry.pattern as usize];
            for (src, dst) in pattern.runs() {
                let s0 = (entry.src_base + src) as usize;
                let s1 = s0 + pattern.run as usize;
                let d0 = (entry.dst_base + dst) as usize;
                let d1 = d0 + pattern.run as usize;
                arena[d0..d1].copy_from_slice(&source[s0..s1]);
            }
        }
        arena
    }

    #[test]
    fn paired_fp8_and_nvfp4_single_pass_block_push_and_local_mount_match_reference_bit_exact() {
        let dir = tempfile::tempdir().unwrap();
        // Exercise small, overlap-boundary (<32, ==32, 33), and multi-block column row counts
        // across 2 layers and 4 Spark ranks.
        let layer_cols: [&[u64]; 2] = [&[1, 31, 32, 33, 70], &[2, 17, 64, 65, 130]];

        for (encoding, row_bytes, w_dtype, w_width, s_dtype, s_width) in [
            (
                EngramEncoding::Fp8,
                ENGRAM_FP8_ROW_BYTES,
                DType::F8E4M3,
                256usize,
                DType::F8E8M0,
                8usize,
            ),
            (
                EngramEncoding::Nvfp4,
                ENGRAM_NVFP4_ROW_BYTES,
                DType::U8,
                128usize,
                DType::F8E4M3,
                16usize,
            ),
            (
                EngramEncoding::Int8Row,
                EngramEncoding::Int8Row.row_bytes(),
                DType::U8,
                256usize,
                DType::F16,
                1usize,
            ),
            (
                EngramEncoding::PackedRowFq6,
                EngramEncoding::PackedRowFq6.row_bytes(),
                DType::U8,
                192usize,
                DType::F16,
                1usize,
            ),
        ] {
            let map = EngramColumnMap::from_layer_columns(&layer_cols, row_bytes, 4).unwrap();
            let w_bytes = encoding.weight_bytes();
            let s_bytes = encoding.scale_bytes();
            let mut tables = Vec::new();
            let mut sources = Vec::new();

            for layer in 0..2 {
                let rows = map.layer_rows(layer).unwrap();
                // Split layer 1 across 2 shards mid-column to verify multi-part slicing.
                let (w_parts, s_parts) = if layer == 1 {
                    let split = rows / 2;
                    let w0_path = dir.path().join(format!("{encoding:?}_l{layer}_w0.bin"));
                    let w1_path = dir.path().join(format!("{encoding:?}_l{layer}_w1.bin"));
                    let s0_path = dir.path().join(format!("{encoding:?}_l{layer}_s0.bin"));
                    let s1_path = dir.path().join(format!("{encoding:?}_l{layer}_s1.bin"));
                    let mut w0 = vec![0xEEu8; 64 + split as usize * w_bytes];
                    let mut w1 = vec![0xEEu8; 16 + (rows - split) as usize * w_bytes];
                    let mut s0 = vec![0xDDu8; 32 + split as usize * s_bytes];
                    let mut s1 = vec![0xDDu8; 8 + (rows - split) as usize * s_bytes];
                    for r in 0..rows as usize {
                        for b in 0..w_bytes {
                            let val = ((layer * 97 + r * 31 + b * 7 + 1) % 251) as u8;
                            if (r as u64) < split {
                                w0[64 + r * w_bytes + b] = val;
                            } else {
                                w1[16 + (r - split as usize) * w_bytes + b] = val;
                            }
                        }
                        for b in 0..s_bytes {
                            let val = ((layer * 53 + r * 19 + b * 13 + 3) % 241) as u8;
                            if (r as u64) < split {
                                s0[32 + r * s_bytes + b] = val;
                            } else {
                                s1[8 + (r - split as usize) * s_bytes + b] = val;
                            }
                        }
                    }
                    write_bytes(&w0_path, &w0);
                    write_bytes(&w1_path, &w1);
                    write_bytes(&s0_path, &s0);
                    write_bytes(&s1_path, &s1);
                    (
                        vec![
                            TablePart { path: w0_path, offset: 64, rows: split },
                            TablePart { path: w1_path, offset: 16, rows: rows - split },
                        ],
                        vec![
                            TablePart { path: s0_path, offset: 32, rows: split },
                            TablePart { path: s1_path, offset: 8, rows: rows - split },
                        ],
                    )
                } else {
                    let w_path = dir.path().join(format!("{encoding:?}_l{layer}_w.bin"));
                    let s_path = dir.path().join(format!("{encoding:?}_l{layer}_s.bin"));
                    let mut w_data = vec![0xEEu8; 64 + rows as usize * w_bytes];
                    let mut s_data = vec![0xDDu8; 32 + rows as usize * s_bytes];
                    for r in 0..rows as usize {
                        for b in 0..w_bytes {
                            w_data[64 + r * w_bytes + b] =
                                ((layer * 97 + r * 31 + b * 7 + 1) % 251) as u8;
                        }
                        for b in 0..s_bytes {
                            s_data[32 + r * s_bytes + b] =
                                ((layer * 53 + r * 19 + b * 13 + 3) % 241) as u8;
                        }
                    }
                    write_bytes(&w_path, &w_data);
                    write_bytes(&s_path, &s_data);
                    (
                        vec![TablePart { path: w_path, offset: 64, rows }],
                        vec![TablePart { path: s_path, offset: 32, rows }],
                    )
                };

                // SAFETY: immutable temp files outlive the MappedTables in this test.
                let wt = unsafe {
                    MappedTable::open(&w_parts, RowFormat::of(w_dtype.clone(), w_width).unwrap())
                        .unwrap()
                };
                let st = unsafe {
                    MappedTable::open(&s_parts, RowFormat::of(s_dtype.clone(), s_width).unwrap())
                        .unwrap()
                };
                let table = match encoding {
                    EngramEncoding::Fp8 => EngramTable::new(wt, st).unwrap(),
                    EngramEncoding::Nvfp4 => EngramTable::new_nvfp4(wt, st, 0.25).unwrap(),
                    EngramEncoding::Int8Row => EngramTable::new_int8row(wt, st).unwrap(),
                    EngramEncoding::PackedRowFq6 => EngramTable::new_packedrow_fq6(
                        wt,
                        st,
                        cuteafd_loader_io::formats::fitq2::FITQ2_FQ6_UNIT_BITS,
                    )
                    .unwrap(),
                };
                sources.push(EngramLayerSource::from_engram_table(&table));
                tables.push(table);
            }

            // Reference packed bytes from `EngramTable::pack_row_range`.
            let reference: Vec<Vec<u8>> = (0..2)
                .map(|layer| {
                    let rows = map.layer_rows(layer).unwrap() as usize;
                    let mut buf = vec![0u8; rows * row_bytes];
                    tables[layer].pack_row_range(0, rows, &mut buf, false).unwrap();
                    buf
                })
                .collect();

            // 1. Test multiple block sizes (1, 16, 32, 33, 64, default) for SparkNest single-pass
            //    contiguous push + multi-core in-place interleave.
            for block_rows in [1u64, 16, 32, 33, 64, ENGRAM_PAIRED_BLOCK_ROWS] {
                let push_plan =
                    build_engram_host_push_plan_with_block_rows(dir.path(), &map, &sources, block_rows)
                        .unwrap();
                assert!(!push_plan.interleaved);
                assert_eq!(push_plan.row_bytes, encoding.row_bytes());
                assert_eq!(
                    push_plan.paired_widths,
                    Some((encoding.weight_bytes(), encoding.scale_bytes()))
                );
                assert_eq!(push_plan.kind, EngramPushPassKind::PairedBlocks { block_rows });
                // Every single SparkNest pattern MUST be 100% contiguous (zero strided patterns!).
                for pat in &push_plan.plan.plan.patterns {
                    assert!(
                        pat.dims.is_empty(),
                        "expected 100% contiguous pattern for block_rows={block_rows}, got {pat:?}"
                    );
                }

                let mut rank_arenas: Vec<Vec<u8>> = (0..4u32)
                    .map(|r| {
                        let used = map.rank_used_bytes(r as usize).unwrap() as usize;
                        replay_plan_for_rank(dir.path(), &push_plan, r, used)
                    })
                    .collect();

                for (rank, arena) in rank_arenas.iter_mut().enumerate() {
                    let stats = interleave_rank_paired_blocks_parallel(
                        arena,
                        &map,
                        rank,
                        encoding.weight_bytes(),
                        encoding.scale_bytes(),
                        block_rows,
                        4,
                    )
                    .unwrap();
                    assert_eq!(stats.bytes, map.rank_used_bytes(rank).unwrap());
                }

                for layer in 0..2 {
                    let rows = map.layer_rows(layer).unwrap();
                    for row in 0..rows {
                        let loc = map.locate(layer, row).unwrap();
                        let off = loc.remote_offset as usize;
                        assert_eq!(
                            &rank_arenas[loc.rank][off..off + row_bytes],
                            &reference[layer][row as usize * row_bytes..(row as usize + 1) * row_bytes],
                            "SparkNest PairedBlocks(block_rows={block_rows}) {encoding:?} layer {layer} row {row} mismatch"
                        );
                    }
                }
            }

            // 2. Test direct Spark-local parallel mount loader across 4 threads.
            let local_arenas: Vec<Vec<u8>> = (0..4)
                .map(|rank| {
                    let used = map.rank_used_bytes(rank).unwrap() as usize;
                    let mut arena = vec![0xAAu8; used];
                    let stats =
                        load_rank_engram_from_local_mount(&mut arena, &map, &sources, rank, 4)
                            .unwrap();
                    assert_eq!(stats.bytes, used as u64);
                    assert!(!stats.interleaved);
                    arena
                })
                .collect();

            for layer in 0..2 {
                let rows = map.layer_rows(layer).unwrap();
                for row in 0..rows {
                    let loc = map.locate(layer, row).unwrap();
                    let off = loc.remote_offset as usize;
                    assert_eq!(
                        &local_arenas[loc.rank][off..off + row_bytes],
                        &reference[layer][row as usize * row_bytes..(row as usize + 1) * row_bytes],
                        "SparkLocalMount {encoding:?} layer {layer} row {row} mismatch"
                    );
                }
            }
        }
    }

    #[test]
    fn pre_interleaved_multipart_plan_and_local_mount_fast_path_match_reference() {
        let dir = tempfile::tempdir().unwrap();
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
            TablePart { path: p0_path, offset: 0, rows: 7 },
            TablePart { path: p1_path, offset: 0, rows: 9 },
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
        assert_eq!(plan.kind, EngramPushPassKind::Interleaved);
        for pat in &plan.plan.plan.patterns {
            assert!(pat.dims.is_empty(), "expected contiguous run, got {pat:?}");
        }

        let mut expected_all = vec![0u8; 16 * ENGRAM_FP8_ROW_BYTES];
        table.pack_row_range(0, 16, &mut expected_all, false).unwrap();

        // SparkNest contiguous fast-path (zero interleave).
        let pushed_arenas: Vec<Vec<u8>> = (0..2u32)
            .map(|r| {
                replay_plan_for_rank(
                    dir.path(),
                    &plan,
                    r,
                    map.rank_used_bytes(r as usize).unwrap() as usize,
                )
            })
            .collect();
        // Spark-local direct pread fast-path (zero interleave).
        let local_arenas: Vec<Vec<u8>> = (0..2)
            .map(|r| {
                let used = map.rank_used_bytes(r).unwrap() as usize;
                let mut arena = vec![0x55u8; used];
                let stats = load_rank_engram_from_local_mount(&mut arena, &map, &sources, r, 4).unwrap();
                assert!(stats.interleaved);
                assert_eq!(stats.bytes, used as u64);
                arena
            })
            .collect();

        for row in 0..16u64 {
            let loc = map.locate(0, row).unwrap();
            let off = loc.remote_offset as usize;
            let expected = &expected_all
                [row as usize * ENGRAM_FP8_ROW_BYTES..(row as usize + 1) * ENGRAM_FP8_ROW_BYTES];
            assert_eq!(&pushed_arenas[loc.rank][off..off + ENGRAM_FP8_ROW_BYTES], expected);
            assert_eq!(&local_arenas[loc.rank][off..off + ENGRAM_FP8_ROW_BYTES], expected);
        }
    }

    #[test]
    fn spark_local_mount_refuses_missing_or_truncated_shard_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let w_present = dir.path().join("engram_weights_present.safetensors");
        let s_missing = dir.path().join("engram_scales_missing.safetensors");
        write_bytes(&w_present, &[0u8; 4 * 256]);
        let cols: [&[u64]; 1] = [&[4]];
        let map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 1).unwrap();
        let missing_layers = vec![EngramLayerSource::Paired {
            weight_bytes: 256,
            scale_bytes: 8,
            weights: vec![TablePart { path: w_present.clone(), offset: 0, rows: 4 }],
            scales: vec![TablePart { path: s_missing.clone(), offset: 0, rows: 4 }],
        }];

        let err = open_and_validate_rank_engram_shards(&map, &missing_layers, 0)
            .err()
            .expect("missing Engram shard must fail closed");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("engram_scales_missing.safetensors"),
            "missing-shard refusal must name exact shard path: {msg}"
        );

        // Truncated shard also refuses cleanly by exact shard path before reading.
        let s_trunc = dir.path().join("engram_scales_truncated.safetensors");
        write_bytes(&s_trunc, &[0u8; 3 * 8]); // 1 row short!
        let trunc_layers = vec![EngramLayerSource::Paired {
            weight_bytes: 256,
            scale_bytes: 8,
            weights: vec![TablePart { path: w_present, offset: 0, rows: 4 }],
            scales: vec![TablePart { path: s_trunc, offset: 0, rows: 4 }],
        }];
        let err = open_and_validate_rank_engram_shards(&map, &trunc_layers, 0)
            .err()
            .expect("truncated Engram shard must fail closed");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("engram_scales_truncated.safetensors") && msg.contains("truncated"),
            "truncated-shard refusal must name exact shard path: {msg}"
        );
    }

    #[test]
    fn route_selection_chooses_sparknest_push_or_spark_local_mount() {
        let dir = tempfile::tempdir().unwrap();
        let shard_a = dir.path().join("a.safetensors");
        let shard_b = dir.path().join("b.safetensors");
        write_bytes(&shard_a, &[0u8; 16]);
        write_bytes(&shard_b, &[0u8; 16]);
        let layers = vec![EngramLayerSource::Paired {
            weight_bytes: 256,
            scale_bytes: 8,
            weights: vec![TablePart { path: shard_a.clone(), offset: 0, rows: 1 }],
            scales: vec![TablePart { path: shard_b, offset: 0, rows: 1 }],
        }];

        // Non-SparkNest existing directory -> SparkLocalMount.
        let non_ns = select_engram_load_route_with(
            dir.path(),
            &layers,
            Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "not a SparkNest namespace",
            )),
            |_| true,
        )
        .unwrap();
        assert!(matches!(non_ns, EngramLoadRoute::SparkLocalMount { .. }));

        // SparkNest namespace where one shard lacks xattr -> SparkLocalMount.
        let partial = select_engram_load_route_with(
            dir.path(),
            &layers,
            Ok((dir.path().to_path_buf(), "spark0".into())),
            |p| p == shard_a.as_path(),
        )
        .unwrap();
        assert!(matches!(partial, EngramLoadRoute::SparkLocalMount { .. }));

        // SparkNest namespace where all shards are pushable -> SparkNestPush!
        let push = select_engram_load_route_with(
            dir.path(),
            &layers,
            Ok((dir.path().to_path_buf(), "spark0".into())),
            |_| true,
        )
        .unwrap();
        assert_eq!(
            push,
            EngramLoadRoute::SparkNestPush {
                mount: dir.path().to_path_buf(),
                host: "spark0".into(),
            }
        );
    }

    #[test]
    fn invalid_engram_push_plan_inputs_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("data.bin");
        write_bytes(&file, &[0u8; 4096]);
        let cols: [&[u64]; 1] = [&[4]];
        let map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 2).unwrap();

        let bad_rows = vec![EngramLayerSource::SinglePlane {
            row_bytes: ENGRAM_FP8_ROW_BYTES,
            parts: vec![TablePart { path: file.clone(), offset: 0, rows: 3 }],
        }];
        assert!(build_engram_host_push_plan(dir.path(), &map, &bad_rows).is_err());

        let bad_enc = vec![EngramLayerSource::SinglePlane {
            row_bytes: ENGRAM_NVFP4_ROW_BYTES,
            parts: vec![TablePart { path: file.clone(), offset: 0, rows: 4 }],
        }];
        assert!(build_engram_host_push_plan(dir.path(), &map, &bad_enc).is_err());

        let zero_width = vec![EngramLayerSource::SinglePlane {
            row_bytes: 0,
            parts: vec![TablePart { path: file, offset: 0, rows: 4 }],
        }];
        assert!(build_engram_host_push_plan(dir.path(), &map, &zero_width).is_err());
    }

    #[test]
    fn single_plane_push_and_local_mount_cover_unaligned_columns_cross_shard_reads_and_exact_arena_sizing() {
        use cuteafd_core::remote_arena::{
            ENGRAM_HY4_FLASH_FP8_ROW_BYTES, ENGRAM_QWEN4_BF16_ROW_BYTES,
            ENGRAM_QWEN4_FP8_ROW_BYTES, ENGRAM_QWEN4_MOE_FP8_ROW_BYTES, REMOTE_ARENA_THP_BYTES,
        };

        let dir = tempfile::tempdir().unwrap();

        // 1. Cover all 4 single-plane family widths {100, 128, 160, 320} B with prime column row
        //    counts packed contiguously across ranks (producing non-4KiB-aligned and non-64B-aligned
        //    column start offsets) AND shard boundaries cutting directly across columns (cross-shard reads).
        let prime_cols: [u64; 16] = [
            13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73,
        ];
        for (label, row_bytes, num_layers, num_ranks) in [
            ("hy4_100b_4layers", ENGRAM_HY4_FLASH_FP8_ROW_BYTES, 4usize, 4usize),
            ("qwen4_moe_128b", ENGRAM_QWEN4_MOE_FP8_ROW_BYTES, 1, 6),
            ("qwen4_fp8_160b", ENGRAM_QWEN4_FP8_ROW_BYTES, 1, 6),
            ("qwen4_bf16_320b", ENGRAM_QWEN4_BF16_ROW_BYTES, 1, 6),
        ] {
            let layer_cols: Vec<&[u64]> = (0..num_layers).map(|_| &prime_cols[..]).collect();
            let map = EngramColumnMap::from_layer_columns(&layer_cols, row_bytes, num_ranks).unwrap();

            // Confirm contiguous packing actually exercises unaligned column starts!
            let has_unaligned_4k = map
                .all_columns()
                .any(|c| c.remote_base_offset > 0 && c.remote_base_offset % 4096 != 0);
            assert!(
                has_unaligned_4k,
                "{label}: expected unaligned contiguous column starts across ranks"
            );
            if row_bytes == ENGRAM_HY4_FLASH_FP8_ROW_BYTES {
                let has_unaligned_64 = map
                    .all_columns()
                    .any(|c| c.remote_base_offset > 0 && c.remote_base_offset % 64 != 0);
                assert!(
                    has_unaligned_64,
                    "{label}: 100 B x prime must exercise sub-cacheline-aligned remote_base_offset"
                );
            }

            let mut sources = Vec::with_capacity(num_layers);
            let mut references = Vec::with_capacity(num_layers);
            for layer in 0..num_layers {
                let total_rows = map.layer_rows(layer).unwrap() as usize;
                let mut ref_bytes = vec![0u8; total_rows * row_bytes];
                for r in 0..total_rows {
                    for b in 0..row_bytes {
                        ref_bytes[r * row_bytes + b] =
                            ((layer * 89 + r * 37 + b * 13 + row_bytes) % 251) as u8;
                    }
                }
                // Split into 7 uneven shards with non-zero byte headers so single columns span
                // across 2 or even 3 shard files (matching Qwen's 128-shard / 16-head layout).
                let shard_rows: [usize; 7] = [20, 45, 90, 110, 140, 160, total_rows - 565];
                let mut parts = Vec::with_capacity(shard_rows.len());
                let mut row_cursor = 0usize;
                for (shard_idx, &count) in shard_rows.iter().enumerate() {
                    let header_pad = 17 + shard_idx * 13; // intentionally unaligned file offsets
                    let shard_path = dir
                        .path()
                        .join(format!("{label}_l{layer}_shard_{shard_idx:03}.bin"));
                    let mut blob = vec![0xCCu8; header_pad];
                    blob.extend_from_slice(
                        &ref_bytes[row_cursor * row_bytes..(row_cursor + count) * row_bytes],
                    );
                    blob.extend_from_slice(&[0xBBu8; 11]); // trailing bytes after tensor
                    write_bytes(&shard_path, &blob);
                    parts.push(TablePart {
                        path: shard_path,
                        offset: header_pad as u64,
                        rows: count as u64,
                    });
                    row_cursor += count;
                }
                assert_eq!(row_cursor, total_rows);
                sources.push(EngramRowSource::SinglePlane { row_bytes, parts });
                references.push(ref_bytes);
            }

            // Build SparkNest contiguous push plan and verify exact bytes & per-rank accounting.
            let push_plan = build_engram_host_push_plan(dir.path(), &map, &sources).unwrap();
            assert!(push_plan.interleaved);
            assert_eq!(push_plan.row_bytes, row_bytes);
            assert_eq!(push_plan.paired_widths, None);
            assert_eq!(push_plan.kind, EngramPushPassKind::Interleaved);
            assert_eq!(push_plan.per_rank_arena_bytes, map.per_rank_arena_bytes() as u64);
            for pat in &push_plan.plan.plan.patterns {
                assert!(pat.dims.is_empty(), "{label}: single-plane plan must be 100% contiguous");
            }

            let pushed_arenas: Vec<Vec<u8>> = (0..num_ranks)
                .map(|rank| {
                    let used = map.rank_used_bytes(rank).unwrap();
                    assert_eq!(push_plan.rank_total_bytes(rank), used);
                    replay_plan_for_rank(dir.path(), &push_plan, rank as u32, used as usize)
                })
                .collect();

            // Load the exact same columns via Spark-local parallel mount reader.
            let local_arenas: Vec<Vec<u8>> = (0..num_ranks)
                .map(|rank| {
                    let used = map.rank_used_bytes(rank).unwrap() as usize;
                    let mut arena = vec![0x5Au8; used];
                    let stats =
                        load_rank_engram_from_local_mount(&mut arena, &map, &sources, rank, 4)
                            .unwrap();
                    assert!(stats.interleaved);
                    assert_eq!(stats.bytes, used as u64);
                    arena
                })
                .collect();

            for layer in 0..num_layers {
                let total_rows = map.layer_rows(layer).unwrap();
                for row in 0..total_rows {
                    let loc = map.locate(layer, row).unwrap();
                    let off = loc.remote_offset as usize;
                    let expected = &references[layer]
                        [row as usize * row_bytes..(row as usize + 1) * row_bytes];
                    assert_eq!(
                        &pushed_arenas[loc.rank][off..off + row_bytes],
                        expected,
                        "{label} SparkNest push mismatch at layer={layer} row={row} rank={} off={off}",
                        loc.rank
                    );
                    assert_eq!(
                        &local_arenas[loc.rank][off..off + row_bytes],
                        expected,
                        "{label} SparkLocalMount mismatch at layer={layer} row={row} rank={} off={off}",
                        loc.rank
                    );
                }
            }
        }

        // 2. Verify exact `per_rank_arena_bytes()` sizing for 16 near-equal Qwen heads across 6
        //    Sparks: heaviest ranks hold 3 heads (18.75% vs 16.67% ideal), so per_rank_arena_bytes
        //    rounds the heaviest rank up to 2 MiB THP and strictly exceeds total_bytes / 6.
        let qwen_16_heads: [u64; 16] = [
            10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
            10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
            10_000_303, 10_000_333,
        ];
        let qwen_map = EngramColumnMap::from_layer_columns(
            &[&qwen_16_heads[..]],
            ENGRAM_QWEN4_MOE_FP8_ROW_BYTES,
            6,
        )
        .unwrap();
        let total_table_bytes: u64 = qwen_16_heads.iter().sum::<u64>() * ENGRAM_QWEN4_MOE_FP8_ROW_BYTES as u64;
        let max_rank_used = (0..6)
            .map(|r| qwen_map.rank_used_bytes(r).unwrap())
            .max()
            .unwrap();
        let min_rank_used = (0..6)
            .map(|r| qwen_map.rank_used_bytes(r).unwrap())
            .min()
            .unwrap();
        // 4 ranks hold 3 heads, 2 ranks hold 2 heads.
        assert!(max_rank_used > total_table_bytes / 6);
        assert!(max_rank_used > min_rank_used);
        let expected_arena = max_rank_used.div_ceil(REMOTE_ARENA_THP_BYTES as u64)
            * REMOTE_ARENA_THP_BYTES as u64;
        assert_eq!(qwen_map.per_rank_arena_bytes() as u64, expected_arena);
        assert_eq!(qwen_map.per_rank_arena_bytes() % REMOTE_ARENA_THP_BYTES, 0);
    }
}
