//! Native paired or row-interleaved engram tables on the shared mapped-table
//! infrastructure (`formats::mapped_table`): mapping, the layer's bounded row
//! cache, row reads through the shared read reactor, and per-table stats.
use cuteafd_loader_io::formats::mapped_table::row_cache::RowCache;
use cuteafd_loader_io::formats::mapped_table::{GatherMode, PreparedTableGather, ReadPriority};
use cuteafd_loader_io::{MappedTable, RowFormat};
use anyhow::{ensure, Context, Result};
use std::sync::Arc;

pub use cuteafd_loader_io::formats::mapped_table::remote::{
    SparkTableRead as SparkEngramRead, SparkTableReader as SparkEngramReader, SpotCheckTable,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngramEncoding {
    Fp8,
    Nvfp4,
    Int8Row,
    PackedRowFq6,
}
impl EngramEncoding {
    pub fn weight_bytes(self) -> usize {
        match self {
            Self::Fp8 | Self::Int8Row => 256,
            Self::Nvfp4 => 128,
            Self::PackedRowFq6 => 192,
        }
    }
    pub fn scale_bytes(self) -> usize {
        match self {
            Self::Fp8 => 8,
            Self::Nvfp4 => 16,
            Self::Int8Row | Self::PackedRowFq6 => 2,
        }
    }
    pub fn row_bytes(self) -> usize { self.weight_bytes() + self.scale_bytes() }
    /// True when per-row scales exceed the 8-byte FP8 scale plane and are packed into the tail
    /// of the 256-byte weight plane instead (NVFP4: 128 B weights + 16 B scales).
    /// FP8 (256+8), Int8Row (256+2), and PackedRowFq6 (192+2) use the separate scale plane with
    /// zero host staging or GPU scratch growth.
    pub const fn scales_in_weight_plane(self) -> bool {
        matches!(self, Self::Nvfp4)
    }
    /// Byte offset of the scale plane inside a `capacity`-token fixed Engram staging payload
    /// (`capacity * (24 * (256 + 8) + 1)` bytes). Shared by pinned gather staging and borrowed
    /// upload paths so plane offsets cannot drift.
    pub const fn staging_scale_offset(self, capacity: usize) -> usize {
        if self.scales_in_weight_plane() {
            capacity * 24 * 128
        } else {
            capacity * 24 * 256
        }
    }
}

pub struct EngramTable {
    weights: MappedTable,
    scales: Option<MappedTable>,
    encoding: EngramEncoding,
    global_scale: f32,
    /// The layer's bounded row cache: every gather and look-ahead read lands here.
    cache: Arc<RowCache>,
    /// Optional Spark RemoteArena one-sided RDMA reader (`ENGRAM_PLACEMENT=spark` / `auto`).
    spark_reader: Option<Arc<dyn SparkEngramReader>>,
}

/// A small cache for tables built outside the serving pipeline (tests, tools);
/// [`EngramTable::set_cache_shares`] sizes the serving one.
const DEFAULT_SHARES: [usize; 2] = [4096, 1024];

/// Rows of one table read into private buffers through the mapped-table hybrid
/// (resident rows copied now, misses on the shared read reactor).
pub struct RowRead {
    weight: PreparedTableGather,
    scale: Option<PreparedTableGather>,
    weights: Vec<u8>,
    scales: Vec<u8>,
    widths: [usize; 2],
    /// Rows not resident when the read started (a device read for each).
    misses: usize,
}

impl RowRead {
    /// Block until every row has landed.
    pub fn finish(&mut self, table: &EngramTable) -> Result<()> {
        let (mut weight_done, mut scale_done) = (false, self.scale.is_none());
        while !weight_done || !scale_done {
            if !weight_done { weight_done = self.weight.step(&table.weights, &mut self.weights)?; }
            if !scale_done {
                let scales = table.scales.as_ref().context("paired engram has no scale table")?;
                scale_done = self.scale.as_mut().expect("paired read").step(scales, &mut self.scales)?;
            }
        }
        Ok(())
    }
    /// Row `index` as the cache stores it: weight bytes, then scale bytes.
    pub fn row(&self, index: usize) -> [&[u8]; 2] {
        let [w, s] = self.widths;
        [&self.weights[index * w..(index + 1) * w], &self.scales[index * s..(index + 1) * s]]
    }
    pub fn misses(&self) -> usize { self.misses }
    /// Land whatever has completed without waiting; true once every row is here.
    pub fn poll(&mut self, table: &EngramTable) -> Result<bool> {
        let weight_done = self.weight.poll(&table.weights, &mut self.weights)?;
        let scale_done = match self.scale.as_mut() {
            None => true,
            Some(scale) => scale.poll(table.scales.as_ref().context("paired engram has no scale table")?, &mut self.scales)?,
        };
        Ok(weight_done && scale_done)
    }
}

impl EngramTable {
    fn assemble(weights: MappedTable, scales: Option<MappedTable>, encoding: EngramEncoding, global_scale: f32)
        -> Result<Self> {
        let width = weights.row_bytes() + scales.as_ref().map_or(0, MappedTable::row_bytes);
        let cache = RowCache::new(width, DEFAULT_SHARES, weights.shared_stats())?;
        Ok(Self { weights, scales, encoding, global_scale, cache, spark_reader: None })
    }
    /// Replace the row cache with one of `shares` (prefill, decode) rows, before
    /// the table is shared or a Spark reader is attached.
    pub fn set_cache_shares(&mut self, shares: [usize; 2]) -> Result<()> {
        ensure!(
            self.spark_reader.is_none(),
            "cannot replace EngramTable RowCache after attaching a SparkEngramReader"
        );
        self.cache = RowCache::new(self.cache.width(), shares, self.weights.shared_stats())?;
        Ok(())
    }
    /// Replace the row cache with explicit `capacity >= shares[0] + shares[1]` on plain anonymous memory.
    pub fn set_cache_capacity(&mut self, capacity: usize, shares: [usize; 2]) -> Result<()> {
        ensure!(
            self.spark_reader.is_none(),
            "cannot replace EngramTable RowCache after attaching a SparkEngramReader"
        );
        self.cache = RowCache::with_capacity(self.cache.width(), capacity, shares, self.weights.shared_stats())?;
        Ok(())
    }
    /// Replace the row cache with an opt-in best-effort 2 MiB THP-backed [`RowCache`] for
    /// coordinator RDMA landings (falls back cleanly to 4 KiB pages on fragmented hosts).
    pub fn set_cache_with_thp(
        &mut self,
        capacity: usize,
        shares: [usize; 2],
        tag: cuteafd_ffi::memory_ledger::Tag,
    ) -> Result<()> {
        ensure!(
            self.spark_reader.is_none(),
            "cannot replace EngramTable RowCache after attaching a SparkEngramReader"
        );
        self.cache = RowCache::with_thp_backing(self.cache.width(), capacity, shares, self.weights.shared_stats(), tag)?;
        Ok(())
    }
    /// Replace the row cache with an opt-in best-effort 2 MiB THP-backed [`RowCache`] using an
    /// injectable [`ThpSystem`] probe for deterministic CPU tests.
    pub fn set_cache_with_thp_system(
        &mut self,
        capacity: usize,
        shares: [usize; 2],
        tag: cuteafd_ffi::memory_ledger::Tag,
        sys: &dyn cuteafd_ffi::thp_arena::ThpSystem,
    ) -> Result<()> {
        ensure!(
            self.spark_reader.is_none(),
            "cannot replace EngramTable RowCache after attaching a SparkEngramReader"
        );
        self.cache = RowCache::with_thp_backing_system(
            self.cache.width(),
            capacity,
            shares,
            self.weights.shared_stats(),
            tag,
            sys,
        )?;
        Ok(())
    }
    /// Attach a Spark RemoteArena one-sided RDMA reader before sharing the table.
    ///
    /// Fails closed if a reader is already attached (preventing orphaning an in-flight reader and
    /// its `RowCache` MR registration) or if `reader.cache()` is not the exact [`RowCache`]
    /// currently installed on this table (`Arc::ptr_eq`), preventing one-sided RDMA landings from
    /// targeting a stale cache.
    pub fn attach_spark_reader(&mut self, reader: Arc<dyn SparkEngramReader>) -> Result<()> {
        ensure!(
            self.spark_reader.is_none(),
            "EngramTable already has a SparkEngramReader attached"
        );
        ensure!(
            Arc::ptr_eq(reader.cache(), &self.cache),
            "SparkEngramReader RowCache identity mismatch: reader targets a different RowCache than this EngramTable"
        );
        self.spark_reader = Some(reader);
        Ok(())
    }
    pub fn spark_reader(&self) -> Option<&Arc<dyn SparkEngramReader>> {
        self.spark_reader.as_ref()
    }
    /// Drains any attached Spark RemoteArena reader via `#408` `fail_and_drain` on terminal
    /// scheduler shutdown. Idempotent when already drained.
    pub fn fail_and_drain_spark_reader(&self, reason: &str) {
        if let Some(reader) = &self.spark_reader {
            reader.fail_and_drain(reason);
        }
    }
    pub fn is_spark_backed(&self) -> bool {
        self.spark_reader.is_some()
    }
    pub fn is_spark_active(&self) -> bool {
        self.spark_reader.as_ref().is_some_and(|r| r.is_active())
    }
    pub fn cache(&self) -> &Arc<RowCache> { &self.cache }
    /// Bytes of one cached row: weight then scale.
    pub fn row_width(&self) -> usize { self.cache.width() }

    /// Release clean OS page cache behind the local weight and scale mappings (`POSIX_FADV_DONTNEED`),
    /// called after coordinator RDMA Engram fill + 1,024-row spot-check (RFC #425 R2 §4b).
    pub fn drop_cached(&self) {
        self.weights.drop_cached();
        if let Some(scales) = &self.scales {
            scales.drop_cached();
        }
    }

    /// Packs contiguous rows `[start_row, start_row + row_count)` in `[weight|scale]` byte order
    /// into `dst` for BOTH FP8 (264 B/row, paired or strided) and NVFP4 (144 B/row, paired),
    /// optionally dropping clean page cache behind each read slice (RFC #425 R2 §4b).
    pub fn pack_row_range(
        &self,
        start_row: u64,
        row_count: usize,
        dst: &mut [u8],
        drop_cached: bool,
    ) -> Result<()> {
        let width = self.row_width();
        let expected = row_count
            .checked_mul(width)
            .context("engram pack_row_range byte length overflow")?;
        ensure!(
            dst.len() == expected,
            "engram pack_row_range destination length {} != expected {expected}",
            dst.len()
        );
        if row_count == 0 {
            return Ok(());
        }
        match &self.scales {
            None => {
                // Strided FP8 already stores `[weight(256)|scale(8)]` contiguously per row.
                self.weights.read_row_range(start_row, row_count, dst, drop_cached)?;
            }
            Some(scales) => {
                let w = self.weights.row_bytes();
                let s = scales.row_bytes();
                let mut w_buf = vec![0u8; row_count * w];
                let mut s_buf = vec![0u8; row_count * s];
                self.weights.read_row_range(start_row, row_count, &mut w_buf, drop_cached)?;
                scales.read_row_range(start_row, row_count, &mut s_buf, drop_cached)?;
                for i in 0..row_count {
                    let row_dst = &mut dst[i * width..(i + 1) * width];
                    row_dst[..w].copy_from_slice(&w_buf[i * w..(i + 1) * w]);
                    row_dst[w..].copy_from_slice(&s_buf[i * s..(i + 1) * s]);
                }
            }
        }
        Ok(())
    }

    /// Packs arbitrary row IDs in `[weight|scale]` byte order from the local `MappedTable`s
    /// into `dst` (used by the post-fill 1,024-row per-column spot-check, RFC #425 R2 §4b).
    pub fn pack_rows(&self, rows: &[u64], dst: &mut [u8]) -> Result<()> {
        let width = self.row_width();
        let expected = rows
            .len()
            .checked_mul(width)
            .context("engram pack_rows byte length overflow")?;
        ensure!(
            dst.len() == expected,
            "engram pack_rows destination length {} != expected {expected}",
            dst.len()
        );
        if rows.is_empty() {
            return Ok(());
        }
        match &self.scales {
            None => {
                self.weights.gather_into(rows, dst)?;
            }
            Some(scales) => {
                let w = self.weights.row_bytes();
                let s = scales.row_bytes();
                let mut w_buf = vec![0u8; rows.len() * w];
                let mut s_buf = vec![0u8; rows.len() * s];
                self.weights.gather_into(rows, &mut w_buf)?;
                scales.gather_into(rows, &mut s_buf)?;
                for i in 0..rows.len() {
                    let row_dst = &mut dst[i * width..(i + 1) * width];
                    row_dst[..w].copy_from_slice(&w_buf[i * w..(i + 1) * w]);
                    row_dst[w..].copy_from_slice(&s_buf[i * s..(i + 1) * s]);
                }
            }
        }
        Ok(())
    }

    /// Explicit local `MappedTable` read (NEVER routes to Spark RemoteArena), used for
    /// failed-slot re-reads and mid-burst Spark failover (RFC #425 R2 §4c, I6).
    pub fn start_local_read(&self, rows: &[u64], priority: ReadPriority, mode: GatherMode) -> Result<RowRead> {
        self.start_read_window(rows, priority, 2, mode)
    }
    /// [`Self::start_read`] holding at most `window` reactor buffers per plane
    /// (a paired table reads two planes, each with its own buffer).
    pub fn start_read_window(&self, rows: &[u64], priority: ReadPriority, window: usize, mode: GatherMode)
        -> Result<RowRead> {
        let slots: Vec<usize> = (0..rows.len()).collect();
        let weight_width = self.weights.row_bytes();
        let mut weights = vec![0; rows.len() * weight_width];
        match &self.scales {
            None => {
                let weight = self.weights.prepare_gather(rows, &slots, &mut weights, priority, window.clamp(1, 2), mode)?;
                let misses = weight.misses();
                Ok(RowRead { weight, scale: None, weights, scales: Vec::new(), widths: [weight_width, 0], misses })
            }
            Some(table) => {
                let mut scales = vec![0; rows.len() * table.row_bytes()];
                // Both tables start before either is waited for; one buffer window each.
                let weight = self.weights.prepare_gather(rows, &slots, &mut weights, priority, 1, mode)?;
                let scale = table.prepare_gather(rows, &slots, &mut scales, priority, 1, mode)?;
                let misses = weight.misses().max(scale.misses());
                Ok(RowRead { weight, scale: Some(scale), weights, scales, widths: [weight_width, table.row_bytes()],
                    misses })
            }
        }
    }
    pub fn encoding(&self) -> EngramEncoding { self.encoding }
    pub fn global_scale(&self) -> f32 { self.global_scale }
    pub fn new_nvfp4(weights: MappedTable, scales: MappedTable, global_scale: f32) -> Result<Self> {
        ensure!(weights.rows() == scales.rows() && weights.row_bytes() == 128 && scales.row_bytes() == 16,
            "NVFP4 engram requires paired 128-byte weight and 16-byte scale rows");
        ensure!(global_scale.is_finite() && global_scale > 0.0, "invalid NVFP4 engram global scale");
        Self::assemble(weights, Some(scales), EngramEncoding::Nvfp4, global_scale)
    }
    /// Build a mapped FITQ 2.0 `int8row` Engram table (`256 B` U8 weights + `2 B` F16 scales,
    /// `258 B/row`, zero eager scale/table loads).
    pub fn new_int8row(weights: MappedTable, scales: MappedTable) -> Result<Self> {
        ensure!(
            weights.rows() == scales.rows()
                && weights.row_bytes() == 256
                && weights.format().dtype == cuteafd_core::DType::U8
                && scales.row_bytes() == 2
                && scales.format().dtype == cuteafd_core::DType::F16,
            "FITQ 2.0 int8row engram requires paired 256-byte U8 rows and 2-byte F16 scales"
        );
        Self::assemble(weights, Some(scales), EngramEncoding::Int8Row, 1.0)
    }
    /// Build a mapped FITQ 2.0 `packedrow (fq6)` Engram table (`192 B` packed U32 streams mapped
    /// as opaque U8 + `2 B` F16 scales, `194 B/row`, zero eager scale/table loads) with the
    /// validated manifest FP32 `unit_bits` (never silently hardcoded).
    pub fn new_packedrow_fq6(streams: MappedTable, scales: MappedTable, unit_bits: u32) -> Result<Self> {
        ensure!(
            streams.rows() == scales.rows()
                && streams.row_bytes() == 192
                && streams.format().dtype == cuteafd_core::DType::U8
                && scales.row_bytes() == 2
                && scales.format().dtype == cuteafd_core::DType::F16,
            "FITQ 2.0 packedrow (fq6) engram requires paired 192-byte stream rows and 2-byte F16 scales"
        );
        ensure!(
            unit_bits == cuteafd_loader_io::formats::fitq2::FITQ2_FQ6_UNIT_BITS,
            "non-canonical FITQ 2.0 packedrow fq6 unit 0x{unit_bits:08x} (expected 0x{:08x})",
            cuteafd_loader_io::formats::fitq2::FITQ2_FQ6_UNIT_BITS
        );
        let unit = f32::from_bits(unit_bits);
        ensure!(unit.is_finite() && unit > 0.0, "invalid FITQ 2.0 packedrow fq6 unit {unit}");
        Self::assemble(streams, Some(scales), EngramEncoding::PackedRowFq6, unit)
    }
    /// Map a FITQ 2.0 Engram table (`int8row` or `packedrow (fq6)`, width `256`) directly from a
    /// validated manifest record with zero eager scale/table loads.
    ///
    /// # Safety
    /// The underlying checkpoint shard file must remain immutable until this table is dropped.
    pub unsafe fn from_fitq2_record(
        snapshot: &std::path::Path,
        name: &str,
        record: &cuteafd_loader_io::formats::fitq2::Record,
    ) -> Result<Self> {
        // SAFETY: forwarded from this function's immutable-shard contract.
        let mapped = unsafe { cuteafd_loader_io::MappedFitq2Table::open_record(snapshot, name, record)? };
        ensure!(
            mapped.cols() == 256,
            "{name}: V4.1 FITQ 2.0 engram table requires width 256, found {}",
            mapped.cols()
        );
        let (data, scales, encoding) = mapped.into_parts();
        data.name_stats(format!("{name}.data"));
        scales.name_stats(format!("{name}.scale"));
        match encoding {
            cuteafd_loader_io::Fitq2MappedTableEncoding::Int8Row { .. } => {
                Self::new_int8row(data, scales)
            }
            cuteafd_loader_io::Fitq2MappedTableEncoding::PackedRowFq6 { unit_bits, .. } => {
                Self::new_packedrow_fq6(data, scales, unit_bits)
            }
        }
    }
    pub fn weights(&self) -> &MappedTable {
        &self.weights
    }
    /// Row storage and optional separate scales, before the tables are shared.
    pub fn tables_mut(&mut self) -> (&mut MappedTable, Option<&mut MappedTable>) {
        (&mut self.weights, self.scales.as_mut())
    }
    pub fn scales(&self) -> Option<&MappedTable> { self.scales.as_ref() }
    pub fn is_strided(&self) -> bool { self.scales.is_none() }
    pub fn new_strided(rows: MappedTable) -> Result<Self> {
        ensure!(rows.row_bytes() == 264 && rows.format().dtype == cuteafd_core::DType::U8,
            "strided engram requires opaque U8 rows of 264 bytes");
        Self::assemble(rows, None, EngramEncoding::Fp8, 1.0)
    }
    /// Gather stats are kept on the weight table (scales share its rows).
    pub fn stats(&self) -> cuteafd_loader_io::TableStatsSnapshot {
        self.weights.stats().snapshot()
    }

    /// Map the official embedding and per-row scale tensors for one engram layer.
    ///
    /// # Safety
    /// All referenced checkpoint files must remain immutable until this table is dropped.
    pub unsafe fn from_catalog(catalog: &cuteafd_core::TensorCatalog, layer: u32) -> Result<Self> {
        use cuteafd_core::DType;
        use std::path::{Component, Path};
        let rows = match layer {
            1 => 384_006_168_usize,
            14 => 384_016_682_usize,
            _ => anyhow::bail!("V4.1 Flash has no engram table at layer {layer}"),
        };
        let map = |suffix: &str, dtype: DType, width: usize| -> Result<MappedTable> {
            let name = format!("layers.{layer}.engram.embed.{suffix}");
            let mut matching = catalog.tensors.iter().filter(|tensor| tensor.name == name);
            let tensor = matching
                .next()
                .with_context(|| format!("missing engram tensor {name}"))?;
            ensure!(matching.next().is_none(), "duplicate engram tensor {name}");
            ensure!(
                tensor.dtype == dtype && tensor.shape == [rows, width],
                "invalid native engram representation for {name}"
            );
            ensure!(
                tensor.byte_length == rows as u64 * width as u64,
                "invalid engram payload length for {name}"
            );
            ensure!(
                !tensor.file.is_empty()
                    && Path::new(&tensor.file)
                        .components()
                        .all(|part| matches!(part, Component::Normal(_))),
                "invalid engram checkpoint shard path"
            );
            // SAFETY: forwarded from this function's contract.
            let table = unsafe {
                MappedTable::single(
                    &Path::new(&catalog.snapshot_path).join(&tensor.file),
                    tensor.byte_offset,
                    rows as u64,
                    RowFormat::of(dtype, width)?,
                )?
            };
            table.name_stats(format!("engram.{layer}.{suffix}"));
            Ok(table)
        };
        let config_path = std::path::Path::new(&catalog.snapshot_path).join("config.json");
        if config_path.exists() {
            let config = crate::read_official_v41_config(Path::new(&catalog.snapshot_path))?;
            if config.strided_engram() {
                let prefix = format!("layers.{layer}.engram.embed.");
                let declared = config.engram_parts(layer as usize);
                let matching: Vec<_> = catalog.tensors.iter().filter(|t| t.name.starts_with(&prefix)).collect();
                ensure!(matching.len() == declared.len(), "mixed or missing strided engram parts");
                let parts = declared.iter().map(|part| {
                    let tensor = matching.iter().find(|t| t.name == part.tensor)
                        .with_context(|| format!("missing strided part {}", part.tensor))?;
                    ensure!(tensor.dtype == DType::U8 && tensor.shape == [part.rows, 264]
                        && tensor.byte_length == part.rows as u64 * 264, "invalid strided part {}", part.tensor);
                    ensure!(!tensor.file.is_empty() && Path::new(&tensor.file).components()
                        .all(|part| matches!(part, Component::Normal(_))), "invalid strided shard path");
                    Ok(cuteafd_loader_io::TablePart { path: Path::new(&catalog.snapshot_path).join(&tensor.file),
                        offset: tensor.byte_offset, rows: part.rows as u64 })
                }).collect::<Result<Vec<_>>>()?;
                // SAFETY: forwarded from this function's immutable checkpoint contract.
                let table = unsafe { MappedTable::open(&parts, RowFormat::of(DType::U8, 264)?)? };
                table.name_stats(format!("engram.{layer}.strided"));
                return Self::new_strided(table);
            }
        }
        Self::new(
            map("weight", DType::F8E4M3, 256)?,
            map("scale", DType::F8E8M0, 8)?,
        )
    }
    pub fn new(weights: MappedTable, scales: MappedTable) -> Result<Self> {
        ensure!(
            weights.rows() == scales.rows(),
            "engram weight/scale row counts differ"
        );
        ensure!(
            weights.row_bytes() == 256 && scales.row_bytes() == 8,
            "native engram rows require 256 FP8 bytes and eight UE8M0 scale bytes"
        );
        Self::assemble(weights, Some(scales), EngramEncoding::Fp8, 1.0)
    }
}

impl SpotCheckTable for EngramTable {
    fn row_width(&self) -> usize {
        EngramTable::row_width(self)
    }
    fn cache(&self) -> &Arc<RowCache> {
        EngramTable::cache(self)
    }
    fn pack_rows(&self, rows: &[u64], dst: &mut [u8]) -> Result<()> {
        EngramTable::pack_rows(self, rows, dst)
    }
    fn drop_cached(&self) {
        EngramTable::drop_cached(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::formats::mapped_table::row_cache::DmaHold;
    use std::io::Write;

    #[test]
    fn official_size_catalog_maps_sparse_shard_and_rejects_eager_loading() -> Result<()> {
        use cuteafd_core::{DType, ModelFacts, TensorCatalog, TensorInfo, TensorRole};
        use std::io::{Seek, SeekFrom};
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("engram.safetensors");
        let mut shard = std::fs::File::create(&path)?;
        let rows = 384_006_168_usize;
        let weight_offset = 13_u64;
        let scale_offset = weight_offset + rows as u64 * 256;
        shard.set_len(scale_offset + rows as u64 * 8)?;
        shard.seek(SeekFrom::Start(scale_offset - 256))?;
        shard.write_all(&[0x38; 256])?;
        shard.seek(SeekFrom::Start(scale_offset + (rows as u64 - 1) * 8))?;
        shard.write_all(&[127; 8])?;
        let mut catalog = TensorCatalog {
            model_id: "deepseek-ai/DeepSeek-V4.1-Flash".into(),
            snapshot_path: directory.path().to_str().unwrap().into(),
            facts: ModelFacts::default(),
            tensors: [
                ("weight", DType::F8E4M3, 256, weight_offset),
                ("scale", DType::F8E8M0, 8, scale_offset),
            ]
            .into_iter()
            .map(|(suffix, dtype, width, offset)| TensorInfo {
                name: format!("layers.1.engram.embed.{suffix}"),
                file: "engram.safetensors".into(),
                dtype,
                shape: vec![rows, width],
                byte_offset: offset,
                byte_length: rows as u64 * width as u64,
                role: TensorRole::Other,
                layer_id: Some(1),
                expert_id: None,
                is_quantization_metadata: suffix == "scale",
            })
            .collect(),
        };
        let table = unsafe { EngramTable::from_catalog(&catalog, 1)? };
        let mut weights = [0; 256];
        let mut scales = [0; 8];
        table
            .weights()
            .gather_into(&[rows as u64 - 1], &mut weights)?;
        table
            .scales().unwrap()
            .gather_into(&[rows as u64 - 1], &mut scales)?;
        assert_eq!(weights, [0x38; 256]);
        assert_eq!(scales, [127; 8]);
        assert!(cuteafd_loader_io::load_tensor_bytes(&catalog, "layers.1.engram.embed.weight").is_err());
        assert!(
            cuteafd_loader_io::read_tensor_bytes_into(&catalog, "layers.1.engram.embed.scale", &mut [])
                .is_err()
        );
        assert!(unsafe { EngramTable::from_catalog(&catalog, 2) }.is_err());
        catalog.tensors[1].dtype = DType::U8;
        assert!(unsafe { EngramTable::from_catalog(&catalog, 1) }.is_err());
        Ok(())
    }

    #[test]
    fn attach_spark_reader_enforces_exact_row_cache_identity_and_locks_cache_replacement() -> Result<()> {
        struct StubReader {
            cache: Arc<RowCache>,
        }
        impl SparkEngramReader for StubReader {
            fn start_read(
                &self,
                _: &[u64],
                _: &[u32],
                _: Option<DmaHold>,
                _: &[u64],
                _: ReadPriority,
            ) -> Result<Box<dyn SparkEngramRead>> {
                anyhow::bail!("stub")
            }
            fn is_active(&self) -> bool { true }
            fn scratch_bytes_per_lane(&self) -> usize { 0 }
            fn cache(&self) -> &Arc<RowCache> { &self.cache }
            fn fail_and_drain(&self, _reason: &str) {}
        }

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("strided.bin");
        std::fs::File::create(&path)?.set_len(16 * 264)?;
        // SAFETY: immutable temp file lives for the test.
        let mt = unsafe {
            MappedTable::single(&path, 0, 16, RowFormat::of(cuteafd_core::DType::U8, 264)?)?
        };
        let mut table = EngramTable::new_strided(mt)?;
        let foreign_cache = RowCache::new(264, [4, 2], Arc::new(cuteafd_loader_io::TableStats::default()))?;
        let foreign_reader: Arc<dyn SparkEngramReader> = Arc::new(StubReader { cache: foreign_cache });
        let err = table
            .attach_spark_reader(foreign_reader)
            .expect_err("foreign RowCache reader must fail closed");
        assert!(err.to_string().contains("RowCache identity mismatch"), "{err:#}");
        assert!(!table.is_spark_backed());

        // Matching cache attaches cleanly, and replacing the cache afterwards fails closed.
        let matching_reader: Arc<dyn SparkEngramReader> = Arc::new(StubReader {
            cache: Arc::clone(table.cache()),
        });
        table.attach_spark_reader(Arc::clone(&matching_reader))?;
        assert!(table.is_spark_backed());
        assert!(table.set_cache_shares([8, 4]).is_err());
        assert!(table.set_cache_capacity(16, [8, 4]).is_err());

        // Double attachment fails closed and preserves the originally attached reader.
        let second_reader: Arc<dyn SparkEngramReader> = Arc::new(StubReader {
            cache: Arc::clone(table.cache()),
        });
        let dup_err = table
            .attach_spark_reader(second_reader)
            .expect_err("double SparkEngramReader attachment must fail closed");
        assert!(
            dup_err
                .to_string()
                .contains("already has a SparkEngramReader attached"),
            "{dup_err:#}"
        );
        assert!(Arc::ptr_eq(
            table.spark_reader().expect("original reader preserved"),
            &matching_reader
        ));
        Ok(())
    }

    #[test]
    fn fitq2_engram_tables_map_official_384m_sparse_shards_with_zero_eager_reads() -> Result<()> {
        use cuteafd_core::DType;
        use cuteafd_loader_io::formats::fitq2::{
            Kind, Record, FITQ2_FQ6_MARKER, FITQ2_FQ6_UNIT_BITS,
        };
        use cuteafd_loader_io::SafetensorsTensorMetadata;
        use std::collections::BTreeMap;
        use std::os::unix::fs::FileExt;

        const ROWS: usize = 384_006_168;
        const HIGH_ROW: u64 = 384_006_167;
        let dir = tempfile::tempdir()?;

        for (encoding, shard_name, data_field, data_dtype, data_shape, data_w, kind) in [
            (
                EngramEncoding::Int8Row,
                "model-00064-of-00065.safetensors",
                "u8",
                DType::U8,
                vec![ROWS, 256],
                256usize,
                Kind::Int8Row,
            ),
            (
                EngramEncoding::PackedRowFq6,
                "model-00053-of-00054.safetensors",
                "streams",
                DType::Unknown("U32".into()),
                vec![ROWS, 48],
                192usize,
                Kind::PackedRow {
                    marker: FITQ2_FQ6_MARKER,
                    unit_bits: FITQ2_FQ6_UNIT_BITS,
                },
            ),
        ] {
            let path = dir.path().join(shard_name);
            let data_off = 512u64;
            let scale_off = data_off + ROWS as u64 * data_w as u64;
            let file = std::fs::File::create(&path)?;
            file.set_len(scale_off + ROWS as u64 * 2)?;
            let row_data: Vec<u8> = (0..data_w).map(|i| ((i * 29 + 11) % 251 + 1) as u8).collect();
            let row_scale = 0x3c00u16.to_le_bytes();
            file.write_all_at(&row_data, data_off + HIGH_ROW * data_w as u64)?;
            file.write_all_at(&row_scale, scale_off + HIGH_ROW * 2)?;

            let mut parts = BTreeMap::new();
            parts.insert(
                data_field.into(),
                SafetensorsTensorMetadata {
                    name: format!("layers.1.engram.embed.weight.{data_field}"),
                    dtype: data_dtype,
                    shape: data_shape,
                    byte_offset: data_off,
                    byte_length: ROWS as u64 * data_w as u64,
                },
            );
            parts.insert(
                "scale".into(),
                SafetensorsTensorMetadata {
                    name: "layers.1.engram.embed.weight.scales".into(),
                    dtype: DType::F16,
                    shape: vec![ROWS],
                    byte_offset: scale_off,
                    byte_length: ROWS as u64 * 2,
                },
            );
            let record = Record {
                kind,
                shape: vec![ROWS, 256],
                layer: 1,
                role: "table".into(),
                shard: shard_name.into(),
                parts,
            };

            // SAFETY: immutable sparse shard outlives the table in this test.
            let table = unsafe {
                EngramTable::from_fitq2_record(dir.path(), "layers.1.engram.embed.weight", &record)?
            };
            assert_eq!(table.encoding(), encoding);
            assert_eq!(table.row_width(), data_w + 2);
            assert!(!table.encoding().scales_in_weight_plane());
            assert_eq!(table.encoding().staging_scale_offset(64), 64 * 24 * 256);
            match encoding {
                EngramEncoding::Int8Row => assert_eq!(table.global_scale().to_bits(), 1.0f32.to_bits()),
                EngramEncoding::PackedRowFq6 => {
                    assert_eq!(table.global_scale().to_bits(), FITQ2_FQ6_UNIT_BITS);
                    // Non-canonical unit bits must fail closed on direct construction.
                    // SAFETY: immutable sparse shard outlives the temporary MappedTables.
                    let wm = unsafe {
                        MappedTable::single(&path, data_off, ROWS as u64, RowFormat::of(DType::U8, 192)?)?
                    };
                    // SAFETY: immutable sparse shard outlives the temporary MappedTables.
                    let sm = unsafe {
                        MappedTable::single(&path, scale_off, ROWS as u64, RowFormat::of(DType::F16, 1)?)?
                    };
                    assert!(EngramTable::new_packedrow_fq6(wm, sm, 0x3f80_0000).is_err());
                }
                _ => unreachable!(),
            }

            let mut packed = vec![0u8; data_w + 2];
            table.pack_rows(&[HIGH_ROW], &mut packed)?;
            assert_eq!(&packed[..data_w], row_data.as_slice());
            assert_eq!(&packed[data_w..], row_scale.as_slice());
        }
        Ok(())
    }
}
