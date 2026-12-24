//! Shared streaming weight-staging pipeline for native FITQ 2.0 checkpoints.
//!
//! Reads safetensors payloads strictly by logical manifest [`PhysicalPart`]
//! (never by HF tensor suffix), applies the exact FITQ 2.0 streaming transforms
//! (1-bit LSB sign unpack with `sign_in` record identity deduplication, single-pass
//! `fq6` planar -> `FITQ2_FQ6_STAGED_ORDER` for both dense and routed `fq6`,
//! `plain8` row-major -> Option-C lane-order tiling, and optional N64-major
//! routed expert restaging) using only bounded transient buffers, and writes
//! directly into preplanned arena views with zero retained dense or planar copies.
use crate::shared::{
    dense_trellis::CoreWeights,
    memory::{
        device::{Allocation, Device},
        weight_arena::DeviceWeightArena,
    },
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_io::formats::{
    dense_trellis::TrellisSide,
    fitq2::{
        fitq2_marker_tile_bytes, restage_expert_k16_row_n64_major_into, retile_plain8_tile_from_rows,
        stage_tile_words_into, tile_word_transform, unpack_signs_f16_range_into, Bf16Rows,
        SignUnpackCache, TileWordTransform,
        DECODE_ROWS, DECODE_THREADS, FITQ2_PLAIN8_TILE_BYTES,
    },
};
use cuteafd_loader_placement::{
    formats::fitq2::{
        DenseProjectionStaging, DenseTileTransform, ExactTensorStaging, ExpertTileOrder,
        PhysicalPart, RoutedLayerStaging, RoutedProjectionSource, EXACT_STREAM_CHUNK_BYTES,
    },
    serving_capacity::WeightArenaLayout,
};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    ops::Range,
    path::{Path, PathBuf},
};

/// Destination abstraction for preplanned FITQ 2.0 arena views.
///
/// Implemented by [`DeviceWeightArenaSink`] for real GPU weight arenas and by
/// [`HostArenaSink`] for pure-CPU verification and byte-coverage tests.
pub trait Fitq2ArenaSink {
    fn write_view(&mut self, view_name: &str, offset: usize, bytes: &[u8]) -> Result<()>;
    fn zero_view(&mut self, view_name: &str, offset: usize, len: usize) -> Result<()>;
}

/// Pure-CPU arena sink backed by one [`WeightArenaLayout`]-sized flat byte vector.
///
/// Enforces exact view extents, rejects out-of-bounds or overlapping writes, and
/// proves 100% view coverage with zero unwritten holes.
pub struct HostArenaSink {
    layout: WeightArenaLayout,
    backing: Vec<u8>,
    written: Vec<bool>,
}

impl HostArenaSink {
    pub fn new(layout: WeightArenaLayout) -> Self {
        let len = layout.bytes();
        Self {
            layout,
            backing: vec![0u8; len],
            written: vec![false; len],
        }
    }

    pub fn layout(&self) -> &WeightArenaLayout {
        &self.layout
    }

    pub fn backing(&self) -> &[u8] {
        &self.backing
    }

    pub fn view_bytes(&self, name: &str) -> Result<&[u8]> {
        let view = self
            .layout
            .view(name)
            .with_context(|| format!("{} lacks view {name}", self.layout.id()))?;
        Ok(&self.backing[view.offset()..view.offset() + view.bytes()])
    }

    fn checked_range(&self, view_name: &str, offset: usize, len: usize) -> Result<std::ops::Range<usize>> {
        let view = self
            .layout
            .view(view_name)
            .with_context(|| format!("{} lacks view {view_name}", self.layout.id()))?;
        let end = offset
            .checked_add(len)
            .context("FITQ 2.0 arena write offset overflow")?;
        ensure!(
            end <= view.bytes(),
            "{view_name}: write [{offset}..{end}) exceeds view length {}",
            view.bytes()
        );
        let start = view.offset() + offset;
        let abs_end = start + len;
        ensure!(
            self.written[start..abs_end].iter().all(|&b| !b),
            "{view_name}: overlapping write at [{offset}..{end})"
        );
        Ok(start..abs_end)
    }

    /// Verify every byte of every planned view was written once and padding was untouched.
    pub fn verify_complete(&self) -> Result<()> {
        let mut expected_written = 0usize;
        for (name, view) in self.layout.views() {
            let span = &self.written[view.offset()..view.offset() + view.bytes()];
            ensure!(
                span.iter().all(|&b| b),
                "{name}: incomplete FITQ 2.0 view coverage"
            );
            expected_written += view.bytes();
        }
        let total_written = self.written.iter().filter(|&&b| b).count();
        ensure!(
            total_written == expected_written,
            "unexpected writes outside planned views ({total_written} vs {expected_written})"
        );
        Ok(())
    }
}

impl Fitq2ArenaSink for HostArenaSink {
    fn write_view(&mut self, view_name: &str, offset: usize, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let range = self.checked_range(view_name, offset, bytes.len())?;
        self.backing[range.clone()].copy_from_slice(bytes);
        self.written[range].fill(true);
        Ok(())
    }

    fn zero_view(&mut self, view_name: &str, offset: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let range = self.checked_range(view_name, offset, len)?;
        self.backing[range.clone()].fill(0);
        self.written[range].fill(true);
        Ok(())
    }
}

/// Disjoint coalesced `[start..end)` byte coverage tracker for one device arena view.
///
/// Rejects out-of-bounds or overlapping writes immediately in O(log ranges) time with
/// O(ranges) host memory (1 interval during sequential streaming, never O(view_bytes)).
#[derive(Debug, Default)]
struct ViewCoverage {
    intervals: BTreeMap<usize, usize>,
}

impl ViewCoverage {
    fn check(&self, view_name: &str, view_bytes: usize, offset: usize, len: usize) -> Result<usize> {
        let end = offset
            .checked_add(len)
            .context("FITQ 2.0 device view offset overflow")?;
        ensure!(
            end <= view_bytes,
            "{view_name}: upload [{offset}..{end}) exceeds view length {view_bytes}"
        );
        if len == 0 {
            return Ok(end);
        }
        if let Some((&prev_start, &prev_end)) = self.intervals.range(..=offset).next_back() {
            ensure!(
                prev_end <= offset,
                "{view_name}: overlapping device upload at [{offset}..{end}) (conflicts with [{prev_start}..{prev_end}))"
            );
        }
        if let Some((&next_start, &next_end)) = self.intervals.range(offset..).next() {
            ensure!(
                end <= next_start,
                "{view_name}: overlapping device upload at [{offset}..{end}) (conflicts with [{next_start}..{next_end}))"
            );
        }
        Ok(end)
    }

    fn record(&mut self, offset: usize, end: usize) {
        if offset == end {
            return;
        }
        let mut merged_start = offset;
        let mut merged_end = end;
        if let Some((&prev_start, &prev_end)) = self.intervals.range(..=offset).next_back() {
            if prev_end == offset {
                merged_start = prev_start;
                self.intervals.remove(&prev_start);
            }
        }
        if let Some(&next_end) = self.intervals.get(&end) {
            merged_end = next_end;
            self.intervals.remove(&end);
        }
        self.intervals.insert(merged_start, merged_end);
    }

    fn is_complete(&self, view_bytes: usize) -> bool {
        if view_bytes == 0 {
            return self.intervals.is_empty();
        }
        self.intervals.len() == 1
            && self
                .intervals
                .get(&0)
                .copied()
                .is_some_and(|end| end == view_bytes)
    }

    fn covered_bytes(&self) -> usize {
        self.intervals.iter().map(|(&s, &e)| e - s).sum()
    }
}

/// Real device arena sink uploading bounded chunks directly into preplanned
/// [`DeviceWeightArena`] views with zero extra resident copies.
///
/// Tracks exact non-overlapping byte intervals per view, rejecting overlapping writes
/// immediately on upload and requiring complete `[0..view_bytes)` coverage on finalization.
pub struct DeviceWeightArenaSink<'a> {
    device: Device<'a>,
    arena_id: String,
    views: BTreeMap<String, Allocation<'a>>,
    coverage: BTreeMap<String, ViewCoverage>,
}

/// A named arena view whose entire extent has been initialized by the sink.
/// This is a reference to the same backing allocation, with no new device storage.
pub struct StagedView<'a> {
    pub(crate) name: String,
    pub(crate) owner: Allocation<'a>,
}

impl<'a> DeviceWeightArenaSink<'a> {
    pub fn new(device: Device<'a>, arena: &DeviceWeightArena<'a>) -> Result<Self> {
        let mut views = BTreeMap::new();
        for (name, view) in arena.layout().views() {
            let alloc = arena.view(name, view.bytes())?;
            ensure!(
                alloc.device.id == device.id
                    && std::ptr::eq(alloc.device.library, device.library)
                    && alloc.buffer.bytes == view.bytes(),
                "{name}: device arena view mismatch"
            );
            views.insert(name.clone(), alloc);
        }
        Ok(Self {
            device,
            arena_id: arena.layout().id().into(),
            views,
            coverage: BTreeMap::new(),
        })
    }

    pub fn staged_view(&self, arena: &DeviceWeightArena<'a>, name: &str) -> Result<StagedView<'a>> {
        let source = self.views.get(name).with_context(|| format!("missing staged view {name}"))?;
        let bytes = source.buffer.bytes;
        ensure!(bytes > 0 && self.coverage.get(name).is_some_and(|c| c.is_complete(bytes)),
            "{name}: incomplete FITQ device view");
        let owner = arena.view(name, bytes)?;
        ensure!(owner.buffer.ptr == source.buffer.ptr && owner.device.id == self.device.id
            && std::ptr::eq(owner.device.library, self.device.library), "{name}: wrong FITQ arena");
        Ok(StagedView { name: name.into(), owner })
    }

    fn slice_view(&self, view_name: &str, offset: usize, len: usize) -> Result<CuteafdDeviceBuffer> {
        let alloc = self
            .views
            .get(view_name)
            .with_context(|| format!("{} lacks view {view_name}", self.arena_id))?;
        let end = offset
            .checked_add(len)
            .context("FITQ 2.0 device view offset overflow")?;
        ensure!(
            end <= alloc.buffer.bytes,
            "{view_name}: upload [{offset}..{end}) exceeds view length {}",
            alloc.buffer.bytes
        );
        Ok(CuteafdDeviceBuffer {
            // SAFETY: `[offset..end)` is verified within the live arena view allocation.
            ptr: unsafe { alloc.buffer.ptr.cast::<u8>().add(offset) }.cast(),
            bytes: len,
            ..alloc.buffer
        })
    }

    /// Run a synchronous transform directly into two complete arena views.
    /// Publish coverage only after both writes succeed.
    pub fn transform_pair(
        &mut self,
        first: &(String, usize),
        second: &(String, usize),
        write: impl FnOnce(CuteafdDeviceBuffer, CuteafdDeviceBuffer) -> Result<()>,
    ) -> Result<()> {
        ensure!(first.0 != second.0, "FITQ transform destinations alias");
        let destination = |(name, bytes): &(String, usize)| -> Result<_> {
            let view = self.views.get(name).with_context(|| format!("missing {name}"))?;
            ensure!(view.buffer.bytes == *bytes && !self.coverage.contains_key(name),
                "{name}: FITQ transform requires a fresh whole view");
            Ok(view.buffer)
        };
        write(destination(first)?, destination(second)?)?;
        for (name, bytes) in [first, second] {
            self.coverage.entry(name.clone()).or_default().record(0, *bytes);
        }
        Ok(())
    }

    /// Verify complete non-overlapping coverage of every **retained** view and
    /// return those immutable views. A filtered sink cannot certify the rest
    /// of a combined arena. Its caller must fill and check the excluded views
    /// before publishing the weight set.
    pub fn into_allocations(self) -> Result<BTreeMap<String, Allocation<'a>>> {
        for (name, alloc) in &self.views {
            let bytes = alloc.buffer.bytes;
            let cov = self.coverage.get(name);
            let complete = cov.is_some_and(|c| c.is_complete(bytes))
                || (bytes == 0 && cov.is_none());
            ensure!(
                complete,
                "{name}: incomplete FITQ 2.0 device upload ({} of {} bytes covered)",
                cov.map_or(0, ViewCoverage::covered_bytes),
                bytes
            );
        }
        Ok(self.views)
    }
}

impl Fitq2ArenaSink for DeviceWeightArenaSink<'_> {
    fn write_view(&mut self, view_name: &str, offset: usize, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let dst = self.slice_view(view_name, offset, bytes.len())?;
        let view_bytes = self.views[view_name].buffer.bytes;
        let end = self
            .coverage
            .entry(view_name.to_owned())
            .or_default()
            .check(view_name, view_bytes, offset, bytes.len())?;
        self.device
            .run(|| self.device.library.copy_h2d(dst, bytes))?;
        self.coverage
            .entry(view_name.to_owned())
            .or_default()
            .record(offset, end);
        Ok(())
    }

    fn zero_view(&mut self, view_name: &str, offset: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let view_bytes = self
            .views
            .get(view_name)
            .with_context(|| format!("{} lacks view {view_name}", self.arena_id))?
            .buffer
            .bytes;
        self.coverage
            .entry(view_name.to_owned())
            .or_default()
            .check(view_name, view_bytes, offset, len)?;
        let zeros = vec![0u8; len.min(64 << 10)];
        let mut at = 0usize;
        while at < len {
            let take = (len - at).min(zeros.len());
            self.write_view(view_name, offset + at, &zeros[..take])?;
            at += take;
        }
        Ok(())
    }
}

/// Bounded reusable host scratch shared across a FITQ 2.0 staging pass.
///
/// Tracks the peak combined transient byte capacity (including any live
/// [`SignUnpackCache`] entries recorded via [`Self::record_live`]) and releases
/// all memory on [`Self::release`] or drop.
#[derive(Debug, Default)]
pub struct Fitq2StagingScratch {
    read_buf: Vec<u8>,
    work_buf: Vec<u8>,
    peak_bytes: usize,
}

impl Fitq2StagingScratch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Real live allocated heap byte capacity across this scratch's buffers.
    pub fn live_capacity_bytes(&self) -> usize {
        self.read_buf.capacity() + self.work_buf.capacity()
    }

    fn resize_exact(buf: &mut Vec<u8>, len: usize) {
        if buf.capacity() < len {
            buf.clear();
            buf.reserve_exact(len);
        }
        buf.resize(len, 0);
    }

    /// Update `peak_bytes` using this scratch's live capacity plus any live external
    /// transient byte capacity (such as [`SignUnpackCache::live_capacity_bytes`]).
    pub fn record_live(&mut self, external_live_bytes: usize) {
        let live = self.live_capacity_bytes().saturating_add(external_live_bytes);
        self.peak_bytes = self.peak_bytes.max(live);
    }

    fn buffers_with_cache(
        &mut self,
        read_len: usize,
        work_len: usize,
        sign_cache: &SignUnpackCache,
    ) -> (&mut [u8], &mut [u8]) {
        Self::resize_exact(&mut self.read_buf, read_len);
        Self::resize_exact(&mut self.work_buf, work_len);
        self.record_live(sign_cache.live_capacity_bytes());
        (&mut self.read_buf[..read_len], &mut self.work_buf[..work_len])
    }

    fn buffers(&mut self, read_len: usize, work_len: usize) -> (&mut [u8], &mut [u8]) {
        Self::resize_exact(&mut self.read_buf, read_len);
        Self::resize_exact(&mut self.work_buf, work_len);
        self.record_live(0);
        (&mut self.read_buf[..read_len], &mut self.work_buf[..work_len])
    }

    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    pub fn release(&mut self) {
        self.read_buf.clear();
        self.read_buf.shrink_to_fit();
        self.work_buf.clear();
        self.work_buf.shrink_to_fit();
    }
}

fn checked_part_offset(part: &PhysicalPart, rel_offset: u64, len: usize) -> Result<u64> {
    let end = rel_offset
        .checked_add(len as u64)
        .context("FITQ 2.0 source read offset overflow")?;
    ensure!(
        end <= part.byte_length,
        "{}: read [{rel_offset}..{end}) exceeds part length {}",
        part.tensor_name,
        part.byte_length
    );
    part.byte_offset.checked_add(end).context("FITQ 2.0 absolute read end overflow")?;
    part.byte_offset.checked_add(rel_offset).context("FITQ 2.0 absolute read offset overflow")
}

/// Bounded reads of an admitted manifest part. Implementations must fill the
/// requested range exactly or fail without trying another source. On I/O failure
/// `dst` may be partially modified and must be discarded.
pub trait Fitq2PartReader {
    fn read_exact_at(&mut self, part: &PhysicalPart, rel_offset: u64, dst: &mut [u8]) -> Result<()>;
}

/// Physical-part shard reader for FITQ 2.0 snapshots (never matches HF suffixes).
pub struct Fitq2SourceReader {
    snapshot: PathBuf,
    files: BTreeMap<String, File>,
}

impl Fitq2SourceReader {
    pub fn new(snapshot: impl Into<PathBuf>) -> Self {
        Self {
            snapshot: snapshot.into(),
            files: BTreeMap::new(),
        }
    }

    pub fn read_exact_at(
        &mut self,
        part: &PhysicalPart,
        rel_offset: u64,
        dst: &mut [u8],
    ) -> Result<()> {
        let offset = checked_part_offset(part, rel_offset, dst.len())?;
        if !self.files.contains_key(&part.shard) {
            let path = self.snapshot.join(&part.shard);
            let file = File::open(&path)
                .with_context(|| format!("opening FITQ 2.0 shard {}", path.display()))?;
            self.files.insert(part.shard.clone(), file);
        }
        let file = self.files.get_mut(&part.shard).expect("inserted shard");
        file.seek(SeekFrom::Start(offset))
            .with_context(|| format!("seeking {} in {}", part.tensor_name, part.shard))?;
        file.read_exact(dst)
            .with_context(|| format!("reading {} from {}", part.tensor_name, part.shard))?;
        Ok(())
    }

    pub fn read_whole(&mut self, part: &PhysicalPart) -> Result<Vec<u8>> {
        let len = usize::try_from(part.byte_length).context("FITQ 2.0 part size overflow")?;
        let mut buf = vec![0u8; len];
        self.read_exact_at(part, 0, &mut buf)?;
        Ok(buf)
    }
}

impl Fitq2PartReader for Fitq2SourceReader {
    fn read_exact_at(&mut self, part: &PhysicalPart, rel_offset: u64, dst: &mut [u8]) -> Result<()> {
        Fitq2SourceReader::read_exact_at(self, part, rel_offset, dst)
    }
}

/// Stream one dense FITQ 2.0 projection into `sink` using only bounded transient buffers.
///
/// - Shared `sign_in` records are unpacked once per logical record identity via `sign_cache`.
/// - `fq6` tiles apply [`FITQ2_FQ6_STAGED_ORDER`] once; planar dense codes stay planar;
///   `plain8` row-major bytes re-tile directly into Option-C lane order.
/// - FP32 `s_row` appends directly after the tiles (values not scanned; negative allowed).
pub fn stage_dense_projection(
    reader: &mut impl Fitq2PartReader,
    plan: &DenseProjectionStaging,
    sign_cache: &mut SignUnpackCache,
    sink: &mut dyn Fitq2ArenaSink,
    scratch: &mut Fitq2StagingScratch,
) -> Result<()> {
    stage_dense_projection_inner(reader, plan, sign_cache, None, sink, scratch)
}

fn stage_dense_projection_inner(
    reader: &mut impl Fitq2PartReader,
    plan: &DenseProjectionStaging,
    sign_cache: &mut SignUnpackCache,
    mut remaining_sign_uses: Option<&mut BTreeMap<&str, usize>>,
    sink: &mut dyn Fitq2ArenaSink,
    scratch: &mut Fitq2StagingScratch,
) -> Result<()> {
    // 1. Input signs (`{stem}.suh`) — deduplicated by logical `sign_in` record identity.
    {
        let suh_slice = if sign_cache.contains(&plan.sign_in_record) {
            sign_cache.get_or_unpack_range(
                &plan.sign_in_record,
                plan.global_shape[1],
                plan.input_range.clone(),
                || -> Result<&[u8]> { unreachable!("sign record present in cache") },
            )?
        } else {
            let in_bits_len = usize::try_from(plan.in_signs_part.byte_length)?;
            let (read_buf, _) = scratch.buffers_with_cache(in_bits_len, 0, sign_cache);
            reader.read_exact_at(&plan.in_signs_part, 0, read_buf)?;
            let bits: &[u8] = &*read_buf;
            sign_cache.get_or_unpack_range(
                &plan.sign_in_record,
                plan.global_shape[1],
                plan.input_range.clone(),
                || Ok(bits),
            )?
        };
        ensure!(
            suh_slice.len() == plan.input_signs_bytes,
            "{}: unpacked suh byte mismatch",
            plan.stem
        );
        sink.write_view(&format!("{}.suh", plan.stem), 0, suh_slice)?;
    }
    scratch.record_live(sign_cache.live_capacity_bytes());
    if let Some(remaining) = remaining_sign_uses.as_deref_mut() {
        let rem = remaining
            .get_mut(plan.sign_in_record.as_str())
            .with_context(|| format!("{}: missing precomputed sign_in count", plan.stem))?;
        *rem -= 1;
        if *rem == 0 {
            sign_cache.evict(&plan.sign_in_record);
            scratch.record_live(sign_cache.live_capacity_bytes());
        }
    }

    // 2. Output signs (`{stem}.svh`) — validate full bitset, unpack only selected bands.
    let out_bits_len = usize::try_from(plan.out_signs_part.byte_length)?;
    let (read_buf, work_buf) =
        scratch.buffers_with_cache(out_bits_len, plan.output_signs_bytes, sign_cache);
    reader.read_exact_at(&plan.out_signs_part, 0, read_buf)?;
    let mut svh_cursor = 0usize;
    for band in &plan.output_bands {
        let band_bytes = band.len() * 2;
        unpack_signs_f16_range_into(
            read_buf,
            plan.global_shape[0],
            band.clone(),
            &mut work_buf[svh_cursor..svh_cursor + band_bytes],
        )?;
        svh_cursor += band_bytes;
    }
    ensure!(svh_cursor == plan.output_signs_bytes);
    sink.write_view(&format!("{}.svh", plan.stem), 0, work_buf)?;

    // 3. Weight tiles (`{stem}.trellis` prefix) — streamed block-by-block.
    let trellis_view = format!("{}.trellis", plan.stem);
    let mut band_dst_offset = 0usize;
    match plan.tile_transform {
        DenseTileTransform::Planar
        | DenseTileTransform::Fq4StagedOrder
        | DenseTileTransform::Fq6StagedOrder => {
            let n_tiles_global = plan.global_shape[0] / 16;
            let k_tile_start = plan.input_range.start / 16;
            let local_k_tiles = plan.local_shape[1] / 16;
            let tbytes = plan.tile_bytes;
            let eight_tiles = 8 * tbytes;

            for band in &plan.output_bands {
                let band_n_blocks = band.len() / 128;
                let band_nt0 = band.start / 16;
                match plan.side {
                    TrellisSide::Output => {
                        let (read_buf, work_buf) =
                            scratch.buffers_with_cache(eight_tiles, eight_tiles, sign_cache);
                        for nb in 0..band_n_blocks {
                            for kt in 0..local_k_tiles {
                                let src_off = ((k_tile_start + kt) * n_tiles_global
                                    + band_nt0
                                    + nb * 8) as u64
                                    * tbytes as u64;
                                reader.read_exact_at(&plan.weights_part, src_off, read_buf)?;
                                for ni in 0..8 {
                                    let off = ni * tbytes;
                                    stage_tile_words_into(
                                        plan.marker,
                                        &read_buf[off..off + tbytes],
                                        &mut work_buf[off..off + tbytes],
                                    )?;
                                }
                                let dst_off =
                                    band_dst_offset + (nb * local_k_tiles + kt) * eight_tiles;
                                sink.write_view(&trellis_view, dst_off, work_buf)?;
                            }
                        }
                    }
                    TrellisSide::Input => {
                        let block_bytes = 64 * tbytes;
                        let (read_buf, work_buf) =
                            scratch.buffers_with_cache(eight_tiles, block_bytes, sign_cache);
                        for kb in 0..local_k_tiles / 8 {
                            for nb in 0..band_n_blocks {
                                for ki in 0..8 {
                                    let src_off = ((k_tile_start + kb * 8 + ki) * n_tiles_global
                                        + band_nt0
                                        + nb * 8) as u64
                                        * tbytes as u64;
                                    reader.read_exact_at(&plan.weights_part, src_off, read_buf)?;
                                    let row_dst = ki * eight_tiles;
                                    for ni in 0..8 {
                                        let off = ni * tbytes;
                                        stage_tile_words_into(
                                            plan.marker,
                                            &read_buf[off..off + tbytes],
                                            &mut work_buf[row_dst + off..row_dst + off + tbytes],
                                        )?;
                                    }
                                }
                                let dst_off =
                                    band_dst_offset + (kb * band_n_blocks + nb) * block_bytes;
                                sink.write_view(&trellis_view, dst_off, work_buf)?;
                            }
                        }
                    }
                }
                band_dst_offset += (band.len() / 16) * local_k_tiles * tbytes;
            }
        }
        DenseTileTransform::Plain8LaneOrder => {
            let global_k = plan.global_shape[1];
            let k0 = plan.input_range.start;
            let local_k = plan.local_shape[1];
            let local_k_tiles = local_k / 16;

            for band in &plan.output_bands {
                let band_n_blocks = band.len() / 128;
                match plan.side {
                    TrellisSide::Output => {
                        let strip_read = 16 * local_k;
                        let block_out = 128 * local_k;
                        let (read_buf, work_buf) =
                            scratch.buffers_with_cache(strip_read, block_out, sign_cache);
                        for nb in 0..band_n_blocks {
                            for ni in 0..8 {
                                let row_base = band.start + nb * 128 + ni * 16;
                                if local_k == global_k {
                                    let src_off = (row_base * global_k) as u64;
                                    reader.read_exact_at(&plan.weights_part, src_off, read_buf)?;
                                } else {
                                    for r in 0..16 {
                                        let src_off = ((row_base + r) * global_k + k0) as u64;
                                        reader.read_exact_at(
                                            &plan.weights_part,
                                            src_off,
                                            &mut read_buf[r * local_k..(r + 1) * local_k],
                                        )?;
                                    }
                                }
                                for kt in 0..local_k_tiles {
                                    let dst_off = (kt * 8 + ni) * FITQ2_PLAIN8_TILE_BYTES;
                                    retile_plain8_tile_from_rows(
                                        read_buf,
                                        local_k,
                                        0,
                                        kt * 16,
                                        &mut work_buf
                                            [dst_off..dst_off + FITQ2_PLAIN8_TILE_BYTES],
                                    )?;
                                }
                            }
                            let dst_off = band_dst_offset + nb * block_out;
                            sink.write_view(&trellis_view, dst_off, work_buf)?;
                        }
                    }
                    TrellisSide::Input => {
                        let strip_read = 16 * 128;
                        let block_out = 64 * FITQ2_PLAIN8_TILE_BYTES;
                        let (read_buf, work_buf) =
                            scratch.buffers_with_cache(strip_read, block_out, sign_cache);
                        for kb in 0..local_k_tiles / 8 {
                            let col_base = k0 + kb * 128;
                            for nb in 0..band_n_blocks {
                                for ni in 0..8 {
                                    let row_base = band.start + nb * 128 + ni * 16;
                                    for r in 0..16 {
                                        let src_off = ((row_base + r) * global_k + col_base) as u64;
                                        reader.read_exact_at(
                                            &plan.weights_part,
                                            src_off,
                                            &mut read_buf[r * 128..(r + 1) * 128],
                                        )?;
                                    }
                                    for ki in 0..8 {
                                        let dst_off = (ki * 8 + ni) * FITQ2_PLAIN8_TILE_BYTES;
                                        retile_plain8_tile_from_rows(
                                            read_buf,
                                            128,
                                            0,
                                            ki * 16,
                                            &mut work_buf
                                                [dst_off..dst_off + FITQ2_PLAIN8_TILE_BYTES],
                                        )?;
                                    }
                                }
                                let dst_off =
                                    band_dst_offset + (kb * band_n_blocks + nb) * block_out;
                                sink.write_view(&trellis_view, dst_off, work_buf)?;
                            }
                        }
                    }
                }
                band_dst_offset += band.len() * local_k;
            }
        }
    }
    ensure!(
        band_dst_offset == plan.tiles_bytes,
        "{}: staged dense tile extent mismatch ({band_dst_offset} vs {})",
        plan.stem,
        plan.tiles_bytes
    );

    // 4. Tail FP32 `s_row` (appended after tiles; values not scanned, negative allowed per R8).
    let mut srow_dst = plan.tiles_bytes;
    for band in &plan.output_bands {
        let band_bytes = band.len() * 4;
        let (read_buf, _) = scratch.buffers_with_cache(band_bytes, 0, sign_cache);
        reader.read_exact_at(&plan.s_row_part, (band.start * 4) as u64, read_buf)?;
        sink.write_view(&trellis_view, srow_dst, read_buf)?;
        srow_dst += band_bytes;
    }
    ensure!(srow_dst == plan.payload_bytes);
    Ok(())
}

/// Stream a batch of dense FITQ 2.0 projections sharing one transient [`SignUnpackCache`]
/// and one bounded [`Fitq2StagingScratch`]. Each `sign_in` record is evicted immediately
/// after its last planned use, and `peak_transient_bytes` accounts for combined live
/// scratch + sign-cache heap capacities.
pub fn stage_dense_projections(
    snapshot: &Path,
    plans: &[DenseProjectionStaging],
    sink: &mut dyn Fitq2ArenaSink,
) -> Result<StagingStats> {
    let mut reader = Fitq2SourceReader::new(snapshot);
    stage_dense_projections_from(&mut reader, plans, sink)
}

pub fn stage_dense_projections_from(
    reader: &mut impl Fitq2PartReader,
    plans: &[DenseProjectionStaging],
    sink: &mut dyn Fitq2ArenaSink,
) -> Result<StagingStats> {
    let mut sign_cache = SignUnpackCache::new();
    let mut scratch = Fitq2StagingScratch::new();
    let mut remaining_sign_uses = BTreeMap::<&str, usize>::new();
    for plan in plans {
        *remaining_sign_uses
            .entry(plan.sign_in_record.as_str())
            .or_default() += 1;
    }
    for plan in plans {
        stage_dense_projection_inner(
            reader,
            plan,
            &mut sign_cache,
            Some(&mut remaining_sign_uses),
            sink,
            &mut scratch,
        )?;
    }
    ensure!(
        sign_cache.cached_records() == 0 && sign_cache.live_capacity_bytes() == 0,
        "dense staging left {} unreleased sign cache entries",
        sign_cache.cached_records()
    );
    let stats = StagingStats {
        unique_sign_unpacks: sign_cache.unique_unpacks(),
        sign_cache_hits: sign_cache.cache_hits(),
        peak_transient_bytes: scratch.peak_bytes(),
    };
    sign_cache.clear();
    scratch.release();
    Ok(stats)
}

/// Stage dense FITQ 2.0 projections straight into a preplanned [`DeviceWeightArena`] and
/// return typed [`CoreWeights`] handles with zero retained staging copies.
pub fn stage_dense_projections_to_device_arena<'a>(
    device: Device<'a>,
    snapshot: &Path,
    arena: &DeviceWeightArena<'a>,
    plans: &[DenseProjectionStaging],
) -> Result<(BTreeMap<String, CoreWeights<'a>>, StagingStats)> {
    let mut sink = DeviceWeightArenaSink::new(device, arena)?;
    let stats = stage_dense_projections(snapshot, plans, &mut sink)?;
    let mut allocations = sink.into_allocations()?;
    let out = take_dense_weights(plans, &mut allocations)?;
    ensure!(allocations.is_empty(), "unexpected FITQ dense arena views");
    Ok((out, stats))
}

/// Stage only the named trellis views of an arena whose remaining operands
/// are populated by the family's exact-tensor packer. All selected views must
/// be fully covered, just as for a standalone dense arena.
pub fn stage_dense_in_combined_arena<'a>(
    device: Device<'a>,
    snapshot: &Path,
    arena: &DeviceWeightArena<'a>,
    plans: &[DenseProjectionStaging],
) -> Result<(BTreeMap<String, CoreWeights<'a>>, StagingStats)> {
    let mut sink = DeviceWeightArenaSink::new(device, arena)?;
    let names = plans.iter().flat_map(DenseProjectionStaging::arena_regions)
        .map(|(name, _)| name).collect::<std::collections::BTreeSet<_>>();
    sink.views.retain(|name, _| names.contains(name));
    ensure!(sink.views.len() == names.len(), "missing combined FITQ dense views");
    let stats = stage_dense_projections(snapshot, plans, &mut sink)?;
    let mut allocations = sink.into_allocations()?;
    Ok((take_dense_weights(plans, &mut allocations)?, stats))
}

/// Consume just the trellis views after a combined dense and exact staging pass.
pub fn take_dense_weights<'a>(
    plans: &[DenseProjectionStaging],
    allocations: &mut BTreeMap<String, Allocation<'a>>,
) -> Result<BTreeMap<String, CoreWeights<'a>>> {
    let mut out = BTreeMap::new();
    for plan in plans {
        let payload = allocations
            .remove(&format!("{}.trellis", plan.stem))
            .with_context(|| format!("{}: missing staged trellis allocation", plan.stem))?;
        let suh = allocations
            .remove(&format!("{}.suh", plan.stem))
            .with_context(|| format!("{}: missing staged suh allocation", plan.stem))?;
        let svh = allocations
            .remove(&format!("{}.svh", plan.stem))
            .with_context(|| format!("{}: missing staged svh allocation", plan.stem))?;
        ensure!(
            payload.buffer.bytes == plan.payload_bytes
                && suh.buffer.bytes == plan.input_signs_bytes
                && svh.buffer.bytes == plan.output_signs_bytes,
            "{}: staged dense allocation sizes differ from plan",
            plan.stem
        );
        out.insert(
            plan.stem.clone(),
            CoreWeights {
                payload,
                suh,
                svh,
                shape: plan.local_shape,
                side: plan.side,
                bits: plan.marker as usize,
                codebook: cuteafd_loader_io::Exl3Codebook::FitqF32,
            },
        );
    }
    Ok(out)
}

/// Diagnostic summary returned after a staging pass (zero resident data retained).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingStats {
    pub unique_sign_unpacks: usize,
    pub sign_cache_hits: usize,
    pub peak_transient_bytes: usize,
}

fn words_to_le_bytes(words: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Keep executor metadata and staged descriptor and scale bytes in sync.
pub(crate) fn routed_initial_words(
    plan: &RoutedLayerStaging,
    mut emit: impl FnMut(&str, &[i32]) -> Result<()>,
) -> Result<()> {
    emit("descriptor_map", &plan.descriptor_map)?;
    emit("global_to_combined", &plan.global_to_combined)?;
    emit("dummy_scales", &plan.dummy_scales)?;
    emit("unit_scales", &plan.unit_scales)?;
    for tier in &plan.tiers {
        if tier.srow_header_bytes > 0 {
            let factor = tier
                .srow_fixed_factor_bits
                .context("Q-tier missing canonical fixed factor")?;
            let mut header = vec![0i32; tier.srow_header_bytes / 4];
            *header.last_mut().context("empty Q-tier header")? = factor as i32;
            emit(&format!("tier{}_w13_srow", tier.tier_index), &header)?;
            emit(&format!("tier{}_w2_srow", tier.tier_index), &header)?;
        }
    }
    Ok(())
}

fn read_routed_tiles<'a>(
    reader: &mut impl Fitq2PartReader,
    proj: &RoutedProjectionSource,
    scratch: &'a mut Fitq2StagingScratch,
    sign_cache: &SignUnpackCache,
) -> Result<&'a [u8]> {
    let n_tiles_global = proj.global_shape[0] / 16;
    let local_k_tiles = proj.k_tile_range.len();
    let tbytes = proj.tile_bytes;
    let row_bytes = proj.n_tile_range.len().checked_mul(tbytes)
        .context("FITQ 2.0 routed row size overflow")?;
    ensure!(
        row_bytes > 0 && local_k_tiles > 0 && proj.n_tile_range.end <= n_tiles_global
            && row_bytes.checked_mul(local_k_tiles) == Some(proj.tiles_bytes),
        "{}: invalid routed tile extent", proj.record_name
    );
    let src_offset = |kt: usize| -> Result<u64> {
        let offset = kt.checked_mul(n_tiles_global)
            .and_then(|v| v.checked_add(proj.n_tile_range.start))
            .and_then(|v| v.checked_mul(tbytes))
            .context("FITQ 2.0 routed tile offset overflow")?;
        Ok(u64::try_from(offset)?)
    };

    // Only full N rows are adjacent on disk. A TP K slice can start mid-part.
    // Input-major storage doubles as the read destination. Keep the same admitted
    // row scratch for word permutations and for the N64-major scatter.
    let (read_buf, work_buf) =
        scratch.buffers_with_cache(row_bytes, proj.tiles_bytes, sign_cache);
    match proj.tile_order {
        ExpertTileOrder::InputMajor => {
            let transform = tile_word_transform(proj.marker)
                .context("unsupported FITQ 2.0 routed marker")?;
            ensure!(fitq2_marker_tile_bytes(proj.marker) == Some(tbytes),
                "{}: invalid routed tile width", proj.record_name);
            let contiguous = proj.n_tile_range == (0..n_tiles_global);
            if contiguous {
                reader.read_exact_at(&proj.weights_part, src_offset(proj.k_tile_range.start)?, work_buf)?;
            }
            for (kt, row) in proj.k_tile_range.clone().zip(work_buf.chunks_exact_mut(row_bytes)) {
                if transform == TileWordTransform::Planar {
                    if !contiguous {
                        reader.read_exact_at(&proj.weights_part, src_offset(kt)?, row)?;
                    }
                    continue;
                }
                if contiguous {
                    read_buf.copy_from_slice(row);
                } else {
                    reader.read_exact_at(&proj.weights_part, src_offset(kt)?, read_buf)?;
                }
                for (src, dst) in read_buf.chunks_exact(tbytes).zip(row.chunks_exact_mut(tbytes)) {
                    stage_tile_words_into(proj.marker, src, dst)?;
                }
            }
        }
        ExpertTileOrder::N64Major => {
            for (kt_local, kt_global) in proj.k_tile_range.clone().enumerate() {
                reader.read_exact_at(&proj.weights_part, src_offset(kt_global)?, read_buf)?;
                restage_expert_k16_row_n64_major_into(
                    read_buf,
                    kt_local,
                    local_k_tiles,
                    proj.local_shape[0],
                    tbytes,
                    proj.word_transform.to_io(),
                    work_buf,
                )?;
            }
        }
    }
    Ok(work_buf)
}

/// Stream one routed FITQ 2.0 MoE layer into `sink` using only a bounded per-expert
/// transient buffer (never holding a full layer or tier in host memory).
///
/// - Single authoritative owner of `fq6` planar -> [`FITQ2_FQ6_STAGED_ORDER`] for routed
///   `fq6` experts (both all-`fq6` layers and `fq6` tiers inside mixed-tier layers).
/// - Optionally fuses N64-major byte permutation (`ExpertTileOrder::N64Major`) in the same
///   single pass with zero extra resident bytes.
pub fn stage_routed_layer(
    snapshot: &Path,
    plan: &RoutedLayerStaging,
    sink: &mut dyn Fitq2ArenaSink,
) -> Result<StagingStats> {
    let mut reader = Fitq2SourceReader::new(snapshot);
    stage_routed_layer_from(&mut reader, plan, sink)
}

pub fn stage_routed_layer_from(
    reader: &mut impl Fitq2PartReader,
    plan: &RoutedLayerStaging,
    sink: &mut dyn Fitq2ArenaSink,
) -> Result<StagingStats> {
    plan.verify_accounting()?;
    let mut sign_cache = SignUnpackCache::new();
    let mut scratch = Fitq2StagingScratch::new();

    routed_initial_words(plan, |name, words| {
        sink.write_view(name, 0, &words_to_le_bytes(words))
    })?;

    // Initialize empty-tier guards following any Q-tier headers.
    for tier in &plan.tiers {
        let w13_name = format!("tier{}_w13", tier.tier_index);
        let w2_name = format!("tier{}_w2", tier.tier_index);
        let w13_srow_name = format!("tier{}_w13_srow", tier.tier_index);
        let w2_srow_name = format!("tier{}_w2_srow", tier.tier_index);

        if tier.w13_logical_bytes == 0 {
            sink.zero_view(&w13_name, 0, tier.w13_arena_bytes)?;
        }
        if tier.w2_logical_bytes == 0 {
            sink.zero_view(&w2_name, 0, tier.w2_arena_bytes)?;
        }
        for (srow_name, logical_bytes, arena_bytes) in [
            (&w13_srow_name, tier.w13_srow_logical_bytes, tier.w13_srow_arena_bytes),
            (&w2_srow_name, tier.w2_srow_logical_bytes, tier.w2_srow_arena_bytes),
        ] {
            if logical_bytes == tier.srow_header_bytes {
                // Empty tier row-scale guard bytes immediately following the header.
                let guard = arena_bytes - tier.srow_header_bytes;
                sink.zero_view(srow_name, tier.srow_header_bytes, guard)?;
            }
        }
    }

    // 3. Stream each expert projection through ONE bounded per-projection transient buffer,
    //    evicting every `sign_in` record immediately after its last planned use.
    let mut remaining_sign_uses = BTreeMap::<&str, usize>::new();
    for proj in &plan.projections {
        *remaining_sign_uses
            .entry(proj.sign_in_record.as_str())
            .or_default() += 1;
    }
    for proj in &plan.projections {
        // 3a. Weight tiles, including word permutations and optional N64-major restaging.
        let work_buf = read_routed_tiles(reader, proj, &mut scratch, &sign_cache)?;
        sink.write_view(&proj.tiles_buffer, proj.tiles_offset, work_buf)?;

        // 3b. FP32 row scales (`s_row`, values not scanned; negative allowed per R8).
        let (read_buf, _) = scratch.buffers_with_cache(proj.row_scales_bytes, 0, &sign_cache);
        reader.read_exact_at(
            &proj.s_row_part,
            (proj.s_row_range.start * 4) as u64,
            read_buf,
        )?;
        sink.write_view(&proj.srow_buffer, proj.srow_offset, read_buf)?;

        // 3c. Input signs — identity-deduplicated by `sign_in` record key and evicted on last use.
        {
            let in_slice = if sign_cache.contains(&proj.sign_in_record) {
                sign_cache.get_or_unpack_range(
                    &proj.sign_in_record,
                    proj.global_shape[1],
                    proj.in_sign_range.clone(),
                    || -> Result<&[u8]> { unreachable!("sign record present in cache") },
                )?
            } else {
                let in_bits_len = usize::try_from(proj.in_signs_part.byte_length)?;
                let (read_buf, _) = scratch.buffers_with_cache(in_bits_len, 0, &sign_cache);
                reader.read_exact_at(&proj.in_signs_part, 0, read_buf)?;
                let bits: &[u8] = &*read_buf;
                sign_cache.get_or_unpack_range(
                    &proj.sign_in_record,
                    proj.global_shape[1],
                    proj.in_sign_range.clone(),
                    || Ok(bits),
                )?
            };
            ensure!(in_slice.len() == proj.input_signs_bytes);
            for (buf_name, offset) in &proj.in_signs_destinations {
                sink.write_view(buf_name, *offset, in_slice)?;
            }
        }
        scratch.record_live(sign_cache.live_capacity_bytes());
        let rem = remaining_sign_uses
            .get_mut(proj.sign_in_record.as_str())
            .with_context(|| format!("{}: missing precomputed sign_in count", proj.record_name))?;
        *rem -= 1;
        if *rem == 0 {
            sign_cache.evict(&proj.sign_in_record);
            scratch.record_live(sign_cache.live_capacity_bytes());
        }

        // 3d. Output signs — validate full bitset, unpack selected slice.
        let out_bits_len = usize::try_from(proj.out_signs_part.byte_length)?;
        let (read_buf, work_buf) =
            scratch.buffers_with_cache(out_bits_len, proj.output_signs_bytes, &sign_cache);
        reader.read_exact_at(&proj.out_signs_part, 0, read_buf)?;
        unpack_signs_f16_range_into(
            read_buf,
            proj.global_shape[0],
            proj.out_sign_range.clone(),
            work_buf,
        )?;
        for (buf_name, offset) in &proj.out_signs_destinations {
            sink.write_view(buf_name, *offset, work_buf)?;
        }
    }

    ensure!(
        sign_cache.cached_records() == 0 && sign_cache.live_capacity_bytes() == 0,
        "{}: routed staging left {} unreleased sign cache entries",
        plan.layer_prefix,
        sign_cache.cached_records()
    );
    let stats = StagingStats {
        unique_sign_unpacks: sign_cache.unique_unpacks(),
        sign_cache_hits: sign_cache.cache_hits(),
        peak_transient_bytes: scratch.peak_bytes(),
    };
    sign_cache.clear();
    scratch.release();
    Ok(stats)
}

/// Owned immutable device views for one staged FITQ 2.0 routed MoE layer backed by one arena.
pub struct StagedRoutedLayer<'a> {
    pub layer_prefix: String,
    pub buffers: BTreeMap<String, Allocation<'a>>,
    pub stats: StagingStats,
}

impl<'a> StagedRoutedLayer<'a> {
    pub fn buffer(&self, name: &str) -> Result<CuteafdDeviceBuffer> {
        Ok(self
            .buffers
            .get(name)
            .with_context(|| format!("{}: missing routed buffer {name}", self.layer_prefix))?
            .buffer)
    }
}

/// Stage one routed FITQ 2.0 layer directly into a preplanned [`DeviceWeightArena`].
pub fn stage_routed_layer_to_device_arena<'a>(
    device: Device<'a>,
    snapshot: &Path,
    arena: &DeviceWeightArena<'a>,
    plan: &RoutedLayerStaging,
) -> Result<StagedRoutedLayer<'a>> {
    let mut sink = DeviceWeightArenaSink::new(device, arena)?;
    let stats = stage_routed_layer(snapshot, plan, &mut sink)?;
    let buffers = sink.into_allocations()?;
    Ok(StagedRoutedLayer {
        layer_prefix: plan.layer_prefix.clone(),
        buffers,
        stats,
    })
}

/// Decode `range` of a vocabulary matrix on the host and upload it to `destination`, which holds exactly those rows.
pub fn upload_bf16_rows(device: Device<'_>, rows: &Bf16Rows, range: Range<usize>, destination: CuteafdDeviceBuffer)
    -> Result<()> {
    let row_bytes = rows.shape()[1] * 2;
    ensure!(range.start < range.end && destination.bytes == range.len() * row_bytes && destination.device_id == device.id,
        "BF16 rows {range:?} of {row_bytes} bytes do not fill {} bytes on device {}", destination.bytes, destination.device_id);
    decode_bf16_rows(rows, range, |offset, bytes| {
        let target = crate::shared::prefix::view(destination, offset, bytes.len())?;
        device.run(|| device.library.copy_h2d(target, bytes))
    })
}

/// Decode a whole vocabulary matrix on the host into its arena view.
pub fn stage_bf16_rows(rows: &Bf16Rows, view: &str, sink: &mut dyn Fitq2ArenaSink) -> Result<()> {
    decode_bf16_rows(rows, 0..rows.shape()[0], |offset, bytes| sink.write_view(view, offset, bytes))
}

/// Decode `range` and pass it on in order, each time with its byte offset in the range. Host memory is bounded by one
/// chunk of rows per thread ([`Bf16Rows::host_bytes`]).
fn decode_bf16_rows(rows: &Bf16Rows, range: Range<usize>, mut write: impl FnMut(usize, &[u8]) -> Result<()>) -> Result<()> {
    let row_bytes = rows.shape()[1] * 2;
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(DECODE_THREADS);
    let mut host = vec![0u8; range.len().min(threads * DECODE_ROWS) * row_bytes];
    let mut start = range.start;
    while start < range.end {
        let count = (range.end - start).min(threads * DECODE_ROWS);
        let host = &mut host[..count * row_bytes];
        std::thread::scope(|scope| {
            let decoders: Vec<_> = host.chunks_mut(DECODE_ROWS * row_bytes).enumerate().map(|(index, out)| {
                let first = start + index * DECODE_ROWS;
                scope.spawn(move || rows.read_into(first..first + out.len() / row_bytes, out))
            }).collect();
            decoders.into_iter().try_for_each(|decoder|
                decoder.join().map_err(|_| anyhow::anyhow!("decoding BF16 rows panicked"))?)
        })?;
        write((start - range.start) * row_bytes, host)?;
        start += count;
    }
    Ok(())
}

/// Stream active `Kind::Exact` tensors zero-transform into their preplanned arena views
/// using a bounded [`EXACT_STREAM_CHUNK_BYTES`] host buffer.
pub fn stage_exact_tensors(
    snapshot: &Path,
    tensors: &[ExactTensorStaging],
    sink: &mut dyn Fitq2ArenaSink,
) -> Result<usize> {
    let mut reader = Fitq2SourceReader::new(snapshot);
    stage_exact_tensors_from(&mut reader, tensors, sink)
}

pub fn stage_exact_tensors_from(
    reader: &mut impl Fitq2PartReader,
    tensors: &[ExactTensorStaging],
    sink: &mut dyn Fitq2ArenaSink,
) -> Result<usize> {
    let mut scratch = Fitq2StagingScratch::new();
    for tensor in tensors {
        let total = usize::try_from(tensor.part.byte_length)?;
        let mut offset = 0usize;
        while offset < total {
            let take = (total - offset).min(EXACT_STREAM_CHUNK_BYTES);
            let (read_buf, _) = scratch.buffers(take, 0);
            reader.read_exact_at(&tensor.part, offset as u64, read_buf)?;
            sink.write_view(&tensor.record_name, offset, read_buf)?;
            offset += take;
        }
    }
    let peak = scratch.peak_bytes();
    scratch.release();
    Ok(peak)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::memory::{Tag, TEST_ARENA};
    use serde_json::json;
    use cuteafd_loader_io::formats::{
        dense_trellis::validate_fitq_input_signs,
        exl3_storage::{fitq_fixed_factor, FITQ_FQ2, FITQ_FQ3, FITQ_Q4K6, FITQ_Q_SROW_HEADER_BYTES},
        fitq2::{
            fixture::{generate_custom_checkpoint, open_package, write_package, FixtureLinearSpec, PartSpec, EVERY_FORM},
            restage_expert_n64_major_into, restage_expert_n64_major_to_input_major_into,
            stage_dense_packed_shard_into, stage_dense_plain8_shard_into, stage_fq4_tiles_into,
            stage_fq6_tiles_into, unpack_signs_f16, unstage_fq4_tiles_into, unstage_fq6_tiles_into,
            FITQ2_FQ6_TILE_BYTES,
        },
    };
    use cuteafd_loader_placement::{
        formats::{
            fitq2::{
                dense_batch_peak_transient_bytes, dense_staging_arena_layout,
                plan_dense_projection, plan_dense_staging, plan_exact_staging, plan_routed_staging,
                resident_accounting, RoutedWordTransform,
            },
            trellis_core::CoreSplit,
        },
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

    struct FixtureReader<'a>(&'a BTreeMap<String, Vec<u8>>);

    impl Fitq2PartReader for FixtureReader<'_> {
        fn read_exact_at(&mut self, part: &PhysicalPart, offset: u64, dst: &mut [u8]) -> Result<()> {
            checked_part_offset(part, offset, dst.len())?;
            let raw = self.0.get(&part.tensor_name).context("missing fixture part")?;
            ensure!(raw.len() as u64 == part.byte_length, "fixture length mismatch");
            let start = usize::try_from(offset)?;
            dst.copy_from_slice(&raw[start..start + dst.len()]);
            Ok(())
        }
    }

    #[test]
    fn routed_input_major_coalesces_only_adjacent_rows() -> Result<()> {
        struct RecordingReader {
            inner: Fitq2SourceReader,
            reads: BTreeMap<String, Vec<(u64, usize)>>,
        }

        impl Fitq2PartReader for RecordingReader {
            fn read_exact_at(&mut self, part: &PhysicalPart, offset: u64, dst: &mut [u8]) -> Result<()> {
                self.reads.entry(part.tensor_name.clone()).or_default().push((offset, dst.len()));
                self.inner.read_exact_at(part, offset, dst)
            }
        }

        // One Hy4-flash-sized expert. TP splits gate/up on N and down on K.
        let dir = tempfile::tempdir()?;
        let signs = [("mlp.in", 1536, 0, 0), ("down.in", 1536, 0, 0)];
        let linears = [
            lin("model.layers.0.mlp.experts.0.gate_proj.weight", 0, "gate", [1536, 1536], "fq2", "mlp.in", 0),
            lin("model.layers.0.mlp.experts.0.up_proj.weight", 0, "up", [1536, 1536], "fq2", "mlp.in", 0),
            lin("model.layers.0.mlp.experts.0.down_proj.weight", 0, "down", [1536, 1536], "fq2", "down.in", 0),
        ];
        let (_, raw) = generate_custom_checkpoint(dir.path(), 1, 1, Some(Some(128)), &signs, &linears, &[]);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        for (world, rank) in [(1, 0), (2, 0), (2, 1)] {
            let plans = plan_routed_staging(&view, world, rank, false, true, ExpertTileOrder::InputMajor)?;
            let plan = &plans["model.layers.0.mlp"];
            let mut reader = RecordingReader {
                inner: Fitq2SourceReader::new(dir.path()),
                reads: BTreeMap::new(),
            };
            let mut sink = HostArenaSink::new(plan.arena_layout("routed")?);
            let stats = stage_routed_layer_from(&mut reader, plan, &mut sink)?;
            sink.verify_complete()?;
            assert_eq!(stats.peak_transient_bytes as u64, plan.transient_expert_staging_bytes);
            for proj in &plan.projections {
                let key = &proj.weights_part.tensor_name;
                let src = &raw[key];
                let dst = &sink.view_bytes(&proj.tiles_buffer)?[proj.tiles_offset..][..proj.tiles_bytes];
                let width = src.len() / 96;
                if world == 1 || proj.kind.is_down() {
                    let start = rank * src.len() / world;
                    assert_eq!(reader.reads[key], [(start as u64, src.len() / world)]);
                    assert_eq!(dst, &src[start..start + src.len() / world]);
                } else {
                    assert_eq!(reader.reads[key].len(), 96);
                    for (kt, row) in dst.chunks_exact(width / 2).enumerate() {
                        let start = kt * width + rank * width / 2;
                        assert_eq!(reader.reads[key][kt], (start as u64, width / 2));
                        assert_eq!(row, &src[start..start + width / 2]);
                    }
                }
            }

            // The last K slice ends at the part boundary. A short part must fail
            // in one call, without falling back to smaller reads.
            if rank == 1 {
                let mut down = plan.projections.iter().find(|p| p.kind.is_down()).unwrap().clone();
                down.weights_part.byte_length -= 1;
                reader.reads.clear();
                let err = read_routed_tiles(&mut reader, &down, &mut Fitq2StagingScratch::new(), &SignUnpackCache::new()).unwrap_err();
                assert!(err.to_string().contains("exceeds part length"));
                assert_eq!(reader.reads[&down.weights_part.tensor_name].len(), 1);
            }
        }
        Ok(())
    }

    #[test]
    fn dense_and_routed_end_to_end_streaming_single_and_sharded_with_double_staging_guard()
    -> Result<()> {
        for shards in [1usize, 2] {
            let dir = tempfile::tempdir()?;
            let d = dir.path();
            let s1 = usize::from(shards == 2);
            let signs = [
                ("L0.in.attn", 256usize, 0i64, 0usize),
                ("L0.in.mlp", 256, 0, 0),
                ("L0.in.e0.down", 256, 0, 0),
                ("L0.in.e1.down", 256, 0, s1),
                ("L1.in.mlp", 256, 1, s1),
                ("L1.in.e0.down", 256, 1, 0),
                ("L2.in.mlp", 256, 2, 0),
                ("L2.in.e0.down", 256, 2, s1),
                ("L2.in.e1.down", 256, 2, 0),
            ];
            let linears = vec![
                // Dense core: fq6 + plain8 + fq4 sharing L0.in.attn!
                lin("model.layers.0.self_attn.q_proj.weight", 0, "q_proj", [256, 256], "fq6", "L0.in.attn", 0),
                lin("model.layers.0.self_attn.k_proj.weight", 0, "k_proj", [128, 256], "plain8", "L0.in.attn", s1),
                lin("model.layers.0.self_attn.v_proj.weight", 0, "v_proj", [256, 256], "fq4", "L0.in.attn", 0),
                // Layer 0 routed: mixed-tier fq4 (expert 0) + fq6 (expert 1), gated
                lin("model.layers.0.mlp.experts.0.gate_proj.weight", 0, "gate", [256, 256], "fq4", "L0.in.mlp", 0),
                lin("model.layers.0.mlp.experts.0.up_proj.weight", 0, "up", [256, 256], "fq4", "L0.in.mlp", 0),
                lin("model.layers.0.mlp.experts.0.down_proj.weight", 0, "down", [256, 256], "fq4", "L0.in.e0.down", s1),
                lin("model.layers.0.mlp.experts.1.gate_proj.weight", 0, "gate", [256, 256], "fq6", "L0.in.mlp", s1),
                lin("model.layers.0.mlp.experts.1.up_proj.weight", 0, "up", [256, 256], "fq6", "L0.in.mlp", s1),
                lin("model.layers.0.mlp.experts.1.down_proj.weight", 0, "down", [256, 256], "fq6", "L0.in.e1.down", 0),
                // Layer 1 routed: single-code all-fq6 fused gate_up + down
                lin("model.layers.1.mlp.experts.0.gate_up_proj.weight", 1, "gate_up", [512, 256], "fq6", "L1.in.mlp", 0),
                lin("model.layers.1.mlp.experts.0.down_proj.weight", 1, "down", [256, 256], "fq6", "L1.in.e0.down", s1),
                // Layer 2 routed: ungated Q-code pair fq2 (expert 0) + fq3 (expert 1)
                lin("model.layers.2.mlp.experts.0.up_proj.weight", 2, "up", [256, 256], "fq2", "L2.in.mlp", 0),
                lin("model.layers.2.mlp.experts.0.down_proj.weight", 2, "down", [256, 256], "fq2", "L2.in.e0.down", s1),
                lin("model.layers.2.mlp.experts.1.up_proj.weight", 2, "up", [256, 256], "fq3", "L2.in.mlp", s1),
                lin("model.layers.2.mlp.experts.1.down_proj.weight", 2, "down", [256, 256], "fq3", "L2.in.e1.down", 0),
            ];
            let exacts = [("model.norm.weight", "BF16", vec![256], -1i64, "norm", s1)];
            let (_root, raw_parts) =
                generate_custom_checkpoint(d, shards, 3, Some(Some(128)), &signs, &linears, &exacts);

            let mut source = FixtureReader(&raw_parts);
            let view = CheckpointView::select(d, CoreView::Original)?;
            let expected = BTreeMap::from([
                ("model.layers.0.self_attn.q_proj.weight".into(), vec![256, 256]),
                ("model.layers.0.self_attn.k_proj.weight".into(), vec![128, 256]),
                ("model.layers.0.self_attn.v_proj.weight".into(), vec![256, 256]),
            ]);

            // ---- A. Dense staging across TP1 & TP2, both Output and Input sides ----
            for ranks in [1usize, 2] {
                for rank in 0..ranks {
                    let plans = plan_dense_staging(&view, &expected, &[4, 6, 8], rank, ranks, |stem| {
                        Some(if stem.ends_with("k_proj") {
                            CoreSplit::Input
                        } else {
                            CoreSplit::Output
                        })
                    })?;
                    let arena_layout = dense_staging_arena_layout("dense", &plans)?;
                    let mut sink = HostArenaSink::new(arena_layout);
                    let stats = stage_dense_projections(d, &plans, &mut sink)?;
                    let mut alternate = HostArenaSink::new(sink.layout().clone());
                    assert_eq!(stage_dense_projections_from(&mut source, &plans, &mut alternate)?, stats);
                    alternate.verify_complete()?;
                    assert_eq!(alternate.backing(), sink.backing());
                    sink.verify_complete()?;
                    // All 3 dense projections share `L0.in.attn`: unpacked ONCE, 2 cache hits!
                    assert_eq!(stats.unique_sign_unpacks, 1);
                    assert_eq!(stats.sign_cache_hits, 2);
                    let planned_transient = dense_batch_peak_transient_bytes(&plans)?;
                    assert!(
                        stats.peak_transient_bytes as u64 <= planned_transient,
                        "dense transient {} exceeded planned bound {planned_transient}",
                        stats.peak_transient_bytes
                    );
                    assert_eq!(stats.peak_transient_bytes as u64, planned_transient);

                    for p in &plans {
                        let staged_trellis = sink.view_bytes(&format!("{}.trellis", p.stem))?;
                        let staged_suh = sink.view_bytes(&format!("{}.suh", p.stem))?;
                        let staged_svh = sink.view_bytes(&format!("{}.svh", p.stem))?;
                        validate_fitq_input_signs(&p.stem, staged_suh)?;
                        validate_fitq_input_signs(&p.stem, staged_svh)?;

                        // Exact sign unpack comparison against raw bitset.
                        let full_suh = unpack_signs_f16(&raw_parts[&p.in_signs_part.tensor_name], p.global_shape[1])?;
                        assert_eq!(staged_suh, &full_suh[p.input_range.start * 2..p.input_range.end * 2]);
                        let full_svh = unpack_signs_f16(&raw_parts[&p.out_signs_part.tensor_name], p.global_shape[0])?;
                        let band = &p.output_bands[0];
                        assert_eq!(staged_svh, &full_svh[band.start * 2..band.end * 2]);

                        // Exact FP32 s_row tail (including negative values!).
                        let raw_srow = &raw_parts[&p.s_row_part.tensor_name];
                        let want_srow = &raw_srow[band.start * 4..band.end * 4];
                        assert_eq!(&staged_trellis[p.tiles_bytes..], want_srow);
                        assert!(
                            want_srow
                                .chunks_exact(4)
                                .any(|w| f32::from_le_bytes(w.try_into().unwrap()) < 0.0),
                            "fixture must exercise negative FITQ 2.0 s_row values"
                        );

                        // Exact tile bytes comparison against direct reference transform.
                        let raw_w = &raw_parts[&p.weights_part.tensor_name];
                        let mut want_tiles = vec![0u8; p.tiles_bytes];
                        match p.tile_transform {
                            DenseTileTransform::Plain8LaneOrder => {
                                stage_dense_plain8_shard_into(
                                    raw_w,
                                    p.global_shape,
                                    p.side,
                                    p.rank,
                                    p.ranks,
                                    &mut want_tiles,
                                )?;
                            }
                            DenseTileTransform::Fq4StagedOrder
                            | DenseTileTransform::Fq6StagedOrder
                            | DenseTileTransform::Planar => {
                                stage_dense_packed_shard_into(
                                    p.marker,
                                    raw_w,
                                    p.global_shape,
                                    p.side,
                                    p.rank,
                                    p.ranks,
                                    &mut want_tiles,
                                )?;
                            }
                        }
                        assert_eq!(&staged_trellis[..p.tiles_bytes], want_tiles.as_slice());

                        // Double-staging guard on dense fq6 & fq4 (#1056): applying staged order
                        // again MUST differ from staged output, while unstage recovers exact planar!
                        if p.tile_transform == DenseTileTransform::Fq6StagedOrder {
                            let mut double_staged = vec![0u8; p.tiles_bytes];
                            stage_fq6_tiles_into(&staged_trellis[..p.tiles_bytes], &mut double_staged)?;
                            assert_ne!(double_staged, &staged_trellis[..p.tiles_bytes]);
                            let mut unstaged = vec![0u8; p.tiles_bytes];
                            unstage_fq6_tiles_into(&staged_trellis[..p.tiles_bytes], &mut unstaged)?;
                            assert_ne!(unstaged, &staged_trellis[..p.tiles_bytes]);
                            assert_ne!(unstaged, double_staged);
                        } else if p.tile_transform == DenseTileTransform::Fq4StagedOrder {
                            let mut double_staged = vec![0u8; p.tiles_bytes];
                            stage_fq4_tiles_into(&staged_trellis[..p.tiles_bytes], &mut double_staged)?;
                            assert_ne!(double_staged, &staged_trellis[..p.tiles_bytes]);
                            let mut unstaged = vec![0u8; p.tiles_bytes];
                            unstage_fq4_tiles_into(&staged_trellis[..p.tiles_bytes], &mut unstaged)?;
                            assert_ne!(unstaged, &staged_trellis[..p.tiles_bytes]);
                            assert_ne!(unstaged, double_staged);
                        }
                    }
                }
            }

            // ---- B. Routed staging: mixed-tier (fq4+fq6), single-code all-fq6 fused, ungated Q-code ----
            for tile_order in [ExpertTileOrder::InputMajor, ExpertTileOrder::N64Major] {
                let routed = plan_routed_staging(&view, 2, 0, false, true, tile_order)?;
                for (prefix, layer_plan) in &routed {
                    let arena_layout = layer_plan.arena_layout(format!("routed/{prefix}"))?;
                    let mut sink = HostArenaSink::new(arena_layout);
                    let stats = stage_routed_layer(d, layer_plan, &mut sink)?;
                    let mut alternate = HostArenaSink::new(sink.layout().clone());
                    assert_eq!(stage_routed_layer_from(&mut source, layer_plan, &mut alternate)?, stats);
                    alternate.verify_complete()?;
                    assert_eq!(alternate.backing(), sink.backing());
                    sink.verify_complete()?;
                    // Transient host scratch stays strictly bounded to one projection (+1 row).
                    assert!(
                        stats.peak_transient_bytes as u64 <= layer_plan.transient_expert_staging_bytes,
                        "{prefix}: transient {} exceeded bound {}",
                        stats.peak_transient_bytes,
                        layer_plan.transient_expert_staging_bytes
                    );
                    assert_eq!(
                        stats.peak_transient_bytes as u64,
                        layer_plan.transient_expert_staging_bytes,
                        "{prefix}: routed transient peak differed from staged-order plan"
                    );
                    if prefix == "model.layers.0.mlp" {
                        // 6 projections sharing 3 distinct sign_in records (L0.in.mlp x4, e0.down, e1.down).
                        assert_eq!(stats.unique_sign_unpacks, 3);
                        assert_eq!(stats.sign_cache_hits, 3);
                    } else if prefix == "model.layers.1.mlp" {
                        // Fused gate_up shares L1.in.mlp across gate + up, plus e0.down.
                        assert_eq!(stats.unique_sign_unpacks, 2);
                        assert_eq!(stats.sign_cache_hits, 1);
                    }

                    // Verify every projection's tiles bit-for-bit against planar disk bytes!
                    for proj in &layer_plan.projections {
                        let dst_buf = sink.view_bytes(&proj.tiles_buffer)?;
                        let got = &dst_buf[proj.tiles_offset..proj.tiles_offset + proj.tiles_bytes];

                        // Extract raw planar disk slice for this projection.
                        let raw_w = &raw_parts[&proj.weights_part.tensor_name];
                        let n_tiles_global = proj.global_shape[0] / 16;
                        let tbytes = proj.tile_bytes;
                        let mut planar_slice = Vec::with_capacity(proj.tiles_bytes);
                        for kt in proj.k_tile_range.clone() {
                            let off = (kt * n_tiles_global + proj.n_tile_range.start) * tbytes;
                            planar_slice
                                .extend_from_slice(&raw_w[off..off + proj.n_tile_range.len() * tbytes]);
                        }
                        assert_eq!(planar_slice.len(), proj.tiles_bytes);

                        // Apply exact single-application word transform (fq6 & fq4) + optional N64-major.
                        let mut word_staged = vec![0u8; proj.tiles_bytes];
                        if proj.marker as usize == FITQ_Q4K6 {
                            assert_eq!(proj.word_transform, RoutedWordTransform::Fq6StagedOrder);
                            stage_fq6_tiles_into(&planar_slice, &mut word_staged)?;
                            // Double-staging guard on routed fq6 (both mixed-tier AND single-code!):
                            let mut double_word = vec![0u8; proj.tiles_bytes];
                            stage_fq6_tiles_into(&word_staged, &mut double_word)?;
                            assert_ne!(double_word, word_staged, "routed fq6 double-stage guard");
                        } else if proj.marker == 4 {
                            assert_eq!(proj.word_transform, RoutedWordTransform::Fq4StagedOrder);
                            stage_fq4_tiles_into(&planar_slice, &mut word_staged)?;
                            // Double-staging guard on routed fq4 (#1056):
                            let mut double_word = vec![0u8; proj.tiles_bytes];
                            stage_fq4_tiles_into(&word_staged, &mut double_word)?;
                            assert_ne!(double_word, word_staged, "routed fq4 double-stage guard");
                        } else {
                            assert_eq!(proj.word_transform, RoutedWordTransform::Planar);
                            word_staged.copy_from_slice(&planar_slice);
                        }

                        let mut expected = vec![0u8; proj.tiles_bytes];
                        match tile_order {
                            ExpertTileOrder::InputMajor => expected.copy_from_slice(&word_staged),
                            ExpertTileOrder::N64Major => {
                                restage_expert_n64_major_into(
                                    &word_staged,
                                    proj.local_shape[0],
                                    proj.local_shape[1],
                                    tbytes,
                                    &mut expected,
                                )?;
                                // Prove bit-for-bit invertibility back to word_staged (and planar for fq4/fq6!).
                                let mut inv = vec![0u8; proj.tiles_bytes];
                                restage_expert_n64_major_to_input_major_into(
                                    got,
                                    proj.local_shape[0],
                                    proj.local_shape[1],
                                    tbytes,
                                    &mut inv,
                                )?;
                                assert_eq!(inv, word_staged);
                                if proj.marker as usize == FITQ_Q4K6 {
                                    let mut inv_planar = vec![0u8; proj.tiles_bytes];
                                    unstage_fq6_tiles_into(&inv, &mut inv_planar)?;
                                    assert_eq!(inv_planar, planar_slice);
                                } else if proj.marker == 4 {
                                    let mut inv_planar = vec![0u8; proj.tiles_bytes];
                                    unstage_fq4_tiles_into(&inv, &mut inv_planar)?;
                                    assert_eq!(inv_planar, planar_slice);
                                }
                            }
                        }
                        assert_eq!(got, expected.as_slice(), "mismatch in {prefix} {}", proj.record_name);

                        // Verify FP32 s_row (verbatim, including negative values).
                        let srow_buf = sink.view_bytes(&proj.srow_buffer)?;
                        let got_srow = &srow_buf[proj.srow_offset..proj.srow_offset + proj.row_scales_bytes];
                        let raw_srow = &raw_parts[&proj.s_row_part.tensor_name];
                        assert_eq!(
                            got_srow,
                            &raw_srow[proj.s_row_range.start * 4..proj.s_row_range.end * 4]
                        );
                    }

                    // Check Q-tier 16-byte headers on layer 2 (fq2 + fq3).
                    if prefix == "model.layers.2.mlp" {
                        for (t, key) in [(0usize, FITQ_FQ2), (1usize, FITQ_FQ3)] {
                            for kind in ["w13_srow", "w2_srow"] {
                                let buf = sink.view_bytes(&format!("tier{t}_{kind}"))?;
                                assert_eq!(&buf[..12], &[0u8; 12]);
                                let factor = u32::from_le_bytes(
                                    buf[12..FITQ_Q_SROW_HEADER_BYTES].try_into().unwrap(),
                                );
                                assert_eq!(factor, fitq_fixed_factor(key).unwrap());
                            }
                        }
                    }
                }
            }

            // ---- C. Exact tensors zero-copy streaming ----
            let exacts = plan_exact_staging(&view)?;
            let exact_layout = WeightArenaLayout::new(
                "exact",
                exacts
                    .iter()
                    .map(|e| (e.record_name.clone(), e.part.byte_length as usize)),
            )?;
            let mut exact_sink = HostArenaSink::new(exact_layout);
            let exact_peak = stage_exact_tensors(d, &exacts, &mut exact_sink)?;
            let mut alternate = HostArenaSink::new(exact_sink.layout().clone());
            assert_eq!(stage_exact_tensors_from(&mut source, &exacts, &mut alternate)?, exact_peak);
            alternate.verify_complete()?;
            assert_eq!(alternate.backing(), exact_sink.backing());
            exact_sink.verify_complete()?;
            let mut file = Fitq2SourceReader::new(d);
            let part = &exacts[0].part;
            let mut dst = [0xa5; 4];
            assert!(file.read_exact_at(part, part.byte_length - 3, &mut dst).is_err());
            assert!(file.read_exact_at(part, u64::MAX, &mut dst).is_err());
            let mut invalid = part.clone();
            invalid.byte_offset = u64::MAX;
            assert!(file.read_exact_at(&invalid, 0, &mut dst).is_err());
            assert!(file.files.is_empty());
            assert_eq!(dst, [0xa5; 4]);
            let exact_acc = resident_accounting(&exacts, &[], &[])?;
            assert!(exact_peak > 0);
            assert_eq!(exact_peak as u64, exact_acc.peak_transient_staging_bytes);
            assert_eq!(
                exact_sink.view_bytes("model.norm.weight")?,
                raw_parts[&exacts[0].part.tensor_name].as_slice()
            );
        }
        Ok(())
    }

    /// More rows than all threads decode at once, and a range that starts inside a chunk.
    #[test]
    fn uploaded_rows_keep_their_places() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 1, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 1 };
        let (dir, rows) = (tempfile::tempdir_in(fixture.directory())?, 40_000usize);
        // Row r is (r % 101, r / 1000) with scale 1.
        write_package(dir.path(), json!({}), vec![("model.embed_tokens.weight", -1,
            (json!({"kind":"int8row","role":"embedding","shape":[rows,2]}), vec![
                PartSpec("scale", "F16", vec![rows], [0x00u8, 0x3c].repeat(rows)),
                PartSpec("u8", "U8", vec![rows, 2], (0..rows).flat_map(|r| [128 + (r % 101) as u8, 128 + (r / 1000) as u8]).collect())])),
        ], |_| {});
        let table = Bf16Rows::open(dir.path(), &open_package(dir.path(), EVERY_FORM)?, "model.embed_tokens.weight")?;
        for range in [0..rows, 1500..rows - 7, 3..4] {
            let target = Allocation::new(device, range.len() * 4, Tag::workspace("test"))?;
            upload_bf16_rows(device, &table, range.clone(), target.buffer)?;
            let mut got = vec![0; target.buffer.bytes];
            library.copy_d2h_quiescent(&mut got, target.buffer)?;
            // A whole number below 128 is exact in BF16: the upper half of its FP32 bits.
            let want: Vec<u8> = range.clone().flat_map(|r| [r % 101, r / 1000])
                .flat_map(|value| ((value as f32).to_bits() >> 16).to_le_bytes()[..2].to_vec()).collect();
            assert!(got == want, "{range:?}");
            assert!(upload_bf16_rows(device, &table, range.start..range.end - 1, target.buffer).is_err());
            assert!(upload_bf16_rows(Device { library: &library, id: 0 }, &table, range, target.buffer).is_err());
        }
        Ok(())
    }

    #[test]
    fn device_weight_arena_staging_matches_host_oracle_via_cpu_lifetime_fixture() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device {
            library: &library,
            id: 0,
        };

        let dir = tempfile::tempdir_in(fixture.directory())?;
        let d = dir.path();
        let signs = [
            ("L0.in.attn", 256usize, 0i64, 0usize),
            ("L0.in.mlp", 256, 0, 0),
            ("L0.in.e0.down", 256, 0, 0),
        ];
        let linears = vec![
            lin("model.layers.0.self_attn.q_proj.weight", 0, "q_proj", [256, 256], "fq6", "L0.in.attn", 0),
            lin("model.layers.0.self_attn.k_proj.weight", 0, "k_proj", [128, 256], "plain8", "L0.in.attn", 1),
            lin("model.layers.0.mlp.experts.0.gate_proj.weight", 0, "gate", [256, 256], "fq6", "L0.in.mlp", 0),
            lin("model.layers.0.mlp.experts.0.up_proj.weight", 0, "up", [256, 256], "fq6", "L0.in.mlp", 1),
            lin("model.layers.0.mlp.experts.0.down_proj.weight", 0, "down", [256, 256], "fq6", "L0.in.e0.down", 0),
        ];
        let exacts = [("model.norm.weight", "BF16", vec![256], -1i64, "norm", 1usize)];
        generate_custom_checkpoint(d, 2, 1, Some(Some(128)), &signs, &linears, &exacts);

        let view = CheckpointView::select(d, CoreView::Original)?;
        let expected = BTreeMap::from([
            ("model.layers.0.self_attn.q_proj.weight".into(), vec![256, 256]),
            ("model.layers.0.self_attn.k_proj.weight".into(), vec![128, 256]),
        ]);
        let dense_plans = plan_dense_staging(&view, &expected, &[4, 6, 8], 0, 1, |_| Some(CoreSplit::Whole))?;
        let dense_layout = dense_staging_arena_layout("test/fitq2-dense", &dense_plans)?;
        let mut host_dense = HostArenaSink::new(dense_layout.clone());
        stage_dense_projections(d, &dense_plans, &mut host_dense)?;
        host_dense.verify_complete()?;

        let dev_dense_arena = DeviceWeightArena::new(device, dense_layout, TEST_ARENA)?;
        let (weights, stats) =
            stage_dense_projections_to_device_arena(device, d, &dev_dense_arena, &dense_plans)?;
        assert_eq!(stats.unique_sign_unpacks, 1);
        assert_eq!(stats.sign_cache_hits, 1);
        assert_eq!(weights.len(), 2);
        for p in &dense_plans {
            let w = &weights[&p.stem];
            for (suffix, buf) in [
                ("trellis", w.payload.buffer),
                ("suh", w.suh.buffer),
                ("svh", w.svh.buffer),
            ] {
                let mut got = vec![0u8; buf.bytes];
                library.copy_d2h_quiescent(&mut got, buf)?;
                assert_eq!(got, host_dense.view_bytes(&format!("{}.{suffix}", p.stem))?);
            }
        }

        // Routed N64-major layer straight into DeviceWeightArena.
        let routed_plans =
            plan_routed_staging(&view, 1, 0, false, true, ExpertTileOrder::N64Major)?;
        let layer_plan = &routed_plans["model.layers.0.mlp"];
        let routed_layout = layer_plan.arena_layout("test/fitq2-routed")?;
        let mut host_routed = HostArenaSink::new(routed_layout.clone());
        stage_routed_layer(d, layer_plan, &mut host_routed)?;
        host_routed.verify_complete()?;

        let dev_routed_arena = DeviceWeightArena::new(device, routed_layout, TEST_ARENA)?;
        let staged =
            stage_routed_layer_to_device_arena(device, d, &dev_routed_arena, layer_plan)?;
        assert_eq!(staged.buffers.len(), layer_plan.arena_regions.len());
        for (name, _) in &layer_plan.arena_regions {
            let buf = staged.buffer(name)?;
            let mut got = vec![0u8; buf.bytes];
            library.copy_d2h_quiescent(&mut got, buf)?;
            assert_eq!(got, host_routed.view_bytes(name)?, "device mismatch on {name}");
        }
        // Double-check fq6 tile width constant is exercised.
        assert_eq!(layer_plan.tiers[1].tile_bytes, FITQ2_FQ6_TILE_BYTES);
        Ok(())
    }

    #[test]
    fn fq4_and_fq6_double_staging_guard_dense_and_routed_single_and_mixed_tier() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let d = dir.path();
        let signs = [
            ("in.dense", 128usize, 0i64, 0usize),
            ("in.l0", 128, 0, 0),
            ("in.l0.e0.d", 128, 0, 0),
            ("in.l1", 128, 1, 0),
            ("in.l1.e0.d", 128, 1, 0),
            ("in.l1.e1.d", 128, 1, 0),
            ("in.l2", 128, 2, 0),
            ("in.l2.e0.d", 128, 2, 0),
            ("in.l3", 128, 3, 0),
            ("in.l3.e0.d", 128, 3, 0),
        ];
        let linears = vec![
            // Dense fq6 + dense fq4
            lin("model.layers.0.self_attn.q_proj.weight", 0, "q_proj", [128, 128], "fq6", "in.dense", 0),
            lin("model.layers.0.self_attn.v_proj.weight", 0, "v_proj", [128, 128], "fq4", "in.dense", 0),
            // Layer 0 routed: all-fq6 single-code layer
            lin("model.layers.0.mlp.experts.0.gate_proj.weight", 0, "gate", [128, 128], "fq6", "in.l0", 0),
            lin("model.layers.0.mlp.experts.0.up_proj.weight", 0, "up", [128, 128], "fq6", "in.l0", 0),
            lin("model.layers.0.mlp.experts.0.down_proj.weight", 0, "down", [128, 128], "fq6", "in.l0.e0.d", 0),
            // Layer 1 routed: mixed-tier fq4 (expert 0) + fq6 (expert 1)
            lin("model.layers.1.mlp.experts.0.gate_proj.weight", 1, "gate", [128, 128], "fq4", "in.l1", 0),
            lin("model.layers.1.mlp.experts.0.up_proj.weight", 1, "up", [128, 128], "fq4", "in.l1", 0),
            lin("model.layers.1.mlp.experts.0.down_proj.weight", 1, "down", [128, 128], "fq4", "in.l1.e0.d", 0),
            lin("model.layers.1.mlp.experts.1.gate_proj.weight", 1, "gate", [128, 128], "fq6", "in.l1", 0),
            lin("model.layers.1.mlp.experts.1.up_proj.weight", 1, "up", [128, 128], "fq6", "in.l1", 0),
            lin("model.layers.1.mlp.experts.1.down_proj.weight", 1, "down", [128, 128], "fq6", "in.l1.e1.d", 0),
            // Layer 2 routed: all-fq4 single-code layer (#1056)
            lin("model.layers.2.mlp.experts.0.gate_proj.weight", 2, "gate", [128, 128], "fq4", "in.l2", 0),
            lin("model.layers.2.mlp.experts.0.up_proj.weight", 2, "up", [128, 128], "fq4", "in.l2", 0),
            lin("model.layers.2.mlp.experts.0.down_proj.weight", 2, "down", [128, 128], "fq4", "in.l2.e0.d", 0),
            // Layer 3 routed: planar fq2 (must stay strictly planar)
            lin("model.layers.3.mlp.experts.0.up_proj.weight", 3, "up", [128, 128], "fq2", "in.l3", 0),
            lin("model.layers.3.mlp.experts.0.down_proj.weight", 3, "down", [128, 128], "fq2", "in.l3.e0.d", 0),
        ];
        let (_root, raw_parts) =
            generate_custom_checkpoint(d, 1, 4, Some(Some(128)), &signs, &linears, &[]);
        let view = CheckpointView::select(d, CoreView::Original)?;

        // 1. Dense fq6 & fq4 each stage ONCE (match single-application order, differ from planar & double).
        let expected = BTreeMap::from([
            ("model.layers.0.self_attn.q_proj.weight".to_owned(), vec![128usize, 128]),
            ("model.layers.0.self_attn.v_proj.weight".to_owned(), vec![128usize, 128]),
        ]);
        let dense = plan_dense_staging(&view, &expected, &[4, 6, 8], 0, 1, |_| Some(CoreSplit::Whole))?;
        let mut dense_sink = HostArenaSink::new(dense_staging_arena_layout("dense", &dense)?);
        stage_dense_projections(d, &dense, &mut dense_sink)?;
        dense_sink.verify_complete()?;
        for p in &dense {
            let dense_tiles = &dense_sink.view_bytes(&format!("{}.trellis", p.stem))?[..p.tiles_bytes];
            let dense_planar = &raw_parts[&p.weights_part.tensor_name];
            let mut once = vec![0u8; dense_planar.len()];
            let mut twice = vec![0u8; dense_planar.len()];
            if p.marker as usize == FITQ_Q4K6 {
                stage_fq6_tiles_into(dense_planar, &mut once)?;
                stage_fq6_tiles_into(&once, &mut twice)?;
            } else {
                assert_eq!(p.marker, 4);
                stage_fq4_tiles_into(dense_planar, &mut once)?;
                stage_fq4_tiles_into(&once, &mut twice)?;
            }
            assert_eq!(dense_tiles, once.as_slice());
            assert_ne!(dense_tiles, dense_planar.as_slice());
            assert_ne!(dense_tiles, twice.as_slice());
        }

        // 2. Routed single-code (all-fq6, all-fq4), mixed-tier (fq4+fq6), and planar (fq2).
        let routed = plan_routed_staging(&view, 1, 0, false, true, ExpertTileOrder::InputMajor)?;
        for prefix in [
            "model.layers.0.mlp",
            "model.layers.1.mlp",
            "model.layers.2.mlp",
            "model.layers.3.mlp",
        ] {
            let plan = &routed[prefix];
            let mut sink = HostArenaSink::new(plan.arena_layout(prefix)?);
            stage_routed_layer(d, plan, &mut sink)?;
            sink.verify_complete()?;
            for proj in &plan.projections {
                let planar = &raw_parts[&proj.weights_part.tensor_name];
                let got = &sink.view_bytes(&proj.tiles_buffer)?[proj.tiles_offset..proj.tiles_offset + proj.tiles_bytes];
                if proj.marker as usize == FITQ_Q4K6 {
                    let mut once = vec![0u8; planar.len()];
                    stage_fq6_tiles_into(planar, &mut once)?;
                    let mut twice = vec![0u8; planar.len()];
                    stage_fq6_tiles_into(&once, &mut twice)?;
                    assert_eq!(got, once.as_slice(), "{prefix} {} must be staged once", proj.record_name);
                    assert_ne!(got, planar.as_slice(), "{prefix} {} must not remain planar", proj.record_name);
                    assert_ne!(got, twice.as_slice(), "{prefix} {} must not be double-staged", proj.record_name);
                } else if proj.marker == 4 {
                    let mut once = vec![0u8; planar.len()];
                    stage_fq4_tiles_into(planar, &mut once)?;
                    let mut twice = vec![0u8; planar.len()];
                    stage_fq4_tiles_into(&once, &mut twice)?;
                    assert_eq!(got, once.as_slice(), "{prefix} {} must be staged once", proj.record_name);
                    assert_ne!(got, planar.as_slice(), "{prefix} {} must not remain planar", proj.record_name);
                    assert_ne!(got, twice.as_slice(), "{prefix} {} must not be double-staged", proj.record_name);
                } else {
                    assert_eq!(got, planar.as_slice(), "{prefix} {} planar code must stay planar", proj.record_name);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sign_cache_eviction_and_peak_transient_capacity_accounting_dense_and_routed() -> Result<()> {
        // 1. Scratch tracks live *capacities* (not just `.len()`) plus live sign-cache capacity.
        let mut scratch = Fitq2StagingScratch::new();
        {
            let _ = scratch.buffers(256, 8192);
        }
        assert_eq!(scratch.live_capacity_bytes(), 256 + 8192);
        assert_eq!(scratch.peak_bytes(), 256 + 8192);
        {
            // Shrink requested work_len to 128 while `work_buf` still retains 8192 capacity.
            let _ = scratch.buffers(256, 128);
        }
        scratch.record_live(512);
        assert_eq!(scratch.live_capacity_bytes(), 256 + 8192);
        assert_eq!(
            scratch.peak_bytes(),
            256 + 8192 + 512,
            "peak must reflect retained scratch capacity + live sign cache, not smaller .len()"
        );
        scratch.release();
        assert_eq!(scratch.live_capacity_bytes(), 0);

        // 2. Dense staging with 4 distinct `sign_in` records (2 shared, 2 unique; each 2048B F16):
        //    verifies immediate eviction after last use + exact live cache + scratch capacity peak.
        let dir = tempfile::tempdir()?;
        let d = dir.path();
        let signs = [
            ("dense.s0", 1024usize, 0i64, 0usize),
            ("dense.s1", 1024, 0, 0),
            ("dense.s2", 1024, 1, 0),
            ("dense.s3", 1024, 1, 0),
            ("routed.in.mlp", 128, 0, 0),
            ("routed.e0.down", 1024, 0, 0),
            ("routed.e1.down", 1024, 0, 0),
            ("routed.e2.down", 1024, 0, 0),
            ("routed.e3.down", 1024, 0, 0),
            ("routed.e4.down", 1024, 0, 0),
            ("routed.e5.down", 1024, 0, 0),
        ];
        // Dense stems are ordered alphabetically by BTreeMap:
        //   layers.0: a_proj (s0), b_proj (s0 -> evict s0), c_proj (s1 -> evict s1)
        //   layers.1: a_proj (s2), b_proj (s2 -> evict s2), c_proj (s3 -> evict s3)
        // Only ONE sign record (2048B) is ever live at any instant!
        let mut linears = vec![
            lin("model.layers.0.self_attn.a_proj.weight", 0, "a", [128, 1024], "fq4", "dense.s0", 0),
            lin("model.layers.0.self_attn.b_proj.weight", 0, "b", [128, 1024], "fq4", "dense.s0", 0),
            lin("model.layers.0.self_attn.c_proj.weight", 0, "c", [128, 1024], "fq4", "dense.s1", 0),
            lin("model.layers.1.self_attn.a_proj.weight", 1, "a", [128, 1024], "fq4", "dense.s2", 0),
            lin("model.layers.1.self_attn.b_proj.weight", 1, "b", [128, 1024], "fq4", "dense.s2", 0),
            lin("model.layers.1.self_attn.c_proj.weight", 1, "c", [128, 1024], "fq4", "dense.s3", 0),
        ];
        // Routed layer 0: 6 experts (hidden=128, intermediate=1024, fq2):
        // 1 shared `routed.in.mlp` (256B) + 6 distinct `routed.e{0..5}.down` (2048B each = 12288B total).
        for e in 0..6 {
            let down_sign = format!("routed.e{e}.down");
            linears.push(lin(
                &format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"),
                0,
                "gate",
                [1024, 128],
                "fq2",
                "routed.in.mlp",
                0,
            ));
            linears.push(lin(
                &format!("model.layers.0.mlp.experts.{e}.up_proj.weight"),
                0,
                "up",
                [1024, 128],
                "fq2",
                "routed.in.mlp",
                0,
            ));
            linears.push(lin(
                &format!("model.layers.0.mlp.experts.{e}.down_proj.weight"),
                0,
                "down",
                [128, 1024],
                "fq2",
                &down_sign,
                0,
            ));
        }
        generate_custom_checkpoint(d, 1, 2, Some(Some(128)), &signs, &linears, &[]);
        let view = CheckpointView::select(d, CoreView::Original)?;

        let expected = BTreeMap::from([
            ("model.layers.0.self_attn.a_proj.weight".into(), vec![128, 1024]),
            ("model.layers.0.self_attn.b_proj.weight".into(), vec![128, 1024]),
            ("model.layers.0.self_attn.c_proj.weight".into(), vec![128, 1024]),
            ("model.layers.1.self_attn.a_proj.weight".into(), vec![128, 1024]),
            ("model.layers.1.self_attn.b_proj.weight".into(), vec![128, 1024]),
            ("model.layers.1.self_attn.c_proj.weight".into(), vec![128, 1024]),
        ]);
        let dense_plans = plan_dense_staging(&view, &expected, &[4, 6, 8], 0, 1, |_| Some(CoreSplit::Whole))?;
        let mut dense_sink = HostArenaSink::new(dense_staging_arena_layout("dense", &dense_plans)?);
        let dense_stats = stage_dense_projections(d, &dense_plans, &mut dense_sink)?;
        dense_sink.verify_complete()?;
        assert_eq!(dense_stats.unique_sign_unpacks, 4);
        assert_eq!(dense_stats.sign_cache_hits, 2);
        // Each fq4 Output projection uses read=8*128=1024, work=8*128=1024 (scratch_cap=2048),
        // and each sign_in record is 2048B. Immediate eviction keeps peak at 2048 + 2048 = 4096,
        // proving BOTH that live sign cache is included (> 2048) AND that all 4 records do NOT
        // accumulate (< 2048 + 4 * 2048 = 10240).
        let scratch_only_dense = 8 * 128 + 8 * 128;
        assert_eq!(dense_stats.peak_transient_bytes, scratch_only_dense + 2048);
        assert!(dense_stats.peak_transient_bytes > scratch_only_dense);
        assert!(dense_stats.peak_transient_bytes < scratch_only_dense + 4 * 2048);
        assert_eq!(
            dense_stats.peak_transient_bytes as u64,
            dense_batch_peak_transient_bytes(&dense_plans)?
        );

        // 3. Routed layer with 6 experts: `e0..e5.down` evicted right after each expert's down proj!
        let routed = plan_routed_staging(&view, 1, 0, false, true, ExpertTileOrder::InputMajor)?;
        let layer_plan = &routed["model.layers.0.mlp"];
        let mut routed_sink = HostArenaSink::new(layer_plan.arena_layout("routed/l0")?);
        let routed_stats = stage_routed_layer(d, layer_plan, &mut routed_sink)?;
        routed_sink.verify_complete()?;
        assert_eq!(routed_stats.unique_sign_unpacks, 7);
        assert_eq!(routed_stats.sign_cache_hits, 11);
        // Scratch capacities: max_read = 64 * 64 = 4096 (also == s_row 1024*4), max_work = 64*8*64 = 32768.
        // Live sign cache peaks at `routed.in.mlp` (256B) + ONE `e{i}.down` (2048B) = 2304B
        // (NEVER accumulating all 6 down sign records = 12288B!).
        let scratch_only_routed = 4096 + 32768;
        let expected_routed_peak = scratch_only_routed + 256 + 2048;
        assert_eq!(routed_stats.peak_transient_bytes, expected_routed_peak);
        assert!(routed_stats.peak_transient_bytes > scratch_only_routed);
        assert!(routed_stats.peak_transient_bytes < scratch_only_routed + 256 + 6 * 2048);
        assert_eq!(
            routed_stats.peak_transient_bytes as u64,
            layer_plan.transient_expert_staging_bytes
        );
        Ok(())
    }

    #[test]
    fn single_projection_eviction_before_tiles_and_shared_sign_order_match_runtime_peak()
    -> Result<()> {
        let dir = tempfile::tempdir()?;
        let d = dir.path();
        let signs = [
            ("s.large_k", 1024usize, 0i64, 0usize),
            ("s.shared", 256, 0, 0),
            ("s.routed_mlp", 128, 1, 0),
            ("s.routed_e0_down", 256, 1, 0),
            ("s.routed_e1_down", 256, 1, 0),
        ];
        let linears = vec![
            // Single dense projection where Step 1 sign unpack (128 + 2048 = 2176) dominates
            // and sign_in is evicted BEFORE Step 3 tiles (1024 + 1024 = 2048).
            lin("model.layers.0.self_attn.solo_fq4.weight", 0, "solo", [128, 1024], "fq4", "s.large_k", 0),
            // Shared-sign pair with asymmetric tile scratch sizes:
            // plain8 [128, 256] (read=4096, work=32768) vs fq4 [128, 256] (read=1024, work=1024).
            lin("model.layers.0.self_attn.p8.weight", 0, "p8", [128, 256], "plain8", "s.shared", 0),
            lin("model.layers.0.self_attn.q4.weight", 0, "q4", [128, 256], "fq4", "s.shared", 0),
            // Mixed-tier routed layer: e0=fq4 (2048 + 16384), e1=fq6 (3072 + 24576).
            // `s.routed_mlp` (256B) is evicted at `e1.up` BEFORE `e1.down` unpacks `s.routed_e1_down` (512B).
            lin("model.layers.1.mlp.experts.0.gate_proj.weight", 1, "gate", [256, 128], "fq4", "s.routed_mlp", 0),
            lin("model.layers.1.mlp.experts.0.up_proj.weight", 1, "up", [256, 128], "fq4", "s.routed_mlp", 0),
            lin("model.layers.1.mlp.experts.0.down_proj.weight", 1, "down", [128, 256], "fq4", "s.routed_e0_down", 0),
            lin("model.layers.1.mlp.experts.1.gate_proj.weight", 1, "gate", [256, 128], "fq6", "s.routed_mlp", 0),
            lin("model.layers.1.mlp.experts.1.up_proj.weight", 1, "up", [256, 128], "fq6", "s.routed_mlp", 0),
            lin("model.layers.1.mlp.experts.1.down_proj.weight", 1, "down", [128, 256], "fq6", "s.routed_e1_down", 0),
        ];
        generate_custom_checkpoint(d, 1, 2, Some(Some(128)), &signs, &linears, &[]);
        let view = CheckpointView::select(d, CoreView::Original)?;
        let manifest = view.fitq2().unwrap();

        let solo_fq4 = plan_dense_projection(
            manifest,
            "model.layers.0.self_attn.solo_fq4.weight",
            TrellisSide::Output,
            0,
            1,
            None,
        )?;
        let p8 = plan_dense_projection(
            manifest,
            "model.layers.0.self_attn.p8.weight",
            TrellisSide::Output,
            0,
            1,
            None,
        )?;
        let q4 = plan_dense_projection(
            manifest,
            "model.layers.0.self_attn.q4.weight",
            TrellisSide::Output,
            0,
            1,
            None,
        )?;

        // 1a. Single dense projection (sign-dominated): sign_in evicted before tiles -> 2176 (not 4096).
        {
            let batch = [solo_fq4.clone()];
            let mut sink = HostArenaSink::new(dense_staging_arena_layout("solo_fq4", &batch)?);
            let stats = stage_dense_projections(d, &batch, &mut sink)?;
            sink.verify_complete()?;
            let planned = dense_batch_peak_transient_bytes(&batch)?;
            let acc = resident_accounting(&[], &batch, &[])?;
            assert_eq!(stats.peak_transient_bytes, 128 + 2048);
            assert_eq!(solo_fq4.transient_staging_bytes, stats.peak_transient_bytes);
            assert_eq!(planned, stats.peak_transient_bytes as u64);
            assert_eq!(acc.peak_transient_staging_bytes, stats.peak_transient_bytes as u64);
        }

        // 1b. Single dense projection (tile-dominated): sign_in evicted before 4096+32768 tiles -> 36864 (not 37376).
        {
            let batch = [p8.clone()];
            let mut sink = HostArenaSink::new(dense_staging_arena_layout("solo_p8", &batch)?);
            let stats = stage_dense_projections(d, &batch, &mut sink)?;
            sink.verify_complete()?;
            let planned = dense_batch_peak_transient_bytes(&batch)?;
            let acc = resident_accounting(&[], &batch, &[])?;
            assert_eq!(stats.peak_transient_bytes, 4096 + 32768);
            assert_eq!(p8.transient_staging_bytes, stats.peak_transient_bytes);
            assert_eq!(planned, stats.peak_transient_bytes as u64);
            assert_eq!(acc.peak_transient_staging_bytes, stats.peak_transient_bytes as u64);
        }

        // 2a. Multi-projection shared-sign batch [p8, q4]: shared sign stays live during p8 tiles -> 37376.
        {
            let batch = [p8.clone(), q4.clone()];
            let mut sink = HostArenaSink::new(dense_staging_arena_layout("p8_first", &batch)?);
            let stats = stage_dense_projections(d, &batch, &mut sink)?;
            sink.verify_complete()?;
            let planned = dense_batch_peak_transient_bytes(&batch)?;
            let acc = resident_accounting(&[], &batch, &[])?;
            assert_eq!(stats.unique_sign_unpacks, 1);
            assert_eq!(stats.sign_cache_hits, 1);
            assert_eq!(stats.peak_transient_bytes, 4096 + 32768 + 512);
            assert_eq!(planned, stats.peak_transient_bytes as u64);
            assert_eq!(acc.peak_transient_staging_bytes, stats.peak_transient_bytes as u64);
        }

        // 2b. Multi-projection shared-sign batch [q4, p8]: shared sign evicted at p8 step 1 BEFORE p8 tiles -> 36864.
        {
            let batch = [q4, p8.clone()];
            let mut sink = HostArenaSink::new(dense_staging_arena_layout("q4_first", &batch)?);
            let stats = stage_dense_projections(d, &batch, &mut sink)?;
            sink.verify_complete()?;
            let planned = dense_batch_peak_transient_bytes(&batch)?;
            let acc = resident_accounting(&[], &batch, &[])?;
            assert_eq!(stats.unique_sign_unpacks, 1);
            assert_eq!(stats.sign_cache_hits, 1);
            assert_eq!(stats.peak_transient_bytes, 4096 + 32768);
            assert_eq!(planned, stats.peak_transient_bytes as u64);
            assert_eq!(acc.peak_transient_staging_bytes, stats.peak_transient_bytes as u64);
        }

        // 2c. Scratch-retention guard [p8, solo_fq4]: unpacking solo_fq4's distinct 2048-byte sign_in overlaps
        // with p8's retained 4096 + 32768 scratch -> 38912 (catches any planner that drops scratch between projections).
        {
            let batch = [p8, solo_fq4];
            let mut sink = HostArenaSink::new(dense_staging_arena_layout("p8_then_solo_fq4", &batch)?);
            let stats = stage_dense_projections(d, &batch, &mut sink)?;
            sink.verify_complete()?;
            let planned = dense_batch_peak_transient_bytes(&batch)?;
            let acc = resident_accounting(&[], &batch, &[])?;
            assert_eq!(stats.unique_sign_unpacks, 2);
            assert_eq!(stats.sign_cache_hits, 0);
            assert_eq!(stats.peak_transient_bytes, 4096 + 32768 + 2048);
            assert_eq!(planned, stats.peak_transient_bytes as u64);
            assert_eq!(acc.peak_transient_staging_bytes, stats.peak_transient_bytes as u64);
        }

        // 3. Mixed-tier routed layer (e0=fq4, e1=fq6): runtime peak matches staged-order plan & resident_accounting
        //    at 3072 + 24576 + 512 = 28160 (strictly below naive max_read+max_work+peak_signs = 28416).
        {
            let routed = plan_routed_staging(&view, 1, 0, false, true, ExpertTileOrder::InputMajor)?;
            let layer_plan = &routed["model.layers.1.mlp"];
            let mut sink = HostArenaSink::new(layer_plan.arena_layout("routed/l1")?);
            let stats = stage_routed_layer(d, layer_plan, &mut sink)?;
            sink.verify_complete()?;
            let acc = resident_accounting(&[], &[], &[layer_plan])?;
            assert_eq!(stats.peak_transient_bytes, 3072 + 24576 + 512);
            assert_eq!(
                layer_plan.transient_expert_staging_bytes,
                stats.peak_transient_bytes as u64
            );
            assert_eq!(
                acc.peak_transient_staging_bytes,
                stats.peak_transient_bytes as u64
            );
        }
        Ok(())
    }

    #[test]
    fn device_weight_arena_sink_rejects_overlapping_writes_and_incomplete_coverage() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 28)?;
        fixture.immediate_copies(&library)?;
        let device = Device {
            library: &library,
            id: 0,
        };

        // 1. Regression: writing twice to the first half [0..128) of a 256-byte view
        //    (total attempted == 256, second half unwritten) MUST be rejected immediately
        //    on the overlapping write AND rejected on `into_allocations()`.
        let layout = WeightArenaLayout::new("test/overlap", [("v".to_owned(), 256usize)])?;
        let arena = DeviceWeightArena::new(device, layout.clone(), TEST_ARENA)?;
        let mut sink = DeviceWeightArenaSink::new(device, &arena)?;
        let first_half = vec![0xA5u8; 128];
        sink.write_view("v", 0, &first_half)?;
        let dup_err = sink.write_view("v", 0, &first_half).unwrap_err();
        assert!(
            dup_err.to_string().contains("overlapping"),
            "expected overlapping upload error, got: {dup_err:#}"
        );
        // Partial overlap straddling the boundary must also be rejected immediately.
        let partial_err = sink.write_view("v", 64, &vec![0x5Au8; 128]).unwrap_err();
        assert!(
            partial_err.to_string().contains("overlapping"),
            "expected partial overlapping upload error, got: {partial_err:#}"
        );
        // Overlapping `zero_view` must also fail atomically before mutating device memory.
        let zero_err = sink.zero_view("v", 64, 128).unwrap_err();
        assert!(
            zero_err.to_string().contains("overlapping"),
            "expected overlapping zero_view error, got: {zero_err:#}"
        );
        // Finalization must fail because [128..256) was never covered.
        let fin_err = sink
            .into_allocations()
            .err()
            .expect("incomplete device upload must fail");
        assert!(
            fin_err.to_string().contains("incomplete"),
            "expected incomplete coverage error, got: {fin_err:#}"
        );

        // 2. Interior gap: [0..64) + [128..256) leaves [64..128) unwritten -> rejected.
        let arena2 = DeviceWeightArena::new(device, layout.clone(), TEST_ARENA)?;
        let mut sink2 = DeviceWeightArenaSink::new(device, &arena2)?;
        sink2.write_view("v", 0, &[0x11u8; 64])?;
        sink2.write_view("v", 128, &[0x33u8; 128])?;
        let gap_err = sink2
            .into_allocations()
            .err()
            .expect("interior gap upload must fail");
        assert!(
            gap_err.to_string().contains("incomplete"),
            "expected incomplete gap error, got: {gap_err:#}"
        );

        // 3. Out-of-order disjoint intervals covering [0..256) completely -> succeeds!
        let arena3 = DeviceWeightArena::new(device, layout, TEST_ARENA)?;
        let mut sink3 = DeviceWeightArenaSink::new(device, &arena3)?;
        sink3.write_view("v", 128, &[0x33u8; 128])?;
        sink3.write_view("v", 0, &[0x11u8; 64])?;
        sink3.write_view("v", 64, &[0x22u8; 64])?;
        let allocs = sink3.into_allocations()?;
        let mut readback = vec![0u8; 256];
        library.copy_d2h_quiescent(&mut readback, allocs["v"].buffer)?;
        assert_eq!(&readback[..64], &[0x11u8; 64]);
        assert_eq!(&readback[64..128], &[0x22u8; 64]);
        assert_eq!(&readback[128..256], &[0x33u8; 128]);
        Ok(())
    }
}
