//! Shared streaming weight-staging pipeline for native FITQ 2.0 checkpoints.
//!
//! Reads safetensors payloads strictly by logical manifest [`PhysicalPart`]
//! (never by HF tensor suffix), applies the exact FITQ 2.0 streaming transforms
//! (1-bit LSB sign unpack, single-pass
//! `fq6` planar -> `FITQ2_FQ6_STAGED_ORDER` for both dense and routed `fq6`,
//! `plain8` row-major -> Option-C lane-order tiling, and optional N64-major
//! routed expert restaging) in the lanes of the staging [`ring`], and writes
//! directly into preplanned arena views with zero retained dense or planar copies.
mod ring;
pub(crate) use ring::{fill_routed_scales, routed_tiles};
pub use ring::{Fitq2Stager, StagingTimes};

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
    fitq2::{Bf16Rows, DECODE_ROWS, DECODE_THREADS},
};
use cuteafd_loader_placement::{
    formats::{
        fitq2::{
            DenseProjectionStaging, ExactTensorStaging, PhysicalPart, Plain8Rot64Staging,
            RoutedLayerStaging, RoutedMount, SparkPoolLayout,
        },
        fitq2_jobs::{dense_units, exact_units},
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

pub use cuteafd_loader_placement::formats::fitq2_jobs::Fitq2ArenaSink;
#[cfg(test)]
use cuteafd_loader_placement::formats::fitq2_jobs::routed_initial_words;

// The shared staging sink expects layer-local names. Qualify them within
// one rank-wide arena, so its coverage check spans every selected layer.
struct LayerSink<'a> {
    prefix: &'a str,
    rank: &'a mut dyn Fitq2ArenaSink,
}

impl Fitq2ArenaSink for LayerSink<'_> {
    fn write_view(&mut self, name: &str, offset: usize, bytes: &[u8]) -> Result<()> {
        self.rank
            .write_view(&format!("{}.{name}", self.prefix), offset, bytes)
    }

    fn zero_view(&mut self, name: &str, offset: usize, len: usize) -> Result<()> {
        self.rank
            .zero_view(&format!("{}.{name}", self.prefix), offset, len)
    }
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

const DEVICE_ZERO_CHUNK: usize = 64 << 10;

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
        let zeros = vec![0u8; len.min(DEVICE_ZERO_CHUNK)];
        let mut at = 0usize;
        while at < len {
            let take = (len - at).min(zeros.len());
            self.write_view(view_name, offset + at, &zeros[..take])?;
            at += take;
        }
        Ok(())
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

/// Load dense projections into `sink`.
pub fn stage_dense_projections(
    snapshot: &Path,
    plans: &[DenseProjectionStaging],
    sink: &mut dyn Fitq2ArenaSink,
) -> Result<StagingStats> {
    Fitq2Stager::new(snapshot).dense_projections(plans, sink)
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

/// Owned immutable device views for one native `#1405` packed `plain8` (`rot_in=128, rot_out=64`)
/// dense projection (`kv_a_proj_with_mqa`), backed directly by the preplanned weight arena.
pub struct Plain8Rot64Weights<'a> {
    pub payload: Allocation<'a>,
    pub suh: Allocation<'a>,
    pub svh: Allocation<'a>,
    /// Logical `[N, K]` shape.
    pub shape: [usize; 2],
}

/// Consume native `#1405` `plain8` (`rot_in=128, rot_out=64`) views after a combined staging pass.
pub fn take_plain8_rot64_weights<'a>(
    plans: &[Plain8Rot64Staging],
    allocations: &mut BTreeMap<String, Allocation<'a>>,
) -> Result<BTreeMap<String, Plain8Rot64Weights<'a>>> {
    let mut out = BTreeMap::new();
    for plan in plans {
        let payload = allocations
            .remove(&format!("{}.trellis", plan.stem))
            .with_context(|| format!("{}: missing staged plain8 rot64 trellis allocation", plan.stem))?;
        let suh = allocations
            .remove(&format!("{}.suh", plan.stem))
            .with_context(|| format!("{}: missing staged plain8 rot64 suh allocation", plan.stem))?;
        let svh = allocations
            .remove(&format!("{}.svh", plan.stem))
            .with_context(|| format!("{}: missing staged plain8 rot64 svh allocation", plan.stem))?;
        ensure!(
            payload.buffer.bytes == plan.payload_bytes
                && suh.buffer.bytes == plan.input_signs_bytes
                && svh.buffer.bytes == plan.output_signs_bytes,
            "{}: staged plain8 rot64 allocation sizes differ from plan",
            plan.stem
        );
        out.insert(
            plan.stem.clone(),
            Plain8Rot64Weights {
                payload,
                suh,
                svh,
                shape: plan.shape,
            },
        );
    }
    Ok(out)
}

/// Stream native `#1405` `plain8` (`rot_in=128, rot_out=64`) dense projections into `sink`
/// in bounded 64-row strips (`64 * K` bytes read + `64 * K` bytes staged) without ever
/// retaining dense BF16 weights.
pub fn stage_plain8_rot64(
    snapshot: &Path,
    plans: &[Plain8Rot64Staging],
    sink: &mut dyn Fitq2ArenaSink,
) -> Result<StagingStats> {
    use cuteafd_loader_io::formats::fitq2::{
        stage_plain8_n64_strip_into, unpack_signs_f16_range_into,
    };
    let mut reader = Fitq2SourceReader::new(snapshot);
    let mut peak_transient_bytes = 0usize;
    let mut raw_strip = Vec::new();
    let mut staged_strip = Vec::new();
    let mut signs_packed = Vec::new();
    let mut signs_f16 = Vec::new();
    let mut s_row = Vec::new();
    for plan in plans {
        let [n, k] = plan.shape;
        ensure!(
            n % 64 == 0 && k % 128 == 0,
            "{}: invalid plain8 rot64 shape [{n}, {k}]",
            plan.record_name
        );
        let trellis_view = format!("{}.trellis", plan.stem);
        let strip_bytes = 64usize
            .checked_mul(k)
            .context("plain8 rot64 strip bytes overflow")?;
        raw_strip.resize(strip_bytes, 0);
        staged_strip.resize(strip_bytes, 0);
        peak_transient_bytes = peak_transient_bytes.max(strip_bytes * 2);
        for strip_idx in 0..(n / 64) {
            let off = strip_idx * strip_bytes;
            reader.read_exact_at(&plan.u8_part, off as u64, &mut raw_strip)?;
            stage_plain8_n64_strip_into(&raw_strip, k, &mut staged_strip)?;
            sink.write_view(&trellis_view, off, &staged_strip)?;
        }
        s_row.resize(plan.row_scales_bytes, 0);
        reader.read_exact_at(&plan.s_row_part, 0, &mut s_row)?;
        for (row, chunk) in s_row.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes(chunk.try_into().unwrap());
            ensure!(
                v.is_finite(),
                "{}: non-finite plain8 rot64 s_row[{row}] = {v}",
                plan.record_name
            );
        }
        peak_transient_bytes = peak_transient_bytes.max(s_row.len());
        sink.write_view(&trellis_view, plan.tiles_bytes, &s_row)?;

        // Unpack input signs `suh[K]` and output signs `svh[N]` to native F16 vectors.
        for (part, total, out_bytes, suffix) in [
            (&plan.in_signs_part, k, plan.input_signs_bytes, "suh"),
            (&plan.out_signs_part, n, plan.output_signs_bytes, "svh"),
        ] {
            let packed_len = usize::try_from(part.byte_length)?;
            signs_packed.resize(packed_len, 0);
            reader.read_exact_at(part, 0, &mut signs_packed)?;
            signs_f16.resize(out_bytes, 0);
            unpack_signs_f16_range_into(&signs_packed, total, 0..total, &mut signs_f16)?;
            peak_transient_bytes = peak_transient_bytes.max(out_bytes);
            sink.write_view(&format!("{}.{suffix}", plan.stem), 0, &signs_f16)?;
        }
    }
    Ok(StagingStats { peak_transient_bytes })
}

/// Diagnostic summary returned after a staging pass (zero resident data retained).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingStats {
    pub peak_transient_bytes: usize,
}

/// The reader ring and the synchronous upload window coexist. Both keep
/// their high-water mark between layers. Include generated tables and guard
/// fills even when this rank reads no projections from the snapshot.
pub(crate) fn spark_pool_mount_bytes(pool: &SparkPoolLayout) -> Result<usize> {
    struct UploadWindow(usize);
    impl Fitq2ArenaSink for UploadWindow {
        fn write_view(&mut self, _: &str, _: usize, bytes: &[u8]) -> Result<()> {
            self.0 = self.0.max(bytes.len());
            Ok(())
        }
        fn zero_view(&mut self, _: &str, _: usize, len: usize) -> Result<()> {
            self.0 = self.0.max(len.min(DEVICE_ZERO_CHUNK));
            Ok(())
        }
    }
    ensure!(!pool.layers().is_empty(), "empty Spark pool");
    let mut upload = UploadWindow(0);
    let mut ring = 0;
    for layer in pool.layers().values() {
        let mount = layer.mount();
        ring = ring.max(usize::try_from(mount.staging_bytes())?);
        // Routed conversion writes either the transformed output or the
        // stored bytes directly, never the intervening TP source rows.
        for unit in mount.units(&mut upload)? {
            upload.0 = upload.0.max(if unit.out == 0 { unit.len } else { unit.out });
        }
    }
    ring.checked_add(upload.0.min(cuteafd_ffi::SYNC_H2D_CHUNK_BYTES))
        .context("Spark pool mount staging overflow")
}

/// Stream the admitted rank into a rank-wide sink. No kernel bindings or serving handles
/// are created here. The caller retains the same coverage checks as a complete mount.
pub fn stage_spark_pool(
    pool: &SparkPoolLayout,
    sink: &mut dyn Fitq2ArenaSink,
) -> Result<StagingStats> {
    Fitq2Stager::new(pool.snapshot()).routed_rank(pool.layers().values().map(|l| l.mount()), sink)
}

impl Fitq2Stager {
    pub(crate) fn routed_rank<'a>(
        &mut self,
        layers: impl Iterator<Item = RoutedMount<'a>> + Clone,
        sink: &mut dyn Fitq2ArenaSink,
    ) -> Result<StagingStats> {
        // The host buffers are kept from layer to layer, so the largest plan covers them all.
        let planned = layers.clone().map(RoutedMount::staging_bytes).max().unwrap_or(0);
        let mut peak = 0;
        for layer in layers {
            let mut local = LayerSink { prefix: layer.prefix(), rank: sink };
            let units = layer.units(&mut local)?;
            let stats = self.run(units, &mut local).with_context(|| layer.prefix().to_owned())?;
            peak = peak.max(stats.peak_transient_bytes);
            ensure!(
                peak as u64 <= planned,
                "{}: FITQ 2.0 transient staging peak {peak} exceeded planned bound {planned}",
                layer.prefix(),
            );
        }
        Ok(StagingStats { peak_transient_bytes: peak })
    }

    /// Load one routed layer: its tables, the guards of empty tiers and every projection.
    pub fn routed_layer(&mut self, plan: &RoutedLayerStaging, sink: &mut dyn Fitq2ArenaSink) -> Result<StagingStats> {
        self.run(plan.mount().units(sink)?, sink).with_context(|| plan.layer_prefix.clone())
    }

    pub fn dense_projections(&mut self, plans: &[DenseProjectionStaging], sink: &mut dyn Fitq2ArenaSink) -> Result<StagingStats> {
        self.run(dense_units(plans)?, sink)
    }

    /// Load tensors as they are stored.
    pub fn exact_tensors(&mut self, tensors: &[ExactTensorStaging], sink: &mut dyn Fitq2ArenaSink) -> Result<StagingStats> {
        self.run(exact_units(tensors)?, sink)
    }
}

/// Load one routed layer into `sink`. A loader of several layers keeps one [`Fitq2Stager`].
pub fn stage_routed_layer(
    snapshot: &Path,
    plan: &RoutedLayerStaging,
    sink: &mut dyn Fitq2ArenaSink,
) -> Result<StagingStats> {
    Fitq2Stager::new(snapshot).routed_layer(plan, sink)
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

/// Decode `range` of a matrix on the host and upload it to `destination`, which holds exactly those rows.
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

/// Decode a whole matrix on the host into its arena view.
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

/// Load tensors as they are stored and return the host bytes this took.
pub fn stage_exact_tensors(
    snapshot: &Path,
    tensors: &[ExactTensorStaging],
    sink: &mut dyn Fitq2ArenaSink,
) -> Result<usize> {
    Ok(Fitq2Stager::new(snapshot).exact_tensors(tensors, sink)?.peak_transient_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::memory::{Tag, TEST_ARENA};
    use serde_json::json;
    use cuteafd_loader_io::formats::{
        dense_trellis::{validate_fitq_input_signs, TrellisSide},
        exl3_storage::{fitq_fixed_factor, FITQ_FQ2, FITQ_FQ3, FITQ_Q4K6, FITQ_Q_SROW_HEADER_BYTES},
        fitq2::{
            fixture::{generate_custom_checkpoint, generate_sparse_checkpoint, open_package, write_package, FixtureLinearSpec, PartSpec, EVERY_FORM},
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
                resident_accounting, DenseTileTransform, ExpertTileOrder, RoutedWordTransform,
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

    /// The bytes one routed projection must have in the arena, from the reference transforms.
    fn routed_reference(p: &cuteafd_loader_placement::formats::fitq2::RoutedProjectionSource, raw: &[u8]) -> Result<Vec<u8>> {
        let stride = p.global_shape[0] / 16;
        let planar: Vec<u8> = p.k_tile_range.clone().flat_map(|kt| {
            let start = (kt * stride + p.n_tile_range.start) * p.tile_bytes;
            raw[start..start + p.n_tile_range.len() * p.tile_bytes].iter().copied()
        }).collect();
        let mut words = planar.clone();
        match p.marker as usize {
            FITQ_Q4K6 => stage_fq6_tiles_into(&planar, &mut words)?,
            4 => stage_fq4_tiles_into(&planar, &mut words)?,
            _ => {}
        }
        if p.tile_order == ExpertTileOrder::InputMajor { return Ok(words); }
        let mut out = vec![0; words.len()];
        restage_expert_n64_major_into(&words, p.local_shape[0], p.local_shape[1], p.tile_bytes, &mut out)?;
        Ok(out)
    }

    const ROUTED_CODES: [&str; 15] = ["fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4",
        "fq4p5", "fq5", "fq5p5", "fq6"];

    /// One layer per code, most of them mixed with the next code, on one, two and four ranks and
    /// in both tile orders. Large enough for more than one job a layer.
    #[test]
    fn every_routed_code_and_split_matches_the_reference_transforms() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let layers = ROUTED_CODES.len();
        let experts = 3usize;
        let mut signs = Vec::new();
        let mut linears = Vec::new();
        for layer in 0..layers {
            signs.push((format!("L{layer}.in"), 512usize, layer as i64, layer % 2));
            for e in 0..experts {
                let code = ROUTED_CODES[layer + if layer < 11 { e % 2 } else { 0 }];
                let prefix = format!("model.layers.{layer}.mlp.experts.{e}");
                signs.push((format!("L{layer}.{e}.down"), 1024, layer as i64, layer % 2));
                for (role, shape, sign) in [("gate", [1024, 512], format!("L{layer}.in")), ("up", [1024, 512], format!("L{layer}.in")),
                    ("down", [512, 1024], format!("L{layer}.{e}.down"))] {
                    linears.push(lin(&format!("{prefix}.{role}_proj.weight"), layer as i64, role, shape, code, &sign, layer % 2));
                }
            }
        }
        let signs: Vec<_> = signs.iter().map(|(n, k, l, s)| (n.as_str(), *k, *l, *s)).collect();
        let (_, raw) = generate_custom_checkpoint(dir.path(), 2, layers, Some(Some(128)), &signs, &linears, &[]);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        // One stager for everything: buffers left over from another layer must not show.
        let mut stager = Fitq2Stager::new(dir.path());
        let mut largest = 0;
        for order in [ExpertTileOrder::InputMajor, ExpertTileOrder::N64Major] {
            for (world, rank) in [(1, 0), (2, 0), (2, 1), (4, 1), (4, 3)] {
                for (prefix, plan) in plan_routed_staging(&view, world, rank, false, false, order)? {
                    let mut sink = HostArenaSink::new(plan.arena_layout("routed")?);
                    let stats = stager.routed_layer(&plan, &mut sink)?;
                    sink.verify_complete()?;
                    largest = largest.max(plan.transient_expert_staging_bytes);
                    assert!(stats.peak_transient_bytes as u64 <= largest, "{prefix}: {} > {largest}", stats.peak_transient_bytes);
                    for p in &plan.projections {
                        let at = |view: &str, offset: usize, len: usize| -> Result<Vec<u8>> {
                            Ok(sink.view_bytes(view)?[offset..offset + len].to_vec())
                        };
                        let context = format!("{} {world}/{rank} {order:?}", p.record_name);
                        assert_eq!(at(&p.tiles_buffer, p.tiles_offset, p.tiles_bytes)?,
                            routed_reference(p, &raw[&p.weights_part.tensor_name])?, "{context}: tiles");
                        assert_eq!(at(&p.srow_buffer, p.srow_offset, p.row_scales_bytes)?,
                            raw[&p.s_row_part.tensor_name][p.s_row_range.start * 4..p.s_row_range.end * 4], "{context}: row scales");
                        for (part, n, range, places) in [
                            (&p.in_signs_part, p.global_shape[1], &p.in_sign_range, &p.in_signs_destinations),
                            (&p.out_signs_part, p.global_shape[0], &p.out_sign_range, &p.out_signs_destinations),
                        ] {
                            let all = unpack_signs_f16(&raw[&part.tensor_name], n)?;
                            for (view, offset) in places {
                                assert_eq!(at(view, *offset, range.len() * 2)?, all[range.start * 2..range.end * 2], "{context}: {view}");
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Writes a layer of `experts` gated experts of 128 x 128 matrices in fq4. Without `data` only the headers are real.
    fn one_wide_layer(dir: &Path, experts: usize, data: bool) -> BTreeMap<String, Vec<u8>> {
        let mut signs = vec![("L0.in".to_owned(), 128, 0, 0)];
        let mut linears = Vec::new();
        for e in 0..experts {
            signs.push((format!("L0.{e}.down"), 128, 0, 0));
            for (role, sign) in [("gate", "L0.in".into()), ("up", "L0.in".into()), ("down", format!("L0.{e}.down"))] {
                linears.push(lin(&format!("model.layers.0.mlp.experts.{e}.{role}_proj.weight"), 0, role, [128; 2], "fq4", &sign, 0));
            }
        }
        let signs: Vec<_> = signs.iter().map(|(n, k, l, s)| (n.as_str(), *k, *l, *s)).collect();
        if data { return generate_custom_checkpoint(dir, 1, 1, Some(Some(128)), &signs, &linears, &[]).1; }
        generate_sparse_checkpoint(dir, 1, 1, Some(Some(128)), &signs, &linears, &[]);
        BTreeMap::new()
    }

    /// A cached layer with all 512 experts is staged as the pinned one, and its last slot, 511, computes what the expert of
    /// the checkpoint does (#1775). The slot is found as the kernels find it, by the 9 bits of the slot words.
    #[test]
    fn slot_511_of_a_complete_layer_computes_its_expert() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::tile_steps;
        use cuteafd_loader_placement::formats::fitq2::{plan_partial_routed_layer_staging, plan_routed_layer_staging};
        const LAYER: &str = "model.layers.0.mlp";
        const EXPERTS: usize = 512;
        const SIDE: usize = 128;
        let order = ExpertTileOrder::InputMajor;
        let dir = tempfile::tempdir()?;
        let raw = one_wide_layer(dir.path(), EXPERTS, true);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let cached = |view: &CheckpointView, residents: usize|
            plan_partial_routed_layer_staging(view, LAYER, 1, 0, false, true, order, &Vec::from_iter(0..residents));
        let plan = cached(&view, EXPERTS)?;
        assert!(!plan.is_partial_residency() && plan.runs_ws_a8_prefill());
        assert_eq!(format!("{plan:?}"), format!("{:?}", plan_routed_layer_staging(&view, LAYER, 1, 0, false, true, order)?));
        let mut sink = HostArenaSink::new(plan.arena_layout("routed")?);
        Fitq2Stager::new(dir.path()).routed_layer(&plan, &mut sink)?;
        sink.verify_complete()?;

        /// Tiles as the checkpoint has them, row scales, and the signs of inputs and outputs in F16. The Hadamard blocks are
        /// left out: they are the same for every slot.
        struct Matrix { tiles: Vec<u8>, scales: Vec<u8>, signs: [Vec<u8>; 2] }
        let times = |matrix: &Matrix, x: &[f32]| -> Result<Vec<f32>> {
            let tiles = matrix.tiles.chunks_exact(matrix.tiles.len() / (SIDE * SIDE / 256)).map(|tile| tile_steps(4, tile)).collect::<Result<Vec<_>>>()?;
            let sign = |side: usize, at: usize| if matrix.signs[side][at * 2 + 1] >> 7 == 0 { 1.0f32 } else { -1.0 };
            Ok((0..SIDE).map(|n| {
                let sum = (0..SIDE).map(|k| tiles[k / 16 * (SIDE / 16) + n / 16][n % 16 * 16 + k % 16] * sign(0, k) * x[k]).sum::<f32>();
                sum * f32::from_le_bytes(matrix.scales[n * 4..][..4].try_into().unwrap()) * sign(1, n)
            }).collect())
        };
        let compute = |[gate, up, down]: &[Matrix; 3]| -> Result<Vec<f32>> {
            let x = (0..SIDE).map(|k| (k as f32 * 0.7).sin() * 1e-2).collect::<Vec<_>>();
            let hidden = times(gate, &x)?.iter().zip(times(up, &x)?).map(|(g, u)| g / (1.0 + (-g).exp()) * u * 1e-3).collect::<Vec<_>>();
            times(down, &hidden)
        };
        let at = |name: &str, offset: usize, bytes: usize| -> Result<Vec<u8>> { Ok(sink.view_bytes(name)?[offset..offset + bytes].to_vec()) };
        // What the slots of `expert` hold on the card, with the slot of every matrix.
        let on_card = |expert: usize| -> Result<([Matrix; 3], [usize; 3])> {
            let words = [0, 1, 2].map(|row| plan.descriptor_map[row * EXPERTS + expert] as usize);
            let matrix = |row: usize| -> Result<Matrix> {
                let (tier, slot) = (words[row] >> 9, words[row] & 511);
                let (facts, name) = (&plan.tiers[tier], format!("tier{tier}_{}", if row == 2 { "w2" } else { "w13" }));
                let place = slot + if row == 1 { facts.gate_count } else { 0 };
                let (bytes, rotation) = (SIDE * SIDE / 256 * facts.tile_bytes, SIDE * 2);
                let staged = at(&name, place * bytes, bytes)?;
                let mut tiles = vec![0; bytes];
                unstage_fq4_tiles_into(&staged, &mut tiles)?;
                let wide = at(["gate_suh", "up_suh", "down_svh"][row], expert * rotation, rotation)?;
                let narrow = at("intermediate_rotations", (expert * 3 + row) * rotation, rotation)?;
                Ok(Matrix { tiles, scales: at(&format!("{name}_srow"), facts.srow_header_bytes + place * SIDE * 4, SIDE * 4)?,
                    signs: if row == 2 { [narrow, wide] } else { [wide, narrow] } })
            };
            Ok(([matrix(0)?, matrix(1)?, matrix(2)?], words.map(|word| word & 511)))
        };
        let in_checkpoint = |expert: usize| -> Result<[Matrix; 3]> {
            let matrix = |role: &str| -> Result<Matrix> {
                let name = format!("{LAYER}.experts.{expert}.{role}_proj.weight");
                let p = plan.projections.iter().find(|p| p.record_name == name).context("no such matrix")?;
                Ok(Matrix { tiles: raw[&p.weights_part.tensor_name].clone(), scales: raw[&p.s_row_part.tensor_name].clone(),
                    signs: [unpack_signs_f16(&raw[&p.in_signs_part.tensor_name], SIDE)?, unpack_signs_f16(&raw[&p.out_signs_part.tensor_name], SIDE)?] })
            };
            Ok([matrix("gate")?, matrix("up")?, matrix("down")?])
        };
        let mut results = Vec::new();
        for expert in [0, 510, 511] {
            let (matrices, slots) = on_card(expert)?;
            assert_eq!(slots, [expert; 3]);
            let result = compute(&matrices)?;
            assert!(result.iter().all(|value| value.is_finite() && *value != 0.0), "expert {expert}");
            assert_eq!(result, compute(&in_checkpoint(expert)?)?, "expert {expert}");
            results.push(result);
        }
        assert!(results[2] != results[1] && results[2] != results[0], "the experts compute the same, so this shows nothing");

        // One expert fewer, and the last one has no slot.
        let partial = cached(&view, EXPERTS - 1)?;
        assert!(partial.is_partial_residency() && partial.resident_count() == 511);
        assert!([0, 1, 2].iter().all(|row| partial.descriptor_map[row * EXPERTS + 511] == -1));
        // A larger layer gets no 512th slot, neither as a partial layer nor as a whole one.
        let dir = tempfile::tempdir()?;
        one_wide_layer(dir.path(), EXPERTS + 1, false);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        assert_eq!(cached(&view, EXPERTS - 1)?.resident_count(), 511);
        for residents in [EXPERTS, EXPERTS + 1] {
            let refusal = cached(&view, residents).unwrap_err().to_string();
            assert!(refusal.contains(&format!("the card caches at most 511 of 513 FITQ 2.0 experts, got {residents}")), "{refusal}");
        }
        Ok(())
    }

    /// Dense matrices of two and more jobs, in every code, on both sides, whole, split and in separate output bands.
    #[test]
    fn every_dense_code_and_split_matches_the_reference_transforms() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let [n, k] = [1024usize, 8192usize];
        let codes = ["fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8"];
        let name = |code: &str| format!("model.layers.0.self_attn.{code}.weight");
        let linears: Vec<_> = codes.iter().map(|code| lin(&name(code), 0, "dense", [n, k], code, "in", 0)).collect();
        let (_, raw) = generate_custom_checkpoint(dir.path(), 1, 1, Some(Some(128)), &[("in", k, 0, 0)], &linears, &[]);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let manifest = view.fitq2().unwrap();
        for (side, rank, ranks, bands) in [
            (TrellisSide::Output, 0, 1, None), (TrellisSide::Output, 0, 2, None), (TrellisSide::Output, 1, 2, None),
            (TrellisSide::Input, 0, 1, None), (TrellisSide::Input, 0, 2, None), (TrellisSide::Input, 1, 2, None),
            (TrellisSide::Output, 0, 1, Some(vec![128..384, 640..1024])),
        ] {
            let plans = codes.iter().map(|code| plan_dense_projection(manifest, &name(code), side, rank, ranks, bands.clone()))
                .collect::<Result<Vec<_>>>()?;
            let mut sink = HostArenaSink::new(dense_staging_arena_layout("dense", &plans)?);
            let stats = stage_dense_projections(dir.path(), &plans, &mut sink)?;
            sink.verify_complete()?;
            assert!(stats.peak_transient_bytes as u64 <= dense_batch_peak_transient_bytes(&plans)?);
            for p in &plans {
                let context = format!("{} {side:?} {rank}/{ranks} {bands:?}", p.stem);
                let weights = &raw[&p.weights_part.tensor_name];
                let shard = |rank, ranks| -> Result<Vec<u8>> {
                    let mut tiles = vec![0; n * k / 256 * p.tile_bytes / ranks];
                    if p.marker == 8 { stage_dense_plain8_shard_into(weights, p.global_shape, side, rank, ranks, &mut tiles)?; }
                    else { stage_dense_packed_shard_into(p.marker, weights, p.global_shape, side, rank, ranks, &mut tiles)?; }
                    Ok(tiles)
                };
                let mut want = match &bands {
                    None => shard(rank, ranks)?,
                    Some(bands) => {
                        let whole = shard(0, 1)?;
                        let row = whole.len() / n;
                        bands.iter().flat_map(|b| whole[b.start * row..b.end * row].iter().copied()).collect()
                    }
                };
                for band in &p.output_bands { want.extend(&raw[&p.s_row_part.tensor_name][band.start * 4..band.end * 4]); }
                assert!(sink.view_bytes(&format!("{}.trellis", p.stem))? == want, "{context}: payload");
                let signs = unpack_signs_f16(&raw[&p.in_signs_part.tensor_name], k)?;
                assert_eq!(sink.view_bytes(&format!("{}.suh", p.stem))?, &signs[p.input_range.start * 2..p.input_range.end * 2], "{context}");
                let signs = unpack_signs_f16(&raw[&p.out_signs_part.tensor_name], n)?;
                let want: Vec<u8> = p.output_bands.iter().flat_map(|b| signs[b.start * 2..b.end * 2].iter().copied()).collect();
                assert_eq!(sink.view_bytes(&format!("{}.svh", p.stem))?, want, "{context}");
            }
        }
        Ok(())
    }

    /// A layer of few matrices that are each larger than a job, then one of many small ones through the same ring: the
    /// buffers of the first stay, and both the bytes and the planned memory still hold.
    #[test]
    fn a_large_layer_and_then_a_small_one_share_the_ring() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut signs = vec![("L0.in".to_owned(), 4096, 0, 0), ("L1.in".to_owned(), 1024, 1, 0)];
        let mut linears = Vec::new();
        for (layer, experts, [n, k]) in [(0i64, 1, [2048, 4096]), (1, 6, [1024, 1024])] {
            for e in 0..experts {
                let (prefix, down) = (format!("model.layers.{layer}.mlp.experts.{e}"), format!("L{layer}.{e}.down"));
                signs.push((down.clone(), n, layer, 0));
                for (role, shape, sign) in [("gate", [n, k], format!("L{layer}.in")), ("up", [n, k], format!("L{layer}.in")), ("down", [k, n], down)] {
                    linears.push(lin(&format!("{prefix}.{role}_proj.weight"), layer, role, shape, "fq6", &sign, 0));
                }
            }
        }
        let signs: Vec<_> = signs.iter().map(|(n, k, l, s)| (n.as_str(), *k, *l, *s)).collect();
        generate_custom_checkpoint(dir.path(), 1, 2, Some(Some(128)), &signs, &linears, &[]);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let plans = plan_routed_staging(&view, 1, 0, false, false, ExpertTileOrder::InputMajor)?;
        let (large, small) = (&plans["model.layers.0.mlp"], &plans["model.layers.1.mlp"]);
        let load = |stager: &mut Fitq2Stager, plan: &RoutedLayerStaging| -> Result<(Vec<u8>, usize)> {
            let mut sink = HostArenaSink::new(plan.arena_layout("routed")?);
            let stats = stager.routed_layer(plan, &mut sink)?;
            sink.verify_complete()?;
            Ok((sink.backing().to_vec(), stats.peak_transient_bytes))
        };
        let (alone, fresh) = load(&mut Fitq2Stager::new(dir.path()), small)?;
        let mut stager = Fitq2Stager::new(dir.path());
        let (_, first) = load(&mut stager, large)?;
        let (after, both) = load(&mut stager, small)?;
        assert!(after == alone, "bytes of the large layer show in the small one");
        assert!(first > fresh && both >= first, "{first} {fresh} {both}: the buffers were not kept");
        assert!(both as u64 <= large.transient_expert_staging_bytes.max(small.transient_expert_staging_bytes), "{both}");
        Ok(())
    }

    /// A read that fails in the middle of a file and an upload that fails both end the load, with other jobs waiting.
    #[test]
    fn failures_name_the_place_and_end_the_load() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut linears = Vec::new();
        for e in 0..64 {
            for (role, shape, sign) in [("gate", [2048, 1024], "in"), ("up", [2048, 1024], "in"), ("down", [1024, 2048], "down")] {
                linears.push(lin(&format!("model.layers.0.mlp.experts.{e}.{role}_proj.weight"), 0, role, shape, "fq6", sign, 0));
            }
        }
        // About 300 MB of extents without data.
        generate_sparse_checkpoint(dir.path(), 1, 1, Some(Some(128)), &[("in", 1024, 0, 0), ("down", 2048, 0, 0)], &linears, &[]);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let plans = plan_routed_staging(&view, 1, 0, false, false, ExpertTileOrder::InputMajor)?;
        let plan = &plans["model.layers.0.mlp"];

        struct Failing { left: usize, last: BTreeMap<String, usize> }
        impl Fitq2ArenaSink for Failing {
            fn write_view(&mut self, view: &str, offset: usize, _: &[u8]) -> Result<()> {
                self.left = self.left.checked_sub(1).context("the card is gone")?;
                self.last.insert(view.into(), offset);
                Ok(())
            }
            fn zero_view(&mut self, _: &str, _: usize, _: usize) -> Result<()> { Ok(()) }
        }
        let err = stage_routed_layer(dir.path(), plan, &mut Failing { left: 40, last: BTreeMap::new() }).unwrap_err();
        assert!(format!("{err:#}").contains("the card is gone"), "{err:#}");

        // The coordinator of a Spark's load goes away while its first job is written: the second isn't.
        struct Leaving { coordinator: Option<std::net::TcpStream>, worker: std::net::TcpStream, written: usize }
        impl Fitq2ArenaSink for Leaving {
            fn write_view(&mut self, _: &str, _: usize, bytes: &[u8]) -> Result<()> {
                self.written += bytes.len();
                if self.coordinator.take().is_some() { ensure!(self.worker.peek(&mut [0])? == 0); }
                Ok(())
            }
            fn zero_view(&mut self, _: &str, _: usize, _: usize) -> Result<()> { Ok(()) }
        }
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let coordinator = std::net::TcpStream::connect(listener.local_addr()?)?;
        let mut sink = Leaving { coordinator: Some(coordinator), worker: listener.accept()?.0, written: 0 };
        let watch = crate::shared::experts::load_watch::LoadWatch::new(&sink.worker)?;
        let err = stage_routed_layer(dir.path(), plan, &mut sink).unwrap_err();
        assert!(err.is::<cuteafd_transport::worker_selection::CoordinatorGone>(), "{err:#}");
        assert!(sink.written > 0 && sink.written <= cuteafd_loader_placement::formats::fitq2_jobs::STAGING_JOB_BYTES, "{}", sink.written);
        drop(watch);

        // The file ends within the matrix that is stored last. Whichever part misses bytes first in plan order is
        // named, every time.
        let victim = plan.projections.iter().map(|p| &p.weights_part).max_by_key(|p| p.byte_offset).unwrap();
        let end = victim.byte_offset + victim.byte_length / 2;
        File::options().write(true).open(dir.path().join(&victim.shard))?.set_len(end)?;
        let missing = plan.projections.iter().flat_map(|p| [&p.weights_part, &p.s_row_part, &p.in_signs_part, &p.out_signs_part])
            .find(|p| p.byte_offset + p.byte_length > end).unwrap();
        let mut sink = Failing { left: usize::MAX, last: BTreeMap::new() };
        let mut load = || format!("{:#}", stage_routed_layer(dir.path(), plan, &mut sink).unwrap_err());
        let err = load();
        assert!(err.contains(&format!("model.layers.0.mlp: reading {} from {}", missing.tensor_name, missing.shard)), "{err}");
        assert_eq!(load(), err);

        std::fs::remove_file(dir.path().join(&victim.shard))?;
        let err = format!("{:#}", stage_routed_layer(dir.path(), plan, &mut sink).unwrap_err());
        assert!(err.contains("opening FITQ 2.0 shard") && err.contains(&victim.shard), "{err}");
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
                    sink.verify_complete()?;
                    let planned_transient = dense_batch_peak_transient_bytes(&plans)?;
                    assert!(
                        stats.peak_transient_bytes as u64 <= planned_transient,
                        "dense transient {} exceeded planned bound {planned_transient}",
                        stats.peak_transient_bytes
                    );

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
                    sink.verify_complete()?;
                    assert!(
                        stats.peak_transient_bytes as u64 <= layer_plan.transient_expert_staging_bytes,
                        "{prefix}: transient {} exceeded bound {}",
                        stats.peak_transient_bytes,
                        layer_plan.transient_expert_staging_bytes
                    );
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
            assert!(exact_peak as u64 <= exact_acc.peak_transient_staging_bytes);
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
        assert!(stats.peak_transient_bytes > 0);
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
        assert_eq!(layer_plan.tiers.iter().map(|tier| tier.tile_bytes).collect::<Vec<_>>(), [FITQ2_FQ6_TILE_BYTES]);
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

    #[test]
    fn stage_plain8_rot64_round_trips_packed_tiles_scales_and_signs_in_host_arena() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::{
            plain8_rot64_payload_bytes, plain8_rot64_tiles_bytes, unstage_plain8_n64_tiles_into,
            unpack_signs_f16_into,
        };
        use cuteafd_loader_io::formats::fitq2::fixture::{
            linear_record, signs_record, write_package,
        };
        use cuteafd_loader_placement::formats::fitq2::plan_plain8_rot64_staging;
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};

        let dir = tempfile::tempdir()?;
        let (n, k) = (192usize, 256usize); // 3 N64 strips, K%128==0, N%64==0
        let tensor_name = "model.language_model.layers.0.self_attn.kv_a_proj_with_mqa.weight";
        let sign_in = "L0.in.core.k256";
        let (sign_rec, sign_parts) = signs_record(k, 128, 17);
        let (mut lin_rec, lin_parts) = linear_record("plain8", [n, k], [128, 64], sign_in, 99);
        lin_rec["role"] = serde_json::json!("core");
        let raw_u8 = lin_parts.iter().find(|p| p.0 == "u8").unwrap().3.clone();
        let raw_s_row = lin_parts.iter().find(|p| p.0 == "s_row").unwrap().3.clone();
        let raw_in_bits = sign_parts[0].3.clone();
        let raw_out_bits = lin_parts.iter().find(|p| p.0 == "out_signs").unwrap().3.clone();

        let cfg = serde_json::json!({
            "model_type": "glm_loop",
            "quantization_config": {
                "quant_method": "fitq",
                "version": "2.0.1",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json",
            },
            "text_config": {"num_hidden_layers": 2},
        });
        write_package(
            dir.path(),
            cfg,
            vec![
                (sign_in, 0, (sign_rec, sign_parts)),
                (tensor_name, 0, (lin_rec, lin_parts)),
            ],
            |m| {
                m["meta"]["names"] = serde_json::json!({
                    "embedding": "model.language_model.embed_tokens.weight",
                    "head": "lm_head.weight",
                    "layers": "model.language_model.layers",
                    "experts": "mlp.experts",
                });
            },
        );
        let view = CheckpointView::select_with_native_non128(dir.path(), CoreView::Original, true)?;
        let planned = plan_plain8_rot64_staging(&view, |_| true)?;
        assert_eq!(planned.len(), 1);
        let item = &planned[0];
        let layout = WeightArenaLayout::new("test/plain8_rot64", item.arena_regions())?;
        let mut sink = HostArenaSink::new(layout);
        stage_plain8_rot64(dir.path(), &planned, &mut sink)?;
        sink.verify_complete()?;

        let trellis = sink.view_bytes(&format!("{}.trellis", item.stem))?;
        let suh = sink.view_bytes(&format!("{}.suh", item.stem))?;
        let svh = sink.view_bytes(&format!("{}.svh", item.stem))?;
        assert_eq!(trellis.len(), plain8_rot64_payload_bytes(k, n)?);
        let tiles_len = plain8_rot64_tiles_bytes(k, n)?;
        assert_eq!(&trellis[tiles_len..], raw_s_row.as_slice());

        // Round-trip all N64-major lane-order tiles back to row-major u8 and compare byte-for-byte.
        let mut recovered = vec![0u8; n * k];
        unstage_plain8_n64_tiles_into(&trellis[..tiles_len], k, n, &mut recovered)?;
        assert_eq!(recovered, raw_u8, "plain8 rot64 tile round-trip mismatch");
        let mut expected_suh = vec![0u8; k * 2];
        unpack_signs_f16_into(&raw_in_bits, k, &mut expected_suh)?;
        let mut expected_svh = vec![0u8; n * 2];
        unpack_signs_f16_into(&raw_out_bits, n, &mut expected_svh)?;
        assert_eq!(suh, expected_suh.as_slice());
        assert_eq!(svh, expected_svh.as_slice());

        // Non-finite s_row (NaN, +Inf, -Inf) must fail closed on mount staging.
        for (label, bad_scale) in [
            ("NaN", f32::NAN),
            ("+Inf", f32::INFINITY),
            ("-Inf", f32::NEG_INFINITY),
        ] {
            let bad_dir = tempfile::tempdir()?;
            let (s_rec, s_parts) = signs_record(k, 128, 17);
            let (mut l_rec, mut l_parts) = linear_record("plain8", [n, k], [128, 64], sign_in, 99);
            l_rec["role"] = serde_json::json!("core");
            let s_row_part = l_parts.iter_mut().find(|p| p.0 == "s_row").unwrap();
            s_row_part.3[12..16].copy_from_slice(&bad_scale.to_le_bytes());
            let bad_cfg = serde_json::json!({
                "model_type": "glm_loop",
                "quantization_config": {
                    "quant_method": "fitq",
                    "version": "2.0.1",
                    "tile_order": "input_major",
                    "manifest": "fitq_manifest.json",
                },
                "text_config": {"num_hidden_layers": 2},
            });
            write_package(
                bad_dir.path(),
                bad_cfg,
                vec![
                    (sign_in, 0, (s_rec, s_parts)),
                    (tensor_name, 0, (l_rec, l_parts)),
                ],
                |m| {
                    m["meta"]["names"] = serde_json::json!({
                        "embedding": "model.language_model.embed_tokens.weight",
                        "head": "lm_head.weight",
                        "layers": "model.language_model.layers",
                        "experts": "mlp.experts",
                    });
                },
            );
            let bad_view =
                CheckpointView::select_with_native_non128(bad_dir.path(), CoreView::Original, true)?;
            let bad_planned = plan_plain8_rot64_staging(&bad_view, |_| true)?;
            let bad_layout =
                WeightArenaLayout::new("test/plain8_rot64_bad", bad_planned[0].arena_regions())?;
            let mut bad_sink = HostArenaSink::new(bad_layout);
            let err = stage_plain8_rot64(bad_dir.path(), &bad_planned, &mut bad_sink)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("non-finite"),
                "stage_plain8_rot64 must reject {label} s_row, got: {err}"
            );
        }
        Ok(())
    }

    fn build_ragged_dir(
        blocks: &[usize],
        corrupt_e1_srow: Option<f32>,
    ) -> Result<(tempfile::TempDir, BTreeMap<String, Vec<u8>>)> {
        use crate::shared::experts::service::sparknest_namespace;
        use cuteafd_loader_io::formats::fitq2::{fixture::{linear_record, signs_record}, RAGGED_FEATURE};

        let make_pos_srow = |n: usize, seed: u32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for i in 0..n {
                let val = 0.0625f32 + (((i as u32 + seed * 13) % 63) as f32) * 0.03125;
                out.extend_from_slice(&val.to_le_bytes());
            }
            out
        };

        let nemochonk_cfg = json!({
            "dim": 256,
            "n_layers": 6,
            "hybrid_layer_pattern": "M-M*EM",
            "gdp": {},
            "residual": { "wide_residual": {} },
            "moe": { "expert_latent_dim": 256, "expert_hidden_dim": 512, "num_experts": blocks.len() },
            "quantization_config": {
                "quant_method": "fitq",
                "version": "2.0",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json",
            }
        });

        let dir = tempfile::tempdir()?;
        let codes = ["fq2p5", "fq4", "fq6", "fq4"];
        let mut raw = BTreeMap::<String, Vec<u8>>::new();
        let mut recs = Vec::new();
        let (in_rec, in_parts) = signs_record(256, 128, 100);
        raw.insert("L3.in.gu".into(), in_parts[0].3.clone());
        recs.push(("L3.in.gu".to_owned(), 3i64, (in_rec, in_parts)));

        for (e, &n_e) in blocks.iter().enumerate() {
            let code = codes[e % codes.len()];
            let inter = n_e * 128;
            let down_sign = format!("L3.in.e{e}.down");
            let (ds_rec, ds_parts) = signs_record(inter, 128, 200 + e as u32);
            raw.insert(down_sign.clone(), ds_parts[0].3.clone());
            recs.push((down_sign.clone(), 3, (ds_rec, ds_parts)));

            let gu_name = format!("layers.3.experts.{e}.gate_up");
            let (gu_rec, mut gu_parts) = linear_record(code, [inter, 256], [128, 128], "L3.in.gu", 300 + e as u32 * 2);
            let mut gu_srow = make_pos_srow(inter, 10 + e as u32);
            if e == 1 {
                if let Some(bad) = corrupt_e1_srow {
                    // Put the bad scale inside rank 0's real slice (row 4 of expert 1).
                    gu_srow[16..20].copy_from_slice(&bad.to_le_bytes());
                }
            }
            gu_parts.iter_mut().find(|p| p.0 == "s_row").unwrap().3 = gu_srow.clone();
            raw.insert(format!("{gu_name}.streams"), gu_parts.iter().find(|p| p.0 == "streams").unwrap().3.clone());
            raw.insert(format!("{gu_name}.s_row"), gu_srow);
            raw.insert(format!("{gu_name}.out_signs"), gu_parts.iter().find(|p| p.0 == "out_signs").unwrap().3.clone());
            recs.push((gu_name, 3, (gu_rec, gu_parts)));

            let dn_name = format!("layers.3.experts.{e}.down");
            let (dn_rec, mut dn_parts) = linear_record(code, [256, inter], [128, 128], &down_sign, 301 + e as u32 * 2);
            let dn_srow = make_pos_srow(256, 40 + e as u32);
            dn_parts.iter_mut().find(|p| p.0 == "s_row").unwrap().3 = dn_srow.clone();
            raw.insert(format!("{dn_name}.streams"), dn_parts.iter().find(|p| p.0 == "streams").unwrap().3.clone());
            raw.insert(format!("{dn_name}.s_row"), dn_srow);
            raw.insert(format!("{dn_name}.out_signs"), dn_parts.iter().find(|p| p.0 == "out_signs").unwrap().3.clone());
            recs.push((dn_name, 3, (dn_rec, dn_parts)));
        }

        let names: Vec<String> = recs.iter().map(|(n, _, _)| n.clone()).collect();
        let borrowed: Vec<(&str, i64, (serde_json::Value, Vec<PartSpec>))> = names
            .iter()
            .zip(recs.into_iter())
            .map(|(n, (_, l, p))| (n.as_str(), l, p))
            .collect();
        write_package(dir.path(), nemochonk_cfg, borrowed, |root| {
            root["meta"]["names"] = json!({
                "embedding": "tok_embeddings.weight",
                "head": "output.weight",
                "layers": "layers.",
                "experts": "experts",
            });
            root["meta"]["required_features"] = json!([RAGGED_FEATURE]);
            root["meta"][RAGGED_FEATURE] = json!({
                "block": 128,
                "align_blocks": 1,
                "layers": { "3": { "full_blocks": 4, "blocks": blocks.to_vec() } }
            });
        });
        sparknest_namespace(dir.path())?;
        Ok((dir, raw))
    }

    // Literal (global expert, first block, end block) by local slot. Check the plan
    // against these slices before using its ranges in the raw shard reference.
    fn check_compact(
        plan: &RoutedLayerStaging,
        sink: &HostArenaSink,
        raw: &BTreeMap<String, Vec<u8>>,
        slices: &[(usize, usize, usize)],
    ) -> Result<()> {
        assert!(plan.is_ragged());
        assert_eq!(plan.experts, slices.len());
        assert_eq!(plan.projections.len(), 2 * slices.len());
        for p in &plan.projections {
            let (global, start, end) = slices[p.expert];
            let down = p.kind.is_down();
            let name = if down { "down" } else { "gate_up" };
            let record = format!("layers.3.experts.{global}.{name}");
            assert_eq!(p.record_name, record);
            let tiles = start * 8..end * 8;
            let rows = start * 128..end * 128;
            assert_eq!(p.k_tile_range, if down { tiles.clone() } else { 0..16 }, "{record}");
            assert_eq!(p.n_tile_range, if down { 0..16 } else { tiles }, "{record}");
            assert_eq!(p.s_row_range, if down { 0..256 } else { rows.clone() }, "{record}");
            assert_eq!(p.in_sign_range, if down { rows.clone() } else { 0..256 }, "{record}");
            assert_eq!(p.out_sign_range, if down { 0..256 } else { rows }, "{record}");
            let got = &sink.view_bytes(&p.tiles_buffer)?[p.tiles_offset..p.tiles_offset + p.tiles_bytes];
            if start == end {
                assert!(got.is_empty(), "{record}");
            } else {
                let expected = routed_reference(p, &raw[&format!("{record}.streams")])?;
                assert_eq!(got, expected.as_slice(), "{record}: compact tiles");
            }
            let scales = &sink.view_bytes(&p.srow_buffer)?[p.srow_offset..p.srow_offset + p.row_scales_bytes];
            assert_eq!(scales, &raw[&format!("{record}.s_row")][p.s_row_range.start * 4..p.s_row_range.end * 4],
                "{record}: compact scales");
        }
        Ok(())
    }

    #[test]
    fn ragged_spark_ep3_tp2_empty_compact_slice_is_admitted_and_pushed() -> Result<()> {
        use crate::shared::{
            experts::exl3::fitq2::verify_fitq2_layer_identity,
            memory::{push_exl3::Fitq2RankPlan, push_fitq2::check_landing_at},
        };
        use cuteafd_loader_placement::{formats::fitq2::plan_routed_layer_staging_ep, V41Exl3Layer};

        // Group 1 owns global experts 1 and 4 in a bank compiled for three. The
        // single block of expert 1 goes to TP rank 1, despite its local slot 0.
        let (dir, raw) = build_ragged_dir(&[3, 1, 3, 3, 2, 3, 3], None)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let split = cuteafd_core::tp_units::fitq_spark_split(6, 512)?;
        assert_eq!((split.ep, split.tp), (3, 2));
        for (rank, slices) in [
            (2, [(1, 0, 0), (4, 0, 1)]),
            (3, [(1, 0, 1), (4, 1, 2)]),
        ] {
            let (ep_rank, tp_rank) = split.rank_coords(rank)?;
            let plan = plan_routed_layer_staging_ep(
                &view, "layers.3", split.tp, tp_rank, split.ep, ep_rank, true, true,
                ExpertTileOrder::InputMajor,
            )?;
            verify_fitq2_layer_identity(V41Exl3Layer::Backbone(3), &plan, Some(&view))?;
            assert_eq!(plan.global_to_combined, [0, 1, -1]);
            let layout = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
                V41Exl3Layer::Backbone(3), &plan,
            )?;
            let export = crate::shared::experts::cache::build_fitq2_spark_export_spec(
                &layout, ExpertTileOrder::InputMajor,
            )?;
            assert_eq!(export.total_experts, 7);
            assert_eq!(export.experts.iter().map(|e| e.expert_id).collect::<Vec<_>>(), [1, 4]);
            assert_eq!(export.experts[0].total_bytes == 0, tp_rank == 0);
            assert!(export.experts[1].total_bytes > 0);
            let blocks = tp_rank as i32;
            assert_eq!(plan.ragged_map.as_deref(), Some([0, 0, blocks, 1, blocks, 1].as_slice()));
            // Both 256-element down scale vectors survive on the empty side.
            // FC1 scales and tiles only cover real blocks. A 128x256 block has
            // 128 tiles, each 80 B for expert 4 (fq2p5) or 128 B for expert 1 (fq4).
            assert_eq!(plan.matrix_bytes.tiles, 2 * 128 * (80 + 128 * tp_rank as u64));
            assert_eq!(plan.matrix_bytes.row_scales, (2 * 256 + (1 + tp_rank as u64) * 128) * 4);
            assert_eq!(plan.empty_tier_guard_bytes, if tp_rank == 0 { 3 * 16 } else { 0 });
            let budget = usize::try_from(plan.arena_bytes)?;
            let admitted = Fitq2RankPlan::new(&[(3, &plan)], split.world, rank, 7, budget)?;
            assert_eq!(admitted.resident_bytes, plan.arena_bytes);
            assert!(Fitq2RankPlan::new(&[(3, &plan)], split.world, rank, 7, budget - 1).is_err());

            let mut sink = HostArenaSink::new(plan.arena_layout("routed")?);
            stage_routed_layer(dir.path(), &plan, &mut sink)?;
            sink.verify_complete()?;
            check_compact(&plan, &sink, &raw, &slices)?;
            if tp_rank == 0 {
                // Both intermediate rotation rows of slot 0 have a fixed stride.
                assert!(sink.view_bytes("intermediate_rotations")?[..2 * 256 * 2].iter().all(|&b| b == 0));
            }
            check_landing_at(dir.path(), dir.path(), &[plan], &library)?;
        }

        // Near-full layers lack a compact map. Every TP rank needs a real tile
        // for padding. Two blocks suffice here even though six Sparks participate.
        for kept in [1, 2] {
            let mut blocks = [4; 16];
            blocks[1] = kept;
            let (dir, _) = build_ragged_dir(&blocks, None)?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            for tp in 0..split.tp {
                let result = plan_routed_layer_staging_ep(
                    &view, "layers.3", split.tp, tp, split.ep, 1, true, true,
                    ExpertTileOrder::InputMajor,
                );
                if kept < split.tp {
                    let err = result.unwrap_err();
                    assert!(format!("{err:#}").contains("0 blocks"), "{err:#}");
                } else {
                    assert!(!result?.is_ragged());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn spark_pool_mount_and_push_pack_survivors_from_original_tp_rows() -> Result<()> {
        use crate::shared::memory::push_fitq2::{RoutedPush, landed_image, register_spark_receiver};
        use cuteafd_loader_placement::{
            formats::fitq2::{RoutedPushSource, plan_routed_layer_staging, spark_pool_layout},
            push_load::{builder::Builder, fitq2_pool_push_load},
        };
        register_spark_receiver();
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        // 95% kept. Expert 1 uses a different TP source split from expert 0.
        // Removing 0 and 3 moves later slots within two different tiers.
        let blocks = [3, 3, 4, 4, 4, 4, 4, 4, 4, 4];
        let (dir, _) = build_ragged_dir(&blocks, None)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        for (rank, order) in [(0, ExpertTileOrder::InputMajor), (1, ExpertTileOrder::N64Major)] {
            let full = plan_routed_layer_staging(&view, "layers.3", 2, rank, true, false, order)?;
            let mut original = HostArenaSink::new(full.arena_layout("full")?);
            stage_routed_layer(dir.path(), &full, &mut original)?;
            original.verify_complete()?;
            let mount = |removed: &[usize]| -> Result<HostArenaSink> {
                let card_only = removed.iter().map(|&e| (3, e)).collect();
                let pool = spark_pool_layout(&view, 2, rank, order, blocks.len(), &[3], &card_only)?;
                let mut sink = HostArenaSink::new(pool.arena().clone());
                let stats = stage_spark_pool(&pool, &mut sink)?;
                assert_eq!(stats.peak_transient_bytes == 0, removed.len() == blocks.len());
                sink.verify_complete()?;
                let push = RoutedPush::from_source(RoutedPushSource::pool(&pool), 0)?;
                assert_eq!(push.tail_bytes() == 0, removed.len() == blocks.len());
                let mut builder = Builder::new(dir.path(), vec![(push.device_bytes() + push.tail_bytes()) as u64]);
                let wrong = push.append(&mut builder, &dir.path().join("other")).unwrap_err();
                assert!(wrong.to_string().contains("Spark pool snapshot changed"));
                assert_eq!(fitq2_pool_push_load(&pool)?, Some(push.spark_load(dir.path())?));
                let image = landed_image(dir.path(), dir.path(), &push, &library)?;
                ensure!(image == sink.backing(), "rank {rank} push differs from mount after removing {removed:?}");
                Ok(sink)
            };
            let complete = mount(&[])?;
            assert_eq!(original.backing(), complete.backing());

            let removed = [0, 3];
            let packed = mount(&removed)?;
            for p in &full.projections {
                if removed.contains(&p.expert) {
                    continue;
                }
                let earlier = full.projections.iter().filter(|q| {
                    q.kind == p.kind && q.tier_index == p.tier_index
                        && q.tier_slot < p.tier_slot && removed.contains(&q.expert)
                }).count();
                for (name, at, len) in [
                    (&p.tiles_buffer, p.tiles_offset, p.tiles_bytes),
                    (&p.srow_buffer, p.srow_offset, p.row_scales_bytes),
                ] {
                    let dest = at - earlier * len;
                    assert_eq!(
                        &packed.view_bytes(&format!("layers.3.{name}"))?[dest..dest + len],
                        &original.view_bytes(name)?[at..at + len],
                        "rank {rank} {} {name}", p.record_name,
                    );
                }
            }
            for name in ["global_to_combined", "dummy_scales", "unit_scales"] {
                assert_eq!(packed.view_bytes(&format!("layers.3.{name}"))?, original.view_bytes(name)?);
            }
            for name in ["up_suh", "down_svh", "intermediate_rotations"] {
                let src = original.view_bytes(name)?;
                let dst = packed.view_bytes(&format!("layers.3.{name}"))?;
                let row = src.len() / blocks.len();
                assert_eq!(dst.len(), src.len());
                for (e, bytes) in dst.chunks_exact(row).enumerate() {
                    if removed.contains(&e) && !(e == 0 && name == "up_suh") {
                        assert!(bytes.iter().all(|&b| b == 0));
                    } else {
                        assert_eq!(bytes, &src[e * row..(e + 1) * row]);
                    }
                }
            }
            let cold = mount(&(0..blocks.len()).collect::<Vec<_>>())?;
            assert!(cold.view_bytes("layers.3.descriptor_map")?.iter().all(|&b| b == 0xff));
            assert!(cold.view_bytes("layers.3.up_suh")?.iter().all(|&b| b == 0));
        }
        Ok(())
    }

    /// Verify MUST 1 (per-rank ragged split FIRST using `global_e % TP`) and MUST 2
    /// (trailing zero-fill AFTER splitting: `0.0_f32` `s_row`, copy of a real staged tile
    /// of the same code, and `+1.0_f16` (`0x3c00`) intermediate signs) for both `InputMajor`
    /// and `N64Major`, across planar (`fq2p5`), `fq4`, and `fq6`, plus fail-closed checks
    /// for bad real `s_row` and SparkNest push parity, including empty compact rank slices.
    #[test]
    fn ragged_must1_split_first_and_must2_trailing_zero_fill_both_tile_orders() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::SIGN_POS_F16_BITS;
        use cuteafd_loader_placement::formats::fitq2::{plan_routed_layer_staging, plan_routed_layer_staging_ep};
        use crate::shared::memory::push_fitq2::check_landing_at;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let push = |dir: &std::path::Path, plan: &RoutedLayerStaging| {
            check_landing_at(dir, dir, std::slice::from_ref(plan), &library)
        };

        // 10 experts with blocks = [3, 3, 4, ..., 4], full_blocks = 4 -> 38/40 = 95.0% >= 95% (`ZeroFilledFull`),
        // TP = 2 (local_intermediate = 256 = 2 blocks):
        //   e=0 (n_e=3): rank 0 -> blocks 0..2 (no fill), rank 1 -> block 2..3 (+1 zero block)
        //   e=1 (n_e=3): rank 0 -> block 0..1 (+1 zero block), rank 1 -> blocks 1..3 (no fill)
        //   e>=2 (n_e=4): rank 0 -> blocks 0..2 (no fill), rank 1 -> blocks 2..4 (no fill)
        let filled_blocks = [3usize, 3, 4, 4, 4, 4, 4, 4, 4, 4];
        let (dir, raw) = build_ragged_dir(&filled_blocks, None)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let mut stager = Fitq2Stager::new(dir.path());

        for order in [ExpertTileOrder::InputMajor, ExpertTileOrder::N64Major] {
            for rank in [0usize, 1] {
                let plan = plan_routed_layer_staging(&view, "layers.3", 2, rank, false, true, order)?;
                assert!(!plan.gated);
                assert!(!plan.is_ragged(), "95.0% kept width must stay ZeroFilledFull");
                assert!(plan.ragged_map.is_none());
                assert_eq!(plan.local_intermediate, 256);
                let mut emitted_tables = Vec::new();
                routed_initial_words(&plan, |name, _| {
                    emitted_tables.push(name.to_owned());
                    Ok(())
                })?;
                assert!(!emitted_tables.iter().any(|n| n == "ragged_map"));

                push(dir.path(), &plan)?;
                let mut sink = HostArenaSink::new(plan.arena_layout("routed")?);
                stager.routed_layer(&plan, &mut sink)?;
                sink.verify_complete()?;

                for p in &plan.projections {
                    // Literal expected (start_blocks, count_blocks, want_fill) per (expert, rank) —
                    // never derived from `RaggedExpertShard::for_expert` or `p.*_range`.
                    let (exp_start_blocks, exp_count_blocks, want_fill) = match (p.expert, rank) {
                        (0, 0) => (0usize, 2usize, false),
                        (0, 1) => (2usize, 1usize, true),
                        (1, 0) => (0usize, 1usize, true),
                        (1, 1) => (1usize, 2usize, false),
                        (_, 0) => (0usize, 2usize, false),
                        (_, 1) => (2usize, 2usize, false),
                        _ => unreachable!(),
                    };
                    let exp_tile_range = (exp_start_blocks * 8)..((exp_start_blocks + exp_count_blocks) * 8);
                    let exp_elem_range = (exp_start_blocks * 128)..((exp_start_blocks + exp_count_blocks) * 128);
                    let is_down = p.kind.is_down();
                    assert_eq!(p.has_trailing_zero_fill(), want_fill, "{} rank={rank} {order:?}", p.record_name);
                    if is_down {
                        assert_eq!(p.k_tile_range, exp_tile_range, "{} rank={rank}: k_tile_range", p.record_name);
                        assert_eq!(p.n_tile_range, 0..16, "{} rank={rank}: n_tile_range", p.record_name);
                        assert_eq!(p.s_row_range, 0..256, "{} rank={rank}: s_row_range", p.record_name);
                        assert_eq!(p.in_sign_range, exp_elem_range, "{} rank={rank}: in_sign_range", p.record_name);
                        assert_eq!(p.out_sign_range, 0..256, "{} rank={rank}: out_sign_range", p.record_name);
                    } else {
                        assert_eq!(p.k_tile_range, 0..16, "{} rank={rank}: k_tile_range", p.record_name);
                        assert_eq!(p.n_tile_range, exp_tile_range, "{} rank={rank}: n_tile_range", p.record_name);
                        assert_eq!(p.s_row_range, exp_elem_range, "{} rank={rank}: s_row_range", p.record_name);
                        assert_eq!(p.in_sign_range, 0..256, "{} rank={rank}: in_sign_range", p.record_name);
                        assert_eq!(p.out_sign_range, exp_elem_range, "{} rank={rank}: out_sign_range", p.record_name);
                    }

                    let got_tiles = &sink.view_bytes(&p.tiles_buffer)?[p.tiles_offset..p.tiles_offset + p.tiles_bytes];
                    let got_srow = &sink.view_bytes(&p.srow_buffer)?[p.srow_offset..p.srow_offset + p.row_scales_bytes];
                    let raw_streams = &raw[&format!("{}.streams", p.record_name)];
                    let raw_srow = &raw[&format!("{}.s_row", p.record_name)];

                    let stride_tiles = p.global_shape[0] / 16;
                    let real_k = p.k_tile_range.len();
                    let real_n = p.n_tile_range.len();
                    let local_k = p.local_shape[1] / 16;
                    let local_n = p.local_shape[0] / 16;
                    let tile = p.tile_bytes;

                    // Stage a single raw tile at (k_abs, n_abs) with the reference word transform.
                    let stage_one = |k_abs: usize, n_abs: usize| -> Result<Vec<u8>> {
                        let off = (k_abs * stride_tiles + n_abs) * tile;
                        let planar = &raw_streams[off..off + tile];
                        let mut out = planar.to_vec();
                        match p.marker as usize {
                            FITQ_Q4K6 => stage_fq6_tiles_into(planar, &mut out)?,
                            4 => stage_fq4_tiles_into(planar, &mut out)?,
                            _ => {}
                        }
                        Ok(out)
                    };
                    let fill_tile = stage_one(p.k_tile_range.start, p.n_tile_range.start)?;
                    assert!(fill_tile.iter().any(|&b| b != 0), "fill tile must be a real non-zero tile");

                    // Check every single tile position (both real and filled) in InputMajor & N64Major!
                    for kt in 0..local_k {
                        for nt in 0..local_n {
                            let expected_tile = if kt < real_k && nt < real_n {
                                stage_one(p.k_tile_range.start + kt, p.n_tile_range.start + nt)?
                            } else {
                                fill_tile.clone()
                            };
                            let dst_off = match order {
                                ExpertTileOrder::InputMajor => (kt * local_n + nt) * tile,
                                ExpertTileOrder::N64Major => (((nt / 4) * local_k + kt) * 4 + (nt % 4)) * tile,
                            };
                            assert_eq!(
                                &got_tiles[dst_off..dst_off + tile],
                                expected_tile.as_slice(),
                                "{} rank={rank} {order:?} tile ({kt},{nt}) mismatch (real={real_k}x{real_n})",
                                p.record_name
                            );
                        }
                    }

                    // Check s_row: real rows match exact source; filled up rows are exact 0.0_f32!
                    let real_srow_bytes = p.s_row_range.len() * 4;
                    assert_eq!(
                        &got_srow[..real_srow_bytes],
                        &raw_srow[p.s_row_range.start * 4..p.s_row_range.end * 4],
                        "{} rank={rank}: real s_row mismatch",
                        p.record_name
                    );
                    if !is_down && want_fill {
                        assert_eq!(real_srow_bytes, 128 * 4);
                        assert_eq!(got_srow.len(), 256 * 4);
                        assert!(
                            got_srow[real_srow_bytes..].iter().all(|&b| b == 0),
                            "{} rank={rank}: trailing s_row must be exact 0.0_f32",
                            p.record_name
                        );
                    } else {
                        assert_eq!(real_srow_bytes, got_srow.len());
                    }

                    // Check signs: real signs match exact unpacked bits; trailing sign tail is +1.0_f16 (0x3c00)!
                    let pos_f16 = SIGN_POS_F16_BITS.to_le_bytes();
                    for (raw_bits, total, range, bytes, dests, tag) in [
                        (&raw[&p.sign_in_record], p.global_shape[1], &p.in_sign_range, p.input_signs_bytes, &p.in_signs_destinations, "in_signs"),
                        (&raw[&format!("{}.out_signs", p.record_name)], p.global_shape[0], &p.out_sign_range, p.output_signs_bytes, &p.out_signs_destinations, "out_signs"),
                    ] {
                        let unpacked = unpack_signs_f16(raw_bits, total)?;
                        let real_sign_bytes = range.len() * 2;
                        for (view_name, offset) in dests {
                            let got = &sink.view_bytes(view_name)?[*offset..*offset + bytes];
                            assert_eq!(&got[..real_sign_bytes], &unpacked[range.start * 2..range.end * 2], "{} {tag} real", p.record_name);
                            for slot in got[real_sign_bytes..].chunks_exact(2) {
                                assert_eq!(slot, pos_f16, "{} {tag} trailing fill must be +1.0_f16", p.record_name);
                            }
                        }
                    }
                }
            }
        }

        // Negative: validate_fitq_row_scale still rejects bad real scales (0.0, -1.0, subnormal, NaN)
        // on trailing-filled experts!
        for (label, bad_scale) in [
            ("zero", 0.0f32),
            ("negative", -0.5f32),
            ("subnormal", f32::from_bits(1)),
            ("nan", f32::NAN),
        ] {
            let (bad_dir, _) = build_ragged_dir(&filled_blocks, Some(bad_scale))?;
            let bad_view = CheckpointView::select(bad_dir.path(), CoreView::Original)?;
            let plan = plan_routed_layer_staging(&bad_view, "layers.3", 2, 0, false, true, ExpertTileOrder::InputMajor)?;
            assert!(!plan.is_ragged());
            let err = push(bad_dir.path(), &plan).expect_err("invalid pushed s_row");
            assert!(format!("{err:#}").contains("not normal and positive"), "{label}: {err:#}");
            let mut sink = HostArenaSink::new(plan.arena_layout("routed")?);
            let err = stage_routed_layer(bad_dir.path(), &plan, &mut sink)
                .err()
                .unwrap_or_else(|| panic!("expected validate_fitq_row_scale to reject {label} real s_row"));
            assert!(
                format!("{err:#}").contains("not normal and positive"),
                "{label}: unexpected error {err:#}"
            );
        }

        // Negative: n_e < world (zero-block rank slice) fails closed on BOTH rank 0 and rank 1
        // when the layer stays ZeroFilledFull (>=95% kept width: 61/64 = 95.3%).
        let zero_block_filled = [1usize, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4];
        let (zero_block_dir, _) = build_ragged_dir(&zero_block_filled, None)?;
        let zero_block_view = CheckpointView::select(zero_block_dir.path(), CoreView::Original)?;
        for rank in [0usize, 1] {
            let err = plan_routed_layer_staging(&zero_block_view, "layers.3", 2, rank, false, true, ExpertTileOrder::InputMajor)
                .err()
                .unwrap_or_else(|| panic!("n_e=1 across TP2 rank={rank} must fail closed on ZeroFilledFull"));
            assert!(format!("{err:#}").contains("0 blocks"), "rank={rank}: {err:#}");
        }

        // Six Sparks split four 128-neuron blocks as EP3 x TP2. Each expert keeps
        // three blocks. Group 1 owns global 1 and 4, whose parity is reversed in
        // local slots 0 and 1, so a local-index split puts both odd blocks on the wrong rank.
        let (six, raw) = build_ragged_dir(&[3; 6], None)?;
        let view = CheckpointView::select(six.path(), CoreView::Original)?;
        for (rank, slices) in [
            [(0, 0, 2), (3, 0, 1)], [(0, 2, 3), (3, 1, 3)],
            [(1, 0, 1), (4, 0, 2)], [(1, 1, 3), (4, 2, 3)],
            [(2, 0, 2), (5, 0, 1)], [(2, 2, 3), (5, 1, 3)],
        ].iter().enumerate() {
            let plan = plan_routed_layer_staging_ep(&view, "layers.3", 2, rank % 2, 3, rank / 2,
                true, true, ExpertTileOrder::InputMajor)?;
            let mut sink = HostArenaSink::new(plan.arena_layout("routed")?);
            stage_routed_layer(six.path(), &plan, &mut sink)?;
            sink.verify_complete()?;
            check_compact(&plan, &sink, &raw, slices)?;
            push(six.path(), &plan)?;
        }

        // Compact ragged (<95% kept width): 4 experts [1, 3, 4, 2] (10/16 = 62.5% < 95%) across TP2,
        // with TWO same-code experts (`e=1` and `e=3` both `fq4`) to verify non-zero prefix-sum offsets:
        // - e=0 (fq2p5, n_e=1): rank 0 has 1 block (0..1), rank 1 has 0 blocks -> empty fq2p5 tier gets 16B stub!
        // - e=1 (fq4,   n_e=3): rank 0 has 1 block (0..1), rank 1 has 2 blocks (1..3)
        // - e=2 (fq6,   n_e=4): rank 0 has 2 blocks (0..2), rank 1 has 2 blocks (2..4)
        // - e=3 (fq4,   n_e=2): rank 0 has 1 block (0..1, fq4 offset=1), rank 1 has 1 block (1..2, fq4 offset=2)
        // Verifies prefix-sum offsets, 3*E ragged_map upload via routed_initial_words, 16B empty
        // stubs, zeroed intermediate_rotations tails, rank-asymmetric TP2 arenas, PR 2's
        // validate_ragged_map, and SparkNest parity on RTX and Spark.
        {
            use crate::shared::experts::exl3::{
                execution::validate_ragged_map,
                fitq2::residency_for_fitq2_layer,
            };
            use cuteafd_loader_placement::V41Exl3Layer;

            let compact_blocks = [1usize, 3, 4, 2];
            let (cdir, craw) = build_ragged_dir(&compact_blocks, None)?;
            let cview = CheckpointView::select(cdir.path(), CoreView::Original)?;
            let mut cstager = Fitq2Stager::new(cdir.path());
            let slices = [
                [(0, 0, 1), (1, 0, 1), (2, 0, 2), (3, 0, 1)],
                [(0, 1, 1), (1, 1, 3), (2, 2, 4), (3, 1, 2)],
            ];

            // Both Spark tile orders include rank 1's empty expert slice.
            for rank in [0usize, 1] {
                for order in [ExpertTileOrder::InputMajor, ExpertTileOrder::N64Major] {
                    let plan = plan_routed_layer_staging(&cview, "layers.3", 2, rank, true, true, order)?;
                    let mut sink = HostArenaSink::new(plan.arena_layout("routed")?);
                    cstager.routed_layer(&plan, &mut sink)?;
                    sink.verify_complete()?;
                    check_compact(&plan, &sink, &craw, &slices[rank])?;
                    push(cdir.path(), &plan)?;
                }
            }
            assert!(
                plan_routed_layer_staging(&cview, "layers.3", 2, 0, false, false, ExpertTileOrder::N64Major).is_err(),
                "compact ragged must reject N64Major"
            );

            let p0 = plan_routed_layer_staging(&cview, "layers.3", 2, 0, false, false, ExpertTileOrder::InputMajor)?;
            let p1 = plan_routed_layer_staging(&cview, "layers.3", 2, 1, false, false, ExpertTileOrder::InputMajor)?;
            assert!(p0.is_ragged() && p1.is_ragged());
            assert_ne!(p0.arena_bytes, p1.arena_bytes, "compact ragged TP2 ranks must have asymmetric arena bytes");
            assert!(
                p1.empty_tier_guard_bytes >= 16,
                "rank 1 has 0-block fq2p5 tier and must charge 16-byte empty tier stubs (got {})",
                p1.empty_tier_guard_bytes
            );

            for (rank, plan) in [(0usize, &p0), (1usize, &p1)] {
                plan.verify_accounting()?;
                let rmap = plan.ragged_map.as_ref().expect("compact ragged plan must carry ragged_map");
                let expected_rmap: Vec<i32> = if rank == 0 {
                    vec![
                        0, 0, 0, 0, // ungated gate row
                        1, 1, 2, (1 << 12) | 1, // up row: fq2p5[0+1], fq4[0+1], fq6[0+2], fq4[1+1]
                        1, 1, 2, (1 << 12) | 1, // down row
                    ]
                } else {
                    vec![
                        0, 0, 0, 0, // ungated gate row
                        0, 2, 2, (2 << 12) | 1, // up row: fq2p5[0+0], fq4[0+2], fq6[0+2], fq4[2+1]
                        0, 2, 2, (2 << 12) | 1, // down row
                    ]
                };
                assert_eq!(rmap, &expected_rmap, "rank={rank}: literal ragged_map prefix-sum mismatch");

                // Claude #53215 forward note #2: routed_initial_words MUST emit `ragged_map`.
                let mut emitted = BTreeMap::<String, Vec<i32>>::new();
                routed_initial_words(plan, |name, words| {
                    emitted.insert(name.to_owned(), words.to_vec());
                    Ok(())
                })?;
                assert_eq!(emitted.get("ragged_map").map(Vec::as_slice), Some(rmap.as_slice()));

                push(cdir.path(), plan)?;
                let layer = V41Exl3Layer::Backbone(3);
                let verify = |plan| crate::shared::experts::exl3::fitq2::verify_fitq2_layer_identity(
                    layer, plan, Some(&cview),
                );
                verify(plan)?;
                let mut wrong = plan.clone();
                wrong.ragged_map.as_mut().unwrap()[plan.experts] ^= 1;
                assert!(verify(&wrong).is_err(), "stale map must not bind");

                // Stage into HostArenaSink and verify full coverage + exact zeroed tails.
                let mut sink = HostArenaSink::new(plan.arena_layout("routed")?);
                cstager.routed_layer(plan, &mut sink)?;
                sink.verify_complete()?;
                check_compact(plan, &sink, &craw, &slices[rank])?;

                // Verify `intermediate_rotations` indexed by each down projection's
                // `in_signs_destinations` has real unpacked signs in `0..kept_width` and exact
                // ZERO bytes in `kept_width..I_max/TP`!
                for e in 0..plan.experts {
                    let (_, first, end) = slices[rank][e];
                    let kept = (end - first) * 128;
                    let row_bytes = plan.local_intermediate * 2;
                    let raw_down_signs = unpack_signs_f16(&craw[&format!("L3.in.e{e}.down")], compact_blocks[e] * 128)?;
                    let down_proj = plan
                        .projections
                        .iter()
                        .find(|p| p.expert == e && p.kind.is_down())
                        .expect("missing down projection");
                    let (rot_view, rot_off) = &down_proj.in_signs_destinations[0];
                    assert_eq!(rot_view, "intermediate_rotations");
                    let rot_row = &sink.view_bytes(rot_view)?[*rot_off..*rot_off + row_bytes];
                    let start = first * 128;
                    assert_eq!(&rot_row[..kept * 2], &raw_down_signs[start * 2..(start + kept) * 2]);
                    assert!(
                        rot_row[kept * 2..].iter().all(|&b| b == 0),
                        "rank={rank} e={e}: compact ragged intermediate_rotations tail must be zeroed"
                    );
                }

                // Residency builder validates against PR 2's `validate_ragged_map`, and mutating
                // any ragged_map word must fail closed!
                let mut residency = residency_for_fitq2_layer(V41Exl3Layer::Backbone(3), plan)?;
                let desc = residency
                    .buffers
                    .iter()
                    .find(|b| b.name == "descriptor_map")
                    .unwrap()
                    .initial_words
                    .clone();
                validate_ragged_map(&residency, plan.gated, plan.hidden, &desc)?;
                residency
                    .buffers
                    .iter_mut()
                    .find(|b| b.name == "ragged_map")
                    .unwrap()
                    .initial_words[0] ^= 1;
                assert!(
                    validate_ragged_map(&residency, plan.gated, plan.hidden, &desc).is_err(),
                    "rank={rank}: mutated ragged_map word must fail validate_ragged_map"
                );
            }
        }

        Ok(())
    }

    /// Layers of a ragged package that keep full-width storage are cached expert by expert (#1646): a partial layer holds
    /// each expert as the whole layer does, and an expert pulled from two Sparks has the same blocks, only its zero
    /// blocks sit behind each Spark's half. A wrong expert or a wrong width is refused.
    #[test]
    fn ragged_full_width_layers_cache_and_pull_single_experts_and_refuse_wrong_ones() -> Result<()> {
        use crate::shared::experts::cache::fitq2_repack::exports_experts;
        use crate::shared::experts::cache::{
            build_fitq2_spark_export_spec, ExpertCodePair, Fitq2RepackPlan, Fitq2TargetGeometry, SlotBundle,
        };
        use crate::shared::experts::exl3::fitq2::{residency_for_fitq2_layer, verify_fitq2_layer_identity};
        use cuteafd_loader_placement::formats::fitq2::{
            plan_partial_routed_layer_staging, plan_routed_layer_staging, RoutedProjectionSource,
        };
        use cuteafd_loader_placement::V41Exl3Layer;

        const LAYER: V41Exl3Layer = V41Exl3Layer::Backbone(3);
        let order = ExpertTileOrder::InputMajor;
        // 76 of 80 blocks, exactly 95 %. Experts 0 and 1 have an odd count, so one Spark has two of their blocks and the
        // other one; expert 2 has one block on each.
        let mut blocks = [4usize; 20];
        blocks[..3].copy_from_slice(&[3, 3, 2]);
        let (dir, _) = build_ragged_dir(&blocks, None)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let mut stager = Fitq2Stager::new(dir.path());
        let mut stage = |plan: &RoutedLayerStaging| -> Result<HostArenaSink> {
            let mut sink = HostArenaSink::new(plan.arena_layout("routed")?);
            stager.routed_layer(plan, &mut sink)?;
            sink.verify_complete()?;
            Ok(sink)
        };
        let whole = plan_routed_layer_staging(&view, "layers.3", 1, 0, false, false, order)?;
        assert!(!whole.is_ragged() && whole.local_intermediate == 512);
        let whole_sink = stage(&whole)?;

        // The parts of a projection that belong to block `b` of the expert's width, and those that all blocks share.
        type Views<'v> = &'v dyn Fn(&str) -> Vec<u8>;
        let part = |views: Views, name: &str, start: usize, bytes: usize| views(name)[start..start + bytes].to_vec();
        let block = |views: Views, p: &RoutedProjectionSource, b: usize| -> [Vec<u8>; 3] {
            let (n, k, down) = (p.local_shape[0] / 16, p.local_shape[1] / 16, p.kind.is_down());
            let tiles = part(views, &p.tiles_buffer, p.tiles_offset, p.tiles_bytes);
            let mine = |tile: &usize| (if down { tile / n } else { tile % n }) / 8 == b;
            let tiles = (0..n * k).filter(mine).flat_map(|t| tiles[t * p.tile_bytes..][..p.tile_bytes].to_vec()).collect();
            let scales = if down { Vec::new() } else { part(views, &p.srow_buffer, p.srow_offset + b * 512, 512) };
            let signs = if down { &p.in_signs_destinations } else { &p.out_signs_destinations };
            (tiles, scales, signs.iter().flat_map(|(name, at)| part(views, name, at + b * 256, 256)).collect()).into()
        };
        let shared = |views: Views, p: &RoutedProjectionSource| -> Vec<Vec<u8>> {
            let down = p.kind.is_down();
            let (signs, bytes) = if down { (&p.out_signs_destinations, p.output_signs_bytes) } else { (&p.in_signs_destinations, p.input_signs_bytes) };
            let scales = down.then(|| part(views, &p.srow_buffer, p.srow_offset, p.row_scales_bytes));
            signs.iter().map(|(name, at)| part(views, name, *at, bytes)).chain(scales).collect()
        };
        let of = |sink: &HostArenaSink, name: &str| sink.view_bytes(name).unwrap().to_vec();
        let whole_views: Views = &|name| of(&whole_sink, name);

        // A partial layer, as the card loads it at startup.
        let residents = [0usize, 2, 5, 13];
        let partial = plan_partial_routed_layer_staging(&view, "layers.3", 1, 0, false, false, order, &residents)?;
        assert!(partial.is_partial_residency() && !partial.is_ragged());
        assert!(partial.layer_wide.as_ref().unwrap().compact_blocks.is_none());
        partial.verify_accounting()?;
        residency_for_fitq2_layer(LAYER, &partial)?;
        let partial_sink = stage(&partial)?;
        let partial_views: Views = &|name| of(&partial_sink, name);
        assert_eq!(partial.projections.len(), 2 * residents.len());
        for p in &partial.projections {
            let same = whole.projections.iter().find(|w| w.record_name == p.record_name).unwrap();
            assert_eq!((p.expert, p.local_shape, p.tiles_bytes), (same.expert, same.local_shape, same.tiles_bytes));
            assert_eq!(shared(partial_views, p), shared(whole_views, same), "{}", p.record_name);
            for b in 0..4 {
                assert_eq!(block(partial_views, p, b), block(whole_views, same, b), "{} block {b}", p.record_name);
            }
        }

        // Planted faults in the plan: a wrong expert or a wrong width must not load.
        let verify = |plan: &RoutedLayerStaging| verify_fitq2_layer_identity(LAYER, plan, Some(&view));
        verify(&partial)?;
        let refused = |label: &str, change: &dyn Fn(&mut RoutedLayerStaging)| {
            let mut plan = partial.clone();
            change(&mut plan);
            verify(&plan).err().unwrap_or_else(|| panic!("{label} must be refused"));
        };
        let trade = |plan: &mut RoutedLayerStaging, a: usize, b: usize| for p in &mut plan.projections {
            p.expert = if p.expert == a { b } else if p.expert == b { a } else { p.expert };
        };
        refused("experts of unequal width traded", &|plan| trade(plan, 0, 13));
        refused("experts of equal width traded", &|plan| trade(plan, 5, 13));
        refused("another resident list", &|plan| plan.resident_experts = Some(vec![0, 2, 5, 14]));
        for axis in 0..2 {
            refused("a wider record", &|plan| plan.projections[axis].global_shape[axis] += 128);
            refused("a narrower slot", &|plan| plan.projections[axis].local_shape[axis] -= 128);
        }
        refused("another range of rows", &|plan| plan.projections[0].out_sign_range = 0..512);
        refused("a slice without the expert's last block", &|plan| {
            let p = &mut plan.projections[0];
            (p.n_tile_range, p.s_row_range, p.out_sign_range) = (0..16, 0..256, 0..256);
        });
        refused("another full width", &|plan| plan.global_intermediate += 128);

        // The experts as two Sparks export them.
        let mut sparks = Vec::new();
        for rank in 0..2 {
            let plan = plan_routed_layer_staging(&view, "layers.3", 2, rank, true, false, order)?;
            let residency = residency_for_fitq2_layer(LAYER, &plan)?;
            assert!(exports_experts(&residency, order) && !exports_experts(&residency, ExpertTileOrder::N64Major));
            sparks.push((build_fitq2_spark_export_spec(&residency, order)?, stage(&plan)?));
        }
        // Pull `expert` into the slot that `plan`, a layer on the card, gives to expert `holder`.
        let pull = |plan: &RoutedLayerStaging, card: &mut BTreeMap<String, Vec<u8>>, expert: usize, holder: usize| -> Result<()> {
            let residency = residency_for_fitq2_layer(LAYER, plan)?;
            let geometry = Fitq2TargetGeometry::from_routed_shard(
                3, 1, 0, plan.hidden, plan.global_intermediate, plan.experts, false, order, residency.tiers.clone(),
                residency.projection_counts.clone(),
            )?;
            let (mut pulled, mut lengths) = (Vec::new(), Vec::new());
            for (spec, sink) in &sparks {
                let export = &spec.experts[expert];
                assert_eq!(export.expert_id, expert);
                lengths.push(export.total_bytes);
                for extent in &export.extents {
                    pulled.extend_from_slice(&sink.view_bytes(&extent.buffer_name)?[extent.offset..extent.offset + extent.bytes]);
                }
            }
            let export = &sparks[0].0.experts[expert];
            let codes = ExpertCodePair { fc1_marker: export.fc1_marker, fc2_marker: export.fc2_marker };
            let slot = |word: i32| ((word >> 9) as usize, (word & 511) as usize);
            let [(fc1_tier, fc1_local), (fc2_tier, fc2_local)] =
                [1, 2].map(|row| slot(plan.descriptor_map[row * plan.experts + holder]));
            let bundle = SlotBundle { fc1_tier, fc1_local, fc2_tier, fc2_local };
            Fitq2RepackPlan::build(&geometry, 2, expert, codes, bundle, &lengths)?.execute_cpu(&pulled, card)
        };
        // The record `p` of `whole` has arrived at `slot`, the same record's place on the card.
        let arrived = |card: &BTreeMap<String, Vec<u8>>, slot: &RoutedProjectionSource, p: &RoutedProjectionSource| {
            let card_views: Views = &|name| card[name].clone();
            assert_eq!(shared(card_views, slot), shared(whole_views, p), "{}", p.record_name);
            // Written out by hand: which of the expert's blocks each of the slot's four blocks holds.
            let holds = match p.expert {
                0 => [Some(0), Some(1), Some(2), None],
                1 => [Some(0), None, Some(1), Some(2)],
                2 => [Some(0), None, Some(1), None],
                _ => [Some(0), Some(1), Some(2), Some(3)],
            };
            for (at, real) in holds.into_iter().enumerate() {
                let got = block(card_views, slot, at);
                if let Some(real) = real {
                    assert_eq!(got, block(whole_views, p, real), "{} slot block {at}", p.record_name);
                } else {
                    // Zero scales make every neuron of the block zero, so the other matrix adds nothing for it.
                    assert!(got[1].iter().all(|&byte| byte == 0), "{} slot block {at}", p.record_name);
                    assert!(got[2].chunks_exact(2).all(|sign| sign == 0x3c00u16.to_le_bytes()), "{}", p.record_name);
                    assert!(got[0].iter().any(|&byte| byte != 0), "{}: a real tile fills the block", p.record_name);
                }
            }
        };
        let mut card = whole.arena_regions.iter().map(|(name, bytes)| (name.clone(), vec![0u8; *bytes])).collect();
        for expert in 0..whole.experts {
            pull(&whole, &mut card, expert, expert)?;
        }
        whole.projections.iter().for_each(|p| arrived(&card, p, p));

        // The same into the partial layer: expert 1, narrow and not resident, replaces expert 5, which filled its slot.
        // Expert 13 has the next slot of the same tier.
        let (new, old) = (1, 5);
        for row in [1, 2].map(|row| row * partial.experts) {
            assert_eq!((partial.descriptor_map[row + new], partial.descriptor_map[row + old] + 1), (-1, partial.descriptor_map[row + 13]));
        }
        let mut card = partial.arena_regions.iter().map(|(name, _)| (name.clone(), of(&partial_sink, name))).collect();
        pull(&partial, &mut card, new, old)?;
        for slot in &partial.projections {
            let of_expert = |expert: usize| whole.projections.iter().find(|w| w.expert == expert && w.kind == slot.kind).unwrap();
            if slot.expert == old {
                // Tiles and scales lie in the slot, signs with the expert's number.
                let p = of_expert(new);
                let slot = RoutedProjectionSource {
                    tiles_buffer: slot.tiles_buffer.clone(), tiles_offset: slot.tiles_offset,
                    srow_buffer: slot.srow_buffer.clone(), srow_offset: slot.srow_offset, ..p.clone()
                };
                arrived(&card, &slot, p);
            } else {
                let (views, same): (Views, _) = (&|name| card[name].clone(), of_expert(slot.expert));
                assert_eq!(shared(views, slot), shared(whole_views, same), "{}", slot.record_name);
                for b in 0..4 {
                    assert_eq!(block(views, slot, b), block(whole_views, same, b), "{} block {b}", slot.record_name);
                }
            }
        }

        Ok(())
    }

    #[test]
    fn compact_spark_export_matches_staged_projections_and_skips_empty_shards() -> Result<()> {
        use crate::shared::experts::cache::{build_fitq2_spark_export_spec, fitq2_repack::exports_experts};
        use crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer;
        use cuteafd_loader_placement::{formats::fitq2::plan_routed_layer_staging, V41Exl3Layer};

        let (dir, _) = build_ragged_dir(&[1, 3, 4, 2], None)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let order = ExpertTileOrder::InputMajor;
        let mut stager = Fitq2Stager::new(dir.path());
        for (rank, blocks) in [[1, 1, 2, 1], [0, 2, 2, 1]].into_iter().enumerate() {
            let plan = plan_routed_layer_staging(&view, "layers.3", 2, rank, true, false, order)?;
            let mut layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(3), &plan)?;
            assert!(plan.is_ragged() && exports_experts(&layout, order));
            let spec = build_fitq2_spark_export_spec(&layout, order)?;
            let mut sink = HostArenaSink::new(plan.arena_layout("routed")?);
            stager.routed_layer(&plan, &mut sink)?;
            sink.verify_complete()?;
            let read = |name: &str, at: usize, bytes: usize| {
                sink.view_bytes(name).unwrap()[at..at + bytes].to_vec()
            };
            assert_eq!(spec.experts.len(), blocks.len());
            for (eid, n) in blocks.into_iter().enumerate() {
                let share = &spec.experts[eid];
                assert_eq!(share.expert_id, eid);
                if n == 0 {
                    assert!(share.extents.is_empty() && share.total_bytes == 0);
                    continue;
                }
                let projection = |down| plan.projections.iter()
                    .find(|p| p.expert == eid && p.kind.is_down() == down).unwrap();
                let (up, down) = (projection(false), projection(true));
                let signs = |dest: &[(String, usize)], bytes| read(&dest[0].0, dest[0].1, bytes);
                let expected = [
                    read(&up.tiles_buffer, up.tiles_offset, up.tiles_bytes),
                    read(&down.tiles_buffer, down.tiles_offset, down.tiles_bytes),
                    read(&up.srow_buffer, up.srow_offset, up.row_scales_bytes),
                    read(&down.srow_buffer, down.srow_offset, down.row_scales_bytes),
                    signs(&up.in_signs_destinations, plan.hidden * 2),
                    signs(&down.out_signs_destinations, plan.hidden * 2),
                    signs(&up.out_signs_destinations, n * 128 * 2),
                    signs(&down.in_signs_destinations, n * 128 * 2),
                ].concat();
                let actual: Vec<_> = share.extents.iter()
                    .flat_map(|ex| read(&ex.buffer_name, ex.offset, ex.bytes)).collect();
                assert_eq!(share.total_bytes, expected.len());
                assert!(actual == expected, "rank {rank}, expert {eid}");
            }
            let mut gated = residency_for_fitq2_layer(V41Exl3Layer::Backbone(3), &plan)?;
            gated.buffers.push(cuteafd_loader_placement::V41Exl3ResidentBuffer {
                name: "gate_suh".into(), bytes: plan.experts * plan.hidden * 2, initial_words: Vec::new(),
            });
            assert!(!exports_experts(&gated, order));
            assert!(build_fitq2_spark_export_spec(&gated, order).unwrap_err()
                .to_string().contains("gated compact"));
            layout.buffers.iter_mut().find(|b| b.name == "ragged_map").unwrap()
                .initial_words[plan.experts] ^= 1 << 12;
            assert!(build_fitq2_spark_export_spec(&layout, order).is_err());
        }
        Ok(())
    }

    #[test]
    fn compact_promotion_publishes_cold_manifest_width_in_reserved_slot() -> Result<()> {
        use crate::shared::experts::cache::{driver::staged_master, ReaderEpochTracker};
        use cuteafd_loader_placement::{
            formats::fitq2::plan_partial_routed_layer_staging,
            placement::expert_cache::{extract_online_expert_codes, fitq2_startup_layer_specs},
        };
        // Sixteen residents permit one reserve. Expert 16 shares expert 12's
        // code and four-block slot class, but only needs one block.
        let mut blocks = [3; 17];
        blocks[16] = 1;
        let (dir, _) = build_ragged_dir(&blocks, None)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let specs = fitq2_startup_layer_specs(&view, &[(3, "layers.3".into(), 1, false)], 1, 0)?;
        let codes = extract_online_expert_codes(&specs, &[3]);
        let mut partial = plan_partial_routed_layer_staging(
            &view, "layers.3", 1, 0, false, false, ExpertTileOrder::InputMajor, &(0..16).collect::<Vec<_>>(),
        )?;
        let build = |plan: &RoutedLayerStaging| staged_master("test", &[(3, plan, 0)], &codes, 1, &Default::default());
        let mut master = build(&partial)?.unwrap();
        let pool = master.policy_specs()[0].expert_pools[16].unwrap();
        let dst = master.reserve_dest_bundle(3, pool)?.unwrap();
        master.commit_swap(3, 16, 0, dst, &ReaderEpochTracker::new(1)?)?;
        let words = master.layer(3).unwrap().compact_map_words()?;
        let original = partial.ragged_map.as_ref().unwrap();
        for row in [17, 34] {
            assert_eq!(original[row + 16], 0);
            assert_eq!(words[row + 16], (original[row + 12] & !0xfff) | 1);
            assert_eq!(words[row + 12], 0);
            assert_eq!(words[row], 0);
        }
        partial.layer_wide.as_mut().unwrap().compact_blocks.as_mut().unwrap()[16] = 2;
        assert!(crate::shared::experts::exl3::fitq2::verify_fitq2_layer_identity(
            cuteafd_loader_placement::V41Exl3Layer::Backbone(3), &partial, Some(&view),
        ).is_err());
        partial.layer_wide.as_mut().unwrap().compact_blocks = None;
        assert!(build(&partial).is_err());
        Ok(())
    }

    #[test]
    fn ragged_partial_cache_slot_gaps_match_device_mount_and_push() -> Result<()> {
        use crate::shared::experts::exl3::fitq2::{residency_for_fitq2_layer, verify_fitq2_layer_identity};
        use cuteafd_loader_placement::{
            formats::fitq2::{compact_slot_blocks, plan_partial_routed_layer_staging, resident_accounting},
            placement::expert_cache::fitq2_startup_layer_specs,
            V41Exl3Layer,
        };
        const LAYER: V41Exl3Layer = V41Exl3Layer::Backbone(3);
        let order = ExpertTileOrder::InputMajor;
        // Experts 1 and 3 share a tier. Reserve four blocks for each while reading three and two.
        let (compact, _) = build_ragged_dir(&[1, 3, 4, 2], None)?;
        let view = CheckpointView::select(compact.path(), CoreView::Original)?;
        let plan = |world, order| plan_partial_routed_layer_staging(&view, "layers.3", world, 0, false, false, order, &[1, 3]);
        assert!(plan(2, order).is_err());
        assert!(plan(1, ExpertTileOrder::N64Major).is_err());
        let partial = plan(1, order)?;
        verify_fitq2_layer_identity(LAYER, &partial, Some(&view))?;
        assert_eq!(partial.ragged_map.as_deref(), Some(&[
            0, 0, 0, 0, 0, 3, 0, (4 << 12) | 2, 0, 3, 0, (4 << 12) | 2,
        ][..]));
        let accounting = resident_accounting(&[], &[], &[&partial])?;
        assert_eq!(accounting.other_bytes, 0);
        let tile = partial.projections[0].tile_bytes as u64;
        assert_eq!(accounting.routed_compact_slot_slack_bytes, 3 * (2 * 8 * (256 / 16) * tile + 128 * 4));
        let specs = fitq2_startup_layer_specs(&view, &[(3, "layers.3".into(), 1, false)], 1, 0)?;
        for e in [1, 3] {
            let bytes: u64 = specs[0].experts[e].projections.iter().map(|p| p.slot_bytes).sum();
            assert_eq!(bytes, 2 * 4 * 8 * (256 / 16) * tile + (4 * 128 + 256) * 4);
        }
        assert_eq!(compact_slot_blocks(5, 56)?, 8);
        assert_eq!(compact_slot_blocks(5, 6)?, 6);
        assert!(compact_slot_blocks(7, 6).is_err());
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 28)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let arena = DeviceWeightArena::new(device, partial.arena_layout("compact")?, TEST_ARENA)?;
        let mounted = stage_routed_layer_to_device_arena(device, compact.path(), &arena, &partial)?;
        for p in &partial.projections {
            let (tiles, scales) = p.compact_slot_slack(4)?;
            for (view, at, gap) in [
                (&p.tiles_buffer, p.tiles_offset + p.tiles_bytes, tiles),
                (&p.srow_buffer, p.srow_offset + p.row_scales_bytes, scales),
            ] {
                let buf = mounted.buffer(view)?;
                let mut bytes = vec![0xcd; buf.bytes];
                library.copy_d2h_quiescent(&mut bytes, buf)?;
                assert!(bytes[at..at + gap].iter().all(|&b| b == 0));
            }
        }
        crate::shared::memory::push_fitq2::check_landing_at(
            compact.path(), compact.path(), std::slice::from_ref(&partial), &library,
        )?;
        residency_for_fitq2_layer(LAYER, &partial)?;
        for index in [4, 7] {
            let mut wrong = partial.clone();
            wrong.ragged_map.as_mut().unwrap()[index] ^= 1 << 12;
            assert!(residency_for_fitq2_layer(LAYER, &wrong).is_err());
        }
        let mut short = partial.clone();
        let name = &partial.projections[0].tiles_buffer;
        let bytes = &mut short.arena_regions.iter_mut().find(|(n, _)| n == name).unwrap().1;
        *bytes -= 256;
        short.arena_bytes -= 256;
        short.compact_slot_slack_bytes -= 256;
        let err = residency_for_fitq2_layer(LAYER, &short).unwrap_err();
        assert!(err.to_string().contains("exceeds tier capacity"), "{err:#}");
        for projection in 0..2 {
            let mut wrong = partial.clone();
            wrong.projections[projection].srow_offset += 4;
            assert!(verify_fitq2_layer_identity(LAYER, &wrong, Some(&view)).is_err());
        }
        Ok(())
    }
}
