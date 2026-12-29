//! The staging ring of mounted FITQ 2.0 passes. Up to [`STAGING_LANES`] jobs are read and converted at once, each in
//! a host buffer of its own. Only the caller's thread writes to the arena, because the CUDA context is bound to it,
//! and it writes the jobs in plan order.
use super::{Fitq2ArenaSink, StagingStats};
use anyhow::{anyhow, ensure, Context, Result};
use cuteafd_loader_io::{
    expert_reader::{ExpertReader, ReadExtent},
    formats::{
        dense_trellis::{validate_fitq_row_scale, TrellisSide},
        exl3_storage::Exl3Codebook,
        fitq2::{
            restage_expert_k16_row_n64_major_into, retile_plain8_tile_from_rows,
            stage_tile_words_into, tile_word_transform, unpack_signs_f16_range_into,
            TileWordTransform, FITQ2_PLAIN8_TILE_BYTES, SIGN_POS_F16_BITS,
        },
    },
};
use cuteafd_loader_placement::formats::{
    fitq2::{DenseProjectionStaging, DenseTileTransform, ExpertTileOrder, RoutedProjectionSource},
    fitq2_jobs::{staging_jobs, StagingJob, StagingOp, StagingUnit, STAGING_LANES},
};
use std::{
    borrow::Cow,
    collections::BTreeMap,
    ops::Range,
    os::fd::AsRawFd,
    panic::{catch_unwind, AssertUnwindSafe},
    path::PathBuf,
    sync::{atomic::{AtomicBool, Ordering}, mpsc, Mutex},
    time::{Duration, Instant},
};

/// Where the time of a load went. Reading and converting are summed over all lanes.
#[derive(Debug, Clone, Copy, Default)]
pub struct StagingTimes {
    pub read_bytes: u64,
    pub staged_bytes: u64,
    pub elapsed: Duration,
    pub reading: Duration,
    pub converting: Duration,
    pub uploading: Duration,
    /// The uploading thread had nothing to upload.
    pub waiting: Duration,
}

/// Loads the parts of one snapshot. Files, reader threads and host buffers are kept from pass to pass.
pub struct Fitq2Stager {
    snapshot: PathBuf,
    reader: ExpertReader,
    lanes: Vec<Vec<u8>>,
    times: StagingTimes,
}

/// Bytes of a job's buffer for one place in the arena.
struct Write<'a> { view: Cow<'a, str>, offset: usize, bytes: Range<usize> }

struct Filled<'a> { lane: Vec<u8>, result: Result<Vec<Write<'a>>>, reading: Duration, converting: Duration }

impl Fitq2Stager {
    pub fn new(snapshot: impl Into<PathBuf>) -> Self {
        Self { snapshot: snapshot.into(), reader: ExpertReader::default(), lanes: Vec::new(), times: StagingTimes::default() }
    }

    pub fn times(&self) -> StagingTimes { self.times }

    /// Host bytes of the lanes.
    fn stats(&self) -> StagingStats {
        StagingStats { peak_transient_bytes: self.lanes.iter().map(Vec::capacity).sum() }
    }

    /// Read, convert and write `units`. The error of the first failing job in plan order is returned, after the
    /// other lanes have finished the job they are at.
    pub(super) fn run(&mut self, units: Vec<StagingUnit<'_>>, sink: &mut dyn Fitq2ArenaSink) -> Result<StagingStats> {
        let started = Instant::now();
        let jobs = staging_jobs(units);
        let count = STAGING_LANES.min(jobs.len());
        let bytes = jobs.iter().map(StagingJob::bytes).max().unwrap_or(0);
        self.lanes.resize_with(count.max(self.lanes.len()), Vec::new);
        let (free, lanes) = mpsc::channel();
        for mut lane in self.lanes.drain(..count) {
            if lane.len() < bytes {
                // Free the old buffer first, so that both never exist together.
                drop(std::mem::take(&mut lane));
                lane = vec![0; bytes];
            }
            free.send(lane).expect("the receiver is held");
        }
        let queue = Mutex::new((lanes, 0usize));
        let stop = AtomicBool::new(false);
        let (done, filled) = mpsc::channel();
        let times = &mut self.times;
        let (snapshot, reader) = (&self.snapshot, &self.reader);
        std::thread::scope(|scope| {
            for _ in 0..count {
                let (done, jobs, queue, stop) = (done.clone(), &jobs, &queue, &stop);
                scope.spawn(move || loop {
                    let Some((index, mut lane)) = claim(queue, stop, jobs.len()) else { return };
                    let job = &jobs[index];
                    let started = Instant::now();
                    let mut reading = Duration::ZERO;
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        let (source, out) = lane[..job.bytes()].split_at_mut(job.source);
                        read(snapshot, reader, job, source)?;
                        reading = started.elapsed();
                        convert(job, source, out)
                    })).unwrap_or_else(|_| Err(anyhow!("staging {} panicked", job.units[0].0.part.tensor_name)));
                    let converting = started.elapsed().saturating_sub(reading);
                    if done.send((index, Filled { lane, result, reading, converting })).is_err() { return; }
                });
            }
            drop(done);
            let mut write = || -> Result<()> {
                let mut early = BTreeMap::new();
                for index in 0..jobs.len() {
                    let waited = Instant::now();
                    while !early.contains_key(&index) {
                        let (index, job) = filled.recv().context("the FITQ 2.0 staging lanes stopped")?;
                        early.insert(index, job);
                    }
                    let Filled { lane, result, reading, converting } = early.remove(&index).expect("just received");
                    times.waiting += waited.elapsed();
                    times.reading += reading;
                    times.converting += converting;
                    times.read_bytes += jobs[index].source as u64;
                    let writes = result?;
                    // After the wait, so that a job read for a coordinator that has gone isn't uploaded.
                    crate::shared::experts::load_watch::check()?;
                    let writing = Instant::now();
                    for Write { view, offset, bytes } in writes {
                        times.staged_bytes += bytes.len() as u64;
                        sink.write_view(&view, offset, &lane[bytes])?;
                    }
                    times.uploading += writing.elapsed();
                    let _ = free.send(lane);
                }
                Ok(())
            };
            let result = write();
            stop.store(true, Ordering::Relaxed);
            // Wakes the lanes that wait for a buffer.
            drop(free);
            result
        })?;
        let (lanes, _) = queue.into_inner().unwrap_or_else(|e| e.into_inner());
        self.lanes.extend(lanes);
        self.times.elapsed += started.elapsed();
        Ok(self.stats())
    }
}

/// The next of `count` jobs, together with a free buffer, so that the next job to write always has one. `None` ends
/// the lane: no job is left, or the pass was stopped, also while the lane waited for the buffer.
fn claim(queue: &Mutex<(mpsc::Receiver<Vec<u8>>, usize)>, stop: &AtomicBool, count: usize) -> Option<(usize, Vec<u8>)> {
    let mut queue = queue.lock().unwrap_or_else(|e| e.into_inner());
    if queue.1 == count { return None; }
    let lane = queue.0.recv().ok()?;
    if stop.load(Ordering::Relaxed) { return None; }
    queue.1 += 1;
    Some((queue.1 - 1, lane))
}

fn read(snapshot: &std::path::Path, reader: &ExpertReader, job: &StagingJob<'_>, source: &mut [u8]) -> Result<()> {
    let files = job.extents.iter().map(|e| {
        let path = snapshot.join(e.shard);
        let file = reader.open(&path).with_context(|| format!("opening FITQ 2.0 shard {}", path.display()))?;
        // The lanes read ahead themselves. The kernel's readahead also fetches holes between the reads: in a replay of
        // 12.07 GB of them (GLM-5.4 K3, mounted) a Spark received 13.5 to 13.7 GB, and 12.3 GB with this hint. Only a
        // hint, so a failure is ignored.
        // SAFETY: the descriptor is open, and only this stager's planned reads use it.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        Ok(file)
    }).collect::<Result<Vec<_>>>()?;
    let mut rest = source;
    let mut extents = Vec::with_capacity(files.len());
    for (file, extent) in files.iter().zip(&job.extents) {
        let (destination, tail) = rest.split_at_mut((extent.file.end - extent.file.start) as usize);
        extents.push(ReadExtent { file, offset: extent.file.start, destination });
        rest = tail;
    }
    reader.read_extents(extents).map_err(|failure| {
        let shard = job.extents[failure.extent].shard;
        // The first matrix part in the failed piece, or in the job where the piece begins in a gap.
        let touched = |unit: &StagingUnit<'_>| {
            let start = unit.part.byte_offset + unit.offset;
            unit.part.shard == shard && start < failure.range.end && failure.range.start < start + unit.len as u64
        };
        let part = job.units.iter().map(|(unit, _)| unit).find(|unit| touched(unit)).unwrap_or(&job.units[0].0).part;
        anyhow::Error::new(failure.error).context(format!("reading {} from {shard} at bytes {}..{}", part.tensor_name,
            failure.range.start, failure.range.end))
    })
}

/// Convert a job's units. The converted bytes follow each other in `out`; bytes that are staged as stored stay where
/// they were read.
fn convert<'a>(job: &StagingJob<'a>, source: &[u8], out: &mut [u8]) -> Result<Vec<Write<'a>>> {
    let mut writes = Vec::new();
    let mut at = 0;
    for (unit, start) in &job.units {
        let src = &source[*start..start + unit.len];
        let dst = &mut out[at..at + unit.out];
        let stored = *start..start + unit.len;
        let converted = job.source + at..job.source + at + unit.out;
        let mut put = |view: Cow<'a, str>, offset: usize, bytes: Range<usize>| writes.push(Write { view, offset, bytes });
        match &unit.op {
            StagingOp::Exact { tensor, offset } => put(tensor.record_name.as_str().into(), *offset, stored),
            StagingOp::RoutedTiles(p) => {
                if unit.out == 0 { put(p.tiles_buffer.as_str().into(), p.tiles_offset, stored); }
                else {
                    routed_tiles(p, p.global_shape[0] / 16 * p.tile_bytes, src, dst).with_context(|| p.record_name.clone())?;
                    put(p.tiles_buffer.as_str().into(), p.tiles_offset, converted);
                }
            }
            // Non-ragged row scales are staged zero-copy without scanning; ragged trailing-filled
            // scales validate real source rows strictly before appending exact 0.0_f32 (MUST 2).
            StagingOp::RoutedScales(p) => {
                if unit.out == 0 {
                    put(p.srow_buffer.as_str().into(), p.srow_offset, stored);
                } else {
                    fill_routed_scales(p, src, dst)?;
                    put(p.srow_buffer.as_str().into(), p.srow_offset, converted);
                }
            }
            StagingOp::RoutedInputSigns(p) => {
                let real_bytes = p.in_sign_range.len() * 2;
                ensure!(
                    real_bytes <= dst.len() && dst.len() % 2 == 0,
                    "{}: invalid routed input sign extent (real={real_bytes}, dst={})",
                    p.record_name,
                    dst.len()
                );
                unpack_signs_f16_range_into(src, p.global_shape[1], p.in_sign_range.clone(), &mut dst[..real_bytes])
                    .with_context(|| p.sign_in_record.clone())?;
                if p.has_trailing_zero_fill() {
                    for slot in dst[real_bytes..].chunks_exact_mut(2) {
                        slot.copy_from_slice(&SIGN_POS_F16_BITS.to_le_bytes());
                    }
                } else {
                    dst[real_bytes..].fill(0);
                }
                for (view, offset) in &p.in_signs_destinations { put(view.as_str().into(), *offset, converted.clone()); }
            }
            StagingOp::RoutedOutputSigns(p) => {
                let real_bytes = p.out_sign_range.len() * 2;
                ensure!(
                    real_bytes <= dst.len() && dst.len() % 2 == 0,
                    "{}: invalid routed output sign extent (real={real_bytes}, dst={})",
                    p.record_name,
                    dst.len()
                );
                unpack_signs_f16_range_into(src, p.global_shape[0], p.out_sign_range.clone(), &mut dst[..real_bytes])
                    .with_context(|| p.record_name.clone())?;
                if p.has_trailing_zero_fill() {
                    for slot in dst[real_bytes..].chunks_exact_mut(2) {
                        slot.copy_from_slice(&SIGN_POS_F16_BITS.to_le_bytes());
                    }
                } else {
                    dst[real_bytes..].fill(0);
                }
                for (view, offset) in &p.out_signs_destinations { put(view.as_str().into(), *offset, converted.clone()); }
            }
            StagingOp::DenseInputSigns(p) => {
                unpack_signs_f16_range_into(src, p.global_shape[1], p.input_range.clone(), dst).with_context(|| p.sign_in_record.clone())?;
                put(format!("{}.suh", p.stem).into(), 0, converted);
            }
            StagingOp::DenseOutputSigns(p) => {
                let mut rest = dst;
                for band in &p.output_bands {
                    let (signs, tail) = rest.split_at_mut(2 * band.len());
                    unpack_signs_f16_range_into(src, p.global_shape[0], band.clone(), signs).with_context(|| p.record_name.clone())?;
                    rest = tail;
                }
                put(format!("{}.svh", p.stem).into(), 0, converted);
            }
            StagingOp::DenseScales { plan, at } => put(format!("{}.trellis", plan.stem).into(), *at, stored),
            StagingOp::DenseTiles { plan, band, band_at, chunk } => {
                dense_tiles(plan, band, chunk, src, dst).with_context(|| plan.record_name.clone())?;
                let view = format!("{}.trellis", plan.stem);
                for (offset, bytes) in dense_places(plan, band, chunk) {
                    put(view.clone().into(), band_at + offset, converted.start + bytes.start..converted.start + bytes.end);
                }
            }
        }
        at += unit.out;
    }
    ensure!(at == out.len(), "FITQ 2.0 staging job converted {at} of {} bytes", out.len());
    Ok(writes)
}

/// Consecutive tiles in the word order the engine reads.
fn stage_words(marker: u32, transform: TileWordTransform, tile: usize, src: &[u8], dst: &mut [u8]) -> Result<()> {
    if transform == TileWordTransform::Planar { dst.copy_from_slice(src); return Ok(()); }
    for (src, dst) in src.chunks_exact(tile).zip(dst.chunks_exact_mut(tile)) { stage_tile_words_into(marker, src, dst)?; }
    Ok(())
}

/// Only the real rows are checked against the on-disk scale contract. The padded
/// rows are zero by construction, for both mounted and pushed projections.
pub(crate) fn fill_routed_scales(p: &RoutedProjectionSource, src: &[u8], dst: &mut [u8]) -> Result<()> {
    ensure!(
        src.len() <= dst.len() && src.len() % 4 == 0 && dst.len() % 4 == 0,
        "{}: invalid ragged s_row staging extent (src={}, dst={})", p.record_name, src.len(), dst.len()
    );
    validate_fitq_row_scale(&p.record_name, src, Exl3Codebook::FitqF32)?;
    dst[..src.len()].copy_from_slice(src);
    dst[src.len()..].fill(0);
    Ok(())
}

/// `src` starts at this rank's first tile. The stride includes the other ranks'
/// tiles for mount. Push delivers only this rank's real tiles, in consecutive rows.
/// Padded positions use the first real staged tile of the same projection.
pub(crate) fn routed_tiles(p: &RoutedProjectionSource, stride: usize, src: &[u8], dst: &mut [u8]) -> Result<()> {
    let tile = p.tile_bytes;
    let real_n_tiles = p.n_tile_range.len();
    let real_k_tiles = p.k_tile_range.len();
    let local_n_tiles = p.local_shape[0] / 16;
    let local_k_tiles = p.local_shape[1] / 16;
    let transform = p.word_transform.to_io();

    if !p.has_trailing_zero_fill() {
        let row = real_n_tiles * tile;
        for kt in 0..real_k_tiles {
            let src = &src[kt * stride..][..row];
            match p.tile_order {
                ExpertTileOrder::InputMajor => {
                    stage_words(p.marker, transform, tile, src, &mut dst[kt * row..][..row])?
                }
                ExpertTileOrder::N64Major => restage_expert_k16_row_n64_major_into(
                    src,
                    kt,
                    real_k_tiles,
                    p.local_shape[0],
                    tile,
                    transform,
                    dst,
                )?,
            }
        }
        return Ok(());
    }

    ensure!(
        real_k_tiles > 0
            && real_n_tiles > 0
            && real_k_tiles <= local_k_tiles
            && real_n_tiles <= local_n_tiles
            && dst.len() == local_k_tiles * local_n_tiles * tile,
        "{}: invalid ragged routed tile staging geometry",
        p.record_name
    );
    let mut real_tile = vec![0u8; tile];
    stage_words(p.marker, transform, tile, &src[..tile], &mut real_tile)?;

    match p.tile_order {
        ExpertTileOrder::InputMajor => {
            let real_row = real_n_tiles * tile;
            let local_row = local_n_tiles * tile;
            for kt in 0..real_k_tiles {
                stage_words(
                    p.marker,
                    transform,
                    tile,
                    &src[kt * stride..][..real_row],
                    &mut dst[kt * local_row..][..real_row],
                )?;
                for nt in real_n_tiles..local_n_tiles {
                    dst[kt * local_row + nt * tile..][..tile].copy_from_slice(&real_tile);
                }
            }
            for kt in real_k_tiles..local_k_tiles {
                for nt in 0..local_n_tiles {
                    dst[kt * local_row + nt * tile..][..tile].copy_from_slice(&real_tile);
                }
            }
        }
        ExpertTileOrder::N64Major => {
            ensure!(
                local_n_tiles % 4 == 0 && real_n_tiles % 4 == 0,
                "{}: ragged N64-major staging requires 64-aligned real and local N",
                p.record_name
            );
            let group_bytes = 4 * tile;
            let real_n_groups = real_n_tiles / 4;
            let local_n_groups = local_n_tiles / 4;
            let mut real_group = Vec::with_capacity(group_bytes);
            for _ in 0..4 {
                real_group.extend_from_slice(&real_tile);
            }
            for kt in 0..real_k_tiles {
                for ng in 0..real_n_groups {
                    let src_g = &src[kt * stride + ng * group_bytes..][..group_bytes];
                    let dst_off = (ng * local_k_tiles + kt) * group_bytes;
                    stage_words(
                        p.marker,
                        transform,
                        tile,
                        src_g,
                        &mut dst[dst_off..dst_off + group_bytes],
                    )?;
                }
                for ng in real_n_groups..local_n_groups {
                    let dst_off = (ng * local_k_tiles + kt) * group_bytes;
                    dst[dst_off..dst_off + group_bytes].copy_from_slice(&real_group);
                }
            }
            for kt in real_k_tiles..local_k_tiles {
                for ng in 0..local_n_groups {
                    let dst_off = (ng * local_k_tiles + kt) * group_bytes;
                    dst[dst_off..dst_off + group_bytes].copy_from_slice(&real_group);
                }
            }
        }
    }
    Ok(())
}

/// Tiles of `chunk` in the order of the arena: blocks of 128 outputs outermost for [`TrellisSide::Output`], blocks of
/// 128 inputs for [`TrellisSide::Input`], then input tiles, then the eight output tiles of a block.
fn dense_tiles(p: &DenseProjectionStaging, band: &Range<usize>, chunk: &Range<usize>, src: &[u8], dst: &mut [u8]) -> Result<()> {
    let tile = p.tile_bytes;
    let plain = p.tile_transform == DenseTileTransform::Plain8LaneOrder;
    let (blocks, rows) = if plain { (chunk.len(), p.local_shape[1] / 16) } else { (band.len() / 128, chunk.len()) };
    // Where the eight tiles of output block `nb` and input tile `kt` go within the chunk.
    let place = |nb: usize, kt: usize| match p.side {
        TrellisSide::Output => (nb * rows + kt) * 8 * tile,
        TrellisSide::Input => ((kt / 8 * blocks + nb) * 8 + kt % 8) * 8 * tile,
    };
    if plain {
        ensure!(tile == FITQ2_PLAIN8_TILE_BYTES, "invalid plain8 tile width {tile}");
        let k = p.global_shape[1];
        for nb in 0..blocks {
            for ni in 0..8 {
                for kt in 0..rows {
                    retile_plain8_tile_from_rows(src, k, nb * 128 + ni * 16, kt * 16, &mut dst[place(nb, kt) + ni * tile..][..tile])?;
                }
            }
        }
        return Ok(());
    }
    let transform = tile_word_transform(p.marker).with_context(|| format!("unsupported dense code {}", p.marker))?;
    let stride = p.global_shape[0] / 16 * tile;
    for kt in 0..rows {
        for nb in 0..blocks {
            let src = &src[kt * stride + nb * 8 * tile..][..8 * tile];
            stage_words(p.marker, transform, tile, src, &mut dst[place(nb, kt)..][..8 * tile])?;
        }
    }
    Ok(())
}

/// The runs of a converted chunk: the byte offset in the band and the bytes of the chunk that go there.
fn dense_places(p: &DenseProjectionStaging, band: &Range<usize>, chunk: &Range<usize>) -> Vec<(usize, Range<usize>)> {
    let (tile, rows, blocks) = (p.tile_bytes, p.local_shape[1] / 16, band.len() / 128);
    let plain = p.tile_transform == DenseTileTransform::Plain8LaneOrder;
    // (runs, bytes of one run, distance of two runs in the band, start of the first)
    let (runs, run, distance, first) = match (p.side, plain) {
        (TrellisSide::Output, false) => (blocks, chunk.len() * 8 * tile, rows * 8 * tile, chunk.start * 8 * tile),
        (TrellisSide::Output, true) => (1, chunk.len() * rows * 8 * tile, 0, chunk.start * rows * 8 * tile),
        (TrellisSide::Input, false) => (1, chunk.len() * blocks * 8 * tile, 0, chunk.start * blocks * 8 * tile),
        (TrellisSide::Input, true) => (rows / 8, chunk.len() * 64 * tile, blocks * 64 * tile, chunk.start * 64 * tile),
    };
    if run == distance { return vec![(first, 0..runs * run)]; }
    (0..runs).map(|i| (first + i * distance, i * run..(i + 1) * run)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lane that waits for a buffer when the pass fails takes no further job, also if a buffer still arrives.
    #[test]
    fn a_stopped_pass_starts_no_job() {
        let (free, lanes) = mpsc::channel();
        let (queue, stop) = (Mutex::new((lanes, 0)), AtomicBool::new(false));
        free.send(vec![0; 1]).unwrap();
        assert_eq!(claim(&queue, &stop, 3), Some((0, vec![0; 1])));
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| claim(&queue, &stop, 3));
            // Long enough for the lane to wait in the channel. Were it slower, it would only see the stop earlier.
            std::thread::sleep(Duration::from_millis(100));
            stop.store(true, Ordering::Relaxed);
            free.send(vec![0; 1]).unwrap();
            assert_eq!(waiting.join().unwrap(), None);
        });
        // A buffer that was queued before the stop, and none at all.
        free.send(vec![0; 1]).unwrap();
        assert_eq!(claim(&queue, &stop, 3), None);
        drop(free);
        assert_eq!(claim(&queue, &stop, 3), None);
        assert_eq!(queue.into_inner().unwrap().1, 1);
    }
}
