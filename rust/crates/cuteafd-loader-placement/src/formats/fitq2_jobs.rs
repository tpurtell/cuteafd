//! How a mounted FITQ 2.0 pass is cut into bounded jobs. Admission charges [`staging_bytes`]; the daemon's staging
//! ring runs [`staging_jobs`] over the same units, so what it allocates is what was planned.
use super::fitq2::{DenseProjectionStaging, DenseTileTransform, ExactTensorStaging, ExpertTileOrder, PhysicalPart, RoutedLayerStaging, RoutedProjectionSource,
    RoutedWordTransform, EXACT_STREAM_CHUNK_BYTES};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_io::{formats::dense_trellis::TrellisSide, EXPERT_READ_LANES, EXPERT_READ_WINDOW_BYTES};
use std::ops::Range;

/// Jobs that are read and converted at once, each in its own host buffer.
pub const STAGING_LANES: usize = EXPERT_READ_LANES;
/// Source and converted bytes of one job. Only a single matrix piece that cannot be cut may be larger.
pub const STAGING_JOB_BYTES: usize = EXPERT_READ_WINDOW_BYTES;
/// Unwanted bytes between two parts that are read along with them instead of ending the read.
const READ_GAP_BYTES: usize = 4096;

/// What becomes of the bytes a unit reads.
#[derive(Debug, Clone)]
pub enum StagingOp<'a> {
    Exact { tensor: &'a ExactTensorStaging, offset: usize },
    RoutedTiles(&'a RoutedProjectionSource),
    RoutedScales(&'a RoutedProjectionSource),
    RoutedInputSigns(&'a RoutedProjectionSource),
    RoutedOutputSigns(&'a RoutedProjectionSource),
    /// Tiles of one output band, which starts at byte `band_at` of the staged tiles. `chunk` counts 16-wide local
    /// input tiles, for `plain8` blocks of 128 outputs in the band.
    DenseTiles { plan: &'a DenseProjectionStaging, band: &'a Range<usize>, band_at: usize, chunk: Range<usize> },
    /// Row scales of one output band, to byte `at` of the payload.
    DenseScales { plan: &'a DenseProjectionStaging, at: usize },
    DenseInputSigns(&'a DenseProjectionStaging),
    DenseOutputSigns(&'a DenseProjectionStaging),
}

/// One read of consecutive bytes of a part, with the `out` bytes its conversion needs besides them.
#[derive(Debug, Clone)]
pub struct StagingUnit<'a> {
    pub part: &'a PhysicalPart,
    pub offset: u64,
    pub len: usize,
    pub out: usize,
    pub op: StagingOp<'a>,
}

/// Consecutive file bytes, held at `at` of the job's buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagingExtent<'a> {
    pub shard: &'a str,
    pub file: Range<u64>,
    pub at: usize,
}

#[derive(Debug, Default)]
pub struct StagingJob<'a> {
    pub extents: Vec<StagingExtent<'a>>,
    /// Bytes of all extents. The converted bytes follow them.
    pub source: usize,
    pub out: usize,
    /// Every unit with the place of its first byte in the buffer.
    pub units: Vec<(StagingUnit<'a>, usize)>,
}

impl StagingJob<'_> {
    pub fn bytes(&self) -> usize { self.source + self.out }
}

impl<'a> StagingUnit<'a> {
    fn new(part: &'a PhysicalPart, offset: usize, len: usize, out: usize, op: StagingOp<'a>) -> Result<Self> {
        let offset = offset as u64;
        ensure!(len > 0 && offset.checked_add(len as u64).is_some_and(|end| end <= part.byte_length
            && part.byte_offset.checked_add(end).is_some()),
            "{}: {len} bytes at {offset} exceed the part's {}", part.tensor_name, part.byte_length);
        Ok(Self { part, offset, len, out, op })
    }

    fn file(&self) -> Range<u64> {
        let start = self.part.byte_offset + self.offset;
        start..start + self.len as u64
    }
}

/// Destination abstraction for preplanned FITQ 2.0 arena views.
///
/// Implemented by `DeviceWeightArenaSink` for real GPU weight arenas and by
/// `HostArenaSink` for pure-CPU verification and byte-coverage tests.
pub trait Fitq2ArenaSink {
    fn write_view(&mut self, view_name: &str, offset: usize, bytes: &[u8]) -> Result<()>;
    fn zero_view(&mut self, view_name: &str, offset: usize, len: usize) -> Result<()>;
}

fn words_to_le_bytes(words: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Keep executor metadata and staged descriptor and scale bytes in sync.
pub fn routed_initial_words(
    plan: &RoutedLayerStaging,
    mut emit: impl FnMut(&str, &[i32]) -> Result<()>,
) -> Result<()> {
    emit("descriptor_map", &plan.descriptor_map)?;
    emit("global_to_combined", &plan.global_to_combined)?;
    emit("dummy_scales", &plan.dummy_scales)?;
    emit("unit_scales", &plan.unit_scales)?;
    if let Some(ragged_map) = &plan.ragged_map {
        emit("ragged_map", ragged_map)?;
    }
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

/// Initialize the resident tables and uncovered ranges before streaming the checkpoint.
pub(super) fn routed_mount_units<'a>(
    plan: &'a RoutedLayerStaging,
    sink: &mut dyn Fitq2ArenaSink,
) -> Result<Vec<StagingUnit<'a>>> {
    plan.verify_accounting()?;
    routed_initial_words(plan, |name, words| {
        sink.write_view(name, 0, &words_to_le_bytes(words))
    })?;
    for tier in &plan.tiers {
        let index = tier.tier_index;
        for (view, logical, arena) in [
            (format!("tier{index}_w13"), tier.w13_logical_bytes, tier.w13_arena_bytes),
            (format!("tier{index}_w2"), tier.w2_logical_bytes, tier.w2_arena_bytes),
        ] {
            if logical == 0 {
                sink.zero_view(&view, 0, arena)?;
            }
        }
        for (view, logical, arena) in [
            (format!("tier{index}_w13_srow"), tier.w13_srow_logical_bytes, tier.w13_srow_arena_bytes),
            (format!("tier{index}_w2_srow"), tier.w2_srow_logical_bytes, tier.w2_srow_arena_bytes),
        ] {
            // The guard of an empty tier follows its header.
            if logical == tier.srow_header_bytes {
                sink.zero_view(&view, logical, arena - logical)?;
            }
        }
    }
    if let Some(selected) = &plan.resident_experts {
        if plan.is_ragged() {
            for p in &plan.projections {
                let (tiles, scales) = p.compact_slot_slack(plan.local_intermediate / 128)?;
                if tiles > 0 {
                    sink.zero_view(&p.tiles_buffer, p.tiles_offset + p.tiles_bytes, tiles)?;
                }
                if scales > 0 {
                    sink.zero_view(&p.srow_buffer, p.srow_offset + p.row_scales_bytes, scales)?;
                }
            }
        }
        // Zero cold experts' rows in expert-indexed rotation tables so direct staging
        // matches SparkNest push (`arena.zero_padding()`) byte for byte (#1520 Step 2).
        let kinds_len = if plan.gated { 3 } else { 2 };
        let hidden_row = plan.hidden.checked_mul(2).context("FITQ hidden rotation row overflow")?;
        let inter_row = plan
            .local_intermediate
            .checked_mul(kinds_len)
            .and_then(|v| v.checked_mul(2))
            .context("FITQ intermediate rotation row overflow")?;
        for expert in 0..plan.experts {
            if selected.binary_search(&expert).is_ok() {
                continue;
            }
            if expert > 0 || !plan.fills_input_sign_row_0() {
                if plan.gated {
                    sink.zero_view("gate_suh", expert * hidden_row, hidden_row)?;
                }
                sink.zero_view("up_suh", expert * hidden_row, hidden_row)?;
            }
            sink.zero_view("down_svh", expert * hidden_row, hidden_row)?;
            sink.zero_view("intermediate_rotations", expert * inter_row, inter_row)?;
        }
    }
    if plan.is_ragged() {
        // Zero any 0-block ragged expert's empty intermediate-rotation slice (since
        // `routed_units` skips empty sign ranges rather than issuing a zero-byte file read).
        for p in &plan.projections {
            if p.in_sign_range.is_empty() && p.input_signs_bytes > 0 {
                for (view, offset) in &p.in_signs_destinations {
                    sink.zero_view(view, *offset, p.input_signs_bytes)?;
                }
            }
            if p.out_sign_range.is_empty() && p.output_signs_bytes > 0 {
                for (view, offset) in &p.out_signs_destinations {
                    sink.zero_view(view, *offset, p.output_signs_bytes)?;
                }
            }
        }
    }
    routed_units(&plan.projections)
}

/// The reads of routed projections, in plan order. A rank that owns some output tiles of every input row reads the
/// rows in one piece, with what lies between its tiles: half a row is only 6 KiB for GLM-5.4, one and a half pages, so
/// reading the halves alone takes 13 million requests per Spark and saves little through the page cache. Matrices that
/// share a stored one follow each other, because their rows alternate and are read together.
pub fn routed_units(projections: &[RoutedProjectionSource]) -> Result<Vec<StagingUnit<'_>>> {
    let mut units = Vec::with_capacity(4 * projections.len());
    for shared in projections.chunk_by(|a, b| a.weights_part == b.weights_part) {
        for p in shared {
            let (rows, tiles, tile) = (&p.k_tile_range, &p.n_tile_range, p.tile_bytes);
            let stride = p.global_shape[0] / 16;
            let local_k_tiles = p.local_shape[1] / 16;
            let local_n_tiles = p.local_shape[0] / 16;
            ensure!(
                tiles.end <= stride
                    && rows.end <= p.global_shape[1] / 16
                    && rows.len() <= local_k_tiles
                    && tiles.len() <= local_n_tiles
                    && (rows.len() == local_k_tiles || tiles.len() == local_n_tiles)
                    && local_k_tiles
                        .checked_mul(local_n_tiles)
                        .and_then(|n| n.checked_mul(tile))
                        == Some(p.tiles_bytes),
                "{}: invalid routed tile extent",
                p.record_name
            );
            if p.tiles_bytes == 0 {
                ensure!(
                    rows.is_empty() || tiles.is_empty(),
                    "{}: zero tiles_bytes with non-empty tile ranges",
                    p.record_name
                );
                continue;
            }
            ensure!(
                !rows.is_empty() && !tiles.is_empty(),
                "{}: non-zero tiles_bytes with empty tile range",
                p.record_name
            );
            let start = rows.start * stride + tiles.start;
            let end = (rows.end - 1) * stride + tiles.end;
            let as_stored = !p.has_trailing_zero_fill()
                && p.tile_order == ExpertTileOrder::InputMajor
                && p.word_transform == RoutedWordTransform::Planar
                && tiles.len() == stride;
            units.push(StagingUnit::new(
                &p.weights_part,
                start * tile,
                (end - start) * tile,
                if as_stored { 0 } else { p.tiles_bytes },
                StagingOp::RoutedTiles(p),
            )?);
        }
        for p in shared {
            let real_scale_bytes = p
                .s_row_range
                .len()
                .checked_mul(4)
                .context("FITQ routed s_row extent overflow")?;
            ensure!(
                real_scale_bytes <= p.row_scales_bytes
                    && p.s_row_range.end <= p.global_shape[0],
                "{}: invalid routed s_row extent",
                p.record_name
            );
            if p.row_scales_bytes > 0 {
                ensure!(real_scale_bytes > 0, "{}: empty s_row range for non-zero scale region", p.record_name);
                let scale_out = if real_scale_bytes < p.row_scales_bytes {
                    p.row_scales_bytes
                } else {
                    0
                };
                units.push(StagingUnit::new(
                    &p.s_row_part,
                    p.s_row_range.start * 4,
                    real_scale_bytes,
                    scale_out,
                    StagingOp::RoutedScales(p),
                )?);
            }
            if !p.in_sign_range.is_empty() {
                units.push(StagingUnit::new(
                    &p.in_signs_part,
                    0,
                    usize::try_from(p.in_signs_part.byte_length)?,
                    p.input_signs_bytes,
                    StagingOp::RoutedInputSigns(p),
                )?);
            }
            if !p.out_sign_range.is_empty() {
                units.push(StagingUnit::new(
                    &p.out_signs_part,
                    0,
                    usize::try_from(p.out_signs_part.byte_length)?,
                    p.output_signs_bytes,
                    StagingOp::RoutedOutputSigns(p),
                )?);
            }
        }
    }
    Ok(units)
}

/// The reads of dense projections, in plan order, each at most [`STAGING_JOB_BYTES`] with its converted bytes unless
/// a single step of the matrix is larger.
pub fn dense_units(projections: &[DenseProjectionStaging]) -> Result<Vec<StagingUnit<'_>>> {
    let mut units = Vec::new();
    for p in projections {
        let [n, k] = p.global_shape;
        ensure!(!p.output_bands.is_empty() && p.output_bands.iter().all(|b| !b.is_empty() && b.end <= n && b.start % 128 == 0 && b.len() % 128 == 0)
            && !p.input_range.is_empty() && p.input_range.end <= k && p.input_range.start % 16 == 0 && p.input_range.len() == p.local_shape[1]
            && p.local_shape[1] % 16 == 0 && (p.side == TrellisSide::Output || p.local_shape[1] % 128 == 0),
            "{}: invalid dense tile extent", p.record_name);
        units.push(StagingUnit::new(&p.in_signs_part, 0, usize::try_from(p.in_signs_part.byte_length)?, p.input_signs_bytes,
            StagingOp::DenseInputSigns(p))?);
        units.push(StagingUnit::new(&p.out_signs_part, 0, usize::try_from(p.out_signs_part.byte_length)?, p.output_signs_bytes,
            StagingOp::DenseOutputSigns(p))?);
        if p.tile_transform == DenseTileTransform::Plain8LaneOrder {
            // Row-major [N, K]: blocks of 128 whole rows, band by band.
            let mut band_at = 0;
            for band in &p.output_bands {
                let count = (STAGING_JOB_BYTES / (128 * (k + p.local_shape[1]))).max(1);
                for start in (0..band.len() / 128).step_by(count) {
                    let chunk = start..(start + count).min(band.len() / 128);
                    let first = (band.start + chunk.start * 128) * k + p.input_range.start;
                    let last = (band.start + chunk.end * 128 - 1) * k + p.input_range.end;
                    let out = chunk.len() * 128 * p.local_shape[1];
                    units.push(StagingUnit::new(&p.weights_part, first, last - first, out,
                        StagingOp::DenseTiles { plan: p, band, band_at, chunk })?);
                }
                band_at += band.len() * p.local_shape[1];
            }
        } else {
            // Input-major [K / 16, N / 16] tiles: whole input rows, eight at a time where a block needs eight.
            let (stride, tile, rows) = (n / 16, p.tile_bytes, p.local_shape[1] / 16);
            let step = if p.side == TrellisSide::Input { 8 } else { 1 };
            let count = (STAGING_JOB_BYTES / ((stride + p.local_shape[0] / 16) * tile) / step * step).max(step);
            for start in (0..rows).step_by(count) {
                let chunk = start..(start + count).min(rows);
                let row = p.input_range.start / 16 + start;
                let mut band_at = 0;
                // All bands of a chunk lie in the same input rows, so they are one read.
                for band in &p.output_bands {
                    let tiles = band.len() / 16;
                    units.push(StagingUnit::new(&p.weights_part, (row * stride + band.start / 16) * tile,
                        ((chunk.len() - 1) * stride + tiles) * tile, chunk.len() * tiles * tile,
                        StagingOp::DenseTiles { plan: p, band, band_at, chunk: chunk.clone() })?);
                    band_at += tiles * rows * tile;
                }
            }
        }
        let mut at = p.tiles_bytes;
        for band in &p.output_bands {
            units.push(StagingUnit::new(&p.s_row_part, band.start * 4, band.len() * 4, 0, StagingOp::DenseScales { plan: p, at })?);
            at += band.len() * 4;
        }
        ensure!(at == p.payload_bytes, "{}: staged dense payload mismatch", p.stem);
    }
    Ok(units)
}

/// The reads of tensors that are staged as they are stored.
pub fn exact_units(tensors: &[ExactTensorStaging]) -> Result<Vec<StagingUnit<'_>>> {
    let mut units = Vec::new();
    for tensor in tensors {
        let total = usize::try_from(tensor.part.byte_length)?;
        for offset in (0..total).step_by(EXACT_STREAM_CHUNK_BYTES) {
            units.push(StagingUnit::new(&tensor.part, offset, (total - offset).min(EXACT_STREAM_CHUNK_BYTES), 0,
                StagingOp::Exact { tensor, offset })?);
        }
    }
    Ok(units)
}

/// Leading units whose file bytes overlap, and the bytes they read together. They stay in one job, so that nothing is
/// read twice.
fn overlapping(units: &[StagingUnit<'_>]) -> (usize, usize) {
    let mut file = units[0].file();
    let count = 1 + units[1..].iter().take_while(|unit| {
        let next = unit.file();
        let joined = unit.part.shard == units[0].part.shard && next.start < file.end && file.start < next.end;
        if joined { file = file.start.min(next.start)..file.end.max(next.end); }
        joined
    }).count();
    (count, (file.end - file.start) as usize)
}

/// The most host memory the ring takes for `units` or any part of them: every lane holds one job. A job is one piece of
/// overlapping units or a pack of at most [`STAGING_JOB_BYTES`], and never more than everything together, so no lane
/// outgrows `lane` below. The ring keeps its lanes from pass to pass, and each is as large as the largest job it has
/// held. The largest result over the passes therefore covers all of them; their sum is not needed.
pub fn staging_bytes(units: &[StagingUnit<'_>]) -> Result<u64> {
    let (mut all, mut largest) = (0usize, 0usize);
    let mut rest = units;
    while !rest.is_empty() {
        let (count, read) = overlapping(rest);
        let bytes = rest[..count].iter().try_fold(read, |sum, unit| sum.checked_add(unit.out)).context("FITQ 2.0 staging unit overflow")?;
        all = all.checked_add(bytes + READ_GAP_BYTES).context("FITQ 2.0 staging overflow")?;
        largest = largest.max(bytes);
        rest = &rest[count..];
    }
    let lane = all.min(largest.max(STAGING_JOB_BYTES));
    u64::try_from(lane.checked_mul(STAGING_LANES).context("FITQ 2.0 staging overflow")?).context("FITQ 2.0 staging overflow")
}

/// Add `file` to the extents, joined with every one it touches or nearly touches.
fn join<'a>(extents: &mut Vec<(&'a str, Range<u64>)>, shard: &'a str, mut file: Range<u64>) {
    let gap = READ_GAP_BYTES as u64;
    extents.retain(|(other, range)| {
        let joined = *other == shard && range.start <= file.end + gap && file.start <= range.end + gap;
        if joined { file = range.start.min(file.start)..range.end.max(file.end); }
        !joined
    });
    extents.push((shard, file));
}

/// Pack consecutive units into jobs of at most [`STAGING_JOB_BYTES`], or one larger piece, and lay out their reads.
pub fn staging_jobs(units: Vec<StagingUnit<'_>>) -> Vec<StagingJob<'_>> {
    fn source(extents: &[(&str, Range<u64>)]) -> usize { extents.iter().map(|(_, r)| (r.end - r.start) as usize).sum() }
    fn close<'a>(mut extents: Vec<(&'a str, Range<u64>)>, units: Vec<StagingUnit<'a>>) -> StagingJob<'a> {
        extents.sort_unstable_by(|a, b| (a.0, a.1.start).cmp(&(b.0, b.1.start)));
        let mut job = StagingJob { source: source(&extents), out: units.iter().map(|u| u.out).sum(), ..Default::default() };
        let mut at = 0;
        for (shard, file) in extents {
            let bytes = (file.end - file.start) as usize;
            job.extents.push(StagingExtent { shard, file, at });
            at += bytes;
        }
        job.units = units.into_iter().map(|unit| {
            let file = unit.file();
            let extent = job.extents.iter().find(|e| e.shard == unit.part.shard && e.file.start <= file.start && file.end <= e.file.end)
                .expect("every unit lies in one extent of its job");
            let at = extent.at + (file.start - extent.file.start) as usize;
            (unit, at)
        }).collect();
        job
    }
    let mut jobs = Vec::new();
    let (mut extents, mut held, mut out) = (Vec::new(), Vec::new(), 0);
    let mut pieces = Vec::new();
    let mut at = 0;
    while at < units.len() {
        pieces.push(overlapping(&units[at..]).0);
        at += pieces[pieces.len() - 1];
    }
    let mut units = units.into_iter();
    for count in pieces {
        let piece = units.by_ref().take(count).collect::<Vec<_>>();
        let add = |extents: &mut Vec<_>| for unit in &piece { join(extents, unit.part.shard.as_str(), unit.file()); };
        let more = piece.iter().map(|unit| unit.out).sum::<usize>();
        let mut with = extents.clone();
        add(&mut with);
        if !held.is_empty() && source(&with) + out + more > STAGING_JOB_BYTES {
            jobs.push(close(std::mem::take(&mut extents), std::mem::take(&mut held)));
            out = 0;
            with.clear();
            add(&mut with);
        }
        extents = with;
        out += more;
        held.extend(piece);
    }
    if !held.is_empty() { jobs.push(close(extents, held)); }
    jobs
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::DType;

    fn tensor(name: &str, offset: u64, bytes: u64) -> ExactTensorStaging {
        ExactTensorStaging { record_name: name.into(), layer: -1, role: "norm".into(), dtype: DType::Bf16, shape: vec![bytes as usize / 2],
            part: PhysicalPart { shard: "model.safetensors".into(), tensor_name: name.into(), byte_offset: offset, byte_length: bytes } }
    }

    #[test]
    fn jobs_hold_every_unit_once_within_the_planned_bytes() -> Result<()> {
        // Neighbours, a small and a large gap, a tensor of several chunks, and one before the others in the file.
        let tensors = [tensor("a", 1 << 20, 512), tensor("b", (1 << 20) + 512, 1024), tensor("c", (1 << 20) + 4096, 256),
            tensor("d", 8 << 20, (21 << 20) + 6), tensor("e", 0, 2), tensor("f", 64 << 20, 7 << 20)];
        for range in [0..6, 0..3, 2..5, 3..4, 4..6] {
            let units = exact_units(&tensors[range.clone()])?;
            let count = units.len();
            // A pass over some of the tensors stays within what was planned for all of them.
            let planned = staging_bytes(&exact_units(&tensors)?)?.min(staging_bytes(&units)?) as usize;
            let jobs = staging_jobs(units);
            assert_eq!(jobs.iter().map(|j| j.units.len()).sum::<usize>(), count);
            for job in &jobs {
                assert!(job.bytes() <= STAGING_JOB_BYTES && job.bytes() * STAGING_LANES.min(jobs.len()) <= planned, "{range:?}");
                assert!(job.extents.windows(2).all(|w| w[0].at + (w[0].file.end - w[0].file.start) as usize == w[1].at));
                for (unit, at) in &job.units {
                    let file = unit.file();
                    assert!(job.extents.iter().any(|e| e.file.start <= file.start && file.end <= e.file.end
                        && *at as u64 == e.at as u64 + file.start - e.file.start));
                }
            }
        }
        let jobs = staging_jobs(exact_units(&tensors[..3])?);
        assert_eq!(jobs[0].extents, [StagingExtent { shard: "model.safetensors", file: 1 << 20..(1 << 20) + 4352, at: 0 }]);
        // Two matrices whose rows alternate in the file are read once, also when a job is full between them.
        let mut alternating = [tensor("x", 0, 5 << 20), tensor("gate", 16 << 20, (4 << 20) - 512), tensor("up", (16 << 20) + 512, (4 << 20) - 512)];
        for tensors in [&alternating[..], &alternating[1..]] {
            let jobs = staging_jobs(exact_units(tensors)?);
            assert_eq!(jobs.last().unwrap().extents, [StagingExtent { shard: "model.safetensors", file: 16 << 20..20 << 20, at: 0 }]);
            assert_eq!(jobs.last().unwrap().units.len(), 2);
        }
        alternating[2].part.shard = "other.safetensors".into();
        assert_eq!(staging_jobs(exact_units(&alternating[1..])?)[0].extents.len(), 2);
        assert_eq!(staging_bytes(&[])?, 0);
        assert!(staging_jobs(Vec::new()).is_empty());
        let mut short = tensor("short", 0, 64);
        short.part.byte_offset = u64::MAX - 8;
        assert!(exact_units(&[short]).is_err());
        Ok(())
    }
}
