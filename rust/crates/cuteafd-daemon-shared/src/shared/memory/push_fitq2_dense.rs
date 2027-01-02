//! Dense FITQ coordinator rank. The host tail is rebased past all routed sets
//! by Combined. Only the local, unrebased plan is used to check delivery.
use super::{
    HostAllocation, Tag,
    device::{Device, Stream},
    load_timing::step,
    push_consumer::PushDestination,
    push_finish::{self, Piece},
    push_fitq2_exact::exact_views,
    weight_arena::{ArenaLayout, ExpectedCoverage, LoadingArena, ReadyArena},
};
use crate::shared::experts::rtx::{
    dense::{self, HostStaging, Rect},
    push::{Combined, DensePlan},
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::{DType, memory_layout::ArenaTag};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_io::formats::{
    dense_trellis::TrellisSide,
    fitq2::{
        Bf16Rows, DECODE_ROWS, Kind, Record, RotatedRows, fitq2_marker_tile_bytes,
        retile_plain8_tile_from_rows, stage_plain8_n64_strip_into, stage_tile_words_into,
        unpack_signs_f16_range_into,
    },
};
use cuteafd_loader_placement::{
    formats::{
        fitq2::{
            DenseProjectionStaging as Projection, DenseTileTransform as Transform, PhysicalPart,
            Plain8Rot64Staging, plan_dense_staging, plan_plain8_rot64_staging,
        },
        trellis_core::CoreSplit,
    },
    plan::checkpoint::CheckpointView,
    push_load::{
        builder::{Builder, Destination},
        namespace,
    },
    serving_capacity::WeightArenaLayout,
};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ops::Range,
    path::PathBuf,
    sync::Arc,
};

/// The family supplies the same geometry and allowed splits as mounted staging.
/// Whole projections may be owned by a single rank. Split ones require both.
pub struct DenseContract<'a> {
    pub expected: &'a BTreeMap<String, Vec<usize>>,
    pub widths: &'static [usize],
    pub selection: Option<&'a dyn Fn(&CheckpointView, usize, &[Projection]) -> Result<BTreeMap<String, Selection>>>,
    pub split: &'a dyn Fn(&str) -> Option<CoreSplit>,
    /// Of a checkpoint without a FITQ manifest: where its headers have a tensor, and its type. Nothing in it is decoded
    /// or retiled, so [`Self::selection`] has to name the sources of every view.
    pub headers: Option<&'a dyn Fn(&str) -> Option<(PhysicalPart, DType)>>,
}

struct Signs {
    part: PhysicalPart,
    packed: Range<usize>,
    total: usize,
    writes: Vec<(Range<usize>, usize)>,
}

// Each block lands in the prefix of its own contiguous BF16 output extent.
struct Matrix {
    /// The decoder with the packed signs of the inputs and the outputs, empty without an output rotation.
    rotated: Option<(RotatedRows, [Range<usize>; 2])>,
    name: String,
    data: PhysicalPart,
    scales: PhysicalPart,
    first: usize,
    full_rows: usize,
    rows: usize,
    cols: usize,
    start: usize,
    tail: usize,
}

impl Matrix {
    fn tile_bytes(&self) -> Option<usize> {
        self.rotated.as_ref()?.0.tile_bytes()
    }

    fn blocks(&self) -> impl Iterator<Item = (Range<usize>, usize, usize, usize)> + '_ {
        (0..self.rows).step_by(DECODE_ROWS).map(|first| {
            let rows = first..self.rows.min(first + DECODE_ROWS);
            let values = rows.len() * self.cols;
            let len = match self.tile_bytes() {
                Some(tile) => values / 256 * tile,
                None => values,
            };
            (rows, self.start + 2 * first * self.cols, len, 2 * values)
        })
    }

    /// Every block with its rows: the packed bytes become BF16 at the same place.
    fn pieces(&self) -> impl Iterator<Item = (Piece, (&Self, Range<usize>))> {
        self.blocks().map(move |(rows, at, read, write)| (Piece { at, read, write }, (self, rows)))
    }
}

#[path = "push_fitq2_dense/packed.rs"]
mod packed;
pub use packed::{ExactOperand, PackedPlan};

#[path = "push_fitq2_dense/selection.rs"]
mod selection;
pub use selection::{Initializer, Selection, Slice};

struct Recipe {
    local: Vec<selection::Local>,
    fixes: Vec<packed::Fix>,
    matrices: Vec<Matrix>,
    decoder_bytes: usize,
    snapshot: PathBuf,
    exact: Vec<(Rect, usize)>,
    projections: Vec<(Projection, usize)>,
    plain8_rot64: Vec<(Plain8Rot64Staging, usize)>,
    signs: Vec<Signs>,
    tail: usize,
    pinned: usize,
}

fn block_columns(p: &Projection) -> usize {
    match p.side {
        TrellisSide::Output => p.local_shape[1],
        TrellisSide::Input => 128,
    }
}

const BLOCK: usize = 64 << 10;

/// Only planar tiles land in final word order with no readback.
fn block(p: &Projection) -> Result<Option<usize>> {
    let [n, k] = p.local_shape;
    ensure!(
        (1..=BLOCK).contains(&p.tile_bytes)
            && p.tiles_bytes > 0
            && p.tiles_bytes % p.tile_bytes == 0
            && fitq2_marker_tile_bytes(p.marker) == Some(p.tile_bytes)
            && Transform::from_marker(p.marker).ok() == Some(p.tile_transform)
            && n % 128 == 0
            && k % 128 == 0
            && (n / 16).checked_mul(k / 16) == Some(p.tiles_bytes / p.tile_bytes),
        "invalid FITQ dense tile geometry for {}",
        p.record_name
    );
    let width = match p.tile_transform {
        Transform::Planar => return Ok(None),
        Transform::Plain8LaneOrder => 128usize
            .checked_mul(block_columns(p))
            .context("FITQ plain8 block overflow")?,
        Transform::Fq4StagedOrder | Transform::Fq6StagedOrder => {
            p.tiles_bytes.min(BLOCK / p.tile_bytes * p.tile_bytes)
        }
    };
    ensure!(width > 0, "empty FITQ dense transform block");
    Ok(Some(width))
}

impl Recipe {
    fn new(
        view: &CheckpointView,
        layout: &WeightArenaLayout,
        projections: Vec<Projection>,
        expected: Option<&BTreeMap<String, Vec<usize>>>,
        selected: Option<BTreeMap<String, Selection>>,
        headers: Option<&dyn Fn(&str) -> Option<(PhysicalPart, DType)>>,
    ) -> Result<Self> {
        Self::build(view, layout, projections, expected, selected, None, headers)
    }

    fn build(
        view: &CheckpointView,
        layout: &WeightArenaLayout,
        projections: Vec<Projection>,
        expected: Option<&BTreeMap<String, Vec<usize>>>,
        selected: Option<BTreeMap<String, Selection>>,
        row_ranges: Option<&BTreeMap<String, Range<usize>>>,
        headers: Option<&dyn Fn(&str) -> Option<(PhysicalPart, DType)>>,
    ) -> Result<Self> {
        ensure!(
            layout.bytes() == layout.view_bytes(),
            "FITQ requires an ordinary packed arena"
        );
        let mut encoded = HashSet::new();
        let mut signs = Vec::<Signs>::new();
        let mut index = HashMap::new();
        let mut tail = 0usize;
        let mut pinned = 0;
        for p in &projections {
            for (name, bytes) in p.arena_regions() {
                ensure!(
                    layout.view(&name).is_some_and(|v| v.bytes() == bytes)
                        && encoded.insert(name.clone()),
                    "missing, duplicate or wrong-sized FITQ view {name}"
                );
            }
            for (part, total, bands, suffix) in [
                (
                    &p.in_signs_part,
                    p.global_shape[1],
                    std::slice::from_ref(&p.input_range),
                    "suh",
                ),
                (
                    &p.out_signs_part,
                    p.global_shape[0],
                    p.output_bands.as_slice(),
                    "svh",
                ),
            ] {
                let key = (part.shard.clone(), part.byte_offset, part.byte_length);
                let i = *index.entry(key).or_insert(signs.len());
                if i == signs.len() {
                    let end = tail
                        .checked_add(usize::try_from(part.byte_length)?)
                        .context("FITQ sign tail overflow")?;
                    signs.push(Signs {
                        part: part.clone(),
                        total,
                        packed: tail..end,
                        writes: Vec::new(),
                    });
                    tail = end;
                }
                let sign = &mut signs[i];
                ensure!(sign.total == total, "inconsistent FITQ sign identity");
                let target = layout.view(&format!("{}.{suffix}", p.stem)).unwrap();
                let mut at = target.offset();
                for band in bands {
                    sign.writes.push((band.clone(), at));
                    at += band.len() * 2;
                    pinned = pinned.max(band.len() * 2);
                }
                ensure!(
                    at == target.offset() + target.bytes(),
                    "incomplete FITQ signs"
                );
            }
        }
        let transforms = projections
            .into_iter()
            .map(|p| {
                let start = layout
                    .view(&format!("{}.trellis", p.stem))
                    .unwrap()
                    .offset();
                (p, start)
            })
            .collect();
        let mut plain8_rot64 = Vec::new();
        if headers.is_none() && view.fitq2().is_some() {
            let candidates = plan_plain8_rot64_staging(view, |name| {
                let stem = name.strip_suffix(".weight").unwrap_or(name);
                layout.view(&format!("{stem}.trellis")).is_some()
            })?;
            for p in candidates {
                for (name, bytes) in p.arena_regions() {
                    ensure!(
                        layout.view(&name).is_some_and(|v| v.bytes() == bytes)
                            && encoded.insert(name.clone()),
                        "missing, duplicate or wrong-sized FITQ plain8_rot64 view {name}"
                    );
                }
                for (part, total, suffix) in [
                    (&p.in_signs_part, p.shape[1], "suh"),
                    (&p.out_signs_part, p.shape[0], "svh"),
                ] {
                    let key = (part.shard.clone(), part.byte_offset, part.byte_length);
                    let i = *index.entry(key).or_insert(signs.len());
                    if i == signs.len() {
                        let end = tail
                            .checked_add(usize::try_from(part.byte_length)?)
                            .context("FITQ plain8_rot64 sign tail overflow")?;
                        signs.push(Signs {
                            part: part.clone(),
                            total,
                            packed: tail..end,
                            writes: Vec::new(),
                        });
                        tail = end;
                    }
                    let sign = &mut signs[i];
                    ensure!(sign.total == total, "inconsistent FITQ plain8_rot64 sign identity");
                    let target = layout.view(&format!("{}.{suffix}", p.stem)).unwrap();
                    sign.writes.push((0..total, target.offset()));
                    pinned = pinned.max(total * 2);
                }
                let start = layout
                    .view(&format!("{}.trellis", p.stem))
                    .unwrap()
                    .offset();
                plain8_rot64.push((p, start));
            }
        }
        for sign in &mut signs {
            sign.writes
                .sort_unstable_by_key(|(band, _)| (band.start, band.end));
        }
        let mut matrices = Vec::new();
        let mut decoder_bytes = 0;
        if headers.is_none() && (expected.is_some() || row_ranges.is_some_and(|ranges| !ranges.is_empty())) {
            let records = &view.fitq2().context("missing FITQ manifest")?.records;
            for (name, record) in records {
                if row_ranges.is_some_and(|ranges| !ranges.contains_key(name)) { continue; }
                if record.kind != Kind::Int8Row && record.kind.encoding().is_none() {
                    continue;
                }
                let Some(target) = layout.view(name) else {
                    continue;
                };
                let &[rows, cols] = record.shape.as_slice() else {
                    anyhow::bail!("invalid FITQ matrix")
                };
                let values = rows.checked_mul(cols).context("FITQ row overflow")?;
                let range = row_ranges.map_or(0..rows, |ranges| ranges[name].clone());
                ensure!(
                    encoded.insert(name.clone())
                        && expected.is_none_or(|shapes| shapes.get(name) == Some(&record.shape))
                        && !range.is_empty() && range.end <= rows
                        && values > 0
                        && (range.len() * cols).checked_mul(2) == Some(target.bytes()),
                    "{name}: invalid FITQ matrix layout"
                );
                let (rotated, packed, field, scale, width) =
                    if let Some(encoding) = record.kind.encoding() {
                        let decoder = RotatedRows::new(encoding, [rows, cols]).with_context(|| name.clone())?;
                        ensure!(range.start % decoder.row_step() == 0 && range.end % decoder.row_step() == 0,
                            "{name}: incomplete FITQ row blocks");
                        // Packed signs in the tail, shared with the encoded matrices that link to the same record.
                        let mut packed_signs = |record: &Record, field, total: usize| -> Result<Range<usize>> {
                            let part = PhysicalPart::from_record(record, field)?;
                            ensure!(
                                part.byte_length == 4 * total.div_ceil(32) as u64,
                                "{name}: invalid {field}"
                            );
                            if let Some(sign) = signs.iter().find(|s| {
                                s.part.shard == part.shard
                                    && s.part.byte_offset == part.byte_offset
                                    && s.part.byte_length == part.byte_length
                            }) {
                                ensure!(sign.total == total, "inconsistent FITQ sign identity");
                                return Ok(sign.packed.clone());
                            }
                            let packed = tail..tail
                                .checked_add(4 * total.div_ceil(32))
                                .context("FITQ sign tail overflow")?;
                            tail = packed.end;
                            signs.push(Signs { part, total, packed: packed.clone(), writes: vec![] });
                            Ok(packed)
                        };
                        let link = encoding.sign_in;
                        let sign = records.get(link).with_context(|| format!("{name}: missing {link}"))?;
                        ensure!(sign.kind == Kind::Signs && sign.shape == [cols], "{name}: invalid {link}");
                        let inputs = packed_signs(sign, "bits", cols)?;
                        let outputs = if encoding.rot_out > 1 { packed_signs(record, "out_signs", rows)? } else { 0..0 };
                        let packed = decoder.encoded_bytes(rows)?;
                        let field = decoder.field();
                        decoder_bytes = decoder_bytes.max(decoder.scratch_bytes()?
                            .checked_mul(push_finish::THREADS).context("FITQ decoder scratch overflow")?);
                        (Some((decoder, [inputs, outputs])), packed, field, "s_row", 4)
                    } else {
                        (None, values, "u8", "scale", 2)
                    };
                let data = PhysicalPart::from_record(record, field)?;
                let scales = PhysicalPart::from_record(record, scale)?;
                ensure!(
                    data.byte_length == packed as u64
                        && scales.byte_length == (width * rows) as u64,
                    "{name}: invalid FITQ row parts"
                );
                matrices.push(Matrix {
                    rotated,
                    name: name.clone(),
                    data,
                    scales,
                    full_rows: rows,
                    first: range.start,
                    rows: range.len(),
                    cols,
                    start: target.offset(),
                    tail,
                });
                tail = tail
                    .checked_add(width * range.len())
                    .context("FITQ scale tail overflow")?;
            }
        }
        pinned = pinned
            .max(push_finish::window(push_finish::WINDOW, matrices.iter().flat_map(Matrix::pieces).map(|(piece, _)| Ok(piece)))?);
        let mut recipe = Self {
            local: Vec::new(),
            fixes: Vec::new(),
            matrices,
            decoder_bytes,
            snapshot: view.snapshot().to_owned(),
            exact: Vec::new(),
            projections: transforms,
            plain8_rot64,
            signs,
            tail,
            pinned,
        };
        recipe.pinned = pinned
            .max(push_finish::window(push_finish::WINDOW, recipe.reordered().map(|piece| Ok(piece?.0)))?)
            .max(push_finish::window(push_finish::WINDOW, recipe.reordered_plain8_rot64().map(|piece| Ok(piece.0)))?);
        if let Some(ranges) = row_ranges {
            ensure!(recipe.matrices.len() == ranges.len(), "missing FITQ row matrix");
        } else if let Some(selected) = selected {
            recipe.select(view, layout, &encoded, selected, headers)?;
        } else {
            recipe.exact = exact_views(view, layout, |name| encoded.contains(name))?;
        }
        Ok(recipe)
    }

    // One recipe shared by the wire plan and receiver. Count retained capacities,
    // including nested buffers. The arena keeps the original weight layout.
    fn heap_bytes(&self) -> usize {
        fn part(p: &PhysicalPart) -> usize {
            p.shard.capacity() + p.tensor_name.capacity()
        }
        size_of::<Self>()
            + self.local_bytes()
            + self.fixes.capacity() * size_of::<packed::Fix>()
            + self.matrices.capacity() * size_of::<Matrix>()
            + self
                .matrices
                .iter()
                .map(|e| e.name.capacity() + part(&e.data) + part(&e.scales))
                .sum::<usize>()
            + self.snapshot.capacity()
            + self.exact.capacity() * size_of::<(Rect, usize)>()
            + self
                .exact
                .iter()
                .map(|(r, _)| r.name.capacity() + r.path.capacity())
                .sum::<usize>()
            + self.signs.capacity() * size_of::<Signs>()
            + self
                .signs
                .iter()
                .map(|s| part(&s.part) + s.writes.capacity() * size_of::<(Range<usize>, usize)>())
                .sum::<usize>()
            + self.projections.capacity() * size_of::<(Projection, usize)>()
            + self
                .projections
                .iter()
                .map(|(p, _)| {
                    p.record_name.capacity()
                        + p.stem.capacity()
                        + p.sign_in_record.capacity()
                        + p.output_bands.capacity() * size_of::<Range<usize>>()
                        + part(&p.weights_part)
                        + part(&p.s_row_part)
                        + part(&p.in_signs_part)
                        + part(&p.out_signs_part)
                })
                .sum::<usize>()
            + self.plain8_rot64.capacity() * size_of::<(Plain8Rot64Staging, usize)>()
            + self
                .plain8_rot64
                .iter()
                .map(|(p, _)| {
                    p.record_name.capacity()
                        + p.stem.capacity()
                        + p.sign_in_record.capacity()
                        + part(&p.u8_part)
                        + part(&p.s_row_part)
                        + part(&p.in_signs_part)
                        + part(&p.out_signs_part)
                })
                .sum::<usize>()
    }

    fn append(&self, b: &mut Builder, rank: u32, host: u64, base: u64) -> Result<()> {
        let offset = |at: usize| {
            base.checked_add(at as u64)
                .context("FITQ destination offset overflow")
        };
        for (rect, at) in &self.exact {
            dense::append(rect, b, rank, offset(*at)?)?;
        }
        for local in &self.local {
            if let Some((rect, at)) = local.host.as_deref() {
                let offset = host
                    .checked_add(*at as u64)
                    .context("FITQ host transform offset overflow")?;
                dense::append(rect, b, rank, offset)?;
            }
        }
        let mut source = b.fitq2_sources(&self.snapshot)?;
        for e in &self.matrices {
            let data = source(&e.data)?;
            for (rows, at, len, _) in e.blocks() {
                let dst = Destination {
                    rank,
                    offset: offset(at)?,
                    bytes: len as u64,
                };
                if let Some(tile) = e.tile_bytes() {
                    let run = rows.len() / 16 * tile;
                    b.rows(
                        &data,
                        ((e.first + rows.start) / 16 * tile) as u64,
                        (e.cols / 16).try_into()?,
                        run.try_into()?,
                        (e.full_rows / 16 * tile) as u64,
                        run as u64,
                        dst,
                    )?;
                } else {
                    b.contiguous(&data, ((e.first + rows.start) * e.cols) as u64, len as u64, dst)?;
                }
            }
            let width = e.scales.byte_length / e.full_rows as u64;
            let bytes = e.rows as u64 * width;
            b.contiguous(
                &source(&e.scales)?,
                e.first as u64 * width,
                bytes,
                Destination {
                    rank,
                    offset: host
                        .checked_add(e.tail as u64)
                        .context("FITQ scale offset overflow")?,
                    bytes,
                },
            )?;
        }
        for sign in &self.signs {
            let bytes = sign.part.byte_length;
            b.contiguous(
                &source(&sign.part)?,
                0,
                bytes,
                Destination {
                    rank,
                    offset: host
                        .checked_add(sign.packed.start as u64)
                        .context("FITQ tail offset overflow")?,
                    bytes,
                },
            )?;
        }
        for (p, start) in &self.projections {
            let weights = source(&p.weights_part)?;
            let scales = source(&p.s_row_part)?;
            let [n, k] = p.global_shape;
            let k0 = p.input_range.start;
            let width = p.local_shape[1];
            let mut at = *start;
            let mut scale = at + p.tiles_bytes;
            let dst = |at: usize, bytes: usize| -> Result<Destination> {
                Ok(Destination {
                    rank,
                    offset: offset(at)?,
                    bytes: bytes as u64,
                })
            };
            for band in &p.output_bands {
                let bytes = band.len() * 4;
                b.contiguous(
                    &scales,
                    (band.start * 4) as u64,
                    bytes as u64,
                    dst(scale, bytes)?,
                )?;
                scale += bytes;
                if p.tile_transform == Transform::Plain8LaneOrder {
                    // Output: 128 x local K. Input: K-block first, then N-block.
                    let cols = block_columns(p);
                    for col in p.input_range.clone().step_by(cols) {
                        let len = band.len() * cols;
                        b.rows(
                            &weights,
                            (band.start * k + col) as u64,
                            band.len().try_into()?,
                            cols.try_into()?,
                            k as u64,
                            cols as u64,
                            dst(at, len)?,
                        )?;
                        at += len;
                    }
                } else {
                    // A run spans eight adjacent N tiles. Each entry must be monotone
                    // in both source and destination, hence one per transposed block.
                    let run = 8 * p.tile_bytes;
                    let pitch = n / 16 * p.tile_bytes;
                    let step = block_columns(p);
                    for col in (k0..k0 + width).step_by(step) {
                        for row in band.clone().step_by(128) {
                            let start = col / 16 * pitch + row / 16 * p.tile_bytes;
                            let len = step / 16 * run;
                            b.rows(
                                &weights,
                                start as u64,
                                (step / 16).try_into()?,
                                run.try_into()?,
                                pitch as u64,
                                run as u64,
                                dst(at, len)?,
                            )?;
                            at += len;
                        }
                    }
                }
            }
            ensure!(
                at == *start + p.tiles_bytes
                    && scale == *start + p.tiles_bytes + p.row_scales_bytes,
                "incomplete FITQ dense projection"
            );
        }
        for (p, start) in &self.plain8_rot64 {
            let weights = source(&p.u8_part)?;
            let scales = source(&p.s_row_part)?;
            b.contiguous(
                &weights,
                0,
                p.tiles_bytes as u64,
                Destination {
                    rank,
                    offset: offset(*start)?,
                    bytes: p.tiles_bytes as u64,
                },
            )?;
            b.contiguous(
                &scales,
                0,
                p.row_scales_bytes as u64,
                Destination {
                    rank,
                    offset: offset(*start + p.tiles_bytes)?,
                    bytes: p.row_scales_bytes as u64,
                },
            )?;
        }
        Ok(())
    }

    /// 64-row strips of native `#1405` `plain8` (`rot_in=128, rot_out=64`) matrices rewritten in place
    /// from row-major `[64, K]` to N64-major lane-order `[K/16, 4, 256]` tiles.
    fn reordered_plain8_rot64(&self) -> impl Iterator<Item = (Piece, usize)> + '_ {
        self.plain8_rot64.iter().flat_map(|(p, start)| {
            let [n, k] = p.shape;
            let strip_bytes = 64 * k;
            (0..(n / 64)).map(move |strip_idx| {
                let at = start + strip_idx * strip_bytes;
                (Piece { at, read: strip_bytes, write: strip_bytes }, k)
            })
        })
    }

    /// The tiles that need another order than the package's, in the blocks that one thread takes at a time.
    fn reordered(&self) -> impl Iterator<Item = Result<(Piece, &Projection)>> {
        self.projections.iter().flat_map(|(p, start)| {
            let (width, error) = match block(p) {
                Ok(width) => (width, None),
                Err(error) => (None, Some(Err(error))),
            };
            error.into_iter().chain(width.into_iter().flat_map(move |width| (0..p.tiles_bytes).step_by(width).map(move |pos| {
                let bytes = width.min(p.tiles_bytes - pos);
                Ok((Piece { at: start + pos, read: bytes, write: bytes }, p))
            })))
        })
    }

    /// Compute demand before a host budget exists. Use the exact tail size as
    /// the layout capacity here. This does not authorize allocation.
    /// Receiver preparation must check the full staging cost, including the
    /// tail in table_bytes, against the independently admitted rank budget.
    fn price(
        &self,
        weights: &WeightArenaLayout,
    ) -> Result<(ArenaLayout, ExpectedCoverage, HostStaging)> {
        let bytes = weights.bytes();
        let layout = ArenaLayout::new([bytes], bytes)?.with_validation(self.tail, self.tail)?;
        let mut builder = Builder::new(
            &namespace(&self.snapshot)?.0,
            vec![layout.logical_bytes() as u64],
        );
        self.append(&mut builder, 0, bytes as u64, 0)?;
        let coverage = ExpectedCoverage::from_plan(&builder.finish()?, 0)?;
        for e in &self.matrices {
            let mut next = e.start;
            for (_, at, len, output) in e.blocks() {
                ensure!(
                    at == next
                        && len < output
                        && coverage.contains(at as u64, len as u64)
                        && !coverage.overlaps((at + len) as u64, (at + output) as u64),
                    "invalid packed FITQ row coverage"
                );
                next += output;
            }
            ensure!(
                next - e.start == weights.view(&e.name).unwrap().bytes(),
                "incomplete BF16 matrix"
            );
        }
        for (r, at) in &self.exact {
            ensure!(
                coverage.contains(*at as u64, r.bytes() as u64),
                "missing FITQ payload {}",
                r.name
            );
        }
        for local in &self.local { local.check(&coverage)?; }
        for fix in &self.fixes {
            fix.check(&coverage)?;
        }
        for (name, target) in weights.views() {
            if name.ends_with(".trellis") {
                ensure!(
                    coverage.contains(target.offset() as u64, target.bytes() as u64),
                    "missing FITQ payload {name}"
                );
            }
        }
        ensure!(
            self.tail == 0 || coverage.contains(bytes as u64, self.tail as u64),
            "missing packed FITQ host data"
        );
        let staging = HostStaging {
            staging_bytes: self.pinned,
            largest_step: self.pinned,
            table_bytes: self
                .tail
                .checked_add(self.decoder_bytes)
                .and_then(|n| n.checked_add(coverage.heap_bytes()))
                .and_then(|n| n.checked_add(self.heap_bytes()))
                .context("FITQ host overflow")?,
        };
        Ok((layout, coverage, staging))
    }

    fn prepare<'a, 'd>(
        self,
        weights: WeightArenaLayout,
        device: Device<'d>,
        out: &'a mut Option<ReadyArena<'d>>,
        budget: usize,
    ) -> Result<(DensePlan, Receiver<'a, 'd>)> {
        let bytes = weights.bytes();
        let (layout, coverage, staging) = self.price(&weights)?;
        ensure!(
            staging.bytes()? <= budget,
            "FITQ dense host admission exceeded"
        );
        let receiver = self.receiver(device, out, layout.with_weights(weights)?, coverage)?;
        let wire = receiver.recipe.clone();
        let plan = DensePlan {
            base: (bytes as u64)
                .checked_next_multiple_of(256)
                .context("FITQ rank base overflow")?,
            host_bytes: wire.tail as u64,
            host_staging: staging,
            peer_copies: vec![],
            append: Box::new(move |b, rank, host| wire.append(b, rank, host, 0)),
        };
        Ok((plan, receiver))
    }

    fn receiver<'a, 'd>(
        self,
        device: Device<'d>,
        out: &'a mut Option<ReadyArena<'d>>,
        layout: ArenaLayout,
        coverage: ExpectedCoverage,
    ) -> Result<Receiver<'a, 'd>> {
        let owner = LoadingArena::new(
            device,
            layout,
            coverage,
            ArenaTag::weights("fitq2/coordinator"),
        )?;
        Ok(Receiver {
            recipe: Arc::new(self),
            owner,
            out,
        })
    }
}

pub(crate) struct Receiver<'a, 'd> {
    recipe: Arc<Recipe>,
    owner: LoadingArena<'d>,
    out: &'a mut Option<ReadyArena<'d>>,
}

impl PushDestination for Receiver<'_, '_> {
    type Delivered = ();
    fn belongs_to(&self, device: Device<'_>) -> bool {
        self.owner.belongs_to(device)
    }
    fn logical_bytes(&self) -> usize {
        self.owner.logical_bytes()
    }
    fn device_bytes(&self) -> usize {
        self.owner.device_bytes()
    }
    fn check_fragment(&self, offset: u64, bytes: u64) -> Result<()> {
        self.owner.check_fragment(offset, bytes)
    }
    fn destination(&self, offset: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
        self.owner.destination(offset, bytes)
    }
    fn inspect_device_fragment(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.owner.inspect_device_fragment(offset, bytes)
    }
    fn copy_validation(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.owner.copy_validation(offset, bytes)
    }
    fn copied(&mut self, offset: u64, bytes: u64) -> Result<()> {
        self.owner.copied(offset, bytes)
    }
    fn done(self) -> Result<()> {
        let recipe = self.recipe;
        *self.out = Some(self.owner.done()?.initialize(|arena| {
            if recipe.pinned == 0 {
                return Ok(());
            }
            let device = arena.device();
            let id = Some(device.id);
            let stream = Stream::new(device)?;
            let mut scratch = device.run(|| {
                HostAllocation::new(
                    device.library,
                    recipe.pinned,
                    Tag::staging("shared/fitq2-dense"),
                )
            })?;
            let window = scratch.buffer;
            let upload = |at: usize, len: usize| -> Result<()> {
                let dst = arena.buffer(at..at + len)?;
                device.run(|| device.library.copy_host_buffer_h2d(dst, window, len))
            };
            step(id, "core: generated and transposed tensors", recipe.local.iter().map(|l| l.bytes()).sum(), || -> Result<()> {
                for local in &recipe.local { local.run(arena, &stream, scratch.bytes_mut(), &upload)?; }
                Ok(())
            })?;
            step(id, "core: BF16 to FP32", recipe.fixes.iter().map(|f| f.extent).sum(), || -> Result<()> {
                let scratch = scratch.bytes_mut();
                for fix in &recipe.fixes {
                    if fix.raw > 0 {
                        let src = arena.buffer(fix.start..fix.start + fix.raw)?;
                        if let Err(err) = stream.copy_d2h(&mut scratch[..fix.raw], src) {
                            stream.drain_or_abort("FITQ packed readback");
                            return Err(err);
                        }
                    }
                    fix.expand(&mut scratch[..fix.extent]);
                    upload(fix.start, fix.extent)?;
                }
                Ok(())
            })?;
            // The mounted loader decodes the same matrices with several threads too.
            let tail = arena.validation();
            step(id, "core: decode matrices to BF16", recipe.matrices.iter().map(|e| 2 * e.rows * e.cols).sum(), || {
                let matrices = recipe.matrices.iter().flat_map(Matrix::pieces).map(Ok);
                push_finish::rewrite(arena, &stream, &mut scratch, push_finish::WINDOW, matrices, |(e, rows), packed, out| {
                    let scales = &tail[e.tail..];
                    match &e.rotated {
                        Some((decoder, signs)) => decoder.decode(
                            &e.name,
                            e.first + rows.start..e.first + rows.end,
                            &scales[4 * rows.start..4 * rows.end],
                            signs.each_ref().map(|signs| &tail[signs.clone()]),
                            packed,
                            out,
                        ),
                        None => Bf16Rows::decode_int8_block(
                            &e.name,
                            e.first + rows.start..e.first + rows.end,
                            e.cols,
                            &scales[2 * rows.start..2 * rows.end],
                            packed,
                            out,
                        ),
                    }
                })
            })?;
            step(id, "core: signs", recipe.signs.iter().map(|s| s.packed.len()).sum(), || -> Result<()> {
                let scratch = scratch.bytes_mut();
                for sign in &recipe.signs {
                    for dests in sign.writes.chunk_by(|a, b| a.0 == b.0) {
                        let range = &dests[0].0;
                        let len = range.len() * 2;
                        unpack_signs_f16_range_into(
                            &arena.validation()[sign.packed.clone()],
                            sign.total,
                            range.clone(),
                            &mut scratch[..len],
                        )?;
                        for (_, at) in dests {
                            upload(*at, len)?;
                        }
                    }
                }
                Ok(())
            })?;
            let tiles = recipe.projections.iter().filter(|(p, _)| p.tile_transform != Transform::Planar);
            step(id, "core: order of the tiles", tiles.map(|(p, _)| p.tiles_bytes).sum(), || {
                push_finish::rewrite(arena, &stream, &mut scratch, push_finish::WINDOW, recipe.reordered(), |p, raw, out| {
                    if p.tile_transform != Transform::Plain8LaneOrder {
                        return raw.chunks_exact(p.tile_bytes).zip(out.chunks_exact_mut(p.tile_bytes))
                            .try_for_each(|(raw, tile)| Ok(stage_tile_words_into(p.marker, raw, tile)?));
                    }
                    let columns = block_columns(p);
                    out.chunks_exact_mut(p.tile_bytes).enumerate().try_for_each(|(i, tile)| {
                        Ok(retile_plain8_tile_from_rows(raw, columns, i % 8 * 16, i / 8 * 16, tile)?)
                    })
                })
            })?;
            if !recipe.plain8_rot64.is_empty() {
                let scale_bytes: usize = recipe
                    .plain8_rot64
                    .iter()
                    .map(|(p, _)| p.row_scales_bytes)
                    .sum();
                step(id, "core: plain8 rot64 scales", scale_bytes, || -> Result<()> {
                    let buf = scratch.bytes_mut();
                    let chunk_cap = buf.len() & !3;
                    ensure!(
                        chunk_cap >= 4,
                        "plain8 rot64 scale validation scratch too small"
                    );
                    for (p, start) in &recipe.plain8_rot64 {
                        let base = start + p.tiles_bytes;
                        let total = p.row_scales_bytes;
                        ensure!(
                            total == p.shape[0] * 4,
                            "{}: invalid plain8 rot64 s_row extent",
                            p.record_name
                        );
                        let mut at = 0usize;
                        while at < total {
                            let take = (total - at).min(chunk_cap);
                            let src = arena.buffer(base + at..base + at + take)?;
                            if let Err(err) = stream.copy_d2h(&mut buf[..take], src) {
                                stream.drain_or_abort("FITQ plain8 rot64 scale readback");
                                return Err(err);
                            }
                            for (i, word) in buf[..take].chunks_exact(4).enumerate() {
                                let row = at / 4 + i;
                                let v = f32::from_le_bytes(word.try_into().unwrap());
                                ensure!(
                                    v.is_finite(),
                                    "{}: non-finite plain8 rot64 s_row[{row}] = {v}",
                                    p.record_name
                                );
                            }
                            at += take;
                        }
                    }
                    Ok(())
                })?;
                let bytes: usize = recipe.plain8_rot64.iter().map(|(p, _)| p.tiles_bytes).sum();
                step(id, "core: plain8 rot64 tiles", bytes, || {
                    push_finish::rewrite(
                        arena,
                        &stream,
                        &mut scratch,
                        push_finish::WINDOW,
                        recipe.reordered_plain8_rot64().map(Ok),
                        |k, raw, out| stage_plain8_n64_strip_into(raw, *k, out),
                    )
                })?;
            }
            stream.destroy()
        })?);
        Ok(())
    }
}

fn rank_recipe(
    view: &CheckpointView,
    layout: &WeightArenaLayout,
    rank: usize,
    ranks: usize,
    contract: Option<&DenseContract<'_>>,
) -> Result<Recipe> {
    let mut projections = Vec::new();
    let headers = contract.and_then(|c| c.headers);
    ensure!(
        headers.is_none()
            || view.fitq2().is_none() && contract.is_some_and(|c| c.selection.is_some()),
        "a dense push from headers needs the family's sources and no FITQ manifest"
    );
    if let Some(c) = contract.filter(|_| headers.is_none()) {
        for p in plan_dense_staging(view, c.expected, c.widths, rank, ranks, c.split)? {
            if p.ranks == 1
                && p.arena_regions()
                    .iter()
                    .all(|(name, _)| layout.view(name).is_none())
            {
                continue;
            }
            projections.push(p);
        }
    }
    let selected = contract.and_then(|c| c.selection).map(|f| f(view, rank, &projections)).transpose()?;
    Recipe::new(view, layout, projections, contract.map(|c| c.expected), selected, headers)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenseHostDemand {
    /// Packed signs, row scales and transform inputs, already included in staging.table_bytes.
    pub tail: usize,
    pub staging: HostStaging,
}

/// Retained dense host demand for concurrent coordinator ranks, excluding the transport ring.
/// Preparation independently checks these bounds before constructing each receiver.
pub fn host_demand<const N: usize>(
    view: &CheckpointView,
    layouts: &[WeightArenaLayout; N],
    contract: Option<&DenseContract<'_>>,
) -> Result<[DenseHostDemand; N]> {
    ensure!(matches!(N, 1 | 2), "FITQ requires one or two RTX ranks");
    let mut demand = [DenseHostDemand::default(); N];
    for (rank, layout) in layouts.iter().enumerate() {
        let recipe = rank_recipe(view, layout, rank, N, contract)?;
        let (_, _, staging) = recipe.price(layout)?;
        staging.bytes()?;
        demand[rank] = DenseHostDemand {
            tail: recipe.tail,
            staging,
        };
    }
    Ok(demand)
}

impl DenseHostDemand {
    /// A coordinator FITQ rank unregisters its receive ring before Done, then
    /// runs the dense and routed initializers serially on its receiver thread.
    /// Sum the per-rank peaks across cards. Tails and coverage are separate.
    pub fn coordinator_pinned_peak(&self, routed_pinned: usize) -> Result<usize> {
        let ring = crate::shared::experts::rtx::push::ring_bytes()?;
        Ok(ring.max(self.staging.staging_bytes).max(routed_pinned))
    }

    // Combined::done consumes and drops the exact initializer (including
    // its pinned buffer) before starting the dense one on this rank.
    pub fn with_packed(self, packed: &PackedPlan) -> Result<HostStaging> {
        let a = self.staging;
        let b = packed.staging();
        let total = HostStaging {
            staging_bytes: a.staging_bytes.max(b.staging_bytes),
            largest_step: a.largest_step.max(b.largest_step),
            table_bytes: a
                .table_bytes
                .checked_add(b.table_bytes)
                .context("FITQ coordinator tables overflow")?,
        };
        total.bytes()?;
        Ok(total)
    }
}

type Pair<'a, 'd> = Combined<Receiver<'a, 'd>, Receiver<'a, 'd>>;

pub(crate) fn prepare_packed<'a, 'd, const N: usize>(
    view: &CheckpointView,
    layouts: [WeightArenaLayout; N],
    packed: [PackedPlan; N],
    devices: [Device<'d>; N],
    contract: Option<DenseContract<'_>>,
    budgets: [usize; N],
    outputs: &'a mut [Option<ReadyArena<'d>>; N],
    exact: &'a mut [Option<ReadyArena<'d>>; N],
) -> Result<(Vec<DensePlan>, Vec<Pair<'a, 'd>>)> {
    let mut admitted = Vec::new();
    for (rank, (layout, pack)) in layouts.into_iter().zip(packed).enumerate() {
        ensure!(
            pack.matches_snapshot(view) && pack.layout().id() != layout.id(),
            "invalid FITQ packed arena identity"
        );
        let recipe = rank_recipe(view, &layout, rank, N, contract.as_ref())?;
        let (arena, coverage, staging) = recipe.price(&layout)?;
        let demand = DenseHostDemand {
            tail: recipe.tail,
            staging,
        };
        let combined = demand.with_packed(&pack)?;
        ensure!(
            combined.bytes()? <= budgets[rank],
            "FITQ combined host admission exceeded"
        );
        let base = pack
            .layout()
            .bytes()
            .checked_next_multiple_of(256)
            .and_then(|n| n.checked_add(layout.bytes().checked_next_multiple_of(256)?))
            .context("FITQ combined base overflow")?;
        base.checked_add(recipe.tail)
            .context("FITQ combined tail overflow")?;
        admitted.push((
            arena.with_weights(layout)?,
            pack,
            recipe,
            coverage,
            combined,
            base,
        ));
    }
    let mut ranks = Vec::new();
    for (rank, ((layout, pack, recipe, coverage, combined, base), (core_out, exact_out))) in
        admitted
            .into_iter()
            .zip(outputs.iter_mut().zip(exact))
            .enumerate()
    {
        let budget = pack.staging().bytes()?;
        let (first, left) = pack.prepare(devices[rank], exact_out, budget)?;
        let right = recipe.receiver(devices[rank], core_out, layout, coverage)?;
        // Exact has no host tail. Its aligned span shifts only dense device
        // offsets. The outer Combined places dense signs after *all* sets.
        let offset = first.base;
        let wire = right.recipe.clone();
        let plan = DensePlan {
            base: base as u64,
            host_bytes: wire.tail as u64,
            host_staging: combined,
            peer_copies: vec![],
            append: Box::new(move |b, rank, host| {
                (first.append)(b, rank, host)?;
                wire.append(b, rank, host, offset)
            }),
        };
        ranks.push((plan, Combined::new(left, offset, right)?));
    }
    Ok(ranks.into_iter().unzip())
}

/// Encoded views of a combined arena. The caller must fill all remaining views
/// (including family-specific packed operands) before publishing the weights.
pub struct EncodedRank<'a> {
    pub layout: &'a WeightArenaLayout,
    pub projections: &'a [Projection],
    pub rows: BTreeMap<String, Range<usize>>,
}

impl EncodedRank<'_> {
    fn recipe(&self, view: &CheckpointView) -> Result<Recipe> {
        Recipe::build(view, self.layout, self.projections.to_vec(), None, None, Some(&self.rows), None)
    }

    pub fn demand(&self, view: &CheckpointView) -> Result<DenseHostDemand> {
        let recipe = self.recipe(view)?;
        let (_, _, staging) = recipe.price(self.layout)?;
        Ok(DenseHostDemand { tail: recipe.tail, staging })
    }
}

/// The standalone FITQ group for preplanned projections, optionally with routed experts.
pub fn load_encoded<'d, const N: usize>(
    view: &CheckpointView,
    devices: [Device<'d>; N],
    ranks: [EncodedRank<'_>; N],
    sets: Vec<[super::push_fitq2::RtxSet; N]>,
) -> Result<Vec<super::push_fitq2_exact::CoordinatorWeights<'d>>> {
    load_encoded_at(view, devices, ranks, sets, None)
}

/// [`load_encoded`] on push endpoint `socket` (None: the configured one).
pub fn load_encoded_at<'d, const N: usize>(
    view: &CheckpointView,
    devices: [Device<'d>; N],
    ranks: [EncodedRank<'_>; N],
    sets: Vec<[super::push_fitq2::RtxSet; N]>,
    socket: Option<String>,
) -> Result<Vec<super::push_fitq2_exact::CoordinatorWeights<'d>>> {
    use crate::shared::experts::rtx::push::{CoordinatorExperts, CoordinatorPush, PushPolicy};
    let policy = PushPolicy::for_snapshot(view.snapshot())?;
    ensure!(policy == PushPolicy::Required && matches!(N, 1 | 2), "expected a SparkNest FITQ rank group");
    let mut core: [_; N] = std::array::from_fn(|_| None);
    let mut dense = Vec::new();
    for ((rank, device), out) in ranks.into_iter().zip(devices).zip(&mut core) {
        let budget = rank.demand(view)?.staging.bytes()?;
        dense.push(rank.recipe(view)?.prepare(rank.layout.clone(), device, out, budget)?);
    }
    let push = CoordinatorPush::prepare_alone_group(view.snapshot(), None, N, CoordinatorExperts::fitq2_sets(sets), socket,
        Some(view.clone()))?;
    let (received, ()) = push.receive_sets_with(devices.to_vec(), None, 0, Some(Ok(dense.into_iter().unzip())), || ());
    let received = policy.committed(received)?.context("required FITQ group did not commit")?;
    super::push_fitq2_exact::CoordinatorWeights::committed(core, std::array::from_fn(|_| None), received)
}

pub(crate) fn prepare<'a, 'd, const N: usize>(
    view: &CheckpointView,
    layouts: [WeightArenaLayout; N],
    devices: [Device<'d>; N],
    contract: Option<DenseContract<'_>>,
    budgets: [usize; N],
    outputs: &'a mut [Option<ReadyArena<'d>>; N],
) -> Result<(Vec<DensePlan>, Vec<Receiver<'a, 'd>>)> {
    let mut ranks = Vec::new();
    for (rank, (layout, out)) in layouts.into_iter().zip(outputs).enumerate() {
        ranks.push(
            rank_recipe(view, &layout, rank, N, contract.as_ref())?.prepare(
                layout,
                devices[rank],
                out,
                budgets[rank],
            )?,
        );
    }
    Ok(ranks.into_iter().unzip())
}

#[cfg(test)]
fn land_receiver(
    root: &std::path::Path,
    device: Device<'_>,
    layout: &WeightArenaLayout,
    plan: &DensePlan,
    mut receiver: Receiver<'_, '_>,
) -> Result<()> {
    use cuteafd_loader_placement::push_load::builder::test_helpers::land;
    let mut builder = Builder::new(root, vec![plan.base + plan.host_bytes]);
    (plan.append)(&mut builder, 0, plan.base)?;
    let checked = builder.finish()?;
    let recipe = &receiver.recipe;
    assert_eq!(
        plan.host_staging.table_bytes,
        recipe.tail
            + recipe.decoder_bytes
            + recipe.heap_bytes()
            + ExpectedCoverage::from_plan(&checked, 0)?.heap_bytes()
    );
    let image = land(&checked, root).pop().unwrap();
    device.run(|| {
        device.library.copy_h2d(
            receiver.destination(0, layout.bytes())?,
            &image[..layout.bytes()],
        )
    })?;
    for entry in checked.plan.entries.iter().rev() {
        let pattern = &checked.plan.patterns[entry.pattern as usize];
        for (_, dst) in pattern.runs().into_iter().rev() {
            let at = entry.dst_base + dst;
            if at < plan.base {
                receiver.copied(at, pattern.run as u64)?;
            } else {
                receiver.copy_validation(
                    at - plan.base + layout.bytes() as u64,
                    &image[at as usize..at as usize + pattern.run as usize],
                )?;
            }
        }
    }
    receiver.done()
}

/// Compare the committed dense views and a routed layer per RTX rank with mounted staging.
#[cfg(feature = "test-support")]
pub fn check_group_landing<const N: usize>(
    view: &CheckpointView,
    layouts: [WeightArenaLayout; N],
    contract: DenseContract<'_>,
    budgets: [usize; N],
    routed: &[cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging; N],
    mut mounted: impl FnMut(usize) -> Result<crate::shared::fitq2_staging::HostArenaSink>,
) -> Result<()> {
    use super::push_fitq2::{RoutedPush, RtxSet};
    use crate::shared::{
        experts::rtx::push::{CoordinatorExperts, tests::receive_fitq2},
    };
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let devices = std::array::from_fn(|rank| Device { library: &library, id: rank as i32 });
    let mut outputs = std::array::from_fn(|_| None);
    let (plans, receivers) = prepare(view, layouts.clone(), devices, Some(contract), budgets, &mut outputs)?;
    let (root, _) = namespace(view.snapshot())?;
    let sets = routed.iter().map(|layer| {
        let layers = [layer];
        let push = RoutedPush::new(&layers, 0)?;
        RtxSet::new(view.snapshot(), vec![layer.clone()].into(), push.device_bytes(), push.tail_bytes(), push.pinned_bytes())
    }).collect::<Result<Vec<_>>>()?;
    let experts = CoordinatorExperts::fitq2_sets::<N>(vec![sets.try_into().unwrap()]).unwrap();
    for (rank, (plan, receiver)) in plans.into_iter().zip(receivers).enumerate() {
        let device = devices[rank];
        let ready = receive_fitq2(device, &root, plan, receiver, &experts, N, rank)?;
        compare_routed(device, view, std::slice::from_ref(&routed[rank]), ready)
            .with_context(|| format!("rank {rank}/{N}"))?;
    }
    for (rank, output) in outputs.into_iter().enumerate() {
        let arena = output.context("no dense delivery")?.into_weights(ArenaTag::weights("fitq2/coordinator"))?;
        compare_dense(&arena, &mounted(rank)?).with_context(|| format!("rank {rank}/{N}"))?;
    }
    Ok(())
}

/// Bind the pushed experts as an engine does and compare every region with mounted staging.
#[cfg(feature = "test-support")]
pub(crate) fn compare_routed<'d>(
    device: Device<'d>,
    view: &CheckpointView,
    layers: &[cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging],
    ready: ReadyArena<'d>,
) -> Result<()> {
    use crate::shared::{
        experts::{exl3::fitq2, rtx::exl3::fitq2::target_tag},
        fitq2_staging::{HostArenaSink, stage_routed_layer},
    };
    let plans = layers.iter().map(|layer| {
        let id = fitq2::parse_fitq2_layer_prefix(&layer.layer_prefix)?;
        Ok((layer.clone(), fitq2::residency_for_fitq2_layer(id, layer)?))
    }).collect::<Result<Vec<_>>>()?;
    let bytes = ready.allocation_buffer().bytes;
    let weights = fitq2::load_fitq2_layers(device, view, "fitq2", target_tag(), plans, 0, bytes, Some(ready))?;
    ensure!(weights.len() == layers.len(), "{} of {} routed layers", weights.len(), layers.len());
    for (layer, weights) in layers.iter().zip(&weights) {
        let mut oracle = HostArenaSink::new(layer.arena_layout("mounted")?);
        stage_routed_layer(view.snapshot(), layer, &mut oracle)?;
        oracle.verify_complete()?;
        for (name, _) in &layer.arena_regions {
            let expected = oracle.view_bytes(name)?;
            let mut data = vec![0; expected.len()];
            device.library.copy_d2h_quiescent(&mut data, weights.buffer(name)?)?;
            ensure!(data == expected, "routed mismatch in {} {name}", layer.layer_prefix);
        }
    }
    Ok(())
}

#[cfg(feature = "test-support")]
pub(crate) fn compare_dense(
    arena: &super::weight_arena::DeviceWeightArena<'_>,
    oracle: &crate::shared::fitq2_staging::HostArenaSink,
) -> Result<()> {
    oracle.verify_complete()?;
    for (name, target) in oracle.layout().views() {
        let view = arena.view(name, target.bytes())?;
        let mut data = vec![0; target.bytes()];
        view.device.library.copy_d2h_quiescent(&mut data, view.buffer)?;
        ensure!(data == oracle.view_bytes(name)?, "dense mismatch in {name}");
    }
    Ok(())
}

#[test]
#[ignore = "requires SparkNest Qwen4 FITQ checkpoint"]
fn real_spark_fitq2_dense() -> Result<()> {
    use crate::shared::fitq2_staging::{
        HostArenaSink, stage_dense_projections, stage_exact_tensors,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::plan_exact_staging, plan::checkpoint::CoreView,
        push_load::builder::test_helpers::land,
    };
    let snapshot = PathBuf::from(std::env::var_os("FITQ_QWEN4_SNAPSHOT").context("snapshot")?);
    let view = CheckpointView::select(&snapshot, CoreView::Original)?;
    let (root, _) = namespace(&snapshot)?;
    let expected = view
        .fitq2()
        .unwrap()
        .records
        .iter()
        .map(|(key, r)| (key.clone(), r.shape.clone()))
        .collect();
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
    let library = fixture.load()?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let exact = plan_exact_staging(&view)?
        .into_iter()
        .min_by_key(|r| r.part.byte_length)
        .context("missing exact tensor")?;
    let whole = plan_dense_staging(&view, &expected, &[6, 8], 0, 1, |_| Some(CoreSplit::Whole))?;
    let sample = whole
        .iter()
        .find(|p| p.tile_transform == Transform::Fq6StagedOrder)
        .context("missing FQ6 sample")?;
    let layout = cuteafd_loader_placement::formats::fitq2::dense_staging_arena_layout(
        "geometry",
        std::slice::from_ref(sample),
    )?;
    for mutate in [
        (|p: &mut Projection| p.tile_bytes = 0) as fn(&mut Projection),
        |p| p.tile_bytes = BLOCK + 1,
        |p| p.tiles_bytes = 0,
        |p| p.tiles_bytes -= 1,
        |p| p.tiles_bytes -= p.tile_bytes,
        |p| p.marker = 8,
        |p| p.tile_transform = Transform::Planar,
    ] {
        let mut bad = sample.clone();
        mutate(&mut bad);
        let err = Recipe::new(&view, &layout, vec![bad], None, None, None)
            .err()
            .context("accepted invalid dense geometry")?;
        ensure!(
            err.to_string()
                == format!(
                    "invalid FITQ dense tile geometry for {}",
                    sample.record_name
                )
        );
    }
    // Exercise geometry only; the real payload below remains FQ6.
    for marker in [8, cuteafd_loader_io::formats::exl3_storage::FITQ_FQ2 as u32] {
        let mut p = sample.clone();
        p.marker = marker;
        p.tile_transform = Transform::from_marker(marker)?;
        p.tile_bytes = fitq2_marker_tile_bytes(marker).unwrap();
        p.tiles_bytes = sample.tiles_bytes / sample.tile_bytes * p.tile_bytes;
        assert_eq!(block(&p)?, (marker == 8).then_some(128 * p.local_shape[1]));
    }
    for split in [CoreSplit::Input, CoreSplit::Output] {
        // The indexer has N=640, so a TP2 output split would break H128.
        let sample = whole
            .iter()
            .filter(|p| p.global_shape.iter().all(|n| n % 256 == 0))
            .min_by_key(|p| p.tiles_bytes)
            .context("missing TP2 sample")?;
        let policy = |stem: &str| {
            Some(if stem == sample.stem {
                split
            } else {
                CoreSplit::Whole
            })
        };
        let selected = (0..2)
            .map(|rank| {
                Ok(
                    plan_dense_staging(&view, &expected, &[6, 8], rank, 2, policy)?
                        .into_iter()
                        .filter(|p| p.ranks == 2)
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let layout = WeightArenaLayout::new(
            "dense",
            selected[0]
                .iter()
                .flat_map(Projection::arena_regions)
                .chain([(exact.record_name.clone(), exact.part.byte_length as usize)]),
        )?;
        let contract = || {
            Some(DenseContract {
                expected: &expected,
                widths: &[6, 8],
                selection: None,
                split: &policy,
                headers: None,
            })
        };
        let mut outputs = [None, None];
        let (plans, receivers) = prepare(
            &view,
            [layout.clone(), layout.clone()],
            [device; 2],
            contract(),
            [usize::MAX; 2],
            &mut outputs,
        )?;
        let demand = host_demand(
            &view,
            &[layout.clone(), layout.clone()],
            contract().as_ref(),
        )?;
        let budgets = [demand[0].staging.bytes()?, demand[1].staging.bytes()?];
        for rank in 0..2 {
            assert_eq!(demand[rank].staging, plans[rank].host_staging);
        }
        for (rank, receiver) in receivers.iter().enumerate() {
            let recipe = &receiver.recipe;
            ensure!(budgets[rank] > recipe.tail + recipe.pinned + recipe.heap_bytes());
        }
        drop((plans, receivers));
        for rank in 0..2 {
            let mut short = budgets;
            short[rank] -= 1;
            let err = prepare(
                &view,
                [layout.clone(), layout.clone()],
                [device; 2],
                contract(),
                short,
                &mut [None, None],
            )
            .err()
            .context("accepted host underadmission")?;
            ensure!(err.to_string() == "FITQ dense host admission exceeded");
        }
        let (plans, receivers) = prepare(
            &view,
            [layout.clone(), layout.clone()],
            [device; 2],
            contract(),
            budgets,
            &mut outputs,
        )?;
        for (plan, receiver) in plans.iter().zip(receivers) {
            land_receiver(&root, device, &layout, plan, receiver)?;
        }

        // Re-deliver both ranks with a separate exact arena and an outer
        // destination so the dense signs no longer follow the device bytes.
        let key = "model.language_model.layers.0.linear_attn.A_log";
        let packed = || {
            PackedPlan::new(
                &view,
                WeightArenaLayout::new("packed", [(key.into(), 256)])?,
                256,
                |_| ExactOperand::Records {
                    records: vec![key.into()],
                    f32: true,
                },
            )
        };
        let pair = || -> Result<_> { Ok([packed()?, packed()?]) };
        let combined = [
            demand[0].with_packed(&packed()?)?.bytes()?,
            demand[1].with_packed(&packed()?)?.bytes()?,
        ];
        let mut joined = [None, None];
        let mut packed_out = [None, None];
        for rank in 0..2 {
            let mut short = combined;
            short[rank] -= 1;
            let err = prepare_packed(
                &view,
                [layout.clone(), layout.clone()],
                pair()?,
                [device; 2],
                contract(),
                short,
                &mut joined,
                &mut packed_out,
            )
            .err()
            .context("accepted short combined host budget")?;
            ensure!(err.to_string() == "FITQ combined host admission exceeded");
        }
        let (wires, pairs) = prepare_packed(
            &view,
            [layout.clone(), layout.clone()],
            pair()?,
            [device; 2],
            contract(),
            combined,
            &mut joined,
            &mut packed_out,
        )?;
        for (rank, (wire, pair)) in wires.iter().zip(pairs).enumerate() {
            ensure!(wire.host_staging.bytes()? == combined[rank]);
            // A second real operand stands in for the intervening routed
            // arena. Its nonzero extent forces the outer host-tail gap.
            let mut extra_out = None;
            let extra = packed()?;
            let budget = extra.staging().bytes()?;
            let (_, extra) = extra.prepare(device, &mut extra_out, budget)?;
            let gap = (extra.logical_bytes() as u64 + 1).next_multiple_of(256);
            let mut builder = Builder::new(&root, vec![wire.base + gap + wire.host_bytes]);
            dense::append(&extra.recipe.exact[0].0, &mut builder, 0, wire.base)?;
            let mut receiver = Combined::new(pair, wire.base, extra)?;
            let host = receiver.logical_bytes() as u64 - wire.host_bytes;
            ensure!(host == wire.base + gap && wire.host_bytes > 0);
            (wire.append)(&mut builder, 0, host)?;
            let checked = builder.finish()?;
            let image = land(&checked, &root).pop().unwrap();
            ensure!(receiver.check_fragment(255, 2).is_err());
            for entry in checked.plan.entries.iter().rev() {
                let pattern = &checked.plan.patterns[entry.pattern as usize];
                for (_, dst) in pattern.runs().into_iter().rev() {
                    let at = entry.dst_base + dst;
                    let n = pattern.run as usize;
                    let data = &image[at as usize..at as usize + n];
                    receiver.check_fragment(at, n as u64)?;
                    if at >= host {
                        receiver.copy_validation(at, data)?;
                    } else {
                        device.run(|| {
                            library.copy_h2d(receiver.destination(at as usize, n)?, data)
                        })?;
                        receiver.copied(at, n as u64)?;
                    }
                }
            }
            receiver.done()?;
        }
        let record = plan_exact_staging(&view)?
            .into_iter()
            .find(|r| r.record_name == key)
            .context("A_log")?;
        let mut raw = vec![0; record.part.byte_length as usize];
        std::os::unix::fs::FileExt::read_exact_at(
            &std::fs::File::open(snapshot.join(record.part.shard))?,
            &mut raw,
            record.part.byte_offset,
        )?;
        let mut want = raw
            .chunks_exact(2)
            .flat_map(|x| [0, 0, x[0], x[1]])
            .collect::<Vec<_>>();
        want.resize(256, 0);
        for out in packed_out {
            let exact = out
                .unwrap()
                .into_weights(ArenaTag::weights("fitq2/coordinator"))?;
            let mut got = vec![0; 256];
            library.copy_d2h_quiescent(&mut got, exact.view(key, 256)?.buffer)?;
            ensure!(got == want, "joined exact mismatch");
        }
        for (rank, output) in outputs.into_iter().enumerate() {
            let selected = &selected[rank];
            let plan = &plans[rank];
            let arena = output
                .unwrap()
                .into_weights(ArenaTag::weights("fitq2/coordinator"))?;
            let joined_arena = joined[rank]
                .take()
                .unwrap()
                .into_weights(ArenaTag::weights("fitq2/coordinator"))?;
            let mut oracle = HostArenaSink::new(layout.clone());
            stage_dense_projections(&snapshot, selected, &mut oracle)?;
            stage_exact_tensors(&snapshot, std::slice::from_ref(&exact), &mut oracle)?;
            oracle.verify_complete()?;
            for (name, target) in layout.views() {
                let mut data = vec![0; target.bytes()];
                library.copy_d2h_quiescent(&mut data, arena.view(name, target.bytes())?.buffer)?;
                ensure!(data == oracle.view_bytes(name)?, "single dense mismatch");
                library.copy_d2h_quiescent(
                    &mut data,
                    joined_arena.view(name, target.bytes())?.buffer,
                )?;
                ensure!(
                    data == oracle.view_bytes(name)?,
                    "{split:?} {rank} {name} differs"
                );
            }
            eprintln!(
                "dense {split:?} {rank} host={} tail={} transforms={:?}",
                budgets[rank],
                plan.host_bytes,
                selected
                    .iter()
                    .map(|p| p.tile_transform)
                    .collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

/// Matrices that a family decodes while loading arrive as the mounted loader writes them: `kv_a` with output blocks of
/// 64, which shares its input signs with an encoded `q_a`, and one of the vision tower with input blocks of 16, both taller
/// than one block of rows. Another one of the tower, which the family names as well, is stored as BF16.
#[test]
fn pushed_decoded_matrices_match_mounted() -> Result<()> {
    use crate::shared::experts::rtx::push::tests::receive_dense;
    use crate::shared::fitq2_staging::{HostArenaSink, stage_bf16_rows, stage_dense_projections, stage_exact_tensors};
    use cuteafd_loader_io::formats::fitq2::{
        Forms,
        fixture::{PartSpec, linear_record, patterned_bytes, signs_record, write_package},
    };
    use cuteafd_loader_placement::formats::fitq2::plan_exact_staging;
    const Q_A: &str = "model.layers.0.attention.q_a_proj";
    const KV_A: &str = "model.layers.0.attention.kv_a_proj_with_mqa.weight";
    const FC2: &str = "model.visual.blocks.0.mlp.linear_fc2.weight";
    const EXACT_FC2: &str = "model.visual.blocks.1.mlp.linear_fc2.weight";
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let device = Device { library: &library, id: 0 };
    let dir = tempfile::tempdir_in(fixture.directory())?;
    let snapshot = dir.path();
    let (kv_a, fc2) = ([DECODE_ROWS + 192, 256], [DECODE_ROWS + 48, 144]);
    // The last view of the arena ends between two alignment steps.
    let exact_fc2 = [fc2[0], fc2[1] + 1];
    write_package(snapshot, serde_json::json!({"num_hidden_layers": 1}), vec![
        ("L0.in", 0, signs_record(256, 128, 11)),
        (&format!("{Q_A}.weight"), 0, linear_record("fq6", [128, 256], [128, 128], "L0.in", 12)),
        (KV_A, 0, linear_record("plain8", kv_a, [128, 64], "L0.in", 13)),
        ("VISION.in", -1, signs_record(144, 16, 15)),
        (FC2, -1, linear_record("fq6", fc2, [16, 1], "VISION.in", 16)),
        (EXACT_FC2, -1, (serde_json::json!({"kind":"exact","dtype":"BF16","role":"vision","shape":exact_fc2}),
            vec![PartSpec("data", "BF16", exact_fc2.to_vec(), patterned_bytes(17, "BF16", 2 * exact_fc2[0] * exact_fc2[1]))])),
    ], |_| {});
    for (path, name, value) in [(snapshot.to_owned(), c"user.sparknest.cluster", &br#"{"me":"coordinator"}"#[..]),
        (snapshot.join("model.safetensors"), c"user.sparknest.hosts", b"coordinator")] {
        let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())?;
        // SAFETY: both strings end in NUL, and the value is one live buffer of this length.
        let status = unsafe { libc::setxattr(path.as_ptr(), name.as_ptr(), value.as_ptr().cast(), value.len(), 0) };
        ensure!(status == 0, "setxattr: {}", std::io::Error::last_os_error());
    }
    let view = CheckpointView::select_with_forms(snapshot, Forms {
        decoded: &["model.layers.*.attention.kv_a_proj_with_mqa.weight", "model.visual.blocks.*.mlp.linear_fc2.weight"],
        ..Forms::default()
    })?;
    let manifest = view.fitq2().context("manifest")?;
    let expected = manifest.records.iter().map(|(name, record)| (name.clone(), record.shape.clone())).collect();
    let split = |stem: &str| (stem == Q_A).then_some(CoreSplit::Whole);
    let staging = plan_dense_staging(&view, &expected, &[6, 8], 0, 1, split)?;
    let mut regions = staging.iter().flat_map(Projection::arena_regions).collect::<Vec<_>>();
    regions.extend([(KV_A.to_owned(), 2 * kv_a[0] * kv_a[1]), (FC2.to_owned(), 2 * fc2[0] * fc2[1]),
        (EXACT_FC2.to_owned(), 2 * exact_fc2[0] * exact_fc2[1])]);
    let layout = WeightArenaLayout::new("decoded", regions)?;
    ensure!(layout.bytes() % WeightArenaLayout::ALIGNMENT != 0);

    let mut mounted = HostArenaSink::new(layout.clone());
    stage_dense_projections(snapshot, &staging, &mut mounted)?;
    for name in [KV_A, FC2, EXACT_FC2] {
        if manifest.records[name].kind.encoding().is_some() {
            stage_bf16_rows(&Bf16Rows::open(snapshot, manifest, name)?, name, &mut mounted)?;
        }
    }
    let exact = plan_exact_staging(&view)?;
    ensure!(exact.iter().map(|tensor| tensor.record_name.as_str()).eq([EXACT_FC2]));
    stage_exact_tensors(snapshot, &exact, &mut mounted)?;
    mounted.verify_complete()?;

    // A card may own just a band of vocabulary rows. Test the source offset and
    // full tile stride independently of the local destination for both encodings.
    let (root, _) = namespace(snapshot)?;
    for (name, [n, k], step) in [(KV_A, kv_a, 64), (FC2, fc2, 16)] {
        for band in [0..step, step..n] {
            let bytes = band.len() * k * 2;
            let layout = WeightArenaLayout::new("band", [(name.to_owned(), bytes)])?;
            let rank = EncodedRank { layout: &layout, projections: &[], rows: BTreeMap::from([(name.to_owned(), band.clone())]) };
            let mut output = None;
            let (plan, receiver) = rank.recipe(&view)?.prepare(layout.clone(), device, &mut output, rank.demand(&view)?.staging.bytes()?)?;
            land_receiver(&root, device, &layout, &plan, receiver)?;
            let arena = output.context("missing band")?.into_weights(ArenaTag::weights("fitq2/coordinator"))?;
            let mut data = vec![0; bytes];
            library.copy_d2h_quiescent(&mut data, arena.view(name, bytes)?.buffer)?;
            ensure!(data == mounted.view_bytes(name)?[band.start*k*2..band.end*k*2], "{name} band differs");
        }
    }

    let contract = || DenseContract { expected: &expected, widths: &[6, 8], selection: None, split: &split, headers: None };
    let [demand] = host_demand(&view, std::slice::from_ref(&layout).try_into()?, Some(&contract()))?;
    let budget = demand.staging.bytes()?;
    let refused = prepare(&view, [layout.clone()], [device], Some(contract()), [budget - 1], &mut [None]).err()
        .context("a smaller budget was accepted")?;
    ensure!(refused.to_string() == "FITQ dense host admission exceeded");
    let mut outputs = [None];
    let (plans, receivers) = prepare(&view, [layout.clone()], [device], Some(contract()), [budget], &mut outputs)?;
    let (root, _) = namespace(snapshot)?;
    for (plan, receiver) in plans.into_iter().zip(receivers) {
        // One copy of the shared input signs, the output signs of both layer matrices, and the row scales.
        ensure!(receiver.recipe.signs.len() == 4 && plan.host_bytes as usize
            == 256 / 8 + 128 / 8 + kv_a[0] / 8 + (144usize.div_ceil(32) * 4) + 4 * (kv_a[0] + fc2[0]));
        receive_dense(device, &root, plan, receiver)?;
    }
    let [output] = outputs;
    let arena = output.context("no delivery")?.into_weights(ArenaTag::weights("fitq2/coordinator"))?;
    for (name, target) in layout.views() {
        let mut data = vec![0; target.bytes()];
        library.copy_d2h_quiescent(&mut data, arena.view(name, target.bytes())?.buffer)?;
        ensure!(data == mounted.view_bytes(name)?, "{name} differs");
    }
    Ok(())
}

/// Native `#1405` `plain8` (`rot_in=128, rot_out=64`) `kv_a` push path matches mounted staging
/// byte-for-byte and rejects non-finite F32 `s_row` (`NaN`, `+Inf`, `-Inf`) identically on BOTH
/// mount and push before publishing the arena.
#[test]
fn pushed_plain8_rot64_matches_mounted_and_rejects_nonfinite_scales() -> Result<()> {
    use crate::shared::fitq2_staging::{HostArenaSink, stage_dense_projections, stage_plain8_rot64};
    use cuteafd_loader_io::formats::fitq2::{
        Forms,
        fixture::{linear_record, signs_record, write_package},
    };
    const Q_A: &str = "model.language_model.layers.0.self_attn.q_a_proj";
    const KV_A: &str = "model.language_model.layers.0.self_attn.kv_a_proj_with_mqa.weight";
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let device = Device { library: &library, id: 0 };

    let write_case = |snapshot: &std::path::Path, bad_scale: Option<f32>| -> Result<()> {
        let (n, k) = (192usize, 256usize);
        let (mut kva_rec, mut kva_parts) = linear_record("plain8", [n, k], [128, 64], "L0.in", 13);
        kva_rec["role"] = serde_json::json!("core");
        if let Some(bad) = bad_scale {
            let s_row = kva_parts.iter_mut().find(|p| p.0 == "s_row").unwrap();
            s_row.3[20..24].copy_from_slice(&bad.to_le_bytes());
        }
        write_package(
            snapshot,
            serde_json::json!({"num_hidden_layers": 1}),
            vec![
                ("L0.in", 0, signs_record(k, 128, 11)),
                (&format!("{Q_A}.weight"), 0, linear_record("fq6", [128, k], [128, 128], "L0.in", 12)),
                (KV_A, 0, (kva_rec, kva_parts)),
            ],
            |_| {},
        );
        for (path, name, value) in [
            (snapshot.to_owned(), c"user.sparknest.cluster", &br#"{"me":"coordinator"}"#[..]),
            (snapshot.join("model.safetensors"), c"user.sparknest.hosts", b"coordinator"),
        ] {
            let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())?;
            // SAFETY: both strings end in NUL, and the value is one live buffer of this length.
            let status = unsafe { libc::setxattr(path.as_ptr(), name.as_ptr(), value.as_ptr().cast(), value.len(), 0) };
            ensure!(status == 0, "setxattr: {}", std::io::Error::last_os_error());
        }
        Ok(())
    };

    let forms = Forms { native_plain8_rot64: true, ..Forms::default() };

    // 1. Positive parity case: mount vs push byte-for-byte on `.trellis`, `.suh`, `.svh`.
    let dir = tempfile::tempdir_in(fixture.directory())?;
    write_case(dir.path(), None)?;
    let view = CheckpointView::select_with_forms(dir.path(), forms)?;
    let manifest = view.fitq2().context("manifest")?;
    let expected: BTreeMap<String, Vec<usize>> = manifest
        .records
        .iter()
        .map(|(name, record)| (name.clone(), record.shape.clone()))
        .collect();
    let split = |stem: &str| (stem == Q_A).then_some(CoreSplit::Whole);
    let staging = plan_dense_staging(&view, &expected, &[6, 8], 0, 1, split)?;
    let plain8 = plan_plain8_rot64_staging(&view, |_| true)?;
    ensure!(plain8.len() == 1);
    let mut regions: Vec<(String, usize)> = staging.iter().flat_map(Projection::arena_regions).collect();
    regions.extend(plain8.iter().flat_map(Plain8Rot64Staging::arena_regions));
    let layout = WeightArenaLayout::new("plain8-rot64", regions)?;

    let mut mounted = HostArenaSink::new(layout.clone());
    stage_dense_projections(dir.path(), &staging, &mut mounted)?;
    stage_plain8_rot64(dir.path(), &plain8, &mut mounted)?;
    mounted.verify_complete()?;

    let contract = || DenseContract { expected: &expected, widths: &[6, 8], selection: None, split: &split, headers: None };
    let [demand] = host_demand(&view, std::slice::from_ref(&layout).try_into()?, Some(&contract()))?;
    let budget = demand.staging.bytes()?;
    let mut outputs = [None];
    let (plans, receivers) = prepare(&view, [layout.clone()], [device], Some(contract()), [budget], &mut outputs)?;
    let (root, _) = namespace(dir.path())?;
    for (plan, receiver) in plans.iter().zip(receivers) {
        land_receiver(&root, device, &layout, plan, receiver)?;
    }
    let [output] = outputs;
    let arena = output.context("missing plain8_rot64 delivery")?.into_weights(ArenaTag::weights("fitq2/coordinator"))?;
    for (name, target) in layout.views() {
        let mut data = vec![0x5Au8; target.bytes()];
        library.copy_d2h_quiescent(&mut data, arena.view(name, target.bytes())?.buffer)?;
        ensure!(data == mounted.view_bytes(name)?, "{name} differs between push and mount");
    }

    // 2. Negative cases: NaN, +Inf, -Inf in s_row MUST fail closed on BOTH mount AND push.
    for (label, bad_scale) in [
        ("NaN", f32::NAN),
        ("+Inf", f32::INFINITY),
        ("-Inf", f32::NEG_INFINITY),
    ] {
        let bad_dir = tempfile::tempdir_in(fixture.directory())?;
        write_case(bad_dir.path(), Some(bad_scale))?;
        let bad_view = CheckpointView::select_with_forms(bad_dir.path(), forms)?;
        let bad_plain8 = plan_plain8_rot64_staging(&bad_view, |_| true)?;
        let bad_staging = plan_dense_staging(&bad_view, &expected, &[6, 8], 0, 1, split)?;

        let mut mount_sink = HostArenaSink::new(layout.clone());
        stage_dense_projections(bad_dir.path(), &bad_staging, &mut mount_sink)?;
        let mount_err = stage_plain8_rot64(bad_dir.path(), &bad_plain8, &mut mount_sink)
            .unwrap_err()
            .to_string();
        ensure!(
            mount_err.contains("non-finite"),
            "mount must reject {label} plain8 rot64 s_row, got: {mount_err}"
        );

        let mut bad_out = [None];
        let [bad_demand] = host_demand(&bad_view, std::slice::from_ref(&layout).try_into()?, Some(&contract()))?;
        let (bad_plans, bad_receivers) = prepare(
            &bad_view,
            [layout.clone()],
            [device],
            Some(contract()),
            [bad_demand.staging.bytes()?],
            &mut bad_out,
        )?;
        let (bad_root, _) = namespace(bad_dir.path())?;
        let push_err = land_receiver(
            &bad_root,
            device,
            &layout,
            &bad_plans[0],
            bad_receivers.into_iter().next().unwrap(),
        )
        .unwrap_err()
        .to_string();
        ensure!(
            push_err.contains("non-finite"),
            "push must reject {label} plain8 rot64 s_row, got: {push_err}"
        );
        ensure!(
            bad_out[0].is_none(),
            "failed {label} push must not publish ReadyArena"
        );
    }
    Ok(())
}

/// `Initializer::WidenBf16` takes whole BF16 values only.
#[test]
fn only_whole_bf16_values_are_widened() -> Result<()> {
    use cuteafd_loader_io::formats::fitq2::fixture::{PartSpec, linear_record, patterned_bytes, signs_record, write_package};
    use cuteafd_loader_placement::{formats::fitq2::plan_exact_staging, plan::checkpoint::CoreView};
    const Q: &str = "model.layers.0.attention.q_proj";
    let dir = tempfile::tempdir()?;
    let snapshot = dir.path();
    let exact = |dtype: &'static str| (serde_json::json!({"kind":"exact","dtype":dtype,"role":"norm","shape":[4, 8]}),
        vec![PartSpec("data", dtype, vec![4, 8], patterned_bytes(3, dtype, if dtype == "F32" { 128 } else { 64 }))]);
    write_package(snapshot, serde_json::json!({"num_hidden_layers": 1}), vec![
        ("L0.in", 0, signs_record(256, 128, 11)),
        (&format!("{Q}.weight"), 0, linear_record("fq6", [128, 256], [128, 128], "L0.in", 12)),
        ("bf16", 0, exact("BF16")),
        ("f16", 0, exact("F16")),
        ("f32", 0, exact("F32")),
    ], |_| {});
    for (path, name, value) in [(snapshot.to_owned(), c"user.sparknest.cluster", &br#"{"me":"coordinator"}"#[..]),
        (snapshot.join("model.safetensors"), c"user.sparknest.hosts", b"coordinator")] {
        let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())?;
        // SAFETY: both strings end in NUL, and the value is one live buffer of this length.
        let status = unsafe { libc::setxattr(path.as_ptr(), name.as_ptr(), value.as_ptr().cast(), value.len(), 0) };
        ensure!(status == 0, "setxattr: {}", std::io::Error::last_os_error());
    }
    let view = CheckpointView::select(snapshot, CoreView::Original)?;
    let expected = view.fitq2().context("manifest")?.records.iter().map(|(name, record)| (name.clone(), record.shape.clone())).collect();
    let split = |stem: &str| (stem == Q).then_some(CoreSplit::Whole);
    let staging = plan_dense_staging(&view, &expected, &[6], 0, 1, split)?;
    let parts = plan_exact_staging(&view)?;
    let check = |record: &str, stride: usize, columns: Range<usize>, host: bool| {
        let part = parts.iter().find(|tensor| tensor.record_name == record).context("exact record")?.part.clone();
        let rows = 0..64 / stride;
        let mut regions = staging.iter().flat_map(Projection::arena_regions).collect::<Vec<_>>();
        regions.push(("wide".to_owned(), 2 * rows.len() * columns.len()));
        let layout = WeightArenaLayout::new("widened", regions)?;
        let selection = |_: &CheckpointView, _: usize, _: &[Projection]| Ok(BTreeMap::from([("wide".to_owned(), Selection {
            sources: vec![Slice { part: part.clone(), stride, rows: rows.clone(), columns: columns.clone() }],
            initialize: Some(if host { Initializer::from_host_f32(|_, _| unreachable!()) } else { Initializer::WidenBf16 }),
        })]));
        let contract = DenseContract { expected: &expected, widths: &[6], selection: Some(&selection), split: &split, headers: None };
        host_demand::<1>(&view, &[layout], Some(&contract))
    };
    check("f32", 16, 4..12, true)?;
    for (record, stride, columns) in [("bf16", 16, 0..16), ("f32", 16, 2..10), ("f32", 10, 0..8)] {
        let err = check(record, stride, columns, true).unwrap_err();
        ensure!(err.to_string().contains("expected whole F32 values"), "{err:#}");
    }
    let demand = |record, stride, columns| check(record, stride, columns, false);
    demand("bf16", 16, 0..16)?;
    demand("bf16", 16, 4..8)?;
    let refused = |record, stride, columns| Ok::<_, anyhow::Error>(format!("{:#}", demand(record, stride, columns).err().context("accepted")?));
    let error = refused("f16", 16, 0..16)?;
    ensure!(error.contains("wide: only BF16 is widened, f16"), "{error}");
    for (stride, columns) in [(16, 3..7), (16, 0..3), (1, 0..1)] {
        let error = refused("bf16", stride, columns)?;
        ensure!(error.contains("wide: a slice of bf16"), "{error}");
    }
    Ok(())
}

#[test]
#[ignore = "requires SparkNest Hy4 FITQ checkpoint"]
fn real_spark_fitq2_embedding() -> Result<()> {
    real_matrix(false)
}

#[test]
#[ignore = "requires SparkNest Hy4 FITQ checkpoint"]
fn real_spark_fitq2_head() -> Result<()> {
    real_matrix(true)
}

#[cfg(test)]
fn real_matrix(head: bool) -> Result<()> {
    use cuteafd_loader_placement::plan::checkpoint::CoreView;
    use std::{fs::File, os::unix::fs::FileExt, rc::Rc};
    let snapshot = PathBuf::from(std::env::var_os("FITQ_HY4_SNAPSHOT").context("snapshot")?);
    let view = CheckpointView::select(&snapshot, CoreView::Original)?;
    let manifest = view.fitq2().unwrap();
    let (name, record) = manifest
        .records
        .iter()
        .find(|(_, r)| {
            if head {
                matches!(r.kind, Kind::InputRotated { .. })
            } else {
                r.kind == Kind::Int8Row
            }
        })
        .context("missing matrix")?;
    let mounted = Bf16Rows::open(&snapshot, manifest, name)?;
    let [rows, cols] = mounted.shape();
    let bytes = 2 * rows * cols;
    let expected = BTreeMap::from([(name.clone(), record.shape.clone())]);
    let layout = WeightArenaLayout::new("embedding", [(name.clone(), bytes)])?;
    let recipe = || Recipe::new(&view, &layout, vec![], Some(&expected), None, None);
    ensure!(Recipe::new(&view, &layout, vec![], None, None, None).is_err());
    let short = WeightArenaLayout::new("short", [(name.clone(), bytes - 1)])?;
    ensure!(Recipe::new(&view, &short, vec![], Some(&expected), None, None).is_err());
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
    let library = fixture.load()?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let mut out = None;
    let (plan, mut receiver) = recipe()?.prepare(layout.clone(), device, &mut out, usize::MAX)?;
    let budget = plan.host_staging.bytes()?;
    if head {
        ensure!(plan.host_bytes == (4 * rows + cols / 8) as u64);
        ensure!(receiver.recipe.decoder_bytes > 0);
    } else {
        ensure!(
            plan.host_bytes == 2 * rows as u64 && receiver.recipe.pinned == (3 * rows * cols).min(push_finish::WINDOW)
        );
    }
    let err = recipe()?
        .prepare(layout, device, &mut None, budget - 1)
        .err()
        .context("accepted host underadmission")?;
    ensure!(err.to_string() == "FITQ dense host admission exceeded");
    let (root, _) = namespace(&snapshot)?;
    let mut builder = Builder::new(&root, vec![plan.base + plan.host_bytes]);
    (plan.append)(&mut builder, 0, plan.base)?;
    let checked = builder.finish()?;
    let mut packed = 0;
    for entry in checked.plan.entries.iter().rev() {
        let file = File::open(root.join(&checked.plan.files[entry.file as usize]))?;
        let pattern = &checked.plan.patterns[entry.pattern as usize];
        let mut data = vec![0; pattern.run as usize];
        for (src, dst) in pattern.runs().into_iter().rev() {
            file.read_exact_at(&mut data, entry.src_base + src)?;
            let at = entry.dst_base + dst;
            if at >= plan.base {
                receiver.copy_validation(at - plan.base + bytes as u64, &data)?;
            } else {
                receiver.check_fragment(at, data.len() as u64)?;
                // Adjacent K runs are legal. Extend each fragment through the
                // first byte reserved for BF16 expansion to probe the boundary.
                let (_, start, len, _) = receiver.recipe.matrices[0]
                    .blocks()
                    .find(|&(_, start, len, _)| (start..start + len).contains(&(at as usize)))
                    .context("fragment outside packed matrix")?;
                let remaining = (start + len) as u64 - at;
                receiver.check_fragment(at, remaining)?;
                ensure!(receiver.check_fragment(at, remaining + 1).is_err());
                device.run(|| {
                    library.copy_h2d(receiver.destination(at as usize, data.len())?, &data)
                })?;
                receiver.copied(at, data.len() as u64)?;
                packed += data.len();
            }
        }
    }
    let matrix = &receiver.recipe.matrices[0];
    ensure!(packed == matrix.data.byte_length as usize);
    for (_, at, len, _) in matrix.blocks() {
        ensure!(receiver.check_fragment((at + len) as u64, 1).is_err());
    }
    let recipe = receiver.recipe.clone();
    receiver.done()?;
    let arena = out
        .unwrap()
        .into_weights(ArenaTag::weights("fitq2/coordinator"))?;
    let owner = Rc::new(arena.view(name, bytes)?);
    for (range, at, _, len) in recipe.matrices[0].blocks() {
        let mut actual = vec![0; len];
        let mut reference = vec![0; len];
        mounted.read_into(range.clone(), &mut reference)?;
        let block = super::device::Allocation::view(&owner, at, len)?;
        library.copy_d2h_quiescent(&mut actual, block.buffer)?;
        ensure!(actual == reference, "{name} differs at {range:?}");
    }
    eprintln!(
        "{name} packed={packed} decoded={bytes} host={budget} tail={} pinned={} decoder={}",
        recipe.tail, recipe.pinned, recipe.decoder_bytes
    );
    Ok(())
}
