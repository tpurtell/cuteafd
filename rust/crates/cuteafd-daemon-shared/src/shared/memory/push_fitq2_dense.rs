//! Dense FITQ coordinator rank. The host tail is rebased past all routed sets
//! by Combined. Only the local, unrebased plan is used to check delivery.
use super::{
    HostAllocation, Tag,
    device::{Device, Stream},
    push_consumer::PushDestination,
    push_fitq2_exact::exact_views,
    weight_arena::{ArenaLayout, ExpectedCoverage, LoadingArena, ReadyArena},
};
use crate::shared::experts::rtx::{
    dense::{self, HostStaging, Rect},
    push::{Combined, DensePlan},
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_io::formats::{
    dense_trellis::TrellisSide,
    fitq2::{
        Bf16Rows, DECODE_ROWS, Kind, RotatedRows, fitq2_marker_tile_bytes,
        retile_plain8_tile_from_rows, stage_tile_words_into, unpack_signs_f16_range_into,
    },
};
use cuteafd_loader_placement::{
    formats::{
        fitq2::{
            DenseProjectionStaging as Projection, DenseTileTransform as Transform, PhysicalPart,
            plan_dense_staging,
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
}

struct Signs {
    part: PhysicalPart,
    packed: Range<usize>,
    total: usize,
    writes: Vec<(Range<usize>, usize)>,
}

// Each block lands in the prefix of its own contiguous BF16 output extent.
struct Matrix {
    rotated: Option<(RotatedRows, Range<usize>)>,
    name: String,
    data: PhysicalPart,
    scales: PhysicalPart,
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
            if let Some(width) = block(p)? {
                pinned = pinned.max(width.checked_mul(2).context("FITQ scratch overflow")?);
            }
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
                let key = (&part.shard, part.byte_offset, part.byte_length);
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
        for sign in &mut signs {
            sign.writes
                .sort_unstable_by_key(|(band, _)| (band.start, band.end));
        }
        let mut matrices = Vec::new();
        let mut decoder_bytes = 0;
        if let Some(expected) = expected {
            let records = &view.fitq2().context("missing FITQ manifest")?.records;
            for (name, record) in records {
                if !matches!(record.kind, Kind::Int8Row | Kind::InputRotated { .. }) {
                    continue;
                }
                let Some(target) = layout.view(name) else {
                    continue;
                };
                let &[rows, cols] = record.shape.as_slice() else {
                    anyhow::bail!("invalid FITQ matrix")
                };
                let values = rows.checked_mul(cols).context("FITQ row overflow")?;
                ensure!(
                    encoded.insert(name.clone())
                        && expected.get(name) == Some(&record.shape)
                        && values > 0
                        && values.checked_mul(2) == Some(target.bytes()),
                    "{name}: invalid FITQ matrix layout"
                );
                let block = rows.min(DECODE_ROWS);
                let (rotated, packed, input, field, scale, width) =
                    if let Kind::InputRotated { marker, sign_in } = &record.kind {
                        let decoder = RotatedRows::new(*marker, cols)?;
                        let sign = records.get(sign_in).context("missing head signs")?;
                        let part = PhysicalPart::from_record(sign, "bits")?;
                        ensure!(
                            sign.kind == Kind::Signs
                                && sign.shape == [cols]
                                && part.byte_length == (cols / 8) as u64,
                            "{name}: invalid head signs"
                        );
                        let packed_signs = if let Some(sign) = signs.iter().find(|s| {
                            s.part.shard == part.shard
                                && s.part.byte_offset == part.byte_offset
                                && s.part.byte_length == part.byte_length
                        }) {
                            ensure!(sign.total == cols, "inconsistent FITQ sign identity");
                            sign.packed.clone()
                        } else {
                            let start = tail;
                            tail = tail
                                .checked_add(cols / 8)
                                .context("FITQ sign tail overflow")?;
                            signs.push(Signs {
                                part,
                                total: cols,
                                packed: start..tail,
                                writes: vec![],
                            });
                            start..tail
                        };
                        let packed = decoder.encoded_bytes(rows)?;
                        let input = decoder.encoded_bytes(block)?;
                        let field = if decoder.tile_bytes().is_some() {
                            "streams"
                        } else {
                            "u8"
                        };
                        decoder_bytes = decoder_bytes.max(decoder.scratch_bytes(rows)?);
                        (
                            Some((decoder, packed_signs)),
                            packed,
                            input,
                            field,
                            "s_row",
                            4,
                        )
                    } else {
                        (None, values, block * cols, "u8", "scale", 2)
                    };
                let data = PhysicalPart::from_record(record, field)?;
                let scales = PhysicalPart::from_record(record, scale)?;
                ensure!(
                    data.byte_length == packed as u64
                        && scales.byte_length == (width * rows) as u64,
                    "{name}: invalid FITQ row parts"
                );
                pinned = pinned.max(
                    (2 * block * cols)
                        .checked_add(input)
                        .context("FITQ row scratch overflow")?,
                );
                matrices.push(Matrix {
                    rotated,
                    name: name.clone(),
                    data,
                    scales,
                    rows,
                    cols,
                    start: target.offset(),
                    tail,
                });
                tail = tail
                    .checked_add(width * rows)
                    .context("FITQ scale tail overflow")?;
            }
        }
        let mut recipe = Self {
            local: Vec::new(),
            fixes: Vec::new(),
            matrices,
            decoder_bytes,
            snapshot: view.snapshot().to_owned(),
            exact: Vec::new(),
            projections: transforms,
            signs,
            tail,
            pinned,
        };
        if let Some(selected) = selected {
            recipe.select(view, layout, &encoded, selected)?;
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
    }

    fn append(&self, b: &mut Builder, rank: u32, host: u64, base: u64) -> Result<()> {
        let offset = |at: usize| {
            base.checked_add(at as u64)
                .context("FITQ destination offset overflow")
        };
        for (rect, at) in &self.exact {
            dense::append(rect, b, rank, offset(*at)?)?;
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
                        (rows.start / 16 * tile) as u64,
                        (e.cols / 16).try_into()?,
                        run.try_into()?,
                        (e.rows / 16 * tile) as u64,
                        run as u64,
                        dst,
                    )?;
                } else {
                    b.contiguous(&data, (rows.start * e.cols) as u64, len as u64, dst)?;
                }
            }
            b.contiguous(
                &source(&e.scales)?,
                0,
                e.scales.byte_length,
                Destination {
                    rank,
                    offset: host
                        .checked_add(e.tail as u64)
                        .context("FITQ scale offset overflow")?,
                    bytes: e.scales.byte_length,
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
        Ok(())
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
            let scratch = scratch.bytes_mut();
            for local in &recipe.local { local.run(arena, &stream, scratch, &upload)?; }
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
            for e in &recipe.matrices {
                let scales = &arena.validation()[e.tail..];
                for (rows, at, len, size) in e.blocks() {
                    let (output, input) = scratch[..size + len].split_at_mut(size);
                    let src = arena.buffer(at..at + len)?;
                    if let Err(err) = stream.copy_d2h(input, src) {
                        stream.drain_or_abort("FITQ matrix readback");
                        return Err(err);
                    }
                    if let Some((decoder, signs)) = &e.rotated {
                        decoder.decode(
                            &e.name,
                            rows.clone(),
                            &scales[4 * rows.start..4 * rows.end],
                            &arena.validation()[signs.clone()],
                            input,
                            output,
                        )?;
                    } else {
                        Bf16Rows::decode_int8_block(
                            &e.name,
                            rows.clone(),
                            e.cols,
                            &scales[2 * rows.start..2 * rows.end],
                            input,
                            output,
                        )?;
                    }
                    upload(at, output.len())?;
                }
            }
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
            for (p, start) in &recipe.projections {
                let Some(width) = block(p)? else {
                    continue;
                };
                let (output, input) = scratch.split_at_mut(width);
                for pos in (0..p.tiles_bytes).step_by(width) {
                    let len = width.min(p.tiles_bytes - pos);
                    let src = arena.buffer(start + pos..start + pos + len)?;
                    if let Err(err) = stream.copy_d2h(&mut input[..len], src) {
                        stream.drain_or_abort("FITQ dense readback");
                        return Err(err);
                    }
                    for (i, tile) in output[..len].chunks_exact_mut(p.tile_bytes).enumerate() {
                        if p.tile_transform == Transform::Plain8LaneOrder {
                            retile_plain8_tile_from_rows(
                                &input[..len],
                                block_columns(p),
                                i % 8 * 16,
                                i / 8 * 16,
                                tile,
                            )?;
                        } else {
                            stage_tile_words_into(
                                p.marker,
                                &input[i * p.tile_bytes..(i + 1) * p.tile_bytes],
                                tile,
                            )?;
                        }
                    }
                    upload(start + pos, len)?;
                }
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
    if let Some(c) = contract {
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
    Recipe::new(view, layout, projections, contract.map(|c| c.expected), selected)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenseHostDemand {
    /// Packed signs and row scales, already included in staging.table_bytes.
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
        experts::{exl3::fitq2, rtx::{exl3::fitq2::target_tag, push::{CoordinatorExperts, tests::receive_fitq2}}},
        fitq2_staging::{HostArenaSink, stage_routed_layer},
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
        let layer = &routed[rank];
        let id = fitq2::parse_fitq2_layer_prefix(&layer.layer_prefix)?;
        let residency = fitq2::residency_for_fitq2_layer(id, layer)?;
        let weights = fitq2::load_fitq2_layers(
            device, view, "fitq2", target_tag(), vec![(layer.clone(), residency)], 0,
            ready.allocation_buffer().bytes, Some(ready),
        )?;
        let mut oracle = HostArenaSink::new(layer.arena_layout("mounted")?);
        stage_routed_layer(view.snapshot(), layer, &mut oracle)?;
        oracle.verify_complete()?;
        for (name, _) in &layer.arena_regions {
            let expected = oracle.view_bytes(name)?;
            let mut data = vec![0; expected.len()];
            library.copy_d2h_quiescent(&mut data, weights[0].buffer(name)?)?;
            ensure!(data == expected, "routed mismatch on rank {rank}/{N} in {name}");
        }
    }
    for (rank, output) in outputs.into_iter().enumerate() {
        let arena = output.context("no dense delivery")?.into_weights(ArenaTag::weights("fitq2/coordinator"))?;
        let oracle = mounted(rank)?;
        oracle.verify_complete()?;
        for (name, target) in layouts[rank].views() {
            let mut data = vec![0; target.bytes()];
            library.copy_d2h_quiescent(&mut data, arena.view(name, target.bytes())?.buffer)?;
            ensure!(data == oracle.view_bytes(name)?, "dense mismatch on rank {rank}/{N} in {name}");
        }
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
        let err = Recipe::new(&view, &layout, vec![bad], None, None)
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
    let recipe = || Recipe::new(&view, &layout, vec![], Some(&expected), None);
    ensure!(Recipe::new(&view, &layout, vec![], None, None).is_err());
    let short = WeightArenaLayout::new("short", [(name.clone(), bytes - 1)])?;
    ensure!(Recipe::new(&view, &short, vec![], Some(&expected), None).is_err());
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
            plan.host_bytes == 2 * rows as u64 && receiver.recipe.pinned == 3 * DECODE_ROWS * cols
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
