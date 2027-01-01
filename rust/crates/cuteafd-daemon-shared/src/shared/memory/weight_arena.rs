//! One admitted rank allocation. Only completed, initialized weights expose
//! execution views; a loading arena exposes destinations solely to the copier.
use super::device::{Allocation, Device};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_core::memory_layout::{arena_class, ArenaTag, Tag};
use std::{collections::BTreeMap, ops::Range};

/// One physical backing of a single kind, cut into named views at the
/// layout's aligned offsets. The class `C` fixes which kinds the arena can
/// hold ([`ArenaTag`]), and every view inherits the arena's tag: there is no
/// way to ask an arena for a view of another kind (the compile-fail proofs
/// live on `cuteafd_core::memory_layout::arena_class`).
pub struct DeviceArena<'a, C: arena_class::Class> {
    layout: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    allocation: std::rc::Rc<Allocation<'a>>,
    tag: ArenaTag<C>,
}

/// Static coordinator weights. Every tensor view retains the physical owner,
/// independently of the loader; graph capture never changes their addresses.
pub type DeviceWeightArena<'a> = DeviceArena<'a, arena_class::Immutable>;

impl<'a, C: arena_class::Class> DeviceArena<'a, C> {
    #[track_caller]
    pub fn new(device: Device<'a>, layout: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
        tag: ArenaTag<C>) -> Result<Self> {
        let allocation = allocate_weight_arena(device, &layout, tag.tag())?;
        let allocation = std::rc::Rc::new(allocation);
        ensure!(
            allocation.raw_buffer().bytes == layout.bytes()
                && allocation.buffer.bytes == layout.view_bytes(),
            "weight arena allocation differs from admitted backing"
        );
        if layout.base_align() == cuteafd_core::aligned_device::DEVICE_ALIGN_64K {
            ensure!(
                allocation.buffer.ptr as usize % cuteafd_core::aligned_device::DEVICE_ALIGN_64K == 0,
                "64 KiB aligned weight arena base is not 64 KiB aligned"
            );
        }
        Ok(Self { layout, allocation, tag })
    }

    /// Construct a [`DeviceArena`] over a pre-allocated external backing slice (e.g. a fixed
    /// offset slice inside an elastic VMM `sidecar_va` arena). Performs zero GPU allocations and
    /// zero GPU memory touches while `Cold`.
    pub fn from_external_backing(
        device: Device<'a>,
        allocation: std::rc::Rc<Allocation<'a>>,
        layout: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
        tag: ArenaTag<C>,
    ) -> Result<Self> {
        ensure!(
            allocation.device.id == device.id
                && allocation.buffer.device_id == device.id
                && std::ptr::eq(allocation.device.library, device.library),
            "external arena backing belongs to a different device or library"
        );
        ensure!(
            allocation.buffer.bytes >= layout.view_bytes(),
            "external arena backing ({} B) smaller than required layout view_bytes ({} B)",
            allocation.buffer.bytes,
            layout.view_bytes()
        );
        let align = layout.base_align().max(256);
        ensure!(
            (allocation.buffer.ptr as usize) % align == 0,
            "external arena backing ptr {:p} is not {align}-byte aligned",
            allocation.buffer.ptr
        );
        Ok(Self { layout, allocation, tag })
    }
    /// The one tag every view of this arena carries.
    pub fn tag(&self) -> Tag { self.tag.tag() }
    pub fn layout(&self) -> &cuteafd_loader_placement::serving_capacity::WeightArenaLayout { &self.layout }
    pub fn allocation(&self) -> &Allocation<'a> { &self.allocation }
    pub fn view(&self, name: &str, bytes: usize) -> Result<Allocation<'a>> {
        let view = self.layout.view(name).with_context(|| format!("{} lacks weight {name}", self.layout.id()))?;
        ensure!(view.bytes() == bytes, "{name}: weight view differs from admitted extent");
        Allocation::view(&self.allocation, view.offset(), view.bytes())
    }
}

/// Consume a loaded rank in physical order. A binder can only publish named
/// resident planes, never a raw owner or the gaps between planes.
pub(crate) struct PackedWeightBinding<'a> {
    arena: DeviceWeightArena<'a>,
    end: usize,
}

impl<'a> DeviceWeightArena<'a> {
    pub(crate) fn into_packed_binding(mut self) -> Result<PackedWeightBinding<'a>> {
        ensure!(std::rc::Rc::get_mut(&mut self.allocation).is_some(),
            "cannot bind a published weight arena");
        ensure!(self.allocation.buffer.bytes == self.layout.bytes(),
            "packed weight backing differs from resident extent");
        Ok(PackedWeightBinding { arena: self, end: 0 })
    }
}

impl<'a> PackedWeightBinding<'a> {
    pub(crate) fn bytes(&self) -> usize { self.end }

    pub(crate) fn bind(&mut self, name: &str, bytes: usize) -> Result<Allocation<'a>> {
        use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
        let region = self.arena.layout.view(name).with_context(|| format!("missing weight {name}"))?;
        ensure!(Some(region.offset()) == self.end.checked_next_multiple_of(WeightArenaLayout::ALIGNMENT),
            "misplaced weight plane {name}");
        let view = self.arena.view(name, bytes)?;
        self.end = region.offset().checked_add(bytes).context("weight plane overflow")?;
        Ok(view)
    }

    pub(crate) fn finish(self) -> Result<()> {
        ensure!(self.end == self.arena.layout.bytes(), "unbound packed weight arena bytes");
        Ok(())
    }
}

impl<'a> DeviceWeightArena<'a> {
    pub(crate) fn unpublished_owner(&mut self) -> Result<&Allocation<'a>> {
        let owner = std::rc::Rc::get_mut(&mut self.allocation).context("cannot populate a published weight arena")?;
        Ok(owner)
    }

    /// A synchronous mount may populate slices only before any execution view escapes.
    pub fn populate(
        &mut self,
        window: &mut super::HostAllocation<'_>,
        load: impl FnOnce(&mut [u8], &mut dyn FnMut(usize, &[u8]) -> Result<()>) -> Result<()>,
    ) -> Result<()> {
        let owner = self.unpublished_owner()?;
        ensure!(std::ptr::eq(window.library, owner.device.library), "foreign upload window");
        let pinned = window.buffer;
        owner.device.run(|| load(window.bytes_mut(), &mut |start, bytes| {
            ensure!(bytes.as_ptr() == pinned.ptr.cast::<u8>(), "weight upload must use its pinned window");
            let end = start.checked_add(bytes.len()).context("weight upload range overflow")?;
            owner.device.library.copy_host_buffer_h2d(slice(owner.buffer, start..end)?, pinned, bytes.len())
        }))
    }
}

fn allocate_weight_arena<'a>(device: Device<'a>,
    layout: &cuteafd_loader_placement::serving_capacity::WeightArenaLayout, tag: Tag) -> Result<Allocation<'a>> {
    // The failure dump's arena registry reads the same kind the ledger records.
    let registration = cuteafd_ffi::memory_ledger::fault::register_arena(cuteafd_ffi::memory_ledger::fault::Arena {
        id: layout.id().into(), kind: tag.kind,
        device: device.id, bytes: layout.bytes(), padding_bytes: layout.padding_bytes(), tail_bytes: None,
        views: layout.views().iter().map(|(name, view)| cuteafd_ffi::memory_ledger::fault::ArenaView {
            name: name.clone(), offset: view.offset(), bytes: view.bytes(),
        }).collect(),
    });
    let mut allocation = if layout.base_align() == cuteafd_core::aligned_device::DEVICE_ALIGN_64K {
        Allocation::weight_arena_aligned_64k(device, layout.view_bytes(), layout.id(), tag)?
    } else {
        Allocation::weight_arena(device, layout.bytes(), layout.id(), tag)?
    };
    let raw = allocation.raw_buffer();
    let base_shift = (allocation.buffer.ptr as usize)
        .checked_sub(raw.ptr as usize)
        .context("aligned weight arena interior precedes raw backing")?;
    registration.bind_shifted(raw.ptr as usize, base_shift);
    allocation.register_weight_arena(registration);
    Ok(allocation)
}

/// Independent workspace sets retain their own backing through every plane view.
/// The instance suffix distinguishes lanes and storage sets with identical layouts.
pub fn workspace_arena<'a>(library: &'a cuteafd_ffi::NativeLibrary,
    layout: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    tag: ArenaTag<arena_class::ReadWrite>) -> Result<DeviceArena<'a, arena_class::ReadWrite>> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let device = Device { library, id: library.cuda_get_device()? };
    let id = format!("{}.gpu{}.{}", layout.id(), device.id,
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let layout = layout.with_id(id)?;
    DeviceArena::new(device, layout, tag)
}

/// Named immutable weights only; scratch, staging and temporary representations
/// keep their own allocations and retirement. Nonadopted scopes stay standalone.
/// With an arena, the view carries the arena's tag (a view never chooses its
/// own kind); without one, the standalone allocation carries `standalone`.
#[track_caller]
pub fn weight_allocation<'a>(device: Device<'a>, arena: Option<&DeviceWeightArena<'a>>,
    name: &str, bytes: usize, standalone: ArenaTag<arena_class::Immutable>) -> Result<Allocation<'a>> {
    ensure!(!name.is_empty() && bytes > 0, "empty named weight allocation");
    match arena {
        Some(arena) => {
            ensure!(device.id == arena.allocation.device.id
                && std::ptr::eq(device.library, arena.allocation.device.library), "weight arena device mismatch");
            arena.view(name, bytes)
        }
        None => Allocation::new(device, bytes, standalone.tag()),
    }
}

/// Injection changes storage only, never device scope or the admitted extent.
pub fn checked_weight_allocation<'a>(device: Device<'a>, name: &str, bytes: usize,
    mut allocate: impl FnMut(&str, usize) -> Result<Allocation<'a>>) -> Result<Allocation<'a>> {
    ensure!(!name.is_empty() && bytes > 0, "empty named weight allocation");
    let previous = device.library.cuda_get_device()?;
    let owner = allocate(name, bytes)?;
    ensure!(device.library.cuda_get_device()? == previous && owner.device.id == device.id
        && owner.buffer.device_id == device.id && std::ptr::eq(owner.device.library, device.library)
        && owner.buffer.bytes == bytes && !owner.buffer.ptr.is_null(),
        "weight allocation differs from {}:{name}/{bytes}", device.id);
    Ok(owner)
}

#[derive(Clone, Debug)]
pub struct ArenaLayout {
    regions: Vec<Range<usize>>,
    bytes: usize,
    backing_bytes: usize,
    validation_bytes: usize,
    generated: Vec<Range<usize>>,
    weights: Option<cuteafd_loader_placement::serving_capacity::WeightArenaLayout>,
}

impl ArenaLayout {
    /// Keep each existing layer layout intact, including its own padding.
    pub fn new(sizes: impl IntoIterator<Item = usize>, admitted: usize) -> Result<Self> {
        let layout = cuteafd_loader_placement::serving_capacity::PackedWeightRegions::new(sizes)?;
        let regions = layout.regions;
        let bytes = layout.bytes;
        ensure!(
            !regions.is_empty() && regions.iter().all(|region| !region.is_empty()) && bytes <= admitted,
            "rank weight arena needs {bytes} bytes, admitted {admitted}"
        );
        Ok(Self {
            regions,
            bytes,
            backing_bytes: bytes,
            validation_bytes: 0,
            generated: Vec::new(),
            weights: None,
        })
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn with_spark_carveout(mut self, admitted: usize) -> Result<Self> {
        self.backing_bytes = usize::try_from(
            cuteafd_loader_placement::serving_capacity::WeightArenaLayout::spark_backing_bytes(self.bytes.try_into()?)?)?;
        ensure!(self.backing_bytes <= admitted, "Spark carveout backing needs {} bytes, admitted {admitted}", self.backing_bytes);
        Ok(self)
    }
    pub fn backing_bytes(&self) -> usize { self.backing_bytes }
    pub fn with_weights(mut self, weights: cuteafd_loader_placement::serving_capacity::WeightArenaLayout) -> Result<Self> {
        ensure!(weights.bytes() == self.bytes, "named weight backing differs from push arena");
        self.weights = Some(weights);
        Ok(self)
    }
    pub fn with_validation(mut self, bytes: usize, admitted_host: usize) -> Result<Self> {
        ensure!(
            bytes <= admitted_host && self.bytes.checked_add(bytes).is_some(),
            "host validation tail exceeds admission"
        );
        self.validation_bytes = bytes;
        Ok(self)
    }
    /// Generated regions are initialized before delivery and written only by
    /// checked load transforms. They are not part of source delivery coverage.
    pub fn with_generated(mut self, mut ranges: Vec<Range<usize>>) -> Result<Self> {
        ranges.sort_by_key(|r| r.start);
        ensure!(ranges.iter().all(|r| r.start < r.end && r.end <= self.bytes)
            && ranges.windows(2).all(|r| r[0].end <= r[1].start),
            "generated regions overlap or exceed the arena");
        self.generated = ranges;
        Ok(self)
    }
    pub fn logical_bytes(&self) -> usize {
        self.bytes + self.validation_bytes
    }
    pub fn region(&self, index: usize) -> Result<Range<usize>> {
        self.regions
            .get(index)
            .cloned()
            .context("rank arena region absent")
    }
}

#[cfg(test)]
#[path = "weight_arena_tests.rs"]
pub mod real_tests;

const MAX_COVERAGE_INTERVALS: usize = 1_000_000;

#[derive(Default)]
pub struct Coverage {
    intervals: BTreeMap<u64, u64>,
    bytes: u64,
    peak: usize,
}
impl Coverage {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn overlaps(&self, start: u64, bytes: u64) -> Result<bool> {
        let end = start.checked_add(bytes).context("coverage end overflow")?;
        ensure!(bytes > 0, "empty delivery fragment");
        if let Some((_, &right)) = self.intervals.range(..=start).next_back() {
            if right > start {
                return Ok(true);
            }
        }
        if let Some((&left, _)) = self.intervals.range(start..).next() {
            if left < end {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn insert_disjoint(&mut self, start: u64, bytes: u64) -> Result<()> {
        ensure!(
            !self.overlaps(start, bytes)?,
            "overlapping delivery fragment [{start}, +{bytes})"
        );
        self.insert(start, bytes)
    }

    pub fn insert(&mut self, start: u64, bytes: u64) -> Result<()> {
        self.insert_bounded(start, bytes, MAX_COVERAGE_INTERVALS)
    }
    fn insert_bounded(&mut self, start: u64, bytes: u64, cap: usize) -> Result<()> {
        let mut end = start.checked_add(bytes).context("coverage end overflow")?;
        ensure!(bytes > 0, "empty delivery fragment");
        let mut start = start;
        if let Some((&left, &right)) = self.intervals.range(..=start).next_back() {
            if right >= start {
                start = left;
                end = end.max(right);
            }
        }
        while let Some((&left, &right)) = self.intervals.range(start..).next() {
            if left > end {
                break;
            }
            self.intervals.remove(&left);
            self.bytes -= right - left;
            end = end.max(right);
        }
        ensure!(
            self.intervals.len() < cap,
            "push coverage interval cap exceeded"
        );
        self.bytes = self
            .bytes
            .checked_add(end - start)
            .context("coverage total overflow")?;
        self.intervals.insert(start, end);
        self.peak = self.peak.max(self.intervals.len());
        Ok(())
    }
}

use cuteafd_loader_placement::push_load::PushDestinationShape as Shape;

/// Exact destination footprint of a checked plan, excluding generated padding.
///
/// Delivery is tracked in the rank's packed space: each entry's runs in order,
/// entries in destination order (`plan.check` keeps a rank's entry extents
/// disjoint). Padding between runs never maps, so a fragment touching it is
/// refused and a missing run stays a hole, while a complete delivery is one
/// interval whatever the padding. The footprint costs O(entries), not O(runs).
#[derive(Default)]
pub struct ExpectedCoverage {
    shapes: Vec<Shape>,
    bytes: u64,
}
impl ExpectedCoverage {
    pub fn heap_bytes(&self) -> usize {
        self.shapes.capacity() * size_of::<Shape>()
            + self.shapes.iter().map(|shape| shape.dims.capacity() * size_of::<(u64,u64)>()).sum::<usize>()
    }

    pub fn from_plan(
        plan: &cuteafd_loader_placement::push_load::builder::CheckedPlan,
        rank: u32,
    ) -> Result<Self> {
        use cuteafd_loader_placement::push_load::plan::Steps;
        let mut shapes = Vec::new();
        for entry in plan.plan.entries.iter().filter(|e| e.rank == rank) {
            let pattern = &plan.plan.patterns[entry.pattern as usize];
            let mut run = u64::from(pattern.run);
            let mut dims = Vec::new();
            let mut extent = run;
            let mut empty = false;
            for dim in pattern.dims.iter().rev() {
                let count = match &dim.steps {
                    Steps::Count(n) => u64::from(*n),
                    Steps::Indices(v) => v.len() as u64,
                };
                if count == 0 {
                    empty = true;
                    break;
                }
                if count == 1 {
                    continue;
                }
                ensure!(dim.dst_stride >= extent, "plan pattern destination strides overlap");
                if dims.is_empty() && dim.dst_stride == run {
                    run = run.checked_mul(count).context("expected footprint overflow")?;
                    extent = run;
                } else {
                    dims.push((count, dim.dst_stride));
                    extent = (count - 1)
                        .checked_mul(dim.dst_stride)
                        .and_then(|v| v.checked_add(extent))
                        .context("expected extent overflow")?;
                }
            }
            if empty {
                continue;
            }
            dims.reverse();
            shapes.push(Shape { dst_base: entry.dst_base, dst_len: extent, packed_base: 0, run,
                dims: dims.into_boxed_slice().into_vec() });
        }
        shapes.sort_unstable_by_key(|shape| shape.dst_base);
        let mut bytes = 0u64;
        let mut end = 0u64;
        for shape in &mut shapes {
            ensure!(shape.dst_base >= end, "plan entries overlap in the rank arena");
            end = shape.dst_base.checked_add(shape.dst_len).context("expected end overflow")?;
            shape.packed_base = bytes;
            let runs = shape
                .dims
                .iter()
                .try_fold(1u64, |n, &(count, _)| n.checked_mul(count))
                .context("expected run count overflow")?;
            bytes = runs
                .checked_mul(shape.run)
                .and_then(|v| v.checked_add(bytes))
                .context("expected footprint overflow")?;
        }
        ensure!(
            Some(&bytes) == plan.totals.rank_bytes.get(rank as usize),
            "checked plan destination total differs from footprint"
        );
        // Trim spare shape slots so the charged heap extent matches the retained footprint.
        Ok(Self { shapes: shapes.into_boxed_slice().into_vec(), bytes })
    }

    /// The packed position of destination byte `offset` and the bytes left in
    /// its run, or None when `offset` is padding or outside every entry.
    fn locate(&self, offset: u64) -> Option<(u64, u64)> {
        let index = self.shapes.partition_point(|shape| shape.dst_base <= offset).checked_sub(1)?;
        let shape = &self.shapes[index];
        let mut rel = offset - shape.dst_base;
        if rel >= shape.dst_len {
            return None;
        }
        let mut linear = 0u64;
        for &(count, stride) in &shape.dims {
            let step = rel / stride;
            if step >= count {
                return None;
            }
            rel -= step * stride;
            linear = linear * count + step;
        }
        (rel < shape.run).then(|| (shape.packed_base + linear * shape.run + rel, shape.run - rel))
    }

    /// Packed intervals of a destination fragment, coalesced; None if any
    /// byte is padding or outside the footprint.
    fn packed(&self, start: u64, bytes: u64) -> Option<Vec<(u64, u64)>> {
        let end = start.checked_add(bytes)?;
        let mut out: Vec<(u64, u64)> = Vec::new();
        let mut at = start;
        while at < end {
            let (packed, left) = self.locate(at)?;
            let take = left.min(end - at);
            match out.last_mut() {
                Some((s, n)) if *s + *n == packed => *n += take,
                _ => out.push((packed, take)),
            }
            at += take;
        }
        Some(out)
    }

    /// Record a delivered destination fragment; it must lie in the footprint.
    pub fn record(&self, coverage: &mut Coverage, start: u64, bytes: u64) -> Result<()> {
        ensure!(bytes > 0, "empty delivery fragment");
        let pieces = self.packed(start, bytes).context("delivered fragment outside checked footprint")?;
        for (packed, length) in pieces {
            coverage.insert(packed, length)?;
        }
        Ok(())
    }

    /// Returns `true` if any byte of `[start, start + bytes)` was already recorded in `coverage`.
    pub fn overlaps_coverage(&self, coverage: &Coverage, start: u64, bytes: u64) -> Result<bool> {
        ensure!(bytes > 0, "empty delivery fragment");
        if let Some((packed, left)) = self.locate(start) {
            if left >= bytes {
                return coverage.overlaps(packed, bytes);
            }
        }
        let pieces = self.packed(start, bytes).context("fragment outside checked footprint")?;
        for (packed, length) in pieces {
            if coverage.overlaps(packed, length)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Record a delivered destination fragment, failing closed if outside the checked footprint
    /// OR overlapping any previously recorded byte.
    pub fn record_disjoint(&self, coverage: &mut Coverage, start: u64, bytes: u64) -> Result<()> {
        ensure!(bytes > 0, "empty delivery fragment");
        // Fast path: single packed run (avoids Vec allocation on every strided row field).
        if let Some((packed, left)) = self.locate(start) {
            if left >= bytes {
                return coverage.insert_disjoint(packed, bytes);
            }
        }
        let pieces = self.packed(start, bytes).context("delivered fragment outside checked footprint")?;
        // Validate every packed sub-interval before mutating `coverage` so a rejected fragment
        // never leaves partial coverage behind.
        for &(packed, length) in &pieces {
            ensure!(
                !coverage.overlaps(packed, length)?,
                "overlapping delivery fragment at destination [{start}, +{bytes})"
            );
        }
        for (packed, length) in pieces {
            coverage.insert(packed, length)?;
        }
        Ok(())
    }

    /// Returns `true` when every planned destination byte in `self` is provably disjoint from
    /// every planned destination byte in `other` (used to validate multi-pass host-arena pushes
    /// such as strided OG weights + scales targeting the same host arena).
    pub fn disjoint_from(&self, other: &Self) -> bool {
        fn shapes_disjoint(a: &Shape, b: &Shape, a_cov: &ExpectedCoverage, b_cov: &ExpectedCoverage) -> bool {
            let a_end = a.dst_base.saturating_add(a.dst_len);
            let b_end = b.dst_base.saturating_add(b.dst_len);
            if a_end <= b.dst_base || b_end <= a.dst_base {
                return true;
            }
            if a.dims.is_empty() {
                return !b_cov.overlaps(a.dst_base, a_end);
            }
            if b.dims.is_empty() {
                return !a_cov.overlaps(b.dst_base, b_end);
            }
            // Fast O(1) modular check for 1-D strided interleaved fields sharing one row stride `P`.
            if a.dims.len() == 1 && b.dims.len() == 1 && a.dims[0].1 == b.dims[0].1 {
                let stride = a.dims[0].1;
                if stride > 0 && a.run < stride && b.run < stride {
                    let ra = a.dst_base % stride;
                    let rb = b.dst_base % stride;
                    let delta = (rb + stride - ra) % stride;
                    return delta >= a.run && delta.checked_add(b.run).is_some_and(|end| end <= stride);
                }
            }
            false
        }
        for a in &self.shapes {
            let a_end = a.dst_base.saturating_add(a.dst_len);
            // Only shapes in `other` whose bounding box intersects `[a.dst_base, a_end)` need checking.
            let first = other.shapes.partition_point(|b| b.dst_base.saturating_add(b.dst_len) <= a.dst_base);
            for b in &other.shapes[first..] {
                if b.dst_base >= a_end {
                    break;
                }
                if !shapes_disjoint(a, b, self, other) {
                    return false;
                }
            }
        }
        true
    }
    /// Separate a bounded staged tail from the resident/source prefix. Tail
    /// offsets become relative to `base`; no delivery may straddle the gap.
    pub fn split_at(self, base: u64) -> Result<(Self, Self)> {
        let (mut prefix, mut tail) = (Self::default(), Self::default());
        for mut shape in self.shapes {
            let bytes = shape.dims.iter().fold(shape.run, |n, &(count, _)| n * count);
            if shape.dst_base + shape.dst_len <= base {
                shape.packed_base = prefix.bytes;
                prefix.bytes += bytes;
                prefix.shapes.push(shape);
            } else {
                ensure!(shape.dst_base >= base, "delivery crosses staged-tail boundary");
                shape.dst_base -= base;
                shape.packed_base = tail.bytes;
                tail.bytes += bytes;
                tail.shapes.push(shape);
            }
        }
        Ok((prefix, tail))
    }
    /// Delivered coverage equals this footprint exactly.
    pub fn complete(&self, delivered: &Coverage) -> bool {
        delivered.bytes == self.bytes
            && (self.bytes == 0 || delivered.intervals.iter().eq([(&0, &self.bytes)]))
    }
    pub fn bytes(&self) -> u64 { self.bytes }
    pub fn contains(&self, start: u64, bytes: u64) -> bool {
        bytes > 0 && self.packed(start, bytes).is_some()
    }
    /// Contiguous ascending destination spans, one entry each (fixtures).
    #[cfg(any(test, feature = "test-support"))]
    pub fn spans(spans: &[(u64, u64)]) -> Self {
        let mut bytes = 0;
        let shapes = spans.iter().map(|&(dst_base, len)| {
            let shape = Shape { dst_base, dst_len: len, packed_base: bytes, run: len, dims: Vec::new() };
            bytes += len;
            shape
        }).collect();
        Self { shapes, bytes }
    }
    /// End of the last planned byte (the footprint's destination extent).
    pub fn end(&self) -> u64 {
        self.shapes.last().map_or(0, |shape| shape.dst_base + shape.dst_len)
    }
    /// Whether a generated range touches a delivered run, without expanding
    /// the shape into per-row intervals.
    pub(super) fn overlaps(&self, start: u64, end: u64) -> bool {
        fn inner(dims: &[(u64, u64)], run: u64, start: u64, end: u64) -> bool {
            let Some((&(count, stride), rest)) = dims.split_first() else { return start < run && end > 0 };
            let step = start / stride;
            if step >= count { return false; }
            let at = step * stride;
            inner(rest, run, start - at, end - at)
                || (step + 1 < count && end > at + stride)
        }
        self.shapes.iter().any(|shape| {
            shape.dst_base < end && start < shape.dst_base + shape.dst_len
                && inner(&shape.dims, shape.run, start.saturating_sub(shape.dst_base), end - shape.dst_base)
        })
    }
    /// Every destination gap below `limit` in ascending order: between
    /// entries, between runs inside each entry, and after the last entry.
    fn gaps(&self, limit: u64, gap: &mut dyn FnMut(u64, u64) -> Result<()>) -> Result<()> {
        fn inner(dims: &[(u64, u64)], run: u64, base: u64,
            gap: &mut dyn FnMut(u64, u64) -> Result<()>) -> Result<()> {
            let Some((&(count, stride), rest)) = dims.split_first() else { return Ok(()) };
            let extent = rest.iter().fold(run, |e, &(n, s)| (n - 1) * s + e);
            for step in 0..count {
                let at = base + step * stride;
                inner(rest, run, at, gap)?;
                if step + 1 < count && stride > extent {
                    gap(at + extent, at + stride)?;
                }
            }
            Ok(())
        }
        let mut cursor = 0u64;
        for shape in &self.shapes {
            if shape.dst_base >= limit { break; }
            gap(cursor, shape.dst_base)?;
            inner(&shape.dims, shape.run, shape.dst_base, &mut |a, b| gap(a.min(limit), b.min(limit)))?;
            cursor = (shape.dst_base + shape.dst_len).min(limit);
        }
        gap(cursor.min(limit), limit)
    }
}

pub struct LoadingArena<'a> {
    tag: ArenaTag<arena_class::Immutable>,
    allocation: Allocation<'a>,
    layout: ArenaLayout,
    expected: ExpectedCoverage,
    coverage: Coverage,
    validation: Vec<u8>,
}

/// Post-Done owner: semantic checks and descriptor uploads may now run, but
/// execution still cannot borrow a published view until initialization succeeds.
pub struct DeliveredArena<'a> {
    tag: ArenaTag<arena_class::Immutable>,
    allocation: Allocation<'a>,
    layout: ArenaLayout,
    validation: Vec<u8>,
    expected: ExpectedCoverage,
}

pub struct ReadyArena<'a> {
    tag: ArenaTag<arena_class::Immutable>,
    allocation: Allocation<'a>,
    layout: ArenaLayout,
}

/// Non-owning, lifetime-bound layer region; it cannot outlive the rank owner.
pub struct WeightView<'s> {
    buffer: CuteafdDeviceBuffer,
    _owner: std::marker::PhantomData<&'s ReadyArena<'s>>,
}

fn slice(buffer: CuteafdDeviceBuffer, range: Range<usize>) -> Result<CuteafdDeviceBuffer> {
    ensure!(
        range.start <= range.end && range.end <= buffer.bytes,
        "weight view exceeds rank arena"
    );
    // SAFETY: the byte range was checked inside the owner's live allocation.
    let ptr = unsafe { buffer.ptr.cast::<u8>().add(range.start).cast() };
    Ok(CuteafdDeviceBuffer {
        ptr,
        bytes: range.len(),
        ..buffer
    })
}

impl<'a> LoadingArena<'a> {
    #[track_caller]
    pub fn new(
        device: Device<'a>,
        layout: ArenaLayout,
        expected: ExpectedCoverage,
        tag: ArenaTag<arena_class::Immutable>,
    ) -> Result<Self> {
        ensure!(
            expected.end() <= layout.logical_bytes() as u64,
            "expected footprint exceeds admitted arena"
        );
        ensure!(layout.generated.iter().all(|r| !expected.overlaps(r.start as u64, r.end as u64)),
            "generated region overlaps delivered source bytes");
        let validation = vec![0; layout.validation_bytes];
        let allocation = match &layout.weights {
            Some(weights) => allocate_weight_arena(device, weights, tag.tag())?,
            None => Allocation::expert_backing(device, layout.backing_bytes(), tag.tag().owner, tag.tag())?,
        };
        let initialized = if layout.generated.is_empty() { Ok(()) } else { device.run(|| {
            let queued = layout.generated.iter().try_for_each(|range| {
                let buffer = slice(allocation.buffer, range.clone())?;
                // SAFETY: generated ranges are disjoint unpublished arena storage.
                unsafe { device.library.zero_pitched_async(buffer, range.len(), range.len(), 1, std::ptr::null_mut()) }
            });
            // SAFETY: the arena retains all queued zero-fill destinations.
            let drained = unsafe { device.library.cuda_stream_synchronize(std::ptr::null_mut()) };
            drained?;
            queued
        }) };
        if initialized.is_err() { device.library.quarantine_module_after_failed_drain(); }
        initialized?;
        Ok(Self {
            tag,
            allocation,
            layout,
            expected,
            coverage: Coverage::default(),
            validation,
        })
    }

    pub fn belongs_to(&self, device: Device<'_>) -> bool {
        self.allocation.device.id == device.id
            && std::ptr::eq(self.allocation.device.library, device.library)
    }
    pub fn device_bytes(&self) -> usize { self.layout.bytes() }
    pub fn logical_bytes(&self) -> usize { self.layout.logical_bytes() }
    pub fn check_fragment(&self, offset: u64, bytes: u64) -> Result<()> {
        ensure!(bytes > 0 && self.expected.contains(offset, bytes), "fragment outside checked footprint");
        Ok(())
    }

    /// Copy-only destination. The ring consumer must retain this owner and
    /// drain its streams before dropping it on every failure path.
    pub fn destination(&self, offset: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
        let end = offset.checked_add(bytes).context("fragment end overflow")?;
        ensure!(end <= self.layout.bytes(), "fragment exceeds logical device extent");
        slice(self.allocation.buffer, offset..end)
    }

    /// Host-tail fragments route directly from the registered ring. Device and
    /// host spans must be split at the logical prefix boundary by the consumer.
    pub fn copy_validation(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        ensure!(
            offset >= self.layout.bytes as u64
                && self.expected.contains(offset, bytes.len() as u64),
            "validation fragment outside checked host tail"
        );
        let start = usize::try_from(offset - self.layout.bytes as u64)?;
        let end = start
            .checked_add(bytes.len())
            .context("validation fragment overflow")?;
        let target = self.validation.get_mut(start..end)
            .context("validation fragment exceeds host tail")?;
        super::load_timing::push(bytes.len(), || target.copy_from_slice(bytes));
        self.expected.record(&mut self.coverage, offset, bytes.len() as u64)
    }

    /// Called only after a slot's CUDA copy event completes, before Release.
    pub fn copied(&mut self, offset: u64, bytes: u64) -> Result<()> {
        ensure!(
            offset
                .checked_add(bytes)
                .is_some_and(|end| end <= self.layout.bytes as u64),
            "completed fragment exceeds rank arena"
        );
        ensure!(
            self.expected.contains(offset, bytes),
            "completed fragment is outside checked plan footprint"
        );
        self.expected.record(&mut self.coverage, offset, bytes)?;
        ensure!(
            self.coverage.bytes <= self.expected.bytes(),
            "rank unique delivery exceeds checked plan"
        );
        Ok(())
    }

    /// Caller observed rank Done and drained every copy. Missing bytes cannot
    /// become execution-visible even when the control socket says Done.
    pub fn done(self) -> Result<DeliveredArena<'a>> {
        ensure!(
            self.expected.complete(&self.coverage),
            "rank Done before all planned bytes completed"
        );
        Ok(DeliveredArena {
            tag: self.tag,
            allocation: self.allocation,
            layout: self.layout,
            validation: self.validation,
            expected: self.expected,
        })
    }
}

impl<'a> DeliveredArena<'a> {
    pub(super) fn footprint(&self) -> &ExpectedCoverage { &self.expected }
    pub fn device(&self) -> Device<'a> { self.allocation.device }
    pub fn buffer(&self, range: Range<usize>) -> Result<CuteafdDeviceBuffer> {
        slice(self.allocation.buffer, range)
    }
    /// Only omitted bytes are generated. Delivered source bytes are never
    /// replaced by zero padding, including replayed or sparse tensor images.
    pub fn zero_padding(&self) -> Result<()> {
        let result = self.device().run(|| {
            let queued = (|| {
                // Fold adjacent equal-width/equal-pitch gaps in constant host
                // memory. A padded plane then needs one enqueue, not one per row.
                let mut pending: Option<(usize, usize, usize, usize)> = None;
                let flush = |(start, width, pitch, rows): (usize, usize, usize, usize)| -> Result<()> {
                    let end = start + (rows - 1) * pitch + width;
                    // SAFETY: only checked complement gaps are selected; this
                    // owner is retained until the unconditional drain below.
                    unsafe { self.device().library.zero_pitched_async(
                        self.buffer(start..end)?, pitch, width, rows, std::ptr::null_mut()) }
                };
                let mut gap = |start: usize, end: usize| -> Result<()> {
                    if start == end { return Ok(()); }
                    let width = end - start;
                    if let Some((base, previous_width, pitch, rows)) = pending {
                        if previous_width == width && (rows == 1 || Some(start - base) == rows.checked_mul(pitch)) {
                            pending = Some((base, width, if rows == 1 { start - base } else { pitch }, rows + 1));
                            return Ok(());
                        }
                        flush((base, previous_width, pitch, rows))?;
                    }
                    pending = Some((start, width, width, 1));
                    Ok(())
                };
                self.expected.gaps(self.layout.bytes as u64, &mut |start, end| {
                    let mut cursor = usize::try_from(start)?;
                    let end = usize::try_from(end)?;
                    // Preserve generated scale planes without expanding the
                    // shape-based source footprint into per-row intervals.
                    let first = self.layout.generated.partition_point(|r| r.end <= cursor);
                    for range in &self.layout.generated[first..] {
                        if range.start >= end { break; }
                        gap(cursor, range.start.max(cursor))?;
                        cursor = range.end.min(end);
                    }
                    gap(cursor, end)
                })?;
                if let Some(group) = pending { flush(group)?; }
                Ok(())
            })();
            // A failed enqueue can still leave earlier zero fills in flight.
            // SAFETY: the current device owns the default stream and arena.
            let drained = unsafe { self.device().library.cuda_stream_synchronize(std::ptr::null_mut()) };
            drained?;
            Ok(queued)
        });
        // Device binding/restoration can fail outside the drain closure too.
        if result.is_err() { self.device().library.quarantine_module_after_failed_drain(); }
        result?
    }
    pub fn validation(&self) -> &[u8] {
        &self.validation
    }
    pub fn region(&self, index: usize) -> Result<CuteafdDeviceBuffer> {
        slice(self.allocation.buffer, self.layout.region(index)?)
    }

    /// Preserve semantic validation and generated descriptors, after Done and
    /// before execution. An error consumes and discards the unpublished arena.
    pub fn initialize(
        self,
        initialize: impl FnOnce(&Self) -> Result<()>,
    ) -> Result<ReadyArena<'a>> {
        initialize(&self)?;
        Ok(ReadyArena {
            tag: self.tag,
            allocation: self.allocation,
            layout: self.layout,
        })
    }
}

impl<'a> ReadyArena<'a> {
    /// Reuse the verified named backing for the same execution views as a mount.
    pub(crate) fn into_weights(self, tag: ArenaTag<arena_class::Immutable>) -> Result<DeviceWeightArena<'a>> {
        let layout = self.layout.weights.context("push arena has no named weights")?;
        // A GB10 arena can span a display carveout and a device tail. The
        // base address identifies the physical carveout in the ledger.
        ensure!(self.tag.tag() == tag.tag(), "push weight arena tag mismatch");
        Ok(DeviceArena { layout, allocation: std::rc::Rc::new(self.allocation), tag })
    }

    pub fn device(&self) -> Device<'_> { self.allocation.device }
    pub fn allocation_buffer(&self) -> CuteafdDeviceBuffer { self.allocation.buffer }

    pub fn inventory_view(&self, inventory: &mut super::receipts::Inventory<'_>,
        name: &str, buffer: CuteafdDeviceBuffer) -> Result<()> {
        match self.allocation.weight_backing() {
            Some(backing) => inventory.weight_view(name, buffer, backing),
            None => inventory.backed_device(name, buffer, self.allocation.buffer),
        }
    }

    pub fn region(&self, index: usize) -> Result<WeightView<'_>> {
        Ok(WeightView {
            buffer: slice(self.allocation.buffer, self.layout.region(index)?)?,
            _owner: std::marker::PhantomData,
        })
    }
}

impl WeightView<'_> {
    pub fn buffer(&self) -> CuteafdDeviceBuffer {
        self.buffer
    }
    pub fn subregion(&self, offset: usize, bytes: usize) -> Result<WeightView<'_>> {
        Ok(WeightView {
            buffer: slice(
                self.buffer,
                offset
                    ..offset
                        .checked_add(bytes)
                        .context("weight subregion overflow")?,
            )?,
            _owner: std::marker::PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;

    fn expected(bytes: u64) -> Result<ExpectedCoverage> {
        Ok(if bytes == 0 { ExpectedCoverage::default() } else { ExpectedCoverage::spans(&[(0, bytes)]) })
    }

    #[test]
    fn packed_binding_requires_exclusive_handoff_and_exact_coverage() -> Result<()> {
        use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        fixture.configure_memory(&library, 0, 4096)?;
        let layout = WeightArenaLayout::new("rank", [
            ("first".into(), 17), ("middle".into(), 31), ("last".into(), 4),
        ])?;
        let tag = crate::shared::memory::TEST_ARENA;
        let mount = || DeviceWeightArena::new(device, layout.clone(), tag);
        let arena = mount()?;
        let published = arena.view("first", 17)?;
        assert!(arena.into_packed_binding().is_err());
        drop(published);
        let mut partial = mount()?.into_packed_binding()?;
        partial.bind("first", 17)?;
        assert!(partial.bind("last", 4).is_err());
        assert!(partial.finish().is_err());

        let transfer = ArenaLayout::new([layout.bytes()], 4096)?.with_weights(layout)?;
        let ready = LoadingArena::new(device, transfer, expected(0)?, tag)?
            .done()?.initialize(|arena| arena.zero_padding())?;
        let mut rank = ready.into_weights(tag)?.into_packed_binding()?;
        let first = rank.bind("first", 17)?;
        assert!(rank.bind("first", 17).is_err());
        assert!(rank.bind("middle", 32).is_err());
        rank.bind("middle", 31)?;
        let last = rank.bind("last", 4)?;
        assert_eq!(rank.bytes(), 516);
        rank.finish()?;
        assert_eq!(last.buffer.ptr as usize, first.buffer.ptr as usize + 512);
        assert_eq!(fixture.events()?.matches('d').count(), 2);
        drop((first, last));
        assert_eq!(fixture.events()?.matches('d').count(), 3);
        Ok(())
    }

    #[test]
    fn layout_admits_before_allocation_and_keeps_layer_offsets() -> Result<()> {
        let layout = ArenaLayout::new([257, 32], 544)?;
        assert_eq!(layout.region(0)?, 0..257);
        assert_eq!(layout.region(1)?, 512..544);
        assert!(ArenaLayout::new([257, 32], 543).is_err());
        assert!(ArenaLayout::new([usize::MAX, 1], usize::MAX).is_err());
        assert!(ArenaLayout::new([], 0).is_err());
        Ok(())
    }

    #[test]
    fn spark_carveout_admits_physical_tail_without_expanding_transfer_or_mount_views() -> Result<()> {
        use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
        let sizes = vec![929_929_728usize; 86];
        let logical: usize = sizes.iter().sum();
        let physical = usize::try_from(WeightArenaLayout::spark_backing_bytes(logical as u64)?)?;
        assert!(physical > logical);
        let original = ArenaLayout::new(sizes.iter().copied(), logical)?;
        assert!(original.clone().with_spark_carveout(physical - 1).is_err());
        let push = original.clone().with_spark_carveout(physical)?;
        assert_eq!((push.logical_bytes(), push.bytes(), push.backing_bytes()), (logical, logical, physical));
        assert_eq!(original.regions, push.regions);
        let mount = WeightArenaLayout::new("experts/spark-test",
            sizes.into_iter().enumerate().map(|(index, bytes)| (format!("layer.{index}"), bytes)))?;
        let rounded = mount.clone().with_spark_carveout()?;
        assert_eq!(rounded.views(), mount.views());
        assert_eq!(rounded.payload_bytes(), mount.payload_bytes());
        assert_eq!(rounded.bytes(), push.backing_bytes());
        assert_eq!(rounded.padding_bytes() - mount.padding_bytes(), physical - logical);
        Ok(())
    }

    #[test]
    fn spark_carveout_engages_non_2mib_mount_push_and_qwen4_moe_without_exposing_pad() -> Result<()> {
        // Installs a process-wide pending attic lease; isolate in a child process so sibling
        // parallel tests that construct Spark/push arenas cannot steal or release the lease.
        const CHILD: &str = "CUTEAFD_SPARK_CARVEOUT_ARENA_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "shared::memory::weight_arena::tests::spark_carveout_engages_non_2mib_mount_push_and_qwen4_moe_without_exposing_pad",
                    "--exact",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            ensure!(
                output.status.success() && stdout.contains("1 passed; 0 failed"),
                "isolated spark carveout arena check failed: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }
        use std::os::fd::{FromRawFd, OwnedFd};
        use cuteafd_ffi::attic;
        use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
        use cuteafd_loader_qwen4::{families::qwen4::Qwen4Config, placement::families::qwen4::moe_experts::ExpertArena, placement::families::qwen4::moe_experts::ExpertHome};
        let _attic_guard = attic::test_guard();
        assert_eq!(attic::release_pending(), 0);

        let make_lease = |bytes: u64| -> Result<attic::Lease> {
            let mut fds = [0i32; 2];
            // SAFETY: socketpair writes two fresh descriptors.
            ensure!(unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_SEQPACKET, 0, fds.as_mut_ptr()) } == 0);
            // SAFETY: both descriptors are fresh and owned here.
            let (client_fd, _peer) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
            let client = attic::Client::from_socket(client_fd, "attic_0123456789abcdef01234567".into())?;
            let fd = OwnedFd::from(std::fs::File::open("/dev/null")?);
            Ok(attic::lease_for_test(client, "0.1.7", vec![(fd, bytes)]))
        };

        // Qwen4 MoE mount tags: Spark target uses experts/spark-*, RTX and MTP do not.
        let cfg = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?)?;
        let spark_plan = ExpertArena::assigned(&cfg, ExpertHome::Spark { world: 5, rank: 0 }, 3..4, false)?.pop().unwrap();
        let rtx_plan = ExpertArena::assigned(&cfg, ExpertHome::Rtx { world: 1, rank: 0 }, 0..1, false)?.pop().unwrap();
        let mtp_plan = ExpertArena::assigned(&cfg, ExpertHome::Rtx { world: 1, rank: 0 }, 0..0, true)?.pop().unwrap();
        assert!(spark_plan.is_spark() && !rtx_plan.is_spark() && !mtp_plan.is_spark());
        assert_eq!(crate::shared::experts::qwen4_moe::ResidentExperts::mount_arena_tag(&spark_plan, false).tag().owner, "experts/spark-qwen4moe");
        assert_eq!(crate::shared::experts::qwen4_moe::ResidentExperts::mount_arena_tag(&rtx_plan, false).tag().owner, "qwen4moe/target");
        assert_eq!(crate::shared::experts::qwen4_moe::ResidentExperts::mount_arena_tag(&mtp_plan, true).tag().owner, "qwen4moe/mtp");

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        let slice = attic::SLICE_BYTES as usize;
        let logical = 2 * slice + (1 << 20); // 5 MiB (2.5 slices)
        let rounded = 3 * slice;             // 6 MiB

        // 1. Non-spark tag (RTX) must NEVER consume a pending Spark carveout lease.
        attic::install(make_lease(slice as u64)?);
        let rtx_layout = WeightArenaLayout::new("experts/rtx-test", [("layer.0".into(), logical)])?;
        let rtx_arena = DeviceWeightArena::new(device, rtx_layout, ArenaTag::experts("qwen4moe/target"))?;
        assert_eq!(attic::pending_bytes(), slice as u64, "RTX arena must leave pending carveout untouched");
        assert_eq!(fixture.carveout_stats(&library)?.4, 0);
        drop(rtx_arena);

        // 2. Spark mount arena with non-2 MiB extent consumes carveout, exposes only logical bytes,
        //    refuses views past logical bytes into the pad, and unmaps the full rounded range on drop.
        let mount_layout = WeightArenaLayout::new("experts/spark-mount-test", [("layer.0".into(), logical)])?;
        let mount_arena = DeviceWeightArena::new(device, mount_layout, ArenaTag::experts("experts/spark-qwen4moe"))?;
        assert_eq!(attic::pending_bytes(), 0);
        assert_eq!(mount_arena.allocation().buffer.bytes, logical);
        assert_eq!(fixture.carveout_stats(&library)?, (rounded, slice, rounded - slice, 0, 1));
        assert!(mount_arena.view("layer.0", logical).is_ok());
        assert!(Allocation::view(&mount_arena.allocation, logical, 256).is_err(), "pad bytes must not be addressable");
        drop(mount_arena);
        assert_eq!(fixture.carveout_stats(&library)?, (rounded, slice, rounded - slice, rounded, 0));

        // 3. Spark push LoadingArena (e.g., Qwen4 MoE push / EXL3 push / FP8 push) consumes carveout,
        //    refuses destinations into the pad, and frees the full rounded range on drop.
        attic::install(make_lease(slice as u64)?);
        let push_layout = ArenaLayout::new([logical], logical)?.with_weights(
            WeightArenaLayout::new("experts/spark-push-test", [("layer.0".into(), logical)])?,
        )?;
        let push_tag = ArenaTag::experts("experts/spark-qwen4moe-push");
        let mut loading = LoadingArena::new(device, push_layout.clone(), expected(logical as u64)?, push_tag)?;
        assert_eq!(attic::pending_bytes(), 0);
        assert_eq!(fixture.carveout_stats(&library)?, (rounded, slice, rounded - slice, rounded, 1));
        assert!(loading.destination(0, logical).is_ok());
        assert!(loading.destination(logical, 256).is_err(), "push destination must not write into pad");
        loading.copied(0, logical as u64)?;
        let weights = loading.done()?.initialize(|_| Ok(()))?.into_weights(push_tag)?;
        assert_eq!(weights.tag(), push_tag.tag());
        assert!(weights.view("layer.0", logical).is_ok());
        drop(weights);
        let empty = LoadingArena::new(device, push_layout, expected(0)?, push_tag)?;
        let ready = empty.done()?.initialize(|_| Ok(()))?;
        assert!(ready.into_weights(ArenaTag::experts("experts/spark-other")).is_err());
        assert_eq!(fixture.carveout_stats(&library)?, (rounded, slice, rounded - slice, rounded, 0));

        // 4. Native carveout allocation failure falls back cleanly to ordinary device memory and releases lease.
        attic::install(make_lease(slice as u64)?);
        fixture.configure_carveout(&library, 3, 0, false)?;
        let fallback_layout = WeightArenaLayout::new("experts/spark-fallback-test", [("layer.0".into(), logical)])?;
        let fallback_arena = DeviceWeightArena::new(device, fallback_layout, ArenaTag::experts("experts/spark-exl3"))?;
        assert_eq!(attic::pending_bytes(), 0);
        assert_eq!(fallback_arena.allocation().buffer.bytes, logical);
        assert_eq!(fallback_arena.allocation().buffer.flags & cuteafd_ffi::DEVICE_BUFFER_FLAG_CARVEOUT, 0);
        assert_eq!(fixture.carveout_stats(&library)?.4, 0);
        drop(fallback_arena);
        Ok(())
    }

    #[test]
    fn generated_ranges_are_disjoint_and_inside_device_storage() -> Result<()> {
        let layout = ArenaLayout::new([512], 512)?;
        assert_eq!(layout.clone().with_generated(vec![256..512, 16..32])?.generated, vec![16..32, 256..512]);
        for ranges in [vec![0..0], vec![0..513], vec![16..32, 31..48]] {
            assert!(layout.clone().with_generated(ranges).is_err());
        }
        Ok(())
    }

    #[test]
    fn staged_coverage_split_preserves_gaps_and_rejects_crossing() -> Result<()> {
        let coverage = ExpectedCoverage::spans(&[(0, 16), (32, 16), (256, 32)]);
        let (prefix, tail) = coverage.split_at(256)?;
        assert!(prefix.contains(0, 16) && prefix.contains(32, 16));
        assert!(!prefix.contains(16, 16));
        assert!(tail.contains(0, 32));
        assert!(!tail.contains(32, 1));
        assert!(expected(32)?.split_at(16).is_err());
        Ok(())
    }

    #[test]
    fn shaped_staged_coverage_rebases_packed_offsets_and_checks_generated_overlap() -> Result<()> {
        let make = || ExpectedCoverage {
            shapes: vec![
                Shape { dst_base: 0, dst_len: 12, packed_base: 0, run: 4, dims: vec![(2, 8)] },
                Shape { dst_base: 256, dst_len: 44, packed_base: 8, run: 4, dims: vec![(2, 32), (2, 8)] },
            ], bytes: 24,
        };
        let expected = make();
        for start in 0..310 {
            for end in start + 1..=310 {
                assert_eq!(expected.overlaps(start, end), (start..end).any(|at| expected.contains(at, 1)),
                    "overlap {start}..{end}");
            }
        }
        assert!(make().split_at(280).is_err());
        let (prefix, tail) = make().split_at(256)?;
        assert_eq!((prefix.bytes(), tail.bytes()), (8, 16));
        let mut delivered = Coverage::default();
        for at in [0, 8, 32, 40] { tail.record(&mut delivered, at, 4)?; }
        assert!(tail.complete(&delivered));
        assert!(!tail.contains(4, 4));
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn generated_planes_survive_padding_zero_and_do_not_complete_source_delivery() -> Result<()> {
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        let layout = ArenaLayout::new([512], 512)?.with_generated(vec![256..512])?;
        assert!(LoadingArena::new(device, layout.clone(), expected(512)?, crate::shared::memory::TEST_ARENA).is_err());
        let mut loading = LoadingArena::new(device, layout, expected(16)?, crate::shared::memory::TEST_ARENA)?;
        let generated = loading.destination(256, 256)?;
        let mut bytes = vec![0xff; 256];
        library.copy_d2h_quiescent(&mut bytes, generated)?;
        assert_eq!(bytes, vec![0; 256]);
        library.copy_h2d(generated, &[0x6b; 256])?;
        assert!(loading.copied(256, 256).is_err());
        loading.copied(0, 16)?;
        let ready = loading.done()?.initialize(|arena| arena.zero_padding())?;
        library.copy_d2h_quiescent(&mut bytes, ready.region(0)?.subregion(256, 256)?.buffer())?;
        assert_eq!(bytes, vec![0x6b; 256]);
        let mut padding = [0xff; 240];
        library.copy_d2h_quiescent(&mut padding, ready.region(0)?.subregion(16, 240)?.buffer())?;
        assert_eq!(padding, [0; 240]);
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn only_done_initialized_arena_publishes_stable_nonowning_views() -> Result<()> {
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 1,
        };
        fixture.configure_memory(&library, 1, 4096)?;
        let mut loading =
            LoadingArena::new(device, ArenaLayout::new([256, 256], 512)?, expected(16)?, crate::shared::memory::TEST_ARENA)?;
        let base = loading.destination(0, 16)?.ptr;
        assert!(loading.destination(510, 4).is_err());
        loading.copied(0, 8)?;
        loading.copied(8, 8)?;
        loading.copied(0, 16)?; // Replayed source file is idempotent.
        assert!(loading.copied(512, 1).is_err());
        let delivered = loading.done()?;
        let ready = delivered.initialize(|arena| {
            assert_eq!(arena.region(0)?.ptr, base);
            Ok(())
        })?;
        let view = ready.region(0)?;
        assert_eq!(view.buffer().ptr, base);
        assert_eq!(view.subregion(8, 8)?.buffer().bytes, 8);
        assert!(view.subregion(250, 8).is_err());
        assert_eq!(fixture.events()?.matches('D').count(), 1);
        assert_eq!(fixture.events()?.matches('d').count(), 0);
        drop(ready);
        assert_eq!(fixture.events()?.matches('d').count(), 1);
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn host_validation_tail_is_admitted_routed_and_checked_only_after_done() -> Result<()> {
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let footprint = ExpectedCoverage::spans(&[(0, 4), (256, 4)]);
        let layout = ArenaLayout::new([256], 256)?.with_validation(4, 4)?;
        assert!(ArenaLayout::new([256], 256)?.with_validation(4, 3).is_err());
        let mut loading = LoadingArena::new(device, layout, footprint, crate::shared::memory::TEST_ARENA)?;
        assert!(loading.copied(16, 4).is_err()); // Equal-size padding is not planned payload.
        assert!(loading.copied(256, 4).is_err()); // No device copy to host tail.
        loading.copied(0, 4)?;
        loading.copy_validation(256, &0xcbac1fedu32.to_le_bytes())?;
        let delivered = loading.done()?;
        assert_eq!(delivered.validation(), &0xcbac1fedu32.to_le_bytes());
        let _ready = delivered.initialize(|value| {
            ensure!(
                u32::from_le_bytes(value.validation().try_into()?) == 0xcbac1fed,
                "bad multiplier"
            );
            Ok(())
        })?;
        assert_eq!(fixture.events()?.matches('D').count(), 1);
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn incomplete_delivery_or_failed_initialization_never_publishes() -> Result<()> {
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let loading = LoadingArena::new(device, ArenaLayout::new([256], 256)?, expected(4)?, crate::shared::memory::TEST_ARENA)?;
        assert!(loading.done().is_err());
        let delivered =
            LoadingArena::new(device, ArenaLayout::new([256], 256)?, expected(0)?, crate::shared::memory::TEST_ARENA)?.done()?;
        assert!(delivered
            .initialize(|_| anyhow::bail!("semantic check failed"))
            .is_err());
        assert_eq!(fixture.events()?.matches('D').count(), 2);
        assert_eq!(fixture.events()?.matches('d').count(), 2);
        Ok(())
    }
}

#[cfg(test)]
mod coverage_tests {
    use super::*;
    use cuteafd_loader_placement::{push_load::builder::CheckedPlan, push_load::plan::Dim, push_load::plan::Entry, push_load::plan::Pattern, push_load::plan::Plan, push_load::plan::Steps};

    fn checked(patterns: Vec<Pattern>, entries: Vec<Entry>, file: u64, arena: u64) -> Result<CheckedPlan> {
        let plan = Plan { files: vec!["weights".into()], patterns, entries };
        let totals = plan.check(&[file], &[arena])?;
        Ok(CheckedPlan { plan, file_sizes: vec![file], arenas: vec![arena], totals })
    }
    fn entry(pattern: u32, src_base: u64, dst_base: u64) -> Entry {
        Entry { file: 0, pattern, rank: 0, src_base, dst_base }
    }
    /// Every destination run of the rank's entries (oracle).
    fn runs(plan: &CheckedPlan) -> Vec<(u64, u64)> {
        let mut out = plan.plan.entries.iter().flat_map(|e| {
            let p = &plan.plan.patterns[e.pattern as usize];
            p.runs().into_iter().map(move |(_, d)| (e.dst_base + d, u64::from(p.run)))
        }).collect::<Vec<_>>();
        out.sort_unstable();
        out
    }
    /// Gaps must be exactly the complement of the runs below `limit`.
    fn assert_gaps(expected: &ExpectedCoverage, plan: &CheckedPlan, limit: u64) -> Result<()> {
        let mut want = Vec::new();
        let mut cursor = 0;
        for (start, len) in runs(plan) {
            if start.min(limit) > cursor { want.push((cursor, start.min(limit))); }
            cursor = (start + len).min(limit);
        }
        if limit > cursor { want.push((cursor, limit)); }
        let mut got = Vec::new();
        expected.gaps(limit, &mut |a, b| { if a < b { got.push((a, b)); } Ok(()) })?;
        // Adjacent gaps may be reported separately; merge before comparing.
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (a, b) in got {
            match merged.last_mut() { Some((_, e)) if *e == a => *e = b, _ => merged.push((a, b)) }
        }
        assert_eq!(merged, want);
        Ok(())
    }

    #[test]
    fn expected_footprint_excludes_padding_and_merges_dense_axes() -> Result<()> {
        let plan = checked(
            vec![Pattern {
                run: 4,
                dims: vec![
                    Dim { steps: Steps::Count(2), src_stride: 64, dst_stride: 16 },
                    Dim { steps: Steps::Indices(vec![0, 3]), src_stride: 4, dst_stride: 4 },
                ],
            }],
            vec![entry(0, 0, 0)],
            128,
            32,
        )?;
        let expected = ExpectedCoverage::from_plan(&plan, 0)?;
        assert_eq!(expected.bytes(), 16);
        assert!(expected.contains(4, 4));
        assert!(!expected.contains(4, 8));
        assert!(!expected.contains(8, 4));
        assert!(ExpectedCoverage::from_plan(&plan, 2).is_err());
        assert_gaps(&expected, &plan, 32)?;
        Ok(())
    }

    #[test]
    fn padding_never_hides_a_missing_run() -> Result<()> {
        // Four 6-byte rows at an 8-byte pitch: 2 bytes of padding per row.
        let pattern = Pattern { run: 6, dims: vec![Dim { steps: Steps::Count(4), src_stride: 6, dst_stride: 8 }] };
        let plan = checked(vec![pattern], vec![entry(0, 0, 0)], 24, 40)?;
        let expected = ExpectedCoverage::from_plan(&plan, 0)?;
        let mut coverage = Coverage::default();
        for row in [0u64, 1, 3] {
            expected.record(&mut coverage, row * 8, 6)?;
        }
        assert!(!expected.complete(&coverage), "a missing row must stay a hole");
        // Padding is not deliverable, alone or straddling a run.
        assert!(expected.record(&mut coverage, 6, 2).is_err());
        assert!(expected.record(&mut coverage, 20, 6).is_err());
        assert!(expected.record(&mut coverage, 30, 2).is_err());
        expected.record(&mut coverage, 16, 6)?;
        assert!(expected.complete(&coverage));
        assert_eq!(coverage.intervals.len(), 1);
        // Replays merge without changing the total.
        expected.record(&mut coverage, 8, 6)?;
        assert_eq!(coverage.bytes, 24);
        assert_gaps(&expected, &plan, 40)?;
        Ok(())
    }

    /// MiMo V2.6 Pro TP6 Down on a 256-wide rank stored at the padded 384
    /// width: one 256 B run per row at a 384 B pitch, every expert of a layer.
    #[test]
    fn padded_mimo_down_layer_stays_far_under_the_cap() -> Result<()> {
        let (rows, experts, width, pitch, cols) = (6144u64, 384u64, 256u64, 384u64, 2048u64);
        let pattern = Pattern {
            run: width as u32,
            dims: vec![Dim { steps: Steps::Count(rows as u32), src_stride: cols, dst_stride: pitch }],
        };
        let image = rows * pitch;
        let entries = (0..experts).map(|e| entry(0, e * rows * cols + 768, e * image)).collect();
        let plan = checked(vec![pattern], entries, experts * rows * cols, experts * image)?;
        let expected = ExpectedCoverage::from_plan(&plan, 0)?;
        assert_eq!(expected.bytes(), rows * experts * width);
        let mut coverage = Coverage::default();
        // Deliver in file order, one row run at a time, as the source does.
        for e in 0..experts {
            for row in 0..rows {
                expected.record(&mut coverage, e * image + row * pitch, width)?;
            }
            assert!(coverage.intervals.len() <= 1);
        }
        assert!(expected.complete(&coverage));
        assert_eq!(coverage.peak, 1, "2.4M row runs fold into one packed interval");
        Ok(())
    }

    #[test]
    fn gaps_follow_multi_dimensional_and_inter_entry_padding() -> Result<()> {
        let patterns = vec![
            Pattern { run: 3, dims: vec![
                Dim { steps: Steps::Count(2), src_stride: 100, dst_stride: 20 },
                Dim { steps: Steps::Indices(vec![1, 4, 5]), src_stride: 3, dst_stride: 5 },
            ] },
            Pattern { run: 8, dims: vec![] },
        ];
        let plan = checked(patterns, vec![entry(1, 300, 2), entry(0, 0, 12), entry(1, 400, 60)], 512, 80)?;
        let expected = ExpectedCoverage::from_plan(&plan, 0)?;
        assert_gaps(&expected, &plan, 80)?;
        assert_gaps(&expected, &plan, 40)?;
        let mut coverage = Coverage::default();
        for (start, len) in runs(&plan).into_iter().rev() {
            assert!(!expected.complete(&coverage));
            expected.record(&mut coverage, start, len)?;
        }
        assert!(expected.complete(&coverage));
        Ok(())
    }

    #[test]
    fn replay_merges_partial_overlaps_and_cap_fails_closed() -> Result<()> {
        let mut coverage = Coverage::default();
        coverage.insert_bounded(4, 4, 2)?;
        coverage.insert_bounded(16, 4, 2)?;
        assert!(coverage.insert_bounded(32, 4, 2).is_err());
        coverage.insert_bounded(0, 18, 2)?;
        coverage.insert_bounded(0, 20, 2)?;
        assert_eq!(coverage.intervals, [(0, 20)].into());
        assert_eq!(coverage.bytes, 20);
        assert_eq!(coverage.peak, 2);
        Ok(())
    }
}
