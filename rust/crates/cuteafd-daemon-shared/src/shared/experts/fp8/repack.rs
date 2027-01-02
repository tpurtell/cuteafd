//! One native FP8 expert, in either direction. Each Spark/card overlap is a
//! packed segment of [gate, up, down] weight/scale pairs (gate omitted for
//! ungated layers). No padding crosses the wire. Both endpoints derive the
//! same segment from the checkpoint loader's logical ownership ranges.
mod executor;
pub use executor::{Fp8Card, Fp8Move, Fp8Target};

use super::{ExpertFormat, Fp8ExpertTensors, Fp8Layer, Fp8Projection, Slicing};
use crate::shared::memory::push_fp8::slice;
use anyhow::{ensure, Context, Result};
use cuteafd_core::SparkSlice;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use std::{ffi::c_void, ops::Range};

#[derive(Clone, Copy)]
pub struct Layout {
    pub world: usize,
    pub slicing: Slicing,
}

#[derive(Clone, Copy)]
pub enum Endpoint {
    Spark(usize),
    Card(usize),
}

#[derive(Clone, Copy)]
pub enum Direction {
    Pack,
    Unpack,
}

#[derive(Debug)]
struct Rect {
    plane: usize,
    offset: usize,
    pitch: usize,
    width: usize,
    rows: usize,
    // None marks implicit zero padding, only written on unpack.
    wire: Option<usize>,
}

/// Reuse across physical slots. Staging contains the overlapping peer segments
/// in peer rank order, even when layer rotation changes logical order.
pub struct RepackPlan {
    endpoint: Endpoint,
    world: usize,
    slice: SparkSlice,
    strides: Vec<usize>,
    segments: Vec<Range<usize>>,
    rects: Vec<Rect>,
}

impl RepackPlan {
    /// Supply the Spark catalog (before for_coordinator) and installed layouts.
    pub fn new(
        tensors: &Fp8ExpertTensors,
        layer: usize,
        sparks: Layout,
        cards: Layout,
        endpoint: Endpoint,
    ) -> Result<Self> {
        ensure!(
            !tensors.is_coordinator(),
            "FP8 repack requires the Spark catalog for layer rotation"
        );
        let spark = tensors.for_layer_metadata(layer)?;
        ensure!(
            spark.format() == ExpertFormat::Fp8Block128,
            "expected native FP8 block128"
        );
        let card = spark.for_coordinator();
        let (local, rank, layout, remote, peers) = match endpoint {
            Endpoint::Spark(rank) => (&spark, rank, sparks, &card, cards),
            Endpoint::Card(rank) => (&card, rank, cards, &spark, sparks),
        };
        let intermediate = spark.shape().intermediate;
        ensure!(
            sparks.world > 0
                && sparks.world <= cuteafd_core::MAX_SPARK_WORLD
                && sparks.world <= intermediate / 128
                && (1..=2).contains(&cards.world)
                && rank < layout.world,
            "invalid native FP8 TP geometry"
        );
        // Bound all matrix products before asking the loader for byte pitches.
        ensure!(
            spark.shape().hidden > 0
                && spark.shape().hidden % 128 == 0
                && intermediate
                    .checked_mul(spark.shape().hidden)
                    .and_then(|n| n.checked_mul(6))
                    .is_some(),
            "invalid FP8 matrix size"
        );
        spark.validate_layer(layer)?;
        let slice = slice(local, layer, layout.world, rank, layout.slicing)?;
        let first = slice.first as usize;
        let width = slice.width as usize;
        let mut blocks = vec![];
        let mut plan = Self {
            endpoint,
            world: layout.world,
            slice,
            strides: vec![],
            segments: vec![],
            rects: vec![],
        };
        for &projection in local.projections() {
            for plane in local.projection_slices(projection, layout.world, rank, layout.slicing)? {
                let index = plan.strides.len();
                plan.strides.push(plane.destination_bytes);
                // Per native H128 unit, FC1 contributes a contiguous row
                // group and FC2 a column band in each resident row.
                let (row_bytes, rows, pitch) = if projection == Fp8Projection::Down {
                    (plane.width, plane.rows, plane.destination_pitch)
                } else {
                    (plane.rows * plane.width, 1, plane.rows * plane.width)
                };
                ensure!(
                    width >= 128 && row_bytes % (width / 128) == 0,
                    "invalid FP8 block geometry"
                );
                blocks.push((row_bytes / (width / 128), rows, pitch));
                if plane.destination_pitch > plane.width {
                    plan.rects.push(Rect {
                        plane: index,
                        offset: plane.width,
                        pitch: plane.destination_pitch,
                        width: plane.destination_pitch - plane.width,
                        rows: plane.rows,
                        wire: None,
                    });
                } else {
                    let used = plane.rows * plane.width;
                    if used < plane.destination_bytes {
                        let tail = plane.destination_bytes - used;
                        plan.rects.push(Rect {
                            plane: index,
                            offset: used,
                            pitch: tail,
                            width: tail,
                            rows: 1,
                            wire: None,
                        });
                    }
                }
            }
        }
        let mut cursor = 0usize;
        let mut overlaps = Vec::with_capacity(peers.world);
        for peer in 0..peers.world {
            let (start, len) = remote.rank_range_with(peers.world, peer, peers.slicing)?;
            let left = first.max(start);
            let right = (first + width).min(start + len);
            let begin = cursor;
            if left < right {
                overlaps.push(left..right);
                for (plane, &(step, rows, pitch)) in blocks.iter().enumerate() {
                    let bytes = (right - left) / 128 * step;
                    plan.rects.push(Rect {
                        plane,
                        offset: (left - first) / 128 * step,
                        pitch,
                        width: bytes,
                        rows,
                        wire: Some(cursor),
                    });
                    cursor = bytes
                        .checked_mul(rows)
                        .and_then(|n| cursor.checked_add(n))
                        .context("FP8 staging size overflow")?;
                }
            }
            plan.segments.push(begin..cursor);
        }
        // Rotation may change the physical rank order. Validate logical
        // ownership separately without reordering any wire segment.
        overlaps.sort_unstable_by_key(|r| r.start);
        let mut next = first;
        for overlap in overlaps {
            ensure!(overlap.start == next, "gap or duplicate FP8 ownership");
            next = overlap.end;
        }
        ensure!(next == first + width, "incomplete FP8 peer ownership");
        for r in &plan.rects {
            ensure!(
                r.width > 0
                    && r.rows > 0
                    && r.pitch >= r.width
                    && (r.rows - 1)
                        .checked_mul(r.pitch)
                        .and_then(|n| n.checked_add(r.offset))
                        .and_then(|n| n.checked_add(r.width))
                        .is_some_and(|end| end <= plan.strides[r.plane]),
                "FP8 copy outside slot"
            );
        }
        Ok(plan)
    }

    pub fn staging_bytes(&self) -> usize {
        self.segments.last().map_or(0, |r| r.end)
    }

    pub fn peer_segments(&self) -> &[Range<usize>] {
        &self.segments
    }

    fn slot_planes(
        &self,
        layer: &Fp8Layer<'_>,
        slot: usize,
        staging: CuteafdDeviceBuffer,
    ) -> Result<Vec<CuteafdDeviceBuffer>> {
        ensure!(
            layer.slice == self.slice
                && layer.layer == self.slice.layer as usize
                && layer.regions.len() == self.strides.len(),
            "FP8 slot layout mismatch"
        );
        ensure!(
            staging.device_id >= 0
                && !staging.ptr.is_null()
                && staging.bytes >= self.staging_bytes(),
            "invalid FP8 staging"
        );
        let mut planes = Vec::with_capacity(self.strides.len());
        let mut slots = None;
        for (region, &stride) in layer.regions.iter().zip(&self.strides) {
            let buffer = region.as_ref().context("missing FP8 plane")?.buffer;
            ensure!(
                buffer.device_id == staging.device_id
                    && !buffer.ptr.is_null()
                    && buffer.bytes % stride == 0
                    && slot < buffer.bytes / stride
                    && *slots.get_or_insert(buffer.bytes / stride) == buffer.bytes / stride,
                "invalid FP8 slot plane"
            );
            planes.push(CuteafdDeviceBuffer {
                ptr: buffer.ptr.wrapping_byte_add(slot * stride),
                bytes: stride,
                ..buffer
            });
        }
        Ok(planes)
    }

    /// # Safety
    /// Supply disjoint, live staging and slot allocations on the stream's
    /// current GPU. Pin both until completion (also after submission failure).
    /// Unpack only into an unpublished slot after every peer segment arrives.
    pub unsafe fn enqueue(
        &self,
        library: &NativeLibrary,
        layer: &Fp8Layer<'_>,
        slot: usize,
        staging: CuteafdDeviceBuffer,
        direction: Direction,
        stream: *mut c_void,
    ) -> Result<()> {
        let planes = self.slot_planes(layer, slot, staging)?;
        // SAFETY: checked plane descriptors and caller's stream/lifetime contract.
        unsafe { self.enqueue_planes(library, &planes, staging, direction, stream) }
    }

    // SAFETY: use slot_planes for this exact staging buffer and plan before
    // submission. The same lifetime and ordering contract as enqueue applies.
    unsafe fn enqueue_planes(
        &self,
        library: &NativeLibrary,
        planes: &[CuteafdDeviceBuffer],
        staging: CuteafdDeviceBuffer,
        direction: Direction,
        stream: *mut c_void,
    ) -> Result<()> {
        for rect in &self.rects {
            let plane = planes[rect.plane];
            let local = CuteafdDeviceBuffer {
                ptr: plane.ptr.wrapping_byte_add(rect.offset),
                bytes: plane.bytes - rect.offset,
                ..plane
            };
            let Some(offset) = rect.wire else {
                if matches!(direction, Direction::Unpack) {
                    // SAFETY: the loader's padding is inside the checked slot.
                    unsafe {
                        library
                            .zero_pitched_async(local, rect.pitch, rect.width, rect.rows, stream)?;
                    }
                }
                continue;
            };
            let packed = CuteafdDeviceBuffer {
                ptr: staging.ptr.wrapping_byte_add(offset),
                bytes: rect.width * rect.rows,
                ..staging
            };
            let (dst, dp, src, sp) = match direction {
                Direction::Pack => (packed, rect.width, local, rect.pitch),
                Direction::Unpack => (local, rect.pitch, packed, rect.width),
            };
            // SAFETY: each overlap is within the loader's plane and staging
            // extents. Device, lifetime and ordering are the caller's contract.
            unsafe {
                if rect.rows == 1 || dp == rect.width && sp == rect.width {
                    library.copy_d2d_async(dst, src, packed.bytes, stream)?;
                } else {
                    library.copy_d2d_2d_async(dst, dp, src, sp, rect.width, rect.rows, stream)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "repack_tests.rs"]
mod tests;
