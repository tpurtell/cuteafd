//! One native FP8 expert, in either direction. Each Spark/card overlap is a
//! packed segment of [gate, up, down] weight/scale pairs (gate omitted for
//! ungated layers). No padding crosses the wire. Both endpoints derive the
//! same segment from the checkpoint loader's logical ownership ranges.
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
                && intermediate
                    .checked_mul(spark.shape().hidden)
                    .and_then(|n| n.checked_mul(6))
                    .is_some(),
            "invalid FP8 matrix size"
        );
        let slice = slice(local, layer, layout.world, rank, layout.slicing)?;
        let first = slice.first as usize;
        let width = slice.width as usize;
        let mut blocks = vec![];
        let mut plan = Self {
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
        let mut cursor = 0;
        let mut covered = 0;
        for peer in 0..peers.world {
            let (start, len) = remote.rank_range_with(peers.world, peer, peers.slicing)?;
            let left = first.max(start);
            let right = (first + width).min(start + len);
            let begin = cursor;
            if left < right {
                covered += right - left;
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
                    cursor += bytes * rows;
                }
            }
            plan.segments.push(begin..cursor);
        }
        ensure!(covered == width, "incomplete FP8 peer ownership");
        for r in &plan.rects {
            ensure!(
                r.width > 0
                    && r.rows > 0
                    && r.pitch >= r.width
                    && r.offset + (r.rows - 1) * r.pitch + r.width <= plan.strides[r.plane],
                "FP8 copy outside slot"
            );
        }
        Ok(plan)
    }

    pub fn staging_bytes(&self) -> usize {
        self.segments.last().unwrap().end
    }

    pub fn peer_segments(&self) -> &[Range<usize>] {
        &self.segments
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
        ensure!(
            layer.slice == self.slice
                && layer.layer == self.slice.layer as usize
                && layer.regions.len() == self.strides.len(),
            "FP8 slot layout mismatch"
        );
        ensure!(
            !staging.ptr.is_null() && staging.bytes >= self.staging_bytes(),
            "short FP8 staging"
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
mod tests {
    use super::*;

    use crate::shared::{
        experts::weight_layout,
        memory::{device::Device, DeviceAllocation, TEST},
    };
    use cuteafd_loader_placement::serving_capacity::fp8_expert_regions;

    // The native lifetime fixture executes production DMA calls synchronously
    // on host memory. Compare the entire arena against the checkpoint loader,
    // changing only slot 5 to the independently loaded image of expert 7.
    fn exchange(
        device: Device<'_>,
        view: &Fp8ExpertTensors,
        layout: Layout,
        rank: usize,
        plan: &RepackPlan,
        incoming: Option<&[u8]>,
    ) -> Result<Vec<u8>> {
        let lib = device.library;
        device.run(|| {
            let regions = fp8_expert_regions(view, &[1], layout.world, rank, layout.slicing)?;
            let arena = weight_layout::arena(device, "fp8", regions)?;
            let layer =
                Fp8Layer::load_into(lib, view, 1, layout.world, rank, layout.slicing, &arena)?;
            let storage = DeviceAllocation::new(lib, plan.staging_bytes(), TEST)?;
            let staging = storage.buffer;
            let submit = |slot, buffer, direction| {
                // SAFETY: immediate fixture copies on this device, disjoint
                // live arena and staging. Invalid extents must fail preflight.
                unsafe { plan.enqueue(lib, &layer, slot, buffer, direction, std::ptr::null_mut()) }
            };
            assert!(submit(view.shape().experts, staging, Direction::Pack).is_err());
            assert!(submit(
                7,
                CuteafdDeviceBuffer {
                    bytes: staging.bytes - 1,
                    ..staging
                },
                Direction::Pack
            )
            .is_err());
            if let Some(wire) = incoming {
                let mut expected = vec![];
                for (region, &stride) in layer.planes().zip(&plan.strides) {
                    let buffer = region.unwrap();
                    let mut bytes = vec![0; buffer.bytes];
                    lib.copy_d2h_quiescent(&mut bytes, buffer)?;
                    bytes.copy_within(7 * stride..8 * stride, 5 * stride);
                    expected.push(bytes);
                    // Poison the whole target including its zero-padding.
                    lib.copy_h2d(
                        crate::shared::memory::slice_buf(buffer, 5 * stride, stride)?,
                        &vec![0xdd; stride],
                    )?;
                }
                lib.copy_h2d(staging, wire)?;
                submit(5, staging, Direction::Unpack)?;
                for (region, wanted) in layer.planes().zip(expected) {
                    let mut actual = vec![0; wanted.len()];
                    lib.copy_d2h_quiescent(&mut actual, region.unwrap())?;
                    assert!(
                        actual == wanted,
                        "rank {rank} unpack differs from mounted plane"
                    );
                }
            }
            let mut wire = vec![0xee; plan.staging_bytes()];
            lib.copy_h2d(staging, &wire)?;
            submit(
                if incoming.is_some() { 5 } else { 7 },
                staging,
                Direction::Pack,
            )?;
            lib.copy_d2h_quiescent(&mut wire, staging)?;
            Ok(wire)
        })
    }

    #[test]
    fn native_tp_dma_round_trip_matches_checkpoint_loader() -> Result<()> {
        let native = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = native.load()?;
        native.immediate_copies(&library)?;
        let device = Device {
            library: &library,
            id: 1,
        };
        let root = tempfile::tempdir()?;
        let catalog = crate::shared::memory::push_fp8::tests::fixture(
            root.path(),
            ExpertFormat::Fp8Block128,
            false,
        )?;
        let tensors = catalog.fp8().unwrap().for_layer(1)?;
        let sparks = Layout {
            world: 3,
            slicing: Slicing::Padded,
        };
        let cards = Layout {
            world: 2,
            slicing: Slicing::Blocks(128),
        };
        assert!(RepackPlan::new(&tensors, 2, sparks, cards, Endpoint::Spark(0)).is_err());
        assert!(RepackPlan::new(&tensors, 1, sparks, cards, Endpoint::Card(2)).is_err());
        let mut senders = vec![];
        for rank in 0..sparks.world {
            let plan = RepackPlan::new(&tensors, 1, sparks, cards, Endpoint::Spark(rank))?;
            let wire = exchange(device, &tensors, sparks, rank, &plan, None)?;
            senders.push((plan, wire));
        }
        assert!(senders
            .iter()
            .any(|(p, _)| p.peer_segments().iter().all(|s| !s.is_empty())));
        let mut returns: Vec<_> = senders.iter().map(|(_, w)| vec![0xef; w.len()]).collect();
        for rank in 0..cards.world {
            let plan = RepackPlan::new(&tensors, 1, sparks, cards, Endpoint::Card(rank))?;
            let mut wire = vec![0xcd; plan.staging_bytes()];
            for (peer, (spark, data)) in senders.iter().enumerate() {
                wire[plan.segments[peer].clone()]
                    .copy_from_slice(&data[spark.segments[rank].clone()]);
            }
            let wire = exchange(
                device,
                &tensors.for_coordinator(),
                cards,
                rank,
                &plan,
                Some(&wire),
            )?;
            for (peer, (spark, _)) in senders.iter().enumerate() {
                returns[peer][spark.segments[rank].clone()]
                    .copy_from_slice(&wire[plan.segments[peer].clone()]);
            }
        }
        for (rank, (plan, _)) in senders.iter().enumerate() {
            let packed = exchange(device, &tensors, sparks, rank, plan, Some(&returns[rank]))?;
            assert!(packed == senders[rank].1);
        }
        Ok(())
    }
}
