//! Native W4A4 TP redistribution for one resident expert. Source order is
//! global intermediate order. Reverse the TP layouts for writeback. Both
//! directions preserve packed E2M1 and F8_128x4 K16 scales byte for byte.
//!
//! Only unpadded fused FC1 [up; gate] arenas with kernel_intermediate ==
//! logical_intermediate are supported. Excludes layer/nvfp4.rs padded
//! widths (e.g. 576 -> 640) and fp8.rs separate linear-scale planes.
use crate::shared::memory::device::Device;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::placement::shared_helpers::v41_resident_planes;
use std::ffi::c_void;
use std::ops::Range;

pub mod executor;

/// Single-expert slices in layer/nvfp4.rs arena order: FC1 payload/scales,
/// FC2 payload/scales, two alphas, two input scales.
pub type Nvfp4Planes = [CuteafdDeviceBuffer; 8];

struct PlaneCopy {
    rank: usize,
    plane: usize,
    src: usize,
    dst: usize,
    src_pitch: usize,
    dst_pitch: usize,
    bytes: usize,
    rows: usize,
}

/// Reusable geometry for one destination rank, independent of expert IDs.
pub struct Nvfp4RepackPlan {
    sources: Vec<[usize; 8]>,
    destination: [usize; 8],
    copies: Vec<PlaneCopy>,
}

pub(in crate::shared::experts) fn sizes(hidden: usize, width: usize) -> Result<[usize; 8]> {
    ensure!(width % 64 == 0, "NVFP4 split crosses a K64 scale atom");
    let [a, b, c, d] = v41_resident_planes(hidden as u64, width as u64, true)?;
    Ok([
        a.try_into()?,
        b.try_into()?,
        c.try_into()?,
        d.try_into()?,
        4,
        4,
        4,
        4,
    ])
}

impl Nvfp4RepackPlan {
    /// Widths are logical (unpadded) intermediate widths. The destination
    /// range is in global columns and may span unequal source shards.
    pub fn new(hidden: usize, widths: &[usize], target: Range<usize>) -> Result<Self> {
        ensure!(
            target.start < target.end && target.start % 64 == 0,
            "invalid NVFP4 rank range"
        );
        let n = target.len();
        let destination = sizes(hidden, n)?;
        let mut sources = Vec::new();
        let mut copies = Vec::new();
        let mut base = 0usize;
        for (rank, &width) in widths.iter().enumerate() {
            sources.push(sizes(hidden, width)?);
            let end = base.checked_add(width).context("NVFP4 TP width overflow")?;
            let lo = base.max(target.start);
            let hi = end.min(target.end);
            if lo < hi {
                let (s, d, count) = (lo - base, lo - target.start, hi - lo);
                let mut emit = |plane, src, dst, src_pitch, dst_pitch, bytes, rows| {
                    // A complete FC2 shard has no stride gaps on either side.
                    let (bytes, rows) = if bytes == src_pitch && bytes == dst_pitch {
                        (bytes * rows, 1)
                    } else {
                        (bytes, rows)
                    };
                    copies.push(PlaneCopy {
                        rank,
                        plane,
                        src,
                        dst,
                        src_pitch,
                        dst_pitch,
                        bytes,
                        rows,
                    });
                };
                for half in 0..2 {
                    let (a, b) = (s + half * width, d + half * n);
                    let bytes = count * (hidden / 2);
                    emit(
                        0,
                        a * (hidden / 2),
                        b * (hidden / 2),
                        bytes,
                        bytes,
                        bytes,
                        1,
                    );
                    // Swizzle inside a 128-row group: each 16-byte word
                    // interleaves four 32-row stripes. Aligned groups are
                    // contiguous. Half groups select 8 bytes per word.
                    let cols = hidden / 16;
                    let offset = |r: usize| (r / 128) * 128 * cols + (r % 128) / 32 * 4;
                    let mut i = 0;
                    while i < count {
                        if (a + i) % 128 == 0 && (b + i) % 128 == 0 && count - i >= 128 {
                            let run = (count - i) / 128 * 128;
                            let size = run * cols;
                            emit(1, offset(a + i), offset(b + i), size, size, size, 1);
                            i += run;
                        } else {
                            emit(1, offset(a + i), offset(b + i), 16, 16, 8, cols * 8);
                            i += 64;
                        }
                    }
                }
                emit(2, s / 2, d / 2, width / 2, n / 2, count / 2, hidden);
                // One 512-byte scale atom per 128 hidden rows and K64.
                emit(
                    3,
                    s / 64 * 512,
                    d / 64 * 512,
                    width / 64 * 512,
                    n / 64 * 512,
                    count / 64 * 512,
                    hidden / 128,
                );
                // Calibration is replicated over TP. Exactly one source
                // writes each destination's four FP32 words.
                if d == 0 {
                    for plane in 4..8 {
                        emit(plane, 0, 0, 4, 4, 4, 1);
                    }
                }
            }
            base = end;
        }
        ensure!(
            target.end <= base,
            "NVFP4 destination exceeds source coverage"
        );
        Ok(Self {
            sources,
            destination,
            copies,
        })
    }

    /// Enqueue local GPU copies after RDMA visibility. Non-overlapping
    /// source ranks must retain their position but may be None.
    ///
    /// # Safety
    /// The stream must belong to the destination device. All accepted
    /// slices must be live on that device and pinned until drain, including
    /// after a partial enqueue error. Sources must remain immutable.
    /// Sources must represent the same expert with replicated calibration.
    pub unsafe fn enqueue(
        &self,
        library: &NativeLibrary,
        sources: &[Option<Nvfp4Planes>],
        destination: Nvfp4Planes,
        stream: *mut c_void,
    ) -> Result<()> {
        self.validate(sources, destination)?;
        // SAFETY: preflight succeeded and caller owns the device buffers and stream.
        unsafe { self.launch(library, sources, destination, stream) }
    }

    fn validate(
        &self,
        sources: &[Option<Nvfp4Planes>],
        destination: Nvfp4Planes,
    ) -> Result<()> {
        let device = destination[0].device_id;
        ensure!(device >= 0, "invalid NVFP4 destination device");
        ensure!(
            sources.len() == self.sources.len(),
            "wrong NVFP4 source rank count"
        );
        let extent = |p: &CuteafdDeviceBuffer, bytes: usize| -> Result<Range<usize>> {
            ensure!(
                !p.ptr.is_null() && p.bytes == bytes && p.device_id == device,
                "invalid NVFP4 plane"
            );
            let start = p.ptr as usize;
            Ok(start..start.checked_add(bytes).context("NVFP4 pointer overflow")?)
        };
        let mut writes: [Range<usize>; 8] = std::array::from_fn(|_| 0..0);
        let disjoint = |a: &Range<usize>, b: &Range<usize>| a.end <= b.start || b.end <= a.start;
        for (i, p) in destination.iter().enumerate() {
            let range = extent(p, self.destination[i])?;
            ensure!(
                writes[..i].iter().all(|w| disjoint(w, &range)),
                "overlapping NVFP4 destinations"
            );
            writes[i] = range;
        }
        for group in self.copies.chunk_by(|a, b| a.rank == b.rank) {
            let rank = group[0].rank;
            let planes = sources[rank]
                .as_ref()
                .context("missing NVFP4 source rank")?;
            for (p, n) in planes.iter().zip(self.sources[rank]) {
                let range = extent(p, n)?;
                ensure!(
                    writes.iter().all(|w| disjoint(w, &range)),
                    "NVFP4 source aliases destination"
                );
            }
        }
        Ok(())
    }

    // SAFETY: validate these exact descriptors before submission and follow enqueue's contract.
    unsafe fn launch(
        &self,
        library: &NativeLibrary,
        sources: &[Option<Nvfp4Planes>],
        destination: Nvfp4Planes,
        stream: *mut c_void,
    ) -> Result<()> {
        let device = destination[0].device_id;
        let tail = |p: CuteafdDeviceBuffer, off| CuteafdDeviceBuffer {
            ptr: p.ptr.wrapping_byte_add(off),
            bytes: p.bytes - off,
            ..p
        };
        Device {
            library,
            id: device,
        }
        .run(|| {
            for c in &self.copies {
                let src = tail(sources[c.rank].as_ref().unwrap()[c.plane], c.src);
                let dst = tail(destination[c.plane], c.dst);
                // SAFETY: checked slices and TP intersections above, caller
                // guarantees allocation lifetime and stream ordering.
                unsafe {
                    if c.rows == 1 {
                        library.copy_d2d_async(dst, src, c.bytes, stream)?;
                    } else {
                        library.copy_d2d_2d_async(
                            dst,
                            c.dst_pitch,
                            src,
                            c.src_pitch,
                            c.bytes,
                            c.rows,
                            stream,
                        )?;
                    }
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
#[path = "nvfp4_repack_tests.rs"]
mod tests;
