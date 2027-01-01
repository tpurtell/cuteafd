//! Native block-FP8 paging. MoePrep groups by the supplied IDs on every
//! decode and prefill route. Its active and tile indices address *both* the
//! E4M3 matrix and its FP32 block scales. Keep the installed logical expert
//! count for scratch and emit only physical IDs in the compact prefix.
use super::{reply_capacity, Fp8MoeInfo, Fp8MoeModule, Fp8MoeWeights};
use crate::{
    expert_slots::{ExpertSlotMapper, SlotRoutes},
    CuteafdDeviceBuffer as Buffer,
};
use anyhow::{ensure, Context, Result};
use std::ffi::c_void;

/// The installed program form. Core-only launches leave replies in scratch.
#[derive(Clone, Copy, Debug)]
pub enum IndexedFp8Form {
    Contiguous,
    Explicit(usize),
    Segments,
    Core,
    SegmentsCore,
}

#[derive(Clone, Copy, Debug)]
pub struct IndexedFp8Batch {
    pub routes: SlotRoutes,
    /// [W1,S1,W3,S3,W2,S2], same physical slot order in all planes.
    /// E4M3 weight planes require 16-byte alignment. FP32 block scales need
    /// 4-byte alignment, matching the b12x FP8 scale operands.
    /// For ungated activation leave W1 and S1 empty.
    pub planes: [Buffer; 6],
    /// Row data (or a device row pointer table for segments).
    pub input: Buffer,
    pub routing: Buffer,
    /// BF16 result, compressed reply destination for Core, or a device row
    /// pointer table for either segmented form. The reply epilogue checks
    /// the compressed extent against its selected wire dtype.
    pub output: Buffer,
    pub scratch: Buffer,
}

impl IndexedFp8Batch {
    fn validate(
        &self,
        info: &Fp8MoeInfo,
        rows: usize,
        segmented: bool,
        core: bool,
        scratch: usize,
    ) -> Result<()> {
        ensure!(
            info.weights == Fp8MoeWeights::Fp8 && info.hidden % 128 == 0 && info.slice % 128 == 0,
            "indexed FP8 needs native block128 planes"
        );
        self.routes.validate(rows, info.topk, info.experts)?;
        let slots = self.routes.slots;
        let matrix = info
            .hidden
            .checked_mul(info.slice)
            .and_then(|n| n.checked_mul(slots))
            .context("indexed FP8 plane overflow")?;
        let scales = matrix / (128 * 128) * 4;
        let gate = if info.activation.projection_count() == 2 {
            0
        } else {
            matrix
        };
        let input = if segmented { 8 } else { info.input_row_bytes() };
        // Core omits MoeCombine entirely: the caller's compressed reply
        // buffer is only passed through the package ABI. Check its entire
        // declared span for overlap, without assuming a BF16 row stride.
        let (output_bytes, output_alignment) = if segmented {
            (rows * 8, 8)
        } else if core {
            ensure!(self.output.bytes > 0, "empty indexed FP8 reply buffer");
            (self.output.bytes, 4)
        } else {
            (
                info.hidden
                    .checked_mul(2 * rows)
                    .context("output overflow")?,
                16,
            )
        };
        let [w1, s1, w3, s3, w2, s2] = self.planes;
        let mut written = [(0usize, 0usize); 4];
        for (index, (buf, bytes, align)) in [
            (self.routes.physical, rows * info.topk * 4, 4),
            (self.routes.error, 4, 4),
            (self.scratch, scratch.max(256), 256),
            (self.output, output_bytes, output_alignment),
            (
                self.input,
                input.checked_mul(rows).context("input overflow")?,
                if segmented { 8 } else { info.input_row_align() },
            ),
            (self.routing, rows * info.topk * 4, 4),
            (self.routes.logical, rows * info.topk * 4, 4),
            (self.routes.map, info.experts * 4, 4),
            (w1, gate, 16),
            (s1, if gate == 0 { 0 } else { scales }, 4),
            (w3, matrix, 16),
            (s3, scales, 4),
            (w2, matrix, 16),
            (s2, scales, 4),
        ]
        .into_iter()
        .enumerate()
        {
            if bytes == 0 {
                ensure!(
                    buf.ptr.is_null() && buf.bytes == 0,
                    "unexpected ungated FP8 plane"
                );
                continue;
            }
            let start = buf.ptr as usize;
            let end = start
                .checked_add(bytes)
                .context("indexed FP8 address overflow")?;
            ensure!(
                buf.device_id == self.routes.logical.device_id
                    && start != 0
                    && start % align == 0
                    && buf.bytes >= bytes,
                "invalid indexed FP8 operand {index}, requires {bytes} bytes"
            );
            ensure!(
                written.iter().all(|&(lo, hi)| end <= lo || start >= hi),
                "indexed FP8 operand {index} overlaps a writable view"
            );
            if index < written.len() {
                written[index] = (start, end);
            }
        }
        Ok(())
    }
}

impl Fp8MoeModule {
    /// Map logical routes and enqueue the ordinary b12x program on the same
    /// stream. No new package variant, host readback or per-call allocation.
    ///
    /// # Safety
    /// Follow the device, ordering and epoch requirements of
    /// [`ExpertSlotMapper::enqueue`]. Plane contents and slot ownership must
    /// match that map. Keep all operands and both libraries alive through
    /// completion, including on error and graph replay. For segments, all
    /// addressed rows must meet [`Self::launch_segments`]'s contract and
    /// be disjoint from writes. Consume core replies before scratch reuse.
    /// Do not publish results until checking the sticky device error.
    pub unsafe fn launch_indexed(
        &self,
        mapper: &ExpertSlotMapper<'_>,
        batch: IndexedFp8Batch,
        form: IndexedFp8Form,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        use IndexedFp8Form::*;
        let segmented = matches!(form, Segments | SegmentsCore);
        let capacity = match form {
            Explicit(n) => {
                self.info.validate_launch_capacity(n, rows)?;
                n
            }
            _ => reply_capacity(&self.info, &self.segments, self.prefill, rows, segmented)?,
        };
        ensure!(
            rows > 0 && rows <= capacity,
            "invalid indexed FP8 row count"
        );
        let scratch = if segmented {
            self.segment_scratch_bytes(rows.try_into()?)?
        } else {
            self.scratch_bytes(capacity)?
        };
        let core = matches!(form, Core | SegmentsCore);
        batch.validate(&self.info, rows, segmented, core, scratch)?;
        if core {
            // Validate the selected package has a core-only program and a
            // usable pair-position / route plane before writing any routes.
            self.reply_sources(batch.scratch, rows, segmented)?;
        }
        let [w1, s1, w3, s3, w2, s2] = batch.planes.map(|p| p.ptr);
        let pointers = [
            batch.input.ptr,
            batch.routes.physical.ptr,
            batch.routing.ptr,
            w1,
            s1,
            w3,
            s3,
            w2,
            s2,
            batch.output.ptr,
            batch.scratch.ptr,
        ];
        // SAFETY: all extents were validated before the first submission.
        // Caller owns streams, epoch, operands and any indirectly addressed rows.
        unsafe {
            mapper.enqueue(
                batch.routes,
                rows,
                self.info.topk,
                self.info.experts,
                stream,
            )?;
            match form {
                Contiguous | Explicit(_) => self.launch_capacity(&pointers, capacity, rows, stream),
                Segments => self.launch_segments(&pointers, rows, stream),
                Core | SegmentsCore => self.launch_core(&pointers, rows, segmented, stream),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_fp8_bounds_before_launch() {
        // Metadata and disjoint descriptor ranges only. No host pointer is dereferenced.
        let mut info = Fp8MoeInfo::from_words([
            0x01010107,
            2560,
            256,
            512,
            10,
            640,
            2,
            1,
            0,
            2,
            16,
            256,
            0,
            0,
            0,
            0,
            0,
            0,
            1.0f32.to_bits(),
            0,
        ])
        .unwrap();
        let mut address = 4096usize;
        let mut view = |bytes: usize| {
            let ptr = address as *mut c_void;
            address += bytes.next_multiple_of(4096);
            Buffer {
                ptr,
                bytes,
                device_id: 1,
                flags: 0,
            }
        };
        let rows = 16;
        let slots = 11;
        let routes = rows * info.topk * 4;
        let slab = slots * info.hidden * info.slice;
        let batch = IndexedFp8Batch {
            routes: SlotRoutes {
                logical: view(routes),
                map: view(info.experts * 4),
                physical: view(routes),
                error: view(4),
                slots,
            },
            planes: std::array::from_fn(|i| view(if i % 2 == 0 { slab } else { slab / 4096 })),
            input: view(rows * info.hidden * 2),
            routing: view(routes),
            output: view(rows * info.hidden * 2),
            scratch: view(8192),
        };
        let valid = |b: IndexedFp8Batch| b.validate(&info, rows, false, false, 8192).is_ok();
        assert!(valid(batch));
        let mut compressed = batch;
        compressed.output.ptr = compressed.output.ptr.wrapping_byte_add(4);
        compressed.planes[1].ptr = compressed.planes[1].ptr.wrapping_byte_add(4);
        for stride in [
            info.wire_row_bytes(),
            cuteafd_core::nvfp4_wire_row_bytes(info.hidden),
        ] {
            compressed.output.bytes = rows * stride;
            assert!(!valid(compressed));
            compressed.validate(&info, rows, false, true, 8192).unwrap();
        }
        for invalid in [
            Buffer::default(),
            Buffer {
                bytes: 0,
                ..compressed.output
            },
            Buffer {
                device_id: 0,
                ..compressed.output
            },
            Buffer {
                ptr: compressed.output.ptr.wrapping_byte_add(2),
                ..compressed.output
            },
            compressed.scratch,
            compressed.routes.error,
            compressed.routes.physical,
        ] {
            compressed.output = invalid;
            assert!(compressed.validate(&info, rows, false, true, 8192).is_err());
        }
        for i in 0..6 {
            let mut short = batch;
            short.planes[i].bytes -= 1;
            assert!(!valid(short));
        }
        let mut bad = batch;
        bad.routes.physical = bad.routing;
        assert!(!valid(bad));
        bad = batch;
        bad.routes.logical.device_id = 0;
        assert!(!valid(bad));
        bad = batch;
        bad.routes.slots = 0;
        assert!(!valid(bad));
        bad = batch;
        bad.routes.map.bytes -= 4;
        assert!(!valid(bad));
        bad = batch;
        bad.routes.error = bad.scratch;
        assert!(!valid(bad));
        bad = batch;
        bad.planes[5].ptr = (usize::MAX - 15) as *mut c_void;
        assert!(!valid(bad));
        assert!(batch.validate(&info, rows, false, false, 8193).is_err());
        info.activation = super::super::Fp8MoeActivation::Relu2;
        assert!(batch.validate(&info, rows, false, false, 8192).is_err());
        let mut ungated = batch;
        ungated.planes[..2].fill(Buffer::default());
        ungated.input.bytes = rows * 8;
        ungated.output.bytes = rows * 8;
        assert!(ungated.validate(&info, rows, true, false, 8192).is_ok());
        assert!(ungated.validate(&info, rows, false, false, 8192).is_err());
        info.weights = Fp8MoeWeights::Mxfp4;
        assert!(ungated.validate(&info, rows, true, false, 8192).is_err());
    }
}
