//! Per-sequence tails of a compact four-token index cache: GLM Flash's DSA index and Qwen4's block index.
//!
//! The paged cache keeps one pooled key per completed block. The rows of the block a sequence leaves
//! open live in its tail, `[layers, slots, index_tail_bytes(row_bytes)]`: an i32 row count, 12 zero
//! bytes and up to three index rows, zero past the count. A speculative step leaves the tails alone and
//! records its rows, `[layers, recorded rows, row_bytes]`; the family's commit program then rebuilds the
//! tails from the accepted ones. A tail moves with its sequence's other per-slot state: zeroed,
//! snapshotted and restored with it.
use crate::shared::memory::{device::Allocation, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use std::{ffi::c_void, rc::Rc};

/// Extents of one owner's tail and record pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexTailLayout {
    pub layers: usize,
    pub slots: usize,
    /// Bytes of one token's index row.
    pub row_bytes: usize,
}

impl IndexTailLayout {
    pub const fn tail_bytes(&self) -> usize {
        cuteafd_loader_placement::serving_capacity::index_tail_bytes(self.row_bytes as u64) as usize
    }

    /// (tail, record) pool bytes for speculative steps of up to `rows` rows; None without a layer.
    pub fn pool_bytes(&self, rows: usize) -> Option<(usize, usize)> {
        (self.layers > 0).then(|| (self.layers * self.slots * self.tail_bytes(), self.layers * rows * self.row_bytes))
    }

    /// Layer `ordinal`'s tails, `[slots, tail_bytes]`.
    pub fn layer(&self, tails: CuteafdDeviceBuffer, ordinal: usize) -> Result<CuteafdDeviceBuffer> {
        crate::shared::prefix::view(tails, ordinal * self.slots * self.tail_bytes(), self.slots * self.tail_bytes())
    }

    /// `slot`'s tail in layer `ordinal`.
    pub fn slot(&self, tails: CuteafdDeviceBuffer, ordinal: usize, slot: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!(ordinal < self.layers && slot < self.slots, "index tail {ordinal}/{slot} out of range");
        crate::shared::prefix::view(tails, (ordinal * self.slots + slot) * self.tail_bytes(), self.tail_bytes())
    }

    /// Layer `ordinal`'s record in a pool packed at `rows` rows per layer.
    pub fn record(&self, records: CuteafdDeviceBuffer, ordinal: usize, rows: usize) -> Result<CuteafdDeviceBuffer> {
        crate::shared::prefix::view(records, ordinal * rows * self.row_bytes, rows * self.row_bytes)
    }
}

/// One owner's tails, with the speculative records of its layers when it has any.
pub struct IndexTails<'a> {
    pub layout: IndexTailLayout,
    pub tails: Rc<Allocation<'a>>,
    records: Option<Rc<Allocation<'a>>>,
    record_rows: usize,
}

impl<'a> IndexTails<'a> {
    /// Zeroed pools on the current device; `record_rows` 0 allocates no record. None without a layer.
    pub fn new(library: &'a NativeLibrary, layout: IndexTailLayout, record_rows: usize, tails: Tag, records: Tag)
        -> Result<Option<Self>> {
        let Some((tail_bytes, record_bytes)) = layout.pool_bytes(record_rows) else { return Ok(None) };
        let zeroed = |bytes: usize, tag: Tag| -> Result<Rc<Allocation<'a>>> {
            let device = crate::shared::memory::device::Device { library, id: library.cuda_get_device()? };
            let allocation = Rc::new(Allocation::new(device, bytes.max(256), tag)?);
            library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?;
            Ok(allocation)
        };
        Ok(Some(Self { layout, tails: zeroed(tail_bytes, tails)?,
            records: (record_rows > 0).then(|| zeroed(record_bytes, records)).transpose()?, record_rows }))
    }

    /// The (tails, record) operands of layer `ordinal`'s writer. Without records the second is null:
    /// the writers only touch it in speculative steps, which this refuses.
    pub fn operands(&self, ordinal: usize, spec: bool) -> Result<[*mut c_void; 2]> {
        ensure!(ordinal < self.layout.layers, "index tail layer {ordinal} out of range");
        ensure!(!spec || self.records.is_some(), "a speculative step needs index records");
        let record = match &self.records {
            Some(records) => self.layout.record(records.buffer, ordinal, self.record_rows)?.ptr,
            None => std::ptr::null_mut(),
        };
        Ok([self.layout.layer(self.tails.buffer, ordinal)?.ptr, record])
    }

    /// The whole (tails, records) pools a commit program reads.
    pub fn pools(&self) -> Result<[*mut c_void; 2]> {
        Ok([self.tails.buffer.ptr, self.records.as_ref().context("index tails without records")?.buffer.ptr])
    }

    pub fn slot_region(&self, ordinal: usize, slot: usize) -> CuteafdDeviceBuffer {
        self.layout.slot(self.tails.buffer, ordinal, slot).expect("admitted index tail")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_families_rows_tile_their_pools() -> Result<()> {
        // GLM Flash: key | gate rows of 512 B; Qwen4: raw keys of 256 B.
        for (row_bytes, tail) in [(512, 1552), (256, 784)] {
            let layout = IndexTailLayout { layers: 3, slots: 5, row_bytes };
            assert_eq!(layout.tail_bytes(), tail);
            let (tails, records) = layout.pool_bytes(64).unwrap();
            assert_eq!((tails, records), (15 * tail, 3 * 64 * row_bytes));
            let pool = |bytes| CuteafdDeviceBuffer { ptr: 4096 as *mut c_void, bytes, device_id: 1, ..Default::default() };
            let mut next = 4096;
            for ordinal in 0..3 {
                let layer = layout.layer(pool(tails), ordinal)?;
                assert_eq!((layer.ptr as usize, layer.bytes), (next, 5 * tail));
                for slot in 0..5 {
                    let region = layout.slot(pool(tails), ordinal, slot)?;
                    assert_eq!((region.ptr as usize, region.bytes, region.device_id), (next, tail, 1));
                    next += tail;
                }
                let record = layout.record(pool(records), ordinal, 64)?;
                assert_eq!((record.ptr as usize, record.bytes), (4096 + ordinal * 64 * row_bytes, 64 * row_bytes));
            }
            assert!(layout.layer(pool(tails), 3).is_err());
            assert!(layout.slot(pool(tails), 0, 5).is_err(), "never the next layer's tail");
            assert!(layout.record(pool(records), 1, 128).is_err());
            assert_eq!(IndexTailLayout { layers: 0, ..layout }.pool_bytes(64), None);
        }
        Ok(())
    }
}
