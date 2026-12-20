//! Common token-table H2D issue contract. Call only after host readiness and
//! destination reuse gates are satisfied; never park these copies behind waits.
use anyhow::{ensure, Result};
use super::memory::{HostAllocation, device::{Device, Event, Stream}};
use cuteafd_loader_io::{shared::token_table::UploadCursor, shared::token_table::UploadShape, shared::token_table::METADATA_SM_COPY_BYTES};
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary};
use std::ffi::c_void;
use crate::shared::memory::Tag;

pub struct CopyPlane { pub destination: CuteafdDeviceBuffer, pub offset: usize, pub bytes: usize }

/// # Safety
/// The source lease and every destination survive the upload fence; stream is
/// on their device, and the caller has observed its destination reuse gate.
pub unsafe fn enqueue(library: &NativeLibrary, source: CuteafdHostBuffer,
    planes: &[CopyPlane], stream: *mut c_void) -> Result<()> {
    for plane in planes {
        ensure!(plane.offset.checked_add(plane.bytes).is_some_and(|n| n <= source.bytes)
            && plane.bytes <= plane.destination.bytes, "token-table copy plane exceeds storage");
    }
    for plane in planes {
        if plane.bytes == 0 { continue; }
        let host = CuteafdHostBuffer { ptr: source.ptr.cast::<u8>().wrapping_add(plane.offset).cast(), bytes: plane.bytes, ..source };
        // SAFETY: validated disjoint source range and caller-owned destination;
        // the caller records a source fence even after a partial enqueue error.
        unsafe { library.copy_host_buffer_h2d_async(plane.destination, host, plane.bytes, stream)?; }
    }
    Ok(())
}

/// All available source ranges still belong to queued copies. The owner and
/// stream remain usable: the current upload did not issue a copy.
#[derive(Debug, thiserror::Error)]
#[error("retained metadata arena exceeded admitted source depth: exhaustion {count}, upload {bytes} bytes")]
pub struct UploadPressure { count: u64, bytes: usize }

/// One immutable source range per queued read, over one admitted pinned owner.
/// Each arena serves exactly one consumer stream; only completed sources wrap.
pub struct RetainedUploads<'a> {
    storage: HostAllocation<'a>,
    alias: CuteafdDeviceBuffer,
    cursor: UploadCursor,
    events: Vec<Event<'a>>,
    upload: Stream<'a>,
    previous_reader: Event<'a>,
    stream: *mut c_void,
    failed: bool,
    exhaustion_waits: u64,
}
impl<'a> RetainedUploads<'a> {
    pub fn new(device: Device<'a>, shape: UploadShape) -> Result<Self> {
        Self::new_named(device, shape, "shared/token-table-uploads")
    }

    /// The allocation tag follows the pinned owner in the placement plan.
    pub fn new_named(device: Device<'a>, shape: UploadShape, owner: &'static str) -> Result<Self> {
        let cursor = UploadCursor::new(shape)?;
        let storage = HostAllocation::new(device.library, shape.capacity_bytes()?, Tag::staging(owner))?;
        let alias = device.library.cuda_host_buffer_device_alias(storage.buffer)?;
        let events = (0..shape.ranges).map(|_| Event::new(device)).collect::<Result<Vec<_>>>()?;
        Ok(Self { storage, alias, cursor, events, upload: Stream::new_named(device, "shared/token-table-upload")?, previous_reader: Event::new(device)?,
            stream: std::ptr::null_mut(), failed: false, exhaustion_waits: 0 })
    }

    /// Existing device alias; startup records it through Census::mapped, never
    /// as a second physical backing in Inventory.
    pub fn mapped_alias(&self) -> CuteafdDeviceBuffer { self.alias }

    /// Passive inventory: the mapped address describes the pinned backing, not
    /// a second device allocation. Event handles are host diagnostics only.
    pub fn allocation_receipts(&self, inventory: &mut super::memory::receipts::Inventory<'_>, name: &str) -> Result<()> {
        inventory.pinned(name, self.storage.buffer)?;
        inventory.host(&format!("{name}.events"), &self.events)?;
        inventory.host_backing(&format!("{name}.mapped-alias"), &self.alias as *const _ as u64,
            std::mem::size_of_val(&self.alias) as u64)?;
        inventory.host_backing(&format!("{name}.previous-reader"), &self.previous_reader as *const _ as u64,
            std::mem::size_of_val(&self.previous_reader) as u64)
    }

    /// Several small tables as one source range, one device-ordered SM copy and
    /// one fence (a decode step's metadata in one launch instead of one per plane).
    /// Each plane keeps its own 16-byte aligned slot, so the bytes match
    /// [`UploadShape::append`] of the same planes. Anything the single copy cannot
    /// carry (a plane over [`METADATA_SM_COPY_BYTES`], more planes than one copy
    /// takes, or no contiguous range) uploads plane by plane.
    ///
    /// The written destination ranges must be pairwise disjoint (adjacent is
    /// fine): the single SM copy gives its regions no order, so the stream-order
    /// destination reuse [`Self::upload`] allows is refused here with an error,
    /// on every path and in every build, before any copy or fence.
    ///
    /// # Safety
    /// As [`Self::upload`], for every destination.
    pub unsafe fn upload_batch(&mut self, planes: &[(CuteafdDeviceBuffer, &[u8])], stream: *mut c_void) -> Result<()> {
        let planes: Vec<_> = planes.iter().filter(|(_, bytes)| !bytes.is_empty()).collect();
        ensure!(disjoint_destinations(&planes),
            "batched token-table upload destinations overlap; upload overlapping planes one by one");
        let aligned = |n: usize| n.div_ceil(16) * 16;
        let total: usize = planes.iter().map(|(_, bytes)| aligned(bytes.len())).sum();
        let batchable = planes.len() > 1 && planes.len() <= cuteafd_ffi::peer_exchange::SM_COPY_MAX_REGIONS
            && planes.iter().all(|(_, bytes)| bytes.len() <= METADATA_SM_COPY_BYTES);
        if !batchable {
            for (destination, bytes) in planes {
                // SAFETY: forwarded caller obligations.
                unsafe { self.upload(*destination, bytes, stream)?; }
            }
            return Ok(());
        }
        ensure!(!self.failed && !stream.is_null() && (self.stream.is_null() || self.stream == stream),
            "retained upload source is failed or changed consumer stream");
        for (destination, bytes) in &planes {
            ensure!(bytes.len() <= destination.bytes && destination.device_id == self.upload.device.id,
                "retained metadata exceeds destination admission");
        }
        self.stream = stream;
        let library = self.storage.library;
        let reserved = loop {
            match self.cursor.reserve(total) {
                Ok(Some(reserved)) => break Some(reserved),
                // Larger than the arena admits as one range: keep the per-plane schedule.
                Err(_) => break None,
                Ok(None) => {}
            }
            let Some(oldest) = self.cursor.oldest() else { break None };
            let event = &self.events[oldest];
            // SAFETY: every live source owns a successfully recorded event.
            if !event.device.run(|| unsafe { library.cuda_event_query(event.raw) })? { break None; }
            self.cursor.retire(oldest)?;
        };
        let Some((fence, range)) = reserved else {
            for (destination, bytes) in planes {
                // SAFETY: forwarded caller obligations.
                unsafe { self.upload(*destination, bytes, stream)?; }
            }
            return Ok(());
        };
        let mut regions = Vec::with_capacity(planes.len());
        let mut at = range.start;
        for (destination, bytes) in &planes {
            // SAFETY: UploadCursor proved `range` disjoint from every live GPU read;
            // each plane writes its own aligned sub-range of it.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.storage.buffer.ptr.cast::<u8>().add(at), bytes.len()); }
            regions.push((destination.ptr, self.alias.ptr.cast::<u8>().wrapping_add(at).cast_const().cast(), bytes.len() as u64));
            at += aligned(bytes.len());
        }
        // SAFETY: admitted destinations and an immutable source range until the fence.
        let copied = unsafe { library.sm_copy_regions(&regions, stream) };
        let event = &self.events[fence];
        let recorded = event.device.run(|| unsafe { library.cuda_event_record(event.raw, stream) });
        if recorded.is_err() {
            self.failed = true;
            // SAFETY: an unproved record must drain or quarantine the source.
            if unsafe { library.cuda_stream_synchronize(stream) }.is_err() {
                library.quarantine_module_after_failed_drain();
            }
        }
        copied?;
        recorded?;
        Ok(())
    }

    /// # Safety
    /// Destination and stream remain live through the queued read and every
    /// destination consumer/rewrite runs in this stream's order. Large uploads
    /// observe the previous reader before issuing copy-engine work.
    pub unsafe fn upload(&mut self, destination: CuteafdDeviceBuffer, bytes: &[u8], stream: *mut c_void) -> Result<()> {
        if bytes.is_empty() { return Ok(()); }
        ensure!(!self.failed && !stream.is_null() && (self.stream.is_null() || self.stream == stream),
            "retained upload source is failed or changed consumer stream");
        ensure!(bytes.len() <= destination.bytes && destination.device_id == self.upload.device.id,
            "retained metadata exceeds destination admission");
        self.stream = stream;
        let library = self.storage.library;
        let large = bytes.len() > METADATA_SM_COPY_BYTES;
        let copy_stream = if large { self.upload.raw } else { stream };
        if large {
            // SAFETY: previous destination readers all precede this record.
            // Observe completion before issuing copy-engine work, never park
            // the copy behind an unmet device wait.
            unsafe { library.cuda_event_record(self.previous_reader.raw, stream)?; }
            self.upload.device.run(|| unsafe { library.cuda_event_synchronize(self.previous_reader.raw) })?;
        }
        let (fence, range) = loop {
            if let Some(reserved) = self.cursor.reserve(bytes.len())? { break reserved; }
            let oldest = self.cursor.oldest().expect("live source prevents arena reuse");
            let event = &self.events[oldest];
            // SAFETY: every live source owns a successfully recorded event.
            let ready = event.device.run(|| unsafe { library.cuda_event_query(event.raw) })?;
            if !ready {
                self.exhaustion_waits += 1;
                return Err(UploadPressure { count: self.exhaustion_waits, bytes: bytes.len() }.into());
            }
            self.cursor.retire(oldest)?;
        };
        // SAFETY: UploadCursor proved this sub-range disjoint from every live
        // GPU read. Do not form a mutable slice spanning the whole allocation.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.storage.buffer.ptr.cast::<u8>().add(range.start), bytes.len()); }
        let event = &self.events[fence];
        // SAFETY: admitted destination/source, immutable until this event;
        // the source and every event survive partial enqueue/record failures.
        let copied = if large {
            let source = CuteafdHostBuffer { ptr: self.storage.buffer.ptr.cast::<u8>().wrapping_add(range.start).cast(),
                bytes: bytes.len(), ..self.storage.buffer };
            unsafe { enqueue(library, source, &[CopyPlane { destination, offset: 0, bytes: bytes.len() }], copy_stream) }
        } else {
            unsafe { library.sm_copy_regions(&[(destination.ptr,
                self.alias.ptr.cast::<u8>().wrapping_add(range.start).cast_const().cast(), bytes.len() as u64)], copy_stream) }
        };
        let recorded = event.device.run(|| unsafe { library.cuda_event_record(event.raw, copy_stream) });
        if recorded.is_err() {
            self.failed = true;
            // SAFETY: an unproved record must drain or quarantine the source.
            if unsafe { library.cuda_stream_synchronize(copy_stream) }.is_err() {
                library.quarantine_module_after_failed_drain();
            }
        }
        copied?;
        recorded?;
        if large {
            // SAFETY: the independent upload has been issued; its fence orders
            // later consumers without a copy-engine job behind their wait.
            unsafe { library.cuda_stream_wait_event(stream, event.raw)?; }
        }
        Ok(())
    }
}
/// Written ranges `[ptr, ptr + len)` never overlap on one device; touching
/// ranges are disjoint.
fn disjoint_destinations(planes: &[&(CuteafdDeviceBuffer, &[u8])]) -> bool {
    let mut ranges: Vec<_> = planes.iter()
        .map(|(destination, bytes)| (destination.device_id, destination.ptr as usize, destination.ptr as usize + bytes.len()))
        .collect();
    ranges.sort_unstable();
    ranges.windows(2).all(|pair| pair[0].0 != pair[1].0 || pair[1].1 >= pair[0].2)
}

#[cfg(test)]
mod retained_inventory_tests {
    use super::*;
    use super::super::memory::receipts::Inventory;
    use cuteafd_core::memory_layout::Category;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Lifetime, placement::planner::Location};

    #[test]
    fn batched_upload_lands_every_plane_with_one_copy_and_one_fence() -> Result<()> {
        use super::super::memory::device::Allocation;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let planes: [&[u8]; 3] = [&[1; 24], &[2; 4], &[3; 17]];
        let mut shape = UploadShape::default();
        shape.append(&planes.map(<[u8]>::len), 2)?;
        let mut owner = RetainedUploads::new(device, shape)?;
        let targets = planes.iter().map(|_| Allocation::new(device, 64, crate::shared::memory::TEST))
            .collect::<Result<Vec<_>>>()?;
        let stream = Stream::new_named(device, "test/batched-upload")?;
        for round in 0..3 {
            let before = fixture.events()?;
            let batch: Vec<_> = targets.iter().zip(planes).map(|(t, bytes)| (t.buffer, bytes)).collect();
            // SAFETY: fixture copies complete immediately into the live allocations.
            unsafe { owner.upload_batch(&batch, stream.raw)? };
            let issued = &fixture.events()?[before.len()..];
            assert_eq!((issued.matches('C').count(), issued.matches('R').count()), (1, 1), "round {round}: {issued}");
            for (target, bytes) in targets.iter().zip(planes) {
                let mut landed = vec![0; bytes.len()];
                library.copy_d2h_quiescent(&mut landed, target.buffer)?;
                assert_eq!(landed, bytes);
            }
        }
        Ok(())
    }

    #[test]
    fn batch_destinations_must_be_disjoint_but_may_touch() {
        let buffer = |device_id, ptr: usize, bytes| CuteafdDeviceBuffer { ptr: ptr as *mut c_void, bytes, device_id, flags: 0 };
        let check = |planes: &[(CuteafdDeviceBuffer, &[u8])]| disjoint_destinations(&planes.iter().collect::<Vec<_>>());
        let data = [0u8; 64];
        // Adjacent, given out of address order.
        assert!(check(&[(buffer(0, 0x1040, 64), &data[..16]), (buffer(0, 0x1000, 64), &data)]));
        // Same destination twice: the stream-order reuse a single copy cannot keep.
        assert!(!check(&[(buffer(0, 0x1000, 64), &data[..8]), (buffer(0, 0x1000, 64), &data[..8])]));
        // Partial overlap, judged on written bytes rather than capacity.
        assert!(!check(&[(buffer(0, 0x1000, 64), &data[..32]), (buffer(0, 0x1010, 64), &data[..8])]));
        assert!(check(&[(buffer(0, 0x1000, 64), &data[..16]), (buffer(0, 0x1010, 64), &data[..8])]));
        // The same address on another device is a different destination.
        assert!(check(&[(buffer(0, 0x1000, 64), &data), (buffer(1, 0x1000, 64), &data)]));
    }

    #[test]
    fn batched_upload_refuses_overlapping_destinations_without_native_work() {
        use super::super::memory::device::Allocation;
        let fixture = Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.immediate_copies(&library).unwrap();
        let device = Device { library: &library, id: 0 };
        let mut shape = UploadShape::default();
        shape.append(&[8, 8], 2).unwrap();
        let mut owner = RetainedUploads::new(device, shape).unwrap();
        let target = Allocation::new(device, 64, crate::shared::memory::TEST).unwrap();
        let stream = Stream::new_named(device, "test/overlapping-batch").unwrap();
        let before = fixture.events().unwrap();
        let batch: [(CuteafdDeviceBuffer, &[u8]); 2] = [(target.buffer, &[1; 8]), (target.buffer, &[2; 8])];
        // SAFETY: refused before any copy is issued.
        let refused = unsafe { owner.upload_batch(&batch, stream.raw) };
        assert!(refused.unwrap_err().to_string().contains("destinations overlap"));
        assert_eq!(fixture.events().unwrap(), before, "a refused batch must not copy or record");
    }

    #[test]
    fn retained_upload_receipts_match_planned_pinned_bytes_without_native_work() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let mut shape = UploadShape::default();
        shape.append(&[64*8, 64*4, 17*4], 3)?;
        let owner = RetainedUploads::new(Device { library: &library, id: 0 }, shape)?;
        let physical = [0];
        let devices = CoordinatorDevices::new(&physical)?;
        let before = fixture.events()?;
        let mut inventory = Inventory::new(devices, "fixture", Lifetime::TARGET, Category::Staging, "retained uploads");
        owner.allocation_receipts(&mut inventory, "uploads")?;
        assert_eq!(fixture.events()?, before, "passive receipts must not allocate, copy or wait");
        let pinned = inventory.receipts.iter().filter(|receipt| receipt.allocation.location == Location::PINNED)
            .collect::<Vec<_>>();
        assert_eq!(pinned.len(), 1);
        assert_eq!(pinned[0].allocation.bytes, shape.capacity_bytes()? as u64);
        assert_eq!(pinned[0].address, owner.storage.buffer.ptr as u64);
        assert!(inventory.receipts.iter().all(|receipt| receipt.allocation.location != Location::coordinator(0)),
            "mapped alias must never be charged as device memory");
        assert!(inventory.receipts.iter().any(|receipt| receipt.allocation.id == "fixture.uploads.events"));
        assert_eq!(owner.mapped_alias().bytes, owner.storage.buffer.bytes);
        let mut census = super::super::memory::receipts::Census::default();
        census.owners(inventory.receipts);
        census.mapped("fixture.uploads.mapped".into(), "fixture.uploads".into(), owner.mapped_alias(), devices)?;
        census.normalize(cuteafd_loader_placement::placement::planner::PhaseOrder::TARGET_THEN_DRAFT)?;
        assert_eq!(census.aliases[0].bytes, shape.capacity_bytes()? as u64);
        assert_eq!(census.aliases[0].backing, "fixture.uploads");
        assert_eq!(fixture.events()?, before);
        Ok(())
    }
}

impl Drop for RetainedUploads<'_> {
    fn drop(&mut self) {
        while let Some(fence) = self.cursor.oldest() {
            let event = &self.events[fence];
            // SAFETY: source ownership survives until its reader completion.
            if self.failed || event.device.run(|| unsafe {
                self.storage.library.cuda_event_synchronize(event.raw)
            }).is_err() {
                self.storage.library.quarantine_module_after_failed_drain();
                break;
            }
            let _ = self.cursor.retire(fence);
        }
    }
}
