//! The CUDA copy engine behind every family's host snapshot tier: two logical
//! queues (store, restore) with one physical stream pair per registered device.
//! Registered allocations route each copy to its owning GPU; the engine keeps
//! those owners alive until its queues drain.
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::memory_ledger::{self, MeasuredOwner, Space};
use cuteafd_ffi::{CopyMechanism, CudaRuntime, CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary};
pub use cuteafd_hostcache::copy::Stream;
use cuteafd_hostcache::copy::{CopyEngine, DeviceRange, Event};
use cuteafd_hostcache::pool::{HostChunk, HostRange, PinnedMemory};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::time::{Duration, Instant};
use crate::shared::memory::Tag;

mod regions;
mod staged;
pub use staged::StagedChunks;
pub(super) use regions::Regions;
use crate::shared::memory::device::{Allocation, Device};
use std::rc::Rc;

pub fn range(buffer: CuteafdDeviceBuffer) -> DeviceRange {
    DeviceRange {
        addr: buffer.ptr as u64,
        bytes: buffer.bytes,
    }
}

/// One device-owned copy stream and its pending completion events.
struct StreamState<'a> {
    device: Device<'a>,
    raw: *mut c_void,
    pending: VecDeque<(u64, *mut c_void)>,
}
impl<'a> StreamState<'a> {
    fn new(device: Device<'a>) -> Result<Self> {
        device.run(|| {
            let raw = device.library.cuda_stream_create()?;
            Ok(Self { device, raw, pending: VecDeque::new() })
        })
    }
    fn synchronize(&self) -> Result<()> {
        self.device.run(|| {
            // SAFETY: this state owns the stream on the selected device.
            unsafe { self.device.library.cuda_stream_synchronize(self.raw) }
        })
    }
    fn completed(&mut self, id: u64) -> Result<bool> {
        let Some(&(_, event)) = self.pending.iter().find(|&&(pending, _)| pending == id) else {
            return Ok(true);
        };
        let _device = self.device.enter()?;
        let library = self.device.library;
        // SAFETY: the event belongs to this live state and its device is current.
        if !unsafe { library.cuda_event_query(event)? } { return Ok(false); }
        while let Some(&(pending, event)) = self.pending.front() {
            // SAFETY: events on this stream complete in FIFO order, so every
            // pending event up through `id` has completed.
            unsafe { library.cuda_event_destroy(event)?; }
            self.pending.pop_front();
            if pending == id { break; }
        }
        Ok(true)
    }
}
impl Drop for StreamState<'_> {
    fn drop(&mut self) {
        let result = self.device.run(|| -> Result<()> {
            // SAFETY: the state owns this stream and its events. Drain before
            // destroying them; stream destruction alone is asynchronous.
            unsafe {
                self.device.library.cuda_stream_synchronize(self.raw)?;
                for &(_, event) in &self.pending { self.device.library.cuda_event_destroy(event)?; }
                self.device.library.cuda_stream_destroy(self.raw)?;
            }
            Ok(())
        });
        if let Err(error) = result { tracing::error!(%error, "destroying host-cache copy stream"); }
    }
}

/// An aggregate native owner whose registered buffers must survive queued host DMA.
pub trait SnapshotOwner {
    fn snapshot_buffers(&self) -> Result<Vec<CuteafdDeviceBuffer>>;
}

/// Device bytes a mapped host pool reserved, sampled around its chunk loop.
struct HostMapping {
    /// Free bytes per registered GPU before the first chunk was mapped.
    before: Vec<(i32, usize)>,
    /// Measured owner published once every chunk succeeded.
    owner: Option<MeasuredOwner>,
}

/// Live local queues staged before device admission. Registration consumes
/// the queues only when their devices exactly cover the final snapshot owners.
pub struct StagedCopyStreams<'a> {
    library: &'a NativeLibrary,
    queues: Vec<[StreamState<'a>; 2]>,
}

impl<'a> StagedCopyStreams<'a> {
    /// Exercise the actual queues before sampling, including first submission.
    pub fn new(library: &'a NativeLibrary, devices: &[i32]) -> Result<Self> {
        let streams = Self::open(library, devices)?;
        for stream in streams.queues.iter().flatten() {
            stream.device.run(|| {
                let event = crate::shared::memory::device::Event::new(stream.device)?;
                // SAFETY: the staging owner holds this empty stream and the local event on the same device.
                unsafe { library.cuda_event_record(event.raw, stream.raw)?; }
                stream.synchronize()
            })?;
        }
        Ok(streams)
    }

    fn open(library: &'a NativeLibrary, devices: &[i32]) -> Result<Self> {
        ensure!(!devices.is_empty() && devices.windows(2).all(|w| w[0] < w[1]),
            "staged copy streams need sorted unique devices");
        let mut queues = Vec::with_capacity(devices.len());
        for &id in devices {
            let device = Device { library, id };
            queues.push([StreamState::new(device)?, StreamState::new(device)?]);
        }
        Ok(Self { library, queues })
    }

    pub fn register(self, owners: Vec<Rc<Allocation<'a>>>) -> Result<CudaCopyEngine<'a>> {
        ensure!(owners.iter().all(|owner| std::ptr::eq(owner.device.library, self.library)),
            "snapshot allocations belong to a different native library");
        let buffers: Vec<_> = owners.iter().map(|owner| owner.buffer).collect();
        let regions = Regions::new(&buffers)?;
        ensure!(self.queues.iter().map(|rank| rank[0].device.id).eq(regions.devices.iter().copied()),
            "staged copy streams and snapshot devices differ");
        let mut engine = CudaCopyEngine::from_streams(self, buffers[0], Some(regions));
        engine.owners = owners;
        Ok(engine)
    }
}

pub struct CudaCopyEngine<'a> {
    library: &'a NativeLibrary,
    template: CuteafdDeviceBuffer,
    regions: Option<Regions>,
    chunks: Vec<Option<CuteafdHostBuffer>>,
    /// Two logical queues, with one physical queue per registered device.
    streams: Vec<[StreamState<'a>; 2]>,
    mapping: Option<HostMapping>,
    staged: Option<StagedChunks>,
    staged_device: Option<Device<'a>>,
    next_event: u64,
    started: Instant,
    runtime: Option<CudaRuntime>,
    submissions: u64,
    batch_dsts: Vec<*mut c_void>,
    batch_srcs: Vec<*const c_void>,
    batch_sizes: Vec<usize>,
    ordered: Vec<(HostRange, DeviceRange)>,
    routed: Vec<(usize, HostRange, CuteafdDeviceBuffer)>,
    /// Registered allocation owners outlive every stream and pinned chunk.
    /// A failed drain deliberately retains these references through shutdown.
    owners: Vec<Rc<Allocation<'a>>>,
    retained: Vec<Rc<dyn SnapshotOwner + 'a>>,
    /// Admitted `HOST_CACHE_BYTES` quota handed to `#1521` `CudaPrefixHostVault` when
    /// `KV_TIER=host-ddr5` disables the v10 non-exclusive `SlabPool` (`None` when `KV_TIER=off`).
    exclusive_vault_quota_bytes: Option<u64>,
    /// True only once a `#1521` `CudaPrefixHostVault` has actually been constructed and attached
    /// against this engine (`false` before `build_shared_kv_tier_runtime` succeeds).
    vault_attached: bool,
}

impl<'a> CudaCopyEngine<'a> {
    pub fn exclusive_vault_quota_bytes(&self) -> Option<u64> {
        self.exclusive_vault_quota_bytes
    }

    pub fn set_exclusive_vault_quota_bytes(&mut self, bytes: u64) -> Result<()> {
        anyhow::ensure!(
            bytes > 0,
            "exclusive KV-tier vault quota must be positive (got 0)"
        );
        anyhow::ensure!(
            self.exclusive_vault_quota_bytes.is_none(),
            "exclusive KV-tier vault quota already admitted"
        );
        self.exclusive_vault_quota_bytes = Some(bytes);
        Ok(())
    }

    pub fn is_vault_attached(&self) -> bool {
        self.vault_attached
    }

    pub fn mark_vault_attached(&mut self) -> Result<()> {
        anyhow::ensure!(
            self.exclusive_vault_quota_bytes.is_some(),
            "cannot attach exclusive KV-tier vault without admitted quota"
        );
        anyhow::ensure!(
            !self.vault_attached,
            "exclusive KV-tier vault is already attached to this CudaCopyEngine"
        );
        self.vault_attached = true;
        Ok(())
    }

    /// Returns the unique owning CUDA `device_id` for registered `range`, failing closed if
    /// unregistered or crossing GPU ownership.
    pub fn device_id_for_range(&self, range: DeviceRange) -> Result<i32> {
        match &self.regions {
            Some(regions) => regions.single_device(range),
            None => Ok(self.template.device_id),
        }
    }

    /// Registrations and retained references borrow named device owners; do not charge them twice.
    pub fn allocation_receipts(&self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>, name: &str) -> Result<()> {
        for (index, buffer) in self.chunks.iter().enumerate() {
            if let Some(buffer) = buffer { inventory.pinned(&format!("{name}.chunk.{index}"), *buffer)?; }
        }
        inventory.host(&format!("{name}.chunks"), &self.chunks)?;
        inventory.host(&format!("{name}.streams"), &self.streams)?;
        inventory.host(&format!("{name}.batch_dsts"), &self.batch_dsts)?;
        inventory.host(&format!("{name}.batch_srcs"), &self.batch_srcs)?;
        inventory.host(&format!("{name}.batch_sizes"), &self.batch_sizes)?;
        inventory.host(&format!("{name}.ordered"), &self.ordered)?;
        inventory.host(&format!("{name}.routed"), &self.routed)?;
        inventory.host(&format!("{name}.owners"), &self.owners)?;
        inventory.host(&format!("{name}.retained"), &self.retained)?;
        if let Some(regions) = &self.regions { regions.allocation_receipts(inventory, &format!("{name}.regions"))?; }
        Ok(())
    }
    /// Legacy single-stream-device mode (test-only; all serving sites use registered `Regions`).
    #[cfg(any(test, feature = "test-support"))]
    pub fn new(library: &'a NativeLibrary, template: CuteafdDeviceBuffer) -> Result<Self> {
        Self::create(library, template, None)
    }
    /// Register all live snapshot allocations before serving. Registrations
    /// carry no ownership: allocations outlive the cache and its queued copies.
    pub fn registered(library: &'a NativeLibrary, buffers: &[CuteafdDeviceBuffer]) -> Result<Self> {
        let regions = Regions::new(buffers)?;
        Self::create(library, buffers[0], Some(regions))
    }
    /// Keep the actual allocation owners, including family-owned mark arenas,
    /// alive until all host copies drain, even if the family/engine shuts down.
    pub fn registered_owned(library: &'a NativeLibrary, owners: Vec<Rc<Allocation<'a>>>) -> Result<Self> {
        ensure!(owners.iter().all(|owner| std::ptr::eq(owner.device.library, library)),
            "snapshot allocations belong to a different native library");
        let buffers: Vec<_> = owners.iter().map(|owner| owner.buffer).collect();
        let mut engine = Self::registered(library, &buffers)?;
        engine.owners = owners;
        Ok(engine)
    }
    /// Register `buffers` the caller keeps alive past the cache (pools) and `owners` the engine
    /// keeps alive until its queues drain (arenas), on every device they span.
    pub fn registered_with_owners(library: &'a NativeLibrary, buffers: &[CuteafdDeviceBuffer],
        owners: Vec<Rc<Allocation<'a>>>) -> Result<Self> {
        ensure!(owners.iter().all(|owner| std::ptr::eq(owner.device.library, library)),
            "snapshot allocations belong to a different native library");
        let all: Vec<_> = buffers.iter().copied().chain(owners.iter().map(|owner| owner.buffer)).collect();
        let mut engine = Self::registered(library, &all)?;
        engine.owners = owners;
        Ok(engine)
    }
    pub fn registered_retained(library: &'a NativeLibrary, owners: Vec<Rc<Allocation<'a>>>,
        retained: Vec<Rc<dyn SnapshotOwner + 'a>>) -> Result<Self> {
        let buffers = retained.iter().map(|owner| owner.snapshot_buffers()).collect::<Result<Vec<_>>>()?
            .into_iter().flatten().collect::<Vec<_>>();
        let mut engine = Self::registered_with_owners(library, &buffers, owners)?;
        engine.retained = retained;
        Ok(engine)
    }
    fn create(library: &'a NativeLibrary, template: CuteafdDeviceBuffer, regions: Option<Regions>) -> Result<Self> {
        let single = [template.device_id];
        let ids = regions.as_ref().map_or(single.as_slice(), |r| r.devices.as_slice());
        Ok(Self::from_streams(StagedCopyStreams::open(library, ids)?, template, regions))
    }
    fn from_streams(queues: StagedCopyStreams<'a>, template: CuteafdDeviceBuffer, regions: Option<Regions>) -> Self {
        let StagedCopyStreams { library, queues: streams } = queues;
        let runtime = CudaRuntime::load();
        let mechanism = if runtime.is_some() { CopyMechanism::MemcpyBatch } else { CopyMechanism::Merged1d };
        tracing::info!(target: "cuteafd::host_cache", mechanism = mechanism.name(), devices = streams.len(),
            runtime_version = runtime.as_ref().map(CudaRuntime::version).unwrap_or(0),
            "host snapshot cache copy mechanism");
        Self { library, template, regions, chunks: Vec::new(), streams, mapping: None, staged: None, staged_device: None, next_event: 0,
            started: Instant::now(), runtime, submissions: 0, batch_dsts: Vec::new(),
            batch_srcs: Vec::new(), batch_sizes: Vec::new(), ordered: Vec::new(), routed: Vec::new(), owners: Vec::new(), retained: Vec::new(), exclusive_vault_quota_bytes: None, vault_attached: false }
    }
    /// Free bytes per registered GPU. A pinned backing that is mapped into these
    /// contexts reserves page-table bytes on each of them, which no allocation
    /// request covers; sampling around the chunk loop is how the ledger learns
    /// that measured cost. A device whose query fails is left out rather than
    /// failing the pool: the owner is an accounting detail, and without a sample
    /// it simply stays unmeasured (admission still charges driver page tables).
    fn mapped_free(&self) -> Vec<(i32, usize)> {
        let mut devices: Vec<(i32, usize)> = Vec::with_capacity(self.streams.len());
        for rank in &self.streams {
            let device = rank[0].device;
            if devices.iter().any(|&(id, _)| id == device.id) { continue; }
            match device.run(|| self.library.cuda_physical_memory_info()) {
                Ok((free, _)) => devices.push((device.id, free)),
                Err(error) => tracing::warn!(target: "cuteafd::memory", device = device.id,
                    %error, "pinned host mapping cost unavailable"),
            }
        }
        devices
    }
    fn resolve_host(chunks: &[Option<CuteafdHostBuffer>], range: HostRange) -> Result<CuteafdHostBuffer> {
        let chunk = chunks.get(range.chunk as usize).and_then(Option::as_ref).context("host cache chunk released")?;
        ensure!(range.offset.checked_add(range.bytes).is_some_and(|end| end <= chunk.bytes),
            "host range outside its chunk");
        Ok(CuteafdHostBuffer { ptr: chunk.ptr.cast::<u8>().wrapping_add(range.offset).cast(),
            bytes: range.bytes, flags: chunk.flags })
    }
    /// Exceptional cleanup may exceed the cache's normal wait budget. Every
    /// physical queue is attempted before any storage can be released.
    pub fn synchronize(&mut self, stream: Stream) -> Result<()> {
        let mut first_error = None;
        for rank in &self.streams {
            if let Err(error) = rank[stream as usize].synchronize() {
                if first_error.is_none() { first_error = Some(error); }
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    /// Component-only queue identities; callers keep this cache alive.
    #[cfg(any(test, feature = "test-support"))]
    pub fn terminal_fixture_streams(&self) -> Vec<(i32, *mut c_void)> {
        self.streams.iter().flat_map(|rank| rank.iter().map(|state| (state.device.id, state.raw))).collect()
    }

    /// Component fixture holds every event until all queues retire.
    #[cfg(any(test, feature = "test-support"))]
    pub fn terminal_fixture_wait(&self, events: &[(i32, *mut c_void)]) -> Result<()> {
        for rank in &self.streams {
            for state in rank {
                let event = events.iter().find(|&&(device, _)| device == state.device.id)
                    .context("missing copy-owner fixture event")?.1;
                state.device.run(|| {
                    // SAFETY: the test holds this event and every queued owner
                    // through both compute and copy drainage on this device.
                    unsafe { self.library.cuda_stream_wait_event(state.raw, event) }
                })?;
            }
        }
        Ok(())
    }
    fn issue_many(&mut self, stream: Stream, copies: &[(HostRange, DeviceRange)], d2h: bool) -> Result<()> {
        self.routed.clear();
        // Validate the complete plan, including ownership and all host extents,
        // before the first device receives work.
        for &(host, device) in copies {
            ensure!(host.bytes == device.bytes, "copy length mismatch");
            Self::resolve_host(&self.chunks, host)?;
            if let Some(regions) = &self.regions {
                regions.route(host, device, &mut self.routed)?;
            } else if device.bytes != 0 {
                self.routed.push((0, host, CuteafdDeviceBuffer { ptr: device.addr as *mut c_void,
                    bytes: device.bytes, ..self.template }));
            }
        }
        for rank in 0..self.streams.len() {
            if !self.routed.iter().any(|&(owner, _, _)| owner == rank) { continue; }
            let state = &self.streams[rank][stream as usize];
            let _device = state.device.enter()?;
            self.batch_dsts.clear();
            self.batch_srcs.clear();
            self.batch_sizes.clear();
            for &(_, host, device) in self.routed.iter().filter(|&&(owner, _, _)| owner == rank) {
                let host = Self::resolve_host(&self.chunks, host)?;
                if self.runtime.is_some() {
                    let (dst, src) = if d2h { (host.ptr, device.ptr.cast_const()) }
                        else { (device.ptr, host.ptr.cast_const()) };
                    self.batch_dsts.push(dst);
                    self.batch_srcs.push(src);
                    self.batch_sizes.push(device.bytes);
                } else {
                    // SAFETY: registered extents are live on this stream's
                    // device; the host allocation remains held until completion.
                    unsafe {
                        if d2h { self.library.copy_d2h_host_buffer_async(host, device, device.bytes, state.raw)?; }
                        else { self.library.copy_host_buffer_h2d_async(device, host, device.bytes, state.raw)?; }
                    }
                    self.submissions += 1;
                }
            }
            if let Some(runtime) = &self.runtime {
                // SAFETY: the entire batch was validated, grouped by device,
                // and its staging arrays stay live through this submission.
                let kind = if d2h { cuteafd_ffi::CopyKind::DeviceToHost } else { cuteafd_ffi::CopyKind::HostToDevice };
                // Counts every runtime call that succeeded, also before a failing one.
                unsafe { runtime.memcpy_batch_async(kind, &self.batch_dsts, &self.batch_srcs, &self.batch_sizes, state.raw, &mut self.submissions)?; }
            }
        }
        Ok(())
    }
}
impl PinnedMemory for CudaCopyEngine<'_> {
    fn allocate_chunk(&mut self, bytes: usize) -> Result<HostChunk> {
        if let Some(staged) = &mut self.staged {
            ensure!(staged.chunk_bytes == bytes, "staged host slab size differs from cache");
            let buffer = staged.buffers.pop_front().context("cache requests more slabs than admitted")?;
            self.chunks.push(Some(buffer));
            return Ok(HostChunk { id: (self.chunks.len() - 1) as u32, bytes });
        }
        if self.mapping.is_none() {
            self.mapping = Some(HostMapping { before: self.mapped_free(), owner: None });
        }
        let buffer = self.library.alloc_host_buffer(bytes, Tag::prefix(super::HOST_CHUNK_OWNER))?;
        self.chunks.push(Some(buffer));
        Ok(HostChunk { id: (self.chunks.len() - 1) as u32, bytes })
    }
    fn release_chunk(&mut self, chunk: HostChunk) -> Result<()> {
        self.synchronize(Stream::Store)?;
        self.synchronize(Stream::Restore)?;
        let _lead = self.staged_device.map(|device| device.enter()).transpose()?;
        let mut buffer = self.chunks.get_mut(chunk.id as usize).and_then(Option::take)
            .context("host cache chunk already released")?;
        self.library.free_host_buffer(&mut buffer)
    }
    /// The pool's chunks are all mapped: publish what they cost each device as a
    /// measured owner, so the graph level and the ledger residual stop treating
    /// page-table bytes as unclaimed growth.
    fn chunks_reserved(&mut self, count: usize) -> Result<()> {
        if let Some(mut staged) = self.staged.take() {
            ensure!(staged.buffers.is_empty() && count == self.chunks.len(), "cache adopted fewer host slabs than admitted");
            self.mapping = staged.mapping.take();
            return Ok(());
        }
        let Some(mapping) = self.mapping.take() else { return Ok(()) };
        let after = self.mapped_free();
        let owner = MeasuredOwner::PinnedHostMapping { chunks: count };
        let mut recorded = false;
        for &(device, before) in &mapping.before {
            let Some(&(_, now)) = after.iter().find(|&&(id, _)| id == device) else { continue };
            if now > before { continue; }
            let bytes = before - now;
            memory_ledger::record_unclaimed(Space::Device, device, owner, bytes);
            recorded = true;
            tracing::info!(target: "cuteafd::memory", device, bytes, chunks = count,
                "pinned host mapping device cost");
        }
        self.mapping = Some(HostMapping { before: mapping.before, owner: recorded.then_some(owner) });
        Ok(())
    }
}
impl CopyEngine for CudaCopyEngine<'_> {
    fn d2h(&mut self, stream: Stream, src: DeviceRange, dst: HostRange) -> Result<()> {
        self.issue_many(stream, &[(dst, src)], true)
    }
    fn h2d(&mut self, stream: Stream, src: HostRange, dst: DeviceRange) -> Result<()> {
        self.issue_many(stream, &[(src, dst)], false)
    }
    fn d2h_many(&mut self, stream: Stream, copies: &[(DeviceRange, HostRange)]) -> Result<()> {
        self.ordered.clear();
        self.ordered.extend(copies.iter().map(|&(device, host)| (host, device)));
        let ordered = std::mem::take(&mut self.ordered);
        let result = self.issue_many(stream, &ordered, true);
        self.ordered = ordered;
        result
    }
    fn h2d_many(&mut self, stream: Stream, copies: &[(HostRange, DeviceRange)]) -> Result<()> {
        self.issue_many(stream, copies, false)
    }
    fn check_registered(&self, ranges: &[DeviceRange]) -> Result<()> {
        let Some(regions) = &self.regions else { return Ok(()) };
        ranges.iter().try_for_each(|&range| regions.check(range))
    }
    fn submission_count(&self) -> u64 { self.submissions }
    fn record(&mut self, stream: Stream) -> Result<Event> {
        self.next_event += 1;
        let id = self.next_event;
        for rank in &mut self.streams {
            let state = &mut rank[stream as usize];
            let _device = state.device.enter()?;
            let event = self.library.cuda_event_create()?;
            // SAFETY: the event and stream belong to the selected device.
            if let Err(error) = unsafe { self.library.cuda_event_record(event, state.raw) } {
                // SAFETY: failed recording left no consumer of this new event.
                let _ = unsafe { self.library.cuda_event_destroy(event) };
                return Err(error);
            }
            state.pending.push_back((id, event));
        }
        Ok(Event(id))
    }
    fn completed(&mut self, event: Event) -> Result<bool> {
        let mut complete = true;
        for rank in &mut self.streams {
            for state in rank {
                complete &= state.completed(event.0)?;
            }
        }
        Ok(complete)
    }
    fn wait(&mut self, event: Event, budget_ns: u64) -> Result<bool> {
        let deadline = self.now_ns().saturating_add(budget_ns);
        loop {
            if self.completed(event)? { return Ok(true); }
            let remaining = deadline.saturating_sub(self.now_ns());
            if remaining == 0 { return Ok(false); }
            std::thread::sleep(Duration::from_nanos(remaining.min(20_000)));
        }
    }
    fn release_barrier(&mut self, stream: Stream) -> Result<()> { self.synchronize(stream) }
    fn now_ns(&self) -> u64 { self.started.elapsed().as_nanos() as u64 }
}
impl Drop for CudaCopyEngine<'_> {
    fn drop(&mut self) {
        if let Some(HostMapping { before, owner: Some(owner) }) = self.mapping.take() {
            for (device, _) in before {
                memory_ledger::release_unclaimed(Space::Device, device, owner);
            }
        }
        let store = self.synchronize(Stream::Store);
        let restore = self.synchronize(Stream::Restore);
        if let Err(error) = store.and(restore) {
            // Descriptors and page refs do not own memory. Retain the strong
            // allocation references too, so family/engine drop cannot free it.
            std::mem::forget(std::mem::take(&mut self.owners));
            std::mem::forget(std::mem::take(&mut self.retained));
            tracing::error!(%error, "host cache drain failed; retaining pinned and device copy storage");
            return;
        }
        let _lead = match self.staged_device.map(|device| device.enter()).transpose() {
            Ok(guard) => guard,
            Err(error) => {
                // The allocating CUDA context is unavailable. Retain its native
                // handles until process teardown rather than free on another GPU.
                tracing::error!(%error, "retaining prefix slabs after staged device entry failed");
                return;
            }
        };
        for buffer in self.chunks.iter_mut().flatten() {
            let _ = self.library.free_host_buffer(buffer);
        }
    }
}

#[cfg(test)]
mod cuda_tests {
    use super::*;
    use cuteafd_hostcache::cache::{DevicePage, DeviceSnapshot, EvictDecision, HostCache, RestoreOutcome,
        RestoreTarget, StoreOutcome};
    use cuteafd_hostcache::config::Config;
    use cuteafd_hostcache::pool::Layout;
    use cuteafd_hostcache::snapshot::{DevicePageId, SnapshotMeta};
    use cuteafd_hostcache::COMPRESSORS;
    use crate::shared::memory::device::{Allocation, Device};

    #[test]
    fn copy_census_reports_present_chunks_not_quota_without_native_work() -> Result<()> {
        use crate::shared::memory::receipts::Inventory;
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Lifetime, placement::planner::Location};
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let owner = Allocation::new(Device { library: &library, id: 0 }, 256, crate::shared::memory::TEST)?;
        let mut engine = CudaCopyEngine::registered(&library, &[owner.buffer])?;
        let physical = [0];
        let devices = CoordinatorDevices::new(&physical)?;
        let before = fixture.events()?;
        let mut empty = Inventory::new(devices, "empty", Lifetime::TARGET, Category::Prefix, "copy");
        engine.allocation_receipts(&mut empty, "host")?;
        assert!(empty.receipts.iter().all(|r| r.allocation.location != Location::PINNED));
        assert_eq!(fixture.events()?, before);
        let chunk = engine.allocate_chunk(4096)?;
        let actual = engine.chunks[chunk.id as usize].unwrap();
        let before = fixture.events()?;
        let mut inventory = Inventory::new(devices, "fixture", Lifetime::TARGET, Category::Prefix, "copy");
        engine.allocation_receipts(&mut inventory, "host")?;
        let pinned: Vec<_> = inventory.receipts.iter().filter(|r| r.allocation.location == Location::PINNED).collect();
        assert_eq!(pinned.len(), 1);
        assert_eq!((pinned[0].address, pinned[0].allocation.bytes), (actual.ptr as u64, actual.bytes as u64));
        assert!(inventory.receipts.iter().all(|r| r.allocation.location != Location::coordinator(0)),
            "registered target buffers are borrowed, not new owners");
        assert_eq!(fixture.events()?, before);
        Ok(())
    }

    #[test]
    fn polling_later_pending_event_does_not_hide_earlier_completed_event() -> Result<()> {
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let owner = Allocation::new(Device { library: &library, id: 0 }, 256, crate::shared::memory::TEST)?;
        let mut engine = CudaCopyEngine::registered(&library, &[owner.buffer])?;
        engine.runtime = None;
        let chunk = engine.allocate_chunk(256)?;
        let first = engine.record(Stream::Restore)?;
        engine.h2d(Stream::Restore, HostRange { chunk: chunk.id, offset: 0, bytes: 256 }, range(owner.buffer))?;
        let second = engine.record(Stream::Restore)?;
        let before_poll = fixture.events()?.len();
        assert!(!engine.completed(second)?, "later pending copy must not report complete");
        assert!(engine.completed(first)?, "polling a later pending event hid an earlier completed event");
        assert!(!engine.completed(second)?, "completing an earlier event must leave a later pending event incomplete");
        assert_eq!(engine.streams[0][Stream::Restore as usize].pending.len(), 1);
        assert!(!fixture.events()?[before_poll..].contains('W'),
            "polling must query the event directly without waiting on a probe stream");
        engine.synchronize(Stream::Restore)?;
        assert!(engine.completed(second)?);
        assert!(engine.streams[0][Stream::Restore as usize].pending.is_empty());
        // Querying a later completed event must also reap and destroy earlier FIFO events.
        let third = engine.record(Stream::Restore)?;
        let fourth = engine.record(Stream::Restore)?;
        let destroys_before = fixture.events()?.matches('E').count();
        assert!(engine.completed(fourth)?);
        assert_eq!(fixture.events()?.matches('E').count() - destroys_before, 2);
        assert!(engine.streams[0][Stream::Restore as usize].pending.is_empty());
        assert!(engine.completed(third)?);
        Ok(())
    }

    #[test]
    fn multi_rank_out_of_order_poll_keeps_partial_completion_and_device_selection_sound() -> Result<()> {
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let owners = [
            Allocation::new(Device { library: &library, id: 0 }, 256, crate::shared::memory::TEST)?,
            Allocation::new(Device { library: &library, id: 1 }, 256, crate::shared::memory::TEST)?,
        ];
        library.cuda_set_device(0)?;
        let streams_before = fixture.events()?.matches('V').count();
        let mut engine = CudaCopyEngine::registered(&library, &[owners[0].buffer, owners[1].buffer])?;
        engine.runtime = None;
        let chunk = engine.allocate_chunk(256)?;
        let first = engine.record(Stream::Restore)?;
        // Only rank 1 receives an async copy; rank 0's second event is already complete.
        engine.h2d(Stream::Restore, HostRange { chunk: chunk.id, offset: 0, bytes: 256 }, range(owners[1].buffer))?;
        let second = engine.record(Stream::Restore)?;
        assert!(!engine.completed(second)?, "rank 0 completion must not hide pending rank 1 copy");
        assert!(engine.completed(first)?, "pending rank 1 later event hid earlier completed event");
        assert_eq!(fixture.events()?.matches('V').count() - streams_before, 4,
            "two registered devices should create only one store/restore stream pair per device");
        assert!(engine.streams[0][Stream::Restore as usize].pending.is_empty());
        assert_eq!(engine.streams[1][Stream::Restore as usize].pending.len(), 1);
        assert!(!engine.completed(second)?);
        assert_eq!(library.cuda_get_device()?, 0);
        engine.synchronize(Stream::Restore)?;
        assert!(engine.completed(second)?);
        assert!(engine.streams[1][Stream::Restore as usize].pending.is_empty());
        assert_eq!(library.cuda_get_device()?, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn aggregate_registered_owner_survives_external_drop() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        struct Aggregate<'a>(Allocation<'a>);
        impl SnapshotOwner for Aggregate<'_> {
            fn snapshot_buffers(&self) -> Result<Vec<CuteafdDeviceBuffer>> { Ok(vec![self.0.buffer]) }
        }
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        let owner = Rc::new(Aggregate(Allocation::new(Device { library: &library, id: 1 }, 256, crate::shared::memory::TEST)?));
        let weak = Rc::downgrade(&owner);
        let engine = CudaCopyEngine::registered_retained(&library, Vec::new(), vec![owner.clone()])?;
        drop(owner);
        assert!(weak.upgrade().is_some());
        drop(engine);
        assert!(weak.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn staged_copy_streams_transfer_handles_and_retain_registered_owners() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let streams = StagedCopyStreams::new(&library, &[0, 1])?;
        let handles: Vec<_> = streams.queues.iter().flatten().map(|stream| stream.raw).collect();
        let owners = [1, 0].into_iter().map(|id| Allocation::new(Device { library: &library, id },
            256, crate::shared::memory::TEST).map(Rc::new)).collect::<Result<Vec<_>>>()?;
        let weak = Rc::downgrade(&owners[0]);
        assert!(StagedCopyStreams::new(&library, &[0])?.register(owners.clone()).is_err());
        let engine = streams.register(owners)?;
        assert!(engine.streams.iter().flatten().map(|stream| stream.raw).eq(handles));
        assert!(weak.upgrade().is_some());
        drop(engine);
        assert!(weak.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn adopts_the_held_slab_handles_and_excludes_between_operation_allocations() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use std::sync::Arc;
        let fixture = Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        for id in [0, 1] { fixture.configure_memory(&library, id, 1 << 20)?; }
        let rank = |id| Device { library: &library, id };
        let owners = [Allocation::new(rank(1), 256, crate::shared::memory::TEST)?,
            Allocation::new(rank(0), 256, crate::shared::memory::TEST)?];
        let mut staged = StagedChunks::new(library.clone(), &[1, 0])?;
        staged.retain_compatible(128, 1)?;
        assert_eq!(staged.fill(1)?, vec![(128, vec![0, 0])]);
        let unrelated = Allocation::new(rank(0), 256, crate::shared::memory::TEST)?;
        staged.retain_compatible(128, 2)?;
        assert_eq!(staged.fill(2)?, vec![(256, vec![0, 0])]);
        drop(unrelated);
        staged.retain_compatible(128, 1)?;
        assert_eq!(staged.fill(1)?, vec![(128, vec![0, 0])]);
        assert!(staged.seal(&[0, 256]).is_err());
        staged.seal(&[0, 0])?;
        let pointer = staged.buffers[0].ptr;
        let mut engine = CudaCopyEngine::registered(&library, &[owners[0].buffer, owners[1].buffer])?;
        engine.adopt(staged)?;
        let handle = engine.allocate_chunk(128)?;
        engine.chunks_reserved(1)?;
        assert_eq!(engine.chunks[handle.id as usize].unwrap().ptr, pointer);
        assert_eq!(engine.staged_device.unwrap().id, 1);
        engine.release_chunk(handle)?;
        Ok(())
    }

    fn queued_rank_release(drop_engine: bool) -> Result<()> {
        use crate::shared::memory::device::{Event as DeviceEvent, Stream as DeviceStream};
        use cuteafd_ffi::test_support::CudaStreamGate;
        use std::sync::atomic::Ordering;
        use std::time::Duration;
        // SAFETY: all CUDA owners are destroyed before the loaded library.
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let devices = [Device { library: &lib, id: 0 }, Device { library: &lib, id: 1 }];
        let allocations = devices.map(|device| Allocation::new(device, 4096, crate::shared::memory::TEST)).into_iter().collect::<Result<Vec<_>>>()?;
        let buffers: Vec<_> = allocations.iter().map(|allocation| allocation.buffer).collect();
        for round in 1..=2u8 {
            let originals: Vec<_> = (0..2).map(|rank| vec![round * 29 + rank * 47; 4096]).collect();
            for (allocation, original) in allocations.iter().zip(&originals) {
                allocation.device.run(|| lib.copy_h2d(allocation.buffer, original))?;
            }
            lib.cuda_set_device(0)?;
            let engine = CudaCopyEngine::registered(&lib, &buffers)?;
            let config = Config { bytes: 1 << 20, chunk_bytes: 1 << 16, min_tokens: 1,
                copy_budget_ns: 0, ..Config::default() };
            let mut cache = HostCache::with_rule(config, Layout::family(4096, 4096, 0), engine,
                cuteafd_core::prefix::ReuseRule::EXACT,
                cuteafd_hostcache::snapshot::EvictionOrder::LeastRecent)?;
            let producer = DeviceStream::new(devices[1])?;
            // SAFETY: producer outlives its gate; an independent OS thread
            // releases the callback without scheduler or CUDA progress.
            let gate = devices[1].run(|| unsafe { CudaStreamGate::new(&lib, producer.raw) })?;
            let mut ready = DeviceEvent::new(devices[1])?;
            ready.record(&producer)?;
            let copy_raw = cache.engine_mut().streams[1][Stream::Store as usize].raw;
            devices[1].run(|| {
                // SAFETY: rank1 copy waits for a live rank1 producer event.
                unsafe { lib.cuda_stream_wait_event(copy_raw, ready.raw) }
            })?;
            let half = |buffer: CuteafdDeviceBuffer, offset| DeviceRange {
                addr: buffer.ptr as u64 + offset, bytes: 2048 };
            let mut pages: [Vec<DevicePage>; cuteafd_hostcache::PAGE_BANKS] = Default::default();
            pages[0].push(DevicePage { id: DevicePageId { compressor: 0, page: 0, generation: round as u32 },
                segments: vec![half(buffers[0], 0), half(buffers[1], 0)] });
            let snapshot = DeviceSnapshot { meta: SnapshotMeta { kind: cuteafd_hostcache::SnapshotKind::Prompt,
                tokens: vec![round as u32], end: 1, has_draft: false }, pages,
                tail: vec![half(buffers[0], 2048), half(buffers[1], 2048)], draft: None, scores: Vec::new() };
            let StoreOutcome::Issued(ticket) = cache.store(&snapshot, ()) else { anyhow::bail!("queued store was skipped") };
            let event = cache.engine_mut().record(Stream::Store)?;
            assert!(!cache.engine_mut().completed(event)?, "rank0 completion hid pending rank1 copies");
            let release = gate.release_handle();
            std::thread::scope(|threads| -> Result<()> {
                let (begin, wait) = std::sync::mpsc::channel();
                threads.spawn(move || {
                    let _ = wait.recv_timeout(Duration::from_secs(2));
                    std::thread::sleep(Duration::from_millis(30));
                    release.store(true, Ordering::Release);
                });
                begin.send(())?;
                if drop_engine {
                    drop(cache);
                } else {
                    assert_eq!(cache.before_device_evict(Some(ticket)), EvictDecision::DroppedUncached);
                    assert!(cache.engine_mut().completed(event)?);
                    // Reuse the source immediately; no extra drain may hide an
                    // early release at the device-cache eviction boundary.
                }
                let done = devices[1].run(|| {
                    // SAFETY: producer remains live through this assertion.
                    unsafe { lib.cuda_stream_query(producer.raw) }
                })?;
                assert!(done, "copy storage was released before its independent producer completed");
                assert_eq!(lib.cuda_get_device()?, 0);
                for allocation in &allocations {
                    allocation.device.run(|| lib.copy_h2d(allocation.buffer, &[0xee; 4096]))?;
                }
                Ok(())
            })?;
            drop(gate);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB, libcudart.so.13 and two CUDA devices"]
    fn queued_rank_store_timeout_drains_before_pages_and_marks_are_reused() -> Result<()> {
        queued_rank_release(false)
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB, libcudart.so.13 and two CUDA devices"]
    fn queued_rank_copy_engine_drop_drains_before_pinned_storage_is_freed() -> Result<()> {
        queued_rank_release(true)
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB, libcudart.so.13 and two CUDA devices"]
    fn registered_owners_survive_family_drop_until_copy_engine_drains() -> Result<()> {
        use crate::shared::memory::device::{Event as DeviceEvent, Stream as DeviceStream};
        use cuteafd_ffi::test_support::CudaStreamGate;
        use std::sync::atomic::Ordering;
        // SAFETY: every CUDA owner is destroyed before this loaded library.
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let owners = (0..2).map(|id| Allocation::new(Device { library: &lib, id }, 4096, crate::shared::memory::TEST).map(Rc::new))
            .collect::<Result<Vec<_>>>()?;
        let weak: Vec<_> = owners.iter().map(Rc::downgrade).collect();
        lib.cuda_set_device(0)?;
        let mut engine = CudaCopyEngine::registered_owned(&lib, owners.clone())?;
        let chunk = engine.allocate_chunk(8192)?;
        let device = Device { library: &lib, id: 1 };
        let producer = DeviceStream::new(device)?;
        // SAFETY: this independent producer stream outlives both its gate and the copy engine.
        let gate = device.run(|| unsafe { CudaStreamGate::new(&lib, producer.raw) })?;
        let mut ready = DeviceEvent::new(device)?;
        ready.record(&producer)?;
        device.run(|| {
            // SAFETY: the event and copy stream belong to this live device.
            unsafe { lib.cuda_stream_wait_event(engine.streams[1][Stream::Store as usize].raw, ready.raw) }
        })?;
        for (rank, owner) in owners.iter().enumerate() {
            engine.d2h(Stream::Store, range(owner.buffer), HostRange { chunk: chunk.id, offset: rank * 4096, bytes: 4096 })?;
        }
        drop(owners); // Model/family ownership has ended; only the copy engine remains.
        assert!(weak.iter().all(|owner| owner.upgrade().is_some()));
        let release = gate.release_handle();
        std::thread::scope(|threads| {
            threads.spawn(move || {
                std::thread::sleep(Duration::from_millis(30));
                release.store(true, Ordering::Release);
            });
            drop(engine);
        });
        drop(gate);
        assert!(weak.iter().all(|owner| owner.upgrade().is_none()));
        assert_eq!(lib.cuda_get_device()?, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and two CUDA devices"]
    fn registered_rank_pages_and_marks_restore_exactly_with_reused_storage() -> Result<()> {
        // SAFETY: all CUDA owners are destroyed before the loaded library.
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let mut allocations = Vec::new();
        for id in 0..2 {
            let device = Device { library: &lib, id };
            allocations.push(Allocation::new(device, 4096, crate::shared::memory::TEST)?);
            allocations.push(Allocation::new(device, 2048, crate::shared::memory::TEST)?);
        }
        let buffers: Vec<_> = allocations.iter().map(|allocation| allocation.buffer).collect();
        // No peer-access setup: every host copy must use its owning GPU.
        for fallback in [false, true] {
            lib.cuda_set_device(1)?;
            let mut engine = CudaCopyEngine::registered(&lib, &buffers)?;
            assert!(engine.runtime.is_some(), "CUDA 13 batch-copy runtime is required for this gate");
            if fallback { engine.runtime = None; }
            assert_eq!(lib.cuda_get_device()?, 1);
            let config = Config { bytes: 1 << 20, chunk_bytes: 1 << 16, min_tokens: 1,
                ..Config::default() };
            let mut cache = HostCache::with_rule(config, Layout::family(8192, 4096, 0), engine,
                cuteafd_core::prefix::ReuseRule::EXACT,
                cuteafd_hostcache::snapshot::EvictionOrder::LeastRecent)?;
            for round in 1..=3u32 {
                let expected: Vec<Vec<u8>> = buffers.iter().enumerate().map(|(index, buffer)| {
                    (0..buffer.bytes).map(|byte| (byte as u32 * 19 + round * 23 + index as u32 * 61) as u8).collect()
                }).collect();
                for (allocation, bytes) in allocations.iter().zip(&expected) {
                    allocation.device.run(|| lib.copy_h2d(allocation.buffer, bytes))?;
                }
                let mut pages: [Vec<DevicePage>; cuteafd_hostcache::PAGE_BANKS] = Default::default();
                pages[0].push(DevicePage { id: DevicePageId { compressor: 0, page: 0, generation: round },
                    segments: vec![range(buffers[0]), range(buffers[2])] });
                let snapshot = DeviceSnapshot { meta: SnapshotMeta { kind: cuteafd_hostcache::SnapshotKind::Prompt,
                    tokens: vec![round], end: 1, has_draft: false }, pages,
                    tail: vec![range(buffers[1]), range(buffers[3])], draft: None, scores: Vec::new() };
                let StoreOutcome::Issued(ticket) = cache.store(&snapshot, ()) else { anyhow::bail!("store was skipped") };
                assert_ne!(cache.before_device_evict(Some(ticket)), EvictDecision::Held);
                assert_eq!(lib.cuda_get_device()?, 1);
                for allocation in &allocations {
                    allocation.device.run(|| lib.copy_h2d(allocation.buffer, &vec![0; allocation.buffer.bytes]))?;
                }
                let hit = cache.lookup(&[round]).context("completed rank snapshot is missing")?;
                let mut target = RestoreTarget { pages: snapshot.pages.clone(), tail: snapshot.tail.clone(),
                    draft: None, scores: Vec::new() };
                target.pages[0][0].id.generation += 100;
                ensure!(matches!(cache.restore(hit.key, &target), RestoreOutcome::Done { .. }), "restore did not finish");
                assert_eq!(lib.cuda_get_device()?, 1);
                for (allocation, expected) in allocations.iter().zip(&expected) {
                    let mut actual = vec![0; expected.len()];
                    allocation.device.run(|| lib.copy_d2h_quiescent(&mut actual, allocation.buffer))?;
                    assert_eq!(&actual, expected, "rank {} round {round} fallback={fallback}", allocation.device.id);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and two CUDA devices"]
    fn native_host_cache_copies_both_gpus() -> Result<()> {
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        lib.cuda_set_device(0)?;
        let devices = [Device { library: &lib, id: 0 }, Device { library: &lib, id: 1 }];
        for device in devices { device.run(|| lib.cuda_enable_peer(1-device.id))?; }
        let buffers = devices.map(|device| Allocation::new(device, 4096, crate::shared::memory::TEST))
            .into_iter().collect::<Result<Vec<_>>>()?;
        let originals = [vec![17u8; 4096], vec![93u8; 4096]];
        let mut engine = CudaCopyEngine::new(&lib, buffers[0].buffer)?;
        let chunk = engine.allocate_chunk(8192)?;
        let hosts = [0, 4096].map(|offset| HostRange { chunk: chunk.id, offset, bytes: 4096 });
        // Cover the runtime-selected batch path and the older-runtime 1D fallback.
        for fallback in [false, true] {
            if fallback { engine.runtime = None; }
            for (buffer, original) in buffers.iter().zip(&originals) {
                buffer.device.run(|| lib.copy_h2d(buffer.buffer, original))?;
            }
            let copies: Vec<_> = buffers.iter().zip(hosts).map(|(b, h)| (range(b.buffer), h)).collect();
            engine.d2h_many(Stream::Store, &copies)?;
            engine.synchronize(Stream::Store)?;
            for buffer in &buffers {
                buffer.device.run(|| lib.copy_h2d(buffer.buffer, &[0; 4096]))?;
            }
            let copies: Vec<_> = copies.into_iter().map(|(d, h)| (h, d)).collect();
            engine.h2d_many(Stream::Restore, &copies)?;
            let event = engine.record(Stream::Restore)?;
            engine.synchronize(Stream::Restore)?;
            assert!(engine.completed(event)?);
            for (buffer, original) in buffers.iter().zip(&originals) {
                let mut actual = vec![0u8; 4096];
                buffer.device.run(|| lib.copy_d2h_quiescent(&mut actual, buffer.buffer))?;
                assert_eq!(&actual, original, "GPU {} fallback={fallback}", buffer.device.id);
            }
        }
        engine.release_chunk(chunk)?;
        Ok(())
    }
}
