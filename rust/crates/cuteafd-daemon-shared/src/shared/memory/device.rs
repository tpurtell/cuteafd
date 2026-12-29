//! Explicit device owners for the dual-RTX path. Legacy owners stay unchanged.
use super::*;
use anyhow::ensure;
use std::{future::Future, mem::ManuallyDrop, pin::Pin, task::{Context as TaskContext, Poll}};

#[derive(Clone, Copy)]
pub struct Device<'a> {
    pub library: &'a NativeLibrary,
    pub id: i32,
}

#[cfg(any(test, feature = "test-support"))]
pub fn cache_test_device(library: &NativeLibrary) -> Result<Device<'_>> {
    let id: i32 = std::env::var("CUTEAFD_CACHE_TEST_DEVICE").unwrap_or_else(|_| "0".into()).parse()?;
    ensure!(matches!(id,0 | 1), "invalid cache fixture GPU");
    library.cuda_set_device(0)?;
    if id == 1 {
        for gpu in 0..2 { Device { library, id: gpu }.run(|| library.cuda_enable_peer(1-gpu))?; }
    }
    Ok(Device { library,id })
}

impl<'a> Device<'a> {
    /// Scope a synchronous method body. Never retain this guard across a yield.
    pub fn enter(&self) -> Result<DeviceScope<'a>> {
        let previous = self.library.cuda_get_device()?;
        // The runtime's default ordinal does not prove a context is current.
        self.library.cuda_set_device(self.id)?;
        Ok(DeviceScope { library: self.library, previous, changed: previous != self.id })
    }
    /// Scope every poll and cancellation cleanup, never an entire async wait.
    pub fn future<F: Future>(&self, future: F) -> DeviceFuture<'a, F> {
        DeviceFuture { device: *self, future: ManuallyDrop::new(future) }
    }

    /// Legacy components may own streams without storing their device ordinal.
    /// Construct and destroy the entire component on its selected device.
    pub fn own<T>(&self, initialize: impl FnOnce() -> Result<T>) -> Result<DeviceOwner<'a, T>> {
        Ok(DeviceOwner { device: *self, value: ManuallyDrop::new(self.run(initialize)?) })
    }
    /// Only synchronous enqueue/query work belongs inside this closure. The
    /// previous device is restored before the caller can yield its async task.
    pub fn run<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        struct Restore<'a> { library: &'a NativeLibrary, previous: i32, armed: bool }
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                if self.armed {
                    if let Err(error) = self.library.cuda_set_device(self.previous) {
                        tracing::error!(%error, "restoring CUDA device during unwind");
                    }
                }
            }
        }
        let previous = self.library.cuda_get_device()?;
        self.library.cuda_set_device(self.id)?;
        if previous == self.id { return work(); }
        let mut restore = Restore { library: self.library, previous, armed: true };
        let result = work();
        self.library.cuda_set_device(previous)?;
        restore.armed = false;
        result
    }
}

pub struct DeviceScope<'a> { library: &'a NativeLibrary, previous: i32, changed: bool }
impl Drop for DeviceScope<'_> {
    fn drop(&mut self) {
        if self.changed {
            if let Err(error) = self.library.cuda_set_device(self.previous) {
                tracing::error!(%error, "restoring synchronous CUDA device scope");
            }
        }
    }
}

pub struct DeviceOwner<'a, T> { pub device: Device<'a>, value: ManuallyDrop<T> }
impl<T> DeviceOwner<'_, T> {
    /// Metadata access is ordinary; GPU work must use this owner's device scope.
    pub fn get(&self) -> &T { &self.value }
    pub fn get_mut(&mut self) -> &mut T { &mut self.value }
    /// The owned value, to be dropped by the caller in this owner's device
    /// scope (moved into another device-scoped owner).
    pub fn into_inner(self) -> T {
        let mut this = std::mem::ManuallyDrop::new(self);
        // SAFETY: `this` is never dropped; the value is moved out exactly once.
        unsafe { ManuallyDrop::take(&mut this.value) }
    }
}
impl<T> std::ops::Deref for DeviceOwner<'_, T> {
    type Target = T;
    fn deref(&self) -> &T { self.get() }
}
impl<T> std::ops::DerefMut for DeviceOwner<'_, T> {
    fn deref_mut(&mut self) -> &mut T { self.get_mut() }
}
impl<T> Drop for DeviceOwner<'_, T> {
    fn drop(&mut self) {
        if let Err(error) = self.device.run(|| {
            unsafe { ManuallyDrop::drop(&mut self.value); }
            Ok(())
        }) { tracing::error!(%error, "dropping device-owned component"); }
    }
}

pub struct DeviceFuture<'a, F: Future> { device: Device<'a>, future: ManuallyDrop<F> }
impl<T, F: Future<Output = Result<T>>> Future for DeviceFuture<'_, F> {
    type Output = Result<T>;
    fn poll(self: Pin<&mut Self>, context: &mut TaskContext<'_>) -> Poll<Self::Output> {
        // The field is never moved after pinning; Drop destroys it in place.
        let this = unsafe { self.get_unchecked_mut() };
        match this.device.run(|| Ok(unsafe { Pin::new_unchecked(&mut *this.future) }.poll(context))) {
            Ok(poll) => poll,
            Err(error) => Poll::Ready(Err(error)),
        }
    }
}
impl<F: Future> Drop for DeviceFuture<'_, F> {
    fn drop(&mut self) {
        if let Err(error) = self.device.run(|| {
            unsafe { ManuallyDrop::drop(&mut self.future); }
            Ok(())
        }) { tracing::error!(%error, "dropping device-scoped future"); }
    }
}

/// Raw physical allocation retained beneath an aligned interior view
/// (4 KiB dma-buf export per RFC #425 R2 B2 or 64 KiB SM120 decode alignment per #898).
#[derive(Clone, Copy)]
struct AlignedBacking {
    raw: CuteafdDeviceBuffer,
    logical_bytes: usize,
}

pub struct Allocation<'a> {
    pub device: Device<'a>,
    pub buffer: CuteafdDeviceBuffer,
    backing: Option<std::rc::Rc<Allocation<'a>>>,
    aligned: Option<AlignedBacking>,
    weight_id: Option<(String, super::MemoryKind)>,
    arena_registration: Option<cuteafd_ffi::memory_ledger::fault::ArenaRegistration>,
    /// True when the underlying device memory is owned externally (e.g. `NativeElasticVmmPool`)
    /// so `Allocation::drop` must NOT call `free_device_buffer`.
    external: bool,
}

/// The process's borrowed carveout, for the first Spark routed-expert arena
/// large enough to hold it. Only expert weights live there (#2546).
fn carveout_lease(tag: super::Tag, bytes: usize) -> Option<cuteafd_ffi::attic::Lease> {
    if tag.kind != super::MemoryKind::Experts || !tag.owner.starts_with("experts/spark-") { return None; }
    cuteafd_ffi::attic::take_for(bytes as u64)
}

pub struct WeightArenaBacking<'b> {
    pub id: &'b str,
    pub buffer: CuteafdDeviceBuffer,
    /// The arena's kind, as its backing receipt reports it.
    pub kind: super::MemoryKind,
}

impl<'a> Allocation<'a> {
    pub fn attention_plane(device: Device<'a>, rows: usize, stride: usize, name: &str, tag: super::Tag) -> Result<Self> {
        let bytes = rows.checked_mul(stride).ok_or_else(|| anyhow::anyhow!("attention plane size overflow"))?;
        let allocation = Self::new(device, bytes, tag)?;
        anyhow::ensure!(allocation.buffer.ptr as usize % 16 == 0 && stride % 16 == 0,
            "V4.1 BF16 AOT attention load: {name} shape=[{rows},{stride}] on GPU {} requires 16-byte aligned base and row stride",
            device.id);
        Ok(allocation)
    }

    /// Device memory on `device` holding `tag`.
    #[track_caller]
    pub fn new(device: Device<'a>, bytes: usize, tag: super::Tag) -> Result<Self> {
        let _site = cuteafd_ffi::memory_ledger::allocation_site(std::panic::Location::caller());
        let buffer = device.run(|| device.library.alloc_device_buffer(bytes, tag))?;
        Ok(Self { device, buffer, backing: None, aligned: None, weight_id: None, arena_registration: None, external: false })
    }

    /// Borrow an externally owned device buffer (e.g., a CUDA Driver VMM elastic plane or
    /// pre-reserved `sidecar_va` arena owned by `NativeElasticVmmPool`). `Allocation::view`
    /// works identically, and `Drop` does NOT invoke `cudaFree`.
    ///
    /// # Safety
    /// - The external VMM reservation / backing for `buffer` MUST outlive this `Allocation`
    ///   and every `Rc<Allocation>` view derived from it.
    /// - Every GPU access through this `Allocation` or its derived views MUST occur only while
    ///   the accessed virtual address range is mapped on `device`, and all in-flight GPU work
    ///   touching that range MUST be fenced/drained before the external owner unmaps or releases it.
    pub unsafe fn borrowed_external(device: Device<'a>, buffer: CuteafdDeviceBuffer) -> Result<Self> {
        ensure!(
            buffer.device_id == device.id && !buffer.ptr.is_null() && buffer.bytes > 0,
            "external device allocation buffer is null, empty, or on wrong device (expected {}, got {})",
            device.id,
            buffer.device_id
        );
        Ok(Self {
            device,
            buffer,
            backing: None,
            aligned: None,
            weight_id: None,
            arena_registration: None,
            external: true,
        })
    }

    /// 64 KiB-aligned device allocation on `device` holding `tag` (#898 / #28352, #29156):
    /// allocates `aligned_64k_raw_bytes(logical_bytes)` (`+0` for non-zero exact 2 MiB multiples,
    /// `+65_536 B` otherwise) so `self.buffer` exposes a 64 KiB-aligned interior
    /// `[interior_ptr, interior_ptr + logical_bytes)` strictly inside the raw `cudaMalloc` backing.
    /// Zero-pad 2 MiB-multiple allocations fail closed and free the raw backing if the driver ever
    /// returns a pointer with `raw.ptr % 65_536 != 0`. `Drop`, `tag()`, and `inventory()` all
    /// operate on the exact raw backing recorded in `memory_ledger` (`other_bytes == 0`).
    #[track_caller]
    pub fn aligned_64k(device: Device<'a>, logical_bytes: usize, tag: super::Tag) -> Result<Self> {
        let _site = cuteafd_ffi::memory_ledger::allocation_site(std::panic::Location::caller());
        let raw_bytes = cuteafd_core::aligned_device::aligned_64k_raw_bytes(logical_bytes)?;
        let mut raw = device.run(|| device.library.alloc_device_buffer(raw_bytes, tag))?;
        let interior = match cuteafd_core::aligned_device::aligned_64k_interior(
            raw.ptr as usize,
            raw.bytes,
            logical_bytes,
        ) {
            Ok(interior) => interior,
            Err(err) => {
                if let Err(free_err) = device.run(|| device.library.free_device_buffer(&mut raw)) {
                    tracing::error!(error = %free_err, "freeing 64 KiB aligned device allocation during alignment rollback");
                }
                return Err(anyhow::anyhow!("64 KiB interior alignment failed: {err}"));
            }
        };
        let buffer = CuteafdDeviceBuffer {
            ptr: interior.interior_ptr as *mut std::ffi::c_void,
            bytes: interior.logical_bytes,
            ..raw
        };
        Ok(Self {
            device,
            buffer,
            backing: None,
            aligned: Some(AlignedBacking { raw, logical_bytes }),
            weight_id: None,
            arena_registration: None,
            external: false,
        })
    }

    /// GPUDirect dma-buf exportable device allocation on `device` holding `tag` (RFC #425 R2 B2):
    /// over-allocates by one host page (`dmabuf_overalloc_bytes`) so `self.buffer` exposes a
    /// host-page-aligned interior `[interior_ptr, interior_ptr + align_up(logical_bytes, 4 KiB))`
    /// strictly inside the raw `cudaMalloc` backing. `Drop`, `tag()`, and `inventory()` all operate
    /// on the exact raw backing recorded in `memory_ledger` (`other_bytes == 0`).
    #[track_caller]
    pub fn dmabuf_exportable(device: Device<'a>, logical_bytes: usize, tag: super::Tag) -> Result<Self> {
        let page_bytes = crate::shared::prefix::remote_copy::dmabuf_export_align()?;
        let raw_bytes = super::dmabuf_raw_bytes_for_align(logical_bytes, page_bytes)?;
        Self::dmabuf_exportable_exact_raw(device, logical_bytes, raw_bytes, tag)
    }

    /// GPUDirect dma-buf exportable device allocation with an explicit raw physical allocation
    /// byte count `raw_bytes` (must be `>= dmabuf_overalloc_bytes(logical_bytes, 4 KiB)`, e.g.
    /// `logical_bytes + DMABUF_AFFINE_OVERALLOC_BYTES` for linear page-scaled KV pools).
    ///
    /// Guarantees `self.buffer` is 4 KiB-aligned in both base pointer and length while
    /// `self.raw_buffer().bytes == raw_bytes` reconciles byte-for-byte against linear planner
    /// `ByteCurve`s (`other_bytes == 0`).
    #[track_caller]
    pub fn dmabuf_exportable_exact_raw(
        device: Device<'a>,
        logical_bytes: usize,
        raw_bytes: usize,
        tag: super::Tag,
    ) -> Result<Self> {
        let _site = cuteafd_ffi::memory_ledger::allocation_site(std::panic::Location::caller());
        let page_bytes = crate::shared::prefix::remote_copy::dmabuf_export_align()?;
        let min_raw = super::dmabuf_raw_bytes_for_align(logical_bytes, page_bytes)?;
        ensure!(
            raw_bytes >= min_raw,
            "dmabuf_exportable_exact_raw raw_bytes ({raw_bytes}) < required minimum ({min_raw}) for logical_bytes={logical_bytes}"
        );
        let mut raw = device.run(|| device.library.alloc_device_buffer(raw_bytes, tag))?;
        let interior = match cuteafd_core::remote_arena::dmabuf_interior_range(
            raw.ptr as usize,
            raw.bytes,
            logical_bytes,
            page_bytes,
        ) {
            Ok(interior) => interior,
            Err(err) => {
                if let Err(free_err) = device.run(|| device.library.free_device_buffer(&mut raw)) {
                    tracing::error!(error = %free_err, "freeing device-owned dma-buf allocation during alignment rollback");
                }
                return Err(anyhow::anyhow!("dma-buf interior alignment failed: {err}"));
            }
        };
        let buffer = CuteafdDeviceBuffer {
            ptr: interior.interior_ptr as *mut std::ffi::c_void,
            bytes: interior.interior_bytes,
            ..raw
        };
        Ok(Self {
            device,
            buffer,
            backing: None,
            aligned: Some(AlignedBacking { raw, logical_bytes }),
            weight_id: None,
            arena_registration: None,
            external: false,
        })
    }

    /// Underlying physical `cudaMalloc` buffer recorded in `memory_ledger` (differs from
    /// `self.buffer` only for over-allocated aligned interior views).
    pub fn raw_buffer(&self) -> CuteafdDeviceBuffer {
        self.aligned.map_or(self.buffer, |backing| backing.raw)
    }

    /// Outermost physical allocation backing this buffer (or `self.raw_buffer()` when unviewed).
    pub fn backing_buffer(&self) -> CuteafdDeviceBuffer {
        match &self.backing {
            Some(backing) => backing.backing_buffer(),
            None => self.raw_buffer(),
        }
    }

    /// Logical byte request before alignment padding.
    pub fn logical_bytes(&self) -> usize {
        self.aligned.map_or(self.buffer.bytes, |backing| backing.logical_bytes)
    }

    /// Kind and owner of the physical backing (a view reports its arena's).
    pub fn tag(&self) -> Option<super::Tag> {
        match &self.backing {
            Some(backing) => backing.tag(),
            None => cuteafd_ffi::memory_ledger::tag_of(self.raw_buffer().ptr as usize),
        }
    }

    #[track_caller]
    pub(super) fn weight_arena(device: Device<'a>, bytes: usize, id: &str, tag: super::Tag) -> Result<Self> {
        let mut allocation = Self::expert_backing(device, bytes, id, tag)?;
        allocation.weight_id = Some((id.into(), tag.kind));
        Ok(allocation)
    }

    #[track_caller]
    pub(super) fn weight_arena_aligned_64k(device: Device<'a>, view_bytes: usize, id: &str, tag: super::Tag) -> Result<Self> {
        let mut allocation = Self::aligned_64k(device, view_bytes, tag)?;
        allocation.weight_id = Some((id.into(), tag.kind));
        Ok(allocation)
    }

    /// One physical backing: a Spark routed-expert arena takes the process's
    /// borrowed display carveout first (`[carveout | tail]`, fail-open);
    /// everything else is an ordinary device allocation.
    #[track_caller]
    pub(super) fn expert_backing(device: Device<'a>, bytes: usize, id: &str, tag: super::Tag) -> Result<Self> {
        Ok(match carveout_lease(tag, bytes) {
            // One range, carveout first: the arena's layout and views are unchanged.
            Some(lease) => {
                let _site = cuteafd_ffi::memory_ledger::allocation_site(std::panic::Location::caller());
                match device.run(|| device.library.alloc_carveout_device_buffer(bytes, &lease, tag)) {
                    Ok((buffer, tail)) => {
                        let range_bytes = lease.bytes().saturating_add(tail as u64);
                        tracing::info!(arena = id, arena_bytes = bytes, range_bytes,
                            pad_bytes = range_bytes.saturating_sub(bytes as u64),
                            carveout_bytes = lease.bytes(), tail_bytes = tail,
                            attic_version = %lease.version, "expert weight arena backed by the GB10 display carveout");
                        cuteafd_ffi::attic::retain(lease);
                        Self { device, buffer, backing: None, aligned: None, weight_id: None, arena_registration: None, external: false }
                    }
                    Err(error) => {
                        tracing::warn!(arena = id, %error, "spark-attic: mapping the display carveout failed; running without it");
                        cuteafd_ffi::attic::release(lease);
                        Self::new(device, bytes, tag)?
                    }
                }
            }
            None => Self::new(device, bytes, tag)?,
        })
    }

    pub(super) fn register_weight_arena(&mut self, registration: cuteafd_ffi::memory_ledger::fault::ArenaRegistration) {
        self.arena_registration = Some(registration);
    }

    pub fn weight_backing(&self) -> Option<WeightArenaBacking<'_>> {
        if let Some(backing) = &self.backing { return backing.weight_backing(); }
        self.weight_id.as_ref().map(|(id, kind)| WeightArenaBacking { id, buffer: self.raw_buffer(), kind: *kind })
    }

    pub fn inventory(&self, inventory: &mut super::receipts::Inventory<'_>, name: &str) -> Result<()> {
        match self.weight_backing() {
            Some(backing) => inventory.weight_view(name, self.buffer, backing),
            None => inventory.device(name, self.raw_buffer()),
        }
    }

    /// A view retains the physical owner, including on partial-load failures.
    pub fn view(owner: &std::rc::Rc<Self>, offset: usize, bytes: usize) -> Result<Self> {
        ensure!(bytes > 0 && offset.checked_add(bytes).is_some_and(|end| end <= owner.buffer.bytes),
            "device allocation view outside backing");
        let address = (owner.buffer.ptr as usize).checked_add(offset)
            .ok_or_else(|| anyhow::anyhow!("device allocation view address overflow"))?;
        ensure!(address % 256 == 0, "weight arena view requires 256-byte alignment");
        Ok(Self { device: owner.device, buffer: CuteafdDeviceBuffer {
            ptr: address as *mut std::ffi::c_void, bytes, ..owner.buffer }, backing: Some(owner.clone()), aligned: None, weight_id: None, arena_registration: None, external: owner.external })
    }
}
impl Drop for Allocation<'_> {
    fn drop(&mut self) {
        if self.backing.is_some() || self.external { return; }
        if self.device.library.is_quarantined_after_failed_drain() {
            // Match legacy allocations: cudaFree may wait on unproved work.
            return;
        }
        let mut raw = self.raw_buffer();
        if let Err(error) = self.device.run(|| self.device.library.free_device_buffer(&mut raw)) {
            tracing::error!(%error, "freeing device-owned allocation");
        }
        self.buffer.ptr = std::ptr::null_mut();
        self.buffer.bytes = 0;
        if let Some(backing) = &mut self.aligned {
            backing.raw = raw;
        }
    }
}

#[cfg(test)]
mod allocation_lifetime_tests {
    use super::*;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;

    #[test]
    fn dmabuf_exportable_allocations_are_4k_aligned_and_keep_ledger_and_receipts_exact() -> Result<()> {
        use crate::shared::memory::receipts::Inventory;
        use cuteafd_core::memory_layout::Category;
        use cuteafd_core::remote_arena::{dmabuf_aligned_export_bytes, dmabuf_overalloc_bytes};
        use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Lifetime};

        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        let align = crate::shared::prefix::remote_copy::dmabuf_export_align()?;
        let tag = crate::shared::memory::Tag::prefix("test/dmabuf-snapshot");

        for logical in [256usize, 202_752, 2_720_064] {
            let expected_export = dmabuf_aligned_export_bytes(logical, align)?;
            let expected_raw = dmabuf_overalloc_bytes(logical, align)?;
            assert_eq!(super::dmabuf_raw_bytes(logical)?, expected_raw);
            assert_eq!(super::dmabuf_raw_bytes_for_align(logical, align)?, expected_raw);

            let alloc = Allocation::dmabuf_exportable(device, logical, tag)?;
            assert_eq!(alloc.buffer.ptr as usize % align, 0);
            assert_eq!(alloc.buffer.bytes, expected_export);
            assert_eq!(alloc.logical_bytes(), logical);
            assert_eq!(alloc.raw_buffer().bytes, expected_raw);
            assert!(alloc.buffer.ptr as usize >= alloc.raw_buffer().ptr as usize);
            assert!(
                alloc.buffer.ptr as usize + alloc.buffer.bytes
                    <= alloc.raw_buffer().ptr as usize + alloc.raw_buffer().bytes
            );
            assert_eq!(alloc.tag(), Some(tag));
            crate::shared::prefix::remote_copy::validate_dmabuf_export_buffer(alloc.buffer)?;

            let physical = [0];
            let devices = CoordinatorDevices::new(&physical)?;
            let mut inv = Inventory::new(devices, "dmabuf", Lifetime::TARGET, Category::Prefix, "prefix");
            alloc.inventory(&mut inv, "arena")?;
            assert_eq!(inv.receipts.len(), 1);
            assert_eq!(inv.receipts[0].address, alloc.raw_buffer().ptr as u64);
            assert_eq!(inv.receipts[0].allocation.bytes, expected_raw as u64);

            let raw_addr = alloc.raw_buffer().ptr as usize;
            drop(alloc);
            assert_eq!(cuteafd_ffi::memory_ledger::tag_of(raw_addr), None);

            // Also verify `DeviceAllocation::dmabuf_exportable` (used by GLM5 & DeepSeek V4).
            let dev_alloc = crate::shared::memory::DeviceAllocation::dmabuf_exportable(&library, logical, tag)?;
            assert_eq!(dev_alloc.buffer.ptr as usize % align, 0);
            assert_eq!(dev_alloc.buffer.bytes, expected_export);
            assert_eq!(dev_alloc.raw_buffer().bytes, expected_raw);
            assert_eq!(dev_alloc.tag(), Some(tag));
            crate::shared::prefix::remote_copy::validate_dmabuf_export_buffer(dev_alloc.buffer)?;
            let raw_addr = dev_alloc.raw_buffer().ptr as usize;
            drop(dev_alloc);
            assert_eq!(cuteafd_ffi::memory_ledger::tag_of(raw_addr), None);
        }
        Ok(())
    }

    #[test]
    fn aligned_64k_allocations_are_64k_aligned_and_keep_ledger_and_receipts_exact() -> Result<()> {
        use crate::shared::memory::receipts::Inventory;
        use cuteafd_core::aligned_device::{
            aligned_64k_pad, aligned_64k_raw_bytes, DEVICE_ALIGN_2M_BLOCK, DEVICE_ALIGN_64K,
        };
        use cuteafd_core::memory_layout::Category;
        use cuteafd_ffi::memory_ledger::{self, Space};
        use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Lifetime};

        const OWNER: &str = "test-align64k-device";
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        let tag = crate::shared::memory::Tag::workspace("test/align64k-activation");
        let owner_bytes = || {
            memory_ledger::snapshot()
                .by_owner(Space::Device, 0)
                .get(OWNER)
                .copied()
                .unwrap_or(0)
        };

        for logical in [
            256usize,
            10_240,
            65_536,
            131_072,
            655_360,
            DEVICE_ALIGN_2M_BLOCK,
            2 * DEVICE_ALIGN_2M_BLOCK,
            DEVICE_ALIGN_2M_BLOCK + DEVICE_ALIGN_64K,
        ] {
            let expected_raw = aligned_64k_raw_bytes(logical)?;
            assert_eq!(expected_raw, logical + aligned_64k_pad(logical));
            assert_eq!(owner_bytes(), 0);

            let alloc = {
                let _owner = memory_ledger::owner(OWNER);
                Allocation::aligned_64k(device, logical, tag)?
            };
            assert_eq!(alloc.buffer.ptr as usize % DEVICE_ALIGN_64K, 0);
            assert_eq!(alloc.buffer.bytes, logical);
            assert_eq!(alloc.logical_bytes(), logical);
            assert_eq!(alloc.raw_buffer().bytes, expected_raw);
            if aligned_64k_pad(logical) == 0 {
                assert_eq!(alloc.buffer.ptr, alloc.raw_buffer().ptr);
            }
            assert!(alloc.buffer.ptr as usize >= alloc.raw_buffer().ptr as usize);
            assert!(
                alloc.buffer.ptr as usize + alloc.buffer.bytes
                    <= alloc.raw_buffer().ptr as usize + alloc.raw_buffer().bytes
            );
            assert_eq!(alloc.tag(), Some(tag));

            let live = memory_ledger::snapshot();
            assert_eq!(live.by_owner(Space::Device, 0).get(OWNER).copied().unwrap_or(0), expected_raw);
            let (_, untagged) = live.by_kind(Space::Device, 0);
            assert_eq!(untagged, 0);
            let rows = crate::shared::memory_report::reconcile::ledger_owner_rows(&memory_ledger::allocations(), 0);
            assert!(rows.iter().any(|row| row["owner"] == OWNER && row["bytes"] == expected_raw && row["allocations"] == 1));

            let physical = [0];
            let devices = CoordinatorDevices::new(&physical)?;
            let mut inv = Inventory::new(devices, "align64k", Lifetime::TARGET, Category::Workspace, "workspace");
            alloc.inventory(&mut inv, "activation")?;
            assert_eq!(inv.receipts.len(), 1);
            assert_eq!(inv.receipts[0].address, alloc.raw_buffer().ptr as u64);
            assert_eq!(inv.receipts[0].allocation.bytes, expected_raw as u64);

            let raw_addr = alloc.raw_buffer().ptr as usize;
            drop(alloc);
            assert_eq!(memory_ledger::tag_of(raw_addr), None);
            assert_eq!(owner_bytes(), 0);

            // Also verify `DeviceAllocation::aligned_64k` (used by V4.1 standalone & EXL3 workspaces).
            let dev_alloc = {
                let _owner = memory_ledger::owner(OWNER);
                crate::shared::memory::DeviceAllocation::aligned_64k(&library, logical, tag)?
            };
            assert_eq!(dev_alloc.buffer.ptr as usize % DEVICE_ALIGN_64K, 0);
            assert_eq!(dev_alloc.buffer.bytes, logical);
            assert_eq!(dev_alloc.logical_bytes(), logical);
            assert_eq!(dev_alloc.raw_buffer().bytes, expected_raw);
            if aligned_64k_pad(logical) == 0 {
                assert_eq!(dev_alloc.buffer.ptr, dev_alloc.raw_buffer().ptr);
            }
            assert_eq!(dev_alloc.tag(), Some(tag));
            assert_eq!(owner_bytes(), expected_raw);

            let mut dev_inv = Inventory::new(devices, "align64k-dev", Lifetime::TARGET, Category::Workspace, "workspace");
            dev_alloc.inventory(&mut dev_inv, "activation")?;
            assert_eq!(dev_inv.receipts.len(), 1);
            assert_eq!(dev_inv.receipts[0].address, dev_alloc.raw_buffer().ptr as u64);
            assert_eq!(dev_inv.receipts[0].allocation.bytes, expected_raw as u64);

            let raw_addr = dev_alloc.raw_buffer().ptr as usize;
            drop(dev_alloc);
            assert_eq!(memory_ledger::tag_of(raw_addr), None);
            assert_eq!(owner_bytes(), 0);
        }

        // Fail-closed runtime check: if the driver ever returns a non-64 KiB-aligned pointer for a
        // zero-pad 2 MiB-multiple allocation, both allocators return a clear error and free the raw
        // backing without leaking ledger bytes.
        fixture.force_unaligned_2m(&library, true)?;
        {
            let _owner = memory_ledger::owner(OWNER);
            let err = Allocation::aligned_64k(device, DEVICE_ALIGN_2M_BLOCK, tag)
                .err()
                .expect("unaligned 2 MiB Allocation::aligned_64k must fail closed");
            assert!(
                err.to_string().contains("zero-pad device allocation"),
                "unexpected error: {err:#}"
            );
            assert_eq!(owner_bytes(), 0, "failed Allocation::aligned_64k must free raw backing");

            let dev_err = crate::shared::memory::DeviceAllocation::aligned_64k(&library, DEVICE_ALIGN_2M_BLOCK, tag)
                .err()
                .expect("unaligned 2 MiB DeviceAllocation::aligned_64k must fail closed");
            assert!(
                dev_err.to_string().contains("zero-pad device allocation"),
                "unexpected error: {dev_err:#}"
            );
            assert_eq!(owner_bytes(), 0, "failed DeviceAllocation::aligned_64k must free raw backing");
        }
        fixture.force_unaligned_2m(&library, false)?;
        Ok(())
    }

    #[test]
    fn scopes_bind_context_even_when_runtime_reports_the_owner_ordinal() {
        let source = include_str!("device.rs").split("#[cfg(test)]\nmod allocation_lifetime_tests").next().unwrap();
        let enter = source.split("pub fn enter(").nth(1).unwrap().split("pub fn future").next().unwrap();
        assert!(enter.contains("self.library.cuda_set_device(self.id)?;"));
        assert!(!enter.contains("if previous"));
        let run = source.split("pub fn run<T>").nth(1).unwrap().split("pub struct DeviceScope").next().unwrap();
        let bind = run.find("self.library.cuda_set_device(self.id)?;").unwrap();
        let same_ordinal = run.find("if previous == self.id { return work(); }").unwrap();
        assert!(bind < same_ordinal, "same-ordinal work must not bypass primary-context binding");
    }

    fn failed_sync_aborts_before_free(path: &str) -> Result<()> {
        use std::os::unix::process::ExitStatusExt;
        const CHILD: &str = "CUTEAFD_FATAL_SYNC_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let fixture = Fixture::build()?;
            std::fs::write(std::env::var("CUTEAFD_FATAL_SYNC_EVIDENCE")?, fixture.directory().join("events").to_str().unwrap())?;
            let library = fixture.load()?;
            let device = Device { library: &library, id: 0 };
            let allocation = Allocation::new(device, 256, crate::shared::memory::TEST)?;
            let stream = Stream { device, raw: std::ptr::null_mut() };
            fixture.configure_pack(&library, 0, 1)?;
            match path {
                "stream_drop" => drop(stream),
                "wait_cancel" => {
                    let runtime = tokio::runtime::Builder::new_current_thread().build()?;
                    runtime.block_on(async {
                        let mut wait = std::pin::pin!(stream.wait());
                        std::future::poll_fn(|cx| {
                            assert!(wait.as_mut().poll(cx).is_pending());
                            std::task::Poll::Ready(())
                        }).await;
                        drop(wait);
                    });
                }
                _ => {
                    let site = match path {
                        "peer_cancel" => "cancelled peer transfer",
                        "tp2_shared_cancel" => "TP2 shared input upload",
                        "tp2_ffn_cancel" => "TP2 FFN input upload",
                        "tp2_rank_cancel" => "cancelled TP2 rank",
                        "tp2_shared_rank_cancel" => "shared TP2 rank",
                        _ => unreachable!(),
                    };
                    if matches!(path, "tp2_rank_cancel" | "tp2_shared_rank_cancel") { stream.drain_or_abort(site); }
                    else { drop(stream.cancellation_guard(site)); }
                }
            }
            drop(allocation);
            panic!("failed synchronize returned without abort");
        }
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_NATIVE_LIFETIME_FIXTURE_DIR")?);
        std::fs::create_dir_all(&root)?;
        let evidence = root.join(format!("fatal-sync-{}-{path}", std::process::id()));
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", &format!("shared::memory::device::allocation_lifetime_tests::{path}"), "--ignored"])
            .env(CHILD, "1").env("CUTEAFD_FATAL_SYNC_EVIDENCE", &evidence).output()?;
        assert_eq!(output.status.signal(), Some(libc::SIGABRT), "child status={}\nstdout:\n{}\nstderr:\n{}", output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        let events = std::fs::read_to_string(std::fs::read_to_string(evidence)?)?;
        assert_eq!(events, "DS", "abort must precede cudaFree and module unload");
        Ok(())
    }

    macro_rules! failed_sync_test {
        ($name:ident) => {
            #[test]
            #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
            fn $name() -> Result<()> { failed_sync_aborts_before_free(stringify!($name)) }
        };
    }
    failed_sync_test!(stream_drop);
    failed_sync_test!(wait_cancel);
    failed_sync_test!(peer_cancel);
    failed_sync_test!(tp2_rank_cancel);
    failed_sync_test!(tp2_shared_rank_cancel);
    failed_sync_test!(tp2_shared_cancel);
    failed_sync_test!(tp2_ffn_cancel);

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn explicit_drain_error_remains_recoverable() -> Result<()> {
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        let allocation = Allocation::new(device, 256, crate::shared::memory::TEST)?;
        let stream = Stream { device, raw: std::ptr::null_mut() };
        fixture.configure_pack(&library, 0, 1)?;
        assert!(stream.drain().is_err());
        library.quarantine_module_after_failed_drain();
        // Deliberate error handling retains the raw stream as well as storage.
        std::mem::forget(stream);
        drop(allocation);
        drop(library);
        assert_eq!(fixture.events()?, "DS");
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn quarantined_allocation_drop_never_calls_cuda_free() -> Result<()> {
        for quarantined in [false, true] {
            let fixture = Fixture::build()?;
            let library = fixture.load()?;
            let allocation = Allocation::new(Device { library: &library, id: 1 }, 256, crate::shared::memory::TEST)?;
            assert_eq!(library.cuda_get_device()?, 0, "allocation must restore the current device");
            if quarantined { library.quarantine_module_after_failed_drain(); }
            drop(allocation);
            assert_eq!(fixture.events()?, if quarantined { "D" } else { "Dd" });
            assert_eq!(library.cuda_get_device()?, 0, "drop must preserve the current device");
            drop(library);
            assert_eq!(fixture.events()?, if quarantined { "D" } else { "DdU" });
            assert_eq!(fixture.resident()?, quarantined);
        }
        Ok(())
    }
}

pub struct Stream<'a> {
    pub device: Device<'a>,
    pub raw: *mut c_void,
}
impl<'a> Stream<'a> {
    #[track_caller]
    pub fn new(device: Device<'a>) -> Result<Self> {
        let site = std::panic::Location::caller();
        Ok(Self { device, raw: device.run(|| device.library.cuda_stream_create_at(None, site))? })
    }
    #[track_caller]
    pub fn new_named(device: Device<'a>, owner: &'static str) -> Result<Self> {
        let site = std::panic::Location::caller();
        Ok(Self { device, raw: device.run(|| device.library.cuda_stream_create_at(Some(owner), site))? })
    }
    pub(super) fn ready(&self) -> Result<bool> {
        self.device.run(|| unsafe { self.device.library.cuda_stream_query(self.raw) })
    }
    pub fn drain(&self) -> Result<()> {
        self.device.run(|| unsafe { self.device.library.cuda_stream_synchronize(self.raw) })
    }
    /// Copy `dst.len()` bytes from `src` to host memory, ordered after all prior
    /// work on this stream and synchronizing only this stream.
    pub fn copy_d2h(&self, dst: &mut [u8], src: CuteafdDeviceBuffer) -> Result<()> {
        // SAFETY: this Stream owns `self.raw` on `self.device` and enters its device scope.
        self.device.run(|| unsafe { self.device.library.copy_d2h(dst, src, self.raw) })
    }
    /// Destroy this stream explicitly and surface any CUDA teardown error.
    pub fn destroy(self) -> Result<()> {
        let device = self.device;
        let raw = self.raw;
        std::mem::forget(self);
        // SAFETY: `self` exclusively owned `raw` on `device` and will not run `Drop`.
        device.run(|| unsafe { device.library.cuda_stream_destroy(raw) })
    }
    pub fn drain_or_abort(&self, site: &str) {
        crate::shared::decode_graph::fatal_drain(self.drain(), site);
    }
    pub fn cancellation_guard(&self, site: &'static str) -> CancellationDrain<'_, 'a> {
        CancellationDrain { stream: self, complete: false, site }
    }
    /// Completes this stream's queued work for later stages: a host wait
    /// ([`Self::wait`]), or under [`super::chain::deferred`] a chain merge
    /// (later stages join the chain head; no host wait).
    pub async fn complete(&self) -> Result<()> {
        if super::chain::deferred() {
            return self.device.run(|| unsafe { super::chain::finish(self.device.library, self.raw) });
        }
        self.wait().await
    }
    /// Orders this stream after the chain head (no-op outside a chain scope).
    pub fn join_chain(&self) -> Result<()> {
        self.device.run(|| unsafe { super::chain::join(self.device.library, self.raw) })
    }
    /// Retain queued work through cooperative completion or cancellation drain.
    pub async fn wait(&self) -> Result<()> {
        let mut guard = self.cancellation_guard("interrupted device stream");
        while !self.ready()? { tokio::task::yield_now().await; }
        // A completed wait is progress (`wait_policy::Backoff` restarts its spin).
        cuteafd_transport::wait_policy::note_active();
        guard.complete = true;
        Ok(())
    }
}
pub struct CancellationDrain<'s, 'a> {
    stream: &'s Stream<'a>,
    pub complete: bool,
    site: &'static str,
}
impl Drop for CancellationDrain<'_, '_> {
    fn drop(&mut self) {
        if !self.complete { self.stream.drain_or_abort(self.site); }
    }
}
impl Drop for Stream<'_> {
    fn drop(&mut self) {
        self.drain_or_abort("device-owned stream");
        if let Err(error) = self.device.run(|| unsafe { self.device.library.cuda_stream_destroy(self.raw) }) {
            tracing::error!(%error, "destroying device-owned stream");
        }
    }
}

pub struct Event<'a> { pub device: Device<'a>, pub raw: *mut c_void }
impl<'a> Event<'a> {
    /// An ordering edge without timestamp collection.
    pub fn new(device: Device<'a>) -> Result<Self> {
        Ok(Self { device, raw: device.run(|| device.library.cuda_event_create_ordering())? })
    }
    /// A timestamp for an explicitly measured elapsed-time pair.
    pub fn timing(device: Device<'a>) -> Result<Self> {
        Ok(Self { device, raw: device.run(|| device.library.cuda_event_create())? })
    }
    pub fn record(&mut self, producer: &Stream<'a>) -> Result<()> {
        ensure!(self.device.id == producer.device.id
            && std::ptr::eq(self.device.library, producer.device.library), "event producer device mismatch");
        self.device.run(|| unsafe { self.device.library.cuda_event_record(self.raw, producer.raw) })
    }
}
impl Drop for Event<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.device.run(|| unsafe { self.device.library.cuda_event_destroy(self.raw) }) {
            tracing::error!(%error, "destroying device-owned event");
        }
    }
}

/// The widest decode-width peer transfer: a decode lane's 80 rows
/// (`DECODE_LANE_ROWS`, the compiled cover of the 64-row verify width) of a
/// 10240-byte BF16 hidden row. Every decode/verify transfer is at most this;
/// every prefill unit (>= 256 rows, `V41_LIVE_MIN_ROWS`) is wider.
pub const DECODE_PEER_COPY_BYTES: usize = 80 * 10240;

/// Whether a device-ordered peer copy of `bytes` runs as an SM copy on the
/// issuing stream (ordered by its event waits) instead of on a copy engine.
/// Decode-width transfers behind memory-wait streams do: a copy-engine copy
/// queued behind an unmet memory wait parks that engine and head-of-line
/// blocks every other copy on it (Engram uploads, peer landings). Prefill-width
/// transfers keep the copy engines (prof12: SM copies cost ~1.2 s of GPU0 per
/// 64K prefill on two RTX).
pub fn sm_peer_copy_for(deferred: bool, bytes: usize, decode_lane_bytes: usize) -> bool {
    deferred && bytes <= decode_lane_bytes
}

/// Variant of [`sm_peer_copy_for`] for streams ordered solely by CUDA events
/// (`cudaStreamWaitEvent`, never a device memory wait). Measured on V4.1 max
/// two-lane C16 (`v41-step23-max2-c16-nsys`, `m1` vs `m2`): routing event-only
/// decode peer copies through the copy engine cuts peer transfer time 2.7x
/// (`318.9 -> 116.7 ms`), eliminates correlated 350-650 us `copy_regions` SM
/// stalls (`359.3 -> 58.2 us` avg, `429.0 -> 11.6 us` p50), improves `HTOD`/
/// `DTOD` copy latency (`1.0 -> 0.6 us` / `3.0 -> 1.4 us`, zero lane parking),
/// and lifts C16 throughput `+10.3%` (`746.4 -> 823.3 tok/s`).
pub fn sm_peer_copy_for_stream(
    deferred: bool,
    event_only: bool,
    bytes: usize,
    decode_lane_bytes: usize,
) -> bool {
    !event_only && sm_peer_copy_for(deferred, bytes, decode_lane_bytes)
}

/// Same-device handoff behind an upstream device wait. Decode-sized payloads
/// use SM reads on the consumer stream rather than park a shared copy engine.
///
/// # Safety
/// Both admitted buffers and stream survive completion, and stream order covers
/// every source writer and destination reader/rewrite.
pub unsafe fn copy_device_ordered(library: &NativeLibrary, destination: CuteafdDeviceBuffer,
    source: CuteafdDeviceBuffer, bytes: usize, stream: *mut c_void) -> Result<()> {
    ensure!(destination.device_id == source.device_id && bytes <= destination.bytes && bytes <= source.bytes,
        "device-ordered copy exceeds admitted same-device buffers");
    if bytes == 0 || destination.ptr == source.ptr { return Ok(()); }
    if sm_peer_copy_for(true, bytes, DECODE_PEER_COPY_BYTES) {
        // SAFETY: caller retains both regions; the issuing stream orders all readers.
        unsafe { library.sm_copy_regions(&[(destination.ptr, source.ptr.cast_const(), bytes as u64)], stream) }
    } else {
        // SAFETY: caller retains both regions, as for the existing wide copy path.
        unsafe { library.copy_d2d_async(destination, source, bytes, stream) }
    }
}

/// Rows form of [`copy_device_ordered`] for zero-waste `*d_live_rows` bucketed
/// decode graphs (`shared::decode_graph`): with a live header it records the
/// shared live row copy (`cuteafd_copy_rows_live_async`), so every replay of
/// a capture at the bucket's `rows` copies only the live rows; a null header is
/// the exact-row [`copy_device_ordered`] of `rows * row_bytes`.
///
/// # Safety
/// As [`copy_device_ordered`]; a non-null `live_rows_ptr` is a device `u32` on
/// the stream's device that outlives every replay of the capture recording it.
pub unsafe fn copy_device_rows_ordered(library: &NativeLibrary, destination: CuteafdDeviceBuffer,
    source: CuteafdDeviceBuffer, row_bytes: usize, rows: usize, live_rows_ptr: *const u32,
    stream: *mut c_void) -> Result<()> {
    let bytes = rows.checked_mul(row_bytes).ok_or_else(|| anyhow::anyhow!("device-ordered row copy extent overflow"))?;
    if live_rows_ptr.is_null() || bytes == 0 || destination.ptr == source.ptr {
        // SAFETY: forwarded caller contract.
        return unsafe { copy_device_ordered(library, destination, source, bytes, stream) };
    }
    // SAFETY: forwarded caller contract; the wrapper checks device, extents and disjointness.
    unsafe { library.copy_rows_live_async(destination, source, row_bytes, rows, live_rows_ptr, stream) }
}

/// Pure routing helper for [`copy_device_ordered_batch`]: validates every entry
/// up front (all-or-nothing on device/extent errors before any launch), skips
/// zero-byte and same-pointer no-ops, batches SM-eligible entries up to
/// [`cuteafd_ffi::peer_exchange::SM_COPY_MAX_REGIONS`], and flushes buffered SM
/// regions before any wide copy-engine transfer and at slice end.
fn dispatch_device_ordered_batch(
    copies: &[(CuteafdDeviceBuffer, CuteafdDeviceBuffer, usize)],
    mut flush_sm: impl FnMut(&[(*mut c_void, *const c_void, u64)]) -> Result<()>,
    mut copy_wide: impl FnMut(CuteafdDeviceBuffer, CuteafdDeviceBuffer, usize) -> Result<()>,
) -> Result<()> {
    for &(destination, source, bytes) in copies {
        ensure!(
            destination.device_id == source.device_id
                && bytes <= destination.bytes
                && bytes <= source.bytes,
            "device-ordered copy exceeds admitted same-device buffers"
        );
    }
    const MAX_REGIONS: usize = cuteafd_ffi::peer_exchange::SM_COPY_MAX_REGIONS;
    let mut pending = [(std::ptr::null_mut(), std::ptr::null(), 0u64); MAX_REGIONS];
    let mut count = 0usize;
    for &(destination, source, bytes) in copies {
        if bytes == 0 || destination.ptr == source.ptr {
            continue;
        }
        if sm_peer_copy_for(true, bytes, DECODE_PEER_COPY_BYTES) {
            pending[count] = (destination.ptr, source.ptr.cast_const(), bytes as u64);
            count += 1;
            if count == MAX_REGIONS {
                let n = count;
                count = 0;
                flush_sm(&pending[..n])?;
            }
        } else {
            if count > 0 {
                let n = count;
                count = 0;
                flush_sm(&pending[..n])?;
            }
            copy_wide(destination, source, bytes)?;
        }
    }
    if count > 0 {
        flush_sm(&pending[..count])?;
    }
    Ok(())
}

/// Batched variant of [`copy_device_ordered`]: validates all entries up front,
/// packs decode-sized same-device copies into up to
/// [`cuteafd_ffi::peer_exchange::SM_COPY_MAX_REGIONS`] regions per
/// `cuteafd_sm_copy_regions` launch, and preserves exact stream order around
/// wider copy-engine transfers.
///
/// # Safety
/// Every admitted buffer and `stream` survive completion, and stream order
/// covers every upstream writer and downstream reader/rewrite. All SM-eligible
/// regions buffered between flushes (up to `SM_COPY_MAX_REGIONS`, including
/// entries separated in `copies` by skipped zero-byte or same-pointer no-ops)
/// execute concurrently in one launch with no ordering between them: no
/// destination may overlap any other entry's source or destination within a
/// flush window, and only wide copy-engine transfers and the end of `copies`
/// act as ordering points.
pub unsafe fn copy_device_ordered_batch(
    library: &NativeLibrary,
    copies: &[(CuteafdDeviceBuffer, CuteafdDeviceBuffer, usize)],
    stream: *mut c_void,
) -> Result<()> {
    dispatch_device_ordered_batch(
        copies,
        |regions| {
            // SAFETY: caller guarantees every non-overlapping region stays live through stream drain.
            unsafe { library.sm_copy_regions(regions, stream) }
        },
        |destination, source, bytes| {
            // SAFETY: caller retains both regions, as for the existing wide copy path.
            unsafe { library.copy_d2d_async(destination, source, bytes, stream) }
        },
    )
}

#[cfg(test)]
mod peer_copy_choice_tests {
    /// Decode-width device-ordered transfers run as SM copies (never parked on
    /// a copy engine behind an unmet wait); prefill-width ones keep the copy
    /// engines; host-ordered passes always use the copy engines.
    #[test]
    fn decode_width_device_ordered_copies_use_sm() {
        use super::{sm_peer_copy_for, DECODE_PEER_COPY_BYTES};
        for deferred in [false, true] {
            for bytes in [0, 10240, 80 * 10240, 80 * 10240 + 1, 256 * 10240, 2752 * 10240] {
                assert_eq!(sm_peer_copy_for(deferred, bytes, DECODE_PEER_COPY_BYTES),
                    deferred && bytes <= 80 * 10240, "V4.1 routing changed at {bytes}");
            }
        }
        // mHC residuals have four BF16 hidden streams per row.
        let glmf_decode = 64 * 4 * 4096 * 2;
        assert!(sm_peer_copy_for(true, glmf_decode, glmf_decode));
        assert!(!sm_peer_copy_for(true, glmf_decode + 1, glmf_decode));
        assert!(!sm_peer_copy_for(true, 2752 * 4096 * 2, glmf_decode));
        assert!(!sm_peer_copy_for(true, 4096 * 4 * 4096 * 2, glmf_decode));
        for row_bytes in [8192, 10240, 12288] {
            assert!(sm_peer_copy_for(true, 80 * row_bytes, 80 * row_bytes));
            assert!(!sm_peer_copy_for(true, 81 * row_bytes, 80 * row_bytes));
        }
        // Event-only streams (PeerTransfer, TP2 FFN) always use the copy engine.
        for deferred in [false, true] {
            for bytes in [0, 10240, DECODE_PEER_COPY_BYTES, DECODE_PEER_COPY_BYTES + 1] {
                assert!(!super::sm_peer_copy_for_stream(deferred, true, bytes, DECODE_PEER_COPY_BYTES));
                assert_eq!(
                    super::sm_peer_copy_for_stream(deferred, false, bytes, DECODE_PEER_COPY_BYTES),
                    sm_peer_copy_for(deferred, bytes, DECODE_PEER_COPY_BYTES),
                );
            }
        }
    }

    #[test]
    fn copy_device_ordered_batch_chunks_orders_skips_and_validates_all_or_nothing() -> anyhow::Result<()> {
        use super::{dispatch_device_ordered_batch, DECODE_PEER_COPY_BYTES};
        use cuteafd_ffi::CuteafdDeviceBuffer;
        use std::ffi::c_void;

        let buf = |addr: usize, bytes: usize, device_id: i32| CuteafdDeviceBuffer {
            ptr: addr as *mut c_void,
            bytes,
            device_id,
            flags: 0,
        };
        let max = cuteafd_ffi::peer_exchange::SM_COPY_MAX_REGIONS;
        assert_eq!(max, 64);

        // 1. Exact 64-region batch flushes in 1 SM launch; 65 regions flush as (64, 1).
        for (total, expected_batches) in [(0usize, vec![]), (1, vec![1]), (64, vec![64]), (65, vec![64, 1]), (129, vec![64, 64, 1])] {
            let copies: Vec<_> = (0..total)
                .map(|i| (buf(0x10_0000 + i * 4096, 4096, 0), buf(0x20_0000 + i * 4096, 4096, 0), 4096))
                .collect();
            let mut sm_batches = Vec::new();
            let mut wide_calls = 0usize;
            dispatch_device_ordered_batch(
                &copies,
                |regions| {
                    sm_batches.push(regions.len());
                    Ok(())
                },
                |_, _, _| {
                    wide_calls += 1;
                    Ok(())
                },
            )?;
            assert_eq!(sm_batches, expected_batches, "total={total}");
            assert_eq!(wide_calls, 0);
        }

        // 2. Wide copy flushes buffered SM regions before executing, and zero-byte / same-ptr
        //    no-ops are skipped without splitting surrounding SM regions.
        #[derive(Debug, PartialEq, Eq)]
        enum Op {
            Sm(Vec<(usize, usize, u64)>),
            Wide(usize, usize, usize),
        }
        let wide_bytes = DECODE_PEER_COPY_BYTES + 16;
        let copies = vec![
            (buf(0x1000, 4096, 0), buf(0x2000, 4096, 0), 1024),        // SM #1
            (buf(0x3000, 4096, 0), buf(0x4000, 4096, 0), 0),           // zero-byte skip
            (buf(0x5000, 4096, 0), buf(0x5000, 4096, 0), 512),         // same-pointer skip
            (buf(0x6000, 4096, 0), buf(0x7000, 4096, 0), 2048),        // SM #2 (coalesced with #1)
            (buf(0x100_0000, wide_bytes, 0), buf(0x200_0000, wide_bytes, 0), wide_bytes), // wide
            (buf(0x8000, 4096, 0), buf(0x9000, 4096, 0), 256),         // SM #3 (after wide)
        ];
        let ops = std::cell::RefCell::new(Vec::new());
        dispatch_device_ordered_batch(
            &copies,
            |regions| {
                ops.borrow_mut().push(Op::Sm(
                    regions.iter().map(|&(d, s, n)| (d as usize, s as usize, n)).collect(),
                ));
                Ok(())
            },
            |dst, src, n| {
                ops.borrow_mut().push(Op::Wide(dst.ptr as usize, src.ptr as usize, n));
                Ok(())
            },
        )?;
        assert_eq!(
            ops.into_inner(),
            vec![
                Op::Sm(vec![(0x1000, 0x2000, 1024), (0x6000, 0x7000, 2048)]),
                Op::Wide(0x100_0000, 0x200_0000, wide_bytes),
                Op::Sm(vec![(0x8000, 0x9000, 256)]),
            ]
        );

        // 3. Only zero-byte and same-pointer entries emit zero launches.
        let noop_calls = std::cell::Cell::new(0usize);
        dispatch_device_ordered_batch(
            &[
                (buf(0x1000, 1024, 0), buf(0x2000, 1024, 0), 0),
                (buf(0x3000, 1024, 0), buf(0x3000, 1024, 0), 512),
            ],
            |_| { noop_calls.set(noop_calls.get() + 1); Ok(()) },
            |_, _, _| { noop_calls.set(noop_calls.get() + 1); Ok(()) },
        )?;
        assert_eq!(noop_calls.get(), 0);

        // 4. Device mismatch and dst/src extent overflows fail closed up front with ZERO launches,
        //    even when preceded by valid SM and wide entries.
        let valid = (buf(0x1000, 4096, 0), buf(0x2000, 4096, 0), 1024);
        let bad_cases = [
            (buf(0x3000, 4096, 0), buf(0x4000, 4096, 1), 1024), // device mismatch
            (buf(0x3000, 512, 0), buf(0x4000, 4096, 0), 1024),  // dst extent overflow
            (buf(0x3000, 4096, 0), buf(0x4000, 512, 0), 1024),  // src extent overflow
        ];
        for bad in bad_cases {
            let launches = std::cell::Cell::new(0usize);
            let err = dispatch_device_ordered_batch(
                &[valid, bad],
                |_| { launches.set(launches.get() + 1); Ok(()) },
                |_, _, _| { launches.set(launches.get() + 1); Ok(()) },
            );
            assert!(err.is_err());
            assert_eq!(launches.get(), 0, "validation must be all-or-nothing before any launch");
        }
        Ok(())
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only negative control: `copy_then_ordered` neither joins nor acquires.
    static SKIP_COPY_ORDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// One transfer direction for one lane; stream and event are allocated at startup.
pub struct PeerTransfer<'a> {
    destination: Stream<'a>,
    ready: Event<'a>,
    /// SM copies for device-ordered passes ([`super::chain::deferred`]).
    sm: Option<cuteafd_ffi::V41PeerCopy<'a>>,
}
impl<'a> PeerTransfer<'a> {
    pub fn new(source: Device<'a>, destination: Device<'a>) -> Result<Self> {
        ensure!(std::ptr::eq(source.library, destination.library) && source.id != destination.id,
            "peer transfer requires distinct devices from one library");
        destination.run(|| destination.library.cuda_enable_peer(source.id))?;
        let stream = Stream::new(destination)?;
        let ready = Event::new(source)?;
        let sm = Some(destination.run(|| destination.library.v41_peer_copy())?);
        Ok(Self { destination: stream, ready, sm })
    }

    /// # Safety
    /// All source writes must be ordered on `producer`; no aliases may access
    /// either allocation incompatibly while this future is live. Allocation and
    /// producer borrows survive until completion or cancellation drains the copy.
    pub async unsafe fn copy(&mut self, source: &Allocation<'a>, destination: &mut Allocation<'a>,
        producer: &Stream<'a>, bytes: usize) -> Result<()> {
        unsafe { self.copy_then(source, destination, producer, bytes, |_, _| Ok(())).await }
    }

    /// # Safety
    /// Same buffer contract as `copy`. `then` enqueues only on the supplied
    /// destination stream; its captured storage must survive completion. The
    /// callback itself is retained until the completion/cancellation drain.
    pub async unsafe fn copy_then(&mut self, source: &Allocation<'a>, destination: &mut Allocation<'a>,
        producer: &Stream<'a>, bytes: usize,
        then: impl FnMut(CuteafdDeviceBuffer, *mut c_void) -> Result<()>) -> Result<()> {
        unsafe { self.copy_then_ordered(source, destination, producer, bytes, None, then).await }
    }
    /// As [`Self::copy_then`]; under device ordering, `guard` (when given)
    /// replaces the join to the whole chain head. The destination stream then
    /// waits only on the producer's event and on the guard: the release of
    /// the last cross-stream reader of what `then` writes (the caller's
    /// write-after-read edge, `row_window::ScratchGuard`). Readers on this
    /// stream (the destination staging) are ordered by the stream.
    /// # Safety
    /// As `copy_then`; with a guard, every reader of `then`'s outputs on other
    /// streams releases the guard after its read.
    pub async unsafe fn copy_then_ordered(&mut self, source: &Allocation<'a>, destination: &mut Allocation<'a>,
        producer: &Stream<'a>, bytes: usize, guard: Option<&super::row_window::ScratchGuard<'a>>,
        mut then: impl FnMut(CuteafdDeviceBuffer, *mut c_void) -> Result<()>) -> Result<()> {
        let library = self.destination.device.library;
        ensure!(source.device.id == self.ready.device.id
            && producer.device.id == source.device.id
            && destination.device.id == self.destination.device.id
            && std::ptr::eq(library, source.device.library)
            && std::ptr::eq(library, destination.device.library)
            && std::ptr::eq(library, producer.device.library)
            && bytes <= source.buffer.bytes && bytes <= destination.buffer.bytes,
            "peer transfer owner or extent mismatch");
        let mut drain = self.destination.cancellation_guard("cancelled peer transfer");
        self.ready.device.run(|| unsafe { library.cuda_event_record(self.ready.raw, producer.raw) })?;
        let deferred = super::chain::deferred();
        // `self.destination` waits on CUDA events only, never a memory wait, so
        // copy-engine peer transfers do not park other lanes' DMA.
        let sm = self.sm.as_ref().filter(|_| sm_peer_copy_for_stream(deferred, true, bytes, DECODE_PEER_COPY_BYTES));
        self.destination.device.run(|| unsafe {
            library.cuda_stream_wait_event(self.destination.raw, self.ready.raw)?;
            // The destination's previous readers precede this write: the
            // caller's guard, or the whole chain head.
            #[cfg(test)]
            let unordered = SKIP_COPY_ORDER.with(|skip| skip.get());
            #[cfg(not(test))]
            let unordered = false;
            match guard {
                _ if unordered => {}
                Some(guard) if deferred => guard.acquire(self.destination.raw)?,
                _ if deferred => super::chain::join(library, self.destination.raw)?,
                _ => {}
            }
            match sm {
                Some(sm) => sm.launch(destination.buffer, source.buffer, bytes, self.destination.raw)?,
                // Device-ordered passes copy on the copy engines too (#815,
                // prof13): this stream waits on events only, never a memory
                // wait, so it holds no other lane's DMA behind it.
                None => library.copy_peer_async(destination.buffer, source.buffer, bytes, self.destination.raw)?,
            }
            then(destination.buffer, self.destination.raw)
        })?;
        if deferred {
            self.destination.device.run(|| unsafe { super::chain::finish(library, self.destination.raw) })?;
            drain.complete = true;
            return Ok(());
        }
        while !self.destination.ready()? { tokio::task::yield_now().await; }
        drain.complete = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and one CUDA GPU"]
    fn ordering_events_wait_without_timestamps_and_timing_events_measure() -> Result<()> {
        // SAFETY: the opt-in path names the matching built native library.
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        lib.cuda_set_device(0)?;
        let device = Device { library: &lib, id: 0 };
        let producer = Stream::new(device)?;
        let consumer = Stream::new(device)?;
        let mut ordered = Event::new(device)?;
        let mut start = Event::timing(device)?;
        let mut end = Event::timing(device)?;
        start.record(&producer)?;
        ordered.record(&producer)?;
        // SAFETY: the recorded event and both streams survive consumer drainage.
        unsafe { lib.cuda_stream_wait_event(consumer.raw, ordered.raw)?; }
        end.record(&consumer)?;
        consumer.drain()?;
        // SAFETY: both timestamps completed through the consumer's ordering wait.
        let elapsed = unsafe { lib.cuda_event_elapsed_ms(start.raw, end.raw)? };
        assert!(elapsed.is_finite() && elapsed >= 0.0);
        // SAFETY: both events completed, but the default event has no timestamp.
        assert!(unsafe { lib.cuda_event_elapsed_ms(ordered.raw, end.raw) }.is_err());
        assert_eq!(lib.cuda_get_device()?, 0);
        Ok(())
    }
    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and two CUDA GPUs"]
    fn device_scoped_futures_restore_poll_and_cancellation_context() -> Result<()> {
        use std::{cell::Cell, rc::Rc, task::Waker};
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        lib.cuda_set_device(0)?;
        let d1 = Device { library: &lib, id: 1 };
        let dropped_on = Rc::new(Cell::new(-1));
        struct Probe<'a> { library: &'a NativeLibrary, dropped_on: Rc<Cell<i32>> }
        impl Drop for Probe<'_> {
            fn drop(&mut self) { self.dropped_on.set(self.library.cuda_get_device().unwrap()); }
        }
        let mut owner = d1.own(|| {
            assert_eq!(lib.cuda_get_device()?,1);
            Ok(Probe { library: &lib, dropped_on: dropped_on.clone() })
        })?;
        assert_eq!(lib.cuda_get_device()?,0);
        let mut context = TaskContext::from_waker(Waker::noop());
        let future = d1.future(async {
            assert_eq!(lib.cuda_get_device()?,1);
            let _guard = Probe { library: &lib, dropped_on: dropped_on.clone() };
            let _stream = LoadStream { library: &lib, raw: lib.cuda_stream_create()? };
            tokio::task::yield_now().await;
            assert_eq!(lib.cuda_get_device()?,1);
            Ok(())
        });
        let mut future = Box::pin(future);
        assert!(future.as_mut().poll(&mut context).is_pending());
        assert_eq!(lib.cuda_get_device()?,0);
        drop(future);
        assert_eq!(dropped_on.get(),1);
        assert_eq!(lib.cuda_get_device()?,0);
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        let d0 = Device { library: &lib, id: 0 };
        runtime.block_on(async {
            tokio::try_join!(d0.future(async {
                for _ in 0..8 { assert_eq!(lib.cuda_get_device()?,0); tokio::task::yield_now().await; }
                Ok(())
            }), d1.future(async {
                for _ in 0..8 { assert_eq!(lib.cuda_get_device()?,1); tokio::task::yield_now().await; }
                Ok(())
            }))?;
            Ok::<_,anyhow::Error>(())
        })?;
        owner.get_mut().dropped_on.set(-1);
        drop(owner);
        assert_eq!(dropped_on.get(),1);
        assert_eq!(lib.cuda_get_device()?,0);
        Ok(())
    }
    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB, libcudart.so.13 and two CUDA devices"]
    fn cancelled_peer_chain_drains_before_releasing_borrows() -> Result<()> {
        use std::future::Future;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::task::{Context, Poll, Waker};
        struct RuntimeLibrary(*mut c_void);
        impl Drop for RuntimeLibrary {
            fn drop(&mut self) { unsafe { libc::dlclose(self.0); } }
        }
        unsafe extern "C" fn hold(data: *mut c_void) {
            let release = unsafe { &*data.cast::<AtomicBool>() };
            while !release.load(Ordering::Acquire) { std::thread::yield_now(); }
        }
        let cuda = RuntimeLibrary(unsafe { libc::dlopen(c"libcudart.so.13".as_ptr(), libc::RTLD_NOW) });
        ensure!(!cuda.0.is_null(), "CUDA runtime library unavailable");
        let symbol = unsafe { libc::dlsym(cuda.0, c"cudaLaunchHostFunc".as_ptr()) };
        ensure!(!symbol.is_null(), "CUDA callback API unavailable");
        let launch: unsafe extern "C" fn(*mut c_void, unsafe extern "C" fn(*mut c_void), *mut c_void) -> i32 =
            unsafe { std::mem::transmute(symbol) };
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        lib.cuda_set_device(0)?;
        let d0 = Device { library: &lib, id: 0 };
        let d1 = Device { library: &lib, id: 1 };
        let source = Allocation::new(d0, 4096, crate::shared::memory::TEST)?;
        let mut destination = Allocation::new(d1, 4096, crate::shared::memory::TEST)?;
        let output = Allocation::new(d1, 4096, crate::shared::memory::TEST)?;
        let producer = Stream::new(d0)?;
        let independent = Stream::new(d1)?;
        let mut transfer = PeerTransfer::new(d0, d1)?;
        lib.copy_h2d(source.buffer, &[73u8; 4096])?;
        let release = AtomicBool::new(false);
        // Always release during unwinding, before any stream owner drains.
        struct Release<'a>(&'a AtomicBool);
        impl Drop for Release<'_> { fn drop(&mut self) { self.0.store(true, Ordering::Release); } }
        let _release = Release(&release);
        ensure!(unsafe { launch(producer.raw, hold, (&release as *const AtomicBool).cast_mut().cast()) } == 0,
            "could not stall producer");
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        let _entered = runtime.enter();
        let mut future = Box::pin(unsafe { transfer.copy_then(&source, &mut destination, &producer, 4096,
            |copied, stream| lib.copy_d2d_async(output.buffer, copied, 4096, stream)) });
        // On assertion failure release before the future's cancellation guard.
        let _unwind_release = Release(&release);
        let mut context = Context::from_waker(Waker::noop());
        assert!(matches!(future.as_mut().poll(&mut context), Poll::Pending));
        assert_eq!(lib.cuda_get_device()?, 0);
        assert!(independent.ready()?);
        assert!(!release.load(Ordering::Acquire));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(50));
                release.store(true, Ordering::Release);
            });
            drop(future);
            // Without cancellation draining, Drop returns while the gate is held.
            assert!(release.load(Ordering::Acquire));
        });
        assert!(producer.ready()?);
        assert_eq!(lib.cuda_get_device()?, 0);
        let mut bytes = [0u8; 4096];
        d1.run(|| lib.copy_d2h_quiescent(&mut bytes, output.buffer))?;
        assert_eq!(bytes, [73u8; 4096]);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and two CUDA devices"]
    fn peer_owners_restore_device_and_copy_independent_lanes() -> Result<()> {
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        lib.cuda_set_device(0)?;
        let a = Device { library: &lib, id: 0 };
        let b = Device { library: &lib, id: 1 };
        let failed: Result<()> = b.run(|| anyhow::bail!("deliberate error"));
        assert!(failed.is_err());
        assert_eq!(lib.cuda_get_device()?, 0);
        const BYTES: usize = 1024 * 1024;
        let source_a = Allocation::new(a, BYTES, crate::shared::memory::TEST)?;
        let source_b = Allocation::new(b, BYTES, crate::shared::memory::TEST)?;
        let mut target_a = Allocation::new(a, BYTES, crate::shared::memory::TEST)?;
        let mut target_b = Allocation::new(b, BYTES, crate::shared::memory::TEST)?;
        let producer_a = Stream::new(a)?;
        let producer_b = Stream::new(b)?;
        let mut ab = PeerTransfer::new(a, b)?;
        let mut ba = PeerTransfer::new(b, a)?;
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        for seed in [13u8, 127, 241] {
            let input_a: Vec<u8> = (0..BYTES).map(|i| (i as u8).wrapping_add(seed)).collect();
            let input_b: Vec<u8> = input_a.iter().map(|v| !v).collect();
            a.run(|| lib.copy_h2d(source_a.buffer, &input_a))?;
            b.run(|| lib.copy_h2d(source_b.buffer, &input_b))?;
            runtime.block_on(async {
                let (x, y) = tokio::join!(
                    unsafe { ab.copy(&source_a, &mut target_b, &producer_a, BYTES) },
                    unsafe { ba.copy(&source_b, &mut target_a, &producer_b, BYTES) });
                x?; y?;
                Ok::<_, anyhow::Error>(())
            })?;
            assert_eq!(lib.cuda_get_device()?, 0);
            let mut output = vec![0u8; BYTES];
            a.run(|| lib.copy_d2h_quiescent(&mut output, target_a.buffer))?;
            assert_eq!(output, input_b);
            b.run(|| lib.copy_d2h_quiescent(&mut output, target_b.buffer))?;
            assert_eq!(output, input_a);
        }
        drop((ab, ba, producer_a, producer_b, source_a, source_b, target_a, target_b));
        assert_eq!(lib.cuda_get_device()?, 0);
        Ok(())
    }

    /// Hunt A 1E: a guarded peer transfer's `then` write waits for the last
    /// cross-stream reader of its output (released on that reader's chain),
    /// without joining the writer's whole chain head. Negative control: with
    /// no ordering, the write overtakes the held reader.
    fn guarded_copy_waits_for_the_output_reader(ordered: bool) -> Result<()> {
        use crate::shared::memory::chain::StageChain;
        use crate::shared::memory::row_window::ScratchGuard;
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        lib.cuda_set_device(0)?;
        let (d0, d1) = (Device { library: &lib, id: 0 }, Device { library: &lib, id: 1 });
        let source = Allocation::new(d0, 4096, crate::shared::memory::TEST)?;
        let mut staging = Allocation::new(d1, 4096, crate::shared::memory::TEST)?;
        let out = Allocation::new(d1, 4096, crate::shared::memory::TEST)?;
        let check = Allocation::new(d1, 4096, crate::shared::memory::TEST)?;
        let (producer, reader) = (Stream::new(d0)?, Stream::new(d1)?);
        let mut transfer = PeerTransfer::new(d0, d1)?;
        let guard = ScratchGuard::new(&lib, &[0, 1])?;
        lib.copy_h2d(source.buffer, &[2u8; 4096])?;
        d1.run(|| lib.copy_h2d(out.buffer, &[1u8; 4096]))?;
        let written = d1.run(|| lib.cuda_event_create_ordering())?;
        let chains = [StageChain::on_devices(&lib, &[0, 1])?, StageChain::on_devices(&lib, &[0, 1])?];
        for chain in &chains { chain.set_device_order(true); }
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        lib.cuda_device_synchronize()?;
        let gate = d1.run(|| unsafe { cuteafd_ffi::test_support::CudaStreamGate::new(&lib, reader.raw) })?;
        // Unit A: the reader of `out` (held), joined into A's chain, then released.
        runtime.block_on(chains[0].handle().scope(async { d1.run(|| unsafe {
            super::chain::join(&lib, reader.raw)?;
            lib.copy_d2d_async(check.buffer, out.buffer, 4096, reader.raw)?;
            super::chain::finish(&lib, reader.raw)?;
            guard.release()
        }) }))?;
        // Unit B: the guarded transfer overwrites `out` in `then`.
        SKIP_COPY_ORDER.with(|skip| skip.set(!ordered));
        let queued = runtime.block_on(chains[1].handle().scope(async { unsafe {
            transfer.copy_then_ordered(&source, &mut staging, &producer, 4096, Some(&guard), |copied, stream| {
                lib.copy_d2d_async(out.buffer, copied, 4096, stream)?;
                lib.cuda_event_record(written, stream)
            }).await
        } }));
        SKIP_COPY_ORDER.with(|skip| skip.set(false));
        queued?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(if ordered { 2 } else { 30 });
        let mut done = false;
        while std::time::Instant::now() < deadline {
            if d1.run(|| unsafe { lib.cuda_event_query(written) })? { done = true; break; }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        drop(gate);
        for chain in &chains { chain.drain()?; }
        lib.cuda_device_synchronize()?;
        let mut seen = vec![0u8; 4096];
        d1.run(|| lib.copy_d2h_quiescent(&mut seen, check.buffer))?;
        d1.run(|| unsafe { lib.cuda_event_destroy(written) })?;
        assert_eq!(done, !ordered, "the guarded write {} while the reader was held", if done { "completed" } else { "stayed pending" });
        assert_eq!(seen[0], if ordered { 1 } else { 2 }, "the reader saw {} data", if seen[0] == 2 { "the overwrite's" } else { "its own" });
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and two CUDA GPUs"]
    fn guarded_peer_transfer_waits_for_its_output_reader() -> Result<()> { guarded_copy_waits_for_the_output_reader(true) }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and two CUDA GPUs"]
    fn unordered_peer_transfer_overwrites_a_held_reader() -> Result<()> { guarded_copy_waits_for_the_output_reader(false) }
}
