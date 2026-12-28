//! Registered shared mappings for push delivery. No device bytes live here.
use crate::{CuteafdHostBuffer, NativeLibrary};
use anyhow::{ensure, Context, Result};
use libloading::Symbol;
use std::{
    ffi::{c_void, CString},
    os::fd::{AsFd, BorrowedFd, FromRawFd, OwnedFd},
};

pub const DEFAULT_SLOT_BYTES: usize = 1024 * 1024;
pub const DEFAULT_SLOTS: usize = 128;

pub struct RegisteredRing<'a> {
    library: &'a NativeLibrary,
    tag: crate::memory_ledger::Tag,
    fd: OwnedFd,
    ptr: *mut c_void,
    bytes: usize,
    slots: usize,
    slot_bytes: usize,
    device: i32,
    registered: bool,
}
impl<'a> RegisteredRing<'a> {
    /// What [`Self::new`] registers.
    pub fn registered_bytes(slots: usize, slot_bytes: usize) -> Result<usize> {
        ensure!(
            (1..=4096).contains(&slots)
                && slot_bytes >= 4096
                && slot_bytes <= DEFAULT_SLOT_BYTES
                && slot_bytes % 4096 == 0,
            "invalid RDMA push ring geometry"
        );
        slots.checked_mul(slot_bytes).context("push ring size overflow")
    }

    /// `tag` names what the pushed bytes are staged for (`Staging`, owner such
    /// as `experts/spark-push-ring`); the registered mapping is recorded under
    /// it as host-registered memory and retired after a successful unregister.
    #[track_caller]
    pub fn new(library: &'a NativeLibrary, slots: usize, slot_bytes: usize,
        tag: crate::memory_ledger::Tag) -> Result<Self> {
        let bytes = Self::registered_bytes(slots, slot_bytes)?;
        let _diagnostic_guard = crate::memory_ledger::load_diagnostic::host_request(bytes, tag, crate::memory_ledger::Space::Host)?;
        let name = CString::new("weight-push")?;
        // SAFETY: valid NUL-terminated name; ownership of the new fd is transferred once.
        let fd = unsafe {
            libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
        };
        ensure!(fd >= 0, "memfd_create: {}", std::io::Error::last_os_error());
        // SAFETY: successful memfd_create returned a newly owned descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        use std::os::fd::AsRawFd;
        // SAFETY: owned fd, bounded nonzero extent; sealing prevents remote resize.
        ensure!(
            unsafe { libc::ftruncate(fd.as_raw_fd(), bytes as libc::off_t) } == 0,
            "ring ftruncate failed"
        );
        // SAFETY: sealing resize does not prevent shared payload writes.
        ensure!(
            unsafe {
                libc::fcntl(
                    fd.as_raw_fd(),
                    libc::F_ADD_SEALS,
                    libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL,
                )
            } == 0,
            "ring sealing failed"
        );
        // SAFETY: file has the requested extent and remains owned through unmapping.
        let device = library.cuda_get_device()?;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        ensure!(ptr != libc::MAP_FAILED, "ring mmap failed");
        let mut ring = Self {
            library,
            tag,
            fd,
            ptr,
            bytes,
            slots,
            slot_bytes,
            device,
            registered: false,
        };
        type Register = unsafe extern "C" fn(*mut c_void, usize, u32, *const std::ffi::c_char) -> i32;
        let owner = CString::new(tag.owner).context("push ring owner contains NUL")?;
        // SAFETY: native registration accepts this live shared mapping; the
        // owner string lives through the synchronous call.
        let trace = crate::memory_ledger::physical_observation::Span::begin(library,
            "push-ring-register", Some(tag), Some(bytes), Some(ptr as usize));
        let status = unsafe {
            let register: Symbol<Register> = library.lib.get(b"cuteafd_register_host_mapping")?;
            register(ptr, bytes, tag.kind.as_raw(), owner.as_ptr())
        };
        library.status_to_result("cuteafd_register_host_mapping", status)?;
        ring.registered = true;
        crate::memory_ledger::record_tagged(crate::memory_ledger::Space::Host, -1, ptr as usize, bytes, tag);
        if let Some(trace) = trace { trace.complete(None); }
        Ok(ring)
    }
    /// What the registered mapping was recorded as.
    pub fn tag(&self) -> crate::memory_ledger::Tag { self.tag }
    pub fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
    pub fn slots(&self) -> usize {
        self.slots
    }
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }
    pub fn belongs_to(&self, library: &NativeLibrary, device: i32) -> bool {
        std::ptr::eq(self.library, library) && self.device == device
    }
    /// Read a slot whose Filled credit the caller owns.
    ///
    /// # Safety
    /// The producer must not write this slot until all references and queued
    /// copies end. The caller must retain its credit until then.
    pub unsafe fn slot(&self, index: u32, len: u32) -> Result<&[u8]> {
        ensure!(
            (index as usize) < self.slots && len as usize == self.slot_bytes,
            "invalid Filled slot extent"
        );
        // SAFETY: checked slot is inside the mapped extent; Filled transfers write ownership.
        Ok(unsafe {
            std::slice::from_raw_parts(
                self.ptr.cast::<u8>().add(index as usize * self.slot_bytes),
                len as usize,
            )
        })
    }
    pub fn payload(&self, index: u32, offset: usize, bytes: usize) -> Result<CuteafdHostBuffer> {
        ensure!(
            (index as usize) < self.slots
                && offset
                    .checked_add(bytes)
                    .is_some_and(|n| n <= self.slot_bytes),
            "ring payload outside slot"
        );
        // SAFETY: checked range is inside this registered mapping retained by the consumer.
        Ok(CuteafdHostBuffer {
            ptr: unsafe {
                self.ptr
                    .cast::<u8>()
                    .add(index as usize * self.slot_bytes + offset)
                    .cast()
            },
            bytes,
            flags: 1,
        })
    }
}
fn release_push_ring_mapping(
    ptr: *mut c_void,
    bytes: usize,
    unmap: impl FnOnce(*mut c_void, usize) -> libc::c_int,
) -> libc::c_int {
    let addr = ptr as usize;
    let pending = crate::memory_ledger::begin_free(addr);
    let rc = unmap(ptr, bytes);
    if rc != 0 {
        pending.restore();
        tracing::error!(
            error = %std::io::Error::last_os_error(),
            ptr = format_args!("{addr:#x}"),
            bytes,
            "munmap failed releasing push ring mapping"
        );
    } else {
        pending.commit();
    }
    rc
}

/// A live host mapping page-locked for CUDA (`cudaHostRegister`), owned by someone else.
/// `unregister` gives the page lock up; dropping it without that keeps the lock for the
/// process, which is right whenever a copy into the mapping may still run.
pub struct RegisteredHostMapping<'a> {
    library: &'a NativeLibrary,
    ptr: *mut c_void,
}

impl<'a> RegisteredHostMapping<'a> {
    /// Fails with CUDA's error if the registration is refused.
    ///
    /// # Safety
    /// `ptr..ptr + bytes` stays mapped until `unregister` returned, or for the process.
    pub unsafe fn register(library: &'a NativeLibrary, ptr: *mut c_void, bytes: usize, tag: crate::memory_ledger::Tag) -> Result<Self> {
        type Register = unsafe extern "C" fn(*mut c_void, usize, u32, *const std::ffi::c_char) -> i32;
        let owner = CString::new(tag.owner).context("owner contains NUL")?;
        // SAFETY: the caller's contract; the owner string lives through the call.
        let status = unsafe {
            let register: Symbol<Register> = library.lib.get(b"cuteafd_register_host_mapping")?;
            register(ptr, bytes, tag.kind.as_raw(), owner.as_ptr())
        };
        library.status_to_result("cuteafd_register_host_mapping", status)?;
        Ok(Self { library, ptr })
    }

    /// # Safety
    /// No CUDA copy into or out of the mapping is queued or running.
    pub unsafe fn unregister(self) -> Result<()> {
        type Unregister = unsafe extern "C" fn(*mut c_void) -> i32;
        // SAFETY: the library exposes this native ABI signature; the caller's contract.
        let status = unsafe {
            let unregister: Symbol<Unregister> = self.library.lib.get(b"cuteafd_unregister_host_mapping")?;
            unregister(self.ptr)
        };
        self.library.status_to_result("cuteafd_unregister_host_mapping", status)
    }
}

impl Drop for RegisteredRing<'_> {
    fn drop(&mut self) {
        if self.library.is_quarantined_after_failed_drain() {
            return;
        }
        if self.registered {
            let result = (|| -> Result<()> {
                type Unregister = unsafe extern "C" fn(*mut c_void) -> i32;
                // Resolve before changing devices, including the missing-symbol path.
                // SAFETY: the library exposes this native ABI signature.
                let unregister: Symbol<Unregister> =
                    unsafe { self.library.lib.get(b"cuteafd_unregister_host_mapping")? };
                let previous = self.library.cuda_get_device()?;
                self.library.cuda_set_device(self.device)?;
                // SAFETY: all queued copies must have drained before the ring is dropped.
                let trace = crate::memory_ledger::physical_observation::Span::begin(self.library,
                    "push-ring-unregister", Some(self.tag), Some(self.bytes), Some(self.ptr as usize));
                let status = unsafe { unregister(self.ptr) };
                let result = self
                    .library
                    .status_to_result("cuteafd_unregister_host_mapping", status);
                if result.is_ok() { if let Some(trace) = trace { trace.complete(None); } } else { drop(trace); }
                self.library.cuda_set_device(previous)?;
                result
            })();
            if let Err(error) = result {
                tracing::error!(%error, "retaining registered push mapping");
                return;
            }
            // SAFETY: unique mapping owner, no registration or queued accesses remain.
            let _ = release_push_ring_mapping(self.ptr, self.bytes, |ptr, bytes| unsafe {
                libc::munmap(ptr, bytes)
            });
            return;
        }
        // SAFETY: unique mapping owner, registration never succeeded so no ledger entry exists.
        unsafe {
            libc::munmap(self.ptr, self.bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_library_lifetime_fixture::Fixture;
    use std::os::fd::AsRawFd;

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn mapping_seals_bounds_and_device_restoration() -> Result<()> {
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        for (slots, bytes) in [
            (0, 4096),
            (4097, 4096),
            (1, 4095),
            (1, 8193),
            (1, 2 * DEFAULT_SLOT_BYTES),
        ] {
            assert!(RegisteredRing::new(&library, slots, bytes, crate::memory_ledger::TEST).is_err());
        }
        library.cuda_set_device(1)?;
        let ring = RegisteredRing::new(&library, 2, 4096, crate::memory_ledger::TEST)?;
        assert!(ring.belongs_to(&library, 1));
        assert!(!ring.belongs_to(&library, 0));
        // SAFETY: valid descriptor, querying its immutable resize seals.
        let seals = unsafe { libc::fcntl(ring.fd().as_raw_fd(), libc::F_GET_SEALS) };
        assert_eq!(
            seals & (libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL),
            libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL
        );
        // SAFETY: no producer has this fd; both slots remain exclusively owned here.
        unsafe {
            assert_eq!(ring.slot(0, 4096)?.len(), 4096);
            assert!(ring.slot(2, 4096).is_err());
            assert!(ring.slot(0, 4095).is_err());
        }
        assert!(ring.payload(0, 4095, 2).is_err());
        library.cuda_set_device(0)?;
        drop(ring);
        assert_eq!(library.cuda_get_device()?, 0);
        assert_eq!(fixture.events()?, "Gg");
        Ok(())
    }

    /// The registered mapping is recorded under the ring's tag as host
    /// registration and leaves the ledger only after a successful unregister.
    #[test]
    fn registered_ring_records_its_tag_and_retires_after_unregister() -> Result<()> {
        use crate::memory_ledger::{self, Space, Tag};
        let _ledger = memory_ledger::test_guard();
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let tag = Tag::staging("test/push-ring");
        let ring = RegisteredRing::new(&library, 2, 4096, tag)?;
        assert_eq!(ring.tag(), tag);
        let address = ring.payload(0, 0, 1)?.ptr as usize;
        assert_eq!(memory_ledger::tag_of(address), Some(tag));
        let host = |snapshot: &memory_ledger::Snapshot| snapshot.rows.iter()
            .filter(|row| row.key.space == Space::Host && row.key.tag == tag).map(|row| row.bytes).sum::<usize>();
        assert_eq!(host(&memory_ledger::snapshot()), 8192);
        drop(ring);
        assert_eq!(host(&memory_ledger::snapshot()), 0);
        Ok(())
    }

    #[test]
    fn release_push_ring_mapping_preserves_recycled_address_allocated_during_unmap() {
        use crate::memory_ledger::{self, AllocationAudit, AllocationEvent, Space, Tag};
        let _ledger = memory_ledger::test_guard();
        let addr = 0x7b00_3000_0000usize;
        let old_tag = Tag::staging("test/push-ring-old");
        let new_tag = Tag::staging("test/push-ring-recycled");
        let old_bytes = 8192;
        let new_bytes = 16384;
        let before = memory_ledger::current_bytes(Space::Host, -1);
        let audit = AllocationAudit::begin();
        memory_ledger::record_tagged(Space::Host, -1, addr, old_bytes, old_tag);
        assert_eq!(memory_ledger::current_bytes(Space::Host, -1), before + old_bytes);

        let rc = release_push_ring_mapping(addr as *mut c_void, old_bytes, |_ptr, _len| {
            // While `munmap` is in flight, the mapping stays counted in totals until
            // commit or observed address reuse.
            assert_eq!(memory_ledger::current_bytes(Space::Host, -1), before + old_bytes);
            // Simulate a concurrent mapping receiving the exact recycled address before
            // `RegisteredRing::drop` finishes.
            memory_ledger::record_tagged(Space::Host, -1, addr, new_bytes, new_tag);
            0
        });
        assert_eq!(rc, 0);
        assert_eq!(memory_ledger::current_bytes(Space::Host, -1), before + new_bytes);
        assert_eq!(memory_ledger::tag_of(addr), Some(new_tag));

        memory_ledger::record_released(addr);
        assert_eq!(memory_ledger::current_bytes(Space::Host, -1), before);

        let history = audit.finish();
        let events = history.events.into_iter().filter(|e| match e {
            AllocationEvent::Allocated(r)
            | AllocationEvent::Freed(r)
            | AllocationEvent::Enriched(r)
            | AllocationEvent::UnobservedRelease(r) => r.address == addr,
        }).collect::<Vec<_>>();
        assert!(!events.iter().any(|e| matches!(e, AllocationEvent::UnobservedRelease(_))));
        let summary = events.iter().map(|e| match e {
            AllocationEvent::Allocated(r) => ("alloc", r.bytes, r.key.tag),
            AllocationEvent::Freed(r) => ("free", r.bytes, r.key.tag),
            AllocationEvent::Enriched(r) => ("enrich", r.bytes, r.key.tag),
            AllocationEvent::UnobservedRelease(r) => ("unobserved", r.bytes, r.key.tag),
        }).collect::<Vec<_>>();
        assert_eq!(
            summary,
            vec![
                ("alloc", old_bytes, old_tag),
                ("free", old_bytes, old_tag),
                ("alloc", new_bytes, new_tag),
                ("free", new_bytes, new_tag),
            ]
        );
    }

    #[test]
    fn release_push_ring_mapping_restores_ledger_entry_when_munmap_fails() {
        use crate::memory_ledger::{self, AllocationAudit, AllocationEvent, Space, Tag};
        let _ledger = memory_ledger::test_guard();
        let addr = 0x7b00_3010_0000usize;
        let tag = Tag::staging("test/push-ring-fail-unmap");
        let bytes = 8192;
        let before = memory_ledger::current_bytes(Space::Host, -1);
        let audit = AllocationAudit::begin();
        memory_ledger::record_tagged(Space::Host, -1, addr, bytes, tag);

        let rc = release_push_ring_mapping(addr as *mut c_void, bytes, |_ptr, _len| -1);
        assert_eq!(rc, -1);
        assert_eq!(memory_ledger::current_bytes(Space::Host, -1), before + bytes);
        assert_eq!(memory_ledger::tag_of(addr), Some(tag));

        // Succeeding retry commits the pending free cleanly.
        let rc = release_push_ring_mapping(addr as *mut c_void, bytes, |_ptr, _len| 0);
        assert_eq!(rc, 0);
        assert_eq!(memory_ledger::current_bytes(Space::Host, -1), before);
        assert_eq!(memory_ledger::tag_of(addr), None);

        let history = audit.finish();
        let freed_count = history.events.iter().filter(|e| {
            matches!(e, AllocationEvent::Freed(r) if r.address == addr)
        }).count();
        assert_eq!(freed_count, 1);
    }
}
