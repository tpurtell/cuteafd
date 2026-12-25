//! Production CUDA Driver VMM elastic KV slab pool bindings
//! (`native/shared/include/cuteafd_elastic_vmm.h`) plus a mockable [`VmmBackend`]
//! trait and step-level fault-injection state machine ([`SteppedElasticVmmPool`])
//! for exhaustive CPU verification without a GPU.

use crate::{
    memory_ledger, CuteafdDeviceBuffer, CuteafdStatus, NativeLibrary, CUTEAFD_STATUS_OK,
    CUTEAFD_STATUS_VMM_VA_HOLE_FAIL_STOP, DEVICE_BUFFER_FLAG_VMM_ELASTIC,
};
use anyhow::{anyhow, Context, Result};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use thiserror::Error;

/// Minimum supported elastic VMM slab size (16 MiB; Track 2 proved 2 MiB is 6-8x slower).
pub const MIN_ELASTIC_SLAB_BYTES: usize = 16 << 20;

/// Bitmask flags matching `cuteafd_elastic_vmm_flags_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ElasticVmmFlags(pub u64);

impl ElasticVmmFlags {
    pub const NONE: Self = Self(0);
    /// Test-only: skip mapping `dummy_zero_handle` behind lent KV VA slabs so any stray primary
    /// read immediately faults. Exempted in `verify_no_kv_va_holes` ONLY when this flag is set.
    pub const TEST_UNMAPPED_LENT_TRAP: Self = Self(1 << 0);
    /// Disable contiguous `cuMemSetAccess` coalescing.
    pub const NO_COALESCE_ACCESS: Self = Self(1 << 1);
    /// Disable single-range `cuMemUnmap(sidecar_va, slot_bytes)`.
    pub const NO_SINGLE_RANGE_UNMAP: Self = Self(1 << 2);
    /// Test-only: enable step-level fault injection in C++.
    pub const TEST_FAULT_INJECT: Self = Self(1 << 3);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Identifies one physical slab `(plane, slab)` across `1..R` primary KV virtual planes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct SlabId {
    pub plane: u32,
    pub slab: u32,
}

/// Explicit per-slab step state matching `cuteafd_elastic_vmm_slab_state_t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[repr(i32)]
pub enum SlabState {
    /// Mapped to primary KV VA (`PROT_READWRITE`) AND confirmed zero-scrubbed.
    KvRw = 0,
    /// Transiently unmapped from primary KV VA.
    KvUnmapped = 1,
    /// Primary KV VA backed by confirmed `dummy_zero_handle` (`PROT_READ`).
    DummyRo = 2,
    /// Lent to a sidecar slot (`PROT_READWRITE`); primary KV VA has confirmed `DummyRo`
    /// (or test-only unmapped trap).
    SidecarRw = 3,
    /// Transiently unmapped from sidecar VA during reclaim.
    SidecarUnmapped = 4,
    /// Remapped to primary KV VA (`PROT_READWRITE`), awaiting confirmed zero-scrub sync.
    /// NEVER safe to expose to primary readers or host restores.
    KvDirtyRw = 5,
    /// Permanently quarantined; primary KV VA backed by confirmed `dummy_zero_handle` (`PROT_READ`).
    QuarantinedDummyRo = 6,
    /// FATAL: primary KV VA lacks confirmed zero-scrubbed `KvRw` and lacks confirmed `DummyRo`.
    UnbackedHole = 7,
}

impl SlabState {
    pub fn from_raw(raw: i32) -> Result<Self> {
        match raw {
            0 => Ok(Self::KvRw),
            1 => Ok(Self::KvUnmapped),
            2 => Ok(Self::DummyRo),
            3 => Ok(Self::SidecarRw),
            4 => Ok(Self::SidecarUnmapped),
            5 => Ok(Self::KvDirtyRw),
            6 => Ok(Self::QuarantinedDummyRo),
            7 => Ok(Self::UnbackedHole),
            other => Err(anyhow!("unknown elastic VMM slab state code {other}")),
        }
    }
}

/// All 12 primitive VMM + zero-scrub steps covered by mockable [`VmmBackend`] and
/// step-level fault injection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[repr(i32)]
pub enum VmmStep {
    Fence = 1,
    UnmapKv = 2,
    MapDummy = 3,
    AccessDummy = 4,
    MapSidecar = 5,
    AccessSidecar = 6,
    UnmapSidecar = 7,
    UnmapDummy = 8,
    MapKv = 9,
    AccessKv = 10,
    ZeroScrubEnqueue = 11,
    ZeroScrubSync = 12,
}

impl VmmStep {
    pub const ALL: [Self; 12] = [
        Self::Fence,
        Self::UnmapKv,
        Self::MapDummy,
        Self::AccessDummy,
        Self::MapSidecar,
        Self::AccessSidecar,
        Self::UnmapSidecar,
        Self::UnmapDummy,
        Self::MapKv,
        Self::AccessKv,
        Self::ZeroScrubEnqueue,
        Self::ZeroScrubSync,
    ];
}

/// Typed errors returned by elastic VMM operations, distinguishing recoverable sidecar-fault
/// errors (with verified zero KV VA holes) from fatal primary fail-stop VA holes.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ElasticVmmError {
    #[error("invalid elastic VMM argument: {0}")]
    InvalidArgument(String),
    #[error("elastic VMM CUDA unavailable: {0}")]
    CudaUnavailable(String),
    #[error("elastic VMM pre-op stream fence failed (0 VMM mappings changed): {0}")]
    FenceFailed(String),
    #[error("elastic VMM step {step:?} failed ({detail}); quarantined_slabs={}", quarantined_slabs.len())]
    StepFailed {
        step: VmmStep,
        detail: String,
        quarantined_slabs: Vec<SlabId>,
    },
    #[error("elastic VMM native {op} failed ({detail}); quarantined_slabs={}", quarantined_slabs.len())]
    NativeStepFailed {
        op: &'static str,
        detail: String,
        quarantined_slabs: Vec<SlabId>,
    },
    #[error("elastic VMM zero-scrub failed ({detail}); quarantined_slabs={}", quarantined_slabs.len())]
    ZeroScrubFailed {
        step: VmmStep,
        detail: String,
        quarantined_slabs: Vec<SlabId>,
    },
    #[error("FATAL elastic VMM primary KV VA hole fail-stop ({detail}); unbacked_slabs={unbacked_slabs:?}")]
    VaHoleFailStop {
        detail: String,
        unbacked_slabs: Vec<SlabId>,
    },
    #[error("elastic VMM native error (status={status}): {detail}")]
    Native { status: CuteafdStatus, detail: String },
}

impl ElasticVmmError {
    pub fn is_fail_stop(&self) -> bool {
        matches!(self, Self::VaHoleFailStop { .. })
    }

    pub fn quarantined_slabs(&self) -> &[SlabId] {
        match self {
            Self::StepFailed {
                quarantined_slabs, ..
            }
            | Self::NativeStepFailed {
                quarantined_slabs, ..
            }
            | Self::ZeroScrubFailed {
                quarantined_slabs, ..
            } => quarantined_slabs,
            _ => &[],
        }
    }
}

/// Device VMM probe output matching `cuteafd_elastic_vmm_probe_t`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ElasticVmmProbe {
    pub device_id: i32,
    pub vmm_supported: bool,
    pub granularity_min: usize,
    pub granularity_recommended: usize,
    pub slab_aligned: bool,
    pub prot_read_cu_result: i32,
    pub prot_read_cu_name: String,
    pub prot_read_supported: bool,
    pub single_range_unmap_supported: bool,
}

#[repr(C)]
pub struct CuteafdElasticVmmPoolOpaque {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawProbe {
    device_id: i32,
    vmm_supported: i32,
    granularity_min: usize,
    granularity_recommended: usize,
    slab_aligned: i32,
    prot_read_cu_result: i32,
    prot_read_cu_name: [c_char; 64],
    prot_read_supported: i32,
    single_range_unmap_supported: i32,
}

type ProbeFn = unsafe extern "C" fn(i32, usize, *mut RawProbe) -> CuteafdStatus;
type CreateFn = unsafe extern "C" fn(
    i32,
    *const usize,
    usize,
    usize,
    *mut c_void,
    *mut *mut CuteafdElasticVmmPoolOpaque,
    *mut CuteafdDeviceBuffer,
) -> CuteafdStatus;
type ReserveSidecarFn = unsafe extern "C" fn(
    *mut CuteafdElasticVmmPoolOpaque,
    u32,
    usize,
    *mut CuteafdDeviceBuffer,
) -> CuteafdStatus;
type LendFn = unsafe extern "C" fn(
    *mut CuteafdElasticVmmPoolOpaque,
    u32,
    *const SlabId,
    usize,
    *const *mut c_void,
    usize,
    *mut c_void,
    u64,
) -> CuteafdStatus;
type ReclaimFn = unsafe extern "C" fn(
    *mut CuteafdElasticVmmPoolOpaque,
    u32,
    *const *mut c_void,
    usize,
    *mut c_void,
    u64,
) -> CuteafdStatus;
type VerifyHolesFn =
    unsafe extern "C" fn(*mut CuteafdElasticVmmPoolOpaque, u64) -> CuteafdStatus;
type DestroyFn = unsafe extern "C" fn(*mut CuteafdElasticVmmPoolOpaque) -> CuteafdStatus;
type DummyVaFn =
    unsafe extern "C" fn(*const CuteafdElasticVmmPoolOpaque, *mut u64) -> CuteafdStatus;
type SlabStateFn =
    unsafe extern "C" fn(*const CuteafdElasticVmmPoolOpaque, u32, u32, *mut i32) -> CuteafdStatus;
type SetDummyFillFn =
    unsafe extern "C" fn(*mut CuteafdElasticVmmPoolOpaque, u8, *mut c_void) -> CuteafdStatus;
type SetFaultInjectFn =
    unsafe extern "C" fn(*mut CuteafdElasticVmmPoolOpaque, i32, u32, i32, u32) -> CuteafdStatus;
type LastErrorFn = unsafe extern "C" fn(*mut c_char, usize) -> CuteafdStatus;

fn native_last_error(library: &NativeLibrary) -> Option<String> {
    // SAFETY: signature matches `cuteafd_elastic_vmm_last_error` in `cuteafd_elastic_vmm.h`.
    unsafe {
        library
            .lib
            .get::<LastErrorFn>(b"cuteafd_elastic_vmm_last_error")
            .ok()
            .and_then(|f| {
                let mut buf = [0u8; 512];
                if f(buf.as_mut_ptr().cast(), buf.len()) == CUTEAFD_STATUS_OK {
                    let s = CStr::from_ptr(buf.as_ptr().cast())
                        .to_string_lossy()
                        .into_owned();
                    (!s.is_empty()).then_some(s)
                } else {
                    None
                }
            })
    }
}

fn check_native_status(
    library: &NativeLibrary,
    action: &str,
    status: CuteafdStatus,
) -> std::result::Result<(), ElasticVmmError> {
    if status == CUTEAFD_STATUS_OK {
        return Ok(());
    }
    let detail = native_last_error(library).unwrap_or_else(|| format!("{action} failed"));
    if status == CUTEAFD_STATUS_VMM_VA_HOLE_FAIL_STOP {
        return Err(ElasticVmmError::VaHoleFailStop {
            detail,
            unbacked_slabs: Vec::new(),
        });
    }
    if status == crate::CUTEAFD_STATUS_CUDA_UNAVAILABLE {
        return Err(ElasticVmmError::CudaUnavailable(detail));
    }
    if status == crate::CUTEAFD_STATUS_INVALID_ARGUMENT {
        return Err(ElasticVmmError::InvalidArgument(detail));
    }
    Err(ElasticVmmError::Native { status, detail })
}

/// Probe device VMM capability through `libcuteafd_native.so`.
pub fn probe_elastic_vmm(
    library: &NativeLibrary,
    device: i32,
    slab_bytes: usize,
) -> Result<ElasticVmmProbe> {
    // SAFETY: symbol matches `cuteafd_elastic_vmm_probe` in `cuteafd_elastic_vmm.h`.
    let probe_fn = unsafe {
        *library
            .lib
            .get::<ProbeFn>(b"cuteafd_elastic_vmm_probe")
            .context("libcuteafd_native.so missing cuteafd_elastic_vmm_probe")?
    };
    let mut raw = RawProbe {
        device_id: device,
        vmm_supported: 0,
        granularity_min: 0,
        granularity_recommended: 0,
        slab_aligned: 0,
        prot_read_cu_result: 0,
        prot_read_cu_name: [0; 64],
        prot_read_supported: 0,
        single_range_unmap_supported: 0,
    };
    // SAFETY: `raw` is a valid out-pointer.
    let status = unsafe { probe_fn(device, slab_bytes, &mut raw) };
    check_native_status(library, "cuteafd_elastic_vmm_probe", status)?;
    let prot_read_cu_name = unsafe {
        CStr::from_ptr(raw.prot_read_cu_name.as_ptr())
            .to_string_lossy()
            .into_owned()
    };
    Ok(ElasticVmmProbe {
        device_id: raw.device_id,
        vmm_supported: raw.vmm_supported != 0,
        granularity_min: raw.granularity_min,
        granularity_recommended: raw.granularity_recommended,
        slab_aligned: raw.slab_aligned != 0,
        prot_read_cu_result: raw.prot_read_cu_result,
        prot_read_cu_name,
        prot_read_supported: raw.prot_read_supported != 0,
        single_range_unmap_supported: raw.single_range_unmap_supported != 0,
    })
}

/// High-level pool driver trait implemented both by [`NativeElasticVmmPool`] (CUDA Driver API)
/// and [`SteppedElasticVmmPool`] (pure-CPU mockable backend with full fault injection).
pub trait ElasticVmmDriver {
    fn device_id(&self) -> i32;
    fn slab_bytes(&self) -> usize;
    fn plane_count(&self) -> usize;
    fn slabs_in_plane(&self, plane: usize) -> usize;
    fn reserve_sidecar(
        &mut self,
        slot_id: u32,
        slot_bytes: usize,
    ) -> std::result::Result<CuteafdDeviceBuffer, ElasticVmmError>;
    fn lend(
        &mut self,
        slot_id: u32,
        slabs: &[SlabId],
        fence_streams: &[*mut c_void],
        zero_scrub_stream: *mut c_void,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError>;
    fn reclaim(
        &mut self,
        slot_id: u32,
        fence_streams: &[*mut c_void],
        zero_scrub_stream: *mut c_void,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError>;
    fn verify_no_kv_va_holes(
        &self,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError>;
    fn slab_state(&self, id: SlabId) -> std::result::Result<SlabState, ElasticVmmError>;
    fn is_slot_faulted(&self, _slot_id: u32) -> bool {
        false
    }
    fn destroy_pool(&mut self) -> std::result::Result<(), ElasticVmmError>;
    /// Disarm pool teardown so dropping the driver will NOT invoke `destroy_pool()` /
    /// `cuteafd_elastic_vmm_destroy()`, leaving GPU VMM memory cleanup safely to OS process exit.
    /// Used by bounded shutdown whenever an unjoined thread, faulted slot, quarantined slab,
    /// unsynced primary stream, or primary VA-hole fail-stop makes live teardown unsafe.
    fn abandon_pool(&mut self);
}

/// Shared internal state for [`NativeElasticVmmPool`] and [`OwnedNativeElasticVmmPool`]
/// so borrowed and `Arc`-owned wrappers stay 100% identical across `lend`, `reclaim`,
/// `is_slot_faulted`, `abandon_pool`, `destroy_pool`, and `Drop`.
struct RawNativeElasticVmmPool {
    raw: *mut CuteafdElasticVmmPoolOpaque,
    device_id: i32,
    slab_bytes: usize,
    kv_bufs: Vec<CuteafdDeviceBuffer>,
    slabs_per_plane: Vec<usize>,
    slot_lent_slabs: BTreeMap<u32, Vec<SlabId>>,
    faulted_slots: BTreeSet<u32>,
    dummy_va: u64,
    destroyed: bool,
    abandoned: bool,
}

impl RawNativeElasticVmmPool {
    fn create(
        library: &NativeLibrary,
        device: i32,
        plane_bytes: &[usize],
        slab_bytes: usize,
        zero_init_stream: *mut c_void,
        kv_tag: memory_ledger::Tag,
        dummy_tag: memory_ledger::Tag,
    ) -> std::result::Result<Self, ElasticVmmError> {
        if plane_bytes.is_empty() {
            return Err(ElasticVmmError::InvalidArgument(
                "plane_bytes must be non-empty".into(),
            ));
        }
        // SAFETY: signatures match `native/shared/include/cuteafd_elastic_vmm.h`.
        let create_fn = unsafe {
            *library
                .lib
                .get::<CreateFn>(b"cuteafd_elastic_vmm_create")
                .map_err(|e| ElasticVmmError::Native {
                    status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
                    detail: format!("missing cuteafd_elastic_vmm_create: {e}"),
                })?
        };
        let dummy_va_fn = unsafe {
            *library
                .lib
                .get::<DummyVaFn>(b"cuteafd_elastic_vmm_dummy_va")
                .map_err(|e| ElasticVmmError::Native {
                    status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
                    detail: format!("missing cuteafd_elastic_vmm_dummy_va: {e}"),
                })?
        };
        let destroy_fn = unsafe {
            *library
                .lib
                .get::<DestroyFn>(b"cuteafd_elastic_vmm_destroy")
                .map_err(|e| ElasticVmmError::Native {
                    status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
                    detail: format!("missing cuteafd_elastic_vmm_destroy: {e}"),
                })?
        };

        struct RawPoolGuard {
            raw: *mut CuteafdElasticVmmPoolOpaque,
            destroy_fn: DestroyFn,
        }
        impl RawPoolGuard {
            fn into_raw(mut self) -> *mut CuteafdElasticVmmPoolOpaque {
                let ptr = self.raw;
                self.raw = std::ptr::null_mut();
                ptr
            }
        }
        impl Drop for RawPoolGuard {
            fn drop(&mut self) {
                if !self.raw.is_null() {
                    // SAFETY: `self.raw` was allocated by `cuteafd_elastic_vmm_create` and has not
                    // been transferred into a live pool wrapper.
                    unsafe {
                        let _ = (self.destroy_fn)(self.raw);
                    }
                }
            }
        }

        let mut raw: *mut CuteafdElasticVmmPoolOpaque = std::ptr::null_mut();
        let mut kv_bufs = vec![CuteafdDeviceBuffer::default(); plane_bytes.len()];
        // SAFETY: `plane_bytes` and `kv_bufs` have identical length `plane_bytes.len()`.
        let status = unsafe {
            create_fn(
                device,
                plane_bytes.as_ptr(),
                plane_bytes.len(),
                slab_bytes,
                zero_init_stream,
                &mut raw,
                kv_bufs.as_mut_ptr(),
            )
        };
        // Guard immediately so no early-error path can leak the native pool or its VAs.
        let raw_guard = RawPoolGuard { raw, destroy_fn };
        check_native_status(library, "cuteafd_elastic_vmm_create", status)?;
        if raw_guard.raw.is_null()
            || kv_bufs
                .iter()
                .any(|b| b.ptr.is_null() || (b.flags & DEVICE_BUFFER_FLAG_VMM_ELASTIC) == 0)
        {
            return Err(ElasticVmmError::Native {
                status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
                detail: "cuteafd_elastic_vmm_create returned null or untagged buffer".into(),
            });
        }

        let mut dummy_va = 0u64;
        // SAFETY: `raw_guard.raw` is a valid newly created pool.
        let dva_status = unsafe { dummy_va_fn(raw_guard.raw, &mut dummy_va) };
        check_native_status(library, "cuteafd_elastic_vmm_dummy_va", dva_status)?;

        for buf in &kv_bufs {
            memory_ledger::record_alloc(
                memory_ledger::Space::Device,
                buf.device_id,
                buf.ptr as usize,
                buf.bytes,
                kv_tag,
            );
        }
        if dummy_va != 0 {
            memory_ledger::record_alloc(
                memory_ledger::Space::Device,
                device,
                dummy_va as usize,
                slab_bytes,
                dummy_tag,
            );
        }

        let slabs_per_plane = plane_bytes.iter().map(|&b| b / slab_bytes).collect();
        Ok(Self {
            raw: raw_guard.into_raw(),
            device_id: device,
            slab_bytes,
            kv_bufs,
            slabs_per_plane,
            slot_lent_slabs: BTreeMap::new(),
            faulted_slots: BTreeSet::new(),
            dummy_va,
            destroyed: false,
            abandoned: false,
        })
    }

    fn set_dummy_fill_for_test(
        &mut self,
        library: &NativeLibrary,
        byte_value: u8,
        stream: *mut c_void,
    ) -> std::result::Result<(), ElasticVmmError> {
        let f = unsafe {
            *library
                .lib
                .get::<SetDummyFillFn>(b"cuteafd_elastic_vmm_set_dummy_fill_for_test")
                .map_err(|e| ElasticVmmError::Native {
                    status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
                    detail: format!("missing cuteafd_elastic_vmm_set_dummy_fill_for_test: {e}"),
                })?
        };
        let status = unsafe { f(self.raw, byte_value, stream) };
        check_native_status(
            library,
            "cuteafd_elastic_vmm_set_dummy_fill_for_test",
            status,
        )
    }

    fn set_fault_inject_for_test(
        &mut self,
        library: &NativeLibrary,
        primary_step: Option<VmmStep>,
        primary_nth_call: u32,
        rollback_step: Option<VmmStep>,
        rollback_nth_call: u32,
    ) -> std::result::Result<(), ElasticVmmError> {
        let f = unsafe {
            *library
                .lib
                .get::<SetFaultInjectFn>(b"cuteafd_elastic_vmm_set_fault_inject_for_test")
                .map_err(|e| ElasticVmmError::Native {
                    status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
                    detail: format!("missing cuteafd_elastic_vmm_set_fault_inject_for_test: {e}"),
                })?
        };
        let status = unsafe {
            f(
                self.raw,
                primary_step.map_or(0, |s| s as i32),
                primary_nth_call,
                rollback_step.map_or(0, |s| s as i32),
                rollback_nth_call,
            )
        };
        check_native_status(
            library,
            "cuteafd_elastic_vmm_set_fault_inject_for_test",
            status,
        )
    }

    fn reserve_sidecar(
        &mut self,
        library: &NativeLibrary,
        slot_id: u32,
        slot_bytes: usize,
    ) -> std::result::Result<CuteafdDeviceBuffer, ElasticVmmError> {
        let f = unsafe {
            *library
                .lib
                .get::<ReserveSidecarFn>(b"cuteafd_elastic_vmm_reserve_sidecar")
                .map_err(|e| ElasticVmmError::Native {
                    status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
                    detail: format!("missing cuteafd_elastic_vmm_reserve_sidecar: {e}"),
                })?
        };
        let mut buf = CuteafdDeviceBuffer::default();
        let status = unsafe { f(self.raw, slot_id, slot_bytes, &mut buf) };
        check_native_status(library, "cuteafd_elastic_vmm_reserve_sidecar", status)?;
        Ok(buf)
    }

    fn lend(
        &mut self,
        library: &NativeLibrary,
        slot_id: u32,
        slabs: &[SlabId],
        fence_streams: &[*mut c_void],
        zero_scrub_stream: *mut c_void,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError> {
        let f = unsafe {
            *library
                .lib
                .get::<LendFn>(b"cuteafd_elastic_vmm_lend")
                .map_err(|e| ElasticVmmError::Native {
                    status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
                    detail: format!("missing cuteafd_elastic_vmm_lend: {e}"),
                })?
        };
        let status = unsafe {
            f(
                self.raw,
                slot_id,
                slabs.as_ptr(),
                slabs.len(),
                fence_streams.as_ptr(),
                fence_streams.len(),
                zero_scrub_stream,
                flags.0,
            )
        };
        match check_native_status(library, "cuteafd_elastic_vmm_lend", status) {
            Ok(()) => {
                self.slot_lent_slabs.insert(slot_id, slabs.to_vec());
                Ok(())
            }
            Err(err) => {
                if err.is_fail_stop() {
                    self.faulted_slots.insert(slot_id);
                    return Err(err);
                }
                if let ElasticVmmError::InvalidArgument(ref detail) = err {
                    if detail.contains("permanently faulted") {
                        self.faulted_slots.insert(slot_id);
                    }
                    return Err(err);
                }
                if matches!(err, ElasticVmmError::CudaUnavailable(_)) {
                    return Err(err);
                }
                let quarantined_slabs: Vec<SlabId> = slabs
                    .iter()
                    .copied()
                    // An unreadable or non-KvRw state is treated as quarantined (fail closed).
                    .filter(|&id| !matches!(self.slab_state(library, id), Ok(SlabState::KvRw)))
                    .collect();
                if !quarantined_slabs.is_empty() {
                    self.faulted_slots.insert(slot_id);
                }
                let detail = match err {
                    ElasticVmmError::Native { status, detail } => {
                        format!("status={status}: {detail}")
                    }
                    other => other.to_string(),
                };
                Err(ElasticVmmError::NativeStepFailed {
                    op: "lend",
                    detail,
                    quarantined_slabs,
                })
            }
        }
    }

    fn reclaim(
        &mut self,
        library: &NativeLibrary,
        slot_id: u32,
        fence_streams: &[*mut c_void],
        zero_scrub_stream: *mut c_void,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError> {
        let f = unsafe {
            *library
                .lib
                .get::<ReclaimFn>(b"cuteafd_elastic_vmm_reclaim")
                .map_err(|e| ElasticVmmError::Native {
                    status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
                    detail: format!("missing cuteafd_elastic_vmm_reclaim: {e}"),
                })?
        };
        let status = unsafe {
            f(
                self.raw,
                slot_id,
                fence_streams.as_ptr(),
                fence_streams.len(),
                zero_scrub_stream,
                flags.0,
            )
        };
        match check_native_status(library, "cuteafd_elastic_vmm_reclaim", status) {
            Ok(()) => {
                self.slot_lent_slabs.remove(&slot_id);
                Ok(())
            }
            Err(err) => {
                if err.is_fail_stop() {
                    self.slot_lent_slabs.remove(&slot_id);
                    self.faulted_slots.insert(slot_id);
                    return Err(err);
                }
                if matches!(
                    err,
                    ElasticVmmError::InvalidArgument(_) | ElasticVmmError::CudaUnavailable(_)
                ) {
                    return Err(err);
                }
                let slabs = self
                    .slot_lent_slabs
                    .get(&slot_id)
                    .cloned()
                    .unwrap_or_default();
                let all_still_lent = !slabs.is_empty()
                    && slabs
                        .iter()
                        .all(|&id| matches!(self.slab_state(library, id), Ok(SlabState::SidecarRw)));
                let quarantined_slabs = if all_still_lent {
                    // Pre-op fence failure before any VMM unmap; slot still owns its lent slabs.
                    Vec::new()
                } else {
                    self.slot_lent_slabs.remove(&slot_id);
                    let q: Vec<SlabId> = slabs
                        .iter()
                        .copied()
                        // An unreadable or non-KvRw state is treated as quarantined (fail closed).
                        .filter(|&id| !matches!(self.slab_state(library, id), Ok(SlabState::KvRw)))
                        .collect();
                    if !q.is_empty() {
                        self.faulted_slots.insert(slot_id);
                    }
                    q
                };
                let detail = match err {
                    ElasticVmmError::Native { status, detail } => {
                        format!("status={status}: {detail}")
                    }
                    other => other.to_string(),
                };
                Err(ElasticVmmError::NativeStepFailed {
                    op: "reclaim",
                    detail,
                    quarantined_slabs,
                })
            }
        }
    }

    fn verify_no_kv_va_holes(
        &self,
        library: &NativeLibrary,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError> {
        let f = unsafe {
            *library
                .lib
                .get::<VerifyHolesFn>(b"cuteafd_elastic_vmm_verify_no_kv_va_holes")
                .map_err(|e| ElasticVmmError::Native {
                    status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
                    detail: format!("missing cuteafd_elastic_vmm_verify_no_kv_va_holes: {e}"),
                })?
        };
        let status = unsafe { f(self.raw, flags.0) };
        check_native_status(
            library,
            "cuteafd_elastic_vmm_verify_no_kv_va_holes",
            status,
        )
    }

    fn slab_state(
        &self,
        library: &NativeLibrary,
        id: SlabId,
    ) -> std::result::Result<SlabState, ElasticVmmError> {
        let f = unsafe {
            *library
                .lib
                .get::<SlabStateFn>(b"cuteafd_elastic_vmm_slab_state")
                .map_err(|e| ElasticVmmError::Native {
                    status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
                    detail: format!("missing cuteafd_elastic_vmm_slab_state: {e}"),
                })?
        };
        let mut raw_state = 0i32;
        let status = unsafe { f(self.raw, id.plane, id.slab, &mut raw_state) };
        check_native_status(library, "cuteafd_elastic_vmm_slab_state", status)?;
        SlabState::from_raw(raw_state).map_err(|e| ElasticVmmError::Native {
            status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
            detail: e.to_string(),
        })
    }

    fn destroy_pool(&mut self, library: &NativeLibrary) -> std::result::Result<(), ElasticVmmError> {
        if self.destroyed || self.raw.is_null() {
            self.destroyed = true;
            return Ok(());
        }
        let pending_kvs: Vec<_> = self
            .kv_bufs
            .iter()
            .map(|b| memory_ledger::begin_free(b.ptr as usize))
            .collect();
        let pending_dummy =
            (self.dummy_va != 0).then(|| memory_ledger::begin_free(self.dummy_va as usize));
        let destroy_fn = unsafe {
            *library
                .lib
                .get::<DestroyFn>(b"cuteafd_elastic_vmm_destroy")
                .map_err(|e| ElasticVmmError::Native {
                    status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
                    detail: format!("missing cuteafd_elastic_vmm_destroy: {e}"),
                })?
        };
        let raw = self.raw;
        self.raw = std::ptr::null_mut();
        self.destroyed = true;
        let status = unsafe { destroy_fn(raw) };
        if status == CUTEAFD_STATUS_OK {
            for p in pending_kvs {
                p.commit();
            }
            if let Some(d) = pending_dummy {
                d.commit();
            }
            Ok(())
        } else {
            for p in pending_kvs {
                p.restore();
            }
            if let Some(d) = pending_dummy {
                d.restore();
            }
            check_native_status(library, "cuteafd_elastic_vmm_destroy", status)
        }
    }

    fn abandon_pool(&mut self) {
        if !self.destroyed {
            self.abandoned = true;
            self.destroyed = true;
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Production CUDA Driver VMM elastic KV slab pool backed by `libcuteafd_native.so`.
///
/// Physical slabs are recorded once in `memory_ledger` (each primary KV plane under `kv_tag`,
/// plus the single `slab_bytes` `dummy_zero_handle` under `dummy_tag`); pre-reserved sidecar VAs
/// charge 0 extra physical VRAM while Cold.
pub struct NativeElasticVmmPool<'a> {
    library: &'a NativeLibrary,
    inner: RawNativeElasticVmmPool,
}

impl<'a> NativeElasticVmmPool<'a> {
    pub fn create(
        library: &'a NativeLibrary,
        device: i32,
        plane_bytes: &[usize],
        slab_bytes: usize,
        zero_init_stream: *mut c_void,
        kv_tag: memory_ledger::Tag,
        dummy_tag: memory_ledger::Tag,
    ) -> std::result::Result<Self, ElasticVmmError> {
        let inner = RawNativeElasticVmmPool::create(
            library,
            device,
            plane_bytes,
            slab_bytes,
            zero_init_stream,
            kv_tag,
            dummy_tag,
        )?;
        Ok(Self { library, inner })
    }

    pub fn is_abandoned(&self) -> bool {
        self.inner.abandoned
    }

    pub fn kv_buffers(&self) -> &[CuteafdDeviceBuffer] {
        &self.inner.kv_bufs
    }

    pub fn dummy_va(&self) -> u64 {
        self.inner.dummy_va
    }

    pub fn set_dummy_fill_for_test(
        &mut self,
        byte_value: u8,
        stream: *mut c_void,
    ) -> std::result::Result<(), ElasticVmmError> {
        self.inner
            .set_dummy_fill_for_test(self.library, byte_value, stream)
    }

    pub fn set_fault_inject_for_test(
        &mut self,
        primary_step: Option<VmmStep>,
        primary_nth_call: u32,
        rollback_step: Option<VmmStep>,
        rollback_nth_call: u32,
    ) -> std::result::Result<(), ElasticVmmError> {
        self.inner.set_fault_inject_for_test(
            self.library,
            primary_step,
            primary_nth_call,
            rollback_step,
            rollback_nth_call,
        )
    }
}

impl ElasticVmmDriver for NativeElasticVmmPool<'_> {
    fn device_id(&self) -> i32 {
        self.inner.device_id
    }

    fn slab_bytes(&self) -> usize {
        self.inner.slab_bytes
    }

    fn plane_count(&self) -> usize {
        self.inner.kv_bufs.len()
    }

    fn slabs_in_plane(&self, plane: usize) -> usize {
        self.inner.slabs_per_plane[plane]
    }

    fn reserve_sidecar(
        &mut self,
        slot_id: u32,
        slot_bytes: usize,
    ) -> std::result::Result<CuteafdDeviceBuffer, ElasticVmmError> {
        self.inner
            .reserve_sidecar(self.library, slot_id, slot_bytes)
    }

    fn lend(
        &mut self,
        slot_id: u32,
        slabs: &[SlabId],
        fence_streams: &[*mut c_void],
        zero_scrub_stream: *mut c_void,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError> {
        self.inner.lend(
            self.library,
            slot_id,
            slabs,
            fence_streams,
            zero_scrub_stream,
            flags,
        )
    }

    fn reclaim(
        &mut self,
        slot_id: u32,
        fence_streams: &[*mut c_void],
        zero_scrub_stream: *mut c_void,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError> {
        self.inner.reclaim(
            self.library,
            slot_id,
            fence_streams,
            zero_scrub_stream,
            flags,
        )
    }

    fn verify_no_kv_va_holes(
        &self,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError> {
        self.inner.verify_no_kv_va_holes(self.library, flags)
    }

    fn slab_state(&self, id: SlabId) -> std::result::Result<SlabState, ElasticVmmError> {
        self.inner.slab_state(self.library, id)
    }

    fn is_slot_faulted(&self, slot_id: u32) -> bool {
        self.inner.faulted_slots.contains(&slot_id)
    }

    fn destroy_pool(&mut self) -> std::result::Result<(), ElasticVmmError> {
        self.inner.destroy_pool(self.library)
    }

    fn abandon_pool(&mut self) {
        self.inner.abandon_pool();
    }
}

impl Drop for NativeElasticVmmPool<'_> {
    fn drop(&mut self) {
        if !self.inner.abandoned {
            let _ = self.inner.destroy_pool(self.library);
        }
    }
}

/// `'static` `Arc<NativeLibrary>`-owned variant of [`NativeElasticVmmPool`] so a primary engine's
/// `ElasticVmmCoordinator` can be installed directly as a `Box<dyn SlabReclaimer>` inside
/// `PrefixCache` without any lifetime casts or unsafe transmutation.
pub struct OwnedNativeElasticVmmPool {
    library: std::sync::Arc<NativeLibrary>,
    inner: RawNativeElasticVmmPool,
}

impl OwnedNativeElasticVmmPool {
    pub fn create(
        library: std::sync::Arc<NativeLibrary>,
        device: i32,
        plane_bytes: &[usize],
        slab_bytes: usize,
        zero_init_stream: *mut c_void,
        kv_tag: memory_ledger::Tag,
        dummy_tag: memory_ledger::Tag,
    ) -> std::result::Result<Self, ElasticVmmError> {
        let inner = RawNativeElasticVmmPool::create(
            &library,
            device,
            plane_bytes,
            slab_bytes,
            zero_init_stream,
            kv_tag,
            dummy_tag,
        )?;
        Ok(Self { library, inner })
    }

    pub fn is_abandoned(&self) -> bool {
        self.inner.abandoned
    }

    pub fn kv_buffers(&self) -> &[CuteafdDeviceBuffer] {
        &self.inner.kv_bufs
    }

    pub fn dummy_va(&self) -> u64 {
        self.inner.dummy_va
    }

    pub fn set_dummy_fill_for_test(
        &mut self,
        byte_value: u8,
        stream: *mut c_void,
    ) -> std::result::Result<(), ElasticVmmError> {
        self.inner
            .set_dummy_fill_for_test(&self.library, byte_value, stream)
    }

    pub fn set_fault_inject_for_test(
        &mut self,
        primary_step: Option<VmmStep>,
        primary_nth_call: u32,
        rollback_step: Option<VmmStep>,
        rollback_nth_call: u32,
    ) -> std::result::Result<(), ElasticVmmError> {
        self.inner.set_fault_inject_for_test(
            &self.library,
            primary_step,
            primary_nth_call,
            rollback_step,
            rollback_nth_call,
        )
    }
}

impl ElasticVmmDriver for OwnedNativeElasticVmmPool {
    fn device_id(&self) -> i32 {
        self.inner.device_id
    }

    fn slab_bytes(&self) -> usize {
        self.inner.slab_bytes
    }

    fn plane_count(&self) -> usize {
        self.inner.kv_bufs.len()
    }

    fn slabs_in_plane(&self, plane: usize) -> usize {
        self.inner.slabs_per_plane[plane]
    }

    fn reserve_sidecar(
        &mut self,
        slot_id: u32,
        slot_bytes: usize,
    ) -> std::result::Result<CuteafdDeviceBuffer, ElasticVmmError> {
        self.inner
            .reserve_sidecar(&self.library, slot_id, slot_bytes)
    }

    fn lend(
        &mut self,
        slot_id: u32,
        slabs: &[SlabId],
        fence_streams: &[*mut c_void],
        zero_scrub_stream: *mut c_void,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError> {
        self.inner.lend(
            &self.library,
            slot_id,
            slabs,
            fence_streams,
            zero_scrub_stream,
            flags,
        )
    }

    fn reclaim(
        &mut self,
        slot_id: u32,
        fence_streams: &[*mut c_void],
        zero_scrub_stream: *mut c_void,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError> {
        self.inner.reclaim(
            &self.library,
            slot_id,
            fence_streams,
            zero_scrub_stream,
            flags,
        )
    }

    fn verify_no_kv_va_holes(
        &self,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError> {
        self.inner.verify_no_kv_va_holes(&self.library, flags)
    }

    fn slab_state(&self, id: SlabId) -> std::result::Result<SlabState, ElasticVmmError> {
        self.inner.slab_state(&self.library, id)
    }

    fn is_slot_faulted(&self, slot_id: u32) -> bool {
        self.inner.faulted_slots.contains(&slot_id)
    }

    fn destroy_pool(&mut self) -> std::result::Result<(), ElasticVmmError> {
        self.inner.destroy_pool(&self.library)
    }

    fn abandon_pool(&mut self) {
        self.inner.abandon_pool();
    }
}

impl Drop for OwnedNativeElasticVmmPool {
    fn drop(&mut self) {
        if !self.inner.abandoned {
            let _ = self.inner.destroy_pool(&self.library);
        }
    }
}

// ================================================================================================
// Mockable VMM Backend Trait + Step-Level State Machine for Exhaustive CPU Fault-Injection Tests
// ================================================================================================

/// Primitive CUDA Driver VMM & zero-scrub operations exercised by [`SteppedElasticVmmPool`].
/// Every single method maps 1-to-1 to a [`VmmStep`] so CPU tests can inject faults at any step.
pub trait VmmBackend {
    fn reserve_sidecar_va(
        &mut self,
        slot_id: u32,
        slot_bytes: usize,
    ) -> std::result::Result<u64, String>;
    fn fence(&mut self, streams: &[*mut c_void]) -> std::result::Result<(), String>;
    fn unmap_kv(&mut self, slab: SlabId) -> std::result::Result<(), String>;
    fn map_dummy(&mut self, slab: SlabId) -> std::result::Result<(), String>;
    fn access_dummy(&mut self, slab: SlabId) -> std::result::Result<(), String>;
    fn map_sidecar(
        &mut self,
        slot_id: u32,
        slot_slab_idx: usize,
        slab: SlabId,
    ) -> std::result::Result<(), String>;
    fn access_sidecar(&mut self, slot_id: u32) -> std::result::Result<(), String>;
    fn unmap_sidecar_range(
        &mut self,
        slot_id: u32,
        slab_count: usize,
    ) -> std::result::Result<(), String>;
    fn unmap_sidecar_slab(
        &mut self,
        slot_id: u32,
        slot_slab_idx: usize,
    ) -> std::result::Result<(), String>;
    fn unmap_dummy(&mut self, slab: SlabId) -> std::result::Result<(), String>;
    fn map_kv(&mut self, slab: SlabId) -> std::result::Result<(), String>;
    fn access_kv(&mut self, slab: SlabId) -> std::result::Result<(), String>;
    fn zero_scrub_enqueue(
        &mut self,
        slab: SlabId,
        stream: *mut c_void,
    ) -> std::result::Result<(), String>;
    fn zero_scrub_sync(&mut self, stream: *mut c_void) -> std::result::Result<(), String>;
    /// Best-effort drain of queued async memsets on `stream` before unmapping VAs on an error path
    /// (mirrors C++ `(void)cudaStreamSynchronize(scrub_stream)` prior to `cuMemUnmap`).
    fn drain_zero_scrub_best_effort(&mut self, stream: *mut c_void) {
        let _ = self.zero_scrub_sync(stream);
    }
    fn destroy_backend(&mut self) -> std::result::Result<(), String>;
    fn abandon_backend(&mut self) {}
}

#[derive(Debug, Clone)]
struct SteppedSlabRecord {
    state: SlabState,
    kv_mapped: bool,
    kv_dummy_ro_confirmed: bool,
    test_unmapped_trap: bool,
    owner_slot: Option<u32>,
}

#[derive(Debug, Clone)]
struct SteppedSidecarSlot {
    bytes: usize,
    va: u64,
    faulted: bool,
    sidecar_mapped: Vec<bool>,
    lent_slabs: Vec<SlabId>,
}

/// Pure-Rust elastic VMM state machine mirroring `native/shared/src/elastic_vmm.cc` 1-to-1 over
/// any [`VmmBackend`], enabling exhaustive CPU verification of every VMM step, reverse-order
/// rollback, zero-scrub synchronization, quarantine-to-`DummyRo`, and fail-stop hole detection.
pub struct SteppedElasticVmmPool<B: VmmBackend> {
    backend: B,
    device_id: i32,
    slab_bytes: usize,
    planes: Vec<Vec<SteppedSlabRecord>>,
    sidecars: BTreeMap<u32, SteppedSidecarSlot>,
    destroyed: bool,
    abandoned: bool,
}

impl<B: VmmBackend> SteppedElasticVmmPool<B> {
    pub fn new(
        mut backend: B,
        device_id: i32,
        plane_slabs: &[usize],
        slab_bytes: usize,
        zero_init_stream: *mut c_void,
    ) -> std::result::Result<Self, ElasticVmmError> {
        if slab_bytes < MIN_ELASTIC_SLAB_BYTES || slab_bytes % MIN_ELASTIC_SLAB_BYTES != 0 {
            return Err(ElasticVmmError::InvalidArgument(
                "slab_bytes must be >= 16 MiB and a multiple of 16 MiB".into(),
            ));
        }
        if plane_slabs.is_empty() || plane_slabs.iter().any(|&n| n == 0) {
            return Err(ElasticVmmError::InvalidArgument(
                "plane_slabs must be non-empty with positive counts".into(),
            ));
        }
        // Zero all initial primary KV slabs at creation and sync zero_init_stream (claude #4679).
        let mut planes = Vec::with_capacity(plane_slabs.len());
        let mut enqueued_any = false;
        for (r, &count) in plane_slabs.iter().enumerate() {
            let mut recs = Vec::with_capacity(count);
            for s in 0..count {
                let id = SlabId {
                    plane: r as u32,
                    slab: s as u32,
                };
                if let Err(detail) = backend.zero_scrub_enqueue(id, zero_init_stream) {
                    if enqueued_any {
                        backend.drain_zero_scrub_best_effort(zero_init_stream);
                    }
                    return Err(ElasticVmmError::ZeroScrubFailed {
                        step: VmmStep::ZeroScrubEnqueue,
                        detail,
                        quarantined_slabs: Vec::new(),
                    });
                }
                enqueued_any = true;
                recs.push(SteppedSlabRecord {
                    state: SlabState::KvDirtyRw,
                    kv_mapped: true,
                    kv_dummy_ro_confirmed: false,
                    test_unmapped_trap: false,
                    owner_slot: None,
                });
            }
            planes.push(recs);
        }
        if let Err(detail) = backend.zero_scrub_sync(zero_init_stream) {
            if enqueued_any {
                backend.drain_zero_scrub_best_effort(zero_init_stream);
            }
            return Err(ElasticVmmError::ZeroScrubFailed {
                step: VmmStep::ZeroScrubSync,
                detail,
                quarantined_slabs: Vec::new(),
            });
        }
        for plane in &mut planes {
            for rec in plane {
                rec.state = SlabState::KvRw;
            }
        }
        Ok(Self {
            backend,
            device_id,
            slab_bytes,
            planes,
            sidecars: BTreeMap::new(),
            destroyed: false,
            abandoned: false,
        })
    }

    pub fn is_abandoned(&self) -> bool {
        self.abandoned
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    pub fn sidecar_va(&self, slot_id: u32) -> Option<u64> {
        self.sidecars.get(&slot_id).map(|s| s.va)
    }

    fn rec(&self, id: SlabId) -> &SteppedSlabRecord {
        &self.planes[id.plane as usize][id.slab as usize]
    }

    fn rec_mut(&mut self, id: SlabId) -> &mut SteppedSlabRecord {
        &mut self.planes[id.plane as usize][id.slab as usize]
    }

    fn quarantine_to_dummy_ro(&mut self, id: SlabId) -> bool {
        let already_confirmed = {
            let rec = self.rec(id);
            rec.kv_mapped && rec.kv_dummy_ro_confirmed
        };
        if already_confirmed {
            let rec = self.rec_mut(id);
            rec.state = SlabState::QuarantinedDummyRo;
            rec.test_unmapped_trap = false;
            rec.owner_slot = None;
            return true;
        }
        if self.rec(id).kv_mapped {
            if self.backend.unmap_kv(id).is_err() {
                let rec = self.rec_mut(id);
                rec.state = SlabState::UnbackedHole;
                rec.kv_dummy_ro_confirmed = false;
                rec.owner_slot = None;
                return false;
            }
            let rec = self.rec_mut(id);
            rec.kv_mapped = false;
            rec.kv_dummy_ro_confirmed = false;
            rec.state = SlabState::KvUnmapped;
        }
        if self.backend.map_dummy(id).is_err() {
            let rec = self.rec_mut(id);
            rec.state = SlabState::UnbackedHole;
            rec.kv_dummy_ro_confirmed = false;
            rec.owner_slot = None;
            return false;
        }
        self.rec_mut(id).kv_mapped = true;
        if self.backend.access_dummy(id).is_err() {
            let rec = self.rec_mut(id);
            rec.state = SlabState::UnbackedHole;
            rec.kv_dummy_ro_confirmed = false;
            rec.owner_slot = None;
            return false;
        }
        let rec = self.rec_mut(id);
        rec.kv_dummy_ro_confirmed = true;
        rec.state = SlabState::QuarantinedDummyRo;
        rec.test_unmapped_trap = false;
        rec.owner_slot = None;
        true
    }

    fn rollback_failed_lend(
        &mut self,
        slot_id: u32,
        slabs: &[SlabId],
        sidecar_mapped: &[bool],
        zero_scrub_stream: *mut c_void,
        flags: ElasticVmmFlags,
        failing_step: VmmStep,
        original_detail: String,
    ) -> ElasticVmmError {
        let mut sidecar_still_aliased = vec![false; slabs.len()];
        // 1. Reverse-order unmap any partial sidecar VA mappings first.
        for idx in (0..slabs.len()).rev() {
            if !sidecar_mapped[idx] {
                continue;
            }
            if self.backend.unmap_sidecar_slab(slot_id, idx).is_err() {
                sidecar_still_aliased[idx] = true;
                if let Some(slot) = self.sidecars.get_mut(&slot_id) {
                    slot.sidecar_mapped[idx] = true;
                    slot.faulted = true;
                }
            } else if let Some(slot) = self.sidecars.get_mut(&slot_id) {
                slot.sidecar_mapped[idx] = false;
            }
        }

        // 2. Reverse-order restore primary KV VA for every touched slab.
        let mut restored_to_scrub = Vec::new();
        let mut quarantined = Vec::new();
        for idx in (0..slabs.len()).rev() {
            let id = slabs[idx];
            if self.rec(id).state == SlabState::KvRw && self.rec(id).kv_mapped {
                continue;
            }
            if sidecar_still_aliased[idx] {
                self.quarantine_to_dummy_ro(id);
                quarantined.push(id);
                continue;
            }
            if self.rec(id).kv_mapped {
                if self.backend.unmap_dummy(id).is_err() {
                    let confirmed_dummy = self.rec(id).kv_dummy_ro_confirmed;
                    let rec = self.rec_mut(id);
                    rec.state = if confirmed_dummy {
                        SlabState::QuarantinedDummyRo
                    } else {
                        SlabState::UnbackedHole
                    };
                    rec.owner_slot = None;
                    quarantined.push(id);
                    continue;
                }
                let rec = self.rec_mut(id);
                rec.kv_mapped = false;
                rec.kv_dummy_ro_confirmed = false;
                rec.state = SlabState::KvUnmapped;
            }
            self.rec_mut(id).test_unmapped_trap = false;

            if self.backend.map_kv(id).is_err() {
                self.quarantine_to_dummy_ro(id);
                quarantined.push(id);
                continue;
            }
            self.rec_mut(id).kv_mapped = true;
            if self.backend.access_kv(id).is_err() {
                self.rec_mut(id).state = SlabState::KvDirtyRw;
                self.quarantine_to_dummy_ro(id);
                quarantined.push(id);
                continue;
            }
            let rec = self.rec_mut(id);
            rec.state = SlabState::KvDirtyRw;
            rec.owner_slot = None;
            restored_to_scrub.push(id);
        }

        // 3. Mandatory zero-scrub + sync on EVERY slab restored to KvRw during partial-lend
        // rollback (codex #4680).
        if !restored_to_scrub.is_empty() {
            let mut scrub_ok = true;
            let mut enqueued_any = false;
            for &id in &restored_to_scrub {
                if self.backend.zero_scrub_enqueue(id, zero_scrub_stream).is_err() {
                    scrub_ok = false;
                    break;
                }
                enqueued_any = true;
            }
            if scrub_ok && self.backend.zero_scrub_sync(zero_scrub_stream).is_err() {
                scrub_ok = false;
            }
            if scrub_ok {
                for &id in &restored_to_scrub {
                    self.rec_mut(id).state = SlabState::KvRw;
                }
            } else {
                // Drain queued memsets BEFORE unmapping/remapping to PROT_READ dummy backing.
                if enqueued_any {
                    self.backend.drain_zero_scrub_best_effort(zero_scrub_stream);
                }
                // NEVER expose dirty RW slabs: remap every un-scrubbed slab to DummyRo.
                for &id in &restored_to_scrub {
                    self.quarantine_to_dummy_ro(id);
                    quarantined.push(id);
                }
            }
        }

        if let Some(slot) = self.sidecars.get_mut(&slot_id) {
            slot.lent_slabs.clear();
        }

        // 4. Verified zero-VA-hole check -> fail-stop if even 1 slab lacks confirmed backing!
        if let Err(fail_stop) = self.verify_no_kv_va_holes(flags) {
            return fail_stop;
        }
        ElasticVmmError::StepFailed {
            step: failing_step,
            detail: original_detail,
            quarantined_slabs: quarantined,
        }
    }

    fn quarantine_failed_reclaim(
        &mut self,
        slot_id: u32,
        slabs: &[SlabId],
        flags: ElasticVmmFlags,
        failing_step: VmmStep,
        is_scrub_error: bool,
        original_detail: String,
    ) -> ElasticVmmError {
        let mut quarantined = Vec::new();
        for &id in slabs {
            if self.rec(id).state != SlabState::KvRw {
                self.quarantine_to_dummy_ro(id);
                quarantined.push(id);
            }
        }
        if let Some(slot) = self.sidecars.get_mut(&slot_id) {
            slot.lent_slabs.clear();
        }
        if let Err(fail_stop) = self.verify_no_kv_va_holes(flags) {
            return fail_stop;
        }
        if is_scrub_error {
            ElasticVmmError::ZeroScrubFailed {
                step: failing_step,
                detail: original_detail,
                quarantined_slabs: quarantined,
            }
        } else {
            ElasticVmmError::StepFailed {
                step: failing_step,
                detail: original_detail,
                quarantined_slabs: quarantined,
            }
        }
    }
}

impl<B: VmmBackend> ElasticVmmDriver for SteppedElasticVmmPool<B> {
    fn device_id(&self) -> i32 {
        self.device_id
    }

    fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    fn plane_count(&self) -> usize {
        self.planes.len()
    }

    fn slabs_in_plane(&self, plane: usize) -> usize {
        self.planes[plane].len()
    }

    fn reserve_sidecar(
        &mut self,
        slot_id: u32,
        slot_bytes: usize,
    ) -> std::result::Result<CuteafdDeviceBuffer, ElasticVmmError> {
        if slot_bytes == 0 || slot_bytes % self.slab_bytes != 0 {
            return Err(ElasticVmmError::InvalidArgument(
                "slot_bytes must be a positive multiple of slab_bytes".into(),
            ));
        }
        if self.sidecars.contains_key(&slot_id) {
            return Err(ElasticVmmError::InvalidArgument(format!(
                "duplicate sidecar slot_id {slot_id}"
            )));
        }
        let va = self
            .backend
            .reserve_sidecar_va(slot_id, slot_bytes)
            .map_err(|detail| ElasticVmmError::Native {
                status: crate::CUTEAFD_STATUS_ALLOCATION_FAILED,
                detail,
            })?;
        self.sidecars.insert(
            slot_id,
            SteppedSidecarSlot {
                bytes: slot_bytes,
                va,
                faulted: false,
                sidecar_mapped: vec![false; slot_bytes / self.slab_bytes],
                lent_slabs: Vec::new(),
            },
        );
        Ok(CuteafdDeviceBuffer {
            ptr: va as *mut c_void,
            bytes: slot_bytes,
            device_id: self.device_id,
            flags: DEVICE_BUFFER_FLAG_VMM_ELASTIC,
        })
    }

    fn lend(
        &mut self,
        slot_id: u32,
        slabs: &[SlabId],
        fence_streams: &[*mut c_void],
        zero_scrub_stream: *mut c_void,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError> {
        if slabs.is_empty() {
            return Err(ElasticVmmError::InvalidArgument(
                "lend requires at least one slab".into(),
            ));
        }
        let slot_bytes = {
            let slot = self.sidecars.get(&slot_id).ok_or_else(|| {
                ElasticVmmError::InvalidArgument(format!("unknown sidecar slot_id {slot_id}"))
            })?;
            if slot.faulted {
                return Err(ElasticVmmError::InvalidArgument(format!(
                    "sidecar slot {slot_id} is permanently faulted"
                )));
            }
            if !slot.lent_slabs.is_empty() {
                return Err(ElasticVmmError::InvalidArgument(format!(
                    "sidecar slot {slot_id} already holds lent slabs"
                )));
            }
            slot.bytes
        };
        if slabs.len() * self.slab_bytes != slot_bytes {
            return Err(ElasticVmmError::InvalidArgument(
                "slab count * slab_bytes does not match reserved slot_bytes".into(),
            ));
        }
        let mut seen = BTreeSet::new();
        for &id in slabs {
            if (id.plane as usize) >= self.planes.len()
                || (id.slab as usize) >= self.planes[id.plane as usize].len()
            {
                return Err(ElasticVmmError::InvalidArgument(format!(
                    "slab {id:?} out of bounds"
                )));
            }
            if id.slab == 0 {
                return Err(ElasticVmmError::InvalidArgument(
                    "slab 0 is permanently PinnedNonLendable".into(),
                ));
            }
            if !seen.insert(id) {
                return Err(ElasticVmmError::InvalidArgument(format!(
                    "duplicate slab {id:?}"
                )));
            }
            let rec = self.rec(id);
            if rec.state != SlabState::KvRw || !rec.kv_mapped {
                return Err(ElasticVmmError::InvalidArgument(format!(
                    "slab {id:?} is not in confirmed KvRw state ({:?})",
                    rec.state
                )));
            }
        }

        // Step 1: Fence streams. Fail closed with ZERO VMM mappings touched!
        if let Err(detail) = self.backend.fence(fence_streams) {
            return Err(ElasticVmmError::FenceFailed(detail));
        }

        let mut sidecar_mapped = vec![false; slabs.len()];
        let unmapped_trap = flags.contains(ElasticVmmFlags::TEST_UNMAPPED_LENT_TRAP);

        // Step 2: Unmap from KV VA.
        for &id in slabs {
            if let Err(detail) = self.backend.unmap_kv(id) {
                return Err(self.rollback_failed_lend(
                    slot_id,
                    slabs,
                    &sidecar_mapped,
                    zero_scrub_stream,
                    flags,
                    VmmStep::UnmapKv,
                    detail,
                ));
            }
            let rec = self.rec_mut(id);
            rec.kv_mapped = false;
            rec.kv_dummy_ro_confirmed = false;
            rec.state = SlabState::KvUnmapped;
        }

        // Step 3: Map dummy_zero_handle (PROT_READ) unless TEST_UNMAPPED_LENT_TRAP is set.
        if !unmapped_trap {
            for &id in slabs {
                if let Err(detail) = self.backend.map_dummy(id) {
                    return Err(self.rollback_failed_lend(
                        slot_id,
                        slabs,
                        &sidecar_mapped,
                        zero_scrub_stream,
                        flags,
                        VmmStep::MapDummy,
                        detail,
                    ));
                }
                self.rec_mut(id).kv_mapped = true;
            }
            for &id in slabs {
                if let Err(detail) = self.backend.access_dummy(id) {
                    return Err(self.rollback_failed_lend(
                        slot_id,
                        slabs,
                        &sidecar_mapped,
                        zero_scrub_stream,
                        flags,
                        VmmStep::AccessDummy,
                        detail,
                    ));
                }
                let rec = self.rec_mut(id);
                rec.kv_dummy_ro_confirmed = true;
                rec.state = SlabState::DummyRo;
            }
        } else {
            for &id in slabs {
                self.rec_mut(id).test_unmapped_trap = true;
            }
        }

        // Step 4: Map physical slabs into sidecar_va + RW access.
        for (idx, &id) in slabs.iter().enumerate() {
            if let Err(detail) = self.backend.map_sidecar(slot_id, idx, id) {
                return Err(self.rollback_failed_lend(
                    slot_id,
                    slabs,
                    &sidecar_mapped,
                    zero_scrub_stream,
                    flags,
                    VmmStep::MapSidecar,
                    detail,
                ));
            }
            sidecar_mapped[idx] = true;
            self.sidecars.get_mut(&slot_id).unwrap().sidecar_mapped[idx] = true;
        }

        if let Err(detail) = self.backend.access_sidecar(slot_id) {
            return Err(self.rollback_failed_lend(
                slot_id,
                slabs,
                &sidecar_mapped,
                zero_scrub_stream,
                flags,
                VmmStep::AccessSidecar,
                detail,
            ));
        }

        for &id in slabs {
            let rec = self.rec_mut(id);
            rec.state = SlabState::SidecarRw;
            rec.owner_slot = Some(slot_id);
        }
        self.sidecars.get_mut(&slot_id).unwrap().lent_slabs = slabs.to_vec();
        Ok(())
    }

    fn reclaim(
        &mut self,
        slot_id: u32,
        fence_streams: &[*mut c_void],
        zero_scrub_stream: *mut c_void,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError> {
        let slabs = {
            let slot = self.sidecars.get(&slot_id).ok_or_else(|| {
                ElasticVmmError::InvalidArgument(format!("unknown sidecar slot_id {slot_id}"))
            })?;
            if slot.lent_slabs.is_empty() {
                return Err(ElasticVmmError::InvalidArgument(format!(
                    "sidecar slot {slot_id} has no lent slabs to reclaim"
                )));
            }
            slot.lent_slabs.clone()
        };

        // Step 1: Fence streams. Fail closed with ZERO VMM mappings touched!
        if let Err(detail) = self.backend.fence(fence_streams) {
            return Err(ElasticVmmError::FenceFailed(detail));
        }

        // Step 2: Unmap sidecar_va (single-range unless disabled).
        let use_single_unmap = !flags.contains(ElasticVmmFlags::NO_SINGLE_RANGE_UNMAP);
        if use_single_unmap {
            if let Err(detail) = self.backend.unmap_sidecar_range(slot_id, slabs.len()) {
                self.sidecars.get_mut(&slot_id).unwrap().faulted = true;
                return Err(self.quarantine_failed_reclaim(
                    slot_id,
                    &slabs,
                    flags,
                    VmmStep::UnmapSidecar,
                    false,
                    detail,
                ));
            }
            self.sidecars
                .get_mut(&slot_id)
                .unwrap()
                .sidecar_mapped
                .fill(false);
        } else {
            for idx in 0..slabs.len() {
                if let Err(detail) = self.backend.unmap_sidecar_slab(slot_id, idx) {
                    self.sidecars.get_mut(&slot_id).unwrap().faulted = true;
                    return Err(self.quarantine_failed_reclaim(
                        slot_id,
                        &slabs,
                        flags,
                        VmmStep::UnmapSidecar,
                        false,
                        detail,
                    ));
                }
                self.sidecars.get_mut(&slot_id).unwrap().sidecar_mapped[idx] = false;
            }
        }
        for &id in &slabs {
            self.rec_mut(id).state = SlabState::SidecarUnmapped;
        }

        // Step 3: Unmap dummy_zero_handle from KV VA.
        for &id in &slabs {
            if self.rec(id).test_unmapped_trap && !self.rec(id).kv_mapped {
                self.rec_mut(id).test_unmapped_trap = false;
                continue;
            }
            if let Err(detail) = self.backend.unmap_dummy(id) {
                return Err(self.quarantine_failed_reclaim(
                    slot_id,
                    &slabs,
                    flags,
                    VmmStep::UnmapDummy,
                    false,
                    detail,
                ));
            }
            let rec = self.rec_mut(id);
            rec.kv_mapped = false;
            rec.kv_dummy_ro_confirmed = false;
            rec.state = SlabState::KvUnmapped;
        }

        // Step 4: Remap physical handles to KV VA + restore RW access.
        for &id in &slabs {
            if let Err(detail) = self.backend.map_kv(id) {
                return Err(self.quarantine_failed_reclaim(
                    slot_id,
                    &slabs,
                    flags,
                    VmmStep::MapKv,
                    false,
                    detail,
                ));
            }
            let rec = self.rec_mut(id);
            rec.kv_mapped = true;
            rec.state = SlabState::KvDirtyRw;
        }
        for &id in &slabs {
            if let Err(detail) = self.backend.access_kv(id) {
                return Err(self.quarantine_failed_reclaim(
                    slot_id,
                    &slabs,
                    flags,
                    VmmStep::AccessKv,
                    false,
                    detail,
                ));
            }
        }

        // Step 5: Mandatory zero-scrub enqueue + stream synchronize BEFORE returning OK
        // (claude #4679 B1, codex #4680 I1). Drain queued memsets BEFORE any unmap/quarantine!
        let mut enqueued_any = false;
        for &id in &slabs {
            if let Err(detail) = self.backend.zero_scrub_enqueue(id, zero_scrub_stream) {
                if enqueued_any {
                    self.backend.drain_zero_scrub_best_effort(zero_scrub_stream);
                }
                return Err(self.quarantine_failed_reclaim(
                    slot_id,
                    &slabs,
                    flags,
                    VmmStep::ZeroScrubEnqueue,
                    true,
                    detail,
                ));
            }
            enqueued_any = true;
        }
        if let Err(detail) = self.backend.zero_scrub_sync(zero_scrub_stream) {
            if enqueued_any {
                self.backend.drain_zero_scrub_best_effort(zero_scrub_stream);
            }
            return Err(self.quarantine_failed_reclaim(
                slot_id,
                &slabs,
                flags,
                VmmStep::ZeroScrubSync,
                true,
                detail,
            ));
        }

        for &id in &slabs {
            let rec = self.rec_mut(id);
            rec.state = SlabState::KvRw;
            rec.owner_slot = None;
        }
        self.sidecars.get_mut(&slot_id).unwrap().lent_slabs.clear();
        Ok(())
    }

    fn verify_no_kv_va_holes(
        &self,
        flags: ElasticVmmFlags,
    ) -> std::result::Result<(), ElasticVmmError> {
        let allow_unmapped_trap = flags.contains(ElasticVmmFlags::TEST_UNMAPPED_LENT_TRAP);
        let mut unbacked = Vec::new();
        for (r, plane) in self.planes.iter().enumerate() {
            for (s, rec) in plane.iter().enumerate() {
                let safe = match rec.state {
                    SlabState::KvRw => rec.kv_mapped && !rec.test_unmapped_trap,
                    SlabState::DummyRo | SlabState::QuarantinedDummyRo => {
                        rec.kv_mapped && rec.kv_dummy_ro_confirmed && !rec.test_unmapped_trap
                    }
                    SlabState::SidecarRw => {
                        if rec.test_unmapped_trap {
                            allow_unmapped_trap && !rec.kv_mapped
                        } else {
                            rec.kv_mapped && rec.kv_dummy_ro_confirmed
                        }
                    }
                    SlabState::KvUnmapped
                    | SlabState::SidecarUnmapped
                    | SlabState::KvDirtyRw
                    | SlabState::UnbackedHole => false,
                };
                if !safe {
                    unbacked.push(SlabId {
                        plane: r as u32,
                        slab: s as u32,
                    });
                }
            }
        }
        if !unbacked.is_empty() {
            return Err(ElasticVmmError::VaHoleFailStop {
                detail: format!(
                    "{} primary KV VA slab(s) lack confirmed zero-scrubbed KvRw or DummyRo backing",
                    unbacked.len()
                ),
                unbacked_slabs: unbacked,
            });
        }
        Ok(())
    }

    fn slab_state(&self, id: SlabId) -> std::result::Result<SlabState, ElasticVmmError> {
        self.planes
            .get(id.plane as usize)
            .and_then(|p| p.get(id.slab as usize))
            .map(|r| r.state)
            .ok_or_else(|| ElasticVmmError::InvalidArgument(format!("slab {id:?} out of range")))
    }

    fn is_slot_faulted(&self, slot_id: u32) -> bool {
        self.sidecars.get(&slot_id).is_some_and(|s| s.faulted)
    }

    fn destroy_pool(&mut self) -> std::result::Result<(), ElasticVmmError> {
        if self.destroyed {
            return Ok(());
        }
        self.destroyed = true;
        self.backend
            .destroy_backend()
            .map_err(|detail| ElasticVmmError::Native {
                status: crate::CUTEAFD_STATUS_INTERNAL_ERROR,
                detail,
            })
    }

    fn abandon_pool(&mut self) {
        if !self.destroyed {
            self.abandoned = true;
            self.destroyed = true;
            self.backend.abandon_backend();
        }
    }
}

impl<B: VmmBackend> Drop for SteppedElasticVmmPool<B> {
    fn drop(&mut self) {
        if !self.abandoned {
            let _ = self.destroy_pool();
        }
    }
}

/// Virtual-memory backing state tracked by [`MockVmmBackend`] to assert physical hardware
/// invariants (zero unbacked holes, zero dirty RW exposure, zero physical handle aliasing,
/// and strict zero-scrub completion before host restores).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MockKvMapping {
    Unmapped,
    PhysNoAccess(SlabId),
    PhysRw(SlabId),
    DummyNoAccess,
    DummyRo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MockSidecarMapping {
    Unmapped,
    PhysNoAccess(SlabId),
    PhysRw(SlabId),
}

/// Fault-injection rule for [`MockVmmBackend`]: fail `step` on its `nth` invocation (1-indexed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaultRule {
    pub step: VmmStep,
    pub nth: usize,
}

/// Full pure-CPU mock VMM backend with simulated physical memory bytes, VA page tables,
/// deferred async zero-scrub queue, host-restore race detection, call log, and step-level
/// fault injection.
#[derive(Debug)]
pub struct MockVmmBackend {
    pub slab_bytes: usize,
    /// Representative byte payload per physical slab (length 64 bytes for fast CPU verification).
    pub phys_data: BTreeMap<SlabId, [u8; 64]>,
    pub dummy_data: [u8; 64],
    pub kv_mappings: BTreeMap<SlabId, MockKvMapping>,
    pub sidecar_mappings: BTreeMap<(u32, usize), MockSidecarMapping>,
    pub sidecar_slot_slabs: BTreeMap<u32, usize>,
    /// Slabs with an enqueued async zero-scrub NOT yet synchronized via `zero_scrub_sync`.
    pub pending_zero_scrubs: Vec<SlabId>,
    /// Ordered trace of every VMM step executed.
    pub trace: Vec<(VmmStep, Option<SlabId>)>,
    pub step_counts: BTreeMap<VmmStep, usize>,
    pub fault_rules: Vec<FaultRule>,
    pub next_va: u64,
    pub destroyed: bool,
    pub abandoned: bool,
    pub destroy_calls: Arc<AtomicUsize>,
    pub abandoned_flag: Arc<AtomicBool>,
    pub host_restore_raced_with_pending_scrub: bool,
}

impl MockVmmBackend {
    pub fn new(plane_slabs: &[usize], slab_bytes: usize) -> Self {
        let mut phys_data = BTreeMap::new();
        let mut kv_mappings = BTreeMap::new();
        for (r, &count) in plane_slabs.iter().enumerate() {
            for s in 0..count {
                let id = SlabId {
                    plane: r as u32,
                    slab: s as u32,
                };
                // Start with non-zero garbage so creation's mandatory initial zero-scrub is verified!
                phys_data.insert(id, [0xA5; 64]);
                kv_mappings.insert(id, MockKvMapping::PhysRw(id));
            }
        }
        Self {
            slab_bytes,
            phys_data,
            dummy_data: [0x00; 64],
            kv_mappings,
            sidecar_mappings: BTreeMap::new(),
            sidecar_slot_slabs: BTreeMap::new(),
            pending_zero_scrubs: Vec::new(),
            trace: Vec::new(),
            step_counts: BTreeMap::new(),
            fault_rules: Vec::new(),
            next_va: 0x0000_7000_0000_0000,
            destroyed: false,
            abandoned: false,
            destroy_calls: Arc::new(AtomicUsize::new(0)),
            abandoned_flag: Arc::new(AtomicBool::new(false)),
            host_restore_raced_with_pending_scrub: false,
        }
    }

    pub fn inject_fault(&mut self, step: VmmStep, nth: usize) {
        self.fault_rules.push(FaultRule { step, nth });
    }

    pub fn clear_faults_and_counts(&mut self) {
        self.fault_rules.clear();
        self.step_counts.clear();
        self.trace.clear();
    }

    /// Simulate a sidecar writing dirty/NaN-like payload (`0xFF`) into its mapped `sidecar_va`.
    pub fn write_sidecar_payload(&mut self, slot_id: u32, byte: u8) -> Result<()> {
        let count = *self
            .sidecar_slot_slabs
            .get(&slot_id)
            .ok_or_else(|| anyhow!("unknown sidecar slot {slot_id}"))?;
        for idx in 0..count {
            match self.sidecar_mappings.get(&(slot_id, idx)).copied() {
                Some(MockSidecarMapping::PhysRw(phys)) => {
                    self.phys_data.insert(phys, [byte; 64]);
                }
                other => {
                    anyhow::bail!(
                        "sidecar write to unmapped/non-RW slot ({slot_id}, {idx}): {other:?}"
                    );
                }
            }
        }
        Ok(())
    }

    /// Simulate a primary kernel reading from `kv_va[slab]`.
    pub fn read_kv_va(&self, slab: SlabId) -> Result<[u8; 64]> {
        match self.kv_mappings.get(&slab).copied() {
            Some(MockKvMapping::PhysRw(phys)) => Ok(self.phys_data[&phys]),
            Some(MockKvMapping::DummyRo) => Ok(self.dummy_data),
            other => anyhow::bail!("GPU MMU FAULT reading primary kv_va[{slab:?}]: {other:?}"),
        }
    }

    /// Simulate an independent host-restore stream (`cuda_copy.rs:181-184`) immediately writing
    /// restored KV bytes into `kv_va[slab]`. If an async zero-scrub is still pending (unsynced!),
    /// marks `host_restore_raced_with_pending_scrub = true` AND the subsequent `zero_scrub_sync`
    /// will clobber the restored data with zeros!
    pub fn host_restore_into_kv_va(&mut self, slab: SlabId, pattern: [u8; 64]) -> Result<()> {
        if self.pending_zero_scrubs.contains(&slab) {
            self.host_restore_raced_with_pending_scrub = true;
        }
        match self.kv_mappings.get(&slab).copied() {
            Some(MockKvMapping::PhysRw(phys)) => {
                self.phys_data.insert(phys, pattern);
                Ok(())
            }
            other => anyhow::bail!("host restore to non-RW kv_va[{slab:?}]: {other:?}"),
        }
    }

    /// Assert no physical handle is simultaneously mapped into BOTH primary KV VA and sidecar VA.
    pub fn assert_no_physical_aliasing(&self) {
        let mut kv_phys = BTreeSet::new();
        for mapping in self.kv_mappings.values() {
            if let MockKvMapping::PhysNoAccess(id) | MockKvMapping::PhysRw(id) = *mapping {
                kv_phys.insert(id);
            }
        }
        for (&(slot, idx), mapping) in &self.sidecar_mappings {
            if let MockSidecarMapping::PhysNoAccess(id) | MockSidecarMapping::PhysRw(id) = *mapping
            {
                assert!(
                    !kv_phys.contains(&id),
                    "physical handle {id:?} aliased between primary KV VA and sidecar ({slot}, {idx})"
                );
            }
        }
    }

    fn check_step(
        &mut self,
        step: VmmStep,
        slab: Option<SlabId>,
    ) -> std::result::Result<(), String> {
        let count = self.step_counts.entry(step).or_insert(0);
        *count += 1;
        let current = *count;
        self.trace.push((step, slab));
        if self
            .fault_rules
            .iter()
            .any(|r| r.step == step && r.nth == current)
        {
            return Err(format!("injected fault at {step:?} call #{current}"));
        }
        Ok(())
    }
}

impl VmmBackend for MockVmmBackend {
    fn reserve_sidecar_va(
        &mut self,
        slot_id: u32,
        slot_bytes: usize,
    ) -> std::result::Result<u64, String> {
        let va = self.next_va;
        self.next_va += (slot_bytes as u64).max(self.slab_bytes as u64);
        let slabs = slot_bytes / self.slab_bytes;
        self.sidecar_slot_slabs.insert(slot_id, slabs);
        for idx in 0..slabs {
            self.sidecar_mappings
                .insert((slot_id, idx), MockSidecarMapping::Unmapped);
        }
        Ok(va)
    }

    fn fence(&mut self, _streams: &[*mut c_void]) -> std::result::Result<(), String> {
        self.check_step(VmmStep::Fence, None)
    }

    fn unmap_kv(&mut self, slab: SlabId) -> std::result::Result<(), String> {
        assert!(
            !self.pending_zero_scrubs.contains(&slab),
            "MMU fault hazard: unmap_kv({slab:?}) called while async zero-scrub is still in flight"
        );
        self.check_step(VmmStep::UnmapKv, Some(slab))?;
        self.kv_mappings.insert(slab, MockKvMapping::Unmapped);
        Ok(())
    }

    fn map_dummy(&mut self, slab: SlabId) -> std::result::Result<(), String> {
        self.check_step(VmmStep::MapDummy, Some(slab))?;
        self.kv_mappings.insert(slab, MockKvMapping::DummyNoAccess);
        Ok(())
    }

    fn access_dummy(&mut self, slab: SlabId) -> std::result::Result<(), String> {
        self.check_step(VmmStep::AccessDummy, Some(slab))?;
        if self.kv_mappings.get(&slab) != Some(&MockKvMapping::DummyNoAccess) {
            return Err(format!("access_dummy on non-dummy mapping at {slab:?}"));
        }
        self.kv_mappings.insert(slab, MockKvMapping::DummyRo);
        Ok(())
    }

    fn map_sidecar(
        &mut self,
        slot_id: u32,
        slot_slab_idx: usize,
        slab: SlabId,
    ) -> std::result::Result<(), String> {
        self.check_step(VmmStep::MapSidecar, Some(slab))?;
        self.sidecar_mappings
            .insert((slot_id, slot_slab_idx), MockSidecarMapping::PhysNoAccess(slab));
        Ok(())
    }

    fn access_sidecar(&mut self, slot_id: u32) -> std::result::Result<(), String> {
        self.check_step(VmmStep::AccessSidecar, None)?;
        let count = *self
            .sidecar_slot_slabs
            .get(&slot_id)
            .ok_or_else(|| format!("unknown slot {slot_id}"))?;
        for idx in 0..count {
            if let Some(MockSidecarMapping::PhysNoAccess(id)) =
                self.sidecar_mappings.get(&(slot_id, idx)).copied()
            {
                self.sidecar_mappings
                    .insert((slot_id, idx), MockSidecarMapping::PhysRw(id));
            }
        }
        Ok(())
    }

    fn unmap_sidecar_range(
        &mut self,
        slot_id: u32,
        slab_count: usize,
    ) -> std::result::Result<(), String> {
        self.check_step(VmmStep::UnmapSidecar, None)?;
        for idx in 0..slab_count {
            self.sidecar_mappings
                .insert((slot_id, idx), MockSidecarMapping::Unmapped);
        }
        Ok(())
    }

    fn unmap_sidecar_slab(
        &mut self,
        slot_id: u32,
        slot_slab_idx: usize,
    ) -> std::result::Result<(), String> {
        self.check_step(VmmStep::UnmapSidecar, None)?;
        self.sidecar_mappings
            .insert((slot_id, slot_slab_idx), MockSidecarMapping::Unmapped);
        Ok(())
    }

    fn unmap_dummy(&mut self, slab: SlabId) -> std::result::Result<(), String> {
        self.check_step(VmmStep::UnmapDummy, Some(slab))?;
        self.kv_mappings.insert(slab, MockKvMapping::Unmapped);
        Ok(())
    }

    fn map_kv(&mut self, slab: SlabId) -> std::result::Result<(), String> {
        self.check_step(VmmStep::MapKv, Some(slab))?;
        self.kv_mappings
            .insert(slab, MockKvMapping::PhysNoAccess(slab));
        Ok(())
    }

    fn access_kv(&mut self, slab: SlabId) -> std::result::Result<(), String> {
        self.check_step(VmmStep::AccessKv, Some(slab))?;
        if self.kv_mappings.get(&slab) != Some(&MockKvMapping::PhysNoAccess(slab)) {
            return Err(format!("access_kv on non-phys mapping at {slab:?}"));
        }
        self.kv_mappings.insert(slab, MockKvMapping::PhysRw(slab));
        Ok(())
    }

    fn zero_scrub_enqueue(
        &mut self,
        slab: SlabId,
        _stream: *mut c_void,
    ) -> std::result::Result<(), String> {
        self.check_step(VmmStep::ZeroScrubEnqueue, Some(slab))?;
        self.pending_zero_scrubs.push(slab);
        Ok(())
    }

    fn zero_scrub_sync(&mut self, _stream: *mut c_void) -> std::result::Result<(), String> {
        self.check_step(VmmStep::ZeroScrubSync, None)?;
        for slab in self.pending_zero_scrubs.drain(..) {
            self.phys_data.insert(slab, [0x00; 64]);
        }
        Ok(())
    }

    fn drain_zero_scrub_best_effort(&mut self, _stream: *mut c_void) {
        for slab in self.pending_zero_scrubs.drain(..) {
            self.phys_data.insert(slab, [0x00; 64]);
        }
    }

    fn destroy_backend(&mut self) -> std::result::Result<(), String> {
        self.destroyed = true;
        self.destroy_calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn abandon_backend(&mut self) {
        self.abandoned = true;
        self.abandoned_flag.store(true, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pool(planes: &[usize]) -> SteppedElasticVmmPool<MockVmmBackend> {
        let backend = MockVmmBackend::new(planes, MIN_ELASTIC_SLAB_BYTES);
        SteppedElasticVmmPool::new(
            backend,
            0,
            planes,
            MIN_ELASTIC_SLAB_BYTES,
            std::ptr::null_mut(),
        )
        .expect("pool creation with initial zero-scrub must succeed")
    }

    #[test]
    fn creation_zero_scrubs_all_initial_kv_slabs_and_refuses_slab_0_lend() {
        let mut pool = make_pool(&[4, 4]);
        // Every initial slab started with 0xA5 in MockVmmBackend and must now read 0x00.
        for r in 0..2 {
            for s in 0..4 {
                let id = SlabId { plane: r, slab: s };
                assert_eq!(pool.slab_state(id).unwrap(), SlabState::KvRw);
                assert_eq!(pool.backend().read_kv_va(id).unwrap(), [0u8; 64]);
            }
        }
        assert!(pool.backend().pending_zero_scrubs.is_empty());

        let buf = pool.reserve_sidecar(0, MIN_ELASTIC_SLAB_BYTES).unwrap();
        assert_eq!(buf.flags, DEVICE_BUFFER_FLAG_VMM_ELASTIC);

        // Slab 0 must be permanently refused.
        let err = pool
            .lend(
                0,
                &[SlabId { plane: 0, slab: 0 }],
                &[],
                std::ptr::null_mut(),
                ElasticVmmFlags::NONE,
            )
            .unwrap_err();
        assert!(
            matches!(err, ElasticVmmError::InvalidArgument(ref m) if m.contains("slab 0")),
            "expected slab 0 refusal, got {err:?}"
        );
        pool.verify_no_kv_va_holes(ElasticVmmFlags::NONE).unwrap();
    }

    #[test]
    fn lend_and_reclaim_cycle_scrubs_dirty_ff_payload_and_preserves_delayed_host_restore_order() {
        let mut pool = make_pool(&[4]);
        pool.reserve_sidecar(1, 2 * MIN_ELASTIC_SLAB_BYTES).unwrap();
        let slabs = [SlabId { plane: 0, slab: 1 }, SlabId { plane: 0, slab: 2 }];

        // Lend slabs 1 & 2 -> primary KV VA reads 0x00 from DummyRo while sidecar writes 0xFF!
        pool.lend(1, &slabs, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)
            .unwrap();
        pool.backend_mut().write_sidecar_payload(1, 0xFF).unwrap();
        pool.backend().assert_no_physical_aliasing();
        for &id in &slabs {
            assert_eq!(pool.slab_state(id).unwrap(), SlabState::SidecarRw);
            assert_eq!(pool.backend().read_kv_va(id).unwrap(), [0x00; 64]);
        }

        // Reclaim MUST enqueue zero-scrub AND synchronize BEFORE returning OK (codex #4680).
        pool.reclaim(1, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)
            .unwrap();
        assert!(
            pool.backend().pending_zero_scrubs.is_empty(),
            "zero_scrub_sync must complete before reclaim returns"
        );
        for &id in &slabs {
            assert_eq!(pool.slab_state(id).unwrap(), SlabState::KvRw);
            assert_eq!(
                pool.backend().read_kv_va(id).unwrap(),
                [0x00; 64],
                "returning KV slab must be scrubbed clean of 0xFF NaN poison"
            );
        }

        // Immediate host restore right after reclaim (simulating cuda_copy.rs independent
        // restore stream) must NEVER race with a pending zero-scrub and must retain restored bytes!
        let restored_pattern = [0x42u8; 64];
        pool.backend_mut()
            .host_restore_into_kv_va(slabs[0], restored_pattern)
            .unwrap();
        assert!(
            !pool.backend().host_restore_raced_with_pending_scrub,
            "reclaim synchronized zero-scrub before host restore began"
        );
        assert_eq!(pool.backend().read_kv_va(slabs[0]).unwrap(), restored_pattern);

        // Contrast negative proof: if a scrub were merely enqueued without sync before host
        // restore, MockVmmBackend catches the race and clobber!
        pool.backend_mut()
            .zero_scrub_enqueue(slabs[1], std::ptr::null_mut())
            .unwrap();
        pool.backend_mut()
            .host_restore_into_kv_va(slabs[1], restored_pattern)
            .unwrap();
        assert!(pool.backend().host_restore_raced_with_pending_scrub);
        pool.backend_mut()
            .zero_scrub_sync(std::ptr::null_mut())
            .unwrap();
        assert_eq!(
            pool.backend().read_kv_va(slabs[1]).unwrap(),
            [0x00; 64],
            "unsynced scrub would clobber immediate host restore"
        );
    }

    #[test]
    fn fault_inject_every_lend_step_verifies_reverse_rollback_and_rollback_zero_scrub() {
        let slabs = [
            SlabId { plane: 0, slab: 1 },
            SlabId { plane: 0, slab: 2 },
            SlabId { plane: 0, slab: 3 },
        ];
        // Steps exercised during lend: Fence, UnmapKv (2nd slab), MapDummy (2nd slab),
        // AccessDummy (2nd slab), MapSidecar (2nd slab), AccessSidecar (1st call).
        let cases = [
            (VmmStep::Fence, 1),
            (VmmStep::UnmapKv, 2),
            (VmmStep::MapDummy, 2),
            (VmmStep::AccessDummy, 2),
            (VmmStep::MapSidecar, 2),
            (VmmStep::AccessSidecar, 1),
        ];

        for (step, nth) in cases {
            let mut pool = make_pool(&[4]);
            pool.reserve_sidecar(0, 3 * MIN_ELASTIC_SLAB_BYTES).unwrap();
            // Dirty physical slabs with 0xCD so rollback's mandatory zero-scrub is proven!
            for &id in &slabs {
                pool.backend_mut().phys_data.insert(id, [0xCD; 64]);
            }
            pool.backend_mut().clear_faults_and_counts();
            pool.backend_mut().inject_fault(step, nth);

            let err = pool
                .lend(0, &slabs, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)
                .unwrap_err();
            if step == VmmStep::Fence {
                assert!(matches!(err, ElasticVmmError::FenceFailed(_)), "{err:?}");
                // 0 VMM mappings touched when fence fails!
                assert_eq!(pool.backend().trace.len(), 1);
                assert_eq!(pool.backend().read_kv_va(slabs[0]).unwrap(), [0xCD; 64]);
            } else {
                assert!(
                    matches!(err, ElasticVmmError::StepFailed { step: s, ref quarantined_slabs, .. } if s == step && quarantined_slabs.is_empty()),
                    "step {step:?} failed with unexpected error {err:?}"
                );
                // Every slab restored during rollback was zero-scrubbed & synced!
                assert!(pool.backend().pending_zero_scrubs.is_empty());
                assert_eq!(
                    pool.backend().read_kv_va(slabs[0]).unwrap(),
                    [0x00; 64],
                    "slab restored during partial-lend rollback at {step:?} must be zero-scrubbed"
                );
            }
            // Zero VA holes, zero physical aliasing, all slabs back in KvRw!
            pool.verify_no_kv_va_holes(ElasticVmmFlags::NONE).unwrap();
            pool.backend().assert_no_physical_aliasing();
            for &id in &slabs {
                assert_eq!(pool.slab_state(id).unwrap(), SlabState::KvRw);
            }
        }
    }

    #[test]
    fn lend_rollback_zero_scrub_failure_quarantines_to_dummy_ro_never_exposing_dirty_rw() {
        let slabs = [SlabId { plane: 0, slab: 1 }, SlabId { plane: 0, slab: 2 }];
        for (scrub_step, nth) in [
            (VmmStep::ZeroScrubEnqueue, 1),
            (VmmStep::ZeroScrubEnqueue, 2),
            (VmmStep::ZeroScrubSync, 1),
        ] {
            let mut pool = make_pool(&[3]);
            pool.reserve_sidecar(0, 2 * MIN_ELASTIC_SLAB_BYTES).unwrap();
            for &id in &slabs {
                pool.backend_mut().phys_data.insert(id, [0xFF; 64]);
            }
            pool.backend_mut().clear_faults_and_counts();
            // Fail AccessSidecar to force rollback, AND fail rollback's zero-scrub!
            pool.backend_mut().inject_fault(VmmStep::AccessSidecar, 1);
            pool.backend_mut().inject_fault(scrub_step, nth);

            let err = pool
                .lend(0, &slabs, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)
                .unwrap_err();
            assert!(!err.is_fail_stop(), "dummy fallback succeeded: {err:?}");
            assert_eq!(err.quarantined_slabs().len(), 2);
            assert!(
                pool.backend().pending_zero_scrubs.is_empty(),
                "queued scrubs must be drained before unmapping/quarantining ({scrub_step:?} nth={nth})"
            );
            pool.verify_no_kv_va_holes(ElasticVmmFlags::NONE).unwrap();
            for &id in &slabs {
                assert_eq!(pool.slab_state(id).unwrap(), SlabState::QuarantinedDummyRo);
                assert_eq!(pool.backend().kv_mappings[&id], MockKvMapping::DummyRo);
                assert_eq!(pool.backend().read_kv_va(id).unwrap(), [0x00; 64]);
            }
        }
    }

    #[test]
    fn creation_zero_scrub_failure_drains_queued_memsets_before_returning() {
        use std::cell::RefCell;
        use std::rc::Rc;

        struct SharedMock(Rc<RefCell<MockVmmBackend>>);
        impl VmmBackend for SharedMock {
            fn reserve_sidecar_va(&mut self, slot_id: u32, slot_bytes: usize) -> std::result::Result<u64, String> {
                self.0.borrow_mut().reserve_sidecar_va(slot_id, slot_bytes)
            }
            fn fence(&mut self, streams: &[*mut c_void]) -> std::result::Result<(), String> {
                self.0.borrow_mut().fence(streams)
            }
            fn unmap_kv(&mut self, slab: SlabId) -> std::result::Result<(), String> {
                self.0.borrow_mut().unmap_kv(slab)
            }
            fn map_dummy(&mut self, slab: SlabId) -> std::result::Result<(), String> {
                self.0.borrow_mut().map_dummy(slab)
            }
            fn access_dummy(&mut self, slab: SlabId) -> std::result::Result<(), String> {
                self.0.borrow_mut().access_dummy(slab)
            }
            fn map_sidecar(&mut self, slot_id: u32, slot_slab_idx: usize, slab: SlabId) -> std::result::Result<(), String> {
                self.0.borrow_mut().map_sidecar(slot_id, slot_slab_idx, slab)
            }
            fn access_sidecar(&mut self, slot_id: u32) -> std::result::Result<(), String> {
                self.0.borrow_mut().access_sidecar(slot_id)
            }
            fn unmap_sidecar_range(&mut self, slot_id: u32, slab_count: usize) -> std::result::Result<(), String> {
                self.0.borrow_mut().unmap_sidecar_range(slot_id, slab_count)
            }
            fn unmap_sidecar_slab(&mut self, slot_id: u32, slot_slab_idx: usize) -> std::result::Result<(), String> {
                self.0.borrow_mut().unmap_sidecar_slab(slot_id, slot_slab_idx)
            }
            fn unmap_dummy(&mut self, slab: SlabId) -> std::result::Result<(), String> {
                self.0.borrow_mut().unmap_dummy(slab)
            }
            fn map_kv(&mut self, slab: SlabId) -> std::result::Result<(), String> {
                self.0.borrow_mut().map_kv(slab)
            }
            fn access_kv(&mut self, slab: SlabId) -> std::result::Result<(), String> {
                self.0.borrow_mut().access_kv(slab)
            }
            fn zero_scrub_enqueue(&mut self, slab: SlabId, stream: *mut c_void) -> std::result::Result<(), String> {
                self.0.borrow_mut().zero_scrub_enqueue(slab, stream)
            }
            fn zero_scrub_sync(&mut self, stream: *mut c_void) -> std::result::Result<(), String> {
                self.0.borrow_mut().zero_scrub_sync(stream)
            }
            fn drain_zero_scrub_best_effort(&mut self, stream: *mut c_void) {
                self.0.borrow_mut().drain_zero_scrub_best_effort(stream);
            }
            fn destroy_backend(&mut self) -> std::result::Result<(), String> {
                self.0.borrow_mut().destroy_backend()
            }
            fn abandon_backend(&mut self) {
                self.0.borrow_mut().abandon_backend();
            }
        }

        for (step, nth) in [(VmmStep::ZeroScrubEnqueue, 2), (VmmStep::ZeroScrubSync, 1)] {
            let shared = Rc::new(RefCell::new(MockVmmBackend::new(&[2, 2], MIN_ELASTIC_SLAB_BYTES)));
            shared.borrow_mut().inject_fault(step, nth);
            let res = SteppedElasticVmmPool::new(
                SharedMock(Rc::clone(&shared)),
                0,
                &[2, 2],
                MIN_ELASTIC_SLAB_BYTES,
                std::ptr::null_mut(),
            );
            assert!(
                matches!(res, Err(ElasticVmmError::ZeroScrubFailed { step: s, .. }) if s == step),
                "expected ZeroScrubFailed({step:?})"
            );
            assert!(
                shared.borrow().pending_zero_scrubs.is_empty(),
                "create failure at {step:?} nth={nth} must drain earlier queued memsets"
            );
        }
    }

    #[test]
    fn fault_inject_every_reclaim_step_quarantines_to_dummy_ro_never_exposing_dirty_rw() {
        let slabs = [
            SlabId { plane: 0, slab: 1 },
            SlabId { plane: 0, slab: 2 },
            SlabId { plane: 0, slab: 3 },
        ];
        // Every single step exercised during reclaim:
        let cases = [
            (VmmStep::Fence, 1),
            (VmmStep::UnmapSidecar, 1),
            (VmmStep::UnmapDummy, 2),
            (VmmStep::MapKv, 2),
            (VmmStep::AccessKv, 2),
            (VmmStep::ZeroScrubEnqueue, 2),
            (VmmStep::ZeroScrubSync, 1),
        ];

        for (step, nth) in cases {
            let mut pool = make_pool(&[4]);
            pool.reserve_sidecar(0, 3 * MIN_ELASTIC_SLAB_BYTES).unwrap();
            pool.lend(0, &slabs, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)
                .unwrap();
            // Fill sidecar slabs with 0xFF poison so any exposed dirty RW would immediately show!
            pool.backend_mut().write_sidecar_payload(0, 0xFF).unwrap();
            pool.backend_mut().clear_faults_and_counts();
            pool.backend_mut().inject_fault(step, nth);

            let err = pool
                .reclaim(0, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)
                .unwrap_err();
            if step == VmmStep::Fence {
                assert!(matches!(err, ElasticVmmError::FenceFailed(_)), "{err:?}");
                for &id in &slabs {
                    assert_eq!(pool.slab_state(id).unwrap(), SlabState::SidecarRw);
                }
            } else {
                assert!(
                    !err.is_fail_stop(),
                    "reclaim failure at {step:?} should safely quarantine to DummyRo: {err:?}"
                );
                if matches!(step, VmmStep::ZeroScrubEnqueue | VmmStep::ZeroScrubSync) {
                    assert!(
                        matches!(err, ElasticVmmError::ZeroScrubFailed { step: s, .. } if s == step),
                        "expected ZeroScrubFailed({step:?}), got {err:?}"
                    );
                } else {
                    assert!(
                        matches!(err, ElasticVmmError::StepFailed { step: s, .. } if s == step),
                        "expected StepFailed({step:?}), got {err:?}"
                    );
                }
                for &id in &slabs {
                    assert_eq!(
                        pool.slab_state(id).unwrap(),
                        SlabState::QuarantinedDummyRo,
                        "reclaim failure at {step:?} must never leave dirty RW exposed on {id:?}"
                    );
                    assert_eq!(pool.backend().kv_mappings[&id], MockKvMapping::DummyRo);
                    assert_eq!(pool.backend().read_kv_va(id).unwrap(), [0x00; 64]);
                }
            }
            pool.verify_no_kv_va_holes(ElasticVmmFlags::NONE).unwrap();
            pool.backend().assert_no_physical_aliasing();
            assert!(
                pool.backend().pending_zero_scrubs.is_empty(),
                "reclaim failure at {step:?} must never leave pending zero-scrubs in flight"
            );
        }
    }

    #[test]
    fn unrecoverable_dummy_remap_during_rollback_or_scrub_failure_triggers_va_hole_fail_stop() {
        let slabs = [SlabId { plane: 0, slab: 1 }, SlabId { plane: 0, slab: 2 }];

        // Case A: Reclaim fails zero-scrub sync AND fallback MapDummy fails -> VaHoleFailStop!
        {
            let mut pool = make_pool(&[3]);
            pool.reserve_sidecar(0, 2 * MIN_ELASTIC_SLAB_BYTES).unwrap();
            pool.lend(0, &slabs, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)
                .unwrap();
            pool.backend_mut().clear_faults_and_counts();
            pool.backend_mut().inject_fault(VmmStep::ZeroScrubSync, 1);
            pool.backend_mut().inject_fault(VmmStep::MapDummy, 1);

            let err = pool
                .reclaim(0, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)
                .unwrap_err();
            assert!(
                matches!(err, ElasticVmmError::VaHoleFailStop { ref unbacked_slabs, .. } if unbacked_slabs.contains(&slabs[0])),
                "expected VaHoleFailStop, got {err:?}"
            );
            assert!(pool.backend().pending_zero_scrubs.is_empty());
            assert!(pool
                .verify_no_kv_va_holes(ElasticVmmFlags::NONE)
                .unwrap_err()
                .is_fail_stop());
        }

        // Case B: Lend fails MapSidecar, rollback fails MapKv AND fallback AccessDummy fails -> VaHoleFailStop!
        {
            let mut pool = make_pool(&[3]);
            pool.reserve_sidecar(0, 2 * MIN_ELASTIC_SLAB_BYTES).unwrap();
            pool.backend_mut().clear_faults_and_counts();
            pool.backend_mut().inject_fault(VmmStep::MapSidecar, 1);
            pool.backend_mut().inject_fault(VmmStep::MapKv, 1);
            // Note: MapDummy already ran twice during lend (slabs 1 and 2); AccessDummy ran twice
            // during lend (calls 1 and 2), so call 3 is rollback's quarantine fallback!
            pool.backend_mut().inject_fault(VmmStep::AccessDummy, 3);

            let err = pool
                .lend(0, &slabs, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)
                .unwrap_err();
            assert!(
                matches!(err, ElasticVmmError::VaHoleFailStop { ref unbacked_slabs, .. } if !unbacked_slabs.is_empty()),
                "expected VaHoleFailStop, got {err:?}"
            );
        }
    }

    #[test]
    fn test_unmapped_lent_trap_is_exempted_only_when_flag_is_explicitly_passed() {
        let mut pool = make_pool(&[3]);
        pool.reserve_sidecar(0, MIN_ELASTIC_SLAB_BYTES).unwrap();
        let slab = SlabId { plane: 0, slab: 1 };

        pool.lend(
            0,
            &[slab],
            &[],
            std::ptr::null_mut(),
            ElasticVmmFlags::TEST_UNMAPPED_LENT_TRAP,
        )
        .unwrap();

        // Reading the lent KV VA must fault (unmapped trap works!).
        assert!(pool.backend().read_kv_va(slab).is_err());
        // With the explicit test flag, verify_no_kv_va_holes exempts it.
        pool.verify_no_kv_va_holes(ElasticVmmFlags::TEST_UNMAPPED_LENT_TRAP)
            .unwrap();
        // Without the test flag, verify_no_kv_va_holes MUST fail-stop!
        assert!(pool
            .verify_no_kv_va_holes(ElasticVmmFlags::NONE)
            .unwrap_err()
            .is_fail_stop());

        // Reclaim restores confirmed scrubbed KvRw cleanly.
        pool.reclaim(
            0,
            &[],
            std::ptr::null_mut(),
            ElasticVmmFlags::TEST_UNMAPPED_LENT_TRAP,
        )
        .unwrap();
        pool.verify_no_kv_va_holes(ElasticVmmFlags::NONE).unwrap();
        assert_eq!(pool.backend().read_kv_va(slab).unwrap(), [0u8; 64]);
    }

    #[test]
    fn stepped_pool_drop_destroys_by_default_and_abandon_pool_disarms_drop() {
        // 1. Dropping a live pool invokes destroy_backend() once (mirrors NativeElasticVmmPool::Drop).
        {
            let pool = make_pool(&[2]);
            let destroy_calls = Arc::clone(&pool.backend().destroy_calls);
            let abandoned_flag = Arc::clone(&pool.backend().abandoned_flag);
            assert_eq!(destroy_calls.load(Ordering::SeqCst), 0);
            assert!(!abandoned_flag.load(Ordering::SeqCst));
            drop(pool);
            assert_eq!(destroy_calls.load(Ordering::SeqCst), 1);
            assert!(!abandoned_flag.load(Ordering::SeqCst));
        }

        // 2. Explicit destroy_pool() followed by Drop invokes destroy_backend() exactly once.
        {
            let mut pool = make_pool(&[2]);
            let destroy_calls = Arc::clone(&pool.backend().destroy_calls);
            let abandoned_flag = Arc::clone(&pool.backend().abandoned_flag);
            pool.destroy_pool().unwrap();
            assert_eq!(destroy_calls.load(Ordering::SeqCst), 1);
            drop(pool);
            assert_eq!(destroy_calls.load(Ordering::SeqCst), 1);
            assert!(!abandoned_flag.load(Ordering::SeqCst));
        }

        // 3. abandon_pool() disarms both subsequent destroy_pool() and Drop so teardown never runs.
        {
            let mut pool = make_pool(&[2]);
            let destroy_calls = Arc::clone(&pool.backend().destroy_calls);
            let abandoned_flag = Arc::clone(&pool.backend().abandoned_flag);
            pool.abandon_pool();
            assert!(pool.is_abandoned());
            assert!(!pool.backend().destroyed);
            assert!(pool.backend().abandoned);
            pool.destroy_pool().unwrap();
            drop(pool);
            assert_eq!(
                destroy_calls.load(Ordering::SeqCst),
                0,
                "abandon_pool() must disarm Drop and destroy_pool()"
            );
            assert!(abandoned_flag.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn native_step_failed_display_reports_op_without_misattributing_fence() {
        let slabs = vec![SlabId { plane: 0, slab: 1 }, SlabId { plane: 0, slab: 2 }];
        let lend_err = ElasticVmmError::NativeStepFailed {
            op: "lend",
            detail: "status=-4: cuMemMap failed".into(),
            quarantined_slabs: slabs.clone(),
        };
        assert!(!lend_err.is_fail_stop());
        assert_eq!(lend_err.quarantined_slabs(), &slabs);
        let lend_msg = lend_err.to_string();
        assert!(lend_msg.contains("native lend failed"), "{lend_msg}");
        assert!(lend_msg.contains("cuMemMap failed"), "{lend_msg}");
        assert!(lend_msg.contains("quarantined_slabs=2"), "{lend_msg}");
        assert!(!lend_msg.contains("Fence"), "{lend_msg}");

        let reclaim_err = ElasticVmmError::NativeStepFailed {
            op: "reclaim",
            detail: "status=-4: zero-scrub sync failed".into(),
            quarantined_slabs: slabs.clone(),
        };
        assert!(!reclaim_err.is_fail_stop());
        assert_eq!(reclaim_err.quarantined_slabs(), &slabs);
        let reclaim_msg = reclaim_err.to_string();
        assert!(reclaim_msg.contains("native reclaim failed"), "{reclaim_msg}");
        assert!(reclaim_msg.contains("zero-scrub sync failed"), "{reclaim_msg}");
        assert!(reclaim_msg.contains("quarantined_slabs=2"), "{reclaim_msg}");
        assert!(!reclaim_msg.contains("Fence"), "{reclaim_msg}");
    }

    fn load_native_gpu_test_library() -> Result<NativeLibrary> {
        let path = match std::env::var_os("CUTEAFD_NATIVE_LIB") {
            Some(explicit) => std::path::PathBuf::from(explicit),
            None => cuteafd_core::paths::try_repo_root()
                .map_err(anyhow::Error::msg)?
                .join("native/build/libcuteafd_native.so"),
        };
        anyhow::ensure!(
            path.is_file(),
            "native elastic VMM GPU test requires libcuteafd_native.so at {} (or set CUTEAFD_NATIVE_LIB)",
            path.display()
        );
        // SAFETY: caller explicitly invoked the CUDA GPU-gated ignored test with a built native library.
        unsafe { NativeLibrary::load(path) }
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn native_gpu_lend_reclaim_cycle_and_default_stream_fence() -> Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        let library = load_native_gpu_test_library()?;
        let probe = probe_elastic_vmm(&library, 0, MIN_ELASTIC_SLAB_BYTES)?;
        anyhow::ensure!(
            probe.vmm_supported && probe.slab_aligned && probe.prot_read_supported,
            "device 0 does not support elastic VMM requirements: {probe:?}"
        );

        let mut pool = NativeElasticVmmPool::create(
            &library,
            0,
            &[4 * MIN_ELASTIC_SLAB_BYTES],
            MIN_ELASTIC_SLAB_BYTES,
            std::ptr::null_mut(),
            memory_ledger::Tag::kv("test/elastic-vmm-kv"),
            memory_ledger::Tag::kv("test/elastic-vmm-dummy"),
        )?;
        let sidecar_buf = pool.reserve_sidecar(0, 2 * MIN_ELASTIC_SLAB_BYTES)?;
        assert_eq!(sidecar_buf.flags, DEVICE_BUFFER_FLAG_VMM_ELASTIC);

        // Slab 0 is permanently pinned non-lendable.
        let slab0_err = pool
            .lend(
                0,
                &[SlabId { plane: 0, slab: 0 }, SlabId { plane: 0, slab: 1 }],
                &[],
                std::ptr::null_mut(),
                ElasticVmmFlags::NONE,
            )
            .unwrap_err();
        assert!(matches!(slab0_err, ElasticVmmError::InvalidArgument(_)));

        // Synchronizing a nullptr entry exercises the default stream (never skipped).
        let slabs = [SlabId { plane: 0, slab: 1 }, SlabId { plane: 0, slab: 2 }];
        let default_stream = [std::ptr::null_mut()];
        pool.lend(
            0,
            &slabs,
            &default_stream,
            std::ptr::null_mut(),
            ElasticVmmFlags::NONE,
        )?;
        for &id in &slabs {
            assert_eq!(pool.slab_state(id)?, SlabState::SidecarRw);
        }
        pool.verify_no_kv_va_holes(ElasticVmmFlags::NONE)?;

        pool.reclaim(
            0,
            &default_stream,
            std::ptr::null_mut(),
            ElasticVmmFlags::NONE,
        )?;
        for &id in &slabs {
            assert_eq!(pool.slab_state(id)?, SlabState::KvRw);
        }
        pool.verify_no_kv_va_holes(ElasticVmmFlags::NONE)?;
        pool.destroy_pool()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn native_gpu_fault_inject_lend_clean_rollback_and_quarantine() -> Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        let library = load_native_gpu_test_library()?;
        let slabs = [SlabId { plane: 0, slab: 1 }, SlabId { plane: 0, slab: 2 }];

        // 1. Clean Fence failure and clean MapSidecar rollback leave all slabs KvRw with empty
        // quarantined_slabs so the slot remains retryable.
        {
            let mut pool = NativeElasticVmmPool::create(
                &library,
                0,
                &[4 * MIN_ELASTIC_SLAB_BYTES],
                MIN_ELASTIC_SLAB_BYTES,
                std::ptr::null_mut(),
                memory_ledger::Tag::kv("test/elastic-vmm-kv"),
                memory_ledger::Tag::kv("test/elastic-vmm-dummy"),
            )?;
            pool.reserve_sidecar(0, 2 * MIN_ELASTIC_SLAB_BYTES)?;

            for (step, nth) in [(VmmStep::Fence, 1), (VmmStep::MapSidecar, 2)] {
                pool.set_fault_inject_for_test(Some(step), nth, None, 0)?;
                let err = pool
                    .lend(
                        0,
                        &slabs,
                        &[std::ptr::null_mut()],
                        std::ptr::null_mut(),
                        ElasticVmmFlags::TEST_FAULT_INJECT,
                    )
                    .unwrap_err();
                assert!(!err.is_fail_stop(), "expected recoverable error at {step:?}, got {err:?}");
                assert!(
                    matches!(err, ElasticVmmError::NativeStepFailed { op: "lend", .. }),
                    "expected NativeStepFailed(lend), got {err:?}"
                );
                assert!(
                    err.quarantined_slabs().is_empty(),
                    "clean rollback at {step:?} must report 0 quarantined slabs: {err:?}"
                );
                assert!(!pool.is_slot_faulted(0));
                for &id in &slabs {
                    assert_eq!(pool.slab_state(id)?, SlabState::KvRw);
                }
                pool.verify_no_kv_va_holes(ElasticVmmFlags::NONE)?;
            }

            // Clearing fault injection allows subsequent lend + reclaim to succeed cleanly.
            pool.set_fault_inject_for_test(None, 0, None, 0)?;
            pool.lend(0, &slabs, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)?;
            pool.reclaim(0, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)?;
            pool.destroy_pool()?;
        }

        // 2. Rollback failures (ZeroScrubEnqueue nth=2, ZeroScrubSync nth=1, UnmapSidecar nth=1)
        // drain queued scrubs before unmapping, quarantine affected slabs to DummyRo, and surface
        // every non-KvRw slab in `err.quarantined_slabs()`.
        for (rb_step, rb_nth) in [
            (VmmStep::ZeroScrubEnqueue, 2),
            (VmmStep::ZeroScrubSync, 1),
            (VmmStep::UnmapSidecar, 1),
        ] {
            let mut pool = NativeElasticVmmPool::create(
                &library,
                0,
                &[4 * MIN_ELASTIC_SLAB_BYTES],
                MIN_ELASTIC_SLAB_BYTES,
                std::ptr::null_mut(),
                memory_ledger::Tag::kv("test/elastic-vmm-kv"),
                memory_ledger::Tag::kv("test/elastic-vmm-dummy"),
            )?;
            pool.reserve_sidecar(0, 2 * MIN_ELASTIC_SLAB_BYTES)?;
            pool.set_fault_inject_for_test(
                Some(VmmStep::AccessSidecar),
                1,
                Some(rb_step),
                rb_nth,
            )?;
            let err = pool
                .lend(
                    0,
                    &slabs,
                    &[],
                    std::ptr::null_mut(),
                    ElasticVmmFlags::TEST_FAULT_INJECT,
                )
                .unwrap_err();
            assert!(!err.is_fail_stop(), "dummy quarantine should prevent fail-stop: {err:?}");
            assert!(
                matches!(err, ElasticVmmError::NativeStepFailed { op: "lend", .. }),
                "expected NativeStepFailed(lend), got {err:?}"
            );
            assert!(
                !err.quarantined_slabs().is_empty(),
                "rollback failure at {rb_step:?} must surface quarantined slabs in typed error"
            );
            assert!(pool.is_slot_faulted(0));
            for &qid in err.quarantined_slabs() {
                assert_eq!(pool.slab_state(qid)?, SlabState::QuarantinedDummyRo);
            }
            pool.verify_no_kv_va_holes(ElasticVmmFlags::NONE)?;
            pool.destroy_pool()?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn native_gpu_fault_inject_reclaim_scrub_and_quarantine() -> Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        let library = load_native_gpu_test_library()?;
        let slabs = [SlabId { plane: 0, slab: 1 }, SlabId { plane: 0, slab: 2 }];

        // 1. Pre-op reclaim Fence failure leaves slabs in SidecarRw with empty quarantined_slabs.
        {
            let mut pool = NativeElasticVmmPool::create(
                &library,
                0,
                &[4 * MIN_ELASTIC_SLAB_BYTES],
                MIN_ELASTIC_SLAB_BYTES,
                std::ptr::null_mut(),
                memory_ledger::Tag::kv("test/elastic-vmm-kv"),
                memory_ledger::Tag::kv("test/elastic-vmm-dummy"),
            )?;
            pool.reserve_sidecar(0, 2 * MIN_ELASTIC_SLAB_BYTES)?;
            pool.lend(0, &slabs, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)?;

            pool.set_fault_inject_for_test(Some(VmmStep::Fence), 1, None, 0)?;
            let err = pool
                .reclaim(
                    0,
                    &[],
                    std::ptr::null_mut(),
                    ElasticVmmFlags::TEST_FAULT_INJECT,
                )
                .unwrap_err();
            assert!(!err.is_fail_stop());
            assert!(
                matches!(err, ElasticVmmError::NativeStepFailed { op: "reclaim", .. }),
                "expected NativeStepFailed(reclaim), got {err:?}"
            );
            assert!(err.quarantined_slabs().is_empty());
            for &id in &slabs {
                assert_eq!(pool.slab_state(id)?, SlabState::SidecarRw);
            }

            pool.set_fault_inject_for_test(None, 0, None, 0)?;
            pool.reclaim(0, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)?;
            pool.destroy_pool()?;
        }

        // 2. Reclaim ZeroScrubEnqueue (nth=2) and ZeroScrubSync (nth=1) drain queued memsets
        // before unmapping and quarantine all slabs to DummyRo.
        for (step, nth) in [(VmmStep::ZeroScrubEnqueue, 2), (VmmStep::ZeroScrubSync, 1)] {
            let mut pool = NativeElasticVmmPool::create(
                &library,
                0,
                &[4 * MIN_ELASTIC_SLAB_BYTES],
                MIN_ELASTIC_SLAB_BYTES,
                std::ptr::null_mut(),
                memory_ledger::Tag::kv("test/elastic-vmm-kv"),
                memory_ledger::Tag::kv("test/elastic-vmm-dummy"),
            )?;
            pool.reserve_sidecar(0, 2 * MIN_ELASTIC_SLAB_BYTES)?;
            pool.lend(0, &slabs, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)?;
            pool.set_fault_inject_for_test(Some(step), nth, None, 0)?;

            let err = pool
                .reclaim(
                    0,
                    &[],
                    std::ptr::null_mut(),
                    ElasticVmmFlags::TEST_FAULT_INJECT,
                )
                .unwrap_err();
            assert!(!err.is_fail_stop());
            assert!(
                matches!(err, ElasticVmmError::NativeStepFailed { op: "reclaim", .. }),
                "expected NativeStepFailed(reclaim), got {err:?}"
            );
            assert_eq!(err.quarantined_slabs(), &slabs);
            for &id in &slabs {
                assert_eq!(pool.slab_state(id)?, SlabState::QuarantinedDummyRo);
            }
            pool.verify_no_kv_va_holes(ElasticVmmFlags::NONE)?;
            pool.destroy_pool()?;
        }

        // 3. Reclaim scrub failure + fallback MapDummy failure triggers VaHoleFailStop.
        {
            let mut pool = NativeElasticVmmPool::create(
                &library,
                0,
                &[4 * MIN_ELASTIC_SLAB_BYTES],
                MIN_ELASTIC_SLAB_BYTES,
                std::ptr::null_mut(),
                memory_ledger::Tag::kv("test/elastic-vmm-kv"),
                memory_ledger::Tag::kv("test/elastic-vmm-dummy"),
            )?;
            pool.reserve_sidecar(0, 2 * MIN_ELASTIC_SLAB_BYTES)?;
            pool.lend(0, &slabs, &[], std::ptr::null_mut(), ElasticVmmFlags::NONE)?;
            pool.set_fault_inject_for_test(
                Some(VmmStep::ZeroScrubSync),
                1,
                Some(VmmStep::MapDummy),
                1,
            )?;

            let err = pool
                .reclaim(
                    0,
                    &[],
                    std::ptr::null_mut(),
                    ElasticVmmFlags::TEST_FAULT_INJECT,
                )
                .unwrap_err();
            assert!(err.is_fail_stop(), "expected VaHoleFailStop, got {err:?}");
            assert!(pool.verify_no_kv_va_holes(ElasticVmmFlags::NONE).unwrap_err().is_fail_stop());
            pool.destroy_pool()?;
        }
        Ok(())
    }
}
