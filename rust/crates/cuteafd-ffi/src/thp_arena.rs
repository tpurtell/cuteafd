//! Transparent Huge Page (THP) anonymous host arena allocator (RFC #425 R2 §2, B4, I4).
//!
//! Contracts enforced across all policies:
//! - Strictly 2 MiB-aligned size and virtual base address (`PROT_NONE` guard pages on both sides
//!   isolate the arena VMA in `/proc/self/smaps`).
//! - Uses `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` + `mprotect(PROT_READ | PROT_WRITE)` +
//!   `madvise(MADV_DONTFORK)` + `madvise(MADV_HUGEPAGE)` + base-page fault-in +
//!   `madvise(MADV_COLLAPSE)` + explicit `/proc/self/smaps` verification.
//! - **Policies**:
//!   - [`ThpAllocationPolicy::Strict`]: mandatory 100% 2 MiB THP backing (`Rss == size`,
//!     `AnonHugePages == size`, no `nh` flag; zero 4 KiB fallback).
//!   - [`ThpAllocationPolicy::SparkBestEffort`]: for large Spark RemoteArenas (`remote-arena/kv`,
//!     `remote-arena/engram`). Still fails closed when THP is disabled (`[never]`), unreadable, or
//!     non-2 MiB PMD, and still certifies `Rss == size` and `nohuge_flag == false` via
//!     `/proc/self/smaps`, while running chunked best-effort `MADV_COLLAPSE` (`64 MiB` chunks with
//!     `2 MiB` sub-chunk fallback) so fragmented 2 MiB PMDs on UMA Sparks are skipped cleanly
//!     instead of aborting a multi-GiB arena on the first `ENOMEM`.
//!   - [`ThpAllocationPolicy::BestEffort`]: for small coordinator RDMA landings (`RowCache`),
//!     tolerating THP `[never]` or `MADV_COLLAPSE` `ENOMEM` with clean 4 KiB base-page fallback.
//! - **Zero `mlock` and zero `memory.low`**: pinning happens exclusively via RDMA `ibv_reg_mr`,
//!   with `RLIMIT_MEMLOCK` verified upfront.
//! - Named `memory_ledger` accounting under `Space::Pinned`, device `-1` (`remote-arena/kv`,
//!   `remote-arena/engram`, or `v41/engram-row-cache`), retired automatically on drop/abort.

use crate::memory_ledger::{self, Space, Tag};
use cuteafd_core::remote_arena::{
    registration_overhead_bytes_for_backing, RemoteArenaOwner, RemoteArenaRefusal,
    REMOTE_ARENA_THP_BYTES,
};
use std::ffi::c_void;
use std::fs;
use std::io;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use thiserror::Error;

/// Linux UAPI `MADV_COLLAPSE` (Linux 6.1+): synchronously collapse anonymous pages into 2 MiB PMDs.
const MADV_COLLAPSE: libc::c_int = 25;

/// Bounded chunk size for Spark best-effort `MADV_COLLAPSE` sweeps (64 MiB = 32 x 2 MiB PMDs).
///
/// Sweeping at 64 MiB avoids issuing tens of thousands of syscalls on contiguous multi-GiB arenas
/// while falling back to 2 MiB sub-chunks inside any chunk that returns `ENOMEM`, maximizing
/// collapsed 2 MiB PMDs without aborting on the first fragmented PMD.
pub const SPARK_COLLAPSE_CHUNK_BYTES: usize = 32 * REMOTE_ARENA_THP_BYTES;

/// Result of one 2 MiB-aligned `madvise(MADV_COLLAPSE)` attempt on a VMA slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollapseOutcome {
    /// Kernel collapsed the slice (or every PMD in the slice was already 2 MiB THP).
    Collapsed,
    /// Kernel returned `ENOMEM` (insufficient contiguous order-9 frames for this slice).
    NoContiguousMemory,
    /// Kernel returned `EINVAL` (pre-6.1 kernel without `MADV_COLLAPSE` support).
    Unsupported,
}

/// Process-wide lock serializing THP admission checks (`MemAvailable`/`CommitLimit`/
/// `RLIMIT_MEMLOCK`) and reservation/MR-registration transitions so concurrent arena allocations
/// cannot race past memory headroom or `RLIMIT_MEMLOCK` or observe transient double-counting
/// against kernel `VmPin`. Released before slow `mmap`/fault-in/`MADV_COLLAPSE`/`smaps` work so
/// multi-GB allocations never stall other threads' `set_mr_registered` or drops.
static THP_ADMISSION_LOCK: Mutex<()> = Mutex::new(());

/// Total bytes of live or in-progress [`ThpHostArena`] allocations not currently pinned in kernel
/// `VmPin` (reserved prior to fault-in/registration, or temporarily between MR deregistration
/// and re-registration). Disjoint from `/proc/self/status` `VmPin + VmLck`.
static UNREGISTERED_THP_BYTES: AtomicU64 = AtomicU64::new(0);

/// Total bytes of in-progress [`ThpHostArena`] memory headroom reserved after admission under
/// `THP_ADMISSION_LOCK`:
/// - Pre-fault arena bytes (`bytes`), released immediately after `write_volatile` base-page
///   fault-in completes (once `/proc/meminfo`'s `MemAvailable` and `MemFree` reflect the resident
///   pages).
/// - Collapse scratch bytes (`REMOTE_ARENA_THP_BYTES`, 2 MiB), retained until `MADV_COLLAPSE`
///   completes (or initial `smaps` proves no collapse is needed) so concurrent admissions cannot
///   consume the compaction headroom budgeted by `check_thp_admission_locked`.
///
/// Subtracted from live `/proc/meminfo` headroom (`admissible_bytes` and `commit_available_bytes`)
/// so concurrent allocations cannot double-spend uncommitted RAM or collapse scratch.
///
/// **Deliberate conservative window under `overcommit_memory=2`:** Linux charges `Committed_AS`
/// earlier at `mprotect(PROT_READ | PROT_WRITE)`, whereas `IN_FLIGHT_THP_RESERVATION_BYTES` holds
/// the arena's `bytes` until `write_volatile` fault-in finishes. Between `mprotect(RW)` and the
/// end of `write_volatile` fault-in, those arena bytes are therefore deliberately double-counted
/// on the `overcommit=2` commit check (`Committed_AS` already charged at `mprotect` plus
/// `IN_FLIGHT_THP_RESERVATION_BYTES`). This brief window is intentionally conservative: it can
/// never double-spend commit headroom or risk `ENOMEM`, avoids splitting a second counter across
/// `mprotect`, and drops immediately once fault-in completes (before `MADV_COLLAPSE`, `smaps`, or
/// steady state).
static IN_FLIGHT_THP_RESERVATION_BYTES: AtomicU64 = AtomicU64::new(0);

fn thp_admission_lock() -> MutexGuard<'static, ()> {
    THP_ADMISSION_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Fail-closed atomic subtraction for THP accounting counters (never wraps `u64` in release).
fn checked_sub_counter(
    counter: &AtomicU64,
    counter_name: &'static str,
    bytes: u64,
    context: &'static str,
) -> bool {
    match counter.try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
        current.checked_sub(bytes)
    }) {
        Ok(_) => true,
        Err(current) => {
            tracing::error!(
                counter = counter_name,
                current,
                requested = bytes,
                context,
                "THP accounting counter underflow prevented; counter left unchanged"
            );
            false
        }
    }
}

fn sub_unregistered_thp_bytes(bytes: u64, context: &'static str) -> bool {
    checked_sub_counter(
        &UNREGISTERED_THP_BYTES,
        "UNREGISTERED_THP_BYTES",
        bytes,
        context,
    )
}

fn sub_in_flight_thp_bytes(bytes: u64, context: &'static str) -> bool {
    checked_sub_counter(
        &IN_FLIGHT_THP_RESERVATION_BYTES,
        "IN_FLIGHT_THP_RESERVATION_BYTES",
        bytes,
        context,
    )
}

/// RAII rollback guard for bytes reserved in `UNREGISTERED_THP_BYTES` while slow `mmap`,
/// fault-in, `MADV_COLLAPSE`, and `smaps` verification run outside `THP_ADMISSION_LOCK`.
struct UnregisteredReservationGuard {
    bytes: u64,
    armed: bool,
}

impl UnregisteredReservationGuard {
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for UnregisteredReservationGuard {
    fn drop(&mut self) {
        if self.armed {
            let _admission_guard = thp_admission_lock();
            sub_unregistered_thp_bytes(self.bytes, "ThpHostArena::allocate rollback");
        }
    }
}

/// RAII guard for one slice of `IN_FLIGHT_THP_RESERVATION_BYTES` (either the pre-fault arena
/// reservation dropped right after base-page fault-in, or the 2 MiB `collapse_scratch_bytes`
/// reservation dropped right after `MADV_COLLAPSE` / initial-THP `smaps` certification).
/// Automatically released on any early error or unwind.
struct InFlightReservationGuard {
    bytes: u64,
    context: &'static str,
}

impl Drop for InFlightReservationGuard {
    fn drop(&mut self) {
        let _admission_guard = thp_admission_lock();
        sub_in_flight_thp_bytes(self.bytes, self.context);
    }
}

/// Returns the current byte total of live [`ThpHostArena`] allocations not yet accounted in
/// kernel `VmPin` via an active RDMA MR.
pub fn unregistered_thp_bytes() -> u64 {
    UNREGISTERED_THP_BYTES.load(Ordering::Acquire)
}

/// Returns the current byte total reserved in `IN_FLIGHT_THP_RESERVATION_BYTES` across
/// in-progress [`ThpHostArena`] allocations (pre-fault arena bytes plus active 2 MiB collapse
/// scratch).
pub fn in_flight_thp_reservation_bytes() -> u64 {
    IN_FLIGHT_THP_RESERVATION_BYTES.load(Ordering::Acquire)
}

/// Typed errors from the strict 2 MiB THP host arena allocator.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ThpArenaError {
    #[error("arena size {bytes} must be nonzero and a multiple of 2 MiB ({REMOTE_ARENA_THP_BYTES})")]
    InvalidSize { bytes: usize },
    #[error("host base page size {page_bytes} is invalid for 2 MiB THP")]
    InvalidBasePageSize { page_bytes: usize },
    #[error("2 MiB THP unavailable on host: {detail}")]
    ThpUnavailable { detail: String },
    #[error("Linux memory admission data missing or invalid: {detail}")]
    AdmissionDataMissing { detail: String },
    #[error(
        "insufficient measured memory headroom: required {required_bytes} B, admissible {admissible_bytes} B (overcommit={overcommit_mode}, commit_available={commit_available_bytes} B)"
    )]
    InsufficientHeadroom {
        required_bytes: u64,
        admissible_bytes: u64,
        overcommit_mode: i32,
        commit_available_bytes: u64,
    },
    #[error(
        "RLIMIT_MEMLOCK ({limit_bytes} B) below required pinned bytes ({already_pinned_bytes} B already pinned + {requested_bytes} B arena)"
    )]
    MemlockInsufficient {
        limit_bytes: u64,
        already_pinned_bytes: u64,
        requested_bytes: u64,
    },
    #[error("system call `{op}` failed: {detail}")]
    SyscallFailed { op: &'static str, detail: String },
    #[error("2 MiB THP smaps verification failed (no 4 KiB fallback): {detail}")]
    SmapsVerificationFailed { detail: String },
}

impl ThpArenaError {
    pub fn to_refusal(&self) -> RemoteArenaRefusal {
        match self {
            Self::InvalidSize { bytes } => RemoteArenaRefusal::InvalidSize { bytes: *bytes },
            Self::InvalidBasePageSize { page_bytes } => RemoteArenaRefusal::ThpUnavailable {
                detail: format!("invalid base page size {page_bytes}"),
            },
            Self::ThpUnavailable { detail } | Self::AdmissionDataMissing { detail } => {
                RemoteArenaRefusal::ThpUnavailable {
                    detail: detail.clone(),
                }
            }
            Self::InsufficientHeadroom {
                required_bytes,
                admissible_bytes,
                ..
            } => RemoteArenaRefusal::InsufficientHeadroom {
                required_bytes: *required_bytes,
                admissible_bytes: *admissible_bytes,
            },
            Self::MemlockInsufficient {
                limit_bytes,
                already_pinned_bytes,
                requested_bytes,
            } => RemoteArenaRefusal::MemlockInsufficient {
                limit_bytes: *limit_bytes,
                already_pinned_bytes: *already_pinned_bytes,
                arena_bytes: *requested_bytes,
            },
            Self::SyscallFailed { op, detail } => RemoteArenaRefusal::ThpUnavailable {
                detail: format!("{op}: {detail}"),
            },
            Self::SmapsVerificationFailed { detail } => RemoteArenaRefusal::ThpVerificationFailed {
                detail: detail.clone(),
            },
        }
    }
}

/// Measured admission breakdown computed from `/proc/meminfo`, `/proc/zoneinfo`,
/// `/proc/sys/vm/overcommit_memory`, and `RLIMIT_MEMLOCK` (mirrors R2 `memory.hpp:99-186`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThpAdmissionReport {
    pub arena_bytes: u64,
    pub base_page_bytes: u64,
    pub mem_available_bytes: u64,
    pub mem_free_plus_inactive_file_bytes: u64,
    pub admissible_bytes: u64,
    pub zone_high_low_bytes: u64,
    pub page_metadata_bytes: u64,
    pub collapse_scratch_bytes: u64,
    pub required_bytes: u64,
    pub overcommit_mode: i32,
    pub commit_available_bytes: u64,
    pub already_pinned_bytes: u64,
    pub registration_estimate_bytes: u64,
}

/// Verified `/proc/self/smaps` summary for the isolated arena VMA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmapsVmaCheck {
    pub rss_kib: u64,
    pub anon_huge_kib: u64,
    pub kernel_page_kib: u64,
    pub mmu_page_kib: u64,
    pub nohuge_flag: bool,
}

/// System probe interface, injectable for deterministic CPU refusal tests.
pub trait ThpSystem {
    fn base_page_size(&self) -> Result<usize, ThpArenaError>;
    fn read_thp_enabled(&self) -> Result<String, ThpArenaError>;
    fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError>;
    fn read_meminfo(&self) -> Result<String, ThpArenaError>;
    fn read_zoneinfo(&self) -> Result<String, ThpArenaError>;
    fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError>;
    /// Returns `None` for `RLIM_INFINITY`, or `Some(limit_bytes)`.
    fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError>;
    /// Reads `/proc/self/status` so `RLIMIT_MEMLOCK` admission accounts for already-pinned
    /// (`VmPin`/`VmLck`) memory in this process. Defaults to `Ok(None)` for minimal test doubles.
    fn read_self_status(&self) -> Result<Option<String>, ThpArenaError> {
        Ok(None)
    }
    fn read_self_smaps(&self) -> Result<String, ThpArenaError>;
    /// Reads `/proc/self/smaps` text to certify the isolated VMA `[start, start + bytes)`.
    /// Defaults to [`Self::read_self_smaps`].
    fn read_self_smaps_for(&self, _start: usize, _bytes: usize) -> Result<String, ThpArenaError> {
        self.read_self_smaps()
    }
    /// Synchronously collapses anonymous pages in `[ptr, ptr + bytes)` into 2 MiB PMDs
    /// (`madvise(MADV_COLLAPSE)`). Returns `Ok(())` on `EINVAL` (pre-6.1 kernel) so the
    /// subsequent `/proc/self/smaps` check remains the strict 100% `AnonHugePages` gate.
    ///
    /// # Safety
    /// `[ptr, ptr + bytes)` must be a live, 2 MiB-aligned RW anonymous mapping owned by caller.
    unsafe fn collapse_huge_pages(&self, ptr: *mut c_void, bytes: usize)
        -> Result<(), ThpArenaError>;

    /// Synchronously collapses anonymous pages in one 2 MiB-aligned VMA slice `[ptr, ptr + bytes)`,
    /// distinguishing `ENOMEM` ([`CollapseOutcome::NoContiguousMemory`]) and `EINVAL`
    /// ([`CollapseOutcome::Unsupported`]) from fatal syscall errors (`EFAULT`, `EACCES`, etc.).
    ///
    /// Default implementation delegates to [`Self::collapse_huge_pages`] so minimal test doubles
    /// continue working seamlessly without implementing both methods.
    ///
    /// # Safety
    /// `[ptr, ptr + bytes)` must be a live, 2 MiB-aligned RW anonymous mapping owned by caller.
    unsafe fn collapse_huge_pages_chunk(
        &self,
        ptr: *mut c_void,
        bytes: usize,
    ) -> Result<CollapseOutcome, ThpArenaError> {
        // SAFETY: caller guarantees `[ptr, ptr + bytes)` is a live 2 MiB-aligned RW VMA slice.
        match unsafe { self.collapse_huge_pages(ptr, bytes) } {
            Ok(()) => Ok(CollapseOutcome::Collapsed),
            Err(ThpArenaError::SyscallFailed { op, detail })
                if op == "madvise(MADV_COLLAPSE)"
                    && (detail.contains("os error 12")
                        || detail.contains("Cannot allocate memory")
                        || detail.contains("ENOMEM")) =>
            {
                Ok(CollapseOutcome::NoContiguousMemory)
            }
            Err(err) => Err(err),
        }
    }
}

/// Real Linux procfs/sysfs/rlimit system probe.
#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxThpSystem;

impl ThpSystem for LinuxThpSystem {
    fn base_page_size(&self) -> Result<usize, ThpArenaError> {
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if size <= 0 {
            return Err(ThpArenaError::InvalidBasePageSize { page_bytes: 0 });
        }
        Ok(size as usize)
    }

    fn read_thp_enabled(&self) -> Result<String, ThpArenaError> {
        fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled").map_err(|e| {
            ThpArenaError::ThpUnavailable {
                detail: format!("cannot read /sys/kernel/mm/transparent_hugepage/enabled: {e}"),
            }
        })
    }

    fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> {
        let raw =
            fs::read_to_string("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size").map_err(
                |e| ThpArenaError::ThpUnavailable {
                    detail: format!(
                        "cannot read /sys/kernel/mm/transparent_hugepage/hpage_pmd_size: {e}"
                    ),
                },
            )?;
        raw.trim().parse::<u64>().map_err(|e| ThpArenaError::ThpUnavailable {
            detail: format!("invalid hpage_pmd_size `{}`: {e}", raw.trim()),
        })
    }

    fn read_meminfo(&self) -> Result<String, ThpArenaError> {
        fs::read_to_string("/proc/meminfo").map_err(|e| ThpArenaError::AdmissionDataMissing {
            detail: format!("cannot read /proc/meminfo: {e}"),
        })
    }

    fn read_zoneinfo(&self) -> Result<String, ThpArenaError> {
        fs::read_to_string("/proc/zoneinfo").map_err(|e| ThpArenaError::AdmissionDataMissing {
            detail: format!("cannot read /proc/zoneinfo: {e}"),
        })
    }

    fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> {
        let raw = fs::read_to_string("/proc/sys/vm/overcommit_memory").map_err(|e| {
            ThpArenaError::AdmissionDataMissing {
                detail: format!("cannot read /proc/sys/vm/overcommit_memory: {e}"),
            }
        })?;
        raw.trim()
            .parse::<i32>()
            .map_err(|e| ThpArenaError::AdmissionDataMissing {
                detail: format!("invalid /proc/sys/vm/overcommit_memory `{}`: {e}", raw.trim()),
            })
    }

    fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `limit` is a valid writable `libc::rlimit`.
        let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) };
        if rc != 0 {
            return Err(ThpArenaError::SyscallFailed {
                op: "getrlimit(RLIMIT_MEMLOCK)",
                detail: io::Error::last_os_error().to_string(),
            });
        }
        if limit.rlim_cur == libc::RLIM_INFINITY {
            Ok(None)
        } else {
            Ok(Some(limit.rlim_cur))
        }
    }

    fn read_self_status(&self) -> Result<Option<String>, ThpArenaError> {
        fs::read_to_string("/proc/self/status")
            .map(Some)
            .map_err(|e| ThpArenaError::AdmissionDataMissing {
                detail: format!("cannot read /proc/self/status: {e}"),
            })
    }

    fn read_self_smaps(&self) -> Result<String, ThpArenaError> {
        fs::read_to_string("/proc/self/smaps").map_err(|e| ThpArenaError::SmapsVerificationFailed {
            detail: format!("cannot read /proc/self/smaps: {e}"),
        })
    }

    unsafe fn collapse_huge_pages(
        &self,
        ptr: *mut c_void,
        bytes: usize,
    ) -> Result<(), ThpArenaError> {
        // Retry briefly only on transient EAGAIN; ENOMEM or other errors fail closed immediately
        // (no 4 KiB fallback).
        // SAFETY: caller guarantees `[ptr, ptr + bytes)` is a live 2 MiB-aligned RW VMA.
        match unsafe { self.collapse_huge_pages_chunk(ptr, bytes)? } {
            CollapseOutcome::Collapsed | CollapseOutcome::Unsupported => Ok(()),
            CollapseOutcome::NoContiguousMemory => Err(ThpArenaError::SyscallFailed {
                op: "madvise(MADV_COLLAPSE)",
                detail: io::Error::from_raw_os_error(libc::ENOMEM).to_string(),
            }),
        }
    }

    unsafe fn collapse_huge_pages_chunk(
        &self,
        ptr: *mut c_void,
        bytes: usize,
    ) -> Result<CollapseOutcome, ThpArenaError> {
        // Retry briefly on transient EAGAIN, then treat persistent EAGAIN like ENOMEM (#757,
        // relaxing #407) so chunked Spark collapse skips those PMDs onto normal pages instead of
        // aborting startup; strict mode and fatal errors (`EFAULT`, `EACCES`, `EPERM`) still fail.
        collapse_slice_with_retry(|| {
            // SAFETY: caller guarantees `[ptr, ptr + bytes)` is a live 2 MiB-aligned RW VMA slice.
            if unsafe { libc::madvise(ptr, bytes, MADV_COLLAPSE) } == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            }
        })
    }
}

fn collapse_slice_with_retry(
    mut madvise_fn: impl FnMut() -> io::Result<()>,
) -> Result<CollapseOutcome, ThpArenaError> {
    for attempt in 0..3 {
        match madvise_fn() {
            Ok(()) => return Ok(CollapseOutcome::Collapsed),
            Err(err) => match err.raw_os_error() {
                Some(libc::EINVAL) => return Ok(CollapseOutcome::Unsupported),
                Some(libc::EAGAIN) if attempt < 2 => {
                    std::thread::yield_now();
                    continue;
                }
                Some(libc::ENOMEM | libc::EAGAIN) => return Ok(CollapseOutcome::NoContiguousMemory),
                _ => {
                    return Err(ThpArenaError::SyscallFailed {
                        op: "madvise(MADV_COLLAPSE)",
                        detail: err.to_string(),
                    });
                }
            },
        }
    }
    unreachable!()
}

/// Validates `/sys/kernel/mm/transparent_hugepage/enabled` text.
/// Accepts `[always]` or `[madvise]`; refuses `[never]` or malformed text.
pub fn verify_thp_enabled_mode(enabled_text: &str) -> Result<(), ThpArenaError> {
    let active = enabled_text
        .split_whitespace()
        .find(|tok| tok.starts_with('[') && tok.ends_with(']'));
    match active {
        Some("[always]") | Some("[madvise]") => Ok(()),
        Some(other) => Err(ThpArenaError::ThpUnavailable {
            detail: format!("transparent_hugepage/enabled mode is {other}; 2 MiB THP requires [always] or [madvise]"),
        }),
        None => Err(ThpArenaError::ThpUnavailable {
            detail: format!("cannot parse transparent_hugepage/enabled: `{}`", enabled_text.trim()),
        }),
    }
}

/// Parses `/proc/zoneinfo` low/high watermarks across all memory zones (R2 `memory.hpp:101-123`).
pub fn parse_zoneinfo_watermark_pages(zoneinfo: &str) -> Result<u64, ThpArenaError> {
    let mut total = 0u64;
    let mut low = 0u64;
    let mut waiting_high = false;
    let mut found_any = false;

    for line in zoneinfo.lines() {
        let mut parts = line.split_whitespace();
        let Some(name) = parts.next() else {
            continue;
        };
        if name != "low" && name != "high" {
            continue;
        }
        let Some(val_str) = parts.next() else {
            return Err(ThpArenaError::AdmissionDataMissing {
                detail: format!("missing value for zoneinfo `{name}`"),
            });
        };
        let value = val_str
            .parse::<u64>()
            .map_err(|e| ThpArenaError::AdmissionDataMissing {
                detail: format!("invalid zoneinfo `{name}` value `{val_str}`: {e}"),
            })?;
        if name == "low" && !waiting_high {
            waiting_high = true;
            low = value;
        } else if name == "high" && waiting_high && value >= low {
            total = total.saturating_add(value - low);
            waiting_high = false;
            found_any = true;
        } else {
            return Err(ThpArenaError::AdmissionDataMissing {
                detail: "inconsistent /proc/zoneinfo low/high watermark ordering".into(),
            });
        }
    }

    if !found_any || waiting_high {
        return Err(ThpArenaError::AdmissionDataMissing {
            detail: "incomplete /proc/zoneinfo watermarks".into(),
        });
    }
    Ok(total)
}

#[derive(Debug, Default)]
struct MeminfoFields {
    mem_available_kib: Option<u64>,
    mem_free_kib: Option<u64>,
    inactive_file_kib: Option<u64>,
    commit_limit_kib: Option<u64>,
    committed_as_kib: Option<u64>,
}

fn parse_meminfo(meminfo: &str) -> Result<MeminfoFields, ThpArenaError> {
    let mut out = MeminfoFields::default();
    for line in meminfo.lines() {
        let mut parts = line.split_whitespace();
        let (Some(key), Some(val_str), Some(unit)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if unit != "kB" {
            continue;
        }
        let Ok(value) = val_str.parse::<u64>() else {
            continue;
        };
        match key {
            "MemAvailable:" => out.mem_available_kib = Some(value),
            "MemFree:" => out.mem_free_kib = Some(value),
            "Inactive(file):" => out.inactive_file_kib = Some(value),
            "CommitLimit:" => out.commit_limit_kib = Some(value),
            "Committed_AS:" => out.committed_as_kib = Some(value),
            _ => {}
        }
    }
    if out.mem_available_kib.is_none()
        || out.mem_free_kib.is_none()
        || out.inactive_file_kib.is_none()
        || out.commit_limit_kib.is_none()
        || out.committed_as_kib.is_none()
    {
        return Err(ThpArenaError::AdmissionDataMissing {
            detail: "missing required fields in /proc/meminfo".into(),
        });
    }
    Ok(out)
}

/// Parses `VmPin` and `VmLck` (in kB) from `/proc/self/status` and returns their sum in bytes.
/// Both counters represent memory charged against per-process `RLIMIT_MEMLOCK` (`ib_umem` pins
/// `VmPin`; `mlock`/host-locked allocations charge `VmLck`).
pub fn parse_proc_status_pinned_bytes(status: &str) -> Result<u64, ThpArenaError> {
    let mut vm_pin_kib: Option<u64> = None;
    let mut vm_lck_kib: Option<u64> = None;
    for line in status.lines() {
        let mut parts = line.split_whitespace();
        let (Some(key), Some(val_str), Some(unit)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if unit != "kB" {
            continue;
        }
        let Ok(value) = val_str.parse::<u64>() else {
            continue;
        };
        match key {
            "VmPin:" => vm_pin_kib = Some(value),
            "VmLck:" => vm_lck_kib = Some(value),
            _ => {}
        }
    }
    if vm_pin_kib.is_none() && vm_lck_kib.is_none() {
        return Err(ThpArenaError::AdmissionDataMissing {
            detail: "missing VmPin/VmLck fields in /proc/self/status".into(),
        });
    }
    Ok(vm_pin_kib
        .unwrap_or(0)
        .saturating_add(vm_lck_kib.unwrap_or(0))
        .saturating_mul(1024))
}

/// Allocation policy for [`ThpHostArena`].
///
/// - [`Self::Strict`]: mandatory 100% 2 MiB THP backing (`MADV_COLLAPSE` + `/proc/self/smaps`
///   certification; zero 4 KiB fallback).
/// - [`Self::SparkBestEffort`]: policy for large Spark RemoteArenas (`remote-arena/kv`,
///   `remote-arena/engram`). Still fails closed when THP is disabled (`[never]`), unreadable, or
///   `hpage_pmd_size != 2 MiB`, and still enforces 2 MiB guard-isolated alignment, `MADV_DONTFORK`,
///   `MemAvailable`/`CommitLimit`/`RLIMIT_MEMLOCK` admission, `/proc/self/smaps` residency
///   (`Rss == bytes`, `nohuge_flag == false`), and exact `memory_ledger` accounting. Runs chunked
///   best-effort `MADV_COLLAPSE` (`64 MiB` chunks falling back to `2 MiB` sub-chunks on `ENOMEM`)
///   so fragmented UMA Sparks maximize 2 MiB THP coverage without aborting startup on the first
///   uncollapsible PMD.
/// - [`Self::BestEffort`]: requests 2 MiB THP (`MADV_HUGEPAGE`, optional `MADV_COLLAPSE` when
///   THP is enabled), and falls back cleanly to resident 4 KiB base pages on fragmented hosts
///   (e.g. `MADV_COLLAPSE` `ENOMEM`, partial `AnonHugePages`, or THP `[never]`) while still
///   enforcing 2 MiB guard-isolated alignment, `MADV_DONTFORK`, `MemAvailable`/`CommitLimit`/
///   `RLIMIT_MEMLOCK` admission, deterministic base-page fault-in, and exact `memory_ledger` +
///   `UNREGISTERED_THP_BYTES` accounting. Used for the coordinator's small pinned `RowCache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThpAllocationPolicy {
    Strict,
    SparkBestEffort,
    BestEffort,
}

/// Checks THP availability, R2 memory/zoneinfo/overcommit headroom, and `RLIMIT_MEMLOCK`
/// without mapping any memory. Serialized under [`THP_ADMISSION_LOCK`].
pub fn check_thp_admission(
    bytes: usize,
    sys: &dyn ThpSystem,
) -> Result<ThpAdmissionReport, ThpArenaError> {
    let _admission_guard = thp_admission_lock();
    let (report, _) = check_thp_admission_locked(bytes, sys, ThpAllocationPolicy::Strict)?;
    Ok(report)
}

fn check_thp_admission_locked(
    bytes: usize,
    sys: &dyn ThpSystem,
    policy: ThpAllocationPolicy,
) -> Result<(ThpAdmissionReport, bool), ThpArenaError> {
    if bytes == 0 || bytes % REMOTE_ARENA_THP_BYTES != 0 {
        return Err(ThpArenaError::InvalidSize { bytes });
    }
    let base_page = sys.base_page_size()?;
    if base_page == 0 || !base_page.is_power_of_two() || base_page > REMOTE_ARENA_THP_BYTES {
        return Err(ThpArenaError::InvalidBasePageSize {
            page_bytes: base_page,
        });
    }

    let thp_usable = match policy {
        ThpAllocationPolicy::Strict | ThpAllocationPolicy::SparkBestEffort => {
            let enabled = sys.read_thp_enabled()?;
            verify_thp_enabled_mode(&enabled)?;
            let pmd_size = sys.read_hpage_pmd_size()?;
            if pmd_size != REMOTE_ARENA_THP_BYTES as u64 {
                return Err(ThpArenaError::ThpUnavailable {
                    detail: format!(
                        "host hpage_pmd_size is {pmd_size} B, required 2 MiB ({REMOTE_ARENA_THP_BYTES} B)"
                    ),
                });
            }
            true
        }
        ThpAllocationPolicy::BestEffort => {
            match sys
                .read_thp_enabled()
                .and_then(|enabled| verify_thp_enabled_mode(&enabled))
                .and_then(|()| {
                    let pmd_size = sys.read_hpage_pmd_size()?;
                    if pmd_size == REMOTE_ARENA_THP_BYTES as u64 {
                        Ok(())
                    } else {
                        Err(ThpArenaError::ThpUnavailable {
                            detail: format!(
                                "host hpage_pmd_size is {pmd_size} B, expected 2 MiB ({REMOTE_ARENA_THP_BYTES} B)"
                            ),
                        })
                    }
                }) {
                Ok(()) => true,
                Err(err) => {
                    tracing::warn!(
                        bytes,
                        error = %err,
                        "2 MiB THP unavailable for best-effort host arena; proceeding with 4 KiB base pages"
                    );
                    false
                }
            }
        }
    };

    let mem = parse_meminfo(&sys.read_meminfo()?)?;
    let overcommit = sys.read_overcommit_memory()?;
    if !(0..=2).contains(&overcommit) {
        return Err(ThpArenaError::AdmissionDataMissing {
            detail: format!("invalid overcommit_memory={overcommit}"),
        });
    }
    let watermark_pages = parse_zoneinfo_watermark_pages(&sys.read_zoneinfo()?)?;

    let arena_u64 = bytes as u64;
    let base_u64 = base_page as u64;
    let in_flight_bytes = IN_FLIGHT_THP_RESERVATION_BYTES.load(Ordering::Acquire);
    let mem_available_bytes = mem.mem_available_kib.unwrap().saturating_mul(1024);
    let mem_free_plus_inactive_file_bytes = mem
        .mem_free_kib
        .unwrap()
        .saturating_add(mem.inactive_file_kib.unwrap())
        .saturating_mul(1024);
    let admissible_bytes = mem_available_bytes
        .min(mem_free_plus_inactive_file_bytes)
        .saturating_sub(in_flight_bytes);
    let zone_high_low_bytes = watermark_pages.saturating_mul(base_u64);
    // R2 memory.hpp:153: one PTE (8 B) + one pin descriptor (8 B) per base page.
    let page_metadata_bytes = (arena_u64 / base_u64).saturating_mul(16);
    let collapse_scratch_bytes = if thp_usable {
        REMOTE_ARENA_THP_BYTES as u64
    } else {
        0
    };
    let initial_anon_huge_bytes = if thp_usable { arena_u64 } else { 0 };
    let registration_estimate_bytes =
        registration_overhead_bytes_for_backing(arena_u64, initial_anon_huge_bytes, base_u64)
            .map_err(|e| ThpArenaError::ThpUnavailable {
                detail: e.to_string(),
            })?;
    let required_bytes = arena_u64
        .saturating_add(zone_high_low_bytes)
        .saturating_add(page_metadata_bytes)
        .saturating_add(collapse_scratch_bytes)
        .saturating_add(registration_estimate_bytes);

    let commit_limit = mem.commit_limit_kib.unwrap();
    let committed_as = mem.committed_as_kib.unwrap();
    let commit_available_bytes = commit_limit
        .saturating_sub(committed_as)
        .saturating_mul(1024)
        .saturating_sub(in_flight_bytes);
    let commit_ok = overcommit != 2 || commit_available_bytes >= arena_u64;

    if admissible_bytes < required_bytes || !commit_ok {
        return Err(ThpArenaError::InsufficientHeadroom {
            required_bytes,
            admissible_bytes,
            overcommit_mode: overcommit,
            commit_available_bytes,
        });
    }

    let unregistered_bytes = UNREGISTERED_THP_BYTES.load(Ordering::Acquire);
    let already_pinned_bytes = if let Some(limit_bytes) = sys.memlock_limit_bytes()? {
        let proc_pinned_bytes = match sys.read_self_status()? {
            Some(status) => parse_proc_status_pinned_bytes(&status)?,
            None => 0,
        };
        // `VmPin + VmLck` from `/proc/self/status` already reflects every kernel-pinned region
        // charged against `RLIMIT_MEMLOCK` (external MoE/exchange/staging MRs as well as
        // already-registered RemoteArenas). `UNREGISTERED_THP_BYTES` tracks the strictly disjoint
        // set of live `ThpHostArena` allocations not yet registered via `ibv_reg_mr` (or mid
        // re-registration). Summing these two disjoint populations avoids both double-counting
        // registered arenas and under-counting when external MRs coexist with staged arenas.
        let already_pinned = proc_pinned_bytes.saturating_add(unregistered_bytes);
        if already_pinned > limit_bytes || arena_u64 > limit_bytes - already_pinned {
            return Err(ThpArenaError::MemlockInsufficient {
                limit_bytes,
                already_pinned_bytes: already_pinned,
                requested_bytes: arena_u64,
            });
        }
        already_pinned
    } else {
        // `RLIM_INFINITY` imposes no memlock cap to enforce, so `/proc/self/status` is read
        // purely as best-effort diagnostic telemetry for `ThpAdmissionReport::already_pinned_bytes`
        // and degrades to `0` if unavailable rather than failing an unlimited host.
        let proc_pinned_bytes = match sys.read_self_status() {
            Ok(Some(status)) => parse_proc_status_pinned_bytes(&status).unwrap_or(0),
            _ => 0,
        };
        proc_pinned_bytes.saturating_add(unregistered_bytes)
    };

    Ok((
        ThpAdmissionReport {
            arena_bytes: arena_u64,
            base_page_bytes: base_u64,
            mem_available_bytes,
            mem_free_plus_inactive_file_bytes,
            admissible_bytes,
            zone_high_low_bytes,
            page_metadata_bytes,
            collapse_scratch_bytes,
            required_bytes,
            overcommit_mode: overcommit,
            commit_available_bytes,
            already_pinned_bytes,
            registration_estimate_bytes,
        },
        thp_usable,
    ))
}

/// Computes exact NIC/kernel MR registration metadata overhead from certified `/proc/self/smaps`
/// `AnonHugePages` coverage.
///
/// Rounds any non-2 MiB-aligned `AnonHugePages` count DOWN to a multiple of 2 MiB (and falls back
/// to `0` when 2 MiB THP is unusable, `nohuge_flag` is set, or `smaps.anon_huge_kib * 1024`
/// overflows / exceeds `arena_bytes`) so MR registration metadata is never understated.
fn certified_registration_overhead_bytes(
    arena_bytes: u64,
    base_page_bytes: u64,
    smaps: SmapsVmaCheck,
    thp_usable: bool,
) -> Result<u64, ThpArenaError> {
    let certified_anon_huge_bytes = if thp_usable && !smaps.nohuge_flag {
        match smaps.anon_huge_kib.checked_mul(1024) {
            Some(raw) if raw <= arena_bytes => {
                let thp_u64 = REMOTE_ARENA_THP_BYTES as u64;
                raw - (raw % thp_u64)
            }
            _ => 0,
        }
    } else {
        0
    };
    registration_overhead_bytes_for_backing(arena_bytes, certified_anon_huge_bytes, base_page_bytes)
        .map_err(|e| ThpArenaError::SmapsVerificationFailed {
            detail: e.to_string(),
        })
}

fn parse_smaps_vma_fields(smaps: &str, start: usize, bytes: usize) -> Option<SmapsVmaCheck> {
    let mut found = false;
    let mut rss_kib = 0u64;
    let mut anon_huge_kib = 0u64;
    let mut kernel_page_kib = 0u64;
    let mut mmu_page_kib = 0u64;
    let mut nohuge_flag = false;

    for line in smaps.lines() {
        if let Some((first, last)) = parse_smaps_header_range(line) {
            if found {
                break;
            }
            if first == start && last.saturating_sub(first) == bytes {
                found = true;
            }
            continue;
        }
        if !found {
            continue;
        }
        if let Some(v) = parse_smaps_kib_field(line, "Rss:") {
            rss_kib = v;
        } else if let Some(v) = parse_smaps_kib_field(line, "AnonHugePages:") {
            anon_huge_kib = v;
        } else if let Some(v) = parse_smaps_kib_field(line, "KernelPageSize:") {
            kernel_page_kib = v;
        } else if let Some(v) = parse_smaps_kib_field(line, "MMUPageSize:") {
            mmu_page_kib = v;
        } else if let Some(rest) = line.strip_prefix("VmFlags:") {
            if rest.split_whitespace().any(|flag| flag == "nh") {
                nohuge_flag = true;
            }
        }
    }

    found.then_some(SmapsVmaCheck {
        rss_kib,
        anon_huge_kib,
        kernel_page_kib,
        mmu_page_kib,
        nohuge_flag,
    })
}

/// Parses `/proc/self/smaps` and certifies that the isolated VMA `[start, start + bytes)` is
/// 100% resident and 100% backed by 2 MiB transparent huge pages (`AnonHugePages == bytes/1024`,
/// `Rss == bytes/1024`, no `nh` VmFlag). Rejects partial THP or 4 KiB fallback.
pub fn verify_smaps_thp(
    smaps: &str,
    start: usize,
    bytes: usize,
) -> Result<SmapsVmaCheck, ThpArenaError> {
    if bytes == 0 || bytes % REMOTE_ARENA_THP_BYTES != 0 {
        return Err(ThpArenaError::InvalidSize { bytes });
    }
    let expected_kib = (bytes / 1024) as u64;
    let Some(check) = parse_smaps_vma_fields(smaps, start, bytes) else {
        return Err(ThpArenaError::SmapsVerificationFailed {
            detail: format!(
                "isolated VMA [{start:#x}, {:#x}) ({bytes} B) not found in /proc/self/smaps",
                start + bytes
            ),
        });
    };
    if check.nohuge_flag || check.rss_kib != expected_kib || check.anon_huge_kib != expected_kib {
        return Err(ThpArenaError::SmapsVerificationFailed {
            detail: format!(
                "VMA [{start:#x}, +{bytes}) is not 100% 2 MiB THP backed: expected_kib={expected_kib}, rss_kib={}, anon_huge_kib={}, kernel_page_kib={}, mmu_page_kib={}, nohuge={}",
                check.rss_kib,
                check.anon_huge_kib,
                check.kernel_page_kib,
                check.mmu_page_kib,
                check.nohuge_flag,
            ),
        });
    }
    Ok(check)
}

/// Parses `/proc/self/smaps` and certifies that the isolated VMA `[start, start + bytes)` is
/// 100% resident (`Rss == bytes/1024`), does not carry the `nh` (`MADV_NOHUGEPAGE`) VmFlag, and
/// reports a valid `AnonHugePages <= Rss`. Permits partial 2 MiB THP backing (`AnonHugePages < Rss`)
/// for [`ThpAllocationPolicy::SparkBestEffort`] on fragmented UMA Sparks.
pub fn verify_smaps_spark_resident(
    smaps: &str,
    start: usize,
    bytes: usize,
) -> Result<SmapsVmaCheck, ThpArenaError> {
    if bytes == 0 || bytes % REMOTE_ARENA_THP_BYTES != 0 {
        return Err(ThpArenaError::InvalidSize { bytes });
    }
    let expected_kib = (bytes / 1024) as u64;
    let Some(check) = parse_smaps_vma_fields(smaps, start, bytes) else {
        return Err(ThpArenaError::SmapsVerificationFailed {
            detail: format!(
                "isolated VMA [{start:#x}, {:#x}) ({bytes} B) not found in /proc/self/smaps",
                start + bytes
            ),
        });
    };
    if check.nohuge_flag || check.rss_kib != expected_kib || check.anon_huge_kib > expected_kib {
        return Err(ThpArenaError::SmapsVerificationFailed {
            detail: format!(
                "VMA [{start:#x}, +{bytes}) failed Spark resident/THP smaps verification: expected_kib={expected_kib}, rss_kib={}, anon_huge_kib={}, kernel_page_kib={}, mmu_page_kib={}, nohuge={}",
                check.rss_kib,
                check.anon_huge_kib,
                check.kernel_page_kib,
                check.mmu_page_kib,
                check.nohuge_flag,
            ),
        });
    }
    Ok(check)
}

/// Summary of one chunked best-effort `MADV_COLLAPSE` sweep across a Spark RemoteArena VMA.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct CollapseChunkStats {
    collapsed_chunks: usize,
    skipped_pmds: usize,
    unsupported: bool,
    capped_early: bool,
}

/// Bound synchronous kernel `MADV_COLLAPSE` compaction retries once contiguous 2 MiB buddy
/// blocks are demonstrably exhausted on a fragmented UMA Spark: avoids spending 20-35s per
/// startup repeating thousands of failed direct-reclaim/compaction sweeps after `MADV_HUGEPAGE`
/// fault-in has already claimed available 2 MiB PMDs.
const SPARK_COLLAPSE_MAX_CONSECUTIVE_ENOMEM: usize = 32;
const SPARK_COLLAPSE_MAX_SKIPPED_PMDS: usize = 128;

/// Sweeps `[ptr, ptr + bytes)` in [`SPARK_COLLAPSE_CHUNK_BYTES`] (64 MiB) chunks, falling back to
/// 2 MiB sub-chunks inside any chunk that returns `ENOMEM`, skipping 2 MiB PMDs that genuinely
/// return `ENOMEM`, stopping early once contiguous 2 MiB memory is exhausted
/// (`SPARK_COLLAPSE_MAX_CONSECUTIVE_ENOMEM` consecutive or `SPARK_COLLAPSE_MAX_SKIPPED_PMDS`
/// total `ENOMEM` PMDs), breaking immediately on `EINVAL` (pre-6.1 kernel), and propagating fatal
/// errors (`EFAULT`, `EACCES`, etc.) immediately.
///
/// # Safety
/// `[ptr, ptr + bytes)` must be a live, 2 MiB-aligned RW anonymous VMA owned exclusively by caller.
unsafe fn collapse_huge_pages_chunked(
    sys: &dyn ThpSystem,
    ptr: *mut c_void,
    bytes: usize,
) -> Result<CollapseChunkStats, ThpArenaError> {
    debug_assert_eq!(bytes % REMOTE_ARENA_THP_BYTES, 0);
    debug_assert_eq!((ptr as usize) % REMOTE_ARENA_THP_BYTES, 0);

    let mut stats = CollapseChunkStats::default();
    let base = ptr as usize;
    let mut offset = 0usize;
    let mut consecutive_enomem = 0usize;

    while offset < bytes {
        let chunk_len = (bytes - offset).min(SPARK_COLLAPSE_CHUNK_BYTES);
        let chunk_ptr = (base + offset) as *mut c_void;
        // SAFETY: `[chunk_ptr, chunk_ptr + chunk_len)` is a 2 MiB-aligned subrange of caller's live RW VMA.
        match unsafe { sys.collapse_huge_pages_chunk(chunk_ptr, chunk_len)? } {
            CollapseOutcome::Collapsed => {
                stats.collapsed_chunks += 1;
                consecutive_enomem = 0;
            }
            CollapseOutcome::Unsupported => {
                stats.unsupported = true;
                break;
            }
            CollapseOutcome::NoContiguousMemory => {
                if chunk_len == REMOTE_ARENA_THP_BYTES {
                    stats.skipped_pmds += 1;
                    consecutive_enomem += 1;
                    if consecutive_enomem >= SPARK_COLLAPSE_MAX_CONSECUTIVE_ENOMEM
                        || stats.skipped_pmds >= SPARK_COLLAPSE_MAX_SKIPPED_PMDS
                    {
                        let next_offset = offset + REMOTE_ARENA_THP_BYTES;
                        stats.skipped_pmds += (bytes - next_offset) / REMOTE_ARENA_THP_BYTES;
                        stats.capped_early = true;
                        return Ok(stats);
                    }
                } else {
                    let mut sub_offset = 0usize;
                    while sub_offset < chunk_len {
                        let pmd_ptr = (base + offset + sub_offset) as *mut c_void;
                        // SAFETY: `[pmd_ptr, pmd_ptr + 2 MiB)` is a 2 MiB-aligned PMD inside caller's live RW VMA.
                        match unsafe {
                            sys.collapse_huge_pages_chunk(pmd_ptr, REMOTE_ARENA_THP_BYTES)?
                        } {
                            CollapseOutcome::Collapsed => {
                                stats.collapsed_chunks += 1;
                                consecutive_enomem = 0;
                            }
                            CollapseOutcome::NoContiguousMemory => {
                                stats.skipped_pmds += 1;
                                consecutive_enomem += 1;
                                if consecutive_enomem >= SPARK_COLLAPSE_MAX_CONSECUTIVE_ENOMEM
                                    || stats.skipped_pmds >= SPARK_COLLAPSE_MAX_SKIPPED_PMDS
                                {
                                    let next_offset = offset + sub_offset + REMOTE_ARENA_THP_BYTES;
                                    stats.skipped_pmds +=
                                        (bytes - next_offset) / REMOTE_ARENA_THP_BYTES;
                                    stats.capped_early = true;
                                    return Ok(stats);
                                }
                            }
                            CollapseOutcome::Unsupported => {
                                stats.unsupported = true;
                                return Ok(stats);
                            }
                        }
                        sub_offset += REMOTE_ARENA_THP_BYTES;
                    }
                }
            }
        }
        offset += chunk_len;
    }

    Ok(stats)
}

fn parse_smaps_header_range(line: &str) -> Option<(usize, usize)> {
    let range = line.split_whitespace().next()?;
    let (start_hex, end_hex) = range.split_once('-')?;
    let start = usize::from_str_radix(start_hex, 16).ok()?;
    let end = usize::from_str_radix(end_hex, 16).ok()?;
    Some((start, end))
}

fn parse_smaps_kib_field(line: &str, key: &str) -> Option<u64> {
    let rest = line.strip_prefix(key)?;
    let mut parts = rest.split_whitespace();
    let val = parts.next()?.parse::<u64>().ok()?;
    if parts.next()? != "kB" {
        return None;
    }
    Some(val)
}

/// RAII guard for the raw `mmap` reservation while setting up `mprotect`/`madvise`/`smaps`.
struct RawMmapGuard {
    reservation: NonNull<c_void>,
    reservation_bytes: usize,
    armed: bool,
}

impl RawMmapGuard {
    fn isolated(bytes: usize, base_page: usize, alignment: usize) -> Result<(Self, *mut c_void), ThpArenaError> {
        // Reserve `bytes + 2 * alignment` PROT_NONE so we can place an aligned RW VMA strictly
        // inside with at least one PROT_NONE guard page before and after (isolating the VMA in smaps).
        let reservation_bytes = bytes
            .checked_add(alignment.checked_mul(2).ok_or(ThpArenaError::InvalidSize { bytes })?)
            .ok_or(ThpArenaError::InvalidSize { bytes })?;

        // SAFETY: anonymous private reservation with PROT_NONE has no aliasing pointers.
        let raw_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                reservation_bytes,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw_ptr == libc::MAP_FAILED || raw_ptr.is_null() {
            return Err(ThpArenaError::SyscallFailed {
                op: "mmap(PROT_NONE reservation)",
                detail: io::Error::last_os_error().to_string(),
            });
        }
        let guard = RawMmapGuard {
            // SAFETY: checked non-null and != MAP_FAILED above.
            reservation: unsafe { NonNull::new_unchecked(raw_ptr) },
            reservation_bytes,
            armed: true,
        };

        let raw_addr = raw_ptr as usize;
        let inner_addr = (raw_addr + base_page + (alignment - 1)) & !(alignment - 1);
        debug_assert_eq!(inner_addr % alignment, 0);
        debug_assert!(inner_addr >= raw_addr + base_page);
        debug_assert!(inner_addr + bytes + base_page <= raw_addr + reservation_bytes);
        let data_ptr = inner_addr as *mut c_void;

        // SAFETY: `[data_ptr, data_ptr + bytes)` lies strictly inside our `mmap` reservation.
        if unsafe { libc::mprotect(data_ptr, bytes, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
            return Err(ThpArenaError::SyscallFailed {
                op: "mprotect(PROT_READ|PROT_WRITE)",
                detail: io::Error::last_os_error().to_string(),
            });
        }

        // SAFETY: `[data_ptr, data_ptr + bytes)` is a live RW mapping owned exclusively by us.
        // Prevent any concurrent `fork()` (e.g. subprocess spawn) from COW-sharing a DMA-pinned
        // RDMA arena or splitting its 2 MiB PMDs (`mapcount` stays strictly 1).
        if unsafe { libc::madvise(data_ptr, bytes, libc::MADV_DONTFORK) } != 0 {
            return Err(ThpArenaError::SyscallFailed {
                op: "madvise(MADV_DONTFORK)",
                detail: io::Error::last_os_error().to_string(),
            });
        }

        Ok((guard, data_ptr))
    }

    fn disarm(mut self) -> (NonNull<c_void>, usize) {
        self.armed = false;
        (self.reservation, self.reservation_bytes)
    }
}

impl Drop for RawMmapGuard {
    fn drop(&mut self) {
        if self.armed {
            // SAFETY: `reservation` was returned by `mmap(reservation_bytes)` and not yet unmapped.
            let rc = unsafe { libc::munmap(self.reservation.as_ptr(), self.reservation_bytes) };
            if rc != 0 {
                tracing::error!(
                    error = %io::Error::last_os_error(),
                    bytes = self.reservation_bytes,
                    "munmap failed during THP arena rollback"
                );
            }
        }
    }
}

/// Dedicated base-page RDMA control storage. Guard VMAs keep the single
/// pinned ledger interval independently observable even beside other arenas.
pub struct GuardedControlPage {
    reservation: NonNull<c_void>,
    reservation_bytes: usize,
    data: *mut c_void,
}

// SAFETY: the anonymous reservation has no thread affinity and its only
// public access is a raw pointer. Synchronizing DMA and dereferences is the
// registrar owner's responsibility. Drop requires exclusive ownership.
unsafe impl Send for GuardedControlPage {}
// SAFETY: shared references grant no safe access to the mapped contents.
unsafe impl Sync for GuardedControlPage {}

impl GuardedControlPage {
    pub const BYTES: usize = cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN;

    /// A larger OS page would pin and charge more than the admitted extent.
    pub fn allocate(tag: Tag) -> Result<Self, ThpArenaError> {
        let page = LinuxThpSystem.base_page_size()?;
        if page != Self::BYTES {
            return Err(ThpArenaError::InvalidBasePageSize { page_bytes: page });
        }
        let (guard, data) = RawMmapGuard::isolated(page, page, page)?;
        // SAFETY: fault in the single private RW page before exposing it.
        unsafe { std::ptr::write_volatile(data.cast::<u8>(), 0) };
        let _owner = memory_ledger::owner(tag.owner);
        memory_ledger::record_tagged(Space::Pinned, -1, data as usize, page, tag);
        let (reservation, reservation_bytes) = guard.disarm();
        Ok(Self { reservation, reservation_bytes, data })
    }

    pub fn as_ptr(&self) -> *mut c_void { self.data }
}

impl Drop for GuardedControlPage {
    fn drop(&mut self) {
        // SAFETY: disarm transferred the complete reservation to this owner.
        release_thp_mapping(self.data as usize, self.reservation.as_ptr(), self.reservation_bytes,
            Self::BYTES, |ptr, len| unsafe { libc::munmap(ptr, len) });
    }
}

/// Guard-isolated 2 MiB-aligned anonymous host arena recorded in `memory_ledger` under
/// `Space::Pinned` with an explicit owner tag (`remote-arena/kv`, `remote-arena/engram`, or
/// `v41/engram-row-cache`).
///
/// - [`Self::allocate`] / [`Self::allocate_with_system`]: strict 100% 2 MiB THP (fail-closed on
///   any `MADV_COLLAPSE` failure or partial `AnonHugePages`).
/// - [`Self::allocate_spark_remote_arena`] / [`Self::allocate_spark_remote_arena_with_system`]:
///   Spark RemoteArena allocation (`ThpAllocationPolicy::SparkBestEffort`) — still fails closed on
///   THP `[never]`, wrong PMD size, headroom/memlock shortfall, fatal syscall errors, or invalid
///   `smaps` residency/`nh`, while running chunked best-effort `MADV_COLLAPSE` so fragmented UMA
///   Sparks maximize 2 MiB THP coverage cleanly.
/// - [`Self::allocate_best_effort`] / [`Self::allocate_best_effort_with_system`]: small coordinator
///   RDMA landings (such as `RowCache`), tolerating THP `[never]` and `MADV_COLLAPSE` `ENOMEM`.
pub struct ThpHostArena {
    reservation: NonNull<c_void>,
    reservation_bytes: usize,
    data: NonNull<u8>,
    bytes: usize,
    tag: Tag,
    admission: ThpAdmissionReport,
    smaps: SmapsVmaCheck,
    thp_backed: bool,
    mr_registered: bool,
}

// SAFETY: `ThpHostArena` owns its anonymous `mmap` region exclusively; no thread-local state
// is tied to the mapping, so moving ownership across threads is sound.
unsafe impl Send for ThpHostArena {}

impl ThpHostArena {
    /// Allocates a strict 2 MiB THP host arena for `owner` (`remote-arena/kv` or
    /// `remote-arena/engram`) on the current Linux host.
    #[track_caller]
    pub fn allocate(owner: RemoteArenaOwner, bytes: usize) -> Result<Self, ThpArenaError> {
        Self::allocate_with_system(owner.tag(), bytes, &LinuxThpSystem)
    }

    /// Allocates a strict 2 MiB THP host arena with an explicit `memory_ledger::Tag` and
    /// injectable [`ThpSystem`] probe. Checks admission and reserves both `UNREGISTERED_THP_BYTES`
    /// and `IN_FLIGHT_THP_RESERVATION_BYTES` (`bytes` + `collapse_scratch_bytes`) under
    /// [`THP_ADMISSION_LOCK`], releases the lock across slow `mmap`/fault-in/`MADV_COLLAPSE`/
    /// `smaps` work, releases the arena pre-fault reservation right after `write_volatile`
    /// fault-in (so already-resident pages are not double-counted against `/proc/meminfo`),
    /// retains the 2 MiB collapse scratch reservation until `MADV_COLLAPSE` finishes (or initial
    /// `smaps` confirms 100% 2 MiB PMDs), and rolls back cleanly on any failure.
    ///
    /// Between `mprotect(PROT_READ | PROT_WRITE)` and the end of `write_volatile` fault-in, arena
    /// bytes are deliberately double-counted on the `overcommit_memory=2` commit check
    /// (`Committed_AS` is already charged at `mprotect(RW)` while
    /// `IN_FLIGHT_THP_RESERVATION_BYTES` remains held until fault-in completes). This brief window
    /// is intentionally conservative — it can never double-spend commit headroom or risk `ENOMEM`
    /// — and drops immediately after fault-in completes.
    #[track_caller]
    pub fn allocate_with_system(
        tag: Tag,
        bytes: usize,
        sys: &dyn ThpSystem,
    ) -> Result<Self, ThpArenaError> {
        Self::allocate_with_system_inner(tag, bytes, sys, || {}, || {})
    }

    /// Allocates a Spark RemoteArena host arena (`ThpAllocationPolicy::SparkBestEffort`) for
    /// `owner` (`remote-arena/kv` or `remote-arena/engram`) on the current Linux Spark host.
    ///
    /// Fails closed when THP is disabled (`[never]`), unreadable, or non-2 MiB PMD, and enforces
    /// all 2 MiB guard-isolated alignment, `MADV_DONTFORK`, `MemAvailable`/`CommitLimit`/
    /// `RLIMIT_MEMLOCK` admission, `/proc/self/smaps` residency (`Rss == bytes`, `nohuge_flag == false`),
    /// and exact `memory_ledger` invariants, while running chunked best-effort `MADV_COLLAPSE`
    /// (`64 MiB` chunks with `2 MiB` sub-chunk fallback) to maximize 2 MiB THP coverage on
    /// fragmented UMA Sparks without aborting on the first `ENOMEM`.
    #[track_caller]
    pub fn allocate_spark_remote_arena(
        owner: RemoteArenaOwner,
        bytes: usize,
    ) -> Result<Self, ThpArenaError> {
        Self::allocate_spark_remote_arena_with_system(owner.tag(), bytes, &LinuxThpSystem)
    }

    /// Allocates a Spark RemoteArena host arena (`ThpAllocationPolicy::SparkBestEffort`) with an
    /// explicit `memory_ledger::Tag` and injectable [`ThpSystem`] probe.
    #[track_caller]
    pub fn allocate_spark_remote_arena_with_system(
        tag: Tag,
        bytes: usize,
        sys: &dyn ThpSystem,
    ) -> Result<Self, ThpArenaError> {
        Self::allocate_with_policy_inner(
            tag,
            bytes,
            sys,
            ThpAllocationPolicy::SparkBestEffort,
            || {},
            || {},
        )
    }

    /// Allocates a best-effort 2 MiB THP host arena (`MADV_HUGEPAGE` + best-effort
    /// `MADV_COLLAPSE`, clean 4 KiB fallback on fragmented hosts) on the current Linux host.
    ///
    /// Enforces identical 2 MiB guard-isolated alignment, `MADV_DONTFORK`, `MemAvailable`/
    /// `CommitLimit`/`RLIMIT_MEMLOCK` admission, base-page fault-in, and exact `memory_ledger`
    /// accounting as [`Self::allocate`], while never aborting startup when a fragmented
    /// coordinator host returns `ENOMEM` from `MADV_COLLAPSE`.
    #[track_caller]
    pub fn allocate_best_effort(tag: Tag, bytes: usize) -> Result<Self, ThpArenaError> {
        Self::allocate_best_effort_with_system(tag, bytes, &LinuxThpSystem)
    }

    /// Allocates a best-effort 2 MiB THP host arena with an injectable [`ThpSystem`] probe.
    #[track_caller]
    pub fn allocate_best_effort_with_system(
        tag: Tag,
        bytes: usize,
        sys: &dyn ThpSystem,
    ) -> Result<Self, ThpArenaError> {
        Self::allocate_with_policy_inner(
            tag,
            bytes,
            sys,
            ThpAllocationPolicy::BestEffort,
            || {},
            || {},
        )
    }

    #[track_caller]
    fn allocate_with_system_inner(
        tag: Tag,
        bytes: usize,
        sys: &dyn ThpSystem,
        before_fault_in: impl FnOnce(),
        after_fault_in: impl FnOnce(),
    ) -> Result<Self, ThpArenaError> {
        Self::allocate_with_policy_inner(
            tag,
            bytes,
            sys,
            ThpAllocationPolicy::Strict,
            before_fault_in,
            after_fault_in,
        )
    }

    #[track_caller]
    fn allocate_with_policy_inner(
        tag: Tag,
        bytes: usize,
        sys: &dyn ThpSystem,
        policy: ThpAllocationPolicy,
        before_fault_in: impl FnOnce(),
        after_fault_in: impl FnOnce(),
    ) -> Result<Self, ThpArenaError> {
        let (
            mut admission,
            mut thp_usable,
            reservation_guard,
            arena_in_flight_guard,
            collapse_scratch_guard,
        ) = {
            let _admission_guard = thp_admission_lock();
            let (admission, thp_usable) = check_thp_admission_locked(bytes, sys, policy)?;
            let collapse_scratch = admission.collapse_scratch_bytes;
            UNREGISTERED_THP_BYTES.fetch_add(bytes as u64, Ordering::AcqRel);
            IN_FLIGHT_THP_RESERVATION_BYTES.fetch_add(
                (bytes as u64).saturating_add(collapse_scratch),
                Ordering::AcqRel,
            );
            (
                admission,
                thp_usable,
                UnregisteredReservationGuard {
                    bytes: bytes as u64,
                    armed: true,
                },
                InFlightReservationGuard {
                    bytes: bytes as u64,
                    context: "ThpHostArena::allocate pre-fault arena release",
                },
                InFlightReservationGuard {
                    bytes: collapse_scratch,
                    context: "ThpHostArena::allocate collapse scratch release",
                },
            )
        };
        let base_page = admission.base_page_bytes as usize;
        let huge = REMOTE_ARENA_THP_BYTES;

        let (guard, data_ptr) = RawMmapGuard::isolated(bytes, base_page, huge)?;
        let inner_addr = data_ptr as usize;

        if thp_usable {
            // SAFETY: `[data_ptr, data_ptr + bytes)` is a live RW mapping owned exclusively by us.
            if unsafe { libc::madvise(data_ptr, bytes, libc::MADV_HUGEPAGE) } != 0 {
                let err = io::Error::last_os_error();
                match policy {
                    ThpAllocationPolicy::Strict | ThpAllocationPolicy::SparkBestEffort => {
                        return Err(ThpArenaError::SyscallFailed {
                            op: "madvise(MADV_HUGEPAGE)",
                            detail: err.to_string(),
                        });
                    }
                    ThpAllocationPolicy::BestEffort => {
                        tracing::warn!(
                            tag = tag.owner,
                            bytes,
                            error = %err,
                            "best-effort madvise(MADV_HUGEPAGE) failed; continuing with 4 KiB base pages"
                        );
                        thp_usable = false;
                    }
                }
            }
        }

        before_fault_in();

        // Fault every base page deterministically (zero-filled anonymous memory) before collapse.
        // For multi-chunk arenas (>= 64 MiB), partition along 2 MiB boundaries across CPU cores to
        // avoid a single-threaded page-fault stall on 50+ GiB Spark arenas (wall time still depends
        // on host page-cache reclaim).
        let fault_started = std::time::Instant::now();
        if bytes >= SPARK_COLLAPSE_CHUNK_BYTES {
            let total_pmds = bytes / huge;
            let threads = std::thread::available_parallelism()
                .map_or(8, usize::from)
                .clamp(1, 16)
                .min(total_pmds.max(1));
            let pmds_per_thread = total_pmds.div_ceil(threads);
            std::thread::scope(|scope| {
                for t in 0..threads {
                    let start_pmd = t * pmds_per_thread;
                    if start_pmd >= total_pmds {
                        break;
                    }
                    let end_pmd = (start_pmd + pmds_per_thread).min(total_pmds);
                    let slice_start = inner_addr + start_pmd * huge;
                    let slice_len = (end_pmd - start_pmd) * huge;
                    scope.spawn(move || {
                        let mut off = 0usize;
                        while off < slice_len {
                            // SAFETY: disjoint 2 MiB-aligned subrange of caller's live RW VMA.
                            unsafe {
                                std::ptr::write_volatile((slice_start as *mut u8).add(off), 0u8);
                            }
                            off += base_page;
                        }
                    });
                }
            });
        } else {
            let mut offset = 0usize;
            while offset < bytes {
                // SAFETY: `offset < bytes` and `[data_ptr, data_ptr + bytes)` is RW and owned exclusively.
                unsafe {
                    std::ptr::write_volatile((inner_addr as *mut u8).add(offset), 0u8);
                }
                offset += base_page;
            }
        }
        let fault_ms = fault_started.elapsed().as_millis() as u64;

        after_fault_in();

        // All base pages are now resident and reflected in `/proc/meminfo`'s `MemAvailable` and
        // `MemFree` (`Committed_AS` was already charged at `mprotect(RW)`). Release the arena's
        // pre-fault reservation now — ending the brief conservative `overcommit=2` double-count
        // window between `mprotect(RW)` and fault-in completion — so concurrent allocations do not
        // double-count already-faulted pages against `/proc/meminfo`, while keeping
        // `collapse_scratch_guard` (2 MiB) reserved until `MADV_COLLAPSE` completes (or initial
        // `smaps` proves no collapse is needed) so concurrent admissions cannot consume our
        // compaction headroom.
        drop(arena_in_flight_guard);

        let fallback_smaps = |sys: &dyn ThpSystem| -> SmapsVmaCheck {
            sys.read_self_smaps_for(inner_addr, bytes)
                .ok()
                .and_then(|text| parse_smaps_vma_fields(&text, inner_addr, bytes))
                .unwrap_or(SmapsVmaCheck {
                    rss_kib: (bytes / 1024) as u64,
                    anon_huge_kib: 0,
                    kernel_page_kib: (base_page / 1024) as u64,
                    mmu_page_kib: (base_page / 1024) as u64,
                    nohuge_flag: false,
                })
        };

        let mut spark_initial_thp_pct: Option<f64> = None;
        let mut spark_collapse_ms: u64 = 0;
        let (smaps, thp_backed, spark_collapse_stats) = match policy {
            ThpAllocationPolicy::Strict => {
                // Certify 100% 2 MiB THP backing via /proc/self/smaps. If MADV_HUGEPAGE fault-in
                // already produced 100% 2 MiB PMDs we avoid redundant compaction; otherwise invoke
                // MADV_COLLAPSE synchronously and re-certify via smaps (zero 4 KiB fallback).
                let check = match sys
                    .read_self_smaps_for(inner_addr, bytes)
                    .and_then(|text| verify_smaps_thp(&text, inner_addr, bytes))
                {
                    Ok(check) => {
                        drop(collapse_scratch_guard);
                        check
                    }
                    Err(_) => {
                        // SAFETY: `[data_ptr, data_ptr + bytes)` is a live 2 MiB-aligned RW anonymous VMA.
                        unsafe { sys.collapse_huge_pages(data_ptr, bytes)? };
                        drop(collapse_scratch_guard);
                        let smaps_text = sys.read_self_smaps_for(inner_addr, bytes)?;
                        verify_smaps_thp(&smaps_text, inner_addr, bytes)?
                    }
                };
                (check, true, None)
            }
            ThpAllocationPolicy::SparkBestEffort => {
                // Fast path: if MADV_HUGEPAGE fault-in already backed 100% of the VMA with 2 MiB
                // PMDs, skip MADV_COLLAPSE completely. Still fail closed if `/proc/self/smaps`
                // cannot be read, misses the VMA, reports `nh`, or lacks full residency.
                let initial_smaps = sys.read_self_smaps_for(inner_addr, bytes)?;
                let (check, thp_backed, stats) =
                    match verify_smaps_thp(&initial_smaps, inner_addr, bytes) {
                        Ok(check) => {
                            drop(collapse_scratch_guard);
                            (check, true, CollapseChunkStats::default())
                        }
                        Err(_) => {
                            let pre_check =
                                verify_smaps_spark_resident(&initial_smaps, inner_addr, bytes)?;
                            debug_assert!(pre_check.anon_huge_kib < pre_check.rss_kib);
                            spark_initial_thp_pct = Some(
                                (pre_check.anon_huge_kib as f64 * 100.0)
                                    / (pre_check.rss_kib as f64),
                            );
                            let collapse_started = std::time::Instant::now();
                            // SAFETY: `[data_ptr, data_ptr + bytes)` is a live 2 MiB-aligned RW VMA.
                            let stats =
                                unsafe { collapse_huge_pages_chunked(sys, data_ptr, bytes)? };
                            spark_collapse_ms = collapse_started.elapsed().as_millis() as u64;
                            drop(collapse_scratch_guard);
                            let smaps_text = sys.read_self_smaps_for(inner_addr, bytes)?;
                            let check =
                                verify_smaps_spark_resident(&smaps_text, inner_addr, bytes)?;
                            let thp_backed = check.anon_huge_kib == check.rss_kib;
                            (check, thp_backed, stats)
                        }
                    };
                (check, thp_backed, Some(stats))
            }
            ThpAllocationPolicy::BestEffort => {
                if !thp_usable {
                    drop(collapse_scratch_guard);
                    (fallback_smaps(sys), false, None)
                } else {
                    match sys
                        .read_self_smaps_for(inner_addr, bytes)
                        .and_then(|text| verify_smaps_thp(&text, inner_addr, bytes))
                    {
                        Ok(check) => {
                            drop(collapse_scratch_guard);
                            (check, true, None)
                        }
                        Err(_) => {
                            // SAFETY: `[data_ptr, data_ptr + bytes)` is a live 2 MiB-aligned RW anonymous VMA.
                            let collapse_res = unsafe { sys.collapse_huge_pages(data_ptr, bytes) };
                            drop(collapse_scratch_guard);
                            match collapse_res {
                                Ok(()) => match sys
                                    .read_self_smaps_for(inner_addr, bytes)
                                    .and_then(|text| verify_smaps_thp(&text, inner_addr, bytes))
                                {
                                    Ok(check) => (check, true, None),
                                    Err(err) => {
                                        let check = fallback_smaps(sys);
                                        tracing::warn!(
                                            tag = tag.owner,
                                            bytes,
                                            anon_huge_kib = check.anon_huge_kib,
                                            rss_kib = check.rss_kib,
                                            error = %err,
                                            "best-effort 2 MiB THP collapse did not reach 100% huge pages; continuing with resident 4 KiB/mixed pages"
                                        );
                                        (check, false, None)
                                    }
                                },
                                Err(err) => {
                                    let check = fallback_smaps(sys);
                                    tracing::warn!(
                                        tag = tag.owner,
                                        bytes,
                                        anon_huge_kib = check.anon_huge_kib,
                                        rss_kib = check.rss_kib,
                                        error = %err,
                                        "best-effort madvise(MADV_COLLAPSE) failed on fragmented host; falling back cleanly to 4 KiB base pages"
                                    );
                                    (check, false, None)
                                }
                            }
                        }
                    }
                }
            }
        };

        // Recompute MR registration metadata overhead from certified post-collapse `/proc/self/smaps`
        // `AnonHugePages` coverage so partial/4 KiB backing never understates `remote-arena/registration`.
        let actual_registration_bytes = certified_registration_overhead_bytes(
            bytes as u64,
            admission.base_page_bytes,
            smaps,
            thp_usable,
        )?;
        debug_assert!(actual_registration_bytes >= admission.registration_estimate_bytes);
        if actual_registration_bytes > admission.registration_estimate_bytes {
            let extra_reg_bytes = actual_registration_bytes - admission.registration_estimate_bytes;
            admission.registration_estimate_bytes = actual_registration_bytes;
            admission.required_bytes = admission.required_bytes.saturating_add(extra_reg_bytes);

            // Fail closed if partial/4 KiB MR registration metadata exceeds the
            // pre-allocation admission budget.
            if admission.admissible_bytes < admission.required_bytes {
                return Err(ThpArenaError::InsufficientHeadroom {
                    required_bytes: admission.required_bytes,
                    admissible_bytes: admission.admissible_bytes,
                    overcommit_mode: admission.overcommit_mode,
                    commit_available_bytes: admission.commit_available_bytes,
                });
            }
        } else {
            admission.registration_estimate_bytes = actual_registration_bytes;
        }

        // Always verify live post-fault `/proc/meminfo` headroom against zone watermarks
        // plus certified registration metadata, even when backing matches the initial estimate.
        {
            let _admission_guard = thp_admission_lock();
            let mem = parse_meminfo(&sys.read_meminfo()?)?;
            let in_flight_bytes = IN_FLIGHT_THP_RESERVATION_BYTES.load(Ordering::Acquire);
            let live_mem_available = mem.mem_available_kib.unwrap().saturating_mul(1024);
            let live_free_plus_inactive = mem
                .mem_free_kib
                .unwrap()
                .saturating_add(mem.inactive_file_kib.unwrap())
                .saturating_mul(1024);
            let live_admissible = live_mem_available
                .min(live_free_plus_inactive)
                .saturating_sub(in_flight_bytes);
            let post_fault_required = admission
                .zone_high_low_bytes
                .saturating_add(actual_registration_bytes);
            if live_admissible < post_fault_required {
                let live_commit_available = mem
                    .commit_limit_kib
                    .unwrap()
                    .saturating_sub(mem.committed_as_kib.unwrap())
                    .saturating_mul(1024)
                    .saturating_sub(in_flight_bytes);
                return Err(ThpArenaError::InsufficientHeadroom {
                    required_bytes: post_fault_required,
                    admissible_bytes: live_admissible,
                    overcommit_mode: admission.overcommit_mode,
                    commit_available_bytes: live_commit_available,
                });
            }
        }

        if let Some(stats) = spark_collapse_stats {
            let anon_huge_mib = smaps.anon_huge_kib as f64 / 1024.0;
            let total_mib = bytes as f64 / (1024.0 * 1024.0);
            let thp_pct = (smaps.anon_huge_kib as f64 * 100.0) / (smaps.rss_kib as f64);
            if thp_backed {
                tracing::info!(
                    tag = tag.owner,
                    bytes,
                    anon_huge_mib,
                    total_mib,
                    thp_pct,
                    initial_thp_pct = spark_initial_thp_pct.unwrap_or(100.0),
                    fault_ms,
                    collapse_ms = spark_collapse_ms,
                    registration_estimate_bytes = admission.registration_estimate_bytes,
                    collapsed_chunks = stats.collapsed_chunks,
                    skipped_pmds = stats.skipped_pmds,
                    capped_early = stats.capped_early,
                    "Spark RemoteArena allocated with 100% 2 MiB THP backing"
                );
            } else {
                tracing::warn!(
                    tag = tag.owner,
                    bytes,
                    anon_huge_mib,
                    total_mib,
                    thp_pct,
                    initial_thp_pct = spark_initial_thp_pct.unwrap_or(thp_pct),
                    fault_ms,
                    collapse_ms = spark_collapse_ms,
                    registration_estimate_bytes = admission.registration_estimate_bytes,
                    collapsed_chunks = stats.collapsed_chunks,
                    skipped_pmds = stats.skipped_pmds,
                    capped_early = stats.capped_early,
                    collapse_unsupported = stats.unsupported,
                    "Spark RemoteArena allocated with partial 2 MiB THP backing after chunked MADV_COLLAPSE"
                );
            }
        }

        let (reservation, reservation_bytes) = guard.disarm();
        // SAFETY: `inner_addr` is non-null (aligned inside a valid non-null mmap reservation).
        let data = unsafe { NonNull::new_unchecked(inner_addr as *mut u8) };

        memory_ledger::record_tagged(Space::Pinned, -1, inner_addr, bytes, tag);
        reservation_guard.disarm();

        Ok(Self {
            reservation,
            reservation_bytes,
            data,
            bytes,
            tag,
            admission,
            smaps,
            thp_backed,
            mr_registered: false,
        })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.data.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.data.as_ptr()
    }

    pub fn as_void_ptr(&mut self) -> *mut c_void {
        self.data.as_ptr().cast()
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `[data, data + bytes)` is exclusively owned, RW, and initialized.
        unsafe { std::slice::from_raw_parts(self.data.as_ptr(), self.bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: exclusive `&mut self` guarantees no aliasing references.
        unsafe { std::slice::from_raw_parts_mut(self.data.as_ptr(), self.bytes) }
    }

    pub fn tag(&self) -> Tag {
        self.tag
    }

    pub fn admission(&self) -> ThpAdmissionReport {
        self.admission
    }

    pub fn smaps_check(&self) -> SmapsVmaCheck {
        self.smaps
    }

    /// Returns `true` iff `/proc/self/smaps` certified 100% 2 MiB THP backing.
    ///
    /// Always `true` for strict allocations (`allocate` / `allocate_with_system`); `true` when
    /// [`Self::allocate_spark_remote_arena`] or [`Self::allocate_best_effort`] achieved 100% 2 MiB
    /// THP and `false` when partial 2 MiB THP + 4 KiB base pages remain on a fragmented host.
    pub fn is_thp_backed(&self) -> bool {
        self.thp_backed
    }

    /// Returns `true` while an active RDMA MR (`ibv_reg_mr`) pins this arena in kernel `VmPin`.
    pub fn is_mr_registered(&self) -> bool {
        self.mr_registered
    }

    /// Transitions this arena's accounting between the unregistered THP reservation counter and
    /// kernel `VmPin` (`ibv_reg_mr`).
    ///
    /// Call `set_mr_registered(true)` immediately after `ibv_reg_mr` succeeds (so kernel `VmPin`
    /// already includes these bytes and they are not double-counted), and `set_mr_registered(false)`
    /// before `ibv_dereg_mr` when keeping the backing alive for re-registration (or after
    /// `ibv_dereg_mr` prior to drop).
    pub fn set_mr_registered(&mut self, registered: bool) {
        if self.mr_registered == registered {
            return;
        }
        let _admission_guard = thp_admission_lock();
        if registered {
            sub_unregistered_thp_bytes(self.bytes as u64, "ThpHostArena::set_mr_registered(true)");
        } else {
            UNREGISTERED_THP_BYTES.fetch_add(self.bytes as u64, Ordering::AcqRel);
        }
        self.mr_registered = registered;
    }

    /// Runs an RDMA MR registration (`target_registered = true`) or deregistration
    /// (`target_registered = false`) serialized with `THP_ADMISSION_LOCK` and updates
    /// `UNREGISTERED_THP_BYTES` atomically before releasing the lock.
    ///
    /// Eliminates any transient double-counting or gap window between kernel `VmPin`
    /// transitions and `UNREGISTERED_THP_BYTES` for concurrent `RLIMIT_MEMLOCK` checks.
    pub fn transition_mr_registration<T, E>(
        &mut self,
        target_registered: bool,
        op: impl FnOnce(*mut c_void, usize) -> Result<T, E>,
    ) -> Result<T, E> {
        let _admission_guard = thp_admission_lock();
        let result = op(self.data.as_ptr().cast(), self.bytes)?;
        if self.mr_registered != target_registered {
            if target_registered {
                sub_unregistered_thp_bytes(
                    self.bytes as u64,
                    "ThpHostArena::transition_mr_registration(true)",
                );
            } else {
                UNREGISTERED_THP_BYTES.fetch_add(self.bytes as u64, Ordering::AcqRel);
            }
            self.mr_registered = target_registered;
        }
        Ok(result)
    }
}

fn release_thp_mapping(
    addr: usize,
    reservation: *mut c_void,
    reservation_bytes: usize,
    bytes: usize,
    unmap: impl FnOnce(*mut c_void, usize) -> libc::c_int,
) -> libc::c_int {
    let pending = memory_ledger::begin_free(addr);
    let rc = unmap(reservation, reservation_bytes);
    if rc != 0 {
        pending.restore();
        tracing::error!(
            error = %io::Error::last_os_error(),
            addr = format_args!("{addr:#x}"),
            bytes,
            "munmap failed releasing THP host arena"
        );
    } else {
        pending.commit();
    }
    rc
}

impl Drop for ThpHostArena {
    fn drop(&mut self) {
        if !self.mr_registered {
            let _admission_guard = thp_admission_lock();
            sub_unregistered_thp_bytes(self.bytes as u64, "ThpHostArena::drop");
            self.mr_registered = true;
        }
        let addr = self.data.as_ptr() as usize;
        // SAFETY: `reservation` and `reservation_bytes` came directly from `mmap` and are owned exclusively.
        let _ = release_thp_mapping(addr, self.reservation.as_ptr(), self.reservation_bytes, self.bytes, |ptr, len| unsafe {
            libc::munmap(ptr, len)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::remote_arena::registration_overhead_bytes;

    #[test]
    fn guarded_control_page_has_one_resident_vma_and_one_pinned_root() {
        let _ledger = memory_ledger::test_guard();
        let owner = cuteafd_core::expert_cache::OWNER_WRITEBACK_WORDS;
        let page = GuardedControlPage::allocate(Tag::transport(owner));
        if LinuxThpSystem.base_page_size().unwrap() != GuardedControlPage::BYTES {
            assert!(matches!(page, Err(ThpArenaError::InvalidBasePageSize { .. })));
            return;
        }
        let page = page.unwrap();
        let address = page.as_ptr() as usize;
        let smaps = LinuxThpSystem.read_self_smaps().unwrap();
        let check = parse_smaps_vma_fields(&smaps, address, GuardedControlPage::BYTES).unwrap();
        assert_eq!(check.rss_kib, 4);
        assert_eq!(check.kernel_page_kib, 4);
        let pinned = || memory_ledger::snapshot().by_owner(Space::Pinned, -1).get(owner).copied();
        assert_eq!(pinned(), Some(4096));
        drop(page);
        assert_eq!(pinned(), None);
    }

    struct FakeThpSystem {
        base_page: usize,
        enabled: String,
        pmd_size: u64,
        meminfo: String,
        zoneinfo: String,
        overcommit: i32,
        memlock: Option<u64>,
        proc_status: Option<String>,
        smaps_override: Option<String>,
        synthetic_thp_smaps: bool,
        smaps_delay: Option<std::time::Duration>,
        collapse_error: Option<String>,
    }

    impl FakeThpSystem {
        fn healthy() -> Self {
            Self {
                base_page: 4096,
                enabled: "always [madvise] never\n".into(),
                pmd_size: REMOTE_ARENA_THP_BYTES as u64,
                meminfo: "\
MemTotal:       196608000 kB\n\
MemFree:        100000000 kB\n\
MemAvailable:   120000000 kB\n\
Inactive(file):  30000000 kB\n\
CommitLimit:     98304000 kB\n\
Committed_AS:    10000000 kB\n"
                    .into(),
                zoneinfo: "  low 31\n  high 48\n  low 2\n  high 5\n".into(),
                overcommit: 0,
                memlock: None,
                proc_status: Some("VmLck:\t       0 kB\nVmPin:\t       0 kB\n".into()),
                smaps_override: None,
                synthetic_thp_smaps: false,
                smaps_delay: None,
                collapse_error: None,
            }
        }

        fn synthetic_thp() -> Self {
            let mut s = Self::healthy();
            s.synthetic_thp_smaps = true;
            s
        }
    }

    impl ThpSystem for FakeThpSystem {
        fn base_page_size(&self) -> Result<usize, ThpArenaError> {
            Ok(self.base_page)
        }
        fn read_thp_enabled(&self) -> Result<String, ThpArenaError> {
            Ok(self.enabled.clone())
        }
        fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> {
            Ok(self.pmd_size)
        }
        fn read_meminfo(&self) -> Result<String, ThpArenaError> {
            Ok(self.meminfo.clone())
        }
        fn read_zoneinfo(&self) -> Result<String, ThpArenaError> {
            Ok(self.zoneinfo.clone())
        }
        fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> {
            Ok(self.overcommit)
        }
        fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> {
            Ok(self.memlock)
        }
        fn read_self_status(&self) -> Result<Option<String>, ThpArenaError> {
            Ok(self.proc_status.clone())
        }
        fn read_self_smaps(&self) -> Result<String, ThpArenaError> {
            match &self.smaps_override {
                Some(text) => Ok(text.clone()),
                None => LinuxThpSystem.read_self_smaps(),
            }
        }
        fn read_self_smaps_for(&self, start: usize, bytes: usize) -> Result<String, ThpArenaError> {
            if let Some(delay) = self.smaps_delay {
                std::thread::sleep(delay);
            }
            if self.synthetic_thp_smaps {
                let kib = bytes / 1024;
                return Ok(format!(
                    "{start:x}-{:x} rw-p 00000000 00:00 0\n\
Size:               {kib} kB\n\
KernelPageSize:        4 kB\n\
MMUPageSize:           4 kB\n\
Rss:                {kib} kB\n\
AnonHugePages:      {kib} kB\n\
VmFlags: rd wr mr mw me ac sd hg\n",
                    start + bytes
                ));
            }
            self.read_self_smaps()
        }
        unsafe fn collapse_huge_pages(
            &self,
            ptr: *mut c_void,
            bytes: usize,
        ) -> Result<(), ThpArenaError> {
            if let Some(detail) = &self.collapse_error {
                return Err(ThpArenaError::SyscallFailed {
                    op: "madvise(MADV_COLLAPSE)",
                    detail: detail.clone(),
                });
            }
            if self.smaps_override.is_some() || self.synthetic_thp_smaps {
                return Ok(());
            }
            // SAFETY: delegates to real Linux MADV_COLLAPSE on live caller VMA.
            unsafe { LinuxThpSystem.collapse_huge_pages(ptr, bytes) }
        }
    }

    #[test]
    fn zoneinfo_and_thp_mode_parsers_match_r2_contract() {
        let zones = "  low 31\n  high 48\n  high: 600\n  low 2\n  high 5\n";
        assert_eq!(parse_zoneinfo_watermark_pages(zones).unwrap(), 20);
        assert!(verify_thp_enabled_mode("always [madvise] never\n").is_ok());
        assert!(verify_thp_enabled_mode("[always] madvise never\n").is_ok());
        assert!(matches!(
            verify_thp_enabled_mode("always madvise [never]\n"),
            Err(ThpArenaError::ThpUnavailable { .. })
        ));
    }

    #[test]
    fn refuses_unaligned_size_thp_disabled_wrong_pmd_headroom_and_memlock() {
        let _ledger = memory_ledger::test_guard();
        let healthy = FakeThpSystem::healthy();
        // Unaligned / zero sizes refused cleanly.
        assert!(matches!(
            check_thp_admission(0, &healthy),
            Err(ThpArenaError::InvalidSize { bytes: 0 })
        ));
        assert!(matches!(
            check_thp_admission(4096, &healthy),
            Err(ThpArenaError::InvalidSize { bytes: 4096 })
        ));
        assert!(matches!(
            check_thp_admission(REMOTE_ARENA_THP_BYTES + 4096, &healthy),
            Err(ThpArenaError::InvalidSize { .. })
        ));

        // THP disabled ([never]) refused (no 4 KiB fallback!).
        let mut disabled = FakeThpSystem::healthy();
        disabled.enabled = "always madvise [never]\n".into();
        assert!(matches!(
            check_thp_admission(REMOTE_ARENA_THP_BYTES, &disabled),
            Err(ThpArenaError::ThpUnavailable { .. })
        ));

        // Non-2 MiB PMD size refused.
        let mut wrong_pmd = FakeThpSystem::healthy();
        wrong_pmd.pmd_size = 64 * 1024;
        assert!(matches!(
            check_thp_admission(REMOTE_ARENA_THP_BYTES, &wrong_pmd),
            Err(ThpArenaError::ThpUnavailable { .. })
        ));

        // Insufficient RLIMIT_MEMLOCK refused.
        let mut low_memlock = FakeThpSystem::healthy();
        low_memlock.memlock = Some(1024 * 1024);
        assert!(matches!(
            check_thp_admission(REMOTE_ARENA_THP_BYTES, &low_memlock),
            Err(ThpArenaError::MemlockInsufficient { .. })
        ));

        // Insufficient MemAvailable refused.
        let mut tight = FakeThpSystem::healthy();
        tight.meminfo = "\
MemTotal:       10000 kB\n\
MemFree:         1000 kB\n\
MemAvailable:    1000 kB\n\
Inactive(file):  1000 kB\n\
CommitLimit:    10000 kB\n\
Committed_AS:    1000 kB\n"
            .into();
        assert!(matches!(
            check_thp_admission(REMOTE_ARENA_THP_BYTES, &tight),
            Err(ThpArenaError::InsufficientHeadroom { .. })
        ));

        // Strict overcommit=2 with insufficient CommitLimit - Committed_AS refused.
        let mut strict_commit = FakeThpSystem::healthy();
        strict_commit.overcommit = 2;
        strict_commit.meminfo = "\
MemTotal:       196608000 kB\n\
MemFree:        100000000 kB\n\
MemAvailable:   120000000 kB\n\
Inactive(file):  30000000 kB\n\
CommitLimit:     10001024 kB\n\
Committed_AS:    10000000 kB\n"
            .into();
        assert!(matches!(
            check_thp_admission(REMOTE_ARENA_THP_BYTES, &strict_commit),
            Err(ThpArenaError::InsufficientHeadroom {
                overcommit_mode: 2,
                ..
            })
        ));

        // Missing /proc/zoneinfo watermarks refused with AdmissionDataMissing.
        let mut missing_zone = FakeThpSystem::healthy();
        missing_zone.zoneinfo = "Node 0, zone Normal\n".into();
        assert!(matches!(
            check_thp_admission(REMOTE_ARENA_THP_BYTES, &missing_zone),
            Err(ThpArenaError::AdmissionDataMissing { .. })
        ));
    }

    #[test]
    fn memlock_check_accounts_for_proc_status_and_multi_arena_pinned_bytes() {
        let _ledger = memory_ledger::test_guard();
        let thp = REMOTE_ARENA_THP_BYTES as u64;
        assert_eq!(unregistered_thp_bytes(), 0);

        // Direct /proc/self/status parser coverage.
        assert_eq!(
            parse_proc_status_pinned_bytes("VmLck:\t     512 kB\nVmPin:\t    2048 kB\n").unwrap(),
            (512 + 2048) * 1024
        );
        assert_eq!(
            parse_proc_status_pinned_bytes("VmPin:\t    4096 kB\n").unwrap(),
            4096 * 1024
        );
        assert!(matches!(
            parse_proc_status_pinned_bytes("Name:\tcuteafd\nPid:\t123\n"),
            Err(ThpArenaError::AdmissionDataMissing { .. })
        ));

        // Pre-existing external MRs in /proc/self/status (VmPin + VmLck = 3 MiB) under 4 MiB limit
        // must refuse a 2 MiB arena even though 2 MiB alone fits under 4 MiB!
        let proc_existing_bytes = 3 * 1024 * 1024u64;
        let tight_limit = 4 * 1024 * 1024u64;
        let mut with_existing = FakeThpSystem::healthy();
        with_existing.memlock = Some(tight_limit);
        with_existing.proc_status = Some("VmLck:\t    1024 kB\nVmPin:\t    2048 kB\n".into());
        let err = check_thp_admission(REMOTE_ARENA_THP_BYTES, &with_existing).unwrap_err();
        assert_eq!(
            err,
            ThpArenaError::MemlockInsufficient {
                limit_bytes: tight_limit,
                already_pinned_bytes: proc_existing_bytes,
                requested_bytes: thp,
            }
        );
        assert_eq!(
            err.to_refusal(),
            RemoteArenaRefusal::MemlockInsufficient {
                limit_bytes: tight_limit,
                already_pinned_bytes: proc_existing_bytes,
                arena_bytes: thp,
            }
        );

        // (a) Disjoint external VmPin (2 MiB MoE/exchange MR) + unregistered THP arena (2 MiB):
        // already_pinned MUST be their exact sum (4 MiB), NOT max(2, 2) = 2 MiB!
        let mut multi = FakeThpSystem::synthetic_thp();
        multi.memlock = Some(5 * 1024 * 1024);
        multi.proc_status = Some("VmLck:\t       0 kB\nVmPin:\t    2048 kB\n".into());
        let mut arena1 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Kv.tag(),
            REMOTE_ARENA_THP_BYTES,
            &multi,
        )
        .expect("2 MiB external VmPin + 2 MiB arena1 fits under 5 MiB limit");
        assert!(!arena1.is_mr_registered());
        assert_eq!(arena1.admission().already_pinned_bytes, thp);
        assert_eq!(unregistered_thp_bytes(), thp);

        // Requesting a second 2 MiB arena while 2 MiB external VmPin AND 2 MiB unregistered arena1
        // coexist requires 6 MiB > 5 MiB and MUST fail with exact already_pinned_bytes == 4 MiB.
        let err2 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            REMOTE_ARENA_THP_BYTES,
            &multi,
        )
        .err()
        .expect("external VmPin (2 MiB) + unregistered arena1 (2 MiB) + 2 MiB > 5 MiB must fail");
        assert_eq!(
            err2,
            ThpArenaError::MemlockInsufficient {
                limit_bytes: 5 * 1024 * 1024,
                already_pinned_bytes: 2 * thp,
                requested_bytes: thp,
            }
        );

        // (b) Registered arena reflected in VmPin MUST NOT be double-counted:
        // Once ibv_reg_mr pins arena1, VmPin becomes 4 MiB (2 MiB external + 2 MiB arena1) and
        // `arena1.set_mr_registered(true)` removes arena1 from `UNREGISTERED_THP_BYTES`.
        // Under a 6 MiB limit, Arena 2 (2 MiB) MUST succeed with already_pinned == 4 MiB
        // (double-counting would report 6 MiB and wrongly refuse).
        arena1.set_mr_registered(true);
        assert!(arena1.is_mr_registered());
        assert_eq!(unregistered_thp_bytes(), 0);
        multi.memlock = Some(3 * thp); // 6 MiB
        multi.proc_status = Some("VmLck:\t       0 kB\nVmPin:\t    4096 kB\n".into());
        let arena2 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            REMOTE_ARENA_THP_BYTES,
            &multi,
        )
        .expect("registered arena1 in VmPin must not double-count against 6 MiB limit");
        assert_eq!(arena2.admission().already_pinned_bytes, 2 * thp);
        assert_eq!(unregistered_thp_bytes(), thp); // only unregistered arena2

        // Transitioning arena1 back to unregistered (e.g., Engram fill->serving re-registration)
        // restores its bytes to `UNREGISTERED_THP_BYTES`.
        arena1.set_mr_registered(false);
        assert!(!arena1.is_mr_registered());
        assert_eq!(unregistered_thp_bytes(), 2 * thp);

        drop(arena2);
        assert_eq!(unregistered_thp_bytes(), thp);
        drop(arena1);
        assert_eq!(unregistered_thp_bytes(), 0);

        // Once both arenas are released, 3 MiB limit with 0 VmPin admits a fresh 2 MiB arena cleanly.
        multi.memlock = Some(3 * 1024 * 1024);
        multi.proc_status = Some("VmLck:\t       0 kB\nVmPin:\t       0 kB\n".into());
        let arena3 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Kv.tag(),
            REMOTE_ARENA_THP_BYTES,
            &multi,
        )
        .expect("releasing arenas restores RLIMIT_MEMLOCK headroom");
        assert_eq!(unregistered_thp_bytes(), thp);
        drop(arena3);
        assert_eq!(unregistered_thp_bytes(), 0);
    }

    #[test]
    fn concurrent_thp_allocations_are_serialized_against_memlock_limit() {
        let _ledger = memory_ledger::test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        let thp = REMOTE_ARENA_THP_BYTES as u64;

        let mut sys = FakeThpSystem::synthetic_thp();
        // Exactly 2 arenas fit under the 4 MiB limit; 4 racing threads must yield 2 Ok + 2 Err.
        sys.memlock = Some(2 * thp);
        sys.smaps_delay = Some(std::time::Duration::from_millis(2));
        let barrier = std::sync::Barrier::new(4);

        let outcomes: Vec<Result<ThpHostArena, ThpArenaError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        ThpHostArena::allocate_with_system(
                            RemoteArenaOwner::Kv.tag(),
                            REMOTE_ARENA_THP_BYTES,
                            &sys,
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut ok_arenas = Vec::new();
        let mut memlock_errs = Vec::new();
        for outcome in outcomes {
            match outcome {
                Ok(arena) => ok_arenas.push(arena),
                Err(err @ ThpArenaError::MemlockInsufficient { .. }) => memlock_errs.push(err),
                Err(other) => panic!("unexpected error during concurrent memlock race: {other:?}"),
            }
        }
        assert_eq!(
            ok_arenas.len(),
            2,
            "THP_ADMISSION_LOCK must admit at most 2 arenas under 4 MiB RLIMIT_MEMLOCK"
        );
        assert_eq!(memlock_errs.len(), 2);
        assert_eq!(unregistered_thp_bytes(), 2 * thp);

        drop(ok_arenas);
        assert_eq!(unregistered_thp_bytes(), 0);
    }

    #[test]
    fn slow_thp_allocation_does_not_block_set_mr_registered_or_drop_and_checked_sub_prevents_wrap() {
        let _ledger = memory_ledger::test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        let thp = REMOTE_ARENA_THP_BYTES as u64;

        // 1) Fail-closed checked_sub never wraps u64 on underflow.
        let counter = AtomicU64::new(4096);
        assert!(!checked_sub_counter(&counter, "TEST_COUNTER", 8192, "unit_test_underflow"));
        assert_eq!(counter.load(Ordering::Acquire), 4096);
        assert!(checked_sub_counter(&counter, "TEST_COUNTER", 4096, "unit_test_exact"));
        assert_eq!(counter.load(Ordering::Acquire), 0);

        // 2) A slow allocation (sleeping in smaps verification) must NOT hold THP_ADMISSION_LOCK,
        //    so another thread's `set_mr_registered` and `Drop` finish immediately.
        let fast_sys = FakeThpSystem::synthetic_thp();
        let mut existing = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Kv.tag(),
            REMOTE_ARENA_THP_BYTES,
            &fast_sys,
        )
        .unwrap();

        let mut slow_sys = FakeThpSystem::synthetic_thp();
        slow_sys.smaps_delay = Some(std::time::Duration::from_millis(80));
        let entered_smaps = std::sync::atomic::AtomicBool::new(false);
        // The allocation stays inside its smaps check until the test releases it, so the checks
        // below see the in-flight state however the threads are scheduled.
        let release_smaps = std::sync::atomic::AtomicBool::new(false);
        struct NotifyingSys<'a> {
            inner: &'a FakeThpSystem,
            entered: &'a std::sync::atomic::AtomicBool,
            release: &'a std::sync::atomic::AtomicBool,
        }
        impl ThpSystem for NotifyingSys<'_> {
            fn base_page_size(&self) -> Result<usize, ThpArenaError> { self.inner.base_page_size() }
            fn read_thp_enabled(&self) -> Result<String, ThpArenaError> { self.inner.read_thp_enabled() }
            fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> { self.inner.read_hpage_pmd_size() }
            fn read_meminfo(&self) -> Result<String, ThpArenaError> { self.inner.read_meminfo() }
            fn read_zoneinfo(&self) -> Result<String, ThpArenaError> { self.inner.read_zoneinfo() }
            fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> { self.inner.read_overcommit_memory() }
            fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> { self.inner.memlock_limit_bytes() }
            fn read_self_status(&self) -> Result<Option<String>, ThpArenaError> { self.inner.read_self_status() }
            fn read_self_smaps(&self) -> Result<String, ThpArenaError> { self.inner.read_self_smaps() }
            fn read_self_smaps_for(&self, start: usize, bytes: usize) -> Result<String, ThpArenaError> {
                self.entered.store(true, Ordering::Release);
                let guard = std::time::Instant::now() + std::time::Duration::from_secs(60);
                while !self.release.load(Ordering::Acquire) && std::time::Instant::now() < guard {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                self.inner.read_self_smaps_for(start, bytes)
            }
            unsafe fn collapse_huge_pages(&self, ptr: *mut c_void, bytes: usize) -> Result<(), ThpArenaError> {
                unsafe { self.inner.collapse_huge_pages(ptr, bytes) }
            }
        }
        let notifying = NotifyingSys {
            inner: &slow_sys,
            entered: &entered_smaps,
            release: &release_smaps,
        };

        let slow_arena = std::thread::scope(|scope| {
            let handle = scope.spawn(|| {
                ThpHostArena::allocate_with_system(
                    RemoteArenaOwner::Engram.tag(),
                    REMOTE_ARENA_THP_BYTES,
                    &notifying,
                )
            });
            wait_for_worker_flag(&entered_smaps, &handle, "slow_alloc.entered_smaps");
            // While slow allocation is inside initial smaps_delay (post-fault-in, prior to
            // confirming whether MADV_COLLAPSE is needed), both unregistered reservations are
            // visible (2 * thp), the pre-fault arena reservation has already been released,
            // only the 2 MiB collapse scratch reservation remains (`thp`), and
            // `set_mr_registered` + `drop` complete without blocking behind the smaps check, which
            // is held until after they return (a blocked call would wait out the 60 s guard).
            assert_eq!(unregistered_thp_bytes(), 2 * thp);
            assert_eq!(in_flight_thp_reservation_bytes(), thp);
            let t0 = std::time::Instant::now();
            existing.set_mr_registered(true);
            existing.set_mr_registered(false);
            drop(existing);
            let elapsed = t0.elapsed();
            assert!(
                elapsed < std::time::Duration::from_secs(30),
                "set_mr_registered/drop blocked behind slow allocation ({elapsed:?})"
            );
            assert_eq!(unregistered_thp_bytes(), thp);
            release_smaps.store(true, Ordering::Release);
            handle.join().unwrap().unwrap()
        });
        assert_eq!(unregistered_thp_bytes(), thp);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);

        // 3) transition_mr_registration leaves state untouched on Err and updates atomically on Ok.
        let mut slow_arena = slow_arena;
        let err: Result<(), &str> = slow_arena.transition_mr_registration(true, |_, _| Err("boom"));
        assert!(err.is_err());
        assert!(!slow_arena.is_mr_registered());
        assert_eq!(unregistered_thp_bytes(), thp);
        slow_arena
            .transition_mr_registration::<(), &str>(true, |_, _| Ok(()))
            .unwrap();
        assert!(slow_arena.is_mr_registered());
        assert_eq!(unregistered_thp_bytes(), 0);
        drop(slow_arena);
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
    }

    /// RAII drop guard ensuring a test release flag is always set on scope exit or panic unwind,
    /// so `std::thread::scope` can never hang joining a paused worker thread.
    struct ReleaseOnDrop<'a>(&'a std::sync::atomic::AtomicBool);

    impl Drop for ReleaseOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    fn wait_for_flag(flag: &std::sync::atomic::AtomicBool, label: &str) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !flag.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for `{label}`"
            );
            std::thread::yield_now();
        }
    }

    fn wait_for_worker_flag<T>(
        flag: &std::sync::atomic::AtomicBool,
        handle: &std::thread::ScopedJoinHandle<'_, T>,
        label: &str,
    ) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !flag.load(Ordering::Acquire) {
            if handle.is_finished() && !flag.load(Ordering::Acquire) {
                panic!("worker thread exited before setting `{label}`");
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for `{label}`"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn concurrent_thp_allocations_cannot_double_spend_mem_available_or_commit_limit() {
        use std::sync::atomic::{AtomicBool, AtomicUsize};

        let _ledger = memory_ledger::test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
        let thp = REMOTE_ARENA_THP_BYTES as u64;
        let thp_kib = thp / 1024;

        // Case A: Pre-fault concurrency against MemAvailable — headroom fits exactly ONE 2 MiB
        // arena (+ 2 MiB collapse scratch + 80 KiB zone watermarks + 8 KiB metadata = 4,184 KiB),
        // NOT two racing allocations before the first completes fault-in.
        {
            let mut sys = FakeThpSystem::synthetic_thp();
            sys.meminfo = "\
MemTotal:       196608000 kB\n\
MemFree:             5000 kB\n\
MemAvailable:        5000 kB\n\
Inactive(file):         0 kB\n\
CommitLimit:     98304000 kB\n\
Committed_AS:    10000000 kB\n"
                .into();

            let entered_prefault = AtomicBool::new(false);
            let release_prefault = AtomicBool::new(false);
            let arena1 = std::thread::scope(|scope| {
                let handle = scope.spawn(|| {
                    ThpHostArena::allocate_with_system_inner(
                        RemoteArenaOwner::Kv.tag(),
                        REMOTE_ARENA_THP_BYTES,
                        &sys,
                        || {
                            entered_prefault.store(true, Ordering::Release);
                            wait_for_flag(&release_prefault, "case_a.release_prefault");
                        },
                        || {},
                    )
                });
                let _release_guard = ReleaseOnDrop(&release_prefault);
                wait_for_worker_flag(&entered_prefault, &handle, "case_a.entered_prefault");
                // Pre-fault in-flight reservation holds both arena bytes (`thp`) and 2 MiB
                // collapse scratch (`thp`).
                assert_eq!(in_flight_thp_reservation_bytes(), 2 * thp);
                assert_eq!(unregistered_thp_bytes(), thp);
                let second = ThpHostArena::allocate_with_system(
                    RemoteArenaOwner::Kv.tag(),
                    REMOTE_ARENA_THP_BYTES,
                    &sys,
                )
                .err();
                assert!(
                    matches!(second, Some(ThpArenaError::InsufficientHeadroom { .. })),
                    "pre-fault in-flight reservation must block second concurrent allocation against MemAvailable, got {second:?}"
                );
                release_prefault.store(true, Ordering::Release);
                handle.join().unwrap().unwrap()
            });
            assert_eq!(in_flight_thp_reservation_bytes(), 0);
            assert_eq!(unregistered_thp_bytes(), thp);
            drop(arena1);
            assert_eq!(unregistered_thp_bytes(), 0);
        }

        // Case B: Pre-fault concurrency against CommitLimit under overcommit_memory=2 —
        // CommitLimit - Committed_AS = 3 MiB (3072 kB) fits ONE 2 MiB arena, NOT two racing
        // allocations before the first finishes fault-in.
        {
            let mut sys = FakeThpSystem::synthetic_thp();
            sys.overcommit = 2;
            sys.meminfo = "\
MemTotal:       196608000 kB\n\
MemFree:        100000000 kB\n\
MemAvailable:   120000000 kB\n\
Inactive(file):  30000000 kB\n\
CommitLimit:     10003072 kB\n\
Committed_AS:    10000000 kB\n"
                .into();

            let entered_prefault = AtomicBool::new(false);
            let release_prefault = AtomicBool::new(false);
            let arena1 = std::thread::scope(|scope| {
                let handle = scope.spawn(|| {
                    ThpHostArena::allocate_with_system_inner(
                        RemoteArenaOwner::Engram.tag(),
                        REMOTE_ARENA_THP_BYTES,
                        &sys,
                        || {
                            entered_prefault.store(true, Ordering::Release);
                            wait_for_flag(&release_prefault, "case_b.release_prefault");
                        },
                        || {},
                    )
                });
                let _release_guard = ReleaseOnDrop(&release_prefault);
                wait_for_worker_flag(&entered_prefault, &handle, "case_b.entered_prefault");
                assert_eq!(in_flight_thp_reservation_bytes(), 2 * thp);
                let second = ThpHostArena::allocate_with_system(
                    RemoteArenaOwner::Engram.tag(),
                    REMOTE_ARENA_THP_BYTES,
                    &sys,
                )
                .err();
                assert!(
                    matches!(
                        second,
                        Some(ThpArenaError::InsufficientHeadroom {
                            overcommit_mode: 2,
                            ..
                        })
                    ),
                    "pre-fault in-flight reservation must block second concurrent allocation against CommitLimit under overcommit=2, got {second:?}"
                );
                release_prefault.store(true, Ordering::Release);
                handle.join().unwrap().unwrap()
            });
            assert_eq!(in_flight_thp_reservation_bytes(), 0);
            assert_eq!(unregistered_thp_bytes(), thp);
            drop(arena1);
            assert_eq!(unregistered_thp_bytes(), 0);
        }

        // Case C: Two-stage release with dynamic `/proc/meminfo` accounting matching Linux kernel
        // timing (`Committed_AS` rises by `committed_kib` at `mprotect(RW)` before fault-in, while
        // `MemAvailable`/`MemFree` drop by `faulted_kib` once `write_volatile` fault-in completes):
        // 0) Between `mprotect(RW)` and `write_volatile` fault-in, `Committed_AS` has already
        //    risen by 2 MiB while `MemAvailable`/`MemFree` remain at 7000 kB and
        //    `IN_FLIGHT_THP_RESERVATION_BYTES` still holds `2 * thp` (arena + collapse scratch),
        //    exercising the brief conservative `overcommit=2` double-count window
        //    (`commit_available_bytes == 0`).
        // 1) After fault-in completes and while `MADV_COLLAPSE` is in progress, `MemAvailable`/
        //    `MemFree` have dropped by 2 MiB and the arena's own 2 MiB pre-fault reservation has
        //    dropped while the 2 MiB collapse scratch stays reserved
        //    (`in_flight_thp_reservation_bytes() == thp`), blocking a concurrent allocation from
        //    stealing collapse headroom (`4952 - 2048 = 2904 < 4184 KiB`).
        // 2) Immediately after `MADV_COLLAPSE` completes — while thread 1 is still paused inside
        //    post-collapse `smaps` verification before returning — `in_flight_thp_reservation_bytes()`
        //    drops to 0. Thread 2 observes the post-fault dynamic `/proc/meminfo` (`MemAvailable =
        //    4952 kB >= 4184 kB`, `CommitLimit - Committed_AS = 2048 kB >= 2048 kB`) and succeeds,
        //    proving zero double-counting of thread 1's already-committed/faulted pages.
        {
            const INITIAL_MEM_AVAILABLE_KIB: u64 = 7000;
            const INITIAL_COMMITTED_AS_KIB: u64 = 10_000_000;
            const COMMIT_LIMIT_KIB: u64 = INITIAL_COMMITTED_AS_KIB + 4096;

            let mut base_sys = FakeThpSystem::synthetic_thp();
            base_sys.overcommit = 2;
            let committed_kib = AtomicU64::new(0);
            let faulted_kib = AtomicU64::new(0);

            struct DynamicMeminfoSys<'a> {
                inner: &'a FakeThpSystem,
                committed_kib: &'a AtomicU64,
                faulted_kib: &'a AtomicU64,
            }
            impl ThpSystem for DynamicMeminfoSys<'_> {
                fn base_page_size(&self) -> Result<usize, ThpArenaError> { self.inner.base_page_size() }
                fn read_thp_enabled(&self) -> Result<String, ThpArenaError> { self.inner.read_thp_enabled() }
                fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> { self.inner.read_hpage_pmd_size() }
                fn read_meminfo(&self) -> Result<String, ThpArenaError> {
                    let committed_delta = self.committed_kib.load(Ordering::Acquire);
                    let faulted = self.faulted_kib.load(Ordering::Acquire);
                    let avail = INITIAL_MEM_AVAILABLE_KIB.saturating_sub(faulted);
                    let committed = INITIAL_COMMITTED_AS_KIB.saturating_add(committed_delta);
                    Ok(format!(
                        "MemTotal:       196608000 kB\n\
                         MemFree:        {avail} kB\n\
                         MemAvailable:   {avail} kB\n\
                         Inactive(file): 0 kB\n\
                         CommitLimit:    {COMMIT_LIMIT_KIB} kB\n\
                         Committed_AS:   {committed} kB\n"
                    ))
                }
                fn read_zoneinfo(&self) -> Result<String, ThpArenaError> { self.inner.read_zoneinfo() }
                fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> { self.inner.read_overcommit_memory() }
                fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> { self.inner.memlock_limit_bytes() }
                fn read_self_status(&self) -> Result<Option<String>, ThpArenaError> { self.inner.read_self_status() }
                fn read_self_smaps(&self) -> Result<String, ThpArenaError> { self.inner.read_self_smaps() }
                fn read_self_smaps_for(&self, start: usize, bytes: usize) -> Result<String, ThpArenaError> {
                    self.inner.read_self_smaps_for(start, bytes)
                }
                unsafe fn collapse_huge_pages(&self, ptr: *mut c_void, bytes: usize) -> Result<(), ThpArenaError> {
                    unsafe { self.inner.collapse_huge_pages(ptr, bytes) }
                }
            }

            let dynamic_sys = DynamicMeminfoSys {
                inner: &base_sys,
                committed_kib: &committed_kib,
                faulted_kib: &faulted_kib,
            };

            let entered_after_mprotect = AtomicBool::new(false);
            let release_after_mprotect = AtomicBool::new(false);
            let entered_collapse = AtomicBool::new(false);
            let release_collapse = AtomicBool::new(false);
            let entered_post_collapse_smaps = AtomicBool::new(false);
            let release_post_collapse_smaps = AtomicBool::new(false);
            let smaps_calls = AtomicUsize::new(0);

            struct PausingCollapseSmapsSys<'a> {
                inner: &'a DynamicMeminfoSys<'a>,
                smaps_calls: &'a AtomicUsize,
                entered_collapse: &'a AtomicBool,
                release_collapse: &'a AtomicBool,
                entered_post_collapse_smaps: &'a AtomicBool,
                release_post_collapse_smaps: &'a AtomicBool,
            }
            impl ThpSystem for PausingCollapseSmapsSys<'_> {
                fn base_page_size(&self) -> Result<usize, ThpArenaError> { self.inner.base_page_size() }
                fn read_thp_enabled(&self) -> Result<String, ThpArenaError> { self.inner.read_thp_enabled() }
                fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> { self.inner.read_hpage_pmd_size() }
                fn read_meminfo(&self) -> Result<String, ThpArenaError> { self.inner.read_meminfo() }
                fn read_zoneinfo(&self) -> Result<String, ThpArenaError> { self.inner.read_zoneinfo() }
                fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> { self.inner.read_overcommit_memory() }
                fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> { self.inner.memlock_limit_bytes() }
                fn read_self_status(&self) -> Result<Option<String>, ThpArenaError> { self.inner.read_self_status() }
                fn read_self_smaps(&self) -> Result<String, ThpArenaError> { self.inner.read_self_smaps() }
                fn read_self_smaps_for(&self, start: usize, bytes: usize) -> Result<String, ThpArenaError> {
                    let call = self.smaps_calls.fetch_add(1, Ordering::AcqRel);
                    if call == 0 {
                        // First smaps reports 4 KiB pages so the allocator must run MADV_COLLAPSE.
                        let kib = bytes / 1024;
                        return Ok(format!(
                            "{start:x}-{:x} rw-p 00000000 00:00 0\n\
                             Size:               {kib} kB\n\
                             KernelPageSize:        4 kB\n\
                             MMUPageSize:           4 kB\n\
                             Rss:                {kib} kB\n\
                             AnonHugePages:         0 kB\n\
                             VmFlags: rd wr mr mw me ac sd hg\n",
                            start + bytes
                        ));
                    }
                    // Second (post-collapse) smaps pauses before returning 100% 2 MiB THP.
                    self.entered_post_collapse_smaps.store(true, Ordering::Release);
                    wait_for_flag(
                        self.release_post_collapse_smaps,
                        "case_c.release_post_collapse_smaps",
                    );
                    self.inner.read_self_smaps_for(start, bytes)
                }
                unsafe fn collapse_huge_pages(&self, ptr: *mut c_void, bytes: usize) -> Result<(), ThpArenaError> {
                    self.entered_collapse.store(true, Ordering::Release);
                    wait_for_flag(self.release_collapse, "case_c.release_collapse");
                    unsafe { self.inner.collapse_huge_pages(ptr, bytes) }
                }
            }

            let pausing = PausingCollapseSmapsSys {
                inner: &dynamic_sys,
                smaps_calls: &smaps_calls,
                entered_collapse: &entered_collapse,
                release_collapse: &release_collapse,
                entered_post_collapse_smaps: &entered_post_collapse_smaps,
                release_post_collapse_smaps: &release_post_collapse_smaps,
            };

            let (arena1, arena2) = std::thread::scope(|scope| {
                let handle = scope.spawn(|| {
                    ThpHostArena::allocate_with_system_inner(
                        RemoteArenaOwner::Kv.tag(),
                        REMOTE_ARENA_THP_BYTES,
                        &pausing,
                        || {
                            // Models Linux charging Committed_AS at mprotect(PROT_READ|PROT_WRITE),
                            // before write_volatile base-page fault-in updates MemAvailable/MemFree.
                            committed_kib.fetch_add(thp_kib, Ordering::AcqRel);
                            entered_after_mprotect.store(true, Ordering::Release);
                            wait_for_flag(
                                &release_after_mprotect,
                                "case_c.release_after_mprotect",
                            );
                        },
                        || {
                            faulted_kib.fetch_add(thp_kib, Ordering::AcqRel);
                        },
                    )
                });
                let _release_mprotect_guard = ReleaseOnDrop(&release_after_mprotect);
                let _release_collapse_guard = ReleaseOnDrop(&release_collapse);
                let _release_smaps_guard = ReleaseOnDrop(&release_post_collapse_smaps);

                // Phase 0: Thread 1 has completed mprotect(RW) (Committed_AS = 10_002_048 kB,
                // MemAvailable/MemFree still 7000 kB) and is paused before write_volatile
                // fault-in: the deliberate conservative double-count (Committed_AS + 2 * thp
                // in-flight reservation) saturates commit_available_bytes to 0 and blocks
                // concurrent admission under overcommit=2.
                wait_for_worker_flag(
                    &entered_after_mprotect,
                    &handle,
                    "case_c.entered_after_mprotect",
                );
                assert_eq!(committed_kib.load(Ordering::Acquire), thp_kib);
                assert_eq!(faulted_kib.load(Ordering::Acquire), 0);
                assert_eq!(in_flight_thp_reservation_bytes(), 2 * thp);
                assert_eq!(unregistered_thp_bytes(), thp);
                let during_prefault = ThpHostArena::allocate_with_system(
                    RemoteArenaOwner::Engram.tag(),
                    REMOTE_ARENA_THP_BYTES,
                    &dynamic_sys,
                )
                .err();
                assert!(
                    matches!(
                        during_prefault,
                        Some(ThpArenaError::InsufficientHeadroom {
                            overcommit_mode: 2,
                            commit_available_bytes: 0,
                            ..
                        })
                    ),
                    "mprotect-to-fault-in window must conservatively block concurrent admission under overcommit=2, got {during_prefault:?}"
                );
                release_after_mprotect.store(true, Ordering::Release);

                // Phase 1: Thread 1 has finished fault-in (dynamic meminfo now reflects
                // MemAvailable = 4952 kB, Committed_AS = 10_002_048 kB) and is paused inside
                // MADV_COLLAPSE: arena bytes are released while 2 MiB collapse scratch stays
                // reserved (`thp`), blocking a concurrent allocation from consuming collapse RAM.
                wait_for_worker_flag(&entered_collapse, &handle, "case_c.entered_collapse");
                assert_eq!(committed_kib.load(Ordering::Acquire), thp_kib);
                assert_eq!(faulted_kib.load(Ordering::Acquire), thp_kib);
                assert_eq!(in_flight_thp_reservation_bytes(), thp);
                assert_eq!(unregistered_thp_bytes(), thp);
                let during_collapse = ThpHostArena::allocate_with_system(
                    RemoteArenaOwner::Engram.tag(),
                    REMOTE_ARENA_THP_BYTES,
                    &dynamic_sys,
                )
                .err();
                assert!(
                    matches!(during_collapse, Some(ThpArenaError::InsufficientHeadroom { .. })),
                    "2 MiB collapse scratch reservation must block concurrent admission during MADV_COLLAPSE, got {during_collapse:?}"
                );

                // Phase 2: Release MADV_COLLAPSE and pause inside post-collapse smaps verification
                // (still before thread 1 returns): collapse scratch has dropped to 0, dynamic
                // meminfo reflects thread 1's committed + faulted 2 MiB (4952 kB MemAvailable,
                // 2048 kB CommitLimit headroom), and thread 2 MUST succeed without double-counting.
                release_collapse.store(true, Ordering::Release);
                wait_for_worker_flag(
                    &entered_post_collapse_smaps,
                    &handle,
                    "case_c.entered_post_collapse_smaps",
                );
                assert_eq!(in_flight_thp_reservation_bytes(), 0);
                assert_eq!(unregistered_thp_bytes(), thp);
                let arena2 = ThpHostArena::allocate_with_system_inner(
                    RemoteArenaOwner::Engram.tag(),
                    REMOTE_ARENA_THP_BYTES,
                    &dynamic_sys,
                    || {
                        committed_kib.fetch_add(thp_kib, Ordering::AcqRel);
                    },
                    || {
                        faulted_kib.fetch_add(thp_kib, Ordering::AcqRel);
                    },
                )
                .expect("post-fault/post-collapse allocation must not double-count against dynamic /proc/meminfo");
                assert_eq!(
                    arena2.admission().mem_available_bytes,
                    (INITIAL_MEM_AVAILABLE_KIB - thp_kib) * 1024
                );
                assert_eq!(
                    arena2.admission().admissible_bytes,
                    (INITIAL_MEM_AVAILABLE_KIB - thp_kib) * 1024
                );
                assert_eq!(arena2.admission().commit_available_bytes, thp);

                release_post_collapse_smaps.store(true, Ordering::Release);
                let arena1 = handle.join().unwrap().unwrap();
                (arena1, arena2)
            });
            assert_eq!(committed_kib.load(Ordering::Acquire), 2 * thp_kib);
            assert_eq!(faulted_kib.load(Ordering::Acquire), 2 * thp_kib);
            assert_eq!(smaps_calls.load(Ordering::Acquire), 2);
            assert_eq!(in_flight_thp_reservation_bytes(), 0);
            assert_eq!(unregistered_thp_bytes(), 2 * thp);
            drop(arena1);
            drop(arena2);
            assert_eq!(unregistered_thp_bytes(), 0);
        }

        // Case D: Rollbacks — both pre-fault unwind and post-fault smaps/collapse failures —
        // leave IN_FLIGHT_THP_RESERVATION_BYTES and UNREGISTERED_THP_BYTES cleanly at 0.
        {
            let healthy = FakeThpSystem::synthetic_thp();
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = ThpHostArena::allocate_with_system_inner(
                    RemoteArenaOwner::Kv.tag(),
                    REMOTE_ARENA_THP_BYTES,
                    &healthy,
                    || panic!("simulated pre-fault abort"),
                    || {},
                );
            }));
            assert!(panicked.is_err());
            assert_eq!(in_flight_thp_reservation_bytes(), 0);
            assert_eq!(unregistered_thp_bytes(), 0);

            let mut failing_smaps = FakeThpSystem::healthy();
            failing_smaps.smaps_override = Some(
                "7f0000000000-7f0000200000 rw-p 00000000 00:00 0\nRss: 2048 kB\nAnonHugePages: 0 kB\n"
                    .into(),
            );
            assert!(ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Kv.tag(),
                REMOTE_ARENA_THP_BYTES,
                &failing_smaps,
            )
            .is_err());
            assert_eq!(in_flight_thp_reservation_bytes(), 0);
            assert_eq!(unregistered_thp_bytes(), 0);

            let mut failing_collapse = failing_smaps;
            failing_collapse.collapse_error = Some("Cannot allocate memory (os error 12)".into());
            assert!(ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Engram.tag(),
                REMOTE_ARENA_THP_BYTES,
                &failing_collapse,
            )
            .is_err());
            assert_eq!(in_flight_thp_reservation_bytes(), 0);
            assert_eq!(unregistered_thp_bytes(), 0);
        }
    }

    #[test]
    fn smaps_verifier_rejects_partial_thp_and_4k_fallback() {
        let start = 0x7f00_0020_0000usize;
        let bytes = 2 * REMOTE_ARENA_THP_BYTES; // 4096 kB
        let good = format!(
            "{start:x}-{:x} rw-p 00000000 00:00 0\n\
Size:               4096 kB\n\
KernelPageSize:        4 kB\n\
MMUPageSize:           4 kB\n\
Rss:                4096 kB\n\
AnonHugePages:      4096 kB\n\
VmFlags: rd wr mr mw me ac hg\n",
            start + bytes
        );
        let check = verify_smaps_thp(&good, start, bytes).unwrap();
        assert_eq!(check.rss_kib, 4096);
        assert_eq!(check.anon_huge_kib, 4096);
        assert!(!check.nohuge_flag);

        // Partial THP (half 4 KiB fallback) MUST be refused.
        let partial = good.replace("AnonHugePages:      4096 kB", "AnonHugePages:      2048 kB");
        assert!(matches!(
            verify_smaps_thp(&partial, start, bytes),
            Err(ThpArenaError::SmapsVerificationFailed { .. })
        ));

        // 0 AnonHugePages (pure 4 KiB fallback) MUST be refused.
        let four_k = good.replace("AnonHugePages:      4096 kB", "AnonHugePages:         0 kB");
        assert!(matches!(
            verify_smaps_thp(&four_k, start, bytes),
            Err(ThpArenaError::SmapsVerificationFailed { .. })
        ));

        // `nh` (MADV_NOHUGEPAGE) flag MUST be refused.
        let nohuge = good.replace("hg", "nh");
        assert!(matches!(
            verify_smaps_thp(&nohuge, start, bytes),
            Err(ThpArenaError::SmapsVerificationFailed { .. })
        ));
    }

    #[test]
    fn smaps_refusal_unmaps_cleanly_with_zero_ledger_leak() {
        let _ledger = memory_ledger::test_guard();
        let mut fake = FakeThpSystem::healthy();
        fake.smaps_override = Some(
            "7f0000000000-7f0000200000 rw-p 00000000 00:00 0\nRss: 2048 kB\nAnonHugePages: 0 kB\n"
                .into(),
        );
        let test_tag = Tag::new(
            cuteafd_core::memory_layout::MemoryKind::Prefix,
            "remote-arena/test-smaps-refusal",
        );
        let err = ThpHostArena::allocate_with_system(test_tag, REMOTE_ARENA_THP_BYTES, &fake)
            .err()
            .expect("smaps failure must refuse allocation");
        assert!(matches!(err, ThpArenaError::SmapsVerificationFailed { .. }));
        // No leaked ledger entry on refusal.
        let leaked = memory_ledger::allocations()
            .into_iter()
            .filter(|rec| rec.key.tag == test_tag)
            .count();
        assert_eq!(leaked, 0);
    }

    #[test]
    fn collapse_enomem_refuses_cleanly_with_zero_ledger_leak() {
        let _ledger = memory_ledger::test_guard();
        let mut fake = FakeThpSystem::healthy();
        fake.smaps_override = Some(
            "7f0000000000-7f0000200000 rw-p 00000000 00:00 0\nRss: 2048 kB\nAnonHugePages: 0 kB\n"
                .into(),
        );
        fake.collapse_error = Some("Cannot allocate memory (os error 12)".into());
        let err = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            REMOTE_ARENA_THP_BYTES,
            &fake,
        )
        .err()
        .expect("MADV_COLLAPSE ENOMEM must refuse cleanly");
        assert!(matches!(
            err,
            ThpArenaError::SyscallFailed {
                op: "madvise(MADV_COLLAPSE)",
                ..
            }
        ));
        assert!(matches!(
            err.to_refusal(),
            RemoteArenaRefusal::ThpUnavailable { .. }
        ));
    }

    #[test]
    fn deterministic_2mib_aligned_allocation_and_ledger_lifecycle() {
        // Exercises real mmap + PROT_NONE guard isolation + 2 MiB alignment + MADV_DONTFORK +
        // MADV_HUGEPAGE + fault-in + memory_ledger recording/retirement independent of host fragmentation.
        let _ledger = memory_ledger::test_guard();
        let bytes = 2 * REMOTE_ARENA_THP_BYTES; // 4 MiB
        let sys = FakeThpSystem::synthetic_thp();
        let mut arena =
            ThpHostArena::allocate_with_system(RemoteArenaOwner::Kv.tag(), bytes, &sys)
                .expect("synthetic THP allocation must succeed");
        let ptr = arena.as_ptr() as usize;
        assert_eq!(ptr % REMOTE_ARENA_THP_BYTES, 0, "arena base must be 2 MiB aligned");
        assert_eq!(arena.len(), bytes);
        assert_eq!(arena.smaps_check().anon_huge_kib, (bytes / 1024) as u64);
        assert_eq!(arena.smaps_check().rss_kib, (bytes / 1024) as u64);
        assert_eq!(memory_ledger::tag_of(ptr), Some(RemoteArenaOwner::Kv.tag()));
        // Verify writable across the 2 MiB boundary.
        arena.as_mut_slice()[0] = 0x5a;
        arena.as_mut_slice()[REMOTE_ARENA_THP_BYTES] = 0xa5;
        arena.as_mut_slice()[bytes - 1] = 0x3c;
        assert_eq!(arena.as_slice()[0], 0x5a);
        assert_eq!(arena.as_slice()[REMOTE_ARENA_THP_BYTES], 0xa5);
        assert_eq!(arena.as_slice()[bytes - 1], 0x3c);
        drop(arena);
        assert_eq!(
            memory_ledger::tag_of(ptr),
            None,
            "dropping THP arena must retire its memory_ledger entry"
        );
    }

    #[test]
    fn real_linux_2mib_thp_allocation_or_clean_refusal() {
        // Exercises real Linux /proc/self/smaps + MADV_COLLAPSE path: either certifies genuine
        // 100% 2 MiB AnonHugePages backing or cleanly refuses without 4 KiB fallback or leaks.
        let _ledger = memory_ledger::test_guard();
        let bytes = REMOTE_ARENA_THP_BYTES; // 2 MiB
        let tag = Tag::new(
            cuteafd_core::memory_layout::MemoryKind::Prefix,
            "remote-arena/test-real-linux-thp",
        );
        match ThpHostArena::allocate_with_system(tag, bytes, &LinuxThpSystem) {
            Ok(arena) => {
                let ptr = arena.as_ptr() as usize;
                assert_eq!(ptr % REMOTE_ARENA_THP_BYTES, 0);
                assert_eq!(arena.smaps_check().anon_huge_kib, (bytes / 1024) as u64);
                assert_eq!(arena.smaps_check().rss_kib, (bytes / 1024) as u64);
                assert_eq!(memory_ledger::tag_of(ptr), Some(tag));
                drop(arena);
                assert_eq!(memory_ledger::tag_of(ptr), None);
            }
            Err(err) => {
                // Only known fail-closed host/environment refusal variants are permitted on the
                // real Linux path, and each must translate to its matching `RemoteArenaRefusal`.
                let refusal = err.to_refusal();
                match &err {
                    ThpArenaError::ThpUnavailable { .. }
                    | ThpArenaError::AdmissionDataMissing { .. }
                    | ThpArenaError::SyscallFailed {
                        op: "madvise(MADV_COLLAPSE)",
                        ..
                    } => {
                        assert!(
                            matches!(refusal, RemoteArenaRefusal::ThpUnavailable { .. }),
                            "expected ThpUnavailable refusal for {err:?}, got {refusal:?}"
                        );
                    }
                    ThpArenaError::SmapsVerificationFailed { .. } => {
                        assert!(
                            matches!(refusal, RemoteArenaRefusal::ThpVerificationFailed { .. }),
                            "expected ThpVerificationFailed refusal for {err:?}, got {refusal:?}"
                        );
                    }
                    ThpArenaError::MemlockInsufficient { .. } => {
                        assert!(
                            matches!(refusal, RemoteArenaRefusal::MemlockInsufficient { .. }),
                            "expected MemlockInsufficient refusal for {err:?}, got {refusal:?}"
                        );
                    }
                    ThpArenaError::InsufficientHeadroom { .. } => {
                        assert!(
                            matches!(refusal, RemoteArenaRefusal::InsufficientHeadroom { .. }),
                            "expected InsufficientHeadroom refusal for {err:?}, got {refusal:?}"
                        );
                    }
                    other => {
                        panic!("unexpected real-Linux THP allocation error: {other:?}");
                    }
                }
                let leaked = memory_ledger::allocations()
                    .into_iter()
                    .filter(|rec| rec.key.tag == tag)
                    .count();
                assert_eq!(leaked, 0, "refusal {err} leaked ledger entry");
                assert_eq!(unregistered_thp_bytes(), 0, "refusal {err} leaked unregistered THP bytes");
            }
        }
    }

    #[test]
    fn best_effort_falls_back_cleanly_on_collapse_enomem_while_strict_fails_closed() {
        let _ledger = memory_ledger::test_guard();
        let bytes = 2 * REMOTE_ARENA_THP_BYTES; // 4 MiB
        let spark_tag = RemoteArenaOwner::Engram.tag();
        let row_cache_tag = cuteafd_core::remote_arena::engram_row_cache_owner_tag();

        // Simulate a fragmented coordinator host: ample MemAvailable (136.7 GiB), THP [madvise],
        // 0% AnonHugePages in smaps, and madvise(MADV_COLLAPSE) returning ENOMEM.
        let mut fragmented = FakeThpSystem::healthy();
        fragmented.smaps_override = Some(
            "0-0 rw-p 00000000 00:00 0\nSize: 4096 kB\nKernelPageSize: 4 kB\nMMUPageSize: 4 kB\nRss: 4096 kB\nAnonHugePages: 0 kB\nVmFlags: rd wr mr mw me ac hg\n"
                .into(),
        );
        fragmented.collapse_error = Some("Cannot allocate memory (os error 12)".into());

        // 1. Strict Spark RemoteArena allocation MUST still fail closed with zero leaks.
        let strict_err = ThpHostArena::allocate_with_system(spark_tag, bytes, &fragmented)
            .err()
            .expect("strict Spark RemoteArena must fail closed on MADV_COLLAPSE ENOMEM");
        assert!(
            matches!(
                strict_err,
                ThpArenaError::SyscallFailed {
                    op: "madvise(MADV_COLLAPSE)",
                    ..
                }
            ),
            "unexpected strict error: {strict_err:?}"
        );
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);

        // 2. Best-effort coordinator RowCache allocation MUST succeed cleanly on the exact same
        //    fragmented host, keeping exact alignment, memory_ledger charge, and VmPin accounting.
        let mut arena =
            ThpHostArena::allocate_best_effort_with_system(row_cache_tag, bytes, &fragmented)
                .expect("best-effort coordinator RowCache must fall back cleanly on ENOMEM");
        let ptr = arena.as_ptr() as usize;
        assert_eq!(ptr % REMOTE_ARENA_THP_BYTES, 0);
        assert_eq!(arena.len(), bytes);
        assert!(!arena.is_thp_backed());
        assert_eq!(
            arena.admission().registration_estimate_bytes,
            registration_overhead_bytes_for_backing(bytes as u64, 0, 4096).unwrap()
        );
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
        assert_eq!(unregistered_thp_bytes(), bytes as u64);
        assert_eq!(memory_ledger::tag_of(ptr), Some(row_cache_tag));
        let ledger_bytes = memory_ledger::snapshot()
            .rows
            .iter()
            .filter(|r| r.key.space == Space::Pinned && r.key.tag == row_cache_tag)
            .map(|r| r.bytes)
            .sum::<usize>();
        assert_eq!(ledger_bytes, bytes);
        // Verify full read/write + MR registration transition + clean drop release.
        arena.as_mut_slice()[0] = 0x42;
        arena.as_mut_slice()[bytes - 1] = 0x24;
        assert_eq!(arena.as_slice()[0], 0x42);
        assert_eq!(arena.as_slice()[bytes - 1], 0x24);
        arena.set_mr_registered(true);
        assert_eq!(unregistered_thp_bytes(), 0);
        arena.set_mr_registered(false);
        assert_eq!(unregistered_thp_bytes(), bytes as u64);
        drop(arena);
        assert_eq!(memory_ledger::tag_of(ptr), None);
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);

        // 3. THP disabled ([never]): best-effort still succeeds on 4 KiB pages while strict fails.
        let mut disabled = FakeThpSystem::healthy();
        disabled.enabled = "always madvise [never]\n".into();
        assert!(matches!(
            ThpHostArena::allocate_with_system(spark_tag, bytes, &disabled),
            Err(ThpArenaError::ThpUnavailable { .. })
        ));
        let fallback_never =
            ThpHostArena::allocate_best_effort_with_system(row_cache_tag, bytes, &disabled)
                .expect("best-effort must succeed when THP is [never]");
        assert!(!fallback_never.is_thp_backed());
        assert_eq!(fallback_never.len(), bytes);
        assert_eq!(
            fallback_never.admission().registration_estimate_bytes,
            registration_overhead_bytes_for_backing(bytes as u64, 0, 4096).unwrap()
        );
        drop(fallback_never);
        assert_eq!(unregistered_thp_bytes(), 0);

        // 4. Insufficient RLIMIT_MEMLOCK / MemAvailable STILL fails closed even in best-effort mode.
        let mut low_memlock = FakeThpSystem::healthy();
        low_memlock.memlock = Some(REMOTE_ARENA_THP_BYTES as u64);
        assert!(matches!(
            ThpHostArena::allocate_best_effort_with_system(row_cache_tag, bytes, &low_memlock),
            Err(ThpArenaError::MemlockInsufficient { .. })
        ));
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
    }

    /// Stateful mock `ThpSystem` modeling chunked `MADV_COLLAPSE` on a fragmented UMA Spark:
    /// tracks exact `(offset, len)` collapse calls, tracks which 2 MiB PMDs succeeded vs returned
    /// `ENOMEM`, and reports matching `/proc/self/smaps` `AnonHugePages` and `Rss`.
    struct FragmentedSparkThpSystem {
        base_page: usize,
        enabled: String,
        pmd_size: u64,
        meminfo: String,
        zoneinfo: String,
        overcommit: i32,
        memlock: Option<u64>,
        proc_status: Option<String>,
        nohuge_flag: bool,
        rss_override_kib: Option<u64>,
        anon_huge_override_kib: Option<u64>,
        post_collapse_meminfo: Option<String>,
        meminfo_reads: std::sync::atomic::AtomicUsize,
        initial_huge_pmds: std::collections::BTreeSet<usize>,
        uncollapsible_pmds: std::collections::BTreeSet<usize>,
        fatal_collapse_error: Option<String>,
        unsupported_collapse: bool,
        always_eagain: bool,
        arena_base: std::sync::atomic::AtomicUsize,
        collapsed_pmds: Mutex<std::collections::BTreeSet<usize>>,
        collapse_calls: Mutex<Vec<(usize, usize)>>,
    }

    impl FragmentedSparkThpSystem {
        fn new(
            initial_huge_pmds: impl IntoIterator<Item = usize>,
            uncollapsible_pmds: impl IntoIterator<Item = usize>,
        ) -> Self {
            let initial: std::collections::BTreeSet<usize> = initial_huge_pmds.into_iter().collect();
            let base = FakeThpSystem::healthy();
            Self {
                base_page: base.base_page,
                enabled: base.enabled,
                pmd_size: base.pmd_size,
                meminfo: base.meminfo,
                zoneinfo: base.zoneinfo,
                overcommit: base.overcommit,
                memlock: base.memlock,
                proc_status: base.proc_status,
                nohuge_flag: false,
                rss_override_kib: None,
                anon_huge_override_kib: None,
                post_collapse_meminfo: None,
                meminfo_reads: std::sync::atomic::AtomicUsize::new(0),
                collapsed_pmds: Mutex::new(initial.clone()),
                initial_huge_pmds: initial,
                uncollapsible_pmds: uncollapsible_pmds.into_iter().collect(),
                fatal_collapse_error: None,
                unsupported_collapse: false,
                always_eagain: false,
                arena_base: std::sync::atomic::AtomicUsize::new(0),
                collapse_calls: Mutex::new(Vec::new()),
            }
        }

        fn calls(&self) -> Vec<(usize, usize)> {
            self.collapse_calls.lock().unwrap().clone()
        }
    }

    impl ThpSystem for FragmentedSparkThpSystem {
        fn base_page_size(&self) -> Result<usize, ThpArenaError> {
            Ok(self.base_page)
        }
        fn read_thp_enabled(&self) -> Result<String, ThpArenaError> {
            Ok(self.enabled.clone())
        }
        fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> {
            Ok(self.pmd_size)
        }
        fn read_meminfo(&self) -> Result<String, ThpArenaError> {
            let call = self.meminfo_reads.fetch_add(1, Ordering::AcqRel);
            if call > 0 {
                if let Some(after) = &self.post_collapse_meminfo {
                    return Ok(after.clone());
                }
            }
            Ok(self.meminfo.clone())
        }
        fn read_zoneinfo(&self) -> Result<String, ThpArenaError> {
            Ok(self.zoneinfo.clone())
        }
        fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> {
            Ok(self.overcommit)
        }
        fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> {
            Ok(self.memlock)
        }
        fn read_self_status(&self) -> Result<Option<String>, ThpArenaError> {
            Ok(self.proc_status.clone())
        }
        fn read_self_smaps(&self) -> Result<String, ThpArenaError> {
            Ok(String::new())
        }
        fn read_self_smaps_for(&self, start: usize, bytes: usize) -> Result<String, ThpArenaError> {
            self.arena_base.store(start, Ordering::Release);
            let total_pmds = bytes / REMOTE_ARENA_THP_BYTES;
            let kib = (bytes / 1024) as u64;
            let rss_kib = self.rss_override_kib.unwrap_or(kib);
            let huge_pmds = self
                .collapsed_pmds
                .lock()
                .unwrap()
                .iter()
                .filter(|&&idx| idx < total_pmds)
                .count() as u64;
            let anon_huge_kib = self
                .anon_huge_override_kib
                .unwrap_or_else(|| huge_pmds * (REMOTE_ARENA_THP_BYTES as u64 / 1024));
            let flags = if self.nohuge_flag {
                "rd wr mr mw me ac nh"
            } else {
                "rd wr mr mw me ac hg"
            };
            Ok(format!(
                "{start:x}-{:x} rw-p 00000000 00:00 0\n\
Size:               {kib} kB\n\
KernelPageSize:        4 kB\n\
MMUPageSize:           4 kB\n\
Rss:                {rss_kib} kB\n\
AnonHugePages:      {anon_huge_kib} kB\n\
VmFlags: {flags}\n",
                start + bytes
            ))
        }
        unsafe fn collapse_huge_pages(
            &self,
            ptr: *mut c_void,
            bytes: usize,
        ) -> Result<(), ThpArenaError> {
            match unsafe { self.collapse_huge_pages_chunk(ptr, bytes)? } {
                CollapseOutcome::Collapsed | CollapseOutcome::Unsupported => Ok(()),
                CollapseOutcome::NoContiguousMemory => Err(ThpArenaError::SyscallFailed {
                    op: "madvise(MADV_COLLAPSE)",
                    detail: "Cannot allocate memory (os error 12)".into(),
                }),
            }
        }
        unsafe fn collapse_huge_pages_chunk(
            &self,
            ptr: *mut c_void,
            bytes: usize,
        ) -> Result<CollapseOutcome, ThpArenaError> {
            let base = self.arena_base.load(Ordering::Acquire);
            let offset = (ptr as usize).saturating_sub(base);
            self.collapse_calls.lock().unwrap().push((offset, bytes));
            if let Some(detail) = &self.fatal_collapse_error {
                return Err(ThpArenaError::SyscallFailed {
                    op: "madvise(MADV_COLLAPSE)",
                    detail: detail.clone(),
                });
            }
            if self.always_eagain {
                return collapse_slice_with_retry(|| {
                    Err(io::Error::from_raw_os_error(libc::EAGAIN))
                });
            }
            if self.unsupported_collapse {
                return Ok(CollapseOutcome::Unsupported);
            }
            let first_pmd = offset / REMOTE_ARENA_THP_BYTES;
            let pmd_count = bytes / REMOTE_ARENA_THP_BYTES;
            let mut collapsed = self.collapsed_pmds.lock().unwrap();
            // Mirror Linux kernel `madvise_collapse()`: walk PMDs in order, collapsing each until
            // hitting the first uncollapsible PMD and aborting the call with ENOMEM.
            for pmd in first_pmd..first_pmd + pmd_count {
                if self.uncollapsible_pmds.contains(&pmd) && !self.initial_huge_pmds.contains(&pmd)
                {
                    return Ok(CollapseOutcome::NoContiguousMemory);
                }
                collapsed.insert(pmd);
            }
            Ok(CollapseOutcome::Collapsed)
        }
    }

    #[test]
    fn spark_remote_arena_fails_closed_on_thp_disabled_memlock_headroom_smaps_and_fatal_collapse() {
        let _ledger = memory_ledger::test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
        let bytes = 2 * REMOTE_ARENA_THP_BYTES; // 4 MiB
        let tag = RemoteArenaOwner::Engram.tag();

        // 1. THP disabled ([never]) MUST still fail closed on Spark RemoteArena.
        let mut disabled = FragmentedSparkThpSystem::new([], []);
        disabled.enabled = "always madvise [never]\n".into();
        let err = ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes, &disabled)
            .err()
            .expect("Spark RemoteArena must fail closed when THP is [never]");
        assert!(matches!(err, ThpArenaError::ThpUnavailable { .. }));
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);

        // 2. Wrong hpage_pmd_size MUST still fail closed.
        let mut wrong_pmd = FragmentedSparkThpSystem::new([], []);
        wrong_pmd.pmd_size = 64 * 1024;
        assert!(matches!(
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes, &wrong_pmd),
            Err(ThpArenaError::ThpUnavailable { .. })
        ));
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);

        // 3. Insufficient RLIMIT_MEMLOCK MUST still fail closed with zero leaks.
        let mut low_memlock = FragmentedSparkThpSystem::new([], []);
        low_memlock.memlock = Some(REMOTE_ARENA_THP_BYTES as u64);
        assert!(matches!(
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes, &low_memlock),
            Err(ThpArenaError::MemlockInsufficient { .. })
        ));
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);

        // 4. Insufficient MemAvailable MUST still fail closed with zero leaks.
        let mut low_mem = FragmentedSparkThpSystem::new([], []);
        low_mem.meminfo = "\
MemTotal:       10000 kB\n\
MemFree:         1000 kB\n\
MemAvailable:    1000 kB\n\
Inactive(file):  1000 kB\n\
CommitLimit:    10000 kB\n\
Committed_AS:    1000 kB\n"
            .into();
        assert!(matches!(
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes, &low_mem),
            Err(ThpArenaError::InsufficientHeadroom { .. })
        ));
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);

        // 5. VMA marked `nh` (MADV_NOHUGEPAGE) MUST fail closed via smaps verification.
        let mut nohuge = FragmentedSparkThpSystem::new([], []);
        nohuge.nohuge_flag = true;
        assert!(matches!(
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes, &nohuge),
            Err(ThpArenaError::SmapsVerificationFailed { .. })
        ));
        assert!(nohuge.calls().is_empty(), "nh VMA must fail closed before collapse");
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);

        // 6. Non-resident VMA (Rss < bytes) MUST fail closed via smaps verification.
        let mut short_rss = FragmentedSparkThpSystem::new([], []);
        short_rss.rss_override_kib = Some((bytes / 1024 - 4) as u64);
        assert!(matches!(
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes, &short_rss),
            Err(ThpArenaError::SmapsVerificationFailed { .. })
        ));
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);

        // 7. Fatal MADV_COLLAPSE syscall error (e.g. EFAULT / EACCES, NOT ENOMEM) MUST propagate
        //    and roll back cleanly with zero ledger/counter leaks.
        let mut fatal = FragmentedSparkThpSystem::new([], []);
        fatal.fatal_collapse_error = Some("Bad address (os error 14)".into());
        let fatal_err = ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes, &fatal)
            .err()
            .expect("fatal EFAULT during MADV_COLLAPSE must fail closed");
        assert!(matches!(
            fatal_err,
            ThpArenaError::SyscallFailed {
                op: "madvise(MADV_COLLAPSE)",
                ..
            }
        ));
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
        let leaked = memory_ledger::allocations()
            .into_iter()
            .filter(|rec| rec.key.tag == tag)
            .count();
        assert_eq!(leaked, 0);
    }

    #[test]
    fn spark_remote_arena_chunked_collapse_maximizes_thp_on_fragmented_host() {
        let _ledger = memory_ledger::test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
        let tag = RemoteArenaOwner::Engram.tag();

        // 1. Multi-chunk fragmented arena: 70 MiB (35 x 2 MiB PMDs = one 64 MiB chunk + one 6 MiB
        //    tail chunk). Only 5 PMDs are initially THP; PMDs {3, 27} in chunk 0 and PMD {33} in
        //    chunk 1 return ENOMEM. Chunked collapse must fall back to 2 MiB sub-chunks inside
        //    each failing chunk, collapsing all 32 remaining PMDs (64 MiB / 70 MiB = 91.4% THP)
        //    while skipping ONLY the 3 genuinely fragmented PMDs.
        let total_pmds = 35usize;
        let bytes = total_pmds * REMOTE_ARENA_THP_BYTES; // 70 MiB
        let fragmented = FragmentedSparkThpSystem::new([0, 1, 2, 10, 34], [3, 27, 33]);

        // Strict allocation on the exact same fragmented host MUST still fail closed!
        let strict_err = ThpHostArena::allocate_with_system(tag, bytes, &fragmented)
            .err()
            .expect("strict ThpHostArena::allocate must still fail closed on ENOMEM");
        assert!(matches!(
            strict_err,
            ThpArenaError::SyscallFailed {
                op: "madvise(MADV_COLLAPSE)",
                ..
            }
        ));
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);

        // Fresh fragmented system for SparkBestEffort allocation.
        let fragmented = FragmentedSparkThpSystem::new([0, 1, 2, 10, 34], [3, 27, 33]);
        let mut arena =
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes, &fragmented)
                .expect("SparkBestEffort must succeed across chunked ENOMEM fragmentation");
        let ptr = arena.as_ptr() as usize;
        assert_eq!(ptr % REMOTE_ARENA_THP_BYTES, 0);
        assert_eq!(arena.len(), bytes);
        assert!(!arena.is_thp_backed(), "partial THP (32/35 PMDs) must report is_thp_backed=false");

        let smaps = arena.smaps_check();
        assert!(!smaps.nohuge_flag);
        assert_eq!(smaps.rss_kib, (bytes / 1024) as u64);
        assert_eq!(
            smaps.anon_huge_kib,
            ((total_pmds - 3) * REMOTE_ARENA_THP_BYTES / 1024) as u64,
            "chunked collapse must maximize collapsed 2 MiB PMDs (32 of 35)"
        );
        assert!(smaps.anon_huge_kib < smaps.rss_kib);

        let calls = fragmented.calls();
        // Chunk 0: 1 x 64 MiB (ENOMEM) + 32 x 2 MiB sub-chunks;
        // Chunk 1: 1 x 6 MiB (ENOMEM) + 3 x 2 MiB sub-chunks => 37 total calls.
        assert_eq!(calls[0], (0, SPARK_COLLAPSE_CHUNK_BYTES));
        assert_eq!(calls[1], (0, REMOTE_ARENA_THP_BYTES));
        assert_eq!(calls[33], (SPARK_COLLAPSE_CHUNK_BYTES, 3 * REMOTE_ARENA_THP_BYTES));
        assert_eq!(calls.len(), 1 + 32 + 1 + 3);

        // Admission, ledger, and counter invariants remain exact.
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
        assert_eq!(unregistered_thp_bytes(), bytes as u64);
        assert_eq!(
            arena.admission().registration_estimate_bytes,
            registration_overhead_bytes_for_backing(
                bytes as u64,
                ((total_pmds - 3) * REMOTE_ARENA_THP_BYTES) as u64,
                4096,
            )
            .unwrap()
        );
        assert_eq!(arena.admission().registration_estimate_bytes, 217_088);
        assert!(arena.admission().required_bytes <= arena.admission().admissible_bytes);
        assert_eq!(memory_ledger::tag_of(ptr), Some(tag));
        let ledger_bytes: usize = memory_ledger::snapshot()
            .rows
            .iter()
            .filter(|r| r.key.space == Space::Pinned && r.key.tag == tag)
            .map(|r| r.bytes)
            .sum();
        assert_eq!(ledger_bytes, bytes);

        // Verify RW access across chunk boundary, MR registration transitions, and clean drop.
        arena.as_mut_slice()[0] = 0x11;
        arena.as_mut_slice()[SPARK_COLLAPSE_CHUNK_BYTES] = 0x22;
        arena.as_mut_slice()[bytes - 1] = 0x33;
        assert_eq!(arena.as_slice()[0], 0x11);
        assert_eq!(arena.as_slice()[SPARK_COLLAPSE_CHUNK_BYTES], 0x22);
        assert_eq!(arena.as_slice()[bytes - 1], 0x33);
        arena.set_mr_registered(true);
        assert_eq!(unregistered_thp_bytes(), 0);
        arena.set_mr_registered(false);
        assert_eq!(unregistered_thp_bytes(), bytes as u64);
        drop(arena);
        assert_eq!(memory_ledger::tag_of(ptr), None);
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);

        // 2. Contiguous multi-chunk host (128 MiB = 2 x 64 MiB chunks, 0 bad PMDs, 0% initial THP):
        //    Must issue ONLY 2 chunk syscalls (zero 2 MiB fallback) and reach 100% THP.
        let bytes_128m = 2 * SPARK_COLLAPSE_CHUNK_BYTES;
        let contiguous = FragmentedSparkThpSystem::new([], []);
        let arena_100 =
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes_128m, &contiguous)
                .expect("contiguous multi-chunk Spark arena must collapse cleanly");
        assert!(arena_100.is_thp_backed());
        assert_eq!(arena_100.smaps_check().anon_huge_kib, (bytes_128m / 1024) as u64);
        assert_eq!(
            arena_100.admission().registration_estimate_bytes,
            registration_overhead_bytes(bytes_128m as u64, 4096, REMOTE_ARENA_THP_BYTES as u64)
                .unwrap()
        );
        assert_eq!(
            contiguous.calls(),
            vec![
                (0, SPARK_COLLAPSE_CHUNK_BYTES),
                (SPARK_COLLAPSE_CHUNK_BYTES, SPARK_COLLAPSE_CHUNK_BYTES),
            ]
        );
        drop(arena_100);
        assert_eq!(unregistered_thp_bytes(), 0);

        // 3. Fast path: already 100% 2 MiB THP after MADV_HUGEPAGE fault-in issues 0 collapse calls.
        let bytes_4m = 2 * REMOTE_ARENA_THP_BYTES;
        let already_huge = FragmentedSparkThpSystem::new([0, 1], []);
        let arena_fast =
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes_4m, &already_huge)
                .expect("already-100% THP arena must succeed via fast path");
        assert!(arena_fast.is_thp_backed());
        assert!(already_huge.calls().is_empty());
        assert_eq!(
            arena_fast.admission().registration_estimate_bytes,
            registration_overhead_bytes(bytes_4m as u64, 4096, REMOTE_ARENA_THP_BYTES as u64)
                .unwrap()
        );
        drop(arena_fast);
        assert_eq!(unregistered_thp_bytes(), 0);

        // 4. Pre-6.1 kernel returning EINVAL (Unsupported) stops sweep after 1 call and keeps
        //    the initial MADV_HUGEPAGE backing verified via smaps.
        let mut pre_61 = FragmentedSparkThpSystem::new([0], []);
        pre_61.unsupported_collapse = true;
        let arena_einval =
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes_4m, &pre_61)
                .expect("EINVAL (Unsupported) must break sweep cleanly and verify smaps");
        assert!(!arena_einval.is_thp_backed());
        assert_eq!(arena_einval.smaps_check().anon_huge_kib, (REMOTE_ARENA_THP_BYTES / 1024) as u64);
        assert_eq!(
            arena_einval.admission().registration_estimate_bytes,
            registration_overhead_bytes_for_backing(
                bytes_4m as u64,
                REMOTE_ARENA_THP_BYTES as u64,
                4096,
            )
            .unwrap()
        );
        assert_eq!(arena_einval.admission().registration_estimate_bytes, 73_728);
        assert_eq!(pre_61.calls().len(), 1);
        drop(arena_einval);
        assert_eq!(unregistered_thp_bytes(), 0);

        // 5. Exhausted contiguous memory: once 32 consecutive 2 MiB PMDs return ENOMEM, chunked
        //    collapse stops cleanly instead of hammering every remaining PMD with synchronous
        //    kernel compaction sweeps, while preserving exact smaps + registration accounting.
        let total_128 = 128usize; // 256 MiB = 4 x 64 MiB chunks
        let bytes_256m = total_128 * REMOTE_ARENA_THP_BYTES;
        let exhausted = FragmentedSparkThpSystem::new(0..10usize, 10..total_128);
        let arena_capped =
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes_256m, &exhausted)
                .expect("exhausted Spark arena must stop compaction sweep early and succeed");
        assert!(!arena_capped.is_thp_backed());
        assert_eq!(
            arena_capped.smaps_check().anon_huge_kib,
            (10 * REMOTE_ARENA_THP_BYTES / 1024) as u64
        );
        let capped_calls = exhausted.calls();
        // Chunk 0: 1 x 64 MiB (ENOMEM) + 10 collapsible + 22 ENOMEM;
        // Chunk 1: 1 x 64 MiB (ENOMEM) + 10 ENOMEM -> hits 32 consecutive ENOMEM and stops!
        // Chunks 2 and 3 (64 PMDs) are NEVER touched with MADV_COLLAPSE.
        assert_eq!(capped_calls.len(), 1 + 32 + 1 + 10);
        assert_eq!(
            arena_capped.admission().registration_estimate_bytes,
            registration_overhead_bytes_for_backing(
                bytes_256m as u64,
                (10 * REMOTE_ARENA_THP_BYTES) as u64,
                4096,
            )
            .unwrap()
        );
        drop(arena_capped);
        assert_eq!(unregistered_thp_bytes(), 0);
    }

    #[test]
    fn spark_remote_arena_registration_estimate_tracks_certified_backing_and_rechecks_headroom() {
        let _ledger = memory_ledger::test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
        let tag = RemoteArenaOwner::Engram.tag();
        let thp = REMOTE_ARENA_THP_BYTES;
        let bytes_6m = 3 * thp; // 6 MiB = 3 PMDs

        // 1. 100% THP (6 MiB) -> exact `registration_overhead_bytes(6 MiB, 4096, 2 MiB)` = 4,096 B.
        let full_thp = FragmentedSparkThpSystem::new([0, 1, 2], []);
        let arena_full =
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes_6m, &full_thp)
                .expect("100% THP 6 MiB Spark arena must succeed");
        assert!(arena_full.is_thp_backed());
        assert_eq!(
            arena_full.admission().registration_estimate_bytes,
            registration_overhead_bytes(bytes_6m as u64, 4096, thp as u64).unwrap()
        );
        assert_eq!(arena_full.admission().registration_estimate_bytes, 4096);
        drop(arena_full);

        // 2. Partial THP (6 MiB: 4 MiB THP + 2 MiB base pages):
        //    (2 + 512) * 136 = 69,904 -> rounded up to 4096 = 73,728 B (NOT 4,096 B!).
        let partial = FragmentedSparkThpSystem::new([], [1]);
        let arena_partial =
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes_6m, &partial)
                .expect("partial THP 6 MiB Spark arena must succeed");
        assert!(!arena_partial.is_thp_backed());
        assert_eq!(arena_partial.smaps_check().anon_huge_kib, (2 * thp / 1024) as u64);
        assert_eq!(arena_partial.admission().registration_estimate_bytes, 73_728);
        assert!(arena_partial.admission().required_bytes <= arena_partial.admission().admissible_bytes);
        drop(arena_partial);

        // 3. 0% THP (6 MiB pure 4 KiB base pages): 1536 * 136 = 208,896 B.
        let zero_thp = FragmentedSparkThpSystem::new([], [0, 1, 2]);
        let arena_zero =
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes_6m, &zero_thp)
                .expect("0% THP 6 MiB Spark arena with ample RAM must succeed");
        assert!(!arena_zero.is_thp_backed());
        assert_eq!(arena_zero.smaps_check().anon_huge_kib, 0);
        assert_eq!(arena_zero.admission().registration_estimate_bytes, 208_896);
        assert_eq!(
            arena_zero.admission().registration_estimate_bytes,
            registration_overhead_bytes_for_backing(bytes_6m as u64, 0, 4096).unwrap()
        );
        drop(arena_zero);

        // 4. Non-2 MiB-aligned `AnonHugePages` (2560 kB = 2.5 MiB on 6 MiB arena) must round
        //    DOWN to 2 MiB THP + 4 MiB base pages = (1 + 1024) * 136 rounded up = 143,360 B,
        //    never understating MR registration metadata.
        let mut unaligned_smaps = FragmentedSparkThpSystem::new([], [0, 1, 2]);
        unaligned_smaps.anon_huge_override_kib = Some(2560);
        let arena_unaligned =
            ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes_6m, &unaligned_smaps)
                .expect("unaligned AnonHugePages must round down conservatively");
        assert_eq!(arena_unaligned.smaps_check().anon_huge_kib, 2560);
        assert_eq!(
            arena_unaligned.admission().registration_estimate_bytes,
            registration_overhead_bytes_for_backing(bytes_6m as u64, thp as u64, 4096).unwrap()
        );
        assert_eq!(arena_unaligned.admission().registration_estimate_bytes, 143_360);
        drop(arena_unaligned);

        // 5. Post-collapse pre-allocation budget re-check:
        //    For 6 MiB with 80 KiB zone watermarks, 24 KiB page_metadata, 2048 KiB collapse scratch:
        //    - 100% THP requires 6144 + 80 + 24 + 2048 + 4 = 8300 KiB.
        //    - Partial THP (4 MiB THP + 2 MiB base) requires 8300 + 68 = 8368 KiB.
        //    With MemAvailable = 8320 KiB, pre-allocation passes (8320 >= 8300), then post-collapse
        //    re-check MUST fail closed with InsufficientHeadroom and zero leaks!
        let mut tight_pre = FragmentedSparkThpSystem::new([], [1]);
        tight_pre.meminfo = "\
MemTotal:       196608000 kB\n\
MemFree:             8320 kB\n\
MemAvailable:        8320 kB\n\
Inactive(file):         0 kB\n\
CommitLimit:    196608000 kB\n\
Committed_AS:     1000000 kB\n"
            .into();
        let err_tight = ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes_6m, &tight_pre)
            .err()
            .expect("partial THP exceeding pre-allocation headroom must fail closed");
        assert!(
            matches!(
                err_tight,
                ThpArenaError::InsufficientHeadroom {
                    required_bytes,
                    admissible_bytes,
                    ..
                } if required_bytes == 8368 * 1024 && admissible_bytes == 8320 * 1024
            ),
            "unexpected tight-headroom error: {err_tight:?}"
        );
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
        assert_eq!(
            memory_ledger::allocations()
                .into_iter()
                .filter(|rec| rec.key.tag == tag)
                .count(),
            0
        );

        // 6. Post-collapse live `/proc/meminfo` re-check:
        //    Ample pre-allocation headroom (100 MiB), but post-fault live MemAvailable drops to
        //    100 KiB — below `zone_high_low (80 KiB) + actual_reg (72 KiB) = 152 KiB`.
        //    Must fail closed with InsufficientHeadroom and zero leaks!
        let mut tight_live = FragmentedSparkThpSystem::new([], [1]);
        tight_live.post_collapse_meminfo = Some(
            "\
MemTotal:       196608000 kB\n\
MemFree:              100 kB\n\
MemAvailable:         100 kB\n\
Inactive(file):         0 kB\n\
CommitLimit:    196608000 kB\n\
Committed_AS:     1000000 kB\n"
                .into(),
        );
        let err_live = ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes_6m, &tight_live)
            .err()
            .expect("live post-fault headroom drop below zone + actual_reg must fail closed");
        assert!(
            matches!(
                err_live,
                ThpArenaError::InsufficientHeadroom {
                    required_bytes,
                    admissible_bytes,
                    ..
                } if required_bytes == 152 * 1024 && admissible_bytes == 100 * 1024
            ),
            "unexpected live-headroom error: {err_live:?}"
        );
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
        assert_eq!(
            memory_ledger::allocations()
                .into_iter()
                .filter(|rec| rec.key.tag == tag)
                .count(),
            0
        );

        // 7. Unconditional live post-fault `/proc/meminfo` re-check when backing matches the
        //    initial estimate (100% THP: actual_reg == initial_reg == 4 KiB):
        //    Ample pre-allocation headroom (100 MiB), but post-fault live MemAvailable drops to
        //    50 KiB — below `zone_high_low (80 KiB) + actual_reg (4 KiB) = 84 KiB`.
        //    Must fail closed with InsufficientHeadroom and zero leaks!
        let mut tight_live_full_thp = FragmentedSparkThpSystem::new([0, 1, 2], []);
        tight_live_full_thp.post_collapse_meminfo = Some(
            "\
MemTotal:       196608000 kB\n\
MemFree:               50 kB\n\
MemAvailable:          50 kB\n\
Inactive(file):         0 kB\n\
CommitLimit:    196608000 kB\n\
Committed_AS:     1000000 kB\n"
                .into(),
        );
        let err_live_full = ThpHostArena::allocate_spark_remote_arena_with_system(
            tag,
            bytes_6m,
            &tight_live_full_thp,
        )
        .err()
        .expect("100% THP live post-fault headroom drop below zone + reg must fail closed");
        assert!(
            matches!(
                err_live_full,
                ThpArenaError::InsufficientHeadroom {
                    required_bytes,
                    admissible_bytes,
                    ..
                } if required_bytes == 84 * 1024 && admissible_bytes == 50 * 1024
            ),
            "unexpected 100%-THP live-headroom error: {err_live_full:?}"
        );
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
        assert_eq!(
            memory_ledger::allocations()
                .into_iter()
                .filter(|rec| rec.key.tag == tag)
                .count(),
            0
        );
    }

    #[test]
    fn real_linux_spark_remote_arena_allocation_or_clean_refusal() {
        let _ledger = memory_ledger::test_guard();
        let bytes = REMOTE_ARENA_THP_BYTES; // 2 MiB
        match ThpHostArena::allocate_spark_remote_arena(RemoteArenaOwner::Engram, bytes) {
            Ok(arena) => {
                let ptr = arena.as_ptr() as usize;
                assert_eq!(ptr % REMOTE_ARENA_THP_BYTES, 0);
                assert!(!arena.smaps_check().nohuge_flag);
                assert_eq!(arena.smaps_check().rss_kib, (bytes / 1024) as u64);
                assert!(arena.smaps_check().anon_huge_kib <= arena.smaps_check().rss_kib);
                assert_eq!(
                    arena.is_thp_backed(),
                    arena.smaps_check().anon_huge_kib == arena.smaps_check().rss_kib
                );
                assert_eq!(
                    arena.admission().registration_estimate_bytes,
                    certified_registration_overhead_bytes(
                        bytes as u64,
                        arena.admission().base_page_bytes,
                        arena.smaps_check(),
                        true,
                    )
                    .unwrap()
                );
                assert!(arena.admission().required_bytes <= arena.admission().admissible_bytes);
                assert_eq!(memory_ledger::tag_of(ptr), Some(RemoteArenaOwner::Engram.tag()));
                drop(arena);
                assert_eq!(memory_ledger::tag_of(ptr), None);
                assert_eq!(unregistered_thp_bytes(), 0);
            }
            Err(err) => {
                assert!(
                    matches!(
                        err,
                        ThpArenaError::ThpUnavailable { .. }
                            | ThpArenaError::AdmissionDataMissing { .. }
                            | ThpArenaError::MemlockInsufficient { .. }
                            | ThpArenaError::InsufficientHeadroom { .. }
                    ),
                    "unexpected real-Linux Spark RemoteArena error: {err:?}"
                );
                assert_eq!(unregistered_thp_bytes(), 0);
                assert_eq!(in_flight_thp_reservation_bytes(), 0);
            }
        }
    }

    #[test]
    fn persistent_eagain_falls_back_like_enomem_after_retries_while_strict_and_efault_fail() {
        let _ledger = memory_ledger::test_guard();
        let eagain = || Err(io::Error::from_raw_os_error(libc::EAGAIN));

        let mut calls = 0usize;
        assert_eq!(
            collapse_slice_with_retry(|| {
                calls += 1;
                if calls < 3 { eagain() } else { Ok(()) }
            })
            .unwrap(),
            CollapseOutcome::Collapsed
        );
        assert_eq!(calls, 3);

        calls = 0;
        assert_eq!(
            collapse_slice_with_retry(|| {
                calls += 1;
                eagain()
            })
            .unwrap(),
            CollapseOutcome::NoContiguousMemory
        );
        assert_eq!(calls, 3);

        assert_eq!(
            collapse_slice_with_retry(|| Err(io::Error::from_raw_os_error(libc::ENOMEM))).unwrap(),
            CollapseOutcome::NoContiguousMemory
        );
        assert!(matches!(
            collapse_slice_with_retry(|| Err(io::Error::from_raw_os_error(libc::EFAULT))),
            Err(ThpArenaError::SyscallFailed { op: "madvise(MADV_COLLAPSE)", .. })
        ));

        let mut sys = FragmentedSparkThpSystem::new([], []);
        sys.always_eagain = true;
        let tag = RemoteArenaOwner::Engram.tag();
        let bytes = 2 * REMOTE_ARENA_THP_BYTES;
        assert!(ThpHostArena::allocate_with_system(tag, bytes, &sys).is_err());

        let arena = ThpHostArena::allocate_spark_remote_arena_with_system(tag, bytes, &sys)
            .expect("SparkBestEffort must start with normal pages on persistent EAGAIN");
        assert!(!arena.is_thp_backed());
        assert_eq!(arena.smaps_check().anon_huge_kib, 0);
        assert_eq!(arena.smaps_check().rss_kib, (bytes / 1024) as u64);
        assert_eq!(
            arena.admission().registration_estimate_bytes,
            registration_overhead_bytes_for_backing(bytes as u64, 0, 4096).unwrap()
        );
        drop(arena);
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
    }

    #[test]
    fn release_thp_mapping_preserves_recycled_address_allocated_during_unmap() {
        let _ledger = memory_ledger::test_guard();
        let addr = 0x7b00_2000_0000usize;
        let old_tag = Tag::new(memory_ledger::MemoryKind::Kv, "test/thp-old");
        let new_tag = Tag::new(memory_ledger::MemoryKind::Kv, "test/thp-recycled");
        let old_bytes = 2 << 20;
        let new_bytes = 4 << 20;
        let before = memory_ledger::current_bytes(Space::Pinned, -1);
        let audit = memory_ledger::AllocationAudit::begin();
        memory_ledger::record_tagged(Space::Pinned, -1, addr, old_bytes, old_tag);
        assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before + old_bytes);

        let rc = release_thp_mapping(addr, addr as *mut c_void, old_bytes, old_bytes, |_ptr, _len| {
            // Simulate another thread's `mmap` receiving the exact same address right after
            // `munmap` succeeds, before `ThpHostArena::drop` returns.
            memory_ledger::record_tagged(Space::Pinned, -1, addr, new_bytes, new_tag);
            0
        });
        assert_eq!(rc, 0);
        assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before + new_bytes);
        assert_eq!(memory_ledger::tag_of(addr), Some(new_tag));

        memory_ledger::record_released(addr);
        assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before);
        let history = audit.finish();
        let events = history.events.into_iter().filter(|e| match e {
            memory_ledger::AllocationEvent::Allocated(r)
            | memory_ledger::AllocationEvent::Freed(r)
            | memory_ledger::AllocationEvent::Enriched(r)
            | memory_ledger::AllocationEvent::UnobservedRelease(r) => r.address == addr,
        }).collect::<Vec<_>>();
        assert!(!events.iter().any(|e| matches!(e, memory_ledger::AllocationEvent::UnobservedRelease(_))));
        assert_eq!(events.len(), 4);
    }

    #[test]
    fn release_thp_mapping_restores_ledger_entry_when_munmap_fails() {
        let _ledger = memory_ledger::test_guard();
        let addr = 0x7b00_2040_0000usize;
        let tag = Tag::new(memory_ledger::MemoryKind::Kv, "test/thp-fail-unmap");
        let bytes = 2 << 20;
        let before = memory_ledger::current_bytes(Space::Pinned, -1);
        let audit = memory_ledger::AllocationAudit::begin();
        memory_ledger::record_tagged(Space::Pinned, -1, addr, bytes, tag);

        let rc = release_thp_mapping(addr, addr as *mut c_void, bytes, bytes, |_ptr, _len| -1);
        assert_eq!(rc, -1);
        assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before + bytes);
        assert_eq!(memory_ledger::tag_of(addr), Some(tag));

        // Succeeding retry retires cleanly.
        let rc = release_thp_mapping(addr, addr as *mut c_void, bytes, bytes, |_ptr, _len| 0);
        assert_eq!(rc, 0);
        assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before);
        let history = audit.finish();
        let freed_count = history.events.iter().filter(|e| {
            matches!(e, memory_ledger::AllocationEvent::Freed(r) if r.address == addr)
        }).count();
        assert_eq!(freed_count, 1);
    }
}
