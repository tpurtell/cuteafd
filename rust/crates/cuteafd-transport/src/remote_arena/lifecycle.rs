//! Two-phase Spark host arena lifecycle: `allocate` -> `commit` / `abort`, MR registration,
//! Engram read-only re-registration, and named owner accounting (RFC #425 R2 §2, §4b, B4, I4).

use crate::fabric::RdmaSelection;
use crate::remote_arena::error::RemoteArenaError;
use cuteafd_core::remote_arena::{
    decide_two_phase, registration_owner_tag, RemoteArenaAccounting, RemoteArenaDecision,
    RemoteArenaGrant, RemoteArenaOwner, RemoteArenaPhase1Outcome, RemoteArenaPhase1Report,
    RemoteArenaRefusal, OWNER_REMOTE_ARENA_REGISTRATION, REMOTE_ARENA_THP_BYTES,
};
use cuteafd_ffi::memory_ledger;
use cuteafd_ffi::remote_arena::{
    CuteafdRemoteArenaCaps, CuteafdRemoteArenaRegion, RemoteArenaAccess,
};
use cuteafd_ffi::thp_arena::{
    LinuxThpSystem, SmapsVmaCheck, ThpAdmissionReport, ThpHostArena, ThpSystem,
};
use cuteafd_ffi::NativeLibrary;
use std::ffi::c_void;
use std::sync::Arc;

/// Metadata returned when an arena's virtual range is registered as an RDMA MR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegisteredMr {
    pub region: u32,
    pub lkey: u32,
    pub rkey: u32,
    pub access: RemoteArenaAccess,
}

/// Abstract MR registrar for host arenas (real `NativeLibrary` or deterministic CPU mock).
pub trait ArenaRegistrar: Send + Sync {
    /// Registers `[ptr, ptr + bytes)` with `access` (and IOVA 0 when `iova_zero == true`).
    ///
    /// # Safety
    /// `[ptr, ptr + bytes)` must remain valid and mapped until [`Self::deregister`] succeeds.
    unsafe fn register_host(
        &self,
        ptr: *mut c_void,
        bytes: usize,
        access: RemoteArenaAccess,
        iova_zero: bool,
    ) -> Result<RegisteredMr, RemoteArenaError>;

    /// Deregisters a previously registered MR `region`.
    fn deregister(&self, region: u32) -> Result<(), RemoteArenaError>;
}

/// RAII owner of a native `cuteafd_remote_arena_open` context handle.
///
/// Retained behind `Arc` by QP sets, registrars, and copy/engram sessions so
/// `cuteafd_remote_arena_close` runs strictly after every dependent QP set and MR drops.
pub struct NativeArenaContext {
    library: Arc<NativeLibrary>,
    ctx: *mut c_void,
    caps: CuteafdRemoteArenaCaps,
    selection: RdmaSelection,
}

// SAFETY: `CuteafdRemoteArenaCtx` synchronizes its region table and active set counter internally
// in C++ (`regions_mu` + atomic `active_sets`), and `remote_arena_close` runs only on final drop.
unsafe impl Send for NativeArenaContext {}
unsafe impl Sync for NativeArenaContext {}

impl NativeArenaContext {
    /// Opens a live RemoteArena verbs context on `selection` (`device`, `port`, `gid_index`).
    pub fn open(
        library: Arc<NativeLibrary>,
        selection: RdmaSelection,
    ) -> Result<Arc<Self>, RemoteArenaError> {
        let (caps, ctx) = library
            .remote_arena_open(&selection.device, selection.port, selection.gid_index)
            .map_err(|e| RemoteArenaError::Backend(format!("remote_arena_open failed: {e:#}")))?;
        Ok(Arc::new(Self {
            library,
            ctx,
            caps,
            selection,
        }))
    }

    pub fn library(&self) -> &Arc<NativeLibrary> {
        &self.library
    }

    pub fn raw(&self) -> *mut c_void {
        self.ctx
    }

    pub fn caps(&self) -> CuteafdRemoteArenaCaps {
        self.caps
    }

    pub fn selection(&self) -> &RdmaSelection {
        &self.selection
    }
}

impl Drop for NativeArenaContext {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: all QP sets and MRs holding `Arc<NativeArenaContext>` have dropped first.
            if let Err(err) = unsafe { self.library.remote_arena_close(self.ctx) } {
                tracing::error!(%err, "failed to close NativeArenaContext on drop");
            }
            self.ctx = std::ptr::null_mut();
        }
    }
}

/// Production [`ArenaRegistrar`] bound to a live native RemoteArena context.
pub struct NativeArenaRegistrar {
    library: Arc<NativeLibrary>,
    ctx: *mut c_void,
    _ctx_guard: Option<Arc<NativeArenaContext>>,
}

// SAFETY: `NativeLibrary::remote_arena_{register_host,deregister}` synchronize region table
// access inside `CuteafdRemoteArenaCtx::regions_mu` in native C++.
unsafe impl Send for NativeArenaRegistrar {}
unsafe impl Sync for NativeArenaRegistrar {}

impl NativeArenaRegistrar {
    /// Wraps a live `cuteafd_remote_arena_open` context pointer.
    ///
    /// # Safety
    /// `ctx` must remain live for the entire lifetime of this registrar and all arenas registered
    /// through it.
    pub unsafe fn new(library: Arc<NativeLibrary>, ctx: *mut c_void) -> Self {
        Self {
            library,
            ctx,
            _ctx_guard: None,
        }
    }

    /// Safe constructor pinning an `Arc<NativeArenaContext>` for the lifetime of this registrar.
    pub fn from_context(ctx: Arc<NativeArenaContext>) -> Self {
        let library = Arc::clone(ctx.library());
        let raw = ctx.raw();
        Self {
            library,
            ctx: raw,
            _ctx_guard: Some(ctx),
        }
    }

    pub fn context(&self) -> Option<&Arc<NativeArenaContext>> {
        self._ctx_guard.as_ref()
    }
}

impl ArenaRegistrar for NativeArenaRegistrar {
    unsafe fn register_host(
        &self,
        ptr: *mut c_void,
        bytes: usize,
        access: RemoteArenaAccess,
        iova_zero: bool,
    ) -> Result<RegisteredMr, RemoteArenaError> {
        // SAFETY: caller upholds `[ptr, ptr + bytes)` lifetime and `self.ctx` liveness.
        let CuteafdRemoteArenaRegion { region, lkey, rkey } = unsafe {
            self.library
                .remote_arena_register_host(self.ctx, ptr, bytes, access, iova_zero)
                .map_err(|e| RemoteArenaError::Backend(format!("{e:#}")))?
        };
        Ok(RegisteredMr {
            region,
            lkey,
            rkey,
            access,
        })
    }

    fn deregister(&self, region: u32) -> Result<(), RemoteArenaError> {
        // SAFETY: `self.ctx` is live and caller guarantees DMA quiescence before deregister.
        unsafe {
            self.library
                .remote_arena_deregister(self.ctx, region)
                .map_err(|e| RemoteArenaError::DeregisterFailed {
                    detail: format!("{e:#}"),
                })
        }
    }
}

/// Initial responder MR flags for Phase 1 admission (RFC §1, §4b, B3).
pub const fn phase1_responder_access(owner: RemoteArenaOwner) -> RemoteArenaAccess {
    match owner {
        // KV arena: LOCAL_WRITE | REMOTE_READ | REMOTE_WRITE (RFC B3).
        RemoteArenaOwner::Kv => RemoteArenaAccess::KV_ARENA,
        // Engram arena starts with temporary fill MR (LOCAL_WRITE | REMOTE_WRITE), then
        // re-registers REMOTE_READ only after coordinator fill completes (RFC §1, §4b).
        RemoteArenaOwner::Engram => RemoteArenaAccess::ENGRAM_FILL,
    }
}

fn record_registration_ledger(arena_ptr: usize, registration_bytes: u64) -> Option<usize> {
    if arena_ptr == 0 || registration_bytes == 0 {
        return None;
    }
    let bytes = usize::try_from(registration_bytes).unwrap_or(usize::MAX);
    // `ThpHostArena` reserves the 2 MiB-aligned `arena_ptr` key in `memory_ledger`; using
    // `arena_ptr + 1` keeps the registration overhead entry distinct with zero address collision.
    let ledger_key = arena_ptr.saturating_add(1);
    let _owner_guard = memory_ledger::owner(OWNER_REMOTE_ARENA_REGISTRATION);
    memory_ledger::record_tagged(
        memory_ledger::Space::Pinned,
        -1,
        ledger_key,
        bytes,
        registration_owner_tag(),
    );
    Some(ledger_key)
}

fn release_registration_ledger(ledger_key: &mut Option<usize>) {
    if let Some(key) = ledger_key.take() {
        memory_ledger::record_released(key);
    }
}

/// Uncommitted Phase 1 arena holding a Spark RemoteArena 2 MiB THP backing
/// ([`cuteafd_ffi::thp_arena::ThpAllocationPolicy::SparkBestEffort`]) + registered responder MR.
///
/// Must transition to either [`Self::commit`] (all ranks succeeded) or [`Self::abort`]
/// (deregisters MR + `munmap`s + releases `memory_ledger`, zero leaks). Dropping a staged
/// arena without committing automatically executes the exact abort teardown.
pub struct StagedRemoteArena<R: ArenaRegistrar> {
    owner: RemoteArenaOwner,
    arena: Option<ThpHostArena>,
    mr: Option<RegisteredMr>,
    registrar: Arc<R>,
    registration_bytes: u64,
    registration_ledger_ptr: Option<usize>,
}

impl<R: ArenaRegistrar> StagedRemoteArena<R> {
    /// Phase 1 on a real Linux Spark host: allocate Spark RemoteArena 2 MiB THP backing (failing
    /// closed on THP `[never]`/misconfiguration, headroom, or `RLIMIT_MEMLOCK`, while using
    /// chunked best-effort `MADV_COLLAPSE` on fragmented UMA Sparks), verify `smaps` residency,
    /// record in `memory_ledger` (`Space::Pinned`), and register responder MR at IOVA 0.
    pub fn allocate(
        owner: RemoteArenaOwner,
        bytes: usize,
        registrar: Arc<R>,
    ) -> Result<Self, RemoteArenaRefusal> {
        Self::allocate_with_system(owner, bytes, &LinuxThpSystem, registrar)
    }

    /// Phase 1 with an injectable [`ThpSystem`] probe for deterministic CPU refusal testing.
    pub fn allocate_with_system(
        owner: RemoteArenaOwner,
        bytes: usize,
        sys: &dyn ThpSystem,
        registrar: Arc<R>,
    ) -> Result<Self, RemoteArenaRefusal> {
        let mut arena = {
            let _owner_guard = memory_ledger::owner(owner.owner_name());
            ThpHostArena::allocate_spark_remote_arena_with_system(owner.tag(), bytes, sys)
                .map_err(|e| e.to_refusal())?
        };
        let access = phase1_responder_access(owner);
        let registration_bytes = arena.admission().registration_estimate_bytes;

        // SAFETY: `arena` owns `[ptr, ptr+bytes)` and stays alive until `deregister` succeeds.
        // Serialized via `transition_mr_registration` so kernel `VmPin` and `UNREGISTERED_THP_BYTES`
        // transition atomically with zero transient double-counting window.
        let mr = match arena.transition_mr_registration(true, |ptr, len| unsafe {
            registrar.register_host(ptr, len, access, true)
        }) {
            Ok(mr) => mr,
            Err(err) => {
                // Dropping `arena` here immediately munmaps, clears unregistered THP bytes, and
                // retires the memory_ledger entry.
                drop(arena);
                return Err(RemoteArenaRefusal::RegistrationFailed {
                    detail: err.to_string(),
                });
            }
        };
        let registration_ledger_ptr =
            record_registration_ledger(arena.as_ptr() as usize, registration_bytes);

        Ok(Self {
            owner,
            arena: Some(arena),
            mr: Some(mr),
            registrar,
            registration_bytes,
            registration_ledger_ptr,
        })
    }

    /// Phase 1 over an already-populated strict 2 MiB THP arena (e.g. SparkNest host-pushed
    /// `PublishedRemoteEngramArena`), registering directly with `access` (`ENGRAM_SERVING`,
    /// `REMOTE_READ`-only, `iova_zero = true`) without allocating or registering a fill MR.
    ///
    /// On any validation or registration error, returns the untouched `ThpHostArena` alongside the
    /// refusal so the caller can restore `prepopulated_engram` for a clean retry.
    pub fn from_prepopulated_thp(
        owner: RemoteArenaOwner,
        mut arena: ThpHostArena,
        access: RemoteArenaAccess,
        registrar: Arc<R>,
    ) -> Result<Self, (RemoteArenaRefusal, ThpHostArena)> {
        let bytes = arena.len();
        if bytes == 0 || bytes % REMOTE_ARENA_THP_BYTES != 0 {
            return Err((RemoteArenaRefusal::InvalidSize { bytes }, arena));
        }
        if arena.is_mr_registered() {
            return Err((
                RemoteArenaRefusal::RegistrationFailed {
                    detail: "prepopulated THP arena is already MR-registered".into(),
                },
                arena,
            ));
        }
        let registration_bytes = arena.admission().registration_estimate_bytes;
        // SAFETY: `arena` owns `[ptr, ptr+bytes)` and stays alive until `deregister` succeeds.
        let mr = match arena.transition_mr_registration(true, |ptr, len| unsafe {
            registrar.register_host(ptr, len, access, true)
        }) {
            Ok(mr) => mr,
            Err(err) => {
                return Err((
                    RemoteArenaRefusal::RegistrationFailed {
                        detail: err.to_string(),
                    },
                    arena,
                ));
            }
        };
        let registration_ledger_ptr =
            record_registration_ledger(arena.as_ptr() as usize, registration_bytes);

        Ok(Self {
            owner,
            arena: Some(arena),
            mr: Some(mr),
            registrar,
            registration_bytes,
            registration_ledger_ptr,
        })
    }

    /// Builds the Phase 1 report to return to the coordinator.
    pub fn phase1_report(&self, rank: usize) -> RemoteArenaPhase1Report {
        let mr = self.mr.expect("staged arena holds live MR");
        RemoteArenaPhase1Report {
            rank,
            owner: self.owner,
            bytes: self.bytes(),
            outcome: RemoteArenaPhase1Outcome::Allocated {
                rkey: mr.rkey,
                registration_bytes: self.registration_bytes,
            },
        }
    }

    pub fn owner(&self) -> RemoteArenaOwner {
        self.owner
    }

    pub fn bytes(&self) -> usize {
        self.arena.as_ref().map_or(0, ThpHostArena::len)
    }

    pub fn ptr(&self) -> usize {
        self.arena
            .as_ref()
            .map_or(0, |a| a.as_ptr() as usize)
    }

    pub fn mr(&self) -> RegisteredMr {
        self.mr.expect("staged arena holds live MR")
    }

    pub fn is_mr_registered(&self) -> bool {
        self.arena
            .as_ref()
            .is_some_and(ThpHostArena::is_mr_registered)
    }

    pub fn registration_bytes(&self) -> u64 {
        self.registration_bytes
    }

    pub fn accounting(&self) -> RemoteArenaAccounting {
        RemoteArenaAccounting::for_arena(self.owner, self.bytes() as u64, self.registration_bytes)
    }

    pub fn smaps_check(&self) -> Option<SmapsVmaCheck> {
        self.arena.as_ref().map(ThpHostArena::smaps_check)
    }

    pub fn is_thp_backed(&self) -> bool {
        self.arena
            .as_ref()
            .is_some_and(ThpHostArena::is_thp_backed)
    }

    pub fn admission(&self) -> Option<ThpAdmissionReport> {
        self.arena.as_ref().map(ThpHostArena::admission)
    }

    /// Phase 2 commit: promotes this staged arena into a committed serving arena.
    pub fn commit(mut self) -> CommittedRemoteArena<R> {
        CommittedRemoteArena {
            owner: self.owner,
            arena: self.arena.take(),
            mr: self.mr.take(),
            registrar: Arc::clone(&self.registrar),
            registration_bytes: self.registration_bytes,
            registration_ledger_ptr: self.registration_ledger_ptr.take(),
        }
    }

    /// Phase 2 abort (RFC B4): deregisters the MR first, then `munmap`s the 2 MiB THP backing
    /// and retires its `memory_ledger` entry. Refuses to `munmap` if deregistration fails.
    pub fn abort(mut self) -> Result<(), RemoteArenaError> {
        self.teardown_inner()
    }

    /// Phase 2 abort preserving a pre-populated [`ThpHostArena`] (e.g. SparkNest host-pushed
    /// `PublishedRemoteEngramArena`): deregisters the MR atomically under `THP_ADMISSION_LOCK`
    /// (restoring `mr_registered = false` and `UNREGISTERED_THP_BYTES`), retires the
    /// `remote-arena/registration` ledger entry, and returns the live `ThpHostArena` untouched
    /// without unmapping it. Refuses to return or unmap if deregistration fails.
    pub fn abort_returning_arena(mut self) -> Result<Option<ThpHostArena>, RemoteArenaError> {
        if let Some(mr) = self.mr {
            let dereg = if let Some(arena) = self.arena.as_mut() {
                arena.transition_mr_registration(false, |_ptr, _len| {
                    self.registrar.deregister(mr.region)
                })
            } else {
                self.registrar.deregister(mr.region)
            };
            if let Err(err) = dereg {
                tracing::error!(
                    %err,
                    owner = self.owner.owner_name(),
                    "failed to deregister MR in StagedRemoteArena::abort_returning_arena; retaining backing for DMA safety"
                );
                if let Some(arena) = self.arena.take() {
                    std::mem::forget(arena);
                }
                self.mr = None;
                return Err(err);
            }
            self.mr = None;
            release_registration_ledger(&mut self.registration_ledger_ptr);
        }
        Ok(self.arena.take())
    }

    fn teardown_inner(&mut self) -> Result<(), RemoteArenaError> {
        if let Some(mr) = self.mr {
            self.registrar.deregister(mr.region)?;
            self.mr = None;
            release_registration_ledger(&mut self.registration_ledger_ptr);
        }
        // Only drop (`munmap` + `memory_ledger::record_released`) after MR deregistration succeeded.
        // `arena.mr_registered` remains true (bytes are already absent from `UNREGISTERED_THP_BYTES`),
        // avoiding a redundant lock+add right before drop's lock+subtract.
        self.arena.take();
        Ok(())
    }
}

impl<R: ArenaRegistrar> Drop for StagedRemoteArena<R> {
    fn drop(&mut self) {
        if self.mr.is_some() || self.arena.is_some() {
            if let Err(err) = self.teardown_inner() {
                tracing::error!(
                    %err,
                    owner = self.owner.owner_name(),
                    "failed to abort StagedRemoteArena on drop; backing retained to preserve DMA safety"
                );
                // Prevent `ThpHostArena::drop` from calling `munmap` while MR is still registered.
                if self.mr.is_some() {
                    if let Some(arena) = self.arena.take() {
                        std::mem::forget(arena);
                    }
                }
            }
        }
    }
}

/// Phase 2 committed Spark host arena.
pub struct CommittedRemoteArena<R: ArenaRegistrar> {
    owner: RemoteArenaOwner,
    arena: Option<ThpHostArena>,
    mr: Option<RegisteredMr>,
    registrar: Arc<R>,
    registration_bytes: u64,
    registration_ledger_ptr: Option<usize>,
}

impl<R: ArenaRegistrar> CommittedRemoteArena<R> {
    pub fn owner(&self) -> RemoteArenaOwner {
        self.owner
    }

    pub fn registration_bytes(&self) -> u64 {
        self.registration_bytes
    }

    pub fn bytes(&self) -> usize {
        self.arena.as_ref().map_or(0, ThpHostArena::len)
    }

    pub fn ptr(&self) -> usize {
        self.arena
            .as_ref()
            .map_or(0, |a| a.as_ptr() as usize)
    }

    pub fn mr(&self) -> Option<RegisteredMr> {
        self.mr
    }

    pub fn is_mr_registered(&self) -> bool {
        self.arena
            .as_ref()
            .is_some_and(ThpHostArena::is_mr_registered)
    }

    pub fn accounting(&self) -> RemoteArenaAccounting {
        RemoteArenaAccounting::for_arena(self.owner, self.bytes() as u64, self.registration_bytes)
    }

    pub fn smaps_check(&self) -> Option<SmapsVmaCheck> {
        self.arena.as_ref().map(ThpHostArena::smaps_check)
    }

    pub fn is_thp_backed(&self) -> bool {
        self.arena
            .as_ref()
            .is_some_and(ThpHostArena::is_thp_backed)
    }

    pub fn admission(&self) -> Option<ThpAdmissionReport> {
        self.arena.as_ref().map(ThpHostArena::admission)
    }

    pub fn as_slice(&self) -> &[u8] {
        self.arena.as_ref().map_or(&[], ThpHostArena::as_slice)
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.arena
            .as_mut()
            .map_or(&mut [], ThpHostArena::as_mut_slice)
    }

    /// RFC §1 & §4b: transitions a committed Engram arena from its temporary fill MR
    /// (`LOCAL_WRITE | REMOTE_WRITE`) to an immutable `REMOTE_READ`-only serving MR with a
    /// fresh `rkey`.
    pub fn transition_engram_to_serving(&mut self) -> Result<RegisteredMr, RemoteArenaError> {
        if self.owner != RemoteArenaOwner::Engram {
            return Err(RemoteArenaError::InvalidArgument(
                "read-only serving re-registration applies only to Engram arenas".into(),
            ));
        }
        let current = self.mr.ok_or_else(|| {
            RemoteArenaError::InvalidArgument("Engram arena has no active MR".into())
        })?;
        if current.access == RemoteArenaAccess::ENGRAM_SERVING {
            return Ok(current);
        }

        // Step 1: deregister temporary writable fill MR and transition to unregistered atomically
        // under `THP_ADMISSION_LOCK` so concurrent admission sees neither double-count nor gap.
        let arena = self.arena.as_mut().ok_or_else(|| {
            RemoteArenaError::InvalidArgument("Engram arena backing missing".into())
        })?;
        arena.transition_mr_registration(false, |_ptr, _len| {
            self.registrar.deregister(current.region)
        })?;
        self.mr = None;
        release_registration_ledger(&mut self.registration_ledger_ptr);

        // Step 2: re-register the exact same 2 MiB THP backing as REMOTE_READ only at IOVA 0,
        // clearing `UNREGISTERED_THP_BYTES` atomically upon registration success.
        // SAFETY: `arena` remains live and pinned until deregistered in `release`/`Drop`.
        let new_mr = arena.transition_mr_registration(true, |ptr, len| unsafe {
            self.registrar.register_host(
                ptr,
                len,
                RemoteArenaAccess::ENGRAM_SERVING,
                true,
            )
        })?;
        self.registration_ledger_ptr =
            record_registration_ledger(arena.as_ptr() as usize, self.registration_bytes);
        self.mr = Some(new_mr);
        Ok(new_mr)
    }

    /// Cleanly deregisters the MR and `munmap`s the 2 MiB THP backing (retiring `memory_ledger`).
    pub fn release(mut self) -> Result<(), RemoteArenaError> {
        self.teardown_inner()
    }

    /// Cleanly deregisters the MR and retires `remote-arena/registration` accounting WITHOUT
    /// unmapping the underlying [`ThpHostArena`], returning it with `mr_registered = false` so a
    /// pre-populated SparkNest-pushed arena can be restored and retried.
    pub fn release_returning_arena(mut self) -> Result<Option<ThpHostArena>, RemoteArenaError> {
        if let Some(mr) = self.mr {
            let dereg = if let Some(arena) = self.arena.as_mut() {
                arena.transition_mr_registration(false, |_ptr, _len| {
                    self.registrar.deregister(mr.region)
                })
            } else {
                self.registrar.deregister(mr.region)
            };
            if let Err(err) = dereg {
                tracing::error!(
                    %err,
                    owner = self.owner.owner_name(),
                    "failed to deregister MR in CommittedRemoteArena::release_returning_arena; retaining backing for DMA safety"
                );
                if let Some(arena) = self.arena.take() {
                    std::mem::forget(arena);
                }
                self.mr = None;
                return Err(err);
            }
            self.mr = None;
            release_registration_ledger(&mut self.registration_ledger_ptr);
        }
        Ok(self.arena.take())
    }

    fn teardown_inner(&mut self) -> Result<(), RemoteArenaError> {
        if let Some(mr) = self.mr {
            self.registrar.deregister(mr.region)?;
            self.mr = None;
            release_registration_ledger(&mut self.registration_ledger_ptr);
        }
        // When `self.mr` was live, `arena.mr_registered` is already true so dropping `arena`
        // skips touching `UNREGISTERED_THP_BYTES` (no redundant add+sub). When `self.mr` is
        // already `None` (e.g. after a failed re-registration), `arena.mr_registered` is false and
        // `ThpHostArena::drop` subtracts its unregistered reservation cleanly.
        self.arena.take();
        Ok(())
    }
}

impl<R: ArenaRegistrar> Drop for CommittedRemoteArena<R> {
    fn drop(&mut self) {
        if self.mr.is_some() || self.arena.is_some() {
            if let Err(err) = self.teardown_inner() {
                tracing::error!(
                    %err,
                    owner = self.owner.owner_name(),
                    "failed to release CommittedRemoteArena on drop; backing retained to preserve DMA safety"
                );
                if self.mr.is_some() {
                    if let Some(arena) = self.arena.take() {
                        std::mem::forget(arena);
                    }
                }
            }
        }
    }
}

/// Runs the two-phase coordinator decision across a cluster of per-rank staged arenas (RFC B4):
/// commits EVERY rank iff all ranks allocated cleanly, otherwise aborts EVERY allocated rank so
/// zero memory or MR leaks occur on partial refusal.
pub fn resolve_cluster_two_phase<R: ArenaRegistrar>(
    grant: RemoteArenaGrant,
    expected_ranks: usize,
    rank_outcomes: Vec<(usize, Result<StagedRemoteArena<R>, RemoteArenaRefusal>)>,
) -> Result<Vec<(usize, CommittedRemoteArena<R>)>, (RemoteArenaDecision, Vec<(usize, RemoteArenaError)>)> {
    let mut reports = Vec::with_capacity(rank_outcomes.len());
    let mut staged = Vec::with_capacity(rank_outcomes.len());

    for (rank, outcome) in rank_outcomes {
        match outcome {
            Ok(arena) => {
                reports.push(arena.phase1_report(rank));
                staged.push((rank, arena));
            }
            Err(reason) => {
                reports.push(RemoteArenaPhase1Report {
                    rank,
                    owner: grant.owner,
                    bytes: grant.bytes,
                    outcome: RemoteArenaPhase1Outcome::Refused { reason },
                });
            }
        }
    }

    let decision = decide_two_phase(grant, expected_ranks, &reports);
    match decision {
        RemoteArenaDecision::Commit => {
            let committed = staged
                .into_iter()
                .map(|(rank, arena)| (rank, arena.commit()))
                .collect();
            Ok(committed)
        }
        abort_decision @ RemoteArenaDecision::Abort { .. } => {
            let mut abort_errors = Vec::new();
            for (rank, arena) in staged {
                if let Err(err) = arena.abort() {
                    abort_errors.push((rank, err));
                }
            }
            Err((abort_decision, abort_errors))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::remote_arena::mock::{thp_lifecycle_test_guard, MockArenaRegistrar};
    use cuteafd_core::remote_arena::{
        registration_overhead_bytes, registration_overhead_bytes_for_backing,
        OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_KV,
    };
    use cuteafd_ffi::thp_arena::{
        in_flight_thp_reservation_bytes, unregistered_thp_bytes, CollapseOutcome, ThpArenaError,
    };
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    struct LifecycleThpSystem {
        enabled: String,
        meminfo: String,
        memlock: Option<u64>,
        uncollapsible_pmds: BTreeSet<usize>,
        arena_base: AtomicUsize,
        collapsed_pmds: Mutex<BTreeSet<usize>>,
    }

    impl LifecycleThpSystem {
        fn fragmented(uncollapsible_pmds: impl IntoIterator<Item = usize>) -> Self {
            Self {
                enabled: "always [madvise] never\n".into(),
                meminfo: "\
MemTotal:       196608000 kB\n\
MemFree:        100000000 kB\n\
MemAvailable:   120000000 kB\n\
Inactive(file):  30000000 kB\n\
CommitLimit:    200000000 kB\n\
Committed_AS:     1000000 kB\n"
                    .into(),
                memlock: None,
                uncollapsible_pmds: uncollapsible_pmds.into_iter().collect(),
                arena_base: AtomicUsize::new(0),
                collapsed_pmds: Mutex::new(BTreeSet::new()),
            }
        }
    }

    impl ThpSystem for LifecycleThpSystem {
        fn base_page_size(&self) -> Result<usize, ThpArenaError> {
            Ok(4096)
        }
        fn read_thp_enabled(&self) -> Result<String, ThpArenaError> {
            Ok(self.enabled.clone())
        }
        fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> {
            Ok(REMOTE_ARENA_THP_BYTES as u64)
        }
        fn read_meminfo(&self) -> Result<String, ThpArenaError> {
            Ok(self.meminfo.clone())
        }
        fn read_zoneinfo(&self) -> Result<String, ThpArenaError> {
            Ok("Node 0, zone Normal\n  pages free 20000000\n  low 2000\n  high 4000\n".into())
        }
        fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> {
            Ok(0)
        }
        fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> {
            Ok(self.memlock)
        }
        fn read_self_status(&self) -> Result<Option<String>, ThpArenaError> {
            Ok(Some("VmLck:\t       0 kB\nVmPin:\t       0 kB\n".into()))
        }
        fn read_self_smaps(&self) -> Result<String, ThpArenaError> {
            Ok(String::new())
        }
        fn read_self_smaps_for(&self, start: usize, bytes: usize) -> Result<String, ThpArenaError> {
            self.arena_base.store(start, Ordering::Release);
            let total_pmds = bytes / REMOTE_ARENA_THP_BYTES;
            let kib = (bytes / 1024) as u64;
            let huge_pmds = self
                .collapsed_pmds
                .lock()
                .unwrap()
                .iter()
                .filter(|&&idx| idx < total_pmds)
                .count() as u64;
            let anon_huge_kib = huge_pmds * (REMOTE_ARENA_THP_BYTES as u64 / 1024);
            Ok(format!(
                "{start:x}-{:x} rw-p 00000000 00:00 0\n\
Size:               {kib} kB\n\
KernelPageSize:        4 kB\n\
MMUPageSize:           4 kB\n\
Rss:                {kib} kB\n\
AnonHugePages:      {anon_huge_kib} kB\n\
VmFlags: rd wr mr mw me ac hg\n",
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
            let first_pmd = offset / REMOTE_ARENA_THP_BYTES;
            let pmd_count = bytes / REMOTE_ARENA_THP_BYTES;
            let mut collapsed = self.collapsed_pmds.lock().unwrap();
            for pmd in first_pmd..first_pmd + pmd_count {
                if self.uncollapsible_pmds.contains(&pmd) {
                    return Ok(CollapseOutcome::NoContiguousMemory);
                }
                collapsed.insert(pmd);
            }
            Ok(CollapseOutcome::Collapsed)
        }
    }

    #[test]
    fn staged_spark_arena_survives_fragmented_collapse_with_consistent_registration_and_teardown() {
        let _lifecycle = thp_lifecycle_test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);

        let bytes = 3 * REMOTE_ARENA_THP_BYTES; // 6 MiB = 3 PMDs
        let expected_reg_full =
            registration_overhead_bytes(bytes as u64, 4096, REMOTE_ARENA_THP_BYTES as u64).unwrap();
        assert_eq!(expected_reg_full, 4096);
        let expected_reg_engram = registration_overhead_bytes_for_backing(
            bytes as u64,
            (2 * REMOTE_ARENA_THP_BYTES) as u64,
            4096,
        )
        .unwrap();
        assert_eq!(expected_reg_engram, 73_728);
        let expected_reg_kv = registration_overhead_bytes_for_backing(
            bytes as u64,
            REMOTE_ARENA_THP_BYTES as u64,
            4096,
        )
        .unwrap();
        assert_eq!(expected_reg_kv, 143_360);
        let expected_reg_zero =
            registration_overhead_bytes_for_backing(bytes as u64, 0, 4096).unwrap();
        assert_eq!(expected_reg_zero, 208_896);
        let registrar = MockArenaRegistrar::new();

        let ledger_reg_bytes = || -> usize {
            memory_ledger::snapshot()
                .rows
                .iter()
                .filter(|r| {
                    r.key.space == memory_ledger::Space::Pinned
                        && r.key.tag == registration_owner_tag()
                })
                .map(|r| r.bytes)
                .sum()
        };

        // 0. 100% 2 MiB THP baseline matches `registration_overhead_bytes` (4,096 B).
        let full_sys = LifecycleThpSystem::fragmented([]);
        let staged_full = StagedRemoteArena::allocate_with_system(
            RemoteArenaOwner::Kv,
            bytes,
            &full_sys,
            Arc::clone(&registrar),
        )
        .expect("100% THP Spark StagedRemoteArena must succeed");
        assert!(staged_full.is_thp_backed());
        assert_eq!(staged_full.registration_bytes(), expected_reg_full);
        assert_eq!(ledger_reg_bytes(), expected_reg_full as usize);
        staged_full.abort().unwrap();
        assert_eq!(ledger_reg_bytes(), 0);
        assert_eq!(registrar.live_count(), 0);

        // 1. Engram CoordinatorRdmaWrite path (PMD 1 uncollapsible -> 4 MiB THP + 2 MiB base pages):
        //    must charge exact 73,728 B (NOT 4,096 B) in admission, phase1_report, accounting,
        //    and Spark `memory_ledger` (`remote-arena/registration`).
        let engram_sys = LifecycleThpSystem::fragmented([1]);
        let staged = StagedRemoteArena::allocate_with_system(
            RemoteArenaOwner::Engram,
            bytes,
            &engram_sys,
            Arc::clone(&registrar),
        )
        .expect("Spark StagedRemoteArena must succeed on fragmented PMD ENOMEM");
        assert!(staged.is_mr_registered());
        assert!(!staged.is_thp_backed());
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
        let smaps = staged.smaps_check().expect("smaps check present");
        assert!(!smaps.nohuge_flag);
        assert_eq!(smaps.rss_kib, (bytes / 1024) as u64);
        assert_eq!(smaps.anon_huge_kib, (2 * REMOTE_ARENA_THP_BYTES / 1024) as u64);
        assert_eq!(staged.registration_bytes(), expected_reg_engram);
        assert_eq!(
            staged.admission().unwrap().registration_estimate_bytes,
            expected_reg_engram
        );
        assert!(matches!(
            staged.phase1_report(0).outcome,
            RemoteArenaPhase1Outcome::Allocated {
                registration_bytes,
                ..
            } if registration_bytes == expected_reg_engram
        ));
        let ptr = staged.ptr();
        assert_eq!(memory_ledger::tag_of(ptr), Some(RemoteArenaOwner::Engram.tag()));
        assert_eq!(memory_ledger::tag_of(ptr + 1), Some(registration_owner_tag()));
        assert_eq!(ledger_reg_bytes(), expected_reg_engram as usize);

        let acc = staged.accounting();
        assert_eq!(acc.other_bytes(), 0);
        assert_eq!(acc.engram_bytes, bytes as u64);
        assert_eq!(acc.registration_bytes, expected_reg_engram);
        let names: Vec<&str> = acc.named_entries().into_iter().map(|(n, _, _)| n).collect();
        assert_eq!(
            names,
            vec![OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION]
        );

        let mut committed = staged.commit();
        assert!(!committed.is_thp_backed());
        let serving_mr = committed.transition_engram_to_serving().unwrap();
        assert_eq!(serving_mr.access, RemoteArenaAccess::ENGRAM_SERVING);
        assert_eq!(committed.registration_bytes(), expected_reg_engram);
        assert_eq!(ledger_reg_bytes(), expected_reg_engram as usize);
        committed.release().unwrap();
        assert_eq!(registrar.live_count(), 0);
        assert_eq!(memory_ledger::tag_of(ptr), None);
        assert_eq!(memory_ledger::tag_of(ptr + 1), None);
        assert_eq!(ledger_reg_bytes(), 0);
        assert_eq!(unregistered_thp_bytes(), 0);

        // 2. KV HostCache path (PMDs 0, 2 uncollapsible -> 2 MiB THP + 4 MiB base pages = 143,360 B)
        //    + clean abort.
        let kv_sys = LifecycleThpSystem::fragmented([0, 2]);
        let staged_kv = StagedRemoteArena::allocate_with_system(
            RemoteArenaOwner::Kv,
            bytes,
            &kv_sys,
            Arc::clone(&registrar),
        )
        .expect("Spark KV StagedRemoteArena must succeed on fragmented PMD ENOMEM");
        assert!(!staged_kv.is_thp_backed());
        assert_eq!(
            staged_kv.smaps_check().unwrap().anon_huge_kib,
            (REMOTE_ARENA_THP_BYTES / 1024) as u64
        );
        assert_eq!(staged_kv.registration_bytes(), expected_reg_kv);
        assert_eq!(ledger_reg_bytes(), expected_reg_kv as usize);
        let kv_names: Vec<&str> = staged_kv
            .accounting()
            .named_entries()
            .into_iter()
            .map(|(n, _, _)| n)
            .collect();
        assert_eq!(
            kv_names,
            vec![OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION]
        );
        let kv_ptr = staged_kv.ptr();
        staged_kv.abort().unwrap();
        assert_eq!(registrar.live_count(), 0);
        assert_eq!(memory_ledger::tag_of(kv_ptr), None);
        assert_eq!(memory_ledger::tag_of(kv_ptr + 1), None);
        assert_eq!(ledger_reg_bytes(), 0);
        assert_eq!(unregistered_thp_bytes(), 0);

        // 3. 0% THP (pure 4 KiB base pages -> 208,896 B) charges full base-page overhead.
        let zero_sys = LifecycleThpSystem::fragmented([0, 1, 2]);
        let staged_zero = StagedRemoteArena::allocate_with_system(
            RemoteArenaOwner::Kv,
            bytes,
            &zero_sys,
            Arc::clone(&registrar),
        )
        .expect("0% THP Spark KV StagedRemoteArena must succeed with ample RAM");
        assert!(!staged_zero.is_thp_backed());
        assert_eq!(staged_zero.smaps_check().unwrap().anon_huge_kib, 0);
        assert_eq!(staged_zero.registration_bytes(), expected_reg_zero);
        assert_eq!(ledger_reg_bytes(), expected_reg_zero as usize);
        staged_zero.abort().unwrap();
        assert_eq!(ledger_reg_bytes(), 0);
        assert_eq!(registrar.live_count(), 0);

        // 4. Prepopulated partially-THP SparkNest-pushed arena registers cleanly via
        //    `from_prepopulated_thp` with exact 73,728 B overhead and preserves backing on
        //    `abort_returning_arena`.
        let push_sys = LifecycleThpSystem::fragmented([1]);
        let pushed_thp = ThpHostArena::allocate_spark_remote_arena_with_system(
            RemoteArenaOwner::Engram.tag(),
            bytes,
            &push_sys,
        )
        .unwrap();
        assert!(!pushed_thp.is_thp_backed());
        assert_eq!(
            pushed_thp.admission().registration_estimate_bytes,
            expected_reg_engram
        );
        let staged_pushed = StagedRemoteArena::from_prepopulated_thp(
            RemoteArenaOwner::Engram,
            pushed_thp,
            RemoteArenaAccess::ENGRAM_SERVING,
            Arc::clone(&registrar),
        )
        .map_err(|(e, _)| e)
        .expect("from_prepopulated_thp must register partially-THP Spark arena");
        assert_eq!(staged_pushed.registration_bytes(), expected_reg_engram);
        assert_eq!(ledger_reg_bytes(), expected_reg_engram as usize);
        assert_eq!(unregistered_thp_bytes(), 0);
        let returned = staged_pushed
            .abort_returning_arena()
            .unwrap()
            .expect("abort_returning_arena must preserve prepopulated backing");
        assert!(!returned.is_mr_registered());
        assert_eq!(ledger_reg_bytes(), 0);
        assert_eq!(unregistered_thp_bytes(), bytes as u64);
        drop(returned);
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
    }

    #[test]
    fn staged_spark_arena_still_fails_closed_on_thp_disabled_memlock_and_headroom() {
        let _lifecycle = thp_lifecycle_test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
        let registrar = MockArenaRegistrar::new();
        let bytes = 2 * REMOTE_ARENA_THP_BYTES; // 4 MiB

        // 1. THP [never] -> ThpUnavailable, zero MRs, zero leaks.
        let mut disabled = LifecycleThpSystem::fragmented([]);
        disabled.enabled = "always madvise [never]\n".into();
        let err = StagedRemoteArena::allocate_with_system(
            RemoteArenaOwner::Engram,
            bytes,
            &disabled,
            Arc::clone(&registrar),
        )
        .err()
        .expect("THP [never] must still fail closed on Spark StagedRemoteArena");
        assert!(matches!(err, RemoteArenaRefusal::ThpUnavailable { .. }));
        assert_eq!(registrar.live_count(), 0);
        assert_eq!(unregistered_thp_bytes(), 0);

        // 2. Insufficient RLIMIT_MEMLOCK -> MemlockInsufficient, zero leaks.
        let mut low_memlock = LifecycleThpSystem::fragmented([]);
        low_memlock.memlock = Some(REMOTE_ARENA_THP_BYTES as u64);
        let err = StagedRemoteArena::allocate_with_system(
            RemoteArenaOwner::Kv,
            bytes,
            &low_memlock,
            Arc::clone(&registrar),
        )
        .err()
        .expect("insufficient RLIMIT_MEMLOCK must still fail closed");
        assert!(matches!(err, RemoteArenaRefusal::MemlockInsufficient { .. }));
        assert_eq!(registrar.live_count(), 0);
        assert_eq!(unregistered_thp_bytes(), 0);

        // 3. Insufficient MemAvailable -> InsufficientHeadroom, zero leaks.
        let mut low_mem = LifecycleThpSystem::fragmented([]);
        low_mem.meminfo = "\
MemTotal:       10000 kB\n\
MemFree:         1000 kB\n\
MemAvailable:    1000 kB\n\
Inactive(file):  1000 kB\n\
CommitLimit:    10000 kB\n\
Committed_AS:    1000 kB\n"
            .into();
        let err = StagedRemoteArena::allocate_with_system(
            RemoteArenaOwner::Engram,
            bytes,
            &low_mem,
            Arc::clone(&registrar),
        )
        .err()
        .expect("insufficient MemAvailable must still fail closed");
        assert!(matches!(err, RemoteArenaRefusal::InsufficientHeadroom { .. }));
        assert_eq!(registrar.live_count(), 0);
        assert_eq!(unregistered_thp_bytes(), 0);
        assert_eq!(in_flight_thp_reservation_bytes(), 0);
    }
}
