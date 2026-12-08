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

/// Uncommitted Phase 1 arena holding a strict 2 MiB THP backing + registered responder MR.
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
    /// Phase 1 on a real Linux Spark host: allocate strict 2 MiB THP, verify smaps, record in
    /// `memory_ledger` (`Space::Pinned`), and register responder MR at IOVA 0.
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
            ThpHostArena::allocate_with_system(owner.tag(), bytes, sys)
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
