//! Generation-bound atomic register-then-check [`LaunchGate`] (RFC #1290 R2 §1, `claude #4679 B2`).
//!
//! Every operation touching a sidecar's elastic virtual arena `sidecar_va[id]` — including:
//! 1. `Waking` H2D weight upload chunks,
//! 2. `reinit_persistent_state()` + KV/conv/SWA buffer zeroing, AND
//! 3. Steady-state sidecar inference —
//! MUST acquire a [`LaunchGuard`] via [`LaunchGate::try_enter`] using strict atomic
//! **register-first, then check `(phase, generation)`** (`SeqCst`) ordering, holding the guard
//! until the CUDA launch or H2D memcpy has been enqueued onto the sidecar stream.
//!
//! To evict or reclaim a sidecar (from `Waking` OR `Resident`), the primary scheduler thread calls
//! [`LaunchGate::close_and_drain`], which atomically closes the gate and waits with a bounded
//! timeout for `active == 0` (**never fencing or unmapping while `active > 0`**). On timeout,
//! the gate transitions permanently to [`GatePhase::Faulted`], returning an error so the caller
//! unmaps NOTHING and permanently quarantines the sidecar's slabs.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;

/// Which lifecycle operation is requesting access to `sidecar_va`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaunchKind {
    /// H2D weight upload chunks and `reinit_persistent_state()` during `Waking`.
    Waking,
    /// Steady-state sidecar compute/decode/prefill launches during `Resident`.
    Inference,
}

/// Atomic phase packed into the low 3 bits of `LaunchGate::state`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
pub enum GatePhase {
    Closed = 0,
    Waking = 1,
    Resident = 2,
    Closing = 3,
    Faulted = 4,
}

impl GatePhase {
    fn from_bits(bits: u64) -> Self {
        match bits & 0x7 {
            0 => Self::Closed,
            1 => Self::Waking,
            2 => Self::Resident,
            3 => Self::Closing,
            _ => Self::Faulted,
        }
    }
}

const PHASE_MASK: u64 = 0x7;
const GEN_SHIFT: u32 = 3;

#[inline]
const fn pack(gen: u64, phase: GatePhase) -> u64 {
    (gen << GEN_SHIFT) | (phase as u64)
}

#[inline]
fn unpack(word: u64) -> (u64, GatePhase) {
    (word >> GEN_SHIFT, GatePhase::from_bits(word & PHASE_MASK))
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LaunchGateRejected {
    #[error("launch gate rejected {kind:?} for gen {expected_gen}: current phase={phase:?} gen={current_gen}")]
    StateMismatch {
        kind: LaunchKind,
        expected_gen: u64,
        current_gen: u64,
        phase: GatePhase,
    },
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LaunchGateError {
    #[error("invalid launch gate transition from phase={phase:?} gen={current_gen} (active={active})")]
    InvalidTransition {
        phase: GatePhase,
        current_gen: u64,
        active: usize,
    },
    #[error("launch gate drain timed out with {active} active launch guard(s) at gen={generation}; sidecar faulted with 0 unmaps")]
    DrainTimeout { active: usize, generation: u64 },
    #[error("launch gate is permanently faulted at gen={generation}")]
    Faulted { generation: u64 },
}

/// Active launch guard keeping `sidecar_va` safe from unmap until CUDA enqueue completes.
#[derive(Debug)]
pub struct LaunchGuard {
    gate: Arc<LaunchGate>,
    generation: u64,
    kind: LaunchKind,
}

impl LaunchGuard {
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn kind(&self) -> LaunchKind {
        self.kind
    }
}

impl Drop for LaunchGuard {
    fn drop(&mut self) {
        self.gate.release_slot();
    }
}

/// Per-sidecar generation-bound launch gate.
#[derive(Debug)]
pub struct LaunchGate {
    state: AtomicU64,
    active: AtomicUsize,
    drain_mu: Mutex<()>,
    drain_cv: Condvar,
}

impl Default for LaunchGate {
    fn default() -> Self {
        Self::new()
    }
}

impl LaunchGate {
    pub fn new() -> Self {
        Self {
            state: AtomicU64::new(pack(0, GatePhase::Closed)),
            active: AtomicUsize::new(0),
            drain_mu: Mutex::new(()),
            drain_cv: Condvar::new(),
        }
    }

    pub fn phase(&self) -> GatePhase {
        unpack(self.state.load(Ordering::SeqCst)).1
    }

    pub fn generation(&self) -> u64 {
        unpack(self.state.load(Ordering::SeqCst)).0
    }

    pub fn active_count(&self) -> usize {
        self.active.load(Ordering::SeqCst)
    }

    /// Open gate for `Waking` H2D upload chunks and `reinit_persistent_state()` at `gen`.
    /// Requires the gate to currently be `Closed`.
    ///
    /// Note: rejected stale-generation `try_enter` probes on a `Closed` gate briefly bump
    /// `active` before decrementing without ever issuing a `LaunchGuard`, so `phase == Closed`
    /// plus an atomic CAS is sufficient and safe.
    pub fn open_for_waking(&self, gen: u64) -> Result<(), LaunchGateError> {
        let cur = self.state.load(Ordering::SeqCst);
        let (cur_gen, phase) = unpack(cur);
        if phase == GatePhase::Faulted {
            return Err(LaunchGateError::Faulted {
                generation: cur_gen,
            });
        }
        if phase != GatePhase::Closed {
            return Err(LaunchGateError::InvalidTransition {
                phase,
                current_gen: cur_gen,
                active: self.active.load(Ordering::SeqCst),
            });
        }
        self.state
            .compare_exchange(
                cur,
                pack(gen, GatePhase::Waking),
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .map(|_| ())
            .map_err(|observed| {
                let (g, p) = unpack(observed);
                if p == GatePhase::Faulted {
                    LaunchGateError::Faulted { generation: g }
                } else {
                    LaunchGateError::InvalidTransition {
                        phase: p,
                        current_gen: g,
                        active: self.active.load(Ordering::SeqCst),
                    }
                }
            })
    }

    /// Promote a `Waking` gate at `gen` to `Resident` (enabling steady-state inference and
    /// closing out late `Waking` H2D chunks).
    pub fn promote_to_resident(&self, gen: u64) -> Result<(), LaunchGateError> {
        let expected = pack(gen, GatePhase::Waking);
        self.state
            .compare_exchange(
                expected,
                pack(gen, GatePhase::Resident),
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .map(|_| ())
            .map_err(|observed| {
                let (g, p) = unpack(observed);
                if p == GatePhase::Faulted {
                    LaunchGateError::Faulted { generation: g }
                } else {
                    LaunchGateError::InvalidTransition {
                        phase: p,
                        current_gen: g,
                        active: self.active.load(Ordering::SeqCst),
                    }
                }
            })
    }

    /// Acquire a generation-bound launch guard using strict **register-first, then check**
    /// `SeqCst` atomic ordering.
    pub fn try_enter(
        self: &Arc<Self>,
        expected_gen: u64,
        kind: LaunchKind,
    ) -> Result<LaunchGuard, LaunchGateRejected> {
        // 1. REGISTER FIRST (SeqCst).
        self.active.fetch_add(1, Ordering::SeqCst);
        // 2. CHECK SECOND (SeqCst).
        let (current_gen, phase) = unpack(self.state.load(Ordering::SeqCst));
        let allowed = current_gen == expected_gen
            && match kind {
                LaunchKind::Waking => phase == GatePhase::Waking,
                LaunchKind::Inference => phase == GatePhase::Resident,
            };
        if allowed {
            return Ok(LaunchGuard {
                gate: Arc::clone(self),
                generation: expected_gen,
                kind,
            });
        }
        // Rejected: release registration immediately and wake any draining waiter.
        self.release_slot();
        Err(LaunchGateRejected::StateMismatch {
            kind,
            expected_gen,
            current_gen,
            phase,
        })
    }

    /// Close the gate and wait with a bounded `timeout` for every active launch guard to drop
    /// (`active == 0`), bumping generation on success.
    ///
    /// NEVER returns `Ok` while `active > 0`. On timeout, permanently transitions the gate to
    /// [`GatePhase::Faulted`] so the caller unmaps NOTHING and quarantines the sidecar's slabs.
    pub fn close_and_drain(&self, timeout: Duration) -> Result<u64, LaunchGateError> {
        // 1. CLOSE FIRST (SeqCst CAS to Closing).
        let gen = loop {
            let cur = self.state.load(Ordering::SeqCst);
            let (cur_gen, phase) = unpack(cur);
            match phase {
                GatePhase::Faulted => {
                    return Err(LaunchGateError::Faulted {
                        generation: cur_gen,
                    });
                }
                GatePhase::Closed => {
                    // Already closed: still enforce active == 0 and bump generation for every eviction.
                    let active = self.active.load(Ordering::SeqCst);
                    if active == 0 {
                        let next_gen = cur_gen.wrapping_add(1);
                        if self
                            .state
                            .compare_exchange(
                                cur,
                                pack(next_gen, GatePhase::Closed),
                                Ordering::SeqCst,
                                Ordering::SeqCst,
                            )
                            .is_ok()
                        {
                            return Ok(next_gen);
                        }
                        continue;
                    }
                    // Rare transitional race where a rejected try_enter hasn't decremented yet.
                    if self
                        .state
                        .compare_exchange(
                            cur,
                            pack(cur_gen, GatePhase::Closing),
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        )
                        .is_ok()
                    {
                        break cur_gen;
                    }
                }
                GatePhase::Waking | GatePhase::Resident | GatePhase::Closing => {
                    if self
                        .state
                        .compare_exchange(
                            cur,
                            pack(cur_gen, GatePhase::Closing),
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        )
                        .is_ok()
                    {
                        break cur_gen;
                    }
                }
            }
        };

        // 2. CHECK SECOND + BOUNDED WAIT until active == 0.
        let deadline = Instant::now() + timeout;
        let mut guard = self.drain_mu.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let (obs_gen, obs_phase) = unpack(self.state.load(Ordering::SeqCst));
            match obs_phase {
                GatePhase::Faulted => {
                    return Err(LaunchGateError::Faulted {
                        generation: obs_gen,
                    });
                }
                GatePhase::Closed if obs_gen > gen => {
                    // Another closer already completed this drain.
                    return Ok(obs_gen);
                }
                GatePhase::Closing if obs_gen == gen => {}
                phase => {
                    return Err(LaunchGateError::InvalidTransition {
                        phase,
                        current_gen: obs_gen,
                        active: self.active.load(Ordering::SeqCst),
                    });
                }
            }
            let active = self.active.load(Ordering::SeqCst);
            if active == 0 {
                let next_gen = gen.wrapping_add(1);
                return self
                    .state
                    .compare_exchange(
                        pack(gen, GatePhase::Closing),
                        pack(next_gen, GatePhase::Closed),
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    )
                    .map(|_| {
                        self.drain_cv.notify_all();
                        next_gen
                    })
                    .or_else(|observed| match unpack(observed) {
                        // Another closer already completed this drain.
                        (g, GatePhase::Closed) if g > gen => Ok(g),
                        (g, GatePhase::Faulted) => Err(LaunchGateError::Faulted { generation: g }),
                        (g, phase) => Err(LaunchGateError::InvalidTransition {
                            phase,
                            current_gen: g,
                            active: self.active.load(Ordering::SeqCst),
                        }),
                    });
            }
            let now = Instant::now();
            if now >= deadline {
                // Bounded timeout exceeded while launches are still active: fault permanently!
                // Note: `guard` already holds `self.drain_mu`; update state atomically and notify
                // directly without re-entering `mark_faulted()` (which acquires `drain_mu`).
                self.fault_state_atomic();
                self.drain_cv.notify_all();
                return Err(LaunchGateError::DrainTimeout {
                    active,
                    generation: gen,
                });
            }
            let remaining = deadline.saturating_duration_since(now);
            let (g, _) = self
                .drain_cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
        }
    }

    fn fault_state_atomic(&self) {
        let mut cur = self.state.load(Ordering::SeqCst);
        loop {
            let (gen, phase) = unpack(cur);
            if phase == GatePhase::Faulted {
                break;
            }
            match self.state.compare_exchange_weak(
                cur,
                pack(gen, GatePhase::Faulted),
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
    }

    /// Permanently fault the gate (e.g. after a bounded stream fence timeout or unjoined thread).
    pub fn mark_faulted(&self) {
        self.fault_state_atomic();
        let _guard = self.drain_mu.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_cv.notify_all();
    }

    fn release_slot(&self) {
        let prev = self.active.fetch_sub(1, Ordering::SeqCst);
        debug_assert!(prev > 0, "LaunchGate active underflow");
        if prev == 1 && self.phase() == GatePhase::Closing {
            // Synchronize on drain_mu so waiter cannot miss notification between its
            // active.load() and drain_cv.wait_timeout().
            let _guard = self.drain_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.drain_cv.notify_all();
        }
    }
}
