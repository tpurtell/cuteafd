//! Explicit startup-only load diagnostic. Bounds are taken from the exact
//! planner and live pre-weight budgets, not a second admission path.
use super::{Space, Tag, current_bytes};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static ACTIVE: AtomicBool = AtomicBool::new(false);
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);
static STATE: Mutex<Option<State>> = Mutex::new(None);

pub struct Bounds {
    pub device: i32,
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub device_reserve: u64,
    pub host_reserve: u64,
}

struct State {
    generation: u64,
    bounds: Bounds,
    initial_device: u64,
    initial_host: u64,
    untracked_host_envelope: u64,
    next_operation: u64,
    operations: BTreeMap<u64, &'static str>,
    peak_operations: usize,
    events: Vec<OperationEvent>,
    last_boundary: Option<&'static str>,
    denied_requests: Vec<DeniedRequest>,
}

#[derive(Debug, serde::Serialize)]
pub struct OperationEvent {
    pub id: u64,
    pub owner: &'static str,
    pub begin: bool,
    pub active: usize,
}

/// Absence from the allocation ledger is not absence of a request: record
/// refused guard requests in the active capture, including unavailable probes.
/// Unknown probe values stay absent; they are never substituted with zero.
#[derive(Debug, serde::Serialize)]
pub struct DeniedRequest {
    pub owner: Tag,
    pub space: &'static str,
    pub device: Option<i32>,
    pub phase: &'static str,
    pub last_boundary: Option<&'static str>,
    pub requested_bytes: u64,
    pub current_bytes: Option<u64>,
    pub initial_bytes: u64,
    pub used_bytes: Option<u64>,
    pub bound_bytes: u64,
    pub live_free_bytes: Option<u64>,
    pub reserve_bytes: u64,
    pub reason: &'static str,
    pub detail: Option<String>,
}

#[derive(Debug, serde::Serialize)]
pub struct Operations {
    /// Whole load succeeded and every operation guard joined before capture.
    pub complete: bool,
    pub load_succeeded: bool,
    /// Poisoned state cannot qualify a capture even if the caller recovered.
    pub state_poisoned: bool,
    pub started_count: u64,
    pub completed_count: usize,
    pub open_count: usize,
    pub open_operations: BTreeMap<u64, &'static str>,
    pub peak: usize,
    /// Plan-derived bound, never a measured allocation.
    pub untracked_host_envelope_bytes: u64,
    pub events: Vec<OperationEvent>,
    pub denied_requests: Vec<DeniedRequest>,
}

impl State {
    fn into_operations(self, load_succeeded: bool) -> Operations {
        let completed_count = self.events.iter().filter(|event| !event.begin).count();
        let open_count = self.operations.len();
        Operations {
            complete: load_succeeded && open_count == 0 && self.next_operation == completed_count as u64
                && self.denied_requests.is_empty(),
            load_succeeded, state_poisoned: false, started_count: self.next_operation, completed_count, open_count,
            open_operations: self.operations, peak: self.peak_operations,
            untracked_host_envelope_bytes: self.untracked_host_envelope, events: self.events,
            denied_requests: self.denied_requests,
        }
    }

    fn deny(&mut self, owner: Tag, space: Space, device: Option<i32>,
        bytes: u64, current: Option<u64>, free: Option<u64>,
        reason: &'static str, detail: Option<String>) {
        let (initial, bound, reserve) = if space == Space::Device {
            (self.initial_device, self.bounds.device_bytes, self.bounds.device_reserve)
        } else {
            (self.initial_host, self.bounds.host_bytes, self.bounds.host_reserve)
        };
        self.denied_requests.push(DeniedRequest {
            owner, space: space.label(), device, phase: "load", last_boundary: self.last_boundary,
            requested_bytes: bytes, current_bytes: current, initial_bytes: initial,
            used_bytes: current.and_then(|n| n.checked_sub(initial)), bound_bytes: bound,
            live_free_bytes: free, reserve_bytes: reserve, reason, detail,
        });
    }

    fn check(&mut self, owner: Tag, space: Space, device: i32, current: u64,
        bytes: u64, free: u64) -> Result<()> {
        let (initial, bound, reserve) = if space == Space::Device {
            (self.initial_device, self.bounds.device_bytes, self.bounds.device_reserve)
        } else {
            (self.initial_host, self.bounds.host_bytes, self.bounds.host_reserve)
        };
        let used = current.checked_sub(initial);
        let reason = if used.is_none() {
            Some("diagnostic baseline owner released")
        } else if !used.and_then(|n| n.checked_add(bytes)).is_some_and(|n| n <= bound) {
            Some("allocation exceeds exact load diagnostic owner budget")
        } else if !free.checked_sub(reserve).is_some_and(|n| bytes <= n) {
            Some("allocation would cross live load diagnostic reserve")
        } else { None };
        if let Some(reason) = reason {
            self.deny(owner, space, Some(device), bytes, Some(current), Some(free), reason, None);
            anyhow::bail!("{reason}: {} {} device={device} request={bytes} used={used:?} bound={bound} free={free} reserve={reserve}",
                owner.owner, space.label());
        }
        Ok(())
    }

    fn probe_device(&mut self, owner: Tag, bytes: u64, device: impl FnOnce() -> Result<i32>,
        current: impl FnOnce(i32) -> u64, free: impl FnOnce() -> Result<u64>) -> Result<()> {
        let space = Space::Device;
        let device = device().map_err(|e| {
            self.deny(owner, space, None, bytes, None, None, "diagnostic device probe failed",
                Some(format!("{e:#}")));
            e
        })?;
        if device != self.bounds.device {
            self.deny(owner, space, Some(device), bytes, None, None,
                "load diagnostic allocation on unexpected device", None);
            anyhow::bail!("load diagnostic allocation on unexpected device: {device}");
        }
        let current = current(device);
        let free = free().map_err(|e| {
            self.deny(owner, space, Some(device), bytes, Some(current), None,
                "diagnostic device free probe failed", Some(format!("{e:#}")));
            e
        })?;
        self.check(owner, space, device, current, bytes, free)
    }

    fn probe_host(&mut self, owner: Tag, space: Space, bytes: u64,
        live: impl FnOnce() -> Result<u64>, free: impl FnOnce() -> Result<u64>) -> Result<()> {
        let current = live().and_then(|n| n.checked_add(self.untracked_host_envelope)
            .context("diagnostic host bound overflow")).map_err(|e| {
            self.deny(owner, space, Some(-1), bytes, None, None,
                "diagnostic host ledger probe failed", Some(format!("{e:#}")));
            e
        })?;
        let free = free().map_err(|e| {
            self.deny(owner, space, Some(-1), bytes, Some(current), None,
                "diagnostic host free probe failed", Some(format!("{e:#}")));
            e
        })?;
        self.check(owner, space, -1, current, bytes, free)
    }

    fn reserve_host_envelope(&mut self, owner: Tag, bytes: u64,
        live: impl FnOnce() -> Result<u64>, free: impl FnOnce() -> Result<u64>) -> Result<()> {
        self.probe_host(owner, Space::Host, bytes, live, free)?;
        // The exact checked request above includes the existing envelope and
        // live host ledger. This sum cannot overflow after that check.
        self.untracked_host_envelope = self.untracked_host_envelope.checked_add(bytes)
            .context("checked diagnostic envelope invariant")?;
        Ok(())
    }

}

fn host_live() -> Result<u64> {
    (current_bytes(Space::Pinned, -1) as u64)
        .checked_add(current_bytes(Space::Host, -1) as u64).context("diagnostic host ledger overflow")
}

/// Scope intentionally cannot be cloned. Every actual allocation request uses
/// this same process-wide bound, including loader worker threads.
pub struct Scope { generation: u64, finished: bool }
impl Scope {
    pub fn begin(bounds: Bounds) -> Result<Self> {
        ensure!(bounds.device_bytes > 0 && bounds.host_bytes > 0, "empty diagnostic budget");
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(state.is_none(), "another load diagnostic is active");
        let generation = NEXT_GENERATION.fetch_update(Ordering::Relaxed, Ordering::Relaxed,
            |value| value.checked_add(1)).map_err(|_| anyhow::anyhow!("load diagnostic generation exhausted"))?;
        let initial_device = current_bytes(Space::Device, bounds.device) as u64;
        let initial_host = host_live()?;
        *state = Some(State { generation, bounds, initial_device, initial_host, untracked_host_envelope: 0,
            next_operation: 0, operations: BTreeMap::new(), peak_operations: 0, events: Vec::new(),
            last_boundary: None, denied_requests: Vec::new() });
        ACTIVE.store(true, Ordering::Release);
        Ok(Self { generation, finished: false })
    }
    pub fn boundary(&self, name: &'static str) -> Result<()> {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let s = state.as_mut().filter(|s| s.generation == self.generation)
            .context("load diagnostic capture is not active")?;
        s.last_boundary = Some(name);
        Ok(())
    }
    pub fn finish(mut self, load_succeeded: bool) -> Result<Operations> {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(state.as_ref().is_some_and(|s| s.generation == self.generation),
            "load diagnostic capture is not active");
        let captured = state.take().context("load diagnostic not active")?;
        let capture_unpoisoned = !STATE.is_poisoned();
        ACTIVE.store(false, Ordering::Release);
        self.finished = true;
        // Open operations and load failure are diagnostic evidence, not a
        // reason to discard the captured begin/end history.
        let mut result = captured.into_operations(load_succeeded);
        result.state_poisoned = !capture_unpoisoned;
        result.complete &= capture_unpoisoned;
        Ok(result)
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        if !self.finished {
            let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
            if state.as_ref().is_some_and(|s| s.generation == self.generation) {
                *state = None;
                ACTIVE.store(false, Ordering::Release);
            }
        }
    }
}

pub fn active() -> bool { ACTIVE.load(Ordering::Acquire) }

/// Holds the diagnostic allocation serialization lock through allocation and
/// ledger registration. Outside the explicit diagnostic this is a no-op.
pub struct RequestGuard { _guard: Option<MutexGuard<'static, Option<State>>> }

pub(crate) fn device_request(bytes: usize, owner: Tag, device: impl FnOnce() -> Result<i32>,
    free: impl FnOnce() -> Result<u64>) -> Result<RequestGuard> {
    if !active() { return Ok(RequestGuard { _guard: None }); }
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.as_mut().context("load diagnostic ended during allocation")?;
    s.probe_device(owner, bytes as u64, device, |d| current_bytes(Space::Device, d) as u64, free)?;
    Ok(RequestGuard { _guard: Some(guard) })
}

/// Actual pinned/registered/source backing share one physical host domain.
pub fn host_request(bytes: usize, owner: Tag, space: Space) -> Result<RequestGuard> {
    if !active() { return Ok(RequestGuard { _guard: None }); }
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.as_mut().context("load diagnostic ended during allocation")?;
    s.probe_host(owner, space, bytes as u64, host_live, || Ok(crate::host_memory()?.1))?;
    Ok(RequestGuard { _guard: Some(guard) })
}

/// Reserve the shared constructor's host-only worker/cache envelope for the
/// scope's remaining lifetime. This is a limit, never owner measurement.
pub fn reserve_untracked_host_envelope(bytes: usize, owner: Tag) -> Result<()> {
    if !active() { return Ok(()); }
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.as_mut().context("load diagnostic ended during host reservation")?;
    s.reserve_host_envelope(owner, bytes as u64, host_live, || Ok(crate::host_memory()?.1))
}

/// Start a real whole source operation. No instrumentation is active during
/// ordinary model loading. Drop records the end even on failure; the caller
/// never publishes successful evidence from a failed load.
pub struct Operation { identity: Option<(u64, u64)> }
pub fn operation(owner: &'static str) -> Operation {
    if !active() { return Operation { identity: None }; }
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.as_mut() else { return Operation { identity: None }; };
    let id = s.next_operation;
    s.next_operation += 1;
    s.operations.insert(id, owner);
    let active = s.operations.len();
    s.peak_operations = s.peak_operations.max(active);
    s.events.push(OperationEvent { id, owner, begin: true, active });
    Operation { identity: Some((s.generation, id)) }
}
impl Drop for Operation {
    fn drop(&mut self) {
        let Some((generation, id)) = self.identity else { return; };
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        // A late unfinished guard must never mutate a later diagnostic.
        if let Some(s) = guard.as_mut().filter(|s| s.generation == generation) {
            if let Some(owner) = s.operations.remove(&id) {
                s.events.push(OperationEvent { id, owner, begin: false, active: s.operations.len() });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn qwen4_full_loader_preserves_partial_operation_history() {
        let capture = |open: bool, success: bool| {
            let mut operations = BTreeMap::new();
            if open { operations.insert(1, "expert-push-group"); }
            let mut events = vec![
                OperationEvent { id: 0, owner: "core-push-group", begin: true, active: 1 },
                OperationEvent { id: 0, owner: "core-push-group", begin: false, active: 0 },
                OperationEvent { id: 1, owner: "expert-push-group", begin: true, active: 1 },
            ];
            if !open {
                events.push(OperationEvent { id: 1, owner: "expert-push-group", begin: false, active: 0 });
            }
            State {
                generation: 1, bounds: Bounds { device: 0, device_bytes: 1,
                    host_bytes: 1, device_reserve: 0, host_reserve: 0 },
                initial_device: 0, initial_host: 0, untracked_host_envelope: 2,
                next_operation: 2, operations, peak_operations: 1, events,
                last_boundary: None, denied_requests: Vec::new(),
            }.into_operations(success)
        };
        let open = capture(true, true);
        assert!(!open.complete);
        assert_eq!((open.started_count, open.completed_count, open.open_count), (2, 1, 1));
        assert_eq!(open.open_operations.get(&1), Some(&"expert-push-group"));
        assert_eq!(open.events.len(), 3);
        assert_eq!(open.peak, 1);
        assert_eq!(open.untracked_host_envelope_bytes, 2);
        let failed = capture(false, false);
        assert!(!failed.complete && !failed.load_succeeded);
        assert_eq!((failed.started_count, failed.completed_count, failed.open_count), (2, 2, 0));
        assert_eq!(failed.events.len(), 4);
        let complete = capture(false, true);
        assert!(complete.complete && complete.load_succeeded);
        assert_eq!(complete.events.len(), 4);
    }

    #[test]
    fn qwen4_full_loader_bounded_request_refuses_owner_overflow_and_live_reserve() {
        let mut state = State {
            generation: 1, bounds: Bounds { device: 0, device_bytes: 6,
                host_bytes: 6, device_reserve: 5, host_reserve: 5 },
            initial_device: 10, initial_host: 10, untracked_host_envelope: 0,
            next_operation: 0, operations: BTreeMap::new(), peak_operations: 0, events: Vec::new(),
            last_boundary: Some("ple-mapped"), denied_requests: Vec::new(),
        };
        let owner = Tag::workspace("qwen4moe/slot/scratch");
        assert!(state.check(owner, Space::Device, 0, 12, 4, 9).is_ok());
        assert!(state.check(owner, Space::Device, 0, 12, 5, 10).is_err());
        assert!(state.check(owner, Space::Device, 0, 12, 4, 8).is_err());
        assert!(state.check(owner, Space::Device, 0, 9, 1, 9).is_err());
        // Even if a caller swallowed the allocation error, no typed complete
        // observation is possible. Refusals survive scope capture.
        let capture = state.into_operations(true);
        assert!(!capture.complete);
        assert_eq!(capture.denied_requests.len(), 3);
        let denied = &capture.denied_requests[0];
        assert_eq!(denied.owner, owner);
        assert_eq!((denied.phase, denied.last_boundary, denied.space, denied.device),
            ("load", Some("ple-mapped"), "device", Some(0)));
        assert_eq!((denied.requested_bytes, denied.used_bytes, denied.bound_bytes, denied.live_free_bytes,
            denied.reserve_bytes), (5, Some(2), 6, Some(10), 5));
        assert_eq!(denied.reason, "allocation exceeds exact load diagnostic owner budget");
        assert_eq!(capture.denied_requests[1].reason, "allocation would cross live load diagnostic reserve");
        assert_eq!(capture.denied_requests[2].used_bytes, None);
    }

    #[test]
    fn qwen4_full_loader_early_guard_errors_retain_unknown_probe_fields() {
        let mut state = State {
            generation: 1, bounds: Bounds { device: 0, device_bytes: 6,
                host_bytes: 6, device_reserve: 5, host_reserve: 5 },
            initial_device: 10, initial_host: 10, untracked_host_envelope: 2,
            next_operation: 0, operations: BTreeMap::new(), peak_operations: 0, events: Vec::new(),
            last_boundary: Some("dense-complete"), denied_requests: Vec::new(),
        };
        let device_owner = Tag::workspace("qwen4moe/slot/scratch");
        let host_owner = Tag::staging("mapped-table/host-envelope");
        // Actual failing probe cannot be mistaken for zero. Unexpected device
        // is rejected before probing either its ledger or driver free bytes.
        assert!(state.probe_device(device_owner, 1, || anyhow::bail!("device unavailable"),
            |_| panic!("must not probe"), || panic!("must not probe")).is_err());
        assert!(state.probe_device(device_owner, 1, || Ok(1),
            |_| panic!("must not probe"), || panic!("must not probe")).is_err());
        assert!(state.probe_device(device_owner, 1, || Ok(0), |_| 12,
            || anyhow::bail!("device free unavailable")).is_err());
        assert!(state.probe_host(host_owner, Space::Pinned, 1, || anyhow::bail!("ledger unavailable"),
            || panic!("must not probe")).is_err());
        assert!(state.reserve_host_envelope(host_owner, 1, || Ok(u64::MAX),
            || panic!("must not probe")).is_err());
        assert!(state.reserve_host_envelope(host_owner, 1, || Ok(10),
            || anyhow::bail!("host free unavailable")).is_err());
        assert_eq!(state.untracked_host_envelope, 2);
        let result = state.into_operations(true);
        assert!(!result.complete);
        let d = &result.denied_requests;
        assert_eq!(d.len(), 6);
        assert_eq!((d[0].device,d[0].current_bytes,d[0].live_free_bytes),(None,None,None));
        assert_eq!(d[0].detail.as_deref(),Some("device unavailable"));
        assert_eq!((d[1].device,d[1].current_bytes,d[1].live_free_bytes),(Some(1),None,None));
        assert_eq!((d[2].current_bytes,d[2].used_bytes,d[2].live_free_bytes),(Some(12),Some(2),None));
        assert_eq!((d[3].owner,d[3].space,d[3].device),(host_owner,"pinned",Some(-1)));
        assert_eq!(d[4].reason,"diagnostic host ledger probe failed");
        assert_eq!((d[5].current_bytes,d[5].used_bytes,d[5].live_free_bytes),(Some(12),Some(2),None));
        assert!(d.iter().all(|x| x.last_boundary == Some("dense-complete") && x.phase == "load"));
    }

}
