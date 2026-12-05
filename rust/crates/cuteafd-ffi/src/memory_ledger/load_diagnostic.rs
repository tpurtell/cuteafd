//! Explicit startup-only load diagnostic. Bounds are taken from the exact
//! planner and live pre-weight budgets, not a second admission path.
use super::{Space, current_bytes};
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
}

#[derive(Debug, serde::Serialize)]
pub struct OperationEvent {
    pub id: u64,
    pub owner: &'static str,
    pub begin: bool,
    pub active: usize,
}

#[derive(Debug, serde::Serialize)]
pub struct Operations {
    /// Whole load succeeded and every operation guard joined before capture.
    pub complete: bool,
    pub load_succeeded: bool,
    pub started_count: u64,
    pub completed_count: usize,
    pub open_count: usize,
    pub open_operations: BTreeMap<u64, &'static str>,
    pub peak: usize,
    /// Plan-derived bound, never a measured allocation.
    pub untracked_host_envelope_bytes: u64,
    pub events: Vec<OperationEvent>,
}

impl State {
    fn into_operations(self, load_succeeded: bool) -> Operations {
        let completed_count = self.events.iter().filter(|event| !event.begin).count();
        let open_count = self.operations.len();
        Operations {
            complete: load_succeeded && open_count == 0 && self.next_operation == completed_count as u64,
            load_succeeded, started_count: self.next_operation, completed_count, open_count,
            open_operations: self.operations, peak: self.peak_operations,
            untracked_host_envelope_bytes: self.untracked_host_envelope, events: self.events,
        }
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
            next_operation: 0, operations: BTreeMap::new(), peak_operations: 0, events: Vec::new() });
        ACTIVE.store(true, Ordering::Release);
        Ok(Self { generation, finished: false })
    }
    pub fn finish(mut self, load_succeeded: bool) -> Result<Operations> {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(state.as_ref().is_some_and(|s| s.generation == self.generation),
            "load diagnostic capture is not active");
        let captured = state.take().context("load diagnostic not active")?;
        ACTIVE.store(false, Ordering::Release);
        self.finished = true;
        // Open operations and load failure are diagnostic evidence, not a
        // reason to discard the captured begin/end history.
        Ok(captured.into_operations(load_succeeded))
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

fn check_request(current: u64, initial: u64, bytes: u64, bound: u64, free: u64, reserve: u64) -> Result<()> {
    let used = current.checked_sub(initial).context("diagnostic baseline owner released")?;
    ensure!(used.checked_add(bytes).is_some_and(|n| n <= bound),
        "allocation exceeds exact load diagnostic owner budget");
    ensure!(free.checked_sub(reserve).is_some_and(|n| bytes <= n),
        "allocation would cross live load diagnostic reserve");
    Ok(())
}

pub(crate) fn device_request(device: i32, bytes: usize, free: impl FnOnce() -> Result<u64>) -> Result<RequestGuard> {
    if !active() { return Ok(RequestGuard { _guard: None }); }
    let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.as_ref().context("load diagnostic ended during allocation")?;
    ensure!(device == s.bounds.device, "load diagnostic allocation on unexpected device");
    check_request(current_bytes(Space::Device, device) as u64, s.initial_device,
        bytes as u64, s.bounds.device_bytes, free()?, s.bounds.device_reserve)?;
    Ok(RequestGuard { _guard: Some(guard) })
}

/// Actual pinned/registered/source backing share one physical host domain.
pub fn host_request(bytes: usize) -> Result<RequestGuard> {
    if !active() { return Ok(RequestGuard { _guard: None }); }
    let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.as_ref().context("load diagnostic ended during allocation")?;
    let charged = host_live()?.checked_add(s.untracked_host_envelope).context("diagnostic host bound overflow")?;
    check_request(charged, s.initial_host, bytes as u64, s.bounds.host_bytes,
        crate::host_memory()?.1, s.bounds.host_reserve)?;
    Ok(RequestGuard { _guard: Some(guard) })
}

/// Reserve the shared constructor's host-only worker/cache envelope for the
/// scope's remaining lifetime. This is a limit, never owner measurement.
pub fn reserve_untracked_host_envelope(bytes: usize) -> Result<()> {
    if !active() { return Ok(()); }
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.as_mut().context("load diagnostic ended during host reservation")?;
    let charged = host_live()?.checked_add(s.untracked_host_envelope).context("diagnostic host bound overflow")?;
    check_request(charged, s.initial_host, bytes as u64, s.bounds.host_bytes,
        crate::host_memory()?.1, s.bounds.host_reserve)?;
    s.untracked_host_envelope = s.untracked_host_envelope.checked_add(bytes as u64).context("diagnostic host bound overflow")?;
    Ok(())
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
        assert!(check_request(12, 10, 4, 6, 9, 5).is_ok());
        assert!(check_request(12, 10, 5, 6, 10, 5).is_err());
        assert!(check_request(12, 10, 4, 6, 8, 5).is_err());
        assert!(check_request(9, 10, 1, 6, 9, 5).is_err());
    }
}
