//! Bounded raw device-wide samples around actual native diagnostic operations.
//! No sample here proves physical ownership or an instantaneous peak: CUDA
//! can retain backing and unrelated/asynchronous work can affect the counter.
//! Enabled only by an explicit preweight diagnostic scope.
use super::Tag;
use crate::NativeLibrary;
use anyhow::{Context, Result, ensure};
use std::sync::{Mutex, MutexGuard};
use std::sync::atomic::{AtomicBool, Ordering};

const MAX_SPANS: usize = 4096;
static ACTIVE: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<Capture>> = Mutex::new(None);

#[derive(Debug, serde::Serialize)]
pub struct Sample {
    device: Option<i32>,
    raw_free_bytes: Option<u64>,
    raw_total_bytes: Option<u64>,
    error: Option<String>,
}
impl Sample {
    fn read(library: &NativeLibrary) -> Self {
        // Only the raw query: the logical/allocatable helpers can initialize
        // observer context. Phase boundaries separately record those views.
        let device = match library.cuda_get_device() {
            Ok(device) => device,
            Err(e) => return Self { device: None, raw_free_bytes: None, raw_total_bytes: None,
                error: Some(format!("{e:#}")) },
        };
        match library.cuda_physical_memory_info() {
            Ok((free,total)) => Self { device: Some(device), raw_free_bytes: Some(free as u64),
                raw_total_bytes: Some(total as u64), error: None },
            Err(e) => Self { device: Some(device), raw_free_bytes: None, raw_total_bytes: None,
                error: Some(format!("{e:#}")) },
        }
    }
}

#[derive(Debug, serde::Serialize)]
pub struct Interval {
    operation: &'static str,
    tag: Option<Tag>,
    requested_bytes: Option<usize>,
    address: Option<usize>,
    before: Sample,
    after: Sample,
    returned_success: bool,
}
impl Interval {
    fn sampled(&self) -> bool {
        self.returned_success && self.before.error.is_none() && self.after.error.is_none()
            && self.before.device.is_some() && self.before.device == self.after.device
            && self.before.raw_free_bytes.is_some() && self.after.raw_free_bytes.is_some()
            && self.before.raw_total_bytes.is_some() && self.before.raw_total_bytes == self.after.raw_total_bytes
    }
}

#[derive(Debug, serde::Serialize)]
pub struct Capture {
    scope: &'static str,
    // Even a fully sampled trace is not an isolation or ownership proof.
    physical_owner_attribution: bool,
    physical_transient_peak_bytes: Option<u64>,
    pub complete_samples: bool,
    skipped_intervals: usize,
    state_poisoned: bool,
    intervals: Vec<Interval>,
}
impl Capture {
    fn new(scope: &'static str) -> Self {
        Self { scope, physical_owner_attribution: false, physical_transient_peak_bytes: None,
            complete_samples: true, skipped_intervals: 0, state_poisoned: false, intervals: Vec::new() }
    }
    fn push(&mut self, interval: Interval) {
        self.complete_samples &= interval.sampled();
        self.intervals.push(interval);
    }
    fn skip(&mut self) {
        self.skipped_intervals = self.skipped_intervals.saturating_add(1);
        self.complete_samples = false;
    }
}

pub struct Scope { finished: bool }
impl Scope {
    pub fn begin(scope: &'static str) -> Result<Self> {
        let mut state = STATE.lock().map_err(|_| anyhow::anyhow!("physical observation state poisoned"))?;
        ensure!(state.is_none(), "another physical observation already active");
        *state = Some(Capture::new(scope));
        ACTIVE.store(true, Ordering::Release);
        Ok(Self { finished: false })
    }
    /// Number of recorded intervals before a separate drained phase sample.
    /// Not an allocation count, and truncation remains explicit in Capture.
    pub fn position(&self) -> Result<usize> {
        let state = STATE.lock().map_err(|_| anyhow::anyhow!("physical observation state poisoned"))?;
        Ok(state.as_ref().context("physical observation ended")?.intervals.len())
    }

    pub fn finish(mut self) -> Result<Capture> {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let mut capture = state.take().context("physical observation ended")?;
        capture.state_poisoned = STATE.is_poisoned();
        capture.complete_samples &= !capture.state_poisoned;
        ACTIVE.store(false, Ordering::Release);
        self.finished = true;
        Ok(capture)
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        if !self.finished {
            let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
            *state = None;
            ACTIVE.store(false, Ordering::Release);
        }
    }
}

pub fn active() -> bool { ACTIVE.load(Ordering::Acquire) }

/// Holds the trace lock across one *leaf* native operation and its ledger
/// update. Never wrap a caller that invokes another instrumented Rust method.
/// Other traced operations cannot interleave; untraced/asynchronous work may.
pub(crate) struct Span<'a> {
    state: MutexGuard<'static, Option<Capture>>,
    library: &'a NativeLibrary,
    operation: &'static str,
    tag: Option<Tag>,
    requested_bytes: Option<usize>,
    address: Option<usize>,
    before: Option<Sample>,
}
impl<'a> Span<'a> {
    pub(crate) fn begin(library: &'a NativeLibrary, operation: &'static str, tag: Option<Tag>,
        bytes: Option<usize>, address: Option<usize>) -> Option<Self> {
        if !active() { return None; }
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let capture = state.as_mut()?;
        if capture.intervals.len() >= MAX_SPANS {
            capture.skip();
            return None;
        }
        let before = Sample::read(library);
        Some(Self { state, library, operation, tag, requested_bytes: bytes, address, before: Some(before) })
    }
    fn record(&mut self, returned_success: bool) {
        if let Some(before) = self.before.take() {
            let after = Sample::read(self.library);
            if let Some(capture) = self.state.as_mut() {
                capture.push(Interval { operation: self.operation, tag: self.tag,
                    requested_bytes: self.requested_bytes, address: self.address, before, after, returned_success });
            }
        }
    }
    // Early returns record unsuccessful operations via Drop. Preserve native
    // outcome; a sampling failure is never a native operation failure.
    pub(crate) fn complete(mut self, address: Option<usize>) {
        if address.is_some() { self.address = address; }
        self.record(true);
    }
}
impl Drop for Span<'_> {
    fn drop(&mut self) { self.record(false); }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn qwen4_physical_intervals_do_not_promote_unknown_or_raw_peak() {
        let sample = |device, error| Sample { device, raw_free_bytes: None, raw_total_bytes: None, error };
        let mut capture = Capture::new("fixture");
        capture.push(Interval { operation: "device-alloc", tag: Some(Tag::workspace("fixture/owner")),
            requested_bytes: Some(6), address: Some(10), before: sample(Some(0),Some("unknown".into())),
            after: sample(Some(0),None), returned_success: true });
        capture.skip();
        assert!(!capture.complete_samples);
        assert!(!capture.physical_owner_attribution);
        assert!(capture.physical_transient_peak_bytes.is_none());
        assert_eq!(capture.skipped_intervals,1);
        let mut capture = Capture::new("ordered");
        let sample = |free| Sample { device: Some(0), raw_free_bytes: Some(free),
            raw_total_bytes: Some(100), error: None };
        for (operation,before,after) in [("device-alloc",90,80),("device-free",80,90)] {
            capture.push(Interval {operation,tag:Some(Tag::workspace("fixture/owner")),
                requested_bytes:Some(6),address:Some(10),before:sample(before),after:sample(after),returned_success:true});
        }
        assert!(capture.complete_samples);
        assert_eq!(capture.intervals[0].operation,"device-alloc");
        assert_eq!(capture.intervals[1].operation,"device-free");
        assert!(!capture.physical_owner_attribution && capture.physical_transient_peak_bytes.is_none());
    }
}
