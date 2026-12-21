//! Bounded raw device-wide samples around actual native diagnostic operations.
//! No sample here proves physical ownership or an instantaneous peak: CUDA
//! can retain backing and unrelated/asynchronous work can affect the counter.
//! Enabled only by an explicit startup diagnostic scope.
use super::Tag;
use crate::{CUTEAFD_STATUS_OK, CuteafdStatus, NativeLibrary};
use std::panic::Location;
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
// Direct raw query status: both native APIs are read-only and do not invoke
// the memory-failure callback. Never route sample errors through
// status_to_result, last_error, failure boundaries or capture_failure: those
// can consume an unrelated pending native failure token under the trace lock.
/// Borrow either the ordinary library or a detached owner's existing pinned
/// module. The caller retains the DSO for the entire interval. No Arc back to
/// NativeLibrary, device rebind, new context owner, or failure bookkeeping.
#[derive(Clone, Copy)]
enum Source<'a> {
    Library(&'a NativeLibrary),
    Detached(&'a libloading::Library),
}
fn raw_device(source: Source<'_>) -> Result<i32> {
    type Query = unsafe extern "C" fn(*mut i32) -> CuteafdStatus;
    let get: Query = match source {
        Source::Library(library) => library.cuteafd_cuda_get_device()?,
        // SAFETY: same native ABI; owned detached module outlives this call.
        Source::Detached(module) => *unsafe { module.get::<Query>(b"cuteafd_cuda_get_device")? },
    };
    let mut device = -1;
    // SAFETY: native symbol remains pinned by library; output is writable.
    let status = unsafe { get(&mut device) };
    ensure!(status == CUTEAFD_STATUS_OK, "raw device query status {status}");
    ensure!(device >= 0, "raw device query returned invalid ordinal");
    Ok(device)
}
fn raw_memory(source: Source<'_>) -> Result<(usize, usize)> {
    type Query = unsafe extern "C" fn(*mut usize, *mut usize) -> CuteafdStatus;
    let get: Query = match source {
        Source::Library(library) => library.cuteafd_cuda_memory_info()?,
        // SAFETY: raw ABI and the owner's pinned module are valid here.
        Source::Detached(module) => *unsafe { module.get::<Query>(b"cuteafd_cuda_memory_info")? },
    };
    let (mut free, mut total) = (0, 0);
    // SAFETY: native symbol is pinned; outputs are distinct writable locals.
    let status = unsafe { get(&mut free, &mut total) };
    ensure!(status == CUTEAFD_STATUS_OK, "raw memory query status {status}");
    ensure!(free <= total && total > 0, "invalid raw memory information");
    Ok((free, total))
}

impl Sample {
    #[cfg(test)]
    pub(super) fn read(library: &NativeLibrary) -> Self { Self::sample(Source::Library(library)) }
    #[cfg(test)]
    pub(super) fn read_detached(module: &libloading::Library) -> Self { Self::sample(Source::Detached(module)) }
    fn sample(source: Source<'_>) -> Self {
        // Only the raw query: the logical/allocatable helpers can initialize
        // observer context. Phase boundaries separately record those views.
        let device = match raw_device(source) {
            Ok(device) => device,
            Err(e) => return Self { device: None, raw_free_bytes: None, raw_total_bytes: None,
                error: Some(format!("{e:#}")) },
        };
        match raw_memory(source) {
            Ok((free,total)) => Self { device: Some(device), raw_free_bytes: Some(free as u64),
                raw_total_bytes: Some(total as u64), error: None },
            Err(e) => Self { device: Some(device), raw_free_bytes: None, raw_total_bytes: None,
                error: Some(format!("{e:#}")) },
        }
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
struct Callsite { file: &'static str, line: u32, column: u32 }
impl Callsite {
    fn at(site: &'static Location<'static>) -> Self {
        Self { file: site.file(), line: site.line(), column: site.column() }
    }
}

#[derive(Debug, serde::Serialize)]
pub struct Interval {
    operation: &'static str,
    // Control labels identify the actual callsite/constructor, never a new
    // physical allocation owner. Match destroy by its observed raw handle.
    control_owner: Option<&'static str>,
    callsite: Callsite,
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
    complete_samples: bool,
    skipped_intervals: usize,
    state_poisoned: bool,
    intervals: Vec<Interval>,
}
impl Capture {
    fn new(scope: &'static str) -> Self {
        Self { scope, physical_owner_attribution: false, physical_transient_peak_bytes: None,
            complete_samples: true, skipped_intervals: 0, state_poisoned: false, intervals: Vec::new() }
    }
    pub fn complete_samples(&self) -> bool { self.complete_samples }
    /// Preserve allocation/free and stream handle correlations without writing
    /// process addresses to logs. The same device can reuse a released address.
    pub fn into_log_records(self) -> impl Iterator<Item = serde_json::Value> {
        let mut handles = std::collections::BTreeMap::new();
        self.intervals.into_iter().map(move |interval| {
            let handle = interval.address.map(|address| {
                let next = handles.len();
                *handles.entry(address).or_insert(next)
            });
            let used_delta = if interval.sampled() {
                interval.before.raw_free_bytes.zip(interval.after.raw_free_bytes)
                    .map(|(before, after)| i128::from(before) - i128::from(after))
            } else {
                None
            };
            serde_json::json!({
                "operation": interval.operation, "handle": handle,
                "owner": interval.control_owner, "tag": interval.tag, "site": interval.callsite,
                "requested_bytes": interval.requested_bytes, "used_delta": used_delta,
                "before": interval.before, "after": interval.after, "success": interval.returned_success,
            })
        })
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
        // An active poisoned capture is recovered only for raw evidence.
        // finish marks it incomplete; a fresh scope refuses a poisoned lock.
        let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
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
    source: Source<'a>,
    operation: &'static str,
    control_owner: Option<&'static str>,
    callsite: Callsite,
    tag: Option<Tag>,
    requested_bytes: Option<usize>,
    address: Option<usize>,
    before: Option<Sample>,
}
impl<'a> Span<'a> {
    #[track_caller]
    pub(crate) fn begin(library: &'a NativeLibrary, operation: &'static str, tag: Option<Tag>,
        bytes: Option<usize>, address: Option<usize>) -> Option<Self> {
        Self::begin_at(library, operation, tag, bytes, address, None, Location::caller())
    }

    pub(crate) fn begin_at(library: &'a NativeLibrary, operation: &'static str, tag: Option<Tag>,
        bytes: Option<usize>, address: Option<usize>, control_owner: Option<&'static str>,
        site: &'static Location<'static>) -> Option<Self> {
        Self::start(Source::Library(library), operation, tag, bytes, address, control_owner, Callsite::at(site))
    }

    #[track_caller]
    pub(crate) fn begin_detached(module: &'a libloading::Library, operation: &'static str,
        tag: Option<Tag>, bytes: Option<usize>, address: Option<usize>) -> Option<Self> {
        Self::start(Source::Detached(module), operation, tag, bytes, address, None, Callsite::at(Location::caller()))
    }

    fn start(source: Source<'a>, operation: &'static str, tag: Option<Tag>, bytes: Option<usize>,
        address: Option<usize>, control_owner: Option<&'static str>, callsite: Callsite) -> Option<Self> {
        if !active() { return None; }
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let capture = state.as_mut()?;
        if capture.intervals.len() >= MAX_SPANS {
            capture.skip();
            return None;
        }
        let before = Sample::sample(source);
        Some(Self { state, source, operation, control_owner, callsite, tag, requested_bytes: bytes,
            address, before: Some(before) })
    }
    fn record(&mut self, returned_success: bool) {
        if let Some(before) = self.before.take() {
            let after = Sample::sample(self.source);
            if let Some(capture) = self.state.as_mut() {
                capture.push(Interval { operation: self.operation, control_owner: self.control_owner,
                    callsite: self.callsite, tag: self.tag,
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
        capture.push(Interval { operation: "device-alloc", control_owner: None, callsite: Callsite::at(Location::caller()), tag: Some(Tag::workspace("fixture/owner")),
            requested_bytes: Some(6), address: Some(10), before: sample(Some(0),Some("unknown".into())),
            after: sample(Some(0),None), returned_success: true });
        capture.skip();
        assert!(!capture.complete_samples);
        assert!(!capture.physical_owner_attribution);
        assert!(capture.physical_transient_peak_bytes.is_none());
        assert_eq!(capture.skipped_intervals,1);
        assert!(capture.into_log_records().next().unwrap()["used_delta"].is_null());
        let mut capture = Capture::new("ordered");
        let sample = |free| Sample { device: Some(0), raw_free_bytes: Some(free),
            raw_total_bytes: Some(100), error: None };
        for (operation,before,after) in [("device-alloc",90,80),("device-free",80,90)] {
            capture.push(Interval {operation,control_owner: None, callsite: Callsite::at(Location::caller()),tag:Some(Tag::workspace("fixture/owner")),
                requested_bytes:Some(6),address:Some(10),before:sample(before),after:sample(after),returned_success:true});
        }
        assert!(capture.complete_samples);
        assert_eq!(capture.intervals[0].operation,"device-alloc");
        assert_eq!(capture.intervals[1].operation,"device-free");
        assert!(!capture.physical_owner_attribution && capture.physical_transient_peak_bytes.is_none());
        let records: Vec<_> = capture.into_log_records().collect();
        assert_eq!(records[0]["used_delta"], 10);
        assert_eq!(records[1]["used_delta"], -10);
        assert_eq!(records[0]["handle"], 0);
        assert_eq!(records[0]["handle"], records[1]["handle"]);
        assert!(records.iter().all(|record| record.get("address").is_none()));
    }

    #[test]
    fn qwen4_vocabulary_invalid_arguments_never_open_native_intervals() -> Result<()> {
        // Scope and poison are process-global; isolate real wrapper behavior
        // in an exact child test rather than affecting unrelated CPU fixtures.
        const CHILD: &str = "CUTEAFD_TEST_QWEN4_PHYSICAL_SPAN_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "memory_ledger::physical_observation::tests::qwen4_vocabulary_invalid_arguments_never_open_native_intervals", "--nocapture"])
                .env(CHILD, "1").output()?;
            assert!(output.status.success(), "{:?}\n{}\n{}", output.status,
                String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"));
            return Ok(());
        }
        use crate::programs::{HeadMode, VOCABULARY_HEAD_WORKSPACE};
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 16 << 20)?;
        let mut workspace = library.alloc_device_buffer(VOCABULARY_HEAD_WORKSPACE,
            Tag::workspace("fixture/vocabulary-workspace"))?;
        let scope = Scope::begin("test-vocabulary")?;
        // SAFETY: the actual CPU DSO owns the requested workspace; the fixture
        // head never dereferences it, merely counts create calls and fails.
        unsafe {
            assert!(library.vocabulary_head(workspace.ptr, u32::MAX, 64, HeadMode::TensorLt).is_err());
            assert!(library.vocabulary_head(workspace.ptr, 2048, u32::MAX, HeadMode::TensorLt).is_err());
            assert!(library.vocabulary_head_rows(workspace.ptr, 2048, 64, u32::MAX, HeadMode::TensorLt).is_err());
        }
        assert_eq!(scope.position()?, 0, "validation failures must not open a native span");
        let calls = unsafe {
            library.lib.get::<unsafe extern "C" fn() -> i32>(b"fixture_vocabulary_create_calls")?
        };
        assert_eq!(unsafe { calls() }, 0);
        // A real entered native call, on the other hand, is captured even
        // when it returns an error.
        // SAFETY: test-only status control on the existing private CPU DSO.
        let fail_create = unsafe {
            library.lib.get::<unsafe extern "C" fn(i32)>(b"fixture_configure_vocabulary_create_status")?
        };
        unsafe { fail_create(-99); }
        assert!(unsafe { library.vocabulary_head_rows(workspace.ptr, 2048, 64, 4096, HeadMode::TensorLt) }.is_err());
        assert_eq!(unsafe { calls() }, 1);
        assert_eq!(scope.position()?, 1);
        let capture = scope.finish()?;
        assert!(!capture.complete_samples());
        assert_eq!(capture.intervals.len(), 1);
        assert!(!capture.intervals[0].returned_success);
        library.free_device_buffer(&mut workspace)?;

        // An already active poisoned trace is still captured as incomplete,
        // never certified. Starting a fresh capture then refuses the poison.
        let scope = Scope::begin("test-poison")?;
        let _ = std::panic::catch_unwind(|| {
            let _guard = STATE.lock().unwrap();
            panic!("intentional isolated trace poison");
        });
        assert_eq!(scope.position()?, 0);
        let capture = scope.finish()?;
        assert!(capture.state_poisoned);
        assert!(!capture.complete_samples());
        assert!(Scope::begin("must-refuse").is_err());
        Ok(())
    }


    #[test]
    fn qwen4_detached_pinned_drop_preserves_module_and_raw_interval_order() -> Result<()> {
        const CHILD: &str = "CUTEAFD_TEST_QWEN4_DETACHED_TRACE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "memory_ledger::physical_observation::tests::qwen4_detached_pinned_drop_preserves_module_and_raw_interval_order", "--nocapture"])
                .env(CHILD, "1").output()?;
            assert!(output.status.success(), "{:?}\n{}\n{}", output.status,
                String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"));
            return Ok(());
        }
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 16 << 20)?;
        let tag = Tag::staging("fixture/pinned-drop");
        // Same real native fixture, no diagnostic scope: no extra raw query
        // or ownership change on normal constructor/destructor paths.
        let queries = fixture.memory_queries(&library)?;
        let normal = library.pinned_bytes(64, tag)?;
        drop(normal);
        assert_eq!(fixture.memory_queries(&library)?, queries);

        let scope = Scope::begin("test-detached")?;
        let pinned = library.pinned_bytes(128, tag)?;
        let address = pinned.buffer().ptr as usize;
        let site = line!()+1;
        let stream = library.cuda_stream_create_named("fixture/copy-stream")?;
        // SAFETY: the fixture stream owns no work and remains live.
        unsafe { library.cuda_stream_destroy(stream)?; }
        drop(library);
        assert!(fixture.resident()?, "pinned backing retains its module after NativeLibrary drops");
        drop(pinned);
        assert!(!fixture.resident()?, "trace must not retain a detached module after free");
        let capture = scope.finish()?;
        assert!(capture.complete_samples());
        assert_eq!(capture.intervals.iter().map(|v| v.operation).collect::<Vec<_>>(),
            ["pinned-allocate","stream-create","stream-destroy","pinned-free"]);
        let created = &capture.intervals[1];
        assert_eq!(created.control_owner, Some("fixture/copy-stream"));
        assert_eq!(created.callsite.line, site);
        assert_eq!(created.callsite.file, file!());
        assert_eq!(created.address, capture.intervals[2].address);
        let alloc = &capture.intervals[0]; let free = &capture.intervals[3];
        assert_eq!(alloc.address,Some(address));
        assert_eq!(free.address,alloc.address);
        assert_eq!(free.requested_bytes,Some(128));
        assert_eq!(free.tag,Some(tag));
        assert!(free.returned_success);
        assert!(free.callsite.file.ends_with("cuteafd-ffi/src/lib.rs"));
        assert!(!capture.physical_owner_attribution && capture.physical_transient_peak_bytes.is_none());

        // A detached owner can encounter a raw probe failure when retired on
        // a different worker. Keep unknown values and native free outcome.
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 16 << 20)?;
        let pinned = library.pinned_bytes(128, tag)?;
        let scope = Scope::begin("test-detached-unknown")?;
        // SAFETY: CPU-only raw status fixture accepts these scalar values.
        unsafe {
            let configure = library.lib.get::<unsafe extern "C" fn(i32,i32)>(b"fixture_configure_raw_query_status")?;
            configure(0,-78);
        }
        drop(library);
        drop(pinned);
        assert!(!fixture.resident()?);
        let capture = scope.finish()?;
        assert!(!capture.complete_samples());
        assert_eq!(capture.intervals.len(),1);
        let free = &capture.intervals[0];
        assert_eq!(free.operation,"pinned-free");
        assert!(free.returned_success);
        assert_eq!(free.before.error.as_deref(),Some("raw memory query status -78"));
        assert_eq!(free.after.error.as_deref(),Some("raw memory query status -78"));
        assert!(free.before.raw_free_bytes.is_none() && free.after.raw_free_bytes.is_none());
        assert!(!capture.physical_owner_attribution && capture.physical_transient_peak_bytes.is_none());
        // Normal runtime did not leave a scope active.
        assert!(!active());
        Ok(())
    }

}
