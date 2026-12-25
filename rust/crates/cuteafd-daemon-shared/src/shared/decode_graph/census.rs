//! Opt-in diagnostics; the live control file is read only at idle boundaries.
use std::sync::{atomic::{AtomicU8, Ordering}, OnceLock};

static ENABLED: OnceLock<bool> = OnceLock::new();
static STARTUP_EAGER: OnceLock<bool> = OnceLock::new();
static EAGER: AtomicU8 = AtomicU8::new(0);

pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var_os("CUTEAFD_GRAPH_CENSUS").is_some_and(|v| v == "1"))
}

thread_local! {
    static STARTUP_STEP: std::cell::Cell<Option<(&'static str, i32)>> = const { std::cell::Cell::new(None) };
}

/// Bracket startup captures on the engine thread. Sample both devices even for
/// rank-local graphs so peer-side growth and gaps between uploads stay visible.
pub fn startup_step<T>(library: &cuteafd_ffi::NativeLibrary, site: &'static str, devices: i32,
    capture: impl FnOnce() -> T) -> T {
    // The device scope also bounds peer upload accounting with diagnostics off.
    struct Restore(Option<(&'static str, i32)>);
    impl Drop for Restore {
        fn drop(&mut self) { STARTUP_STEP.set(self.0); }
    }
    let _restore = Restore(STARTUP_STEP.replace(Some((site, devices))));
    if !enabled() { return capture(); }
    super::device::startup_sample(library, site, devices, "begin", std::ptr::null_mut());
    let result = capture();
    super::device::startup_sample(library, site, devices, "end", std::ptr::null_mut());
    result
}

/// Only a two-device startup step identifies the peer unambiguously.
pub(super) fn startup_peer(owner: i32) -> Option<i32> {
    match (STARTUP_STEP.get(), owner) {
        (Some((_, 2)), 0 | 1) => Some(1 - owner),
        _ => None,
    }
}

/// Pre-exec samples have no handle. In the ordered engine-thread log, each
/// before_capture closes the previous group even if recorded or uploaded
/// is missing. Pair a recorded source with an upload only within its group.
pub(super) fn startup_phase(library: &cuteafd_ffi::NativeLibrary, phase: &'static str, exec: *mut std::ffi::c_void) {
    if !enabled() { return }
    if let Some((site, devices)) = STARTUP_STEP.get() {
        super::device::startup_sample(library, site, devices, phase, exec);
    }
}

/// Capture identity is emitted only when explicitly collecting a census. A null
/// lane means the bank has no logical lane. Instance addresses are diagnostic
/// hints, not lifetime ids: join the nearest preceding native capture_ref for
/// this exec in the same ordered process stderr stream, never on exec alone.
pub fn capture_key<K: std::fmt::Debug>(family: &str, bank: &str, instance: usize,
    rank: i32, lane: Option<usize>, key: &K, exec: *mut std::ffi::c_void) {
    if !enabled() { return }
    tracing::info!(target: "cuteafd::graph_capture", family, bank, instance, rank, ?lane,
        key = ?key, exec = ?exec, "graph census capture key");
}

/// Shared adapters know a physical CUDA device, not a logical rank.
pub fn capture_device_key<K: std::fmt::Debug>(family: &str, bank: &str, instance: usize,
    device: i32, lane: Option<usize>, key: &K, exec: *mut std::ffi::c_void) {
    if !enabled() { return }
    tracing::info!(target: "cuteafd::graph_capture", family, bank, instance, device, ?lane,
        key = ?key, exec = ?exec, "graph census capture key");
}

fn bank_id(bank: &str) -> Option<u8> {
    Some(match bank { "baseline" => 0, "sparse" => 1, "index" => 2,
        "layer_row" => 3, "head" => 4, "dspark" => 5, "window" => 6, _ => return None })
}

pub fn idle() {
    if !enabled() { return }
    let Some(path) = std::env::var_os("CUTEAFD_GRAPH_CENSUS_CONTROL") else { return };
    match std::fs::read_to_string(path).ok().and_then(|s| bank_id(s.trim())) {
        Some(bank) => {
            if EAGER.swap(bank, Ordering::Relaxed) != bank {
                tracing::info!(target: "cuteafd::graph_capture", bank, "graph census idle arm switch");
            }
        }
        None => tracing::error!(target: "cuteafd::graph_capture", "invalid graph census control; retaining arm"),
    }
}

fn startup_eager(bank: &str, value: Option<&str>) -> bool {
    bank == "layer_row" && value == Some("layer_row")
}

pub fn eager(bank: &str) -> bool {
    // WIP launchers admit this startup-only arm without enabling census timing.
    let forced = bank == "layer_row" && *STARTUP_EAGER.get_or_init(|| {
        startup_eager("layer_row", std::env::var("CUTEAFD_GRAPH_EAGER").ok().as_deref())
    });
    forced || (enabled() && bank_id(bank).is_some_and(|id| id != 0 && id == EAGER.load(Ordering::Relaxed)))
}

pub fn arm() -> u8 { EAGER.load(Ordering::Relaxed) }

/// # Safety
/// Inputs and captured storage remain live through queued work on this stream.
/// Returns `true` when a cached graph executable was actually launched.
pub unsafe fn dispatch(library: &cuteafd_ffi::NativeLibrary,
    stream: *mut std::ffi::c_void, bank: &std::ffi::CStr, rows: usize,
    graph: Option<*mut std::ffi::c_void>, eager_call: impl FnOnce() -> anyhow::Result<()>) -> anyhow::Result<bool> {
    let replay = graph.is_some() && !eager(bank.to_str().expect("static census bank"));
    let call = || {
        if replay {
            // SAFETY: caller pins the executable and stream through queued use.
            unsafe { library.cuda_graph_launch(graph.unwrap(), stream) }
        } else { eager_call() }
    };
    if enabled() {
        // SAFETY: caller owns this stream and the closure preserves its device.
        unsafe { library.cuda_graph_census_call(stream, bank, rows, replay, arm(), call)?; }
    } else { call()?; }
    Ok(replay)
}

/// Count-only coverage: no device events, synchronization or census timing.
/// Families record one dispatch per logical segment, including eager bypasses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Launch { Replay, Eager, CaptureLaunch }

#[derive(Debug, Clone, Copy, Default)]
struct Counts { replay: u64, eager: u64, capture_launch: u64 }

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct WidthKey {
    mode: &'static str,
    phase: &'static str,
    requests: usize,
    step_rows: usize,
    rank: usize,
    lane: usize,
    rows: usize,
    segment: &'static str,
    reason: &'static str,
}

#[derive(Default)]
struct CoverageState {
    active: bool,
    step: Option<(&'static str, usize, usize)>,
    counts: std::collections::BTreeMap<WidthKey, Counts>,
    steps: u64,
}

pub struct LaunchCoverage {
    enabled: bool,
    state: std::cell::RefCell<CoverageState>,
}

pub struct CoverageSession<'a>(&'a LaunchCoverage);
pub struct CoverageStep<'a> {
    census: &'a LaunchCoverage,
    previous: Option<(&'static str, usize, usize)>,
}

impl LaunchCoverage {
    pub fn new() -> Self {
        Self::with_enabled(std::env::var_os("CUTEAFD_DIAG_GRAPH_COVERAGE").is_some_and(|v| v == "1"))
    }

    fn with_enabled(enabled: bool) -> Self {
        Self { enabled, state: std::cell::RefCell::new(CoverageState::default()) }
    }

    pub fn enabled(&self) -> bool { self.enabled }

    /// Startup/check-routes activity is excluded, and unwind flushes partial counts.
    pub fn session(&self) -> CoverageSession<'_> {
        if self.enabled {
            *self.state.borrow_mut() = CoverageState { active: true, ..CoverageState::default() };
        }
        CoverageSession(self)
    }

    pub fn step(&self, phase: &'static str, requests: usize, rows: usize) -> CoverageStep<'_> {
        let previous = if self.enabled {
            self.state.borrow_mut().step.replace((phase, requests, rows))
        } else { None };
        CoverageStep { census: self, previous }
    }

    pub fn record(&self, mode: &'static str, segment: &'static str, rank: usize,
        lane: usize, rows: usize, launch: Launch, reason: &'static str) {
        if !self.enabled { return }
        let mut state = self.state.borrow_mut();
        if !state.active { return }
        let Some((phase, requests, step_rows)) = state.step else { return };
        let counts = state.counts.entry(WidthKey { mode, phase, requests, step_rows,
            rank, lane, rows, segment, reason }).or_default();
        match launch {
            Launch::Replay => counts.replay += 1,
            Launch::Eager => counts.eager += 1,
            Launch::CaptureLaunch => counts.capture_launch += 1,
        }
    }

    /// Periodic per-width deltas distinguish C1/C16 request counts without
    /// device timing, host polling or per-launch logging.
    pub fn flush(&self) {
        if !self.enabled { return }
        let counts = std::mem::take(&mut self.state.borrow_mut().counts);
        for (key, count) in counts {
            tracing::info!(target: "cuteafd::graph_capture", mode = key.mode, phase = key.phase,
                requests = key.requests, step_rows = key.step_rows, rank = key.rank,
                lane = key.lane, rows = key.rows, segment = key.segment, reason = key.reason,
                replay = count.replay, eager = count.eager, capture_launch = count.capture_launch,
                "graph launch coverage");
        }
    }
}

impl Drop for CoverageStep<'_> {
    fn drop(&mut self) {
        if self.census.enabled {
            let report = {
                let mut state = self.census.state.borrow_mut();
                state.steps += 1;
                state.step = self.previous;
                state.steps % 128 == 0
            };
            if report { self.census.flush(); }
        }
    }
}

impl Drop for CoverageSession<'_> {
    fn drop(&mut self) {
        if self.0.enabled {
            self.0.flush();
            self.0.state.borrow_mut().active = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Launch, LaunchCoverage};

    #[test]
    fn coverage_excludes_startup_and_separates_exact_c16_lane_widths() {
        let census = LaunchCoverage::with_enabled(true);
        let step = census.step("verify", 16, 64);
        census.record("heads", "front", 0, 0, 31, Launch::Replay, "hit");
        assert!(census.state.borrow().counts.is_empty());
        let session = census.session();
        drop(step);
        let step = census.step("verify", 16, 64);
        for (lane, rows, launch, reason) in [(0, 31, Launch::Eager, "unknown-key"),
            (1, 33, Launch::Replay, "hit"), (1, 33, Launch::CaptureLaunch, "first-miss")] {
            census.record("heads", "front", 0, lane, rows, launch, reason);
        }
        let state = census.state.borrow();
        assert_eq!(state.counts.len(), 3);
        assert!(state.counts.keys().all(|key| key.requests == 16 && key.step_rows == 64));
        assert_eq!(state.counts.values().map(|n| n.eager).sum::<u64>(), 1);
        assert_eq!(state.counts.values().map(|n| n.replay).sum::<u64>(), 1);
        assert_eq!(state.counts.values().map(|n| n.capture_launch).sum::<u64>(), 1);
        drop(state);
        drop(step);
        assert_eq!(census.state.borrow().counts.len(), 3);
        assert!(census.state.borrow().step.is_none());
        drop(session);
        assert!(census.state.borrow().counts.is_empty());
        assert!(!census.state.borrow().active);
    }

    #[test]
    fn disabled_coverage_has_no_counter_or_step_mutations() {
        let census = LaunchCoverage::with_enabled(false);
        let _session = census.session();
        let _step = census.step("verify", 16, 64);
        census.record("heads", "front", 1, 0, 64, Launch::Replay, "hit");
        assert!(census.state.borrow().counts.is_empty());
        assert!(census.state.borrow().step.is_none());
        assert!(!census.state.borrow().active);
    }
    #[test]
    fn startup_eager_only_selects_layer_row_without_timing() {
        assert!(super::startup_eager("layer_row", Some("layer_row")));
        for value in [None, Some(""), Some("sparse"), Some("all")] {
            assert!(!super::startup_eager("layer_row", value));
        }
        assert!(!super::startup_eager("sparse", Some("layer_row")));
    }

    #[test]
    fn startup_eager_does_not_enable_census_timing() {
        const CHILD: &str = "CUTEAFD_GRAPH_EAGER_TEST_CHILD";
        if std::env::var_os(CHILD).is_some() {
            assert!(super::eager("layer_row"));
            assert!(!super::enabled());
            for bank in ["sparse", "index", "head", "dspark", "window"] {
                assert!(!super::eager(bank));
            }
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "shared::decode_graph::census::tests::startup_eager_does_not_enable_census_timing"])
            .env(CHILD, "1").env("CUTEAFD_GRAPH_EAGER", "layer_row")
            .env_remove("CUTEAFD_GRAPH_CENSUS").env_remove("CUTEAFD_GRAPH_CENSUS_CONTROL")
            .output().unwrap();
        assert!(output.status.success(), "child status={}\nstdout:\n{}\nstderr:\n{}", output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    }

    #[test]
    fn disabled_capture_identity_does_not_format_its_key() {
        const CHILD: &str = "CUTEAFD_GRAPH_IDENTITY_TEST_CHILD";
        if std::env::var_os(CHILD).is_some() {
            struct Unformattable;
            impl std::fmt::Debug for Unformattable {
                fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    panic!("census-off capture identity formatted its key");
                }
            }
            assert!(!super::enabled());
            super::capture_key("test", "decode", 0, 0, None, &Unformattable, std::ptr::null_mut());
            super::capture_device_key("test", "decode", 0, 0, None, &Unformattable, std::ptr::null_mut());
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "shared::decode_graph::census::tests::disabled_capture_identity_does_not_format_its_key"])
            .env(CHILD, "1").env_remove("CUTEAFD_GRAPH_CENSUS")
            .output().unwrap();
        assert!(output.status.success(), "child status={}\nstdout:\n{}\nstderr:\n{}", output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    }

    #[test]
    fn unknown_control_does_not_select_a_bank() {
        assert_eq!(super::bank_id("baseline"), Some(0));
        for name in ["sparse", "index", "layer_row", "head", "dspark", "window"] {
            assert!(super::bank_id(name).is_some_and(|id| id > 0));
        }
        assert_eq!(super::bank_id("all"), None);
        assert_eq!(super::bank_id("../sparse"), None);
    }
}

#[cfg(any(test, feature = "test-support"))]
pub fn keyed_site_fixture<K: Clone + Eq + std::hash::Hash + std::fmt::Debug>(
    name: &'static str, device: i32, key: K, test: &str,
) -> anyhow::Result<()> {
    const CHILD: &str = "CUTEAFD_KEYED_SITE_FIXTURE";
    if std::env::var(CHILD).ok().as_deref() != Some(name) {
        let result = std::process::Command::new(std::env::current_exe()?)
            .args([test, "--exact", "--nocapture"])
            .env(CHILD, name).env("CUTEAFD_GRAPH_CENSUS", "1").output()?;
        anyhow::ensure!(result.status.success(), "site fixture failed: {}", String::from_utf8_lossy(&result.stderr));
        let logs = format!("{}{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
        anyhow::ensure!(logs.matches("graph census capture key").count() == 1, "missing or duplicate keyed capture: {logs}");
        anyhow::ensure!(logs.contains(name), "capture site identity absent");
        return Ok(());
    }
    let _subscriber = tracing_subscriber::fmt().with_ansi(false).with_max_level(tracing::Level::INFO)
        .with_writer(std::io::stderr).finish();
    let _subscriber = cuteafd_core::test_tracing::set_default(_subscriber);
    use super::device::{Basis, Cycle, Preference, Site};
    let mut bank = super::GraphBank::<K, usize>::with_family("deepseek_v41");
    bank.attach_device_for_test(device, 64 << 20, Site { name, cycle: Cycle::Verify,
        preference: Preference::Capture, bootstrap: 10, basis: Basis::Bytes, spans_devices: false })?;
    let ticket = bank.cache_ticket(&key, false, None).expect("keyed site miss");
    bank.census_capture_device_key(name, device, &key, 1usize as *mut std::ffi::c_void);
    bank.cache_commit(key.clone(), 1, ticket, 3, 1, false);
    bank.cache_measured(10);
    assert_eq!(bank.cached_launch(&key), Some(&1));
    bank.cache_tick();
    let snapshot = super::device::snapshots().into_iter().find(|row| row.device == device).unwrap();
    let counters = snapshot.cycles[&Cycle::Verify];
    assert_eq!((counters.captures, counters.hits, counters.misses), (1, 1, 1));
    assert_eq!(snapshot.top_hits.len(), 1);
    let row = serde_json::to_value(&snapshot.top_hits[0])?;
    assert_eq!(row["site"], name);
    assert_eq!(row["shape"], format!("{key:?}"));
    Ok(())
}
