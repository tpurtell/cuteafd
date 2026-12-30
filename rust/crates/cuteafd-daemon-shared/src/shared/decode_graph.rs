//! Canonical serving decode shapes and exact-key graph ownership.

pub use cuteafd_loader_placement::{serving_capacity::decode_graph_key::GraphGeometry, serving_capacity::decode_graph_key::MIN_PAGE_STRIDE, serving_capacity::decode_graph_key::decode_page_stride, serving_capacity::decode_graph_key::decode_strides};

#[derive(Clone, Copy, Default)]
struct Options { no_prewarm: bool, donor_always: bool, donor_cold_lag: u64 }
impl Options {
    fn validate(self) -> anyhow::Result<Self> {
        anyhow::ensure!(self.donor_always || self.donor_cold_lag == 0,
            "--graph-donor-cold-lag requires --graph-donor-always when non-zero");
        Ok(self)
    }
}
static OPTIONS: std::sync::OnceLock<Options> = std::sync::OnceLock::new();
pub fn configure(no_prewarm: bool, donor_always: bool, donor_cold_lag: u64) -> anyhow::Result<()> {
    let options = Options { no_prewarm, donor_always, donor_cold_lag }.validate()?;
    assert!(OPTIONS.set(options).is_ok(), "graph policy configured twice");
    Ok(())
}
pub fn prewarm_enabled() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(enabled) = testing::PREWARM.with(std::cell::Cell::get) { return enabled; }
    !OPTIONS.get().copied().unwrap_or_default().no_prewarm
}

#[cfg(any(test, feature = "test-support"))]
pub mod testing {
    use std::cell::Cell;
    thread_local! { pub(super) static PREWARM: Cell<Option<bool>> = const { Cell::new(None) }; }
    /// Restores this thread's previous prewarm policy on drop.
    pub struct PrewarmOverride(Option<bool>);
    impl Drop for PrewarmOverride {
        fn drop(&mut self) { PREWARM.with(|prewarm| prewarm.set(self.0)); }
    }
    /// `GRAPH_PREWARM=off` for this test thread only; the process policy is global.
    pub fn prewarm_off_on_this_thread() -> PrewarmOverride {
        PrewarmOverride(PREWARM.with(|prewarm| prewarm.replace(Some(false))))
    }
}
pub fn donor_always() -> bool { OPTIONS.get().copied().unwrap_or_default().donor_always }
fn donor_cold_lag() -> u64 { OPTIONS.get().copied().unwrap_or_default().donor_cold_lag }

/// Object-safe control surface for a family's heterogeneous graph owners.
/// The caller drains the complete submitted step before invoking `drain`.
pub trait CacheAttached {
    fn attach(&mut self, library: &cuteafd_ffi::NativeLibrary, device: i32, reserve: u64, site: device::Site) -> anyhow::Result<()>;
    fn cycle(&mut self, cycle: device::Cycle);
    fn needs_boundary(&self) -> bool;
    fn measured(&mut self, bytes: u64);
    fn tick(&mut self);
    fn lane_owner(&mut self, lane: usize);
    /// # Safety
    /// Pins released by owner drop must not own captured allocations. Their
    /// persistent backing storage outlives every in-flight graph launch.
    unsafe fn evict_persistent(&mut self);
    fn drain(&mut self, drain: &mut dyn FnMut() -> anyhow::Result<()>,
        measure: &mut dyn FnMut() -> anyhow::Result<device::ReleaseMeasurement>) -> anyhow::Result<()>;
}

// Adapters delegate control only; model geometry and device placement stay in
// the family's visitor. Both concrete and trait-object paths share bank state.
macro_rules! cache_attached_methods {
    ($field:ident) => {
        fn attach(&mut self, library: &cuteafd_ffi::NativeLibrary, device: i32, reserve: u64, site: super::device::Site) -> anyhow::Result<()> {
            self.$field.attach_device(library, device, reserve, site)
        }
        fn cycle(&mut self, cycle: super::device::Cycle) { self.$field.cache_cycle(cycle); }
        fn needs_boundary(&self) -> bool { self.$field.cache_needs_boundary() }
        fn measured(&mut self, bytes: u64) { self.$field.cache_measured(bytes); }
        fn tick(&mut self) { self.$field.cache_tick(); }
        fn lane_owner(&mut self, lane: usize) { self.$field.cache_lane_owner(lane); }
        unsafe fn evict_persistent(&mut self) {
            // SAFETY: forwarded persistent-storage contract from the visitor.
            unsafe { self.$field.cache_evict_persistent(); }
        }
        fn drain(&mut self, drain: &mut dyn FnMut() -> anyhow::Result<()>,
            measure: &mut dyn FnMut() -> anyhow::Result<super::device::ReleaseMeasurement>) -> anyhow::Result<()> {
            self.$field.cache_drain(drain, measure)
        }
    };
}
mod bank;
pub mod device;
pub mod census;
#[cfg(any(test, feature = "test-support"))]
pub mod exhaustion;
pub mod observer;
pub mod stats;
mod owner;
pub mod sites;
pub mod sections;
mod native;
mod binding;
pub use binding::BindingGraphs;
mod watch;
pub use watch::CaptureWatch;
pub use native::{LayerGraphs, RowGraphs};
pub use bank::{missing_variants, note_eager, note_eager_in, CaptureTicket, GraphBank, MissSite};
pub use owner::GraphOwner;

/// Recording runs host code without executing device work. Restore the complete
/// host checkpoint on failure before an eager retry. The recorder must end
/// capture and destroy unaccepted executables on errors; rollback changes no
/// device storage or cache policy.
pub fn capture_transaction<S: ?Sized, C, T>(
    state: &mut S, checkpoint: C,
    record: impl FnOnce(&mut S) -> anyhow::Result<T>,
    rollback: impl FnOnce(&mut S, C),
) -> anyhow::Result<T> {
    let result = record(state);
    if result.is_err() { rollback(state, checkpoint); }
    result
}

/// # Safety
/// The ticket admits this capture; the caller owns the stream and pins every
/// recorded operand through the joined drain of all consuming launches.
pub unsafe fn begin_capture(library: &cuteafd_ffi::NativeLibrary,
    stream: *mut std::ffi::c_void, ticket: &CaptureTicket) -> anyhow::Result<()> {
    ticket.require_active()?;
    // SAFETY: forwarded stream ownership and captured-storage contract.
    unsafe { library.cuda_graph_begin_capture(stream) }
}

/// # Safety
/// The caller owns capture and retains all recorded operands through replay.
pub unsafe fn end_capture(library: &cuteafd_ffi::NativeLibrary,
    stream: *mut std::ffi::c_void, ticket: &mut CaptureTicket)
    -> anyhow::Result<(*mut std::ffi::c_void, usize, usize, bool, Option<String>)> {
    // SAFETY: forwarded stream capture and operand lifetime contract.
    let source = unsafe { library.cuda_graph_capture_source(stream) }?;
    ticket.complete_source(library, source, stream)
}

/// An executable no bank owns yet, with its nodes, width, device span and topology error.
pub type CapturedGraph = (*mut std::ffi::c_void, usize, usize, bool, Option<String>);

/// Captures `record` on `stream` as one graph. `None` means that the segment must run without one:
/// the cache declined it, or the GPU refused memory for it (its key then cools down in the cache).
///
/// Recording never runs device work, and `None` is returned only once `stream` records no more, so
/// nothing of the segment has run and running it once is correct. The caller first restores what
/// `record` changed on the host. Every other failure is an error, and so is refused memory when
/// the stream may still be recording.
///
/// # Safety
/// As [`begin_capture`] and [`end_capture`]; `record` queues work on `stream`, and on another
/// stream only at a site attached as spanning both GPUs.
pub unsafe fn capture(library: &cuteafd_ffi::NativeLibrary, stream: *mut std::ffi::c_void,
    ticket: &mut CaptureTicket, record: impl FnOnce() -> anyhow::Result<()>)
    -> anyhow::Result<Option<CapturedGraph>> {
    // A spanning graph can grow the peer's backing without a ticket there.
    // These two samples bracket recording, separate from instantiate/upload.
    // Skip the recorded sample if ending fails because a peer may still be recording.
    if ticket.spans_devices() {
        census::startup_phase(library, "before_capture", std::ptr::null_mut());
    }
    let mut end_failed = false;
    // SAFETY: forwarded stream ownership and captured-storage contract.
    let (error, ended) = match unsafe { begin_capture(library, stream, ticket) } {
        Err(error) => (error, None),
        Ok(()) => {
            let recorded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(record));
            // SAFETY: this capture began above. End it even on unwind, before
            // the ticket is cancelled and the submission guard drains the stream.
            let source = unsafe { library.cuda_graph_capture_source(stream) };
            let recorded = match recorded {
                Ok(result) => result,
                Err(payload) => {
                    drop(source);
                    std::panic::resume_unwind(payload)
                }
            };
            if ticket.spans_devices() && source.is_ok() {
                census::startup_phase(library, "recorded", std::ptr::null_mut());
            }
            end_failed = source.as_ref().is_err_and(|error| !cuteafd_ffi::is_small_graph(error));
            match (recorded, source) {
                (Ok(()), Ok(source)) => match ticket.complete_source(library, source, stream) {
                    Ok(graph) => return Ok(Some(graph)),
                    Err(error) => (error, None),
                },
                (Ok(()), Err(error)) => (error, None),
                // Half a segment is never instantiated, and no donor is re-keyed to it.
                (Err(error), source) => (error, source.err().filter(|_| end_failed)),
            }
        }
    };
    let error = match ended { Some(ended) => both_failed(error, ended), None => error };
    // The ticket asks the same of the same error, so `None` and the cooldown always go together.
    let refused = cuteafd_ffi::is_gpu_memory_refusal(&error);
    let Err(error) = ticket.capture_result::<()>(Err(error)) else { unreachable!("a failed capture stays failed") };
    if cuteafd_ffi::is_small_graph(&error) { return Ok(None); }
    // A failed end proves nothing about the other stream of a spanning capture.
    if !refused || (end_failed && ticket.spans_devices()) { return Err(error); }
    // SAFETY: the caller owns this live stream.
    match unsafe { library.cuda_graph_capture_stopped(stream) } {
        Ok(true) => Ok(None),
        Ok(false) => Err(error.context("the stream still records after a failed graph capture")),
        Err(query) => Err(error.context(format!("the state of a failed graph capture is unknown: {query:#}"))),
    }
}

/// The recording's own error, unless only the failed end carries the native status that callers
/// classify a device failure by. Refused memory counts only where it struck first: the recording's
/// refusal is kept, and one at the end must not pass for the reason that the recording failed.
fn both_failed(recorded: anyhow::Error, ended: anyhow::Error) -> anyhow::Error {
    use cuteafd_ffi::is_gpu_memory_refusal as refused;
    let native = |error: &anyhow::Error| error.chain().any(|cause| cause.is::<cuteafd_ffi::NativeStatusError>());
    if native(&ended) && !native(&recorded) && !refused(&recorded) && !refused(&ended) { ended.context(format!("recording failed first: {recorded:#}")) }
    else { recorded.context(format!("ending the capture failed too: {ended:#}")) }
}

/// # Safety
/// The executable comes from an attached bank. Its captured allocations and
/// stream remain live until every queued consumer has drained.
pub unsafe fn launch(library: &cuteafd_ffi::NativeLibrary,
    graph: *mut std::ffi::c_void, stream: *mut std::ffi::c_void,
    tally: Option<&device::BankLaunches>) -> anyhow::Result<()> {
    // SAFETY: forwarded executable, stream and captured-storage contract.
    unsafe { library.cuda_graph_launch(graph, stream)?; }
    if let Some(tally) = tally {
        tally.record();
        // Attribute the launch to its bank lane's open cycle (event proof scope).
        device::note_lane_launch(tally, stream);
    }
    Ok(())
}

/// Asynchronously uploads an executable on `stream` ahead of its next launch.
///
/// # Safety
/// The executable comes from an attached bank owned on the current executor
/// thread, and `stream` is a live CUDA stream (or null for stream 0) on the
/// same device.
#[allow(dead_code)]
pub unsafe fn upload(library: &cuteafd_ffi::NativeLibrary,
    graph: *mut std::ffi::c_void, stream: *mut std::ffi::c_void) -> anyhow::Result<()> {
    // SAFETY: forwarded executable and stream ownership contract.
    unsafe { library.cuda_graph_upload(graph, stream) }
}

/// Policy governing failed GPU graph storage drains (`fatal_drain`).
///
/// Primary serving engines use `AbortProcess` (default): an unproved drain
/// cannot prove captured GPU pointers are idle, so releasing storage is unsafe.
/// In-process sidecar engines use `FaultEngine`: a failed drain transitions
/// ONLY that sidecar into a terminal faulted state (`503` on sidecar routes)
/// without aborting the primary serving process, while the sidecar worker
/// quarantines (retains/leaks) unproved device allocations rather than freeing
/// them while kernels may still reference them.
#[derive(Clone, Default)]
pub enum FatalDrainPolicy {
    #[default]
    AbortProcess,
    FaultEngine(std::sync::Arc<dyn Fn(&str, &anyhow::Error) + Send + Sync>),
}

thread_local! {
    static FATAL_DRAIN_POLICY: std::cell::RefCell<FatalDrainPolicy> = const { std::cell::RefCell::new(FatalDrainPolicy::AbortProcess) };
}

/// Restores the thread's previous [`FatalDrainPolicy`] on drop.
/// `!Send` so it must always drop on the thread that installed the scope.
pub struct FatalDrainPolicyGuard(
    FatalDrainPolicy,
    std::marker::PhantomData<std::rc::Rc<()>>,
);

impl Drop for FatalDrainPolicyGuard {
    fn drop(&mut self) {
        let prev = std::mem::replace(&mut self.0, FatalDrainPolicy::AbortProcess);
        FATAL_DRAIN_POLICY.with(|slot| *slot.borrow_mut() = prev);
    }
}

/// Install a thread-local [`FatalDrainPolicy`] for the lifetime of the guard.
#[must_use = "the fatal drain policy ends when the guard drops"]
pub fn scope_fatal_drain_policy(policy: FatalDrainPolicy) -> FatalDrainPolicyGuard {
    let prev = FATAL_DRAIN_POLICY.with(|slot| slot.replace(policy));
    FatalDrainPolicyGuard(prev, std::marker::PhantomData)
}

/// Apply `policy` to a storage-drain `result`. Returns `true` when `result`
/// succeeded, `false` when `FaultEngine` recorded a fault without aborting,
/// and aborts the process on `Err` under `AbortProcess`.
pub fn fatal_drain_with(policy: &FatalDrainPolicy, result: anyhow::Result<()>, site: &str) -> bool {
    match result {
        Ok(()) => true,
        Err(error) => match policy {
            FatalDrainPolicy::AbortProcess => {
                tracing::error!(%error, site, "graph storage drain failed; aborting before storage release");
                // A failed drain cannot prove captured pointers are no longer in use.
                std::process::abort();
            }
            FatalDrainPolicy::FaultEngine(on_fault) => {
                tracing::error!(%error, site, "sidecar graph storage drain failed; faulting sidecar without aborting primary process");
                on_fault(site, &error);
                false
            }
        },
    }
}

/// Checked variant of [`fatal_drain`] using the thread-local policy.
/// Returns `true` if drain succeeded, `false` if a sidecar fault was recorded
/// (callers should quarantine unproved GPU storage rather than freeing it).
pub fn fatal_drain_checked(result: anyhow::Result<()>, site: &str) -> bool {
    let policy = FATAL_DRAIN_POLICY.with(|slot| slot.borrow().clone());
    fatal_drain_with(&policy, result, site)
}

/// Drop `resources` ONLY when `drain_result` succeeded (via [`fatal_drain_checked`]);
/// otherwise quarantine `resources` without running their destructors so unproved
/// GPU buffers, streams, and graph banks are never freed on a shared CUDA context
/// (including during panic unwind).
///
/// # Safety
/// Must be called at most once from the owning wrapper's `Drop::drop`, with no
/// subsequent access to `resources`.
pub unsafe fn drop_or_quarantine<T>(
    resources: &mut std::mem::ManuallyDrop<T>,
    drain_result: anyhow::Result<()>,
    site: &str,
) -> bool {
    if fatal_drain_checked(drain_result, site) {
        // SAFETY: caller invokes this once during Drop and confirmed drain succeeded.
        unsafe { std::mem::ManuallyDrop::drop(resources) };
        true
    } else {
        tracing::error!(site, "quarantining GPU resources after unproved drain");
        false
    }
}

pub fn fatal_drain(result: anyhow::Result<()>, site: &str) {
    let _ = fatal_drain_checked(result, site);
}

pub const ROW_BUCKETS: [usize; 4] = [1, 4, 16, 64];

pub fn row_bucket(rows: usize) -> usize {
    ROW_BUCKETS.into_iter().find(|&bucket| bucket >= rows).unwrap_or(rows)
}

/// Zero-waste `*d_live_rows` decode/verify graph bucket ladders (#299 / #300),
/// imported directly from `cuteafd-loader` so loader admission and daemon
/// capture share a single source of truth.
pub use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::effective_zero_waste_row_buckets, serving_capacity::decode_graph_buckets::zero_waste_row_bucket, serving_capacity::decode_graph_buckets::zero_waste_row_buckets};

/// Zero-waste `*d_live_rows` bucketed decode/verify graph mode (`--decode-graph-buckets`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum DecodeGraphBuckets {
    /// Disable bucketing and keep exact-row decode graphs (explicit escape hatch / A/B baseline).
    Off,
    /// Default on qualified families: enable zero-waste buckets automatically when the build
    /// provides all required `*_live` programs and native ABI symbols and thresholds align;
    /// otherwise stay on exact-row graphs.
    #[default]
    Auto,
    /// Require zero-waste bucketed decode graphs (`[1, 4, 8, 16, 32, 48, 64]`, plus `[96, 128]`
    /// for wide decode); fail closed at startup if `--decode-graphs false`, any `*_live` program
    /// or ABI symbol is missing, or any projection threshold is straddled.
    On,
}

impl From<DecodeGraphBuckets> for cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode {
    fn from(mode: DecodeGraphBuckets) -> Self {
        match mode {
            DecodeGraphBuckets::Off => Self::Off,
            DecodeGraphBuckets::Auto => Self::Auto,
            DecodeGraphBuckets::On => Self::On,
        }
    }
}

impl DecodeGraphBuckets {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::On => "on",
        }
    }
}

/// Programs explicitly audited to be row-agnostic/zero-work on masked padding rows when no
/// `{name}_live` variant is exported. Kept empty unless a program is proven zero-work on padded
/// rows without `*d_live_rows`; every other program launched inside a bucketed capture MUST
/// resolve its `{name}_live` variant or fail closed.
pub const LIVE_ROW_AGNOSTIC_PROGRAMS: &[&str] = &[];

/// Resolves the coordinator program to launch for `base_name` given `live_ptr`.
///
/// When `live_ptr` is null (exact-row decode or prefill), returns `(base_name, false)`.
/// When `live_ptr` is non-null (inside a zero-waste bucketed decode graph capture), resolves
/// `{base_name}_live` and never silently falls back to `base_name` unless `base_name` is
/// explicitly listed in [`LIVE_ROW_AGNOSTIC_PROGRAMS`].
pub fn resolve_live_program(
    programs: &cuteafd_ffi::programs::Programs<'_>,
    base_name: &str,
    live_ptr: *const u32,
) -> anyhow::Result<(String, bool)> {
    if live_ptr.is_null() {
        return Ok((base_name.to_owned(), false));
    }
    let live_name = format!("{base_name}_live");
    if programs.spec_optional(&live_name)?.is_some() {
        return Ok((live_name, true));
    }
    if LIVE_ROW_AGNOSTIC_PROGRAMS.contains(&base_name) {
        return Ok((base_name.to_owned(), false));
    }
    anyhow::bail!(
        "bucketed decode capture requires missing zero-waste program {live_name} \
         (refusing silent fallback to exact-row {base_name})"
    )
}

/// Family-neutral admission status for zero-waste `*d_live_rows` bucketed decode graphs.
///
/// Intentionally does not implement `Default` so an unprobed value cannot masquerade as
/// a clean probe result; construct via [`Self::checked`] or [`Self::ineligible`].
#[derive(Debug, PartialEq, Eq)]
pub struct LiveDecodeRequirements {
    /// Checkpoint, topology, or layer features that have no zero-waste `*_live` runtime path.
    pub ineligible: Vec<String>,
    /// Required `*_live` programs or native ABI symbols absent from the loaded build.
    pub missing: Vec<String>,
}

impl LiveDecodeRequirements {
    /// Constructs a checked probe result from completed ineligibility and missing-symbol lists.
    pub fn checked(ineligible: Vec<String>, missing: Vec<String>) -> Self {
        Self { ineligible, missing }
    }

    /// Constructs a single-reason checkpoint/mode ineligibility result.
    pub fn ineligible(reason: impl Into<String>) -> Self {
        Self { ineligible: vec![reason.into()], missing: Vec::new() }
    }
}

/// Whether a launch will actually capture decode graphs: `--decode-graphs`
/// alone is not enough, because a zero resolved graph reserve on every rank
/// (`GPU_GRAPH_RESERVE=0`) hard-stops every cache and runs decode eagerly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeGraphState {
    /// `--decode-graphs false`.
    Off,
    /// `--decode-graphs true`, but every rank resolved a zero graph reserve.
    NoReserve,
    /// Graphs capture on at least one rank.
    Captured,
}

impl DecodeGraphState {
    /// The effective state from the engine flag and the per-rank resolved
    /// reserve policy the graph caches attach with.
    pub fn effective(decode_graphs: bool,
        reserve: impl IntoIterator<Item = cuteafd_loader_placement::placement::graph_reserve::Resolved>) -> Self {
        if !decode_graphs { Self::Off }
        else if reserve.into_iter().all(|policy| policy.bytes == 0) { Self::NoReserve }
        else { Self::Captured }
    }
}

/// The engine flag alone, for callers whose reserve cannot be zero.
impl From<bool> for DecodeGraphState {
    fn from(decode_graphs: bool) -> Self { if decode_graphs { Self::Captured } else { Self::Off } }
}

pub use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketReason;

/// A startup decision, independent of the request-time graph-cache counters.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct BucketResolution {
    family: String,
    requested: &'static str,
    effective: &'static str,
    reason: BucketReason,
    detail: &'static str,
    /// Only published by a joint owner after resolving all ranks.
    #[serde(skip_serializing_if = "Option::is_none")]
    owner_reasons: Option<[BucketReason; 2]>,
    #[serde(skip)]
    diagnostic: Option<String>,
}

impl BucketResolution {
    fn new(family: &str, mode: DecodeGraphBuckets, reason: BucketReason, diagnostic: Option<String>) -> Self {
        Self { family: family.into(), requested: mode.as_str(),
            effective: if reason.active() { "on" } else { "off" },
            reason, detail: reason.detail(), owner_reasons: None, diagnostic }
    }
    pub fn active(&self) -> bool { self.reason.active() }

    /// A paired owner which goes live only if both ranks do. The caller applies
    /// its actual shared ladder before publishing this aggregate. Mixed Auto
    /// is exact on both ranks; never let a successful first probe mask that.
    pub fn paired(left: Self, right: Self) -> Self {
        let reasons = [left.reason, right.reason];
        // Diagnostics are private tracing only. Preserve both rank labels,
        // including when two fallback owners have different missing twins.
        let diagnostics = [left.diagnostic.as_deref(), right.diagnostic.as_deref()]
            .into_iter().enumerate().filter_map(|(rank, detail)| detail.map(|d| format!("rank {rank}: {d}")))
            .collect::<Vec<_>>();
        let mut aggregate = match (left.active(), right.active()) {
            (true, false) => right,
            (false, true) => left,
            (false, false) if left.reason != right.reason => {
                let mut both = left;
                both.reason = BucketReason::OwnersIneligible;
                both.detail = both.reason.detail();
                both
            }
            _ => left,
        };
        aggregate.owner_reasons = Some(reasons);
        aggregate.diagnostic = (!diagnostics.is_empty()).then(|| diagnostics.join("; "));
        aggregate
    }
}

static BUCKET_RESOLUTION: std::sync::Mutex<Option<BucketResolution>> = std::sync::Mutex::new(None);

pub fn bucket_resolution() -> Option<BucketResolution> {
    BUCKET_RESOLUTION.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

#[derive(Debug, PartialEq, Eq)]
enum Publication { Initial, Identical, Replaced }

/// Publish only an authoritative startup decision, not an intermediate rank
/// probe. Telemetry must not reject an otherwise valid re-resolution.
fn publish_bucket_resolution_to(
    state: &std::sync::Mutex<Option<BucketResolution>>,
    decision: BucketResolution,
) -> Publication {
    let mut slot = state.lock().unwrap_or_else(|p| p.into_inner());
    if slot.as_ref() == Some(&decision) { return Publication::Identical; }
    let previous = slot.replace(decision);
    let decision = slot.as_ref().unwrap();
    if let Some(previous) = &previous {
        tracing::warn!(previous = ?previous.reason, current = ?decision.reason, family = %decision.family,
            "decode graph buckets: replacing prior startup resolution with authoritative outcome");
    }
    if decision.requested == "auto" && !decision.active() {
        tracing::warn!(family = %decision.family, requested = decision.requested, effective = decision.effective,
            reason = ?decision.reason, detail = decision.detail, diagnostic = ?decision.diagnostic,
            owner_reasons = ?decision.owner_reasons, "decode graph buckets: Auto fallback");
    } else {
        tracing::info!(family = %decision.family, requested = decision.requested, effective = decision.effective,
            reason = ?decision.reason, detail = decision.detail, "decode graph buckets");
    }
    if previous.is_some() { Publication::Replaced } else { Publication::Initial }
}

pub fn publish_bucket_resolution(decision: BucketResolution) {
    // Tests pass their own independent state to the same production publication
    // helper; ordinary unit-test resolver calls cannot leak global startup state.
    #[cfg(not(any(test, feature = "test-support")))]
    publish_bucket_resolution_to(&BUCKET_RESOLUTION, decision);
    #[cfg(any(test, feature = "test-support"))]
    publish_bucket_resolution_to(&std::sync::Mutex::new(None), decision);
}

/// Pure shared resolver. A preflight reason carries a family admission outcome
/// (or Auto's prior qualification suppression) without replacing its requested mode.
/// Errors keep the detailed refusal, but stats expose only a stable safe detail.
pub fn resolve_bucket_resolution(
    family: &str,
    mode: DecodeGraphBuckets,
    graphs: impl Into<DecodeGraphState>,
    buckets: &[usize],
    preflight: Option<BucketReason>,
    requirements: impl FnOnce() -> LiveDecodeRequirements,
    check_thresholds: impl FnOnce(&[usize]) -> anyhow::Result<()>,
) -> anyhow::Result<BucketResolution> {
    let graphs = graphs.into();
    let decision = |reason, diagnostic| BucketResolution::new(family, mode, reason, diagnostic);
    if mode == DecodeGraphBuckets::Off {
        return Ok(decision(BucketReason::ExplicitOff, None));
    }
    if graphs != DecodeGraphState::Captured {
        let reason = if graphs == DecodeGraphState::Off { BucketReason::GraphsDisabled } else { BucketReason::ZeroReserve };
        anyhow::ensure!(mode != DecodeGraphBuckets::On, "{family}: --decode-graph-buckets on {}", reason.detail());
        return Ok(decision(reason, None));
    }
    if let Some(reason) = preflight.filter(|reason| !reason.active()) {
        anyhow::ensure!(mode != DecodeGraphBuckets::On, "{family}: --decode-graph-buckets on: {}", reason.detail());
        return Ok(decision(reason, None));
    }
    let req = requirements();
    if !req.ineligible.is_empty() {
        let diagnostic = req.ineligible.join("; ");
        anyhow::ensure!(mode != DecodeGraphBuckets::On,
            "{family}: --decode-graph-buckets on is unsupported for this launch: {diagnostic}");
        return Ok(decision(BucketReason::Ineligible, Some(diagnostic)));
    }
    if !req.missing.is_empty() {
        let diagnostic = req.missing.join(", ");
        anyhow::ensure!(mode != DecodeGraphBuckets::On,
            "{family}: --decode-graph-buckets on requires zero-waste *_live decode programs/ABI; missing: {diagnostic}");
        return Ok(decision(BucketReason::MissingLiveExports, Some(diagnostic)));
    }
    if let Err(error) = check_thresholds(buckets) {
        anyhow::ensure!(mode != DecodeGraphBuckets::On, "{family}: --decode-graph-buckets on: {error:#}");
        return Ok(decision(BucketReason::ThresholdMismatch, Some(format!("{error:#}"))));
    }
    Ok(decision(preflight.unwrap_or(BucketReason::Qualified), None))
}

pub fn resolve_decode_graph_buckets(
    family: &str,
    mode: DecodeGraphBuckets,
    graphs: impl Into<DecodeGraphState>,
    buckets: &[usize],
    requirements: impl FnOnce() -> LiveDecodeRequirements,
    check_thresholds: impl FnOnce(&[usize]) -> anyhow::Result<()>,
) -> anyhow::Result<bool> {
    resolve_decode_graph_buckets_with_preflight(family, mode, graphs, buckets, None, requirements, check_thresholds)
}

pub fn resolve_decode_graph_buckets_with_preflight(
    family: &str,
    mode: DecodeGraphBuckets,
    graphs: impl Into<DecodeGraphState>,
    buckets: &[usize],
    preflight: Option<BucketReason>,
    requirements: impl FnOnce() -> LiveDecodeRequirements,
    check_thresholds: impl FnOnce(&[usize]) -> anyhow::Result<()>,
) -> anyhow::Result<bool> {
    let decision = resolve_bucket_resolution(family, mode, graphs, buckets, preflight, requirements, check_thresholds)?;
    let active = decision.active();
    publish_bucket_resolution(decision);
    Ok(active)
}

/// Canonical cross-family capture policy for drafters, hidden-state taps, LM head, and
/// greedy token selection under zero-waste `*d_live_rows` bucketed decode graphs (#300 / #308).
///
/// Default rule across every family (matching the GLM 5.3 Flash `#299` pilot):
/// keep drafter forwards, hidden-state taps, LM head projections, and greedy selection
/// **outside** the bucketed CUDA graph at exact `live_rows` ([`Self::ExactRowOutsideGraph`]).
///
/// Capturing any of those tail/drafter operations **inside** a bucketed graph
/// ([`Self::LiveInsideGraph`]) is allowed only when **every** in-graph op in that segment
/// supports `*d_live_rows` (zero wasted compute or writes on `live_rows..bucket_rows`) AND
/// the segment passes bitwise `spec == decode` invariance across bucket widths.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BucketedTailCapturePolicy {
    /// Default canonical policy: keep drafters, taps, LM head, and greedy selection outside
    /// the bucketed graph at exact `live_rows`.
    #[default]
    ExactRowOutsideGraph,
    /// Opt-in exception: capture inside the bucketed graph only when every op in that
    /// tail/drafter segment supports `*d_live_rows` and passes bitwise `spec == decode`.
    #[allow(dead_code)] // Opt-in exception available to W1/W2 family bucket rollouts (#300).
    LiveInsideGraph,
}

/// Typed runtime evidence required before [`BucketedTailCapturePolicy::LiveInsideGraph`]
/// may be admitted for a tail/drafter segment.
#[allow(dead_code)] // Constructed by W1/W2 families opting into LiveInsideGraph (#300).
pub struct LiveTailEvidence<'a> {
    /// Checked `*_live` program/ABI requirements for every op inside the tail/drafter segment.
    pub requirements: &'a LiveDecodeRequirements,
    /// Qualification receipt/identifier naming the bitwise `spec == decode` gate that cleared it.
    pub bitwise_gate_ref: &'a str,
}

impl BucketedTailCapturePolicy {
    /// Validates whether `self` is permitted for `segment`.
    ///
    /// [`Self::ExactRowOutsideGraph`] requires no live-tail evidence (`evidence` may be `None`).
    /// [`Self::LiveInsideGraph`] fails closed unless `Some(evidence)` carries empty
    /// `requirements.ineligible` / `requirements.missing` and a non-empty `bitwise_gate_ref`.
    pub fn validate(
        self,
        segment: &str,
        evidence: Option<&LiveTailEvidence<'_>>,
    ) -> anyhow::Result<()> {
        match self {
            Self::ExactRowOutsideGraph => Ok(()),
            Self::LiveInsideGraph => {
                let ev = evidence.ok_or_else(|| {
                    anyhow::anyhow!(
                        "bucketed tail/drafter segment `{segment}` cannot capture live-inside: \
                         missing LiveTailEvidence (keep ExactRowOutsideGraph)"
                    )
                })?;
                anyhow::ensure!(
                    ev.requirements.ineligible.is_empty() && ev.requirements.missing.is_empty(),
                    "bucketed tail/drafter segment `{segment}` cannot capture live-inside: \
                     not all in-graph ops support *d_live_rows (ineligible={:?}, missing={:?}; \
                     keep ExactRowOutsideGraph)",
                    ev.requirements.ineligible,
                    ev.requirements.missing,
                );
                anyhow::ensure!(
                    !ev.bitwise_gate_ref.trim().is_empty(),
                    "bucketed tail/drafter segment `{segment}` cannot capture live-inside: \
                     bitwise spec == decode qualification gate ref is empty (keep ExactRowOutsideGraph)"
                );
                Ok(())
            }
        }
    }

    /// Returns whether this tail/drafter segment runs inside the bucketed CUDA graph.
    pub const fn captures_in_bucketed_graph(self) -> bool {
        matches!(self, Self::LiveInsideGraph)
    }
}

/// A projection's inclusive skinny-row crossover from the pinned kernel source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProjectionThreshold {
    pub name: &'static str,
    pub skinny_rows: usize,
}

/// Padding must never move a real row batch across a registered arithmetic route.
pub fn check_bucket_thresholds(buckets: &[usize], projections: &[ProjectionThreshold]) -> anyhow::Result<()> {
    anyhow::ensure!(!buckets.is_empty(), "decode bucket set is empty");
    let mut previous = 0;
    for &bucket in buckets {
        anyhow::ensure!(bucket > previous, "decode buckets must be positive and strictly increasing");
        for projection in projections {
            let threshold = projection.skinny_rows;
            anyhow::ensure!(!(previous < threshold && threshold < bucket),
                "projection {} skinny threshold {threshold} straddled by bucket {previous}..{bucket}", projection.name);
        }
        previous = bucket;
    }
    Ok(())
}

/// `spec == decode` needs one arithmetic route per program across every decode and verify
/// width: each program named here (one whose export branches on its live `rows` scalar, a
/// skinny GEMV below a crossover and tensor cores above) must attest `exact_row_cap`, the
/// widest row count its first route serves, of at least `decode_rows`. Missing or smaller
/// attestations refuse the launch by name instead of letting a row's result depend on how
/// many rows share its step (DeepSeek V4's C4 compressor switched at 24 rows).
pub fn require_exact_decode_rows<'a>(programs: &cuteafd_ffi::programs::Programs<'_>,
    names: impl IntoIterator<Item = &'a str>, decode_rows: usize) -> anyhow::Result<()> {
    let specs = names.into_iter().map(|name| Ok((name, &programs.spec(name)?.geometry)))
        .collect::<anyhow::Result<Vec<_>>>()?;
    check_exact_decode_rows(specs, decode_rows)
}

fn check_exact_decode_rows<'a>(specs: impl IntoIterator<Item = (&'a str, &'a serde_json::Value)>,
    decode_rows: usize) -> anyhow::Result<()> {
    for (name, geometry) in specs {
        let cap = crate::shared::prefill_packing::manifest_row_cap(geometry);
        anyhow::ensure!(cap >= decode_rows,
            "{name} attests exact_row_cap={cap} below the {decode_rows} decode/verify rows: a row's result \
             would depend on how many rows share its step (re-export its programs with one route through \
             {decode_rows} rows)");
    }
    Ok(())
}

/// One arithmetic route per prefill unit size: each program named here (an FP8 projection
/// that would otherwise switch from a skinny GEMV to tensor cores, or a recurrence that would
/// switch from token-sequential to chunked) must attest `exact_row_cap` of at least its prefill
/// `capacity`. A missing or smaller attestation refuses the launch by name, quoting a declared
/// GEMV edge (`decode_rows`): otherwise a row's result depends on how many rows share its unit,
/// so a prompt cut by the scheduler or resumed from a cached prefix is not bit-identical to one
/// call (Ling #1023: a 44-row tail unit took the 64-row GEMV edge).
pub fn require_exact_prefill_rows<'a>(programs: &cuteafd_ffi::programs::Programs<'_>,
    names: impl IntoIterator<Item = &'a str>, capacity: usize) -> anyhow::Result<()> {
    let specs = names.into_iter().map(|name| Ok((name, &programs.spec(name)?.geometry)))
        .collect::<anyhow::Result<Vec<_>>>()?;
    check_exact_prefill_rows(specs, capacity)
}

fn check_exact_prefill_rows<'a>(specs: impl IntoIterator<Item = (&'a str, &'a serde_json::Value)>,
    capacity: usize) -> anyhow::Result<()> {
    for (name, geometry) in specs {
        let cap = crate::shared::prefill_packing::manifest_row_cap(geometry);
        let edge = geometry.get("decode_rows").and_then(serde_json::Value::as_u64)
            .map(|rows| format!(", and declares a GEMV edge at {rows} rows")).unwrap_or_default();
        anyhow::ensure!(cap >= capacity,
            "{name} attests exact_row_cap={cap} below its {capacity}-row prefill capacity{edge}: a row's \
             result would depend on how many rows share its unit (re-export it with one route through \
             {capacity} rows)");
    }
    Ok(())
}

/// No KV/index/KDA storage writes, no MLA keys, and an independent conv sequence.
/// Families append these sentinels to their own tables and ignore padded logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskedRow {
    pub position: i64,
    pub kv_slot: i64,
    pub pool_slot: i64,
    pub state_slot: i32,
    pub seq_first: i32,
    pub cache_length: i32,
}

pub fn masked_row(row: usize) -> MaskedRow {
    MaskedRow { position: -1, kv_slot: -1, pool_slot: -1, state_slot: -1,
        seq_first: row as i32, cache_length: 0 }
}

/// Clones an unpacked decode step's host tables and pads rows `live..bucket` with
/// [`masked_row`] sentinels so padded rows touch no KV, index, or recurrent state.
///
/// Families supply `reserve` (to pre-size vectors for `bucket - live` rows) and
/// `push_masked` (to append sentinel fields and zero/scratch page-table rows for each
/// padded row index). Short-circuits with an unchanged clone when `bucket == live`.
pub fn padded_to<T: Clone>(
    tables: &T,
    live: usize,
    bucket: usize,
    unpacked_decode: bool,
    reserve: impl FnOnce(&mut T, usize),
    mut push_masked: impl FnMut(&mut T, usize, MaskedRow),
) -> anyhow::Result<T> {
    anyhow::ensure!(unpacked_decode, "bucket padding applies only to unpacked decode steps");
    anyhow::ensure!(bucket >= live, "bucket {bucket} is narrower than {live} live rows");
    let mut out = tables.clone();
    if bucket == live {
        return Ok(out);
    }
    reserve(&mut out, bucket - live);
    for row in live..bucket {
        push_masked(&mut out, row, masked_row(row));
    }
    Ok(out)
}

/// Real-row expert work must finish before clearing the padding tail: quantizers
/// may borrow the output as scratch. Families own the buffers and stream ordering.
pub fn real_row_moe(
    real: usize, bucket: usize,
    run: impl FnOnce(usize) -> anyhow::Result<()>,
    clear: impl FnOnce(std::ops::Range<usize>) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    anyhow::ensure!(real > 0 && real <= bucket, "invalid real-row MoE extent {real}/{bucket}");
    run(real)?;
    if real < bucket { clear(real..bucket)?; }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn capture_transaction_commits_success_and_restores_partial_errors() {
        let mut flags = [1, 2, 3];
        let checkpoint = flags;
        let value = super::capture_transaction(&mut flags, checkpoint,
            |state| { state[0] = 9; Ok(42) }, |state, saved| *state = saved).unwrap();
        assert_eq!((value, flags), (42, [9, 2, 3]));
        let checkpoint = flags;
        let error = super::capture_transaction(&mut flags, checkpoint,
            |state| -> anyhow::Result<()> { state[1] = 8; anyhow::bail!("partial recording failed") },
            |state, saved| *state = saved).unwrap_err();
        assert_eq!(error.to_string(), "partial recording failed");
        assert_eq!(flags, checkpoint);
    }

    #[test]
    fn donor_cold_lag_requires_donor_always() {
        use super::Options;
        for donor_always in [false, true] {
            assert!(Options { no_prewarm: false, donor_always, donor_cold_lag: 0 }.validate().is_ok());
            let result = Options { no_prewarm: false, donor_always, donor_cold_lag: 16 }.validate();
            assert_eq!(result.is_ok(), donor_always);
            if let Err(error) = result {
                assert!(error.to_string().contains("--graph-donor-cold-lag requires --graph-donor-always"));
            }
        }
    }

    #[test]
    fn skinny_thresholds_fail_closed_with_projection_name() {
        use super::*;
        let projections = [ProjectionThreshold { name: "ple.kv", skinny_rows: 24 },
            ProjectionThreshold { name: "attention.in", skinny_rows: 8 },
            ProjectionThreshold { name: "hc.down", skinny_rows: 160 }];
        check_bucket_thresholds(&[1, 4, 8, 16], &projections).unwrap();
        check_bucket_thresholds(&[2, 4, 8, 16, 24, 32, 64], &projections).unwrap();
        assert!(check_bucket_thresholds(&[1, 4, 16], &projections).unwrap_err().to_string().contains("attention.in"));
        assert!(check_bucket_thresholds(&[2, 4, 8, 16, 32, 64], &projections).unwrap_err().to_string().contains("ple.kv"));
        for buckets in [&[][..], &[0][..], &[4, 4][..], &[8, 4][..]] {
            assert!(check_bucket_thresholds(buckets, &[]).is_err());
        }
        check_bucket_thresholds(&[8, 24, 64], &projections).unwrap();
        check_bucket_thresholds(&[1, 4, 16], &[]).unwrap();
    }

    #[test]
    fn real_row_experts_precede_tail_clear() {
        let events = std::cell::RefCell::new(Vec::new());
        super::real_row_moe(17, 32, |rows| { events.borrow_mut().push(("run", rows, rows)); Ok(()) },
            |tail| { events.borrow_mut().push(("clear", tail.start, tail.end)); Ok(()) }).unwrap();
        assert_eq!(*events.borrow(), [("run", 17, 17), ("clear", 17, 32)]);
        super::real_row_moe(8, 8, |_| Ok(()), |_| panic!("no tail")).unwrap();
        assert!(super::real_row_moe(0, 8, |_| panic!("invalid"), |_| panic!("invalid")).is_err());
        assert!(super::real_row_moe(9, 8, |_| panic!("invalid"), |_| panic!("invalid")).is_err());
        assert!(super::real_row_moe(3, 4, |_| anyhow::bail!("expert failure"),
            |_| panic!("cannot clear failed work")).is_err());
    }

    #[test]
    fn canonical_rows_and_mask() {
        use super::*;
        for (rows, bucket) in [(1, 1), (3, 4), (4, 4), (10, 16), (16, 16), (17, 64), (64, 64)] {
            assert_eq!(row_bucket(rows), bucket);
        }
        let row = masked_row(10);
        assert_eq!((row.position, row.kv_slot, row.pool_slot, row.state_slot, row.cache_length), (-1, -1, -1, -1, 0));
        assert_eq!(row.seq_first, 10);
    }

    #[test]
    fn zero_waste_buckets_align_with_glmf_thresholds() {
        use super::*;
        for (rows, bucket) in [
            (1, 1), (2, 4), (4, 4), (5, 8), (8, 8), (9, 16), (16, 16),
            (17, 32), (32, 32), (33, 48), (48, 48), (49, 64), (64, 64),
        ] {
            assert_eq!(zero_waste_row_bucket(rows, 64), bucket);
        }
        assert_eq!(zero_waste_row_bucket(65, 128), 96);
        assert_eq!(zero_waste_row_bucket(96, 128), 96);
        assert_eq!(zero_waste_row_bucket(97, 128), 128);
        assert_eq!(zero_waste_row_bucket(128, 128), 128);
        // Workspace clamp when max_rows is narrower than a ladder rung.
        assert_eq!(zero_waste_row_bucket(20, 24), 24);
        let glmf_projections = [
            ProjectionThreshold { name: "trellis.m8", skinny_rows: 8 },
            ProjectionThreshold { name: "trellis.m16", skinny_rows: 16 },
            ProjectionThreshold { name: "trellis.m32", skinny_rows: 32 },
            ProjectionThreshold { name: "trellis.m48", skinny_rows: 48 },
            ProjectionThreshold { name: "fp8.decode_gemv", skinny_rows: 64 },
        ];
        use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::WIDE_ZERO_WASTE_ROW_BUCKETS, serving_capacity::decode_graph_buckets::ZERO_WASTE_ROW_BUCKETS};
        check_bucket_thresholds(&ZERO_WASTE_ROW_BUCKETS, &glmf_projections).unwrap();
        check_bucket_thresholds(&WIDE_ZERO_WASTE_ROW_BUCKETS, &glmf_projections).unwrap();
    }

    #[test]
    fn resolve_live_program_fails_closed_on_missing_non_allowlisted_program() -> anyhow::Result<()> {
        use super::*;
        use serde_json::json;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let entries = vec![
            json!({
                "name": "fam_add", "capacity_rows": 64,
                "pointers": [{"name": "a"}, {"name": "b"}, {"name": "out"}],
                "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {}, "geometry": {},
            }),
            json!({
                "name": "fam_add_live", "capacity_rows": 64,
                "pointers": [{"name": "a"}, {"name": "b"}, {"name": "out"}, {"name": "live_rows_ptr"}],
                "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {}, "geometry": {"live_rows": true},
            }),
            json!({
                "name": "fam_topk_m64", "capacity_rows": 64,
                "pointers": [{"name": "q"}], "scalars": [{"type": "int32"}],
                "scratch_bytes_at_capacity": {}, "geometry": {},
            }),
        ];
        fixture.register_programs(&library, &entries)?;
        let programs = library.programs()?.with_manifest_value(json!({"programs": entries}))?;
        let live_word = 4u32;
        let live_ptr: *const u32 = &live_word;

        assert!(LIVE_ROW_AGNOSTIC_PROGRAMS.is_empty());
        assert_eq!(resolve_live_program(&programs, "fam_add", std::ptr::null())?, ("fam_add".into(), false));
        assert_eq!(resolve_live_program(&programs, "fam_topk_m64", std::ptr::null())?, ("fam_topk_m64".into(), false));
        assert_eq!(resolve_live_program(&programs, "fam_add", live_ptr)?, ("fam_add_live".into(), true));
        let err = resolve_live_program(&programs, "fam_topk_m64", live_ptr).unwrap_err();
        assert!(err.to_string().contains("fam_topk_m64_live"), "{err:#}");
        let err = resolve_live_program(&programs, "fam_unknown", live_ptr).unwrap_err();
        assert!(err.to_string().contains("fam_unknown_live"), "{err:#}");
        Ok(())
    }

    #[test]
    fn bucket_resolution_reports_requested_mode_and_stable_reasons() -> anyhow::Result<()> {
        use super::*;
        use BucketReason as R;
        use DecodeGraphBuckets as M;
        let ready = || LiveDecodeRequirements::checked(Vec::new(), Vec::new());
        let valid = |_: &[usize]| Ok(());
        let buckets = zero_waste_row_buckets(64);
        for (mode, graphs, preflight, expected) in [
            (M::Off, DecodeGraphState::Captured, None, R::ExplicitOff),
            (M::Auto, DecodeGraphState::Off, None, R::GraphsDisabled),
            (M::Auto, DecodeGraphState::NoReserve, Some(R::Qualified), R::ZeroReserve),
            (M::Auto, DecodeGraphState::Captured, Some(R::VisionNotOff), R::VisionNotOff),
            (M::Auto, DecodeGraphState::Captured, Some(R::PrefillPackingNotExact), R::PrefillPackingNotExact),
            (M::Auto, DecodeGraphState::Captured, Some(R::BmsUnqualified), R::BmsUnqualified),
            (M::Auto, DecodeGraphState::Captured, Some(R::UnmeasuredSelection), R::UnmeasuredSelection),
            (M::Auto, DecodeGraphState::Captured, Some(R::FamilyUnqualified), R::FamilyUnqualified),
            (M::Auto, DecodeGraphState::Captured, Some(R::Qualified), R::Qualified),
            (M::On, DecodeGraphState::Captured, Some(R::DiagnosticTrial), R::DiagnosticTrial),
        ] {
            let status = resolve_bucket_resolution("qwen4_moe", mode, graphs, buckets, preflight, ready, valid)?;
            let json = serde_json::to_value(&status)?;
            assert_eq!(json["requested"], mode.as_str());
            assert_eq!(json["effective"], if expected.active() { "on" } else { "off" });
            assert_eq!(json["reason"], serde_json::to_value(expected)?);
            assert_eq!(json["detail"], expected.detail());
            assert_eq!(status.active(), expected.active());
            if !expected.active() && mode != M::Off {
                assert!(resolve_bucket_resolution("qwen4_moe", M::On, graphs, buckets, preflight, ready, valid).is_err());
            }
        }
        let status = resolve_bucket_resolution("other", M::Auto, true, buckets, None,
            || LiveDecodeRequirements::checked(Vec::new(), vec!["private-detail".into()]), valid)?;
        assert_eq!(status.reason, R::MissingLiveExports);
        assert!(!serde_json::to_string(&status)?.contains("private-detail"));
        assert!(resolve_bucket_resolution("other", M::Auto, true, buckets,
            Some(R::FamilyUnqualified), || panic!("must not probe unqualified mode"), valid)?.reason == R::FamilyUnqualified);
        Ok(())
    }

    #[test]
    fn bucket_resolution_publication_uses_authoritative_pair_and_allows_reresolution() -> anyhow::Result<()> {
        use super::*;
        use BucketReason as R;
        use DecodeGraphBuckets as M;
        let state = std::sync::Mutex::new(None);
        let ready = || LiveDecodeRequirements::checked(Vec::new(), Vec::new());
        let valid = |_: &[usize]| Ok(());
        let buckets = zero_waste_row_buckets(64);
        let probe = |graphs, missing| resolve_bucket_resolution("ernie55_flash", M::Auto, graphs, buckets, None,
            || if missing { LiveDecodeRequirements::checked(Vec::new(), vec!["missing-twin".into()]) }
                else { ready() }, valid);
        let live = probe(DecodeGraphState::Captured, false)?;
        let missing = probe(DecodeGraphState::Captured, true)?;
        let zero = probe(DecodeGraphState::NoReserve, false)?;
        assert!(state.lock().unwrap().is_none(), "rank probes cannot publish an intermediate decision");

        for (left, right, actual, reason) in [
            (live.clone(), live.clone(), true, R::Qualified),
            (live.clone(), missing.clone(), false, R::MissingLiveExports),
            (missing.clone(), live.clone(), false, R::MissingLiveExports),
            (live.clone(), zero.clone(), false, R::ZeroReserve),
            (zero.clone(), missing.clone(), false, R::OwnersIneligible),
        ] {
            let rank_reasons = [left.reason, right.reason];
            let pair = BucketResolution::paired(left, right);
            assert_eq!(pair.active(), actual);
            assert_eq!(pair.reason, reason);
            assert_eq!(pair.owner_reasons, Some(rank_reasons));
            let expected = if state.lock().unwrap().is_none() { Publication::Initial } else { Publication::Replaced };
            assert_eq!(publish_bucket_resolution_to(&state, pair.clone()), expected);
            assert_eq!(publish_bucket_resolution_to(&state, pair.clone()), Publication::Identical);
            let stats = serde_json::to_value(state.lock().unwrap().as_ref().unwrap())?;
            assert_eq!(stats["effective"], if actual { "on" } else { "off" });
            assert_eq!(stats["requested"], "auto");
            assert_eq!(stats["owner_reasons"], serde_json::to_value(rank_reasons)?);
            assert!(!stats.to_string().contains("missing-twin"));
        }
        // A later *authoritative* successful resolution must not inherit an old
        // fallback (nor return an error in telemetry).
        assert_eq!(publish_bucket_resolution_to(&state, live.clone()), Publication::Replaced);
        assert_eq!(state.lock().unwrap().as_ref(), Some(&live));
        let left = BucketResolution::new("ernie55_flash", M::Auto, R::MissingLiveExports, Some("left-twin".into()));
        let right = BucketResolution::new("ernie55_flash", M::Auto, R::ThresholdMismatch, Some("right-threshold".into()));
        let pair = BucketResolution::paired(left, right);
        assert_eq!(pair.reason, R::OwnersIneligible);
        assert_eq!(pair.diagnostic.as_deref(), Some("rank 0: left-twin; rank 1: right-threshold"));
        let json = serde_json::to_string(&pair)?;
        assert!(!json.contains("left-twin") && !json.contains("right-threshold"));
        let other = BucketResolution::new("another-family", M::Off, R::ExplicitOff, None);
        assert_eq!(publish_bucket_resolution_to(&state, other.clone()), Publication::Replaced);
        assert_eq!(state.lock().unwrap().as_ref(), Some(&other));
        Ok(())
    }

    #[test]
    fn resolve_decode_graph_buckets_enforces_family_neutral_contract() -> anyhow::Result<()> {
        use super::*;
        assert_eq!(DecodeGraphBuckets::default(), DecodeGraphBuckets::Auto);
        let buckets = zero_waste_row_buckets(64);
        let aligned = |b: &[usize]| check_bucket_thresholds(b, &[ProjectionThreshold { name: "fp8", skinny_rows: 64 }]);
        let straddling = |b: &[usize]| check_bucket_thresholds(b, &[ProjectionThreshold { name: "mid", skinny_rows: 24 }]);
        let malformed = |_b: &[usize]| -> anyhow::Result<()> { anyhow::bail!("malformed thresholds") };
        let ok_req = || LiveDecodeRequirements::checked(Vec::new(), Vec::new());

        // Off short-circuits before requirements or threshold checks regardless of use_graphs.
        for use_graphs in [true, false] {
            assert!(!resolve_decode_graph_buckets(
                "test_family", DecodeGraphBuckets::Off, use_graphs, buckets,
                || panic!("Off must not inspect requirements"),
                |_| panic!("Off must not check thresholds"),
            )?);
        }

        // !use_graphs: Auto -> false before requirements; On -> fail closed.
        assert!(!resolve_decode_graph_buckets(
            "test_family", DecodeGraphBuckets::Auto, false, buckets,
            || panic!("!use_graphs must short-circuit before requirements"),
            |_| panic!("!use_graphs must short-circuit before thresholds"),
        )?);
        let err = resolve_decode_graph_buckets(
            "test_family", DecodeGraphBuckets::On, false, buckets, ok_req, aligned,
        ).unwrap_err();
        assert!(err.to_string().contains("test_family") && err.to_string().contains("--decode-graphs true"), "{err:#}");

        // A zero reserve on every rank: Auto -> false before requirements; On -> fail closed.
        use cuteafd_loader_placement::placement::graph_reserve::disabled;
        let zero = DecodeGraphState::effective(true, [disabled(0), disabled(1)]);
        assert_eq!(zero, DecodeGraphState::NoReserve);
        assert_eq!(DecodeGraphState::effective(false, [disabled(0)]), DecodeGraphState::Off);
        let mut one = disabled(1);
        one.bytes = 1 << 20;
        assert_eq!(DecodeGraphState::effective(true, [disabled(0), one]), DecodeGraphState::Captured);
        assert!(!resolve_decode_graph_buckets(
            "test_family", DecodeGraphBuckets::Auto, zero, buckets,
            || panic!("a zero reserve must short-circuit before requirements"),
            |_| panic!("a zero reserve must short-circuit before thresholds"),
        )?);
        let err = resolve_decode_graph_buckets(
            "test_family", DecodeGraphBuckets::On, zero, buckets, ok_req, aligned,
        ).unwrap_err();
        assert!(err.to_string().contains("GPU_GRAPH_RESERVE"), "{err:#}");

        // Ineligible launch: Auto -> false, On -> fail closed with reason.
        assert!(!resolve_decode_graph_buckets(
            "test_family", DecodeGraphBuckets::Auto, true, buckets,
            || LiveDecodeRequirements::ineligible("no live dispatcher"),
            |_| panic!("ineligible must short-circuit before thresholds"),
        )?);
        let err = resolve_decode_graph_buckets(
            "test_family", DecodeGraphBuckets::On, true, buckets,
            || LiveDecodeRequirements::ineligible("no live dispatcher"),
            aligned,
        ).unwrap_err();
        assert!(err.to_string().contains("no live dispatcher"), "{err:#}");

        // Missing programs/ABI: Auto -> false, On -> fail closed naming missing entries.
        let missing_req = || LiveDecodeRequirements {
            ineligible: Vec::new(),
            missing: vec!["fam_op_live".into()],
        };
        assert!(!resolve_decode_graph_buckets(
            "test_family", DecodeGraphBuckets::Auto, true, buckets, missing_req,
            |_| panic!("missing must short-circuit before thresholds"),
        )?);
        let err = resolve_decode_graph_buckets(
            "test_family", DecodeGraphBuckets::On, true, buckets, missing_req, aligned,
        ).unwrap_err();
        assert!(err.to_string().contains("fam_op_live"), "{err:#}");

        // Straddling or malformed thresholds: Auto -> false, On -> fail closed.
        for bad in [straddling as fn(&[usize]) -> anyhow::Result<()>, malformed] {
            assert!(!resolve_decode_graph_buckets("test_family", DecodeGraphBuckets::Auto, true, buckets, ok_req, bad)?);
            let err = resolve_decode_graph_buckets("test_family", DecodeGraphBuckets::On, true, buckets, ok_req, bad).unwrap_err();
            assert!(err.to_string().contains("--decode-graph-buckets on:"), "{err:#}");
        }

        // Eligible + complete + aligned activates both Auto and On.
        assert!(resolve_decode_graph_buckets("test_family", DecodeGraphBuckets::Auto, true, buckets, ok_req, aligned)?);
        assert!(resolve_decode_graph_buckets("test_family", DecodeGraphBuckets::On, true, buckets, ok_req, aligned)?);
        Ok(())
    }

    #[test]
    fn padded_to_appends_masked_rows_and_validates_bounds() -> anyhow::Result<()> {
        use super::*;
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct MiniTables {
            positions: Vec<i64>,
            seq_first: Vec<i32>,
        }
        let base = MiniTables { positions: vec![10, 20], seq_first: vec![0, 1] };
        let same = padded_to(&base, 2, 2, true, |_, _| panic!("no reserve"), |_, _, _| panic!("no push"))?;
        assert_eq!(same, base);

        let mut reserved = 0usize;
        let padded = padded_to(
            &base, 2, 4, true,
            |out, extra| { reserved = extra; out.positions.reserve(extra); out.seq_first.reserve(extra); },
            |out, row, mask| { assert_eq!(mask.seq_first, row as i32); out.positions.push(mask.position); out.seq_first.push(mask.seq_first); },
        )?;
        assert_eq!(reserved, 2);
        assert_eq!(padded.positions, vec![10, 20, -1, -1]);
        assert_eq!(padded.seq_first, vec![0, 1, 2, 3]);

        assert!(padded_to(&base, 2, 1, true, |_, _| {}, |_, _, _| {}).is_err());
        assert!(padded_to(&base, 2, 4, false, |_, _| {}, |_, _, _| {}).is_err());
        Ok(())
    }

    #[test]
    fn exact_decode_rows_refuse_missing_and_narrow_attestations() {
        use serde_json::json;
        let (wide, at, narrow, missing, zero) = (json!({"exact_row_cap": 2147483647u64}),
            json!({"exact_row_cap": 64}), json!({"exact_row_cap": 24}), json!({}), json!({"exact_row_cap": 0}));
        super::check_exact_decode_rows([("router", &at), ("ffn", &wide)], 64).unwrap();
        for (name, geometry) in [("dsv4p_compressor_decode_c4", &narrow), ("old", &missing), ("zero", &zero)] {
            let error = super::check_exact_decode_rows([("router", &at), (name, geometry)], 64).unwrap_err();
            assert!(error.to_string().contains(name), "{error:#}");
        }
        super::check_exact_decode_rows([("compressor", &narrow)], 24).unwrap();
    }

    #[test]
    fn exact_prefill_rows_refuse_gemv_edges_and_missing_attestations() {
        use serde_json::json;
        // The static W8A16 projection and the chunked-at-every-size KDA core (#1023).
        let fixed = json!({"exact_row_cap": 4096, "decode_route_thresholds": [],
            "reduction": "canonical_fp8_static_w8a16"});
        let kda = json!({"exact_row_cap": 4096, "chunked_all_rows": true});
        super::check_exact_prefill_rows([("native_attention_n8192_k4096_m4096_static", &fixed),
            ("ling3_kda_core_m4096", &kda)], 4096).unwrap();
        // The row-tiled m4096 program: GEMV through 64 rows, then TMA.
        let tiled = json!({"decode_rows": 64, "reduction": "canonical_fp8_gemv64_w8a16", "max_rows": 4096});
        let error = super::check_exact_prefill_rows([("ok", &fixed), ("native_attention_n8192_k4096_m4096", &tiled)],
            4096).unwrap_err().to_string();
        assert!(error.contains("native_attention_n8192_k4096_m4096") && error.contains("GEMV edge at 64 rows"),
            "{error}");
        // A KDA core without the attestation, and one attesting less than its capacity.
        for geometry in [json!({"max_rows": 4096}), json!({"exact_row_cap": 64})] {
            let error = super::check_exact_prefill_rows([("ling3_kda_core_m4096", &geometry)], 4096).unwrap_err();
            assert!(error.to_string().contains("ling3_kda_core_m4096"), "{error:#}");
        }
    }

    #[test]
    fn bucketed_tail_capture_policy_defaults_outside_and_gates_live_inside() {
        use super::{BucketedTailCapturePolicy, LiveDecodeRequirements, LiveTailEvidence};
        assert_eq!(BucketedTailCapturePolicy::default(), BucketedTailCapturePolicy::ExactRowOutsideGraph);
        assert!(!BucketedTailCapturePolicy::ExactRowOutsideGraph.captures_in_bucketed_graph());
        assert!(BucketedTailCapturePolicy::LiveInsideGraph.captures_in_bucketed_graph());

        // Default ExactRowOutsideGraph needs no live-tail evidence.
        BucketedTailCapturePolicy::ExactRowOutsideGraph.validate("lm_head", None).unwrap();
        // LiveInsideGraph requires checked live requirements AND a bitwise gate reference.
        let ok_req = LiveDecodeRequirements::checked(Vec::new(), Vec::new());
        let ok_ev = LiveTailEvidence { requirements: &ok_req, bitwise_gate_ref: "glmf-299-phase2b" };
        BucketedTailCapturePolicy::LiveInsideGraph.validate("lm_head", Some(&ok_ev)).unwrap();

        let err = BucketedTailCapturePolicy::LiveInsideGraph.validate("drafter", None).unwrap_err();
        assert!(err.to_string().contains("LiveTailEvidence"), "{err:#}");

        let missing_req = LiveDecodeRequirements {
            ineligible: Vec::new(),
            missing: vec!["vocab_head_live".into()],
        };
        let bad_ops = LiveTailEvidence { requirements: &missing_req, bitwise_gate_ref: "gate-ok" };
        let err = BucketedTailCapturePolicy::LiveInsideGraph.validate("drafter", Some(&bad_ops)).unwrap_err();
        assert!(err.to_string().contains("*d_live_rows"), "{err:#}");

        let no_gate = LiveTailEvidence { requirements: &ok_req, bitwise_gate_ref: "  " };
        let err = BucketedTailCapturePolicy::LiveInsideGraph.validate("taps", Some(&no_gate)).unwrap_err();
        assert!(err.to_string().contains("spec == decode"), "{err:#}");
    }

    #[test]
    fn fault_engine_fatal_drain_policy_records_fault_without_aborting_process() {
        use std::sync::{Arc, Mutex};
        let recorded: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = recorded.clone();
        let policy = super::FatalDrainPolicy::FaultEngine(Arc::new(move |site, error| {
            sink.lock().unwrap().push((site.to_owned(), format!("{error:#}")));
        }));
        {
            let _guard = super::scope_fatal_drain_policy(policy);
            assert!(super::fatal_drain_checked(Ok(()), "sidecar ok"));
            assert!(!super::fatal_drain_checked(
                Err(anyhow::anyhow!("simulated cuda stream drain failure")),
                "sidecar lfm3 teardown"
            ));
        }
        let entries = recorded.lock().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].0, "sidecar lfm3 teardown");
        assert!(entries[0].1.contains("simulated cuda stream drain failure"));
    }

    #[test]
    fn fault_engine_drop_or_quarantine_skips_resource_drop_on_failed_drain_and_unwind() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc, Mutex,
        };

        struct Sentinel(Arc<AtomicUsize>);
        impl Drop for Sentinel {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        struct Wrapper {
            fail_drain: bool,
            resources: std::mem::ManuallyDrop<Sentinel>,
        }
        impl Drop for Wrapper {
            fn drop(&mut self) {
                let res = if self.fail_drain {
                    Err(anyhow::anyhow!("drain failed"))
                } else {
                    Ok(())
                };
                // SAFETY: called once in Drop with no further access to `resources`.
                unsafe {
                    super::drop_or_quarantine(&mut self.resources, res, "test wrapper teardown");
                }
            }
        }

        let faults: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = faults.clone();
        let policy = super::FatalDrainPolicy::FaultEngine(Arc::new(move |site, err| {
            sink.lock().unwrap().push(format!("{site}: {err:#}"));
        }));
        let _guard = super::scope_fatal_drain_policy(policy);

        // 1. Confirmed drain drops resources cleanly.
        let ok_drops = Arc::new(AtomicUsize::new(0));
        {
            let _w = Wrapper {
                fail_drain: false,
                resources: std::mem::ManuallyDrop::new(Sentinel(ok_drops.clone())),
            };
        }
        assert_eq!(ok_drops.load(Ordering::SeqCst), 1);
        assert!(faults.lock().unwrap().is_empty());

        // 2. Failed drain on normal drop records fault and quarantines (never drops Sentinel).
        let fail_drops = Arc::new(AtomicUsize::new(0));
        {
            let _w = Wrapper {
                fail_drain: true,
                resources: std::mem::ManuallyDrop::new(Sentinel(fail_drops.clone())),
            };
        }
        assert_eq!(fail_drops.load(Ordering::SeqCst), 0, "unproved resources must stay quarantined");
        assert_eq!(faults.lock().unwrap().len(), 1);

        // 3. Failed drain during panic unwind ALSO quarantines resources without freeing them!
        let unwind_drops = Arc::new(AtomicUsize::new(0));
        let unwind_drops_inner = unwind_drops.clone();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _w = Wrapper {
                fail_drain: true,
                resources: std::mem::ManuallyDrop::new(Sentinel(unwind_drops_inner)),
            };
            panic!("simulated worker panic before normal shutdown");
        }));
        assert!(panicked.is_err());
        assert_eq!(
            unwind_drops.load(Ordering::SeqCst),
            0,
            "unproved resources must stay quarantined on panic unwind too"
        );
        assert_eq!(faults.lock().unwrap().len(), 2);
    }
}
