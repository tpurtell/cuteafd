//! Paired routed execution, canonical routes and fused payloads on serialized rank streams.
use crate::shared::experts::exl3::execution::Exl3Modules;
use super::{
    ExchangeDtype, ExpertInput, FusedCombine, PartialDtype, RouteCheck, RouteIdentity, RouteSource,
    Routes, RtxExpertLayer, RtxShard, SharedHalf, routes::{LayerRoutes, SlotRouteChecks},
};
use crate::shared::{
    memory::HostAllocation,
    peer_split::{PeerExchange, RankDevice},
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{expert_usage::UsagePhase, CuteafdDeviceBuffer, CuteafdHostBuffer, F32Add, NativeLibrary};
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    ffi::c_void,
};
use crate::shared::memory::Tag;

/// Why a submission body's failure may stay local to its request (#1817).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recovery {
    /// Nothing of this step was queued on any device, peer or Spark link yet.
    BeforeSubmission,
    /// A host-side table gather or its staging admission timed out at the
    /// consumer, before that consumer queued anything. Earlier layers of the
    /// step may hold device-local work; only an owner set with no peer or
    /// Spark work in flight can drain it without terminal abort words.
    HostGather,
    /// Only ordered metadata copies may have been queued; no request state or
    /// peer/Spark submission has started.
    PackedMetadata,
}

/// The only request-local failure a submission body can raise. Any other
/// error reaching the boundary is terminal (see [`classify`]).
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct RecoverableStepError {
    pub kind: Recovery,
    message: String,
}

impl RecoverableStepError {
    pub fn new(kind: Recovery, message: impl Into<String>) -> Self {
        Self { kind, message: message.into() }
    }
}

/// Full submission boundary, including captured graph replays and caller-side
/// exchanges. Every body failure leaves as exactly one of these.
///
/// `Terminal`: shutdown published aborts before draining and retired the
/// engine. A failed drain may return only if the caller retains every queued
/// owner; callers without quarantine ownership must terminate in shutdown.
///
/// `Recoverable`: the family's cancel proved this step's queued work drained
/// and released its request-owned tickets; the engine keeps serving and the
/// caller releases only this request's placement.
#[derive(Debug, thiserror::Error)]
pub enum StepFailure {
    #[error("request failed; engine still serving: {cause:#}")]
    Recoverable {
        kind: Recovery,
        #[source]
        cause: anyhow::Error,
    },
    #[error("submission failed permanently: {cause:#}; {drain}")]
    Terminal {
        #[source]
        cause: anyhow::Error,
        drain: String,
    },
}

impl StepFailure {
    pub fn is_terminal(error: &anyhow::Error) -> bool {
        matches!(error.downcast_ref::<Self>(), Some(Self::Terminal { .. }))
    }
    pub fn is_recoverable(error: &anyhow::Error) -> bool {
        matches!(error.downcast_ref::<Self>(), Some(Self::Recoverable { .. }))
    }
}

/// The one classification point (#1817). Fail-safe: only the typed
/// request-local marker (or an inner submission that already recovered) is
/// recoverable. CUDA, peer, transport, drain, route-check (#1840
/// `RouteSourceChanged`) and every untyped error are terminal.
pub fn classify(cause: &anyhow::Error) -> Option<Recovery> {
    match cause.downcast_ref::<StepFailure>() {
        Some(StepFailure::Recoverable { kind, .. }) => Some(*kind),
        Some(StepFailure::Terminal { .. }) => None,
        // A live route-source flip means the ranks' arithmetic identity changed.
        None if cause.downcast_ref::<super::routes::RouteSourceChanged>().is_some() => None,
        None => cause.downcast_ref::<RecoverableStepError>().map(|marker| marker.kind),
    }
}

/// Families supply owners; this sequence is also exercised by CPU fault tests.
pub trait SubmissionOwners {
    fn abort_all(&mut self) -> Result<()>;
    fn drain_ranks(&mut self) -> Result<()>;
    fn quiesce_links(&mut self) -> Result<()>;
    fn drain_copies(&mut self) -> Result<()>;
    fn retire_graphs(&mut self) -> Result<()>;
    fn finish(&mut self, drained: bool);
}

pub struct Teardown<A, D, Q, C, R, F> {
    pub abort: A,
    pub ranks: D,
    pub links: Q,
    pub copies: C,
    pub graphs: R,
    pub finish: F,
}
impl<A, D, Q, C, R, F> SubmissionOwners for Teardown<A, D, Q, C, R, F>
where
    A: FnMut() -> Result<()>,
    D: FnMut() -> Result<()>,
    Q: FnMut() -> Result<()>,
    C: FnMut() -> Result<()>,
    R: FnMut() -> Result<()>,
    F: FnMut(bool),
{
    fn abort_all(&mut self) -> Result<()> {
        (self.abort)()
    }
    fn drain_ranks(&mut self) -> Result<()> {
        (self.ranks)()
    }
    fn quiesce_links(&mut self) -> Result<()> {
        (self.links)()
    }
    fn drain_copies(&mut self) -> Result<()> {
        (self.copies)()
    }
    fn retire_graphs(&mut self) -> Result<()> {
        (self.graphs)()
    }
    fn finish(&mut self, drained: bool) {
        (self.finish)(drained)
    }
}

pub fn teardown(owners: &mut impl SubmissionOwners) -> Result<()> {
    let mut failures = Vec::new();
    let aborted = match owners.abort_all() {
        Ok(()) => true,
        Err(error) => {
            failures.push(format!("abort publication: {error:#}"));
            false
        }
    };
    // Failed abort publication cannot safely unblock a missing producer.
    let compute = if aborted {
        match owners.drain_ranks() {
            Ok(()) => true,
            Err(error) => {
                failures.push(format!("rank drainage: {error:#}"));
                false
            }
        }
    } else {
        false
    };
    let quiesced = match owners.quiesce_links() {
        Ok(()) => true,
        Err(error) => {
            failures.push(format!("link quiescence: {error:#}"));
            false
        }
    };
    // Copy streams can depend on compute events; never drain an unproved dependency.
    if compute && quiesced {
        if let Err(error) = owners.drain_copies() {
            failures.push(format!("copy drainage: {error:#}"));
        }
    }
    if failures.is_empty() {
        if let Err(error) = owners.retire_graphs() {
            failures.push(format!("graph retirement: {error:#}"));
        }
    }
    owners.finish(failures.is_empty());
    ensure!(
        failures.is_empty(),
        "queued owners retained: {}",
        failures.join("; ")
    );
    Ok(())
}

struct SubmissionGuard<S: FnOnce() -> Result<()>>(Option<S>);
impl<S: FnOnce() -> Result<()>> SubmissionGuard<S> {
    fn shutdown(&mut self) -> Result<()> {
        self.0.take().expect("submission already retired")()
    }
}
impl<S: FnOnce() -> Result<()>> Drop for SubmissionGuard<S> {
    fn drop(&mut self) {
        if let Some(shutdown) = self.0.take() {
            // Cancellation/unwinding must obey the same owner contract as enqueue errors.
            if let Err(error) = shutdown() {
                tracing::error!(%error, "cancelled submission retains queued owners");
            }
        }
    }
}

/// Unforgeable, borrowed proof that a whole-submission teardown guard is live.
/// Executors cannot construct or retain it beyond the guarded body.
pub struct SubmissionScope<'a> {
    _guard: std::marker::PhantomData<&'a ()>,
}
impl<S: FnOnce() -> Result<()>> SubmissionGuard<S> {
    fn scope(&self) -> SubmissionScope<'_> {
        SubmissionScope {
            _guard: std::marker::PhantomData,
        }
    }
}

/// Terminal-only boundary: every body failure, including a request-local
/// marker, retires the engine. Owners that can prove request-local drainage
/// use [`submit_recoverable`].
pub fn submit<T>(
    require_live: impl FnOnce() -> Result<()>,
    shutdown: impl FnOnce() -> Result<()>,
    body: impl FnOnce() -> Result<T>,
) -> Result<T> {
    submit_scoped(require_live, shutdown, |_| body())
}

pub fn submit_scoped<T>(
    require_live: impl FnOnce() -> Result<()>,
    shutdown: impl FnOnce() -> Result<()>,
    body: impl FnOnce(&SubmissionScope<'_>) -> Result<T>,
) -> Result<T> {
    run_submission(require_live, None::<fn(Recovery) -> Result<()>>, shutdown, body)
}

/// As [`submit_scoped`], but a body failure [`classify`] marks request-local
/// first runs `cancel(kind)`: it must drain (or prove idle) every stream the
/// step queued on and drop the request's tickets, and must refuse a kind it
/// cannot prove for its owner set. Only then is the failure
/// [`StepFailure::Recoverable`]. A cancel error or panic escalates to the
/// terminal `shutdown`.
pub fn submit_recoverable<T>(
    require_live: impl FnOnce() -> Result<()>,
    cancel: impl FnOnce(Recovery) -> Result<()>,
    shutdown: impl FnOnce() -> Result<()>,
    body: impl FnOnce(&SubmissionScope<'_>) -> Result<T>,
) -> Result<T> {
    run_submission(require_live, Some(cancel), shutdown, body)
}

fn run_submission<T>(
    require_live: impl FnOnce() -> Result<()>,
    cancel: Option<impl FnOnce(Recovery) -> Result<()>>,
    shutdown: impl FnOnce() -> Result<()>,
    body: impl FnOnce(&SubmissionScope<'_>) -> Result<T>,
) -> Result<T> {
    require_live()?;
    let _in_flight = crate::shared::stack_dump::in_flight();
    let mut guard = SubmissionGuard(Some(shutdown));
    // Ends before `cancel` or `shutdown`, which may drain prefix copies.
    let step = crate::shared::prefix::copy_stream::engine_step();
    // Test-only (`shared::fault`): fail a recoverable boundary before its body
    // queues anything, exercising the same request-local path every adopter uses.
    let result = if cancel.is_some() && crate::shared::fault::fire(crate::shared::fault::Site::BeforeSubmission) {
        Err(RecoverableStepError::new(Recovery::BeforeSubmission,
            "injected failure before submission (dev fault hook)").into())
    } else {
        body(&guard.scope())
    };
    drop(step);
    let mut cause = match result {
        Ok(value) => {
            guard.0.take();
            return Ok(value);
        }
        Err(cause) => cause,
    };
    if let (Some(kind), Some(cancel)) = (classify(&cause), cancel) {
        tracing::warn!(error = %format!("{cause:#}"), ?kind,
            "request-local submission failure; draining this step's queued work");
        // The terminal guard stays armed: a panicking cancel still retires.
        match cancel(kind) {
            Ok(()) => {
                guard.0.take();
                if StepFailure::is_recoverable(&cause) { return Err(cause); }
                return Err(StepFailure::Recoverable { kind, cause }.into());
            }
            Err(error) => cause = cause.context(format!("request-local cancellation refused: {error:#}")),
        }
    }
    // Teardown may abort to retain unsafe-to-release owners. Preserve
    // the submission error before that fail-safe can hide its cause.
    tracing::error!(error = %format!("{cause:#}"), "submission failed; draining queued owners");
    let drain = match guard.shutdown() {
        Ok(()) => "queued streams drained; engine cannot be reused".to_string(),
        Err(error) => format!("queued owners retained: {error:#}"),
    };
    Err(StepFailure::Terminal { cause, drain }.into())
}

pub use cuteafd_loader_placement::serving_capacity::PackedRoutes;

/// Who publishes a layer's canonical routes (and, for a source-only router,
/// its FP8 K32 wire rows) to the peer.
#[derive(Debug, Clone, Copy)]
struct Broadcast {
    source: usize,
    wire: bool,
}

/// A complete routed owner on one stream, without peer routes or reduction storage.
pub struct Whole<'a, C = WholeCombine<'a>> {
    pub layers: Vec<usize>,
    backend: RefCell<Box<dyn RtxExpertLayer + 'a>>,
    add: C,
    device: i32,
    hidden: usize,
    max_rows: usize,
}

pub enum WholeCombine<'a> {
    Bf16(cuteafd_ffi::Bf16Add<'a>),
    F32(cuteafd_ffi::RtxTp2Combine<'a>),
    Compact(cuteafd_ffi::V41LocalExpertReducer<'a>),
}

impl<'a> Whole<'a> {
    pub fn new(library: &'a NativeLibrary, device: i32,
        backend: Box<dyn RtxExpertLayer + 'a>, hidden: usize, max_rows: usize) -> Result<Self> {
        Self::with_combine(library, device, backend, hidden, max_rows,
            cuteafd_loader_plan::plan::family::WholeExpertCombine::SumThenRound)
    }

    pub fn with_combine(library: &'a NativeLibrary, device: i32,
        backend: Box<dyn RtxExpertLayer + 'a>, hidden: usize, max_rows: usize,
        boundary: cuteafd_loader_plan::plan::family::WholeExpertCombine) -> Result<Self> {
        use cuteafd_loader_plan::plan::family::WholeExpertCombine;
        Self::bind(device, backend, hidden, max_rows, |dtype| Ok(match (dtype, boundary) {
            (PartialDtype::Bf16, _) => WholeCombine::Bf16(library.bf16_add()?),
            (PartialDtype::F32, WholeExpertCombine::SumThenRound) => WholeCombine::F32(library.rtx_tp2_combine()?),
            (PartialDtype::F32, WholeExpertCombine::RoundRoutedThenAdd) => WholeCombine::Compact(library.v41_local_expert_reducer()?),
        }))
    }

    /// FP32 routed sums, added to the shared output by the host functions of [`super::combine::host_kernels`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn on_host(library: &'a NativeLibrary, device: i32, backend: Box<dyn RtxExpertLayer + 'a>, hidden: usize, max_rows: usize) -> Result<Self> {
        use super::combine::host_kernels::{partial, sum};
        // SAFETY: each function touches exactly the elements its kernel would.
        Self::bind(device, backend, hidden, max_rows, |_| Ok(WholeCombine::F32(unsafe {
            cuteafd_ffi::RtxTp2Combine::from_host_kernels_for_tests(library, partial, sum, None, None) })))
    }

    pub fn uses_fp8_input(&self) -> bool { self.backend.borrow().uses_fp8_input() }
    pub fn group_rows(&self, rows: usize) -> Result<usize> { self.backend.borrow().group_rows(rows) }
    pub fn weight_read_bytes(&self) -> Result<usize> { self.backend.borrow().weight_read_bytes() }
    pub fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str) -> Result<()> { self.backend.try_borrow()?.allocation_receipts(inventory, name) }

    /// Resolves lazy backend capacities outside CUDA graph capture (#2544 / #2609).
    /// # Safety
    /// Input, routes, shared and output are live initialized buffers of `rows` rows on `stream`. `rows` are the most the
    /// backend is admitted for ([`super::prime_programs`]).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prime_whole(&self, input: ExpertInput, routes: Routes, rows: usize,
        shared: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer, stream: *mut c_void,
        library: &NativeLibrary) -> Result<()> {
        ensure!(rows > 0 && rows <= self.max_rows, "whole routed prime outside admitted extent");
        let mut backend = self.backend.try_borrow_mut()?;
        // SAFETY: startup operands are initialized and exclusively owned on this serialized stream.
        unsafe {
            super::prime_programs(&mut **backend, input, routes, rows, stream)?;
            let count = rows.checked_mul(self.hidden).context("whole routed prime output extent")?;
            match &self.add {
                WholeCombine::Bf16(add) => add.launch(CuteafdDeviceBuffer {
                    ptr: backend.output(), bytes: count * 2, device_id: self.device, flags: 0 },
                    shared, output, count, stream)?,
                WholeCombine::F32(add) => add.partial(backend.output().cast(), shared.ptr.cast(),
                    output.ptr, count, ExchangeDtype::Bf16, stream)?,
                WholeCombine::Compact(add) => add.finish(backend.output().cast(), shared.ptr.cast(),
                    output.ptr.cast(), u32::try_from(rows)?, true, stream)?,
            }
            library.cuda_stream_synchronize(stream)
        }
    }

    /// Whether the backend leaves BF16 routed sums that [`Self::enqueue`] adds to the
    /// shared output with one `bf16(routed + shared)` launch, so a caller may fuse that add.
    pub fn routed_bf16(&self) -> bool { matches!(self.add, WholeCombine::Bf16(_)) }

    /// [`Self::enqueue_phase`] without the shared add: the backend's BF16 routed sums of
    /// `rows` rows, which the caller adds as `bf16(routed + shared)` (#552 stage 3).
    /// # Safety
    /// As [`Self::enqueue`]; the returned rows stay valid on `stream` until the next
    /// enqueue on this owner, and the caller consumes them before then.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_routed(&self, phase: UsagePhase, layer: usize, rows: usize, input: ExpertInput,
        routes: Routes, stream: *mut c_void, abort: &mut dyn FnMut()) -> Result<CuteafdDeviceBuffer> {
        ensure!(rows > 0 && rows <= self.max_rows && self.layers.binary_search(&layer).is_ok(),
            "whole routed submission outside admitted extent");
        ensure!(self.routed_bf16(), "whole routed sums are not BF16; use enqueue");
        let bytes = rows.checked_mul(self.hidden).and_then(|count| count.checked_mul(2))
            .context("whole routed output extent")?;
        let mut backend = self.backend.try_borrow_mut()?;
        // SAFETY: forwarded caller obligations; the caller's add consumes the output in stream order.
        unsafe { backend.enqueue_phase(phase, layer, rows, input, routes, stream, abort)?; }
        Ok(CuteafdDeviceBuffer { ptr: backend.output(), bytes, device_id: self.device, flags: 0 })
    }

    /// # Safety
    /// Input, routes, shared and output are live on this device's serialized stream.
    /// Shared/output are disjoint from backend storage and retained through completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue(&self, layer: usize, rows: usize, input: ExpertInput,
        routes: Routes, shared: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer,
        stream: *mut c_void, abort: &mut dyn FnMut()) -> Result<()> {
        // SAFETY: forwarded caller obligations.
        unsafe { self.submit(None, layer, rows, input, routes, shared, output, stream, abort) }
    }

    /// [`Self::enqueue`] on the backend's `phase` program ([`RtxExpertLayer::enqueue_phase`]).
    /// # Safety
    /// As [`Self::enqueue`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_phase(&self, phase: UsagePhase, layer: usize, rows: usize, input: ExpertInput,
        routes: Routes, shared: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer,
        stream: *mut c_void, abort: &mut dyn FnMut()) -> Result<()> {
        // SAFETY: forwarded caller obligations.
        unsafe { self.submit(Some(phase), layer, rows, input, routes, shared, output, stream, abort) }
    }

    /// # Safety
    /// As [`Self::enqueue`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn submit(&self, phase: Option<UsagePhase>, layer: usize, rows: usize, input: ExpertInput,
        routes: Routes, shared: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer,
        stream: *mut c_void, abort: &mut dyn FnMut()) -> Result<()> {
        ensure!(rows > 0 && rows <= self.max_rows && self.layers.binary_search(&layer).is_ok(),
            "whole routed submission outside admitted extent");
        let count = rows.checked_mul(self.hidden).context("whole routed output extent")?;
        let mut backend = self.backend.try_borrow_mut()?;
        // SAFETY: the caller retains operands on this serialized stream; combine
        // consumes the result before any subsequent enqueue can reuse its scratch.
        unsafe {
            match phase {
                Some(phase) => backend.enqueue_phase(phase, layer, rows, input, routes, stream, abort)?,
                None => backend.enqueue(layer, rows, input, routes, stream, abort)?,
            }
            match &self.add {
                WholeCombine::Bf16(add) => add.launch(CuteafdDeviceBuffer {
                    ptr: backend.output(), bytes: count * 2, device_id: self.device, flags: 0 },
                    shared, output, count, stream),
                // Native EXL3 retains FP32 routed sums until the single BF16
                // shared+routed boundary; no conversion arena or extra rounding.
                WholeCombine::F32(add) => add.partial(backend.output().cast(), shared.ptr.cast(),
                    output.ptr, count, ExchangeDtype::Bf16, stream),
                WholeCombine::Compact(add) => add.finish(backend.output().cast(), shared.ptr.cast(),
                    output.ptr.cast(), u32::try_from(rows)?, true, stream),
            }
        }
    }
}

impl<'a, C> Whole<'a, C> {
    fn bind(device: i32, backend: Box<dyn RtxExpertLayer + 'a>, hidden: usize, max_rows: usize,
        combine: impl FnOnce(PartialDtype) -> Result<C>) -> Result<Self> {
        ensure!(backend.shard() == RtxShard::Whole && backend.device() == device
            && backend.partial_layout(max_rows)? == super::PartialLayout::Tokens,
            "whole routed owner requires device-local token sums");
        let layers = backend.layers().to_vec();
        ensure!(!layers.is_empty() && layers.windows(2).all(|pair| pair[0] < pair[1])
            && hidden > 0 && max_rows > 0, "invalid whole routed extent");
        let add = combine(backend.partial())?;
        Ok(Self { layers, backend: RefCell::new(backend), add, device, hidden, max_rows })
    }
}

/// A TP2 pair rank was stepped before [`Pair::prime`] resolved its lazy
/// backend capacities (#2544): that work could otherwise run inside a step
/// while the other GPU already spins on a peer wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("TP2 expert pair rank {rank} stepped before Pair::prime")]
pub struct UnprimedPair { pub rank: usize }

/// Which ranks completed [`Pair::prime`]; a step needs both, since either
/// rank's step can queue a wait on the other.
#[derive(Debug, Default)]
struct Primed([Cell<bool>; 2]);
impl Primed {
    fn mark(&self, rank: usize) { self.0[rank].set(true); }
    fn require(&self) -> Result<(), UnprimedPair> {
        match self.0.iter().position(|primed| !primed.get()) {
            Some(rank) => Err(UnprimedPair { rank }),
            None => Ok(()),
        }
    }
}

pub struct Pair<'a> {
    pub layers: Vec<usize>,
    /// How often a step calls each of `layers`.
    calls: Vec<usize>,
    primed: Primed,
    /// Input bytes per row a source broadcast carries (the backends' input
    /// dtype: FP8 K32 wire or BF16 rows); 0 when routes only.
    wire_row_bytes: usize,
    ranks: [RefCell<Box<dyn RtxExpertLayer + 'a>>; 2],
    pub combine: FusedCombine<'a>,
    add: F32Add<'a>,
    pub routes: PeerExchange<'a>,
    source: Cell<RouteSource>,
    /// Per-slot max-row pinned route copies per layer and call, allocated before a
    /// call's first peer wait and retained (never replaced) across units.
    checks: RefCell<Option<SlotRouteChecks<BTreeMap<usize, LayerRoutes<HostAllocation<'a>>>>>>,
    /// The unit each slot's live diagnostics belong to (`enqueue` knows only the slot).
    active: RefCell<Vec<Option<usize>>>,
    checking: Cell<bool>,
    lanes: usize,
    max_rows: usize,
    interval: usize,
    steps: Cell<usize>,
    library: &'a NativeLibrary,
    devices: [RankDevice; 2],
    topk: usize,
    hidden: usize,
    #[cfg(test)]
    peer_add_bf16: Option<
        unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, u64, *mut c_void) -> i32,
    >,
}

impl<'a> Pair<'a> {
    pub fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str) -> Result<()> {
        for (rank, backend) in self.ranks.iter().enumerate() {
            backend.try_borrow()?.allocation_receipts(inventory, &format!("{name}.rank.{rank}"))?;
        }
        for (rank, key, buffer) in self.routes.allocation_buffers() {
            inventory.device(&format!("{name}.routes.rank.{rank}.{key}"), buffer)?;
        }
        if let Some((address, bytes)) = self.routes.diagnostic_host_backing()? {
            inventory.host_backing(&format!("{name}.routes.ordinals"), address, bytes)?;
        }
        inventory.host(&format!("{name}.active"), &*self.active.try_borrow()?)?;
        if let Some(checks) = self.checks.try_borrow()?.as_ref() {
            for (slot, layers) in checks.allocation_storage().enumerate() {
                for (layer, routes) in layers {
                    for (call, ranks) in routes.calls().iter().enumerate() {
                        let again = if call == 0 { String::new() } else { format!(".call.{call}") };
                        for (rank, host) in ranks.iter().enumerate() {
                            inventory.pinned(&format!("{name}.checks.{slot}.{layer}{again}.{rank}"), host.buffer)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        library: &'a NativeLibrary,
        devices: [RankDevice; 2],
        ranks: [Box<dyn RtxExpertLayer + 'a>; 2],
        hidden: usize,
        topk: usize,
        max_rows: usize,
        decode_rows: usize,
        lanes: usize,
        exchange: ExchangeDtype,
    ) -> Result<Self> {
        Self::new_with_wire(library, devices, ranks, hidden, topk, max_rows, decode_rows, lanes, exchange, false)
    }

    /// As [`Self::new`]; with `wire`, each route slot also holds `max_rows`
    /// input rows in the backends' input dtype (FP8 K32 wire or BF16), so a
    /// layer whose router lives on one rank can publish its routes and input
    /// to the peer ([`Self::enqueue_from`]).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_wire(
        library: &'a NativeLibrary,
        devices: [RankDevice; 2],
        ranks: [Box<dyn RtxExpertLayer + 'a>; 2],
        hidden: usize,
        topk: usize,
        max_rows: usize,
        decode_rows: usize,
        lanes: usize,
        exchange: ExchangeDtype,
        wire: bool,
    ) -> Result<Self> {
        ensure!((1..=max_rows).contains(&decode_rows), "TP2 decode rows outside admission");
        let fp8 = ranks[0].uses_fp8_input();
        let wire_row_bytes = match (wire, fp8) { (false, _) => 0, (true, true) => hidden + hidden / 32, (true, false) => hidden * 2 };
        let layers = ranks[0].layers().to_vec();
        ensure!(
            !layers.is_empty() && layers.windows(2).all(|ids| ids[0] < ids[1])
                && layers == ranks[1].layers(),
            "TP2 ordered layer inventories differ"
        );
        // Either GPU may hold either half; the caller places them, and the sums stay in GPU order.
        let first = u8::from(ranks[0].shard() == RtxShard::Tp2 { rank: 1 });
        for (rank, backend) in ranks.iter().enumerate() {
            ensure!(
                backend.shard() == RtxShard::Tp2 { rank: first ^ rank as u8 }
                    && backend.device() == devices[rank].device
                    && backend.partial() == ranks[0].partial()
                    && backend.uses_fp8_input() == ranks[0].uses_fp8_input()
                    && (1..=max_rows).all(|rows| backend
                        .partial_layout(rows)
                        .is_ok_and(|layout| layout == super::PartialLayout::Tokens)),
                "TP2 rank {rank} shard/device/partial mismatch"
            );
        }
        ensure!(
            exchange == ExchangeDtype::Bf16 || ranks[0].partial() == PartialDtype::F32,
            "FP32 exchange requires FP32 routed partials"
        );
        let routes = PeerExchange::new_abortable(
            library,
            devices,
            2 * lanes,
            PackedRoutes::new(max_rows, topk).bytes + max_rows * wire_row_bytes,
            PackedRoutes::with_input_bytes(decode_rows, topk, wire_row_bytes),
        )?;
        for (rank, producer) in devices.into_iter().enumerate() {
            routes.require_cooperative_producer_stream(rank, producer)?;
        }
        let interval = std::env::var("CUTEAFD_ROUTE_CHECK")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()
            .context("CUTEAFD_ROUTE_CHECK must be a nonnegative step interval")?
            .unwrap_or(0);
        Ok(Self {
            calls: vec![1; layers.len()],
            layers,
            primed: Primed::default(),
            wire_row_bytes,
            ranks: ranks.map(RefCell::new),
            combine: FusedCombine::new(library, exchange)?,
            add: library.f32_add()?,
            routes,
            source: Cell::new(RouteSource::Replicated),
            checks: RefCell::new(None),
            active: RefCell::new(vec![None; lanes]),
            checking: Cell::new(false),
            lanes,
            max_rows,
            interval,
            steps: Cell::new(0),
            library,
            devices,
            topk,
            hidden,
            #[cfg(test)]
            peer_add_bf16: None,
        })
    }

    /// For a model that calls some layers more than once per step: how often it calls each of [`Self::layers`]. The
    /// route diagnostics then keep the routes of every call, and refuse a unit that makes another number of calls.
    pub fn set_calls(&mut self, calls: impl Fn(usize) -> usize) -> Result<()> {
        let calls: Vec<usize> = self.layers.iter().map(|&layer| calls(layer)).collect();
        ensure!(calls.iter().all(|&calls| calls > 0), "a step calls every TP2 layer at least once, not {calls:?} times");
        self.calls = calls;
        Ok(())
    }

    /// Check every `steps`-th call's routes, as `CUTEAFD_ROUTE_CHECK` does for a whole process.
    #[cfg(any(test, feature = "test-support"))]
    pub fn check_routes_every(&mut self, steps: usize) { self.interval = steps; }

    /// Sum partials with the host functions of [`super::combine::host_kernels`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn sum_on_host(&mut self) { (self.combine, self.add) = super::combine::host_kernels::load(self.library, self.combine.exchange); }

    pub fn partial(&self) -> PartialDtype {
        self.ranks[0].borrow().partial()
    }

    pub fn uses_fp8_input(&self) -> bool {
        self.ranks[0].borrow().uses_fp8_input()
    }

    pub fn group_rows(&self, rows: usize) -> Result<usize> {
        let group = self.ranks[0].borrow().group_rows(rows)?;
        ensure!(
            self.ranks[1].borrow().group_rows(rows)? == group,
            "installed TP2 ranks disagree on expert grouping"
        );
        Ok(group)
    }

    pub fn weight_read_bytes(&self) -> Result<usize> {
        let bytes = self
            .ranks
            .iter()
            .map(|rank| rank.borrow().weight_read_bytes())
            .collect::<Result<Vec<_>>>()?;
        Ok(*bytes.iter().max().context("installed TP2 ranks missing")?)
    }

    /// Starts a call's route diagnostics: whether this call checks (`force` or
    /// the CUTEAFD_ROUTE_CHECK interval). When it does, every slot's max-row
    /// pinned storage exists before the caller queues any peer wait; strict
    /// (forced) checks fail on a mismatch; live interval checks reject identity changes.
    pub fn start_checks(&self, force: bool) -> Result<bool> {
        let steps = self.steps.get() + 1;
        self.steps.set(steps);
        let check = force || (self.interval > 0 && steps % self.interval == 0);
        self.checking.set(check);
        if !check { return Ok(false); }
        let mut checks = self.checks.borrow_mut();
        // The previous span finished (drained) or failed terminally (the
        // submission teardown drained it), so its storage is released here,
        // before this call queues anything.
        ensure!(self.active.borrow().iter().all(Option::is_none), "undrained TP2 route diagnostics");
        let bytes = cuteafd_loader_glm5::placement::families::glm5::local_physical::route_check_bytes(self.max_rows, self.topk)?;
        let host = |rank| self.routes.on(rank, || HostAllocation::new(self.library, bytes, Tag::staging("experts/route-checks")));
        let storage = (0..self.lanes).map(|_| self.layers.iter().zip(&self.calls).map(|(&layer, &calls)| {
            Ok((layer, LayerRoutes::new((0..calls).map(|_| Ok([host(0)?, host(1)?])).collect::<Result<_>>()?)))
        }).collect::<Result<BTreeMap<_, _>>>()).collect::<Result<Vec<_>>>()?;
        *checks = Some(SlotRouteChecks::new(storage, force)?);
        Ok(true)
    }

    /// One unit's diagnostics on `slot` (its rows of every TP2 layer).
    pub fn begin_unit(&self, slot: usize, unit: usize, rows: usize) -> Result<()> {
        if !self.checking.get() { return Ok(()); }
        ensure!(rows <= self.max_rows, "route diagnostic rows {rows} exceed {}", self.max_rows);
        let mut checks = self.checks.borrow_mut();
        checks.as_mut().context("route diagnostics not started")?.begin(slot, unit, rows, true)?;
        *self.active.borrow_mut().get_mut(slot).context("route diagnostic slot")? = Some(unit);
        Ok(())
    }

    /// Drains both producer streams, then compares the unit's routes trimmed
    /// to its rows. Startup can select broadcast; live identity changes are errors.
    pub fn finish_unit(&self, slot: usize, unit: usize) -> Result<()> {
        if !self.checking.get() { return Ok(()); }
        let mut checks = self.checks.borrow_mut();
        let checks = checks.as_mut().context("route diagnostics not started")?;
        let topk = self.topk;
        let identity = checks.finish(slot, unit, |storage, rows| {
            for rank in 0..2 {
                // SAFETY: every producer of this unit's copies is already queued.
                self.routes.on(rank, || unsafe {
                    self.library.cuda_stream_synchronize(self.devices[rank].stream)
                })?;
            }
            let section = rows * topk * 4;
            let full = self.max_rows * topk * 4;
            for (&layer, routes) in storage.iter_mut() { routes.finish(layer)?; }
            Ok(storage.iter().flat_map(|(&layer, routes)| {
                routes.calls().iter().map(move |hosts| RouteCheck { layer, rows, topk,
                    ranks: hosts.each_ref().map(|h| {
                        let bytes = h.bytes();
                        [&bytes[..section], &bytes[full..full + section]].concat()
                    }) })
            }).collect())
        })?;
        *self.active.borrow_mut().get_mut(slot).context("route diagnostic slot")? = None;
        if let Some(identity) = identity { self.check_identity(&identity)?; }
        Ok(())
    }

    /// Ends a call's diagnostics; always called, also before propagating an
    /// executor error (strict checks reject a unit that never finished).
    pub fn finish_span(&self) -> Result<()> {
        if !self.checking.replace(false) { return Ok(()); }
        let checks = self.checks.borrow();
        checks.as_ref().context("route diagnostics not started")?.finish_span()
    }

    /// A single-pass call: each lane is one unit on its own slot.
    pub fn begin_checks(&self, rows: &[usize], force: bool) -> Result<()> {
        if !self.start_checks(force)? { return Ok(()); }
        for (lane, &rows) in rows.iter().enumerate() { self.begin_unit(lane, lane, rows)?; }
        Ok(())
    }

    pub fn checking(&self) -> bool {
        self.checking.get()
    }

    pub fn routes_replicated(&self) -> bool {
        self.source.get() == RouteSource::Replicated && !self.checking.get()
    }

    /// Completes a single-pass call's lanes, then its span.
    pub fn finish_checks(&self) -> Result<()> {
        if !self.checking.get() { return Ok(()); }
        let live = self.active.borrow().iter().enumerate()
            .filter_map(|(slot, unit)| unit.map(|unit| (slot, unit))).collect::<Vec<_>>();
        let result = live.into_iter().try_for_each(|(slot, unit)| self.finish_unit(slot, unit));
        let span = self.finish_span();
        result.and(span)
    }

    fn check_identity(&self, identity: &RouteIdentity) -> Result<()> {
        self.source.set(self.source.get().checked(identity, cuteafd_bench::context::readiness_s().is_some())?);
        tracing::info!(layers_checked = identity.layers_checked, rows_checked = identity.rows_checked,
            first_mismatch = ?identity.first_mismatch, source = ?self.source.get(), "RTX TP2 route identity");
        Ok(())
    }

    pub fn publish_route_source(&self) {
        cuteafd_bench::context::set_resolved("route-source", self.source.get().label());
    }

    /// Resolve all lazy backend capacities before either rank queues a peer wait.
    /// Required for both ranks: [`Self::enqueue`] refuses an unprimed pair.
    /// `shared` must be the kind of shared half the steps pass (a null BF16 one when the family adds its
    /// shared expert outside the pair), so startup priming loads the same kernels and exercises the same path.
    /// # Safety
    /// Input/routes of `rows` initialized rows, the most the backend is admitted for ([`super::prime_programs`]), are live
    /// on rank's drained startup stream; `shared`,
    /// its `sum` and `out` as in [`Self::enqueue`].
    pub unsafe fn prime(
        &self,
        rank: usize,
        input: ExpertInput,
        routes: Routes,
        rows: usize,
        shared: SharedHalf,
        out: *mut c_void,
    ) -> Result<()> {
        self.routes.on(rank, || {
            let mut backend = self.ranks[rank].borrow_mut();
            let stream = self.devices[rank].stream;
            // SAFETY: caller owns initialized startup buffers; no peer waits exist.
            unsafe {
                super::prime_programs(&mut **backend, input, routes, rows, stream)?;
                self.combine_output(&**backend, shared, out, rows, stream)?;
                self.library.cuda_stream_synchronize(stream)
            }
        })?;
        self.primed.mark(rank);
        Ok(())
    }

    unsafe fn combine_output(
        &self,
        backend: &dyn RtxExpertLayer,
        shared: SharedHalf,
        out: *mut c_void,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        // SAFETY: forwarded caller contract for whole-step combine.
        unsafe { self.combine_output_range(backend, shared, out, 0..rows, stream) }
    }

    unsafe fn combine_output_range(
        &self,
        backend: &dyn RtxExpertLayer,
        shared: SharedHalf,
        out: *mut c_void,
        range: std::ops::Range<usize>,
        stream: *mut c_void,
    ) -> Result<()> {
        let rows = range.end.saturating_sub(range.start);
        ensure!(range.start < range.end && range.end <= self.max_rows, "empty TP2 combine output");
        let count = rows
            .checked_mul(self.hidden)
            .context("TP2 combine element count overflow")?;
        let elem_off = range.start
            .checked_mul(self.hidden)
            .context("TP2 combine element offset overflow")?;
        ensure!(count > 0, "empty TP2 combine output");
        let out_off = elem_off
            .checked_mul(self.combine.exchange.element_bytes())
            .context("TP2 combine output offset overflow")?;
        let out_slice = if out.is_null() { std::ptr::null_mut() } else { out.wrapping_byte_add(out_off) };
        // SAFETY: backend output and caller's shared/output buffers are disjoint and stream-ordered.
        unsafe {
            match (backend.partial(), shared) {
                (PartialDtype::F32, SharedHalf::Bf16(shared)) => {
                    let routed = backend.output();
                    let routed_slice = if routed.is_null() { std::ptr::null() } else { routed.cast::<f32>().add(elem_off) };
                    let shared_slice = if shared.is_null() { std::ptr::null() } else { shared.add(elem_off) };
                    self.combine.partial(
                        routed_slice,
                        shared_slice,
                        out_slice,
                        rows,
                        self.hidden,
                        stream,
                    )
                }
                (PartialDtype::Bf16, SharedHalf::Bf16(shared)) if shared.is_null() => {
                    ensure!(
                        self.combine.exchange == ExchangeDtype::Bf16,
                        "BF16 routed partials require BF16 exchange"
                    );
                    let bytes = count
                        .checked_mul(2)
                        .context("TP2 combine byte count overflow")?;
                    let routed = backend.output();
                    ensure!(
                        !routed.is_null() && !out_slice.is_null(),
                        "TP2 BF16 combine buffer is null"
                    );
                    let byte_off = elem_off
                        .checked_mul(2)
                        .context("TP2 combine byte offset overflow")?;
                    let device_id = backend.device();
                    let dst = CuteafdDeviceBuffer {
                        ptr: out_slice,
                        bytes,
                        device_id,
                        flags: 0,
                    };
                    let src = CuteafdDeviceBuffer {
                        ptr: routed.wrapping_byte_add(byte_off),
                        bytes,
                        device_id,
                        flags: 0,
                    };
                    crate::shared::memory::device::copy_device_ordered(
                        self.library,
                        dst,
                        src,
                        bytes,
                        stream,
                    )
                }
                (PartialDtype::Bf16, SharedHalf::Bf16(shared)) => {
                    ensure!(
                        self.combine.exchange == ExchangeDtype::Bf16,
                        "BF16 routed partials require BF16 exchange"
                    );
                    let byte_off = elem_off
                        .checked_mul(2)
                        .context("TP2 combine byte offset overflow")?;
                    self.peer_add_bf16(
                        backend.output().wrapping_byte_add(byte_off),
                        shared.add(elem_off).cast(),
                        out_slice,
                        count,
                        stream,
                    )
                }
                (PartialDtype::F32, SharedHalf::F32 { half, sum }) => {
                    let f32_off = elem_off
                        .checked_mul(4)
                        .context("TP2 FP32 combine offset overflow")?;
                    let f32_bytes = count
                        .checked_mul(4)
                        .context("TP2 FP32 combine byte count overflow")?;
                    ensure!(
                        f32_off.checked_add(f32_bytes).is_some_and(|end| end <= half.bytes),
                        "TP2 FP32 shared half slice exceeds buffer"
                    );
                    let routed = CuteafdDeviceBuffer {
                        ptr: backend.output().wrapping_byte_add(f32_off),
                        bytes: f32_bytes,
                        device_id: backend.device(),
                        flags: 0,
                    };
                    let half_slice = CuteafdDeviceBuffer {
                        ptr: half.ptr.wrapping_byte_add(f32_off),
                        bytes: f32_bytes,
                        ..half
                    };
                    let sum_slice = if self.combine.exchange == ExchangeDtype::Bf16 {
                        ensure!(
                            f32_off.checked_add(f32_bytes).is_some_and(|end| end <= sum.bytes),
                            "TP2 FP32 combine scratch slice exceeds buffer"
                        );
                        CuteafdDeviceBuffer {
                            ptr: sum.ptr.wrapping_byte_add(f32_off),
                            bytes: f32_bytes,
                            ..sum
                        }
                    } else {
                        sum
                    };
                    self.combine.partial_f32(&self.add, routed, half_slice, sum_slice, out_slice, rows, self.hidden, stream)
                }
                (PartialDtype::Bf16, SharedHalf::F32 { half, .. }) => {
                    let bf16_off = elem_off
                        .checked_mul(2)
                        .context("TP2 BF16 routed combine offset overflow")?;
                    let f32_off = elem_off
                        .checked_mul(4)
                        .context("TP2 FP32 shared combine offset overflow")?;
                    let f32_bytes = count
                        .checked_mul(4)
                        .context("TP2 FP32 shared combine byte count overflow")?;
                    ensure!(
                        f32_off.checked_add(f32_bytes).is_some_and(|end| end <= half.bytes),
                        "TP2 FP32 shared half slice exceeds buffer"
                    );
                    // FP32 addition is commutative: `partial(arg0_f32, arg1_bf16, out)` computes
                    // `dtype(FP32(shared_f32) + FP32(routed_bf16))` with at most one rounding to
                    // the exchange dtype (`Bf16` or `F32`).
                    self.combine.partial(
                        half.ptr.wrapping_byte_add(f32_off).cast(),
                        backend.output().wrapping_byte_add(bf16_off).cast(),
                        out_slice,
                        rows,
                        self.hidden,
                        stream,
                    )
                }
            }
        }
    }

    unsafe fn peer_add_bf16(
        &self,
        a: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        count: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        #[cfg(test)]
        if let Some(add) = self.peer_add_bf16 {
            let status = unsafe { add(a, b, out, count as u64, stream) };
            ensure!(
                status == 0,
                "BF16 add of {count} elements failed with CUDA error {status}"
            );
            return Ok(());
        }
        // SAFETY: forwarded caller contract.
        unsafe { self.library.peer_add_bf16(a, b, out, count, stream) }
    }

    /// Enqueue -> combine consumes shared backend scratch before another lane can reuse it.
    /// # Safety
    /// Inputs/routes/shared/payload are live on rank's stream, sized for rows, with disjoint output.
    /// An FP32 half's `sum` ([`SharedHalf::F32`]) doesn't overlap the payload, the inputs or anything
    /// else in use, stays at its address across graph replays, and may be used again only after the
    /// payload's rounding to BF16 in stream order.
    /// abort publishes all family exchanges; the caller drains on failure before releasing owners.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue(
        &self,
        rank: usize,
        layer: usize,
        lane: usize,
        rows: usize,
        input: ExpertInput,
        routes: Routes,
        scratch: CuteafdDeviceBuffer,
        shared: SharedHalf,
        out: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<()> {
        let broadcast = (self.source.get() == RouteSource::Broadcast).then_some(Broadcast { source: 0, wire: false });
        // SAFETY: forwarded unchanged; the caller upholds this function's contract.
        unsafe { self.enqueue_with(false, rank, layer, lane, rows, input, routes, scratch, shared, out, broadcast, None, abort) }
    }

    /// [`Self::enqueue`] for a prefill step, on the backends' prefill programs.
    /// # Safety
    /// As [`Self::enqueue`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_prefill(&self, rank: usize, layer: usize, lane: usize, rows: usize, input: ExpertInput,
        routes: Routes, scratch: CuteafdDeviceBuffer, shared: SharedHalf, out: *mut c_void,
        abort: &mut dyn FnMut()) -> Result<()> {
        let broadcast = (self.source.get() == RouteSource::Broadcast).then_some(Broadcast { source: 0, wire: false });
        // SAFETY: forwarded unchanged; the caller upholds this function's contract.
        unsafe { self.enqueue_with(true, rank, layer, lane, rows, input, routes, scratch, shared, out, broadcast, None, abort) }
    }

    /// Like [`Self::enqueue_prefill`], but runs the elementwise combine in row blocks (`blocks`,
    /// partitioning `0..rows`) and invokes `on_block(block_index, range)` right after each
    /// block's combine is queued on `rank`'s stream so a copy stream can push each completed
    /// block while the remaining blocks combine (#955). The routed backend still executes once
    /// over all `rows` so expert weights are never re-read.
    /// # Safety
    /// As [`Self::enqueue`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_blocked(
        &self,
        rank: usize,
        layer: usize,
        lane: usize,
        rows: usize,
        input: ExpertInput,
        routes: Routes,
        scratch: CuteafdDeviceBuffer,
        shared: SharedHalf,
        out: *mut c_void,
        blocks: &[std::ops::Range<usize>],
        on_block: &mut dyn FnMut(usize, std::ops::Range<usize>) -> Result<()>,
        abort: &mut dyn FnMut(),
    ) -> Result<()> {
        ensure!(
            !blocks.is_empty()
                && blocks[0].start == 0
                && blocks.iter().all(|r| r.start < r.end)
                && blocks.windows(2).all(|w| w[0].end == w[1].start)
                && blocks.last().is_some_and(|r| r.end == rows),
            "TP2 blocked combine ranges must contiguously partition 0..{rows}, got {blocks:?}"
        );
        let broadcast = (self.source.get() == RouteSource::Broadcast).then_some(Broadcast { source: 0, wire: false });
        // SAFETY: forwarded unchanged; the caller upholds this function's contract.
        unsafe { self.enqueue_with(true, rank, layer, lane, rows, input, routes, scratch, shared, out, broadcast, Some((blocks, on_block)), abort) }
    }

    /// As [`Self::enqueue`], for a layer whose router, routes and input rows
    /// exist only on `source`: the source packs routes and input into its
    /// `scratch` and pushes them over the peer exchange (device-driven, no host
    /// hop); the peer waits, then runs its half on the received rows.
    /// # Safety
    /// As [`Self::enqueue`]. On the peer, `input` and `routes` are ignored; on
    /// the source, `input` is in the backends' input dtype and `scratch` holds
    /// `PackedRoutes` plus the input rows. Requires a pair built with
    /// [`Self::new_with_wire`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_from(
        &self,
        rank: usize,
        source: usize,
        layer: usize,
        lane: usize,
        rows: usize,
        input: ExpertInput,
        routes: Routes,
        scratch: CuteafdDeviceBuffer,
        shared: SharedHalf,
        out: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<()> {
        ensure!(source < 2 && self.wire_row_bytes > 0, "source broadcast needs a wire-capable pair");
        // SAFETY: forwarded unchanged; the caller upholds this function's contract.
        unsafe { self.enqueue_with(false, rank, layer, lane, rows, input, routes, scratch, shared, out,
            Some(Broadcast { source, wire: true }), None, abort) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn enqueue_with(
        &self,
        prefill: bool,
        rank: usize,
        layer: usize,
        lane: usize,
        rows: usize,
        mut input: ExpertInput,
        mut routes: Routes,
        scratch: CuteafdDeviceBuffer,
        shared: SharedHalf,
        out: *mut c_void,
        broadcast: Option<Broadcast>,
        blocked: Option<(&[std::ops::Range<usize>], &mut dyn FnMut(usize, std::ops::Range<usize>) -> Result<()>)>,
        abort: &mut dyn FnMut(),
    ) -> Result<()> {
        // Refused before queuing anything: no wait or push exists to abort.
        self.primed.require()?;
        let mut aborted = false;
        let mut abort_once = || {
            if !aborted {
                aborted = true;
                abort();
            }
        };
        let result = self.routes.on(rank, || {
            let stream = self.devices[rank].stream;
            let packed = PackedRoutes::new(rows, self.topk);
            // A source broadcast's peer has no routes of its own to check.
            let receives = broadcast.is_some_and(|b| b.wire && b.source != rank);
            let unit = if self.checking.get() && !receives { self.active.borrow().get(lane).copied().flatten() } else { None };
            if let Some(unit) = unit {
                let mut checks = self.checks.borrow_mut();
                let storage = checks.as_mut().context("route diagnostics not started")?
                    .storage(lane, unit)?.context("route diagnostics disabled for a live unit")?;
                let host = storage.get_mut(&layer).context("route diagnostics omit a TP2 layer")?.next(rank)?.buffer;
                ensure!(rows <= self.max_rows, "route diagnostic row count exceeds its storage");
                let full = self.max_rows * self.topk * 4;
                // SAFETY: the slot's pinned storage is retained (never replaced)
                // until finish_unit drains both producer streams.
                unsafe {
                    self.library.copy_d2h_host_buffer_async(
                        host,
                        CuteafdDeviceBuffer {
                            ptr: routes.ids,
                            bytes: packed.section,
                            ..scratch
                        },
                        packed.section,
                        stream,
                    )?;
                    // Weights at the fixed max-row offset; finish trims both sections.
                    self.library.copy_d2h_host_buffer_async(
                        CuteafdHostBuffer {
                            ptr: host.ptr.cast::<u8>().add(full).cast(),
                            bytes: packed.section,
                            ..host
                        },
                        CuteafdDeviceBuffer {
                            ptr: routes.weights,
                            bytes: packed.section,
                            ..scratch
                        },
                        packed.section,
                        stream,
                    )?;
                }
            }
            if let Some(Broadcast { source, wire }) = broadcast {
                let at = 2 * lane + layer % 2;
                let wire_bytes = if wire { rows * self.wire_row_bytes } else { 0 };
                let extent = packed.bytes + wire_bytes;
                if rank == source {
                    ensure!(
                        extent <= scratch.bytes,
                        "router scratch cannot pack canonical routes"
                    );
                    // SAFETY: logits are consumed; aligned canonical sections fit this rank's scratch.
                    unsafe {
                        self.library
                            .cuda_zero_bytes_async(scratch, packed.bytes, stream)?;
                        self.library.copy_d2d_async(
                            scratch,
                            CuteafdDeviceBuffer {
                                ptr: routes.ids,
                                bytes: packed.section,
                                ..scratch
                            },
                            packed.section,
                            stream,
                        )?;
                        self.library.copy_d2d_async(
                            CuteafdDeviceBuffer {
                                ptr: scratch.ptr.cast::<u8>().add(packed.weights).cast(),
                                bytes: packed.section,
                                ..scratch
                            },
                            CuteafdDeviceBuffer {
                                ptr: routes.weights,
                                bytes: packed.section,
                                ..scratch
                            },
                            packed.section,
                            stream,
                        )?;
                        if wire {
                            let rows_ptr = match input {
                                ExpertInput::Fp8K32(rows) | ExpertInput::Bf16(rows) => rows,
                            };
                            ensure!(matches!(input, ExpertInput::Fp8K32(_)) == self.uses_fp8_input(),
                                "source broadcast input differs from the backends' input dtype");
                            self.library.copy_d2d_async(
                                CuteafdDeviceBuffer {
                                    ptr: scratch.ptr.cast::<u8>().add(packed.bytes).cast(),
                                    bytes: wire_bytes,
                                    ..scratch
                                },
                                CuteafdDeviceBuffer { ptr: rows_ptr, bytes: wire_bytes, ..scratch },
                                wire_bytes,
                                stream,
                            )?;
                        }
                    }
                    self.routes.push(source, at, scratch.ptr, extent)?;
                } else {
                    self.routes.wait(rank, at)?;
                    let received = self.routes.recv(rank, at)?;
                    // SAFETY: the source published the packed canonical sections (and
                    // wire rows) before this stream's wait.
                    routes = Routes {
                        ids: received,
                        weights: unsafe { received.cast::<u8>().add(packed.weights).cast() },
                    };
                    if wire {
                        // SAFETY: as above; the input rows follow the packed routes.
                        let rows = unsafe { received.cast::<u8>().add(packed.bytes).cast() };
                        input = if self.uses_fp8_input() { ExpertInput::Fp8K32(rows) } else { ExpertInput::Bf16(rows) };
                    }
                }
            }
            let mut backend = self.ranks[rank].borrow_mut();
            // SAFETY: caller owns stream-ordered input/routes/shared/payload; combine consumes scratch now.
            unsafe {
                if prefill { backend.enqueue_phase(UsagePhase::Prefill, layer, rows, input, routes, stream, &mut abort_once)?; }
                else { backend.enqueue(layer, rows, input, routes, stream, &mut abort_once)?; }
                match blocked {
                    None => self.combine_output(&**backend, shared, out, rows, stream)?,
                    Some((blocks, on_block)) => {
                        for (index, range) in blocks.iter().enumerate() {
                            self.combine_output_range(&**backend, shared, out, range.clone(), stream)?;
                            on_block(index, range.clone())?;
                        }
                    }
                }
            }
            if let Some(Broadcast { source, .. }) = broadcast {
                let at = 2 * lane + layer % 2;
                // A publication is not consumption: the source must not overwrite
                // canonical rows until the peer's backend has finished reading them.
                if rank == source {
                    self.routes.wait(source, at)?;
                } else {
                    self.routes.signal(rank, at)?;
                }
            }
            Ok(())
        });
        if result.is_err() {
            abort_once();
        }
        result
    }
}

/// Device-scoped immutable routed weights. Cloning this factory never clones
/// scratch, output storage, events or native launch slots.
#[derive(Clone)]
pub enum OwnerWeights<'a> {
    Native(super::native::NativeTp2Weights<'a>),
    Exl3(super::exl3::Exl3Tp2Weights<'a>),
}
impl<'a> OwnerWeights<'a> {
    pub fn device(&self) -> crate::shared::memory::device::Device<'a> {
        match self {
            Self::Native(w) => w.device(),
            Self::Exl3(w) => w.device(),
        }
    }
    pub fn layers(&self) -> &[usize] {
        match self {
            Self::Native(w) => w.layers(),
            Self::Exl3(w) => w.layers(),
        }
    }
    pub fn uses_bf16_input(&self) -> bool {
        matches!(self, Self::Native(w) if w.uses_bf16_input())
    }
    pub fn max_rows(&self) -> usize {
        match self {
            Self::Native(w) => w.max_rows(),
            Self::Exl3(w) => w.max_rows(),
        }
    }
    /// The same resident weights admitted at `max_rows` (one load serves the
    /// prefill arena at the unit cap and the decode lanes at their width).
    pub fn with_max_rows(&self, max_rows: usize) -> Result<Self> {
        Ok(match self {
            Self::Native(w) => Self::Native(w.with_max_rows(max_rows)?),
            Self::Exl3(w) => Self::Exl3(w.with_max_rows(max_rows)?),
        })
    }
    fn execution(&self, modules: Option<Vec<Exl3Modules<'a>>>) -> Result<OwnerExecution<'a>> {
        Ok(match self {
            Self::Native(w) => {
                ensure!(modules.is_none(), "native owner received EXL3 modules");
                OwnerExecution::Native(w.execution()?)
            }
            Self::Exl3(w) => OwnerExecution::Exl3(w.execution_with_modules(modules)?),
        })
    }
    pub fn immutable_exl3_weights(&self) -> Result<super::exl3::Exl3Tp2Weights<'a>> {
        match self {
            Self::Exl3(w) => Ok(w.clone()),
            Self::Native(_) => anyhow::bail!("immutable EXL3 weights unavailable on native TP2 owner"),
        }
    }
}

enum OwnerExecution<'a> {
    Native(super::native::NativeTp2<'a>),
    Exl3(super::exl3::Exl3Tp2<'a>),
}
impl<'a> OwnerExecution<'a> {
    fn backend(&self) -> &dyn RtxExpertLayer {
        match self {
            Self::Native(e) => e,
            Self::Exl3(e) => e,
        }
    }
    fn backend_mut(&mut self) -> &mut dyn RtxExpertLayer {
        match self {
            Self::Native(e) => e,
            Self::Exl3(e) => e,
        }
    }
    fn bytes_per_expert(&self, layer: usize) -> Result<usize> {
        match self {
            Self::Native(e) => e.bytes_per_expert(layer),
            Self::Exl3(e) => e.bytes_per_expert(layer),
        }
    }
    fn allocation(&self) -> &crate::shared::memory::device::Allocation<'a> {
        match self {
            Self::Native(e) => e.allocation(),
            Self::Exl3(e) => e.allocation(),
        }
    }
    fn immutable_exl3_weights(&self) -> Result<super::exl3::Exl3Tp2Weights<'a>> {
        match self {
            Self::Exl3(e) => Ok(e.immutable_weights()),
            Self::Native(_) => anyhow::bail!("immutable EXL3 weights unavailable on native TP2 execution"),
        }
    }
}

pub struct OwnerInputs<'s, 'a> {
    pub input: CuteafdDeviceBuffer,
    pub ids: CuteafdDeviceBuffer,
    pub weights: CuteafdDeviceBuffer,
    pub producer: &'s crate::shared::memory::device::Stream<'a>,
}

struct OwnerRank<'a> {
    ready: crate::shared::memory::device::Event<'a>,
    timing: Option<[crate::shared::memory::device::Event<'a>; 2]>,
    execution: OwnerExecution<'a>,
    // Last: an execution that failed to record its completion drains this stream itself.
    stream: crate::shared::memory::device::Stream<'a>,
}
impl Drop for OwnerRank<'_> {
    fn drop(&mut self) {
        // Launch owners and immutable weights are released only after their work.
        self.stream.drain_or_abort("owner expert rank");
    }
}

/// The loader and admission share the same arithmetic/output selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnerPolicy<'p> {
    Native {
        selection: super::RtxSelectionPolicy,
        output: super::native::NativeOutputPolicy,
        nvfp4: bool,
    },
    Exl3 {
        package: &'p std::path::Path,
        selection: super::RtxSelectionPolicy,
        prefill: crate::shared::experts::exl3::execution::Exl3Prefill,
    },
}
impl<'p> OwnerPolicy<'p> {
    pub fn native(library: &NativeLibrary, nvfp4: bool) -> Result<Self> {
        Ok(Self::native_for(nvfp4, library.v41_tp2_expert_reducer()?.supports_route_sums()))
    }
    fn native_for(nvfp4: bool, route_sums: bool) -> Self {
        Self::Native {
            selection: if nvfp4 { super::RtxSelectionPolicy::FirstCapacity }
                else { super::RtxSelectionPolicy::CanonicalDecode },
            output: if nvfp4 || !route_sums { super::native::NativeOutputPolicy::KernelPlanes }
                else { super::native::NativeOutputPolicy::TokenSums },
            nvfp4,
        }
    }
    pub fn exl3(package: &'p std::path::Path, prefill: crate::shared::experts::exl3::execution::Exl3Prefill) -> Self {
        Self::Exl3 { package, selection: super::RtxSelectionPolicy::CanonicalDecode, prefill }
    }
    /// The widest partial a rank of this policy hands its owner. Native kernels may
    /// publish one plane per route at some capacities; EXL3 always sums per token.
    fn widest_partial(self, geometry: cuteafd_core::ExpertGeometry) -> super::PartialLayout {
        match self {
            Self::Native { .. } => super::PartialLayout::Routes { topk: geometry.topk as usize },
            Self::Exl3 { .. } => super::PartialLayout::Tokens,
        }
    }
}

pub struct OwnerPair<'a> {
    reductions: [super::combine::OwnerReduce<'a>; 2],
    ranks: [OwnerRank<'a>; 2],
    bf16_input: bool,
    max_rows: u32,
    geometry: cuteafd_core::ExpertGeometry,
}
impl<'a> OwnerPair<'a> {
    /// Exact per-GPU arena requests for the policy used to load the weights.
    pub fn device_bytes_for(library: &NativeLibrary, capacity: u32,
        geometry: cuteafd_core::ExpertGeometry, policy: OwnerPolicy<'_>) -> Result<usize> {
        let backend = match policy {
            OwnerPolicy::Native { selection, output, nvfp4 } =>
                super::native::NativeTp2::allocation_sizes_for_format(library,
                    capacity as usize, selection, output, nvfp4)?,
            OwnerPolicy::Exl3 { package, selection, prefill } =>
                super::exl3::Exl3Tp2::allocation_sizes_for_selection_aligned(package,
                    geometry.hidden as usize, capacity as usize,
                    cuteafd_core::Exl3RowPolicy::for_geometry(geometry), selection,
                    super::exl3::Exl3Tp2::input_format_for(geometry),
                    prefill,
                    crate::shared::experts::exl3::execution::Exl3WorkspaceAlign::for_rtx_geometry(geometry))?,
        };
        Self::allocation_sizes(backend, capacity, geometry, policy.widest_partial(geometry))?.into_iter()
            .try_fold(0usize, |sum, n| sum.checked_add(n).context("owner arena overflow"))
    }
    fn allocation_sizes(backend: [usize; 2], capacity: u32,
        geometry: cuteafd_core::ExpertGeometry, widest: super::PartialLayout) -> Result<[usize; 4]> {
        let reduce = super::combine::OwnerReduce::allocation_sizes(capacity, geometry, widest)?;
        Ok([backend[0], backend[1], reduce[0], reduce[1]])
    }

    pub fn new(
        weights: [OwnerWeights<'a>; 2],
        max_rows: u32,
        geometry: cuteafd_core::ExpertGeometry,
        timing: bool,
    ) -> Result<Self> {
        Self::with_modules(weights, max_rows, geometry, timing, [None, None])
    }

    pub fn with_modules(
        weights: [OwnerWeights<'a>; 2], max_rows: u32,
        geometry: cuteafd_core::ExpertGeometry, timing: bool,
        mut modules: [Option<Vec<Exl3Modules<'a>>>; 2],
    ) -> Result<Self> {
        use crate::shared::memory::device::{Event, Stream};
        let devices = [weights[0].device(), weights[1].device()];
        cuteafd_ffi::V41Tp2ExpertReducer::require_owner_geometry(geometry)?;
        ensure!(
            geometry == cuteafd_core::expert_geometry(),
            "owner geometry differs from installed expert geometry"
        );
        // Its scratch is planned from one package ([`OwnerPolicy::Exl3`]).
        ensure!(
            weights.iter().all(|weight| !matches!(weight, OwnerWeights::Exl3(weights) if weights.expert_packages() != 1)),
            "an owner pair runs one expert package for all its layers"
        );
        ensure!(
            weights
                .iter()
                .all(|weight| weight.max_rows() == max_rows as usize),
            "owner pair must equal admitted rank capacity"
        );
        ensure!(
            (1..=4096).contains(&max_rows)
                && weights[0].layers() == weights[1].layers()
                && weights[0].uses_bf16_input() == weights[1].uses_bf16_input(),
            "owner pair layer/input contract differs"
        );
        let widest = match (&weights[0], &weights[1]) {
            (OwnerWeights::Native(_), OwnerWeights::Native(_)) =>
                super::PartialLayout::Routes { topk: geometry.topk as usize },
            (OwnerWeights::Exl3(_), OwnerWeights::Exl3(_)) => super::PartialLayout::Tokens,
            _ => anyhow::bail!("owner pair mixes native and EXL3 ranks"),
        };
        let mut make_rank = |rank: usize| -> Result<OwnerRank<'a>> {
            let execution = weights[rank].execution(modules[rank].take())?;
            ensure!(
                execution.backend().shard() == RtxShard::Tp2 { rank: rank as u8 },
                "owner pair rank identity differs"
            );
            Ok(OwnerRank {
                stream: Stream::new(devices[rank])?,
                ready: Event::new(devices[rank])?,
                timing: timing
                    .then(|| {
                        Ok::<_, anyhow::Error>([
                            Event::timing(devices[rank])?,
                            Event::timing(devices[rank])?,
                        ])
                    })
                    .transpose()?,
                execution,
            })
        };
        Ok(Self {
            reductions: [
                super::combine::OwnerReduce::new(
                    devices,
                    super::Combine::OwnerReduce { owner: 0 },
                    max_rows,
                    geometry,
                    widest,
                )?,
                super::combine::OwnerReduce::new(
                    devices,
                    super::Combine::OwnerReduce { owner: 1 },
                    max_rows,
                    geometry,
                    widest,
                )?,
            ],
            ranks: [make_rank(0)?, make_rank(1)?],
            bf16_input: weights[0].uses_bf16_input(),
            max_rows,
            geometry,
        })
    }

    pub fn uses_bf16_input(&self) -> bool {
        self.bf16_input
    }

    pub fn layers(&self) -> &[usize] {
        self.ranks[0].execution.backend().layers()
    }

    pub fn rank_stream(&self, rank: usize) -> &crate::shared::memory::device::Stream<'a> {
        &self.ranks[rank].stream
    }

    pub fn fitq2_swap_target(
        &self,
        card: usize,
        layer: usize,
    ) -> Result<Option<crate::shared::experts::cache::Fitq2LayerDeviceTarget>> {
        ensure!(card < 2, "owner pair card {card} outside 0..2");
        self.ranks[card].execution.backend().fitq2_swap_target(layer)
    }

    pub fn immutable_exl3_weights(&self, card: usize) -> Result<super::exl3::Exl3Tp2Weights<'a>> {
        ensure!(card < 2, "owner pair card {card} outside 0..2");
        self.ranks[card].execution.immutable_exl3_weights()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn rank_output(&self, rank: usize) -> CuteafdDeviceBuffer {
        self.ranks[rank].execution.allocation().buffer
    }

    /// # Safety
    /// Each rank input remains complete and immutable through completion or
    /// cancellation drainage. Deferred callers retain all buffers until their
    /// enclosing chain completes; lanes never share execution state.
    pub async unsafe fn execute(
        &mut self,
        phase: cuteafd_ffi::expert_usage::UsagePhase,
        layer: usize,
        rows: u32,
        owner: usize,
        inputs: [OwnerInputs<'_, 'a>; 2],
    ) -> Result<CuteafdDeviceBuffer> {
        ensure!(
            owner < 2 && (1..=self.max_rows).contains(&rows),
            "invalid owner pair rows/owner"
        );
        struct Drain<'s, 'a> {
            ranks: &'s mut [OwnerRank<'a>; 2],
            complete: bool,
        }
        impl Drop for Drain<'_, '_> {
            fn drop(&mut self) {
                if !self.complete {
                    for rank in self.ranks.iter() {
                        rank.stream.drain_or_abort("cancelled owner expert rank");
                    }
                }
            }
        }
        let mut drain = Drain {
            ranks: &mut self.ranks,
            complete: false,
        };
        for (rank, input) in drain.ranks.iter_mut().zip(inputs) {
            ensure!(
                rank.stream.device.id == input.producer.device.id
                    && std::ptr::eq(rank.stream.device.library, input.producer.device.library),
                "owner pair input producer differs"
            );
            let geometry = self.geometry;
            let input_width = geometry.hidden as usize * if self.bf16_input { 2 } else { 33 };
            let input_width = if self.bf16_input {
                input_width
            } else {
                input_width / 32
            };
            for (buffer, width) in [
                (input.input, input_width),
                (input.ids, geometry.topk as usize * 4),
                (input.weights, geometry.topk as usize * 4),
            ] {
                ensure!(
                    !buffer.ptr.is_null()
                        && buffer.device_id == rank.stream.device.id
                        && buffer.bytes >= rows as usize * width,
                    "owner pair input device/extent differs"
                );
            }
            rank.ready.record(input.producer)?;
            let device = rank.stream.device;
            // SAFETY: both event and serialized stream are owned by this lane;
            // the outer guard drains already enqueued ranks on partial failure.
            device.run(|| unsafe {
                device
                    .library
                    .cuda_stream_wait_event(rank.stream.raw, rank.ready.raw)
            })?;
            // No peer waits in these rank launch streams; the reduction joins them later.
            if let Some([start, _]) = &mut rank.timing {
                start.record(&rank.stream)?;
            }
            let values = if self.bf16_input {
                ExpertInput::Bf16(input.input.ptr)
            } else {
                ExpertInput::Fp8K32(input.input.ptr)
            };
            // SAFETY: extents/devices were checked and the caller retains inputs;
            // the guard drains this lane's launch streams on partial failure.
            unsafe {
                rank.execution.backend_mut().enqueue_phase(
                    phase, layer,
                    rows as usize,
                    values,
                    Routes {
                        ids: input.ids.ptr,
                        weights: input.weights.ptr,
                    },
                    rank.stream.raw,
                    &mut || {},
                )?;
            }
            if let Some([_, end]) = &mut rank.timing {
                end.record(&rank.stream)?;
            }
        }
        let local = &drain.ranks[owner];
        let remote = &drain.ranks[1 - owner];
        let dtype = local.execution.backend().partial();
        let layout = local.execution.backend().partial_layout(rows as usize)?;
        ensure!(
            dtype == remote.execution.backend().partial()
                && layout == remote.execution.backend().partial_layout(rows as usize)?,
            "owner pair partial contracts differ"
        );
        // SAFETY: rank outputs and streams remain borrowed through reduction drainage.
        let output = unsafe {
            self.reductions[owner]
                .reduce(
                    local.execution.allocation(),
                    remote.execution.allocation(),
                    &local.stream,
                    &remote.stream,
                    rows,
                    dtype,
                    layout,
                )
                .await?
        };
        for rank in drain.ranks.iter() {
            if let Some([start, end]) = &rank.timing {
                // Deferred reduction only orders submission. Diagnostic reads
                // wait for the end event, which also completes the preceding start.
                // SAFETY: both events are retained on this rank's owning device.
                let gpu_ms = rank.stream.device.run(|| unsafe {
                    let library = rank.stream.device.library;
                    library.cuda_event_synchronize(end.raw)?;
                    library.cuda_event_elapsed_ms(start.raw, end.raw)
                })?;
                tracing::debug!(target: "cuteafd::timing", layer, rows, gpu=rank.stream.device.id,
                    gpu_us=gpu_ms * 1000.0, bytes_per_expert=rank.execution.bytes_per_expert(layer)?,
                    "TP2 routed rank GPU execution");
            }
        }
        drain.complete = true;
        Ok(output)
    }
}

#[cfg(any(test, feature = "test-support"))]
pub struct TestSubmission<'a> {
    pub events: Vec<&'static str>,
    pub live: bool,
    pub skip: Option<&'static str>,
    schedule: Option<&'a crate::shared::peer_split::order::Schedule>,
}
#[cfg(any(test, feature = "test-support"))]
impl<'a> TestSubmission<'a> {
    pub fn new(schedule: Option<&'a crate::shared::peer_split::order::Schedule>) -> Self {
        Self {
            events: Vec::new(),
            live: true,
            skip: None,
            schedule,
        }
    }
    fn phase(&mut self, name: &'static str, previous: Option<&str>) -> Result<()> {
        if self.skip == Some(name) {
            return Ok(());
        }
        ensure!(
            previous.is_none() || self.events.last().copied() == previous,
            "{name} ran without its required predecessor {previous:?}"
        );
        self.events.push(name);
        Ok(())
    }
    pub fn require_live(&self) -> Result<()> {
        ensure!(self.live, "retired engine");
        Ok(())
    }
    pub fn verify_retired(&self) -> Result<()> {
        ensure!(
            !self.live
                && self.events == ["abort", "ranks", "quiesce", "copies", "graphs", "finish"],
            "incomplete production teardown: {:?}",
            self.events
        );
        Ok(())
    }
}
#[cfg(any(test, feature = "test-support"))]
impl SubmissionOwners for TestSubmission<'_> {
    fn abort_all(&mut self) -> Result<()> {
        self.live = false;
        self.phase("abort", None)
    }
    fn drain_ranks(&mut self) -> Result<()> {
        self.phase("ranks", Some("abort"))?;
        if let Some(schedule) = self.schedule {
            crate::shared::peer_split::order::check_terminal(
                schedule,
                self.events.contains(&"abort"),
            )
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        }
        Ok(())
    }
    fn quiesce_links(&mut self) -> Result<()> {
        self.phase("quiesce", Some("ranks"))
    }
    fn drain_copies(&mut self) -> Result<()> {
        self.phase("copies", Some("quiesce"))
    }
    fn retire_graphs(&mut self) -> Result<()> {
        self.phase("graphs", Some("copies"))
    }
    fn finish(&mut self, drained: bool) {
        if drained {
            self.events.push("finish");
        } else {
            self.events.push("retain");
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn unprimed_pair_cannot_be_stepped() {
        let primed = super::Primed::default();
        assert_eq!(primed.require(), Err(super::UnprimedPair { rank: 0 }));
        primed.mark(0);
        assert_eq!(primed.require(), Err(super::UnprimedPair { rank: 1 }));
        primed.mark(1);
        assert_eq!(primed.require(), Ok(()));
        // Every step entry funnels through the refusal before any peer operation.
        let source = include_str!("pair.rs");
        let with = source.split("    unsafe fn enqueue_with(").nth(1).unwrap().split("\n    }\n}").next().unwrap();
        let refusal = with.find("self.primed.require()?").expect("enqueue refuses an unprimed pair");
        assert!(["self.routes.on(", "self.routes.push(", "self.routes.wait(", "backend.enqueue("]
            .iter().all(|call| with.find(call).is_some_and(|at| refusal < at)));
        for entry in ["    pub unsafe fn enqueue(\n", "    pub unsafe fn enqueue_from(\n"] {
            let body = source.split(entry).nth(1).unwrap().split("\n    }\n").next().unwrap();
            assert!(body.contains("self.enqueue_with("), "{entry}");
        }
        let prime = source.split("    pub unsafe fn prime(").nth(1).unwrap().split("\n    }\n").next().unwrap();
        assert!(prime.contains("self.primed.mark(rank)"));
    }

    /// One routed half on host memory. It drains its stream first, as a kernel there reads only what
    /// earlier work left, so routes another rank pushed have landed.
    struct HostHalf<'a> { rank: u8, output: crate::shared::memory::device::Allocation<'a> }
    const HIDDEN: usize = 32;
    const TOPK: usize = 2;
    const ROWS: usize = 64;

    /// `rows x HIDDEN` routed values of one rank from its input rows, expert ids and weights.
    fn routed(rank: usize, layer: usize, input: &[f32], ids: &[u32], weights: &[f32]) -> Vec<f32> {
        input.iter().enumerate().map(|(i, x)| (0..TOPK).map(|k| {
            let route = i / HIDDEN * TOPK + k;
            weights[route] * x * (ids[route] as usize + layer + 3 * rank + 1) as f32
        }).sum()).collect()
    }

    /// # Safety
    /// `pointer` holds `count` initialized values.
    unsafe fn read<T: Copy>(pointer: *const std::ffi::c_void, count: usize) -> Vec<T> {
        unsafe { std::slice::from_raw_parts(pointer.cast(), count) }.to_vec()
    }

    impl super::RtxExpertLayer for HostHalf<'_> {
        fn shard(&self) -> super::RtxShard { super::RtxShard::Tp2 { rank: self.rank } }
        fn partial(&self) -> super::PartialDtype { super::PartialDtype::F32 }
        fn uses_fp8_input(&self) -> bool { false }
        fn layers(&self) -> &[usize] { &[4, 5] }
        fn device(&self) -> i32 { self.output.device.id }
        fn workspace_bytes(&self) -> usize { self.output.buffer.bytes }
        fn output(&self) -> *mut std::ffi::c_void { self.output.buffer.ptr }
        unsafe fn enqueue(&mut self, layer: usize, rows: usize, input: super::ExpertInput, routes: super::Routes,
            stream: *mut std::ffi::c_void, _: &mut dyn FnMut()) -> anyhow::Result<()> {
            let super::ExpertInput::Bf16(input) = input else { anyhow::bail!("the host half reads BF16 rows") };
            // SAFETY: the fixture's device memory is host memory; the caller's planes hold `rows` rows.
            let out = unsafe {
                self.output.device.library.cuda_stream_synchronize(stream)?;
                let input: Vec<f32> = read::<u16>(input, rows * HIDDEN).into_iter().map(super::super::combine::host_kernels::f32_of).collect();
                routed(usize::from(self.rank), layer, &input, &read(routes.ids, rows * TOPK), &read(routes.weights, rows * TOPK))
            };
            // SAFETY: the output holds ROWS rows.
            unsafe { std::ptr::copy_nonoverlapping(out.as_ptr(), self.output.buffer.ptr.cast(), out.len()) };
            Ok(())
        }
    }

    type Ran = std::rc::Rc<std::cell::RefCell<Vec<(super::UsagePhase, usize, usize)>>>;

    /// A host half that binds a decode and a prefill program for each of `sets`, and notes the steps it runs: phase, layer, rows.
    struct TwoSets<'a> { half: HostHalf<'a>, sets: Vec<usize>, ran: Ran }

    impl super::RtxExpertLayer for TwoSets<'_> {
        fn shard(&self) -> super::RtxShard { self.half.shard() }
        fn partial(&self) -> super::PartialDtype { self.half.partial() }
        fn uses_fp8_input(&self) -> bool { self.half.uses_fp8_input() }
        fn layers(&self) -> &[usize] { self.half.layers() }
        fn prime_layers(&self) -> Vec<usize> { self.sets.clone() }
        fn prime_steps(&self, rows: usize) -> Vec<(super::UsagePhase, usize)> {
            vec![(super::UsagePhase::Decode, 3), (super::UsagePhase::Prefill, rows)]
        }
        fn device(&self) -> i32 { self.half.device() }
        fn workspace_bytes(&self) -> usize { self.half.workspace_bytes() }
        fn output(&self) -> *mut std::ffi::c_void { self.half.output() }
        unsafe fn enqueue(&mut self, _: usize, _: usize, _: super::ExpertInput, _: super::Routes, _: *mut std::ffi::c_void,
            _: &mut dyn FnMut()) -> anyhow::Result<()> { anyhow::bail!("startup must name each step's phase") }
        unsafe fn enqueue_phase(&mut self, phase: super::UsagePhase, layer: usize, rows: usize, input: super::ExpertInput,
            routes: super::Routes, stream: *mut std::ffi::c_void, abort: &mut dyn FnMut()) -> anyhow::Result<()> {
            self.ran.borrow_mut().push((phase, layer, rows));
            // SAFETY: the caller's contract, forwarded.
            unsafe { self.half.enqueue(layer, rows, input, routes, stream, abort) }
        }
    }

    /// Startup runs every step of every set of programs a half binds, in the step's own phase, not only those of its first
    /// layer: a second set would otherwise be launched for the first time while the other GPU waits.
    #[test]
    fn startup_runs_every_set_of_programs_of_a_half() -> anyhow::Result<()> {
        use super::*;
        use crate::shared::memory::device::{Allocation, Device, Stream};
        use std::{cell::RefCell, rc::Rc};
        for sets in [vec![4], vec![4, 5]] {
            let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
            let library = fixture.load()?;
            for id in 0..2 { fixture.configure_memory(&library, id, 1 << 28)?; }
            fixture.configure_device_flags(&library, 0)?;
            fixture.peer_ordering_model(&library)?;
            let devices = [0, 1].map(|id| Device { library: &library, id });
            let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
            let peers = [0, 1].map(|rank| RankDevice { device: devices[rank].id, stream: streams[rank].raw });
            let plane = |rank: usize, bytes| Allocation::new(devices[rank], bytes, crate::shared::memory::TEST);
            let ran = [0, 1].map(|_| Rc::new(RefCell::new(Vec::new())));
            let half = |rank: usize| -> Result<Box<dyn RtxExpertLayer + '_>> {
                Ok(Box::new(TwoSets { half: HostHalf { rank: rank as u8, output: plane(rank, ROWS * HIDDEN * 4)? }, sets: sets.clone(),
                    ran: ran[rank].clone() })) };
            let mut pair = devices[0].run(|| Pair::new(&library, peers, [half(0)?, half(1)?], HIDDEN, TOPK, ROWS, ROWS, 1, ExchangeDtype::F32))?;
            pair.sum_on_host();
            // Per rank: input, ids, weights, shared half, sum scratch, final sum; zeros will do.
            let planes = [0, 1].map(|rank| [HIDDEN * 2, TOPK * 4, TOPK * 4, HIDDEN * 4, HIDDEN * 4, HIDDEN * 4].map(|row| plane(rank, ROWS * row).unwrap()));
            for rank in 0..2 {
                for plane in &planes[rank] { devices[rank].run(|| library.copy_h2d(plane.buffer, &vec![0; plane.buffer.bytes]))?; }
                let at = |plane: usize| planes[rank][plane].buffer.ptr;
                // SAFETY: initialized maximum-row planes on idle streams.
                unsafe { pair.prime(rank, ExpertInput::Bf16(at(0)), Routes { ids: at(1), weights: at(2) }, ROWS,
                    SharedHalf::F32 { half: planes[rank][3].buffer, sum: planes[rank][4].buffer }, at(5))?; }
                let expected: Vec<_> = sets.iter().flat_map(|&layer| [(UsagePhase::Decode, layer, 3), (UsagePhase::Prefill, layer, ROWS)]).collect();
                assert_eq!(*ran[rank].borrow(), expected, "rank {rank} with sets {sets:?}");
            }
        }
        Ok(())
    }

    /// A pair's real route checks, broadcast, payloads and sums over both links, with host memory for both
    /// GPUs and host functions for the experts and the three sum kernels. A strict check refuses different
    /// routes; a startup check moves both ranks to rank 0's. Neither accepts a unit with fewer calls than announced.
    #[test]
    fn different_routes_are_refused_by_a_strict_check_and_replaced_by_a_startup_check() -> anyhow::Result<()> {
        use super::*;
        use super::super::combine::host_kernels::{bf16_of, f32_of};
        use crate::shared::memory::device::{Allocation, Device, Stream};
        let bytes = |values: &[u32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let x: Vec<u16> = (0..ROWS * HIDDEN).map(|i| bf16_of((i % 13) as f32 / 8.0 - 0.7)).collect();
        let values: Vec<f32> = x.iter().map(|&bits| f32_of(bits)).collect();
        let ids: Vec<u32> = (0..ROWS * TOPK).map(|i| (i * 7 % 11) as u32).collect();
        let weights: Vec<f32> = (0..ROWS * TOPK).map(|i| 0.1 + (i % 5) as f32 / 7.0).collect();
        let shared = [0.3f32, 1.7].map(|scale| (0..ROWS * HIDDEN).map(|i| (i % 17) as f32 * scale / 9.0).collect::<Vec<_>>());
        // The last two announce a second call of layer 4 that neither rank makes, or that only rank 0 makes.
        for (link, calls) in [(ExchangeDtype::F32, None), (ExchangeDtype::Bf16, None), (ExchangeDtype::F32, Some([1, 1])),
            (ExchangeDtype::F32, Some([2, 1]))] {
            let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
            let library = fixture.load()?;
            for id in 0..2 { fixture.configure_memory(&library, id, 1 << 28)?; }
            fixture.configure_device_flags(&library, 0)?; // As the native allocator.
            fixture.peer_ordering_model(&library)?;
            let devices = [0, 1].map(|id| Device { library: &library, id });
            let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
            let peers = [0, 1].map(|rank| RankDevice { device: devices[rank].id, stream: streams[rank].raw });
            let plane = |rank: usize, bytes| Allocation::new(devices[rank], bytes, crate::shared::memory::TEST);
            let half = |rank: usize| -> Result<Box<dyn RtxExpertLayer + '_>> {
                Ok(Box::new(HostHalf { rank: rank as u8, output: plane(rank, ROWS * HIDDEN * 4)? })) };
            let mut pair = devices[0].run(|| Pair::new(&library, peers, [half(0)?, half(1)?], HIDDEN, TOPK, ROWS, ROWS, 1, link))?;
            pair.sum_on_host();
            pair.check_routes_every(1);
            if calls.is_some() { pair.set_calls(|layer| if layer == 4 { 2 } else { 1 })?; }
            let exchange = devices[0].run(|| PeerExchange::new_abortable(&library, peers, 1, ROWS * HIDDEN * 4, ROWS * HIDDEN * 4))?;
            // Per rank: input, ids, weights, shared half, sum scratch, payload, route scratch, final sum.
            let planes = [0, 1].map(|rank| [HIDDEN * 2, TOPK * 4, TOPK * 4, HIDDEN * 4, HIDDEN * 4, HIDDEN * 4, TOPK * 8 + 32, HIDDEN * 2]
                .map(|row| plane(rank, ROWS * row).unwrap()));
            let write = |rank: usize, at: usize, bytes: &[u8]| devices[rank].run(|| library.copy_h2d(planes[rank][at].buffer, bytes));
            for rank in 0..2 {
                write(rank, 0, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
                write(rank, 1, &bytes(&ids))?;
                write(rank, 2, &bytes(&weights.iter().map(|v| v.to_bits()).collect::<Vec<_>>()))?;
                write(rank, 3, &bytes(&shared[rank].iter().map(|v| v.to_bits()).collect::<Vec<_>>()))?;
            }
            let at = |rank: usize, plane: usize| planes[rank][plane].buffer.ptr;
            let half = |rank: usize| SharedHalf::F32 { half: planes[rank][3].buffer, sum: planes[rank][4].buffer };
            let routes = |rank: usize| Routes { ids: at(rank, 1), weights: at(rank, 2) };
            for rank in 0..2 {
                // SAFETY: initialized maximum-row planes on idle streams.
                unsafe { pair.prime(rank, ExpertInput::Bf16(at(rank, 0)), routes(rank), ROWS, half(rank), at(rank, 5))?; }
            }
            // Both ranks' halves, then both pushes, waits and sums: each rank's payload and sum as bytes.
            let step = |layer: usize, rows: usize| -> Result<[[Vec<u8>; 2]; 2]> {
                for rank in 0..2 {
                    // SAFETY: live disjoint planes; the streams drain before they are read or rewritten.
                    unsafe { pair.enqueue(rank, layer, 0, rows, ExpertInput::Bf16(at(rank, 0)), routes(rank), planes[rank][6].buffer,
                        half(rank), at(rank, 5), &mut || ())?; }
                }
                let sent = pair.combine.payload_bytes(rows, HIDDEN);
                for rank in 0..2 { exchange.push(rank, 0, at(rank, 5), sent)?; }
                for rank in 0..2 { exchange.wait(rank, 0)?; }
                for stream in &streams { stream.drain()?; }
                let mut out = [(); 2].map(|_| [vec![0; sent], vec![0; rows * HIDDEN * 2]]);
                for rank in 0..2 {
                    let received = exchange.recv(rank, 0)?;
                    let (first, second) = if rank == 0 { (at(0, 5), received) } else { (received, at(1, 5)) };
                    // SAFETY: both payloads have landed.
                    unsafe { pair.combine.sum(first, second, at(rank, 7).cast(), rows, HIDDEN, streams[rank].raw)?; }
                    for (bytes, plane) in out[rank].iter_mut().zip([5, 7]) { streams[rank].copy_d2h(bytes, planes[rank][plane].buffer)?; }
                }
                Ok(out)
            };
            // What both GPUs must send and hold with rank 0's routes.
            let expected = |layer: usize, rows: usize| {
                let exact = [0, 1].map(|rank| routed(rank, layer, &values[..rows * HIDDEN], &ids, &weights).into_iter()
                    .zip(&shared[rank]).map(|(r, s)| r + s).collect::<Vec<f32>>());
                let sent = exact.map(|half| half.into_iter().map(|v| if link == ExchangeDtype::F32 { v } else { f32_of(bf16_of(v)) }).collect::<Vec<_>>());
                let total: Vec<u8> = sent[0].iter().zip(&sent[1]).flat_map(|(a, b)| bf16_of(a + b).to_le_bytes()).collect();
                sent.map(|half| [half.iter().flat_map(|v| if link == ExchangeDtype::F32 { v.to_le_bytes().to_vec() }
                    else { bf16_of(*v).to_le_bytes().to_vec() }).collect::<Vec<u8>>(), total.clone()])
            };
            if let Some(calls) = calls {
                pair.begin_checks(&[ROWS], false)?;
                for layer in [4, 5] { step(layer, ROWS)?; }
                for rank in 0..2 { for _ in 1..calls[rank] {
                    // SAFETY: live disjoint planes on a drained stream.
                    unsafe { pair.enqueue(rank, 4, 0, ROWS, ExpertInput::Bf16(at(rank, 0)), routes(rank), planes[rank][6].buffer,
                        half(rank), at(rank, 5), &mut || ())?; }
                } }
                let refused = pair.finish_checks().unwrap_err().to_string();
                assert!(refused.contains("expects 2 calls of expert layer 4")
                    && refused.contains(&format!("rank 0 queued {} and rank 1 queued {}", calls[0], calls[1])), "{refused}");
                continue;
            }
            for rows in 1..=ROWS {
                pair.begin_checks(&[rows], true)?;
                let got = [step(4, rows)?, step(5, rows)?];
                pair.finish_checks()?;
                assert!(got == [expected(4, rows), expected(5, rows)], "{link:?}, {rows} rows");
            }
            // Other routes on rank 1: the checked step still ran on them; every later one runs on rank 0's.
            write(1, 1, &bytes(&ids.iter().map(|id| id + 1).collect::<Vec<_>>()))?;
            pair.begin_checks(&[ROWS], false)?;
            assert!(pair.checking() && pair.source.get() == RouteSource::Replicated);
            let differing = step(4, ROWS)?;
            step(5, ROWS)?;
            pair.finish_checks()?;
            assert!(differing[1][0] != expected(4, ROWS)[1][0], "{link:?}: rank 1 ran on its own routes");
            assert!(!pair.checking() && pair.source.get() == RouteSource::Broadcast);
            for rows in [1, 7, ROWS] { for layer in [4, 5] {
                assert!(step(layer, rows)? == expected(layer, rows), "{link:?}, {rows} rows after the fallback");
            } }
            // A strict check compares the ranks' own routes and ends the run.
            pair.begin_checks(&[ROWS], true)?;
            for layer in [4, 5] { step(layer, ROWS)?; }
            let refused = pair.finish_checks().unwrap_err().to_string();
            assert!(refused.contains("route mismatch in unit 0, slot 0, layer 4, row 0"), "{refused}");
        }
        Ok(())
    }

    #[test]
    fn owner_rank_outlives_a_failed_completion_record() -> anyhow::Result<()> {
        use crate::shared::{experts::rtx::exl3::{assert_drains_before_stream_destruction, Exl3Tp2},
            memory::device::{Device, Event, Stream}};
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let execution = super::OwnerExecution::Exl3(Exl3Tp2::failed_record_for_test(device, stream.raw)?);
        let rank = super::OwnerRank { stream, ready: Event::new(device)?, timing: None, execution };
        assert_drains_before_stream_destruction(&fixture, rank)
    }

    #[test]
    fn whole_executor_binds_nonzero_native_f32_and_bf16_prefixes() -> anyhow::Result<()> {
        use super::*;
        struct Backend(PartialDtype, super::super::PartialLayout);
        impl RtxExpertLayer for Backend {
            fn shard(&self) -> RtxShard { RtxShard::Whole }
            fn partial(&self) -> PartialDtype { self.0 }
            fn partial_layout(&self, _: usize) -> Result<super::super::PartialLayout> { Ok(self.1) }
            fn uses_fp8_input(&self) -> bool { true }
            fn layers(&self) -> &[usize] { &[3, 4] }
            fn device(&self) -> i32 { 0 }
            fn workspace_bytes(&self) -> usize { 4096 }
            fn output(&self) -> *mut c_void { std::ptr::null_mut() }
            unsafe fn enqueue(&mut self, _: usize, _: usize, _: ExpertInput, _: Routes,
                _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> { unreachable!() }
        }
        for dtype in [PartialDtype::F32, PartialDtype::Bf16] {
            let backend = Box::new(Backend(dtype, super::super::PartialLayout::Tokens));
            let owner = Whole::bind(0, backend, 6144, 64, Ok)?;
            assert_eq!(owner.layers, [3, 4]);
            assert_eq!(owner.add, dtype, "bind the combine for the backend's real output dtype");
        }
        let routes = Box::new(Backend(PartialDtype::F32, super::super::PartialLayout::Routes { topk: 8 }));
        assert!(Whole::bind(0, routes, 6144, 64, Ok).is_err());
        Ok(())
    }

    /// #552 stage 3 added `Whole::routed_bf16` / `Whole::enqueue_routed` for Qwen4 only: the new
    /// entry issues the backend enqueue alone (no combine), GLM's whole lane never calls it, and
    /// Qwen4 calls it once.
    #[test]
    fn whole_lane_routed_only_entry_has_no_combine_and_is_qwen4_only() {
        let source = include_str!("pair.rs");
        let body = |start: &str| source.split(start).nth(1).unwrap().split("\n    }\n").next().unwrap().to_string();
        let routed = body("    pub unsafe fn enqueue_routed(&self, phase: UsagePhase,");
        assert_eq!(routed.matches("backend.enqueue_phase(").count(), 1);
        assert!(!routed.contains("self.add") && !routed.contains(".launch(") && !routed.contains(".partial("));
        let glm = crate::shared::source_paths::read_family_source("glm5", "engine/tp2.rs");
        assert!(glm.contains("whole.enqueue(") && !glm.contains("enqueue_routed") && !glm.contains("routed_bf16"));
        let qwen = crate::shared::source_paths::read_family_source("qwen4", "engine.rs");
        assert_eq!(qwen.matches("whole.enqueue_routed(").count(), 1);
    }

    /// GLM's legacy pair keeps its exact behavior: rank 0 publishes routes only
    /// when the route check selected broadcast, slots carry no wire, and the
    /// generalized source broadcast reduces to the same push, wait and signal.
    #[test]
    fn legacy_enqueue_is_the_rank0_routes_only_source_broadcast() {
        let source = include_str!("pair.rs");
        let body = |name: &str| source.split(name).nth(1).unwrap().split("\n    }\n").next().unwrap().to_string();
        let enqueue = body("    pub unsafe fn enqueue(\n");
        assert!(enqueue.contains("(self.source.get() == RouteSource::Broadcast).then_some(Broadcast { source: 0, wire: false })"));
        let new = body("    pub fn new(\n");
        assert!(new.contains("Self::new_with_wire(library, devices, ranks, hidden, topk, max_rows, decode_rows, lanes, exchange, false)"));
        let with = source.split("    pub fn new_with_wire(").nth(1).unwrap();
        assert!(with.contains("let wire_row_bytes = match (wire, fp8) { (false, _) => 0,"));
        assert!(with.contains("PackedRoutes::new(max_rows, topk).bytes + max_rows * wire_row_bytes"));
        let core = source.split("    unsafe fn enqueue_with(").nth(1).unwrap();
        assert!(core.contains("let wire_bytes = if wire { rows * self.wire_row_bytes } else { 0 };"));
        assert!(core.contains("self.routes.push(source, at, scratch.ptr, extent)?;"));
        assert!(core.contains("self.routes.wait(rank, at)?;"));
        assert!(core.contains("self.routes.wait(source, at)?;") && core.contains("self.routes.signal(rank, at)?;"));
    }

    #[test]
    fn owner_policy_bytes_equal_native_and_reducer_allocation_requests() -> anyhow::Result<()> {
        use super::{OwnerPair, OwnerPolicy};
        use crate::shared::experts::rtx::{native::{NativeTp2, NativeOutputPolicy}, RtxSelectionPolicy};
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
        for unit in [4096, 2752, 2048] {
            for (nvfp4, sums) in [(false, false), (false, true), (true, false), (true, true)] {
                let OwnerPolicy::Native { selection, output, .. } = OwnerPolicy::native_for(nvfp4, sums)
                    else { unreachable!() };
                assert_eq!(selection, if nvfp4 { RtxSelectionPolicy::FirstCapacity }
                    else { RtxSelectionPolicy::CanonicalDecode });
                assert_eq!(output, if nvfp4 || !sums { NativeOutputPolicy::KernelPlanes }
                    else { NativeOutputPolicy::TokenSums });
                let partial = unit as usize * 5120 * if nvfp4 { 12 } else if sums { 4 } else { 24 };
                let native = NativeTp2::allocation_sizes(12345, geometry, unit as usize, output, nvfp4)?;
                let requests = OwnerPair::allocation_sizes(native, unit, geometry,
                    OwnerPolicy::native_for(nvfp4, sums).widest_partial(geometry))?;
                assert_eq!(requests, [12345, partial, unit as usize * 5120 * 6 * 4, unit as usize * 5120 * 2]);
                assert_eq!(requests.into_iter().sum::<usize>(), 12345 + partial + unit as usize * 133120);
            }
            let exl3 = OwnerPolicy::exl3(std::path::Path::new("fixture"),
                crate::shared::experts::exl3::execution::Exl3Prefill::A16);
            assert!(matches!(exl3, OwnerPolicy::Exl3 { selection: RtxSelectionPolicy::CanonicalDecode, .. }));
            let requests = OwnerPair::allocation_sizes([67890, unit as usize * 5120 * 4], unit, geometry,
                exl3.widest_partial(geometry))?;
            // Rank sums, one staged peer plane and the BF16 result.
            assert_eq!(requests, [67890, unit as usize * 20480, unit as usize * 20480, unit as usize * 10240]);
        }
        Ok(())
    }
    use super::*;
    #[test]
    fn failed_lane_quiescence_retains_endpoint_mr_and_intake_before_copies() {
        struct Owner(std::rc::Rc<Cell<usize>>);
        impl Drop for Owner { fn drop(&mut self) { self.0.set(self.0.get() + 1); } }
        let drops = std::rc::Rc::new(Cell::new(0));
        let owners = RefCell::new(Some([Owner(drops.clone()), Owner(drops.clone()), Owner(drops.clone())]));
        let events = RefCell::new(Vec::new());
        let result = teardown(&mut Teardown {
            abort: || { events.borrow_mut().push("abort"); Ok(()) },
            ranks: || { events.borrow_mut().push("ranks"); Ok(()) },
            links: || { events.borrow_mut().push("quiesce"); anyhow::bail!("injected lane QP destroy failure") },
            copies: || { events.borrow_mut().push("copies"); Ok(()) },
            graphs: || { events.borrow_mut().push("graphs"); Ok(()) },
            finish: |drained: bool| {
                assert!(!drained);
                events.borrow_mut().push("retain");
                assert!(owners.borrow().is_some());
            },
        });
        assert!(result.unwrap_err().to_string().contains("link quiescence"));
        assert_eq!(*events.borrow(), ["abort", "ranks", "quiesce", "retain"]);
        assert_eq!(drops.get(), 0);
        assert!(owners.borrow().is_some());
        drop(owners);
        assert_eq!(drops.get(), 3);
    }

    #[test]
    fn failed_peer_capture_cancels_ticket_without_retiring_submission_or_rerunning_peer() {
        use crate::shared::decode_graph::{GraphBank, device::{self, Basis, Cycle, Preference, Site}};
        let site = Site { name: "peer-oom-test", cycle: Cycle::Decode, preference: Preference::Capture,
            bootstrap: 10, basis: Basis::Bytes, spans_devices: true };
        use std::cell::Cell;
        for failed_rank in 0..2 {
            let mut banks = [GraphBank::new(), GraphBank::new()];
            for (rank, bank) in banks.iter_mut().enumerate() {
                bank.attach_device_for_test(-920 - (failed_rank * 2 + rank) as i32, 1000,
                    site).unwrap();
            }
            let eager = [Cell::new(0), Cell::new(0)];
            let queued = [Cell::new(0), Cell::new(0)];
            let retired = Cell::new(false);
            submit(|| Ok(()), || { retired.set(true); Ok(()) }, || {
                for (rank, bank) in banks.iter_mut().enumerate() {
                    let ticket = bank.cache_ticket(&1, false, None).unwrap();
                    if rank == failed_rank {
                        // The native regression injects this recoverable OOM and
                        // checks that the next peer wait has no stale CUDA error.
                        drop(ticket);
                        eager[rank].set(eager[rank].get() + 1);
                    } else {
                        bank.cache_commit(1, 42, ticket, 2, 1, true);
                    }
                    queued[rank].set(queued[rank].get() + 1);
                }
                Ok(())
            }).unwrap();
            assert!(!retired.get());
            assert_eq!([queued[0].get(), queued[1].get()], [1, 1]);
            assert_eq!(eager[failed_rank].get(), 1);
            assert_eq!(eager[1 - failed_rank].get(), 0);
            let failed = &mut banks[failed_rank];
            assert_eq!(failed.len(), 0);
            let device = -920 - (failed_rank * 3) as i32;
            let snapshot = || device::snapshots().into_iter()
                .find(|snapshot| snapshot.device == device).unwrap();
            let pending = snapshot();
            assert_eq!(pending.pending_capture, 0);
            assert_eq!(pending.pools.live_execs, 0);
            // Failed instantiation can grow driver storage: observe it even
            // though the ticket cancelled, then admit the next submission.
            assert!(failed.cache_needs_boundary());
            failed.cache_measured(10);
            assert_eq!(snapshot().charged, 10);
            assert!(failed.cache_ticket(&2, false, None).is_some());
        }
    }

    #[test]
    fn submission_faults_abort_then_drain_before_return_and_reject_replay() {
        for failure in 0..12 {
            let owners = RefCell::new(TestSubmission::new(None));
            let result: Result<()> = submit(
                || owners.borrow().require_live(),
                || teardown(&mut *owners.borrow_mut()),
                || {
                    for step in 0..12 {
                        ensure!(step != failure, "injected step {step}");
                    }
                    Ok(())
                },
            );
            assert!(StepFailure::is_terminal(&result.unwrap_err()));
            owners.borrow().verify_retired().unwrap();
            let replayed = Cell::new(false);
            assert!(submit(
                || owners.borrow().require_live(),
                || panic!("already retired"),
                || {
                    replayed.set(true);
                    Ok(())
                }
            )
            .is_err());
            assert!(!replayed.get());
        }
    }

    #[test]
    fn original_submission_error_is_logged_before_shutdown() {
        #[derive(Clone)]
        struct Writer(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Writer {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let bytes = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let writer = Writer(bytes.clone());
        let subscriber = tracing_subscriber::fmt().without_time().with_ansi(false)
            .with_writer(move || writer.clone()).finish();
        cuteafd_core::test_tracing::with_default(subscriber, || {
            let result: Result<()> = submit_scoped(|| Ok(()), || {
                let logged = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
                assert!(logged.contains("submission failed; draining queued owners"), "{logged}");
                assert!(logged.contains("short-prompt prefill: injected original cause"), "{logged}");
                Ok(())
            }, |_| Err(anyhow::anyhow!("injected original cause").context("short-prompt prefill")));
            assert!(StepFailure::is_terminal(&result.unwrap_err()));
        });
    }

    #[test]
    fn dropped_submission_body_runs_the_real_teardown() {
        let owners = RefCell::new(TestSubmission::new(None));
        let cancelled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _: Result<()> = submit(
                || owners.borrow().require_live(),
                || teardown(&mut *owners.borrow_mut()),
                || panic!("dropped body"),
            );
        }));
        assert!(cancelled.is_err());
        owners.borrow().verify_retired().unwrap();
    }

    #[test]
    fn teardown_mutations_cannot_pass_the_retirement_gate() {
        for skip in ["abort", "ranks", "quiesce", "copies", "graphs"] {
            let mut owners = TestSubmission::new(None);
            owners.skip = Some(skip);
            let result = teardown(&mut owners);
            assert!(
                result.is_err() || owners.verify_retired().is_err(),
                "missing {skip} passed"
            );
        }
    }

    #[test]
    fn v4_exchange_waits_are_released_before_rank_drainage() {
        // Rank streams may hold queued Spark exchange waits: the abort stops
        // every link's exchange (releasing them) before the ranks drain.
        let source = crate::shared::source_paths::read_family_source("deepseek_v4", "engine/tp2.rs");
        let start = source.find("pub fn shutdown_submission(").unwrap();
        let source = &source[start..];
        let abort = source.find("abort: ||").unwrap();
        let publication = source
            .find("home.run(|| self.publish_tp2_abort())?;")
            .unwrap();
        let release = source.find("link.terminal_quiesce()?; }").unwrap();
        let ranks = source.find("ranks: ||").unwrap();
        assert!(abort < publication && publication < release && release < ranks);
    }

    /// #1817 model: one request's step queues work on a stream and holds table
    /// tickets; the family cancel must drain the stream and drop every ticket
    /// before the boundary returns, and nothing is released twice.
    struct RequestOwners {
        queued: Cell<usize>,
        tickets: RefCell<Vec<std::rc::Rc<()>>>,
        retired: Cell<bool>,
        cancels: Cell<usize>,
        fail_cancel: bool,
    }
    impl RequestOwners {
        fn new(fail_cancel: bool) -> Self {
            Self { queued: Cell::new(0), tickets: RefCell::new(Vec::new()), retired: Cell::new(false),
                cancels: Cell::new(0), fail_cancel }
        }
        fn live(&self) -> Result<()> { ensure!(!self.retired.get(), "retired engine"); Ok(()) }
        fn cancel(&self, _: Recovery) -> Result<()> {
            self.cancels.set(self.cancels.get() + 1);
            ensure!(!self.fail_cancel, "injected stream drain failure");
            self.queued.set(0);
            self.tickets.borrow_mut().clear();
            Ok(())
        }
        fn shutdown(&self) -> Result<()> {
            ensure!(!self.retired.replace(true), "retired twice");
            self.queued.set(0);
            self.tickets.borrow_mut().clear();
            Ok(())
        }
        /// One step: queue `layers` launches and hold a ticket, then fail at the
        /// consumer with `fail` (or succeed).
        fn step(&self, ticket: &std::rc::Rc<()>, fail: Option<anyhow::Error>) -> Result<usize> {
            self.queued.set(self.queued.get() + 3);
            self.tickets.borrow_mut().push(std::rc::Rc::clone(ticket));
            if let Some(error) = fail { return Err(error); }
            self.tickets.borrow_mut().clear();
            Ok(self.queued.replace(0))
        }
        fn submit(&self, ticket: &std::rc::Rc<()>, fail: Option<anyhow::Error>) -> Result<usize> {
            submit_recoverable(|| self.live(), |kind| self.cancel(kind), || self.shutdown(), |_| self.step(ticket, fail))
        }
    }

    fn gather_timeout() -> anyhow::Error {
        anyhow::Error::new(RecoverableStepError::new(Recovery::HostGather, "ple token-table: gather wait timed out"))
            .context("layer 2 PLE")
    }

    #[test]
    fn injected_gather_timeout_fails_only_its_request_and_the_next_succeeds() {
        let owners = RequestOwners::new(false);
        let ticket = std::rc::Rc::new(());
        let error = owners.submit(&ticket, Some(gather_timeout())).unwrap_err();
        assert!(StepFailure::is_recoverable(&error), "{error:#}");
        assert!(!StepFailure::is_terminal(&error));
        assert!(format!("{error:#}").contains("gather wait timed out"));
        assert_eq!(classify(&error), Some(Recovery::HostGather));
        // Cancellation drained the request's queued work and every ticket it held.
        assert_eq!((owners.queued.get(), owners.cancels.get()), (0, 1));
        assert_eq!(std::rc::Rc::strong_count(&ticket), 1, "a table ticket leaked past cancellation");
        assert!(!owners.retired.get(), "a request-local failure retired the server");
        assert_eq!(owners.submit(&ticket, None).unwrap(), 3, "the next request must succeed");
        assert_eq!(std::rc::Rc::strong_count(&ticket), 1);
        // A recovered inner submission stays recoverable through an outer one, unwrapped once.
        let inner = owners.submit(&ticket, Some(gather_timeout())).unwrap_err();
        let outer = submit_recoverable(|| owners.live(), |kind| owners.cancel(kind), || owners.shutdown(),
            |_| -> Result<()> { Err(inner) }).unwrap_err();
        assert!(matches!(outer.downcast_ref::<StepFailure>(),
            Some(StepFailure::Recoverable { cause, .. }) if cause.downcast_ref::<StepFailure>().is_none()));
        assert!(!owners.retired.get());
    }

    #[test]
    fn cuda_peer_drain_and_untyped_failures_still_retire_the_server() {
        let route_flip = anyhow::Error::new(super::super::routes::RouteSource::Replicated.checked(
            &super::super::routes::RouteIdentity { first_mismatch: Some((7, 3)), ..Default::default() }, true)
            .unwrap_err());
        assert!(route_flip.downcast_ref::<super::super::routes::RouteSourceChanged>().is_some());
        for cause in [
            anyhow::anyhow!("cudaErrorLaunchFailure in qwen4_ple_fp8"),
            anyhow::Error::new(crate::shared::peer_split::TerminalPeerError::Retain("peer drain failed".into())),
            anyhow::anyhow!("terminal compute drainage failed: compute drain rank 1"),
            route_flip,
        ] {
            let owners = RequestOwners::new(false);
            let ticket = std::rc::Rc::new(());
            let error = owners.submit(&ticket, Some(cause)).unwrap_err();
            assert!(StepFailure::is_terminal(&error), "{error:#}");
            assert_eq!(owners.cancels.get(), 0, "terminal causes must not take the request-local path");
            assert!(owners.retired.get());
            assert_eq!(std::rc::Rc::strong_count(&ticket), 1);
            let replayed = Cell::new(false);
            assert!(owners.submit(&ticket, None).map(|_| replayed.set(true)).is_err());
            assert!(!replayed.get(), "a retired server accepted another submission");
        }
    }

    #[test]
    fn failed_request_local_cancellation_escalates_to_terminal_retirement() {
        let owners = RequestOwners::new(true);
        let ticket = std::rc::Rc::new(());
        let error = owners.submit(&ticket, Some(gather_timeout())).unwrap_err();
        assert!(StepFailure::is_terminal(&error), "{error:#}");
        assert!(format!("{error:#}").contains("request-local cancellation refused: injected stream drain failure"));
        assert_eq!(owners.cancels.get(), 1);
        assert!(owners.retired.get());
        assert_eq!(std::rc::Rc::strong_count(&ticket), 1);
    }

    #[test]
    fn terminal_only_boundaries_retire_even_on_request_local_markers() {
        let retired = Cell::new(false);
        let error = submit(|| Ok(()), || { retired.set(true); Ok(()) },
            || -> Result<()> { Err(gather_timeout()) }).unwrap_err();
        assert!(StepFailure::is_terminal(&error) && retired.get());
        // Panicking cancellation still runs the armed terminal guard.
        let owners = RequestOwners::new(false);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = submit_recoverable(|| Ok(()), |_| -> Result<()> { panic!("cancel panicked") },
                || owners.shutdown(), |_| -> Result<()> { Err(gather_timeout()) });
        }));
        assert!(unwound.is_err() && owners.retired.get());
    }

    #[test]
    fn injected_before_submission_hook_recovers_without_running_the_body() {
        crate::shared::fault::arm_for_test(crate::shared::fault::Site::BeforeSubmission, 1);
        let owners = RequestOwners::new(false);
        let ticket = std::rc::Rc::new(());
        let error = owners.submit(&ticket, None).unwrap_err();
        assert_eq!(classify(&error), Some(Recovery::BeforeSubmission));
        assert!(StepFailure::is_recoverable(&error));
        assert_eq!(owners.cancels.get(), 1);
        assert_eq!(std::rc::Rc::strong_count(&ticket), 1, "the body must not have run");
        assert_eq!(owners.submit(&ticket, None).unwrap(), 3);
        // Terminal-only boundaries never consume the hook.
        crate::shared::fault::arm_for_test(crate::shared::fault::Site::BeforeSubmission, 1);
        assert!(submit(|| Ok(()), || Ok(()), || Ok(())).is_ok());
        crate::shared::fault::arm_for_test(crate::shared::fault::Site::BeforeSubmission, 0);
    }

    #[test]
    fn submission_preserves_primary_cause_and_reports_retained_owners() {
        let error = submit(
            || Ok(()),
            || anyhow::bail!("copy drain failed; owners quarantined"),
            || -> Result<()> { anyhow::bail!("projection enqueue failed") },
        )
        .unwrap_err();
        assert!(StepFailure::is_terminal(&error));
        assert!(format!("{error:#}").contains("copy drain failed; owners quarantined"));
        assert!(error
            .chain()
            .any(|cause| cause.to_string() == "projection enqueue failed"));
    }

    fn shared_submission_entrypoint(source: &str) -> bool {
        [
            "crate::shared::experts::rtx::pair::submit(",
            "crate::shared::experts::rtx::pair::submit_scoped(",
            "crate::shared::experts::rtx::pair::submit_recoverable(",
        ]
        .iter()
        .any(|call| {
            source.match_indices(call).any(|(offset, _)| {
                offset == 0
                    || !source[..offset]
                        .ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_' || c == ':')
            })
        })
    }

    #[test]
    fn submission_entrypoint_audit_rejects_lookalikes_and_direct_backends() {
        for call in ["submit", "submit_scoped"] {
            let qualified = format!("crate::shared::experts::rtx::pair::{call}(");
            assert!(shared_submission_entrypoint(&qualified));
            for replacement in [
                format!("{call}("),
                format!("other::pair::{call}("),
                format!("crate::shared::experts::rtx::native::{call}("),
                format!("not_{qualified}"),
                format!("other::{qualified}"),
                "backend.enqueue(".into(),
                "backend.run(".into(),
            ] {
                assert!(
                    !shared_submission_entrypoint(&replacement),
                    "accepted {replacement}"
                );
            }
        }
    }

    #[test]
    fn family_submission_and_graph_entrypoints_use_the_shared_boundary() {
        for (source, step, graph) in [
            (
                crate::shared::source_paths::read_family_source("deepseek_v4", "engine.rs"),
                "step",
                "replay_on",
            ),
            (
                crate::shared::source_paths::read_family_source("glm5_flash", "engine.rs"),
                "decode_primitive",
                "replay_on",
            ),
            (
                crate::shared::source_paths::read_family_source("glm5_flash", "engine.rs"),
                "step_units_with",
                "replay_on",
            ),
            (
                crate::shared::source_paths::read_family_source("glm5", "engine.rs"),
                "step",
                "replay_on",
            ),
            (
                crate::shared::source_paths::read_family_source("glm5", "engine.rs"),
                "step_lanes_with",
                "replay_on",
            ),
            (
                crate::shared::source_paths::read_family_source("qwen4", "engine.rs"),
                "step",
                "replay",
            ),
        ] {
            let start = source.find(&format!("    fn {step}(")).unwrap();
            // The Flash executor body lives in units.rs, not beside its wrapper.
            let end = source[start..].find("\n    }").unwrap() + start;
            let wrapper = &source[start..end];
            if step == "step_units_with" {
                let units = crate::shared::source_paths::read_family_source("glm5_flash", "engine/units.rs");
                assert!(wrapper.contains("self.step_units_inner(scope,"));
                assert!(units.contains("pub(super) fn step_units_inner(&self, _scope: &crate::shared::experts::rtx::pair::SubmissionScope<'_>"));
            }
            if step == "step_lanes_with" {
                let delegate = source.split_once("    fn step_lanes(").unwrap().1
                    .split_once("\n    }").unwrap().0.split_once('{').unwrap().1;
                let compact: String = delegate.chars().filter(|c| !c.is_whitespace()).collect();
                assert_eq!(compact,
                    "self.step_lanes_with(lanes,chunks,depth,logit_rows,link,runtime,None)",
                    "step_lanes must only delegate to the audited shared boundary");
            }
            assert!(
                shared_submission_entrypoint(wrapper),
                "{step} bypasses the shared boundary"
            );
            // Replacing either shared boundary with a backend call must fail this audit.
            let bypass = wrapper
                .replace(
                    "crate::shared::experts::rtx::pair::submit(",
                    "backend.enqueue(",
                )
                .replace(
                    "crate::shared::experts::rtx::pair::submit_scoped(",
                    "backend.enqueue(",
                )
                .replace(
                    "crate::shared::experts::rtx::pair::submit_recoverable(",
                    "backend.enqueue(",
                );
            assert!(
                !shared_submission_entrypoint(&bypass),
                "{step} accepts a direct backend"
            );
            let start = source.find(&format!("    fn {graph}(")).unwrap();
            let body = &source[start
                ..source[start..]
                    .find(if graph == "replay" {
                        "if let Some(graph)"
                    } else {
                        "let graphs"
                    })
                    .unwrap()
                    + start];
            assert!(
                body.contains("self.require_live()?;"),
                "{graph} bypasses liveness"
            );
        }
        let mimo = crate::shared::source_paths::read_family_source("mimo_v2", "engine.rs");
        assert!(shared_submission_entrypoint(&mimo));
        assert!(!mimo.contains("pub enum StepFailure"));
    }

    /// A family under the shared scheduler: its backend has one guard, and every use of the engine goes through it. `calls`
    /// queue work on the engine, each in the function beside it. `live` is asked before a step, `stopped` after a failed one.
    fn assert_one_guard(family: &str, file: &str, calls: &[(&str, &str)], live: &[&str], stopped: &[&str]) {
        let source = crate::shared::source_paths::read_family_source(family, file);
        let source = source.split("#[cfg(test)]\nmod tests").next().unwrap();
        let body = |name: &str| {
            let start = source.find(&format!("fn {name}")).unwrap_or_else(|| panic!("no {name}"));
            &source[start..start + source[start..].find("\n    }").unwrap()]
        };
        let guard = body("guarded<T>(");
        assert!(shared_submission_entrypoint(guard) && guard.contains("|| self.check_live(), || { self.terminate(); Ok(()) }"));
        assert!(!shared_submission_entrypoint(&guard.replace("crate::shared::experts::rtx::pair::submit(", "backend.run(")));
        assert_eq!(source.matches("pair::submit").count(), 1, "a second boundary");
        for &(call, within) in calls {
            assert_eq!(source.matches(call).count(), 1, "{call}");
            let body = body(within);
            assert!(body.find("self.guarded(|").unwrap() < body.find(call).unwrap(), "{within} bypasses the shared boundary");
        }
        for owner in live { assert!(body("check_live(").contains(owner), "{owner}"); }
        for owner in stopped { assert!(body("terminate(").contains(owner), "{owner}"); }
    }

    #[test]
    fn glm54_steps_and_their_teardown_use_the_shared_boundary() {
        assert_one_guard("glm54", "backend.rs",
            &[("prefill::run(", "prefill_within("), ("self.engine.run(&frame", "step("), ("self.engine.drain()", "first_step(")],
            &["self.failed.get()", "exchange.halves.require_live()?", "pair.routes.require_live()?", "drafter.common.require_live()?"],
            &["&pair.routes as &dyn TerminalOwner", "&drafter.common as &dyn TerminalOwner", "self.engine.stop("]);
    }

    /// Ling-3.3 has no drafter yet, and also gives states back after rejected rows.
    #[test]
    fn ling33_steps_and_their_teardown_use_the_shared_boundary() {
        assert_one_guard("ling33", "scheduler.rs",
            &[("prefill::run(", "prefill_within("), ("self.engine.run(&frame", "step("), ("self.engine.drain()", "first_step("),
                ("self.engine.commit(", "accept(")],
            &["self.failed.get()", "halves.require_live()?", "pair.routes.require_live()", "spark_waves::healthy()"],
            &["&pair.routes as &dyn TerminalOwner", "spark.terminal_quiesce()", "self.engine.stop("]);
    }

    #[test]
    fn packed_routes_fit_aligned_exchange_for_every_short_shape() {
        for topk in [6, 8, 10] {
            for rows in 1..=4096 {
                let p = PackedRoutes::new(rows, topk);
                assert_eq!(p.section, rows * topk * 4);
                assert_eq!(p.weights % 16, 0);
                assert_eq!(p.bytes % 16, 0);
                assert!(p.bytes >= p.weights + p.section);
                assert!(p.bytes <= (rows * topk * 8).next_multiple_of(16) + 16);
            }
        }
    }

    /// Host stand-in tests for [`Pair::combine_output`] and [`Pair::prime`] (#947):
    /// BF16 routed partials with null/non-null shared halves, FP32 partials unchanged,
    /// decode SM-copy vs prefill D2D-copy extents, and source-broadcast wire paths.
    mod combine_output_tests {
        use super::*;
        use crate::shared::{
            experts::rtx::combine::host_kernels::{bf16_of, f32_of},
            memory::device::{Allocation, Device, Stream, DECODE_PEER_COPY_BYTES},
        };
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Mutex,
        };

        static PEER_ADD_LOCK: Mutex<()> = Mutex::new(());
        static PEER_ADD_CALLS: AtomicUsize = AtomicUsize::new(0);

        /// Host stand-in matching `cuteafd_peer_add_bf16_async`
        /// (`native/shared/cuda/peer_exchange.cu:512-525`): rejects null `b` (or `a`/`out`/`stream`)
        /// and zero/overlapping ranges with `cudaErrorInvalidValue` (`1`).
        unsafe extern "C" fn host_peer_add_bf16(
            a: *const c_void,
            b: *const c_void,
            out: *mut c_void,
            count: u64,
            stream: *mut c_void,
        ) -> i32 {
            PEER_ADD_CALLS.fetch_add(1, Ordering::SeqCst);
            let bytes = match (count as usize).checked_mul(2) {
                Some(bytes) => bytes,
                None => return 1,
            };
            let disjoint = |p: usize, q: usize| {
                p.checked_add(bytes).is_some_and(|end| end <= q)
                    || q.checked_add(bytes).is_some_and(|end| end <= p)
            };
            let (ap, bp, op) = (a as usize, b as usize, out as usize);
            if a.is_null()
                || b.is_null()
                || out.is_null()
                || stream.is_null()
                || count == 0
                || count > (1u64 << 36)
                || ((ap | bp | op) & 1) != 0
                || !disjoint(ap, op)
                || !disjoint(bp, op)
            {
                return 1;
            }
            for i in 0..count as usize {
                // SAFETY: caller's host-memory fixture buffers cover `count` BF16 elements.
                unsafe {
                    let va = f32_of(*a.cast::<u16>().add(i));
                    let vb = f32_of(*b.cast::<u16>().add(i));
                    *out.cast::<u16>().add(i) = bf16_of(va + vb);
                }
            }
            0
        }

        const HIDDEN: usize = 32;
        const TOPK: usize = 2;
        const ROWS: usize = 16;

        struct HostHalf<'a> {
            rank: u8,
            partial: PartialDtype,
            fp8_input: bool,
            hidden: usize,
            topk: usize,
            output: Allocation<'a>,
        }

        /// Deterministic per-rank routed values from BF16 or FP8-K32 input rows and top-k routes.
        fn routed_values(
            rank: usize,
            layer: usize,
            hidden: usize,
            topk: usize,
            fp8_input: bool,
            input_bytes: &[u8],
            ids: &[u32],
            weights: &[f32],
            rows: usize,
        ) -> Vec<f32> {
            let row_stride = if fp8_input { hidden + hidden / 32 } else { hidden * 2 };
            let mut out = Vec::with_capacity(rows * hidden);
            for r in 0..rows {
                let mut route_scale = 0.0f32;
                for k in 0..topk {
                    let idx = r * topk + k;
                    route_scale += weights[idx] * (ids[idx] as usize + layer + 3 * rank + 1) as f32;
                }
                for c in 0..hidden {
                    let x = if fp8_input {
                        f32::from(input_bytes[r * row_stride + c]) * 0.0625
                    } else {
                        let at = r * row_stride + c * 2;
                        f32_of(u16::from_le_bytes([input_bytes[at], input_bytes[at + 1]]))
                    };
                    out.push(x * route_scale + (rank as f32 + 1.0) * 0.25);
                }
            }
            out
        }

        impl RtxExpertLayer for HostHalf<'_> {
            fn shard(&self) -> RtxShard {
                RtxShard::Tp2 { rank: self.rank }
            }
            fn partial(&self) -> PartialDtype {
                self.partial
            }
            fn uses_fp8_input(&self) -> bool {
                self.fp8_input
            }
            fn layers(&self) -> &[usize] {
                &[4, 5]
            }
            fn device(&self) -> i32 {
                self.output.device.id
            }
            fn workspace_bytes(&self) -> usize {
                self.output.buffer.bytes
            }
            fn output(&self) -> *mut c_void {
                self.output.buffer.ptr
            }
            unsafe fn enqueue(
                &mut self,
                layer: usize,
                rows: usize,
                input: ExpertInput,
                routes: Routes,
                stream: *mut c_void,
                _: &mut dyn FnMut(),
            ) -> Result<()> {
                let input_ptr = match (self.fp8_input, input) {
                    (true, ExpertInput::Fp8K32(ptr)) | (false, ExpertInput::Bf16(ptr)) => ptr,
                    _ => anyhow::bail!("host half input dtype mismatch"),
                };
                let row_stride = if self.fp8_input {
                    self.hidden + self.hidden / 32
                } else {
                    self.hidden * 2
                };
                // Drain first so peer-pushed routes/wire rows have landed in host memory.
                // SAFETY: fixture stream and host-memory device buffers stay live for this call.
                unsafe {
                    self.output.device.library.cuda_stream_synchronize(stream)?;
                    let input_slice =
                        std::slice::from_raw_parts(input_ptr.cast::<u8>(), rows * row_stride);
                    let ids = std::slice::from_raw_parts(routes.ids.cast::<u32>(), rows * self.topk);
                    let weights =
                        std::slice::from_raw_parts(routes.weights.cast::<f32>(), rows * self.topk);
                    let values = routed_values(
                        usize::from(self.rank),
                        layer,
                        self.hidden,
                        self.topk,
                        self.fp8_input,
                        input_slice,
                        ids,
                        weights,
                        rows,
                    );
                    match self.partial {
                        PartialDtype::F32 => {
                            std::ptr::copy_nonoverlapping(
                                values.as_ptr(),
                                self.output.buffer.ptr.cast::<f32>(),
                                values.len(),
                            );
                        }
                        PartialDtype::Bf16 => {
                            let bf16: Vec<u16> = values.into_iter().map(bf16_of).collect();
                            std::ptr::copy_nonoverlapping(
                                bf16.as_ptr(),
                                self.output.buffer.ptr.cast::<u16>(),
                                bf16.len(),
                            );
                        }
                    }
                }
                Ok(())
            }
        }

        fn make_bf16_bytes(count: usize, seed: usize) -> (Vec<u16>, Vec<u8>) {
            let words: Vec<u16> = (0..count)
                .map(|i| bf16_of((((i * 17 + seed * 31) % 29) as f32 - 14.0) * 0.125))
                .collect();
            let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            (words, bytes)
        }

        fn make_routes(rows: usize, topk: usize, seed: u32) -> (Vec<u32>, Vec<f32>, Vec<u8>, Vec<u8>) {
            let ids: Vec<u32> = (0..rows * topk)
                .map(|i| (i as u32 + seed) % 16)
                .collect();
            let weights: Vec<f32> = (0..rows * topk)
                .map(|i| 0.25 + (((i + seed as usize) % 7) as f32) * 0.125)
                .collect();
            let id_bytes = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            let weight_bytes = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
            (ids, weights, id_bytes, weight_bytes)
        }

        #[test]
        fn bf16_partials_with_null_shared_copy_routed_rows_without_peer_add() -> Result<()> {
            let _guard = PEER_ADD_LOCK.lock().unwrap();
            let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
            let library = fixture.load()?;
            fixture.peer_ordering_model(&library)?;
            let devices = [0, 1].map(|id| Device { library: &library, id });
            let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
            let rank_devices = [0, 1].map(|r| RankDevice {
                device: devices[r].id,
                stream: streams[r].raw,
            });

            // First prove the old path (calling `peer_add_bf16` with null `b`) fails with
            // `cudaErrorInvalidValue`, mirroring `native/shared/cuda/peer_exchange.cu:512-520`.
            let dummy = Allocation::new(devices[0], 64, crate::shared::memory::TEST)?;
            let dummy_out = Allocation::new(devices[0], 64, crate::shared::memory::TEST)?;
            PEER_ADD_CALLS.store(0, Ordering::SeqCst);
            let old_status = unsafe {
                host_peer_add_bf16(
                    dummy.buffer.ptr,
                    std::ptr::null(),
                    dummy_out.buffer.ptr,
                    32,
                    streams[0].raw,
                )
            };
            assert_eq!(old_status, 1, "peer_add_bf16 must reject null b with cudaErrorInvalidValue");
            assert_eq!(PEER_ADD_CALLS.load(Ordering::SeqCst), 1);

            // Run twice: first with no `peer_add_bf16` stand-in (fixture DSO lacks the symbol,
            // proving null-shared never attempts it), then with the spy stand-in installed.
            for install_spy in [false, true] {
                let ranks: [Box<dyn RtxExpertLayer>; 2] = [
                    Box::new(HostHalf {
                        rank: 0,
                        partial: PartialDtype::Bf16,
                        fp8_input: false,
                        hidden: HIDDEN,
                        topk: TOPK,
                        output: Allocation::new(devices[0], ROWS * HIDDEN * 2, crate::shared::memory::TEST)?,
                    }),
                    Box::new(HostHalf {
                        rank: 1,
                        partial: PartialDtype::Bf16,
                        fp8_input: false,
                        hidden: HIDDEN,
                        topk: TOPK,
                        output: Allocation::new(devices[1], ROWS * HIDDEN * 2, crate::shared::memory::TEST)?,
                    }),
                ];
                let mut pair = Pair::new_with_wire(
                    &library,
                    rank_devices,
                    ranks,
                    HIDDEN,
                    TOPK,
                    ROWS,
                    ROWS,
                    1,
                    ExchangeDtype::Bf16,
                    true,
                )?;
                // SAFETY: host stand-ins operate on host-memory fixture buffers.
                pair.combine = unsafe {
                    FusedCombine::from_host_kernels_for_tests(&library, ExchangeDtype::Bf16)
                };
                if install_spy {
                    pair.peer_add_bf16 = Some(host_peer_add_bf16);
                }

                let exchange = PeerExchange::new_abortable(
                    &library,
                    rank_devices,
                    2,
                    ROWS * HIDDEN * 2,
                    ROWS * HIDDEN * 2,
                )?;

                let (_, input_bytes) = make_bf16_bytes(ROWS * HIDDEN, 3);
                let (ids, weights, id_bytes, weight_bytes) = make_routes(ROWS, TOPK, 5);
                let wire_scratch_bytes = PackedRoutes::new(ROWS, TOPK).bytes + ROWS * HIDDEN * 2;
                let inputs = [0, 1].map(|r| Allocation::new(devices[r], input_bytes.len(), crate::shared::memory::TEST).unwrap());
                let route_ids = [0, 1].map(|r| Allocation::new(devices[r], id_bytes.len(), crate::shared::memory::TEST).unwrap());
                let route_weights = [0, 1].map(|r| Allocation::new(devices[r], weight_bytes.len(), crate::shared::memory::TEST).unwrap());
                let scratch = [0, 1].map(|r| Allocation::new(devices[r], wire_scratch_bytes, crate::shared::memory::TEST).unwrap());
                let payload = [0, 1].map(|r| Allocation::new(devices[r], ROWS * HIDDEN * 2, crate::shared::memory::TEST).unwrap());
                let summed = [0, 1].map(|r| Allocation::new(devices[r], ROWS * HIDDEN * 2, crate::shared::memory::TEST).unwrap());
                for r in 0..2 {
                    devices[r].run(|| {
                        library.copy_h2d(inputs[r].buffer, &input_bytes)?;
                        library.copy_h2d(route_ids[r].buffer, &id_bytes)?;
                        library.copy_h2d(route_weights[r].buffer, &weight_bytes)
                    })?;
                }

                PEER_ADD_CALLS.store(0, Ordering::SeqCst);
                for r in 0..2 {
                    // SAFETY: initialized maximum-row buffers on drained startup streams.
                    unsafe {
                        pair.prime(
                            r,
                            ExpertInput::Bf16(inputs[r].buffer.ptr),
                            Routes {
                                ids: route_ids[r].buffer.ptr,
                                weights: route_weights[r].buffer.ptr,
                            },
                            ROWS,
                            SharedHalf::Bf16(std::ptr::null()),
                            payload[r].buffer.ptr,
                        )?;
                    }
                }
                assert_eq!(PEER_ADD_CALLS.load(Ordering::SeqCst), 0);

                let full_payload_bytes = ROWS * HIDDEN * 2;
                let mut step = 0usize;
                // Exercise both replicated head-split (`enqueue`) and whole-layer source broadcast
                // (`enqueue_from` from source 0 and source 1), as Step-5's `tp2_ffn` does.
                for (mode, layer) in [(None, 4usize), (Some(0), 5usize), (Some(1), 4usize)] {
                    for rows in [1, 7, ROWS] {
                        step += 1;
                        let sent_bytes = pair.combine.payload_bytes(rows, HIDDEN);
                        // Vary source input and routes on every reuse of a receive slot (and per
                        // rank) across 1 -> 7 -> ROWS, and poison payloads and input/route tails
                        // before each step so stale bytes can never pass.
                        let step_inputs = [0, 1].map(|r| make_bf16_bytes(rows * HIDDEN, 10 + step * 2 + r));
                        let step_routes = [0, 1].map(|r| make_routes(rows, TOPK, 10 + (step as u32) * 2 + r as u32));
                        for r in 0..2 {
                            devices[r].run(|| {
                                library.copy_h2d(inputs[r].buffer, &vec![0xA5u8; input_bytes.len()])?;
                                library.copy_h2d(route_ids[r].buffer, &vec![0x5Au8; id_bytes.len()])?;
                                library.copy_h2d(route_weights[r].buffer, &vec![0x5Au8; weight_bytes.len()])?;
                                library.copy_h2d(inputs[r].buffer, &step_inputs[r].1)?;
                                library.copy_h2d(route_ids[r].buffer, &step_routes[r].2)?;
                                library.copy_h2d(route_weights[r].buffer, &step_routes[r].3)?;
                                library.copy_h2d(payload[r].buffer, &vec![0xA5u8; full_payload_bytes])
                            })?;
                        }
                        let order: [usize; 2] = match mode {
                            Some(1) => [1, 0],
                            _ => [0, 1],
                        };
                        for r in order {
                            let (inp, rt) = if mode.is_some_and(|src| src != r) {
                                // Non-owner passes null input/routes; peer receives broadcast rows.
                                (
                                    ExpertInput::Fp8K32(std::ptr::null_mut()),
                                    Routes {
                                        ids: std::ptr::null_mut(),
                                        weights: std::ptr::null_mut(),
                                    },
                                )
                            } else {
                                (
                                    ExpertInput::Bf16(inputs[r].buffer.ptr),
                                    Routes {
                                        ids: route_ids[r].buffer.ptr,
                                        weights: route_weights[r].buffer.ptr,
                                    },
                                )
                            };
                            // SAFETY: live disjoint planes on rank streams.
                            unsafe {
                                match mode {
                                    None => pair.enqueue(
                                        r,
                                        layer,
                                        0,
                                        rows,
                                        inp,
                                        rt,
                                        scratch[r].buffer,
                                        SharedHalf::Bf16(std::ptr::null()),
                                        payload[r].buffer.ptr,
                                        &mut || {},
                                    )?,
                                    Some(source) => pair.enqueue_from(
                                        r,
                                        source,
                                        layer,
                                        0,
                                        rows,
                                        inp,
                                        rt,
                                        scratch[r].buffer,
                                        SharedHalf::Bf16(std::ptr::null()),
                                        payload[r].buffer.ptr,
                                        &mut || {},
                                    )?,
                                }
                            }
                        }
                        for r in 0..2 {
                            exchange.push(r, 0, payload[r].buffer.ptr, sent_bytes)?;
                        }
                        for r in 0..2 {
                            exchange.wait(r, 0)?;
                        }
                        for stream in &streams {
                            stream.drain()?;
                        }
                        let expected_bf16 = [0, 1].map(|r| {
                            let src = mode.unwrap_or(r);
                            routed_values(
                                r,
                                layer,
                                HIDDEN,
                                TOPK,
                                false,
                                &step_inputs[src].1,
                                &step_routes[src].0,
                                &step_routes[src].1,
                                rows,
                            )
                            .into_iter()
                            .map(bf16_of)
                            .collect::<Vec<u16>>()
                        });
                        let expected_sum: Vec<u8> = expected_bf16[0]
                            .iter()
                            .zip(&expected_bf16[1])
                            .flat_map(|(&a, &b)| bf16_of(f32_of(a) + f32_of(b)).to_le_bytes())
                            .collect();
                        for r in 0..2 {
                            let recv = exchange.recv(r, 0)?;
                            let (first, second) = if r == 0 {
                                (payload[0].buffer.ptr, recv)
                            } else {
                                (recv, payload[1].buffer.ptr)
                            };
                            // SAFETY: both payloads landed on `r`.
                            unsafe {
                                pair.combine.sum(first, second, summed[r].buffer.ptr.cast(), rows, HIDDEN, streams[r].raw)?;
                            }
                            let mut got_payload = vec![0u8; full_payload_bytes];
                            let mut got_sum = vec![0u8; sent_bytes];
                            streams[r].copy_d2h(&mut got_payload, payload[r].buffer)?;
                            streams[r].copy_d2h(&mut got_sum, summed[r].buffer)?;
                            let want_payload: Vec<u8> =
                                expected_bf16[r].iter().flat_map(|w| w.to_le_bytes()).collect();
                            assert_eq!(
                                &got_payload[..sent_bytes],
                                want_payload.as_slice(),
                                "spy={install_spy} mode={mode:?} rank={r} rows={rows}"
                            );
                            if rows < ROWS {
                                assert!(
                                    got_payload[sent_bytes..].iter().all(|&b| b == 0xA5),
                                    "payload tail beyond {sent_bytes} bytes was overwritten: spy={install_spy} mode={mode:?} rank={r} rows={rows}"
                                );
                            }
                            assert_eq!(got_sum, expected_sum, "spy={install_spy} mode={mode:?} rank={r} rows={rows}");
                        }
                    }
                }
                assert_eq!(PEER_ADD_CALLS.load(Ordering::SeqCst), 0);
            }

            // Prefill-wide extent (> DECODE_PEER_COPY_BYTES) exercises the copy_d2d_async branch
            // of `copy_device_ordered` on BOTH rank 0 and rank 1 (verifying device_id binding).
            const WIDE_HIDDEN: usize = 4096;
            const WIDE_ROWS: usize = 128;
            let wide_bytes = WIDE_ROWS * WIDE_HIDDEN * 2;
            assert!(wide_bytes > DECODE_PEER_COPY_BYTES);
            let wide_ranks: [Box<dyn RtxExpertLayer>; 2] = [0, 1].map(|r| {
                Box::new(HostHalf {
                    rank: r as u8,
                    partial: PartialDtype::Bf16,
                    fp8_input: false,
                    hidden: WIDE_HIDDEN,
                    topk: TOPK,
                    output: Allocation::new(devices[r], wide_bytes, crate::shared::memory::TEST).unwrap(),
                }) as Box<dyn RtxExpertLayer>
            });
            let mut wide_pair = Pair::new_with_wire(
                &library,
                rank_devices,
                wide_ranks,
                WIDE_HIDDEN,
                TOPK,
                WIDE_ROWS,
                WIDE_ROWS.min(64),
                1,
                ExchangeDtype::Bf16,
                false,
            )?;
            wide_pair.peer_add_bf16 = Some(host_peer_add_bf16);
            let (_, wide_input_bytes) = make_bf16_bytes(WIDE_ROWS * WIDE_HIDDEN, 11);
            let (wide_ids, wide_weights, wide_id_bytes, wide_weight_bytes) =
                make_routes(WIDE_ROWS, TOPK, 9);
            let wide_inputs = [0, 1].map(|r| Allocation::new(devices[r], wide_bytes, crate::shared::memory::TEST).unwrap());
            let wide_route_ids = [0, 1].map(|r| Allocation::new(devices[r], wide_id_bytes.len(), crate::shared::memory::TEST).unwrap());
            let wide_route_weights = [0, 1].map(|r| Allocation::new(devices[r], wide_weight_bytes.len(), crate::shared::memory::TEST).unwrap());
            let wide_scratch = [0, 1].map(|r| Allocation::new(devices[r], PackedRoutes::new(WIDE_ROWS, TOPK).bytes, crate::shared::memory::TEST).unwrap());
            let wide_payload = [0, 1].map(|r| Allocation::new(devices[r], wide_bytes, crate::shared::memory::TEST).unwrap());
            for r in 0..2 {
                devices[r].run(|| {
                    library.copy_h2d(wide_inputs[r].buffer, &wide_input_bytes)?;
                    library.copy_h2d(wide_route_ids[r].buffer, &wide_id_bytes)?;
                    library.copy_h2d(wide_route_weights[r].buffer, &wide_weight_bytes)
                })?;
            }
            PEER_ADD_CALLS.store(0, Ordering::SeqCst);
            for r in 0..2 {
                // SAFETY: initialized maximum-row buffers on drained startup streams.
                unsafe {
                    wide_pair.prime(
                        r,
                        ExpertInput::Bf16(wide_inputs[r].buffer.ptr),
                        Routes {
                            ids: wide_route_ids[r].buffer.ptr,
                            weights: wide_route_weights[r].buffer.ptr,
                        },
                        WIDE_ROWS,
                        SharedHalf::Bf16(std::ptr::null()),
                        wide_payload[r].buffer.ptr,
                    )?;
                }
            }
            for r in 0..2 {
                devices[r].run(|| library.cuda_zero_bytes(wide_payload[r].buffer, wide_bytes))?;
                // SAFETY: live disjoint buffers on rank stream.
                unsafe {
                    wide_pair.enqueue(
                        r,
                        5,
                        0,
                        WIDE_ROWS,
                        ExpertInput::Bf16(wide_inputs[r].buffer.ptr),
                        Routes {
                            ids: wide_route_ids[r].buffer.ptr,
                            weights: wide_route_weights[r].buffer.ptr,
                        },
                        wide_scratch[r].buffer,
                        SharedHalf::Bf16(std::ptr::null()),
                        wide_payload[r].buffer.ptr,
                        &mut || {},
                    )?;
                }
                streams[r].drain()?;
                let mut got = vec![0u8; wide_bytes];
                streams[r].copy_d2h(&mut got, wide_payload[r].buffer)?;
                let want: Vec<u8> = routed_values(
                    r,
                    5,
                    WIDE_HIDDEN,
                    TOPK,
                    false,
                    &wide_input_bytes,
                    &wide_ids,
                    &wide_weights,
                    WIDE_ROWS,
                )
                .into_iter()
                .flat_map(|v| bf16_of(v).to_le_bytes())
                .collect();
                assert_eq!(got, want, "prefill-wide BF16 null-shared copy on rank {r}");
            }
            assert_eq!(PEER_ADD_CALLS.load(Ordering::SeqCst), 0);
            Ok(())
        }

        #[test]
        fn bf16_partials_with_non_null_shared_still_add_routed_and_shared() -> Result<()> {
            let _guard = PEER_ADD_LOCK.lock().unwrap();
            let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
            let library = fixture.load()?;
            fixture.peer_ordering_model(&library)?;
            let devices = [0, 1].map(|id| Device { library: &library, id });
            let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
            let rank_devices = [0, 1].map(|r| RankDevice {
                device: devices[r].id,
                stream: streams[r].raw,
            });
            let ranks: [Box<dyn RtxExpertLayer>; 2] = [0, 1].map(|r| {
                Box::new(HostHalf {
                    rank: r as u8,
                    partial: PartialDtype::Bf16,
                    fp8_input: false,
                    hidden: HIDDEN,
                    topk: TOPK,
                    output: Allocation::new(devices[r], ROWS * HIDDEN * 2, crate::shared::memory::TEST).unwrap(),
                }) as Box<dyn RtxExpertLayer>
            });
            let mut pair = Pair::new(
                &library,
                rank_devices,
                ranks,
                HIDDEN,
                TOPK,
                ROWS,
                ROWS,
                1,
                ExchangeDtype::Bf16,
            )?;
            // SAFETY: host stand-ins operate on host-memory fixture buffers.
            pair.combine =
                unsafe { FusedCombine::from_host_kernels_for_tests(&library, ExchangeDtype::Bf16) };
            pair.peer_add_bf16 = Some(host_peer_add_bf16);
            let exchange = PeerExchange::new_abortable(
                &library,
                rank_devices,
                2,
                ROWS * HIDDEN * 2,
                ROWS * HIDDEN * 2,
            )?;

            let (_, input_bytes) = make_bf16_bytes(ROWS * HIDDEN, 7);
            let (ids, weights, id_bytes, weight_bytes) = make_routes(ROWS, TOPK, 13);
            let shared_data = [
                make_bf16_bytes(ROWS * HIDDEN, 19),
                make_bf16_bytes(ROWS * HIDDEN, 23),
            ];
            let inputs = [0, 1].map(|r| Allocation::new(devices[r], input_bytes.len(), crate::shared::memory::TEST).unwrap());
            let route_ids = [0, 1].map(|r| Allocation::new(devices[r], id_bytes.len(), crate::shared::memory::TEST).unwrap());
            let route_weights = [0, 1].map(|r| Allocation::new(devices[r], weight_bytes.len(), crate::shared::memory::TEST).unwrap());
            let shared = [0, 1].map(|r| Allocation::new(devices[r], ROWS * HIDDEN * 2, crate::shared::memory::TEST).unwrap());
            let scratch = [0, 1].map(|r| Allocation::new(devices[r], PackedRoutes::new(ROWS, TOPK).bytes, crate::shared::memory::TEST).unwrap());
            let payload = [0, 1].map(|r| Allocation::new(devices[r], ROWS * HIDDEN * 2, crate::shared::memory::TEST).unwrap());
            let summed = [0, 1].map(|r| Allocation::new(devices[r], ROWS * HIDDEN * 2, crate::shared::memory::TEST).unwrap());
            for r in 0..2 {
                devices[r].run(|| {
                    library.copy_h2d(inputs[r].buffer, &input_bytes)?;
                    library.copy_h2d(route_ids[r].buffer, &id_bytes)?;
                    library.copy_h2d(route_weights[r].buffer, &weight_bytes)?;
                    library.copy_h2d(shared[r].buffer, &shared_data[r].1)
                })?;
            }

            PEER_ADD_CALLS.store(0, Ordering::SeqCst);
            for r in 0..2 {
                // SAFETY: initialized maximum-row buffers on drained startup streams.
                unsafe {
                    pair.prime(
                        r,
                        ExpertInput::Bf16(inputs[r].buffer.ptr),
                        Routes {
                            ids: route_ids[r].buffer.ptr,
                            weights: route_weights[r].buffer.ptr,
                        },
                        ROWS,
                        SharedHalf::Bf16(shared[r].buffer.ptr.cast()),
                        payload[r].buffer.ptr,
                    )?;
                }
            }
            assert_eq!(PEER_ADD_CALLS.load(Ordering::SeqCst), 2);

            let mut expected_calls = 2;
            for rows in [1, 7, ROWS] {
                let sent_bytes = pair.combine.payload_bytes(rows, HIDDEN);
                for r in 0..2 {
                    // SAFETY: live disjoint buffers on rank streams.
                    unsafe {
                        pair.enqueue(
                            r,
                            4,
                            0,
                            rows,
                            ExpertInput::Bf16(inputs[r].buffer.ptr),
                            Routes {
                                ids: route_ids[r].buffer.ptr,
                                weights: route_weights[r].buffer.ptr,
                            },
                            scratch[r].buffer,
                            SharedHalf::Bf16(shared[r].buffer.ptr.cast()),
                            payload[r].buffer.ptr,
                            &mut || {},
                        )?;
                    }
                }
                expected_calls += 2;
                assert_eq!(PEER_ADD_CALLS.load(Ordering::SeqCst), expected_calls);
                for r in 0..2 {
                    exchange.push(r, 0, payload[r].buffer.ptr, sent_bytes)?;
                }
                for r in 0..2 {
                    exchange.wait(r, 0)?;
                }
                for stream in &streams {
                    stream.drain()?;
                }
                let expected_part = [0, 1].map(|r| {
                    routed_values(r, 4, HIDDEN, TOPK, false, &input_bytes, &ids, &weights, rows)
                        .into_iter()
                        .zip(&shared_data[r].0[..rows * HIDDEN])
                        .map(|(routed, &sh)| bf16_of(f32_of(bf16_of(routed)) + f32_of(sh)))
                        .collect::<Vec<u16>>()
                });
                let expected_sum: Vec<u8> = expected_part[0]
                    .iter()
                    .zip(&expected_part[1])
                    .flat_map(|(&a, &b)| bf16_of(f32_of(a) + f32_of(b)).to_le_bytes())
                    .collect();
                for r in 0..2 {
                    let recv = exchange.recv(r, 0)?;
                    let (first, second) = if r == 0 {
                        (payload[0].buffer.ptr, recv)
                    } else {
                        (recv, payload[1].buffer.ptr)
                    };
                    // SAFETY: both payloads landed on `r`.
                    unsafe {
                        pair.combine.sum(first, second, summed[r].buffer.ptr.cast(), rows, HIDDEN, streams[r].raw)?;
                    }
                    let mut got_payload = vec![0u8; sent_bytes];
                    let mut got_sum = vec![0u8; sent_bytes];
                    streams[r].copy_d2h(&mut got_payload, payload[r].buffer)?;
                    streams[r].copy_d2h(&mut got_sum, summed[r].buffer)?;
                    let want_payload: Vec<u8> =
                        expected_part[r].iter().flat_map(|w| w.to_le_bytes()).collect();
                    let routed_only: Vec<u8> = routed_values(r, 4, HIDDEN, TOPK, false, &input_bytes, &ids, &weights, rows)
                        .into_iter()
                        .flat_map(|v| bf16_of(v).to_le_bytes())
                        .collect();
                    assert_ne!(want_payload, routed_only, "shared half must contribute");
                    assert_eq!(got_payload, want_payload, "rank={r} rows={rows}");
                    assert_eq!(got_sum, expected_sum, "rank={r} rows={rows}");
                }
            }
            Ok(())
        }

        #[test]
        fn f32_partials_unchanged_for_null_and_non_null_shared() -> Result<()> {
            let _guard = PEER_ADD_LOCK.lock().unwrap();
            let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
            let library = fixture.load()?;
            fixture.peer_ordering_model(&library)?;
            let devices = [0, 1].map(|id| Device { library: &library, id });
            let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
            let rank_devices = [0, 1].map(|r| RankDevice {
                device: devices[r].id,
                stream: streams[r].raw,
            });
            let wire_row = HIDDEN + HIDDEN / 32;
            let input_bytes: Vec<u8> = (0..ROWS * wire_row)
                .map(|i| ((i * 13 + 7) % 63) as u8)
                .collect();
            let (ids, weights, id_bytes, weight_bytes) = make_routes(ROWS, TOPK, 3);
            let shared_data = [
                make_bf16_bytes(ROWS * HIDDEN, 29),
                make_bf16_bytes(ROWS * HIDDEN, 37),
            ];

            for link in [ExchangeDtype::Bf16, ExchangeDtype::F32] {
                for has_shared in [false, true] {
                    let ranks: [Box<dyn RtxExpertLayer>; 2] = [0, 1].map(|r| {
                        Box::new(HostHalf {
                            rank: r as u8,
                            partial: PartialDtype::F32,
                            fp8_input: true,
                            hidden: HIDDEN,
                            topk: TOPK,
                            output: Allocation::new(devices[r], ROWS * HIDDEN * 4, crate::shared::memory::TEST).unwrap(),
                        }) as Box<dyn RtxExpertLayer>
                    });
                    let mut pair = Pair::new_with_wire(
                        &library,
                        rank_devices,
                        ranks,
                        HIDDEN,
                        TOPK,
                        ROWS,
                        ROWS,
                        1,
                        link,
                        true,
                    )?;
                    // SAFETY: host stand-ins operate on host-memory fixture buffers.
                    pair.combine = unsafe { FusedCombine::from_host_kernels_for_tests(&library, link) };
                    pair.peer_add_bf16 = Some(host_peer_add_bf16);

                    let payload_cap = pair.combine.payload_bytes(ROWS, HIDDEN);
                    let wire_scratch_bytes = PackedRoutes::new(ROWS, TOPK).bytes + ROWS * wire_row;
                    let exchange = PeerExchange::new_abortable(
                        &library,
                        rank_devices,
                        2,
                        payload_cap,
                        payload_cap,
                    )?;
                    let inputs = [0, 1].map(|r| Allocation::new(devices[r], input_bytes.len(), crate::shared::memory::TEST).unwrap());
                    let route_ids = [0, 1].map(|r| Allocation::new(devices[r], id_bytes.len(), crate::shared::memory::TEST).unwrap());
                    let route_weights = [0, 1].map(|r| Allocation::new(devices[r], weight_bytes.len(), crate::shared::memory::TEST).unwrap());
                    let shared = [0, 1].map(|r| Allocation::new(devices[r], ROWS * HIDDEN * 2, crate::shared::memory::TEST).unwrap());
                    let scratch = [0, 1].map(|r| Allocation::new(devices[r], wire_scratch_bytes, crate::shared::memory::TEST).unwrap());
                    let payload = [0, 1].map(|r| Allocation::new(devices[r], payload_cap, crate::shared::memory::TEST).unwrap());
                    let summed = [0, 1].map(|r| Allocation::new(devices[r], ROWS * HIDDEN * 2, crate::shared::memory::TEST).unwrap());
                    for r in 0..2 {
                        devices[r].run(|| {
                            library.copy_h2d(inputs[r].buffer, &input_bytes)?;
                            library.copy_h2d(route_ids[r].buffer, &id_bytes)?;
                            library.copy_h2d(route_weights[r].buffer, &weight_bytes)?;
                            library.copy_h2d(shared[r].buffer, &shared_data[r].1)
                        })?;
                    }
                    let shared_ptr = |r: usize| -> *const u16 {
                        if has_shared {
                            shared[r].buffer.ptr.cast()
                        } else {
                            std::ptr::null()
                        }
                    };
                    PEER_ADD_CALLS.store(0, Ordering::SeqCst);
                    for r in 0..2 {
                        // SAFETY: initialized maximum-row buffers on drained startup streams.
                        unsafe {
                            pair.prime(
                                r,
                                ExpertInput::Fp8K32(inputs[r].buffer.ptr),
                                Routes {
                                    ids: route_ids[r].buffer.ptr,
                                    weights: route_weights[r].buffer.ptr,
                                },
                                ROWS,
                                SharedHalf::Bf16(shared_ptr(r)),
                                payload[r].buffer.ptr,
                            )?;
                        }
                    }
                    for rows in [1, 7, ROWS] {
                        let sent_bytes = pair.combine.payload_bytes(rows, HIDDEN);
                        for r in 0..2 {
                            // SAFETY: live disjoint buffers on rank streams.
                            unsafe {
                                pair.enqueue(
                                    r,
                                    5,
                                    0,
                                    rows,
                                    ExpertInput::Fp8K32(inputs[r].buffer.ptr),
                                    Routes {
                                        ids: route_ids[r].buffer.ptr,
                                        weights: route_weights[r].buffer.ptr,
                                    },
                                    scratch[r].buffer,
                                    SharedHalf::Bf16(shared_ptr(r)),
                                    payload[r].buffer.ptr,
                                    &mut || {},
                                )?;
                            }
                        }
                        for r in 0..2 {
                            exchange.push(r, 0, payload[r].buffer.ptr, sent_bytes)?;
                        }
                        for r in 0..2 {
                            exchange.wait(r, 0)?;
                        }
                        for stream in &streams {
                            stream.drain()?;
                        }
                        let exact = [0, 1].map(|r| {
                            let mut vals = routed_values(r, 5, HIDDEN, TOPK, true, &input_bytes, &ids, &weights, rows);
                            if has_shared {
                                for (v, &sh) in vals.iter_mut().zip(&shared_data[r].0[..rows * HIDDEN]) {
                                    *v += f32_of(sh);
                                }
                            }
                            vals
                        });
                        let sent_f32 = exact.clone().map(|vals| {
                            vals.into_iter()
                                .map(|v| if link == ExchangeDtype::F32 { v } else { f32_of(bf16_of(v)) })
                                .collect::<Vec<f32>>()
                        });
                        let expected_sum: Vec<u8> = sent_f32[0]
                            .iter()
                            .zip(&sent_f32[1])
                            .flat_map(|(&a, &b)| bf16_of(a + b).to_le_bytes())
                            .collect();
                        for r in 0..2 {
                            let recv = exchange.recv(r, 0)?;
                            let (first, second) = if r == 0 {
                                (payload[0].buffer.ptr, recv)
                            } else {
                                (recv, payload[1].buffer.ptr)
                            };
                            // SAFETY: both payloads landed on `r`.
                            unsafe {
                                pair.combine.sum(first, second, summed[r].buffer.ptr.cast(), rows, HIDDEN, streams[r].raw)?;
                            }
                            let mut got_payload = vec![0u8; sent_bytes];
                            let mut got_sum = vec![0u8; rows * HIDDEN * 2];
                            streams[r].copy_d2h(&mut got_payload, payload[r].buffer)?;
                            streams[r].copy_d2h(&mut got_sum, summed[r].buffer)?;
                            let want_payload: Vec<u8> = exact[r]
                                .iter()
                                .flat_map(|&v| {
                                    if link == ExchangeDtype::F32 {
                                        v.to_le_bytes().to_vec()
                                    } else {
                                        bf16_of(v).to_le_bytes().to_vec()
                                    }
                                })
                                .collect();
                            assert_eq!(got_payload, want_payload, "link={link:?} shared={has_shared} rank={r} rows={rows}");
                            assert_eq!(got_sum, expected_sum, "link={link:?} shared={has_shared} rank={r} rows={rows}");
                        }
                    }
                    assert_eq!(
                        PEER_ADD_CALLS.load(Ordering::SeqCst),
                        0,
                        "F32 partials must stay on FusedCombine::partial"
                    );
                }
            }
            Ok(())
        }

        #[test]
        fn prime_exercises_passed_shared_half_and_combine_rejects_invalid_buffers() -> Result<()> {
            let _guard = PEER_ADD_LOCK.lock().unwrap();
            let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
            let library = fixture.load()?;
            fixture.peer_ordering_model(&library)?;
            let devices = [0, 1].map(|id| Device { library: &library, id });
            let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
            let rank_devices = [0, 1].map(|r| RankDevice {
                device: devices[r].id,
                stream: streams[r].raw,
            });
            let ranks: [Box<dyn RtxExpertLayer>; 2] = [0, 1].map(|r| {
                Box::new(HostHalf {
                    rank: r as u8,
                    partial: PartialDtype::Bf16,
                    fp8_input: false,
                    hidden: HIDDEN,
                    topk: TOPK,
                    output: Allocation::new(devices[r], ROWS * HIDDEN * 2, crate::shared::memory::TEST).unwrap(),
                }) as Box<dyn RtxExpertLayer>
            });
            let mut pair = Pair::new(
                &library,
                rank_devices,
                ranks,
                HIDDEN,
                TOPK,
                ROWS,
                ROWS,
                1,
                ExchangeDtype::Bf16,
            )?;

            let (_, input_bytes) = make_bf16_bytes(ROWS * HIDDEN, 2);
            let (_, _, id_bytes, weight_bytes) = make_routes(ROWS, TOPK, 1);
            let (_, shared_bytes) = make_bf16_bytes(ROWS * HIDDEN, 41);
            let input = Allocation::new(devices[0], input_bytes.len(), crate::shared::memory::TEST)?;
            let route_ids = Allocation::new(devices[0], id_bytes.len(), crate::shared::memory::TEST)?;
            let route_weights = Allocation::new(devices[0], weight_bytes.len(), crate::shared::memory::TEST)?;
            let shared = Allocation::new(devices[0], shared_bytes.len(), crate::shared::memory::TEST)?;
            let payload = Allocation::new(devices[0], ROWS * HIDDEN * 2, crate::shared::memory::TEST)?;
            devices[0].run(|| {
                library.copy_h2d(input.buffer, &input_bytes)?;
                library.copy_h2d(route_ids.buffer, &id_bytes)?;
                library.copy_h2d(route_weights.buffer, &weight_bytes)?;
                library.copy_h2d(shared.buffer, &shared_bytes)
            })?;

            // Through the fixture's `cuteafd_peer_add_bf16_async` symbol (without the spy),
            // priming with null shared copies routed rows while priming with a non-null shared
            // half invokes `peer_add_bf16` and sums routed + shared into `payload`.
            let read_payload = |buf: CuteafdDeviceBuffer| -> Result<Vec<u8>> {
                let mut out = vec![0u8; ROWS * HIDDEN * 2];
                devices[0].run(|| {
                    streams[0].drain()?;
                    library.copy_d2h_quiescent(&mut out, buf)
                })?;
                Ok(out)
            };
            unsafe {
                pair.prime(
                    0,
                    ExpertInput::Bf16(input.buffer.ptr),
                    Routes {
                        ids: route_ids.buffer.ptr,
                        weights: route_weights.buffer.ptr,
                    },
                    ROWS,
                    SharedHalf::Bf16(std::ptr::null()),
                    payload.buffer.ptr,
                )?;
            }
            let routed_only = read_payload(payload.buffer)?;
            unsafe {
                pair.prime(
                    0,
                    ExpertInput::Bf16(input.buffer.ptr),
                    Routes {
                        ids: route_ids.buffer.ptr,
                        weights: route_weights.buffer.ptr,
                    },
                    ROWS,
                    SharedHalf::Bf16(shared.buffer.ptr.cast()),
                    payload.buffer.ptr,
                )?;
            }
            let with_shared = read_payload(payload.buffer)?;
            assert_ne!(
                with_shared, routed_only,
                "non-null shared prime must add shared half via fixture cuteafd_peer_add_bf16_async"
            );
            for i in 0..ROWS * HIDDEN {
                let r = f32_of(u16::from_le_bytes([routed_only[2 * i], routed_only[2 * i + 1]]));
                let s = f32_of(u16::from_le_bytes([shared_bytes[2 * i], shared_bytes[2 * i + 1]]));
                let got = u16::from_le_bytes([with_shared[2 * i], with_shared[2 * i + 1]]);
                assert_eq!(got, bf16_of(r + s), "element {i} mismatch after fixture peer_add_bf16");
            }

            // With the spy installed, `prime` with non-null shared calls `peer_add_bf16`; `prime`
            // with null shared makes 0 calls.
            pair.peer_add_bf16 = Some(host_peer_add_bf16);
            PEER_ADD_CALLS.store(0, Ordering::SeqCst);
            unsafe {
                pair.prime(
                    0,
                    ExpertInput::Bf16(input.buffer.ptr),
                    Routes {
                        ids: route_ids.buffer.ptr,
                        weights: route_weights.buffer.ptr,
                    },
                    ROWS,
                    SharedHalf::Bf16(std::ptr::null()),
                    payload.buffer.ptr,
                )?;
            }
            assert_eq!(PEER_ADD_CALLS.load(Ordering::SeqCst), 0);
            unsafe {
                pair.prime(
                    0,
                    ExpertInput::Bf16(input.buffer.ptr),
                    Routes {
                        ids: route_ids.buffer.ptr,
                        weights: route_weights.buffer.ptr,
                    },
                    ROWS,
                    SharedHalf::Bf16(shared.buffer.ptr.cast()),
                    payload.buffer.ptr,
                )?;
            }
            assert_eq!(PEER_ADD_CALLS.load(Ordering::SeqCst), 1);

            // Fail-closed validation on empty rows, null output, and null routed+output buffers.
            struct NullOutBackend;
            impl RtxExpertLayer for NullOutBackend {
                fn shard(&self) -> RtxShard { RtxShard::Tp2 { rank: 0 } }
                fn partial(&self) -> PartialDtype { PartialDtype::Bf16 }
                fn uses_fp8_input(&self) -> bool { false }
                fn layers(&self) -> &[usize] { &[4] }
                fn device(&self) -> i32 { 0 }
                fn workspace_bytes(&self) -> usize { 64 }
                fn output(&self) -> *mut c_void { std::ptr::null_mut() }
                unsafe fn enqueue(&mut self, _: usize, _: usize, _: ExpertInput, _: Routes,
                    _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> { unreachable!() }
            }
            let rank0 = pair.ranks[0].borrow();
            let err_zero = unsafe {
                pair.combine_output(&**rank0, SharedHalf::Bf16(std::ptr::null()), payload.buffer.ptr, 0, streams[0].raw)
            }
            .unwrap_err();
            assert!(err_zero.to_string().contains("empty TP2 combine output"), "{err_zero:#}");
            let err_null_out = unsafe {
                pair.combine_output(&**rank0, SharedHalf::Bf16(std::ptr::null()), std::ptr::null_mut(), 1, streams[0].raw)
            }
            .unwrap_err();
            assert!(err_null_out.to_string().contains("buffer is null"), "{err_null_out:#}");
            let err_both_null = unsafe {
                pair.combine_output(&NullOutBackend, SharedHalf::Bf16(std::ptr::null()), std::ptr::null_mut(), 1, streams[0].raw)
            }
            .unwrap_err();
            assert!(err_both_null.to_string().contains("buffer is null"), "{err_both_null:#}");
            Ok(())
        }

        #[test]
        fn enqueue_blocked_matches_unsplit_combine_bitwise_and_rejects_bad_ranges() -> Result<()> {
            use crate::shared::memory::device::{Allocation, Device, Stream};
            let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.configure_device_flags(&library, 0)?;
            fixture.peer_ordering_model(&library)?;
            const ROWS: usize = 13;
            const HIDDEN: usize = 8;
            const TOPK: usize = 2;
            let backend_calls = [std::rc::Rc::new(std::cell::Cell::new(0usize)), std::rc::Rc::new(std::cell::Cell::new(0usize))];
            struct F32Backend<'a> { rank: u8, out: Allocation<'a>, calls: std::rc::Rc<std::cell::Cell<usize>> }
            impl RtxExpertLayer for F32Backend<'_> {
                fn shard(&self) -> RtxShard { RtxShard::Tp2 { rank: self.rank } }
                fn partial(&self) -> PartialDtype { PartialDtype::F32 }
                fn uses_fp8_input(&self) -> bool { false }
                fn layers(&self) -> &[usize] { &[0] }
                fn device(&self) -> i32 { self.out.device.id }
                fn workspace_bytes(&self) -> usize { self.out.buffer.bytes }
                fn output(&self) -> *mut c_void { self.out.buffer.ptr }
                unsafe fn enqueue(&mut self, _: usize, _: usize, _: ExpertInput, _: Routes,
                    _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> {
                    self.calls.set(self.calls.get() + 1);
                    Ok(())
                }
            }
            let devices = [0, 1].map(|id| Device { library: &library, id });
            let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
            let ranks = [0, 1].map(|r| RankDevice { device: devices[r].id, stream: streams[r].raw });
            let routed_vals: Vec<f32> = (0..ROWS * HIDDEN).map(|i| ((i as f32) * 0.137 - 4.25).sin() * 3.0).collect();
            let shared_vals: Vec<f32> = (0..ROWS * HIDDEN).map(|i| ((i as f32) * 0.091 + 1.5).cos() * 1.5).collect();
            let routed_bytes: Vec<u8> = routed_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let shared_bytes: Vec<u8> = shared_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let shared_bf16_bytes: Vec<u8> = shared_vals
                .iter()
                .flat_map(|&v| crate::shared::experts::rtx::combine::host_kernels::bf16_of(v).to_le_bytes())
                .collect();

            for exchange in [ExchangeDtype::Bf16, ExchangeDtype::F32] {
                backend_calls[0].set(0);
                backend_calls[1].set(0);
                let backends: [Box<dyn RtxExpertLayer>; 2] = [0u8, 1].map(|rank| {
                    let out = Allocation::new(devices[rank as usize], ROWS * HIDDEN * 4, crate::shared::memory::TEST).unwrap();
                    devices[rank as usize].run(|| library.copy_h2d(out.buffer, &routed_bytes)).unwrap();
                    Box::new(F32Backend { rank, out, calls: backend_calls[rank as usize].clone() }) as Box<dyn RtxExpertLayer>
                });
                let mut pair = devices[0].run(|| Pair::new(&library, ranks, backends, HIDDEN, TOPK, ROWS, ROWS, 1, exchange))?;
                pair.sum_on_host();
                let alloc = |bytes| Allocation::new(devices[0], bytes, crate::shared::memory::TEST);
                let (input, ids, weights, scratch) = (alloc(ROWS * HIDDEN * 2)?, alloc(ROWS * TOPK * 4)?, alloc(ROWS * TOPK * 4)?, alloc(256)?);
                let (shared, shared_bf16, sum, whole_out, blocked_out) = (alloc(ROWS * HIDDEN * 4)?, alloc(ROWS * HIDDEN * 2)?,
                    alloc(ROWS * HIDDEN * 4)?, alloc(ROWS * HIDDEN * 4)?, alloc(ROWS * HIDDEN * 4)?);
                devices[0].run(|| {
                    library.copy_h2d(shared.buffer, &shared_bytes)?;
                    library.copy_h2d(shared_bf16.buffer, &shared_bf16_bytes)
                })?;
                let routes = Routes { ids: ids.buffer.ptr, weights: weights.buffer.ptr };
                let half = SharedHalf::F32 { half: shared.buffer, sum: sum.buffer };
                for r in 0..2 {
                    let s = Allocation::new(devices[r], ROWS * HIDDEN * 4, crate::shared::memory::TEST)?;
                    let sm = Allocation::new(devices[r], ROWS * HIDDEN * 4, crate::shared::memory::TEST)?;
                    let o = Allocation::new(devices[r], ROWS * HIDDEN * 4, crate::shared::memory::TEST)?;
                    // SAFETY: initialized fixture buffers on drained streams.
                    unsafe { pair.prime(r, ExpertInput::Bf16(input.buffer.ptr), routes, ROWS, SharedHalf::F32 { half: s.buffer, sum: sm.buffer }, o.buffer.ptr)?; }
                }

                let blocks = [0..4, 4..9, 9..ROWS];
                for (label, shared_half) in [
                    ("F32", half),
                    ("Bf16", SharedHalf::Bf16(shared_bf16.buffer.ptr.cast())),
                ] {
                    // SAFETY: initialized fixture buffers on rank 0's stream.
                    unsafe {
                        pair.enqueue(0, 0, 0, ROWS, ExpertInput::Bf16(input.buffer.ptr), routes, scratch.buffer, shared_half, whole_out.buffer.ptr, &mut || {})?;
                    }
                    let before_blocked = backend_calls[0].get();
                    let mut seen = Vec::new();
                    // SAFETY: initialized fixture buffers on rank 0's stream.
                    unsafe {
                        pair.enqueue_blocked(0, 0, 0, ROWS, ExpertInput::Bf16(input.buffer.ptr), routes, scratch.buffer, shared_half, blocked_out.buffer.ptr,
                            &blocks, &mut |idx, range| { seen.push((idx, range)); Ok(()) }, &mut || {})?;
                    }
                    assert_eq!(backend_calls[0].get(), before_blocked + 1, "routed backend must execute exactly once for all rows ({label})");
                    assert_eq!(seen, vec![(0, 0..4), (1, 4..9), (2, 9..ROWS)]);
                    let payload_bytes = pair.combine.payload_bytes(ROWS, HIDDEN);
                    let (mut a, mut b) = (vec![0u8; payload_bytes], vec![0u8; payload_bytes]);
                    devices[0].run(|| {
                        library.copy_d2h_quiescent(&mut a, CuteafdDeviceBuffer { bytes: payload_bytes, ..whole_out.buffer })?;
                        library.copy_d2h_quiescent(&mut b, CuteafdDeviceBuffer { bytes: payload_bytes, ..blocked_out.buffer })
                    })?;
                    assert_eq!(a, b, "blocked combine must match whole combine bit-for-bit for {exchange:?} with {label} shared half");
                }

                // Invalid block partitions are rejected before touching anything.
                for bad in [&[][..], &[0..5][..], &[1..ROWS][..], &[0..4, 5..ROWS][..], &[0..4, 4..4, 4..ROWS][..], &[0..ROWS + 1][..]] {
                    let res = unsafe {
                        pair.enqueue_blocked(0, 0, 0, ROWS, ExpertInput::Bf16(input.buffer.ptr), routes, scratch.buffer, half,
                            blocked_out.buffer.ptr, bad, &mut |_, _| Ok(()), &mut || {})
                    };
                    assert!(res.is_err(), "accepted invalid block partition {bad:?}");
                }
            }
            Ok(())
        }

        #[test]
        fn bf16_routed_with_f32_shared_half_matches_fp32_oracle_and_live_sum() -> Result<()> {
            use crate::shared::experts::rtx::combine::host_kernels::{bf16_of, f32_of};
            use crate::shared::memory::device::{Allocation, Device, Stream};
            let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.configure_device_flags(&library, 0)?;
            fixture.peer_ordering_model(&library)?;
            const ROWS: usize = 8;
            const LIVE_ROWS: usize = 3;
            const HIDDEN: usize = 16;
            const TOPK: usize = 2;

            struct Bf16Backend<'a> { rank: u8, out: Allocation<'a> }
            impl RtxExpertLayer for Bf16Backend<'_> {
                fn shard(&self) -> RtxShard { RtxShard::Tp2 { rank: self.rank } }
                fn partial(&self) -> PartialDtype { PartialDtype::Bf16 }
                fn uses_fp8_input(&self) -> bool { false }
                fn layers(&self) -> &[usize] { &[0] }
                fn device(&self) -> i32 { self.out.device.id }
                fn workspace_bytes(&self) -> usize { self.out.buffer.bytes }
                fn output(&self) -> *mut c_void { self.out.buffer.ptr }
                unsafe fn enqueue(&mut self, _: usize, _: usize, _: ExpertInput, _: Routes,
                    _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> { Ok(()) }
            }

            let devices = [0, 1].map(|id| Device { library: &library, id });
            let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
            let ranks = [0, 1].map(|r| RankDevice { device: devices[r].id, stream: streams[r].raw });

            let routed_bf16: Vec<u16> = (0..ROWS * HIDDEN)
                .map(|i| bf16_of((((i * 19 + 5) % 41) as f32 - 20.0) * 0.125))
                .collect();
            let shared_f32: Vec<f32> = (0..ROWS * HIDDEN)
                .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.0625 + 0.001953125)
                .collect();
            let routed_bytes: Vec<u8> = routed_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let shared_bytes: Vec<u8> = shared_f32.iter().flat_map(|v| v.to_le_bytes()).collect();

            // FP32 exchange must refuse BF16 routed partials fail-closed.
            let f32_backends: [Box<dyn RtxExpertLayer>; 2] = [0u8, 1].map(|rank| {
                let out = Allocation::new(devices[rank as usize], ROWS * HIDDEN * 2, crate::shared::memory::TEST).unwrap();
                Box::new(Bf16Backend { rank, out }) as Box<dyn RtxExpertLayer>
            });
            let f32_err = devices[0]
                .run(|| Pair::new(&library, ranks, f32_backends, HIDDEN, TOPK, ROWS, ROWS, 1, ExchangeDtype::F32))
                .err()
                .expect("FP32 exchange must refuse BF16 routed partials");
            assert!(f32_err.to_string().contains("FP32 exchange requires FP32 routed partials"), "{f32_err:#}");

            let exchange = ExchangeDtype::Bf16;
            {
                let backends: [Box<dyn RtxExpertLayer>; 2] = [0u8, 1].map(|rank| {
                    let out = Allocation::new(devices[rank as usize], ROWS * HIDDEN * 2, crate::shared::memory::TEST).unwrap();
                    devices[rank as usize].run(|| library.copy_h2d(out.buffer, &routed_bytes)).unwrap();
                    Box::new(Bf16Backend { rank, out }) as Box<dyn RtxExpertLayer>
                });
                let mut pair = devices[0].run(|| Pair::new(&library, ranks, backends, HIDDEN, TOPK, ROWS, ROWS, 1, exchange))?;
                pair.sum_on_host();
                let alloc = |bytes| Allocation::new(devices[0], bytes, crate::shared::memory::TEST);
                let (shared, sum, out) = (alloc(ROWS * HIDDEN * 4)?, alloc(ROWS * HIDDEN * 4)?, alloc(ROWS * HIDDEN * 4)?);
                devices[0].run(|| library.copy_h2d(shared.buffer, &shared_bytes))?;
                let rank0 = pair.ranks[0].borrow();
                // SAFETY: initialized fixture buffers on rank 0's stream.
                unsafe {
                    pair.combine_output(
                        &**rank0,
                        SharedHalf::F32 { half: shared.buffer, sum: sum.buffer },
                        out.buffer.ptr,
                        ROWS,
                        streams[0].raw,
                    )?;
                }
                let payload_bytes = pair.combine.payload_bytes(ROWS, HIDDEN);
                let mut got = vec![0u8; payload_bytes];
                devices[0].run(|| library.copy_d2h_quiescent(&mut got, CuteafdDeviceBuffer { bytes: payload_bytes, ..out.buffer }))?;
                let expected: Vec<u8> = shared_f32
                    .iter()
                    .zip(&routed_bf16)
                    .flat_map(|(&sh, &rt)| bf16_of(sh + f32_of(rt)).to_le_bytes())
                    .collect();
                assert_eq!(got, expected, "Bf16 routed + F32 shared half mismatch");

                // Short shared-half buffer must fail closed before launching the kernel.
                let short_half = CuteafdDeviceBuffer { bytes: ROWS * HIDDEN * 4 - 4, ..shared.buffer };
                let err = unsafe {
                    pair.combine_output(
                        &**rank0,
                        SharedHalf::F32 { half: short_half, sum: sum.buffer },
                        out.buffer.ptr,
                        ROWS,
                        streams[0].raw,
                    )
                }
                .unwrap_err();
                assert!(err.to_string().contains("shared half"), "{err:#}");

                // `_live` sum updates rows `0..LIVE_ROWS` and leaves inactive tail rows `LIVE_ROWS..ROWS` untouched.
                let sentinel = vec![0xA5u8; ROWS * HIDDEN * 2];
                let (live_out, live_rows) = (alloc(ROWS * HIDDEN * 2)?, alloc(4)?);
                devices[0].run(|| {
                    library.copy_h2d(live_out.buffer, &sentinel)?;
                    library.copy_h2d(live_rows.buffer, &(LIVE_ROWS as i32).to_le_bytes())
                })?;
                // SAFETY: initialized fixture buffers; `sum_live` reads `0..LIVE_ROWS` and writes `live_out[0..LIVE_ROWS]`.
                unsafe {
                    pair.combine.sum_live(
                        out.buffer.ptr,
                        out.buffer.ptr,
                        live_out.buffer.ptr.cast(),
                        ROWS,
                        HIDDEN,
                        live_rows.buffer.ptr.cast(),
                        streams[0].raw,
                    )?;
                }
                let mut got_live = vec![0u8; ROWS * HIDDEN * 2];
                devices[0].run(|| library.copy_d2h_quiescent(&mut got_live, live_out.buffer))?;
                let active_bytes = LIVE_ROWS * HIDDEN * 2;
                assert_eq!(&got_live[active_bytes..], &sentinel[active_bytes..], "inactive tail rows mutated");
                let expected_active: Vec<u8> = shared_f32[..LIVE_ROWS * HIDDEN]
                    .iter()
                    .zip(&routed_bf16[..LIVE_ROWS * HIDDEN])
                    .flat_map(|(&sh, &rt)| {
                        let half = f32_of(bf16_of(sh + f32_of(rt)));
                        bf16_of(half + half).to_le_bytes()
                    })
                    .collect();
                assert_eq!(&got_live[..active_bytes], expected_active.as_slice(), "active live rows mismatch");
            }
            Ok(())
        }
    }
}
