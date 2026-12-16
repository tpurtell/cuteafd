//! Paired routed execution, canonical routes and fused payloads on serialized rank streams.
use crate::shared::experts::exl3::execution::Exl3Modules;
use super::{
    ExchangeDtype, ExpertInput, FusedCombine, PartialDtype, RouteCheck, RouteIdentity, RouteSource,
    Routes, RtxExpertLayer, RtxShard, routes::SlotRouteChecks,
};
use crate::shared::{
    memory::HostAllocation,
    peer_split::{PeerExchange, RankDevice},
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{expert_usage::UsagePhase, CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary};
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
    // Test-only (`shared::fault`): fail a recoverable boundary before its body
    // queues anything, exercising the same request-local path every adopter uses.
    let result = if cancel.is_some() && crate::shared::fault::fire(crate::shared::fault::Site::BeforeSubmission) {
        Err(RecoverableStepError::new(Recovery::BeforeSubmission,
            "injected failure before submission (dev fault hook)").into())
    } else {
        body(&guard.scope())
    };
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

pub use cuteafd_loader_glm5::placement::families::glm5::local_physical::PackedRoutes;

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

    pub fn uses_fp8_input(&self) -> bool { self.backend.borrow().uses_fp8_input() }
    pub fn group_rows(&self, rows: usize) -> Result<usize> { self.backend.borrow().group_rows(rows) }
    pub fn weight_read_bytes(&self) -> Result<usize> { self.backend.borrow().weight_read_bytes() }
    pub fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str) -> Result<()> { self.backend.try_borrow()?.allocation_receipts(inventory, name) }

    /// Resolves lazy backend capacities outside CUDA graph capture (#2544 / #2609).
    /// # Safety
    /// Input, routes, shared and output are live initialized buffers of `rows` rows on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prime_whole(&self, input: ExpertInput, routes: Routes, rows: usize,
        shared: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer, stream: *mut c_void,
        library: &NativeLibrary) -> Result<()> {
        ensure!(rows > 0 && rows <= self.max_rows, "whole routed prime outside admitted extent");
        let mut backend = self.backend.try_borrow_mut()?;
        // SAFETY: startup operands are initialized and exclusively owned on this serialized stream.
        unsafe {
            backend.prime(input, routes, stream)?;
            for capacity in [1, 16, 80, 128, 256, 1024, 4096] {
                if capacity <= rows || capacity == 4096 {
                    backend.enqueue(self.layers[0], capacity.min(rows), input, routes, stream, &mut || {})?;
                }
            }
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
    primed: Primed,
    /// Input bytes per row a source broadcast carries (the backends' input
    /// dtype: FP8 K32 wire or BF16 rows); 0 when routes only.
    wire_row_bytes: usize,
    ranks: [RefCell<Box<dyn RtxExpertLayer + 'a>>; 2],
    pub combine: FusedCombine<'a>,
    pub routes: PeerExchange<'a>,
    source: Cell<RouteSource>,
    /// Per-slot max-row pinned route copies per layer, allocated before a
    /// call's first peer wait and retained (never replaced) across units.
    checks: RefCell<Option<SlotRouteChecks<BTreeMap<usize, [HostAllocation<'a>; 2]>>>>,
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
                for (layer, ranks) in layers {
                    for (rank, host) in ranks.iter().enumerate() {
                        inventory.pinned(&format!("{name}.checks.{slot}.{layer}.{rank}"), host.buffer)?;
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
        for (rank, backend) in ranks.iter().enumerate() {
            ensure!(
                backend.shard() == RtxShard::Tp2 { rank: rank as u8 }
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
            layers,
            primed: Primed::default(),
            wire_row_bytes,
            ranks: ranks.map(RefCell::new),
            combine: FusedCombine::new(library, exchange)?,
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
        })
    }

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
        let storage = (0..self.lanes).map(|_| self.layers.iter().map(|&layer| {
            let hosts = (0..2).map(|rank| self.routes.on(rank, ||
                HostAllocation::new(self.library, cuteafd_loader_glm5::placement::families::glm5::local_physical::route_check_bytes(self.max_rows, self.topk)?, Tag::staging("experts/route-checks")))).collect::<Result<Vec<_>>>()?;
            Ok((layer, hosts.try_into().map_err(|_| anyhow::anyhow!("two ranks"))?))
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
            Ok(storage.iter().map(|(&layer, hosts)| RouteCheck { layer, rows, topk,
                ranks: hosts.each_ref().map(|h| {
                    let bytes = h.bytes();
                    [&bytes[..section], &bytes[full..full + section]].concat()
                }) }).collect())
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
    /// # Safety
    /// Initialized maximum-capacity input/routes are live on rank's drained startup stream.
    pub unsafe fn prime(
        &self,
        rank: usize,
        input: ExpertInput,
        routes: Routes,
        rows: usize,
        shared: *const u16,
        out: *mut c_void,
    ) -> Result<()> {
        self.routes.on(rank, || {
            let mut backend = self.ranks[rank].borrow_mut();
            let stream = self.devices[rank].stream;
            // SAFETY: caller owns initialized startup buffers; no peer waits exist.
            unsafe {
                backend.prime(input, routes, stream)?;
                for capacity in [1, 16, 80, 128, 256, 1024, 4096] {
                    if capacity <= rows || capacity == 4096 {
                        backend.enqueue(
                            self.layers[0],
                            capacity.min(rows),
                            input,
                            routes,
                            stream,
                            &mut || {},
                        )?;
                    }
                }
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
        shared: *const u16,
        out: *mut c_void,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        // SAFETY: backend output and caller's shared/output buffers are disjoint and stream-ordered.
        unsafe {
            match backend.partial() {
                PartialDtype::F32 => self.combine.partial(
                    backend.output().cast(),
                    shared,
                    out,
                    rows,
                    self.hidden,
                    stream,
                ),
                PartialDtype::Bf16 => self.library.peer_add_bf16(
                    backend.output(),
                    shared.cast(),
                    out,
                    rows * self.hidden,
                    stream,
                ),
            }
        }
    }

    /// Enqueue -> combine consumes shared backend scratch before another lane can reuse it.
    /// # Safety
    /// Inputs/routes/shared/payload are live on rank's stream, sized for rows, with disjoint output.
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
        shared: *const u16,
        out: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<()> {
        let broadcast = (self.source.get() == RouteSource::Broadcast).then_some(Broadcast { source: 0, wire: false });
        // SAFETY: forwarded unchanged; the caller upholds this function's contract.
        unsafe { self.enqueue_with(rank, layer, lane, rows, input, routes, scratch, shared, out, broadcast, abort) }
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
        shared: *const u16,
        out: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<()> {
        ensure!(source < 2 && self.wire_row_bytes > 0, "source broadcast needs a wire-capable pair");
        // SAFETY: forwarded unchanged; the caller upholds this function's contract.
        unsafe { self.enqueue_with(rank, layer, lane, rows, input, routes, scratch, shared, out,
            Some(Broadcast { source, wire: true }), abort) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn enqueue_with(
        &self,
        rank: usize,
        layer: usize,
        lane: usize,
        rows: usize,
        mut input: ExpertInput,
        mut routes: Routes,
        scratch: CuteafdDeviceBuffer,
        shared: *const u16,
        out: *mut c_void,
        broadcast: Option<Broadcast>,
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
                let host = storage.get(&layer).context("route diagnostics omit a TP2 layer")?[rank].buffer;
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
                backend.enqueue(layer, rows, input, routes, stream, &mut abort_once)?;
                self.combine_output(&**backend, shared, out, rows, stream)?;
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
    pub fn exl3(package: &'p std::path::Path) -> Self {
        Self::Exl3 { package, selection: super::RtxSelectionPolicy::CanonicalDecode }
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
            OwnerPolicy::Exl3 { package, selection } =>
                super::exl3::Exl3Tp2::allocation_sizes_for_selection_aligned(package,
                    geometry.hidden as usize, capacity as usize,
                    cuteafd_core::Exl3RowPolicy::for_geometry(geometry), selection,
                    super::exl3::Exl3Tp2::input_format_for(geometry),
                    crate::shared::experts::exl3::execution::Exl3Prefill::A16,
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

    #[cfg(any(test, feature = "test-support"))]
    pub fn rank_output(&self, rank: usize) -> CuteafdDeviceBuffer {
        self.ranks[rank].execution.allocation().buffer
    }
    #[cfg(any(test, feature = "test-support"))]
    pub fn rank_stream(&self, rank: usize) -> &crate::shared::memory::device::Stream<'a> {
        &self.ranks[rank].stream
    }

    /// # Safety
    /// Each rank input remains complete and immutable through completion or
    /// cancellation drainage. Deferred callers retain all buffers until their
    /// enclosing chain completes; lanes never share execution state.
    pub async unsafe fn execute(
        &mut self,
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
                rank.execution.backend_mut().enqueue(
                    layer,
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
            let exl3 = OwnerPolicy::exl3(std::path::Path::new("fixture"));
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
}
