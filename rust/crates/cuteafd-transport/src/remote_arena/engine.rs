//! One-sided RC RDMA verbs engine: multi-transfer scheduling, direct-CQ waits/barriers,
//! and `#408` 5-step terminal error-drain (`ib_drain_sq`) (RFC #425 R2 §§ 1, 3, B3, I1, I2, I7).

use crate::remote_arena::error::{BackendPostError, RemoteArenaError};
use crate::remote_arena::lifecycle::NativeArenaContext;
use crate::remote_arena::port_budget::PortBudget;
use crate::remote_arena::window::{
    drain_marker_wr_id, pack_wr_id, CreditWindow, ErrorCqeOutcome, PostedWr, RetiredWr,
    TransferId, OP24_MAX,
};
use cuteafd_core::remote_arena::{
    REMOTE_ARENA_DRAIN_BOUND_MS, REMOTE_ARENA_MAX_CHAIN, REMOTE_ARENA_MAX_POLL,
};
use cuteafd_ffi::remote_arena::{
    CuteafdRemoteArenaOp, CuteafdRemoteArenaQp, CuteafdRemoteArenaWc, RemoteArenaOpcode,
    RemoteArenaRole, CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
};
use cuteafd_ffi::NativeLibrary;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// One local/remote RDMA operation inside a logical transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferOp {
    pub local_region: u32,
    pub local_offset: u64,
    pub remote_offset: u64,
    pub rkey: u32,
    pub bytes: u32,
}

/// Optional ownership guard kept alive by a transfer until every WR completes OR `#408` drain
/// destroys the QP set (guaranteeing DMA quiescence before landing/source buffers recycle).
pub type TransferHold = Box<dyn Send>;

/// Process-terminal failure sink invoked as step 5 of `#408` drain (RFC §3, I2).
pub type FailureSink = Arc<dyn Fn(&str) + Send + Sync>;

/// Production failure sink wiring arena QP errors to process-terminal `crate::health`.
pub fn production_failure_sink() -> FailureSink {
    Arc::new(|reason: &str| {
        crate::health::record_failure(format!("RemoteArena terminal failure: {reason}"));
    })
}

/// Configuration for [`RemoteArenaEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineConfig {
    /// Upper bound for polling `ib_drain_sq` marker flushes across all QPs (RFC §3: ~0.5 s).
    /// Values exceeding [`REMOTE_ARENA_DRAIN_BOUND_MS`] are clamped in [`RemoteArenaEngine::fail_and_drain`]
    /// so step 3 always enforces a bounded deadline.
    pub drain_timeout: Duration,
    /// Optional per-rank in-flight RDMA_WRITE byte bound (RFC I7: 400G->100G outcast pacing).
    pub max_inflight_write_bytes: Option<usize>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            drain_timeout: Duration::from_millis(REMOTE_ARENA_DRAIN_BOUND_MS),
            max_inflight_write_bytes: None,
        }
    }
}

/// Current lifecycle state of a [`RemoteArenaEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineState {
    Active,
    Terminal { reason: String },
}

/// Proven DMA quiescence outcome recorded by `#408` terminal error-drain (`fail_and_drain`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalState {
    /// Every QP drained to ERR, every signaled flush marker arrived with zero residual WRs,
    /// and `destroy_set()` succeeded (DMA quiescence proven; transfer holds released).
    Quiescent,
    /// One or more `#408` drain steps failed or timed out (DMA quiescence unproven; transfer
    /// holds retained via `mem::forget` to prevent use-after-DMA).
    Unproven,
}

/// Low-level verbs QP-set backend (real `NativeLibrary` FFI or deterministic CPU mock).
pub trait RemoteArenaBackend: Send {
    fn num_qps(&self) -> usize;
    fn qp_nums(&self) -> Vec<u32>;
    fn window_per_qp(&self) -> usize;
    fn max_msg_sz(&self) -> u32;

    /// Posts a single-opcode chain (`1..=16` ops) on `qp_idx`, returning exact posted count.
    fn post(
        &mut self,
        qp_idx: usize,
        opcode: RemoteArenaOpcode,
        ops: &[CuteafdRemoteArenaOp],
    ) -> Result<u32, BackendPostError>;

    /// Polls up to `out.len().min(32)` completions from the shared CQ.
    fn poll(&mut self, out: &mut [CuteafdRemoteArenaWc]) -> Result<usize, RemoteArenaError>;

    /// `ib_drain_sq`: transitions `qp_idx` to `IBV_QPS_ERR` and posts a signaled 0-byte marker.
    fn drain_qp(&mut self, qp_idx: usize, marker_wr_id: u64) -> Result<(), RemoteArenaError>;

    /// Destroys only this QP set (QPs + CQ); retains all MRs on parent context.
    fn destroy_set(&mut self) -> Result<(), RemoteArenaError>;

    /// Optional coordinator RDMA `(device, port)` identity for per-port own-traffic accounting.
    fn rdma_port(&self) -> Option<(&str, u32)> {
        None
    }
}

/// Production [`RemoteArenaBackend`] backed by `libcuteafd_native` Appendix A FFI.
pub struct NativeRemoteArenaBackend {
    library: Arc<NativeLibrary>,
    set: *mut c_void,
    qp_nums: Vec<u32>,
    window_per_qp: usize,
    max_msg_sz: u32,
    destroyed: bool,
    // Dropped strictly after `Drop::drop` destroys `self.set`.
    _ctx_guard: Option<Arc<NativeArenaContext>>,
}

// SAFETY: `NativeRemoteArenaBackend` owns `set` exclusively and serializes mutating verbs calls
// through `&mut self`; `library` keeps the native DSO alive for the entire handle lifetime.
unsafe impl Send for NativeRemoteArenaBackend {}

impl NativeRemoteArenaBackend {
    /// Creates an initiator QP set on a live native RemoteArena context.
    ///
    /// # Safety
    /// `ctx` must be a live handle returned by `NativeLibrary::remote_arena_open` and must
    /// outlive this backend.
    pub unsafe fn create_initiator_set(
        library: Arc<NativeLibrary>,
        ctx: *mut c_void,
        qps: u32,
        window: u32,
        max_msg_sz: u32,
    ) -> Result<(Self, Vec<CuteafdRemoteArenaQp>), RemoteArenaError> {
        // SAFETY: caller upholds `ctx` liveness; `library` remains pinned in `Self`.
        let (set, descriptors) = unsafe {
            library
                .remote_arena_create_set(ctx, RemoteArenaRole::Initiator, qps, window)
                .map_err(|e| RemoteArenaError::Backend(format!("{e:#}")))?
        };
        let qp_nums = descriptors.iter().map(|d| d.qpn).collect();
        Ok((
            Self {
                library,
                set,
                qp_nums,
                window_per_qp: window as usize,
                max_msg_sz,
                destroyed: false,
                _ctx_guard: None,
            },
            descriptors,
        ))
    }

    /// Safe initiator QP-set constructor retaining an `Arc<NativeArenaContext>` so the parent
    /// verbs context stays alive until after this QP set is destroyed.
    pub fn create_initiator_set_on_context(
        ctx: Arc<NativeArenaContext>,
        qps: u32,
        window: u32,
    ) -> Result<(Self, Vec<CuteafdRemoteArenaQp>), RemoteArenaError> {
        let library = Arc::clone(ctx.library());
        let raw = ctx.raw();
        let max_msg_sz = ctx.caps().max_msg_sz.max(1);
        // SAFETY: `ctx` is pinned inside `Self::_ctx_guard` until after `Drop::drop` destroys `set`.
        let (mut backend, descriptors) =
            unsafe { Self::create_initiator_set(library, raw, qps, window, max_msg_sz)? };
        backend._ctx_guard = Some(ctx);
        Ok((backend, descriptors))
    }

    /// Connects one QP in this set to `peer` with negotiated `depth` (verified via `ibv_query_qp`).
    pub fn connect_qp(
        &mut self,
        qp_idx: usize,
        peer: &CuteafdRemoteArenaQp,
        depth: u32,
    ) -> Result<(), RemoteArenaError> {
        if self.destroyed {
            return Err(RemoteArenaError::Backend("QP set already destroyed".into()));
        }
        let qp_u32 = u32::try_from(qp_idx)
            .map_err(|_| RemoteArenaError::InvalidArgument(format!("invalid qp_idx {qp_idx}")))?;
        // SAFETY: `self.set` is live and owned exclusively while `!self.destroyed`.
        unsafe {
            self.library
                .remote_arena_connect(self.set, qp_u32, peer, depth)
                .map_err(|e| RemoteArenaError::Backend(format!("{e:#}")))
        }
    }
}

impl RemoteArenaBackend for NativeRemoteArenaBackend {
    fn num_qps(&self) -> usize {
        self.qp_nums.len()
    }

    fn qp_nums(&self) -> Vec<u32> {
        self.qp_nums.clone()
    }

    fn window_per_qp(&self) -> usize {
        self.window_per_qp
    }

    fn max_msg_sz(&self) -> u32 {
        self.max_msg_sz
    }

    fn rdma_port(&self) -> Option<(&str, u32)> {
        self._ctx_guard
            .as_ref()
            .map(|ctx| (ctx.selection().device.as_str(), ctx.selection().port))
    }

    fn post(
        &mut self,
        qp_idx: usize,
        opcode: RemoteArenaOpcode,
        ops: &[CuteafdRemoteArenaOp],
    ) -> Result<u32, BackendPostError> {
        if self.destroyed {
            return Err(BackendPostError {
                posted: 0,
                requested: u32::try_from(ops.len()).unwrap_or(u32::MAX),
                detail: "QP set already destroyed".into(),
            });
        }
        let qp_u32 = u32::try_from(qp_idx).unwrap_or(u32::MAX);
        // SAFETY: `self.set` is live; caller owns buffers and holds until completion/drain.
        unsafe {
            self.library
                .remote_arena_post(self.set, qp_u32, opcode, ops)
                .map_err(|err| BackendPostError {
                    posted: err.posted,
                    requested: err.requested,
                    detail: format!("{:#}", err.source),
                })
        }
    }

    fn poll(&mut self, out: &mut [CuteafdRemoteArenaWc]) -> Result<usize, RemoteArenaError> {
        if self.destroyed {
            return Err(RemoteArenaError::Backend("QP set already destroyed".into()));
        }
        // SAFETY: `self.set` is live and `out` is a writable slice.
        unsafe {
            self.library
                .remote_arena_poll(self.set, out)
                .map_err(|e| RemoteArenaError::Backend(format!("{e:#}")))
        }
    }

    fn drain_qp(&mut self, qp_idx: usize, marker_wr_id: u64) -> Result<(), RemoteArenaError> {
        if self.destroyed {
            return Err(RemoteArenaError::Backend("QP set already destroyed".into()));
        }
        let qp_u32 = u32::try_from(qp_idx)
            .map_err(|_| RemoteArenaError::InvalidArgument(format!("invalid qp_idx {qp_idx}")))?;
        // SAFETY: `self.set` is live.
        unsafe {
            self.library
                .remote_arena_drain_qp(self.set, qp_u32, marker_wr_id)
                .map_err(|e| RemoteArenaError::Backend(format!("{e:#}")))
        }
    }

    fn destroy_set(&mut self) -> Result<(), RemoteArenaError> {
        if self.destroyed {
            return Ok(());
        }
        // SAFETY: `self.set` is owned exclusively; mark destroyed only on native success.
        unsafe {
            self.library
                .remote_arena_destroy_set(self.set)
                .map_err(|e| RemoteArenaError::Backend(format!("{e:#}")))?;
        }
        self.set = std::ptr::null_mut();
        self.destroyed = true;
        Ok(())
    }
}

impl Drop for NativeRemoteArenaBackend {
    fn drop(&mut self) {
        if !self.destroyed && !self.set.is_null() {
            if let Err(err) = self.destroy_set() {
                tracing::error!(%err, "failed to destroy NativeRemoteArenaBackend on drop");
            }
        }
    }
}

struct PendingOp {
    transfer_id: TransferId,
    op24: u32,
    opcode: RemoteArenaOpcode,
    op: TransferOp,
}

struct InFlightTransfer {
    opcode: RemoteArenaOpcode,
    remaining_wrs: usize,
    hold: Option<TransferHold>,
}

/// Multi-transfer one-sided RDMA verbs engine over one RemoteArena QP set.
pub struct RemoteArenaEngine<B: RemoteArenaBackend> {
    backend: B,
    window: CreditWindow,
    config: EngineConfig,
    state: EngineState,
    /// Proven `#408` drain outcome once `EngineState::Terminal` is entered (`None` while active).
    terminal_state: Option<TerminalState>,
    failure_sink: FailureSink,
    next_transfer_id: u64,
    next_qp_cursor: usize,
    pending_ops: VecDeque<PendingOp>,
    pending_read_bytes: usize,
    /// Strictly live in-flight transfers; entries are evicted immediately on completion or drain.
    transfers: HashMap<TransferId, InFlightTransfer>,
    /// Transfers that were still in-flight when `fail_and_drain` ran; entries are retired on query.
    failed_transfers: HashSet<TransferId>,
    /// Optional per-`(device, port)` byte counter for shared-port foreign-traffic attribution.
    port_traffic: Option<Arc<crate::traffic::RemoteArenaPortCounter>>,
    /// The port's read budget, if this engine was joined to one (`attach_port_budget`).
    port_budget: Option<Arc<PortBudget>>,
    writeback: bool,
}

impl<B: RemoteArenaBackend> RemoteArenaEngine<B> {
    pub fn new(backend: B, config: EngineConfig) -> Result<Self, RemoteArenaError> {
        Self::with_failure_sink(backend, config, production_failure_sink())
    }

    pub fn with_failure_sink(
        backend: B,
        config: EngineConfig,
        failure_sink: FailureSink,
    ) -> Result<Self, RemoteArenaError> {
        let qp_nums = backend.qp_nums();
        let window_per_qp = backend.window_per_qp();
        let window = CreditWindow::new(&qp_nums, window_per_qp)?;
        let port_traffic = backend
            .rdma_port()
            .map(|(device, port)| crate::traffic::register_remote_arena_port(device, port));
        Ok(Self {
            backend,
            window,
            config,
            state: EngineState::Active,
            terminal_state: None,
            failure_sink,
            next_transfer_id: 1,
            next_qp_cursor: 0,
            pending_ops: VecDeque::new(),
            pending_read_bytes: 0,
            transfers: HashMap::new(),
            failed_transfers: HashSet::new(),
            port_traffic,
            port_budget: None,
            writeback: false,
        })
    }

    pub fn state(&self) -> &EngineState {
        &self.state
    }

    /// Returns the proven `#408` drain outcome once the engine has entered `EngineState::Terminal`,
    /// or `None` while the engine is still `EngineState::Active`.
    pub fn terminal_state(&self) -> Option<TerminalState> {
        self.terminal_state
    }

    /// Whether no posted WR can still touch local memory: nothing is in flight on an active
    /// engine, or the terminal drain proved quiescence.
    pub fn dma_quiescent(&self) -> bool {
        match self.terminal_state {
            None => self.window.in_flight_wrs() == 0,
            Some(state) => state == TerminalState::Quiescent,
        }
    }

    pub fn config(&self) -> EngineConfig {
        self.config
    }

    /// Updates `max_inflight_write_bytes` between idle trials on an active engine (RFC I7 / G0
    /// matched interleaved A/B without QP teardown or switch flow-hash re-rolls).
    pub fn set_max_inflight_write_bytes(
        &mut self,
        limit: Option<usize>,
    ) -> Result<(), RemoteArenaError> {
        self.ensure_active()?;
        if self.window.in_flight_wrs() != 0 || !self.pending_ops.is_empty() {
            return Err(RemoteArenaError::InvalidArgument(
                "cannot update max_inflight_write_bytes while operations are in flight or pending"
                    .into(),
            ));
        }
        self.config.max_inflight_write_bytes = limit;
        Ok(())
    }
    pub fn is_terminal(&self) -> bool {
        matches!(self.state, EngineState::Terminal { .. })
    }

    /// Returns `true` iff this engine is terminal AND `#408` drain proved full DMA quiescence
    /// (all QPs transitioned to ERR, all markers flushed, zero residual WRs, QP set destroyed).
    pub fn is_drain_quiescent(&self) -> bool {
        self.terminal_state == Some(TerminalState::Quiescent)
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Replaces where this engine reports a failed QP set. For engines whose loss must not
    /// end the server (the default sink records a process-terminal failure).
    pub fn set_failure_sink(&mut self, sink: FailureSink) {
        self.failure_sink = sink;
    }

    /// Joins this engine to its port's read budget (`PortBudget::for_port`). Callers take a
    /// credit per read and pass it to `submit` as the transfer's hold, so it returns at the
    /// completion or a proven drain; a drain that proves nothing closes the port.
    /// Refused, with nothing changed, if the budget is for another RDMA device or port than
    /// this engine's, or while this engine has transfers pending (`port_budget_fits`).
    pub fn attach_port_budget(&mut self, budget: Arc<PortBudget>) -> Result<(), RemoteArenaError> {
        self.port_budget_fits(&budget)?;
        if self.writeback {
            return Err(RemoteArenaError::InvalidArgument("writeback port is bound at attach".into()));
        }
        self.port_budget = Some(budget);
        Ok(())
    }

    /// Whether `budget` may account for this engine: not if both know their RDMA device and
    /// port and these differ (a budget made with `PortBudget::new` and a backend that does
    /// not know its port are not checked), and not while transfers are pending: those hold
    /// no credit of `budget`, so it would grant more than its limits.
    pub fn port_budget_fits(&self, budget: &PortBudget) -> Result<(), RemoteArenaError> {
        if self.in_flight_wrs() != 0 || self.pending_ops_len() != 0 {
            return Err(RemoteArenaError::InvalidArgument("a port budget is attached only to an engine without pending transfers".into()));
        }
        match (self.backend.rdma_port(), budget.port()) {
            (Some(mine), Some(its)) if mine != its => Err(RemoteArenaError::InvalidArgument(format!(
                "the port budget of {}:{} does not account for an engine on {}:{}", its.0, its.1, mine.0, mine.1))),
            _ => Ok(()),
        }
    }

    /// Bind before commit. Native backends must use the process-wide budget
    /// for their local port, regardless of the responder's device name.
    pub(super) fn bind_writeback_port(&mut self, budget: &Arc<PortBudget>) -> Result<(), RemoteArenaError> {
        if self.config.max_inflight_write_bytes == Some(0) {
            return Err(RemoteArenaError::InvalidArgument("zero writeback byte limit".into()));
        }
        if self.backend.num_qps() != 1 || self.backend.max_msg_sz() < 8 {
            return Err(RemoteArenaError::InvalidArgument("writeback requires one readback-capable QP".into()));
        }
        if let Some((device, port)) = self.backend.rdma_port() {
            if !Arc::ptr_eq(budget, &PortBudget::for_port(device, port)) {
                return Err(RemoteArenaError::InvalidArgument("wrong writeback port budget".into()));
            }
        }
        if budget.closed() {
            return Err(RemoteArenaError::InvalidArgument("writeback port closed".into()));
        }
        self.attach_port_budget(Arc::clone(budget))?;
        self.writeback = true;
        Ok(())
    }

    pub fn port_budget(&self) -> Option<&Arc<PortBudget>> {
        self.port_budget.as_ref()
    }

    pub fn in_flight_wrs(&self) -> usize {
        self.window.in_flight_wrs()
    }

    pub fn in_flight_write_bytes(&self) -> usize {
        self.window.in_flight_write_bytes()
    }

    pub fn in_flight_read_bytes(&self) -> usize {
        self.window.in_flight_read_bytes()
    }

    /// Total RDMA_READ bytes currently posted in hardware SQs or queued in `pending_ops`.
    pub fn outstanding_read_bytes(&self) -> usize {
        self.window
            .in_flight_read_bytes()
            .saturating_add(self.pending_read_bytes)
    }

    pub fn pending_ops_len(&self) -> usize {
        self.pending_ops.len()
    }

    pub fn live_table_len(&self) -> usize {
        self.window.live_table_len()
    }

    pub fn qp_in_flight(&self, qp_idx: usize) -> usize {
        self.window.qp_in_flight(qp_idx)
    }

    /// Number of currently tracked in-flight transfers (bounded by live in-flight work; 0 when idle).
    pub fn in_flight_transfers_len(&self) -> usize {
        self.transfers.len()
    }

    #[cfg(test)]
    pub(crate) fn failed_transfers_len(&self) -> usize {
        self.failed_transfers.len()
    }

    fn ensure_active(&self) -> Result<(), RemoteArenaError> {
        match &self.state {
            EngineState::Active => Ok(()),
            EngineState::Terminal { reason } => Err(RemoteArenaError::Terminal {
                reason: reason.clone(),
            }),
        }
    }

    /// Submits one single-opcode logical transfer (`1..=OP24_MAX` ops) and immediately posts
    /// as many bounded chains (`<= 16` WRs each) as fit in the QP set's SQ windows (RFC I1).
    pub fn submit(
        &mut self,
        opcode: RemoteArenaOpcode,
        ops: Vec<TransferOp>,
        hold: Option<TransferHold>,
    ) -> Result<TransferId, RemoteArenaError> {
        self.submit_slice(opcode, &ops, hold)
    }

    /// Submit preallocated descriptors. The pending queue copies each operation
    /// before return so the caller can reuse its chain buffer immediately.
    pub fn submit_slice(
        &mut self,
        opcode: RemoteArenaOpcode,
        ops: &[TransferOp],
        hold: Option<TransferHold>,
    ) -> Result<TransferId, RemoteArenaError> {
        self.ensure_active()?;
        if ops.is_empty() {
            return Err(RemoteArenaError::InvalidArgument(
                "RemoteArena transfer requires at least one op".into(),
            ));
        }
        if ops.len() > OP24_MAX as usize {
            return Err(RemoteArenaError::InvalidArgument(format!(
                "RemoteArena transfer op count {} exceeds 24-bit limit {OP24_MAX}",
                ops.len()
            )));
        }
        let max_msg_sz = self.backend.max_msg_sz();
        for (idx, op) in ops.iter().enumerate() {
            if op.bytes == 0 || op.bytes > max_msg_sz {
                return Err(RemoteArenaError::InvalidArgument(format!(
                    "transfer op {idx} byte length {} must be in 1..={max_msg_sz}",
                    op.bytes
                )));
            }
            if op.remote_offset.checked_add(u64::from(op.bytes)).is_none() {
                return Err(RemoteArenaError::InvalidArgument(format!(
                    "transfer op {idx} remote_offset overflows u64"
                )));
            }
            if op.local_offset.checked_add(u64::from(op.bytes)).is_none() {
                return Err(RemoteArenaError::InvalidArgument(format!(
                    "transfer op {idx} local_offset overflows u64"
                )));
            }
        }

        let transfer_id = TransferId(self.next_transfer_id);
        self.next_transfer_id = self
            .next_transfer_id
            .checked_add(1)
            .ok_or_else(|| RemoteArenaError::InvalidArgument("transfer_id overflow".into()))?;
        let total = ops.len();
        self.transfers.insert(
            transfer_id,
            InFlightTransfer {
                opcode,
                remaining_wrs: total,
                hold,
            },
        );
        for (idx, op) in ops.iter().copied().enumerate() {
            if opcode == RemoteArenaOpcode::Read {
                self.pending_read_bytes =
                    self.pending_read_bytes.saturating_add(op.bytes as usize);
            }
            self.pending_ops.push_back(PendingOp {
                transfer_id,
                op24: idx as u32,
                opcode,
                op,
            });
        }

        // RFC I1: post immediately inside submit (no deferred tick-only posting).
        if let Err(err) = self.pump() {
            // `transfer_id` is never returned to the caller on submit failure.
            self.failed_transfers.remove(&transfer_id);
            return Err(err);
        }
        Ok(transfer_id)
    }

    /// Slides pending ops onto available QPs in bounded single-opcode chains (`<= 16` WRs),
    /// respecting both per-QP SQ window credits and optional `max_inflight_write_bytes` (RFC I7).
    pub fn pump(&mut self) -> Result<usize, RemoteArenaError> {
        self.ensure_active()?;
        let num_qps = self.window.num_qps();
        let mut total_posted = 0usize;

        while !self.pending_ops.is_empty() {
            let mut made_progress = false;
            for _ in 0..num_qps {
                if self.pending_ops.is_empty() {
                    break;
                }
                let qp_idx = self.next_qp_cursor % num_qps;
                self.next_qp_cursor = (qp_idx + 1) % num_qps;

                let avail = self.window.qp_available_credits(qp_idx);
                if avail == 0 {
                    continue;
                }

                let mut head_opcode = self.pending_ops.front().unwrap().opcode;
                let mut chain_start = 0;
                let max_chain = avail.min(REMOTE_ARENA_MAX_CHAIN);
                let mut chain_len = 0usize;
                let mut planned_write_bytes = 0usize;

                for pending in self.pending_ops.iter().take(max_chain) {
                    // RFC B3: chains carry a single opcode only.
                    if pending.opcode != head_opcode {
                        break;
                    }
                    if head_opcode == RemoteArenaOpcode::Write {
                        if let Some(limit) = self.config.max_inflight_write_bytes {
                            let projected = self
                                .window
                                .in_flight_write_bytes()
                                .saturating_add(planned_write_bytes)
                                .saturating_add(pending.op.bytes as usize);
                            // Allow one single op when nothing is in flight so oversized ops never deadlock.
                            if projected > limit
                                && (self.window.in_flight_write_bytes() > 0 || chain_len > 0)
                            {
                                break;
                            }
                            planned_write_bytes =
                                planned_write_bytes.saturating_add(pending.op.bytes as usize);
                        }
                    }
                    chain_len += 1;
                }

                if chain_len == 0 {
                    // A write-byte limit does not constrain reads. Preserve FIFO within
                    // each opcode and bypass stalled writes while SQ credits remain.
                    if self.pending_read_bytes == 0 {
                        return Ok(total_posted);
                    }
                    head_opcode = RemoteArenaOpcode::Read;
                    chain_start = self.pending_ops.iter().position(|op| op.opcode == head_opcode)
                        .expect("pending read bytes require a queued read");
                    chain_len = self.pending_ops.range(chain_start..).take(max_chain)
                        .take_while(|op| op.opcode == head_opcode).count();
                }

                let seqs = match self.window.reserve_sequences(chain_len) {
                    Ok(seqs) => seqs,
                    Err(err) => return Err(self.fail_and_drain(err.to_string())),
                };

                let mut raw_ops = Vec::with_capacity(chain_len);
                let mut posted_meta = Vec::with_capacity(chain_len);
                for (i, pending) in self.pending_ops.drain(chain_start..chain_start + chain_len).enumerate() {
                    if pending.opcode == RemoteArenaOpcode::Read {
                        self.pending_read_bytes = self
                            .pending_read_bytes
                            .saturating_sub(pending.op.bytes as usize);
                    }
                    let seq = seqs[i];
                    let wr_id = pack_wr_id(seq, pending.op24)?;
                    let signaled =
                        head_opcode == RemoteArenaOpcode::Read || (i + 1 == chain_len);
                    raw_ops.push(CuteafdRemoteArenaOp {
                        local_region: pending.op.local_region,
                        rkey: pending.op.rkey,
                        bytes: pending.op.bytes,
                        local_offset: pending.op.local_offset,
                        remote_offset: pending.op.remote_offset,
                        wr_id,
                    });
                    posted_meta.push(PostedWr {
                        seq,
                        op24: pending.op24,
                        transfer_id: pending.transfer_id,
                        opcode: head_opcode,
                        bytes: pending.op.bytes,
                        signaled,
                    });
                }

                match self.backend.post(qp_idx, head_opcode, &raw_ops) {
                    Ok(posted) if posted as usize == chain_len => {
                        self.record_posted_port_bytes(head_opcode, &posted_meta);
                        if let Err(err) = self.window.record_posted(qp_idx, &posted_meta) {
                            return Err(self.fail_and_drain(err.to_string()));
                        }
                        total_posted += chain_len;
                        made_progress = true;
                    }
                    Ok(posted) => {
                        // Defensive: backend returned Ok with posted < requested; treat identically
                        // to partial post failure (record prefix 0..posted, drain, fail closed).
                        let prefix = (posted as usize).min(chain_len);
                        self.record_posted_port_bytes(head_opcode, &posted_meta[..prefix]);
                        let _ = self.window.record_posted(qp_idx, &posted_meta[..prefix]);
                        let detail = format!(
                            "short post on qp {qp_idx}: posted {prefix}/{chain_len}"
                        );
                        let _ = self.fail_and_drain(detail.clone());
                        return Err(RemoteArenaError::PostFailed {
                            qp_idx,
                            posted: prefix as u32,
                            requested: chain_len as u32,
                            detail,
                        });
                    }
                    Err(post_err) => {
                        // RFC B3: record exact 0..posted prefix that entered SQ, then #408 drain!
                        let prefix = (post_err.posted as usize).min(chain_len);
                        if prefix > 0 {
                            self.record_posted_port_bytes(head_opcode, &posted_meta[..prefix]);
                            let _ = self.window.record_posted(qp_idx, &posted_meta[..prefix]);
                        }
                        let err = RemoteArenaError::PostFailed {
                            qp_idx,
                            posted: prefix as u32,
                            requested: chain_len as u32,
                            detail: post_err.detail.clone(),
                        };
                        let _ = self.fail_and_drain(err.to_string());
                        return Err(err);
                    }
                }
            }
            if !made_progress {
                break;
            }
        }

        Ok(total_posted)
    }

    /// Polls the shared CQ once (up to 32 CQEs), retires sequences in order via each QP's FIFO,
    /// releases completed transfer holds, and pumps any queued ops.
    pub fn poll_once(&mut self) -> Result<usize, RemoteArenaError> {
        let retired_count = self.poll_completions()?;
        if !self.pending_ops.is_empty() {
            self.pump()?;
        }
        Ok(retired_count)
    }

    /// Reap already posted work without pumping the submission queue.
    pub(super) fn poll_completions(&mut self) -> Result<usize, RemoteArenaError> {
        self.ensure_active()?;
        let mut wcs = [CuteafdRemoteArenaWc::default(); REMOTE_ARENA_MAX_POLL];
        let count = match self.backend.poll(&mut wcs) {
            Ok(n) => n.min(REMOTE_ARENA_MAX_POLL),
            Err(err) => return Err(self.fail_and_drain(err.to_string())),
        };
        let mut retired_count = 0usize;

        for wc in &wcs[..count] {
            if wc.status != CUTEAFD_REMOTE_ARENA_WC_SUCCESS {
                // RFC B3: NEVER inspect wc.opcode on non-SUCCESS CQE.
                let _ = self.window.retire_error_cqe(wc);
                let err = RemoteArenaError::CompletionError {
                    qp_num: wc.qp_num,
                    wr_id: wc.wr_id,
                    status: wc.status,
                    vendor_err: wc.vendor_err,
                };
                let _ = self.fail_and_drain(err.to_string());
                return Err(err);
            }
            let retired = match self.window.retire_success_cqe(wc) {
                Ok(wrs) => wrs,
                Err(err) => {
                    let _ = self.fail_and_drain(err.to_string());
                    return Err(err);
                }
            };
            retired_count += retired.len();
            self.apply_retired_success(&retired);
        }

        Ok(retired_count)
    }

    /// Non-blocking completion check that reads already-polled engine state **without** polling
    /// the CQ (for callers that already called [`Self::poll_once`] in the same cycle).
    ///
    /// Preserves the same idempotent retirement and terminal-error semantics as [`Self::completed`]:
    /// - Returns `Ok(true)` once every WR of `id` has completed (including on repeated queries
    ///   while active).
    /// - Returns `Ok(false)` while `id` still has in-flight or queued WRs.
    /// - Returns `Err(RemoteArenaError::UnknownTransfer(id))` for never-submitted IDs.
    /// - Once `EngineState::Terminal` is entered, returns `Err(RemoteArenaError::TransferFailed)`
    ///   once for transfers that were in-flight at crash time, and `Err(RemoteArenaError::Terminal)`
    ///   thereafter or for already-retired IDs.
    pub fn completed_polled(&mut self, id: TransferId) -> Result<bool, RemoteArenaError> {
        if id.0 == 0 || id.0 >= self.next_transfer_id {
            return Err(RemoteArenaError::UnknownTransfer(id));
        }
        if let EngineState::Terminal { reason } = &self.state {
            if self.failed_transfers.remove(&id) {
                return Err(RemoteArenaError::TransferFailed {
                    transfer_id: id,
                    reason: reason.clone(),
                });
            }
            return Err(RemoteArenaError::Terminal {
                reason: reason.clone(),
            });
        }
        Ok(!self.transfers.contains_key(&id))
    }

    /// Non-blocking completion check that **polls the CQ directly** (RFC I1).
    ///
    /// Completion checks are intentionally **idempotent** for retired transfer IDs so the engine's
    /// live tracking table stays strictly `O(in-flight)` without retaining unbounded ID history:
    /// - Returns `Ok(true)` once every WR of `id` has completed, including on repeated queries of
    ///   a previously retired ID while the engine remains active.
    /// - Returns `Ok(false)` while `id` still has in-flight or queued WRs.
    /// - Returns `Err(RemoteArenaError::UnknownTransfer(id))` for never-submitted IDs (`id == 0`
    ///   or `id >= next_transfer_id`).
    /// - Once the engine enters `EngineState::Terminal`, returns
    ///   `Err(RemoteArenaError::TransferFailed)` (once, draining the crash-time failure record)
    ///   for IDs that were in-flight at crash time, and `Err(RemoteArenaError::Terminal)` for
    ///   already-retired IDs or repeat queries after `TransferFailed`.
    pub fn completed(&mut self, id: TransferId) -> Result<bool, RemoteArenaError> {
        if id.0 == 0 || id.0 >= self.next_transfer_id {
            return Err(RemoteArenaError::UnknownTransfer(id));
        }
        if let EngineState::Terminal { reason } = &self.state {
            if self.failed_transfers.remove(&id) {
                return Err(RemoteArenaError::TransferFailed {
                    transfer_id: id,
                    reason: reason.clone(),
                });
            }
            return Err(RemoteArenaError::Terminal {
                reason: reason.clone(),
            });
        }
        self.poll_once()?;
        Ok(!self.transfers.contains_key(&id))
    }

    /// Polls the CQ directly up to `timeout` until transfer `id` completes (RFC I1).
    /// Returns `Ok(true)` when completed, `Ok(false)` if timed out cleanly.
    /// Saturated/overflowing timeouts (e.g. `Duration::MAX`) wait without a deadline.
    pub fn wait(&mut self, id: TransferId, timeout: Duration) -> Result<bool, RemoteArenaError> {
        let deadline = Instant::now().checked_add(timeout);
        loop {
            if self.completed(id)? {
                return Ok(true);
            }
            if let Some(deadline) = deadline {
                if Instant::now() >= deadline {
                    return Ok(false);
                }
            }
            std::hint::spin_loop();
        }
    }

    /// Polls the CQ directly until EVERY submitted and queued WR across the QP set has
    /// completed (RFC I1), ensuring storage can be reused safely.
    /// Saturated/overflowing timeouts (e.g. `Duration::MAX`) wait without a deadline.
    pub fn release_barrier(&mut self, timeout: Duration) -> Result<(), RemoteArenaError> {
        let deadline = Instant::now().checked_add(timeout);
        loop {
            self.poll_once()?;
            if self.window.in_flight_wrs() == 0 && self.pending_ops.is_empty() {
                debug_assert!(self.transfers.is_empty());
                return Ok(());
            }
            if let Some(deadline) = deadline {
                if Instant::now() >= deadline {
                    return Err(RemoteArenaError::Timeout {
                        operation: "release_barrier",
                        timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
                    });
                }
            }
            std::hint::spin_loop();
        }
    }

    /// Executes the `#408` 5-step terminal error-drain sequence (RFC §3, B3, I2):
    /// 1. Close the gate (reject all subsequent submissions).
    /// 2. `drain_qp` every QP in the set (`IBV_QPS_ERR` + signaled 0-byte marker).
    /// 3. Poll CQ bounded by `config.drain_timeout` until every QP's marker flush arrives
    ///    (ignoring `wc.opcode` on all non-SUCCESS completions).
    /// 4. Destroy the QP set (retaining MRs on the parent context).
    /// 5. Release all transfer holds strictly after proven DMA quiescence (or retain via
    ///    `mem::forget` if quiescence is unproven) and mark incomplete transfers failed.
    /// 6. Call the process-terminal failure sink (`health::record_failure`).
    pub fn fail_and_drain(&mut self, reason: impl Into<String>) -> RemoteArenaError {
        let reason = reason.into();
        if let EngineState::Terminal {
            reason: existing,
        } = &self.state
        {
            return RemoteArenaError::Terminal {
                reason: existing.clone(),
            };
        }

        let drain_started = Instant::now();

        // Step 1: Close the gate immediately and drop unposted pending ops.
        self.state = EngineState::Terminal {
            reason: reason.clone(),
        };
        self.terminal_state = Some(TerminalState::Unproven);
        self.pending_ops.clear();
        self.pending_read_bytes = 0;

        // Step 2: Transition every QP to ERR and post a signaled 0-byte flush marker.
        let mut drain_notes = Vec::new();
        let mut failed_drain_qps = 0usize;
        for qp_idx in 0..self.window.num_qps() {
            let marker = drain_marker_wr_id(qp_idx);
            match self.backend.drain_qp(qp_idx, marker) {
                Ok(()) => self.window.mark_drain_marker_posted(qp_idx),
                Err(err) => {
                    failed_drain_qps += 1;
                    drain_notes.push(format!("drain_qp({qp_idx}): {err}"));
                }
            }
        }

        // Step 3: Poll CQ until every posted marker flushes, always enforcing a bounded deadline
        // clamped to `REMOTE_ARENA_DRAIN_BOUND_MS` (~0.5 s) so large/MAX timeouts cannot hang drain.
        let bounded_timeout = self
            .config
            .drain_timeout
            .min(Duration::from_millis(REMOTE_ARENA_DRAIN_BOUND_MS));
        let now = Instant::now();
        let deadline = now.checked_add(bounded_timeout).unwrap_or(now);
        let mut wcs = [CuteafdRemoteArenaWc::default(); REMOTE_ARENA_MAX_POLL];
        while !self.window.all_posted_markers_flushed() {
            match self.backend.poll(&mut wcs) {
                Ok(0) => {
                    if Instant::now() >= deadline {
                        break;
                    }
                    std::hint::spin_loop();
                }
                Ok(n) => {
                    for wc in &wcs[..n.min(REMOTE_ARENA_MAX_POLL)] {
                        if wc.status == CUTEAFD_REMOTE_ARENA_WC_SUCCESS {
                            if let Ok(retired) = self.window.retire_success_cqe(wc) {
                                // Only update counts; do not drop holds before step 4 destroys set!
                                self.apply_retired_during_drain(&retired);
                            }
                        } else {
                            // RFC B3: NEVER inspect wc.opcode on non-SUCCESS CQE.
                            let _outcome: ErrorCqeOutcome = self.window.retire_error_cqe(wc);
                        }
                    }
                }
                Err(err) => {
                    drain_notes.push(format!("poll during drain: {err}"));
                    break;
                }
            }
        }

        let unflushed_markers = self.window.pending_marker_count();
        if unflushed_markers > 0 || self.window.in_flight_wrs() > 0 {
            drain_notes.push(format!(
                "drain timeout with {unflushed_markers} unflushed markers and {} residual WRs",
                self.window.in_flight_wrs()
            ));
            let _ = self.window.force_flush_all();
        }

        // Step 4: Destroy the QP set (retains MRs on ctx).
        if let Err(err) = self.backend.destroy_set() {
            drain_notes.push(format!("destroy_set: {err}"));
        }

        // Step 5: Release transfer holds ONLY when DMA quiescence is proven (every QP drained,
        // every marker flushed, zero residual WRs, and QP set destroyed). Otherwise retain holds
        // via `mem::forget` rather than recycling buffers while the HCA may still DMA.
        let quiescent = drain_notes.is_empty();
        if !quiescent {
            if let Some(budget) = &self.port_budget {
                // The window may have been force-flushed. Inspect retained
                // transfers on this engine, never another client's port credits.
                if self.writeback || self.transfers.values().any(|transfer| transfer.opcode == RemoteArenaOpcode::Write) {
                    budget.quarantine_writeback();
                } else {
                    budget.unproven();
                }
            }
        }
        let full_reason = if quiescent {
            reason
        } else {
            format!("{reason} [drain: {}]", drain_notes.join("; "))
        };
        for (transfer_id, mut inflight) in self.transfers.drain() {
            if let Some(h) = inflight.hold.take() {
                if quiescent {
                    drop(h);
                } else {
                    tracing::error!(
                        transfer_id = transfer_id.0,
                        "RemoteArena DMA quiescence unproven after drain; retaining TransferHold to prevent use-after-DMA"
                    );
                    std::mem::forget(h);
                }
            }
            self.failed_transfers.insert(transfer_id);
        }

        self.state = EngineState::Terminal {
            reason: full_reason.clone(),
        };
        self.terminal_state = Some(if quiescent {
            TerminalState::Quiescent
        } else {
            TerminalState::Unproven
        });

        let drain_ms = drain_started.elapsed().as_secs_f64() * 1000.0;
        tracing::error!(
            drain_ms = format_args!("{drain_ms:.3}"),
            quiescent,
            failed_drain_qps,
            unflushed_markers,
            reason = %full_reason,
            "RemoteArena terminal failure drain complete"
        );

        // Step 6: Record process-terminal failure (`health::record_failure`).
        (self.failure_sink)(&full_reason);

        if unflushed_markers > 0 || failed_drain_qps > 0 {
            RemoteArenaError::DrainIncomplete {
                pending_markers: unflushed_markers,
                failed_drain_qps,
                detail: full_reason,
            }
        } else {
            RemoteArenaError::Terminal {
                reason: full_reason,
            }
        }
    }

    fn record_posted_port_bytes(&self, opcode: RemoteArenaOpcode, posted: &[PostedWr]) {
        let Some(counter) = self.port_traffic.as_ref() else {
            return;
        };
        let bytes = posted
            .iter()
            .fold(0u64, |acc, wr| acc.saturating_add(u64::from(wr.bytes)));
        if bytes == 0 {
            return;
        }
        match opcode {
            RemoteArenaOpcode::Read => counter.read_posted(bytes),
            RemoteArenaOpcode::Write => counter.write_posted(bytes),
        }
    }

    fn apply_retired_success(&mut self, retired: &[RetiredWr]) {
        if let Some(counter) = self.port_traffic.as_ref() {
            let read_bytes = retired
                .iter()
                .filter(|wr| wr.opcode == RemoteArenaOpcode::Read)
                .fold(0u64, |acc, wr| acc.saturating_add(u64::from(wr.bytes)));
            if read_bytes > 0 {
                counter.read_completed(read_bytes);
            }
        }
        for wr in retired {
            let finished = if let Some(inflight) = self.transfers.get_mut(&wr.transfer_id) {
                inflight.remaining_wrs = inflight.remaining_wrs.saturating_sub(1);
                inflight.remaining_wrs == 0
            } else {
                false
            };
            if finished {
                // Drop hold and immediately evict entry so `transfers` stays strictly O(in-flight).
                if let Some(mut inflight) = self.transfers.remove(&wr.transfer_id) {
                    drop(inflight.hold.take());
                }
            }
        }
    }

    fn apply_retired_during_drain(&mut self, retired: &[RetiredWr]) {
        for wr in retired {
            if let Some(inflight) = self.transfers.get_mut(&wr.transfer_id) {
                inflight.remaining_wrs = inflight.remaining_wrs.saturating_sub(1);
            }
        }
    }
}
