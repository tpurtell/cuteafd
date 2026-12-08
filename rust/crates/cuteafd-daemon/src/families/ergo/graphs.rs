//! Rank-local decode/verify graph segments. No peer waits, network dispatch,
//! or host table uploads may run inside captured segments. Local EXL3 uses
//! device-grouped routes; peer exchange and Spark wave ops stay outside capture.
//! First touch runs eagerly so lazy CUDA allocations settle before subsequent
//! captures; only first-touch or opt-in census boundaries drain streams.
use crate::shared::{
    decode_graph::{
        self, GraphBank, GraphOwner, ProjectionThreshold,
        census::{Launch, LaunchCoverage},
        check_bucket_thresholds,
        device::{Basis, Cycle, EventCycles, Preference, Site},
    },
    memory::device::Device,
};
use anyhow::{Result, ensure};
use cuteafd_loader::placement::graph_reserve::Resolved;
use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    ffi::c_void,
    rc::Rc,
};

pub(super) const SITES: &decode_graph::sites::Table = &[(
    "ergo.segment",
    decode_graph::sites::Scope::Local,
    "execution.rs: rank-local decode/verify segments (Attention, DenseFfn, \
     LocalMoe, AttentionProduce, AttentionFinish, DenseProduce, DenseResidual, \
     RouteQuant, SharedProduce, SharedFfn, SharedFinishAndRoute, SharedFinish, \
     LocalExperts, LocalCombineFinish, Residual, Head) captured on each rank's \
     exclusive stream; prefill, scoring, token/metadata H2D uploads, TP2 \
     PeerExchange push/wait/DIRECT and Spark waves send/land/combine stay \
     outside capture",
)];

/// Keep early CLI preflight and the observer's create_new path identical.
pub(super) fn reserve_census_path(trace: &std::path::Path, rank: usize) -> std::path::PathBuf {
    trace.with_extension(format!("ergo-reserve-rank-{rank}.jsonl"))
}

pub(super) fn spans() -> bool {
    decode_graph::sites::spans(SITES, "ergo.segment", false)
}

pub(crate) const TARGET_BASE_BUCKETS: [usize; 8] = [1, 4, 8, 16, 32, 64, 96, 128];

/// Compute Ergo target decode/verify row buckets up to `head_rows`, merging any
/// native projection crossovers below `head_rows` so padding never straddles a kernel boundary.
pub(crate) fn row_buckets(head_rows: usize, thresholds: &[usize]) -> Result<Vec<usize>> {
    ensure!(head_rows > 0, "Ergo decode row capacity must be positive");
    let mut buckets: Vec<usize> = TARGET_BASE_BUCKETS
        .into_iter()
        .chain(thresholds.iter().copied())
        .chain(std::iter::once(head_rows))
        .filter(|&b| b > 0 && b <= head_rows)
        .collect();
    buckets.sort_unstable();
    buckets.dedup();
    Ok(buckets)
}

/// Validate target buckets against projection switch points (`Exl3RowPolicy::Nearest` at `1, 16, 80`).
pub(crate) fn validate_target_buckets(
    head_rows: usize,
    linear_thresholds: &[usize],
    has_exl3: bool,
) -> Result<Vec<usize>> {
    let mut all_thresholds = linear_thresholds.to_vec();
    let mut checks: Vec<ProjectionThreshold> = linear_thresholds
        .iter()
        .copied()
        .filter(|&t| t > 0 && t < head_rows)
        .map(|skinny_rows| ProjectionThreshold {
            name: "ergo.linear",
            skinny_rows,
        })
        .collect();
    if has_exl3 {
        for &edge in &[1usize, 16, 80] {
            if edge < head_rows {
                all_thresholds.push(edge);
                checks.push(ProjectionThreshold {
                    name: "ergo.exl3",
                    skinny_rows: edge,
                });
            }
        }
    }
    let buckets = row_buckets(head_rows, &all_thresholds)?;
    check_bucket_thresholds(&buckets, &checks)?;
    Ok(buckets)
}

/// The one row-key function: a decode/verify lookup ([`JoinedGraphs::bucket_rows`])
/// and the startup prewarm (`execution::prewarm_scratch`) both key `rows` through
/// it over the bank's ladder: the padded ladder, or the zero-waste
/// `live_rows::ladder` once `--decode-graph-buckets` resolves active.
pub(crate) fn bucket_rows(rows: usize, buckets: &[usize]) -> usize {
    buckets.iter().copied().find(|&b| b >= rows).unwrap_or(rows)
}

pub(crate) fn capture_cycle(cycle: Cycle) -> bool {
    matches!(cycle, Cycle::Decode | Cycle::Verify)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Section {
    /// TP1: full attention (pre_norm + qkv + qkv_post + full/swa + commit + wo + finish_branch).
    Attention,
    /// TP1: full dense FFN (pre_norm + dense_up + relu2 + dense_down + finish_branch).
    DenseFfn,
    /// TP1: full local MoE layer (pre_norm + shared_up + relu2 + shared_down + route + local + local_combine + add_shared + finish_branch).
    LocalMoe,
    /// TP2: attention pre-reduce (pre_norm + qkv + qkv_post + full/swa + commit + project(AttentionOut)).
    AttentionProduce,
    /// TP2: attention post-reduce (`parity` selects `Channel::Attention` recv buffer + finish_branch).
    AttentionFinish(bool),
    /// TP2: dense FFN pre-reduce (pre_norm + dense_up + relu2 + project(DenseDown)).
    DenseProduce,
    /// TP2: dense FFN post-reduce (`parity` selects `Channel::Moe` recv buffer + finish_branch).
    DenseResidual(bool),
    /// TP1 & TP2 Spark MoE: FFN pre_norm + route + wire quantizer.
    RouteQuant,
    /// TP2 local/Spark MoE: shared FFN pre-reduce (pre_norm + shared_up + relu2 + project(SharedDown)).
    SharedProduce,
    /// TP1 Spark MoE: shared FFN (pre_norm + shared_up + relu2 + project(SharedDown)).
    SharedFfn,
    /// TP2 rank 0 local MoE: shared reduce (`ffn_parity`) + `route`.
    SharedFinishAndRoute(bool),
    /// TP2 rank 1 local MoE or TP2 Spark MoE: shared reduce (`ffn_parity`).
    SharedFinish(bool),
    /// TP2 rank 0/1 local MoE: local experts (`false` on rank 0 or slot 0, `true` on rank 1 slot 1).
    LocalExperts(bool),
    /// TP2 rank 0 local MoE: `local_combine(p_parity)` + `add_shared` + `finish_branch`.
    LocalCombineFinish(bool),
    /// Residual epilogue (`add_shared` + `finish_branch`; `parity` selects `Channel::RoutedOut` recv buffer on the TP2 rank that receives `routed_out`).
    Residual(bool),
    /// Final RMSNorm + LM head GEMM.
    Head,
}

impl Section {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Attention => "attention",
            Self::DenseFfn => "dense_ffn",
            Self::LocalMoe => "local_moe",
            Self::AttentionProduce => "attention_produce",
            Self::AttentionFinish(_) => "attention_finish",
            Self::DenseProduce => "dense_produce",
            Self::DenseResidual(_) => "dense_residual",
            Self::RouteQuant => "route_quant",
            Self::SharedProduce => "shared_produce",
            Self::SharedFfn => "shared_ffn",
            Self::SharedFinishAndRoute(_) => "shared_finish_route",
            Self::SharedFinish(_) => "shared_finish",
            Self::LocalExperts(_) => "local_experts",
            Self::LocalCombineFinish(_) => "local_combine_finish",
            Self::Residual(_) => "residual",
            Self::Head => "head",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub layer: usize,
    pub rows: usize,
    pub table_stride: usize,
    pub section: Section,
}

struct RankGraphs<'a> {
    rank: usize,
    mode: &'static str,
    device: Device<'a>,
    bank: RefCell<GraphBank<Key, GraphOwner<'a, ()>>>,
    // Exact geometries whose native segments proved too small to capture.
    eager: RefCell<HashSet<Key>>,
    // Sections executed once lazily before graph capture so lazy storage settles.
    touched: RefCell<HashSet<Key>>,
    first_touch_pending: Cell<bool>,
    // First touches plus committed captures; startup prewarm repeats its
    // passes until a whole pass adds none.
    progress: Cell<u64>,
    cycle: Cell<Cycle>,
    coverage: Rc<LaunchCoverage>,
}

impl<'a> RankGraphs<'a> {
    fn new(
        rank: usize,
        ranks: usize,
        device: Device<'a>,
        reserve: Resolved,
        coverage: Rc<LaunchCoverage>,
    ) -> Result<Self> {
        let mut bank = GraphBank::with_family("ergo");
        bank.attach_device(
            device.library,
            device.id,
            reserve.bytes,
            Site {
                name: "ergo.segment",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: spans(),
            },
        )?;
        decode_graph::device::set_reserve_policy(device.id, reserve)?;
        Ok(Self {
            rank,
            mode: if ranks == 2 { "tp2" } else { "tp1" },
            device,
            bank: RefCell::new(bank),
            eager: RefCell::new(HashSet::new()),
            touched: RefCell::new(HashSet::new()),
            first_touch_pending: Cell::new(false),
            progress: Cell::new(0),
            cycle: Cell::new(Cycle::Other),
            coverage,
        })
    }

    fn record_coverage(&self, key: Key, launch: Launch, reason: &'static str) {
        self.coverage
            .record(self.mode, key.section.label(), self.rank, 0, key.rows, launch, reason);
    }

    fn cycle(&self, cycle: Cycle) {
        self.cycle.set(cycle);
        self.bank.borrow_mut().cache_cycle(cycle);
    }

    /// # Safety
    /// Only rank-local GPU work, exact persistent captured storage and ordered
    /// metadata. The caller owns the rank workspaces through complete drain.
    unsafe fn run(
        &self,
        key: Key,
        stream: *mut c_void,
        mut segment: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        if !capture_cycle(self.cycle.get()) || !self.bank.borrow().cache_attached() {
            self.record_coverage(key, Launch::Eager, "inactive");
            return segment();
        }
        if self.eager.borrow().contains(&key) {
            self.record_coverage(key, Launch::Eager, "eager-segment");
            return segment();
        }
        if self.touched.borrow_mut().insert(key) {
            self.first_touch_pending.set(true);
            self.progress.set(self.progress.get() + 1);
            self.record_coverage(key, Launch::Eager, "first-touch");
            return segment();
        }
        let raw = self.bank.borrow_mut().cached_launch(&key).map(|g| g.raw);
        if let Some(raw) = raw {
            self.record_coverage(key, Launch::Replay, "hit");
            return unsafe {
                decode_graph::launch(
                    self.device.library,
                    raw,
                    stream,
                    self.bank.borrow().launch_tally(),
                )
            };
        }
        let Some(mut ticket) = self.bank.borrow_mut().cache_ticket(&key, false, None) else {
            self.record_coverage(key, Launch::Eager, "ticket-declined");
            return segment();
        };
        // SAFETY: exact rank-local persistent operands are the caller's contract.
        if let Err(error) =
            unsafe { decode_graph::begin_capture(self.device.library, stream, &ticket) }
        {
            if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                tracing::warn!(%error, "Ergo graph capture declined");
            }
            self.record_coverage(key, Launch::Eager, "capture-declined");
            return segment();
        }
        let captured = segment();
        // SAFETY: always end the stream's capture, including record failure.
        let executable =
            unsafe { decode_graph::end_capture(self.device.library, stream, &mut ticket) };
        if let Err(error) = captured {
            self.bank
                .borrow_mut()
                .cache_ticket_failed(ticket, executable.as_ref().err().unwrap_or(&error));
            if let Ok((raw, ..)) = executable {
                unsafe {
                    self.device.library.cuda_graph_exec_destroy(raw)?;
                }
            }
            return Err(error);
        }
        let (raw, nodes, width, spans, inspection) = match executable {
            Ok(info) => info,
            Err(error) => {
                if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, "Ergo graph instantiation declined");
                }
                self.record_coverage(key, Launch::Eager, "instantiate-declined");
                return segment();
            }
        };
        // Never install a one-node graph or one whose physical scope could
        // not be established. A second device means the caller violated the
        // rank-local contract; fail closed rather than replay out of order.
        if spans || nodes < 2 || inspection.is_some() {
            unsafe {
                self.device.library.cuda_graph_exec_destroy(raw)?;
            }
            drop(ticket);
            ensure!(!spans, "Ergo rank-local capture includes a peer dependency");
            self.eager.borrow_mut().insert(key);
            self.record_coverage(key, Launch::Eager, "single-node");
            return segment();
        }
        decode_graph::census::capture_device_key(
            "ergo",
            key.section.label(),
            self as *const Self as usize,
            self.device.id,
            None,
            &key,
            raw,
        );
        // SAFETY: storage pinned by containing rank owner; drained teardown required.
        let graph = unsafe { GraphOwner::new(self.device.library, self.device.id, raw, ())? };
        let ticket_id = ticket.id();
        let updated = ticket.updated();
        self.bank
            .borrow_mut()
            .cache_commit(key, graph, ticket, nodes as u64, width, false);
        self.progress.set(self.progress.get() + 1);
        self.record_coverage(key, Launch::CaptureLaunch, "first-miss");
        unsafe {
            decode_graph::launch(
                self.device.library,
                raw,
                stream,
                self.bank.borrow().launch_tally(),
            )?;
            // The segment is rank-local and cannot wait on another rank.
            // Only the explicitly attached measurement observer may drain
            // here; normal decode/verify is unchanged.
            if !updated && decode_graph::device::diagnostic_isolate_captures(self.device.id) {
                self.device.library.cuda_stream_synchronize(stream)?;
                decode_graph::device::observe_isolated_capture(
                    self.device.library, self.device.id, ticket_id)?;
            }
        }
        Ok(())
    }
}

/// An explicit direct-daemon measurement session under PROFILE=census + GRAPH_TRACE.
/// Ordinary profile runs never attach this physical observer. It writes separate rank-local observations; a
/// missing terminal summary or failed/incomplete rank cannot certify a reserve.
#[derive(Default)]
struct ReserveCensus {
    devices: Vec<i32>,
    step: Option<Vec<decode_graph::observer::StepStartSnapshot>>,
    failed: bool,
    layout: Option<serde_json::Value>,
    live: bool,
}

impl ReserveCensus {
    fn active(&self) -> bool { !self.devices.is_empty() }

    fn abandon(&mut self) {
        if self.step.take().is_some() { self.failed = true; }
    }

    fn finish(&mut self) {
        self.abandon();
        if !self.active() { return; }
        let mut observers = self.devices.drain(..)
            .map(decode_graph::device::detach_diagnostic_observer)
            .collect::<Vec<_>>();
        let valid = !self.failed && observers.iter().all(|obs| obs.as_ref().is_some_and(|obs| {
            let stats = obs.stats();
            obs.check_health().is_ok() && stats.isolated_capture_count > 0
                && !stats.any_unisolated_capture
                && stats.multi_capture_refused_settlements == 0
        }));
        for observer in observers.iter_mut().flatten() {
            let stats = observer.stats();
            let result = observer.write_terminal_json(
                if valid { "summary" } else { "failure" },
                serde_json::json!({"status": if valid { "ok" } else { "failed" }, "stats": stats,
                    "live": self.live, "layout": self.layout}),
            );
            if let Err(error) = result {
                tracing::warn!(%error, "Ergo graph reserve census summary write failed");
            }
        }
    }
}

impl Drop for ReserveCensus {
    fn drop(&mut self) {
        // Errors during attach/measurement/teardown must not retain observers.
        self.failed = true;
        self.finish();
    }
}

/// Owns one bank per actual rank with one joined cycle event owner. The
/// constructor uses the same resolved graph charges passed by admission; no
/// extra per-family margin, no prewarm trace borrowed from another family.
pub(crate) struct JoinedGraphs<'a> {
    ranks: Vec<RankGraphs<'a>>,
    cycles: EventCycles<'a>,
    buckets: Vec<usize>,
    /// Zero-waste `*d_live_rows` buckets (`live_rows::resolve`): sections launch
    /// their `_live` twins and replay for every live count up to the rung.
    live: bool,
    coverage: Rc<LaunchCoverage>,
    reserve_census: ReserveCensus,
}

impl<'a> JoinedGraphs<'a> {
    pub(crate) fn new(
        devices: &[Device<'a>],
        streams: &[*mut c_void],
        policies: Vec<Resolved>,
        decode_rows: usize,
        has_exl3: bool,
    ) -> Result<Self> {
        ensure!(
            (1..=2).contains(&devices.len())
                && streams.len() == devices.len()
                && policies.len() == devices.len(),
            "Ergo graph rank/stream admission differs"
        );
        let buckets = validate_target_buckets(decode_rows, &[], has_exl3)?;
        let coverage = Rc::new(LaunchCoverage::new());
        let ranks = devices
            .iter()
            .copied()
            .zip(policies)
            .enumerate()
            .map(|(idx, (d, p))| {
                d.run(|| RankGraphs::new(idx, devices.len(), d, p, Rc::clone(&coverage)))
            })
            .collect::<Result<Vec<_>>>()?;
        let owners = devices
            .iter()
            .zip(streams)
            .map(|(d, &s)| (d.id, s))
            .collect::<Vec<_>>();
        let cycles = EventCycles::new(devices[0].library, &owners)?;
        Ok(Self {
            ranks,
            cycles,
            buckets,
            live: false,
            coverage,
            reserve_census: ReserveCensus::default(),
        })
    }

    /// Seed the measurement only after all ordinary owners are allocated and
    /// staging is sealed, and before rank-local lazy captures. Only the
    /// explicit daemon diagnostic may call this, with ordinary census/trace
    /// environment enabled for the observation files.
    pub(crate) fn start_reserve_census(&mut self, layout: serde_json::Value) -> Result<()> {
        use decode_graph::observer::{DiagnosticObserver, ObserverConfig, resolve_cuda_device_uuid};
        let path = std::env::var_os("CUTEAFD_GRAPH_TRACE")
            .filter(|_| decode_graph::census::enabled())
            .ok_or_else(|| anyhow::anyhow!("Ergo reserve census requires PROFILE=census + GRAPH_TRACE"))?;
        // A prewarmed cache cannot supply an uncaptured baseline.
        ensure!(self.progress() == 0,
            "Ergo graph reserve census unavailable after prewarm; use GRAPH_PREWARM=off");
        self.reserve_census.live = self.live;
        self.reserve_census.layout = Some(layout);
        let session_id = format!("ergo-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos());
        for rank in &self.ranks {
            let device = rank.device;
            let info = device.library.cuda_device_info(device.id)?;
            ensure!(info.compute_capability_major == 12 && info.compute_capability_minor == 0,
                "Ergo reserve census requires SM120");
            let output = reserve_census_path(std::path::Path::new(&path), rank.rank);
            let observer = DiagnosticObserver::to_file(ObserverConfig {
                session_id: session_id.clone(),
                family: "ergo".into(),
                site: "ergo.segment".into(),
                rank: rank.rank,
                device: device.id,
                device_uuid: resolve_cuda_device_uuid(device.id)?,
                sm: "sm_120".into(),
                isolate_captures: true,
            }, &output)?;
            decode_graph::device::attach_diagnostic_observer(device.id, observer)?;
            self.reserve_census.devices.push(device.id);
            decode_graph::device::observe_seed_diagnostic(device.library, device.id)?;
        }
        tracing::info!(%session_id, live = self.live, "Ergo reserve census enabled (diagnostic timings excluded)");
        Ok(())
    }

    pub(crate) fn reserve_census_active(&self) -> bool {
        self.reserve_census.active()
    }

    pub(crate) fn begin_reserve_census_step(
        &mut self, phase: &str, sequences: usize, rows: usize
    ) -> Result<()> {
        if !self.reserve_census.active() { return Ok(()); }
        ensure!(self.reserve_census.step.is_none(), "Ergo reserve census overlapping step");
        let label = format!("{phase}-c{sequences}-r{rows}");
        let starts = self.ranks.iter().map(|rank|
            decode_graph::device::diagnostic_step_begin(
                rank.device.library, rank.device.id, label.clone()))
            .collect::<Result<Vec<_>>>();
        match starts {
            Ok(starts) => { self.reserve_census.step = Some(starts); Ok(()) }
            Err(error) => { self.reserve_census.failed = true; Err(error) }
        }
    }

    /// Called only after completion, the rank streams' drain and poll.
    pub(crate) fn complete_reserve_census_step(&mut self) -> Result<()> {
        let Some(starts) = self.reserve_census.step.take() else { return Ok(()) };
        let result = (|| -> Result<()> {
            for (rank, start) in self.ranks.iter().zip(&starts) {
                let row = decode_graph::device::observe_completed_cycle_diagnostic(
                    rank.device.library, rank.device.id, "completed_cycle", start)?;
                ensure!(!row.measurement_failed && !row.hard_stopped && !row.unmeasured_after
                    && row.pending_count_after == 0 && row.pending_bytes_after == 0
                    && row.event_pending_cycles == 0,
                    "Ergo reserve census rank {} incomplete or capped observation", rank.rank);
            }
            Ok(())
        })();
        if result.is_err() { self.reserve_census.failed = true; }
        result
    }

    pub(crate) fn finish_reserve_census(&mut self) {
        self.reserve_census.finish();
    }

    /// Startup only, before any section ran: switch every bank to the
    /// zero-waste ladder `rungs` (`live_rows::ladder`).
    pub(crate) fn use_live_ladder(&mut self, rungs: Vec<usize>) -> Result<()> {
        ensure!(
            !self.live && self.progress() == 0
                && self.ranks.iter().all(|r| r.touched.borrow().is_empty() && r.eager.borrow().is_empty()),
            "Ergo graph buckets must resolve before any section runs"
        );
        ensure!(
            !rungs.is_empty() && rungs.windows(2).all(|w| w[0] < w[1])
                && rungs.last() == self.buckets.last(),
            "Ergo live ladder must rise to the admitted decode width"
        );
        self.buckets = rungs;
        self.live = true;
        Ok(())
    }

    /// Whether the banks capture zero-waste `*d_live_rows` buckets.
    pub(crate) fn live(&self) -> bool {
        self.live
    }

    pub(crate) fn coverage(&self) -> Rc<LaunchCoverage> {
        Rc::clone(&self.coverage)
    }

    pub(crate) fn bucket_rows(&self, rows: usize) -> usize {
        if self.ranks.first().is_some_and(|r| r.bank.borrow().cache_attached()) {
            bucket_rows(rows, &self.buckets)
        } else {
            rows
        }
    }

    pub(crate) fn attached(&self) -> bool {
        self.ranks.first().is_some_and(|r| r.bank.borrow().cache_attached())
    }

    /// Target row buckets a decode or verify step pads to.
    pub(crate) fn buckets(&self) -> &[usize] {
        &self.buckets
    }

    /// First touches and committed captures across ranks so far.
    pub(crate) fn progress(&self) -> u64 {
        self.ranks.iter().map(|r| r.progress.get()).sum()
    }

    pub(crate) fn first_touch_pending(&self) -> bool {
        self.ranks.iter().any(|r| r.first_touch_pending.get())
    }

    pub(crate) fn needs_boundary(&self) -> bool {
        self.ranks.iter().any(|r| r.bank.borrow().cache_needs_boundary())
    }

    pub(crate) fn observed(&self) {
        for r in &self.ranks {
            r.first_touch_pending.set(false);
        }
    }

    pub(crate) fn poll(&mut self) -> Result<()> {
        self.cycles.poll()
    }

    pub(crate) fn record_drain(&mut self, waited: std::time::Duration) {
        self.cycles.record_drain(waited);
    }

    /// # Safety
    /// Every bank captures only persistent rank storage and its local stream.
    pub(crate) unsafe fn begin(&mut self, cycle: Cycle) -> Result<()> {
        for rank in &self.ranks {
            rank.cycle(cycle);
        }
        let ranks = &self.ranks;
        unsafe {
            self.cycles.begin_persistent(|visitor| {
                for rank in ranks {
                    visitor(rank.device.id, "ergo.segment", spans(), &mut *rank.bank.borrow_mut())?;
                }
                Ok(())
            })
        }
    }

    /// # Safety
    /// `segment` has no peer waits/copies, host metadata or varying captured
    /// pointers. Local EXL3 expert sections use native device grouping, not
    /// host-side route scheduling; peer exchange remains outside capture.
    pub(crate) unsafe fn run(
        &self,
        rank: usize,
        key: Key,
        stream: *mut c_void,
        segment: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let owner = self
            .ranks
            .get(rank)
            .ok_or_else(|| anyhow::anyhow!("Ergo graph rank outside owners"))?;
        owner
            .device
            .run(|| unsafe { owner.run(key, stream, segment) })
    }

    /// # Safety
    /// All rank submissions (including accept/rollback and exchange consumers)
    /// have been queued for this completed round. Events are recorded once.
    pub(crate) unsafe fn complete(&mut self) -> Result<()> {
        for rank in &self.ranks {
            rank.cycle(Cycle::Other);
            rank.bank.borrow_mut().cache_tick();
        }
        unsafe { self.cycles.complete() }
    }

    pub(crate) fn abandon(&mut self) {
        self.reserve_census.abandon();
        for rank in &self.ranks {
            rank.cycle(Cycle::Other);
        }
        self.cycles.abandon();
    }

    /// # Safety
    /// Every consumer stream has completed; this is called by terminal pair
    /// teardown before any persistent operand owner is released.
    pub(crate) unsafe fn clear_drained(&mut self) -> Result<()> {
        for rank in &self.ranks {
            rank.device.run(|| {
                rank.cycle(Cycle::Other);
                rank.bank.borrow_mut().cache_clear_drained();
                Ok(())
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_site_is_classified_rank_local_and_respects_prewarm_off() {
        decode_graph::sites::testing::assert_classified("ergo", SITES);
        assert!(!decode_graph::sites::testing::assert_off_transitions(
            SITES,
            "ergo.segment",
            false
        ));
    }

    #[test]
    fn row_bucketing_collapses_key_space_and_preserves_exl3_thresholds() -> Result<()> {
        let buckets = validate_target_buckets(64, &[], true)?;
        assert_eq!(buckets, vec![1, 4, 8, 16, 32, 64]);
        for (actual, expect) in [
            (1, 1),
            (2, 4),
            (4, 4),
            (5, 8),
            (8, 8),
            (9, 16),
            (16, 16),
            (17, 32),
            (32, 32),
            (33, 64),
            (64, 64),
        ] {
            assert_eq!(bucket_rows(actual, &buckets), expect);
        }
        assert_eq!(
            validate_target_buckets(32, &[8, 16, 32, 48], false)?,
            vec![1, 4, 8, 16, 32]
        );
        let wide_mxfp4 = validate_target_buckets(128, &[], false)?;
        assert_eq!(wide_mxfp4, vec![1, 4, 8, 16, 32, 64, 96, 128]);
        assert_eq!(bucket_rows(65, &wide_mxfp4), 96);
        assert_eq!(bucket_rows(96, &wide_mxfp4), 96);
        assert_eq!(bucket_rows(97, &wide_mxfp4), 128);
        assert_eq!(bucket_rows(128, &wide_mxfp4), 128);
        let wide_exl3 = validate_target_buckets(128, &[], true)?;
        assert_eq!(wide_exl3, vec![1, 4, 8, 16, 32, 64, 80, 96, 128]);
        assert_eq!(bucket_rows(65, &wide_exl3), 80);
        assert_eq!(bucket_rows(81, &wide_exl3), 96);
        assert_eq!(bucket_rows(97, &wide_exl3), 128);
        assert!(capture_cycle(Cycle::Decode) && capture_cycle(Cycle::Verify));
        assert!(
            !capture_cycle(Cycle::Other)
                && !capture_cycle(Cycle::Prefill)
                && !capture_cycle(Cycle::Wave)
        );
        Ok(())
    }
}
