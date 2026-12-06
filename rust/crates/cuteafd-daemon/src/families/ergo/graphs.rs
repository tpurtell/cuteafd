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

pub(super) fn spans() -> bool {
    decode_graph::sites::spans(SITES, "ergo.segment", false)
}

pub(crate) const TARGET_BASE_BUCKETS: [usize; 6] = [1, 4, 8, 16, 32, 64];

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
            )
        }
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
        })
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
        assert!(capture_cycle(Cycle::Decode) && capture_cycle(Cycle::Verify));
        assert!(
            !capture_cycle(Cycle::Other)
                && !capture_cycle(Cycle::Prefill)
                && !capture_cycle(Cycle::Wave)
        );
        Ok(())
    }
}
