//! Coordinator-side live RemoteArena RDMA session helpers for Spark KV prefix arenas and
//! V4.1 Remote Engram serving (RFC #425 R2 §§ 3, 4a, 4b, 4c, 5).
//!
//! Centralizes:
//! - Coordinator RoCEv2 RDMA route selection (`resolve_coordinator_rdma_selection`),
//! - Sealed Spark `worker_session_id` lookup (`collect_peer_control_peers`),
//! - Fail-closed per-GPU GPUDirect dma-buf landing verification (`verify_gpu_landing_probes`), and
//! - [`SparkEngramServingSession`]: attaching Spark-prepopulated `ENGRAM_SERVING` arenas
//!   (from either single-pass contiguous SparkNest bulk push or Spark-local parallel mount read),
//!   running the mandatory 1,024-row per-column spot-check + `drop_cached`, and building the
//!   [`cuteafd_loader_placement::SparkEngramReaderFactory`] passed into
//!   `EngramPipeline::new_admitted_with_placement`.
//! - [`ReplyRefHostTable`] and [`read_reply_ref_tables`]: the coordinator's pinned, device-mapped
//!   rank-major reply-ref host table (#573 PR5) and the startup read that fills it from every
//!   Spark rank's `remote-arena/reply-ref` arena.

use crate::shared::memory::device::Device;
use crate::shared::memory::HostAllocation;
use crate::shared::placement::CompletedEngramAdmission;
use anyhow::{ensure, Context, Result};
use cuteafd_core::remote_arena::{
    EngramColumnMap, RemoteArenaOwner, ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN,
};
use cuteafd_core::reply_ref_table::{reply_ref_q_host_owner_tag, TableDigest};
use cuteafd_ffi::remote_arena::RemoteArenaAccess;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::{
    EngramStagingShape, EngramTable, SparkEngramReader, SparkEngramReaderFactory,
};
use cuteafd_transport::fabric::{self, RdmaSelection};
use cuteafd_transport::remote_arena::{
    release_remote_arena_peers_with_deadline, spot_check_spark_engram, ArenaRegistrar,
    EngineConfig, NativeArenaContext, NativeArenaRegistrar, NativeRemoteArenaBackend,
    NativeRemoteArenaInitiatorDriver, RegisteredHostBuffer, RegisteredRowCacheMr,
    RegisteredScratchPool, RemoteArenaBackend, RemoteArenaClusterClient, RemoteArenaControlError,
    RegisteredMr, RemoteArenaEngine, RemoteArenaInitiatorDriver, RemoteEngramLayerReader,
    ReplyRefLanding, SparkControlPeer, SparkRankServingTarget, DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT,
    POST_COMMIT_RELEASE_DEADLINE, REMOTE_ARENA_STRIPE_BYTES, REPLY_REF_READ_TIMEOUT,
};
use cuteafd_transport::GpuLandingProbe;
use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Default timeout for runtime Spark Engram RDMA READ completions.
const ENGRAM_RUNTIME_READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Small GPUDirect dma-buf loopback probe size (4 MiB, 4 iterations) for fail-closed GPU gating.
const LANDING_PROBE_BYTES: usize = 4 << 20;
const LANDING_PROBE_ITERS: u32 = 4;

/// Resolves the coordinator's active RoCEv2 RDMA selection reaching EVERY peer in `peers`,
/// failing closed if any peer's kernel route lacks a matching active RoCEv2 port/GID or if peers
/// route through different `(device, port, gid_index)` endpoints.
pub fn resolve_coordinator_rdma_selection_with<F>(
    peers: &[SocketAddr],
    mut resolve_peer: F,
) -> Result<RdmaSelection>
where
    F: FnMut(SocketAddr) -> Result<RdmaSelection>,
{
    ensure!(!peers.is_empty(), "RemoteArena requires at least one Spark peer");
    let first_peer = peers[0];
    let expected = resolve_peer(first_peer).with_context(|| {
        format!(
            "resolving coordinator RoCEv2 RDMA route for Spark rank 0 ({first_peer}); \
             refusing fallback to an unrelated RDMA port"
        )
    })?;
    for (rank, &peer) in peers.iter().enumerate().skip(1) {
        let sel = resolve_peer(peer).with_context(|| {
            format!(
                "resolving coordinator RoCEv2 RDMA route for Spark rank {rank} ({peer}); \
                 refusing fallback to an unrelated RDMA port"
            )
        })?;
        ensure!(
            sel == expected,
            "Spark rank {rank} ({peer}) routes via RDMA ({}, port {}, gid {}) which differs from \
             rank 0 ({first_peer}) route ({}, port {}, gid {}); RemoteArena requires every Spark \
             peer to share one coordinator RDMA endpoint",
            sel.device,
            sel.port,
            sel.gid_index,
            expected.device,
            expected.port,
            expected.gid_index,
        );
    }
    Ok(expected)
}

/// Resolves the coordinator's active RoCEv2 RDMA selection reaching EVERY peer in `peers`,
/// failing closed on any route resolution failure or multi-peer RDMA endpoint divergence.
pub fn resolve_coordinator_rdma_selection(peers: &[SocketAddr]) -> Result<RdmaSelection> {
    let report = fabric::discover().context("discovering coordinator RDMA fabric for RemoteArena")?;
    resolve_coordinator_rdma_selection_with(peers, |peer| {
        fabric::select_rdma_route(&report.ports, peer)
    })
}

/// Effective data rate (`min(link_gbps, pcie_gbps)`) in Mb/s for the coordinator's selected
/// RDMA endpoint, or `None` if fabric sysfs metadata is unavailable or non-positive.
pub fn coordinator_rdma_port_rate_mbps(selection: &RdmaSelection) -> Option<u64> {
    let report = fabric::discover().ok()?;
    fabric::effective_port_mbps(&report.ports, selection)
}

/// Collects authenticated [`SparkControlPeer`] records for every Spark peer in rank order from the
/// active `worker_selection` peer seal table, failing closed if any rank lacks a sealed session ID.
pub fn collect_peer_control_peers(peers: &[SocketAddr]) -> Result<Vec<SparkControlPeer>> {
    ensure!(!peers.is_empty(), "RemoteArena requires at least one Spark peer");
    let mut out = Vec::with_capacity(peers.len());
    for (rank, &addr) in peers.iter().enumerate() {
        let sid = cuteafd_transport::worker_selection::peer_worker_session_id(addr)?
            .with_context(|| {
                format!(
                    "Spark rank {rank} ({addr}) has no sealed worker_session_id for RemoteArena control"
                )
            })?;
        out.push(SparkControlPeer {
            rank,
            addr,
            worker_session_id: sid,
        });
    }
    Ok(out)
}

/// Verifies [`GpuLandingProbe::usable()`] (`writes_ordering >= 100`, dma-buf registered, zero error)
/// on EVERY participating coordinator GPU before admitting `HOST_CACHE_PLACEMENT=spark` (RFC §5).
pub fn verify_gpu_landing_probes(
    library: &NativeLibrary,
    rdma: &RdmaSelection,
    gpu_ids: &[i32],
) -> Result<Vec<GpuLandingProbe>> {
    ensure!(
        !gpu_ids.is_empty(),
        "RemoteArena GPU landing probe requires at least one coordinator GPU"
    );
    let unique: BTreeSet<i32> = gpu_ids.iter().copied().collect();
    let mut probes = Vec::with_capacity(unique.len());
    for gpu_id in unique {
        let probe = Device {
            library,
            id: gpu_id,
        }
        .run(|| {
            cuteafd_transport::gpu_landing_probe(
                library,
                rdma,
                LANDING_PROBE_BYTES,
                LANDING_PROBE_ITERS,
            )
        })
        .with_context(|| format!("running GPUDirect dma-buf landing probe on GPU {gpu_id}"))?;
        ensure!(
            probe.usable(),
            "GPU {gpu_id} failed RemoteArena GPUDirect dma-buf landing probe \
             (rdma={}, registered={}, writes_ordering={}, status={}, error={:?}); \
             refusing HOST_CACHE_PLACEMENT=spark",
            probe.rdma_device,
            probe.registered,
            probe.writes_ordering,
            probe.status,
            probe.error
        );
        tracing::info!(
            gpu = gpu_id,
            rdma = %probe.rdma_device,
            writes_ordering = probe.writes_ordering,
            same_root_complex = probe.same_root_complex,
            gpu_gbps = probe.gpu_gbps,
            "verified coordinator GPU dma-buf landing probe for RemoteArena"
        );
        probes.push(probe);
    }
    Ok(probes)
}

/// Verifies single-endpoint coordinator RDMA routing AND [`GpuLandingProbe::usable()`] on every
/// participating coordinator GPU (`gpu_ids`). Shared by `HOST_CACHE_PLACEMENT=auto` / `spark`
/// startup admission precheck and [`crate::shared::prefix::HostTier::build`].
pub fn preflight_spark_kv_rdma_and_gpu_landing(
    library: &NativeLibrary,
    peers: &[SocketAddr],
    gpu_ids: &[i32],
) -> Result<(RdmaSelection, Vec<GpuLandingProbe>)> {
    let rdma = resolve_coordinator_rdma_selection(peers)?;
    let probes = verify_gpu_landing_probes(library, &rdma, gpu_ids)?;
    Ok((rdma, probes))
}

/// Live coordinator-side Remote Engram serving session holding connected `engram-decode` and
/// `engram-prefill` QP sets + `REMOTE_READ`-only `serving_rkey`s for every Spark rank.
pub struct SparkEngramServingSession<B: RemoteArenaBackend + 'static = NativeRemoteArenaBackend>
{
    column_map: Arc<EngramColumnMap>,
    registrar: Option<Arc<dyn ArenaRegistrar>>,
    native_ctx: Option<Arc<NativeArenaContext>>,
    control_peers: Vec<SparkControlPeer>,
    rollback_timeout: Duration,
    serving_rkeys: Vec<u32>,
    decode_engines: Vec<Arc<Mutex<RemoteArenaEngine<B>>>>,
    prefill_engines: Vec<Arc<Mutex<RemoteArenaEngine<B>>>>,
    wait_timeout: Duration,
    telemetry_guard: Option<Arc<crate::shared::memory_report::reconcile::RemoteArenaTelemetryGuard>>,
    release_on_drop: bool,
}

impl<B: RemoteArenaBackend + 'static> Drop for SparkEngramServingSession<B> {
    fn drop(&mut self) {
        if !self.release_on_drop {
            return;
        }
        self.release_on_drop = false;
        // Release local RDMA handles/registrations and telemetry guard before sending
        // `RemoteArenaRelease` (`discard_prepopulated=true`) to every committed Spark peer.
        self.decode_engines.clear();
        self.prefill_engines.clear();
        self.registrar = None;
        self.native_ctx = None;
        self.telemetry_guard = None;
        if self.control_peers.is_empty() {
            return;
        }
        if let Err(err) = release_remote_arena_peers_with_deadline(
            &self.control_peers,
            RemoteArenaOwner::Engram,
            "SparkEngramServingSession dropped before serving attach completed",
            true,
            self.rollback_timeout,
        ) {
            tracing::warn!(
                error = %err,
                "SparkEngramServingSession drop rollback release did not cleanly settle on all Spark peers"
            );
        }
    }
}

/// RAII rollback guard that releases committed `ENGRAM_SERVING` arenas across every Spark peer
/// (`discard_prepopulated=true`) if post-commit startup steps fail before serving begins.
pub struct SparkEngramCommitRollbackGuard {
    control_peers: Vec<SparkControlPeer>,
    rollback_timeout: Duration,
    reason: String,
    armed: bool,
}

impl SparkEngramCommitRollbackGuard {
    pub fn new(
        control_peers: Vec<SparkControlPeer>,
        rollback_timeout: Duration,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            control_peers,
            rollback_timeout,
            reason: reason.into(),
            armed: true,
        }
    }

    pub fn disarm(&mut self) {
        self.armed = false;
    }

    pub fn release_now(&mut self, reason: &str) {
        if !self.armed {
            return;
        }
        if self.control_peers.is_empty() {
            self.armed = false;
            return;
        }
        match release_remote_arena_peers_with_deadline(
            &self.control_peers,
            RemoteArenaOwner::Engram,
            reason,
            true,
            self.rollback_timeout,
        ) {
            Ok(()) => {
                // Only disarm once all Spark peers confirmed release; a transient RPC/timeout
                // failure leaves the guard armed so `Drop` gets one final idempotent retry.
                self.armed = false;
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    reason,
                    "post-commit Remote Engram rollback release did not cleanly settle on all Spark peers; keeping guard armed for drop retry"
                );
            }
        }
    }
}

impl Drop for SparkEngramCommitRollbackGuard {
    fn drop(&mut self) {
        if self.armed {
            let reason = self.reason.clone();
            self.release_now(&reason);
            self.armed = false;
        }
    }
}

/// Thin [`SparkEngramReader`] wrapper retaining the committed post-`RACT` Spark
/// `remote-arena/engram` + `remote-arena/registration` reconciliation telemetry guard for the
/// lifetime of the serving `EngramPipeline`.
struct TrackedSparkEngramReader {
    inner: Arc<dyn SparkEngramReader>,
    _telemetry: Arc<crate::shared::memory_report::reconcile::RemoteArenaTelemetryGuard>,
}

impl SparkEngramReader for TrackedSparkEngramReader {
    fn start_read(
        &self,
        cached_rows: &[u64],
        cached_slots: &[u32],
        hold: Option<cuteafd_loader_io::formats::mapped_table::row_cache::DmaHold>,
        uncached_rows: &[u64],
        priority: cuteafd_loader_io::formats::mapped_table::ReadPriority,
    ) -> Result<Box<dyn cuteafd_loader_placement::SparkEngramRead>> {
        self.inner
            .start_read(cached_rows, cached_slots, hold, uncached_rows, priority)
    }

    fn is_active(&self) -> bool {
        self.inner.is_active()
    }

    fn scratch_bytes_per_lane(&self) -> usize {
        self.inner.scratch_bytes_per_lane()
    }

    fn cache(&self) -> &Arc<cuteafd_loader_io::formats::mapped_table::row_cache::RowCache> {
        self.inner.cache()
    }

    fn fail_and_drain(&self, reason: &str) {
        self.inner.fail_and_drain(reason);
    }
}

/// Typed outcome of live Spark Remote Engram admission and pre-ready RDMA attachment (Item #570,
/// Review `#1714 (2)`).
///
/// Only [`Self::DeclinedAndReleased`] permits `ENGRAM_PLACEMENT=auto` fallback to mapped-only
/// local serving: it is constructed strictly after atomic all-rank push-group `Declined`
/// settlement OR confirmed all-rank `RemoteArenaReleaseAck { discard_prepopulated: true }`. Any
/// incomplete release, protocol/identity error, local `MappedTable` failure, or escaped `?` error
/// returns [`Self::Fatal`] and always fails startup closed.
pub enum SparkEngramAttachOutcome<B: RemoteArenaBackend + 'static = NativeRemoteArenaBackend>
{
    /// Remote Engram was not active for this Spark admission.
    Inactive,
    /// All Spark ranks committed `REMOTE_READ`-only `ENGRAM_SERVING` arenas and connected
    /// `engram-decode` + `engram-prefill` QP sets.
    Attached(SparkEngramServingSession<B>),
    /// Confirmed recoverable pre-ready Spark refusal with zero leaked Spark arenas across all ranks.
    DeclinedAndReleased { reason: String },
    /// Unrecoverable startup failure; ALWAYS fails startup closed even under `ENGRAM_PLACEMENT=auto`.
    Fatal(anyhow::Error),
}

fn is_recoverable_pre_ready_control_error(err: &RemoteArenaControlError) -> bool {
    matches!(
        err,
        RemoteArenaControlError::TwoPhaseAborted { .. }
            | RemoteArenaControlError::ServingTransitionFailed(_)
            | RemoteArenaControlError::Backend(_)
            | RemoteArenaControlError::Io(_)
            | RemoteArenaControlError::SocketTimeout { .. }
    )
}

/// Fallible rollback guard issuing `RemoteArenaRelease { owner: Engram, discard_prepopulated: true }`
/// across every Spark peer within a bounded deadline (`POST_COMMIT_RELEASE_DEADLINE` = 5 s).
///
/// Explicit error paths MUST call [`Self::rollback_now`] and fail closed on any incomplete ack;
/// `Drop` remains a panic-safe `catch_unwind` safety net so unwinding never leaks 31-47 GiB/Spark.
struct SparkEngramDiscardRollbackGuard<'a> {
    peers: &'a [SparkControlPeer],
    rollback_timeout: Duration,
    armed: bool,
}

impl SparkEngramDiscardRollbackGuard<'_> {
    fn rollback_now(&mut self, reason: &str) -> std::result::Result<(), RemoteArenaControlError> {
        if !self.armed {
            return Ok(());
        }
        self.armed = false;
        release_remote_arena_peers_with_deadline(
            self.peers,
            RemoteArenaOwner::Engram,
            reason,
            true,
            self.rollback_timeout,
        )
    }
}

impl Drop for SparkEngramDiscardRollbackGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let reason = if std::thread::panicking() {
            "coordinator Remote Engram attach panicked before ENGRAM_SERVING commit"
        } else {
            "coordinator Remote Engram attach guard dropped before ENGRAM_SERVING commit"
        };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Err(err) = self.rollback_now(reason) {
                tracing::error!(
                    owner = ?RemoteArenaOwner::Engram,
                    %err,
                    timeout_ms = self.rollback_timeout.as_millis() as u64,
                    "Spark Engram discard_prepopulated rollback incomplete during drop/unwind"
                );
            }
        }))
        .is_err()
        {
            tracing::error!(
                owner = ?RemoteArenaOwner::Engram,
                "panic suppressed while releasing Spark Engram arenas during drop/unwind"
            );
        }
    }
}

impl SparkEngramServingSession<NativeRemoteArenaBackend> {
    /// Production V4.1 attachment executed immediately after Spark worker admission completes,
    /// returning a typed [`SparkEngramAttachOutcome`] so callers can fall back under
    /// `ENGRAM_PLACEMENT=auto` ONLY after confirmed all-rank Spark arena cleanup.
    pub fn attach_native_outcome(
        library: Arc<NativeLibrary>,
        peers: &[SocketAddr],
        completed: CompletedEngramAdmission,
        timeout: Duration,
    ) -> SparkEngramAttachOutcome<NativeRemoteArenaBackend> {
        match completed {
            CompletedEngramAdmission::Inactive => return SparkEngramAttachOutcome::Inactive,
            CompletedEngramAdmission::Declined { reason } => {
                // Atomic push-group settlement or local-mount mixed-decline discard already
                // unmapped every rank's THP arena (`0` bytes retained on Sparks).
                return SparkEngramAttachOutcome::DeclinedAndReleased { reason };
            }
            CompletedEngramAdmission::SparkPrepopulated { .. } => {}
        }

        let control_peers = match collect_peer_control_peers(peers) {
            Ok(peers) => peers,
            Err(err) => return SparkEngramAttachOutcome::Fatal(err),
        };
        let setup_rdma = || -> Result<(
            Arc<NativeRemoteArenaInitiatorDriver>,
            Arc<NativeArenaRegistrar>,
            Option<Arc<NativeArenaContext>>,
        )> {
            let selection = resolve_coordinator_rdma_selection(peers)?;
            let ctx = NativeArenaContext::open(library, selection)
                .context("opening coordinator RemoteArena RDMA context for Remote Engram")?;
            let driver = Arc::new(NativeRemoteArenaInitiatorDriver::new(Arc::clone(&ctx)));
            let registrar = Arc::new(NativeArenaRegistrar::from_context(Arc::clone(&ctx)));
            Ok((driver, registrar, Some(ctx)))
        };
        Self::attach_with_rdma_setup(
            &control_peers,
            completed,
            setup_rdma,
            timeout,
            POST_COMMIT_RELEASE_DEADLINE,
        )
    }
}

/// Generic Spark RemoteArena reader factory accepting any N-layer slice of [`SpotCheckTable`]
/// tables (DeepSeek V4.1, Qwen PLE, Hy4 Flash Engram; Item #954).
pub type SparkTableReaderFactory<'a> = Box<
    dyn FnOnce(
            &[&dyn cuteafd_loader_io::SpotCheckTable],
        ) -> Result<Vec<Arc<dyn cuteafd_loader_io::SparkTableReader>>>
        + 'a,
>;

impl<B: RemoteArenaBackend + 'static> SparkEngramServingSession<B> {
    /// Runs coordinator RDMA setup before delegating to [`Self::attach_with_driver_outcome_with_rollback_timeout`].
    ///
    /// Coordinator-local RDMA setup failures (`resolve_coordinator_rdma_selection` /
    /// `NativeArenaContext::open`) are NEVER Spark-side refusals: we issue best-effort
    /// `RemoteArenaRelease { owner: Engram, discard_prepopulated: true }` across all control peers
    /// so prepopulated Spark arenas do not leak, then ALWAYS return [`SparkEngramAttachOutcome::Fatal`]
    /// so `ENGRAM_PLACEMENT=auto` fails closed rather than silently falling back (Review `#1729 Important #2`).
    fn attach_with_rdma_setup<D, R>(
        control_peers: &[SparkControlPeer],
        completed: CompletedEngramAdmission,
        setup_rdma: impl FnOnce() -> Result<(Arc<D>, Arc<R>, Option<Arc<NativeArenaContext>>)>,
        timeout: Duration,
        rollback_timeout: Duration,
    ) -> SparkEngramAttachOutcome<B>
    where
        D: RemoteArenaInitiatorDriver<Backend = B> + 'static,
        R: ArenaRegistrar + 'static,
    {
        match completed {
            CompletedEngramAdmission::Inactive => return SparkEngramAttachOutcome::Inactive,
            CompletedEngramAdmission::Declined { reason } => {
                return SparkEngramAttachOutcome::DeclinedAndReleased { reason };
            }
            CompletedEngramAdmission::SparkPrepopulated { .. } => {}
        }
        let (driver, registrar, native_ctx) = match setup_rdma() {
            Ok(ready) => ready,
            Err(err) => {
                let reason = format!("{err:#}");
                if let Err(release_err) = release_remote_arena_peers_with_deadline(
                    control_peers,
                    RemoteArenaOwner::Engram,
                    &reason,
                    true,
                    rollback_timeout,
                ) {
                    return SparkEngramAttachOutcome::Fatal(err.context(format!(
                        "incomplete discard_prepopulated release after coordinator RDMA setup failure: {release_err}"
                    )));
                }
                return SparkEngramAttachOutcome::Fatal(err);
            }
        };
        Self::attach_with_driver_outcome_with_rollback_timeout(
            driver,
            registrar,
            native_ctx,
            control_peers,
            completed,
            timeout,
            rollback_timeout,
        )
    }

    /// Generic attachment shared by fast loopback CPU tests over `MockControlFabric`, returning
    /// the typed [`SparkEngramAttachOutcome`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn attach_with_driver_outcome<D, R>(
        driver: Arc<D>,
        registrar: Arc<R>,
        native_ctx: Option<Arc<NativeArenaContext>>,
        control_peers: &[SparkControlPeer],
        completed: CompletedEngramAdmission,
        timeout: Duration,
    ) -> SparkEngramAttachOutcome<B>
    where
        D: RemoteArenaInitiatorDriver<Backend = B> + 'static,
        R: ArenaRegistrar + 'static,
    {
        Self::attach_with_driver_outcome_with_rollback_timeout(
            driver,
            registrar,
            native_ctx,
            control_peers,
            completed,
            timeout,
            POST_COMMIT_RELEASE_DEADLINE,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attach_with_driver_outcome_with_rollback_timeout<D, R>(
        driver: Arc<D>,
        registrar: Arc<R>,
        native_ctx: Option<Arc<NativeArenaContext>>,
        control_peers: &[SparkControlPeer],
        completed: CompletedEngramAdmission,
        timeout: Duration,
        rollback_timeout: Duration,
    ) -> SparkEngramAttachOutcome<B>
    where
        D: RemoteArenaInitiatorDriver<Backend = B> + 'static,
        R: ArenaRegistrar + 'static,
    {
        let client = RemoteArenaClusterClient::new(driver)
            .with_timeout(timeout)
            .with_post_commit_release_deadline(rollback_timeout);
        let (column_map, serving_ranks) = match completed {
            CompletedEngramAdmission::Inactive => return SparkEngramAttachOutcome::Inactive,
            CompletedEngramAdmission::Declined { reason } => {
                return SparkEngramAttachOutcome::DeclinedAndReleased { reason };
            }
            CompletedEngramAdmission::SparkPrepopulated { column_map } => {
                // Arm discard_prepopulated rollback guard BEFORE `attach_engram_serving`
                // because every Spark rank already holds its 31-47 GiB `prepopulated_engram` THP
                // arena (Review #1714 (2)).
                let mut rollback_guard = SparkEngramDiscardRollbackGuard {
                    peers: control_peers,
                    rollback_timeout,
                    armed: true,
                };
                let per_rank_bytes = match usize::try_from(column_map.per_rank_arena_bytes()) {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        let detail =
                            format!("Remote Engram per-rank arena size overflows usize: {err}");
                        let _ = rollback_guard.rollback_now(&detail);
                        return SparkEngramAttachOutcome::Fatal(anyhow::anyhow!(detail));
                    }
                };
                match client.attach_engram_serving(
                    control_peers,
                    per_rank_bytes,
                    EngineConfig::default(),
                ) {
                    Ok(serving) => {
                        rollback_guard.armed = false;
                        tracing::info!(
                            ranks = serving.len(),
                            per_rank_bytes,
                            "attached prepopulated REMOTE_READ-only ENGRAM_SERVING arenas"
                        );
                        (column_map, serving)
                    }
                    Err(attach_err) => {
                        let recoverable = is_recoverable_pre_ready_control_error(&attach_err);
                        let reason = format!(
                            "attaching prepopulated ENGRAM_SERVING arenas failed: {attach_err}"
                        );
                        return match rollback_guard.rollback_now(&reason) {
                            Ok(()) if recoverable => {
                                SparkEngramAttachOutcome::DeclinedAndReleased { reason }
                            }
                            Ok(()) => SparkEngramAttachOutcome::Fatal(
                                anyhow::Error::new(attach_err).context(
                                    "non-recoverable SparkPrepopulated attach failure (Spark arenas discarded cleanly)",
                                ),
                            ),
                            Err(release_err) => SparkEngramAttachOutcome::Fatal(
                                anyhow::Error::new(attach_err).context(format!(
                                    "incomplete discard_prepopulated release after SparkPrepopulated attach failure: {release_err}"
                                )),
                            ),
                        };
                    }
                }
            }
        };

        let committed_ranks: Vec<(u32, u64, u64)> = match serving_ranks
            .iter()
            .map(|r| -> Result<(u32, u64, u64)> {
                Ok((
                    u32::try_from(r.rank).context("Spark rank exceeds u32")?,
                    r.arena_bytes,
                    r.registration_bytes,
                ))
            })
            .collect::<Result<_>>()
        {
            Ok(ranks) => ranks,
            Err(err) => {
                drop(serving_ranks);
                let reason = format!("post-attach rank accounting error: {err:#}");
                let _ = release_remote_arena_peers_with_deadline(
                    control_peers,
                    RemoteArenaOwner::Engram,
                    &reason,
                    true,
                    rollback_timeout,
                );
                return SparkEngramAttachOutcome::Fatal(err);
            }
        };
        let telemetry_guard = Arc::new(
            crate::shared::memory_report::reconcile::record_spark_remote_arena(
                RemoteArenaOwner::Engram,
                &committed_ranks,
            ),
        );

        let mut serving_rkeys = Vec::with_capacity(serving_ranks.len());
        let mut decode_engines = Vec::with_capacity(serving_ranks.len());
        let mut prefill_engines = Vec::with_capacity(serving_ranks.len());
        for rank in serving_ranks {
            serving_rkeys.push(rank.serving_rkey);
            decode_engines.push(Arc::new(Mutex::new(rank.decode_engine)));
            prefill_engines.push(Arc::new(Mutex::new(rank.prefill_engine)));
        }

        SparkEngramAttachOutcome::Attached(Self {
            column_map: Arc::new(column_map),
            registrar: Some(registrar as Arc<dyn ArenaRegistrar>),
            native_ctx,
            control_peers: control_peers.to_vec(),
            rollback_timeout,
            serving_rkeys,
            decode_engines,
            prefill_engines,
            wait_timeout: ENGRAM_RUNTIME_READ_TIMEOUT,
            telemetry_guard: Some(telemetry_guard),
            release_on_drop: true,
        })
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn attach_with_driver<D, R>(
        driver: Arc<D>,
        registrar: Arc<R>,
        native_ctx: Option<Arc<NativeArenaContext>>,
        control_peers: &[SparkControlPeer],
        completed: CompletedEngramAdmission,
        timeout: Duration,
    ) -> Result<Self>
    where
        D: RemoteArenaInitiatorDriver<Backend = B> + 'static,
        R: ArenaRegistrar + 'static,
    {
        match Self::attach_with_driver_outcome(
            driver,
            registrar,
            native_ctx,
            control_peers,
            completed,
            timeout,
        ) {
            SparkEngramAttachOutcome::Attached(session) => Ok(session),
            SparkEngramAttachOutcome::Inactive => {
                anyhow::bail!("attach_with_driver invoked on Inactive Engram admission")
            }
            SparkEngramAttachOutcome::DeclinedAndReleased { reason } => {
                anyhow::bail!("{reason}")
            }
            SparkEngramAttachOutcome::Fatal(err) => Err(err),
        }
    }

    /// Returns the shared coordinator [`NativeArenaContext`] (if native) so `HostTier::build`
    /// can reuse the exact same PD/context when `HOST_CACHE_PLACEMENT=spark` is also active.
    pub fn shared_context(&self) -> Option<Arc<NativeArenaContext>> {
        self.native_ctx.clone()
    }

    /// Returns the committed Spark control peers for post-attach rollback protection.
    pub fn control_peers(&self) -> &[SparkControlPeer] {
        &self.control_peers
    }

    /// Returns the post-commit rollback release deadline configured on this session.
    pub fn rollback_timeout(&self) -> Duration {
        self.rollback_timeout
    }

    /// Returns a rollback guard that issues `RemoteArenaRelease` (`discard_prepopulated=true`)
    /// across all committed Spark peers if post-commit table attachment fails before serving begins.
    pub fn commit_rollback_guard(
        &self,
        reason: impl Into<String>,
    ) -> SparkEngramCommitRollbackGuard {
        SparkEngramCommitRollbackGuard::new(
            self.control_peers.clone(),
            self.rollback_timeout,
            reason,
        )
    }

    /// Runs the mandatory 1,024-row per-column byte-exact spot-check + `drop_cached` over the
    /// `REMOTE_READ`-only `ENGRAM_SERVING` MRs and returns one attached
    /// [`cuteafd_loader_io::SparkTableReader`] per layer backed by its registered `RowCache` MR
    /// and a per-layer registered scratch pool of `(scratch_lanes x scratch_slot_bytes)`
    /// (RFC #425 R2 §§ 4b-4c, Item #954).
    pub fn attach_tables(
        mut self,
        tables: &[&dyn cuteafd_loader_io::SpotCheckTable],
        scratch_lanes: usize,
        scratch_slot_bytes: usize,
    ) -> Result<Vec<Arc<dyn cuteafd_loader_io::SparkTableReader>>> {
        // Transfer rollback responsibility from `self`'s Drop impl to `release_guard` so we can
        // take ownership of the inner fields while still guaranteeing one `RemoteArenaRelease`
        // across all Spark peers if any step below fails.
        self.release_on_drop = false;
        let column_map = Arc::clone(&self.column_map);
        let registrar = self
            .registrar
            .take()
            .context("SparkEngramServingSession missing ArenaRegistrar")?;
        let control_peers = std::mem::take(&mut self.control_peers);
        let rollback_timeout = self.rollback_timeout;
        let serving_rkeys = std::mem::take(&mut self.serving_rkeys);
        let decode_engines = std::mem::take(&mut self.decode_engines);
        let prefill_engines = std::mem::take(&mut self.prefill_engines);
        let wait_timeout = self.wait_timeout;
        let telemetry_guard = self
            .telemetry_guard
            .take()
            .context("SparkEngramServingSession missing telemetry guard")?;
        drop(self);

        let mut release_guard = SparkEngramCommitRollbackGuard::new(
            control_peers,
            rollback_timeout,
            "Remote Engram table attach failed after Spark commit",
        );
        let result = (|| -> Result<Vec<Arc<dyn cuteafd_loader_io::SparkTableReader>>> {
            ensure!(
                tables.len() == column_map.num_layers(),
                "Spark Remote Engram table count ({}) differs from column map layers ({})",
                tables.len(),
                column_map.num_layers()
            );
            let row_bytes = column_map.row_bytes();
            // Step 1: Mandatory 1,024-row per-column byte-exact spot-check + `drop_cached`.
            let mut readback = RegisteredHostBuffer::allocate_and_register_dyn(
                ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN * row_bytes,
                Arc::clone(&registrar),
            )
            .context("allocating registered readback buffer for Remote Engram spot-check")?;
            {
                let mut guards: Vec<std::sync::MutexGuard<'_, RemoteArenaEngine<B>>> =
                    prefill_engines
                        .iter()
                        .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()))
                        .collect();
                let mut targets: Vec<SparkRankServingTarget<'_, B>> = guards
                    .iter_mut()
                    .zip(&serving_rkeys)
                    .map(|(guard, &serving_rkey)| SparkRankServingTarget {
                        engine: &mut **guard,
                        serving_rkey,
                    })
                    .collect();
                let spot = spot_check_spark_engram(
                    tables,
                    &column_map,
                    &mut targets,
                    &mut readback,
                    DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT,
                )
                .context("Remote Engram 1,024-row per-column spot-check failed")?;
                tracing::info!(
                    columns_checked = spot.columns_checked,
                    rows_checked = spot.rows_checked,
                    bytes_checked = spot.bytes_checked,
                    tables_dropped_cached = spot.tables_dropped_cached,
                    "Remote Engram byte-exact spot-check passed and local page cache dropped"
                );
            }
            drop(readback);

            // Step 2: Register each layer's 2 MiB THP RowCache landing MR and allocate its admitted
            // per-lane Uncached scratch pool (`1 prefill + decode_lanes`).
            let mut readers: Vec<Arc<dyn cuteafd_loader_io::SparkTableReader>> =
                Vec::with_capacity(tables.len());
            for (layer, table) in tables.iter().enumerate() {
                let cache_mr = Arc::new(
                    RegisteredRowCacheMr::register_dyn(
                        Arc::clone(table.cache()),
                        Arc::clone(&registrar),
                    )
                    .with_context(|| {
                        format!("registering Remote Engram RowCache MR for layer {layer}")
                    })?,
                );
                let scratch_pool = RegisteredScratchPool::new_dyn(
                    scratch_lanes,
                    scratch_slot_bytes,
                    Arc::clone(&registrar),
                )
                .with_context(|| {
                    format!(
                        "allocating Remote Engram scratch pool ({scratch_lanes} lanes x {scratch_slot_bytes} B) for layer {layer}"
                    )
                })?;
                let reader = RemoteEngramLayerReader::new(
                    layer,
                    Arc::clone(&column_map),
                    cache_mr,
                    serving_rkeys.clone(),
                    decode_engines.clone(),
                    prefill_engines.clone(),
                    scratch_pool,
                    wait_timeout,
                )
                .with_context(|| format!("building RemoteEngramLayerReader for layer {layer}"))?;
                readers.push(Arc::new(TrackedSparkEngramReader {
                    inner: reader as Arc<dyn cuteafd_loader_io::SparkTableReader>,
                    _telemetry: Arc::clone(&telemetry_guard),
                }));
            }
            Ok(readers)
        })();
        match result {
            Ok(readers) => {
                release_guard.disarm();
                Ok(readers)
            }
            Err(err) => {
                // Drop local RDMA engines/registrations and telemetry guard before releasing
                // the committed Spark arenas across every peer.
                drop(decode_engines);
                drop(prefill_engines);
                drop(registrar);
                drop(telemetry_guard);
                release_guard.release_now(&format!("Remote Engram attach_tables failed: {err:#}"));
                Err(err)
            }
        }
    }

    /// Builds a generic N-layer [`SparkTableReaderFactory`] consuming `&[&dyn SpotCheckTable]`
    /// with explicit `(scratch_lanes, scratch_slot_bytes)` per layer (Item #954).
    pub fn into_table_reader_factory(
        self,
        scratch_lanes: usize,
        scratch_slot_bytes: usize,
    ) -> SparkTableReaderFactory<'static> {
        Box::new(move |tables: &[&dyn cuteafd_loader_io::SpotCheckTable]| {
            self.attach_tables(tables, scratch_lanes, scratch_slot_bytes)
        })
    }

    /// Builds the 2-layer V4.1 [`SparkEngramReaderFactory`] consumed by
    /// `EngramPipeline::new_admitted_with_placement`.
    pub fn into_reader_factory(
        self,
        shape: EngramStagingShape,
    ) -> SparkEngramReaderFactory<'static> {
        let row_bytes = self.column_map.row_bytes();
        let scratch_lanes = 1 + usize::from(shape.decode_lanes());
        let scratch_slot_bytes = shape.uncached_scratch_per_layer_lane(row_bytes);
        Box::new(move |tables: &[EngramTable; 2]| -> Result<[Arc<dyn SparkEngramReader>; 2]> {
            let spot_tables: [&dyn cuteafd_loader_io::SpotCheckTable; 2] = [&tables[0], &tables[1]];
            let readers = self.attach_tables(&spot_tables, scratch_lanes, scratch_slot_bytes)?;
            let [r0, r1]: [Arc<dyn SparkEngramReader>; 2] = readers
                .try_into()
                .map_err(|_| anyhow::anyhow!("expected exactly 2 Engram layer readers"))?;
            Ok([r0, r1])
        })
    }
}

/// Coordinator reply-ref host table (#573 PR5, R3 §6 "Coordinator host table"):
/// `host[R][Ls][256][8192]` BF16 in pinned, device-mapped host memory (`reply-ref/q-host`,
/// `Space::Pinned`, named owner, zero `other_bytes`), rank-major so rank `r`'s table is the
/// contiguous slice at `r * slice_bytes`. The whole table is registered once as a local
/// `LOCAL_WRITE` RDMA MR so every rank's RDMA_READ lands in place, and [`Self::device_ptr`] lets
/// a kernel read it zero-copy.
///
/// The mapped allocation belongs to the calling thread's current CUDA device: allocate it under
/// the `intake_home` device. Its pages are not NUMA-bound (`cuteafd_alloc_host_buffer` does not
/// `mbind`).
pub struct ReplyRefHostTable<'a> {
    mr: Option<RegisteredMr>,
    registrar: Arc<dyn ArenaRegistrar>,
    context: Option<Arc<NativeArenaContext>>,
    device: CuteafdDeviceBuffer,
    storage: Option<HostAllocation<'a>>,
    ranks: usize,
    slice_bytes: usize,
}

// SAFETY: the table exclusively owns its pinned allocation and MR. No method borrows the
// allocation as a whole: `slice` forms one rank's range from a raw pointer, under its caller's
// proof that the NIC is done with that range. The NIC writes only inside
// `read_reply_ref_tables`, which holds the table mutably, into disjoint per-rank ranges.
unsafe impl Send for ReplyRefHostTable<'_> {}
unsafe impl Sync for ReplyRefHostTable<'_> {}

impl<'a> ReplyRefHostTable<'a> {
    /// Allocates `ranks * slice_bytes` of zeroed pinned, device-mapped host memory and registers
    /// it once on `context` for RDMA_READ landing. `slice_bytes` is one rank's table
    /// (`TableDigest::table_bytes`), whole 2 MiB stripes.
    pub fn allocate(
        library: &'a NativeLibrary,
        context: Arc<NativeArenaContext>,
        ranks: usize,
        slice_bytes: usize,
    ) -> Result<Self> {
        let registrar = Arc::new(NativeArenaRegistrar::from_context(Arc::clone(&context)));
        Self::allocate_with(library, registrar, Some(context), ranks, slice_bytes)
    }

    fn allocate_with(
        library: &'a NativeLibrary,
        registrar: Arc<dyn ArenaRegistrar>,
        context: Option<Arc<NativeArenaContext>>,
        ranks: usize,
        slice_bytes: usize,
    ) -> Result<Self> {
        ensure!(ranks > 0, "reply-ref host table needs at least one Spark rank");
        ensure!(
            slice_bytes > 0 && slice_bytes % REMOTE_ARENA_STRIPE_BYTES == 0,
            "reply-ref slice of {slice_bytes} B is not whole 2 MiB stripes"
        );
        let bytes = ranks
            .checked_mul(slice_bytes)
            .context("reply-ref host table byte size overflows")?;
        let storage = HostAllocation::new(library, bytes, reply_ref_q_host_owner_tag())
            .context("allocating the pinned reply-ref/q-host table")?;
        let device = library
            .cuda_host_buffer_device_alias(storage.buffer)
            .context("mapping the reply-ref/q-host table for device reads")?;
        // SAFETY: `storage` stays allocated until `Drop` has deregistered this MR.
        let mr = unsafe {
            registrar.register_host(
                storage.buffer.ptr,
                bytes,
                RemoteArenaAccess::COORDINATOR_LANDING,
                false,
            )
        }
        .context("registering the reply-ref/q-host table for RDMA_READ landing")?;
        Ok(Self {
            mr: Some(mr),
            registrar,
            context,
            device,
            storage: Some(storage),
            ranks,
            slice_bytes,
        })
    }

    /// A table registered through `registrar` with no RDMA context behind it.
    #[cfg(any(test, feature = "test-support"))]
    pub fn for_tests(library: &'a NativeLibrary, registrar: Arc<dyn ArenaRegistrar>, ranks: usize,
        slice_bytes: usize) -> Result<Self> {
        Self::allocate_with(library, registrar, None, ranks, slice_bytes)
    }

    /// Resolves the coordinator RDMA route to `peers`, opens its RemoteArena context, and
    /// allocates the table for `peers.len()` ranks on it.
    pub fn allocate_for_peers(
        library: &'a Arc<NativeLibrary>,
        peers: &[SocketAddr],
        slice_bytes: usize,
    ) -> Result<Self> {
        let selection = resolve_coordinator_rdma_selection(peers)?;
        let context = NativeArenaContext::open(Arc::clone(library), selection)
            .context("opening the coordinator RemoteArena RDMA context for reply-ref tables")?;
        Self::allocate(library, context, peers.len(), slice_bytes)
    }

    /// Device pointer of `host[0][0][0][0]` for zero-copy kernel reads.
    pub fn device_ptr(&self) -> *mut std::ffi::c_void {
        self.device.ptr
    }

    /// The device alias of the whole table.
    pub fn device_buffer(&self) -> CuteafdDeviceBuffer {
        self.device
    }

    pub fn bytes(&self) -> usize {
        self.ranks * self.slice_bytes
    }

    pub fn slice_bytes(&self) -> usize {
        self.slice_bytes
    }

    pub fn ranks(&self) -> usize {
        self.ranks
    }

    fn context(&self) -> Option<&Arc<NativeArenaContext>> {
        self.context.as_ref()
    }
}

impl ReplyRefLanding for ReplyRefHostTable<'_> {
    fn local_region(&self) -> u32 {
        self.mr.expect("live reply-ref host table MR").region
    }
    fn ranks(&self) -> usize {
        self.ranks
    }
    fn slice_bytes(&self) -> usize {
        self.slice_bytes
    }
    /// `[Ls][256][8192]` BF16.
    unsafe fn slice(&self, rank: usize) -> &[u8] {
        assert!(rank < self.ranks, "reply-ref rank {rank} outside {}", self.ranks);
        let storage = self.storage.as_ref().expect("live reply-ref host table");
        // SAFETY: `ranks * slice_bytes` bytes are allocated; the caller proves this rank's
        // range is quiescent.
        unsafe {
            std::slice::from_raw_parts(storage.buffer.ptr.cast::<u8>().add(rank * self.slice_bytes), self.slice_bytes)
        }
    }
    fn quarantine(&mut self) {
        self.mr = None;
        // The registrar keeps the RDMA context, and the context the native library.
        std::mem::forget((self.storage.take(), Arc::clone(&self.registrar), self.context.take()));
    }
}

impl Drop for ReplyRefHostTable<'_> {
    fn drop(&mut self) {
        if let Some(mr) = self.mr.take() {
            if let Err(err) = self.registrar.deregister(mr.region) {
                tracing::error!(
                    %err,
                    "failed to deregister the reply-ref/q-host MR; retaining the pinned table for DMA safety"
                );
                std::mem::forget(self.storage.take());
            }
        }
        self.storage.take();
    }
}

/// Ergo startup reply-ref transport (#573 PR5): reads every Spark rank's `remote-arena/reply-ref`
/// table into `host` over the host table's own RDMA context, verifying each rank's Ready digest
/// against `predicted[r]` and the sha256 of each landed slice, and releasing every Spark arena
/// (also on failure). `peers` are the Spark peers in rank order after model admission sealed
/// their `worker_session_id`s. Any error is fatal at startup. Returns the received digests.
pub fn read_reply_ref_tables(
    peers: &[SocketAddr],
    host: &mut ReplyRefHostTable<'_>,
    predicted: &[TableDigest],
) -> Result<Vec<TableDigest>> {
    let control_peers = collect_peer_control_peers(peers)?;
    let context = Arc::clone(
        host.context()
            .context("reply-ref host table has no RemoteArena RDMA context")?,
    );
    let driver = Arc::new(NativeRemoteArenaInitiatorDriver::new(context));
    read_reply_ref_tables_with(
        driver,
        &control_peers,
        host,
        predicted,
        DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT,
    )
}

fn read_reply_ref_tables_with<D, L>(
    driver: Arc<D>,
    control_peers: &[SparkControlPeer],
    landing: &mut L,
    predicted: &[TableDigest],
    control_timeout: Duration,
) -> Result<Vec<TableDigest>>
where
    D: RemoteArenaInitiatorDriver,
    L: ReplyRefLanding + Sync + ?Sized,
{
    let started = std::time::Instant::now();
    let digests = RemoteArenaClusterClient::new(driver)
        .with_timeout(control_timeout)
        .read_reply_ref_tables(control_peers, landing, predicted, REPLY_REF_READ_TIMEOUT)
        .context("reading Spark reply-ref tables at startup (fatal: no partial serving, no retry)")?;
    tracing::info!(
        ranks = control_peers.len(),
        slice_bytes = landing.slice_bytes(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "reply-ref tables landed in reply-ref/q-host and verified; Spark arenas released"
    );
    Ok(digests)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::remote_arena::{
        EngramPlacementDecision, EngramPlacementMode, RemoteArenaOwner, ResolvedEngramPlacement,
        ENGRAM_FP8_ROW_BYTES, REMOTE_ARENA_THP_BYTES,
    };
    use cuteafd_core::DType;
    use cuteafd_ffi::remote_arena::RemoteArenaAccess;
    use cuteafd_ffi::thp_arena::ThpHostArena;
    use cuteafd_loader_placement::configure_engram_tables_with_placement;
    use cuteafd_loader_io::formats::mapped_preload::MappedPlacement;
    use cuteafd_loader_io::formats::mapped_table::ReadPriority;
    use cuteafd_loader_io::{MappedTable, RowFormat};
    use cuteafd_transport::remote_arena::control::test_fabric::{
        LoopbackSparkControlServer, MockControlFabric, SyntheticThpSystem,
    };
    use cuteafd_transport::remote_arena::SparkRemoteArenaHost;

    fn make_fp8_table(dir: &std::path::Path, name: &str, rows: u64, seed: u8) -> EngramTable {
        let w_path = dir.join(format!("{name}.w.bin"));
        let s_path = dir.join(format!("{name}.s.bin"));
        let mut w = vec![0u8; rows as usize * 256];
        let mut s = vec![0u8; rows as usize * 8];
        for r in 0..rows as usize {
            for j in 0..256 {
                w[r * 256 + j] = seed.wrapping_add((r as u8).wrapping_mul(19)).wrapping_add(j as u8);
            }
            for j in 0..8 {
                s[r * 8 + j] = (seed ^ (r as u8)).wrapping_add(j as u8 * 13);
            }
        }
        std::fs::write(&w_path, &w).unwrap();
        std::fs::write(&s_path, &s).unwrap();
        // SAFETY: temp dir outlives returned `EngramTable`.
        let wm = unsafe {
            MappedTable::single(&w_path, 0, rows, RowFormat::of(DType::U8, 256).unwrap()).unwrap()
        };
        let sm = unsafe {
            MappedTable::single(&s_path, 0, rows, RowFormat::of(DType::U8, 8).unwrap()).unwrap()
        };
        EngramTable::new(wm, sm).unwrap()
    }

    #[test]
    fn spark_engram_session_wires_prepopulated_arenas_through_pipeline_tables() {
        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let tmp = tempfile::tempdir().unwrap();
        let col_rows = 1200u64;
        let layer_cols = [col_rows, col_rows];
        let total_rows = col_rows * 2;
        let col_map = EngramColumnMap::from_layer_columns(
            &[&layer_cols[..], &layer_cols[..]],
            ENGRAM_FP8_ROW_BYTES,
            2,
        )
        .unwrap();
        let rank_bytes = col_map.per_rank_arena_bytes() as usize;
        assert_eq!(rank_bytes, REMOTE_ARENA_THP_BYTES);
        let shape = EngramStagingShape::new(64, 1, 1).unwrap();
        let decision = EngramPlacementDecision {
            requested: EngramPlacementMode::Spark,
            resolved: ResolvedEngramPlacement::Spark,
            reason: "test explicit spark".into(),
        };

        // --- Case 1: SparkNestPush -> direct ENGRAM_SERVING (zero fill MR) -> byte-exact rows ---
        {
            let fabric = MockControlFabric::new();
            let t0_src = make_fp8_table(tmp.path(), "push_l0", total_rows, 0x21);
            let t1_src = make_fp8_table(tmp.path(), "push_l1", total_rows, 0x63);
            let mut prepop = [
                ThpHostArena::allocate_with_system(
                    RemoteArenaOwner::Engram.tag(),
                    rank_bytes,
                    &SyntheticThpSystem,
                )
                .unwrap(),
                ThpHostArena::allocate_with_system(
                    RemoteArenaOwner::Engram.tag(),
                    rank_bytes,
                    &SyntheticThpSystem,
                )
                .unwrap(),
            ];
            let refs = [&t0_src, &t1_src];
            for col in col_map.all_columns() {
                let base = col.remote_base_offset as usize;
                let len = col.byte_len as usize;
                refs[col.layer]
                    .pack_row_range(
                        col.row_start,
                        col.row_count as usize,
                        &mut prepop[col.rank].as_mut_slice()[base..base + len],
                        false,
                    )
                    .unwrap();
            }
            let [p0, p1] = prepop;
            let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                0,
                5000,
                fabric.responder_driver(0, false),
                Some(p0),
            )));
            let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                1,
                5001,
                fabric.responder_driver(1, false),
                Some(p1),
            )));
            let initiator = fabric.initiator_driver();
            let peers = vec![
                SparkControlPeer {
                    rank: 0,
                    addr: s0.addr,
                    worker_session_id: 5000,
                },
                SparkControlPeer {
                    rank: 1,
                    addr: s1.addr,
                    worker_session_id: 5001,
                },
            ];

            let session = SparkEngramServingSession::attach_with_driver(
                Arc::clone(&initiator),
                Arc::clone(&initiator),
                None,
                &peers,
                CompletedEngramAdmission::SparkPrepopulated {
                    column_map: col_map.clone(),
                },
                Duration::from_secs(30),
            )
            .unwrap();
            assert!(fabric
                .responder_register_history()
                .iter()
                .all(|(_, access, _)| *access == RemoteArenaAccess::ENGRAM_SERVING));

            let t0 = make_fp8_table(tmp.path(), "push_l0", total_rows, 0x21);
            let t1 = make_fp8_table(tmp.path(), "push_l1", total_rows, 0x63);
            let (configured, placement) = configure_engram_tables_with_placement(
                [t0, t1],
                shape,
                MappedPlacement::default(),
                &decision,
                Some(session.into_reader_factory(shape)),
                Some(&SyntheticThpSystem),
            )
            .unwrap();
            assert_eq!(placement.preloaded, 0);
            assert!(configured[0].spark_reader().is_some());
            assert!(configured[1].spark_reader().is_some());

            let sample = [0u64, 5, 1199, 1200, 2399];
            let mut exp0 = vec![0u8; sample.len() * ENGRAM_FP8_ROW_BYTES];
            t0_src.pack_rows(&sample, &mut exp0).unwrap();
            let mut read = configured[0]
                .spark_reader()
                .unwrap()
                .start_read(&[], &[], None, &sample, ReadPriority::Decode)
                .unwrap();
            read.finish().unwrap();
            for (i, row) in exp0.chunks_exact(ENGRAM_FP8_ROW_BYTES).enumerate() {
                assert_eq!(read.uncached_row(i), row);
            }
            let sample1 = [1u64, 77, 1199, 1201, 2398];
            let mut exp1 = vec![0u8; sample1.len() * ENGRAM_FP8_ROW_BYTES];
            t1_src.pack_rows(&sample1, &mut exp1).unwrap();
            let mut read1 = configured[1]
                .spark_reader()
                .unwrap()
                .start_read(&[], &[], None, &sample1, ReadPriority::Prefill)
                .unwrap();
            read1.finish().unwrap();
            for (i, row) in exp1.chunks_exact(ENGRAM_FP8_ROW_BYTES).enumerate() {
                assert_eq!(read1.uncached_row(i), row);
            }
        }
    }

    /// Review #1298 I5: `resolve_coordinator_rdma_selection` MUST propagate `select_rdma_route`
    /// errors (never silently fall back to an unrelated active RoCEv2 port) AND refuse when
    /// multiple Spark peers resolve to different `(device, port, gid_index)` endpoints.
    #[test]
    fn coordinator_rdma_selection_propagates_route_errors_and_rejects_mismatched_peers() {
        let p0: SocketAddr = "10.55.0.10:19000".parse().unwrap();
        let p1: SocketAddr = "10.55.0.11:19000".parse().unwrap();
        let p2: SocketAddr = "10.55.1.12:19000".parse().unwrap();

        // 1. Empty peers fails closed.
        assert!(resolve_coordinator_rdma_selection_with(&[], |_| unreachable!()).is_err());

        // 2. Route resolution error on rank 0 or a later rank propagates directly (never falls back
        //    to an active RoCEv2 port on an unrelated subnet).
        let unrelated_port = fabric::RdmaPort {
            device: "mlx5_unrelated".into(),
            port: 1,
            active: true,
            link_layer: "Ethernet".into(),
            link_gbps: 200.0,
            netdev: Some("eth9".into()),
            mtu: Some(9000),
            roce_v2: vec![(3, std::net::Ipv4Addr::new(192, 168, 99, 1))],
            subnets: vec![(std::net::Ipv4Addr::new(192, 168, 99, 0), 24)],
            pci: None,
        };
        let loopback: SocketAddr = "127.0.0.1:19000".parse().unwrap();
        let route_err = resolve_coordinator_rdma_selection_with(&[loopback], |peer| {
            fabric::select_rdma_route(&[unrelated_port.clone()], peer)
        })
        .err()
        .expect("missing RoCEv2 GID for routed peer must fail closed, never fall back");
        let msg = format!("{route_err:#}");
        assert!(msg.contains("refusing fallback"), "{msg}");
        assert!(msg.contains("no active RoCE v2 IPv4 GID"), "{msg}");

        // 3. Matching selection across all peers succeeds.
        let sel_a = RdmaSelection {
            device: "mlx5_0".into(),
            port: 1,
            gid_index: 3,
        };
        let sel_b = RdmaSelection {
            device: "mlx5_1".into(),
            port: 1,
            gid_index: 5,
        };
        let ok = resolve_coordinator_rdma_selection_with(&[p0, p1], |_| Ok(sel_a.clone()))
            .expect("matching peers must succeed");
        assert_eq!(ok, sel_a);

        // 4. Diverging route on rank 2 MUST fail closed naming the mismatched rank and peer!
        let mismatch_err = resolve_coordinator_rdma_selection_with(&[p0, p1, p2], |peer| {
            if peer == p2 {
                Ok(sel_b.clone())
            } else {
                Ok(sel_a.clone())
            }
        })
        .err()
        .expect("diverging RDMA selection across peers must fail closed");
        let mismatch_msg = format!("{mismatch_err:#}");
        assert!(mismatch_msg.contains("rank 2"), "{mismatch_msg}");
        assert!(mismatch_msg.contains("10.55.1.12:19000"), "{mismatch_msg}");
        assert!(mismatch_msg.contains("mlx5_1"), "{mismatch_msg}");
        assert!(mismatch_msg.contains("mlx5_0"), "{mismatch_msg}");
    }

    #[test]
    fn spark_engram_serving_commit_records_reconciliation_owners_through_pipeline_lifetime() {
        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let tmp = tempfile::tempdir().unwrap();
        let col_rows = 1200u64;
        let layer_cols = [col_rows, col_rows];
        let total_rows = col_rows * 2;
        let col_map = EngramColumnMap::from_layer_columns(
            &[&layer_cols[..], &layer_cols[..]],
            ENGRAM_FP8_ROW_BYTES,
            2,
        )
        .unwrap();
        let per_rank_bytes = col_map.per_rank_arena_bytes() as usize;
        let shape = EngramStagingShape::new(64, 1, 1).unwrap();
        let decision = EngramPlacementDecision {
            requested: EngramPlacementMode::Spark,
            resolved: ResolvedEngramPlacement::Spark,
            reason: "test explicit spark".into(),
        };

        let fabric = MockControlFabric::new();
        let t0_src = make_fp8_table(tmp.path(), "tel_l0", total_rows, 0x31);
        let t1_src = make_fp8_table(tmp.path(), "tel_l1", total_rows, 0x73);
        let mut prepop = [
            ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Engram.tag(),
                per_rank_bytes,
                &SyntheticThpSystem,
            )
            .unwrap(),
            ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Engram.tag(),
                per_rank_bytes,
                &SyntheticThpSystem,
            )
            .unwrap(),
        ];
        let refs = [&t0_src, &t1_src];
        for col in col_map.all_columns() {
            let base = col.remote_base_offset as usize;
            let len = col.byte_len as usize;
            refs[col.layer]
                .pack_row_range(
                    col.row_start,
                    col.row_count as usize,
                    &mut prepop[col.rank].as_mut_slice()[base..base + len],
                    false,
                )
                .unwrap();
        }
        let [p0, p1] = prepop;
        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            8100,
            fabric.responder_driver(0, false),
            Some(p0),
        )));
        let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            8101,
            fabric.responder_driver(1, false),
            Some(p1),
        )));
        let initiator = fabric.initiator_driver();
        let peers = vec![
            SparkControlPeer { rank: 0, addr: s0.addr, worker_session_id: 8100 },
            SparkControlPeer { rank: 1, addr: s1.addr, worker_session_id: 8101 },
        ];

        let session = SparkEngramServingSession::attach_with_driver(
            Arc::clone(&initiator),
            Arc::clone(&initiator),
            None,
            &peers,
            CompletedEngramAdmission::SparkPrepopulated {
                column_map: col_map.clone(),
            },
            Duration::from_secs(5),
        )
        .expect("SparkPrepopulated ENGRAM_SERVING attach must succeed");

        let assert_live = || {
            let live = crate::shared::memory_report::reconcile::snapshot_remote_arenas_for_test();
            for rank in [0u32, 1u32] {
                let (acct, reg_allocs) = live
                    .get(&rank)
                    .copied()
                    .unwrap_or_else(|| panic!("missing post-RACT Engram telemetry for spark{rank}"));
                assert_eq!(acct.kv_bytes, 0);
                assert_eq!(acct.engram_bytes, per_rank_bytes as u64);
                assert!(acct.registration_bytes > 0);
                assert_eq!(acct.other_bytes(), 0);
                assert_eq!(reg_allocs, 1);
            }
        };
        assert_live();

        // Transfer ownership through into_reader_factory -> wired EngramTables (consuming session).
        // Telemetry MUST stay live for the entire lifetime of the wired EngramTables!
        let table_bytes = 2 * total_rows * ENGRAM_FP8_ROW_BYTES as u64;
        let placement = MappedPlacement::resolve(2, 0, 0, table_bytes, table_bytes).admit_tables(table_bytes);
        let (wired_tables, _) = configure_engram_tables_with_placement(
            [t0_src, t1_src],
            shape,
            placement,
            &decision,
            Some(session.into_reader_factory(shape)),
            Some(&SyntheticThpSystem),
        )
        .expect("wiring Spark Engram tables through reader factory must succeed");
        assert_live();

        // Dropping the wired EngramTables retires post-RACT Engram reconciliation owners cleanly.
        drop(wired_tables);
        let after = crate::shared::memory_report::reconcile::snapshot_remote_arenas_for_test();
        assert!(!after.contains_key(&0));
        assert!(!after.contains_key(&1));
        drop(s0);
        drop(s1);
    }

    /// RFC #570 PR 1b named test #3 (Review `#1714 (2)`):
    /// 1. `SparkPrepopulated` attach-path failure (`attach_engram_serving`) when rank 1
    ///    refuses `RemoteArenaStart(Engram, SparkNestPush)` triggers the discard rollback guard
    ///    sending `RemoteArenaRelease { owner: Engram, discard_prepopulated: true }` across ALL
    ///    ranks -> rank 0's `prepopulated_engram` THP arena is completely unmapped (`0` bytes
    ///    retained!) and returns `SparkEngramAttachOutcome::DeclinedAndReleased`.
    /// 2. Non-recoverable wire error (wrong `worker_session_id`) returns `Fatal`, never
    ///    `DeclinedAndReleased`.
    #[test]
    fn sparknest_attach_refusal_discard_prepopulated_unmaps_all_ranks() {
        use cuteafd_ffi::thp_arena::unregistered_thp_bytes;

        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let col_rows = 1200u64;
        let layer_cols = [col_rows, col_rows];
        let col_map = EngramColumnMap::from_layer_columns(
            &[&layer_cols[..], &layer_cols[..]],
            ENGRAM_FP8_ROW_BYTES,
            2,
        )
        .unwrap();
        let rank_bytes = col_map.per_rank_arena_bytes();
        let thp_before = unregistered_thp_bytes();

        let fabric = MockControlFabric::new();
        let prepop0 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            rank_bytes,
            &SyntheticThpSystem,
        )
        .unwrap();
        // Rank 0 holds its pushed THP arena; rank 1 lacks a prepopulated arena so RemoteArena
        // control Phase 1 (`RemoteArenaStart`) refuses rank 1 and aborts rank 0 (which restores
        // prepop0 until the discard guard runs!).
        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            7300,
            fabric.responder_driver(0, false),
            Some(prepop0),
        )));
        let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            7301,
            fabric.responder_driver(1, false),
            None,
        )));
        assert!(s0.host.has_prepopulated_engram());
        assert_eq!(unregistered_thp_bytes(), thp_before + rank_bytes as u64);

        let initiator = fabric.initiator_driver();
        let peers = [
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 7300,
            },
            SparkControlPeer {
                rank: 1,
                addr: s1.addr,
                worker_session_id: 7301,
            },
        ];

        let outcome = SparkEngramServingSession::attach_with_driver_outcome(
            Arc::clone(&initiator),
            Arc::clone(&initiator),
            None,
            &peers,
            CompletedEngramAdmission::SparkPrepopulated {
                column_map: col_map.clone(),
            },
            Duration::from_secs(5),
        );
        match outcome {
            SparkEngramAttachOutcome::DeclinedAndReleased { reason } => {
                assert!(
                    reason.contains("attaching prepopulated ENGRAM_SERVING arenas failed"),
                    "{reason}"
                );
            }
            SparkEngramAttachOutcome::Attached(_) => {
                panic!("expected DeclinedAndReleased when rank 1 refuses RemoteArenaStart(SparkNestPush)")
            }
            SparkEngramAttachOutcome::Inactive => panic!("unexpected Inactive"),
            SparkEngramAttachOutcome::Fatal(err) => {
                panic!("expected DeclinedAndReleased after clean discard release, got Fatal: {err:#}")
            }
        }

        // Rank 0's prepopulated THP arena MUST be completely unmapped (NOT recycled to prepopulated_engram!).
        assert!(!s0.host.has_committed_engram());
        assert!(
            !s0.host.has_prepopulated_engram(),
            "SparkPrepopulated rollback guard must send discard_prepopulated=true and unmap rank 0"
        );
        assert!(!s1.host.has_committed_engram());
        assert!(!s1.host.has_prepopulated_engram());
        fabric.settle(|f| f.live_remote_mr_count() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        fabric.settle(|f| f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
        assert_eq!(
            unregistered_thp_bytes(),
            thp_before,
            "full prepopulated THP arena must be unmapped after SparkPrepopulated attach rollback"
        );

        // Non-recoverable mismatch (wrong worker_session_id on release) MUST return Fatal.
        let bad_peers = [
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 7300,
            },
            SparkControlPeer {
                rank: 1,
                addr: s1.addr,
                worker_session_id: 9999, // wrong session ID -> release fails -> Fatal!
            },
        ];
        let fatal_outcome = SparkEngramServingSession::attach_with_driver_outcome_with_rollback_timeout(
            Arc::clone(&initiator),
            Arc::clone(&initiator),
            None,
            &bad_peers,
            CompletedEngramAdmission::SparkPrepopulated { column_map: col_map },
            Duration::from_secs(5),
            Duration::from_millis(200),
        );
        assert!(
            matches!(fatal_outcome, SparkEngramAttachOutcome::Fatal(_)),
            "failed session-id release must return Fatal, never DeclinedAndReleased"
        );

        drop(s0);
        drop(s1);
    }

    /// RFC #570 PR 1b named test #6: 1,024-row `spot_check_spark_engram` byte mismatch under
    /// `ENGRAM_PLACEMENT=auto` ALWAYS fails startup closed (`Err`, never falls back to local!).
    #[test]
    fn auto_spot_check_mismatch_fails_startup_closed() {
        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let tmp = tempfile::tempdir().unwrap();
        let col_rows = 1200u64;
        let layer_cols = [col_rows, col_rows];
        let total_rows = col_rows * 2;
        let col_map = EngramColumnMap::from_layer_columns(
            &[&layer_cols[..], &layer_cols[..]],
            ENGRAM_FP8_ROW_BYTES,
            2,
        )
        .unwrap();
        let rank_bytes = col_map.per_rank_arena_bytes();
        let shape = EngramStagingShape::new(64, 1, 1).unwrap();
        let auto_spark_decision = EngramPlacementDecision {
            requested: EngramPlacementMode::Auto,
            resolved: ResolvedEngramPlacement::Spark,
            reason: "test ENGRAM_PLACEMENT=auto candidate committed".into(),
        };

        let fabric = MockControlFabric::new();
        let t0_src = make_fp8_table(tmp.path(), "spot_l0", total_rows, 0x11);
        let t1_src = make_fp8_table(tmp.path(), "spot_l1", total_rows, 0x55);
        let mut prepop = [
            ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Engram.tag(),
                rank_bytes,
                &SyntheticThpSystem,
            )
            .unwrap(),
            ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Engram.tag(),
                rank_bytes,
                &SyntheticThpSystem,
            )
            .unwrap(),
        ];
        let refs = [&t0_src, &t1_src];
        for col in col_map.all_columns() {
            let base = col.remote_base_offset as usize;
            let len = col.byte_len as usize;
            refs[col.layer]
                .pack_row_range(
                    col.row_start,
                    col.row_count as usize,
                    &mut prepop[col.rank].as_mut_slice()[base..base + len],
                    false,
                )
                .unwrap();
        }
        // Corrupt a single byte in rank 1's first checked row!
        prepop[1].as_mut_slice()[0] ^= 0xFF;

        let [p0, p1] = prepop;
        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            7400,
            fabric.responder_driver(0, false),
            Some(p0),
        )));
        let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            7401,
            fabric.responder_driver(1, false),
            Some(p1),
        )));
        let initiator = fabric.initiator_driver();
        let peers = [
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 7400,
            },
            SparkControlPeer {
                rank: 1,
                addr: s1.addr,
                worker_session_id: 7401,
            },
        ];

        let SparkEngramAttachOutcome::Attached(session) =
            SparkEngramServingSession::attach_with_driver_outcome(
                Arc::clone(&initiator),
                Arc::clone(&initiator),
                None,
                &peers,
                CompletedEngramAdmission::SparkPrepopulated { column_map: col_map },
                Duration::from_secs(5),
            )
        else {
            panic!("attach must succeed before spot-check runs");
        };

        let t0 = make_fp8_table(tmp.path(), "spot_l0", total_rows, 0x11);
        let t1 = make_fp8_table(tmp.path(), "spot_l1", total_rows, 0x55);
        let err = configure_engram_tables_with_placement(
            [t0, t1],
            shape,
            MappedPlacement::default(),
            &auto_spark_decision,
            Some(session.into_reader_factory(shape)),
            Some(&SyntheticThpSystem),
        )
        .err()
        .expect("1,024-row spot-check mismatch under ENGRAM_PLACEMENT=auto MUST fail closed");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("spot-check") || msg.contains("mismatch"),
            "unexpected spot-check failure message: {msg}"
        );

        drop(s0);
        drop(s1);
    }

    /// RFC #570 PR 1b named test #7a: failed/incomplete `RemoteArenaReleaseAck` (rank 1 hangs
    /// on `RemoteArenaRelease` past the rollback deadline) MUST return
    /// `SparkEngramAttachOutcome::Fatal`, NEVER `DeclinedAndReleased`, so `ENGRAM_PLACEMENT=auto`
    /// fails startup closed!
    #[test]
    fn auto_incomplete_release_returns_fatal_never_declined() {
        use cuteafd_transport::remote_arena::{
            read_len_frame, write_len_frame, RemoteArenaControlRequest, RemoteArenaControlResponse,
            REMOTE_ARENA_CONTROL_MAGIC,
        };
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};

        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let col_rows = 1200u64;
        let layer_cols = [col_rows, col_rows];
        let col_map = EngramColumnMap::from_layer_columns(
            &[&layer_cols[..], &layer_cols[..]],
            ENGRAM_FP8_ROW_BYTES,
            2,
        )
        .unwrap();
        let rank_bytes = col_map.per_rank_arena_bytes();

        let fabric = MockControlFabric::new();
        let prepop0 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            rank_bytes,
            &SyntheticThpSystem,
        )
        .unwrap();
        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            7500,
            fabric.responder_driver(0, false),
            Some(prepop0),
        )));

        // Rank 1 refuses Start cleanly, then hangs silently on RemoteArenaRelease!
        let fault_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let fault_addr = fault_listener.local_addr().unwrap();
        let stop_fault = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop_fault);
        let fault_thread = std::thread::spawn(move || {
            // Connection 1: refuse RemoteArenaStart
            if let Ok((mut s, _)) = fault_listener.accept() {
                let mut magic = [0u8; 4];
                if s.read_exact(&mut magic).is_ok() && magic == REMOTE_ARENA_CONTROL_MAGIC {
                    let _ = read_len_frame::<RemoteArenaControlRequest>(&mut s);
                    let _ = write_len_frame(
                        &mut s,
                        &RemoteArenaControlResponse::Refused {
                            worker_session_id: 7501,
                            rank: 1,
                            owner: RemoteArenaOwner::Engram,
                            reason: cuteafd_core::remote_arena::RemoteArenaRefusal::RegistrationFailed {
                                detail: "simulated rank 1 RemoteArenaStart refusal".into(),
                            },
                        },
                    );
                }
            }
            // Connection 2: accept RemoteArenaRelease and refuse to reply (simulating incomplete release).
            if let Ok((mut s, _)) = fault_listener.accept() {
                let mut magic = [0u8; 4];
                let _ = s.read_exact(&mut magic);
                let _ = read_len_frame::<RemoteArenaControlRequest>(&mut s);
                while !stop_flag.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        });

        let initiator = fabric.initiator_driver();
        let peers = [
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 7500,
            },
            SparkControlPeer {
                rank: 1,
                addr: fault_addr,
                worker_session_id: 7501,
            },
        ];

        let outcome = SparkEngramServingSession::attach_with_driver_outcome_with_rollback_timeout(
            Arc::clone(&initiator),
            Arc::clone(&initiator),
            None,
            &peers,
            CompletedEngramAdmission::SparkPrepopulated { column_map: col_map },
            Duration::from_secs(5),
            Duration::from_millis(150),
        );
        stop_fault.store(true, Ordering::Release);
        let _ = fault_thread.join();

        match outcome {
            SparkEngramAttachOutcome::Fatal(err) => {
                let msg = format!("{err:#}");
                assert!(
                    msg.contains("incomplete discard_prepopulated release"),
                    "expected incomplete release Fatal error, got: {msg}"
                );
            }
            SparkEngramAttachOutcome::DeclinedAndReleased { reason } => {
                panic!("incomplete release MUST NEVER return DeclinedAndReleased: {reason}")
            }
            SparkEngramAttachOutcome::Attached(_) | SparkEngramAttachOutcome::Inactive => {
                panic!("expected Fatal on incomplete release")
            }
        }
        // Even though rank 1 timed out, healthy rank 0 STILL discarded its prepopulated arena!
        assert!(!s0.host.has_prepopulated_engram());
        drop(s0);
    }

    /// Review #1729 Important #2: coordinator-local RDMA setup failure
    /// (`resolve_coordinator_rdma_selection` / `NativeArenaContext::open`) MUST issue
    /// `RemoteArenaRelease { owner: Engram, discard_prepopulated: true }` across all Spark ranks
    /// AND return `SparkEngramAttachOutcome::Fatal` (NEVER `DeclinedAndReleased`) so
    /// `ENGRAM_PLACEMENT=auto` never silently falls back on a coordinator-local RDMA failure.
    #[test]
    fn coordinator_local_rdma_setup_failure_discards_prepopulated_and_returns_fatal() {
        use cuteafd_ffi::thp_arena::unregistered_thp_bytes;

        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let col_rows = 1200u64;
        let layer_cols = [col_rows, col_rows];
        let col_map = EngramColumnMap::from_layer_columns(
            &[&layer_cols[..], &layer_cols[..]],
            ENGRAM_FP8_ROW_BYTES,
            2,
        )
        .unwrap();
        let rank_bytes = col_map.per_rank_arena_bytes();
        let thp_before = unregistered_thp_bytes();

        let fabric = MockControlFabric::new();
        let prepop0 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            rank_bytes,
            &SyntheticThpSystem,
        )
        .unwrap();
        let prepop1 = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            rank_bytes,
            &SyntheticThpSystem,
        )
        .unwrap();
        assert_eq!(unregistered_thp_bytes(), thp_before + 2 * rank_bytes as u64);

        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            7900,
            fabric.responder_driver(0, false),
            Some(prepop0),
        )));
        let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            7901,
            fabric.responder_driver(1, false),
            Some(prepop1),
        )));
        assert!(s0.host.has_prepopulated_engram());
        assert!(s1.host.has_prepopulated_engram());

        let peers = [
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 7900,
            },
            SparkControlPeer {
                rank: 1,
                addr: s1.addr,
                worker_session_id: 7901,
            },
        ];

        let outcome = SparkEngramServingSession::<
            cuteafd_transport::remote_arena::control::test_fabric::MockFabricBackend,
        >::attach_with_rdma_setup(
            &peers,
            CompletedEngramAdmission::SparkPrepopulated {
                column_map: col_map,
            },
            || -> Result<(
                Arc<cuteafd_transport::remote_arena::control::test_fabric::MockInitiatorDriver>,
                Arc<cuteafd_transport::remote_arena::control::test_fabric::MockInitiatorDriver>,
                Option<Arc<NativeArenaContext>>,
            )> {
                anyhow::bail!("simulated coordinator RoCEv2 RDMA context open failure")
            },
            Duration::from_secs(5),
            POST_COMMIT_RELEASE_DEADLINE,
        );
        match outcome {
            SparkEngramAttachOutcome::Fatal(err) => {
                let msg = format!("{err:#}");
                assert!(
                    msg.contains("simulated coordinator RoCEv2 RDMA context open failure"),
                    "expected coordinator RDMA error in Fatal outcome, got: {msg}"
                );
            }
            SparkEngramAttachOutcome::DeclinedAndReleased { reason } => {
                panic!(
                    "coordinator-local RDMA setup failure MUST NEVER return DeclinedAndReleased: {reason}"
                )
            }
            SparkEngramAttachOutcome::Attached(_) | SparkEngramAttachOutcome::Inactive => {
                panic!("expected Fatal on coordinator-local RDMA setup failure")
            }
        }

        assert!(
            !s0.host.has_prepopulated_engram(),
            "rank 0 prepopulated THP arena must be discarded on coordinator RDMA setup failure"
        );
        assert!(
            !s1.host.has_prepopulated_engram(),
            "rank 1 prepopulated THP arena must be discarded on coordinator RDMA setup failure"
        );
        assert_eq!(
            unregistered_thp_bytes(),
            thp_before,
            "all prepopulated THP bytes must be unmapped before returning Fatal"
        );
        drop(s0);
        drop(s1);
    }

    #[test]
    fn tracked_spark_engram_reader_forwards_fail_and_drain_idempotently() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct CountingReader {
            cache: Arc<cuteafd_loader_io::formats::mapped_table::row_cache::RowCache>,
            drains: Arc<AtomicUsize>,
            last_reason: Arc<Mutex<Option<String>>>,
        }
        impl SparkEngramReader for CountingReader {
            fn start_read(
                &self,
                _: &[u64],
                _: &[u32],
                _: Option<cuteafd_loader_io::formats::mapped_table::row_cache::DmaHold>,
                _: &[u64],
                _: cuteafd_loader_io::formats::mapped_table::ReadPriority,
            ) -> Result<Box<dyn cuteafd_loader_placement::SparkEngramRead>> {
                anyhow::bail!("unused in drain forwarding test")
            }
            fn is_active(&self) -> bool {
                self.drains.load(Ordering::Acquire) == 0
            }
            fn scratch_bytes_per_lane(&self) -> usize {
                0
            }
            fn cache(&self) -> &Arc<cuteafd_loader_io::formats::mapped_table::row_cache::RowCache> {
                &self.cache
            }
            fn fail_and_drain(&self, reason: &str) {
                if self.drains.fetch_add(1, Ordering::AcqRel) == 0 {
                    *self.last_reason.lock().unwrap() = Some(reason.to_owned());
                }
            }
        }

        let stats = Arc::new(cuteafd_loader_io::formats::mapped_table::TableStats::default());
        let cache = cuteafd_loader_io::formats::mapped_table::row_cache::RowCache::new(
            264,
            [16, 16],
            stats,
        )
        .unwrap();
        let drains = Arc::new(AtomicUsize::new(0));
        let last_reason = Arc::new(Mutex::new(None));
        let guard = Arc::new(
            crate::shared::memory_report::reconcile::record_spark_remote_arena(
                RemoteArenaOwner::Engram,
                &[],
            ),
        );
        let tracked: Arc<dyn SparkEngramReader> = Arc::new(TrackedSparkEngramReader {
            inner: Arc::new(CountingReader {
                cache,
                drains: Arc::clone(&drains),
                last_reason: Arc::clone(&last_reason),
            }),
            _telemetry: guard,
        });
        assert!(tracked.is_active());
        tracked.fail_and_drain("scheduler stopped: Spark rank 3 disconnected");
        assert!(!tracked.is_active());
        assert_eq!(drains.load(Ordering::Acquire), 1);
        assert_eq!(
            last_reason.lock().unwrap().as_deref(),
            Some("scheduler stopped: Spark rank 3 disconnected")
        );
    }

    #[test]
    fn reply_ref_startup_read_fills_rank_major_slices_and_fails_closed() {
        use cuteafd_transport::remote_arena::control::test_fabric::{
            synthetic_reply_ref_table, HeapReplyRefLanding,
        };
        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let world = 2;
        let spawn = |fabric: &Arc<MockControlFabric>, base_sid: u64| {
            let mut servers = Vec::new();
            let mut peers = Vec::new();
            let mut tables = Vec::new();
            let mut predicted = Vec::new();
            for rank in 0..world {
                let (arena, digest) = synthetic_reply_ref_table(rank, world, 1);
                tables.push(arena.as_slice().to_vec());
                predicted.push(TableDigest {
                    table_sha256: "00".repeat(32),
                    ..digest.clone()
                });
                let sid = base_sid + rank as u64;
                let host = SparkRemoteArenaHost::new(rank, sid, fabric.responder_driver(rank, false), None)
                    .with_reply_ref(arena, digest)
                    .unwrap();
                let server = LoopbackSparkControlServer::spawn(Arc::new(host));
                peers.push(SparkControlPeer {
                    rank,
                    addr: server.addr,
                    worker_session_id: sid,
                });
                servers.push(server);
            }
            (servers, peers, tables, predicted)
        };

        // Happy path: rank r's table lands at r * slice_bytes and every Spark arena is released.
        let fabric = MockControlFabric::new();
        let (servers, peers, tables, predicted) = spawn(&fabric, 7700);
        let slice_bytes = tables[0].len();
        let mut landing = HeapReplyRefLanding::new(world, slice_bytes, fabric.initiator_driver());
        let digests = read_reply_ref_tables_with(
            fabric.initiator_driver(),
            &peers,
            &mut landing,
            &predicted,
            Duration::from_secs(30),
        )
        .unwrap();
        assert_eq!(digests.len(), world);
        for rank in 0..world {
            assert_eq!(digests[rank].rank, rank);
            // SAFETY: the read returned, so no READ is outstanding.
            assert!(unsafe { landing.slice(rank) } == tables[rank].as_slice());
        }
        fabric.settle(|f| f.live_remote_mr_count() == 0 && f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert!(servers.iter().all(|s| s.host.reply_ref_retained_bytes() == 0));

        // A source mismatch against the coordinator prediction is fatal and still releases.
        let fabric = MockControlFabric::new();
        let (servers, peers, _tables, mut predicted) = spawn(&fabric, 7800);
        predicted[0].source_revision = "f".repeat(40);
        let mut landing = HeapReplyRefLanding::new(world, slice_bytes, fabric.initiator_driver());
        let err = read_reply_ref_tables_with(
            fabric.initiator_driver(),
            &peers,
            &mut landing,
            &predicted,
            Duration::from_secs(30),
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("source_revision"), "{err:#}");
        fabric.settle(|f| f.live_remote_mr_count() == 0 && f.live_responder_qp_sets() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert!(servers.iter().all(|s| s.host.reply_ref_retained_bytes() == 0));
    }
}
