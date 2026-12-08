//! Coordinator-side live RemoteArena RDMA session helpers for Spark KV prefix arenas and
//! V4.1 Remote Engram serving (RFC #425 R2 §§ 3, 4a, 4b, 4c, 5).
//!
//! Centralizes:
//! - Coordinator RoCEv2 RDMA route selection (`resolve_coordinator_rdma_selection`),
//! - Sealed Spark `worker_session_id` lookup (`collect_peer_control_peers`),
//! - Fail-closed per-GPU GPUDirect dma-buf landing verification (`verify_gpu_landing_probes`), and
//! - [`SparkEngramServingSession`]: attaching either a SparkNest-pushed `ENGRAM_SERVING` arena or
//!   a `CoordinatorRdmaWrite` `ENGRAM_FILL` -> `fill_spark_engram` -> `EngramFillComplete` ->
//!   `ENGRAM_SERVING` transition, running the mandatory 1,024-row per-column spot-check +
//!   `drop_cached`, and building the [`cuteafd_loader::SparkEngramReaderFactory`] passed into
//!   `EngramPipeline::new_admitted_with_placement`.

use crate::shared::memory::device::Device;
use crate::shared::memory::push_engram::{
    execute_engram_fill, EngramFillCoordinatorPlan, EngramFillExecutionReport,
};
use crate::shared::placement::CompletedEngramAdmission;
use anyhow::{ensure, Context, Result};
use cuteafd_core::remote_arena::{
    EngramColumnMap, RemoteArenaOwner, ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN,
};
use cuteafd_core::ENGRAM_LAYERS;
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader::{
    EngramStagingShape, EngramTable, OfficialV41Catalog, SparkEngramReader,
    SparkEngramReaderFactory,
};
use cuteafd_transport::fabric::{self, RdmaSelection};
use cuteafd_transport::remote_arena::{
    spot_check_spark_engram, ArenaRegistrar, EngineConfig, NativeArenaContext,
    NativeArenaRegistrar, NativeRemoteArenaBackend, NativeRemoteArenaInitiatorDriver,
    RegisteredHostBuffer, RegisteredRowCacheMr, RegisteredScratchPool, RemoteArenaBackend,
    RemoteArenaClusterClient, RemoteArenaEngine, RemoteArenaInitiatorDriver,
    RemoteEngramLayerReader, SparkControlPeer, SparkRankFillTarget, SparkRankServingTarget,
    DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT, POST_COMMIT_RELEASE_DEADLINE,
};
use cuteafd_transport::GpuLandingProbe;
use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Staging buffer target for coordinator `RDMA_WRITE` Engram fill chunks (8 MiB, rounded to rows).
const ENGRAM_FILL_STAGING_TARGET_BYTES: usize = 8 * 1024 * 1024;
/// Default timeout for runtime Spark Engram RDMA READ completions.
const ENGRAM_RUNTIME_READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Small GPUDirect dma-buf loopback probe size (4 MiB, 4 iterations) for fail-closed GPU gating.
const LANDING_PROBE_BYTES: usize = 4 << 20;
const LANDING_PROBE_ITERS: u32 = 4;

/// Resolves the coordinator's active RoCEv2 RDMA selection reaching EVERY peer in `peers`,
/// failing closed if any peer's kernel route lacks a matching active RoCEv2 port/GID or if peers
/// route through different `(device, port, gid_index)` endpoints.
fn resolve_coordinator_rdma_selection_with<F>(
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
pub(crate) fn resolve_coordinator_rdma_selection(peers: &[SocketAddr]) -> Result<RdmaSelection> {
    let report = fabric::discover().context("discovering coordinator RDMA fabric for RemoteArena")?;
    resolve_coordinator_rdma_selection_with(peers, |peer| {
        fabric::select_rdma_route(&report.ports, peer)
    })
}

/// Collects authenticated [`SparkControlPeer`] records for every Spark peer in rank order from the
/// active `worker_selection` peer seal table, failing closed if any rank lacks a sealed session ID.
pub(crate) fn collect_peer_control_peers(peers: &[SocketAddr]) -> Result<Vec<SparkControlPeer>> {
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
pub(crate) fn verify_gpu_landing_probes(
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

/// Live coordinator-side Remote Engram serving session holding connected `engram-decode` and
/// `engram-prefill` QP sets + `REMOTE_READ`-only `serving_rkey`s for every Spark rank.
pub(crate) struct SparkEngramServingSession<B: RemoteArenaBackend + 'static = NativeRemoteArenaBackend>
{
    column_map: Arc<EngramColumnMap>,
    registrar: Arc<dyn ArenaRegistrar>,
    native_ctx: Option<Arc<NativeArenaContext>>,
    serving_rkeys: Vec<u32>,
    decode_engines: Vec<Arc<Mutex<RemoteArenaEngine<B>>>>,
    prefill_engines: Vec<Arc<Mutex<RemoteArenaEngine<B>>>>,
    wait_timeout: Duration,
    telemetry_guard: Arc<crate::shared::memory_report::reconcile::RemoteArenaTelemetryGuard>,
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
        hold: Option<cuteafd_loader::formats::mapped_table::row_cache::DmaHold>,
        uncached_rows: &[u64],
        priority: cuteafd_loader::formats::mapped_table::ReadPriority,
    ) -> Result<Box<dyn cuteafd_loader::SparkEngramRead>> {
        self.inner
            .start_read(cached_rows, cached_slots, hold, uncached_rows, priority)
    }

    fn is_active(&self) -> bool {
        self.inner.is_active()
    }

    fn scratch_bytes_per_lane(&self) -> usize {
        self.inner.scratch_bytes_per_lane()
    }

    fn cache(&self) -> &Arc<cuteafd_loader::formats::mapped_table::row_cache::RowCache> {
        self.inner.cache()
    }
}

impl SparkEngramServingSession<NativeRemoteArenaBackend> {
    /// Production V4.1 attachment executed immediately after Spark worker admission completes.
    ///
    /// - On [`CompletedEngramAdmission::SparkNestPushed`]: connects directly as `REMOTE_READ`-only
    ///   `ENGRAM_SERVING` (`engram-decode` + `engram-prefill`, zero fill MR).
    /// - On [`CompletedEngramAdmission::CoordinatorRdmaWrite`]: attaches `ENGRAM_FILL`, runs
    ///   `execute_engram_fill` (`fill_spark_engram`), destroys fill QPs, executes
    ///   `EngramFillComplete` -> fresh `REMOTE_READ`-only `ENGRAM_SERVING` (`engram-decode` +
    ///   `engram-prefill`).
    pub(crate) fn attach_native(
        library: Arc<NativeLibrary>,
        peers: &[SocketAddr],
        catalog: &OfficialV41Catalog,
        completed: CompletedEngramAdmission,
        timeout: Duration,
    ) -> Result<Option<Self>> {
        if matches!(completed, CompletedEngramAdmission::Inactive) {
            return Ok(None);
        }
        let selection = resolve_coordinator_rdma_selection(peers)?;
        let control_peers = collect_peer_control_peers(peers)?;
        let ctx = NativeArenaContext::open(library, selection)
            .context("opening coordinator RemoteArena RDMA context for Remote Engram")?;
        let driver = Arc::new(NativeRemoteArenaInitiatorDriver::new(Arc::clone(&ctx)));
        let registrar = Arc::new(NativeArenaRegistrar::from_context(Arc::clone(&ctx)));
        let tables_provider = || -> Result<[EngramTable; 2]> {
            // SAFETY: checkpoint files remain immutable for the duration of fill.
            Ok([
                unsafe { catalog.map_engram(ENGRAM_LAYERS[0] as usize)? },
                unsafe { catalog.map_engram(ENGRAM_LAYERS[1] as usize)? },
            ])
        };
        let session = Self::attach_with_driver(
            driver,
            registrar,
            Some(ctx),
            &control_peers,
            completed,
            tables_provider,
            timeout,
        )?;
        Ok(Some(session))
    }
}

impl<B: RemoteArenaBackend + 'static> SparkEngramServingSession<B> {
    /// Generic attachment shared by production `NativeRemoteArenaInitiatorDriver` and fast
    /// loopback CPU tests over `MockControlFabric`.
    pub(crate) fn attach_with_driver<D, R>(
        driver: Arc<D>,
        registrar: Arc<R>,
        native_ctx: Option<Arc<NativeArenaContext>>,
        control_peers: &[SparkControlPeer],
        completed: CompletedEngramAdmission,
        open_fill_tables: impl FnOnce() -> Result<[EngramTable; 2]>,
        timeout: Duration,
    ) -> Result<Self>
    where
        D: RemoteArenaInitiatorDriver<Backend = B> + 'static,
        R: ArenaRegistrar + 'static,
    {
        let client = RemoteArenaClusterClient::new(driver).with_timeout(timeout);
        let (column_map, serving_ranks) = match completed {
            CompletedEngramAdmission::Inactive => {
                anyhow::bail!("attach_with_driver invoked on Inactive Engram admission")
            }
            CompletedEngramAdmission::SparkNestPushed { column_map } => {
                let per_rank_bytes = usize::try_from(column_map.per_rank_arena_bytes())
                    .context("Remote Engram per-rank arena size overflows usize")?;
                let serving = client
                    .attach_engram_serving_pushed(
                        control_peers,
                        per_rank_bytes,
                        EngineConfig::default(),
                    )
                    .context("attaching SparkNest-pushed ENGRAM_SERVING arenas")?;
                tracing::info!(
                    ranks = serving.len(),
                    per_rank_bytes,
                    "attached SparkNest-pushed REMOTE_READ-only ENGRAM_SERVING arenas"
                );
                (column_map, serving)
            }
            CompletedEngramAdmission::CoordinatorRdmaWrite { plan } => {
                let (column_map, serving) = Self::run_coordinator_rdma_fill(
                    &client,
                    Arc::clone(&registrar),
                    control_peers,
                    &plan,
                    open_fill_tables,
                    timeout,
                )?;
                (column_map, serving)
            }
        };

        let committed_ranks: Vec<(u32, u64, u64)> = serving_ranks
            .iter()
            .map(|r| -> Result<(u32, u64, u64)> {
                Ok((
                    u32::try_from(r.rank).context("Spark rank exceeds u32")?,
                    r.arena_bytes,
                    r.registration_bytes,
                ))
            })
            .collect::<Result<_>>()?;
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

        Ok(Self {
            column_map: Arc::new(column_map),
            registrar: registrar as Arc<dyn ArenaRegistrar>,
            native_ctx,
            serving_rkeys,
            decode_engines,
            prefill_engines,
            wait_timeout: ENGRAM_RUNTIME_READ_TIMEOUT,
            telemetry_guard,
        })
    }

    fn run_coordinator_rdma_fill<D, R>(
        client: &RemoteArenaClusterClient<D>,
        registrar: Arc<R>,
        control_peers: &[SparkControlPeer],
        engram_plan: &EngramFillCoordinatorPlan,
        open_fill_tables: impl FnOnce() -> Result<[EngramTable; 2]>,
        timeout: Duration,
    ) -> Result<(
        EngramColumnMap,
        Vec<cuteafd_transport::remote_arena::AttachedEngramServingRank<B>>,
    )>
    where
        D: RemoteArenaInitiatorDriver<Backend = B> + 'static,
        R: ArenaRegistrar + 'static,
    {
        /// Safety-net rollback guard declared BEFORE `fill_ranks` and `staging` so LIFO drop order
        /// destroys every local initiator fill QP set and staging MR FIRST. Both normal error
        /// paths and panic unwinding run a bounded [`POST_COMMIT_RELEASE_DEADLINE`] (5 s) rollback
        /// so committed Spark `ENGRAM_FILL` arenas never leak permanently; `Drop` wraps rollback
        /// inside `catch_unwind` so a panic during teardown can never double-panic/abort.
        struct EngramFillRollbackGuard<'a, D: RemoteArenaInitiatorDriver> {
            client: &'a RemoteArenaClusterClient<D>,
            peers: &'a [SparkControlPeer],
            rollback_timeout: Duration,
            armed: bool,
        }

        impl<D: RemoteArenaInitiatorDriver> EngramFillRollbackGuard<'_, D> {
            fn rollback_now(&mut self, reason: &str) {
                if !self.armed {
                    return;
                }
                self.armed = false;
                if let Err(err) = self.client.release_owner_with_deadline(
                    self.peers,
                    RemoteArenaOwner::Engram,
                    reason,
                    self.rollback_timeout,
                ) {
                    tracing::error!(
                        owner = ?RemoteArenaOwner::Engram,
                        %err,
                        timeout_ms = self.rollback_timeout.as_millis() as u64,
                        "Spark ENGRAM_FILL rollback release incomplete; arenas may stay committed"
                    );
                }
            }
        }

        impl<D: RemoteArenaInitiatorDriver> Drop for EngramFillRollbackGuard<'_, D> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                let reason = if std::thread::panicking() {
                    "coordinator ENGRAM_FILL panicked before ENGRAM_SERVING commit"
                } else {
                    "coordinator ENGRAM_FILL guard dropped before ENGRAM_SERVING commit"
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.rollback_now(reason);
                }))
                .is_err()
                {
                    tracing::error!(
                        owner = ?RemoteArenaOwner::Engram,
                        "panic suppressed while releasing Spark ENGRAM_FILL arenas during drop/unwind"
                    );
                }
            }
        }

        let column_map = engram_plan.column_map.clone();
        let per_rank_bytes = usize::try_from(column_map.per_rank_arena_bytes())
            .context("Remote Engram per-rank arena size overflows usize")?;
        let mut rollback_guard = EngramFillRollbackGuard {
            client,
            peers: control_peers,
            rollback_timeout: POST_COMMIT_RELEASE_DEADLINE,
            armed: false,
        };
        let fill_ranks = client
            .attach_engram_fill(control_peers, per_rank_bytes, EngineConfig::default())
            .context("attaching temporary Spark ENGRAM_FILL arenas for coordinator RDMA_WRITE")?;
        // Arm immediately once `ENGRAM_FILL` is committed on Sparks.
        rollback_guard.armed = true;

        let transition = (|| -> Result<
            Vec<cuteafd_transport::remote_arena::AttachedEngramServingRank<B>>,
        > {
            let mut fill_ranks = fill_ranks;
            let fill_mr_generations: Vec<u64> =
                fill_ranks.iter().map(|r| r.mr_generation).collect();

            let row_bytes = column_map.row_bytes();
            let staging_rows = (ENGRAM_FILL_STAGING_TARGET_BYTES / row_bytes).max(1);
            let mut staging = RegisteredHostBuffer::allocate_and_register(
                staging_rows * row_bytes,
                registrar,
            )
            .context("allocating registered staging buffer for coordinator Engram RDMA fill")?;

            let tables = open_fill_tables()?;
            let table_refs = [&tables[0], &tables[1]];
            {
                let mut rdma_targets: Vec<SparkRankFillTarget<'_, B>> = fill_ranks
                    .iter_mut()
                    .map(|r| SparkRankFillTarget {
                        engine: &mut r.engine,
                        fill_rkey: r.fill_rkey,
                    })
                    .collect();
                let exec = execute_engram_fill::<B>(
                    engram_plan,
                    &cuteafd_loader::push_load::PushClient::default(),
                    |_kind, _prepare| {
                        anyhow::bail!(
                            "CoordinatorRdmaWrite Remote Engram fallback must not invoke SparkNest push"
                        )
                    },
                    &table_refs,
                    &mut rdma_targets,
                    Some(&mut staging),
                    timeout,
                )?;
                if let EngramFillExecutionReport::CoordinatorRdmaWrite { reason, report } = exec {
                    tracing::info!(
                        %reason,
                        total_bytes = report.total_bytes,
                        total_rows = report.total_rows,
                        per_rank_bytes = ?report.per_rank_bytes,
                        "Remote Engram filled via coordinator RDMA_WRITE fallback"
                    );
                }
            }
            // Release staging MR and destroy all initiator fill QP sets BEFORE sending
            // `EngramFillComplete` so Spark workers can safely deregister `ENGRAM_FILL`.
            drop(staging);
            drop(fill_ranks);
            drop(tables);

            client
                .finish_engram_fill_and_attach_serving(
                    control_peers,
                    per_rank_bytes,
                    &fill_mr_generations,
                    EngineConfig::default(),
                )
                .context("transitioning Spark Engram arenas from ENGRAM_FILL to ENGRAM_SERVING")
        })();

        match transition {
            Ok(serving) => {
                rollback_guard.armed = false;
                tracing::info!(
                    ranks = serving.len(),
                    per_rank_bytes,
                    "transitioned Spark Engram arenas from ENGRAM_FILL to REMOTE_READ-only ENGRAM_SERVING"
                );
                Ok((column_map, serving))
            }
            Err(err) => {
                // Local `staging`, `fill_ranks`, and `tables` have already been dropped inside the
                // inner closure; execute explicit deadline-bounded rollback on the error path
                // rather than doing blocking network I/O inside `Drop`.
                rollback_guard.rollback_now(
                    "coordinator ENGRAM_FILL aborted before ENGRAM_SERVING commit",
                );
                Err(err)
            }
        }
    }

    /// Returns the shared coordinator [`NativeArenaContext`] (if native) so `HostTier::build`
    /// can reuse the exact same PD/context when `HOST_CACHE_PLACEMENT=spark` is also active.
    pub(crate) fn shared_context(&self) -> Option<Arc<NativeArenaContext>> {
        self.native_ctx.clone()
    }

    /// Builds the [`SparkEngramReaderFactory`] consumed by
    /// `EngramPipeline::new_admitted_with_placement`.
    ///
    /// Runs the mandatory 1,024-row per-column byte-exact spot-check + `drop_cached` over the
    /// `REMOTE_READ`-only `ENGRAM_SERVING` MRs before attaching per-layer
    /// [`RemoteEngramLayerReader`]s backed by registered `RowCache` MRs and per-lane scratch pools.
    pub(crate) fn into_reader_factory(
        self,
        shape: EngramStagingShape,
    ) -> SparkEngramReaderFactory<'static> {
        let Self {
            column_map,
            registrar,
            native_ctx: _native_ctx,
            serving_rkeys,
            decode_engines,
            prefill_engines,
            wait_timeout,
            telemetry_guard,
        } = self;

        Box::new(move |tables: &[EngramTable; 2]| -> Result<[Arc<dyn SparkEngramReader>; 2]> {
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
                    &[&tables[0], &tables[1]],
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

            // Step 2: Register each layer's strict 2 MiB THP RowCache landing MR and allocate its
            // admitted per-lane Uncached scratch pool (`1 prefill + decode_lanes`).
            let scratch_lanes = 1 + usize::from(shape.decode_lanes());
            let scratch_slot_bytes = shape.uncached_scratch_per_layer_lane(row_bytes);
            let mut readers: Vec<Arc<dyn SparkEngramReader>> = Vec::with_capacity(2);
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
                    inner: reader as Arc<dyn SparkEngramReader>,
                    _telemetry: Arc::clone(&telemetry_guard),
                }));
            }
            let [r0, r1]: [Arc<dyn SparkEngramReader>; 2] = readers
                .try_into()
                .map_err(|_| anyhow::anyhow!("expected exactly 2 Engram layer readers"))?;
            Ok([r0, r1])
        })
    }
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
    use cuteafd_loader::configure_engram_tables_with_placement;
    use cuteafd_loader::formats::mapped_preload::MappedPlacement;
    use cuteafd_loader::formats::mapped_table::ReadPriority;
    use cuteafd_loader::push_load::builder::EngramFillRoute;
    use cuteafd_loader::{MappedTable, RowFormat};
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
    fn spark_engram_session_wires_sparknest_push_and_rdma_fill_through_pipeline_tables() {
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
                CompletedEngramAdmission::SparkNestPushed {
                    column_map: col_map.clone(),
                },
                || unreachable!("SparkNestPush must never open local fill tables"),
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
        }

        // --- Case 2: CoordinatorRdmaWrite -> ENGRAM_FILL -> fill_spark_engram -> EngramFillComplete -> byte-exact rows ---
        {
            let fabric = MockControlFabric::new();
            let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                0,
                6000,
                fabric.responder_driver(0, false),
                None,
            )));
            let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                1,
                6001,
                fabric.responder_driver(1, false),
                None,
            )));
            let initiator = fabric.initiator_driver();
            let peers = vec![
                SparkControlPeer {
                    rank: 0,
                    addr: s0.addr,
                    worker_session_id: 6000,
                },
                SparkControlPeer {
                    rank: 1,
                    addr: s1.addr,
                    worker_session_id: 6001,
                },
            ];
            let plan = EngramFillCoordinatorPlan {
                route: EngramFillRoute::CoordinatorRdmaWrite {
                    reason: "non-SparkNest test snapshot".into(),
                },
                column_map: col_map.clone(),
                push_plan: None,
            };

            let t0_ref = make_fp8_table(tmp.path(), "rdma_l0", total_rows, 0x41);
            let t1_ref = make_fp8_table(tmp.path(), "rdma_l1", total_rows, 0x85);
            let path_clone = tmp.path().to_path_buf();
            let session = SparkEngramServingSession::attach_with_driver(
                Arc::clone(&initiator),
                Arc::clone(&initiator),
                None,
                &peers,
                CompletedEngramAdmission::CoordinatorRdmaWrite { plan },
                move || {
                    Ok([
                        make_fp8_table(&path_clone, "rdma_l0", total_rows, 0x41),
                        make_fp8_table(&path_clone, "rdma_l1", total_rows, 0x85),
                    ])
                },
                Duration::from_secs(30),
            )
            .unwrap();
            // Fill MRs were registered, then deregistered, then replaced with ENGRAM_SERVING MRs!
            assert_eq!(fabric.responder_deregister_count(), 2);
            assert_eq!(fabric.live_remote_mr_count(), 2);

            let t0 = make_fp8_table(tmp.path(), "rdma_l0", total_rows, 0x41);
            let t1 = make_fp8_table(tmp.path(), "rdma_l1", total_rows, 0x85);
            let (configured, _) = configure_engram_tables_with_placement(
                [t0, t1],
                shape,
                MappedPlacement::default(),
                &decision,
                Some(session.into_reader_factory(shape)),
                Some(&SyntheticThpSystem),
            )
            .unwrap();
            let sample = [1u64, 77, 1199, 1201, 2398];
            let mut exp1 = vec![0u8; sample.len() * ENGRAM_FP8_ROW_BYTES];
            t1_ref.pack_rows(&sample, &mut exp1).unwrap();
            let mut read = configured[1]
                .spark_reader()
                .unwrap()
                .start_read(&[], &[], None, &sample, ReadPriority::Prefill)
                .unwrap();
            read.finish().unwrap();
            for (i, row) in exp1.chunks_exact(ENGRAM_FP8_ROW_BYTES).enumerate() {
                assert_eq!(read.uncached_row(i), row);
            }
            drop(t0_ref);
            drop(t1_ref);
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

    /// Review #1298 I13: any failure AFTER `attach_engram_fill` commits `ENGRAM_FILL` (such as
    /// `open_fill_tables` failing) MUST trigger the RAII rollback guard to send
    /// `RemoteArenaRelease(Engram)` to every Spark rank so zero pinned arenas leak and a retry
    /// succeeds cleanly.
    #[test]
    fn coordinator_rdma_fill_failure_after_attach_releases_committed_fill_arenas_with_zero_leaks() {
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

        let fabric = MockControlFabric::new();
        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            6100,
            fabric.responder_driver(0, false),
            None,
        )));
        let s1 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            6101,
            fabric.responder_driver(1, false),
            None,
        )));
        let initiator = fabric.initiator_driver();
        let peers = vec![
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 6100,
            },
            SparkControlPeer {
                rank: 1,
                addr: s1.addr,
                worker_session_id: 6101,
            },
        ];
        let make_plan = || EngramFillCoordinatorPlan {
            route: EngramFillRoute::CoordinatorRdmaWrite {
                reason: "rollback test".into(),
            },
            column_map: col_map.clone(),
            push_plan: None,
        };

        // Failure inside `open_fill_tables` occurs strictly AFTER `attach_engram_fill` committed!
        let err = SparkEngramServingSession::attach_with_driver(
            Arc::clone(&initiator),
            Arc::clone(&initiator),
            None,
            &peers,
            CompletedEngramAdmission::CoordinatorRdmaWrite { plan: make_plan() },
            || {
                assert!(s0.host.has_committed_engram());
                assert!(s1.host.has_committed_engram());
                anyhow::bail!("simulated open_fill_tables I/O failure")
            },
            Duration::from_secs(30),
        )
        .err()
        .expect("open_fill_tables failure must fail attach_with_driver");
        assert!(
            format!("{err:#}").contains("simulated open_fill_tables"),
            "{err:#}"
        );

        // Both Spark ranks MUST have released their committed ENGRAM_FILL arenas cleanly!
        assert!(
            !s0.host.has_committed_engram(),
            "rank 0 ENGRAM_FILL arena must be released on post-attach error"
        );
        assert!(
            !s1.host.has_committed_engram(),
            "rank 1 ENGRAM_FILL arena must be released on post-attach error"
        );
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(fabric.live_local_mr_count(), 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);

        // Retry after rollback MUST succeed cleanly!
        let path_clone = tmp.path().to_path_buf();
        let session = SparkEngramServingSession::attach_with_driver(
            Arc::clone(&initiator),
            Arc::clone(&initiator),
            None,
            &peers,
            CompletedEngramAdmission::CoordinatorRdmaWrite { plan: make_plan() },
            move || {
                Ok([
                    make_fp8_table(&path_clone, "retry_l0", total_rows, 0x33),
                    make_fp8_table(&path_clone, "retry_l1", total_rows, 0x77),
                ])
            },
            Duration::from_secs(30),
        )
        .expect("retry after ENGRAM_FILL rollback must succeed");
        assert!(s0.host.has_committed_engram());
        assert!(s1.host.has_committed_engram());
        drop(session);
        drop(s0);
        drop(s1);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(fabric.live_local_mr_count(), 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
    }

    /// `EngramFillRollbackGuard::drop` runs a bounded (`POST_COMMIT_RELEASE_DEADLINE` = 5 s)
    /// `RemoteArenaRelease(Engram)` wrapped in `catch_unwind` even while
    /// `std::thread::panicking()` so panic unwinding never leaks committed Spark `ENGRAM_FILL`
    /// arenas permanently and never stalls teardown past 5 s.
    #[test]
    fn coordinator_rdma_fill_panic_unwind_releases_committed_fill_arenas_bounded() {
        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let col_rows = 1200u64;
        let layer_cols = [col_rows, col_rows];
        let col_map = EngramColumnMap::from_layer_columns(
            &[&layer_cols[..], &layer_cols[..]],
            ENGRAM_FP8_ROW_BYTES,
            1,
        )
        .unwrap();

        let fabric = MockControlFabric::new();
        let s0 = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            6200,
            fabric.responder_driver(0, false),
            None,
        )));
        let initiator = fabric.initiator_driver();
        let peers = vec![SparkControlPeer {
            rank: 0,
            addr: s0.addr,
            worker_session_id: 6200,
        }];
        let plan = EngramFillCoordinatorPlan {
            route: EngramFillRoute::CoordinatorRdmaWrite {
                reason: "panic unwind rollback check".into(),
            },
            column_map: col_map,
            push_plan: None,
        };

        let started = std::time::Instant::now();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = SparkEngramServingSession::attach_with_driver(
                Arc::clone(&initiator),
                Arc::clone(&initiator),
                None,
                &peers,
                CompletedEngramAdmission::CoordinatorRdmaWrite { plan },
                || -> Result<[EngramTable; 2]> { panic!("simulated panic after ENGRAM_FILL commit") },
                // The control RPC bound, and the rollback's: generous so that only a release
                // that waits it out (not a loaded host) reaches it.
                Duration::from_secs(30),
            );
        }));
        let elapsed = started.elapsed();
        assert!(panicked.is_err(), "expected simulated panic to propagate");
        assert!(
            elapsed < Duration::from_secs(30),
            "panic-unwind ENGRAM_FILL rollback must stay strictly bounded (< 30 s), took {elapsed:?}"
        );
        // Local staging/fill MRs were dropped first during unwind, then `Drop` ran bounded
        // `RemoteArenaRelease(Engram)` so zero Spark `ENGRAM_FILL` arenas/MRs/QPs leak.
        assert_eq!(fabric.live_local_mr_count(), 0);
        assert!(
            !s0.host.has_committed_engram(),
            "Drop must release committed Spark ENGRAM_FILL arenas during panic unwinding"
        );
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
        drop(s0);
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
            CompletedEngramAdmission::SparkNestPushed {
                column_map: col_map.clone(),
            },
            || anyhow::bail!("SparkNestPushed must not open fill tables"),
            Duration::from_secs(5),
        )
        .expect("SparkNestPushed ENGRAM_SERVING attach must succeed");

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
}
