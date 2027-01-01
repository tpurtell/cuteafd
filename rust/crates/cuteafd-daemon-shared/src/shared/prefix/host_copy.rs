//! Zero-dynamic-dispatch host prefix copy engine (`HostCopyEngine`, RFC #425 R2 I5, §7 M2b).
//!
//! Wraps the existing local pinned-RAM [`CudaCopyEngine`] and the one-sided RDMA Spark-tier
//! [`RemoteArenaCopyEngine`] behind one concrete enum implementing [`PinnedMemory`] and
//! [`CopyEngine`], preserving every concrete CUDA hook (`adopt`, `synchronize`,
//! `allocation_receipts`, and registered constructors) cleanly.

use crate::shared::memory::device::Allocation;
use crate::shared::prefix::cuda_copy::{CudaCopyEngine, Regions, SnapshotOwner, StagedChunks};
use crate::shared::prefix::remote_copy::{
    derive_idle_read_pacing, validate_dmabuf_export_buffer, RemoteArenaCopyEngine,
    RemoteRankEndpoint,
};
use crate::shared::remote_arena_session::{
    collect_peer_control_peers, coordinator_rdma_port_rate_mbps,
    preflight_spark_kv_rdma_and_gpu_landing,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::remote_arena::{
    HostCachePlacementMode, RemoteArenaOwner, REMOTE_ARENA_USE_RO1_WRITE_SOURCE,
};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_hostcache::copy::{CopyEngine, DeviceRange, Event, Stream};
use cuteafd_hostcache::pool::{HostChunk, HostRange, PinnedMemory};
use cuteafd_transport::remote_arena::port_budget::PortBudget;
use cuteafd_transport::remote_arena::{
    EngineConfig, NativeArenaContext, NativeRemoteArenaBackend, NativeRemoteArenaInitiatorDriver,
    RemoteArenaBackend, RemoteArenaClusterClient, RemoteArenaControlError,
    RemoteArenaInitiatorDriver, SparkControlPeer,
    POST_COMMIT_RELEASE_DEADLINE,
};
use std::net::SocketAddr;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

/// Zero-dynamic-dispatch copy engine backing every family's retained-prefix host tier.
pub enum HostCopyEngine<'a> {
    Cuda(CudaCopyEngine<'a>),
    Remote(RemoteArenaCopyEngine<'a>),
}

impl<'a> HostCopyEngine<'a> {
    pub fn registered(
        library: &'a NativeLibrary,
        buffers: &[CuteafdDeviceBuffer],
    ) -> Result<Self> {
        Ok(Self::Cuda(CudaCopyEngine::registered(library, buffers)?))
    }

    pub fn registered_owned(
        library: &'a NativeLibrary,
        owners: Vec<Rc<Allocation<'a>>>,
    ) -> Result<Self> {
        Ok(Self::Cuda(CudaCopyEngine::registered_owned(library, owners)?))
    }

    pub fn registered_with_owners(
        library: &'a NativeLibrary,
        buffers: &[CuteafdDeviceBuffer],
        owners: Vec<Rc<Allocation<'a>>>,
    ) -> Result<Self> {
        Ok(Self::Cuda(CudaCopyEngine::registered_with_owners(
            library, buffers, owners,
        )?))
    }

    pub fn registered_retained(
        library: &'a NativeLibrary,
        owners: Vec<Rc<Allocation<'a>>>,
        retained: Vec<Rc<dyn SnapshotOwner + 'a>>,
    ) -> Result<Self> {
        Ok(Self::Cuda(CudaCopyEngine::registered_retained(
            library, owners, retained,
        )?))
    }

    pub fn remote(engine: RemoteArenaCopyEngine<'a>) -> Self {
        Self::Remote(engine)
    }

    pub fn is_remote(&self) -> bool {
        matches!(self, Self::Remote(_))
    }

    pub fn has_vault(&self) -> bool {
        match self {
            Self::Remote(engine) => engine.has_vault(),
            Self::Cuda(engine) => engine.is_vault_attached(),
        }
    }

    pub fn retain_zero_byte_host_cache(&self) -> bool {
        match self {
            Self::Remote(engine) => engine.has_vault() || engine.exclusive_kv_tier_enabled(),
            Self::Cuda(engine) => {
                engine.is_vault_attached() || engine.exclusive_vault_quota_bytes().is_some()
            }
        }
    }

    pub fn device_id_for_range(&self, range: DeviceRange) -> Result<i32> {
        match self {
            Self::Cuda(engine) => engine.device_id_for_range(range),
            Self::Remote(engine) => engine.device_id_for_range(range),
        }
    }

    /// Prepares the host copy engine for `#1521` exclusive KV tiering by disabling the v10
    /// non-exclusive `SlabPool` (`config.bytes = 0`) while keeping the underlying copy engine
    /// retained inside `PrefixCache`:
    /// - `KV_TIER=host-ddr5` (`ddr5`) on `CudaCopyEngine`: transfers admitted `HOST_CACHE_BYTES`
    ///   exclusively to `CudaPrefixHostVault` and zeroes `config.bytes`.
    /// - `KV_TIER=spark` / `spark-ddr5` on `RemoteArenaCopyEngine`: marks
    ///   `exclusive_kv_tier_enabled(true)` and zeroes `config.bytes` so `SlabPool` never carves
    ///   Spark arena bytes away from `#1519` KV vaults (preventing dual caching and overlap).
    ///
    /// Strictly a zero-overhead no-op when `kv_tier == KvTierModeArg::Off`.
    pub fn prepare_for_kv_tier(
        kv_tier: crate::shared::prefix::KvTierModeArg,
        host: Option<(cuteafd_hostcache::config::Config, Self)>,
    ) -> Result<Option<(cuteafd_hostcache::config::Config, Self)>> {
        match kv_tier.into_mode() {
            crate::shared::kv_paging::KvTierMode::Off => Ok(host),
            crate::shared::kv_paging::KvTierMode::HostDdr5 => match host {
                Some((mut config, Self::Cuda(mut engine))) if config.bytes > 0 => {
                    engine.set_exclusive_vault_quota_bytes(config.bytes)?;
                    config.bytes = 0;
                    Ok(Some((config, Self::Cuda(engine))))
                }
                other => Ok(other),
            },
            crate::shared::kv_paging::KvTierMode::Spark
            | crate::shared::kv_paging::KvTierMode::SparkDdr5 => match host {
                Some((mut config, Self::Remote(mut engine))) => {
                    engine.set_exclusive_kv_tier_enabled(true);
                    config.bytes = 0;
                    Ok(Some((config, Self::Remote(engine))))
                }
                other => Ok(other),
            },
        }
    }

    pub fn as_cuda(&self) -> Option<&CudaCopyEngine<'a>> {
        match self {
            Self::Cuda(engine) => Some(engine),
            Self::Remote(_) => None,
        }
    }

    pub fn as_cuda_mut(&mut self) -> Option<&mut CudaCopyEngine<'a>> {
        match self {
            Self::Cuda(engine) => Some(engine),
            Self::Remote(_) => None,
        }
    }

    pub fn as_remote(&self) -> Option<&RemoteArenaCopyEngine<'a>> {
        match self {
            Self::Remote(engine) => Some(engine),
            Self::Cuda(_) => None,
        }
    }

    pub fn as_remote_mut(&mut self) -> Option<&mut RemoteArenaCopyEngine<'a>> {
        match self {
            Self::Remote(engine) => Some(engine),
            Self::Cuda(_) => None,
        }
    }

    /// Adopts pre-staged local pinned host slabs (ERNIE). Refused under the Spark RemoteArena
    /// tier (RFC #425 R2 I5: ERNIE skips `StagedChunks` under `spark`).
    pub fn adopt(&mut self, staged: StagedChunks) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.adopt(staged),
            Self::Remote(_) => {
                bail!("staged local host slabs are incompatible with the RemoteArena Spark prefix tier")
            }
        }
    }

    /// Drains every queued copy on `stream` before reusing source or destination storage.
    pub fn synchronize(&mut self, stream: Stream) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.synchronize(stream),
            Self::Remote(engine) => engine.synchronize(stream),
        }
    }

    /// Passive allocation receipts for startup memory reconciliation.
    pub fn allocation_receipts(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.allocation_receipts(inventory, name),
            Self::Remote(engine) => engine.allocation_receipts(inventory, name),
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn terminal_fixture_streams(&self) -> Vec<(i32, *mut std::ffi::c_void)> {
        match self {
            Self::Cuda(engine) => engine.terminal_fixture_streams(),
            Self::Remote(_) => Vec::new(),
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn terminal_fixture_wait(&self, events: &[(i32, *mut std::ffi::c_void)]) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.terminal_fixture_wait(events),
            Self::Remote(_) => bail!("RemoteArenaCopyEngine has no CUDA fixture streams"),
        }
    }
}

impl<'a> From<CudaCopyEngine<'a>> for HostCopyEngine<'a> {
    fn from(engine: CudaCopyEngine<'a>) -> Self {
        Self::Cuda(engine)
    }
}

impl<'a> From<RemoteArenaCopyEngine<'a>> for HostCopyEngine<'a> {
    fn from(engine: RemoteArenaCopyEngine<'a>) -> Self {
        Self::Remote(engine)
    }
}

impl PinnedMemory for HostCopyEngine<'_> {
    fn allocate_chunk(&mut self, bytes: usize) -> Result<HostChunk> {
        match self {
            Self::Cuda(engine) => engine.allocate_chunk(bytes),
            Self::Remote(engine) => engine.allocate_chunk(bytes),
        }
    }

    fn release_chunk(&mut self, chunk: HostChunk) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.release_chunk(chunk),
            Self::Remote(engine) => engine.release_chunk(chunk),
        }
    }

    fn chunks_reserved(&mut self, count: usize) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.chunks_reserved(count),
            Self::Remote(engine) => engine.chunks_reserved(count),
        }
    }
}

impl CopyEngine for HostCopyEngine<'_> {
    fn check_registered(&self, ranges: &[DeviceRange]) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.check_registered(ranges),
            Self::Remote(engine) => engine.check_registered(ranges),
        }
    }

    fn d2h(&mut self, stream: Stream, src: DeviceRange, dst: HostRange) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.d2h(stream, src, dst),
            Self::Remote(engine) => engine.d2h(stream, src, dst),
        }
    }

    fn h2d(&mut self, stream: Stream, src: HostRange, dst: DeviceRange) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.h2d(stream, src, dst),
            Self::Remote(engine) => engine.h2d(stream, src, dst),
        }
    }

    fn d2h_many(&mut self, stream: Stream, copies: &[(DeviceRange, HostRange)]) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.d2h_many(stream, copies),
            Self::Remote(engine) => engine.d2h_many(stream, copies),
        }
    }

    fn h2d_many(&mut self, stream: Stream, copies: &[(HostRange, DeviceRange)]) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.h2d_many(stream, copies),
            Self::Remote(engine) => engine.h2d_many(stream, copies),
        }
    }

    fn submission_count(&self) -> u64 {
        match self {
            Self::Cuda(engine) => engine.submission_count(),
            Self::Remote(engine) => engine.submission_count(),
        }
    }

    fn has_vault(&self) -> bool {
        self.has_vault()
    }

    fn retain_zero_byte_host_cache(&self) -> bool {
        self.retain_zero_byte_host_cache()
    }

    fn record(&mut self, stream: Stream) -> Result<Event> {
        match self {
            Self::Cuda(engine) => engine.record(stream),
            Self::Remote(engine) => engine.record(stream),
        }
    }

    fn completed(&mut self, event: Event) -> Result<bool> {
        match self {
            Self::Cuda(engine) => engine.completed(event),
            Self::Remote(engine) => engine.completed(event),
        }
    }

    fn wait(&mut self, event: Event, budget_ns: u64) -> Result<bool> {
        match self {
            Self::Cuda(engine) => engine.wait(event, budget_ns),
            Self::Remote(engine) => engine.wait(event, budget_ns),
        }
    }

    fn release_barrier(&mut self, stream: Stream) -> Result<()> {
        match self {
            Self::Cuda(engine) => engine.release_barrier(stream),
            Self::Remote(engine) => engine.release_barrier(stream),
        }
    }

    fn now_ns(&self) -> u64 {
        match self {
            Self::Cuda(engine) => engine.now_ns(),
            Self::Remote(engine) => engine.now_ns(),
        }
    }
}

/// Live Spark cluster specification required when `HOST_CACHE_PLACEMENT=spark` is selected.
pub struct SparkKvTierSpec {
    pub library: Arc<NativeLibrary>,
    pub peers: Vec<SocketAddr>,
    pub per_rank_arena_bytes: usize,
    pub gpu_ids: Vec<i32>,
    pub shared_ctx: Option<Arc<NativeArenaContext>>,
    pub timeout: Duration,
}

/// One-shot serving mount holder for an admitted [`SparkKvTierSpec`].
///
/// Distinguishes a never-admitted Spark spec from a duplicate `prefix_cache()` mount so family
/// backends fail closed with an exact diagnostic in both cases.
#[derive(Default)]
pub enum SparkKvTierSlot {
    #[default]
    Unadmitted,
    Ready(SparkKvTierSpec),
    Consumed,
}

impl SparkKvTierSlot {
    pub fn take_for_prefix_cache(&mut self, family: &str) -> Result<SparkKvTierSpec> {
        match std::mem::replace(self, Self::Consumed) {
            Self::Ready(spec) => Ok(spec),
            Self::Unadmitted => {
                *self = Self::Unadmitted;
                anyhow::bail!(
                    "{family} KV_TIER=spark|spark-ddr5 requires an admitted SparkKvTierSpec with connected Spark peers (never admitted)"
                )
            }
            Self::Consumed => anyhow::bail!(
                "{family} SparkKvTierSpec was already consumed by an earlier prefix_cache() call (one-shot serving mount)"
            ),
        }
    }
}

/// Typed outcome of live Spark `remote-arena/kv` attachment inside [`HostTier`].
///
/// Mirrors [`crate::shared::remote_arena_session::SparkEngramAttachOutcome`]:
/// [`Self::DeclinedAndReleased`] permits `HOST_CACHE_PLACEMENT=auto` to fall back cleanly to `off`
/// (with full host-off GPU prefix mark retention) when either:
/// - coordinator-side setup failed BEFORE any Spark rank was contacted (opening RDMA context,
///   landing probe, or GPU dma-buf MR registration — zero Spark memory committed), or
/// - Spark attach failed and every rank returned `RemoteArenaReleaseAck { owner: Kv }` proving
///   zero Spark KV arenas remain allocated.
///
/// Any post-contact protocol/session mismatch or incomplete Spark cleanup returns [`Self::Fatal`]
/// and ALWAYS fails startup closed even under `auto`. Explicit `HOST_CACHE_PLACEMENT=spark` fails
/// closed on both `DeclinedAndReleased` and `Fatal`.
pub enum SparkKvAttachOutcome<
    'a,
    B: RemoteArenaBackend + 'static = NativeRemoteArenaBackend,
> {
    /// All Spark ranks committed `remote-arena/kv` and connected the initiator copy engine.
    Attached(RemoteArenaCopyEngine<'a, B>),
    /// Recoverable pre-Spark setup error or confirmed all-rank `RemoteArenaReleaseAck` proving
    /// zero Spark KV arenas remain allocated on any rank.
    DeclinedAndReleased { reason: String },
    /// Unrecoverable startup failure (e.g. unconfirmed Spark cleanup); ALWAYS fails closed.
    Fatal(anyhow::Error),
}

fn is_recoverable_spark_kv_attach_error(err: &RemoteArenaControlError) -> bool {
    matches!(
        err,
        RemoteArenaControlError::TwoPhaseAborted { .. }
            | RemoteArenaControlError::ServingTransitionFailed(_)
            | RemoteArenaControlError::Backend(_)
            | RemoteArenaControlError::Io(_)
            | RemoteArenaControlError::SocketTimeout { .. }
    )
}

/// Shared two-phase `attach_kv` + all-rank cleanup confirmation + post-commit rollback helper
/// executed identically by both production [`HostTier::build_spark_outcome`] and loopback tests.
fn attach_spark_kv_outcome<'a, D>(
    client: &RemoteArenaClusterClient<D>,
    control_peers: &[SparkControlPeer],
    per_rank_arena_bytes: usize,
    local_port_mbps: Option<u64>,
    assemble: impl FnOnce(
        Vec<RemoteRankEndpoint<D::Backend>>,
    ) -> Result<RemoteArenaCopyEngine<'a, D::Backend>>,
) -> SparkKvAttachOutcome<'a, D::Backend>
where
    D: RemoteArenaInitiatorDriver + 'static,
{
    let attached = match client.attach_kv(
        control_peers,
        per_rank_arena_bytes,
        EngineConfig::default(),
    ) {
        Ok(attached) => attached,
        Err(attach_err) => {
            // Release any pre-registered local GPU MRs immediately before confirming Spark cleanup.
            drop(assemble);
            let recoverable = is_recoverable_spark_kv_attach_error(&attach_err);
            let reason = format!("two-phase Spark remote-arena/kv attachment failed: {attach_err}");
            return match client.release_owner_with_deadline(
                control_peers,
                RemoteArenaOwner::Kv,
                &reason,
                POST_COMMIT_RELEASE_DEADLINE,
            ) {
                Ok(()) if recoverable => SparkKvAttachOutcome::DeclinedAndReleased { reason },
                Ok(()) => SparkKvAttachOutcome::Fatal(
                    anyhow::Error::new(attach_err).context(
                        "non-recoverable Spark remote-arena/kv attach failure (all Spark ranks confirmed clean)",
                    ),
                ),
                Err(release_err) => {
                    tracing::error!(
                        owner = ?RemoteArenaOwner::Kv,
                        %attach_err,
                        %release_err,
                        "Spark KV cleanup confirmation after attach_kv failure incomplete; arenas may stay committed"
                    );
                    SparkKvAttachOutcome::Fatal(anyhow::Error::new(attach_err).context(format!(
                        "incomplete Spark KV cleanup confirmation after attach_kv failure: {release_err}"
                    )))
                }
            };
        }
    };

    let committed_ranks: Vec<(u32, u64, u64)> = match attached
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
            drop(attached);
            let _ = client.release_owner_with_deadline(
                control_peers,
                RemoteArenaOwner::Kv,
                "post-commit Spark KV rank accounting overflow",
                POST_COMMIT_RELEASE_DEADLINE,
            );
            return SparkKvAttachOutcome::Fatal(err);
        }
    };

    let rank_count = attached.len();
    let peer_port_mbps: Vec<Option<u64>> = attached.iter().map(|r| r.port_rate_mbps).collect();
    let max_peer_port_mbps = peer_port_mbps
        .iter()
        .copied()
        .flatten()
        .filter(|&mbps| mbps > 0)
        .max();
    let derived_pacing = derive_idle_read_pacing(local_port_mbps, &peer_port_mbps);
    let ranks: Vec<RemoteRankEndpoint<D::Backend>> = attached
        .into_iter()
        .map(|r| RemoteRankEndpoint {
            rank: r.rank,
            engine: r.engine,
            rkey: r.rkey,
            arena_bytes: r.arena_bytes,
        })
        .collect();
    match assemble(ranks).and_then(|mut remote| {
        remote.set_read_pacing(derived_pacing)?;
        Ok(remote)
    }) {
        Ok(mut remote) => {
            remote.set_telemetry_guard(
                crate::shared::memory_report::reconcile::record_spark_remote_arena(
                    RemoteArenaOwner::Kv,
                    &committed_ranks,
                ),
            );
            let read_pacing = remote.read_pacing();
            tracing::info!(
                ranks = rank_count,
                per_rank_arena_bytes,
                cluster_bytes = per_rank_arena_bytes.saturating_mul(rank_count),
                local_port_mbps = ?local_port_mbps,
                max_peer_port_mbps = ?max_peer_port_mbps,
                max_inflight_write_bytes = ?EngineConfig::default().max_inflight_write_bytes,
                max_inflight_read_bytes = read_pacing.max_inflight_read_bytes,
                max_concurrent_read_ranks = read_pacing.max_concurrent_read_ranks,
                max_read_chunk_bytes = read_pacing.max_read_chunk_bytes,
                shared_port_monitor = remote.has_port_pressure_monitor(),
                use_ro1_write_source = REMOTE_ARENA_USE_RO1_WRITE_SOURCE,
                "HOST_CACHE_PLACEMENT=spark attached RemoteArenaCopyEngine"
            );
            SparkKvAttachOutcome::Attached(remote)
        }
        Err(err) => {
            // Every initiator QP set inside `ranks` has already been dropped on error; confirm
            // all-rank post-commit `RemoteArenaRelease` before classifying as DeclinedAndReleased.
            match client.release_owner_with_deadline(
                control_peers,
                RemoteArenaOwner::Kv,
                "post-commit HostTier RemoteArenaCopyEngine assembly failed",
                POST_COMMIT_RELEASE_DEADLINE,
            ) {
                Ok(()) => SparkKvAttachOutcome::DeclinedAndReleased {
                    reason: format!("post-commit Spark KV copy engine assembly failed: {err:#}"),
                },
                Err(release_err) => {
                    tracing::error!(
                        owner = ?RemoteArenaOwner::Kv,
                        build_err = %err,
                        %release_err,
                        "Spark KV release after post-commit failure incomplete; arenas may stay committed"
                    );
                    SparkKvAttachOutcome::Fatal(err.context(format!(
                        "incomplete Spark KV release after post-commit failure: {release_err}"
                    )))
                }
            }
        }
    }
}

/// Unified host-tier copy-engine builder dispatching between local pinned CUDA RAM and
/// GPUDirect RDMA Spark `remote-arena/kv` arenas (RFC #425 R2 §§ 3, 4a, 5).
pub struct HostTier;

impl HostTier {
    /// Builds the retained-prefix [`HostCopyEngine`] for `placement`:
    /// - `Auto` / `Local`: builds `HostCopyEngine::Cuda` (coordinator-local pinned RAM; families
    ///   that support Spark `remote-arena/kv` resolve `Auto` during admission and pass the
    ///   resolved `Local` or `Spark` target here).
    /// - `Spark`: delegates to [`Self::build_spark_outcome`] and fails closed on any non-`Attached`
    ///   outcome. Callers handling `HOST_CACHE_PLACEMENT=auto` live attach fallback should call
    ///   [`Self::build_spark_outcome`] directly.
    ///
    /// # Safety
    /// Under `Auto` / `Local`, every raw buffer in `buffers` must remain valid and allocated on
    /// its GPU for the entire lifetime of the returned [`HostCopyEngine`]; `owners` and `retained`
    /// are kept alive internally by the engine. Under `Spark`, `buffers` MUST be empty (enforced
    /// fail-closed at runtime) so every registered GPU buffer has a strong owner retained through
    /// unproven DMA drain or failed QP teardown.
    pub unsafe fn build<'a>(
        placement: HostCachePlacementMode,
        library: &'a NativeLibrary,
        buffers: &[CuteafdDeviceBuffer],
        owners: Vec<Rc<Allocation<'a>>>,
        retained: Vec<Rc<dyn SnapshotOwner + 'a>>,
        spark: Option<SparkKvTierSpec>,
    ) -> Result<HostCopyEngine<'a>> {
        match placement {
            HostCachePlacementMode::Auto | HostCachePlacementMode::Local => {
                if retained.is_empty() {
                    if owners.is_empty() {
                        HostCopyEngine::registered(library, buffers)
                    } else if buffers.is_empty() {
                        HostCopyEngine::registered_owned(library, owners)
                    } else {
                        HostCopyEngine::registered_with_owners(library, buffers, owners)
                    }
                } else if buffers.is_empty() {
                    HostCopyEngine::registered_retained(library, owners, retained)
                } else {
                    bail!("HostTier::build cannot combine raw buffers with a SnapshotOwner retained list")
                }
            }
            HostCachePlacementMode::Spark => {
                ensure!(
                    buffers.is_empty(),
                    "HOST_CACHE_PLACEMENT=spark requires owned snapshot allocations (`owners` or `retained`), not unowned raw buffers"
                );
                let spec = spark.context(
                    "HOST_CACHE_PLACEMENT=spark requires Spark peers and a committed Spark remote-arena/kv grant",
                )?;
                // SAFETY: caller upholds `Self::build` safety contract and `buffers` is empty.
                match unsafe { Self::build_spark_outcome(library, owners, retained, spec) } {
                    SparkKvAttachOutcome::Attached(remote) => Ok(HostCopyEngine::Remote(remote)),
                    SparkKvAttachOutcome::DeclinedAndReleased { reason } => bail!("{reason}"),
                    SparkKvAttachOutcome::Fatal(err) => Err(err),
                }
            }
        }
    }

    /// Attaches Spark `remote-arena/kv`, returning a typed [`SparkKvAttachOutcome`] so
    /// `HOST_CACHE_PLACEMENT=auto` can fall back cleanly ONLY after confirmed all-rank Spark
    /// cleanup (Review #3043 `[IMPORTANT] 2`).
    ///
    /// # Safety
    /// Every registered GPU buffer must be owned by `owners` or `retained`, which are retained by
    /// `RemoteArenaCopyEngine` through normal drop and quarantined on unproven DMA drain or failed
    /// QP teardown.
    pub unsafe fn build_spark_outcome<'a>(
        library: &'a NativeLibrary,
        owners: Vec<Rc<Allocation<'a>>>,
        retained: Vec<Rc<dyn SnapshotOwner + 'a>>,
        spec: SparkKvTierSpec,
    ) -> SparkKvAttachOutcome<'a, NativeRemoteArenaBackend> {
        Self::build_spark_inner(
            library, owners, retained, spec,
            #[cfg(feature = "dev-gather1519")]
            None,
        )
    }

    /// Attach a dedicated qualification grant using the ordinary two-phase
    /// rollback, landing probes and port accounting. The caller owns normal
    /// post-commit KV release after dropping the engine.
    ///
    /// # Safety
    /// Same retained GPU allocation requirements as `build_spark_outcome`.
    #[cfg(feature = "dev-gather1519")]
    pub unsafe fn build_gather_qualification<'a>(
        library: &'a NativeLibrary,
        owners: Vec<Rc<Allocation<'a>>>,
        spec: SparkKvTierSpec,
        layout: cuteafd_core::remote_arena::KvVaultLayout,
        limits: super::remote_copy::VaultLimits,
    ) -> Result<(RemoteArenaCopyEngine<'a>, super::remote_copy::KvVault)> {
        ensure!(spec.per_rank_arena_bytes == cuteafd_ffi::gather1519::GRANT, "wrong gather grant");
        RemoteArenaCopyEngine::validate_gather(layout, limits, spec.peers.len())?;
        let mut handle = None;
        match Self::build_spark_inner(library, owners, Vec::new(), spec, Some((layout, limits, &mut handle))) {
            SparkKvAttachOutcome::Attached(engine) => Ok((engine, handle.expect("installed gather vault"))),
            SparkKvAttachOutcome::DeclinedAndReleased { reason } => bail!("{reason}"),
            SparkKvAttachOutcome::Fatal(err) => Err(err),
        }
    }

    fn build_spark_inner<'a>(
        library: &'a NativeLibrary,
        owners: Vec<Rc<Allocation<'a>>>,
        retained: Vec<Rc<dyn SnapshotOwner + 'a>>,
        spec: SparkKvTierSpec,
        #[cfg(feature = "dev-gather1519")]
        gather: Option<(cuteafd_core::remote_arena::KvVaultLayout, super::remote_copy::VaultLimits,
                        &mut Option<super::remote_copy::KvVault>)>,
    ) -> SparkKvAttachOutcome<'a, NativeRemoteArenaBackend> {
        let prep = (|| -> Result<_> {
            ensure!(
                !spec.peers.is_empty(),
                "HOST_CACHE_PLACEMENT=spark requires at least one Spark peer"
            );
            ensure!(
                spec.per_rank_arena_bytes > 0,
                "HOST_CACHE_PLACEMENT=spark requires a positive per-rank remote-arena/kv grant"
            );

            // Validate disjoint Regions & strict 4 KiB dma-buf alignment on EVERY snapshot
            // buffer BEFORE opening probes, local MRs, or any Spark remote arena.
            let mut all_buffers: Vec<CuteafdDeviceBuffer> =
                owners.iter().map(|owner| owner.buffer).collect();
            for owner in &retained {
                all_buffers.extend(owner.snapshot_buffers()?);
            }
            ensure!(
                !all_buffers.is_empty(),
                "HOST_CACHE_PLACEMENT=spark snapshot registration is empty"
            );
            let _ = Regions::new(&all_buffers)?;
            for &buf in &all_buffers {
                validate_dmabuf_export_buffer(buf).context(
                    "HOST_CACHE_PLACEMENT=spark requires dma-buf exportable 4 KiB-aligned snapshot allocations",
                )?;
            }

            // Resolve RDMA route & fail closed unless EVERY participating GPU passes GpuLandingProbe::usable().
            let gpu_ids = if spec.gpu_ids.is_empty() {
                all_buffers.iter().map(|b| b.device_id).collect()
            } else {
                spec.gpu_ids
            };
            let (rdma, probes) =
                preflight_spark_kv_rdma_and_gpu_landing(library, &spec.peers, &gpu_ids)?;
            let control_peers = collect_peer_control_peers(&spec.peers)?;

            let probed_port = rdma.port;
            let ctx = match spec.shared_ctx {
                Some(existing) => existing,
                None => NativeArenaContext::open(spec.library, rdma)
                    .context("opening coordinator RemoteArena RDMA context for HostTier")?,
            };
            let local_port_mbps = coordinator_rdma_port_rate_mbps(ctx.selection());
            let rdma_device = ctx.selection().device.clone();
            let rdma_port = ctx.selection().port;

            // Pre-register every coordinator GPU dma-buf MR BEFORE committing Spark KV arenas
            // so a local registration error never leaves Spark arenas pinned. If `attach_kv`
            // fails, `prereg` drops and deregisters every local MR automatically.
            let prereg = RemoteArenaCopyEngine::register_native_device_regions(
                library,
                Arc::clone(&ctx),
                owners,
                retained,
                REMOTE_ARENA_USE_RO1_WRITE_SOURCE,
            )?;
            let driver = Arc::new(NativeRemoteArenaInitiatorDriver::new(ctx));
            let client = RemoteArenaClusterClient::new(driver).with_timeout(spec.timeout);
            Ok((control_peers, client, prereg, local_port_mbps, rdma_device, rdma_port, probed_port, probes))
        })();

        let (control_peers, client, prereg, local_port_mbps, rdma_device, rdma_port, probed_port, probes) = match prep {
            Ok(ready) => ready,
            Err(err) => {
                return SparkKvAttachOutcome::DeclinedAndReleased {
                    reason: format!(
                        "coordinator setup failed before contacting Sparks (zero Spark memory committed): {err:#}"
                    ),
                };
            }
        };

        #[cfg(feature = "dev-gather1519")]
        let client = if gather.is_some() { client.for_gather_qualification() } else { client };
        attach_spark_kv_outcome(
            &client,
            &control_peers,
            spec.per_rank_arena_bytes,
            local_port_mbps,
            |ranks| {
                let mut remote = RemoteArenaCopyEngine::from_preregistered_native(prereg, ranks)?;
                remote.verify_vault_landings(&rdma_device, rdma_port, probed_port, &probes);
                if let Some(monitor) = PortBudget::for_port(&rdma_device, rdma_port).monitor() {
                    remote.attach_port_monitor(monitor);
                }
                #[cfg(feature = "dev-gather1519")]
                if let Some((layout, limits, handle)) = gather {
                    *handle = Some(remote.reserve_gather(layout, limits)?);
                }
                Ok(remote)
            },
        )
    }

    /// Testable fail-closed Spark KV tier builder parameterized over an injectable landing probe
    /// check, device region registrar, and [`cuteafd_transport::remote_arena::RemoteArenaInitiatorDriver`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn build_spark_with_probe_and_driver<'a, D>(
        probes: &[cuteafd_transport::GpuLandingProbe],
        control_peers: &[cuteafd_transport::remote_arena::SparkControlPeer],
        per_rank_arena_bytes: usize,
        driver: Arc<D>,
        device_regions: Vec<crate::shared::prefix::remote_copy::RegisteredDeviceRegion>,
    ) -> Result<RemoteArenaCopyEngine<'a, D::Backend>>
    where
        D: cuteafd_transport::remote_arena::RemoteArenaInitiatorDriver + 'static,
    {
        Self::build_spark_with_probe_driver_and_hook(
            probes,
            control_peers,
            per_rank_arena_bytes,
            driver,
            device_regions,
            |_ranks| Ok(()),
        )
    }

    /// Typed-outcome variant of [`Self::build_spark_with_probe_and_driver`] returning
    /// [`SparkKvAttachOutcome`] for testing `HOST_CACHE_PLACEMENT=auto` live attach fallback
    /// against loopback Spark control servers and failing drivers.
    #[cfg(any(test, feature = "test-support"))]
    pub fn build_spark_outcome_with_probe_and_driver<'a, D>(
        probes: &[cuteafd_transport::GpuLandingProbe],
        control_peers: &[cuteafd_transport::remote_arena::SparkControlPeer],
        per_rank_arena_bytes: usize,
        driver: Arc<D>,
        device_regions: Vec<crate::shared::prefix::remote_copy::RegisteredDeviceRegion>,
    ) -> SparkKvAttachOutcome<'a, D::Backend>
    where
        D: cuteafd_transport::remote_arena::RemoteArenaInitiatorDriver + 'static,
    {
        Self::build_spark_outcome_with_probe_driver_and_hook(
            probes,
            control_peers,
            per_rank_arena_bytes,
            driver,
            device_regions,
            |_ranks| Ok(()),
        )
    }

    #[cfg(any(test, feature = "test-support"))]
    fn build_spark_with_probe_driver_and_hook<'a, D>(
        probes: &[cuteafd_transport::GpuLandingProbe],
        control_peers: &[cuteafd_transport::remote_arena::SparkControlPeer],
        per_rank_arena_bytes: usize,
        driver: Arc<D>,
        device_regions: Vec<crate::shared::prefix::remote_copy::RegisteredDeviceRegion>,
        post_attach_check: impl FnOnce(&mut [RemoteRankEndpoint<D::Backend>]) -> Result<()>,
    ) -> Result<RemoteArenaCopyEngine<'a, D::Backend>>
    where
        D: cuteafd_transport::remote_arena::RemoteArenaInitiatorDriver + 'static,
    {
        match Self::build_spark_outcome_with_probe_driver_and_hook(
            probes,
            control_peers,
            per_rank_arena_bytes,
            driver,
            device_regions,
            post_attach_check,
        ) {
            SparkKvAttachOutcome::Attached(engine) => Ok(engine),
            SparkKvAttachOutcome::DeclinedAndReleased { reason } => bail!("{reason}"),
            SparkKvAttachOutcome::Fatal(err) => Err(err),
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    fn build_spark_outcome_with_probe_driver_and_hook<'a, D>(
        probes: &[cuteafd_transport::GpuLandingProbe],
        control_peers: &[cuteafd_transport::remote_arena::SparkControlPeer],
        per_rank_arena_bytes: usize,
        driver: Arc<D>,
        device_regions: Vec<crate::shared::prefix::remote_copy::RegisteredDeviceRegion>,
        post_attach_check: impl FnOnce(&mut [RemoteRankEndpoint<D::Backend>]) -> Result<()>,
    ) -> SparkKvAttachOutcome<'a, D::Backend>
    where
        D: cuteafd_transport::remote_arena::RemoteArenaInitiatorDriver + 'static,
    {
        let prep = (|| -> Result<()> {
            ensure!(
                !control_peers.is_empty(),
                "HOST_CACHE_PLACEMENT=spark requires at least one Spark peer"
            );
            ensure!(
                !probes.is_empty(),
                "HOST_CACHE_PLACEMENT=spark requires GPU landing probe verification"
            );
            for probe in probes {
                ensure!(
                    probe.usable(),
                    "GPU {} failed RemoteArena GPUDirect dma-buf landing probe (registered={}, writes_ordering={}, error={:?})",
                    probe.cuda_device,
                    probe.registered,
                    probe.writes_ordering,
                    probe.error
                );
            }
            ensure!(
                !device_regions.is_empty(),
                "HOST_CACHE_PLACEMENT=spark snapshot registration is empty"
            );
            let raw_bufs: Vec<CuteafdDeviceBuffer> =
                device_regions.iter().map(|r| r.buffer).collect();
            let _ = Regions::new(&raw_bufs)?;
            for reg in &device_regions {
                validate_dmabuf_export_buffer(reg.buffer)?;
            }
            Ok(())
        })();
        if let Err(err) = prep {
            return SparkKvAttachOutcome::DeclinedAndReleased {
                reason: format!(
                    "coordinator setup failed before contacting Sparks (zero Spark memory committed): {err:#}"
                ),
            };
        }
        let client = RemoteArenaClusterClient::new(driver);
        attach_spark_kv_outcome(&client, control_peers, per_rank_arena_bytes, None, |mut ranks| {
            post_attach_check(&mut ranks)?;
            RemoteArenaCopyEngine::from_registered(device_regions, Vec::new(), Vec::new(), ranks)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::prefix::remote_copy::RegisteredDeviceRegion;
    use cuteafd_core::remote_arena::{
        REMOTE_ARENA_DMABUF_ALIGN, REMOTE_ARENA_STRIPE_BYTES, REMOTE_ARENA_THP_BYTES,
    };
    use cuteafd_ffi::remote_arena::RemoteArenaAccess;
    use cuteafd_transport::remote_arena::control::test_fabric::{
        LoopbackSparkControlServer, MockControlFabric,
    };
    use cuteafd_transport::remote_arena::{SparkControlPeer, SparkRemoteArenaHost};
    use cuteafd_transport::GpuLandingProbe;

    fn make_probe(gpu: i32, registered: bool, writes_ordering: i32) -> GpuLandingProbe {
        GpuLandingProbe {
            rdma_device: "mlx5_mock".into(),
            cuda_device: gpu,
            dma_buf: true,
            gpudirect_rdma: true,
            writes_ordering,
            can_flush_remote_writes: false,
            flush_writes_options: 0,
            same_root_complex: true,
            rdma_root_bus: "pci0000:00".into(),
            gpu_root_bus: "pci0000:00".into(),
            registered,
            gpu_gbps: 45.0,
            host_gbps: 50.0,
            status: "ok".into(),
            error: None,
        }
    }

    #[test]
    fn host_tier_spark_fails_closed_on_unusable_probe_or_spark_refusal_and_roundtrips_when_healthy()
    {
        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let fabric = MockControlFabric::new();
        let s0 = LoopbackSparkControlServer::spawn_serial(Arc::new(SparkRemoteArenaHost::new(
            0,
            7000,
            fabric.responder_driver(0, false),
            None,
        )));
        let s1 = LoopbackSparkControlServer::spawn_serial(Arc::new(SparkRemoteArenaHost::new(
            1,
            7001,
            fabric.responder_driver(1, false),
            None,
        )));
        let initiator = fabric.initiator_driver();
        let peers = vec![
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 7000,
            },
            SparkControlPeer {
                rank: 1,
                addr: s1.addr,
                worker_session_id: 7001,
            },
        ];

        // 4 KiB-aligned mock device buffer backing (two 4 MiB halves so we cross a 2 MiB stripe!).
        let total_bytes = 2 * REMOTE_ARENA_STRIPE_BYTES;
        let mut raw = vec![0u8; total_bytes + REMOTE_ARENA_DMABUF_ALIGN];
        let raw_ptr = raw.as_mut_ptr() as usize;
        let aligned_ptr = (raw_ptr + REMOTE_ARENA_DMABUF_ALIGN - 1) & !(REMOTE_ARENA_DMABUF_ALIGN - 1);
        let offset = aligned_ptr - raw_ptr;
        // SAFETY: `raw` outlives the registered region below.
        let mr = unsafe {
            fabric.register_local_raw(
                aligned_ptr as *mut std::ffi::c_void,
                total_bytes,
                RemoteArenaAccess::COORDINATOR_LANDING,
            )
        };
        let dev_buf = CuteafdDeviceBuffer {
            ptr: aligned_ptr as *mut std::ffi::c_void,
            bytes: total_bytes,
            device_id: 0,
            ..Default::default()
        };
        let dev_region = RegisteredDeviceRegion {
            buffer: dev_buf,
            read_landing_region: mr.region,
            write_source_region: mr.region,
        };

        // 1. Unusable GPU landing probe (writes_ordering < 100) MUST fail closed BEFORE touching Sparks!
        let bad_probes = [make_probe(0, true, 100), make_probe(1, true, 0)];
        let err = HostTier::build_spark_with_probe_and_driver(
            &bad_probes,
            &peers,
            REMOTE_ARENA_THP_BYTES,
            Arc::clone(&initiator),
            vec![dev_region],
        )
        .err()
        .expect("writes_ordering < 100 must fail closed");
        assert!(format!("{err:#}").contains("landing probe"));
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert!(!s0.host.has_committed_kv());
        assert!(!s1.host.has_committed_kv());

        // 2. Spark rank refusal MUST fail closed and abort the healthy sibling rank (0 leaks!).
        let s_refuse = LoopbackSparkControlServer::spawn_serial(Arc::new(SparkRemoteArenaHost::new(
            1,
            7002,
            fabric.responder_driver(1, true),
            None,
        )));
        let mixed_peers = vec![
            peers[0],
            SparkControlPeer {
                rank: 1,
                addr: s_refuse.addr,
                worker_session_id: 7002,
            },
        ];
        let ok_probes = [make_probe(0, true, 100), make_probe(1, true, 200)];
        let err = HostTier::build_spark_with_probe_and_driver(
            &ok_probes,
            &mixed_peers,
            REMOTE_ARENA_THP_BYTES,
            Arc::clone(&initiator),
            vec![dev_region],
        )
        .err()
        .expect("Spark refusal must abort HostTier::build");
        assert!(format!("{err:#}").contains("remote-arena/kv"));
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
        assert!(!s0.host.has_committed_kv());
        drop(s_refuse);

        // 3. Healthy probes + healthy Sparks -> connects RemoteArenaCopyEngine & round-trips across 2 MiB stripes!
        let mut engine = HostTier::build_spark_with_probe_and_driver(
            &ok_probes,
            &peers,
            REMOTE_ARENA_THP_BYTES,
            Arc::clone(&initiator),
            vec![dev_region],
        )
        .expect("healthy Spark KV tier must connect cleanly");
        assert_eq!(engine.total_cluster_bytes(), 2 * REMOTE_ARENA_THP_BYTES as u64);

        // Allocate one 4 MiB virtual chunk spanning rank 0 [0..2 MiB) and rank 1 [0..2 MiB).
        let chunk = engine.allocate_chunk(total_bytes).unwrap();
        let half = REMOTE_ARENA_STRIPE_BYTES;
        for (i, b) in raw[offset..offset + half].iter_mut().enumerate() {
            *b = ((i * 29 + 7) & 0xff) as u8;
        }
        // Write 2 MiB from first half starting at 1 MiB offset in chunk -> crosses rank 0 & rank 1!
        let src_dev = DeviceRange {
            addr: aligned_ptr as u64,
            bytes: half,
        };
        let dst_host = HostRange {
            chunk: chunk.id,
            offset: half / 2,
            bytes: half,
        };
        engine.d2h_many(Stream::Store, &[(src_dev, dst_host)]).unwrap();
        let store_ev = engine.record(Stream::Store).unwrap();
        assert!(engine.wait(store_ev, 1_000_000_000).unwrap());

        // Read back into second half of aligned device buffer and verify byte-exact equality!
        raw[offset + half..offset + total_bytes].fill(0);
        let dst_dev = DeviceRange {
            addr: (aligned_ptr + half) as u64,
            bytes: half,
        };
        engine.h2d_many(Stream::Restore, &[(dst_host, dst_dev)]).unwrap();
        let restore_ev = engine.record(Stream::Restore).unwrap();
        assert!(engine.wait(restore_ev, 1_000_000_000).unwrap());
        assert_eq!(
            &raw[offset..offset + half],
            &raw[offset + half..offset + total_bytes]
        );

        drop(engine);
        fabric.deregister_local_region(mr.region).unwrap();
        drop(s0);
        drop(s1);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(fabric.live_local_mr_count(), 0);
    }

    /// Review #1298 I12: overlapping buffers fail `Regions::new` BEFORE touching Sparks, AND any
    /// post-`attach_kv` construction failure sends `RemoteArenaRelease` so zero Spark KV arenas
    /// leak and a subsequent retry succeeds cleanly.
    #[test]
    fn host_tier_spark_validates_regions_before_attach_and_releases_on_post_commit_failure() {
        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let fabric = MockControlFabric::new();
        let s0 = LoopbackSparkControlServer::spawn_serial(Arc::new(SparkRemoteArenaHost::new(
            0,
            7100,
            fabric.responder_driver(0, false),
            None,
        )));
        let s1 = LoopbackSparkControlServer::spawn_serial(Arc::new(SparkRemoteArenaHost::new(
            1,
            7101,
            fabric.responder_driver(1, false),
            None,
        )));
        let initiator = fabric.initiator_driver();
        let peers = vec![
            SparkControlPeer {
                rank: 0,
                addr: s0.addr,
                worker_session_id: 7100,
            },
            SparkControlPeer {
                rank: 1,
                addr: s1.addr,
                worker_session_id: 7101,
            },
        ];
        let ok_probes = [make_probe(0, true, 100), make_probe(1, true, 200)];

        let mut raw = vec![0u8; 4 * REMOTE_ARENA_DMABUF_ALIGN];
        let raw_ptr = raw.as_mut_ptr() as usize;
        let aligned_ptr =
            (raw_ptr + REMOTE_ARENA_DMABUF_ALIGN - 1) & !(REMOTE_ARENA_DMABUF_ALIGN - 1);
        let dev_buf = CuteafdDeviceBuffer {
            ptr: aligned_ptr as *mut std::ffi::c_void,
            bytes: 2 * REMOTE_ARENA_DMABUF_ALIGN,
            device_id: 0,
            ..Default::default()
        };
        let dev_region = RegisteredDeviceRegion {
            buffer: dev_buf,
            read_landing_region: 1,
            write_source_region: 1,
        };

        // 1. Overlapping device regions MUST fail BEFORE contacting Sparks (0 MRs / 0 QPs created).
        let overlap_err = HostTier::build_spark_with_probe_and_driver(
            &ok_probes,
            &peers,
            REMOTE_ARENA_THP_BYTES,
            Arc::clone(&initiator),
            vec![dev_region, dev_region],
        )
        .err()
        .expect("overlapping regions must fail closed before attach_kv");
        assert!(format!("{overlap_err:#}").contains("overlap"), "{overlap_err:#}");
        assert!(!s0.host.has_committed_kv());
        assert!(!s1.host.has_committed_kv());
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);

        // 2. Post-`attach_kv` failure (e.g. from_registered failing after Sparks committed) MUST
        //    send `RemoteArenaRelease` to every rank so 0 Spark arenas leak and retry succeeds!
        let post_err = HostTier::build_spark_with_probe_driver_and_hook(
            &ok_probes,
            &peers,
            REMOTE_ARENA_THP_BYTES,
            Arc::clone(&initiator),
            vec![dev_region],
            |ranks| {
                // Verify both ranks HAD committed right before the simulated failure.
                assert_eq!(ranks.len(), 2);
                assert!(s0.host.has_committed_kv());
                assert!(s1.host.has_committed_kv());
                bail!("simulated post-attach_kv construction failure")
            },
        )
        .err()
        .expect("post-attach_kv failure must return Err");
        assert!(
            format!("{post_err:#}").contains("simulated post-attach_kv"),
            "{post_err:#}"
        );
        assert!(
            !s0.host.has_committed_kv(),
            "rank 0 KV arena must be released on post-commit error"
        );
        assert!(
            !s1.host.has_committed_kv(),
            "rank 1 KV arena must be released on post-commit error"
        );
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);

        // 3. Subsequent retry MUST succeed cleanly without "owner Kv already committed"!
        let engine = HostTier::build_spark_with_probe_and_driver(
            &ok_probes,
            &peers,
            REMOTE_ARENA_THP_BYTES,
            Arc::clone(&initiator),
            vec![dev_region],
        )
        .expect("retry after post-commit KV release must succeed");
        assert!(s0.host.has_committed_kv());
        assert!(s1.host.has_committed_kv());
        drop(engine);
        drop(s0);
        drop(s1);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);
    }

    #[test]
    fn host_tier_spark_refuses_unowned_raw_buffers_fail_closed() -> Result<()> {
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let raw_buf = CuteafdDeviceBuffer {
            ptr: REMOTE_ARENA_DMABUF_ALIGN as *mut std::ffi::c_void,
            bytes: REMOTE_ARENA_DMABUF_ALIGN,
            device_id: 0,
            ..Default::default()
        };
        let err = unsafe {
            HostTier::build(
                HostCachePlacementMode::Spark,
                &library,
                &[raw_buf],
                Vec::new(),
                Vec::new(),
                None,
            )
        }
        .err()
        .expect("Spark HostTier::build must reject unowned raw buffers");
        assert!(
            format!("{err:#}").contains("not unowned raw buffers"),
            "unexpected error: {err:#}"
        );
        Ok(())
    }

    #[test]
    fn host_tier_spark_kv_commit_records_reconciliation_owners_and_clears_on_drop() {
        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let fabric = MockControlFabric::new();
        let s0 = LoopbackSparkControlServer::spawn_serial(Arc::new(SparkRemoteArenaHost::new(
            0,
            7201,
            fabric.responder_driver(0, false),
            None,
        )));
        let s1 = LoopbackSparkControlServer::spawn_serial(Arc::new(SparkRemoteArenaHost::new(
            1,
            7202,
            fabric.responder_driver(1, false),
            None,
        )));
        let initiator = fabric.initiator_driver();
        let peers = vec![
            SparkControlPeer { rank: 0, addr: s0.addr, worker_session_id: 7201 },
            SparkControlPeer { rank: 1, addr: s1.addr, worker_session_id: 7202 },
        ];
        let dev_region = RegisteredDeviceRegion {
            buffer: CuteafdDeviceBuffer {
                ptr: 0x30_0000 as *mut std::ffi::c_void,
                bytes: 256 * 1024,
                device_id: 0,
                flags: 0,
            },
            read_landing_region: 1,
            write_source_region: 1,
        };
        let ok_probes = vec![make_probe(0, true, 100)];
        let engine = HostTier::build_spark_with_probe_and_driver(
            &ok_probes,
            &peers,
            2 * REMOTE_ARENA_THP_BYTES,
            Arc::clone(&initiator),
            vec![dev_region],
        )
        .expect("Spark HostTier KV commit must succeed");

        let live = crate::shared::memory_report::reconcile::snapshot_remote_arenas_for_test();
        for rank in [0u32, 1u32] {
            let (acct, reg_allocs) = live
                .get(&rank)
                .copied()
                .unwrap_or_else(|| panic!("missing post-RACT KV telemetry for spark{rank}"));
            assert_eq!(acct.kv_bytes, (2 * REMOTE_ARENA_THP_BYTES) as u64);
            assert_eq!(acct.engram_bytes, 0);
            assert!(acct.registration_bytes > 0);
            assert_eq!(acct.other_bytes(), 0);
            assert_eq!(reg_allocs, 1);
        }

        // Dropping the engine retires its post-RACT KV reconciliation owners cleanly.
        drop(engine);
        let after = crate::shared::memory_report::reconcile::snapshot_remote_arenas_for_test();
        assert!(!after.contains_key(&0));
        assert!(!after.contains_key(&1));
        drop(s0);
        drop(s1);
    }

    /// Review #3043 `[IMPORTANT] 2`: `HostTier::build_spark_outcome_with_probe_and_driver` returns
    /// `DeclinedAndReleased` ONLY after confirmed all-rank Spark KV cleanup (refused THP on a rank
    /// or post-commit assembly failure), and returns `Fatal` when Spark cleanup cannot be confirmed
    /// (unreachable peer) so `HOST_CACHE_PLACEMENT=auto` never swallows an uncleaned Spark commit.
    #[test]
    fn host_tier_spark_outcome_confirms_cleanup_and_fails_closed_when_unconfirmed() {
        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let fabric = MockControlFabric::new();
        let s0 = LoopbackSparkControlServer::spawn_serial(Arc::new(SparkRemoteArenaHost::new(
            0,
            7301,
            fabric.responder_driver(0, false),
            None,
        )));
        let s1_refuse = LoopbackSparkControlServer::spawn_serial(Arc::new(
            SparkRemoteArenaHost::new(1, 7302, fabric.responder_driver(1, true), None),
        ));
        let initiator = fabric.initiator_driver();
        let ok_probes = [make_probe(0, true, 100)];
        let dev_region = RegisteredDeviceRegion {
            buffer: CuteafdDeviceBuffer {
                ptr: 0x40_0000 as *mut std::ffi::c_void,
                bytes: 256 * 1024,
                device_id: 0,
                flags: 0,
            },
            read_landing_region: 1,
            write_source_region: 1,
        };

        // 1. Rank 1 refuses THP during Phase 1 -> Phase 1 aborts rank 0, all-rank release confirms
        //    0 Spark KV arenas committed -> `DeclinedAndReleased`.
        let refuse_peers = vec![
            SparkControlPeer { rank: 0, addr: s0.addr, worker_session_id: 7301 },
            SparkControlPeer { rank: 1, addr: s1_refuse.addr, worker_session_id: 7302 },
        ];
        match HostTier::build_spark_outcome_with_probe_and_driver(
            &ok_probes,
            &refuse_peers,
            REMOTE_ARENA_THP_BYTES,
            Arc::clone(&initiator),
            vec![dev_region],
        ) {
            SparkKvAttachOutcome::DeclinedAndReleased { reason } => {
                assert!(reason.contains("two-phase Spark remote-arena/kv attachment failed"), "{reason}");
            }
            SparkKvAttachOutcome::Attached(_) => panic!("expected DeclinedAndReleased, got Attached"),
            SparkKvAttachOutcome::Fatal(err) => panic!("expected DeclinedAndReleased, got Fatal: {err:#}"),
        }
        assert!(!s0.host.has_committed_kv());
        assert!(!s1_refuse.host.has_committed_kv());
        assert_eq!(fabric.live_remote_mr_count(), 0);
        assert_eq!(fabric.live_responder_qp_sets(), 0);

        // 2. Unreachable peer (closed port) -> cleanup confirmation cannot reach rank 1 -> `Fatal`.
        let dead_addr = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap()
        };
        let dead_peers = vec![
            SparkControlPeer { rank: 0, addr: s0.addr, worker_session_id: 7301 },
            SparkControlPeer { rank: 1, addr: dead_addr, worker_session_id: 7303 },
        ];
        match HostTier::build_spark_outcome_with_probe_and_driver(
            &ok_probes,
            &dead_peers,
            REMOTE_ARENA_THP_BYTES,
            Arc::clone(&initiator),
            vec![dev_region],
        ) {
            SparkKvAttachOutcome::Fatal(err) => {
                assert!(
                    format!("{err:#}").contains("incomplete Spark KV cleanup confirmation"),
                    "unexpected Fatal error: {err:#}"
                );
            }
            SparkKvAttachOutcome::DeclinedAndReleased { reason } => {
                panic!("unreachable peer MUST NOT return DeclinedAndReleased: {reason}");
            }
            SparkKvAttachOutcome::Attached(_) => panic!("unreachable peer cannot attach"),
        }
        assert!(!s0.host.has_committed_kv());

        // 3. Coordinator-side pre-Spark setup error (e.g. second GPU landing probe / dma-buf
        //    registration fails BEFORE any Spark rank is contacted) -> `DeclinedAndReleased` so
        //    `auto` falls back cleanly to `Off`, while explicit `build_spark_with_probe_and_driver`
        //    still fails closed!
        let bad_probes = [make_probe(0, false, 100)];
        match HostTier::build_spark_outcome_with_probe_and_driver(
            &bad_probes,
            &refuse_peers,
            REMOTE_ARENA_THP_BYTES,
            Arc::clone(&initiator),
            vec![dev_region],
        ) {
            SparkKvAttachOutcome::DeclinedAndReleased { reason } => {
                assert!(
                    reason.contains("coordinator setup failed before contacting Sparks")
                        && reason.contains("failed RemoteArena GPUDirect dma-buf landing probe"),
                    "unexpected pre-Spark decline reason: {reason}"
                );
            }
            SparkKvAttachOutcome::Attached(_) => panic!("unusable landing probe cannot attach"),
            SparkKvAttachOutcome::Fatal(err) => {
                panic!("pre-Spark setup error should return DeclinedAndReleased, got Fatal: {err:#}")
            }
        }
        assert!(
            HostTier::build_spark_with_probe_and_driver(
                &bad_probes,
                &refuse_peers,
                REMOTE_ARENA_THP_BYTES,
                Arc::clone(&initiator),
                vec![dev_region],
            )
            .is_err(),
            "explicit spark path must still fail closed on pre-Spark setup error"
        );
        assert!(!s0.host.has_committed_kv());
        assert!(!s1_refuse.host.has_committed_kv());

        drop(s0);
        drop(s1_refuse);
    }

    #[test]
    fn host_tier_spark_derives_read_pacing_from_coordinator_and_responder_port_rates() {
        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let fabric = MockControlFabric::new();
        let initiator = fabric.initiator_driver();
        let mut backing = vec![0u8; 4 << 20];
        let base_ptr = backing.as_mut_ptr() as usize;
        let aligned = (base_ptr + REMOTE_ARENA_DMABUF_ALIGN - 1) & !(REMOTE_ARENA_DMABUF_ALIGN - 1);
        let region_bytes = 2 << 20;
        let mr = unsafe {
            fabric.register_local_raw(
                aligned as *mut std::ffi::c_void,
                region_bytes,
                RemoteArenaAccess::COORDINATOR_LANDING,
            )
        };
        let dev_region = RegisteredDeviceRegion {
            buffer: CuteafdDeviceBuffer {
                ptr: aligned as *mut std::ffi::c_void,
                bytes: region_bytes,
                device_id: 0,
                flags: 0,
            },
            read_landing_region: mr.region,
            write_source_region: mr.region,
        };

        // 4 ranks advertising 100 Gb/s each -> 200G coordinator derives 1 rank; 400G derives 3;
        // missing local or peer rate falls back to DEFAULT_READ_PACING (3).
        let mut servers = Vec::new();
        let mut peers = Vec::new();
        for rank in 0..4usize {
            fabric.set_responder_port_rate_mbps(rank, Some(100_000));
            let host = Arc::new(SparkRemoteArenaHost::new(
                rank,
                7400 + rank as u64,
                fabric.responder_driver(rank, false),
                None,
            ));
            let srv = LoopbackSparkControlServer::spawn_serial(host);
            peers.push(SparkControlPeer {
                rank,
                addr: srv.addr,
                worker_session_id: 7400 + rank as u64,
            });
            servers.push(srv);
        }
        let client = RemoteArenaClusterClient::new(Arc::clone(&initiator));

        // 200 Gb/s coordinator + 4x 100 Gb/s Sparks -> 1 concurrent reading rank.
        let engine_200g = match attach_spark_kv_outcome(
            &client,
            &peers,
            REMOTE_ARENA_THP_BYTES,
            Some(200_000),
            |ranks| RemoteArenaCopyEngine::from_registered(vec![dev_region], Vec::new(), Vec::new(), ranks),
        ) {
            SparkKvAttachOutcome::Attached(engine) => engine,
            SparkKvAttachOutcome::DeclinedAndReleased { reason } => panic!("unexpected decline: {reason}"),
            SparkKvAttachOutcome::Fatal(err) => panic!("unexpected fatal: {err:#}"),
        };
        assert_eq!(engine_200g.read_pacing().max_concurrent_read_ranks, 1);
        drop(engine_200g);
        client
            .release_owner_with_deadline(&peers, RemoteArenaOwner::Kv, "reset", POST_COMMIT_RELEASE_DEADLINE)
            .unwrap();

        // 400 Gb/s coordinator + 4x 100 Gb/s Sparks -> 3 concurrent reading ranks.
        let engine_400g = match attach_spark_kv_outcome(
            &client,
            &peers,
            REMOTE_ARENA_THP_BYTES,
            Some(400_000),
            |ranks| RemoteArenaCopyEngine::from_registered(vec![dev_region], Vec::new(), Vec::new(), ranks),
        ) {
            SparkKvAttachOutcome::Attached(engine) => engine,
            SparkKvAttachOutcome::DeclinedAndReleased { reason } => panic!("unexpected decline: {reason}"),
            SparkKvAttachOutcome::Fatal(err) => panic!("unexpected fatal: {err:#}"),
        };
        assert_eq!(engine_400g.read_pacing().max_concurrent_read_ranks, 3);
        drop(engine_400g);
        client
            .release_owner_with_deadline(&peers, RemoteArenaOwner::Kv, "reset", POST_COMMIT_RELEASE_DEADLINE)
            .unwrap();

        // Rank 2 drops its rate report -> falls back cleanly to DEFAULT_READ_PACING (3).
        fabric.set_responder_port_rate_mbps(2, None);
        let engine_partial = match attach_spark_kv_outcome(
            &client,
            &peers,
            REMOTE_ARENA_THP_BYTES,
            Some(200_000),
            |ranks| RemoteArenaCopyEngine::from_registered(vec![dev_region], Vec::new(), Vec::new(), ranks),
        ) {
            SparkKvAttachOutcome::Attached(engine) => engine,
            SparkKvAttachOutcome::DeclinedAndReleased { reason } => panic!("unexpected decline: {reason}"),
            SparkKvAttachOutcome::Fatal(err) => panic!("unexpected fatal: {err:#}"),
        };
        assert_eq!(
            engine_partial.read_pacing(),
            crate::shared::prefix::remote_copy::DEFAULT_READ_PACING
        );
        drop(engine_partial);
        drop(servers);
    }
}
