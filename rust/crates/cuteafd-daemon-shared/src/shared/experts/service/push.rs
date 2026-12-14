//! Namespace-required EXL3 startup transaction; GPU owners stay on the worker thread.
#[cfg(test)]
mod tests;
use crate::shared::memory::Tag;
use super::{LoadPath, NativeExpertServiceConfig, SparkAdmissionBudget};
use crate::shared::{experts::{exl3::Exl3Weights, layer::ExpertLoadBudget}, memory::{
    device::Device, push_consumer, push_exl3::RankPlan, push_initialize,
    weight_arena::{ExpectedCoverage, LoadingArena},
}};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{push_ring::{RegisteredRing, DEFAULT_SLOT_BYTES, DEFAULT_SLOTS}, NativeLibrary};
use cuteafd_loader::{push_load::{JoinArgs, PushClient}, OfficialV41Catalog};
use cuteafd_transport::worker_selection::push::{self, Offer};
use std::{net::TcpStream, os::fd::AsRawFd, rc::Rc};

pub(super) fn load<'a>(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
    config: &NativeExpertServiceConfig, layers: &[usize], budgets: &[ExpertLoadBudget],
    resident: usize, admitted: &SparkAdmissionBudget, stream: &mut TcpStream)
    -> Result<Option<Vec<Exl3Weights<'a>>>> {
    let Some(((plan, checked), credentials)) = plan_offer(&config.snapshot, stream, |root, host| {
        let plan = RankPlan::new(catalog, layers, config.world, config.rank, resident)?;
        let checked = plan.checked(catalog, &root, config.world, config.rank)?;
        ensure!(checked.plan.files.iter().all(|file| cuteafd_loader::push_load::is_push_shard(&root.join(file))),
            "push source is not a SparkNest shard");
        let host_budget = budgets.iter().map(|b| b.read_scratch_bytes).max().unwrap_or(0);
        let headroom = super::spark_runtime_headroom(config, cuteafd_core::expert_geometry(), plan.layout.bytes())?;
        let pack_scratch = plan.residencies.iter().map(|r| r.packing_scratch_bytes()).max().unwrap_or(0);
        // Startup packing finishes and frees the one projection scratch before
        // executing any runtime waves, so it shares the admitted runtime headroom.
        ensure!(pack_scratch <= headroom, "Ergo packed transform exceeds admitted startup headroom");
        let peak = load_peak(plan.layout.bytes(), plan.validation.bytes(), host_budget, headroom)?;
        let available = admit(library, config.rank, admitted, plan.layout.bytes(), headroom, peak)?;
        tracing::info!(rank = config.rank, resident_bytes = plan.layout.bytes(),
            ring_bytes = DEFAULT_SLOTS * DEFAULT_SLOT_BYTES, validation_bytes = plan.validation.bytes(),
            headroom_bytes = headroom, load_peak_bytes = peak, available_bytes = available,
            "Spark push admitted independent ring and validation host memory");
        let offer = Offer { rank: config.rank, host: host.into(), arena_bytes: plan.layout.logical_bytes() as u64,
            placement: plan.placement.clone() };
        Ok(((plan, checked), offer))
    })? else { return Ok(None); };
    required_receive(receive(library, plan, &checked, budgets, config.rank, &PushClient::default(), stream, credentials))
}

#[derive(Debug, thiserror::Error)]
#[error("Spark {phase} panicked: {message}")]
pub(super) struct StartupPanic {
    phase: &'static str,
    message: String,
}

pub(super) fn catch_startup<T>(phase: &'static str, work: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|payload| {
        let message = payload.downcast_ref::<String>().cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|value| (*value).to_owned()))
            .unwrap_or_else(|| "non-string panic payload".into());
        Err(StartupPanic { phase, message }.into())
    })
}

/// Decline before returning a startup error, so other ranks leave Begin cleanly.
/// No allocation occurs for snapshots outside a SparkNest namespace.
pub(super) fn plan_offer<T>(snapshot: &std::path::Path, stream: &mut TcpStream,
    plan: impl FnOnce(&std::path::Path, &str) -> Result<(T, Offer)>)
    -> Result<Option<(T, cuteafd_loader::push_load::Credentials)>> {
    plan_offer_namespace(snapshot, stream, cuteafd_loader::push_load::namespace(snapshot), plan)
}

fn plan_offer_namespace<T>(snapshot: &std::path::Path, stream: &mut TcpStream,
    namespace: std::io::Result<(std::path::PathBuf, String)>,
    plan: impl FnOnce(&std::path::Path, &str) -> Result<(T, Offer)>)
    -> Result<Option<(T, cuteafd_loader::push_load::Credentials)>> {
    use crate::shared::experts::rtx::push::{PushPolicy, PushStartupError};
    let planned = catch_startup("push planning", || -> Result<_> {
        match namespace {
            Ok((root, host)) => PushPolicy::Required.plan(|| plan(&root, &host)).map_err(Into::into),
            Err(error) => {
                PushPolicy::from_namespace(snapshot, Err(error))?;
                Ok(None)
            }
        }
    });
    let offer = match &planned {
        Ok(Some((_, offer))) => Ok(offer.clone()),
        Ok(None) => Err("snapshot is not a SparkNest namespace".into()),
        Err(error) => Err(format!("{error:#}")),
    };
    let begin = push::offer_with(stream, offer).map_err(PushStartupError::Delivery)?;
    let Some((planned, _)) = planned? else { return Ok(None); };
    match begin {
        push::Begin::Join(credentials) => Ok(Some((planned, credentials))),
        push::Begin::Declined(cause) => Err(PushStartupError::Uncommitted(Some(cause)).into()),
    }
}

/// Receive routines return only after the whole group commits or drains.
pub(super) fn required_receive<T>(received: Result<Option<T>>) -> Result<Option<T>> {
    crate::shared::experts::rtx::push::PushPolicy::Required.committed(received).map_err(Into::into)
}

// Push and mount are alternative loaders. Charge the actual push transient,
// not the mount loader's pinned staging, against the unified host/device pool.
pub(super) fn load_peak(resident: usize, validation: usize, validation_budget: usize,
    headroom: usize) -> Result<usize> {
    ensure!(validation <= validation_budget,
        "push validation needs {validation} bytes but only {validation_budget} bytes of read scratch are admitted");
    DEFAULT_SLOTS.checked_mul(DEFAULT_SLOT_BYTES)
        .and_then(|ring| resident.checked_add(ring))
        .and_then(|bytes| bytes.checked_add(validation))
        .and_then(|bytes| bytes.checked_add(headroom))
        .context("Spark push load peak overflow")
}

/// Push-path worker admission, run while planning the offer so a refusal
/// declines the group before any rank allocates. The serve peak is the
/// mount path's serving owners over the arena this push lands.
pub(super) fn admit(library: &NativeLibrary, rank: usize, admitted: &SparkAdmissionBudget,
    resident: usize, headroom: usize, load_peak: usize) -> Result<usize> {
    super::admit_worker_peak(library, rank, LoadPath::Push, load_peak,
        admitted.serve_peak_for(resident, headroom)?)
}

/// Published, coverage-verified Spark host arena holding Remote Engram rows after the single
/// SparkNest host-push pass commits (Decision #163).
///
/// Retained by the Spark worker for the lifetime of serving (both normal expert serving
/// and empty-selection workers); never constructed on partial delivery or pass abort.
pub struct PublishedRemoteEngramArena {
    backing: crate::shared::memory::push_host_arena::HostArenaBacking,
    delivered_bytes: u64,
    passes_committed: usize,
}

impl PublishedRemoteEngramArena {
    pub fn arena_bytes(&self) -> usize {
        self.backing.len()
    }

    pub fn delivered_bytes(&self) -> u64 {
        self.delivered_bytes
    }

    pub fn passes_committed(&self) -> usize {
        self.passes_committed
    }

    pub fn into_thp_arena(self) -> Result<cuteafd_ffi::thp_arena::ThpHostArena> {
        self.backing.into_thp()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn as_slice(&self) -> &[u8] {
        self.backing.as_slice()
    }
}

/// Allocates the Spark Remote Engram host arena backing using the Spark RemoteArena THP policy
/// (`ThpAllocationPolicy::SparkBestEffort`), which still fails closed on THP `[never]` or
/// headroom/`RLIMIT_MEMLOCK` shortfalls while using chunked best-effort `MADV_COLLAPSE` on
/// fragmented UMA Sparks.
pub fn allocate_remote_engram_host_arena_with_system(
    bytes: usize,
    sys: &dyn cuteafd_ffi::thp_arena::ThpSystem,
) -> Result<crate::shared::memory::push_host_arena::HostArenaBacking> {
    use crate::shared::memory::push_host_arena::HostArenaBacking;
    use cuteafd_core::remote_arena::RemoteArenaOwner;

    let thp = cuteafd_ffi::thp_arena::ThpHostArena::allocate_spark_remote_arena_with_system(
        RemoteArenaOwner::Engram.tag(),
        bytes,
        sys,
    )
    .context("allocate 2 MiB THP Spark host arena for Remote Engram push")?;
    HostArenaBacking::from_thp(thp)
}

/// Settled Spark-side outcome of Remote Engram host-arena push prior to `ModelAdmissionResponse`.
///
/// Returned by [`load_remote_engram_host_arena`] and [`receive_remote_engram_host_arena_passes_with`]
/// so any coordinated push-group decline or pass abort unmaps every sibling arena and lets the
/// worker acknowledge `ModelAdmissionResponse { remote_engram: Declined { reason } }` cleanly
/// without killing the worker process (Item #570 / Review `#1714 (1)`).
pub enum RemoteEngramPushOutcome<T = PublishedRemoteEngramArena> {
    Accepted {
        arena: T,
        arena_bytes: usize,
        delivered_bytes: u64,
        passes_committed: usize,
    },
    Declined {
        reason: String,
    },
}

/// Outcome of one host-arena push pass after whole-group `Commit { success }` settlement.
pub enum HostArenaPassOutcome<T> {
    Committed(T),
    Aborted { own_error: Option<String> },
}

fn decline_before_offer(
    stream: &mut TcpStream,
    error: anyhow::Error,
) -> Result<String> {
    use crate::shared::experts::rtx::push::PushStartupError;

    let reason = format!("{error:#}");
    tracing::warn!(%reason, "Spark Remote Engram host-arena push declining before offer");
    match push::offer_with(stream, Err(reason)).map_err(PushStartupError::Delivery)? {
        push::Begin::Declined(cause) => Ok(cause),
        push::Begin::Join(_) => anyhow::bail!(
            "coordinator sent push Begin::Join after Spark rank declined Remote Engram offer"
        ),
    }
}

/// Receives the single contiguous SparkNest host-arena push pass (`Interleaved` directly or
/// `PairedBlocks` followed by multi-core in-place block interleave) for Remote Engram into a
/// 2 MiB THP Spark host arena, verifying per-rank delivered bytes, interleaving if paired, AND
/// converting to [`cuteafd_ffi::thp_arena::ThpHostArena`] INSIDE the push pass before
/// `Frame::Completed` and before `ModelAdmissionResponse` ack (Decision #163, Item #570,
/// Review `#1714 (1)`).
///
/// Any pre-offer catalog/planning/THP allocation error, sibling decline, pass abort, delivered-byte
/// mismatch, interleave error, or THP conversion failure settles the push group cleanly, unmaps
/// every rank's arena immediately, and returns `Ok(RemoteEngramPushOutcome::Declined { reason })`.
/// Returns `Err` only for unrecoverable control-stream framing/transport or failed-drain errors.
pub(super) fn load_remote_engram_host_arena(
    library: &NativeLibrary,
    config: &NativeExpertServiceConfig,
    remote_engram: cuteafd_transport::worker_selection::RemoteEngramSelection,
    stream: &mut TcpStream,
) -> Result<RemoteEngramPushOutcome<cuteafd_ffi::thp_arena::ThpHostArena>> {
    use cuteafd_core::remote_arena::EngramColumnMap;
    use cuteafd_loader::push_load::builder::EngramLayerSource;

    ensure!(
        remote_engram.push_host_arena,
        "load_remote_engram_host_arena called when push_host_arena is false"
    );
    let prepared = (|| -> Result<_> {
        let engram_catalog = cuteafd_loader::read_official_v41_engram_catalog(&config.snapshot)
            .context("read V4.1 Engram header inventory for Spark host-arena push")?;
        let layers = EngramLayerSource::from_v41_catalog(&engram_catalog)
            .context("extract V4.1 Engram layer sources for Spark host-arena push")?;
        ensure!(
            !layers.is_empty() && layers[0].encoding().row_bytes() == remote_engram.row_bytes as usize,
            "Spark Engram checkpoint row width differs from coordinator selection ({} B)",
            remote_engram.row_bytes
        );
        let column_map = EngramColumnMap::for_v41(remote_engram.row_bytes as usize, config.world)?;
        Ok((layers, column_map))
    })();
    let (layers, column_map) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => {
            let cause = decline_before_offer(stream, error)?;
            return Ok(RemoteEngramPushOutcome::Declined { reason: cause });
        }
    };
    receive_remote_engram_host_arena_passes_with(
        library,
        &config.snapshot,
        cuteafd_loader::push_load::namespace(&config.snapshot),
        cuteafd_loader::push_load::is_push_shard,
        &column_map,
        &layers,
        config.rank,
        |bytes| {
            allocate_remote_engram_host_arena_with_system(
                bytes,
                &cuteafd_ffi::thp_arena::LinuxThpSystem,
            )
        },
        crate::shared::memory::push_host_arena::HostArenaBacking::into_thp,
        &PushClient::default(),
        stream,
        DEFAULT_SLOTS,
        DEFAULT_SLOT_BYTES,
    )
}

fn default_engram_load_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(8, usize::from)
        .clamp(1, cuteafd_loader::push_load::builder::ENGRAM_MAX_LOAD_THREADS)
}

/// Reads this Spark rank's assigned Remote Engram columns directly in parallel from the local/NFS
/// checkpoint mount into a 2 MiB THP host arena (zero coordinator data-plane involvement).
///
/// - Missing, unreadable, or truncated Engram shards fail closed (`Err`) naming the exact shard
///   path BEFORE any 2 MiB THP allocation occurs (matching the expert loader's fail-closed
///   contract).
/// - THP / headroom / `RLIMIT_MEMLOCK` allocation refusal returns
///   `Ok(RemoteEngramPushOutcome::Declined { reason })` with `0` bytes retained so
///   `ENGRAM_PLACEMENT=auto` can cleanly fall back to mapped-only local Engram while
///   `ENGRAM_PLACEMENT=spark` fails closed.
pub(super) fn load_remote_engram_local_mount(
    config: &NativeExpertServiceConfig,
    remote_engram: cuteafd_transport::worker_selection::RemoteEngramSelection,
) -> Result<RemoteEngramPushOutcome<cuteafd_ffi::thp_arena::ThpHostArena>> {
    use cuteafd_core::remote_arena::EngramColumnMap;
    use cuteafd_loader::push_load::builder::EngramLayerSource;

    ensure!(
        !remote_engram.push_host_arena,
        "load_remote_engram_local_mount called when push_host_arena is true"
    );
    let engram_catalog = cuteafd_loader::read_official_v41_engram_catalog(&config.snapshot)
        .context("read V4.1 Engram header inventory for Spark local-mount load")?;
    let layers = EngramLayerSource::from_v41_catalog(&engram_catalog)
        .context("extract V4.1 Engram layer sources for Spark local-mount load")?;
    ensure!(
        !layers.is_empty() && layers[0].encoding().row_bytes() == remote_engram.row_bytes as usize,
        "Spark Engram checkpoint row width differs from coordinator selection ({} B)",
        remote_engram.row_bytes
    );
    let column_map = EngramColumnMap::for_v41(remote_engram.row_bytes as usize, config.world)?;
    load_remote_engram_local_mount_with(
        &column_map,
        &layers,
        config.rank,
        |bytes| {
            allocate_remote_engram_host_arena_with_system(
                bytes,
                &cuteafd_ffi::thp_arena::LinuxThpSystem,
            )
        },
        crate::shared::memory::push_host_arena::HostArenaBacking::into_thp,
        default_engram_load_threads(),
    )
}

/// Injectable core of [`load_remote_engram_local_mount`] shared by production and deterministic CPU
/// unit tests.
pub fn load_remote_engram_local_mount_with<T>(
    column_map: &cuteafd_core::remote_arena::EngramColumnMap,
    layers: &[cuteafd_loader::push_load::builder::EngramLayerSource],
    rank_id: usize,
    allocate: impl FnOnce(usize) -> Result<crate::shared::memory::push_host_arena::HostArenaBacking>,
    finalize_arena: impl FnOnce(crate::shared::memory::push_host_arena::HostArenaBacking) -> Result<T>,
    worker_threads: usize,
) -> Result<RemoteEngramPushOutcome<T>> {
    use cuteafd_loader::push_load::builder::{
        load_rank_engram_from_opened_shards, open_and_validate_rank_engram_shards,
    };

    let total_started = std::time::Instant::now();
    let arena_bytes_usize = column_map.per_rank_arena_bytes();
    let arena_bytes = arena_bytes_usize as u64;
    let rank_used_bytes = column_map
        .rank_used_bytes(rank_id)
        .with_context(|| format!("Spark rank {rank_id} outside Engram column map"))?;
    let interleaved = layers.first().is_some_and(|l| l.is_interleaved());

    // Validate & open every required shard BEFORE allocating THP so missing/unreadable/truncated
    // shards fail closed immediately by exact shard path with zero allocated arena bytes.
    let open_started = std::time::Instant::now();
    let opened = open_and_validate_rank_engram_shards(column_map, layers, rank_id)
        .with_context(|| format!("Spark rank {rank_id} failed to open required Engram shards"))?;
    let open_ms = open_started.elapsed().as_millis() as u64;

    let mut backing = match allocate(arena_bytes_usize) {
        Ok(backing) => backing,
        Err(error) => {
            let reason = format!("{error:#}");
            tracing::warn!(
                rank = rank_id,
                arena_bytes,
                %reason,
                "Spark Remote Engram local-mount THP arena allocation declined"
            );
            return Ok(RemoteEngramPushOutcome::Declined { reason });
        }
    };
    ensure!(
        backing.len() as u64 == arena_bytes,
        "Spark rank {rank_id} host arena length {} B differs from planned {arena_bytes} B",
        backing.len()
    );

    let read_started = std::time::Instant::now();
    let stats = load_rank_engram_from_opened_shards(
        backing.as_mut_slice(),
        column_map,
        layers,
        &opened,
        worker_threads,
    )
    .with_context(|| {
        format!("Spark rank {rank_id} failed reading Engram shards from local/NFS mount")
    })?;
    let bytes_loaded = stats.bytes;
    let read_interleave_elapsed = read_started.elapsed();
    ensure!(
        bytes_loaded == rank_used_bytes,
        "Spark rank {rank_id} local-mount Engram loaded {bytes_loaded} B differs from planned {rank_used_bytes} B"
    );

    let arena = finalize_arena(backing)?;
    let total_elapsed = total_started.elapsed();
    let gbps = if total_elapsed.as_secs_f64() > 0.0 {
        bytes_loaded as f64 / total_elapsed.as_secs_f64() / 1e9
    } else {
        0.0
    };
    tracing::info!(
        rank = rank_id,
        interleaved,
        delivered_bytes = bytes_loaded,
        rows = stats.rows,
        blocks = stats.blocks,
        arena_bytes,
        open_ms,
        read_interleave_ms = read_interleave_elapsed.as_millis() as u64,
        total_ms = total_elapsed.as_millis() as u64,
        gbps = format_args!("{gbps:.2}"),
        threads = stats.threads,
        "Spark Remote Engram host arena loaded in parallel from local/NFS mount"
    );
    Ok(RemoteEngramPushOutcome::Accepted {
        arena,
        arena_bytes: arena_bytes_usize,
        delivered_bytes: bytes_loaded,
        passes_committed: 1,
    })
}

/// Core single-pass Spark worker Remote Engram host-arena push receiver using a pre-allocated
/// backing (test convenience wrapper around [`receive_remote_engram_host_arena_passes_with`]).
#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
pub fn receive_remote_engram_host_arena_passes(
    library: &NativeLibrary,
    snapshot: &std::path::Path,
    namespace: std::io::Result<(std::path::PathBuf, String)>,
    is_push_shard: impl FnMut(&std::path::Path) -> bool,
    column_map: &cuteafd_core::remote_arena::EngramColumnMap,
    layers: &[cuteafd_loader::push_load::builder::EngramLayerSource],
    rank_id: usize,
    backing: crate::shared::memory::push_host_arena::HostArenaBacking,
    client: &PushClient,
    stream: &mut TcpStream,
    slots: usize,
    slot_bytes: usize,
) -> Result<RemoteEngramPushOutcome<PublishedRemoteEngramArena>> {
    match receive_remote_engram_host_arena_passes_with(
        library,
        snapshot,
        namespace,
        is_push_shard,
        column_map,
        layers,
        rank_id,
        move |_| Ok(backing),
        Ok,
        client,
        stream,
        slots,
        slot_bytes,
    )? {
        RemoteEngramPushOutcome::Accepted {
            arena,
            arena_bytes,
            delivered_bytes,
            passes_committed,
        } => Ok(RemoteEngramPushOutcome::Accepted {
            arena: PublishedRemoteEngramArena {
                backing: arena,
                delivered_bytes,
                passes_committed,
            },
            arena_bytes,
            delivered_bytes,
            passes_committed,
        }),
        RemoteEngramPushOutcome::Declined { reason } => {
            Ok(RemoteEngramPushOutcome::Declined { reason })
        }
    }
}

/// Atomic single-pass Spark worker Remote Engram host-arena push receiver with fallible pre-offer
/// allocation, parallel in-place block interleave (for paired checkpoints), and in-pass
/// finalization (Review `#1714 (1)`).
///
/// - Allocates the host arena inside the pre-offer fallible block so an OOM/THP failure sends
///   `Frame::Offer { offer: None, reason }` and settles the group cleanly across all siblings.
/// - Verifies `delivered_bytes == rank_used_bytes`, runs multi-core in-place block interleave for
///   `PairedBlocks` (zero-copy direct pass for `Interleaved`), AND runs `finalize_arena` (in
///   production: `HostArenaBacking::into_thp`) **inside the push pass BEFORE `Frame::Completed`**.
///   Any mismatch, interleave error, or finalization error reports `Completed { success: false }`,
///   triggering whole-group `Commit { success: false }` so EVERY rank drops/unmaps its arena
///   before `Drained` and settles as `RemoteEngramPushOutcome::Declined`.
#[allow(clippy::too_many_arguments)]
pub fn receive_remote_engram_host_arena_passes_with<T>(
    library: &NativeLibrary,
    snapshot: &std::path::Path,
    namespace: std::io::Result<(std::path::PathBuf, String)>,
    is_push_shard: impl FnMut(&std::path::Path) -> bool,
    column_map: &cuteafd_core::remote_arena::EngramColumnMap,
    layers: &[cuteafd_loader::push_load::builder::EngramLayerSource],
    rank_id: usize,
    allocate: impl FnOnce(usize) -> Result<crate::shared::memory::push_host_arena::HostArenaBacking>,
    finalize_arena: impl FnOnce(crate::shared::memory::push_host_arena::HostArenaBacking) -> Result<T>,
    client: &PushClient,
    stream: &mut TcpStream,
    slots: usize,
    slot_bytes: usize,
) -> Result<RemoteEngramPushOutcome<T>> {
    use crate::shared::experts::rtx::push::PushStartupError;
    use crate::shared::memory::push_host_arena::expected_coverages_for_passes;
    use cuteafd_loader::push_load::builder::{
        EngramLoadRoute, EngramPushPassKind, build_engram_host_push_plan,
        interleave_rank_paired_blocks_parallel, select_engram_load_route_with,
    };

    let arena_bytes_usize = column_map.per_rank_arena_bytes();
    let arena_bytes = arena_bytes_usize as u64;

    // Plan, validate the single contiguous pass, AND allocate the host arena before sending the
    // offer so any local planning or THP OOM failure sends `Offer { offer: None, reason }` and
    // settles the push group cleanly across every sibling rank (zero leaked arenas, zero killed
    // workers).
    let planned = (|| -> Result<_> {
        let rank_used_bytes = column_map
            .rank_used_bytes(rank_id)
            .with_context(|| format!("Spark rank {rank_id} outside Engram column map"))?;
        let rank_u32 = u32::try_from(rank_id)?;
        let route = select_engram_load_route_with(snapshot, layers, namespace, is_push_shard)
            .context("discover SparkNest namespace for Remote Engram host push")?;
        let EngramLoadRoute::SparkNestPush { mount, host } = route else {
            anyhow::bail!("Remote Engram snapshot is not pushable via SparkNest on rank {rank_id}");
        };
        let push_plan = build_engram_host_push_plan(&mount, column_map, layers)
            .context("build Spark worker Remote Engram host-push plan")?;
        let expected = expected_coverages_for_passes(
            &[&push_plan.plan],
            rank_u32,
            arena_bytes,
            rank_used_bytes,
        )?
        .into_iter()
        .next()
        .expect("single-pass coverage vec has exactly 1 entry");
        let backing = allocate(arena_bytes_usize)?;
        ensure!(
            backing.len() as u64 == arena_bytes,
            "Spark rank {rank_id} host arena length {} B differs from planned {arena_bytes} B",
            backing.len()
        );
        Ok((host, push_plan, expected, rank_used_bytes, backing))
    })();

    let (host, push_plan, expected, rank_used_bytes, backing) = match planned {
        Ok(planned) => planned,
        Err(error) => {
            let cause = decline_before_offer(stream, error)?;
            return Ok(RemoteEngramPushOutcome::Declined { reason: cause });
        }
    };

    let offer = Offer {
        rank: rank_id,
        host,
        arena_bytes,
        placement: Vec::new(),
    };
    let credentials = match push::offer_with(stream, Ok(offer))
        .map_err(PushStartupError::Delivery)?
    {
        push::Begin::Join(credentials) => credentials,
        push::Begin::Declined(cause) => {
            // Drop `backing` immediately so no partial or sibling arena escapes on decline.
            drop(backing);
            return Ok(RemoteEngramPushOutcome::Declined { reason: cause });
        }
    };

    let push_started = std::time::Instant::now();
    let pass_kind = push_plan.kind;
    let encoding = push_plan.encoding;
    let worker_threads = default_engram_load_threads();
    let pass_outcome = receive_host_arena_with_ring_and_finalize(
        library,
        backing,
        expected,
        rank_id,
        client,
        stream,
        credentials,
        slots,
        slot_bytes,
        |delivered| {
            let push_elapsed = push_started.elapsed();
            let delivered_bytes = delivered.delivered_bytes();
            ensure!(
                delivered_bytes == rank_used_bytes,
                "Spark rank {rank_id} Remote Engram delivered {delivered_bytes} B differs from planned {rank_used_bytes} B"
            );
            let mut backing = delivered.into_backing();
            let interleave_started = std::time::Instant::now();
            if let EngramPushPassKind::PairedBlocks { block_rows } = pass_kind {
                interleave_rank_paired_blocks_parallel(
                    backing.as_mut_slice(),
                    column_map,
                    rank_id,
                    encoding,
                    block_rows,
                    worker_threads,
                )
                .with_context(|| {
                    format!("Spark rank {rank_id} parallel in-place Engram interleave failed")
                })?;
            }
            let interleave_elapsed = interleave_started.elapsed();
            let finalized = finalize_arena(backing)?;
            let total_elapsed = push_started.elapsed();
            let push_gbps = if push_elapsed.as_secs_f64() > 0.0 {
                delivered_bytes as f64 / push_elapsed.as_secs_f64() / 1e9
            } else {
                0.0
            };
            let total_gbps = if total_elapsed.as_secs_f64() > 0.0 {
                delivered_bytes as f64 / total_elapsed.as_secs_f64() / 1e9
            } else {
                0.0
            };
            tracing::info!(
                rank = rank_id,
                kind = ?pass_kind,
                delivered_bytes,
                arena_bytes,
                push_ms = push_elapsed.as_millis() as u64,
                interleave_ms = interleave_elapsed.as_millis() as u64,
                total_ms = total_elapsed.as_millis() as u64,
                push_gbps = format_args!("{push_gbps:.2}"),
                total_gbps = format_args!("{total_gbps:.2}"),
                threads = worker_threads,
                "Spark Remote Engram host arena pushed, interleaved, and finalized"
            );
            Ok((finalized, delivered_bytes))
        },
    )?;

    match pass_outcome {
        HostArenaPassOutcome::Committed((arena, delivered_bytes)) => {
            Ok(RemoteEngramPushOutcome::Accepted {
                arena,
                arena_bytes: arena_bytes_usize,
                delivered_bytes,
                passes_committed: 1,
            })
        }
        HostArenaPassOutcome::Aborted { own_error } => {
            let reason = match own_error {
                Some(err) => format!(
                    "Spark rank {rank_id} Remote Engram host-push ({pass_kind:?}) failed before group commit: {err}",
                ),
                None => format!(
                    "Spark rank {rank_id} Remote Engram host-push ({pass_kind:?}) aborted/drained by group commit; arena unmapped",
                ),
            };
            Ok(RemoteEngramPushOutcome::Declined { reason })
        }
    }
}

/// Join a SparkNest host-arena push pass (e.g. Remote Engram into a Spark `ThpHostArena`),
/// verify complete disjoint coverage, and honor the whole-group commit/drain barrier (Decision #163).
///
/// Works identically for empty-selection ranks (`expected.bytes() == 0`), returning
/// `Ok(Some(DeliveredHostArena))` with `delivered_bytes == 0` once the group commits.
#[cfg(any(test, feature = "test-support"))]
pub fn receive_host_arena(
    library: &NativeLibrary,
    backing: crate::shared::memory::push_host_arena::HostArenaBacking,
    expected: ExpectedCoverage,
    rank_id: usize,
    client: &PushClient,
    stream: &mut TcpStream,
    credentials: cuteafd_loader::push_load::Credentials,
) -> Result<Option<crate::shared::memory::push_host_arena::DeliveredHostArena>> {
    receive_host_arena_with_ring(
        library,
        backing,
        expected,
        rank_id,
        client,
        stream,
        credentials,
        DEFAULT_SLOTS,
        DEFAULT_SLOT_BYTES,
    )
}

#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
pub fn receive_host_arena_with_ring(
    library: &NativeLibrary,
    backing: crate::shared::memory::push_host_arena::HostArenaBacking,
    expected: ExpectedCoverage,
    rank_id: usize,
    client: &PushClient,
    stream: &mut TcpStream,
    credentials: cuteafd_loader::push_load::Credentials,
    slots: usize,
    slot_bytes: usize,
) -> Result<Option<crate::shared::memory::push_host_arena::DeliveredHostArena>> {
    match receive_host_arena_with_ring_and_finalize(
        library,
        backing,
        expected,
        rank_id,
        client,
        stream,
        credentials,
        slots,
        slot_bytes,
        Ok,
    )? {
        HostArenaPassOutcome::Committed(delivered) => Ok(Some(delivered)),
        HostArenaPassOutcome::Aborted { .. } => Ok(None),
    }
}

/// Joins one host-arena push pass, consumes into `backing`, executes `finalize` BEFORE sending
/// `Frame::Completed`, and enforces whole-group `Commit` / `Drained` / `Mount` settlement so any
/// failure inside `finalize` (such as final-pass byte verification or `into_thp_arena`) aborts
/// and unmaps the arena on EVERY rank cleanly.
#[allow(clippy::too_many_arguments)]
pub fn receive_host_arena_with_ring_and_finalize<T>(
    library: &NativeLibrary,
    backing: crate::shared::memory::push_host_arena::HostArenaBacking,
    expected: ExpectedCoverage,
    rank_id: usize,
    client: &PushClient,
    stream: &mut TcpStream,
    credentials: cuteafd_loader::push_load::Credentials,
    slots: usize,
    slot_bytes: usize,
    finalize: impl FnOnce(crate::shared::memory::push_host_arena::DeliveredHostArena) -> Result<T>,
) -> Result<HostArenaPassOutcome<T>> {
    use crate::shared::memory::push_host_arena::HostArenaPushDestination;
    let cuteafd_loader::push_load::Credentials {
        group,
        token,
        rank: member,
    } = credentials;
    let device = Device {
        library,
        id: library.cuda_get_device()?,
    };
    let joined = (|| -> Result<_> {
        let destination = HostArenaPushDestination::new(device, backing, expected)?;
        let ring = RegisteredRing::new(
            library,
            slots,
            slot_bytes,
            Tag::staging("remote-arena/engram-push-ring"),
        )?;
        let rank = client.join(JoinArgs {
            group,
            token,
            rank: member,
            ring_fd: ring.fd().as_raw_fd(),
            slots: u32::try_from(ring.slots())?,
            slot_bytes: u32::try_from(ring.slot_bytes())?,
        })?;
        Ok((destination, ring, rank))
    })();
    push::joined_with(
        stream,
        joined
            .as_ref()
            .map(|_| ())
            .map_err(|error| format!("{error:#}")),
    )?;
    let candidate = joined.and_then(|(destination, ring, rank)| {
        let delivered = push_consumer::consume(device, destination, ring, rank, slots)?;
        finalize(delivered)
    });
    let own_error = candidate.as_ref().err().map(|error| format!("{error:#}"));
    if let Err(error) = &candidate {
        tracing::warn!(
            group,
            rank = rank_id,
            %error,
            "Spark host-arena push candidate rejected"
        );
    }
    if push::completed_with(
        stream,
        candidate
            .as_ref()
            .map(|_| ())
            .map_err(|error| format!("{error:#}")),
    )? {
        return Ok(HostArenaPassOutcome::Committed(candidate?));
    }
    drop(candidate);
    ensure!(
        !library.is_quarantined_after_failed_drain(),
        "failed push drain prevents safe startup cleanup"
    );
    push::drained(stream)?;
    Ok(HostArenaPassOutcome::Aborted { own_error })
}

/// Join, verify delivery coverage, build unpublished owners and wait for group commit.
pub(super) fn receive_arena<'a,T>(library: &'a NativeLibrary,
    layout: crate::shared::memory::weight_arena::ArenaLayout,
    checked: &cuteafd_loader::push_load::builder::CheckedPlan, rank_id: usize,
    client: &PushClient, stream: &mut TcpStream, credentials: cuteafd_loader::push_load::Credentials,
    tag: cuteafd_core::memory_layout::ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
    initialize: impl FnOnce(crate::shared::memory::weight_arena::DeliveredArena<'a>) -> Result<T>,
) -> Result<Option<T>> {
    let expected=ExpectedCoverage::from_plan(checked,u32::try_from(rank_id)?)?;
    receive_covered_arena(library,layout,expected,rank_id,client,stream,credentials,tag,initialize)
}

pub(super) fn receive_covered_arena<'a,T>(library: &'a NativeLibrary,
    layout: crate::shared::memory::weight_arena::ArenaLayout,
    expected: ExpectedCoverage, rank_id: usize,
    client: &PushClient, stream: &mut TcpStream, credentials: cuteafd_loader::push_load::Credentials,
    tag: cuteafd_core::memory_layout::ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
    initialize: impl FnOnce(crate::shared::memory::weight_arena::DeliveredArena<'a>) -> Result<T>,
) -> Result<Option<T>> {
    let cuteafd_loader::push_load::Credentials { group, token, rank: member } = credentials;
    let device = Device { library, id: library.cuda_get_device()? };
    let joined = (|| -> Result<_> {
        let arena = LoadingArena::new(device, layout, expected, tag)?;
        let ring = RegisteredRing::new(library, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES, Tag::staging("experts/spark-push-ring"))?;
        let rank = client.join(JoinArgs { group, token, rank: member, ring_fd: ring.fd().as_raw_fd(),
            slots: u32::try_from(ring.slots())?, slot_bytes: u32::try_from(ring.slot_bytes())? })?;
        Ok((arena, ring, rank))
    })();
    push::joined_with(stream, joined.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))?;
    let candidate = joined.and_then(|(arena, ring, rank)|
        initialize(push_consumer::consume(device, arena, ring, rank, DEFAULT_SLOTS)?));
    if let Err(error) = &candidate { tracing::warn!(group, rank = rank_id, %error, "Spark push candidate rejected"); }
    if push::completed_with(stream, candidate.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))? {
        return Ok(Some(candidate?));
    }
    drop(candidate);
    ensure!(!library.is_quarantined_after_failed_drain(), "failed push drain prevents safe startup cleanup");
    push::drained(stream)?;
    Ok(None)
}

fn receive<'a>(library: &'a NativeLibrary, plan: RankPlan,
    checked: &cuteafd_loader::push_load::builder::CheckedPlan, budgets: &[ExpertLoadBudget],
    rank_id: usize, client: &PushClient, stream: &mut TcpStream, credentials: cuteafd_loader::push_load::Credentials,
) -> Result<Option<Vec<Exl3Weights<'a>>>> {
    let cuteafd_loader::push_load::Credentials { group, token, rank: member } = credentials;
    tracing::info!(group, rank = rank_id, "Spark push rank joining load group");
    let device = Device { library, id: library.cuda_get_device()? };
    let joined = (|| -> Result<_> {
        let expected = ExpectedCoverage::from_plan(checked, u32::try_from(rank_id)?)?;
        let arena = LoadingArena::new(device, plan.layout.clone(), expected, cuteafd_core::memory_layout::ArenaTag::experts("experts/spark-exl3-push"))?;
        let ring = RegisteredRing::new(library, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES, Tag::staging("experts/spark-push-ring"))?;
        let rank = client.join(JoinArgs { group, token,
            rank: member, ring_fd: ring.fd().as_raw_fd(),
            slots: u32::try_from(ring.slots())?, slot_bytes: u32::try_from(ring.slot_bytes())? })?;
        Ok((arena, ring, rank))
    })();
    push::joined_with(stream, joined.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))?;
    let candidate = joined.and_then(|(arena, ring, rank)| {
        let delivered = push_consumer::consume(device, arena, ring, rank, DEFAULT_SLOTS)?;
        let initialize = plan.residencies.iter().enumerate().map(|(region, residency)|
            push_initialize::Layer::Exl3 { region, residency }).collect::<Vec<_>>();
        let pack_scratch = plan.residencies.iter().map(|r| r.packing_scratch_bytes()).max().unwrap_or(0);
        let ready = Rc::new(push_initialize::initialize(delivered, &initialize, Some(&plan.validation), pack_scratch)?);
        plan.residencies.into_iter().zip(budgets).enumerate().map(|(region, (layout, &budget))|
            Exl3Weights::from_push(ready.clone(), region, layout, budget)).collect::<Result<Vec<_>>>()
    });
    if let Err(error) = &candidate { tracing::warn!(group, rank = rank_id, %error, "Spark push candidate rejected"); }
    if push::completed_with(stream, candidate.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))? {
        let weights = candidate?;
        tracing::info!(group, rank = rank_id, layers = weights.len(), "Spark EXL3 push committed; publishing ready rank arena");
        return Ok(Some(weights));
    }
    // Drop every rank-arena reference before the drained acknowledgment. The
    // coordinator releases failed startup only after all ranks cross this barrier.
    drop(candidate);
    ensure!(!library.is_quarantined_after_failed_drain(), "failed push drain prevents safe startup cleanup");
    push::drained(stream)?;
    tracing::info!(group, rank = rank_id, "whole Spark push group discarded before startup failure");
    Ok(None)
}
