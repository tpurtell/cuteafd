//! Namespace-required EXL3 startup transaction; GPU owners stay on the worker thread.
#[cfg(test)]
pub(super) mod tests;
use crate::shared::memory::Tag;
use super::{LoadPath, NativeExpertServiceConfig, SparkAdmissionBudget};
use crate::shared::{experts::{exl3::Exl3Weights, layer::ExpertLoadBudget}, memory::{
    device::Device, push_consumer, push_exl3::RankPlan, push_initialize,
    weight_arena::{ExpectedCoverage, LoadingArena},
}};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{push_ring::{RegisteredRing, DEFAULT_SLOT_BYTES, DEFAULT_SLOTS}, NativeLibrary};
use cuteafd_loader_placement::{push_load::JoinArgs, push_load::PushClient, OfficialV41Catalog};
use cuteafd_transport::worker_selection::push::{self, Offer};
use std::{net::TcpStream, os::fd::AsRawFd, rc::Rc};

/// Include the delivery context and its cause. Stop at the I/O boundary
/// because peer reasons and malformed frames can contain arbitrary payloads.
pub(super) fn candidate_diagnostic(error: &anyhow::Error) -> String {
    let mut parts = Vec::new();
    for cause in error.chain() {
        if let Some(io) = cause.downcast_ref::<std::io::Error>() {
            parts.push(match cuteafd_loader_placement::push_load::peer_rejection_event(io) {
                Some(event) => event.to_owned(),
                None if io.raw_os_error().is_some() => io.to_string(),
                None => format!("push I/O {:?}", io.kind()),
            });
            break;
        }
        parts.push(cause.to_string());
    }
    parts.join(": ")
}

pub(super) fn load<'a>(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
    config: &NativeExpertServiceConfig, layers: &[usize], budgets: &[ExpertLoadBudget],
    resident: usize, admitted: &SparkAdmissionBudget, stream: &mut TcpStream)
    -> Result<Option<Vec<Exl3Weights<'a>>>> {
    let Some(((plan, checked), credentials)) = plan_offer(&config.snapshot, stream, |root, host| {
        let plan = RankPlan::new(catalog, layers, config.world, config.rank, resident)?;
        let checked = plan.checked(catalog, &root, config.world, config.rank)?;
        ensure!(checked.plan.files.iter().all(|file| cuteafd_loader_placement::push_load::is_push_shard(&root.join(file))),
            "push source is not a SparkNest shard");
        let host_budget = budgets.iter().map(|b| b.read_scratch_bytes).max().unwrap_or(0);
        let headroom = super::spark_runtime_headroom(config, cuteafd_core::expert_geometry(), plan.layout.bytes())?;
        let pack_scratch = plan.residencies.iter().map(|r| r.packing_scratch_bytes()).max().unwrap_or(0);
        // Startup packing finishes and frees the one projection scratch before
        // executing any runtime waves, so it shares the admitted runtime headroom.
        ensure!(pack_scratch <= headroom, "Ergo packed transform exceeds admitted startup headroom");
        let peak = load_peak(plan.layout.bytes(), plan.validation.bytes(), host_budget, headroom)?
            .max(admitted.startup_peak_for(plan.layout.bytes(), headroom)?);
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
    -> Result<Option<(T, cuteafd_loader_placement::push_load::Credentials)>> {
    plan_offer_namespace(snapshot, stream, cuteafd_loader_placement::push_load::namespace(snapshot), plan)
}

fn plan_offer_namespace<T>(snapshot: &std::path::Path, stream: &mut TcpStream,
    namespace: std::io::Result<(std::path::PathBuf, String)>,
    plan: impl FnOnce(&std::path::Path, &str) -> Result<(T, Offer)>)
    -> Result<Option<(T, cuteafd_loader_placement::push_load::Credentials)>> {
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

/// Coverage counts against the configured peak, but is already allocated when sampling UMA free bytes.
pub(super) fn live_load_peak(rank: usize, peak: usize, serve: usize, budget: usize, coverage: usize) -> Result<usize> {
    super::check_worker_peaks(rank, LoadPath::Push, peak, serve, budget)?;
    peak.checked_sub(coverage).context("push coverage exceeds load peak")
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

/// Dispatches on the checkpoint's detected family (`config.json`) to construct the Spark worker's
/// `(Vec<EngramLayerSource>, EngramColumnMap)` and validates **every** layer's exact `row_bytes()`
/// against `remote_engram.row_bytes` BEFORE any host arena allocation occurs (Item #954).
///
/// Shared by BOTH SparkNest host-arena push ([`load_remote_engram_host_arena`]) and Spark-local
/// parallel mount reading ([`load_remote_engram_local_mount`]) so a valid width paired with the
/// wrong checkpoint always fails closed identically on both paths.
pub(crate) fn prepare_remote_engram_sources(
    snapshot: &std::path::Path,
    remote_engram: cuteafd_transport::worker_selection::RemoteEngramSelection,
    world: usize,
) -> Result<(
    Vec<cuteafd_loader_placement::push_load::builder::EngramLayerSource>,
    cuteafd_core::remote_arena::EngramColumnMap,
)> {
    use cuteafd_core::remote_arena::{is_supported_engram_row_bytes, EngramColumnMap};
    use cuteafd_loader_placement::plan::checkpoint::header_policy::detect_family_id;
    use cuteafd_loader_placement::push_load::builder::EngramLayerSource;

    let requested_row_bytes = remote_engram.row_bytes as usize;
    ensure!(
        is_supported_engram_row_bytes(requested_row_bytes),
        "unsupported Remote Engram row width {requested_row_bytes} B in worker selection"
    );
    let config_path = snapshot.join("config.json");
    let config_text = std::fs::read_to_string(&config_path).with_context(|| {
        format!(
            "read checkpoint config {} for Remote Engram source dispatch",
            config_path.display()
        )
    })?;
    let config: serde_json::Value = serde_json::from_str(&config_text).with_context(|| {
        format!(
            "parse checkpoint config {} for Remote Engram source dispatch",
            config_path.display()
        )
    })?;
    let family = detect_family_id(&config).or_else(|| {
        match config.get("model_type").and_then(serde_json::Value::as_str) {
            Some("deepseek_v41") => Some("deepseek_v41"),
            Some("qwen4_exp") => Some("qwen4"),
            Some("qwen4_moe") => Some("qwen4_moe"),
            Some("hy_v4_flash") => Some("hy4_flash"),
            _ => None,
        }
    });
    let (layers, column_map) = match family {
        Some("deepseek_v41") => {
            let engram_catalog =
                cuteafd_loader_placement::read_official_v41_engram_catalog(snapshot)
                    .context("read V4.1 Engram header inventory for Spark Remote Engram load")?;
            let layers = EngramLayerSource::from_v41_catalog(&engram_catalog)
                .context("extract V4.1 Engram layer sources for Spark Remote Engram load")?;
            let column_map = EngramColumnMap::for_v41(requested_row_bytes, world)?;
            (layers, column_map)
        }
        Some("qwen4" | "qwen4_moe") => {
            let (column_map, layers) =
                cuteafd_loader_qwen4::families::qwen4::ple_engram::prepare_qwen4_ple_engram_from_snapshot(
                    snapshot,
                    world,
                )
                .context("prepare Qwen4 PLE Remote Engram sources for Spark load")?;
            (layers, column_map)
        }
        Some("hy4_flash") => {
            let (column_map, layers) =
                cuteafd_loader_hy4::families::hy4_flash::engram_remote::prepare_hy4_flash_engram_from_snapshot(
                    snapshot,
                    world,
                )
                .context("prepare Hy4-flash Remote Engram sources for Spark load")?;
            (layers, column_map)
        }
        Some(other) => {
            anyhow::bail!(
                "Spark Remote Engram loading is not implemented for checkpoint family `{other}`"
            );
        }
        None => {
            anyhow::bail!(
                "cannot determine checkpoint family from {} for Spark Remote Engram load",
                config_path.display()
            );
        }
    };
    ensure!(
        !layers.is_empty(),
        "Spark Remote Engram checkpoint produced zero table layers"
    );
    for (layer_idx, layer) in layers.iter().enumerate() {
        ensure!(
            layer.row_bytes() == requested_row_bytes,
            "Spark Remote Engram checkpoint layer {layer_idx} row width ({} B) differs from coordinator selection ({requested_row_bytes} B)",
            layer.row_bytes()
        );
    }
    ensure!(
        column_map.row_bytes() == requested_row_bytes && layers.len() == column_map.num_layers(),
        "Spark Remote Engram column map ({} layers, {} B/row) disagrees with checkpoint ({} layers, {requested_row_bytes} B/row)",
        column_map.num_layers(),
        column_map.row_bytes(),
        layers.len()
    );
    Ok((layers, column_map))
}

/// Receives the single contiguous SparkNest host-arena push pass (`Interleaved` directly or
/// `PairedBlocks` followed by multi-core in-place block interleave) for Remote Engram into a
/// 2 MiB THP Spark host arena, verifying per-rank delivered bytes, interleaving if paired, AND
/// converting to [`cuteafd_ffi::thp_arena::ThpHostArena`] INSIDE the push pass before
/// `Frame::Completed` and before `ModelAdmissionResponse` ack (Decision #163, Item #570,
/// Review `#1714 (1)`).
///
/// Any pre-offer checkpoint preparation/family/width error (`prepare_remote_engram_sources`),
/// SparkNest namespace/planning/THP allocation error, sibling decline, pass abort, delivered-byte
/// mismatch, interleave error, or THP conversion failure settles the push group cleanly via
/// `decline_before_offer` / whole-group abort, allocates or retains 0 arena bytes, and returns
/// `Ok(RemoteEngramPushOutcome::Declined { reason })`. Returns `Err` only for unrecoverable
/// control-stream framing/transport or failed-drain errors.
pub(super) fn load_remote_engram_host_arena(
    library: &NativeLibrary,
    config: &NativeExpertServiceConfig,
    remote_engram: cuteafd_transport::worker_selection::RemoteEngramSelection,
    stream: &mut TcpStream,
) -> Result<RemoteEngramPushOutcome<cuteafd_ffi::thp_arena::ThpHostArena>> {
    ensure!(
        remote_engram.push_host_arena,
        "load_remote_engram_host_arena called when push_host_arena is false"
    );
    let (layers, column_map) =
        match prepare_remote_engram_sources(&config.snapshot, remote_engram, config.world) {
            Ok(prepared) => prepared,
            Err(error) => {
                let cause = decline_before_offer(stream, error)?;
                return Ok(RemoteEngramPushOutcome::Declined { reason: cause });
            }
        };
    receive_remote_engram_host_arena_passes_with(
        library,
        &config.snapshot,
        cuteafd_loader_placement::push_load::namespace(&config.snapshot),
        cuteafd_loader_placement::push_load::is_push_shard,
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
        .clamp(1, cuteafd_loader_placement::push_load::builder::ENGRAM_MAX_LOAD_THREADS)
}

/// Reads this Spark rank's assigned Remote Engram columns directly in parallel from the local/NFS
/// checkpoint mount into a 2 MiB THP host arena (zero coordinator data-plane involvement).
///
/// - Checkpoint family / row-width mismatches and missing, unreadable, or truncated Engram shards
///   fail closed (`Err`) BEFORE any 2 MiB THP allocation occurs.
/// - THP / headroom / `RLIMIT_MEMLOCK` allocation refusal returns
///   `Ok(RemoteEngramPushOutcome::Declined { reason })` with `0` bytes retained so
///   `ENGRAM_PLACEMENT=auto` can cleanly fall back to mapped-only local Engram while
///   `ENGRAM_PLACEMENT=spark` fails closed.
pub(super) fn load_remote_engram_local_mount(
    config: &NativeExpertServiceConfig,
    remote_engram: cuteafd_transport::worker_selection::RemoteEngramSelection,
) -> Result<RemoteEngramPushOutcome<cuteafd_ffi::thp_arena::ThpHostArena>> {
    ensure!(
        !remote_engram.push_host_arena,
        "load_remote_engram_local_mount called when push_host_arena is true"
    );
    let (layers, column_map) =
        prepare_remote_engram_sources(&config.snapshot, remote_engram, config.world)?;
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
    layers: &[cuteafd_loader_placement::push_load::builder::EngramLayerSource],
    rank_id: usize,
    allocate: impl FnOnce(usize) -> Result<crate::shared::memory::push_host_arena::HostArenaBacking>,
    finalize_arena: impl FnOnce(crate::shared::memory::push_host_arena::HostArenaBacking) -> Result<T>,
    worker_threads: usize,
) -> Result<RemoteEngramPushOutcome<T>> {
    use cuteafd_loader_placement::{push_load::builder::load_rank_engram_from_opened_shards, push_load::builder::open_and_validate_rank_engram_shards};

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
        &crate::shared::experts::load_watch::checker(),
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
    layers: &[cuteafd_loader_placement::push_load::builder::EngramLayerSource],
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
    layers: &[cuteafd_loader_placement::push_load::builder::EngramLayerSource],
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
    use cuteafd_loader_placement::{push_load::builder::EngramLoadRoute, push_load::builder::EngramPushPassKind, push_load::builder::build_engram_host_push_plan, push_load::builder::interleave_rank_paired_blocks_parallel, push_load::builder::select_engram_load_route_with};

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
    let paired_widths = push_plan.paired_widths;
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
                let (weight_bytes, scale_bytes) = paired_widths
                    .context("PairedBlocks push pass missing paired (weight_bytes, scale_bytes)")?;
                interleave_rank_paired_blocks_parallel(
                    backing.as_mut_slice(),
                    column_map,
                    rank_id,
                    weight_bytes,
                    scale_bytes,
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
    credentials: cuteafd_loader_placement::push_load::Credentials,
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
    credentials: cuteafd_loader_placement::push_load::Credentials,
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
    credentials: cuteafd_loader_placement::push_load::Credentials,
    slots: usize,
    slot_bytes: usize,
    finalize: impl FnOnce(crate::shared::memory::push_host_arena::DeliveredHostArena) -> Result<T>,
) -> Result<HostArenaPassOutcome<T>> {
    use crate::shared::memory::push_host_arena::HostArenaPushDestination;
    let cuteafd_loader_placement::push_load::Credentials {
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
            error = %candidate_diagnostic(error),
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
    checked: &cuteafd_loader_placement::push_load::builder::CheckedPlan, rank_id: usize,
    client: &PushClient, stream: &mut TcpStream, credentials: cuteafd_loader_placement::push_load::Credentials,
    tag: cuteafd_core::memory_layout::ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
    initialize: impl FnOnce(crate::shared::memory::weight_arena::DeliveredArena<'a>) -> Result<T>,
) -> Result<Option<T>> {
    let expected=ExpectedCoverage::from_plan(checked,u32::try_from(rank_id)?)?;
    receive_covered_arena(library,layout,expected,rank_id,client,stream,credentials,tag,initialize)
}

pub(super) fn receive_covered_arena<'a,T>(library: &'a NativeLibrary,
    layout: crate::shared::memory::weight_arena::ArenaLayout,
    expected: ExpectedCoverage, rank_id: usize,
    client: &PushClient, stream: &mut TcpStream, credentials: cuteafd_loader_placement::push_load::Credentials,
    tag: cuteafd_core::memory_layout::ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
    initialize: impl FnOnce(crate::shared::memory::weight_arena::DeliveredArena<'a>) -> Result<T>,
) -> Result<Option<T>> {
    let cuteafd_loader_placement::push_load::Credentials { group, token, rank: member } = credentials;
    let device = Device { library, id: library.cuda_get_device()? };
    let bytes = layout.bytes();
    let joined = crate::shared::memory::load_timing::step(Some(device.id), "allocate and join", bytes, || -> Result<_> {
        let arena = LoadingArena::new(device, layout, expected, tag)?;
        let ring = RegisteredRing::new(library, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES, Tag::staging("experts/spark-push-ring"))?;
        let rank = client.join(JoinArgs { group, token, rank: member, ring_fd: ring.fd().as_raw_fd(),
            slots: u32::try_from(ring.slots())?, slot_bytes: u32::try_from(ring.slot_bytes())? })?;
        Ok((arena, ring, rank))
    });
    push::joined_with(stream, joined.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))?;
    let candidate = joined.and_then(|(arena, ring, rank)|
        initialize(push_consumer::consume(device, arena, ring, rank, DEFAULT_SLOTS)?));
    if let Err(error) = &candidate { tracing::warn!(group, rank = rank_id, error = %candidate_diagnostic(error), "Spark push candidate rejected"); }
    if push::completed_with(stream, candidate.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))? {
        return Ok(Some(candidate?));
    }
    drop(candidate);
    ensure!(!library.is_quarantined_after_failed_drain(), "failed push drain prevents safe startup cleanup");
    push::drained(stream)?;
    Ok(None)
}

fn receive<'a>(library: &'a NativeLibrary, plan: RankPlan,
    checked: &cuteafd_loader_placement::push_load::builder::CheckedPlan, budgets: &[ExpertLoadBudget],
    rank_id: usize, client: &PushClient, stream: &mut TcpStream, credentials: cuteafd_loader_placement::push_load::Credentials,
) -> Result<Option<Vec<Exl3Weights<'a>>>> {
    let cuteafd_loader_placement::push_load::Credentials { group, token, rank: member } = credentials;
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
    if let Err(error) = &candidate { tracing::warn!(group, rank = rank_id, error = %candidate_diagnostic(error), "Spark push candidate rejected"); }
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

#[cfg(test)]
mod engram_dispatch_tests {
    use super::*;
    use cuteafd_core::push_outcome::Outcome;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_ffi::thp_arena::unregistered_thp_bytes;
    use cuteafd_transport::worker_selection::RemoteEngramSelection;
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::time::Duration;

    fn test_service_config(snapshot: PathBuf, world: usize) -> NativeExpertServiceConfig {
        NativeExpertServiceConfig {
            attention: Default::default(),
            library: PathBuf::from("/native.so"),
            exl3_aot_dir: None,
            exl3_schedule: Default::default(),
            fitq_programs: Default::default(),
            fp8_package: None,
            snapshot,
            rank: 0,
            world,
            model_admission: None,
            selected_layers: None,
            capacity: 16,
            device_budget: 64 << 30,
            max_frame_bytes: 64 << 20,
            rdma_endpoints: 2,
            declared_world: crate::shared::spark_topology::world(world).unwrap(),
            native_spark_roles: super::super::NativeSparkRoles::None,
            bf16_ingress: false,
            ergo_replies: None,
            fitq_slot_class: None,
            encoder: None,
            audio_encoder: None,
            sidecars: None,
        }
    }

    fn loopback_pair() -> Result<(TcpStream, TcpStream)> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let client = TcpStream::connect(addr)?;
        let (server, _) = listener.accept()?;
        client.set_read_timeout(Some(Duration::from_secs(5)))?;
        server.set_read_timeout(Some(Duration::from_secs(5)))?;
        Ok((client, server))
    }

    fn run_single_rank_push_decline(
        library: &NativeLibrary,
        config: &NativeExpertServiceConfig,
        row_bytes: u32,
    ) -> Result<(String, Outcome)> {
        let (mut worker_stream, coord_stream) = loopback_pair()?;
        let mut coord_streams = [coord_stream];
        std::thread::scope(|scope| -> Result<_> {
            let worker = scope.spawn(|| {
                load_remote_engram_host_arena(
                    library,
                    config,
                    RemoteEngramSelection {
                        row_bytes,
                        push_host_arena: true,
                    },
                    &mut worker_stream,
                )
            });
            let coord_outcome = push::coordinate_outcome(&mut coord_streams, |_offers| {
                unreachable!("coordinator must not open push group when worker declines before offer")
            })?;
            let worker_outcome = worker.join().expect("worker panicked")?;
            let reason = match worker_outcome {
                RemoteEngramPushOutcome::Declined { reason } => reason,
                RemoteEngramPushOutcome::Accepted { .. } => {
                    anyhow::bail!("expected pre-offer push decline, got Accepted")
                }
            };
            Ok((reason, coord_outcome))
        })
    }

    #[test]
    fn worker_engram_push_declines_before_offer_and_local_mount_fails_closed_before_allocation()
    -> Result<()> {
        let _lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let thp_before = unregistered_thp_bytes();

        // Official V4.1 FP8 checkpoint (264 B rows across 2 layers).
        let v41_dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(v41_dir.path());
        let config = test_service_config(v41_dir.path().to_path_buf(), 4);

        // Matching width 264 B prepares both V4.1 layers cleanly.
        let (layers, column_map) = prepare_remote_engram_sources(
            &config.snapshot,
            RemoteEngramSelection {
                row_bytes: 264,
                push_host_arena: false,
            },
            config.world,
        )?;
        assert_eq!(layers.len(), 2);
        assert!(layers.iter().all(|l| l.row_bytes() == 264));
        assert_eq!(column_map.row_bytes(), 264);

        // 1. Valid protocol width != checkpoint width:
        //    - host-arena push executes `decline_before_offer` cleanly (0 bytes allocated,
        //      group settles with Fallback/Declined so `auto` can fall back cleanly);
        //    - local-mount fails closed (`Err`) before allocation.
        for mismatched_width in [100u32, 128, 144, 160, 320] {
            let (reason, coord_outcome) =
                run_single_rank_push_decline(&library, &config, mismatched_width)?;
            assert!(
                reason.contains("row width (264 B) differs from coordinator selection")
                    && reason.contains(&format!("({mismatched_width} B)")),
                "push decline mismatch width={mismatched_width}: {reason}"
            );
            assert!(
                matches!(coord_outcome, Outcome::Fallback { group: None, .. }),
                "expected pre-offer Fallback outcome, got {coord_outcome:?}"
            );
            assert_eq!(
                unregistered_thp_bytes(),
                thp_before,
                "push decline on width mismatch must allocate 0 THP arena bytes"
            );

            let local_err = load_remote_engram_local_mount(
                &config,
                RemoteEngramSelection {
                    row_bytes: mismatched_width,
                    push_host_arena: false,
                },
            )
            .err()
            .expect("local-mount load must fail closed on valid width != checkpoint width");
            let local_msg = format!("{local_err:#}");
            assert!(
                local_msg.contains("row width (264 B) differs from coordinator selection")
                    && local_msg.contains(&format!("({mismatched_width} B)")),
                "local mismatch width={mismatched_width}: {local_msg}"
            );
            assert_eq!(unregistered_thp_bytes(), thp_before);
        }

        // 2. Unreadable / missing checkpoint config.json:
        //    push executes `decline_before_offer`, local mount fails closed (`Err`).
        let missing_dir = tempfile::tempdir()?;
        let missing_cfg = test_service_config(missing_dir.path().to_path_buf(), 4);
        let (reason, coord_outcome) = run_single_rank_push_decline(&library, &missing_cfg, 264)?;
        assert!(
            reason.contains("read checkpoint config"),
            "missing config push decline: {reason}"
        );
        assert!(matches!(coord_outcome, Outcome::Fallback { group: None, .. }));
        assert_eq!(unregistered_thp_bytes(), thp_before);

        let local_missing = load_remote_engram_local_mount(
            &missing_cfg,
            RemoteEngramSelection {
                row_bytes: 264,
                push_host_arena: false,
            },
        )
        .err()
        .expect("local-mount load must fail closed on unreadable checkpoint");
        assert!(
            format!("{local_missing:#}").contains("read checkpoint config"),
            "{local_missing:#}"
        );
        assert_eq!(unregistered_thp_bytes(), thp_before);

        // 3. Unimplemented or unknown families: push declines cleanly before offer; local mount fails closed.
        for (label, cfg_json, expected_substr) in [
            (
                "unimplemented_hy4",
                r#"{"architectures":["HYV4VLForConditionalGeneration"],"model_type":"hy_v4_vl"}"#,
                "not implemented for checkpoint family `hy4`",
            ),
            (
                "unknown_family",
                r#"{"architectures":["UnknownModelForCausalLM"],"model_type":"unknown_test"}"#,
                "cannot determine checkpoint family",
            ),
        ] {
            let dir = tempfile::tempdir()?;
            std::fs::write(dir.path().join("config.json"), cfg_json)?;
            let fam_cfg = test_service_config(dir.path().to_path_buf(), 4);

            let (reason, coord_outcome) = run_single_rank_push_decline(&library, &fam_cfg, 128)?;
            assert!(
                reason.contains(expected_substr),
                "{label} push decline: {reason}"
            );
            assert!(matches!(coord_outcome, Outcome::Fallback { group: None, .. }));
            assert_eq!(unregistered_thp_bytes(), thp_before);

            let local_err = load_remote_engram_local_mount(
                &fam_cfg,
                RemoteEngramSelection {
                    row_bytes: 128,
                    push_host_arena: false,
                },
            )
            .err()
            .expect("local-mount load must fail closed on unimplemented/unknown family");
            assert!(
                format!("{local_err:#}").contains(expected_substr),
                "{label} local: {local_err:#}"
            );
            assert_eq!(unregistered_thp_bytes(), thp_before);
        }

        // 4. Multi-rank push group: rank 0 fails preparation (mismatched row width) while rank 1
        //    offers normally. Both ranks and the coordinator must settle cleanly with Declined /
        //    Fallback and 0 allocated THP bytes.
        let (mut rank0_worker, rank0_coord) = loopback_pair()?;
        let (mut rank1_worker, rank1_coord) = loopback_pair()?;
        let mut group_coords = [rank0_coord, rank1_coord];
        let rank0_cfg = test_service_config(v41_dir.path().to_path_buf(), 2);
        std::thread::scope(|scope| -> Result<()> {
            let w0 = scope.spawn(|| {
                load_remote_engram_host_arena(
                    &library,
                    &rank0_cfg,
                    RemoteEngramSelection {
                        row_bytes: 160,
                        push_host_arena: true,
                    },
                    &mut rank0_worker,
                )
            });
            let w1 = scope.spawn(|| {
                push::offer_with(
                    &mut rank1_worker,
                    Ok(Offer {
                        rank: 1,
                        host: "spark1".into(),
                        arena_bytes: 2 << 20,
                        placement: Vec::new(),
                    }),
                )
            });
            let coord_outcome = push::coordinate_outcome(&mut group_coords, |_offers| {
                unreachable!("group must decline before prepare when rank 0 fails preparation")
            })?;
            let r0 = w0.join().expect("rank 0 panicked")?;
            let r1 = w1.join().expect("rank 1 panicked")?;
            assert!(matches!(coord_outcome, Outcome::Fallback { group: None, .. }));
            match r0 {
                RemoteEngramPushOutcome::Declined { reason } => {
                    assert!(
                        reason.contains("rank 0")
                            && reason.contains("row width (264 B) differs from coordinator selection (160 B)"),
                        "rank 0 decline reason: {reason}"
                    );
                }
                RemoteEngramPushOutcome::Accepted { .. } => {
                    anyhow::bail!("rank 0 must decline cleanly on preparation failure");
                }
            }
            match r1 {
                push::Begin::Declined(cause) => {
                    assert!(
                        cause.contains("rank 0")
                            && cause.contains("row width (264 B) differs from coordinator selection (160 B)"),
                        "rank 1 sibling decline cause: {cause}"
                    );
                }
                push::Begin::Join(_) => {
                    anyhow::bail!("rank 1 must receive Begin::Declined when rank 0 declines before offer");
                }
            }
            Ok(())
        })?;
        assert_eq!(
            unregistered_thp_bytes(),
            thp_before,
            "multi-rank pre-offer preparation decline must allocate 0 THP arena bytes"
        );
        Ok(())
    }

    #[test]
    fn worker_engram_qwen4_ple_dispatch_covers_push_local_mount_and_width_mismatch() -> Result<()> {
        use crate::shared::memory::push_host_arena::HostArenaBacking;
        use cuteafd_loader_qwen4::families::qwen4::NgramHasher;
        use std::io::Write;

        let _lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let thp_before = unregistered_thp_bytes();

        let write_st = |path: &std::path::Path, tensors: &[(&str, &str, &[usize], &[u8])]| -> Result<()> {
            let mut header = serde_json::Map::new();
            let mut offset = 0usize;
            for &(name, dtype, shape, data) in tensors {
                let end = offset + data.len();
                header.insert(
                    name.to_owned(),
                    serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}),
                );
                offset = end;
            }
            let hbytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
            let mut f = std::fs::File::create(path)?;
            f.write_all(&(hbytes.len() as u64).to_le_bytes())?;
            f.write_all(&hbytes)?;
            for &(_, _, _, data) in tensors {
                f.write_all(data)?;
            }
            f.flush()?;
            Ok(())
        };

        let i64_le = |vals: &[i64]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };

        for (label, model_type, text_type, arch, layers, hidden, ple_dim, dtype, width, expected_row_bytes, bad_widths) in [
            (
                "qwen4_moe_fp8_128",
                "qwen4_moe",
                "qwen4_moe_text",
                "Qwen4MoeForConditionalGeneration",
                40usize,
                2048usize,
                2048usize,
                "F8_E4M3",
                128usize,
                128u32,
                &[100u32, 144, 160, 264, 320][..],
            ),
            (
                "qwen4_flash_fp8_160",
                "qwen4_exp",
                "qwen4_exp_text",
                "Qwen4ExpForConditionalGeneration",
                48usize,
                2560usize,
                2560usize,
                "F8_E4M3",
                160usize,
                160u32,
                &[100u32, 128, 144, 264, 320][..],
            ),
            (
                "qwen4_flash_bf16_320",
                "qwen4_exp",
                "qwen4_exp_text",
                "Qwen4ExpForConditionalGeneration",
                48usize,
                2560usize,
                2560usize,
                "BF16",
                160usize,
                320u32,
                &[100u32, 128, 144, 160, 264][..],
            ),
        ] {
            let dir = tempfile::tempdir()?;
            let layer_types: Vec<&str> = (0..layers)
                .map(|l| if l % 4 == 3 { "full_attention" } else { "linear_attention" })
                .collect();
            let cfg_json = serde_json::json!({
                "model_type": model_type,
                "architectures": [arch],
                "text_config": {
                    "model_type": text_type,
                    "vocab_size": 248320,
                    "hidden_size": hidden,
                    "num_hidden_layers": layers,
                    "layer_types": layer_types,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 512,
                    "rms_norm_eps": 1e-6,
                    "hc_count": 4,
                    "hc_lowrank": 256,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "rope_parameters": {
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 10000000,
                        "rope_type": "default"
                    },
                    "indexer_n_heads": 4,
                    "indexer_head_dim": 128,
                    "indexer_budget": 2048,
                    "indexer_compress_ratio": 4,
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": 32,
                    "linear_key_head_dim": 128,
                    "linear_conv_kernel_dim": 4,
                    "ple_layer_ids": [2],
                    "ngram_size": 3,
                    "heads_per_ngram": 8,
                    "ple_embed_dim": ple_dim,
                    "ple_conv_kernel_size": 4,
                    "ngram_vocab_size_base": 100,
                    "seed": 1234,
                    "eos_token_id": 248044,
                    "output_gate_type": "sigmoid",
                    "mtp_num_hidden_layers": 1
                }
            });
            std::fs::write(dir.path().join("config.json"), serde_json::to_vec_pretty(&cfg_json)?)?;
            let hasher = NgramHasher::from_config(248_320, 100, 3, 8, 0, 1234, 248_044);
            let logical_rows = usize::try_from(hasher.rows())?;
            let stored_rows = logical_rows + 13;
            let rb = expected_row_bytes as usize;
            let mut full_table = vec![0u8; stored_rows * rb];
            for row in 0..stored_rows {
                for b in 0..rb {
                    full_table[row * rb + b] = ((row * 31 + b * 7) & 0xFF) as u8;
                }
            }
            let prefix = "model.language_model.layers.1.ple.ple_embedding.";
            let m_bytes = i64_le(&hasher.multipliers);
            let s_bytes = i64_le(&hasher.sizes);
            let o_bytes = i64_le(&hasher.offsets);
            write_st(
                &dir.path().join("meta.safetensors"),
                &[
                    (&format!("{prefix}layer_multipliers"), "I64", &[3], &m_bytes),
                    (&format!("{prefix}ngram_heads_vocab_sizes"), "I64", &[16], &s_bytes),
                    (&format!("{prefix}ngram_heads_offsets"), "I64", &[16], &o_bytes),
                ],
            )?;
            let mut weight_map = serde_json::Map::new();
            for suffix in ["layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"] {
                weight_map.insert(format!("{prefix}{suffix}"), serde_json::json!("meta.safetensors"));
            }
            // Write across 16 shards so head columns cross shard boundaries.
            let num_shards = 16usize;
            let base = stored_rows / num_shards;
            let rem = stored_rows % num_shards;
            let mut cursor = 0usize;
            for shard in 0..num_shards {
                let take = base + usize::from(shard < rem);
                let fname = format!("ple-{shard:02}.safetensors");
                let tname = format!("{prefix}ngram_embedding.shard_{shard}.weight");
                write_st(
                    &dir.path().join(&fname),
                    &[(&tname, dtype, &[take, width], &full_table[cursor * rb..(cursor + take) * rb])],
                )?;
                weight_map.insert(tname, serde_json::json!(fname));
                cursor += take;
            }
            std::fs::write(
                dir.path().join("model.safetensors.index.json"),
                serde_json::to_vec_pretty(&serde_json::json!({
                    "metadata": { "total_size": full_table.len() },
                    "weight_map": weight_map,
                }))?,
            )?;

            let config = test_service_config(dir.path().to_path_buf(), 2);

            // 1. Positive `prepare_remote_engram_sources` + local-mount load + byte-exact check!
            let (sources, map) = prepare_remote_engram_sources(
                &config.snapshot,
                RemoteEngramSelection {
                    row_bytes: expected_row_bytes,
                    push_host_arena: false,
                },
                config.world,
            )?;
            assert_eq!(sources.len(), 1, "{label}");
            assert!(sources[0].is_single_plane(), "{label}");
            assert_eq!(sources[0].row_bytes(), rb, "{label}");
            assert_eq!(map.row_bytes(), rb, "{label}");
            let outcome = load_remote_engram_local_mount_with(
                &map,
                &sources,
                0,
                |bytes| Ok(HostArenaBacking::from_owned(vec![0u8; bytes])),
                Ok,
                2,
            )?;
            let RemoteEngramPushOutcome::Accepted { arena, delivered_bytes, .. } = outcome else {
                anyhow::bail!("{label}: expected Accepted from local-mount load");
            };
            assert_eq!(delivered_bytes, map.rank_used_bytes(0).unwrap(), "{label}");
            // The reader threads stop once the coordinator has gone.
            let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
            let coordinator = std::net::TcpStream::connect(listener.local_addr()?)?;
            let (worker, _) = listener.accept()?;
            let watch = crate::shared::experts::load_watch::LoadWatch::new(&worker)?;
            let load = || load_remote_engram_local_mount_with(&map, &sources, 0,
                |bytes| Ok(HostArenaBacking::from_owned(vec![0u8; bytes])), Ok, 2);
            load()?;
            drop(coordinator);
            assert_eq!(worker.peek(&mut [0])?, 0);
            let error = load().err().context("loaded for nobody")?;
            assert!(error.is::<cuteafd_transport::worker_selection::CoordinatorGone>(), "{label}: {error:#}");
            drop(watch);
            for col in map.all_columns().filter(|c| c.rank == 0) {
                let src = (col.row_start as usize) * rb;
                let dst = col.remote_base_offset as usize;
                let len = (col.row_count as usize) * rb;
                assert_eq!(&arena.as_slice()[dst..dst + len], &full_table[src..src + len], "{label}");
            }

            // 2. Positive host-arena push preparation (non-SparkNest dir declines cleanly AFTER
            //    `prepare_remote_engram_sources` succeeds, proving host-arena path accepts Qwen
            //    family/width and reaches SparkNest namespace check!).
            let (push_reason, push_coord) =
                run_single_rank_push_decline(&library, &config, expected_row_bytes)?;
            assert!(
                push_reason.contains("not pushable via SparkNest"),
                "{label}: expected push path to pass Qwen preparation and reach SparkNest check, got: {push_reason}"
            );
            assert!(matches!(push_coord, Outcome::Fallback { group: None, .. }), "{label}");
            assert_eq!(unregistered_thp_bytes(), thp_before, "{label}");

            // 3. Mismatched row widths fail closed BEFORE allocation on BOTH push and local-mount paths!
            for &wrong in bad_widths {
                let (reason, coord_outcome) = run_single_rank_push_decline(&library, &config, wrong)?;
                assert!(
                    reason.contains(&format!("row width ({expected_row_bytes} B) differs from coordinator selection ({wrong} B)")),
                    "{label} push wrong={wrong}: {reason}"
                );
                assert!(matches!(coord_outcome, Outcome::Fallback { group: None, .. }));
                assert_eq!(unregistered_thp_bytes(), thp_before, "{label} push wrong={wrong}");

                let local_err = load_remote_engram_local_mount(
                    &config,
                    RemoteEngramSelection {
                        row_bytes: wrong,
                        push_host_arena: false,
                    },
                )
                .err()
                .expect("local mount must fail closed on Qwen width mismatch");
                let msg = format!("{local_err:#}");
                assert!(
                    msg.contains(&format!("row width ({expected_row_bytes} B) differs from coordinator selection ({wrong} B)")),
                    "{label} local wrong={wrong}: {msg}"
                );
                assert_eq!(unregistered_thp_bytes(), thp_before, "{label} local wrong={wrong}");
            }
        }
        Ok(())
    }

    #[test]
    fn worker_engram_hy4_flash_dispatch_covers_push_local_mount_and_width_mismatch() -> Result<()> {
        use crate::shared::memory::push_host_arena::HostArenaBacking;
        use cuteafd_core::remote_arena::ENGRAM_HY4_FLASH_FP8_ROW_BYTES;
        use cuteafd_loader_hy4::families::hy4_flash::engram_remote::test_fixture::{
            hy4_config_with_primes, write_hy4_fp8_engram_snapshot, LAYER_PRIMES,
        };

        let _lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let thp_before = unregistered_thp_bytes();

        let dir = tempfile::tempdir()?;
        let (_cfg, layer_tables) = write_hy4_fp8_engram_snapshot(dir.path(), &LAYER_PRIMES, 3)?;
        let rb = ENGRAM_HY4_FLASH_FP8_ROW_BYTES;
        let config = test_service_config(dir.path().to_path_buf(), 2);
        let expected_row_bytes = rb as u32;

        // 1. Positive `prepare_remote_engram_sources` + local-mount load + byte-exact check across
        //    all 4 layers (64 columns) on both ranks!
        let (sources, map) = prepare_remote_engram_sources(
            &config.snapshot,
            RemoteEngramSelection {
                row_bytes: expected_row_bytes,
                push_host_arena: false,
            },
            config.world,
        )?;
        assert_eq!(sources.len(), 4);
        assert!(sources.iter().all(|s| s.is_single_plane() && s.row_bytes() == rb));
        assert_eq!(map.num_layers(), 4);
        assert_eq!(map.all_columns().count(), 64);
        assert_eq!(map.row_bytes(), rb);
        for rank in 0..2usize {
            let outcome = load_remote_engram_local_mount_with(
                &map,
                &sources,
                rank,
                |bytes| Ok(HostArenaBacking::from_owned(vec![0u8; bytes])),
                Ok,
                2,
            )?;
            let RemoteEngramPushOutcome::Accepted { arena, delivered_bytes, .. } = outcome else {
                anyhow::bail!("hy4_flash rank {rank}: expected Accepted from local-mount load");
            };
            assert_eq!(delivered_bytes, map.rank_used_bytes(rank).unwrap());
            for col in map.all_columns().filter(|c| c.rank == rank) {
                let src = (col.row_start as usize) * rb;
                let dst = col.remote_base_offset as usize;
                let len = (col.row_count as usize) * rb;
                assert_eq!(
                    &arena.as_slice()[dst..dst + len],
                    &layer_tables[col.layer][src..src + len],
                    "hy4_flash rank {rank} layer {} col {}",
                    col.layer,
                    col.column
                );
            }
        }

        // 2. Positive host-arena push preparation (non-SparkNest dir declines cleanly AFTER
        //    `prepare_remote_engram_sources` succeeds, proving push path accepts Hy4-flash 100 B
        //    across all 4 layers and reaches SparkNest namespace check!).
        let (push_reason, push_coord) =
            run_single_rank_push_decline(&library, &config, expected_row_bytes)?;
        assert!(
            push_reason.contains("not pushable via SparkNest"),
            "hy4_flash: expected push path to pass preparation and reach SparkNest check, got: {push_reason}"
        );
        assert!(matches!(push_coord, Outcome::Fallback { group: None, .. }));
        assert_eq!(unregistered_thp_bytes(), thp_before);

        // 3. Every valid non-100 B row width fails closed BEFORE allocation on BOTH push and local-mount paths!
        for &wrong in &[128u32, 144, 160, 264, 320] {
            let (reason, coord_outcome) = run_single_rank_push_decline(&library, &config, wrong)?;
            assert!(
                reason.contains(&format!("row width ({expected_row_bytes} B) differs from coordinator selection ({wrong} B)")),
                "hy4_flash push wrong={wrong}: {reason}"
            );
            assert!(matches!(coord_outcome, Outcome::Fallback { group: None, .. }));
            assert_eq!(unregistered_thp_bytes(), thp_before);

            let local_err = load_remote_engram_local_mount(
                &config,
                RemoteEngramSelection {
                    row_bytes: wrong,
                    push_host_arena: false,
                },
            )
            .err()
            .expect("local mount must fail closed on Hy4-flash width mismatch");
            let msg = format!("{local_err:#}");
            assert!(
                msg.contains(&format!("row width ({expected_row_bytes} B) differs from coordinator selection ({wrong} B)")),
                "hy4_flash local wrong={wrong}: {msg}"
            );
            assert_eq!(unregistered_thp_bytes(), thp_before);
        }

        // 4. Missing `engram_fp8` metadata fails closed before allocation on BOTH push and local-mount paths!
        let missing_fp8_dir = tempfile::tempdir()?;
        let cfg_json = hy4_config_with_primes(&LAYER_PRIMES);
        std::fs::write(
            missing_fp8_dir.path().join("config.json"),
            serde_json::to_vec_pretty(&cfg_json)?,
        )?;
        let missing_fp8_cfg = test_service_config(missing_fp8_dir.path().to_path_buf(), 2);
        let (reason, coord_outcome) =
            run_single_rank_push_decline(&library, &missing_fp8_cfg, expected_row_bytes)?;
        assert!(
            reason.contains("cuteafd-mc.json") || reason.contains("engram_fp8") || reason.contains("Hy4-flash"),
            "hy4_flash missing engram_fp8 push: {reason}"
        );
        assert!(matches!(coord_outcome, Outcome::Fallback { group: None, .. }));
        assert_eq!(unregistered_thp_bytes(), thp_before);
        assert!(load_remote_engram_local_mount(
            &missing_fp8_cfg,
            RemoteEngramSelection {
                row_bytes: expected_row_bytes,
                push_host_arena: false,
            },
        )
        .is_err());
        assert_eq!(unregistered_thp_bytes(), thp_before);

        Ok(())
    }
}
