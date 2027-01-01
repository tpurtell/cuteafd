//! The GPU owner polls admitted QPs and sends results without work queues.
use super::*;
use cuteafd_transport::{LocalVerbsExpertConnection, ProtocolV2ExecutorResponseRef};
use super::backend::{Execution, Weights};
use crate::shared::experts::exl3::execution::Exl3Epilogue;
use crate::shared::experts::load_watch::{self, LoadWatch};
use std::{
    net::TcpListener,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

pub(super) fn apply_worker_selection(config: &mut NativeExpertServiceConfig,
    selection: &cuteafd_transport::worker_selection::WorkerSelection,
    first_routed: usize, layers: usize) -> Result<()> {
    let selected = selection.layers();
    ensure!(selected.iter().all(|&layer| layer >= first_routed && layer < layers),
        "solved worker selection is outside checkpoint routed layers");
    {
        let model = selection.model().context("worker selection requires typed model admission")?;
        model.validate(selection.geometry())?;
        config.capacity = model.capacity();
        config.max_frame_bytes = model.rings.max_frame_bytes;
        config.rdma_endpoints = model.endpoints.len();
        config.bf16_ingress = model.endpoints.iter().any(|endpoint|
            matches!(endpoint.ingress, cuteafd_core::SparkIngress::Bf16
                | cuteafd_core::SparkIngress::Native
                | cuteafd_core::SparkIngress::Bf16Decode { .. }));
        config.model_admission = Some(model.clone());
    }
    config.fitq_programs = selection.fitq_programs();
    config.selected_layers = Some(selected);
    Ok(())
}

pub(super) fn admit_worker_selection(config: &mut NativeExpertServiceConfig,
    selection: &cuteafd_transport::worker_selection::WorkerSelection, catalog: &OfficialV41Catalog) -> Result<()> {
    apply_worker_selection(config, selection, catalog.routed_experts().first_layer,
        catalog.routed_experts().layers)?;
    if !selection.ranges().is_empty() { validate_topology(config, catalog)?; }
    Ok(())
}

#[cfg(test)]
mod selection_tests {
    use super::*;
    #[test]
    fn received_only_intake_flushes_a_lone_unit_without_a_wait_path() {
        assert!(continue_intake(true, true, 0, 4));
        // The next nonblocking poll finds no peer: launch now, no deadline.
        assert!(!continue_intake(false, true, 1, 4));
        assert!(!continue_intake(true, false, 0, 4));
        assert!(!continue_intake(true, true, 3, 4));
        let source = include_str!("local.rs").rsplit_once("pub(super) fn run(").unwrap().1;
        let receive = source.find("let launched = connections[index].begin_deferred").unwrap();
        let direct = source[receive..].find("serve.launch(&mut executions[owner]").unwrap() + receive;
        let sweep = source[direct..].find("index += 1;").unwrap() + direct;
        let repeat = source[sweep..].find("continue_intake(received_this_sweep").unwrap() + sweep;
        assert!(receive < direct && direct < sweep && sweep < repeat);
        assert!(source.contains("let wait = (intake == 0 && !executions.iter().any(Execution::has_staged)"));
        // Negative control: repeating the first peer before advancing the normal
        // sweep delays the decode on peer 1. Production advances first.
        let normal = ["prefill peer 0", "decode peer 1", "extra intake"];
        let delayed = ["prefill peer 0", "extra intake", "decode peer 1"];
        assert!(normal.iter().position(|&e| e == "decode peer 1")
            < delayed.iter().position(|&e| e == "decode peer 1"));
    }

    #[test]
    fn full_response_ring_stops_staged_intake_before_any_send_wait() -> Result<()> {
        assert!(intake_has_capacity(0, false, || panic!("ordinary decode must not preflight"))?);
        for (sweep, staged) in [(0, true), (1, false), (1, true)] {
            let mut checked = 0;
            let mut launched = 0;
            let mut send_waits = 0;
            if intake_has_capacity(sweep, staged, || { checked += 1; Ok(false) })? {
                send_waits += 1; // Negative control: begin_deferred on a full ring waits.
            } else {
                launched += usize::from(staged);
            }
            assert_eq!((checked, send_waits, launched), (1, 0, usize::from(staged)));
        }
        let source = include_str!("local.rs").rsplit_once("pub(super) fn run(").unwrap().1;
        assert!(source.find("try_deferred_capacity").unwrap() < source.find(".begin_deferred(").unwrap());
        let stop = source.find("if intake_blocked {\n                        sweep_blocked = true;\n                        break;").unwrap();
        assert!(source[stop..].contains("flush_after_sweep(execution.has_staged(), sweep_blocked,"));
        Ok(())
    }

    #[test]
    fn staged_sweep_waits_for_idle_unless_intake_is_blocked() -> Result<()> {
        assert!(!flush_after_sweep(true, false, || Ok(false))?);
        assert!(flush_after_sweep(true, false, || Ok(true))?);
        assert!(flush_after_sweep(true, true, || panic!("blocked intake must flush even while busy"))?);
        assert!(!flush_after_sweep(false, false, || panic!("no staged work needs no stream query"))?);
        assert!(flush_after_sweep(true, false, || anyhow::bail!("query failed")).is_err());
        // A lone staged unit stays nonblocking until the next sweep sees idle.
        for idle in [false, false, true] {
            assert_eq!(flush_after_sweep(true, false, || Ok(idle))?, idle);
        }
        Ok(())
    }

    #[test]
    fn staged_cancellation_neither_publishes_nor_strands_other_credits() -> Result<()> {
        let owners = cuteafd_core::SparkExecutions::admit(&[64], 4096, 2752, 3, &cuteafd_core::EXL3_CAPACITIES)?;
        let mut queues = OwnerQueues::new(&owners);
        let first = queues.record_request(1, 0x1000)?;
        let second = queues.record_request(1, 0x8000)?;
        assert!(!queues.ready(first) && !queues.ready(second));
        assert!(queues.release(first).is_err());
        queues.cancel_staged(first)?;
        assert_eq!(queues.retained[1], 1);
        assert_eq!(queues.pending[1].front(), Some(&second));
        assert!(queues.cancel_staged(first).is_err());
        queues.publish_oldest(1, None)?;
        assert!(queues.ready(second));
        assert!(queues.cancel_staged(second).is_err());
        queues.release(second)?;
        assert_eq!(queues.retained[1], 0);
        Ok(())
    }

    #[test]
    fn solved_worker_ids_control_loaded_and_admitted_set() {
        use cuteafd_transport::worker_selection::{WorkerIdentity, WorkerSelection};
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), "{}").unwrap();
        std::fs::write(dir.path().join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
        let geometry = cuteafd_core::ExpertGeometry::MIMO_V26_PRO;
        let identity = WorkerIdentity::from_snapshot(dir.path(), geometry, cuteafd_transport::expert::SparkWorld::canonical(6).unwrap()).unwrap();
        // Every backend consumes the same exact selected IDs within checkpoint bounds.
        let mut config = NativeExpertServiceConfig { attention: Default::default(), encoder: None, audio_encoder: None, sidecars: None,
            library: "/native.so".into(), exl3_aot_dir: None, exl3_schedule: Default::default(), fitq_programs: Default::default(), fp8_package: None,
            snapshot: dir.path().into(), rank: 0, world: 6, model_admission: None, selected_layers: None, capacity: 4096, device_budget: 121 << 30, max_frame_bytes: 64 << 20,
            rdma_endpoints: 3, declared_world: cuteafd_transport::expert::SparkWorld::canonical(6).unwrap(), native_spark_roles: super::NativeSparkRoles::None, bf16_ingress: false, ergo_replies: None, fitq_slot_class: None };
        let model = cuteafd_transport::worker_selection::ModelAdmission {
            executions: cuteafd_core::SparkExecutions::admit(&[80], 80, 80, 1, &[80]).unwrap(),
            endpoints: vec![cuteafd_core::SparkEndpoint { ring_depth: None, capacity: 80,
                ingress: cuteafd_core::SparkIngress::Bf16Decode { rows: 16 }, partial_reply_bytes: None }],
            rings: cuteafd_core::SparkRings { max_frame_bytes: 32 << 20, depth: 2,
                slot_bytes: 1 << 20, alignment: 4096 } };
        let selection = WorkerSelection::new(identity.clone(), &(13..70).collect::<Vec<_>>()).unwrap()
            .with_model(model.clone()).unwrap();
        apply_worker_selection(&mut config, &selection, 1, 70).unwrap();
        assert_eq!(config.resident_layers(70).unwrap(), (13..70).collect::<Vec<_>>());
        assert_eq!(config.selection(13).unwrap(), ExpertLayer::BackboneExl3Tp { layer: 13, rank: 0, world: 6 });
        let disjoint = WorkerSelection::new(identity.clone(), &[13, 15]).unwrap().with_model(model.clone()).unwrap();
        apply_worker_selection(&mut config, &disjoint, 1, 70).unwrap();
        assert_eq!(config.resident_layers(70).unwrap(), vec![13, 15]);
        let before = WorkerSelection::new(identity.clone(), &[0]).unwrap().with_model(model.clone()).unwrap();
        assert!(apply_worker_selection(&mut config, &before, 1, 70).is_err());
        let untyped = WorkerSelection::new(identity.clone(), &[13]).unwrap();
        assert!(apply_worker_selection(&mut config, &untyped, 1, 70).is_err());
        let sealed = selection;
        apply_worker_selection(&mut config, &sealed, 1, 70).unwrap();
        assert_eq!(config.capacity, 80);
        assert_eq!(config.max_frame_bytes, 32 << 20);
        assert_eq!(config.rdma_endpoints, 1);
        assert!(config.bf16_ingress);
        assert_eq!(config.model_admission, Some(model.clone()));
        let mut covered = model.clone();
        covered.executions.prefill = cuteafd_core::PrefillExecution { capacity: 2048,
            compiled_capacity: 4096, unit_rows: 2048, buffered_units: 1 };
        covered.endpoints[0].capacity = 2048;
        let covered = sealed.clone().with_model(covered).unwrap();
        apply_worker_selection(&mut config, &covered, 1, 70).unwrap();
        assert_eq!(config.capacity, 2048);
        assert_eq!(config.compiled_capacity().unwrap(), 4096);
        let empty = WorkerSelection::new(identity, &[]).unwrap().with_model(model).unwrap();
        apply_worker_selection(&mut config, &empty, 1, 70).unwrap();
        assert!(config.resident_layers(70).unwrap().is_empty());
    }

    #[test]
    fn retained_workspace_subtracts_owners_not_weight_scope() {
        // Scratch may share the weights scope; only actual owners are resident.
        assert_eq!(retained_workspace(100, 190, 70, 20, 25).unwrap(), (20, 5));
        assert_eq!(retained_workspace(100, 100, 0, 20, 20).unwrap(), (0, 0));
        assert!(retained_workspace(100, 99, 0, 20, 20).is_err());
        assert!(retained_workspace(100, 190, 91, 20, 20).is_err());
        assert!(retained_workspace(100, 190, 70, 20, 19).is_err());
        // A carveout-backed arena: its lent bytes are retained device memory too.
        assert_eq!(retained_workspace(100, 100 + 20 + 50, 60, 0, 0).unwrap(), (10, 0));
    }

    #[test]
    fn parse_status_vm_rss_and_preweight_deltas_roundtrip() -> Result<()> {
        let status = "Name:\tcuteafd\nVmPeak:\t  500000 kB\nVmRSS:\t  123456 kB\nRssAnon:\t   65536 kB\n";
        assert_eq!(super::parse_status_vm_rss_bytes(status), Some(123456 * 1024));
        assert_eq!(super::parse_status_vm_rss_bytes("Name:\tcuteafd\n"), None);
        assert_eq!(super::parse_status_vm_rss_bytes("VmRSS:\t123456 MB\n"), None);
        let snap = cuteafd_ffi::memory_ledger::snapshot();
        let deltas = super::PreweightBaselineDeltas::between(&snap, &snap, 0, Some(100 << 20), Some(101 << 20))?;
        assert_eq!(deltas, super::PreweightBaselineDeltas {
            device_bytes: 0,
            pinned_bytes: 0,
            rss_bytes: Some(1 << 20),
        });
        Ok(())
    }

    #[test]
    fn carveout_rounded_arena_reconciles_exact_workspace_and_releases_unconsumed_lease() -> Result<()> {
        const CHILD: &str = "CUTEAFD_CARVEOUT_WORKSPACE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "shared::experts::service::local::selection_tests::carveout_rounded_arena_reconciles_exact_workspace_and_releases_unconsumed_lease",
                    "--exact",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            ensure!(
                output.status.success() && stdout.contains("1 passed; 0 failed"),
                "isolated carveout workspace check failed: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }
        use std::os::fd::{FromRawFd, OwnedFd};
        use crate::shared::memory::{
            device::{Allocation, Device},
            weight_arena::DeviceWeightArena,
            HostAllocation, Tag,
        };
        use cuteafd_core::memory_layout::ArenaTag;
        use cuteafd_ffi::{attic, memory_ledger, native_library_lifetime_fixture::Fixture};
        use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

        let make_lease = |bytes: u64| -> Result<attic::Lease> {
            let mut fds = [0i32; 2];
            // SAFETY: socketpair writes two fresh descriptors.
            ensure!(unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_SEQPACKET, 0, fds.as_mut_ptr()) } == 0);
            // SAFETY: both descriptors are fresh and owned here.
            let (client_fd, _peer) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
            let client = attic::Client::from_socket(client_fd, "attic_0123456789abcdef01234567".into())?;
            let fd = OwnedFd::from(std::fs::File::open("/dev/null")?);
            Ok(attic::lease_for_test(client, "0.1.7", vec![(fd, bytes)]))
        };

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 120 << 30)?;
        fixture.configure_device_identity(&library, 48, 12, 1, "fixture")?;
        let device = Device { library: &library, id: 0 };
        let config = NativeExpertServiceConfig {
            attention: Default::default(), encoder: None, audio_encoder: None, sidecars: None,
            library: fixture.module_path().to_path_buf(), exl3_aot_dir: None,
            exl3_schedule: Default::default(), fitq_programs: Default::default(), fp8_package: None, snapshot: "/tmp".into(),
            rank: 0, world: 4, model_admission: None, selected_layers: None,
            capacity: 4096, device_budget: 120 << 30, max_frame_bytes: 64 << 20,
            rdma_endpoints: 1, declared_world: cuteafd_transport::expert::SparkWorld::canonical(4)?,
            native_spark_roles: super::NativeSparkRoles::None, bf16_ingress: false, ergo_replies: None, fitq_slot_class: None,
        };
        let census = super::super::census::Census::new();
        let slice = attic::SLICE_BYTES as usize;

        // Case A: Non-2 MiB-aligned Spark arena (5 MiB = 2.5 slices -> 6 MiB mapped, 1 MiB pad).
        // Ergo / ERNIE exact workspace check must observe exact workspace bytes (pad goes to weights).
        let logical = 2 * slice + (1 << 20);
        let pad = slice - (1 << 20);
        let workspace_dev = 512 << 10;
        let workspace_pin = 256 << 10;
        let baseline = memory_ledger::snapshot();
        attic::install(make_lease(slice as u64)?);
        let arena = {
            let _guard = super::PendingCarveoutGuard;
            let _scope = memory_ledger::scope("experts/weights");
            let layout = WeightArenaLayout::new("experts/spark-ergo-test", [("layer.0".into(), logical)])?;
            DeviceWeightArena::new(device, layout, ArenaTag::experts("experts/spark-mount"))?
        };
        assert_eq!(attic::pending_bytes(), 0);
        let _ws_dev = Allocation::new(device, workspace_dev, Tag::workspace("experts/workspace/decode"))?;
        let _ws_pin = HostAllocation::new(&library, workspace_pin, Tag::staging("experts/workspace/routes"))?;
        let runtime = super::measured_worker_runtime(&library, &baseline, arena.allocation().buffer.bytes as u64,
            &census, &config, Some((100 << 30, 120 << 30)), Some((100 << 30, 120 << 30)), 0, None)?;
        assert_eq!(runtime.workspace_bytes, workspace_dev as u64,
            "carveout 2 MiB rounding pad must never leak into runtime.workspace_bytes");
        assert_eq!(runtime.pinned_workspace_bytes, workspace_pin as u64);
        let recon = runtime.detail.memory_reconciliation.as_ref().context("memory_reconciliation missing")?;
        assert_eq!(recon["carveout_bytes"].as_u64(), Some(slice as u64));
        assert_eq!(recon["carveout_pad_bytes"].as_u64(), Some(pad as u64));
        assert!(runtime.detail.allocations.iter().any(|row| row.space == "carveout" && row.bytes == slice as u64));
        drop(_ws_pin);
        drop(_ws_dev);
        drop(arena);

        // Case B: Pre-rounded 2 MiB-aligned arena: pad is 0, no double charge.
        let aligned = 3 * slice;
        let baseline = memory_ledger::snapshot();
        attic::install(make_lease(slice as u64)?);
        let arena = {
            let _guard = super::PendingCarveoutGuard;
            let layout = WeightArenaLayout::new("experts/spark-aligned-test", [("layer.0".into(), aligned)])?;
            DeviceWeightArena::new(device, layout, ArenaTag::experts("experts/spark-aligned"))?
        };
        let _ws_dev = Allocation::new(device, workspace_dev, Tag::workspace("experts/workspace/decode"))?;
        let runtime = super::measured_worker_runtime(&library, &baseline, arena.allocation().buffer.bytes as u64,
            &census, &config, Some((100 << 30, 120 << 30)), Some((100 << 30, 120 << 30)), 0, None)?;
        assert_eq!(runtime.workspace_bytes, workspace_dev as u64);
        let recon = runtime.detail.memory_reconciliation.as_ref().context("memory_reconciliation missing")?;
        assert_eq!(recon["carveout_bytes"].as_u64(), Some(slice as u64));
        assert_eq!(recon["carveout_pad_bytes"].as_u64(), Some(0));
        drop(_ws_dev);
        drop(arena);

        // Case C: Unconsumed oversized pending lease is released by PendingCarveoutGuard.
        attic::install(make_lease((4 * slice) as u64)?);
        assert_eq!(attic::pending_bytes(), (4 * slice) as u64);
        {
            let _guard = super::PendingCarveoutGuard;
            let layout = WeightArenaLayout::new("experts/spark-small-test", [("layer.0".into(), 1 << 20)])?;
            let _small = DeviceWeightArena::new(device, layout, ArenaTag::experts("experts/spark-exl3"))?;
            assert_eq!(attic::pending_bytes(), (4 * slice) as u64);
        }
        assert_eq!(attic::pending_bytes(), 0, "guard must release unconsumed lease after load");
        Ok(())
    }
}

/// Upper bound on concurrent pre-classification peek phases spawned by a worker accept loop so
/// silent TCP peers (up to `DEFAULT_REMOTE_ARENA_PEEK_TIMEOUT` = 60 s peek timeout) never stall
/// `accept()` or starve legacy/RACT dispatch. Released immediately after
/// `peek_is_remote_arena_control_with_timeout` finishes.
const MAX_CONCURRENT_WORKER_PEEK_HANDLERS: usize = 64;
/// Hard upper bound on total concurrent worker connection handler threads (pre-classification
/// peek plus active `serve_stream` / `on_legacy` handlers) so a sustained connection flood cannot
/// exhaust OS threads or file descriptors.
const MAX_CONCURRENT_WORKER_ACTIVE_HANDLERS: usize = 256;

#[derive(Clone)]
struct WorkerAcceptCounters {
    peek: Arc<std::sync::atomic::AtomicUsize>,
    active: Arc<std::sync::atomic::AtomicUsize>,
    max_peek: usize,
    max_active: usize,
}

impl WorkerAcceptCounters {
    fn new() -> Self {
        Self {
            peek: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            active: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            max_peek: MAX_CONCURRENT_WORKER_PEEK_HANDLERS,
            max_active: MAX_CONCURRENT_WORKER_ACTIVE_HANDLERS,
        }
    }

    #[cfg(test)]
    fn with_limits(max_peek: usize, max_active: usize) -> Self {
        Self {
            peek: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            active: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            max_peek,
            max_active,
        }
    }
}

struct AcceptHandlerPermit(Arc<std::sync::atomic::AtomicUsize>);

impl AcceptHandlerPermit {
    fn try_acquire(counter: &Arc<std::sync::atomic::AtomicUsize>, limit: usize) -> Option<Self> {
        let mut cur = counter.load(Ordering::Acquire);
        loop {
            if cur >= limit {
                return None;
            }
            match counter.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(Self(Arc::clone(counter))),
                Err(next) => cur = next,
            }
        }
    }
}

impl Drop for AcceptHandlerPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Spawns a per-connection handler thread bounded by dual permit caps:
/// - `peek` (`MAX_CONCURRENT_WORKER_PEEK_HANDLERS` = 64): held ONLY across
///   `peek_is_remote_arena_control_with_timeout` (up to `DEFAULT_REMOTE_ARENA_PEEK_TIMEOUT` = 60 s
///   on silent TCP peers) and dropped BEFORE dispatching `serve_stream` or `on_legacy`, so active
///   handlers cannot starve new accepts and silent peers cannot stall the worker's single accept
///   thread.
/// - `active` (`MAX_CONCURRENT_WORKER_ACTIVE_HANDLERS` = 256): acquired before spawning and held
///   for the full lifetime of `serve_stream` / `on_legacy`, so total OS threads and FDs remain
///   strictly bounded under any connection flood.
///
/// Logs and drops the stream if either cap is reached or thread spawn fails (never crashes the
/// worker accept loop).
fn spawn_classified_connection<D, F>(
    stream: std::net::TcpStream,
    rank: usize,
    counters: &WorkerAcceptCounters,
    remote_arenas: Arc<cuteafd_transport::remote_arena::SparkRemoteArenaHost<D>>,
    on_legacy: F,
) where
    D: cuteafd_transport::remote_arena::RemoteArenaResponderDriver + 'static,
    F: FnOnce(std::net::TcpStream) + Send + 'static,
{
    spawn_classified_connection_with_timeout(
        stream,
        rank,
        counters,
        remote_arenas,
        cuteafd_transport::remote_arena::DEFAULT_REMOTE_ARENA_PEEK_TIMEOUT,
        on_legacy,
    );
}

fn classify_and_dispatch_connection<D, F>(
    stream: std::net::TcpStream,
    rank: usize,
    peek_permit: AcceptHandlerPermit,
    remote_arenas: Arc<cuteafd_transport::remote_arena::SparkRemoteArenaHost<D>>,
    peek_timeout: Duration,
    on_legacy: F,
) where
    D: cuteafd_transport::remote_arena::RemoteArenaResponderDriver + 'static,
    F: FnOnce(std::net::TcpStream),
{
    let _ = stream.set_nonblocking(false);
    let peer = stream.peer_addr().ok();
    let peek_started = Instant::now();
    let classification =
        cuteafd_transport::remote_arena::peek_control_stream_kind_with_timeout(
            &stream,
            peek_timeout,
        );
    drop(peek_permit);
    match classification {
        Ok(cuteafd_transport::remote_arena::ControlStreamKind::RemoteArena) => {
            if let Err(error) = remote_arenas.serve_stream(stream) {
                tracing::warn!(rank, ?peer, %error, "RemoteArena control stream failed");
            }
        }
        Ok(cuteafd_transport::remote_arena::ControlStreamKind::Legacy) => on_legacy(stream),
        Ok(cuteafd_transport::remote_arena::ControlStreamKind::CleanEof) => {
            tracing::debug!(
                rank,
                peer = %peer.map_or_else(|| "<unknown>".to_owned(), |addr| addr.to_string()),
                "ignoring clean EOF on worker control connection before header"
            );
        }
        Err(error) => {
            tracing::warn!(
                rank,
                peer = %peer.map_or_else(|| "<unknown>".to_owned(), |addr| addr.to_string()),
                elapsed_ms = peek_started.elapsed().as_millis() as u64,
                timeout_ms = peek_timeout.as_millis() as u64,
                kind = ?error.kind(),
                %error,
                "dropping connection after RemoteArena control peek failed"
            );
        }
    }
}

fn handle_roce_bootstrap_connection(
    stream: std::net::TcpStream,
    max_frame_bytes: usize,
    protocol_v2_timing: bool,
    ring_budget: Arc<cuteafd_transport::RingBudget>,
    worker_selection: &cuteafd_transport::worker_selection::InstalledModelAdmission,
    expert_grouping: Option<&cuteafd_transport::worker_selection::InstalledExpertGrouping>,
    admit: &mpsc::SyncSender<LocalVerbsExpertConnection>,
) {
    let admitted = LocalVerbsExpertConnection::accept_with_grouping(
        stream,
        max_frame_bytes,
        protocol_v2_timing,
        ring_budget,
        Some(worker_selection),
        expert_grouping,
    );
    match admitted {
        Ok(connection) => {
            if admit.try_send(connection).is_err() {
                tracing::warn!("native RoCE admission queue full or stopped");
            }
        }
        // A coordinator placing its flows on a bonded port
        // probes, then connects its sessions separately.
        Err(error) if error.is::<cuteafd_transport::worker_selection::WorkerSelectionOnly>() => {
            tracing::debug!("acknowledged unchanged worker selection")
        }
        Err(error) if error.is::<cuteafd_transport::traffic::TrafficProbeOnly>() => {}
        Err(error) if error.is::<cuteafd_transport::FlowProbesOnly>() => {
            tracing::debug!("served RDMA flow probes")
        }
        Err(error) => {
            tracing::warn!(%error, "native RoCE bootstrap failed")
        }
    }
}

fn spawn_classified_connection_with_timeout<D, F>(
    stream: std::net::TcpStream,
    rank: usize,
    counters: &WorkerAcceptCounters,
    remote_arenas: Arc<cuteafd_transport::remote_arena::SparkRemoteArenaHost<D>>,
    peek_timeout: Duration,
    on_legacy: F,
) where
    D: cuteafd_transport::remote_arena::RemoteArenaResponderDriver + 'static,
    F: FnOnce(std::net::TcpStream) + Send + 'static,
{
    let Some(active_permit) = AcceptHandlerPermit::try_acquire(&counters.active, counters.max_active)
    else {
        tracing::warn!(
            rank,
            limit = counters.max_active,
            "worker active connection handler cap reached; dropping incoming connection"
        );
        return;
    };
    let Some(peek_permit) = AcceptHandlerPermit::try_acquire(&counters.peek, counters.max_peek)
    else {
        tracing::warn!(
            rank,
            limit = counters.max_peek,
            "worker connection classifier cap reached; dropping incoming connection"
        );
        return;
    };
    if let Err(error) = thread::Builder::new()
        .name(format!("worker-ctl-r{rank}"))
        .spawn(move || {
            let _active_permit = active_permit;
            classify_and_dispatch_connection(
                stream,
                rank,
                peek_permit,
                remote_arenas,
                peek_timeout,
                on_legacy,
            );
        })
    {
        tracing::warn!(rank, %error, "failed to spawn worker connection handler");
    }
}

struct SettledRemoteEngramLoad {
    arena: Option<cuteafd_ffi::thp_arena::ThpHostArena>,
    outcome: cuteafd_core::RemoteEngramAdmissionOutcome,
    arena_bytes: usize,
    delivered_bytes: u64,
    passes_committed: usize,
}

/// Settles any requested Remote Engram host-arena load (either SparkNest contiguous bulk push or
/// Spark-local parallel mount read) prior to `ModelAdmissionResponse` ack across both
/// empty-selection and expert-serving Spark workers, keeping outcome mapping and
/// warning/rejection behavior identical across both worker paths (Review `#1729 Nit 1`).
fn settle_remote_engram_load(
    library: &NativeLibrary,
    config: &NativeExpertServiceConfig,
    stream: &mut std::net::TcpStream,
    remote_engram: Option<cuteafd_transport::worker_selection::RemoteEngramSelection>,
    worker_role: &'static str,
) -> Result<SettledRemoteEngramLoad> {
    let Some(engram) = remote_engram else {
        return Ok(SettledRemoteEngramLoad {
            arena: None,
            outcome: cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested,
            arena_bytes: 0,
            delivered_bytes: 0,
            passes_committed: 0,
        });
    };
    let loaded = if engram.push_host_arena {
        // Settle the SparkNest push group, interleave if paired, AND convert to `ThpHostArena`
        // BEFORE acknowledging `ModelAdmissionResponse` (Review #1714 (1)).
        super::push::catch_startup("Remote Engram host-arena push", || {
            super::push::load_remote_engram_host_arena(library, config, engram, stream)
        })
    } else {
        // Non-SparkNest local/NFS snapshot: each Spark opens its required Engram shards directly
        // and reads/interleaves its assigned columns in parallel (zero coordinator involvement;
        // missing/truncated shards fail closed by exact shard path).
        super::push::catch_startup("Remote Engram local-mount load", || {
            super::push::load_remote_engram_local_mount(config, engram)
        })
    };
    match loaded {
        Ok(super::push::RemoteEngramPushOutcome::Accepted {
            arena,
            arena_bytes,
            delivered_bytes,
            passes_committed,
        }) => Ok(SettledRemoteEngramLoad {
            arena: Some(arena),
            outcome: cuteafd_core::RemoteEngramAdmissionOutcome::Accepted,
            arena_bytes,
            delivered_bytes,
            passes_committed,
        }),
        Ok(super::push::RemoteEngramPushOutcome::Declined { reason }) => {
            tracing::warn!(
                rank = config.rank,
                worker_role,
                push_host_arena = engram.push_host_arena,
                %reason,
                "Spark worker Remote Engram host-arena load declined cleanly; continuing without prepopulated arena"
            );
            Ok(SettledRemoteEngramLoad {
                arena: None,
                outcome: cuteafd_core::RemoteEngramAdmissionOutcome::Declined { reason },
                arena_bytes: 0,
                delivered_bytes: 0,
                passes_committed: 0,
            })
        }
        Err(error) => {
            let error = load_watch::cause(error);
            let _ = cuteafd_transport::worker_selection::reject_worker_selection(stream, &error);
            Err(error)
        }
    }
}

fn run_empty_selection(
    listener: TcpListener,
    rank: usize,
    installed: Arc<cuteafd_transport::worker_selection::InstalledModelAdmission>,
    remote_arenas: Arc<
        cuteafd_transport::remote_arena::SparkRemoteArenaHost<
            cuteafd_transport::remote_arena::NativeRemoteArenaResponderDriver,
        >,
    >,
    fatal_wake: crate::shared::qwen3_asr::WorkerFatalWake,
) -> Result<()> {
    listener.set_nonblocking(true)?;
    let counters = WorkerAcceptCounters::new();
    loop {
        fatal_wake.check_fatal()?;
        let stream = match listener.accept() {
            Ok((stream, _)) => stream,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(50));
                continue;
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.into()),
        };
        let installed = Arc::clone(&installed);
        spawn_classified_connection(
            stream,
            rank,
            &counters,
            Arc::clone(&remote_arenas),
            move |mut stream| {
                let result = (|| -> Result<()> {
                    let repeated =
                        cuteafd_transport::worker_selection::receive_worker_selection_with_preweight(
                            &stream,
                            rank,
                            0,
                            installed.session_id(),
                            Duration::from_secs(30),
                            None::<
                                fn() -> Result<
                                    cuteafd_transport::worker_selection::PreweightMemorySample,
                                >,
                            >,
                        )?;
                    installed.require_same(&repeated)?;
                    installed.acknowledge(&mut stream)
                })();
                if let Err(error) = result {
                    if error.is::<cuteafd_transport::traffic::TrafficProbeOnly>()
                        || error.is::<cuteafd_transport::worker_selection::NoRequest>()
                        || cuteafd_transport::worker_selection::is_disconnect(&error)
                    {
                        return;
                    }
                    let _ = cuteafd_transport::worker_selection::reject_worker_selection(
                        &mut stream,
                        &error,
                    );
                    tracing::warn!(%error, "empty worker rejects expert traffic or changed selection");
                }
            },
        );
    }
}

/// Device-resident ledger bytes: ordinary device allocations plus lent display carveout.
pub(super) fn device_bytes(snapshot: &cuteafd_ffi::memory_ledger::Snapshot, device: i32) -> usize {
    use cuteafd_ffi::memory_ledger::Space;
    snapshot.total(Space::Device, device) + snapshot.total(Space::Carveout, device)
}

pub(super) fn retained_workspace(before_device: usize, after_device: usize, resident: u64,
    before_pinned: usize, after_pinned: usize) -> Result<(u64, u64)> {
    let retained = after_device.checked_sub(before_device)
        .context("worker device ledger decreased across expert loading")?;
    let workspace = u64::try_from(retained)?.checked_sub(resident)
        .context("resident owners exceed retained worker device ledger delta")?;
    let pinned = after_pinned.checked_sub(before_pinned)
        .context("worker pinned ledger decreased across expert loading")?;
    Ok((workspace, u64::try_from(pinned)?))
}

fn worker_reconciliation_provenance(config: &NativeExpertServiceConfig) -> serde_json::Value {
    use sha2::{Digest, Sha256};
    let hash = |path: &std::path::Path| -> Option<String> {
        let mut file = std::fs::File::open(path).ok()?;
        let mut digest = Sha256::new();
        std::io::copy(&mut file, &mut digest).ok()?;
        Some(format!("{:x}", digest.finalize()))
    };
    let programs = config.library.parent().map(|path| path.join("../share/PROGRAMS.json"));
    serde_json::json!({"native_sha256": hash(&config.library),
        "programs_sha256": programs.as_deref().and_then(hash),
        "snapshot": config.snapshot, "rank": config.rank, "world": config.world,
        "capacity": config.capacity, "selected_layers": config.selected_layers,
        "source_commit": cuteafd_core::build_identity().commit(), "source_dirty": cuteafd_core::build_identity().dirty(),
        "toolchain": env!("CUTEAFD_BUILD_TOOLCHAIN")})
}

/// Same-process worker memory deltas across `[preweight_sample, pre_expert_baseline]`.
///
/// Proves whether any `MemAvailable` shift during coordinator weight push came from
/// this worker (device/carveout ledger, pinned ledger, or same-PID `VmRSS`) versus
/// an external host process sharing GB10 unified memory (e.g., `sparknestd`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PreweightBaselineDeltas {
    device_bytes: i64,
    pinned_bytes: i64,
    rss_bytes: Option<i64>,
}

impl PreweightBaselineDeltas {
    fn between(
        before: &cuteafd_ffi::memory_ledger::Snapshot,
        after: &cuteafd_ffi::memory_ledger::Snapshot,
        device: i32,
        before_rss: Option<u64>,
        after_rss: Option<u64>,
    ) -> Result<Self> {
        use cuteafd_ffi::memory_ledger::Space;
        let device_delta = i64::try_from(device_bytes(after, device))?
            .checked_sub(i64::try_from(device_bytes(before, device))?)
            .context("preweight-to-baseline device ledger delta overflow")?;
        let pinned_delta = i64::try_from(after.total(Space::Pinned, -1))?
            .checked_sub(i64::try_from(before.total(Space::Pinned, -1))?)
            .context("preweight-to-baseline pinned ledger delta overflow")?;
        let rss_delta = match (before_rss, after_rss) {
            (Some(b), Some(a)) => Some(
                i64::try_from(a)?
                    .checked_sub(i64::try_from(b)?)
                    .context("preweight-to-baseline process RSS delta overflow")?,
            ),
            _ => None,
        };
        Ok(Self {
            device_bytes: device_delta,
            pinned_bytes: pinned_delta,
            rss_bytes: rss_delta,
        })
    }
}

fn current_process_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_status_vm_rss_bytes(&status)
}

fn parse_status_vm_rss_bytes(status: &str) -> Option<u64> {
    let line = status.lines().find_map(|line| line.strip_prefix("VmRSS:"))?;
    let mut tokens = line.split_whitespace();
    let kib: u64 = tokens.next()?.parse().ok()?;
    (tokens.next() == Some("kB") && tokens.next().is_none()).then(|| kib.checked_mul(1024))?
}

fn measured_worker_runtime(library: &NativeLibrary,
    baseline: &cuteafd_ffi::memory_ledger::Snapshot, resident: u64, census: &super::census::Census,
    config: &NativeExpertServiceConfig, baseline_allocatable: Option<(usize, usize)>,
    post_modules_allocatable: Option<(usize, usize)>,
    worker_session_id: u64, preweight_deltas: Option<PreweightBaselineDeltas>)
    -> Result<cuteafd_core::SparkRuntimeInventory> {
    use cuteafd_ffi::memory_ledger::{self, Space};
    let device = library.cuda_get_device()?;
    let inventory = crate::shared::inventory::RuntimeInventory::measure(library, &[device],
        crate::shared::inventory::InventoryPhase::PostLoad, |_| Ok(()))?;
    let retained = memory_ledger::snapshot();
    let carveout_bytes = retained.total(Space::Carveout, device)
        .checked_sub(baseline.total(Space::Carveout, device))
        .context("worker carveout ledger decreased across expert loading")?;
    let carveout_pad = retained.carveout_pad(device)
        .checked_sub(baseline.carveout_pad(device))
        .context("worker carveout pad decreased across expert loading")?;
    let resident_backed = resident.checked_add(u64::try_from(carveout_pad)?)
        .context("worker resident backing overflow")?;
    let (workspace_bytes, pinned_workspace_bytes) = retained_workspace(
        // A carveout-backed arena's lent bytes are device memory to CUDA, recorded
        // in their own ledger space (outside MemAvailable): count both spaces,
        // and charge any whole-2 MiB carveout rounding pad to weights, not workspace.
        device_bytes(baseline, device), device_bytes(&retained, device), resident_backed,
        baseline.total(Space::Pinned, -1), retained.total(Space::Pinned, -1))?;
    let sample = inventory.gpus.into_iter().next().context("worker runtime sample missing")?;
    let mut detail = census.detail(baseline, &retained, device)?;
    let (free, total) = library.cuda_physical_memory_info()?;
    detail.memory_reconciliation = Some(serde_json::json!({"schema_version": 1,
        "cuda_free_bytes": free, "cuda_total_bytes": total, "cuda_used_bytes": total.saturating_sub(free),
        "admission_free_bytes": sample.free_bytes, "admission_total_bytes": sample.total_bytes,
        "carveout_bytes": carveout_bytes, "carveout_pad_bytes": carveout_pad,
        "baseline_allocatable_free_bytes": baseline_allocatable.map(|(free, _)| free),
        "baseline_allocatable_total_bytes": baseline_allocatable.map(|(_, total)| total),
        "after_expert_modules_allocatable_free_bytes": post_modules_allocatable.map(|(free, _)| free),
        "after_expert_modules_allocatable_total_bytes": post_modules_allocatable.map(|(_, total)| total),
        "preweight_to_baseline_device_delta_bytes": preweight_deltas.map(|d| d.device_bytes),
        "preweight_to_baseline_pinned_delta_bytes": preweight_deltas.map(|d| d.pinned_bytes),
        "preweight_to_baseline_rss_delta_bytes": preweight_deltas.and_then(|d| d.rss_bytes),
        "baseline_phase": "post-media before expert modules and weights; same boundary as retained-owner ledger",
        "baseline_unavailable_reason": baseline_allocatable.is_none().then_some("pre-weight allocatable sample unavailable"),
        "sample_phase": "retained owners before endpoint rings",
        "endpoint_rings_allocated": false,
        "admission_measurement": "GB10 MemAvailable/cgroup-bounded headroom; discrete CUDA allocatable",
        "cuda_measurement": "raw CUDA physical total minus free; not NVML; page cache may differ",
        "device": device, "arch": sample.arch, "driver": sample.driver,
        "worker_session_id": worker_session_id,
        "source_commit": cuteafd_core::build_identity().commit(), "source_dirty": cuteafd_core::build_identity().dirty(),
        "toolchain": env!("CUTEAFD_BUILD_TOOLCHAIN"),
        "provenance": worker_reconciliation_provenance(config),
        "graph_capture_sites": [], "graph_status": "live worker Execution::launch uses eager execution; no capture/replay call sites"
    }));
    Ok(cuteafd_core::SparkRuntimeInventory { detail, sample, workspace_bytes, pinned_workspace_bytes })
}

struct Admission {
    stop: Arc<AtomicBool>,
}
impl Drop for Admission {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

pub(super) fn run(mut config: NativeExpertServiceConfig, listen: &str) -> Result<()> {
    ensure!(
        config.rank < config.world && (1..=8).contains(&config.world),
        "native rank must be below the launched Spark world"
    );
    // The checkpoint fixes the process expert geometry before the native
    // library loads, so its helpers and every wire size agree with it.
    let view = {
        use cuteafd_loader_placement::{
            families::deepseek_v41::v41_catalog::fitq2,
            plan::checkpoint::CheckpointView,
        };
        // V4.1 co-hosted vision and Engram have independent role readers.
        // The expert source only needs the routed tensors and their signs.
        if config.snapshot.join(cuteafd_loader_io::formats::fitq2::MANIFEST).try_exists()?
            && fitq2::is_v41_fitq2(&CheckpointView::select_config(&config.snapshot, config.attention.mode())?)
        {
            fitq2::routed_view(&config.snapshot)?
        } else {
            config.attention.select(&config.snapshot)?
        }
    };
    let inventory = cuteafd_loader_placement::plan::Checkpoint::inventory_view(&view)?;
    let family = cuteafd_loader::plan::family_registry::detect(&inventory).map_or("", |family| family.id());
    config.attention.validate_view(&view)?;
    let mut experts = super::Experts::open(&config, &view, family)?;
    experts.require_bootstrap_wire(config.spark_world()?)?;
    let geometry = experts.geometry()?;
    let skip_compute = std::env::var("CUTEAFD_EXPERTD_SKIP_COMPUTE").is_ok_and(|v| v == "1");
    ensure!(!skip_compute || !geometry.fp32_combined_reply(), "ERNIE Spark requires native FP32 expert computation");
    config.native_spark_roles = experts.native_spark_roles();
    // Ergo resolves its reply wires once, from the coordinator's forwarded keys and this
    // view's sidecar entry; every other family takes the transform's family check.
    if family == "ergo" {
        let catalog = experts.catalog().context("Ergo Spark experts need their catalog")?;
        let native = cuteafd_loader_ergo::families::ergo::NativeSparkFormat::from_exl3(catalog.exl3().is_some());
        config.ergo_replies = Some(cuteafd_loader_ergo::families::ergo::replies::ErgoPartialPolicy::resolve(
            cuteafd_loader_ergo::families::ergo::replies::ReplyInputs::requested(native,
                cuteafd_loader_ergo::families::ergo::reply_ref::sidecar(&view), config.world))?);
    } else {
        cuteafd_core::spark_reply::requested_transform().unwrap_or_default().admit(Some(family), cuteafd_core::spark_reply::requested())?;
    }
    cuteafd_core::set_expert_geometry(geometry).map_err(|fixed| {
        anyhow::anyhow!("expert geometry is already {fixed:?}; the checkpoint needs {geometry:?}")
    })?;
    drop(inventory);
    let mut census = super::census::Census::new();
    census.sample("before_native_library", None)?;
    // SAFETY: this owner outlives media, weights, retained modules, RemoteArena hosts and executions.
    let library = Arc::new(unsafe { NativeLibrary::load(&config.library) }?);
    census.identify_device(&library)?;
    let worker_session_id = cuteafd_transport::worker_selection::generate_worker_session_id();
    let mut media_probe = crate::shared::vision::media_census::Probe {
        enabled: census.enabled(), device: None, worker: Some((config.rank, worker_session_id)),
    };
    media_probe.mark("before_context_bind", None);
    census.sample("before_context", None)?;
    // cudaGetDevice can report the default ordinal with no context current.
    // Bind its runtime primary context on this execution owner before warming
    // any backend's modules, even when the optional census is disabled.
    library.cuda_bind_first_context(library.cuda_get_device()?)?;
    library.cuda_device_synchronize()?;
    let worker_device_id = library.cuda_get_device()?;
    media_probe.device = Some(worker_device_id);
    media_probe.mark("after_context_sync", None);
    if census.enabled() {
        census.sample("after_context_before_media", Some(&library))?;
    }
    // Capture the baseline after primary CUDA context bind and BEFORE any retained
    // media encoder allocates weights, scratch, or cuBLAS state.
    let worker_device_info = library.cuda_device_info(worker_device_id)?;
    let worker_sm_major = u32::try_from(worker_device_info.compute_capability_major)?;
    let worker_sm_minor = u32::try_from(worker_device_info.compute_capability_minor)?;
    let worker_arch = format!("sm_{worker_sm_major}{worker_sm_minor}");
    let worker_device_name = {
        // SAFETY: the native info call NUL-terminates every fixed-width string field.
        let raw = unsafe { std::ffi::CStr::from_ptr(worker_device_info.name.as_ptr()) }
            .to_string_lossy()
            .trim()
            .to_owned();
        if raw.is_empty() { format!("cuda:{worker_device_id}") } else { raw }
    };
    let pre_media_allocatable = media_probe.read("pre_media", None, || library.cuda_allocatable_memory_info())
        .context("query Spark pre-media allocatable memory")?;
    // The vision/audio encoders and any co-hosted Spark sidecars load in this
    // process/device's primary CUDA context, never beside expertd in a second
    // process. Charge both before PreweightMemorySample and before borrow_carveout().
    let fatal_wake = crate::shared::qwen3_asr::WorkerFatalWake::new();
    let (_encoder, _audio_encoder, encoder_reserved) = crate::shared::vision::worker::start_encoders(
        crate::shared::vision::worker::WorkerRole::CoHosted,
        config.encoder.as_ref(), config.audio_encoder.as_ref(), &view,
        config.library.clone(), config.device_budget as u64)?;
    let sidecar_remaining_budget = (config.device_budget as u64)
        .checked_sub(encoder_reserved)
        .context("media reservation exceeds Spark budget")?;
    let running_sidecars = if let Some(sidecar_cfg) = config.sidecars.as_ref() {
        let initial_sample = cuteafd_transport::worker_selection::PreweightMemorySample {
            rank: config.rank,
            world: config.world,
            session_id: worker_session_id,
            device_id: worker_device_id,
            device_name: worker_device_name.clone(),
            arch: worker_arch.clone(),
            sm_major: worker_sm_major,
            sm_minor: worker_sm_minor,
            phase: cuteafd_transport::worker_selection::PreweightSamplePhase::PostMediaPreweight,
            physical_bytes: pre_media_allocatable.1 as u64,
            free_bytes: pre_media_allocatable.0 as u64,
            pre_media_free_bytes: Some(pre_media_allocatable.0 as u64),
            media_reserved_bytes: encoder_reserved,
            source: format!(
                "live spark{} pre-weight with sidecars ({worker_arch}, {worker_device_name}, session={worker_session_id:#018x})",
                config.rank
            ),
        };
        Some(crate::shared::qwen3_asr::start_spark_sidecars(
            sidecar_cfg,
            config.library.clone(),
            sidecar_remaining_budget,
            initial_sample,
            fatal_wake.clone(),
        )?)
    } else {
        None
    };
    let sidecar_reserved = running_sidecars
        .as_ref()
        .map_or(0, crate::shared::qwen3_asr::RunningSparkSidecars::reserved_bytes);
    let reserved = encoder_reserved
        .checked_add(sidecar_reserved)
        .context("media + sidecar reservation overflow")?;
    let media_loaded = _encoder.is_some() || _audio_encoder.is_some() || running_sidecars.is_some();
    if media_loaded {
        // Drop media + sidecar upload transients before serving any post-media pre-weight
        // rendezvous sample so live headroom reflects only retained owners.
        media_probe.mark("before_staging_release", Some(reserved));
        library.release_sync_h2d_staging()?;
        media_probe.mark("after_staging_release", Some(reserved));
        if let Some(sidecars) = &running_sidecars {
            let (free, total) = media_probe.read("post_sidecar", Some(reserved), || library.cuda_allocatable_memory_info())
                .context("query Spark post-sidecar allocatable memory")?;
            ensure!(
                total == pre_media_allocatable.1,
                "Spark rank {} physical capacity changed across media/sidecar load ({} -> {})",
                config.rank,
                pre_media_allocatable.1,
                total
            );
            sidecars.update_preweight_sample(
                cuteafd_transport::worker_selection::PreweightMemorySample {
                    rank: config.rank,
                    world: config.world,
                    session_id: worker_session_id,
                    device_id: worker_device_id,
                    device_name: worker_device_name.clone(),
                    arch: worker_arch.clone(),
                    sm_major: worker_sm_major,
                    sm_minor: worker_sm_minor,
                    phase: cuteafd_transport::worker_selection::PreweightSamplePhase::PostMediaPreweight,
                    physical_bytes: total as u64,
                    free_bytes: free as u64,
                    pre_media_free_bytes: Some(pre_media_allocatable.0 as u64),
                    media_reserved_bytes: reserved,
                    source: format!(
                        "live spark{} pre-weight with sidecars ({worker_arch}, {worker_device_name}, session={worker_session_id:#018x}, allocatable {free}/{total})",
                        config.rank
                    ),
                },
            );
        }
    }
    census.sample("after_media_owners_before_expert_bootstrap", None)?;
    let mut preweight_ledger = cuteafd_ffi::memory_ledger::snapshot();
    let mut preweight_rss_bytes = current_process_rss_bytes();
    config.device_budget = config.device_budget.checked_sub(usize::try_from(reserved)?)
        .context("media reservation exceeds Spark budget")?;
    // Media may be admitted first, but expert allocation waits for the one
    // coordinator-authoritative selection. Bootstrap-ready is not weights-ready.
    let (listener, mut stream, selection, watch) = {
        let listener = TcpListener::bind(listen)?;
        listener.set_nonblocking(true)?;
        tracing::info!(
            rank = config.rank,
            world = config.world,
            session_id = format_args!("{worker_session_id:#018x}"),
            arch = %worker_arch,
            device = worker_device_id,
            media_loaded,
            media_reserved_bytes = reserved,
            "native worker bootstrap ready"
        );
        let deadline = Instant::now() + Duration::from_secs(1200);
        use cuteafd_transport::worker_selection::WorkerStart;
        let (mut stream, start) = loop {
            fatal_wake.check_fatal()?;
            ensure!(Instant::now() < deadline, "coordinator worker selection timed out");
            match listener.accept() {
                Ok((stream, _)) => match cuteafd_transport::worker_selection::receive_worker_start(
                    &stream,
                    config.rank,
                    config.world,
                    Some(worker_session_id),
                    deadline.saturating_duration_since(Instant::now()).min(cuteafd_transport::worker_selection::REQUEST_WAIT),
                    Some(|| {
                        let (free, total) = media_probe.read("rendezvous", Some(reserved), || library.cuda_allocatable_memory_info())
                            .context("query Spark allocatable pre-weight memory")?;
                        preweight_ledger = cuteafd_ffi::memory_ledger::snapshot();
                        preweight_rss_bytes = current_process_rss_bytes();
                        let (phase, pre_media_free_bytes, media_reserved_bytes) = if media_loaded {
                            ensure!(
                                total == pre_media_allocatable.1,
                                "Spark rank {} physical capacity changed across media load ({} -> {})",
                                config.rank,
                                pre_media_allocatable.1,
                                total
                            );
                            (
                                cuteafd_transport::worker_selection::PreweightSamplePhase::PostMediaPreweight,
                                Some(pre_media_allocatable.0 as u64),
                                reserved,
                            )
                        } else {
                            (
                                cuteafd_transport::worker_selection::PreweightSamplePhase::PreMediaPreweight,
                                None,
                                0,
                            )
                        };
                        Ok(cuteafd_transport::worker_selection::PreweightMemorySample {
                            rank: config.rank,
                            world: config.world,
                            session_id: worker_session_id,
                            device_id: worker_device_id,
                            device_name: worker_device_name.clone(),
                            arch: worker_arch.clone(),
                            sm_major: worker_sm_major,
                            sm_minor: worker_sm_minor,
                            phase,
                            physical_bytes: total as u64,
                            free_bytes: free as u64,
                            pre_media_free_bytes,
                            media_reserved_bytes,
                            source: format!(
                                "live spark{} pre-weight rendezvous ({worker_arch}, {worker_device_name}, session={worker_session_id:#018x}, phase={phase:?}, allocatable {free}/{total})",
                                config.rank
                            ),
                        })
                    }),
                    |selection| experts.verify_pool_selection(&config, selection, worker_session_id),
                ) {
                    Ok(selection) => break (stream, selection),
                    Err(error)
                        if error.is::<cuteafd_transport::traffic::TrafficProbeOnly>()
                            || error.is::<cuteafd_transport::worker_selection::PreweightProbeOnly>() =>
                    {
                        continue
                    }
                    Err(error) if error.is::<cuteafd_transport::worker_selection::NoRequest>() => {
                        tracing::info!(rank = config.rank, "coordinator connected but requested nothing; still waiting");
                    }
                    Err(error) => return Err(error),
                },
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(100)),
                Err(error) => return Err(error.into()),
            }
        };
        let selection = match start {
            WorkerStart::Complete(selection) => selection,
            WorkerStart::Pool(rank) => {
                // Exercise the full private handoff without exposing the host
                // to the listener or publishing a Ready for this assignment.
                cuteafd_transport::worker_selection::check_coordinator(&stream)?;
                let loaded = {
                    let _pending_carveout = PendingCarveoutGuard;
                    borrow_carveout(rank.resident_bytes() as u64);
                    let client = cuteafd_loader_placement::push_load::PushClient::default();
                    rank.load(&library, &mut stream, &client)
                };
                let loaded = loaded.and_then(|mut rank| {
                    use cuteafd_transport::remote_arena::{
                        LinuxThpSystem, NativeRemoteArenaResponderDriver, SparkRemoteArenaHost,
                    };
                    let host = SparkRemoteArenaHost::new(
                        config.rank,
                        worker_session_id,
                        Arc::new(NativeRemoteArenaResponderDriver::new(Arc::clone(&library))),
                        None,
                    );
                    let mut generation = rank
                        .executions(&stream, &LinuxThpSystem)?
                        .arm_writeback(host)?;
                    ensure!(
                        generation.pin_writeback()?.is_none(),
                        "unexpected writeback commitment before Spark pool admission"
                    );
                    drop(generation);
                    Ok(rank)
                });
                return Err(super::pool::LoadedRank::reject(loaded, &mut stream));
            }
        };
        let selected = (|| -> Result<_> {
            let identity = cuteafd_transport::worker_selection::WorkerIdentity::from_view(
                &view, geometry, config.spark_world()?)?;
            selection.validate_for(&identity)?;
            experts.admit_selection(&mut config, &selection)?;
            Ok(selection)
        })();
        let selection = match selected {
            Ok(selection) => selection,
            Err(error) => {
                let _ = cuteafd_transport::worker_selection::reject_worker_selection(&mut stream, &error);
                return Err(error);
            }
        };
        let watch = LoadWatch::new(&stream)?;
        if selection.ranges().is_empty() {
            let mut report = match (|| -> Result<cuteafd_core::ModelAdmissionResponse> {
                library.release_sync_h2d_staging()?;
                let baseline = cuteafd_ffi::memory_ledger::snapshot();
                let baseline_rss_bytes = current_process_rss_bytes();
                let preweight_deltas = PreweightBaselineDeltas::between(
                    &preweight_ledger,
                    &baseline,
                    worker_device_id,
                    preweight_rss_bytes,
                    baseline_rss_bytes,
                )?;
                Ok(cuteafd_core::ModelAdmissionResponse {
                    rank: u32::try_from(config.rank)?,
                    resident_bytes: 0,
                    slices: vec![],
                    runtime: measured_worker_runtime(
                        &library,
                        &baseline,
                        0,
                        &census,
                        &config,
                        None,
                        None,
                        worker_session_id,
                        Some(preweight_deltas),
                    )?,
                    mapped_ring_bytes: 0,
                    host_exchange_bytes: 0,
                    row_indices_bytes: 0,
                    remote_engram: cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested,
                })
            })() {
                Ok(report) => report,
                Err(error) => {
                    let _ = cuteafd_transport::worker_selection::reject_worker_selection(
                        &mut stream,
                        &error,
                    );
                    return Err(error);
                }
            };
            let settled_engram = settle_remote_engram_load(
                &library,
                &config,
                &mut stream,
                selection.remote_engram(),
                "empty",
            )?;
            report.remote_engram = settled_engram.outcome;
            let prepop_engram = settled_engram.arena;
            let remote_engram_bytes = settled_engram.arena_bytes;
            let remote_engram_delivered_bytes = settled_engram.delivered_bytes;
            let remote_engram_passes = settled_engram.passes_committed;
            let installed = match cuteafd_transport::worker_selection::InstalledModelAdmission::new(
                config.rank,
                selection,
                Some(report),
            )
            .and_then(|installed| installed.with_session_id(worker_session_id))
            {
                Ok(installed) => installed,
                Err(error) => {
                    drop(prepop_engram);
                    let _ = cuteafd_transport::worker_selection::reject_worker_selection(
                        &mut stream,
                        &error,
                    );
                    return Err(error);
                }
            };
            installed.acknowledge(&mut stream)?;
            drop(watch);
            tracing::info!(
                rank = config.rank,
                world = config.world,
                layer_ids = ?installed.selection().layers(),
                layers = 0,
                resident_bytes = 0,
                remote_engram_bytes,
                remote_engram_delivered_bytes,
                remote_engram_passes,
                "native empty expert worker ready"
            );
            let remote_arenas = Arc::new(
                cuteafd_transport::remote_arena::SparkRemoteArenaHost::new(
                    config.rank,
                    worker_session_id,
                    Arc::new(
                        cuteafd_transport::remote_arena::NativeRemoteArenaResponderDriver::new(
                            Arc::clone(&library),
                        ),
                    ),
                    prepop_engram,
                ),
            );
            return run_empty_selection(
                listener,
                config.rank,
                Arc::new(installed),
                remote_arenas,
                fatal_wake,
            );
        }
        (listener, stream, selection, watch)
    };
    // Every endpoint shares the sealed finite allowance, fixed before loading.
    let ring_budget = worker_ring_budget(&config, geometry)?;
    tracing::info!(rdma_endpoints = config.rdma_endpoints, bf16_ingress = config.bf16_ingress,
        ring_budget_bytes = ring_budget.limit(), "Spark ring admission policy");
    // Remove upload transients left by media before taking the retained baseline.
    library.release_sync_h2d_staging()?;
    // Existing media owners belong to the baseline, not expert residency/workspace.
    let baseline = cuteafd_ffi::memory_ledger::snapshot();
    let baseline_allocatable = library.cuda_allocatable_memory_info().ok();
    let baseline_rss_bytes = current_process_rss_bytes();
    let preweight_deltas = PreweightBaselineDeltas::between(
        &preweight_ledger,
        &baseline,
        worker_device_id,
        preweight_rss_bytes,
        baseline_rss_bytes,
    )?;
    census.sample("before_expert_modules", Some(&library))?;
    // Experts with a per-expert output norm reply per-expert partials through the
    // shared epilogue programs, which the image's PROGRAMS.json carries. The same
    // declaration sizes the worker: a partial-reply epilogue never allocates the
    // weighted sum's token output owner.
    let epilogue = experts.epilogue();
    let partial_replies = epilogue == Exl3Epilogue::PartialReplies;
    let programs = (|| -> Result<_> {
        // Qwen4 MoE ranks bind their programs from the linked role table.
        let required = match &experts {
            super::Experts::Catalog(catalog) => super::modules::requires_programs(catalog)?,
            super::Experts::Qwen4Moe(_) => true,
            super::Experts::Fitq2(_) => cuteafd_core::spark_reply::requested().can_compress(),
        };
        if required {
            let path = config.library.parent().context("native library directory")?
                .join("../share/PROGRAMS.json");
            Ok(Some(library.programs()?.with_manifest(&path)?))
        } else { Ok(None) }
    })();
    let programs = match programs {
        Ok(programs) => programs,
        Err(error) => {
            let _ = cuteafd_transport::worker_selection::reject_worker_selection(&mut stream, &error);
            return Err(error);
        }
    };
    let modules = match &experts {
        super::Experts::Catalog(catalog) => super::modules::WarmModules::load(&library, catalog, &config, programs.as_ref()),
        super::Experts::Qwen4Moe(_) => (|| {
            ensure!(!cuteafd_core::spark_reply::requested().can_compress(),
                "Qwen4 MoE Spark ranks reply the BF16 combined sum only");
            Ok(super::modules::WarmModules::Qwen4Moe(programs.as_ref().context("Qwen4 MoE needs the linked program table")?))
        })(),
        super::Experts::Fitq2(source) => super::modules::WarmModules::load_fitq2(&library, source, &config, programs.as_ref()),
    };
    let mut modules = match modules {
        Ok(modules) => modules,
        Err(error) => {
            let _ = cuteafd_transport::worker_selection::reject_worker_selection(&mut stream, &error);
            return Err(error);
        }
    };
    // Sample post-module allocatable free right before carveout/weights so
    // `spark_row` can compare weight/workspace/page-table consumption cleanly
    // without expert program code, while keeping `baseline_allocatable` bound
    // to the pre-module rendezvous witness.
    let post_modules_allocatable = library.cuda_allocatable_memory_info().ok();
    census.sample("after_expert_modules_before_weights", Some(&library))?;
    let loaded = {
        borrow_carveout(u64::MAX);
        let _pending_carveout = PendingCarveoutGuard;
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("experts/weights");
        super::push::catch_startup("weight loading", || {
            // Before the arena: nothing is allocated for a start that is already over.
            load_watch::check()?;
            let push = selection.push_weights().then_some(&mut stream);
            match &experts {
                super::Experts::Catalog(catalog) => load_weights(&library, catalog, &config, &mut modules, push),
                super::Experts::Qwen4Moe(sources) => super::qwen4_moe::load(&library, sources, &config, modules.qwen4moe()?, push),
                super::Experts::Fitq2(source) => {
                    let prepared = modules.take_fitq2_plan()?;
                    super::backend::load_fitq2(&library, source, &config, prepared, push)
                }
            }
        })
    };
    if let super::Experts::Catalog(catalog) = &mut experts { catalog.finish_expert_reads(); }
    let (weights, remaining) = match loaded {
        Ok(loaded) => loaded,
        Err(error) => {
            let error = load_watch::cause(error);
            let _ = cuteafd_transport::worker_selection::reject_worker_selection(&mut stream, &error);
            return Err(error);
        }
    };
    // The loaders' synchronous uploads grew the library's pinned staging buffer
    // to the largest projection (hundreds of MB of unified memory on GB10);
    // requests stage far smaller rows, so drop it and let them regrow it.
    census.sample("after_expert_load_includes_weights_and_loader_code", Some(&library))?;
    let released = library.release_sync_h2d_staging()?;
    tracing::info!(released_bytes = released, "released load-time pinned upload staging");
    census.sample("before_retained_arenas", Some(&library))?;
    // RFC #573: a referenced phase derives this rank's reply directions once, after the down
    // weights are resident and before any execution owner, from the package's sidecar.
    let derived = (|| -> Result<_> {
        let (super::backend::Weights::Exl3(resident), Some(phases)) = (&weights, config.ergo_replies) else {
            return Ok(None);
        };
        if !phases.reference() {
            return Ok(None);
        }
        let sidecar = cuteafd_loader_ergo::families::ergo::reply_ref::Sidecar::open_view(&view)?
            .context("SPARK_REPLY_TRANSFORM=mean needs the package's reply_ref sidecar")?;
        let programs = programs.as_ref().context("reply-ref derivation needs the image's PROGRAMS.json")?;
        let started = std::time::Instant::now();
        // The derivation writes straight into the REMOTE_READ arena the coordinator reads.
        let table_bytes = resident.len() * crate::shared::experts::exl3::reply_ref::DirectionTable::LAYER_BYTES;
        let mut arena = cuteafd_ffi::thp_arena::ThpHostArena::allocate_spark_remote_arena(
            cuteafd_core::remote_arena::RemoteArenaOwner::ReplyRef, table_bytes)?;
        let table = {
            let _memory_scope = cuteafd_ffi::memory_ledger::scope("reply-ref/q");
            crate::shared::experts::exl3::reply_ref::derive(programs, &library, resident, &sidecar, config.world,
                &mut arena.as_mut_slice()[..table_bytes])?
        };
        tracing::info!(rank = config.rank, seconds = started.elapsed().as_secs_f64(), "reply-ref derivation");
        // The coordinator reads the same bytes from a REMOTE_READ arena once at startup.
        let codebook = view.exl3_codebook().map(|c| c.name.clone()).context("reply-ref needs the EXL3 codebook")?;
        let mut digest = cuteafd_loader_ergo::families::ergo::reply_ref::predicted_digest(
            &view, &codebook, config.rank, config.world, &table.layers)?;
        digest.rank_units_fingerprints = table.fingerprints.clone();
        digest.table_sha256 = table.sha256.clone();
        Ok(Some((table, arena, digest)))
    })();
    let (directions, reply_ref_arena) = match derived {
        Ok(Some((table, arena, digest))) => (Some(table), Some((arena, digest))),
        Ok(None) => (None, None),
        Err(error) => {
            let _ = cuteafd_transport::worker_selection::reject_worker_selection(&mut stream, &error);
            return Err(error);
        }
    };
    // The resident table is charged against the admitted Spark budget (`reply-ref/q`).
    let remaining = remaining.checked_sub(directions.as_ref().map_or(0, |table| table.device.buffer.bytes))
        .context("reply-ref directions exceed the admitted Spark budget")?;
    census.sample("after_reply_ref_directions", Some(&library))?;
    let owners = config.model_admission.as_ref().context("Spark execution owners require model admission")?
        .executions.clone();
    owners.validate()?;
    let mut queues = OwnerQueues::new(&owners);
    let allocated = (|| -> Result<Vec<Execution<'_, '_>>> {
        let device = library.cuda_get_device()?;
        let mut executions: Vec<_> = std::iter::repeat_with(|| None).take(owners.decode.len() + 1).collect();
        let mut budget = remaining;
        // Consume the maximum-unit warmed exports before constructing narrower
        // decode owners, whose module sets need not have the same capacities.
        let mut extents: Vec<_> = owners.owners().collect();
        extents.rotate_right(1);
        for extent in extents {
            let index = match extent.owner {
                cuteafd_core::ExecutionOwner::Decode(lane) => lane,
                cuteafd_core::ExecutionOwner::Prefill => owners.decode.len(),
            };
            let before = cuteafd_ffi::memory_ledger::snapshot().total(cuteafd_ffi::memory_ledger::Space::Device, device);
            let mut owner_config = config.clone();
            owner_config.capacity = extent.capacity;
            let mut execution = {
                let _memory_scope = cuteafd_ffi::memory_ledger::scope(
                    if index < owners.decode.len() { "experts/workspace/decode" } else { "experts/workspace/prefill" });
                weights.execution(&library, &owner_config, extent.compiled, extent, budget, &mut modules,
                    epilogue, directions.as_ref())?
            };
            execution.defer(usize::from(extent.buffered_units), extent.staging_rows as usize, extent.owner)?;
            execution.prepare_waves(extent)?;
            if partial_replies && !matches!(&execution, super::backend::Execution::ErgoExl3(_) | super::backend::Execution::ErgoMxfp4(_)) {
                let programs = programs.as_ref().context("partial replies need the image's PROGRAMS.json")?;
                let super::backend::Execution::Exl3(worker) = &mut execution else {
                    anyhow::bail!("partial replies are served by the EXL3 worker only");
                };
                let _memory_scope = cuteafd_ffi::memory_ledger::scope(
                    if index < owners.decode.len() { "experts/workspace/decode" } else { "experts/workspace/prefill" });
                let epilogue = if geometry.family() == Some("ergo") {
                    let reply = crate::shared::experts::exl3::ergo::Reply::spark(
                        config.ergo_replies()?,
                        matches!(extent.owner, cuteafd_core::ExecutionOwner::Prefill),
                    );
                    crate::shared::experts::exl3::partial::PartialEpilogue::load_ergo(
                        &library,
                        programs,
                        extent.capacity as usize,
                        usize::from(extent.buffered_units),
                        reply,
                        directions.as_ref(),
                    )?
                } else {
                    crate::shared::experts::exl3::partial::PartialEpilogue::load(
                        &library, programs, extent.capacity as usize, usize::from(extent.buffered_units))?
                };
                worker.install_partial_epilogue(epilogue)?;
            }
            let used = cuteafd_ffi::memory_ledger::snapshot().total(cuteafd_ffi::memory_ledger::Space::Device, device)
                .saturating_sub(before);
            budget = budget.checked_sub(used).context("Spark execution owners exceed admitted workspace")?;
            executions[index] = Some(execution);
        }
        // Execution construction uploads the Trellis LUT through sync H2D staging.
        library.release_sync_h2d_staging()?;
        executions.into_iter().map(|owner| owner.context("Spark execution owner was not constructed")).collect()
    })();
    let mut executions = match allocated {
        Ok(executions) => executions,
        Err(error) => {
            let _ = cuteafd_transport::worker_selection::reject_worker_selection(&mut stream, &error);
            return Err(error);
        }
    };
    census.sample("after_retained_arenas", Some(&library))?;
    let (mut exchange, mut row_indices) = worker_host_exchange(&config)?;
    // Transport benchmarks only: answer each request with its response slot
    // as it is, without running the experts.
    if skip_compute {
        tracing::warn!("CUTEAFD_EXPERTD_SKIP_COMPUTE=1: answering without running the experts");
    }
    // Point-in-time ring counters for the main-thread memory milestones. The
    // bootstrap thread keeps its own clone; the atomic peak can be raised by a
    // concurrent admission, so these are sampled observations, not reservations.
    let ring_budget_log = ring_budget.clone();
    log_spark_memory_if_enabled(
        &library,
        &config,
        "execution and exchange allocated",
        None,
        Some((ring_budget_log.used(), ring_budget_log.peak())),
    );
    census.sample("serve_owners_before_endpoint_rings", Some(&library))?;
    let (worker_selection, prepop_engram) = {
        if weights.layer_ids()? != selection.layers() {
            let error = anyhow::anyhow!("loaded worker layers do not match the solved selection");
            let _ = cuteafd_transport::worker_selection::reject_worker_selection(&mut stream, &error);
            return Err(error);
        }
        let mut report = match (|| -> Result<cuteafd_core::ModelAdmissionResponse> {
            let model = selection
                .model()
                .context("worker selection requires typed model admission")?;
            weights.validate_ingress(&library, model)?;
            let (resident_bytes, slices) =
                weights.loaded_residency(&library, config.compiled_capacity()?)?;
            let mut runtime = measured_worker_runtime(
                &library,
                &baseline,
                resident_bytes,
                &census,
                &config,
                baseline_allocatable,
                post_modules_allocatable,
                worker_session_id,
                Some(preweight_deltas),
            )?;
            runtime.detail.load_transient = weights.load_inventory();
            runtime
                .detail
                .allocations
                .extend(weights.retained_host_inventory()?);
            tracing::info!(
                target: "cuteafd::spark_memory",
                rank = config.rank,
                record = %serde_json::to_string(&runtime)?,
                "Spark retained runtime inventory"
            );
            let host_exchange_bytes = exchange
                .ids
                .capacity()
                .checked_mul(std::mem::size_of::<i32>())
                .and_then(|bytes| {
                    bytes.checked_add(
                        exchange
                            .routing
                            .capacity()
                            .checked_mul(std::mem::size_of::<f32>())?,
                    )
                })
                .and_then(|bytes| bytes.checked_add(exchange.partials.capacity()))
                .context("worker host exchange extent overflow")?;
            Ok(cuteafd_core::ModelAdmissionResponse {
                rank: u32::try_from(config.rank)?,
                resident_bytes,
                slices,
                runtime,
                mapped_ring_bytes: u64::try_from(model.ring_bytes(geometry)?)?,
                host_exchange_bytes: u64::try_from(host_exchange_bytes)?,
                row_indices_bytes: u64::try_from(
                    row_indices
                        .capacity()
                        .checked_mul(std::mem::size_of::<u32>())
                        .context("worker row index extent overflow")?,
                )?,
                remote_engram: cuteafd_core::RemoteEngramAdmissionOutcome::NotRequested,
            })
        })() {
            Ok(report) => report,
            Err(error) => {
                let _ =
                    cuteafd_transport::worker_selection::reject_worker_selection(&mut stream, &error);
                return Err(error);
            }
        };
        let settled_engram = settle_remote_engram_load(
            &library,
            &config,
            &mut stream,
            selection.remote_engram(),
            "expert",
        )?;
        report.remote_engram = settled_engram.outcome;
        let prepop_engram = settled_engram.arena;
        let remote_engram_bytes = settled_engram.arena_bytes;
        let remote_engram_delivered_bytes = settled_engram.delivered_bytes;
        let remote_engram_passes = settled_engram.passes_committed;
        let installed = match cuteafd_transport::worker_selection::InstalledModelAdmission::new(
            config.rank,
            selection,
            Some(report),
        )
        .and_then(|installed| installed.with_session_id(worker_session_id))
        {
            Ok(installed) => installed,
            Err(error) => {
                drop(prepop_engram);
                let _ =
                    cuteafd_transport::worker_selection::reject_worker_selection(&mut stream, &error);
                return Err(error);
            }
        };
        installed.acknowledge(&mut stream)?;
        drop(watch);
        tracing::info!(
            rank = config.rank,
            world = config.world,
            layer_ids = ?weights.layer_ids()?,
            layers = weights.len(),
            remote_engram_bytes,
            remote_engram_delivered_bytes,
            remote_engram_passes,
            selection_digest = %installed.selection().digest()?,
            "coordinator-selected worker weights ready"
        );
        (installed, prepop_engram)
    };
    let remote_arenas = cuteafd_transport::remote_arena::SparkRemoteArenaHost::new(
        config.rank,
        worker_session_id,
        Arc::new(
            cuteafd_transport::remote_arena::NativeRemoteArenaResponderDriver::new(
                Arc::clone(&library),
            ),
        ),
        prepop_engram,
    );
    // RFC #573: the derived directions go to the coordinator through a REMOTE_READ arena it
    // reads once at startup; the device copy stays for the referenced writer.
    let remote_arenas = Arc::new(match reply_ref_arena {
        Some((arena, digest)) => remote_arenas.with_reply_ref(arena, digest)?,
        None => remote_arenas,
    });
    let _retained_remote_arenas = Arc::clone(&remote_arenas);
    listener.set_nonblocking(true)?;
    // Depth 16 matches the worker's `connections` capacity below: per-connection classifier
    // threads complete `accept_with_grouping` concurrently and submit via non-blocking `try_send`,
    // so a coordinator startup burst of parallel RoCE lane connects (prefill + decode lanes) needs
    // enough buffer headroom until the main poll loop drains `incoming.try_recv()` on its next tick.
    let (admit, incoming) = mpsc::sync_channel(16);
    let stop = Arc::new(AtomicBool::new(false));
    let _guard = Admission { stop: stop.clone() };
    let max_frame_bytes = config.max_frame_bytes;
    // Resolved once here: the admission thread and the poll loop must not read
    // the process environment per connection or per poll.
    let protocol_v2_timing = cuteafd_transport::protocol_v2_timing_from_env();
    let worker_rank = config.rank;
    let resident = weights.layer_ids()?;
    ensure!(resident == config.resident_layers(geometry.layers as usize)?, "loaded worker IDs differ from selected IDs");
    ensure!(weights.len() == resident.len(), "worker loaded range differs from grouping report");
    let loaded = worker_selection.selection().clone();
    let expert_grouping = executions[owners.decode.len()].installed_grouping(loaded, worker_rank)?;
    let is_exl3 = matches!(
        &experts,
        super::Experts::Catalog(catalog) if catalog.exl3().is_some()
    ) || matches!(&experts, super::Experts::Fitq2(_));
    let expected_grouping = !matches!(
        &executions[owners.decode.len()],
        super::backend::Execution::ErgoExl3(_) | super::backend::Execution::ErgoMxfp4(_)
    );
    let ergo_mode = if geometry.family() == Some("ergo") {
        cuteafd_core::resolve_ergo_spark_exl3_mode(is_exl3, config.world)?
    } else {
        cuteafd_core::ErgoSparkExl3Mode::Rank
    };
    ensure!(
        expected_grouping
            == geometry.publishes_installed_grouping_for(
                is_exl3,
                config.world,
                ergo_mode,
            ),
        "worker execution's installed grouping contract disagrees with admitted Spark backend"
    );
    ensure!(expert_grouping.is_some() == expected_grouping,
        "worker execution's installed grouping report differs from its backend handshake contract");
    let worker_selection = Arc::new(worker_selection);
    let expert_grouping = Arc::new(expert_grouping);
    let counters = WorkerAcceptCounters::new();
    thread::Builder::new()
        .name("v41-roce-bootstrap".into())
        .spawn(move || {
            while !stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let ring_budget = Arc::clone(&ring_budget);
                        let worker_selection = Arc::clone(&worker_selection);
                        let expert_grouping = Arc::clone(&expert_grouping);
                        let admit = admit.clone();
                        spawn_classified_connection(
                            stream,
                            worker_rank,
                            &counters,
                            Arc::clone(&remote_arenas),
                            move |stream| {
                                handle_roce_bootstrap_connection(
                                    stream,
                                    max_frame_bytes,
                                    protocol_v2_timing,
                                    ring_budget,
                                    worker_selection.as_ref(),
                                    expert_grouping.as_ref().as_ref(),
                                    &admit,
                                );
                            },
                        );
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2))
                    }
                    Err(error) => {
                        tracing::error!(%error, "native RoCE listener failed");
                        break;
                    }
                }
            }
        })?;
    let spark_world = config.spark_world()?;
    let executor_id = spark_world.topology().executor_id(config.rank)?;
    let mut connections = Vec::<LocalVerbsExpertConnection>::with_capacity(16);
    // Unique unit IDs survive swap-removal and preserve owner submission order
    // independently of each connection's ordered request/reply ring storage.
    let mut holding = Vec::<std::collections::VecDeque<HeldUnit>>::with_capacity(16);
    let deferred_limit = usize::from(owners.prefill.buffered_units) + owners.decode.len();
    // Structured startup evidence: one line per rank naming the native role and
    // logical intermediate this worker actually loaded. A captured log can then
    // be hashed and checked against the declared topology, instead of trusting a
    // hand-written value; the role comes from the same selection the loader used.
    let reconciliation_provenance = worker_reconciliation_provenance(&config);
    let role = match &experts {
        super::Experts::Fitq2(_) => Some(config.exl3_selection(resident[0])?.role()),
        super::Experts::Qwen4Moe(_) => None,
        super::Experts::Catalog(catalog) if catalog.exl3().is_some() => Some(config.exl3_selection(resident[0])?.role()),
        super::Experts::Catalog(_) => Some(config.selection(resident[0])?.role()),
    };
    let format = match &experts {
        super::Experts::Fitq2(source) => format!("Fitq2({})", source.family),
        super::Experts::Qwen4Moe(_) => "Qwen4MoeFp8".to_owned(),
        super::Experts::Catalog(catalog) => format!("{:?}", catalog.format()),
    };
    tracing::info!(
        rank = config.rank,
        world = config.world,
        role,
        format = %format,
        intermediate = weights.intermediate(),
        capacity = config.capacity,
        layer_ids = ?resident,
        layers = weights.len(),
        "native local RoCE expert worker ready"
    );
    // Requests arrive back-to-back while serving, so the loop spins: it is the
    // wakeup path and this is the GPU owner thread. A quiet connection switches
    // to the endpoint's QP completion event wait (`ibv_req_notify_cq` +
    // completion-channel poll, which still busy-polls briefly) with an
    // `idle_wait` upper bound. One wait covers one endpoint, so while idle the
    // loop blocks on one connection per pass and rotates; the pass itself still
    // sweeps every connection with a non-blocking poll, so a request on a
    // connection other than the waited one is picked up when that wait ends:
    // within one window, or two when the rotation wraps past it (three or more
    // connections). The wait must therefore end after `idle_wait`
    // (`LocalVerbsExpertConnection::poll`), not after an active exchange's
    // timeout. Any request or admission resets the idle timer.
    // Busy serving spins; after the shared idle-park time without a request
    // (`--idle-park-seconds`, 30 s by default) the loop parks on completion
    // events, so an idle worker uses no CPU.
    let idle_spin = cuteafd_transport::wait_policy::wait_policy().idle_park;
    let idle_wait = Duration::from_millis(100);
    let mut last_activity = Instant::now();
    let mut idle_cursor = 0usize;
    // The unit counters' debug line: off unless `cuteafd::expert_stats` is enabled at
    // debug, and then the loop reads no clock for it either.
    let stats_line = tracing::enabled!(target: "cuteafd::expert_stats", tracing::Level::DEBUG);
    let mut stats_published = Instant::now();
    // One steady-state memory observation per admission event: after the owned
    // connection set changes, the next successful request triggers a single
    // sample. This is "first success after the admission event", not a proof
    // that the request arrived on the newly added connection.
    let mut pending_steady_log = false;
    let profile_queue = std::env::var("CUTEAFD_EXPERT_TIMING").is_ok_and(|value| value == "1");
    let mut prefill_overlap_high_water = 1usize;
    // Expert pull (#1518): does nothing unless the coordinator attached the export arena.
    // Retains owning Spark source handles (e.g. `Rc<Vec<Exl3Weights>>`) and proves copy-stream
    // quiescence via `drain_for_teardown` before `weights` can be dropped.
    let (export_layers, export_owners) = weights.export_layers();
    let mut export = super::pull_export::Export::new(
        &library,
        Arc::clone(&_retained_remote_arenas),
        config.rank as u8,
        export_layers,
        export_owners,
    );
    let result = (|| -> Result<()> { loop {
        fatal_wake.check_fatal()?;
        let mut progressed = false;
        export.step(false, executions.iter().any(Execution::has_staged), last_activity);
        for (owner, execution) in executions.iter_mut().enumerate() {
            progressed |= queues.complete_ready(owner, execution)?;
        }
        if connections.is_empty() {
            match incoming.recv_timeout(Duration::from_millis(100)) {
                Ok(connection) => {
                    connections.push(connection);
                    holding.push(std::collections::VecDeque::new());
                    progressed = true;
                    pending_steady_log = true;
                    log_spark_memory_if_enabled(
                        &library,
                        &config,
                        "connection owned after accept",
                        Some(connections.len()),
                        Some((ring_budget_log.used(), ring_budget_log.peak())),
                    );
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    anyhow::bail!("native RoCE admission stopped");
                }
            }
        } else if let Ok(connection) = incoming.try_recv() {
            progressed = true;
            if connections.len() < 16 {
                connections.push(connection);
                holding.push(std::collections::VecDeque::new());
                pending_steady_log = true;
                log_spark_memory_if_enabled(
                    &library,
                    &config,
                    "connection owned after accept",
                    Some(connections.len()),
                    Some((ring_budget_log.used(), ring_budget_log.peak())),
                );
            } else {
                tracing::warn!("native RoCE active connection limit reached");
            }
        }
        let waiting = !progressed
            && !export.busy()
            && !connections.is_empty()
            && last_activity.elapsed() >= idle_spin;
        let wait_index = waiting.then(|| idle_cursor % connections.len());
        let mut index = 0;
        let mut intake = 0usize;
        let mut intake_stats = IntakeStats::default();
        let mut received_this_sweep = false;
        let mut sweep_blocked = false;
        while index < connections.len() {
            let mut execution_failed = false;
            let mut executed = false;
            let mut intake_blocked = false;
            let mut received = false;
            let mut decode_replied = false;
            let wait = (intake == 0 && !executions.iter().any(Execution::has_staged)
                && wait_index == Some(index)).then_some(idle_wait);
            let mut serve = Serve { config: &config, executor_id, resident: &resident,
                weights: &weights, exchange: &mut exchange, row_indices: &mut row_indices, skip_compute,
                log_ingress: pending_steady_log };
            let result = {
                // Completion bookkeeping follows each owner's submission FIFO,
                // independently of each connection's required reply order.
                let finished = match holding[index].front().copied() {
                    Some(unit) if queues.ready(unit) => connections[index].finish_deferred(|view, mapped, emit| {
                        let response = Serve::device_response(view, mapped, executor_id, &config)?
                            .with_pace(queues.pace(unit));
                        emit(ProtocolV2ExecutorResponseRef::Device(response))
                    }).and_then(|()| {
                        holding[index].pop_front();
                        queues.release(unit)?;
                        executed = true;
                        decode_replied = unit.owner < owners.decode.len() && holding[index].is_empty();
                        Ok(true)
                    }),
                    _ => Ok(false),
                };
                finished.and_then(|finished| {
                    if !intake_has_capacity(intake, executions.iter().any(Execution::has_staged),
                        || connections[index].try_deferred_capacity(deferred_limit))? {
                        intake_blocked = true;
                        intake_stats.send_ring_full += 1;
                        tracing::debug!(target: "cuteafd::spark_coalesce", peer = index, intake,
                            send_ring_full = intake_stats.send_ring_full, reason = "send_or_ring_full",
                            "Spark intake preflight refused");
                        return Ok(finished);
                    }
                    let mut launch_failed = false;
                    let mut input_address = 0;
                    let launched = connections[index].begin_deferred(wait, deferred_limit, |view, mapped| {
                        input_address = mapped.hidden_payload.ptr as usize;
                        let (owner, kinds) = execution_owner(&owners, view, mapped.execution_lane)?;
                        queues.admit(owner)?;
                        log_request_rows(config.rank, view, kinds);
                        serve.launch(&mut executions[owner], view, mapped).map(|launched| {
                            (owner, launched)
                        }).map_err(|failure| {
                            launch_failed = failure.execution;
                            failure.error
                        })
                    });
                    match launched {
                        Ok(Some((owner, true))) => {
                            received = true;
                            intake_stats.received += 1;
                            holding[index].push_back(queues.record_request(owner, input_address)?);
                            let queued = queues.pending[owner].len();
                            // Count overlap only while the oldest GPU fence is
                            // incomplete, not merely while replies retain storage.
                            if profile_queue && owner == owners.decode.len()
                                && queued > prefill_overlap_high_water
                                && !executions[owner].unit_ready()? {
                                prefill_overlap_high_water = queued;
                                tracing::info!(target: "cuteafd::expert_timing", rank = config.rank, owner,
                                    queued_units = queued, oldest_complete = false,
                                    "Spark prefill owner overlap");
                            }
                            Ok(true)
                        }
                        // The host-only path drains its owner before using blocking
                        // uploads. Earlier replies still leave in connection order.
                        Ok(Some((owner, false))) => (|| -> Result<bool> {
                            received = true;
                            intake_stats.received += 1;
                            executions[owner].flush_staged()?;
                            executions[owner].synchronize()?;
                            queues.complete_ready(owner, &mut executions[owner])?;
                            while let Some(earlier) = holding[index].front().copied() {
                                executions[earlier.owner].flush_staged()?;
                                executions[earlier.owner].synchronize()?;
                                queues.complete_ready(earlier.owner, &mut executions[earlier.owner])?;
                                connections[index].finish_deferred(|view, mapped, emit| {
                                    let response = Serve::device_response(view, mapped, executor_id, &config)?;
                                    emit(ProtocolV2ExecutorResponseRef::Device(response))
                                })?;
                                holding[index].pop_front();
                                queues.release(earlier)?;
                            }
                            connections[index].finish_deferred(|view, mapped, emit| {
                                let served = serve.request(&mut executions[owner], view, mapped, emit);
                                execution_failed = served.as_ref().is_err_and(|failure| failure.execution);
                                executed = served.as_ref().is_ok_and(|served| served.executed);
                                served.map(|_| ()).map_err(|failure| failure.error)
                            })?;
                            Ok(true)
                        })(),
                        Ok(None) => {
                            if executions.iter().any(Execution::has_staged) { intake_stats.empty_second_receive += 1; }
                            Ok(finished)
                        },
                        Err(error) => { execution_failed = launch_failed; Err(error) }
                    }
                })
            };
            if decode_replied { export.step(true, false, last_activity); }
            match result {
                Ok(processed) => {
                    progressed |= processed;
                    if processed && executed && pending_steady_log {
                        if let (Ok((free, total)), Ok((admission_free, admission_total)), Ok(device)) = (
                            library.cuda_physical_memory_info(), library.cuda_allocatable_memory_info(), library.cuda_get_device()) {
                        let ledger = cuteafd_ffi::memory_ledger::snapshot();
                        let charged = ledger.total(cuteafd_ffi::memory_ledger::Space::Device, device)
                            + ledger.total(cuteafd_ffi::memory_ledger::Space::Managed, device);
                        let measured = total.saturating_sub(free);
                        tracing::info!(target: "cuteafd::spark_memory", record = %serde_json::json!({
                            "schema_version": 1, "stage": "first_request", "rank": config.rank,
                            "cuda_free_bytes": free, "cuda_total_bytes": total, "measured_bytes": measured,
                            "admission_free_bytes": admission_free, "admission_total_bytes": admission_total,
                            "charged_bytes": charged, "padding_bytes": 0,
                            "measured_minus_charged_bytes": i128::try_from(measured).unwrap() - i128::try_from(charged).unwrap(),
                            "charge_basis": "worker ledger backing owners only; planner charge available only at coordinator Ready",
                            "planner_measured_minus_charged_bytes": null,
                            "provenance": reconciliation_provenance,
                            "graph_status": "eager worker execution; no live capture/replay sites",
                            "method": "raw CUDA physical and admission allocatable samples side by side; no NVML"
                        }), "Spark first-request memory reconciliation");
                        } else {
                            tracing::warn!(rank = config.rank, "Spark first-request CUDA reconciliation sample unavailable");
                        }
                        if census.enabled() {
                            library.cuda_device_synchronize()?;
                            census.sample("steady_after_first_expert_request", Some(&library))?;
                            let retained = cuteafd_ffi::memory_ledger::snapshot();
                            let detail = census.detail(&baseline, &retained, library.cuda_get_device()?)?;
                            tracing::info!(target: "cuteafd::spark_memory", record = %serde_json::to_string(&detail)?,
                                "Spark steady runtime census");
                            let record = serde_json::json!({
                                "phase": "steady_after_first_expert_request",
                                "worker_session_id": worker_session_id, "rank": config.rank,
                                "family": family, "world": config.world, "model_admission": config.model_admission,
                                "device": worker_device_id, "allocation_id_scope": "record",
                                "owners": super::census::device_views(&executions, &owners),
                            });
                            if !record["owners"].is_null() {
                                tracing::info!(target: "cuteafd::spark_memory", %record,
                                    "Spark expert device views (allocation IDs local to this record)");
                            }
                            if let Some(directory) = std::env::var_os("CUTEAFD_PROFILE_DIR") {
                                let host = std::env::var("CUTEAFD_PROFILE_HOST").unwrap_or_default();
                                if let Err(error) = super::census::archive_steady(std::path::Path::new(&directory),
                                    &host, config.rank, record, &detail) {
                                    tracing::warn!(target: "cuteafd::spark_memory", rank = config.rank, ?error,
                                        "failed to archive Spark steady runtime census");
                                }
                            }
                        }
                        log_spark_memory_if_enabled(
                            &library,
                            &config,
                            "steady state sample after first post-admission request",
                            Some(connections.len()),
                            Some((ring_budget_log.used(), ring_budget_log.peak())),
                        );
                        pending_steady_log = false;
                    }
                    // A full reply ring cannot delay the staged wave behind a
                    // SEND wait. Launch it now, then resume the ordinary sweep.
                    if intake_blocked {
                        sweep_blocked = true;
                        break;
                    }
                    received_this_sweep |= received;
                    index += 1;
                    // Finish the original connection sweep before any extra
                    // polling: a decode on another peer is never postponed.
                    if index == connections.len() && continue_intake(received_this_sweep,
                        executions.iter().any(Execution::has_staged), intake, deferred_limit) {
                        intake += 1;
                        index = 0;
                        received_this_sweep = false;
                    }
                }
                Err(error) => {
                    // A failed launch can have queued copies before its error,
                    // including a unit not yet recorded in the host FIFO. Drain
                    // before any connection releases the borrowed mapped frames.
                    if execution_failed {
                        for execution in &executions {
                            crate::shared::decode_graph::fatal_drain(execution.synchronize(), "Spark failed launch");
                        }
                        return Err(error).context("native GPU execution failed");
                    }
                    // Staged frames have only queued copies: retire them before
                    // draining any launched members or releasing their peer rings.
                    let mut retained = std::collections::VecDeque::new();
                    for unit in holding[index].drain(..) {
                        if executions[unit.owner].cancel_staged(unit.input_address)? {
                            queues.cancel_staged(unit)?;
                        } else { retained.push_back(unit); }
                    }
                    holding[index] = retained;
                    for owner in 0..executions.len() {
                        if holding[index].iter().any(|unit| unit.owner == owner) {
                            executions[owner].flush_staged()?;
                            crate::shared::decode_graph::fatal_drain(executions[owner].synchronize(), "Spark removed peer");
                            queues.complete_ready(owner, &mut executions[owner])?;
                        }
                    }
                    for unit in holding[index].drain(..) { queues.release(unit)?; }
                    tracing::warn!(%error, "native RoCE peer removed");
                    connections.swap_remove(index);
                    holding.swap_remove(index);
                    intake = 0;
                }
            }
        }
        if executions.iter().any(Execution::has_staged) {
            tracing::debug!(target: "cuteafd::spark_coalesce", received = intake_stats.received,
                send_ring_full = intake_stats.send_ring_full, empty_second_receive = intake_stats.empty_second_receive,
                sweeps = intake + 1, "Spark intake flush decision");
        }
        for execution in &mut executions {
            // Keep arrivals staged behind active compute, not in its CUDA queue.
            // Staged work disables receive waits, so an empty intake keeps polling.
            let flush = (|| -> Result<()> {
                if flush_after_sweep(execution.has_staged(), sweep_blocked,
                    || execution.stream_idle())? {
                    execution.flush_staged()?;
                }
                Ok(())
            })();
            if let Err(error) = flush {
                for execution in &executions {
                    crate::shared::decode_graph::fatal_drain(execution.synchronize(), "Spark grouped launch");
                }
                return Err(error).context("native grouped execution failed");
            }
        }
        if progressed {
            last_activity = Instant::now();
        }
        // A debugging aid only: `/v1/stats` `exchange.expert_prefill_units` on the
        // coordinator is the interface for this data.
        if stats_line && stats_published.elapsed() >= Duration::from_secs(1) {
            stats_published = Instant::now();
            queues.log_stats(config.rank);
        }
        if waiting {
            idle_cursor = idle_cursor.wrapping_add(1);
        } else {
            std::hint::spin_loop();
        }
    } })();
    for execution in &executions {
        crate::shared::decode_graph::fatal_drain(execution.synchronize(), "Spark owner teardown");
    }
    crate::shared::decode_graph::fatal_drain(export.drain_for_teardown(), "Spark expert export teardown");
    result
}

#[derive(Default)]
struct IntakeStats { received: u64, send_ring_full: u64, empty_second_receive: u64 }

fn flush_after_sweep(staged: bool, blocked: bool, idle: impl FnOnce() -> Result<bool>) -> Result<bool> {
    Ok(staged && (blocked || idle()?))
}

fn intake_has_capacity(sweep: usize, staged: bool, check: impl FnOnce() -> Result<bool>) -> Result<bool> {
    if sweep == 0 && !staged { return Ok(true); }
    check()
}

/// Extra intake follows a full ordinary sweep and never waits for an arrival.
pub fn continue_intake(received: bool, staged: bool, sweep: usize, bound: usize) -> bool {
    received && staged && sweep + 1 < bound
}

#[derive(Debug, thiserror::Error)]
enum ExecutionProtocolError {
    #[error("expert request has no source rows")]
    Empty,
    #[error("expert request mixes decode and prefill owners")]
    MixedOwners,
    #[error("Spark execution owner {owner} already retains its admitted {limit} units")]
    Full { owner: usize, limit: usize },
}

fn execution_owner(owners: &cuteafd_transport::worker_selection::SparkExecutions,
    view: &cuteafd_transport::ExpertProtocolV2RequestView<'_>, lane: u32) -> Result<(usize, SourceKinds)> {
    let source = view.row(0).map_err(|_| ExecutionProtocolError::Empty)?.source_kind;
    let owner = cuteafd_transport::worker_selection::execution_owner(owners, source, lane, view.header.row_count)?;
    let mut kinds = SourceKinds::default();
    kinds.insert(source);
    for row in 1..view.header.row_count as usize {
        let source = view.row(row)?.source_kind;
        if cuteafd_transport::worker_selection::execution_owner(owners, source, lane, view.header.row_count)? != owner {
            return Err(ExecutionProtocolError::MixedOwners.into());
        }
        kinds.insert(source);
    }
    Ok((match owner {
        cuteafd_transport::worker_selection::ExecutionOwner::Decode(lane) => lane,
        cuteafd_transport::worker_selection::ExecutionOwner::Prefill => owners.decode.len(),
    }, kinds))
}

/// Every source kind among one frame's rows: decode frames may mix `Decode` and `MtpVerify`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SourceKinds(u64);

impl SourceKinds {
    const ALL: [cuteafd_transport::ExpertV2SourceKind; 4] = {
        use cuteafd_transport::ExpertV2SourceKind::*;
        [Decode, Prefill, MtpVerify, Benchmark]
    };

    fn insert(&mut self, kind: cuteafd_transport::ExpertV2SourceKind) { self.0 |= 1 << kind as u64; }

    /// Marks this frame's (kind, dtype) pairs in `seen` and returns the kinds that were new.
    fn first_seen(self, dtype: cuteafd_transport::ExpertV2Dtype, seen: &std::sync::atomic::AtomicU64)
        -> impl Iterator<Item = cuteafd_transport::ExpertV2SourceKind> {
        // Five kind bits (1..=4) for each dtype (1..=8).
        let shift = dtype as u64 * 5;
        let new = if seen.load(Ordering::Relaxed) >> shift & self.0 == self.0 { 0 }
            else { self.0 & !(seen.fetch_or(self.0 << shift, Ordering::Relaxed) >> shift) };
        Self::ALL.into_iter().filter(move |&kind| new & 1 << kind as u64 != 0)
    }
}

/// Once per worker for each pair of source kind and hidden-row dtype it admits (#819). The
/// owner check reads every row of every request, so a pair that is not logged never arrived.
fn log_request_rows(rank: usize, view: &cuteafd_transport::ExpertProtocolV2RequestView<'_>, kinds: SourceKinds) {
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    for kind in kinds.first_seen(view.header.hidden_dtype, &SEEN) {
        tracing::info!(rank, source_kind = ?kind, request_dtype = ?view.header.hidden_dtype, rows = view.header.row_count,
            hidden_payload_bytes = view.header.hidden_payload_bytes, "Spark request rows");
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct HeldUnit { owner: usize, id: u64, input_address: usize }

/// GPU publication follows owner FIFO; transport emission follows connection
/// FIFO. A completed unit still retains its own I/O and admission credit, and
/// its measured pace until its reply carries it.
struct OwnerQueues {
    limits: Vec<usize>,
    retained: Vec<usize>,
    pending: Vec<std::collections::VecDeque<HeldUnit>>,
    completed: std::collections::HashMap<HeldUnit, Option<crate::shared::experts::execution::timing::UnitPace>>,
    next_id: u64,
    /// The prefill owner's index: only its units report a pace (#762).
    prefill: usize,
    stats: UnitStats,
}

/// Units this worker completed, counted where every executor format publishes a unit
/// (`OwnerQueues::publish_oldest`), with no flag: the prefill pace is the one each reply
/// header already carries. Plain integers: the owner loop is the only writer and reader.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
struct UnitStats {
    decode_units_total: u64,
    prefill_units_total: u64,
    /// Sums of the prefill units' measured pace (busy: arrival to fence; idle: the
    /// previous fence on the owner stream to this arrival).
    prefill_unit_busy_ns_total: u64,
    prefill_unit_idle_ns_total: u64,
}
impl OwnerQueues {
    fn new(owners: &cuteafd_transport::worker_selection::SparkExecutions) -> Self {
        let limits: Vec<_> = owners.owners().map(|extent| usize::from(extent.buffered_units)).collect();
        let capacity = limits.iter().sum();
        Self { retained: vec![0; limits.len()],
            pending: limits.iter().map(|&limit| std::collections::VecDeque::with_capacity(limit)).collect(),
            limits, completed: std::collections::HashMap::with_capacity(capacity), next_id: 0,
            prefill: owners.decode.len(), stats: UnitStats::default() }
    }
    fn admit(&self, owner: usize) -> Result<()> {
        if self.retained[owner] >= self.limits[owner] {
            return Err(ExecutionProtocolError::Full { owner, limit: self.limits[owner] }.into());
        }
        Ok(())
    }
    #[cfg(test)]
    fn record(&mut self, owner: usize) -> Result<HeldUnit> { self.record_request(owner, self.next_id as usize) }
    fn record_request(&mut self, owner: usize, input_address: usize) -> Result<HeldUnit> {
        self.admit(owner)?;
        let unit = HeldUnit { owner, id: self.next_id, input_address };
        self.next_id = self.next_id.checked_add(1).context("expert unit identity exhausted")?;
        self.retained[owner] += 1;
        self.pending[owner].push_back(unit);
        Ok(unit)
    }
    fn cancel_staged(&mut self, unit: HeldUnit) -> Result<()> {
        ensure!(!self.ready(unit), "cannot cancel a published unit as staged");
        let position = self.pending[unit.owner].iter().position(|&pending| pending == unit)
            .context("staged unit missing from owner FIFO")?;
        self.pending[unit.owner].remove(position);
        self.retained[unit.owner] = self.retained[unit.owner].checked_sub(1).context("staged credit underflow")?;
        Ok(())
    }
    fn ready(&self, unit: HeldUnit) -> bool { self.completed.contains_key(&unit) }
    /// A completed unit's pace for its reply header: prefill owner units only.
    fn pace(&self, unit: HeldUnit) -> Option<(u32, u32)> {
        self.completed.get(&unit).copied().flatten().filter(|_| unit.owner == self.prefill)
            .map(|pace| (pace.busy_us, pace.idle_us))
    }
    fn complete_ready(&mut self, owner: usize, execution: &mut Execution<'_, '_>) -> Result<bool> {
        let mut progressed = false;
        while !self.pending[owner].is_empty() && execution.unit_ready()? {
            let pace = execution.complete()?;
            self.publish_oldest(owner, pace)?;
            progressed = true;
        }
        Ok(progressed)
    }
    fn publish_oldest(&mut self, owner: usize,
        pace: Option<crate::shared::experts::execution::timing::UnitPace>) -> Result<()> {
        let unit = self.pending[owner].pop_front().context("expert owner has no queued unit")?;
        ensure!(self.completed.insert(unit, pace).is_none(), "expert unit published twice");
        if owner == self.prefill {
            self.stats.prefill_units_total += 1;
            if let Some(pace) = pace {
                self.stats.prefill_unit_busy_ns_total += u64::from(pace.busy_us) * 1000;
                self.stats.prefill_unit_idle_ns_total += u64::from(pace.idle_us) * 1000;
            }
        } else {
            self.stats.decode_units_total += 1;
        }
        Ok(())
    }
    /// One `Spark expert stats` line at debug (`cuteafd::expert_stats`): silent at the
    /// default `RUST_LOG=info`.
    fn log_stats(&self, rank: usize) {
        tracing::debug!(target: "cuteafd::expert_stats", rank,
            stats = %serde_json::to_string(&self.stats).unwrap_or_default(), "Spark expert stats");
    }
    fn release(&mut self, unit: HeldUnit) -> Result<()> {
        ensure!(self.completed.remove(&unit).is_some(), "expert I/O released before unit completion");
        self.retained[unit.owner] = self.retained[unit.owner].checked_sub(1)
            .context("expert unit credit underflow")?;
        Ok(())
    }
}

/// A request served synchronously: whether it ran the experts.
struct Served { executed: bool }

/// A failed request: whether the GPU execution itself failed (fatal) rather
/// than the peer or the wire.
struct ServeFailure { error: anyhow::Error, execution: bool }

impl From<anyhow::Error> for ServeFailure {
    fn from(error: anyhow::Error) -> Self { Self { error, execution: false } }
}

/// Everything one request needs from the GPU owner besides its execution slot.
struct Serve<'s, 'w, 'a> {
    config: &'s NativeExpertServiceConfig,
    executor_id: u64,
    resident: &'s [usize],
    weights: &'w Weights<'a>,
    exchange: &'s mut HostExpertExchange,
    row_indices: &'s mut Vec<u32>,
    skip_compute: bool,
    log_ingress: bool,
}

impl<'w, 'a> Serve<'_, 'w, 'a> {
    fn parse<'v>(view: &'v cuteafd_transport::ExpertProtocolV2RequestView<'_>, config: &NativeExpertServiceConfig)
        -> Result<BackboneRequest<'v>> {
        BackboneRequest::parse(view.frame_bytes(), config.capacity)
    }

    /// The device response a launched request writes into its send slot.
    fn device_response(view: &cuteafd_transport::ExpertProtocolV2RequestView<'_>,
        mapped: cuteafd_transport::ProtocolV2RequestDevicePayload, executor_id: u64,
        config: &NativeExpertServiceConfig)
        -> Result<cuteafd_transport::ExpertProtocolV2DeviceResponseRef<'static>> {
        let request = Self::parse(view, config)?;
        let slot = mapped.response_slot.context("deferred request lost its response slot")?;
        let prefix = cuteafd_transport::EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
        let bytes = request.plane_bytes()?;
        ensure!(request.permits_device_response() && slot.bytes >= prefix + bytes,
            "deferred request does not fit its response slot");
        // SAFETY: the payload follows the header inside the mapped send slot.
        let output = cuteafd_ffi::CuteafdDeviceBuffer { ptr: unsafe { slot.ptr.cast::<u8>().add(prefix) }.cast(),
            bytes, ..slot };
        request.response_device(executor_id, output)
    }

    /// Queue a device-answerable request on `execution` without waiting
    /// (`true`); `false` when it must be served synchronously instead.
    fn launch(&mut self, execution: &mut Execution<'w, 'a>,
        view: &cuteafd_transport::ExpertProtocolV2RequestView<'_>,
        mapped: cuteafd_transport::ProtocolV2RequestDevicePayload) -> std::result::Result<bool, ServeFailure> {
        if view.header.row_count > self.config.capacity || self.skip_compute || mapped.response_slot.is_none() {
            return Ok(false);
        }
        let request = Self::parse(view, self.config)?;
        if !request.permits_device_response() { return Ok(false); }
        let layer = self.resident.binary_search(&(request.layer() as usize))
            .map_err(|_| anyhow::anyhow!("requested expert layer is not resident on this Spark"))?;
        execution.bind_layer(self.weights, layer)?;
        // SAFETY: the transport holds both slots through finish_deferred,
        // which runs only after this unit's completion fence.
        let response = unsafe { execution.execute_mapped(&request, self.executor_id, self.exchange, mapped) }
            .map_err(|error| ServeFailure { error, execution: true })?;
        Ok(response.is_some())
    }

    /// Serve one request to completion, emitting its response.
    fn request(&mut self, execution: &mut Execution<'w, 'a>,
        view: &cuteafd_transport::ExpertProtocolV2RequestView<'_>,
        mapped: cuteafd_transport::ProtocolV2RequestDevicePayload,
        emit: &mut dyn FnMut(ProtocolV2ExecutorResponseRef<'_>) -> Result<()>)
        -> std::result::Result<Served, ServeFailure> {
        let (config, executor_id) = (self.config, self.executor_id);
        // The wire parser has validated framing and identities. Reject
        // oversize work with a final response, not an unanswered peer drop.
        if view.header.row_count > config.capacity {
            let response = cuteafd_transport::protocol_v2::ExpertProtocolV2ResponseRef::row_capacity_error(
                &view.header, config.capacity, executor_id)?;
            tracing::warn!(rows = view.header.row_count, capacity = config.capacity,
                request_id = view.header.request_id, "native expert request rejected");
            emit(ProtocolV2ExecutorResponseRef::Host(response))?;
            return Ok(Served { executed: false });
        }
        let request = Self::parse(view, config)?;
        if self.log_ingress {
            tracing::info!(rank = config.rank, ingress_dtype = ?view.header.hidden_dtype,
                capacity = config.capacity, "Spark endpoint ingress geometry");
        }
        if self.skip_compute {
            if let Some(slot) = mapped.response_slot {
                let prefix = cuteafd_transport::EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
                let bytes = request.plane_bytes()?;
                if request.permits_device_response() && slot.bytes >= prefix + bytes {
                    let output = cuteafd_ffi::CuteafdDeviceBuffer {
                        // SAFETY: the payload follows the header inside the mapped slot.
                        ptr: unsafe { slot.ptr.cast::<u8>().add(prefix) }.cast(), bytes, ..slot
                    };
                    emit(ProtocolV2ExecutorResponseRef::Device(request.response_device(executor_id, output)?))?;
                    return Ok(Served { executed: false });
                }
            }
        }
        let layer = self.resident.binary_search(&(request.layer() as usize))
            .map_err(|_| anyhow::anyhow!("requested expert layer is not resident on this Spark"))?;
        execution.bind_layer(self.weights, layer)?;
        if mapped.response_slot.is_some() {
            // The mapped frame's hidden rows are device-visible, so the
            // worker copies them on its stream instead of uploading.
            // SAFETY: the transport retains the mapped slots through execution and emission.
            let response = unsafe { execution.execute_mapped(&request, executor_id, self.exchange, mapped) }
                .map_err(|error| ServeFailure { error, execution: true })?;
            if let Some(response) = response {
                execution.synchronize().and_then(|()| execution.complete().map(|_| ()))
                    .map_err(|error| ServeFailure { error, execution: true })?;
                emit(ProtocolV2ExecutorResponseRef::Device(response))?;
                return Ok(Served { executed: request.rows() > 0 });
            }
        }
        let mut emit_failed = false;
        let result = execution.execute_host_chunks(&request, executor_id, self.exchange, self.row_indices,
            config.max_frame_bytes, |response| {
                let result = emit(ProtocolV2ExecutorResponseRef::Host(response));
                emit_failed |= result.is_err();
                result
            });
        match result {
            Ok(()) => Ok(Served { executed: request.rows() > 0 }),
            Err(error) => Err(ServeFailure { error, execution: !emit_failed }),
        }
    }
}

#[cfg(test)]
mod owner_tests {
    use super::*;
    use cuteafd_transport::worker_selection::{DecodeExecution, PrefillExecution, SparkExecutions};

    fn owners() -> SparkExecutions {
        SparkExecutions { decode: vec![DecodeExecution { capacity: 80, compiled_capacity: 80 }; 2],
            prefill: PrefillExecution { capacity: 4096, compiled_capacity: 4096, unit_rows: 2752, buffered_units: 3 } }
    }

    #[test]
    fn request_sources_route_to_typed_owners_and_reject_mixed_or_oversize_units() -> Result<()> {
        use cuteafd_transport::{ExpertProtocolV2Request, ExpertProtocolV2RequestView,
            ExpertProtocolV2RowDescriptor, ExpertProtocolV2RouteEntry, ExpertV2Dtype, ExpertV2SourceKind};
        use ExpertV2SourceKind::*;
        let geometry = cuteafd_core::expert_geometry();
        let frame = |sources: &[ExpertV2SourceKind]| -> Result<Vec<u8>> {
            let rows = u32::try_from(sources.len())?;
            let request = ExpertProtocolV2Request::new(91, 17, 3, geometry.hidden,
                ExpertV2Dtype::Fp8E4m3Ue8m0K32,
                sources.iter().enumerate().map(|(row, &source_kind)| ExpertProtocolV2RowDescriptor {
                    row_id: row as u64, source_kind, source_request_id: 1, token_position: row as u64,
                    route_offset: row as u32 * geometry.topk, route_count: geometry.topk }).collect(),
                (0..rows * geometry.topk).map(|route| ExpertProtocolV2RouteEntry {
                    row_index: route / geometry.topk, expert_id: route % geometry.experts,
                    gate_weight: 1.0 }).collect(),
                vec![0; rows as usize * (geometry.hidden as usize + geometry.hidden as usize / 32)])?;
            request.encode()
        };
        for (sources, lane, expected) in [(vec![Prefill; 2], 1, 2),
            (vec![Benchmark; 2], 9, 2), (vec![Decode, MtpVerify], 1, 1)] {
            let frame = frame(&sources)?;
            let view = ExpertProtocolV2RequestView::parse(&frame)?;
            assert_eq!(execution_owner(&owners(), &view, lane)?.0, expected);
        }
        // A frame's later rows count too: MtpVerify behind Decode is reported, once per dtype.
        let verify = frame(&[Decode, MtpVerify])?;
        let (_, kinds) = execution_owner(&owners(), &ExpertProtocolV2RequestView::parse(&verify)?, 0)?;
        let seen = std::sync::atomic::AtomicU64::new(0);
        let mut decode = SourceKinds::default();
        decode.insert(Decode);
        let new = |kinds: SourceKinds, dtype| kinds.first_seen(dtype, &seen).collect::<Vec<_>>();
        assert_eq!(new(decode, ExpertV2Dtype::Fp8E4m3Ue8m0K32), [Decode]);
        assert_eq!(new(kinds, ExpertV2Dtype::Fp8E4m3Ue8m0K32), [MtpVerify]);
        assert_eq!(new(kinds, ExpertV2Dtype::Fp8E4m3Ue8m0K32), []);
        assert_eq!(new(kinds, ExpertV2Dtype::Bf16), [Decode, MtpVerify]);
        let mixed = frame(&[Decode, Prefill])?;
        let error = execution_owner(&owners(), &ExpertProtocolV2RequestView::parse(&mixed)?, 0).unwrap_err();
        assert!(matches!(error.downcast_ref::<ExecutionProtocolError>(), Some(ExecutionProtocolError::MixedOwners)));
        for (sources, lane) in [(vec![Decode; 81], 0), (vec![Decode], 2), (vec![Prefill; 2753], 0)] {
            let frame = frame(&sources)?;
            assert!(execution_owner(&owners(), &ExpertProtocolV2RequestView::parse(&frame)?, lane).is_err());
        }
        Ok(())
    }

    #[test]
    fn owner_credit_remains_held_until_each_reply_is_released() -> Result<()> {
        let mut queues = OwnerQueues::new(&owners());
        let units = (0..3).map(|_| queues.record(2)).collect::<Result<Vec<_>>>()?;
        let error = queues.admit(2).unwrap_err();
        assert!(matches!(error.downcast_ref::<ExecutionProtocolError>(),
            Some(ExecutionProtocolError::Full { owner: 2, limit: 3 })));
        assert!(queues.release(units[0]).is_err());
        queues.publish_oldest(2, None)?;
        assert!(queues.ready(units[0]) && !queues.ready(units[1]));
        assert!(queues.admit(2).is_err(), "completion alone cannot recycle retained I/O");
        queues.release(units[0])?;
        let replacement = queues.record(2)?;
        assert_ne!(replacement, units[0]);
        for unit in [units[1], units[2], replacement] {
            queues.publish_oldest(2, None)?;
            assert!(queues.ready(unit));
            queues.release(unit)?;
        }
        assert_eq!(queues.retained, vec![0; 3]);
        Ok(())
    }

    #[test]
    fn lane_set_transports_use_distinct_decode_credits_and_one_prefill_owner() -> Result<()> {
        use cuteafd_transport::expert::{SparkExperts, SparkWorld};
        use cuteafd_transport::worker_selection::{execution_owner, ExecutionOwner};
        use cuteafd_transport::{ExpertV2SourceKind, TcpTransportConfig};
        let mut admitted = owners();
        admitted.prefill.unit_rows = 2048;
        admitted.prefill.buffered_units = 2;
        let mut queues = OwnerQueues::new(&admitted);
        let set = crate::shared::serve::lanes::LaneSet::default();
        let peers = ["127.0.0.1:19455".parse()?];
        let mut transports = set.try_map(|lane| SparkExperts::new_world(SparkWorld::canonical(1)?,
            &peers, 2048, TcpTransportConfig::default(), u32::try_from(lane.index())?))?;
        let mut units = Vec::new();
        for (lane, transport) in transports.iter_mut().enumerate() {
            assert_eq!(transport.execution_lane(), lane as u32);
            for source in [ExpertV2SourceKind::Decode, ExpertV2SourceKind::MtpVerify] {
                assert_eq!(execution_owner(&admitted, source, transport.execution_lane(), 62)?,
                    ExecutionOwner::Decode(lane));
            }
            units.push(queues.record(lane)?);
            assert!(queues.admit(lane).is_err());
            assert_eq!(execution_owner(&admitted, ExpertV2SourceKind::Prefill,
                transport.execution_lane(), 2048)?, ExecutionOwner::Prefill);
            units.push(queues.record(admitted.decode.len())?);
            transport.reset_connections();
            assert_eq!(transport.execution_lane(), lane as u32);
        }
        assert_eq!(queues.retained, [1, 1, 2]);
        assert!(queues.admit(admitted.decode.len()).is_err());
        for unit in units {
            queues.publish_oldest(unit.owner, None)?;
            queues.release(unit)?;
        }
        assert_eq!(queues.retained, [0; 3]);
        Ok(())
    }

    /// Every published unit is counted with no timing flag set: decode units by count,
    /// prefill units with the pace their reply carries.
    #[test]
    fn published_units_move_the_unit_counters_without_a_timing_flag() -> Result<()> {
        use crate::shared::experts::execution::timing::UnitPace;
        let mut queues = OwnerQueues::new(&owners());
        assert_eq!(queues.stats, UnitStats::default());
        let (decode, first) = (queues.record(0)?, queues.record(2)?);
        queues.publish_oldest(0, Some(UnitPace { busy_us: 0, idle_us: 0 }))?;
        queues.publish_oldest(2, Some(UnitPace { busy_us: 700, idle_us: 30 }))?;
        queues.release(first)?;
        let second = queues.record(2)?;
        queues.publish_oldest(2, Some(UnitPace { busy_us: 900, idle_us: 0 }))?;
        assert_eq!(queues.stats, UnitStats { decode_units_total: 1, prefill_units_total: 2,
            prefill_unit_busy_ns_total: 1_600_000, prefill_unit_idle_ns_total: 30_000 });
        queues.release(second)?;
        queues.release(decode)?;
        Ok(())
    }

    /// The stats line is a debugging aid: nothing at the default info level, one line
    /// with the counters at debug.
    #[test]
    fn the_unit_stats_line_is_debug_only() -> Result<()> {
        use crate::shared::experts::execution::timing::UnitPace;
        #[derive(Clone, Default)]
        struct Buffer(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Buffer {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let mut queues = OwnerQueues::new(&owners());
        let unit = queues.record(2)?;
        queues.publish_oldest(2, Some(UnitPace { busy_us: 700, idle_us: 30 }))?;
        let logged = |level: tracing::Level| {
            let buffer = Buffer::default();
            let writer = buffer.clone();
            let subscriber = tracing_subscriber::fmt().with_max_level(level).with_ansi(false)
                .with_writer(move || writer.clone()).finish();
            cuteafd_core::test_tracing::with_default(subscriber, || queues.log_stats(3));
            let bytes = buffer.0.lock().unwrap().clone();
            String::from_utf8(bytes).unwrap()
        };
        assert_eq!(logged(tracing::Level::INFO), "", "nothing at the default level");
        let line = logged(tracing::Level::DEBUG);
        assert!(line.contains("DEBUG") && line.contains("cuteafd::expert_stats") && line.contains("Spark expert stats")
            && line.contains("prefill_unit_busy_ns_total") && line.contains("700000"), "{line}");
        assert_eq!(line.lines().count(), 1, "{line}");
        queues.release(unit)?;
        Ok(())
    }

    #[test]
    fn only_prefill_owner_units_carry_their_pace_until_release() -> Result<()> {
        use crate::shared::experts::execution::timing::UnitPace;
        let mut queues = OwnerQueues::new(&owners());
        let (decode, prefill) = (queues.record(0)?, queues.record(2)?);
        queues.publish_oldest(0, Some(UnitPace { busy_us: 5, idle_us: 6 }))?;
        queues.publish_oldest(2, Some(UnitPace { busy_us: 700, idle_us: 30 }))?;
        assert_eq!(queues.pace(decode), None, "decode owners never report a pace");
        assert_eq!(queues.pace(prefill), Some((700, 30)));
        queues.release(prefill)?;
        assert_eq!(queues.pace(prefill), None);
        queues.release(decode)?;
        Ok(())
    }

    #[test]
    fn decode_lanes_never_borrow_prefill_or_other_decode_credit() -> Result<()> {
        let mut queues = OwnerQueues::new(&owners());
        let first = queues.record(0)?;
        assert!(queues.admit(0).is_err());
        assert!(queues.admit(1).is_ok() && queues.admit(2).is_ok());
        let second = queues.record(1)?;
        queues.publish_oldest(1, None)?;
        assert!(!queues.ready(first) && queues.ready(second));
        queues.release(second)?;
        queues.publish_oldest(0, None)?;
        queues.release(first)?;
        Ok(())
    }

    #[test]
    fn the_owner_loop_parks_after_the_shared_idle_time() {
        let source = include_str!("local.rs");
        assert!(source.contains("let idle_spin = cuteafd_transport::wait_policy::wait_policy().idle_park;"));
    }

    /// Review #1298 I6: a silent TCP peer connected to the worker listener MUST NEVER block
    /// subsequent `accept()` calls, `b"RACT"` control streams, legacy JSON handshakes, or stop
    /// responsiveness for the 60 s peek timeout.
    #[test]
    fn silent_tcp_peer_never_stalls_subsequent_accept_or_ract_classification() -> Result<()> {
        use cuteafd_core::remote_arena::RemoteArenaOwner;
        use cuteafd_transport::remote_arena::control::test_fabric::MockControlFabric;
        use cuteafd_transport::remote_arena::{
            RemoteArenaClusterClient, SparkControlPeer, SparkRemoteArenaHost,
        };
        use std::io::{Read, Write};

        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;

        let fabric = MockControlFabric::new();
        let arenas = Arc::new(SparkRemoteArenaHost::new(
            0,
            9001,
            fabric.responder_driver(0, false),
            None,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let counters = WorkerAcceptCounters::new();
        let (legacy_tx, legacy_rx) = mpsc::channel::<String>();

        let stop_bg = Arc::clone(&stop);
        let arenas_bg = Arc::clone(&arenas);
        let counters_bg = counters.clone();
        let accept_join = thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let tx = legacy_tx.clone();
                        spawn_classified_connection(
                            stream,
                            0,
                            &counters_bg,
                            Arc::clone(&arenas_bg),
                            move |mut stream| {
                                let mut buf = String::new();
                                let _ = stream.read_to_string(&mut buf);
                                let _ = tx.send(buf);
                            },
                        );
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        // Client 1 connects and stays completely silent!
        let _silent = std::net::TcpStream::connect(addr)?;
        thread::sleep(Duration::from_millis(20));

        // Each step below must finish well inside the 60 s peek timeout a
        // serialized accept would wait out; the bound leaves room for a
        // loaded host without reaching it.
        const PROMPT: Duration = Duration::from_secs(4);
        // Client 2 immediately sends a `b"RACT"` control RPC while Client 1 is still silent.
        let started = Instant::now();
        let client = RemoteArenaClusterClient::new(fabric.initiator_driver())
            .with_timeout(PROMPT);
        let peer0 = SparkControlPeer {
            rank: 0,
            addr,
            worker_session_id: 9001,
        };
        client.release_owner(&[peer0], RemoteArenaOwner::Kv, "non-blocking peek test")?;
        assert!(
            started.elapsed() < PROMPT,
            "silent TCP client stalled RACT accept by {:?}",
            started.elapsed()
        );

        // Client 3 immediately sends a legacy JSON message while Client 1 is still silent.
        let legacy_started = Instant::now();
        {
            let mut legacy = std::net::TcpStream::connect(addr)?;
            legacy.write_all(b"{\"kind\":\"probe\"}\n")?;
        }
        let received = legacy_rx.recv_timeout(PROMPT)?;
        assert_eq!(received, "{\"kind\":\"probe\"}\n");
        assert!(
            legacy_started.elapsed() < PROMPT,
            "silent TCP client stalled legacy accept by {:?}",
            legacy_started.elapsed()
        );

        // Stop must exit immediately even while `_silent` is still open!
        let stop_started = Instant::now();
        stop.store(true, Ordering::Release);
        accept_join.join().unwrap();
        assert!(
            stop_started.elapsed() < PROMPT,
            "silent TCP client stalled accept-loop shutdown by {:?}",
            stop_started.elapsed()
        );
        drop(_silent);
        Ok(())
    }

    /// Pre-classification peek permit releases immediately after `peek_is_remote_arena_control`
    /// finishes (BEFORE dispatching into `on_legacy` or `serve_stream`) while the separate active
    /// handler permit remains held for the full handler lifetime so long-lived handlers neither
    /// starve accepts nor allow unbounded OS thread/FD growth.
    #[test]
    fn classifier_permit_releases_before_long_lived_handler_runs() -> Result<()> {
        use cuteafd_transport::remote_arena::control::test_fabric::MockControlFabric;
        use cuteafd_transport::remote_arena::SparkRemoteArenaHost;
        use std::io::Write;

        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let fabric = MockControlFabric::new();
        let arenas = Arc::new(SparkRemoteArenaHost::new(
            0,
            9002,
            fabric.responder_driver(0, false),
            None,
        ));
        let counters = WorkerAcceptCounters::new();
        let (entered_tx, entered_rx) = mpsc::channel::<(usize, usize)>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let mut client = std::net::TcpStream::connect(addr)?;
        let (server_stream, _) = listener.accept()?;
        // Send first byte of legacy JSON so `peek_is_remote_arena_control` returns Ok(false)
        // immediately without blocking.
        client.write_all(b"{")?;

        let counters_in_handler = counters.clone();
        spawn_classified_connection(
            server_stream,
            0,
            &counters,
            arenas,
            move |_stream| {
                let peek_in_handler = counters_in_handler.peek.load(Ordering::Acquire);
                let active_in_handler = counters_in_handler.active.load(Ordering::Acquire);
                let _ = entered_tx.send((peek_in_handler, active_in_handler));
                // Held until the test released it (or its unwinding dropped the sender).
                let _ = release_rx.recv();
                let _ = done_tx.send(());
            },
        );

        let (observed_peek, observed_active) = entered_rx.recv_timeout(Duration::from_secs(30))?;
        assert_eq!(
            observed_peek, 0,
            "peek permit must be dropped before entering on_legacy handler"
        );
        assert_eq!(
            observed_active, 1,
            "active handler permit must stay held while on_legacy handler runs"
        );
        assert_eq!(counters.peek.load(Ordering::Acquire), 0);
        assert_eq!(counters.active.load(Ordering::Acquire), 1);
        let _ = release_tx.send(());
        done_rx.recv_timeout(Duration::from_secs(30))?;
        let deadline = Instant::now() + Duration::from_secs(30);
        while counters.active.load(Ordering::Acquire) != 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            counters.active.load(Ordering::Acquire),
            0,
            "active handler permit must release after on_legacy returns"
        );
        drop(client);
        Ok(())
    }

    /// Dual connection caps enforce BOTH invariants simultaneously:
    /// 1. `MAX_CONCURRENT_WORKER_PEEK_HANDLERS` (64) bounds concurrent silent pre-classification
    ///    peeks without leaking active permits, while already-active handlers (`peek == 0`) do
    ///    not consume peek permits and therefore cannot starve new accepts.
    /// 2. `MAX_CONCURRENT_WORKER_ACTIVE_HANDLERS` (256) strictly bounds total live handler
    ///    threads/FDs once long-lived handlers saturate the active cap, dropping excess
    ///    connections without spawning threads and recovering cleanly when handlers finish.
    #[test]
    fn dual_worker_connection_caps_bound_peek_and_active_handlers() -> Result<()> {
        use cuteafd_transport::remote_arena::control::test_fabric::MockControlFabric;
        use cuteafd_transport::remote_arena::SparkRemoteArenaHost;
        use std::io::Write;

        assert_eq!(MAX_CONCURRENT_WORKER_PEEK_HANDLERS, 64);
        assert_eq!(MAX_CONCURRENT_WORKER_ACTIVE_HANDLERS, 256);

        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let fabric = MockControlFabric::new();
        let arenas = Arc::new(SparkRemoteArenaHost::new(
            0,
            9003,
            fabric.responder_driver(0, false),
            None,
        ));
        // Small explicit limits (max_peek = 1, max_active = 2) exercise both saturation edges
        // deterministically without spawning hundreds of OS threads.
        let counters = WorkerAcceptCounters::with_limits(1, 2);

        // 1. Saturate peek cap with one held peek permit (simulating a silent peer mid-peek):
        //    an incoming connection must be dropped without spawning or leaking an active permit.
        {
            let _held_peek =
                AcceptHandlerPermit::try_acquire(&counters.peek, counters.max_peek).unwrap();
            let mut client = std::net::TcpStream::connect(addr)?;
            let (server_stream, _) = listener.accept()?;
            client.write_all(b"{")?;
            let ran = Arc::new(AtomicBool::new(false));
            let ran_bg = Arc::clone(&ran);
            spawn_classified_connection(
                server_stream,
                0,
                &counters,
                Arc::clone(&arenas),
                move |_| {
                    ran_bg.store(true, Ordering::Release);
                },
            );
            assert!(!ran.load(Ordering::Acquire));
            assert_eq!(
                counters.active.load(Ordering::Acquire),
                0,
                "rejected peek must release its tentative active permit immediately"
            );
            assert_eq!(counters.peek.load(Ordering::Acquire), 1);
            drop(client);
        }
        assert_eq!(counters.peek.load(Ordering::Acquire), 0);

        // 2. Launch 2 long-lived active handlers (exceeding `max_peek = 1`, filling `max_active = 2`):
        //    proves active handlers do NOT starve the 2nd accept once the 1st releases its peek permit.
        let (entered_tx, entered_rx) = mpsc::channel::<usize>();
        let (rel1_tx, rel1_rx) = mpsc::channel::<()>();
        let (rel2_tx, rel2_rx) = mpsc::channel::<()>();
        let mut clients = Vec::new();
        for (idx, rel_rx) in [(1usize, rel1_rx), (2usize, rel2_rx)] {
            let mut c = std::net::TcpStream::connect(addr)?;
            let (s, _) = listener.accept()?;
            c.write_all(b"{")?;
            clients.push(c);
            let tx = entered_tx.clone();
            spawn_classified_connection(s, 0, &counters, Arc::clone(&arenas), move |_| {
                let _ = tx.send(idx);
                // Held until released below (or the test's unwinding drops the sender).
                let _ = rel_rx.recv();
            });
            assert_eq!(entered_rx.recv_timeout(Duration::from_secs(30))?, idx);
        }
        assert_eq!(counters.peek.load(Ordering::Acquire), 0);
        assert_eq!(counters.active.load(Ordering::Acquire), 2);

        // 3. With `active == max_active` (2), a 3rd connection MUST be dropped immediately without
        //    spawning a thread or leaking a peek permit!
        let mut c3 = std::net::TcpStream::connect(addr)?;
        let (s3, _) = listener.accept()?;
        c3.write_all(b"{")?;
        let third_ran = Arc::new(AtomicBool::new(false));
        let third_ran_bg = Arc::clone(&third_ran);
        spawn_classified_connection(s3, 0, &counters, Arc::clone(&arenas), move |_| {
            third_ran_bg.store(true, Ordering::Release);
        });
        assert!(!third_ran.load(Ordering::Acquire));
        assert_eq!(counters.active.load(Ordering::Acquire), 2);
        assert_eq!(counters.peek.load(Ordering::Acquire), 0);
        drop(c3);

        // 4. Release the 2 active handlers -> `active` returns to 0 and a fresh connection runs.
        let _ = rel1_tx.send(());
        let _ = rel2_tx.send(());
        let deadline = Instant::now() + Duration::from_secs(30);
        while counters.active.load(Ordering::Acquire) != 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(counters.active.load(Ordering::Acquire), 0);

        let mut c4 = std::net::TcpStream::connect(addr)?;
        let (s4, _) = listener.accept()?;
        c4.write_all(b"{")?;
        let (ok_tx, ok_rx) = mpsc::channel::<()>();
        spawn_classified_connection(s4, 0, &counters, arenas, move |_| {
            let _ = ok_tx.send(());
        });
        ok_rx.recv_timeout(Duration::from_secs(30))?;
        drop(c4);
        drop(clients);
        Ok(())
    }

    #[test]
    fn default_worker_peek_timeout_matches_control_timeout() {
        assert_eq!(
            cuteafd_transport::remote_arena::DEFAULT_REMOTE_ARENA_PEEK_TIMEOUT,
            Duration::from_secs(60)
        );
    }

    #[test]
    fn peek_timeout_logs_warn_and_releases_permits_without_calling_legacy() -> Result<()> {
        use cuteafd_transport::remote_arena::control::test_fabric::MockControlFabric;
        use cuteafd_transport::remote_arena::SparkRemoteArenaHost;
        use std::io::Read;

        #[derive(Clone, Default)]
        struct CaptureWriter(Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for CaptureWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let fabric = MockControlFabric::new();
        let arenas = Arc::new(SparkRemoteArenaHost::new(
            1,
            9004,
            fabric.responder_driver(1, false),
            None,
        ));
        let counters = WorkerAcceptCounters::new();

        // 1. Direct synchronous classification test captures WARN log with peer/elapsed/timeout.
        let silent_client = std::net::TcpStream::connect(addr)?;
        let expected_peer = silent_client.local_addr()?.to_string();
        let (server_stream, _) = listener.accept()?;
        let peek_permit =
            AcceptHandlerPermit::try_acquire(&counters.peek, counters.max_peek).unwrap();
        let captured = CaptureWriter::default();
        let captured_for_sub = captured.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .with_writer(move || captured_for_sub.clone())
            .finish();
        let legacy_called = Arc::new(AtomicBool::new(false));
        let legacy_called_bg = Arc::clone(&legacy_called);
        tracing::subscriber::with_default(subscriber, || {
            classify_and_dispatch_connection(
                server_stream,
                1,
                peek_permit,
                Arc::clone(&arenas),
                Duration::from_millis(60),
                move |_| {
                    legacy_called_bg.store(true, Ordering::Release);
                },
            );
        });
        assert!(!legacy_called.load(Ordering::Acquire));
        assert_eq!(counters.peek.load(Ordering::Acquire), 0);
        let logs = String::from_utf8(captured.0.lock().unwrap().clone())?;
        assert!(logs.contains("WARN"), "expected WARN log, got: {logs}");
        assert!(
            logs.contains("dropping connection after RemoteArena control peek failed"),
            "missing drop message in logs: {logs}"
        );
        assert!(
            logs.contains(&expected_peer),
            "missing peer address {expected_peer} in logs: {logs}"
        );
        assert!(
            logs.contains("timeout_ms=60")
                && logs.contains("elapsed_ms=")
                && logs.contains("kind=TimedOut"),
            "missing timing/TimedOut context in logs: {logs}"
        );
        drop(silent_client);

        // 2. Spawned handler drops socket and releases both peek and active permits on timeout.
        let mut spawned_silent = std::net::TcpStream::connect(addr)?;
        spawned_silent.set_read_timeout(Some(Duration::from_secs(5)))?;
        let (server_stream2, _) = listener.accept()?;
        let legacy_called2 = Arc::new(AtomicBool::new(false));
        let legacy_called2_bg = Arc::clone(&legacy_called2);
        spawn_classified_connection_with_timeout(
            server_stream2,
            1,
            &counters,
            arenas,
            Duration::from_millis(60),
            move |_| {
                legacy_called2_bg.store(true, Ordering::Release);
            },
        );
        let mut buf = [0u8; 1];
        assert_eq!(spawned_silent.read(&mut buf)?, 0, "server must close timed-out socket");
        let deadline = Instant::now() + Duration::from_secs(5);
        while (counters.peek.load(Ordering::Acquire) != 0
            || counters.active.load(Ordering::Acquire) != 0)
            && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(!legacy_called2.load(Ordering::Acquire));
        assert_eq!(counters.peek.load(Ordering::Acquire), 0);
        assert_eq!(counters.active.load(Ordering::Acquire), 0);
        Ok(())
    }

    #[test]
    fn delayed_legacy_header_succeeds_and_clean_eof_does_not_warn() -> Result<()> {
        use cuteafd_transport::remote_arena::control::test_fabric::MockControlFabric;
        use cuteafd_transport::remote_arena::SparkRemoteArenaHost;
        use std::io::{Read, Write};

        #[derive(Clone, Default)]
        struct CaptureWriter(Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for CaptureWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let fabric = MockControlFabric::new();
        let arenas = Arc::new(SparkRemoteArenaHost::new(
            0,
            9005,
            fabric.responder_driver(0, false),
            None,
        ));
        let counters = WorkerAcceptCounters::new();

        // 1. Delayed first byte succeeds when peek_timeout exceeds peer delay.
        let delayed_client = thread::spawn(move || -> Result<()> {
            let mut s = std::net::TcpStream::connect(addr)?;
            thread::sleep(Duration::from_millis(80));
            s.write_all(b"{\"message\":\"delayed_start\"}\n")?;
            Ok(())
        });
        let (server_stream, _) = listener.accept()?;
        let (tx, rx) = mpsc::channel::<String>();
        spawn_classified_connection_with_timeout(
            server_stream,
            0,
            &counters,
            Arc::clone(&arenas),
            Duration::from_secs(2),
            move |mut s| {
                let mut body = String::new();
                let _ = s.read_to_string(&mut body);
                let _ = tx.send(body);
            },
        );
        assert_eq!(rx.recv_timeout(Duration::from_secs(5))?, "{\"message\":\"delayed_start\"}\n");
        delayed_client.join().unwrap()?;

        // 2. Clean immediate EOF probe is quiet across BOTH classifier and real `on_legacy`
        //    (`handle_roce_bootstrap_connection`), emitting zero WARN logs.
        let identity: cuteafd_transport::worker_selection::WorkerIdentity =
            serde_json::from_value(serde_json::json!({
                "checkpoint": "0".repeat(64),
                "geometry": [6144, 384, 8, 2048, 70],
                "world": 1,
            }))?;
        let selection =
            cuteafd_transport::worker_selection::WorkerSelection::new(identity, &[13])?;
        let installed =
            cuteafd_transport::worker_selection::InstalledModelAdmission::new(0, selection, None)?;
        let ring_budget = cuteafd_transport::RingBudget::new(1 << 20);
        let (admit_tx, _admit_rx) = mpsc::sync_channel(4);

        let eof_client = std::net::TcpStream::connect(addr)?;
        let (eof_server, _) = listener.accept()?;
        drop(eof_client);
        let peek_permit =
            AcceptHandlerPermit::try_acquire(&counters.peek, counters.max_peek).unwrap();
        let captured = CaptureWriter::default();
        let captured_for_sub = captured.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .with_writer(move || captured_for_sub.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            classify_and_dispatch_connection(
                eof_server,
                0,
                peek_permit,
                Arc::clone(&arenas),
                Duration::from_secs(2),
                |stream| {
                    handle_roce_bootstrap_connection(
                        stream,
                        1 << 20,
                        false,
                        Arc::clone(&ring_budget),
                        &installed,
                        None,
                        &admit_tx,
                    );
                },
            );
        });
        let logs = String::from_utf8(captured.0.lock().unwrap().clone())?;
        assert!(
            logs.is_empty(),
            "clean EOF must emit zero WARN logs on classifier or real bootstrap path: {logs}"
        );

        // 3. A non-empty malformed legacy connection still reaches real `handle_roce_bootstrap_connection`
        //    and logs WARN `"native RoCE bootstrap failed"`.
        let mut malformed_client = std::net::TcpStream::connect(addr)?;
        let (malformed_server, _) = listener.accept()?;
        malformed_client.write_all(b"{")?;
        drop(malformed_client);
        let peek_permit =
            AcceptHandlerPermit::try_acquire(&counters.peek, counters.max_peek).unwrap();
        let captured_malformed = CaptureWriter::default();
        let captured_malformed_sub = captured_malformed.clone();
        let subscriber_malformed = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .with_writer(move || captured_malformed_sub.clone())
            .finish();
        tracing::subscriber::with_default(subscriber_malformed, || {
            classify_and_dispatch_connection(
                malformed_server,
                0,
                peek_permit,
                arenas,
                Duration::from_secs(2),
                |stream| {
                    handle_roce_bootstrap_connection(
                        stream,
                        1 << 20,
                        false,
                        Arc::clone(&ring_budget),
                        &installed,
                        None,
                        &admit_tx,
                    );
                },
            );
        });
        let malformed_logs = String::from_utf8(captured_malformed.0.lock().unwrap().clone())?;
        assert!(
            malformed_logs.contains("WARN")
                && malformed_logs.contains("native RoCE bootstrap failed"),
            "malformed legacy stream must still warn on real bootstrap path: {malformed_logs}"
        );
        Ok(())
    }
}

/// Release any borrowed display-carveout lease that expert loading did not
/// consume (for instance an arena smaller than the lent slice or a failed load),
/// so slices return to `atticd` and post-load `MemAvailable` samples stay exact.
struct PendingCarveoutGuard;
impl Drop for PendingCarveoutGuard {
    fn drop(&mut self) {
        let released = cuteafd_ffi::attic::release_pending();
        if released > 0 {
            tracing::info!(bytes = released,
                "spark-attic: released unconsumed display carveout after expert load");
        }
    }
}

/// Borrow the GB10 display carveout for this worker's routed-expert arena, fail
/// open: every refusal logs one line and the worker loads exactly as before.
fn borrow_carveout(wanted: u64) {
    if !cuteafd_ffi::attic::enabled() { return; }
    let settings = cuteafd_ffi::attic::Settings::from_env();
    match cuteafd_ffi::attic::borrow(&settings, wanted) {
        Ok(Some(lease)) => {
            tracing::info!(bytes = lease.bytes(), version = %lease.version,
                socket = %settings.socket.display(), "spark-attic: borrowed the display carveout for routed experts");
            cuteafd_ffi::attic::install(lease);
        }
        Ok(None) => tracing::info!("spark-attic: nothing free to lend; running without the display carveout"),
        Err(error) => tracing::info!(%error, "spark-attic: running without the display carveout"),
    }
}
