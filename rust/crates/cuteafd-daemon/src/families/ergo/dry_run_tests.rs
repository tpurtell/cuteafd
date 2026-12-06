//! CPU dry-run of serve-ergo's Spark startup up to the workers' validated reports.
//!
//! Four child processes run the real `expertd` (parsed from the witness kit's argv) on
//! the CPU stub native library in extent-only mode, over the complete Ergo MXFP4
//! header snapshot. The parent runs serve-ergo's own coordinator half (`admit_spark`):
//! the real `SparkAdmission::select` sends each worker its selection; each worker then
//! resolves the image-layout PROGRAMS.json, validates topology/recipe and its native
//! exports, mounts its weights, builds its execution owners and reports; the
//! coordinator reconciles every report (resident bytes, slices, rings, measured
//! workspace). The coordinator then builds serve-ergo's Spark link (`link_spark`) and
//! bootstraps every rank's session: the real control handshake on loopback, with the
//! stub's control-plane RC endpoints behind a fixture RoCE port, up to each worker's
//! ready message and the coordinator's checks of it, then the link's native warm-up
//! (extent-only: launches compute nothing). Nothing here computes a kernel,
//! pushes through SparkNest (the snapshot is not a SparkNest namespace, so workers
//! mount) or moves data over RDMA.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use cuteafd_ffi::{ergo::PartialFormat, native_library_lifetime_fixture::Fixture};
use std::{net::SocketAddr, path::Path, process::Command};

const CHILD: &str = "CUTEAFD_ERGO_DRY_RUN_WORKER";
const WORLD: usize = 4;
/// The r5 witness's measured Spark worker budgets were 123.34-123.49 GB.
const BUDGET: usize = 123_341_463_552;
/// The witness's RTX PRO 6000 (96 GiB) coordinator device.
const RTX_BYTES: usize = 96 << 30;
/// Fixture RoCE device every loopback control connection selects.
const RDMA_DEVICE: &str = "fixture_rdma0";

/// The image's Ergo MXFP4 Spark partial exports (export_b12x_ergo_aot.py, SM121):
/// FP8 input, every partial format, at the exact K32 widths of TP4 and TP6.
fn programs_manifest() -> Result<serde_json::Value> {
    let mut programs = Vec::new();
    for width in [672usize, 704, 1024] {
        for format in PartialFormat::ALL {
            let name = format!("ergo_mxfp4_fp8_w{width}_partials_{}", format.label());
            let pointers = ["x", "ids", "up", "up_scale", "down", "down_scale", "row_map", "out", "scratch"]
                .map(|name| serde_json::json!({"name": name}));
            programs.push(serde_json::json!({
                "name": name, "family": "ergo_mxfp4", "op": "ergo_mxfp4_partials",
                "geometry": {
                    "hidden": 8192, "intermediate": 4096, "slice": width, "experts": 256, "top_k": 8,
                    "max_rows": 4096, "weights": "mxfp4", "activations": "a4", "activation": "relu2",
                    "input_format": "fp8", "partial_format": format.label(), "row_bytes": format.row_bytes(),
                },
                "pointers": pointers,
                "scalars": [{"name": "region_rows", "type": "int32"}, {"name": "rows", "type": "int32"}],
                "scratch_bytes_at_capacity": {
                    "scratch": cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(width, 4096)?,
                },
                "capacity_rows": 4096,
            }));
        }
    }
    Ok(serde_json::json!({"schema": 1, "programs": programs}))
}

/// One rank: the witness kit's exact `expertd` argv (worker.sh) on a private stub DSO
/// whose `<lib>/../share/PROGRAMS.json` mirrors the image layout.
fn worker(sandbox: &Path, snapshot: &Path, rank: usize, port: u16) -> Result<()> {
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(sandbox.join("lib/share/PROGRAMS.json"))?)?;
    let fixture = Fixture::build_in(&sandbox.join("lib"))?;
    // Configure the same DSO instance expertd loads below (dlopen of one path).
    let library = fixture.load()?;
    fixture.extent_only(&library)?;
    fixture.configure_memory(&library, 0, BUDGET + (8 << 30))?;
    // GB10: 48 SMs of SM121, as the coordinator admits Spark ranks.
    fixture.configure_device_identity(&library, 48, 12, 1, "fixture")?;
    fixture.register_programs(&library, manifest["programs"].as_array().context("programs")?)?;
    cuteafd_transport::fabric::install_loopback_fixture_port(RDMA_DEVICE);
    let preflight = cuteafd_transport::verbs_host_preflight()?;
    ensure!(
        preflight.infiniband_path == format!("fixture:{RDMA_DEVICE}")
            && cuteafd_transport::verbs_host_available(),
        "loopback fixture port must satisfy verbs-host preflight without /dev/infiniband: {preflight:?}"
    );
    // The images' ENV: the transport opens its RDMA endpoints through this library.
    // Set before this child starts its runtime threads.
    std::env::set_var("CUTEAFD_NATIVE_LIB", fixture.module_path());
    let (rank, budget, listen) = (rank.to_string(), BUDGET.to_string(), format!("127.0.0.1:{port}"));
    let cli = crate::cli::Cli::try_parse_from([
        "cuteafd", "expertd", "--spark-carveout", "off", "--snapshot", snapshot.to_str().context("snapshot")?,
        "--native-lib", fixture.module_path().to_str().context("module")?,
        "--rank", &rank, "--world", "4", "--device-budget-bytes", &budget, "--listen", &listen,
    ])?;
    let crate::cli::Commands::Expertd(args) = cli.command else { anyhow::bail!("expertd argv") };
    // main.rs applies --spark-carveout before dispatching expertd.
    cuteafd_ffi::attic::set_enabled(false);
    cuteafd_loader::serving_capacity::spark_memory::set_carveout_enabled(false);
    let result = tokio::runtime::Runtime::new()?.block_on(crate::shared::experts::service::run(args));
    drop(library);
    result
}

/// Child processes log like the daemon (warnings and refusals), captured by the parent.
fn trace_to_stderr() {
    let _ = tracing_subscriber::fmt().with_writer(std::io::stderr).with_ansi(false)
        .with_max_level(tracing::Level::INFO).try_init();
}

/// Whether a local TCP socket listens on `port` (IPv4, `/proc/net/tcp` state 0A).
fn listening(port: u16) -> bool {
    std::fs::read_to_string("/proc/net/tcp").is_ok_and(|table| table.lines().skip(1).any(|line| {
        let fields: Vec<&str> = line.split_whitespace().collect();
        fields.len() > 3 && fields[3] == "0A"
            && fields[1].rsplit_once(':').is_some_and(|(_, hex)| u16::from_str_radix(hex, 16) == Ok(port))
    }))
}

/// serve-ergo's coordinator half for `onboard` RTX layers: the witness kit's argv
/// (run.sh) for prefill and decode, the default reply policy, and the solver's
/// working-set shape (routed layers after the onboarded prefix go to the Sparks).
fn dry_run(onboard: usize) -> Result<()> {
    let test = std::thread::current().name().context("test name")?.to_owned();
    let child = |role: String| {
        let mut command = Command::new(std::env::current_exe()?);
        command.args(["--exact", &test, "--nocapture"]).env(CHILD, role)
            .env_remove("CUTEAFD_SPARK_REPLY_FORMAT")
            .env_remove("CUTEAFD_SPARK_PREFILL_REPLY_FORMAT")
            .env_remove("CUTEAFD_SPARK_DECODE_REPLY_FORMAT")
            .env_remove("CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP")
            .stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
        anyhow::Ok(command)
    };
    match std::env::var(CHILD).ok().as_deref() {
        // Process-global expert geometry and reply formats: every role is its own process.
        None => {
            let started = std::time::Instant::now();
            let output = child("coordinator".into())?.output()?;
            let logs = format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            ensure!(output.status.success(), "Ergo dry-run coordinator failed ({}):\n{logs}", output.status);
            for line in String::from_utf8_lossy(&output.stdout).lines().filter(|line| line.starts_with("Ergo Spark dry-run")) {
                println!("{line}");
            }
            println!("Ergo Spark dry-run, {onboard} onboarded: admitted and bootstrapped in {:.1} s",
                started.elapsed().as_secs_f64());
            return Ok(());
        }
        Some("coordinator") => trace_to_stderr(),
        Some(spec) => {
            trace_to_stderr();
            let mut parts = spec.split('|');
            let (sandbox, snapshot) = (parts.next().context("sandbox")?, parts.next().context("snapshot")?);
            let (rank, port) = (parts.next().context("rank")?, parts.next().context("port")?);
            return worker(Path::new(sandbox), Path::new(snapshot), rank.parse()?, port.parse()?);
        }
    }
    let base = Fixture::build_for_tests()?;
    let sandbox = tempfile::tempdir_in(base.directory())?;
    // The sparse snapshot's expert holes are what the workers mount: on tmpfs they read
    // from the zero page, while a disk filesystem fills page cache with every byte
    // (about 425 GiB at 13 onboarded layers, which oomd kills under pressure).
    let shm = Path::new("/dev/shm");
    let snapshots = if shm.is_dir() { tempfile::tempdir_in(shm)? } else { tempfile::tempdir_in(base.directory())? };
    let snapshot = snapshots.path().join("snapshot");
    cuteafd_loader::plan::testing::write_ergo_mxfp4_snapshot(&snapshot);
    std::fs::create_dir_all(sandbox.path().join("lib/share"))?;
    std::fs::write(sandbox.path().join("lib/share/PROGRAMS.json"), serde_json::to_vec(&programs_manifest()?)?)?;
    let peers = (0..WORLD).map(|_| Ok(std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?))
        .collect::<Result<Vec<SocketAddr>>>()?;
    let mut children = peers.iter().enumerate().map(|(rank, peer)|
        Ok(child(format!("{}|{}|{rank}|{}", sandbox.path().display(), snapshot.display(), peer.port()))?.spawn()?))
        .collect::<Result<Vec<_>>>()?;
    // A probe connection would be a malformed selection to the worker: watch the
    // kernel's listening sockets instead, and stop early if a worker exits.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    while !peers.iter().all(|peer| listening(peer.port())) {
        for (rank, child) in children.iter_mut().enumerate() {
            ensure!(child.try_wait()?.is_none() || listening(peers[rank].port()), "worker {rank} exited before listening");
        }
        ensure!(std::time::Instant::now() < deadline, "workers did not listen within 120 s");
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let admitted = (|| -> Result<()> {
        let view = cuteafd_loader::plan::checkpoint::CheckpointView::select(&snapshot,
            cuteafd_loader::plan::checkpoint::CoreView::Original)?;
        let input = cuteafd_loader::plan::PlanInput::open_view(&view)?;
        let cfg = cuteafd_loader::families::ergo::ErgoConfig::from_hf(&input.checkpoint().config)?;
        let peer_list = peers.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
        let cli = crate::cli::Cli::try_parse_from([
            "cuteafd", "serve-ergo", "--snapshot", snapshot.to_str().context("snapshot")?,
            "--native-lib", "/opt/cuteafd/lib/libcuteafd_native.so",
            "--manifest", "/opt/cuteafd/share/PROGRAMS.json", "--device", "0", "--split-device", "1",
            "--peers", &peer_list, "--pool-tokens", "262144", "--max-context-tokens", "262144",
            "--rtx-expert-layers", "auto", "--embedding-placement", "gpu", "--host-cache-bytes", "0",
            "--prefill-rows", "2752", "--prefill-waves", "3", "--prefill-span-rows", "8256",
            "--gqa-kv-cache", "fp8", "--swa-kv-cache", "fp8", "--decode-graphs", "false",
        ])?;
        let crate::cli::Commands::ServeErgo(args) = cli.command else { anyhow::bail!("serve-ergo argv") };
        let prefill = args.prefill()?;
        let decode = cuteafd_loader::plan::decode_rows::resolve(&cuteafd_loader::plan::families::ergo::ERGO,
            cuteafd_loader::plan::decode_rows::DecodeRowsRequest {
                requested: args.decode_rows.as_option(), concurrency: args.max_sequences as u64,
                decode_lanes: 1, rtx_gpus: args.devices().len(), draft_length: None,
            })?;
        ensure!((prefill.unit_rows, prefill.waves, prefill.span_rows, decode) == (2752, 3, 8256, 64),
            "witness shape changed: {prefill:?} decode {decode}");
        let first = cfg.num_dense_blocks;
        let spark = cuteafd_loader::placement::SparkWorkingSet {
            rtx_layers: (first..first + onboard).collect(),
            spark_layers: (first + onboard..cfg.layers).collect(),
            spark_ranks: WORLD,
            prefill_lanes: cuteafd_loader::placement::families::ergo::LANES,
        };
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::ERGO)
            .map_err(|old| anyhow::anyhow!("geometry already {old:?}"))?;
        let policy = cuteafd_loader::families::ergo::replies::ErgoPartialPolicy::from_formats(
            cuteafd_core::spark_reply::requested());
        let prepared = super::admit_spark(&input, &spark, &cfg, prefill, decode as usize, &peers, policy)?;
        // serve-ergo's post-admission half, on the coordinator's own stub instance.
        cuteafd_transport::fabric::install_loopback_fixture_port(RDMA_DEVICE);
        let preflight = cuteafd_transport::verbs_host_preflight()?;
        ensure!(
            preflight.infiniband_path == format!("fixture:{RDMA_DEVICE}")
                && cuteafd_transport::verbs_host_available(),
            "loopback fixture port must satisfy verbs-host preflight without /dev/infiniband: {preflight:?}"
        );
        let library = std::sync::Arc::new(base.load()?);
        base.extent_only(&library)?;
        base.configure_memory(&library, 0, RTX_BYTES)?;
        std::env::set_var("CUTEAFD_NATIVE_LIB", base.module_path());
        // serve-ergo's PreWeight RuntimeInventory preloads native modules long before open_spark.
        crate::shared::inventory::preload_native_modules(&library)?;
        let link = super::link_spark(&library, prepared, &peers).context("Spark link bootstrap")?;
        drop(link);
        Ok(())
    })();
    // Bootstrapped workers wait for waves this dry-run never dispatches.
    let mut logs = String::new();
    let mut accepted = 0;
    for (rank, mut child) in children.drain(..).enumerate() {
        let _ = child.kill();
        let output = child.wait_with_output()?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        // As on hardware: ready after admission, then the coordinator's session accepted.
        accepted += usize::from(stderr.contains("native local RoCE expert worker ready")
            && stderr.contains("expert RoCE endpoint selected from control address"));
        logs.push_str(&format!("--- rank {rank} ({})\n{}{stderr}", output.status,
            String::from_utf8_lossy(&output.stdout)));
    }
    admitted.and_then(|()| {
        ensure!(accepted == WORLD, "{accepted}/{WORLD} workers logged a ready worker and an accepted session");
        println!("Ergo Spark dry-run, {onboard} onboarded: {accepted}/{WORLD} worker sessions bootstrapped");
        Ok(())
    }).with_context(|| format!("Ergo Spark dry-run with {onboard} onboarded layers; worker logs:\n{logs}"))
}

/// Merge gate: TP4 with 61 onboarded layers (two Spark layers), the same code path.
#[test]
fn ergo_mxfp4_spark_workers_admit_serve_ergo_selection_on_cpu() -> Result<()> {
    dry_run(61)
}

/// Full tier (scripts/dev/cpu-gate FULL_TESTS): the r4-r6 witness split, TP4 with 13
/// onboarded layers (50 Spark layers, ~107 GiB of sparse checkpoint reads per rank).
#[test]
fn ergo_mxfp4_spark_workers_admit_the_witness_selection_on_cpu() -> Result<()> {
    dry_run(13)
}
