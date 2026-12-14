//! CPU dry-run of serve-ergo's Spark startup up to the workers' validated reports.
//!
//! Four child processes run the real `expertd` (parsed from the witness kit's argv) on
//! the CPU stub native library in extent-only mode, over a complete Ergo MXFP4 or
//! EXL3-K4-MC header snapshot. The parent runs serve-ergo's own coordinator half (`admit_spark`):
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
/// Peak resident set of each rank and of the coordinator. Fake device memory is
/// unbacked until written: ranks once held ~28 GiB each and OOM-killed the gate host.
const PEAK_RSS_BYTES: usize = 3 << 30;

/// A live process's peak resident set (`VmHWM`), in bytes.
fn peak_rss(pid: &str) -> Result<usize> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status"))?;
    let kib = status.lines().find_map(|line| line.strip_prefix("VmHWM:")).context("VmHWM")?;
    Ok(kib.trim().trim_end_matches("kB").trim().parse::<usize>()? << 10)
}

/// The routed-expert package a dry-run's workers and coordinator load.
#[derive(Clone, Copy, Debug)]
enum Package {
    /// Official `Amazon-FMR/Ergo` stacked MXFP4.
    Mxfp4,
    /// `wrldsuksgo2mars/Ergo-EXL3-K4-MC`, original core view: per-expert K4 MUL1 trellis.
    Exl3K4Mc,
}

impl Package {
    fn write_snapshot(self, dir: &Path) -> Result<()> {
        match self {
            Self::Mxfp4 => cuteafd_loader::plan::testing::write_ergo_mxfp4_snapshot(dir),
            Self::Exl3K4Mc => {
                cuteafd_loader::plan::testing::write_ergo_mc_snapshot(dir);
                write_mul1_markers(dir)?;
            }
        }
        Ok(())
    }

    fn programs_manifest(self) -> Result<serde_json::Value> {
        match self {
            Self::Mxfp4 => programs_manifest(),
            Self::Exl3K4Mc => exl3_programs_manifest(),
        }
    }
}

/// The header template's payloads are holes. Workers verify each projection's `.mul1`
/// scalar before mounting it (`paired_load.rs`), so store the codebook multiplier in
/// every marker of this private copy, as the published checkpoint does.
fn write_mul1_markers(dir: &Path) -> Result<()> {
    use std::io::{Read, Seek, SeekFrom, Write};
    let marker = cuteafd_ffi::ergo::EXL3_MUL1_MULTIPLIER.to_le_bytes();
    let mut written = 0;
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_none_or(|extension| extension != "safetensors") { continue; }
        let mut file = std::fs::OpenOptions::new().read(true).write(true).open(&path)?;
        let mut length = [0; 8];
        file.read_exact(&mut length)?;
        let length = u64::from_le_bytes(length);
        let mut header = vec![0; usize::try_from(length)?];
        file.read_exact(&mut header)?;
        let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header)?;
        for (name, tensor) in &header {
            if !name.ends_with(".mul1") { continue; }
            let start = tensor["data_offsets"][0].as_u64().context("mul1 offset")?;
            ensure!(tensor["data_offsets"][1].as_u64() == Some(start + 4), "{name} is not one I32");
            file.seek(SeekFrom::Start(8 + length + start))?;
            file.write_all(&marker)?;
            written += 1;
        }
    }
    ensure!(written > 0, "EXL3 snapshot has no MUL1 markers");
    Ok(())
}

/// The image's Ergo EXL3 Spark exports (SM121 expert manifest): K4 MUL1 rank programs
/// at every exported H128 width, the gather/scatter routes and every partial format.
fn exl3_programs_manifest() -> Result<serde_json::Value> {
    use cuteafd_ffi::ergo::{EXL3_BITS, EXL3_MUL1_MULTIPLIER, EXL3_UNIT, EXL3_WIDTHS, EXPERTS, HIDDEN,
        INTERMEDIATE, MAX_ROWS, TOPK, exl3_rank_scratch_extents};
    let names = |names: &[&str]| names.iter().map(|name| serde_json::json!({"name": name})).collect::<Vec<_>>();
    let ints = |names: &[&str]| names.iter().map(|name| serde_json::json!({"name": name, "type": "int32"})).collect::<Vec<_>>();
    let mut programs = Vec::new();
    for width in EXL3_WIDTHS {
        let keys = ["up_rotated", "down_rotated", "rotation_table", "up_scales", "down_scales", "partial",
            "up_accum", "activation", "down_accum"];
        let scratch: serde_json::Map<_, _> = keys.into_iter().map(str::to_owned)
            .zip(exl3_rank_scratch_extents(width, MAX_ROWS)?.map(|bytes| serde_json::json!(bytes))).collect();
        programs.push(serde_json::json!({
            "name": format!("ergo_exl3_rank_{width}"), "family": "ergo_exl3", "op": "ergo_exl3_rank",
            "params": {"max_rows": MAX_ROWS, "width": width},
            "geometry": {"hidden": HIDDEN, "intermediate": INTERMEDIATE, "width": width, "units": width / EXL3_UNIT,
                "experts": EXPERTS, "topk": TOPK, "max_rows": MAX_ROWS, "codebook": "mul1",
                "multiplier": EXL3_MUL1_MULTIPLIER, "bits": EXL3_BITS, "activation": "relu2",
                "projections": ["up", "down"], "packed_unit_bytes": HIDDEN * EXL3_UNIT * EXL3_BITS / 8,
                "payload_bytes": HIDDEN * width * EXL3_BITS / 8, "arithmetic_route": "native_legacy_m16",
                "output_dtype": "f32"},
            "pointers": names(&["x", "up_trellis", "up_suh", "up_svh", "down_trellis", "down_suh", "down_svh",
                "up_rotated", "down_rotated", "rotation_table", "up_scales", "down_scales", "partial", "up_accum",
                "activation", "down_accum", "output"]),
            "scalars": ints(&["rows", "cta_limit"]), "scratch_bytes_at_capacity": scratch, "capacity_rows": MAX_ROWS,
        }));
    }
    for (op, ingress) in [("gather", true), ("scatter", false)] {
        programs.push(serde_json::json!({
            "name": format!("ergo_exl3_{op}"), "family": "ergo_exl3", "op": format!("ergo_exl3_{op}"),
            "params": {"max_rows": MAX_ROWS},
            "geometry": {"hidden": HIDDEN, "topk": TOPK, "max_rows": MAX_ROWS, "ingress": ingress},
            "pointers": names(&["source", "slots", "output"]), "scalars": ints(&["rows", "region_rows", "cta_limit"]),
            "scratch_bytes_at_capacity": {}, "capacity_rows": MAX_ROWS,
        }));
    }
    for format in PartialFormat::ALL {
        programs.push(serde_json::json!({
            "name": format!("ergo_exl3_partial_{}", format.label()), "family": "ergo_exl3", "op": "ergo_exl3_partial",
            "params": {"max_rows": MAX_ROWS, "format": format.label()},
            "geometry": {"width": HIDDEN, "topk": TOPK, "format": format.record(), "rotated": false,
                "row_bytes": format.row_bytes()},
            "pointers": names(&["fc2", "svh", "ids", "expert_map", "row_map", "out"]),
            "scalars": ints(&["region_rows", "rows", "local_experts", "experts"]),
            "scratch_bytes_at_capacity": {}, "capacity_rows": MAX_ROWS,
        }));
    }
    Ok(serde_json::json!({"schema": 1, "programs": programs}))
}

/// The image's Ergo MXFP4 Spark partial exports (export_b12x_ergo_aot.py, SM121):
/// FP8 input, BF16, FP8 and i8 partials (the epilogue cannot write row-scaled NVFP4), at
/// the exact K32 widths of TP4 and TP6. i8 is the default prefill reply.
fn programs_manifest() -> Result<serde_json::Value> {
    // The ranks load the process's ERGO_EXPERT_ACTIVATIONS set (default a8).
    let activations = cuteafd_ffi::ergo::expert_activations();
    let mut programs = Vec::new();
    for width in [672usize, 704, 1024] {
        for format in [PartialFormat::Bf16, PartialFormat::Fp8, PartialFormat::I8] {
            let name = activations.program_name(cuteafd_ffi::ergo::Mxfp4InputFormat::Fp8, width, format);
            let pointers = ["x", "ids", "up", "up_scale", "down", "down_scale", "row_map", "out", "scratch"]
                .map(|name| serde_json::json!({"name": name}));
            programs.push(serde_json::json!({
                "name": name, "family": "ergo_mxfp4", "op": "ergo_mxfp4_partials",
                "geometry": {
                    "hidden": 8192, "intermediate": 4096, "slice": width, "experts": 256, "top_k": 8,
                    "max_rows": 4096, "weights": "mxfp4", "activations": activations.label(), "activation": "relu2",
                    "input_format": "fp8", "partial_format": format.label(), "row_bytes": format.row_bytes(),
                },
                "pointers": pointers,
                "scalars": [{"name": "region_rows", "type": "int32"}, {"name": "rows", "type": "int32"}],
                "scratch_bytes_at_capacity": {
                    "scratch": cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(width, 4096, activations)?,
                },
                "capacity_rows": 4096,
            }));
            if activations == cuteafd_ffi::ergo::ExpertActivations::A8 {
                let seg_cap = cuteafd_ffi::ergo::SEGMENT_MAX_ROWS;
                let seg_name = activations.segments_program_name(
                    cuteafd_ffi::ergo::Mxfp4InputFormat::Fp8, width, format,
                );
                programs.push(serde_json::json!({
                    "name": seg_name, "family": "ergo_mxfp4", "op": "ergo_mxfp4_partials",
                    "geometry": {
                        "hidden": 8192, "intermediate": 4096, "slice": width, "experts": 256, "top_k": 8,
                        "max_rows": seg_cap, "weights": "mxfp4", "activations": activations.label(),
                        "activation": "relu2", "input_format": "fp8", "partial_format": format.label(),
                        "row_bytes": format.row_bytes(), "row_addresses": true,
                    },
                    "pointers": pointers,
                    "scalars": [{"name": "region_rows", "type": "int32"}, {"name": "rows", "type": "int32"}],
                    "scratch_bytes_at_capacity": {
                        "scratch": cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(width, seg_cap, activations)?,
                    },
                    "capacity_rows": seg_cap,
                }));
            }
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
fn dry_run(package: Package, onboard: usize) -> Result<()> {
    let test = std::thread::current().name().context("test name")?.to_owned();
    let child = |role: String| {
        let mut command = Command::new(std::env::current_exe()?);
        command.args(["--exact", &test, "--nocapture"]).env(CHILD, role)
            .env_remove("CUTEAFD_SPARK_REPLY_FORMAT")
            .env_remove("CUTEAFD_SPARK_PREFILL_REPLY_FORMAT")
            .env_remove("CUTEAFD_SPARK_DECODE_REPLY_FORMAT")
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
            println!("Ergo Spark dry-run, {package:?}, {onboard} onboarded: admitted and bootstrapped in {:.1} s",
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
    package.write_snapshot(&snapshot)?;
    std::fs::create_dir_all(sandbox.path().join("lib/share"))?;
    std::fs::write(sandbox.path().join("lib/share/PROGRAMS.json"), serde_json::to_vec(&package.programs_manifest()?)?)?;
    let peers = (0..WORLD).map(|_| Ok(std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?))
        .collect::<Result<Vec<SocketAddr>>>()?;
    let mut children = peers.iter().enumerate().map(|(rank, peer)|
        Ok(child(format!("{}|{}|{rank}|{}", sandbox.path().display(), snapshot.display(), peer.port()))?.spawn()?))
        .collect::<Result<Vec<_>>>()?;
    // A probe connection would be a malformed selection to the worker: watch the
    // kernel's listening sockets instead, and stop early if a worker exits. The
    // deadline is only a hang guard: startup under concurrently running gates is slow.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(300);
    while !peers.iter().all(|peer| listening(peer.port())) {
        for (rank, child) in children.iter_mut().enumerate() {
            ensure!(child.try_wait()?.is_none() || listening(peers[rank].port()), "worker {rank} exited before listening");
        }
        ensure!(std::time::Instant::now() < deadline, "workers did not listen within 300 s");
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
            cuteafd_core::spark_reply::requested(), match package {
                Package::Mxfp4 => cuteafd_loader::families::ergo::NativeSparkFormat::Mxfp4,
                Package::Exl3K4Mc => cuteafd_loader::families::ergo::NativeSparkFormat::Exl3,
            });
        let prepared = super::admit_spark(&input, &spark, &cfg, prefill, decode as usize, &peers, policy, 0)?;
        // serve-ergo's post-admission half, on the coordinator's own stub instance.
        cuteafd_transport::fabric::install_loopback_fixture_port(RDMA_DEVICE);
        let library = std::sync::Arc::new(base.load()?);
        base.extent_only(&library)?;
        base.configure_memory(&library, 0, RTX_BYTES)?;
        std::env::set_var("CUTEAFD_NATIVE_LIB", base.module_path());
        // serve-ergo's PreWeight RuntimeInventory preloads native modules long before open_spark.
        crate::shared::inventory::preload_native_modules(&library)?;
        let link = super::link_spark_for_backend(
            &library,
            prepared,
            &peers,
            matches!(package, Package::Exl3K4Mc),
        )
        .context("Spark link bootstrap")?;
        drop(link);
        let peak = peak_rss("self")?;
        ensure!(peak <= PEAK_RSS_BYTES, "coordinator peak RSS {peak} bytes exceeds {PEAK_RSS_BYTES}");
        Ok(())
    })();
    // Bootstrapped workers wait for waves this dry-run never dispatches.
    let mut logs = String::new();
    let mut accepted = 0;
    let mut peaks = Vec::new();
    for (rank, mut child) in children.drain(..).enumerate() {
        // Read before the kill: a reaped rank has no status left.
        peaks.push(peak_rss(&child.id().to_string()).map_err(|error| format!("rank {rank}: {error:#}")));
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
        let peaks = peaks.into_iter().map(|peak| peak.map_err(anyhow::Error::msg)).collect::<Result<Vec<_>>>()?;
        println!("Ergo Spark dry-run, {package:?}, {onboard} onboarded: rank peak RSS {peaks:?} bytes");
        ensure!(peaks.iter().all(|&peak| peak <= PEAK_RSS_BYTES), "rank peak RSS {peaks:?} exceeds {PEAK_RSS_BYTES} bytes");
        println!("Ergo Spark dry-run, {package:?}, {onboard} onboarded: {accepted}/{WORLD} worker sessions bootstrapped");
        Ok(())
    }).with_context(|| format!("Ergo Spark dry-run ({package:?}) with {onboard} onboarded layers; worker logs:\n{logs}"))
}

/// Merge gate: TP4 with 61 onboarded layers (two Spark layers), the same code path.
#[test]
fn ergo_mxfp4_spark_workers_admit_serve_ergo_selection_on_cpu() -> Result<()> {
    dry_run(Package::Mxfp4, 61)
}

/// Merge gate: the same TP4 path for the EXL3-K4-MC package (two Spark layers).
#[test]
fn ergo_exl3_k4_mc_spark_workers_admit_serve_ergo_selection_on_cpu() -> Result<()> {
    dry_run(Package::Exl3K4Mc, 61)
}

/// Full tier (scripts/dev/cpu-gate FULL_TESTS): the r4-r6 witness split, TP4 with 13
/// onboarded layers (50 Spark layers, ~107 GiB of sparse checkpoint reads per rank).
#[test]
fn ergo_mxfp4_spark_workers_admit_the_witness_selection_on_cpu() -> Result<()> {
    dry_run(Package::Mxfp4, 13)
}
