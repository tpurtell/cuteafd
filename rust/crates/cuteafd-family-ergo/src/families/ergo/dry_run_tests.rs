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
use std::{
    fs::File,
    net::SocketAddr,
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    time::{Duration, Instant},
};

const CHILD: &str = "CUTEAFD_ERGO_DRY_RUN_WORKER";
const SHARED_SNAPSHOT: &str = "CUTEAFD_ERGO_DRY_RUN_SNAPSHOT";
const WORKER_LISTEN_TIMEOUT: Duration = Duration::from_secs(300);
const WORKER_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(30);
const COORDINATOR_TIMEOUT: Duration = Duration::from_secs(480);
const CHILD_CASE_TIMEOUT: Duration = Duration::from_secs(120);
const CHILD_WAIT_POLL: Duration = Duration::from_millis(25);
const DIAGNOSTIC_TAIL_BYTES: usize = 8192;
const DIAGNOSTIC_TAIL_LINES: usize = 80;
/// The r5 witness's measured Spark worker budgets were 123.34-123.49 GB.
const BUDGET: usize = 123_341_463_552;
/// The witness's RTX PRO 6000 (96 GiB) coordinator device.
const RTX_BYTES: usize = 96 << 30;
/// Fixture RoCE device every loopback control connection selects.
const RDMA_DEVICE: &str = "fixture_rdma0";
/// The reply-reference derivation's down programs, by width.
const DOWN_PROGRAM: &str = "ergo_exl3_down_";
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Package {
    /// Official `Amazon-FMR/Ergo` stacked MXFP4.
    Mxfp4,
    /// `wrldsuksgo2mars/Ergo-EXL3-K4-MC`, original core view: per-expert K4 MUL1 trellis.
    Exl3K4Mc,
}

impl Package {
    fn write_snapshot(self, dir: &Path) -> Result<()> {
        match self {
            Self::Mxfp4 => cuteafd_loader_placement::plan::testing::write_ergo_mxfp4_snapshot(dir),
            Self::Exl3K4Mc => {
                cuteafd_loader_ergo::plan::testing::write_ergo_mc_snapshot(dir);
                write_mul1_markers(dir)?;
            }
        }
        Ok(())
    }

    fn experts(self) -> cuteafd_loader_ergo::families::ergo::NativeSparkFormat {
        match self {
            Self::Mxfp4 => cuteafd_loader_ergo::families::ergo::NativeSparkFormat::Mxfp4,
            Self::Exl3K4Mc => cuteafd_loader_ergo::families::ergo::NativeSparkFormat::Exl3,
        }
    }

    fn programs_manifest(self) -> Result<serde_json::Value> {
        match self {
            Self::Mxfp4 => programs_manifest(),
            Self::Exl3K4Mc => exl3_programs_manifest(),
        }
    }
}

/// One dry-run: what the Sparks serve and the reply keys every process resolves.
#[derive(Clone, Copy, Debug)]
pub(super) struct Case {
    pub(super) package: Package,
    pub(super) world: usize,
    /// Routed layers on the RTX; the rest go to the Sparks.
    pub(super) onboard: usize,
    /// `--decode-rows`; `None` keeps the default (64).
    pub(super) decode_rows: Option<usize>,
    pub(super) prefill: Option<cuteafd_core::SparkReplyFormat>,
    pub(super) decode: Option<cuteafd_core::SparkReplyFormat>,
    /// A published sidecar, and `SPARK_REPLY_TRANSFORM=mean` instead of `off` beside an explicit
    /// `prefill`. An omitted `prefill` leaves the transform unset too.
    pub(super) mean: bool,
    /// `ERGO_EXPERT_INPUT`.
    pub(super) input: cuteafd_core::ErgoExpertInput,
}

impl Case {
    /// TP4 with the default replies: the witness kit's shape.
    const fn witness(package: Package, onboard: usize) -> Self {
        Self { package, world: 4, onboard, decode_rows: None, prefill: None, decode: None, mean: false,
            input: cuteafd_core::ErgoExpertInput::Fp8 }
    }

    /// Applies the reply keys as `main` does, once per process, on the rank EXL3 backend (the
    /// one with every writer, and the only one whose programs the fixture exports).
    fn set_replies(&self) -> Result<()> {
        use cuteafd_core::spark_reply::{set_requested, set_requested_transform, SparkReplyFormats, SparkReplyTransform};
        cuteafd_core::set_ergo_spark_exl3_mode(cuteafd_core::ErgoSparkExl3Mode::Rank).map_err(anyhow::Error::msg)?;
        set_requested(SparkReplyFormats { prefill: self.prefill, decode: self.decode }).map_err(anyhow::Error::msg)?;
        set_requested_transform(self.prefill.map(|_| if self.mean { SparkReplyTransform::Mean } else { SparkReplyTransform::Off }))
            .map_err(anyhow::Error::msg)
    }
}

/// The header template's payloads are holes. Workers verify each projection's `.mul1`
/// scalar before mounting it (`paired_load.rs`), so store the codebook multiplier in
/// every marker of this private copy, as the published checkpoint does.
fn write_mul1_markers(dir: &Path) -> Result<()> {
    use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, Visitor};
    use std::borrow::Cow;
    use std::fmt;
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TensorDataOffsets;
    impl<'de> DeserializeSeed<'de> for TensorDataOffsets {
        type Value = Option<[u64; 2]>;
        fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error> {
            struct EntryVisitor;
            impl<'de> Visitor<'de> for EntryVisitor {
                type Value = Option<[u64; 2]>;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("safetensors tensor header object")
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Self::Value, A::Error> {
                    let mut offsets = None;
                    while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                        if key == "data_offsets" {
                            offsets = Some(map.next_value::<[u64; 2]>()?);
                        } else {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                    Ok(offsets)
                }
            }
            deserializer.deserialize_map(EntryVisitor)
        }
    }

    struct Mul1Header;
    impl<'de> DeserializeSeed<'de> for Mul1Header {
        type Value = Vec<(String, u64, u64)>;
        fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error> {
            struct HeaderVisitor;
            impl<'de> Visitor<'de> for HeaderVisitor {
                type Value = Vec<(String, u64, u64)>;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("safetensors header object")
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Self::Value, A::Error> {
                    let mut markers = Vec::new();
                    while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                        if key.ends_with(".mul1") {
                            let offsets = map.next_value_seed(TensorDataOffsets)?
                                .ok_or_else(|| serde::de::Error::custom(format!("{key}: missing data_offsets")))?;
                            markers.push((key.into_owned(), offsets[0], offsets[1]));
                        } else {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                    Ok(markers)
                }
            }
            deserializer.deserialize_map(HeaderVisitor)
        }
    }

    let marker = cuteafd_ffi::ergo::EXL3_MUL1_MULTIPLIER.to_le_bytes();
    let shards: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|entry| match entry {
            Ok(entry) => {
                let path = entry.path();
                path.extension().is_some_and(|ext| ext == "safetensors").then_some(Ok(path))
            }
            Err(err) => Some(Err(err)),
        })
        .collect::<std::io::Result<_>>()?;
    let written = AtomicUsize::new(0);
    let next = AtomicUsize::new(0);
    let workers = shards.len().clamp(1, 4);
    let errors = std::sync::Mutex::new(Vec::<anyhow::Error>::new());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= shards.len() { break; }
                let path = &shards[idx];
                let res = (|| -> Result<usize> {
                    let mut file = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
                    let mut length = [0; 8];
                    file.read_exact(&mut length)?;
                    let length = u64::from_le_bytes(length);
                    let mut header = vec![0; usize::try_from(length)?];
                    file.read_exact(&mut header)?;
                    let mut de = serde_json::Deserializer::from_slice(&header);
                    let mut markers = Mul1Header.deserialize(&mut de)?;
                    de.end()?;
                    markers.sort_unstable_by_key(|&(_, start, _)| start);
                    for (name, start, end) in &markers {
                        ensure!(*end == *start + 4, "{name} is not one I32");
                        file.seek(SeekFrom::Start(8 + length + *start))?;
                        file.write_all(&marker)?;
                    }
                    Ok(markers.len())
                })();
                match res {
                    Ok(count) => { written.fetch_add(count, Ordering::Relaxed); }
                    Err(err) => { errors.lock().unwrap().push(err); break; }
                }
            });
        }
    });
    if let Some(err) = errors.into_inner().unwrap().into_iter().next() {
        return Err(err);
    }
    ensure!(written.load(Ordering::Relaxed) > 0, "EXL3 snapshot has no MUL1 markers");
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
    programs.push(serde_json::json!({
        "name": "ergo_exl3_partial_i6", "family": "ergo_exl3", "op": "ergo_exl3_partial",
        "params": {"max_rows": MAX_ROWS, "format": "i6"},
        "geometry": {"width": HIDDEN, "topk": TOPK, "format": "i6", "rotated": false, "reference": false,
            "row_bytes": 6416, "gain_offset": null},
        "pointers": names(&["fc2", "svh", "ids", "expert_map", "row_map", "out"]),
        "scalars": ints(&["region_rows", "rows", "local_experts", "experts"]),
        "scratch_bytes_at_capacity": {}, "capacity_rows": MAX_ROWS,
    }));
    // RFC #573: the referenced prefill writers and the startup derivation's down projections.
    for (format, row_bytes, gain_offset) in [("i8", 8592, 8576), ("i6", 6416, 6404)] {
        programs.push(serde_json::json!({
            "name": format!("ergo_exl3_partial_{format}_ref"), "family": "ergo_exl3", "op": "ergo_exl3_partial_ref",
            "params": {"max_rows": MAX_ROWS, "format": format},
            "geometry": {"width": HIDDEN, "topk": TOPK, "format": format, "rotated": false, "reference": true,
                "row_bytes": row_bytes, "gain_offset": gain_offset},
            "pointers": names(&["fc2", "svh", "ids", "expert_map", "row_map", "q", "out"]),
            "scalars": ints(&["region_rows", "rows", "local_experts", "experts"]),
            "scratch_bytes_at_capacity": {}, "capacity_rows": MAX_ROWS,
        }));
    }
    for width in EXL3_WIDTHS {
        let keys = ["down_rotated", "rotation_table", "down_scales", "partial", "down_accum"];
        let scratch: serde_json::Map<_, _> = keys.into_iter().map(str::to_owned)
            .zip(cuteafd_ffi::ergo::exl3_down_scratch_extents(width, 1)?.map(|bytes| serde_json::json!(bytes))).collect();
        programs.push(serde_json::json!({
            "name": format!("{DOWN_PROGRAM}{width}"), "family": "ergo_exl3", "op": "ergo_exl3_down",
            "params": {"max_rows": 1, "width": width},
            "geometry": {"hidden": HIDDEN, "width": width, "units": width / EXL3_UNIT, "max_rows": 1,
                "codebook": "mul1", "multiplier": EXL3_MUL1_MULTIPLIER, "bits": EXL3_BITS, "projections": ["down"],
                "identity": false, "payload_bytes": HIDDEN * width * EXL3_BITS / 8,
                "arithmetic_route": "native_legacy_m16", "input_dtype": "f32", "output_dtype": "f32"},
            "pointers": names(&["x", "down_trellis", "down_suh", "down_svh", "down_rotated", "rotation_table",
                "down_scales", "partial", "down_accum", "output"]),
            "scalars": ints(&["rows", "cta_limit"]), "scratch_bytes_at_capacity": scratch, "capacity_rows": 1,
        }));
    }
    Ok(serde_json::json!({"schema": 1, "programs": programs}))
}

/// Makes every down projection write a nonzero output.
fn fill_down_outputs(fixture: &Fixture, library: &cuteafd_ffi::NativeLibrary, programs: &[serde_json::Value]) -> Result<()> {
    for (index, program) in programs.iter().enumerate() {
        if program["name"].as_str().is_some_and(|name| name.starts_with(DOWN_PROGRAM)) {
            let output = program["pointers"].as_array().context("pointers")?.len() - 1;
            fixture.fill_on_launch(library, index, output, cuteafd_ffi::ergo::HIDDEN)?;
        }
    }
    Ok(())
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
fn worker(case: Case, sandbox: &Path, snapshot: &Path, rank: usize, listen: &str) -> Result<()> {
    case.set_replies()?;
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(sandbox.join("lib/share/PROGRAMS.json"))?)?;
    let fixture = Fixture::build_in(&sandbox.join("lib"))?;
    // Configure the same DSO instance expertd loads below (dlopen of one path).
    let library = fixture.load()?;
    fixture.extent_only(&library)?;
    fixture.configure_memory(&library, 0, BUDGET + (8 << 30))?;
    // GB10: 48 SMs of SM121, as the coordinator admits Spark ranks.
    fixture.configure_device_identity(&library, 48, 12, 1, "fixture")?;
    fixture.configure_device_flags(&library, 0)?;
    let programs = manifest["programs"].as_array().context("programs")?;
    fixture.register_programs(&library, programs)?;
    // Nothing computes, but a zero down output is a degenerate mean, which startup refuses.
    fill_down_outputs(&fixture, &library, programs)?;
    cuteafd_transport::fabric::install_loopback_fixture_port(RDMA_DEVICE, *listen.parse::<std::net::SocketAddrV4>()?.ip());
    // The images' ENV: the transport opens its RDMA endpoints through this library.
    // Set before this child starts its runtime threads.
    std::env::set_var("CUTEAFD_NATIVE_LIB", fixture.module_path());
    let (rank, world, budget) = (rank.to_string(), case.world.to_string(), BUDGET.to_string());
    let cli = crate::cli::Cli::try_parse_from([
        "cuteafd", "expertd", "--spark-carveout", "off", "--snapshot", snapshot.to_str().context("snapshot")?,
        "--native-lib", fixture.module_path().to_str().context("module")?,
        "--rank", &rank, "--world", &world, "--device-budget-bytes", &budget, "--listen", listen,
    ])?;
    let crate::cli::Commands::Expertd(args) = cli.command else { anyhow::bail!("expertd argv") };
    // main.rs applies --spark-carveout before dispatching expertd.
    cuteafd_ffi::attic::set_enabled(false);
    cuteafd_loader_placement::serving_capacity::spark_memory::set_carveout_enabled(false);
    let result = tokio::runtime::Runtime::new()?.block_on(crate::shared::experts::service::run(args));
    drop(library);
    result
}

/// Child processes log like the daemon (warnings and refusals), captured by the parent.
fn trace_to_stderr() {
    let _ = tracing_subscriber::fmt().with_writer(std::io::stderr).with_ansi(false)
        .with_max_level(tracing::Level::INFO).try_init();
}

/// `count` free addresses for one dry-run's workers. The workers bind them later, so a port is
/// only safe from other dry-runs on an address of this process's own (its id within 127/8), and
/// from this one while every port is held until all are chosen.
fn worker_addresses(count: usize) -> Result<Vec<SocketAddr>> {
    let [_, b, c, d] = std::process::id().to_be_bytes();
    let ip = std::net::Ipv4Addr::new(127, 64 | b, c, d);
    let held = (0..count).map(|_| std::net::TcpListener::bind((ip, 0))).collect::<std::io::Result<Vec<_>>>()?;
    Ok(held.iter().map(std::net::TcpListener::local_addr).collect::<std::io::Result<_>>()?)
}

/// Whether a local TCP socket listens on `peer` (IPv4, `/proc/net/tcp` state 0A).
fn listening(peer: SocketAddr) -> bool {
    let std::net::IpAddr::V4(ip) = peer.ip() else { return false };
    let address = format!("{:08X}:{:04X}", u32::from_le_bytes(ip.octets()), peer.port());
    std::fs::read_to_string("/proc/net/tcp").is_ok_and(|table| table.lines().skip(1).any(|line| {
        let fields: Vec<&str> = line.split_whitespace().collect();
        fields.len() > 3 && fields[3] == "0A" && fields[1] == address
    }))
}

/// Bounded UTF-8-safe tail of captured child output for timeout/failure diagnostics.
fn tail_text(bytes: &[u8], max_bytes: usize, max_lines: usize) -> String {
    let text = String::from_utf8_lossy(bytes);
    if text.is_empty() {
        return "<empty>".to_owned();
    }
    let lines: Vec<&str> = text.lines().collect();
    let truncated_lines = lines.len() > max_lines;
    let slice = if truncated_lines { &lines[lines.len() - max_lines..] } else { &lines };
    let joined = slice.join("\n");
    if joined.len() <= max_bytes {
        return if truncated_lines {
            format!("... (showing last {max_lines} of {} lines, {} total bytes)\n{joined}", lines.len(), bytes.len())
        } else {
            joined
        };
    }
    let mut start = joined.len() - max_bytes;
    while !joined.is_char_boundary(start) {
        start += 1;
    }
    format!("... (showing tail of {} total bytes)\n{}", bytes.len(), &joined[start..])
}

struct CapturedOutput {
    status: ExitStatus,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

/// Child process whose stdout and stderr go directly to regular files in a test
/// tempdir rather than OS pipes, preventing pipe-buffer deadlocks when Linux
/// pipe quotas shrink under concurrent load, while bounding every wait.
struct CapturedChild {
    label: String,
    pid: u32,
    child: Child,
    exited: Option<ExitStatus>,
    stdout_path: PathBuf,
    stderr_path: PathBuf,
    _owned_log_dir: Option<tempfile::TempDir>,
}

impl CapturedChild {
    fn spawn_in_dir(label: impl Into<String>, command: &mut Command, log_dir: &Path, stem: &str) -> Result<Self> {
        let label = label.into();
        std::fs::create_dir_all(log_dir)?;
        let stdout_path = log_dir.join(format!("{stem}.stdout"));
        let stderr_path = log_dir.join(format!("{stem}.stderr"));
        let stdout_file = File::create(&stdout_path)
            .with_context(|| format!("creating stdout capture for {label}"))?;
        let stderr_file = File::create(&stderr_path)
            .with_context(|| format!("creating stderr capture for {label}"))?;
        command.stdin(Stdio::null())
            .stdout(Stdio::from(stdout_file))
            .stderr(Stdio::from(stderr_file));
        let child = command.spawn().with_context(|| format!("spawning {label}"))?;
        let pid = child.id();
        Ok(Self { label, pid, child, exited: None, stdout_path, stderr_path, _owned_log_dir: None })
    }

    fn spawn_temp(label: impl Into<String>, command: &mut Command, stem: &str) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let mut child = Self::spawn_in_dir(label, command, dir.path(), stem)?;
        child._owned_log_dir = Some(dir);
        Ok(child)
    }

    fn try_wait(&mut self) -> Result<Option<ExitStatus>> {
        if let Some(status) = self.exited {
            return Ok(Some(status));
        }
        if let Some(status) = self.child.try_wait()? {
            self.exited = Some(status);
            return Ok(Some(status));
        }
        Ok(None)
    }

    fn read_logs(&self) -> (Vec<u8>, Vec<u8>) {
        (
            std::fs::read(&self.stdout_path).unwrap_or_default(),
            std::fs::read(&self.stderr_path).unwrap_or_default(),
        )
    }

    fn tailed_logs(&self) -> String {
        let (stdout, stderr) = self.read_logs();
        format!(
            "stdout:\n{}\nstderr:\n{}",
            tail_text(&stdout, DIAGNOSTIC_TAIL_BYTES, DIAGNOSTIC_TAIL_LINES),
            tail_text(&stderr, DIAGNOSTIC_TAIL_BYTES, DIAGNOSTIC_TAIL_LINES),
        )
    }

    fn poll_exit(&mut self, timeout: Duration) -> Result<Option<CapturedOutput>> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = self.try_wait()? {
                let (stdout, stderr) = self.read_logs();
                return Ok(Some(CapturedOutput { status, stdout, stderr }));
            }
            if Instant::now() >= deadline {
                return Ok(None);
            }
            std::thread::sleep(CHILD_WAIT_POLL);
        }
    }

    fn wait_with_timeout(&mut self, timeout: Duration) -> Result<CapturedOutput> {
        if let Some(output) = self.poll_exit(timeout)? {
            return Ok(output);
        }
        let _ = self.child.kill();
        let _ = self.poll_exit(Duration::from_secs(2));
        anyhow::bail!(
            "{} (pid {}) timed out after {:.2} s;\n{}",
            self.label,
            self.pid,
            timeout.as_secs_f64(),
            self.tailed_logs(),
        )
    }

    fn kill_and_reap(&mut self, timeout: Duration) -> Result<CapturedOutput> {
        if let Some(status) = self.try_wait()? {
            let (stdout, stderr) = self.read_logs();
            return Ok(CapturedOutput { status, stdout, stderr });
        }
        let _ = self.child.kill();
        if let Some(output) = self.poll_exit(timeout)? {
            return Ok(output);
        }
        anyhow::bail!(
            "{} (pid {}) did not exit within {:.2} s after kill;\n{}",
            self.label,
            self.pid,
            timeout.as_secs_f64(),
            self.tailed_logs(),
        )
    }
}

impl Drop for CapturedChild {
    fn drop(&mut self) {
        if self.exited.is_none() && matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.poll_exit(Duration::from_secs(1));
        }
    }
}

fn self_test_command(test: &str) -> Result<Command> {
    let mut command = Command::new(std::env::current_exe()?);
    command.args(["--exact", test, "--nocapture", "--include-ignored"]);
    Ok(command)
}

fn run_command_with_timeout(label: &str, command: &mut Command, timeout: Duration) -> Result<CapturedOutput> {
    let mut child = CapturedChild::spawn_temp(label, command, "child")?;
    child.wait_with_timeout(timeout)
}

fn stop_workers_and_collect_tails(
    children: &mut [CapturedChild],
    shutdown_timeout: Duration,
    skip_rank: Option<usize>,
) -> String {
    let mut notes = Vec::new();
    for (rank, child) in children.iter_mut().enumerate() {
        if skip_rank == Some(rank) {
            let _ = child.kill_and_reap(shutdown_timeout);
            continue;
        }
        let note = match child.kill_and_reap(shutdown_timeout) {
            Ok(out) => format!(
                "--- {} ({})\nstdout:\n{}\nstderr:\n{}",
                child.label,
                out.status,
                tail_text(&out.stdout, DIAGNOSTIC_TAIL_BYTES, DIAGNOSTIC_TAIL_LINES),
                tail_text(&out.stderr, DIAGNOSTIC_TAIL_BYTES, DIAGNOSTIC_TAIL_LINES),
            ),
            Err(err) => format!("--- {} (shutdown error: {err:#})", child.label),
        };
        notes.push(note);
    }
    notes.join("\n")
}

fn bail_exited_worker(
    children: &mut [CapturedChild],
    peers: &[SocketAddr],
    exited_rank: usize,
    status: ExitStatus,
    shutdown_timeout: Duration,
) -> Result<()> {
    let mut diagnostics = format!(
        "{} (pid {}) exited with {status} before listening on {};\n{}",
        children[exited_rank].label,
        children[exited_rank].pid,
        peers[exited_rank],
        children[exited_rank].tailed_logs(),
    );
    let extra = stop_workers_and_collect_tails(children, shutdown_timeout, Some(exited_rank));
    if !extra.is_empty() {
        diagnostics.push_str(&format!("\nother workers:\n{extra}"));
    }
    anyhow::bail!("{diagnostics}")
}

fn wait_for_workers_listening(
    children: &mut [CapturedChild],
    peers: &[SocketAddr],
    timeout: Duration,
    shutdown_timeout: Duration,
) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        if peers.iter().all(|&peer| listening(peer)) {
            for (rank, child) in children.iter_mut().enumerate() {
                if let Some(status) = child.try_wait()? {
                    return bail_exited_worker(children, peers, rank, status, shutdown_timeout);
                }
            }
            return Ok(());
        }
        for (rank, child) in children.iter_mut().enumerate() {
            if let Some(status) = child.try_wait()? {
                return bail_exited_worker(children, peers, rank, status, shutdown_timeout);
            }
        }
        if Instant::now() >= deadline {
            let stuck: Vec<usize> = peers.iter().enumerate()
                .filter_map(|(rank, &peer)| (!listening(peer)).then_some(rank))
                .collect();
            let stuck_desc = stuck.iter()
                .map(|&rank| format!("{} (pid {}, peer {})", children[rank].label, children[rank].pid, peers[rank]))
                .collect::<Vec<_>>()
                .join(", ");
            let stuck_tails = stuck.iter()
                .map(|&rank| format!("--- {} ({})\n{}", children[rank].label, peers[rank], children[rank].tailed_logs()))
                .collect::<Vec<_>>()
                .join("\n");
            let _ = stop_workers_and_collect_tails(children, shutdown_timeout, None);
            anyhow::bail!(
                "worker(s) did not listen within {:.2} s: [{stuck_desc}];\n{stuck_tails}",
                timeout.as_secs_f64(),
            );
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// serve-ergo's coordinator half for `onboard` RTX layers: the witness kit's argv
/// (run.sh) for prefill and decode, the default reply policy, and the solver's
/// working-set shape (routed layers after the onboarded prefix go to the Sparks).
fn dry_run(case: Case) -> Result<()> {
    let Case { package, world, onboard, .. } = case;
    let test = std::thread::current().name().context("test name")?.to_owned();
    let child = |role: String| {
        let mut command = self_test_command(&test)?;
        command.env(CHILD, role)
            .env_remove("CUTEAFD_SPARK_REPLY_FORMAT")
            .env_remove("CUTEAFD_SPARK_PREFILL_REPLY_FORMAT")
            .env_remove("CUTEAFD_SPARK_DECODE_REPLY_FORMAT")
            .env_remove("CUTEAFD_SPARK_REPLY_TRANSFORM")
            .env_remove("CUTEAFD_ERGO_SPARK_EXL3");
        anyhow::Ok(command)
    };
    match std::env::var(CHILD).ok().as_deref() {
        // Process-global expert geometry and reply formats: every role is its own process.
        None => {
            let started = Instant::now();
            let mut cmd = child("coordinator".into())?;
            let output = run_command_with_timeout("Ergo dry-run coordinator", &mut cmd, COORDINATOR_TIMEOUT)?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            let logs = format!("{stdout}{}", String::from_utf8_lossy(&output.stderr));
            ensure!(output.status.success() && stdout.contains("1 passed"), "Ergo dry-run coordinator failed ({}):\n{logs}", output.status);
            for line in String::from_utf8_lossy(&output.stdout).lines().filter(|line| line.starts_with("Ergo Spark dry-run")) {
                println!("{line}");
            }
            println!("Ergo Spark dry-run, {package:?}, {onboard} onboarded: admitted and bootstrapped in {:.1} s",
                started.elapsed().as_secs_f64());
            return Ok(());
        }
        Some("coordinator") => {
            trace_to_stderr();
            case.set_replies()?;
        }
        Some(spec) => {
            trace_to_stderr();
            let mut parts = spec.split('|');
            let (sandbox, snapshot) = (parts.next().context("sandbox")?, parts.next().context("snapshot")?);
            let (rank, listen) = (parts.next().context("rank")?, parts.next().context("address")?);
            return worker(case, Path::new(sandbox), Path::new(snapshot), rank.parse()?, listen);
        }
    }
    let base = Fixture::build_for_tests()?;
    let sandbox = tempfile::tempdir_in(base.directory())?;
    let log_dir = sandbox.path().join("worker-logs");
    // The sparse snapshot's expert holes are what the workers mount: on tmpfs they read
    // from the zero page, while a disk filesystem fills page cache with every byte
    // (about 425 GiB at 13 onboarded layers, which oomd kills under pressure).
    // When `dry_run_cases` already materialized the immutable snapshot for this
    // `(package, onboard, mean)` group, reuse it read-only instead of cloning and rewriting
    // every `.mul1` marker once per case.
    let (_owned_snapshots, snapshot) = if let Some(shared) = std::env::var_os(SHARED_SNAPSHOT) {
        (None, PathBuf::from(shared))
    } else {
        let shm = Path::new("/dev/shm");
        let snapshots = if shm.is_dir() { tempfile::tempdir_in(shm)? } else { tempfile::tempdir_in(base.directory())? };
        // As the Hub lays it out: the reference refuses weights without a content identity.
        let snapshot = snapshots.path().join("models--test--ergo/snapshots").join("a".repeat(40));
        std::fs::create_dir_all(snapshot.parent().context("snapshots")?)?;
        package.write_snapshot(&snapshot)?;
        if case.mean {
            cuteafd_loader::plan::testing::publish_ergo_reply_ref(&snapshot, &(1 + onboard..64).collect::<Vec<_>>());
        }
        (Some(snapshots), snapshot)
    };
    std::fs::create_dir_all(sandbox.path().join("lib/share"))?;
    std::fs::write(sandbox.path().join("lib/share/PROGRAMS.json"), serde_json::to_vec(&package.programs_manifest()?)?)?;
    let peers = worker_addresses(world)?;
    let mut children = peers.iter().enumerate().map(|(rank, peer)| {
        let mut cmd = child(format!("{}|{}|{rank}|{}", sandbox.path().display(), snapshot.display(), peer))?;
        CapturedChild::spawn_in_dir(format!("worker {rank}"), &mut cmd, &log_dir, &format!("rank-{rank}"))
    }).collect::<Result<Vec<_>>>()?;
    // A probe connection would be a malformed selection to the worker: watch the
    // kernel's listening sockets instead, and stop early if a worker exits. The
    // deadline is only a hang guard: startup under concurrently running gates is slow.
    wait_for_workers_listening(&mut children, &peers, WORKER_LISTEN_TIMEOUT, WORKER_SHUTDOWN_TIMEOUT)?;
    let admitted = (|| -> Result<()> {
        let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(&snapshot,
            cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
        let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&view, cuteafd_loader_ergo::FAMILIES)?;
        let cfg = cuteafd_loader_ergo::families::ergo::ErgoConfig::from_hf(&input.checkpoint().config)?;
        let peer_list = peers.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
        let decode_rows = case.decode_rows.map_or("auto".to_owned(), |rows| rows.to_string());
        let cli = crate::cli::Cli::try_parse_from([
            "cuteafd", "serve-ergo", "--decode-rows", &decode_rows, "--snapshot", snapshot.to_str().context("snapshot")?,
            "--native-lib", "/opt/cuteafd/lib/libcuteafd_native.so",
            "--manifest", "/opt/cuteafd/share/PROGRAMS.json", "--device", "0", "--split-device", "1",
            "--peers", &peer_list, "--pool-tokens", "262144", "--max-context-tokens", "262144",
            "--rtx-expert-layers", "auto", "--embedding-placement", "gpu", "--host-cache-bytes", "0",
            "--prefill-rows", "2752", "--prefill-waves", "3", "--prefill-span-rows", "8256",
            "--gqa-kv-cache", "fp8", "--swa-kv-cache", "fp8", "--decode-graphs", "false",
        ])?;
        let crate::cli::Commands::ServeErgo(args) = cli.command else { anyhow::bail!("serve-ergo argv") };
        let prefill = args.prefill()?;
        let decode = cuteafd_loader_plan::plan::decode_rows::resolve(&cuteafd_loader_ergo::plan::families::ergo::ERGO,
            cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                requested: args.decode_rows.as_option(), concurrency: args.max_sequences as u64,
                decode_lanes: 1, rtx_gpus: args.devices().len(), draft_length: None,
            })?;
        ensure!((prefill.unit_rows, prefill.waves, prefill.span_rows, decode) == (2752, 3, 8256, u32::try_from(case.decode_rows.unwrap_or(64))?),
            "witness shape changed: {prefill:?} decode {decode}");
        let first = cfg.num_dense_blocks;
        let spark = cuteafd_loader_placement::placement::SparkWorkingSet {
            rtx_layers: (first..first + onboard).collect(),
            spark_layers: (first + onboard..cfg.layers).collect(),
            spark_ranks: world,
            prefill_lanes: cuteafd_loader_ergo::placement::families::ergo::LANES,
        };
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::ERGO)
            .map_err(|old| anyhow::anyhow!("geometry already {old:?}"))?;
        // Set in the coordinator only: workers learn the rows from their admission.
        cuteafd_core::set_ergo_expert_input(case.input).map_err(anyhow::Error::msg)?;
        let (policy, _) = super::reply_phases(input.checkpoint(), package.experts(), world)?;
        let prepared = super::admit_spark(&input, &spark, &cfg, prefill, decode as usize, &peers, policy, 0)?;
        // serve-ergo's post-admission half, on the coordinator's own stub instance.
        // The kernel routes to any other 127/8 address from 127.0.0.1.
        cuteafd_transport::fabric::install_loopback_fixture_port(RDMA_DEVICE, std::net::Ipv4Addr::LOCALHOST);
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
    let mut shutdown_error: Option<anyhow::Error> = None;
    for (rank, mut child) in children.drain(..).enumerate() {
        // Read before the kill: a reaped rank has no status left.
        peaks.push(peak_rss(&child.pid.to_string()).map_err(|error| format!("rank {rank}: {error:#}")));
        match child.kill_and_reap(WORKER_SHUTDOWN_TIMEOUT) {
            Ok(output) => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                // As on hardware: ready after admission, then the coordinator's session accepted.
                accepted += usize::from(stderr.contains("native local RoCE expert worker ready")
                    && stderr.contains("expert RoCE endpoint selected from control address"));
                logs.push_str(&format!("--- rank {rank} ({})\n{}{stderr}", output.status,
                    String::from_utf8_lossy(&output.stdout)));
            }
            Err(error) => {
                logs.push_str(&format!("--- rank {rank} (shutdown error: {error:#})\n"));
                if shutdown_error.is_none() {
                    shutdown_error = Some(error);
                }
            }
        }
    }
    if let Some(error) = shutdown_error {
        let base = match admitted {
            Ok(()) => error,
            Err(admit_err) => anyhow::anyhow!("{admit_err:#}; additionally {error:#}"),
        };
        return Err(base).with_context(|| format!(
            "Ergo Spark dry-run ({package:?}) with {onboard} onboarded layers; worker logs:\n{logs}"
        ));
    }
    admitted.and_then(|()| {
        ensure!(accepted == world, "{accepted}/{world} workers logged a ready worker and an accepted session");
        let peaks = peaks.into_iter().map(|peak| peak.map_err(anyhow::Error::msg)).collect::<Result<Vec<_>>>()?;
        println!("Ergo Spark dry-run, {package:?}, {onboard} onboarded: rank peak RSS {peaks:?} bytes");
        ensure!(peaks.iter().all(|&peak| peak <= PEAK_RSS_BYTES), "rank peak RSS {peaks:?} exceeds {PEAK_RSS_BYTES} bytes");
        println!("Ergo Spark dry-run, {package:?}, {onboard} onboarded: {accepted}/{world} worker sessions bootstrapped");
        Ok(())
    }).with_context(|| format!("Ergo Spark dry-run ({package:?}) with {onboard} onboarded layers; worker logs:\n{logs}"))
}

/// Merge gate: TP4 with 61 onboarded layers (two Spark layers), the same code path.
#[test]
fn ergo_mxfp4_spark_workers_admit_serve_ergo_selection_on_cpu() -> Result<()> {
    dry_run(Case::witness(Package::Mxfp4, 61))
}

/// Merge gate: the same TP4 path for the EXL3-K4-MC package (two Spark layers).
#[test]
fn ergo_exl3_k4_mc_spark_workers_admit_serve_ergo_selection_on_cpu() -> Result<()> {
    dry_run(Case::witness(Package::Exl3K4Mc, 61))
}

/// The TP4 EXL3 rank path with `ERGO_EXPERT_INPUT=bf16` (#819).
#[test]
fn ergo_exl3_k4_mc_spark_workers_admit_bf16_requests_on_cpu() -> Result<()> {
    dry_run(Case { input: cuteafd_core::ErgoExpertInput::Bf16, ..Case::witness(Package::Exl3K4Mc, 61) })
}

/// Runs every case in its own process tree: the reply keys and the geometry are process-global.
/// Immutable snapshots are built once per unique `(package, onboard, mean)` key and shared read-only
/// across child processes so multi-case suites do not rewrite 49k `.mul1` markers per case.
pub(super) fn dry_run_cases(cases: &[Case]) -> Result<()> {
    const INDEX: &str = "CUTEAFD_ERGO_DRY_RUN_CASE";
    if let Ok(index) = std::env::var(INDEX) {
        return dry_run(cases[index.parse::<usize>()?]);
    }
    let test = std::thread::current().name().context("test name")?.to_owned();
    let shm = Path::new("/dev/shm");
    let mut shared_snapshots: std::collections::BTreeMap<(Package, usize, bool), (tempfile::TempDir, PathBuf)> =
        std::collections::BTreeMap::new();
    for case in cases {
        let key = (case.package, case.onboard, case.mean);
        if shared_snapshots.contains_key(&key) {
            continue;
        }
        let dir = if shm.is_dir() { tempfile::tempdir_in(shm)? } else { tempfile::tempdir()? };
        let snapshot = dir.path().join("models--test--ergo/snapshots").join("a".repeat(40));
        std::fs::create_dir_all(snapshot.parent().context("snapshots")?)?;
        case.package.write_snapshot(&snapshot)?;
        if case.mean {
            cuteafd_loader::plan::testing::publish_ergo_reply_ref(&snapshot, &(1 + case.onboard..64).collect::<Vec<_>>());
        }
        shared_snapshots.insert(key, (dir, snapshot));
    }
    for (index, case) in cases.iter().enumerate() {
        let key = (case.package, case.onboard, case.mean);
        let (_, snapshot) = &shared_snapshots[&key];
        let mut cmd = self_test_command(&test)?;
        cmd.env(INDEX, index.to_string())
            .env(SHARED_SNAPSHOT, snapshot)
            .env_remove(CHILD);
        let output = run_command_with_timeout(&format!("case {index} ({case:?})"), &mut cmd, COORDINATOR_TIMEOUT)?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        ensure!(output.status.success() && stdout.contains("1 passed"), "{case:?} failed ({}):\n{stdout}{}", output.status,
            String::from_utf8_lossy(&output.stderr));
        println!("{case:?}: admitted");
    }
    Ok(())
}

/// The card's TP6 Spark shape with `onboard` RTX layers.
pub(super) const fn card(onboard: usize, decode_rows: usize, prefill: cuteafd_core::SparkReplyFormat, mean: bool) -> Case {
    Case { package: Package::Exl3K4Mc, world: 6, onboard, decode_rows: Some(decode_rows), prefill: Some(prefill),
        decode: None, mean, input: cuteafd_core::ErgoExpertInput::Fp8 }
}

/// Merge gate: the coordinator's exact workspace receipt covers the reply reference's
/// per-layer owners (RFC #573): each worker's direction table and its pinned read arena.
#[test]
fn ergo_exl3_referenced_replies_match_the_workers_workspace_receipt_on_cpu() -> Result<()> {
    use cuteafd_core::SparkReplyFormat::{I6, I8};
    // The last one omits every reply key: the package's sidecar selects i6 with mean.
    dry_run_cases(&[card(61, 64, I8, true), card(61, 128, I6, true), Case { prefill: None, ..card(61, 64, I6, true) }])
}

/// Full tier: every distinct unreferenced prefill reply format across both decode widths
/// (referenced `I8`/`I6` at 64/128 are covered by `ergo_exl3_referenced_replies_match_the_workers_workspace_receipt_on_cpu`;
/// the exhaustive 2 x 7 Cartesian matrix lives in `dry_run_dev_tests.rs`).
#[test]
fn ergo_exl3_every_reply_mode_matches_the_workers_workspace_receipt_on_cpu() -> Result<()> {
    use cuteafd_core::SparkReplyFormat::{Bf16, Fp8, I6, I8, Nvfp4};
    dry_run_cases(&[
        card(61, 64, Bf16, false),
        card(61, 64, Fp8, false),
        card(61, 64, Nvfp4, false),
        card(61, 128, I8, false),
        card(61, 128, I6, false),
    ])
}

/// Full tier: the card's own 63 Spark layers with the reference, the launch #573's first
/// hardware startup refused (252 MiB short in both receipt fields).
#[test]
fn ergo_exl3_card_with_referenced_replies_admits_on_cpu() -> Result<()> {
    dry_run_cases(&[card(0, 64, cuteafd_core::SparkReplyFormat::I8, true)])
}

/// Full tier (scripts/dev/cpu-gate FULL_TESTS): the r4-r6 witness split, TP4 with 13
/// onboarded layers (50 Spark layers, ~107 GiB of sparse checkpoint reads per rank).
#[test]
fn ergo_mxfp4_spark_workers_admit_the_witness_selection_on_cpu() -> Result<()> {
    dry_run(Case::witness(Package::Mxfp4, 13))
}

/// One reply selection row (RFC #573 §1a): its formats, transform, whether the package
/// declares a `reply_ref` sidecar, and the refusal both startup halves must raise.
struct ReplyRow {
    package: Package,
    prefill: Option<cuteafd_core::SparkReplyFormat>,
    decode: Option<cuteafd_core::SparkReplyFormat>,
    transform: Option<cuteafd_core::spark_reply::SparkReplyTransform>,
    sidecar: bool,
    /// `ERGO_SPARK_EXL3=grouped`.
    grouped: bool,
    refusal: Option<cuteafd_core::spark_reply::ReplyTransformRefusal>,
}

/// Every resolver row at startup, each in its own process because the selection is
/// process-global as `main` sets it: serve-ergo's resolution from its checkpoint, and the
/// real `expertd` startup, which resolves the same keys against its own view before it
/// loads its native library.
#[test]
fn ergo_reply_selection_refusals_are_fatal_at_coordinator_and_worker_startup() -> Result<()> {
    use cuteafd_core::{SparkReplyFormat::*, spark_reply::{ReplyTransformRefusal as R, SparkReplyTransform as T}};
    const ROW: &str = "CUTEAFD_ERGO_REPLY_ROW";
    const SNAPSHOT: &str = "CUTEAFD_ERGO_REPLY_SNAPSHOT";
    let rows = [
        // The resolvable transform: EXL3 i8 or i6 prefill with the sidecar.
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(I8), decode: Some(I8), transform: Some(T::Mean), sidecar: true, grouped: false, refusal: None },
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(I6), decode: None, transform: Some(T::Mean), sidecar: true, grouped: false, refusal: None },
        // Plain i6 on EXL3 needs no transform.
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(I6), decode: Some(I6), transform: Some(T::Off), sidecar: false, grouped: false, refusal: None },
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(I8), decode: None, transform: Some(T::Mean), sidecar: false, grouped: false, refusal: Some(R::NoSidecar) },
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(Bf16), decode: None, transform: Some(T::Mean), sidecar: true, grouped: false, refusal: Some(R::PhaseFormat) },
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(Fp8), decode: None, transform: Some(T::Mean), sidecar: true, grouped: false, refusal: Some(R::PhaseFormat) },
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(Nvfp4), decode: None, transform: Some(T::Mean), sidecar: true, grouped: false, refusal: Some(R::PhaseFormat) },
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(I8), decode: None, transform: Some(T::Svd), sidecar: true, grouped: false, refusal: Some(R::KernelsNotBound) },
        ReplyRow { package: Package::Mxfp4, prefill: None, decode: None, transform: Some(T::Mean), sidecar: false, grouped: false, refusal: Some(R::ExpertsUnsupported) },
        ReplyRow { package: Package::Mxfp4, prefill: Some(I6), decode: None, transform: Some(T::Off), sidecar: false, grouped: false, refusal: Some(R::I6ExpertsUnsupported) },
        ReplyRow { package: Package::Mxfp4, prefill: None, decode: Some(I6), transform: Some(T::Off), sidecar: false, grouped: false, refusal: Some(R::I6ExpertsUnsupported) },
        // Both phases can select i6. Only prefill can carry the mean reference.
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(I6), decode: Some(I6), transform: Some(T::Mean), sidecar: true, grouped: true, refusal: None },
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(I6), decode: None, transform: Some(T::Mean), sidecar: false, grouped: true, refusal: Some(R::NoSidecar) },
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(I8), decode: None, transform: Some(T::Mean), sidecar: true, grouped: true, refusal: Some(R::GroupedReplies) },
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(I6), decode: Some(I6), transform: Some(T::Off), sidecar: false, grouped: true, refusal: None },
        // An omitted transform: mean on i6 prefill, the default with the sidecar.
        ReplyRow { package: Package::Exl3K4Mc, prefill: None, decode: None, transform: None, sidecar: true, grouped: true, refusal: None },
        ReplyRow { package: Package::Exl3K4Mc, prefill: None, decode: None, transform: None, sidecar: false, grouped: true, refusal: None },
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(I8), decode: None, transform: None, sidecar: true, grouped: false, refusal: None },
        ReplyRow { package: Package::Exl3K4Mc, prefill: Some(I6), decode: None, transform: None, sidecar: false, grouped: false, refusal: None },
    ];
    let Ok(index) = std::env::var(ROW) else {
        let test = std::thread::current().name().context("test name")?.to_owned();
        // Write the 3 immutable snapshot variants once in /dev/shm and run the lightweight
        // resolver children concurrently (4 workers) instead of rebuilding 19 snapshots serially.
        let shm = Path::new("/dev/shm");
        let shared = if shm.is_dir() { tempfile::tempdir_in(shm)? } else { tempfile::tempdir()? };
        let exl3_plain = shared.path().join("exl3-plain/models--test--ergo/snapshots/rev");
        Package::Exl3K4Mc.write_snapshot(&exl3_plain)?;
        let exl3_sidecar = shared.path().join("exl3-sidecar/models--test--ergo/snapshots/rev");
        Package::Exl3K4Mc.write_snapshot(&exl3_sidecar)?;
        cuteafd_loader::plan::testing::add_ergo_reply_ref(&exl3_sidecar);
        let mxfp4 = shared.path().join("mxfp4/models--test--ergo/snapshots/rev");
        Package::Mxfp4.write_snapshot(&mxfp4)?;
        let snapshot_for = |row: &ReplyRow| match (row.package, row.sidecar) {
            (Package::Exl3K4Mc, true) => &exl3_sidecar,
            (Package::Exl3K4Mc, false) => &exl3_plain,
            (Package::Mxfp4, _) => &mxfp4,
        };
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let errors = std::sync::Mutex::new(Vec::<String>::new());
        let workers = 4.min(rows.len());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let index = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if index >= rows.len() { break; }
                    let snap = snapshot_for(&rows[index]);
                    let res = (|| -> Result<()> {
                        let mut cmd = self_test_command(&test)?;
                        cmd.env(ROW, index.to_string())
                            .env(SNAPSHOT, snap)
                            .env_remove(CHILD)
                            .env_remove("CUTEAFD_SPARK_REPLY_FORMAT")
                            .env_remove("CUTEAFD_SPARK_PREFILL_REPLY_FORMAT")
                            .env_remove("CUTEAFD_SPARK_DECODE_REPLY_FORMAT")
                            .env_remove("CUTEAFD_SPARK_REPLY_TRANSFORM")
                            .env_remove("CUTEAFD_ERGO_SPARK_EXL3");
                        let output = run_command_with_timeout(&format!("reply row {index}"), &mut cmd, CHILD_CASE_TIMEOUT)?;
                        ensure!(output.status.success(), "reply row {index} failed ({}):\n{}{}", output.status,
                            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
                        Ok(())
                    })();
                    if let Err(err) = res {
                        errors.lock().unwrap().push(format!("{err:#}"));
                    }
                });
            }
        });
        let errors = errors.into_inner().unwrap();
        ensure!(errors.is_empty(), "{}", errors.join("\n"));
        return Ok(());
    };
    let row = &rows[index.parse::<usize>()?];
    trace_to_stderr();
    cuteafd_core::spark_reply::set_requested(cuteafd_core::spark_reply::SparkReplyFormats {
        prefill: row.prefill, decode: row.decode }).map_err(anyhow::Error::msg)?;
    cuteafd_core::spark_reply::set_requested_transform(row.transform).map_err(anyhow::Error::msg)?;
    cuteafd_core::set_ergo_spark_exl3_mode(if row.grouped { cuteafd_core::ErgoSparkExl3Mode::Grouped }
        else { cuteafd_core::ErgoSparkExl3Mode::Rank }).map_err(anyhow::Error::msg)?;
    let _local_snapshots;
    let snapshot = if let Ok(path) = std::env::var(SNAPSHOT) {
        std::path::PathBuf::from(path)
    } else {
        let shm = Path::new("/dev/shm");
        _local_snapshots = if shm.is_dir() { tempfile::tempdir_in(shm)? } else { tempfile::tempdir()? };
        let snapshot = _local_snapshots.path().join("models--test--ergo/snapshots/rev");
        row.package.write_snapshot(&snapshot)?;
        if row.sidecar {
            cuteafd_loader::plan::testing::add_ergo_reply_ref(&snapshot);
        }
        snapshot
    };
    let refused = |result: Result<()>, role: &str| -> Result<()> {
        match (row.refusal, result) {
            (Some(refusal), Err(error)) => ensure!(format!("{error:#}").contains(&refusal.to_string()),
                "{role}: expected {refusal:?}, got {error:#}"),
            (Some(refusal), Ok(())) => anyhow::bail!("{role}: expected {refusal:?}, but it started"),
            (None, result) => result.with_context(|| format!("{role}: the resolvable row refused"))?,
        }
        Ok(())
    };
    // Grouped serves TP6 only.
    let world = if row.grouped { 6 } else { 4 };
    // serve-ergo's coordinator half.
    let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(&snapshot,
        cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
    ensure!(view.reply_ref().is_some() == row.sidecar, "sidecar entry not exposed on the view");
    let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&view, cuteafd_loader_ergo::FAMILIES)?;
    let phases = super::reply_phases(input.checkpoint(), row.package.experts(), world).map(|(served, _)| served);
    if let Ok(phases) = &phases {
        let mean = row.transform.map_or(row.prefill != Some(I8) && row.sidecar, |transform| transform == T::Mean);
        ensure!(phases.reference() == mean && !phases.decode.reference,
            "row {index}: resolved {phases:?}");
    }
    refused(phases.map(drop), "serve-ergo")?;
    // The Spark worker's own startup, up to the native library its resolution precedes.
    if row.refusal.is_some() {
        let cli = crate::cli::Cli::try_parse_from([
            "cuteafd", "expertd", "--spark-carveout", "off", "--snapshot", snapshot.to_str().context("snapshot")?,
            "--native-lib", "/nonexistent/libcuteafd_native.so", "--rank", "0", "--world", &world.to_string(),
            "--device-budget-bytes", &BUDGET.to_string(), "--listen", "127.0.0.1:0",
        ])?;
        let crate::cli::Commands::Expertd(args) = cli.command else { anyhow::bail!("expertd argv") };
        cuteafd_ffi::attic::set_enabled(false);
        cuteafd_loader_placement::serving_capacity::spark_memory::set_carveout_enabled(false);
        let result = tokio::runtime::Runtime::new()?.block_on(crate::shared::experts::service::run(args));
        refused(result, "expertd")?;
    }
    Ok(())
}

/// Merge gate: one unit of every reply format and transform, in every row kind and from both
/// request formats (#819), through the
/// real wire code of both sides: the coordinator's request builder and validation, the
/// worker's parse, the production `SparkWorker` over loaded weights, and the coordinator's
/// reply receiver. The startup dry-runs dispatch no wave, so a flag or a size that only one
/// side knows showed up on hardware first (#573, job #14606). Launches compute nothing.
#[test]
fn every_ergo_reply_wire_round_trips_through_the_real_worker_on_cpu() -> Result<()> {
    if std::env::var_os(CHILD).is_none() {
        // The expert geometry is process-global.
        let test = std::thread::current().name().context("test name")?.to_owned();
        let mut cmd = self_test_command(&test)?;
        cmd.env(CHILD, "wire");
        let output = run_command_with_timeout("reply wire round-trip", &mut cmd, CHILD_CASE_TIMEOUT)?;
        let text = format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        ensure!(output.status.success() && text.contains("1 passed"), "{text}");
        return Ok(());
    }
    use crate::families::ergo::{exchange::{request, Origin}, operators::Reply};
    use crate::shared::{experts::exl3::{ergo::SparkWorker, reply_ref::DirectionTable, Exl3Weights},
        experts::layer::ExpertLayer, memory::{DeviceAllocation, Tag}};
    use cuteafd_core::{ExecutionOwner, OwnerExtent, SparkReplyFormat::{self, *},
        spark_reply::{SparkReplyFormats, SparkReplyTransform::{self, *}}};
    use cuteafd_ffi::ergo::{HIDDEN, TOPK};
    use cuteafd_loader_ergo::families::ergo::replies::{ErgoPartialPolicy, ReplyInputs};
    use cuteafd_transport::{EXPERT_PROTOCOL_V2_FLAG_PARTIAL_REFERENCE as REFERENCE,
        EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN as PREFIX, ExpertProtocolV2ResponseRef, ExpertProtocolV2RouteEntry,
        ExpertV2SourceKind::{self, Decode, MtpVerify, Prefill}, expert::{BackboneRequest, V41Tp4ChunkReceiver}};
    use cuteafd_core::ErgoExpertInput::{Bf16 as Bf16Rows, Fp8 as Fp8Rows};
    const ROWS: usize = 5;
    const WORLD: usize = 6;
    const LAYER: usize = 63;
    // The backend with every writer; TP6 serves from grouped unless it is pinned.
    cuteafd_core::set_ergo_spark_exl3_mode(cuteafd_core::ErgoSparkExl3Mode::Rank).map_err(anyhow::Error::msg)?;
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::ERGO)
        .map_err(|old| anyhow::anyhow!("geometry already {old:?}"))?;
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.extent_only(&library)?;
    fixture.configure_memory(&library, 0, BUDGET)?;
    fixture.configure_device_identity(&library, 48, 12, 1, "fixture")?;
    fixture.configure_device_flags(&library, 0)?;
    let manifest = exl3_programs_manifest()?;
    let entries = manifest["programs"].as_array().context("programs")?.clone();
    fixture.register_programs(&library, &entries)?;
    fixture.accept_program_launches(&library)?;
    fill_down_outputs(&fixture, &library, &entries)?;
    let programs = library.programs()?.with_manifest_value(manifest)?;
    let shm = Path::new("/dev/shm");
    let snapshots = if shm.is_dir() { tempfile::tempdir_in(shm)? } else { tempfile::tempdir()? };
    let snapshot = snapshots.path().join("models--test--ergo/snapshots").join("a".repeat(40));
    std::fs::create_dir_all(snapshot.parent().context("snapshots")?)?;
    Package::Exl3K4Mc.write_snapshot(&snapshot)?;
    cuteafd_loader::plan::testing::publish_ergo_reply_ref(&snapshot, &[LAYER]);
    let catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
    let weights = [Exl3Weights::load(&library, &catalog, ExpertLayer::BackboneExl3Tp { layer: LAYER, rank: 0, world: WORLD },
        BUDGET)?];
    let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(&snapshot,
        cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
    let sidecar = cuteafd_loader_ergo::families::ergo::reply_ref::Sidecar::open_view(&view)?.context("sidecar")?;
    let mut host = vec![0u8; DirectionTable::LAYER_BYTES];
    let table = crate::shared::experts::exl3::reply_ref::derive(&programs, &library, &weights, &sidecar, WORLD, &mut host)?;
    // Review #3020 I4: the derivation's three device buffers and its upload window are freed before
    // `q` is allocated, and the window of `q`'s own upload right after it.
    // S T: stream, d: device free, F: window free, D: `q`, A: window (copies are not logged here).
    let events = fixture.events()?;
    ensure!(events.ends_with("STdddFDAF"), "reply-ref derivation released its memory out of order: {events}");
    let directions = table.layer(0)?.ptr as usize;
    let executors: Vec<u64> = (11..11 + WORLD as u64).collect();

    let cases: [(SparkReplyFormat, SparkReplyTransform); 7] =
        [(Bf16, Off), (Nvfp4, Off), (Fp8, Off), (I8, Off), (I6, Off), (I8, Mean), (I6, Mean)];
    let mut units = 0;
    for (format, transform) in cases {
        let phases = ErgoPartialPolicy::resolve(ReplyInputs {
            formats: SparkReplyFormats { prefill: Some(format), decode: Some(format) }, transform: Some(transform),
            experts: Package::Exl3K4Mc.experts(), sidecar: cuteafd_loader_ergo::families::ergo::replies::SidecarState::Ready, spark_exl3: cuteafd_core::ErgoSparkExl3Mode::Rank,
        })?;
        for (input_rows, kind) in [Fp8Rows, Bf16Rows].into_iter()
            .flat_map(|input| [Prefill, Decode, MtpVerify].map(|kind| (input, kind))) {
            let case = format!("{format} {transform} {kind:?} from {} requests", input_rows.label());
            let prefill = matches!(kind, ExpertV2SourceKind::Prefill);
            let extent = OwnerExtent {
                owner: if prefill { ExecutionOwner::Prefill } else { ExecutionOwner::Decode(0) },
                capacity: 64, compiled: 4096, staging_rows: 64, buffered_units: 1,
            };
            let mut worker = SparkWorker::new(&programs, &library, &weights, phases, Some(&table), WORLD, extent,
                input_rows, BUDGET)
                .with_context(|| case.clone())?;
            let reply = Reply::spark(phases, prefill);
            let referenced = prefill && matches!(transform, Mean);
            ensure!(reply.reference() == referenced, "{case}: resolved phase");

            // Coordinator: what `Exchange::send` builds, and the check every dispatch makes of it.
            let origins: Vec<Origin> = (0..ROWS).map(|i| Origin { request: 11, position: 700 + i as u64 }).collect();
            let routes = (0..ROWS * TOPK).map(|i| ExpertProtocolV2RouteEntry { row_index: (i / TOPK) as u32,
                expert_id: (i % TOPK * 31) as u32, gate_weight: 0.125 }).collect();
            let hidden_bytes = ROWS * input_rows.ingress().request_row_bytes(HIDDEN);
            let sent = request(1, 17, LAYER, kind, input_rows, &origins, reply, routes, vec![0u8; hidden_bytes].into())?;
            BackboneRequest::validate_owned(&sent, ROWS as u32).with_context(|| format!("{case}: coordinator dispatch"))?;
            let frame = sent.encode()?;

            // Worker: the same frame, parsed and executed into a mapped reply slot.
            let parsed = BackboneRequest::parse(&frame, ROWS as u32).with_context(|| format!("{case}: worker parse"))?;
            let payload_bytes = reply.payload_bytes(ROWS)?;
            let input = DeviceAllocation::new(&library, hidden_bytes, Tag::workspace("ergo/test-input"))?;
            let slot = DeviceAllocation::new(&library, PREFIX + payload_bytes, Tag::workspace("ergo/test-reply"))?;
            fixture.record_program_launches(&library)?;
            // SAFETY: input and slot outlive the stream wait below.
            let response = unsafe { worker.execute_mapped_request(&parsed, executors[0], slot.buffer, Some(input.buffer)) }
                .with_context(|| format!("{case}: worker execution"))?
                .with_context(|| format!("{case}: the worker declined an exactly sized reply slot"))?;
            worker.synchronize()?;
            ensure!(worker.complete()?.is_some(), "{case}: unit not completed");
            ensure!(response.header.output_payload_bytes as usize == payload_bytes
                && response.partial_output_payload.bytes == payload_bytes,
                "{case}: the worker replies {} bytes, the coordinator lands {payload_bytes}", response.header.output_payload_bytes);
            let writer = format!("ergo_exl3_partial_{}{}", reply.native_format()?.label(), if referenced { "_ref" } else { "" });
            let launches = fixture.program_launches(&library)?;
            let written = launches.last().with_context(|| format!("{case}: nothing launched"))?;
            ensure!(entries[written.index as usize]["name"] == writer.as_str(), "{case}: wrote with {}",
                entries[written.index as usize]["name"]);
            ensure!(written.ptrs.last() == Some(&(slot.buffer.ptr as usize + PREFIX))
                && written.ptrs.contains(&directions) == referenced, "{case}: reply writer operands");

            // Coordinator: every rank's reply through the real receiver.
            let payload = vec![0x5au8; payload_bytes];
            let reply_frame = |executor: u64, flags: u32, payload: &[u8]| {
                let mut header = response.header.clone();
                (header.executor_id, header.flags, header.output_payload_bytes) = (executor, flags, payload.len() as u64);
                ExpertProtocolV2ResponseRef { header, row_indices: None, partial_output_payload: payload }.to_owned()?.encode()
            };
            let flags = response.header.flags;
            let receiver = || V41Tp4ChunkReceiver::new_ranks(&parsed, &executors, frame.len().max(PREFIX + payload_bytes));
            let mut landed = receiver()?;
            for (rank, &executor) in executors.iter().enumerate() {
                landed.push(&reply_frame(executor, flags, &payload)?, |actual, first, bytes| {
                    ensure!((actual, first, bytes.len()) == (rank, 0, payload_bytes), "{case}: landed plane");
                    Ok(())
                }).with_context(|| format!("{case}: coordinator receive of rank {rank}"))?;
            }
            ensure!(landed.complete(), "{case}: wave incomplete");
            // A reply that differs in the reference bit or in its extent is refused.
            let wrong_bit = reply_frame(executors[0], flags ^ REFERENCE, &payload)?;
            ensure!(receiver()?.push(&wrong_bit, |_, _, _| Ok(())).is_err(), "{case}: accepted the other reference bit");
            let short = reply_frame(executors[0], flags, &payload[..payload_bytes - 16])?;
            ensure!(receiver()?.push(&short, |_, _, _| Ok(())).is_err(), "{case}: accepted a short reply");
            units += 1;
        }
    }
    ensure!(units == 42, "{units} units ran");
    Ok(())
}

/// Regression (#889): worker stdout/stderr exceeding both 64 KiB default Linux
/// pipes and 8 KiB shrunk pipes must not deadlock while the parent waits
/// before reading the workers' output.
#[test]
fn ergo_worker_large_output_does_not_deadlock_before_parent_reads() -> Result<()> {
    const LARGE_KIND: &str = "large-output-worker";
    const EXIT_KIND: &str = "large-output-exit";
    const MIN_STREAM_BYTES: usize = 300 * 1024;
    if let Ok(spec) = std::env::var(CHILD) {
        use std::io::Write;
        let write_burst = |stream: &mut dyn Write, tag: &str| -> Result<()> {
            writeln!(stream, "{tag}_BEGIN")?;
            let line = format!("{tag}_LINE_{}\n", "x".repeat(64));
            let mut written = tag.len() + 7;
            while written < MIN_STREAM_BYTES {
                stream.write_all(line.as_bytes())?;
                written += line.len();
            }
            writeln!(stream, "{tag}_END")?;
            stream.flush()?;
            Ok(())
        };
        if let Some(address) = spec.strip_prefix(&format!("{LARGE_KIND}|")) {
            write_burst(&mut std::io::stdout().lock(), "LARGE_STDOUT")?;
            write_burst(&mut std::io::stderr().lock(), "LARGE_STDERR")?;
            let _listener = std::net::TcpListener::bind(address)?;
            std::thread::sleep(Duration::from_secs(60));
            return Ok(());
        }
        if spec == EXIT_KIND {
            write_burst(&mut std::io::stdout().lock(), "EXIT_STDOUT")?;
            write_burst(&mut std::io::stderr().lock(), "EXIT_STDERR")?;
            return Ok(());
        }
    }

    let test = std::thread::current().name().context("test name")?.to_owned();
    let dir = tempfile::tempdir()?;

    // 1. Live worker emits > 256 KiB on both stdout and stderr before listening;
    // parent waits for listening and pauses before collecting/reading logs.
    let peers = worker_addresses(1)?;
    let mut cmd = self_test_command(&test)?;
    cmd.env(CHILD, format!("{LARGE_KIND}|{}", peers[0]));
    let mut workers = vec![CapturedChild::spawn_in_dir("worker 0", &mut cmd, dir.path(), "rank-0")?];
    wait_for_workers_listening(&mut workers, &peers, Duration::from_secs(15), Duration::from_secs(5))?;
    std::thread::sleep(Duration::from_millis(100));
    let output = workers[0].kill_and_reap(Duration::from_secs(5))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    ensure!(output.stdout.len() > 256 * 1024, "expected >256 KiB stdout, got {}", output.stdout.len());
    ensure!(output.stderr.len() > 256 * 1024, "expected >256 KiB stderr, got {}", output.stderr.len());
    ensure!(stdout.contains("LARGE_STDOUT_BEGIN") && stdout.contains("LARGE_STDOUT_END"), "missing stdout markers");
    ensure!(stderr.contains("LARGE_STDERR_BEGIN") && stderr.contains("LARGE_STDERR_END"), "missing stderr markers");

    // 2. Normal-exiting child emits > 256 KiB on both stdout and stderr while
    // parent pauses before collecting output via `wait_with_timeout`.
    let mut exit_cmd = self_test_command(&test)?;
    exit_cmd.env(CHILD, EXIT_KIND);
    let mut exit_child = CapturedChild::spawn_in_dir("worker exit", &mut exit_cmd, dir.path(), "exit")?;
    std::thread::sleep(Duration::from_millis(100));
    let exit_out = exit_child.wait_with_timeout(Duration::from_secs(15))?;
    ensure!(exit_out.status.success(), "exiting child failed: {}", exit_out.status);
    let exit_stdout = String::from_utf8_lossy(&exit_out.stdout);
    let exit_stderr = String::from_utf8_lossy(&exit_out.stderr);
    ensure!(exit_out.stdout.len() > 256 * 1024, "expected >256 KiB exit stdout, got {}", exit_out.stdout.len());
    ensure!(exit_out.stderr.len() > 256 * 1024, "expected >256 KiB exit stderr, got {}", exit_out.stderr.len());
    ensure!(exit_stdout.contains("EXIT_STDOUT_BEGIN") && exit_stdout.contains("EXIT_STDOUT_END"), "missing exit stdout markers");
    ensure!(exit_stderr.contains("EXIT_STDERR_BEGIN") && exit_stderr.contains("EXIT_STDERR_END"), "missing exit stderr markers");
    Ok(())
}

/// Bounded wait must fail promptly when a worker stalls, name the stuck worker,
/// and include tailed stdout/stderr diagnostics.
#[test]
fn ergo_worker_timeout_names_stuck_worker_and_tails_output() -> Result<()> {
    const LISTEN_KIND: &str = "timeout-listen";
    const STUCK_KIND: &str = "timeout-stuck";
    if let Ok(spec) = std::env::var(CHILD) {
        use std::io::Write;
        if let Some(address) = spec.strip_prefix(&format!("{LISTEN_KIND}|")) {
            let _listener = std::net::TcpListener::bind(address)?;
            std::thread::sleep(Duration::from_secs(60));
            return Ok(());
        }
        if spec == STUCK_KIND {
            let mut out = std::io::stdout().lock();
            let mut err = std::io::stderr().lock();
            for i in 0..120 {
                writeln!(out, "STUCK_STDOUT_LINE_{i:03}")?;
                writeln!(err, "STUCK_STDERR_LINE_{i:03}")?;
            }
            writeln!(out, "STUCK_STDOUT_TAIL")?;
            writeln!(err, "STUCK_STDERR_TAIL")?;
            out.flush()?;
            err.flush()?;
            std::thread::sleep(Duration::from_secs(60));
            return Ok(());
        }
    }

    let wait_for_stuck_markers = |child: &mut CapturedChild| -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            ensure!(child.try_wait()?.is_none(), "{} exited prematurely", child.label);
            let (out, err) = child.read_logs();
            if String::from_utf8_lossy(&out).contains("STUCK_STDOUT_TAIL")
                && String::from_utf8_lossy(&err).contains("STUCK_STDERR_TAIL")
            {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        anyhow::bail!("{} did not flush markers within 10 s", child.label);
    };

    let test = std::thread::current().name().context("test name")?.to_owned();
    let dir = tempfile::tempdir()?;
    let peers = worker_addresses(2)?;

    let mut ready_cmd = self_test_command(&test)?;
    ready_cmd.env(CHILD, format!("{LISTEN_KIND}|{}", peers[0]));
    let mut stuck_cmd = self_test_command(&test)?;
    stuck_cmd.env(CHILD, STUCK_KIND);

    let mut workers = vec![
        CapturedChild::spawn_in_dir("worker 0", &mut ready_cmd, dir.path(), "rank-0")?,
        CapturedChild::spawn_in_dir("worker 1", &mut stuck_cmd, dir.path(), "rank-1")?,
    ];
    let ready_deadline = Instant::now() + Duration::from_secs(10);
    while !listening(peers[0]) && Instant::now() < ready_deadline {
        ensure!(workers[0].try_wait()?.is_none(), "worker 0 exited prematurely");
        std::thread::sleep(Duration::from_millis(20));
    }
    ensure!(listening(peers[0]), "test fixture worker 0 did not listen");
    wait_for_stuck_markers(&mut workers[1])?;

    let started = Instant::now();
    let err = wait_for_workers_listening(
        &mut workers,
        &peers,
        Duration::from_millis(250),
        Duration::from_secs(5),
    )
    .err()
    .context("stuck worker must trigger bounded listen timeout")?;
    let elapsed = started.elapsed();
    ensure!(elapsed < Duration::from_secs(5), "listen timeout took too long: {elapsed:?}");
    let msg = format!("{err:#}");
    ensure!(msg.contains("worker 1"), "expected stuck worker 1 in diagnostic: {msg}");
    ensure!(!msg.contains("worker 0 (pid"), "listening worker 0 should not be listed as stuck: {msg}");
    ensure!(msg.contains("STUCK_STDOUT_TAIL"), "expected tailed stdout in diagnostic: {msg}");
    ensure!(msg.contains("STUCK_STDERR_TAIL"), "expected tailed stderr in diagnostic: {msg}");
    ensure!(!msg.contains("STUCK_STDOUT_LINE_000"), "expected early stdout lines to be trimmed in tail: {msg}");

    let mut solo_cmd = self_test_command(&test)?;
    solo_cmd.env(CHILD, STUCK_KIND);
    let mut solo = CapturedChild::spawn_in_dir("stuck-solo-worker", &mut solo_cmd, dir.path(), "solo")?;
    wait_for_stuck_markers(&mut solo)?;
    let solo_err = solo
        .wait_with_timeout(Duration::from_millis(200))
        .err()
        .context("hung child must fail wait_with_timeout")?;
    let solo_msg = format!("{solo_err:#}");
    ensure!(solo_msg.contains("stuck-solo-worker"), "expected worker label in diagnostic: {solo_msg}");
    ensure!(solo_msg.contains("timed out"), "expected timeout reason in diagnostic: {solo_msg}");
    ensure!(solo_msg.contains("STUCK_STDOUT_TAIL"), "expected tailed stdout in solo diagnostic: {solo_msg}");
    ensure!(solo_msg.contains("STUCK_STDERR_TAIL"), "expected tailed stderr in solo diagnostic: {solo_msg}");
    Ok(())
}
