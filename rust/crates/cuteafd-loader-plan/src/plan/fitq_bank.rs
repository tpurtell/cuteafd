//! The installed FITQ 2.0 routed-expert package of a build: where it lies, whether every rank layout holds the
//! programs a launch binds, and what those programs allocate. Families name the geometry, the partition and the
//! checkpoint's program choice; the package format is the same for all of them.
use anyhow::{bail, ensure, Context, Result};
use super::layout::spark_slots::exl3_singleton_owner_bytes;
use cuteafd_core::{
    expert_geometry::SparkWorkspaceBytes, Exl3RowPolicy, ExpertGeometry, OwnerBytes, SparkExecutions,
};
use cuteafd_loader_io::formats::{exl3_storage::Exl3Codebook, fitq2::slots::SlotKernel};
use cuteafd_loader_placement::{
    formats::fitq2::{ExpertTileOrder, Fitq2RoutedPrograms},
    plan::{
        fitq_decode::{self, RoutedPrograms},
        fitq_prefill::{Policy, Request, ROUTED_DECODE_ROWS},
        fitq_programs::Int8Programs,
    },
    serving_capacity::Exl3Epilogue,
};
use serde_json::Value;
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

/// SM count every SM121 export records.
const SPARK_SMS: u64 = 48;

/// Resolve the installed EXL3 routed package directory (`exl3/<pkg>` or `../lib/exl3/<pkg>`)
/// beside `PROGRAMS.json`.
pub fn package_root_beside(manifest_path: &Path, pkg: &str) -> Result<PathBuf> {
    let parent = manifest_path
        .parent()
        .context("PROGRAMS.json path has no parent directory")?;
    let beside = parent.join("exl3").join(pkg);
    if beside.is_dir() {
        return Ok(beside);
    }
    let sibling_lib = parent.join("../lib/exl3").join(pkg);
    if sibling_lib.is_dir() {
        return Ok(sibling_lib);
    }
    Ok(beside)
}

/// True iff `pkg_root` contains at least one SM121 Spark rank layout directory
/// for `spark_world` (`tp<spark_world>-rank<rank>`).
///
/// Separated SM120 coordinator builds only package local coordinator layouts
/// (`rtx-tp1`, `rtx-tp2`), and may carry leftover Spark layouts from another world
/// (e.g. `tp2-rank*` while deploying 4 Sparks). Scoping to `tp{spark_world}-rank*`
/// prevents unrelated leftover worlds from blocking remote worker validation while
/// keeping strict fail-closed per-rank verification whenever ANY layout for
/// `spark_world` is present.
///
/// Propagates `read_dir` and entry/metadata I/O errors so a searchable-but-non-listable
/// directory cannot silently downgrade to census-only remote admission.
pub fn pkg_root_has_spark_layouts(pkg_root: &Path, spark_world: usize) -> Result<bool> {
    if spark_world == 0 {
        return Ok(false);
    }
    let prefix = format!("tp{spark_world}-rank");
    let entries = fs::read_dir(pkg_root).with_context(|| {
        format!(
            "failed to scan FITQ 2.0 routed package directory {}",
            pkg_root.display()
        )
    })?;
    for entry in entries {
        let entry = entry.with_context(|| {
            format!(
                "failed to read entry in FITQ 2.0 routed package directory {}",
                pkg_root.display()
            )
        })?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(rank) = name.strip_prefix(&prefix) else {
            continue;
        };
        if !rank.is_empty() && rank.bytes().all(|b| b.is_ascii_digit()) {
            let meta = fs::metadata(entry.path()).with_context(|| {
                format!(
                    "failed to stat FITQ 2.0 Spark layout candidate {}",
                    entry.path().display()
                )
            })?;
            if meta.is_dir() {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Whether the layouts of `dirs` hold the INT8 programs of these capacities. A build with only some of them is
/// broken: it is refused, so that it does not prefill in 16 bits unnoticed.
pub fn bank_ships_a8(prefill: Request, dirs: impl Iterator<Item = PathBuf>, capacities: &[u32]) -> Result<bool> {
    if prefill.routed() == Request::Exact { return Ok(false); }
    let mut programs = Int8Programs::default();
    for dir in dirs {
        for c in capacities.iter().filter(|&&c| c > ROUTED_DECODE_ROWS) {
            let path = dir.join(format!("m{c}-a8/v41_exl3.json"));
            if path.try_exists().with_context(|| path.display().to_string())? {
                programs.found();
            } else {
                programs.missing(path.display().to_string());
            }
        }
    }
    programs.prefill()
}

/// The INT8 decode programs of these capacities ([`fitq_decode::ROUTED_CAPACITIES`]) in one layout.
pub fn bank_a8_decode(layout_root: &Path, capacities: &[u32]) -> Result<Int8Programs> {
    let mut programs = Int8Programs::default();
    let mut missing = Vec::new();
    for capacity in capacities {
        let path = layout_root.join(format!("m{capacity}-a8-decode/v41_exl3.json"));
        if path.try_exists().with_context(|| path.display().to_string())? {
            programs.found();
        } else {
            missing.push(path.display().to_string());
        }
    }
    if !missing.is_empty() { programs.missing(format!("no INT8 decode program for the experts: {}", missing.join(", "))); }
    Ok(programs)
}

/// The manifests an executor of `capacities` binds from one installed rank layout.
pub fn load_installed_manifests(
    layout_root: &Path,
    capacities: &[u32],
    programs: impl Into<RoutedPrograms>,
) -> Result<Vec<Value>> {
    let programs = programs.into();
    capacities
        .iter()
        .map(|&cap| {
            let path = layout_root.join(programs.export(cap)).join("v41_exl3.json");
            let raw = fs::read(&path)
                .with_context(|| format!("missing installed EXL3 manifest {}", path.display()))?;
            let manifest = serde_json::from_slice(&raw)
                .with_context(|| format!("parse installed EXL3 manifest {}", path.display()))?;
            if programs.a8_decode(cap) {
                programs.check_export(cap, &manifest)
            } else {
                fitq_decode::check_capacity(cap, &manifest)
            }
            .with_context(|| path.display().to_string())?;
            Ok(manifest)
        })
        .collect()
}

/// What one Spark rank's executions allocate when the coordinator's build holds no SM121 layouts, from the
/// `manifests` its capacities would have.
pub fn spark_workspace_bound(
    geometry: ExpertGeometry,
    executions: &SparkExecutions,
    manifests: impl Fn(&[u32]) -> Result<Vec<Value>>,
) -> Result<SparkWorkspaceBytes> {
    spark_program_workspace_bound(geometry, executions, Policy::Exact.into(), manifests)
}

/// Price the same capacity ladder the remote worker loads, including the m64
/// INT8 cover and the first prefill program at m256 for 65..=128 rows.
pub fn spark_program_workspace_bound(
    geometry: ExpertGeometry,
    executions: &SparkExecutions,
    programs: RoutedPrograms,
    manifests: impl Fn(&[u32]) -> Result<Vec<Value>>,
) -> Result<SparkWorkspaceBytes> {
    spark_packages_workspace_bound(geometry, executions, programs, |caps| Ok(vec![manifests(caps)?]))
}

/// Multi-package version of [`spark_program_workspace_bound`]: sizes shared scratch once (widest
/// package) plus the private allocations of every bound package
/// ([`cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_packages_with_align`]).
pub fn spark_packages_workspace_bound(
    geometry: ExpertGeometry,
    executions: &SparkExecutions,
    programs: RoutedPrograms,
    manifests: impl Fn(&[u32]) -> Result<Vec<Vec<Value>>>,
) -> Result<SparkWorkspaceBytes> {
    use cuteafd_loader_placement::serving_capacity::{Exl3WorkspaceAlign, Exl3WorkspaceLayout};
    programs.check_spark_executions(executions)?;
    let row_policy = Exl3RowPolicy::for_geometry(geometry);
    executions
        .workspace_bytes(|extent| -> Result<OwnerBytes> {
            let caps = programs.capacities(row_policy, extent.capacity as usize)?;
            let packages = manifests(&caps)?;
            let refs: Vec<&[Value]> = packages.iter().map(Vec::as_slice).collect();
            let scratch = Exl3WorkspaceLayout::from_packages_with_align(
                &refs,
                !geometry.exl3_bf16_input(),
                Exl3Epilogue::Sum,
                Exl3WorkspaceAlign::Standard,
            )
            .map_err(|e| anyhow::anyhow!("Spark offline workspace layout: {e}"))?
            .bytes()
            .map_err(|e| anyhow::anyhow!("Spark offline workspace overflow: {e}"))?;
            exl3_singleton_owner_bytes(scratch, geometry, extent)
        })?
        .context("FITQ 2.0 Spark offline workspace overflow")
}

/// One rank's layout of a routed package, and what each of its programs must record.
#[derive(Debug, Clone, Copy)]
pub struct RoutedLayout {
    pub geometry: ExpertGeometry,
    /// The rank's share of the intermediate rows.
    pub width: usize,
    /// The rank's experts.
    pub experts: usize,
    pub routed: Fitq2RoutedPrograms,
    pub spark: bool,
}

impl RoutedLayout {
    /// Check the 16-bit program of every capacity and, where `prefill` runs INT8, that capacity's INT8 program.
    /// Every package holds the 16-bit programs of the generic decode and of the prefill.
    pub fn check_bank(&self, dir: &Path, capacities: &[u32], prefill: Policy, order: &mut TileOrder) -> Result<()> {
        ensure_no_segments_program(dir)?;
        let a16 = RoutedPrograms::from(Policy::Exact);
        for &capacity in capacities {
            self.check_installed(dir, &format!("m{capacity}"), capacity, a16.slot_kernel(capacity), order)?;
            if prefill.routed_a8(capacity) {
                self.check_installed(dir, &format!("m{capacity}-a8"), capacity, SlotKernel::A8Prefill, order)?;
            }
        }
        Ok(())
    }

    /// Check that a rank layout holds the one program of every capacity that a launch of `programs` binds.
    pub fn check_programs(&self, dir: &Path, capacities: &[u32], programs: RoutedPrograms, order: &mut TileOrder) -> Result<()> {
        ensure_no_segments_program(dir)?;
        for &capacity in capacities {
            self.check_installed(dir, &programs.export(capacity), capacity, programs.slot_kernel(capacity), order)?;
        }
        Ok(())
    }

    /// Check the INT8 decode programs that an executor of `rows` rows binds from a rank layout, and that they decode the
    /// checkpoint's `codes`.
    pub fn check_int8_decode(&self, dir: &Path, rows: usize, programs: RoutedPrograms, codes: &BTreeSet<usize>,
        order: &mut TileOrder) -> Result<()> {
        for &capacity in RoutedPrograms::int8_decode_capacities(rows) {
            let manifest = self.check_installed(dir, &programs.export(capacity), capacity, programs.slot_kernel(capacity), order)?;
            programs.check_codes(capacity, &manifest, codes.iter().copied()).with_context(|| dir.display().to_string())?;
        }
        Ok(())
    }

    /// Check one installed export.
    pub fn check_installed(&self, dir: &Path, export: &str, capacity: u32, kernel: SlotKernel, order: &mut TileOrder)
        -> Result<Value> {
        let path = dir.join(export).join("v41_exl3.json");
        let raw = fs::read(&path).with_context(|| format!("missing {}{} program key {}",
            if self.spark { "Spark" } else { "RTX" }, if kernel.a8() { " A8" } else { "" }, path.display()))?;
        let manifest: Value = serde_json::from_slice(&raw).with_context(|| path.display().to_string())?;
        order.record(self.check_manifest(&manifest, &path, capacity, kernel)?, &path)?;
        Ok(manifest)
    }

    /// Check one export's record against this layout, and return its tile order.
    pub fn check_manifest(&self, manifest: &Value, path: &Path, capacity: u32, kernel: SlotKernel) -> Result<ExpertTileOrder> {
        let expected_compute = [12u64, u64::from(self.spark)];
        let expected_output_dtype = if self.spark { "bf16" } else { "fp32" };
        ensure!(
            manifest["capacity"].as_u64() == Some(u64::from(capacity)),
            "{}: capacity mismatch (expected {capacity})",
            path.display()
        );
        ensure!(
            manifest["hidden"].as_u64() == Some(u64::from(self.geometry.hidden))
                && manifest["intermediate"].as_u64() == Some(self.width as u64)
                && manifest["experts"].as_u64() == Some(self.experts as u64)
                && manifest["top_k"].as_u64() == Some(u64::from(self.geometry.topk)),
            "{}: {} geometry mismatch (expected H={}, I={}, E={}, K={})",
            path.display(),
            self.geometry.key(),
            self.geometry.hidden,
            self.width,
            self.experts,
            self.geometry.topk
        );
        ensure!(
            manifest["swiglu_limit"].as_f64() == self.geometry.swiglu_limit().map(f64::from),
            "{}: SwiGLU limit {} differs from {:?} of {}",
            path.display(),
            manifest["swiglu_limit"],
            self.geometry.swiglu_limit(),
            self.geometry.key()
        );
        let expected_activation = match self.geometry.activation() {
            cuteafd_core::FfnActivation::SiluBf16Product { .. }
            | cuteafd_core::FfnActivation::SiluFp32Once => "silu",
            cuteafd_core::FfnActivation::SiluPostClampFp32Product { .. } => "silu_post_clamp",
            cuteafd_core::FfnActivation::Situ { .. } => "situ",
            cuteafd_core::FfnActivation::SwigluOai { .. } => "swigluoai",
            cuteafd_core::FfnActivation::Relu2 => "relu2",
            cuteafd_core::FfnActivation::ClampedRelu2 { .. } => "clamped_relu2",
        };
        if let Some(activation) = manifest.get("activation") {
            ensure!(
                activation == expected_activation,
                "{}: activation {} differs from {:?} of {}",
                path.display(),
                activation,
                expected_activation,
                self.geometry.key()
            );
        } else if matches!(
            self.geometry.activation(),
            cuteafd_core::FfnActivation::SiluPostClampFp32Product { .. }
        ) {
            bail!(
                "{}: {} requires explicit activation=\"{expected_activation}\" in manifest",
                path.display(),
                self.geometry.key()
            );
        }
        ensure!(
            manifest.get("compute") == Some(&serde_json::json!(expected_compute)),
            "{}: compute target {:?} != {expected_compute:?} (requires exact SM{} manifest)",
            path.display(),
            manifest.get("compute"),
            if self.spark { "121" } else { "120" }
        );
        if self.spark {
            ensure!(
                manifest["sms"].as_u64() == Some(SPARK_SMS)
                    && manifest["physical_sms"].as_u64().is_none_or(|p| p == SPARK_SMS),
                "{}: SM count mismatch (expected {SPARK_SMS})",
                path.display()
            );
        }
        Exl3Codebook::FitqF32
            .check_aot_manifest(manifest)
            .with_context(|| format!("{}: FITQ FP32 row-scale manifest check", path.display()))?;
        // A slot package's exports are its class's programs; a paired package's carry its pair.
        let slots = self.routed
            .check_slot_export(manifest)
            .with_context(|| format!("{}: FITQ 2.0 routed program", path.display()))?;
        if let Some(slots) = slots {
            ensure!(
                slots.kernel == kernel,
                "{}: the export runs the {:?} slot kernel, and m{capacity} needs {kernel:?} here",
                path.display(),
                slots.kernel
            );
        }
        let expected_a8 = kernel.a8();
        if let Fitq2RoutedPrograms::Paired(expected_pair) = self.routed {
            ensure!(
                manifest["bits"] == serde_json::json!(expected_pair),
                "{}: routed tier pair {} differs from checkpoint {:?}",
                path.display(),
                manifest["bits"],
                expected_pair
            );
        }
        ensure!(
            manifest["output_dtype"].as_str() == Some(expected_output_dtype),
            "{}: output_dtype {} != {expected_output_dtype}",
            path.display(),
            manifest["output_dtype"]
        );
        ensure!(
            manifest.get("input_format").is_none_or(|v| v == "bf16"),
            "{}: FITQ 2.0 routed exports require BF16 input",
            path.display()
        );
        ensure!(
            manifest.get("descriptor_rows").and_then(Value::as_u64).unwrap_or(3) == 3,
            "{}: FITQ 2.0 routed exports forbid compact descriptor rows",
            path.display()
        );
        ensure!(
            manifest
                .get("row_addresses")
                .is_none_or(|v| v.as_bool() == Some(false)),
            "{}: FITQ 2.0 routed exports forbid row_addresses merged-wave forms (got {:?})",
            path.display(),
            manifest.get("row_addresses")
        );
        let actual_a8 = manifest.get("activations").and_then(Value::as_str) == Some("a8");
        let decodes_a8 = fitq_decode::manifest_a8_decode(manifest).with_context(|| path.display().to_string())?;
        if capacity <= ROUTED_DECODE_ROWS {
            ensure!(
                actual_a8 == decodes_a8,
                "{}: decode capacity m{capacity} runs A16 or an int8 decode program, never A8 prefill",
                path.display()
            );
        }
        ensure!(
            actual_a8 == expected_a8,
            "{}: activations mismatch (expected a8={expected_a8}, found a8={actual_a8})",
            path.display()
        );
        let tile_order = parse_fitq2_routed_layout(manifest, path)?;
        if kernel == SlotKernel::A8Prefill && self.spark {
            ensure!(
                manifest
                    .pointer("/fitq_ws_a8/shared_fc1_rotation")
                    .and_then(Value::as_bool)
                    == Some(true),
                "{}: Spark FITQ A8 prefill requires fitq_ws_a8.shared_fc1_rotation=true",
                path.display()
            );
        }
        Ok(tile_order)
    }
}

/// Refuses a placement with expert `layers` on Sparks whose installed programs can't decode them in INT8, for the reason
/// `refusal`. Only the placement decides whether the Sparks hold experts at all: the cards alone run with such a build.
pub fn check_spark_decode_layers(refusal: Option<&str>, layers: usize, family: &str, package: &str) -> Result<()> {
    match refusal {
        Some(why) if layers > 0 => bail!("{layers} expert layers are on Sparks, and this build has only some of the INT8 \
            decode programs for them: {why}. Rebuild the Sparks' package {package} with {family} in CUTEAFD_FITQ_A8_DECODE, \
            keep all experts on the cards with RTX_EXPERT_LAYERS=all, or decode them at 16 bits with \
            {}=core:int8,rtx:exact", fitq_decode::KEY),
        _ => Ok(()),
    }
}

/// The one tile order all programs of a launch share.
#[derive(Debug, Clone, Copy, Default)]
pub struct TileOrder(Option<ExpertTileOrder>);

impl TileOrder {
    pub fn record(&mut self, order: ExpertTileOrder, path: &Path) -> Result<()> {
        let first = *self.0.get_or_insert(order);
        ensure!(
            first == order,
            "{}: FITQ 2.0 routed Option-C tile order {order:?} disagrees with previously verified {first:?}",
            path.display()
        );
        Ok(())
    }

    pub fn get(self) -> Option<ExpertTileOrder> { self.0 }
}

fn parse_fitq2_routed_layout(
    manifest: &Value,
    path: &Path,
) -> Result<ExpertTileOrder> {
    match manifest.get("fitq2_routed_layout").and_then(Value::as_str) {
        Some("option_c_input_major") => Ok(ExpertTileOrder::InputMajor),
        Some("option_c_n64_major") => Ok(ExpertTileOrder::N64Major),
        other => bail!(
            "{}: native FITQ 2.0 routed export requires explicit Option-C fitq2_routed_layout \
             (\"option_c_input_major\" or \"option_c_n64_major\"), got {other:?}",
            path.display()
        ),
    }
}

/// Option-C FITQ 2.0 packages hold no row-addressed programs.
fn ensure_no_segments_program(dir: &Path) -> Result<()> {
    let rows = cuteafd_core::spark_executions::SEGMENT_MAX_ROWS;
    for suffix in [format!("m{rows}-segments"), format!("m{rows}-segments-a8")] {
        let seg_manifest = dir.join(&suffix).join("v41_exl3.json");
        ensure!(
            !seg_manifest.try_exists().with_context(|| seg_manifest.display().to_string())?,
            "{}: native Option-C FITQ 2.0 forbids row-addressed segments program ({suffix})",
            dir.display()
        );
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OfflineRecipe {
    /// An SM120 pair program; `k4` is `[4, q4k6]`.
    RtxPair { k4: bool },
    /// An SM121 pair program (A16 or INT8 prefill, #1194). Its buffers do not depend on the pair; `[4, q4k6]` has none in this layout.
    SparkPair,
    /// Any program of a FITQ 2.0 slot package (#1053). Its buffers do not depend on the class.
    Slots { spark: bool },
}

/// Mirror package_exl3_aot's recipes and SparkInfer's
/// _make_mixed_trellis_buffers. Feed only the allocation contract to the same
/// layout builder as installed packages so aliases, floors and pooling agree.
/// `a8`: the INT8 prefill program. (An INT8 decode program has the 16-bit one's buffers.)
pub fn offline_capacity_manifest(
    geometry: ExpertGeometry,
    recipe: OfflineRecipe,
    width: usize,
    experts: usize,
    capacity: u32,
    a8: bool,
) -> Value {
    let (k4, slot_package, spark) = match recipe {
        OfflineRecipe::RtxPair { k4 } => (k4, false, false),
        OfflineRecipe::SparkPair => (false, false, true),
        OfflineRecipe::Slots { spark } => (false, true, spark),
    };
    // export_b12x_exl3_aot passes EXL3_AOT_MAX_SMS, even on a 170-SM card.
    let sms: u64 = if spark { 48 } else { 188 };
    let (hidden, experts, topk) = (u64::from(geometry.hidden), experts as u64, u64::from(geometry.topk));
    let width = width as u64;
    let rows = u64::from(capacity);
    let routes = rows * topk;
    // All FITQ pair packages (Q pairs and [4, q4k6]) ship warp-specialized A16
    // prefill on the coordinator (`ws_route_block`: 32 at m256, 64 from m1024; #1114);
    // Q A8 prefill and slot packages use 64-row blocks from m256.
    let block = match (rows, k4, a8) {
        (1..=128, _, _) => 8,
        (256, true, _) | (256, false, false) if !slot_package && !spark => 32,
        _ => 64,
    };
    let packed = |n: u64| (n * block).min(n + experts * (block - 1));
    // The packer initializes its full power-of-two bucket. GEMM scratch
    // uses the actual route bound, including the second bank for block 8.
    let slots = packed(rows.next_power_of_two() * topk);
    let scratch = |cols: u64| {
        (cols * packed(routes)).min(sms * 4 * block * 256) * if block == 8 { 8 } else { 4 }
    };

    let mut buffers = serde_json::Map::new();
    let mut add = |name: &str, bytes: u64, dtype: &str, allocation: &str| {
        buffers.insert(name.into(), serde_json::json!({
            "bytes": bytes, "dtype": dtype, "allocation": allocation,
            "zero_on_create": name == "workspace",
        }));
    };
    let half = "torch.float16";
    let float = "torch.float32";
    let int = "torch.int32";
    let output = if spark { ("torch.bfloat16", 2) } else { (float, 4) };
    add("output", rows * hidden * output.1, output.0, "output");
    add("packed_route_indices", slots * 4, int, "packed_route_indices");
    add("block_expert_ids", slots.div_ceil(block) * 4, int, "block_expert_ids");
    add("packed_route_count", 4, int, "packed_route_count");
    add("expert_offsets", (experts + 1) * 4, int, "expert_offsets");
    add("expert_counts", experts * 4, int, "expert_counts");
    if a8 {
        // Broadcast SUH stores two INT8 projections per token, otherwise
        // per route. FC1 holds their metadata and FC2 reduces into workspace.
        let broadcast = !k4 || (width == 512 && rows >= 1024);
        // A Spark slot program shares one FC1 row between the two projections.
        let rotation = (if broadcast { rows } else { routes }) * hidden * if spark { 1 } else { 2 };
        add("rotation_gate", rotation, half, "rotation_gate");
        add("rotation_up", rotation, half, "rotation_gate");
        add("fc1", rotation / 16, half, "fc1");
        add("activated", routes * (width + width / 16).next_multiple_of(16), half, "activated");
        add("fc2", 16, half, "fc2");
        add("fc1_scratch", 16, float, "fc1_scratch");
        add("fc2_scratch", 16, float, "fc2_scratch");
        // An i32 per output. A core that finalizes the sum itself (Sparks) keeps only its last two 256-wide
        // output tiles.
        let accum = rows * 4 * if spark { hidden.min(512) } else { hidden };
        add("workspace", 1536 + accum + (rows * 4).next_multiple_of(256), int, "workspace");
    } else {
        let rotation = routes * hidden * 2;
        // Large prefill rotates inside the FC1 tiles instead of storing two rotated copies.
        // `[4, q4k6]` (`fitq_k46_large_sm120`) switches in-tile at width 512 (>= 128 MiB);
        // Q pairs (`fitq_q_sm120`, #1099, #1114) and SM120 slot programs also switch in-tile
        // at width 256 strictly above 128 MiB (m2752, m4096).
        let in_tile = match recipe {
            OfflineRecipe::RtxPair { k4: true } => width == 512 && 2 * rotation >= 128 << 20,
            OfflineRecipe::RtxPair { k4: false } | OfflineRecipe::Slots { spark: false } => {
                2 * rotation > (128 << 20) - u64::from(width == 512)
            }
            OfflineRecipe::SparkPair | OfflineRecipe::Slots { spark: true } => rows > 128,
        };
        add("rotation_gate", rotation, half, "rotation_gate");
        add("rotation_up", rotation, half, if in_tile { "rotation_gate" } else { "rotation_up" });
        add("fc1", routes * 2 * width * 2, half, "fc1");
        add("activated", routes * width * 2, half, "activated");
        add("fc2", rotation, half, "rotation_gate");
        add("fc1_scratch", scratch(2 * width), float, "fc1_scratch");
        add("fc2_scratch", scratch(hidden), float, "fc2_scratch");
        add("workspace", (sms * 4 + 2) * 4, int, "workspace");
    }
    let mut manifest = serde_json::json!({
        "capacity": capacity, "hidden": geometry.hidden, "buffers": buffers, "trellis_lut": {"bytes": 4096},
    });
    // The layout adds the absent-slot guard to every slot program.
    if slot_package { manifest["fitq2_slots"] = true.into(); }
    manifest
}
