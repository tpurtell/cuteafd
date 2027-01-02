//! The installed FITQ 2.0 routed-expert package of a build: where it lies, whether every rank layout holds the
//! programs a launch binds, and what those programs allocate. Families name the geometry, the partition and the
//! checkpoint's program choice; the package format is the same for all of them.
use anyhow::{bail, ensure, Context, Result};
use super::layout::spark_slots::exl3_singleton_owner_bytes;
use cuteafd_core::{
    expert_geometry::SparkWorkspaceBytes, Exl3RowPolicy, ExpertGeometry, OwnerBytes, SparkExecutions,
};
use cuteafd_loader_io::formats::{exl3_storage::Exl3Codebook, fitq2::slots::{SlotKernel, SlotPrograms}};
use cuteafd_loader_placement::{
    formats::fitq2::{check_slot_export, ExpertTileOrder},
    plan::{
        fitq_decode::{self, RoutedPrograms},
        fitq_prefill::{Policy, Request, ROUTED_DECODE_ROWS},
        fitq_programs::Int8Programs,
    },
    serving_capacity::Exl3Epilogue,
};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};

/// The SM count an export's programs and buffers are compiled with, and that [`offline_capacity_manifest`] sizes
/// them with: SparkInfer's `EXL3_AOT_MAX_SMS` of the target, whatever the exporting device has.
pub const fn export_sms(spark: bool) -> u64 {
    if spark { 48 } else { 188 }
}

/// Refuse an export compiled with another SM count than [`export_sms`]: its buffers are not the ones the plan
/// sized. `physical_sms` names the exporting device. A Spark's is its 48 when the export records it, and a recorded
/// value that is not that number, null and a string included, is refused. A card's is free: one SM120 build serves
/// the cards with 188 SMs and those with 170.
pub fn check_export_sms(manifest: &Value, spark: bool) -> Result<()> {
    let sms = export_sms(spark);
    ensure!(
        manifest["sms"].as_u64() == Some(sms)
            && (!spark || manifest.get("physical_sms").is_none_or(|physical| physical.as_u64() == Some(sms))),
        "SM count mismatch (expected {sms}): the export has sms={} and physical_sms={}",
        manifest["sms"],
        manifest["physical_sms"]
    );
    Ok(())
}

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

/// Whether a card's layout holds the programs for prefill that it doesn't decode with. `prefill` and `decode` are the card's programs
/// and rows with and without prefill. False if it has none of them. Only some are a broken build, which is refused like in
/// [`bank_ships_a8`], and so is, by whoever reads it, a program that is there and can't be used.
pub fn bank_prefills(dir: &Path, geometry: ExpertGeometry, prefill: (RoutedPrograms, usize), decode: (RoutedPrograms, usize)) -> Result<bool> {
    let exports = |(programs, rows): (RoutedPrograms, usize)| -> Result<Vec<String>> {
        Ok(programs.capacities(Exl3RowPolicy::for_geometry(geometry), rows)?.into_iter().filter(|&capacity| capacity > ROUTED_DECODE_ROWS)
            .map(|capacity| programs.export(capacity)).collect())
    };
    let decode = exports(decode)?;
    let (mut found, mut missing) = (false, Vec::new());
    for export in exports(prefill)?.into_iter().filter(|export| !decode.contains(export)) {
        let path = dir.join(export);
        if path.try_exists().with_context(|| path.display().to_string())? { found = true } else { missing.push(path.display().to_string()) }
    }
    ensure!(!found || missing.is_empty(), "this build has only some of the programs that the card needs to prefill experts: {} is missing",
        missing.join(", "));
    Ok(missing.is_empty())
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
    programs.check_spark_executions(executions)?;
    executions.workspace_bytes(|extent| spark_owner_bytes(geometry, extent, programs, &manifests))?
        .context("FITQ 2.0 Spark offline workspace overflow")
}

/// Single execution owner for the shared Spark placement and wave ledger.
pub(crate) fn spark_owner_bytes(
    geometry: ExpertGeometry, extent: cuteafd_core::OwnerExtent, programs: RoutedPrograms,
    manifests: impl FnOnce(&[u32]) -> Result<Vec<Vec<Value>>>,
) -> Result<OwnerBytes> {
    use cuteafd_loader_placement::serving_capacity::{Exl3WorkspaceAlign, Exl3WorkspaceLayout};
    let caps = programs.capacities(Exl3RowPolicy::for_geometry(geometry), extent.capacity as usize)?;
    let packages = manifests(&caps)?;
    let refs: Vec<&[Value]> = packages.iter().map(Vec::as_slice).collect();
    let scratch = Exl3WorkspaceLayout::from_packages_with_align(
        &refs, !geometry.exl3_bf16_input(), Exl3Epilogue::Sum, Exl3WorkspaceAlign::Standard,
    )
    .map_err(|e| anyhow::anyhow!("Spark offline workspace layout: {e}"))?
    .bytes()
    .map_err(|e| anyhow::anyhow!("Spark offline workspace overflow: {e}"))?;
    exl3_singleton_owner_bytes(scratch, geometry, extent)
}

/// One rank's layout of a routed package, and what each of its programs must record.
#[derive(Debug, Clone, Copy)]
pub struct RoutedLayout {
    pub geometry: ExpertGeometry,
    /// The rank's share of the intermediate rows.
    pub width: usize,
    /// The rank's experts.
    pub experts: usize,
    pub routed: SlotPrograms,
    pub spark: bool,
}

impl RoutedLayout {
    /// Check the 16-bit program of every capacity and, where `prefill` runs INT8, that capacity's INT8 program.
    /// Every package holds the 16-bit programs of the generic decode and of the prefill.
    pub fn check_bank(&self, dir: &Path, capacities: &[u32], prefill: Policy, order: &mut TileOrder) -> Result<()> {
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
        for &capacity in capacities {
            self.check_installed(dir, &programs.export(capacity), capacity, programs.slot_kernel(capacity), order)?;
        }
        Ok(())
    }

    /// Check the INT8 decode programs that an executor of `rows` rows binds from a rank layout.
    pub fn check_int8_decode(&self, dir: &Path, rows: usize, programs: RoutedPrograms, order: &mut TileOrder) -> Result<()> {
        for &capacity in RoutedPrograms::int8_decode_capacities(rows) {
            self.check_installed(dir, &programs.export(capacity), capacity, programs.slot_kernel(capacity), order)?;
        }
        Ok(())
    }

    /// Read and validate a complete input-major slot bank for one rank.
    pub fn input_major_manifests(&self, dir: &Path, capacities: &[u32], programs: RoutedPrograms)
        -> Result<Vec<Value>> {
        let mut order = TileOrder::default();
        let mut manifests = Vec::with_capacity(capacities.len());
        for &capacity in capacities {
            let meta = self.check_installed(dir, &programs.export(capacity), capacity,
                programs.slot_kernel(capacity), &mut order)?;
            programs.check_export(capacity, &meta)?;
            manifests.push(meta);
        }
        ensure!(order.get() == Some(ExpertTileOrder::InputMajor),
            "{} requires input-major FITQ slots", dir.display());
        Ok(manifests)
    }

    /// Check one installed export.
    pub fn check_installed(&self, dir: &Path, export: &str, capacity: u32, kernel: SlotKernel, order: &mut TileOrder)
        -> Result<Value> {
        let path = dir.join(export).join("v41_exl3.json");
        let raw = fs::read(&path).with_context(|| {
            // Other families may have no exact programs. Only suggest a V4.1 RTX alternative here.
            let v41 = !self.spark && self.geometry == ExpertGeometry::DEEPSEEK_V41;
            let hint = match kernel {
                SlotKernel::A8Decode if v41 => ". Set EXL3_DECODE=exact for 16-bit decode",
                SlotKernel::A8Prefill if v41 => ". Set EXL3_PREFILL=exact for 16-bit prefill",
                _ => "",
            };
            format!("missing {}{} program key {}{hint}", if self.spark { "Spark" } else { "RTX" },
                if kernel.a8() { " A8" } else { "" }, path.display())
        })?;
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
        let expected_activation = self.geometry.activation().exl3_manifest_name();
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
        check_export_sms(manifest, self.spark).map_err(|error| anyhow::anyhow!("{}: {error}", path.display()))?;
        Exl3Codebook::FitqF32
            .check_aot_manifest(manifest)
            .with_context(|| format!("{}: FITQ FP32 row-scale manifest check", path.display()))?;
        // A slot package's exports are its class's programs.
        let slots = check_slot_export(self.routed, manifest)
            .with_context(|| format!("{}: FITQ 2.0 routed program", path.display()))?;
        ensure!(
            slots.kernel == kernel,
            "{}: the export runs the {:?} slot kernel, and m{capacity} needs {kernel:?} here",
            path.display(),
            slots.kernel
        );
        let expected_a8 = kernel.a8();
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


/// Mirror package_exl3_aot's recipes and SparkInfer's
/// _make_mixed_trellis_buffers. Feed only the allocation contract to the same
/// layout builder as installed packages so aliases, floors and pooling agree.
/// Any program of a FITQ 2.0 slot package (#1053): its buffers do not depend on the class. `spark`: an SM121
/// program. `a8`: the INT8 prefill program. (An INT8 decode program has the 16-bit one's buffers.)
pub fn offline_capacity_manifest(
    geometry: ExpertGeometry,
    spark: bool,
    width: usize,
    experts: usize,
    capacity: u32,
    a8: bool,
) -> Value {
    // export_b12x_exl3_aot passes EXL3_AOT_MAX_SMS, even on a 170-SM card.
    let sms = export_sms(spark);
    let (hidden, experts, topk) = (u64::from(geometry.hidden), experts as u64, u64::from(geometry.topk));
    let width = width as u64;
    let rows = u64::from(capacity);
    let routes = rows * topk;
    let gated = geometry.activation.is_gated();
    // Slot packages use 64-row blocks from m256.
    let block = if rows <= 128 { 8 } else { 64 };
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
        // Spark shares one rotation across projections. Ungated FC1 has only the up projection.
        let rotation = rows * hidden * if gated && !spark { 2 } else { 1 };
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
        // Large prefill rotates inside the FC1 tiles instead of storing two rotated copies: SM120 slot programs
        // at width 512 from 128 MiB and at width 256 strictly above it (m2752, m4096).
        let in_tile = if spark { rows > 128 } else { 2 * rotation > (128 << 20) - u64::from(width == 512) };
        add("rotation_gate", rotation, half, "rotation_gate");
        add("rotation_up", rotation, half, if !gated || in_tile { "rotation_gate" } else { "rotation_up" });
        let fc1_cols = if gated { 2 * width } else { width };
        add("fc1", routes * fc1_cols * 2, half, "fc1");
        add("activated", routes * width * 2, half, "activated");
        add("fc2", rotation, half, "rotation_gate");
        add("fc1_scratch", scratch(fc1_cols), float, "fc1_scratch");
        add("fc2_scratch", scratch(hidden), float, "fc2_scratch");
        add("workspace", (sms * 4 + 2) * 4, int, "workspace");
    }
    // The layout adds the absent-slot guard to every slot program.
    serde_json::json!({
        "capacity": capacity, "hidden": geometry.hidden, "buffers": buffers, "trellis_lut": {"bytes": 4096},
        "fitq2_slots": true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Spark export may leave `physical_sms` out. One that records it records the number 48: a string or a null
    /// is not a missing field. A card's value is not read.
    #[test]
    fn a_spark_export_records_no_physical_sm_count_or_the_number() {
        let spark = serde_json::json!({"sms": 48});
        check_export_sms(&spark, true).unwrap();
        for (physical, accepted) in [(serde_json::json!(48), true), (serde_json::json!(20), false),
            (serde_json::json!("48"), false), (Value::Null, false)] {
            let mut export = spark.clone();
            export["physical_sms"] = physical.clone();
            let checked = check_export_sms(&export, true);
            assert_eq!(checked.is_ok(), accepted, "{physical}");
            if let Err(error) = checked {
                assert!(error.to_string().contains(&format!("physical_sms={physical}")), "{error}");
            }
            let mut card = serde_json::json!({"sms": 188});
            card["physical_sms"] = physical;
            check_export_sms(&card, false).unwrap();
        }
    }

    #[test]
    fn v41_fitq2_spark_owners_follow_rank_width_and_keep_the_same_io() -> Result<()> {
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        let extent = cuteafd_core::OwnerExtent {
            owner: cuteafd_core::ExecutionOwner::Prefill,
            capacity: 1024, compiled: 1024, staging_rows: 1024, buffered_units: 2,
        };
        let owner = |width| spark_owner_bytes(geometry, extent, Policy::Exact.into(), |caps| {
            Ok(vec![caps.iter().map(|&cap| offline_capacity_manifest(
                geometry, true, width, geometry.experts as usize, cap, false,
            )).collect()])
        });
        let wide = owner(640)?;
        let narrow = owner(512)?;
        assert!(wide.scratch > narrow.scratch);
        assert_eq!(wide.io, narrow.io);
        assert_eq!(wide.pinned_staging, narrow.pinned_staging);
        assert_eq!(wide.pinned_staging, 1024 * 6 * 8);
        Ok(())
    }
}
