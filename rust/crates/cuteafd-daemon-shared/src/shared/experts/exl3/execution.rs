//! Bound EXL3 launch tables. Allocations and name resolution happen at setup;
//! each launch only substitutes live inputs/row bounds and enqueues GPU work.
use super::Exl3Weights;
use crate::shared::memory::DeviceAllocation;
use crate::shared::memory::Tag;
pub use cuteafd_loader_placement::serving_capacity::{Exl3Epilogue, Exl3WorkspaceAlign};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary, V41Exl3Kernel, V41Exl3Routes};
use serde::Deserialize;
use cuteafd_loader_placement::plan::fitq_decode::{Policy, RoutedPrograms};
use cuteafd_loader_placement::formats::fitq2::{SparkPoolLayer, SparkPoolLayout};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, ffi::c_void, ops::Range, path::{Path, PathBuf}, rc::Rc};

pub use cuteafd_core::Exl3RowPolicy;

/// Spark decode schedule of the EXL3 exports (`--exl3-schedule`). `Gb10`
/// runs the `m<capacity>-gb10` siblings of the GLM 5.3 Flash TP4 decode
/// capacities (m1 for one row, m80 for 2-80): the same products and sums as
/// the default exports, so the same bits, with the weight words staged L2
/// evict-first and, at m80, 64x128 tiles at two CTAs per SM. Every other
/// capacity runs its default export.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum Exl3Schedule {
    #[default]
    Default,
    Gb10,
}

impl Exl3Schedule {
    const GB10_CAPACITIES: [u32; 2] = [1, 80];

    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Gb10 => "gb10",
        }
    }

    fn scheduled(self, capacity: u32) -> bool {
        self == Self::Gb10 && Self::GB10_CAPACITIES.contains(&capacity)
    }

    /// The export directory a capacity runs under this schedule.
    pub fn directory(self, root: &Path, capacity: u32) -> PathBuf {
        if self.scheduled(capacity) {
            root.join(format!("m{capacity}-{}", self.name()))
        } else {
            root.join(format!("m{capacity}"))
        }
    }

    /// Before any weight read: the GB10 exports exist for GLM 5.3 Flash only.
    pub fn validate(self, row_policy: Exl3RowPolicy) -> Result<()> {
        ensure!(self == Self::Default || row_policy == Exl3RowPolicy::GlmFlashK64,
            "--exl3-schedule {} serves the GLM 5.3 Flash EXL3 experts only", self.name());
        Ok(())
    }

    /// Packaged exports must match their variant's exact schedule identity.
    /// Standalone explicit directories retain the scheduled/default label check.
    pub fn check_export(self, root: &Path, capacity: u32) -> Result<()> {
        Exl3Exports::from(self).check_export(root, capacity)
    }
}

/// The Spark rank's resolved EXL3 siblings. INT8 decode replaces 16-bit
/// decode and its optional GB10 schedule independently of routed prefill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Exl3Exports {
    pub schedule: Exl3Schedule,
    pub prefill: Exl3Prefill,
    pub int8_decode: bool,
}

impl From<Exl3Schedule> for Exl3Exports {
    fn from(schedule: Exl3Schedule) -> Self { Self { schedule, ..Self::default() } }
}

impl Exl3Exports {
    pub fn programs(self) -> RoutedPrograms {
        RoutedPrograms { decode: if self.int8_decode { Policy::Int8 } else { Policy::Exact }, ..self.prefill.into() }
    }

    pub fn capacities(self, capacity: u32) -> Result<Vec<u32>> {
        self.programs().capacities(Exl3RowPolicy::active(), capacity as usize)
    }

    /// The export directory a capacity runs.
    pub fn directory(self, root: &Path, capacity: u32) -> PathBuf {
        if self.int8_decode { root.join(self.programs().export(capacity)) }
        else if self.prefill.a8(capacity) { self.prefill.directory(root, capacity) }
        else { self.schedule.directory(root, capacity) }
    }

    /// Uniform and compact layers share a package root but load different exports.
    pub(crate) fn directory_for(self, root: &Path, capacity: u32, ragged: bool) -> PathBuf {
        if ragged { root.join(self.programs().export_for(capacity, true)) }
        else { self.directory(root, capacity) }
    }

    pub fn validate(self, row_policy: Exl3RowPolicy) -> Result<()> {
        ensure!(!self.int8_decode || self.schedule == Exl3Schedule::Default,
            "Spark INT8 decode cannot use the 16-bit GB10 decode schedule");
        self.schedule.validate(row_policy)
    }

    /// The package's variant label of a capacity's export.
    fn label(self, capacity: u32, ragged: bool) -> Option<&'static str> {
        if ragged {
            return Some(if self.programs().a8_decode(capacity) { "a8-decode-ragged" }
                else if self.prefill.a8(capacity) { "a8-ragged" } else { "ragged" });
        }
        if self.programs().a8_decode(capacity) { Some("a8-decode") }
        else if self.prefill.a8(capacity) { Some("a8") }
        else { self.schedule.scheduled(capacity).then_some(self.schedule.name()) }
    }

    /// The refusal of a Spark whose coordinator chose INT8 prefill and whose own build lacks the programs `missing`.
    /// Changing precision cannot replace an absent compact kernel.
    pub fn missing_int8_prefill(missing: &[PathBuf], shipped: &str, ragged: bool) -> anyhow::Error {
        let missing = missing.iter().map(|path| path.display().to_string()).collect::<Vec<_>>().join(", ");
        if ragged {
            return anyhow::anyhow!("missing Spark INT8 prefill programs {missing}{}",
                cuteafd_loader_placement::placement::rtx_onboard::RAGGED_EXPORT_HINT);
        }
        anyhow::anyhow!("the coordinator chose INT8 prefill for the routed experts, but this Spark's EXL3 package \
            does not ship its INT8 prefill programs: {missing} missing{shipped}. The Spark build is older than the \
            coordinator's: rebuild the Spark half at the coordinator's revision, or set EXL3_PREFILL=exact to \
            prefill at 16 bits (A16)")
    }

    /// Packaged exports must match their variant's exact schedule identity and
    /// carry the selected activations. Standalone explicit directories retain
    /// the scheduled/default label check.
    pub fn check_export(self, root: &Path, capacity: u32) -> Result<()> {
        self.check_export_for(root, capacity, false)
    }

    pub(crate) fn check_export_for(self, root: &Path, capacity: u32, ragged: bool) -> Result<()> {
        #[derive(Deserialize)]
        struct Record {
            #[serde(default)]
            decode_schedule: Option<String>,
        }
        let directory = self.directory_for(root, capacity, ragged);
        if !ragged && self.prefill.a8(capacity) && !directory.join("v41_exl3.json").try_exists()? {
            // Name the tiers the package does ship at this capacity, if its A16 export says.
            let shipped = std::fs::read(Exl3Prefill::A16.directory(root, capacity).join("v41_exl3.json")).ok()
                .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                .and_then(|meta| meta.get("bits").map(|bits| format!(" (its m{capacity} A16 export decodes tiers {bits})")))
                .unwrap_or_default();
            return Err(Self::missing_int8_prefill(&[directory.join("v41_exl3.json")], &shipped, ragged));
        }
        let bytes = std::fs::read(directory.join("v41_exl3.json")).with_context(|| format!(
            "EXL3 {} schedule export {}{}", self.schedule.name(), directory.display(),
            if ragged { cuteafd_loader_placement::placement::rtx_onboard::RAGGED_EXPORT_HINT }
            else if self.programs().a8_decode(capacity) { " (int8 decode needs the a8-decode sibling; build V4.1 MUL1 with CUTEAFD_V41_MUL1_A8_DECODE=ON / --mul1-a8-decode, FITQ with --fitq-a8-decode)" }
            else if self.prefill.a8(capacity) { " (int8 prefill needs this A8 sibling; EXL3_PREFILL=exact keeps A16)" }
            else { "" }))?;
        let meta: Record = serde_json::from_slice(&bytes)?;
        let manifest: serde_json::Value = serde_json::from_slice(&bytes)?;
        if ragged || self.int8_decode || !manifest["exl3_slots"].is_null() {
            self.programs().check_export_for(capacity, &manifest, ragged)
        } else {
            self.prefill.check_export(capacity, &manifest)
        }.with_context(|| directory.display().to_string())?;
        let scheduled = self.schedule.scheduled(capacity);
        let package_root = root.parent().context("EXL3 layout directory has no package parent")?;
        let package_path = package_root.join("manifest.json");
        if package_path.try_exists()? {
            #[derive(Deserialize)]
            struct Variant {
                directory: String,
                ragged: Option<bool>,
                schedule: Option<String>,
                decode_schedule: Option<String>,
            }
            #[derive(Deserialize)]
            struct Package {
                schema: String,
                variants: Vec<Variant>,
            }
            let package: Package = serde_json::from_slice(&std::fs::read(&package_path)
                .with_context(|| format!("EXL3 package {}", package_path.display()))?)?;
            ensure!(package.schema == "cuteafd.exl3-package.v1", "unknown EXL3 package schema");
            let relative = directory.strip_prefix(package_root)?.to_str()
                .context("EXL3 variant directory is not UTF-8")?;
            let mut variants = package.variants.iter().filter(|v| v.directory == relative);
            let variant = variants.next().with_context(|| format!("EXL3 package lacks variant {relative}"))?;
            ensure!(variants.next().is_none(), "duplicate EXL3 package variant {relative}");
            // An A8 prefill sibling has no decode schedule (standalone validation and the
            // packager's verifier refuse one), even when package and export agree on it.
            ensure!(variant.schedule.as_deref() == self.label(capacity, ragged)
                && variant.ragged == ragged.then_some(true)
                && variant.decode_schedule == meta.decode_schedule
                && (!scheduled || meta.decode_schedule.is_some())
                && (!self.prefill.a8(capacity) || meta.decode_schedule.is_none()),
                "EXL3 export {} differs from its packaged decode schedule", directory.display());
        } else {
            ensure!(meta.decode_schedule.is_some() == scheduled,
                "EXL3 export {} does not carry the {} decode schedule", directory.display(),
                if scheduled { self.schedule.name() } else { "default" });
        }
        Ok(())
    }
}

/// Routed prefill activations of the EXL3 exports (`EXL3_PREFILL`, #491, #587, #898):
/// the RTX TP2 ranks, the 1-RTX whole layer and the Spark workers share the rule.
/// `A8` runs the `m<capacity>-a8` siblings of the prefill capacities (above
/// [`Self::DECODE_ROWS`]): FITQ's fused direct-reduce, or MUL1's programs that keep their
/// FC2 rows. Decode and verify steps use their own precision. A lane runs the resolved [`Policy`](cuteafd_loader_placement::plan::fitq_prefill::Policy)
/// its package was priced at.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Exl3Prefill {
    #[default]
    A16,
    A8,
}

impl From<cuteafd_loader_placement::plan::fitq_prefill::Policy> for Exl3Prefill {
    fn from(policy: cuteafd_loader_placement::plan::fitq_prefill::Policy) -> Self {
        if policy.routed() { Self::A8 } else { Self::A16 }
    }
}

impl From<Exl3Prefill> for cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
    fn from(prefill: Exl3Prefill) -> Self {
        use cuteafd_loader_placement::plan::fitq_prefill::Policy;
        Self::from(if prefill == Exl3Prefill::A8 { Policy::Int8 } else { Policy::Exact })
    }
}

impl Exl3Prefill {
    /// The widest decode or verify step (`--decode-rows 128`), the last A16 capacity.
    pub const DECODE_ROWS: u32 = cuteafd_loader_placement::plan::fitq_prefill::ROUTED_DECODE_ROWS;

    pub fn a8(self, capacity: u32) -> bool { self == Self::A8 && capacity > Self::DECODE_ROWS }

    /// The export directory a capacity runs.
    pub fn directory(self, root: &Path, capacity: u32) -> PathBuf {
        root.join(if self.a8(capacity) { format!("m{capacity}-a8") } else { format!("m{capacity}") })
    }

    /// The export at `directory` carries this capacity's activations, in a form the engine runs.
    pub fn check_export(self, capacity: u32, manifest: &serde_json::Value) -> Result<()> {
        let a8 = cuteafd_loader_placement::plan::fitq_prefill::manifest_a8(manifest)?;
        ensure!(a8 == self.a8(capacity),
            "EXL3 m{capacity} export activations ({}) differ from routed prefill {:?}",
            if a8 { "a8" } else { "a16" }, self);
        cuteafd_loader_placement::plan::fitq_prefill::check_a8_form(manifest)
    }
}

/// Frozen at load: all decode widths use the m1 export's reduction geometry.
/// Capacity and scheduling may differ, but not the products or their grouping.
#[derive(Debug)]
pub struct Exl3ReductionPlan {
    plan: crate::shared::experts::ExpertReductionPlan,
}

impl Exl3ReductionPlan {
    pub fn new(directories: &[PathBuf]) -> Result<Self> {
        let package = directories.first().context("empty EXL3 reduction package")?;
        let manifests = directories.iter().map(|directory| -> Result<serde_json::Value> {
            let path = directory.join("v41_exl3.json");
            serde_json::from_slice(&super::read_export_manifest_bytes(directory, None)
                .with_context(|| format!("EXL3 reduction manifest {}", path.display()))?)
                .with_context(|| format!("invalid EXL3 reduction manifest {}", path.display()))
        }).collect::<Result<Vec<_>>>()?;
        cuteafd_loader_placement::plan::fitq_decode::native_a16_package(&manifests)?;
        let signature = |meta: &serde_json::Value| -> Result<Vec<serde_json::Value>> {
            let tile = meta["tile"].as_array().context("EXL3 export lacks reduction tile")?;
            ensure!(tile.len() == 4 && tile.iter().all(|v| v.as_u64().is_some_and(|n| n > 0)),
                "EXL3 export has invalid reduction tile");
            let mut threads = Vec::new();
            for projection in tile.chunks_exact(2) {
                let (k, n) = (projection[0].as_u64().unwrap(), projection[1].as_u64().unwrap());
                let nk = n.checked_mul(k).context("EXL3 reduction tile overflow")?;
                ensure!(k % 16 == 0 && n % 16 == 0 && nk % 64 == 0,
                    "EXL3 export has unsupported reduction tile");
                // Pinned W4A16 kernel: CTA=N*K/64, shared stride=N/2;
                // the cross-warp fold is CTA/stride/2 (kernel.py).
                let cta = nk / 64;
                ensure!(cta == 128 || cta == 256, "EXL3 export has unsupported CTA thread count");
                threads.extend([cta.into(), (n / 2).into(), (cta / (n / 2) / 2).into()]);
            }
            let route_block = match meta.get("route_block") {
                Some(value) => value.as_u64().context("EXL3 export has invalid route block")?,
                None => 8,
            };
            ensure!(route_block == 8 || (route_block > 0 && route_block % 16 == 0),
                "EXL3 export has unsupported route block");
            let codebook = cuteafd_loader_io::Exl3Codebook::manifest_codebook(meta)?.marker();
            let mut result = vec![meta["tile"].clone(), serde_json::Value::Array(threads),
                route_block.into(),
                meta["input_format"].as_str().unwrap_or("bf16").into(),
                codebook.into(),
                meta.get("activation").and_then(|v| v.as_str()).unwrap_or("silu").into(),
                meta.get("fc2_dtype").and_then(|v| v.as_str()).unwrap_or("fp16").into(),
                meta.get("descriptor_rows").and_then(|v| v.as_u64()).unwrap_or(3).into()];
            for key in ["direct", "warp_specialized", "fused_input_rotation", "token_major_rotation", "mul1_routed_decode",
                "a8_decode", "ragged"] {
                result.push(meta[key].as_bool().unwrap_or(false).into());
            }
            for key in ["bits", "fitq_abi", "swiglu_limit", "output_dtype",
                "hidden", "intermediate", "experts", "top_k", "sparkinfer_revision"] {
                result.push(meta[key].clone());
            }
            Ok(result)
        };
        let variants = manifests.iter().enumerate().map(|(index, meta)| {
            let capacity = meta["capacity"].as_u64().context("EXL3 export lacks capacity")? as usize;
            let signature = if meta["decode_capacity"].as_bool().context("EXL3 export lacks decode capacity contract")? {
                Some(signature(meta)
                    .with_context(|| format!("EXL3 reduction export {}", directories[index].display()))?)
            } else { None };
            Ok((capacity, signature))
        }).collect::<Result<Vec<_>>>()?;
        let decode_rows = manifests.iter().filter(|meta| meta["decode_capacity"] == true)
            .filter_map(|meta| meta["capacity"].as_u64()).max().context("EXL3 package lacks decode exports")? as usize;
        let plan = crate::shared::experts::ExpertReductionPlan::new(&variants, decode_rows)
            .with_context(|| format!("EXL3 package {} canonical m1 K tile, CTA threads and route reduction", package.display()))?;
        Ok(Self { plan })
    }

    pub fn execution_index(&self, rows: usize, required: usize, capacities: impl Iterator<Item = usize>) -> Result<usize> {
        self.plan.execution_index(rows, required, capacities)
    }

}

#[derive(Deserialize)]
struct Buffer {
    bytes: usize,
    dtype: String,
    allocation: String,
    zero_on_create: bool,
}
#[derive(Deserialize)]
struct Object {
    label: String,
    pointer_slots: Vec<String>,
    scalar_slots: Vec<String>,
}
#[derive(Deserialize)]
struct Asset {
    file: String,
    bytes: usize,
    sha256: String,
}
#[derive(Deserialize)]
struct RouteManifest {
    manifest: String,
    sha256: String,
}
#[derive(Deserialize)]
struct Manifest {
    #[serde(default)]
    compute: Option<[i32; 2]>,
    schema: String,
    output_dtype: String,
    sparkinfer_revision: String,
    hidden: usize,
    intermediate: usize,
    experts: usize,
    capacity: usize,
    top_k: usize,
    bits: Vec<usize>,
    /// Absent for paired MCG. Native slots always carry the codebook marker.
    #[serde(default)]
    codebook: Option<String>,
    fitq_abi: Option<u64>,
    #[serde(default)]
    fitq2_routed_layout: Option<String>,
    /// `null` for an unclamped SwiGLU (GLM).
    swiglu_limit: Option<f32>,
    /// Absent for SiLU; otherwise the family's expert arithmetic (`situ`, `silu_post_clamp`, `relu2`).
    #[serde(default)]
    activation: Option<String>,
    /// Absent for default FP16 FC2 workspace; `"bf16"` for ungated Ergo rotated BF16 FC2.
    #[serde(default)]
    fc2_dtype: Option<String>,
    direct: bool,
    #[serde(default = "default_route_block")]
    route_block: usize,
    sms: usize,
    blocks_per_sm: usize,
    buffers: BTreeMap<String, Buffer>,
    objects: Vec<Object>,
    tile: Option<Vec<usize>>,
    route_blocks: Option<usize>,
    decode_capacity: Option<bool>,
    header_core: Option<Object>,
    header_sum: Option<Object>,
    trellis_lut: Asset,
    route_preparation: Option<RouteManifest>,
    descriptor_rows: Option<usize>,
    native_info_version: Option<u32>,
    /// `e4m3_k32`: the core reads E4M3 + UE8M0 K32 wire rows itself (no
    /// BF16 decode pass); absent or `bf16`: BF16 rows.
    #[serde(default)]
    input_format: Option<String>,
    /// A row-addressed (merged-wave) program: Int64 input and output address
    /// tables, one live-row arena laid out by `segment_geometry`.
    #[serde(default)]
    row_addresses: bool,
    #[serde(default)]
    segment_geometry: Option<cuteafd_core::spark_executions::Exl3SegmentGeometry>,
    #[serde(default)]
    segment_scratch_regions: Vec<SegmentRegion>,
    /// Absent for A16; `"a8"` for an INT8 prefill export.
    #[serde(default)]
    activations: Option<String>,
    /// The form of a MUL1 A8 program (`fitq_prefill::MUL1_A8_FORM`, #898); absent in every other export.
    #[serde(default)]
    a8_form: Option<String>,
    /// The scratch contract of a FITQ A8 program.
    #[serde(default)]
    fitq_ws_a8: Option<super::fitq_ws_a8::Contract>,
    /// A FITQ 2.0 pair's or slot class's routed INT8 decode program (`fitq_decode`, #1057): the 16-bit decode's buffers, FC2 rows
    /// and separate top-k sum around INT8 products.
    #[serde(default)]
    a8_decode: bool,
    #[serde(default)]
    warp_specialized: bool,
    /// Ragged per-expert intermediate widths (#1537): binds `ragged_map_ptr` (`int32[3 * E]`).
    #[serde(default)]
    ragged: bool,
    /// A FITQ 2.0 slot-class binary (#1053, `native_info_version` 4): a general kernel serving every
    /// layer whose codes lie in its class menu, on the routed path the record names.
    #[serde(default)]
    fitq2_slots: Option<cuteafd_loader_placement::formats::fitq2::Fitq2SlotsRecord>,
    /// Native classes bind ordinary MCG/MUL1 tiers with the slot ABI.
    exl3_slots: Option<serde_json::Value>,
    #[serde(default)]
    token_major_rotation: bool,
    #[serde(default)]
    mul1_routed_decode: bool,
    decode_schedule: Option<String>,
    requires_route_preparation: Option<bool>,
    descriptor_bits: Option<u32>,
}

use cuteafd_loader_placement::formats::fitq2::SlotExport;

/// Ragged map encoding constants (`KERNEL-DESIGN.md` §2, SparkInfer `fitq2_routed_a8_decode`).
pub(super) const RAGGED_MAX_BLOCKS: usize = 0xfff;
const RAGGED_OFFSET_SHIFT: u32 = 12;
const RAGGED_MAX_OFFSET: usize = (1 << 19) - 1;

/// Whether a resident FITQ 2.0 slot layer carries a ragged per-expert width map (`"ragged_map"`).
pub(crate) fn residency_is_ragged(layout: &cuteafd_loader_placement::V41Exl3Residency) -> bool {
    layout.buffers.iter().any(|buffer| buffer.name == "ragged_map")
}

/// The bridge info's `tile_order` word.
fn tile_order_word(order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder) -> u32 {
    match order {
        cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor => 0,
        cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::N64Major => 1,
    }
}
fn default_route_block() -> usize { 8 }

/// The native launches of one layer binding (`Manifest::dispatch`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Dispatch {
    /// The separate weighted top-k sum object runs after the core.
    sum: bool,
    /// The core writes the token output (A8 direct-reduce).
    core_output_slot: Option<usize>,
    /// The sum object's output slot.
    output_slot: Option<usize>,
    /// The core reads the layer's down-projection svh (`down_svh_ptr`).
    down_svh: bool,
}

#[derive(Deserialize)]
struct SegmentRegion {
    name: String,
    bytes: u64,
    offset: u64,
}

// The m80 persistent workspace needs 4 + 704/2 words at four words per CTA.
// Both the compiled grid and the device clamp must cover these with one CTA/SM.
const HY4_M80_MIN_SMS: usize = 89;

impl Manifest {
    fn hy4_m80_eligible(&self, device_sms: impl FnOnce() -> Result<usize>) -> bool {
        self.hy4_m80_tables() && device_sms().is_ok_and(|sms| sms >= HY4_M80_MIN_SMS)
    }

    // The m80 twins must consume the very same bindings as canonical
    // decode. An older package, or any unmatched companion, stays exact.
    fn hy4_m80_tables(&self) -> bool {
        let same = |base: &Object, twin: &Option<Object>, name: &str| {
            twin.as_ref().is_some_and(|t| t.label == name
                && t.pointer_slots == base.pointer_slots && t.scalar_slots == base.scalar_slots)
        };
        self.compute == Some([12, 0]) && self.capacity == 80 && self.hidden == 1536
            && matches!(self.intermediate, 768 | 1536) && self.experts == 512 && self.top_k == 16
            && self.bits == [4, 5] && self.codebook.as_deref() == Some("mul1")
            && self.decode_capacity == Some(true) && self.route_blocks == Some(704)
            && self.tile.as_deref() == Some(&[64, 256, 64, 256]) && self.route_block == 8
            && self.sms >= HY4_M80_MIN_SMS && self.blocks_per_sm == 1 && self.swiglu_limit == Some(10.0)
            && !self.direct && !self.row_addresses && self.output_dtype == "fp32"
            && self.objects.len() == 2
            && same(&self.objects[0], &self.header_core, "v41_exl3_headercore")
            && same(&self.objects[1], &self.header_sum, "v41_exl3_headersum")
    }

    /// The segment arena geometry, after requiring the recorded region list
    /// at the compiled maximum to equal the shared formula exactly (a drifted
    /// formula or export refuses to load).
    fn segment_geometry(&self) -> Result<cuteafd_core::spark_executions::Exl3SegmentGeometry> {
        ensure!(self.trellis_lut.bytes as u64 == cuteafd_core::spark_executions::Exl3SegmentGeometry::LUT_BYTES,
            "EXL3 segment trellis LUT extent mismatch");
        // Two shipped contracts, both A16: FP8 K32 wire rows in, BF16 sums out; or BF16
        // rows in, native FP32 sums out (FP32-reply families, #662).
        let wire = self.wire_input()?;
        ensure!(self.row_addresses && !self.direct && self.activations.as_deref() != Some("a8")
            && ((self.output_dtype == "bf16" && wire) || (self.output_dtype == "fp32" && !wire)),
            "EXL3 segment program must be a row-addressed A16 program with BF16 output from FP8 K32 rows, or FP32 output from BF16 rows");
        let geometry = self.segment_geometry.context("EXL3 segment program lacks its geometry")?;
        ensure!(geometry == cuteafd_core::spark_executions::Exl3SegmentGeometry::for_spark(
            geometry.hidden, geometry.intermediate, geometry.topk, geometry.experts),
            "EXL3 segment program differs from the planner's Spark segment policy");
        ensure!(geometry.maximum as usize == self.capacity && geometry.hidden as usize == self.hidden
            && geometry.intermediate as usize == self.intermediate && geometry.topk as usize == self.top_k
            && geometry.experts as usize == self.experts && geometry.block as usize == self.route_block
            && geometry.workspace_sms as usize == self.sms, "EXL3 segment geometry disagrees with its program");
        let (regions, _) = geometry.named_layout(geometry.maximum).context("invalid EXL3 segment geometry")?;
        ensure!(self.segment_scratch_regions.len() == regions.len()
            && self.segment_scratch_regions.iter().zip(&regions)
                .all(|(recorded, &(name, offset, bytes))| recorded.name == name
                    && recorded.bytes == bytes && recorded.offset == offset),
            "EXL3 segment arena differs from the shared formula; re-export or update core");
        Ok(geometry)
    }

    fn group_rows(&self) -> Result<usize> {
        ensure!(matches!(self.route_block, 8 | 16 | 32 | 64), "unknown EXL3 route_block {}", self.route_block);
        ensure!(!self.direct || self.route_block == 8, "direct EXL3 requires route_block 8");
        Ok(self.route_block)
    }
    fn wire_input(&self) -> Result<bool> {
        match self.input_format.as_deref() {
            None | Some("bf16") => Ok(false),
            Some("e4m3_k32") => Ok(true),
            Some(other) => anyhow::bail!("unknown EXL3 input format {other}"),
        }
    }
    fn codebook(&self) -> Result<cuteafd_loader_io::Exl3Codebook> {
        use cuteafd_loader_io::Exl3Codebook;
        let book = Exl3Codebook::aot_codebook(self.codebook.as_deref(), self.exl3_slots.is_some())?;
        if book.is_fitq() { Exl3Codebook::fitq_export(self.fitq_abi)?; }
        Ok(book)
    }
    fn is_gated(&self) -> bool {
        !matches!(self.activation.as_deref(), Some("relu2" | "clamped_relu2"))
    }
    fn fc2_dtype(&self) -> Result<PartialFc2Dtype> {
        match self.fc2_dtype.as_deref() {
            None => Ok(PartialFc2Dtype::Fp16),
            Some("bf16") => {
                ensure!(
                    !self.is_gated()
                        && matches!(
                            self.codebook()?,
                            cuteafd_loader_io::Exl3Codebook::Mcg | cuteafd_loader_io::Exl3Codebook::Mul1
                        )
                        && !self.direct
                        && !self.row_addresses
                        && !self.wire_input()?
                        && self.activations.as_deref() != Some("a8"),
                    "EXL3 fc2_dtype=bf16 requires ungated packed A16 MCG/MUL1 export"
                );
                let fc2 = self.buffers.get("fc2")
                    .context("EXL3 fc2_dtype=bf16 manifest lacks fc2 buffer")?;
                let owner = self.buffers.get("rotation_gate")
                    .context("EXL3 fc2_dtype=bf16 manifest lacks rotation_gate owner")?;
                let expected_fc2_bytes = self.capacity
                    .checked_mul(self.top_k)
                    .and_then(|slots| slots.checked_mul(self.hidden))
                    .and_then(|elems| elems.checked_mul(2))
                    .context("EXL3 fc2_dtype=bf16 buffer size overflow")?;
                ensure!(
                    expected_fc2_bytes > 0
                        && fc2.dtype == "torch.bfloat16"
                        && fc2.allocation == "rotation_gate"
                        && !fc2.zero_on_create
                        && owner.dtype == "torch.float16"
                        && owner.allocation == "rotation_gate"
                        && !owner.zero_on_create
                        && fc2.bytes == expected_fc2_bytes
                        && fc2.bytes <= owner.bytes,
                    "EXL3 fc2_dtype=bf16 requires BF16 fc2 aliasing direct FP16 rotation_gate owner"
                );
                Ok(PartialFc2Dtype::Bf16)
            }
            Some("fp16") => anyhow::bail!("EXL3 export must omit default fp16 fc2_dtype"),
            Some(other) => anyhow::bail!("unknown EXL3 fc2_dtype {other}"),
        }
    }
    /// The owner buffers of a row-addressed program inside its live-row arena:
    /// (name, offset, live bytes, zero on create). Row- and route-scaled planes
    /// shrink with admitted rows.
    fn segment_buffers(&self, regions: &BTreeMap<String, (usize, usize)>) -> Result<Vec<(String, usize, usize, bool)>> {
        let mut owners = Vec::new();
        for (name, spec) in &self.buffers {
            if name != &spec.allocation || name == "input" { continue; }
            let (offset, bytes) = *regions.get(name).with_context(|| format!("EXL3 segment buffer {name} has no region"))?;
            ensure!(bytes <= spec.bytes, "EXL3 segment region {name} exceeds its compiled extent");
            owners.push((name.clone(), offset, bytes, spec.zero_on_create));
        }
        Ok(owners)
    }

    /// A MUL1 A8 export is of the one form the engine runs (#898): packed routes and BF16 rows in, and a core
    /// that only leaves rotated FC2 rows, so it binds, sizes and replies like its A16 sibling. Anything else
    /// is refused by name, never run as if it were that form.
    fn check_mul1_a8(&self) -> Result<()> {
        use cuteafd_loader_placement::plan::fitq_prefill;
        let codebook = self.codebook()?;
        if self.exl3_slots.is_some() { return Ok(()); }
        fitq_prefill::check_a8_form(&serde_json::json!({
            "codebook": self.codebook, "activations": self.activations, "a8_form": self.a8_form}))?;
        if codebook != cuteafd_loader_io::Exl3Codebook::Mul1 || self.activations.as_deref() != Some("a8") { return Ok(()); }
        ensure!(!self.direct && !self.row_addresses && !self.wire_input()? && self.is_gated()
            && self.fc2_dtype()? == PartialFc2Dtype::Fp16 && self.capacity > Exl3Prefill::DECODE_ROWS as usize
            && self.descriptor_rows.is_none_or(|rows| rows == 3) && matches!(self.output_dtype.as_str(), "fp32" | "bf16"),
            "a MUL1 A8 export must be a packed-route BF16-input prefill program above {} rows over ordinary weights",
            Exl3Prefill::DECODE_ROWS);
        ensure!(self.fitq_ws_a8.is_none(), "a MUL1 A8 export cannot carry a FITQ contract");
        let labels = self.objects.iter().map(|object| object.label.as_str()).collect::<Vec<_>>();
        let sums = |name: &String| matches!(name.as_str(), "output_ptr" | "down_svh_ptr" | "accum_shift");
        ensure!(labels == ["v41_exl3_core", "v41_exl3_sum"]
            && !self.objects[0].pointer_slots.iter().chain(&self.objects[0].scalar_slots).any(sums),
            "a MUL1 A8 export of the form {} must ship a core that leaves its FC2 rows and a separate top-k sum; \
             this one ships {labels:?}, its core taking {:?}", fitq_prefill::MUL1_A8_FORM,
            self.objects.first().map(|core| core.pointer_slots.iter().chain(&core.scalar_slots).filter(|name| sums(name)).collect::<Vec<_>>()));
        Ok(())
    }

    /// Shared-slab packing (`pack_exl3_shared_with_segment`) keeps only `"workspace"`
    /// disjoint from singleton scratch. Fail closed if a segments program declares any
    /// other `zero_on_create` buffer (owner or alias), so persistent zero-initialized
    /// state can never alias singleton buffers.
    fn validate_shared_segment_zeroed(&self) -> Result<()> {
        for (name, spec) in &self.buffers {
            if spec.zero_on_create {
                ensure!(
                    name == "workspace" && spec.allocation == "workspace",
                    "EXL3 shared segment slab reserves only \"workspace\" as zero_on_create, got \"{name}\" (allocation \"{}\")",
                    spec.allocation
                );
            }
        }
        Ok(())
    }

    /// The slot contract of a FITQ 2.0 slot-class binary (DESIGN-1053 1.4(i), section 3), validated
    /// against the rest of the export; `None` for an export without the record.
    fn slots(&self) -> Result<Option<SlotExport>> {
        use cuteafd_loader_io::formats::fitq2::slots::{SlotKernel, C6_MAX_ROWS};
        use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
        let Some(record) = &self.fitq2_slots else {
            ensure!(!self.ragged, "ragged expert width (#1537) requires a FITQ 2.0 slot-class export");
            ensure!(self.exl3_slots.is_some() || self.native_info_version != Some(cuteafd_ffi::SLOT_NATIVE_INFO_VERSION),
                "EXL3 native_info_version {} is the FITQ 2.0 slot ABI, but the export lacks its fitq2_slots record",
                cuteafd_ffi::SLOT_NATIVE_INFO_VERSION);
            return Ok(None);
        };
        let export = record.export(&self.bits, self.native_info_version, self.activations.as_deref(),
            self.fitq2_routed_layout.as_deref())?;
        let (kernel, prefill) = (export.kernel, export.kernel.prefill());
        ensure!(self.a8_decode == (kernel == SlotKernel::A8Decode)
            && self.fitq_ws_a8.is_some() == (kernel == SlotKernel::A8Prefill),
            "a FITQ 2.0 slot export of the {kernel:?} kernel carries another program's INT8 contract");
        ensure!(self.codebook.as_deref() == Some("fitq") && self.fitq_abi == Some(1)
            && self.descriptor_rows.is_none_or(|rows| rows == 3) && !self.direct && !self.row_addresses
            && !self.wire_input()? && self.warp_specialized == prefill && self.decode_capacity == Some(!prefill)
            && self.route_block == if prefill { 64 } else { 8 } && self.capacity > 0
            && prefill == (self.capacity > Exl3Prefill::DECODE_ROWS as usize)
            && matches!(self.output_dtype.as_str(), "fp32" | "bf16"),
            "a FITQ 2.0 slot export must be a packed-route BF16-input FITQ program with FP32 row scales: decode up to \
             {} rows with route block 8, warp-specialized prefill above with route block 64", Exl3Prefill::DECODE_ROWS);
        ensure!(kernel != SlotKernel::C6Decode || self.compute == Some([12, 0]) && self.is_gated()
            && self.capacity <= C6_MAX_ROWS as usize,
            "the C6 slot decode is a gated SM120 program of at most {C6_MAX_ROWS} rows");
        let labels = self.objects.iter().map(|object| object.label.as_str()).collect::<Vec<_>>();
        ensure!(labels == ["v41_exl3_core", "v41_exl3_sum"],
            "a FITQ 2.0 slot export ships its core and a separate top-k sum, got {labels:?}");
        let core_ptrs = &self.objects[0].pointer_slots;
        if self.ragged {
            ensure!(kernel != SlotKernel::C6Decode,
                "ragged expert width (#1537) runs the generic A16 decode kernel, not C6");
            ensure!(kernel != SlotKernel::A16Decode || export.tile_order == ExpertTileOrder::InputMajor,
                "ragged A16 decode (#1537) requires input_major tiles");
            ensure!(kernel != SlotKernel::A16Decode
                || self.tile.as_deref().is_some_and(|tile| tile.len() == 4 && tile[1] == 128),
                "ragged A16 decode (#1537) requires 128-neuron FC1 N tiles (tile[1] == 128)");
            ensure!(self.intermediate % 128 == 0 && (1..=RAGGED_MAX_BLOCKS).contains(&(self.intermediate / 128)),
                "ragged FITQ 2.0 slot export requires intermediate in 1..={RAGGED_MAX_BLOCKS} blocks of 128");
            let expected_ptrs = if kernel == SlotKernel::A8Prefill {
                cuteafd_ffi::SLOT_A8_PREFILL_CORE_POINTERS
            } else {
                cuteafd_ffi::SLOT_CORE_POINTERS
            } + cuteafd_ffi::SLOT_RAGGED_EXTRA_POINTERS;
            ensure!(
                core_ptrs.len() == expected_ptrs
                    && core_ptrs.iter().filter(|slot| slot.as_str() == "ragged_map_ptr").count() == 1
                    && core_ptrs.last().map(String::as_str) == Some("ragged_map_ptr"),
                "ragged FITQ 2.0 slot core must declare {expected_ptrs} pointer slots ending with ragged_map_ptr"
            );
        } else {
            ensure!(
                !core_ptrs.iter().any(|slot| slot.as_str() == "ragged_map_ptr"),
                "non-ragged FITQ 2.0 slot core unexpectedly declares ragged_map_ptr"
            );
        }
        Ok(Some(export))
    }

    /// Native A16 slots and routed INT8 decode both leave FC2 rows for a separate sum.
    fn check_slot_program(&self) -> Result<()> {
        if !self.a8_decode && self.exl3_slots.is_none() { return Ok(()); }
        if self.exl3_slots.is_some() {
            ensure!(self.a8_form.is_none() && self.fc2_dtype.is_none() && self.segment_geometry.is_none()
                && self.header_core.is_none() && self.header_sum.is_none()
                && self.descriptor_bits.unwrap_or(9) == (if self.experts > 512 { 10 } else { 9 })
                && matches!((self.compute, self.output_dtype.as_str()), (Some([12, 0]), "fp32") | (Some([12, 1]), "bf16"))
                && (!self.a8_decode || self.is_gated() && self.swiglu_limit == Some(10.0)),
                "native EXL3 slots require ordinary SM120 FP32 or SM121 BF16 programs");
        }
        let mut manifest = serde_json::json!({
            "activations": self.activations, "codebook": self.codebook, "capacity": self.capacity,
            "decode_capacity": self.decode_capacity, "direct": self.direct, "fitq_abi": self.fitq_abi,
            "bits": self.bits, "warp_specialized": self.warp_specialized, "row_addresses": self.row_addresses,
            "fitq2_slots": self.fitq2_slots, "exl3_slots": self.exl3_slots, "native_info_version": self.native_info_version,
            "fitq2_routed_layout": self.fitq2_routed_layout, "token_major_rotation": self.token_major_rotation,
            "decode_schedule": self.decode_schedule, "mul1_routed_decode": self.mul1_routed_decode,
            "requires_route_preparation": self.requires_route_preparation,
        });
        if self.a8_decode { manifest["a8_decode"] = true.into(); }
        if self.route_block != 8 { manifest["route_block"] = self.route_block.into(); }
        ensure!(cuteafd_loader_placement::plan::fitq_decode::manifest_a8_decode(&manifest)? == self.a8_decode
            && self.fitq_ws_a8.is_none() && !self.wire_input()? && self.descriptor_rows.is_none_or(|rows| rows == 3),
            "an EXL3 slot export carries another program's contract");
        let labels = self.objects.iter().map(|object| object.label.as_str()).collect::<Vec<_>>();
        ensure!(labels == ["v41_exl3_core", "v41_exl3_sum"],
            "an EXL3 slot export ships its core and a separate top-k sum, got {labels:?}");
        Ok(())
    }

    /// The FITQ WS A8 scratch contract of a FITQ `a8` export, validated against its
    /// own buffers; `None` for A16, for MUL1's A8 ([`Self::check_mul1_a8`]) and for the
    /// routed INT8 decode ([`Self::check_slot_program`]).
    fn fitq_ws_a8(&self) -> Result<Option<&super::fitq_ws_a8::Contract>> {
        match (self.activations.as_deref(), &self.fitq_ws_a8) {
            (None | Some("a16"), None) => Ok(None),
            (Some("a8"), None) if self.codebook()? == cuteafd_loader_io::Exl3Codebook::Mul1 => Ok(None),
            (Some("a8"), None) if self.a8_decode => Ok(None),
            (Some("a8"), Some(contract)) => {
                ensure!(self.slots()?.is_some(), "only a FITQ 2.0 slot export carries a FITQ WS A8 contract");
                ensure!(
                    self.is_gated() || !contract.shared_fc1_rotation,
                    "ungated FITQ WS A8 does not support shared_fc1_rotation"
                );
                ensure!(contract.broadcast_suh != contract.shared_fc1_rotation,
                    "FITQ WS A8 requires one SUH for every expert, as separate or shared FC1 rows, and refuses \
                     PerExpertGU");
                // Three forms. Separate rows with a separate sum are the RTX coordinator's programs. A Spark's core
                // finalizes the BF16 sums itself: over the shared row for gated experts (#830; SM120 only as a
                // loopback build), over separate rows for ungated ones, whose kernel has no shared row (#1477).
                if contract.shared_fc1_rotation {
                    ensure!(matches!(self.compute, Some([12, 0 | 1])) && self.output_dtype == "bf16",
                        "FITQ WS A8 with a shared FC1 row requires the Spark BF16 contract");
                } else if self.compute == Some([12, 1]) {
                    ensure!(!self.is_gated() && self.output_dtype == "bf16" && contract.in_kernel_finalize,
                        "FITQ WS A8 with separate FC1 rows on a Spark requires ungated experts and BF16 sums \
                         finalized in the core");
                } else {
                    ensure!(self.compute == Some([12, 0]) && self.output_dtype == "fp32"
                        && !contract.in_kernel_finalize,
                        "FITQ WS A8 with separate FC1 rows requires the SM120 FP32 contract");
                }
                contract.validate(self.intermediate, self.buffers.get("workspace")
                    .filter(|buffer| buffer.allocation == "workspace")
                    .map(|buffer| (buffer.bytes, buffer.zero_on_create, buffer.dtype.as_str())))?;
                Ok(Some(contract))
            }
            (activations, contract) => anyhow::bail!("EXL3 export activations {activations:?} disagree with its \
                FITQ WS A8 contract (present: {})", contract.is_some()),
        }
    }
    /// What a layer binding of this export launches for `epilogue`, and where the token
    /// output goes: the separate weighted sum (its `output_ptr` rebound per call), or the A8
    /// direct-reduce (core and sum both write the output).
    fn dispatch(&self, epilogue: Exl3Epilogue) -> Result<Dispatch> {
        ensure!(self.objects.first().is_some_and(|object| object.label == "v41_exl3_core"),
            "EXL3 object ordering mismatch");
        let a8 = self.fitq_ws_a8()?.is_some();
        ensure!(!a8 || epilogue == Exl3Epilogue::Sum, "FITQ WS A8 exports serve the weighted-sum epilogue only");
        let sum = epilogue == Exl3Epilogue::Sum;
        if sum {
            ensure!(self.objects.len() == 2 && self.objects[1].label == "v41_exl3_sum",
                "EXL3 object ordering mismatch");
        }
        let core_has_svh = self.objects[0].pointer_slots.iter().any(|name| name == "down_svh_ptr");
        let core_has_out = self.objects[0].pointer_slots.iter().any(|name| name == "output_ptr");
        if a8 {
            ensure!(core_has_svh && self.objects[0].scalar_slots.iter().any(|name| name == "accum_shift"),
                "FITQ WS A8 core lacks its down_svh_ptr or certified accum_shift");
        }
        ensure!(a8 || !(core_has_svh || core_has_out),
            "unexpected down_svh_ptr/output_ptr on an EXL3 core that leaves its FC2 rows");
        let output = |object: &Object, what: &str| object.pointer_slots.iter().position(|name| name == "output_ptr")
            .with_context(|| format!("EXL3 {what} lacks its output pointer slot"));
        Ok(Dispatch {
            sum,
            core_output_slot: if a8 { Some(output(&self.objects[0], "token-sum core")?) } else { None },
            output_slot: if sum { Some(output(&self.objects[1], "weighted sum")?) } else { None },
            down_svh: a8,
        })
    }
    /// SparkInfer's warp-specialized kernel decodes MUL1 K2.5 for prefill over ordinary weights and BF16 rows only
    /// (#898); decode, compact storage and everything else is the cooperative kernel. An export claiming more never
    /// loads.
    fn check_mul1_k2p5_kernel(&self) -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::EXL3_K2P5;
        if self.codebook()? == cuteafd_loader_io::Exl3Codebook::Mul1 && self.bits.contains(&EXL3_K2P5) {
            ensure!(!self.warp_specialized || (self.capacity > Exl3Prefill::DECODE_ROWS as usize && !self.direct
                && !self.row_addresses && !self.wire_input()? && self.descriptor_rows.is_none_or(|rows| rows == 3)),
                "a warp-specialized mul1 k2p5 (key 25) export must be a packed-route BF16-input prefill program above \
                 {} rows over ordinary weights", Exl3Prefill::DECODE_ROWS);
        }
        Ok(())
    }
    fn check_fitq2_layout(
        &self,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
        expected_compute: [i32; 2],
    ) -> Result<()> {
        let expected = super::fitq2::routed_layout_name(tile_order);
        ensure!(
            matches!(expected_compute, [12, 0 | 1]),
            "native FITQ 2.0 routed export requires SM120 or SM121 target device \
             (got compute={expected_compute:?})"
        );
        ensure!(
            self.codebook.as_deref() == Some("fitq") && self.fitq_abi == Some(1),
            "native FITQ 2.0 routed export requires codebook=\"fitq\" and fitq_abi == 1 \
             (got codebook={:?}, fitq_abi={:?})",
            self.codebook,
            self.fitq_abi
        );
        ensure!(
            self.fitq2_routed_layout.as_deref() == Some(expected),
            "native FITQ 2.0 routed export requires Option-C layout {expected:?}, got {:?}",
            self.fitq2_routed_layout
        );
        ensure!(
            self.compute == Some(expected_compute) && !self.row_addresses && !self.wire_input()?,
            "native FITQ 2.0 routed export requires non-segment BF16-core Option-C programs \
             matching device compute {expected_compute:?} (got compute={:?}, row_addresses={}, input_format={:?})",
            self.compute,
            self.row_addresses,
            self.input_format
        );
        Ok(())
    }
    fn validate_native_contract(&self) -> Result<()> {
        let slots = self.slots()?.is_some();
        ensure!(!self.codebook()?.is_fitq() || slots, "FITQ exports are slot-class programs; this one has decoder tiers {:?}",
            self.bits);
        self.check_mul1_k2p5_kernel()?;
        self.check_mul1_a8()?;
        self.check_slot_program()?;
        self.fitq_ws_a8()?;
        self.fc2_dtype()?;
        let legacy = self.descriptor_rows.is_none_or(|rows| rows == 3)
            && self.native_info_version.is_none_or(|version| version == 2);
        let compact = self.descriptor_rows == Some(7) && self.native_info_version == Some(3)
            && self.bits.len() == 2 && self.wire_input()? == self.row_addresses;
        if compact && self.row_addresses {
            ensure!(self.is_gated(), "compact EXL3 segments require gated MCG or MUL1 weights");
            self.segment_geometry()?;
        }
        ensure!(legacy || compact || slots || self.exl3_slots.is_some(), "EXL3 descriptor/version mismatch");
        Ok(())
    }
    fn tier_binding(&self, layout: &cuteafd_loader_placement::V41Exl3Residency, tier: usize)
        -> Result<(usize, usize, [usize; 3])> {
        Ok((tier, self.experts, *layout.projection_counts.get(tier).context("missing EXL3 projection counts")?))
    }

    /// Bind the export's own tiers over a legacy-layout layer: per tier its weight and row-scale
    /// regions and counts, descriptors and rotations strided by the sum of `tierN_num_experts`.
    fn bind_paired_tiers(
        &self,
        layout: &cuteafd_loader_placement::V41Exl3Residency,
        buffer: impl Fn(&str) -> Result<CuteafdDeviceBuffer>,
        pointers: &mut BTreeMap<String, CuteafdDeviceBuffer>,
        values: &mut BTreeMap<String, i32>,
    ) -> Result<()> {
        values.insert("route_num_experts".into(), i32::try_from(self.experts)?);
        values.insert("weight_num_experts".into(), i32::try_from(self.experts * layout.tiers.len())?);
        for tier in 0..self.bits.len() {
            // The mixed-trellis kernel strides descriptors and rotations by
            // the sum of tierN_num_experts. Bind the empty Ling decoder to
            // valid pointers with all extents zero, including its stride.
            let (source_tier, experts, counts) = self.tier_binding(layout, tier)?;
            for (field, source) in tier_weight_sources(layout.codebook, source_tier) {
                pointers.insert(format!("t{tier}_{field}_ptr"), buffer(&source)?);
            }
            for (name, value) in [
                ("num_experts", experts),
                ("fc2_experts", counts[2]),
                ("gate_experts", counts[0]),
                ("up_experts", counts[1]),
            ] {
                values.insert(format!("tier{tier}_{name}"), i32::try_from(value)?);
            }
        }
        Ok(())
    }

    fn validate_residency(&self, layout: &cuteafd_loader_placement::V41Exl3Residency,
        geometry: cuteafd_core::ExpertGeometry) -> Result<()> {
        self.validate_layout(layout, geometry, None)
    }

    fn validate_layout(&self, layout: &cuteafd_loader_placement::V41Exl3Residency,
        geometry: cuteafd_core::ExpertGeometry, pool: Option<&SparkPoolLayer>) -> Result<()> {
        ensure!(!layout.ergo_unit_major, "Ergo exact unit-major weights require the Ergo rank program, not the legacy EXL3 executor");
        let slots = self.check_fitq2_abi(layout)?;
        self.validate_native_contract()?;
        let fc2_dtype = self.fc2_dtype()?;
        if geometry.family() == Some("ergo") {
            ensure!(
                layout.ergo_spark_grouped
                    && layout.codebook == cuteafd_loader_io::Exl3Codebook::Mul1
                    && layout.tiers == [4, 5]
                    && layout.projection_counts == vec![[0, layout.experts, layout.experts], [0, 0, 0]]
                    && fc2_dtype == PartialFc2Dtype::Bf16
                    && !self.direct
                    && !self.row_addresses
                    && !self.wire_input()?
                    && self.descriptor_rows == Some(7)
                    && self.native_info_version == Some(3)
                    && layout.unit_map.is_some(),
                "Ergo EXL3 Spark grouped execution requires typed Ergo Spark grouped K4/MUL1 BF16-FC2 compact residency"
            );
        } else {
            ensure!(
                !layout.ergo_spark_grouped,
                "non-Ergo EXL3 execution refuses Ergo Spark grouped residency"
            );
            ensure!(
                fc2_dtype == PartialFc2Dtype::Fp16,
                "non-Ergo EXL3 execution requires default fp16 fc2_dtype"
            );
        }
        if geometry.fp32_combined_reply() {
            // Ordinary and row-addressed (merged-wave) programs alike.
            ensure!(self.output_dtype == "fp32" && !self.wire_input()?,
                "ERNIE EXL3 requires BF16 input and native FP32 output");
        } else {
            ensure!(!self.row_addresses || self.output_dtype == "bf16",
                "only FP32-reply families ship FP32 segments programs");
        }
        let codebook = self.codebook()?;
        ensure!(codebook == layout.codebook,
            "EXL3 export codebook ({}) differs from checkpoint ({})",
            codebook.marker(), layout.codebook.marker());
        if codebook.is_fitq() {
            for (tier, &bits) in layout.tiers.iter().enumerate() {
                for (_, source) in &tier_weight_sources(codebook, tier)[4..] {
                    let table = layout.buffers.iter().find(|buffer| &buffer.name == source)
                        .with_context(|| format!("FITQ EXL3 residency lacks its {source} row-scale table"))?;
                    fitq_q_unit_header(bits, table)?;
                }
            }
        }
        let rows = self.descriptor_rows.unwrap_or(3);
        ensure!(layout.unit_map.is_some() == (rows == 7),
            "EXL3 compact storage/native contract mismatch");
        let descriptor = layout.buffers.iter().find(|buffer| buffer.name == "descriptor_map")
            .context("EXL3 residency lacks descriptor map")?;
        if self.exl3_slots.is_some() {
            ensure!(!layout.partial_residency
                && layout.projection_counts.len() == layout.tiers.len()
                && codebook.accepts_native_tiers(&layout.tiers),
                "native {} slots require distinct ordinary tiers in the slot menu", codebook.marker());
            ensure!(!self.a8_decode || geometry.family() == Some("v41") && layout.tiers.len() == 2,
                "native MUL1 INT8 decode requires ordinary V4.1 tiers");
        } else if slots.is_none() {
            ensure!(self.bits == layout.tiers, "EXL3 export/residency geometry mismatch");
        }
        // Native slots keep the ordinary residency's E x T descriptor and rotation stride.
        // FITQ slot weights use one copy per expert (strided by real `layout.experts`, D10) and
        // allow a short EP group (`layout.experts + 1 == self.experts`) to bind against a program
        // compiled for the upper-limit count `self.experts`, while keeping `global_to_combined` at
        // `self.experts` entries with trailing `-1` for `route_pack`.
        let valid_experts = if slots.is_some() {
            (layout.experts == self.experts || layout.experts + 1 == self.experts)
                && (layout.experts <= 512) == (self.experts <= 512)
        } else {
            self.experts == layout.experts
        };
        let copies = if slots.is_some() { 1 } else { layout.tiers.len() };
        let desc_experts = if slots.is_some() { layout.experts } else { self.experts };
        let bytes = rows.checked_mul(desc_experts).and_then(|n| n.checked_mul(copies))
            .and_then(|n| n.checked_mul(4)).context("EXL3 descriptor extent overflow")?;
        ensure!(descriptor.bytes == bytes && descriptor.initial_words.len() == bytes / 4,
            "EXL3 resident descriptor extent mismatch");
        ensure!(self.hidden == geometry.hidden as usize
                && self.intermediate == layout.intermediate
                && valid_experts
                && self.swiglu_limit == geometry.swiglu_limit(),
            "EXL3 export/residency geometry mismatch");
        if slots.is_some() {
            let g2c = layout.buffers.iter().find(|buffer| buffer.name == "global_to_combined")
                .context("EXL3 slot residency lacks global_to_combined map")?;
            let g2c_bytes = self.experts.checked_mul(4).context("EXL3 global_to_combined extent overflow")?;
            ensure!(
                g2c.bytes == g2c_bytes
                    && g2c.initial_words.len() == self.experts
                    && g2c.initial_words[..layout.experts].iter().copied().eq(0..layout.experts as i32)
                    && g2c.initial_words[layout.experts..].iter().all(|&v| v == -1),
                "EXL3 slot residency global_to_combined disagrees with compiled={} real={}",
                self.experts,
                layout.experts
            );
        }
        ensure!(self.activation.as_deref().unwrap_or("silu") == geometry.activation().exl3_manifest_name(),
            "EXL3 export activation {:?} differs from the checkpoint's {:?}", self.activation, geometry.activation());
        if !self.is_gated() {
            ensure!(
                layout.buffers.iter().all(|buffer| buffer.name != "gate_suh")
                    && layout.projection_counts.iter().all(|counts| counts[0] == 0),
                "ungated EXL3 residency may not carry gate_suh or gate experts"
            );
        }
        let topk = if matches!(layout.layer, cuteafd_loader_placement::V41Exl3Layer::Dspark(_))
            && geometry.family() == Some("v41") { 3 } else { geometry.topk as usize };
        ensure!(self.top_k == topk, "EXL3 expert top-k mismatch");
        if slots.is_some() || self.exl3_slots.is_some() {
            let words = &descriptor.initial_words;
            validate_slot_descriptors(
                layout,
                self.is_gated(),
                words,
                layout.partial_residency,
                layout.resident_bitset.as_deref(),
                pool,
            )?;
            if self.ragged {
                use cuteafd_loader_io::formats::fitq2::slots::SlotKernel;
                use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
                // Whole and paged layers can bind the same workspace. The binding's
                // runs_ws_a8_prefill flag still gates each paged layer at launch.
                ensure!(!layout.partial_residency || !self.is_gated() && layout.world == 1
                    && slots.is_some_and(|export| export.tile_order == ExpertTileOrder::InputMajor
                        && matches!(export.kernel, SlotKernel::A8Decode | SlotKernel::A8Prefill)),
                    "partial compact FITQ requires ungated InputMajor TP1 INT8 decode or prefill");
                validate_ragged_map(layout, self.is_gated(), self.hidden, words)?;
            }
        }
        Ok(())
    }

    /// One resident layer's pointer and scalar bindings over the shared `workspace` pointers: its
    /// descriptor, rotation and sign tables, the epilogue's FC2 and output, and its tiers (the four
    /// ABI slots over `sentinel` for a slot-class binary, else the paired tiers). Ragged slot
    /// exports (#1537) additionally bind `"ragged_map_ptr"` from the resident `"ragged_map"` buffer.
    /// The FITQ WS A8 prefill adds its accumulator shift and FC2 input on top.
    fn layer_bindings(
        &self,
        epilogue: Exl3Epilogue,
        down_svh: bool,
        workspace: &BTreeMap<String, CuteafdDeviceBuffer>,
        layout: &cuteafd_loader_placement::V41Exl3Residency,
        buffer: impl Fn(&str) -> Result<CuteafdDeviceBuffer>,
        sentinel: Option<CuteafdDeviceBuffer>,
    ) -> Result<(BTreeMap<String, CuteafdDeviceBuffer>, BTreeMap<String, i32>)> {
        let mut pointers = workspace.clone();
        for (target, source) in [
            ("descriptor_map_ptr", "descriptor_map"),
            ("global_to_combined_ptr", "global_to_combined"),
            ("expert_map_ptr", "global_to_combined"),
            ("intermediate_rotations_ptr", "intermediate_rotations"),
            ("svh_ptr", "down_svh"),
        ] {
            pointers.insert(target.into(), buffer(source)?);
        }
        if self.ragged {
            pointers.insert("ragged_map_ptr".into(), buffer("ragged_map")?);
        } else {
            ensure!(
                !residency_is_ragged(layout) && buffer("ragged_map").is_err(),
                "non-ragged EXL3 export cannot bind layer {:?} carrying ragged_map",
                layout.layer
            );
            ensure!(
                self.objects
                    .iter()
                    .all(|object| !object.pointer_slots.iter().any(|slot| slot == "ragged_map_ptr")),
                "non-ragged EXL3 export unexpectedly declares ragged_map_ptr"
            );
        }
        bind_suh_pointers(self.is_gated(), &self.objects, &mut pointers, buffer("up_suh")?, buffer("gate_suh").ok())?;
        let mut pointers = layer_pointers(epilogue, &pointers)?;
        if down_svh {
            pointers.insert("down_svh_ptr".into(), buffer("down_svh")?);
        }
        let mut values = BTreeMap::from([
            ("active_m".into(), 1),
            // The native bridge caps this request to the smaller of export/current SM counts;
            // larger devices cannot expand it.
            ("grid_x".into(), i32::try_from(self.sms.checked_mul(self.blocks_per_sm)
                .context("EXL3 grid capacity overflow")?)?),
        ]);
        match sentinel {
            Some(guard) => bind_slot_tiers(self.experts, layout, buffer, guard, &mut pointers, &mut values)?,
            None => self.bind_paired_tiers(layout, buffer, &mut pointers, &mut values)?,
        }
        Ok((pointers, values))
    }

    /// Check the layer's storage against its program. Only FITQ slot programs
    /// use the single-copy descriptor stride and can bind ragged layers.
    fn check_fitq2_abi(&self, layout: &cuteafd_loader_placement::V41Exl3Residency) -> Result<Option<SlotExport>> {
        use cuteafd_loader_io::formats::exl3_storage::bits_tag;
        use cuteafd_loader_placement::formats::fitq2::Fitq2RoutedAbi;
        let codes = || layout.tiers.iter().map(|&code| bits_tag(code)).collect::<Vec<_>>().join(" + ");
        let slots = self.slots()?;
        let layout_ragged = residency_is_ragged(layout);
        match (slots, layout.fitq2_abi) {
            (Some(contract), Fitq2RoutedAbi::Slots) => {
                ensure!(layout.codebook == cuteafd_loader_io::Exl3Codebook::FitqF32,
                    "FITQ 2.0 slot exports bind FP32 row-scale FITQ weights");
                ensure!(
                    layout_ragged == self.ragged,
                    "{}",
                    if self.ragged {
                        format!(
                            "FITQ 2.0 ragged slot export cannot bind uniform layer {:?} (residency lacks ragged_map)",
                            layout.layer
                        )
                    } else {
                        format!(
                            "FITQ 2.0 uniform slot export cannot bind ragged layer {:?} \
                             (residency carries ragged_map; bind a ragged=true export)",
                            layout.layer
                        )
                    }
                );
                let menu = contract.kernel.menu(contract.class);
                ensure!((1..=cuteafd_loader_io::formats::fitq2::slots::SLOT_COUNT).contains(&layout.tiers.len())
                    && layout.tiers.iter().all(|code| menu.contains(code)),
                    "FITQ 2.0 layer {:?} codes ({}) do not lie in the slot class {} menu of this {:?} export; it needs \
                     the class {} binary", layout.layer, codes(),
                    contract.class.name(), contract.kernel, cuteafd_loader_io::formats::fitq2::slots::SlotClass::for_codes(
                        layout.tiers.iter().copied()).map_or("(none)", |class| class.name()));
                Ok(Some(contract))
            }
            (_, Fitq2RoutedAbi::NativeSlots) => {
                ensure!(self.exl3_slots.is_some() && slots.is_none() && !self.a8_decode
                    && !self.ragged && !layout_ragged,
                    "native EXL3 layer {:?} ({}) requires a standalone A16 slot program", layout.layer, codes());
                Ok(None)
            }
            (Some(contract), Fitq2RoutedAbi::Paired) => anyhow::bail!(
                "FITQ 2.0 slot class {} export cannot bind layer {:?}, which has the two-tier layout \
                 (E x T descriptors)", contract.class.name(), layout.layer),
            (None, Fitq2RoutedAbi::Slots) => anyhow::bail!(
                "FITQ 2.0 layer {:?} ({}) is laid out for the slot ABI (3 x E descriptors); only a slot-class \
                 export binds it", layout.layer, codes()),
            (None, Fitq2RoutedAbi::Paired) => {
                ensure!(
                    !self.ragged && !layout_ragged,
                    "ragged expert width (#1537) is supported only on the FITQ 2.0 slot ABI (layer {:?})",
                    layout.layer
                );
                Ok(None)
            }
        }
    }

    /// One capacity's private allocations in the order the executor makes them (owner name as
    /// [`Exl3WorkspaceLayout`] spells it after `capacity.<rows>.`, physical bytes): buffer-name
    /// ordered owners not served by the shared arena, the LUT, then a slot-class binary's
    /// absent-slot guard. The loader checks its allocations against this list, and the planner's
    /// layout lists the same owners.
    fn private_allocations(&self, epilogue: Exl3Epilogue, align: Exl3WorkspaceAlign, shared_arena: bool)
        -> Result<Vec<(String, usize)>> {
        let mut owners = Vec::new();
        for (name, spec) in &self.buffers {
            if name != &spec.allocation || !epilogue.allocates(name) || (shared_arena && !spec.zero_on_create) {
                continue;
            }
            let bytes = align.physical_bytes(name, spec.bytes.max(16) as u64)?;
            owners.push((format!("storage.{name}"), usize::try_from(bytes)?));
        }
        owners.push(("trellis_lut".into(), self.trellis_lut.bytes));
        if self.fitq2_slots.is_some() || self.exl3_slots.is_some() {
            owners.push(("slot_sentinel".into(), cuteafd_loader_io::formats::fitq2::slots::SLOT_SENTINEL_BYTES));
        }
        Ok(owners)
    }

    fn workspace_bytes(&self, format: Exl3InputFormat, epilogue: Exl3Epilogue) -> Result<usize> {
        let mut bytes = self.trellis_lut.bytes.max(16);
        if self.fitq2_slots.is_some() || self.exl3_slots.is_some() {
            bytes += cuteafd_loader_io::formats::fitq2::slots::SLOT_SENTINEL_BYTES;
        }
        for (name, buffer) in &self.buffers {
            if name == &buffer.allocation && epilogue.allocates(name) {
                bytes = bytes
                    .checked_add(buffer.bytes.max(16))
                    .context("EXL3 workspace budget overflow")?;
            }
        }
        if format == Exl3InputFormat::Fp8K32 && !self.wire_input()? {
            bytes = bytes
                .checked_add(
                    self.capacity
                        .checked_mul(self.hidden * 2)
                        .context("EXL3 wire workspace overflow")?,
                )
                .context("EXL3 workspace budget overflow")?;
        }
        Ok(bytes)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SharedWorkspaceError {
    #[error("shared EXL3 workspace device or serialized stream differs")]
    ExecutionOwner,
    #[error("shared EXL3 workspace has no compatible {name} allocation ({bytes} bytes, {dtype})")]
    Buffer { name: String, bytes: usize, dtype: String },
}

enum WorkspaceBacking<'a> {
    Separate(BTreeMap<String, DeviceAllocation<'a>>),
    Slab {
        slab: Rc<DeviceAllocation<'a>>,
        views: BTreeMap<String, CuteafdDeviceBuffer>,
    },
}

/// Mutually exclusive capacity specializations and opt-in weight sets reuse
/// mutable scratch. Kernel counters and LUT bindings remain independently owned.
pub struct Exl3Workspace<'a> {
    backing: WorkspaceBacking<'a>,
    dtypes: BTreeMap<String, String>,
    align: Exl3WorkspaceAlign,
    serial: Option<(i32, *mut c_void)>,
    output: Option<Rc<crate::shared::memory::device::Allocation<'a>>>,
}
impl<'a> Exl3Workspace<'a> {
    pub fn align(&self) -> Exl3WorkspaceAlign {
        self.align
    }

    #[cfg(test)]
    pub(super) fn empty() -> Rc<Self> {
        Rc::new(Self {
            backing: WorkspaceBacking::Separate(BTreeMap::new()),
            dtypes: BTreeMap::new(),
            align: Exl3WorkspaceAlign::Standard,
            serial: None,
            output: None,
        })
    }

    pub fn bytes(&self) -> usize {
        match &self.backing {
            WorkspaceBacking::Separate(allocations) => {
                allocations.values().map(|allocation| allocation.raw_buffer().bytes).sum()
            }
            WorkspaceBacking::Slab { slab, .. } => slab.raw_buffer().bytes,
        }
    }

    pub(super) fn views(&self) -> impl Iterator<Item = (&str, CuteafdDeviceBuffer)> + '_ {
        self.dtypes.keys().filter_map(|name| self.buffer(name).map(|view| (name.as_str(), view)))
    }

    pub fn buffer(&self, name: &str) -> Option<CuteafdDeviceBuffer> {
        match &self.backing {
            WorkspaceBacking::Separate(allocations) => allocations.get(name).map(|allocation| allocation.buffer),
            WorkspaceBacking::Slab { views, .. } => views.get(name).copied(),
        }
    }

    fn manifests(directories: &[PathBuf]) -> Result<Vec<serde_json::Value>> {
        directories.iter().map(|directory| -> Result<serde_json::Value> {
            Ok(serde_json::from_slice(&super::read_export_manifest_bytes(directory, None)?)?)
        }).collect()
    }
    fn layout(manifests: &[serde_json::Value], format: Exl3InputFormat,
        epilogue: Exl3Epilogue) -> Result<BTreeMap<String, (usize, String)>> {
        let physical = cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_manifests(
            manifests, format == Exl3InputFormat::Fp8K32, epilogue)?;
        let layout = physical.owners.into_iter().filter_map(|owner| {
            owner.name.strip_prefix("shared.").map(|name| {
                Ok((name.to_owned(), (usize::try_from(owner.bytes)?, owner.dtype.clone())))
            })
        }).collect::<Result<BTreeMap<_, _>>>()?;
        Ok(layout)
    }
    /// Total allocation payload for all specializations sharing one lane arena.
    pub fn plan(directories: &[PathBuf], format: Exl3InputFormat,
        epilogue: Exl3Epilogue) -> Result<usize> {
        Self::plan_with_align(directories, format, epilogue, Exl3WorkspaceAlign::Standard)
    }

    pub fn plan_with_align(
        directories: &[PathBuf],
        format: Exl3InputFormat,
        epilogue: Exl3Epilogue,
        align: Exl3WorkspaceAlign,
    ) -> Result<usize> {
        Self::plan_manifests_with_align(&Self::manifests(directories)?, format, epilogue, align)
    }

    /// Total allocation payload for all singleton specializations when their
    /// shared scratch (including `shared.wire`) shares one backing slab with a
    /// serialized merged-wave segment arena at `segment_rows`.
    pub fn plan_with_segment(directories: &[PathBuf], format: Exl3InputFormat,
        epilogue: Exl3Epilogue, segment_directory: &Path, segment_rows: u32) -> Result<usize> {
        let manifests = Self::manifests(directories)?;
        let physical = cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_manifests(
            &manifests, format == Exl3InputFormat::Fp8K32, epilogue)?;
        let geometry = Exl3Execution::segment_geometry_shared(segment_directory)?;
        let (seg_layout, seg_total) = geometry.named_layout(segment_rows)
            .context("EXL3 merged rows exceed the segments program")?;
        Ok(usize::try_from(physical.combined_with_segment(&seg_layout, seg_total)?)?)
    }

    /// [`Self::plan`] over manifests already read (authenticated bank bytes).
    pub fn plan_manifests(manifests: &[serde_json::Value], format: Exl3InputFormat,
        epilogue: Exl3Epilogue) -> Result<usize> {
        Self::plan_manifests_with_align(manifests, format, epilogue, Exl3WorkspaceAlign::Standard)
    }

    pub fn plan_manifests_with_align(
        manifests: &[serde_json::Value],
        format: Exl3InputFormat,
        epilogue: Exl3Epilogue,
        align: Exl3WorkspaceAlign,
    ) -> Result<usize> {
        Ok(usize::try_from(
            cuteafd_loader_placement::serving_capacity::exl3_workspace_bytes_with_align(
                manifests,
                format == Exl3InputFormat::Fp8K32,
                epilogue,
                align,
            )?,
        )?)
    }

    pub fn new(library: &'a NativeLibrary, directories: &[PathBuf],
        format: Exl3InputFormat, epilogue: Exl3Epilogue) -> Result<Rc<Self>> {
        Self::new_aligned(library, directories, format, epilogue, Exl3WorkspaceAlign::Standard)
    }

    pub fn new_aligned(
        library: &'a NativeLibrary,
        directories: &[PathBuf],
        format: Exl3InputFormat,
        epilogue: Exl3Epilogue,
        align: Exl3WorkspaceAlign,
    ) -> Result<Rc<Self>> {
        Self::with_manifests_aligned(library, &Self::manifests(directories)?, format, epilogue, align)
    }

    /// [`Self::new`] over manifests already read (authenticated bank bytes).
    pub fn with_manifests(library: &'a NativeLibrary, manifests: &[serde_json::Value],
        format: Exl3InputFormat, epilogue: Exl3Epilogue) -> Result<Rc<Self>> {
        Self::with_manifests_aligned(library, manifests, format, epilogue, Exl3WorkspaceAlign::Standard)
    }

    pub fn with_manifests_aligned(
        library: &'a NativeLibrary,
        manifests: &[serde_json::Value],
        format: Exl3InputFormat,
        epilogue: Exl3Epilogue,
        align: Exl3WorkspaceAlign,
    ) -> Result<Rc<Self>> {
        Self::allocate(library, Self::layout(manifests, format, epilogue)?, align)
    }

    /// Bytes of [`Self::for_packages`] and of the private storage of every package's executions. One package is
    /// [`Self::plan_with_align`].
    pub fn plan_packages(packages: &[Vec<PathBuf>], format: Exl3InputFormat, epilogue: Exl3Epilogue,
        align: Exl3WorkspaceAlign) -> Result<usize> {
        if let [directories] = packages { return Self::plan_with_align(directories, format, epilogue, align); }
        let manifests = packages.iter().map(|directories| Self::manifests(directories)).collect::<Result<Vec<_>>>()?;
        let manifests: Vec<&[serde_json::Value]> = manifests.iter().map(Vec::as_slice).collect();
        Ok(usize::try_from(cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_packages_with_align(
            &manifests, format == Exl3InputFormat::Fp8K32, epilogue, align)?.bytes()?)?)
    }

    /// One arena for the executions of several expert packages on one lane, each given as its capacities'
    /// directories: every shared buffer once, as wide as the widest package needs it. One package is
    /// [`Self::new_aligned`].
    pub fn for_packages(library: &'a NativeLibrary, packages: &[Vec<PathBuf>], format: Exl3InputFormat,
        epilogue: Exl3Epilogue, align: Exl3WorkspaceAlign) -> Result<Rc<Self>> {
        let mut widest = BTreeMap::<String, (usize, String)>::new();
        for directories in packages {
            for (name, (bytes, dtype)) in Self::layout(&Self::manifests(directories)?, format, epilogue)? {
                let shared = widest.entry(name.clone()).or_insert((0, dtype.clone()));
                ensure!(shared.1 == dtype, "expert packages share the scratch buffer {name} with conflicting dtypes");
                shared.0 = shared.0.max(bytes);
            }
        }
        Self::allocate(library, widest, align)
    }

    fn allocate(library: &'a NativeLibrary, layout: BTreeMap<String, (usize, String)>, align: Exl3WorkspaceAlign)
        -> Result<Rc<Self>> {
        let mut allocations = BTreeMap::new();
        let mut dtypes = BTreeMap::new();
        for (name, (bytes, dtype)) in layout {
            let tag = Tag::workspace("experts/exl3-shared-scratch");
            let alloc = if align.align_buffer(&name) {
                DeviceAllocation::aligned_64k(library, bytes, tag)?
            } else {
                DeviceAllocation::new(library, bytes, tag)?
            };
            allocations.insert(name.clone(), alloc);
            dtypes.insert(name, dtype);
        }
        Ok(Rc::new(Self {
            backing: WorkspaceBacking::Separate(allocations),
            dtypes,
            align,
            serial: None,
            output: None,
        }))
    }

    /// Allocate ONE device slab shared by singleton shared scratch (including
    /// `shared.wire`) and a serialized merged-wave segment arena at `segment_rows`.
    /// Singleton views pack strictly outside the segment arena's `"workspace"`
    /// (`zero_on_create`) region via `pack_exl3_shared_with_segment`.
    pub fn with_segment_slab(
        library: &'a NativeLibrary,
        directories: &[PathBuf],
        format: Exl3InputFormat,
        epilogue: Exl3Epilogue,
        segment_directory: &Path,
        segment_rows: u32,
    ) -> Result<(Rc<Self>, Rc<DeviceAllocation<'a>>)> {
        let manifests = Self::manifests(directories)?;
        let shared = Self::layout(&manifests, format, epilogue)?;
        let geometry = Exl3Execution::segment_geometry_shared(segment_directory)?;
        let (seg_layout, seg_total) = geometry.named_layout(segment_rows)
            .context("EXL3 merged rows exceed the segments program")?;
        let regions: Vec<(&str, u64)> = shared
            .iter()
            .map(|(name, &(bytes, _))| (name.as_str(), bytes as u64))
            .collect();
        let (offsets, slab_bytes) = cuteafd_core::spark_executions::pack_exl3_shared_with_segment(
            &seg_layout, seg_total, &regions)
            .context("EXL3 shared scratch / segment arena packing overflow")?;
        let slab = Rc::new(DeviceAllocation::new(library, usize::try_from(slab_bytes)?,
            Tag::workspace("experts/exl3-segment-arena"))?);
        ensure!(slab.buffer.ptr as usize % 256 == 0, "EXL3 segment arena must be 256-byte aligned");
        let mut views = BTreeMap::new();
        let mut dtypes = BTreeMap::new();
        for ((name, (bytes, dtype)), offset) in shared.into_iter().zip(offsets) {
            let offset = usize::try_from(offset)?;
            ensure!(offset.checked_add(bytes).is_some_and(|end| end <= slab.buffer.bytes),
                "EXL3 shared scratch view exceeds backing segment slab");
            let view = CuteafdDeviceBuffer {
                ptr: slab.buffer.ptr.cast::<u8>().wrapping_add(offset).cast(),
                bytes,
                ..slab.buffer
            };
            views.insert(name.clone(), view);
            dtypes.insert(name, dtype);
        }
        let workspace = Rc::new(Self {
            backing: WorkspaceBacking::Slab { slab: slab.clone(), views },
            dtypes,
            align: Exl3WorkspaceAlign::Standard,
            serial: None,
            output: None,
        });
        Ok((workspace, slab))
    }

    /// One opt-in target/draft execution owner. Weight sets stay independent;
    /// scratch and output are shared only on this device's serialized stream.
    pub fn serial(library: &'a NativeLibrary, directories: &[PathBuf],
        format: Exl3InputFormat, epilogue: Exl3Epilogue, stream: *mut c_void, output_bytes: usize) -> Result<Rc<Self>> {
        let mut arena = Self::new(library, directories, format, epilogue)?;
        let unique = Rc::get_mut(&mut arena).context("unpublished EXL3 workspace")?;
        let device = library.cuda_get_device()?;
        ensure!(!stream.is_null() && output_bytes > 0, "shared EXL3 serial owner needs a stream and output");
        unique.serial = Some((device, stream));
        unique.output = Some(Rc::new(crate::shared::memory::device::Allocation::new(
            crate::shared::memory::device::Device { library, id: device }, output_bytes,
            Tag::workspace("experts/exl3-serial-output"))?));
        Ok(arena)
    }

    pub fn serial_output(&self, library: &NativeLibrary, stream: *mut c_void, bytes: usize)
        -> Result<crate::shared::memory::device::Allocation<'a>> {
        if self.serial != Some((library.cuda_get_device()?, stream)) {
            return Err(SharedWorkspaceError::ExecutionOwner.into());
        }
        let output = self.output.as_ref().context("EXL3 serial output is absent")?;
        if output.buffer.bytes < bytes {
            return Err(SharedWorkspaceError::Buffer { name: "serial output".into(), bytes, dtype: "bytes".into() }.into());
        }
        crate::shared::memory::device::Allocation::view(output, 0, bytes)
    }

    fn validate_stream(&self, device: i32, stream: *mut c_void) -> Result<()> {
        if self.serial.is_some_and(|owner| owner != (device, stream)) {
            return Err(SharedWorkspaceError::ExecutionOwner.into());
        }
        Ok(())
    }
}

/// The resident buffers behind one tier's weight pointer fields. The
/// `w13_global`/`w2_global` slots take FP32 unit scales for MCG/MUL1 and the
/// tier's native `fitq_srow` tables for FITQ (the kernel applies srow * unit/2).
fn tier_weight_sources(codebook: cuteafd_loader_io::Exl3Codebook, tier: usize) -> [(&'static str, String); 6] {
    let (w13_global, w2_global) = match codebook {
        cuteafd_loader_io::Exl3Codebook::FitqF32 => (format!("tier{tier}_w13_srow"), format!("tier{tier}_w2_srow")),
        cuteafd_loader_io::Exl3Codebook::Mcg | cuteafd_loader_io::Exl3Codebook::Mul1 => ("unit_scales".into(), "unit_scales".into()),
    };
    [
        ("w13", format!("tier{tier}_w13")),
        ("w2", format!("tier{tier}_w2")),
        ("w13_scales", "dummy_scales".into()),
        ("w2_scales", "dummy_scales".into()),
        ("w13_global", w13_global),
        ("w2_global", w2_global),
    ]
}

/// The last word of the 16-byte header must match this code's canonical half-unit.
pub(super) fn fitq_q_unit_header(bits: usize, table: &cuteafd_loader_placement::V41Exl3ResidentBuffer) -> Result<()> {
    let header = cuteafd_loader_io::formats::exl3_storage::fitq_srow_header_bytes(bits);
    if header == 0 {
        ensure!(table.initial_words.is_empty(), "FITQ row-scale table {} carries initial words", table.name);
        return Ok(());
    }
    let expected = cuteafd_loader_io::formats::exl3_storage::fitq_fixed_factor(bits)
        .context("missing FITQ unit factor")?;
    ensure!(table.bytes > header && table.initial_words == [0, 0, 0, expected as i32],
        "FITQ Q row-scale table {} lacks its canonical unit header for tier {bits}", table.name);
    Ok(())
}

/// A FITQ tier's row-scale table as its kernels bind it: the first row, past a Q tier's unit header
/// (the kernels read `fp32(unit) / 2` from the 4 bytes before it).
fn fitq_row_scale_rows(bits: usize, table: CuteafdDeviceBuffer) -> Result<CuteafdDeviceBuffer> {
    let header = cuteafd_loader_io::formats::exl3_storage::fitq_srow_header_bytes(bits);
    let bytes = table.bytes.checked_sub(header).context("FITQ row-scale table is shorter than its unit header")?;
    Ok(CuteafdDeviceBuffer { ptr: table.ptr.cast::<u8>().wrapping_add(header).cast(), bytes, ..table })
}

/// Bind per-layer rotation pointers according to the manifest's gatedness:
/// gated exports require resident `gate_suh`, whereas ungated (`relu2`)
/// residencies omit `gate_suh` cleanly and only bind an inert `gate_suh_ptr`
/// slot if the compiled object declares one in `pointer_slots`.
fn bind_suh_pointers(
    gated: bool,
    objects: &[Object],
    pointers: &mut BTreeMap<String, CuteafdDeviceBuffer>,
    up_suh: CuteafdDeviceBuffer,
    gate_suh: Option<CuteafdDeviceBuffer>,
) -> Result<()> {
    pointers.insert("up_suh_ptr".into(), up_suh);
    if gated {
        pointers.insert(
            "gate_suh_ptr".into(),
            gate_suh.context("missing EXL3 device buffer gate_suh")?,
        );
    } else {
        ensure!(
            gate_suh.is_none(),
            "ungated EXL3 residency unexpectedly contains gate_suh"
        );
        if objects
            .iter()
            .any(|object| object.pointer_slots.iter().any(|slot| slot == "gate_suh_ptr"))
        {
            pointers.insert("gate_suh_ptr".into(), up_suh);
        }
    }
    Ok(())
}

/// Bind the per-layer pointers an epilogue's objects read: the sum object is
/// the only reader of the weighted-sum `output` owner, so a partial-reply
/// family neither allocates nor binds it.
fn layer_pointers(
    epilogue: Exl3Epilogue,
    pointers: &BTreeMap<String, CuteafdDeviceBuffer>,
) -> Result<BTreeMap<String, CuteafdDeviceBuffer>> {
    let mut bound = pointers.clone();
    bound.insert(
        "fc2_ptr".into(),
        *pointers.get("fc2").context("missing EXL3 FC2 workspace")?,
    );
    if epilogue == Exl3Epilogue::Sum {
        bound.insert(
            "output_ptr".into(),
            *pointers
                .get("output")
                .context("missing EXL3 output workspace")?,
        );
    }
    Ok(bound)
}

/// Where the sum reads: an INT8 core that does not finalize leaves its rows in the workspace, not in `fc2`.
fn bind_sum_input(contract: &super::fitq_ws_a8::Contract, pointers: &mut BTreeMap<String, CuteafdDeviceBuffer>) -> Result<()> {
    if contract.in_kernel_finalize { return Ok(()); }
    let workspace = *pointers.get("workspace").context("missing FITQ WS A8 workspace")?;
    let offset = super::fitq_ws_a8::SUM_INPUT_OFFSET;
    pointers.insert("fc2_ptr".into(), CuteafdDeviceBuffer {
        ptr: workspace.ptr.cast::<u8>().wrapping_add(offset).cast(),
        bytes: workspace.bytes - offset, ..workspace });
    Ok(())
}

/// The shared guard every absent slot binds: 64 bytes, 128-byte aligned, zero except the fp32 Q
/// unit header in bytes 12..16 (`slot_sentinel`), so `guard + 16` reads a valid header.
fn slot_sentinel(library: &NativeLibrary) -> Result<DeviceAllocation<'_>> {
    use cuteafd_loader_io::formats::fitq2::slots::{SLOT_SENTINEL_ALIGN, SLOT_SENTINEL_BYTES, SLOT_SENTINEL_UNIT_BITS};
    let guard = DeviceAllocation::new(library, SLOT_SENTINEL_BYTES, Tag::weights("experts/fitq2-slot-sentinel"))?;
    ensure!(guard.buffer.ptr as usize % SLOT_SENTINEL_ALIGN == 0, "FITQ 2.0 slot sentinel must be 128-byte aligned");
    let mut words = [0u32; SLOT_SENTINEL_BYTES / 4];
    words[3] = SLOT_SENTINEL_UNIT_BITS;
    library.copy_h2d(guard.buffer, &words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>())?;
    Ok(guard)
}

fn slot_stride(layout: &cuteafd_loader_placement::V41Exl3Residency) -> Result<usize> {
    let copies = if layout.codebook.is_fitq() { 1 } else { layout.tiers.len() };
    layout.experts.checked_mul(copies).context("EXL3 slot stride overflow")
}

/// Bind all four ABI slots of one slot-ABI layer (DESIGN-1053 1.4(i)): resident slots `0..k` take
/// the layer's tier regions, counts and marker; absent slots `k..4` take the shared `sentinel`
/// (row-scale pointers past its header), code 0 and zero counts. Descriptors, rotations and the
/// top-k sum share the residency's stride (`layout.experts` for FITQ slots — either equal to
/// `compiled_experts` or `compiled_experts - 1` for a short EP group — and `layout.experts x T`
/// for ordinary tiers).
fn bind_slot_tiers(
    compiled_experts: usize,
    layout: &cuteafd_loader_placement::V41Exl3Residency,
    buffer: impl Fn(&str) -> Result<CuteafdDeviceBuffer>,
    sentinel: CuteafdDeviceBuffer,
    pointers: &mut BTreeMap<String, CuteafdDeviceBuffer>,
    values: &mut BTreeMap<String, i32>,
) -> Result<()> {
    use cuteafd_loader_io::formats::fitq2::slots::{SLOT_ABSENT_CODE, SLOT_COUNT};
    let k = layout.tiers.len();
    let valid_experts = (layout.experts == compiled_experts || layout.experts + 1 == compiled_experts)
        && (layout.experts <= 512) == (compiled_experts <= 512);
    ensure!((1..=SLOT_COUNT).contains(&k) && layout.projection_counts.len() == k && valid_experts,
        "FITQ 2.0 slot layer {:?} binds 1..={SLOT_COUNT} slots over {compiled_experts} (or short {}) experts, got {k} tiers, {} count \
         triples and {} experts", layout.layer, compiled_experts.saturating_sub(1), layout.projection_counts.len(), layout.experts);
    let header = cuteafd_loader_io::formats::exl3_storage::FITQ_Q_SROW_HEADER_BYTES;
    let rows = CuteafdDeviceBuffer {
        ptr: sentinel.ptr.cast::<u8>().wrapping_add(header).cast(),
        bytes: sentinel.bytes.checked_sub(header).context("FITQ 2.0 slot sentinel is shorter than its header")?,
        ..sentinel
    };
    // The decode core indexes descriptors and rotations by total_experts. The sum uses
    // weight_num_experts for that same stride. Only the route map always has E entries.
    let stride = i32::try_from(slot_stride(layout)?)?;
    let route_experts = i32::try_from(layout.experts)?;
    for (name, value) in [
        ("total_experts", stride),
        ("route_num_experts", route_experts),
        ("weight_num_experts", stride),
    ] {
        values.insert(name.into(), value);
    }
    for slot in 0..SLOT_COUNT {
        let (code, counts) = match layout.tiers.get(slot) {
            Some(&code) => {
                for (field, source) in tier_weight_sources(layout.codebook, slot) {
                    let mut bound = buffer(&source)?;
                    if layout.codebook.is_fitq() && field.ends_with("_global") {
                        bound = fitq_row_scale_rows(code, bound)?;
                    }
                    pointers.insert(format!("t{slot}_{field}_ptr"), bound);
                }
                (code, layout.projection_counts[slot])
            }
            None => {
                for field in ["w13", "w2", "w13_scales", "w2_scales"] {
                    pointers.insert(format!("t{slot}_{field}_ptr"), sentinel);
                }
                for field in ["w13_global", "w2_global"] {
                    pointers.insert(format!("t{slot}_{field}_ptr"), rows);
                }
                (SLOT_ABSENT_CODE, [0; 3])
            }
        };
        values.insert(format!("tier{slot}_code"), i32::try_from(code)?);
        for (name, value) in [("gate_experts", counts[0]), ("up_experts", counts[1]), ("fc2_experts", counts[2])] {
            values.insert(format!("tier{slot}_{name}"), i32::try_from(value)?);
        }
    }
    Ok(())
}

/// The host checks of DESIGN-1053 1.4(i) and #1520 Step 2 on one slot-ABI layer:
/// - When `partial_residency == false` (all v10 whole layers): strict full-coverage validation
///   unchanged — every expert in every used row (`gate` when gated, `up`, `down`) must map to
///   `slot < k`, `local < count`, covering every local of each `(row, slot)` exactly once; an
///   ungated gate row is all `-1`.
/// - When `partial_residency == true` (#1520 Step 2): allows `-1` cold entries (rejecting `< -1`)
///   while strictly enforcing `resident_mask` agreement (no stray trailing bits), cross-projection
///   agreement across all required planar projections (`gate`/`up`/`down`), per-pool local capacity
///   bounds (`< 512`), uniqueness across live slots, and expert-indexed rotation buffer bounds.
/// Fails closed naming the slot, projection, buffer, or entry.
pub(crate) fn validate_slot_layer(
    layout: &cuteafd_loader_placement::V41Exl3Residency,
    gated: bool,
    descriptor: &[i32],
    partial_residency: bool,
    resident_mask: Option<&[u64]>,
) -> Result<()> {
    validate_slot_descriptors(layout, gated, descriptor, partial_residency, resident_mask, None)
}

fn validate_slot_descriptors(
    layout: &cuteafd_loader_placement::V41Exl3Residency,
    gated: bool,
    descriptor: &[i32],
    partial_residency: bool,
    resident_mask: Option<&[u64]>,
    pool: Option<&SparkPoolLayer>,
) -> Result<()> {
    let (k, experts) = (layout.tiers.len(), layout.experts);
    let capped = partial_residency && pool.is_some();
    if let Some(layer) = pool {
        ensure!(!gated && layout.ep_groups == 1 && layout.ep_rank == 0 && layout.total_experts == experts
            && partial_residency == resident_mask.is_some()
            && (!partial_residency || !layer.is_ragged() && resident_mask == Some(layer.resident().as_slice()))
            && descriptor == layer.descriptor_map(),
            "FITQ Spark descriptor or mask differs from sealed pool");
    }
    let bits = if experts <= 512 { 9 } else { 10 };
    let limit = 1usize << bits;
    // The 511-entry card cache bound does not apply to packed Spark shards.
    let pool_cap_limit = if partial_residency && !capped { 511usize } else { limit };
    ensure!(
        layout.projection_counts.len() == k,
        "FITQ 2.0 slot layer {:?}: {k} codes but {} count triples",
        layout.layer,
        layout.projection_counts.len()
    );
    let mut kinds = std::collections::BTreeSet::new();
    for (slot, (&code, counts)) in layout.tiers.iter().zip(&layout.projection_counts).enumerate() {
        ensure!(
            code != cuteafd_loader_io::formats::fitq2::slots::SLOT_ABSENT_CODE && kinds.insert(code),
            "FITQ 2.0 slot layer {:?}: slot {slot} code {code} is absent or repeats",
            layout.layer
        );
        ensure!(
            counts.iter().all(|&count| count <= pool_cap_limit)
                // Only a sealed partial Spark keeps its full FITQ menu when a tier goes cold.
                && (!layout.codebook.is_fitq() || capped || counts.iter().any(|&count| count > 0))
                && (gated || counts[0] == 0),
            "FITQ 2.0 slot layer {:?}: slot {slot} counts {counts:?} (gated {gated}, limit {pool_cap_limit})",
            layout.layer
        );
    }
    let stride = slot_stride(layout)?;
    let words = stride.checked_mul(3).context("EXL3 slot descriptor size overflow")?;
    ensure!(stride >= experts && descriptor.len() == words,
        "EXL3 slot layer {:?}: descriptor holds {} words, expected 3 x {} = {words}",
        layout.layer, descriptor.len(), if layout.codebook.is_fitq() { "E" } else { "E x T" });

    if partial_residency {
        let mask = resident_mask.with_context(|| {
            format!(
                "FITQ 2.0 partial-residency slot layer {:?}: requires resident_mask",
                layout.layer
            )
        })?;
        let expected_words = cuteafd_core::expert_cache::resident_bitset_words(experts);
        ensure!(
            mask.len() == expected_words,
            "FITQ 2.0 partial-residency slot layer {:?}: resident_mask has {} words, expected {expected_words}",
            layout.layer,
            mask.len()
        );
        let rem = experts % 64;
        if rem != 0 {
            let stray = mask[expected_words - 1] & !((1u64 << rem) - 1);
            ensure!(
                stray == 0,
                "FITQ 2.0 partial-residency slot layer {:?}: resident_mask has stray bits 0x{stray:016x} past E = {experts}",
                layout.layer
            );
        }
        // Validate expert-indexed rotation buffer bounds (v1 keeps all E rotation rows).
        let find_buf = |name: &str| {
            layout
                .buffers
                .iter()
                .find(|b| b.name == name)
                .with_context(|| {
                    format!(
                        "FITQ 2.0 partial-residency slot layer {:?}: missing rotation buffer {name}",
                        layout.layer
                    )
                })
        };
        let up_suh = find_buf("up_suh")?;
        let down_svh = find_buf("down_svh")?;
        let inter_rot = find_buf("intermediate_rotations")?;
        let suh_row_divisor = experts
            .checked_mul(2)
            .context("FITQ 2.0 rotation divisor overflow")?;
        ensure!(
            up_suh.bytes > 0
                && up_suh.bytes % suh_row_divisor == 0
                && (up_suh.bytes / suh_row_divisor) % 16 == 0,
            "FITQ 2.0 partial-residency slot layer {:?}: up_suh rotation bytes {} invalid for E = {experts}",
            layout.layer,
            up_suh.bytes
        );
        ensure!(
            down_svh.bytes == up_suh.bytes,
            "FITQ 2.0 partial-residency slot layer {:?}: down_svh rotation bytes {} != up_suh {}",
            layout.layer,
            down_svh.bytes,
            up_suh.bytes
        );
        if gated {
            let gate_suh = find_buf("gate_suh")?;
            ensure!(
                gate_suh.bytes == up_suh.bytes,
                "FITQ 2.0 partial-residency slot layer {:?}: gate_suh rotation bytes {} != up_suh {}",
                layout.layer,
                gate_suh.bytes,
                up_suh.bytes
            );
        } else {
            ensure!(
                layout.buffers.iter().all(|b| b.name != "gate_suh"),
                "FITQ 2.0 partial-residency slot layer {:?}: ungated layer must not carry gate_suh",
                layout.layer
            );
        }
        let kinds_len = if gated { 3usize } else { 2usize };
        let expected_inter_bytes = experts
            .checked_mul(layout.intermediate)
            .and_then(|v| v.checked_mul(kinds_len))
            .and_then(|v| v.checked_mul(2))
            .context("FITQ 2.0 intermediate_rotations extent overflow")?;
        ensure!(
            inter_rot.bytes >= expected_inter_bytes && expected_inter_bytes > 0,
            "FITQ 2.0 partial-residency slot layer {:?}: intermediate_rotations bytes {} < required {expected_inter_bytes}",
            layout.layer,
            inter_rot.bytes
        );
    }

    let mask_bit = |expert: usize| -> bool {
        resident_mask
            .map(|mask| (mask[expert / 64] >> (expert % 64)) & 1 != 0)
            .unwrap_or(true)
    };

    for (row, name) in ["gate", "up", "down"].into_iter().enumerate() {
        let entries = &descriptor[row * stride..row * stride + experts];
        if row == 0 && !gated {
            if let Some(expert) = entries.iter().position(|&word| word != -1) {
                anyhow::bail!(
                    "FITQ 2.0 slot layer {:?}: ungated gate row must be -1, expert {expert} holds {}",
                    layout.layer,
                    entries[expert]
                );
            }
            continue;
        }
        let mut seen = vec![vec![false; limit]; k];
        for (expert, &word) in entries.iter().enumerate() {
            if partial_residency {
                let expected_resident = mask_bit(expert);
                if word == -1 {
                    ensure!(
                        !expected_resident,
                        "FITQ 2.0 partial-residency slot layer {:?}: resident mask marks expert {expert} resident, but {name} projection is cold (-1)",
                        layout.layer
                    );
                    continue;
                }
                ensure!(
                    word >= 0,
                    "FITQ 2.0 partial-residency slot layer {:?}: {name} descriptor of expert {expert} has invalid negative word {word}",
                    layout.layer
                );
                ensure!(
                    expected_resident,
                    "FITQ 2.0 partial-residency slot layer {:?}: resident mask marks expert {expert} cold, but {name} descriptor holds live word {word}",
                    layout.layer
                );
            } else {
                ensure!(
                    word >= 0,
                    "FITQ 2.0 slot layer {:?}: {name} descriptor of expert {expert} is {word} \
                     (every expert is resident)",
                    layout.layer
                );
            }
            let (slot, local) = ((word as usize) >> bits, (word as usize) & (limit - 1));
            ensure!(
                slot < k,
                "FITQ 2.0 slot layer {:?}: {name} descriptor of expert {expert} names slot {slot} \
                 >= k = {k}",
                layout.layer
            );
            ensure!(
                !partial_residency || capped || local < 512,
                "FITQ 2.0 partial-residency slot layer {:?}: {name} descriptor of expert {expert}: local {local} >= 512",
                layout.layer
            );
            ensure!(
                local < layout.projection_counts[slot][row],
                "FITQ 2.0 slot layer {:?}: {name} descriptor of expert {expert}: local {local} >= slot {slot} count {}",
                layout.layer,
                layout.projection_counts[slot][row]
            );
            ensure!(
                !std::mem::replace(&mut seen[slot][local], true),
                "FITQ 2.0 slot layer {:?}: {name} descriptor of expert {expert}: slot {slot} local {local} repeats",
                layout.layer
            );
        }
        // Capped Spark slots are tightly packed. Unlike an online card cache,
        // no staging spare occupies one of these tier-local payload slots.
        if !partial_residency || capped {
            for (slot, seen) in seen.iter().enumerate() {
                let named = seen.iter().filter(|&&used| used).count();
                ensure!(
                    named == layout.projection_counts[slot][row],
                    "FITQ 2.0 slot layer {:?}: slot {slot} {name} count {} but the descriptor names {named} experts",
                    layout.layer,
                    layout.projection_counts[slot][row]
                );
            }
        }
    }
    Ok(())
}

/// Host validation of a ragged slot layer's `ragged_map` (`int32[3 * E]`, `KERNEL-DESIGN.md` §2
/// & SparkInfer `fitq2_slots.py::ragged_map_words` / `_validate_ragged_tier_storage`) and its
/// resident per-slot storage extents (`tierN_{w13,w2,w13_srow,w2_srow}`).
/// `descriptor` must already have passed [`validate_slot_layer`] before the online cache removes its staging slots.
pub(crate) fn validate_ragged_map(
    layout: &cuteafd_loader_placement::V41Exl3Residency,
    gated: bool,
    hidden: usize,
    descriptor: &[i32],
) -> Result<()> {
    use cuteafd_loader_io::formats::exl3_storage::{fitq_routed_code, fitq_srow_header_bytes, tile_bytes};
    const EMPTY_REGION_STUB_BYTES: usize = 16;

    let experts = layout.experts;
    let k = layout.tiers.len();
    let bits = if experts <= 512 { 9 } else { 10 };
    let local_mask = (1usize << bits) - 1;
    ensure!(
        hidden > 0 && hidden % 16 == 0,
        "FITQ 2.0 ragged slot layer {:?}: invalid hidden {hidden} (expected positive multiple of 16)",
        layout.layer
    );
    ensure!(
        layout.projection_counts.len() == k,
        "FITQ 2.0 ragged slot layer {:?}: {k} tiers but {} count triples",
        layout.layer,
        layout.projection_counts.len()
    );
    ensure!(
        layout.intermediate % 128 == 0 && (1..=RAGGED_MAX_BLOCKS).contains(&(layout.intermediate / 128)),
        "FITQ 2.0 ragged slot layer {:?}: invalid intermediate {} (expected 1..={RAGGED_MAX_BLOCKS} blocks of 128)",
        layout.layer,
        layout.intermediate
    );
    let max_blocks = layout.intermediate / 128;
    let map = layout
        .buffers
        .iter()
        .find(|buffer| buffer.name == "ragged_map")
        .with_context(|| format!("FITQ 2.0 ragged slot layer {:?}: lacks ragged_map buffer", layout.layer))?;
    let expected_words = 3usize.checked_mul(experts).context("FITQ 2.0 ragged_map extent overflow")?;
    let expected_bytes = expected_words.checked_mul(4).context("FITQ 2.0 ragged_map byte overflow")?;
    ensure!(
        map.bytes == expected_bytes && map.initial_words.len() == expected_words,
        "FITQ 2.0 ragged slot layer {:?}: ragged_map holds {} bytes / {} words, expected {expected_bytes} bytes / {expected_words} words",
        layout.layer,
        map.bytes,
        map.initial_words.len()
    );
    ensure!(descriptor.len() == expected_words, "FITQ ragged descriptor extent mismatch");
    ensure!(!layout.partial_residency || layout.world == 1 && !gated, "compact cache requires ungated TP1");
    let words = &map.initial_words;
    if !gated {
        if let Some(expert) = words[..experts].iter().position(|&word| word != 0) {
            anyhow::bail!(
                "FITQ 2.0 ragged slot layer {:?}: ungated ragged_map gate row must be 0, expert {expert} holds {}",
                layout.layer,
                words[expert]
            );
        }
    }
    let mut n_blocks = vec![0usize; experts];
    for expert in 0..experts {
        let up_word = words[experts + expert];
        let down_word = words[2 * experts + expert];
        ensure!(
            up_word >= 0 && down_word >= 0,
            "FITQ 2.0 ragged slot layer {:?}: negative ragged_map word for expert {expert}",
            layout.layer
        );
        let up_n = (up_word as usize) & RAGGED_MAX_BLOCKS;
        let down_n = (down_word as usize) & RAGGED_MAX_BLOCKS;
        ensure!(
            up_n <= max_blocks && up_n == down_n,
            "FITQ 2.0 ragged slot layer {:?}: expert {expert} ragged_map block counts disagree (up {up_n}, down {down_n}, max {max_blocks})",
            layout.layer
        );
        if gated {
            let gate_word = words[expert];
            ensure!(
                gate_word >= 0,
                "FITQ 2.0 ragged slot layer {:?}: negative ragged_map gate word for expert {expert}",
                layout.layer
            );
            let gate_n = (gate_word as usize) & RAGGED_MAX_BLOCKS;
            ensure!(
                gate_n == up_n,
                "FITQ 2.0 ragged slot layer {:?}: expert {expert} gate block count {gate_n} != up {up_n}",
                layout.layer
            );
        }
        n_blocks[expert] = up_n;
    }
    let mut slot_gate_totals = vec![0usize; k];
    let mut slot_w13_blocks = vec![0usize; k];
    let mut slot_w2_blocks = vec![0usize; k];
    for row in 0..3 {
        if row == 0 && !gated {
            continue;
        }
        let mut members: Vec<Vec<(usize, usize)>> = vec![Vec::new(); k];
        for (expert, &desc) in descriptor[row * experts..(row + 1) * experts].iter().enumerate() {
            if layout.partial_residency && desc == -1 {
                ensure!(words[row * experts + expert] == 0, "cold expert {expert} has a ragged map entry");
                continue;
            }
            ensure!(
                desc >= 0,
                "FITQ 2.0 ragged slot layer {:?}: negative descriptor for expert {expert} row {row}",
                layout.layer
            );
            let slot = (desc as usize) >> bits;
            ensure!(
                slot < k,
                "FITQ 2.0 ragged slot layer {:?}: descriptor slot {slot} >= {k} for expert {expert} row {row}",
                layout.layer
            );
            let local = (desc as usize) & local_mask;
            members[slot].push((local, expert));
        }
        for (slot, slot_members) in members.iter_mut().enumerate() {
            slot_members.sort_unstable();
            ensure!(slot_members.len() == layout.projection_counts[slot][row],
                "incomplete initial ragged slot coverage at tier {slot} row {row}");
            let base = if row == 1 && gated { slot_gate_totals[slot] } else { 0 };
            let tier_limit = if layout.partial_residency && !slot_members.is_empty() {
                let suffix = if row == 2 { "w2" } else { "w13" };
                let name = format!("tier{slot}_{suffix}");
                let bytes = layout.buffers.iter().find(|buf| buf.name == name)
                    .with_context(|| format!("missing {name} for compact slots"))?.bytes;
                let code = layout.tiers[slot];
                ensure!(fitq_routed_code(code), "unsupported compact tier code {code}");
                let block_bytes = (hidden / 16).checked_mul(8).and_then(|n| n.checked_mul(tile_bytes(code)))
                    .context("compact slot block size overflow")?;
                Some(bytes / block_bytes)
            } else {
                None
            };
            let mut offset = 0usize;
            for &(_, expert) in slot_members.iter() {
                let expected_offset = base + offset;
                ensure!(
                    expected_offset <= RAGGED_MAX_OFFSET,
                    "FITQ 2.0 ragged slot layer {:?}: expert {expert} row {row} offset {expected_offset} exceeds {RAGGED_MAX_OFFSET}",
                    layout.layer
                );
                let actual_offset = (words[row * experts + expert] as usize) >> RAGGED_OFFSET_SHIFT;
                ensure!(
                    actual_offset == expected_offset,
                    "FITQ 2.0 ragged slot layer {:?}: expert {expert} row {row} ragged_map offset {actual_offset} != expected {expected_offset}",
                    layout.layer
                );
                let capacity = if layout.partial_residency {
                    cuteafd_loader_placement::formats::fitq2::compact_slot_blocks(n_blocks[expert], max_blocks)?
                } else {
                    n_blocks[expert]
                };
                offset = offset.checked_add(capacity).context("ragged slot end overflow")?;
                if let Some(limit) = tier_limit {
                    ensure!(offset <= limit,
                        "tier {slot} row {row} expert {expert} compact slot end {offset} exceeds tier capacity {limit}");
                    ensure!(offset <= RAGGED_MAX_OFFSET,
                        "tier {slot} row {row} expert {expert} compact slot end {offset} exceeds {RAGGED_MAX_OFFSET}");
                }
            }
            match row {
                0 => slot_gate_totals[slot] = offset,
                1 => slot_w13_blocks[slot] = base + offset,
                2 => slot_w2_blocks[slot] = offset,
                _ => unreachable!(),
            }
        }
    }

    // Match SparkInfer `fitq2_slots.py::_validate_ragged_tier_storage` and `KERNEL-DESIGN.md` §2:
    // per resident slot, w13/w2 hold exact compact blocks (`8 * (H/16) * tile_bytes` per 128-block,
    // or a 16-byte stub when 0 blocks), w13_srow holds `header + w13_blocks * 128 * 4` (or `header + 16`),
    // and w2_srow holds `header + down_experts * H * 4` (one row per down expert in the slot, including
    // 0-block experts since FC2 scales remain indexed by `local * H`, or `header + 16` when `down == 0`).
    for (slot, &code) in layout.tiers.iter().enumerate() {
        ensure!(
            fitq_routed_code(code),
            "FITQ 2.0 ragged slot layer {:?}: unsupported FITQ routed code {code} in slot {slot}",
            layout.layer
        );
        let block_bytes = (hidden / 16)
            .checked_mul(8)
            .and_then(|tiles| tiles.checked_mul(tile_bytes(code)))
            .context("FITQ 2.0 ragged slot block byte extent overflow")?;
        let w13_blocks = slot_w13_blocks[slot];
        let w2_blocks = slot_w2_blocks[slot];
        let down_experts = layout.projection_counts[slot][2];
        let header = fitq_srow_header_bytes(code);

        let expected_w13 = if w13_blocks == 0 {
            EMPTY_REGION_STUB_BYTES
        } else {
            w13_blocks
                .checked_mul(block_bytes)
                .context("FITQ 2.0 ragged slot w13 byte extent overflow")?
        };
        let expected_w2 = if w2_blocks == 0 {
            EMPTY_REGION_STUB_BYTES
        } else {
            w2_blocks
                .checked_mul(block_bytes)
                .context("FITQ 2.0 ragged slot w2 byte extent overflow")?
        };
        let expected_w13_srow_payload = if w13_blocks == 0 {
            EMPTY_REGION_STUB_BYTES
        } else {
            w13_blocks
                .checked_mul(128)
                .and_then(|neurons| neurons.checked_mul(4))
                .context("FITQ 2.0 ragged slot w13_srow byte extent overflow")?
        };
        let expected_w13_srow = header
            .checked_add(expected_w13_srow_payload)
            .context("FITQ 2.0 ragged slot w13_srow header overflow")?;
        let expected_w2_srow_payload = if down_experts == 0 {
            EMPTY_REGION_STUB_BYTES
        } else {
            down_experts
                .checked_mul(hidden)
                .and_then(|elems| elems.checked_mul(4))
                .context("FITQ 2.0 ragged slot w2_srow byte extent overflow")?
        };
        let expected_w2_srow = header
            .checked_add(expected_w2_srow_payload)
            .context("FITQ 2.0 ragged slot w2_srow header overflow")?;

        for (suffix, expected_bytes) in [
            ("w13", expected_w13),
            ("w2", expected_w2),
            ("w13_srow", expected_w13_srow),
            ("w2_srow", expected_w2_srow),
        ] {
            let name = format!("tier{slot}_{suffix}");
            let buf = layout
                .buffers
                .iter()
                .find(|buffer| buffer.name == name)
                .with_context(|| {
                    format!(
                        "FITQ 2.0 ragged slot layer {:?}: lacks resident buffer {name}",
                        layout.layer
                    )
                })?;
            ensure!(
                buf.bytes == expected_bytes,
                "FITQ 2.0 ragged slot layer {:?}: {name} holds {} bytes, expected {expected_bytes} bytes \
                 (w13_blocks={w13_blocks}, w2_blocks={w2_blocks}, down_experts={down_experts}, hidden={hidden}, code={code})",
                layout.layer,
                buf.bytes
            );
        }
    }
    Ok(())
}

struct Table {
    pointers: Vec<*mut c_void>,
    scalars: Vec<i32>,
    live: usize,
    inputs: Vec<(usize, usize)>,
}
impl Table {
    fn build(
        object: &Object,
        pointers: &BTreeMap<String, CuteafdDeviceBuffer>,
        values: &BTreeMap<String, i32>,
    ) -> Result<Self> {
        let mut inputs = Vec::new();
        let mut table = Vec::new();
        for (index, name) in object.pointer_slots.iter().enumerate() {
            let dynamic = match name.as_str() {
                "rotation_input_ptr" => Some(0),
                "raw_topk_ids" | "route_expert_ids_ptr" => Some(1),
                "topk_weights_ptr" => Some(2),
                _ => None,
            };
            if let Some(slot) = dynamic {
                inputs.push((index, slot));
                table.push(std::ptr::null_mut());
            } else {
                table.push(
                    pointers
                        .get(name)
                        .with_context(|| format!("missing EXL3 pointer {name}"))?
                        .ptr,
                );
            }
        }
        let scalars = object
            .scalar_slots
            .iter()
            .map(|name| {
                values
                    .get(name)
                    .copied()
                    .with_context(|| format!("missing EXL3 scalar {name}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let live = object
            .scalar_slots
            .iter()
            .position(|s| s == "active_m")
            .context("missing EXL3 live bound")?;
        Ok(Self {
            pointers: table,
            scalars,
            live,
            inputs,
        })
    }
    fn bind(&mut self, inputs: &[CuteafdDeviceBuffer; 3], rows: usize) {
        for &(index, slot) in &self.inputs {
            self.pointers[index] = inputs[slot].ptr;
        }
        self.scalars[self.live] = rows as i32;
    }
}

struct LayerBinding {
    layer: cuteafd_loader_placement::V41Exl3Layer,
    runs_ws_a8_prefill: bool,
    core: Table,
    /// The weighted top-k sum; absent for partial-reply families.
    sum: Option<Table>,
    expert_map: CuteafdDeviceBuffer,
    output_slot: Option<usize>,
    /// FITQ WS A8: the core also writes the token output (per-call binding).
    core_output_slot: Option<usize>,
    /// The core's FC2 workspace (rotated F16 down outputs) and the layer's
    /// down-projection svh: the partial-reply epilogue's sources.
    fc2: CuteafdDeviceBuffer,
    svh: CuteafdDeviceBuffer,
    local_experts: usize,
}

/// The `rows` of a plane that holds one record of `row_bytes` per row.
pub(in crate::shared::experts) fn plane_rows(plane: CuteafdDeviceBuffer, rows: &Range<usize>, row_bytes: usize) -> CuteafdDeviceBuffer {
    CuteafdDeviceBuffer { ptr: plane.ptr.wrapping_byte_add(rows.start * row_bytes), bytes: rows.len() * row_bytes, ..plane }
}

/// Element dtype of the core's rotated FC2 buffer consumed by a partial epilogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartialFc2Dtype {
    Fp16,
    Bf16,
}

/// What the per-expert partial-reply epilogue reads after the core ran:
/// the rotated FC2 rows, their element dtype, the layer's svh, and the
/// global-to-local expert map.
#[derive(Debug, Clone, Copy)]
pub struct PartialSources {
    pub fc2: CuteafdDeviceBuffer,
    pub fc2_dtype: PartialFc2Dtype,
    pub svh: CuteafdDeviceBuffer,
    pub expert_map: CuteafdDeviceBuffer,
    pub local_experts: usize,
    pub experts: usize,
}

impl PartialSources {
    /// The FC2 rows `first..first + rows` of a merged wave's core (wave-row
    /// order, `topk` routes of `hidden` elements per row); the weights are
    /// the layer's, unchanged.
    pub fn rows(self, first: usize, rows: usize, topk: usize, hidden: usize) -> Result<Self> {
        // Both FC2 dtypes are 2-byte elements.
        let row_bytes = topk.checked_mul(hidden).and_then(|n| n.checked_mul(2))
            .context("EXL3 FC2 row extent overflow")?;
        let (offset, bytes) = (first.checked_mul(row_bytes), rows.checked_mul(row_bytes));
        let (Some(offset), Some(bytes)) = (offset, bytes) else { anyhow::bail!("EXL3 FC2 member extent overflow") };
        ensure!(rows > 0 && offset.checked_add(bytes).is_some_and(|end| end <= self.fc2.bytes),
            "EXL3 member rows {first}+{rows} exceed the wave's FC2");
        Ok(Self { fc2: CuteafdDeviceBuffer { ptr: self.fc2.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes,
            ..self.fc2 }, ..self })
    }
}

/// Native contexts retained from inventory through the last execution/graph.
/// Ling's sealed BF16 banks share these immutable handles on one device thread.
/// Launch arguments, streams and scratch belong to individual executions.
pub struct Exl3Modules<'a> {
    owner: crate::shared::memory::device::DeviceOwner<'a, LoadedModules<'a>>,
}
struct LoadedModules<'a> {
    hy4_m80_eligible: bool,
    directory: PathBuf,
    /// Sealed exports: the explicit geometry native info and residency are
    /// validated against, and the authenticated trellis LUT bytes.
    sealed: Option<(cuteafd_core::ExpertGeometry, Vec<u8>)>,
    meta: Manifest,
    format: Exl3InputFormat,
    kernel: V41Exl3Kernel,
    routes: Option<V41Exl3Routes>,
    wire: Option<cuteafd_ffi::V41Exl3Wire<'a>>,
}
pub struct Exl3ModulePaths {
    pub core: PathBuf,
    pub routes: Option<PathBuf>,
}

/// An export whose files were authenticated against trusted provenance (a
/// Ling role kit bank): every byte parsed comes from [`Self::read`] and every
/// native image from [`Self::open`]; nothing is reopened by path.
pub trait Exl3SealedExport {
    /// The installed directory, for diagnostics only; never read.
    fn label(&self) -> &Path;
    /// Authenticated bytes of one listed file.
    fn read(&self, name: &str) -> Result<Vec<u8>>;
    /// # Safety
    /// Loads trusted native code (see `cuteafd_ffi::SealedLibrary::open`).
    unsafe fn open(&self, name: &str) -> Result<cuteafd_ffi::SealedLibrary>;
    /// The explicit routed geometry this export implements (never the
    /// process-global selection).
    fn geometry(&self) -> cuteafd_core::ExpertGeometry;
}

/// Where a module's native images and route manifest come from.
enum ModuleSource<'s> {
    Paths(Exl3ModulePaths),
    Sealed(&'s dyn Exl3SealedExport),
}

const EXL3_CORE_LIBRARY: &str = "libcuteafd_exl3.so";
const EXL3_ROUTES_LIBRARY: &str = "libv41_exl3_routes.so";
const EXL3_MANIFEST: &str = "v41_exl3.json";

impl<'a> Exl3Modules<'a> {
    /// # Safety
    /// The directory contains trusted native code for the current CUDA device.
    pub unsafe fn load(
        library: &'a NativeLibrary, directory: &Path, format: Exl3InputFormat,
    ) -> Result<Self> {
        let raw_manifest: serde_json::Value =
            serde_json::from_slice(&super::read_export_manifest_bytes(directory, None)?)?;
        let meta: Manifest = serde_json::from_value(raw_manifest.clone())?;
        let paths = Exl3ModulePaths {
            core: directory.join(EXL3_CORE_LIBRARY),
            routes: meta.route_preparation.as_ref().map(|route| directory.join(&route.manifest)
                .parent().unwrap().join(EXL3_ROUTES_LIBRARY)),
        };
        // SAFETY: same trusted-package contract, with its installed library paths.
        unsafe { Self::load_manifest(library, directory, format, ModuleSource::Paths(paths), meta, &raw_manifest) }
    }

    /// The authenticated export these modules were loaded from, if sealed.
    pub fn sealed_export(&self) -> Option<&Path> {
        self.owner.sealed.as_ref().map(|_| self.owner.directory.as_path())
    }

    /// Export directory these modules were loaded from (exact `m<cap>` or `m<cap>-a8`).
    pub fn directory(&self) -> &Path {
        self.owner.directory.as_path()
    }

    /// An authenticated export: the manifest, trellis LUT and route manifest
    /// are parsed from verified bytes, and the core and route modules run the
    /// sealed images, validated against the export's explicit geometry.
    ///
    /// # Safety
    /// As [`Self::load`], for the export's trusted native images.
    pub unsafe fn load_sealed(library: &'a NativeLibrary, export: &dyn Exl3SealedExport,
        format: Exl3InputFormat) -> Result<Self> {
        let raw_manifest: serde_json::Value = serde_json::from_slice(&export.read(EXL3_MANIFEST)?)
            .with_context(|| format!("EXL3 export {}", export.label().display()))?;
        let meta: Manifest = serde_json::from_value(raw_manifest.clone())
            .with_context(|| format!("EXL3 export {}", export.label().display()))?;
        // SAFETY: forwarded trusted-export contract.
        unsafe { Self::load_manifest(library, export.label(), format, ModuleSource::Sealed(export), meta, &raw_manifest) }
    }

    /// # Safety
    /// The supplied native modules implement the installed manifest's ABI and
    /// are trusted for the current device. Assets always come from `directory`.
    pub unsafe fn load_from(library: &'a NativeLibrary, directory: &Path,
        format: Exl3InputFormat, paths: Exl3ModulePaths) -> Result<Self> {
        let raw_manifest: serde_json::Value =
            serde_json::from_slice(&super::read_export_manifest_bytes(directory, None)?)?;
        let meta: Manifest = serde_json::from_value(raw_manifest.clone())?;
        // SAFETY: caller supplies the trusted module ABI; only parsing is factored out.
        unsafe { Self::load_manifest(library, directory, format, ModuleSource::Paths(paths), meta, &raw_manifest) }
    }

    unsafe fn load_manifest(library: &'a NativeLibrary, directory: &Path,
        format: Exl3InputFormat, source: ModuleSource<'_>, meta: Manifest,
        raw_manifest: &serde_json::Value) -> Result<Self> {
        let device = crate::shared::memory::device::Device { library, id: library.cuda_get_device()? };
        let owner = device.own(|| {
            meta.group_rows()?;
            let core_reads_wire = meta.wire_input()?;
            ensure!(!core_reads_wire || format == Exl3InputFormat::Fp8K32,
                "EXL3 wire-input export requires FP8 K32 expert inputs");
            let lock: serde_json::Value = serde_json::from_str(include_str!("../../../../../../../third_party/sparkinfer.lock.json"))?;
            ensure!(
                meta.schema == "cuteafd.v41-exl3-aot.v1"
                    && meta.sparkinfer_revision == lock["revision"].as_str().unwrap_or(""),
                "EXL3 export/source mismatch"
            );

            meta.validate_native_contract()?;
            if meta.exl3_slots.is_some() {
                let gpu = library.cuda_device_info(device.id)?;
                let compute = [gpu.compute_capability_major, gpu.compute_capability_minor];
                ensure!(meta.compute == Some(compute), "native EXL3 slot target {:?} differs from device {compute:?}", meta.compute);
            }
            let sealed = match &source {
                ModuleSource::Paths(_) => None,
                ModuleSource::Sealed(export) => {
                    let lut = export.read(&meta.trellis_lut.file)?;
                    Some((export.geometry(), lut))
                }
            };
            // SAFETY: the caller trusts this native package; the device owner scopes destruction.
            let kernel = unsafe { match &source {
                ModuleSource::Paths(paths) => V41Exl3Kernel::load(&paths.core)?,
                ModuleSource::Sealed(export) =>
                    V41Exl3Kernel::from_sealed_library(export.open(EXL3_CORE_LIBRARY)?, export.geometry())?,
            } };
            let info = kernel.info();
            info.validate_manifest_ragged(raw_manifest)?;
            ensure!(
                info.version == meta.native_info_version.unwrap_or(2)
                    && info.hidden == meta.hidden
                    && info.intermediate == meta.intermediate
                    && info.experts == meta.experts
                    && info.capacity == meta.capacity
                    && info.topk == meta.top_k
                    && match (info.slots, meta.slots()?) {
                        // A slot-class binary has no concrete tiers: its class, menu and tile order.
                        (Some(native), Some(contract)) => native == cuteafd_ffi::V41Exl3SlotInfo {
                            slot_count: cuteafd_loader_io::formats::fitq2::slots::SLOT_COUNT,
                            class_id: contract.class.id(),
                            menu_mask: contract.kernel.menu_mask(contract.class),
                            tile_order: tile_order_word(contract.tile_order),
                            abi_version: cuteafd_loader_io::formats::fitq2::slots::SLOT_ABI_VERSION,
                        },
                        (Some(native), None) if meta.exl3_slots.is_some() => match meta.codebook()? {
                            cuteafd_loader_io::Exl3Codebook::Mul1 => native == cuteafd_ffi::V41Exl3SlotInfo::MUL1,
                            cuteafd_loader_io::Exl3Codebook::Mcg => native == cuteafd_ffi::V41Exl3SlotInfo::MCG,
                            cuteafd_loader_io::Exl3Codebook::FitqF32 => false,
                        },
                        (None, None) if meta.exl3_slots.is_none() => info.bits[..info.tier_count]
                            .iter()
                            .map(|b| *b as usize)
                            .eq(meta.bits.iter().copied()),
                        _ => false,
                    },
                "EXL3 binary/manifest mismatch"
            );
            let output_dtype = match info.output_element_bytes {
                2 => ("bf16", "torch.bfloat16"),
                4 => ("fp32", "torch.float32"),
                _ => anyhow::bail!("unsupported EXL3 output precision"),
            };
            let output_spec = meta.buffers.get("output").context("missing EXL3 output")?;
            if meta.row_addresses {
                meta.segment_geometry()?;
                ensure!(meta.output_dtype == output_dtype.0 && output_spec.dtype == "torch.int64"
                    && output_spec.bytes == meta.capacity * 8, "EXL3 segment output-address table mismatch");
            } else {
                ensure!(
                    meta.output_dtype == output_dtype.0
                        && output_spec.dtype == output_dtype.1
                        && output_spec.bytes == meta.capacity * meta.hidden * info.output_element_bytes,
                    "EXL3 output precision/size mismatch"
                );
            }

            let routes = if meta.direct { None } else {
                let route = meta.route_preparation.as_ref().context("missing EXL3 packed route export")?;
                let bytes = match &source {
                    ModuleSource::Paths(_) => std::fs::read(directory.join(&route.manifest))?,
                    ModuleSource::Sealed(export) => export.read(&route.manifest)?,
                };
                ensure!(format!("{:x}", Sha256::digest(&bytes)) == route.sha256,
                    "EXL3 route export hash mismatch");
                // SAFETY: the caller trusts this package and its referenced route library.
                Some(unsafe { match &source {
                    ModuleSource::Paths(paths) =>
                        V41Exl3Routes::load(paths.routes.as_ref().context("missing EXL3 route module path")?)?,
                    ModuleSource::Sealed(export) => {
                        let name = Path::new(&route.manifest).parent().context("EXL3 route manifest directory")?
                            .join(EXL3_ROUTES_LIBRARY);
                        V41Exl3Routes::from_sealed_library(export.open(name.to_str().context("EXL3 route library name")?)?)?
                    }
                } })
            };
            let wire = if format == Exl3InputFormat::Fp8K32 && !core_reads_wire {
                Some(library.v41_exl3_wire()?)
            } else { None };
            // Query while device.own has this rank's CUDA device current. A missing
            // count only disables the optional graph path, leaving exact execution.
            let hy4_m80_eligible = meta.hy4_m80_eligible(|| library.sm_count());
            Ok(LoadedModules { directory: directory.to_owned(), sealed, meta, format, kernel, routes, wire, hy4_m80_eligible })
        })?;
        Ok(Self { owner })
    }
}

enum SegmentArena<'a> {
    Owned(DeviceAllocation<'a>),
    Shared(Rc<DeviceAllocation<'a>>),
}

impl SegmentArena<'_> {
    fn buffer(&self) -> CuteafdDeviceBuffer {
        match self {
            Self::Owned(allocation) => allocation.buffer,
            Self::Shared(allocation) => allocation.buffer,
        }
    }
}

enum WireBuffer<'a> {
    Owned(DeviceAllocation<'a>),
    Shared(CuteafdDeviceBuffer),
}

impl WireBuffer<'_> {
    fn buffer(&self) -> CuteafdDeviceBuffer {
        match self {
            Self::Owned(allocation) => allocation.buffer,
            Self::Shared(buffer) => *buffer,
        }
    }
}

/// Where an execution's scratch comes from.
enum Scratch<'a> {
    /// Per-execution allocations, or the lane's shared capacity arena.
    Owned(Option<Rc<Exl3Workspace<'a>>>),
    /// One live-row arena of a row-addressed program (region name → offset, live bytes).
    Segment { arena: SegmentArena<'a>, regions: BTreeMap<String, (usize, usize)>, rows: usize },
}

pub struct Exl3Execution<'a> {
    /// A row-addressed merged-wave program (`launch_layer_segments` only).
    row_addresses: bool,
    modules: Rc<Exl3Modules<'a>>,
    wire: Option<WireBuffer<'a>>,
    /// Inputs arrive as wire rows (decoded by `wire`, or read by the core).
    wire_rows: bool,
    _storage: Vec<DeviceAllocation<'a>>,
    _shared_workspace: Option<Rc<Exl3Workspace<'a>>>,
    _shared_segment_arena: Option<Rc<DeviceAllocation<'a>>>,
    // Keep every prebound pointer alive through the last graph replay.
    _weights: Rc<Vec<Exl3Weights<'a>>>,
    // A sealed Spark layer with no residents keeps its package index, but
    // never gets a kernel argument table (including an A8 sign/scale bind).
    layers: Vec<Option<LayerBinding>>,
    route_pointers: [*mut c_void; 7],
    route_bytes: [u64; 7],
    /// The weighted sum's token output; absent for partial-reply families.
    output: Option<CuteafdDeviceBuffer>,
    output_element_bytes: usize,
    fc2_dtype: PartialFc2Dtype,
    device: i32,
    hidden: usize,
    capacity: usize,
    group_rows: usize,
    topk: usize,
    library: &'a NativeLibrary,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Exl3InputFormat {
    Bf16,
    Fp8K32,
}

impl<'a> Exl3Execution<'a> {
    pub fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str) -> Result<()> {
        if let Some(WireBuffer::Owned(wire)) = &self.wire { inventory.device(&format!("{name}.wire"), wire.raw_buffer())?; }
        for (index, owner) in self._storage.iter().enumerate() {
            inventory.device(&format!("{name}.storage.{index}"), owner.raw_buffer())?;
        }
        if let Some(shared) = &self._shared_workspace {
            match &shared.backing {
                WorkspaceBacking::Separate(allocations) => {
                    for (key, owner) in allocations {
                        inventory.backed_device(&format!("{name}.shared.{key}"), owner.buffer, owner.raw_buffer())?;
                    }
                }
                WorkspaceBacking::Slab { slab, views } => {
                    for (key, &view) in views {
                        inventory.backed_device(&format!("{name}.shared.{key}"), view, slab.raw_buffer())?;
                    }
                }
            }
        }
        Ok(())
    }

    /// A segments program's verified arena geometry, read from its manifest without loading
    /// code, with the shared-slab invariant enforced: `"workspace"` must be the only
    /// `zero_on_create` buffer it declares.
    pub fn segment_geometry_shared(directory: &Path) -> Result<cuteafd_core::spark_executions::Exl3SegmentGeometry> {
        let meta: Manifest = serde_json::from_slice(&super::read_export_manifest_bytes(directory, None)?)?;
        meta.validate_shared_segment_zeroed()?;
        meta.segment_geometry()
    }

    /// The worker ingress a segments program reads (FP8 K32 wire, or BF16 rows for
    /// FP32-reply families), after the same geometry check.
    pub fn segment_input_format(directory: &Path) -> Result<Exl3InputFormat> {
        let meta: Manifest = serde_json::from_slice(&super::read_export_manifest_bytes(directory, None)?)?;
        meta.segment_geometry()?;
        Ok(if meta.wire_input()? { Exl3InputFormat::Fp8K32 } else { Exl3InputFormat::Bf16 })
    }

    /// Validate one native FITQ 2.0 routed AOT manifest against `geometry`, `capacity`,
    /// `routed_tp`, `ep_groups`, `tile_order`, and exact target `expected_compute`
    /// (`[12, 0]` for SM120 RTX, `[12, 1]` for SM121 Spark).
    ///
    /// Enforces `codebook == "fitq"`, explicit `fitq_abi == 1` (rejecting `2`
    /// or omitted), Option-C `fitq2_routed_layout` matching `tile_order`
    /// (`"option_c_input_major"` or `"option_c_n64_major"`), non-segment BF16-core
    /// contract (`!row_addresses`, `!wire_input`), exact compute match, exact
    /// geometry/capacity/EP×TP/activation/`swiglu_limit`, and native contract/dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn validate_fitq2_manifest(
        meta: &serde_json::Value,
        geometry: cuteafd_core::ExpertGeometry,
        capacity: u32,
        routed_tp: usize,
        ep_groups: usize,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
        expected_compute: [i32; 2],
    ) -> Result<()> {
        ensure!(
            routed_tp > 0 && (geometry.intermediate as usize) % routed_tp == 0,
            "invalid FITQ 2.0 routed TP{routed_tp} for intermediate {}",
            geometry.intermediate
        );
        Self::validate_fitq2_width(meta, geometry, capacity, routed_tp, ep_groups,
            geometry.intermediate as usize / routed_tp, tile_order, expected_compute)
    }

    /// Contiguous Spark H128 partitions have rank-dependent widths. Check
    /// against the actual rank, not the average or any width in the package.
    pub(in crate::shared) fn validate_fitq2_spark_rank(
        meta: &serde_json::Value, geometry: cuteafd_core::ExpertGeometry, capacity: u32,
        world: usize, rank: usize,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    ) -> Result<()> {
        let shard = cuteafd_loader_placement::formats::fitq2::routed_shard(
            geometry.intermediate as usize, world, rank)?;
        Self::validate_fitq2_width(meta, geometry, capacity, world, 1, shard.width, tile_order, [12, 1])
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_fitq2_width(
        meta: &serde_json::Value, geometry: cuteafd_core::ExpertGeometry, capacity: u32,
        routed_tp: usize, ep_groups: usize, width: usize,
        tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
        expected_compute: [i32; 2],
    ) -> Result<()> {
        let compiled_experts = cuteafd_core::tp_units::fitq_ep_compiled_experts(
            geometry.experts as usize,
            ep_groups,
        )
        .map_err(|_| {
            anyhow::anyhow!(
                "invalid FITQ 2.0 routed EP{ep_groups} for experts {}",
                geometry.experts
            )
        })?;
        ensure!(
            meta.get("fitq_abi").and_then(|v| v.as_u64()) == Some(1),
            "native FITQ 2.0 routed export requires explicit fitq_abi == 1 (got {:?})",
            meta.get("fitq_abi")
        );
        let parsed: Manifest = serde::Deserialize::deserialize(meta)?;
        parsed.check_fitq2_layout(tile_order, expected_compute)?;
        parsed.validate_native_contract()?;
        let epilogue = if geometry.partial_replies() {
            Exl3Epilogue::PartialReplies
        } else {
            Exl3Epilogue::Sum
        };
        parsed.dispatch(epilogue)?;
        let expected_activation = geometry.activation().exl3_manifest_name();
        let expected_decode = capacity <= Exl3Prefill::DECODE_ROWS;
        ensure!(
            parsed.capacity == capacity as usize
                && parsed.hidden == geometry.hidden as usize
                && parsed.intermediate == width
                && parsed.experts == compiled_experts
                && parsed.top_k == geometry.topk as usize
                && parsed.swiglu_limit == geometry.swiglu_limit()
                && parsed.activation.as_deref().unwrap_or("silu") == expected_activation
                && parsed.decode_capacity == Some(expected_decode)
                && matches!(parsed.output_dtype.as_str(), "fp32" | "bf16"),
            "FITQ 2.0 m{capacity} EP{ep_groups}xTP{routed_tp} manifest disagrees with {} geometry or Option-C contract",
            geometry.key()
        );
        Ok(())
    }

    pub(in crate::shared::experts) fn validate_glmf_fitq2(value: serde_json::Value, capacity: u32, tp: usize) -> Result<()> {
        let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
        Self::validate_fitq2_manifest(
            &value,
            geometry,
            capacity,
            tp,
            1,
            cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor,
            [12, 0],
        )?;
        let meta: Manifest = serde_json::from_value(value)?;
        ensure!(
            meta.output_dtype == "fp32" && meta.slots()?.is_some(),
            "GLM Flash m{capacity} needs the native SM120 FITQ 2.0 slot-class TP{tp} export"
        );
        Ok(())
    }

    pub fn validate_artifact(directory: &Path) -> Result<()> {
        let meta: Manifest = serde_json::from_slice(&super::read_export_manifest_bytes(directory, None)?)?;
        meta.validate_native_contract()
    }


    /// Compare the installed code with header-derived storage before any weight allocation.
    pub fn validate_planned_residency(directory: &Path,
        layout: &cuteafd_loader_placement::V41Exl3Residency,
        geometry: cuteafd_core::ExpertGeometry) -> Result<()> {
        Self::validate_planned_residencies(directory, &[layout], geometry)
    }

    /// Compare one capacity directory against multiple planned residencies
    /// (reading `v41_exl3.json` once).
    pub fn validate_planned_residencies(
        directory: &Path,
        layouts: &[&cuteafd_loader_placement::V41Exl3Residency],
        geometry: cuteafd_core::ExpertGeometry,
    ) -> Result<()> {
        let first = layouts
            .first()
            .context("EXL3 planned residency validation requires at least one layer")?;
        let meta: Manifest = serde_json::from_slice(&super::read_export_manifest_bytes(
            directory,
            Some(first.codebook),
        )?)?;
        for layout in layouts {
            meta.validate_residency(layout, geometry)?;
        }
        Ok(())
    }

    /// Check a capped rank against the same installed program as an ordinary
    /// Spark. The sealed layer is the only authority for retaining empty tiers.
    pub(in crate::shared::experts) fn validate_pool_residencies(
        directory: &Path,
        layers: &[(&SparkPoolLayer, &cuteafd_loader_placement::V41Exl3Residency)],
        geometry: cuteafd_core::ExpertGeometry,
    ) -> Result<()> {
        let meta: Manifest = serde_json::from_slice(&super::read_export_manifest_bytes(
            directory, Some(cuteafd_loader_io::Exl3Codebook::FitqF32),
        )?)?;
        for &(layer, layout) in layers {
            meta.check_fitq2_layout(layer.mount().tile_order(), [12, 1])?;
            meta.validate_layout(layout, geometry, Some(layer))?;
        }
        Ok(())
    }

    /// Device allocation payload per lane, including aliases and optional wire
    /// reconstruction. Weight storage and CUDA module/driver reserve are separate.
    pub fn plan(directory: &Path, format: Exl3InputFormat,
        epilogue: Exl3Epilogue) -> Result<usize> {
        let meta: Manifest =
            serde_json::from_slice(&super::read_export_manifest_bytes(directory, None)?)?;
        meta.workspace_bytes(format, epilogue)
    }

    /// Trusted build artifacts only. Each owner is exclusive to one decode lane;
    /// callers drain work and destroy graphs before releasing it or its weights.
    pub unsafe fn new(
        library: &'a NativeLibrary,
        weights: Rc<Vec<Exl3Weights<'a>>>,
        directory: &Path,
        epilogue: Exl3Epilogue,
    ) -> Result<Self> {
        Self::with_input_format(library, weights, directory, Exl3InputFormat::Bf16, epilogue)
    }

    pub unsafe fn with_input_format(
        library: &'a NativeLibrary,
        weights: Rc<Vec<Exl3Weights<'a>>>,
        directory: &Path,
        format: Exl3InputFormat,
        epilogue: Exl3Epilogue,
    ) -> Result<Self> {
        Self::with_shared_workspace(library, weights, directory, format, epilogue, None)
    }

    /// # Safety
    /// Executions sharing this workspace must never overlap, including graph
    /// replays. Use separate arenas for independently scheduled lanes/devices.
    pub unsafe fn with_shared_workspace(
        library: &'a NativeLibrary,
        weights: Rc<Vec<Exl3Weights<'a>>>,
        directory: &Path,
        format: Exl3InputFormat,
        epilogue: Exl3Epilogue,
        shared: Option<Rc<Exl3Workspace<'a>>>,
    ) -> Result<Self> {
        // SAFETY: forwards the trusted-package contract; scratch remains lane-local.
        let modules = unsafe { Exl3Modules::load(library, directory, format)? };
        // SAFETY: the caller serializes all users of the shared workspace.
        unsafe { Self::with_modules(library, weights, modules, epilogue, shared) }
    }

    /// # Safety
    /// All executions sharing the arena serialize, including graph replays.
    /// Referencing graphs must be retired before this execution is destroyed.
    pub unsafe fn with_modules(
        library: &'a NativeLibrary,
        weights: Rc<Vec<Exl3Weights<'a>>>,
        modules: Exl3Modules<'a>,
        epilogue: Exl3Epilogue,
        shared: Option<Rc<Exl3Workspace<'a>>>,
    ) -> Result<Self> {
        ensure!(!modules.owner.meta.row_addresses, "EXL3 segment programs bind through with_segment_arena");
        // SAFETY: forwarded caller contract.
        unsafe { Self::bind(library, weights, None, None, Rc::new(modules), epilogue, Scratch::Owned(shared)) }
    }

    /// One expert package of several on a lane, over `members` (ascending indices into `weights`): its launches
    /// address those layers by their position in `members`, and its export is held to `geometry`, the package's
    /// own, whose activation the process's geometry need not have.
    ///
    /// # Safety
    /// As `with_modules`; every package sharing the workspace serializes.
    pub unsafe fn with_package(library: &'a NativeLibrary, weights: Rc<Vec<Exl3Weights<'a>>>, members: Vec<usize>,
        geometry: cuteafd_core::ExpertGeometry, modules: Exl3Modules<'a>, epilogue: Exl3Epilogue,
        shared: Rc<Exl3Workspace<'a>>) -> Result<Self> {
        // SAFETY: forwarded caller contract.
        unsafe { Self::bind_package(library, weights, members, geometry, modules, epilogue, shared, None) }
    }

    /// # Safety
    /// As `with_package`. A capped worker must check every enabled logical
    /// route against the same immutable weights before submitting the batch.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind_package(library: &'a NativeLibrary, weights: Rc<Vec<Exl3Weights<'a>>>, members: Vec<usize>,
        geometry: cuteafd_core::ExpertGeometry, modules: Exl3Modules<'a>, epilogue: Exl3Epilogue,
        shared: Rc<Exl3Workspace<'a>>, pool: Option<&SparkPoolLayout>) -> Result<Self> {
        ensure!(!modules.owner.meta.row_addresses, "EXL3 segment programs bind through with_segment_arena");
        ensure!(modules.owner.sealed.is_none(), "a sealed EXL3 export binds as a class bank");
        // SAFETY: forwarded caller contract.
        unsafe { Self::bind(library, weights, Some(members), Some((geometry, pool)), Rc::new(modules), epilogue,
            Scratch::Owned(Some(shared))) }
    }

    /// One sealed class bank over `members` (ascending indices into
    /// `weights`): its launches address those layers by their position in
    /// `members`, validated against the bank's own geometry (its activation
    /// class), not the process-global selection.
    ///
    /// # Safety
    /// As `with_modules`; every bank sharing the workspace serializes.
    pub unsafe fn with_bank(library: &'a NativeLibrary, weights: Rc<Vec<Exl3Weights<'a>>>,
        members: Vec<usize>, modules: Rc<Exl3Modules<'a>>, shared: Rc<Exl3Workspace<'a>>) -> Result<Self> {
        ensure!(!modules.owner.meta.row_addresses, "EXL3 class banks bind fixed decode exports only");
        ensure!(modules.owner.sealed.is_some(), "EXL3 class banks bind authenticated exports only");
        // SAFETY: forwarded caller contract.
        unsafe { Self::bind(library, weights, Some(members), None, modules, Exl3Epilogue::Sum,
            Scratch::Owned(Some(shared))) }
    }

    /// A row-addressed (merged-wave) program over one arena laid out for
    /// `rows` admitted live rows (`OwnerExtent::segment_rows`): every buffer is
    /// a region view at the shared formula's offset, aliases included; the
    /// Int64 input table is external (staging) and the output table is the
    /// arena's `output` region, filled in place before each launch.
    ///
    /// # Safety
    /// As `with_modules`.
    pub unsafe fn with_segment_arena(library: &'a NativeLibrary, weights: Rc<Vec<Exl3Weights<'a>>>,
        modules: Exl3Modules<'a>, rows: usize) -> Result<Self> {
        let geometry = modules.owner.meta.segment_geometry()?;
        let (layout, bytes) = geometry.named_layout(u32::try_from(rows)?).context("EXL3 segment rows exceed the program")?;
        let arena = DeviceAllocation::new(library, usize::try_from(bytes)?, Tag::workspace("experts/exl3-segment-arena"))?;
        ensure!(arena.buffer.ptr as usize % 256 == 0, "EXL3 segment arena must be 256-byte aligned");
        let regions = layout.into_iter()
            .map(|(name, offset, bytes)| Ok((name.to_owned(), (usize::try_from(offset)?, usize::try_from(bytes)?))))
            .collect::<Result<BTreeMap<_, _>>>()?;
        // SAFETY: forwarded caller contract; the arena outlives every binding.
        unsafe { Self::bind(library, weights, None, None, Rc::new(modules), Exl3Epilogue::Sum,
            Scratch::Segment { arena: SegmentArena::Owned(arena), regions, rows }) }
    }

    /// [`Self::with_segment_arena`] backed by an already-allocated shared slab
    /// (`Exl3Workspace::with_segment_slab`). The caller serializes singleton
    /// executions and merged waves on one stream and keeps the slab's
    /// `"workspace"` region disjoint from singleton scratch.
    ///
    /// # Safety
    /// As `with_segment_arena`, plus serialization with every singleton sharing `arena`.
    pub unsafe fn with_shared_segment_arena(library: &'a NativeLibrary, weights: Rc<Vec<Exl3Weights<'a>>>,
        modules: Exl3Modules<'a>, rows: usize, arena: Rc<DeviceAllocation<'a>>) -> Result<Self> {
        modules.owner.meta.validate_shared_segment_zeroed()?;
        let geometry = modules.owner.meta.segment_geometry()?;
        let (layout, bytes) = geometry.named_layout(u32::try_from(rows)?).context("EXL3 segment rows exceed the program")?;
        ensure!(arena.buffer.device_id == library.cuda_get_device()?, "EXL3 shared segment arena device mismatch");
        ensure!(arena.buffer.bytes >= usize::try_from(bytes)?, "EXL3 shared segment arena is smaller than segment layout");
        ensure!(arena.buffer.ptr as usize % 256 == 0, "EXL3 segment arena must be 256-byte aligned");
        let regions = layout.into_iter()
            .map(|(name, offset, bytes)| Ok((name.to_owned(), (usize::try_from(offset)?, usize::try_from(bytes)?))))
            .collect::<Result<BTreeMap<_, _>>>()?;
        // SAFETY: forwarded caller contract; the shared slab outlives every binding.
        unsafe { Self::bind(library, weights, None, None, Rc::new(modules), Exl3Epilogue::Sum,
            Scratch::Segment { arena: SegmentArena::Shared(arena), regions, rows }) }
    }

    unsafe fn bind(
        library: &'a NativeLibrary,
        weights: Rc<Vec<Exl3Weights<'a>>>,
        bank: Option<Vec<usize>>,
        package: Option<(cuteafd_core::ExpertGeometry, Option<&SparkPoolLayout>)>,
        modules: Rc<Exl3Modules<'a>>,
        epilogue: Exl3Epilogue,
        scratch: Scratch<'a>,
    ) -> Result<Self> {
        ensure!(std::ptr::eq(library, modules.owner.device.library)
            && library.cuda_get_device()? == modules.owner.device.id,
            "EXL3 preload library/device mismatch");
        let meta = &modules.owner.meta;
        let directory = &modules.owner.directory;
        let format = modules.owner.format;
        let group_rows = meta.group_rows()?;
        ensure!(
            !weights.is_empty(),
            "EXL3 execution requires resident layers"
        );
        meta.validate_native_contract()?;
        let fc2_dtype = meta.fc2_dtype()?;
        ensure!(
            fc2_dtype == PartialFc2Dtype::Fp16 || epilogue == Exl3Epilogue::PartialReplies,
            "EXL3 fc2_dtype=bf16 exports serve partial-reply epilogues only"
        );
        // The fused direct-reduce owns a zeroed accumulator that every launch
        // returns to zero: one private zero-on-create allocation per execution
        // (never a shared arena), driven by the token-sum epilogue.
        let fitq_ws_a8 = meta.fitq_ws_a8()?.cloned();
        ensure!(fitq_ws_a8.is_none() || epilogue == Exl3Epilogue::Sum,
            "FITQ WS A8 exports bind only a token-sum execution");
        let dispatch = meta.dispatch(epilogue)?;
        let device = library.cuda_get_device()?;
        let members = match bank {
            Some(members) => {
                ensure!(!members.is_empty() && members.windows(2).all(|pair| pair[0] < pair[1])
                    && members.last().is_some_and(|&last| last < weights.len()),
                    "EXL3 class bank members must be ascending resident layers");
                members
            }
            None => (0..weights.len()).collect(),
        };
        let pool = package.and_then(|(_, pool)| pool);
        let geometry = modules.owner.sealed.as_ref().map(|sealed| sealed.0)
            .or_else(|| package.map(|(geometry, _)| geometry)).unwrap_or_else(cuteafd_core::expert_geometry);
        let bound = || members.iter().map(|&index| &weights[index]);
        let lead = &weights[members[0]];
        for weight in bound() {
            let sealed = pool.map(|rank| {
                let cuteafd_loader_placement::V41Exl3Layer::Backbone(id) = weight.layout.layer else {
                    anyhow::bail!("draft layer in Spark pool");
                };
                ensure!(weight.fitq2_is_spark() == Some(true), "Spark pool requires FITQ Spark weights");
                rank.layers().get(&id).context("missing sealed Spark layer")
            }).transpose()?;
            meta.validate_layout(&weight.layout, geometry, sealed)?;
            if meta.exl3_slots.is_some() {
                super::native_slots::validate_image(&weight.layout, meta.hidden, meta.is_gated())?;
            }
            if let super::ArenaOwner::Fitq2 { tile_order, spark, .. } = &weight._arena {
                let info = library.cuda_device_info(device)?;
                let device_compute = [info.compute_capability_major, info.compute_capability_minor];
                let expected_compute = if *spark { [12, 1] } else { [12, 0] };
                ensure!(
                    device_compute == expected_compute,
                    "native FITQ 2.0 routed weights (spark={spark}) require compute {expected_compute:?}, \
                     bound device is {device_compute:?}"
                );
                meta.check_fitq2_layout(*tile_order, device_compute)?;
            }
            ensure!(
                weight.layout.world == lead.layout.world
                    && weight.layout.rank == lead.layout.rank
                    && weight.buffer("global_to_combined")?.device_id == device,
                "EXL3 resident layers must share one device and TP rank"
            );
        }
        let info = modules.owner.kernel.info();
        let mut storage = Vec::new();
        let mut pointers = BTreeMap::new();
        let (shared, segment) = match scratch {
            Scratch::Owned(shared) => (shared, None),
            Scratch::Segment { arena, regions, rows } => (None, Some((arena, regions, rows))),
        };
        let align = shared
            .as_ref()
            .map_or(Exl3WorkspaceAlign::Standard, |arena| arena.align);
        if let Some((arena, regions, _rows)) = &segment {
            let arena_buf = arena.buffer();
            for (name, offset, bytes, zero) in meta.segment_buffers(regions)? {
                if matches!(arena, SegmentArena::Shared(_)) && zero {
                    ensure!(
                        name == "workspace",
                        "EXL3 shared segment slab reserves only \"workspace\" as zero_on_create, got \"{name}\""
                    );
                }
                ensure!(offset + bytes <= arena_buf.bytes, "EXL3 segment region exceeds the arena");
                let buffer = CuteafdDeviceBuffer { ptr: arena_buf.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes,
                    ..arena_buf };
                // The arena allocation is uninitialized: zero-on-create regions are zeroed
                // before any launch reads them.
                if zero { library.copy_h2d(buffer, &vec![0; bytes])?; }
                pointers.insert(name, buffer);
            }
            for (name, spec) in &meta.buffers {
                if name == &spec.allocation || name == "input" { continue; }
                let owner = *pointers.get(&spec.allocation).context("missing EXL3 segment alias owner")?;
                pointers.insert(name.clone(), owner);
            }
        }
        // Never resize to the current device's SM count: compiled grid barriers
        // retain export-time offsets, even when the bridge caps the launch grid.
        for (name, spec) in &meta.buffers {
            if segment.is_some() || name != &spec.allocation || !epilogue.allocates(name) {
                continue;
            }
            if let Some(arena) = shared.as_ref().filter(|_| !spec.zero_on_create) {
                let invalid = || SharedWorkspaceError::Buffer { name: name.clone(), bytes: spec.bytes, dtype: spec.dtype.clone() };
                let buffer = arena.buffer(name).ok_or_else(invalid)?;
                if buffer.device_id != device || buffer.bytes < spec.bytes
                    || arena.dtypes.get(name) != Some(&spec.dtype) { return Err(invalid().into()); }
                pointers.insert(name.clone(), buffer);
                continue;
            }
            let logical = spec.bytes.max(16);
            let allocation = if align.align_buffer(name) {
                DeviceAllocation::aligned_64k(library, logical, Tag::workspace("experts/exl3-scratch"))?
            } else {
                DeviceAllocation::new(library, logical, Tag::workspace("experts/exl3-scratch"))?
            };
            if spec.zero_on_create {
                library.copy_h2d(allocation.buffer, &vec![0; spec.bytes])?;
            }
            pointers.insert(name.clone(), allocation.buffer);
            storage.push(allocation);
        }
        for (name, spec) in &meta.buffers {
            if segment.is_some() || !epilogue.allocates(&spec.allocation) {
                continue;
            }
            let mut buffer = *pointers
                .get(&spec.allocation)
                .context("missing EXL3 workspace allocation")?;
            ensure!(
                spec.bytes <= buffer.bytes,
                "EXL3 workspace alias exceeds owner"
            );
            buffer.bytes = spec.bytes;
            pointers.insert(name.clone(), buffer);
        }
        let lut = match &modules.owner.sealed {
            Some((_, lut)) => std::borrow::Cow::Borrowed(lut.as_slice()),
            None => std::borrow::Cow::Owned(std::fs::read(directory.join(&meta.trellis_lut.file))?),
        };
        ensure!(
            lut.len() == meta.trellis_lut.bytes
                && format!("{:x}", Sha256::digest(&lut)) == meta.trellis_lut.sha256,
            "EXL3 LUT artifact mismatch"
        );
        let lut_buffer = DeviceAllocation::new(library, lut.len(), Tag::weights("experts/exl3-lut"))?;
        library.copy_h2d(lut_buffer.buffer, &lut)?;
        pointers.insert("trellis_lut_ptr".into(), lut_buffer.buffer);
        storage.push(lut_buffer);
        // Every absent slot of a slot-class binary binds this one guard (DESIGN-1053 1.4(i)); it
        // is the private allocation right after the LUT, as the workspace plan prices it.
        let sentinel = (meta.slots()?.is_some() || meta.exl3_slots.is_some())
            .then(|| slot_sentinel(library)).transpose()?;
        ensure!(segment.is_none() || sentinel.is_none(), "a FITQ 2.0 slot-class binary has no segments program");
        let sentinel_buffer = sentinel.as_ref().map(|guard| guard.buffer);
        storage.extend(sentinel);
        if segment.is_none() {
            let planned = meta.private_allocations(epilogue, align, shared.is_some())?;
            ensure!(
                storage.len() == planned.len()
                    && storage.iter().zip(&planned).all(|(owner, (_, bytes))| owner.raw_buffer().bytes == *bytes),
                "EXL3 private allocations differ from the planned workspace owners {planned:?}"
            );
        }
        let gated = meta.is_gated();
        let mut layers = Vec::with_capacity(members.len());
        for weight in bound() {
            if pool.is_some() && weight.layout.resident_bitset.as_ref().is_some_and(|mask| mask.iter().all(|&w| w == 0)) {
                layers.push(None);
                continue;
            }
            let (mut pointers, mut values) = meta.layer_bindings(epilogue, dispatch.down_svh, &pointers,
                &weight.layout, |name| weight.buffer(name), sentinel_buffer)?;
            if let Some(contract) = &fitq_ws_a8 {
                weight.fitq_ws_a8_one_suh(library, meta.hidden, gated, contract.shared_fc1_rotation)?;
                let bound = weight.fitq_ws_a8_bound(library, meta.hidden)?;
                values.insert("accum_shift".into(), super::fitq_ws_a8::accum_shift(meta.intermediate, meta.top_k, bound)?);
                bind_sum_input(contract, &mut pointers)?;
            }
            // Only the objects this epilogue runs are bound; a partial-reply family never
            // builds the weighted sum.
            let core = Table::build(&meta.objects[0], &pointers, &values)?;
            let sum = dispatch.sum
                .then(|| Table::build(&meta.objects[1], &pointers, &values))
                .transpose()?;
            ensure!(
                core.pointers.len() == info.core_pointers
                    && core.scalars.len() == info.core_scalars
                    && sum.as_ref().is_none_or(|sum| sum.pointers.len() == info.sum_pointers
                        && sum.scalars.len() == info.sum_scalars),
                "EXL3 native argument lengths disagree"
            );
            layers.push(Some(LayerBinding {
                layer: weight.layout.layer,
                // Card split-prefill policy never disables the Spark half. The
                // same one-SUH and layer-wide accumulator checks ran above.
                runs_ws_a8_prefill: pool.is_some() || weight.runs_ws_a8_prefill(),
                core,
                sum,
                expert_map: weight.buffer("global_to_combined")?,
                fc2: *pointers.get("fc2").context("missing EXL3 FC2 workspace")?,
                svh: weight.buffer("down_svh")?,
                local_experts: weight.layout.experts,
                core_output_slot: dispatch.core_output_slot,
                output_slot: dispatch.output_slot,
            }));
        }
        let mut route_pointers = [std::ptr::null_mut(); 7];
        let mut route_bytes = [0; 7];
        if modules.owner.routes.is_some() {
            for (index, name) in [
                "global_to_combined_ptr",
                "packed_route_indices",
                "block_expert_ids",
                "packed_route_count",
                "expert_offsets",
                "expert_counts",
            ]
            .iter()
            .enumerate()
            {
                let buffer = if index == 0 {
                    lead.buffer("global_to_combined")?
                } else {
                    *pointers.get(*name).context("missing EXL3 packed route buffer")?
                };
                route_pointers[index + 1] = buffer.ptr;
                route_bytes[index + 1] = buffer.bytes as u64;
            }
        }
        // A singleton shares `arena`'s wire decode buffer when backed by an
        // `Exl3Workspace`, or owns its own when unshared.
        let wire = if modules.owner.wire.is_some() {
            let wire_bytes = meta.capacity * meta.hidden * 2;
            if let Some(arena) = shared.as_ref() {
                let invalid = || SharedWorkspaceError::Buffer {
                    name: "wire".into(),
                    bytes: wire_bytes,
                    dtype: "bytes".into(),
                };
                let buffer = arena.buffer("wire").ok_or_else(invalid)?;
                if buffer.device_id != device || buffer.bytes < wire_bytes
                    || arena.dtypes.get("wire").map(String::as_str) != Some("bytes") {
                    return Err(invalid().into());
                }
                Some(WireBuffer::Shared(CuteafdDeviceBuffer { bytes: wire_bytes, ..buffer }))
            } else {
                let tag = Tag::workspace("experts/exl3-wire");
                let alloc = if align.align_buffer("wire") {
                    DeviceAllocation::aligned_64k(library, wire_bytes, tag)?
                } else {
                    DeviceAllocation::new(library, wire_bytes, tag)?
                };
                Some(WireBuffer::Owned(alloc))
            }
        } else { None };
        if let Some((arena, _, rows)) = segment {
            let shared_segment_arena = match arena {
                SegmentArena::Owned(owned) => {
                    storage.push(owned);
                    None
                }
                SegmentArena::Shared(shared_slab) => Some(shared_slab),
            };
            return Ok(Self {
                wire, wire_rows: format == Exl3InputFormat::Fp8K32, _storage: storage,
                _shared_workspace: None, _shared_segment_arena: shared_segment_arena,
                _weights: weights, layers,
                route_pointers, route_bytes, output_element_bytes: info.output_element_bytes,
                fc2_dtype,
                output: pointers.get("output").copied(), device, hidden: meta.hidden, capacity: rows,
                group_rows, topk: meta.top_k, modules, library, row_addresses: true,
            });
        }
        Ok(Self {
            row_addresses: false,
            wire,
            wire_rows: format == Exl3InputFormat::Fp8K32,
            _storage: storage,
            _shared_workspace: shared,
            _shared_segment_arena: None,
            _weights: weights,
            layers,
            route_pointers,
            route_bytes,
            output_element_bytes: info.output_element_bytes,
            fc2_dtype,
            output: pointers.get("output").copied(),
            device,
            hidden: meta.hidden,
            capacity: meta.capacity,
            group_rows,
            topk: meta.top_k,
            modules,
            library,
        })
    }

    pub fn group_rows(&self) -> usize { self.group_rows }

    /// A FITQ WS A8 fused direct-reduce execution: it reduces every route into the
    /// token output itself, so only the weighted-sum launch serves it (there are no
    /// rotated FC2 rows for a partial or compressed-reply epilogue).
    pub fn fitq_ws_a8(&self) -> bool {
        self.modules.owner.meta.fitq_ws_a8.is_some()
    }

    pub(crate) fn hy4_header_ready(&self) -> bool {
        let owner = &self.modules.owner;
        self.wire.is_some() && owner.wire.as_ref().is_some_and(|w| w.supports_hy4_live())
            && owner.routes.as_ref().is_some_and(|r| owner.kernel.supports_header_core(r))
            && owner.kernel.supports_header_sum() && owner.hy4_m80_eligible
            && self.layers.iter().all(|layer| layer.as_ref().is_some_and(|l| l.sum.is_some() && l.output_slot == Some(1)
                && l.local_experts == 512 && l.svh.bytes >= 1024 * 1536 * 2))
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// The worker reports its common workspace once. Program-private storage
    /// includes both scratch and LUTs, so use ledger tags for classification.
    pub(super) fn append_census_views(&self, prefix: &str, views: &mut Vec<(String, CuteafdDeviceBuffer)>) {
        views.extend(self._storage.iter().enumerate()
            .map(|(index, allocation)| (format!("{prefix}.storage.{index}"), allocation.buffer)));
        if let Some(slab) = &self._shared_segment_arena {
            views.push((format!("{prefix}.shared_slab"), slab.buffer));
        }
        if let Some(wire) = &self.wire {
            views.push((format!("{prefix}.decoded"), wire.buffer()));
        }
        if let Some(output) = self.output {
            views.push((format!("{prefix}.output"), output));
        }
    }

    /// The token sums of the shared workspace, as many rows as the capacity.
    pub fn output(&self) -> Option<CuteafdDeviceBuffer> { self.output }
    pub fn output_element_bytes(&self) -> usize {
        self.output_element_bytes
    }
    pub fn fc2_dtype(&self) -> PartialFc2Dtype {
        self.fc2_dtype
    }
    /// Whether this execution reads its FP8 wire rows only through its own
    /// decode pass (one read of each row), rather than in the core.
    pub fn decodes_wire_rows(&self) -> bool {
        self.wire.is_some()
    }

    /// Privately allocated payload; shared arenas are counted once by their planner.
    pub fn workspace_bytes(&self) -> usize {
        self._storage.iter().map(|b| b.raw_buffer().bytes).sum::<usize>()
            + match &self.wire {
                Some(WireBuffer::Owned(allocation)) => allocation.raw_buffer().bytes,
                Some(WireBuffer::Shared(_)) | None => 0,
            }
    }

    /// # Safety
    /// Same stream, graph and buffer contract as `launch_layer`.
    pub unsafe fn launch(
        &mut self,
        inputs: [CuteafdDeviceBuffer; 3],
        rows: usize,
        stream: *mut c_void,
    ) -> Result<CuteafdDeviceBuffer> {
        self.launch_layer(0, inputs, rows, stream)
    }

    /// # Safety
    /// Inputs are BF16[rows,H] or FP8 wire[rows,H+H/32] as selected at setup,
    /// int32[rows,topk], FP32[rows,topk], contiguous
    /// on this owner device and live through completion. No overlapping input /
    /// workspace storage or concurrent use of this lane, including graph replay.
    pub unsafe fn launch_layer(
        &mut self,
        layer: usize,
        inputs: [CuteafdDeviceBuffer; 3],
        rows: usize,
        stream: *mut c_void,
    ) -> Result<CuteafdDeviceBuffer> {
        let output = self.output.context("EXL3 execution has no weighted token output")?;
        self.launch_layer_into(layer, inputs, rows, stream, output)
    }

    /// # Safety
    /// Same contract as `launch_layer`; output is an exclusive, aligned GPU or
    /// mapped-host allocation on this device, live through execution/graph replay.
    pub unsafe fn launch_layer_into(
        &mut self,
        layer: usize,
        inputs: [CuteafdDeviceBuffer; 3],
        rows: usize,
        stream: *mut c_void,
        output: CuteafdDeviceBuffer,
    ) -> Result<CuteafdDeviceBuffer> {
        // SAFETY: forwarded caller contract.
        unsafe { self.launch_rows_into(layer, inputs, rows, stream, output, None) }
    }

    /// # Safety
    /// Same contract as launch_layer_into. For live dispatch, retain and publish
    /// the rank header on the launch stream before every replay.
    pub(crate) unsafe fn launch_rows_into(&mut self, layer: usize, inputs: [CuteafdDeviceBuffer; 3], rows: usize,
        stream: *mut c_void, output: CuteafdDeviceBuffer,
        live: Option<(usize, cuteafd_ffi::DecodeStepHeaderDeviceRef)>) -> Result<CuteafdDeviceBuffer> {
        let mut inputs = inputs;
        let mut output = output;
        ensure!(!self.row_addresses, "EXL3 segment programs launch only merged waves");
        if let Some(shared) = &self._shared_workspace { shared.validate_stream(self.device, stream)?; }
        ensure!(
            rows > 0 && rows <= self.capacity,
            "EXL3 live rows exceed capacity"
        );
        ensure!(
            self.library.cuda_get_device()? == self.device,
            "EXL3 execution on wrong device"
        );
        for (buffer, bytes) in inputs.iter().zip([
            rows * if self.wire_rows { self.hidden + self.hidden / 32 } else { self.hidden * 2 },
            rows * self.topk * 4,
            rows * self.topk * 4,
        ]) {
            ensure!(
                !buffer.ptr.is_null()
                    && buffer.ptr as usize % 16 == 0
                    && buffer.bytes >= bytes
                    && buffer.device_id == self.device,
                "EXL3 input buffer contract mismatch"
            );
        }
        ensure!(
            !output.ptr.is_null()
                && output.ptr as usize % 16 == 0
                && output.device_id == self.device
                && output.bytes >= rows * self.hidden * self.output_element_bytes,
            "EXL3 output buffer contract mismatch"
        );
        let binding = self.layers.get_mut(layer).and_then(Option::as_mut).context("EXL3 layer is not bound")?;
        ensure!(
            binding.core_output_slot.is_none() || binding.runs_ws_a8_prefill,
            "FITQ WS A8 prefill cannot launch on partial-residency layer {:?} \
             (prefill runs on Sparks; partial layers execute decode capacities only)",
            binding.layer
        );
        if let Some(decoded) = &self.wire {
            let decoded_buf = decoded.buffer();
            let wire = self.modules.owner.wire.as_ref().context("missing retained EXL3 wire decoder")?;
            if let Some((n, step)) = live {
                wire.decode_hy4_live(inputs[0], decoded_buf, n, rows, step, stream)?;
            } else {
                wire.decode(inputs[0], decoded_buf, rows, stream)?;
            }
            inputs[0] = decoded_buf;
        }
        if let Some(routes) = &self.modules.owner.routes {
            self.route_pointers[0] = inputs[1].ptr;
            self.route_pointers[1] = binding.expert_map.ptr;
            self.route_bytes[1] = binding.expert_map.bytes as u64;
            // Router views may expose only live IDs; metadata scratch retains
            // its compiled capacity while all input reads are live-row bounded.
            self.route_bytes[0] = inputs[1].bytes as u64;
            if live.is_none() {
                routes.launch(&self.route_pointers, &self.route_bytes, rows as i32, stream)?;
            }
        }
        binding.core.bind(&inputs, rows);
        if let Some(slot) = binding.core_output_slot { binding.core.pointers[slot] = output.ptr; }
        let output_slot = binding.output_slot.context("EXL3 execution has no weighted sum epilogue")?;
        let sum = binding.sum.as_mut().context("EXL3 execution has no weighted sum epilogue")?;
        sum.bind(&inputs, rows);
        sum.pointers[output_slot] = output.ptr;
        // The packed core is a full-grid cooperative launch (SMs * blocks_per_sm):
        // fork b12x/moe/_shared/kernels/w4a16/mixed_trellis.py:973-978;
        // its grid barriers are at :1142/:1314. See stream-wait redesign #104.
        // Every resident peer waiter on this device must run on this producer
        // stream or behind its completion event; one independent spinner can
        // prevent the entire cooperative grid from becoming resident forever.
        let owner = &self.modules.owner;
        if let Some((n, step)) = live {
            let routes = owner.routes.as_ref().context("missing Hy4 m80 routes")?;
            let views = std::array::from_fn(|i| CuteafdDeviceBuffer {
                ptr: self.route_pointers[i], bytes: self.route_bytes[i] as usize,
                device_id: self.device, flags: 0,
            });
            let epilogue = [binding.fc2, output, inputs[2], inputs[1], binding.expert_map, binding.svh];
            ensure!(sum.pointers == epilogue.map(|b| b.ptr) && sum.scalars == [1024, 512, rows as i32],
                "Hy4 live sum differs from bound exact operands");
            // SAFETY: paired launch uses the canonical layer's retained weights,
            // workspace, rank stream and bound operands. No separate route launch.
            unsafe {
                owner.kernel.launch_header_core(routes, &views, &binding.core.pointers,
                    &binding.core.scalars, step, n, stream)?;
                owner.kernel.launch_header_sum(&epilogue, step, n, rows, stream)?;
            }
        } else {
            owner.kernel.launch_core(&binding.core.pointers, &binding.core.scalars, stream)?;
            owner.kernel.launch_sum(&sum.pointers, &sum.scalars, stream)?;
        }
        output.bytes = rows * self.hidden * self.output_element_bytes;
        Ok(output)
    }

    /// One merged wave through a row-addressed program: `inputs[0]` is the
    /// Int64 input-address table (each row's staged wire bytes), `outputs`
    /// the host-packed Int64 reply-row addresses copied into the arena's
    /// output table on `stream`, then route preparation, core and sum.
    ///
    /// # Safety
    /// Every addressed input and output row, both tables and the routes stay
    /// live and unmodified until this wave's work on `stream` completes.
    pub unsafe fn launch_layer_segments(&mut self, layer: usize, inputs: [CuteafdDeviceBuffer; 3],
        outputs: CuteafdDeviceBuffer, rows: usize, stream: *mut c_void) -> Result<()> {
        ensure!(self.row_addresses, "EXL3 merged waves need a row-addressed program");
        ensure!(rows > 0 && rows <= self.capacity, "EXL3 merged rows exceed the admitted arena");
        ensure!(self.library.cuda_get_device()? == self.device, "EXL3 execution on wrong device");
        let table = self.output.context("EXL3 segment program lacks its output table")?;
        ensure!(outputs.bytes >= rows * 8 && table.bytes >= rows * 8 && outputs.device_id == self.device,
            "EXL3 segment output-address table mismatch");
        // SAFETY: both tables are live device memory of at least `rows` addresses.
        unsafe { self.library.copy_d2d_async(CuteafdDeviceBuffer { bytes: rows * 8, ..table }, outputs, rows * 8, stream)?; }
        // SAFETY: forwarded caller contract.
        unsafe { self.launch_layer_segments_core(layer, inputs, rows, stream)?; }
        let binding = self.layers.get_mut(layer).and_then(Option::as_mut).context("EXL3 layer is not bound")?;
        let sum = binding.sum.as_mut().context("EXL3 segment program has no weighted sum")?;
        sum.bind(&inputs, rows);
        self.modules.owner.kernel.launch_sum(&sum.pointers, &sum.scalars, stream)?;
        Ok(())
    }

    /// One merged wave's row-addressed core only (route preparation, gate/up
    /// and down into FC2, in wave-row order), for the per-member partial-reply
    /// or compressed-reply epilogue that follows on `stream`: the same core as
    /// [`Self::launch_layer_segments`] without the weighted sum.
    ///
    /// # Safety
    /// As [`Self::launch_layer_segments`]; the caller runs every member's
    /// epilogue on `stream` before a later wave reuses the arena's FC2.
    pub unsafe fn launch_layer_segments_core(&mut self, layer: usize, inputs: [CuteafdDeviceBuffer; 3],
        rows: usize, stream: *mut c_void) -> Result<PartialSources> {
        ensure!(self.row_addresses, "EXL3 merged waves need a row-addressed program");
        ensure!(rows > 0 && rows <= self.capacity, "EXL3 merged rows exceed the admitted arena");
        ensure!(self.library.cuda_get_device()? == self.device, "EXL3 execution on wrong device");
        for (buffer, bytes) in inputs.iter().zip([rows * 8, rows * self.topk * 4, rows * self.topk * 4]) {
            ensure!(!buffer.ptr.is_null() && buffer.ptr as usize % 8 == 0 && buffer.bytes >= bytes
                && buffer.device_id == self.device, "EXL3 segment input contract mismatch");
        }
        let binding = self.layers.get_mut(layer).and_then(Option::as_mut).context("EXL3 layer is not bound")?;
        if let Some(routes) = &self.modules.owner.routes {
            self.route_pointers[0] = inputs[1].ptr;
            self.route_pointers[1] = binding.expert_map.ptr;
            self.route_bytes[1] = binding.expert_map.bytes as u64;
            self.route_bytes[0] = inputs[1].bytes as u64;
            routes.launch(&self.route_pointers, &self.route_bytes, rows as i32, stream)?;
        }
        binding.core.bind(&inputs, rows);
        self.modules.owner.kernel.launch_core(&binding.core.pointers, &binding.core.scalars, stream)?;
        Ok(PartialSources { fc2: binding.fc2, fc2_dtype: self.fc2_dtype, svh: binding.svh, expert_map: binding.expert_map,
            local_experts: binding.local_experts, experts: binding.expert_map.bytes / 4 })
    }

    /// The core only (wire decode, routes, gate/up and down into FC2), for a
    /// partial-reply or fused compressed-sum epilogue.
    ///
    /// # Safety
    /// Same contract as `launch_layer`; the caller runs the epilogue on `stream`
    /// before any later launch reuses the FC2 workspace.
    pub unsafe fn launch_layer_core(&mut self, layer: usize, inputs: [CuteafdDeviceBuffer; 3], rows: usize,
        stream: *mut c_void) -> Result<PartialSources> {
        ensure!(!self.row_addresses, "EXL3 segment programs launch only merged waves");
        let mut inputs = inputs;
        if let Some(shared) = &self._shared_workspace { shared.validate_stream(self.device, stream)?; }
        ensure!(rows > 0 && rows <= self.capacity, "EXL3 live rows exceed capacity");
        ensure!(self.library.cuda_get_device()? == self.device, "EXL3 execution on wrong device");
        for (buffer, bytes) in inputs.iter().zip([
            rows * if self.wire_rows { self.hidden + self.hidden / 32 } else { self.hidden * 2 },
            rows * self.topk * 4,
            rows * self.topk * 4,
        ]) {
            ensure!(!buffer.ptr.is_null() && buffer.ptr as usize % 16 == 0
                && buffer.bytes >= bytes && buffer.device_id == self.device,
                "EXL3 input buffer contract mismatch");
        }
        let binding = self.layers.get_mut(layer).and_then(Option::as_mut).context("EXL3 layer is not bound")?;
        // The A8 direct-reduce leaves its accumulator for the finalize: it serves no
        // partial or compressed epilogue.
        ensure!(binding.core_output_slot.is_none(), "FITQ WS A8 executions launch with their token sum");
        if let Some(decoded) = &self.wire {
            let decoded_buf = decoded.buffer();
            self.modules.owner.wire.as_ref().context("missing retained EXL3 wire decoder")?.decode(inputs[0], decoded_buf, rows, stream)?;
            inputs[0] = decoded_buf;
        }
        if let Some(routes) = &self.modules.owner.routes {
            self.route_pointers[0] = inputs[1].ptr;
            self.route_pointers[1] = binding.expert_map.ptr;
            self.route_bytes[1] = binding.expert_map.bytes as u64;
            self.route_bytes[0] = inputs[1].bytes as u64;
            routes.launch(&self.route_pointers, &self.route_bytes, rows as i32, stream)?;
        }
        binding.core.bind(&inputs, rows);
        self.modules.owner.kernel.launch_core(&binding.core.pointers, &binding.core.scalars, stream)?;
        Ok(PartialSources { fc2: binding.fc2, fc2_dtype: self.fc2_dtype, svh: binding.svh, expert_map: binding.expert_map,
            local_experts: binding.local_experts, experts: binding.expert_map.bytes / 4 })
    }
}

#[cfg(test)]
#[path = "execution/shared_tests.rs"]
mod shared_tests;

#[cfg(test)]
#[path = "execution/fitq2_slot_device_tests.rs"]
mod fitq2_slot_device_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "pinned Hy4-Flash coordinator m80 AOT and stock placement inputs"]
    fn installed_hy4_flash_m80_table_identity() -> Result<()> {
        let root = PathBuf::from(std::env::var("CUTEAFD_TEST_HY4_M80")?);
        let stock = PathBuf::from(std::env::var("CUTEAFD_PROGRAM_MANIFEST")?);
        for tp in [1, 2] {
            let stock_dir = stock.parent().unwrap().join("exl3/exl3-hy4f-k45-mul1")
                .join(format!("rtx-tp{tp}/m80"));
            let live_dir = root.join(format!("tp{tp}"));
            let read = |dir: &Path| -> Result<Manifest> {
                Ok(serde_json::from_slice(&std::fs::read(dir.join("v41_exl3.json"))?)?)
            };
            let base = read(&stock_dir)?;
            let mut meta = read(&live_dir)?;
            assert!(!base.hy4_m80_eligible(|| panic!("stock modules need no device query")));
            assert!(meta.hy4_m80_eligible(|| Ok(188)));
            assert!(!meta.hy4_m80_eligible(|| anyhow::bail!("SM count unavailable")));
            let compiled = meta.sms;
            for export in [84, 88, 89, 188] {
                meta.sms = export;
                for device in [70, 84, 88, 89, 170, 188] {
                    assert_eq!(meta.hy4_m80_eligible(|| Ok(device)), export >= 89 && device >= 89,
                        "TP{tp} m80 eligibility at {export} export SMs and {device} device SMs");
                }
            }
            meta.sms = compiled;
            meta.validate_native_contract()?;
            assert_eq!(meta.intermediate, 1536 / tp);
            for (a, b) in meta.objects.iter().zip(&base.objects) {
                assert_eq!(a.pointer_slots, b.pointer_slots);
                assert_eq!(a.scalar_slots, b.scalar_slots);
            }
            let plan = |dir: &Path| Exl3Execution::plan(dir, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum);
            assert_eq!(plan(&live_dir)?, plan(&stock_dir)?);
            let core = meta.header_core.as_mut().unwrap();
            core.pointer_slots.swap(18, 19);
            assert!(!meta.hy4_m80_tables());
            meta.header_core.as_mut().unwrap().pointer_slots.swap(18, 19);
            meta.header_sum.as_mut().unwrap().scalar_slots.swap(0, 1);
            assert!(!meta.hy4_m80_tables());
            meta.header_sum.as_mut().unwrap().scalar_slots.swap(0, 1);
            assert!(meta.hy4_m80_tables());
            meta.tile = base.tile.map(|mut tile| { tile[0] /= 2; tile });
            assert!(!meta.hy4_m80_tables());
            println!("TP{tp} paired and exact m80 workspace bytes = {}", plan(&live_dir)?);
        }
        Ok(())
    }

    /// A GLM Flash TP2 MCG merged-wave program, as the exporter records it.
    fn segment_manifest() -> serde_json::Value {
        use cuteafd_core::spark_executions::Exl3SegmentGeometry;
        let geometry = Exl3SegmentGeometry::for_spark(4096, 1024, 8, 288);
        let (layout, _) = geometry.named_layout(geometry.maximum).unwrap();
        let regions: Vec<_> = layout.iter().map(|&(name, offset, bytes)|
            serde_json::json!({"name": name, "offset": offset, "bytes": bytes})).collect();
        serde_json::json!({
            "schema": "cuteafd.v41-exl3-aot.v1", "output_dtype": "bf16", "sparkinfer_revision": "test",
            "hidden": 4096, "intermediate": 1024, "experts": 288, "capacity": 8192, "top_k": 8, "bits": [3, 4],
            "swiglu_limit": null, "direct": false, "route_block": 64, "sms": 48,
            "blocks_per_sm": 1, "objects": [], "row_addresses": true, "input_format": "e4m3_k32",
            "buffers": {"workspace": {"bytes": layout[11].2, "dtype": "torch.int32", "allocation": "workspace",
                "zero_on_create": true}},
            "segment_geometry": geometry, "segment_scratch_regions": regions,
            "trellis_lut": {"file": "trellis_lut.bin", "bytes": Exl3SegmentGeometry::LUT_BYTES, "sha256": "test"}})
    }

    #[test]
    fn bf16_reply_segments_read_wire_rows_in_a16_and_hold_the_shared_arena() -> Result<()> {
        let parse = |value: serde_json::Value| serde_json::from_value::<Manifest>(value);
        let manifest = parse(segment_manifest())?;
        let geometry = manifest.segment_geometry()?;
        // The arena is uninitialized memory: the bind zeroes the workspace, at its extent for any admitted rows.
        for rows in [1u32, 2752, 5504] {
            let (layout, _) = geometry.named_layout(rows).unwrap();
            let regions = layout.iter().map(|&(name, offset, bytes)| (name.to_owned(), (offset as usize, bytes as usize)))
                .collect::<BTreeMap<_, _>>();
            let (offset, bytes) = regions["workspace"];
            assert_eq!(manifest.segment_buffers(&regions)?, [("workspace".to_owned(), offset, bytes, true)], "rows {rows}");
        }
        let mut drifted = segment_manifest();
        drifted["segment_scratch_regions"][11]["bytes"] = 16.into();
        assert!(parse(drifted)?.segment_geometry().unwrap_err().to_string().contains("shared formula"));
        for (key, value) in [("input_format", "bf16"), ("activations", "a8"), ("output_dtype", "fp32")] {
            let mut other = segment_manifest();
            other[key] = value.into();
            assert!(parse(other)?.segment_geometry().unwrap_err().to_string().contains("row-addressed A16 program"), "{key}");
        }
        Ok(())
    }

    #[test]
    fn shared_segment_zeroed_check_allows_only_workspace_and_refuses_other_zeroed_buffers() -> Result<()> {
        let parse = |value: serde_json::Value| serde_json::from_value::<Manifest>(value);
        parse(segment_manifest())?.validate_shared_segment_zeroed()?;
        // Any additional zero_on_create owner buffer must fail closed before sharing a slab.
        let mut extra = segment_manifest();
        extra["buffers"]["fc1_scratch"] = serde_json::json!({
            "bytes": 16, "dtype": "torch.int32", "allocation": "fc1_scratch", "zero_on_create": true
        });
        let err = parse(extra)?.validate_shared_segment_zeroed().unwrap_err().to_string();
        assert!(err.contains("fc1_scratch"), "{err}");
        // A zero_on_create alias pointing to workspace or another owner also fails closed.
        let mut alias = segment_manifest();
        alias["buffers"]["ws_alias"] = serde_json::json!({
            "bytes": 16, "dtype": "torch.int32", "allocation": "workspace", "zero_on_create": true
        });
        assert!(parse(alias)?.validate_shared_segment_zeroed().is_err());
        let mut misbound = segment_manifest();
        misbound["buffers"]["workspace"]["allocation"] = serde_json::json!("fc1");
        assert!(parse(misbound)?.validate_shared_segment_zeroed().is_err());
        Ok(())
    }

    /// #802: a Q tier binds its row scales 16 bytes into their buffer, past the header whose last word
    /// is `fp32(unit) / 2`; a table without a valid header never binds, and other codes' carry none.
    #[test]
    fn fitq_q_row_scales_bind_past_their_unit_header() {
        use cuteafd_loader_placement::V41Exl3ResidentBuffer;
        let mut host = [0u8; 48];
        let buffer = CuteafdDeviceBuffer { ptr: host.as_mut_ptr().cast(), bytes: 48, ..Default::default() };
        for (bits, offset) in [(2020, 16), (2030, 16), (10325, 16), (10235, 16), (10345, 16), (1035, 16), (4, 0), (1046, 0)] {
            let rows = fitq_row_scale_rows(bits, buffer).unwrap();
            assert_eq!((rows.ptr as usize - buffer.ptr as usize, rows.bytes), (offset, 48 - offset), "{bits}");
        }
        assert!(fitq_row_scale_rows(10325, CuteafdDeviceBuffer { bytes: 12, ..buffer }).is_err());
        let table = |bytes, initial_words: &[i32]| V41Exl3ResidentBuffer {
            name: "tier0_w2_srow".into(), bytes, initial_words: initial_words.to_vec() };
        let half = (f32::from_bits(0x3e05_617a) * 0.5).to_bits() as i32;
        fitq_q_unit_header(10325, &table(32, &[0, 0, 0, half])).unwrap();
        fitq_q_unit_header(4, &table(32, &[])).unwrap();
        for (bits, bad) in [(10325, table(32, &[])), (10325, table(16, &[0, 0, 0, half])), (10325, table(32, &[0, 0, half])),
            (10325, table(32, &[half, 0, 0, half])), (10325, table(32, &[0; 4])),
            (10325, table(32, &[0, 0, 0, f32::NAN.to_bits() as i32])), (10325, table(32, &[0, 0, 0, (-1f32).to_bits() as i32])),
            (4, table(32, &[0, 0, 0, half]))] {
            assert!(fitq_q_unit_header(bits, &bad).unwrap_err().to_string().contains("tier0_w2_srow"));
        }
    }

    #[test]
    fn serial_workspace_refuses_different_stream_or_device_with_typed_error() {
        let stream = 16usize as *mut c_void;
        let arena = Exl3Workspace { backing: WorkspaceBacking::Separate(BTreeMap::new()), dtypes: BTreeMap::new(),
            align: Exl3WorkspaceAlign::Standard, serial: Some((1, stream)), output: None };
        assert!(arena.validate_stream(1, stream).is_ok());
        for (device, stream) in [(0, stream), (1, 32usize as *mut c_void)] {
            let error = arena.validate_stream(device, stream).unwrap_err();
            assert!(matches!(error.downcast_ref::<SharedWorkspaceError>(), Some(SharedWorkspaceError::ExecutionOwner)));
        }
    }

    #[test]
    fn fp32_reply_segments_read_bf16_rows_and_write_fp32_sums() -> Result<()> {
        use cuteafd_core::spark_executions::{Exl3SegmentGeometry, EXL3_SEGMENT_REGIONS};
        use cuteafd_loader_placement::{V41Exl3Layer, V41Exl3Residency, V41Exl3ResidentBuffer};
        let geometry = cuteafd_core::ExpertGeometry::ERNIE55_FLASH;
        let residency = |experts: usize, codebook| V41Exl3Residency {            layer: V41Exl3Layer::Backbone(3), world: 2, rank: 0, ep_groups: 1, ep_rank: 0, total_experts: experts,
            codebook, ergo_unit_major: false, ergo_spark_grouped: false, fitq2_abi: Default::default(),
            partial_residency: false, resident_bitset: None,
            intermediate_start: 0, experts, intermediate: 1024,
            tiers: vec![4, 5], projection_counts: vec![], loads: vec![], unit_map: None,
            buffers: vec![V41Exl3ResidentBuffer { name: "descriptor_map".into(), bytes: 3 * experts * 2 * 4,
                initial_words: vec![0; 3 * experts * 2] }],
        };
        let layout = residency(geometry.experts as usize, cuteafd_loader_io::Exl3Codebook::Mul1);
        let spec = Exl3SegmentGeometry::for_spark(geometry.hidden, 1024, geometry.topk, geometry.experts);
        let (offsets, _) = spec.layout(spec.maximum).unwrap();
        let regions: Vec<_> = EXL3_SEGMENT_REGIONS.into_iter().zip(offsets).zip(spec.regions(spec.maximum).unwrap())
            .map(|((name, offset), bytes)| serde_json::json!({"name":name, "offset":offset, "bytes":bytes})).collect();
        let segment = serde_json::json!({
            "schema":"cuteafd.v41-exl3-aot.v1", "output_dtype":"fp32", "sparkinfer_revision":"test",
            "hidden":geometry.hidden, "intermediate":1024, "experts":geometry.experts, "capacity":spec.maximum,
            "top_k":geometry.topk, "bits":[4,5], "swiglu_limit":null, "activation":"situ", "codebook":"mul1",
            "direct":false, "sms":48, "blocks_per_sm":1, "buffers":{}, "objects":[], "route_block":spec.block,
            "row_addresses":true, "input_format":"bf16", "segment_geometry":spec,
            "segment_scratch_regions":regions,
            "trellis_lut":{"file":"lut","bytes":Exl3SegmentGeometry::LUT_BYTES,"sha256":"test"}
        });
        let manifest = |value: serde_json::Value| serde_json::from_value::<Manifest>(value);
        manifest(segment.clone())?.validate_residency(&layout, geometry)?;
        assert_eq!(manifest(segment.clone())?.segment_geometry()?, spec);
        let root = tempfile::tempdir()?;
        std::fs::write(root.path().join("v41_exl3.json"), serde_json::to_vec(&segment)?)?;
        assert!(Exl3Execution::segment_input_format(root.path())? == Exl3InputFormat::Bf16);
        // Wire ingress or a BF16 reply is not ERNIE's contract, and an FP32
        // program from wire rows is no shipped contract at all.
        for (key, bad) in [("input_format", "e4m3_k32"), ("output_dtype", "bf16")] {
            let mut invalid = segment.clone();
            invalid[key] = bad.into();
            assert!(manifest(invalid.clone())?.validate_residency(&layout, geometry).is_err(), "{key}");
        }
        let mut wire = segment.clone();
        wire["input_format"] = "e4m3_k32".into();
        assert!(manifest(wire)?.segment_geometry().is_err());
        // Only FP32-reply families ship FP32 segments programs.
        let glm = cuteafd_core::ExpertGeometry::GLM5;
        let mut other = segment.clone();
        for (key, value) in [("hidden", serde_json::json!(glm.hidden)), ("experts", glm.experts.into()),
            ("top_k", glm.topk.into()), ("swiglu_limit", serde_json::json!(glm.swiglu_limit())),
            ("activation", "silu".into())] {
            other[key] = value;
        }
        other.as_object_mut().unwrap().remove("codebook");
        let glm_layout = residency(glm.experts as usize, cuteafd_loader_io::Exl3Codebook::Mcg);
        let error = manifest(other)?.validate_residency(&glm_layout, glm).unwrap_err();
        assert!(error.to_string().contains("FP32-reply families"), "{error}");
        Ok(())
    }

    #[test]
    fn planned_residency_refuses_mismatched_code_before_allocation() -> Result<()> {
        use cuteafd_loader_placement::{V41Exl3Layer, V41Exl3Residency, V41Exl3ResidentBuffer};
        use cuteafd_core::tp_units::{RankUnits, UnitRule};
        let geometry = cuteafd_core::ExpertGeometry::GLM5;
        let root = tempfile::tempdir()?;
        for compact in [false, true] {
            let rows = if compact { 7 } else { 3 };
            let mut layout = V41Exl3Residency {                layer: V41Exl3Layer::Backbone(3), world: 6, rank: 0, ep_groups: 1, ep_rank: 0, total_experts: geometry.experts as usize,
                codebook: cuteafd_loader_io::Exl3Codebook::Mcg, ergo_unit_major:false, ergo_spark_grouped:false, fitq2_abi:Default::default(),
                partial_residency: false, resident_bitset: None,
                intermediate_start: 0, experts: geometry.experts as usize, intermediate: 384,
                tiers: vec![4, 5], projection_counts: vec![], loads: vec![],
                unit_map: compact.then(|| RankUnits::new(UnitRule::Rotated,
                    geometry.experts as usize, geometry.intermediate as usize, 128, 3, 6, 0)).transpose()?,
                buffers: vec![V41Exl3ResidentBuffer { name: "descriptor_map".into(),
                    bytes: rows * geometry.experts as usize * 2 * 4,
                    initial_words: vec![0; rows * geometry.experts as usize * 2] }],
            };
            assert_eq!(layout.aot_layout(), if compact { "tp6-compact-rank0" } else { "tp6-rank0" });
            let metadata = serde_json::json!({
                "schema":"cuteafd.v41-exl3-aot.v1", "output_dtype":"bf16", "sparkinfer_revision":"test",
                "hidden":geometry.hidden,"intermediate":384,"experts":geometry.experts,"capacity":16,
                "top_k":geometry.topk,"bits":[4,5],"swiglu_limit":geometry.swiglu_limit(),
                "direct":false,"sms":48,"blocks_per_sm":1,"buffers":{},"objects":[],
                "descriptor_rows":rows,"native_info_version":if compact { 3 } else { 2 },
                "trellis_lut":{"file":"lut","bytes":16,"sha256":"test"}
            });
            let path = root.path().join("v41_exl3.json");
            std::fs::write(&path, serde_json::to_vec(&metadata)?)?;
            Exl3Execution::validate_planned_residency(root.path(), &layout, geometry)?;
            if compact {
                use cuteafd_core::spark_executions::{Exl3SegmentGeometry, EXL3_SEGMENT_REGIONS};
                let spec = Exl3SegmentGeometry::for_spark(geometry.hidden, 384, geometry.topk, geometry.experts);
                let (offsets, _) = spec.layout(spec.maximum).unwrap();
                let regions: Vec<_> = EXL3_SEGMENT_REGIONS.into_iter().zip(offsets)
                    .zip(spec.regions(spec.maximum).unwrap()).map(|((name, offset), bytes)|
                        serde_json::json!({"name":name, "offset":offset, "bytes":bytes})).collect();
                let mut segment = metadata.clone();
                segment["row_addresses"] = true.into();
                segment["input_format"] = "e4m3_k32".into();
                segment["route_block"] = spec.block.into();
                segment["capacity"] = spec.maximum.into();
                segment["segment_geometry"] = serde_json::to_value(spec)?;
                segment["segment_scratch_regions"] = regions.into();
                segment["trellis_lut"]["bytes"] = Exl3SegmentGeometry::LUT_BYTES.into();
                let validate = |value| serde_json::from_value::<Manifest>(value)?.validate_residency(&layout, geometry);
                validate(segment.clone())?;
                for (field, bad, expected) in [
                    ("trellis_lut", serde_json::json!({"file":"lut","bytes":16,"sha256":"test"}), "LUT extent"),
                    ("codebook", "fitq".into(), "slot-class programs"),
                    ("activation", "relu2".into(), "gated MCG or MUL1"),
                ] {
                    let mut invalid = segment.clone();
                    invalid[field] = bad;
                    if field == "codebook" {
                        let stale = serde_json::from_value::<Manifest>(invalid.clone())?;
                        assert!(stale.validate_native_contract().unwrap_err().to_string().contains("fitq_abi"));
                        invalid["fitq_abi"] = 1.into();
                    }
                    let error = serde_json::from_value::<Manifest>(invalid)?.validate_native_contract().unwrap_err();
                    assert!(error.to_string().contains(expected), "{field}: {error}");
                }
                for (key, bad) in [("descriptor_rows", 3.into()), ("native_info_version", 2.into()),
                    ("row_addresses", false.into()), ("input_format", "bf16".into()), ("direct", true.into()),
                    ("capacity", 4096.into()), ("route_block", 32.into()), ("output_dtype", "fp32".into()),
                    ("segment_scratch_regions", serde_json::json!([]))] {
                    let mut invalid = segment.clone();
                    invalid[key] = bad;
                    assert!(validate(invalid).is_err(), "{key}");
                }
            }
            // Codebook mismatch between export manifest and resident checkpoint layout fails closed.
            layout.codebook = cuteafd_loader_io::Exl3Codebook::Mul1;
            assert!(Exl3Execution::validate_planned_residency(root.path(), &layout, geometry).is_err());
            let mut mul1_meta = metadata.clone();
            mul1_meta["codebook"] = serde_json::json!("mul1");
            std::fs::write(&path, serde_json::to_vec(&mul1_meta)?)?;
            Exl3Execution::validate_planned_residency(root.path(), &layout, geometry)?;
            layout.codebook = cuteafd_loader_io::Exl3Codebook::Mcg;
            assert!(Exl3Execution::validate_planned_residency(root.path(), &layout, geometry).is_err());
            std::fs::write(&path, serde_json::to_vec(&metadata)?)?;
            // Exercise the worker's full capacity preflight with only metadata:
            // no native library, weight files, or device arenas exist here.
            let worker = root.path().join("worker");
            let capacities = cuteafd_core::Exl3RowPolicy::active().capacities(16)?;
            for capacity in &capacities {
                let directory = worker.join(format!("m{capacity}"));
                std::fs::create_dir_all(&directory)?;
                std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&metadata)?)?;
            }
            super::super::worker::Exl3Worker::validate_planned_residency(
                &worker, 16, Exl3Exports::default(), &layout, geometry)?;
            for capacity in &capacities {
                let path = worker.join(format!("m{capacity}/v41_exl3.json"));
                let mut changed = metadata.clone();
                changed["hidden"] = serde_json::json!(128);
                std::fs::write(&path, serde_json::to_vec(&changed)?)?;
                assert!(super::super::worker::Exl3Worker::validate_planned_residency(
                    &worker, 16, Exl3Exports::default(), &layout, geometry).is_err(), "m{capacity}");
                std::fs::write(&path, serde_json::to_vec(&metadata)?)?;
            }
            for (field, value) in [("intermediate", serde_json::json!(256)),
                ("hidden", serde_json::json!(128)), ("experts", serde_json::json!(1)),
                ("bits", serde_json::json!([3,4])), ("top_k", serde_json::json!(1)),
                ("swiglu_limit", serde_json::json!(10.0)),
                ("descriptor_rows", serde_json::json!(if compact { 3 } else { 7 })),
                ("native_info_version", serde_json::json!(9))] {
                let mut changed = metadata.clone();
                changed[field] = value;
                std::fs::write(&path, serde_json::to_vec(&changed)?)?;
                assert!(Exl3Execution::validate_planned_residency(root.path(), &layout, geometry).is_err(), "{field}");
            }
            std::fs::write(&path, serde_json::to_vec(&metadata)?)?;
            layout.buffers[0].initial_words.pop();
            assert!(Exl3Execution::validate_planned_residency(root.path(), &layout, geometry).is_err());
        }
        Ok(())
    }

    #[test]
    fn mul1_checkpoint_with_only_installed_mcg_programs_fails_closed_with_actionable_error() -> Result<()> {
        use cuteafd_loader_placement::{V41Exl3Layer, V41Exl3Residency, V41Exl3ResidentBuffer};
        let root = tempfile::tempdir()?;
        let lib_dir = root.path().join("lib");
        let native_lib = lib_dir.join("libcuteafd_native.so");
        std::fs::create_dir_all(&lib_dir)?;
        std::fs::write(&native_lib, b"")?;

        let geometry = cuteafd_core::expert_geometry();
        let family = geometry.family().unwrap();
        let tiers = [4usize, 5usize];
        let mcg_pkg = super::super::package_name_for(family, &tiers, cuteafd_loader_io::Exl3Codebook::Mcg);
        let mul1_pkg = super::super::package_name_for(family, &tiers, cuteafd_loader_io::Exl3Codebook::Mul1);
        assert_eq!(mul1_pkg, format!("{mcg_pkg}-mul1"));

        // Install a complete MCG package tree on disk (both Spark TP6 and RTX TP1),
        // with NO -mul1 package installed.
        let lock: serde_json::Value = serde_json::from_str(include_str!("../../../../../../../third_party/sparkinfer.lock.json"))?;
        for (sublayout, out_dtype, width) in [("tp6-rank0", "bf16", 384), ("rtx-tp1", "fp32", geometry.intermediate)] {
            for capacity in cuteafd_core::EXL3_CAPACITIES {
                let dir = lib_dir.join("exl3").join(&mcg_pkg).join(sublayout).join(format!("m{capacity}"));
                std::fs::create_dir_all(&dir)?;
                let meta = serde_json::json!({
                    "schema": "cuteafd.v41-exl3-aot.v1",
                    "sparkinfer_revision": lock["revision"],
                    "hidden": geometry.hidden,
                    "intermediate": width,
                    "experts": geometry.experts,
                    "capacity": capacity,
                    "top_k": geometry.topk,
                    "bits": tiers,
                    "output_dtype": out_dtype,
                    "swiglu_limit": serde_json::Value::Null,
                    "direct": false,
                    "sms": 48,
                    "blocks_per_sm": 1,
                    "tile": [64, 128, 64, 128],
                    "objects": [],
                    "buffers": {
                        "output": {"bytes": capacity as usize * geometry.hidden as usize * 4,
                                   "allocation": "output", "dtype": "f32", "zero_on_create": false}
                    },
                    "trellis_lut": {"file": "lut", "bytes": 16, "sha256": "test"}
                });
                std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&meta)?)?;
            }
        }

        let mul1_spark_dir = super::super::aot_layout_directory_for(
            &native_lib, &tiers, cuteafd_loader_io::Exl3Codebook::Mul1, "tp6-rank0");
        assert!(mul1_spark_dir.to_string_lossy().contains(&mul1_pkg));
        assert!(!mul1_spark_dir.exists(), "MUL1 package must not exist");

        let mul1_residency = V41Exl3Residency {            layer: V41Exl3Layer::Backbone(3),
            world: 6,
            rank: 0,
            ep_groups: 1,
            ep_rank: 0,
            total_experts: geometry.experts as usize,
            codebook: cuteafd_loader_io::Exl3Codebook::Mul1, ergo_unit_major:false, ergo_spark_grouped:false, fitq2_abi:Default::default(),
            partial_residency: false, resident_bitset: None,
            intermediate_start: 0,
            experts: geometry.experts as usize,
            intermediate: 384,
            tiers: tiers.to_vec(),
            projection_counts: vec![],
            loads: vec![],
            unit_map: None,
            buffers: vec![V41Exl3ResidentBuffer {
                name: "descriptor_map".into(),
                bytes: 4 * 3 * 2 * geometry.experts as usize,
                initial_words: vec![0; 3 * 2 * geometry.experts as usize],
            }],
        };

        let worker_err = super::super::worker::Exl3Worker::validate_planned_residency(
            &mul1_spark_dir, 80, Exl3Exports::default(), &mul1_residency, geometry,
        ).unwrap_err();
        let worker_msg = format!("{worker_err:#}");
        assert!(worker_msg.contains("EXL3 MUL1 routed-expert programs are not exported"), "{worker_msg}");
        assert!(worker_msg.contains(&format!("only MCG package {mcg_pkg} is installed")), "{worker_msg}");
        assert!(worker_msg.contains("refusing fallback to MCG"), "{worker_msg}");
        assert!(worker_msg.contains("--codebook mul1"), "{worker_msg}");

        let plan_err = super::super::worker::Exl3Worker::plan(
            &mul1_spark_dir, 80, Exl3Exports::default(), Exl3Epilogue::Sum,
        ).unwrap_err();
        let plan_msg = format!("{plan_err:#}");
        assert!(plan_msg.contains("EXL3 MUL1 routed-expert programs are not exported"), "{plan_msg}");
        assert!(plan_msg.contains("refusing fallback to MCG"), "{plan_msg}");

        let mul1_rtx_dir = super::super::aot_layout_directory_for(
            &native_lib, &tiers, cuteafd_loader_io::Exl3Codebook::Mul1, "rtx-tp1");
        let rtx_err = crate::shared::experts::rtx::exl3::Exl3Tp2::whole_workspace_bytes(
            &mul1_rtx_dir, 80, geometry, crate::shared::experts::rtx::RtxSelectionPolicy::CanonicalDecode,
        ).unwrap_err();
        let rtx_msg = format!("{rtx_err:#}");
        assert!(rtx_msg.contains("EXL3 MUL1 routed-expert programs are not exported"), "{rtx_msg}");
        assert!(rtx_msg.contains(&format!("only MCG package {mcg_pkg} is installed")), "{rtx_msg}");
        assert!(rtx_msg.contains("refusing fallback to MCG"), "{rtx_msg}");
        Ok(())
    }

    #[test]
    fn aligned_64k_exl3_workspace_aligns_hot_buffers_and_matches_plan_exact() -> Result<()> {
        use cuteafd_core::aligned_device::{aligned_64k_pad, aligned_64k_raw_bytes, DEVICE_ALIGN_64K};
        use cuteafd_ffi::memory_ledger::{self, Space};
        use cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout;

        const OWNER: &str = "test-align64k-exl3-ws";
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let manifest = |rows: u64| serde_json::json!({
            "capacity": rows, "hidden": 5120, "trellis_lut": {"bytes": 32},
            "buffers": {
                "rotation_gate": {"bytes": rows * 10240, "allocation": "rotation_gate", "dtype": "torch.float16", "zero_on_create": false},
                "fc1_scratch": {"bytes": rows * 4096, "allocation": "fc1_scratch", "dtype": "torch.float32", "zero_on_create": false},
                "fc2_scratch": {"bytes": rows * 2048, "allocation": "fc2_scratch", "dtype": "torch.float32", "zero_on_create": false},
                "packed_route_indices": {"bytes": rows * 24, "allocation": "packed_route_indices", "dtype": "torch.int32", "zero_on_create": false},
                "workspace": {"bytes": 64, "allocation": "workspace", "dtype": "torch.int32", "zero_on_create": true}
            }
        });
        for manifests in [[manifest(1), manifest(64)], [manifest(1), manifest(512)]] {
            let expected_layout = Exl3WorkspaceLayout::from_manifests_with_align(
                &manifests, true, Exl3Epilogue::Sum, Exl3WorkspaceAlign::Align64K,
            )?;
            let expected_shared: usize = expected_layout
                .owners
                .iter()
                .filter(|o| o.name.starts_with("shared."))
                .map(|o| o.bytes as usize)
                .sum();
            let owner_bytes = || {
                memory_ledger::snapshot()
                    .by_owner(Space::Device, 0)
                    .get(OWNER)
                    .copied()
                    .unwrap_or(0)
            };
            assert_eq!(owner_bytes(), 0);

            let ws = {
                let _owner = memory_ledger::owner(OWNER);
                Exl3Workspace::with_manifests_aligned(
                    &library, &manifests, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum, Exl3WorkspaceAlign::Align64K,
                )?
            };
            assert_eq!(ws.align(), Exl3WorkspaceAlign::Align64K);
            assert_eq!(ws.bytes(), expected_shared);
            assert_eq!(owner_bytes(), expected_shared);
            let WorkspaceBacking::Separate(ref allocations) = ws.backing else {
                panic!("expected Separate backing for aligned workspace");
            };
            for aligned in ["rotation_gate", "fc1_scratch", "fc2_scratch", "wire"] {
                let alloc = &allocations[aligned];
                assert_eq!(alloc.buffer.ptr as usize % DEVICE_ALIGN_64K, 0, "{aligned}");
                assert_eq!(alloc.raw_buffer().bytes, aligned_64k_raw_bytes(alloc.buffer.bytes)?, "{aligned}");
                if aligned_64k_pad(alloc.buffer.bytes) == 0 {
                    assert_eq!(alloc.buffer.ptr, alloc.raw_buffer().ptr, "{aligned}");
                }
            }
            let routes = &allocations["packed_route_indices"];
            assert_eq!(routes.raw_buffer().bytes, routes.buffer.bytes);
            drop(ws);
            assert_eq!(owner_bytes(), 0);
        }
        Ok(())
    }

    /// Stage 1 (#912): admitting `v41_dspark (3, 4)` SM120 persistent decode (`mul1_routed_decode=true`)
    /// preserves exact `Exl3WorkspaceLayout` == runtime `Exl3Workspace` parity (with `Align64K`, `0 B`
    /// workspace delta vs cooperative decode under the shipping prefill envelope) across both `rtx-tp1`
    /// (`I=2304`) and `rtx-tp2` (`I=1152`), and keeps `Exl3ReductionPlan` fail-closed against mixed
    /// persistent/cooperative decode packages.
    #[test]
    fn v41_dspark_k34_sm120_mul1_routed_decode_matches_plan_with_zero_workspace_delta_and_reduction_contract() -> Result<()> {
        use cuteafd_ffi::memory_ledger::{self, Space};
        use cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout;

        const OWNER: &str = "test-v41-dspark-mul1-decode";
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let owner_bytes = || {
            memory_ledger::snapshot()
                .by_owner(Space::Device, 0)
                .get(OWNER)
                .copied()
                .unwrap_or(0)
        };
        let make_manifest = |cap: u64, width: u64, persistent: bool| -> serde_json::Value {
            let routes = cap * 3;
            let fc1_split_k = if persistent && cap <= 128 && width <= 1152 { 2 } else { 1 };
            let fc1_bytes = fc1_split_k * routes * (2 * width) * 2;
            let (fc1_scratch, fc2_scratch) = if persistent && cap <= 128 {
                let rot_nblk = 5120 / 128;
                let align256 = |b: u64| b.next_multiple_of(256);
                let fc2_min = align256(
                    align256(routes * 4)
                        + align256(routes * 4)
                        + align256(routes * 16 * 4)
                        + routes * (2 * fc1_split_k + 1 + 2 * rot_nblk) * 4,
                );
                (16u64, fc2_min.max(16))
            } else {
                // Cooperative decode / WS prefill scratch extents dominated by m4096 prefill.
                (routes * width * 4, routes * 5120 * 2)
            };
            let tile_n = if width % 256 == 0 { 256 } else { 128 };
            let mut m = serde_json::json!({
                "schema": "cuteafd.v41-exl3-aot.v1",
                "sparkinfer_revision": "bab54c892ccc91464de6cc1b25a818a2d9ee8e54",
                "compute": [12, 0],
                "sms": 188,
                "hidden": 5120,
                "intermediate": width,
                "experts": 128,
                "top_k": 3,
                "capacity": cap,
                "decode_capacity": cap <= 128,
                "output_dtype": "fp32",
                "bits": [3, 4],
                "codebook": "mul1",
                "swiglu_limit": 10.0,
                "direct": false,
                "warp_specialized": cap > 128,
                "route_block": if cap <= 128 { 8 } else { 64 },
                "tile": if cap <= 128 { serde_json::json!([64, tile_n, 64, tile_n]) } else { serde_json::json!([64, 128, 64, 256]) },
                "trellis_lut": {"bytes": 32},
                "buffers": {
                    "rotation_gate": {"bytes": routes * 5120 * 2, "allocation": "rotation_gate", "dtype": "torch.float16", "zero_on_create": false},
                    "rotation_up": {"bytes": routes * 5120 * 2, "allocation": "rotation_up", "dtype": "torch.float16", "zero_on_create": false},
                    "fc1": {"bytes": fc1_bytes, "allocation": "fc1", "dtype": "torch.float16", "zero_on_create": false},
                    "activated": {"bytes": routes * width * 2, "allocation": "activated", "dtype": "torch.float16", "zero_on_create": false},
                    "fc2": {"bytes": routes * 5120 * 2, "allocation": "rotation_gate", "dtype": "torch.float16", "zero_on_create": false},
                    "output": {"bytes": cap * 5120 * 4, "allocation": "output", "dtype": "torch.float32", "zero_on_create": false},
                    "packed_route_indices": {"bytes": routes * 4, "allocation": "packed_route_indices", "dtype": "torch.int32", "zero_on_create": false},
                    "block_expert_ids": {"bytes": routes * 4, "allocation": "block_expert_ids", "dtype": "torch.int32", "zero_on_create": false},
                    "packed_route_count": {"bytes": 4, "allocation": "packed_route_count", "dtype": "torch.int32", "zero_on_create": false},
                    "expert_offsets": {"bytes": 129 * 4, "allocation": "expert_offsets", "dtype": "torch.int32", "zero_on_create": false},
                    "expert_counts": {"bytes": 128 * 4, "allocation": "expert_counts", "dtype": "torch.int32", "zero_on_create": false},
                    "fc1_scratch": {"bytes": fc1_scratch, "allocation": "fc1_scratch", "dtype": "torch.float32", "zero_on_create": false},
                    "fc2_scratch": {"bytes": fc2_scratch, "allocation": "fc2_scratch", "dtype": "torch.float32", "zero_on_create": false},
                    "workspace": {"bytes": (188 * 4 + 2) * 4, "allocation": "workspace", "dtype": "torch.int32", "zero_on_create": true}
                }
            });
            if persistent && cap <= 128 {
                m["mul1_routed_decode"] = serde_json::json!(true);
            }
            m
        };

        for width in [2304u64, 1152] {
            let caps = [1u64, 16, 80, 128, 256, 1024, 4096];
            let coop: Vec<_> = caps.iter().map(|&c| make_manifest(c, width, false)).collect();
            let pers: Vec<_> = caps.iter().map(|&c| make_manifest(c, width, true)).collect();
            let coop_plan = Exl3WorkspaceLayout::from_manifests_with_align(
                &coop, true, Exl3Epilogue::Sum, Exl3WorkspaceAlign::Align64K,
            )?;
            let pers_plan = Exl3WorkspaceLayout::from_manifests_with_align(
                &pers, true, Exl3Epilogue::Sum, Exl3WorkspaceAlign::Align64K,
            )?;
            // 0 B workspace delta across the shipping dSpark capacity envelope (rtx-tp1 and rtx-tp2).
            assert_eq!(pers_plan.owners, coop_plan.owners, "width={width}: persistent decode must have 0 B workspace delta");
            let expected_shared: usize = pers_plan.owners.iter()
                .filter(|o| o.name.starts_with("shared."))
                .map(|o| o.bytes as usize)
                .sum();
            let ws = {
                let _owner = memory_ledger::owner(OWNER);
                Exl3Workspace::with_manifests_aligned(
                    &library, &pers, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum, Exl3WorkspaceAlign::Align64K,
                )?
            };
            assert_eq!(ws.bytes(), expected_shared, "width={width}: planner == runtime workspace bytes");
            assert_eq!(owner_bytes(), expected_shared, "width={width}: ledger == planned workspace bytes");
            drop(ws);
            assert_eq!(owner_bytes(), 0);

            // Exl3ReductionPlan accepts uniform persistent decode capacities and rejects mixed persistent/cooperative.
            let dir = tempfile::tempdir()?;
            let mut dirs = Vec::new();
            for m in &pers {
                let cap = m["capacity"].as_u64().unwrap();
                let sub = dir.path().join(format!("m{cap}"));
                std::fs::create_dir_all(&sub)?;
                std::fs::write(sub.join("v41_exl3.json"), serde_json::to_vec(m)?)?;
                dirs.push(sub);
            }
            let plan = Exl3ReductionPlan::new(&dirs)?;
            let cap_list: Vec<usize> = caps.iter().map(|&c| c as usize).collect();
            assert_eq!(plan.execution_index(80, 1, cap_list.iter().copied())?, 2, "width={width}: uniform m80 selected");
            assert_eq!(plan.execution_index(128, 1, cap_list.iter().copied())?, 3, "width={width}: uniform m128 selected");
            // Corrupt m80 to drop mul1_routed_decode: Exl3ReductionPlan must never select mismatched m80
            // (it skips m80 to matching m128).
            let m80 = dir.path().join("m80/v41_exl3.json");
            let mut mixed80 = make_manifest(80, width, false);
            mixed80["mul1_routed_decode"] = serde_json::json!(false);
            std::fs::write(&m80, serde_json::to_vec(&mixed80)?)?;
            let skipped = Exl3ReductionPlan::new(&dirs)?;
            assert_eq!(skipped.execution_index(80, 1, cap_list.iter().copied())?, 3,
                "width={width}: mismatched m80 must be excluded from decode reduction plan");
            // Corrupt top decode capacity m128 to drop mul1_routed_decode: must fail closed.
            let m128 = dir.path().join("m128/v41_exl3.json");
            let mut mixed128 = make_manifest(128, width, false);
            mixed128["mul1_routed_decode"] = serde_json::json!(false);
            std::fs::write(&m128, serde_json::to_vec(&mixed128)?)?;
            assert!(Exl3ReductionPlan::new(&dirs).is_err(),
                "width={width}: mixed persistent m1 / coop m128 decode must fail closed");
        }
        Ok(())
    }

    /// Muse Spark's per-expert partial-reply epilogue launches the core only,
    /// so neither the census nor the shared arena may allocate the weighted
    /// sum's token output; every other owner stays byte-identical.
    #[test]
    fn workspace_layout_follows_the_familys_epilogue() -> Result<()> {
        let root = tempfile::tempdir()?;
        let manifest = |capacity: u64, output: u64| serde_json::json!({
            "schema": "cuteafd.v41-exl3-aot.v1", "output_dtype": "bf16",
            "sparkinfer_revision": "test", "hidden": 8, "intermediate": 16,
            "experts": 1, "capacity": capacity, "top_k": 1, "bits": [4, 5],
            "swiglu_limit": serde_json::Value::Null, "direct": false, "sms": 48,
            "blocks_per_sm": 1, "objects": [],
            "trellis_lut": {"file": "lut", "bytes": 32, "sha256": "test"},
            "buffers": {
                "scratch": {"bytes": output * 2, "allocation": "scratch",
                    "dtype": "f16", "zero_on_create": false},
                "output": {"bytes": output, "allocation": "output",
                    "dtype": "bf16", "zero_on_create": false},
                "state": {"bytes": 0, "allocation": "state",
                    "dtype": "i32", "zero_on_create": true}}}).to_string();
        for capacity in [1, 16] {
            let directory = root.path().join(format!("m{capacity}"));
            std::fs::create_dir(&directory)?;
            std::fs::write(directory.join("v41_exl3.json"), manifest(capacity, capacity * 64))?;
        }
        let directories = vec![root.path().join("m1"), root.path().join("m16")];
        let sum = Exl3Workspace::layout(&Exl3Workspace::manifests(&directories)?, Exl3InputFormat::Bf16, Exl3Epilogue::Sum)?;
        let partial = Exl3Workspace::layout(&Exl3Workspace::manifests(&directories)?, Exl3InputFormat::Bf16, Exl3Epilogue::PartialReplies)?;
        assert_eq!(sum.get("output").map(|entry| entry.0), Some(16 * 64));
        assert!(!partial.contains_key("output"));
        assert_eq!(sum.get("scratch"), partial.get("scratch"));
        assert_eq!(Exl3Workspace::plan(&directories, Exl3InputFormat::Bf16, Exl3Epilogue::PartialReplies)? + 16 * 64,
            Exl3Workspace::plan(&directories, Exl3InputFormat::Bf16, Exl3Epilogue::Sum)?);
        Ok(())
    }

    #[test]
    fn partial_replies_never_bind_the_sum_output_owner() -> Result<()> {
        let buffer = |bytes| CuteafdDeviceBuffer { bytes, ..Default::default() };
        // A partial-reply workspace has no `output` allocation at all, as the
        // Muse catalog produces: binding must still succeed for its layers.
        let partial = BTreeMap::from([("fc2".to_string(), buffer(64))]);
        let bound = layer_pointers(Exl3Epilogue::PartialReplies, &partial)?;
        assert_eq!(bound.get("fc2_ptr").copied().map(|b| b.bytes), Some(64));
        assert!(!bound.contains_key("output_ptr"));
        let error = layer_pointers(Exl3Epilogue::Sum, &partial).unwrap_err().to_string();
        assert!(error.contains("missing EXL3 output workspace"), "{error}");
        let sum = BTreeMap::from([("fc2".to_string(), buffer(64)), ("output".to_string(), buffer(32))]);
        let bound = layer_pointers(Exl3Epilogue::Sum, &sum)?;
        assert_eq!(bound.get("output_ptr").copied().map(|b| b.bytes), Some(32));
        Ok(())
    }

    #[test]
    fn fixed_reduction_plan_follows_m1_not_live_width() -> Result<()> {
        let root = tempfile::tempdir()?;
        let mut paths = Vec::new();
        for capacity in [1, 16, 80, 128, 256] {
            let directory = root.path().join(format!("m{capacity}"));
            std::fs::create_dir(&directory)?;
            let tile = if capacity == 16 { [128, 128, 128, 128] } else { [64, 128, 64, 128] };
            std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
                "capacity": capacity, "decode_capacity": capacity <= 128, "tile": tile, "direct": false,
                "warp_specialized": capacity > 128, "route_block": if capacity > 128 { 32 } else { 8 }
            }))?)?;
            paths.push(directory);
        }
        let plan = Exl3ReductionPlan::new(&paths)?;
        let serial = Exl3ReductionPlan::new(&paths[..1])?;
        assert_eq!(serial.execution_index(1, 1, [1].into_iter())?, 0);
        assert!(serial.execution_index(2, 2, [1].into_iter()).is_err());
        for rows in 1..=128 {
            let index = plan.execution_index(rows, rows, [1, 16, 80, 128, 256].into_iter())?;
            let expected = if rows == 1 { 0 } else if rows <= 80 { 2 } else { 3 };
            assert_eq!(index, expected, "rows={rows}");
        }
        assert_eq!(plan.execution_index(129, 129, [1, 16, 80, 128, 256].into_iter())?, 4);
        assert!(plan.execution_index(0, 0, [1, 16, 80, 128, 256].into_iter()).is_err());
        let error = Exl3ReductionPlan::new(&paths[..2]).unwrap_err().to_string();
        assert!(error.contains(root.path().to_str().unwrap()));
        assert!(error.contains("canonical m1 K tile, CTA threads"));
        std::fs::write(paths[3].join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
            "capacity": 128, "decode_capacity": true, "tile": [64, 128, 64, 128], "direct": false, "route_block": 16
        }))?)?;
        assert!(Exl3ReductionPlan::new(&paths).is_err());
        for (field, value) in [
            ("tile", serde_json::json!([64, 64, 64, 128])),
            ("route_block", serde_json::json!("8")),
            ("input_format", serde_json::json!("e4m3_k32")),
            ("warp_specialized", serde_json::json!(true)),
        ] {
            let mut meta = serde_json::json!({"capacity": 128, "decode_capacity": true, "tile": [64, 128, 64, 128], "direct": false});
            meta[field] = value;
            std::fs::write(paths[3].join("v41_exl3.json"), serde_json::to_vec(&meta)?)?;
            assert!(Exl3ReductionPlan::new(&paths).is_err(), "must reject {field}");
        }
        Ok(())
    }

    #[test]
    fn local_and_tp2_exl3_freeze_all_decode_rows_before_module_load() -> Result<()> {
        use crate::shared::experts::rtx::RtxSelectionPolicy;
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::expert_capacities;
        for (local, tile) in [(true, [64, 256, 64, 256]), (false, [64, 128, 64, 128])] {
            let root = tempfile::tempdir()?;
            for capacity in [1, 16, 64, 256] {
                let directory = root.path().join(format!("m{capacity}"));
                std::fs::create_dir(&directory)?;
                let recipe = if capacity == 16 { [128, 128, 128, 128] } else { tile };
                std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
                    "capacity": capacity,"decode_capacity":capacity <= 64, "tile": recipe, "bits": [3, 4],
                    "output_dtype": "fp32", "direct": false
                }))?)?;
            }
            for maximum in [1, 16, 64, 256] {
                let capacities = expert_capacities(if maximum > 1 && maximum < 64 { 64 } else { maximum }, local)?;
                let paths: Vec<_> = capacities.iter().map(|c| root.path().join(format!("m{c}"))).collect();
                let plan = Exl3ReductionPlan::new(&paths)?;
                for rows in 1..=maximum.min(64) as usize {
                    let index = plan.execution_index(rows, rows, capacities.iter().map(|&c| c as usize))?;
                    assert_eq!(capacities[index], if rows == 1 { 1 } else { 64 });
                    let tp2_index = RtxSelectionPolicy::CanonicalDecode.execution_index(
                        rows, rows, capacities.iter().map(|&c| c as usize),
                        || plan.execution_index(rows, rows, capacities.iter().map(|&c| c as usize)))?;
                    assert_eq!(tp2_index, index);
                }
                if maximum > 64 {
                    assert_eq!(capacities[plan.execution_index(65, 65,
                        capacities.iter().map(|&c| c as usize))?], 256);
                }
            }
            // No compatible grouped export: refuse before any allocation or module load.
            let narrow = [root.path().join("m1"), root.path().join("m16")];
            assert!(Exl3ReductionPlan::new(&narrow).is_err());
        }
        Ok(())
    }

    #[test]
    fn family_row_policy_admits_every_live_tail() -> Result<()> {
        use cuteafd_core::ExpertGeometry as G;
        for geometry in [G::DEEPSEEK_V41, G::DEEPSEEK_V4_FLASH, G::DEEPSEEK_V4_PRO,
            G::GLM5, G::MIMO_V2_FLASH, G::MIMO_V26_PRO, G::QWEN4] {
            assert_eq!(Exl3RowPolicy::for_geometry(geometry), Exl3RowPolicy::Nearest);
        }
        let glmf = Exl3RowPolicy::for_geometry(G::GLM5_FLASH);
        assert_eq!(glmf, Exl3RowPolicy::GlmFlashK64);
        for policy in [glmf, Exl3RowPolicy::Nearest] {
            assert!(policy.capacities(0).is_err());
            assert!(policy.capacities(4097).is_err());
            for maximum in [1, 2, 4, 9, 15, 16, 17, 64, 79, 80, 81, 255, 256,
                257, 1024, 1536, 2048, 4096] {
                let preloaded = policy.capacities(maximum)?;
                assert!(preloaded.windows(2).all(|pair| pair[0] < pair[1]));
                for live in 1..=maximum {
                    let selected = preloaded.iter().find(|&&capacity|
                        capacity as usize >= policy.required_capacity(live)).unwrap();
                    assert!(*selected as usize >= live, "execution must fit every admitted tail");
                    if policy == glmf && live <= 16 {
                        assert!([1, 80].contains(selected), "GLM Flash must retain K64 geometry");
                    }
                }
            }
        }
        assert_eq!(glmf.capacities(1)?, vec![1]);
        Ok(())
    }

    #[test]
    fn narrow_glmf_plan_includes_m80_scratch_and_requires_its_artifact() -> Result<()> {
        let root = tempfile::tempdir()?;
        for capacity in [1, 16, 80] {
            let directory = root.path().join(format!("m{capacity}"));
            std::fs::create_dir(&directory)?;
            let metadata = serde_json::json!({
                "schema":"cuteafd.v41-exl3-aot.v1", "output_dtype":"bf16",
                "sparkinfer_revision":"test", "hidden":16,"intermediate":16,
                "experts":8,"capacity":capacity,"decode_capacity":capacity <= 80,"top_k":2,"bits":[3],
                "direct":false,"sms":1,"blocks_per_sm":1,
                "buffers":{
                    "scratch":{"bytes":capacity*64,"dtype":"float32","allocation":"scratch","zero_on_create":false},
                    "epoch":{"bytes":16,"dtype":"int32","allocation":"epoch","zero_on_create":true}
                },
                "objects":[],"trellis_lut":{"file":"lut","bytes":16,"sha256":"test"}
            });
            std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&metadata)?)?;
        }
        let directories = |policy: Exl3RowPolicy, rows| -> Result<Vec<PathBuf>> {
            Ok(policy.capacities(rows)?.iter().map(|c| root.path().join(format!("m{c}"))).collect())
        };
        let ordinary = Exl3Workspace::plan(&directories(Exl3RowPolicy::Nearest, 16)?,
            Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum)?;
        for maximum in [2, 4, 9, 16] {
            let planned = directories(Exl3RowPolicy::GlmFlashK64, maximum)?;
            // Admission includes the shared arena (with one shared wire buffer)
            // and private state even though the transport/input limit stays at
            // the real declared maximum.
            assert_eq!(Exl3Workspace::plan(&planned, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum)?, 7744);
            assert_eq!(ordinary, 7776);
        }
        std::fs::remove_file(root.path().join("m80/v41_exl3.json"))?;
        assert!(Exl3Workspace::plan(&directories(Exl3RowPolicy::GlmFlashK64, 16)?,
            Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum).is_err());
        assert!(Exl3Workspace::plan(&directories(Exl3RowPolicy::Nearest, 16)?,
            Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum).is_err());
        Ok(())
    }

    /// The INT8 prefill of a slot class: separate FC1 rows and FP32 sums on the coordinator, one shared FC1 row and BF16
    /// sums on a Spark (#830). Any mix of the two is refused.
    #[test]
    fn fitq_ws_a8_slot_exports_hold_the_rtx_or_the_spark_contract() {
        use crate::shared::experts::rtx::exl3::fitq2::fixture::slot_export_manifest;
        use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotKernel};
        use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
        let export = |class, tp, compute, output| slot_export_manifest(cuteafd_core::ExpertGeometry::QWEN4_MOE, tp, 1, class,
            SlotKernel::A8Prefill, ExpertTileOrder::InputMajor, compute, output, 4096);
        let validate = |m: &serde_json::Value| serde_json::from_value::<Manifest>(m.clone()).unwrap().validate_native_contract();
        let refuse = |valid: &serde_json::Value, edits: &[(&str, serde_json::Value)]| for (key, invalid) in edits {
            let mut bad = valid.clone();
            bad[*key] = invalid.clone();
            assert!(validate(&bad).is_err(), "{key}={invalid}");
        };
        for class in SlotClass::ALL {
            let mut rtx = export(class, 1, [12, 0], "fp32");
            validate(&rtx).unwrap();
            let parsed = serde_json::from_value::<Manifest>(rtx.clone()).unwrap();
            assert_eq!(parsed.fitq_ws_a8().unwrap().unwrap().workspace_words * 4, parsed.buffers["workspace"].bytes);
            // A narrower rank supplies its own matching stride.
            validate(&export(class, 4, [12, 0], "fp32")).unwrap();
            refuse(&rtx, &[("compute", serde_json::json!([12, 1])), ("compute", serde_json::Value::Null),
                ("capacity", 128.into()), ("intermediate", 128.into()), ("warp_specialized", false.into()),
                ("bits", serde_json::json!([4, 1046]))]);
            for (broadcast, shared) in [(true, true), (false, true), (false, false)] {
                rtx["fitq_ws_a8"]["broadcast_suh"] = broadcast.into();
                rtx["fitq_ws_a8"]["shared_fc1_rotation"] = shared.into();
                assert!(validate(&rtx).is_err(), "broadcast {broadcast}, shared {shared} with the RTX's FP32 sums");
            }
            // Every even world's width.
            for tp in [1, 2, 4] {
                validate(&export(class, tp, [12, 1], "bf16")).unwrap();
            }
            let mut spark = export(class, 4, [12, 1], "bf16");
            refuse(&spark, &[("compute", serde_json::Value::Null), ("compute", serde_json::json!([12, 2])),
                ("output_dtype", "fp32".into()), ("capacity", 128.into()), ("intermediate", 64.into()),
                ("warp_specialized", false.into())]);
            spark["fitq_ws_a8"]["prerotate"] = false.into();
            assert!(validate(&spark).is_err());
        }
        // The A8 contract still binds FITQ only.
        let mut mcg = export(SlotClass::M, 1, [12, 0], "fp32");
        for key in ["codebook", "fitq_abi", "fitq2_slots", "native_info_version"] {
            mcg.as_object_mut().unwrap().remove(key);
        }
        mcg["bits"] = serde_json::json!([2, 3]);
        let error = serde_json::from_value::<Manifest>(mcg.clone()).unwrap().fitq_ws_a8().unwrap_err().to_string();
        assert!(error.contains("only a FITQ 2.0 slot export"), "{error}");
        assert!(validate(&mcg).is_err());
    }

    /// MUL1 K2.5's A16 programs exist for the cooperative kernel only (#887), and a MUL1 int8 prefill program in
    /// one form (#898): every other export is refused by name, and the neighbouring codebooks are untouched.
    #[test]
    fn mul1_exports_run_only_the_kernels_and_the_int8_form_the_engine_has() {
        let core = |extra: &[&str]| {
            let pointers = [&["rotation_input_ptr", "fc2", "topk_weights_ptr"], extra].concat();
            serde_json::json!({"label": "v41_exl3_core", "pointer_slots": pointers, "scalar_slots": ["active_m"]})
        };
        let sum = || serde_json::json!({"label": "v41_exl3_sum", "pointer_slots": ["fc2_ptr", "output_ptr", "svh_ptr"],
            "scalar_slots": ["active_m"]});
        let check = |codebook: Option<&str>, bits: &[usize], keys: &[(&str, serde_json::Value)]| {
            let mut manifest = serde_json::json!({
                "schema":"cuteafd.v41-exl3-aot.v1", "output_dtype":"fp32", "sparkinfer_revision":"test",
                "hidden":5120,"intermediate":2304,"experts":384,"capacity":4096,"top_k":6,
                "bits":bits,"swiglu_limit":10.0,"direct":false,"route_block":64,"sms":188,
                "blocks_per_sm":1,"buffers":{},"objects":[],"trellis_lut":{"file":"lut","bytes":16,"sha256":"test"}
            });
            if let Some(codebook) = codebook { manifest["codebook"] = codebook.into(); }
            for (key, value) in keys { manifest[*key] = value.clone(); }
            serde_json::from_value::<Manifest>(manifest).unwrap()
                .validate_native_contract().map_err(|error| format!("{error:#}"))
        };
        let ws = ("warp_specialized", serde_json::Value::from(true));
        let a8 = [("activations", "a8".into()), ("a8_form", "fc2_rows".into()),
            ("objects", serde_json::json!([core(&[]), sum()]))];
        let with = |keys: &[(&'static str, serde_json::Value)]| [&a8[..], keys].concat();
        for tiers in [&[25, 3][..], &[25]] {
            check(Some("mul1"), tiers, &[]).unwrap();
            check(Some("mul1"), tiers, &[("activations", "a16".into())]).unwrap();
            check(Some("mul1"), tiers, std::slice::from_ref(&ws)).unwrap();
            for (key, value) in [("capacity", serde_json::Value::from(128)), ("direct", true.into()),
                ("row_addresses", true.into()), ("input_format", "e4m3_k32".into()), ("descriptor_rows", 7.into())] {
                let error = check(Some("mul1"), tiers, &[ws.clone(), (key, value)]).unwrap_err();
                assert!(error.contains("must be a packed-route BF16-input prefill program"), "{key}: {error}");
            }
        }
        for tiers in [[25, 3], [3, 4]] {
            // Either kernel may compute it; the form is what the engine depends on.
            check(Some("mul1"), &tiers, &a8).unwrap();
            check(Some("mul1"), &tiers, &with(std::slice::from_ref(&ws))).unwrap();
            for (key, value, refusal) in [
                ("a8_form", serde_json::Value::Null, "names none"),
                ("a8_form", "fused".into(), "names fused"),
                ("capacity", 128.into(), "above 128 rows"),
                ("direct", true.into(), "packed-route"),
                ("row_addresses", true.into(), "packed-route"),
                ("input_format", "e4m3_k32".into(), "BF16-input"),
                ("objects", serde_json::json!([core(&[])]), "must ship a core that leaves its FC2 rows"),
                ("objects", serde_json::json!([core(&["output_ptr", "down_svh_ptr"]), sum()]), "must ship a core that leaves its FC2 rows"),
            ] {
                let error = check(Some("mul1"), &tiers, &with(&[(key, value.clone())])).unwrap_err();
                assert!(error.contains(refusal), "{key}={value}: {error}");
            }
        }
        // Only a MUL1 int8 program names a form.
        let mut slots = slot_manifest(cuteafd_loader_io::formats::fitq2::slots::SlotClass::M, 256);
        slots["a8_form"] = "fc2_rows".into();
        let slots = serde_json::from_value::<Manifest>(slots).unwrap().validate_native_contract().map_err(|error| format!("{error:#}"));
        let form = [("a8_form", "fc2_rows".into())];
        for refused in [check(Some("mul1"), &[25, 3], &form), check(None, &[3, 4], &form), slots] {
            let error = refused.unwrap_err();
            assert!(error.contains("only a MUL1 int8 prefill export names a form"), "{error}");
        }
        // MCG has no int8 program at all.
        assert!(check(None, &[3, 4], &[("activations", "a8".into())]).is_err());
        // Warp-specialized A16 stays what it was for every other tier and codebook.
        for codebook in [Some("mul1"), None] {
            check(codebook, &[3, 4], std::slice::from_ref(&ws)).unwrap();
        }
    }

    #[test]
    fn grouping_retains_legacy_route_block_and_refuses_unknown_tiles() {
        let original = serde_json::json!({
            "schema":"cuteafd.v41-exl3-aot.v1", "output_dtype":"bf16", "sparkinfer_revision":"test",
            "hidden":5120,"intermediate":640,"experts":384,"capacity":80,"decode_capacity":true,"top_k":6,
            "bits":[3,4],"swiglu_limit":10.0,"direct":false,"sms":48,"blocks_per_sm":1,
            "buffers":{},"objects":[],"trellis_lut":{"file":"lut","bytes":16,"sha256":"test"}
        });
        let parse = |value| serde_json::from_value::<Manifest>(value).unwrap();
        assert!(parse(original.clone()).validate_native_contract().is_ok());
        for (rows, version, accepted) in [(3, 2, true), (7, 3, true), (4, 2, false), (7, 2, false),
                (3, 3, false), (7, 4, false)] {
            let mut value = original.clone();
            value["descriptor_rows"] = rows.into();
            value["native_info_version"] = version.into();
            assert_eq!(parse(value).validate_native_contract().is_ok(), accepted);
        }
        for (rows, version) in [(Some(7), None), (None, Some(3))] {
            let mut value = original.clone();
            value["descriptor_rows"] = serde_json::json!(rows);
            value["native_info_version"] = serde_json::json!(version);
            assert!(parse(value).validate_native_contract().is_err());
        }
        for (bits, input) in [(vec![2, 3, 4], "bf16"), (vec![3, 4], "e4m3_k32")] {
            let mut value = original.clone();
            value["descriptor_rows"] = 7.into();
            value["native_info_version"] = 3.into();
            value["bits"] = serde_json::json!(bits);
            value["input_format"] = input.into();
            assert!(parse(value).validate_native_contract().is_err());
        }
        assert_eq!(parse(original.clone()).group_rows().unwrap(), 8);
        for block in [8, 16, 32, 64] {
            let mut value = original.clone();
            value["route_block"] = block.into();
            assert_eq!(parse(value).group_rows().unwrap(), block as usize);
        }
        for (block, direct) in [(0, false), (128, false), (16, true)] {
            let mut value = original.clone();
            value["route_block"] = block.into();
            value["direct"] = direct.into();
            assert!(parse(value).group_rows().is_err());
        }
    }

    #[test]
    fn ungated_relu2_exl3_residency_and_execution_bind_without_gate_suh() -> Result<()> {
        use cuteafd_loader_ergo::plan::testing::write_ergo_mc_snapshot;
        use cuteafd_loader_placement::V41Exl3Layer;
        let dir = tempfile::tempdir()?;
        write_ergo_mc_snapshot(dir.path());
        let catalog = cuteafd_loader::read_expert_catalog(dir.path())?;
        let ergo = cuteafd_core::ExpertGeometry::ERGO;
        let residency = catalog.exl3().unwrap().balanced_residency_with_mode(
            V41Exl3Layer::Backbone(1), 6, 0, cuteafd_core::ErgoSparkExl3Mode::Rank,
        )?;
        assert!(residency.ergo_unit_major);
        assert_eq!(residency.tiers, [4]);
        assert!(residency.unit_map.is_some());
        assert!(residency.buffers.iter().all(|b| b.name != "gate_suh"));
        assert!(residency.projection_counts.iter().all(|c| c[0] == 0));
        assert_eq!(residency.loads.len(), residency.experts * 6);

        // Exact single-tier TP6/7-row layout belongs to the new Ergo rank
        // program, not a legacy compact manifest (which requires two tiers).
        // The dedicated binder's positive and negative tests live in ergo.rs.
        let manifest_json = |pointer_slots: &[&str]| serde_json::json!({
            "schema": "cuteafd.v41-exl3-aot.v1",
            "output_dtype": "bf16",
            "sparkinfer_revision": "test",
            "hidden": ergo.hidden,
            "intermediate": residency.intermediate,
            "experts": ergo.experts,
            "capacity": 16,
            "top_k": ergo.topk,
            "bits": [3, 4],
            "codebook": "mul1",
            "swiglu_limit": serde_json::Value::Null,
            "activation": "relu2",
            "direct": false,
            "sms": 48,
            "blocks_per_sm": 1,
            "descriptor_rows": 7,
            "native_info_version": 3,
            "buffers": {},
            "objects": [{
                "label": "v41_exl3_core",
                "pointer_slots": pointer_slots,
                "scalar_slots": ["active_m"]
            }],
            "trellis_lut": {"file": "lut", "bytes": 16, "sha256": "test"}
        });

        let clean_meta: Manifest = serde_json::from_value(manifest_json(&["up_suh_ptr", "svh_ptr"]))?;
        clean_meta.validate_native_contract()?;
        assert!(clean_meta.validate_residency(&residency, ergo).unwrap_err().to_string()
            .contains("require the Ergo rank program"));
        let mut wrong_meta = manifest_json(&["up_suh_ptr", "svh_ptr"]);
        wrong_meta["bits"] = serde_json::json!(residency.tiers);
        let wrong_meta: Manifest = serde_json::from_value(wrong_meta)?;
        assert!(wrong_meta.validate_native_contract().is_err());

        // Retain the generic ungated pointer table contract independently
        // of the new Ergo-specific residency ABI.
        let up = CuteafdDeviceBuffer { ptr: 0x2000usize as *mut c_void, bytes: 128, ..Default::default() };
        let gate = CuteafdDeviceBuffer { ptr: 0x1000usize as *mut c_void, bytes: 128, ..Default::default() };
        let svh = CuteafdDeviceBuffer { ptr: 0x3000usize as *mut c_void, bytes: 128, ..Default::default() };
        let mut omitted = BTreeMap::from([("svh_ptr".to_string(), svh)]);
        bind_suh_pointers(clean_meta.is_gated(), &clean_meta.objects, &mut omitted, up, None)?;
        assert_eq!(omitted.get("up_suh_ptr").map(|b| b.ptr), Some(up.ptr));
        assert!(!omitted.contains_key("gate_suh_ptr"));
        let built = Table::build(&clean_meta.objects[0], &omitted, &BTreeMap::from([("active_m".into(), 4)]))?;
        assert_eq!(built.pointers, vec![up.ptr, svh.ptr]);

        // Shared core ABI carrying dead `gate_suh_ptr` slot binds without requiring `gate_suh` buffer.
        let compat_meta: Manifest = serde_json::from_value(manifest_json(&["gate_suh_ptr", "up_suh_ptr", "svh_ptr"]))?;
        let mut compat = BTreeMap::from([("svh_ptr".to_string(), svh)]);
        bind_suh_pointers(compat_meta.is_gated(), &compat_meta.objects, &mut compat, up, None)?;
        assert_eq!(compat.get("gate_suh_ptr").map(|b| b.ptr), Some(up.ptr));
        let compat_built = Table::build(&compat_meta.objects[0], &compat, &BTreeMap::from([("active_m".into(), 1)]))?;
        assert_eq!(compat_built.pointers, vec![up.ptr, up.ptr, svh.ptr]);

        // Reject an unexpected `gate_suh` buffer on ungated residency, and reject missing `gate_suh` on gated.
        assert!(bind_suh_pointers(false, &clean_meta.objects, &mut BTreeMap::new(), up, Some(gate)).is_err());
        assert!(bind_suh_pointers(true, &clean_meta.objects, &mut BTreeMap::new(), up, None).is_err());
        Ok(())
    }

    #[test]
    fn ergo_spark_grouped_manifest_validates_fc2_dtype_alias_and_reduction_signature() -> Result<()> {
        use cuteafd_loader_ergo::plan::testing::write_ergo_mc_snapshot;
        use cuteafd_loader_placement::V41Exl3Layer;
        let dir = tempfile::tempdir()?;
        write_ergo_mc_snapshot(dir.path());
        let catalog = cuteafd_loader::read_expert_catalog(dir.path())?;
        let ergo = cuteafd_core::ExpertGeometry::ERGO;
        let grouped = catalog.exl3().unwrap().balanced_residency_with_mode(
            V41Exl3Layer::Backbone(1), 6, 0, cuteafd_core::ErgoSparkExl3Mode::Grouped,
        )?;
        assert!(grouped.ergo_spark_grouped && !grouped.ergo_unit_major);

        let make_meta = |cap: usize, fc2_dtype: Option<&str>, activation: &str| {
            let rot_bytes = cap * 8 * 8192 * 2;
            let mut v = serde_json::json!({
                "schema": "cuteafd.v41-exl3-aot.v1",
                "output_dtype": "bf16",
                "sparkinfer_revision": "test",
                "hidden": ergo.hidden,
                "intermediate": grouped.intermediate,
                "experts": ergo.experts,
                "capacity": cap,
                "decode_capacity": cap <= 128,
                "top_k": ergo.topk,
                "bits": [4, 5],
                "codebook": "mul1",
                "swiglu_limit": serde_json::Value::Null,
                "activation": activation,
                "direct": false,
                "route_block": 8,
                "sms": 48,
                "blocks_per_sm": 2,
                "tile": [64, 128, 64, 128],
                "descriptor_rows": 7,
                "native_info_version": 3,
                "buffers": {
                    "rotation_gate": {"bytes": rot_bytes, "dtype": "torch.float16", "allocation": "rotation_gate", "zero_on_create": false},
                    "fc2": {"bytes": rot_bytes, "dtype": "torch.bfloat16", "allocation": "rotation_gate", "zero_on_create": false}
                },
                "objects": [{
                    "label": "v41_exl3_core",
                    "pointer_slots": ["gate_suh_ptr", "up_suh_ptr", "svh_ptr"],
                    "scalar_slots": ["active_m"]
                }],
                "trellis_lut": {"file": "lut", "bytes": 16, "sha256": "test"}
            });
            if let Some(dt) = fc2_dtype {
                v["fc2_dtype"] = serde_json::json!(dt);
            }
            v
        };

        let valid: Manifest = serde_json::from_value(make_meta(80, Some("bf16"), "relu2"))?;
        assert_eq!(valid.fc2_dtype()?, PartialFc2Dtype::Bf16);
        valid.validate_residency(&grouped, ergo)?;

        // Legacy unit-major Ergo residency is refused by grouped executor.
        let legacy = catalog.exl3().unwrap().balanced_residency_with_mode(
            V41Exl3Layer::Backbone(1), 6, 0, cuteafd_core::ErgoSparkExl3Mode::Rank,
        )?;
        assert!(valid.validate_residency(&legacy, ergo).is_err());

        // Non-Ergo geometry refuses Ergo grouped residency and bf16 fc2_dtype.
        assert!(valid.validate_residency(&grouped, cuteafd_core::ExpertGeometry::GLM5).is_err());

        // Explicit default fp16 is refused (zero non-Ergo manifest drift).
        let explicit_fp16: Manifest = serde_json::from_value(make_meta(80, Some("fp16"), "relu2"))?;
        assert!(explicit_fp16.validate_native_contract().is_err());

        // Unaliased fc2 buffer is refused for fc2_dtype=bf16.
        let mut bad_alias = make_meta(80, Some("bf16"), "relu2");
        bad_alias["buffers"]["fc2"]["allocation"] = serde_json::json!("fc2");
        assert!(serde_json::from_value::<Manifest>(bad_alias)?.validate_native_contract().is_err());

        // Empty buffers map, missing fc2/rotation_gate, wrong dtype, zero_on_create, or wrong size
        // are unconditionally refused by validate_native_contract() and Exl3Execution::validate_artifact().
        let mut empty_buffers = make_meta(80, Some("bf16"), "relu2");
        empty_buffers["buffers"] = serde_json::json!({});
        assert!(
            serde_json::from_value::<Manifest>(empty_buffers.clone())?
                .validate_native_contract()
                .unwrap_err()
                .to_string()
                .contains("lacks fc2 buffer")
        );
        let empty_dir = dir.path().join("empty_buffers");
        std::fs::create_dir_all(&empty_dir)?;
        std::fs::write(empty_dir.join("v41_exl3.json"), serde_json::to_vec(&empty_buffers)?)?;
        assert!(Exl3Execution::validate_artifact(&empty_dir).is_err());

        let mut missing_owner = make_meta(80, Some("bf16"), "relu2");
        missing_owner["buffers"].as_object_mut().unwrap().remove("rotation_gate");
        assert!(
            serde_json::from_value::<Manifest>(missing_owner)?
                .validate_native_contract()
                .unwrap_err()
                .to_string()
                .contains("lacks rotation_gate owner")
        );

        let mut wrong_fc2_dtype = make_meta(80, Some("bf16"), "relu2");
        wrong_fc2_dtype["buffers"]["fc2"]["dtype"] = serde_json::json!("torch.float16");
        assert!(serde_json::from_value::<Manifest>(wrong_fc2_dtype)?.validate_native_contract().is_err());

        let mut wrong_owner_dtype = make_meta(80, Some("bf16"), "relu2");
        wrong_owner_dtype["buffers"]["rotation_gate"]["dtype"] = serde_json::json!("torch.bfloat16");
        assert!(serde_json::from_value::<Manifest>(wrong_owner_dtype)?.validate_native_contract().is_err());

        let mut zero_owner = make_meta(80, Some("bf16"), "relu2");
        zero_owner["buffers"]["rotation_gate"]["zero_on_create"] = serde_json::json!(true);
        assert!(serde_json::from_value::<Manifest>(zero_owner)?.validate_native_contract().is_err());

        let mut undersized_fc2 = make_meta(80, Some("bf16"), "relu2");
        undersized_fc2["buffers"]["fc2"]["bytes"] = serde_json::json!(16);
        assert!(serde_json::from_value::<Manifest>(undersized_fc2)?.validate_native_contract().is_err());

        let mut undersized_owner = make_meta(80, Some("bf16"), "relu2");
        undersized_owner["buffers"]["rotation_gate"]["bytes"] = serde_json::json!(16);
        assert!(serde_json::from_value::<Manifest>(undersized_owner)?.validate_native_contract().is_err());

        // Exl3ReductionPlan checks activation, fc2_dtype, and descriptor_rows across decode capacities.
        let pkg_root = dir.path().join("pkg");
        let dirs: Vec<_> = [1, 16, 80].into_iter().map(|cap| pkg_root.join(format!("m{cap}"))).collect();
        for (cap, d) in [1, 16, 80].into_iter().zip(&dirs) {
            std::fs::create_dir_all(d)?;
            std::fs::write(d.join("v41_exl3.json"), serde_json::to_vec(&make_meta(cap, Some("bf16"), "relu2"))?)?;
        }
        Exl3ReductionPlan::new(&dirs)?;

        // Mismatched fc2_dtype at m80 fails reduction plan.
        std::fs::write(dirs[2].join("v41_exl3.json"), serde_json::to_vec(&make_meta(80, None, "relu2"))?)?;
        assert!(Exl3ReductionPlan::new(&dirs).is_err());
        // Mismatched activation at m80 fails reduction plan.
        std::fs::write(dirs[2].join("v41_exl3.json"), serde_json::to_vec(&make_meta(80, Some("bf16"), "silu"))?)?;
        assert!(Exl3ReductionPlan::new(&dirs).is_err());
        Ok(())
    }

    /// #929 Gap 3 & Gap 5: Qwen4 SM120 slot decodes tile alike (`[64, 256, 64, 256]`), so `m1/m16/m80/m128`
    /// share one canonical decode reduction signature (`CanonicalDecode` selects `m16` for 2..=16 rows), and
    /// their `m256-a8`/`m1024-a8` prefills join the same plan.
    #[test]
    fn qwen4_slot_exports_share_one_canonical_decode_reduction_with_their_a8_prefill() -> Result<()> {
        use crate::shared::experts::rtx::{exl3::fitq2::fixture::slot_export_manifest, RtxSelectionPolicy};
        use cuteafd_loader_io::formats::{exl3_storage::Exl3Codebook, fitq2::slots::{SlotClass, SlotKernel}};
        use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;

        let caps = [1usize, 16, 80, 128, 256, 1024];
        for class in SlotClass::ALL {
            for tp in [1usize, 2] {
                let root = tempfile::tempdir()?;
                let mut paths = Vec::new();
                for cap in caps {
                    let kernel = if cap <= 128 { SlotKernel::A16Decode } else { SlotKernel::A8Prefill };
                    let dir = root.path().join(format!("m{cap}{}", if kernel.a8() { "-a8" } else { "" }));
                    std::fs::create_dir(&dir)?;
                    let meta = slot_export_manifest(cuteafd_core::ExpertGeometry::QWEN4_MOE, tp, 1, class, kernel,
                        ExpertTileOrder::InputMajor, [12, 0], "fp32", cap as u32);
                    assert_eq!(meta["tile"], serde_json::json!([64, 256, 64, 256]));
                    Exl3Codebook::FitqF32.check_aot_manifest(&meta)?;
                    let parsed: Manifest = serde_json::from_value(meta.clone())?;
                    parsed.validate_native_contract()?;
                    parsed.dispatch(Exl3Epilogue::Sum)?;
                    std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&meta)?)?;
                    paths.push(dir);
                }
                let plan = Exl3ReductionPlan::new(&paths)?;
                for rows in 1..=128 {
                    let idx = RtxSelectionPolicy::CanonicalDecode.execution_index(
                        rows, rows, caps.into_iter(),
                        || plan.execution_index(rows, rows, caps.into_iter()),
                    )?;
                    let expected = if rows == 1 { 0 } else if rows <= 16 { 1 } else if rows <= 80 { 2 } else { 3 };
                    assert_eq!(idx, expected, "{class:?} TP{tp} rows={rows}: m16 must be selected for 2..=16");
                }
                assert_eq!(plan.execution_index(129, 129, caps.into_iter())?, 4);
                assert_eq!(plan.execution_index(257, 257, caps.into_iter())?, 5);

                // An `m16` tiled `[128, 128, 128, 128]` breaks tile parity: `m16` is bypassed and `[m1, m16]` fails.
                let file = paths[1].join("v41_exl3.json");
                let mut bad_m16: serde_json::Value = serde_json::from_slice(&std::fs::read(&file)?)?;
                bad_m16["tile"] = serde_json::json!([128, 128, 128, 128]);
                std::fs::write(file, serde_json::to_vec(&bad_m16)?)?;
                assert!(Exl3ReductionPlan::new(&paths[..2]).is_err());
                let bypassed = Exl3ReductionPlan::new(&paths)?;
                assert_eq!(bypassed.execution_index(16, 16, caps.into_iter())?, 2);
            }
        }
        Ok(())
    }

    /// The pointer slots of a separate top-k sum.
    const SUM_SLOTS: [&str; 6] = ["fc2_ptr", "output_ptr", "topk_weights_ptr", "route_expert_ids_ptr", "expert_map_ptr", "svh_ptr"];

    // A uniform layer still has two resident tiers in the ordinary layout.
    // Its empty second tier is distinct from the absent third and fourth slots.
    fn check_native_binding(meta: &Manifest, geometry: cuteafd_core::ExpertGeometry, tiers: [usize; 2]) -> Result<()> {
        use cuteafd_loader_placement::{V41Exl3Layer, V41Exl3Residency, V41Exl3ResidentBuffer};
        let experts = meta.experts;
        let mut layout = V41Exl3Residency {
            layer: V41Exl3Layer::Backbone(0), world: geometry.intermediate as usize / meta.intermediate, rank: 0,
            ep_groups: 1, ep_rank: 0, total_experts: experts, codebook: meta.codebook()?, ergo_unit_major: false,
            ergo_spark_grouped: false, fitq2_abi: Default::default(), partial_residency: false,
            resident_bitset: None, intermediate_start: 0, experts,
            intermediate: meta.intermediate, tiers: tiers.to_vec(),
            projection_counts: vec![[experts; 3], [0; 3]], loads: vec![], unit_map: None,
            buffers: vec![V41Exl3ResidentBuffer { name: "descriptor_map".into(), bytes: 24 * experts,
                initial_words: (0..experts as i32).chain(std::iter::repeat_n(-1, experts)).cycle()
                    .take(6 * experts).collect() }],
        };
        meta.validate_residency(&layout, geometry)?;
        let guard = fake(0x1000, 64);
        let (mut pointers, mut values) = (BTreeMap::new(), BTreeMap::new());
        bind_slot_tiers(experts, &layout, |name| {
            ensure!(!name.contains("srow"), "ordinary weights have no FITQ row scales");
            Ok(if name == "unit_scales" { fake(0x2000, experts * 4) } else { fake(0x3000, 16) })
        }, guard, &mut pointers, &mut values)?;
        assert_eq!(values["total_experts"], (2 * experts) as i32);
        assert_eq!(values["weight_num_experts"], (2 * experts) as i32);
        assert_eq!(values["route_num_experts"], experts as i32);
        assert_eq!([values["tier0_code"], values["tier1_code"]], tiers.map(|t| t as i32));
        assert_eq!((values["tier1_gate_experts"], values["tier2_code"], values["tier3_code"]), (0, 0, 0));
        assert_eq!(pointers.len(), 24);
        assert_eq!(pointers["t0_w13_global_ptr"].ptr as usize, 0x2000);
        assert_eq!(pointers["t1_w2_global_ptr"].ptr as usize, 0x2000);
        assert_eq!(pointers["t2_w13_ptr"].ptr, guard.ptr);
        let (core, scalars) = slot_core_slots();
        assert_eq!(meta.objects[0].pointer_slots, core);
        assert_eq!(meta.objects[0].scalar_slots, scalars);
        layout.buffers[0].initial_words[2 * experts] = 1 << 9;
        assert!(meta.validate_residency(&layout, geometry).is_err(), "empty tier cannot own an up row");
        layout.buffers[0].initial_words[2 * experts] = 0;
        layout.tiers[1] = tiers[0];
        assert!(meta.validate_residency(&layout, geometry).is_err(), "duplicate tiers");
        layout.fitq2_abi = cuteafd_loader_placement::formats::fitq2::Fitq2RoutedAbi::NativeSlots;
        layout.tiers = layout.codebook.native_slot_menu().unwrap()[..4].to_vec();
        let mut counts = vec![[0; 3]; 4];
        let mut descriptors = vec![-1; 12 * experts];
        let shift = if experts <= 512 { 9 } else { 10 };
        for row in 0..3 {
            for expert in 0..experts {
                let slot = (expert + row) % 4;
                descriptors[4 * experts * row + expert] = ((slot << shift) | counts[slot][row]) as i32;
                counts[slot][row] += 1;
            }
        }
        layout.projection_counts = counts;
        layout.buffers[0].initial_words = descriptors;
        layout.buffers[0].bytes = 48 * experts;
        if meta.a8_decode {
            assert!(meta.validate_residency(&layout, geometry).is_err());
        } else {
            meta.validate_residency(&layout, geometry)?;
            bind_slot_tiers(experts, &layout, |_| Ok(fake(0x3000, 16)), guard, &mut pointers, &mut values)?;
            assert_eq!(values["total_experts"], (4 * experts) as i32);
            assert_eq!(values["route_num_experts"], experts as i32);
            assert_eq!(values["tier3_code"], layout.tiers[3] as i32);
        }
        Ok(())
    }

    #[test]
    #[ignore = "set MUL1_DECODE_LAYOUTS to colon-separated packaged rank directories"]
    fn real_mul1_decode_slots_bind_ordinary_weights() -> Result<()> {
        let exports = Exl3Exports { int8_decode: true, ..Default::default() };
        for root in std::env::split_paths(&std::env::var_os("MUL1_DECODE_LAYOUTS").context("missing layouts")?) {
            for capacity in [1, 16, 64] {
                exports.check_export(&root, capacity)?;
                let path = exports.directory(&root, capacity).join("v41_exl3.json");
                let meta: Manifest = serde_json::from_slice(&std::fs::read(path)?)?;
                check_native_binding(&meta, cuteafd_core::ExpertGeometry::DEEPSEEK_V41, [25, 3])?;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "set EXL3_A16_LAYOUTS to colon-separated native m16/m256 package rank directories"]
    fn real_native_a16_slots_bind_ordinary_weights() -> Result<()> {
        use cuteafd_loader_io::Exl3Codebook;
        let paths = std::env::var_os("EXL3_A16_LAYOUTS").context("missing native layouts")?;
        let mut books = std::collections::BTreeSet::new();
        for root in std::env::split_paths(&paths) {
            let package: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("../manifest.json"))?)?;
            let geometry = package["geometry"].as_str().and_then(cuteafd_core::ExpertGeometry::by_package_family)
                .context("unknown EXL3 package geometry")?;
            let mut manifests = Vec::new();
            for cap in [16, 256] {
                let exports = Exl3Exports::default();
                exports.check_export(&root, cap)?;
                let raw = std::fs::read(exports.directory(&root, cap).join("v41_exl3.json"))?;
                let meta: Manifest = serde_json::from_slice(&raw)?;
                let book = meta.codebook()?;
                let tiers = if book == Exl3Codebook::Mul1 { [25, 3] } else { [4, 5] };
                check_native_binding(&meta, geometry, tiers)?;
                manifests.push(serde_json::from_slice(&raw)?);
            }
            books.insert(cuteafd_loader_placement::plan::fitq_decode::native_a16_package(&manifests)?
                .context("missing native A16 package")?);
        }
        assert_eq!(books, [Exl3Codebook::Mcg, Exl3Codebook::Mul1].into_iter().collect());
        Ok(())
    }

    #[test]
    fn native_a16_slots_bind_both_codebooks_and_refuse_crossed_programs() -> Result<()> {
        use cuteafd_loader_io::{Exl3Codebook, formats::fitq2::slots::{SlotClass, SlotKernel}};
        use serde_json::json;
        for (book, tiers) in [(Exl3Codebook::Mul1, [25, 3]), (Exl3Codebook::Mcg, [6, 2])] {
            let menu = book.native_slot_menu().unwrap();
            let mut programs = Vec::new();
            for kernel in [SlotKernel::A16Decode, SlotKernel::A16Prefill] {
                let mut doc = slot_program(SlotClass::M, kernel, 256);
                for key in ["fitq_abi", "fitq2_routed_layout", "fitq2_slots"] { doc.as_object_mut().unwrap().remove(key); }
                doc["codebook"] = book.marker().into();
                doc["requires_route_preparation"] = true.into();
                doc["bits"] = json!(menu);
                doc["exl3_slots"] = json!({"abi_version": 1, "slot_count": 4, "slot_class": book.marker(),
                    "menu": menu, "tile_order": "input_major", "path": kernel.path(), "kernel": kernel.kernel()});
                if book == Exl3Codebook::Mcg {
                    doc["compute"] = json!([12, 1]);
                    doc["output_dtype"] = "bf16".into();
                }
                let meta: Manifest = serde_json::from_value(doc.clone())?;
                let cap = meta.capacity as u32;
                let exact = RoutedPrograms::from(Policy::Exact);
                exact.check_export(cap, &doc)?;
                check_native_binding(&meta, writer_geometry(), tiers)?;
                for (path, bad) in [("/exl3_slots/menu", json!([2, 3])), ("/codebook", json!(null)),
                    ("/exl3_slots/slot_class", json!("X")), ("/exl3_slots/tile_order", json!("n64_major")),
                    ("/route_block", json!(32)), ("/warp_specialized", json!(!kernel.prefill())),
                    ("/exl3_slots/path", json!("a8_prefill")), ("/bits", json!(tiers))] {
                    let mut invalid = doc.clone();
                    *invalid.pointer_mut(path).unwrap() = bad;
                    assert!(exact.check_export(cap, &invalid).is_err(), "{path}");
                    assert!(serde_json::from_value::<Manifest>(invalid)?.validate_native_contract().is_err(), "{path}");
                }
                programs.push(doc);
            }
            let package = cuteafd_loader_placement::plan::fitq_decode::native_a16_package;
            assert_eq!(package(&programs)?, Some(book));
            programs[1] = slot_manifest(SlotClass::M, 256);
            assert!(package(&programs).is_err());
        }
        Ok(())
    }

    /// The slot core's pointer and scalar slots as the exporter lists them: SparkInfer
    /// `W4A16MixedTrellisFitqA8DecodeSlots.__call__` (d2669d2b), the stream dropped.
    fn slot_core_slots() -> (Vec<String>, Vec<String>) {
        let mut pointers: Vec<String> = ["rotation_input_ptr", "rotation_gate", "rotation_up"].map(Into::into).into();
        for slot in 0..4 {
            for field in ["w13", "w2", "w13_scales", "w2_scales", "w13_global", "w2_global"] {
                pointers.push(format!("t{slot}_{field}_ptr"));
            }
        }
        pointers.extend(["fc1", "activated", "fc2", "packed_route_indices", "raw_topk_ids", "block_expert_ids",
            "packed_route_count", "descriptor_map_ptr", "global_to_combined_ptr", "topk_weights_ptr", "fc1_scratch",
            "fc2_scratch", "workspace", "intermediate_rotations_ptr", "gate_suh_ptr", "up_suh_ptr", "trellis_lut_ptr"]
            .map(String::from));
        let mut scalars: Vec<String> = ["total_experts", "active_m", "grid_x"].map(Into::into).into();
        for name in ["code", "gate_experts", "up_experts", "fc2_experts"] {
            scalars.extend((0..4).map(|slot| format!("tier{slot}_{name}")));
        }
        scalars.push("route_num_experts".into());
        (pointers, scalars)
    }

    /// A slot-class export of every kernel over the 3-code writer package's geometry (4 experts, hidden 256):
    /// m8, or m256 for the prefills. The INT8 prefill is the RTX one (one SUH row per projection).
    fn slot_program(class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
        kernel: cuteafd_loader_io::formats::fitq2::slots::SlotKernel, intermediate: usize) -> serde_json::Value {
        use cuteafd_loader_io::formats::fitq2::slots::SlotKernel;
        let (mut pointers, mut scalars) = slot_core_slots();
        let mut sum_scalars = vec!["weight_num_experts", "route_num_experts", "active_m"];
        if kernel == SlotKernel::A8Prefill {
            pointers.extend(["down_svh_ptr", "output_ptr"].map(String::from));
            scalars.push("accum_shift".into());
            sum_scalars.push("accum_shift");
        }
        let mut manifest = serde_json::json!({
            "schema": "cuteafd.v41-exl3-aot.v1", "compute": [12, 0], "output_dtype": "fp32",
            "sparkinfer_revision": "test", "hidden": 256, "intermediate": intermediate, "experts": 4,
            "capacity": if kernel.prefill() { 256 } else { 8 }, "decode_capacity": !kernel.prefill(), "top_k": 2,
            "bits": class.menu(), "codebook": "fitq",
            "fitq_abi": 1, "fitq2_routed_layout": "option_c_input_major", "swiglu_limit": null,
            "direct": false, "route_block": if kernel.prefill() { 64 } else { 8 }, "sms": 188, "blocks_per_sm": 1,
            "warp_specialized": kernel.prefill(), "native_info_version": 4,
            "fitq2_slots": {"abi_version": 1, "slot_count": 4, "slot_class": class.name(), "menu": kernel.menu(class),
                "fitq_code_menu": kernel.menu_mask(class), "tile_order": "input_major", "path": kernel.path()},
            "buffers": {},
            "objects": [
                {"label": "v41_exl3_core", "pointer_slots": pointers, "scalar_slots": scalars},
                {"label": "v41_exl3_sum", "pointer_slots": SUM_SLOTS, "scalar_slots": sum_scalars}],
            "trellis_lut": {"file": "lut", "bytes": 16, "sha256": "test"}});
        if kernel.a8() { manifest["activations"] = "a8".into(); }
        if let Some(name) = kernel.kernel() { manifest["fitq2_slots"]["kernel"] = name.into(); }
        match kernel {
            SlotKernel::A8Decode => {
                manifest["a8_decode"] = true.into();
                manifest["capacity"] = 16.into();
            }
            SlotKernel::A8Prefill => {
                manifest["fitq_ws_a8"] = serde_json::json!({"abi_version": super::super::fitq_ws_a8::ABI_VERSION,
                    "schedule": "fused", "accum_bits": 32, "workspace_words": 4096, "tok_exp_off": 8192, "prerotate": true,
                    "in_kernel_finalize": false, "activated_stride_bytes": (intermediate + intermediate / 16).next_multiple_of(16),
                    "sum_input": {"buffer": "workspace", "offset_bytes": super::super::fitq_ws_a8::SUM_INPUT_OFFSET},
                    "zero_initialized": true, "exclusive_owner": true, "prefill_only": true, "broadcast_suh": true});
                manifest["buffers"]["workspace"] = serde_json::json!({"allocation": "workspace", "dtype": "torch.int32",
                    "bytes": 4096 * 4, "zero_on_create": true});
            }
            _ => {}
        }
        manifest
    }

    /// The generic 16-bit decode, which every slot package runs somewhere.
    fn slot_manifest(class: cuteafd_loader_io::formats::fitq2::slots::SlotClass, intermediate: usize) -> serde_json::Value {
        slot_program(class, cuteafd_loader_io::formats::fitq2::slots::SlotKernel::A16Decode, intermediate)
    }

    /// #1053 (g): every slot kernel's export passes the same contract, and no export passes as another kernel's.
    #[test]
    fn slot_exports_of_every_kernel_hold_their_own_contract_and_no_other() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotKernel};
        let check = |value: serde_json::Value| -> Result<Manifest> {
            let meta: Manifest = serde_json::from_value(value)?;
            meta.validate_native_contract()?;
            Ok(meta)
        };
        for class in SlotClass::ALL {
            for kernel in SlotKernel::ALL.into_iter().filter(|kernel| kernel.serves(class)) {
                let meta = check(slot_program(class, kernel, 256)).with_context(|| format!("{class:?} {kernel:?}"))?;
                let export = meta.slots()?.unwrap();
                assert_eq!((export.class, export.kernel), (class, kernel));
                let a8 = kernel == SlotKernel::A8Prefill;
                assert_eq!(meta.fitq_ws_a8()?.is_some(), a8);
                assert_eq!(meta.dispatch(Exl3Epilogue::Sum)?, Dispatch { sum: true, core_output_slot: a8.then_some(45),
                    output_slot: Some(1), down_svh: a8 });
                assert_eq!(meta.dispatch(Exl3Epilogue::PartialReplies).is_err(), a8, "a direct reduce leaves no FC2 rows");
            }
        }
        let refused: [(SlotKernel, &str, fn(&mut serde_json::Value)); 13] = [
            (SlotKernel::A16Decode, "wide decode", |m| m["capacity"] = 256.into()),
            (SlotKernel::A16Decode, "prefill schedule", |m| m["warp_specialized"] = true.into()),
            (SlotKernel::A16Decode, "INT8 decode flag", |m| m["a8_decode"] = true.into()),
            (SlotKernel::A8Decode, "no INT8 decode flag", |m| { m.as_object_mut().unwrap().remove("a8_decode"); }),
            (SlotKernel::A8Decode, "wide INT8 decode", |m| m["capacity"] = 80.into()),
            (SlotKernel::C6Decode, "wide C6", |m| m["capacity"] = 128.into()),
            (SlotKernel::C6Decode, "C6 on a Spark", |m| m["compute"] = serde_json::json!([12, 1])),
            (SlotKernel::C6Decode, "ungated C6", |m| m["activation"] = "clamped_relu2".into()),
            (SlotKernel::A16Prefill, "narrow prefill", |m| m["capacity"] = 128.into()),
            (SlotKernel::A16Prefill, "route block", |m| m["route_block"] = 8.into()),
            (SlotKernel::A8Prefill, "no contract", |m| { m.as_object_mut().unwrap().remove("fitq_ws_a8"); }),
            (SlotKernel::A8Prefill, "64-bit accumulator", |m| m["fitq_ws_a8"]["accum_bits"] = 64.into()),
            (SlotKernel::A8Prefill, "per-expert SUH", |m| m["fitq_ws_a8"]["broadcast_suh"] = false.into()),
        ];
        for (kernel, what, edit) in refused {
            let mut manifest = slot_program(SlotClass::M, kernel, 256);
            edit(&mut manifest);
            assert!(check(manifest).is_err(), "{what}");
        }
        // Only the INT8 prefill's core takes the token sum's pointers.
        for slot in ["down_svh_ptr", "output_ptr"] {
            let mut summing = slot_program(SlotClass::M, SlotKernel::A16Decode, 256);
            summing["objects"][0]["pointer_slots"].as_array_mut().unwrap().push(slot.into());
            let error = check(summing)?.dispatch(Exl3Epilogue::Sum).unwrap_err().to_string();
            assert!(error.contains("unexpected down_svh_ptr/output_ptr"), "{slot}: {error}");
        }
        // The Spark INT8 prefill: one FC1 row for both projections, BF16 sums, finalized in the core.
        let mut spark = slot_program(SlotClass::M, SlotKernel::A8Prefill, 256);
        spark["compute"] = serde_json::json!([12, 1]);
        spark["output_dtype"] = "bf16".into();
        for (key, value) in [("broadcast_suh", false.into()), ("shared_fc1_rotation", true.into()),
            ("in_kernel_finalize", true.into()), ("sum_input", serde_json::json!({"buffer": "fc2", "offset_bytes": 0}))] {
            spark["fitq_ws_a8"][key] = value;
        }
        assert!(check(spark.clone())?.fitq_ws_a8()?.unwrap().shared_fc1_rotation);
        // Ungated experts have one projection: the Spark program keeps separate rows, and still finalizes in the core.
        let mut ungated = spark.clone();
        ungated["activation"] = "clamped_relu2".into();
        assert!(check(ungated.clone()).is_err(), "ungated experts have no shared FC1 row");
        ungated["fitq_ws_a8"]["shared_fc1_rotation"] = false.into();
        ungated["fitq_ws_a8"]["broadcast_suh"] = true.into();
        let contract = check(ungated.clone())?.fitq_ws_a8()?.unwrap().clone();
        assert!(contract.in_kernel_finalize && contract.broadcast_suh && !contract.shared_fc1_rotation);
        // No other program takes that form: gated experts on a Spark, FP32 sums, or a separate sum.
        let refused: [(&str, fn(&mut serde_json::Value)); 4] = [
            ("gated", |m| { m.as_object_mut().unwrap().remove("activation"); }),
            ("FP32 sums", |m| m["output_dtype"] = "fp32".into()),
            ("a separate sum", |m| {
                m["fitq_ws_a8"]["in_kernel_finalize"] = false.into();
                m["fitq_ws_a8"]["sum_input"] = serde_json::json!({"buffer": "workspace",
                    "offset_bytes": super::super::fitq_ws_a8::SUM_INPUT_OFFSET});
            }),
            ("SM120", |m| m["compute"] = serde_json::json!([12, 0])),
        ];
        for (what, edit) in refused {
            let mut manifest = ungated.clone();
            edit(&mut manifest);
            assert!(check(manifest).is_err(), "{what}");
        }
        Ok(())
    }

    /// The same contract, on the exports of real slot packages: `CUTEAFD_FITQ2_SLOT_PACKAGES` lists package
    /// folders (`:` between them).
    #[test]
    #[ignore = "requires package_exl3_aot slot packages in CUTEAFD_FITQ2_SLOT_PACKAGES"]
    fn real_slot_packages_hold_the_contract_of_their_kernel() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::SlotKernel;
        let mut seen = std::collections::BTreeMap::new();
        for package in std::env::var("CUTEAFD_FITQ2_SLOT_PACKAGES")?.split(':') {
            for layout in std::fs::read_dir(package)?.filter_map(|entry| entry.ok()).filter(|e| e.path().is_dir()) {
                for export in std::fs::read_dir(layout.path())? {
                    let export = export?;
                    let name = export.file_name().into_string().unwrap();
                    let meta: Manifest = serde_json::from_slice(
                        &super::super::read_export_manifest_bytes(&export.path(), None)?)?;
                    (|| -> Result<()> {
                        meta.validate_native_contract()?;
                        let kernel = meta.slots()?.context("no slot record")?.kernel;
                        let suffix = match kernel {
                            SlotKernel::A16Decode | SlotKernel::A16Prefill => "",
                            SlotKernel::C6Decode => "-c6",
                            SlotKernel::A8Prefill => "-a8",
                            SlotKernel::A8Decode => "-a8-decode",
                        };
                        ensure!(name == format!("m{}{suffix}", meta.capacity), "named {name}, runs {kernel:?}");
                        meta.dispatch(Exl3Epilogue::Sum)?;
                        ensure!(meta.private_allocations(Exl3Epilogue::Sum, Exl3WorkspaceAlign::Standard, true)?.last()
                            .is_some_and(|(name, _)| name == "slot_sentinel"), "no absent-slot guard");
                        *seen.entry((meta.compute, format!("{kernel:?}"))).or_insert(0usize) += 1;
                        Ok(())
                    })().with_context(|| export.path().display().to_string())?;
                }
            }
        }
        println!("{seen:?}");
        // C6 and the INT8 decode run on the RTX only.
        assert_eq!(seen.keys().filter(|(compute, _)| *compute == Some([12, 1])).count(), 3);
        assert_eq!(seen.keys().filter(|(compute, _)| *compute == Some([12, 0])).count(), 5);
        Ok(())
    }

    /// #1053 (a4) review #4051: the executor's private allocations for a slot-class binary (the
    /// buffer owners, the LUT, then the 64 B absent-slot guard) are exactly the planned layout's
    /// private owners and RTX receipts, and on the Spark assemble path its private bytes plus the
    /// shared arena equal the planned budget; a paired export plans and allocates no guard.
    #[test]
    fn slot_private_allocations_reconcile_with_planned_layout_and_receipts() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SLOT_SENTINEL_BYTES};
        use cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout;
        let with_buffers = |mut doc: serde_json::Value, capacity: usize| {
            doc["capacity"] = capacity.into();
            doc["trellis_lut"]["bytes"] = 4096.into();
            doc["buffers"] = serde_json::json!({
                "fc1": {"allocation": "fc1", "dtype": "f32", "bytes": capacity * 1024, "zero_on_create": false},
                "packed_route_count": {"allocation": "packed_route_count", "dtype": "i32", "bytes": 4,
                    "zero_on_create": true},
                "workspace": {"allocation": "workspace", "dtype": "i32", "bytes": capacity * 64,
                    "zero_on_create": true}});
            doc
        };
        let slot = |capacity| with_buffers(slot_manifest(SlotClass::M, 256), capacity);
        let paired = |capacity| {
            let mut doc = slot(capacity);
            for key in ["fitq2_slots", "native_info_version"] {
                doc.as_object_mut().unwrap().remove(key);
            }
            doc
        };
        for (label, manifests) in [("slot", vec![slot(1), slot(16)]), ("paired", vec![paired(1), paired(16)])] {
            for align in [Exl3WorkspaceAlign::Standard, Exl3WorkspaceAlign::Align64K] {
                let layout = Exl3WorkspaceLayout::from_manifests_with_align(&manifests, false, Exl3Epilogue::Sum,
                    align)?;
                let mut private = Vec::new();
                for doc in &manifests {
                    let meta: Manifest = serde_json::from_value(doc.clone())?;
                    let owners = meta.private_allocations(Exl3Epilogue::Sum, align, true)?;
                    assert_eq!(owners.last().map(|(name, _)| name == "slot_sentinel"), Some(label == "slot"));
                    private.extend(owners.into_iter()
                        .map(|(name, bytes)| (format!("capacity.{}.{name}", meta.capacity), bytes as u64)));
                }
                let planned_private = layout.owners.iter().filter(|owner| !owner.name.starts_with("shared."))
                    .map(|owner| (owner.name.clone(), owner.bytes)).collect::<Vec<_>>();
                assert_eq!(private, planned_private, "{label} {align:?}");
                // RTX: the executor's storage receipts (`execution.<i>.storage.<n>` in allocation
                // order) are the planner's receipts.
                let receipts = Exl3WorkspaceLayout::rtx_receipts(
                    layout.owners.iter().map(|owner| (owner.name.as_str(), owner.bytes)), &[1, 16])?;
                let mut runtime = Vec::new();
                for (index, doc) in manifests.iter().enumerate() {
                    let meta: Manifest = serde_json::from_value(doc.clone())?;
                    for (n, (_, bytes)) in meta.private_allocations(Exl3Epilogue::Sum, align, true)?.into_iter()
                        .enumerate() {
                        runtime.push((format!("execution.{index}.storage.{n}"), bytes as u64));
                    }
                }
                let receipted = receipts.into_iter().filter(|(name, _)| name.contains(".storage."))
                    .collect::<Vec<_>>();
                assert_eq!(runtime, receipted, "{label} {align:?}");
                // Spark assemble: executions' private bytes plus the shared arena are the plan.
                let shared: u64 = layout.shared_owners().map(|(_, bytes, _)| bytes).sum();
                let allocated: u64 = private.iter().map(|(_, bytes)| bytes).sum::<u64>() + shared;
                assert_eq!(allocated, layout.bytes()?, "{label} {align:?}");
                if align == Exl3WorkspaceAlign::Standard {
                    assert_eq!(Exl3Workspace::plan_manifests(&manifests, Exl3InputFormat::Bf16,
                        Exl3Epilogue::Sum)? as u64, allocated, "{label}");
                }
            }
        }
        let slot_meta: Manifest = serde_json::from_value(slot(16))?;
        let paired_meta: Manifest = serde_json::from_value(paired(16))?;
        assert_eq!(slot_meta.workspace_bytes(Exl3InputFormat::Bf16, Exl3Epilogue::Sum)?,
            paired_meta.workspace_bytes(Exl3InputFormat::Bf16, Exl3Epilogue::Sum)? + SLOT_SENTINEL_BYTES);
        Ok(())
    }

    fn writer_geometry() -> cuteafd_core::ExpertGeometry {
        cuteafd_core::ExpertGeometry { hidden: 256, experts: 4, topk: 2, intermediate: 256, layers: 3,
            activation: cuteafd_core::ExpertActivation::SiluUnclamped }
    }

    fn fake(address: usize, bytes: usize) -> CuteafdDeviceBuffer {
        CuteafdDeviceBuffer { ptr: address as *mut c_void, bytes, ..Default::default() }
    }

    /// #1053 (a3), done-when: the real writer's 3-code package (layers of 3, 2 and 1 codes) plans and
    /// stages in the slot ABI, every layer validates against ONE class M export, and each layer's
    /// binding builds that export's 4-slot core and sum tables: resident slots carry the layer's
    /// regions, counts and markers, absent slots the sentinel, code 0 and zero counts, and every
    /// stride is `total_experts = E`.
    #[test]
    fn three_code_package_stages_and_binds_one_slot_class_table_per_layer() -> Result<()> {
        use crate::shared::fitq2_staging::{stage_routed_layer, HostArenaSink};
        use cuteafd_loader_io::formats::{exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2}, fitq2::slots::SlotClass};
        use cuteafd_loader_placement::{
            formats::{fitq2::{plan_routed_staging, ExpertTileOrder, Fitq2RoutedAbi},
                fitq2_writer_fixture::materialize_fitq2_writer_3code},
            plan::checkpoint::{CheckpointView, CoreView},
            V41Exl3Layer,
        };
        let root = tempfile::tempdir()?;
        materialize_fitq2_writer_3code(root.path())?;
        let view = CheckpointView::select(root.path(), CoreView::Original)?;
        let expected = [&[FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2][..], &[FITQ_FQ1P25, FITQ_FQ2], &[FITQ_FQ1P25]];
        for world in [1, 2] {
            let meta: Manifest = serde_json::from_value(slot_manifest(SlotClass::M, 256 / world))?;
            meta.validate_native_contract()?;
            assert_eq!(meta.dispatch(Exl3Epilogue::Sum)?, Dispatch { sum: true, core_output_slot: None,
                output_slot: Some(1), down_svh: false });
            assert!(meta.fitq_ws_a8()?.is_none(), "a8_decode carries no WS A8 contract");
            let plans = plan_routed_staging(&view, world, world - 1, false, false, ExpertTileOrder::InputMajor)?;
            for (layer, codes) in expected.iter().enumerate() {
                let plan = &plans[&format!("model.layers.{layer}.mlp")];
                let mut sink = HostArenaSink::new(plan.arena_layout("host")?);
                stage_routed_layer(view.snapshot(), plan, &mut sink)?;
                sink.verify_complete()?;
                let residency = super::super::fitq2::residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer), plan)?;
                assert_eq!((residency.tiers.as_slice(), residency.fitq2_abi), (*codes, Fitq2RoutedAbi::Slots));
                meta.validate_residency(&residency, writer_geometry())?;

                // Bind with stand-in addresses: each region at its own address, the sentinel at 0x100000.
                let address = |name: &str| -> Result<CuteafdDeviceBuffer> {
                    let index = residency.buffers.iter().position(|buffer| buffer.name == name)
                        .with_context(|| format!("missing buffer {name}"))?;
                    Ok(fake(0x1000 * (index + 1), residency.buffers[index].bytes))
                };
                let sentinel = fake(0x10_0000, 64);
                // The shared workspace owners, each at its own address (production: one allocation per
                // manifest buffer, plus the LUT).
                const WORKSPACE: [&str; 13] = ["rotation_gate", "rotation_up", "fc1", "activated", "fc2",
                    "packed_route_indices", "block_expert_ids", "packed_route_count", "fc1_scratch", "fc2_scratch",
                    "workspace", "output", "trellis_lut_ptr"];
                let workspace_address = |name: &str| 0x2000_0000 + 0x1000 * WORKSPACE.iter()
                    .position(|owner| *owner == name).unwrap();
                let workspace = WORKSPACE.iter().map(|&name| (name.to_owned(), fake(workspace_address(name), 16)))
                    .collect::<BTreeMap<_, _>>();
                let (pointers, values) = meta.layer_bindings(Exl3Epilogue::Sum, false, &workspace, &residency,
                    address, Some(sentinel))?;
                let core = Table::build(&meta.objects[0], &pointers, &values)?;
                let sum = Table::build(&meta.objects[1], &pointers, &values)?;
                assert_eq!((core.pointers.len(), core.scalars.len(), sum.scalars.as_slice()), (44, 20, &[4, 4, 1][..]));
                // Every table entry, in the exported ABI order, from the names alone: per-call inputs
                // stay null, workspace slots take their owner, layer slots their residency table,
                // resident slots their tier regions and absent slots the sentinel.
                let expected = |name: &str| -> Result<usize> {
                    let region = |name: &str| -> Result<usize> { Ok(address(name)?.ptr as usize) };
                    Ok(match name {
                        "rotation_input_ptr" | "raw_topk_ids" | "topk_weights_ptr" | "route_expert_ids_ptr" => 0,
                        "fc2_ptr" => workspace_address("fc2"),
                        "output_ptr" => workspace_address("output"),
                        "descriptor_map_ptr" => region("descriptor_map")?,
                        "global_to_combined_ptr" | "expert_map_ptr" => region("global_to_combined")?,
                        "intermediate_rotations_ptr" => region("intermediate_rotations")?,
                        "svh_ptr" => region("down_svh")?,
                        "gate_suh_ptr" => region("gate_suh")?,
                        "up_suh_ptr" => region("up_suh")?,
                        name if name.starts_with('t') && name.as_bytes()[1].is_ascii_digit() => {
                            let slot = usize::from(name.as_bytes()[1] - b'0');
                            let field = name[3..].strip_suffix("_ptr").unwrap();
                            match (slot < codes.len(), field) {
                                (true, "w13" | "w2") => region(&format!("tier{slot}_{field}"))?,
                                (true, "w13_scales" | "w2_scales") => region("dummy_scales")?,
                                (true, _) => region(&format!("tier{slot}_{}_srow", &field[..field.len() - 7]))? + 16,
                                (false, "w13_global" | "w2_global") => 0x10_0010,
                                (false, _) => 0x10_0000,
                            }
                        }
                        name => workspace_address(name),
                    })
                };
                for (object, table) in [(&meta.objects[0], &core), (&meta.objects[1], &sum)] {
                    let want = object.pointer_slots.iter().map(|name| expected(name)).collect::<Result<Vec<_>>>()?;
                    assert_eq!(table.pointers.iter().map(|&p| p as usize).collect::<Vec<_>>(), want, "{}", object.label);
                }
                assert_eq!(values["grid_x"], 188);
                let scalar = |name: &str| values[name];
                assert_eq!((scalar("total_experts"), scalar("route_num_experts")), (4, 4));
                for slot in 0..4 {
                    let pointer = |field: &str| pointers[&format!("t{slot}_{field}_ptr")].ptr as usize;
                    match codes.get(slot) {
                        Some(&code) => {
                            let counts = residency.projection_counts[slot];
                            assert_eq!(scalar(&format!("tier{slot}_code")), code as i32);
                            assert_eq!([scalar(&format!("tier{slot}_gate_experts")),
                                scalar(&format!("tier{slot}_up_experts")),
                                scalar(&format!("tier{slot}_fc2_experts"))], counts.map(|count| count as i32));
                            assert_eq!(pointer("w13"), address(&format!("tier{slot}_w13"))?.ptr as usize);
                            // Q codes bind their row scales past the 16-byte unit header.
                            assert_eq!(pointer("w2_global"), address(&format!("tier{slot}_w2_srow"))?.ptr as usize + 16);
                        }
                        None => {
                            assert_eq!(scalar(&format!("tier{slot}_code")), 0);
                            for name in ["gate_experts", "up_experts", "fc2_experts"] {
                                assert_eq!(scalar(&format!("tier{slot}_{name}")), 0);
                            }
                            for field in ["w13", "w2", "w13_scales", "w2_scales"] {
                                assert_eq!(pointer(field), 0x10_0000);
                            }
                            assert_eq!((pointer("w13_global"), pointer("w2_global")), (0x10_0010, 0x10_0010));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Hy4-flash (#1173): each layer of a package binds the exported launch tables, entry by entry and in the exported
    /// order, in the slots of its own codes. Layer 1 has three codes; layer 7 has one matrix in fq5 and one expert in fq6.
    #[test]
    fn hy4_flash_layers_bind_the_exported_launch_tables_in_order() -> Result<()> {
        use crate::shared::experts::rtx::exl3::fitq2::fixture::slot_export_manifest;
        use cuteafd_loader_hy4::families::hy4_flash::fitq2::{fixture, Catalog, ExpertRank};
        use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotKernel, FITQ2_CODE_LADDER};
        use cuteafd_loader_placement::{formats::fitq2::ExpertTileOrder, plan::checkpoint::{CheckpointView, CoreView},
            V41Exl3Layer};
        let rare = |name: &str| -> Option<&'static str> {
            let tail = name.strip_prefix("model.layers.7.mlp.experts.")?;
            Some(match tail { "300.gate_up" | "300.down" => "fq6", "511.down" => "fq5", _ => "fq1p5" })
        };
        let root = tempfile::tempdir()?;
        fixture::write_with(root.path(), rare, |_| {});
        let view = CheckpointView::select(root.path(), CoreView::Original)?;
        let catalog = Catalog::open(&view)?;
        let geometry = cuteafd_core::ExpertGeometry::HY4_FLASH;
        // Codes by slot, with how many gate, up and down matrices each has.
        let expected = [
            (1, vec![("fq0p75", [171, 171, 170]), ("fq1", [171, 171, 171]), ("fq1p25", [170, 170, 171])]),
            (7, vec![("fq1p5", [511, 511, 510]), ("fq5", [0, 0, 1]), ("fq6", [1, 1, 1])]),
        ];
        for (world, spark) in [(1, false), (2, false), (1, true), (2, true), (4, true)] {
            for (kernel, capacity) in [(SlotKernel::A16Decode, 80), (SlotKernel::A16Prefill, 256), (SlotKernel::A8Prefill, 256)] {
                let (compute, dtype) = if spark { ([12, 1], "bf16") } else { ([12, 0], "fp32") };
                let meta: Manifest = serde_json::from_value(slot_export_manifest(geometry, world, 1, SlotClass::X, kernel,
                    ExpertTileOrder::InputMajor, compute, dtype, capacity))?;
                meta.validate_native_contract()?;
                for (layer, codes) in &expected {
                    let plan = catalog.routed_layer(&view, *layer, ExpertRank { rank: world - 1, world, spark },
                        kernel.a8(), ExpertTileOrder::InputMajor)?;
                    let residency = super::super::fitq2::residency_for_fitq2_layer(V41Exl3Layer::Backbone(*layer), &plan)?;
                    meta.validate_residency(&residency, geometry)?;
                    let address = |name: &str| -> Result<CuteafdDeviceBuffer> {
                        let index = residency.buffers.iter().position(|buffer| buffer.name == name)
                            .with_context(|| format!("missing buffer {name}"))?;
                        Ok(fake(0x1000 * (index + 1), residency.buffers[index].bytes))
                    };
                    let owners: Vec<String> = meta.buffers.keys().cloned().chain(["trellis_lut_ptr".into()]).collect();
                    let owner = |name: &str| owners.iter().position(|owner| owner == name).map(|i| 0x2000_0000 + 0x1000 * i);
                    let workspace = owners.iter().map(|name| (name.clone(),
                        fake(owner(name).unwrap(), meta.buffers.get(name).map_or(16, |buffer| buffer.bytes)))).collect();
                    let down_svh = meta.dispatch(Exl3Epilogue::Sum)?.down_svh;
                    let (mut pointers, mut values) = meta.layer_bindings(Exl3Epilogue::Sum, down_svh, &workspace, &residency, address,
                        Some(fake(0x10_0000, 64)))?;
                    // Certified from the layer's scales when it is mounted.
                    if kernel.a8() { values.insert("accum_shift".into(), 9); }
                    if let Some(contract) = meta.fitq_ws_a8()? { bind_sum_input(contract, &mut pointers)?; }
                    let label = format!("layer {layer} rank {} of {world} spark {spark} {kernel:?}", world - 1);
                    let pointer = |name: &str| -> Result<usize> {
                        let region = |name: &str| -> Result<usize> { Ok(address(name)?.ptr as usize) };
                        if let Some((slot, field)) = name.strip_prefix('t').and_then(|name| name.split_once('_'))
                            .and_then(|(slot, field)| Some((slot.parse::<usize>().ok()?, field.strip_suffix("_ptr")?))) {
                            return Ok(match (codes.get(slot), field) {
                                (Some(_), "w13" | "w2") => region(&format!("tier{slot}_{field}"))?,
                                (Some(_), "w13_scales" | "w2_scales") => region("dummy_scales")?,
                                // The scales follow the 16 bytes of the code's unit; fq6 has none.
                                (Some((code, _)), "w13_global" | "w2_global") => {
                                    let matrix = field.strip_suffix("_global").unwrap();
                                    region(&format!("tier{slot}_{matrix}_srow"))? + if *code == "fq6" { 0 } else { 16 }
                                }
                                (None, "w13_global" | "w2_global") => 0x10_0010,
                                (None, "w13" | "w2" | "w13_scales" | "w2_scales") => 0x10_0000,
                                other => anyhow::bail!("{other:?}"),
                            });
                        }
                        Ok(match name {
                            "rotation_input_ptr" | "raw_topk_ids" | "topk_weights_ptr" | "route_expert_ids_ptr" => 0,
                            "descriptor_map_ptr" => region("descriptor_map")?,
                            "global_to_combined_ptr" | "expert_map_ptr" => region("global_to_combined")?,
                            "intermediate_rotations_ptr" => region("intermediate_rotations")?,
                            "svh_ptr" | "down_svh_ptr" => region("down_svh")?,
                            // On cards the INT8 core leaves the rows to sum 1536 bytes into its workspace.
                            "fc2_ptr" if kernel.a8() && !spark => owner("workspace").unwrap() + 1536,
                            "gate_suh_ptr" => region("gate_suh")?,
                            "up_suh_ptr" => region("up_suh")?,
                            name => owner(name).or_else(|| owner(name.strip_suffix("_ptr")?)).with_context(|| name.to_owned())?,
                        })
                    };
                    let core = Table::build(&meta.objects[0], &pointers, &values)?;
                    let sum = Table::build(&meta.objects[1], &pointers, &values)?;
                    for (object, table) in [(&meta.objects[0], &core), (&meta.objects[1], &sum)] {
                        for ((name, &bound), index) in object.pointer_slots.iter().zip(&table.pointers).zip(0..) {
                            assert_eq!(bound as usize, pointer(name)?, "{label}: {} pointer {index} {name}", object.label);
                        }
                        assert_eq!(object.pointer_slots.len(), table.pointers.len(), "{label}");
                    }
                    // Scalars in exported order: experts, rows and SMs per call, then four slots of each kind.
                    let marker = |code: &str| FITQ2_CODE_LADDER.iter().find(|(name, _)| *name == code).unwrap().1 as i32;
                    let slots = |field: &dyn Fn(&(&str, [i32; 3])) -> i32| (0..4).map(|slot| codes.get(slot).map_or(0, field))
                        .collect::<Vec<_>>();
                    let tables = [slots(&|(code, _)| marker(code)), slots(&|(_, n)| n[0]), slots(&|(_, n)| n[1]), slots(&|(_, n)| n[2])].concat();
                    assert_eq!(core.scalars[0], 512, "{label}");
                    assert_eq!(core.scalars[3..19], tables[..], "{label}");
                    assert_eq!(core.scalars[19], 512, "{label}");
                    assert_eq!(core.scalars[20..], if kernel.a8() { vec![9] } else { vec![] }, "{label}");
                }
            }
        }
        Ok(())
    }

    /// #1053 (a3): exports and residencies bind only in their own form, refused by name before any
    /// other check; a slot export refuses a layer whose codes leave its class menu.
    #[test]
    fn slot_layers_refuse_other_exports_and_codes_outside_the_class() -> Result<()> {
        use cuteafd_loader_io::formats::{exl3_storage::FITQ_Q3K4P5, fitq2::slots::SlotClass};
        use cuteafd_loader_placement::{
            formats::{fitq2::{plan_routed_staging, ExpertTileOrder},
                fitq2_writer_fixture::materialize_fitq2_writer_3code},
            plan::checkpoint::{CheckpointView, CoreView},
            V41Exl3Layer,
        };
        let root = tempfile::tempdir()?;
        materialize_fitq2_writer_3code(root.path())?;
        let view = CheckpointView::select(root.path(), CoreView::Original)?;
        let slots = plan_routed_staging(&view, 1, 0, false, false, ExpertTileOrder::InputMajor)?;
        let residency = |plans: &BTreeMap<String, _>, layer: usize| super::super::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(layer), &plans[&format!("model.layers.{layer}.mlp")]);
        let slot_meta: Manifest = serde_json::from_value(slot_manifest(SlotClass::M, 256))?;
        let mut two_tier = slot_manifest(SlotClass::M, 256);
        for key in ["fitq2_slots", "fitq2_routed_layout", "native_info_version", "fitq_abi"] {
            two_tier.as_object_mut().unwrap().remove(key);
        }
        two_tier["bits"] = serde_json::json!([3, 4]);
        two_tier["codebook"] = "mul1".into();
        let two_tier: Manifest = serde_json::from_value(two_tier)?;
        two_tier.validate_native_contract()?;
        fn refused(meta: &Manifest, layout: &cuteafd_loader_placement::V41Exl3Residency) -> String {
            format!("{:#}", meta.validate_residency(layout, writer_geometry()).unwrap_err())
        }

        let error = refused(&two_tier, &residency(&slots, 1)?);
        assert!(error.contains("laid out for the slot ABI") && error.contains("fq1p25 + fq2"), "{error}");
        let mut two_tier_layout = residency(&slots, 1)?;
        two_tier_layout.fitq2_abi = Default::default();
        let error = refused(&slot_meta, &two_tier_layout);
        assert!(error.contains("has the two-tier layout"), "{error}");
        // A slot export binds only a FITQ residency that carries every tier's row scales.
        slot_meta.validate_residency(&residency(&slots, 1)?, writer_geometry())?;
        let mut other_codebook = residency(&slots, 1)?;
        other_codebook.codebook = cuteafd_loader_io::Exl3Codebook::Mul1;
        let error = refused(&slot_meta, &other_codebook);
        assert!(error.contains("bind FP32 row-scale FITQ weights"), "{error}");
        for table in ["tier0_w13_srow", "tier0_w2_srow", "tier1_w13_srow", "tier1_w2_srow"] {
            let mut unscaled = residency(&slots, 1)?;
            unscaled.buffers.retain(|buffer| buffer.name != table);
            let error = refused(&slot_meta, &unscaled);
            assert!(error.contains(&format!("lacks its {table} row-scale table")), "{error}");
        }
        // fq4p5 lies in class X: the class M export refuses it and names the class it needs.
        let mut outside = residency(&slots, 2)?;
        outside.tiers = vec![FITQ_Q3K4P5];
        let error = refused(&slot_meta, &outside);
        assert!(error.contains("do not lie in the slot class M menu") && error.contains("class X"), "{error}");
        // A drifted menu or mask fails at the export contract, not at bind.
        for (key, value) in [("menu", serde_json::json!(SlotClass::X.menu())), ("fitq_code_menu", 0x7fff.into()),
            ("slot_count", 2.into())] {
            let mut manifest = slot_manifest(SlotClass::M, 256);
            manifest["fitq2_slots"][key] = value;
            let meta: Manifest = serde_json::from_value(manifest)?;
            assert!(meta.validate_native_contract().is_err(), "{key}");
        }
        let mut manifest = slot_manifest(SlotClass::M, 256);
        manifest.as_object_mut().unwrap().remove("fitq2_slots");
        let refused = |manifest: &serde_json::Value| -> Result<String> {
            Ok(format!("{:#}", serde_json::from_value::<Manifest>(manifest.clone())?.validate_native_contract().unwrap_err()))
        };
        let error = refused(&manifest)?;
        assert!(error.contains("lacks its fitq2_slots record"), "{error}");
        manifest.as_object_mut().unwrap().remove("native_info_version");
        let error = refused(&manifest)?;
        assert!(error.contains("FITQ exports are slot-class programs"), "{error}");
        Ok(())
    }

    /// #1053 (a3), DESIGN-1053 1.4(i) tests: corrupted copies of a valid slot layer fail with the
    /// slot or descriptor entry named.
    /// #1053 (a3), Spark RTX row: the shared FITQ 2.0 manifest check takes a slot-class export
    /// through the menu contract (no pair lookup), and refuses a record whose tile order differs
    /// from its routed layout or the plan's.
    #[test]
    fn fitq2_manifest_check_takes_slot_class_exports_through_the_menu_contract() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
        use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
        let mut geometry = writer_geometry();
        geometry.activation = cuteafd_core::ExpertActivation::SiluUnclamped;
        for class in SlotClass::ALL {
            Exl3Execution::validate_fitq2_manifest(&slot_manifest(class, 256), geometry, 8, 1, 1,
                ExpertTileOrder::InputMajor, [12, 0])?;
        }
        let error = format!("{:#}", Exl3Execution::validate_fitq2_manifest(&slot_manifest(SlotClass::X, 256),
            geometry, 8, 1, 1, ExpertTileOrder::N64Major, [12, 0]).unwrap_err());
        assert!(error.contains("Option-C layout"), "{error}");
        let mut skewed = slot_manifest(SlotClass::X, 256);
        skewed["fitq2_slots"]["tile_order"] = "n64_major".into();
        let error = format!("{:#}", Exl3Execution::validate_fitq2_manifest(&skewed, geometry, 8, 1, 1,
            ExpertTileOrder::InputMajor, [12, 0]).unwrap_err());
        assert!(error.contains("differs from its routed layout"), "{error}");
        Ok(())
    }

    #[test]
    fn slot_layer_validation_names_each_corrupted_entry() -> Result<()> {
        use cuteafd_loader_placement::{
            formats::{fitq2::{plan_routed_staging, ExpertTileOrder},
                fitq2_writer_fixture::materialize_fitq2_writer_3code},
            plan::checkpoint::{CheckpointView, CoreView},
            V41Exl3Layer,
        };
        let root = tempfile::tempdir()?;
        materialize_fitq2_writer_3code(root.path())?;
        let view = CheckpointView::select(root.path(), CoreView::Original)?;
        let plans = plan_routed_staging(&view, 1, 0, false, false, ExpertTileOrder::InputMajor)?;
        let layout = super::super::fitq2::residency_for_fitq2_layer(V41Exl3Layer::Backbone(0),
            &plans["model.layers.0.mlp"])?;
        let words = layout.buffers.iter().find(|buffer| buffer.name == "descriptor_map").unwrap().initial_words.clone();
        validate_slot_layer(&layout, true, &words, false, None)?;
        let check = |layout: &cuteafd_loader_placement::V41Exl3Residency, gated, words: &[i32], needle: &str| {
            let error = format!("{:#}", validate_slot_layer(layout, gated, words, false, None).unwrap_err());
            assert!(error.contains(needle), "{needle}: {error}");
        };
        let mut bad = words.clone();
        bad[4] = 3 << 9; // up row, expert 0: slot 3 >= k = 3
        check(&layout, true, &bad, "names slot 3 >= k = 3");
        let mut bad = words.clone();
        bad[8] = 7; // down row, expert 0: local 7 >= count
        check(&layout, true, &bad, "local 7 >= slot 0 count");
        let mut bad = words.clone();
        bad[5] = bad[4]; // up row: expert 1 repeats expert 0's (slot, local)
        check(&layout, true, &bad, "repeats");
        let mut bad = words.clone();
        bad[0] = -1;
        check(&layout, true, &bad, "every expert is resident");
        let mut ungated = super::super::fitq2::residency_for_fitq2_layer(V41Exl3Layer::Backbone(0),
            &plans["model.layers.0.mlp"])?;
        check(&ungated, false, &words, "counts [1, 1, 1] (gated false");
        ungated.projection_counts.iter_mut().for_each(|counts| counts[0] = 0);
        check(&ungated, false, &words, "ungated gate row must be -1, expert 0");
        check(&layout, true, &words[..8], "expected 3 x E = 12");
        let mut duplicate = super::super::fitq2::residency_for_fitq2_layer(V41Exl3Layer::Backbone(0),
            &plans["model.layers.0.mlp"])?;
        duplicate.tiers[1] = duplicate.tiers[0];
        check(&duplicate, true, &words, "is absent or repeats");
        let mut overcount = super::super::fitq2::residency_for_fitq2_layer(V41Exl3Layer::Backbone(0),
            &plans["model.layers.0.mlp"])?;
        overcount.projection_counts[0][2] += 1;
        check(&overcount, true, &words, "but the descriptor names");
        Ok(())
    }

    #[test]
    fn partial_residency_slot_layer_validator_enforces_mask_projections_bounds_and_rotations() -> Result<()> {
        use cuteafd_loader_placement::{
            formats::{
                fitq2::{plan_partial_routed_layer_staging, ExpertTileOrder},
                fitq2_writer_fixture::materialize_fitq2_writer_3code,
            },
            plan::checkpoint::{CheckpointView, CoreView},
            V41Exl3Layer,
        };
        let root = tempfile::tempdir()?;
        materialize_fitq2_writer_3code(root.path())?;
        let view = CheckpointView::select(root.path(), CoreView::Original)?;
        // Layer 0 has 4 experts across 3 codes (`fq1p25`, `fq1p75`, `fq2`), where expert 3 has
        // FC1=`fq2`, FC2=`fq1p75`. Select partial subset `[0, 3]` -> experts 1 & 2 are cold (`-1`)!
        let partial_plan = plan_partial_routed_layer_staging(
            &view,
            "model.layers.0.mlp",
            1,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
            &[0, 3],
        )?;
        assert!(partial_plan.is_partial_residency());
        let layout = super::super::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(0),
            &partial_plan,
        )?;
        assert!(layout.partial_residency);
        let mask = layout.resident_bitset.as_deref().context("missing resident_bitset")?;
        assert_eq!(mask, &[0b1001u64]);
        let words = layout
            .buffers
            .iter()
            .find(|buffer| buffer.name == "descriptor_map")
            .unwrap()
            .initial_words
            .clone();

        // Positive: partial_residency = true accepts exact partial descriptor + matching mask.
        validate_slot_layer(&layout, true, &words, true, Some(mask))?;
        // Strict v10 full-coverage mode (`partial_residency = false`) MUST still reject `-1`!
        assert!(validate_slot_layer(&layout, true, &words, false, None).is_err());

        // Pool capacity > live occupancy (`K_stage` headroom, still < 512) passes in partial mode!
        let mut with_headroom = super::super::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(0),
            &partial_plan,
        )?;
        with_headroom.projection_counts[0][0] += 4;
        validate_slot_layer(&with_headroom, true, &words, true, Some(mask))?;

        let check = |layout: &cuteafd_loader_placement::V41Exl3Residency,
                     gated: bool,
                     words: &[i32],
                     mask: Option<&[u64]>,
                     needle: &str| {
            let err = format!(
                "{:#}",
                validate_slot_layer(layout, gated, words, true, mask).unwrap_err()
            );
            assert!(err.contains(needle), "expected {needle:?} in: {err}");
        };

        // 1) Missing mask, wrong mask len, stray high bits, and mask disagreement (resident vs cold).
        check(&layout, true, &words, None, "requires resident_mask");
        check(&layout, true, &words, Some(&[]), "expected 1");
        check(&layout, true, &words, Some(&[0b1001 | (1u64 << 4)]), "stray bits");
        check(&layout, true, &words, Some(&[0b1011]), "but gate projection is cold (-1)");
        check(&layout, true, &words, Some(&[0b0001]), "resident mask marks expert 3 cold");

        // 2) Missing single projection (gate/up resident, down cold) fails closed!
        let mut missing_down = words.clone();
        missing_down[2 * 4 + 3] = -1;
        check(&layout, true, &missing_down, Some(mask), "down projection is cold (-1)");

        // 3) Invalid negative word (`-2`) fails closed!
        let mut bad_neg = words.clone();
        bad_neg[1] = -2;
        check(&layout, true, &bad_neg, Some(mask), "invalid negative word -2");

        // 4) Duplicate live slot in same `(row, slot)` fails closed!
        let mut dup = words.clone();
        dup[3] = dup[0]; // expert 3 gate collides with expert 0 gate (slot 0, local 0)
        check(&layout, true, &dup, Some(mask), "repeats");

        // 5) Out-of-range local (`>= count`) and out-of-range pool capacity (`>= 512`) fail closed!
        let mut oob_local = words.clone();
        oob_local[0] = 5; // slot 0, local 5 >= count 1
        check(&layout, true, &oob_local, Some(mask), "local 5 >= slot 0 count");

        let mut oob_cap = super::super::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(0),
            &partial_plan,
        )?;
        oob_cap.projection_counts[0][0] = 512;
        check(&oob_cap, true, &words, Some(mask), "limit 511");

        // 6) Rotation buffer bounds checks (truncated or missing rotation buffers fail closed!).
        for rot_name in ["gate_suh", "up_suh", "down_svh", "intermediate_rotations"] {
            let mut truncated = super::super::fitq2::residency_for_fitq2_layer(
                V41Exl3Layer::Backbone(0),
                &partial_plan,
            )?;
            truncated
                .buffers
                .iter_mut()
                .find(|b| b.name == rot_name)
                .unwrap()
                .bytes -= 16;
            check(&truncated, true, &words, Some(mask), rot_name);

            let mut missing = super::super::fitq2::residency_for_fitq2_layer(
                V41Exl3Layer::Backbone(0),
                &partial_plan,
            )?;
            missing.buffers.retain(|b| b.name != rot_name);
            check(&missing, true, &words, Some(mask), rot_name);
        }

        // 7) Ungated partial layer: gate row all -1, no gate_suh, up/down match mask!
        let mut ungated = super::super::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(0),
            &partial_plan,
        )?;
        ungated.buffers.retain(|b| b.name != "gate_suh");
        ungated.projection_counts.iter_mut().for_each(|c| c[0] = 0);
        let mut ungated_words = words.clone();
        for w in &mut ungated_words[..4] {
            *w = -1;
        }
        validate_slot_layer(&ungated, false, &ungated_words, true, Some(mask))?;
        ungated_words[0] = 0;
        check(&ungated, false, &ungated_words, Some(mask), "ungated gate row must be -1");
        Ok(())
    }

    /// Build `ragged_map` words and per-slot `(w13_blocks, w2_blocks)` totals matching
    /// SparkInfer `fitq2_slots.py::ragged_map_words`.
    fn build_test_ragged_map(
        descriptor: &[i32],
        experts: usize,
        slots_count: usize,
        gated: bool,
        n_blocks: &[usize],
    ) -> (Vec<i32>, Vec<(usize, usize)>) {
        let bits = if experts <= 512 { 9 } else { 10 };
        let mask = (1usize << bits) - 1;
        let mut words = vec![0i32; 3 * experts];
        let mut gate_totals = vec![0usize; slots_count];
        let mut w13_totals = vec![0usize; slots_count];
        let mut w2_totals = vec![0usize; slots_count];
        for row in 0..3 {
            if row == 0 && !gated {
                continue;
            }
            let mut members: Vec<Vec<(usize, usize)>> = vec![Vec::new(); slots_count];
            for (expert, &desc) in descriptor[row * experts..(row + 1) * experts].iter().enumerate() {
                members[(desc as usize) >> bits].push(((desc as usize) & mask, expert));
            }
            for (slot, slot_members) in members.iter_mut().enumerate() {
                slot_members.sort_unstable();
                let base = if row == 1 && gated { gate_totals[slot] } else { 0 };
                let mut offset = 0usize;
                for &(_, expert) in slot_members.iter() {
                    words[row * experts + expert] = (((base + offset) << RAGGED_OFFSET_SHIFT) | n_blocks[expert]) as i32;
                    offset += n_blocks[expert];
                }
                match row {
                    0 => gate_totals[slot] = offset,
                    1 => w13_totals[slot] = base + offset,
                    2 => w2_totals[slot] = offset,
                    _ => unreachable!(),
                }
            }
        }
        let regions = w13_totals.into_iter().zip(w2_totals).collect();
        (words, regions)
    }

    /// Resize a residency's `tier{s}_{w13,w2,w13_srow,w2_srow}` buffers to exact compact ragged
    /// byte counts and attach `ragged_map` matching `regions` (`(w13_blocks, w2_blocks)` per slot).
    fn compact_ragged_residency(
        layout: &mut cuteafd_loader_placement::V41Exl3Residency,
        hidden: usize,
        map_words: Vec<i32>,
        regions: &[(usize, usize)],
    ) {
        use cuteafd_loader_io::formats::exl3_storage::{fitq_srow_header_bytes, tile_bytes};
        for (slot, (&code, &(w13_blocks, w2_blocks))) in layout.tiers.iter().zip(regions).enumerate() {
            let block_bytes = 8 * (hidden / 16) * tile_bytes(code);
            let down_experts = layout.projection_counts[slot][2];
            let header = fitq_srow_header_bytes(code);
            let sizes = [
                ("w13", if w13_blocks == 0 { 16 } else { w13_blocks * block_bytes }),
                ("w2", if w2_blocks == 0 { 16 } else { w2_blocks * block_bytes }),
                ("w13_srow", header + if w13_blocks == 0 { 16 } else { w13_blocks * 128 * 4 }),
                ("w2_srow", header + if down_experts == 0 { 16 } else { down_experts * hidden * 4 }),
            ];
            for (suffix, bytes) in sizes {
                let name = format!("tier{slot}_{suffix}");
                layout
                    .buffers
                    .iter_mut()
                    .find(|b| b.name == name)
                    .unwrap_or_else(|| panic!("missing buffer {name}"))
                    .bytes = bytes;
            }
        }
        layout.buffers.retain(|b| b.name != "ragged_map");
        layout.buffers.push(cuteafd_loader_placement::V41Exl3ResidentBuffer {
            name: "ragged_map".into(),
            bytes: map_words.len() * 4,
            initial_words: map_words,
        });
    }

    /// A ragged variant of `slot_program` appending `ragged_map_ptr` and `"ragged": true`.
    fn ragged_slot_program(
        class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
        kernel: cuteafd_loader_io::formats::fitq2::slots::SlotKernel,
        intermediate: usize,
    ) -> serde_json::Value {
        let mut doc = slot_program(class, kernel, intermediate);
        doc["ragged"] = true.into();
        doc["objects"][0]["pointer_slots"]
            .as_array_mut()
            .unwrap()
            .push("ragged_map_ptr".into());
        if kernel == cuteafd_loader_io::formats::fitq2::slots::SlotKernel::A16Decode {
            doc["tile"] = serde_json::json!([64, 128, 64, 128]);
        }
        doc
    }

    #[test]
    fn ragged_slot_manifest_contract_enforces_supported_kernels_and_pointer_slots() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotKernel};
        let check = |value: serde_json::Value| -> Result<Manifest> {
            let meta: Manifest = serde_json::from_value(value)?;
            meta.validate_native_contract()?;
            Ok(meta)
        };

        // Supported ragged kernels: A8Decode, A16Decode (generic + input_major + tile[1]==128),
        // A8Prefill, A16Prefill across classes M and X.
        for class in SlotClass::ALL {
            for kernel in [
                SlotKernel::A8Decode,
                SlotKernel::A16Decode,
                SlotKernel::A8Prefill,
                SlotKernel::A16Prefill,
            ] {
                let doc = ragged_slot_program(class, kernel, 256);
                let meta = check(doc.clone()).with_context(|| format!("{class:?} {kernel:?}"))?;
                assert!(meta.ragged);
                let is_a8p = kernel == SlotKernel::A8Prefill;
                let expected_ptrs = if is_a8p { 47 } else { 45 };
                assert_eq!(meta.objects[0].pointer_slots.len(), expected_ptrs);
                assert_eq!(meta.objects[0].pointer_slots.last().map(String::as_str), Some("ragged_map_ptr"));

                // Cross-check the FFI manifest validator used by Exl3Modules::load_manifest.
                let info = cuteafd_ffi::V41Exl3Info {
                    version: cuteafd_ffi::SLOT_NATIVE_INFO_VERSION,
                    output_element_bytes: 4,
                    hidden: 256,
                    intermediate: 256,
                    experts: 4,
                    capacity: meta.capacity,
                    topk: 2,
                    tier_count: 0,
                    bits: [0; 4],
                    core_pointers: expected_ptrs,
                    core_scalars: if is_a8p { cuteafd_ffi::SLOT_A8_PREFILL_CORE_SCALARS } else { cuteafd_ffi::SLOT_CORE_SCALARS },
                    sum_pointers: cuteafd_ffi::SLOT_SUM_POINTERS,
                    sum_scalars: if is_a8p { cuteafd_ffi::SLOT_A8_PREFILL_SUM_SCALARS } else { cuteafd_ffi::SLOT_SUM_SCALARS },
                    slots: Some(cuteafd_ffi::V41Exl3SlotInfo {
                        slot_count: cuteafd_loader_io::formats::fitq2::slots::SLOT_COUNT,
                        class_id: class.id(),
                        menu_mask: kernel.menu_mask(class),
                        tile_order: 0,
                        abi_version: cuteafd_loader_io::formats::fitq2::slots::SLOT_ABI_VERSION,
                    }),
                    ragged: true,
                };
                assert!(info.validate_manifest_ragged(&doc)?);
                let uniform_doc = slot_program(class, kernel, 256);
                let mismatch = info.validate_manifest_ragged(&uniform_doc).unwrap_err().to_string();
                assert!(mismatch.contains("ragged mismatch"), "{mismatch}");
            }
        }
        // n64_major is accepted for A8Decode, A8Prefill, and A16Prefill, but refused for A16Decode.
        for kernel in [SlotKernel::A8Decode, SlotKernel::A8Prefill, SlotKernel::A16Prefill] {
            let mut n64 = ragged_slot_program(SlotClass::X, kernel, 256);
            n64["fitq2_slots"]["tile_order"] = "n64_major".into();
            n64["fitq2_routed_layout"] = "option_c_n64_major".into();
            assert!(check(n64)?.ragged, "{kernel:?} n64_major");
        }

        let check_err = |value: serde_json::Value| -> String {
            format!("{:#}", check(value).err().expect("expected invalid ragged manifest error"))
        };

        // Unsupported ragged forms fail closed.
        let mut c6 = ragged_slot_program(SlotClass::M, SlotKernel::C6Decode, 256);
        assert!(check_err(c6.clone()).contains("not C6"));
        c6["ragged"] = false.into(); // still carries ragged_map_ptr -> refused!
        assert!(check_err(c6).contains("unexpectedly declares ragged_map_ptr"));

        let mut a16_n64 = ragged_slot_program(SlotClass::M, SlotKernel::A16Decode, 256);
        a16_n64["fitq2_slots"]["tile_order"] = "n64_major".into();
        a16_n64["fitq2_routed_layout"] = "option_c_n64_major".into();
        assert!(check_err(a16_n64).contains("input_major"));

        let mut a16_n256 = ragged_slot_program(SlotClass::M, SlotKernel::A16Decode, 256);
        a16_n256["tile"] = serde_json::json!([64, 256, 64, 256]);
        assert!(check_err(a16_n256).contains("128-neuron FC1 N tiles"));

        // Ragged A16 decode manifest with missing `tile` must fail closed.
        let mut a16_missing_tile = ragged_slot_program(SlotClass::M, SlotKernel::A16Decode, 256);
        a16_missing_tile.as_object_mut().unwrap().remove("tile");
        assert!(check_err(a16_missing_tile).contains("128-neuron FC1 N tiles"));

        let mut missing_ptr = ragged_slot_program(SlotClass::M, SlotKernel::A8Decode, 256);
        missing_ptr["objects"][0]["pointer_slots"].as_array_mut().unwrap().pop();
        assert!(check_err(missing_ptr).contains("ending with ragged_map_ptr"));

        // Non-slot (two-tier) export claiming ragged=true fails closed.
        let mut two_tier = slot_manifest(SlotClass::M, 256);
        for key in ["fitq2_slots", "fitq2_routed_layout", "native_info_version", "fitq_abi"] {
            two_tier.as_object_mut().unwrap().remove(key);
        }
        two_tier["bits"] = serde_json::json!([3, 4]);
        two_tier["codebook"] = "mul1".into();
        two_tier["ragged"] = true.into();
        assert!(check_err(two_tier).contains("FITQ 2.0 slot-class export"));

        // Exl3ReductionPlan must refuse mixing uniform and ragged decode exports.
        let dir = tempfile::tempdir()?;
        let m1 = dir.path().join("m1");
        let m16 = dir.path().join("m16");
        std::fs::create_dir_all(&m1)?;
        std::fs::create_dir_all(&m16)?;
        let mut d1 = slot_program(SlotClass::M, SlotKernel::A16Decode, 256);
        d1["capacity"] = 1.into();
        d1["tile"] = serde_json::json!([64, 128, 64, 128]);
        let mut d16 = ragged_slot_program(SlotClass::M, SlotKernel::A16Decode, 256);
        d16["capacity"] = 16.into();
        std::fs::write(m1.join("v41_exl3.json"), serde_json::to_vec(&d1)?)?;
        std::fs::write(m16.join("v41_exl3.json"), serde_json::to_vec(&d16)?)?;
        assert!(Exl3ReductionPlan::new(&[m1.clone(), m16.clone()]).is_err());
        let mut d1_ragged = ragged_slot_program(SlotClass::M, SlotKernel::A16Decode, 256);
        d1_ragged["capacity"] = 1.into();
        std::fs::write(m1.join("v41_exl3.json"), serde_json::to_vec(&d1_ragged)?)?;
        Exl3ReductionPlan::new(&[m1, m16])?;
        Ok(())
    }

    /// Hardcoded golden vectors generated directly from SparkInfer `fitq2_slots.py::ragged_map_words`
    /// (pin `fe4ce515`): E=5, k=2, out-of-order slot locals, zero-block expert `e=2`, distinct FC1/FC2
    /// slot assignments, and `n_blocks = [3, 1, 0, 2, 4]` for both gated and ungated layers.
    #[test]
    fn ragged_map_matches_sparkinfer_golden_vectors() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::{
            fitq_fixed_factor, fitq_srow_header_bytes, tile_bytes, Exl3Codebook, FITQ_Q3K2P5,
        };
        use cuteafd_loader_placement::{
            formats::fitq2::Fitq2RoutedAbi, V41Exl3Layer, V41Exl3Residency, V41Exl3ResidentBuffer,
        };

        const DESC_GATED: [i32; 15] = [1, 513, 2, 0, 512, 1, 513, 2, 0, 512, 0, 513, 1, 514, 512];
        const GOLDEN_GATED_WORDS: [i32; 15] = [
            0x2003, 0x4001, 0x5000, 0x0002, 0x0004,
            0x7003, 0x9001, 0xa000, 0x5002, 0x5004,
            0x0003, 0x4001, 0x3000, 0x5002, 0x0004,
        ];
        const GOLDEN_GATED_REGIONS: [(usize, usize); 2] = [(10, 3), (10, 7)];

        const DESC_UNGATED: [i32; 15] = [-1, -1, -1, -1, -1, 1, 513, 2, 0, 512, 0, 513, 1, 514, 512];
        const GOLDEN_UNGATED_WORDS: [i32; 15] = [
            0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
            0x2003, 0x4001, 0x5000, 0x0002, 0x0004,
            0x0003, 0x4001, 0x3000, 0x5002, 0x0004,
        ];
        const GOLDEN_UNGATED_REGIONS: [(usize, usize); 2] = [(5, 3), (5, 7)];

        let (built_g, regions_g) = build_test_ragged_map(&DESC_GATED, 5, 2, true, &[3, 1, 0, 2, 4]);
        assert_eq!(built_g.as_slice(), &GOLDEN_GATED_WORDS);
        assert_eq!(regions_g.as_slice(), &GOLDEN_GATED_REGIONS);

        let (built_u, regions_u) = build_test_ragged_map(&DESC_UNGATED, 5, 2, false, &[3, 1, 0, 2, 4]);
        assert_eq!(built_u.as_slice(), &GOLDEN_UNGATED_WORDS);
        assert_eq!(regions_u.as_slice(), &GOLDEN_UNGATED_REGIONS);

        // Validate both hardcoded golden vectors directly through validate_ragged_map with exact compact
        // storage (slot 0 = Q code FITQ_Q3K2P5 with 16-byte header, slot 1 = non-Q code fq4 with 0 header).
        let hidden = 256usize;
        let tiers = vec![FITQ_Q3K2P5, 4usize];
        for (gated, desc, words, regions, counts) in [
            (true, &DESC_GATED[..], &GOLDEN_GATED_WORDS[..], &GOLDEN_GATED_REGIONS[..], vec![[3, 3, 2], [2, 2, 3]]),
            (false, &DESC_UNGATED[..], &GOLDEN_UNGATED_WORDS[..], &GOLDEN_UNGATED_REGIONS[..], vec![[0, 3, 2], [0, 2, 3]]),
        ] {
            let mut buffers = Vec::new();
            for (slot, (&code, &(w13_b, w2_b))) in tiers.iter().zip(regions).enumerate() {
                let block_bytes = 8 * (hidden / 16) * tile_bytes(code);
                let header = fitq_srow_header_bytes(code);
                let hdr_words = if header > 0 {
                    vec![0i32, 0, 0, fitq_fixed_factor(code).unwrap() as i32]
                } else {
                    vec![]
                };
                buffers.push(V41Exl3ResidentBuffer {
                    name: format!("tier{slot}_w13"),
                    bytes: w13_b * block_bytes,
                    initial_words: vec![],
                });
                buffers.push(V41Exl3ResidentBuffer {
                    name: format!("tier{slot}_w2"),
                    bytes: w2_b * block_bytes,
                    initial_words: vec![],
                });
                buffers.push(V41Exl3ResidentBuffer {
                    name: format!("tier{slot}_w13_srow"),
                    bytes: header + w13_b * 128 * 4,
                    initial_words: hdr_words.clone(),
                });
                buffers.push(V41Exl3ResidentBuffer {
                    name: format!("tier{slot}_w2_srow"),
                    bytes: header + counts[slot][2] * hidden * 4,
                    initial_words: hdr_words,
                });
            }
            buffers.push(V41Exl3ResidentBuffer {
                name: "ragged_map".into(),
                bytes: words.len() * 4,
                initial_words: words.to_vec(),
            });
            let mut layout = V41Exl3Residency {
                layer: V41Exl3Layer::Backbone(0),
                world: 1,
                rank: 0,
                ep_groups: 1,
                ep_rank: 0,
                total_experts: 5,
                codebook: Exl3Codebook::FitqF32,
                ergo_unit_major: false,
                ergo_spark_grouped: false,
                fitq2_abi: Fitq2RoutedAbi::Slots,
                partial_residency: false,
                resident_bitset: None,
                intermediate_start: 0,
                experts: 5,
                intermediate: 1024, // max_blocks = 8
                tiers: tiers.clone(),
                projection_counts: counts,
                unit_map: None,
                buffers,
                loads: vec![],
            };
            validate_ragged_map(&layout, gated, hidden, desc)?;

            // Perturbing any golden offset must fail closed.
            layout.buffers.last_mut().unwrap().initial_words[5] += 1 << RAGGED_OFFSET_SHIFT;
            assert!(validate_ragged_map(&layout, gated, hidden, desc).is_err());
        }
        Ok(())
    }

    #[test]
    fn ragged_slot_abi_check_map_validation_and_layer_bindings() -> Result<()> {
        use cuteafd_loader_io::formats::{
            exl3_storage::{fitq_fixed_factor, fitq_srow_header_bytes, tile_bytes, Exl3Codebook, FITQ_Q3K2P5},
            fitq2::slots::{SlotClass, SlotKernel},
        };
        use cuteafd_loader_placement::{
            formats::{
                fitq2::{plan_routed_staging, ExpertTileOrder, Fitq2RoutedAbi},
                fitq2_writer_fixture::materialize_fitq2_writer_3code,
            },
            plan::checkpoint::{CheckpointView, CoreView},
            V41Exl3Layer, V41Exl3Residency, V41Exl3ResidentBuffer,
        };
        let root = tempfile::tempdir()?;
        materialize_fitq2_writer_3code(root.path())?;
        let view = CheckpointView::select(root.path(), CoreView::Original)?;
        let plans = plan_routed_staging(&view, 1, 0, false, false, ExpertTileOrder::InputMajor)?;
        let uniform_layout = super::super::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(0),
            &plans["model.layers.0.mlp"],
        )?;
        let desc_words = uniform_layout
            .buffers
            .iter()
            .find(|b| b.name == "descriptor_map")
            .unwrap()
            .initial_words
            .clone();
        let hidden = writer_geometry().hidden as usize;

        // Build truly compact ragged residency with per-expert block counts including a zero-block expert (`[2, 1, 0, 2]`).
        let (map_words, regions) =
            build_test_ragged_map(&desc_words, 4, uniform_layout.tiers.len(), true, &[2, 1, 0, 2]);
        let mut ragged_layout = super::super::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(0),
            &plans["model.layers.0.mlp"],
        )?;
        compact_ragged_residency(&mut ragged_layout, hidden, map_words.clone(), &regions);

        let uniform_meta: Manifest = serde_json::from_value(slot_program(SlotClass::M, SlotKernel::A8Decode, 256))?;
        let ragged_meta: Manifest = serde_json::from_value(ragged_slot_program(SlotClass::M, SlotKernel::A8Decode, 256))?;
        let ragged_a8p: Manifest = serde_json::from_value(ragged_slot_program(SlotClass::M, SlotKernel::A8Prefill, 256))?;

        // 1. check_fitq2_abi & validate_residency: exact compact match succeeds, mismatch fails closed both ways.
        uniform_meta.validate_residency(&uniform_layout, writer_geometry())?;
        ragged_meta.validate_residency(&ragged_layout, writer_geometry())?;
        ragged_a8p.validate_residency(&ragged_layout, writer_geometry())?;

        // Full-width storage paired with a compact ragged_map MUST fail closed!
        let mut full_width_with_compact_map = super::super::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(0),
            &plans["model.layers.0.mlp"],
        )?;
        full_width_with_compact_map.buffers.push(V41Exl3ResidentBuffer {
            name: "ragged_map".into(),
            bytes: map_words.len() * 4,
            initial_words: map_words.clone(),
        });
        let err_fw = format!(
            "{:#}",
            ragged_meta
                .validate_residency(&full_width_with_compact_map, writer_geometry())
                .unwrap_err()
        );
        assert!(err_fw.contains("holds") && err_fw.contains("expected"), "{err_fw}");

        // One block short on w13, w2, w13_srow, and one expert short on w2_srow MUST fail closed!
        let live_slot = regions
            .iter()
            .position(|&(w13, w2)| w13 > 0 && w2 > 0)
            .expect("fixture has at least one live slot");
        let live_code = ragged_layout.tiers[live_slot];
        let one_block_bytes = 8 * (hidden / 16) * tile_bytes(live_code);
        for (suffix, delta) in [
            ("w13", one_block_bytes),
            ("w2", one_block_bytes),
            ("w13_srow", 128 * 4),
            ("w2_srow", hidden * 4),
        ] {
            let buf_name = format!("tier{live_slot}_{suffix}");
            let orig = {
                let buf = ragged_layout.buffers.iter_mut().find(|b| b.name == buf_name).unwrap();
                let orig = buf.bytes;
                buf.bytes = orig.saturating_sub(delta);
                orig
            };
            let map_err = format!(
                "{:#}",
                validate_ragged_map(&ragged_layout, true, hidden, &desc_words).unwrap_err()
            );
            assert!(map_err.contains(&buf_name) && map_err.contains("expected"), "{buf_name}: {map_err}");
            assert!(
                ragged_meta.validate_residency(&ragged_layout, writer_geometry()).is_err(),
                "{buf_name} short by {delta} must fail validate_residency"
            );
            // Also verify a partial shortage (still > Q header) reaches validate_ragged_map through validate_residency.
            if suffix == "w2_srow" {
                ragged_layout.buffers.iter_mut().find(|b| b.name == buf_name).unwrap().bytes = orig - 128 * 4;
                let res_err = format!(
                    "{:#}",
                    ragged_meta.validate_residency(&ragged_layout, writer_geometry()).unwrap_err()
                );
                assert!(res_err.contains(&buf_name) && res_err.contains("expected"), "{buf_name}: {res_err}");
            }
            ragged_layout.buffers.iter_mut().find(|b| b.name == buf_name).unwrap().bytes = orig;
        }

        // Empty-region stub validation for BOTH Q code (header=16) and non-Q fq4 (header=0):
        // 1) Slot 0 (FITQ_Q3K2P5): 1 up + 1 down expert, both with n_blocks=0 -> w13=16, w2=16,
        //    w13_srow=16+16=32, w2_srow=16+1*H*4 (FC2 row scales stay indexed by local*H).
        // 2) Slot 1 (fq4, header=0) with down_experts=0 -> w2=16, w2_srow=0+16=16.
        {
            let tiers = vec![FITQ_Q3K2P5, 4usize];
            let desc_stub = [-1i32, -1, 0, 512, 0, 512]; // e0 -> slot 0 local 0 (n=0), e1 -> slot 1 local 0 (n=2)
            let (stub_words, stub_regions) = build_test_ragged_map(&desc_stub, 2, 2, false, &[0, 2]);
            assert_eq!(stub_regions, vec![(0, 0), (2, 2)]);
            let q_hdr = fitq_srow_header_bytes(FITQ_Q3K2P5);
            let q_words = vec![0i32, 0, 0, fitq_fixed_factor(FITQ_Q3K2P5).unwrap() as i32];
            let fq4_block = 8 * (hidden / 16) * tile_bytes(4);
            let make_stub_layout = |projection_counts: Vec<[usize; 3]>, buffers: Vec<V41Exl3ResidentBuffer>| {
                V41Exl3Residency {
                    layer: V41Exl3Layer::Backbone(0),
                    world: 1,
                    rank: 0,
                    ep_groups: 1,
                    ep_rank: 0,
                    total_experts: 2,
                    codebook: Exl3Codebook::FitqF32,
                    ergo_unit_major: false,
                    ergo_spark_grouped: false,
                    fitq2_abi: Fitq2RoutedAbi::Slots,
                    partial_residency: false,
                    resident_bitset: None,
                    intermediate_start: 0,
                    experts: 2,
                    intermediate: 256,
                    tiers: tiers.clone(),
                    projection_counts,
                    unit_map: None,
                    buffers,
                    loads: vec![],
                }
            };
            let mut base_stub = make_stub_layout(
                vec![[0, 1, 1], [0, 1, 1]],
                vec![
                    V41Exl3ResidentBuffer { name: "tier0_w13".into(), bytes: 16, initial_words: vec![] },
                    V41Exl3ResidentBuffer { name: "tier0_w2".into(), bytes: 16, initial_words: vec![] },
                    V41Exl3ResidentBuffer { name: "tier0_w13_srow".into(), bytes: q_hdr + 16, initial_words: q_words.clone() },
                    // down_experts=1 even though w2_blocks=0 -> w2_srow MUST hold header + 1 * H * 4!
                    V41Exl3ResidentBuffer { name: "tier0_w2_srow".into(), bytes: q_hdr + hidden * 4, initial_words: q_words.clone() },
                    V41Exl3ResidentBuffer { name: "tier1_w13".into(), bytes: 2 * fq4_block, initial_words: vec![] },
                    V41Exl3ResidentBuffer { name: "tier1_w2".into(), bytes: 2 * fq4_block, initial_words: vec![] },
                    V41Exl3ResidentBuffer { name: "tier1_w13_srow".into(), bytes: 2 * 128 * 4, initial_words: vec![] },
                    V41Exl3ResidentBuffer { name: "tier1_w2_srow".into(), bytes: hidden * 4, initial_words: vec![] },
                    V41Exl3ResidentBuffer { name: "ragged_map".into(), bytes: stub_words.len() * 4, initial_words: stub_words },
                ],
            );
            validate_ragged_map(&base_stub, false, hidden, &desc_stub)?;
            // Empty stub mismatches fail closed (0, 8, 32 on w13/w2; header, header+8, header+32 on w13_srow;
            // and trying to shrink tier0_w2_srow to header+16 when down_experts=1 also fails closed!).
            for (buf_name, bad_sizes) in [
                ("tier0_w13", &[0usize, 8, 32][..]),
                ("tier0_w2", &[0, 8, 32][..]),
                ("tier0_w13_srow", &[q_hdr, q_hdr + 8, q_hdr + 32][..]),
                ("tier0_w2_srow", &[q_hdr + 16, q_hdr + hidden * 4 - 4][..]),
            ] {
                let orig = base_stub.buffers.iter().find(|b| b.name == buf_name).unwrap().bytes;
                for &bad_bytes in bad_sizes {
                    base_stub.buffers.iter_mut().find(|b| b.name == buf_name).unwrap().bytes = bad_bytes;
                    assert!(
                        validate_ragged_map(&base_stub, false, hidden, &desc_stub).is_err(),
                        "{buf_name} accepted bad bytes {bad_bytes}"
                    );
                }
                base_stub.buffers.iter_mut().find(|b| b.name == buf_name).unwrap().bytes = orig;
            }

            // Non-Q (header=0) slot with down_experts == 0: w2 == 16 and w2_srow == 16.
            let desc_no_down = [-1i32, -1, 0, 512, 0, 1]; // slot 1 (fq4) has up=1, down=0
            let (nd_words, nd_regions) = build_test_ragged_map(&desc_no_down, 2, 2, false, &[1, 2]);
            assert_eq!(nd_regions, vec![(1, 3), (2, 0)]);
            let q_block = 8 * (hidden / 16) * tile_bytes(FITQ_Q3K2P5);
            let mut no_down = make_stub_layout(
                vec![[0, 1, 2], [0, 1, 0]],
                vec![
                    V41Exl3ResidentBuffer { name: "tier0_w13".into(), bytes: q_block, initial_words: vec![] },
                    V41Exl3ResidentBuffer { name: "tier0_w2".into(), bytes: 3 * q_block, initial_words: vec![] },
                    V41Exl3ResidentBuffer { name: "tier0_w13_srow".into(), bytes: q_hdr + 128 * 4, initial_words: q_words.clone() },
                    V41Exl3ResidentBuffer { name: "tier0_w2_srow".into(), bytes: q_hdr + 2 * hidden * 4, initial_words: q_words },
                    V41Exl3ResidentBuffer { name: "tier1_w13".into(), bytes: 2 * fq4_block, initial_words: vec![] },
                    V41Exl3ResidentBuffer { name: "tier1_w2".into(), bytes: 16, initial_words: vec![] },
                    V41Exl3ResidentBuffer { name: "tier1_w13_srow".into(), bytes: 2 * 128 * 4, initial_words: vec![] },
                    V41Exl3ResidentBuffer { name: "tier1_w2_srow".into(), bytes: 16, initial_words: vec![] },
                    V41Exl3ResidentBuffer { name: "ragged_map".into(), bytes: nd_words.len() * 4, initial_words: nd_words },
                ],
            );
            validate_ragged_map(&no_down, false, hidden, &desc_no_down)?;
            for &bad_bytes in &[0usize, 8, 32] {
                no_down.buffers.iter_mut().find(|b| b.name == "tier1_w2_srow").unwrap().bytes = bad_bytes;
                assert!(validate_ragged_map(&no_down, false, hidden, &desc_no_down).is_err());
            }
        }

        let err_r_on_u = format!("{:#}", ragged_meta.validate_residency(&uniform_layout, writer_geometry()).unwrap_err());
        assert!(err_r_on_u.contains("cannot bind uniform layer") && err_r_on_u.contains("ragged_map"), "{err_r_on_u}");
        let err_u_on_r = format!("{:#}", uniform_meta.validate_residency(&ragged_layout, writer_geometry()).unwrap_err());
        assert!(err_u_on_r.contains("cannot bind ragged layer") && err_u_on_r.contains("ragged=true"), "{err_u_on_r}");

        // 2. layer_bindings: binds ragged_map_ptr for ragged exports and fails closed if missing or unexpected.
        const WORKSPACE: [&str; 13] = [
            "rotation_gate", "rotation_up", "fc1", "activated", "fc2", "packed_route_indices",
            "block_expert_ids", "packed_route_count", "fc1_scratch", "fc2_scratch", "workspace",
            "output", "trellis_lut_ptr",
        ];
        let workspace: BTreeMap<String, CuteafdDeviceBuffer> = WORKSPACE
            .iter()
            .enumerate()
            .map(|(i, &name)| (name.to_owned(), fake(0x2000_0000 + 0x1000 * i, 16)))
            .collect();
        let sentinel = fake(0x10_0000, 64);

        fn address_of(layout: &cuteafd_loader_placement::V41Exl3Residency, name: &str) -> Result<CuteafdDeviceBuffer> {
            let idx = layout
                .buffers
                .iter()
                .position(|b| b.name == name)
                .with_context(|| format!("missing buffer {name}"))?;
            Ok(fake(0x1000 * (idx + 1), layout.buffers[idx].bytes))
        }

        let (ptrs, vals) = ragged_meta.layer_bindings(
            Exl3Epilogue::Sum, false, &workspace, &ragged_layout, |name| address_of(&ragged_layout, name), Some(sentinel),
        )?;
        let expected_ragged_addr = address_of(&ragged_layout, "ragged_map")?.ptr as usize;
        assert_eq!(ptrs["ragged_map_ptr"].ptr as usize, expected_ragged_addr);
        let core = Table::build(&ragged_meta.objects[0], &ptrs, &vals)?;
        assert_eq!(core.pointers.len(), 45);
        assert_eq!(*core.pointers.last().unwrap() as usize, expected_ragged_addr);

        // Ragged A8 prefill binds both down_svh_ptr and ragged_map_ptr (47 pointers).
        let (ptrs_a8p, mut vals_a8p) = ragged_a8p.layer_bindings(
            Exl3Epilogue::Sum, true, &workspace, &ragged_layout, |name| address_of(&ragged_layout, name), Some(sentinel),
        )?;
        vals_a8p.insert("accum_shift".into(), 7);
        let core_a8p = Table::build(&ragged_a8p.objects[0], &ptrs_a8p, &vals_a8p)?;
        assert_eq!(core_a8p.pointers.len(), 47);
        assert_eq!(*core_a8p.pointers.last().unwrap() as usize, expected_ragged_addr);

        // Ragged export with missing ragged_map device buffer fails closed in layer_bindings.
        let missing_err = ragged_meta
            .layer_bindings(Exl3Epilogue::Sum, false, &workspace, &uniform_layout, |name| address_of(&uniform_layout, name), Some(sentinel))
            .unwrap_err()
            .to_string();
        assert!(missing_err.contains("ragged_map"), "{missing_err}");

        // Non-ragged export with residency carrying ragged_map fails closed in layer_bindings.
        let stray_err = uniform_meta
            .layer_bindings(Exl3Epilogue::Sum, false, &workspace, &ragged_layout, |name| address_of(&ragged_layout, name), Some(sentinel))
            .unwrap_err()
            .to_string();
        assert!(stray_err.contains("ragged_map"), "{stray_err}");

        // Non-ragged export over uniform residency keeps exact 44 pointers with no ragged_map_ptr.
        let (u_ptrs, u_vals) = uniform_meta.layer_bindings(
            Exl3Epilogue::Sum, false, &workspace, &uniform_layout, |name| address_of(&uniform_layout, name), Some(sentinel),
        )?;
        assert!(!u_ptrs.contains_key("ragged_map_ptr"));
        assert_eq!(Table::build(&uniform_meta.objects[0], &u_ptrs, &u_vals)?.pointers.len(), 44);

        // 3. Corrupted ragged_map cases all fail closed in validate_ragged_map.
        let check_bad_map = |edit: fn(&mut Vec<i32>), needle: &str| {
            let mut bad = super::super::fitq2::residency_for_fitq2_layer(
                V41Exl3Layer::Backbone(0),
                &plans["model.layers.0.mlp"],
            ).unwrap();
            let mut words = map_words.clone();
            edit(&mut words);
            compact_ragged_residency(&mut bad, hidden, words, &regions);
            let err = format!("{:#}", validate_ragged_map(&bad, true, hidden, &desc_words).unwrap_err());
            assert!(err.contains(needle), "{needle}: {err}");
        };
        check_bad_map(|w| { w.pop(); }, "expected 48 bytes / 12 words");
        check_bad_map(|w| { w[4] = -1; }, "negative ragged_map word");
        check_bad_map(|w| { w[0] = (w[0] & !0xfff) | 1; }, "gate block count");
        check_bad_map(|w| { w[4] = (w[4] & !0xfff) | 1; }, "block counts disagree");
        check_bad_map(|w| { w[4] += 1 << RAGGED_OFFSET_SHIFT; }, "ragged_map offset");
        check_bad_map(|w| {
            for r in [0, 4, 8] { w[r] = (w[r] & !0xfff) | 3; } // > max_blocks = 2
        }, "block counts disagree");

        // Ungated ragged_map: gate row must be all 0.
        let mut ungated_desc = desc_words.clone();
        ungated_desc[..4].fill(-1);
        let (ungated_words, ungated_regions) =
            build_test_ragged_map(&ungated_desc, 4, uniform_layout.tiers.len(), false, &[2, 1, 0, 2]);
        let mut ungated_layout = super::super::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(0),
            &plans["model.layers.0.mlp"],
        )?;
        ungated_layout.buffers.retain(|b| b.name != "gate_suh");
        ungated_layout.projection_counts.iter_mut().for_each(|c| c[0] = 0);
        compact_ragged_residency(&mut ungated_layout, hidden, ungated_words, &ungated_regions);
        validate_ragged_map(&ungated_layout, false, hidden, &ungated_desc)?;
        ungated_layout.buffers.last_mut().unwrap().initial_words[0] = 1;
        assert!(validate_ragged_map(&ungated_layout, false, hidden, &ungated_desc)
            .unwrap_err()
            .to_string()
            .contains("gate row must be 0"));
        Ok(())
    }

    /// End-to-end NemoChonk Flash ragged bind contract (`ungated`, `clamped_relu2`, `swiglu_limit = 16.0`,
    /// H=1536, E=512, topk=10, TP2 local intermediate=3584 / max_blocks=28) across manifest validation,
    /// `validate_ragged_map` + compact storage sizing, `effective_w2_bound_slots_ragged` + `accum_shift`,
    /// and `layer_bindings` / `Table::build` for both A8Decode (45 ptrs) and A8Prefill (47 ptrs).
    #[test]
    fn nemochonk_ragged_ungated_clamped_relu2_end_to_end_bind() -> Result<()> {
        use crate::shared::experts::rtx::exl3::fitq2::fixture::slot_export_manifest;
        use cuteafd_core::ExpertGeometry;
        use cuteafd_loader_io::formats::{
            exl3_storage::{
                fitq_fixed_factor, fitq_srow_header_bytes, tile_bytes, Exl3Codebook, FITQ_FQ1P25, FITQ_Q3K2P5,
            },
            fitq2::slots::{SlotClass, SlotKernel},
        };
        use cuteafd_loader_placement::{
            formats::fitq2::{ExpertTileOrder, Fitq2RoutedAbi},
            V41Exl3Layer, V41Exl3Residency, V41Exl3ResidentBuffer,
        };

        let geom = ExpertGeometry::NEMOCHONK_FLASH;
        let hidden = geom.hidden as usize; // 1536
        let width = 3584usize; // TP2: 7168 / 2 = 28 blocks of 128
        let experts = geom.experts as usize; // 512
        let tiers = vec![FITQ_FQ1P25, FITQ_Q3K2P5, 4usize]; // low-bit Q, half-step Q, and non-Q fq4

        // Build ungated descriptor (gate row all -1, distinct up/down slot assignments across 3 slots).
        let mut descriptor = vec![-1i32; 3 * experts];
        let mut counts = [[0usize; 3]; 3];
        let mut n_blocks = vec![0usize; experts];
        for e in 0..experts {
            let up_slot = e % 3;
            let down_slot = (e + 1) % 3;
            let up_local = counts[up_slot][1];
            let down_local = counts[down_slot][2];
            counts[up_slot][1] += 1;
            counts[down_slot][2] += 1;
            descriptor[experts + e] = ((up_slot << 9) | up_local) as i32;
            descriptor[2 * experts + e] = ((down_slot << 9) | down_local) as i32;
            // Include 0-block experts alongside ragged widths up to max_blocks=28.
            n_blocks[e] = if e % 32 == 0 { 0 } else { 1 + (e * 7) % 28 };
        }
        let (map_words, regions) = build_test_ragged_map(&descriptor, experts, tiers.len(), false, &n_blocks);

        let buf = |name: &str, bytes: usize, initial_words: Vec<i32>| V41Exl3ResidentBuffer {
            name: name.into(),
            bytes,
            initial_words,
        };
        let mut buffers = vec![
            buf("up_suh", experts * hidden * 2, vec![]),
            buf("down_svh", experts * hidden * 2, vec![]),
            buf("intermediate_rotations", experts * width * 2 * 2, vec![]),
            buf("descriptor_map", descriptor.len() * 4, descriptor.clone()),
            buf("global_to_combined", experts * 4, (0..experts as i32).collect()),
            buf("dummy_scales", 4, vec![0]),
            buf("unit_scales", experts * 4, vec![0x3f80_0000; experts]),
        ];
        for (slot, (&code, &(w13_b, w2_b))) in tiers.iter().zip(&regions).enumerate() {
            let block_bytes = 8 * (hidden / 16) * tile_bytes(code);
            let header = fitq_srow_header_bytes(code);
            let hdr_words = if header > 0 {
                vec![0i32, 0, 0, fitq_fixed_factor(code).unwrap() as i32]
            } else {
                vec![]
            };
            buffers.push(buf(
                &format!("tier{slot}_w13"),
                if w13_b == 0 { 16 } else { w13_b * block_bytes },
                vec![],
            ));
            buffers.push(buf(
                &format!("tier{slot}_w2"),
                if w2_b == 0 { 16 } else { w2_b * block_bytes },
                vec![],
            ));
            buffers.push(buf(
                &format!("tier{slot}_w13_srow"),
                header + if w13_b == 0 { 16 } else { w13_b * 128 * 4 },
                hdr_words.clone(),
            ));
            buffers.push(buf(
                &format!("tier{slot}_w2_srow"),
                header + if counts[slot][2] == 0 { 16 } else { counts[slot][2] * hidden * 4 },
                hdr_words,
            ));
        }
        buffers.push(buf("ragged_map", map_words.len() * 4, map_words.clone()));

        let mut residency = V41Exl3Residency {
            layer: V41Exl3Layer::Backbone(16),
            world: 2,
            rank: 0,
            ep_groups: 1,
            ep_rank: 0,
            total_experts: experts,
            codebook: Exl3Codebook::FitqF32,
            ergo_unit_major: false,
            ergo_spark_grouped: false,
            fitq2_abi: Fitq2RoutedAbi::Slots,
            partial_residency: false,
            resident_bitset: None,
            intermediate_start: 0,
            experts,
            intermediate: width,
            tiers: tiers.clone(),
            projection_counts: counts.to_vec(),
            unit_map: None,
            buffers,
            loads: vec![],
        };

        let make_nemochonk_ragged = |kernel: SlotKernel, compute: [u32; 2], out: &str, cap: u32| -> serde_json::Value {
            let mut doc = slot_export_manifest(geom, 2, 1, SlotClass::X, kernel, ExpertTileOrder::InputMajor, compute, out, cap);
            doc["ragged"] = true.into();
            doc["objects"][0]["pointer_slots"]
                .as_array_mut()
                .unwrap()
                .push("ragged_map_ptr".into());
            if kernel == SlotKernel::A16Decode {
                doc["tile"] = serde_json::json!([64, 128, 64, 128]);
            }
            doc
        };

        // 1. Validate NemoChonk ragged manifests (ungated, clamped_relu2, clamp=16.0) across all 4 kernels.
        let a8d_doc = make_nemochonk_ragged(SlotKernel::A8Decode, [12, 0], "fp32", 16);
        let a8p_rtx_doc = make_nemochonk_ragged(SlotKernel::A8Prefill, [12, 0], "fp32", 256);
        let a8p_spark_doc = make_nemochonk_ragged(SlotKernel::A8Prefill, [12, 1], "bf16", 256);
        let a16d_doc = make_nemochonk_ragged(SlotKernel::A16Decode, [12, 0], "fp32", 16);
        let a16p_doc = make_nemochonk_ragged(SlotKernel::A16Prefill, [12, 1], "bf16", 256);
        for doc in [&a8d_doc, &a8p_rtx_doc, &a8p_spark_doc, &a16d_doc, &a16p_doc] {
            assert_eq!(doc["activation"], "clamped_relu2");
            assert_eq!(doc["swiglu_limit"], 16.0);
            let meta: Manifest = serde_json::from_value(doc.clone())?;
            assert!(!meta.is_gated());
            assert!(meta.ragged);
            meta.validate_residency(&residency, geom)?;
        }

        // Verify FFI validate_manifest_ragged accepts NemoChonk ragged manifests and rejects uniform/ragged drift.
        let a8d_info = cuteafd_ffi::V41Exl3Info {
            version: cuteafd_ffi::SLOT_NATIVE_INFO_VERSION,
            output_element_bytes: 4,
            hidden,
            intermediate: width,
            experts,
            capacity: 16,
            topk: geom.topk as usize,
            tier_count: 0,
            bits: [0; 4],
            core_pointers: cuteafd_ffi::SLOT_CORE_POINTERS + cuteafd_ffi::SLOT_RAGGED_EXTRA_POINTERS,
            core_scalars: cuteafd_ffi::SLOT_CORE_SCALARS,
            sum_pointers: cuteafd_ffi::SLOT_SUM_POINTERS,
            sum_scalars: cuteafd_ffi::SLOT_SUM_SCALARS,
            slots: Some(cuteafd_ffi::V41Exl3SlotInfo {
                slot_count: cuteafd_loader_io::formats::fitq2::slots::SLOT_COUNT,
                class_id: SlotClass::X.id(),
                menu_mask: SlotKernel::A8Decode.menu_mask(SlotClass::X),
                tile_order: 0,
                abi_version: cuteafd_loader_io::formats::fitq2::slots::SLOT_ABI_VERSION,
            }),
            ragged: true,
        };
        assert!(a8d_info.validate_manifest_ragged(&a8d_doc)?);

        // 2. Fail-closed checks on NemoChonk form: wrong clamp, stray gate_suh, full-width storage, 1 block short.
        let mut bad_clamp = a8d_doc.clone();
        bad_clamp["swiglu_limit"] = 10.0.into();
        let bad_clamp_meta: Manifest = serde_json::from_value(bad_clamp)?;
        assert!(bad_clamp_meta.validate_residency(&residency, geom).is_err());

        let a8d_meta: Manifest = serde_json::from_value(a8d_doc)?;
        let a8p_meta: Manifest = serde_json::from_value(a8p_rtx_doc)?;

        let full_w13_bytes = counts[0][1] * (width / 128) * 8 * (hidden / 16) * tile_bytes(tiers[0]);
        let orig_w13 = {
            let b = residency.buffers.iter_mut().find(|b| b.name == "tier0_w13").unwrap();
            let orig = b.bytes;
            b.bytes = full_w13_bytes;
            orig
        };
        assert!(a8d_meta.validate_residency(&residency, geom).is_err());
        residency.buffers.iter_mut().find(|b| b.name == "tier0_w13").unwrap().bytes = orig_w13;

        let orig_srow = {
            let b = residency.buffers.iter_mut().find(|b| b.name == "tier2_w13_srow").unwrap();
            let orig = b.bytes;
            b.bytes -= 128 * 4;
            orig
        };
        assert!(a8d_meta.validate_residency(&residency, geom).is_err());
        residency.buffers.iter_mut().find(|b| b.name == "tier2_w13_srow").unwrap().bytes = orig_srow;

        residency.buffers.push(buf("gate_suh", experts * hidden * 2, vec![]));
        assert!(a8d_meta.validate_residency(&residency, geom).is_err());
        residency.buffers.retain(|b| b.name != "gate_suh");

        // 3. FITQ WS A8 ragged W2 bound & accum_shift certification: poison 0-block experts with NaN
        //    to verify they are excluded from B_eff while live experts certify a valid shift at I_max=3584.
        let parsed_blocks = super::super::fitq_ws_a8::expert_blocks_from_ragged_map(&map_words, experts)?;
        assert_eq!(parsed_blocks.len(), experts);
        assert!(parsed_blocks.iter().enumerate().all(|(e, &b)| b as usize == n_blocks[e]));

        let mut slot_srows: Vec<Vec<f32>> = (0..3).map(|s| vec![0.25f32; counts[s][2] * hidden]).collect();
        for e in 0..experts {
            let d = descriptor[2 * experts + e] as usize;
            let slot = d >> 9;
            let local = d & 0x1ff;
            if n_blocks[e] == 0 {
                slot_srows[slot][local * hidden..(local + 1) * hidden].fill(f32::NAN);
            }
        }
        let svh = vec![0x3c00u16; experts * hidden]; // +1.0 in F16
        let tables = super::super::fitq_ws_a8::ScaleTables {
            hidden,
            bits: [tiers[0], tiers[1], tiers[2], super::super::fitq_ws_a8::ABSENT_CODE],
            q_factors: [
                fitq_fixed_factor(tiers[0]).map(f32::from_bits),
                fitq_fixed_factor(tiers[1]).map(f32::from_bits),
                None,
                None,
            ],
            w2_srow: [&slot_srows[0], &slot_srows[1], &slot_srows[2], &[]],
            down_svh: &svh,
            descriptor: &descriptor,
            total_experts: experts,
            descriptor_bits: 9,
        };
        assert!(super::super::fitq_ws_a8::effective_w2_bound_slots(&tables).is_err());
        let b_eff = super::super::fitq_ws_a8::effective_w2_bound_slots_ragged(&tables, &parsed_blocks)?;
        assert!(b_eff.is_finite() && b_eff > 0.0, "b_eff={b_eff}");
        let shift = super::super::fitq_ws_a8::accum_shift(width, geom.topk as usize, b_eff)?;

        // 4. End-to-end layer_bindings + Table::build for A8Decode (45 ptrs) and A8Prefill (47 ptrs).
        const WORKSPACE: [&str; 13] = [
            "rotation_gate", "rotation_up", "fc1", "activated", "fc2", "packed_route_indices",
            "block_expert_ids", "packed_route_count", "fc1_scratch", "fc2_scratch", "workspace",
            "output", "trellis_lut_ptr",
        ];
        let workspace: BTreeMap<String, CuteafdDeviceBuffer> = WORKSPACE
            .iter()
            .enumerate()
            .map(|(i, &name)| (name.to_owned(), fake(0x3000_0000 + 0x1000 * i, 16)))
            .collect();
        let sentinel = fake(0x10_0000, 64);
        let address = |name: &str| -> Result<CuteafdDeviceBuffer> {
            let idx = residency
                .buffers
                .iter()
                .position(|b| b.name == name)
                .with_context(|| format!("missing buffer {name}"))?;
            Ok(fake(0x1000 * (idx + 1), residency.buffers[idx].bytes))
        };
        let expected_ragged_addr = address("ragged_map")?.ptr as usize;
        let expected_up_suh_addr = address("up_suh")?.ptr as usize;

        let (ptrs_a8d, vals_a8d) = a8d_meta.layer_bindings(
            Exl3Epilogue::Sum, false, &workspace, &residency, &address, Some(sentinel),
        )?;
        assert_eq!(ptrs_a8d["ragged_map_ptr"].ptr as usize, expected_ragged_addr);
        assert_eq!(ptrs_a8d["gate_suh_ptr"].ptr as usize, expected_up_suh_addr);
        assert_eq!(ptrs_a8d["up_suh_ptr"].ptr as usize, expected_up_suh_addr);
        let core_a8d = Table::build(&a8d_meta.objects[0], &ptrs_a8d, &vals_a8d)?;
        assert_eq!(core_a8d.pointers.len(), 45);
        assert_eq!(*core_a8d.pointers.last().unwrap() as usize, expected_ragged_addr);

        let (ptrs_a8p, mut vals_a8p) = a8p_meta.layer_bindings(
            Exl3Epilogue::Sum, true, &workspace, &residency, &address, Some(sentinel),
        )?;
        vals_a8p.insert("accum_shift".into(), shift);
        let core_a8p = Table::build(&a8p_meta.objects[0], &ptrs_a8p, &vals_a8p)?;
        let sum_a8p = Table::build(&a8p_meta.objects[1], &ptrs_a8p, &vals_a8p)?;
        assert_eq!(core_a8p.pointers.len(), 47);
        assert_eq!(*core_a8p.pointers.last().unwrap() as usize, expected_ragged_addr);
        assert_eq!(sum_a8p.scalars.len(), 4);
        assert_eq!(*sum_a8p.scalars.last().unwrap(), shift);
        Ok(())
    }
}
