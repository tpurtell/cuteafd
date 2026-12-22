//! Coordinator programs: the exported b12x programs behind the generic
//! launcher in `native/shared/src/dsv4_programs.cc`. DeepSeek V4 (`dsv4f_*`,
//! `dsv4p_*`, `CUTEAFD_ENABLE_DSV4_AOT`) and GLM 5.x (`glm_*`,
//! `CUTEAFD_ENABLE_GLM_AOT`) share the table and its manifest.
//!
//! Callers name each program and pass its pointers in the documented order;
//! [`Programs::with_manifest`] checks that order against the exporter's
//! `dsv4_programs.json` so a stale image cannot silently shift arguments.
use crate::{CuteafdDeviceBuffer, NativeLibrary};
use anyhow::{bail, ensure, Context, Result};
use libloading::Library;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// ABI records consumed by native/shared/cuda/fp8_load_quant.h. Admission and
/// execution use these same layouts when sizing retained pinned job tables.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Fp8LoadSegment { pub offset: u64, pub ptr: *const u8, pub bytes: u64 }

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Fp8LoadJob {
    pub segments: *const Fp8LoadSegment,
    pub count: i32,
    pub rows: i32,
    pub cols: i32,
    pub layout: i32,
    pub rule: i32,
    pub pad: i32,
    pub col0: i64,
    pub pitch: i64,
    pub q: *mut u8,
    pub q_stride: i64,
    pub scales: *mut f32,
    pub scale_stride: i64,
}

#[derive(Debug, thiserror::Error)]
pub enum Fp8LoadTableError {
    #[error("FP8 load table requires nonzero rows and whole scale units")]
    InvalidRows,
    #[error("FP8 load table byte extent overflow")]
    Overflow,
}

/// One segment and job per scale unit, with the executor's pinned minimum.
/// Block quantization uses 128 rows per unit; row/channel layouts use one.
pub fn fp8_load_table_bytes(rows: usize, unit_rows: usize) -> std::result::Result<usize, Fp8LoadTableError> {
    if rows == 0 || !matches!(unit_rows, 1 | 128) || rows % unit_rows != 0 {
        return Err(Fp8LoadTableError::InvalidRows);
    }
    let bytes = std::mem::size_of::<Fp8LoadSegment>().checked_add(std::mem::size_of::<Fp8LoadJob>())
        .and_then(|stride| stride.checked_mul(rows / unit_rows)).ok_or(Fp8LoadTableError::Overflow)?;
    Ok(bytes.max(1 << 20))
}

#[cfg(test)]
mod fp8_load_table_tests {
    use super::*;
    #[test]
    fn extent_uses_native_abi_and_checked_scale_units() {
        assert_eq!(std::mem::size_of::<Fp8LoadSegment>(), 24);
        assert_eq!(std::mem::size_of::<Fp8LoadJob>(), 80);
        assert_eq!(fp8_load_table_bytes(128, 128).unwrap(), 1 << 20);
        assert_eq!(fp8_load_table_bytes(32768, 1).unwrap(), 32768 * 104);
        assert_eq!(fp8_load_table_bytes(128 * 32768, 128).unwrap(), 32768 * 104);
        for (rows, units) in [(0, 1), (127, 128), (128, 0), (128, 2), (usize::MAX, 1)] {
            assert!(fp8_load_table_bytes(rows, units).is_err());
        }
    }
}

/// Extents compiled into the coordinator programs. They describe one
/// sequence's index, not the shared token pool or its physical GPU replicas.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProgramCapacities {
    pub decode_rows: Option<usize>,
    pub prefill_rows: Option<usize>,
    pub max_context: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProgramCapacityError {
    Invalid { field: &'static str },
    MissingContext { family: &'static str },
    ContextExceeded { family: &'static str, requested: usize, compiled: usize },
}

impl fmt::Display for ProgramCapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { field } => write!(f, "program manifest capacities.{field} must be a positive integer that fits usize"),
            Self::MissingContext { family } => write!(f, "{family}: program manifest lacks capacities.max_context; export matching coordinator programs with an explicit --max-context before loading weights"),
            Self::ContextExceeded { family, requested, compiled } => write!(f, "{family}: requested context {requested} exceeds compiled index extent {compiled}; export matching coordinator programs with CUTEAFD_DSV4_MAX_CONTEXT={requested} (--max-context {requested}), or lower --max-context-tokens to {compiled}"),
        }
    }
}

impl std::error::Error for ProgramCapacityError {}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("missing compressed Spark reply export {export}; release builds include this export (development builds provide BF16 replies only)")]
pub struct MissingReplyExport {
    pub export: String,
}

/// Validate an explicitly requested codec before loading weights or allocating workspaces.
pub fn require_reply_export(name: &str, present: bool) -> std::result::Result<(), MissingReplyExport> {
    if present { Ok(()) } else { Err(MissingReplyExport { export: name.to_owned() }) }
}

pub fn admit_reply_export(formats: cuteafd_core::spark_reply::SparkReplyFormats,
    format: cuteafd_core::SparkReplyFormat, name: &str, present: bool)
    -> std::result::Result<(), MissingReplyExport> {
    if formats.prefill == Some(format) || formats.decode == Some(format) {
        require_reply_export(name, present)?;
    }
    Ok(())
}

impl ProgramCapacities {
    fn from_manifest(manifest: &serde_json::Value) -> std::result::Result<Self, ProgramCapacityError> {
        let capacities = &manifest["capacities"];
        let field = |name: &'static str| match capacities.get(name) {
            None => Ok(None),
            Some(value) => value.as_u64().and_then(|v| usize::try_from(v).ok()).filter(|&v| v > 0)
                .map(Some).ok_or(ProgramCapacityError::Invalid { field: name }),
        };
        Ok(Self { decode_rows: field("decode_rows")?, prefill_rows: field("prefill_rows")?,
            max_context: field("max_context")? })
    }

    /// Indexed families must not send a wider page table than the compiled
    /// top-k route or its scratch can hold. Check before engine allocations.
    pub fn require_context(self, family: &'static str, requested: usize)
        -> std::result::Result<(), ProgramCapacityError> {
        let compiled = self.max_context.ok_or(ProgramCapacityError::MissingContext { family })?;
        if requested > compiled {
            return Err(ProgramCapacityError::ContextExceeded { family, requested, compiled });
        }
        if requested == 0 {
            return Err(ProgramCapacityError::Invalid { field: "requested max_context" });
        }
        Ok(())
    }
}

/// Maximum buffer size (including NUL terminator) for `cuteafd_dsv4_program_info_t::name`.
pub const PROGRAM_NAME_MAX: usize = 128;

#[repr(C)]
struct ProgramInfo {
    name: [u8; PROGRAM_NAME_MAX],
    pointers: u32,
    scalars: u32,
    scalar_kinds: [u8; 16],
}

impl Default for ProgramInfo {
    fn default() -> Self {
        Self { name: [0; PROGRAM_NAME_MAX], pointers: 0, scalars: 0, scalar_kinds: [0; 16] }
    }
}

type CountFn = unsafe extern "C" fn() -> u32;
type InfoFn = unsafe extern "C" fn(u32, *mut ProgramInfo) -> i32;
type LoadFn = unsafe extern "C" fn(u32) -> i32;
type LaunchFn = unsafe extern "C" fn(u32, *const *mut c_void, *const u64, *mut c_void) -> i32;

#[derive(Clone, Copy)]
struct ProgramDispatch {
    count: CountFn,
    info: InfoFn,
    load: LoadFn,
    launch: LaunchFn,
}

/// One retained DSO handle owning a slice of the coordinator/Spark program table.
///
/// Standalone `libcuteafd_kernels.so` handles are opened with `RTLD_NOW | RTLD_LOCAL`
/// and pinned on [`NativeLibrary`] as well as on every [`Programs`], [`Program`], and
/// [`BoundProgram`] so loaded CUDA libraries and captured graphs never outlive a `dlclose`.
pub(crate) struct ProgramLibrary {
    _lib: Arc<Library>,
    path: PathBuf,
    canonical_path: PathBuf,
    dispatch: ProgramDispatch,
}

impl ProgramLibrary {
    /// Opens a standalone kernel DSO via `dlopen(..., RTLD_NOW | RTLD_LOCAL)`,
    /// resolves its explicit `cuteafd_kernels_program_*` entry points, and verifies
    /// it does not duplicate `memory_failure.h` callback ownership.
    pub(crate) unsafe fn open_local(path: &Path, canonical_path: PathBuf) -> Result<Self> {
        use libloading::os::unix::Library as UnixLibrary;
        // SAFETY: caller supplies a trusted kernel DSO path; RTLD_NOW resolves all
        // CUDA/CuTe dependencies before graph capture and RTLD_LOCAL isolates stubs.
        let unix_lib = unsafe { UnixLibrary::open(Some(path), libc::RTLD_NOW | libc::RTLD_LOCAL) }
            .with_context(|| format!("dlopen(RTLD_NOW | RTLD_LOCAL) kernel library {}", path.display()))?;
        let lib = Arc::new(Library::from(unix_lib));
        // Enforce single memory_failure.h callback ownership inside libcuteafd_native.so.
        for forbidden in [
            b"cuteafd_set_memory_failure_callback\0".as_slice(),
            b"cuteafd_memory_failure\0".as_slice(),
            b"cuteafd_set_memory_event_callback_v4\0".as_slice(),
            b"cuteafd_last_allocation_tag\0".as_slice(),
        ] {
            // SAFETY: probing symbol absence on the locally opened kernel DSO handle.
            if unsafe { lib.get::<*const c_void>(forbidden) }.is_ok() {
                let name = std::str::from_utf8(&forbidden[..forbidden.len() - 1]).unwrap_or("memory_failure");
                bail!(
                    "kernel library {} exports {name}; memory_failure callback ownership must stay solely in libcuteafd_native.so",
                    path.display()
                );
            }
        }
        // SAFETY: resolving the four explicit `cuteafd_kernels_program_*` entry points
        // exported by `libcuteafd_kernels.so`; `lib` is retained inside `Self`.
        let count = *unsafe { lib.get::<CountFn>(b"cuteafd_kernels_program_count\0") }
            .with_context(|| format!("kernel library {} lacks cuteafd_kernels_program_count", path.display()))?;
        let info = *unsafe { lib.get::<InfoFn>(b"cuteafd_kernels_program_info\0") }
            .with_context(|| format!("kernel library {} lacks cuteafd_kernels_program_info", path.display()))?;
        let load = *unsafe { lib.get::<LoadFn>(b"cuteafd_kernels_program_load\0") }
            .with_context(|| format!("kernel library {} lacks cuteafd_kernels_program_load", path.display()))?;
        let launch = *unsafe { lib.get::<LaunchFn>(b"cuteafd_kernels_program_launch\0") }
            .with_context(|| format!("kernel library {} lacks cuteafd_kernels_program_launch", path.display()))?;
        Ok(Self {
            _lib: lib,
            path: path.to_path_buf(),
            canonical_path,
            dispatch: ProgramDispatch { count, info, load, launch },
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn canonical_path(&self) -> &Path {
        &self.canonical_path
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn raw_library(&self) -> &Library {
        &self._lib
    }
}

#[derive(Clone)]
struct ProgramEntry {
    owner: Arc<ProgramLibrary>,
    index: u32,
    spec: ProgramSpec,
}

/// One scalar launch argument.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    I32(i32),
    I64(i64),
    F32(f32),
}

impl Scalar {
    fn kind(self) -> u8 {
        match self {
            Self::I32(_) => b'i',
            Self::I64(_) => b'l',
            Self::F32(_) => b'f',
        }
    }
    fn slot(self) -> u64 {
        match self {
            Self::I32(v) => v as i64 as u64,
            Self::I64(v) => v as u64,
            Self::F32(v) => u64::from(v.to_bits()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProgramSpec {
    /// The native export this spec describes, always: the one its index loads and launches.
    /// [`Programs`] looks programs up by their normal name, its own key. The two differ after
    /// [`Programs::with_mla_record`] or [`Programs::with_sparse_mla_precision`] selects another export.
    pub name: String,
    pub pointers: Vec<String>,
    pub scalar_kinds: Vec<u8>,
    /// Scratch pointer name -> bytes at the program's capacity (manifest only).
    pub scratch: HashMap<String, u64>,
    pub capacity_rows: u32,
    pub geometry: serde_json::Value,
}

/// The exact-row form of a zero-waste `*_live` twin entry: the name without
/// `_live`, the trailing `live_rows_ptr` dropped and `live_rows` removed from the
/// geometry. `None` for an exact-row entry.
fn live_twin_exact_form(spec: &ProgramSpec, entry: &serde_json::Value)
    -> Result<Option<(ProgramSpec, serde_json::Value)>> {
    if entry["geometry"].get("live_rows").is_none_or(|live| live == false) {
        ensure!(!spec.name.ends_with("_live"), "{}: a _live program must declare live_rows: true", spec.name);
        return Ok(None);
    }
    let base = spec.name.strip_suffix("_live")
        .with_context(|| format!("{}: a live_rows program must be named *_live", spec.name))?;
    ensure!(entry["geometry"]["live_rows"] == true
        && spec.pointers.last().map(String::as_str) == Some(crate::LIVE_ROWS_POINTER)
        && entry["pointers"].as_array().and_then(|p| p.last()).is_some_and(|p| p["name"] == crate::LIVE_ROWS_POINTER),
        "{}: a live twin keeps its exact operands plus a trailing {}", spec.name, crate::LIVE_ROWS_POINTER);
    let mut exact_spec = spec.clone();
    exact_spec.name = base.to_owned();
    exact_spec.pointers.pop();
    let mut exact_entry = entry.clone();
    exact_entry["name"] = serde_json::Value::String(base.to_owned());
    exact_entry["pointers"].as_array_mut().context("live twin pointers")?.pop();
    for geometry in [&mut exact_spec.geometry, &mut exact_entry["geometry"]] {
        if let Some(object) = geometry.as_object_mut() { object.remove("live_rows"); }
    }
    Ok(Some((exact_spec, exact_entry)))
}

/// Validate both sources of the shared GQA row-page seal ABI for Qwen and Ergo.
pub(crate) fn validate_gqa_split_seal_entry(
    name: &str,
    entry: &serde_json::Value,
    kv_heads: usize,
    head_dim: usize,
    bms: cuteafd_core::GqaBmsKvLayout,
    is_staging: bool,
) -> Result<()> {
    use cuteafd_core::{BmsPageLayout, KV_BMS_BLOCK_ROWS, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS};
    let from_rows = !is_staging;
    ensure!(
        cuteafd_core::bms_seal_entry_matches(from_rows, entry),
        "{name}: BMS seal pointers, scalars or mode differ from shared GQA seal ABI"
    );
    let (pointers, scalars, mode) = cuteafd_core::bms_seal_abi(from_rows);
    let page_layout = BmsPageLayout::gqa_rows(bms, kv_heads, head_dim, head_dim, KV_BMS_SEAL_ROWS);
    let channels = bms.channels(kv_heads, head_dim, head_dim);
    let staging_row_bytes = channels * 2;
    let page = format!("[pages,{}]", page_layout.stride());
    let source_shape = if is_staging {
        format!("[staging_slots,{KV_BMS_SEAL_ROWS},{channels}]")
    } else {
        format!("[rows,{channels}]")
    };
    let geometry = &entry["geometry"];
    ensure!(
        geometry["kv_heads"] == kv_heads
            && geometry["k_dim"] == head_dim
            && geometry["v_dim"] == head_dim
            && geometry["kv_format"] == bms.label()
            && geometry["kv_cache"] == bms.label()
            && geometry["bms_version"] == KV_BMS_PAGE_VERSION
            && geometry["kv_bms_page_version"] == KV_BMS_PAGE_VERSION
            && geometry["page_rows"] == KV_BMS_SEAL_ROWS
            && geometry["block_rows"] == KV_BMS_BLOCK_ROWS
            && geometry["record_bytes"] == page_layout.record
            && geometry["header_bytes"] == page_layout.header
            && geometry["page_stride_bytes"] == page_layout.stride()
            && geometry["staging_channels"] == channels
            && geometry["staging_row_bytes"] == staging_row_bytes
            && geometry["mode"] == mode,
        "{name}: BMS seal geometry differs"
    );
    let operands: &[(&str, &str, &str, &str)] = &[
        (pointers[0], "bfloat16", &source_shape, "in"),
        (pointers[1], "uint8", &page, "inout"),
        (pointers[2], "int32", "[count]", "in"),
        (pointers[3], "int32", "[count]", "in"),
    ];
    validate_typed_record_operands(name, entry, operands, scalars)
}

pub(crate) fn validate_integer_record_operands(name: &str, entry: &serde_json::Value,
    pointers: &[(&str, &str, &str, &str)], scalars: &[&str]) -> Result<()> {
    let typed: Vec<(&str, &str)> = scalars.iter().map(|&s| (s, "int32")).collect();
    validate_typed_record_operands(name, entry, pointers, &typed)
}

pub(crate) fn validate_typed_record_operands(name: &str, entry: &serde_json::Value,
    pointers: &[(&str, &str, &str, &str)], scalars: &[(&str, &str)]) -> Result<()> {
    ensure!(entry["pointers"].as_array().is_some_and(|values| values.len() == pointers.len()
        && values.iter().zip(pointers).all(|(p, &(name, dtype, shape, role))|
            p["name"] == name && p["dtype"] == dtype && p["shape"] == shape && p["role"] == role)),
        "{name}: integer KV pointer order, dtype, shape or role differs from its native record");
    ensure!(entry["scalars"].as_array().is_some_and(|values| values.len() == scalars.len()
        && values.iter().zip(scalars).all(|(s, &(name, kind))| s["name"] == name && s["type"] == kind)),
        "{name}: integer KV scalar ABI differs");
    Ok(())
}

pub struct Programs<'a> {
    library: &'a NativeLibrary,
    /// Retained DSO owners contributing to this program table (in load order).
    _owners: Vec<Arc<ProgramLibrary>>,
    programs: HashMap<String, ProgramEntry>,
    /// Number of unique entries in the original native table.
    native_entries: u32,
    card_specs: HashMap<String, [ProgramSpec; 2]>,
    // An unused candidate may coexist with the shipping records. Surface a
    // malformed candidate only when its spec is selected for binding/loading.
    record_abi_errors: HashMap<String, String>,
    pmul1x: Option<std::result::Result<super::pmul1x::RolePrograms, String>>,
    capacities: ProgramCapacities,
    families: serde_json::Value,
    /// Set by a launch's one [`Programs::with_mla_record`], FP8 included, in the family core tracks.
    mla_record: Option<cuteafd_core::MlaKvLayout>,
    /// Set by [`Programs::with_sparse_mla_precision`], which must come after the record.
    precision_selected: bool,
    /// No manifest has been attached and nothing has been selected. It is the only state
    /// [`Programs::for_launch`] accepts, since attaching a manifest already chooses cards. It does not
    /// prove that no kernel was loaded: [`Programs::load_all`], [`Programs::load_matching`] and
    /// resolving a program take `&self` and leave it unchanged.
    fresh: bool,
    /// A manifest was attached successfully. A record other than FP8 needs one.
    attached: bool,
    /// Every step of [`Programs::for_launch`] succeeded, so no later call may change these programs.
    launched: bool,
}

impl NativeLibrary {
    /// The coordinator/Spark programs from the standalone baseline kernel DSO
    /// (`libcuteafd_kernels.so`), resolved once at [`NativeLibrary::load`] via
    /// `CUTEAFD_KERNELS_LIB` or beside `libcuteafd_native.so` (sharing one copy
    /// across `x86-64-v2` and `x86-64-v4`).
    pub fn programs(&self) -> Result<Programs<'_>> {
        let resolved = self
            .kernels_resolution
            .as_ref()
            .map_err(|msg| anyhow::anyhow!("{msg}"))?;
        let owner = match resolved {
            crate::host_isa::KernelsLibraryPath::Explicit(path)
            | crate::host_isa::KernelsLibraryPath::Discovered(path) => {
                self.open_and_pin_kernel_library(path)?
            }
            crate::host_isa::KernelsLibraryPath::Absent { searched } => {
                let searched_display = searched
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                bail!(
                    "missing kernel library {} (searched: {searched_display}; set {} or build with coordinator/Spark programs)",
                    crate::host_isa::KERNELS_LIB_NAME,
                    crate::host_isa::KERNELS_LIB_ENV,
                );
            }
        };
        self.build_programs(vec![owner])
    }

    /// Loads and merges one or more standalone kernel DSOs via `RTLD_NOW | RTLD_LOCAL`,
    /// pinning every handle on `self` and rejecting duplicate program names across the union.
    #[cfg(test)]
    pub(crate) fn programs_from_paths(&self, paths: &[&Path]) -> Result<Programs<'_>> {
        ensure!(!paths.is_empty(), "programs_from_paths requires at least one kernel library path");
        let mut owners = Vec::with_capacity(paths.len());
        for &path in paths {
            ensure!(path.is_file(), "missing kernel library {}", path.display());
            owners.push(self.open_and_pin_kernel_library(path)?);
        }
        self.build_programs(owners)
    }

    fn build_programs(&self, owners: Vec<Arc<ProgramLibrary>>) -> Result<Programs<'_>> {
        let mut programs: HashMap<String, ProgramEntry> = HashMap::new();
        let mut native_entries: u32 = 0;
        for owner in &owners {
            // SAFETY: `owner` pins the DSO; count/info only read its static program table.
            let count = unsafe { (owner.dispatch.count)() };
            native_entries = native_entries
                .checked_add(count)
                .context("combined kernel program table count overflow")?;
            for index in 0..count {
                let mut raw = ProgramInfo::default();
                let status = unsafe { (owner.dispatch.info)(index, &mut raw) };
                if status != 0 {
                    return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!(
                        "DeepSeek V4 program {index} in {} info failed with {status}",
                        owner.path().display()
                    )));
                }
                ensure!(raw.name.contains(&0), "DeepSeek V4 program {index} name is not NUL-terminated within {PROGRAM_NAME_MAX} bytes");
                let name = c_string(&raw.name);
                ensure!(!name.is_empty(), "DeepSeek V4 program {index} has an empty name");
                if let Some(existing) = programs.get(&name) {
                    if existing.owner.canonical_path() == owner.canonical_path() {
                        bail!(
                            "kernel library {} lists repeated program {name}",
                            owner.path().display(),
                        );
                    }
                    bail!(
                        "repeated program {name} exported by multiple kernel libraries: {} and {}",
                        existing.owner.path().display(),
                        owner.path().display(),
                    );
                }
                let kinds = c_string(&raw.scalar_kinds).into_bytes();
                ensure!(kinds.len() == raw.scalars as usize, "program {name} scalar table is inconsistent");
                let spec = ProgramSpec {
                    name: name.clone(),
                    // Positional until a manifest names them.
                    pointers: (0..raw.pointers).map(|i| format!("#{i}")).collect(),
                    scalar_kinds: kinds,
                    scratch: HashMap::new(),
                    capacity_rows: 0,
                    geometry: serde_json::Value::Null,
                };
                programs.insert(name, ProgramEntry { owner: Arc::clone(owner), index, spec });
            }
        }
        Ok(Programs { library: self, _owners: owners, programs, native_entries, card_specs: HashMap::new(), record_abi_errors: HashMap::new(), pmul1x: None,
            capacities: ProgramCapacities::default(), families: serde_json::Value::Null,
            mla_record: None, precision_selected: false, fresh: true, attached: false, launched: false })
    }
}

fn validate_pmul1x_selection(role: super::pmul1x::Role, selected: &HashSet<&str>) -> Result<()> {
    use super::pmul1x::{PREFIX, Schedule};
    let includes = |schedule: Schedule| schedule.names(role).iter().all(|name| selected.contains(name.as_str()));
    let count = selected.iter().filter(|name| name.starts_with(PREFIX)).count();
    ensure!(includes(Schedule::Decode) && includes(Schedule::Prefill)
        && (count == 4 || (count == 6 && includes(Schedule::Segments))),
        "PMUL1x selection requires the role's decode and prefill pairs and an optional complete segments pair");
    Ok(())
}

impl<'a> Programs<'a> {
    /// Attaches pointer names, scratch sizes and capacities from the
    /// exporter manifest, rejecting any disagreement with the native table.
    /// Images built before the rename ship the manifest as DSV4_PROGRAMS.json;
    /// a missing PROGRAMS.json falls back to that name beside it.
    ///
    /// Only a set with no manifest attached and nothing selected can attach one; any other is
    /// refused before the file is read. Attaching again would keep a selected export's native
    /// index but replace its metadata.
    pub fn with_manifest(self, path: &Path) -> Result<Self> {
        self.with_manifest_resolving(path, None)
    }

    /// [`Self::with_manifest`] for a raw manifest the caller has already read and checked. This
    /// reads no file, so the attached contents are the checked ones.
    pub fn with_manifest_value(self, manifest: serde_json::Value) -> Result<Self> {
        self.attach(manifest, None)
    }

    /// [`Self::with_manifest_for_sms`] for a raw manifest the caller has already read and checked.
    pub fn with_manifest_value_for_sms(self, manifest: serde_json::Value, sms: usize) -> Result<Self> {
        self.attach(manifest, Some(sms))
    }

    /// Attach only an already header-admitted, exact active program inventory.
    /// The union manifest must still describe the linked native table's complete
    /// name set; unrelated metadata is not selected or interpreted. Retaining
    /// native indices but dropping every inactive lookup also prevents a late
    /// lazy module load from escaping the pre-weight residency measurement.
    pub fn with_selected_manifest_value(mut self, mut manifest: serde_json::Value,
        selected: &[String]) -> Result<Self> {
        self.can_attach()?;
        ensure!(self.programs.len() == self.native_entries as usize,
            "the native table lists {} programs under only {} names", self.native_entries, self.programs.len());
        let keep: HashSet<&str> = selected.iter().map(String::as_str).collect();
        if keep.iter().any(|name| name.starts_with(super::pmul1x::PREFIX)) {
            // The transport seal covers every native object in the role, including
            // schedules this lane will never load. Qualify it before pruning either table.
            let role = self.qualify_pmul1x(&manifest)?;
            validate_pmul1x_selection(role.role(), &keep)?;
            self.pmul1x = Some(Ok(role));
        }
        let entries = manifest["programs"].as_array_mut().context("manifest has no programs")?;
        ensure!(entries.len() == self.programs.len(), "manifest lists {} programs, the library {}",
            entries.len(), self.programs.len());
        let mut seen = HashSet::with_capacity(entries.len());
        for entry in entries.iter() {
            let name = entry["name"].as_str().context("program without a name")?;
            ensure!(seen.insert(name), "manifest lists repeated program {name}");
            ensure!(self.programs.contains_key(name), "manifest program {name} is not in the library");
        }
        ensure!(!keep.is_empty() && keep.len() == selected.len(), "empty or duplicate active program set");
        ensure!(keep.iter().all(|name| seen.contains(name)), "active program missing from manifest/native table");
        for entry in entries.iter().filter(|entry| keep.contains(entry["name"].as_str().unwrap())) {
            let name = entry["name"].as_str().unwrap();
            let kinds = entry["scalars"].as_array().context("selected program scalars")?
                .iter().map(|scalar| match scalar["type"].as_str() {
                    Some("int32") => Ok(b'i'), Some("int64") => Ok(b'l'), Some("float32") => Ok(b'f'),
                    _ => anyhow::bail!("{name}: unsupported selected scalar kind"),
                }).collect::<Result<Vec<_>>>()?;
            ensure!(kinds == self.programs[name].spec.scalar_kinds,
                "{name}: selected manifest and library disagree on scalars");
        }
        entries.retain(|entry| keep.contains(entry["name"].as_str().unwrap()));
        self.programs.retain(|name, _| keep.contains(name.as_str()));
        self.attach(manifest, None)
    }

    /// [`Self::with_manifest`] resolving card plans for an explicit runtime SM count
    /// instead of the current device's: build-time checks run in CPU-only containers
    /// with no GPU, and validate every card plan rather than the installed card's.
    pub fn with_manifest_for_sms(self, path: &Path, sms: usize) -> Result<Self> {
        self.with_manifest_resolving(path, Some(sms))
    }

    /// Card plans resolve for `sms`, or for the current device's SM count (queried only
    /// when the manifest carries card plans).
    fn with_manifest_resolving(self, path: &Path, sms: Option<usize>) -> Result<Self> {
        self.can_attach()?;
        let fallback = path.with_file_name("DSV4_PROGRAMS.json");
        let path = if !path.exists() && path.file_name() == Some("PROGRAMS.json".as_ref()) && fallback.exists() {
            fallback.as_path()
        } else {
            path
        };
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        self.attach(serde_json::from_str(&text)?, sms)
    }

    /// Attaching needs a fresh set. This reads no file and changes nothing.
    fn can_attach(&self) -> Result<()> {
        ensure!(self.fresh, cuteafd_core::coordinator_programs::launch::LaunchProgramsError::AttachNotFresh);
        Ok(())
    }

    /// Precision and the attention plan can't change once [`Self::for_launch`] has succeeded.
    fn can_change(&self) -> Result<()> {
        ensure!(!self.launched, cuteafd_core::coordinator_programs::launch::LaunchProgramsError::Launched);
        Ok(())
    }

    /// Attaches a raw `manifest`, resolving its card plans as [`Self::with_manifest_resolving`] does.
    fn attach(mut self, mut manifest: serde_json::Value, sms: Option<usize>) -> Result<Self> {
        self.can_attach()?;
        self.fresh = false;
        if self.pmul1x.is_none() && self.programs.keys().any(|name| name.starts_with(super::pmul1x::PREFIX)) {
            self.pmul1x = Some(self.qualify_pmul1x(&manifest).map_err(|e| format!("{e:#}")));
        }
        if manifest["programs"].as_array().is_some_and(|programs| programs.iter().any(|p| p.get("card_plans").is_some())) {
            let sms = match sms { Some(sms) => sms, None => self.library.sm_count()? };
            cuteafd_core::coordinator_programs::select_card_plans(&mut manifest,
                sms.try_into().context("runtime SM count exceeds u32")?)?;
        }
        self.capacities = ProgramCapacities::from_manifest(&manifest)?;
        self.families = manifest.get("families").cloned().unwrap_or_default();
        let entries = manifest["programs"].as_array().context("manifest has no programs")?;
        self.record_abi_errors.clear();
        ensure!(entries.len() == self.programs.len(), "manifest lists {} programs, the library {}",
            entries.len(), self.programs.len());
        let mut seen = HashSet::with_capacity(entries.len());
        for entry in entries {
            let name = entry["name"].as_str().context("program without a name")?;
            ensure!(seen.insert(name), "manifest lists repeated program {name}");
            let spec = &mut self.programs.get_mut(name)
                .with_context(|| format!("manifest program {name} is not in the library"))?.spec;
            if let Err(error) = crate::qwen_dense::validate_record_entry(name, entry)
                .and_then(|()| crate::qwen4::validate_record_entry(name, entry))
                .and_then(|()| crate::qwen4_moe::validate_record_entry(name, entry))
                .and_then(|()| crate::inkling2::records::validate_entry(name, entry))
                .and_then(|()| crate::lfm3::validate_record_entry(name, entry))
                .and_then(|()| crate::nemochonk::bms::validate_bms_entry(name, entry))
                .and_then(|()| crate::families::mimo_v2::validate_record_entry(name, entry)) {
                self.record_abi_errors.insert(name.to_owned(), error.to_string());
            }
            let pointers: Vec<String> = entry["pointers"].as_array().context("pointers")?
                .iter().map(|p| p["name"].as_str().unwrap_or_default().to_string()).collect();
            ensure!(pointers.len() == spec.pointers.len(), "{name}: manifest and library disagree on pointers");
            spec.pointers = pointers;
            spec.capacity_rows = entry["capacity_rows"].as_u64().unwrap_or(0) as u32;
            spec.geometry = entry["geometry"].clone();
            if let Some(scratch) = entry["scratch_bytes_at_capacity"].as_object() {
                spec.scratch = scratch.iter().filter_map(|(k, v)| Some((k.clone(), v.as_u64()?))).collect();
            }
            if let Some(plans) = entry["card_plans"].as_array() {
                let mut specs = [spec.clone(), spec.clone()];
                for (index, sms) in [170, 188].into_iter().enumerate() {
                    let plan = plans.iter().find(|p| p["sm_count"].as_u64() == Some(sms))
                        .context("validated card plan disappeared")?;
                    specs[index].geometry = plan["geometry"].clone();
                    specs[index].scratch = plan["scratch_bytes_at_capacity"].as_object().context("card scratch")?
                        .iter().map(|(k, v)| Ok((k.clone(), v.as_u64().context("card scratch bytes")?)))
                        .collect::<Result<_>>()?;
                }
                self.card_specs.insert(name.to_string(), specs);
            }
            if name.starts_with("glm_stage_") || name.starts_with("glm2_stage_") {
                validate_glm_stage_entry(spec, entry)?;
            } else if name.starts_with("glmf_stage_kda_projected_m")
                || name.starts_with("glmf2_stage_kda_projected_m")
                || name.starts_with("ling3_kda_core_m")
                || name.starts_with("ling32_kda_core_m") {
                super::projected_kda::validate_entry(spec, entry)?;
            } else if name.starts_with("ling3_kda_commit_m")
                || name.starts_with("ling32_kda_commit_m") {
                super::projected_kda::validate_commit_entry(spec, entry)?;
            } else if name.starts_with("ling3_mla_")
                || name.starts_with("ling3_dense_mla_") {
                crate::ling3::validate_entry(spec, entry)?;
            } else if name.starts_with("glmf_stage_index_projected_c_m")
                || name.starts_with("glmf2_stage_index_projected_c_m") {
                super::projected_index::validate_entry(spec, entry)?;
            } else if name.starts_with("glmf_stage_index_projected_keys_m")
                || name.starts_with("glmf2_stage_index_projected_keys_m") {
                super::projected_index::validate_keys_entry(spec, entry)?;
            } else if (name.starts_with("glmf_stage_") || name.starts_with("glmf2_stage_"))
                && (name.contains("_absorb_fp8_") || name.contains("_values_fp8_")) {
                ensure!(entry["op"] == "attention_stage", "{name}: expected attention_stage");
                super::glm_stage::validate_entry(spec, entry)?;
            } else if name.starts_with("exlr8_dense_") {
                // A zero-waste `*_live` twin (#321) validates as its exact form; its
                // binding re-checks it against the exact program (`validate_live_twin`).
                let exact = live_twin_exact_form(spec, entry)?;
                let (spec, entry) = exact.as_ref().map_or((&*spec, entry), |(spec, entry)| (spec, entry));
                // Companions (transforms, unpack, prefill GEMM, glue) by their op; the
                // ABI-v1 linears and the embedding gather by name.
                if super::native_dense_glue::op_of(entry)?.is_some() {
                    super::native_dense_glue::validate_entry(spec, entry)?;
                } else {
                    super::native_dense::validate_entry(spec, entry)?;
                }
            } else if name.starts_with("exlr8_") {
                validate_exlr8_entry(spec, entry)?;
            } else if entry["op"] == "index_cache_gather" {
                super::index_cache::validate_entry(spec, entry)?;
            } else if let Some(validator) = crate::minimax_m3::entry_validator(name) {
                validator.validate(spec, entry)?;
            } else if name.starts_with("minimax_") {
                crate::minimax_m3::validate_entry(spec, entry)?;
            } else if name.starts_with("ergo_bms_seal") {
                // A seal counts complete pages and never takes a live row count.
                crate::ergo::validate_bms_seal_entry(spec, entry)?;
            } else if crate::ergo::bms_reader::candidate(name) {
                // The private reader requires an exact row count. Reject twins before stripping _live.
                crate::ergo::bms_reader::validate_entry(spec, entry)?;
            } else if name.starts_with("nvfp4_w4a16_linear_") {
                let exact = live_twin_exact_form(spec, entry)?;
                let (spec, base) = exact.as_ref().map_or((&*spec, entry), |(spec, entry)| (spec, entry));
                if exact.is_some() {
                    ensure!(
                        entry["pointers"].as_array().and_then(|p| p.last()).is_some_and(|p|
                            p["dtype"] == "int32" && p["shape"] == "[1]" && p["role"] == "in"),
                        "{name}: invalid nvfp4_w4a16_linear live_rows_ptr"
                    );
                }
                super::nvfp4_w4a16_linear::validate_entry(spec, base)?;
            } else if name.starts_with("ergo_") {
                // An Ergo `*_live` twin (#320) validates as its exact form; its binding
                // re-checks it against the exact program (`validate_live_twin`).
                let exact = live_twin_exact_form(spec, entry)?;
                let (spec, base) = exact.as_ref().map_or((&*spec, entry), |(spec, entry)| (spec, entry));
                if crate::ergo::bms_post::candidate(&spec.name) {
                    // A valid twin may coexist with the exact export. The BMS
                    // writer binds only the exact name and its 12-pointer ABI.
                    if exact.is_some() {
                        ensure!(entry["pointers"].as_array().and_then(|p| p.last()).is_some_and(|p|
                            p["dtype"] == "int32" && p["shape"] == "[1]" && p["role"] == "in"),
                            "{name}: invalid Ergo BMS live_rows_ptr");
                    }
                    crate::ergo::bms_post::validate_entry(spec, base)?;
                } else {
                    crate::ergo::validate_entry(spec, base)?;
                }
            }
        }
        self.attached = true;
        Ok(self)
    }

    /// Sets up a set with no manifest attached and nothing selected for the launch that planning
    /// selected, on the current device's card: attaches the raw manifest `selected` came from (never
    /// read again), then selects the same record, precision (FP8 only), and `attention`'s scratch if
    /// the family has a plan.
    ///
    /// Core checked the raw geometry and every card's when it made `selected`, before any card was
    /// chosen; the record step here checks them again. It uses `selected`'s own selection, so it
    /// never selects a second time. Each card keeps its own plan.
    ///
    /// A set with a manifest attached or anything selected, or from a native table that repeats a
    /// name, is refused before anything changes; a later error drops the set. This does not check
    /// whether kernels were already loaded: the caller must load them only after this, and must
    /// prove that order. After it succeeds, precision and the attention plan can't change.
    /// `keep` chooses programs by normal name for precision and the attention plan.
    pub fn for_launch(self, selected: &cuteafd_core::coordinator_programs::launch::SelectedManifest,
        attention: Option<cuteafd_core::coordinator_programs::AttentionReductionPlan>, keep: impl Fn(&str) -> bool)
        -> Result<Self> {
        use cuteafd_core::coordinator_programs::launch::LaunchProgramsError;
        if !self.fresh { return Err(LaunchProgramsError::NotFresh.into()); }
        ensure!(self.programs.len() == self.native_entries as usize,
            "the native table lists {} programs under only {} names", self.native_entries, self.programs.len());
        let (launch, programs) = (selected.launch(), self.attach(selected.raw().clone(), None)?);
        let mut programs = programs.with_mla_record(selected, selected.raw())?;
        if launch.record == cuteafd_core::MlaKvLayout::Fp8 {
            programs = programs.with_sparse_mla_precision(launch.precision, &keep)?;
        }
        if let Some(plan) = attention { programs = programs.with_attention_plan(plan, keep)?; }
        // Last, so that none of the steps above is refused.
        programs.launched = true;
        Ok(programs)
    }

    /// Choose the launch's MLA record, once, after the manifest is attached and before precision
    /// selection, admission, loading and graph capture; the wrong order or a second selection is
    /// an error. FP8 changes no program. Another record
    /// replaces precision selection (its readers have one arithmetic each). This applies the
    /// selection that planning saved in `selected`, after checking it against the attached names.
    ///
    /// Each selected program is then found under its normal name. Its native index, geometry,
    /// scratch and card specs stay its own, and [`ProgramSpec::name`] stays its export name.
    /// `raw` must be the manifest that was attached, from before its card plans were selected. This
    /// checks only that its names match, not its other contents. FP8 doesn't read it. Every check
    /// comes before any program changes. Private: production code uses [`Self::for_launch`].
    fn with_mla_record(mut self, selected: &cuteafd_core::coordinator_programs::launch::SelectedManifest,
        raw: &serde_json::Value) -> Result<Self> {
        self.fresh = false;
        use cuteafd_core::coordinator_programs::mla_record::{check_mla_record_geometry, MlaRecordError, SELECTING_FAMILY};
        use std::collections::BTreeSet;
        let launch = selected.launch();
        let (family, record) = (launch.family, launch.record);
        // Any other record is always tracked; FP8 only for that family.
        let tracked = (family == SELECTING_FAMILY || record != cuteafd_core::MlaKvLayout::Fp8).then_some(record);
        if self.mla_record.is_some() { return Err(MlaRecordError::AlreadySelected.into()); }
        if self.precision_selected && tracked.is_some() { return Err(MlaRecordError::AfterPrecision.into()); }
        if record == cuteafd_core::MlaKvLayout::Fp8 {
            selected.selection(&BTreeSet::new())?;
            self.mla_record = tracked;
            return Ok(self);
        }
        ensure!(self.attached, MlaRecordError::NoManifest);
        let attached: BTreeSet<&str> = self.names().collect();
        let selection = selected.selection(&attached)?.ok_or(MlaRecordError::SelectionMismatch(record))?;
        // With equal lengths and equal sets, no raw name is repeated.
        let raw_names = raw["programs"].as_array().and_then(|entries|
            entries.iter().map(|entry| entry["name"].as_str()).collect::<Option<Vec<_>>>());
        ensure!(raw_names.is_some_and(|names| names.len() == attached.len()
            && names.into_iter().collect::<BTreeSet<_>>() == attached), MlaRecordError::RawNames);
        // Borrowed for the checks below, and only for the selected exports.
        let raw_geometry: HashMap<&str, &serde_json::Value> = raw["programs"].as_array().into_iter().flatten()
            .filter_map(|entry| Some((entry["name"].as_str()?, &entry["geometry"])))
            .filter(|(name, _)| selection.rename().contains_key(*name)).collect();
        for export in selection.rename().keys() {
            // As core does: the manifest's own geometry, then every card plan (a program without
            // card plans launches with the first). Card selection has replaced `spec.geometry`.
            check_mla_record_geometry(export, record,
                raw_geometry.get(export.as_str()).copied().unwrap_or(&serde_json::Value::Null))?;
            for spec in self.card_specs.get(export).into_iter().flatten() {
                check_mla_record_geometry(export, record, &spec.geometry)?;
            }
        }
        self.mla_record = tracked;
        for name in selection.remove() {
            self.programs.remove(name);
            self.card_specs.remove(name);
        }
        for (export, normal) in selection.rename() {
            let program = self.programs.remove(export).ok_or_else(|| MlaRecordError::RenameNotAttached(export.clone()))?;
            self.programs.insert(normal.clone(), program);
            if let Some(specs) = self.card_specs.remove(export) { self.card_specs.insert(normal.clone(), specs); }
        }
        Ok(self)
    }

    /// The MLA record these programs write and read: the launch's, or FP8 where none is selected.
    pub fn mla_record(&self) -> cuteafd_core::MlaKvLayout {
        self.mla_record.unwrap_or(cuteafd_core::MlaKvLayout::Fp8)
    }

    /// The export that runs as normal program `name`.
    pub fn export_name(&self, name: &str) -> Option<&str> {
        self.programs.get(name).map(|entry| entry.spec.name.as_str())
    }

    /// Bind the chosen arithmetic to logical program names once, before
    /// admission and graph capture. Do not load both implementations.
    /// Only the keys change: each spec keeps its export name.
    pub fn with_sparse_mla_precision(mut self, precision: cuteafd_core::attention::AttentionPrecision,
        keep: impl Fn(&str) -> bool) -> Result<Self> {
        use cuteafd_core::attention::{AttentionPrecision, sparse_mla_bf16_export, sparse_mla_precision_stem};
        self.can_change()?;
        if let Some(record) = self.mla_record.filter(|record| *record != cuteafd_core::MlaKvLayout::Fp8) {
            bail!("{record} MLA records have one reader per route: precision selection does not apply to them");
        }
        self.precision_selected = true;
        self.fresh = false;
        let kept = |stem: &str| keep(stem) || stem.strip_suffix("_live").is_some_and(&keep);
        let logical = self.programs.keys().filter_map(|name| {
            let (stem, mode) = sparse_mla_precision_stem(name)?;
            // Visit each kept route once: its base if present, or its lone BF16 export
            // when BF16 arithmetic is requested (as in planning).
            // Keeping a base route also covers its attached `*_live` companion so a
            // `*_live` variant can never be silently left on FP8 when its base moves to BF16.
            (kept(stem.as_ref()) && (mode == AttentionPrecision::Fp8
                || (precision == AttentionPrecision::Bf16 && !self.programs.contains_key(stem.as_ref()))))
                .then(|| stem.into_owned())
        }).collect::<Vec<_>>();
        for stem in logical {
            let alternate = sparse_mla_bf16_export(&stem);
            let program = self.programs.remove(&alternate);
            let card_specs = self.card_specs.remove(&alternate);
            if precision == AttentionPrecision::Bf16 {
                let entry = program.with_context(|| format!(
                    "ATTENTION_PRECISION=bf16 requires missing coordinator export {alternate}"))?;
                ensure!(entry.spec.geometry["attention_precision"] == "bf16",
                    "{alternate}: missing BF16 arithmetic metadata");
                self.programs.insert(stem.clone(), entry);
                self.card_specs.remove(&stem);
                if let Some(specs) = card_specs { self.card_specs.insert(stem, specs); }
            }
        }
        // Alternate programs of unrelated namespaces are never loaded by a
        // broad startup matcher; the family selects its own namespace above.
        self.programs.retain(|name, _| !sparse_mla_precision_stem(name)
            .is_some_and(|(_, mode)| mode == AttentionPrecision::Bf16));
        self.card_specs.retain(|name, _| self.programs.contains_key(name));
        Ok(self)
    }

    /// Set recipe scratch before any serving owner allocates workspaces.
    /// Retained per-card specs are narrowed independently; native ABI is unchanged.
    pub fn with_attention_plan(mut self, plan: cuteafd_core::coordinator_programs::AttentionReductionPlan,
        keep: impl Fn(&str) -> bool) -> Result<Self> {
        self.can_change()?;
        self.fresh = false;
        let select = |spec: &mut ProgramSpec| -> Result<()> {
            cuteafd_core::coordinator_programs::select_core_view_scratch(&spec.geometry, &mut spec.scratch, plan)?;
            Ok(())
        };
        for (name, entry) in &mut self.programs {
            if keep(name) { select(&mut entry.spec)?; }
        }
        for (name, specs) in &mut self.card_specs {
            if keep(name) { for spec in specs { select(spec)?; } }
        }
        Ok(self)
    }

    /// Loads every program's kernels on the current device (startup, before
    /// the first request pays for it).
    pub fn load_all(&self) -> Result<()> {
        self.load_matching(|_| true).map(|_| ())
    }

    /// Loads the kernels of the programs whose names `keep` accepts on the current device, and
    /// returns how many it loaded and skipped. A skipped program still loads when it is first
    /// resolved ([`Self::program`]), so `keep` must accept every program a caller launches where
    /// a lazy load cannot happen (inside a stream capture).
    pub fn load_matching(&self, keep: impl Fn(&str) -> bool) -> Result<(usize, usize)> {
        let (mut loaded, mut skipped) = (0, 0);
        for (name, entry) in &self.programs {
            if !keep(name) {
                skipped += 1;
                continue;
            }
            self.require_record_abi(name)?;
            // SAFETY: `entry.owner` pins the kernel DSO; loading reads its static table and loads a CUDA library.
            let status = unsafe { (entry.owner.dispatch.load)(entry.index) };
            let name = &entry.spec.name;
            ensure!(status != -12001,
                "loading {name} refused: insufficient resident SMs for its fused diagnostic CTA barrier");
            if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("loading {name} failed with CUDA status {status}"))); }
            loaded += 1;
        }
        Ok((loaded, skipped))
    }

    fn qualify_pmul1x(&self, manifest: &serde_json::Value) -> Result<super::pmul1x::RolePrograms> {
        let role = super::pmul1x::RolePrograms::for_architecture(manifest)?;
        for name in role.names() {
            let spec = &self.programs.get(&name).with_context(|| format!("{name}: export absent from native table"))?.spec;
            let (pointers, scalars) = if name.ends_with("_group") { (7, 2) } else { (12, 4) };
            ensure!(spec.pointers.len() == pointers && spec.scalar_kinds.len() == scalars
                && spec.scalar_kinds.iter().all(|k| *k == b'i'),
                "{name}: native table differs from frozen PMUL1x operand ABI");
        }
        Ok(role)
    }

    fn checked_pmul1x(&self) -> Result<&super::pmul1x::RolePrograms> {
        self.pmul1x.as_ref().context("PMUL1x requires the source-bound role manifest and native table")?
            .as_ref().map_err(|error| anyhow::anyhow!("{error}"))
    }

    pub fn pmul1x_role(&self, role: super::pmul1x::Role) -> Result<&super::pmul1x::RolePrograms> {
        let programs = self.checked_pmul1x()?;
        ensure!(programs.role() == role, "PMUL1x native inventory belongs to a different role");
        Ok(programs)
    }

    fn require_record_abi(&self, name: &str) -> Result<()> {
        if name.starts_with(super::pmul1x::PREFIX) { self.checked_pmul1x()?; }
        if let Some(error) = self.record_abi_errors.get(name) { bail!("{error}"); }
        Ok(())
    }

    pub fn contains(&self, name: &str) -> bool {
        self.programs.contains_key(name)
    }

    pub fn reply_bound(&self, name: &str, pointers: &[&str], format: cuteafd_core::SparkReplyFormat)
        -> Result<Option<BoundProgram<'a>>> {
        admit_reply_export(cuteafd_core::spark_reply::requested(), format, name, self.contains(name))?;
        self.contains(name).then(|| self.bound(name, pointers)).transpose()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.programs.keys().map(String::as_str)
    }

    pub fn spec(&self, name: &str) -> Result<&ProgramSpec> {
        self.require_record_abi(name)?;
        if self.card_specs.contains_key(name) {
            return self.spec_for_sms(name, self.library.sm_count()?);
        }
        Ok(&self.programs.get(name).with_context(|| format!("no DeepSeek V4 program {name}"))?.spec)
    }

    /// Like [`Self::spec`], returning `Ok(None)` only when `name` is absent from the
    /// program table while propagating ABI, SM-count, or other lookup errors.
    pub fn spec_optional(&self, name: &str) -> Result<Option<&ProgramSpec>> {
        self.require_record_abi(name)?;
        if !self.programs.contains_key(name) {
            return Ok(None);
        }
        self.spec(name).map(Some)
    }

    #[cfg(test)]
    pub(crate) fn insert_record_abi_error_for_test(&mut self, name: &str, message: &str) {
        self.record_abi_errors.insert(name.to_owned(), message.to_owned());
    }

    /// [`Self::spec`] for an explicit runtime SM count (no device query).
    pub fn spec_for_sms(&self, name: &str, sms: usize) -> Result<&ProgramSpec> {
        self.require_record_abi(name)?;
        if let Some(specs) = self.card_specs.get(name) {
            ensure!(sms > 0, "runtime SM count must be positive");
            return Ok(&specs[usize::from(sms >= 188)]);
        }
        Ok(&self.programs.get(name).with_context(|| format!("no DeepSeek V4 program {name}"))?.spec)
    }

    pub fn capacities(&self) -> ProgramCapacities {
        self.capacities
    }

    /// Package-owned policies accompany the program table; callers validate
    /// their schema and linked program geometry before allocating or capturing.
    pub fn family_metadata(&self, family: &str) -> Result<&serde_json::Value> {
        self.families.get(family).with_context(|| format!("manifest has no family metadata for {family}"))
    }

    /// Resolves a program and loads its kernels on the current device.
    pub fn program(&self, name: &str, pointer_names: &[&str]) -> Result<Program<'_>> {
        self.require_record_abi(name)?;
        let entry = self.programs.get(name).with_context(|| format!("no DeepSeek V4 program {name}"))?;
        let spec = &entry.spec;
        let export = &spec.name;
        ensure!(pointer_names.len() == spec.pointers.len(), "{export} takes {} pointers, caller passes {}",
            spec.pointers.len(), pointer_names.len());
        if !spec.pointers[0].starts_with('#') {
            for (expected, given) in spec.pointers.iter().zip(pointer_names) {
                ensure!(expected == given, "{export}: pointer order {:?} != {:?}", spec.pointers, pointer_names);
            }
        }
        // SAFETY: `entry.owner` pins the kernel DSO; loading reads its program table
        // and loads a CUDA library on the caller's current device. Propagate device-query
        // errors whenever `cuteafd_cuda_get_device` is exported rather than disabling validation.
        let loaded_device = self.library.try_cuda_get_device()?;
        let status = unsafe { (entry.owner.dispatch.load)(entry.index) };
        ensure!(status != -12001,
            "loading {export} refused: insufficient resident SMs for its fused diagnostic CTA barrier");
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("loading {export} failed with CUDA status {status}"))); }
        let spec = self.spec(name)?;
        Ok(Program { programs: self, owner: Arc::clone(&entry.owner), index: entry.index, spec, loaded_device })
    }

    pub fn bound(&self, name: &str, pointers: &[&str]) -> Result<BoundProgram<'a>> {
        let program = self.program(name, pointers)?;
        Ok(BoundProgram { _library: self.library, owner: program.owner,
            index: program.index, spec: program.spec.clone() })
    }

    pub fn library(&self) -> &'a NativeLibrary {
        self.library
    }
}

pub struct Program<'a> {
    programs: &'a Programs<'a>,
    owner: Arc<ProgramLibrary>,
    index: u32,
    spec: &'a ProgramSpec,
    loaded_device: Option<i32>,
}

/// A preloaded program whose native and kernel libraries, rather than the manifest
/// reader, own its lifetime. Useful for shared codecs retained by execution owners.
pub struct BoundProgram<'a> {
    _library: &'a NativeLibrary,
    owner: Arc<ProgramLibrary>,
    index: u32,
    spec: ProgramSpec,
}
fn program_launch_result(name: &str, status: std::ffi::c_int) -> Result<()> {
    crate::cuda_status_to_result(&format!("{name} launch"), status)
}

impl BoundProgram<'_> {
    pub fn spec(&self) -> &ProgramSpec {
        &self.spec
    }

    /// # Safety
    /// Pointers have the program's documented extents and outlive `stream`.
    pub unsafe fn launch(&self, pointers: &[*mut c_void], scalars: &[Scalar], stream: *mut c_void) -> Result<()> {
        ensure!(pointers.len() == self.spec.pointers.len(), "{}: pointer count", self.spec.name);
        ensure!(scalars.len() == self.spec.scalar_kinds.len()
            && scalars.iter().zip(&self.spec.scalar_kinds).all(|(s, k)| s.kind() == *k),
            "{}: scalar kinds", self.spec.name);
        let slots: Vec<u64> = scalars.iter().map(|s| s.slot()).collect();
        // SAFETY: ABI counts/kinds checked above, extents guaranteed by caller, and `self.owner` pins the kernel DSO.
        let status = unsafe { (self.owner.dispatch.launch)(self.index, pointers.as_ptr(), slots.as_ptr(), stream) };
        program_launch_result(&self.spec.name, status)
    }
}
impl<'a> Program<'a> {
    pub fn bind(&self) -> BoundProgram<'a> {
        BoundProgram { _library: self.programs.library, owner: Arc::clone(&self.owner),
            index: self.index, spec: self.spec.clone() }
    }
    pub fn spec(&self) -> &ProgramSpec {
        self.spec
    }

    /// CUDA device ordinal where this program was loaded, when the library exports `cuda_get_device`.
    pub fn loaded_device_id(&self) -> Option<i32> {
        self.loaded_device
    }

    /// `name`'s spec in this program's own table, `None` when the table lacks it.
    /// Reads the manifest only: nothing loads.
    pub fn sibling_spec(&self, name: &str) -> Result<Option<&'a ProgramSpec>> {
        self.programs.spec_optional(name)
    }

    /// Loads `name` from this program's own table on the device this program was
    /// loaded on, then restores the caller's device: for a zero-waste `*_live`
    /// twin bound after startup resolves bucketed decode active, so that a run
    /// that never resolves it loads no twin module.
    pub fn load_sibling(&self, name: &str, pointer_names: &[&str]) -> Result<Program<'a>> {
        let Some(device) = self.loaded_device else {
            return self.programs.program(name, pointer_names);
        };
        let library = self.programs.library;
        let previous = library.cuda_get_device()?;
        library.cuda_set_device(device)?;
        let loaded = self.programs.program(name, pointer_names);
        let restored = library.cuda_set_device(previous);
        let loaded = loaded?;
        restored?;
        ensure!(loaded.loaded_device == Some(device), "{name}: sibling loaded off device {device}");
        Ok(loaded)
    }

    /// Current active CUDA device ordinal when the library supports device queries.
    pub fn current_device_id(&self) -> Result<Option<i32>> {
        self.loaded_device
            .map(|_| self.programs.library.cuda_get_device())
            .transpose()
    }

    /// # Safety
    /// Every pointer must reference live device memory of the documented
    /// shape for `rows`, on the device the program was loaded on, and stay
    /// valid until the stream reaches this launch.
    pub unsafe fn launch(&self, pointers: &[*mut c_void], scalars: &[Scalar], stream: *mut c_void) -> Result<()> {
        ensure!(pointers.len() == self.spec.pointers.len(), "{}: pointer count", self.spec.name);
        ensure!(scalars.len() == self.spec.scalar_kinds.len(), "{}: scalar count", self.spec.name);
        for (scalar, kind) in scalars.iter().zip(&self.spec.scalar_kinds) {
            if scalar.kind() != *kind {
                bail!("{}: scalar kinds {:?} do not match {:?}", self.spec.name,
                    String::from_utf8_lossy(&self.spec.scalar_kinds), scalars);
            }
        }
        let slots: Vec<u64> = scalars.iter().map(|s| s.slot()).collect();
        // SAFETY: counts and kinds were checked against the native table; `self.owner` pins the kernel DSO;
        // the caller guarantees pointer validity (see the function contract).
        let status = unsafe { (self.owner.dispatch.launch)(self.index, pointers.as_ptr(), slots.as_ptr(), stream) };
        program_launch_result(&self.spec.name, status)
    }
}

fn validate_glm_stage_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<()> {
    let (name, widths) = if let Some(name) = spec.name.strip_prefix("glm_stage_") {
        (name, [2048, 12288])
    } else if let Some(name) = spec.name.strip_prefix("glm2_stage_") {
        (name, [1024, 6144])
    } else {
        bail!("{}: unknown GLM stage table", spec.name);
    };
    if let Some(rest) = name.strip_prefix("swiglu_i") {
        let (width, live_rows) = rest.strip_suffix("_live").map_or((rest, false), |w| (w, true));
        let inter: u32 = width.parse().context("invalid GLM split-SwiGLU width")?;
        let expected_name = if live_rows {
            format!("swiglu_i{inter}_live")
        } else {
            format!("swiglu_i{inter}")
        };
        ensure!(widths.contains(&inter) && name == expected_name,
            "{}: unsupported GLM split-SwiGLU width", spec.name);
        let op = super::native_dense_glue::validate_entry(spec, entry)?;
        ensure!(op == super::native_dense_glue::Op::SwigluSplit { inter },
            "{}: split-SwiGLU name and operation disagree", spec.name);
    } else {
        ensure!(entry["op"] == "attention_stage", "{}: expected GLM attention stage operation", spec.name);
        super::glm_stage::validate_entry(spec, entry)?;
    }
    Ok(())
}

fn validate_exlr8_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<()> {
    super::exlr8::validate_entry(spec, entry)?;
    let (_, kind) = super::exlr8::KernelFamily::of(spec)?;
    validate_exlr8_scalars(kind, entry)
}

fn validate_exlr8_scalars(kind: super::exlr8::KernelKind, entry: &serde_json::Value) -> Result<()> {
    use super::exlr8::KernelKind::*;
    let expected: &[(&str, &str)] = match kind.arithmetic_kind() {
        GroupedA16 | GroupedA8 | GroupedDecode => &[
            ("rows", "int32"), ("cta_limit", "int32"), ("unit_limit", "int32"), ("l2_bytes", "int32"),
        ],
        Routed | Shared | Group | SharedGroup | GroupedGroup | ReplyFp8 | ReplyNvfp4 => &[("rows", "int32"), ("cta_limit", "int32")],
        Decode => &[("rows", "int32"), ("groups", "int32"), ("cta_limit", "int32")],
        _ => unreachable!("reply arithmetic kinds normalize to their BF16 sibling"),
    };
    let scalars = entry["scalars"].as_array().context("EXLR8 scalar ABI missing")?;
    ensure!(scalars.len() == expected.len() && scalars.iter().zip(expected).all(
        |(s, (n, t))| s["name"].as_str() == Some(*n) && s["type"].as_str() == Some(*t)),
        "EXLR8 scalar names or types disagree with ABI");
    Ok(())
}

fn c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_optional_returns_none_only_when_absent_and_propagates_errors() -> Result<()> {
        use serde_json::json;
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let entries = vec![json!({
            "name": "glmf_add",
            "capacity_rows": 64,
            "pointers": [{"name": "a"}, {"name": "b"}, {"name": "out"}],
            "scalars": [{"type": "int32"}],
            "scratch_bytes_at_capacity": {},
            "geometry": {},
        })];
        fixture.register_programs(&library, &entries)?;
        let mut programs = library.programs()?.with_manifest_value(json!({"programs": entries}))?;
        assert!(programs.spec_optional("glmf_add")?.is_some());
        assert!(programs.spec_optional("glmf_add_live")?.is_none());
        programs.insert_record_abi_error_for_test("glmf_add_live", "corrupt record ABI");
        let err = programs.spec_optional("glmf_add_live").unwrap_err();
        assert!(err.to_string().contains("corrupt record ABI"), "{err:#}");
        Ok(())
    }

    #[test]
    fn development_admits_bf16_but_refuses_either_explicit_compressed_phase() {
        use cuteafd_core::{SparkReplyFormat as F, spark_reply::SparkReplyFormats};
        for prefill in [None, Some(F::Bf16), Some(F::Fp8), Some(F::Nvfp4)] {
            for decode in [None, Some(F::Bf16), Some(F::Fp8), Some(F::Nvfp4)] {
                let formats = SparkReplyFormats { prefill, decode };
                for codec in [F::Fp8, F::Nvfp4] {
                    let requested = prefill == Some(codec) || decode == Some(codec);
                    let error = admit_reply_export(formats, codec, "producer", false).err();
                    assert_eq!(error.is_some(), requested);
                    if let Some(error) = error { assert_eq!(error.export, "producer"); }
                    assert!(admit_reply_export(formats, codec, "producer", true).is_ok());
                }
            }
        }
    }

    #[test]
    fn missing_reply_export_is_typed_and_names_release_support() {
        let name = "expert_reply_native_h4096_1";
        let error: anyhow::Error = require_reply_export(name, false).unwrap_err().into();
        assert_eq!(error.downcast_ref::<MissingReplyExport>().unwrap().export, name);
        let message = error.to_string();
        assert!(message.contains(name) && message.contains("release builds include"));
        assert!(require_reply_export(name, true).is_ok());
    }

    #[test]
    fn exported_glm_stage_manifest_passes_runtime_dispatch() {
        // Real exporter output; the Python catalogue test also rebuilds its ABI
        // from the pinned fork's manifest builders to catch fixture drift.
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/glm_stage_programs_sm120.json"
        )).unwrap();
        let entries = manifest["programs"].as_array().unwrap();
        assert_eq!(entries.len(), 38);
        let mut swiglu = 0;
        for entry in entries {
            let spec = ProgramSpec {
                name: entry["name"].as_str().unwrap().to_owned(),
                pointers: entry["pointers"].as_array().unwrap().iter()
                    .map(|p| p["name"].as_str().unwrap().to_owned()).collect(),
                scalar_kinds: b"i".to_vec(),
                scratch: entry["scratch_bytes_at_capacity"].as_object().unwrap().iter()
                    .map(|(name, bytes)| (name.clone(), bytes.as_u64().unwrap())).collect(),
                capacity_rows: entry["capacity_rows"].as_u64().unwrap().try_into().unwrap(),
                geometry: entry["geometry"].clone(),
            };
            validate_glm_stage_entry(&spec, entry).unwrap_or_else(|e| panic!("{}: {e}", spec.name));
            swiglu += usize::from(entry["op"] == "swiglu_split");
            for field in ["dtype", "shape", "role"] {
                let mut broken = entry.clone();
                broken["pointers"][0][field] = "invalid".into();
                assert!(validate_glm_stage_entry(&spec, &broken).is_err(), "{}: {field}", spec.name);
            }
            let mut broken = entry.clone();
            broken["scalars"][0]["type"] = "int64".into();
            assert!(validate_glm_stage_entry(&spec, &broken).is_err(), "{}: scalar", spec.name);
            broken = entry.clone();
            broken["op"] = "unknown".into();
            assert!(validate_glm_stage_entry(&spec, &broken).is_err(), "{}: op", spec.name);
            let mut wrong_capacity = spec.clone();
            wrong_capacity.capacity_rows = 0;
            assert!(validate_glm_stage_entry(&wrong_capacity, entry).is_err(), "{}: capacity", spec.name);
            let mut wrong_name = spec.clone();
            wrong_name.name = if entry["op"] == "swiglu_split" {
                "glm_stage_swiglu_i6144".into()
            } else {
                spec.name.replacen("_stage_", "_stage_unknown_", 1)
            };
            assert!(validate_glm_stage_entry(&wrong_name, entry).is_err(), "{}: name", spec.name);
        }
        assert_eq!(swiglu, 4);
    }

    #[test]
    fn programs_attach_accepts_glm_stage_live_and_rejects_malformed_variants() -> Result<()> {
        use serde_json::json;

        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/glm_stage_programs_sm120.json"
        ))?;
        let base_entries = manifest["programs"].as_array().unwrap();
        let make_live = |entry: &serde_json::Value| -> serde_json::Value {
            let mut live = entry.clone();
            let base_name = entry["name"].as_str().unwrap();
            live["name"] = json!(format!("{base_name}_live"));
            live["geometry"]["live_rows"] = json!(true);
            live["pointers"].as_array_mut().unwrap().push(json!({
                "name": "live_rows_ptr",
                "dtype": "int32",
                "shape": "[1]",
                "role": "in",
            }));
            live
        };

        // 1. Attach all real GLM/GLM2 base stages + every decode (`_m64`) and `swiglu_i*` live twin
        //    plus a K2 record `glm_stage_rank_pack_kvi8_m64_live` entry through `Programs::attach`.
        let mut entries = base_entries.clone();
        let mut live_pairs = Vec::new();
        for entry in base_entries {
            let name = entry["name"].as_str().unwrap();
            if name.ends_with("_m64") || entry["op"] == "swiglu_split" {
                let live = make_live(entry);
                live_pairs.push((name.to_owned(), live["name"].as_str().unwrap().to_owned()));
                entries.push(live);
            }
        }
        assert!(live_pairs.iter().any(|(_, l)| l == "glm_stage_rank_pack_m64_live"));
        assert!(live_pairs.iter().any(|(_, l)| l == "glm2_stage_absorb_bf16_context_m64_live"));
        assert!(live_pairs.iter().any(|(_, l)| l == "glm_stage_swiglu_i2048_live"));
        assert!(live_pairs.iter().any(|(_, l)| l == "glm2_stage_swiglu_i6144_live"));

        // K2 record live rank_pack variant (`_kvi8_m64_live`).
        let mut kvi8_live = make_live(
            base_entries.iter().find(|e| e["name"] == "glm_stage_rank_pack_m64").unwrap(),
        );
        kvi8_live["name"] = json!("glm_stage_rank_pack_kvi8_m64_live");
        kvi8_live["geometry"]["kv_cache"] = json!("i8");
        kvi8_live["geometry"]["record_bytes"] = json!(672);
        kvi8_live["pointers"].as_array_mut().unwrap()[7]["shape"] = json!("[pages,43008]");
        entries.push(kvi8_live);

        fixture.register_programs(&library, &entries)?;
        let programs = library.programs()?.with_manifest_value(json!({"programs": entries}))?;
        for (base_name, live_name) in &live_pairs {
            crate::validate_live_twin(programs.spec(base_name)?, programs.spec(live_name)?, &[])?;
        }
        assert!(programs.spec("glm_stage_rank_pack_kvi8_m64_live")?.geometry["live_rows"] == true);

        // 2. Helper to attempt `Programs::attach` on a single mutated stage entry.
        let try_attach = |entry: serde_json::Value| -> Result<()> {
            let list = vec![entry];
            fixture.register_programs(&library, &list)?;
            library.programs()?.with_manifest_value(json!({"programs": list}))?;
            Ok(())
        };

        let rank_pack_m64 = base_entries.iter().find(|e| e["name"] == "glm_stage_rank_pack_m64").unwrap();
        let rank_pack_m4096 = base_entries.iter().find(|e| e["name"] == "glm_stage_rank_pack_m4096").unwrap();
        let swiglu_2048 = base_entries.iter().find(|e| e["name"] == "glm_stage_swiglu_i2048").unwrap();
        let swiglu_6144 = base_entries.iter().find(|e| e["name"] == "glm2_stage_swiglu_i6144").unwrap();

        // Missing trailing `live_rows_ptr` on both attention stage and SwiGLU live twins.
        for base in [rank_pack_m64, swiglu_2048] {
            let mut bad = make_live(base);
            bad["pointers"].as_array_mut().unwrap().pop();
            assert!(try_attach(bad).is_err(), "{}: missing live_rows_ptr", base["name"]);
        }
        // Wrong `live_rows_ptr` dtype (role stays valid) and wrong role (dtype stays valid).
        for (base, expected_diag) in [
            (rank_pack_m64, "pointer dtype, shape or access mismatch"),
            (swiglu_2048, "pointer name/dtype/shape/role"),
        ] {
            let mut bad_dtype = make_live(base);
            bad_dtype["pointers"].as_array_mut().unwrap().last_mut().unwrap()["dtype"] = json!("uint32");
            let err = try_attach(bad_dtype).unwrap_err();
            assert!(
                err.to_string().contains(expected_diag),
                "{}: wrong live_rows_ptr dtype: {err:#}",
                base["name"]
            );

            let mut bad_role = make_live(base);
            let trailing = bad_role["pointers"].as_array_mut().unwrap().last_mut().unwrap();
            assert_eq!(trailing["dtype"], "int32");
            trailing["role"] = json!("out");
            let err = try_attach(bad_role).unwrap_err();
            assert!(
                err.to_string().contains(expected_diag),
                "{}: wrong live_rows_ptr role: {err:#}",
                base["name"]
            );
        }
        // Missing or false `geometry.live_rows` on `_live` entries.
        for base in [rank_pack_m64, swiglu_2048] {
            let mut bad = make_live(base);
            bad["geometry"].as_object_mut().unwrap().remove("live_rows");
            assert!(try_attach(bad).is_err(), "{}: missing geometry.live_rows", base["name"]);
            let mut bad_false = make_live(base);
            bad_false["geometry"]["live_rows"] = json!(false);
            assert!(try_attach(bad_false).is_err(), "{}: false geometry.live_rows", base["name"]);
        }
        // Non-live entry claiming `geometry.live_rows: true`.
        for base in [rank_pack_m64, swiglu_2048] {
            let mut bad = base.clone();
            bad["geometry"]["live_rows"] = json!(true);
            assert!(try_attach(bad).is_err(), "{}: non-live sets live_rows", base["name"]);
        }
        // Prefill capacity (`capacity > 128`) and unsupported capacities (e.g. `256`) fail closed for
        // `glm_stage_*_live`, while decode `m128_live` is accepted under Track A (`DECODE_ROWS=128`).
        assert!(try_attach(make_live(rank_pack_m4096)).is_err(), "m4096_live must fail closed");
        let mut cap128 = make_live(rank_pack_m64);
        cap128["name"] = json!("glm_stage_rank_pack_m128_live");
        cap128["capacity_rows"] = json!(128);
        cap128["geometry"]["max_rows"] = json!(128);
        assert!(try_attach(cap128).is_ok(), "glm_stage m128_live must be accepted");
        let mut cap256 = make_live(rank_pack_m64);
        cap256["name"] = json!("glm_stage_rank_pack_m256_live");
        cap256["capacity_rows"] = json!(256);
        cap256["geometry"]["max_rows"] = json!(256);
        assert!(try_attach(cap256).is_err(), "glm_stage m256_live must fail closed");

        // Wrong rank-namespace SwiGLU width rejected even with `_live`.
        let mut wrong_width = make_live(swiglu_6144);
        wrong_width["name"] = json!("glm_stage_swiglu_i6144_live");
        assert!(try_attach(wrong_width).is_err(), "glm_stage_swiglu_i6144_live must fail closed");

        // Non-SwigluSplit `*_live` companion rejected directly by `native_dense_glue::validate_entry`
        // (while `exlr8_dense_*_live` entries in `Programs::attach` validate via `live_twin_exact_form`
        // for #321 MXFP8 live twins and must still declare trailing `live_rows_ptr`).
        let bad_companion = json!({
            "name": "exlr8_dense_f32_narrow_pack_n576_p2624_live",
            "op": "f32_narrow_pack",
            "capacity_rows": 4096,
            "geometry": {"width": 576, "pitch": 2624, "live_rows": true},
            "pointers": [
                {"name": "input", "dtype": "float32", "shape": "[rows,576]", "role": "in"},
                {"name": "output", "dtype": "bfloat16", "shape": "[rows,2624]", "role": "out"},
                {"name": "live_rows_ptr", "dtype": "int32", "shape": "[1]", "role": "in"},
            ],
            "scalars": [{"name": "rows", "type": "int32"}, {"name": "c0", "type": "int32"}],
            "scratch_bytes_at_capacity": {},
        });
        let bad_spec = ProgramSpec {
            name: bad_companion["name"].as_str().unwrap().to_owned(),
            pointers: vec!["input".into(), "output".into(), "live_rows_ptr".into()],
            scalar_kinds: b"ii".to_vec(),
            scratch: std::collections::HashMap::new(),
            capacity_rows: 4096,
            geometry: bad_companion["geometry"].clone(),
        };
        assert!(
            crate::native_dense_glue::validate_entry(&bad_spec, &bad_companion).is_err(),
            "non-SwigluSplit companion _live must fail closed in native_dense_glue::validate_entry"
        );
        let mut missing_live_ptr = bad_companion.clone();
        missing_live_ptr["pointers"].as_array_mut().unwrap().pop();
        assert!(
            try_attach(missing_live_ptr).is_err(),
            "malformed exlr8_dense_*_live missing live_rows_ptr must fail closed in Programs::attach"
        );
        Ok(())
    }

    #[test]
    fn manifest_loader_accepts_all_nine_reply_exports_for_both_exlr8_families() {
        use super::super::exlr8::KernelFamily;
        let original: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/exlr8_grouped_programs_sm121.json")).unwrap();
        let mut entries = Vec::new();
        for family in [KernelFamily::Glm, KernelFamily::GlmFlash] {
            let prefix = if family == KernelFamily::Glm { "exlr8" } else { "exlr8_glmf" };
            let hidden = family.geometry().hidden;
            let mut base = original["programs"].as_array().unwrap().clone();
            if family == KernelFamily::GlmFlash {
                for entry in &mut base {
                    entry["name"] = entry["name"].as_str().unwrap().replacen("exlr8_", "exlr8_glmf_", 1).into();
                    entry["geometry"]["hidden"] = hidden.into();
                    entry["geometry"]["fc1_splits"] = 4.into();
                    entry["geometry"]["swiglu_limit"] = 10.0.into();
                    for pointer in entry["pointers"].as_array_mut().unwrap() {
                        pointer["shape"] = pointer["shape"].as_str().unwrap()
                            .replace("6144", "4096").replace(",6,", ",4,").into();
                    }
                    for name in ["fc1", "fc2"] {
                        entry["scratch_bytes_at_capacity"][name] =
                            (entry["scratch_bytes_at_capacity"][name].as_u64().unwrap() / 3 * 2).into();
                    }
                }
            }
            let mut core = base.iter().find(|e| e["name"].as_str().unwrap().ends_with("_grouped64")).unwrap().clone();
            core["name"] = format!("{prefix}_a16_serving_core").into();
            for key in ["group_rows", "fc2_partials"] { core["geometry"].as_object_mut().unwrap().remove(key); }
            core["geometry"]["core_only"] = true.into();
            core["geometry"]["serving_variant"] = "k1_k23_coalesced".into();
            core["pointers"].as_array_mut().unwrap().truncate(13);
            core["scalars"].as_array_mut().unwrap().truncate(2);
            entries.push(core);
            for format in [1, 2] {
                let stride = if format == 1 { hidden * 33 / 32 } else { hidden * 9 / 16 };
                entries.push(serde_json::json!({"name":format!("{prefix}_reply_{format}"),
                    "capacity_rows":64,"scratch_bytes_at_capacity":{},
                    "geometry":{"hidden":hidden,"top_k":8,"format":format,"row_bytes":stride,
                        "variant":"k1_k23_coalesced"},
                    "pointers":[
                        {"name":"route_group_lane","dtype":"int32","shape":"[rows,8]","role":"in"},
                        {"name":"route_weights","dtype":"float32","shape":"[rows,8]","role":"in"},
                        {"name":"fc2","dtype":"float32","shape":"[fc2_scratch]","role":"in"},
                        {"name":"signs_out","dtype":"int8","shape":format!("[{hidden}]"),"role":"in"},
                        {"name":"output","dtype":"uint8","shape":format!("[rows,{stride}]"),"role":"out"},
                        {"name":"group_count","dtype":"int32","shape":"[1]","role":"in"}],
                    "scalars":[{"name":"rows","type":"int32"},{"name":"cta_limit","type":"int32"}]}));
                for entry in &base {
                    let mut reply = entry.clone();
                    reply["name"] = format!("{}_reply{format}", entry["name"].as_str().unwrap()).into();
                    reply["geometry"]["reply_format"] = format.into();
                    reply["pointers"][11]["dtype"] = "uint8".into();
                    reply["pointers"][11]["shape"] = format!("[rows,{stride}]").into();
                    entries.push(reply);
                }
            }
        }
        assert_eq!(entries.len(), 18);
        let parent = std::path::PathBuf::from(std::env::var_os("TMPDIR").expect("test TMPDIR"));
        let directory = tempfile::tempdir_in(parent).unwrap();
        let root = directory.path();
        let manifest = root.join("PROGRAMS.json");
        let native_source = root.join("mock_native.c");
        let shared = root.join("mock.so");
        let kernels_source = root.join("mock_kernels.c");
        let kernels = root.join("libcuteafd_kernels.so");
        let names = entries.iter().map(|e| format!("\"{}\"", e["name"].as_str().unwrap())).collect::<Vec<_>>().join(",");
        let pointers = entries.iter().map(|e| e["pointers"].as_array().unwrap().len().to_string()).collect::<Vec<_>>().join(",");
        let scalars = entries.iter().map(|e| e["scalars"].as_array().unwrap().len().to_string()).collect::<Vec<_>>().join(",");
        std::fs::write(&native_source, r#"
int cuteafd_rdma_rc_endpoint_try_poll(void) { return 0; }
int cuteafd_set_expert_hidden(unsigned hidden) { (void)hidden; return 0; }
"#).unwrap();
        std::fs::write(&kernels_source, format!(r#"
#include <stdint.h>
#include <string.h>
struct Info {{ char name[128]; uint32_t pointers, scalars; char kinds[16]; }};
static const char *names[] = {{{names}}};
static const unsigned pointers[] = {{{pointers}}}, scalars[] = {{{scalars}}};
uint32_t cuteafd_kernels_program_count(void) {{ return 18; }}
int32_t cuteafd_kernels_program_info(uint32_t i, struct Info *p) {{
  if (i >= 18) return 1;
  memset(p, 0, sizeof(*p)); strcpy(p->name, names[i]);
  p->pointers = pointers[i]; p->scalars = scalars[i]; memset(p->kinds, 'i', scalars[i]); return 0;
}}
int32_t cuteafd_kernels_program_load(uint32_t i) {{ (void)i; return 0; }}
int32_t cuteafd_kernels_program_launch(uint32_t i, void *const *p, const uint64_t *s, void *stream) {{
  (void)i; (void)p; (void)s; (void)stream; return 0;
}}
"#)).unwrap();
        for (src, out) in [(&native_source, &shared), (&kernels_source, &kernels)] {
            let output = std::process::Command::new("cc").args(["-shared", "-fPIC"])
                .arg(src).arg("-o").arg(out).output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        }
        std::fs::write(&manifest, serde_json::to_vec(&serde_json::json!({"programs":entries})).unwrap()).unwrap();
        // SAFETY: this test compiles the library above; its table functions only
        // read static CPU data and no CUDA entry point is invoked.
        let library = unsafe { NativeLibrary::load(&shared).unwrap() };
        let loaded = library.programs().unwrap().with_manifest(&manifest).unwrap();
        assert_eq!(loaded.names().count(), 18);
        let missing = "expert_reply_native_h4096_1";
        assert!(!loaded.contains(missing));
        assert!(admit_reply_export(Default::default(), cuteafd_core::SparkReplyFormat::Fp8,
            missing, loaded.contains(missing)).is_ok());
        for formats in [
            cuteafd_core::spark_reply::SparkReplyFormats { prefill: Some(cuteafd_core::SparkReplyFormat::Fp8), decode: None },
            cuteafd_core::spark_reply::SparkReplyFormats { prefill: None, decode: Some(cuteafd_core::SparkReplyFormat::Fp8) },
        ] {
            let error = admit_reply_export(formats, cuteafd_core::SparkReplyFormat::Fp8,
                missing, loaded.contains(missing)).unwrap_err();
            assert_eq!(error.export, missing);
            assert!(error.to_string().contains("release builds include"));
        }

        drop(loaded);
        for entry in &mut entries { entry["geometry"]["reply_format"] = 99.into(); }
        std::fs::write(&manifest, serde_json::to_vec(&serde_json::json!({"programs":entries})).unwrap()).unwrap();
        assert!(library.programs().unwrap().with_manifest(&manifest).is_err());
        drop(library);
    }

    /// A compiled stand-in for the split native + kernel DSOs. The kernel DSO remembers the last index loaded and launched.
    struct RecordMock {
        _directory: tempfile::TempDir,
        shared: std::path::PathBuf,
        kernels_path: std::path::PathBuf,
        manifest: std::path::PathBuf,
        names: Vec<String>,
    }

    impl RecordMock {
        fn new(entries: &[serde_json::Value]) -> Self { Self::build(entries).unwrap() }

        /// Refuses more scalar kinds than the native table can hold, before it creates or compiles anything.
        fn build(entries: &[serde_json::Value]) -> Result<Self> {
            let kinds = entries.iter().map(|e| {
                let kinds: String = e["scalars"].as_array().into_iter().flatten().map(|scalar| match scalar["type"].as_str() {
                    Some("int32") => 'i', Some("int64") => 'l', Some("float32") => 'f', other => panic!("scalar type {other:?}"),
                }).collect();
                ensure!(kinds.len() <= 16, "{} has {} scalar kinds; the native table holds 16", e["name"], kinds.len());
                Ok(kinds)
            }).collect::<Result<Vec<_>>>()?;
            let parent = std::path::PathBuf::from(std::env::var_os("TMPDIR").expect("test TMPDIR"));
            let directory = tempfile::tempdir_in(parent).unwrap();
            let (native_source, shared) = (directory.path().join("mock_native.c"), directory.path().join("mock.so"));
            let (kernels_source, kernels_path) = (
                directory.path().join("mock_kernels.c"),
                directory.path().join("libcuteafd_kernels.so"),
            );
            let manifest = directory.path().join("PROGRAMS.json");
            let names: Vec<String> = entries.iter().map(|e| e["name"].as_str().unwrap().to_owned()).collect();
            for name in &names {
                ensure!(name.len() < PROGRAM_NAME_MAX, "{name} is {} bytes; the native table holds {} bytes + NUL",
                    name.len(), PROGRAM_NAME_MAX - 1);
            }
            let list = names.iter().map(|name| format!("\"{name}\"")).collect::<Vec<_>>().join(",");
            let pointers = entries.iter().map(|e| e["pointers"].as_array().unwrap().len().to_string()).collect::<Vec<_>>().join(",");
            let scalars = kinds.iter().map(|kinds| kinds.len().to_string()).collect::<Vec<_>>().join(",");
            let kinds = kinds.iter().map(|kinds| format!("\"{kinds}\"")).collect::<Vec<_>>().join(",");
            std::fs::write(&native_source, r#"
#include <stdint.h>
static int sms = 170;
int cuteafd_rdma_rc_endpoint_try_poll(void) { return 0; }
int cuteafd_set_expert_hidden(unsigned hidden) { (void)hidden; return 0; }
int32_t cuteafd_sm_count(void) { return sms; } /* the current card, 170 SMs unless a test changes it */
void mock_sms(int count) { sms = count; }
"#).unwrap();
            std::fs::write(&kernels_source, format!(r#"
#include <stdint.h>
#include <string.h>
struct Info {{ char name[128]; uint32_t pointers, scalars; char kinds[16]; }};
static const char *names[] = {{{list}}};
static const char *kinds[] = {{{kinds}}};
static const unsigned pointers[] = {{{pointers}}}, scalars[] = {{{scalars}}};
static int loaded = -1, launched = -1, fail = 0;
static uintptr_t qwen4moe_slots[14];
uintptr_t mock_qwen4moe_slot(unsigned i) {{ return qwen4moe_slots[i]; }}
uint32_t cuteafd_kernels_program_count(void) {{ return {count}; }}
int32_t cuteafd_kernels_program_info(uint32_t i, struct Info *p) {{
  memset(p, 0, sizeof(*p)); strcpy(p->name, names[i]); memcpy(p->kinds, kinds[i], scalars[i]);
  p->pointers = pointers[i]; p->scalars = scalars[i]; return 0;
}}
int32_t cuteafd_kernels_program_load(uint32_t i) {{ loaded = (int)i; return fail; }}
int32_t cuteafd_kernels_program_launch(uint32_t i, void *const *p, const uint64_t *s, void *stream) {{
  if (!strncmp(names[i], "qwen4moe_fp8_", 13)) {{
    for (int n = 0; n < 12; n++) qwen4moe_slots[n] = (uintptr_t)p[n];
    qwen4moe_slots[12] = s[0]; qwen4moe_slots[13] = (uintptr_t)stream;
  }}
  launched = (int)i; return fail;
}}
int mock_loaded(void) {{ return loaded; }}
int mock_launched(void) {{ return launched; }}
void mock_fail(int status) {{ fail = status; }}
"#, count = names.len())).unwrap();
            for (src, out) in [(&native_source, &shared), (&kernels_source, &kernels_path)] {
                let output = std::process::Command::new("cc").args(["-shared", "-fPIC"])
                    .arg(src).arg("-o").arg(out).output().unwrap();
                assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            }
            std::fs::write(&manifest, serde_json::to_vec(&serde_json::json!({"programs": entries})).unwrap()).unwrap();
            Ok(Self { _directory: directory, shared, kernels_path, manifest, names })
        }

        fn library(&self) -> NativeLibrary {
            // SAFETY: the libraries above only read and write their own static CPU data.
            unsafe { NativeLibrary::load(&self.shared).unwrap() }
        }

        fn kernels(&self, library: &NativeLibrary) -> Arc<ProgramLibrary> {
            library.open_and_pin_kernel_library(&self.kernels_path).unwrap()
        }

        fn last(&self, library: &NativeLibrary, which: &[u8]) -> String {
            let kernels = self.kernels(library);
            // SAFETY: a no-argument function of the mock kernel library above.
            let index = unsafe { (*kernels.raw_library().get::<unsafe extern "C" fn() -> i32>(which).unwrap())() };
            self.names[usize::try_from(index).unwrap()].clone()
        }

        fn set(&self, library: &NativeLibrary, which: &[u8], value: i32) {
            if which == b"mock_sms" {
                // SAFETY: a setter of the mock native library above.
                unsafe { (*library.lib.get::<unsafe extern "C" fn(i32)>(which).unwrap())(value) };
            } else {
                let kernels = self.kernels(library);
                // SAFETY: a setter of the mock kernel library above.
                unsafe { (*kernels.raw_library().get::<unsafe extern "C" fn(i32)>(which).unwrap())(value) };
            }
        }
    }

    // Check the native index actually loaded, independently of the reader's scratch size.
    fn check_inkling_local_readers(mock: &RecordMock, library: &NativeLibrary, programs: &Programs<'_>,
        format: cuteafd_core::GqaRowServingLayout, present: bool) -> Result<()> {
        use crate::inkling2::{Attention, Kind::Local, Route::{Decode, Prefill}};
        use cuteafd_core::GqaRowServingLayout::{Fp8, I8};
        let tag = match format { Fp8 => "fp8", I8 => "i8", _ => unreachable!() };
        for (route, label, rows) in [(Decode, "decode", 64), (Decode, "decode", 128), (Prefill, "prefill", 4096)] {
            for (family, parts, suffix) in [("inkling2", 1, ""), ("inkling2", 2, "_tp2"), ("inkling2_mini", 1, "")] {
                let name = format!("{family}_local_attention_{label}_{tag}_v2_m{rows}{suffix}");
                let result = if family == "inkling2" {
                    Attention::load_rank_rows(programs, Local, route, format, parts, rows).map(|r| r.scratch_bytes())
                } else {
                    crate::inkling2_mini::Attention::load_rows(programs, Local, route, format, rows).map(|r| r.scratch_bytes())
                };
                if present {
                    assert_eq!(result?, 1024);
                    assert_eq!(mock.last(library, b"mock_loaded"), name);
                } else {
                    assert!(programs.spec_optional(&name)?.is_none());
                    let error = result.unwrap_err();
                    assert!(error.to_string().contains(&name), "{name}: {error:#}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn inkling_batch24_local_readers_require_matching_native_exports() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout::{Fp8, I8};
        use serde_json::{Value, json};

        // Batch 24 c3ae89005834, share/PROGRAMS.json (i8 local readers and FP8 packers)
        // and the entire share/PROGRAMS.spark.json. The SM121 worker has no Inkling programs.
        let roles: Value = serde_json::from_str(include_str!("../../tests/fixtures/inkling_ring_batch24.json"))?;
        let coordinator = roles["sm120"].as_array().unwrap();
        let worker = roles["sm121"].as_array().unwrap();
        assert_eq!((coordinator.len(), worker.len()), (15, 10));
        let dev: Vec<Value> = serde_json::from_str(include_str!("../../tests/fixtures/inkling_fp8_ring_sm120.json"))?;
        let readers: Vec<_> = dev.iter().map(|e| e["name"].as_str().unwrap().to_owned())
            .filter(|name| name.contains("_local_attention_")).collect();
        assert_eq!(readers.len(), 9);
        for (entries, has_i8) in [(coordinator, true), (worker, false)] {
            let mock = RecordMock::new(entries);
            let library = mock.library();
            let programs = library.programs()?.with_manifest(&mock.manifest)?;
            check_inkling_local_readers(&mock, &library, &programs, I8, has_i8)?;
            check_inkling_local_readers(&mock, &library, &programs, Fp8, false)?;
            let error = library.programs()?.with_selected_manifest_value(json!({"programs": entries}), &readers)
                .err().expect("missing FP8 readers selected");
            assert!(error.to_string().contains("active program missing"), "{error:#}");
            if has_i8 {
                // Same table size and FP8 packers. Swapping a single real reader
                // must fail before loading, even when the other eight still match.
                for reader in &readers {
                    let mut swapped = coordinator.clone();
                    let slot = swapped.iter_mut().find(|e| e["name"] == reader.replace("_fp8_", "_i8_")).unwrap();
                    *slot = dev.iter().find(|e| e["name"] == *reader).unwrap().clone();
                    let error = library.programs()?.with_manifest_value(json!({"programs": swapped}))
                        .err().expect("manifest-only FP8 reader accepted");
                    assert!(error.to_string().contains(reader), "{error:#}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn inkling_fp8_ring_binds_compiled_records_and_rejects_corrupt_operands() -> Result<()> {
        use crate::inkling2::{Attention, Kind::Local, Route::Decode, producers::{self, Precision}};
        use crate::inkling2_mini as mini;
        use cuteafd_core::GqaRowServingLayout::Fp8;
        use serde_json::{Value, json};

        // Exact records from the SM120 development role used for #524 restores.
        // RecordMock exposes the native descriptor table and records loads without a GPU.
        let entries: Vec<Value> = serde_json::from_str(include_str!(
            "../../tests/fixtures/inkling_fp8_ring_sm120.json"))?;
        assert_eq!(entries.len(), 15);
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        let programs = library.programs()?.with_manifest(&mock.manifest)?;
        for precision in [Precision::Bf16, Precision::F32] {
            for parts in [1, 2] {
                let op = producers::Op::KvPack { precision, format: Fp8 };
                producers::Producer::load_rank(&programs, op, parts)?;
                assert_eq!(mock.last(&library, b"mock_loaded"), op.rank_name(parts)?);
            }
            let op = mini::producers::Op::KvPack { precision, format: Fp8 };
            mini::producers::Producer::load(&programs, op)?;
            assert_eq!(mock.last(&library, b"mock_loaded"), op.name()?);
        }
        check_inkling_local_readers(&mock, &library, &programs, Fp8, true)?;

        for entry in &entries {
            let name = entry["name"].as_str().unwrap();
            let mut bad = entry.clone();
            for field in ["/geometry/cache_abi", "/geometry/record_bytes", "/geometry/scale_offset",
                "/params/kv_format", "/capacity_rows", "/pointers/1/dtype", "/pointers/2/role",
                "/pointers/2/shape", "/scalars/0/type", "/scratch_bytes_at_capacity"] {
                *bad.pointer_mut(field).unwrap() = Value::Null;
                assert!(crate::inkling2::records::validate_entry(name, &bad).is_err(), "{name} accepted {field}");
                bad = entry.clone();
            }
        }
        // An invalid candidate must fail on selection without poisoning another family.
        let mut bad = entries;
        let broken = "inkling2_local_attention_decode_fp8_v2_m64_tp2";
        let entry = bad.iter_mut().find(|e| e["name"] == broken).unwrap();
        entry["pointers"][2]["shape"] = "[rings*1088,2112]".into();
        let programs = library.programs()?.with_manifest_value(json!({"programs": bad}))?;
        assert!(programs.spec(broken).is_err());
        assert!(Attention::load_rank_rows(&programs, Local, Decode, Fp8, 2, 64).is_err());
        mini::Attention::load_rows(&programs, Local, Decode, Fp8, 64)?;
        Ok(())
    }

    #[test]
    fn qwen4moe_record_binds_only_the_verified_physical_export() -> Result<()> {
        use crate::qwen4_moe::Declaration;
        let entry: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/qwen4moe_sm120_r64_u1_n205.json"))?;
        let g = &entry["geometry"];
        let make = |arch, receipt| Declaration::from_receipt(arch, &g["rank_geometry"],
            receipt, g["object_sha256"].as_str().unwrap(), 2_572_880);
        let sha = g["receipt_sha256"].as_str().unwrap();
        let decl = make(120, sha)?;
        assert_eq!(decl.record(), entry);
        let mock = RecordMock::new(std::slice::from_ref(&entry));
        let library = mock.library();
        assert!(decl.bind(&library.programs()?).is_err());
        let programs = library.programs()?.with_manifest(&mock.manifest)?;
        assert!(make(121, sha)?.bind(&programs).is_err());
        assert!(make(120, g["object_sha256"].as_str().unwrap())?.bind(&programs).is_err());
        for (field, value) in [("/pointers/2/dtype", serde_json::json!("float32")),
            ("/pointers/3/shape", serde_json::json!("[512]")), ("/pointers/4/name", serde_json::json!("up")),
            ("/pointers/10/role", serde_json::json!("in")), ("/scalars/0/type", serde_json::json!("int64")),
            ("/capacity_rows", serde_json::json!(63)), ("/scratch_bytes_at_capacity/scratch", serde_json::json!(1)),
            ("/geometry/rank_geometry/owned_units", serde_json::json!(206)),
            ("/geometry/rank_geometry/activation", serde_json::json!("static")),
            ("/geometry/object_sha256", serde_json::json!(sha))] {
            let mut wrong = entry.clone();
            *wrong.pointer_mut(field).unwrap() = value;
            let programs = library.programs()?.with_manifest_value(serde_json::json!({"programs":[wrong]}))?;
            assert!(decl.bind(&programs).is_err(), "accepted {field}");
        }
        let mock_kernels = mock.kernels(&library);
        // SAFETY: this CPU table returns its last load index without dereferencing operands.
        assert_eq!(unsafe { mock_kernels.raw_library().get::<unsafe extern "C" fn() -> i32>(b"mock_loaded")?() }, -1);
        let mut extended = entry.clone();
        extended["pointers"][0]["description"] = "model input".into();
        extended["scalars"][0]["description"] = "runtime rows".into();
        extended["geometry"]["rank_geometry"]["description"] = "compact expert rank".into();
        let extended = library.programs()?.with_manifest_value(serde_json::json!({"programs":[extended]}))?;
        decl.bind(&extended)?;
        let kernel = decl.bind(&programs)?;
        assert_eq!(mock.last(&library, b"mock_loaded"), decl.name());
        let mut addresses = [0u128; 13];
        let slots: Vec<_> = addresses.iter_mut().map(|a| std::ptr::from_mut(a).cast::<c_void>()).collect();
        let operands = crate::qwen4_moe::Operands {
            x: slots[0].cast(), ids: slots[1].cast(), weights: slots[2].cast(), first_unit: slots[3].cast(),
            gate: slots[4].cast(), gate_scale: slots[5].cast(), up: slots[6].cast(), up_scale: slots[7].cast(),
            down: slots[8].cast(), down_scale: slots[9].cast(), out: slots[10].cast(), scratch: slots[11].cast(),
        };
        // SAFETY: the repository's CPU table copies opaque slots, never dereferences a buffer or stream.
        unsafe {
            for rows in [-1, 0, 65] { assert!(kernel.launch(&operands, rows, slots[12]).is_err()); }
            assert_eq!(mock_kernels.raw_library().get::<unsafe extern "C" fn() -> i32>(b"mock_launched")?(), -1);
            let seen = mock_kernels.raw_library().get::<unsafe extern "C" fn(u32) -> usize>(b"mock_qwen4moe_slot")?;
            for rows in [1, 64] {
                kernel.launch(&operands, rows, slots[12])?;
                for (i, &ptr) in slots[..12].iter().enumerate() { assert_eq!(seen(i as u32), ptr as usize); }
                assert_eq!(seen(12), rows as usize);
                assert_eq!(seen(13), slots[12] as usize);
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4moe_selection_finds_the_linked_program_by_rank_geometry() -> Result<()> {
        use crate::qwen4_moe::select;
        let entry: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/qwen4moe_sm120_r64_u1_n205.json"))?;
        let mock = RecordMock::new(std::slice::from_ref(&entry));
        let library = mock.library();
        let programs = library.programs()?.with_manifest(&mock.manifest)?;
        assert_eq!(select(&programs, 120, 64, 1, 205)?.1, 2_572_880);
        for (arch, capacity, units, owned) in [(121, 64, 1, 205), (120, 128, 1, 205), (120, 64, 2, 205), (120, 64, 1, 204)] {
            assert!(select(&programs, arch, capacity, units, owned).is_err(), "selected SM{arch} r{capacity} u{units} n{owned}");
        }
        assert!(select(&library.programs()?, 120, 64, 1, 205).is_err());
        Ok(())
    }

    /// What planning selects from this raw manifest for one record, with FP8 precision.
    fn choose(raw: &serde_json::Value, family: &str, record: cuteafd_core::MlaKvLayout) -> std::result::Result<
        cuteafd_core::coordinator_programs::launch::SelectedManifest, cuteafd_core::coordinator_programs::launch::LaunchProgramsError> {
        use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, RawManifest};
        launch_manifest(&RawManifest::from_manifest_bytes(&serde_json::to_vec(raw).unwrap())?,
            LaunchPrograms { family, record, precision: cuteafd_core::attention::AttentionPrecision::Fp8 })
    }

    const RECORD_BASES: [&str; 9] = ["glmf_mla_producer_m64", "glmf2_mla_producer_m4096", "glmf_sparse_mla_decode_m64",
        "glmf_sparse_mla_decode_m128", "glmf2_sparse_mla_decode_m64", "glmf_sparse_mla_prefill_m4096",
        "glmf_sparse_mla_partial_h32_s4_m64", "glmf_stage_rank_norm_m128", "glmf_paged_staging_gather_kv"];

    fn record_export(base: &str, record: cuteafd_core::MlaKvLayout) -> String {
        let tag = cuteafd_core::MlaKvLayout::fp8_base_program_suffix(record, false);
        match base.rsplit_once("_m") {
            Some((stem, rows)) if rows.bytes().all(|b| b.is_ascii_digit()) => format!("{stem}{tag}_m{rows}"),
            _ => format!("{base}{tag}"),
        }
    }

    /// Every record of [`RECORD_BASES`], FP8's `_bf16` readers, and programs no record changes. Each
    /// entry has its own scratch, including per card, so a mix-up is visible.
    fn record_entries() -> Vec<serde_json::Value> {
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4, I8};
        use serde_json::json;
        let mut out = Vec::new();
        let mut push = |name: String, mut geometry: serde_json::Value| {
            let id = 1000 * (out.len() as u64 + 1);
            let mut entry = json!({"name": name, "pointers": [{"name": "p"}], "capacity_rows": 64,
                "scratch_bytes_at_capacity": {"scratch": id}});
            if name.contains("sparse_mla_decode") {
                geometry["attention_plan_capacity_rows"] = 64.into();
                geometry["attention_plan_scratch"] = json!([{"rows_cap": 8, "scratch": id + 1}, {"rows_cap": 64, "scratch": id + 2}]);
                entry["card_plans"] = [(170, id + 3), (188, id + 4)].iter().map(|(sms, scratch)| {
                    let mut geometry = geometry.clone();
                    geometry["attention_plan_scratch"] = json!([{"rows_cap": 8, "scratch": scratch + 10}, {"rows_cap": 64, "scratch": scratch + 20}]);
                    json!({"sm_count": sms, "geometry": geometry, "scratch_bytes_at_capacity": {"scratch": scratch}})
                }).collect();
            }
            entry["geometry"] = geometry;
            out.push(entry);
        };
        for base in RECORD_BASES {
            for record in [Fp8, I8, Bf16, I4] {
                let bytes = record.nope_record_bytes();
                push(record_export(base, record), if base.contains("gather_kv") {
                    json!({"row_bytes": bytes, "page_rows": 64, "page_bytes": bytes * 64})
                } else if record == Fp8 { json!({"record_bytes": bytes}) }
                else { json!({"kv_cache": record.program_tag(), "record_bytes": bytes}) });
            }
            if cuteafd_core::attention::sparse_mla_precision_stem(base).is_some() {
                push(format!("{base}_bf16"), json!({"attention_precision": "bf16"}));
            }
        }
        for other in ["glmf_kda_m64", "glm_sparse_mla_decode_kvi8_m64", "mimo_full_attention_kvint8_decode_m64"] {
            push(other.into(), json!({}));
        }
        push("glm_sparse_mla_decode_m64_bf16".into(), json!({"attention_precision": "bf16"}));
        out
    }

    #[test]
    fn a_selected_record_runs_only_its_own_exports_under_normal_names() {
        use cuteafd_core::coordinator_programs::{mla_record::EXPORT_NAME, AttentionReductionPlan};
        use cuteafd_core::MlaKvLayout::{Bf16, I4, I8};
        let entries = record_entries();
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        let load = || library.programs().unwrap().with_manifest_for_sms(&mock.manifest, 170).unwrap();
        let raw = serde_json::json!({"programs": entries});
        for record in [Bf16, I8, I4] {
            let selected = choose(&raw, "glm5_flash", record).unwrap();
            let programs = load().with_mla_record(&selected, &raw).unwrap();
            // Planning picks the same exports, with the same scratch, as the loaded programs.
            let planned = selected.for_card(170).unwrap();
            let mut plan_names = std::collections::BTreeMap::new();
            for entry in planned.manifest()["programs"].as_array().unwrap() {
                let name = entry["name"].as_str().unwrap();
                plan_names.insert(name, entry[EXPORT_NAME].as_str().unwrap_or(name));
                assert_eq!(programs.spec_for_sms(name, 170).unwrap().scratch["scratch"],
                    entry["scratch_bytes_at_capacity"]["scratch"], "{name}");
            }
            let loaded: std::collections::BTreeMap<_, _> =
                programs.names().map(|name| (name, programs.export_name(name).unwrap())).collect();
            assert_eq!(loaded, plan_names, "{record}");
            assert!(programs.card_specs.keys().all(|name| programs.contains(name)));

            for base in RECORD_BASES {
                let export = record_export(base, record);
                // The native table runs the export itself, through both launch paths.
                let program = programs.program(base, &["p"]).unwrap();
                assert_eq!((program.spec().name.as_str(), mock.last(&library, b"mock_loaded")), (export.as_str(), export.clone()));
                // SAFETY: the mock ignores its pointers.
                unsafe { program.launch(&[std::ptr::null_mut()], &[], std::ptr::null_mut()).unwrap() };
                assert_eq!(mock.last(&library, b"mock_launched"), export);
                let bound = programs.bound(base, &["p"]).unwrap();
                assert_eq!(bound.spec.name, export);
                // SAFETY: the mock ignores its pointers.
                unsafe { bound.launch(&[std::ptr::null_mut()], &[], std::ptr::null_mut()).unwrap() };
                assert_eq!(mock.last(&library, b"mock_launched"), export);
                assert!(!programs.contains(&export) && !programs.contains(&format!("{base}_bf16")), "{export}");
                for sms in [170, 188] { assert_eq!(programs.spec_for_sms(base, sms).unwrap().name, export); }
            }
            assert!(!programs.contains("glm_sparse_mla_decode_m64_bf16"));
            let loaded = std::cell::RefCell::new(Vec::new());
            programs.load_matching(|name| { loaded.borrow_mut().push(name.to_owned()); true }).unwrap();
            assert!(loaded.borrow().iter().all(|name| !name.contains("_kvi4_") || record == I4));

            // The attention plan finds programs and both card specs by their normal name.
            let plan = AttentionReductionPlan::new(64, None, Some(8)).unwrap();
            let export = record_export("glmf_sparse_mla_decode_m64", record);
            let id = entries.iter().find(|e| e["name"] == export.as_str()).unwrap()["scratch_bytes_at_capacity"]["scratch"].as_u64().unwrap();
            let programs = programs.with_attention_plan(plan, |name| name == "glmf_sparse_mla_decode_m64").unwrap();
            assert_eq!(programs.programs["glmf_sparse_mla_decode_m64"].spec.scratch["scratch"], id + 13);
            for (sms, card) in [(170, 3), (188, 4)] {
                assert_eq!(programs.spec_for_sms("glmf_sparse_mla_decode_m64", sms).unwrap().scratch["scratch"], id + card + 10);
            }
            assert_eq!(programs.programs["glmf_sparse_mla_decode_m128"].spec.name, record_export("glmf_sparse_mla_decode_m128", record));
        }
    }

    #[test]
    fn errors_after_a_selection_name_the_real_export() {
        let mock = RecordMock::new(&record_entries());
        let library = mock.library();
        let raw = serde_json::json!({"programs": record_entries()});
        let programs = library.programs().unwrap().with_manifest_for_sms(&mock.manifest, 170).unwrap()
            .with_mla_record(&choose(&raw, "glm5_flash", cuteafd_core::MlaKvLayout::I8).unwrap(), &raw).unwrap();
        let (normal, export) = ("glmf_mla_producer_m64", "glmf_mla_producer_kvi8_m64");
        for pointers in [&["wrong"][..], &["p", "p"]] {
            let error = format!("{:#}", programs.program(normal, pointers).err().unwrap());
            assert!(error.contains(export), "{error}");
        }
        mock.set(&library, b"mock_fail", -7);
        for error in [programs.program(normal, &["p"]).err().unwrap(),
            programs.load_matching(|name| name == normal).unwrap_err()] {
            assert!(format!("{error:#}").contains(export), "{error:#}");
        }
    }

    #[test]
    fn fp8_selection_changes_no_program_and_every_launch_selects_once() {
        use cuteafd_core::{attention::AttentionPrecision, MlaKvLayout::{self, Fp8, I8}, PhysicalKvLayout};
        let mock = RecordMock::new(&record_entries());
        let library = mock.library();
        let load = || library.programs().unwrap().with_manifest_for_sms(&mock.manifest, 170).unwrap();
        let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(&mock.manifest).unwrap()).unwrap();
        let select = |family: &str, record| choose(&raw, family, record).unwrap();
        let state = |programs: &Programs<'_>| {
            let mut out: Vec<_> = programs.programs.iter().map(|(name, entry)| format!("{name} {} {:?}", entry.index, entry.spec))
                .chain(programs.card_specs.iter().map(|(name, specs)| format!("{name} {specs:?}"))).collect();
            out.sort();
            out
        };
        for family in ["glm5_flash", "glm5", "deepseek_v4", "mimo_v2"] {
            assert_eq!(state(&load()), state(&load().with_mla_record(&choose(&raw, family, Fp8).unwrap(), &raw).unwrap()), "{family}");
        }
        // FP8 then chooses its precision as before.
        for precision in [AttentionPrecision::Bf16, AttentionPrecision::Fp8] {
            let keep = |name: &str| name.starts_with("glmf_sparse_mla_decode_m") || name.starts_with("glmf2_sparse_mla_decode_m")
                || name.starts_with("glmf_sparse_mla_partial_");
            let before = load().with_sparse_mla_precision(precision, keep).unwrap();
            let after = load().with_mla_record(&select("glm5_flash", Fp8), &raw).unwrap().with_sparse_mla_precision(precision, keep).unwrap();
            assert_eq!(state(&before), state(&after), "{precision}");
        }
        for first in [Fp8, I8] {
            for second in [Fp8, MlaKvLayout::Bf16, I8, MlaKvLayout::I4] {
                let error = load().with_mla_record(&select("glm5_flash", first), &raw).unwrap()
                    .with_mla_record(&select("glm5_flash", second), &raw).err().unwrap();
                assert!(error.to_string().contains("already selected"), "{first} {second}: {error}");
            }
        }
        // Planning gives a selection only for a record the family has. Only Flash's record is tracked, so
        // only Flash refuses a second one.
        for family in ["glm5_flash", "glm5", "deepseek_v4"] {
            let flash = family == "glm5_flash";
            for record in MlaKvLayout::ALL.iter().copied() {
                let allowed = record == Fp8 || (flash && [MlaKvLayout::Bf16, I8, MlaKvLayout::I4].contains(&record));
                assert_eq!(choose(&raw, family, record).is_ok(), allowed, "{family} {record}");
            }
            let twice = load().with_mla_record(&select(family, Fp8), &raw).unwrap().with_mla_record(&select(family, Fp8), &raw);
            assert_eq!(twice.err().map(|e| e.to_string()), flash.then(|| "the launch's MLA record was already selected".to_owned()), "{family}");
        }
        // The record comes before precision, FP8 included; other families' FP8 stays a no-op.
        for precision in [AttentionPrecision::Bf16, AttentionPrecision::Fp8] {
            let chosen = || load().with_sparse_mla_precision(precision, |name| name == "glmf_sparse_mla_decode_m64").unwrap();
            for record in [Fp8, I8] {
                let error = chosen().with_mla_record(&select("glm5_flash", record), &raw).err().unwrap();
                assert!(error.to_string().contains("before its attention precision"), "{precision} {record}: {error}");
            }
            assert_eq!(state(&chosen()), state(&chosen().with_mla_record(&select("glm5", Fp8), &raw).unwrap()));
        }
        for precision in [AttentionPrecision::Bf16, AttentionPrecision::Fp8] {
            let error = load().with_mla_record(&select("glm5_flash", I8), &raw).unwrap().with_sparse_mla_precision(precision, |_| true).err().unwrap();
            assert!(error.to_string().contains("precision selection does not apply"), "{error}");
        }
    }

    #[test]
    fn pmul1x_active_lane_selects_whole_schedule_pairs() {
        use crate::pmul1x::{Role, Schedule};
        for role in [Role::Rtx, Role::Spark] {
            let [decode, prefill, segments] = Schedule::ALL.map(|s| s.names(role));
            let other = Schedule::Segments.names(if role == Role::Rtx { Role::Spark } else { Role::Rtx });
            let core = HashSet::from([decode[0].as_str(), decode[1].as_str(),
                prefill[0].as_str(), prefill[1].as_str(), "kimi_k3_attention"]);
            assert!(validate_pmul1x_selection(role, &core).is_ok());
            let mut all = core.clone();
            all.extend(segments.iter().map(String::as_str));
            assert!(validate_pmul1x_selection(role, &all).is_ok());
            for name in decode.iter().chain(prefill.iter()).chain(segments.iter()) {
                let mut missing = all.clone();
                missing.remove(name.as_str());
                assert!(validate_pmul1x_selection(role, &missing).is_err(), "{name}");
            }
            let mut no_prefill = all.clone();
            for name in &prefill { no_prefill.remove(name.as_str()); }
            assert!(validate_pmul1x_selection(role, &no_prefill).is_err());
            let mut mixed = core.clone();
            mixed.extend(other.iter().map(String::as_str));
            assert!(validate_pmul1x_selection(role, &mixed).is_err());
            all.insert("kimi_pmul1x_k1p5_unknown");
            assert!(validate_pmul1x_selection(role, &all).is_err());
        }
    }

    #[test]
    fn selected_union_attach_keeps_native_indices_and_refuses_inactive_lookup() {
        let path = cuteafd_core::paths::placement_inputs_manifest().expect("published placement inputs path");
        let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let entries = raw["programs"].as_array().unwrap();
        // The producer has one static scalar, no card plans, and no unrelated
        // selected contract. Use the actual published native program table.
        let name = "ernie55f_mhc_head";
        let selected = vec![name.to_owned()];
        let index = entries.iter().position(|entry| entry["name"] == name).unwrap() as u32;
        let inactive = entries.iter().find(|entry| entry["name"] != name).unwrap()["name"].as_str().unwrap();
        let mock = RecordMock::new(entries);
        let library = mock.library();
        let mut unrelated = raw.clone();
        unrelated["programs"].as_array_mut().unwrap().iter_mut()
            .find(|entry| entry["name"] == inactive).unwrap()["pointers"] = serde_json::Value::Null;
        let active = library.programs().unwrap().with_selected_manifest_value(unrelated, &selected).unwrap();
        assert_eq!(active.names().collect::<Vec<_>>(), [name]);
        assert_eq!(active.programs[name].index, index);
        assert!(active.spec(inactive).is_err());
        assert_eq!(active.load_matching(|_| true).unwrap(), (1, 0));
        assert_eq!(mock.last(&library, b"mock_loaded"), name);
        let mut mismatched = raw.clone();
        mismatched["programs"].as_array_mut().unwrap().iter_mut()
            .find(|entry| entry["name"] == name).unwrap()["scalars"][0]["type"] = "float32".into();
        assert!(library.programs().unwrap().with_selected_manifest_value(mismatched, &selected).is_err());
        let mut bad = raw.clone();
        bad["programs"].as_array_mut().unwrap().iter_mut()
            .find(|entry| entry["name"] == name).unwrap()["pointers"] = serde_json::Value::Null;
        assert!(library.programs().unwrap().with_selected_manifest_value(bad, &selected).is_err());
        let mut missing = raw.clone();
        missing["programs"].as_array_mut().unwrap().pop();
        assert!(library.programs().unwrap().with_selected_manifest_value(missing, &selected).is_err());
        assert!(library.programs().unwrap().with_selected_manifest_value(raw, &["absent".into()]).is_err());
    }

    /// A loaded set's programs, with their native indices, and every card's specs.
    fn launch_state(programs: &Programs<'_>) -> Vec<String> {
        let mut out: Vec<_> = programs.programs.iter().map(|(name, entry)| format!("{name} {} {:?}", entry.index, sorted(&entry.spec)))
            .chain(programs.card_specs.iter().map(|(name, specs)| format!("{name} {:?}", specs.each_ref().map(sorted)))).collect();
        out.sort();
        out
    }

    /// Every field, by name, so that a new one doesn't compile until it is compared.
    fn sorted(spec: &ProgramSpec) -> (&str, &[String], &[u8], std::collections::BTreeMap<&String, &u64>, u32, &serde_json::Value) {
        let ProgramSpec { name, pointers, scalar_kinds, scratch, capacity_rows, geometry } = spec;
        (name, pointers, scalar_kinds, scratch.iter().collect(), *capacity_rows, geometry)
    }

    fn selected(path: &Path, launch: cuteafd_core::coordinator_programs::launch::LaunchPrograms<'_>)
        -> cuteafd_core::coordinator_programs::launch::SelectedManifest {
        use cuteafd_core::coordinator_programs::launch::{launch_manifest, RawManifest};
        launch_manifest(&RawManifest::from_manifest_bytes(&std::fs::read(path).unwrap()).unwrap(), launch).unwrap()
    }

    /// `found`'s fields that differ from `expected`, with the values found. Each field is named, so that
    /// a new one doesn't compile until it is compared.
    fn spec_differences(found: &ProgramSpec, expected: &ProgramSpec) -> Vec<String> {
        let ProgramSpec { name, pointers, scalar_kinds, scratch, capacity_rows, geometry } = found;
        let scratch_found: std::collections::BTreeMap<_, _> = scratch.iter().collect();
        [(*name != expected.name, format!("name {name}")),
            (*pointers != expected.pointers, format!("pointers {pointers:?}")),
            (*scalar_kinds != expected.scalar_kinds, format!("scalar kinds {:?}", String::from_utf8_lossy(scalar_kinds))),
            (*scratch != expected.scratch, format!("scratch {scratch_found:?}")),
            (*capacity_rows != expected.capacity_rows, format!("capacity {capacity_rows}")),
            (*geometry != expected.geometry, format!("geometry {geometry}"))]
            .into_iter().filter_map(|(differs, text)| differs.then_some(text)).collect()
    }

    /// GLM 5.3's route with only a `_bf16` export, against values written by hand. Every field and card has its
    /// own value, and none is a default, so a dropped or mixed-up field can't pass. Both direct and
    /// launch calls must match. Every case runs before the test fails.
    #[test]
    fn a_restored_route_keeps_every_field_of_its_bf16_export() {
        use cuteafd_core::attention::AttentionPrecision::{Bf16, Fp8};
        use cuteafd_core::coordinator_programs::{launch::LaunchPrograms, AttentionReductionPlan};
        use cuteafd_core::MlaKvLayout;
        use serde_json::json;
        const ROUTE: &str = "glm_sparse_mla_decode_m64";
        const EXPORT: &str = "glm_sparse_mla_decode_m64_bf16";
        const INDEX: u32 = 3;
        let other = |name: &str, id: u64, geometry: serde_json::Value| json!({"name": name, "pointers": [{"name": format!("p{id}")}],
            "scalars": [{"type": "int64"}], "capacity_rows": id, "geometry": geometry, "scratch_bytes_at_capacity": {"scratch": id}});
        let entries = [
            other("glm_other_m64", 100, json!({"other": true})),
            other("glm_sparse_mla_decode_m128", 101, json!({"base": true})),
            other("glm_sparse_mla_decode_m128_bf16", 102, json!({"attention_precision": "bf16"})),
            json!({"name": EXPORT, "pointers": [{"name": "q"}, {"name": "kv"}, {"name": "out"}],
                "scalars": [{"type": "int32"}, {"type": "int64"}, {"type": "float32"}], "capacity_rows": 48,
                "scratch_bytes_at_capacity": {"scratch": 9001, "work": 9002},
                "geometry": {"attention_precision": "bf16", "place": "raw", "attention_plan_capacity_rows": 64,
                    "attention_plan_scratch": [{"rows_cap": 8, "scratch": 9011}, {"rows_cap": 64, "scratch": 9012}]},
                "card_plans": [
                    {"sm_count": 170, "scratch_bytes_at_capacity": {"scratch": 1701, "work": 1702},
                        "geometry": {"attention_precision": "bf16", "place": "card 170", "attention_plan_capacity_rows": 64,
                            "attention_plan_scratch": [{"rows_cap": 8, "scratch": 1711}, {"rows_cap": 64, "scratch": 1712}]}},
                    {"sm_count": 188, "scratch_bytes_at_capacity": {"scratch": 1881, "work": 1882},
                        "geometry": {"attention_precision": "bf16", "place": "card 188", "attention_plan_capacity_rows": 64,
                            "attention_plan_scratch": [{"rows_cap": 8, "scratch": 1891}, {"rows_cap": 64, "scratch": 1892}]}}]}),
            other("glmf_other_m64", 104, json!({"other": false})),
        ];
        // Written out again, not read from the entries above. A plan for 8 rows changes only `scratch`.
        let expected = |sms: usize, planned: bool| {
            let (scratch, work, geometry) = match (sms, planned) {
                (170, false) => (1701, 1702, r#"{"attention_precision":"bf16","place":"card 170","attention_plan_capacity_rows":64,"attention_plan_scratch":[{"rows_cap":8,"scratch":1711},{"rows_cap":64,"scratch":1712}]}"#),
                (170, true) => (1711, 1702, r#"{"attention_precision":"bf16","place":"card 170","attention_plan_capacity_rows":64,"attention_plan_scratch":[{"rows_cap":8,"scratch":1711},{"rows_cap":64,"scratch":1712}]}"#),
                (188, false) => (1881, 1882, r#"{"attention_precision":"bf16","place":"card 188","attention_plan_capacity_rows":64,"attention_plan_scratch":[{"rows_cap":8,"scratch":1891},{"rows_cap":64,"scratch":1892}]}"#),
                (188, true) => (1891, 1882, r#"{"attention_precision":"bf16","place":"card 188","attention_plan_capacity_rows":64,"attention_plan_scratch":[{"rows_cap":8,"scratch":1891},{"rows_cap":64,"scratch":1892}]}"#),
                other => panic!("no expected value for {other:?}"),
            };
            ProgramSpec { name: EXPORT.to_owned(), pointers: vec!["q".to_owned(), "kv".to_owned(), "out".to_owned()],
                scalar_kinds: vec![b'i', b'l', b'f'], capacity_rows: 48, geometry: serde_json::from_str(geometry).unwrap(),
                scratch: HashMap::from([("scratch".to_owned(), scratch), ("work".to_owned(), work)]) }
        };
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        let mut failures = Vec::new();
        // The program under `key` and both cards' specs. The program has the current card's values.
        let mut check = |case: &str, programs: &Programs<'_>, key: &str, sms: usize, planned: bool| {
            let mut found = Vec::new();
            match programs.programs.get(key) {
                Some(entry) => {
                    if entry.index != INDEX { found.push(format!("program: index {}", entry.index)); }
                    found.extend(spec_differences(&entry.spec, &expected(sms, planned)).into_iter().map(|text| format!("program: {text}")));
                }
                None => found.push("program: missing".to_owned()),
            }
            for (at, card) in [170, 188].into_iter().enumerate() {
                match programs.card_specs.get(key) {
                    Some(specs) => found.extend(spec_differences(&specs[at], &expected(card, planned)).into_iter()
                        .map(|text| format!("card {card}: {text}"))),
                    None => found.push(format!("card {card}: missing")),
                }
            }
            failures.extend(found.into_iter().map(|text| format!("{case}, {text}")));
        };
        let mut other_failures = Vec::new();
        let keep = |name: &str| name.starts_with("glm_");
        let eight_rows = AttentionReductionPlan::new(64, None, Some(8)).unwrap();
        for sms in [170, 188] {
            mock.set(&library, b"mock_sms", sms as i32);
            let fresh = || library.programs().unwrap();
            check(&format!("{sms} SMs, just attached"), &fresh().with_manifest(&mock.manifest).unwrap(), EXPORT, sms, false);
            for precision in [Bf16, Fp8] {
                let selected = selected(&mock.manifest, LaunchPrograms { family: "glm5", record: MlaKvLayout::Fp8, precision });
                for plan in [None, Some(eight_rows)] {
                    let case = format!("{sms} SMs, {precision}, plan {}", plan.is_some());
                    let old = fresh().with_manifest(&mock.manifest).unwrap().with_sparse_mla_precision(precision, keep).unwrap();
                    let old = match plan { Some(plan) => old.with_attention_plan(plan, keep).unwrap(), None => old };
                    let new = fresh().for_launch(&selected, plan, keep).unwrap();
                    let restored = precision == Bf16;
                    assert!(!old.contains(EXPORT) && !new.contains(EXPORT), "{case}");
                    assert_eq!(old.contains(ROUTE), restored, "{case}");
                    assert_eq!((new.contains(ROUTE), new.card_specs.contains_key(EXPORT)), (restored, false), "{case}");
                    if restored {
                        check(&case, &new, ROUTE, sms, plan.is_some());
                        check(&format!("direct {case}"), &old, ROUTE, sms, plan.is_some());
                        let bound = new.bound(ROUTE, &["q", "kv", "out"]).unwrap();
                        let BoundProgram { _library: own, owner, index, spec } = &bound;
                        // SAFETY: only the symbol's address is read from the pinned kernel library.
                        let kernels_launch = unsafe {
                            *mock.kernels(&library).raw_library().get::<LaunchFn>(b"cuteafd_kernels_program_launch").unwrap()
                        };
                        assert!(std::ptr::eq(*own, &library) && owner.dispatch.launch as usize == kernels_launch as usize, "{case}");
                        if *index != INDEX { other_failures.push(format!("{case}, bound: index {index}")); }
                        other_failures.extend(spec_differences(spec, &expected(sms, plan.is_some())).into_iter()
                            .map(|text| format!("{case}, bound: {text}")));
                        let loaded = mock.last(&library, b"mock_loaded");
                        if loaded != EXPORT { other_failures.push(format!("{case}, loaded: {loaded}")); }
                    }
                    if launch_state(&new) != launch_state(&old) {
                        other_failures.push(format!("{case}, direct and launch programs differ"));
                    }
                    // The set's other fields. Only `launched` differs, by design; the two maps are compared above.
                    let Programs { library: own, _owners: owners, programs: _, native_entries, card_specs: _, record_abi_errors, pmul1x, capacities, families,
                        mla_record, precision_selected, fresh, attached, launched } = &new;
                    assert!(std::ptr::eq(*own, &library) && std::ptr::eq(old.library, &library), "{case}");
                    assert_eq!(owners.len(), 1, "{case}");
                    assert_eq!(old._owners.len(), 1, "{case}");
                    assert_eq!(
                        (owners[0].dispatch.load as usize, owners[0].dispatch.launch as usize),
                        (old._owners[0].dispatch.load as usize, old._owners[0].dispatch.launch as usize),
                        "{case}"
                    );
                    assert_eq!((*native_entries, old.native_entries), (5, 5), "{case}");
                    assert_eq!((*attached, old.attached), (true, true), "{case}");
                    assert_eq!(pmul1x, &old.pmul1x, "{case}");
                    assert_eq!(record_abi_errors, &old.record_abi_errors, "{case}");
                    assert!(record_abi_errors.is_empty(), "{case}");
                    assert_eq!((capacities, families), (&old.capacities, &old.families), "{case}");
                    assert_eq!((*mla_record, *precision_selected, *fresh, *launched), (None, true, false, true), "{case}");
                    assert_eq!((old.mla_record, old.precision_selected, old.fresh, old.launched), (None, true, false, false), "{case}");
                }
            }
        }
        failures.extend(other_failures);
        assert!(failures.is_empty(), "{} wrong results:\n{}", failures.len(), failures.join("\n"));
    }

    /// `ProgramInfo` holds 16 scalar kinds, so 16 leave no room for a terminator. The bytes after it
    /// must not change, and the Rust reader must stop at its end.
    #[test]
    fn the_mock_and_the_reader_take_16_scalar_kinds_and_17_are_refused() {
        use serde_json::json;
        let entry = |count: usize| {
            let types = ["int32", "int64", "float32"];
            let scalars: Vec<_> = (0..count).map(|at| json!({"type": types[at % 3]})).collect();
            json!({"name": "many_scalars", "pointers": [{"name": "p"}], "capacity_rows": 1, "geometry": {},
                "scratch_bytes_at_capacity": {}, "scalars": scalars})
        };
        const SIXTEEN: &[u8; 16] = b"ilfilfilfilfilfi";
        let mock = RecordMock::new(&[entry(16)]);
        let library = mock.library();
        #[repr(C)]
        struct Guarded { info: ProgramInfo, after: [u8; 8] }
        let mut guarded = Guarded { info: ProgramInfo::default(), after: [0xa5; 8] };
        // SAFETY: the mock writes one `ProgramInfo`. The pointer covers the bytes after it too, so a
        // terminator written past its end stays inside `guarded`.
        let status = unsafe {
            (*mock.kernels(&library).raw_library().get::<InfoFn>(b"cuteafd_kernels_program_info").unwrap())(
                0,
                std::ptr::addr_of_mut!(guarded).cast(),
            )
        };
        assert_eq!((status, guarded.info.scalars, &guarded.info.scalar_kinds, guarded.after), (0, 16, SIXTEEN, [0xa5; 8]));
        let programs = library.programs().unwrap().with_manifest(&mock.manifest).unwrap();
        assert_eq!(programs.spec("many_scalars").unwrap().scalar_kinds, SIXTEEN);

        let error = match RecordMock::build(&[entry(17)]) {
            Ok(_) => panic!("17 scalar kinds were accepted"),
            Err(error) => error.to_string(),
        };
        assert_eq!(error, "\"many_scalars\" has 17 scalar kinds; the native table holds 16");
    }

    /// `ProgramInfo::name` holds 127 bytes + NUL (128 bytes total): 67-byte GLM 5.3 Flash fused live
    /// program names and 127-byte boundary names round-trip intact without truncation, while >= 128
    /// bytes and non-NUL-terminated buffers fail closed.
    #[test]
    fn program_info_round_trips_67_and_127_byte_names_and_rejects_128() {
        use serde_json::json;
        let glmf_67 = "dense_trellis_k6_trellis_glmf_shared_gate_up_tp2_mul1_k8_fused_live";
        assert_eq!(glmf_67.len(), 67);
        let max_127 = "p".repeat(PROGRAM_NAME_MAX - 1);
        assert_eq!(max_127.len(), 127);
        let over_128 = "q".repeat(PROGRAM_NAME_MAX);
        let entry = |name: &str| json!({
            "name": name,
            "pointers": [{"name": "p"}],
            "capacity_rows": 64,
            "geometry": {},
            "scratch_bytes_at_capacity": {},
            "scalars": [{"name": "rows", "type": "int32"}],
        });

        let entries = [entry(glmf_67), entry(&max_127)];
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        let programs = library.programs().unwrap()
            .with_selected_manifest_value(json!({"programs": entries}), &[glmf_67.to_owned()]).unwrap();
        assert_eq!(programs.spec(glmf_67).unwrap().name, glmf_67);

        let all_programs = library.programs().unwrap().with_manifest(&mock.manifest).unwrap();
        assert_eq!(all_programs.spec(glmf_67).unwrap().name, glmf_67);
        assert_eq!(all_programs.spec(&max_127).unwrap().name, max_127);

        let err = RecordMock::build(&[entry(&over_128)]).err().expect("128-byte name must fail closed");
        assert!(err.to_string().contains("128 bytes"), "{err:#}");

        // Also verify NativeLibrary::programs() fails closed if a kernel library returns a
        // non-NUL-terminated 128-byte name buffer or an error status.
        let parent = std::path::PathBuf::from(std::env::var_os("TMPDIR").expect("test TMPDIR"));
        let dir = tempfile::tempdir_in(parent).unwrap();
        let native_source = dir.path().join("bad_name_native.c");
        let shared = dir.path().join("bad_name.so");
        let kernels_source = dir.path().join("bad_name_kernels.c");
        let kernels = dir.path().join("libcuteafd_kernels.so");
        std::fs::write(&native_source, r#"
int cuteafd_rdma_rc_endpoint_try_poll(void) { return 0; }
int cuteafd_set_expert_hidden(unsigned hidden) { (void)hidden; return 0; }
"#).unwrap();
        std::fs::write(&kernels_source, r#"
#include <stdint.h>
#include <string.h>
struct Info { char name[128]; uint32_t pointers, scalars; char kinds[16]; };
uint32_t cuteafd_kernels_program_count(void) { return 1; }
int32_t cuteafd_kernels_program_info(uint32_t i, struct Info *p) {
  (void)i; memset(p, 0, sizeof(*p)); memset(p->name, 'x', sizeof(p->name)); p->pointers = 1; return 0;
}
int32_t cuteafd_kernels_program_load(uint32_t i) { (void)i; return 0; }
int32_t cuteafd_kernels_program_launch(uint32_t i, void *const *p, const uint64_t *s, void *st) { (void)i;(void)p;(void)s;(void)st; return 0; }
"#).unwrap();
        for (src, out) in [(&native_source, &shared), (&kernels_source, &kernels)] {
            let output = std::process::Command::new("cc").args(["-shared", "-fPIC"])
                .arg(src).arg("-o").arg(out).output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        }
        // SAFETY: self-contained CPU-only mock libraries above.
        let bad_lib = unsafe { NativeLibrary::load(&shared).unwrap() };
        let bad_err = bad_lib.programs().err().expect("unterminated 128-byte name must fail closed");
        assert!(bad_err.to_string().contains("not NUL-terminated"), "{bad_err:#}");
    }

    /// Planning and launches, each against one list written by hand, on a set where some routes have
    /// only their `_bf16` export. Each entry has its own scratch, which shows the export a result came from.
    #[test]
    fn a_bf16_launch_takes_a_kept_route_that_has_only_its_bf16_export() {
        use cuteafd_core::attention::AttentionPrecision;
        use cuteafd_core::coordinator_programs::{launch::LaunchPrograms, AttentionReductionPlan};
        use cuteafd_core::MlaKvLayout::Fp8;
        use serde_json::json;
        use std::collections::BTreeMap;
        /// Each route's normal name, then its export for BF16 and for FP8. None: the route is dropped.
        /// The last one is another family's, so no launch here keeps it. Planning doesn't use `keep` to
        /// choose programs, so it still has that one.
        #[rustfmt::skip]
        const ROUTES: [(&str, Option<&str>, Option<&str>); 7] = [
            ("glmf_sparse_mla_decode_m64", Some("glmf_sparse_mla_decode_m64_bf16"), Some("glmf_sparse_mla_decode_m64")),
            ("glmf_sparse_mla_decode_m128", Some("glmf_sparse_mla_decode_m128_bf16"), None),
            ("glmf2_sparse_mla_decode_m64", Some("glmf2_sparse_mla_decode_m64_bf16"), Some("glmf2_sparse_mla_decode_m64")),
            ("glmf_sparse_mla_prefill_m4096", Some("glmf_sparse_mla_prefill_m4096"), Some("glmf_sparse_mla_prefill_m4096")),
            ("glmf_sparse_mla_partial_h32_s4_m64", Some("glmf_sparse_mla_partial_h32_s4_m64_bf16"), Some("glmf_sparse_mla_partial_h32_s4_m64")),
            ("glmf_sparse_mla_partial_h0_s4_m64", Some("glmf_sparse_mla_partial_h0_s4_m64_bf16"), None),
            ("glm_sparse_mla_decode_m64", Some("glm_sparse_mla_decode_m64_bf16"), None),
        ];
        let (wide_decode, partial) = ("glmf_sparse_mla_decode_m128", "glmf_sparse_mla_partial_h0_s4_m64");
        let mut entries = record_entries();
        entries.retain(|e| e["name"] != wide_decode);
        entries.push(json!({"name": format!("{partial}_bf16"), "pointers": [{"name": "p"}], "capacity_rows": 64,
            "geometry": {"attention_precision": "bf16"}, "scratch_bytes_at_capacity": {"scratch": 999_000}}));
        let at = |export: &str| entries.iter().position(|e| e["name"] == export).unwrap();
        let id = |export: &str| entries[at(export)]["scratch_bytes_at_capacity"]["scratch"].as_u64().unwrap();
        let reader = |name: &str| name.contains("_sparse_mla_") && !name.contains("_kv");
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        let eight_rows = AttentionReductionPlan::new(64, None, Some(8)).unwrap();
        for precision in [AttentionPrecision::Bf16, AttentionPrecision::Fp8] {
            let selected = selected(&mock.manifest, LaunchPrograms { family: "glm5_flash", record: Fp8, precision });
            for (sms, card) in [(170u32, 3), (188, 4)] {
                mock.set(&library, b"mock_sms", sms as i32);
                for (wide, plan) in [(true, None), (true, Some(eight_rows)), (false, None), (false, Some(eight_rows))] {
                    let case = format!("{precision}, {sms} SMs, wide {wide}, plan {}", plan.is_some());
                    // By normal name: without `wide`, a launch leaves out the wide decode route.
                    let keep = |name: &str| name.starts_with("glmf") && (wide || name != wide_decode);
                    let expected: BTreeMap<&str, (&str, u64)> = ROUTES.iter().filter_map(|&(name, bf16, fp8)| {
                        let export = if precision == AttentionPrecision::Bf16 { bf16 } else { fp8 }?;
                        let planned = if plan.is_some() && keep(name) { 10 } else { 0 };
                        Some((name, (export, id(export) + if name.contains("_decode_") { card + planned } else { 0 })))
                    }).collect();

                    let mut planning = selected.for_card(sms).unwrap();
                    if let Some(plan) = plan { planning = planning.with_attention_plan(plan, keep).unwrap(); }
                    let planned: BTreeMap<&str, u64> = planning.manifest()["programs"].as_array().unwrap().iter()
                        .map(|e| (e["name"].as_str().unwrap(), e["scratch_bytes_at_capacity"]["scratch"].as_u64().unwrap()))
                        .filter(|(name, _)| reader(name)).collect();
                    let scratch: BTreeMap<&str, u64> = expected.iter().map(|(name, (_, scratch))| (*name, *scratch)).collect();
                    assert_eq!(planned, scratch, "planning, {case}");

                    let programs = library.programs().unwrap().for_launch(&selected, plan, keep).unwrap();
                    let launched: BTreeMap<&str, (&str, u64)> = programs.names().filter(|name| reader(name)).map(|name| {
                        (name, (programs.export_name(name).unwrap(), programs.spec_for_sms(name, sms as usize).unwrap().scratch["scratch"]))
                    }).collect();
                    let kept: BTreeMap<_, _> = expected.into_iter().filter(|(name, _)| keep(name)).collect();
                    assert_eq!(launched, kept, "launch, {case}");
                    for (name, (export, _)) in &kept {
                        assert_eq!(programs.programs[*name].index as usize, at(export), "{name}, {case}");
                        programs.program(name, &["p"]).unwrap();
                        assert_eq!(mock.last(&library, b"mock_loaded"), *export, "{name}, {case}");
                        // Both cards' specs are the export's own, not only the current card's.
                        for (other, card) in [(170usize, 3), (188, 4)] {
                            let spec = programs.spec_for_sms(name, other).unwrap();
                            let added = if name.contains("_decode_") { card + if plan.is_some() { 10 } else { 0 } } else { 0 };
                            assert_eq!((spec.name.as_str(), spec.scratch["scratch"]), (*export, id(export) + added),
                                "{name}, {other}-SM card, {case}");
                        }
                    }
                    assert!(programs.card_specs.keys().all(|name| programs.contains(name)), "{case}");
                }
            }
        }

        // The direct precision call binds both routes as well.
        let old = library.programs().unwrap().with_manifest(&mock.manifest).unwrap()
            .with_sparse_mla_precision(AttentionPrecision::Bf16, |name| name.starts_with("glmf")).unwrap();
        assert!(old.contains("glmf_sparse_mla_decode_m64") && old.contains(wide_decode) && old.contains(partial));

        // A `_bf16` export that doesn't say it uses BF16 arithmetic is refused, as it is when it has a base.
        let mut wrong = entries.clone();
        wrong[at(&format!("{partial}_bf16"))]["geometry"] = json!({});
        let mock = RecordMock::new(&wrong);
        let library = mock.library();
        let selected = selected(&mock.manifest, LaunchPrograms { family: "glm5_flash", record: Fp8, precision: AttentionPrecision::Bf16 });
        let keep = |name: &str| name.starts_with("glmf");
        let direct = library.programs().unwrap().with_manifest(&mock.manifest).unwrap()
            .with_sparse_mla_precision(AttentionPrecision::Bf16, keep);
        let launched = library.programs().unwrap().for_launch(&selected, None, keep);
        for result in [direct, launched] {
            let error = result.err().unwrap();
            assert_eq!(error.to_string(), "glmf_sparse_mla_partial_h0_s4_m64_bf16: missing BF16 arithmetic metadata");
        }
    }

    #[test]
    fn live_sparse_mla_precision_and_mla_records_select_and_fail_closed() {
        use cuteafd_core::attention::{sparse_mla_bf16_export, AttentionPrecision};
        use cuteafd_core::coordinator_programs::launch::LaunchPrograms;
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4, I8};
        use serde_json::json;

        let mut entries = record_entries();
        let mut push_live = |name: String, geometry: serde_json::Value| {
            let id = (entries.len() + 1) as u64 * 100;
            let mut entry = json!({
                "name": name,
                "pointers": [{"name": "p"}],
                "scalars": [],
                "scratch_bytes_at_capacity": {"scratch": id},
                "capacity_rows": if name.contains("_m128") { 128 } else { 64 },
                "geometry": geometry,
            });
            if name.contains("sparse_mla_decode") {
                entry["card_plans"] = [170u64, 188].iter().enumerate().map(|(k, sms)| {
                    json!({"sm_count": sms, "geometry": entry["geometry"].clone(),
                        "scratch_bytes_at_capacity": {"scratch": id + k as u64 + 1}})
                }).collect();
            }
            entries.push(entry);
        };
        let live_bases = [
            "glmf_mla_producer_m64_live",
            "glmf_mla_producer_m128_live",
            "glmf2_mla_producer_m64_live",
            "glmf_sparse_mla_decode_m64_live",
            "glmf_sparse_mla_decode_m128_live",
            "glmf2_sparse_mla_decode_m64_live",
            "glmf_stage_rank_norm_m64_live",
            "glmf_stage_rank_norm_m128_live",
        ];
        let live_record_export = |base: &str, record: cuteafd_core::MlaKvLayout| -> String {
            use cuteafd_core::PhysicalKvLayout;
            let tag = record.fp8_base_program_suffix(false);
            let core = base.strip_suffix("_live").unwrap();
            let (stem, rows) = core.rsplit_once("_m").unwrap();
            format!("{stem}{tag}_m{rows}_live")
        };
        for base in live_bases {
            for record in [Fp8, Bf16, I8, I4] {
                let bytes = record.nope_record_bytes();
                let geom = if record == Fp8 {
                    json!({"record_bytes": bytes, "live_rows": true})
                } else {
                    json!({"kv_cache": record.program_tag(), "record_bytes": bytes, "live_rows": true})
                };
                push_live(live_record_export(base, record), geom);
            }
            if base.contains("sparse_mla_decode") {
                push_live(sparse_mla_bf16_export(base), json!({"attention_precision": "bf16", "live_rows": true}));
            }
        }

        let mock = RecordMock::new(&entries);
        let library = mock.library();
        let keep_all = |name: &str| name.starts_with("glmf");

        // 1. FP8 KV + BF16 attention precision rewrites BOTH non-live and `*_live` sparse MLA decode exports.
        let bf16_launch = selected(&mock.manifest, LaunchPrograms {
            family: "glm5_flash", record: Fp8, precision: AttentionPrecision::Bf16,
        });
        let bf16_progs = library.programs().unwrap().for_launch(&bf16_launch, None, keep_all).unwrap();
        for base in ["glmf_sparse_mla_decode_m64", "glmf_sparse_mla_decode_m128", "glmf2_sparse_mla_decode_m64"] {
            let live = format!("{base}_live");
            let bf16_live = format!("{base}_bf16_live");
            assert_eq!(bf16_progs.export_name(base), Some(format!("{base}_bf16").as_str()));
            assert_eq!(bf16_progs.export_name(&live), Some(bf16_live.as_str()));
            assert_eq!(bf16_progs.spec(&live).unwrap().geometry["attention_precision"], "bf16");
            assert!(!bf16_progs.contains(&bf16_live));
        }

        // 2. FP8 KV + FP8 attention precision keeps FP8 exports and drops `_bf16_live`.
        let fp8_launch = selected(&mock.manifest, LaunchPrograms {
            family: "glm5_flash", record: Fp8, precision: AttentionPrecision::Fp8,
        });
        let fp8_progs = library.programs().unwrap().for_launch(&fp8_launch, None, keep_all).unwrap();
        assert_eq!(fp8_progs.export_name("glmf_sparse_mla_decode_m64_live"), Some("glmf_sparse_mla_decode_m64_live"));
        assert!(!fp8_progs.contains("glmf_sparse_mla_decode_m64_bf16_live"));

        // 3. Fail closed if `_bf16_live` is missing while base `_m64` moves to BF16 — even if `keep`
        //    only matched the non-live base name!
        let missing_live_bf16: Vec<_> = entries.iter()
            .filter(|e| e["name"] != "glmf_sparse_mla_decode_m64_bf16_live").cloned().collect();
        let mock_missing = RecordMock::new(&missing_live_bf16);
        let lib_missing = mock_missing.library();
        for keep_only_base in [false, true] {
            let err = lib_missing.programs().unwrap().with_manifest(&mock_missing.manifest).unwrap()
                .with_sparse_mla_precision(AttentionPrecision::Bf16, |name| {
                    if keep_only_base { name == "glmf_sparse_mla_decode_m64" } else { name.starts_with("glmf") }
                }).err().expect("missing _bf16_live must fail closed");
            assert!(err.to_string().contains("glmf_sparse_mla_decode_m64_bf16_live"), "{err:#}");
        }

        // 4. Non-FP8 MLA KV records (`bf16`/`i8`/`i4`) rename `*_kv{tag}_m{r}_live` -> `*_m{r}_live`
        //    and remove FP8 and `_bf16_live` alternates cleanly.
        for record in [Bf16, I8, I4] {
            let rec_launch = selected(&mock.manifest, LaunchPrograms {
                family: "glm5_flash", record, precision: AttentionPrecision::Bf16,
            });
            let rec_progs = library.programs().unwrap().for_launch(&rec_launch, None, keep_all).unwrap();
            for base in live_bases {
                let expected = live_record_export(base, record);
                assert_eq!(rec_progs.export_name(base), Some(expected.as_str()), "{record} {base}");
                assert!(!rec_progs.contains(&expected), "{record} {expected} should be renamed to {base}");
            }
            assert!(!rec_progs.contains("glmf_sparse_mla_decode_m64_bf16_live"));
        }
    }

    /// Attaching reads every entry's `card_plans`. The entry point must refuse the same sets as the
    /// daemon's old calls, with the same error. The bad entry is selected, removed, or another family's.
    #[test]
    fn bad_card_plans_are_refused_as_the_old_calls_refuse_them() {
        use cuteafd_core::attention::AttentionPrecision;
        use cuteafd_core::coordinator_programs::launch::LaunchPrograms;
        use cuteafd_core::MlaKvLayout::{Fp8, I8};
        use serde_json::json;
        let valid = record_entries();
        // RecordMock's compiled C table depends only on name/pointers/scalars, not card_plans:
        // compile once and rewrite PROGRAMS.json for each mutated card_plans case.
        let mock = RecordMock::new(&valid);
        let library = mock.library();
        for name in ["glmf_sparse_mla_decode_m64", "glmf_sparse_mla_decode_m64_bf16", "glmf_sparse_mla_decode_kvi8_m64",
            "glmf_mla_producer_kvbf16_m64", "glm_sparse_mla_decode_m64_bf16"] {
            let at = valid.iter().position(|e| e["name"] == name).unwrap();
            let mut bad = vec![serde_json::Value::Null, json!("not a list"), json!([])];
            bad.extend(valid[at].get("card_plans").map(|plans| json!([plans[0]])));
            for value in bad {
                let mut entries = valid.clone();
                entries[at].as_object_mut().unwrap().insert("card_plans".into(), value.clone());
                std::fs::write(&mock.manifest, serde_json::to_vec(&json!({"programs": entries})).unwrap()).unwrap();
                for sms in [170, 188] {
                    mock.set(&library, b"mock_sms", sms);
                    let old = format!("{:#}", library.programs().unwrap().with_manifest(&mock.manifest).err().unwrap());
                    assert!(old.contains(name) && old.contains("card-plan"), "{old}");
                    for (record, precision) in [(Fp8, AttentionPrecision::Fp8), (Fp8, AttentionPrecision::Bf16), (I8, AttentionPrecision::Fp8)] {
                        let selected = selected(&mock.manifest, LaunchPrograms { family: "glm5_flash", record, precision });
                        let new = library.programs().unwrap().for_launch(&selected, None, |_| true).err()
                            .unwrap_or_else(|| panic!("{name} = {value} was accepted"));
                        assert_eq!(format!("{new:#}"), old, "{name} = {value}, {record}, {precision}, {sms} SMs");
                        assert!(new.downcast_ref::<cuteafd_core::coordinator_programs::CardPlanError>().is_some());
                    }
                }
            }
        }
    }

    #[test]
    fn only_a_newly_loaded_set_can_become_a_launch() {
        use cuteafd_core::attention::AttentionPrecision;
        use cuteafd_core::coordinator_programs::{launch::{LaunchPrograms, LaunchProgramsError}, AttentionReductionPlan};
        use cuteafd_core::MlaKvLayout::{Fp8, I8};
        let mock = RecordMock::new(&record_entries());
        let library = mock.library();
        let launch = LaunchPrograms { family: "glm5_flash", record: I8, precision: AttentionPrecision::Fp8 };
        let i8 = selected(&mock.manifest, launch);
        let plan = AttentionReductionPlan::new(64, None, None).unwrap();
        let raw = serde_json::json!({"programs": record_entries()});
        let fresh = || library.programs().unwrap();
        let attached = || fresh().with_manifest(&mock.manifest).unwrap();
        for (case, programs) in [("attached", attached()),
            ("attached for one card", fresh().with_manifest_for_sms(&mock.manifest, 188).unwrap()),
            ("record", attached().with_mla_record(&choose(&raw, "glm5_flash", Fp8).unwrap(), &raw).unwrap()),
            ("record, no manifest", fresh().with_mla_record(&choose(&raw, "glm5", Fp8).unwrap(), &serde_json::Value::Null).unwrap()),
            ("precision", attached().with_sparse_mla_precision(AttentionPrecision::Fp8, |_| true).unwrap()),
            ("precision, no manifest", fresh().with_sparse_mla_precision(AttentionPrecision::Fp8, |_| true).unwrap()),
            ("attention plan", attached().with_attention_plan(plan, |_| true).unwrap()),
            ("attention plan, no manifest", fresh().with_attention_plan(plan, |_| true).unwrap()),
            ("a launch", fresh().for_launch(&i8, None, |_| true).unwrap())] {
            let error = programs.for_launch(&i8, None, |_| true).err().unwrap_or_else(|| panic!("{case} was accepted"));
            assert!(matches!(error.downcast_ref(), Some(LaunchProgramsError::NotFresh)), "{case}: {error}");
        }
    }

    /// Each state a set can be in after its first call. None is fresh, and the last four are launches.
    fn used_sets<'a>(library: &'a NativeLibrary, path: &'a Path) -> Vec<(&'static str, Box<dyn Fn() -> Programs<'a> + 'a>)> {
        use cuteafd_core::attention::AttentionPrecision::{Bf16, Fp8};
        use cuteafd_core::coordinator_programs::{launch::LaunchPrograms, AttentionReductionPlan};
        use cuteafd_core::MlaKvLayout::{self, I8};
        let plan = AttentionReductionPlan::new(64, None, None).unwrap();
        let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let tracked = choose(&raw, "glm5_flash", MlaKvLayout::Fp8).unwrap();
        let untracked = choose(&raw, "glm5", MlaKvLayout::Fp8).unwrap();
        let fresh = move || library.programs().unwrap();
        let attached = move || fresh().with_manifest(path).unwrap();
        let launch = move |family, record, precision, plan| move || fresh()
            .for_launch(&selected(path, LaunchPrograms { family, record, precision }), plan, |_| true).unwrap();
        vec![
            ("attached", Box::new(attached)),
            ("attached for one card", Box::new(move || fresh().with_manifest_for_sms(path, 188).unwrap())),
            ("record", Box::new(move || attached().with_mla_record(&tracked, &raw).unwrap())),
            ("record, no manifest", Box::new(move || fresh().with_mla_record(&untracked, &serde_json::Value::Null).unwrap())),
            ("precision", Box::new(move || attached().with_sparse_mla_precision(Fp8, |_| true).unwrap())),
            ("precision, no manifest", Box::new(move || fresh().with_sparse_mla_precision(Fp8, |_| true).unwrap())),
            ("attention plan", Box::new(move || attached().with_attention_plan(plan, |_| true).unwrap())),
            ("attention plan, no manifest", Box::new(move || fresh().with_attention_plan(plan, |_| true).unwrap())),
            ("an FP8 launch", Box::new(launch("glm5_flash", MlaKvLayout::Fp8, Fp8, None))),
            ("a BF16-precision launch", Box::new(launch("glm5_flash", MlaKvLayout::Fp8, Bf16, Some(plan)))),
            ("another family's launch", Box::new(launch("glm5", MlaKvLayout::Fp8, Fp8, None))),
            ("an i8 launch", Box::new(launch("glm5_flash", I8, Bf16, Some(plan)))),
        ]
    }

    /// Every way to attach is refused unless the set is fresh, before the file is read: the first two
    /// name a file that doesn't exist. Every case runs before the test fails.
    #[test]
    fn a_manifest_is_attached_only_to_a_fresh_set() {
        use cuteafd_core::coordinator_programs::launch::LaunchProgramsError;
        let mock = RecordMock::new(&record_entries());
        let library = mock.library();
        let missing = mock.manifest.with_file_name("missing.json");
        let value: serde_json::Value = serde_json::from_slice(&std::fs::read(&mock.manifest).unwrap()).unwrap();
        let text = "a manifest can be attached only to a set with none attached and nothing selected";
        let mut failures = Vec::new();
        let mut cases = 0;
        for (state, set) in used_sets(&library, &mock.manifest) {
            for (way, result) in [("with_manifest", set().with_manifest(&missing)),
                ("with_manifest_for_sms", set().with_manifest_for_sms(&missing, 188)),
                ("with_manifest, a real file", set().with_manifest(&mock.manifest)),
                ("attach", set().attach(value.clone(), Some(170)))] {
                cases += 1;
                let error = result.err();
                if !error.as_ref().is_some_and(|e| matches!(e.downcast_ref(), Some(LaunchProgramsError::AttachNotFresh))
                    && e.to_string() == text) {
                    failures.push(format!("{state}, {way}: {:?}", error.map(|e| e.to_string())));
                }
            }
        }
        assert_eq!(cases, 12 * 4);
        assert!(failures.is_empty(), "{} wrong results:\n{}", failures.len(), failures.join("\n"));
        // A fresh set still gives today's error for the missing file, and still attaches the real one.
        for result in [library.programs().unwrap().with_manifest(&missing),
            library.programs().unwrap().with_manifest_for_sms(&missing, 188)] {
            assert_eq!(result.err().unwrap().to_string(), format!("reading {}", missing.display()));
        }
        assert!(library.programs().unwrap().with_manifest(&mock.manifest).is_ok());
        assert!(library.programs().unwrap().with_manifest_for_sms(&mock.manifest, 188).is_ok());
    }

    /// Without the check, this would attach: the counts, the names and the pointer counts all match. The
    /// launch's i8 export would keep its native index but get the FP8 program's metadata.
    #[test]
    fn a_launch_keeps_its_own_metadata_when_the_same_names_could_attach_again() {
        use cuteafd_core::attention::AttentionPrecision;
        use cuteafd_core::coordinator_programs::launch::{LaunchPrograms, LaunchProgramsError};
        use cuteafd_core::MlaKvLayout::I8;
        use serde_json::json;
        let entry = |name: &str, geometry: serde_json::Value, scratch: u64| json!({"name": name, "pointers": [{"name": "p"}],
            "capacity_rows": 64, "geometry": geometry, "scratch_bytes_at_capacity": {"scratch": scratch}});
        let (base, export) = ("glmf_mla_producer_m64", "glmf_mla_producer_kvi8_m64");
        let mock = RecordMock::new(&[entry(export, json!({"kv_cache": I8.program_tag(), "record_bytes": 544}), 8)]);
        let library = mock.library();
        let launch = LaunchPrograms { family: "glm5_flash", record: I8, precision: AttentionPrecision::Fp8 };
        let launched = library.programs().unwrap().for_launch(&selected(&mock.manifest, launch), None, |_| true).unwrap();
        assert_eq!((launched.names().collect::<Vec<_>>(), launched.export_name(base)), (vec![base], Some(export)));
        let fp8 = mock.manifest.with_file_name("fp8.json");
        std::fs::write(&fp8, serde_json::to_vec(&json!({"programs": [entry(base, json!({"record_bytes": 528}), 5)]})).unwrap()).unwrap();
        let error = match launched.with_manifest(&fp8) {
            Ok(changed) => panic!("attached again: {} has scratch {:?}", changed.export_name(base).unwrap(), changed.spec(base).unwrap().scratch),
            Err(error) => error,
        };
        assert!(matches!(error.downcast_ref(), Some(LaunchProgramsError::AttachNotFresh)), "{error}");
    }

    /// Once a launch succeeds, its precision and attention plan can't change, whatever its record.
    /// Other sets still accept the same calls in the same orders. Every case runs before the test fails.
    #[test]
    fn a_launch_refuses_later_precision_and_attention_plans() {
        use cuteafd_core::attention::AttentionPrecision::{Bf16, Fp8};
        use cuteafd_core::coordinator_programs::{launch::{LaunchPrograms, LaunchProgramsError}, AttentionReductionPlan};
        use cuteafd_core::MlaKvLayout::{self, I4, I8};
        let mock = RecordMock::new(&record_entries());
        let library = mock.library();
        let plan = AttentionReductionPlan::new(64, None, Some(8)).unwrap();
        let text = "a launch's programs are final: their precision and attention plan can't change";
        let mut failures = Vec::new();
        let mut cases = 0;
        for (family, record, precision) in [("glm5_flash", MlaKvLayout::Fp8, Fp8), ("glm5_flash", MlaKvLayout::Fp8, Bf16),
            ("glm5", MlaKvLayout::Fp8, Fp8), ("glm5", MlaKvLayout::Fp8, Bf16), ("glm5_flash", MlaKvLayout::Bf16, Fp8),
            ("glm5_flash", I8, Bf16), ("glm5_flash", I4, Fp8)] {
            let launch = LaunchPrograms { family, record, precision };
            for first in [None, Some(plan)] {
                let launched = || library.programs().unwrap().for_launch(&selected(&mock.manifest, launch), first, |_| true).unwrap();
                assert!(launched().launched && !launched().fresh);
                for (call, result) in [("FP8 precision", launched().with_sparse_mla_precision(Fp8, |_| true)),
                    ("BF16 precision", launched().with_sparse_mla_precision(Bf16, |_| true)),
                    ("attention plan", launched().with_attention_plan(plan, |_| true))] {
                    cases += 1;
                    let error = result.err();
                    if !error.as_ref().is_some_and(|e| matches!(e.downcast_ref(), Some(LaunchProgramsError::Launched))
                        && e.to_string() == text) {
                        failures.push(format!("{family} {record} {precision}, plan {}, {call}: {:?}", first.is_some(), error.map(|e| e.to_string())));
                    }
                }
            }
        }
        assert_eq!(cases, 7 * 2 * 3);
        assert!(failures.is_empty(), "{} wrong results:\n{}", failures.len(), failures.join("\n"));
        // Sets that weren't launched, in both orders and repeated.
        let attached = || library.programs().unwrap().with_manifest(&mock.manifest).unwrap();
        let keep = |name: &str| name.starts_with("glmf");
        for programs in [attached().with_sparse_mla_precision(Bf16, keep).and_then(|p| p.with_attention_plan(plan, keep)),
            attached().with_attention_plan(plan, keep).and_then(|p| p.with_sparse_mla_precision(Bf16, keep)),
            attached().with_sparse_mla_precision(Fp8, keep).and_then(|p| p.with_sparse_mla_precision(Fp8, keep)),
            attached().with_attention_plan(plan, keep).and_then(|p| p.with_attention_plan(plan, keep))] {
            assert!(!programs.unwrap().launched);
        }
        let raw = serde_json::json!({"programs": record_entries()});
        let error = attached().with_mla_record(&choose(&raw, "glm5_flash", I8).unwrap(), &raw).unwrap().with_sparse_mla_precision(Fp8, keep).err().unwrap();
        assert!(error.to_string().contains("precision selection does not apply"), "{error}");
    }

    #[test]
    fn native_and_manifest_program_names_must_be_unique() {
        use serde_json::json;
        let entry = |name: &str| json!({"name": name, "pointers": [{"name": "p"}],
            "capacity_rows": 64, "geometry": {"rows": 64}});
        let (a, b) = ("program_a", "program_b");
        let mock = RecordMock::new(&[entry(a), entry(b)]);
        let library = mock.library();

        // A one-to-one manifest attaches regardless of entry order.
        let value = json!({"programs": [entry(b), entry(a)]});
        let programs = library.programs().unwrap().with_manifest_value(value).unwrap();
        assert_eq!(programs.names().count(), 2);
        for name in [a, b] {
            assert_eq!(programs.spec(name).unwrap().capacity_rows, 64);
        }

        let repeated = json!({"programs": [entry(a), entry(a)]});
        let error = library.programs().unwrap().with_manifest_value(repeated.clone()).err().unwrap();
        assert_eq!(error.to_string(), "manifest lists repeated program program_a");
        use cuteafd_core::coordinator_programs::{launch::{RawManifest, LaunchProgramsError}, mla_record::MlaRecordError};
        let error = RawManifest::from_planner_manifest(std::sync::Arc::new(repeated)).unwrap_err();
        assert!(matches!(&error, LaunchProgramsError::Record(MlaRecordError::Duplicate(name)) if name == a));
        let missing = json!({"programs": [entry(a)]});
        let error = library.programs().unwrap().with_manifest_value(missing).err().unwrap();
        assert_eq!(error.to_string(), "manifest lists 1 programs, the library 2");

        let mock = RecordMock::new(&[entry(a), entry(a)]);
        let library = mock.library();
        let error = library.programs().err().unwrap();
        assert_eq!(
            error.to_string(),
            format!("kernel library {} lists repeated program program_a", mock.kernels_path.display()),
        );
    }

    #[test]
    fn a_non_fp8_launch_loads_what_planning_selected_and_never_rereads_the_file() {
        use cuteafd_core::attention::AttentionPrecision;
        use cuteafd_core::coordinator_programs::{launch::LaunchPrograms, mla_record::EXPORT_NAME, AttentionReductionPlan};
        use cuteafd_core::MlaKvLayout::{Bf16, I4, I8};
        let entries = record_entries();
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        let launches: Vec<_> = [Bf16, I8, I4].into_iter().map(|record| selected(&mock.manifest,
            LaunchPrograms { family: "glm5_flash", record, precision: AttentionPrecision::Bf16 })).collect();
        // The file is gone, so every launch below can use only what was selected.
        std::fs::remove_file(&mock.manifest).unwrap();
        let plan = AttentionReductionPlan::new(64, None, Some(8)).unwrap();
        let keep = |name: &str| name.starts_with("glmf");
        for sms in [170u32, 188] {
            mock.set(&library, b"mock_sms", sms as i32);
            for selected in &launches {
                let programs = library.programs().unwrap().for_launch(selected, Some(plan), keep).unwrap();
                let planned = selected.for_card(sms).unwrap().with_attention_plan(plan, keep).unwrap();
                let mut names = std::collections::BTreeSet::new();
                for entry in planned.manifest()["programs"].as_array().unwrap() {
                    let name = entry["name"].as_str().unwrap();
                    let export = entry[EXPORT_NAME].as_str().unwrap_or(name);
                    let prog_entry = &programs.programs[name];
                    let own = entries.iter().position(|e| e["name"] == export).unwrap();
                    assert_eq!((prog_entry.index as usize, prog_entry.spec.name.as_str()), (own, export));
                    assert_eq!(programs.spec_for_sms(name, sms as usize).unwrap().scratch["scratch"],
                        entry["scratch_bytes_at_capacity"]["scratch"], "{name} {sms}");
                    names.insert(name);
                }
                assert_eq!(programs.names().collect::<std::collections::BTreeSet<_>>(), names);
            }
        }
        // A set that doesn't match the selected manifest is refused.
        let other = RecordMock::new(&entries[1..]);
        let other_library = other.library();
        let error = other_library.programs().unwrap().for_launch(&launches[0], None, keep).err().unwrap();
        assert!(error.to_string().contains("manifest lists"), "{error}");
    }

    #[test]
    fn a_record_selection_never_skips_a_check() {
        use cuteafd_core::coordinator_programs::mla_record::MlaRecordError;
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4, I8};
        use serde_json::{json, Value};
        let entries = record_entries();
        // Planning refuses these, so there is no selection to give the FFI.
        let refused = |entries: &[Value], family: &str, record|
            choose(&json!({"programs": entries}), family, record).unwrap_err().to_string();
        for record in [Bf16, I8, I4] {
            for base in ["glmf_mla_producer_m64", "glmf_sparse_mla_decode_m64", "glmf_sparse_mla_partial_h32_s4_m64",
                "glmf_stage_rank_norm_m128", "glmf_paged_staging_gather_kv"] {
                let export = record_export(base, record);
                let missing: Vec<_> = entries.iter().filter(|e| e["name"] != export.as_str()).cloned().collect();
                assert!(refused(&missing, "glm5_flash", record).contains(&export));
                let mut wrong = entries.clone();
                let geometry = &mut wrong.iter_mut().find(|e| e["name"] == export.as_str()).unwrap()["geometry"];
                geometry[if base.contains("gather_kv") { "row_bytes" } else { "kv_cache" }] = serde_json::Value::Null;
                if base.contains("decode") {
                    // The raw geometry and one card plan are wrong here; the next test breaks each by itself.
                    let entry = wrong.iter_mut().find(|e| e["name"] == export.as_str()).unwrap();
                    entry["card_plans"][1]["geometry"]["kv_cache"] = "fp8".into();
                }
                assert!(refused(&wrong, "glm5_flash", record).contains(&export));
            }
            for family in ["deepseek_v4", "kimi_k3"] {
                assert!(refused(&entries, family, record).contains(family));
            }
            // GLM 5.3 and ML4 can select other records, but never GLM Flash's programs.
            for (family, reader) in [("glm5", "glm_sparse_mla_decode_m64"), ("mistral_large4", "ml4_sparse_mla_decode_m64")] {
                assert!(refused(&entries, family, record).contains(&record_export(reader, record)), "{family} {record}");
            }
        }
        // A record other than FP8 needs an attached manifest, even when the selection and the raw manifest
        // are both valid. This comes before names and geometry. FP8 needs none.
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        let raw = json!({"programs": entries});
        for record in [Bf16, I8, I4] {
            let selected = choose(&raw, "glm5_flash", record).unwrap();
            for given in [&raw, &Value::Null, &json!({"programs": []})] {
                let error = match library.programs().unwrap().with_mla_record(&selected, given) {
                    Ok(_) => panic!("{record} was accepted with no manifest attached"),
                    Err(error) => error,
                };
                assert_eq!(error.downcast_ref(), Some(&MlaRecordError::NoManifest), "{error}");
                assert_eq!(error.to_string(), "the launch's MLA record needs an attached manifest");
            }
            assert!(library.programs().unwrap().with_manifest_for_sms(&mock.manifest, 170).unwrap().with_mla_record(&selected, &raw).is_ok());
        }
        for family in ["glm5_flash", "glm5"] {
            let fp8 = choose(&raw, family, Fp8).unwrap();
            let after = library.programs().unwrap().with_mla_record(&fp8, &Value::Null).unwrap();
            assert_eq!(launch_state(&after), launch_state(&library.programs().unwrap()), "{family}");
        }
    }

    /// Core checks an entry's raw geometry and every card plan. So must the FFI, whose card
    /// selection has replaced the raw geometry: a fault in only one of them is refused, with
    /// core's error, on either card and however the manifest is attached.
    #[test]
    fn core_and_the_ffi_check_raw_and_card_geometry_alike() {
        use cuteafd_core::MlaKvLayout::{Bf16, I4, I8};
        use serde_json::{json, Value};
        let entries = record_entries();
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        // Planning refuses bad geometry, so the FFI's own check gets a selection made from good geometry.
        let good = |record| choose(&json!({"programs": entries}), "glm5_flash", record).unwrap();
        let legacy = mock._directory.path().join("legacy");
        std::fs::create_dir(&legacy).unwrap();
        let attach = |sms: usize| {
            mock.set(&library, b"mock_sms", sms as i32);
            let programs = || library.programs().unwrap();
            [("with_manifest", programs().with_manifest(&mock.manifest)),
                ("with_manifest_for_sms", programs().with_manifest_for_sms(&mock.manifest, sms)),
                ("DSV4_PROGRAMS.json", programs().with_manifest(&legacy.join("PROGRAMS.json")))]
                .map(|(way, programs)| (way, programs.unwrap()))
        };
        let write = |entries: &[Value]| {
            let manifest = json!({"programs": entries});
            let text = serde_json::to_vec(&manifest).unwrap();
            std::fs::write(&mock.manifest, &text).unwrap();
            std::fs::write(legacy.join("DSV4_PROGRAMS.json"), &text).unwrap();
            manifest
        };
        let outcome = |entries: &[Value], record, case: &str, all_ways: bool| {
            let manifest = write(entries);
            let core = choose(&manifest, "glm5_flash", record).err().map(|e| e.to_string());
            for sms in [170, 188] {
                if all_ways {
                    for (way, programs) in attach(sms) {
                        let loaded = programs.with_mla_record(&good(record), &manifest).err().map(|e| e.to_string());
                        assert_eq!(loaded, core, "core and the FFI differ: {case} ({way}, {sms} SMs)");
                    }
                } else {
                    mock.set(&library, b"mock_sms", sms as i32);
                    let programs = library.programs().unwrap().with_manifest(&mock.manifest).unwrap();
                    let loaded = programs.with_mla_record(&good(record), &manifest).err().map(|e| e.to_string());
                    assert_eq!(loaded, core, "core and the FFI differ: {case} (with_manifest, {sms} SMs)");
                }
            }
            core
        };
        // Geometry checking is shared by the program bases. Keep a reader,
        // writer and gather, covering each record, both card plans and the
        // uncarded case without reattaching the mock for all 27 pairs.
        for (record, base) in [
            (Bf16, "glmf_mla_producer_m64"),
            (I8, "glmf_sparse_mla_decode_m64"),
            (I4, "glmf_paged_staging_gather_kv"),
        ] {
            let export = record_export(base, record);
            let at = entries.iter().position(|e| e["name"] == export.as_str()).unwrap();
            let wrong = if base.contains("gather_kv") {
                vec![("row_bytes", json!(528)), ("page_rows", json!(32)), ("page_bytes", json!(528 * 64))]
            } else {
                vec![("kv_cache", json!("fp8")), ("record_bytes", json!(528))]
            };
            for carded in [true, false] {
                let mut right = entries.clone();
                right[at].as_object_mut().unwrap().remove("card_plans");
                let geometry = right[at]["geometry"].clone();
                if carded {
                    right[at]["card_plans"] = [170, 188].iter().map(|sms| {
                        let mut geometry = geometry.clone();
                        geometry["plan"] = json!(sms);
                        json!({"sm_count": sms, "geometry": geometry, "scratch_bytes_at_capacity": {"scratch": sms}})
                    }).collect();
                }
                assert_eq!(outcome(&right, record, &format!("{export} unchanged"), true), None);
                // Launches still take their geometry and scratch from the card's own plan.
                let raw = json!({"programs": right});
                for sms in [170, 188] {
                    for (way, programs) in attach(sms) {
                        let programs = programs.with_mla_record(&good(record), &raw).unwrap();
                        let program = programs.program(base, &["p"]).unwrap();
                        for spec in [program.spec(), &program.bind().spec, &programs.programs[base].spec] {
                            let (plan, scratch) = if carded { (json!(sms), sms as u64) }
                                else { (Value::Null, right[at]["scratch_bytes_at_capacity"]["scratch"].as_u64().unwrap()) };
                            assert_eq!((&spec.geometry["plan"], spec.scratch["scratch"]), (&plan, scratch),
                                "{export}: {way}, {sms} SMs");
                        }
                    }
                }
                let places: &[(&str, Option<usize>)] = if carded {
                    &[("raw geometry only, card plans right", None), ("170-SM card plan only", Some(0)),
                        ("188-SM card plan only", Some(1))]
                } else { &[("raw geometry, no card plans", None)] };
                for (place_idx, (place, plan)) in places.iter().enumerate() {
                    for (field_idx, (field, value)) in wrong.iter().enumerate() {
                        let mut broken = right.clone();
                        let geometry = match plan {
                            None => &mut broken[at]["geometry"],
                            Some(plan) => &mut broken[at]["card_plans"][*plan]["geometry"],
                        };
                        assert_ne!(geometry[*field], *value);
                        geometry[*field] = value.clone();
                        let case = format!("{place}: {field} of {export}");
                        let all_ways = place_idx == 0 && field_idx == 0;
                        let error = outcome(&broken, record, &case, all_ways).unwrap_or_else(|| panic!("accepted: {case}"));
                        assert!(error.starts_with(&format!("{export}: expected {record} records ({field} "))
                            && error.ends_with(&format!("found {value}")), "{case}: {error}");
                    }
                }
            }
        }
    }

    /// Raw and card errors together, in one export and in two. The FFI checks exports in name order;
    /// core checks them in manifest order. Both check an export's raw geometry, then its cards, then go
    /// to the next one. Planning refuses every manifest here, so only the private call reaches the
    /// FFI's errors. Every case runs before the test fails.
    #[test]
    fn geometry_errors_are_found_one_export_at_a_time() {
        use cuteafd_core::attention::AttentionPrecision;
        use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, RawManifest};
        use cuteafd_core::MlaKvLayout::I8;
        use serde_json::json;
        /// An export, and the one place in it that is wrong. That place's own name is the wrong `kv_cache`.
        type Fault = (&'static str, &'static str);
        // EARLY is first by name, and LATE is first in the manifest. Both have card plans.
        const EARLY: &str = "glmf2_sparse_mla_decode_kvi8_m64";
        const LATE: &str = "glmf_sparse_mla_decode_kvi8_m64";
        // What is wrong, then the FFI's first error and core's.
        #[rustfmt::skip]
        let cases: [(&[Fault], Fault, Fault); 9] = [
            (&[(LATE, "raw")], (LATE, "raw"), (LATE, "raw")),
            (&[(LATE, "card 170")], (LATE, "card 170"), (LATE, "card 170")),
            (&[(LATE, "card 188")], (LATE, "card 188"), (LATE, "card 188")),
            (&[(LATE, "raw"), (LATE, "card 170")], (LATE, "raw"), (LATE, "raw")),
            (&[(LATE, "card 170"), (LATE, "card 188")], (LATE, "card 170"), (LATE, "card 170")),
            (&[(EARLY, "raw"), (LATE, "raw")], (EARLY, "raw"), (LATE, "raw")),
            (&[(EARLY, "card 188"), (LATE, "raw")], (EARLY, "card 188"), (LATE, "raw")),
            (&[(EARLY, "raw"), (LATE, "card 170")], (EARLY, "raw"), (LATE, "card 170")),
            (&[(EARLY, "card 170"), (LATE, "card 188")], (EARLY, "card 170"), (LATE, "card 188")),
        ];
        let entries = record_entries();
        let at = |export: &str| entries.iter().position(|e| e["name"] == export).unwrap();
        assert!(EARLY < LATE && at(LATE) < at(EARLY));
        let good = choose(&json!({"programs": entries}), "glm5_flash", I8).unwrap();
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        let mut failures = Vec::new();
        let mut checks = 0;
        for (number, (faults, ffi, core)) in (1..).zip(cases) {
            let mut wrong = entries.clone();
            for (export, place) in faults {
                let entry = &mut wrong[at(export)];
                let geometry = match *place {
                    "card 170" => &mut entry["card_plans"][0]["geometry"],
                    "card 188" => &mut entry["card_plans"][1]["geometry"],
                    _ => &mut entry["geometry"],
                };
                geometry["kv_cache"] = json!(place);
            }
            let raw = json!({"programs": wrong});
            let mut check = |who: &str, found: Option<String>, (export, place): Fault| {
                checks += 1;
                let expected = format!("{export}: expected i8 records (kv_cache \"i8\"), found \"{place}\"");
                if found.as_ref() != Some(&expected) {
                    failures.push(format!("case {number}, {who}: {}", found.as_deref().unwrap_or("accepted")));
                }
            };
            for (card, sms) in [("170 SMs", 170), ("188 SMs", 188)] {
                let loaded = library.programs().unwrap().attach(raw.clone(), Some(sms)).unwrap();
                check(card, loaded.with_mla_record(&good, &raw).err().map(|e| e.to_string()), ffi);
            }
            let planning = RawManifest::from_manifest_bytes(&serde_json::to_vec(&raw).unwrap()).unwrap();
            let launch = LaunchPrograms { family: "glm5_flash", record: I8, precision: AttentionPrecision::Fp8 };
            check("core", launch_manifest(&planning, launch).err().map(|e| e.to_string()), core);
        }
        assert_eq!(checks, 9 * 3);
        assert!(failures.is_empty(), "{} wrong results:\n{}", failures.len(), failures.join("\n"));
    }

    /// The saved selection must fit the programs that are attached now. Each error comes before the raw
    /// names, which are all null here.
    #[test]
    fn a_saved_selection_must_fit_the_attached_programs() {
        use cuteafd_core::coordinator_programs::mla_record::MlaRecordError::{self, *};
        use cuteafd_core::MlaKvLayout::I8;
        use serde_json::{json, Value};
        let (base, export, other) = ("glmf_mla_producer_m64", "glmf_mla_producer_kvi8_m64", "glmf_mla_producer_kvbf16_m64");
        let mut entries = record_entries();
        let check = |entries: &[Value], change: &dyn Fn(&mut Programs<'_>), text: &str, expected: MlaRecordError| {
            let mock = RecordMock::new(entries);
            let library = mock.library();
            let selected = choose(&json!({"programs": entries}), "glm5_flash", I8).unwrap();
            let mut programs = library.programs().unwrap().with_manifest_for_sms(&mock.manifest, 170).unwrap();
            change(&mut programs);
            let error = match programs.with_mla_record(&selected, &Value::Null) {
                Ok(_) => panic!("accepted, not {text}"),
                Err(error) => error,
            };
            assert_eq!((error.to_string().as_str(), error.downcast_ref()), (text, Some(&expected)));
        };
        check(&entries, &|programs| { programs.programs.remove(export); },
            "no DeepSeek V4 program glmf_mla_producer_kvi8_m64", RenameNotAttached(export.into()));
        check(&entries, &|programs| { programs.programs.remove(other); },
            "removed program glmf_mla_producer_kvbf16_m64 is not attached", RemoveNotAttached(other.into()));
        // With no FP8 program in the manifest, its name isn't removed, so a new one would be replaced.
        entries.retain(|e| e["name"] != base);
        check(&entries, &|programs| {
            let program = programs.programs["glmf_kda_m64"].clone();
            programs.programs.insert(base.into(), program);
        }, "renaming to glmf_mla_producer_m64 would replace an attached program", TargetAttached(base.into()));
    }

    /// The raw manifest's names must be the attached ones, each once, before any geometry is checked. Only
    /// a direct private call can pass these manifests. FP8 reads none of them, and an FP8 launch doesn't
    /// check the other records' geometry. Every case runs before the test fails.
    #[test]
    fn raw_names_are_checked_before_geometry() {
        use cuteafd_core::attention::AttentionPrecision;
        use cuteafd_core::coordinator_programs::{launch::LaunchPrograms, mla_record::MlaRecordError};
        use cuteafd_core::MlaKvLayout::{Fp8, I8};
        use serde_json::{json, Value};
        const EXPORT: &str = "glmf_sparse_mla_decode_kvi8_m64";
        let names = || Some("the raw manifest does not have the attached programs' names".to_owned());
        let entries = record_entries();
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        let load = || library.programs().unwrap().with_manifest_for_sms(&mock.manifest, 170).unwrap();
        let valid = json!({"programs": entries});
        let i8 = choose(&valid, "glm5_flash", I8).unwrap();
        let exports: std::collections::BTreeSet<String> = RECORD_BASES.iter().map(|base| record_export(base, I8)).collect();
        let at = entries.iter().position(|e| e["name"] == EXPORT).unwrap();
        let bad = |name: &str| json!({"name": name, "geometry": {"kv_cache": "fp8", "record_bytes": 544}});
        let with = |change: &dyn Fn(&mut Vec<Value>)| {
            let mut changed = entries.clone();
            change(&mut changed);
            json!({"programs": changed})
        };
        let null = || Some(format!("{EXPORT}: expected i8 records (kv_cache \"i8\"), found null"));
        let text = Some(format!("{EXPORT}: expected i8 records (record_bytes 544), found \"544\""));
        let cases = [
            ("unchanged", with(&|_| {}), None),
            ("no manifest", Value::Null, names()),
            ("no programs list", json!({}), names()),
            ("programs isn't a list", json!({"programs": bad(EXPORT)}), names()),
            ("the manifest is a list", json!([bad(EXPORT)]), names()),
            ("a missing entry", with(&|e| { e.remove(at); }), names()),
            ("a missing entry and wrong geometry", with(&|e| { e[at] = bad(EXPORT); e.remove(0); }), names()),
            ("an extra name", with(&|e| e.push(bad("not_in_the_library"))), names()),
            ("a name replaced by another", with(&|e| e[0] = bad("not_in_the_library")), names()),
            ("a name that isn't a string", with(&|e| e[at]["name"] = json!(7)), names()),
            ("an entry that isn't an object", with(&|e| e.push(json!(7))), names()),
            ("a repeated name with every name there", with(&|e| e.push(bad(EXPORT))), names()),
            ("a repeated name in place of another", with(&|e| e[0] = bad(EXPORT)), names()),
            ("no geometry", with(&|e| { e[at].as_object_mut().unwrap().remove("geometry"); }), null()),
            ("null geometry", with(&|e| e[at]["geometry"] = Value::Null), null()),
            ("geometry that is a string", with(&|e| e[at]["geometry"] = json!("i8")), null()),
            ("geometry that is a list", with(&|e| e[at]["geometry"] = json!(["i8"])), null()),
            ("a size that is a string", with(&|e| e[at]["geometry"]["record_bytes"] = json!("544")), text),
        ];
        let mut failures = Vec::new();
        for (case, raw, expected) in &cases {
            let error = load().with_mla_record(&i8, raw).err();
            if *expected == names() && !error.as_ref().is_some_and(|e| matches!(e.downcast_ref(), Some(MlaRecordError::RawNames))) {
                failures.push(format!("{case}: not a RawNames error"));
            }
            let found = error.map(|e| e.to_string());
            if found != *expected { failures.push(format!("{case}: {}", found.as_deref().unwrap_or("accepted"))); }
            for family in ["glm5_flash", "glm5"] {
                let fp8 = choose(&valid, family, Fp8).unwrap();
                if !load().with_mla_record(&fp8, raw).is_ok_and(|fp8| launch_state(&fp8) == launch_state(&load())) {
                    failures.push(format!("{case}, {family} FP8: changed or refused"));
                }
            }
        }
        assert!(failures.is_empty(), "{} wrong results:\n{}", failures.len(), failures.join("\n"));

        // Every i8 export's raw geometry is wrong, and an FP8 launch still matches the old calls.
        let mut wrong = entries.clone();
        for entry in wrong.iter_mut().filter(|e| exports.contains(e["name"].as_str().unwrap())) {
            entry["geometry"] = json!({"kv_cache": "wrong"});
        }
        std::fs::write(&mock.manifest, serde_json::to_vec(&json!({"programs": wrong})).unwrap()).unwrap();
        let keep = |name: &str| name.starts_with("glmf");
        for precision in [AttentionPrecision::Fp8, AttentionPrecision::Bf16] {
            let selected = selected(&mock.manifest, LaunchPrograms { family: "glm5_flash", record: Fp8, precision });
            let old = library.programs().unwrap().with_manifest(&mock.manifest).unwrap()
                .with_sparse_mla_precision(precision, keep).unwrap();
            let new = library.programs().unwrap().for_launch(&selected, None, keep).unwrap();
            assert!(launch_state(&new) == launch_state(&old), "{precision}");
        }
    }

    /// A launch plans and loads the precision it asks for. If a BF16 export is missing, it's refused
    /// just as the old calls refuse it, and the FP8 one never runs in its place.
    #[test]
    fn a_launch_uses_the_precision_it_asks_for_or_is_refused() {
        use cuteafd_core::attention::{sparse_mla_precision_stem, AttentionPrecision};
        use cuteafd_core::coordinator_programs::launch::LaunchPrograms;
        let fp8_launch = |precision| LaunchPrograms { family: "glm5_flash", record: cuteafd_core::MlaKvLayout::Fp8, precision };
        let keep = |name: &str| RECORD_BASES.contains(&name);
        let routes: Vec<&str> = RECORD_BASES.into_iter().filter(|base| sparse_mla_precision_stem(base).is_some()).collect();
        assert_eq!(routes.len(), 4);
        let entries = record_entries();
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        mock.set(&library, b"mock_sms", 188);
        mock.set(&library, b"mock_fail", 0);
        for precision in [AttentionPrecision::Bf16, AttentionPrecision::Fp8] {
            let bf16 = precision == AttentionPrecision::Bf16;
            let launch = selected(&mock.manifest, fp8_launch(precision));
            let programs = library.programs().unwrap().for_launch(&launch, None, keep).unwrap();
            for &route in &routes {
                let export = if bf16 { format!("{route}_bf16") } else { route.to_owned() };
                assert_eq!(programs.export_name(route), Some(export.as_str()), "{precision}");
                assert!(!programs.contains(&format!("{route}_bf16")), "{route}, {precision}");
                programs.program(route, &["p"]).unwrap();
                assert_eq!(mock.last(&library, b"mock_loaded"), export, "{precision}");
                let planned: Vec<_> = launch.manifest()["programs"].as_array().unwrap().iter()
                    .filter(|entry| entry["name"] == route || entry["name"] == format!("{route}_bf16")).collect();
                assert_eq!(planned.len(), 1, "{route}, {precision}");
                assert_eq!(planned[0]["geometry"]["attention_precision"] == "bf16", bf16, "{route}, {precision}");
            }
        }
        let missing = "glmf_sparse_mla_decode_m128_bf16";
        let entries: Vec<_> = entries.into_iter().filter(|entry| entry["name"] != missing).collect();
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        mock.set(&library, b"mock_sms", 188);
        let run = |precision| {
            let launch = selected(&mock.manifest, fp8_launch(precision));
            let old = library.programs().unwrap().with_manifest(&mock.manifest).unwrap().with_sparse_mla_precision(precision, keep);
            [old, library.programs().unwrap().for_launch(&launch, None, keep)]
        };
        for result in run(AttentionPrecision::Bf16) {
            let error = result.err().expect("BF16 was accepted without its export");
            assert_eq!(format!("{error:#}"),
                format!("ATTENTION_PRECISION=bf16 requires missing coordinator export {missing}"));
        }
        for result in run(AttentionPrecision::Fp8) {
            let route = missing.strip_suffix("_bf16").unwrap();
            assert_eq!(result.unwrap().export_name(route), Some(route));
        }
    }

    /// GLM 5.3 and ML4 load the launch's own record, including the NoPE programs of an ML4
    /// `i8:i8` launch, and keep ML4's drafter programs whatever the target's record is. FP8
    /// launches stay untracked. The names, tags and sizes are written by hand.
    #[test]
    fn glm_and_ml4_launches_load_only_their_own_record() {
        use cuteafd_core::coordinator_programs::launch::LaunchPrograms;
        use cuteafd_core::MlaKvLayout::{Fp8, I4RopeI8, I8RopeI8, I8};
        use serde_json::json;
        let mut entries = Vec::new();
        for (name, tag, bytes) in [
            ("glm_producer_m64", "", 656), ("glm_producer_kvi8_m64", "i8", 672), ("glm_producer_kvi4_i8_m64", "i4_i8", 352),
            ("glm2_sparse_mla_prefill_m4096", "", 656), ("glm2_sparse_mla_prefill_kvi8_m4096", "i8", 672),
            ("glm2_sparse_mla_prefill_kvi4_i8_m4096", "i4_i8", 352),
            ("ml4_rank_pack_m64", "", 656), ("ml4_rank_pack_kvi8_i8_m64", "i8_i8", 608),
            ("ml4_rank_pack_nope_m64", "", 528), ("ml4_rank_pack_nope_kvi8_m64", "i8", 544),
            ("ml4_draft_producer_m64", "fp8", 656), ("ml4_draft_producer_kvi8_m64", "i8:bf16", 672)] {
            let mut geometry = json!({"record_bytes": bytes});
            if !tag.is_empty() { geometry["kv_cache"] = tag.into(); }
            entries.push(json!({"name": name, "pointers": [{"name": "p"}], "capacity_rows": 64,
                "scratch_bytes_at_capacity": {"scratch": entries.len() + 1}, "geometry": geometry}));
        }
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        mock.set(&library, b"mock_sms", 188);
        mock.set(&library, b"mock_fail", 0);
        let precision = cuteafd_core::attention::AttentionPrecision::Bf16;
        for (family, record, exports) in [
            ("glm5", I8, [("glm_producer_m64", "glm_producer_kvi8_m64"),
                ("glm2_sparse_mla_prefill_m4096", "glm2_sparse_mla_prefill_kvi8_m4096")]),
            ("glm5", I4RopeI8, [("glm_producer_m64", "glm_producer_kvi4_i8_m64"),
                ("glm2_sparse_mla_prefill_m4096", "glm2_sparse_mla_prefill_kvi4_i8_m4096")]),
            ("mistral_large4", I8RopeI8, [("ml4_rank_pack_m64", "ml4_rank_pack_kvi8_i8_m64"),
                ("ml4_rank_pack_nope_m64", "ml4_rank_pack_nope_kvi8_m64")])] {
            let launch = selected(&mock.manifest, LaunchPrograms { family, record, precision });
            let programs = library.programs().unwrap().for_launch(&launch, None, |_| true).unwrap();
            assert_eq!(programs.mla_record(), record);
            for (normal, export) in exports {
                assert_eq!(programs.export_name(normal), Some(export));
                assert!(!programs.contains(export), "{export}");
                programs.program(normal, &["p"]).unwrap();
                assert_eq!(mock.last(&library, b"mock_loaded"), export);
            }
            for draft in ["ml4_draft_producer_m64", "ml4_draft_producer_kvi8_m64"] {
                assert_eq!(programs.export_name(draft), Some(draft), "{family} {record}");
            }
            let fp8 = selected(&mock.manifest, LaunchPrograms { family, record: Fp8, precision: Default::default() });
            let programs = library.programs().unwrap().for_launch(&fp8, None, |_| false).unwrap();
            assert_eq!((programs.mla_record, programs.mla_record()), (None, Fp8), "{family}");
            assert_eq!(programs.export_name(exports[0].0), Some(exports[0].0));
        }
    }

    /// BF16 arithmetic runs another export under the normal name. The specs, and every error,
    /// must name the export at the index that is loaded and launched.
    #[test]
    fn a_precision_choice_keeps_each_real_export_name() {
        use cuteafd_core::attention::{select_sparse_mla_manifest, sparse_mla_precision_stem, AttentionPrecision};
        use cuteafd_core::coordinator_programs::{select_card_plans, AttentionReductionPlan};
        let entries = record_entries();
        let mock = RecordMock::new(&entries);
        let library = mock.library();
        for sms in [170, 188] {
            for precision in [AttentionPrecision::Bf16, AttentionPrecision::Fp8] {
                mock.set(&library, b"mock_sms", sms);
                let programs = library.programs().unwrap().with_manifest(&mock.manifest).unwrap()
                    .with_sparse_mla_precision(precision, |name| RECORD_BASES.contains(&name)).unwrap();
                let mut planned = serde_json::json!({"programs": entries});
                select_sparse_mla_manifest(&mut planned, precision);
                select_card_plans(&mut planned, sms as u32).unwrap();
                let mut alternates = 0;
                for base in RECORD_BASES {
                    let case = format!("{base}, {precision}, {sms} SMs");
                    let alternate = precision == AttentionPrecision::Bf16 && sparse_mla_precision_stem(base).is_some();
                    alternates += usize::from(alternate);
                    let export = if alternate { format!("{base}_bf16") } else { base.to_owned() };
                    assert_eq!(programs.programs[base].spec.name, export, "main spec name: {case}");
                    assert_eq!(programs.export_name(base), Some(export.as_str()), "export_name: {case}");
                    assert_eq!(programs.card_specs.contains_key(base), base.contains("sparse_mla_decode"), "{case}");
                    for spec in programs.card_specs.get(base).into_iter().flatten() {
                        assert_eq!(spec.name, export, "card spec name: {case}");
                    }
                    // The scratch is still found, and planned, under the normal name.
                    let entry = planned["programs"].as_array().unwrap().iter().find(|e| e["name"] == base).unwrap();
                    assert_eq!(programs.spec(base).unwrap().scratch["scratch"],
                        entry["scratch_bytes_at_capacity"]["scratch"], "{case}");
                    assert!(!programs.contains(&format!("{base}_bf16")), "{case}");

                    mock.set(&library, b"mock_fail", 0);
                    let program = programs.program(base, &["p"]).unwrap();
                    assert_eq!((program.spec().name.as_str(), mock.last(&library, b"mock_loaded")),
                        (export.as_str(), export.clone()), "{case}");
                    let bound = programs.bound(base, &["p"]).unwrap();
                    assert_eq!(bound.spec.name, export, "{case}");
                    let mut errors = vec![programs.program(base, &["wrong"]).err().unwrap(),
                        programs.program(base, &["p", "p"]).err().unwrap()];
                    let null: [*mut c_void; 1] = [std::ptr::null_mut()];
                    for status in [0, -7] {
                        mock.set(&library, b"mock_fail", status);
                        // SAFETY: the mock ignores its pointers.
                        let launches = unsafe { [program.launch(&null, &[], std::ptr::null_mut()),
                            bound.launch(&null, &[], std::ptr::null_mut())] };
                        assert_eq!(mock.last(&library, b"mock_launched"), export, "{case}");
                        for launched in launches {
                            if status == 0 { launched.unwrap() } else { errors.push(launched.unwrap_err()) }
                        }
                    }
                    errors.push(programs.program(base, &["p"]).err().unwrap());
                    errors.push(programs.load_matching(|name| name == base).unwrap_err());
                    // SAFETY: these fail before the mock is called.
                    errors.extend(unsafe { [program.launch(&[], &[], std::ptr::null_mut()).unwrap_err(),
                        bound.launch(&[], &[], std::ptr::null_mut()).unwrap_err()] });
                    assert_eq!(errors.len(), 8, "{case}");
                    for error in errors {
                        let text = format!("{error:#}");
                        assert!(text.contains(&export) && text.contains("_bf16") == alternate, "error name: {case}: {text}");
                    }
                }
                assert_eq!(alternates, if precision == AttentionPrecision::Bf16 { 4 } else { 0 });
                // The attention plan also finds a program and both its card specs by the normal name.
                let name = "glmf_sparse_mla_decode_m64";
                let plan = AttentionReductionPlan::new(64, None, Some(8)).unwrap();
                let expected = programs.card_specs[name].clone().map(|spec|
                    spec.geometry["attention_plan_scratch"][0]["scratch"].as_u64().unwrap());
                let programs = programs.with_attention_plan(plan, |key| key == name).unwrap();
                assert_eq!(programs.card_specs[name].clone().map(|spec| spec.scratch["scratch"]), expected);
            }
        }
    }

    #[test]
    fn exported_exlr8_grouped_manifest_requires_runtime_l2_scalar() {
        // Unmodified grouped entries from the SM121 p0 WIP export that exposed the seal failure.
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/exlr8_grouped_programs_sm121.json"
        )).unwrap();
        let entries = manifest["programs"].as_array().unwrap();
        assert_eq!(entries.len(), 3);
        use super::super::exlr8::KernelFamily;
        for family in [KernelFamily::Glm, KernelFamily::GlmFlash] {
            for exported in entries {
                let mut entry = exported.clone();
                if family == KernelFamily::GlmFlash {
                    entry["name"] = entry["name"].as_str().unwrap().replacen("exlr8_", "exlr8_glmf_", 1).into();
                    entry["geometry"]["hidden"] = 4096.into();
                    entry["geometry"]["fc1_splits"] = 4.into();
                    entry["geometry"]["swiglu_limit"] = 10.0.into();
                    for pointer in entry["pointers"].as_array_mut().unwrap() {
                        pointer["shape"] = pointer["shape"].as_str().unwrap()
                            .replace("6144", "4096").replace(",6,", ",4,").into();
                    }
                    for name in ["fc1", "fc2"] {
                        entry["scratch_bytes_at_capacity"][name] =
                            (entry["scratch_bytes_at_capacity"][name].as_u64().unwrap() / 3 * 2).into();
                    }
                }
                let spec = ProgramSpec {
                    name: entry["name"].as_str().unwrap().to_owned(),
                    pointers: entry["pointers"].as_array().unwrap().iter()
                        .map(|p| p["name"].as_str().unwrap().to_owned()).collect(),
                    scalar_kinds: b"iiii".to_vec(),
                    scratch: entry["scratch_bytes_at_capacity"].as_object().unwrap().iter()
                        .map(|(name, bytes)| (name.clone(), bytes.as_u64().unwrap())).collect(),
                    capacity_rows: entry["capacity_rows"].as_u64().unwrap().try_into().unwrap(),
                    geometry: entry["geometry"].clone(),
                };
                validate_exlr8_entry(&spec, &entry).unwrap();
                for defect in ["missing", "renamed", "wrong_type", "reordered", "extra"] {
                    let mut broken = entry.clone();
                    let scalars = broken["scalars"].as_array_mut().unwrap();
                    match defect {
                        "missing" => { scalars.pop(); }
                        "renamed" => scalars[3]["name"] = "l2_size".into(),
                        "wrong_type" => scalars[3]["type"] = "int64".into(),
                        "reordered" => scalars.swap(2, 3),
                        "extra" => scalars.push(serde_json::json!({"name": "extra", "type": "int32"})),
                        _ => unreachable!(),
                    }
                    let error = validate_exlr8_entry(&spec, &broken).unwrap_err();
                    assert!(error.to_string().contains("EXLR8 scalar names or types disagree with ABI"),
                        "{} {defect}: {error}", spec.name);
                }
            }
    }
    }

    #[test]
    fn exlr8_scalar_layouts_follow_typed_kind_for_both_families() {
        use super::super::exlr8::{KernelFamily, KernelKind::*};
        for family in [KernelFamily::Glm, KernelFamily::GlmFlash] {
            for (kind, expected) in [
                (Decode, vec!["rows", "groups", "cta_limit"]),
                (Routed, vec!["rows", "cta_limit"]),
                (Shared, vec!["rows", "cta_limit"]),
                (Group, vec!["rows", "cta_limit"]),
                (SharedGroup, vec!["rows", "cta_limit"]),
                (GroupedGroup, vec!["rows", "cta_limit"]),
                (GroupedA16, vec!["rows", "cta_limit", "unit_limit", "l2_bytes"]),
                (GroupedA8, vec!["rows", "cta_limit", "unit_limit", "l2_bytes"]),
                (GroupedDecode, vec!["rows", "cta_limit", "unit_limit", "l2_bytes"]),
            ] {
                let spec = ProgramSpec { name: family.program(kind).into(), pointers: Vec::new(),
                    scalar_kinds: vec![b'i'; expected.len()], scratch: Default::default(),
                    capacity_rows: 64, geometry: serde_json::json!({}) };
                let (_, resolved) = KernelFamily::of(&spec).unwrap();
                let entry = serde_json::json!({"scalars": expected.iter().map(|name|
                    serde_json::json!({"name": name, "type": "int32"})).collect::<Vec<_>>()});
                validate_exlr8_scalars(resolved, &entry).unwrap();
                for defect in ["missing", "renamed", "wrong_type", "reordered", "extra"] {
                    let mut broken = entry.clone();
                    let scalars = broken["scalars"].as_array_mut().unwrap();
                    match defect {
                        "missing" => { scalars.pop(); }
                        "renamed" => scalars[0]["name"] = "unknown".into(),
                        "wrong_type" => scalars[0]["type"] = "int64".into(),
                        "reordered" => scalars.swap(0, 1),
                        "extra" => scalars.push(serde_json::json!({"name":"extra", "type":"int32"})),
                        _ => unreachable!(),
                    }
                    assert!(validate_exlr8_scalars(resolved, &broken).is_err(), "{} {defect}", spec.name);
                }
            }
        }
    }

    #[test]
    fn scalar_slots() {
        assert_eq!(Scalar::I32(-1).slot(), u64::MAX);
        assert_eq!(Scalar::F32(1.0).slot(), 0x3f80_0000);
        assert_eq!(c_string(b"abc\0def"), "abc");
    }

    #[test]
    fn indexed_context_uses_the_manifest_extent_not_the_pool_size() {
        let manifest = serde_json::json!({"capacities": {
            "decode_rows": 64, "prefill_rows": 4096, "max_context": 131072
        }});
        let limits = ProgramCapacities::from_manifest(&manifest).unwrap();
        assert_eq!(limits.decode_rows, Some(64));
        assert_eq!(limits.prefill_rows, Some(4096));
        for family in ["glm5", "glm5_flash", "qwen4"] {
            limits.require_context(family, 1).unwrap();
            limits.require_context(family, 131072).unwrap();
            let error = limits.require_context(family, 131073).unwrap_err();
            assert_eq!(error, ProgramCapacityError::ContextExceeded {
                family, requested: 131073, compiled: 131072,
            });
            assert!(error.to_string().contains("CUTEAFD_DSV4_MAX_CONTEXT=131073"));
        }
    }

    #[test]
    fn missing_or_invalid_index_extent_is_unsupported_before_allocation() {
        for manifest in [serde_json::json!({}), serde_json::json!({"capacities": {"decode_rows": 64}})] {
            assert_eq!(ProgramCapacities::from_manifest(&manifest).unwrap().require_context("glm5_flash", 1),
                Err(ProgramCapacityError::MissingContext { family: "glm5_flash" }));
        }
        for value in [serde_json::json!(0), serde_json::json!(-1), serde_json::json!(null),
            serde_json::json!(1.5), serde_json::json!("131072")] {
            assert_eq!(ProgramCapacities::from_manifest(&serde_json::json!({"capacities": {"max_context": value}})),
                Err(ProgramCapacityError::Invalid { field: "max_context" }));
        }
        assert!(ProgramCapacities { max_context: Some(131072), ..Default::default() }
            .require_context("qwen4", 0).is_err());
    }

    #[test]
    fn program_load_distinguishes_absent_device_symbol_from_failed_device_query() {
        let entry = serde_json::json!({
            "name": "probe_prog",
            "pointers": [{"name": "p"}],
            "scalars": []
        });
        // Minimal mock without `cuteafd_cuda_get_device` yields `Ok(None)`.
        let absent = RecordMock::new(std::slice::from_ref(&entry));
        let absent_lib = absent.library();
        let absent_programs = absent_lib.programs().unwrap().with_manifest(&absent.manifest).unwrap();
        let prog = absent_programs.program("probe_prog", &["p"]).unwrap();
        assert_eq!(prog.loaded_device_id(), None);
        assert_eq!(prog.current_device_id().unwrap(), None);

        // Library exporting `cuteafd_cuda_get_device` that fails must propagate the error.
        let parent = std::path::PathBuf::from(std::env::var_os("TMPDIR").expect("test TMPDIR"));
        let dir = tempfile::tempdir_in(parent).unwrap();
        let native_source = dir.path().join("fail_dev_native.c");
        let shared = dir.path().join("fail_dev.so");
        let kernels_source = dir.path().join("fail_dev_kernels.c");
        let kernels = dir.path().join("libcuteafd_kernels.so");
        let manifest = dir.path().join("PROGRAMS.json");
        std::fs::write(&native_source, r#"
int cuteafd_rdma_rc_endpoint_try_poll(void) { return 0; }
int cuteafd_set_expert_hidden(unsigned hidden) { (void)hidden; return 0; }
int cuteafd_cuda_get_device(int *device) { *device = -1; return 77; }
"#).unwrap();
        std::fs::write(&kernels_source, r#"
#include <stdint.h>
#include <string.h>
struct Info { char name[128]; uint32_t pointers, scalars; char kinds[16]; };
uint32_t cuteafd_kernels_program_count(void) { return 1; }
int32_t cuteafd_kernels_program_info(uint32_t i, struct Info *p) {
  (void)i; memset(p, 0, sizeof(*p)); strcpy(p->name, "probe_prog"); p->pointers = 1; return 0;
}
int32_t cuteafd_kernels_program_load(uint32_t i) { (void)i; return 0; }
int32_t cuteafd_kernels_program_launch(uint32_t i, void *const *p, const uint64_t *s, void *st) { (void)i;(void)p;(void)s;(void)st; return 0; }
"#).unwrap();
        for (src, out) in [(&native_source, &shared), (&kernels_source, &kernels)] {
            let output = std::process::Command::new("cc").args(["-shared", "-fPIC"])
                .arg(src).arg("-o").arg(out).output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        }
        std::fs::write(&manifest, serde_json::to_vec(&serde_json::json!({"programs": [entry]})).unwrap()).unwrap();
        // SAFETY: self-contained CPU-only mock libraries above.
        let failing_lib = unsafe { NativeLibrary::load(&shared).unwrap() };
        let failing_programs = failing_lib.programs().unwrap().with_manifest(&manifest).unwrap();
        let err = failing_programs.program("probe_prog", &["p"]).err().unwrap();
        assert!(format!("{err:#}").contains("cuteafd_cuda_get_device"), "{err:#}");
    }
}

type HeadLaunchFn = unsafe extern "C" fn(*mut c_void, *const u16, *const u16, *mut f32, i32, *mut c_void) -> i32;

/// The only native library a vocabulary projection will launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum HeadMode {
    Gemm = 0,
    TensorLt = 1,
}

/// cuBLAS vocabulary head at the model width with pedantic FP32 accumulation
/// (the reference promotes the projection to FP32); logits that need not
/// follow it may take the tensor-op launch ([`VocabularyHead::launch_tensor_op`]).
pub struct VocabularyHead<'a> {
    library: &'a NativeLibrary,
    handle: *mut c_void,
    launch: HeadLaunchFn,
    /// `cuteafd_vocabulary_head_launch_tensor_op`, when the native library has it.
    launch_tensor_op: Option<HeadLaunchFn>,
    launch_tensor_invariant: Option<HeadLaunchFn>,
}

/// Bytes of caller-owned cuBLAS workspace the head needs.
pub const VOCABULARY_HEAD_WORKSPACE: usize = 4 << 20;

impl NativeLibrary {
    /// # Safety
    /// `workspace` must be live device memory of at least
    /// [`VOCABULARY_HEAD_WORKSPACE`] bytes that outlives the head.
    pub unsafe fn vocabulary_head(&self, workspace: *mut c_void, width: u32, max_rows: u32, mode: HeadMode) -> Result<VocabularyHead<'_>> {
        let _failure_boundary = crate::memory_ledger::fault::boundary();
        type Create = unsafe extern "C" fn(*mut c_void, u64, i32, i32, i32, *mut *mut c_void) -> i32;
        let create = *unsafe { self.lib.get::<Create>(b"cuteafd_vocabulary_head_create") }?;
        let launch = *unsafe { self.lib.get(b"cuteafd_vocabulary_head_launch_width") }?;
        let launch_tensor_op = unsafe { self.lib.get(b"cuteafd_vocabulary_head_launch_tensor_op") }.ok().map(|f| *f);
        // SAFETY: this optional symbol has the same ABI as the other head launches.
        let launch_tensor_invariant = unsafe { self.lib.get(b"cuteafd_vocabulary_head_launch_tensor_invariant") }
            .ok().map(|f| *f);
        let (width, max_rows) = (i32::try_from(width)?, i32::try_from(max_rows)?);
        let mut handle = std::ptr::null_mut();
        let trace = crate::memory_ledger::physical_observation::Span::begin(self,
            match mode { HeadMode::Gemm => "vocabulary-blas-gemm-create", HeadMode::TensorLt => "vocabulary-blas-lt-create" },
            Some(crate::memory_ledger::Tag::workspace("shared/blas/vocabulary")), None, None);
        let status = unsafe {
            create(workspace, VOCABULARY_HEAD_WORKSPACE as u64, width, max_rows, mode as i32, &mut handle)
        };
        if status != 0 {
            return Err(crate::memory_ledger::capture_failure(
                anyhow::anyhow!("vocabulary head creation failed with {status}")));
        }
        if let Some(trace) = trace { trace.complete(Some(handle as usize)); }
        Ok(VocabularyHead { library: self, handle, launch, launch_tensor_op, launch_tensor_invariant })
    }
}

impl NativeLibrary {
    /// DeepSeek V4 routing from FP32 router logits (see
    /// `cuteafd_dsv4_router_select`): exactly one of `bias` (score layers) and
    /// `tid2eid` (hash layers, with `tokens`) is non-null.
    ///
    /// # Safety
    /// Every pointer is live device memory of its documented shape on the
    /// stream's device; `logits` may be rewritten in place.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dsv4_router_select(&self, logits: *mut c_void, bias: *const c_void, tid2eid: *const c_void,
        tokens: *const c_void, ids: *mut c_void, routing: *mut c_void, rows: usize, experts: usize, topk: usize,
        route_scale: f32, stream: *mut c_void) -> Result<()> {
        type Select = unsafe extern "C" fn(*mut c_void, *const c_void, *const c_void, *const c_void, *mut c_void,
            *mut c_void, i32, i32, i32, f32, *mut c_void) -> i32;
        let select = *unsafe { self.lib.get::<Select>(b"cuteafd_dsv4_router_select") }?;
        let status = unsafe {
            select(logits, bias, tid2eid, tokens, ids, routing, i32::try_from(rows)?, i32::try_from(experts)?,
                i32::try_from(topk)?, route_scale, stream)
        };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("DeepSeek V4 router select failed with {status}"))); }
        Ok(())
    }

    /// [`Self::dsv4_router_select`] with `sigmoid` selecting GLM's sigmoid
    /// scores (noaux_tc) instead of sqrtsoftplus.
    ///
    /// # Safety
    /// As [`Self::dsv4_router_select`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn router_select(&self, logits: *mut c_void, bias: *const c_void, tid2eid: *const c_void,
        tokens: *const c_void, ids: *mut c_void, routing: *mut c_void, rows: usize, experts: usize, topk: usize,
        route_scale: f32, sigmoid: bool, stream: *mut c_void) -> Result<()> {
        type Select = unsafe extern "C" fn(*mut c_void, *const c_void, *const c_void, *const c_void, *mut c_void,
            *mut c_void, i32, i32, i32, f32, i32, *mut c_void) -> i32;
        let select = *unsafe { self.lib.get::<Select>(b"cuteafd_router_select") }?;
        let status = unsafe {
            select(logits, bias, tid2eid, tokens, ids, routing, i32::try_from(rows)?, i32::try_from(experts)?,
                i32::try_from(topk)?, route_scale, i32::from(sigmoid), stream)
        };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("DeepSeek V4 router select failed with {status}"))); }
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::router_select`]: masks padded rows
    /// `row >= *live_rows_ptr` to `ids = UINT32_MAX, routing = 0.0f` before reading logits/bias.
    ///
    /// # Safety
    /// As [`Self::router_select`], plus `live_rows_ptr` (when non-null) points to a live 4-byte
    /// aligned `u32` in device memory on `stream`'s device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn router_select_live(&self, logits: *mut c_void, bias: *const c_void, tid2eid: *const c_void,
        tokens: *const c_void, ids: *mut c_void, routing: *mut c_void, rows: usize, experts: usize, topk: usize,
        route_scale: f32, sigmoid: bool, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        type Select = unsafe extern "C" fn(*mut c_void, *const c_void, *const c_void, *const c_void, *mut c_void,
            *mut c_void, i32, i32, i32, f32, i32, *const u32, *mut c_void) -> i32;
        let select = *unsafe { self.lib.get::<Select>(b"cuteafd_router_select_live") }?;
        let status = unsafe {
            select(logits, bias, tid2eid, tokens, ids, routing, i32::try_from(rows)?, i32::try_from(experts)?,
                i32::try_from(topk)?, route_scale, i32::from(sigmoid), live_rows_ptr, stream)
        };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("live router select failed with {status}"))); }
        Ok(())
    }

    /// Group-limited sigmoid/sqrtsoftplus bias routing (`cuteafd_router_select_grouped`):
    /// partitions `experts` into `n_group` contiguous groups, scores each group by the sum
    /// of its top-2 corrected scores (`score + bias`), keeps `topk_group` groups (lower group
    /// index wins ties), and selects global `topk` experts from surviving groups (lower expert
    /// index wins ties). Weights normalize uncorrected activated scores with `+ 1e-20` times
    /// `route_scale`.
    ///
    /// # Safety
    /// Device pointers of the documented sizes (`logits` `[rows, experts]`, `bias` `[experts]`,
    /// `ids` and `routing` `[rows, topk]`), 4-byte aligned, disjoint, and live until `stream` drains.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn router_select_grouped(&self, logits: *mut c_void, bias: *const c_void, ids: *mut c_void,
        routing: *mut c_void, rows: usize, experts: usize, topk: usize, n_group: usize, topk_group: usize,
        route_scale: f32, sigmoid: bool, stream: *mut c_void) -> Result<()> {
        type Select = unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void, *mut c_void,
            i32, i32, i32, i32, i32, f32, i32, *mut c_void) -> i32;
        let select = *unsafe { self.lib.get::<Select>(b"cuteafd_router_select_grouped") }?;
        let status = unsafe {
            select(logits, bias, ids, routing, i32::try_from(rows)?, i32::try_from(experts)?,
                i32::try_from(topk)?, i32::try_from(n_group)?, i32::try_from(topk_group)?,
                route_scale, i32::from(sigmoid), stream)
        };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("grouped router select failed with {status}"))); }
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::router_select_grouped`]: masks padded
    /// rows `row >= *live_rows_ptr` to `ids = UINT32_MAX, routing = 0.0f` before reading logits
    /// or bias. A null `live_rows_ptr` dispatches to [`Self::router_select_grouped`].
    ///
    /// # Safety
    /// As [`Self::router_select_grouped`], plus `live_rows_ptr` (when non-null) points to a live
    /// 4-byte aligned `u32` in device memory on `stream`'s device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn router_select_grouped_live(&self, logits: *mut c_void, bias: *const c_void, ids: *mut c_void,
        routing: *mut c_void, rows: usize, experts: usize, topk: usize, n_group: usize, topk_group: usize,
        route_scale: f32, sigmoid: bool, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        type Select = unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void, *mut c_void,
            i32, i32, i32, i32, i32, f32, i32, *const u32, *mut c_void) -> i32;
        let select = *unsafe { self.lib.get::<Select>(b"cuteafd_router_select_grouped_live") }?;
        let status = unsafe {
            select(logits, bias, ids, routing, i32::try_from(rows)?, i32::try_from(experts)?,
                i32::try_from(topk)?, i32::try_from(n_group)?, i32::try_from(topk_group)?,
                route_scale, i32::from(sigmoid), live_rows_ptr, stream)
        };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("live grouped router select failed with {status}"))); }
        Ok(())
    }
}

impl NativeLibrary {
    /// Softmax top-`topk` routing (Qwen, `cuteafd_router_select_softmax`):
    /// FP32 `logits` [rows, experts] (rounded to BF16 first with
    /// `round_bf16`), U32 `ids` and FP32 `routing` [rows, topk] = the top-k
    /// softmax probabilities renormalized over the top-k (BF16-rounded with
    /// `round_bf16`) times `route_scale`.
    ///
    /// # Safety
    /// Device pointers of those sizes, live until the stream drains.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn router_select_softmax(&self, logits: *const c_void, ids: *mut c_void, routing: *mut c_void,
        rows: usize, experts: usize, topk: usize, route_scale: f32, round_bf16: bool, stream: *mut c_void)
        -> Result<()> {
        type Select = unsafe extern "C" fn(*const c_void, *mut c_void, *mut c_void, i32, i32, i32, f32, i32,
            *mut c_void) -> i32;
        let select = *unsafe { self.lib.get::<Select>(b"cuteafd_router_select_softmax") }?;
        let status = unsafe {
            select(logits, ids, routing, i32::try_from(rows)?, i32::try_from(experts)?, i32::try_from(topk)?,
                route_scale, i32::from(round_bf16), stream)
        };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("softmax router select failed with {status}"))); }
        Ok(())
    }

    /// [`Self::router_select_softmax`] (`round_bf16`, one 512-thread block per row) of FoldScores'
    /// logits, folded from the Qwen4 MoE split-K router partials (`[splits, part_rows, experts]` FP32)
    /// inside the same launch (`cuteafd_router_fold_select_softmax`, #552 stage 3).
    ///
    /// # Safety
    /// `partials` holds `splits * part_rows * experts` FP32 values; otherwise as
    /// [`Self::router_select_softmax`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn router_fold_select_softmax(&self, partials: *const c_void, splits: usize, part_rows: usize,
        ids: *mut c_void, routing: *mut c_void, rows: usize, experts: usize, topk: usize, route_scale: f32,
        stream: *mut c_void) -> Result<()> {
        type Select = unsafe extern "C" fn(*const c_void, i32, i32, *mut c_void, *mut c_void, i32, i32, i32, f32,
            *mut c_void) -> i32;
        let select = *unsafe { self.lib.get::<Select>(b"cuteafd_router_fold_select_softmax") }?;
        let status = unsafe {
            select(partials, i32::try_from(splits)?, i32::try_from(part_rows)?, ids, routing, i32::try_from(rows)?,
                i32::try_from(experts)?, i32::try_from(topk)?, route_scale, stream)
        };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("fused fold block router select failed with {status}"))); }
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::router_select_softmax`].
    ///
    /// # Safety
    /// As [`Self::router_select_softmax`], plus `live_rows_ptr` (when non-null) points to a live
    /// 4-byte aligned `u32` in device memory on `stream`'s device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn router_select_softmax_live(&self, logits: *const c_void, ids: *mut c_void, routing: *mut c_void,
        rows: usize, experts: usize, topk: usize, route_scale: f32, round_bf16: bool,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        type Select = unsafe extern "C" fn(*const c_void, *mut c_void, *mut c_void, i32, i32, i32, f32, i32,
            *const u32, *mut c_void) -> i32;
        let select = *unsafe { self.lib.get::<Select>(b"cuteafd_router_select_softmax_live") }?;
        let status = unsafe {
            select(logits, ids, routing, i32::try_from(rows)?, i32::try_from(experts)?, i32::try_from(topk)?,
                route_scale, i32::from(round_bf16), live_rows_ptr, stream)
        };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("live softmax router select failed with {status}"))); }
        Ok(())
    }
}

/// dSpark drafter kernels (native/families/deepseek_v4/cuda/dsv4_dspark.cu).
impl NativeLibrary {
    /// `out` BF16 [rows, cols] = FP8 E4M3 `w` [rows, cols] times its FP32
    /// 128x128 block `scale` [ceil(rows/128), ceil(cols/128)].
    ///
    /// # Safety
    /// Every pointer is live device memory of its shape on the stream's device.
    pub unsafe fn fp8_block_dequant(&self, w: *const c_void, scale: *const c_void, out: *mut c_void, rows: usize,
        cols: usize, stream: *mut c_void) -> Result<()> {
        type Dequant = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, i32, *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<Dequant>(b"cuteafd_fp8_block_dequant") }?;
        let status = unsafe { f(w, scale, out, i32::try_from(rows)?, i32::try_from(cols)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("FP8 block dequantization failed with {status}"))); }
        Ok(())
    }

    /// Load-time BF16 -> E4M3 quantization of `count` scale units (the `Job`
    /// ABI of native/shared/cuda/fp8_load_quant.h), each reading device-visible
    /// (pinned or mapped host) source fragments and writing its final rows and
    /// scales; bit-for-bit the coordinator loaders' host rule.
    ///
    /// # Safety
    /// `jobs` holds `count` valid jobs in device-visible memory; every source,
    /// value and scale pointer they name stays live and unaliased until the
    /// stream drains. Values and scales are on the stream's device.
    pub unsafe fn fp8_load_quant(&self, jobs: *const c_void, count: usize, stream: *mut c_void) -> Result<()> {
        type Quant = unsafe extern "C" fn(*const c_void, i32, *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<Quant>(b"cuteafd_fp8_load_quant") }?;
        let status = unsafe { f(jobs, i32::try_from(count)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("FP8 load quantization failed with {status}"))); }
        Ok(())
    }

    /// BF16 `src` (device-visible, e.g. pinned host) widened to F32 `dst` (exact).
    ///
    /// # Safety
    /// `src` holds `n` BF16 values and `dst` `n` F32 on the stream's device, live until it drains.
    pub unsafe fn load_widen_bf16_f32(&self, src: *const c_void, dst: *mut c_void, n: usize, stream: *mut c_void)
        -> Result<()> {
        type Widen = unsafe extern "C" fn(*const c_void, *mut c_void, i64, *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<Widen>(b"cuteafd_load_widen_bf16_f32") }?;
        let status = unsafe { f(src, dst, i64::try_from(n)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("BF16 load widening failed with {status}"))); }
        Ok(())
    }

    /// `n` F32 values in `src` (device-visible) narrowed to BF16 (round to
    /// nearest even, NaN quieted) into `dst` on the current device.
    ///
    /// # Safety
    /// `src` holds `n` F32 and `dst` room for `n` BF16, live through the stream.
    pub unsafe fn load_narrow_f32_bf16(&self, src: *const c_void, dst: *mut c_void, n: usize, stream: *mut c_void)
        -> Result<()> {
        let narrow = self.f32_bf16_narrow()?;
        // SAFETY: caller provides the typed live storage on the current device.
        unsafe { narrow.launch(src, dst, n, stream) }
    }

    /// Checked I64 -> I32 conversion; `invalid` is zero on entry and becomes
    /// one when a source value is out of range. Inspect only after draining.
    ///
    /// # Safety
    /// `src` holds `n` I64, `dst` holds `n` I32, and `invalid` is a device-visible
    /// U32; all are aligned, disjoint, and live through completion on `stream`.
    pub unsafe fn load_narrow_i64_i32(&self, src: *const c_void, dst: *mut c_void,
        n: usize, invalid: *mut c_void, stream: *mut c_void) -> Result<()> {
        type Narrow = unsafe extern "C" fn(*const c_void, *mut c_void, i64, *mut c_void, *mut c_void) -> i32;
        // SAFETY: the symbol has this stable shared native ABI.
        let narrow = *unsafe { self.lib.get::<Narrow>(b"cuteafd_load_narrow_i64_i32") }?;
        // SAFETY: typed live storage is guaranteed by the caller.
        let status = unsafe { narrow(src, dst, i64::try_from(n)?, invalid, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("I64 load narrowing launch failed with {status}"))); }
        Ok(())
    }

    /// `n` BF16 pairs `a[i]`, `b[i]` (device-visible) promoted to F32 and
    /// multiplied once into `dst` (F32) on the current device.
    ///
    /// # Safety
    /// `a` and `b` hold `n` BF16 and `dst` room for `n` F32, live through the stream.
    pub unsafe fn load_bf16_product_f32(&self, a: *const c_void, b: *const c_void, dst: *mut c_void, n: usize,
        stream: *mut c_void) -> Result<()> {
        type Product = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i64, *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<Product>(b"cuteafd_load_bf16_product_f32") }?;
        let status = unsafe { f(a, b, dst, i64::try_from(n)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("BF16 load product failed with {status}"))); }
        Ok(())
    }

    /// Transpose already encoded checkpoint values or their F32 scale grid.
    ///
    /// # Safety
    /// The mapped source and device destination must outlive the stream.
    pub unsafe fn load_transpose_window(&self, src: &[u8], dst: CuteafdDeviceBuffer, element: usize,
        n: usize, k: usize, k0: usize, rows: usize, stream: *mut c_void) -> Result<()> {
        ensure!(matches!(element, 1|4) && n > 0 && k > 0 && rows > 0
            && k0.checked_add(rows).is_some_and(|end| end <= k)
            && n.checked_mul(rows).and_then(|v| v.checked_mul(element)) == Some(src.len())
            && n.checked_mul(k).and_then(|v| v.checked_mul(element)) == Some(dst.bytes),
            "transposed native window differs from owner");
        type Transpose = unsafe extern "C" fn(*const u8,*mut c_void,i32,i32,i32,i32,i32,*mut c_void)->i32;
        // SAFETY: exported by fp8_load_quant.cu with this signature.
        let load = *unsafe { self.lib.get::<Transpose>(b"cuteafd_load_transpose_window") }?;
        let status = unsafe { load(src.as_ptr(), dst.ptr, element.try_into()?, n.try_into()?, k.try_into()?,
            k0.try_into()?, rows.try_into()?, stream) };
        ensure!(status == 0, "native weight transpose failed with {status}");
        Ok(())
    }

    /// Transpose a mapped [rows,n] BF16 window into the final [n,k] owner.
    /// A scale destination selects the FP8-compact block-amax conversion.
    ///
    /// # Safety
    /// The source must be device-visible. All operands must outlive the stream.
    pub unsafe fn load_input_major_bf16(&self, src: &[u8], dst: CuteafdDeviceBuffer,
        scales: Option<CuteafdDeviceBuffer>, n: usize, k: usize, k0: usize, rows: usize,
        stream: *mut c_void) -> Result<()> {
        let elements = n.checked_mul(k).context("input-major destination overflow")?;
        ensure!(n > 0 && k > 0 && rows > 0 && [n,k,k0,rows].iter().all(|x| x%128 == 0)
            && k0.checked_add(rows).is_some_and(|end| end <= k)
            && n.checked_mul(rows).and_then(|v| v.checked_mul(2)) == Some(src.len())
            && elements.checked_mul(if scales.is_some() { 1 } else { 2 }) == Some(dst.bytes)
            && scales.is_none_or(|s| s.device_id == dst.device_id && s.bytes == elements/16384*4),
            "input-major window differs from its admitted operand");
        type Load = unsafe extern "C" fn(*const u8, *mut c_void, *mut f32, i32, i32, i32, i32, *mut c_void) -> i32;
        // SAFETY: exported by fp8_load_quant.cu with this signature.
        let load = *unsafe { self.lib.get::<Load>(b"cuteafd_load_input_major_bf16") }?;
        let status = unsafe { load(src.as_ptr(), dst.ptr, scales.map_or(std::ptr::null_mut(), |s| s.ptr.cast()),
            n.try_into()?, k.try_into()?, k0.try_into()?, rows.try_into()?, stream) };
        ensure!(status == 0, "input-major weight load failed with {status}");
        Ok(())
    }

    /// Staged EXL3 trellis rows (`rows` K16 rows of `tiles` 16x16 tiles of
    /// `tile_bytes`, checkpoint order) reordered into a native shard `dst` of
    /// `k16` K16 rows at local row `k0`: `side` 0 output [N128][K16][8],
    /// 1 input [K128][N128][8][8] (`cuteafd_load_quant::trellis_tile`).
    ///
    /// # Safety
    /// `src` (device-visible) holds the staged rows and `dst` (current device)
    /// the whole shard, both live until the stream drains.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn load_trellis_tiles(&self, src: *const c_void, dst: *mut c_void, rows: usize, k0: usize,
        tiles: usize, tile_bytes: usize, side: i32, k16: usize, stream: *mut c_void) -> Result<()> {
        type Tiles = unsafe extern "C" fn(*const c_void, *mut c_void, i64, i64, i64, i64, i32, i64, *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<Tiles>(b"cuteafd_load_trellis_tiles") }?;
        let status = unsafe { f(src, dst, i64::try_from(rows)?, i64::try_from(k0)?, i64::try_from(tiles)?,
            i64::try_from(tile_bytes)?, side, i64::try_from(k16)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("EXL3 trellis tile reorder failed with {status}"))); }
        Ok(())
    }

    /// MLA `kv_b` [heads * (nope + v), lat] (BF16, device-visible) absorbed per head
    /// into `uk` [heads][lat][nope] and `uv` [heads][v][lat] for heads `h0..h0 + heads`.
    ///
    /// # Safety
    /// `kv_b` holds the whole tensor; `uk`/`uv` hold `heads` heads on the stream's
    /// device; all live until the stream drains.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn load_kvb_absorb(&self, kv_b: *const c_void, uk: *mut c_void, uv: *mut c_void, h0: usize,
        heads: usize, nope: usize, v: usize, lat: usize, stream: *mut c_void) -> Result<()> {
        type Absorb = unsafe extern "C" fn(*const c_void, *mut c_void, *mut c_void, i64, i64, i64, i64, i64, *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<Absorb>(b"cuteafd_load_kvb_absorb") }?;
        let status = unsafe { f(kv_b, uk, uv, i64::try_from(h0)?, i64::try_from(heads)?, i64::try_from(nope)?,
            i64::try_from(v)?, i64::try_from(lat)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("kv_b load absorption failed with {status}"))); }
        Ok(())
    }

    /// Pack an already sharded transposed BF16 KV-B matrix into its final MLA arena views.
    ///
    /// # Safety
    /// `kv_b` holds `[lat, heads * (nope + v)]`; `uk` and `uv` hold disjoint
    /// `[heads, lat, nope]` and `[heads, v, lat]` outputs. All are live on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn load_kvb_absorb_transposed(&self, kv_b: *const c_void, uk: *mut c_void, uv: *mut c_void,
        heads: usize, nope: usize, v: usize, lat: usize, stream: *mut c_void) -> Result<()> {
        type Pack = unsafe extern "C" fn(*const c_void, *mut c_void, *mut c_void, i64, i64, i64, i64, *mut c_void) -> i32;
        // SAFETY: the symbol's native signature matches Pack and the caller owns the buffers.
        let pack = *unsafe { self.lib.get::<Pack>(b"cuteafd_load_kvb_absorb_transposed") }?;
        let status = unsafe { pack(kv_b, uk, uv, i64::try_from(heads)?, i64::try_from(nope)?,
            i64::try_from(v)?, i64::try_from(lat)?, stream) };
        self.status_to_result("cuteafd_load_kvb_absorb_transposed", status)
    }

    /// FP8 MLA `kv_b` rows of `heads` heads (E4M3 `[heads * (nope + v), lat]`, the
    /// first at kv_b row `row0`) with the whole tensor's FP32 128x128 `grid` (both
    /// device-visible) split per head into the GLM FP8 programs' `uk`
    /// `[heads][lat][nope]` + `uk_scale` `[heads][lat][nope / 64]` and `uv`
    /// `[heads][v][lat]` + `uv_scale` `[heads][v][lat / 64]`: bytes unchanged,
    /// scales the grid entry of each 64-wide tile.
    ///
    /// # Safety
    /// `kv_b` holds the staged heads' rows and `grid` the whole grid; the four outputs hold `heads`
    /// heads on the stream's device; all live until the stream drains.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn load_kvb_split_fp8(&self, kv_b: *const c_void, grid: *const c_void, uk: *mut c_void,
        uk_scale: *mut c_void, uv: *mut c_void, uv_scale: *mut c_void, row0: usize, heads: usize, nope: usize,
        v: usize, lat: usize, stream: *mut c_void) -> Result<()> {
        type Split = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, *mut c_void, *mut c_void,
            *mut c_void, i64, i64, i64, i64, i64, *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<Split>(b"cuteafd_load_kvb_split_fp8") }?;
        let status = unsafe { f(kv_b, grid, uk, uk_scale, uv, uv_scale, i64::try_from(row0)?, i64::try_from(heads)?,
            i64::try_from(nope)?, i64::try_from(v)?, i64::try_from(lat)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("FP8 kv_b split failed with {status}"))); }
        Ok(())
    }

    /// The load-quantization `Job` ABI: (job bytes, segment bytes, max columns).
    pub fn fp8_load_quant_abi(&self) -> Result<(u64, u64, u64)> {
        type Abi = unsafe extern "C" fn(*mut u64, *mut u64, *mut u64) -> i32;
        let f = *unsafe { self.lib.get::<Abi>(b"cuteafd_fp8_load_quant_abi") }?;
        let (mut job, mut segment, mut cols) = (0, 0, 0);
        // SAFETY: three writable u64 outputs.
        let status = unsafe { f(&mut job, &mut segment, &mut cols) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("FP8 load quantization ABI query failed with {status}"))); }
        Ok((job, segment, cols))
    }

    /// FP32 128x128 block `grid` [ceil(rows/128), kb] widened to per-row scales
    /// stored K-block major, `kmajor` [kb, rows] (exact gather).
    ///
    /// # Safety
    /// Both pointers are live device memory of those shapes on the stream's device.
    pub unsafe fn fp8_grid_kmajor(&self, grid: *const c_void, kmajor: *mut c_void, rows: usize, kb: usize,
        stream: *mut c_void) -> Result<()> {
        type Widen = unsafe extern "C" fn(*const c_void, *mut c_void, i64, i64, *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<Widen>(b"cuteafd_fp8_grid_kmajor") }?;
        let status = unsafe { f(grid, kmajor, i64::try_from(rows)?, i64::try_from(kb)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("FP8 K-major grid widening failed with {status}"))); }
        Ok(())
    }

    /// Per-row FP32 scales gathered from `grid` [*, grid_cols] (columns
    /// `col0..col0 + kb` of row `index[r]`, or zero for `u32::MAX`) into
    /// `row_major` [rows, kb] and/or `k_major` [kb, rows] (null to skip).
    ///
    /// # Safety
    /// Every non-null pointer is a live device buffer of its shape (`index`:
    /// `rows` u32) on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn load_scale_gather(&self, grid: *const c_void, index: *const c_void, row_major: *mut c_void,
        k_major: *mut c_void, rows: usize, kb: usize, grid_cols: usize, col0: usize, stream: *mut c_void) -> Result<()> {
        type Gather = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, *mut c_void, i64, i64, i64, i64,
            *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<Gather>(b"cuteafd_load_scale_gather") }?;
        let status = unsafe { f(grid, index, row_major, k_major, i64::try_from(rows)?, i64::try_from(kb)?,
            i64::try_from(grid_cols)?, i64::try_from(col0)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("load-time scale gather failed with {status}"))); }
        Ok(())
    }

    /// BF16 `w` [rows, cols] -> E4M3 `q` [rows, cols] with FP32 128x128 block
    /// `scale` [ceil(rows/128), ceil(cols/128)] (amax / 448 per block), the
    /// inverse of [`Self::fp8_block_dequant`].
    ///
    /// # Safety
    /// Every pointer is live device memory of its shape on the stream's device.
    pub unsafe fn fp8_block_quant(&self, w: *const c_void, q: *mut c_void, scale: *mut c_void, rows: usize,
        cols: usize, stream: *mut c_void) -> Result<()> {
        type Quant = unsafe extern "C" fn(*const c_void, *mut c_void, *mut c_void, i32, i32, *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<Quant>(b"cuteafd_fp8_block_quant") }?;
        let status = unsafe { f(w, q, scale, i32::try_from(rows)?, i32::try_from(cols)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("FP8 block quantization failed with {status}"))); }
        Ok(())
    }

    /// BF16 `w` [rows, cols] -> E4M3 `q` [rows, cols] with FP32 `scale`
    /// [rows, cols / 128], one per row and 128-wide K block (amax / 448),
    /// the layout of the MmaFp8Gemv row-scale programs. `cols % 128 == 0`.
    ///
    /// # Safety
    /// Every pointer is live device memory of its shape on the stream's device.
    pub unsafe fn fp8_row_quant(&self, w: *const c_void, q: *mut c_void, scale: *mut c_void, rows: usize,
        cols: usize, stream: *mut c_void) -> Result<()> {
        type Quant = unsafe extern "C" fn(*const c_void, *mut c_void, *mut c_void, i32, i32, *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<Quant>(b"cuteafd_fp8_row_quant") }?;
        let status = unsafe { f(w, q, scale, i32::try_from(rows)?, i32::try_from(cols)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("FP8 row quantization failed with {status}"))); }
        Ok(())
    }

    /// [`Self::fp8_block_quant`] / [`Self::fp8_row_quant`] under scale `rule`
    /// (0 amax / 448, 1 the smallest power of two >= it, 2 whichever of the
    /// two leaves the smaller squared error per block); `row` selects the
    /// per-row x 128-K layout.
    ///
    /// # Safety
    /// Every pointer is live device memory of its shape on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp8_quant_rule(&self, w: *const c_void, q: *mut c_void, scale: *mut c_void, rows: usize,
        cols: usize, row: bool, rule: i32, stream: *mut c_void) -> Result<()> {
        type Quant = unsafe extern "C" fn(*const c_void, *mut c_void, *mut c_void, i32, i32, i32, *mut c_void) -> i32;
        let name: &[u8] = if row { b"cuteafd_fp8_row_quant_rule" } else { b"cuteafd_fp8_block_quant_rule" };
        let f = *unsafe { self.lib.get::<Quant>(name) }?;
        let status = unsafe { f(w, q, scale, i32::try_from(rows)?, i32::try_from(cols)?, rule, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("FP8 quantization (rule {rule}) failed with {status}"))); }
        Ok(())
    }

    /// Row128 FP8 quantization with one or two identical stores per scale unit.
    ///
    /// # Safety
    /// As [`Self::fp8_row_quant`], with scales [rows, cols / 128 * scale_repeat].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp8_row_quant_repeat(&self, w: *const c_void, q: *mut c_void, scale: *mut c_void,
        rows: usize, cols: usize, rule: i32, scale_repeat: usize, stream: *mut c_void) -> Result<()> {
        anyhow::ensure!(matches!(scale_repeat, 1 | 2), "FP8 scale repetition must be one or two");
        type Quant = unsafe extern "C" fn(*const c_void, *mut c_void, *mut c_void, i32, i32, i32, i32, *mut c_void) -> i32;
        // SAFETY: the native symbol has this signature and the caller owns all spans.
        let f = *unsafe { self.lib.get::<Quant>(b"cuteafd_fp8_row_quant_repeat") }?;
        let status = unsafe { f(w, q, scale, i32::try_from(rows)?, i32::try_from(cols)?, rule,
            i32::try_from(scale_repeat)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("FP8 row quantization repeat failed with {status}"))); }
        Ok(())
    }

    /// Mean over the four mHC copies of `rows` stream rows [rows, 4, hidden]
    /// into columns `offset..offset + hidden` of `out` [rows, stride], BF16.
    ///
    /// # Safety
    /// Both buffers are live device memory of those shapes on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dsv4_hc_mean(&self, stream: *const c_void, out: *mut c_void, rows: usize, hidden: usize,
        stride: usize, offset: usize, cuda_stream: *mut c_void) -> Result<()> {
        type HcMean = unsafe extern "C" fn(*const c_void, *mut c_void, i32, i32, i32, i32, *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<HcMean>(b"cuteafd_dsv4_hc_mean") }?;
        let status = unsafe {
            f(stream, out, i32::try_from(rows)?, i32::try_from(hidden)?, i32::try_from(stride)?,
                i32::try_from(offset)?, cuda_stream)
        };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("dSpark hc mean failed with {status}"))); }
        Ok(())
    }

    /// `out` [rows, n] BF16 = RMSNorm(x [rows, k] BF16 @ w^T) * norm, `w` FP8
    /// E4M3 [n, k] with UE8M0 128x128 block `scale`; `work` holds rows * n FP32.
    ///
    /// # Safety
    /// Every pointer is live device memory of its shape on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dsv4_fp8_linear_rmsnorm(&self, x: *const c_void, w: *const c_void, scale: *const c_void,
        norm: *const c_void, out: *mut c_void, work: *mut c_void, rows: usize, n: usize, k: usize, eps: f32,
        cuda_stream: *mut c_void) -> Result<()> {
        type Linear = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *mut c_void,
            *mut c_void, i32, i32, i32, f32, *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<Linear>(b"cuteafd_dsv4_fp8_linear_rmsnorm") }?;
        let status = unsafe {
            f(x, w, scale, norm, out, work, i32::try_from(rows)?, i32::try_from(n)?, i32::try_from(k)?, eps, cuda_stream)
        };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("dSpark main projection failed with {status}"))); }
        Ok(())
    }

    /// Workspace bytes [`Self::dsv4_markov_drafts`] needs for `sequences`.
    pub fn dsv4_markov_workspace(&self, sequences: usize) -> Result<usize> {
        type Workspace = unsafe extern "C" fn(i32) -> u64;
        let f = *unsafe { self.lib.get::<Workspace>(b"cuteafd_dsv4_markov_workspace") }?;
        Ok(usize::try_from(unsafe { f(i32::try_from(sequences)?) })?)
    }

    /// Greedy dSpark drafts [sequences, block] U32 from head `logits`
    /// [sequences * block, vocab] FP32 and the Markov head (`w1`, `w2` BF16
    /// [vocab, rank]); step 0 conditions on `first` [sequences] U32.
    ///
    /// # Safety
    /// Every pointer is live device memory of its shape on the stream's device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dsv4_markov_drafts(&self, logits: *const c_void, w1: *const c_void, w2: *const c_void,
        first: *const c_void, drafts: *mut c_void, workspace: *mut c_void, sequences: usize, block: usize,
        vocab: usize, rank: usize, cuda_stream: *mut c_void) -> Result<()> {
        type Drafts = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *mut c_void,
            *mut c_void, i32, i32, i32, i32, *mut c_void) -> i32;
        let f = *unsafe { self.lib.get::<Drafts>(b"cuteafd_dsv4_markov_drafts") }?;
        let status = unsafe {
            f(logits, w1, w2, first, drafts, workspace, i32::try_from(sequences)?, i32::try_from(block)?,
                i32::try_from(vocab)?, i32::try_from(rank)?, cuda_stream)
        };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("dSpark Markov drafts failed with {status}"))); }
        Ok(())
    }
}

impl NativeLibrary {
    /// [`Self::vocabulary_head`] for a `vocab`-row head (GLM: 154880).
    ///
    /// # Safety
    /// As [`Self::vocabulary_head`].
    pub unsafe fn vocabulary_head_rows(&self, workspace: *mut c_void, width: u32, max_rows: u32, vocab: u32, mode: HeadMode)
        -> Result<VocabularyHead<'_>> {
        let _failure_boundary = crate::memory_ledger::fault::boundary();
        type Create = unsafe extern "C" fn(*mut c_void, u64, i32, i32, i32, i32, *mut *mut c_void) -> i32;
        let create = *unsafe { self.lib.get::<Create>(b"cuteafd_vocabulary_head_create_vocab") }?;
        let launch = *unsafe { self.lib.get(b"cuteafd_vocabulary_head_launch_width") }?;
        let launch_tensor_op = unsafe { self.lib.get(b"cuteafd_vocabulary_head_launch_tensor_op") }.ok().map(|f| *f);
        // SAFETY: this optional symbol has the same ABI as the other head launches.
        let launch_tensor_invariant = unsafe { self.lib.get(b"cuteafd_vocabulary_head_launch_tensor_invariant") }
            .ok().map(|f| *f);
        let (width, max_rows, vocab) = (i32::try_from(width)?, i32::try_from(max_rows)?, i32::try_from(vocab)?);
        let mut handle = std::ptr::null_mut();
        let trace = crate::memory_ledger::physical_observation::Span::begin(self,
            match mode { HeadMode::Gemm => "vocabulary-blas-gemm-create", HeadMode::TensorLt => "vocabulary-blas-lt-create" },
            Some(crate::memory_ledger::Tag::workspace("shared/blas/vocabulary")), None, None);
        let status = unsafe {
            create(workspace, VOCABULARY_HEAD_WORKSPACE as u64, width, max_rows, vocab, mode as i32, &mut handle)
        };
        if status != 0 {
            return Err(crate::memory_ledger::capture_failure(
                anyhow::anyhow!("vocabulary head creation failed with {status}")));
        }
        if let Some(trace) = trace { trace.complete(Some(handle as usize)); }
        Ok(VocabularyHead { library: self, handle, launch, launch_tensor_op, launch_tensor_invariant })
    }
}

impl VocabularyHead<'_> {
    /// BF16 target projection with one fixed cuBLASLt tile and reduction per head.
    /// Unlike the drafter's heuristic route, row count never selects another algorithm.
    ///
    /// # Safety
    /// As [`Self::launch`]. Serialize handle/workspace use; both must outlive all
    /// captured graphs and pending launches.
    pub unsafe fn launch_tensor_invariant(&self, input: *const u16, weight: *const u16,
        logits: *mut f32, rows: u32, stream: *mut c_void) -> Result<()> {
        let launch = self.launch_tensor_invariant.context(
            "this native library has no fixed tensor vocabulary head (rebuild it with this checkout)")?;
        // SAFETY: the caller guarantees buffer, device and stream lifetimes.
        let status = unsafe { launch(self.handle, input, weight, logits, i32::try_from(rows)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("fixed tensor vocabulary head launch of {rows} rows failed with {status}"))); }
        Ok(())
    }

    /// # Safety
    /// `input` BF16 [rows, width], `weight` BF16 [vocab, width] and `logits`
    /// FP32 [rows, vocab] must be live device memory on the head's device.
    pub unsafe fn launch(&self, input: *const u16, weight: *const u16, logits: *mut f32, rows: u32,
        stream: *mut c_void) -> Result<()> {
        let status = unsafe { (self.launch)(self.handle, input, weight, logits, i32::try_from(rows)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("vocabulary head launch failed with {status}"))); }
        Ok(())
    }

    /// [`Self::launch`] as a BF16 tensor-core GEMM with FP32 accumulation and
    /// FP32 logits, reading the head once for every row count. For logits that
    /// need not follow the reference's FP32 promotion, such as a drafter's,
    /// whose proposals the target verifies; the caller chooses.
    ///
    /// # Safety
    /// As [`Self::launch`].
    pub unsafe fn launch_tensor_op(&self, input: *const u16, weight: *const u16, logits: *mut f32, rows: u32,
        stream: *mut c_void) -> Result<()> {
        let launch = self.launch_tensor_op.context(
            "this native library has no cuteafd_vocabulary_head_launch_tensor_op (rebuild it with this checkout)")?;
        let status = unsafe { launch(self.handle, input, weight, logits, i32::try_from(rows)?, stream) };
        if status != 0 { return Err(crate::memory_ledger::capture_failure(anyhow::anyhow!("tensor-op vocabulary head launch of {rows} rows failed with {status}"))); }
        Ok(())
    }
}

impl Drop for VocabularyHead<'_> {
    fn drop(&mut self) {
        type Destroy = unsafe extern "C" fn(*mut c_void) -> i32;
        // SAFETY: the handle came from the matching create entry point.
        if let Ok(destroy) = unsafe { self.library.lib.get::<Destroy>(b"cuteafd_v41_markov_destroy") } {
            let trace = crate::memory_ledger::physical_observation::Span::begin(self.library,
                "vocabulary-blas-destroy", Some(crate::memory_ledger::Tag::workspace("shared/blas/vocabulary")),
                None, Some(self.handle as usize));
            let status = unsafe { destroy(self.handle) };
            if status == 0 { if let Some(trace) = trace { trace.complete(None); } }
        }
    }
}

#[cfg(test)]
mod kernels_dso_tests {
    use super::*;
    use std::process::Command;

    fn test_tempdir() -> tempfile::TempDir {
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        tempfile::tempdir_in(base).expect("create tempdir for kernels_dso_tests")
    }

    fn compile_so(source: &Path, output: &Path, extra_args: &[&str]) {
        let mut cmd = Command::new("cc");
        cmd.args(["-shared", "-fPIC", "-O2"]).args(extra_args).arg(source).arg("-o").arg(output);
        let out = cmd.output().expect("invoke cc");
        assert!(
            out.status.success(),
            "cc failed for {}: {}",
            output.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn build_split_native(dir: &Path, rel_path: &str, event_file: &Path) -> PathBuf {
        let so = dir.join(rel_path);
        std::fs::create_dir_all(so.parent().unwrap()).unwrap();
        let src = so.with_extension("c");
        let ev = event_file.to_str().unwrap();
        std::fs::write(
            &src,
            format!(
                r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static _Thread_local int current_dev = 0;
typedef struct {{
  const char *api, *domain, *file;
  int32_t line, code;
  size_t bytes;
  int32_t bytes_known;
  uintptr_t handle;
}} mem_failure_t;
typedef void (*mem_cb_t)(const mem_failure_t*);
static mem_cb_t g_cb = 0;
static void log_event(char c) {{
  FILE *f = fopen("{ev}", "a");
  if (f) {{ fputc(c, f); fclose(f); }}
}}
__attribute__((destructor)) static void on_unload(void) {{ log_event('N'); }}
int cuteafd_rdma_rc_endpoint_try_poll(void) {{ return 0; }}
int cuteafd_set_expert_hidden(unsigned h) {{ (void)h; return 0; }}
int cuteafd_cuda_get_device(int *dev) {{ *dev = current_dev; return 0; }}
int cuteafd_cuda_set_device(int dev) {{ current_dev = dev; return 0; }}
void cuteafd_set_memory_failure_callback(mem_cb_t cb) {{ g_cb = cb; }}
void cuteafd_memory_failure(const mem_failure_t *f) {{ if (g_cb) g_cb(f); }}
void fixture_trigger_oom(void) {{
  const mem_failure_t f = {{ "split-native-alloc", "cuda", __FILE__, __LINE__, 2, 8192, 1, 0 }};
  cuteafd_memory_failure(&f);
}}
"#
            ),
        )
        .unwrap();
        compile_so(&src, &so, &[]);
        so
    }

    fn build_kernels_dso(
        dir: &Path,
        filename: &str,
        programs: &[(&str, u32, &str)],
        tag: u32,
        event_file: Option<&Path>,
        export_forbidden_memory_cb: bool,
    ) -> PathBuf {
        let so = dir.join(filename);
        let src = so.with_extension("c");
        let ver = so.with_extension("ver");
        let names = programs
            .iter()
            .map(|(n, _, _)| format!("\"{n}\""))
            .collect::<Vec<_>>()
            .join(", ");
        let ptrs = programs
            .iter()
            .map(|(_, p, _)| p.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let kinds = programs
            .iter()
            .map(|(_, _, k)| format!("\"{k}\""))
            .collect::<Vec<_>>()
            .join(", ");
        let unload_body = match event_file {
            Some(path) => format!(
                "FILE *f = fopen(\"{}\", \"a\"); if (f) {{ fputc('K', f); fclose(f); }}",
                path.to_str().unwrap()
            ),
            None => String::new(),
        };
        let forbidden_code = if export_forbidden_memory_cb {
            r#"__attribute__((visibility("default"))) void cuteafd_set_memory_failure_callback(void *cb) { (void)cb; }"#
        } else {
            ""
        };
        let forbidden_ver = if export_forbidden_memory_cb {
            "    cuteafd_set_memory_failure_callback;\n"
        } else {
            ""
        };
        std::fs::write(
            &ver,
            format!(
                "{{\n  global:\n    cuteafd_kernels_program_count;\n    cuteafd_kernels_program_info;\n    cuteafd_kernels_program_load;\n    cuteafd_kernels_program_launch;\n{forbidden_ver}  local:\n    *;\n}};\n"
            ),
        )
        .unwrap();
        std::fs::write(
            &src,
            format!(
                r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
struct Info {{ char name[128]; uint32_t pointers, scalars; char kinds[16]; }};
static const char *kNames[] = {{{names}}};
static const uint32_t kPointers[] = {{{ptrs}}};
static const char *kKinds[] = {{{kinds}}};
static const uint32_t kCount = {count};
/* Intentionally global-linkage internal stub: version script + -fvisibility=hidden must hide it. */
uint32_t hidden_aot_stub_symbol(void) {{ return {tag}u; }}
static int loaded_devices[16];
__attribute__((destructor)) static void on_unload(void) {{ {unload_body} }}
__attribute__((visibility("default"))) uint32_t cuteafd_kernels_program_count(void) {{ return kCount; }}
__attribute__((visibility("default"))) int32_t cuteafd_kernels_program_info(uint32_t i, struct Info *out) {{
  if (i >= kCount || !out) return 1;
  memset(out, 0, sizeof(*out));
  strcpy(out->name, kNames[i]);
  out->pointers = kPointers[i];
  out->scalars = (uint32_t)strlen(kKinds[i]);
  memcpy(out->kinds, kKinds[i], out->scalars);
  return 0;
}}
__attribute__((visibility("default"))) int32_t cuteafd_kernels_program_load(uint32_t i) {{
  if (i >= kCount) return 1;
  loaded_devices[i] = 1;
  return 0;
}}
__attribute__((visibility("default"))) int32_t cuteafd_kernels_program_launch(
    uint32_t i, void* const* ptrs, const uint64_t* scalars, void* stream) {{
  (void)scalars; (void)stream;
  if (i >= kCount || !loaded_devices[i] || !ptrs || !ptrs[0]) return 1;
  *(uint32_t*)ptrs[0] = hidden_aot_stub_symbol() + i;
  return 0;
}}
{forbidden_code}
"#,
                count = programs.len()
            ),
        )
        .unwrap();
        let ver_arg = format!("-Wl,--version-script={}", ver.display());
        let mut args = vec!["-fvisibility=hidden", "-ffp-contract=off", &ver_arg, "-Wl,-z,defs"];
        if cfg!(target_arch = "x86_64") {
            args.push("-march=x86-64");
        }
        compile_so(&src, &so, &args);
        so
    }

    #[test]
    fn split_native_and_kernels_dso_share_one_baseline_hide_stubs_and_pin_lifetime() -> Result<()> {
        let tmp = test_tempdir();
        let lib_dir = tmp.path().join("lib");
        let events = tmp.path().join("events.txt");
        let base_native = build_split_native(&lib_dir, "libcuteafd_native.so", &events);
        let v4_native = build_split_native(&lib_dir, "x86-64-v4/libcuteafd_native.so", &events);
        let kernels = build_kernels_dso(
            &lib_dir,
            "libcuteafd_kernels.so",
            &[("alpha_prog", 1, "i"), ("alpha_prog_live", 2, "i")],
            700,
            Some(&events),
            false,
        );

        // Verify hidden stubs via nm -D: only the 4 explicit cuteafd_kernels_program_* symbols are exported.
        if let Ok(out) = Command::new("nm").args(["-D", "--defined-only"]).arg(&kernels).output() {
            if out.status.success() {
                let syms: Vec<String> = String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .filter_map(|line| line.split_whitespace().last().map(|s| s.split('@').next().unwrap().to_owned()))
                    .filter(|s| s.starts_with("cuteafd_") || s.contains("hidden_aot_stub"))
                    .collect();
                assert!(!syms.iter().any(|s| s.contains("hidden_aot_stub")), "hidden stub leaked: {syms:?}");
                assert!(!syms.iter().any(|s| s == "cuteafd_kernels_api"), "removed table export present: {syms:?}");
                for expected in [
                    "cuteafd_kernels_program_count",
                    "cuteafd_kernels_program_info",
                    "cuteafd_kernels_program_load",
                    "cuteafd_kernels_program_launch",
                ] {
                    assert!(syms.iter().any(|s| s == expected), "missing {expected} in {syms:?}");
                }
            }
        }

        // Load via BOTH base (v2) and v4 native paths; both resolve the ONE shared lib/libcuteafd_kernels.so!
        for native_path in [&base_native, &v4_native] {
            std::fs::write(&events, "")?;
            // SAFETY: self-contained CPU-only mock DSOs compiled in this test.
            let library = unsafe { NativeLibrary::load(native_path)? };
            let programs = library.programs()?;
            assert_eq!(library.kernels_path().as_deref(), Some(kernels.as_path()));
            let bound = programs.bound("alpha_prog", &["#0"])?;
            let prog = programs.program("alpha_prog", &["#0"])?;
            let mut out_word = 0u32;
            let ptrs = [(&mut out_word as *mut u32).cast::<c_void>()];
            // SAFETY: out_word is live for the synchronous CPU mock launch.
            unsafe { bound.launch(&ptrs, &[Scalar::I32(1)], std::ptr::null_mut())? };
            assert_eq!(out_word, 700);

            // Missing kernel fails closed by name (no build/commit handshake).
            let missing_err = programs.program("does_not_exist_kernel", &["#0"]).err().unwrap().to_string();
            assert!(missing_err.contains("does_not_exist_kernel"), "{missing_err}");

            // Dropping Program and Programs while BoundProgram/NativeLibrary are live must NOT dlclose kernels DSO,
            // and BoundProgram still launches cleanly after Programs is dropped.
            drop(prog);
            drop(programs);
            let mut out_word2 = 0u32;
            let ptrs2 = [(&mut out_word2 as *mut u32).cast::<c_void>()];
            // SAFETY: out_word2 is live for the synchronous CPU mock launch.
            unsafe { bound.launch(&ptrs2, &[Scalar::I32(1)], std::ptr::null_mut())? };
            assert_eq!(out_word2, 700);
            drop(bound);
            assert_eq!(std::fs::read_to_string(&events)?, "", "kernels DSO must remain pinned until NativeLibrary drops");

            // Healthy drop unloads kernels BEFORE native (exact order "KN").
            drop(library);
            let log = std::fs::read_to_string(&events)?;
            assert_eq!(log, "KN", "healthy drop must unload kernels then native: {log:?}");
        }

        // Quarantined drop (failed drain) MUST keep BOTH libcuteafd_kernels.so AND libcuteafd_native.so pinned!
        let q_dir = tmp.path().join("quarantine");
        let q_events = tmp.path().join("q_events.txt");
        let q_native = build_split_native(&q_dir, "libcuteafd_native.so", &q_events);
        let _q_kernels = build_kernels_dso(
            &q_dir,
            "libcuteafd_kernels.so",
            &[("q_prog", 1, "i")],
            900,
            Some(&q_events),
            false,
        );
        std::fs::write(&q_events, "")?;
        // SAFETY: self-contained CPU-only mock DSOs compiled in this test.
        let q_lib = unsafe { NativeLibrary::load(&q_native)? };
        let q_programs = q_lib.programs()?;
        let _ = q_programs.program("q_prog", &["#0"])?;
        drop(q_programs);
        q_lib.quarantine_module_after_failed_drain();
        drop(q_lib);
        assert_eq!(
            std::fs::read_to_string(&q_events)?,
            "",
            "quarantined NativeLibrary must keep both native and kernels DSOs pinned"
        );
        Ok(())
    }

    #[test]
    fn missing_kernels_dso_and_duplicate_union_and_reversed_load_order_and_siblings() -> Result<()> {
        let tmp = test_tempdir();
        let events = tmp.path().join("events.txt");
        let native = build_split_native(tmp.path(), "libcuteafd_native.so", &events);

        // 1. Missing libcuteafd_kernels.so beside real split libcuteafd_native.so fails closed by name.
        // SAFETY: self-contained CPU-only mock DSO compiled in this test.
        let library = unsafe { NativeLibrary::load(&native)? };
        let missing_err = library.programs().err().unwrap().to_string();
        assert!(missing_err.contains("libcuteafd_kernels.so"), "{missing_err}");

        // 2. Multi-DSO union with identically named hidden stubs (RTLD_LOCAL isolation)
        //    tested in BOTH forward and reversed load orders.
        let a = build_kernels_dso(
            tmp.path(),
            "kernels_a.so",
            &[("prog_a", 1, "i"), ("prog_a_live", 2, "i")],
            101,
            None,
            false,
        );
        let b = build_kernels_dso(
            tmp.path(),
            "kernels_b.so",
            &[("prog_b", 1, "i")],
            202,
            None,
            false,
        );
        let dup = build_kernels_dso(
            tmp.path(),
            "kernels_dup.so",
            &[("prog_a", 1, "i")],
            303,
            None,
            false,
        );
        for order in [[a.as_path(), b.as_path()], [b.as_path(), a.as_path()]] {
            let programs = library.programs_from_paths(&order)?;
            let pa = programs.program("prog_a", &["#0"])?;
            let pb = programs.program("prog_b", &["#0"])?;
            let (mut wa, mut wb) = (0u32, 0u32);
            // SAFETY: local words live through synchronous CPU mock launches.
            unsafe {
                pa.launch(&[(&mut wa as *mut u32).cast()], &[Scalar::I32(1)], std::ptr::null_mut())?;
                pb.launch(&[(&mut wb as *mut u32).cast()], &[Scalar::I32(1)], std::ptr::null_mut())?;
            }
            assert_eq!((wa, wb), (101, 202), "RTLD_LOCAL hidden stubs must dispatch to each DSO's own symbol");

            // Sibling device restoration across devices + missing sibling fail-closed with restore.
            library.cuda_set_device(0)?;
            let pa_dev0 = programs.program("prog_a", &["#0"])?;
            library.cuda_set_device(1)?;
            let sibling = pa_dev0.load_sibling("prog_a_live", &["#0", "#1"])?;
            assert_eq!(sibling.loaded_device_id(), Some(0));
            assert_eq!(library.cuda_get_device()?, 1, "load_sibling must restore caller device");
            let miss_sib = pa_dev0.load_sibling("missing_sibling_live", &["#0"]).err().unwrap().to_string();
            assert!(miss_sib.contains("missing_sibling_live"), "{miss_sib}");
            assert_eq!(library.cuda_get_device()?, 1, "failed load_sibling must still restore caller device");
        }

        // Duplicate program name across union fails closed and names both owning kernel DSOs.
        let dup_err = library.programs_from_paths(&[a.as_path(), dup.as_path()]).err().unwrap().to_string();
        assert!(
            dup_err.contains("repeated program prog_a")
                && dup_err.contains(&a.display().to_string())
                && dup_err.contains(&dup.display().to_string()),
            "{dup_err}"
        );

        // 3. Reject any kernel DSO that illegally duplicates memory_failure callback ownership.
        let bad_cb = build_kernels_dso(
            tmp.path(),
            "kernels_bad_cb.so",
            &[("prog_bad", 1, "i")],
            404,
            None,
            true,
        );
        let cb_err = library.programs_from_paths(&[bad_cb.as_path()]).err().unwrap().to_string();
        assert!(cb_err.contains("memory_failure callback ownership"), "{cb_err}");
        Ok(())
    }

    #[test]
    fn kernels_env_override_and_single_callback_owner_in_reversed_load_order() -> Result<()> {
        const CHILD: &str = "CUTEAFD_KERNELS_DSO_CHILD";
        let Some(mode) = std::env::var_os(CHILD) else {
            for mode in ["env_ok", "env_missing", "reversed_cb"] {
                let out = Command::new(std::env::current_exe()?)
                    .args([
                        "--exact",
                        "shared::programs::kernels_dso_tests::kernels_env_override_and_single_callback_owner_in_reversed_load_order",
                        "--nocapture",
                    ])
                    .env(CHILD, mode)
                    .env_remove(crate::host_isa::KERNELS_LIB_ENV)
                    .output()?;
                anyhow::ensure!(
                    out.status.success(),
                    "mode {mode} failed: {}\nstdout:\n{}\nstderr:\n{}",
                    out.status,
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            return Ok(());
        };
        let tmp = test_tempdir();
        let events = tmp.path().join("events.txt");
        let native = build_split_native(tmp.path(), "libcuteafd_native.so", &events);
        match mode.to_str().unwrap() {
            "env_ok" => {
                let relocated = tmp.path().join("elsewhere");
                std::fs::create_dir_all(&relocated)?;
                let custom = build_kernels_dso(&relocated, "custom_kernels.so", &[("env_prog", 1, "i")], 555, None, false);
                std::env::set_var(crate::host_isa::KERNELS_LIB_ENV, &custom);
                // SAFETY: self-contained CPU-only mock DSOs compiled in this test.
                let library = unsafe { NativeLibrary::load(&native)? };
                // Mutating CUTEAFD_KERNELS_LIB after NativeLibrary::load must NOT change
                // subsequent programs() resolution (captured once at load time).
                let other = build_kernels_dso(&relocated, "other_kernels.so", &[("other_prog", 1, "i")], 777, None, false);
                std::env::set_var(crate::host_isa::KERNELS_LIB_ENV, &other);
                let programs = library.programs()?;
                assert_eq!(library.kernels_path().as_deref(), Some(custom.as_path()));
                assert!(programs.contains("env_prog") && !programs.contains("other_prog"));
            }
            "env_missing" => {
                let missing = tmp.path().join("nonexistent_kernels.so");
                std::env::set_var(crate::host_isa::KERNELS_LIB_ENV, &missing);
                // SAFETY: self-contained CPU-only mock DSO compiled in this test.
                let library = unsafe { NativeLibrary::load(&native)? };
                let err = library.programs().err().unwrap().to_string();
                assert!(err.contains("CUTEAFD_KERNELS_LIB"), "{err}");
            }
            "reversed_cb" => {
                let _guard = crate::memory_ledger::test_guard();
                crate::memory_ledger::fault::initialize(&tmp.path().join("spool"), "test-host", "rank0")?;
                let kernels = build_kernels_dso(tmp.path(), "libcuteafd_kernels.so", &[("rev_prog", 1, "i")], 666, None, false);
                // Open kernels DSO BEFORE native library (reversed load order).
                // SAFETY: self-contained CPU-only mock DSO compiled in this test.
                let pre_opened = unsafe {
                    libloading::os::unix::Library::open(Some(&kernels), libc::RTLD_NOW | libc::RTLD_LOCAL)?
                };
                // SAFETY: self-contained CPU-only mock DSO compiled in this test.
                let library = unsafe { NativeLibrary::load(&native)? };
                let programs = library.programs()?;
                assert!(programs.contains("rev_prog"));
                // Trigger memory failure through the single callback owner in libcuteafd_native.so.
                let _boundary = crate::memory_ledger::fault::boundary();
                // SAFETY: fixture_trigger_oom invokes cuteafd_memory_failure with static POD fields.
                unsafe { (*library.lib.get::<unsafe extern "C" fn()>(b"fixture_trigger_oom")?)() };
                let captured = crate::memory_ledger::capture_failure(anyhow::anyhow!("oom"));
                let saved = captured
                    .chain()
                    .find_map(|cause| cause.downcast_ref::<crate::memory_ledger::FailureSnapshot>())
                    .context("missing FailureSnapshot from single callback owner")?;
                let report = saved.report.as_ref().context("missing FailureReport from single callback owner")?;
                assert_eq!(report.api, "split-native-alloc");
                assert_eq!(report.domain, "cuda");
                assert_eq!(report.raw_code, 2);
                drop(programs);
                drop(library);
                drop(pre_opened);
            }
            other => bail!("unexpected mode {other}"),
        }
        Ok(())
    }

    #[test]
    fn program_and_bound_program_launch_failures_carry_native_status_error() -> Result<()> {
        let tmp = test_tempdir();
        let events = tmp.path().join("events.txt");
        let native = build_split_native(tmp.path(), "libcuteafd_native.so", &events);
        let _kernels = build_kernels_dso(tmp.path(), "libcuteafd_kernels.so", &[("dense_prog", 1, "i")], 42, None, false);
        // SAFETY: self-contained CPU-only mock DSOs compiled in this test.
        let library = unsafe { NativeLibrary::load(&native)? };
        let programs = library.programs()?;
        let program = programs.program("dense_prog", &["out"])?;
        let bound = program.bind();

        for (label, err) in [
            (
                "Program::launch",
                // SAFETY: mock DSO returns non-zero status 1 when ptrs[0] is null without dereferencing it.
                unsafe { program.launch(&[std::ptr::null_mut()], &[Scalar::I32(1)], std::ptr::null_mut()) }
                    .expect_err("null pointer launch must fail"),
            ),
            (
                "BoundProgram::launch",
                // SAFETY: mock DSO returns non-zero status 1 when ptrs[0] is null without dereferencing it.
                unsafe { bound.launch(&[std::ptr::null_mut()], &[Scalar::I32(1)], std::ptr::null_mut()) }
                    .expect_err("null pointer bound launch must fail"),
            ),
        ] {
            let native_err = err
                .chain()
                .find_map(|cause| cause.downcast_ref::<crate::NativeStatusError>())
                .unwrap_or_else(|| panic!("{label} must carry NativeStatusError: {err:#}"));
            assert_eq!(native_err.status, crate::CUTEAFD_STATUS_INTERNAL_ERROR, "{label}");
            assert!(
                native_err.detail.contains("failed with CUDA status 1"),
                "{label} detail must retain CUDA status string: {}",
                native_err.detail
            );
            // Wrapping inside DenseTrellisError::Program must preserve NativeStatusError in the chain.
            let wrapped = anyhow::Error::new(crate::dense_trellis::DenseTrellisError::Program(err));
            let chained = wrapped
                .chain()
                .find_map(|cause| cause.downcast_ref::<crate::NativeStatusError>())
                .unwrap_or_else(|| panic!("{label} wrapped in DenseTrellisError::Program lost NativeStatusError: {wrapped:#}"));
            assert_eq!(chained.status, crate::CUTEAFD_STATUS_INTERNAL_ERROR, "{label} wrapped");
        }
        Ok(())
    }
}
