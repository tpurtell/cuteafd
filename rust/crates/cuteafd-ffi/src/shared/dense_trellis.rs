//! Shared native trellis ABI v1. All storage is owned by the engine before
//! capture; the F32 core result is exposed for TP reduction before output H128.
use super::program_index::{Match, ProgramList, ProgramManifest};
use super::programs::{Program, ProgramSpec, Programs, Scalar};
use crate::CuteafdDeviceBuffer as Buffer;
use std::ffi::c_void;
use thiserror::Error;

// MCG/MUL1 native prefill writes F32 output directly; only rows below 130 use split-K partials.
pub const TRELLIS_PARTIAL_ROWS: usize = 129;

/// Rows of the split-K `partial[rows, splits, N]` F32 scratch an exact native trellis core
/// writes at `rows` live rows. MCG/MUL1 split K only below 130 rows. The FITQ core's wide
/// prefill (SparkInfer `_fitq_linear.FitqTrellisLinear._fitq_wide_prefill`, since 52f7efb5)
/// also splits K at any row count once K spans more than one split (64x64 split-K mode and
/// split-K tail), indexing the partial by absolute row, so it spans every live row.
pub fn trellis_partial_rows(codebook: &str, bits: usize, input: usize, rows: usize) -> usize {
    if splits_every_row(codebook, bits, input) { rows } else { rows.min(TRELLIS_PARTIAL_ROWS) }
}
fn splits_every_row(codebook: &str, bits: usize, input: usize) -> bool {
    fitq_codebook(codebook, bits) && input.div_ceil(1024) > 1
}

const INPUT: &[&str] = &["input", "suh", "rotated", "input_block_scales"];
const CORE: &[&str] = &["rotated_inputs", "payload", "input_block_scales", "partial", "output"];
const STATIC_CORE: &[&str] = &["rotated_inputs", "payload", "input_block_scales", "output"];
const OUTPUT: &[&str] = &["input", "svh", "output"];
const FUSED_EGRESS: &[&str] = &["x", "payload", "suh", "svh", "scratch", "output"];
const FUSED_RAW: &[&str] = &["x", "payload", "suh", "scratch", "output"];
const A8_FUSED: &[&str] = &["x", "suh", "payload", "scratch", "output"];
mod a8_stack;
pub use a8_stack::{
    declared_programs as a8_stack_declared_programs, package_a8_stack, package_a8_stack_live,
    A8Stack, A8StackBuffers, A8StackBundle, A8StackKey, SHARED_GATE_UP_INPUT,
    SHARED_GATE_UP_JOINED_ACT, SHARED_GATE_UP_STACK, SHARED_GATE_UP_WIDTHS,
};

/// Split-K partial tiles the FITQ A8 GEMM keeps (`_fitq_a8._A8_SK_MAX_TILES`).
const A8_SPLIT_K_MAX_TILES: usize = 160;
/// Maximum rows supported by multi-stripe (`64 * N`, up to `DECODE_STEP_MAX_STRIPES = 8` -> 512)
/// FITQ A8 decode execution with identical per-row bits.
pub const FITQ_A8_DECODE_STRIPED_MAX_ROWS: usize =
    FITQ_A8_DECODE_MAX_ROWS * crate::DECODE_STEP_MAX_STRIPES;

const fn a8_decode_max_bucket(compiled_max_rows: usize) -> usize {
    if compiled_max_rows == FITQ_A8_DECODE_MAX_ROWS {
        FITQ_A8_DECODE_STRIPED_MAX_ROWS
    } else {
        compiled_max_rows
    }
}

/// FITQ A8 prefill scratch at a compiled row capacity
/// (`b12x.gemm.trellis_linear._fitq_a8.fitq_a8_scratch_bytes`): INT8 activations, per
/// (row, K128) F32 scales, the F32 row bias and the split-K partial tiles, each region
/// rounded to 256 bytes. Region offsets follow the compiled capacity, never the live rows,
/// so a launch at any row count needs the whole capacity extent.
pub fn fitq_a8_scratch_bytes(max_rows: usize, input: usize) -> Result<usize> {
    let overflow = DenseTrellisError::Invalid("FITQ A8 scratch overflow");
    if max_rows == 0 || input == 0 || input % 128 != 0 {
        return Err(DenseTrellisError::Invalid("FITQ A8 scratch geometry"));
    }
    let round = |bytes: Option<usize>| bytes.and_then(|b| b.checked_add(255)).map(|b| b / 256 * 256);
    let blocks = input / 128;
    let activations = round(max_rows.checked_mul(input)).ok_or(overflow)?;
    let scales = round(max_rows.checked_mul(blocks).and_then(|v| v.checked_mul(4)))
        .ok_or(DenseTrellisError::Invalid("FITQ A8 scratch overflow"))?;
    let bias = round(max_rows.checked_mul(4)).ok_or(DenseTrellisError::Invalid("FITQ A8 scratch overflow"))?;
    let splits = if blocks >= 8 { 4 } else if blocks >= 4 { 2 } else { 1 };
    let partials = if splits > 1 { A8_SPLIT_K_MAX_TILES * splits * 64 * 64 * 4 } else { 0 };
    [scales, bias, partials].into_iter().try_fold(activations, usize::checked_add)
        .ok_or(DenseTrellisError::Invalid("FITQ A8 scratch overflow"))
}

/// The INT8 decode input step (rotate and quantize in one launch) and the core on its scratch.
const A8_DECODE_INPUT: &[&str] = &["x", "suh", "scratch"];
const A8_DECODE_CORE: &[&str] = &["payload", "scratch", "output"];
/// The row cap of the FITQ INT8 decode kernel (`_fitq_a8_decode.A8D_MAX_ROWS`).
pub const FITQ_A8_DECODE_MAX_ROWS: usize = 64;

/// FITQ INT8 decode scratch at a compiled row capacity
/// (`b12x.gemm.trellis_linear._fitq_a8_decode.a8d_scratch_bytes`): INT8 activations, per (K128, row) F32 block
/// factors, 32 F32 chain values per row, the F32 split totals and one arrival counter per 64 outputs, each region
/// rounded to 256 bytes. The offsets follow the compiled capacity's row bucket, never the live rows.
pub fn fitq_a8_decode_scratch_bytes(max_rows: usize, input: usize, output: usize) -> Result<usize> {
    Ok(fitq_a8_decode_scratch(max_rows, input, output)?.0)
}

/// The scratch a core declares (`_fitq_a8_decode.a8d_input_bytes`): the whole of it with arrival counters, else the
/// activations, factors and chain values alone, which no output width changes.
pub fn fitq_a8_decode_core_scratch_bytes(max_rows: usize, input: usize, output: usize, counter_owner: bool) -> Result<usize> {
    let (all, activations) = fitq_a8_decode_scratch(max_rows, input, output)?;
    Ok(if counter_owner { all } else { activations })
}

/// Bytes of the whole scratch and of its activation part.
fn fitq_a8_decode_scratch(max_rows: usize, input: usize, output: usize) -> Result<(usize, usize)> {
    const OVERFLOW: DenseTrellisError = DenseTrellisError::Invalid("FITQ INT8 decode scratch overflow");
    let bucket = [8usize, 16, 32, 48, 64].into_iter().find(|&bucket| bucket >= max_rows)
        .filter(|_| max_rows > 0 && input > 0 && input % 128 == 0 && output > 0 && output % 64 == 0)
        .ok_or(DenseTrellisError::Invalid("FITQ INT8 decode scratch geometry"))?;
    let region = |factors: [usize; 4]| factors.into_iter().try_fold(1usize, usize::checked_mul)
        .and_then(|bytes| bytes.checked_next_multiple_of(256));
    let sum = |start: usize, regions: &[Option<usize>]| regions.iter()
        .try_fold(start, |sum, bytes| sum.checked_add((*bytes)?)).ok_or(OVERFLOW);
    let activations = sum(0, &[region([bucket, input, 1, 1]), region([input / 128, bucket, 4, 1]), region([bucket, 32, 4, 1])])?;
    let all = sum(activations, &[region([input.div_ceil(1024), bucket, output, 4]), region([output / 64, 4, 1, 1])])?;
    Ok((all, activations))
}

/// Single contiguous scratch extent for the fused K8 decode kernel:
/// `partial[rows, splits, N]` F32 followed by `rotated[rows, K]` BF16.
pub fn fused_scratch_bytes(rows: usize, input: usize, output: usize) -> Result<usize> {
    let partial = rows.checked_mul(input.div_ceil(1024))
        .and_then(|v| v.checked_mul(output))
        .and_then(|v| v.checked_mul(4))
        .ok_or(DenseTrellisError::Invalid("fused scratch overflow"))?;
    let rotated = rows.checked_mul(input)
        .and_then(|v| v.checked_mul(2))
        .ok_or(DenseTrellisError::Invalid("fused scratch overflow"))?;
    partial.checked_add(rotated).ok_or(DenseTrellisError::Invalid("fused scratch overflow"))
}
#[derive(Debug, Error)]
pub enum DenseTrellisError {
    #[error("native dense trellis invalid {0}")]
    Invalid(&'static str),
    #[error("missing native program {0}")]
    MissingProgram(String),
    #[error("native dense trellis {stage} operand {operand}: {reason}; ptr={address:#x}, bytes={actual}, required={required}, device={device}, expected_device={expected_device}, flags={flags}, alignment=16")]
    Buffer { stage: &'static str, operand: &'static str, reason: &'static str,
        address: usize, actual: usize, required: usize, device: i32, expected_device: i32, flags: u64 },
    #[error("dense_trellis_k6 has no native K{bits} row policy for [N={output}, K={input}], side={side}, codebook={codebook}")]
    MissingGeometry { input: usize, output: usize, side: usize, codebook: String, bits: usize },
    #[error("native dense trellis program: {0}")]
    Program(#[from] anyhow::Error),
}
type Result<T> = std::result::Result<T, DenseTrellisError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrellisDType { Bf16, F32 }

/// Execution entry point whose fused-program eligibility determines active decode thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrellisRoute {
    /// Full local projection (`DenseTrellisDispatch::local`): uses fused only when `!raw_f32`.
    Local,
    /// Raw F32 core projection (`DenseTrellisDispatch::core`): uses fused only when `raw_f32`.
    Core,
}
impl TrellisDType {
    fn bytes(self) -> usize { match self { Self::Bf16 => 2, Self::F32 => 4 } }
    fn name(self) -> &'static str { match self { Self::Bf16 => "bf16", Self::F32 => "f32" } }
}

#[derive(Debug, Clone, Copy)]
pub struct DenseTrellisGeometry {
    pub input: usize, pub output: usize, pub bits: usize,
    pub side: usize, pub rows: usize,
    pub input_dtype: TrellisDType, pub output_dtype: TrellisDType,
}

/// Private rotation id zero: each independently calibrated projection owns its
/// H128 input. The pointer table contains exactly its rotated buffer's address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseTrellisWorkspace {
    pub rotated: usize, pub pointer_table: usize, pub block_scales: usize,
    pub partial: usize, pub fused: Option<usize>, pub accumulator: usize,
}
impl DenseTrellisGeometry {
    pub fn workspace(self) -> Result<DenseTrellisWorkspace> {
        let Self { input: k, output: n, bits, side, rows, .. } = self;
        let tile = tile_bytes(bits).ok_or(DenseTrellisError::Invalid("trellis width"))?;
        if !matches!(side, 1 | 2) || k == 0 || n == 0
            || k % 128 != 0 || n % 128 != 0 || rows == 0
            || [k, n, rows].iter().any(|&v| v > i32::MAX as usize) {
            return Err(DenseTrellisError::Invalid("H128/side/row geometry"));
        }
        let product = |values: &[usize]| values.iter().try_fold(1usize, |a, &b| a.checked_mul(b))
            .ok_or(DenseTrellisError::Invalid("workspace size overflow"));
        let splits = k.div_ceil(1024);
        let limit = (i32::MAX as usize) / 2;
        if product(&[rows.div_ceil(16), n / 128, splits])? > limit
            || product(&[rows, n / 128])? > limit || product(&[k / 16, n / 16])? > limit {
            return Err(DenseTrellisError::Invalid("native int32 task/tile indexing"));
        }
        // Also prove all external input/output and payload byte extents fit.
        product(&[k / 16, n / 16, tile])?;
        product(&[rows, k, self.input_dtype.bytes()])?;
        product(&[rows, n, self.output_dtype.bytes()])?;
        let partial_rows = rows.min(TRELLIS_PARTIAL_ROWS);
        let partial = product(&[partial_rows, splits, n, 4])?;
        Ok(DenseTrellisWorkspace { rotated: product(&[rows, k, 2])?, pointer_table: 8,
            block_scales: k / 128 * 2, partial, fused: None,
            accumulator: product(&[rows, n, 4])? })
    }
}

struct FusedProgram<'a> {
    program: Program<'a>,
    max_rows: usize,
    raw_f32: bool,
}

fn fused_pointers(raw_f32: bool) -> &'static [&'static str] {
    if raw_f32 { FUSED_RAW } else { FUSED_EGRESS }
}

/// Binds the live twin `name` of `base`.
fn bind_fused_live<'a>(programs: &'a Programs<'a>, name: &str, base: &FusedProgram<'a>,
    max_rows: usize) -> Result<FusedProgram<'a>> {
    Ok(FusedProgram { program: programs.program(name, &with_live_pointer(fused_pointers(base.raw_f32)))?,
        max_rows, raw_f32: base.raw_f32 })
}

/// Rows a single compiled non-fused live trellis core twin supports
/// (`trellis_linear._native.LIVE_DECODE_MAX_ROWS`).
pub const TRELLIS_LIVE_MAX_ROWS: usize = 64;

/// Maximum bucket rows supported by multi-stripe (`64 * N`, up to `DECODE_STEP_MAX_STRIPES = 8` -> 512)
/// execution over an existing 64-row non-fused live trellis core twin.
pub const TRELLIS_LIVE_STRIPED_MAX_ROWS: usize =
    TRELLIS_LIVE_MAX_ROWS * crate::DECODE_STEP_MAX_STRIPES;

/// Public FFI admission gate for wide (`65..=128`) non-fused `dense_trellis` buckets on
/// explicit opt-in `DECODE_GRAPH_BUCKETS=on` paths via Option A2-a two-stripe `64 + 64`
/// execution over existing exact-64-row `*_live` twins (`#554`).
///
/// Phase 2 enables the FFI two-stripe path after permanent Rust FFI GPU selftests cleared
/// 100% bitwise parity on both SM120 (`maxq`) and SM121 (`cassowary`). Narrow legacy twins
/// (`core_twin_max_rows < 64`) remain fail-closed above their compiled capacity.
///
/// This flag does **not** promote wide (`65..=128`) `DECODE_GRAPH_BUCKETS=auto` for any
/// family: family startup resolvers (`glm5::engine::GlmEngine::qualified_for`,
/// `kimi_k3::startup::qualified_for`) keep `auto` gated at `decode_rows <= 64`, and any
/// future wide `auto` promotion must be restricted strictly to each individually measured
/// `(family, core_view/codebook, topology)` configuration (e.g., GLM-5.3 `k6-compact` TP1
/// receipts never qualify Kimi/grouped, FITQ, Mistral Large 4, or TP2).
pub const TRELLIS_LIVE_WIDE_ADMITTED: bool = true;

/// Maximum bucket rows an unfused live core twin compiled at `core_twin_max_rows` can serve.
///
/// Only an exact `TRELLIS_LIVE_MAX_ROWS` (64) twin may be striped to `TRELLIS_LIVE_STRIPED_MAX_ROWS`
/// (128), because `DecodeStepHeader::stripe2_live_rows` subtracts 64. Narrow legacy twins
/// (`core_twin_max_rows < 64`) stay strictly capped at their own compiled capacity and fail closed
/// above it.
const fn unfused_live_max_bucket(core_twin_max_rows: usize, allow_striped: bool) -> usize {
    if allow_striped && core_twin_max_rows == TRELLIS_LIVE_MAX_ROWS {
        TRELLIS_LIVE_STRIPED_MAX_ROWS
    } else {
        core_twin_max_rows
    }
}

/// Zero-waste `*_live` twins of the non-fused chain (#309). `core` (input + core twins, the core
/// compiled at the 64-row live limit with the exact core's route edges) is the non-fused live
/// core; `output` alone is the live egress of a caller-owned F32 accumulator, also after a
/// fused K8 core or a K-split meet.
struct UnfusedLive<'a> {
    core: Option<LiveCore<'a>>,
    output: Option<Program<'a>>,
}
#[derive(Clone, Copy)]
enum UnfusedLiveInput {
    Rotate,
    Reuse,
}

struct LiveCore<'a> { input: Program<'a>, core: Program<'a>, max_rows: usize }

fn with_live_pointer(pointers: &[&'static str]) -> Vec<&'static str> {
    pointers.iter().copied().chain([crate::LIVE_ROWS_POINTER]).collect()
}

/// Resolves the non-fused `_live` twins the package exports. The live core needs both its input and
/// its core twin. One without the other belongs to another policy (a shape of the same input width)
/// and is not bound: the exact chain loads and bucketed
/// decode is refused for this projection. An output twin binds on its own.
fn load_unfused_live<'a>(programs: &'a Programs<'a>, names: [&str; 3]) -> Result<UnfusedLive<'a>> {
    let live_names = names.map(crate::live_program_name);
    let core = match (programs.spec_optional(&live_names[0])?, programs.spec_optional(&live_names[1])?) {
        (_, None) | (None, Some(_)) => None,
        (Some(input), Some(core)) => {
            validate_live_core([programs.spec(names[0])?, programs.spec(names[1])?], [input, core])?;
            Some(LiveCore {
                input: programs.program(&live_names[0], &with_live_pointer(INPUT))?,
                core: programs.program(&live_names[1], &with_live_pointer(CORE))?,
                max_rows: core.capacity_rows as usize,
            })
        }
    };
    let output = match programs.spec_optional(&live_names[2])? {
        None => None,
        Some(live) => {
            crate::validate_live_twin(programs.spec(names[2])?, live, &[])?;
            Some(programs.program(&live_names[2], &with_live_pointer(OUTPUT))?)
        }
    };
    Ok(UnfusedLive { core, output })
}

/// Twins keep the exact chain's ABI and geometry; only the core's `max_rows` narrows to at
/// most [`TRELLIS_LIVE_MAX_ROWS`], and its decode route edges must be the exact core's.
#[cfg(test)]
fn validate_unfused_live(base: [&ProgramSpec; 3], live: [&ProgramSpec; 3]) -> Result<()> {
    crate::validate_live_twin(base[2], live[2], &[])?;
    validate_live_core([base[0], base[1]], [live[0], live[1]])
}

fn validate_live_core_spec(base: &ProgramSpec, live: &ProgramSpec) -> Result<()> {
    crate::validate_live_twin(base, live, &["max_rows"])?;
    let rows = live.capacity_rows as usize;
    if rows == 0 || rows > TRELLIS_LIVE_MAX_ROWS || live.geometry["max_rows"].as_u64() != Some(rows as u64) {
        return Err(DenseTrellisError::Invalid("non-fused live trellis core capacity"));
    }
    if parse_decode_route_thresholds(live)? != parse_decode_route_thresholds(base)? {
        return Err(DenseTrellisError::Invalid("non-fused live trellis core decode_route_thresholds differ"));
    }
    let groups = live.geometry["rotation_count"].as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v == 1 || v == GROUPS)
        .ok_or(DenseTrellisError::Invalid("non-fused live trellis core rotation_count"))?;
    let splits = live.geometry["splits"].as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or(DenseTrellisError::Invalid("non-fused live trellis core splits"))?;
    let n = live.geometry["output_features"].as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or(DenseTrellisError::Invalid("non-fused live trellis core output_features"))?;
    let expected_partial = groups.checked_mul(rows)
        .and_then(|v| v.checked_mul(splits))
        .and_then(|v| v.checked_mul(n))
        .and_then(|v| v.checked_mul(4))
        .ok_or(DenseTrellisError::Invalid("non-fused live trellis core scratch overflow"))?;
    if live.scratch.len() != 1 || live.scratch.get("partial").copied() != Some(expected_partial as u64) {
        return Err(DenseTrellisError::Invalid("non-fused live trellis core scratch"));
    }
    Ok(())
}

fn validate_live_core(base: [&ProgramSpec; 2], live: [&ProgramSpec; 2]) -> Result<()> {
    crate::validate_live_twin(base[0], live[0], &[])?;
    validate_live_core_spec(base[1], live[1])
}

pub struct DenseTrellis<'a> {
    input: Program<'a>, core: Program<'a>, output: Program<'a>,
    fused: Option<FusedProgram<'a>>,
    fused_live: Option<FusedProgram<'a>>,
    unfused_live: UnfusedLive<'a>,
    geometry: DenseTrellisGeometry, workspace: DenseTrellisWorkspace, ctas: i32,
    static_prefill: bool,
    /// Bytes the core program reads after the payload tiles (FITQ row scales).
    payload_tail: usize,
    /// The exact core splits K at every row count ([`trellis_partial_rows`]).
    split_every_row: bool,
}

impl<'a> DenseTrellis<'a> {
    /// Names come from the package manifest, not a family-specific convention.
    /// Resolve all programs and query the runtime SM count before graph capture.
    pub fn load(programs: &'a Programs<'a>, names: [&str; 3], geometry: DenseTrellisGeometry,
        codebook: &str) -> Result<Self> {
        Self::load_with_fused(programs, names, None, geometry, codebook)
    }

    /// Resolve only the exact-row unfused 3-program chain (and base fused K8 decode program
    /// when advertised), without probing, validating, or loading optional `*_live` twins.
    pub fn load_with_fused_base_only(programs: &'a Programs<'a>, names: [&str; 3], fused_name: Option<&str>,
        geometry: DenseTrellisGeometry, codebook: &str) -> Result<Self> {
        let mut workspace = geometry.workspace()?;
        validate_manifest([programs.spec(names[0])?, programs.spec(names[1])?, programs.spec(names[2])?],
            geometry, codebook, workspace)?;
        if fitq_codebook(codebook, geometry.bits) { require_fitq_abi(&programs.spec(names[1])?.geometry)?; }
        let fused = match fused_name {
            Some(name) => {
                let spec = programs.spec(name)?;
                check_fitq_abi(&programs.spec(names[1])?.geometry, &spec.geometry)?;
                let max_rows = validate_fused_manifest(spec, geometry, codebook)?;
                let raw_f32 = geometry.side == 2;
                workspace.fused = Some(fused_scratch_bytes(
                    geometry.rows.min(max_rows), geometry.input, geometry.output,
                )?);
                Some(FusedProgram { program: programs.program(name, fused_pointers(raw_f32))?, max_rows, raw_f32 })
            }
            None => None,
        };
        let input = programs.program(names[0], INPUT)?;
        let core = programs.program(names[1], CORE)?;
        let output = programs.program(names[2], OUTPUT)?;
        let ctas = programs.library().sm_count()?.checked_mul(4)
            .and_then(|v| i32::try_from(v).ok()).filter(|&v| v > 0)
            .ok_or(DenseTrellisError::Invalid("runtime SM count"))?;
        let split_every_row = splits_every_row(codebook, geometry.bits, geometry.input);
        let mut trellis = Self {
            input, core, output, fused,
            fused_live: None,
            unfused_live: UnfusedLive { core: None, output: None },
            geometry, workspace, ctas, static_prefill: false,
            payload_tail: fitq_row_scale_bytes(codebook, geometry), split_every_row,
        };
        trellis.workspace.partial = trellis.partial_bytes(geometry.rows);
        Ok(trellis)
    }

    /// Resolve the unfused 3-program chain and, when advertised for a K8 decode
    /// geometry, the single fused K8 decode program, plus any present `*_live` twins.
    pub fn load_with_fused(programs: &'a Programs<'a>, names: [&str; 3], fused_name: Option<&str>,
        geometry: DenseTrellisGeometry, codebook: &str) -> Result<Self> {
        let mut trellis = Self::load_with_fused_base_only(programs, names, fused_name, geometry, codebook)?;
        if let Some(base) = &trellis.fused {
            let name = &base.program.spec().name;
            let live_name = crate::live_program_name(name);
            if let Some(live_spec) = programs.spec_optional(&live_name)? {
                let live_max_rows = validate_fused_live_manifest(
                    live_spec, base.program.spec(), geometry, codebook, base.max_rows,
                )?;
                let live = bind_fused_live(programs, &live_name, base, live_max_rows)?;
                trellis.fused_live = Some(live);
            }
        }
        trellis.unfused_live = load_unfused_live(programs, names)?;
        Ok(trellis)
    }

    /// Explicit static schedule: no decode fallback and no split scratch.
    pub fn load_static(programs: &'a Programs<'a>, names: [&str; 3],
        geometry: DenseTrellisGeometry, codebook: &str) -> Result<Self> {
        let mut workspace = geometry.workspace()?;
        workspace.partial = 0;
        validate_static_manifest([programs.spec(names[0])?, programs.spec(names[1])?,
            programs.spec(names[2])?], geometry, codebook)?;
        let input = programs.program(names[0], INPUT)?;
        let core = programs.program(names[1], STATIC_CORE)?;
        let output = programs.program(names[2], OUTPUT)?;
        let ctas = programs.library().sm_count()?.checked_mul(4)
            .and_then(|v| i32::try_from(v).ok()).filter(|&v| v > 0)
            .ok_or(DenseTrellisError::Invalid("runtime SM count"))?;
        Ok(Self { input, core, output, fused: None, fused_live: None,
            unfused_live: UnfusedLive { core: None, output: None }, geometry, workspace, ctas,
            static_prefill: true, payload_tail: 0, split_every_row: false })
    }

    /// The payload operand's extent: the native tiles, then a FITQ program's native row scales.
    pub fn payload_bytes(&self) -> usize {
        let g = self.geometry;
        (g.input / 16) * (g.output / 16) * tile_bytes(g.bits).unwrap() + self.payload_tail
    }
    /// The split-K partial extent the exact core writes at `rows` live rows.
    pub fn partial_bytes(&self, rows: usize) -> usize {
        let g = self.geometry;
        let rows = if self.split_every_row { rows } else { rows.min(TRELLIS_PARTIAL_ROWS) };
        rows * g.input.div_ceil(1024) * g.output * 4
    }
    /// Rows up to which the exact core takes one arithmetic route whatever the rows of its launch: the `exact_row_cap`
    /// its export attests. 0 if it attests none.
    pub fn exact_row_cap(&self) -> usize {
        self.core.spec().geometry.get("exact_row_cap").and_then(serde_json::Value::as_u64).and_then(|rows| usize::try_from(rows).ok()).unwrap_or(0)
    }
    pub fn has_fused(&self) -> bool { self.fused.is_some() }
    pub fn has_fused_live(&self) -> bool { self.fused_live.is_some() }
    /// Whether the fused K8 `_live` twin is bound and covers `rows` for this projection's side.
    pub fn fused_live_covers(&self, rows: usize) -> bool {
        rows > 0
            && rows <= self.geometry.rows
            && self.fused_live.as_ref().is_some_and(|f| {
                f.raw_f32 == (self.geometry.side == 2) && rows <= f.max_rows
            })
    }
    /// Compiled row ceiling of the bound fused K8 `_live` twin, if bound.
    pub fn fused_live_max_rows(&self) -> Option<usize> {
        self.fused_live.as_ref().map(|f| f.max_rows)
    }
    /// Whether the non-fused live core (input + core `_live` twins, #309) is bound.
    pub fn has_unfused_live(&self) -> bool { self.unfused_live.core.is_some() }
    /// Whether the `trellis_output` `_live` twin ([`Self::output_live`]) is bound.
    pub fn has_output_live(&self) -> bool { self.unfused_live.output.is_some() }
    /// Whether the `trellis_output` `_live` twin is bound with capacity covering `rows`.
    pub fn output_live_covers(&self, rows: usize) -> bool {
        rows > 0
            && rows <= self.geometry.rows
            && self.unfused_live.output.as_ref().is_some_and(|prog| prog.spec().capacity_rows as usize >= rows)
    }

    /// The non-fused live core serves `rows` only where no fused program owns the exact
    /// route at `rows`: a fused shape keeps fused arithmetic (live or exact), never non-fused.
    fn can_unfused_live(&self, raw: bool, rows: usize, allow_striped: bool) -> bool {
        let fused_route = if raw { self.can_fused_raw(rows) } else { self.can_fused_local(rows) };
        !fused_route
            && rows > 0
            && rows <= self.geometry.rows
            && self.unfused_live.core.as_ref().is_some_and(|live| {
                rows <= unfused_live_max_bucket(live.max_rows, allow_striped)
                    && live.input.spec().capacity_rows as usize >= rows
            })
    }

    /// Sorted unique row edges below `max_rows` where compiled decode kernels or the
    /// two-stripe non-fused live dispatcher switch regimes for `route`. Matches
    /// `can_fused_local` / `can_fused_raw` so `core()` callers on side=1 do not inherit
    /// side=1 local fused coverage, and omits the 64-row stripe edge on `static_prefill`
    /// routes (which have no live path). Fails closed on malformed manifest entries.
    pub fn decode_route_thresholds(&self, route: TrellisRoute, max_rows: usize) -> Result<Vec<usize>> {
        thresholds_from_specs(
            self.fused.as_ref().map(|f| (f.program.spec(), f.max_rows, f.raw_f32)),
            self.core.spec(),
            route,
            max_rows,
            !self.static_prefill,
        )
    }

    fn can_fused_local(&self, rows: usize) -> bool {
        self.fused.as_ref().is_some_and(|f| !f.raw_f32 && rows <= f.max_rows)
    }

    fn can_fused_raw(&self, rows: usize) -> bool {
        self.fused.as_ref().is_some_and(|f| f.raw_f32 && rows <= f.max_rows)
    }

    fn can_fused_local_live(&self, rows: usize) -> bool {
        self.fused_live.as_ref().is_some_and(|f| !f.raw_f32 && rows <= f.max_rows)
    }

    fn can_fused_raw_live(&self, rows: usize) -> bool {
        self.fused_live.as_ref().is_some_and(|f| f.raw_f32 && rows <= f.max_rows)
    }

    /// Fused H128-ingress + K8 decode + split-K/H128-egress (side=1, single launch).
    #[allow(clippy::too_many_arguments)]
    pub fn fused_local(&self, rows: usize, input: Buffer, payload: Buffer, suh: Buffer, svh: Buffer,
        scratch: Buffer, output: Buffer, stream: *mut c_void) -> Result<()> {
        self.rows(rows)?;
        let fused = self.fused.as_ref().filter(|f| !f.raw_f32 && rows <= f.max_rows)
            .ok_or(DenseTrellisError::Invalid("fused local program unavailable for live rows"))?;
        let g = self.geometry;
        buffers("fused", &[
            ("x", input, rows * g.input * g.input_dtype.bytes()),
            ("payload", payload, self.payload_bytes()),
            ("suh", suh, g.input * 2),
            ("svh", svh, g.output * 2),
            ("scratch", scratch, fused_scratch_bytes(rows, g.input, g.output)?),
            ("output", output, rows * g.output * g.output_dtype.bytes()),
        ])?;
        disjoint(&[input, payload, suh, svh, scratch, output])?;
        // SAFETY: shape/device/extents and nonaliasing checked; caller keeps
        // every allocation and stream live through completion and graph replay.
        unsafe {
            fused.program.launch(
                &[input.ptr, payload.ptr, suh.ptr, svh.ptr, scratch.ptr, output.ptr],
                &[Scalar::I32(rows as i32), Scalar::I32(self.ctas)],
                stream,
            )?;
        }
        Ok(())
    }

    /// Fused H128-ingress + K8 decode + raw F32 split-K sum (TP2 K-split side=2).
    #[allow(clippy::too_many_arguments)]
    pub fn fused_raw(&self, rows: usize, input: Buffer, payload: Buffer, suh: Buffer,
        scratch: Buffer, output: Buffer, stream: *mut c_void) -> Result<()> {
        self.rows(rows)?;
        let fused = self.fused.as_ref().filter(|f| f.raw_f32 && rows <= f.max_rows)
            .ok_or(DenseTrellisError::Invalid("fused raw_f32 program unavailable for live rows"))?;
        let g = self.geometry;
        buffers("fused_raw", &[
            ("x", input, rows * g.input * g.input_dtype.bytes()),
            ("payload", payload, self.payload_bytes()),
            ("suh", suh, g.input * 2),
            ("scratch", scratch, fused_scratch_bytes(rows, g.input, g.output)?),
            ("output", output, rows * g.output * 4),
        ])?;
        disjoint(&[input, payload, suh, scratch, output])?;
        // SAFETY: shape/device/extents and nonaliasing checked; caller keeps
        // every allocation and stream live through completion and graph replay.
        unsafe {
            fused.program.launch(
                &[input.ptr, payload.ptr, suh.ptr, scratch.ptr, output.ptr],
                &[Scalar::I32(rows as i32), Scalar::I32(self.ctas)],
                stream,
            )?;
        }
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::fused_local`].
    #[allow(clippy::too_many_arguments)]
    pub fn fused_local_live(&self, rows: usize, input: Buffer, payload: Buffer, suh: Buffer, svh: Buffer,
        scratch: Buffer, output: Buffer, step_header: Option<crate::DecodeStepHeaderDeviceRef>,
        stream: *mut c_void) -> Result<()> {
        let Some(header) = step_header else {
            return self.fused_local(rows, input, payload, suh, svh, scratch, output, stream);
        };
        self.rows(rows)?;
        let fused = self.fused_live.as_ref().filter(|f| !f.raw_f32 && rows <= f.max_rows)
            .ok_or(DenseTrellisError::Invalid("live fused local program unavailable for bucket rows"))?;
        let g = self.geometry;
        buffers("fused_live", &[
            ("x", input, rows * g.input * g.input_dtype.bytes()),
            ("payload", payload, self.payload_bytes()),
            ("suh", suh, g.input * 2),
            ("svh", svh, g.output * 2),
            ("scratch", scratch, fused_scratch_bytes(rows, g.input, g.output)?),
            ("output", output, rows * g.output * g.output_dtype.bytes()),
        ])?;
        let bufs = [input, payload, suh, svh, scratch, output];
        disjoint(&bufs)?;
        validate_step_header("fused_live", header, input.device_id, &bufs)?;
        unsafe {
            fused.program.launch(
                &[input.ptr, payload.ptr, suh.ptr, svh.ptr, scratch.ptr, output.ptr,
                    header.live_rows_ptr().cast_mut().cast()],
                &[Scalar::I32(rows as i32), Scalar::I32(self.ctas)],
                stream,
            )?;
        }
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::fused_raw`].
    #[allow(clippy::too_many_arguments)]
    pub fn fused_raw_live(&self, rows: usize, input: Buffer, payload: Buffer, suh: Buffer,
        scratch: Buffer, output: Buffer, step_header: Option<crate::DecodeStepHeaderDeviceRef>,
        stream: *mut c_void) -> Result<()> {
        let Some(header) = step_header else {
            return self.fused_raw(rows, input, payload, suh, scratch, output, stream);
        };
        self.rows(rows)?;
        let fused = self.fused_live.as_ref().filter(|f| f.raw_f32 && rows <= f.max_rows)
            .ok_or(DenseTrellisError::Invalid("live fused raw_f32 program unavailable for bucket rows"))?;
        let g = self.geometry;
        buffers("fused_raw_live", &[
            ("x", input, rows * g.input * g.input_dtype.bytes()),
            ("payload", payload, self.payload_bytes()),
            ("suh", suh, g.input * 2),
            ("scratch", scratch, fused_scratch_bytes(rows, g.input, g.output)?),
            ("output", output, rows * g.output * 4),
        ])?;
        let bufs = [input, payload, suh, scratch, output];
        disjoint(&bufs)?;
        validate_step_header("fused_raw_live", header, input.device_id, &bufs)?;
        unsafe {
            fused.program.launch(
                &[input.ptr, payload.ptr, suh.ptr, scratch.ptr, output.ptr,
                    header.live_rows_ptr().cast_mut().cast()],
                &[Scalar::I32(rows as i32), Scalar::I32(self.ctas)],
                stream,
            )?;
        }
        Ok(())
    }

    /// Validate all non-fused live core operands and return the bound live core twin.
    /// Does not launch any GPU work so callers can also validate egress operands before
    /// enqueuing Stripe 1.
    #[allow(clippy::too_many_arguments)]
    fn validate_unfused_core_live_operands<'b>(
        &'b self,
        rows: usize,
        input: Buffer,
        suh: Buffer,
        rotated: Buffer,
        pointer_table: Buffer,
        payload: Buffer,
        scales: Buffer,
        partial: Buffer,
        accumulator: Buffer,
    ) -> Result<&'b LiveCore<'a>> {
        self.rows(rows)?;
        let live = self.unfused_live.core.as_ref()
            .filter(|live| {
                rows <= unfused_live_max_bucket(live.max_rows, true)
                    && live.input.spec().capacity_rows as usize >= rows
            })
            .ok_or(DenseTrellisError::Invalid("non-fused live trellis core unavailable for bucket rows"))?;
        let g = self.geometry;
        let k = g.input;
        buffers("input_live", &[
            ("input", input, rows * k * g.input_dtype.bytes()),
            ("suh", suh, k * 2),
            ("rotated", rotated, rows * k * 2),
            ("scales", scales, self.workspace.block_scales),
        ])?;
        disjoint(&[input, suh, rotated, scales])?;
        buffers("core_live", &[
            ("pointer_table", pointer_table, 8),
            ("payload", payload, self.payload_bytes()),
            ("scales", scales, self.workspace.block_scales),
            ("partial", partial, self.partial_bytes(rows)),
            ("accumulator", accumulator, rows * g.output * 4),
        ])?;
        disjoint(&[pointer_table, payload, scales, partial, accumulator])?;
        Ok(live)
    }

    /// Launch validated non-fused live core: single stripe for `rows <= 64`, or Option A2-a
    /// two-stripe (`64 + (rows - 64)`) over the existing 64-row live twin for `65..=128`,
    /// reusing `rotated`, `pointer_table`, `scales`, and `partial` on the same stream.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_unfused_core_live_checked(
        &self,
        live: &LiveCore<'a>,
        rows: usize,
        input: Buffer,
        suh: Buffer,
        rotated: Buffer,
        pointer_table: Buffer,
        payload: Buffer,
        scales: Buffer,
        partial: Buffer,
        accumulator: Buffer,
        header: crate::DecodeStepHeaderDeviceRef,
        input_mode: UnfusedLiveInput,
        stream: *mut c_void,
    ) -> Result<()> {
        let live_lo: *mut c_void = header.live_rows_ptr().cast_mut().cast();
        if rows <= TRELLIS_LIVE_MAX_ROWS {
            // SAFETY: caller validated all operands, nonaliasing, and 16-byte `header`.
            unsafe {
                match input_mode {
                    UnfusedLiveInput::Rotate => live.input.launch(
                        &[input.ptr, suh.ptr, rotated.ptr, scales.ptr, live_lo],
                        &[Scalar::I32(rows as i32), Scalar::I32(self.ctas)],
                        stream,
                    )?,
                    UnfusedLiveInput::Reuse => {}
                }
                live.core.launch(&[pointer_table.ptr, payload.ptr, scales.ptr, partial.ptr, accumulator.ptr, live_lo],
                    &[Scalar::I32(rows as i32), Scalar::I32(0), Scalar::I32(self.ctas)], stream)?;
            }
            return Ok(());
        }
        // All stripes write `rotated` from offset 0, so no launch leaves a whole bucket behind.
        if matches!(input_mode, UnfusedLiveInput::Reuse) {
            return Err(DenseTrellisError::Invalid("rotated rows do not outlive a two-stripe live launch"));
        }
        // Multi-stripe 64-row execution: `live.max_rows == 64` and `65 <= rows <= 512`.
        debug_assert_eq!(live.max_rows, TRELLIS_LIVE_MAX_ROWS);
        debug_assert!(rows <= TRELLIS_LIVE_STRIPED_MAX_ROWS);
        let g = self.geometry;
        let stripe_count = rows.div_ceil(TRELLIS_LIVE_MAX_ROWS);
        let mut stripe_ptrs = Vec::with_capacity(stripe_count);
        for stripe in 0..stripe_count {
            let ptr = header
                .stripe_live_rows_ptr(stripe)
                .map_err(|_| DenseTrellisError::Invalid("decode step header too small for striped live launch"))?;
            stripe_ptrs.push(ptr.cast_mut().cast::<c_void>());
        }
        // SAFETY: every stripe pointer, input/accumulator extent, and header slot was validated
        // before launching; stripes serialize on `stream` so each finishes reading `rotated` and
        // `partial` before the next reuses them from offset 0.
        for (stripe, live_ptr) in stripe_ptrs.into_iter().enumerate() {
            let first = stripe * TRELLIS_LIVE_MAX_ROWS;
            let count = TRELLIS_LIVE_MAX_ROWS.min(rows - first);
            let input_offset = first
                .checked_mul(g.input)
                .and_then(|v| v.checked_mul(g.input_dtype.bytes()))
                .ok_or(DenseTrellisError::Invalid("striped input offset overflow"))?;
            let acc_offset = first
                .checked_mul(g.output)
                .and_then(|v| v.checked_mul(4))
                .ok_or(DenseTrellisError::Invalid("striped accumulator offset overflow"))?;
            let x_ptr = input.ptr.cast::<u8>().wrapping_add(input_offset).cast::<c_void>();
            let acc_ptr = accumulator.ptr.cast::<u8>().wrapping_add(acc_offset).cast::<c_void>();
            unsafe {
                live.input.launch(
                    &[x_ptr, suh.ptr, rotated.ptr, scales.ptr, live_ptr],
                    &[Scalar::I32(count as i32), Scalar::I32(self.ctas)],
                    stream,
                )?;
                live.core.launch(
                    &[pointer_table.ptr, payload.ptr, scales.ptr, partial.ptr, acc_ptr, live_ptr],
                    &[Scalar::I32(count as i32), Scalar::I32(0), Scalar::I32(self.ctas)],
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Live twins of [`Self::input`] then [`Self::core`] at bucket `rows`, bounded by
    /// `step_header` (1-stripe for `rows <= 64`, 2-stripe Option A2-a for `65..=128`).
    #[allow(clippy::too_many_arguments)]
    fn unfused_core_live(&self, rows: usize, input: Buffer, suh: Buffer, rotated: Buffer, pointer_table: Buffer,
        payload: Buffer, scales: Buffer, partial: Buffer, accumulator: Buffer,
        step_header: crate::DecodeStepHeaderDeviceRef, stream: *mut c_void) -> Result<()> {
        let live = self.validate_unfused_core_live_operands(
            rows, input, suh, rotated, pointer_table, payload, scales, partial, accumulator,
        )?;
        validate_step_header(
            "core_live",
            step_header,
            input.device_id,
            &[input, suh, rotated, scales, pointer_table, payload, partial, accumulator],
        )?;
        // SAFETY: all operands, extents, alignments, nonaliasing, and 16-byte `step_header` validated above.
        unsafe {
            self.launch_unfused_core_live_checked(
                live, rows, input, suh, rotated, pointer_table, payload, scales, partial,
                accumulator, step_header, UnfusedLiveInput::Rotate, stream,
            )
        }
    }

    fn validate_output_exact(&self, rows: usize, accumulator: Buffer, svh: Buffer, output: Buffer) -> Result<()> {
        self.rows(rows)?;
        validate_output_buffers(rows, self.geometry.output, self.geometry.output_dtype, accumulator, svh, output)?;
        disjoint(&[accumulator, svh, output])
    }

    fn validate_output_live<'b>(
        &'b self,
        stage: &'static str,
        rows: usize,
        accumulator: Buffer,
        svh: Buffer,
        output: Buffer,
        header: crate::DecodeStepHeaderDeviceRef,
    ) -> Result<&'b Program<'a>> {
        self.rows(rows)?;
        let program = self.unfused_live.output.as_ref()
            .filter(|prog| prog.spec().capacity_rows as usize >= rows)
            .ok_or(DenseTrellisError::Invalid("trellis output _live twin unavailable"))?;
        validate_output_buffers(rows, self.geometry.output, self.geometry.output_dtype, accumulator, svh, output)?;
        let bufs = [accumulator, svh, output];
        disjoint(&bufs)?;
        validate_step_header(stage, header, accumulator.device_id, &bufs)?;
        Ok(program)
    }

    /// Validate live (or exact, when `step_header` is `None`) egress preconditions against
    /// this projection's exact configured output dtype, live output twin presence and row
    /// capacity, egress operand non-aliasing, device equality, and 16-byte `step_header`
    /// non-overlap without launching any GPU work.
    pub fn preflight_output_live(
        &self,
        rows: usize,
        accumulator: Buffer,
        svh: Buffer,
        output: Buffer,
        step_header: Option<crate::DecodeStepHeaderDeviceRef>,
    ) -> Result<()> {
        let Some(header) = step_header else {
            return self.validate_output_exact(rows, accumulator, svh, output);
        };
        self.validate_output_live("output_live", rows, accumulator, svh, output, header).map(|_| ())
    }

    /// Atomic non-fused live local projection: validates ALL core AND egress operands (including
    /// 16-byte `step_header` disjointness against `svh` and `output`, and device
    /// equality) BEFORE enqueuing any stripe, then runs 1-stripe (`<=64`) or 2-stripe (`65..=128`)
    /// core followed by a single `output_live` pass over `rows`.
    #[allow(clippy::too_many_arguments)]
    fn unfused_local_live(&self, rows: usize, input: Buffer, suh: Buffer, rotated: Buffer, pointer_table: Buffer,
        payload: Buffer, scales: Buffer, partial: Buffer, accumulator: Buffer, svh: Buffer, output: Buffer,
        step_header: crate::DecodeStepHeaderDeviceRef, input_mode: UnfusedLiveInput, stream: *mut c_void) -> Result<()> {
        let live = self.validate_unfused_core_live_operands(
            rows, input, suh, rotated, pointer_table, payload, scales, partial, accumulator,
        )?;
        let output_prog = self.validate_output_live("local_live", rows, accumulator, svh, output, step_header)?;
        if matches!(input_mode, UnfusedLiveInput::Reuse) && rows > TRELLIS_LIVE_MAX_ROWS {
            return Err(DenseTrellisError::Invalid("rotated rows do not outlive a two-stripe live launch"));
        }
        let all_bufs = [input, suh, rotated, scales, pointer_table, payload, partial, accumulator, svh, output];
        validate_step_header("local_live", step_header, input.device_id, &all_bufs)?;
        // SAFETY: all core + egress operands, extents, devices, nonaliasing, and 16-byte `step_header`
        // were validated before launching any kernel; caller retains storage through completion/replay.
        unsafe {
            self.launch_unfused_core_live_checked(
                live, rows, input, suh, rotated, pointer_table, payload, scales, partial,
                accumulator, step_header, input_mode, stream,
            )?;
            output_prog.launch(
                &[accumulator.ptr, svh.ptr, output.ptr, step_header.live_rows_ptr().cast_mut().cast()],
                &[Scalar::I32(rows as i32), Scalar::I32(self.ctas)],
                stream,
            )?;
        }
        Ok(())
    }

    /// Zero-waste [`Self::output`] (#309): the `trellis_output` `_live` twin at bucket `rows`,
    /// bounded by `step_header.live_rows`, reading a caller-owned F32 `accumulator` (a reduced
    /// K-split sum or a core result). `None` is [`Self::output`]; `Some(header)` requires the
    /// output `_live` twin, validates all 16 header bytes against `[accumulator, svh, output]`,
    /// and never falls back to the exact-row program.
    pub fn output_live(&self, rows: usize, accumulator: Buffer, svh: Buffer, output: Buffer,
        step_header: Option<crate::DecodeStepHeaderDeviceRef>, stream: *mut c_void) -> Result<()> {
        let Some(header) = step_header else {
            return self.output(rows, accumulator, svh, output, stream);
        };
        let program = self.validate_output_live("output_live", rows, accumulator, svh, output, header)?;
        // SAFETY: as `output`; the caller keeps `header` valid through every replay.
        unsafe { program.launch(&[accumulator.ptr, svh.ptr, output.ptr, header.live_rows_ptr().cast_mut().cast()],
            &[Scalar::I32(rows as i32), Scalar::I32(self.ctas)], stream)?; }
        Ok(())
    }

    /// Charged at the caller's maximum live rows, not the package's prefill
    /// capacity. The native kernel indexes partials by the live row count.
    pub fn workspace(&self) -> DenseTrellisWorkspace { self.workspace }

    /// Full suh is applied before H128; emitted K128 scales are exactly one.
    pub fn input(&self, rows: usize, input: Buffer, suh: Buffer, rotated: Buffer,
        scales: Buffer, stream: *mut c_void) -> Result<()> {
        self.rows(rows)?;
        let k = self.geometry.input;
        buffers("input", &[("input", input, rows*k*self.geometry.input_dtype.bytes()), ("suh", suh, k*2),
            ("rotated", rotated, rows*k*2), ("scales", scales, self.workspace.block_scales)])?;
        disjoint(&[input, suh, rotated, scales])?;
        // SAFETY: shape/device/extents and nonaliasing checked; the engine keeps
        // every allocation and stream live through completion and graph replay.
        unsafe { self.input.launch(&[input.ptr, suh.ptr, rotated.ptr, scales.ptr],
            &[Scalar::I32(rows as i32), Scalar::I32(self.ctas)], stream)?; }
        Ok(())
    }

    /// The caller initializes pointer_table[0] to its rotated input allocation
    /// before capture. Core output remains F32, suitable for K-split TP reduction.
    pub fn core(&self, rows: usize, pointer_table: Buffer, payload: Buffer, scales: Buffer,
        partial: Buffer, accumulator: Buffer, stream: *mut c_void) -> Result<()> {
        self.rows(rows)?;
        let g = self.geometry;
        if self.static_prefill {
            buffers("static core", &[("pointer_table", pointer_table, 8),
                ("payload", payload, self.payload_bytes()),
                ("scales", scales, self.workspace.block_scales),
                ("accumulator", accumulator, rows*g.output*4)])?;
            disjoint(&[pointer_table, payload, scales, accumulator])?;
            // SAFETY: validated exact four-pointer ABI and caller-owned live views.
            unsafe { self.core.launch(&[pointer_table.ptr, payload.ptr, scales.ptr, accumulator.ptr],
                &[Scalar::I32(rows as i32), Scalar::I32(0), Scalar::I32(self.ctas)], stream)?; }
            return Ok(());
        }
        buffers("core", &[("pointer_table", pointer_table, 8), ("payload", payload, self.payload_bytes()),
            ("scales", scales, self.workspace.block_scales), ("partial", partial, self.partial_bytes(rows)),
            ("accumulator", accumulator, rows*g.output*4)])?;
        disjoint(&[pointer_table, payload, scales, partial, accumulator])?;
        // SAFETY: buffer metadata and scratch extents checked. The caller owns
        // the initialized pointer table and rotated inputs through completion.
        unsafe { self.core.launch(&[pointer_table.ptr, payload.ptr, scales.ptr, partial.ptr, accumulator.ptr],
            &[Scalar::I32(rows as i32), Scalar::I32(0), Scalar::I32(self.ctas)], stream)?; }
        Ok(())
    }

    /// Apply svh once, after any F32 TP reduction. Stored extents are retained:
    /// padded kv_a N640 must be trimmed to logical N576 by the following stage.
    pub fn output(&self, rows: usize, accumulator: Buffer, svh: Buffer, output: Buffer,
        stream: *mut c_void) -> Result<()> {
        self.validate_output_exact(rows, accumulator, svh, output)?;
        // SAFETY: extents/devices and nonaliasing checked; caller retains storage
        // and stream until all queued work and captured replays have drained.
        unsafe { self.output.launch(&[accumulator.ptr, svh.ptr, output.ptr],
            &[Scalar::I32(rows as i32), Scalar::I32(self.ctas)], stream)?; }
        Ok(())
    }

    fn rows(&self, rows: usize) -> Result<()> {
        if rows == 0 || rows > self.geometry.rows { return Err(DenseTrellisError::Invalid("live rows")); }
        Ok(())
    }
}

fn parse_decode_route_thresholds(spec: &ProgramSpec) -> Result<Vec<usize>> {
    let Some(value) = spec.geometry.get("decode_route_thresholds") else {
        // Legacy manifests omit the key; treat absent as no row-split thresholds.
        return Ok(Vec::new());
    };
    let arr = value.as_array()
        .ok_or(DenseTrellisError::Invalid("decode_route_thresholds must be an array"))?;
    let mut routes = Vec::with_capacity(arr.len());
    for entry in arr {
        let edge = entry.as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or(DenseTrellisError::Invalid("decode_route_thresholds entries must be positive integers"))?;
        routes.push(edge);
    }
    if !routes.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(DenseTrellisError::Invalid("decode_route_thresholds must be strictly ascending"));
    }
    Ok(routes)
}

/// Sorted unique row edges below `max_rows` where compiled decode kernels or the
/// two-stripe non-fused live dispatcher switch regimes for `route`.
///
/// When `striped_capable` is true (`!static_prefill`), `max_rows > TRELLIS_LIVE_MAX_ROWS` (64),
/// and no active fused program already covers up to `TRELLIS_LIVE_MAX_ROWS`, this emits
/// `TRELLIS_LIVE_MAX_ROWS` (64) so live counts `1..=64` always remain on single-stripe buckets
/// and any wide bucket ladder omitting `64` fails closed at startup.
///
/// Narrowly qualified equivalence contract for wide buckets `96` and `128`
/// (`WIDE_ZERO_WASTE_ROW_BUCKETS = [1, 4, 8, 16, 32, 48, 64, 96, 128]`):
/// Option A2-a introduces **no new kernel routes beyond the existing `<= 64` `_decode` /
/// `_fitq_decode` ladder** — Stripe 1 runs at scalar `64` and Stripe 2 runs at scalar
/// `bucket - 64` (`32` for `b96`, `64` for `b128`). Because Stripe 2 uses the bucket's scalar
/// count rather than logical `live_rows - 64`, logical counts in `65..=128` cross shifted
/// second-stripe scalar edges (`64 + 8/16/32/48`) while relying on the same cross-route
/// per-row arithmetic equality across `<= 64` split-K routes, guarded by permanent Rust GPU
/// replay tests relocating identical rows across stripes and across scalar thresholds.
fn thresholds_from_specs(
    fused: Option<(&ProgramSpec, usize, bool)>,
    core: &ProgramSpec,
    route: TrellisRoute,
    max_rows: usize,
    striped_capable: bool,
) -> Result<Vec<usize>> {
    let core_edges = parse_decode_route_thresholds(core)?;
    let active_fused = fused.filter(|&(_, _, raw_f32)| match route {
        TrellisRoute::Local => !raw_f32,
        TrellisRoute::Core => raw_f32,
    });
    let mut edges = Vec::new();
    if let Some((fused_spec, fused_max, _)) = active_fused {
        let fused_edges = parse_decode_route_thresholds(fused_spec)?;
        edges.extend(fused_edges.into_iter().filter(|&e| e < max_rows && e <= fused_max));
        if fused_max < max_rows {
            edges.push(fused_max);
            edges.extend(core_edges.into_iter().filter(|&e| e > fused_max && e < max_rows));
        }
    } else {
        edges.extend(core_edges.into_iter().filter(|&e| e < max_rows));
    }
    // Emit the 64-row 1-stripe/2-stripe crossover only on routes that actually run unfused
    // below and above 64 rows (retaining fused/non-fused crossovers and leaving fused-only
    // or static-prefill routes untouched).
    if striped_capable
        && max_rows > TRELLIS_LIVE_MAX_ROWS
        && active_fused.is_none_or(|(_, fused_max, _)| fused_max < TRELLIS_LIVE_MAX_ROWS)
    {
        edges.push(TRELLIS_LIVE_MAX_ROWS);
    }
    edges.sort_unstable();
    edges.dedup();
    Ok(edges)
}

/// Physical bytes in a 16x16 tile. Fractional FITQ widths retain their marker key.
fn tile_bytes(bits: usize) -> Option<usize> {
    match bits {
        3 | 4 | 5 | 6 | 8 => Some(32 * bits),
        20050 => Some(16),
        20075 => Some(24),
        20100 => Some(32),
        20125 => Some(40),
        20150 => Some(48),
        20175 => Some(56),
        2020 => Some(64),
        10325 => Some(80),
        2030 => Some(96),
        10235 => Some(112),
        10345 => Some(144),
        1035 => Some(160),
        10355 => Some(176),
        _ => None,
    }
}

fn fitq_codebook(codebook: &str, bits: usize) -> bool {
    matches!((codebook, bits),
        ("fitq_fq0p5", 20050) | ("fitq_fq0p75", 20075) | ("fitq_fq1", 20100)
        | ("fitq_fq1p25", 20125) | ("fitq_fq1p5", 20150) | ("fitq_fq1p75", 20175)
        | ("fitq_fq2", 2020) | ("fitq_q3k2p5", 10325)
        | ("fitq_fq3", 2030) | ("fitq_q2k3p5", 10235)
        | ("fitq_t4", 4) | ("fitq_q3k4p5", 10345) | ("fitq_q3k5", 1035)
        | ("fitq_q3k5p5", 10355) | ("fitq_q4k6", 6) | ("fitq_plain8", 8))
}

/// Untagged banks may read FP16 row scales.
fn require_fitq_abi(geometry: &serde_json::Value) -> Result<()> {
    if geometry["fitq_abi"].as_u64() != Some(1) {
        return Err(DenseTrellisError::Invalid("FITQ fitq_abi mismatch"));
    }
    Ok(())
}

fn check_fitq_abi(a: &serde_json::Value, b: &serde_json::Value) -> Result<()> {
    if a.get("fitq_abi").is_some() || b.get("fitq_abi").is_some() {
        require_fitq_abi(a)?;
        require_fitq_abi(b)?;
    }
    Ok(())
}

pub fn validate_fitq_abi(manifest: &serde_json::Value) -> Result<()> {
    require_fitq_abi(&manifest["families"]["dense_trellis_k6"])
}

/// Validates that a `trellis_input` program's `geometry["k_order"]` matches the activation order
/// expected by `codebook` (at `bits`):
/// - FITQ 2.0 dense codebooks read `FITQ2_A16_K_PERM` order (`geometry["k_order"] == "fitq2"`).
/// - Non-FITQ codebooks (`mcg`, `mul1`, `e4m3`, `f16`) read natural order (`k_order` absent or `"natural"`).
pub fn validate_input_k_order(input_geometry: &serde_json::Value, codebook: &str, bits: usize) -> Result<()> {
    let k_order = input_geometry.get("k_order");
    if fitq_codebook(codebook, bits) || codebook.starts_with("fitq_") {
        if k_order.and_then(serde_json::Value::as_str) != Some("fitq2") {
            return Err(DenseTrellisError::Invalid(
                "FITQ native_input requires geometry.k_order == \"fitq2\"",
            ));
        }
    } else {
        match k_order {
            None => {}
            Some(value) if value.as_str() == Some("natural") => {}
            Some(_) => {
                return Err(DenseTrellisError::Invalid(
                    "non-FITQ native_input requires natural k_order",
                ));
            }
        }
    }
    Ok(())
}

/// A FITQ core program reads one native row scale per output after its tiles.
fn fitq_row_scale_bytes(codebook: &str, g: DenseTrellisGeometry) -> usize {
    if fitq_codebook(codebook, g.bits) { 4 * g.output } else { 0 }
}

fn validate_manifest(specs: [&ProgramSpec; 3], g: DenseTrellisGeometry, codebook: &str,
    w: DenseTrellisWorkspace) -> Result<()> {
    if !(fitq_codebook(codebook, g.bits) || (matches!(codebook, "mcg" | "mul1" | "e4m3" | "f16")
        && matches!(g.bits, 3 | 4 | 5 | 6 | 8))) {
        return Err(DenseTrellisError::Invalid("codebook"));
    }
    let compiled_rows = specs[1].capacity_rows as usize;
    DenseTrellisGeometry { rows: compiled_rows, ..g }.workspace()?;
    let compiled_partial = compiled_rows.checked_mul(g.input.div_ceil(1024))
        .and_then(|v|v.checked_mul(g.output)).and_then(|v|v.checked_mul(4))
        .ok_or(DenseTrellisError::Invalid("manifest scratch overflow"))?;
    for (i, spec) in specs.iter().enumerate() {
        let pointers = [INPUT, CORE, OUTPUT][i];
        if compiled_rows < g.rows || spec.capacity_rows as usize != compiled_rows
            || spec.scalar_kinds.as_slice() != [b"ii".as_slice(), b"iii", b"ii"][i]
            || spec.pointers.iter().map(String::as_str).ne(pointers.iter().copied())
            || spec.geometry["max_rows"].as_u64() != Some(compiled_rows as u64) {
            return Err(DenseTrellisError::Invalid("manifest capacity/pointers/scalars"));
        }
    }
    let input = &specs[0].geometry;
    let core = &specs[1].geometry;
    let output = &specs[2].geometry;
    if ![input, core, output].into_iter().all(rotates_in_128) {
        return Err(DenseTrellisError::Invalid(ROTATION_REFUSED));
    }
    validate_input_k_order(input, codebook, g.bits)?;
    if !matching_rotated_dtype(input, core)
        || input["features"].as_u64() != Some(g.input as u64) || input["input_dtype"].as_str() != Some(g.input_dtype.name())
        || output["features"].as_u64() != Some(g.output as u64) || output["output_dtype"].as_str() != Some(g.output_dtype.name())
        || !specs[0].scratch.is_empty() || !specs[2].scratch.is_empty() || specs[1].scratch.len() != 1
        || core["codebook"].as_str() != Some(codebook)
        || [("abi_version", 1), ("input_features", g.input), ("output_features", g.output),
            ("bits", g.bits), ("sharded_side", g.side), ("rotation_count", 1),
            ("split_k_blocks", 8), ("splits", g.input.div_ceil(1024)), ("ctas_per_sm", 4)]
            .iter().any(|&(key, value)| core[key].as_u64() != Some(value as u64))
        || w != g.workspace()?
        || specs[1].scratch.get("partial").copied() != Some(compiled_partial as u64) {
        return Err(DenseTrellisError::Invalid("manifest geometry/dtype/scratch"));
    }
    parse_decode_route_thresholds(specs[1])?;
    Ok(())
}

pub fn validate_static_manifest(specs: [&ProgramSpec; 3], g: DenseTrellisGeometry,
    codebook: &str) -> Result<()> {
    if !matches!(g.bits, 6 | 8) || codebook != "mul1" || g.input_dtype != TrellisDType::Bf16 {
        return Err(DenseTrellisError::Invalid("static K6/K8 MUL1 BF16 geometry"));
    }
    let compiled_rows = specs[1].capacity_rows as usize;
    DenseTrellisGeometry { rows: compiled_rows, ..g }.workspace()?;
    for (i, spec) in specs.iter().enumerate() {
        let pointers = [INPUT, STATIC_CORE, OUTPUT][i];
        if compiled_rows < g.rows || spec.capacity_rows as usize != compiled_rows
            || spec.scalar_kinds.as_slice() != [b"ii".as_slice(), b"iii", b"ii"][i]
            || spec.pointers.iter().map(String::as_str).ne(pointers.iter().copied())
            || !spec.scratch.is_empty()
            || spec.geometry["max_rows"].as_u64() != Some(compiled_rows as u64) {
            return Err(DenseTrellisError::Invalid("static manifest capacity/pointers/scalars/scratch"));
        }
    }
    let input = &specs[0].geometry;
    let core = &specs[1].geometry;
    let output = &specs[2].geometry;
    if ![input, core, output].into_iter().all(rotates_in_128) {
        return Err(DenseTrellisError::Invalid(ROTATION_REFUSED));
    }
    validate_input_k_order(input, codebook, g.bits)?;
    if !matching_rotated_dtype(input, core)
        || core["input_dtype"].as_str() != Some("bf16")
        || input["features"].as_u64() != Some(g.input as u64)
        || input["input_dtype"].as_str() != Some("bf16")
        || output["features"].as_u64() != Some(g.output as u64)
        || output["output_dtype"].as_str() != Some(g.output_dtype.name())
        || core["codebook"].as_str() != Some(codebook)
        || core["schedule"].as_str() != Some("static_prefill_128x64")
        || [input, core, output].iter().any(|geom| geom.get("groups")
            .is_some_and(|v| v.as_u64() != Some(1)))
        || [input, output].iter().any(|geom| geom["exact_row_cap"].as_u64()
            .is_none_or(|cap| cap < compiled_rows as u64))
        || core["decode_route_thresholds"].as_array().is_none_or(|v| !v.is_empty())
        || [( "abi_version", 1), ("input_features", g.input), ("output_features", g.output),
            ("bits", g.bits), ("sharded_side", g.side), ("rotation_count", 1),
            ("split_k_blocks", 8), ("splits", g.input.div_ceil(1024)),
            ("ctas_per_sm", 4), ("exact_row_cap", compiled_rows)]
            .iter().any(|&(key, value)| core[key].as_u64() != Some(value as u64)) {
        return Err(DenseTrellisError::Invalid("static manifest geometry/dtype/schedule"));
    }
    Ok(())
}

fn validate_fused_manifest(spec: &ProgramSpec, g: DenseTrellisGeometry, codebook: &str) -> Result<usize> {
    // fitq_plain8 fused payloads carry the native row scales after the tiles (payload_tail).
    if g.bits != 8 || !(matches!(codebook, "mcg" | "mul1") || fitq_codebook(codebook, 8))
        || g.input_dtype != TrellisDType::Bf16 {
        return Err(DenseTrellisError::Invalid("fused K8 geometry/codebook"));
    }
    if !rotates_in_128(&spec.geometry) || spec.geometry.get("prerotated_input").is_some() {
        return Err(DenseTrellisError::Invalid(ROTATION_REFUSED));
    }
    let compiled_rows = spec.capacity_rows as usize;
    if !(1..=TRELLIS_PARTIAL_ROWS).contains(&compiled_rows) {
        return Err(DenseTrellisError::Invalid("fused K8 capacity_rows"));
    }
    let live_rows = spec.geometry["live_rows"].as_bool().unwrap_or(false);
    let mut expected_pointers: Vec<&str> = fused_pointers(g.side == 2).to_vec();
    if live_rows {
        expected_pointers.push("live_rows_ptr");
    }
    let expected_output = if g.side == 2 { "raw_f32" } else { g.output_dtype.name() };
    let compiled_scratch = fused_scratch_bytes(compiled_rows, g.input, g.output)?;
    let geom = &spec.geometry;
    if spec.scalar_kinds.as_slice() != b"ii"
        || spec.pointers.iter().map(String::as_str).ne(expected_pointers.iter().copied())
        || geom["fused_transform"].as_bool() != Some(true)
        || geom["input_dtype"].as_str() != Some("bf16")
        || geom["output_dtype"].as_str() != Some(expected_output)
        || geom["codebook"].as_str() != Some(codebook)
        || geom["max_rows"].as_u64() != Some(compiled_rows as u64)
        || geom["exact_row_cap"].as_u64() != Some(compiled_rows as u64)
        || [("abi_version", 1), ("input_features", g.input), ("output_features", g.output),
            ("bits", 8), ("sharded_side", g.side), ("split_k_blocks", 8),
            ("splits", g.input.div_ceil(1024)), ("ctas_per_sm", 4)]
            .iter().any(|&(key, value)| geom[key].as_u64() != Some(value as u64))
        || spec.scratch.len() != 1
        || spec.scratch.get("scratch").copied() != Some(compiled_scratch as u64)
    {
        return Err(DenseTrellisError::Invalid("fused K8 manifest geometry/dtype/scratch"));
    }
    parse_decode_route_thresholds(spec)?;
    Ok(compiled_rows)
}

fn validate_fused_live_manifest(live_spec: &ProgramSpec, base_spec: &ProgramSpec,
    g: DenseTrellisGeometry, codebook: &str, base_max_rows: usize) -> Result<usize> {
    if live_spec.geometry["live_rows"].as_bool() != Some(true) {
        return Err(DenseTrellisError::Invalid("fused K8 _live manifest missing live_rows"));
    }
    check_fitq_abi(&live_spec.geometry, &base_spec.geometry)?;
    let live_max_rows = validate_fused_manifest(live_spec, g, codebook)?;
    if live_max_rows != base_max_rows {
        return Err(DenseTrellisError::Invalid("fused K8 _live capacity differs from base"));
    }
    if parse_decode_route_thresholds(live_spec)? != parse_decode_route_thresholds(base_spec)? {
        return Err(DenseTrellisError::Invalid("fused K8 _live decode_route_thresholds differs from base"));
    }
    Ok(live_max_rows)
}

fn parse_manifest_spec_optional(entries: ProgramList<'_>, name: &str) -> Result<Option<ProgramSpec>> {
    match parse_manifest_spec(entries, name) {
        Err(DenseTrellisError::MissingProgram(_)) => Ok(None),
        spec => spec.map(Some),
    }
}

fn parse_manifest_spec(entries: ProgramList<'_>, name: &str) -> Result<ProgramSpec> {
    let entry = match entries.find(name) {
        Match::One(entry) => entry,
        Match::Missing => return Err(DenseTrellisError::MissingProgram(name.to_owned())),
        Match::Duplicate => return Err(DenseTrellisError::Invalid("duplicate native program")),
    };
    let pointers = entry["pointers"].as_array().ok_or(DenseTrellisError::Invalid("program pointers"))?
        .iter().map(|p| p["name"].as_str().map(str::to_owned)
            .ok_or(DenseTrellisError::Invalid("program pointer name"))).collect::<Result<Vec<_>>>()?;
    let scalar_kinds = entry["scalars"].as_array().ok_or(DenseTrellisError::Invalid("program scalars"))?
        .iter().map(|s| match s["type"].as_str() {
            Some("int32") => Ok(b'i'), Some("int64") => Ok(b'l'), Some("float32") => Ok(b'f'),
            _ => Err(DenseTrellisError::Invalid("program scalar type")),
        }).collect::<Result<Vec<_>>>()?;
    let scratch = entry["scratch_bytes_at_capacity"].as_object()
        .ok_or(DenseTrellisError::Invalid("program scratch"))?.iter().map(|(name, n)|
            n.as_u64().map(|n| (name.clone(), n)).ok_or(DenseTrellisError::Invalid("program scratch extent")))
        .collect::<Result<_>>()?;
    let capacity_rows = entry["capacity_rows"].as_u64().and_then(|n| u32::try_from(n).ok())
        .ok_or(DenseTrellisError::Invalid("program capacity"))?;
    Ok(ProgramSpec { name: name.to_owned(), pointers, scalar_kinds, scratch, capacity_rows,
        geometry: entry["geometry"].clone() })
}

/// Validate the same native ABI for offline admission without loading CUDA.
/// The runtime additionally verifies the compiled library's table at load.
pub fn validate_package_geometry(manifest: &dyn ProgramManifest, input: usize, output: usize,
    side: usize, codebook: &str, rows: usize, output_dtype: TrellisDType) -> Result<Vec<String>> {
    validate_package_geometry_bits(manifest, input, output, side, 6, codebook, rows, output_dtype)
}

/// As [`validate_package_geometry`] at an explicit trellis width (K4 MTP stages).
pub fn validate_package_geometry_bits(manifest: &dyn ProgramManifest, input: usize, output: usize,
    side: usize, bits: usize, codebook: &str, rows: usize, output_dtype: TrellisDType) -> Result<Vec<String>> {
    validate_package_geometry_bits_with_egress(manifest, input, output, side, bits, codebook, rows, output_dtype, None)
}

/// Validate the static chain without loading a native library.
pub fn validate_static_package_geometry_bits(manifest: &dyn ProgramManifest,
    input: usize, output: usize, side: usize, bits: usize, codebook: &str,
    rows: usize, output_dtype: TrellisDType) -> Result<Vec<String>> {
    let policy = DenseTrellisPolicy::from_static_metadata(
        &manifest.document()["families"]["dense_trellis_k6"], input, output, side, bits, codebook)?;
    policy.validate_rows(rows)?;
    let names = vec![policy.native_input, policy.native, policy.output_program];
    let entries = manifest.programs().ok_or(DenseTrellisError::Invalid("program inventory"))?;
    let specs = names.iter().map(|name| parse_manifest_spec(entries, name)).collect::<Result<Vec<_>>>()?;
    validate_static_manifest([&specs[0], &specs[1], &specs[2]],
        DenseTrellisGeometry { input, output, bits, side, rows,
            input_dtype: TrellisDType::Bf16, output_dtype }, codebook)?;
    Ok(names)
}

/// Validate an alternate egress for a shared compute geometry.
pub fn validate_package_geometry_bits_with_egress(manifest: &dyn ProgramManifest, input: usize, output: usize,
    side: usize, bits: usize, codebook: &str, rows: usize, output_dtype: TrellisDType,
    egress: Option<&str>) -> Result<Vec<String>> {
    let policy = DenseTrellisPolicy::from_geometry_metadata(&manifest.document()["families"]["dense_trellis_k6"],
        input, output, side, bits, codebook)?;
    validate_policy(manifest, &policy, rows, output_dtype, egress)
}

fn validate_policy(manifest: &dyn ProgramManifest, policy: &DenseTrellisPolicy, rows: usize,
    output_dtype: TrellisDType, egress: Option<&str>) -> Result<Vec<String>> {
    let (input, output, side, bits, codebook) =
        (policy.input, policy.output, policy.side, policy.bits, policy.codebook.as_str());
    policy.validate_rows(rows)?;
    let mut names = vec![
        policy.native_input.clone(),
        policy.native.clone(),
        egress.map(str::to_owned).unwrap_or_else(|| policy.output_program.clone()),
    ];
    let entries = manifest.programs().ok_or(DenseTrellisError::Invalid("program inventory"))?;
    let specs = names.iter().map(|name| parse_manifest_spec(entries, name)).collect::<Result<Vec<_>>>()?;
    let geometry = DenseTrellisGeometry { input, output, bits, side, rows,
        input_dtype: TrellisDType::Bf16, output_dtype };
    validate_manifest([&specs[0], &specs[1], &specs[2]], geometry, codebook, geometry.workspace()?)?;
    if fitq_codebook(codebook, bits) {
        validate_fitq_abi(manifest.document())?;
        require_fitq_abi(&specs[1].geometry)?;
    }
    if let Some(fused_name) = policy.fused_program_for(output_dtype) {
        let fused_spec = parse_manifest_spec(entries, fused_name)?;
        check_fitq_abi(&specs[1].geometry, &fused_spec.geometry)?;
        validate_fused_manifest(&fused_spec, geometry, codebook)?;
        names.push(fused_name.to_owned());
    }
    Ok(names)
}

/// What a bucketed section needs from the package to launch one projection's `route`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PackageLiveRoute {
    /// `*_live` twins that are absent, malformed or too narrow, each with its reason.
    pub missing: Vec<String>,
    /// Row edges below the widest bucket where the route switches arithmetic.
    pub edges: Vec<usize>,
}

/// The bucket-admission rule of [`DenseTrellisDispatch::missing_live`] and
/// [`DenseTrellisDispatch::decode_route_thresholds`], read from `PROGRAMS.json` without
/// loading a native library: buckets the exact fused K8 program covers need its fused twin,
/// any other bucket the non-fused input and core twins, plus the egress twin for `Local`.
#[allow(clippy::too_many_arguments)]
pub fn package_live_route(manifest: &dyn ProgramManifest, input: usize, output: usize, side: usize,
    bits: usize, codebook: &str, output_dtype: TrellisDType, egress: Option<&str>, route: TrellisRoute,
    buckets: &[usize]) -> Result<PackageLiveRoute> {
    let widest = buckets.iter().copied().max().ok_or(DenseTrellisError::Invalid("empty live bucket set"))?;
    let policy = DenseTrellisPolicy::from_geometry_metadata(&manifest.document()["families"]["dense_trellis_k6"],
        input, output, side, bits, codebook)?;
    let entries = manifest.programs().ok_or(DenseTrellisError::Invalid("program inventory"))?;
    let geometry = DenseTrellisGeometry { input, output, bits, side, rows: widest,
        input_dtype: TrellisDType::Bf16, output_dtype };
    let core = parse_manifest_spec(entries, &policy.native)?;
    let fused = policy.fused_program_for(output_dtype).map(|name| {
        let spec = parse_manifest_spec(entries, name)?;
        let rows = validate_fused_manifest(&spec, geometry, codebook)?;
        Ok::<_, DenseTrellisError>((spec, rows))
    }).transpose()?;
    let raw_f32 = side == 2;
    let edges = thresholds_from_specs(fused.as_ref().map(|(spec, rows)| (spec, *rows, raw_f32)), &core,
        route, widest, true)?;
    let mut missing = Vec::new();
    if route == TrellisRoute::Local && side == 2 {
        missing.push(format!("{}: K-split projections have no local route", policy.native));
        return Ok(PackageLiveRoute { missing, edges });
    }
    let fused = fused.filter(|_| raw_f32 == (route == TrellisRoute::Core));
    let fused_rows = fused.as_ref().map_or(0, |(_, rows)| *rows);
    let mut twin = |name: &str, bucket: usize, capacity: &dyn Fn(&ProgramSpec, &ProgramSpec) -> Result<usize>| {
        let live_name = crate::live_program_name(name);
        match parse_manifest_spec(entries, name).and_then(|exact|
            capacity(&exact, &parse_manifest_spec(entries, &live_name)?)) {
            Ok(rows) if rows >= bucket => (),
            Ok(rows) => missing.push(format!("{live_name} (capacity {rows} below required bucket {bucket})")),
            Err(error) => missing.push(format!("{live_name} ({error})")),
        }
    };
    if let (Some((spec, _)), Some(bucket)) = (&fused, buckets.iter().copied().filter(|&b| b <= fused_rows).max()) {
        twin(&spec.name, bucket, &|exact, live| validate_fused_live_manifest(live, exact, geometry, codebook, fused_rows));
    }
    if let Some(bucket) = buckets.iter().copied().filter(|&b| b > fused_rows).max() {
        let same_abi = |exact: &ProgramSpec, live: &ProgramSpec| {
            crate::validate_live_twin(exact, live, &[])?;
            Ok(live.capacity_rows as usize)
        };
        twin(&policy.native_input, bucket, &|exact, live| {
            validate_input_k_order(&exact.geometry, codebook, bits)?;
            same_abi(exact, live)
        });
        twin(&policy.native, bucket, &|exact, live| {
            validate_live_core_spec(exact, live)?;
            Ok(unfused_live_max_bucket(live.capacity_rows as usize, TRELLIS_LIVE_WIDE_ADMITTED))
        });
        if route == TrellisRoute::Local { twin(egress.unwrap_or(&policy.output_program), bucket, &same_abi); }
    }
    Ok(PackageLiveRoute { missing, edges })
}

fn matching_rotated_dtype(input: &serde_json::Value, core: &serde_json::Value) -> bool {
    let input_dtype = input.get("output_dtype").map_or(Some("f16"), serde_json::Value::as_str);
    let core_dtype = core.get("input_dtype").map_or(Some("f16"), serde_json::Value::as_str);
    matches!(input_dtype, Some("f16" | "bf16")) && input_dtype == core_dtype
}

/// Validate typed output operands without launching device work.
pub fn validate_output_buffers(rows: usize, width: usize, dtype: TrellisDType,
    accumulator: Buffer, svh: Buffer, output: Buffer) -> Result<()> {
    let elements = rows.checked_mul(width).filter(|&n| n > 0)
        .ok_or(DenseTrellisError::Invalid("output extent overflow or empty"))?;
    let bytes = |n: usize, size: usize| n.checked_mul(size)
        .ok_or(DenseTrellisError::Invalid("output extent overflow"));
    buffers("output", &[("accumulator", accumulator, bytes(elements, 4)?),
        ("svh", svh, bytes(width, 2)?), ("output", output, bytes(elements, dtype.bytes())?)])
}

fn buffers(stage: &'static str, items: &[(&'static str, Buffer, usize)]) -> Result<()> {
    let device = items[0].1.device_id;
    for &(operand, b, required) in items {
        let reason = if b.ptr.is_null() { "null pointer" }
            else if b.bytes < required { "short extent" }
            else if matches!(operand, "payload" | "member payload") && b.bytes != required { "payload extent differs from program" }
            else if device < 0 || b.device_id != device { "device mismatch" }
            else if b.flags != 0 { "unsupported flags" }
            else if b.ptr as usize % 16 != 0 { "misaligned pointer" }
            else if (b.ptr as usize).checked_add(b.bytes).is_none() { "address overflow" }
            else { continue };
        return Err(DenseTrellisError::Buffer { stage, operand, reason, address: b.ptr as usize,
            actual: b.bytes, required, device: b.device_id, expected_device: device, flags: b.flags });
    }
    Ok(())
}
fn disjoint(items: &[Buffer]) -> Result<()> {
    for (i, a) in items.iter().enumerate() {
        for b in &items[..i] {
            if (a.ptr as usize) < b.ptr as usize + b.bytes && (b.ptr as usize) < a.ptr as usize + a.bytes {
                return Err(DenseTrellisError::Invalid("overlapping buffers"));
            }
        }
    }
    Ok(())
}

fn validate_step_header(
    stage: &'static str,
    header: crate::DecodeStepHeaderDeviceRef,
    expected_device: i32,
    items: &[Buffer],
) -> Result<()> {
    let b = header.buffer();
    let required = std::mem::size_of::<crate::DecodeStepHeader>();
    let reason = if b.ptr.is_null() { "null pointer" }
        else if b.bytes < required { "short extent" }
        else if expected_device < 0 || b.device_id != expected_device { "device mismatch" }
        else if b.flags != 0 { "unsupported flags" }
        else if (b.ptr as usize) % std::mem::align_of::<crate::DecodeStepHeader>() != 0 { "misaligned pointer" }
        else if (b.ptr as usize).checked_add(b.bytes).is_none() { "address overflow" }
        else { "" };
    if !reason.is_empty() {
        return Err(DenseTrellisError::Buffer {
            stage,
            operand: "decode_step_header",
            reason,
            address: b.ptr as usize,
            actual: b.bytes,
            required,
            device: b.device_id,
            expected_device,
            flags: b.flags,
        });
    }
    for &item in items {
        if item.device_id != expected_device {
            return Err(DenseTrellisError::Buffer {
                stage,
                operand: "operand",
                reason: "device mismatch",
                address: item.ptr as usize,
                actual: item.bytes,
                required: item.bytes,
                device: item.device_id,
                expected_device,
                flags: item.flags,
            });
        }
    }
    ensure_disjoint_range(b.ptr as usize, required, items)
}

fn ensure_disjoint_range(addr: usize, len: usize, items: &[Buffer]) -> Result<()> {
    let end = addr.checked_add(len)
        .ok_or(DenseTrellisError::Invalid("decode_step_header address overflow"))?;
    for b in items {
        let start = b.ptr as usize;
        let b_end = start.checked_add(b.bytes)
            .ok_or(DenseTrellisError::Invalid("buffer address overflow"))?;
        if addr < b_end && start < end {
            return Err(DenseTrellisError::Invalid("decode_step_header overlaps buffer"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    fn geometry() -> DenseTrellisGeometry {
        DenseTrellisGeometry { input: 7168, output: 6144, bits: 6, side: 1, rows: 64,
            input_dtype: TrellisDType::Bf16, output_dtype: TrellisDType::F32 }
    }
    fn specs(g: DenseTrellisGeometry) -> [ProgramSpec; 3] {
        let spec = |names: &[&str], kinds: &[u8], geometry| ProgramSpec { name: "fixture".into(),
            pointers: names.iter().map(|s| s.to_string()).collect(), scalar_kinds: kinds.to_vec(),
            scratch: HashMap::new(), capacity_rows: g.rows as u32, geometry };
        let input = spec(INPUT, b"ii", json!({"features":g.input,"input_dtype":"bf16","max_rows":g.rows}));
        let mut core = spec(CORE, b"iii", json!({"abi_version":1,"input_features":g.input,
            "output_features":g.output,"bits":g.bits,"codebook":"mcg","sharded_side":g.side,
            "rotation_count":1,"max_rows":g.rows,"split_k_blocks":8,"splits":7,"ctas_per_sm":4}));
        core.scratch.insert("partial".into(), (g.rows*g.input.div_ceil(1024)*g.output*4) as u64);
        let output = spec(OUTPUT, b"ii", json!({"features":g.output,"output_dtype":"f32","max_rows":g.rows}));
        [input, core, output]
    }

    /// `{exact}_live` twins of `base`: trailing `live_rows_ptr`, `live_rows: true`, core at `core_rows`.
    fn live_specs(base: &[ProgramSpec; 3], core_rows: usize) -> [ProgramSpec; 3] {
        std::array::from_fn(|i| {
            let mut live = base[i].clone();
            live.name = format!("{}_live", base[i].name);
            live.pointers.push("live_rows_ptr".into());
            live.geometry["live_rows"] = json!(true);
            if i == 1 {
                live.capacity_rows = core_rows as u32;
                live.geometry["max_rows"] = json!(core_rows);
                live.scratch.insert("partial".into(), (core_rows*7*6144*4) as u64);
            }
            live
        })
    }

    #[test]
    fn unfused_live_twins_keep_the_exact_chain_abi_and_route_edges() {
        let mut base = specs(DenseTrellisGeometry { rows: 4096, ..geometry() });
        for (spec, name) in base.iter_mut().zip(["trellis_input_k7168_bf16", "trellis_x_mcg", "trellis_output_n6144_f32"]) {
            spec.name = name.into();
        }
        base[1].geometry["decode_route_thresholds"] = json!([8, 16, 32]);
        fn refs(specs: &[ProgramSpec; 3]) -> [&ProgramSpec; 3] { [&specs[0], &specs[1], &specs[2]] }
        let live = live_specs(&base, 64);
        validate_unfused_live(refs(&base), refs(&live)).unwrap();
        // A narrower live core (still within the live limit) is accepted.
        validate_unfused_live(refs(&base), refs(&live_specs(&base, 32))).unwrap();

        let reject = |live: [ProgramSpec; 3], needle: &str| {
            let err = validate_unfused_live(refs(&base), refs(&live)).unwrap_err().to_string();
            assert!(err.contains(needle), "{needle}: {err}");
        };
        // Above the 64-row live decode limit.
        reject(live_specs(&base, 128), "capacity");
        // Live core declares a different route edge than the exact core.
        let mut moved = live_specs(&base, 64);
        moved[1].geometry["decode_route_thresholds"] = json!([8, 16, 48]);
        reject(moved, "decode_route_thresholds");
        // Any geometry change beyond max_rows (codebook, splits) fails closed.
        let mut book = live_specs(&base, 64);
        book[1].geometry["codebook"] = json!("mul1");
        reject(book, "codebook");
        // Missing trailing pointer on the input or output twin.
        let mut input = live_specs(&base, 64);
        input[0].pointers.pop();
        reject(input, "live_rows_ptr");
        let mut output = live_specs(&base, 64);
        output[2].capacity_rows = 64;
        reject(output, "capacity");
        // Max-rows geometry must equal the live core's capacity.
        let mut stale = live_specs(&base, 64);
        stale[1].geometry["max_rows"] = json!(4096);
        reject(stale, "capacity");
        // Checked standalone "partial" scratch validation (#1566, #1567 I3):
        // short, oversized, zero, missing, or extra-key scratch manifests must fail closed.
        let exact_partial = (64 * 7 * 6144 * 4) as u64;
        assert_eq!(live[1].scratch.get("partial").copied(), Some(exact_partial));
        for bad_bytes in [0u64, exact_partial - 4, exact_partial + 4, 1234] {
            let mut bad_scratch = live_specs(&base, 64);
            bad_scratch[1].scratch.insert("partial".into(), bad_bytes);
            reject(bad_scratch, "scratch");
        }
        let mut missing_partial = live_specs(&base, 64);
        missing_partial[1].scratch.clear();
        reject(missing_partial, "scratch");
        let mut extra_key = live_specs(&base, 64);
        extra_key[1].scratch.insert("extra".into(), 64);
        reject(extra_key, "scratch");
    }
    #[test]
    fn scratch_and_manifest_contract_preserve_f32_logits() {
        let g = geometry();
        let w = g.workspace().unwrap();
        assert_eq!(w, DenseTrellisWorkspace { rotated: 917504, pointer_table: 8,
            block_scales: 112, partial: 11010048, fused: None, accumulator: 1572864 });
        let mut s = specs(g);
        validate_manifest([&s[0], &s[1], &s[2]], g, "mcg", w).unwrap();
        s[2].geometry["output_dtype"] = json!("bf16");
        assert!(validate_manifest([&s[0], &s[1], &s[2]], g, "mcg", w).is_err());
    }

    /// The manifest rule names what `bind_live` / `missing_live` would lack: the non-fused
    /// chain's twins for K6, only the fused twin where the exact fused K8 program covers every
    /// bucket, and no egress twin for a K-split raw core.
    #[test]
    fn package_live_route_names_the_twins_each_route_launches() {
        let entry = |spec: &ProgramSpec| json!({"name": spec.name,
            "pointers": spec.pointers.iter().map(|name| json!({"name": name})).collect::<Vec<_>>(),
            "scalars": spec.scalar_kinds.iter().map(|_| json!({"type": "int32"})).collect::<Vec<_>>(),
            "scratch_bytes_at_capacity": spec.scratch, "capacity_rows": spec.capacity_rows, "geometry": spec.geometry});
        let buckets = [1, 4, 8, 16, 32, 48, 64];
        let names = ["trellis_input_k7168_bf16", "trellis_x_mcg", "trellis_output_n6144_f32"];
        for (bits, side, route) in [(6, 1, TrellisRoute::Local), (6, 2, TrellisRoute::Core),
            (8, 1, TrellisRoute::Local), (8, 2, TrellisRoute::Core)] {
            let g = DenseTrellisGeometry { rows: 4096, bits, side, ..geometry() };
            let mut exact = specs(g);
            for (spec, name) in exact.iter_mut().zip(names) { spec.name = format!("dense_trellis_k6_{name}"); }
            exact[1].geometry["decode_route_thresholds"] = json!([8, 16, 32]);
            let live = live_specs(&exact, 64);
            let mut policy = json!({"shape": "x", "input_features": 7168, "output_features": 6144, "sharded_side": side,
                "bits": bits, "codebook": "mcg", "native_program": names[1], "native_input": names[0],
                "output_program": "trellis_output_n6144_bf16"});
            let mut programs = exact.iter().chain(&live).map(&entry).collect::<Vec<_>>();
            let fused = format!("dense_trellis_k6_{}_fused", names[1]);
            if bits == 8 {
                policy["fused_program"] = json!(format!("{}_fused", names[1]));
                if side == 1 { policy["fused_f32_program"] = policy["fused_program"].clone(); }
                let pointers = if side == 2 { FUSED_RAW } else { FUSED_EGRESS };
                programs.push(entry(&ProgramSpec { name: fused.clone(),
                    pointers: pointers.iter().map(|name| name.to_string()).collect(), scalar_kinds: b"ii".to_vec(),
                    scratch: HashMap::from([("scratch".into(), fused_scratch_bytes(129, 7168, 6144).unwrap() as u64)]),
                    capacity_rows: 129, geometry: json!({"abi_version": 1, "fused_transform": true,
                        "input_features": 7168, "output_features": 6144, "bits": 8, "codebook": "mcg", "sharded_side": side,
                        "max_rows": 129, "split_k_blocks": 8, "splits": 7, "input_dtype": "bf16",
                        "output_dtype": if side == 2 { "raw_f32" } else { "f32" }, "ctas_per_sm": 4, "exact_row_cap": 129,
                        "decode_route_thresholds": []}) }));
            }
            let resolve = |programs: &[serde_json::Value]| package_live_route(
                &json!({"families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [policy.clone()]}}, "programs": programs}),
                7168, 6144, side, bits, "mcg", TrellisDType::F32, Some(&exact[2].name), route, &buckets).unwrap();
            let without = |name: &str| programs.iter().filter(|p| p["name"].as_str() != Some(name)).cloned().collect::<Vec<_>>();
            if bits == 8 {
                // The exact route is fused at every bucket, so non-fused twins never stand in.
                let gap = resolve(&programs);
                assert!(gap.missing.len() == 1 && gap.missing[0].starts_with(&format!("{fused}_live")), "{:?}", gap.missing);
                assert_eq!(gap.edges, Vec::<usize>::new());
                let mut twin = programs.last().unwrap().clone();
                twin["name"] = json!(format!("{fused}_live"));
                twin["pointers"].as_array_mut().unwrap().push(json!({"name": "live_rows_ptr"}));
                twin["geometry"]["live_rows"] = json!(true);
                assert_eq!(resolve(&[programs.clone(), vec![twin]].concat()), PackageLiveRoute::default());
                continue;
            }
            assert_eq!(resolve(&programs), PackageLiveRoute { missing: vec![], edges: vec![8, 16, 32] });
            for (i, spec) in live.iter().enumerate() {
                let gap = resolve(&without(&spec.name)).missing;
                if i == 2 && side == 2 { assert!(gap.is_empty(), "a raw core has no egress: {gap:?}"); continue; }
                assert!(gap.len() == 1 && gap[0].starts_with(&spec.name), "{gap:?}");
            }
            let mut narrow = without(&live[1].name);
            narrow.push(entry(&live_specs(&exact, 32)[1]));
            assert!(resolve(&narrow).missing[0].contains("capacity 32 below required bucket 64"));
        }
    }

    #[test]
    fn decode_route_thresholds_respect_fused_coverage_and_unfused_edges() {
        let mut s = specs(geometry());
        // Absent key (legacy manifest) is allowed and yields no thresholds <= 64.
        assert_eq!(thresholds_from_specs(None, &s[1], TrellisRoute::Local, 64, true).unwrap(), Vec::<usize>::new());
        // Above 64 on a striped-capable non-fused route, edge 64 is emitted even for legacy manifests.
        assert_eq!(thresholds_from_specs(None, &s[1], TrellisRoute::Local, 128, true).unwrap(), vec![64]);
        // Static prefill (striped_capable = false, e.g. Ergo) NEVER emits edge 64.
        assert_eq!(thresholds_from_specs(None, &s[1], TrellisRoute::Local, 4096, false).unwrap(), Vec::<usize>::new());

        s[1].geometry["decode_route_thresholds"] = json!([8, 16, 32, 48]);
        assert_eq!(thresholds_from_specs(None, &s[1], TrellisRoute::Local, 64, true).unwrap(), vec![8, 16, 32, 48]);
        assert_eq!(thresholds_from_specs(None, &s[1], TrellisRoute::Local, 128, true).unwrap(), vec![8, 16, 32, 48, 64]);
        assert_eq!(thresholds_from_specs(None, &s[1], TrellisRoute::Core, 32, true).unwrap(), vec![8, 16]);
        assert_eq!(thresholds_from_specs(None, &s[1], TrellisRoute::Core, 128, true).unwrap(), vec![8, 16, 32, 48, 64]);

        let mut fused = s[1].clone();
        fused.geometry["decode_route_thresholds"] = json!([]);
        // Side=1 local fused (raw_f32=false): applies to Local only; Core still uses unfused core edges.
        assert_eq!(thresholds_from_specs(Some((&fused, 129, false)), &s[1], TrellisRoute::Local, 64, true).unwrap(), Vec::<usize>::new());
        assert_eq!(thresholds_from_specs(Some((&fused, 129, false)), &s[1], TrellisRoute::Local, 128, true).unwrap(), Vec::<usize>::new());
        assert_eq!(thresholds_from_specs(Some((&fused, 24, false)), &s[1], TrellisRoute::Local, 64, true).unwrap(), vec![24, 32, 48]);
        assert_eq!(thresholds_from_specs(Some((&fused, 24, false)), &s[1], TrellisRoute::Local, 128, true).unwrap(), vec![24, 32, 48, 64]);
        // Fused covering 1..=96 transitions to 2-stripe unfused at 96, not at 64.
        assert_eq!(thresholds_from_specs(Some((&fused, 96, false)), &s[1], TrellisRoute::Local, 128, true).unwrap(), vec![96]);
        assert_eq!(thresholds_from_specs(Some((&fused, 129, false)), &s[1], TrellisRoute::Core, 64, true).unwrap(), vec![8, 16, 32, 48]);
        assert_eq!(thresholds_from_specs(Some((&fused, 129, false)), &s[1], TrellisRoute::Core, 128, true).unwrap(), vec![8, 16, 32, 48, 64]);
        assert_eq!(thresholds_from_specs(Some((&fused, 24, false)), &s[1], TrellisRoute::Core, 64, true).unwrap(), vec![8, 16, 32, 48]);
        // Side=2 raw_f32 fused (raw_f32=true): applies to Core only; Local ignores raw_f32 fused.
        assert_eq!(thresholds_from_specs(Some((&fused, 129, true)), &s[1], TrellisRoute::Core, 64, true).unwrap(), Vec::<usize>::new());
        assert_eq!(thresholds_from_specs(Some((&fused, 129, true)), &s[1], TrellisRoute::Core, 128, true).unwrap(), Vec::<usize>::new());
        assert_eq!(thresholds_from_specs(Some((&fused, 24, true)), &s[1], TrellisRoute::Core, 64, true).unwrap(), vec![24, 32, 48]);
        assert_eq!(thresholds_from_specs(Some((&fused, 24, true)), &s[1], TrellisRoute::Core, 128, true).unwrap(), vec![24, 32, 48, 64]);
        assert_eq!(thresholds_from_specs(Some((&fused, 129, true)), &s[1], TrellisRoute::Local, 64, true).unwrap(), vec![8, 16, 32, 48]);
        assert_eq!(thresholds_from_specs(Some((&fused, 129, true)), &s[1], TrellisRoute::Local, 128, true).unwrap(), vec![8, 16, 32, 48, 64]);

        // Verify the wide 9-bucket ladder does not straddle any emitted threshold, whereas a
        // malformed wide ladder omitting 64 DOES straddle edge 64 (`48 < 64 < 96`).
        let wide_edges = thresholds_from_specs(None, &s[1], TrellisRoute::Local, 128, true).unwrap();
        let straddles = |buckets: &[usize], edges: &[usize]| {
            let mut prev = 0;
            for &b in buckets {
                if edges.iter().any(|&e| prev < e && e < b) {
                    return true;
                }
                prev = b;
            }
            false
        };
        assert!(!straddles(&[1, 4, 8, 16, 32, 48, 64, 96, 128], &wide_edges));
        assert!(straddles(&[1, 4, 8, 16, 32, 48, 96, 128], &wide_edges));

        // Fail closed on malformed non-array, non-integer, negative, float, zero, or unsorted edges.
        for bad in [
            json!(null),
            json!(16),
            json!("8,16"),
            json!({"edge": 8}),
            json!([8, -1]),
            json!([8, 16.5]),
            json!([8, "16"]),
            json!([0, 8]),
            json!([16, 8]),
            json!([8, 8]),
        ] {
            let mut bad_core = s[1].clone();
            bad_core.geometry["decode_route_thresholds"] = bad.clone();
            assert!(thresholds_from_specs(None, &bad_core, TrellisRoute::Local, 64, true).is_err(), "core should reject {bad}");
            let mut bad_fused = fused.clone();
            bad_fused.geometry["decode_route_thresholds"] = bad.clone();
            assert!(thresholds_from_specs(Some((&bad_fused, 129, false)), &s[1], TrellisRoute::Local, 64, true).is_err(), "fused local should reject {bad}");
            assert!(thresholds_from_specs(Some((&bad_fused, 129, true)), &s[1], TrellisRoute::Core, 64, true).is_err(), "fused core should reject {bad}");
        }
    }
    #[test]
    fn fused_k8_manifest_and_policy_validation_cover_local_f32_and_raw_side2() {
        for (side, out_dtype, expected_odt, expected_ptrs) in [
            (1usize, TrellisDType::Bf16, "bf16", FUSED_EGRESS),
            (1usize, TrellisDType::F32, "f32", FUSED_EGRESS),
            (2usize, TrellisDType::Bf16, "raw_f32", FUSED_RAW),
            (2usize, TrellisDType::F32, "raw_f32", FUSED_RAW),
        ] {
            let g = DenseTrellisGeometry { input: 4096, output: 512, bits: 8, side, rows: 64,
                input_dtype: TrellisDType::Bf16, output_dtype: out_dtype };
            let cap = TRELLIS_PARTIAL_ROWS;
            let mut spec = ProgramSpec {
                name: "dense_trellis_k6_trellis_fixture_mul1_k8_fused".into(),
                pointers: expected_ptrs.iter().map(|s| s.to_string()).collect(),
                scalar_kinds: b"ii".to_vec(),
                scratch: HashMap::from([("scratch".into(), fused_scratch_bytes(cap, 4096, 512).unwrap() as u64)]),
                capacity_rows: cap as u32,
                geometry: json!({
                    "abi_version": 1, "fused_transform": true,
                    "input_features": 4096, "output_features": 512, "bits": 8,
                    "codebook": "mul1", "sharded_side": side, "max_rows": cap,
                    "split_k_blocks": 8, "splits": 4, "input_dtype": "bf16",
                    "output_dtype": expected_odt, "ctas_per_sm": 4, "exact_row_cap": cap,
                    "decode_route_thresholds": [],
                }),
            };
            assert_eq!(validate_fused_manifest(&spec, g, "mul1").unwrap(), cap);
            spec.scratch.insert("scratch".into(), 123);
            assert!(validate_fused_manifest(&spec, g, "mul1").is_err());
            spec.scratch.insert("scratch".into(), fused_scratch_bytes(cap, 4096, 512).unwrap() as u64);
            spec.geometry["output_dtype"] = json!("f16");
            assert!(validate_fused_manifest(&spec, g, "mul1").is_err());
            // FITQ plain8 has the same fused ABI (its row scales trail the payload); t4/q4k6 have none.
            spec.geometry["output_dtype"] = json!(expected_odt);
            spec.geometry["codebook"] = json!("fitq_plain8");
            assert_eq!(validate_fused_manifest(&spec, g, "fitq_plain8").unwrap(), cap);
            assert!(validate_fused_manifest(&spec, g, "mul1").is_err());
            for code in ["fitq_t4", "fitq_q4k6"] {
                spec.geometry["codebook"] = json!(code);
                assert!(validate_fused_manifest(&spec, g, code).is_err(), "{code}");
            }
        }
        let fitq = json!({
            "shape": "glmf_kda_o", "input_features": 4096, "output_features": 4096,
            "sharded_side": 1, "bits": 8, "codebook": "fitq_plain8",
            "native_program": "trellis_glmf_kda_o_fitq_plain8_k8",
            "native_input": "trellis_input_k4096_bf16",
            "output_program": "trellis_output_n4096_bf16",
            "fused_program": "trellis_glmf_kda_o_fitq_plain8_k8_fused",
        });
        let p = DenseTrellisPolicy::from_geometry_metadata(&json!({"abi_version": 1, "row_policies": [fitq.clone()]}),
            4096, 4096, 1, 8, "fitq_plain8").unwrap();
        assert_eq!(p.fused_program_for(TrellisDType::Bf16), Some("dense_trellis_k6_trellis_glmf_kda_o_fitq_plain8_k8_fused"));
        let mut q4k6 = fitq.clone();
        q4k6["bits"] = json!(6);
        q4k6["codebook"] = json!("fitq_q4k6");
        assert!(DenseTrellisPolicy::parse(&q4k6).is_err());
        // Policy selects fused_f32_program for F32 on side=1 and fused_program for BF16 or side=2.
        let entry = json!({
            "shape": "inkling_rel", "input_features": 4608, "output_features": 768,
            "sharded_side": 1, "bits": 8, "codebook": "mcg",
            "native_program": "trellis_inkling_rel_mcg_k8",
            "native_input": "trellis_input_k4608_bf16",
            "output_program": "trellis_output_n768_bf16",
            "fused_program": "trellis_inkling_rel_mcg_k8_fused",
            "fused_f32_program": "trellis_inkling_rel_mcg_k8_fused_f32",
        });
        let family = json!({"abi_version": 1, "row_policies": [entry]});
        let p = DenseTrellisPolicy::from_geometry_metadata(&family, 4608, 768, 1, 8, "mcg").unwrap();
        assert_eq!(p.fused_program_for(TrellisDType::Bf16), Some("dense_trellis_k6_trellis_inkling_rel_mcg_k8_fused"));
        assert_eq!(p.fused_program_for(TrellisDType::F32), Some("dense_trellis_k6_trellis_inkling_rel_mcg_k8_fused_f32"));
        // Reject fused_program on K6.
        let mut bad_k6 = entry.clone();
        bad_k6["bits"] = json!(6);
        assert!(DenseTrellisPolicy::parse(&bad_k6).is_err());
    }

    /// A core can have a live twin while its input has none: a bundle of several families twins the cores another
    /// family decodes through. The exact chain must still load.
    #[test]
    fn a_core_twin_without_its_input_twin_stays_unbound_and_the_exact_chain_loads() {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        let (k, n) = (128usize, 256usize);
        let g = DenseTrellisGeometry { input: k, output: n, bits: 6, side: 1, rows: 128,
            input_dtype: TrellisDType::Bf16, output_dtype: TrellisDType::Bf16 };
        let entry = |name: &str, rows: usize, pointers: &[&str], scalars: usize, scratch: serde_json::Value, mut geometry: serde_json::Value| {
            let live = name.ends_with("_live");
            if live { geometry["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": rows, "scratch_bytes_at_capacity": scratch, "geometry": geometry,
                "pointers": pointers.iter().copied().chain(live.then_some("live_rows_ptr")).map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": vec![json!({"type": "int32"}); scalars]})
        };
        let input = |name: &str| entry(name, 4096, INPUT, 2, json!({}),
            json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096}));
        let core = |name: &str, rows: usize| entry(name, rows, CORE, 3, json!({"partial": rows * n * 4}),
            json!({"abi_version": 1, "input_features": k, "output_features": n, "bits": 6, "codebook": "mul1", "sharded_side": 1,
                "rotation_count": 1, "max_rows": rows, "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4}));
        let output = |name: &str| entry(name, 4096, OUTPUT, 2, json!({}),
            json!({"features": n, "output_dtype": "bf16", "max_rows": 4096}));
        let policy = DenseTrellisPolicy { shape: "x".into(), input: k, output: n, side: 1, bits: 6,
            codebook: "mul1".into(), native: "core".into(), native_input: "in".into(), output_program: "out".into(),
            fused_program: None, fused_f32_program: None, a8_program: None, a8_decode: None };
        let exact = || vec![input("in"), core("core", 4096), output("out"), core("core_live", 64), output("out_live")];
        for with_input in [false, true] {
            let mut entries = exact();
            if with_input { entries.push(input("in_live")); }
            fixture.register_programs(&library, &entries).unwrap();
            let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
            let native = DenseTrellis::load_with_fused(&programs, ["in", "core", "out"], None, g, "mul1").unwrap();
            let d = DenseTrellisDispatch { native, policy: policy.clone(), a8: None, a8_decode: None };
            assert_eq!(d.live_covers(TrellisRoute::Local, 64), with_input);
            // Two stripes overwrite each other's rotated rows, so only a single-stripe live bucket leaves them behind.
            assert_eq!(d.local_rotates_first(64, true, DispatchStep::Decode), with_input);
            assert!(!d.local_rotates_first(65, true, DispatchStep::Decode)
                && d.local_rotates_first(65, false, DispatchStep::Decode));
            assert_eq!(d.missing_live(TrellisRoute::Local, 64).contains(&"in_live".to_string()), !with_input);
        }
    }

    #[test]
    fn two_stripe_unfused_live_rejects_reuse() {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.accept_program_launches(&library).unwrap();
        let (k, n, rows) = (512usize, 256usize, 96usize);
        let entry = |name: &str, cap: usize, pointers: &[&str], scalars: usize, scratch: serde_json::Value, mut geometry: serde_json::Value| {
            let live = name.ends_with("_live");
            if live { geometry["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": cap, "scratch_bytes_at_capacity": scratch, "geometry": geometry,
                "pointers": pointers.iter().copied().chain(live.then_some("live_rows_ptr")).map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": vec![json!({"type": "int32"}); scalars]})
        };
        let input = |name: &str| entry(name, 4096, INPUT, 2, json!({}),
            json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096, "k_order": "fitq2"}));
        let core = |name: &str, cap: usize| entry(name, cap, CORE, 3, json!({"partial": cap * n * 4}),
            json!({"abi_version": 1, "fitq_abi": 1, "input_features": k, "output_features": n, "bits": 6, "codebook": "fitq_q4k6", "sharded_side": 1,
                "rotation_count": 1, "max_rows": cap, "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4}));
        let output = |name: &str| entry(name, 4096, OUTPUT, 2, json!({}),
            json!({"features": n, "output_dtype": "bf16", "max_rows": 4096}));
        let entries = vec![
            input("in"), input("in_live"), core("core", 4096), core("core_live", 64), output("out"), output("out_live"),
        ];
        let policy = DenseTrellisPolicy { shape: "x".into(), input: k, output: n, side: 1, bits: 6,
            codebook: "fitq_q4k6".into(), native: "core".into(), native_input: "in".into(), output_program: "out".into(),
            fused_program: None, fused_f32_program: None, a8_program: None, a8_decode: None };
        fixture.register_programs(&library, &entries).unwrap();
        let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
        let d = DenseTrellisDispatch::load(&programs, policy, 128, TrellisDType::Bf16).unwrap();
        assert!(d.local_rotates_first(64, true, DispatchStep::Decode)
            && !d.local_rotates_first(rows, true, DispatchStep::Decode));
        let mut base = 0x1000_0000usize;
        let mut buf = |bytes: usize| {
            let b = Buffer { ptr: std::ptr::without_provenance_mut(base), bytes, device_id: 0, flags: 0 };
            base += (bytes + 0xfff) & !0xfff;
            b
        };
        let b = DenseTrellisBuffers {
            input: buf(rows * k * 2), suh: buf(k * 2), rotated: buf(rows * k * 2), pointer_table: buf(8),
            payload: buf(d.native.payload_bytes()), scales: buf(d.workspace().block_scales),
            partial: buf(d.native.partial_bytes(rows)), accumulator: buf(rows * n * 4),
            svh: buf(n * 2), fused: buf(64), a8: buf(64), a8_decode: buf(64),
        };
        let out = buf(rows * n * 2);
        let header_buf = buf(16);
        let header = crate::DecodeStepHeaderDeviceRef::from_buffer(header_buf).unwrap();

        // Reuse fails closed on a two-stripe bucket without launching anything.
        fixture.record_program_launches(&library).unwrap();
        assert!(d.local_from(rows, b, InputStep::Reuse, DispatchStep::Decode, out, Some(header), std::ptr::null_mut()).is_err());
        assert!(fixture.program_launches(&library).unwrap().is_empty());
    }

    #[test]
    fn fused_k8_k_split_binds_output_only_live_egress_and_never_substitutes_non_fused() {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        let (k, n, side, cap) = (128usize, 256usize, 2usize, 64usize);
        let g = DenseTrellisGeometry { input: k, output: n, bits: 8, side, rows: 64,
            input_dtype: TrellisDType::Bf16, output_dtype: TrellisDType::F32 };
        let ptrs = |names: &[&str], live: bool| names.iter().copied().chain(live.then_some("live_rows_ptr"))
            .map(|p| json!({"name": p})).collect::<Vec<_>>();
        let geom = |mut g: serde_json::Value, live: bool| { if live { g["live_rows"] = json!(true); } g };
        let input = |live: bool| json!({"name": if live {"in_live"} else {"in"}, "capacity_rows": 4096,
            "pointers": ptrs(INPUT, live), "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {}, "geometry": geom(json!({"features": k, "input_dtype": "bf16",
                "output_dtype": "bf16", "max_rows": 4096}), live)});
        let core = |live: bool| { let rows = if live { 64 } else { 4096 };
            json!({"name": if live {"core_live"} else {"core"}, "capacity_rows": rows,
            "pointers": ptrs(CORE, live), "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {"partial": rows * n * 4},
            "geometry": geom(json!({"abi_version": 1, "input_features": k, "output_features": n, "bits": 8,
                "codebook": "mul1", "sharded_side": side, "rotation_count": 1, "max_rows": rows,
                "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4}), live)}) };
        let output = |live: bool| json!({"name": if live {"out_live"} else {"out"}, "capacity_rows": 4096,
            "pointers": ptrs(OUTPUT, live), "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {}, "geometry": geom(json!({"features": n, "output_dtype": "f32",
                "max_rows": 4096}), live)});
        let fused = |live: bool| json!({"name": if live {"fused_live"} else {"fused"}, "capacity_rows": cap,
            "pointers": ptrs(FUSED_RAW, live), "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {"scratch": fused_scratch_bytes(cap, k, n).unwrap()},
            "geometry": geom(json!({"abi_version": 1, "fused_transform": true, "input_features": k,
                "output_features": n, "bits": 8, "codebook": "mul1", "sharded_side": side, "max_rows": cap,
                "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "output_dtype": "raw_f32",
                "ctas_per_sm": 4, "exact_row_cap": cap, "decode_route_thresholds": []}), live)});
        let policy = DenseTrellisPolicy { shape: "x".into(), input: k, output: n, side, bits: 8,
            codebook: "mul1".into(), native: "core".into(), native_input: "in".into(), output_program: "out".into(),
            fused_program: Some("fused".into()), fused_f32_program: None, a8_program: None, a8_decode: None };
        let load = |entries: Vec<serde_json::Value>, test: &dyn Fn(Result<DenseTrellisDispatch<'_>>)| {
            fixture.register_programs(&library, &entries).unwrap();
            let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
            test(DenseTrellis::load_with_fused(&programs, ["in", "core", "out"], Some("fused"), g, "mul1")
                .map(|native| DenseTrellisDispatch { native, policy: policy.clone(), a8: None, a8_decode: None }));
        };
        let base = || vec![input(false), core(false), output(false), fused(false)];

        // Exactly what the exporter emits for a fused K8 K-split shape: fused + fused_live + out_live,
        // with an in_live owned by another shape of the same input width and no core_live.
        let mut entries = base();
        entries.extend([fused(true), input(true), output(true)]);
        load(entries, &|d| {
            let d = d.unwrap();
            assert!(d.has_fused_live() && d.has_output_live() && !d.has_unfused_live());
            assert_eq!(d.fused_live_max_rows(), Some(cap));
            for rows in [1, 8, 64] {
                assert!(d.live_covers(TrellisRoute::Core, rows), "{rows}");
                assert!(d.fused_live_covers(rows), "{rows}");
                assert!(d.output_live_covers(rows), "{rows}");
                assert!(d.missing_live(TrellisRoute::Core, rows).is_empty());
                assert!(d.missing_output_live_for(rows).is_empty());
            }
            assert!(!d.fused_live_covers(0) && !d.fused_live_covers(cap + 1));
            assert!(!d.output_live_covers(0) && !d.output_live_covers(cap + 1) && !d.output_live_covers(128));
            // `missing_output_live_for(rows)` enforces the same row-range check as
            // `output_live_covers(rows)` / `validate_output_live` (even when `out_live` has
            // compiled capacity 4096 > requested rows > projection limit 64).
            let zero_diag = d.missing_output_live_for(0);
            assert_eq!(zero_diag, vec!["out_live (invalid bucket rows 0)".to_string()]);
            for over in [cap + 1, 128] {
                assert_eq!(
                    d.missing_output_live_for(over),
                    vec![format!("out_live (requested bucket {over} exceeds projection row limit {cap})")]
                );
            }
            for rows in [0, 1, 8, 64, 65, 128] {
                assert_eq!(d.missing_output_live_for(rows).is_empty(), d.output_live_covers(rows), "{rows}");
            }
            assert!(!d.live_covers(TrellisRoute::Local, 8));
            assert!(d.missing_live(TrellisRoute::Local, 8)[0].contains("no local route"));
            assert!(d.missing_output_live().is_empty());
        });

        // Fused exact route without fused_live: never covered by the non-fused live core.
        let mut entries = base();
        entries.extend([input(true), core(true), output(true)]);
        load(entries, &|d| {
            let d = d.unwrap();
            assert!(d.has_unfused_live() && d.has_output_live() && !d.has_fused_live());
            assert_eq!(d.fused_live_max_rows(), None);
            assert!(!d.fused_live_covers(8));
            assert!(!d.live_covers(TrellisRoute::Core, 8));
            assert_eq!(d.missing_live(TrellisRoute::Core, 8), vec!["fused_live".to_string()]);
        });

        // No output twin: both egress probes name it, and `output_live_covers` is false.
        let mut entries = base();
        entries.push(fused(true));
        load(entries, &|d| {
            let d = d.unwrap();
            for rows in [0, 8, cap, cap + 1] {
                assert!(!d.output_live_covers(rows), "{rows}");
                assert_eq!(d.missing_output_live_for(rows), vec!["out_live".to_string()], "{rows}");
            }
            assert_eq!(d.missing_output_live(), vec!["out_live".to_string()]);
        });

        // Real production-loader contract for `out_live` capacity (`validate_live_twin(..., &[])`):
        // (a) Matched smaller exact+live output capacity (`capacity_rows == 64` for in/core/out/out_live,
        // loaded through `DenseTrellis::load_with_fused` -> `load_unfused_live` with canonical `out_live`):
        // covers up to 64, rejects 0 and 128 (`decode_rows > exact+live capacity`) with explicit shortfall.
        let narrow_cap = 64usize;
        let narrow_entries = vec![
            json!({"name": "in", "capacity_rows": narrow_cap,
                "pointers": ptrs(INPUT, false), "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {}, "geometry": {"features": k, "input_dtype": "bf16",
                    "output_dtype": "bf16", "max_rows": narrow_cap}}),
            json!({"name": "core", "capacity_rows": narrow_cap,
                "pointers": ptrs(CORE, false), "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": narrow_cap * n * 4},
                "geometry": {"abi_version": 1, "input_features": k, "output_features": n, "bits": 8,
                    "codebook": "mul1", "sharded_side": side, "rotation_count": 1, "max_rows": narrow_cap,
                    "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4}}),
            json!({"name": "out", "capacity_rows": narrow_cap,
                "pointers": ptrs(OUTPUT, false), "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {}, "geometry": {"features": n, "output_dtype": "f32",
                    "max_rows": narrow_cap}}),
            json!({"name": "out_live", "capacity_rows": narrow_cap,
                "pointers": ptrs(OUTPUT, true), "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {}, "geometry": geom(json!({"features": n, "output_dtype": "f32",
                    "max_rows": narrow_cap}), true)}),
            fused(false),
            fused(true),
        ];
        load(narrow_entries, &|d| {
            let d = d.unwrap();
            assert!(d.has_fused_live() && d.has_output_live());
            assert!(d.output_live_covers(narrow_cap));
            assert!(d.missing_output_live_for(narrow_cap).is_empty());
            assert!(!d.output_live_covers(0));
            assert_eq!(d.missing_output_live_for(0), vec!["out_live (invalid bucket rows 0)".to_string()]);
            for over in [narrow_cap + 1, 128] {
                assert!(!d.output_live_covers(over), "{over}");
                assert_eq!(
                    d.missing_output_live_for(over),
                    vec![format!("out_live (capacity {narrow_cap} below required bucket {over})")]
                );
            }
            for rows in [0, 1, 32, narrow_cap, narrow_cap + 1, 128] {
                assert_eq!(d.missing_output_live_for(rows).is_empty(), d.output_live_covers(rows), "{rows}");
            }
        });

        // (b) Mismatched canonical `out_live` capacity (`out` at 4096, `out_live` at 32):
        // both `load_with_fused` (`load_unfused_live`) and `bind_live` fail closed on capacity mismatch.
        let mut mismatched = base();
        mismatched.push(fused(true));
        mismatched.push(json!({
            "name": "out_live", "capacity_rows": 32,
            "pointers": ptrs(OUTPUT, true), "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {},
            "geometry": geom(json!({"features": n, "output_dtype": "f32", "max_rows": 32}), true),
        }));
        load(mismatched.clone(), &|d| {
            let err = d.err().unwrap();
            assert!(err.to_string().contains("capacity differs from out"), "{err}");
        });
        fixture.register_programs(&library, &mismatched).unwrap();
        let programs = library.programs().unwrap().with_manifest_value(json!({"programs": mismatched})).unwrap();
        let mut d_base = DenseTrellisDispatch {
            native: DenseTrellis::load_with_fused_base_only(&programs, ["in", "core", "out"], Some("fused"), g, "mul1").unwrap(),
            policy: policy.clone(),
            a8: None,
            a8_decode: None,
        };
        let bind_issues = d_base.bind_live(&programs, TrellisRoute::Core, &[64], true);
        assert!(
            bind_issues.iter().any(|issue| issue.contains("out_live (ABI mismatch:") && issue.contains("capacity differs from out")),
            "{bind_issues:?}"
        );
        assert!(!d_base.has_output_live());

        // A core twin without its input twin belongs to another policy of the same core: it stays
        // unbound and the fused live route is untouched.
        let mut entries = base();
        entries.extend([fused(true), core(true)]);
        load(entries, &|d| {
            let d = d.unwrap();
            assert!(d.has_fused_live() && !d.has_unfused_live());
        });
    }

    #[test]
    fn fused_k8_live_requires_matching_capacity_and_propagates_lookup_errors() {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        let (k, n, side, cap) = (128usize, 256usize, 1usize, 64usize);
        let g = DenseTrellisGeometry {
            input: k, output: n, bits: 8, side, rows: 64,
            input_dtype: TrellisDType::Bf16, output_dtype: TrellisDType::Bf16,
        };
        let mk_fused = |name: &str, rows: usize, live: bool, thresholds: serde_json::Value| {
            let mut ptrs = vec!["x", "payload", "suh", "svh", "scratch", "output"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({
                "abi_version": 1, "fused_transform": true,
                "input_features": k, "output_features": n, "bits": 8,
                "codebook": "mul1", "sharded_side": side, "max_rows": rows,
                "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16",
                "output_dtype": "bf16", "ctas_per_sm": 4, "exact_row_cap": rows,
                "decode_route_thresholds": thresholds,
            });
            if live { geom["live_rows"] = json!(true); }
            json!({
                "name": name, "capacity_rows": rows,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"scratch": fused_scratch_bytes(rows, k, n).unwrap()},
                "geometry": geom,
            })
        };
        let base_entries = || vec![
            json!({"name": "in", "capacity_rows": 4096,
                "pointers": INPUT.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": {"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096}}),
            json!({"name": "core", "capacity_rows": 4096,
                "pointers": CORE.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": 4096 * n * 4},
                "geometry": {"abi_version": 1, "input_features": k, "output_features": n, "bits": 8,
                    "codebook": "mul1", "sharded_side": side, "rotation_count": 1, "max_rows": 4096,
                    "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4}}),
            json!({"name": "out", "capacity_rows": 4096,
                "pointers": OUTPUT.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": {"features": n, "output_dtype": "bf16", "max_rows": 4096}}),
            mk_fused("fused", cap, false, json!([])),
        ];

        // 1. Absent _live -> Ok with has_fused_live() == false.
        let entries = base_entries();
        fixture.register_programs(&library, &entries).unwrap();
        let mut programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
        let loaded = DenseTrellis::load_with_fused(&programs, ["in", "core", "out"], Some("fused"), g, "mul1").unwrap();
        assert!(loaded.has_fused() && !loaded.has_fused_live());

        // 2. Non-missing lookup error on _live must propagate instead of returning None.
        programs.insert_record_abi_error_for_test("fused_live", "corrupt live record");
        let err = match DenseTrellis::load_with_fused(&programs, ["in", "core", "out"], Some("fused"), g, "mul1") {
            Ok(_) => panic!("expected lookup error to propagate"),
            Err(err) => err,
        };
        assert!(matches!(&err, DenseTrellisError::Program(e) if e.to_string().contains("corrupt live record")), "{err}");

        // 3. Matching _live capacity -> Ok with has_fused_live() == true.
        let mut entries = base_entries();
        entries.push(mk_fused("fused_live", cap, true, json!([])));
        fixture.register_programs(&library, &entries).unwrap();
        let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
        let loaded = DenseTrellis::load_with_fused(&programs, ["in", "core", "out"], Some("fused"), g, "mul1").unwrap();
        assert!(loaded.has_fused() && loaded.has_fused_live());

        // 4. Larger or smaller _live capacity -> fail closed with Invalid capacity error.
        for bad_cap in [32usize, 128usize] {
            let mut entries = base_entries();
            entries.push(mk_fused("fused_live", bad_cap, true, json!([])));
            fixture.register_programs(&library, &entries).unwrap();
            let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
            let err = match DenseTrellis::load_with_fused(&programs, ["in", "core", "out"], Some("fused"), g, "mul1") {
                Ok(_) => panic!("expected capacity mismatch for bad_cap={bad_cap}"),
                Err(err) => err,
            };
            assert!(matches!(err, DenseTrellisError::Invalid("fused K8 _live capacity differs from base")), "{bad_cap}: {err}");
        }

        // 5. Mismatched decode_route_thresholds on _live -> fail closed.
        let mut entries = base_entries();
        entries.push(mk_fused("fused_live", cap, true, json!([16])));
        fixture.register_programs(&library, &entries).unwrap();
        let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
        let err = match DenseTrellis::load_with_fused(&programs, ["in", "core", "out"], Some("fused"), g, "mul1") {
            Ok(_) => panic!("expected threshold mismatch"),
            Err(err) => err,
        };
        assert!(matches!(err, DenseTrellisError::Invalid("fused K8 _live decode_route_thresholds differs from base")), "{err}");
    }
    #[test]
    fn prefill_workspace_bounds_narrow_split_k_storage() {
        for rows in [64,129,130,2048,4096] {
            let g=DenseTrellisGeometry {rows,..geometry()};
            assert_eq!(g.workspace().unwrap().partial,rows.min(TRELLIS_PARTIAL_ROWS)*7*6144*4);
        }
    }
    #[test]
    fn decode_workspace_uses_live_ceiling_not_wide_compiled_capacity() {
        let g = geometry();
        let wide = DenseTrellisGeometry { rows: 4096, ..g };
        let mut s = specs(wide);
        s[1].scratch.insert("partial".into(), (wide.rows*wide.input.div_ceil(1024)*wide.output*4) as u64);
        assert!(validate_manifest([&s[0], &s[1], &s[2]], g, "mcg", g.workspace().unwrap()).is_ok());
        assert!(g.workspace().unwrap().partial < wide.workspace().unwrap().partial);
        s[0].capacity_rows = 64;
        assert!(validate_manifest([&s[0], &s[1], &s[2]], g, "mcg", g.workspace().unwrap()).is_err());
    }
    #[test]
    fn input_rotations_other_than_128_are_refused_on_selected_programs() {
        let g = geometry();
        let refused = |r: Result<()>| matches!(r, Err(DenseTrellisError::Invalid(m)) if m == ROTATION_REFUSED);
        for index in 0..3 {
            let mut s = specs(g);
            s[index].geometry["rotation"] = json!(128);
            assert!(validate_manifest([&s[0], &s[1], &s[2]], g, "mcg", g.workspace().unwrap()).is_ok(), "{index}");
            for rotation in [json!(2048), json!(256), json!("128"), json!(-1)] {
                s[index].geometry["rotation"] = rotation.clone();
                assert!(refused(validate_manifest([&s[0], &s[1], &s[2]], g, "mcg", g.workspace().unwrap())),
                    "{index} {rotation}");
            }
        }
        // A wide fused K8 program has the 128 program's ABI; its geometry alone tells them apart.
        let g8 = DenseTrellisGeometry { input: 4096, output: 512, bits: 8, side: 1, rows: 64,
            input_dtype: TrellisDType::Bf16, output_dtype: TrellisDType::Bf16 };
        let cap = TRELLIS_PARTIAL_ROWS;
        let mut fused = ProgramSpec {
            name: "dense_trellis_k6_trellis_fixture_fitq_plain8_k8_fused".into(),
            pointers: FUSED_EGRESS.iter().map(|s| s.to_string()).collect(), scalar_kinds: b"ii".to_vec(),
            scratch: HashMap::from([("scratch".into(), fused_scratch_bytes(cap, 4096, 512).unwrap() as u64)]),
            capacity_rows: cap as u32,
            geometry: json!({"abi_version": 1, "fused_transform": true, "input_features": 4096, "output_features": 512,
                "bits": 8, "codebook": "fitq_plain8", "sharded_side": 1, "max_rows": cap, "split_k_blocks": 8,
                "splits": 4, "input_dtype": "bf16", "output_dtype": "bf16", "ctas_per_sm": 4, "exact_row_cap": cap,
                "decode_route_thresholds": []}),
        };
        assert_eq!(validate_fused_manifest(&fused, g8, "fitq_plain8").unwrap(), cap);
        for (key, value) in [("rotation", json!(4096)), ("rotation", json!(null)), ("prerotated_input", json!(true))] {
            let mut wide = fused.clone();
            wide.geometry[key] = value.clone();
            assert!(matches!(validate_fused_manifest(&wide, g8, "fitq_plain8"),
                Err(DenseTrellisError::Invalid(m)) if m == ROTATION_REFUSED), "{key} {value}");
        }
        fused.geometry["rotation"] = json!(128);
        assert_eq!(validate_fused_manifest(&fused, g8, "fitq_plain8").unwrap(), cap);
    }
    #[test]
    fn wide_only_row_policies_are_refused_not_matched() {
        let row = |rotation: Option<serde_json::Value>, native_input: &str| {
            let mut p = json!({"shape": "glmf_kda_o", "input_features": 4096, "output_features": 4096,
                "sharded_side": 1, "bits": 8, "codebook": "fitq_plain8",
                "native_program": "trellis_glmf_kda_o_fitq_plain8_k8", "native_input": native_input,
                "output_program": "trellis_output_n4096_bf16",
                "fused_program": "trellis_glmf_kda_o_fitq_plain8_k8_fused"});
            if let Some(rotation) = rotation { p["rotation"] = rotation; }
            p
        };
        let select = |rows: Vec<serde_json::Value>| DenseTrellisPolicy::from_geometry_metadata(
            &json!({"abi_version": 1, "row_policies": rows}), 4096, 4096, 1, 8, "fitq_plain8");
        // Omitted means 128, as does an explicit 128.
        assert!(select(vec![row(None, "trellis_input_k4096_bf16")]).is_ok());
        assert!(select(vec![row(Some(json!(128)), "trellis_input_k4096_bf16")]).is_ok());
        // An otherwise valid policy of a wide input is refused when a 128 request selects it.
        for rotation in [json!(4096), json!(2048), json!(512), json!("4096"), json!(null)] {
            let lone = select(vec![row(Some(rotation.clone()), "trellis_input_k4096_r4096_bf16")]);
            assert!(matches!(lone, Err(DenseTrellisError::Invalid(m)) if m == ROTATION_REFUSED), "{rotation}");
            assert!(matches!(DenseTrellisPolicy::parse(&row(Some(rotation.clone()), "in")),
                Err(DenseTrellisError::Invalid(m)) if m == ROTATION_REFUSED), "{rotation}");
        }
        // Beside its 128 twin a wide policy is never silently skipped.
        assert!(select(vec![row(None, "trellis_input_k4096_bf16"),
            row(Some(json!(4096)), "trellis_input_k4096_r4096_bf16")]).is_err());
    }
    #[test]
    fn stale_packages_and_bad_geometry_fail_before_launch() {
        let g = geometry();
        for key in ["abi_version", "bits", "rotation_count", "splits", "sharded_side"] {
            let mut s = specs(g);
            s[1].geometry[key] = json!(999);
            assert!(validate_manifest([&s[0], &s[1], &s[2]], g, "mcg", g.workspace().unwrap()).is_err(), "{key}");
        }
        let mut wide_input = specs(g);
        wide_input[0].geometry["output_dtype"] = json!("bf16");
        assert!(validate_manifest([&wide_input[0], &wide_input[1], &wide_input[2]], g, "mcg", g.workspace().unwrap()).is_err());
        let mut bad = g;
        bad.output = 576;
        assert!(bad.workspace().is_err());
        bad.output = 640;
        assert!(bad.workspace().is_ok());
        bad.input = usize::MAX;
        assert!(bad.workspace().is_err());
    }
    #[test]
    fn fitq_programs_require_their_row_scales_after_the_tiles() {
        for (codebook, bits) in [("fitq_fq0p5", 20050), ("fitq_fq0p75", 20075), ("fitq_fq1", 20100),
            ("fitq_fq1p25", 20125), ("fitq_fq1p5", 20150), ("fitq_fq1p75", 20175),
            ("fitq_fq2", 2020), ("fitq_q3k2p5", 10325), ("fitq_fq3", 2030),
            ("fitq_q2k3p5", 10235), ("fitq_t4", 4), ("fitq_q3k4p5", 10345), ("fitq_q3k5", 1035),
            ("fitq_q3k5p5", 10355), ("fitq_q4k6", 6), ("fitq_plain8", 8)] {
            let g = DenseTrellisGeometry { bits, ..geometry() };
            assert_eq!(fitq_row_scale_bytes(codebook, g), 4 * g.output);
            let native = serde_json::json!({"fitq_abi":1});
            assert!(check_fitq_abi(&native, &serde_json::json!({})).is_err());
            assert!(require_fitq_abi(&serde_json::json!({"fitq_abi":null})).is_err());
            let mut s = specs(g);
            s[1].geometry["codebook"] = json!(codebook);
            // FITQ policy bound to natural-order native_input (missing k_order) must fail closed.
            assert!(validate_manifest([&s[0], &s[1], &s[2]], g, codebook, g.workspace().unwrap()).is_err());
            s[0].geometry["k_order"] = json!("fitq2");
            validate_manifest([&s[0], &s[1], &s[2]], g, codebook, g.workspace().unwrap()).unwrap();
            if bits > 8 {
                s[1].geometry["codebook"] = json!("mcg");
                assert!(validate_manifest([&s[0], &s[1], &s[2]], g, "mcg", g.workspace().unwrap()).is_err());
            }
            // A FITQ code at another width is no codebook at all.
            let other = DenseTrellisGeometry { bits: if bits == 6 { 8 } else { 6 }, ..g };
            assert_eq!(fitq_row_scale_bytes(codebook, other), 0);
            let mut s = specs(other);
            s[0].geometry["k_order"] = json!("fitq2");
            s[1].geometry["codebook"] = json!(codebook);
            assert!(validate_manifest([&s[0], &s[1], &s[2]], other, codebook, other.workspace().unwrap()).is_err());
        }
        for codebook in ["mcg", "mul1", "e4m3", "f16"] {
            for bits in [4, 6, 8] {
                assert_eq!(fitq_row_scale_bytes(codebook, DenseTrellisGeometry { bits, ..geometry() }), 0);
            }
        }
    }

    #[test]
    fn input_k_order_enforces_fitq2_for_fitq_and_natural_for_non_fitq() {
        for (codebook, bits) in [("fitq_fq0p5", 20050), ("fitq_fq0p75", 20075), ("fitq_fq1", 20100),
            ("fitq_fq1p25", 20125), ("fitq_fq1p5", 20150), ("fitq_fq1p75", 20175),
            ("fitq_fq2", 2020), ("fitq_q3k2p5", 10325), ("fitq_fq3", 2030),
            ("fitq_q2k3p5", 10235), ("fitq_t4", 4), ("fitq_q3k4p5", 10345), ("fitq_q3k5", 1035),
            ("fitq_q3k5p5", 10355), ("fitq_q4k6", 6), ("fitq_plain8", 8)] {
            let g = DenseTrellisGeometry { bits, ..geometry() };
            let mut s = specs(g);
            s[1].geometry["codebook"] = json!(codebook);
            // Missing, natural, or bogus k_order is refused for FITQ.
            assert!(validate_manifest([&s[0], &s[1], &s[2]], g, codebook, g.workspace().unwrap()).is_err(), "{codebook} missing");
            for bad in [json!("natural"), json!("other"), json!(null), json!(1)] {
                s[0].geometry["k_order"] = bad.clone();
                assert!(validate_manifest([&s[0], &s[1], &s[2]], g, codebook, g.workspace().unwrap()).is_err(), "{codebook} {bad}");
            }
            // Explicit k_order == "fitq2" is accepted, and a _live twin must match it.
            s[0].geometry["k_order"] = json!("fitq2");
            validate_manifest([&s[0], &s[1], &s[2]], g, codebook, g.workspace().unwrap()).unwrap();
            let mut live = live_specs(&s, 64);
            validate_unfused_live([&s[0], &s[1], &s[2]], [&live[0], &live[1], &live[2]]).unwrap();
            live[0].geometry.as_object_mut().unwrap().remove("k_order");
            assert!(validate_unfused_live([&s[0], &s[1], &s[2]], [&live[0], &live[1], &live[2]]).is_err(),
                "{codebook} live missing k_order");
        }
        // Non-FITQ codebooks accept absent or "natural", and refuse "fitq2" or bogus values.
        for codebook in ["mcg", "mul1", "e4m3", "f16"] {
            let g = geometry();
            let mut s = specs(g);
            s[1].geometry["codebook"] = json!(codebook);
            validate_manifest([&s[0], &s[1], &s[2]], g, codebook, g.workspace().unwrap()).unwrap();
            s[0].geometry["k_order"] = json!("natural");
            validate_manifest([&s[0], &s[1], &s[2]], g, codebook, g.workspace().unwrap()).unwrap();
            for bad in [json!("fitq2"), json!("other"), json!(null), json!(1)] {
                s[0].geometry["k_order"] = bad.clone();
                assert!(validate_manifest([&s[0], &s[1], &s[2]], g, codebook, g.workspace().unwrap()).is_err(), "{codebook} {bad}");
            }
        }
        // package_live_route also refuses a FITQ policy bound to natural-order native_input (even if exact & live match each other).
        let (k, n) = (4096usize, 1024usize);
        let mk_entry = |name: &str, cap: usize, pointers: &[&str], scalars: usize, scratch: serde_json::Value, mut geom: serde_json::Value| {
            let live = name.ends_with("_live");
            if live { geom["live_rows"] = json!(true); }
            json!({"name": format!("dense_trellis_k6_{name}"), "capacity_rows": cap, "scratch_bytes_at_capacity": scratch,
                "geometry": geom, "scalars": vec![json!({"type": "int32"}); scalars],
                "pointers": pointers.iter().copied().chain(live.then_some("live_rows_ptr")).map(|p| json!({"name": p})).collect::<Vec<_>>()})
        };
        let manifest_with = |in_geom: serde_json::Value| {
            let core_geom = |cap: usize| json!({"abi_version": 1, "input_features": k, "output_features": n, "bits": 6,
                "codebook": "fitq_q4k6", "sharded_side": 1, "rotation_count": 1, "max_rows": cap, "split_k_blocks": 8,
                "splits": k.div_ceil(1024), "input_dtype": "bf16", "ctas_per_sm": 4});
            let out_geom = json!({"features": n, "output_dtype": "bf16", "max_rows": 4096});
            json!({
                "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [{
                    "shape": "glmf_fitq", "input_features": k, "output_features": n, "sharded_side": 1, "bits": 6,
                    "codebook": "fitq_q4k6", "native_input": "in_fitq2", "native_program": "core_fitq", "output_program": "out"
                }]}},
                "programs": [
                    mk_entry("in_fitq2", 4096, INPUT, 2, json!({}), in_geom.clone()),
                    mk_entry("in_fitq2_live", 4096, INPUT, 2, json!({}), in_geom),
                    mk_entry("core_fitq", 4096, CORE, 3, json!({"partial": 4096 * k.div_ceil(1024) * n * 4}), core_geom(4096)),
                    mk_entry("core_fitq_live", 64, CORE, 3, json!({"partial": 64 * k.div_ceil(1024) * n * 4}), core_geom(64)),
                    mk_entry("out", 4096, OUTPUT, 2, json!({}), out_geom.clone()),
                    mk_entry("out_live", 4096, OUTPUT, 2, json!({}), out_geom),
                ]
            })
        };
        let bad_live = package_live_route(
            &manifest_with(json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096})),
            k, n, 1, 6, "fitq_q4k6", TrellisDType::Bf16, None, TrellisRoute::Local, &[1, 64],
        ).unwrap();
        assert!(bad_live.missing.iter().any(|m| m.contains("in_fitq2_live") && m.contains("k_order")), "{bad_live:?}");
        let ok_live = package_live_route(
            &manifest_with(json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096, "k_order": "fitq2"})),
            k, n, 1, 6, "fitq_q4k6", TrellisDType::Bf16, None, TrellisRoute::Local, &[1, 64],
        ).unwrap();
        assert!(ok_live.missing.is_empty(), "{ok_live:?}");
    }

    #[test]
    fn rotated_dtype_is_validated_between_input_and_core() {
        let g = geometry();
        for dtype in ["f16", "bf16"] {
            let mut s = specs(g);
            s[0].geometry["output_dtype"] = json!(dtype);
            s[1].geometry["input_dtype"] = json!(dtype);
            validate_manifest([&s[0], &s[1], &s[2]], g, "mcg", g.workspace().unwrap()).unwrap();
            s[1].geometry["input_dtype"] = json!(if dtype == "f16" { "bf16" } else { "f16" });
            assert!(validate_manifest([&s[0], &s[1], &s[2]], g, "mcg", g.workspace().unwrap()).is_err());
            for invalid in [json!("f32"), json!(null), json!(17)] {
                s[0].geometry["output_dtype"] = invalid.clone();
                s[1].geometry["input_dtype"] = invalid;
                assert!(validate_manifest([&s[0], &s[1], &s[2]], g, "mcg", g.workspace().unwrap()).is_err());
            }
        }
    }
    #[test]
    fn rejects_aliases_short_buffers_and_wrong_devices() {
        let b = |at, bytes, device_id| Buffer { ptr: at as *mut c_void, bytes, device_id, flags: 0 };
        let a = b(0x1000, 128, 0);
        let c = b(0x1080, 128, 0);
        buffers("test", &[("a",a,128),("c",c,128)]).unwrap();
        disjoint(&[a,c]).unwrap();
        assert!(disjoint(&[a,b(0x1040,128,0)]).is_err());
        assert!(buffers("test", &[("a",a,129)]).is_err());
        assert!(buffers("test", &[("a",a,128),("peer",b(0x1080,128,1),128)]).is_err());
        assert!(buffers("test", &[("overflow",b(usize::MAX - 15, 32, 0),16)]).is_err());
        assert!(buffers("test", &[("flags",Buffer { flags: 1, ..a },128)]).is_err());
        for (bad, required, reason) in [
            (Buffer { ptr: std::ptr::null_mut(), ..a }, 128, "null pointer"),
            (a, 129, "short extent"), (Buffer { device_id: 1, ..c }, 128, "device mismatch"),
            (Buffer { ptr: 0x1081usize as *mut c_void, ..c }, 128, "misaligned pointer"),
            (Buffer { flags: 1, ..c }, 128, "unsupported flags"),
            (b(usize::MAX - 15, 32, 0), 16, "address overflow"),
        ] {
            let error = buffers("fixture", &[("input", a, 128), ("output", bad, required)]).unwrap_err();
            assert!(matches!(&error, DenseTrellisError::Buffer { stage: "fixture", operand: "output", reason: found,
                actual, required: need, device, expected_device: 0, flags, .. }
                if *found == reason && *actual == bad.bytes && *need == required && *device == bad.device_id && *flags == bad.flags));
            let text = error.to_string();
            for field in ["fixture", "output", reason, "ptr=", "bytes=", "required=", "device=", "expected_device=", "alignment=16"] {
                assert!(text.contains(field), "{text}");
            }
        }
    }

    #[test]
    fn validate_step_header_checks_every_operand_device_id_explicitly() {
        let b = |at, bytes, device_id| Buffer { ptr: at as *mut c_void, bytes, device_id, flags: 0 };
        let hdr = crate::DecodeStepHeaderDeviceRef::from_buffer(b(0x1000, 16, 0)).unwrap();
        let op0 = b(0x2000, 128, 0);
        let op1 = b(0x3000, 128, 0);
        validate_step_header("test", hdr, 0, &[op0, op1]).unwrap();

        // Any operand with a mismatched device_id must fail closed even when header matches expected_device.
        let bad_op = b(0x3000, 128, 1);
        let err = validate_step_header("test", hdr, 0, &[op0, bad_op]).unwrap_err();
        assert!(
            matches!(
                err,
                DenseTrellisError::Buffer {
                    stage: "test",
                    operand: "operand",
                    reason: "device mismatch",
                    device: 1,
                    expected_device: 0,
                    ..
                }
            ),
            "unexpected error for mismatched operand device_id: {err}"
        );

        let neg_op = b(0x3000, 128, -1);
        assert!(matches!(
            validate_step_header("test", hdr, 0, &[op0, neg_op]),
            Err(DenseTrellisError::Buffer {
                stage: "test",
                operand: "operand",
                reason: "device mismatch",
                device: -1,
                expected_device: 0,
                ..
            })
        ));
    }
}

/// Whether a row policy or program geometry rotates its input in 128-wide blocks: no `rotation` key (the default)
/// or `rotation: 128`. CuteAFD runs 128-wide input rotations only; any other width, or a malformed one, is refused
/// (a wider input program has the same pointer and scalar ABI but computes another rotation).
fn rotates_in_128(geometry: &serde_json::Value) -> bool {
    geometry.get("rotation").is_none_or(|value| value.as_u64() == Some(128))
}
const ROTATION_REFUSED: &str = "input rotation other than 128 (CuteAFD runs 128-wide input rotations only; technical limit)";

/// Validated package policy, not a model-name-based routing heuristic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseTrellisPolicy {
    pub shape: String, pub input: usize, pub output: usize, pub side: usize,
    /// Trellis width; the K6 tables predate the key and omit it.
    pub bits: usize,
    pub codebook: String, pub native: String, pub native_input: String, pub output_program: String,
    pub fused_program: Option<String>,
    pub fused_f32_program: Option<String>,
    /// The FITQ fused H128 + A8 (INT8 IMMA) prefill program, bound only on request
    /// ([`DenseTrellisDispatch::bind_a8`]).
    pub a8_program: Option<String>,
    /// The FITQ INT8 decode core and the input step whose scratch it reads, bound only on request
    /// ([`DenseTrellisDispatch::bind_a8_decode`] / [`DenseTrellisDispatch::bind_a8_decode_core`]).
    /// Matrices of one input width name the same input step.
    pub a8_decode: Option<A8DecodeNames>,
}

/// The two programs of an INT8 decode launch ([`DenseTrellisPolicy::a8_decode`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct A8DecodeNames { pub input: String, pub core: String }

impl DenseTrellisPolicy {
    pub fn parse(value: &serde_json::Value) -> Result<Self> {
        let integer = |key: &str| value[key].as_u64().and_then(|v| usize::try_from(v).ok())
            .ok_or(DenseTrellisError::Invalid("row-policy integer"));
        let text = |key: &str| value[key].as_str().filter(|v| !v.is_empty()).map(str::to_owned)
            .ok_or(DenseTrellisError::Invalid("row-policy string"));
        let opt_text = |key: &str| match value.get(key) {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(v) => v.as_str().filter(|s| !s.is_empty()).map(|s| Some(s.to_owned()))
                .ok_or(DenseTrellisError::Invalid("row-policy string")),
        };
        let policy=Self { shape:text("shape")?, input:integer("input_features")?, output:integer("output_features")?,
            side:integer("sharded_side")?,
            bits:if value.get("bits").is_none() { 6 } else { integer("bits")? }, codebook:text("codebook")?, native:text("native_program")?,
            native_input:text("native_input")?, output_program:text("output_program")?,
            fused_program: opt_text("fused_program")?,
            fused_f32_program: opt_text("fused_f32_program")?,
            a8_program: opt_text("a8_program")?,
            a8_decode: match (opt_text("a8_decode_input")?, opt_text("a8_decode_program")?) {
                (Some(input), Some(core)) => Some(A8DecodeNames { input, core }),
                (None, None) => None,
                _ => return Err(DenseTrellisError::Invalid("FITQ INT8 decode needs its input step and its core")),
            } };
        if !rotates_in_128(value) { return Err(DenseTrellisError::Invalid(ROTATION_REFUSED)); }
        policy.validate()?;
        Ok(policy)
    }
    fn validate(&self) -> Result<()> {
        if self.input==0 || self.input%128!=0 || self.output==0 || self.output%128!=0 || !matches!(self.side,1|2)
            || !(fitq_codebook(&self.codebook, self.bits) || (matches!(self.codebook.as_str(), "mcg" | "mul1")
                && matches!(self.bits, 3 | 4 | 5 | 6 | 8)))
            || [&self.shape,&self.native,&self.native_input,&self.output_program].iter().any(|name|name.is_empty())
            || self.fused_program.as_deref().is_some_and(|n| n.is_empty() || self.bits != 8)
            || self.fused_f32_program.as_deref().is_some_and(|n| n.is_empty() || self.bits != 8 || self.side != 1)
            // The INT8 programs decode FITQ payloads only.
            || self.a8_program.iter().chain(self.a8_decode.iter().flat_map(|a| [&a.input, &a.core]))
                .any(|n| n.is_empty() || !fitq_codebook(&self.codebook, self.bits)) {
            return Err(DenseTrellisError::Invalid("row-policy geometry/route/scratch"));
        }
        Ok(())
    }
    /// Every full `dense_trellis_k6_*` program name referenced by this row policy
    /// (excluding grouped siblings, which live under [`GroupedPolicy`]).
    pub fn program_names(&self) -> Vec<String> {
        // Destructure exhaustively so adding a new program field to DenseTrellisPolicy
        // requires accounting for it here at compile time.
        let Self {
            shape: _,
            input: _,
            output: _,
            side: _,
            bits: _,
            codebook: _,
            native,
            native_input,
            output_program,
            fused_program,
            fused_f32_program,
            a8_program,
            a8_decode,
        } = self;
        let mut names = vec![
            format!("dense_trellis_k6_{native_input}"),
            format!("dense_trellis_k6_{native}"),
            format!("dense_trellis_k6_{output_program}"),
        ];
        for stem in [fused_program, fused_f32_program, a8_program].into_iter().flatten() {
            names.push(format!("dense_trellis_k6_{stem}"));
        }
        if let Some(a8) = a8_decode {
            names.push(format!("dense_trellis_k6_{}", a8.input));
            names.push(format!("dense_trellis_k6_{}", a8.core));
        }
        names
    }
    /// Fused K8 decode program matching this policy's sharded side and requested output dtype.
    pub fn fused_program_for(&self, output_dtype: TrellisDType) -> Option<&str> {
        if self.bits != 8 { return None; }
        if self.side == 2 { return self.fused_program.as_deref(); }
        if output_dtype == TrellisDType::F32 {
            if let Some(name) = self.fused_f32_program.as_deref() {
                return Some(name);
            }
        }
        self.fused_program.as_deref()
    }
    pub fn from_package(programs: &Programs<'_>, shape: &str, codebook: &str) -> Result<Self> {
        Self::from_metadata(programs.family_metadata("dense_trellis_k6")?,shape,codebook)
    }
    fn from_metadata(family:&serde_json::Value,shape:&str,codebook:&str)->Result<Self> {
        Self::select_metadata(family, |p| p["shape"].as_str()==Some(shape) && p["codebook"].as_str()==Some(codebook))
    }
    /// Projection labels do not affect arithmetic. In particular, MLA TP2 g/o
    /// share the KDA TP2 geometries; select exactly one policy, never the first.
    pub fn from_package_geometry(programs:&Programs<'_>,input:usize,output:usize,side:usize,codebook:&str)->Result<Self> {
        Self::from_package_geometry_bits(programs,input,output,side,6,codebook)
    }
    pub fn from_package_geometry_bits(programs:&Programs<'_>,input:usize,output:usize,side:usize,bits:usize,
        codebook:&str)->Result<Self> {
        Self::from_geometry_metadata(programs.family_metadata("dense_trellis_k6")?,input,output,side,bits,codebook)
    }
    pub fn from_geometry_metadata(family:&serde_json::Value,input:usize,output:usize,side:usize,bits:usize,
        codebook:&str)->Result<Self> {
        Self::select_metadata(family, |p| p["input_features"].as_u64()==Some(input as u64)
            && p["output_features"].as_u64()==Some(output as u64)
            && p["sharded_side"].as_u64()==Some(side as u64) && p["codebook"].as_str()==Some(codebook)
            && p.get("bits").map_or(Some(6), serde_json::Value::as_u64)==Some(bits as u64))
            .map_err(|error| match error {
                DenseTrellisError::Invalid("missing row policy") => DenseTrellisError::MissingGeometry {
                    input, output, side, codebook: codebook.to_owned(), bits,
                },
                other => other,
            })
    }
    pub fn from_static_package_geometry_bits(programs: &Programs<'_>, input: usize,
        output: usize, side: usize, bits: usize, codebook: &str) -> Result<Self> {
        Self::from_static_metadata(programs.family_metadata("dense_trellis_k6")?,
            input, output, side, bits, codebook)
    }
    pub fn from_static_metadata(family: &serde_json::Value, input: usize, output: usize,
        side: usize, bits: usize, codebook: &str) -> Result<Self> {
        if family["abi_version"].as_u64() != Some(1) {
            return Err(DenseTrellisError::Invalid("static row-policy ABI"));
        }
        let entries = family["static_row_policies"].as_array()
            .ok_or(DenseTrellisError::Invalid("static row-policy list"))?;
        let mut matches = entries.iter().filter(|p| p["input_features"].as_u64()==Some(input as u64)
            && p["output_features"].as_u64()==Some(output as u64)
            && p["sharded_side"].as_u64()==Some(side as u64)
            && p["bits"].as_u64()==Some(bits as u64) && p["codebook"].as_str()==Some(codebook));
        let mut policy = Self::parse(matches.next().ok_or(DenseTrellisError::MissingGeometry {
            input, output, side, bits, codebook: codebook.to_owned(),
        })?)?;
        if matches.next().is_some() || policy.fused_program.is_some() || policy.fused_f32_program.is_some()
            || policy.a8_program.is_some() || policy.a8_decode.is_some() {
            return Err(DenseTrellisError::Invalid("duplicate or fused static policy"));
        }
        for name in [&mut policy.native, &mut policy.native_input, &mut policy.output_program] {
            *name = format!("dense_trellis_k6_{name}");
        }
        Ok(policy)
    }
    fn select_metadata(family:&serde_json::Value,select:impl Fn(&serde_json::Value)->bool)->Result<Self> {
        if family["abi_version"].as_u64()!=Some(1) { return Err(DenseTrellisError::Invalid("row-policy ABI")); }
        let entries=family["row_policies"].as_array().ok_or(DenseTrellisError::Invalid("row-policy list"))?;
        let mut matches=entries.iter().filter(|p|select(p));
        let selected=matches.next().ok_or(DenseTrellisError::Invalid("missing row policy"))?;
        if matches.next().is_some() { return Err(DenseTrellisError::Invalid("duplicate row policy")); }
        let mut policy=Self::parse(selected)?;
        for name in [&mut policy.native,&mut policy.native_input,&mut policy.output_program] {
            *name=format!("dense_trellis_k6_{name}");
        }
        for name in [&mut policy.fused_program,&mut policy.fused_f32_program].into_iter().flatten() {
            *name=format!("dense_trellis_k6_{name}");
        }
        for name in policy.a8_program.iter_mut().chain(policy.a8_decode.iter_mut().flat_map(|a| [&mut a.input, &mut a.core])) {
            *name = format!("dense_trellis_k6_{name}");
        }
        Ok(policy)
    }
    pub fn validate_rows(&self, rows: usize) -> Result<()> {
        if !(1..=4096).contains(&rows) { return Err(DenseTrellisError::Invalid("row-policy live rows")); }
        Ok(())
    }
}

/// Programs are resolved before capture. Scratch is caller-owned and reusable
/// only on the serialized lane; the native core writes F32 before one egress.
pub struct DenseTrellisDispatch<'a> {
    native: DenseTrellis<'a>, policy: DenseTrellisPolicy,
    a8: Option<A8Route<'a>>,
    /// The INT8 decode programs in place of the exact ones in every [`DispatchStep::Decode`] launch.
    a8_decode: Option<A8Decode<'a>>,
}
/// How a launch comes by its rotated rows ([`DenseTrellisDispatch::local_from`]).
#[derive(Debug, Clone, Copy)]
pub enum InputStep {
    /// It rotates its own input rows.
    Rotate,
    /// The launch before it on this scratch rotated the same rows with the same signs and input program
    /// ([`DenseTrellisDispatch::input_program`]).
    Reuse,
}
/// Whether a dense-trellis launch is executing a decode/verify step or a prefill step.
///
/// `Decode` permits the row-invariant fused decode route within its compiled row ceiling;
/// `Prefill` keeps prefill tails (`<=128` rows) on the prefill/unfused chain so they never
/// collide with fused decode (`#912`, Review `#3279 [I-9]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchStep {
    Decode,
    Prefill,
}
#[derive(Debug, Clone, Copy)]
pub struct DenseTrellisBuffers {
    pub input: Buffer, pub payload: Buffer, pub suh: Buffer, pub svh: Buffer,
    pub rotated: Buffer, pub pointer_table: Buffer, pub scales: Buffer, pub partial: Buffer,
    pub fused: Buffer, pub accumulator: Buffer,
    /// FITQ INT8 scratch of the slot's own phase (slots that admitted it; empty elsewhere).
    pub a8: Buffer,
    /// FITQ A8 decode scratch (slots that admitted `EXL3_DECODE=int8`; shares `"route arena"`
    /// with `partial` on the serialized lane, empty elsewhere).
    pub a8_decode: Buffer,
}

/// The bound FITQ INT8 prefill program of one projection and its capacity scratch
/// (region offsets follow the compiled row capacity).
struct A8Route<'a> { program: Program<'a>, max_rows: usize, scratch: usize }
/// Bound `*_live` twins of a projection's `#1111` INT8 decode pair (`#1147`).
struct A8DecodeLive<'a> {
    input: Program<'a>,
    core: Program<'a>,
}
/// A projection's bound INT8 decode: the input step, the core, what the pair needs,
/// and optional `*_live` twins bound during bucketed decode-graph admission.
struct A8Decode<'a> {
    input: Program<'a>,
    core: Program<'a>,
    pair: A8DecodePair,
    live: Option<A8DecodeLive<'a>>,
}

/// Validate the A8 prefill record of a projection; returns its compiled row capacity. BF16 in, F32 out
/// (the exact core's accumulator), whole-capacity scratch.
fn validate_a8_manifest(spec: &ProgramSpec, policy: &DenseTrellisPolicy) -> Result<usize> {
    let geom = &spec.geometry;
    let rows = spec.capacity_rows as usize;
    if !rotates_in_128(geom) { return Err(DenseTrellisError::Invalid(ROTATION_REFUSED)); }
    if !(1..=4096).contains(&rows)
        || !fitq_codebook(&policy.codebook, policy.bits)
        || spec.scalar_kinds.as_slice() != b"ii"
        || spec.pointers.iter().map(String::as_str).ne(A8_FUSED.iter().copied())
        || geom["activation_precision"].as_str() != Some("int8_k128")
        || geom["fused_h128_ingress"].as_bool() != Some(true)
        || geom["input_dtype"].as_str() != Some("bf16")
        || geom["codebook"].as_str() != Some(policy.codebook.as_str())
        || geom["max_rows"].as_u64() != Some(rows as u64)
        || geom["exact_row_cap"].as_u64() != Some(rows as u64)
        || [("abi_version", 1), ("input_features", policy.input), ("output_features", policy.output),
            ("bits", policy.bits), ("sharded_side", policy.side), ("rotation_count", 1)]
            .iter().any(|&(key, value)| geom[key].as_u64() != Some(value as u64))
        || spec.scratch.len() != 1
        || spec.scratch.get("scratch").copied() != Some(fitq_a8_scratch_bytes(rows, policy.input)? as u64) {
        return Err(DenseTrellisError::Invalid("FITQ A8 manifest geometry/pointers/scratch"));
    }
    Ok(rows)
}

/// What an INT8 decode pair's records say ([`validate_a8_decode_manifests`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct A8DecodePair {
    max_rows: usize,
    /// The input step's scratch, which covers the core's.
    scratch: usize,
    /// The core's cross-CTA route uses arrival counters, which its input step resets for one launch: this core
    /// always follows an input step of its own.
    counter_owner: bool,
}

/// Validate the INT8 decode records of a projection: BF16 rows and signs into the scratch, the scratch into the exact
/// core's F32 accumulator. The core reads the scratch at offsets that follow the input width and the row capacity, so
/// both records must agree on them.
fn validate_a8_decode_manifests(input: &ProgramSpec, core: &ProgramSpec, policy: &DenseTrellisPolicy) -> Result<A8DecodePair> {
    const BAD: DenseTrellisError = DenseTrellisError::Invalid("FITQ INT8 decode manifest geometry/pointers/scratch");
    let rows = core.capacity_rows as usize;
    let number = |spec: &ProgramSpec, key: &str| spec.geometry[key].as_u64();
    let common = |spec: &ProgramSpec, pointers: &[&str], output: usize, scratch: usize| -> Result<bool> {
        let geom = &spec.geometry;
        if !rotates_in_128(geom) { return Err(DenseTrellisError::Invalid(ROTATION_REFUSED)); }
        Ok(spec.capacity_rows as usize == rows
            && spec.scalar_kinds.as_slice() == b"ii"
            && spec.pointers.iter().map(String::as_str).eq(pointers.iter().copied())
            && geom["activation_precision"].as_str() == Some("int8_k128")
            && geom["codebook"].as_str() == Some(policy.codebook.as_str())
            && [("input_features", policy.input), ("output_features", output), ("max_rows", rows), ("exact_row_cap", rows)]
                .iter().all(|&(key, value)| number(spec, key) == Some(value as u64))
            && spec.scratch.len() == 1 && spec.scratch.get("scratch").copied() == Some(scratch as u64))
    };
    let counter_owner = core.geometry["counter_owner"].as_bool().ok_or(BAD)?;
    // The input step resets the counters of the matrix it is compiled for: that core, and no other, may use them.
    let owner = number(input, "output_features").and_then(|n| usize::try_from(n).ok()).ok_or(BAD)?;
    if !(1..=FITQ_A8_DECODE_MAX_ROWS).contains(&rows)
        || !fitq_codebook(&policy.codebook, policy.bits)
        || core.geometry["prequant_input"].as_bool() != Some(true)
        || core.geometry["input_dtype"].as_str() != Some("bf16")
        || [("abi_version", 1), ("bits", policy.bits), ("sharded_side", policy.side), ("rotation_count", 1)]
            .iter().any(|&(key, value)| number(core, key) != Some(value as u64))
        || counter_owner != (owner == policy.output) {
        return Err(BAD);
    }
    // The input step's scratch holds the core's: the whole of the owner's, the activations of any other.
    let scratch = fitq_a8_decode_scratch_bytes(rows, policy.input, owner)?;
    let core_scratch = fitq_a8_decode_core_scratch_bytes(rows, policy.input, policy.output, counter_owner)?;
    if !common(core, A8_DECODE_CORE, policy.output, core_scratch)? || !common(input, A8_DECODE_INPUT, owner, scratch)? {
        return Err(BAD);
    }
    Ok(A8DecodePair { max_rows: rows, scratch, counter_owner })
}
/// The A8 prefill bundle of one FITQ projection for offline admission: kept apart from the
/// exact chain's program names (whose length marks the fused decode route).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct A8Bundle {
    /// The programs of one launch, in order.
    pub programs: Vec<String>,
    pub capacity_rows: usize, pub scratch: usize,
}

/// Every full `dense_trellis_k6_*` non-`_live` program name declared in
/// `families.dense_trellis_k6` metadata (`row_policies`, `static_row_policies`,
/// `a8_decode_stacks` plus the `shared_gate_up` joined activation, `v41_programs`,
/// and `mul1_programs`). Standalone alternate-dtype egress without a matching row
/// policy is classified separately from per-program geometry (`shared_trellis_egress_role`).
/// Fails closed on missing or malformed policy/stack metadata.
pub fn declared_manifest_programs(
    core: &serde_json::Value,
) -> anyhow::Result<std::collections::BTreeSet<String>> {
    use anyhow::{ensure, Context};
    let mut names = std::collections::BTreeSet::new();
    let policies = core["row_policies"]
        .as_array()
        .context("dense_trellis_k6 row_policies missing")?;
    for value in policies {
        let policy = DenseTrellisPolicy::parse(value)?;
        names.extend(policy.program_names());
        if let Some(grouped) = GroupedPolicy::parse(value)? {
            names.extend([grouped.native_input, grouped.native, grouped.output_program]);
        }
    }
    if let Some(static_policies) = core.get("static_row_policies") {
        let static_policies = static_policies
            .as_array()
            .context("dense_trellis_k6 static_row_policies must be an array")?;
        for value in static_policies {
            let policy = DenseTrellisPolicy::parse(value)?;
            ensure!(
                policy.fused_program.is_none()
                    && policy.fused_f32_program.is_none()
                    && policy.a8_program.is_none()
                    && policy.a8_decode.is_none()
                    && GroupedPolicy::parse(value)?.is_none(),
                "dense_trellis_k6 static_row_policies cannot declare fused, a8, a8_decode, or grouped programs"
            );
            names.extend(policy.program_names());
        }
    }
    names.extend(a8_stack::declared_programs(core)?);
    names.extend(crate::v41_core::only_v41(core)?);
    names.extend(crate::mul1_dense::only_mul1(core)?);
    Ok(names)
}

/// Offline admission view of a FITQ projection's A8 prefill program, or `None` when its row
/// policy names none (a package exported before the A8 ABI).
pub fn validate_package_a8(manifest: &dyn ProgramManifest, input: usize, output: usize, side: usize,
    bits: usize, codebook: &str, rows: usize) -> Result<Option<A8Bundle>> {
    let policy = DenseTrellisPolicy::from_geometry_metadata(&manifest.document()["families"]["dense_trellis_k6"],
        input, output, side, bits, codebook)?;
    let Some(program) = &policy.a8_program else { return Ok(None) };
    let entries = manifest.programs().ok_or(DenseTrellisError::Invalid("program inventory"))?;
    let spec = parse_manifest_spec(entries, program)?;
    if fitq_codebook(codebook, bits) { validate_fitq_abi(manifest.document())?; require_fitq_abi(&spec.geometry)?; }
    let capacity_rows = validate_a8_manifest(&spec, &policy)?;
    if rows == 0 || rows > capacity_rows { return Err(DenseTrellisError::Invalid("FITQ A8 row capacity")); }
    Ok(Some(A8Bundle { programs: vec![program.clone()], capacity_rows,
        scratch: fitq_a8_scratch_bytes(capacity_rows, policy.input)? }))
}

/// Offline admission view of a FITQ projection's INT8 decode programs, or `None` when its row policy names none
/// (a package exported without `--fitq-a8-decode`). Single-stripe capacity check (`1..=capacity_rows`).
pub fn validate_package_a8_decode(manifest: &dyn ProgramManifest, input: usize, output: usize, side: usize,
    bits: usize, codebook: &str, rows: usize) -> Result<Option<A8Bundle>> {
    let family = &manifest.document()["families"]["dense_trellis_k6"];
    let policy = DenseTrellisPolicy::from_geometry_metadata(family, input, output, side, bits, codebook)?;
    let Some(names) = &policy.a8_decode else { return Ok(None) };
    let entries = manifest.programs().ok_or(DenseTrellisError::Invalid("program inventory"))?;
    let (input, core) = (parse_manifest_spec(entries, &names.input)?, parse_manifest_spec(entries, &names.core)?);
    require_fitq_abi(family)?;
    require_fitq_abi(&core.geometry)?;
    let pair = validate_a8_decode_manifests(&input, &core, &policy)?;
    if rows == 0 || rows > pair.max_rows { return Err(DenseTrellisError::Invalid("FITQ INT8 decode row capacity")); }
    Ok(Some(A8Bundle { programs: vec![names.input.clone(), names.core.clone()], capacity_rows: pair.max_rows,
        scratch: pair.scratch }))
}

/// Offline admission view of a FITQ projection's `#1111` INT8 decode `*_live` twins (`#1147`):
/// - `Ok(None)` when the row policy has no `a8_decode`, or this projection's core `*_live` twin is
///   absent (pre-`#1147` package, or another family's shared input-step twin such as `K2048`/`K4096`
///   is present without this projection's core twin).
/// - `Err(...)` when this projection's core `*_live` twin is present without its input-step twin,
///   any twin fails `validate_live_twin`, exact `a8_decode` specs are malformed, or `rows` exceeds
///   capacity.
fn validate_package_a8_decode_live_impl(
    manifest: &dyn ProgramManifest,
    input: usize,
    output: usize,
    side: usize,
    bits: usize,
    codebook: &str,
    rows: usize,
    striped: bool,
) -> Result<Option<A8Bundle>> {
    let family = &manifest.document()["families"]["dense_trellis_k6"];
    let policy = DenseTrellisPolicy::from_geometry_metadata(family, input, output, side, bits, codebook)?;
    let Some(names) = &policy.a8_decode else { return Ok(None) };
    let entries = manifest.programs().ok_or(DenseTrellisError::Invalid("program inventory"))?;
    let (input_spec, core_spec) = (parse_manifest_spec(entries, &names.input)?, parse_manifest_spec(entries, &names.core)?);
    require_fitq_abi(family)?;
    require_fitq_abi(&core_spec.geometry)?;
    let pair = validate_a8_decode_manifests(&input_spec, &core_spec, &policy)?;
    let limit = if striped { a8_decode_max_bucket(pair.max_rows) } else { pair.max_rows };
    if rows == 0 || rows > limit {
        return Err(DenseTrellisError::Invalid("FITQ INT8 decode row capacity"));
    }
    let input_live_name = crate::live_program_name(&names.input);
    let core_live_name = crate::live_program_name(&names.core);
    let Some(core_live) = parse_manifest_spec_optional(entries, &core_live_name)? else {
        // A shared input-step *_live twin exported for another family (e.g. K2048/K4096 for
        // qwen4moe) without this projection's core *_live twin means this projection has no live twin.
        return Ok(None);
    };
    let Some(in_live) = parse_manifest_spec_optional(entries, &input_live_name)? else {
        return Err(DenseTrellisError::Invalid("partial FITQ INT8 decode _live manifest"));
    };
    crate::validate_live_twin(&input_spec, &in_live, &[])?;
    crate::validate_live_twin(&core_spec, &core_live, &[])?;
    Ok(Some(A8Bundle {
        programs: vec![in_live.name, core_live.name],
        capacity_rows: pair.max_rows,
        scratch: pair.scratch,
    }))
}

/// Single-stripe (`1..=64`) offline admission view of a FITQ projection's INT8 decode `*_live` twins (`#1147`).
pub fn validate_package_a8_decode_live(manifest: &dyn ProgramManifest, input: usize, output: usize, side: usize,
    bits: usize, codebook: &str, rows: usize) -> Result<Option<A8Bundle>> {
    validate_package_a8_decode_live_impl(manifest, input, output, side, bits, codebook, rows, false)
}

/// Striped (`64 + 64`, up to `128` rows) offline admission view of a FITQ projection's `#1111` INT8 decode
/// `*_live` input-step + prequant-core twins (`#1147`, used by Muse-Glimmer Stage B).
pub fn validate_package_a8_decode_live_striped(manifest: &dyn ProgramManifest, input: usize, output: usize, side: usize,
    bits: usize, codebook: &str, decode_rows: usize) -> Result<Option<A8Bundle>> {
    validate_package_a8_decode_live_impl(manifest, input, output, side, bits, codebook, decode_rows, true)
}

/// Striped (`64 + 64`, up to `128` rows) offline admission view of a FITQ projection's `#1111` INT8 decode
/// input-step + prequant-core programs (used by Muse-Glimmer Stage B).
pub fn validate_package_a8_decode_striped(manifest: &dyn ProgramManifest, input: usize, output: usize, side: usize,
    bits: usize, codebook: &str, decode_rows: usize) -> Result<Option<A8Bundle>> {
    let family = &manifest.document()["families"]["dense_trellis_k6"];
    let policy = DenseTrellisPolicy::from_geometry_metadata(family, input, output, side, bits, codebook)?;
    let Some(names) = &policy.a8_decode else { return Ok(None) };
    let entries = manifest.programs().ok_or(DenseTrellisError::Invalid("program inventory"))?;
    let (input, core) = (parse_manifest_spec(entries, &names.input)?, parse_manifest_spec(entries, &names.core)?);
    require_fitq_abi(family)?;
    require_fitq_abi(&core.geometry)?;
    let pair = validate_a8_decode_manifests(&input, &core, &policy)?;
    if decode_rows == 0 || decode_rows > a8_decode_max_bucket(pair.max_rows) {
        return Err(DenseTrellisError::Invalid("FITQ INT8 decode row capacity"));
    }
    Ok(Some(A8Bundle { programs: vec![names.input.clone(), names.core.clone()], capacity_rows: pair.max_rows,
        scratch: pair.scratch }))
}

impl<'a> DenseTrellisDispatch<'a> {
    pub fn load(programs: &'a Programs<'a>, policy: DenseTrellisPolicy, rows: usize,
        output_dtype: TrellisDType) -> Result<Self> {
        policy.validate()?;
        policy.validate_rows(rows)?;
        let fused_name = policy.fused_program_for(output_dtype);
        let native=DenseTrellis::load_with_fused(programs,[&policy.native_input,&policy.native,&policy.output_program],
            fused_name,
            DenseTrellisGeometry{input:policy.input,output:policy.output,bits:policy.bits,side:policy.side,rows,
                input_dtype:TrellisDType::Bf16,output_dtype},&policy.codebook)?;
        Ok(Self { native, policy, a8: None, a8_decode: None })
    }
    /// Resolve only exact-row base programs without probing, validating, or loading optional
    /// `*_live` twins. Call [`Self::bind_live`] during bucket admission when live graphs activate.
    pub fn load_base_only(programs: &'a Programs<'a>, policy: DenseTrellisPolicy, rows: usize,
        output_dtype: TrellisDType) -> Result<Self> {
        policy.validate()?;
        policy.validate_rows(rows)?;
        let fused_name = policy.fused_program_for(output_dtype);
        let native = DenseTrellis::load_with_fused_base_only(
            programs,
            [&policy.native_input, &policy.native, &policy.output_program],
            fused_name,
            DenseTrellisGeometry {
                input: policy.input,
                output: policy.output,
                bits: policy.bits,
                side: policy.side,
                rows,
                input_dtype: TrellisDType::Bf16,
                output_dtype,
            },
            &policy.codebook,
        )?;
        Ok(Self { native, policy, a8: None, a8_decode: None })
    }
    /// Validate and load only the `*_live` twins required to serve `route` across `buckets`
    /// (plus `output_live` when `require_output_live` is true) on the caller's current CUDA
    /// device. Returns one entry per missing, malformed, or unloadable required twin (bare
    /// `*_live` name when absent, or `{name} (<reason>)` on spec/ABI/capacity/load failure).
    /// Failed twins remain unbound so live launch stays fail-closed.
    ///
    /// Public admission respects [`TRELLIS_LIVE_WIDE_ADMITTED`] (admitting `1..=128` via
    /// Option A2-a two-stripe `64 + 64` on exact 64-row twins while keeping narrow `< 64` twins
    /// fail-closed above their compiled capacity).
    pub fn bind_live(
        &mut self,
        programs: &'a Programs<'a>,
        route: TrellisRoute,
        buckets: &[usize],
        require_output_live: bool,
    ) -> Vec<String> {
        self.bind_live_with_wide(programs, route, buckets, require_output_live, TRELLIS_LIVE_WIDE_ADMITTED)
    }

    /// Like [`Self::bind_live`], explicitly enabling Option A2-a two-stripe admission up to
    /// [`TRELLIS_LIVE_STRIPED_MAX_ROWS`] (128) for exact 64-row live core twins. Narrow `< 64`
    /// twins remain capped at their compiled capacity and fail closed above it.
    pub fn bind_live_striped(
        &mut self,
        programs: &'a Programs<'a>,
        route: TrellisRoute,
        buckets: &[usize],
        require_output_live: bool,
    ) -> Vec<String> {
        self.bind_live_with_wide(programs, route, buckets, require_output_live, true)
    }

    fn bind_live_with_wide(
        &mut self,
        programs: &'a Programs<'a>,
        route: TrellisRoute,
        buckets: &[usize],
        require_output_live: bool,
        allow_striped: bool,
    ) -> Vec<String> {
        if route == TrellisRoute::Local && self.policy.side == 2 {
            return vec![format!("{}: K-split projections have no local route", self.policy.native)];
        }
        if self.native.static_prefill {
            return vec![format!("{}: static trellis dispatch has no live route", self.policy.native)];
        }
        let mut issues = Vec::new();
        let max_fused_bucket = buckets.iter().copied().filter(|&b| self.fused_route(route, b)).max();
        let max_unfused_bucket = buckets.iter().copied().filter(|&b| !self.fused_route(route, b)).max();
        let max_any_bucket = buckets.iter().copied().max();
        let need_fused = max_fused_bucket.is_some();
        let need_unfused_core = max_unfused_bucket.is_some();
        let need_output = require_output_live || (route == TrellisRoute::Local && need_unfused_core);

        if need_fused {
            if let Some(base) = &self.native.fused {
                let live_name = crate::live_program_name(&base.program.spec().name);
                if let Some(live) = &self.native.fused_live {
                    if let Some(max_b) = max_fused_bucket.filter(|&b| b > live.max_rows) {
                        issues.push(format!("{live_name} (capacity {} below required bucket {max_b})", live.max_rows));
                    }
                } else {
                    match programs.spec_optional(&live_name) {
                        Ok(None) => issues.push(live_name),
                        Err(err) => issues.push(format!("{live_name} (spec error: {err:#})")),
                        Ok(Some(live_spec)) => match validate_fused_live_manifest(
                            live_spec,
                            base.program.spec(),
                            self.native.geometry,
                            &self.policy.codebook,
                            base.max_rows,
                        ) {
                            Err(err) => issues.push(format!("{live_name} (ABI mismatch: {err})")),
                            Ok(live_max_rows) => {
                                if let Some(max_b) = max_fused_bucket.filter(|&b| b > live_max_rows) {
                                    issues.push(format!("{live_name} (capacity {live_max_rows} below required bucket {max_b})"));
                                } else {
                                    match bind_fused_live(programs, &live_name, base, live_max_rows) {
                                        Ok(live) => self.native.fused_live = Some(live),
                                        Err(err) => issues.push(format!("{live_name} (load failed: {err:#})")),
                                    }
                                }
                            }
                        },
                    }
                }
            }
        }

        if need_unfused_core {
            let input_live_name = crate::live_program_name(&self.policy.native_input);
            let core_live_name = crate::live_program_name(&self.policy.native);
            if let Some(live) = &self.native.unfused_live.core {
                let admitted_max = unfused_live_max_bucket(live.max_rows, allow_striped);
                if let Some(max_b) = max_unfused_bucket.filter(|&b| b > admitted_max) {
                    issues.push(format!("{core_live_name} (capacity {admitted_max} below required bucket {max_b})"));
                } else if let Some(max_b) = max_unfused_bucket.filter(|&b| b > live.input.spec().capacity_rows as usize) {
                    issues.push(format!(
                        "{input_live_name} (capacity {} below required bucket {max_b})",
                        live.input.spec().capacity_rows
                    ));
                }
            } else {
                let in_spec = match programs.spec_optional(&input_live_name) {
                    Ok(Some(spec)) => Some(spec),
                    Ok(None) => {
                        issues.push(input_live_name.clone());
                        None
                    }
                    Err(err) => {
                        issues.push(format!("{input_live_name} (spec error: {err:#})"));
                        None
                    }
                };
                let core_spec = match programs.spec_optional(&core_live_name) {
                    Ok(Some(spec)) => Some(spec),
                    Ok(None) => {
                        issues.push(core_live_name.clone());
                        None
                    }
                    Err(err) => {
                        issues.push(format!("{core_live_name} (spec error: {err:#})"));
                        None
                    }
                };
                if let (Some(in_spec), Some(core_spec)) = (in_spec, core_spec) {
                    let mut valid = true;
                    if let Err(err) = crate::validate_live_twin(self.native.input.spec(), in_spec, &[]) {
                        issues.push(format!("{input_live_name} (ABI mismatch: {err:#})"));
                        valid = false;
                    }
                    if let Err(err) = validate_live_core_spec(self.native.core.spec(), core_spec) {
                        issues.push(format!("{core_live_name} (ABI mismatch: {err})"));
                        valid = false;
                    }
                    if valid {
                        let live_max_rows = core_spec.capacity_rows as usize;
                        let admitted_max = unfused_live_max_bucket(live_max_rows, allow_striped);
                        if let Some(max_b) = max_unfused_bucket.filter(|&b| b > admitted_max) {
                            issues.push(format!("{core_live_name} (capacity {admitted_max} below required bucket {max_b})"));
                        } else if let Some(max_b) = max_unfused_bucket.filter(|&b| b > in_spec.capacity_rows as usize) {
                            issues.push(format!(
                                "{input_live_name} (capacity {} below required bucket {max_b})",
                                in_spec.capacity_rows
                            ));
                        } else {
                            let in_prog = programs.program(&input_live_name, &with_live_pointer(INPUT));
                            let core_prog = programs.program(&core_live_name, &with_live_pointer(CORE));
                            match (in_prog, core_prog) {
                                (Ok(input), Ok(core)) => {
                                    self.native.unfused_live.core = Some(LiveCore {
                                        input,
                                        core,
                                        max_rows: live_max_rows,
                                    });
                                }
                                (in_r, core_r) => {
                                    if let Err(err) = in_r {
                                        issues.push(format!("{input_live_name} (load failed: {err:#})"));
                                    }
                                    if let Err(err) = core_r {
                                        issues.push(format!("{core_live_name} (load failed: {err:#})"));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if need_output {
            self.bind_output_live(programs, max_any_bucket, &mut issues);
        }

        issues
    }

    fn bind_output_live(&mut self, programs: &'a Programs<'a>, max_bucket: Option<usize>, issues: &mut Vec<String>) {
        let out_live_name = crate::live_program_name(&self.policy.output_program);
        if let Some(out_prog) = &self.native.unfused_live.output {
            if let Some(max_b) = max_bucket.filter(|&b| b > out_prog.spec().capacity_rows as usize) {
                issues.push(format!(
                    "{out_live_name} (capacity {} below required bucket {max_b})",
                    out_prog.spec().capacity_rows
                ));
            }
        } else {
            match programs.spec_optional(&out_live_name) {
                Ok(None) => issues.push(out_live_name),
                Err(err) => issues.push(format!("{out_live_name} (spec error: {err:#})")),
                Ok(Some(live_spec)) => match crate::validate_live_twin(self.native.output.spec(), live_spec, &[]) {
                    Err(err) => issues.push(format!("{out_live_name} (ABI mismatch: {err:#})")),
                    Ok(()) => {
                        if let Some(max_b) = max_bucket.filter(|&b| b > live_spec.capacity_rows as usize) {
                            issues.push(format!(
                                "{out_live_name} (capacity {} below required bucket {max_b})",
                                live_spec.capacity_rows
                            ));
                        } else {
                            match programs.program(&out_live_name, &with_live_pointer(OUTPUT)) {
                                Ok(output) => self.native.unfused_live.output = Some(output),
                                Err(err) => issues.push(format!("{out_live_name} (load failed: {err:#})")),
                            }
                        }
                    }
                },
            }
        }
    }
    pub fn load_static(programs: &'a Programs<'a>, policy: DenseTrellisPolicy, rows: usize,
        output_dtype: TrellisDType) -> Result<Self> {
        policy.validate()?;
        policy.validate_rows(rows)?;
        if policy.fused_program.is_some() || policy.fused_f32_program.is_some() {
            return Err(DenseTrellisError::Invalid("fused static dispatch"));
        }
        let native = DenseTrellis::load_static(programs,
            [&policy.native_input, &policy.native, &policy.output_program],
            DenseTrellisGeometry { input:policy.input, output:policy.output, bits:policy.bits,
                side:policy.side, rows, input_dtype:TrellisDType::Bf16, output_dtype }, &policy.codebook)?;
        Ok(Self { native, policy, a8: None, a8_decode: None })
    }
    pub fn workspace(&self) -> DenseTrellisWorkspace { self.native.workspace() }
    pub fn policy(&self) -> &DenseTrellisPolicy { &self.policy }
    /// [`DenseTrellis::exact_row_cap`] of the 16-bit chain.
    pub fn exact_row_cap(&self) -> usize { self.native.exact_row_cap() }
    pub fn has_fused(&self) -> bool { self.native.has_fused() }
    pub fn has_fused_live(&self) -> bool { self.native.has_fused_live() }
    /// Whether the fused K8 `_live` twin is bound and covers `rows` for this projection's side.
    pub fn fused_live_covers(&self, rows: usize) -> bool { self.native.fused_live_covers(rows) }
    /// Compiled row ceiling of the bound fused K8 `_live` twin, if bound.
    pub fn fused_live_max_rows(&self) -> Option<usize> { self.native.fused_live_max_rows() }
    pub fn has_unfused_live(&self) -> bool { self.native.has_unfused_live() }
    pub fn has_output_live(&self) -> bool { self.native.has_output_live() }
    /// Whether the `trellis_output` `_live` twin is bound with capacity covering `rows`.
    pub fn output_live_covers(&self, rows: usize) -> bool { self.native.output_live_covers(rows) }
    /// Whether any live route is bound (fused K8 `_live`, non-fused live core or output twin).
    /// Admission uses the exact probes [`Self::live_covers`] / [`Self::missing_output_live`].
    pub fn has_live(&self) -> bool {
        self.native.has_fused_live() || self.native.has_unfused_live() || self.native.has_output_live()
    }
    /// Whether the exact route of `route` at `rows` is a fused K8 program (so its live form
    /// must be the fused K8 `_live` program, never the non-fused chain).
    fn fused_route(&self, route: TrellisRoute, rows: usize) -> bool {
        match route {
            TrellisRoute::Core => self.native.can_fused_raw(rows),
            TrellisRoute::Local => self.native.can_fused_local(rows),
        }
    }
    /// Exact coverage probe: whether a bucketed decode graph at `rows` launches `route` with
    /// zero waste and the exact route's arithmetic. A fused exact route needs its fused K8 live
    /// program; any other needs the non-fused live core (plus the output twin for `Local`).
    /// K-split (`side == 2`) projections have no `Local` route.
    ///
    /// Public admission respects [`TRELLIS_LIVE_WIDE_ADMITTED`] (admitting `1..=128` via
    /// Option A2-a two-stripe `64 + 64` on exact 64-row twins).
    pub fn live_covers(&self, route: TrellisRoute, rows: usize) -> bool {
        self.live_covers_with_wide(route, rows, TRELLIS_LIVE_WIDE_ADMITTED)
    }
    /// Coverage probe explicitly enabling Option A2-a two-stripe admission up to
    /// [`TRELLIS_LIVE_STRIPED_MAX_ROWS`] (128) when the bound live core twin has `max_rows == 64`.
    pub fn live_covers_striped(&self, route: TrellisRoute, rows: usize) -> bool {
        self.live_covers_with_wide(route, rows, true)
    }
    fn live_covers_with_wide(&self, route: TrellisRoute, rows: usize, allow_striped: bool) -> bool {
        if route == TrellisRoute::Local && self.policy.side == 2 { return false; }
        if self.fused_route(route, rows) {
            return match route {
                TrellisRoute::Core => self.native.can_fused_raw_live(rows),
                TrellisRoute::Local => self.native.can_fused_local_live(rows),
            };
        }
        let raw = route == TrellisRoute::Core;
        let output_ok = raw || self.native.unfused_live.output.as_ref()
            .is_some_and(|out| out.spec().capacity_rows as usize >= rows);
        self.native.can_unfused_live(raw, rows, allow_striped) && output_ok
    }
    /// `*_live` programs a bucketed graph launching `route` at up to `rows` needs and lacks.
    pub fn missing_live(&self, route: TrellisRoute, rows: usize) -> Vec<String> {
        self.missing_live_with_wide(route, rows, TRELLIS_LIVE_WIDE_ADMITTED)
    }
    /// Like [`Self::missing_live`], explicitly enabling Option A2-a two-stripe admission up to 128.
    pub fn missing_live_striped(&self, route: TrellisRoute, rows: usize) -> Vec<String> {
        self.missing_live_with_wide(route, rows, true)
    }
    fn missing_live_with_wide(&self, route: TrellisRoute, rows: usize, allow_striped: bool) -> Vec<String> {
        if self.live_covers_with_wide(route, rows, allow_striped) { return Vec::new(); }
        let p = &self.policy;
        if route == TrellisRoute::Local && p.side == 2 {
            return vec![format!("{}: K-split projections have no local route", p.native)];
        }
        if self.fused_route(route, rows) {
            let mut names = Vec::new();
            let covered = match route {
                TrellisRoute::Core => self.native.can_fused_raw_live(rows),
                TrellisRoute::Local => self.native.can_fused_local_live(rows),
            };
            if !covered {
                let fused = p.fused_program_for(self.native.geometry.output_dtype).unwrap_or(&p.native);
                names.push(crate::live_program_name(fused));
            }
            return names;
        }
        let mut names = Vec::new();
        if !self.native.can_unfused_live(route == TrellisRoute::Core, rows, allow_striped) {
            names.extend([crate::live_program_name(&p.native_input), crate::live_program_name(&p.native)]);
        }
        if route == TrellisRoute::Local
            && !self.native.unfused_live.output.as_ref().is_some_and(|o| o.spec().capacity_rows as usize >= rows)
        {
            names.push(crate::live_program_name(&p.output_program));
        }
        names
    }
    /// Egress probe for [`Self::output_live`]: the output `_live` twin, or empty when bound.
    pub fn missing_output_live(&self) -> Vec<String> {
        if self.native.has_output_live() { Vec::new() }
        else { vec![crate::live_program_name(&self.policy.output_program)] }
    }
    /// Capacity- and row-range-aware egress probe for [`Self::output_live`] /
    /// [`Self::reduce_output_live`]: returns empty iff [`Self::output_live_covers`]`(rows)` is
    /// true (`rows` in `1..=projection_limit` and the bound output `_live` twin has
    /// `capacity_rows >= rows`). Otherwise names the output `_live` twin and the reason it
    /// cannot cover `rows`.
    pub fn missing_output_live_for(&self, rows: usize) -> Vec<String> {
        let name = crate::live_program_name(&self.policy.output_program);
        let Some(prog) = &self.native.unfused_live.output else {
            return vec![name];
        };
        if rows == 0 {
            return vec![format!("{name} (invalid bucket rows 0)")];
        }
        let cap = prog.spec().capacity_rows as usize;
        if cap < rows {
            return vec![format!("{name} (capacity {cap} below required bucket {rows})")];
        }
        let limit = self.native.geometry.rows;
        if rows > limit {
            return vec![format!(
                "{name} (requested bucket {rows} exceeds projection row limit {limit})"
            )];
        }
        Vec::new()
    }
    pub fn decode_route_thresholds(&self, route: TrellisRoute, max_rows: usize) -> Result<Vec<usize>> {
        self.native.decode_route_thresholds(route, max_rows)
    }
    /// Emit only F32 core values. K-split callers must reduce these values before egress.
    pub fn core(&self, rows: usize, b: DenseTrellisBuffers, stream: *mut c_void) -> Result<()> {
        self.native.rows(rows)?;
        if self.native.can_fused_raw(rows) {
            return self.native.fused_raw(rows, b.input, b.payload, b.suh, b.fused, b.accumulator, stream);
        }
        let p=&self.policy;
        if self.native.static_prefill {
            buffers("static dispatch core", &[("input", b.input,rows*p.input*2),
                ("suh", b.suh,p.input*2), ("rotated", b.rotated,rows*p.input*2),
                ("pointer_table", b.pointer_table,8), ("payload", b.payload,self.native.payload_bytes()),
                ("scales", b.scales,p.input/128*2), ("accumulator", b.accumulator,rows*p.output*4)])?;
            disjoint(&[b.input,b.suh,b.rotated,b.pointer_table,b.payload,b.scales,b.accumulator])?;
            self.native.input(rows,b.input,b.suh,b.rotated,b.scales,stream)?;
            return self.native.core(rows,b.pointer_table,b.payload,b.scales,b.partial,b.accumulator,stream);
        }
        buffers("dispatch core", &[("input", b.input,rows*p.input*2),("suh", b.suh,p.input*2),
            ("rotated", b.rotated,rows*p.input*2),("pointer_table", b.pointer_table,8),
            ("payload", b.payload,self.native.payload_bytes()),("scales", b.scales,p.input/128*2),
            ("partial", b.partial,self.native.partial_bytes(rows)),
            ("accumulator", b.accumulator,rows*p.output*4)])?;
        disjoint(&[b.input,b.suh,b.rotated,b.pointer_table,b.payload,b.scales,b.partial,b.accumulator])?;
        self.native.input(rows,b.input,b.suh,b.rotated,b.scales,stream)?;
        self.native.core(rows,b.pointer_table,b.payload,b.scales,b.partial,b.accumulator,stream)
    }
    /// Zero-waste step-header variant of [`Self::core`]: `None` dispatches exact-row [`Self::core`];
    /// `Some(header)` requires a valid live route (fused K8 `_live` when fused owns `rows`, else
    /// non-fused live core 1-stripe `<=64` / 2-stripe Option A2-a `65..=128`) and **fails closed**
    /// on missing/narrow/unsupported twins, `rows > 128`, device mismatch, or 16-byte header
    /// overlap — never silently falling through to exact-row launch.
    pub fn core_live(&self, rows: usize, b: DenseTrellisBuffers,
        step_header: Option<crate::DecodeStepHeaderDeviceRef>, stream: *mut c_void) -> Result<()> {
        let Some(header) = step_header else {
            return self.core(rows, b, stream);
        };
        self.native.rows(rows)?;
        if self.native.can_fused_raw(rows) {
            return self.native.fused_raw_live(rows, b.input, b.payload, b.suh, b.fused, b.accumulator,
                Some(header), stream);
        }
        self.native.unfused_core_live(rows, b.input, b.suh, b.rotated, b.pointer_table, b.payload,
            b.scales, b.partial, b.accumulator, header, stream)
    }
    /// Full local projection (side=1) for decode/verify: the fused decode program within its row
    /// capacity, otherwise the 3-program chain.
    pub fn local(&self, rows: usize, b: DenseTrellisBuffers, output: Buffer, stream: *mut c_void) -> Result<()> {
        self.local_from(rows, b, InputStep::Rotate, DispatchStep::Decode, output, None, stream)
    }
    /// Full local projection (side=1) for prefill: always runs the prefill/unfused 3-program chain
    /// so `<=128`-row prefill tails never collide with fused decode.
    pub fn local_prefill(&self, rows: usize, b: DenseTrellisBuffers, output: Buffer, stream: *mut c_void) -> Result<()> {
        self.local_from(rows, b, InputStep::Rotate, DispatchStep::Prefill, output, None, stream)
    }
    /// Zero-waste step-header variant of [`Self::local`]: `None` dispatches exact-row [`Self::local`];
    /// `Some(header)` validates ALL operands (including egress `svh`/`output` and all 16 header
    /// bytes) BEFORE enqueuing any stripe and **fails closed** on missing/narrow/unsupported twins,
    /// `rows > 128`, device mismatch, or header overlap — never silently falling through to exact-row.
    pub fn local_live(&self, rows: usize, b: DenseTrellisBuffers, output: Buffer,
        step_header: Option<crate::DecodeStepHeaderDeviceRef>, stream: *mut c_void) -> Result<()> {
        self.local_from(rows, b, InputStep::Rotate, DispatchStep::Decode, output, step_header, stream)
    }
    /// Whether [`Self::local_from`] at `rows` and `dispatch` has an input step of its own, which leaves
    /// the rotated rows in `b.rotated`: the three-program chain (including all `Prefill` launches, and
    /// single-stripe up to 64 rows in live graphs). `live`: for a launch with a step header.
    pub fn local_rotates_first(&self, rows: usize, live: bool, dispatch: DispatchStep) -> bool {
        if self.policy.side == 2 || self.native.static_prefill { return false; }
        if dispatch == DispatchStep::Prefill { return !live; }
        if let Some(a8) = &self.a8_decode {
            if !live { return true; }
            return rows <= a8.pair.max_rows && self.a8_decode_live_covers(TrellisRoute::Local, rows);
        }
        if self.native.can_fused_local(rows) { return false; }
        !live || (rows <= TRELLIS_LIVE_MAX_ROWS && self.live_covers(TrellisRoute::Local, rows))
    }
    /// [`Self::local_live`] with its input step and decode-vs-prefill phase chosen explicitly by the
    /// caller, where [`Self::local_rotates_first`]. Every step leaves the rows in `b.rotated` and
    /// `b.scales` with the same bits, so the result has the bits of [`Self::local_live`]. `DispatchStep::Prefill` never dispatches fused decode (and refuses a
    /// decode `step_header`).
    #[allow(clippy::too_many_arguments)]
    pub fn local_from(&self, rows: usize, b: DenseTrellisBuffers, step: InputStep, dispatch: DispatchStep,
        output: Buffer, step_header: Option<crate::DecodeStepHeaderDeviceRef>, stream: *mut c_void) -> Result<()> {
        self.native.rows(rows)?;
        if self.policy.side == 2 { return Err(DenseTrellisError::Invalid("K-split local egress")); }
        if step_header.is_some() && dispatch == DispatchStep::Prefill {
            return Err(DenseTrellisError::Invalid("step header requires Decode dispatch step"));
        }
        if let Some(a8) = self.a8_decode.as_ref().filter(|_| dispatch == DispatchStep::Decode) {
            if let Some(header) = step_header {
                return self.launch_local_a8_decode_live(a8, rows, b, step, output, header, stream);
            }
            self.launch_local_a8_decode(a8, rows, b, step, stream)?;
            return self.output(rows, b.accumulator, b.svh, output, stream);
        }
        let (fused, rotate) = (
            dispatch == DispatchStep::Decode && self.native.can_fused_local(rows),
            matches!(step, InputStep::Rotate),
        );
        let rotates_first = self.local_rotates_first(rows, step_header.is_some(), dispatch);
        if !fused {
            if let Some(header) = step_header {
                let mode = match step {
                    InputStep::Rotate => UnfusedLiveInput::Rotate,
                    InputStep::Reuse => {
                        if !rotates_first { return Err(DenseTrellisError::Invalid("this route has no input step to share")); }
                        UnfusedLiveInput::Reuse
                    }
                };
                return self.native.unfused_local_live(rows, b.input, b.suh, b.rotated, b.pointer_table,
                    b.payload, b.scales, b.partial, b.accumulator, b.svh, output, header, mode, stream);
            }
        }
        if !rotates_first && !rotate { return Err(DenseTrellisError::Invalid("this route has no input step to share")); }
        if rotate {
            return match (fused, step_header) {
                (true, header) => self.native.fused_local_live(rows, b.input, b.payload, b.suh, b.svh, b.fused, output, header, stream),
                (false, None) => { self.core(rows, b, stream)?; self.output(rows, b.accumulator, b.svh, output, stream) }
                (false, Some(_)) => unreachable!(),
            };
        }
        // The launch before this one on the same scratch left the rotated rows and their scales behind.
        disjoint(&[b.rotated, b.pointer_table, b.payload, b.scales, b.partial, b.accumulator])?;
        buffers("rotated rows", &[("rotated", b.rotated, rows*self.policy.input*2)])?;
        self.native.core(rows, b.pointer_table, b.payload, b.scales, b.partial, b.accumulator, stream)?;
        self.output(rows, b.accumulator, b.svh, output, stream)
    }
    pub fn output(&self, rows: usize, accumulator: Buffer, svh: Buffer, output: Buffer,
        stream: *mut c_void) -> Result<()> { self.native.output(rows,accumulator,svh,output,stream) }
    /// [`DenseTrellis::preflight_output_live`]: validate live (or exact, when `step_header` is
    /// `None`) egress preconditions — exact configured output dtype, live output twin presence
    /// and row capacity, operand non-aliasing, device match, and 16-byte `step_header`
    /// non-overlap — before enqueuing a preceding core or reduction kernel.
    pub fn preflight_output_live(&self, rows: usize, accumulator: Buffer, svh: Buffer, output: Buffer,
        step_header: Option<crate::DecodeStepHeaderDeviceRef>) -> Result<()> {
        self.native.preflight_output_live(rows, accumulator, svh, output, step_header)
    }
    /// [`DenseTrellis::output_live`]: live H128/svh egress of a caller-owned F32 accumulator.
    pub fn output_live(&self, rows: usize, accumulator: Buffer, svh: Buffer, output: Buffer,
        step_header: Option<crate::DecodeStepHeaderDeviceRef>, stream: *mut c_void) -> Result<()> {
        self.native.output_live(rows, accumulator, svh, output, step_header, stream)
    }
    /// Test-only helper to bind an explicit live output program (e.g., an undersized live output
    /// twin whose `capacity_rows` is below the dispatch's row ceiling) so fail-closed preflight
    /// and capacity checks can be verified end-to-end.
    #[cfg(any(test, feature = "test-support"))]
    pub fn bind_output_live_for_test(&mut self, programs: &'a Programs<'a>, name: &str) -> Result<()> {
        let program = programs.program(name, &with_live_pointer(OUTPUT))?;
        self.native.unfused_live.output = Some(program);
        Ok(())
    }

    /// Resolve this FITQ projection's A8 prefill programs on the caller's current device.
    /// Fails when the row policy names none or its record disagrees with the projection.
    pub fn bind_a8(&mut self, programs: &'a Programs<'a>) -> Result<()> {
        let name = self.policy.a8_program.clone()
            .ok_or(DenseTrellisError::Invalid("FITQ A8 program absent from the row policy"))?;
        check_fitq_abi(&self.native.core.spec().geometry, &programs.spec(&name)?.geometry)?;
        let max_rows = validate_a8_manifest(programs.spec(&name)?, &self.policy)?;
        if self.native.geometry.rows > max_rows { return Err(DenseTrellisError::Invalid("FITQ A8 row capacity")); }
        let scratch = fitq_a8_scratch_bytes(max_rows, self.policy.input)?;
        self.a8 = Some(A8Route { program: programs.program(&name, A8_FUSED)?, max_rows, scratch });
        Ok(())
    }
    /// Whether [`Self::bind_a8`] bound the fused A8 prefill program.
    pub fn has_a8(&self) -> bool { self.a8.is_some() }
    /// Capacity scratch the bound A8 program needs.
    pub fn a8_scratch_bytes(&self) -> Option<usize> { self.a8.as_ref().map(|a| a.scratch) }
    /// A8 prefill F32 core: one fused H128(x * suh) -> INT8 per (row, K128) + IMMA GEMM launch
    /// into the accumulator the exact core writes (FITQ row scales applied). K-split callers
    /// reduce it before egress exactly as after [`Self::core`].
    pub fn core_a8(&self, rows: usize, b: DenseTrellisBuffers, stream: *mut c_void) -> Result<()> {
        self.native.rows(rows)?;
        let a8 = self.a8.as_ref().ok_or(DenseTrellisError::Invalid("FITQ A8 program not bound"))?;
        // The kernel skips row counts above its compiled capacity without an error.
        if rows > a8.max_rows { return Err(DenseTrellisError::Invalid("FITQ A8 row capacity")); }
        let p = &self.policy;
        buffers("A8 core", &[("input", b.input, rows*p.input*2), ("suh", b.suh, p.input*2),
            ("payload", b.payload, self.native.payload_bytes()), ("a8", b.a8, a8.scratch),
            ("accumulator", b.accumulator, rows*p.output*4)])?;
        disjoint(&[b.input, b.suh, b.payload, b.a8, b.accumulator])?;
        // SAFETY: extents, devices and nonaliasing checked and rows within the compiled capacity;
        // the caller keeps every buffer and the stream live until the work has drained.
        unsafe { a8.program.launch(&[b.input.ptr, b.suh.ptr, b.payload.ptr, b.a8.ptr, b.accumulator.ptr],
            &[Scalar::I32(rows as i32), Scalar::I32(self.native.ctas)], stream)?; }
        Ok(())
    }
    /// Resolve this FITQ projection's INT8 decode programs on the caller's current device; from then on every
    /// [`DispatchStep::Decode`] launch runs them. `rows` is the widest decode or verify step. Fails when the row
    /// policy names none, their records disagree with the projection or each other, or they cover fewer rows.
    pub fn bind_a8_decode(&mut self, programs: &'a Programs<'a>, rows: usize) -> Result<()> {
        if self.policy.side == 2 {
            return Err(DenseTrellisError::Invalid("FITQ INT8 decode of a K-split projection"));
        }
        let names = self.policy.a8_decode.clone()
            .ok_or(DenseTrellisError::Invalid("FITQ INT8 decode programs absent from the row policy"))?;
        let (input, core) = (programs.spec(&names.input)?, programs.spec(&names.core)?);
        check_fitq_abi(&self.native.core.spec().geometry, &core.geometry)?;
        let pair = validate_a8_decode_manifests(input, core, &self.policy)?;
        if rows == 0 || rows > pair.max_rows { return Err(DenseTrellisError::Invalid("FITQ INT8 decode row capacity")); }
        self.a8_decode = Some(A8Decode { input: programs.program(&names.input, A8_DECODE_INPUT)?,
            core: programs.program(&names.core, A8_DECODE_CORE)?, pair, live: None });
        Ok(())
    }
    /// Capacity scratch the bound INT8 decode programs need.
    pub fn a8_decode_scratch_bytes(&self) -> Option<usize> { self.a8_decode.as_ref().map(|a| a.pair.scratch) }
    /// The input step an unfused launch of `dispatch` runs. Two launches can share it ([`InputStep::Reuse`]) when they
    /// name the same one.
    pub fn input_program(&self, dispatch: DispatchStep) -> &str {
        match &self.a8_decode {
            Some(a8) if dispatch == DispatchStep::Decode => &a8.input.spec().name,
            _ => &self.policy.native_input,
        }
    }
    /// Whether a launch may take [`InputStep::Reuse`]. The INT8 decode core that uses its input step's counters may not.
    pub fn reuses_input(&self, dispatch: DispatchStep) -> bool {
        dispatch == DispatchStep::Prefill || !self.a8_decode.as_ref().is_some_and(|a8| a8.pair.counter_owner)
    }
    /// The INT8 decode programs: the input step unless the scratch holds it already ([`InputStep`]), then the core into
    /// the F32 accumulator (reads `b.a8` scratch for Qwen4's separate decode slot).
    fn launch_local_a8_decode(&self, a8: &A8Decode<'_>, rows: usize, b: DenseTrellisBuffers, step: InputStep,
        stream: *mut c_void) -> Result<()> {
        // The kernels skip row counts above their compiled capacity without an error.
        if rows > a8.pair.max_rows { return Err(DenseTrellisError::Invalid("FITQ INT8 decode row capacity")); }
        let p = &self.policy;
        buffers("INT8 decode core", &[("payload", b.payload, self.native.payload_bytes()), ("a8", b.a8, a8.pair.scratch),
            ("accumulator", b.accumulator, rows*p.output*4)])?;
        disjoint(&[b.payload, b.a8, b.accumulator])?;
        let scalars = [Scalar::I32(rows as i32), Scalar::I32(self.native.ctas)];
        match step {
            InputStep::Rotate => {
                buffers("INT8 decode input", &[("input", b.input, rows*p.input*2), ("suh", b.suh, p.input*2)])?;
                disjoint(&[b.input, b.suh, b.a8])?;
                // SAFETY: extents, devices and nonaliasing checked and rows within the compiled capacity; the caller
                // keeps every buffer and the stream live until the work has drained.
                unsafe { a8.input.launch(&[b.input.ptr, b.suh.ptr, b.a8.ptr], &scalars, stream)?; }
            }
            InputStep::Reuse if a8.pair.counter_owner =>
                return Err(DenseTrellisError::Invalid("this INT8 decode core needs an input step of its own")),
            InputStep::Reuse => {}
        }
        // SAFETY: as above.
        unsafe { a8.core.launch(&[b.payload.ptr, b.a8.ptr, b.accumulator.ptr], &scalars, stream)?; }
        Ok(())
    }
    /// Live-row single-stripe (`1..=64`) variant of [`Self::launch_local_a8_decode`] + live egress
    /// (for Qwen4-style `b.a8` decode slots supporting [`InputStep::Reuse`] for non-counter-owners).
    /// Validates ALL core, egress, and 16-byte `header` preconditions BEFORE launching any kernel,
    /// failing closed when `a8_decode` `*_live` twins or `output_live` are unbound.
    #[allow(clippy::too_many_arguments)]
    fn launch_local_a8_decode_live(
        &self,
        a8: &A8Decode<'a>,
        rows: usize,
        b: DenseTrellisBuffers,
        step: InputStep,
        output: Buffer,
        header: crate::DecodeStepHeaderDeviceRef,
        stream: *mut c_void,
    ) -> Result<()> {
        let a8_live = a8.live.as_ref()
            .ok_or(DenseTrellisError::Invalid("FITQ INT8 decode _live twins not bound"))?;
        if rows > a8.pair.max_rows {
            return Err(DenseTrellisError::Invalid("FITQ INT8 decode row capacity"));
        }
        let output_prog = self.native.validate_output_live(
            "local_a8_decode_live", rows, b.accumulator, b.svh, output, header,
        )?;
        let p = &self.policy;
        buffers("INT8 decode core live", &[
            ("payload", b.payload, self.native.payload_bytes()),
            ("a8", b.a8, a8.pair.scratch),
            ("accumulator", b.accumulator, rows * p.output * 4),
        ])?;
        disjoint(&[b.payload, b.a8, b.accumulator])?;
        disjoint(&[b.payload, b.a8, output])?;
        match step {
            InputStep::Rotate => {
                buffers("INT8 decode input live", &[
                    ("input", b.input, rows * p.input * 2),
                    ("suh", b.suh, p.input * 2),
                ])?;
                if b.input.device_id != b.accumulator.device_id {
                    return Err(DenseTrellisError::Invalid("INT8 decode input and core buffers on different devices"));
                }
                disjoint(&[b.input, b.suh, b.a8])?;
                disjoint(&[b.suh, output])?;
                let all_bufs = [b.input, b.suh, b.payload, b.a8, b.accumulator, b.svh, output];
                validate_step_header("local_a8_decode_live", header, b.input.device_id, &all_bufs)?;
            }
            InputStep::Reuse if a8.pair.counter_owner => {
                return Err(DenseTrellisError::Invalid("this INT8 decode core needs an input step of its own"));
            }
            InputStep::Reuse => {
                let all_bufs = [b.payload, b.a8, b.accumulator, b.svh, output];
                validate_step_header("local_a8_decode_live", header, b.accumulator.device_id, &all_bufs)?;
            }
        }
        let live_ptr = header.live_rows_ptr().cast_mut().cast();
        let scalars = [Scalar::I32(rows as i32), Scalar::I32(self.native.ctas)];
        // SAFETY: all operands, extents, devices, nonaliasing, and 16-byte `header` validated above;
        // `*live_rows_ptr` stays constant across input, core, and egress on this serialized stream.
        unsafe {
            if matches!(step, InputStep::Rotate) {
                a8_live.input.launch(&[b.input.ptr, b.suh.ptr, b.a8.ptr, live_ptr], &scalars, stream)?;
            }
            a8_live.core.launch(&[b.payload.ptr, b.a8.ptr, b.accumulator.ptr, live_ptr], &scalars, stream)?;
            output_prog.launch(&[b.accumulator.ptr, b.svh.ptr, output.ptr, live_ptr], &scalars, stream)?;
        }
        Ok(())
    }
    /// [`Self::core_a8`] then the projection's svh/H128 egress (side 1 only).
    pub fn local_a8(&self, rows: usize, b: DenseTrellisBuffers, output: Buffer, stream: *mut c_void) -> Result<()> {
        if self.policy.side == 2 { return Err(DenseTrellisError::Invalid("K-split local egress")); }
        self.core_a8(rows, b, stream)?;
        self.output(rows, b.accumulator, b.svh, output, stream)
    }

    /// Resolve this FITQ projection's `#1111` INT8 decode input-step + prequant-core pair on the
    /// caller's current device for both output-split (`side == 1`) and input-split (`side == 2`)
    /// dense projections, supporting single-stripe (`1..=64`) and two-stripe (`65..=128`, `64 + 64`)
    /// exact-row execution via [`Self::core_a8_decode`] / [`Self::local_a8_decode`].
    pub fn bind_a8_decode_core(&mut self, programs: &'a Programs<'a>) -> Result<()> {
        let names = self.policy.a8_decode.clone()
            .ok_or(DenseTrellisError::Invalid("FITQ INT8 decode programs absent from the row policy"))?;
        let (input, core) = (programs.spec(&names.input)?, programs.spec(&names.core)?);
        check_fitq_abi(&self.native.core.spec().geometry, &core.geometry)?;
        let pair = validate_a8_decode_manifests(input, core, &self.policy)?;
        self.a8_decode = Some(A8Decode {
            input: programs.program(&names.input, A8_DECODE_INPUT)?,
            core: programs.program(&names.core, A8_DECODE_CORE)?,
            pair,
            live: None,
        });
        Ok(())
    }

    /// Validate and load the `*_live` twins for `#1111` prequant FITQ A8 decode (`#1147`),
    /// plus `output_live` when `require_output_live` or `route == TrellisRoute::Local`.
    /// Returns one entry per missing, malformed, undersized, or unloadable required twin;
    /// failed twins remain unbound so live launch stays strictly fail-closed.
    pub fn bind_a8_decode_live(
        &mut self,
        programs: &'a Programs<'a>,
        route: TrellisRoute,
        buckets: &[usize],
        require_output_live: bool,
    ) -> Vec<String> {
        if route == TrellisRoute::Local && self.policy.side == 2 {
            return vec![format!("{}: K-split projections have no local route", self.policy.native)];
        }
        if self.native.static_prefill {
            return vec![format!("{}: static trellis dispatch has no live route", self.policy.native)];
        }
        if buckets.contains(&0) {
            return vec![format!("{}: invalid live bucket width 0", self.policy.native)];
        }
        let Some(a8) = self.a8_decode.as_mut() else {
            return vec![format!("{}: FITQ INT8 decode base pair not bound", self.policy.native)];
        };
        let mut issues = Vec::new();
        let max_bucket = buckets.iter().copied().max();
        let admitted_max = a8_decode_max_bucket(a8.pair.max_rows).min(self.native.geometry.rows);
        let in_live_name = crate::live_program_name(&a8.input.spec().name);
        let core_live_name = crate::live_program_name(&a8.core.spec().name);

        if a8.live.is_some() {
            if let Some(max_b) = max_bucket.filter(|&b| b > admitted_max) {
                issues.push(format!("{core_live_name} (capacity {admitted_max} below required bucket {max_b})"));
            }
        } else {
            let in_spec = match programs.spec_optional(&in_live_name) {
                Ok(Some(spec)) => Some(spec),
                Ok(None) => {
                    issues.push(in_live_name.clone());
                    None
                }
                Err(err) => {
                    issues.push(format!("{in_live_name} (spec error: {err:#})"));
                    None
                }
            };
            let core_spec = match programs.spec_optional(&core_live_name) {
                Ok(Some(spec)) => Some(spec),
                Ok(None) => {
                    issues.push(core_live_name.clone());
                    None
                }
                Err(err) => {
                    issues.push(format!("{core_live_name} (spec error: {err:#})"));
                    None
                }
            };
            if let (Some(in_spec), Some(core_spec)) = (in_spec, core_spec) {
                let mut valid = true;
                if let Err(err) = crate::validate_live_twin(a8.input.spec(), in_spec, &[]) {
                    issues.push(format!("{in_live_name} (ABI mismatch: {err:#})"));
                    valid = false;
                }
                if let Err(err) = crate::validate_live_twin(a8.core.spec(), core_spec, &[]) {
                    issues.push(format!("{core_live_name} (ABI mismatch: {err:#})"));
                    valid = false;
                }
                if valid {
                    if let Some(max_b) = max_bucket.filter(|&b| b > admitted_max) {
                        issues.push(format!("{core_live_name} (capacity {admitted_max} below required bucket {max_b})"));
                    } else {
                        let in_prog = programs.program(&in_live_name, &with_live_pointer(A8_DECODE_INPUT));
                        let core_prog = programs.program(&core_live_name, &with_live_pointer(A8_DECODE_CORE));
                        match (in_prog, core_prog) {
                            (Ok(input), Ok(core)) => {
                                a8.live = Some(A8DecodeLive { input, core });
                            }
                            (in_r, core_r) => {
                                if let Err(err) = in_r {
                                    issues.push(format!("{in_live_name} (load failed: {err:#})"));
                                }
                                if let Err(err) = core_r {
                                    issues.push(format!("{core_live_name} (load failed: {err:#})"));
                                }
                            }
                        }
                    }
                }
            }
        }

        if require_output_live || route == TrellisRoute::Local {
            self.bind_output_live(programs, max_bucket, &mut issues);
        }

        issues
    }

    /// Whether [`Self::bind_a8_decode`] or [`Self::bind_a8_decode_core`] bound the FITQ INT8 decode pair.
    pub fn has_a8_decode(&self) -> bool { self.a8_decode.is_some() }
    /// Whether FITQ INT8 decode `*_live` twins are bound (`#1147`).
    pub fn has_a8_decode_live(&self) -> bool { self.a8_decode.as_ref().is_some_and(|a8| a8.live.is_some()) }
    /// Whether bound FITQ INT8 decode `*_live` twins (plus `output_live` for `Local`) cover `rows`.
    pub fn a8_decode_live_covers(&self, route: TrellisRoute, rows: usize) -> bool {
        if rows == 0 || rows > self.native.geometry.rows {
            return false;
        }
        if route == TrellisRoute::Local && self.policy.side == 2 {
            return false;
        }
        let core_ok = self.a8_decode.as_ref().is_some_and(|a8| {
            a8.live.is_some() && rows <= a8_decode_max_bucket(a8.pair.max_rows)
        });
        core_ok && (route == TrellisRoute::Core || self.native.output_live_covers(rows))
    }
    /// Compiled single-launch row ceiling (`<= 64`) of the bound FITQ INT8 decode pair.
    pub fn a8_decode_max_rows(&self) -> Option<usize> { self.a8_decode.as_ref().map(|a| a.pair.max_rows) }

    /// Decode route thresholds below `max_rows` when running FITQ INT8 decode:
    /// `_fitq_a8_decode` is bitwise invariant across all 1..=64 rows (`decode_route_thresholds = []`),
    /// and emits the 64-row 1-stripe/2-stripe crossover when `max_rows > 64`.
    pub fn a8_decode_route_thresholds(&self, max_rows: usize) -> Result<Vec<usize>> {
        let a8 = self.a8_decode.as_ref()
            .ok_or(DenseTrellisError::Invalid("FITQ A8 decode program not bound"))?;
        let mut edges = parse_decode_route_thresholds(a8.core.spec())?;
        edges.retain(|&e| e < max_rows);
        if max_rows > FITQ_A8_DECODE_MAX_ROWS && a8.pair.max_rows == FITQ_A8_DECODE_MAX_ROWS {
            edges.push(FITQ_A8_DECODE_MAX_ROWS);
        }
        edges.sort_unstable();
        edges.dedup();
        Ok(edges)
    }

    fn validate_a8_decode_core_operands<'b>(
        &'b self,
        rows: usize,
        b: DenseTrellisBuffers,
        step_header: Option<crate::DecodeStepHeaderDeviceRef>,
    ) -> Result<&'b A8Decode<'a>> {
        self.native.rows(rows)?;
        let a8 = self.a8_decode.as_ref()
            .ok_or(DenseTrellisError::Invalid("FITQ A8 decode program not bound"))?;
        if step_header.is_some() && a8.live.is_none() {
            return Err(DenseTrellisError::Invalid("FITQ A8 decode _live twins not bound"));
        }
        let max_bucket = a8_decode_max_bucket(a8.pair.max_rows);
        if rows > max_bucket {
            return Err(DenseTrellisError::Invalid("FITQ A8 decode row capacity"));
        }
        let p = &self.policy;
        let core_bufs = [b.input, b.suh, b.payload, b.a8_decode, b.accumulator];
        buffers("A8 decode core", &[
            ("input", b.input, rows * p.input * 2),
            ("suh", b.suh, p.input * 2),
            ("payload", b.payload, self.native.payload_bytes()),
            ("a8_decode", b.a8_decode, a8.pair.scratch),
            ("accumulator", b.accumulator, rows * p.output * 4),
        ])?;
        disjoint(&core_bufs)?;
        if let Some(header) = step_header {
            validate_step_header("A8 decode core live", header, b.input.device_id, &core_bufs)?;
            let last_stripe = rows.div_ceil(a8.pair.max_rows).saturating_sub(1);
            header
                .stripe_live_rows_ptr(last_stripe)
                .map_err(|_| DenseTrellisError::Invalid("decode step header too small for striped A8 decode"))?;
        }
        Ok(a8)
    }

    unsafe fn launch_a8_decode_core_checked(
        &self,
        a8: &A8Decode<'a>,
        rows: usize,
        b: DenseTrellisBuffers,
        step_header: Option<crate::DecodeStepHeaderDeviceRef>,
        stream: *mut c_void,
    ) -> Result<()> {
        let p = &self.policy;
        let ctas = self.native.ctas;
        if let Some(header) = step_header {
            let live = a8.live.as_ref()
                .ok_or(DenseTrellisError::Invalid("FITQ A8 decode _live twins not bound"))?;
            let live_lo: *mut c_void = header.live_rows_ptr().cast_mut().cast();
            if rows <= a8.pair.max_rows {
                let scalars = [Scalar::I32(rows as i32), Scalar::I32(ctas)];
                // SAFETY: all operands, extents, devices, nonaliasing, and 16-byte `header` validated above.
                unsafe {
                    live.input.launch(&[b.input.ptr, b.suh.ptr, b.a8_decode.ptr, live_lo], &scalars, stream)?;
                    live.core.launch(&[b.payload.ptr, b.a8_decode.ptr, b.accumulator.ptr, live_lo], &scalars, stream)?;
                }
                return Ok(());
            }
            debug_assert_eq!(a8.pair.max_rows, FITQ_A8_DECODE_MAX_ROWS);
            debug_assert!(rows <= FITQ_A8_DECODE_STRIPED_MAX_ROWS);
            let stripe_count = rows.div_ceil(FITQ_A8_DECODE_MAX_ROWS);
            let mut stripe_ptrs = Vec::with_capacity(stripe_count);
            for stripe in 0..stripe_count {
                let ptr = header
                    .stripe_live_rows_ptr(stripe)
                    .map_err(|_| DenseTrellisError::Invalid("decode step header too small for striped A8 decode"))?;
                stripe_ptrs.push(ptr.cast_mut().cast::<c_void>());
            }
            // SAFETY: multi-stripe `64 * N` over exact 64-row `*_live` twins: each stripe `s` uses
            // `&header.stripe_live_rows[s]` (`live.saturating_sub(64 * s)` — `ingress` zeroes
            // counters and skips reads on `0`, and `core` leaves padded rows untouched); stripes
            // serialize on `stream` reusing `a8_decode` from offset 0 with identical per-row bits.
            for (stripe, live_ptr) in stripe_ptrs.into_iter().enumerate() {
                let first = stripe * FITQ_A8_DECODE_MAX_ROWS;
                let count = FITQ_A8_DECODE_MAX_ROWS.min(rows - first);
                let input_offset = first
                    .checked_mul(p.input)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or(DenseTrellisError::Invalid("striped A8 decode input offset overflow"))?;
                let acc_offset = first
                    .checked_mul(p.output)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or(DenseTrellisError::Invalid("striped A8 decode accumulator offset overflow"))?;
                let x_ptr = b.input.ptr.cast::<u8>().wrapping_add(input_offset).cast::<c_void>();
                let acc_ptr = b.accumulator.ptr.cast::<u8>().wrapping_add(acc_offset).cast::<c_void>();
                let sc = [Scalar::I32(count as i32), Scalar::I32(ctas)];
                unsafe {
                    live.input.launch(&[x_ptr, b.suh.ptr, b.a8_decode.ptr, live_ptr], &sc, stream)?;
                    live.core.launch(&[b.payload.ptr, b.a8_decode.ptr, acc_ptr, live_ptr], &sc, stream)?;
                }
            }
            return Ok(());
        }
        if rows <= a8.pair.max_rows {
            let scalars = [Scalar::I32(rows as i32), Scalar::I32(ctas)];
            // SAFETY: all operands, extents, devices, and nonaliasing validated above.
            unsafe {
                a8.input.launch(&[b.input.ptr, b.suh.ptr, b.a8_decode.ptr], &scalars, stream)?;
                a8.core.launch(&[b.payload.ptr, b.a8_decode.ptr, b.accumulator.ptr], &scalars, stream)?;
            }
            return Ok(());
        }
        debug_assert_eq!(a8.pair.max_rows, FITQ_A8_DECODE_MAX_ROWS);
        debug_assert!(rows <= FITQ_A8_DECODE_STRIPED_MAX_ROWS);
        // SAFETY: exact 64-row stripes serialize on `stream`, launching `a8.input` before `a8.core`
        // on each stripe so arrival counters reset cleanly and `a8_decode` scratch is reused from
        // offset 0 with identical per-row FP32 operation order across `1..=512` rows.
        for first in (0..rows).step_by(FITQ_A8_DECODE_MAX_ROWS) {
            let count = FITQ_A8_DECODE_MAX_ROWS.min(rows - first);
            let input_offset = first
                .checked_mul(p.input)
                .and_then(|v| v.checked_mul(2))
                .ok_or(DenseTrellisError::Invalid("striped A8 decode input offset overflow"))?;
            let acc_offset = first
                .checked_mul(p.output)
                .and_then(|v| v.checked_mul(4))
                .ok_or(DenseTrellisError::Invalid("striped A8 decode accumulator offset overflow"))?;
            let x_ptr = b.input.ptr.cast::<u8>().wrapping_add(input_offset).cast::<c_void>();
            let acc_ptr = b.accumulator.ptr.cast::<u8>().wrapping_add(acc_offset).cast::<c_void>();
            let sc = [Scalar::I32(count as i32), Scalar::I32(ctas)];
            unsafe {
                a8.input.launch(&[x_ptr, b.suh.ptr, b.a8_decode.ptr], &sc, stream)?;
                a8.core.launch(&[b.payload.ptr, b.a8_decode.ptr, acc_ptr], &sc, stream)?;
            }
        }
        Ok(())
    }

    /// FITQ `#1111` INT8 decode F32 core (`1..=64` single stripe; `65..=128` two 64-row stripes):
    /// rotates & quantizes BF16 input via `trellis_input_fitq_a8_decode` and runs
    /// `trellis_linear_fitq_a8_decode_prequant` into `b.accumulator`.
    pub fn core_a8_decode(&self, rows: usize, b: DenseTrellisBuffers, stream: *mut c_void) -> Result<()> {
        self.core_a8_decode_live(rows, b, None, stream)
    }

    /// Zero-waste step-header variant of [`Self::core_a8_decode`]: `None` dispatches exact-row
    /// `a8_decode`; `Some(header)` dispatches `*_live` twins (`1..=64` single stripe; `65..=128`
    /// Option A2-a two-stripe `64 + (rows - 64)` via `header.live_rows_ptr` / `stripe2_live_rows_ptr`)
    /// and fails closed when `*_live` twins are unbound, device mismatches, or `header` overlaps.
    pub fn core_a8_decode_live(
        &self,
        rows: usize,
        b: DenseTrellisBuffers,
        step_header: Option<crate::DecodeStepHeaderDeviceRef>,
        stream: *mut c_void,
    ) -> Result<()> {
        let a8 = self.validate_a8_decode_core_operands(rows, b, step_header)?;
        // SAFETY: all operands, extents, devices, nonaliasing, and optional 16-byte `header` validated above.
        unsafe { self.launch_a8_decode_core_checked(a8, rows, b, step_header, stream) }
    }

    /// [`Self::core_a8_decode`] then svh/H128 egress (side 1 only).
    pub fn local_a8_decode(&self, rows: usize, b: DenseTrellisBuffers, output: Buffer, stream: *mut c_void) -> Result<()> {
        self.local_a8_decode_live(rows, b, output, None, stream)
    }

    /// Atomic checked variant of [`Self::local_a8_decode`]: validates ALL core AND egress operands
    /// (including `*_live` twin presence, `output_live`, and 16-byte `step_header` disjointness)
    /// BEFORE enqueuing any stripe, failing closed without silent fallback to A16 or exact-row.
    pub fn local_a8_decode_live(
        &self,
        rows: usize,
        b: DenseTrellisBuffers,
        output: Buffer,
        step_header: Option<crate::DecodeStepHeaderDeviceRef>,
        stream: *mut c_void,
    ) -> Result<()> {
        if self.policy.side == 2 { return Err(DenseTrellisError::Invalid("K-split local egress")); }
        let a8 = self.validate_a8_decode_core_operands(rows, b, step_header)?;
        self.preflight_output_live(rows, b.accumulator, b.svh, output, step_header)?;
        // In-place `output == b.input` is legal because core stripes finish reading `b.input`
        // before egress runs, but `output` must stay disjoint from weights, input/output signs,
        // INT8 scratch, and accumulator across both exact and live-row launches.
        disjoint(&[b.suh, b.payload, b.a8_decode, b.accumulator, b.svh, output])?;
        if let Some(header) = step_header {
            let all_bufs = [b.input, b.suh, b.payload, b.a8_decode, b.accumulator, b.svh, output];
            validate_step_header("local_a8_decode_live", header, b.input.device_id, &all_bufs)?;
        }
        // SAFETY: all core + egress operands, extents, devices, stage nonaliasing, and optional 16-byte
        // `step_header` validated above before launching any kernel.
        unsafe { self.launch_a8_decode_core_checked(a8, rows, b, step_header, stream)?; }
        self.output_live(rows, b.accumulator, b.svh, output, step_header, stream)
    }

    /// [`Self::local_a8_decode_live`] with explicit [`InputStep`] (`Rotate` vs `Reuse`) over
    /// `b.a8_decode`: for `InputStep::Rotate`, supports both 1-stripe (`1..=64`) and 2-stripe
    /// (`65..=128`) exact or live-row launches; for `InputStep::Reuse`, requires a single-stripe
    /// (`1..=64`) non-`counter_owner` side-1 projection and skips `a8.input` (validating all core,
    /// egress, and optional 16-byte `step_header` preconditions before launching `a8.core` + egress).
    #[allow(clippy::too_many_arguments)]
    pub fn local_a8_decode_from_live(
        &self,
        rows: usize,
        b: DenseTrellisBuffers,
        step: InputStep,
        output: Buffer,
        step_header: Option<crate::DecodeStepHeaderDeviceRef>,
        stream: *mut c_void,
    ) -> Result<()> {
        if matches!(step, InputStep::Rotate) {
            return self.local_a8_decode_live(rows, b, output, step_header, stream);
        }
        if self.policy.side == 2 { return Err(DenseTrellisError::Invalid("K-split local egress")); }
        self.native.rows(rows)?;
        let a8 = self.a8_decode.as_ref()
            .ok_or(DenseTrellisError::Invalid("FITQ A8 decode program not bound"))?;
        if a8.pair.counter_owner {
            return Err(DenseTrellisError::Invalid("this INT8 decode core needs an input step of its own"));
        }
        // Two-stripe launches overwrite `a8_decode` from offset 0 on stripe 2, so rotated INT8
        // scratch never outlives a launch wider than `a8.pair.max_rows`.
        if rows > a8.pair.max_rows {
            return Err(DenseTrellisError::Invalid("FITQ A8 decode row capacity"));
        }
        if step_header.is_some() && a8.live.is_none() {
            return Err(DenseTrellisError::Invalid("FITQ A8 decode _live twins not bound"));
        }
        let p = &self.policy;
        buffers("A8 decode core reuse", &[
            ("payload", b.payload, self.native.payload_bytes()),
            ("a8_decode", b.a8_decode, a8.pair.scratch),
            ("accumulator", b.accumulator, rows * p.output * 4),
        ])?;
        self.preflight_output_live(rows, b.accumulator, b.svh, output, step_header)?;
        let reuse_bufs = [b.payload, b.a8_decode, b.accumulator, b.svh, output];
        disjoint(&reuse_bufs)?;
        if let Some(header) = step_header {
            validate_step_header("local_a8_decode_from_live", header, b.accumulator.device_id, &reuse_bufs)?;
        }
        let scalars = [Scalar::I32(rows as i32), Scalar::I32(self.native.ctas)];
        if let Some(header) = step_header {
            let live = a8.live.as_ref()
                .ok_or(DenseTrellisError::Invalid("FITQ A8 decode _live twins not bound"))?;
            let live_ptr = header.live_rows_ptr().cast_mut().cast();
            // SAFETY: all operands, extents, devices, nonaliasing, and 16-byte `header` validated above;
            // caller guarantees the preceding launch on this stream populated `b.a8_decode` with the same
            // input rows, signs, input program, and `*live_rows_ptr`.
            unsafe {
                live.core.launch(&[b.payload.ptr, b.a8_decode.ptr, b.accumulator.ptr, live_ptr], &scalars, stream)?;
            }
        } else {
            // SAFETY: all operands, extents, devices, and nonaliasing validated above; caller guarantees
            // the preceding launch on this stream populated `b.a8_decode` with the same input rows/signs.
            unsafe {
                a8.core.launch(&[b.payload.ptr, b.a8_decode.ptr, b.accumulator.ptr], &scalars, stream)?;
            }
        }
        self.output_live(rows, b.accumulator, b.svh, output, step_header, stream)
    }
}

#[cfg(test)]
mod policy_tests {
    use super::*;
    fn policy() -> serde_json::Value {
        serde_json::json!({"shape":"test","input_features":128,"output_features":256,"sharded_side":2,
            "codebook":"mcg","native_program":"core","native_input":"input","output_program":"output"})
    }
    #[test]
    fn package_resolves_prefixed_names_and_rejects_duplicate_policy() {
        let mut family=serde_json::json!({"abi_version":1,"row_policies":[policy()]});
        let p=DenseTrellisPolicy::from_metadata(&family,"test","mcg").unwrap();
        assert_eq!(p.native,"dense_trellis_k6_core");
        assert_eq!(p.output_program,"dense_trellis_k6_output");
        assert!(DenseTrellisPolicy::from_metadata(&family,"test","mul1").is_err());
        family["row_policies"].as_array_mut().unwrap().push(policy());
        assert!(DenseTrellisPolicy::from_metadata(&family,"test","mcg").is_err());
    }
    #[test]
    fn mla_tp2_gate_output_reuse_exact_kda_geometry_and_reject_ambiguity() {
        let make=|shape:&str,k:usize,n:usize,side:usize,book:&str| {
            let mut p=policy();
            for (key,value) in [("shape",serde_json::json!(shape)),("input_features",serde_json::json!(k)),
                ("output_features",serde_json::json!(n)),("sharded_side",serde_json::json!(side)),
                ("codebook",serde_json::json!(book)),
                ("native_program",serde_json::json!(format!("trellis_{shape}_{book}")))] {p[key]=value;}
            p
        };
        let mut entries=Vec::new();
        for book in ["mcg","mul1"] {
            for (shape,k,n,side) in [("kda_qkvg_tp2",7168,6144,1),("kda_o_tp2",6144,7168,2),
                ("mla_g_owned",7168,12288,1),("mla_o_owned",12288,7168,1)] {
                entries.push(make(shape,k,n,side,book));
            }
        }
        let mut family=serde_json::json!({"abi_version":1,"row_policies":entries});
        for book in ["mcg","mul1"] {
            for (k,n,side,name) in [(7168,6144,1,"kda_qkvg_tp2"),(6144,7168,2,"kda_o_tp2")] {
                let resolved=DenseTrellisPolicy::from_geometry_metadata(&family,k,n,side,6,book).unwrap();
                assert_eq!(resolved.shape,name);
                assert_eq!(resolved.native,format!("dense_trellis_k6_trellis_{name}_{book}"));
            }
        }
        assert!(DenseTrellisPolicy::from_geometry_metadata(&family,6144,7168,1,6,"mcg").is_err());
        assert!(DenseTrellisPolicy::from_geometry_metadata(&family,7168,6144,1,6,"f16").is_err());
        family["row_policies"].as_array_mut().unwrap().push(make("mla_g_tp2",7168,6144,1,"mcg"));
        assert!(matches!(DenseTrellisPolicy::from_geometry_metadata(&family,7168,6144,1,6,"mcg"),
            Err(DenseTrellisError::Invalid("duplicate row policy"))));
        family["abi_version"]=serde_json::json!(2);
        assert!(DenseTrellisPolicy::from_geometry_metadata(&family,6144,7168,2,6,"mul1").is_err());
    }
    #[test]
    fn missing_geometry_names_native_shape_without_fallback() {
        let family=serde_json::json!({"abi_version":1,"row_policies":[policy()]});
        let error=DenseTrellisPolicy::from_geometry_metadata(&family,6144,576,1,6,"mcg").unwrap_err();
        assert!(matches!(&error, DenseTrellisError::MissingGeometry {
            input:6144,output:576,side:1,codebook,bits:6,
        } if codebook=="mcg"));
        let message=error.to_string();
        for field in ["dense_trellis_k6", "K6", "N=576", "K=6144", "side=1", "codebook=mcg"] {
            assert!(message.contains(field), "{message}");
        }
        let mut invalid=family;
        invalid["abi_version"]=serde_json::json!(2);
        assert!(matches!(DenseTrellisPolicy::from_geometry_metadata(&invalid,6144,576,1,6,"mcg"),
            Err(DenseTrellisError::Invalid("row-policy ABI"))));
    }
    #[test]
    fn native_policy_accepts_all_live_rows_and_validates_geometry() {
        let p=DenseTrellisPolicy::parse(&policy()).unwrap();
        for rows in [1,8,63,64,129,130,4096] {p.validate_rows(rows).unwrap();}
        assert!(p.validate_rows(0).is_err());assert!(p.validate_rows(4097).is_err());
        for key in ["input_features","output_features","sharded_side"] {
            let mut value=policy();value[key]=serde_json::json!(0);
            assert!(DenseTrellisPolicy::parse(&value).is_err(),"{key}");
        }
    }

}

fn reduced_egress<T>(reduce: impl FnOnce()->Result<T>,egress:impl FnOnce(T)->Result<()>) -> Result<()> {
    egress(reduce()?)
}
impl DenseTrellisDispatch<'_> {
    /// Preserve both F32 partials until their rank-ordered sum, then egress once.
    pub fn reduce_f32_output(&self, add: &crate::F32Add<'_>, rows: usize, rank0: Buffer, rank1: Buffer,
        reduced: Buffer, svh: Buffer, output: Buffer, stream: *mut c_void) -> Result<()> {
        self.native.rows(rows)?;
        if self.policy.side != 2 { return Err(DenseTrellisError::Invalid("K-split reduction side")); }
        reduced_egress(|| {
            // SAFETY: F32Add validates distinct full-width operands; the caller
            // orders the peer exchange and retains both partials through drain.
            unsafe { add.launch(rank0, rank1, reduced, rows*self.policy.output, stream)?; }
            Ok(reduced)
        }, |sum| self.output(rows, sum, svh, output, stream))
    }

    /// Zero-waste step-header variant of [`Self::reduce_f32_output`]: validates the live output
    /// twin, operand aliasing, device equality, and all 16 header bytes BEFORE launching either
    /// kernel, then runs `F32Add::launch_live` followed by `output_live`.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_f32_output_live(&self, add: &crate::F32Add<'_>, rows: usize, rank0: Buffer, rank1: Buffer,
        reduced: Buffer, svh: Buffer, output: Buffer, step_header: Option<crate::DecodeStepHeaderDeviceRef>,
        stream: *mut c_void) -> Result<()> {
        let Some(header) = step_header else {
            return self.reduce_f32_output(add, rows, rank0, rank1, reduced, svh, output, stream);
        };
        if self.policy.side != 2 { return Err(DenseTrellisError::Invalid("K-split reduction side")); }
        let output_prog = self.native.validate_output_live("reduce_f32_output_live", rows, reduced, svh, output, header)?;
        validate_step_header("reduce_f32_output_live", header, rank0.device_id, &[rank0, rank1, reduced, svh, output])?;
        let live_rows_ptr = header.live_rows_ptr();
        reduced_egress(|| {
            // SAFETY: F32Add validates disjoint extents/devices and `header` was validated
            // above as a 16-byte aligned device `DecodeStepHeader` on `rank0.device_id`.
            unsafe { add.launch_live(rank0, rank1, reduced, rows, self.policy.output, live_rows_ptr, stream)?; }
            Ok(reduced)
        }, |sum| {
            // SAFETY: `validate_output_live` verified `output_prog` capacity, configured output
            // dtype/extents, `[reduced, svh, output]` disjointness, device equality, and 16-byte
            // `header` non-overlap before either kernel was enqueued.
            unsafe {
                output_prog.launch(
                    &[sum.ptr, svh.ptr, output.ptr, live_rows_ptr.cast_mut().cast()],
                    &[Scalar::I32(rows as i32), Scalar::I32(self.native.ctas)],
                    stream,
                )?;
            }
            Ok(())
        })
    }

    /// Both rank partials are retained/published as BF16. Widen before the
    /// rank-ordered F32 add, then perform exactly one H128/svh egress.
    pub fn reduce_output(&self,add:&crate::Bf16F32Add<'_>,rows:usize,rank0:Buffer,rank1:Buffer,
        reduced:Buffer,svh:Buffer,output:Buffer,stream:*mut c_void)->Result<()> {
        self.native.rows(rows)?;
        if self.policy.side!=2 { return Err(DenseTrellisError::Invalid("K-split reduction side")); }
        reduced_egress(|| {
            // SAFETY: Bf16F32Add validates disjoint extents/devices; the caller
            // publishes peer input first and retains all owners through drain.
            unsafe { add.launch(rank0,rank1,reduced,rows*self.policy.output,stream)?; }
            Ok(reduced)
        },|sum|self.output(rows,sum,svh,output,stream))
    }

    /// Zero-waste step-header variant of [`Self::reduce_output`]: skips reading
    /// `rank0`/`rank1` past `step_header.live_rows` during the BF16->F32 add, validating the
    /// live output twin (presence & row capacity), configured output dtype, operand aliasing,
    /// device equality, and all 16 header bytes BEFORE launching either kernel. Fails closed
    /// when the live output twin is missing or undersized — never enqueuing the add or falling
    /// back to exact egress.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_output_live(&self,add:&crate::Bf16F32Add<'_>,rows:usize,rank0:Buffer,rank1:Buffer,
        reduced:Buffer,svh:Buffer,output:Buffer,step_header:Option<crate::DecodeStepHeaderDeviceRef>,
        stream:*mut c_void)->Result<()> {
        let Some(header) = step_header else {
            return self.reduce_output(add,rows,rank0,rank1,reduced,svh,output,stream);
        };
        if self.policy.side!=2 { return Err(DenseTrellisError::Invalid("K-split reduction side")); }
        let output_prog = self.native.validate_output_live("reduce_output_live", rows, reduced, svh, output, header)?;
        validate_step_header("reduce_output_live",header,rank0.device_id,&[rank0,rank1,reduced,svh,output])?;
        let live_rows_ptr = header.live_rows_ptr();
        reduced_egress(|| {
            // SAFETY: Bf16F32Add validates disjoint extents/devices and `header` was validated
            // above as a 16-byte aligned device `DecodeStepHeader` on `rank0.device_id`.
            unsafe { add.launch_live(rank0,rank1,reduced,rows,self.policy.output,live_rows_ptr,stream)?; }
            Ok(reduced)
        },|sum| {
            // SAFETY: `validate_output_live` verified `output_prog` capacity, configured output
            // dtype/extents, `[reduced, svh, output]` disjointness, device equality, and 16-byte
            // `header` non-overlap before either kernel was enqueued.
            unsafe {
                output_prog.launch(
                    &[sum.ptr, svh.ptr, output.ptr, live_rows_ptr.cast_mut().cast()],
                    &[Scalar::I32(rows as i32), Scalar::I32(self.native.ctas)],
                    stream,
                )?;
            }
            Ok(())
        })
    }
}
#[cfg(test)]
mod reduction_tests {
    use super::*;
    #[test]
    fn f32_reduce_precedes_exactly_one_egress_and_failure_never_narrows() {
        let order=std::cell::RefCell::new(Vec::new());
        reduced_egress(||{order.borrow_mut().push("F32 add");Ok(())},|_|{order.borrow_mut().push("BF16 egress");Ok(())}).unwrap();
        assert_eq!(*order.borrow(),["F32 add","BF16 egress"]);
        order.borrow_mut().clear();
        assert!(reduced_egress(||->Result<()>{Err(DenseTrellisError::Invalid("failed reduction"))},|_|{
            order.borrow_mut().push("BF16 egress");Ok(())}).is_err());
        assert!(order.borrow().is_empty());
    }
}

/// Package-owned grouped launch for projections sharing one activation and
/// geometry (Kimi KDA q/k/v/g). Each member keeps its own payload, suh/svh and
/// block scales; one input, core and output launch cover all members, and
/// each member's result is bitwise-equal to its standalone native launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupedPolicy { pub groups: usize, pub max_rows: usize,
    pub native: String, pub native_input: String, pub output_program: String }
impl GroupedPolicy {
    pub fn parse(value: &serde_json::Value) -> Result<Option<Self>> {
        let Some(grouped) = value.get("grouped") else { return Ok(None) };
        let integer = |key: &str| grouped[key].as_u64().and_then(|v| usize::try_from(v).ok())
            .ok_or(DenseTrellisError::Invalid("grouped integer"));
        let text = |key: &str| grouped[key].as_str().filter(|v| !v.is_empty())
            .map(|name| format!("dense_trellis_k6_{name}")).ok_or(DenseTrellisError::Invalid("grouped program"));
        let policy = Self { groups: integer("groups")?, max_rows: integer("max_rows")?,
            native: text("native_program")?, native_input: text("native_input")?, output_program: text("output_program")? };
        if policy.groups != GROUPS || policy.max_rows != 4096 {
            return Err(DenseTrellisError::Invalid("grouped groups/rows"));
        }
        Ok(Some(policy))
    }
}

impl GroupedPolicy {
    /// The grouped launch of the single policy matching this exact geometry, if any.
    pub fn from_package_geometry(programs: &Programs<'_>, input: usize, output: usize, side: usize,
        codebook: &str) -> Result<Option<Self>> {
        Self::from_package_geometry_bits(programs, input, output, side, 6, codebook)
    }

    pub fn from_package_geometry_bits(programs: &Programs<'_>, input: usize, output: usize, side: usize,
        bits: usize, codebook: &str) -> Result<Option<Self>> {
        let family = programs.family_metadata("dense_trellis_k6")?;
        let entries = family["row_policies"].as_array().ok_or(DenseTrellisError::Invalid("row-policy list"))?;
        let mut matches = entries.iter().filter(|p| p["input_features"].as_u64() == Some(input as u64)
            && p["output_features"].as_u64() == Some(output as u64)
            && p["sharded_side"].as_u64() == Some(side as u64) && p["codebook"].as_str() == Some(codebook)
            && p.get("bits").and_then(serde_json::Value::as_u64).unwrap_or(6) == bits as u64);
        let selected = matches.next().ok_or_else(|| DenseTrellisError::MissingGeometry {
            input, output, side, codebook: codebook.to_owned(), bits,
        })?;
        if matches.next().is_some() { return Err(DenseTrellisError::Invalid("duplicate row policy")); }
        Self::parse(selected)
    }
}

pub const GROUPS: usize = 4;
const GROUPED_INPUT: &[&str] = &["input", "q_suh", "k_suh", "v_suh", "g_suh", "q_rotated", "k_rotated",
    "v_rotated", "g_rotated", "q_input_block_scales", "k_input_block_scales", "v_input_block_scales",
    "g_input_block_scales"];
const GROUPED_CORE: &[&str] = &["rotated_inputs", "q_payload", "k_payload", "v_payload", "g_payload",
    "q_input_block_scales", "k_input_block_scales", "v_input_block_scales", "g_input_block_scales",
    "partial", "q_output", "k_output", "v_output", "g_output"];
const GROUPED_OUTPUT: &[&str] = &["q_input", "k_input", "v_input", "g_input", "q_svh", "k_svh", "v_svh",
    "g_svh", "q_output", "k_output", "v_output", "g_output"];

/// Minimum grouped scratch at `rows` live rows. Callers place each
/// member in a fixed quarter of the lane's (larger, merged) scratch owners, so
/// the pointer table and captured graphs never depend on live rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupedWorkspace {
    pub rotated: usize, pub pointer_table: usize, pub block_scales: usize,
    pub partial: usize, pub accumulator: usize,
}
impl GroupedWorkspace {
    pub fn new(input: usize, output: usize, rows: usize) -> Result<Self> {
        if !(1..=4096).contains(&rows) { return Err(DenseTrellisError::Invalid("grouped rows")); }
        let single = DenseTrellisGeometry { input, output, bits: 6, side: 1, rows,
            input_dtype: TrellisDType::Bf16, output_dtype: TrellisDType::Bf16 }.workspace()?;
        let times = |bytes: usize| bytes.checked_mul(GROUPS).ok_or(DenseTrellisError::Invalid("grouped overflow"));
        Ok(Self { rotated: times(single.rotated)?, pointer_table: GROUPS * 8,
            block_scales: times(single.block_scales)?, partial: times(single.partial)?,
            accumulator: times(single.accumulator)? })
    }
    /// Member `index`'s fixed quarter of a grouped owner.
    pub fn slice(buffer: Buffer, index: usize) -> Result<Buffer> {
        if index >= GROUPS || buffer.bytes % (GROUPS * 16) != 0 {
            return Err(DenseTrellisError::Invalid("grouped slice"));
        }
        let each = buffer.bytes / GROUPS;
        // SAFETY: offset stays inside the parent extent.
        Ok(Buffer { ptr: unsafe { buffer.ptr.cast::<u8>().add(index * each).cast() }, bytes: each, ..buffer })
    }
    /// Little-endian pointer table naming each member's rotated quarter.
    pub fn pointer_table(rotated: Buffer) -> Result<Vec<u8>> {
        (0..GROUPS).map(|i| Self::slice(rotated, i).map(|b| (b.ptr as u64).to_le_bytes()))
            .collect::<Result<Vec<_>>>().map(|v| v.concat())
    }
}

/// One member's resident storage (payload and its own calibration vectors).
#[derive(Debug, Clone, Copy)]
pub struct GroupedMember { pub payload: Buffer, pub suh: Buffer, pub svh: Buffer, pub output: Buffer }

struct GroupedLive<'a> {
    input: Program<'a>,
    core: Program<'a>,
    output: Program<'a>,
    max_rows: usize,
}

fn validate_grouped_live(base: [&ProgramSpec; 3], live: [&ProgramSpec; 3], splits: usize, n: usize) -> Result<()> {
    crate::validate_live_twin(base[0], live[0], &[])?;
    validate_live_core_spec(base[1], live[1])?;
    crate::validate_live_twin(base[2], live[2], &[])?;
    let live_rows = live[1].capacity_rows as usize;
    let expected_partial = GROUPS.checked_mul(live_rows)
        .and_then(|v| v.checked_mul(splits))
        .and_then(|v| v.checked_mul(n))
        .and_then(|v| v.checked_mul(4))
        .ok_or(DenseTrellisError::Invalid("grouped live trellis core scratch overflow"))?;
    if live[1].scratch.get("partial").copied() != Some(expected_partial as u64) {
        return Err(DenseTrellisError::Invalid("grouped live trellis core scratch"));
    }
    Ok(())
}

pub struct GroupedTrellis<'a> {
    input: Program<'a>, core: Program<'a>, output: Program<'a>,
    live: Option<GroupedLive<'a>>,
    policy: GroupedPolicy,
    k: usize, n: usize, bits: usize, ctas: i32,
    /// Bytes each member's payload operand must hold.
    payload_bytes: usize,
}
impl<'a> GroupedTrellis<'a> {
    /// Resolved before capture beside the member's standalone dispatch.
    pub fn load(programs: &'a Programs<'a>, base: &DenseTrellisPolicy, grouped: &GroupedPolicy) -> Result<Self> {
        base.validate()?;
        let (k, n) = (base.input, base.output);
        let [input, core, output] = [&grouped.native_input, &grouped.native, &grouped.output_program]
            .map(|name| programs.spec(name));
        let (input, core, output) = (input?, core?, output?);
        let splits = k.div_ceil(1024);
        let tail = if fitq_codebook(&base.codebook, base.bits) {
            check_fitq_abi(&programs.spec(&base.native)?.geometry, &core.geometry)?;
            require_fitq_abi(&core.geometry)?;
            4 * n
        } else { 0 };
        validate_input_k_order(&input.geometry, &base.codebook, base.bits)?;
        let capacity = grouped.max_rows as u32;
        if base.side != 1 || [input, core, output].iter().any(|spec| spec.capacity_rows != capacity
            || spec.geometry["max_rows"].as_u64() != Some(capacity as u64)
            || spec.geometry["groups"].as_u64() != Some(GROUPS as u64))
            || input.scalar_kinds != b"ii" || core.scalar_kinds != b"iii" || output.scalar_kinds != b"ii"
            || !input.scratch.is_empty() || !output.scratch.is_empty()
            || input.geometry["features"].as_u64() != Some(k as u64) || input.geometry["input_dtype"].as_str() != Some("bf16")
            || !matching_rotated_dtype(&input.geometry, &core.geometry)
            || output.geometry["features"].as_u64() != Some(n as u64) || output.geometry["output_dtype"].as_str() != Some("bf16")
            || core.geometry["codebook"].as_str() != Some(base.codebook.as_str())
            || [("abi_version", 1), ("input_features", k), ("output_features", n), ("bits", base.bits), ("sharded_side", 1),
                ("rotation_count", GROUPS), ("split_k_blocks", 8), ("splits", splits), ("ctas_per_sm", 4)]
                .iter().any(|&(key, value)| core.geometry[key].as_u64() != Some(value as u64))
            || core.scratch.get("partial").copied() != Some((GROUPS * grouped.max_rows * splits * n * 4) as u64) {
            return Err(DenseTrellisError::Invalid("grouped manifest geometry/ABI"));
        }
        parse_decode_route_thresholds(core)?;
        let input_live_name = crate::live_program_name(&grouped.native_input);
        let core_live_name = crate::live_program_name(&grouped.native);
        let output_live_name = crate::live_program_name(&grouped.output_program);
        let live = match (
            programs.spec_optional(&input_live_name)?,
            programs.spec_optional(&core_live_name)?,
            programs.spec_optional(&output_live_name)?,
        ) {
            (_, None, _) => None,
            (Some(in_spec), Some(core_spec), Some(out_spec)) => {
                validate_grouped_live([input, core, output], [in_spec, core_spec, out_spec], splits, n)?;
                Some(GroupedLive {
                    input: programs.program(&input_live_name, &with_live_pointer(GROUPED_INPUT))?,
                    core: programs.program(&core_live_name, &with_live_pointer(GROUPED_CORE))?,
                    output: programs.program(&output_live_name, &with_live_pointer(GROUPED_OUTPUT))?,
                    max_rows: core_spec.capacity_rows as usize,
                })
            }
            (_, Some(_), _) => {
                return Err(DenseTrellisError::Invalid("grouped live trellis core without its input/output twin"));
            }
        };
        let ctas = programs.library().sm_count()?.checked_mul(4)
            .and_then(|v| i32::try_from(v).ok()).filter(|&v| v > 0)
            .ok_or(DenseTrellisError::Invalid("runtime SM count"))?;
        Ok(Self { input: programs.program(&grouped.native_input, GROUPED_INPUT)?,
            core: programs.program(&grouped.native, GROUPED_CORE)?,
            output: programs.program(&grouped.output_program, GROUPED_OUTPUT)?,
            live, policy: grouped.clone(), k, n, bits: base.bits, ctas,
            // A FITQ member's payload is its tiles followed by its native row scales.
            payload_bytes: (k / 16) * (n / 16) * tile_bytes(base.bits).ok_or(DenseTrellisError::Invalid("grouped tile width"))? + tail })
    }

    pub fn bits(&self) -> usize { self.bits }

    pub fn geometry(&self) -> (usize, usize) { (self.k, self.n) }

    /// Whether the `_g4_live` twin chain (input, core, output) is bound.
    pub fn has_live(&self) -> bool { self.live.is_some() }

    /// Whether the `_g4_live` twin chain covers `rows` under public admission
    /// ([`TRELLIS_LIVE_WIDE_ADMITTED`]).
    pub fn live_covers(&self, rows: usize) -> bool {
        self.live_covers_with_wide(rows, TRELLIS_LIVE_WIDE_ADMITTED)
    }

    /// Whether the `_g4_live` twin chain covers `rows` with Option A2-a two-stripe execution
    /// enabled (up to 128 when `live.max_rows == 64`, capped at `live.max_rows` for narrow twins).
    pub fn live_covers_striped(&self, rows: usize) -> bool {
        self.live_covers_with_wide(rows, true)
    }

    fn live_covers_with_wide(&self, rows: usize, allow_striped: bool) -> bool {
        self.live.as_ref().is_some_and(|live| {
            rows > 0
                && rows <= unfused_live_max_bucket(live.max_rows, allow_striped)
                && live.input.spec().capacity_rows as usize >= rows
                && live.output.spec().capacity_rows as usize >= rows
        })
    }

    /// Names of missing `_g4_live` twins needed to cover `rows`, or empty when covered.
    pub fn missing_live(&self, rows: usize) -> Vec<String> {
        self.missing_live_with_wide(rows, TRELLIS_LIVE_WIDE_ADMITTED)
    }

    /// Like [`Self::missing_live`], with Option A2-a two-stripe admission up to 128 enabled.
    pub fn missing_live_striped(&self, rows: usize) -> Vec<String> {
        self.missing_live_with_wide(rows, true)
    }

    fn missing_live_with_wide(&self, rows: usize, allow_striped: bool) -> Vec<String> {
        if self.live_covers_with_wide(rows, allow_striped) {
            return Vec::new();
        }
        if self.live.is_some() {
            return vec![crate::live_program_name(&self.policy.native)];
        }
        vec![
            crate::live_program_name(&self.policy.native_input),
            crate::live_program_name(&self.policy.native),
            crate::live_program_name(&self.policy.output_program),
        ]
    }

    /// Sorted unique decode route thresholds below `max_rows` declared by the grouped core,
    /// plus `TRELLIS_LIVE_MAX_ROWS` (64) when `max_rows > 64` so `1..=64` stays single-stripe
    /// and wide ladders omitting `64` fail closed.
    pub fn decode_route_thresholds(&self, max_rows: usize) -> Result<Vec<usize>> {
        let mut edges: Vec<usize> = parse_decode_route_thresholds(self.core.spec())?
            .into_iter()
            .filter(|&e| e < max_rows)
            .collect();
        if max_rows > TRELLIS_LIVE_MAX_ROWS {
            edges.push(TRELLIS_LIVE_MAX_ROWS);
        }
        edges.sort_unstable();
        edges.dedup();
        Ok(edges)
    }

    /// Input H128 (per-member suh), grouped core, then per-member svh egress.
    /// `pointer_table` must already hold [`GroupedWorkspace::pointer_table`] of
    /// `rotated`; rotated, scales and accumulator are used by fixed quarters.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(&self, rows: usize, input: Buffer, members: [GroupedMember; GROUPS],
        rotated: Buffer, pointer_table: Buffer, scales: Buffer, partial: Buffer, accumulator: Buffer,
        stream: *mut c_void) -> Result<()> {
        let (k, n) = (self.k, self.n);
        let w = GroupedWorkspace::new(k, n, rows)?;
        let mut checked = vec![("input", input, rows*k*2), ("rotated", rotated, w.rotated), ("pointer_table", pointer_table, w.pointer_table),
            ("scales", scales, w.block_scales), ("partial", partial, w.partial), ("accumulator", accumulator, w.accumulator)];
        for m in &members {
            checked.extend([("member payload", m.payload, self.payload_bytes), ("member suh", m.suh, k*2),
                ("member svh", m.svh, n*2), ("member output", m.output, rows*n*2)]);
        }
        buffers("grouped", &checked)?;
        disjoint(&checked.iter().map(|(_, b, _)| *b).collect::<Vec<_>>())?;
        let quarters = |buffer: Buffer, need: usize| -> Result<Vec<Buffer>> {
            let parts = (0..GROUPS).map(|i| GroupedWorkspace::slice(buffer, i)).collect::<Result<Vec<_>>>()?;
            if parts[0].bytes < need { return Err(DenseTrellisError::Invalid("grouped quarter extent")); }
            Ok(parts)
        };
        let rot = quarters(rotated, rows*k*2)?;
        let sc = quarters(scales, k/128*2)?;
        let acc = quarters(accumulator, rows*n*4)?;
        let scalars = [Scalar::I32(rows as i32), Scalar::I32(self.ctas)];
        // SAFETY: every member extent, device, alignment and nonaliasing is
        // checked above; quarters are fixed offsets inside checked owners. The
        // caller retains all storage and the table through completion/replay.
        unsafe {
            let mut p = vec![input.ptr];
            p.extend(members.iter().map(|m| m.suh.ptr));
            p.extend(rot.iter().map(|b| b.ptr));
            p.extend(sc.iter().map(|b| b.ptr));
            self.input.launch(&p, &scalars, stream)?;
            let mut p = vec![pointer_table.ptr];
            p.extend(members.iter().map(|m| m.payload.ptr));
            p.extend(sc.iter().map(|b| b.ptr));
            p.push(partial.ptr);
            p.extend(acc.iter().map(|b| b.ptr));
            self.core.launch(&p, &[Scalar::I32(rows as i32), Scalar::I32(0), Scalar::I32(self.ctas)], stream)?;
            let mut p = acc.iter().map(|b| b.ptr).collect::<Vec<_>>();
            p.extend(members.iter().map(|m| m.svh.ptr));
            p.extend(members.iter().map(|m| m.output.ptr));
            self.output.launch(&p, &scalars, stream)?;
        }
        Ok(())
    }

    /// Zero-waste step-header variant of [`Self::launch`].
    ///
    /// - `step_header == None`: delegates to exact-row [`Self::launch`].
    /// - `step_header == Some(header)` with `rows <= 64`: launches single-stripe `_g4_live`
    ///   input -> core -> output with `&header.live_rows` (+0).
    /// - `step_header == Some(header)` with `65 <= rows <= 128` (requiring `live.max_rows == 64`):
    ///   executes Option A2-a two-stripe (`64 + (rows - 64)`) over the existing 64-row `_g4_live`
    ///   twins, reusing `rotated` quarters, `pointer_table`, `scales` quarters, and group-major
    ///   `partial` on the same stream with `input_hi = input + 64*K*2` and per-quarter
    ///   `acc_hi[g] = acc[g] + 64*N*4`, followed by a single `live.output` launch over `rows`.
    /// - Fails closed before launching any stripe on unbound/narrow twins, `rows > 128`, device
    ///   mismatch, or 16-byte header overlap against any operand.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_live(&self, rows: usize, input: Buffer, members: [GroupedMember; GROUPS],
        rotated: Buffer, pointer_table: Buffer, scales: Buffer, partial: Buffer, accumulator: Buffer,
        step_header: Option<crate::DecodeStepHeaderDeviceRef>, stream: *mut c_void) -> Result<()> {
        let Some(header) = step_header else {
            return self.launch(rows, input, members, rotated, pointer_table, scales, partial, accumulator, stream);
        };
        let live = self.live.as_ref()
            .filter(|live| {
                rows > 0
                    && rows <= unfused_live_max_bucket(live.max_rows, true)
                    && live.input.spec().capacity_rows as usize >= rows
                    && live.output.spec().capacity_rows as usize >= rows
            })
            .ok_or(DenseTrellisError::Invalid("grouped live trellis program unavailable for bucket rows"))?;
        let (k, n) = (self.k, self.n);
        let w = GroupedWorkspace::new(k, n, rows)?;
        let mut checked = vec![("input", input, rows*k*2), ("rotated", rotated, w.rotated), ("pointer_table", pointer_table, w.pointer_table),
            ("scales", scales, w.block_scales), ("partial", partial, w.partial), ("accumulator", accumulator, w.accumulator)];
        for m in &members {
            checked.extend([("member payload", m.payload, self.payload_bytes), ("member suh", m.suh, k*2),
                ("member svh", m.svh, n*2), ("member output", m.output, rows*n*2)]);
        }
        buffers("grouped_live", &checked)?;
        let bufs: Vec<Buffer> = checked.iter().map(|(_, b, _)| *b).collect();
        disjoint(&bufs)?;
        validate_step_header("grouped_live", header, input.device_id, &bufs)?;
        let quarters = |buffer: Buffer, need: usize| -> Result<Vec<Buffer>> {
            let parts = (0..GROUPS).map(|i| GroupedWorkspace::slice(buffer, i)).collect::<Result<Vec<_>>>()?;
            if parts[0].bytes < need { return Err(DenseTrellisError::Invalid("grouped quarter extent")); }
            Ok(parts)
        };
        let rot = quarters(rotated, rows*k*2)?;
        let sc = quarters(scales, k/128*2)?;
        let acc = quarters(accumulator, rows*n*4)?;
        let live_lo: *mut c_void = header.live_rows_ptr().cast_mut().cast();
        if rows <= TRELLIS_LIVE_MAX_ROWS {
            let scalars = [Scalar::I32(rows as i32), Scalar::I32(self.ctas)];
            // SAFETY: every member extent, device, alignment, nonaliasing, and 16-byte `header`
            // are checked above; quarters are fixed offsets inside checked owners.
            unsafe {
                let mut p = vec![input.ptr];
                p.extend(members.iter().map(|m| m.suh.ptr));
                p.extend(rot.iter().map(|b| b.ptr));
                p.extend(sc.iter().map(|b| b.ptr));
                p.push(live_lo);
                live.input.launch(&p, &scalars, stream)?;
                let mut p = vec![pointer_table.ptr];
                p.extend(members.iter().map(|m| m.payload.ptr));
                p.extend(sc.iter().map(|b| b.ptr));
                p.push(partial.ptr);
                p.extend(acc.iter().map(|b| b.ptr));
                p.push(live_lo);
                live.core.launch(&p, &[Scalar::I32(rows as i32), Scalar::I32(0), Scalar::I32(self.ctas)], stream)?;
                let mut p = acc.iter().map(|b| b.ptr).collect::<Vec<_>>();
                p.extend(members.iter().map(|m| m.svh.ptr));
                p.extend(members.iter().map(|m| m.output.ptr));
                p.push(live_lo);
                live.output.launch(&p, &scalars, stream)?;
            }
            return Ok(());
        }
        // Multi-stripe grouped execution: `live.max_rows == 64` and `65 <= rows <= 512`.
        debug_assert_eq!(live.max_rows, TRELLIS_LIVE_MAX_ROWS);
        debug_assert!(rows <= TRELLIS_LIVE_STRIPED_MAX_ROWS);
        let stripe_count = rows.div_ceil(TRELLIS_LIVE_MAX_ROWS);
        let mut stripe_ptrs = Vec::with_capacity(stripe_count);
        for stripe in 0..stripe_count {
            let ptr = header
                .stripe_live_rows_ptr(stripe)
                .map_err(|_| DenseTrellisError::Invalid("decode step header too small for grouped striped live launch"))?;
            stripe_ptrs.push(ptr.cast_mut().cast::<c_void>());
        }
        // SAFETY: all operands, quarters, and header stripe slots validated above; stripes
        // serialize on `stream` so `rot[0..4]`, `pointer_table`, `sc[0..4]`, and group-major
        // `partial` never alias.
        unsafe {
            for (stripe, live_ptr) in stripe_ptrs.into_iter().enumerate() {
                let first = stripe * TRELLIS_LIVE_MAX_ROWS;
                let count = TRELLIS_LIVE_MAX_ROWS.min(rows - first);
                let input_offset = first
                    .checked_mul(k)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or(DenseTrellisError::Invalid("grouped striped input offset overflow"))?;
                let acc_offset = first
                    .checked_mul(n)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or(DenseTrellisError::Invalid("grouped striped accumulator offset overflow"))?;
                let x_ptr = input.ptr.cast::<u8>().wrapping_add(input_offset).cast::<c_void>();
                let acc_ptrs: Vec<*mut c_void> = acc
                    .iter()
                    .map(|b| b.ptr.cast::<u8>().wrapping_add(acc_offset).cast::<c_void>())
                    .collect();
                let mut p = vec![x_ptr];
                p.extend(members.iter().map(|m| m.suh.ptr));
                p.extend(rot.iter().map(|b| b.ptr));
                p.extend(sc.iter().map(|b| b.ptr));
                p.push(live_ptr);
                live.input.launch(&p, &[Scalar::I32(count as i32), Scalar::I32(self.ctas)], stream)?;
                let mut p = vec![pointer_table.ptr];
                p.extend(members.iter().map(|m| m.payload.ptr));
                p.extend(sc.iter().map(|b| b.ptr));
                p.push(partial.ptr);
                p.extend(acc_ptrs);
                p.push(live_ptr);
                live.core.launch(&p, &[Scalar::I32(count as i32), Scalar::I32(0), Scalar::I32(self.ctas)], stream)?;
            }

            // Single egress over full `rows` with `&header.live_rows` (+0)
            let mut p = acc.iter().map(|b| b.ptr).collect::<Vec<_>>();
            p.extend(members.iter().map(|m| m.svh.ptr));
            p.extend(members.iter().map(|m| m.output.ptr));
            p.push(live_lo);
            live.output.launch(&p, &[Scalar::I32(rows as i32), Scalar::I32(self.ctas)], stream)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod grouped_tests {
    use super::*;
    #[test]
    fn grouped_policy_and_workspace_use_fixed_capacity_slices() {
        let value = serde_json::json!({"grouped":{"groups":4,"max_rows":4096,"native_program":"trellis_kda_qkvg_tp2_mcg_g4",
            "native_input":"trellis_input_k7168_bf16_g4","output_program":"trellis_output_n6144_bf16_g4"}});
        let p = GroupedPolicy::parse(&value).unwrap().unwrap();
        assert_eq!(p.native, "dense_trellis_k6_trellis_kda_qkvg_tp2_mcg_g4");
        assert!(GroupedPolicy::parse(&serde_json::json!({})).unwrap().is_none());
        for (key, bad) in [("groups", 2), ("max_rows", 64)] {
            let mut v = value.clone(); v["grouped"][key] = serde_json::json!(bad);
            assert!(GroupedPolicy::parse(&v).is_err(), "{key}");
        }
        let w = GroupedWorkspace::new(7168, 6144, 63).unwrap();
        assert_eq!((w.rotated, w.pointer_table, w.block_scales, w.partial, w.accumulator),
            (4*63*7168*2, 32, 4*56*2, 4*63*7*6144*4, 4*63*6144*4));
        assert!(GroupedWorkspace::new(7168, 6144, 4097).is_err());
        assert_eq!(GroupedWorkspace::new(7168,6144,4096).unwrap().partial,4*129*7*6144*4);
        let b = Buffer { ptr: 0x10000 as *mut c_void, bytes: w.rotated, device_id: 0, flags: 0 };
        let s = GroupedWorkspace::slice(b, 3).unwrap();
        assert_eq!((s.ptr as usize, s.bytes), (0x10000 + 3*63*7168*2, 63*7168*2));
        assert!(GroupedWorkspace::slice(b, 4).is_err());
        assert!(GroupedWorkspace::slice(Buffer { bytes: 72, ..b }, 0).is_err());
        let table = GroupedWorkspace::pointer_table(b).unwrap();
        assert_eq!(table.len(), 32);
        assert_eq!(u64::from_le_bytes(table[..8].try_into().unwrap()), 0x10000);
        assert_eq!(u64::from_le_bytes(table[24..].try_into().unwrap()), (0x10000 + 3*63*7168*2) as u64);
    }

    #[test]
    fn grouped_live_twins_validate_abi_thresholds_and_launch_uniformly_across_1_to_64() {
        use serde_json::json;
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.configure_memory(&library, 0, 1 << 30).unwrap();
        fixture.immediate_copies(&library).unwrap();

        let (k, n) = (128usize, 256usize);
        let ptrs = |names: &[&str], live: bool| names.iter().copied()
            .chain(live.then_some("live_rows_ptr"))
            .map(|p| json!({"name": p})).collect::<Vec<_>>();
        let geom = |mut g: serde_json::Value, live: bool| {
            if g["codebook"].as_str().is_some_and(|book| book.starts_with("fitq_")) { g["fitq_abi"] = 1.into(); }
            if live { g["live_rows"] = json!(true); }
            g
        };

        for (bits, codebook) in [(6usize, "mcg"), (6, "mul1"), (8, "mcg"), (8, "mul1")] {
            let suffix = if bits == 8 { "_k8" } else { "" };
            let in_name = format!("dense_trellis_k6_trellis_input_k{k}_bf16_g4");
            let core_name = format!("dense_trellis_k6_trellis_kda_qkvg_tp2_{codebook}{suffix}_g4");
            let out_name = format!("dense_trellis_k6_trellis_output_n{n}_bf16_g4");
            let mk_in = |live: bool| json!({
                "name": if live { format!("{in_name}_live") } else { in_name.clone() },
                "capacity_rows": 4096,
                "pointers": ptrs(GROUPED_INPUT, live),
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": geom(json!({
                    "features": k, "input_dtype": "bf16", "output_dtype": "bf16",
                    "max_rows": 4096, "groups": GROUPS,
                }), live),
            });
            let mk_core = |live: bool, rows: usize, thresholds: serde_json::Value| json!({
                "name": if live { format!("{core_name}_live") } else { core_name.clone() },
                "capacity_rows": rows,
                "pointers": ptrs(GROUPED_CORE, live),
                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": GROUPS * rows * n * 4},
                "geometry": geom(json!({
                    "abi_version": 1, "input_features": k, "output_features": n,
                    "bits": bits, "codebook": codebook, "sharded_side": 1,
                    "rotation_count": GROUPS, "max_rows": rows, "groups": GROUPS,
                    "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16",
                    "ctas_per_sm": 4, "exact_row_cap": 129,
                    "decode_route_thresholds": thresholds,
                }), live),
            });
            let mk_out = |live: bool| json!({
                "name": if live { format!("{out_name}_live") } else { out_name.clone() },
                "capacity_rows": 4096,
                "pointers": ptrs(GROUPED_OUTPUT, live),
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": geom(json!({
                    "features": n, "output_dtype": "bf16",
                    "max_rows": 4096, "groups": GROUPS,
                }), live),
            });

            let base_policy = DenseTrellisPolicy {
                shape: "kda_qkvg_tp2".into(), input: k, output: n, side: 1, bits,
                codebook: codebook.into(), native: format!("dense_trellis_k6_core_{codebook}{suffix}"),
                native_input: format!("dense_trellis_k6_in_{k}"),
                output_program: format!("dense_trellis_k6_out_{n}"),
                fused_program: None, fused_f32_program: None, a8_program: None, a8_decode: None,
            };
            let grouped_policy = GroupedPolicy {
                groups: GROUPS, max_rows: 4096,
                native: core_name.clone(), native_input: in_name.clone(), output_program: out_name.clone(),
            };

            // 1. Base-only package (no _g4_live): loads cleanly, has_live()==false, missing_live names all 3.
            let base_entries = vec![mk_in(false), mk_core(false, 4096, json!([16, 32, 48])), mk_out(false)];
            fixture.register_programs(&library, &base_entries).unwrap();
            let programs = library.programs().unwrap().with_manifest_value(json!({"programs": base_entries})).unwrap();
            let g_base = GroupedTrellis::load(&programs, &base_policy, &grouped_policy).unwrap();
            assert!(!g_base.has_live() && !g_base.live_covers(8));
            assert_eq!(g_base.missing_live(8), vec![
                format!("{in_name}_live"), format!("{core_name}_live"), format!("{out_name}_live"),
            ]);
            assert_eq!(g_base.decode_route_thresholds(64).unwrap(), vec![16, 32, 48]);
            assert_eq!(g_base.decode_route_thresholds(32).unwrap(), vec![16]);

            // 2. Partial package (core_live without input_live or output_live): fails closed.
            for partial in [
                vec![mk_in(false), mk_core(false, 4096, json!([16, 32, 48])), mk_out(false), mk_core(true, 64, json!([16, 32, 48])), mk_out(true)],
                vec![mk_in(false), mk_core(false, 4096, json!([16, 32, 48])), mk_out(false), mk_in(true), mk_core(true, 64, json!([16, 32, 48]))],
            ] {
                fixture.register_programs(&library, &partial).unwrap();
                let programs = library.programs().unwrap().with_manifest_value(json!({"programs": partial})).unwrap();
                let err = GroupedTrellis::load(&programs, &base_policy, &grouped_policy).err().unwrap();
                assert!(matches!(err, DenseTrellisError::Invalid("grouped live trellis core without its input/output twin")), "{err}");
            }

            // 3. Mismatched thresholds, bad capacity > 64, or wrong scratch on core_live: fail closed.
            let bad_thr = vec![mk_in(false), mk_core(false, 4096, json!([16, 32, 48])), mk_out(false),
                mk_in(true), mk_core(true, 64, json!([8, 32, 48])), mk_out(true)];
            fixture.register_programs(&library, &bad_thr).unwrap();
            let programs = library.programs().unwrap().with_manifest_value(json!({"programs": bad_thr})).unwrap();
            assert!(GroupedTrellis::load(&programs, &base_policy, &grouped_policy).is_err());

            let bad_cap = vec![mk_in(false), mk_core(false, 4096, json!([16, 32, 48])), mk_out(false),
                mk_in(true), mk_core(true, 128, json!([16, 32, 48])), mk_out(true)];
            fixture.register_programs(&library, &bad_cap).unwrap();
            let programs = library.programs().unwrap().with_manifest_value(json!({"programs": bad_cap})).unwrap();
            assert!(GroupedTrellis::load(&programs, &base_policy, &grouped_policy).is_err());

            let mut bad_scratch_core = mk_core(true, 64, json!([16, 32, 48]));
            bad_scratch_core["scratch_bytes_at_capacity"]["partial"] = json!(1234);
            let bad_scratch = vec![mk_in(false), mk_core(false, 4096, json!([16, 32, 48])), mk_out(false),
                mk_in(true), bad_scratch_core, mk_out(true)];
            fixture.register_programs(&library, &bad_scratch).unwrap();
            let programs = library.programs().unwrap().with_manifest_value(json!({"programs": bad_scratch})).unwrap();
            assert!(GroupedTrellis::load(&programs, &base_policy, &grouped_policy).is_err());

            // 4. Full valid _g4_live package: loads cleanly, covers 1..=64, rejects >64 and unaligned ptr,
            //    dispatches live input->core->output on non-null and exact input->core->output on null.
            let full = vec![mk_in(false), mk_core(false, 4096, json!([16, 32, 48])), mk_out(false),
                mk_in(true), mk_core(true, 64, json!([16, 32, 48])), mk_out(true)];
            fixture.register_programs(&library, &full).unwrap();
            for (idx, tag) in [b'I', b'C', b'O', b'i', b'c', b'o'].into_iter().enumerate() {
                fixture.register_reply(&library, idx as u32, 7, tag).unwrap();
            }
            let programs = library.programs().unwrap().with_manifest_value(json!({"programs": full})).unwrap();
            let g = GroupedTrellis::load(&programs, &base_policy, &grouped_policy).unwrap();
            assert!(g.has_live());
            assert_eq!(g.decode_route_thresholds(64).unwrap(), vec![16, 32, 48]);
            assert_eq!(g.decode_route_thresholds(128).unwrap(), vec![16, 32, 48, 64]);
            for bucket in [1usize, 4, 8, 16, 32, 48, 64] {
                assert!(g.live_covers(bucket), "bits={bits} {codebook} bucket={bucket}");
                assert!(g.missing_live(bucket).is_empty());
                assert!(g.live_covers_striped(bucket));
                assert!(g.missing_live_striped(bucket).is_empty());
            }
            // Phase 2 public wide admission covers 65..=128 via Option A2-a two-stripe 64+64 and rejects 0 / 129.
            assert!(TRELLIS_LIVE_WIDE_ADMITTED);
            for bucket in [65usize, 80, 96, 128, 256, 512] {
                assert!(g.live_covers(bucket), "bits={bits} {codebook} public bucket={bucket}");
                assert!(g.missing_live(bucket).is_empty());
                assert!(g.live_covers_striped(bucket), "bits={bits} {codebook} striped bucket={bucket}");
                assert!(g.missing_live_striped(bucket).is_empty());
            }
            assert!(!g.live_covers(0) && !g.live_covers(513));
            assert_eq!(g.missing_live(513), vec![format!("{core_name}_live")]);
            assert!(!g.live_covers_striped(0) && !g.live_covers_striped(513));
            assert_eq!(g.missing_live_striped(513), vec![format!("{core_name}_live")]);

            // Allocate real 16B-aligned host backing buffers (initialized with ready word `7` at offset 0
            // and at stripe-2 input offset `64 * k * 2`) because `cuteafd_dsv4_program_launch` in the CPU
            // fixture validates `*(u32*)ptrs[0] == 7`.
            let cap = 129usize;
            let w = GroupedWorkspace::new(k, n, cap).unwrap();
            let mut backing: Vec<Vec<u128>> = Vec::new();
            let mut next_buf = |bytes: usize, extra_ready_byte: Option<usize>| -> Buffer {
                let words = bytes.div_ceil(16).max(1);
                let mut v = vec![0u128; words];
                // Fill first u32 with ready word 7 (and each quarter's start with 7 for grouped slices).
                v[0] = 7u128;
                if let Some(off) = extra_ready_byte {
                    v[off / 16] = 7u128;
                }
                let byte_len = words * 16;
                if byte_len % (GROUPS * 16) == 0 {
                    let q_words = words / GROUPS;
                    for q in 0..GROUPS {
                        v[q * q_words] = 7u128;
                    }
                }
                let ptr = v.as_mut_ptr().cast::<c_void>();
                backing.push(v);
                Buffer { ptr, bytes: byte_len, device_id: 0, flags: 0 }
            };
            let align_group = |bytes: usize| bytes.div_ceil(GROUPS * 16) * (GROUPS * 16);
            // Seed stripe-2 input base (`64 * k * 2`) with ready word `7` for fixture check.
            let input_buf = next_buf(cap * k * 2, Some(64 * k * 2));
            let rotated = next_buf(align_group(w.rotated), None);
            let table = next_buf(w.pointer_table, None);
            let scales = next_buf(align_group(w.block_scales), None);
            let partial = next_buf(w.partial, None);
            let accumulator = next_buf(align_group(w.accumulator), None);
            let members = std::array::from_fn(|_| GroupedMember {
                payload: next_buf(k * n * bits / 8, None),
                suh: next_buf(k * 2, None),
                svh: next_buf(n * 2, None),
                output: next_buf(cap * n * 2, None),
            });
            let header_buf = next_buf(16, None);
            let step_header = crate::DecodeStepHeaderDeviceRef::from_buffer(header_buf).unwrap();
            let wrong_dev_header = crate::DecodeStepHeaderDeviceRef::from_buffer(
                Buffer { device_id: 1, ..header_buf },
            ).unwrap();

            // 1..=64 launches single-stripe `ico` on Some(header) and `ICO` on None.
            for bucket in [1usize, 4, 8, 16, 32, 48, 64] {
                fixture.record_program_launches(&library).unwrap();
                let before = fixture.events().unwrap().len();
                g.launch_live(bucket, input_buf, members, rotated, table, scales, partial, accumulator,
                    Some(step_header), std::ptr::null_mut()).unwrap();
                let got: String = fixture.events().unwrap()[before..].chars()
                    .filter(|c| matches!(c, 'I'|'C'|'O'|'i'|'c'|'o')).collect();
                assert_eq!(got, "ico", "bits={bits} {codebook} bucket={bucket}");
                let launches = fixture.program_launches(&library).unwrap();
                assert_eq!(launches.len(), 3);
                assert_eq!(launches[0].ptrs[0], input_buf.ptr as usize);
                assert_eq!(*launches[0].ptrs.last().unwrap(), step_header.live_rows_ptr() as usize);
                assert_eq!(launches[0].scalars[0], bucket as u64);
                assert_eq!(launches[1].scalars[0], bucket as u64);
                assert_eq!(launches[2].scalars[0], bucket as u64);

                let before = fixture.events().unwrap().len();
                g.launch_live(bucket, input_buf, members, rotated, table, scales, partial, accumulator,
                    None, std::ptr::null_mut()).unwrap();
                let got: String = fixture.events().unwrap()[before..].chars()
                    .filter(|c| matches!(c, 'I'|'C'|'O'|'i'|'c'|'o')).collect();
                assert_eq!(got, "ICO", "bits={bits} {codebook} bucket={bucket} None");
            }

            // 65..=128 launches Option A2-a two-stripe `icico` with exact pointer offsets and scalars.
            let acc_quarters: Vec<usize> = (0..GROUPS)
                .map(|q| GroupedWorkspace::slice(accumulator, q).unwrap().ptr as usize)
                .collect();
            let rot_quarters: Vec<usize> = (0..GROUPS)
                .map(|q| GroupedWorkspace::slice(rotated, q).unwrap().ptr as usize)
                .collect();
            for bucket in [65usize, 80, 96, 128] {
                fixture.record_program_launches(&library).unwrap();
                let before = fixture.events().unwrap().len();
                g.launch_live(bucket, input_buf, members, rotated, table, scales, partial, accumulator,
                    Some(step_header), std::ptr::null_mut()).unwrap();
                let got: String = fixture.events().unwrap()[before..].chars()
                    .filter(|c| matches!(c, 'I'|'C'|'O'|'i'|'c'|'o')).collect();
                assert_eq!(got, "icico", "bits={bits} {codebook} wide bucket={bucket}");
                let launches = fixture.program_launches(&library).unwrap();
                assert_eq!(launches.len(), 5);
                let s2 = (bucket - 64) as u64;
                // Stripe 1 input: input+0, rot[0..4], hdr+0, scalar=64
                assert_eq!(launches[0].ptrs[0], input_buf.ptr as usize);
                assert_eq!(&launches[0].ptrs[5..9], &rot_quarters[..]);
                assert_eq!(*launches[0].ptrs.last().unwrap(), step_header.live_rows_ptr() as usize);
                assert_eq!(launches[0].scalars[0], 64);
                // Stripe 1 core: table, partial+0, acc[0..4], hdr+0, scalar=64
                assert_eq!(launches[1].ptrs[0], table.ptr as usize);
                assert_eq!(launches[1].ptrs[9], partial.ptr as usize);
                assert_eq!(&launches[1].ptrs[10..14], &acc_quarters[..]);
                assert_eq!(*launches[1].ptrs.last().unwrap(), step_header.live_rows_ptr() as usize);
                assert_eq!(launches[1].scalars[0], 64);
                // Stripe 2 input: input+64*K*2, SAME rot[0..4], hdr+12, scalar=bucket-64
                assert_eq!(launches[2].ptrs[0], input_buf.ptr as usize + 64 * k * 2);
                assert_eq!(&launches[2].ptrs[5..9], &rot_quarters[..]);
                assert_eq!(*launches[2].ptrs.last().unwrap(), step_header.stripe2_live_rows_ptr() as usize);
                assert_eq!(launches[2].scalars[0], s2);
                // Stripe 2 core: SAME table, SAME partial+0, acc[g]+64*N*4, hdr+12, scalar=bucket-64
                let expected_acc_hi: Vec<usize> = acc_quarters.iter().map(|&a| a + 64 * n * 4).collect();
                assert_eq!(launches[3].ptrs[0], table.ptr as usize);
                assert_eq!(launches[3].ptrs[9], partial.ptr as usize);
                assert_eq!(&launches[3].ptrs[10..14], &expected_acc_hi[..]);
                assert_eq!(*launches[3].ptrs.last().unwrap(), step_header.stripe2_live_rows_ptr() as usize);
                assert_eq!(launches[3].scalars[0], s2);
                // Single output over full `bucket` with acc[0..4] and hdr+0
                assert_eq!(&launches[4].ptrs[0..4], &acc_quarters[..]);
                assert_eq!(*launches[4].ptrs.last().unwrap(), step_header.live_rows_ptr() as usize);
                assert_eq!(launches[4].scalars[0], bucket as u64);
            }

            // Fail closed on wrong-device header, 16-byte header overlap (incl. egress member output/svh),
            // rows == 129, narrow 32-row twin above 32, and absent _g4_live — with zero kernels launched.
            let before = fixture.events().unwrap().len();
            assert!(matches!(
                g.launch_live(96, input_buf, members, rotated, table, scales, partial, accumulator,
                    Some(wrong_dev_header), std::ptr::null_mut()),
                Err(DenseTrellisError::Buffer { operand: "decode_step_header", reason: "device mismatch", .. })
            ));
            assert_eq!(fixture.events().unwrap().len(), before);

            for (label, overlap_buf) in [
                ("partial", partial),
                ("accumulator", accumulator),
                ("rotated", rotated),
                ("member_output", members[0].output),
                ("member_svh", members[3].svh),
                ("input", input_buf),
            ] {
                let start = overlap_buf.ptr as usize;
                let tail = start + overlap_buf.bytes - 16;
                for bad_addr in [start, tail] {
                    let bad_hdr = crate::DecodeStepHeaderDeviceRef::from_buffer(Buffer {
                        ptr: bad_addr as *mut c_void,
                        bytes: 16,
                        device_id: 0,
                        flags: 0,
                    }).unwrap();
                    let before = fixture.events().unwrap().len();
                    assert!(
                        matches!(
                            g.launch_live(96, input_buf, members, rotated, table, scales, partial, accumulator,
                                Some(bad_hdr), std::ptr::null_mut()),
                            Err(DenseTrellisError::Invalid("decode_step_header overlaps buffer"))
                        ),
                        "bits={bits} {codebook} {label} addr={bad_addr:#x}: overlapping 16B header must fail closed"
                    );
                    assert_eq!(
                        fixture.events().unwrap().len(),
                        before,
                        "bits={bits} {codebook} {label}: overlapping header must launch zero kernels"
                    );
                }
            }
            let before = fixture.events().unwrap().len();
            assert!(matches!(
                g.launch_live(129, input_buf, members, rotated, table, scales, partial, accumulator,
                    Some(step_header), std::ptr::null_mut()),
                Err(DenseTrellisError::Invalid("decode step header too small for grouped striped live launch"))
            ));
            assert!(matches!(
                g.launch_live(513, input_buf, members, rotated, table, scales, partial, accumulator,
                    Some(step_header), std::ptr::null_mut()),
                Err(DenseTrellisError::Invalid("grouped live trellis program unavailable for bucket rows"))
            ));
            assert!(matches!(
                g_base.launch_live(8, input_buf, members, rotated, table, scales, partial, accumulator,
                    Some(step_header), std::ptr::null_mut()),
                Err(DenseTrellisError::Invalid("grouped live trellis program unavailable for bucket rows"))
            ));
            assert_eq!(fixture.events().unwrap().len(), before);

            // Narrow legacy 32-row grouped twin stays capped at 32 (never striped to 64 or 128).
            let narrow_entries = vec![
                mk_in(false), mk_core(false, 4096, json!([16, 32, 48])), mk_out(false),
                mk_in(true), mk_core(true, 32, json!([16, 32, 48])), mk_out(true),
            ];
            fixture.register_programs(&library, &narrow_entries).unwrap();
            let programs_narrow = library.programs().unwrap()
                .with_manifest_value(json!({"programs": narrow_entries})).unwrap();
            let g_narrow = GroupedTrellis::load(&programs_narrow, &base_policy, &grouped_policy).unwrap();
            assert!(g_narrow.live_covers(32) && g_narrow.live_covers_striped(32));
            assert!(!g_narrow.live_covers(33) && !g_narrow.live_covers(64) && !g_narrow.live_covers(96));
            assert!(!g_narrow.live_covers_striped(33) && !g_narrow.live_covers_striped(64) && !g_narrow.live_covers_striped(96));
            assert!(matches!(
                g_narrow.launch_live(65, input_buf, members, rotated, table, scales, partial, accumulator,
                    Some(step_header), std::ptr::null_mut()),
                Err(DenseTrellisError::Invalid("grouped live trellis program unavailable for bucket rows"))
            ));
        }
    }
}

#[cfg(test)]
mod two_stripe_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn standalone_two_stripe_launch_verifies_pointers_scalars_admission_and_fail_closed_guards() {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.configure_memory(&library, 0, 1 << 30).unwrap();
        fixture.immediate_copies(&library).unwrap();

        let (k, n, cap) = (128usize, 256usize, 130usize);
        let ptrs = |names: &[&str], live: bool| names.iter().copied()
            .chain(live.then_some("live_rows_ptr"))
            .map(|p| json!({"name": p})).collect::<Vec<_>>();
        let geom = |mut g: serde_json::Value, live: bool| {
            if g["codebook"].as_str().is_some_and(|book| book.starts_with("fitq_")) { g["fitq_abi"] = 1.into(); }
            if live { g["live_rows"] = json!(true); }
            g
        };

        for (side, out_dtype) in [(1usize, TrellisDType::Bf16), (1, TrellisDType::F32), (2, TrellisDType::Bf16)] {
            let mk_in = |live: bool| json!({
                "name": if live { "in_live" } else { "in" }, "capacity_rows": 4096,
                "pointers": ptrs(INPUT, live), "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": geom(json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096}), live),
            });
            let mk_core = |live: bool, rows: usize| json!({
                "name": if live { "core_live" } else { "core" }, "capacity_rows": rows,
                "pointers": ptrs(CORE, live), "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": rows * n * 4},
                "geometry": geom(json!({
                    "abi_version": 1, "input_features": k, "output_features": n, "bits": 6,
                    "codebook": "mcg", "sharded_side": side, "rotation_count": 1, "max_rows": rows,
                    "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4,
                    "decode_route_thresholds": [8, 16, 32, 48],
                }), live),
            });
            let mk_out = |live: bool| json!({
                "name": if live { "out_live" } else { "out" }, "capacity_rows": 4096,
                "pointers": ptrs(OUTPUT, live), "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": geom(json!({"features": n, "output_dtype": out_dtype.name(), "max_rows": 4096}), live),
            });
            let policy = DenseTrellisPolicy {
                shape: "fixture".into(), input: k, output: n, side, bits: 6, codebook: "mcg".into(),
                native: "core".into(), native_input: "in".into(), output_program: "out".into(),
                fused_program: None, fused_f32_program: None, a8_program: None, a8_decode: None,
            };

            let entries = vec![
                mk_in(false), mk_core(false, 4096), mk_out(false),
                mk_in(true), mk_core(true, 64), mk_out(true),
            ];
            fixture.register_programs(&library, &entries).unwrap();
            for (idx, tag) in [b'I', b'C', b'O', b'i', b'c', b'o'].into_iter().enumerate() {
                fixture.register_reply(&library, idx as u32, 7, tag).unwrap();
            }
            let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
            let route = if side == 2 { TrellisRoute::Core } else { TrellisRoute::Local };

            // 1. Public `bind_live` admits 1..=512 via multi-stripe 64*N and
            //    fails closed at 513 (leaving an unbound dispatch unbound on rejected bind_live).
            assert!(TRELLIS_LIVE_WIDE_ADMITTED);
            let mut d_unbound = DenseTrellisDispatch::load_base_only(&programs, policy.clone(), 513, out_dtype).unwrap();
            let issues_over = d_unbound.bind_live(&programs, route, &[1, 4, 8, 16, 32, 48, 64, 96, 128, 513], side == 2);
            assert!(issues_over.iter().any(|m| m.contains("core_live") && m.contains("512 below required bucket 513")), "{issues_over:?}");
            assert!(!d_unbound.has_unfused_live(), "failed public bind_live must leave core unbound");

            let mut d = DenseTrellisDispatch::load_base_only(&programs, policy.clone(), 513, out_dtype).unwrap();
            assert!(d.bind_live(&programs, route, &[1, 4, 8, 16, 32, 48, 64, 96, 128, 256, 512], side == 2).is_empty());
            assert!(d.has_unfused_live() && d.has_output_live());
            for r in [1usize, 32, 64, 65, 80, 96, 128, 256, 512] {
                assert!(d.live_covers(route, r), "side={side} public rows={r}");
                assert!(d.missing_live(route, r).is_empty());
                assert!(d.live_covers_striped(route, r), "side={side} striped rows={r}");
                assert!(d.missing_live_striped(route, r).is_empty());
            }
            assert!(!d.live_covers(route, 0) && !d.live_covers(route, 513));
            assert!(!d.live_covers_striped(route, 0) && !d.live_covers_striped(route, 513));
            let issues_513 = d.bind_live(&programs, route, &[513], side == 2);
            assert!(issues_513.iter().any(|m| m.contains("512 below required bucket 513")), "{issues_513:?}");
            let issues_513_striped = d.bind_live_striped(&programs, route, &[513], side == 2);
            assert!(issues_513_striped.iter().any(|m| m.contains("512 below required bucket 513")), "{issues_513_striped:?}");

            // Allocate real 16B-aligned buffers (ready word 7 at offset 0 and input stripe-2 base 64*K*2).
            let mut backing: Vec<Vec<u128>> = Vec::new();
            let mut mk_buf = |bytes: usize, extra_ready_byte: Option<usize>| -> Buffer {
                let words = bytes.div_ceil(16).max(1);
                let mut v = vec![0u128; words];
                v[0] = 7u128;
                if let Some(off) = extra_ready_byte {
                    v[off / 16] = 7u128;
                }
                let ptr = v.as_mut_ptr().cast::<c_void>();
                backing.push(v);
                Buffer { ptr, bytes: words * 16, device_id: 0, flags: 0 }
            };
            let w = d.workspace();
            let input_buf = mk_buf(cap * k * 2, Some(64 * k * 2));
            let payload_buf = mk_buf(k * n * 6 / 8, None);
            let suh_buf = mk_buf(k * 2, None);
            let svh_buf = mk_buf(n * 2, None);
            let rotated_buf = mk_buf(w.rotated, None);
            let table_buf = mk_buf(w.pointer_table, None);
            let scales_buf = mk_buf(w.block_scales, None);
            let partial_buf = mk_buf(w.partial, None);
            let acc_buf = mk_buf(w.accumulator, None);
            let out_buf = mk_buf(cap * n * out_dtype.bytes(), None);
            let hdr_buf = mk_buf(16, None);
            let step_header = crate::DecodeStepHeaderDeviceRef::from_buffer(hdr_buf).unwrap();

            let bufs = DenseTrellisBuffers {
                input: input_buf, payload: payload_buf, suh: suh_buf, svh: svh_buf,
                rotated: rotated_buf, pointer_table: table_buf, scales: scales_buf,
                partial: partial_buf, fused: Buffer::default(), accumulator: acc_buf,
                a8: Buffer::default(), a8_decode: Buffer::default(),
            };

            // 2. Single-stripe 1..=64 and two-stripe 65..=128 exact pointer & scalar verification.
            for rows in [1usize, 32, 64, 65, 80, 96, 128] {
                fixture.record_program_launches(&library).unwrap();
                let before = fixture.events().unwrap().len();
                if side == 2 {
                    d.core_live(rows, bufs, Some(step_header), std::ptr::null_mut()).unwrap();
                } else {
                    d.local_live(rows, bufs, out_buf, Some(step_header), std::ptr::null_mut()).unwrap();
                }
                let got: String = fixture.events().unwrap()[before..].chars()
                    .filter(|c| matches!(c, 'I'|'C'|'O'|'i'|'c'|'o')).collect();
                let launches = fixture.program_launches(&library).unwrap();
                if rows <= 64 {
                    assert_eq!(got, if side == 2 { "ic" } else { "ico" }, "side={side} rows={rows}");
                    assert_eq!(launches[0].ptrs[0], input_buf.ptr as usize);
                    assert_eq!(launches[0].ptrs[4], step_header.live_rows_ptr() as usize);
                    assert_eq!(launches[0].scalars[0], rows as u64);
                    assert_eq!(launches[1].ptrs[4], acc_buf.ptr as usize);
                    assert_eq!(launches[1].ptrs[5], step_header.live_rows_ptr() as usize);
                    assert_eq!(launches[1].scalars[0], rows as u64);
                    if side == 1 {
                        assert_eq!(launches[2].ptrs[0], acc_buf.ptr as usize);
                        assert_eq!(launches[2].ptrs[2], out_buf.ptr as usize);
                        assert_eq!(launches[2].ptrs[3], step_header.live_rows_ptr() as usize);
                        assert_eq!(launches[2].scalars[0], rows as u64);
                    }
                } else {
                    assert_eq!(got, if side == 2 { "icic" } else { "icico" }, "side={side} rows={rows}");
                    let s2 = (rows - 64) as u64;
                    // Stripe 1: s1=64, input+0, acc+0, hdr+0
                    assert_eq!(launches[0].ptrs[0], input_buf.ptr as usize);
                    assert_eq!(launches[0].ptrs[2], rotated_buf.ptr as usize);
                    assert_eq!(launches[0].ptrs[4], step_header.live_rows_ptr() as usize);
                    assert_eq!(launches[0].scalars[0], 64);
                    assert_eq!(launches[1].ptrs[0], table_buf.ptr as usize);
                    assert_eq!(launches[1].ptrs[3], partial_buf.ptr as usize);
                    assert_eq!(launches[1].ptrs[4], acc_buf.ptr as usize);
                    assert_eq!(launches[1].ptrs[5], step_header.live_rows_ptr() as usize);
                    assert_eq!(launches[1].scalars[0], 64);
                    // Stripe 2: s2=rows-64, input+64*K*2, SAME rotated/table/partial, acc+64*N*4, hdr+12
                    assert_eq!(launches[2].ptrs[0], input_buf.ptr as usize + 64 * k * 2);
                    assert_eq!(launches[2].ptrs[2], rotated_buf.ptr as usize);
                    assert_eq!(launches[2].ptrs[4], step_header.stripe2_live_rows_ptr() as usize);
                    assert_eq!(launches[2].scalars[0], s2);
                    assert_eq!(launches[3].ptrs[0], table_buf.ptr as usize);
                    assert_eq!(launches[3].ptrs[3], partial_buf.ptr as usize);
                    assert_eq!(launches[3].ptrs[4], acc_buf.ptr as usize + 64 * n * 4);
                    assert_eq!(launches[3].ptrs[5], step_header.stripe2_live_rows_ptr() as usize);
                    assert_eq!(launches[3].scalars[0], s2);
                    if side == 1 {
                        // Single egress over full `rows` with acc+0 and hdr+0
                        assert_eq!(launches[4].ptrs[0], acc_buf.ptr as usize);
                        assert_eq!(launches[4].ptrs[2], out_buf.ptr as usize);
                        assert_eq!(launches[4].ptrs[3], step_header.live_rows_ptr() as usize);
                        assert_eq!(launches[4].scalars[0], rows as u64);
                    }
                }
            }

            // 3. Strict non-null fail-closed guards (#1567 I2): ZERO kernels launched on any rejection!
            let check_zero_launch_err = |f: &dyn Fn() -> Result<()>, label: &str| {
                let before = fixture.events().unwrap().len();
                assert!(f().is_err(), "side={side} {label}: must fail closed");
                assert_eq!(fixture.events().unwrap().len(), before, "side={side} {label}: must launch zero kernels");
            };
            // rows == 129 and rows == 0
            check_zero_launch_err(&|| if side == 2 {
                d.core_live(129, bufs, Some(step_header), std::ptr::null_mut())
            } else {
                d.local_live(129, bufs, out_buf, Some(step_header), std::ptr::null_mut())
            }, "rows_129");
            check_zero_launch_err(&|| if side == 2 {
                d.core_live(0, bufs, Some(step_header), std::ptr::null_mut())
            } else {
                d.local_live(0, bufs, out_buf, Some(step_header), std::ptr::null_mut())
            }, "rows_0");
            // Unbound live twin (`d_unbound` never bound unfused_live.core)
            check_zero_launch_err(&|| if side == 2 {
                d_unbound.core_live(96, bufs, Some(step_header), std::ptr::null_mut())
            } else {
                d_unbound.local_live(96, bufs, out_buf, Some(step_header), std::ptr::null_mut())
            }, "unbound_twin");
            // Device mismatch on step_header
            let wrong_dev = crate::DecodeStepHeaderDeviceRef::from_buffer(Buffer { device_id: 1, ..hdr_buf }).unwrap();
            check_zero_launch_err(&|| if side == 2 {
                d.core_live(96, bufs, Some(wrong_dev), std::ptr::null_mut())
            } else {
                d.local_live(96, bufs, out_buf, Some(wrong_dev), std::ptr::null_mut())
            }, "wrong_device_header");
            // 16-byte header overlap against EVERY operand including egress `svh` & `output` on side=1!
            let mut overlap_targets: Vec<(&str, Buffer)> = vec![
                ("input", input_buf), ("suh", suh_buf), ("rotated", rotated_buf),
                ("pointer_table", table_buf), ("payload", payload_buf),
                ("scales", scales_buf), ("partial", partial_buf), ("accumulator", acc_buf),
            ];
            if side == 1 {
                overlap_targets.push(("svh", svh_buf));
                overlap_targets.push(("egress_output", out_buf));
            }
            for (label, target_buf) in overlap_targets {
                let start = target_buf.ptr as usize;
                let end_start = start + target_buf.bytes - 16;
                for bad_addr in [start, end_start] {
                    let bad_hdr = crate::DecodeStepHeaderDeviceRef::from_buffer(Buffer {
                        ptr: bad_addr as *mut c_void, bytes: 16, device_id: 0, flags: 0,
                    }).unwrap();
                    check_zero_launch_err(&|| if side == 2 {
                        d.core_live(96, bufs, Some(bad_hdr), std::ptr::null_mut())
                    } else {
                        d.local_live(96, bufs, out_buf, Some(bad_hdr), std::ptr::null_mut())
                    }, &format!("overlap_{label}_{bad_addr:#x}"));
                }
            }

            // 4. Narrow 32-row legacy twin stays strictly capped at 32 under BOTH public and striped APIs.
            let narrow_entries = vec![
                mk_in(false), mk_core(false, 4096), mk_out(false),
                mk_in(true), mk_core(true, 32), mk_out(true),
            ];
            fixture.register_programs(&library, &narrow_entries).unwrap();
            let narrow_progs = library.programs().unwrap().with_manifest_value(json!({"programs": narrow_entries})).unwrap();
            let mut d_narrow = DenseTrellisDispatch::load_base_only(&narrow_progs, policy.clone(), cap, out_dtype).unwrap();
            assert!(!d_narrow.bind_live(&narrow_progs, route, &[1, 32, 64, 96], side == 2).is_empty());
            assert!(!d_narrow.bind_live_striped(&narrow_progs, route, &[1, 32, 64, 96], side == 2).is_empty());
            assert!(d_narrow.bind_live(&narrow_progs, route, &[1, 32], side == 2).is_empty());
            assert!(d_narrow.live_covers(route, 32) && !d_narrow.live_covers(route, 33) && !d_narrow.live_covers(route, 65));
            assert!(d_narrow.live_covers_striped(route, 32) && !d_narrow.live_covers_striped(route, 33) && !d_narrow.live_covers_striped(route, 65));
            check_zero_launch_err(&|| if side == 2 {
                d_narrow.core_live(65, bufs, Some(step_header), std::ptr::null_mut())
            } else {
                d_narrow.local_live(65, bufs, out_buf, Some(step_header), std::ptr::null_mut())
            }, "narrow_32_twin_at_65");
        }
    }

    #[test]
    fn reduce_output_live_fails_closed_before_add_on_missing_or_undersized_output_twin() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static LIVE_ADD_CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn spy_bf16_f32_add_live(
            _a: *const u16,
            _b: *const u16,
            _out: *mut f32,
            _rows: u32,
            _width: u32,
            _sms: i32,
            _live_rows_ptr: *const u32,
            _stream: *mut c_void,
        ) -> i32 {
            LIVE_ADD_CALLS.fetch_add(1, Ordering::SeqCst);
            0
        }

        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.configure_memory(&library, 0, 1 << 30).unwrap();
        fixture.immediate_copies(&library).unwrap();

        let (k, n, cap) = (128usize, 256usize, 128usize);
        let ptrs = |names: &[&str], live: bool| names.iter().copied()
            .chain(live.then_some("live_rows_ptr"))
            .map(|p| json!({"name": p})).collect::<Vec<_>>();
        let geom = |mut g: serde_json::Value, live: bool| {
            if g["codebook"].as_str().is_some_and(|book| book.starts_with("fitq_")) { g["fitq_abi"] = 1.into(); }
            if live { g["live_rows"] = json!(true); }
            g
        };
        let mk_in = |live: bool| json!({
            "name": if live { "in_live" } else { "in" }, "capacity_rows": 4096,
            "pointers": ptrs(INPUT, live), "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {},
            "geometry": geom(json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096}), live),
        });
        let mk_core = |live: bool, rows: usize| json!({
            "name": if live { "core_live" } else { "core" }, "capacity_rows": rows,
            "pointers": ptrs(CORE, live), "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {"partial": rows * n * 4},
            "geometry": geom(json!({
                "abi_version": 1, "input_features": k, "output_features": n, "bits": 6,
                "codebook": "mcg", "sharded_side": 2, "rotation_count": 1, "max_rows": rows,
                "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4,
                "decode_route_thresholds": [8, 16, 32, 48],
            }), live),
        });
        let mk_out = |name: &str, live: bool, rows: usize| json!({
            "name": name, "capacity_rows": rows,
            "pointers": ptrs(OUTPUT, live), "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {},
            "geometry": geom(json!({"features": n, "output_dtype": "bf16", "max_rows": rows}), live),
        });
        let entries = vec![
            mk_in(false), mk_core(false, 4096), mk_out("out", false, 4096),
            mk_in(true), mk_core(true, 64), mk_out("out_live", true, 4096),
            mk_out("out_live_narrow", true, 32),
        ];
        fixture.register_programs(&library, &entries).unwrap();
        for (idx, tag) in [b'I', b'C', b'O', b'i', b'c', b'o', b'n'].into_iter().enumerate() {
            fixture.register_reply(&library, idx as u32, 7, tag).unwrap();
        }
        let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
        let policy = DenseTrellisPolicy {
            shape: "fixture_tp2".into(), input: k, output: n, side: 2, bits: 6, codebook: "mcg".into(),
            native: "core".into(), native_input: "in".into(), output_program: "out".into(),
            fused_program: None, fused_f32_program: None, a8_program: None, a8_decode: None,
        };

        let mut add = library.bf16_f32_add().unwrap();
        add.with_live_for_test(spy_bf16_f32_add_live);

        let mut backing: Vec<Vec<u128>> = Vec::new();
        let mut mk_buf = |bytes: usize| -> Buffer {
            let words = bytes.div_ceil(16).max(1);
            let mut v = vec![0u128; words];
            v[0] = 7u128;
            let ptr = v.as_mut_ptr().cast::<c_void>();
            backing.push(v);
            Buffer { ptr, bytes: words * 16, device_id: 0, flags: 0 }
        };
        let rank0 = mk_buf(cap * n * 2);
        let rank1 = mk_buf(cap * n * 2);
        let reduced = mk_buf(cap * n * 4);
        let svh = mk_buf(n * 2);
        let out_buf = mk_buf(cap * n * 2);
        let hdr_buf = mk_buf(16);
        let step_header = crate::DecodeStepHeaderDeviceRef::from_buffer(hdr_buf).unwrap();

        let assert_zero_launch = |f: &dyn Fn() -> Result<()>, expected_msg: &str, label: &str| {
            let before_add = LIVE_ADD_CALLS.load(Ordering::SeqCst);
            let before_ev = fixture.events().unwrap().len();
            let err = f().expect_err(&format!("{label}: must fail closed"));
            assert!(
                err.to_string().contains(expected_msg),
                "{label}: expected `{expected_msg}`, got `{err}`"
            );
            assert_eq!(
                LIVE_ADD_CALLS.load(Ordering::SeqCst),
                before_add,
                "{label}: bf16_f32_add_live must NOT be enqueued on failure"
            );
            assert_eq!(
                fixture.events().unwrap().len(),
                before_ev,
                "{label}: output program must NOT be enqueued on failure"
            );
        };

        // 1. Missing output _live twin (`d_no_out_live` binds only core_live, not out_live):
        //    Some(header) must fail closed before launching either the live add or exact egress.
        let mut d_no_out_live = DenseTrellisDispatch::load_base_only(&programs, policy.clone(), cap, TrellisDType::Bf16).unwrap();
        assert!(d_no_out_live.bind_live_striped(&programs, TrellisRoute::Core, &[64, 96, 128], false).is_empty());
        assert!(!d_no_out_live.has_output_live());
        for rows in [1usize, 32, 64, 96] {
            assert_zero_launch(
                &|| d_no_out_live.reduce_output_live(&add, rows, rank0, rank1, reduced, svh, out_buf, Some(step_header), std::ptr::null_mut()),
                "trellis output _live twin unavailable",
                &format!("missing_output_live_rows_{rows}"),
            );
        }

        // 2. Bound but undersized output _live twin (`capacity_rows == 32`, called at `rows == 64` and `96`):
        //    must fail closed BEFORE enqueuing the live add, while `rows == 32` succeeds.
        let mut d_narrow_out = DenseTrellisDispatch::load_base_only(&programs, policy.clone(), cap, TrellisDType::Bf16).unwrap();
        assert!(d_narrow_out.bind_live_striped(&programs, TrellisRoute::Core, &[64, 96, 128], false).is_empty());
        d_narrow_out.bind_output_live_for_test(&programs, "out_live_narrow").unwrap();
        assert!(d_narrow_out.has_output_live());
        for rows in [33usize, 64, 96] {
            assert_zero_launch(
                &|| d_narrow_out.reduce_output_live(&add, rows, rank0, rank1, reduced, svh, out_buf, Some(step_header), std::ptr::null_mut()),
                "trellis output _live twin unavailable",
                &format!("undersized_output_live_rows_{rows}"),
            );
        }
        // Within capacity (32): launches 1 live add + narrow output twin (`n`).
        let before_add = LIVE_ADD_CALLS.load(Ordering::SeqCst);
        let before_ev = fixture.events().unwrap().len();
        d_narrow_out.reduce_output_live(&add, 32, rank0, rank1, reduced, svh, out_buf, Some(step_header), std::ptr::null_mut()).unwrap();
        assert_eq!(LIVE_ADD_CALLS.load(Ordering::SeqCst), before_add + 1);
        let got: String = fixture.events().unwrap()[before_ev..].chars().filter(|c| matches!(c, 'O'|'o'|'n')).collect();
        assert_eq!(got, "n");

        // 3. Full live output twin: mismatched operand device_id, egress overlap, and header overlap
        //    all fail closed with zero launches; valid call launches 1 live add + `o`.
        let mut d_full = DenseTrellisDispatch::load_base_only(&programs, policy, cap, TrellisDType::Bf16).unwrap();
        assert!(d_full.bind_live_striped(&programs, TrellisRoute::Core, &[64, 96, 128], true).is_empty());
        assert_zero_launch(
            &|| d_full.reduce_output_live(&add, 64, rank0, Buffer { device_id: 1, ..rank1 }, reduced, svh, out_buf, Some(step_header), std::ptr::null_mut()),
            "device mismatch",
            "mismatched_rank1_device",
        );
        assert_zero_launch(
            &|| d_full.reduce_output_live(&add, 64, rank0, rank1, reduced, svh, Buffer { ptr: reduced.ptr, ..out_buf }, Some(step_header), std::ptr::null_mut()),
            "overlapping buffers",
            "output_aliases_reduced",
        );
        let bad_hdr = crate::DecodeStepHeaderDeviceRef::from_buffer(Buffer { ptr: out_buf.ptr, bytes: 16, device_id: 0, flags: 0 }).unwrap();
        assert_zero_launch(
            &|| d_full.reduce_output_live(&add, 64, rank0, rank1, reduced, svh, out_buf, Some(bad_hdr), std::ptr::null_mut()),
            "decode_step_header overlaps buffer",
            "header_overlaps_output",
        );

        let before_add = LIVE_ADD_CALLS.load(Ordering::SeqCst);
        let before_ev = fixture.events().unwrap().len();
        d_full.reduce_output_live(&add, 96, rank0, rank1, reduced, svh, out_buf, Some(step_header), std::ptr::null_mut()).unwrap();
        assert_eq!(LIVE_ADD_CALLS.load(Ordering::SeqCst), before_add + 1);
        let got: String = fixture.events().unwrap()[before_ev..].chars().filter(|c| matches!(c, 'O'|'o'|'n')).collect();
        assert_eq!(got, "o");
    }

    #[test]
    fn public_wide_admission_covers_k6_and_fitq_and_fails_closed_on_malformed_or_missing_twins() {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        let (k, n, cap) = (256usize, 256usize, 128usize);
        let splits = k.div_ceil(1024);
        let wide_buckets = [1usize, 4, 8, 16, 32, 48, 64, 96, 128];

        let ptrs = |names: &[&str], live: bool| names.iter().copied()
            .chain(live.then_some("live_rows_ptr"))
            .map(|p| json!({"name": p})).collect::<Vec<_>>();
        let geom = |mut g: serde_json::Value, live: bool| {
            if g["codebook"].as_str().is_some_and(|book| book.starts_with("fitq_")) { g["fitq_abi"] = 1.into(); }
            if live { g["live_rows"] = json!(true); }
            g
        };

        for (codebook, bits, side) in [
            ("mcg", 6usize, 1usize),
            ("mul1", 6, 2),
            ("fitq_q4k6", 6, 1),
            ("fitq_q4k6", 6, 2),
            ("fitq_plain8", 8, 1),
        ] {
            let route = if side == 2 { TrellisRoute::Core } else { TrellisRoute::Local };
            let mk_in = |live: bool| {
                let mut g = json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096});
                if codebook.starts_with("fitq_") {
                    g["k_order"] = json!("fitq2");
                }
                json!({
                    "name": if live { "in_live" } else { "in" }, "capacity_rows": 4096,
                    "pointers": ptrs(INPUT, live), "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": geom(g, live),
                })
            };
            let mk_core = |live: bool, rows: usize, thresholds: serde_json::Value, partial_override: Option<usize>| {
                let partial = partial_override.unwrap_or(rows * splits * n * 4);
                json!({
                    "name": if live { "core_live" } else { "core" }, "capacity_rows": rows,
                    "pointers": ptrs(CORE, live), "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"partial": partial},
                    "geometry": geom(json!({
                        "abi_version": 1, "input_features": k, "output_features": n, "bits": bits,
                        "codebook": codebook, "sharded_side": side, "rotation_count": 1, "max_rows": rows,
                        "split_k_blocks": 8, "splits": splits, "input_dtype": "bf16", "ctas_per_sm": 4,
                        "decode_route_thresholds": thresholds,
                    }), live),
                })
            };
            let mk_out = |live: bool, rows: usize| json!({
                "name": if live { "out_live" } else { "out" }, "capacity_rows": rows,
                "pointers": ptrs(OUTPUT, live), "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": geom(json!({"features": n, "output_dtype": "bf16", "max_rows": rows}), live),
            });
            let policy = DenseTrellisPolicy {
                shape: format!("wide_{codebook}_k{bits}_s{side}"), input: k, output: n, side, bits,
                codebook: codebook.into(), native: "core".into(), native_input: "in".into(),
                output_program: "out".into(), fused_program: None, fused_f32_program: None, a8_program: None, a8_decode: None,
            };

            // 1. Valid exact-64 live twin admits wide 1..=128 via public bind_live & live_covers,
            //    and emits edge 64 in decode_route_thresholds(128).
            let valid = vec![
                mk_in(false), mk_core(false, 4096, json!([8, 16, 32, 48]), None), mk_out(false, 4096),
                mk_in(true), mk_core(true, 64, json!([8, 16, 32, 48]), None), mk_out(true, 4096),
            ];
            fixture.register_programs(&library, &valid).unwrap();
            let programs = library.programs().unwrap().with_manifest_value(json!({"programs": valid})).unwrap();
            let mut dispatch = DenseTrellisDispatch::load_base_only(&programs, policy.clone(), cap, TrellisDType::Bf16).unwrap();
            assert!(dispatch.bind_live(&programs, route, &wide_buckets, side == 2).is_empty(),
                "{codebook} k{bits} s{side}: public wide bind_live must succeed");
            for &b in &wide_buckets {
                assert!(dispatch.live_covers(route, b), "{codebook} k{bits} s{side} bucket={b}");
                assert!(dispatch.missing_live(route, b).is_empty());
            }
            assert!(!dispatch.live_covers(route, 0) && !dispatch.live_covers(route, 129));
            assert_eq!(dispatch.decode_route_thresholds(route, 64).unwrap(), vec![8, 16, 32, 48]);
            assert_eq!(dispatch.decode_route_thresholds(route, 128).unwrap(), vec![8, 16, 32, 48, 64]);

            // 2. Fail-closed cases: missing core_live, missing input_live, missing output_live,
            //    malformed core capacity (128 or 0), malformed partial scratch, drifted route edges,
            //    narrow 32-row core twin, and narrow 64-row output twin at bucket 128.
            let bad_manifests: Vec<(&str, Vec<serde_json::Value>, &str)> = vec![
                ("missing_core_live", vec![
                    mk_in(false), mk_core(false, 4096, json!([8, 16, 32, 48]), None), mk_out(false, 4096),
                    mk_in(true), mk_out(true, 4096),
                ], "core_live"),
                ("missing_input_live", vec![
                    mk_in(false), mk_core(false, 4096, json!([8, 16, 32, 48]), None), mk_out(false, 4096),
                    mk_core(true, 64, json!([8, 16, 32, 48]), None), mk_out(true, 4096),
                ], "in_live"),
                ("missing_output_live", vec![
                    mk_in(false), mk_core(false, 4096, json!([8, 16, 32, 48]), None), mk_out(false, 4096),
                    mk_in(true), mk_core(true, 64, json!([8, 16, 32, 48]), None),
                ], "out_live"),
                ("malformed_core_cap_128", vec![
                    mk_in(false), mk_core(false, 4096, json!([8, 16, 32, 48]), None), mk_out(false, 4096),
                    mk_in(true), mk_core(true, 128, json!([8, 16, 32, 48]), None), mk_out(true, 4096),
                ], "ABI mismatch"),
                ("malformed_core_scratch", vec![
                    mk_in(false), mk_core(false, 4096, json!([8, 16, 32, 48]), None), mk_out(false, 4096),
                    mk_in(true), mk_core(true, 64, json!([8, 16, 32, 48]), Some(32 * splits * n * 4)), mk_out(true, 4096),
                ], "ABI mismatch"),
                ("drifted_thresholds", vec![
                    mk_in(false), mk_core(false, 4096, json!([8, 16, 32, 48]), None), mk_out(false, 4096),
                    mk_in(true), mk_core(true, 64, json!([8, 24, 32, 48]), None), mk_out(true, 4096),
                ], "ABI mismatch"),
                ("narrow_core_32", vec![
                    mk_in(false), mk_core(false, 4096, json!([8, 16, 32, 48]), None), mk_out(false, 4096),
                    mk_in(true), mk_core(true, 32, json!([8, 16, 32, 48]), None), mk_out(true, 4096),
                ], "32 below required bucket 128"),
                ("narrow_out_64", vec![
                    mk_in(false), mk_core(false, 4096, json!([8, 16, 32, 48]), None), mk_out(false, 4096),
                    mk_in(true), mk_core(true, 64, json!([8, 16, 32, 48]), None), mk_out(true, 64),
                ], "out_live"),
            ];
            for (label, entries, needle) in bad_manifests {
                fixture.register_programs(&library, &entries).unwrap();
                let progs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
                let mut d = DenseTrellisDispatch::load_base_only(&progs, policy.clone(), cap, TrellisDType::Bf16).unwrap();
                let issues = d.bind_live(&progs, route, &wide_buckets, side == 2);
                assert!(
                    issues.iter().any(|m| m.contains(needle)),
                    "{codebook} k{bits} s{side} {label}: expected {needle:?} in {issues:?}"
                );
                if side == 2 && matches!(label, "missing_output_live" | "narrow_out_64") {
                    assert!(
                        !d.has_output_live(),
                        "{codebook} k{bits} s{side} {label}: output_live must remain unbound on rejected bind_live"
                    );
                } else {
                    assert!(!d.live_covers(route, 128), "{codebook} k{bits} s{side} {label}: must not cover 128");
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "dense_trellis/gpu_selftest.rs"]
mod gpu_selftest;

#[cfg(test)]
mod bits_tests {
    use super::*;
    /// One geometry at K6 (target core) and K4 (MTP) resolves by width; the K6
    /// tables written before the `bits` key keep resolving as K6.
    #[test]
    fn row_policy_selects_trellis_width_and_k6_tables_default() {
        let entry = |bits: Option<u64>, codebook: &str, program: &str| {
            let mut p = serde_json::json!({"shape":program,"input_features":4096,"output_features":12288,
                "sharded_side":1,"codebook":codebook,"native_program":program,"native_input":"in","output_program":"out"});
            if let Some(bits) = bits { p["bits"] = serde_json::json!(bits); }
            p
        };
        let family = serde_json::json!({"abi_version":1,"row_policies":[
            entry(None,"mcg","q"),
            entry(Some(4),"mcg","mtp_q"),
            entry(Some(8),"mcg","q_k8"),
            entry(Some(3),"mul1","mtp_q_k3"),
            entry(Some(5),"mul1","core_q_k5"),
        ]});
        let k6 = DenseTrellisPolicy::from_geometry_metadata(&family,4096,12288,1,6,"mcg").unwrap();
        let k4 = DenseTrellisPolicy::from_geometry_metadata(&family,4096,12288,1,4,"mcg").unwrap();
        assert_eq!((k6.bits, k6.shape.as_str(), k4.bits, k4.shape.as_str()), (6, "q", 4, "mtp_q"));
        let k8 = DenseTrellisPolicy::from_geometry_metadata(&family,4096,12288,1,8,"mcg").unwrap();
        assert_eq!((k8.bits, k8.shape.as_str()), (8, "q_k8"));
        let k3 = DenseTrellisPolicy::from_geometry_metadata(&family,4096,12288,1,3,"mul1").unwrap();
        let k5 = DenseTrellisPolicy::from_geometry_metadata(&family,4096,12288,1,5,"mul1").unwrap();
        assert_eq!((k3.bits, k3.shape.as_str(), k5.bits, k5.shape.as_str()), (3, "mtp_q_k3", 5, "core_q_k5"));
        let error = DenseTrellisPolicy::from_geometry_metadata(&family,4096,12288,1,5,"mcg").unwrap_err();
        assert!(error.to_string().contains("K5"), "{error}");

        let k4_geometry = DenseTrellisGeometry { input: 4096, output: 12288, bits: 4, side: 1, rows: 64,
            input_dtype: TrellisDType::Bf16, output_dtype: TrellisDType::Bf16 };
        // Workspace depends only on K/N/rows; payload extents scale with width.
        let expected = k4_geometry.workspace().unwrap();
        for bits in [3, 4, 5, 6, 8] {
            assert_eq!(DenseTrellisGeometry { bits, ..k4_geometry }.workspace().unwrap(), expected, "K{bits}");
            assert!(DenseTrellisPolicy::parse(&entry(Some(bits as u64), "mul1", "p")).is_ok(), "mul1 K{bits}");
        }
        // Unsupported widths fail closed in both geometry workspace and row-policy validation.
        for bits in [0, 1, 2, 7, 9, 25] {
            assert!(DenseTrellisGeometry { bits, ..k4_geometry }.workspace().is_err(), "workspace K{bits}");
            assert!(DenseTrellisPolicy::parse(&entry(Some(bits as u64), "mul1", "p")).is_err(), "policy K{bits}");
        }
        // Each stream has its own marker and exact physical width.
        for (book, bits, bytes) in [
            ("fitq_fq0p5", 20050, 16), ("fitq_fq0p75", 20075, 24), ("fitq_fq1", 20100, 32),
            ("fitq_fq1p25", 20125, 40), ("fitq_fq1p5", 20150, 48), ("fitq_fq1p75", 20175, 56),
            ("fitq_fq2", 2020, 64), ("fitq_q3k2p5", 10325, 80), ("fitq_fq3", 2030, 96), ("fitq_q2k3p5", 10235, 112),
            ("fitq_q3k4p5", 10345, 144), ("fitq_q3k5", 1035, 160), ("fitq_q3k5p5", 10355, 176)] {
            assert_eq!(tile_bytes(bits), Some(bytes));
            assert!(DenseTrellisPolicy::parse(&entry(Some(bits as u64), book, "p")).is_ok());
            assert!(DenseTrellisPolicy::parse(&entry(Some(bits as u64), "mul1", "p")).is_err());
            assert!(A8StackKey::new(6144, vec![12288, 12288], bits, book).is_some(), "{book}");
        }
        assert!(DenseTrellisPolicy::parse(&entry(Some(20175), "fitq_fq1p5", "p")).is_err());
        assert!(DenseTrellisPolicy::parse(&entry(Some(6), "fitq_fq1p5", "p")).is_err());
        assert!(A8StackKey::new(6144, vec![12288, 12288], 20175, "fitq_fq1p5").is_none());
        assert!(DenseTrellisPolicy::parse(&entry(Some(6), "fitq_t6", "p")).is_err());
        assert!(DenseTrellisPolicy::parse(&entry(Some(3), "fitq_t4", "p")).is_err());
        assert!(DenseTrellisPolicy::parse(&entry(Some(5), "fitq_q4k6", "p")).is_err());
        let mut fused_k5 = entry(Some(5), "mul1", "p");
        fused_k5["fused_program"] = serde_json::json!("fused");
        assert!(DenseTrellisPolicy::parse(&fused_k5).is_err());
    }
}

#[cfg(test)]
mod a8_tests {
    use super::*;
    use serde_json::json;

    fn row(codebook: &str, bits: usize, side: usize, a8: bool) -> serde_json::Value {
        let mut p = json!({"shape": "glmf_x", "input_features": 4096, "output_features": 1024,
            "sharded_side": side, "codebook": codebook, "bits": bits, "native_program": "core",
            "native_input": "input", "output_program": "output"});
        if a8 { p["a8_program"] = json!("core_a8"); }
        p
    }

    fn a8_entry(policy: &serde_json::Value, rows: usize) -> serde_json::Value {
        let k = policy["input_features"].as_u64().unwrap() as usize;
        json!({"name": "dense_trellis_k6_core_a8", "capacity_rows": rows,
            "pointers": A8_FUSED.iter().map(|n| json!({"name": n})).collect::<Vec<_>>(),
            "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {"scratch": fitq_a8_scratch_bytes(rows, k).unwrap()},
            "geometry": {"abi_version": 1, "fitq_abi": 1, "input_features": k, "output_features": policy["output_features"],
                "bits": policy["bits"], "codebook": policy["codebook"], "sharded_side": policy["sharded_side"],
                "rotation_count": 1, "max_rows": rows, "exact_row_cap": rows, "input_dtype": "bf16",
                "activation_precision": "int8_k128", "fused_h128_ingress": true}})
    }

    fn manifest(policy: serde_json::Value, programs: Vec<serde_json::Value>) -> serde_json::Value {
        json!({"families": {"dense_trellis_k6": {"abi_version": 1, "fitq_abi": 1, "row_policies": [policy]}}, "programs": programs})
    }

    #[test]
    fn scratch_matches_the_sparkinfer_formula_at_capacity() {
        // Values from b12x.gemm.trellis_linear._fitq_a8.fitq_a8_scratch_bytes at 52f7efb5.
        for (rows, k, bytes) in [(4096, 16384, 79708160), (4096, 8192, 45105152), (4096, 4096, 27803648),
            (4096, 1024, 14827520), (512, 384, 204800), (512, 512, 5515264), (1, 128, 768)] {
            assert_eq!(fitq_a8_scratch_bytes(rows, k).unwrap(), bytes, "rows {rows} K {k}");
        }
        assert!(fitq_a8_scratch_bytes(0, 128).is_err() && fitq_a8_scratch_bytes(16, 100).is_err());
    }

    #[test]
    fn policy_names_a8_only_for_fitq_codebooks_and_prefixes_it() {
        for (book, bits) in [
            ("fitq_fq0p5", 20050), ("fitq_fq0p75", 20075), ("fitq_fq1", 20100),
            ("fitq_fq1p25", 20125), ("fitq_fq1p5", 20150), ("fitq_fq1p75", 20175),
            ("fitq_q4k6", 6), ("fitq_plain8", 8),
        ] {
            for side in [1, 2] {
                let family = json!({"abi_version": 1, "row_policies": [row(book, bits, side, true)]});
                let p = DenseTrellisPolicy::from_geometry_metadata(&family, 4096, 1024, side, bits, book).unwrap();
                assert_eq!(p.a8_program.as_deref(), Some("dense_trellis_k6_core_a8"));
            }
            assert_eq!(DenseTrellisPolicy::parse(&row(book, bits, 1, false)).unwrap().a8_program, None);
        }
        for book in ["mcg", "mul1"] {
            assert!(DenseTrellisPolicy::parse(&row(book, 8, 1, true)).is_err(), "{book} with A8");
            assert!(DenseTrellisPolicy::parse(&row(book, 8, 1, false)).is_ok());
        }
        let mut empty = row("fitq_q4k6", 6, 1, false);
        empty["a8_program"] = json!("");
        assert!(DenseTrellisPolicy::parse(&empty).is_err());
    }

    #[test]
    fn package_a8_refuses_a_program_rotating_other_than_128() {
        let policy = row("fitq_q4k6", 6, 1, true);
        let mut entry = a8_entry(&policy, 4096);
        entry["geometry"]["rotation"] = json!(128);
        assert!(validate_package_a8(&manifest(policy.clone(), vec![entry.clone()]), 4096, 1024, 1, 6, "fitq_q4k6", 64)
            .unwrap().is_some());
        for rotation in [json!(4096), json!(256), json!("128")] {
            entry["geometry"]["rotation"] = rotation.clone();
            assert!(matches!(validate_package_a8(&manifest(policy.clone(), vec![entry.clone()]), 4096, 1024, 1, 6,
                "fitq_q4k6", 64), Err(DenseTrellisError::Invalid(m)) if m == ROTATION_REFUSED), "{rotation}");
        }
    }

    #[test]
    fn decode_scratch_matches_the_sparkinfer_formula_at_its_row_bucket() {
        // Values from b12x.gemm.trellis_linear._fitq_a8_decode.a8d_scratch_bytes at 91a4112a.
        for (rows, k, n, bytes) in [(64, 2048, 16384, 8532992), (64, 8192, 2048, 4743424), (64, 384, 512, 164864), (17, 2048, 512, 203008), (1, 128, 64, 4608), (48, 1024, 1024, 253696)] {
            assert_eq!(fitq_a8_decode_scratch_bytes(rows, k, n).unwrap(), bytes, "rows {rows} K {k} N {n}");
        }
        // `a8d_input_bytes`: the same at every output width.
        for (rows, k, bytes) in [(64, 2048, 143360), (64, 8192, 548864), (17, 512, 20992)] {
            for n in [512, 8192] {
                assert_eq!(fitq_a8_decode_core_scratch_bytes(rows, k, n, false).unwrap(), bytes, "rows {rows} K {k}");
                assert_eq!(fitq_a8_decode_core_scratch_bytes(rows, k, n, true).unwrap(), fitq_a8_decode_scratch_bytes(rows, k, n).unwrap());
            }
        }
        for (rows, k, n) in [(0, 128, 64), (65, 128, 64), (16, 100, 64), (16, 128, 100), (16, 0, 64)] {
            assert!(fitq_a8_decode_scratch_bytes(rows, k, n).is_err());
        }
    }

    /// The records of an INT8 decode pair: the core of `policy`, and an input step compiled for `owner` outputs.
    fn decode_entries(policy: &serde_json::Value, [input, core]: [&str; 2], rows: usize, owner: usize) -> [serde_json::Value; 2] {
        let [k, n] = ["input_features", "output_features"].map(|key| policy[key].as_u64().unwrap() as usize);
        let entry = |name: &str, pointers: &[&str], n: usize, scratch: usize, more: serde_json::Value| {
            let mut geometry = json!({"input_features": k, "output_features": n, "codebook": policy["codebook"],
                "max_rows": rows, "exact_row_cap": rows, "activation_precision": "int8_k128"});
            geometry.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            json!({"name": name, "capacity_rows": rows, "pointers": pointers.iter().map(|n| json!({"name": n})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"scratch": scratch}, "geometry": geometry})
        };
        [entry(input, A8_DECODE_INPUT, owner, fitq_a8_decode_scratch_bytes(rows, k, owner).unwrap(), json!({})),
            entry(core, A8_DECODE_CORE, n, fitq_a8_decode_core_scratch_bytes(rows, k, n, owner == n).unwrap(),
                json!({"abi_version": 1, "fitq_abi": 1, "bits": policy["bits"], "sharded_side": policy["sharded_side"], "rotation_count": 1, "input_dtype": "bf16", "prequant_input": true, "counter_owner": owner == n}))]
    }

    #[test]
    fn package_int8_decode_is_opt_in_typed_and_fails_closed() {
        let mut policy = row("fitq_q4k6", 6, 1, false);
        let validate = |value: &serde_json::Value, rows| validate_package_a8_decode(value, 4096, 1024, 1, 6, "fitq_q4k6", rows);
        assert_eq!(validate(&manifest(policy.clone(), vec![]), 64).unwrap(), None, "a package without the programs");
        policy["a8_decode_program"] = json!("core_a8_decode");
        assert!(DenseTrellisPolicy::parse(&policy).is_err(), "a core without its input step");
        policy["a8_decode_input"] = json!("input_a8_decode");
        let names = ["dense_trellis_k6_input_a8_decode", "dense_trellis_k6_core_a8_decode"];
        // The projection's own input step, a wider matrix's and a narrower one's.
        for owner in [1024, 2048, 512] {
            let ok = manifest(policy.clone(), decode_entries(&policy, names, 64, owner).into());
            assert_eq!(validate(&ok, 64).unwrap().unwrap(), A8Bundle { programs: names.map(String::from).into(), capacity_rows: 64,
                scratch: fitq_a8_decode_scratch_bytes(64, 4096, owner).unwrap() }, "the input step's scratch");
            assert!(validate(&ok, 65).is_err() && validate(&ok, 0).is_err());
            // The counters' owner is the core of the input step's own matrix, no other and no less.
            let mut wrong = decode_entries(&policy, names, 64, owner);
            wrong[1]["geometry"]["counter_owner"] = json!(owner != 1024);
            wrong[1]["scratch_bytes_at_capacity"]["scratch"] =
                json!(fitq_a8_decode_core_scratch_bytes(64, 4096, 1024, owner != 1024).unwrap());
            assert!(validate(&manifest(policy.clone(), wrong.into()), 64).is_err(), "owner {owner}");
        }
        assert!(validate(&manifest(policy.clone(), vec![]), 64).is_err(), "named but missing records");
        // Each record against the projection, and the input step against the core: width, capacity, precision, owner.
        for (index, path, value) in [(1, "/scratch_bytes_at_capacity/scratch", json!(256)), (1, "/capacity_rows", json!(128)),
            (1, "/geometry/fitq_abi", json!(2)), (1, "/geometry/activation_precision", json!("bf16")), (1, "/geometry/codebook", json!("mul1")),
            (1, "/geometry/output_features", json!(2048)), (1, "/geometry/exact_row_cap", json!(32)),
            (1, "/geometry/rotation_count", json!(2)), (1, "/pointers/0/name", json!("input")),
            (1, "/geometry/prequant_input", json!(false)), (1, "/geometry/counter_owner", json!(null)),
            (0, "/geometry/input_features", json!(2048)), (0, "/geometry/output_features", json!(2048)),
            (0, "/geometry/max_rows", json!(32)), (0, "/capacity_rows", json!(32)), (0, "/geometry/activation_precision", json!("bf16")),
            (0, "/geometry/codebook", json!("fitq_plain8")), (0, "/scratch_bytes_at_capacity/scratch", json!(256)),
            (0, "/pointers/1/name", json!("svh"))] {
            let mut entries = decode_entries(&policy, names, 64, 1024);
            *entries[index].pointer_mut(path).unwrap() = value;
            assert!(validate(&manifest(policy.clone(), entries.into()), 64).is_err(), "{index} {path}");
        }
        // A whole input step of another capacity, or one whose counters belong to another matrix.
        let [short, _] = decode_entries(&policy, names, 32, 1024);
        let [foreign, _] = decode_entries(&policy, names, 64, 2048);
        for input in [short, foreign] {
            let [_, core] = decode_entries(&policy, names, 64, 1024);
            assert!(validate(&manifest(policy.clone(), vec![input, core]), 64).is_err());
        }
        let mut mcg = row("mcg", 6, 1, false);
        mcg["a8_decode_input"] = json!("input_a8_decode");
        mcg["a8_decode_program"] = json!("core_a8_decode");
        assert!(DenseTrellisPolicy::parse(&mcg).is_err());
    }

    /// Bound, the INT8 input step and core take the exact ones' place in every decode launch and in no prefill one,
    /// before the same egress. A reused input step is not launched, and the counters' owner never reuses one.
    #[test]
    fn a_bound_int8_decode_core_serves_every_decode_launch_and_no_prefill() {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.accept_program_launches(&library).unwrap();
        let (k, n) = (512usize, 256usize);
        let exact = |name: &str, pointers: &[&str], scalars: usize, scratch: serde_json::Value, geometry: serde_json::Value| {
            json!({"name": name, "capacity_rows": 4096, "scratch_bytes_at_capacity": scratch, "geometry": geometry,
                "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": vec![json!({"type": "int32"}); scalars]})
        };
        let policy = DenseTrellisPolicy { shape: "x".into(), input: k, output: n, side: 1, bits: 6,
            codebook: "fitq_q4k6".into(), native: "core".into(), native_input: "in".into(), output_program: "out".into(),
            fused_program: None, fused_f32_program: None, a8_program: None,
            a8_decode: Some(A8DecodeNames { input: "int8_in".into(), core: "int8".into() }) };
        let record = json!({"input_features": k, "output_features": n, "bits": 6, "codebook": "fitq_q4k6", "sharded_side": 1});
        let entries = vec![
            exact("in", INPUT, 2, json!({}), json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096, "k_order": "fitq2"})),
            exact("core", CORE, 3, json!({"partial": 4096 * n * 4}), json!({"abi_version": 1, "fitq_abi": 1, "input_features": k,
                "output_features": n, "bits": 6, "codebook": "fitq_q4k6", "sharded_side": 1, "rotation_count": 1,
                "max_rows": 4096, "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4})),
            exact("out", OUTPUT, 2, json!({}), json!({"features": n, "output_dtype": "bf16", "max_rows": 4096})),
        ];
        // The input step is compiled for a wider matrix of the group (as qkv's serves z), or for this one.
        let shared = decode_entries(&record, ["int8_in", "int8"], 64, 2 * n);
        let owner = decode_entries(&record, ["own_in", "own"], 64, n);
        let entries = [entries, shared.into(), owner.into()].concat();
        fixture.register_programs(&library, &entries).unwrap();
        let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
        let own = DenseTrellisPolicy { a8_decode: Some(A8DecodeNames { input: "own_in".into(), core: "own".into() }), ..policy.clone() };
        let mut d = DenseTrellisDispatch::load(&programs, policy, 128, TrellisDType::Bf16).unwrap();
        assert_eq!((d.a8_decode_scratch_bytes(), d.input_program(DispatchStep::Decode)), (None, "in"));
        assert!(d.bind_a8_decode(&programs, 65).is_err() && d.bind_a8_decode(&programs, 0).is_err());
        d.bind_a8_decode(&programs, 64).unwrap();
        let scratch = d.a8_decode_scratch_bytes().unwrap();
        assert_eq!(scratch, fitq_a8_decode_scratch_bytes(64, k, 2 * n).unwrap(), "the input step's");
        assert_eq!([DispatchStep::Decode, DispatchStep::Prefill].map(|step| d.input_program(step)), ["int8_in", "in"]);
        assert!(d.reuses_input(DispatchStep::Decode));
        let mut base = 0x1000_0000usize;
        let mut buf = |bytes: usize| {
            let b = Buffer { ptr: std::ptr::without_provenance_mut(base), bytes, device_id: 0, flags: 0 };
            base += (bytes + 0xfff) & !0xfff;
            b
        };
        let rows = 128;
        let b = DenseTrellisBuffers { input: buf(rows * k * 2), suh: buf(k * 2), rotated: buf(rows * k * 2),
            pointer_table: buf(8), payload: buf(d.native.payload_bytes()), scales: buf(d.workspace().block_scales),
            partial: buf(d.native.partial_bytes(rows)), accumulator: buf(rows * n * 4), svh: buf(n * 2), fused: buf(64),
            a8: buf(scratch), a8_decode: buf(64) };
        let out = buf(rows * n * 2);
        let core_pointers = |step: InputStep, dispatch, rows: usize| {
            fixture.record_program_launches(&library).unwrap();
            d.local_from(rows, b, step, dispatch, out, None, std::ptr::null_mut()).map(|()| {
                let launches = fixture.program_launches(&library).unwrap();
                (launches.iter().map(|l| l.ptrs[..3].to_vec()).collect::<Vec<_>>(), launches[launches.len() - 2].scalars[0])
            })
        };
        let [input, core, egress] = [[b.input, b.suh, b.a8], [b.payload, b.a8, b.accumulator], [b.accumulator, b.svh, out]]
            .map(|launch| launch.map(|b| b.ptr as usize).to_vec());
        for rows in [1usize, 8, 17, 64] {
            assert!(d.local_rotates_first(rows, false, DispatchStep::Decode));
            for (step, launches) in [(InputStep::Rotate, vec![input.clone(), core.clone(), egress.clone()]),
                (InputStep::Reuse, vec![core.clone(), egress.clone()])] {
                assert_eq!(core_pointers(step, DispatchStep::Decode, rows).unwrap(), (launches, rows as u64), "rows {rows}");
            }
        }
        assert!(core_pointers(InputStep::Rotate, DispatchStep::Decode, 65).is_err(), "never the 16-bit core instead");
        let (prefill, _) = core_pointers(InputStep::Rotate, DispatchStep::Prefill, 128).unwrap();
        assert!(!prefill.concat().contains(&(b.a8.ptr as usize)), "prefill keeps its own core");
        let header = crate::DecodeStepHeaderDeviceRef::from_buffer(buf(16)).unwrap();
        assert!(d.local_from(8, b, InputStep::Rotate, DispatchStep::Decode, out, Some(header), std::ptr::null_mut()).is_err());
        // The counters' owner launches after its own input step only.
        let mut d = DenseTrellisDispatch::load(&programs, own, 128, TrellisDType::Bf16).unwrap();
        d.bind_a8_decode(&programs, 64).unwrap();
        assert!(!d.reuses_input(DispatchStep::Decode) && d.reuses_input(DispatchStep::Prefill));
        d.local_from(8, b, InputStep::Rotate, DispatchStep::Decode, out, None, std::ptr::null_mut()).unwrap();
        assert!(d.local_from(8, b, InputStep::Reuse, DispatchStep::Decode, out, None, std::ptr::null_mut()).is_err());
    }

    #[test]
    fn fitq_a8_decode_striped_launches_64_plus_64_on_side1_and_side2_and_fails_closed_on_live() {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.accept_program_launches(&library).unwrap();
        let (k, n) = (128usize, 256usize);
        let exact = |name: &str, pointers: &[&str], scalars: usize, scratch: serde_json::Value, geometry: serde_json::Value| {
            json!({"name": name, "capacity_rows": 4096, "scratch_bytes_at_capacity": scratch, "geometry": geometry,
                "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": vec![json!({"type": "int32"}); scalars]})
        };
        for side in [1usize, 2] {
            let policy = DenseTrellisPolicy {
                shape: "glimmer_proj".into(), input: k, output: n, side, bits: 6,
                codebook: "fitq_q4k6".into(), native: "core".into(), native_input: "in".into(), output_program: "out".into(),
                fused_program: None, fused_f32_program: None, a8_program: None,
                a8_decode: Some(A8DecodeNames { input: "int8_in".into(), core: "int8".into() }),
            };
            let record = json!({"input_features": k, "output_features": n, "bits": 6, "codebook": "fitq_q4k6", "sharded_side": side});
            let base = vec![
                exact("in", INPUT, 2, json!({}), json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096, "k_order": "fitq2"})),
                exact("core", CORE, 3, json!({"partial": 4096 * n * 4}), json!({"abi_version": 1, "fitq_abi": 1, "input_features": k,
                    "output_features": n, "bits": 6, "codebook": "fitq_q4k6", "sharded_side": side, "rotation_count": 1,
                    "max_rows": 4096, "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4})),
                exact("out", OUTPUT, 2, json!({}), json!({"features": n, "output_dtype": "bf16", "max_rows": 4096})),
            ];
            let a8 = decode_entries(&record, ["int8_in", "int8"], 64, n);
            let entries = [base, a8.into()].concat();
            let manifest = json!({
                "families": {"dense_trellis_k6": {"abi_version": 1, "fitq_abi": 1, "row_policies": [{
                    "shape": "glimmer_proj", "input_features": k, "output_features": n, "sharded_side": side,
                    "bits": 6, "codebook": "fitq_q4k6", "native_program": "core", "native_input": "in",
                    "output_program": "out", "a8_decode_input": "int8_in", "a8_decode_program": "int8",
                }]}},
                "programs": entries.iter().map(|e| {
                    let mut c = e.clone();
                    c["name"] = json!(format!("dense_trellis_k6_{}", c["name"].as_str().unwrap()));
                    c
                }).collect::<Vec<_>>(),
            });
            let bundle = validate_package_a8_decode_striped(&manifest, k, n, side, 6, "fitq_q4k6", 512).unwrap().unwrap();
            assert_eq!(bundle.capacity_rows, 64);
            assert_eq!(bundle.scratch, fitq_a8_decode_scratch_bytes(64, k, n).unwrap());
            assert!(validate_package_a8_decode_striped(&manifest, k, n, side, 6, "fitq_q4k6", 513).is_err());

            fixture.register_programs(&library, &entries).unwrap();
            let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
            let mut d = DenseTrellisDispatch::load_base_only(&programs, policy, 128, TrellisDType::Bf16).unwrap();
            d.bind_a8_decode_core(&programs).unwrap();
            assert!(d.has_a8_decode());
            let mut base_addr = 0x2000_0000usize;
            let mut buf = |bytes: usize| {
                let b = Buffer { ptr: std::ptr::without_provenance_mut(base_addr), bytes, device_id: 0, flags: 0 };
                base_addr += (bytes + 0xfff) & !0xfff;
                b
            };
            let rows = 128;
            let b = DenseTrellisBuffers { input: buf(rows * k * 2), suh: buf(k * 2), rotated: buf(rows * k * 2),
                pointer_table: buf(8), payload: buf(d.native.payload_bytes()), scales: buf(d.workspace().block_scales),
                partial: buf(d.native.partial_bytes(rows)), accumulator: buf(rows * n * 4), svh: buf(n * 2), fused: buf(64),
                a8: buf(64), a8_decode: buf(bundle.scratch) };
            let out = buf(rows * n * 2);

            // Single stripe (<= 64 rows): 1 input + 1 core (+ 1 egress on side 1).
            fixture.record_program_launches(&library).unwrap();
            if side == 1 {
                d.local_a8_decode(48, b, out, std::ptr::null_mut()).unwrap();
            } else {
                d.core_a8_decode(48, b, std::ptr::null_mut()).unwrap();
            }
            let l48 = fixture.program_launches(&library).unwrap();
            assert_eq!(l48.len(), if side == 1 { 3 } else { 2 }, "side={side} single stripe");
            assert_eq!(l48[0].scalars[0], 48);
            assert_eq!(l48[1].scalars[0], 48);

            // Two stripes (65..=128 rows, e.g. 96 = 64 + 32): each stripe runs input then core
            // with stripe-2 input/accumulator shifted by 64 rows, followed by full egress on side 1.
            fixture.record_program_launches(&library).unwrap();
            if side == 1 {
                d.local_a8_decode(96, b, out, std::ptr::null_mut()).unwrap();
            } else {
                d.core_a8_decode(96, b, std::ptr::null_mut()).unwrap();
            }
            let l96 = fixture.program_launches(&library).unwrap();
            assert_eq!(l96.len(), if side == 1 { 5 } else { 4 }, "side={side} two stripes");
            assert_eq!((l96[0].scalars[0], l96[1].scalars[0]), (64, 64));
            assert_eq!((l96[2].scalars[0], l96[3].scalars[0]), (32, 32));
            assert_eq!(l96[2].ptrs[0] - l96[0].ptrs[0], 64 * k * 2, "stripe-2 input row offset");
            assert_eq!(l96[3].ptrs[2] - l96[1].ptrs[2], 64 * n * 4, "stripe-2 accum row offset");
            assert_eq!(l96[0].ptrs[2], b.a8_decode.ptr as usize);
            assert_eq!(l96[2].ptrs[2], b.a8_decode.ptr as usize);

            // Without *_live twins in manifest, bucketed live step header must fail closed.
            let header = crate::DecodeStepHeaderDeviceRef::from_buffer(buf(16)).unwrap();
            assert!(!d.has_a8_decode_live());
            assert!(d.core_a8_decode_live(32, b, Some(header), std::ptr::null_mut()).is_err());
            if side == 1 {
                assert!(d.local_a8_decode_live(32, b, out, Some(header), std::ptr::null_mut()).is_err());
            }
            let route = if side == 1 { TrellisRoute::Local } else { TrellisRoute::Core };
            let missing = d.bind_a8_decode_live(&programs, route, &[1, 64], side == 1);
            assert!(
                missing.iter().any(|m| m == "int8_in_live")
                    && missing.iter().any(|m| m == "int8_live"),
                "{missing:?}"
            );
            assert!(!d.has_a8_decode_live());
        }
    }

    #[test]
    fn fitq_a8_decode_live_validates_binds_and_launches_single_and_two_stripe() {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.accept_program_launches(&library).unwrap();
        let (k, n) = (128usize, 256usize);
        let exact = |name: &str, pointers: &[&str], scalars: usize, scratch: serde_json::Value, geometry: serde_json::Value| {
            json!({"name": name, "capacity_rows": 4096, "scratch_bytes_at_capacity": scratch, "geometry": geometry,
                "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": vec![json!({"type": "int32"}); scalars]})
        };
        let make_live = |spec: &serde_json::Value| {
            let mut live = spec.clone();
            live["name"] = json!(crate::live_program_name(spec["name"].as_str().unwrap()));
            live["pointers"].as_array_mut().unwrap().push(json!({"name": crate::LIVE_ROWS_POINTER}));
            live["geometry"]["live_rows"] = json!(true);
            live
        };

        for side in [1usize, 2] {
            let policy = DenseTrellisPolicy {
                shape: "glimmer_proj".into(), input: k, output: n, side, bits: 6,
                codebook: "fitq_q4k6".into(), native: "core".into(), native_input: "in".into(), output_program: "out".into(),
                fused_program: None, fused_f32_program: None, a8_program: None,
                a8_decode: Some(A8DecodeNames { input: "int8_in".into(), core: "int8".into() }),
            };
            let record = json!({"input_features": k, "output_features": n, "bits": 6, "codebook": "fitq_q4k6", "sharded_side": side});
            let out_spec = exact("out", OUTPUT, 2, json!({}), json!({"features": n, "output_dtype": "bf16", "max_rows": 4096}));
            let out_live = make_live(&out_spec);
            let base = vec![
                exact("in", INPUT, 2, json!({}), json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096, "k_order": "fitq2"})),
                exact("core", CORE, 3, json!({"partial": 4096 * n * 4}), json!({"abi_version": 1, "fitq_abi": 1, "input_features": k,
                    "output_features": n, "bits": 6, "codebook": "fitq_q4k6", "sharded_side": side, "rotation_count": 1,
                    "max_rows": 4096, "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4})),
                out_spec,
                out_live,
            ];
            let a8 = decode_entries(&record, ["int8_in", "int8"], 64, n);
            let a8_live = [make_live(&a8[0]), make_live(&a8[1])];
            let entries = [base, a8.into(), a8_live.clone().into()].concat();
            let build_manifest = |progs: &[serde_json::Value]| {
                json!({
                    "families": {"dense_trellis_k6": {"abi_version": 1, "fitq_abi": 1, "row_policies": [{
                        "shape": "glimmer_proj", "input_features": k, "output_features": n, "sharded_side": side,
                        "bits": 6, "codebook": "fitq_q4k6", "native_program": "core", "native_input": "in",
                        "output_program": "out", "a8_decode_input": "int8_in", "a8_decode_program": "int8",
                    }]}},
                    "programs": progs.iter().map(|e| {
                        let mut c = e.clone();
                        c["name"] = json!(format!("dense_trellis_k6_{}", c["name"].as_str().unwrap()));
                        c
                    }).collect::<Vec<_>>(),
                })
            };

            // Offline manifest validation: complete, absent, partial, ABI-mismatched, and bounds.
            let full_m = build_manifest(&entries);
            let b64 = validate_package_a8_decode_live(&full_m, k, n, side, 6, "fitq_q4k6", 64).unwrap().unwrap();
            assert_eq!(b64.programs, ["dense_trellis_k6_int8_in_live", "dense_trellis_k6_int8_live"]);
            assert!(validate_package_a8_decode_live(&full_m, k, n, side, 6, "fitq_q4k6", 0).is_err());
            assert!(validate_package_a8_decode_live(&full_m, k, n, side, 6, "fitq_q4k6", 65).is_err());
            let b128 = validate_package_a8_decode_live_striped(&full_m, k, n, side, 6, "fitq_q4k6", 512).unwrap().unwrap();
            assert_eq!(b128.scratch, fitq_a8_decode_scratch_bytes(64, k, n).unwrap());
            assert!(validate_package_a8_decode_live_striped(&full_m, k, n, side, 6, "fitq_q4k6", 513).is_err());

            // Absent both -> Ok(None).
            let without_live: Vec<_> = entries.iter()
                .filter(|e| !e["name"].as_str().unwrap().starts_with("int8") || !e["name"].as_str().unwrap().ends_with("_live"))
                .cloned().collect();
            assert_eq!(validate_package_a8_decode_live_striped(&build_manifest(&without_live), k, n, side, 6, "fitq_q4k6", 128).unwrap(), None);

            // Core twin without input twin -> fail closed (partial export);
            // shared input twin without core twin -> Ok(None) (no live twin for this projection).
            let core_only: Vec<_> = entries.iter().filter(|e| e["name"] != "int8_in_live").cloned().collect();
            assert!(validate_package_a8_decode_live_striped(&build_manifest(&core_only), k, n, side, 6, "fitq_q4k6", 64).is_err());
            let input_only: Vec<_> = entries.iter().filter(|e| e["name"] != "int8_live").cloned().collect();
            assert_eq!(validate_package_a8_decode_live_striped(&build_manifest(&input_only), k, n, side, 6, "fitq_q4k6", 64).unwrap(), None);

            // Malformed live twin (missing live_rows_ptr / live_rows flag / wrong scratch) -> fail closed.
            for (target, edit) in [
                ("int8_in_live", Box::new(|e: &mut serde_json::Value| { e["geometry"]["live_rows"] = json!(false); }) as Box<dyn Fn(&mut serde_json::Value)>),
                ("int8_live", Box::new(|e: &mut serde_json::Value| { e["pointers"].as_array_mut().unwrap().pop(); })),
                ("int8_live", Box::new(|e: &mut serde_json::Value| { e["scratch_bytes_at_capacity"]["scratch"] = json!(256); })),
                ("int8_live", Box::new(|e: &mut serde_json::Value| { e["geometry"]["counter_owner"] = json!(false); })),
            ] {
                let mut bad = entries.clone();
                edit(bad.iter_mut().find(|e| e["name"] == target).unwrap());
                assert!(validate_package_a8_decode_live_striped(&build_manifest(&bad), k, n, side, 6, "fitq_q4k6", 64).is_err());
            }

            // Runtime binding & dispatch.
            fixture.register_programs(&library, &entries).unwrap();
            let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
            let mut d = DenseTrellisDispatch::load_base_only(&programs, policy, 128, TrellisDType::Bf16).unwrap();
            let route = if side == 1 { TrellisRoute::Local } else { TrellisRoute::Core };
            // Must fail closed before base a8_decode pair is bound.
            assert!(!d.bind_a8_decode_live(&programs, route, &[1, 64], side == 2).is_empty());
            d.bind_a8_decode_core(&programs).unwrap();
            // Invalid bucket widths (0 or >128) fail closed without binding.
            assert!(!d.bind_a8_decode_live(&programs, route, &[0, 64], side == 2).is_empty());
            assert!(!d.bind_a8_decode_live(&programs, route, &[1, 129], side == 2).is_empty());
            assert!(!d.has_a8_decode_live());
            // Valid buckets 1..=128 bind cleanly.
            let issues = d.bind_a8_decode_live(&programs, route, &[1, 4, 8, 16, 32, 48, 64, 96, 128], side == 2);
            assert!(issues.is_empty(), "side={side} issues={issues:?}");
            assert!(d.has_a8_decode_live());
            assert!(d.a8_decode_live_covers(route, 1) && d.a8_decode_live_covers(route, 64) && d.a8_decode_live_covers(route, 128));
            assert!(!d.a8_decode_live_covers(route, 0) && !d.a8_decode_live_covers(route, 129));
            assert_eq!(d.has_output_live(), true);

            let mut base_addr = 0x3000_0000usize;
            let mut buf = |bytes: usize| {
                let b = Buffer { ptr: std::ptr::without_provenance_mut(base_addr), bytes, device_id: 0, flags: 0 };
                base_addr += (bytes + 0xfff) & !0xfff;
                b
            };
            let rows = 128;
            let b = DenseTrellisBuffers { input: buf(rows * k * 2), suh: buf(k * 2), rotated: buf(rows * k * 2),
                pointer_table: buf(8), payload: buf(d.native.payload_bytes()), scales: buf(d.workspace().block_scales),
                partial: buf(d.native.partial_bytes(rows)), accumulator: buf(rows * n * 4), svh: buf(n * 2), fused: buf(64),
                a8: buf(b128.scratch), a8_decode: buf(b128.scratch) };
            let out = buf(rows * n * 2);
            let hdr_buf = buf(16);
            let header = crate::DecodeStepHeaderDeviceRef::from_buffer(hdr_buf).unwrap();

            // Single stripe (bucket 48): input_live + core_live (+ output_live on side 1), all with live_rows_ptr.
            fixture.record_program_launches(&library).unwrap();
            if side == 1 {
                d.local_a8_decode_live(48, b, out, Some(header), std::ptr::null_mut()).unwrap();
            } else {
                d.core_a8_decode_live(48, b, Some(header), std::ptr::null_mut()).unwrap();
            }
            let l48 = fixture.program_launches(&library).unwrap();
            assert_eq!(l48.len(), if side == 1 { 3 } else { 2 });
            for launch in &l48 {
                assert_eq!(launch.scalars[0], 48);
                assert_eq!(launch.ptrs[3], header.live_rows_ptr() as usize);
            }

            // Two stripes (bucket 96 = 64 + 32): Stripe 1 gets live_rows_ptr, Stripe 2 gets stripe2_live_rows_ptr,
            // egress gets full 96 rows + live_rows_ptr.
            fixture.record_program_launches(&library).unwrap();
            if side == 1 {
                d.local_a8_decode_live(96, b, out, Some(header), std::ptr::null_mut()).unwrap();
            } else {
                d.core_a8_decode_live(96, b, Some(header), std::ptr::null_mut()).unwrap();
            }
            let l96 = fixture.program_launches(&library).unwrap();
            assert_eq!(l96.len(), if side == 1 { 5 } else { 4 });
            assert_eq!((l96[0].scalars[0], l96[1].scalars[0]), (64, 64));
            assert_eq!((l96[2].scalars[0], l96[3].scalars[0]), (32, 32));
            assert_eq!(l96[0].ptrs[3], header.live_rows_ptr() as usize);
            assert_eq!(l96[1].ptrs[3], header.live_rows_ptr() as usize);
            assert_eq!(l96[2].ptrs[3], header.stripe2_live_rows_ptr() as usize);
            assert_eq!(l96[3].ptrs[3], header.stripe2_live_rows_ptr() as usize);
            assert_eq!(l96[2].ptrs[0] - l96[0].ptrs[0], 64 * k * 2);
            assert_eq!(l96[3].ptrs[2] - l96[1].ptrs[2], 64 * n * 4);
            if side == 1 {
                assert_eq!(l96[4].scalars[0], 96);
                assert_eq!(l96[4].ptrs[3], header.live_rows_ptr() as usize);
                // Qwen4-style local_from with Some(header) supports 1..=64 and refuses >64 or counter_owner Reuse.
                assert!(d.local_rotates_first(64, true, DispatchStep::Decode));
                assert!(!d.local_rotates_first(65, true, DispatchStep::Decode));
                fixture.record_program_launches(&library).unwrap();
                d.local_from(32, b, InputStep::Rotate, DispatchStep::Decode, out, Some(header), std::ptr::null_mut()).unwrap();
                let lf = fixture.program_launches(&library).unwrap();
                assert_eq!(lf.len(), 3);
                assert!(lf.iter().all(|l| l.ptrs[3] == header.live_rows_ptr() as usize && l.scalars[0] == 32));
                assert!(d.local_from(32, b, InputStep::Reuse, DispatchStep::Decode, out, Some(header), std::ptr::null_mut()).is_err());
                assert!(d.local_from(65, b, InputStep::Rotate, DispatchStep::Decode, out, Some(header), std::ptr::null_mut()).is_err());
                // In-place output aliasing b.input is valid across serialized core -> output stages
                // on both exact and live-row paths.
                d.local_a8_decode_live(32, b, b.input, None, std::ptr::null_mut()).unwrap();
                d.local_a8_decode_live(32, b, b.input, Some(header), std::ptr::null_mut()).unwrap();
                d.local_from(32, b, InputStep::Rotate, DispatchStep::Decode, b.input, Some(header), std::ptr::null_mut()).unwrap();

                // Output overlapping payload, input signs (suh), INT8 scratch, accumulator, or svh
                // must fail closed with zero launches for BOTH exact (None) and live (Some) paths.
                for (label, alias_ptr) in [
                    ("payload", b.payload.ptr),
                    ("suh", b.suh.ptr),
                    ("a8_decode", b.a8_decode.ptr),
                    ("accumulator", b.accumulator.ptr),
                    ("svh", b.svh.ptr),
                ] {
                    let bad_out = Buffer { ptr: alias_ptr, bytes: out.bytes, device_id: 0, flags: 0 };
                    for hdr in [None, Some(header)] {
                        fixture.record_program_launches(&library).unwrap();
                        let err = d.local_a8_decode_live(32, b, bad_out, hdr, std::ptr::null_mut()).unwrap_err();
                        assert!(
                            matches!(err, DenseTrellisError::Invalid("overlapping buffers")),
                            "{label} hdr={}: unexpected err {err:?}", hdr.is_some()
                        );
                        assert!(fixture.program_launches(&library).unwrap().is_empty(), "{label}");
                    }
                }
                for (label, alias_ptr) in [
                    ("payload", b.payload.ptr),
                    ("suh", b.suh.ptr),
                    ("a8", b.a8.ptr),
                    ("accumulator", b.accumulator.ptr),
                    ("svh", b.svh.ptr),
                ] {
                    let bad_out = Buffer { ptr: alias_ptr, bytes: out.bytes, device_id: 0, flags: 0 };
                    fixture.record_program_launches(&library).unwrap();
                    let err = d.local_from(32, b, InputStep::Rotate, DispatchStep::Decode, bad_out, Some(header), std::ptr::null_mut()).unwrap_err();
                    assert!(
                        matches!(err, DenseTrellisError::Invalid("overlapping buffers")),
                        "local_from {label}: unexpected err {err:?}"
                    );
                    assert!(fixture.program_launches(&library).unwrap().is_empty(), "local_from {label}");
                }
            }

            // Header overlap and wrong device fail closed with zero launches.
            let overlap_hdr = crate::DecodeStepHeaderDeviceRef::from_buffer(Buffer {
                ptr: out.ptr, bytes: 16, device_id: 0, flags: 0,
            }).unwrap();
            let wrong_dev_hdr = crate::DecodeStepHeaderDeviceRef::from_buffer(Buffer {
                device_id: 1, ..hdr_buf
            }).unwrap();
            fixture.record_program_launches(&library).unwrap();
            assert!(d.core_a8_decode_live(32, b, Some(wrong_dev_hdr), std::ptr::null_mut()).is_err());
            if side == 1 {
                assert!(d.local_a8_decode_live(32, b, out, Some(overlap_hdr), std::ptr::null_mut()).is_err());
            }
            assert!(fixture.program_launches(&library).unwrap().is_empty());
        }
    }

    #[test]
    fn fitq_a8_decode_from_live_supports_rotate_and_non_owner_reuse_and_fails_closed() {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.accept_program_launches(&library).unwrap();
        let (k, n) = (128usize, 256usize);
        let exact = |name: &str, pointers: &[&str], scalars: usize, scratch: serde_json::Value, geometry: serde_json::Value| {
            json!({"name": name, "capacity_rows": 4096, "scratch_bytes_at_capacity": scratch, "geometry": geometry,
                "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": vec![json!({"type": "int32"}); scalars]})
        };
        let make_live = |spec: &serde_json::Value| {
            let mut live = spec.clone();
            live["name"] = json!(crate::live_program_name(spec["name"].as_str().unwrap()));
            live["pointers"].as_array_mut().unwrap().push(json!({"name": crate::LIVE_ROWS_POINTER}));
            live["geometry"]["live_rows"] = json!(true);
            live
        };

        let out_spec = exact("out", OUTPUT, 2, json!({}), json!({"features": n, "output_dtype": "bf16", "max_rows": 4096}));
        let out_live = make_live(&out_spec);
        let base_s1 = vec![
            exact("in", INPUT, 2, json!({}), json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096, "k_order": "fitq2"})),
            exact("core_s1", CORE, 3, json!({"partial": 4096 * n * 4}), json!({"abi_version": 1, "fitq_abi": 1, "input_features": k,
                "output_features": n, "bits": 6, "codebook": "fitq_q4k6", "sharded_side": 1, "rotation_count": 1,
                "max_rows": 4096, "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4})),
            exact("core_s2", CORE, 3, json!({"partial": 4096 * n * 4}), json!({"abi_version": 1, "fitq_abi": 1, "input_features": k,
                "output_features": n, "bits": 6, "codebook": "fitq_q4k6", "sharded_side": 2, "rotation_count": 1,
                "max_rows": 4096, "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4})),
            out_spec,
            out_live,
        ];
        let rec_s1 = json!({"input_features": k, "output_features": n, "bits": 6, "codebook": "fitq_q4k6", "sharded_side": 1});
        let rec_s2 = json!({"input_features": k, "output_features": n, "bits": 6, "codebook": "fitq_q4k6", "sharded_side": 2});
        // Non-counter-owner (shared input step compiled for wider 2*n owner) and counter-owner (owner == n).
        let shared = decode_entries(&rec_s1, ["shared_in", "shared_core"], 64, 2 * n);
        let shared_live = [make_live(&shared[0]), make_live(&shared[1])];
        let owner = decode_entries(&rec_s1, ["own_in", "own_core"], 64, n);
        let owner_live = [make_live(&owner[0]), make_live(&owner[1])];
        let side2 = decode_entries(&rec_s2, ["s2_in", "s2_core"], 64, 2 * n);
        let entries = [base_s1, shared.into(), shared_live.into(), owner.into(), owner_live.into(), side2.into()].concat();
        fixture.register_programs(&library, &entries).unwrap();
        let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();

        let mk_policy = |native: &str, side: usize, input: &str, core: &str| DenseTrellisPolicy {
            shape: "nemo_dsa".into(), input: k, output: n, side, bits: 6,
            codebook: "fitq_q4k6".into(), native: native.into(), native_input: "in".into(), output_program: "out".into(),
            fused_program: None, fused_f32_program: None, a8_program: None,
            a8_decode: Some(A8DecodeNames { input: input.into(), core: core.into() }),
        };

        let mut d_reuse = DenseTrellisDispatch::load_base_only(&programs, mk_policy("core_s1", 1, "shared_in", "shared_core"), 128, TrellisDType::Bf16).unwrap();
        d_reuse.bind_a8_decode_core(&programs).unwrap();
        assert!(d_reuse.reuses_input(DispatchStep::Decode));

        let mut d_owner = DenseTrellisDispatch::load_base_only(&programs, mk_policy("core_s1", 1, "own_in", "own_core"), 128, TrellisDType::Bf16).unwrap();
        d_owner.bind_a8_decode_core(&programs).unwrap();
        assert!(!d_owner.reuses_input(DispatchStep::Decode));
        assert!(d_owner.bind_a8_decode_live(&programs, TrellisRoute::Local, &[1, 64], true).is_empty());

        let mut d_s2 = DenseTrellisDispatch::load_base_only(&programs, mk_policy("core_s2", 2, "s2_in", "s2_core"), 128, TrellisDType::Bf16).unwrap();
        d_s2.bind_a8_decode_core(&programs).unwrap();

        let scratch_bytes = d_reuse.a8_decode_scratch_bytes().unwrap();
        let mut base_addr = 0x4000_0000usize;
        let mut buf = |bytes: usize| {
            let b = Buffer { ptr: std::ptr::without_provenance_mut(base_addr), bytes, device_id: 0, flags: 0 };
            base_addr += (bytes + 0xfff) & !0xfff;
            b
        };
        let rows = 128;
        let b = DenseTrellisBuffers {
            input: buf(rows * k * 2), suh: buf(k * 2), rotated: buf(rows * k * 2),
            pointer_table: buf(8), payload: buf(d_reuse.native.payload_bytes()), scales: buf(d_reuse.workspace().block_scales),
            partial: buf(d_reuse.native.partial_bytes(rows)), accumulator: buf(rows * n * 4), svh: buf(n * 2), fused: buf(64),
            a8: buf(64), a8_decode: buf(scratch_bytes),
        };
        let out = buf(rows * n * 2);
        let hdr_buf = buf(16);
        let header = crate::DecodeStepHeaderDeviceRef::from_buffer(hdr_buf).unwrap();

        // Unbound live twins fail closed on Reuse with zero launches.
        fixture.record_program_launches(&library).unwrap();
        assert!(d_reuse.local_a8_decode_from_live(32, b, InputStep::Reuse, out, Some(header), std::ptr::null_mut()).is_err());
        assert!(fixture.program_launches(&library).unwrap().is_empty());

        // Bind live twins across 1..=128.
        assert!(d_reuse.bind_a8_decode_live(&programs, TrellisRoute::Local, &[1, 32, 64, 96, 128], true).is_empty());

        // Rotate: 32 rows -> 3 launches (exact & live); 96 rows -> 5 launches (exact & live).
        for (hdr, want_live) in [(None, false), (Some(header), true)] {
            fixture.record_program_launches(&library).unwrap();
            d_reuse.local_a8_decode_from_live(32, b, InputStep::Rotate, out, hdr, std::ptr::null_mut()).unwrap();
            let l32 = fixture.program_launches(&library).unwrap();
            assert_eq!(l32.len(), 3);
            if want_live {
                assert!(l32.iter().all(|l| l.ptrs[3] == header.live_rows_ptr() as usize));
            }
            fixture.record_program_launches(&library).unwrap();
            d_reuse.local_a8_decode_from_live(96, b, InputStep::Rotate, out, hdr, std::ptr::null_mut()).unwrap();
            let l96 = fixture.program_launches(&library).unwrap();
            assert_eq!(l96.len(), 5);
            if want_live {
                assert_eq!(l96[0].ptrs[3], header.live_rows_ptr() as usize);
                assert_eq!(l96[2].ptrs[3], header.stripe2_live_rows_ptr() as usize);
                assert_eq!(l96[4].ptrs[3], header.live_rows_ptr() as usize);
            }
        }

        // Reuse on non-counter-owner: skips input step -> strictly 2 launches (core + egress), exact & live.
        for (hdr, want_live) in [(None, false), (Some(header), true)] {
            fixture.record_program_launches(&library).unwrap();
            d_reuse.local_a8_decode_from_live(32, b, InputStep::Reuse, out, hdr, std::ptr::null_mut()).unwrap();
            let lr = fixture.program_launches(&library).unwrap();
            assert_eq!(lr.len(), 2, "reuse must skip input launch");
            assert_eq!(lr[0].ptrs[..3], [b.payload.ptr as usize, b.a8_decode.ptr as usize, b.accumulator.ptr as usize]);
            assert_eq!(lr[1].ptrs[..3], [b.accumulator.ptr as usize, b.svh.ptr as usize, out.ptr as usize]);
            assert_eq!((lr[0].scalars[0], lr[1].scalars[0]), (32, 32));
            if want_live {
                assert_eq!(lr[0].ptrs[3], header.live_rows_ptr() as usize);
                assert_eq!(lr[1].ptrs[3], header.live_rows_ptr() as usize);
            }
        }

        // Fail closed with zero launches: counter_owner Reuse, rows > 64 Reuse, side 2 Reuse,
        // overlapping output, overlapping header, and wrong device.
        let overlap_out = Buffer { ptr: b.a8_decode.ptr, ..out };
        let overlap_hdr = crate::DecodeStepHeaderDeviceRef::from_buffer(Buffer { ptr: out.ptr, bytes: 16, device_id: 0, flags: 0 }).unwrap();
        let wrong_dev_hdr = crate::DecodeStepHeaderDeviceRef::from_buffer(Buffer { device_id: 1, ..hdr_buf }).unwrap();
        fixture.record_program_launches(&library).unwrap();
        assert!(d_owner.local_a8_decode_from_live(32, b, InputStep::Reuse, out, None, std::ptr::null_mut()).is_err());
        assert!(d_owner.local_a8_decode_from_live(32, b, InputStep::Reuse, out, Some(header), std::ptr::null_mut()).is_err());
        assert!(d_reuse.local_a8_decode_from_live(65, b, InputStep::Reuse, out, None, std::ptr::null_mut()).is_err());
        assert!(d_reuse.local_a8_decode_from_live(65, b, InputStep::Reuse, out, Some(header), std::ptr::null_mut()).is_err());
        assert!(d_s2.local_a8_decode_from_live(32, b, InputStep::Reuse, out, None, std::ptr::null_mut()).is_err());
        assert!(d_reuse.local_a8_decode_from_live(32, b, InputStep::Reuse, overlap_out, None, std::ptr::null_mut()).is_err());
        assert!(d_reuse.local_a8_decode_from_live(32, b, InputStep::Reuse, overlap_out, Some(header), std::ptr::null_mut()).is_err());
        assert!(d_reuse.local_a8_decode_from_live(32, b, InputStep::Reuse, out, Some(overlap_hdr), std::ptr::null_mut()).is_err());
        assert!(d_reuse.local_a8_decode_from_live(32, b, InputStep::Reuse, out, Some(wrong_dev_hdr), std::ptr::null_mut()).is_err());
        assert!(fixture.program_launches(&library).unwrap().is_empty());
    }

    #[test]
    fn package_a8_bundle_is_separate_typed_and_fails_closed() {
        for (book, bits, side) in [("fitq_q4k6", 6, 1), ("fitq_plain8", 8, 2)] {
            let policy = row(book, bits, side, true);
            let ok = manifest(policy.clone(), vec![a8_entry(&policy, 4096)]);
            let bundle = validate_package_a8(&ok, 4096, 1024, side, bits, book, 4096).unwrap().unwrap();
            assert_eq!(bundle, A8Bundle { programs: vec!["dense_trellis_k6_core_a8".into()], capacity_rows: 4096,
                scratch: 27803648 });
            assert!(validate_package_a8(&ok, 4096, 1024, side, bits, book, 4097).is_err());
            assert!(validate_package_a8(&ok, 4096, 1024, side, bits, book, 0).is_err());
            // Each mismatching record field fails closed.
            let edits: [(&str, serde_json::Value); 8] = [
                ("/scratch_bytes_at_capacity/scratch", json!(27803648 - 256)),
                ("/geometry/activation_precision", json!("bf16")),
                ("/geometry/fused_h128_ingress", json!(false)),
                ("/geometry/codebook", json!("mul1")),
                ("/geometry/output_features", json!(2048)),
                ("/geometry/sharded_side", json!(3 - side)),
                ("/geometry/exact_row_cap", json!(2048)),
                ("/pointers/0/name", json!("rotated_inputs")),
            ];
            for (path, value) in edits {
                let mut entry = a8_entry(&policy, 4096);
                *entry.pointer_mut(path).unwrap() = value;
                assert!(validate_package_a8(&manifest(policy.clone(), vec![entry]), 4096, 1024, side, bits, book, 64)
                    .is_err(), "{path}");
            }
            // A named but missing record fails; a policy without one is `None` (exact only).
            assert!(validate_package_a8(&manifest(policy, vec![]), 4096, 1024, side, bits, book, 64).is_err());
            let exact = manifest(row(book, bits, side, false), vec![]);
            assert_eq!(validate_package_a8(&exact, 4096, 1024, side, bits, book, 64).unwrap(), None);
        }
    }

    #[test]
    fn declared_manifest_programs_collects_every_dense_section_and_fails_closed() {
        use std::collections::BTreeSet;
        let core = json!({
            "row_policies": [
                {
                    "shape": "kda_qkvg_tp2", "input_features": 7168, "output_features": 6144,
                    "sharded_side": 1, "codebook": "mcg",
                    "native_input": "trellis_input_k7168_bf16",
                    "native_program": "trellis_kda_qkvg_tp2_mcg",
                    "output_program": "trellis_output_n6144_bf16",
                    "grouped": {
                        "groups": 4, "max_rows": 4096,
                        "native_input": "trellis_input_k7168_bf16_g4",
                        "native_program": "trellis_kda_qkvg_tp2_mcg_g4",
                        "output_program": "trellis_output_n6144_bf16_g4"
                    }
                },
                {
                    "shape": "glimmer_q", "input_features": 6656, "output_features": 4096,
                    "sharded_side": 1, "codebook": "fitq_q4k6",
                    "native_input": "trellis_input_k6656_bf16_fitq2",
                    "native_program": "trellis_glimmer_q_fitq_q4k6",
                    "output_program": "trellis_output_n4096_bf16",
                    "a8_program": "trellis_glimmer_q_fitq_q4k6_a8",
                    "a8_decode_input": "trellis_input_k6656_fitq_q4k6_a8_decode",
                    "a8_decode_program": "trellis_glimmer_q_fitq_q4k6_a8_decode"
                },
                {
                    "shape": "qwen4moe_kv_shared_gate_up", "input_features": 2048, "output_features": 512,
                    "sharded_side": 1, "bits": 8, "codebook": "fitq_plain8",
                    "native_input": "trellis_input_k2048_bf16_fitq2",
                    "native_program": "trellis_qwen4moe_kv_shared_gate_up_fitq_plain8_k8",
                    "output_program": "trellis_output_n512_bf16",
                    "fused_program": "trellis_qwen4moe_kv_shared_gate_up_fitq_plain8_k8_fused",
                    "fused_f32_program": "trellis_qwen4moe_kv_shared_gate_up_fitq_plain8_k8_fused_f32",
                    "a8_decode_input": "trellis_input_k2048_fitq_plain8_a8_decode",
                    "a8_decode_program": "trellis_qwen4moe_kv_shared_gate_up_fitq_plain8_k8_a8_decode"
                }
            ],
            "static_row_policies": [
                {
                    "shape": "ergo_qkv", "input_features": 8192, "output_features": 10240,
                    "sharded_side": 1, "bits": 6, "codebook": "mul1",
                    "native_input": "trellis_input_k8192_bf16",
                    "native_program": "trellis_ergo_qkv_mul1_static",
                    "output_program": "trellis_output_n10240_bf16"
                }
            ],
            "a8_decode_stacks": [
                {
                    "stack": "shared_gate_up", "input_features": 2048, "output_widths": [512, 512],
                    "bits": 6, "codebook": "fitq_q4k6",
                    "input_program": "trellis_input_k2048_fitq_q4k6_a8_decode",
                    "input_owner": 8192,
                    "core_program": "trellis_qwen4moe_shared_gate_up_fitq_q4k6_a8_decode",
                    "output_program": "trellis_output_qwen4moe_shared_gate_up"
                },
                {
                    "stack": "qkv_index", "input_features": 2048, "output_widths": [8192, 512, 512, 640],
                    "bits": 8, "codebook": "fitq_plain8",
                    "input_program": "trellis_input_qwen4moe_qkv_index_fitq_plain8_a8_decode",
                    "input_owner": 9856,
                    "core_program": "trellis_qwen4moe_qkv_index_fitq_plain8_k8_a8_decode",
                    "output_program": "trellis_output_qwen4moe_qkv_index"
                }
            ],
            "v41_programs": ["v41_h128_ingress_bf16"],
            "mul1_programs": ["mul1_decode_k6_s1_i2048_o248320_f32"]
        });
        let declared = declared_manifest_programs(&core).unwrap();
        let expected: BTreeSet<String> = [
            "trellis_input_k7168_bf16",
            "trellis_kda_qkvg_tp2_mcg",
            "trellis_output_n6144_bf16",
            "trellis_input_k7168_bf16_g4",
            "trellis_kda_qkvg_tp2_mcg_g4",
            "trellis_output_n6144_bf16_g4",
            "trellis_input_k6656_bf16_fitq2",
            "trellis_glimmer_q_fitq_q4k6",
            "trellis_output_n4096_bf16",
            "trellis_glimmer_q_fitq_q4k6_a8",
            "trellis_input_k6656_fitq_q4k6_a8_decode",
            "trellis_glimmer_q_fitq_q4k6_a8_decode",
            "trellis_input_k2048_bf16_fitq2",
            "trellis_qwen4moe_kv_shared_gate_up_fitq_plain8_k8",
            "trellis_output_n512_bf16",
            "trellis_qwen4moe_kv_shared_gate_up_fitq_plain8_k8_fused",
            "trellis_qwen4moe_kv_shared_gate_up_fitq_plain8_k8_fused_f32",
            "trellis_input_k2048_fitq_plain8_a8_decode",
            "trellis_qwen4moe_kv_shared_gate_up_fitq_plain8_k8_a8_decode",
            "trellis_input_k8192_bf16",
            "trellis_ergo_qkv_mul1_static",
            "trellis_output_n10240_bf16",
            "trellis_input_k2048_fitq_q4k6_a8_decode",
            "trellis_qwen4moe_shared_gate_up_fitq_q4k6_a8_decode",
            "trellis_output_qwen4moe_shared_gate_up",
            "trellis_input_qwen4moe_qkv_index_fitq_plain8_a8_decode",
            "trellis_qwen4moe_qkv_index_fitq_plain8_k8_a8_decode",
            "trellis_output_qwen4moe_qkv_index",
            "qwen4moe_shared_act_joined",
            "v41_h128_ingress_bf16",
            "mul1_decode_k6_s1_i2048_o248320_f32",
        ]
        .into_iter()
        .map(|stem| format!("dense_trellis_k6_{stem}"))
        .collect();
        assert_eq!(declared, expected);

        // Fail closed on missing row_policies, static_row_policies carrying a8_decode, or bad stacks.
        assert!(declared_manifest_programs(&json!({})).is_err());
        let mut static_a8_decode = core.clone();
        static_a8_decode["static_row_policies"][0]["codebook"] = json!("fitq_q4k6");
        static_a8_decode["static_row_policies"][0]["a8_decode_input"] = json!("in_a8d");
        static_a8_decode["static_row_policies"][0]["a8_decode_program"] = json!("core_a8d");
        assert!(declared_manifest_programs(&static_a8_decode).is_err());
        let mut bad_stacks = core.clone();
        bad_stacks["a8_decode_stacks"] = json!("not_an_array");
        assert!(declared_manifest_programs(&bad_stacks).is_err());
    }
}

#[cfg(test)]
mod partial_rows_tests {
    use super::*;

    /// The split-K partial row rule mirrors the pinned SparkInfer kernels: MCG/MUL1 split K
    /// only below `_PREFILL_MIN_ROWS`; the FITQ wide prefill also splits K (64x64 split-K mode
    /// and split-K tail, both writing `partial` by absolute row) whenever K spans >1 split, so
    /// an exact FITQ prefill slot needs the partial for every row (#491: CUDA 700 on 2x RTX).
    #[test]
    fn split_partial_rows_follow_the_pinned_kernels() {
        let native = include_str!("../../../../../third_party/sparkinfer/b12x/gemm/trellis_linear/_native.py");
        assert!(native.contains(&format!("_PREFILL_MIN_ROWS = {}", TRELLIS_PARTIAL_ROWS + 1)));
        let fitq = include_str!("../../../../../third_party/sparkinfer/b12x/gemm/trellis_linear/_fitq_linear.py");
        let wide = fitq.split("def _fitq_wide_prefill(").nth(1).unwrap().split("@cute.jit").next().unwrap();
        for split_k in ["self.fitq_wide.prefill_64_splitk(", "self.fitq_tail_sk.prefill_64_splitk_tail("] {
            let call = wide.split(split_k).nth(1).unwrap_or_else(|| panic!("{split_k} left the FITQ wide prefill"));
            assert!(call.split(')').next().unwrap().contains("partial"), "{split_k} writes the split partial");
        }
        assert!(fitq.contains("if rows > Int32(64):") && fitq.contains("self.splits > 1"));

        for rows in [1, 64, 129, 130, 512, 4096] {
            for (book, bits) in [("mcg", 6), ("mul1", 8), ("e4m3", 4)] {
                assert_eq!(trellis_partial_rows(book, bits, 8192, rows), rows.min(129), "{book}");
            }
            for (book, bits) in [("fitq_t4", 4), ("fitq_q4k6", 6), ("fitq_plain8", 8)] {
                assert_eq!(trellis_partial_rows(book, bits, 8192, rows), rows, "{book}");
                assert_eq!(trellis_partial_rows(book, bits, 1536, rows), rows, "{book} two splits");
                // One split: the wide prefill never takes a split-K route.
                assert_eq!(trellis_partial_rows(book, bits, 1024, rows), rows.min(129), "{book} one split");
            }
            // A codebook name only counts at its own width.
            assert_eq!(trellis_partial_rows("fitq_q4k6", 8, 8192, rows), rows.min(129));
        }
    }
}
