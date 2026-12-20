//! Typed coordinator and Spark FFI bindings for Ergo.
//!
//! Binds the exported CuTe programs for MXFP4 TP partial replies, coordinator
//! normalized combine, GQA QKV post-processing / paged full / sliding-window ring
//! attention, learned FP32 RMSNorm + residual gates, and compact H128 EXL3 rank
//! execution. Validates every manifest geometry, alignment, device identity,
//! byte extent, and writer aliasing contract before launching.

use crate::{
    programs::{Program, ProgramSpec, Programs, Scalar},
    CuteafdDeviceBuffer as Buffer,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{reply_ref::ReferenceFormat, ErgoSparkExl3Mode, GqaRowServingLayout as KvLayout, SparkReplyFormat};
use std::ffi::c_void;

pub mod bms_post;
pub mod bms_reader;
pub mod core_ops;

/// Every Ergo-native zero-waste entry point a bucketed decode graph dispatches,
/// with the shared ones the Ergo core launches (#300 W2). Each takes the
/// exact-row arguments plus a device `const uint32_t* live_rows_ptr`; rows at
/// or above `*live_rows_ptr` are skipped whole and a null pointer is the
/// exact-row entry point.
pub const ERGO_LIVE_DECODE_SYMBOLS: [&str; 5] = [
    "cuteafd_ergo_router_select_live",
    "cuteafd_cuda_relu_squared_bf16_inplace_live_async",
    "cuteafd_cuda_residual_add_f32_live_async",
    "cuteafd_load_narrow_f32_bf16_live",
    "cuteafd_add_tp2_shared_live_async",
];

impl crate::NativeLibrary {
    /// The Ergo zero-waste entry points this library does not export.
    pub fn ergo_missing_live_symbols(&self) -> Vec<String> {
        ERGO_LIVE_DECODE_SYMBOLS.iter().filter(|symbol| {
            // SAFETY: presence lookup only; the pointer is never called.
            unsafe { self.lib.get::<*const c_void>(symbol.as_bytes()).is_err() }
        }).map(|symbol| (*symbol).to_owned()).collect()
    }
}

/// Binds the validated zero-waste twin (`{name}_live`: the exact ABI plus a
/// trailing `live_rows_ptr`, geometry plus `live_rows: true`) of a bound Ergo
/// program from its own table on its own device. Startup binds twins only once
/// `--decode-graph-buckets` resolves active: unset, `auto` and `off` load no
/// `*_live` module and launch exactly the exact programs.
fn bind_live_twin<'a>(exact: &Program<'a>, live: &mut Option<Program<'a>>, pointers: &[&str]) -> Result<()> {
    if live.is_some() {
        return Ok(());
    }
    let name = crate::live_program_name(&exact.spec().name);
    let spec = exact.sibling_spec(&name)?
        .with_context(|| format!("bucketed Ergo decode requires {name}, which the package does not export"))?;
    crate::validate_live_twin(exact.spec(), spec, &[])?;
    let mut names = pointers.to_vec();
    names.push(crate::LIVE_ROWS_POINTER);
    *live = Some(exact.load_sibling(&name, &names)?);
    Ok(())
}

/// The twin a bucketed decode graph needs and the package does not export.
/// Reads the manifest only, so the probe loads nothing.
fn missing_live_twin(exact: &Program<'_>) -> Option<String> {
    let name = crate::live_program_name(&exact.spec().name);
    (!matches!(exact.sibling_spec(&name), Ok(Some(_)))).then_some(name)
}

/// Launches `exact`, or with a non-null `live_rows_ptr` its `_live` twin at
/// the same bucket scalars (never an exact-row fallback).
///
/// # Safety
/// As [`Program::launch`] for `pointers`/`scalars`; a non-null `live_rows_ptr`
/// is a 4-byte aligned device word on the launch device that outlives every
/// replay of the enclosing graph.
unsafe fn launch_twin(exact: &Program<'_>, live: Option<&Program<'_>>, pointers: &[*mut c_void],
    scalars: &[Scalar], live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
    if live_rows_ptr.is_null() {
        // SAFETY: forwarded caller contract.
        return unsafe { exact.launch(pointers, scalars, stream) };
    }
    let live = live.with_context(|| format!("bucketed Ergo decode requires {} (refusing exact-row fallback)",
        crate::live_program_name(&exact.spec().name)))?;
    ensure!(live_rows_ptr as usize % 4 == 0, "unaligned live_rows_ptr for {}", live.spec().name);
    let mut pointers = pointers.to_vec();
    pointers.push(live_rows_ptr.cast_mut().cast());
    // SAFETY: the twin's ABI is the exact one plus the trailing live word (validated at load).
    unsafe { live.launch(&pointers, scalars, stream) }
}

pub const HIDDEN: usize = 8192;
pub const INTERMEDIATE: usize = 4096;
pub const EXPERTS: usize = 256;
pub const TOPK: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const PAGE_ROWS: usize = 64;
pub const SWA_RING_ROWS: usize = 576;
pub const SWA_WINDOW: usize = 512;
pub const NORM_EPS: f64 = 1e-12;
pub const MAX_ROWS: usize = 4096;
pub const SEGMENT_MAX_ROWS: usize = cuteafd_core::spark_executions::SEGMENT_MAX_ROWS as usize;
pub const MAX_RANKS: usize = 8;
pub const ROTARY_PAIRS: usize = HEAD_DIM / 2;

pub const MXFP4_TILE_ROWS: usize = 16;
pub const MXFP4_META_HEAD: usize = 4;

pub const EXL3_BITS: usize = 4;
pub const EXL3_UNIT: usize = 128;
pub const EXL3_MUL1_MULTIPLIER: u32 = 0x83DC_D12D;
pub const EXL3_DEFAULT_MAX_ROWS: usize = 2048;
pub const EXL3_WIDTHS: [usize; 6] = [512, 640, 768, 1024, 2048, 4096];

const MXFP4_PARTIALS_POINTERS: &[&str] = &[
    "x",
    "ids",
    "up",
    "up_scale",
    "down",
    "down_scale",
    "row_map",
    "out",
    "scratch",
];
const TP_COMBINE_POINTERS: &[&str] = &[
    "rank_regions",
    "row_map",
    "ids",
    "weights",
    "scale",
    "out",
];
const QKV_POST_POINTERS: &[&str] = &[
    "qkv",
    "q_weight",
    "k_weight",
    "positions",
    "cos",
    "sin",
    "slots",
    "query",
    "cache",
];
const ATTENTION_FULL_POINTERS: &[&str] = &["q", "kv", "positions", "page_table", "out"];
const ATTENTION_SWA_POINTERS: &[&str] = &[
    "q",
    "kv_step",
    "ring",
    "positions",
    "ring_slots",
    "seq_first",
    "out",
];
const SWA_COMMIT_POINTERS: &[&str] = &["kv_step", "ring", "ring_slots", "seq_first"];
const NORM_POINTERS: &[&str] = &["x", "weight", "out"];
const RESIDUAL_GATE_POINTERS: &[&str] = &["branch", "residual", "b", "r", "out"];
const EXL3_RANK_POINTERS: &[&str] = &[
    "x",
    "up_trellis",
    "up_suh",
    "up_svh",
    "down_trellis",
    "down_suh",
    "down_svh",
    "up_rotated",
    "down_rotated",
    "rotation_table",
    "up_scales",
    "down_scales",
    "partial",
    "up_accum",
    "activation",
    "down_accum",
    "output",
];
const EXL3_ROUTE_POINTERS: &[&str] = &["source", "slots", "output"];
const EXL3_PARTIAL_POINTERS: &[&str] = &["fc2", "svh", "ids", "expert_map", "row_map", "out"];
pub const EXL3_ROT_PARTIAL_POINTERS: &[&str] = &[
    "fc2",
    "svh",
    "ids",
    "expert_map",
    "row_map",
    "out",
    "nonfinite_flag",
];
/// `expert_partial_{i8,i6}_ref` (RFC #573): the plain ABI plus the canonical BF16 direction
/// per local expert, `q [local_experts, 8192]`, before `out`.
const EXL3_PARTIAL_REF_POINTERS: &[&str] = &["fc2", "svh", "ids", "expert_map", "row_map", "q", "out"];
/// `ergo_tp_combine_{i8,i6}_ref` (RFC #573): the plain ABI plus the unit's staging slot,
/// `staging [256, ranks, 8192]` BF16, before `out`.
const TP_COMBINE_REF_POINTERS: &[&str] = &["rank_regions", "row_map", "ids", "weights", "scale", "staging", "out"];
const REPLY_REF_GATHER_POINTERS: &[&str] = &["host", "ids", "staging"];
const EXL3_DOWN_POINTERS: &[&str] = &[
    "x",
    "down_trellis",
    "down_suh",
    "down_svh",
    "down_rotated",
    "rotation_table",
    "down_scales",
    "partial",
    "down_accum",
    "output",
];
const EXL3_DOWN_SCRATCH: [&str; 5] = ["down_rotated", "rotation_table", "down_scales", "partial", "down_accum"];
/// Ranks one `reply_ref_gather` launch copies at most (the kernel's guard).
pub const REPLY_REF_MAX_RANKS: usize = 16;
/// CTAs one `reply_ref_gather` launch may use at most (the kernel's guard).
pub const REPLY_REF_MAX_CTAS: usize = 64;

/// Partial reply wire format emitted by an expert rank (`PartialWriter(8192, format)`).
/// `Nvfp4` is the row-scaled record (`cuteafd_core::nvfp4_row`, SparkInfer `nvfp4r`):
/// Ergo normalizes each expert after the reply, where plain NVFP4 crushes small rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PartialFormat {
    Bf16,
    Nvfp4,
    Fp8,
    /// K1 v1 per-64 `i8` groups (`cuteafd_core::i8_row`).
    I8,
    /// Row-scaled signed 6-bit codes (`cuteafd_core::i6_row`). EXL3 experts only; not in
    /// `ALL`, which lists the formats every expert format exports.
    I6,
}

impl PartialFormat {
    pub const ALL: [Self; 4] = [Self::Bf16, Self::Nvfp4, Self::Fp8, Self::I8];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Nvfp4 => "nvfp4",
            Self::Fp8 => "fp8",
            Self::I8 => "i8",
            Self::I6 => "i6",
        }
    }

    /// The record name in a program's manifest geometry.
    pub const fn record(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Nvfp4 => "nvfp4r",
            Self::Fp8 => "fp8",
            Self::I8 => "i8",
            Self::I6 => "i6",
        }
    }

    pub const fn row_bytes(self) -> usize {
        match self {
            Self::Bf16 => HIDDEN * 2,
            Self::Nvfp4 => HIDDEN / 2 + HIDDEN / 16 + cuteafd_core::nvfp4_row::ROW_SCALE_BYTES,
            Self::Fp8 => HIDDEN + HIDDEN / 32,
            Self::I8 => HIDDEN + HIDDEN / 32 + HIDDEN / 64,
            Self::I6 => HIDDEN * 6 / 8 + HIDDEN / 32 + cuteafd_core::i6_row::TRAILER_BYTES,
        }
    }

    /// The reference record of a referenced program Ergo exports: RFC #573 PR5 qualifies
    /// only `i8` and `i6` (fp8 and nvfp4r references are not exported).
    pub fn reference_format(self) -> Result<ReferenceFormat> {
        match self {
            Self::I8 => Ok(ReferenceFormat::I8),
            Self::I6 => Ok(ReferenceFormat::I6),
            other => anyhow::bail!(
                "Ergo exports no referenced {} reply program (RFC #573 PR5 references i8 and i6 only)",
                other.label()
            ),
        }
    }

    /// Bytes of one record, with (`reference`) or without the trailer gain: referenced
    /// `i8` appends 16 bytes (8592), `i6` carries the gain in its own trailer (6416).
    pub fn record_bytes(self, reference: bool) -> Result<usize> {
        if !reference {
            return Ok(self.row_bytes());
        }
        self.reference_format()?
            .record_bytes(HIDDEN, true)
            .context("Ergo referenced record width")
    }

    /// Byte offset of the trailer gain in a referenced record.
    pub fn gain_offset(self) -> Result<usize> {
        self.reference_format()?
            .gain_offset(HIDDEN)
            .context("Ergo referenced record width")
    }

    pub const fn from_reply_format(format: SparkReplyFormat) -> Result<Self> {
        match format {
            SparkReplyFormat::Bf16 => Ok(Self::Bf16),
            SparkReplyFormat::Nvfp4 => Ok(Self::Nvfp4),
            SparkReplyFormat::Fp8 => Ok(Self::Fp8),
            SparkReplyFormat::I8 => Ok(Self::I8),
            SparkReplyFormat::I6 => Ok(Self::I6),
        }
    }
}

/// MXFP4 expert activation numerics (`ERGO_EXPERT_ACTIVATIONS`): `A4` re-quantizes
/// the expert input and ReLU^2 intermediate to MXFP4 (W4A4); `A8` keeps both as
/// MXFP8 (W4A8, the input exactly as the MXFP8 wire carries it). `A8` is the default
/// (TJ ask #200); `A4` is the opt-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExpertActivations {
    A4,
    #[default]
    A8,
}

impl ExpertActivations {
    pub const fn label(self) -> &'static str {
        match self {
            Self::A4 => "a4",
            Self::A8 => "a8",
        }
    }

    /// Exported program name for one rank slice.
    pub fn program_name(self, input: Mxfp4InputFormat, slice_width: usize, output: PartialFormat) -> String {
        let family = match self {
            Self::A4 => "ergo_mxfp4",
            Self::A8 => "ergo_mxfp4_a8",
        };
        format!("{family}_{}_w{slice_width}_partials_{}", input.label(), output.label())
    }

    /// Exported capacity-8192 row-addressed segments program name for merged Spark waves (#709).
    pub fn segments_program_name(self, input: Mxfp4InputFormat, slice_width: usize, output: PartialFormat) -> String {
        format!("{}_segments", self.program_name(input, slice_width, output))
    }

    /// Packed activation bytes for `values` elements (E2M1 nibbles or E4M3 bytes).
    const fn packed_bytes(self, values: usize) -> usize {
        match self {
            Self::A4 => values / 2,
            Self::A8 => values,
        }
    }
}

impl std::str::FromStr for ExpertActivations {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "a4" => Ok(Self::A4),
            "a8" => Ok(Self::A8),
            other => anyhow::bail!("Ergo expert activations must be a4 or a8, got {other:?}"),
        }
    }
}

static EXPERT_ACTIVATIONS: std::sync::OnceLock<ExpertActivations> = std::sync::OnceLock::new();

/// Fixes the process's Ergo expert activations; coordinator and every Spark
/// worker read the same launch key. A second differing selection is refused.
pub fn set_expert_activations(value: ExpertActivations) -> Result<()> {
    let set = *EXPERT_ACTIVATIONS.get_or_init(|| value);
    ensure!(set == value, "Ergo expert activations already fixed to {}", set.label());
    Ok(())
}

/// The process's Ergo expert activations (`A8` unless selected).
pub fn expert_activations() -> ExpertActivations {
    EXPERT_ACTIVATIONS.get().copied().unwrap_or_default()
}

/// Activation wire format consumed by `ergo_mxfp4_*_partials_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mxfp4InputFormat {
    Bf16,
    Fp8,
}

impl Mxfp4InputFormat {
    pub const ALL: [Self; 2] = [Self::Bf16, Self::Fp8];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
        }
    }

    pub const fn row_bytes(self) -> usize {
        match self {
            Self::Bf16 => HIDDEN * 2,
            Self::Fp8 => HIDDEN + HIDDEN / 32,
        }
    }
}

/// Attention layer kind: 3 sliding-window layers per 1 full NoPE layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionKind {
    Swa,
    Full,
}

impl AttentionKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Swa => "swa",
            Self::Full => "full",
        }
    }

    pub const fn window(self) -> usize {
        match self {
            Self::Swa => SWA_WINDOW,
            Self::Full => 0,
        }
    }
}

/// RMSNorm placement relative to a BF16 branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NormKind {
    /// F32 residual stream -> BF16 branch input (`eps = 1e-12`).
    Pre,
    /// BF16 branch output -> F32 residual gate input (`eps = 1e-12`).
    Post,
}

impl NormKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pre => "pre",
            Self::Post => "post",
        }
    }

    pub const fn input_elem_bytes(self) -> usize {
        match self {
            Self::Pre => 4,
            Self::Post => 2,
        }
    }

    pub const fn output_elem_bytes(self) -> usize {
        match self {
            Self::Pre => 2,
            Self::Post => 4,
        }
    }
}

/// EXL3 compact route transfer direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Exl3RouteKind {
    /// Gather BF16 `[region_rows, 8192]` -> `[rows, 8192]` grouped by expert.
    Gather,
    /// Scatter F32 `[rows, 8192]` -> `[region_rows, 8, 8192]` unweighted rank partials.
    Scatter,
}

impl Exl3RouteKind {
    pub const fn program_name(self) -> &'static str {
        match self {
            Self::Gather => "ergo_exl3_gather",
            Self::Scatter => "ergo_exl3_scatter",
        }
    }
}

/// Validate rank-local attention geometry and return `(kv_heads, record_bytes)`.
pub fn attention_record_bytes(heads: usize, kv: KvLayout) -> Result<(usize, usize)> {
    ensure!(matches!(heads, 32 | 64), "Ergo attention requires 32 or 64 query heads, got {heads}");
    ensure!(matches!(kv, KvLayout::Bf16 | KvLayout::Fp8 | KvLayout::I8),
        "Ergo KV cache supports bf16, fp8, or i8, got {kv:?}");
    let kv_heads = heads / 8;
    Ok((kv_heads, kv.record_bytes(kv_heads, HEAD_DIM)))
}

/// Exact scratch extent required by `ergo_mxfp4_*_partials_*` (and `_segments`) for `rows` active region rows.
pub fn mxfp4_partials_scratch_bytes(slice_width: usize, rows: usize, activations: ExpertActivations) -> Result<usize> {
    ensure!((32..=INTERMEDIATE).contains(&slice_width) && slice_width.is_multiple_of(32),
        "Ergo MXFP4 slice width {slice_width} must be a positive multiple of 32 within {INTERMEDIATE}");
    ensure!((1..=SEGMENT_MAX_ROWS).contains(&rows), "Ergo MXFP4 row count {rows} must be in 1..={SEGMENT_MAX_ROWS}");
    let pairs = rows.checked_mul(TOPK).context("MXFP4 pair count overflow")?;
    let groups = pairs.min(EXPERTS);
    let tiles = groups + (pairs - groups) / MXFP4_TILE_ROWS;
    let meta_words = MXFP4_META_HEAD + 3 * EXPERTS + tiles;
    let regions = [
        meta_words * 4,
        pairs * 4,
        pairs * 4,
        rows * activations.packed_bytes(HIDDEN),
        rows * (HIDDEN / 32),
        pairs * activations.packed_bytes(slice_width),
        pairs * (slice_width / 32),
    ];
    regions.into_iter().try_fold(0usize, |acc, n| {
        let aligned = n.checked_add(15).map(|v| (v / 16) * 16)?;
        acc.checked_add(aligned)
    }).context("Ergo MXFP4 scratch overflow")
}

/// K-split partial buffer stride (`max(8*width, ceil(width/1024)*8192)`) for an H128 EXL3 slice width.
pub fn exl3_rank_partial_stride_for_width(width: usize) -> Result<usize> {
    ensure!(
        (EXL3_UNIT..=INTERMEDIATE).contains(&width) && width.is_multiple_of(EXL3_UNIT),
        "Ergo EXL3 width {width} must be an H128 multiple in {EXL3_UNIT}..={INTERMEDIATE}"
    );
    Ok((8 * width).max(width.div_ceil(1024) * HIDDEN))
}

/// K-split partial buffer stride (`max(8*width, ceil(width/1024)*8192)`) for exported `ergo_exl3_rank` widths.
pub fn exl3_rank_partial_stride(width: usize) -> Result<usize> {
    ensure!(EXL3_WIDTHS.contains(&width), "Ergo EXL3 width {width} must be one of {EXL3_WIDTHS:?}");
    exl3_rank_partial_stride_for_width(width)
}

/// Exact scratch sizes `[up_rotated, down_rotated, rotation_table, up_scales, down_scales, partial, up_accum, activation, down_accum]`
/// for any H128 EXL3 slice `width` at live/max `rows`.
pub fn exl3_rank_scratch_extents_for_width(width: usize, rows: usize) -> Result<[usize; 9]> {
    ensure!((1..=MAX_ROWS).contains(&rows), "Ergo EXL3 rank rows {rows} must be in 1..={MAX_ROWS}");
    let stride = exl3_rank_partial_stride_for_width(width)?;
    Ok([
        rows.checked_mul(HIDDEN * 2).context("up_rotated overflow")?,
        rows.checked_mul(width * 2).context("down_rotated overflow")?,
        16,
        (HIDDEN / EXL3_UNIT) * 2,
        (width / EXL3_UNIT) * 2,
        rows.checked_mul(stride).and_then(|v| v.checked_mul(4)).context("partial overflow")?,
        rows.checked_mul(width).and_then(|v| v.checked_mul(4)).context("up_accum overflow")?,
        rows.checked_mul(width).and_then(|v| v.checked_mul(2)).context("activation overflow")?,
        rows.checked_mul(HIDDEN).and_then(|v| v.checked_mul(4)).context("down_accum overflow")?,
    ])
}

/// Exact scratch sizes `[up_rotated, down_rotated, rotation_table, up_scales, down_scales, partial, up_accum, activation, down_accum]`
/// for exported `ergo_exl3_rank` widths at live/max `rows`.
pub fn exl3_rank_scratch_extents(width: usize, rows: usize) -> Result<[usize; 9]> {
    ensure!(EXL3_WIDTHS.contains(&width), "Ergo EXL3 width {width} must be one of {EXL3_WIDTHS:?}");
    exl3_rank_scratch_extents_for_width(width, rows)
}

/// Persistent per-owner I/O extents for the exact per-expert rank dispatch.
/// Route tables are IDs, distinct flattened slots and ascending row map.
/// The complete restored-F32 route plane is separate from the per-expert
/// gather/restored output. Requests land in an aligned device plane when they
/// cannot be read in place; FP8 rows also need their decoded BF16 plane.
pub fn exl3_rank_io_bytes(rows: usize, fp8_ingress: bool) -> Result<usize> {
    ensure!((1..=MAX_ROWS).contains(&rows), "invalid Ergo EXL3 owner rows");
    let per_row = (2 * TOPK + 1) * 4 + HIDDEN * (2 + 4 + TOPK * 4)
        + HIDDEN * 2 + if fp8_ingress { HIDDEN * 33 / 32 } else { 0 };
    rows.checked_mul(per_row).context("Ergo EXL3 owner I/O overflow")
}

#[derive(Clone, Copy)]
enum OperandAccess {
    Read,
    Write,
    ReadWrite,
    /// Writer that must equal `exact_alias_index` identically if overlapping it; disjoint otherwise.
    WriteOrExactAlias(usize),
}

#[derive(Clone, Copy)]
struct OperandCheck {
    buf: Buffer,
    bytes: usize,
    alias_bytes: usize,
    align: usize,
    access: OperandAccess,
    mapped_read: bool,
    mapped_write: bool,
}

impl OperandCheck {
    const fn read(buf: Buffer, bytes: usize, align: usize) -> Self {
        Self { buf, bytes, alias_bytes: bytes, align, access: OperandAccess::Read, mapped_read: false, mapped_write: false }
    }
    const fn write(buf: Buffer, bytes: usize, align: usize) -> Self {
        Self { buf, bytes, alias_bytes: bytes, align, access: OperandAccess::Write, mapped_read: false, mapped_write: false }
    }
    const fn write_or_exact_alias(buf: Buffer, bytes: usize, align: usize, target: usize) -> Self {
        Self { buf, bytes, alias_bytes: bytes, align, access: OperandAccess::WriteOrExactAlias(target), mapped_read: false, mapped_write: false }
    }
    const fn inout(buf: Buffer, bytes: usize, align: usize) -> Self {
        Self { buf, bytes, alias_bytes: bytes, align, access: OperandAccess::ReadWrite, mapped_read: false, mapped_write: false }
    }
    /// Permit a typed mapped-host READ on an embedding or explicitly mapped wire input.
    const fn allow_mapped_host(mut self) -> Self {
        self.mapped_read = true;
        self
    }
    /// Explicit mapped RDMA reply slot, retained by transport until its send fence.
    const fn allow_mapped_output(mut self) -> Self {
        self.mapped_write = true;
        self
    }
    /// Indirectly indexed backing (`cache`, `kv`, `ring`): validates at least
    /// `min_bytes` is backed and checks the full allocation against writer aliases.
    const fn dyn_read(buf: Buffer, min_bytes: usize, align: usize) -> Self {
        Self { buf, bytes: min_bytes, alias_bytes: buf.bytes, align, access: OperandAccess::Read, mapped_read: false, mapped_write: false }
    }
    const fn dyn_inout(buf: Buffer, min_bytes: usize, align: usize) -> Self {
        Self { buf, bytes: min_bytes, alias_bytes: buf.bytes, align, access: OperandAccess::ReadWrite, mapped_read: false, mapped_write: false }
    }
}

fn validate_operands(label: &str, ops: &[OperandCheck]) -> Result<()> {
    validate_operands_on_device(label, None, None, ops)
}

fn validate_program_operands(program: &Program<'_>, label: &str, ops: &[OperandCheck]) -> Result<()> {
    let current = program.current_device_id()?;
    validate_operands_on_device(label, program.loaded_device_id(), current, ops)
}

fn validate_operands_on_device(
    label: &str,
    expected_device: Option<i32>,
    current_device: Option<i32>,
    ops: &[OperandCheck],
) -> Result<()> {
    let device = ops.first().context("empty operand list")?.buf.device_id;
    ensure!(device >= 0, "{label}: operands require device storage");
    if let Some(loaded) = expected_device {
        ensure!(
            device == loaded,
            "{label}: operands reside on CUDA device {device}, expected loaded program device {loaded}"
        );
    }
    if let Some(current) = current_device {
        ensure!(
            device == current,
            "{label}: operands reside on CUDA device {device}, active CUDA device is {current}"
        );
    }
    let mut ranges = Vec::with_capacity(ops.len());
    for (idx, op) in ops.iter().enumerate() {
        // A Spark weight arena backed by the borrowed GB10 display carveout is
        // ordinary device memory on its device; only the owner's free path reads the bit.
        let flags = op.buf.flags & !crate::DEVICE_BUFFER_FLAG_CARVEOUT;
        ensure!(
            op.buf.device_id == device
                && (flags == 0 || ((op.mapped_read && matches!(op.access, OperandAccess::Read)
                    || op.mapped_write && matches!(op.access, OperandAccess::Write))
                    && flags == crate::CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST))
                && !op.buf.ptr.is_null()
                && (op.buf.ptr as usize).is_multiple_of(op.align)
                && op.buf.bytes >= op.bytes
                && op.alias_bytes >= op.bytes,
            "{label}: operand #{idx} fails device/flags/null/alignment(align={})/extent(need={}) check",
            op.align, op.bytes
        );
        let start = op.buf.ptr as usize;
        // Treat 0-byte ignored operands as occupying 1 byte at their base address so
        // accidentally passing a writer buffer into an ignored slot still trips alias checks.
        let span = op.alias_bytes.max(1);
        let end = start.checked_add(span).context("Ergo FFI pointer extent overflow")?;
        ranges.push((start, end));
    }
    for (i, op) in ops.iter().enumerate() {
        let alias_target = match op.access {
            OperandAccess::Read => continue,
            OperandAccess::Write | OperandAccess::ReadWrite => None,
            OperandAccess::WriteOrExactAlias(target) => Some(target),
        };
        let (a_start, a_end) = ranges[i];
        for (j, &(b_start, b_end)) in ranges.iter().enumerate() {
            if i == j {
                continue;
            }
            if alias_target == Some(j)
                && op.buf.ptr == ops[j].buf.ptr
                && op.buf.device_id == ops[j].buf.device_id
                && op.buf.bytes == ops[j].buf.bytes
            {
                continue;
            }
            ensure!(
                a_end <= b_start || b_end <= a_start,
                "{label}: writable operand #{i} aliases operand #{j}"
            );
        }
    }
    Ok(())
}

fn check_program_abi(spec: &ProgramSpec, expected_name: &str, pointers: &[&str], scalar_kinds: &[u8]) -> Result<()> {
    ensure!(
        spec.name == expected_name
            && spec.pointers.iter().map(String::as_str).eq(pointers.iter().copied())
            && spec.scalar_kinds == scalar_kinds,
        "{expected_name}: export ABI mismatch (got name={} pointers={:?} scalars={:?})",
        spec.name, spec.pointers, spec.scalar_kinds
    );
    Ok(())
}

fn ensure_f64_approx(actual: Option<f64>, expected: f64, key: &str, program: &str) -> Result<()> {
    let val = actual.with_context(|| format!("{program}: missing float geometry {key}"))?;
    ensure!((val - expected).abs() <= 1e-18, "{program}: geometry {key}={val} != {expected}");
    Ok(())
}

fn validate_kv_abi(spec: &ProgramSpec, heads: usize, kv_heads: usize, kind: AttentionKind,
    kv: KvLayout, record_bytes: usize, program: &str) -> Result<()> {
    let g = &spec.geometry;
    for (key, value) in [
        ("heads", heads as u64),
        ("kv_heads", kv_heads as u64),
        ("head_dim", HEAD_DIM as u64),
        ("window", kind.window() as u64),
        ("record_bytes", record_bytes as u64),
    ] {
        ensure!(g[key].as_u64() == Some(value), "{program}: geometry {key} differs");
    }
    ensure!(g["kind"].as_str() == Some(kind.label()) && g["kv_cache"].as_str() == Some(kv.label()),
        "{program}: geometry kind/kv_cache differs");
    match kv {
        KvLayout::Bf16 => {}
        KvLayout::Fp8 => ensure!(g["kv_group"].as_u64() == Some(0), "{program}: fp8 kv_group != 0"),
        KvLayout::I8 => {
            ensure!(
                g["kv_group"].as_u64() == Some(64)
                    && g["kv_layout_version"].as_u64() == Some(1)
                    && g["k_format"].as_str() == Some("i8")
                    && g["v_format"].as_str() == Some("i8"),
                "{program}: i8 metadata differs"
            );
        }
        other => anyhow::bail!("{program}: unsupported Ergo KV layout {other:?}"),
    }
    Ok(())
}

/// Batch arguments for [`Mxfp4Partials::launch`].
#[derive(Debug, Clone, Copy)]
pub struct Mxfp4PartialsBatch {
    pub region_rows: usize,
    pub rows: usize,
    pub x: Buffer,
    pub ids: Buffer,
    pub up: Buffer,
    pub up_scale: Buffer,
    pub down: Buffer,
    pub down_scale: Buffer,
    pub row_map: Buffer,
    pub out: Buffer,
    pub scratch: Buffer,
}

/// Bound `ergo_mxfp4[_a8]_{input}_w{width}_partials_{format}[_segments]` program.
pub struct Mxfp4Partials<'a> {
    program: Program<'a>,
    live: Option<Program<'a>>,
    slice_width: usize,
    input: Mxfp4InputFormat,
    output: PartialFormat,
    activations: ExpertActivations,
    max_rows: usize,
    row_addresses: bool,
    scratch_at_capacity: usize,
}

impl<'a> Mxfp4Partials<'a> {
    /// The tiled MXFP4 epilogue stores each tile as it finishes, before the row maximum
    /// that the row-scaled NVFP4 and i6 records need is known. MXFP4 experts reply in BF16, FP8 or
    /// `i8` (the epilogue joins each group of 64 across its two 32-column warps).
    pub fn require_writable(output: PartialFormat) -> Result<()> {
        ensure!(!matches!(output, PartialFormat::Nvfp4 | PartialFormat::I6),
            "Ergo MXFP4 experts have no {} partial reply; use SPARK_PREFILL_REPLY_FORMAT=i8, fp8 or bf16", output.label());
        Ok(())
    }

    pub fn load(programs: &'a Programs<'a>, slice_width: usize, input: Mxfp4InputFormat,
        output: PartialFormat, activations: ExpertActivations, max_rows: usize) -> Result<Self> {
        Self::load_with(programs, slice_width, input, output, activations, max_rows, false)
    }

    pub fn load_segments(programs: &'a Programs<'a>, slice_width: usize, input: Mxfp4InputFormat,
        output: PartialFormat, activations: ExpertActivations, max_rows: usize) -> Result<Self> {
        Self::load_with(programs, slice_width, input, output, activations, max_rows, true)
    }

    fn load_with(programs: &'a Programs<'a>, slice_width: usize, input: Mxfp4InputFormat,
        output: PartialFormat, activations: ExpertActivations, max_rows: usize,
        row_addresses: bool) -> Result<Self> {
        Self::require_writable(output)?;
        let scratch_at_capacity = mxfp4_partials_scratch_bytes(slice_width, max_rows, activations)?;
        let name = if row_addresses {
            activations.segments_program_name(input, slice_width, output)
        } else {
            activations.program_name(input, slice_width, output)
        };
        let program = programs.program(&name, MXFP4_PARTIALS_POINTERS)?;
        Self::validate_manifest_with(program.spec(), slice_width, input, output, activations, max_rows, row_addresses)?;
        Ok(Self {
            program, live: None, slice_width, input, output, activations, max_rows, row_addresses, scratch_at_capacity,
        })
    }

    pub fn validate_manifest(spec: &ProgramSpec, slice_width: usize, input: Mxfp4InputFormat,
        output: PartialFormat, activations: ExpertActivations, max_rows: usize) -> Result<()> {
        Self::validate_manifest_with(spec, slice_width, input, output, activations, max_rows, false)
    }

    pub fn validate_manifest_with(spec: &ProgramSpec, slice_width: usize, input: Mxfp4InputFormat,
        output: PartialFormat, activations: ExpertActivations, max_rows: usize,
        row_addresses: bool) -> Result<()> {
        Self::require_writable(output)?;
        let row_cap = if row_addresses { SEGMENT_MAX_ROWS } else { MAX_ROWS };
        ensure!((1..=row_cap).contains(&max_rows),
            "Ergo MXFP4 capacity {max_rows} must be in 1..={row_cap} (row_addresses={row_addresses})");
        let scratch_bytes = mxfp4_partials_scratch_bytes(slice_width, max_rows, activations)?;
        let name = if row_addresses {
            activations.segments_program_name(input, slice_width, output)
        } else {
            activations.program_name(input, slice_width, output)
        };
        check_program_abi(spec, &name, MXFP4_PARTIALS_POINTERS, b"ii")?;
        ensure!(spec.capacity_rows as usize == max_rows, "{name}: capacity_rows differs");
        let g = &spec.geometry;
        ensure!(
            g.get("row_addresses").and_then(serde_json::Value::as_bool).unwrap_or(false) == row_addresses,
            "{name}: geometry row_addresses differs"
        );
        for (key, value) in [
            ("hidden", HIDDEN as u64),
            ("intermediate", INTERMEDIATE as u64),
            ("slice", slice_width as u64),
            ("experts", EXPERTS as u64),
            ("top_k", TOPK as u64),
            ("max_rows", max_rows as u64),
            ("row_bytes", output.row_bytes() as u64),
        ] {
            ensure!(g[key].as_u64() == Some(value), "{name}: geometry {key} differs");
        }
        for (key, expected) in [
            ("weights", "mxfp4"),
            ("activations", activations.label()),
            ("activation", "relu2"),
            ("input_format", input.label()),
            ("partial_format", output.record()),
        ] {
            ensure!(g[key].as_str() == Some(expected), "{name}: geometry {key} differs");
        }
        ensure!(spec.scratch.len() == 1 && spec.scratch.get("scratch") == Some(&(scratch_bytes as u64)),
            "{name}: scratch manifest disagrees with shared formula");
        Ok(())
    }

    pub fn max_rows(&self) -> usize { self.max_rows }
    pub fn row_addresses(&self) -> bool { self.row_addresses }
    pub fn scratch_bytes(&self) -> usize { self.scratch_at_capacity }

    fn validate_launch(&self, b: &Mxfp4PartialsBatch) -> Result<()> {
        ensure!((1..=self.max_rows).contains(&b.rows) && b.region_rows <= self.max_rows && b.region_rows <= b.rows,
            "ergo_mxfp4: rows={} region_rows={} outside capacity {}", b.rows, b.region_rows, self.max_rows);
        let scratch_needed = if b.region_rows == 0 { 0 } else {
            mxfp4_partials_scratch_bytes(self.slice_width, b.region_rows, self.activations)?
        };
        let (x_op, out_op) = if self.row_addresses {
            (
                OperandCheck::read(b.x, b.rows * 8, 8),
                OperandCheck::read(b.out, b.region_rows * 8, 8),
            )
        } else {
            (
                OperandCheck::read(b.x, b.rows * self.input.row_bytes(), 16).allow_mapped_host(),
                OperandCheck::write(b.out, b.region_rows * TOPK * self.output.row_bytes(), 16).allow_mapped_output(),
            )
        };
        let ops = [
            x_op,
            OperandCheck::read(b.ids, b.rows * TOPK * 4, 4),
            OperandCheck::read(b.up, EXPERTS * self.slice_width * (HIDDEN / 2), 16),
            OperandCheck::read(b.up_scale, EXPERTS * self.slice_width * (HIDDEN / 32), 16),
            OperandCheck::read(b.down, EXPERTS * HIDDEN * (self.slice_width / 2), 16),
            // Kernel indexes down_scale at [E, HIDDEN, width/32] with unpadded align=1 stride.
            OperandCheck::read(b.down_scale, EXPERTS * HIDDEN * (self.slice_width / 32), 1),
            OperandCheck::read(b.row_map, b.region_rows * 4, 4),
            out_op,
            OperandCheck::write(b.scratch, scratch_needed, 16),
        ];
        validate_program_operands(&self.program, "ergo_mxfp4_partials", &ops)
    }

    /// The `_live` twin a bucketed decode graph needs and the package lacks.
    pub fn missing_live(&self) -> Option<String> { missing_live_twin(&self.program) }

    /// Loads the validated `_live` twin once bucketed decode resolves active.
    pub fn bind_live(&mut self) -> Result<()> {
        ensure!(!self.row_addresses, "row-addressed Ergo MXFP4 segments programs have no _live twin");
        bind_live_twin(&self.program, &mut self.live, MXFP4_PARTIALS_POINTERS)
    }

    /// # Safety
    /// - Every buffer in `b` and `stream` must belong to the CUDA device where
    ///   `self` was loaded (and active at launch), and stay live and unmodified
    ///   through `stream` completion.
    /// - `row_map[0..b.region_rows]` entries (`u32`) are unsigned token row
    ///   indices: values `< b.rows` address rows in `b.x` and `b.ids`, while
    ///   sentinel values `>= b.rows` zero the slot's partial outputs.
    /// - `ids[0..b.rows, 0..TOPK]` entries (`i32`) for active rows are valid
    ///   expert indices in `0..EXPERTS` (`0..256`); entries `< 0` or
    ///   `>= EXPERTS` act as masked-route sentinels whose partials are zeroed.
    pub unsafe fn launch(&self, b: &Mxfp4PartialsBatch, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract; a null live word is the exact program.
        unsafe { self.launch_live(b, std::ptr::null(), stream) }
    }

    /// Zero-waste [`Self::launch`] (#300): with a non-null `live_rows_ptr` the
    /// `_live` twin runs at the same bucket scalars and skips rows at or above
    /// `*live_rows_ptr`; a null pointer is [`Self::launch`].
    ///
    /// # Safety
    /// As [`Self::launch`], plus a non-null `live_rows_ptr` is a 4-byte aligned
    /// device word on the launch device that outlives every graph replay.
    pub unsafe fn launch_live(&self, b: &Mxfp4PartialsBatch, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let ptrs = [
            b.x.ptr, b.ids.ptr, b.up.ptr, b.up_scale.ptr,
            b.down.ptr, b.down_scale.ptr, b.row_map.ptr, b.out.ptr, b.scratch.ptr,
        ];
        let scalars = [Scalar::I32(b.region_rows as i32), Scalar::I32(b.rows as i32)];
        // SAFETY: pointer count, order, scalar types, alignments, extents, device identity, and writer disjointness checked above.
        unsafe { launch_twin(&self.program, self.live.as_ref(), &ptrs, &scalars, live_rows_ptr, stream) }
    }
}

/// Batch arguments for [`TpCombine::launch`].
#[derive(Debug, Clone, Copy)]
pub struct TpCombineBatch {
    pub ranks: usize,
    pub region_rows: usize,
    pub rows: usize,
    pub rank_regions: Buffer,
    pub row_map: Buffer,
    pub ids: Buffer,
    pub weights: Buffer,
    pub scale: Buffer,
    /// The unit's staging slot `[256, ranks, 8192]` BF16 (canonical `q` per expert and
    /// rank, written by [`ReplyRefGather`]): `Some` exactly for a referenced combine.
    pub staging: Option<Buffer>,
    pub out: Buffer,
}

/// Bound `ergo_tp_combine_{format}` program, or the referenced
/// `ergo_tp_combine_{i8,i6}_ref` (RFC #573) that adds each rank's `g * q` back.
pub struct TpCombine<'a> {
    program: Program<'a>,
    live: Option<Program<'a>>,
    format: PartialFormat,
    reference: bool,
}

impl<'a> TpCombine<'a> {
    /// The exported combine for `(format, reference)`: every plain format (i6 included,
    /// Spark replies only) and the referenced i8/i6. Any other pair is refused.
    pub fn program_name(format: PartialFormat, reference: bool) -> Result<String> {
        if reference {
            format.reference_format()?;
        }
        Ok(format!("ergo_tp_combine_{}{}", format.label(), if reference { "_ref" } else { "" }))
    }

    pub fn load(programs: &'a Programs<'a>, format: PartialFormat, reference: bool) -> Result<Self> {
        let name = Self::program_name(format, reference)?;
        let pointers = if reference { TP_COMBINE_REF_POINTERS } else { TP_COMBINE_POINTERS };
        let program = programs.program(&name, pointers)?;
        Self::validate_manifest(program.spec(), format, reference)?;
        Ok(Self { program, live: None, format, reference })
    }

    pub fn validate_manifest(spec: &ProgramSpec, format: PartialFormat, reference: bool) -> Result<()> {
        let name = Self::program_name(format, reference)?;
        let pointers = if reference { TP_COMBINE_REF_POINTERS } else { TP_COMBINE_POINTERS };
        check_program_abi(spec, &name, pointers, b"iii")?;
        let g = &spec.geometry;
        ensure!(
            g["width"].as_u64() == Some(HIDDEN as u64)
                && g["topk"].as_u64() == Some(TOPK as u64)
                && g["format"].as_str() == Some(format.record()),
            "{name}: geometry differs"
        );
        ensure_f64_approx(g["eps"].as_f64(), NORM_EPS, "eps", &name)?;
        if reference || format == PartialFormat::I6 {
            // SparkInfer ergo_tp_ref: the record stride, the gain and the locked rank order.
            let gain = if reference { serde_json::json!(format.gain_offset()?) } else { serde_json::Value::Null };
            let order = if format == PartialFormat::I8 { "ranks_first" } else { "interleaved" };
            ensure!(
                g["reference"].as_bool() == Some(reference)
                    && g["row_bytes"].as_u64() == Some(format.record_bytes(reference)? as u64)
                    && g["gain_offset"] == gain
                    && g["order"].as_str() == Some(order),
                "{name}: reference geometry differs"
            );
        }
        ensure!(spec.scratch.is_empty(), "{name}: expects zero scratch");
        Ok(())
    }

    pub fn format(&self) -> PartialFormat { self.format }
    pub fn reference(&self) -> bool { self.reference }

    /// Bytes of one rank record this combine reads.
    pub fn record_bytes(&self) -> usize {
        self.format.record_bytes(self.reference).expect("validated at load")
    }

    /// The i6 and referenced combines read Spark replies only, and the Spark combine runs
    /// eagerly outside the decode graphs: SparkInfer exports no `_live` twin for them.
    fn eager_only(&self) -> bool { self.reference || self.format == PartialFormat::I6 }

    fn validate_launch(&self, b: &TpCombineBatch) -> Result<()> {
        ensure!((1..=MAX_RANKS).contains(&b.ranks), "ergo_tp_combine: ranks {} outside 1..={MAX_RANKS}", b.ranks);
        ensure!((1..=MAX_ROWS).contains(&b.rows) && b.region_rows <= b.rows,
            "ergo_tp_combine: rows={} region_rows={} invalid", b.rows, b.region_rows);
        let mut ops = vec![
            OperandCheck::read(b.rank_regions, b.ranks * 8, 8),
            OperandCheck::read(b.row_map, b.region_rows * 4, 4),
            OperandCheck::read(b.ids, b.rows * TOPK * 4, 4),
            OperandCheck::read(b.weights, b.rows * TOPK * 4, 4),
            OperandCheck::read(b.scale, EXPERTS * HIDDEN * 4, 16),
        ];
        match (self.reference, b.staging) {
            (true, Some(staging)) => ops.push(OperandCheck::read(staging, EXPERTS * b.ranks * HIDDEN * 2, 16)),
            (false, None) => {}
            (true, None) => anyhow::bail!("{}: a referenced combine needs its staging slot", self.program.spec().name),
            (false, Some(_)) => anyhow::bail!("{}: a plain combine takes no staging slot", self.program.spec().name),
        }
        ops.push(OperandCheck::write(b.out, b.rows * HIDDEN * 2, 16));
        validate_program_operands(&self.program, "ergo_tp_combine", &ops)
    }

    /// The `_live` twin a bucketed decode graph needs and the package lacks. The i6 and
    /// referenced combines have none.
    pub fn missing_live(&self) -> Option<String> { missing_live_twin(&self.program) }

    /// Loads the validated `_live` twin once bucketed decode resolves active. Refused for the
    /// i6 and referenced combines, which run only eagerly.
    pub fn bind_live(&mut self) -> Result<()> {
        ensure!(!self.eager_only(), "{} has no _live twin: the Spark combine runs eagerly outside the decode graphs",
            self.program.spec().name);
        bind_live_twin(&self.program, &mut self.live, TP_COMBINE_POINTERS)
    }

    /// # Safety
    /// - Every buffer in `b` and `stream` must belong to the CUDA device where
    ///   `self` was loaded (and active at launch), and stay live and unmodified
    ///   through `stream` completion.
    /// - `rank_regions[0..b.ranks]` must contain valid non-null,
    ///   16-byte-aligned device pointers on that same device, each backing at
    ///   least `b.region_rows * TOPK * self.record_bytes()` bytes,
    ///   **strictly disjoint from `b.out`**, and unmodified through `stream`
    ///   completion.
    /// - `row_map[0..b.region_rows]` entries (`u32`) are unsigned token row
    ///   indices: valid entries (`< b.rows`) must be pairwise distinct (unique
    ///   across active slots so distinct region rows never race writing
    ///   `b.out[row, :]`), while sentinel values `>= b.rows` skip writing.
    /// - `ids[0..b.rows, 0..TOPK]` entries (`u32`) for active rows are valid
    ///   expert indices in `0..EXPERTS` (`0..256`); sentinel values `>= EXPERTS`
    ///   skip reading `rank_regions` and `scale`.
    /// - A referenced combine's `staging[e][0..b.ranks]` holds the canonical
    ///   directions of every expert `e` the active rows route to, gathered for this
    ///   layer and ordered before the launch on `stream`.
    pub unsafe fn launch(&self, b: &TpCombineBatch, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract; a null live word is the exact program.
        unsafe { self.launch_live(b, std::ptr::null(), stream) }
    }

    /// Zero-waste [`Self::launch`] (#300): with a non-null `live_rows_ptr` the
    /// `_live` twin runs at the same bucket scalars and skips rows at or above
    /// `*live_rows_ptr`; a null pointer is [`Self::launch`]. The i6 and referenced
    /// combines refuse a non-null pointer (no twin; they run eagerly).
    ///
    /// # Safety
    /// As [`Self::launch`], plus a non-null `live_rows_ptr` is a 4-byte aligned
    /// device word on the launch device that outlives every graph replay.
    pub unsafe fn launch_live(&self, b: &TpCombineBatch, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        ensure!(live_rows_ptr.is_null() || !self.eager_only(),
            "{} has no _live twin: the Spark combine runs eagerly outside the decode graphs",
            self.program.spec().name);
        self.validate_launch(b)?;
        let mut ptrs = vec![
            b.rank_regions.ptr, b.row_map.ptr, b.ids.ptr,
            b.weights.ptr, b.scale.ptr,
        ];
        ptrs.extend(b.staging.map(|staging| staging.ptr));
        ptrs.push(b.out.ptr);
        let scalars = [
            Scalar::I32(b.ranks as i32),
            Scalar::I32(b.region_rows as i32),
            Scalar::I32(b.rows as i32),
        ];
        // SAFETY: pointer order, scalar types, alignments, extents, device identity, and writer disjointness checked above.
        unsafe { launch_twin(&self.program, self.live.as_ref(), &ptrs, &scalars, live_rows_ptr, stream) }
    }
}

/// Batch arguments for [`ReplyRefGather::launch`].
#[derive(Debug, Clone, Copy)]
pub struct ReplyRefGatherBatch {
    /// Live unit rows (`origins.len()`, never the padded bucket rows), `1..=max_rows`.
    pub rows: usize,
    /// Spark ranks in the host table, `1..=REPLY_REF_MAX_RANKS`.
    pub ranks: usize,
    /// The layer's index in the host table's served suffix (`layer - first_served`).
    pub layer: usize,
    /// Spark-served layers in the host table.
    pub layers: usize,
    /// CTAs, `1..=REPLY_REF_MAX_CTAS`.
    pub cta_limit: usize,
    /// The pinned, mapped host table `[ranks][layers][256][8192]` BF16 (its device address).
    pub host: Buffer,
    /// The unit's route IDs `[rows, 8]` U32 (IDs `>= 256` are ignored).
    pub ids: Buffer,
    /// The unit's staging slot `[256, ranks, 8192]` BF16; rows of unrouted experts are untouched.
    pub staging: Buffer,
}

/// Bound `ergo_tp_reply_ref_gather` (SparkInfer `reply_ref_gather`, RFC #573 §6): copies the
/// canonical directions of the experts one unit routes to from the coordinator's pinned host
/// table into that unit's staging slot, which `ergo_tp_combine_*_ref` reads.
pub struct ReplyRefGather<'a> {
    program: Program<'a>,
    max_rows: usize,
}

impl<'a> ReplyRefGather<'a> {
    pub const PROGRAM: &'static str = "ergo_tp_reply_ref_gather";

    /// Loads the gather at its compiled capacity ([`Self::max_rows`]).
    pub fn load(programs: &'a Programs<'a>) -> Result<Self> {
        let program = programs.program(Self::PROGRAM, REPLY_REF_GATHER_POINTERS)?;
        let max_rows = program.spec().capacity_rows as usize;
        Self::validate_manifest(program.spec(), max_rows)?;
        Ok(Self { program, max_rows })
    }

    pub fn validate_manifest(spec: &ProgramSpec, max_rows: usize) -> Result<()> {
        let name = Self::PROGRAM;
        ensure!((1..=MAX_ROWS).contains(&max_rows), "{name}: max_rows {max_rows} invalid");
        check_program_abi(spec, name, REPLY_REF_GATHER_POINTERS, b"iiiii")?;
        ensure!(spec.capacity_rows as usize == max_rows, "{name}: capacity_rows differs");
        let g = &spec.geometry;
        for (key, value) in [
            ("width", HIDDEN),
            ("topk", TOPK),
            ("experts", EXPERTS),
            ("max_rows", max_rows),
            ("max_ranks", REPLY_REF_MAX_RANKS),
            ("max_ctas", REPLY_REF_MAX_CTAS),
        ] {
            ensure!(g[key].as_u64() == Some(value as u64), "{name}: geometry {key} differs");
        }
        ensure!(
            g["host_layout"].as_str() == Some("rank_major")
                && g["staging_layout"].as_str() == Some("expert_rank")
                && spec.scratch.is_empty(),
            "{name}: layout geometry/scratch mismatch"
        );
        Ok(())
    }

    pub fn max_rows(&self) -> usize { self.max_rows }

    /// Bytes of the host table for `ranks` Spark ranks and `layers` served layers.
    pub fn host_bytes(ranks: usize, layers: usize) -> Result<usize> {
        ranks.checked_mul(layers)
            .and_then(|v| v.checked_mul(EXPERTS * HIDDEN * 2))
            .context("reply_ref host table extent overflow")
    }

    /// Bytes of one staging slot for `ranks` Spark ranks.
    pub fn staging_bytes(ranks: usize) -> Result<usize> {
        ranks.checked_mul(EXPERTS * HIDDEN * 2).context("reply_ref staging extent overflow")
    }

    fn validate_launch(&self, b: &ReplyRefGatherBatch) -> Result<()> {
        ensure!(
            (1..=self.max_rows).contains(&b.rows)
                && (1..=REPLY_REF_MAX_RANKS).contains(&b.ranks)
                && b.layer < b.layers
                && b.layers <= i32::MAX as usize
                && (1..=REPLY_REF_MAX_CTAS).contains(&b.cta_limit),
            "{}: rows={} (1..={}) ranks={} (1..={REPLY_REF_MAX_RANKS}) layer={} layers={} cta_limit={} (1..={REPLY_REF_MAX_CTAS}) invalid",
            Self::PROGRAM, b.rows, self.max_rows, b.ranks, b.layer, b.layers, b.cta_limit
        );
        let ops = [
            OperandCheck::read(b.host, Self::host_bytes(b.ranks, b.layers)?, 16).allow_mapped_host(),
            OperandCheck::read(b.ids, b.rows * TOPK * 4, 4),
            OperandCheck::write(b.staging, Self::staging_bytes(b.ranks)?, 16),
        ];
        validate_program_operands(&self.program, Self::PROGRAM, &ops)
    }

    /// # Safety
    /// - `b.host` is the device address of the pinned, mapped host table (or a device
    ///   table), live and unmodified through `stream` completion; `b.ids` and `b.staging`
    ///   belong to the CUDA device where `self` was loaded (active at launch).
    /// - No combine still reads `b.staging` when the gather runs: the caller orders it after
    ///   the slot's previous `combine_done`.
    pub unsafe fn launch(&self, b: &ReplyRefGatherBatch, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let ptrs = [b.host.ptr, b.ids.ptr, b.staging.ptr];
        let scalars = [
            Scalar::I32(b.rows as i32),
            Scalar::I32(b.ranks as i32),
            Scalar::I32(b.layer as i32),
            Scalar::I32(b.layers as i32),
            Scalar::I32(b.cta_limit as i32),
        ];
        // SAFETY: validated scalar bounds (the kernel's guards), extents, alignments, device id and writer disjointness.
        unsafe { self.program.launch(&ptrs, &scalars, stream) }
    }
}

/// Batch arguments for [`QkvPost::launch`].
#[derive(Debug, Clone, Copy)]
pub struct QkvPostBatch {
    pub rows: usize,
    pub qkv: Buffer,
    pub q_weight: Buffer,
    pub k_weight: Buffer,
    pub positions: Buffer,
    pub cos: Buffer,
    pub sin: Buffer,
    pub slots: Buffer,
    pub query: Buffer,
    pub cache: Buffer,
}

/// Bound `ergo_attention_qkv_post_h{heads}_{kind}_{kv}` program.
pub struct QkvPost<'a> {
    program: Program<'a>,
    live: Option<Program<'a>>,
    heads: usize,
    kv_heads: usize,
    kind: AttentionKind,
    record_bytes: usize,
}

impl<'a> QkvPost<'a> {
    pub fn program_name(heads: usize, kind: AttentionKind, kv: KvLayout) -> String {
        format!("ergo_attention_qkv_post_h{heads}_{}_{}", kind.label(), kv.label())
    }

    pub fn load(programs: &'a Programs<'a>, heads: usize, kind: AttentionKind, kv: KvLayout) -> Result<Self> {
        let (kv_heads, record_bytes) = attention_record_bytes(heads, kv)?;
        let name = Self::program_name(heads, kind, kv);
        let program = programs.program(&name, QKV_POST_POINTERS)?;
        Self::validate_manifest(program.spec(), heads, kind, kv)?;
        Ok(Self { program, live: None, heads, kv_heads, kind, record_bytes })
    }

    pub fn validate_manifest(spec: &ProgramSpec, heads: usize, kind: AttentionKind, kv: KvLayout) -> Result<()> {
        let (kv_heads, record_bytes) = attention_record_bytes(heads, kv)?;
        let name = Self::program_name(heads, kind, kv);
        check_program_abi(spec, &name, QKV_POST_POINTERS, b"i")?;
        validate_kv_abi(spec, heads, kv_heads, kind, kv, record_bytes, &name)?;
        ensure!(spec.scratch.is_empty(), "{name}: expects zero scratch");
        Ok(())
    }

    fn validate_launch(&self, b: &QkvPostBatch) -> Result<()> {
        validate_qkv_post_launch_on(Some(&self.program), self.heads, self.kv_heads, self.kind, self.record_bytes, b)
    }

    /// The `_live` twin a bucketed decode graph needs and the package lacks.
    pub fn missing_live(&self) -> Option<String> { missing_live_twin(&self.program) }

    /// Loads the validated `_live` twin once bucketed decode resolves active.
    pub fn bind_live(&mut self) -> Result<()> { bind_live_twin(&self.program, &mut self.live, QKV_POST_POINTERS) }

    /// # Safety
    /// - Every buffer in `b` and `stream` must belong to the CUDA device where
    ///   `self` was loaded (and active at launch), and stay valid through
    ///   `stream` completion.
    /// - Non-negative `positions[0..b.rows]` (`i64`) on `Swa` layers must be in
    ///   bounds of `b.cos`/`b.sin`; negative entries (`< 0`) mark inactive rows
    ///   without table reads. Non-negative `slots[0..b.rows]` (`i64`) must be
    ///   pairwise distinct and index allocated `record_bytes` slots in `b.cache`
    ///   so active rows never race writing the same cache record; negative entries
    ///   skip writing to `b.cache`.
    pub unsafe fn launch(&self, b: &QkvPostBatch, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract; a null live word is the exact program.
        unsafe { self.launch_live(b, std::ptr::null(), stream) }
    }

    /// Zero-waste [`Self::launch`] (#300): with a non-null `live_rows_ptr` the
    /// `_live` twin runs at the same bucket scalars and skips rows at or above
    /// `*live_rows_ptr`; a null pointer is [`Self::launch`].
    ///
    /// # Safety
    /// As [`Self::launch`], plus a non-null `live_rows_ptr` is a 4-byte aligned
    /// device word on the launch device that outlives every graph replay.
    pub unsafe fn launch_live(&self, b: &QkvPostBatch, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let ptrs = [
            b.qkv.ptr, b.q_weight.ptr, b.k_weight.ptr, b.positions.ptr,
            b.cos.ptr, b.sin.ptr, b.slots.ptr, b.query.ptr, b.cache.ptr,
        ];
        let scalars = [Scalar::I32(b.rows as i32)];
        // SAFETY: validated operand extents, alignments, device id, and writer disjointness.
        unsafe { launch_twin(&self.program, self.live.as_ref(), &ptrs, &scalars, live_rows_ptr, stream) }
    }
}

/// Batch arguments for [`AttentionFull::launch`].
#[derive(Debug, Clone, Copy)]
pub struct AttentionFullBatch {
    pub rows: usize,
    /// Number of `int32` page-table columns per row (must be `>= 1`).
    pub table_stride: usize,
    /// True for single-sequence shared prefill page tables (`[1, table_stride]`):
    /// [`AttentionFull::launch`] sends scalar `table_stride = 0` so every query
    /// row reads row 0 of `page_table`. False for batched decode tables (`[rows, table_stride]`).
    pub shared_page_table: bool,
    pub q: Buffer,
    pub kv: Buffer,
    pub positions: Buffer,
    pub page_table: Buffer,
    pub out: Buffer,
}

impl AttentionFullBatch {
    // Nonzero physical extent is validated independently from native pitch.
    fn native_table_stride(&self) -> i32 {
        if self.shared_page_table { 0 } else { self.table_stride as i32 }
    }
}

/// Bound `ergo_attention_gqa_h{heads}_full_{kv}` program.
pub struct AttentionFull<'a> {
    program: Program<'a>,
    live: Option<Program<'a>>,
    heads: usize,
    record_bytes: usize,
}

impl<'a> AttentionFull<'a> {
    pub fn program_name(heads: usize, kv: KvLayout) -> String {
        format!("ergo_attention_gqa_h{heads}_full_{}", kv.label())
    }

    pub fn load(programs: &'a Programs<'a>, heads: usize, kv: KvLayout) -> Result<Self> {
        let (_, record_bytes) = attention_record_bytes(heads, kv)?;
        let name = Self::program_name(heads, kv);
        let program = programs.program(&name, ATTENTION_FULL_POINTERS)?;
        Self::validate_manifest(program.spec(), heads, kv)?;
        Ok(Self { program, live: None, heads, record_bytes })
    }

    pub fn validate_manifest(spec: &ProgramSpec, heads: usize, kv: KvLayout) -> Result<()> {
        let (kv_heads, record_bytes) = attention_record_bytes(heads, kv)?;
        let name = Self::program_name(heads, kv);
        check_program_abi(spec, &name, ATTENTION_FULL_POINTERS, b"ii")?;
        validate_kv_abi(spec, heads, kv_heads, AttentionKind::Full, kv, record_bytes, &name)?;
        ensure!(
            spec.geometry["rows_per_cta"].as_u64() == Some(1)
                && spec.geometry["page_rows"].as_u64() == Some(PAGE_ROWS as u64)
                && spec.geometry["ring_rows"].as_u64() == Some(SWA_RING_ROWS as u64)
                && spec.scratch.is_empty(),
            "{name}: paged attention geometry/scratch mismatch"
        );
        Ok(())
    }

    /// Scalar ABI arguments `[rows, table_stride]` matching [`AttentionFullBatch::shared_page_table`].
    pub fn launch_scalars(b: &AttentionFullBatch) -> [Scalar; 2] {
        let kernel_stride = b.native_table_stride();
        [Scalar::I32(b.rows as i32), Scalar::I32(kernel_stride)]
    }

    fn validate_launch(&self, b: &AttentionFullBatch) -> Result<()> {
        validate_attention_full_launch_on(Some(&self.program), self.heads, self.record_bytes, b)
    }

    /// The `_live` twin a bucketed decode graph needs and the package lacks.
    pub fn missing_live(&self) -> Option<String> { missing_live_twin(&self.program) }

    /// Loads the validated `_live` twin once bucketed decode resolves active.
    pub fn bind_live(&mut self) -> Result<()> { bind_live_twin(&self.program, &mut self.live, ATTENTION_FULL_POINTERS) }

    /// # Safety
    /// - Every buffer in `b` and `stream` must belong to the CUDA device where
    ///   `self` was loaded (and active at launch), and stay valid through
    ///   `stream` completion.
    /// - `positions[0..b.rows]` (`i64`) and `page_table` entries (`i32`) must
    ///   stay in `0..table_stride * PAGE_ROWS` and reference valid allocated
    ///   pages in `b.kv` (`positions < 0` act as empty-key sentinels).
    /// - When `b.shared_page_table` is `true`, `b.page_table` backs
    ///   `[1, b.table_stride]` and `table_stride = 0` is emitted to broadcast row 0.
    pub unsafe fn launch(&self, b: &AttentionFullBatch, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract; a null live word is the exact program.
        unsafe { self.launch_live(b, std::ptr::null(), stream) }
    }

    /// Zero-waste [`Self::launch`] (#300): with a non-null `live_rows_ptr` the
    /// `_live` twin runs at the same bucket scalars and skips rows at or above
    /// `*live_rows_ptr`; a null pointer is [`Self::launch`].
    ///
    /// # Safety
    /// As [`Self::launch`], plus a non-null `live_rows_ptr` is a 4-byte aligned
    /// device word on the launch device that outlives every graph replay.
    pub unsafe fn launch_live(&self, b: &AttentionFullBatch, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let ptrs = [b.q.ptr, b.kv.ptr, b.positions.ptr, b.page_table.ptr, b.out.ptr];
        let scalars = Self::launch_scalars(b);
        // SAFETY: validated operand extents, alignments, device id, and writer disjointness.
        unsafe { launch_twin(&self.program, self.live.as_ref(), &ptrs, &scalars, live_rows_ptr, stream) }
    }
}

/// Batch arguments for [`AttentionSwa::launch`].
#[derive(Debug, Clone, Copy)]
pub struct AttentionSwaBatch {
    pub rows: usize,
    pub q: Buffer,
    pub kv_step: Buffer,
    pub ring: Buffer,
    pub positions: Buffer,
    pub ring_slots: Buffer,
    pub seq_first: Buffer,
    pub out: Buffer,
}

/// Bound `ergo_attention_gqa_h{heads}_swa_{kv}` program.
pub struct AttentionSwa<'a> {
    program: Program<'a>,
    live: Option<Program<'a>>,
    heads: usize,
    record_bytes: usize,
}

impl<'a> AttentionSwa<'a> {
    pub fn program_name(heads: usize, kv: KvLayout) -> String {
        format!("ergo_attention_gqa_h{heads}_swa_{}", kv.label())
    }

    pub fn load(programs: &'a Programs<'a>, heads: usize, kv: KvLayout) -> Result<Self> {
        let (_, record_bytes) = attention_record_bytes(heads, kv)?;
        let name = Self::program_name(heads, kv);
        let program = programs.program(&name, ATTENTION_SWA_POINTERS)?;
        Self::validate_manifest(program.spec(), heads, kv)?;
        Ok(Self { program, live: None, heads, record_bytes })
    }

    pub fn validate_manifest(spec: &ProgramSpec, heads: usize, kv: KvLayout) -> Result<()> {
        let (kv_heads, record_bytes) = attention_record_bytes(heads, kv)?;
        let name = Self::program_name(heads, kv);
        check_program_abi(spec, &name, ATTENTION_SWA_POINTERS, b"i")?;
        validate_kv_abi(spec, heads, kv_heads, AttentionKind::Swa, kv, record_bytes, &name)?;
        ensure!(
            spec.geometry["rows_per_cta"].as_u64() == Some(1)
                && spec.geometry["page_rows"].as_u64() == Some(PAGE_ROWS as u64)
                && spec.geometry["ring_rows"].as_u64() == Some(SWA_RING_ROWS as u64)
                && spec.scratch.is_empty(),
            "{name}: sliding attention geometry/scratch mismatch"
        );
        Ok(())
    }

    fn validate_launch(&self, b: &AttentionSwaBatch) -> Result<()> {
        validate_attention_swa_launch_on(Some(&self.program), self.heads, self.record_bytes, b)
    }

    /// The `_live` twin a bucketed decode graph needs and the package lacks.
    pub fn missing_live(&self) -> Option<String> { missing_live_twin(&self.program) }

    /// Loads the validated `_live` twin once bucketed decode resolves active.
    pub fn bind_live(&mut self) -> Result<()> { bind_live_twin(&self.program, &mut self.live, ATTENTION_SWA_POINTERS) }

    /// # Safety
    /// - Every buffer in `b` and `stream` must belong to the CUDA device where
    ///   `self` was loaded (and active at launch), and stay valid through
    ///   `stream` completion.
    /// - `ring_slots[0..b.rows]` (`i64`) and `seq_first[0..b.rows]` (`i32`, in
    ///   `0..b.rows`) together with `positions[0..b.rows]` (`i64`, `< 0` for
    ///   inactive rows) must index allocated `576`-record rings in `b.ring` and
    ///   valid rows in `b.kv_step`.
    pub unsafe fn launch(&self, b: &AttentionSwaBatch, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract; a null live word is the exact program.
        unsafe { self.launch_live(b, std::ptr::null(), stream) }
    }

    /// Zero-waste [`Self::launch`] (#300): with a non-null `live_rows_ptr` the
    /// `_live` twin runs at the same bucket scalars and skips rows at or above
    /// `*live_rows_ptr`; a null pointer is [`Self::launch`].
    ///
    /// # Safety
    /// As [`Self::launch`], plus a non-null `live_rows_ptr` is a 4-byte aligned
    /// device word on the launch device that outlives every graph replay.
    pub unsafe fn launch_live(&self, b: &AttentionSwaBatch, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let ptrs = [
            b.q.ptr, b.kv_step.ptr, b.ring.ptr, b.positions.ptr,
            b.ring_slots.ptr, b.seq_first.ptr, b.out.ptr,
        ];
        let scalars = [Scalar::I32(b.rows as i32)];
        // SAFETY: validated operand extents, alignments, device id, and writer disjointness.
        unsafe { launch_twin(&self.program, self.live.as_ref(), &ptrs, &scalars, live_rows_ptr, stream) }
    }
}

/// Batch arguments for [`SwaCommit::launch`].
#[derive(Debug, Clone, Copy)]
pub struct SwaCommitBatch {
    pub rows: usize,
    pub kv_step: Buffer,
    pub ring: Buffer,
    pub ring_slots: Buffer,
    pub seq_first: Buffer,
}

/// Bound `ergo_attention_swa_commit_h{heads}_{kv}` program.
pub struct SwaCommit<'a> {
    program: Program<'a>,
    live: Option<Program<'a>>,
    record_bytes: usize,
}

impl<'a> SwaCommit<'a> {
    pub fn program_name(heads: usize, kv: KvLayout) -> String {
        format!("ergo_attention_swa_commit_h{heads}_{}", kv.label())
    }

    pub fn load(programs: &'a Programs<'a>, heads: usize, kv: KvLayout) -> Result<Self> {
        let (_, record_bytes) = attention_record_bytes(heads, kv)?;
        let name = Self::program_name(heads, kv);
        let program = programs.program(&name, SWA_COMMIT_POINTERS)?;
        Self::validate_manifest(program.spec(), heads, kv)?;
        Ok(Self { program, live: None, record_bytes })
    }

    pub fn validate_manifest(spec: &ProgramSpec, heads: usize, kv: KvLayout) -> Result<()> {
        let (kv_heads, record_bytes) = attention_record_bytes(heads, kv)?;
        let name = Self::program_name(heads, kv);
        check_program_abi(spec, &name, SWA_COMMIT_POINTERS, b"i")?;
        validate_kv_abi(spec, heads, kv_heads, AttentionKind::Swa, kv, record_bytes, &name)?;
        ensure!(
            spec.geometry["ring_rows"].as_u64() == Some(SWA_RING_ROWS as u64)
                && spec.scratch.is_empty(),
            "{name}: SWA commit geometry/scratch mismatch"
        );
        Ok(())
    }

    fn validate_launch(&self, b: &SwaCommitBatch) -> Result<()> {
        validate_swa_commit_launch_on(Some(&self.program), self.record_bytes, b)
    }

    /// The `_live` twin a bucketed decode graph needs and the package lacks.
    pub fn missing_live(&self) -> Option<String> { missing_live_twin(&self.program) }

    /// Loads the validated `_live` twin once bucketed decode resolves active.
    pub fn bind_live(&mut self) -> Result<()> { bind_live_twin(&self.program, &mut self.live, SWA_COMMIT_POINTERS) }

    /// # Safety
    /// - Every buffer in `b` and `stream` must belong to the CUDA device where
    ///   `self` was loaded (and active at launch), and stay valid through
    ///   `stream` completion.
    /// - Non-negative `ring_slots[0..b.rows]` (`i64`) and `seq_first[0..b.rows]`
    ///   (`i32` in `0..b.rows` or sentinel) must index allocated `576`-record
    ///   rings in `b.ring` without write collisions.
    pub unsafe fn launch(&self, b: &SwaCommitBatch, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract; a null live word is the exact program.
        unsafe { self.launch_live(b, std::ptr::null(), stream) }
    }

    /// Zero-waste [`Self::launch`] (#300): with a non-null `live_rows_ptr` the
    /// `_live` twin runs at the same bucket scalars and skips rows at or above
    /// `*live_rows_ptr`; a null pointer is [`Self::launch`].
    ///
    /// # Safety
    /// As [`Self::launch`], plus a non-null `live_rows_ptr` is a 4-byte aligned
    /// device word on the launch device that outlives every graph replay.
    pub unsafe fn launch_live(&self, b: &SwaCommitBatch, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let ptrs = [b.kv_step.ptr, b.ring.ptr, b.ring_slots.ptr, b.seq_first.ptr];
        let scalars = [Scalar::I32(b.rows as i32)];
        // SAFETY: validated operand extents, alignments, device id, and writer disjointness.
        unsafe { launch_twin(&self.program, self.live.as_ref(), &ptrs, &scalars, live_rows_ptr, stream) }
    }
}

#[cfg(test)]
fn validate_qkv_post_launch(
    heads: usize,
    kv_heads: usize,
    kind: AttentionKind,
    record_bytes: usize,
    b: &QkvPostBatch,
) -> Result<()> {
    validate_qkv_post_launch_on(None, heads, kv_heads, kind, record_bytes, b)
}

fn validate_qkv_post_launch_on(
    program: Option<&Program<'_>>,
    heads: usize,
    kv_heads: usize,
    kind: AttentionKind,
    record_bytes: usize,
    b: &QkvPostBatch,
) -> Result<()> {
    ensure!((1..=i32::MAX as usize).contains(&b.rows), "ergo_qkv_post: invalid rows {}", b.rows);
    let qkv_cols = (heads + 2 * kv_heads) * HEAD_DIM;
    let (cos_check, sin_check) = if kind == AttentionKind::Swa {
        (
            OperandCheck::dyn_read(b.cos, ROTARY_PAIRS * 4, 16),
            OperandCheck::dyn_read(b.sin, ROTARY_PAIRS * 4, 16),
        )
    } else {
        (
            OperandCheck::read(b.cos, 0, 16),
            OperandCheck::read(b.sin, 0, 16),
        )
    };
    let qkv_bytes = b.rows.checked_mul(qkv_cols).and_then(|v| v.checked_mul(2)).context("qkv overflow")?;
    let query_bytes = b.rows.checked_mul(heads * HEAD_DIM * 2).context("query overflow")?;
    let idx_bytes = b.rows.checked_mul(8).context("index overflow")?;
    let ops = [
        OperandCheck::read(b.qkv, qkv_bytes, 16),
        OperandCheck::read(b.q_weight, HEAD_DIM * 4, 16),
        OperandCheck::read(b.k_weight, HEAD_DIM * 4, 16),
        OperandCheck::read(b.positions, idx_bytes, 8),
        cos_check,
        sin_check,
        OperandCheck::read(b.slots, idx_bytes, 8),
        OperandCheck::write(b.query, query_bytes, 16),
        OperandCheck::dyn_inout(b.cache, record_bytes, 16),
    ];
    match program {
        Some(program) => validate_program_operands(program, "ergo_qkv_post", &ops),
        None => validate_operands("ergo_qkv_post", &ops),
    }
}

#[cfg(test)]
fn validate_attention_full_launch(
    heads: usize,
    record_bytes: usize,
    b: &AttentionFullBatch,
) -> Result<()> {
    validate_attention_full_launch_on(None, heads, record_bytes, b)
}

fn validate_attention_full_launch_on(
    program: Option<&Program<'_>>,
    heads: usize,
    record_bytes: usize,
    b: &AttentionFullBatch,
) -> Result<()> {
    ensure!(
        (1..=i32::MAX as usize).contains(&b.rows)
            && (1..=i32::MAX as usize).contains(&b.table_stride),
        "ergo_attention_full: invalid rows={} or table_stride={}", b.rows, b.table_stride
    );
    let q_bytes = b.rows.checked_mul(heads * HEAD_DIM * 2).context("q overflow")?;
    let table_rows = if b.shared_page_table { 1 } else { b.rows };
    let table_bytes = table_rows
        .checked_mul(b.table_stride)
        .and_then(|v| v.checked_mul(4))
        .context("page_table overflow")?;
    let pos_bytes = b.rows.checked_mul(8).context("positions overflow")?;
    let ops = [
        OperandCheck::read(b.q, q_bytes, 16),
        OperandCheck::dyn_read(b.kv, PAGE_ROWS * record_bytes, 16),
        OperandCheck::read(b.positions, pos_bytes, 8),
        OperandCheck::read(b.page_table, table_bytes, 4),
        OperandCheck::write(b.out, q_bytes, 16),
    ];
    match program {
        Some(program) => validate_program_operands(program, "ergo_attention_full", &ops),
        None => validate_operands("ergo_attention_full", &ops),
    }
}

#[cfg(test)]
fn validate_attention_swa_launch(
    heads: usize,
    record_bytes: usize,
    b: &AttentionSwaBatch,
) -> Result<()> {
    validate_attention_swa_launch_on(None, heads, record_bytes, b)
}

fn validate_attention_swa_launch_on(
    program: Option<&Program<'_>>,
    heads: usize,
    record_bytes: usize,
    b: &AttentionSwaBatch,
) -> Result<()> {
    ensure!((1..=i32::MAX as usize).contains(&b.rows), "ergo_attention_swa: invalid rows {}", b.rows);
    let q_bytes = b.rows.checked_mul(heads * HEAD_DIM * 2).context("q overflow")?;
    let step_bytes = b.rows.checked_mul(record_bytes).context("kv_step overflow")?;
    let idx_bytes = b.rows.checked_mul(8).context("index overflow")?;
    let first_bytes = b.rows.checked_mul(4).context("seq_first overflow")?;
    let ops = [
        OperandCheck::read(b.q, q_bytes, 16),
        OperandCheck::read(b.kv_step, step_bytes, 16),
        OperandCheck::dyn_read(b.ring, SWA_RING_ROWS * record_bytes, 16),
        OperandCheck::read(b.positions, idx_bytes, 8),
        OperandCheck::read(b.ring_slots, idx_bytes, 8),
        OperandCheck::read(b.seq_first, first_bytes, 4),
        OperandCheck::write(b.out, q_bytes, 16),
    ];
    match program {
        Some(program) => validate_program_operands(program, "ergo_attention_swa", &ops),
        None => validate_operands("ergo_attention_swa", &ops),
    }
}

#[cfg(test)]
fn validate_swa_commit_launch(record_bytes: usize, b: &SwaCommitBatch) -> Result<()> {
    validate_swa_commit_launch_on(None, record_bytes, b)
}

fn validate_swa_commit_launch_on(
    program: Option<&Program<'_>>,
    record_bytes: usize,
    b: &SwaCommitBatch,
) -> Result<()> {
    ensure!((1..=i32::MAX as usize).contains(&b.rows), "ergo_swa_commit: invalid rows {}", b.rows);
    let step_bytes = b.rows.checked_mul(record_bytes).context("kv_step overflow")?;
    let idx_bytes = b.rows.checked_mul(8).context("ring_slots overflow")?;
    let first_bytes = b.rows.checked_mul(4).context("seq_first overflow")?;
    let ops = [
        OperandCheck::read(b.kv_step, step_bytes, 16),
        OperandCheck::dyn_inout(b.ring, SWA_RING_ROWS * record_bytes, 16),
        OperandCheck::read(b.ring_slots, idx_bytes, 8),
        OperandCheck::read(b.seq_first, first_bytes, 4),
    ];
    match program {
        Some(program) => validate_program_operands(program, "ergo_swa_commit", &ops),
        None => validate_operands("ergo_swa_commit", &ops),
    }
}

/// Batch arguments for [`Norm::launch`].
#[derive(Debug, Clone, Copy)]
pub struct NormBatch {
    pub rows: usize,
    pub x: Buffer,
    pub weight: Buffer,
    pub out: Buffer,
}

/// Bound `ergo_attention_norm_{pre,post}` program.
pub struct Norm<'a> {
    program: Program<'a>,
    live: Option<Program<'a>>,
    kind: NormKind,
}

impl<'a> Norm<'a> {
    pub fn program_name(kind: NormKind) -> String {
        format!("ergo_attention_norm_{}", kind.label())
    }

    pub fn load(programs: &'a Programs<'a>, kind: NormKind) -> Result<Self> {
        let name = Self::program_name(kind);
        let program = programs.program(&name, NORM_POINTERS)?;
        Self::validate_manifest(program.spec(), kind)?;
        Ok(Self { program, live: None, kind })
    }

    pub fn validate_manifest(spec: &ProgramSpec, kind: NormKind) -> Result<()> {
        let name = Self::program_name(kind);
        check_program_abi(spec, &name, NORM_POINTERS, b"i")?;
        let g = &spec.geometry;
        ensure!(g["width"].as_u64() == Some(HIDDEN as u64), "{name}: width != {HIDDEN}");
        ensure_f64_approx(g["epsilon"].as_f64(), NORM_EPS, "epsilon", &name)?;
        ensure!(spec.scratch.is_empty(), "{name}: expects zero scratch");
        Ok(())
    }

    fn validate_launch(&self, b: &NormBatch) -> Result<()> {
        ensure!((1..=i32::MAX as usize).contains(&b.rows), "ergo_norm: invalid rows {}", b.rows);
        let in_bytes = b.rows.checked_mul(HIDDEN * self.kind.input_elem_bytes()).context("x overflow")?;
        let out_bytes = b.rows.checked_mul(HIDDEN * self.kind.output_elem_bytes()).context("out overflow")?;
        let ops = [
            OperandCheck::read(b.x, in_bytes, 16),
            OperandCheck::read(b.weight, HIDDEN * 4, 16),
            OperandCheck::write(b.out, out_bytes, 16),
        ];
        validate_program_operands(&self.program, "ergo_norm", &ops)
    }

    /// The `_live` twin a bucketed decode graph needs and the package lacks.
    pub fn missing_live(&self) -> Option<String> { missing_live_twin(&self.program) }

    /// Loads the validated `_live` twin once bucketed decode resolves active.
    pub fn bind_live(&mut self) -> Result<()> { bind_live_twin(&self.program, &mut self.live, NORM_POINTERS) }

    /// # Safety
    /// Every buffer in `b` and `stream` must belong to the CUDA device where
    /// `self` was loaded (and active at launch), and stay live and unmodified
    /// through `stream` completion.
    pub unsafe fn launch(&self, b: &NormBatch, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract; a null live word is the exact program.
        unsafe { self.launch_live(b, std::ptr::null(), stream) }
    }

    /// Zero-waste [`Self::launch`] (#300): with a non-null `live_rows_ptr` the
    /// `_live` twin runs at the same bucket scalars and skips rows at or above
    /// `*live_rows_ptr`; a null pointer is [`Self::launch`].
    ///
    /// # Safety
    /// As [`Self::launch`], plus a non-null `live_rows_ptr` is a 4-byte aligned
    /// device word on the launch device that outlives every graph replay.
    pub unsafe fn launch_live(&self, b: &NormBatch, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let ptrs = [b.x.ptr, b.weight.ptr, b.out.ptr];
        let scalars = [Scalar::I32(b.rows as i32)];
        // SAFETY: validated operand extents, alignments, device id, and writer disjointness.
        unsafe { launch_twin(&self.program, self.live.as_ref(), &ptrs, &scalars, live_rows_ptr, stream) }
    }
}

/// Batch arguments for [`ResidualGate::launch`].
#[derive(Debug, Clone, Copy)]
pub struct ResidualGateBatch {
    pub rows: usize,
    pub branch: Buffer,
    pub residual: Buffer,
    pub b: Buffer,
    pub r: Buffer,
    pub out: Buffer,
}

/// Bound `ergo_attention_residual_gate` program (`out = b * branch + r * residual`, F32).
pub struct ResidualGate<'a> {
    program: Program<'a>,
    live: Option<Program<'a>>,
}

impl<'a> ResidualGate<'a> {
    pub fn load(programs: &'a Programs<'a>) -> Result<Self> {
        let program = programs.program("ergo_attention_residual_gate", RESIDUAL_GATE_POINTERS)?;
        Self::validate_manifest(program.spec())?;
        Ok(Self { program, live: None })
    }

    pub fn validate_manifest(spec: &ProgramSpec) -> Result<()> {
        let name = "ergo_attention_residual_gate";
        check_program_abi(spec, name, RESIDUAL_GATE_POINTERS, b"i")?;
        ensure!(spec.geometry["width"].as_u64() == Some(HIDDEN as u64), "{name}: width != {HIDDEN}");
        ensure!(spec.scratch.is_empty(), "{name}: expects zero scratch");
        Ok(())
    }

    fn validate_launch(&self, b: &ResidualGateBatch) -> Result<()> {
        ensure!((1..=i32::MAX as usize).contains(&b.rows), "ergo_residual_gate: invalid rows {}", b.rows);
        let row_bytes = b.rows.checked_mul(HIDDEN * 4).context("residual row overflow")?;
        let ops = [
            OperandCheck::read(b.branch, row_bytes, 16),
            OperandCheck::read(b.residual, row_bytes, 16),
            OperandCheck::read(b.b, HIDDEN * 4, 16),
            OperandCheck::read(b.r, HIDDEN * 4, 16),
            // Kernel allows in-place `out == residual` ONLY when pointer, device, and extent match.
            OperandCheck::write_or_exact_alias(b.out, row_bytes, 16, 1),
        ];
        validate_program_operands(&self.program, "ergo_residual_gate", &ops)
    }

    /// The `_live` twin a bucketed decode graph needs and the package lacks.
    pub fn missing_live(&self) -> Option<String> { missing_live_twin(&self.program) }

    /// Loads the validated `_live` twin once bucketed decode resolves active.
    pub fn bind_live(&mut self) -> Result<()> { bind_live_twin(&self.program, &mut self.live, RESIDUAL_GATE_POINTERS) }

    /// # Safety
    /// Every buffer in `b` and `stream` must belong to the CUDA device where
    /// `self` was loaded (and active at launch) and stay live until `stream`
    /// completes; `out` may equal `residual` identically or be disjoint from all
    /// inputs.
    pub unsafe fn launch(&self, b: &ResidualGateBatch, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract; a null live word is the exact program.
        unsafe { self.launch_live(b, std::ptr::null(), stream) }
    }

    /// Zero-waste [`Self::launch`] (#300): with a non-null `live_rows_ptr` the
    /// `_live` twin runs at the same bucket scalars and skips rows at or above
    /// `*live_rows_ptr`; a null pointer is [`Self::launch`].
    ///
    /// # Safety
    /// As [`Self::launch`], plus a non-null `live_rows_ptr` is a 4-byte aligned
    /// device word on the launch device that outlives every graph replay.
    pub unsafe fn launch_live(&self, b: &ResidualGateBatch, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let ptrs = [b.branch.ptr, b.residual.ptr, b.b.ptr, b.r.ptr, b.out.ptr];
        let scalars = [Scalar::I32(b.rows as i32)];
        // SAFETY: validated operand extents, alignments, device id, and exact-or-disjoint alias rules.
        unsafe { launch_twin(&self.program, self.live.as_ref(), &ptrs, &scalars, live_rows_ptr, stream) }
    }
}

/// Grouped local EXL3 is exact TP1/TP2. The packed expert address table
/// contains one immutable, rank-local array of six pointers per expert.
pub const EXL3_GROUPED_ADDRESS_BYTES: usize = EXPERTS * 6 * 8;
const EXL3_GROUPED_SCRATCH: [&str; 7] = ["meta", "pair_indices", "pair_pos", "rotated",
    "partial", "accum", "activation"];
const EXL3_GROUPED_POINTERS: &[&str] = &["x", "ids", "addresses", "meta",
    "pair_indices", "pair_pos", "rotated", "partial", "accum", "activation", "out"];

/// Raw per-program extents (no allocator alignment), matching MoePrep and
/// the native fixed order K4 GEMM. Two projections reuse the same buffers.
pub fn exl3_grouped_scratch_extents(width: usize, rows: usize) -> Result<[usize; 7]> {
    ensure!(matches!(width, 2048 | 4096) && (1..=MAX_ROWS).contains(&rows),
        "Ergo grouped EXL3 needs TP1/2 and 1..={MAX_ROWS} rows");
    let pairs = rows * TOPK;
    let groups = pairs.min(EXPERTS);
    let tiles = groups + (pairs - groups) / 16;
    let meta = (4 + 3 * EXPERTS + tiles) * 4;
    Ok([meta, pairs * 4, pairs * 4, pairs * HIDDEN * 2,
        pairs * exl3_rank_partial_stride_for_width(width)? * 4,
        pairs * HIDDEN * 4, pairs * width * 2])
}

/// One aligned, named scratch backing for the seven disjoint views.
pub fn exl3_grouped_workspace(width: usize, rows: usize) -> Result<([usize; 7], usize)> {
    let extents = exl3_grouped_scratch_extents(width, rows)?;
    let mut offsets = [0; 7];
    let mut cursor = 0usize;
    for (slot, bytes) in offsets.iter_mut().zip(extents) {
        cursor = cursor.checked_add(255).context("Ergo grouped alignment overflow")? / 256 * 256;
        *slot = cursor;
        cursor = cursor.checked_add(bytes).context("Ergo grouped workspace overflow")?;
    }
    Ok((offsets, cursor.checked_add(255).context("Ergo grouped workspace alignment overflow")? / 256 * 256))
}

#[derive(Debug, Clone, Copy)]
pub struct Exl3GroupedBatch {
    pub rows: usize,
    pub cta_limit: usize,
    pub x: Buffer,
    pub ids: Buffer,
    pub addresses: Buffer,
    pub scratch: [Buffer; 7],
    pub out: Buffer,
}

pub struct Exl3Grouped<'a> {
    program: Program<'a>,
    live: Option<Program<'a>>,
    width: usize,
    max_rows: usize,
}

impl<'a> Exl3Grouped<'a> {
    pub fn program_name(width: usize) -> String { format!("ergo_exl3_grouped_{width}") }

    pub fn load(programs: &'a Programs<'a>, width: usize, rows: usize) -> Result<Self> {
        let name = Self::program_name(width);
        let program = programs.program(&name, EXL3_GROUPED_POINTERS)?;
        let max_rows = program.spec().capacity_rows as usize;
        Self::validate_manifest(program.spec(), width, max_rows)?;
        ensure!((1..=max_rows).contains(&rows), "{name}: live capacity exceeds native export");
        Ok(Self { program, live: None, width, max_rows })
    }

    pub fn validate_manifest(spec: &ProgramSpec, width: usize, max_rows: usize) -> Result<()> {
        let name = Self::program_name(width);
        let scratch = exl3_grouped_scratch_extents(width, max_rows)?;
        check_program_abi(spec, &name, EXL3_GROUPED_POINTERS, b"ii")?;
        ensure!(spec.capacity_rows as usize == max_rows, "{name}: capacity differs");
        let g = &spec.geometry;
        for (key, expected) in [("hidden", HIDDEN as u64), ("intermediate", INTERMEDIATE as u64),
            ("width", width as u64), ("experts", EXPERTS as u64), ("topk", TOPK as u64),
            ("bits", 4), ("unit", 128), ("max_rows", max_rows as u64),
            ("multiplier", u64::from(EXL3_MUL1_MULTIPLIER))] {
            ensure!(g[key].as_u64() == Some(expected), "{name}: geometry {key} differs");
        }
        for (key, expected) in [("codebook", "mul1"), ("activation", "relu2"),
            ("arithmetic_route", "native_legacy_m16_device_grouped"), ("output_dtype", "bf16")] {
            ensure!(g[key].as_str() == Some(expected), "{name}: geometry {key} differs");
        }
        ensure!(g["projections"] == serde_json::json!(["up","down"]) &&
            g["address_table_order"] == serde_json::json!(["up_trellis","up_suh","up_svh","down_trellis","down_suh","down_svh"]),
            "{name}: exact two-projection descriptor ABI differs");
        ensure!(spec.scratch.len() == EXL3_GROUPED_SCRATCH.len(), "{name}: scratch keys differ");
        for (key, bytes) in EXL3_GROUPED_SCRATCH.into_iter().zip(scratch) {
            ensure!(spec.scratch.get(key) == Some(&(bytes as u64)), "{name}: scratch {key} differs");
        }
        Ok(())
    }

    fn validate_launch(&self, b: &Exl3GroupedBatch) -> Result<()> {
        ensure!((1..=self.max_rows).contains(&b.rows) && (1..=i32::MAX as usize).contains(&b.cta_limit),
            "Ergo grouped EXL3 rows/CTA extent invalid");
        let extents = exl3_grouped_scratch_extents(self.width, b.rows)?;
        let mut ops = vec![
            OperandCheck::read(b.x, b.rows * HIDDEN * 2, 16),
            OperandCheck::read(b.ids, b.rows * TOPK * 4, 4),
            OperandCheck::read(b.addresses, EXL3_GROUPED_ADDRESS_BYTES, 16),
            OperandCheck::write(b.out, b.rows * TOPK * HIDDEN * 2, 16),
        ];
        ops.extend(b.scratch.iter().zip(extents).map(|(&buffer, bytes)| OperandCheck::write(buffer, bytes, 16)));
        validate_program_operands(&self.program, "Ergo grouped EXL3", &ops)
    }

    /// The `_live` twin a bucketed decode graph needs and the package lacks.
    pub fn missing_live(&self) -> Option<String> { missing_live_twin(&self.program) }

    /// Loads the validated `_live` twin once bucketed decode resolves active.
    pub fn bind_live(&mut self) -> Result<()> { bind_live_twin(&self.program, &mut self.live, EXL3_GROUPED_POINTERS) }

    /// # Safety
    /// `addresses` is a startup-sealed exact TP1/TP2 array of 256x6
    /// pointers into the retained rank-local arenas, using the manifest's
    /// order. Their contents, input, output and scratch remain live through
    /// completion; no caller mutates them during a captured replay.
    pub unsafe fn launch(&self, b: &Exl3GroupedBatch, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract; a null live word is the exact program.
        unsafe { self.launch_live(b, std::ptr::null(), stream) }
    }

    /// Zero-waste [`Self::launch`] (#300): with a non-null `live_rows_ptr` the
    /// `_live` twin runs at the same bucket scalars and skips rows at or above
    /// `*live_rows_ptr`; a null pointer is [`Self::launch`].
    ///
    /// # Safety
    /// As [`Self::launch`], plus a non-null `live_rows_ptr` is a 4-byte aligned
    /// device word on the launch device that outlives every graph replay.
    pub unsafe fn launch_live(&self, b: &Exl3GroupedBatch, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let ptrs = [b.x.ptr, b.ids.ptr, b.addresses.ptr,
            b.scratch[0].ptr, b.scratch[1].ptr, b.scratch[2].ptr, b.scratch[3].ptr,
            b.scratch[4].ptr, b.scratch[5].ptr, b.scratch[6].ptr, b.out.ptr];
        let scalars = [Scalar::I32(b.rows as i32), Scalar::I32(b.cta_limit as i32)];
        // SAFETY: operands checked and embedded weight owners sealed by caller.
        unsafe { launch_twin(&self.program, self.live.as_ref(), &ptrs, &scalars, live_rows_ptr, stream) }
    }
}

/// Batch arguments for [`Exl3Rank::launch`].
#[derive(Debug, Clone, Copy)]
pub struct Exl3RankBatch {
    pub rows: usize,
    pub cta_limit: usize,
    pub x: Buffer,
    pub up_trellis: Buffer,
    pub up_suh: Buffer,
    pub up_svh: Buffer,
    pub down_trellis: Buffer,
    pub down_suh: Buffer,
    pub down_svh: Buffer,
    pub up_rotated: Buffer,
    pub down_rotated: Buffer,
    pub rotation_table: Buffer,
    pub up_scales: Buffer,
    pub down_scales: Buffer,
    pub partial: Buffer,
    pub up_accum: Buffer,
    pub activation: Buffer,
    pub down_accum: Buffer,
    pub output: Buffer,
}

/// Bound `ergo_exl3_rank_{width}` program for one exact H128 width slice.
pub struct Exl3Rank<'a> {
    program: Program<'a>,
    width: usize,
    max_rows: usize,
}

impl<'a> Exl3Rank<'a> {
    pub fn program_name(width: usize) -> String {
        format!("ergo_exl3_rank_{width}")
    }

    pub fn load(programs: &'a Programs<'a>, width: usize, max_rows: usize) -> Result<Self> {
        let name = Self::program_name(width);
        let program = programs.program(&name, EXL3_RANK_POINTERS)?;
        Self::validate_manifest(program.spec(), width, max_rows)?;
        Ok(Self { program, width, max_rows })
    }

    pub fn validate_manifest(spec: &ProgramSpec, width: usize, max_rows: usize) -> Result<()> {
        let name = Self::program_name(width);
        let scratch = exl3_rank_scratch_extents(width, max_rows)?;
        check_program_abi(spec, &name, EXL3_RANK_POINTERS, b"ii")?;
        ensure!(spec.capacity_rows as usize == max_rows, "{name}: capacity_rows differs");
        let payload_bytes = (HIDDEN * width * EXL3_BITS) / 8;
        let unit_bytes = (HIDDEN * EXL3_UNIT * EXL3_BITS) / 8;
        let g = &spec.geometry;
        for (key, value) in [
            ("hidden", HIDDEN as u64),
            ("intermediate", INTERMEDIATE as u64),
            ("width", width as u64),
            ("units", (width / EXL3_UNIT) as u64),
            ("experts", EXPERTS as u64),
            ("topk", TOPK as u64),
            ("max_rows", max_rows as u64),
            ("multiplier", u64::from(EXL3_MUL1_MULTIPLIER)),
            ("bits", EXL3_BITS as u64),
            ("packed_unit_bytes", unit_bytes as u64),
            ("payload_bytes", payload_bytes as u64),
        ] {
            ensure!(g[key].as_u64() == Some(value), "{name}: geometry {key} differs");
        }
        for (key, expected) in [
            ("codebook", "mul1"),
            ("activation", "relu2"),
            ("arithmetic_route", "native_legacy_m16"),
            ("output_dtype", "f32"),
        ] {
            ensure!(g[key].as_str() == Some(expected), "{name}: geometry {key} differs");
        }
        ensure!(
            g["projections"] == serde_json::json!(["up", "down"]),
            "{name}: geometry projections must be [up, down]"
        );
        let names = [
            "up_rotated", "down_rotated", "rotation_table", "up_scales",
            "down_scales", "partial", "up_accum", "activation", "down_accum",
        ];
        ensure!(spec.scratch.len() == names.len(), "{name}: scratch key count mismatch");
        for (key, expected) in names.into_iter().zip(scratch) {
            ensure!(spec.scratch.get(key) == Some(&(expected as u64)),
                "{name}: scratch {key} expected {expected}");
        }
        Ok(())
    }

    pub fn width(&self) -> usize { self.width }
    pub fn max_rows(&self) -> usize { self.max_rows }

    fn validate_launch(&self, b: &Exl3RankBatch) -> Result<()> {
        ensure!((1..=self.max_rows).contains(&b.rows) && (1..=i32::MAX as usize).contains(&b.cta_limit),
            "ergo_exl3_rank: rows={} cta_limit={} invalid", b.rows, b.cta_limit);
        let payload_bytes = (HIDDEN * self.width * EXL3_BITS) / 8;
        let scratch = exl3_rank_scratch_extents(self.width, b.rows)?;
        let ops = [
            OperandCheck::read(b.x, b.rows * HIDDEN * 2, 16),
            OperandCheck::read(b.up_trellis, payload_bytes, 16),
            OperandCheck::read(b.up_suh, HIDDEN * 2, 16),
            OperandCheck::read(b.up_svh, self.width * 2, 16),
            OperandCheck::read(b.down_trellis, payload_bytes, 16),
            OperandCheck::read(b.down_suh, self.width * 2, 16),
            OperandCheck::read(b.down_svh, HIDDEN * 2, 16),
            OperandCheck::write(b.up_rotated, scratch[0], 16),
            OperandCheck::write(b.down_rotated, scratch[1], 16),
            OperandCheck::write(b.rotation_table, scratch[2], 16),
            OperandCheck::write(b.up_scales, scratch[3], 16),
            OperandCheck::write(b.down_scales, scratch[4], 16),
            OperandCheck::write(b.partial, scratch[5], 16),
            OperandCheck::write(b.up_accum, scratch[6], 16),
            OperandCheck::write(b.activation, scratch[7], 16),
            OperandCheck::write(b.down_accum, scratch[8], 16),
            OperandCheck::write(b.output, b.rows * HIDDEN * 4, 16),
        ];
        validate_program_operands(&self.program, "ergo_exl3_rank", &ops)
    }

    /// # Safety
    /// All weight, scratch, input, and output buffers in `b` as well as `stream`
    /// must belong to the CUDA device where `self` was loaded (and active at
    /// launch), and remain live and unmodified until `stream` completes.
    pub unsafe fn launch(&self, b: &Exl3RankBatch, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let ptrs = [
            b.x.ptr, b.up_trellis.ptr, b.up_suh.ptr, b.up_svh.ptr,
            b.down_trellis.ptr, b.down_suh.ptr, b.down_svh.ptr,
            b.up_rotated.ptr, b.down_rotated.ptr, b.rotation_table.ptr,
            b.up_scales.ptr, b.down_scales.ptr, b.partial.ptr,
            b.up_accum.ptr, b.activation.ptr, b.down_accum.ptr, b.output.ptr,
        ];
        let scalars = [Scalar::I32(b.rows as i32), Scalar::I32(b.cta_limit as i32)];
        // SAFETY: validated all 17 operand extents, alignments, device id, and pairwise writer disjointness.
        unsafe { self.program.launch(&ptrs, &scalars, stream) }
    }
}

/// Batch arguments for [`Exl3Route::launch`].
#[derive(Debug, Clone, Copy)]
pub struct Exl3RouteBatch {
    pub rows: usize,
    pub region_rows: usize,
    pub cta_limit: usize,
    pub source: Buffer,
    pub slots: Buffer,
    pub output: Buffer,
}

/// Bound `ergo_exl3_gather` or `ergo_exl3_scatter` program.
pub struct Exl3Route<'a> {
    program: Program<'a>,
    kind: Exl3RouteKind,
    max_rows: usize,
}

impl<'a> Exl3Route<'a> {
    pub fn load(programs: &'a Programs<'a>, kind: Exl3RouteKind, max_rows: usize) -> Result<Self> {
        let program = programs.program(kind.program_name(), EXL3_ROUTE_POINTERS)?;
        Self::validate_manifest(program.spec(), kind, max_rows)?;
        Ok(Self { program, kind, max_rows })
    }

    pub fn validate_manifest(spec: &ProgramSpec, kind: Exl3RouteKind, max_rows: usize) -> Result<()> {
        ensure!((1..=MAX_ROWS).contains(&max_rows), "ergo_exl3 route max_rows {max_rows} invalid");
        let name = kind.program_name();
        check_program_abi(spec, name, EXL3_ROUTE_POINTERS, b"iii")?;
        ensure!(spec.capacity_rows as usize == max_rows, "{name}: capacity_rows differs");
        let g = &spec.geometry;
        ensure!(
            g["hidden"].as_u64() == Some(HIDDEN as u64)
                && g["topk"].as_u64() == Some(TOPK as u64)
                && g["max_rows"].as_u64() == Some(max_rows as u64)
                && g["ingress"].as_bool() == Some(kind == Exl3RouteKind::Gather)
                && spec.scratch.is_empty(),
            "{name}: route geometry/scratch mismatch"
        );
        Ok(())
    }

    fn validate_launch(&self, b: &Exl3RouteBatch) -> Result<()> {
        ensure!(
            (1..=self.max_rows).contains(&b.rows)
                && (1..=self.max_rows).contains(&b.region_rows)
                && (1..=i32::MAX as usize).contains(&b.cta_limit),
            "{}: rows={} region_rows={} cta_limit={} invalid",
            self.kind.program_name(), b.rows, b.region_rows, b.cta_limit
        );
        let (src_bytes, out_op) = match self.kind {
            Exl3RouteKind::Gather => (
                b.region_rows * HIDDEN * 2,
                OperandCheck::write(b.output, b.rows * HIDDEN * 2, 16),
            ),
            Exl3RouteKind::Scatter => (
                b.rows * HIDDEN * 4,
                OperandCheck::inout(b.output, b.region_rows * TOPK * HIDDEN * 4, 16),
            ),
        };
        let ops = [
            OperandCheck::read(b.source, src_bytes, 16),
            OperandCheck::read(b.slots, b.rows * 4, 4),
            out_op,
        ];
        validate_program_operands(&self.program, self.kind.program_name(), &ops)
    }

    /// # Safety
    /// - Every buffer in `b` and `stream` must belong to the CUDA device where
    ///   `self` was loaded (and active at launch), and stay valid through
    ///   `stream` completion.
    /// - `slots[0..b.rows]` (`i32`) entries in `0..(b.region_rows * TOPK)`
    ///   address `source[slot / TOPK]` (`Gather`) or `output[slot]` (`Scatter`,
    ///   strictly unique across `0..b.rows` to prevent write races); entries `< 0`
    ///   or `>= b.region_rows * TOPK` act as no-op sentinels.
    pub unsafe fn launch(&self, b: &Exl3RouteBatch, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let ptrs = [b.source.ptr, b.slots.ptr, b.output.ptr];
        let scalars = [
            Scalar::I32(b.rows as i32),
            Scalar::I32(b.region_rows as i32),
            Scalar::I32(b.cta_limit as i32),
        ];
        // SAFETY: validated operand extents, alignments, device id, and writer disjointness.
        unsafe { self.program.launch(&ptrs, &scalars, stream) }
    }
}

/// Batch arguments for [`Exl3Partial::launch`].
#[derive(Debug, Clone, Copy)]
pub struct Exl3PartialBatch {
    pub region_rows: usize,
    pub rows: usize,
    pub local_experts: usize,
    pub fc2: Buffer,
    pub svh: Buffer,
    pub ids: Buffer,
    pub expert_map: Buffer,
    pub row_map: Buffer,
    /// The canonical BF16 direction per local expert, `q [local_experts, 8192]` (RFC #573):
    /// `Some` exactly for a referenced writer.
    pub q: Option<Buffer>,
    pub out: Buffer,
}

/// Bound `ergo_exl3_partial_{bf16,nvfp4,fp8,i8,i6}` program (`nvfp4` writes the row-scaled record) converting F32 rank outputs
/// (`[rows, topk, 8192]`) into unweighted packed/BF16 partial replies (`[region_rows, topk, record]`), or the
/// referenced `ergo_exl3_partial_{i8,i6}_ref` (RFC #573) that sends `fma(-g, q, y)` and the gain `g`.
pub struct Exl3Partial<'a> {
    program: Program<'a>,
    format: PartialFormat,
    reference: bool,
    max_rows: usize,
}

impl<'a> Exl3Partial<'a> {
    /// The exported writer for `(format, reference)`: every plain format (i6 included) and the
    /// referenced i8/i6. Any other pair is refused.
    pub fn program_name(format: PartialFormat, reference: bool) -> Result<String> {
        if reference {
            format.reference_format()?;
        }
        Ok(format!("ergo_exl3_partial_{}{}", format.label(), if reference { "_ref" } else { "" }))
    }

    pub fn load(programs: &'a Programs<'a>, format: PartialFormat, reference: bool, max_rows: usize) -> Result<Self> {
        let name = Self::program_name(format, reference)?;
        let pointers = if reference { EXL3_PARTIAL_REF_POINTERS } else { EXL3_PARTIAL_POINTERS };
        let program = programs.program(&name, pointers)?;
        Self::validate_manifest(program.spec(), format, reference, max_rows)?;
        Ok(Self { program, format, reference, max_rows })
    }

    pub fn validate_manifest(spec: &ProgramSpec, format: PartialFormat, reference: bool, max_rows: usize) -> Result<()> {
        ensure!((1..=MAX_ROWS).contains(&max_rows), "ergo_exl3_partial max_rows {max_rows} invalid");
        let name = Self::program_name(format, reference)?;
        let pointers = if reference { EXL3_PARTIAL_REF_POINTERS } else { EXL3_PARTIAL_POINTERS };
        check_program_abi(spec, &name, pointers, b"iiii")?;
        ensure!(spec.capacity_rows as usize == max_rows, "{name}: capacity_rows differs");
        let g = &spec.geometry;
        ensure!(
            g["width"].as_u64() == Some(HIDDEN as u64)
                && g["topk"].as_u64() == Some(TOPK as u64)
                && g["format"].as_str() == Some(format.record())
                && g["rotated"].as_bool() == Some(false)
                && g["row_bytes"].as_u64() == Some(format.record_bytes(reference)? as u64)
                && spec.scratch.is_empty(),
            "{name}: geometry/scratch mismatch"
        );
        if reference || format == PartialFormat::I6 {
            // SparkInfer expert_partial_ref: the reference flag and the trailer gain offset.
            let gain = if reference { serde_json::json!(format.gain_offset()?) } else { serde_json::Value::Null };
            ensure!(g["reference"].as_bool() == Some(reference) && g["gain_offset"] == gain,
                "{name}: reference geometry differs");
        }
        Ok(())
    }

    pub fn format(&self) -> PartialFormat { self.format }
    pub fn reference(&self) -> bool { self.reference }

    /// Bytes of one record this writer stores.
    pub fn record_bytes(&self) -> usize {
        self.format.record_bytes(self.reference).expect("validated at load")
    }

    fn validate_launch(&self, b: &Exl3PartialBatch) -> Result<()> {
        ensure!(
            (1..=self.max_rows).contains(&b.rows)
                && b.region_rows <= b.rows
                && b.local_experts <= EXPERTS
                && (b.region_rows == 0 || b.local_experts > 0),
            "ergo_exl3_partial: rows={} region_rows={} local_experts={} invalid",
            b.rows, b.region_rows, b.local_experts
        );
        let mut ops = vec![
            OperandCheck::read(b.fc2, b.rows * TOPK * HIDDEN * 4, 16),
            OperandCheck::read(b.svh, b.local_experts * HIDDEN * 2, 16),
            OperandCheck::read(b.ids, b.rows * TOPK * 4, 4),
            OperandCheck::read(b.expert_map, EXPERTS * 4, 4),
            OperandCheck::read(b.row_map, b.region_rows * 4, 4),
        ];
        match (self.reference, b.q) {
            (true, Some(q)) => ops.push(OperandCheck::read(q, b.local_experts * HIDDEN * 2, 16)),
            (false, None) => {}
            (true, None) => anyhow::bail!("{}: a referenced writer needs its direction table q", self.program.spec().name),
            (false, Some(_)) => anyhow::bail!("{}: a plain writer takes no direction table", self.program.spec().name),
        }
        ops.push(OperandCheck::write(b.out, b.region_rows * TOPK * self.record_bytes(), 16).allow_mapped_output());
        validate_program_operands(&self.program, "ergo_exl3_partial", &ops)
    }

    /// # Safety
    /// - Every buffer in `b` and `stream` must belong to the CUDA device where
    ///   `self` was loaded (and active at launch), and stay live and unmodified
    ///   through `stream` completion.
    /// - `row_map[0..b.region_rows]` entries (`u32`) are unsigned token row
    ///   indices: values `< b.rows` address `b.fc2[row]` and write
    ///   `b.out[region]`, while sentinel values `>= b.rows` skip reading `b.fc2`
    ///   and leave `b.out[region]` untouched.
    /// - `ids[0..b.rows, 0..TOPK]` (`i32`) and `expert_map[0..EXPERTS]` (`i32`)
    ///   must remain in `0..EXPERTS` and `0..b.local_experts` respectively (or
    ///   carry out-of-range sentinels `< 0` / `>=` bound when unmapped; a referenced
    ///   writer sends an unmapped route with `g = 0`).
    pub unsafe fn launch(&self, b: &Exl3PartialBatch, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let mut ptrs = vec![
            b.fc2.ptr, b.svh.ptr, b.ids.ptr,
            b.expert_map.ptr, b.row_map.ptr,
        ];
        ptrs.extend(b.q.map(|q| q.ptr));
        ptrs.push(b.out.ptr);
        let scalars = [
            Scalar::I32(b.region_rows as i32),
            Scalar::I32(b.rows as i32),
            Scalar::I32(b.local_experts as i32),
            Scalar::I32(EXPERTS as i32),
        ];
        // SAFETY: validated operand extents, alignments, device id, and writer disjointness.
        unsafe { self.program.launch(&ptrs, &scalars, stream) }
    }
}

/// Exact scratch sizes `[down_rotated, rotation_table, down_scales, partial, down_accum]` of
/// `ergo_exl3_down_{width}` at `rows`.
pub fn exl3_down_scratch_extents(width: usize, rows: usize) -> Result<[usize; 5]> {
    ensure!(EXL3_WIDTHS.contains(&width), "Ergo EXL3 width {width} must be one of {EXL3_WIDTHS:?}");
    ensure!((1..=MAX_ROWS).contains(&rows), "Ergo EXL3 down rows {rows} must be in 1..={MAX_ROWS}");
    let stride = exl3_rank_partial_stride(width)?;
    Ok([
        rows.checked_mul(width * 2).context("down_rotated overflow")?,
        16,
        (width / EXL3_UNIT) * 2,
        rows.checked_mul(stride).and_then(|v| v.checked_mul(4)).context("partial overflow")?,
        rows.checked_mul(HIDDEN).and_then(|v| v.checked_mul(4)).context("down_accum overflow")?,
    ])
}

/// One scratch set every width in `widths` can launch from at `rows`: 256-byte aligned
/// offsets of the five regions `[down_rotated, rotation_table, down_scales, partial,
/// down_accum]` (each the largest over `widths`) and the total bytes.
pub fn exl3_down_workspace(widths: &[usize], rows: usize) -> Result<([usize; 5], usize)> {
    ensure!(!widths.is_empty(), "Ergo EXL3 down workspace needs a width");
    let mut extents = [0usize; 5];
    for &width in widths {
        for (slot, bytes) in extents.iter_mut().zip(exl3_down_scratch_extents(width, rows)?) {
            *slot = (*slot).max(bytes);
        }
    }
    let mut offsets = [0; 5];
    let mut cursor = 0usize;
    for (slot, bytes) in offsets.iter_mut().zip(extents) {
        cursor = cursor.checked_add(255).context("Ergo EXL3 down alignment overflow")? / 256 * 256;
        *slot = cursor;
        cursor = cursor.checked_add(bytes).context("Ergo EXL3 down workspace overflow")?;
    }
    Ok((offsets, cursor.checked_add(255).context("Ergo EXL3 down workspace alignment overflow")? / 256 * 256))
}

/// Batch arguments for [`Exl3Down::launch`].
#[derive(Debug, Clone, Copy)]
pub struct Exl3DownBatch {
    /// Rows of `x` (the reply-direction derivation launches one expert per launch, rows = 1).
    pub rows: usize,
    pub cta_limit: usize,
    /// F32 `[rows, width]`, prescaled by the caller to `max|x|` in `[1, 2)`.
    pub x: Buffer,
    pub down_trellis: Buffer,
    pub down_suh: Buffer,
    pub down_svh: Buffer,
    pub down_rotated: Buffer,
    pub rotation_table: Buffer,
    pub down_scales: Buffer,
    pub partial: Buffer,
    pub down_accum: Buffer,
    /// F32 `[rows, 8192]`: `W_r x` in the rank's restored output basis.
    pub output: Buffer,
}

/// Bound `ergo_exl3_down_{width}` (SparkInfer `ergo_exl3_down`, RFC #573 §2): the exact
/// `down_in -> down -> down_out` chain of `ergo_exl3_rank_{width}` over an F32 input, for a
/// Spark rank's reply-direction derivation at load.
pub struct Exl3Down<'a> {
    program: Program<'a>,
    width: usize,
    max_rows: usize,
}

impl<'a> Exl3Down<'a> {
    fn program_name(width: usize, mode: ErgoSparkExl3Mode) -> Result<String> {
        match mode {
            ErgoSparkExl3Mode::Rank => Ok(format!("ergo_exl3_down_{width}")),
            ErgoSparkExl3Mode::Grouped => {
                ensure!(matches!(width, 640 | 768), "grouped Ergo down requires a TP6 width");
                Ok(format!("ergo_exl3_down_grouped_{width}"))
            }
        }
    }

    /// The two layouts share the same one-row scratch and arithmetic. Their tile
    /// addressing differs, so never fall back to the other program on a miss.
    pub fn load(programs: &'a Programs<'a>, width: usize, mode: ErgoSparkExl3Mode) -> Result<Self> {
        let name = Self::program_name(width, mode)?;
        let program = programs.program(&name, EXL3_DOWN_POINTERS)?;
        let max_rows = program.spec().capacity_rows as usize;
        Self::validate_manifest(program.spec(), width, max_rows, mode)?;
        Ok(Self { program, width, max_rows })
    }

    fn validate_manifest(spec: &ProgramSpec, width: usize, max_rows: usize, mode: ErgoSparkExl3Mode) -> Result<()> {
        let name = Self::program_name(width, mode)?;
        let route = match mode {
            ErgoSparkExl3Mode::Rank => "native_legacy_m16",
            ErgoSparkExl3Mode::Grouped => "native_legacy_m16_k16n16",
        };
        let scratch = exl3_down_scratch_extents(width, max_rows)?;
        check_program_abi(spec, &name, EXL3_DOWN_POINTERS, b"ii")?;
        ensure!(spec.capacity_rows as usize == max_rows, "{name}: capacity_rows differs");
        let g = &spec.geometry;
        for (key, value) in [
            ("hidden", HIDDEN as u64),
            ("width", width as u64),
            ("units", (width / EXL3_UNIT) as u64),
            ("max_rows", max_rows as u64),
            ("multiplier", u64::from(EXL3_MUL1_MULTIPLIER)),
            ("bits", EXL3_BITS as u64),
            ("payload_bytes", (HIDDEN * width * EXL3_BITS / 8) as u64),
        ] {
            ensure!(g[key].as_u64() == Some(value), "{name}: geometry {key} differs");
        }
        for (key, expected) in [
            ("codebook", "mul1"),
            ("arithmetic_route", route),
            ("input_dtype", "f32"),
            ("output_dtype", "f32"),
        ] {
            ensure!(g[key].as_str() == Some(expected), "{name}: geometry {key} differs");
        }
        ensure!(g["projections"] == serde_json::json!(["down"]) && g["identity"].as_bool() == Some(false),
            "{name}: geometry must be the plain down projection");
        ensure!(spec.scratch.len() == EXL3_DOWN_SCRATCH.len(), "{name}: scratch key count mismatch");
        for (key, expected) in EXL3_DOWN_SCRATCH.into_iter().zip(scratch) {
            ensure!(spec.scratch.get(key) == Some(&(expected as u64)),
                "{name}: scratch {key} expected {expected}");
        }
        Ok(())
    }

    pub fn width(&self) -> usize { self.width }
    pub fn max_rows(&self) -> usize { self.max_rows }

    fn validate_launch(&self, b: &Exl3DownBatch) -> Result<()> {
        ensure!((1..=self.max_rows).contains(&b.rows) && (1..=i32::MAX as usize).contains(&b.cta_limit),
            "ergo_exl3_down: rows={} (1..={}) cta_limit={} invalid", b.rows, self.max_rows, b.cta_limit);
        let scratch = exl3_down_scratch_extents(self.width, b.rows)?;
        let ops = [
            OperandCheck::read(b.x, b.rows * self.width * 4, 16),
            OperandCheck::read(b.down_trellis, HIDDEN * self.width * EXL3_BITS / 8, 16),
            OperandCheck::read(b.down_suh, self.width * 2, 16),
            OperandCheck::read(b.down_svh, HIDDEN * 2, 16),
            OperandCheck::write(b.down_rotated, scratch[0], 16),
            OperandCheck::write(b.rotation_table, scratch[1], 16),
            OperandCheck::write(b.down_scales, scratch[2], 16),
            OperandCheck::write(b.partial, scratch[3], 16),
            OperandCheck::write(b.down_accum, scratch[4], 16),
            OperandCheck::write(b.output, b.rows * HIDDEN * 4, 16),
        ];
        validate_program_operands(&self.program, "ergo_exl3_down", &ops)
    }

    /// # Safety
    /// All weight, scratch, input and output buffers in `b` and `stream` belong to the CUDA
    /// device where `self` was loaded (active at launch) and stay live and unmodified until
    /// `stream` completes.
    pub unsafe fn launch(&self, b: &Exl3DownBatch, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let ptrs = [
            b.x.ptr, b.down_trellis.ptr, b.down_suh.ptr, b.down_svh.ptr,
            b.down_rotated.ptr, b.rotation_table.ptr, b.down_scales.ptr,
            b.partial.ptr, b.down_accum.ptr, b.output.ptr,
        ];
        let scalars = [Scalar::I32(b.rows as i32), Scalar::I32(b.cta_limit as i32)];
        // SAFETY: validated all 10 operand extents, alignments, device id, and pairwise writer disjointness.
        unsafe { self.program.launch(&ptrs, &scalars, stream) }
    }
}

/// Batch arguments for [`Exl3RotPartial::launch`].
#[derive(Debug, Clone, Copy)]
pub struct Exl3RotPartialBatch {
    pub region_rows: usize,
    pub rows: usize,
    pub local_experts: usize,
    pub fc2: Buffer,
    pub svh: Buffer,
    pub ids: Buffer,
    pub expert_map: Buffer,
    pub row_map: Buffer,
    pub q: Option<Buffer>,
    pub out: Buffer,
    pub nonfinite_flag: Buffer,
}

/// Bound checked rotated `ergo_exl3_rot_partial_{bf16,nvfp4,fp8,i8,i6}`
/// program (8 pointers for i6 with mean, 7 otherwise) consuming grouped BF16 rotated FC2 (`[rows, 8, 8192]`) and writing
/// unweighted partial replies plus a device `u32` non-finite completion flag.
pub struct Exl3RotPartial<'a> {
    program: Program<'a>,
    format: PartialFormat,
    reference: bool,
    max_region_rows: usize,
}

impl<'a> Exl3RotPartial<'a> {
    pub fn program_name(format: PartialFormat) -> String {
        format!("ergo_exl3_rot_partial_{}", format.label())
    }

    fn abi(format: PartialFormat, reference: bool) -> Result<(String, &'static [&'static str])> {
        if reference {
            ensure!(format == PartialFormat::I6, "grouped referenced replies require i6");
            Ok(("ergo_exl3_rot_partial_i6_ref".into(),
                &["fc2", "svh", "ids", "expert_map", "row_map", "q", "out", "nonfinite_flag"]))
        } else {
            Ok((Self::program_name(format), EXL3_ROT_PARTIAL_POINTERS))
        }
    }

    pub fn load(programs: &'a Programs<'a>, format: PartialFormat, reference: bool) -> Result<Self> {
        let (name, pointers) = Self::abi(format, reference)?;
        let program = programs.program(&name, pointers)?;
        let max_region_rows = Self::validate_manifest(program.spec(), format, reference)?;
        Ok(Self { program, format, reference, max_region_rows })
    }

    pub fn validate_export(programs: &Programs<'_>, format: PartialFormat, reference: bool) -> Result<()> {
        let (name, _) = Self::abi(format, reference)?;
        let spec = programs.spec(&name).with_context(|| {
            format!("Ergo Spark grouped EXL3 requires checked rotated partial program {name}")
        })?;
        Self::validate_manifest(spec, format, reference)?;
        Ok(())
    }

    pub fn format(&self) -> PartialFormat { self.format }
    pub fn max_region_rows(&self) -> usize { self.max_region_rows }

    fn validate_manifest(spec: &ProgramSpec, format: PartialFormat, reference: bool) -> Result<usize> {
        let (name, pointers) = Self::abi(format, reference)?;
        check_program_abi(spec, &name, pointers, b"iiii")?;
        let g = &spec.geometry;
        if reference {
            ensure!(g["reference"] == true && g["gain_offset"] == format.gain_offset()?,
                "{name}: referenced gain geometry mismatch");
        } else {
            ensure!(g["reference"].is_null() && g["gain_offset"].is_null(),
                "{name}: unexpected reference geometry");
        }
        let max_region_rows = g["max_region_rows"]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0 && v <= i32::MAX as usize)
            .with_context(|| format!("{name}: geometry max_region_rows must be a positive i32"))?;
        ensure!(
            g["width"].as_u64() == Some(HIDDEN as u64)
                && g["topk"].as_u64() == Some(TOPK as u64)
                && g["format"].as_str() == Some(format.record())
                && g["rotated"].as_bool() == Some(true)
                && g["row_bytes"].as_u64() == Some(format.row_bytes() as u64)
                && g["fc2_dtype"].as_str() == Some("bf16")
                && g["check_nonfinite"].as_bool() == Some(true)
                && spec.scratch.is_empty(),
            "{name}: checked rotated partial geometry/scratch mismatch"
        );
        Ok(max_region_rows)
    }

    pub fn validate_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<usize> {
        let fmt = spec.geometry["format"]
            .as_str()
            .with_context(|| format!("{}: missing format", spec.name))?;
        let format = parse_partial_format(fmt)?;
        let reference = entry["op"] == "ergo_exl3_rot_partial_ref";
        let max_region_rows = Self::validate_manifest(spec, format, reference)?;
        let name = &spec.name;
        let out_dtype = if format == PartialFormat::Bf16 { "bfloat16" } else { "uint8" };
        let out_shape = format!(
            "[region_rows,{TOPK},{}]",
            if format == PartialFormat::Bf16 { HIDDEN } else { format.row_bytes() }
        );
        let mut expected_pointers = vec![
            ("fc2", "bfloat16", format!("[rows,{TOPK},{HIDDEN}]"), "in"),
            ("svh", "float16", format!("[local_experts,{HIDDEN}]"), "in"),
            ("ids", "int32", format!("[rows,{TOPK}]"), "in"),
            ("expert_map", "int32", "[experts]".to_owned(), "in"),
            ("row_map", "uint32", "[region_rows]".to_owned(), "in"),
            ("out", out_dtype, out_shape, "out"),
            ("nonfinite_flag", "uint32", "[1]".to_owned(), "inout"),
        ];
        if reference {
            expected_pointers.insert(5, ("q", "bfloat16", format!("[local_experts,{HIDDEN}]"), "in"));
        }
        let pointers = entry["pointers"]
            .as_array()
            .with_context(|| format!("{name}: missing pointers manifest"))?;
        ensure!(
            pointers.len() == expected_pointers.len()
                && pointers.iter().zip(&expected_pointers).all(|(p, (pname, dtype, shape, role))| {
                    p["name"] == *pname
                        && p["dtype"] == *dtype
                        && p["shape"] == shape.as_str()
                        && p["role"] == *role
                }),
            "{name}: checked rotated partial pointer dtypes, shapes, or roles differ from native ABI"
        );
        let expected_scalars = ["region_rows", "rows", "local_experts", "experts"];
        let scalars = entry["scalars"]
            .as_array()
            .with_context(|| format!("{name}: missing scalars manifest"))?;
        ensure!(
            scalars.len() == expected_scalars.len()
                && scalars.iter().zip(&expected_scalars).all(|(s, sname)| {
                    s["name"] == *sname && s["type"] == "int32"
                }),
            "{name}: checked rotated partial scalar names or types differ from native ABI"
        );
        Ok(max_region_rows)
    }

    fn validate_launch(&self, b: &Exl3RotPartialBatch) -> Result<()> {
        ensure!(
            (1..=MAX_ROWS).contains(&b.rows)
                && b.region_rows <= b.rows
                && b.region_rows <= self.max_region_rows
                && b.local_experts <= EXPERTS
                && (b.region_rows == 0 || b.local_experts > 0),
            "ergo_exl3_rot_partial: rows={} region_rows={} max_region_rows={} local_experts={} invalid",
            b.rows, b.region_rows, self.max_region_rows, b.local_experts
        );
        ensure!(b.q.is_some() == self.reference, "grouped reply direction binding mismatch");
        let ops = [
            OperandCheck::read(b.fc2, b.rows * TOPK * HIDDEN * 2, 16),
            OperandCheck::read(b.svh, b.local_experts * HIDDEN * 2, 16),
            OperandCheck::read(b.ids, b.rows * TOPK * 4, 4),
            OperandCheck::read(b.expert_map, EXPERTS * 4, 4),
            OperandCheck::read(b.row_map, b.region_rows * 4, 4),
            OperandCheck::write(b.out, b.region_rows * TOPK * self.format.row_bytes(), 16).allow_mapped_output(),
            OperandCheck::inout(b.nonfinite_flag, 4, 4),
        ];
        if let Some(q) = b.q {
            let q = OperandCheck::read(q, b.local_experts * HIDDEN * 2, 16);
            validate_program_operands(&self.program, "ergo_exl3_rot_partial_ref",
                &[ops[0], ops[1], ops[2], ops[3], ops[4], q, ops[5], ops[6]])
        } else {
            validate_program_operands(&self.program, "ergo_exl3_rot_partial", &ops)
        }
    }

    /// # Safety
    /// - Every buffer in `b` and `stream` must belong to the CUDA device where
    ///   `self` was loaded (and active at launch), and remain live and unmodified
    ///   until `stream` completes.
    /// - Caller must zero `b.nonfinite_flag` on `stream` before the first region
    ///   launch of a unit and read it back via stream-ordered D2H before publishing.
    /// - `row_map[0..b.region_rows]` (`u32`) entries must address valid rows `< b.rows`.
    /// - `ids[0..b.rows, 0..TOPK]` (`i32`) and `expert_map[0..EXPERTS]` (`i32`)
    ///   must remain in range or carry out-of-range sentinels when unmapped.
    pub unsafe fn launch(&self, b: &Exl3RotPartialBatch, stream: *mut c_void) -> Result<()> {
        self.validate_launch(b)?;
        let mut ptrs = [
            b.fc2.ptr, b.svh.ptr, b.ids.ptr, b.expert_map.ptr, b.row_map.ptr,
            b.out.ptr, b.nonfinite_flag.ptr, std::ptr::null_mut(),
        ];
        let count = if let Some(q) = b.q {
            ptrs[5..].rotate_right(1);
            ptrs[5] = q.ptr;
            8
        } else { 7 };
        let scalars = [
            Scalar::I32(b.region_rows as i32),
            Scalar::I32(b.rows as i32),
            Scalar::I32(b.local_experts as i32),
            Scalar::I32(EXPERTS as i32),
        ];
        // SAFETY: validated all operand extents, alignments, device id, and pairwise writer disjointness.
        unsafe { self.program.launch(&ptrs[..count], &scalars, stream) }
    }
}

/// The partial format of a manifest geometry's record name (`PartialFormat::record`).
fn parse_partial_format(record: &str) -> Result<PartialFormat> {
    match record {
        "bf16" => Ok(PartialFormat::Bf16),
        "nvfp4r" => Ok(PartialFormat::Nvfp4),
        "fp8" => Ok(PartialFormat::Fp8),
        "i8" => Ok(PartialFormat::I8),
        "i6" => Ok(PartialFormat::I6),
        other => anyhow::bail!("unsupported Ergo partial record {other}"),
    }
}

fn parse_mxfp4_input_format(label: &str) -> Result<Mxfp4InputFormat> {
    match label {
        "bf16" => Ok(Mxfp4InputFormat::Bf16),
        "fp8" => Ok(Mxfp4InputFormat::Fp8),
        other => anyhow::bail!("unsupported Ergo MXFP4 input format {other}"),
    }
}

fn parse_kv_layout(label: &str) -> Result<KvLayout> {
    match label {
        "bf16" => Ok(KvLayout::Bf16),
        "fp8" => Ok(KvLayout::Fp8),
        "i8" => Ok(KvLayout::I8),
        other => anyhow::bail!("unsupported Ergo KV layout {other}"),
    }
}

/// Private TP1 full-history seals use the shared GQA row-page ABI.
pub(crate) fn validate_bms_seal_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<()> {
    use cuteafd_core::{bms_seal_abi, bms_seal_names, bms_seal_scalar_kinds, GqaBmsKvLayout};

    let layout = match spec.geometry["kv_format"].as_str() {
        Some("i4m") => GqaBmsKvLayout::I4m,
        Some("i8:i4m") => GqaBmsKvLayout::I8I4m,
        _ => anyhow::bail!("{}: expected an unrotated Ergo BMS seal", spec.name),
    };
    let from_rows = match entry["op"].as_str() {
        Some("bms_seal") => false,
        Some("bms_seal_from") => true,
        _ => anyhow::bail!("{}: wrong Ergo BMS seal operation", spec.name),
    };
    let names = bms_seal_names("ergo", layout.program_suffix());
    let name = &names[usize::from(from_rows)];
    ensure!(entry["name"] == name.as_str() && entry.get("card_plans").is_none()
        && spec.geometry.get("live_rows").is_none() && spec.scratch.is_empty(),
        "{name}: expected a single exact Ergo BMS seal");
    check_program_abi(spec, name, bms_seal_abi(from_rows).0, &bms_seal_scalar_kinds(from_rows))?;
    crate::programs::validate_gqa_split_seal_entry(name, entry, 8, 128, layout, !from_rows)
}

/// Validate a parsed manifest entry for any `ergo_*` op at attach time.
pub(crate) fn validate_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<()> {
    let op = entry["op"]
        .as_str()
        .with_context(|| format!("{}: missing op", spec.name))?;
    let g = &spec.geometry;
    let cap = spec.capacity_rows as usize;
    match op {
        "ergo_mxfp4_partials" => {
            let slice = g["slice"]
                .as_u64()
                .with_context(|| format!("{}: missing slice", spec.name))? as usize;
            let input = g["input_format"]
                .as_str()
                .with_context(|| format!("{}: missing input_format", spec.name))?;
            let partial = g["partial_format"]
                .as_str()
                .with_context(|| format!("{}: missing partial_format", spec.name))?;
            let activations = g["activations"]
                .as_str()
                .with_context(|| format!("{}: missing activations", spec.name))?;
            let row_addresses = g
                .get("row_addresses")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            Mxfp4Partials::validate_manifest_with(
                spec,
                slice,
                parse_mxfp4_input_format(input)?,
                parse_partial_format(partial)?,
                activations.parse()?,
                cap,
                row_addresses,
            )
        }
        "ergo_tp_combine" | "ergo_tp_combine_ref" => {
            let fmt = g["format"]
                .as_str()
                .with_context(|| format!("{}: missing format", spec.name))?;
            TpCombine::validate_manifest(spec, parse_partial_format(fmt)?, op == "ergo_tp_combine_ref")
        }
        "reply_ref_gather" => ReplyRefGather::validate_manifest(spec, cap),
        "ergo_qkv_post" | "ergo_gqa" | "ergo_swa_commit" => {
            let heads = g["heads"]
                .as_u64()
                .with_context(|| format!("{}: missing heads", spec.name))? as usize;
            let kv = g["kv_cache"]
                .as_str()
                .with_context(|| format!("{}: missing kv_cache", spec.name))?;
            let kv = parse_kv_layout(kv)?;
            let kind = match g["kind"]
                .as_str()
                .with_context(|| format!("{}: missing kind", spec.name))?
            {
                "swa" => AttentionKind::Swa,
                "full" => AttentionKind::Full,
                other => anyhow::bail!("{}: unsupported attention kind {other}", spec.name),
            };
            match op {
                "ergo_qkv_post" => QkvPost::validate_manifest(spec, heads, kind, kv),
                "ergo_gqa" => match kind {
                    AttentionKind::Full => AttentionFull::validate_manifest(spec, heads, kv),
                    AttentionKind::Swa => AttentionSwa::validate_manifest(spec, heads, kv),
                },
                "ergo_swa_commit" => {
                    ensure!(
                        kind == AttentionKind::Swa,
                        "{}: swa_commit must use swa kind",
                        spec.name
                    );
                    SwaCommit::validate_manifest(spec, heads, kv)
                }
                _ => unreachable!(),
            }
        }
        "ergo_norm" => {
            let kind = match spec.name.as_str() {
                "ergo_attention_norm_pre" => NormKind::Pre,
                "ergo_attention_norm_post" => NormKind::Post,
                other => anyhow::bail!("unexpected ergo_norm export name {other}"),
            };
            Norm::validate_manifest(spec, kind)
        }
        "ergo_residual_gate" => ResidualGate::validate_manifest(spec),
        "expert_input_quant" => {
            let name = "ergo_attention_expert_input_quant";
            check_program_abi(spec, name,
                &["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"], b"ii")?;
            ensure!(g["hidden"].as_u64() == Some(HIDDEN as u64)
                && g["row_bytes"].as_u64() == Some((HIDDEN + HIDDEN / 32) as u64)
                && g["expected_m"].as_u64() == Some(80)
                && g["exact_row_cap"].as_u64() == Some(i32::MAX as u64)
                && spec.capacity_rows == MAX_ROWS as u32 && spec.scratch.is_empty(),
                "{name}: incompatible H8192 K32 wire geometry");
            ensure_f64_approx(g["amax_floor"].as_f64(), 1e-4, "amax_floor", name)?;
            let pointers = entry["pointers"].as_array().context("wire quantizer pointers")?;
            ensure!(pointers.iter().map(|p| p["dtype"].as_str()).eq(
                [Some("bfloat16"), Some("uint32"), Some("uint8"), Some("uint8")]),
                "{name}: wire quantizer pointer types");
            let scalars = entry["scalars"].as_array().context("wire quantizer scalars")?;
            ensure!(scalars.iter().map(|p| p["name"].as_str()).eq([Some("m"), Some("grid_x")]),
                "{name}: wire quantizer scalar roles");
            Ok(())
        }
        "rope_tables" => {
            let name = "ergo_attention_rope_s128_plain";
            check_program_abi(spec, name, &["cos", "sin"], b"ifffff")?;
            ensure!(g["rotary_span"].as_u64() == Some(HEAD_DIM as u64)
                && g["llama3"].as_bool() == Some(false)
                && spec.capacity_rows == MAX_ROWS as u32 && spec.scratch.is_empty(),
                "{name}: incompatible plain RoPE table geometry");
            let pointers = entry["pointers"].as_array().context("RoPE pointers")?;
            ensure!(pointers.iter().all(|p| p["dtype"] == "bfloat16"),
                "{name}: RoPE tables must be BF16");
            let scalars = entry["scalars"].as_array().context("RoPE scalars")?;
            ensure!(scalars.iter().map(|p| p["name"].as_str()).eq([
                Some("positions"), Some("theta"), Some("factor"), Some("original_max"),
                Some("low_factor"), Some("high_factor")]), "{name}: RoPE scalar roles");
            Ok(())
        }
        "ergo_exl3_grouped" => {
            let width = g["width"]
                .as_u64()
                .with_context(|| format!("{}: missing width", spec.name))? as usize;
            Exl3Grouped::validate_manifest(spec, width, cap)
        }
        "ergo_exl3_rank" => {
            let width = g["width"]
                .as_u64()
                .with_context(|| format!("{}: missing width", spec.name))? as usize;
            Exl3Rank::validate_manifest(spec, width, cap)
        }
        "ergo_exl3_gather" => Exl3Route::validate_manifest(spec, Exl3RouteKind::Gather, cap),
        "ergo_exl3_scatter" => Exl3Route::validate_manifest(spec, Exl3RouteKind::Scatter, cap),
        "ergo_exl3_partial" | "ergo_exl3_partial_ref" => {
            let fmt = g["format"]
                .as_str()
                .with_context(|| format!("{}: missing format", spec.name))?;
            Exl3Partial::validate_manifest(spec, parse_partial_format(fmt)?, op == "ergo_exl3_partial_ref", cap)
        }
        "ergo_exl3_down" | "ergo_exl3_down_grouped" => {
            let width = g["width"]
                .as_u64()
                .with_context(|| format!("{}: missing width", spec.name))? as usize;
            let mode = if op == "ergo_exl3_down_grouped" {
                ErgoSparkExl3Mode::Grouped
            } else {
                ErgoSparkExl3Mode::Rank
            };
            Exl3Down::validate_manifest(spec, width, cap, mode)
        }
        "ergo_exl3_rot_partial" | "ergo_exl3_rot_partial_ref" => {
            Exl3RotPartial::validate_entry(spec, entry)?;
            Ok(())
        }
        other => anyhow::bail!("{}: unsupported Ergo op {other}", spec.name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_activations_default_to_a8_with_a4_opt_in() {
        assert_eq!(ExpertActivations::default(), ExpertActivations::A8);
        assert_eq!("a4".parse::<ExpertActivations>().unwrap(), ExpertActivations::A4);
        assert_eq!("a8".parse::<ExpertActivations>().unwrap(), ExpertActivations::A8);
        assert!("a16".parse::<ExpertActivations>().is_err());
    }

    /// The zero-waste twin of `base` as the exporter writes it: the exact ABI
    /// plus a trailing `live_rows_ptr`, the same scalars, capacity and scratch,
    /// and the geometry plus `live_rows: true`.
    fn live_spec(base: &ProgramSpec) -> ProgramSpec {
        let mut live = base.clone();
        live.name = crate::live_program_name(&base.name);
        live.pointers.push(crate::LIVE_ROWS_POINTER.into());
        live.geometry["live_rows"] = serde_json::json!(true);
        live
    }

    #[test]
    fn every_ergo_section_program_validates_its_exported_live_twin_and_rejects_drift() {
        let spec = |name: String, pointers: &[&str], scalars: &[u8], geometry: serde_json::Value| ProgramSpec {
            name, pointers: pointers.iter().map(|p| p.to_string()).collect(), scalar_kinds: scalars.to_vec(),
            scratch: Default::default(), capacity_rows: 4096, geometry,
        };
        let geometry = serde_json::json!({"width": HIDDEN, "max_rows": 4096});
        let bases = [
            spec(Norm::program_name(NormKind::Pre), NORM_POINTERS, b"i", geometry.clone()),
            spec(Norm::program_name(NormKind::Post), NORM_POINTERS, b"i", geometry.clone()),
            spec("ergo_attention_residual_gate".into(), RESIDUAL_GATE_POINTERS, b"i", geometry.clone()),
            spec(QkvPost::program_name(64, AttentionKind::Full, KvLayout::Fp8), QKV_POST_POINTERS, b"i", geometry.clone()),
            spec(AttentionFull::program_name(64, KvLayout::Fp8), ATTENTION_FULL_POINTERS, b"ii", geometry.clone()),
            spec(AttentionSwa::program_name(32, KvLayout::Bf16), ATTENTION_SWA_POINTERS, b"i", geometry.clone()),
            spec(SwaCommit::program_name(32, KvLayout::Bf16), SWA_COMMIT_POINTERS, b"i", geometry.clone()),
            spec("ergo_tp_combine_bf16".into(), TP_COMBINE_POINTERS, b"iii", geometry.clone()),
            spec("ergo_mxfp4_bf16_w2048_partials_bf16".into(), MXFP4_PARTIALS_POINTERS, b"ii", geometry.clone()),
            spec(Exl3Grouped::program_name(4096), EXL3_GROUPED_POINTERS, b"ii", geometry.clone()),
        ];
        for base in &bases {
            let live = live_spec(base);
            assert!(live.name.ends_with("_live") && live.name.starts_with("ergo_"), "{}", live.name);
            crate::validate_live_twin(base, &live, &[]).unwrap_or_else(|e| panic!("{}: {e:#}", base.name));
            // A twin that moves the live word, changes a scalar, the capacity or
            // the geometry is not the twin: the loader refuses to bind it.
            let mut moved = live.clone();
            moved.pointers.rotate_right(1);
            assert!(crate::validate_live_twin(base, &moved, &[]).is_err(), "{}", base.name);
            let mut scalars = live.clone();
            scalars.scalar_kinds.push(b'i');
            assert!(crate::validate_live_twin(base, &scalars, &[]).is_err(), "{}", base.name);
            let mut capacity = live.clone();
            capacity.capacity_rows = 64;
            assert!(crate::validate_live_twin(base, &capacity, &[]).is_err(), "{}", base.name);
            let mut drift = live.clone();
            drift.geometry["width"] = serde_json::json!(4096);
            assert!(crate::validate_live_twin(base, &drift, &[]).is_err(), "{}", base.name);
            let mut unmarked = live.clone();
            unmarked.geometry["live_rows"] = serde_json::json!(false);
            assert!(crate::validate_live_twin(base, &unmarked, &[]).is_err(), "{}", base.name);
        }
    }

    #[test]
    fn every_ergo_live_entry_point_is_declared_defined_and_falls_back_on_null() {
        let headers = [
            include_str!("../../../../../native/shared/include/cuteafd_router.h"),
            include_str!("../../../../../native/shared/include/cuteafd_native.h"),
        ].concat();
        let sources = [
            include_str!("../../../../../native/shared/cuda/expert_router.cu"),
            include_str!("../../../../../native/shared/cuda/mlp.cu"),
            include_str!("../../../../../native/shared/cuda/residual.cu"),
            include_str!("../../../../../native/shared/cuda/fp8_load_quant.cu"),
            include_str!("../../../../../native/shared/cuda/route_reduce.cu"),
        ].concat();
        // The Ergo-native three are declared beside their exact-row entry points.
        for symbol in &ERGO_LIVE_DECODE_SYMBOLS[..3] {
            assert!(headers.contains(&format!("{symbol}(")), "{symbol} is not declared");
        }
        for symbol in ERGO_LIVE_DECODE_SYMBOLS {
            assert!(symbol.ends_with("_live") || symbol.ends_with("_live_async"), "{symbol}");
            let at = sources.find(&format!("{symbol}(")).unwrap_or_else(|| panic!("{symbol} is not defined"));
            let body = &sources[at..];
            let body = &body[..body.find("\n}").unwrap()];
            assert!(body.contains("if(!live_rows_ptr)") || body.contains("if (!live_rows_ptr)"),
                "{symbol} lacks the null exact-row fallback");
        }
        // The Ergo selector's live kernel masks padded rows before any read.
        let router = include_str!("../../../../../native/shared/cuda/expert_router.cu");
        let live = &router[router.find("select_ergo_live_kernel(float* scores").unwrap()..];
        let live = &live[..live.find("\n}").unwrap()];
        let guard = live.find("inactive_live_row(row,tid,topk,live_rows_ptr,ids,routing)").unwrap();
        assert!(guard < live.find("scores[row*experts+tid]").unwrap());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_library_without_the_ergo_live_entry_points_reports_each_of_them() -> anyhow::Result<()> {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        assert_eq!(library.ergo_missing_live_symbols(), ERGO_LIVE_DECODE_SYMBOLS);
        Ok(())
    }

    /// Fake-DSO trace of the off/auto launch path: loading an Ergo program and
    /// probing its exported twin loads no `*_live` module, a null live word
    /// launches the exact program with the exact operands, and a live word
    /// before [`Norm::bind_live`] fails closed without launching anything. Only
    /// a bound twin (a resolved `on`) dispatches the twin, and binding from
    /// another current device loads it on the exact program's device.
    #[cfg(target_os = "linux")]
    #[test]
    fn unbound_ergo_twins_load_nothing_and_launch_exact() -> anyhow::Result<()> {
        use serde_json::json;
        let exact = json!({
            "name": "ergo_attention_norm_pre", "op": "ergo_norm",
            "pointers": [{"name": "x"}, {"name": "weight"}, {"name": "out"}],
            "scalars": [{"name": "rows", "type": "int32"}],
            "scratch_bytes_at_capacity": {}, "capacity_rows": 4096,
            "geometry": {"width": HIDDEN, "epsilon": NORM_EPS},
        });
        let mut twin = exact.clone();
        twin["name"] = json!("ergo_attention_norm_pre_live");
        twin["pointers"].as_array_mut().unwrap().push(json!({"name": crate::LIVE_ROWS_POINTER}));
        twin["geometry"]["live_rows"] = json!(true);
        let entries = [exact.clone(), twin];
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 20)?;
        fixture.configure_memory(&library, 1, 1 << 20)?;
        library.cuda_set_device(0)?;
        fixture.register_programs(&library, &entries)?;
        let ready = 0x5eed_u32;
        fixture.register_reply(&library, 0, ready, b'e')?;
        fixture.register_reply(&library, 1, ready, b'l')?;
        let programs = library.programs()?.with_manifest_value(json!({"programs": entries}))?;
        fixture.record_program_loads(&library)?;
        let mut norm = Norm::load(&programs, NormKind::Pre)?;
        let loaded = || fixture.loaded_programs(&library, &entries).map(|set| set.into_iter().collect::<Vec<_>>());
        // The startup probe sees the exported twin and loads nothing.
        assert_eq!(norm.missing_live(), None);
        assert_eq!(loaded()?, ["ergo_attention_norm_pre"]);
        let rows = 4;
        let mut x = vec![0u128; rows * HIDDEN * 4 / 16];
        x[0] = u128::from(ready);
        let batch = NormBatch {
            rows,
            x: Buffer { ptr: x.as_mut_ptr().cast(), bytes: rows * HIDDEN * 4, device_id: 0, flags: 0 },
            weight: buf(0x200_0000, HIDDEN * 4),
            out: buf(0x300_0000, rows * HIDDEN * 2),
        };
        let mark = || fixture.events().map(|events| events.len());
        let since = |at: usize| fixture.events().map(|events| events[at..].replace(|c| !matches!(c, 'e' | 'l'), ""));
        let live_word = 3u32;
        let at = mark()?;
        // SAFETY: fake DSO; it reads the ready word of `x` synchronously and nothing else.
        unsafe {
            norm.launch(&batch, std::ptr::null_mut())?;
            norm.launch_live(&batch, std::ptr::null(), std::ptr::null_mut())?;
            let error = norm.launch_live(&batch, &live_word, std::ptr::null_mut()).unwrap_err();
            assert!(error.to_string().contains("refusing exact-row fallback"), "{error:#}");
        }
        assert_eq!(since(at)?, "ee", "off/auto launch only the exact program");
        assert_eq!(loaded()?, ["ergo_attention_norm_pre"]);
        // A resolved `on` binds the twin on the exact program's device, restoring the caller's.
        library.cuda_set_device(1)?;
        norm.bind_live()?;
        assert_eq!(library.cuda_get_device()?, 1);
        library.cuda_set_device(0)?;
        assert_eq!(loaded()?, ["ergo_attention_norm_pre", "ergo_attention_norm_pre_live"]);
        let at = mark()?;
        // SAFETY: as above; the live word outlives the synchronous fake launch.
        unsafe {
            norm.launch_live(&batch, std::ptr::null(), std::ptr::null_mut())?;
            norm.launch_live(&batch, &live_word, std::ptr::null_mut())?;
        }
        assert_eq!(since(at)?, "el");
        // A package without the twin: the probe reports it and binding fails closed.
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.register_programs(&library, std::slice::from_ref(&exact))?;
        let programs = library.programs()?.with_manifest_value(json!({"programs": [exact]}))?;
        let mut norm = Norm::load(&programs, NormKind::Pre)?;
        assert_eq!(norm.missing_live().as_deref(), Some("ergo_attention_norm_pre_live"));
        assert!(norm.bind_live().unwrap_err().to_string().contains("does not export"));
        Ok(())
    }

    fn buf(ptr: usize, bytes: usize) -> Buffer {
        Buffer { ptr: ptr as *mut c_void, bytes, device_id: 0, flags: 0 }
    }

    fn kv_geometry_json(heads: usize, kind: AttentionKind, kv: KvLayout) -> serde_json::Value {
        let (kv_heads, record_bytes) = attention_record_bytes(heads, kv).unwrap();
        let mut obj = serde_json::json!({
            "heads": heads,
            "kv_heads": kv_heads,
            "head_dim": HEAD_DIM,
            "kind": kind.label(),
            "window": kind.window(),
            "kv_cache": kv.label(),
            "record_bytes": record_bytes,
            "rows_per_cta": 1,
            "page_rows": PAGE_ROWS,
            "ring_rows": SWA_RING_ROWS,
        });
        match kv {
            KvLayout::Fp8 => { obj["kv_group"] = serde_json::json!(0); }
            KvLayout::I8 => {
                obj["kv_group"] = serde_json::json!(64);
                obj["kv_layout_version"] = serde_json::json!(1);
                obj["k_format"] = serde_json::json!("i8");
                obj["v_format"] = serde_json::json!("i8");
            }
            _ => {}
        }
        obj
    }

    #[test]
    fn kv_record_bytes_match_ergo_tp1_and_tp2_contracts() {
        assert_eq!(attention_record_bytes(64, KvLayout::Bf16).unwrap(), (8, 4096));
        assert_eq!(attention_record_bytes(32, KvLayout::Bf16).unwrap(), (4, 2048));
        assert_eq!(attention_record_bytes(64, KvLayout::Fp8).unwrap(), (8, 2112));
        assert_eq!(attention_record_bytes(32, KvLayout::Fp8).unwrap(), (4, 1056));
        assert_eq!(attention_record_bytes(64, KvLayout::I8).unwrap(), (8, 2144));
        assert_eq!(attention_record_bytes(32, KvLayout::I8).unwrap(), (4, 1072));
        assert!(attention_record_bytes(48, KvLayout::Bf16).is_err());
        assert!(attention_record_bytes(64, KvLayout::I4).is_err());
        assert!(attention_record_bytes(64, KvLayout::I8I4).is_err());
    }

    #[test]
    fn mxfp4_partials_scratch_and_manifest_validate_meta_head_4_and_unpadded_down_scale() {
        // Check META_HEAD=4 scratch sizing at TP6 widths 672 and 704 across capacities.
        for width in [672usize, 704, 1024] {
            for rows in [1usize, 64, 2048, 4096] {
                let pairs = rows * TOPK;
                let tiles = pairs.min(EXPERTS) + (pairs - pairs.min(EXPERTS)) / 16;
                let align16 = |n: usize| n.div_ceil(16) * 16;
                let expected = align16((4 + 3 * EXPERTS + tiles) * 4)
                    + align16(pairs * 4) * 2
                    + align16(rows * 4096)
                    + align16(rows * 256)
                    + align16(pairs * (width / 2))
                    + align16(pairs * (width / 32));
                assert_eq!(mxfp4_partials_scratch_bytes(width, rows, ExpertActivations::A4).unwrap(), expected);
                // A8 keeps E4M3 bytes: the input and intermediate planes double.
                let a8 = expected - align16(rows * 4096) - align16(pairs * (width / 2))
                    + align16(rows * 8192) + align16(pairs * width);
                assert_eq!(mxfp4_partials_scratch_bytes(width, rows, ExpertActivations::A8).unwrap(), a8);
            }
        }
        let width = 672usize;
        let cap = 2048usize;
        let scratch = mxfp4_partials_scratch_bytes(width, cap, ExpertActivations::A4).unwrap();
        let spec = ProgramSpec {
            name: format!("ergo_mxfp4_fp8_w{width}_partials_fp8"),
            pointers: MXFP4_PARTIALS_POINTERS.iter().map(|s| s.to_string()).collect(),
            scalar_kinds: b"ii".to_vec(),
            scratch: [("scratch".into(), scratch as u64)].into(),
            capacity_rows: cap as u32,
            geometry: serde_json::json!({
                "hidden": HIDDEN,
                "intermediate": INTERMEDIATE,
                "slice": width,
                "experts": EXPERTS,
                "top_k": TOPK,
                "max_rows": cap,
                "weights": "mxfp4",
                "activations": "a4",
                "activation": "relu2",
                "input_format": "fp8",
                "partial_format": "fp8",
                "row_bytes": 8448,
            }),
        };
        Mxfp4Partials::validate_manifest(&spec, width, Mxfp4InputFormat::Fp8, PartialFormat::Fp8, ExpertActivations::A4, cap).unwrap();
        assert!(Mxfp4Partials::validate_manifest(&spec, 704, Mxfp4InputFormat::Fp8, PartialFormat::Fp8, ExpertActivations::A4, cap).is_err());
        // The tiled epilogue cannot write the row-scaled NVFP4 record.
        let refused = Mxfp4Partials::validate_manifest(&spec, width, Mxfp4InputFormat::Fp8, PartialFormat::Nvfp4, ExpertActivations::A4, cap);
        assert!(refused.unwrap_err().to_string().contains("no nvfp4 partial reply"));
        // The i8 record is writable: its program validates like any other format.
        let mut i8 = spec.clone();
        i8.name = ExpertActivations::A4.program_name(Mxfp4InputFormat::Fp8, width, PartialFormat::I8);
        assert_eq!(i8.name, "ergo_mxfp4_fp8_w672_partials_i8");
        i8.geometry["partial_format"] = "i8".into();
        i8.geometry["row_bytes"] = 8576.into();
        Mxfp4Partials::validate_manifest(&i8, width, Mxfp4InputFormat::Fp8, PartialFormat::I8, ExpertActivations::A4, cap).unwrap();
        assert!(Mxfp4Partials::validate_manifest(&i8, width, Mxfp4InputFormat::Fp8, PartialFormat::Fp8, ExpertActivations::A4, cap).is_err());
        assert_eq!((PartialFormat::I8.row_bytes(), PartialFormat::I8.record()), (8576, "i8"));
        assert_eq!((PartialFormat::Nvfp4.row_bytes(), PartialFormat::Nvfp4.record()), (4624, "nvfp4r"));
        // The A4 program never satisfies an A8 selection (name, geometry and scratch all differ).
        assert!(Mxfp4Partials::validate_manifest(&spec, width, Mxfp4InputFormat::Fp8, PartialFormat::Fp8, ExpertActivations::A8, cap).is_err());
        let a8_scratch = mxfp4_partials_scratch_bytes(width, cap, ExpertActivations::A8).unwrap();
        let mut a8 = spec.clone();
        a8.name = ExpertActivations::A8.program_name(Mxfp4InputFormat::Fp8, width, PartialFormat::Fp8);
        assert_eq!(a8.name, "ergo_mxfp4_a8_fp8_w672_partials_fp8");
        a8.scratch = [("scratch".into(), a8_scratch as u64)].into();
        a8.geometry["activations"] = "a8".into();
        Mxfp4Partials::validate_manifest(&a8, width, Mxfp4InputFormat::Fp8, PartialFormat::Fp8, ExpertActivations::A8, cap).unwrap();
        assert!(Mxfp4Partials::validate_manifest(&a8, width, Mxfp4InputFormat::Fp8, PartialFormat::Fp8, ExpertActivations::A4, cap).is_err());
        let refused = Mxfp4Partials::validate_manifest(&a8, width, Mxfp4InputFormat::Fp8, PartialFormat::Nvfp4, ExpertActivations::A8, cap);
        assert!(refused.unwrap_err().to_string().contains("no nvfp4 partial reply"));

        // down_scale has width/32 = 21 columns (odd), so its row stride is 1-byte aligned.
        let mut cursor = 1usize << 20;
        let mut next = |bytes: usize, align: usize| {
            cursor = cursor.div_ceil(align.max(1)) * align.max(1);
            let b = buf(cursor, bytes);
            cursor += bytes + 64;
            b
        };
        let x = next(16 * 8448, 16);
        let ids = next(16 * 8 * 4, 4);
        let up = next(EXPERTS * width * 4096, 16);
        let up_scale = next(EXPERTS * width * 256, 16);
        let down = next(EXPERTS * HIDDEN * (width / 2), 16);
        let _unalign = next(1, 1); // advances cursor by an odd offset so down_scale is 1-byte aligned
        let down_scale = next(EXPERTS * HIDDEN * (width / 32), 1);
        let row_map = next(16 * 4, 4);
        let out = next(16 * 8 * 4608, 16);
        let scratch = next(mxfp4_partials_scratch_bytes(width, 16, ExpertActivations::A4).unwrap(), 16);
        let batch = Mxfp4PartialsBatch {
            region_rows: 16,
            rows: 16,
            x,
            ids,
            up,
            up_scale,
            down,
            down_scale,
            row_map,
            out,
            scratch,
        };
        let down_scale_exact = batch.down_scale;
        let ops = [
            OperandCheck::read(batch.x, 16 * 8448, 16),
            OperandCheck::read(batch.ids, 16 * 8 * 4, 4),
            OperandCheck::read(batch.up, EXPERTS * width * 4096, 16),
            OperandCheck::read(batch.up_scale, EXPERTS * width * 256, 16),
            OperandCheck::read(batch.down, EXPERTS * HIDDEN * (width / 2), 16),
            OperandCheck::read(down_scale_exact, EXPERTS * HIDDEN * (width / 32), 1),
            OperandCheck::read(batch.row_map, 16 * 4, 4),
            OperandCheck::write(batch.out, 16 * 8 * 4608, 16),
            OperandCheck::write(batch.scratch, mxfp4_partials_scratch_bytes(width, 16, ExpertActivations::A4).unwrap(), 16),
        ];
        validate_operands("ergo_mxfp4_test", &ops).unwrap();
        // Missing even 1 byte on unpadded down_scale fails cleanly.
        let mut short_ops = ops;
        short_ops[5].buf.bytes -= 1;
        assert!(validate_operands("ergo_mxfp4_test", &short_ops).is_err());

        // Capacity-8192 row-addressed A8 segments contract (#709): validates 8192 rows,
        // requires geometry.row_addresses == true, and refuses contiguous/over-cap drift.
        let seg_cap = SEGMENT_MAX_ROWS;
        let seg_scratch = mxfp4_partials_scratch_bytes(704, seg_cap, ExpertActivations::A8).unwrap();
        let seg_spec = ProgramSpec {
            name: ExpertActivations::A8.segments_program_name(Mxfp4InputFormat::Fp8, 704, PartialFormat::I8),
            pointers: MXFP4_PARTIALS_POINTERS.iter().map(|s| s.to_string()).collect(),
            scalar_kinds: b"ii".to_vec(),
            scratch: [("scratch".into(), seg_scratch as u64)].into(),
            capacity_rows: seg_cap as u32,
            geometry: serde_json::json!({
                "hidden": HIDDEN,
                "intermediate": INTERMEDIATE,
                "slice": 704,
                "experts": EXPERTS,
                "top_k": TOPK,
                "max_rows": seg_cap,
                "weights": "mxfp4",
                "activations": "a8",
                "activation": "relu2",
                "input_format": "fp8",
                "partial_format": "i8",
                "row_bytes": 8576,
                "row_addresses": true,
            }),
        };
        assert_eq!(seg_spec.name, "ergo_mxfp4_a8_fp8_w704_partials_i8_segments");
        Mxfp4Partials::validate_manifest_with(
            &seg_spec, 704, Mxfp4InputFormat::Fp8, PartialFormat::I8, ExpertActivations::A8, seg_cap, true,
        ).unwrap();
        // Contiguous validator rejects the segments spec and rejects capacities above 4096.
        assert!(Mxfp4Partials::validate_manifest(
            &seg_spec, 704, Mxfp4InputFormat::Fp8, PartialFormat::I8, ExpertActivations::A8, seg_cap,
        ).is_err());
        let mut missing_flag = seg_spec.clone();
        missing_flag.geometry.as_object_mut().unwrap().remove("row_addresses");
        assert!(Mxfp4Partials::validate_manifest_with(
            &missing_flag, 704, Mxfp4InputFormat::Fp8, PartialFormat::I8, ExpertActivations::A8, seg_cap, true,
        ).is_err());
        assert!(mxfp4_partials_scratch_bytes(704, SEGMENT_MAX_ROWS + 1, ExpertActivations::A8).is_err());
    }

    #[test]
    fn residual_gate_allows_exact_residual_alias_and_refuses_partial_or_branch_alias() {
        let spec = ProgramSpec {
            name: "ergo_attention_residual_gate".into(),
            pointers: RESIDUAL_GATE_POINTERS.iter().map(|s| s.to_string()).collect(),
            scalar_kinds: b"i".to_vec(),
            scratch: Default::default(),
            capacity_rows: 0,
            geometry: serde_json::json!({ "width": HIDDEN }),
        };
        ResidualGate::validate_manifest(&spec).unwrap();
        let rows = 8usize;
        let row_bytes = rows * HIDDEN * 4;
        let branch = buf(0x10_0000, row_bytes);
        let residual = buf(0x20_0000, row_bytes);
        let b = buf(0x30_0000, HIDDEN * 4);
        let r = buf(0x31_0000, HIDDEN * 4);
        let out_disjoint = buf(0x40_0000, row_bytes);

        let build = |out: Buffer| [
            OperandCheck::read(branch, row_bytes, 16),
            OperandCheck::read(residual, row_bytes, 16),
            OperandCheck::read(b, HIDDEN * 4, 16),
            OperandCheck::read(r, HIDDEN * 4, 16),
            OperandCheck::write_or_exact_alias(out, row_bytes, 16, 1),
        ];
        // Disjoint out succeeds.
        validate_operands("ergo_residual_gate", &build(out_disjoint)).unwrap();
        // Exact residual alias succeeds.
        validate_operands("ergo_residual_gate", &build(residual)).unwrap();
        // Partial overlap with residual fails.
        validate_operands("ergo_residual_gate", &build(buf(residual.ptr as usize + 16, row_bytes))).unwrap_err();
        // Identical pointer with mismatched extent fails.
        validate_operands("ergo_residual_gate", &build(buf(residual.ptr as usize, row_bytes + 64))).unwrap_err();
        // Aliasing branch/b/r fails.
        validate_operands("ergo_residual_gate", &build(branch)).unwrap_err();
    }

    #[test]
    fn grouped_exl3_workspace_is_compact_and_aligned_for_live_rows() -> Result<()> {
        for width in [2048,4096] {
            for rows in [1,16,17,80,2752,4096] {
                let extents=exl3_grouped_scratch_extents(width,rows)?;
                let (offsets,bytes)=exl3_grouped_workspace(width,rows)?;
                assert_eq!(extents[1],rows*TOPK*4);
                assert_eq!(extents[3],rows*TOPK*HIDDEN*2);
                assert_eq!(extents[6],rows*TOPK*width*2);
                let mut end=0;
                for (offset,extent) in offsets.into_iter().zip(extents) {
                    assert_eq!(offset%256,0);
                    assert!(offset>=end && offset-end<256);
                    end=offset+extent;
                }
                assert!(bytes>=end && bytes-end<256);
            }
        }
        assert!(exl3_grouped_scratch_extents(768,1).is_err());
        assert!(exl3_grouped_scratch_extents(2048,4097).is_err());
        Ok(())
    }

    #[test]
    fn attention_manifests_and_exl3_rank_validate_all_contracts() {
        for heads in [32usize, 64] {
            for kv in [KvLayout::Bf16, KvLayout::Fp8, KvLayout::I8] {
                for kind in [AttentionKind::Swa, AttentionKind::Full] {
                    let qkv_spec = ProgramSpec {
                        name: QkvPost::program_name(heads, kind, kv),
                        pointers: QKV_POST_POINTERS.iter().map(|s| s.to_string()).collect(),
                        scalar_kinds: b"i".to_vec(),
                        scratch: Default::default(),
                        capacity_rows: 0,
                        geometry: kv_geometry_json(heads, kind, kv),
                    };
                    QkvPost::validate_manifest(&qkv_spec, heads, kind, kv).unwrap();
                }
                let full_spec = ProgramSpec {
                    name: AttentionFull::program_name(heads, kv),
                    pointers: ATTENTION_FULL_POINTERS.iter().map(|s| s.to_string()).collect(),
                    scalar_kinds: b"ii".to_vec(),
                    scratch: Default::default(),
                    capacity_rows: 0,
                    geometry: kv_geometry_json(heads, AttentionKind::Full, kv),
                };
                AttentionFull::validate_manifest(&full_spec, heads, kv).unwrap();
                let swa_spec = ProgramSpec {
                    name: AttentionSwa::program_name(heads, kv),
                    pointers: ATTENTION_SWA_POINTERS.iter().map(|s| s.to_string()).collect(),
                    scalar_kinds: b"i".to_vec(),
                    scratch: Default::default(),
                    capacity_rows: 0,
                    geometry: kv_geometry_json(heads, AttentionKind::Swa, kv),
                };
                AttentionSwa::validate_manifest(&swa_spec, heads, kv).unwrap();
                let commit_spec = ProgramSpec {
                    name: SwaCommit::program_name(heads, kv),
                    pointers: SWA_COMMIT_POINTERS.iter().map(|s| s.to_string()).collect(),
                    scalar_kinds: b"i".to_vec(),
                    scratch: Default::default(),
                    capacity_rows: 0,
                    geometry: kv_geometry_json(heads, AttentionKind::Swa, kv),
                };
                SwaCommit::validate_manifest(&commit_spec, heads, kv).unwrap();
            }
        }

        for fmt in PartialFormat::ALL {
            let tp_spec = ProgramSpec {
                name: format!("ergo_tp_combine_{}", fmt.label()),
                pointers: TP_COMBINE_POINTERS.iter().map(|s| s.to_string()).collect(),
                scalar_kinds: b"iii".to_vec(),
                scratch: Default::default(),
                capacity_rows: 0,
                geometry: serde_json::json!({
                    "width": HIDDEN,
                    "topk": TOPK,
                    "format": fmt.record(),
                    "eps": NORM_EPS,
                }),
            };
            TpCombine::validate_manifest(&tp_spec, fmt, false).unwrap();

            let exl3_partial_spec = ProgramSpec {
                name: Exl3Partial::program_name(fmt, false).unwrap(),
                pointers: EXL3_PARTIAL_POINTERS.iter().map(|s| s.to_string()).collect(),
                scalar_kinds: b"iiii".to_vec(),
                scratch: Default::default(),
                capacity_rows: EXL3_DEFAULT_MAX_ROWS as u32,
                geometry: serde_json::json!({
                    "width": HIDDEN,
                    "topk": TOPK,
                    "format": fmt.record(),
                    "rotated": false,
                    "row_bytes": fmt.row_bytes(),
                }),
            };
            Exl3Partial::validate_manifest(&exl3_partial_spec, fmt, false, EXL3_DEFAULT_MAX_ROWS).unwrap();
        }

        for norm in [NormKind::Pre, NormKind::Post] {
            let norm_spec = ProgramSpec {
                name: Norm::program_name(norm),
                pointers: NORM_POINTERS.iter().map(|s| s.to_string()).collect(),
                scalar_kinds: b"i".to_vec(),
                scratch: Default::default(),
                capacity_rows: 0,
                geometry: serde_json::json!({ "width": HIDDEN, "epsilon": NORM_EPS }),
            };
            Norm::validate_manifest(&norm_spec, norm).unwrap();
        }

        for &width in &EXL3_WIDTHS {
            let cap = EXL3_DEFAULT_MAX_ROWS;
            let extents = exl3_rank_scratch_extents(width, cap).unwrap();
            let scratch_keys = [
                "up_rotated", "down_rotated", "rotation_table", "up_scales",
                "down_scales", "partial", "up_accum", "activation", "down_accum",
            ];
            let rank_spec = ProgramSpec {
                name: Exl3Rank::program_name(width),
                pointers: EXL3_RANK_POINTERS.iter().map(|s| s.to_string()).collect(),
                scalar_kinds: b"ii".to_vec(),
                scratch: scratch_keys.into_iter().zip(extents).map(|(k, v)| (k.into(), v as u64)).collect(),
                capacity_rows: cap as u32,
                geometry: serde_json::json!({
                    "hidden": HIDDEN,
                    "intermediate": INTERMEDIATE,
                    "width": width,
                    "units": width / EXL3_UNIT,
                    "experts": EXPERTS,
                    "topk": TOPK,
                    "max_rows": cap,
                    "codebook": "mul1",
                    "multiplier": EXL3_MUL1_MULTIPLIER,
                    "bits": EXL3_BITS,
                    "activation": "relu2",
                    "projections": ["up", "down"],
                    "packed_unit_bytes": (HIDDEN * EXL3_UNIT * EXL3_BITS) / 8,
                    "payload_bytes": (HIDDEN * width * EXL3_BITS) / 8,
                    "arithmetic_route": "native_legacy_m16",
                    "output_dtype": "f32",
                }),
            };
            Exl3Rank::validate_manifest(&rank_spec, width, cap).unwrap();
        }

        for kind in [Exl3RouteKind::Gather, Exl3RouteKind::Scatter] {
            let route_spec = ProgramSpec {
                name: kind.program_name().into(),
                pointers: EXL3_ROUTE_POINTERS.iter().map(|s| s.to_string()).collect(),
                scalar_kinds: b"iii".to_vec(),
                scratch: Default::default(),
                capacity_rows: EXL3_DEFAULT_MAX_ROWS as u32,
                geometry: serde_json::json!({
                    "hidden": HIDDEN,
                    "topk": TOPK,
                    "max_rows": EXL3_DEFAULT_MAX_ROWS,
                    "ingress": kind == Exl3RouteKind::Gather,
                }),
            };
            Exl3Route::validate_manifest(&route_spec, kind, EXL3_DEFAULT_MAX_ROWS).unwrap();
        }
    }

    #[test]
    fn operand_validator_rejects_cross_device_flags_null_and_misalignment() {
        let a = buf(0x10_0000, 4096);
        let b = buf(0x20_0000, 4096);
        assert!(validate_operands("ok", &[OperandCheck::read(a, 4096, 16), OperandCheck::write(b, 4096, 16)]).is_ok());

        // Cross-device rejected
        let mut wrong_dev = b;
        wrong_dev.device_id = 1;
        assert!(validate_operands("dev", &[OperandCheck::read(a, 4096, 16), OperandCheck::write(wrong_dev, 4096, 16)]).is_err());

        // Negative device (host) rejected
        let mut host = a;
        host.device_id = -1;
        assert!(validate_operands("host", &[OperandCheck::read(host, 4096, 16)]).is_err());

        // Nonzero buffer flags rejected
        let mut flagged = a;
        flagged.flags = 1;
        assert!(validate_operands("flags", &[OperandCheck::read(flagged, 4096, 16)]).is_err());
        // Carveout-backed Spark weight arenas (spark-attic) are device storage,
        // but never relax another flag.
        let carveout = Buffer { flags: crate::DEVICE_BUFFER_FLAG_CARVEOUT, ..a };
        assert!(validate_operands("carveout", &[OperandCheck::read(carveout, 4096, 16), OperandCheck::write(b, 4096, 16)]).is_ok());
        let carveout_fallback = Buffer { flags: crate::DEVICE_BUFFER_FLAG_CARVEOUT | 1, ..a };
        assert!(validate_operands("carveout+fallback", &[OperandCheck::read(carveout_fallback, 4096, 16)]).is_err());
        // Mapping is a role-specific address-space contract, never a blanket
        // exemption to the normal device flags or alias checks.
        let mapped = Buffer { flags: crate::CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST, ..a };
        assert!(validate_operands("mapped read", &[OperandCheck::read(mapped,4096,16).allow_mapped_host()]).is_ok());
        assert!(validate_operands("mapped output", &[OperandCheck::write(mapped,4096,16).allow_mapped_output()]).is_ok());
        assert!(validate_operands("wrong mapped role", &[OperandCheck::write(mapped,4096,16).allow_mapped_host()]).is_err());
        assert!(validate_operands("wrong mapped role", &[OperandCheck::read(mapped,4096,16).allow_mapped_output()]).is_err());
        assert!(validate_operands("mapped alias", &[OperandCheck::read(mapped,4096,16).allow_mapped_host(),
            OperandCheck::write(a,4096,16)]).is_err());


        // Null rejected
        assert!(validate_operands("null", &[OperandCheck::read(buf(0, 4096), 4096, 16)]).is_err());

        // Misalignment rejected (16 vs 8 vs 4)
        assert!(validate_operands("align16", &[OperandCheck::read(buf(0x10_0008, 4096), 4096, 16)]).is_err());
        assert!(validate_operands("align8", &[OperandCheck::read(buf(0x10_0004, 4096), 4096, 8)]).is_err());
        assert!(validate_operands("align4", &[OperandCheck::read(buf(0x10_0002, 4096), 4096, 4)]).is_err());

        // Address overflow rejected
        assert!(validate_operands("ovf", &[OperandCheck::read(buf(usize::MAX - 15, 64), 64, 16)]).is_err());
    }

    fn spec_from_entry(entry: &serde_json::Value) -> ProgramSpec {
        let pointers = entry["pointers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["name"].as_str().unwrap().to_string())
            .collect();
        let scalar_kinds = entry["scalars"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| match s["type"].as_str().unwrap() {
                "int32" => b'i',
                "int64" => b'l',
                "float32" => b'f',
                other => panic!("unexpected scalar type {other}"),
            })
            .collect();
        let scratch = entry["scratch_bytes_at_capacity"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_u64().unwrap()))
            .collect();
        ProgramSpec {
            name: entry["name"].as_str().unwrap().to_string(),
            pointers,
            scalar_kinds,
            scratch,
            capacity_rows: entry["capacity_rows"].as_u64().unwrap_or(0) as u32,
            geometry: entry["geometry"].clone(),
        }
    }

    #[test]
    fn bms_seals_attach_with_post_and_reader_and_reject_drift() -> Result<()> {
        use serde_json::{json, Value};
        // SM120 export #29726, SparkInfer cf1af271873e. Both seal sources for each TP1 format.
        let seals: Vec<Value> = serde_json::from_str(include_str!(
            "../../tests/fixtures/ergo_bms_seal_sm120.json"))?;
        let mut entries = seals.clone();
        for fixture in [include_str!("../../tests/fixtures/ergo_bms_post_sm120.json"),
                        include_str!("../../tests/fixtures/ergo_bms_reader_sm120.json")] {
            entries.extend(serde_json::from_str::<Vec<Value>>(fixture)?);
        }
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.register_programs(&library, &entries)?;
        let programs = library.programs()?.with_manifest_value(json!({"programs": entries}))?;
        for layout in [cuteafd_core::GqaBmsKvLayout::I4m, cuteafd_core::GqaBmsKvLayout::I8I4m] {
            bms_post::Writer::load(&programs, layout)?;
            bms_reader::Reader::load(&programs, layout)?;
            for name in cuteafd_core::bms_seal_names("ergo", layout.program_suffix()) {
                programs.spec(&name)?;
            }
        }
        for seal in seals {
            for (field, value) in [
                ("/geometry/page_stride_bytes", json!(0)), ("/geometry/kv_heads", json!(4)),
                ("/geometry/kv_format", json!("i4mr")), ("/geometry/mode", json!("post")),
                ("/pointers/0/shape", json!("[rows]")), ("/pointers/1/role", json!("in")),
                ("/scalars/0/type", json!("int32")), ("/op", json!("ergo_gqa")),
                ("/name", json!(format!("{}_live", seal["name"].as_str().unwrap()))),
            ] {
                let mut bad = seal.clone();
                *bad.pointer_mut(field).unwrap() = value;
                assert!(validate_bms_seal_entry(&spec_from_entry(&bad), &bad).is_err(), "{field}");
            }
        }
        Ok(())
    }

    #[test]
    fn exact_bms_post_matches_export_and_refuses_drift() {
        // Generated TP1 Ergo post entries from the SM120 Design B export.
        let entries: Vec<serde_json::Value> = serde_json::from_str(include_str!(
            "../../tests/fixtures/ergo_bms_post_sm120.json")).unwrap();
        assert_eq!(entries.len(), 2);
        for mut entry in entries {
            entry["scratch_bytes_at_capacity"] = serde_json::json!({});
            let check = |v: &serde_json::Value| bms_post::validate_entry(&spec_from_entry(v), v);
            check(&entry).unwrap();
            for field in ["page_stride_bytes", "header_bytes", "staging_channels", "block_rows", "kv_heads"] {
                let mut bad = entry.clone();
                bad["geometry"][field] = 0.into();
                assert!(check(&bad).is_err(), "{field}");
            }
            let mut live = entry.clone();
            live["geometry"]["live_rows"] = true.into();
            assert!(check(&live).is_err());
            let mut short = entry.clone();
            short["scalars"][1]["type"] = "int32".into();
            assert!(check(&short).is_err());
            entry["pointers"][9]["role"] = "in".into();
            assert!(check(&entry).is_err());
        }
    }

    #[test]
    fn bms_manifest_accepts_twins_but_writer_requires_exact_export() -> Result<()> {
        use serde_json::json;
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let entries: Vec<serde_json::Value> = serde_json::from_str(include_str!(
            "../../tests/fixtures/ergo_bms_post_sm120.json"))?;
        let mut live = entries[0].clone();
        live["name"] = json!(format!("{}_live", live["name"].as_str().unwrap()));
        live["geometry"]["live_rows"] = true.into();
        live["pointers"].as_array_mut().unwrap().push(json!({
            "name": crate::LIVE_ROWS_POINTER, "dtype": "int32", "shape": "[1]", "role": "in"
        }));
        let library = fixture.load()?;
        let attach = |programs: &[serde_json::Value]| {
            fixture.register_programs(&library, programs)?;
            library.programs()?.with_manifest_value(json!({"programs": programs}))
        };
        let layout = cuteafd_core::GqaBmsKvLayout::I4m;
        let only_live = attach(std::slice::from_ref(&live))?;
        assert!(bms_post::Writer::load(&only_live, layout).is_err());
        let both = attach(&[entries[0].clone(), live.clone()])?;
        bms_post::Writer::load(&both, layout)?;
        let mut malformed = live.clone();
        malformed["pointers"][12]["dtype"] = "int64".into();
        assert!(attach(&[entries[0].clone(), malformed]).is_err());
        live["geometry"]["staging_channels"] = 0.into();
        assert!(attach(&[entries[0].clone(), live]).is_err());
        Ok(())
    }

    #[test]
    fn validate_entry_dispatches_all_ergo_ops_and_rejects_drift() {
        let entry = serde_json::json!({
            "name": "ergo_tp_combine_nvfp4",
            "op": "ergo_tp_combine",
            "pointers": TP_COMBINE_POINTERS.iter().map(|n| serde_json::json!({"name": n})).collect::<Vec<_>>(),
            "scalars": [
                {"name": "ranks", "type": "int32"},
                {"name": "region_rows", "type": "int32"},
                {"name": "rows", "type": "int32"},
            ],
            "scratch_bytes_at_capacity": {},
            "capacity_rows": 4096,
            "geometry": { "width": HIDDEN, "topk": TOPK, "format": "nvfp4r", "eps": NORM_EPS },
        });
        let spec = spec_from_entry(&entry);
        validate_entry(&spec, &entry).unwrap();

        let mut bad_op = entry.clone();
        bad_op["op"] = serde_json::json!("unknown_op");
        assert!(validate_entry(&spec, &bad_op).is_err());

        let mut bad_norm = serde_json::json!({
            "name": "ergo_attention_norm_unknown",
            "op": "ergo_norm",
            "pointers": NORM_POINTERS.iter().map(|n| serde_json::json!({"name": n})).collect::<Vec<_>>(),
            "scalars": [{"name": "rows", "type": "int32"}],
            "scratch_bytes_at_capacity": {},
            "capacity_rows": 4096,
            "geometry": { "width": HIDDEN, "epsilon": NORM_EPS },
        });
        let bad_norm_spec = spec_from_entry(&bad_norm);
        assert!(validate_entry(&bad_norm_spec, &bad_norm).is_err());
        bad_norm["name"] = serde_json::json!("ergo_attention_norm_pre");
        validate_entry(&spec_from_entry(&bad_norm), &bad_norm).unwrap();

        let Some(dir) = std::env::var_os("CUTEAFD_ERGO_DECLARATIONS_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("declarations-") && n.ends_with(".json"))
            })
            .collect();
        files.sort();
        assert!(!files.is_empty(), "expected declarations-*.json files in {}", dir.display());
        let mut checked = 0usize;
        for file in files {
            let manifest: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
            for entry in manifest["programs"].as_array().unwrap() {
                let name = entry["name"].as_str().unwrap();
                if name.starts_with("ergo_") {
                    let spec = spec_from_entry(entry);
                    validate_entry(&spec, entry)
                        .unwrap_or_else(|e| panic!("{} ({}): {e:#}", file.display(), name));
                    checked += 1;
                }
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn dynamic_kv_alias_checks_cover_full_backing_and_full_page_table_rows() {
        let heads = 64usize;
        let (kv_heads, record_bytes) = attention_record_bytes(heads, KvLayout::Fp8).unwrap();
        let rows = 4usize;

        // 1. QkvPost: oversized cache backing catches query buffer placed past record_bytes.
        let qkv_cols = (heads + 2 * kv_heads) * HEAD_DIM;
        let cache = buf(0x100_0000, PAGE_ROWS * 4 * record_bytes);
        let tail_query = buf(cache.ptr as usize + record_bytes * 2, rows * heads * HEAD_DIM * 2);
        let disjoint_query = buf(0x200_0000, rows * heads * HEAD_DIM * 2);
        let make_qkv_post = |query| QkvPostBatch {
            rows,
            qkv: buf(0x300_0000, rows * qkv_cols * 2),
            q_weight: buf(0x320_0000, HEAD_DIM * 4),
            k_weight: buf(0x330_0000, HEAD_DIM * 4),
            positions: buf(0x340_0000, rows * 8),
            cos: buf(0x350_0000, ROTARY_PAIRS * 4),
            sin: buf(0x360_0000, ROTARY_PAIRS * 4),
            slots: buf(0x370_0000, rows * 8),
            query,
            cache,
        };
        assert!(validate_qkv_post_launch(heads, kv_heads, AttentionKind::Swa, record_bytes, &make_qkv_post(tail_query)).is_err());
        validate_qkv_post_launch(heads, kv_heads, AttentionKind::Swa, record_bytes, &make_qkv_post(disjoint_query)).unwrap();
        // Same post fixture with full TP1 BMS page and slot backings.
        for layout in [cuteafd_core::GqaBmsKvLayout::I4m, cuteafd_core::GqaBmsKvLayout::I8I4m] {
            let channels = layout.channels(kv_heads, HEAD_DIM, HEAD_DIM);
            let page = cuteafd_core::BmsPageLayout::gqa_rows(layout, kv_heads, HEAD_DIM, HEAD_DIM, PAGE_ROWS);
            let mut batch = bms_post::Batch {
                post: QkvPostBatch { cache: buf(cache.ptr as usize, 4 * page.stride()), ..make_qkv_post(disjoint_query) },
                layout, phase: bms_post::Phase::Prefill, pages: 4,
                bank: cuteafd_core::BmsStaging::new(2, 16, channels, rows).unwrap(),
                staging: buf(0x400_0000, 17 * PAGE_ROWS * channels * 2),
                staging_slots: buf(0x500_0000, rows * 4),
                launch_rows: buf(0x600_0000, rows * channels * 2),
            };
            batch.validate().unwrap();
            batch.post.cache.bytes -= 1;
            assert!(batch.validate().is_err());
            batch.post.cache.bytes += 1;
            batch.staging.bytes -= 1;
            assert!(batch.validate().is_err());
            // A smaller bank has a shorter stride. Keep the layer-local
            // pointer at the final layer, with exactly one page in slot 2.
            batch.bank = cuteafd_core::BmsStaging::new(3, 5, channels, rows).unwrap();
            batch.staging.bytes = 11 * PAGE_ROWS * channels * 2;
            batch.validate().unwrap();
            for layers in [0, 6, usize::MAX] {
                batch.bank.layers = layers;
                assert!(batch.validate().is_err());
            }
            batch.bank.layers = 5;
            batch.bank.channels /= 2;
            assert!(batch.validate().is_err());
            batch.bank.channels = channels;
            batch.launch_rows.bytes -= 1;
            assert!(batch.validate().is_err());
            batch.phase = bms_post::Phase::Decode;
            batch.validate().unwrap();
            batch.staging_slots.ptr = batch.staging.ptr;
            assert!(batch.validate().is_err());
        }

        // SWA cos/sin tables are positions-indexed; writer aliases past row 0 must fail too.
        let big_cos = buf(0x380_0000, 16 * ROTARY_PAIRS * 4);
        let big_sin = buf(0x390_0000, 16 * ROTARY_PAIRS * 4);
        let cos_tail_query = buf(big_cos.ptr as usize + 4 * ROTARY_PAIRS * 4, rows * heads * HEAD_DIM * 2);
        let sin_tail_cache = buf(big_sin.ptr as usize + 5 * ROTARY_PAIRS * 4, PAGE_ROWS * 4 * record_bytes);
        let swa_cos_alias = QkvPostBatch {
            cos: big_cos,
            sin: big_sin,
            query: cos_tail_query,
            ..make_qkv_post(disjoint_query)
        };
        assert!(validate_qkv_post_launch(heads, kv_heads, AttentionKind::Swa, record_bytes, &swa_cos_alias).is_err());
        let swa_sin_cache_alias = QkvPostBatch {
            cos: big_cos,
            sin: big_sin,
            cache: sin_tail_cache,
            ..make_qkv_post(disjoint_query)
        };
        assert!(validate_qkv_post_launch(heads, kv_heads, AttentionKind::Swa, record_bytes, &swa_sin_cache_alias).is_err());
        validate_qkv_post_launch(
            heads,
            kv_heads,
            AttentionKind::Swa,
            record_bytes,
            &QkvPostBatch { cos: big_cos, sin: big_sin, ..make_qkv_post(disjoint_query) },
        )
        .unwrap();

        // 2. AttentionFull: multi-row page_table extent + oversized kv pool alias check.
        let kv_pool = buf(0x400_0000, PAGE_ROWS * 16 * record_bytes);
        let tail_out = buf(kv_pool.ptr as usize + PAGE_ROWS * 2 * record_bytes, rows * heads * HEAD_DIM * 2);
        let disjoint_out = buf(0x800_0000, rows * heads * HEAD_DIM * 2);
        let stride = 8usize;
        let page_table_1row = buf(0x600_0000, stride * 4);
        let page_table_4rows = buf(0x610_0000, rows * stride * 4);
        let make_full = |kv, page_table, out, shared_page_table| AttentionFullBatch {
            rows,
            table_stride: stride,
            shared_page_table,
            q: buf(0x500_0000, rows * heads * HEAD_DIM * 2),
            kv,
            positions: buf(0x520_0000, rows * 8),
            page_table,
            out,
        };
        // Tail KV pool alias rejected even when past PAGE_ROWS * record_bytes.
        assert!(validate_attention_full_launch(heads, record_bytes, &make_full(kv_pool, page_table_4rows, tail_out, false)).is_err());
        // Batched decode rejects 1-row page_table; shared prefill allows it.
        assert!(validate_attention_full_launch(heads, record_bytes, &make_full(kv_pool, page_table_1row, disjoint_out, false)).is_err());
        validate_attention_full_launch(heads, record_bytes, &make_full(kv_pool, page_table_1row, disjoint_out, true)).unwrap();
        validate_attention_full_launch(heads, record_bytes, &make_full(kv_pool, page_table_4rows, disjoint_out, false)).unwrap();
        // Native kernel uses row * pitch even for rank-local prefill. A shared
        // table's positive checked physical extent must launch pitch zero.
        assert_eq!(make_full(kv_pool, page_table_1row, disjoint_out, true).native_table_stride(), 0);
        assert_eq!(make_full(kv_pool, page_table_4rows, disjoint_out, false).native_table_stride(), stride as i32);
        // Multi-row page_table rejects writer alias into row > 0 during batched decode.
        let page_table_row2_alias = buf(page_table_4rows.ptr as usize + 2 * stride * 4, rows * heads * HEAD_DIM * 2);
        assert!(validate_attention_full_launch(heads, record_bytes, &make_full(kv_pool, page_table_4rows, page_table_row2_alias, false)).is_err());

        // 3. AttentionSwa and SwaCommit: oversized ring backing catches aliases past first SWA ring.
        let ring = buf(0x900_0000, 4 * SWA_RING_ROWS * record_bytes);
        let swa_tail_out = buf(ring.ptr as usize + SWA_RING_ROWS * record_bytes, rows * heads * HEAD_DIM * 2);
        let swa_bad = AttentionSwaBatch {
            rows,
            q: buf(0xa00_0000, rows * heads * HEAD_DIM * 2),
            kv_step: buf(0xa10_0000, rows * record_bytes),
            ring,
            positions: buf(0xa20_0000, rows * 8),
            ring_slots: buf(0xa30_0000, rows * 8),
            seq_first: buf(0xa40_0000, rows * 4),
            out: swa_tail_out,
        };
        assert!(validate_attention_swa_launch(heads, record_bytes, &swa_bad).is_err());
        validate_attention_swa_launch(heads, record_bytes, &AttentionSwaBatch { out: disjoint_out, ..swa_bad }).unwrap();

        let step_in_ring_tail = buf(ring.ptr as usize + SWA_RING_ROWS * record_bytes, rows * record_bytes);
        let commit_bad = SwaCommitBatch {
            rows,
            kv_step: step_in_ring_tail,
            ring,
            ring_slots: buf(0xa30_0000, rows * 8),
            seq_first: buf(0xa40_0000, rows * 4),
        };
        assert!(validate_swa_commit_launch(record_bytes, &commit_bad).is_err());
        validate_swa_commit_launch(
            record_bytes,
            &SwaCommitBatch { kv_step: buf(0xa50_0000, rows * record_bytes), ..commit_bad },
        )
        .unwrap();
    }

    #[test]
    fn attention_full_shared_page_table_sends_zero_table_stride_scalar() {
        let dummy = buf(0x10_0000, 4096);
        let shared = AttentionFullBatch {
            rows: 17,
            table_stride: 32,
            shared_page_table: true,
            q: dummy,
            kv: dummy,
            positions: dummy,
            page_table: dummy,
            out: dummy,
        };
        assert_eq!(
            AttentionFull::launch_scalars(&shared),
            [Scalar::I32(17), Scalar::I32(0)]
        );
        let per_row = AttentionFullBatch { shared_page_table: false, ..shared };
        assert_eq!(
            AttentionFull::launch_scalars(&per_row),
            [Scalar::I32(17), Scalar::I32(32)]
        );
    }

    #[test]
    fn launch_validation_checks_loaded_and_active_device_identity() -> Result<()> {
        let dev0 = [
            OperandCheck::read(buf(0x10_0000, 4096), 4096, 16),
            OperandCheck::write(buf(0x20_0000, 4096), 4096, 16),
        ];
        let mut dev1_pair = dev0;
        dev1_pair[0].buf.device_id = 1;
        dev1_pair[1].buf.device_id = 1;
        // Operands agree with each other on device 1, so only loaded-device check catches the mismatch.
        assert!(validate_operands_on_device("loaded", Some(0), Some(0), &dev1_pair).is_err());
        assert!(validate_operands_on_device("active", Some(0), Some(1), &dev0).is_err());
        validate_operands_on_device("match", Some(0), Some(0), &dev0).unwrap();

        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 20)?;
        fixture.configure_memory(&library, 1, 1 << 20)?;
        library.cuda_set_device(0)?;
        let entry = serde_json::json!({
            "name": "ergo_attention_norm_pre",
            "op": "ergo_norm",
            "pointers": [
                {"name": "x"},
                {"name": "weight"},
                {"name": "out"},
            ],
            "scalars": [{"name": "rows", "type": "int32"}],
            "scratch_bytes_at_capacity": {},
            "capacity_rows": 4096,
            "geometry": { "width": HIDDEN, "epsilon": NORM_EPS },
        });
        fixture.register_programs(&library, std::slice::from_ref(&entry))?;
        let programs = library.programs()?.with_manifest_value(serde_json::json!({
            "programs": [entry]
        }))?;
        let norm = Norm::load(&programs, NormKind::Pre)?;

        let dev_buf = |dev: i32, ptr: usize, bytes: usize| Buffer {
            ptr: ptr as *mut c_void,
            bytes,
            device_id: dev,
            flags: 0,
        };
        let batch0 = NormBatch {
            rows: 4,
            x: dev_buf(0, 0x100_0000, 4 * HIDDEN * 4),
            weight: dev_buf(0, 0x200_0000, HIDDEN * 4),
            out: dev_buf(0, 0x300_0000, 4 * HIDDEN * 2),
        };
        norm.validate_launch(&batch0).unwrap();

        // All operands agreeing on device 1 must still be refused by device-0 loaded program.
        let batch1 = NormBatch {
            rows: 4,
            x: dev_buf(1, 0x100_0000, 4 * HIDDEN * 4),
            weight: dev_buf(1, 0x200_0000, HIDDEN * 4),
            out: dev_buf(1, 0x300_0000, 4 * HIDDEN * 2),
        };
        let err = norm.validate_launch(&batch1).unwrap_err().to_string();
        assert!(err.contains("expected loaded program device 0"), "{err}");

        // Switching active device away from device 0 must also fail validation.
        library.cuda_set_device(1)?;
        let switched_err = norm.validate_launch(&batch0).unwrap_err().to_string();
        assert!(switched_err.contains("active CUDA device is 1"), "{switched_err}");
        library.cuda_set_device(0)?;
        Ok(())
    }

    #[test]
    fn exl3_rot_partial_validates_checked_abis_and_rejects_drifted_manifests() -> Result<()> {
        let make_entry = |format: PartialFormat| {
            let out_dtype = if format == PartialFormat::Bf16 { "bfloat16" } else { "uint8" };
            let out_shape = format!(
                "[region_rows,{TOPK},{}]",
                if format == PartialFormat::Bf16 { HIDDEN } else { format.row_bytes() }
            );
            serde_json::json!({
                "name": Exl3RotPartial::program_name(format),
                "op": "ergo_exl3_rot_partial",
                "pointers": [
                    {"name": "fc2", "dtype": "bfloat16", "shape": format!("[rows,{TOPK},{HIDDEN}]"), "role": "in"},
                    {"name": "svh", "dtype": "float16", "shape": format!("[local_experts,{HIDDEN}]"), "role": "in"},
                    {"name": "ids", "dtype": "int32", "shape": format!("[rows,{TOPK}]"), "role": "in"},
                    {"name": "expert_map", "dtype": "int32", "shape": "[experts]", "role": "in"},
                    {"name": "row_map", "dtype": "uint32", "shape": "[region_rows]", "role": "in"},
                    {"name": "out", "dtype": out_dtype, "shape": out_shape, "role": "out"},
                    {"name": "nonfinite_flag", "dtype": "uint32", "shape": "[1]", "role": "inout"},
                ],
                "scalars": [
                    {"name": "region_rows", "type": "int32"},
                    {"name": "rows", "type": "int32"},
                    {"name": "local_experts", "type": "int32"},
                    {"name": "experts", "type": "int32"},
                ],
                "scratch_bytes_at_capacity": {},
                "capacity_rows": 4096,
                "geometry": {
                    "width": HIDDEN,
                    "topk": TOPK,
                    "format": format.record(),
                    "rotated": true,
                    "row_bytes": format.row_bytes(),
                    "fc2_dtype": "bf16",
                    "check_nonfinite": true,
                    "max_region_rows": 4096,
                },
            })
        };

        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 20)?;
        library.cuda_set_device(0)?;
        let formats = [PartialFormat::ALL.as_slice(), &[PartialFormat::I6]].concat();
        let entries: Vec<_> = formats.iter().copied().map(&make_entry).collect();
        fixture.register_programs(&library, &entries)?;
        let programs = library.programs()?.with_manifest_value(serde_json::json!({
            "programs": entries
        }))?;
        for format in formats {
            Exl3RotPartial::validate_export(&programs, format, false)?;
            let bound = Exl3RotPartial::load(&programs, format, false)?;
            assert_eq!(bound.format(), format);
            assert_eq!(bound.max_region_rows(), 4096);
        }

        // Negative manifest mutations must all fail closed.
        let base = make_entry(PartialFormat::Bf16);
        let spec_from = |entry: &serde_json::Value| ProgramSpec {
            name: entry["name"].as_str().unwrap().into(),
            pointers: entry["pointers"].as_array().unwrap().iter().map(|p| p["name"].as_str().unwrap().into()).collect(),
            scalar_kinds: b"iiii".to_vec(),
            scratch: entry["scratch_bytes_at_capacity"].as_object().unwrap().iter()
                .map(|(k, v)| (k.clone(), v.as_u64().unwrap())).collect(),
            capacity_rows: entry["capacity_rows"].as_u64().unwrap() as u32,
            geometry: entry["geometry"].clone(),
        };
        assert_eq!(Exl3RotPartial::validate_entry(&spec_from(&base), &base)?, 4096);
        let mut mean = make_entry(PartialFormat::I6);
        mean["name"] = "ergo_exl3_rot_partial_i6_ref".into();
        mean["op"] = "ergo_exl3_rot_partial_ref".into();
        mean["geometry"]["reference"] = true.into();
        mean["geometry"]["gain_offset"] = 6404.into();
        mean["pointers"].as_array_mut().unwrap().insert(5, serde_json::json!({
            "name": "q", "dtype": "bfloat16", "shape": "[local_experts,8192]", "role": "in"
        }));
        assert_eq!(Exl3RotPartial::validate_entry(&spec_from(&mean), &mean)?, 4096);

        let mutations: Vec<(&str, serde_json::Value)> = vec![
            ("reference_off", { let mut v = mean.clone(); v["geometry"]["reference"] = false.into(); v }),
            ("wrong_gain", { let mut v = mean.clone(); v["geometry"]["gain_offset"] = 6400.into(); v }),
            ("wrong_q", { let mut v = mean.clone(); v["pointers"][5]["dtype"] = "float16".into(); v }),
            ("missing_q", { let mut v = mean.clone(); v["pointers"].as_array_mut().unwrap().remove(5); v }),
            ("wrong_op", { let mut v = mean.clone(); v["op"] = "ergo_exl3_rot_partial".into(); v }),
            ("6-ptr", { let mut v = base.clone(); v["pointers"].as_array_mut().unwrap().pop(); v }),
            ("fc2_fp16", { let mut v = base.clone(); v["geometry"]["fc2_dtype"] = "fp16".into(); v }),
            ("unrotated", { let mut v = base.clone(); v["geometry"]["rotated"] = false.into(); v }),
            ("unchecked", { let mut v = base.clone(); v["geometry"]["check_nonfinite"] = false.into(); v }),
            ("zero_max_rows", { let mut v = base.clone(); v["geometry"]["max_region_rows"] = 0.into(); v }),
            ("bad_row_bytes", { let mut v = base.clone(); v["geometry"]["row_bytes"] = 16.into(); v }),
            ("fc2_ptr_dtype", { let mut v = base.clone(); v["pointers"][0]["dtype"] = "float16".into(); v }),
            ("flag_role_out", { let mut v = base.clone(); v["pointers"][6]["role"] = "out".into(); v }),
            ("bad_scalar_name", { let mut v = base.clone(); v["scalars"][0]["name"] = "m".into(); v }),
            ("nonempty_scratch", { let mut v = base.clone(); v["scratch_bytes_at_capacity"] = serde_json::json!({"tmp": 64}); v }),
        ];
        for (label, mutated) in mutations {
            assert!(
                Exl3RotPartial::validate_entry(&spec_from(&mutated), &mutated).is_err(),
                "expected refusal for mutation {label}"
            );
        }
        Ok(())
    }

    /// The RFC #573 PR5 manifest entries as SparkInfer `bdddd34e` declares them (record sizes
    /// written out, not derived, so they cross-check `cuteafd_core::reply_ref`).
    fn reply_reference_entries() -> Vec<serde_json::Value> {
        use serde_json::json;
        let named = |names: &[&str]| names.iter().map(|n| json!({"name": n})).collect::<Vec<_>>();
        let ints = |names: &[&str]| names.iter().map(|n| json!({"name": n, "type": "int32"})).collect::<Vec<_>>();
        let partial = |name: &str, op: &str, pointers: &[&str], geometry: serde_json::Value| json!({
            "name": name, "op": op, "pointers": named(pointers),
            "scalars": ints(&["region_rows", "rows", "local_experts", "experts"]),
            "scratch_bytes_at_capacity": {}, "capacity_rows": 4096, "geometry": geometry});
        let combine = |name: &str, op: &str, pointers: &[&str], geometry: serde_json::Value| json!({
            "name": name, "op": op, "pointers": named(pointers), "scalars": ints(&["ranks", "region_rows", "rows"]),
            "scratch_bytes_at_capacity": {}, "capacity_rows": 4096, "geometry": geometry});
        let width: usize = 768;
        let stride = (8 * width).max(width.div_ceil(1024) * 8192);
        vec![
            partial("ergo_exl3_partial_i8_ref", "ergo_exl3_partial_ref", EXL3_PARTIAL_REF_POINTERS, json!({
                "width": 8192, "topk": 8, "format": "i8", "rotated": false, "reference": true,
                "row_bytes": 8592, "gain_offset": 8576})),
            partial("ergo_exl3_partial_i6_ref", "ergo_exl3_partial_ref", EXL3_PARTIAL_REF_POINTERS, json!({
                "width": 8192, "topk": 8, "format": "i6", "rotated": false, "reference": true,
                "row_bytes": 6416, "gain_offset": 6404})),
            partial("ergo_exl3_partial_i6", "ergo_exl3_partial", EXL3_PARTIAL_POINTERS, json!({
                "width": 8192, "topk": 8, "format": "i6", "rotated": false, "reference": false,
                "row_bytes": 6416, "gain_offset": null})),
            combine("ergo_tp_combine_i8_ref", "ergo_tp_combine_ref", TP_COMBINE_REF_POINTERS, json!({
                "width": 8192, "topk": 8, "format": "i8", "eps": NORM_EPS, "reference": true,
                "row_bytes": 8592, "gain_offset": 8576, "order": "ranks_first"})),
            combine("ergo_tp_combine_i6_ref", "ergo_tp_combine_ref", TP_COMBINE_REF_POINTERS, json!({
                "width": 8192, "topk": 8, "format": "i6", "eps": NORM_EPS, "reference": true,
                "row_bytes": 6416, "gain_offset": 6404, "order": "interleaved"})),
            combine("ergo_tp_combine_i6", "ergo_tp_combine", TP_COMBINE_POINTERS, json!({
                "width": 8192, "topk": 8, "format": "i6", "eps": NORM_EPS, "reference": false,
                "row_bytes": 6416, "gain_offset": null, "order": "interleaved"})),
            json!({"name": "ergo_tp_reply_ref_gather", "op": "reply_ref_gather",
                "pointers": named(REPLY_REF_GATHER_POINTERS),
                "scalars": ints(&["rows", "ranks", "layer", "layers", "cta_limit"]),
                "scratch_bytes_at_capacity": {}, "capacity_rows": 4096,
                "geometry": {"width": 8192, "topk": 8, "experts": 256, "max_rows": 4096, "max_ranks": 16,
                    "max_ctas": 64, "host_layout": "rank_major", "staging_layout": "expert_rank"}}),
            json!({"name": format!("ergo_exl3_down_{width}"), "op": "ergo_exl3_down",
                "pointers": named(EXL3_DOWN_POINTERS), "scalars": ints(&["rows", "cta_limit"]),
                "scratch_bytes_at_capacity": {"down_rotated": 256 * width * 2, "rotation_table": 16,
                    "down_scales": width / 128 * 2, "partial": 256 * stride * 4, "down_accum": 256 * 8192 * 4},
                "capacity_rows": 256,
                "geometry": {"hidden": 8192, "width": width, "units": width / 128, "max_rows": 256,
                    "codebook": "mul1", "multiplier": 0x83DC_D12D_u32, "bits": 4, "projections": ["down"],
                    "payload_bytes": 8192 * width / 2, "arithmetic_route": "native_legacy_m16",
                    "input_dtype": "f32", "output_dtype": "f32", "identity": false}}),
        ]
    }

    #[test]
    fn grouped_down_rejects_rank_tile_order_and_non_tp6_widths() {
        let mut entry = reply_reference_entries().into_iter()
            .find(|e| e["name"] == "ergo_exl3_down_768").unwrap();
        entry["name"] = "ergo_exl3_down_grouped_768".into();
        entry["op"] = "ergo_exl3_down_grouped".into();
        assert!(validate_entry(&spec_from_entry(&entry), &entry).is_err());
        entry["geometry"]["arithmetic_route"] = "native_legacy_m16_k16n16".into();
        validate_entry(&spec_from_entry(&entry), &entry).unwrap();
        entry["op"] = "ergo_exl3_down".into();
        assert!(validate_entry(&spec_from_entry(&entry), &entry).is_err());
        assert!(Exl3Down::program_name(512, ErgoSparkExl3Mode::Grouped).is_err());
    }

    #[test]
    fn reply_reference_manifests_validate_and_refuse_drift_and_unexported_pairs() {
        let entries = reply_reference_entries();
        for entry in &entries {
            validate_entry(&spec_from_entry(entry), entry)
                .unwrap_or_else(|e| panic!("{}: {e:#}", entry["name"]));
        }
        let by_name = |name: &str| entries.iter().find(|e| e["name"] == name).unwrap().clone();
        let mutate = |name: &str, edit: &dyn Fn(&mut serde_json::Value)| {
            let mut entry = by_name(name);
            edit(&mut entry);
            entry
        };
        let drifted = [
            ("i8 ref stride without trailer", mutate("ergo_exl3_partial_i8_ref", &|e| e["geometry"]["row_bytes"] = 8576.into())),
            ("i8 ref gain missing", mutate("ergo_exl3_partial_i8_ref", &|e| e["geometry"]["gain_offset"] = serde_json::Value::Null)),
            ("i6 ref gain offset", mutate("ergo_exl3_partial_i6_ref", &|e| e["geometry"]["gain_offset"] = 6400.into())),
            ("i8 ref without q", mutate("ergo_exl3_partial_i8_ref", &|e| { e["pointers"].as_array_mut().unwrap().remove(5); })),
            ("plain i6 flagged referenced", mutate("ergo_exl3_partial_i6", &|e| e["geometry"]["reference"] = true.into())),
            ("plain i6 rotated", mutate("ergo_exl3_partial_i6", &|e| e["geometry"]["rotated"] = true.into())),
            ("fp8 ref writer", mutate("ergo_exl3_partial_i8_ref", &|e| {
                e["name"] = "ergo_exl3_partial_fp8_ref".into();
                e["geometry"]["format"] = "fp8".into();
            })),
            ("i8 ref combine order", mutate("ergo_tp_combine_i8_ref", &|e| e["geometry"]["order"] = "interleaved".into())),
            ("i8 ref combine plain abi", mutate("ergo_tp_combine_i8_ref", &|e| { e["pointers"].as_array_mut().unwrap().remove(5); })),
            ("i6 combine reference unknown", mutate("ergo_tp_combine_i6", &|e| { e["geometry"].as_object_mut().unwrap().remove("reference"); })),
            ("nvfp4 ref combine", mutate("ergo_tp_combine_i6_ref", &|e| {
                e["name"] = "ergo_tp_combine_nvfp4_ref".into();
                e["geometry"]["format"] = "nvfp4r".into();
            })),
            ("gather capacity", mutate("ergo_tp_reply_ref_gather", &|e| e["capacity_rows"] = 2048.into())),
            ("gather ranks", mutate("ergo_tp_reply_ref_gather", &|e| e["geometry"]["max_ranks"] = 8.into())),
            ("gather layout", mutate("ergo_tp_reply_ref_gather", &|e| e["geometry"]["host_layout"] = "layer_major".into())),
            ("gather scalars", mutate("ergo_tp_reply_ref_gather", &|e| { e["scalars"].as_array_mut().unwrap().pop(); })),
            ("dequant as down", mutate("ergo_exl3_down_768", &|e| e["geometry"]["identity"] = true.into())),
            ("down scratch", mutate("ergo_exl3_down_768", &|e| e["scratch_bytes_at_capacity"]["partial"] = 4.into())),
            ("down capacity", mutate("ergo_exl3_down_768", &|e| e["capacity_rows"] = 64.into())),
            ("down width", mutate("ergo_exl3_down_768", &|e| {
                e["name"] = "ergo_exl3_down_384".into();
                e["geometry"]["width"] = 384.into();
            })),
        ];
        for (label, entry) in drifted {
            assert!(validate_entry(&spec_from_entry(&entry), &entry).is_err(), "expected refusal: {label}");
        }

        // PR5 exports referenced i8/i6 only; plain i6 exists, and MXFP4 experts write no i6.
        for format in [PartialFormat::Bf16, PartialFormat::Nvfp4, PartialFormat::Fp8] {
            assert!(Exl3Partial::program_name(format, true).is_err());
            assert!(TpCombine::program_name(format, true).is_err());
            assert!(format.record_bytes(true).is_err());
        }
        assert_eq!(Exl3Partial::program_name(PartialFormat::I6, false).unwrap(), "ergo_exl3_partial_i6");
        assert_eq!(TpCombine::program_name(PartialFormat::I8, true).unwrap(), "ergo_tp_combine_i8_ref");
        assert_eq!(PartialFormat::I8.record_bytes(true).unwrap(), 8592);
        assert_eq!(PartialFormat::I8.record_bytes(false).unwrap(), 8576);
        assert_eq!(PartialFormat::I6.record_bytes(true).unwrap(), 6416);
        assert!(Mxfp4Partials::require_writable(PartialFormat::I6).is_err());

        // One scratch set serves every width: each region is the largest over the widths.
        let (offsets, total) = exl3_down_workspace(&[640, 768], 1).unwrap();
        assert_eq!((offsets, total), ([0, 1536, 1792, 2048, 34816], 67584));
        assert_eq!(exl3_down_workspace(&EXL3_WIDTHS, 1).unwrap(), exl3_down_workspace(&[4096], 1).unwrap());
        assert!(exl3_down_workspace(&[], 1).is_err() && exl3_down_scratch_extents(384, 1).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reply_reference_bindings_launch_in_abi_order_and_refuse_mismatched_operands() -> anyhow::Result<()> {
        use serde_json::json;
        let entries = reply_reference_entries();
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 20)?;
        library.cuda_set_device(0)?;
        fixture.register_programs(&library, &entries)?;
        let ready = 0x0573_u32;
        for index in 0..entries.len() {
            fixture.register_reply(&library, index as u32, ready, b'r')?;
        }
        let programs = library.programs()?.with_manifest_value(json!({"programs": entries}))?;
        fixture.record_program_launches(&library)?;
        let index = |name: &str| entries.iter().position(|e| e["name"] == name).unwrap() as u32;
        // The first operand is real host memory carrying the fixture's ready word; the rest are
        // distinct fake addresses (validated for extent and aliasing, never dereferenced).
        let mut first = vec![0u128; 1 << 14];
        first[0] = u128::from(ready);
        let first_ptr = first.as_mut_ptr();
        let head = |bytes: usize| Buffer { ptr: first_ptr.cast(), bytes, device_id: 0, flags: 0 };
        let mut next = 0x1000_0000usize;
        let mut fake = |bytes: usize| {
            let b = buf(next, bytes);
            next += bytes.next_multiple_of(1 << 20);
            b
        };
        let last = |library: &crate::NativeLibrary| fixture.program_launches(library).map(|l| l.last().cloned());
        let null = std::ptr::null_mut();

        // Writers.
        assert!(Exl3Partial::load(&programs, PartialFormat::Fp8, true, 4096).is_err());
        let writer = Exl3Partial::load(&programs, PartialFormat::I8, true, 4096)?;
        assert_eq!(writer.record_bytes(), 8592);
        let (rows, local) = (2, 4);
        let mut batch = Exl3PartialBatch {
            region_rows: rows, rows, local_experts: local,
            fc2: head(rows * TOPK * HIDDEN * 4), svh: fake(local * HIDDEN * 2), ids: fake(rows * TOPK * 4),
            expert_map: fake(EXPERTS * 4), row_map: fake(rows * 4), q: Some(fake(local * HIDDEN * 2)),
            out: fake(rows * TOPK * 8592),
        };
        // SAFETY: fixture launch; it reads only the ready word of the first operand.
        unsafe { writer.launch(&batch, null)? };
        let launch = last(&library)?.unwrap();
        assert_eq!(launch.index, index("ergo_exl3_partial_i8_ref"));
        assert_eq!(launch.ptrs, [batch.fc2, batch.svh, batch.ids, batch.expert_map, batch.row_map,
            batch.q.unwrap(), batch.out].map(|b| b.ptr as usize));
        assert_eq!(launch.scalars, [2, 2, 4, 256]);
        let short = Exl3PartialBatch { out: Buffer { bytes: rows * TOPK * 8576, ..batch.out }, ..batch };
        // SAFETY: refused before any launch.
        assert!(unsafe { writer.launch(&short, null) }.is_err(), "the 16-byte trailer is part of the extent");
        batch.q = None;
        let error = unsafe { writer.launch(&batch, null) }.unwrap_err();
        assert!(error.to_string().contains("needs its direction table"), "{error:#}");
        let plain = Exl3Partial::load(&programs, PartialFormat::I6, false, 4096)?;
        assert!(!plain.reference() && plain.record_bytes() == 6416);
        unsafe { plain.launch(&batch, null)? };
        assert_eq!(last(&library)?.unwrap().ptrs.len(), 6);
        batch.q = Some(fake(local * HIDDEN * 2));
        let error = unsafe { plain.launch(&batch, null) }.unwrap_err();
        assert!(error.to_string().contains("takes no direction table"), "{error:#}");

        // Combines: eager only, staging exactly for the referenced form.
        assert!(TpCombine::load(&programs, PartialFormat::Nvfp4, true).is_err());
        let mut combine = TpCombine::load(&programs, PartialFormat::I6, true)?;
        assert_eq!(combine.missing_live().as_deref(), Some("ergo_tp_combine_i6_ref_live"));
        assert!(combine.bind_live().unwrap_err().to_string().contains("runs eagerly"));
        let ranks = 2;
        let mut batch = TpCombineBatch {
            ranks, region_rows: rows, rows,
            rank_regions: head(ranks * 8), row_map: fake(rows * 4), ids: fake(rows * TOPK * 4),
            weights: fake(rows * TOPK * 4), scale: fake(EXPERTS * HIDDEN * 4),
            staging: Some(fake(EXPERTS * ranks * HIDDEN * 2)), out: fake(rows * HIDDEN * 2),
        };
        unsafe { combine.launch(&batch, null)? };
        let launch = last(&library)?.unwrap();
        assert_eq!(launch.index, index("ergo_tp_combine_i6_ref"));
        assert_eq!(launch.ptrs, [batch.rank_regions, batch.row_map, batch.ids, batch.weights, batch.scale,
            batch.staging.unwrap(), batch.out].map(|b| b.ptr as usize));
        assert_eq!(launch.scalars, [2, 2, 2]);
        let live = 1u32;
        let error = unsafe { combine.launch_live(&batch, &live, null) }.unwrap_err();
        assert!(error.to_string().contains("runs eagerly"), "{error:#}");
        let small = TpCombineBatch { staging: Some(Buffer { bytes: EXPERTS * HIDDEN * 2, ..batch.staging.unwrap() }), ..batch };
        assert!(unsafe { combine.launch(&small, null) }.is_err(), "staging covers every rank");
        batch.staging = None;
        let error = unsafe { combine.launch(&batch, null) }.unwrap_err();
        assert!(error.to_string().contains("needs its staging slot"), "{error:#}");
        let mut plain = TpCombine::load(&programs, PartialFormat::I6, false)?;
        assert!(plain.bind_live().is_err());
        unsafe { plain.launch(&batch, null)? };
        assert_eq!(last(&library)?.unwrap().index, index("ergo_tp_combine_i6"));
        batch.staging = Some(fake(EXPERTS * ranks * HIDDEN * 2));
        assert!(unsafe { plain.launch(&batch, null) }.unwrap_err().to_string().contains("takes no staging slot"));

        // Gather: the kernel's guards, refused before launch; mapped host table admitted.
        let gather = ReplyRefGather::load(&programs)?;
        assert_eq!(gather.max_rows(), 4096);
        let (ranks, layers) = (2, 3);
        let ok = ReplyRefGatherBatch {
            rows: 5, ranks, layer: 2, layers, cta_limit: 64,
            host: Buffer { flags: crate::CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST,
                ..head(ReplyRefGather::host_bytes(ranks, layers)?) },
            ids: fake(5 * TOPK * 4), staging: fake(ReplyRefGather::staging_bytes(ranks)?),
        };
        unsafe { gather.launch(&ok, null)? };
        let launch = last(&library)?.unwrap();
        assert_eq!(launch.index, index("ergo_tp_reply_ref_gather"));
        assert_eq!(launch.ptrs, [ok.host, ok.ids, ok.staging].map(|b| b.ptr as usize));
        assert_eq!(launch.scalars, [5, 2, 2, 3, 64]);
        for (label, bad) in [
            ("rows 0", ReplyRefGatherBatch { rows: 0, ..ok }),
            ("rows over capacity", ReplyRefGatherBatch { rows: 4097, ids: fake(4097 * TOPK * 4), ..ok }),
            ("ranks 0", ReplyRefGatherBatch { ranks: 0, ..ok }),
            ("ranks 17", ReplyRefGatherBatch { ranks: 17, ..ok }),
            ("layer past the table", ReplyRefGatherBatch { layer: 3, ..ok }),
            ("cta 0", ReplyRefGatherBatch { cta_limit: 0, ..ok }),
            ("cta 65", ReplyRefGatherBatch { cta_limit: 65, ..ok }),
            ("short staging", ReplyRefGatherBatch { staging: Buffer { bytes: EXPERTS * HIDDEN * 2, ..ok.staging }, ..ok }),
            ("short host", ReplyRefGatherBatch { host: Buffer { bytes: ReplyRefGather::host_bytes(ranks, 2)?, ..ok.host }, ..ok }),
        ] {
            assert!(unsafe { gather.launch(&bad, null) }.is_err(), "expected refusal: {label}");
        }

        // Down: one expert per launch, scratch from the shared workspace helper.
        assert!(Exl3Down::load(&programs, 640, ErgoSparkExl3Mode::Rank).is_err(), "not exported in this manifest");
        assert!(Exl3Down::load(&programs, 768, ErgoSparkExl3Mode::Grouped).is_err());
        let down = Exl3Down::load(&programs, 768, ErgoSparkExl3Mode::Rank)?;
        assert_eq!((down.width(), down.max_rows()), (768, 256));
        let (offsets, total) = exl3_down_workspace(&[640, 768], 1)?;
        let scratch = fake(total);
        let extents = exl3_down_scratch_extents(768, 1)?;
        let region = |i: usize| Buffer { ptr: (scratch.ptr as usize + offsets[i]) as *mut c_void, bytes: extents[i], ..scratch };
        let ok = Exl3DownBatch {
            rows: 1, cta_limit: 48, x: head(768 * 4), down_trellis: fake(HIDDEN * 768 / 2),
            down_suh: fake(768 * 2), down_svh: fake(HIDDEN * 2),
            down_rotated: region(0), rotation_table: region(1), down_scales: region(2), partial: region(3),
            down_accum: region(4), output: fake(HIDDEN * 4),
        };
        unsafe { down.launch(&ok, null)? };
        let launch = last(&library)?.unwrap();
        assert_eq!(launch.index, index("ergo_exl3_down_768"));
        assert_eq!(launch.ptrs.len(), 10);
        assert_eq!(launch.scalars, [1, 48]);
        for (label, bad) in [
            ("rows 0", Exl3DownBatch { rows: 0, ..ok }),
            ("rows over capacity", Exl3DownBatch { rows: 257, ..ok }),
            ("cta 0", Exl3DownBatch { cta_limit: 0, ..ok }),
            ("short x", Exl3DownBatch { x: head(767 * 4), ..ok }),
            ("aliased scratch", Exl3DownBatch { partial: region(4), ..ok }),
        ] {
            assert!(unsafe { down.launch(&bad, null) }.is_err(), "expected refusal: {label}");
        }
        Ok(())
    }
}
