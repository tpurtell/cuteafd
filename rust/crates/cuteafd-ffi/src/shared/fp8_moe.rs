//! Exact FP8 routed-expert package library (`native/shared/include/cuteafd_fp8_moe.h`):
//! one dlopen'd `libcuteafd_fp8moe.so` per layout, one program per capacity.
//! Drain every stream that used the module before dropping it, on the thread
//! (and with the device) that loaded it.
mod indexed;
pub use indexed::{IndexedFp8Batch, IndexedFp8Form};
use super::sealed_library::{ModuleLibrary, SealedLibrary};
use anyhow::{ensure, Context, Result};
use libloading::Library;
use std::{ffi::c_void, marker::PhantomData, path::Path, ptr::NonNull, rc::Rc};

pub const FP8_MOE_POINTERS: usize = 11;
pub const FP8_MOE_ABI: u8 = 7;
pub const FP8_MOE_MAX_CAPACITIES: usize = 8;
pub const FP8_MOE_INFO_WORDS: usize = 10 + FP8_MOE_MAX_CAPACITIES + 2;
/// Capacities up to this one decode (the packager's `DECODE_ROWS`).
pub const FP8_MOE_DECODE_ROWS: usize = 128;
pub const FP8_MOE_LIBRARY: &str = "libcuteafd_fp8moe.so";

/// The expert weight format a package reads (ABI word 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8MoeWeights {
    /// Storage 1: E4M3 with FP32 128x128 block scales.
    Fp8,
    /// Storage 2: packed E2M1 with UE8M0 scales per 32.
    Mxfp4,
    /// Storage 4: ModelOpt NVFP4: packed E2M1, E4M3 scales per 16, each
    /// scale region followed by the experts' FP32 `weight_scale_2` and
    /// `input_scale`. ABI v6 accepts calibrated W4A4 only, at every row count.
    Nvfp4,
    /// Native BF16 row-major matrices; scale pointers are unused.
    Bf16,
    /// Native E4M3 with UE8M0 row/K32 scales, W8A8 SiTU.
    Mxfp8,
    /// Native packed E2M1/E4M3 scales with dynamic activation amax.
    /// Per-expert checkpoint amax is not a calibrated static multiplier.
    Nvfp4Dynamic,
}

impl Fp8MoeWeights {
    pub fn is_nvfp4_family(self) -> bool {
        matches!(self, Self::Nvfp4 | Self::Nvfp4Dynamic)
    }

    pub fn requires_bf16_input(self) -> bool {
        match self {
            Self::Nvfp4 | Self::Nvfp4Dynamic | Self::Bf16 => true,
            Self::Fp8 | Self::Mxfp4 | Self::Mxfp8 => false,
        }
    }

    pub fn native_format_unit(self) -> usize {
        cuteafd_core::tp_units::native_format_unit(match self {
            Self::Fp8 => "fp8", Self::Mxfp4 => "mxfp4", Self::Mxfp8 => "mxfp8",
            Self::Nvfp4 | Self::Nvfp4Dynamic => "nvfp4", Self::Bf16 => "bf16",
        })
    }
}

/// How the checkpoint's unchanged FP32 globals enter the NVFP4 arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8MoeScaleConvention {
    Multiplier,
    Divisor,
}

#[derive(Debug, thiserror::Error)]
#[error("NVFP4 package scale convention {package:?} disagrees with checkpoint {checkpoint:?}")]
pub struct Nvfp4ScaleMismatch {
    pub package: Fp8MoeScaleConvention,
    pub checkpoint: Fp8MoeScaleConvention,
}

/// Clamp order and intermediate rounding, independent of projection precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Fp8MoeActivation {
    /// Clamp gate before SiLU, round SiLU to BF16, multiply, then round to BF16.
    SiluBf16Product = 1,
    /// Clamp FP32 SiLU, multiply in FP32, then round once to BF16.
    SiluPostClampFp32Product = 2,
    /// Clamp gate/up before gate * sigmoid(alpha * gate) * (up + beta).
    SwigluOai = 3,
    /// Uncapped-gate sigmoid, tanh softcaps 4/25, route weight before down QDQ.
    Situ = 4,
    /// Ungated two-projection squared ReLU (`relu(up)^2`).
    Relu2 = 5,
    /// Unclamped FP32 SiLU/product; one final BF16 rounding (Ling native FP8).
    SiluFp32Once = 6,
    /// Ungated two-projection tanh-clamped squared ReLU (`clamped_relu2`,
    /// positive finite `swiglu_limit`, MXFP4 W4A8, null-safe `w1`/`s1`).
    ClampedRelu2 = 7,
}

impl Fp8MoeActivation {
    pub const fn is_gated(self) -> bool {
        !matches!(self, Self::Relu2 | Self::ClampedRelu2)
    }

    pub const fn projection_count(self) -> usize {
        if self.is_gated() { 3 } else { 2 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Fp8MoeProjection {
    /// Gate/up round before activation; down rounds before the FP32 route sum.
    Bf16 = 1,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fp8MoeInfo {
    pub hidden: usize,
    pub slice: usize,
    pub experts: usize,
    pub topk: usize,
    pub intermediate: usize,
    pub tp: usize,
    /// Input rows are FP8 K32 wire rows (Spark) rather than BF16 (coordinator).
    pub wire_input: bool,
    /// Input rows are the exact pre-quantized NVFP4 W4A4 activation
    /// (`cuteafd_core::nvfp4_wire_row_bytes`), never BF16 or FP8 K32.
    pub nvfp4_input: bool,
    pub swiglu_limit: f32,
    pub swiglu_alpha: f32,
    pub swiglu_beta: f32,
    pub activation: Fp8MoeActivation,
    pub projection: Fp8MoeProjection,
    pub capacities: Vec<usize>,
    /// The weight format; MXFP4 also supports exact K32 slices.
    pub weights: Fp8MoeWeights,
    pub scale_convention: Fp8MoeScaleConvention,
}

impl Fp8MoeInfo {
    fn from_words(words: [u32; FP8_MOE_INFO_WORDS]) -> Result<Self> {
        let count = words[9] as usize;
        let [version, format, activation, projection] = words[0].to_le_bytes();
        ensure!(version == FP8_MOE_ABI,
            "unsupported FP8 expert package ABI {version}; expected ABI{FP8_MOE_ABI} (re-export package)");
        ensure!(matches!(format, 1 | 2 | 4 | 5 | 6 | 7 | 8)
            && matches!(activation, 1 | 2 | 3 | 4 | 5 | 6 | 7)
            && (activation != 6 || (format == 1 && words[8] == 0))
            && (activation != 7 || format == 2)
            && !(format == 2 && !matches!(activation, 1 | 5 | 7))
            && (activation != 3 || matches!(format, 4 | 8))
            && (matches!(format, 6 | 7) == (activation == 4)) && projection == 1
            && matches!(words[7], 1 | 7 | 8) && (1..=FP8_MOE_MAX_CAPACITIES).contains(&count),
            "unsupported FP8 expert package ABI {words:?}");
        let info = Self {
            hidden: words[1] as usize,
            slice: words[2] as usize,
            experts: words[3] as usize,
            topk: words[4] as usize,
            intermediate: words[5] as usize,
            tp: words[6] as usize,
            wire_input: words[7] == 7,
            nvfp4_input: words[7] == 8,
            swiglu_limit: f32::from_bits(words[8]),
            swiglu_alpha: f32::from_bits(words[10 + FP8_MOE_MAX_CAPACITIES]),
            swiglu_beta: f32::from_bits(words[11 + FP8_MOE_MAX_CAPACITIES]),
            activation: match activation {
                1 => Fp8MoeActivation::SiluBf16Product,
                2 => Fp8MoeActivation::SiluPostClampFp32Product,
                3 => Fp8MoeActivation::SwigluOai,
                4 => Fp8MoeActivation::Situ,
                5 => Fp8MoeActivation::Relu2,
                6 => Fp8MoeActivation::SiluFp32Once,
                7 => Fp8MoeActivation::ClampedRelu2,
                _ => anyhow::bail!("unsupported FP8 expert activation {activation}"),
            },
            projection: Fp8MoeProjection::Bf16,
            capacities: words[10..10 + count].iter().map(|&c| c as usize).collect(),
            scale_convention: if format == 8 { Fp8MoeScaleConvention::Divisor } else { Fp8MoeScaleConvention::Multiplier },
            weights: match format {
                1 => Fp8MoeWeights::Fp8,
                2 => Fp8MoeWeights::Mxfp4,
                4 | 8 => Fp8MoeWeights::Nvfp4,
                5 => Fp8MoeWeights::Bf16,
                6 => Fp8MoeWeights::Mxfp8,
                _ => Fp8MoeWeights::Nvfp4Dynamic,
            },
        };
        // Legacy H128 padding remains valid. Exact native widths follow the
        // same format blocks as the loader; installed recipe checks narrow worlds.
        let exact = |unit: usize| {
            let blocks = info.intermediate / unit;
            info.intermediate % unit == 0 && info.tp > 0 && blocks >= info.tp
                && (info.slice == blocks / info.tp * unit || info.slice == blocks.div_ceil(info.tp) * unit)
        };
        let native_unit = info.weights.native_format_unit();
        let sliced = (info.slice % 128 == 0 && info.slice >= 128
            && (exact(128) || (info.slice * info.tp >= info.intermediate
                && (info.slice - 128) * info.tp < info.intermediate)))
            || exact(native_unit);
        ensure!(info.tp > 0 && sliced && info.hidden > 0 && info.hidden % 128 == 0
            && info.experts > 0 && (1..=16).contains(&info.topk)
            && info.swiglu_limit.is_finite() && info.swiglu_limit >= 0.0
            && info.capacities[0] > 0 && info.capacities.iter().all(|&c| c <= i32::MAX as usize)
            && info.capacities.windows(2).all(|w| w[0] < w[1])
            && (!info.weights.requires_bf16_input() || !info.wire_input)
            && (info.weights != Fp8MoeWeights::Mxfp8 || info.wire_input)
            && (!info.nvfp4_input || info.weights.is_nvfp4_family()),
            "inconsistent FP8 expert package info {info:?}");
        ensure!(info.swiglu_alpha.is_finite() && info.swiglu_beta.is_finite()
            && if info.activation == Fp8MoeActivation::SwigluOai {
                info.swiglu_alpha > 0.0 && info.swiglu_limit > 0.0
            } else if info.activation == Fp8MoeActivation::ClampedRelu2 {
                info.swiglu_alpha == 1.0 && info.swiglu_beta == 0.0 && info.swiglu_limit > 0.0
            } else {
                info.swiglu_alpha == 1.0 && info.swiglu_beta == 0.0
                    && (info.activation != Fp8MoeActivation::Relu2 || info.swiglu_limit == 0.0)
            },
            "inconsistent FP8 expert activation parameters {info:?}");
        Ok(info)
    }

    pub fn validate_scale_convention(&self, checkpoint: Fp8MoeScaleConvention)
        -> std::result::Result<(), Nvfp4ScaleMismatch> {
        if self.scale_convention != checkpoint {
            return Err(Nvfp4ScaleMismatch { package: self.scale_convention, checkpoint });
        }
        Ok(())
    }

    /// Check checkpoint semantics on static metadata before allocating device storage.
    pub fn validate_activation(&self, requested: cuteafd_core::FfnActivation,
        projection: Fp8MoeProjection) -> Result<()> {
        use cuteafd_core::FfnActivation;
        requested.validate().map_err(anyhow::Error::msg)?;
        let (activation, limit, alpha, beta) = match requested {
            FfnActivation::SiluBf16Product { limit } =>
                (Fp8MoeActivation::SiluBf16Product, limit.unwrap_or(0.0), 1.0, 0.0),
            FfnActivation::SiluPostClampFp32Product { limit } =>
                (Fp8MoeActivation::SiluPostClampFp32Product, limit, 1.0, 0.0),
            FfnActivation::SiluFp32Once => (Fp8MoeActivation::SiluFp32Once, 0.0, 1.0, 0.0),
            FfnActivation::SwigluOai { alpha, beta, limit } =>
                (Fp8MoeActivation::SwigluOai, limit, alpha, beta),
            FfnActivation::Situ { beta: 4.0, linear_beta: Some(25.0) } =>
                (Fp8MoeActivation::Situ, 0.0, 1.0, 0.0),
            FfnActivation::Situ { .. } => anyhow::bail!("native SiTU packages require gate/up softcaps 4/25"),
            FfnActivation::Relu2 => (Fp8MoeActivation::Relu2, 0.0, 1.0, 0.0),
            FfnActivation::ClampedRelu2 { limit } => (Fp8MoeActivation::ClampedRelu2, limit, 1.0, 0.0),
        };
        ensure!(self.activation == activation && self.swiglu_limit == limit
            && self.swiglu_alpha == alpha && self.swiglu_beta == beta && self.projection == projection,
            "expert package activation/projection contract disagrees with checkpoint: package {self:?}, requested {requested:?}/{projection:?}");
        Ok(())
    }

    /// Wire row bytes: hidden E4M3 values then hidden/32 UE8M0 scales.
    pub fn wire_row_bytes(&self) -> usize {
        self.hidden + self.hidden / 32
    }

    /// A native mixed endpoint dispatches each layer to its own wire format.
    /// Prequantized NVFP4 rows need the explicit NVFP4 endpoint instead.
    pub fn supports_native_ingress(&self) -> bool {
        !self.nvfp4_input && self.wire_input != self.weights.requires_bf16_input()
    }

    /// Bytes of one input row this package's programs read.
    pub fn input_row_bytes(&self) -> usize {
        if self.nvfp4_input { cuteafd_core::nvfp4_wire_row_bytes(self.hidden) }
        else if self.wire_input { self.wire_row_bytes() } else { self.hidden * 2 }
    }

    /// Required byte alignment of each input row (`8` for 8-byte-aligned
    /// `ClampedRelu2` FP8 K32 wire rows such as Nano `792 B`, else `16`).
    pub fn input_row_align(&self) -> usize {
        if self.wire_input && self.activation == Fp8MoeActivation::ClampedRelu2
            && self.input_row_bytes() % 16 != 0
        {
            8
        } else {
            16
        }
    }

    /// Smallest compiled capacity that holds `rows`.
    pub fn capacity_for(&self, rows: usize) -> Option<usize> {
        self.capacities.iter().copied().find(|&c| c >= rows)
    }

    // Ling's fixed m64 brick and the wide worker share activation byte 6.
    // Only the latter carries a full decode ladder (checked against m1 by
    // check_decode_recipes) and a separate prefill capacity.
    fn validate_implicit_dispatch(&self) -> Result<()> {
        ensure!(self.activation != Fp8MoeActivation::SiluFp32Once
            || (self.capacities.first() == Some(&1)
                && self.capacities.contains(&FP8_MOE_DECODE_ROWS)
                && self.capacities.last().is_some_and(|&m| m > FP8_MOE_DECODE_ROWS)),
            "FP32-once FP8 requires an explicit qualified capacity unless the installed capacities \
             start at m1, include m{FP8_MOE_DECODE_ROWS} and extend beyond decode, got {:?}", self.capacities);
        Ok(())
    }

    fn implicit_capacity_for(&self, rows: usize) -> Result<usize> {
        self.validate_implicit_dispatch()?;
        self.capacity_for(rows).context("FP8 rows exceed installed capacities")
    }

    /// Validate an explicitly selected physical artifact (not nearest).
    pub fn validate_launch_capacity(&self, capacity: usize, rows: usize) -> Result<()> {
        ensure!(rows > 0 && rows <= capacity && self.capacities.contains(&capacity),
            "FP8 explicit capacity {capacity} does not hold {rows} rows or was not installed");
        Ok(())
    }
}

type Launch = unsafe extern "C" fn(*mut c_void, u32, *const *mut c_void, i32, *mut c_void) -> i32;
type LaunchSegments = unsafe extern "C" fn(*mut c_void, *const *mut c_void, i32, *mut c_void) -> i32;
type ReplyLayout = unsafe extern "C" fn(u32, u32, u32, u32, *mut u64, u32) -> i32;
type SegmentInfo = unsafe extern "C" fn(u32, *mut u32, *mut u32, *mut u32) -> i32;
type Destroy = unsafe extern "C" fn(*mut c_void);
type DecodeRecipe = unsafe extern "C" fn(u32, *mut *const std::ffi::c_char) -> i32;
type Scratch = unsafe extern "C" fn(u32, *mut u64) -> i32;
type SetOptions = unsafe extern "C" fn(*mut c_void, u32) -> i32;
type WeightReadGroup = unsafe extern "C" fn(u32, u32, u32, *mut u32, *mut u32) -> i32;
type ArithmeticRoute = unsafe extern "C" fn(u32, u32, u32, *mut u32, *mut u32) -> i32;

/// A traffic bound must never masquerade as an installed kernel tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8MoeTrafficContract {
    ExactGrouping,
    ConservativeRouteUpperBound,
}

impl Fp8MoeTrafficContract {
    fn from_words(group: u32, contract: u32) -> Result<(usize, Self)> {
        ensure!((1..=4096).contains(&group), "invalid FP8 expert weight-read group {group}");
        let contract = match contract {
            1 => Self::ExactGrouping,
            2 if group == 1 => Self::ConservativeRouteUpperBound,
            _ => anyhow::bail!("invalid FP8 expert traffic contract {contract} with group {group}"),
        };
        Ok((group as usize, contract))
    }
}

/// How FP8 expert packages run their large (prefill) row counts
/// (`cuteafd_fp8moe_set_options`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fp8MoePrefill {
    /// The package default: FP8 K32 wire rows W8A8 (block-scaled E4M3 x E4M3
    /// gate/up), BF16 rows W8A16 (exact rows).
    #[default]
    Auto,
    /// The former W8A16 programs (weights widened to `bf16(w * s)`).
    W8a16,
    /// W8A8 for BF16 rows too: quantized to wire rows inside the program.
    W8a8,
}

impl Fp8MoePrefill {
    fn option(self) -> u32 {
        match self {
            Self::Auto => 0,
            Self::W8a16 => 1,
            Self::W8a8 => 2,
        }
    }
}

impl std::str::FromStr for Fp8MoePrefill {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "w8a8" => Ok(Self::W8a8),
            "w8a16" => Ok(Self::W8a16),
            other => anyhow::bail!("FP8 expert prefill is auto, w8a8 or w8a16, not {other:?}"),
        }
    }
}

pub struct Fp8MoeModule {
    // Function addresses and the context are valid only while the library is loaded.
    _library: ModuleLibrary,
    context: NonNull<c_void>,
    info: Fp8MoeInfo,
    scratch: Vec<usize>,
    launch: Launch,
    launch_segments: LaunchSegments,
    launch_core: Launch,
    launch_segments_core: LaunchSegments,
    reply_layout: ReplyLayout,
    segments: Vec<Fp8MoeSegment>,
    destroy: Destroy,
    set_options: Option<SetOptions>,
    weight_read_group: Option<WeightReadGroup>,
    arithmetic_route: Option<ArithmeticRoute>,
    prefill: Fp8MoePrefill,
    _owner_thread: PhantomData<Rc<()>>,
}

/// Allocation metadata from a trusted package's static ABI. Reading this
/// object never calls `cuteafd_fp8moe_create` or initializes CUDA kernels.
#[derive(Debug, Clone)]
pub struct Fp8MoeMetadata {
    pub info: Fp8MoeInfo,
    scratch: Vec<usize>,
    pub segments: Vec<Fp8MoeSegment>,
}

/// One installed wide-stream arithmetic recipe. Only constituent units at
/// least `minimum_rows` may join; grouping cannot promote a decode tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp8MoeSegment {
    pub form: Fp8MoePrefill,
    pub maximum_rows: u32,
    pub minimum_rows: u32,
    pub act_row_bytes: u32,
}

impl Fp8MoeInfo {
    /// The streamed arithmetic of this package's row-addressed programs.
    pub fn segment_arithmetic(&self, act_row_bytes: u32) -> Result<cuteafd_core::spark_executions::SegmentArithmetic> {
        use cuteafd_core::spark_executions::SegmentArithmetic;
        Ok(match self.weights {
            Fp8MoeWeights::Nvfp4 => SegmentArithmetic::Nvfp4A4 { slice: self.slice.try_into()? },
            Fp8MoeWeights::Mxfp8 => SegmentArithmetic::Mxfp8 { act_row_bytes },
            _ => SegmentArithmetic::Stream { act_row_bytes },
        })
    }
}

fn selected_segment_recipe(info: &Fp8MoeInfo, segments: &[Fp8MoeSegment],
    form: Fp8MoePrefill) -> Result<Fp8MoeSegment> {
    info.validate_implicit_dispatch()?;
    segments.iter().find(|segment| segment.form == form).copied()
        .context("package has no selected segmented recipe")
}

/// Reply selection shares the same fail-closed contracts as its producer.
fn reply_capacity(info: &Fp8MoeInfo, segments: &[Fp8MoeSegment], form: Fp8MoePrefill,
    rows: usize, segmented: bool) -> Result<usize> {
    if segmented {
        Ok(selected_segment_recipe(info, segments, form)?.maximum_rows as usize)
    } else {
        info.implicit_capacity_for(rows)
    }
}

fn segment_scratch(info: &Fp8MoeInfo, segments: &[Fp8MoeSegment], rows: u32) -> Result<usize> {
    info.validate_implicit_dispatch()?;
    segments.iter().map(|segment| {
        cuteafd_core::spark_executions::segment_scratch_bytes(info.hidden.try_into()?, info.experts.try_into()?,
            info.topk.try_into()?, info.segment_arithmetic(segment.act_row_bytes)?, rows, segment.maximum_rows)
            .context("invalid segmented scratch extent").and_then(|bytes| Ok(usize::try_from(bytes)?))
    }).collect::<Result<Vec<_>>>()?.into_iter().max().context("package has no segmented stream")
}

/// Exact scratch retained by one execution slot, from the package's static ABI.
/// This query neither initializes CUDA nor allocates device storage.
pub fn fp8_slot_scratch_bytes(package: impl IntoIterator<Item = (usize, usize)>, capacity: usize)
    -> Result<usize> {
    ensure!(capacity > 0, "native slot capacity must be nonzero");
    let mut previous = 0;
    let mut selected = None;
    for (compiled, scratch) in package {
        ensure!(compiled > previous, "native package capacities must be sorted and unique");
        if selected.is_none() && compiled >= capacity { selected = Some(scratch.max(256)); }
        previous = compiled;
    }
    selected.with_context(|| format!("FP8 expert package has no capacity for {capacity} rows"))
}

/// Exact native slot input/routes/output allocation, independent of architecture.
pub fn fp8_slot_io_bytes(hidden: usize, topk: usize, wire_input: bool, bf16_sibling: bool,
    capacity: usize) -> Result<usize> {
    ensure!(hidden > 0 && hidden % 32 == 0 && topk > 0 && capacity > 0,
        "invalid native slot I/O geometry");
    let input = if !wire_input || bf16_sibling { hidden.checked_mul(2) }
        else { hidden.checked_add(hidden / 32) }.context("native slot input overflow")?;
    fp8_slot_io_bytes_for_input(hidden, topk, input, capacity)
}

/// [`fp8_slot_io_bytes`] for an explicit `input` row size (any ingress).
pub fn fp8_slot_io_bytes_for_input(hidden: usize, topk: usize, input: usize, capacity: usize) -> Result<usize> {
    ensure!(hidden > 0 && hidden % 32 == 0 && topk > 0 && capacity > 0 && input > 0,
        "invalid native slot I/O geometry");
    input.checked_add(topk.checked_mul(8).context("native slot routes overflow")?)
        .and_then(|bytes| hidden.checked_mul(2).and_then(|out| bytes.checked_add(out)))
        .and_then(|bytes| bytes.checked_mul(capacity)).context("native slot I/O size overflow")
}

/// The capacities a wave of 1..=[`FP8_MOE_DECODE_ROWS`] rows can run in. Launch takes the
/// first that fits, so that is every one below the limit and the first from there on,
/// however wide. `capacities` ascend (`from_words`).
fn decode_reach(capacities: &[usize]) -> &[usize] {
    let end = capacities.iter().position(|&capacity| capacity >= FP8_MOE_DECODE_ROWS)
        .map_or(capacities.len(), |first| first + 1);
    &capacities[..end]
}

/// Every capacity a decode wave can run in must compute a row as m1 does. With a single
/// one there is nothing to compare: a wide one has no decode recipe, a decode capacity
/// (Ling's fixed m64) must still state its own. The packager's `check_decode_recipes`
/// applies the same rule.
fn check_decode_recipes(capacities: &[usize], mut query: impl FnMut(usize) -> Result<String>) -> Result<()> {
    let reach = decode_reach(capacities);
    let widest = *reach.last().context("FP8 expert package has no capacity")?;
    if reach.len() == 1 && widest > FP8_MOE_DECODE_ROWS { return Ok(()); }
    let recipes = reach.iter().map(|&capacity| {
        let recipe = query(capacity);
        if capacity <= FP8_MOE_DECODE_ROWS { return Ok((capacity, recipe?)); }
        Ok((capacity, recipe.with_context(|| format!("waves of {} to {FP8_MOE_DECODE_ROWS} rows would run in \
            m{capacity}; export m{FP8_MOE_DECODE_ROWS} too", reach[reach.len() - 2] + 1))?))
    }).collect::<Result<Vec<_>>>()?;
    if recipes.len() > 1 {
        crate::ExpertReductionPlan::uniform(&recipes, widest).context("FP8 expert package")?;
    }
    Ok(())
}

impl Fp8MoeMetadata {
    /// Read the same geometry and workspace contract used by `load`, before
    /// any CUDA state, weights or workspaces are allocated.
    ///
    /// # Safety
    /// Only load trusted generated native code whose info/scratch entry
    /// points implement the static package ABI.
    pub unsafe fn read(directory: &Path) -> Result<Self> {
        let path = directory.join(FP8_MOE_LIBRARY);
        // SAFETY: the caller supplies trusted native code; no function or
        // pointer from this library escapes the metadata read.
        let library = unsafe { Library::new(&path) }
            .with_context(|| format!("loading metadata from {}", path.display()))?;
        // SAFETY: the caller's trusted static ABI remains live in `library`.
        unsafe { Self::from_library(&library) }
    }

    /// [`Self::read`] on an authenticated sealed image: the same bytes a
    /// later [`Fp8MoeModule::from_sealed_library`] executes.
    ///
    /// # Safety
    /// The sealed image must implement the static package ABI.
    pub unsafe fn from_sealed_library(library: &SealedLibrary) -> Result<Self> {
        // SAFETY: the caller's trusted static ABI remains live in `library`.
        unsafe { Self::from_library(library.library()) }
    }

    unsafe fn from_library(library: &Library) -> Result<Self> {
        // SAFETY: the trusted package exports the documented static ABI;
        // both functions are called while this library remains live.
        let (query, scratch_bytes) = unsafe {
            (*library.get::<unsafe extern "C" fn(*mut u32, u32) -> i32>(b"cuteafd_fp8moe_info")?,
                *library.get::<Scratch>(b"cuteafd_fp8moe_scratch_bytes")?)
        };
        let mut words = [0u32; FP8_MOE_INFO_WORDS];
        // SAFETY: the query fills at most FP8_MOE_INFO_WORDS live words.
        ensure!(unsafe { query(words.as_mut_ptr(), FP8_MOE_INFO_WORDS as u32) } == 0,
            "FP8 expert package info query failed");
        let mut metadata = Self::from_words_and_scratch(words, |capacity| {
            let mut bytes = 0u64;
            // SAFETY: capacity came from the validated package info and
            // the scratch query writes exactly one live u64.
            ensure!(unsafe { scratch_bytes(capacity as u32, &mut bytes) } == 0,
                "FP8 expert scratch query failed");
            Ok(bytes)
        })?;
        // SAFETY: the query returns one static string of this live library.
        let decode_recipe = unsafe { library.get::<DecodeRecipe>(b"cuteafd_fp8moe_decode_recipe") }
            .context("FP8 expert package states no decode recipes; export it again")?;
        check_decode_recipes(&metadata.info.capacities, |capacity| {
            let mut recipe = std::ptr::null();
            // SAFETY: the query writes one pointer; the string lives as long as `library`.
            ensure!(unsafe { decode_recipe(capacity as u32, &mut recipe) } == 0 && !recipe.is_null(),
                "FP8 expert package states no decode recipe for m{capacity}");
            // SAFETY: as above, NUL-terminated by the generated bridge.
            Ok(unsafe { std::ffi::CStr::from_ptr(recipe) }.to_str()?.to_owned())
        })?;
        // SAFETY: static queries from the trusted library write only supplied scalars.
        let (segment_info, segment_bytes) = unsafe {
            (*library.get::<SegmentInfo>(b"cuteafd_fp8moe_segment_info")?,
             *library.get::<Scratch>(b"cuteafd_fp8moe_segment_scratch_bytes")?)
        };
        for form in [Fp8MoePrefill::Auto, Fp8MoePrefill::W8a16, Fp8MoePrefill::W8a8] {
            let (mut maximum, mut minimum, mut act_row_bytes) = (0, 0, 0);
            // SAFETY: the query writes three live u32 values and performs no GPU work.
            ensure!(unsafe { segment_info(form.option(), &mut maximum, &mut minimum, &mut act_row_bytes) } == 0,
                "FP8 segment info query failed");
            if maximum == 0 { continue; }
            // Refuse a byte-6 segment table before publishing CPU metadata
            // or creating the native module/context.
            metadata.info.validate_implicit_dispatch()?;
            // Wire FP8/MXFP4/MXFP8 streams, or calibrated NVFP4 W4A4 over BF16 rows.
            let stream = match metadata.info.weights {
                Fp8MoeWeights::Fp8 | Fp8MoeWeights::Mxfp4 | Fp8MoeWeights::Mxfp8 => metadata.info.wire_input,
                Fp8MoeWeights::Nvfp4 => !metadata.info.wire_input,
                // Dynamic (Inkling) NVFP4 has no row-addressed program yet.
                Fp8MoeWeights::Bf16 | Fp8MoeWeights::Nvfp4Dynamic => false,
            };
            ensure!(stream && maximum == cuteafd_core::spark_executions::SEGMENT_MAX_ROWS
                && minimum > 0 && minimum <= 4096 && act_row_bytes > 0,
                "invalid segmented stream metadata");
            metadata.segments.push(Fp8MoeSegment { form, maximum_rows: maximum, minimum_rows: minimum, act_row_bytes });
        }
        if !metadata.segments.is_empty() {
            ensure!(metadata.segments.len() == 3, "segmented package must describe every arithmetic form");
            for rows in [1u32, 4096, 5504, cuteafd_core::spark_executions::SEGMENT_MAX_ROWS] {
                let mut bytes = 0u64;
                // SAFETY: the static query writes one live u64; no allocation or CUDA work.
                ensure!(unsafe { segment_bytes(rows, &mut bytes) } == 0,
                    "FP8 segmented scratch query failed");
                ensure!(u64::try_from(metadata.segment_scratch_bytes(rows)?)? == bytes,
                    "FP8 installed segmented scratch disagrees with shared geometry");
            }
        }
        Ok(metadata)
    }

    fn from_words_and_scratch(words: [u32; FP8_MOE_INFO_WORDS], mut query: impl FnMut(usize) -> Result<u64>) -> Result<Self> {
        // Validate exactly the runtime's package contract before querying any
        // workspace extent; this helper does not create CUDA state.
        let info = Fp8MoeInfo::from_words(words)?;
        let scratch = info.capacities.iter().map(|&capacity| {
            usize::try_from(query(capacity)?).context("FP8 expert scratch does not fit this process")
        }).collect::<Result<Vec<_>>>()?;
        Ok(Self { info, scratch, segments: Vec::new() })
    }

    pub fn segment_scratch_bytes(&self, rows: u32) -> Result<usize> {
        segment_scratch(&self.info, &self.segments, rows)
    }

    /// Static `(compiled capacity, scratch bytes)` records for planner/runtime admission.
    pub fn scratch_layout(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.info.capacities.iter().copied().zip(self.scratch.iter().copied())
    }

    /// Scratch for the smallest compiled program holding `rows`.
    pub fn scratch_for(&self, rows: usize) -> Result<usize> {
        let capacity = self.info.capacity_for(rows)
            .with_context(|| format!("FP8 expert package has no capacity for {rows} rows"))?;
        let index = self.info.capacities.iter().position(|&c| c == capacity)
            .context("FP8 expert capacity metadata disagrees")?;
        self.scratch.get(index).copied().context("FP8 expert scratch metadata disagrees")
    }
}

impl Fp8MoeModule {
    /// Loads `directory/libcuteafd_fp8moe.so` and every program on the current device.
    ///
    /// # Safety
    /// Load only trusted generated code with a current CUDA device; keep that
    /// device current for launches and drop, and drain every stream using
    /// the module before dropping it.
    pub unsafe fn load(directory: &Path) -> Result<Self> {
        let path = directory.join(FP8_MOE_LIBRARY);
        let library = Library::new(&path).with_context(|| format!("loading {}", path.display()))?;
        Self::from_module_library(ModuleLibrary::Path(library))
    }

    /// [`Self::load`] from an authenticated sealed image, retained for the
    /// module's lifetime. No pathname is reopened.
    ///
    /// # Safety
    /// Same contract as [`Self::load`].
    pub unsafe fn from_sealed_library(library: SealedLibrary) -> Result<Self> {
        Self::from_module_library(ModuleLibrary::Sealed(library))
    }

    unsafe fn from_module_library(owner: ModuleLibrary) -> Result<Self> {
        let library = owner.get();
        let metadata = Fp8MoeMetadata::from_library(library)?;
        let create = *library.get::<unsafe extern "C" fn(*mut *mut c_void) -> i32>(b"cuteafd_fp8moe_create")?;
        let launch = *library.get::<Launch>(b"cuteafd_fp8moe_launch")?;
        let launch_segments = *library.get::<LaunchSegments>(b"cuteafd_fp8moe_launch_segments")?;
        let launch_core = *library.get::<Launch>(b"cuteafd_fp8moe_launch_core")?;
        let launch_segments_core = *library.get::<LaunchSegments>(b"cuteafd_fp8moe_launch_segments_core")?;
        let reply_layout = *library.get::<ReplyLayout>(b"cuteafd_fp8moe_reply_layout")?;
        let destroy = *library.get::<Destroy>(b"cuteafd_fp8moe_destroy")?;
        // Packages built before the W8A16 fallback forms have no options.
        let set_options = library.get::<SetOptions>(b"cuteafd_fp8moe_set_options").ok().map(|f| *f);
        let weight_read_group = library.get::<WeightReadGroup>(b"cuteafd_fp8moe_weight_read_group").ok().map(|f| *f);
        let arithmetic_route = library.get::<ArithmeticRoute>(b"cuteafd_fp8moe_arithmetic_route").ok().map(|f| *f);
        let Fp8MoeMetadata { info, scratch, segments } = metadata;
        let mut context = std::ptr::null_mut();
        let status = create(&mut context);
        ensure!(status == 0, "FP8 expert package initialization failed with CUDA status {status}");
        let context = NonNull::new(context).context("FP8 expert package returned a null context")?;
        Ok(Self { _library: owner, context, info, scratch, launch, launch_segments, launch_core, launch_segments_core, reply_layout, segments, destroy, set_options,
            weight_read_group, arithmetic_route, prefill: Fp8MoePrefill::Auto, _owner_thread: PhantomData })
    }

    /// Selects the programs large row counts run. A package without the
    /// option runs its single (default) form.
    pub fn set_prefill(&mut self, prefill: Fp8MoePrefill) -> Result<()> {
        let options = prefill.option();
        let Some(set) = self.set_options else {
            ensure!(options == 0, "this FP8 expert package predates the prefill forms; rebuild it");
            return Ok(());
        };
        // SAFETY: the context came from this library's create and is still live.
        let status = unsafe { set(self.context.as_ptr(), options) };
        ensure!(status == 0, "FP8 expert package rejected options {options:#x} ({status})");
        self.prefill = prefill;
        Ok(())
    }

    pub fn info(&self) -> &Fp8MoeInfo {
        &self.info
    }

    /// Static `(compiled capacity, scratch bytes)` records, identical to CPU metadata.
    pub fn scratch_layout(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.info.capacities.iter().copied().zip(self.scratch.iter().copied())
    }

    /// The loaded capacity and selected form's static traffic contract.
    pub fn weight_read_group(&self, rows: usize) -> Result<(usize, Fp8MoeTrafficContract)> {
        let capacity = if rows == 0 { self.info.capacities.last().copied()
            .context("FP8 expert traffic query exceeds installed capacities")? }
            else { self.info.implicit_capacity_for(rows)? };
        self.weight_read_group_for_capacity(capacity, rows)
    }

    pub fn weight_read_group_for_capacity(&self, capacity: usize, rows: usize)
        -> Result<(usize, Fp8MoeTrafficContract)> {
        ensure!(self.info.capacities.contains(&capacity) && rows <= capacity,
            "FP8 expert traffic query names an uninstalled capacity");
        let query = self.weight_read_group.context(
            "FP8 expert package lacks installed traffic metadata; rebuild the package")?;
        let (mut group, mut contract) = (0u32, 0u32);
        // SAFETY: this static function belongs to the live loaded library and
        // writes exactly two live words; it neither touches CUDA nor the context.
        let status = unsafe { query(u32::try_from(capacity)?, self.prefill.option(),
            u32::try_from(rows)?, &mut group, &mut contract) };
        ensure!(status == 0, "FP8 expert weight-read grouping query failed ({status})");
        Fp8MoeTrafficContract::from_words(group, contract)
    }

    /// Arithmetic identity and inclusive interval end of the selected program.
    /// Missing/unknown metadata disables exact packing, not ordinary execution.
    pub fn arithmetic_route_for_capacity(&self, capacity: usize, rows: usize)
        -> Result<Option<(u32, usize)>> {
        ensure!(self.info.capacities.contains(&capacity) && (1..=capacity).contains(&rows),
            "FP8 arithmetic query names an uninstalled row/capacity");
        let Some(query) = self.arithmetic_route else { return Ok(None); };
        let (mut route, mut end) = (0u32, 0u32);
        // SAFETY: static function belongs to the live library and writes two live
        // words without CUDA/context access, exactly like the traffic query.
        let status = unsafe { query(u32::try_from(capacity)?, self.prefill.option(),
            u32::try_from(rows)?, &mut route, &mut end) };
        ensure!(status == 0, "FP8 arithmetic route query failed ({status})");
        ensure!(route <= 3 && (rows..=capacity).contains(&(end as usize)),
            "invalid FP8 arithmetic route interval");
        Ok((route != 0).then_some((route, end as usize)))
    }

    /// Scratch bytes of the program for `capacity`.
    pub fn scratch_bytes(&self, capacity: usize) -> Result<usize> {
        let index = self.info.capacities.iter().position(|&c| c == capacity)
            .with_context(|| format!("FP8 expert package has no capacity {capacity}"))?;
        Ok(self.scratch[index])
    }

    pub fn segment_minimum_rows(&self) -> Option<u32> {
        self.segments.iter().map(|segment| segment.minimum_rows).min()
    }

    pub fn segment_recipe(&self) -> Option<Fp8MoeSegment> {
        selected_segment_recipe(&self.info, &self.segments, self.prefill).ok()
    }

    pub fn segment_scratch_bytes(&self, rows: u32) -> Result<usize> {
        segment_scratch(&self.info, &self.segments, rows)
    }

    /// Whether the selected segmented recipe has an installed compressed-reply
    /// producer (core-only program with a reply layout). MXFP8 segments ship none.
    pub fn segmented_replies(&self) -> bool {
        let Ok(recipe) = selected_segment_recipe(&self.info, &self.segments, self.prefill) else { return false };
        let mut words = [0u64; 4];
        // SAFETY: static package query writes only the supplied four words; no CUDA work.
        let status = unsafe { (self.reply_layout)(recipe.maximum_rows, self.prefill.option(), 1, 1,
            words.as_mut_ptr(), 4) };
        status == 0 && words[0] == 1
    }

    /// # Safety
    /// Input/output are device-readable row-address tables, retained with all
    /// addressed rows and other operands until this stream completes. Tables
    /// must be populated before launch and scratch sized at the admitted sum.
    pub unsafe fn launch_segments(&self, pointers: &[*mut c_void; FP8_MOE_POINTERS], rows: usize,
        stream: *mut c_void) -> Result<()> {
        let recipe = selected_segment_recipe(&self.info, &self.segments, self.prefill)?;
        ensure!(rows > 0 && rows <= recipe.maximum_rows as usize, "segmented rows exceed code extent");
        // SAFETY: caller guarantees ordered, live operands; context belongs to this library.
        let status = unsafe { (self.launch_segments)(self.context.as_ptr(), pointers.as_ptr(),
            i32::try_from(rows)?, stream) };
        ensure!(status == 0, "FP8 segmented launch failed ({status})");
        Ok(())
    }

    /// Existing BF16 route plane and pair-position map inside admitted scratch.
    pub fn reply_sources(&self, scratch: crate::CuteafdDeviceBuffer, rows: usize, segmented: bool)
        -> Result<(crate::CuteafdDeviceBuffer, crate::CuteafdDeviceBuffer)> {
        let capacity = reply_capacity(&self.info, &self.segments, self.prefill, rows, segmented)?;
        let mut words = [0u64; 4];
        // SAFETY: static package query writes only the supplied four words.
        let status = unsafe { (self.reply_layout)(capacity.try_into()?, self.prefill.option(), rows.try_into()?,
            u32::from(segmented), words.as_mut_ptr(), 4) };
        ensure!(status == 0 && words[0] == 1 && rows > 0, "FP8 reply layout query failed ({status})");
        let view = |offset: u64, bytes: usize| -> Result<crate::CuteafdDeviceBuffer> {
            let offset = usize::try_from(offset)?;
            ensure!(!scratch.ptr.is_null() && offset % 16 == 0
                && offset.checked_add(bytes).is_some_and(|end| end <= scratch.bytes),
                "FP8 reply source outside admitted scratch");
            Ok(crate::CuteafdDeviceBuffer { ptr: scratch.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..scratch })
        };
        let pairs = rows.checked_mul(self.info.topk).context("FP8 reply routes overflow")?;
        let expected = pairs.checked_mul(self.info.hidden).and_then(|n| n.checked_mul(2))
            .context("FP8 reply source overflow")?;
        let y_bytes = usize::try_from(words[3])?;
        ensure!(y_bytes >= expected && y_bytes % (self.info.hidden * 2) == 0, "FP8 reply plane extent mismatch");
        Ok((view(words[2], y_bytes)?, view(words[1], pairs.checked_mul(4).context("FP8 reply positions overflow")?)?))
    }

    /// # Safety
    /// As `launch`; the caller consumes the route plane before scratch reuse.
    pub unsafe fn launch_core(&self, pointers: &[*mut c_void; FP8_MOE_POINTERS], rows: usize,
        segmented: bool, stream: *mut c_void) -> Result<()> {
        let status = if segmented {
            let recipe = selected_segment_recipe(&self.info, &self.segments, self.prefill)?;
            ensure!(rows > 0 && rows <= recipe.maximum_rows as usize, "segmented core rows exceed extent");
            // SAFETY: caller retains every operand through the consuming epilogue.
            unsafe { (self.launch_segments_core)(self.context.as_ptr(), pointers.as_ptr(), rows.try_into()?, stream) }
        } else {
            let capacity = self.info.implicit_capacity_for(rows)?;
            ensure!(rows > 0, "FP8 core rows must be positive");
            // SAFETY: same retained operands and capacity contract as the ordinary launch.
            unsafe { (self.launch_core)(self.context.as_ptr(), capacity.try_into()?, pointers.as_ptr(), rows.try_into()?, stream) }
        };
        ensure!(status == 0, "FP8 core launch failed ({status})");
        Ok(())
    }

    /// Runs the smallest program holding `rows`.
    ///
    /// # Safety
    /// Every pointer names live device memory of the documented extent for
    /// `rows` (`scratch` sized for the chosen capacity); `stream` belongs to
    /// the loading device and is drained before any of it is released.
    pub unsafe fn launch(&self, pointers: &[*mut c_void; FP8_MOE_POINTERS], rows: usize, stream: *mut c_void)
        -> Result<()> {
        let capacity = self.info.implicit_capacity_for(rows)?;
        let status = (self.launch)(self.context.as_ptr(), capacity as u32, pointers.as_ptr(), i32::try_from(rows)?,
            stream);
        ensure!(status == 0, "FP8 expert launch ({rows} rows, capacity {capacity}) failed with {status}");
        Ok(())
    }

    /// Launch the caller's preselected physical capacity, independent of live rows.
    ///
    /// # Safety
    /// Same lifetime/stream/device requirements as `launch`; scratch must be
    /// sized for exactly `capacity`, not the nearest capacity for `rows`.
    pub unsafe fn launch_capacity(&self, pointers: &[*mut c_void; FP8_MOE_POINTERS],
        capacity: usize, rows: usize, stream: *mut c_void) -> Result<()> {
        self.info.validate_launch_capacity(capacity, rows)?;
        // SAFETY: checked installed capacity and caller's retained device operands.
        let status = unsafe { (self.launch)(self.context.as_ptr(), capacity.try_into()?, pointers.as_ptr(),
            rows.try_into()?, stream) };
        ensure!(status == 0, "FP8 expert launch ({rows} rows, explicit capacity {capacity}) failed with {status}");
        Ok(())
    }
}

impl Drop for Fp8MoeModule {
    fn drop(&mut self) {
        // SAFETY: the context came from this library's create and is destroyed once.
        unsafe { (self.destroy)(self.context.as_ptr()) }
    }
}

#[cfg(test)]
mod metadata_tests {
    use super::*;

    #[test]
    fn slot_scratch_selects_capacity_and_rejects_invalid_manifests() {
        let package = [(16, 0), (2048, 8192), (4096, 32768)];
        for (rows, bytes) in [(1, 256), (16, 256), (17, 8192), (2048, 8192),
            (2752, 32768), (4096, 32768)] {
            assert_eq!(fp8_slot_scratch_bytes(package, rows).unwrap(), bytes);
        }
        assert!(fp8_slot_scratch_bytes(package, 0).is_err());
        assert!(fp8_slot_scratch_bytes(package, 4097).is_err());
        for package in [vec![], vec![(0, 1)], vec![(16, 1), (16, 2)], vec![(32, 1), (16, 2)]] {
            assert!(fp8_slot_scratch_bytes(package, 1).is_err());
        }
    }

    #[test]
    fn slot_io_matches_retained_buffers_with_checked_arithmetic() {
        for rows in [1, 16, 2048, 2752, 4096] {
            assert_eq!(fp8_slot_io_bytes(4096, 8, true, false, rows).unwrap(),
                rows * (4096 + 128 + 8 * 8 + 4096 * 2));
            for (wire, sibling) in [(false, false), (true, true)] {
                assert_eq!(fp8_slot_io_bytes(4096, 8, wire, sibling, rows).unwrap(),
                    rows * (4096 * 4 + 8 * 8));
            }
        }
        for (hidden, topk, rows) in [(0, 8, 1), (33, 8, 1), (128, 0, 1), (128, 8, 0),
            (128, usize::MAX, 1), (usize::MAX - 31, 8, 1), (128, 8, usize::MAX)] {
            assert!(fp8_slot_io_bytes(hidden, topk, true, false, rows).is_err());
        }
    }

    fn words() -> [u32; FP8_MOE_INFO_WORDS] {
        // ABI 7, MXFP4, pre-SiLU clamp, BF16 projection and input.
        [0x01010207, 6144, 2048, 256, 8, 2048, 1, 1, 0, 2, 16, 4096, 0, 0, 0, 0, 0, 0, 1.0f32.to_bits(), 0]
    }

    #[test]
    fn divisor_storage_is_explicit_and_mismatch_is_typed() {
        let mut w = words();
        w[0] = u32::from(FP8_MOE_ABI) | 8 << 8 | 1 << 16 | 1 << 24;
        let info = Fp8MoeInfo::from_words(w).unwrap();
        assert_eq!(info.weights, Fp8MoeWeights::Nvfp4);
        assert_eq!(info.scale_convention, Fp8MoeScaleConvention::Divisor);
        info.validate_scale_convention(Fp8MoeScaleConvention::Divisor).unwrap();
        let error = info.validate_scale_convention(Fp8MoeScaleConvention::Multiplier).unwrap_err();
        assert_eq!(error.package, Fp8MoeScaleConvention::Divisor);
        // The previous ABI reader allowed only storage IDs 1, 2, 4 and 5.
        // A new raw-divisor package must fail that predicate, not look like ID4.
        let storage = w[0].to_le_bytes()[1];
        assert!(!matches!(storage, 1 | 2 | 4 | 5));
        w[0] = u32::from(FP8_MOE_ABI) | 4 << 8 | 1 << 16 | 1 << 24;
        let multiplier = Fp8MoeInfo::from_words(w).unwrap();
        assert_eq!(multiplier.scale_convention, Fp8MoeScaleConvention::Multiplier);
        assert!(multiplier.validate_scale_convention(Fp8MoeScaleConvention::Divisor).is_err());
    }

    #[test]
    fn activation_contract_is_explicit_and_fail_closed() {
        for format in [1, 2, 4, 5] {
            for activation in [1, 2] {
                let mut w = words();
                w[0] = u32::from(FP8_MOE_ABI) | format << 8 | activation << 16 | 1 << 24;
                w[8] = 7.0f32.to_bits();
                if format == 2 && activation == 2 {
                    assert!(Fp8MoeInfo::from_words(w).is_err());
                    continue;
                }
                let info = Fp8MoeInfo::from_words(w).unwrap();
                let requested = if activation == 1 { cuteafd_core::FfnActivation::SiluBf16Product { limit: Some(7.0) } }
                    else { cuteafd_core::FfnActivation::SiluPostClampFp32Product { limit: 7.0 } };
                info.validate_activation(requested, Fp8MoeProjection::Bf16).unwrap();
                assert!(info.validate_activation(cuteafd_core::FfnActivation::SiluBf16Product { limit: Some(2.0) }, Fp8MoeProjection::Bf16).is_err());
                if activation == 1 {
                    assert!(info.validate_activation(cuteafd_core::FfnActivation::SiluPostClampFp32Product { limit: 7.0 },
                        Fp8MoeProjection::Bf16).is_err());
                }
            }
        }
        for abi in [1, 2, 3, 4, 0x01000105, 0x01030105, 0x02010105, 0x01010305, 0x01010206] {
            let mut w = words();
            w[0] = abi;
            assert!(Fp8MoeMetadata::from_words_and_scratch(w, |_| panic!("invalid contract queried scratch")).is_err());
        }
        for limit in [f32::NAN, f32::INFINITY, -1.0] {
            let mut w = words();
            w[8] = limit.to_bits();
            assert!(Fp8MoeInfo::from_words(w).is_err());
        }
    }

    #[test]
    fn logical_once_activation_does_not_alias_an_installed_fp8_package() {
        use cuteafd_core::FfnActivation;
        let mut w = words();
        w[0] = u32::from(FP8_MOE_ABI) | 1 << 8 | 6 << 16 | 1 << 24;
        w[1..8].copy_from_slice(&[4096, 640, 512, 8, 1280, 2, 1]);
        w[8] = 0;
        w[10] = 1;
        w[11] = 64;
        let info = Fp8MoeInfo::from_words(w).unwrap();
        assert_eq!(info.activation, Fp8MoeActivation::SiluFp32Once);
        info.validate_activation(FfnActivation::SiluFp32Once, Fp8MoeProjection::Bf16).unwrap();
        assert!(info.validate_activation(FfnActivation::SiluBf16Product { limit: None }, Fp8MoeProjection::Bf16).is_err());
        assert!(info.validate_activation(FfnActivation::SiluPostClampFp32Product { limit: 10.0 }, Fp8MoeProjection::Bf16).is_err());
        for rows in 1..=64 { info.validate_launch_capacity(64, rows).unwrap(); }
        for (cap, rows) in [(64, 0), (64, 65), (80, 1), (128, 128)] {
            assert!(info.validate_launch_capacity(cap, rows).is_err());
        }
        for limit in [-0.0f32, 10.0, f32::NAN] {
            let mut bad = w;
            bad[8] = limit.to_bits();
            assert!(Fp8MoeInfo::from_words(bad).is_err());
        }
        for (storage, activation) in [(2, 6), (5, 6), (4, 6), (1, 7)] {
            let mut bad = w;
            bad[0] = u32::from(FP8_MOE_ABI) | storage << 8 | activation << 16 | 1 << 24;
            assert!(Fp8MoeInfo::from_words(bad).is_err());
        }
        // Legacy ABI7 post-clamp byte 2 with zero is not the new typed class.
        w[0] = u32::from(FP8_MOE_ABI) | 1 << 8 | 2 << 16 | 1 << 24;
        let legacy = Fp8MoeInfo::from_words(w).unwrap();
        assert!(legacy.validate_activation(FfnActivation::SiluFp32Once, Fp8MoeProjection::Bf16).is_err());
    }

    #[test]
    fn wide_once_dispatches_decode_prefill_and_merged_replies() {
        let mut w = words();
        w[0] = u32::from(FP8_MOE_ABI) | 1 << 8 | 6 << 16 | 1 << 24;
        w[1..8].copy_from_slice(&[4096, 640, 512, 8, 1280, 2, 7]);
        w[9] = 8;
        w[10..18].copy_from_slice(&[1, 16, 64, 128, 256, 1024, 2752, 4096]);
        let info = Fp8MoeInfo::from_words(w).unwrap();
        let maximum_rows = cuteafd_core::spark_executions::SEGMENT_MAX_ROWS;
        for form in [Fp8MoePrefill::Auto, Fp8MoePrefill::W8a16, Fp8MoePrefill::W8a8] {
            let segments = [Fp8MoeSegment { form, maximum_rows, minimum_rows: 1025, act_row_bytes: 1280 }];
            for (rows, capacity) in [(1, 1), (63, 64), (65, 128), (128, 128), (2752, 2752), (2753, 4096)] {
                assert_eq!(reply_capacity(&info, &segments, form, rows, false).unwrap(), capacity);
            }
            assert!(info.implicit_capacity_for(4097).is_err());
            assert_eq!(reply_capacity(&info, &segments, form, 5504, true).unwrap(), maximum_rows as usize);
            assert!(segment_scratch(&info, &segments, maximum_rows).unwrap() > 0);
        }
        for capacities in [[1, 64, 4096], [16, 128, 4096], [1, 64, 128]] {
            w[9] = 3;
            w[10..13].copy_from_slice(&capacities);
            let info = Fp8MoeInfo::from_words(w).unwrap();
            let message = info.validate_implicit_dispatch().unwrap_err().to_string();
            assert!(message.contains("start at m1, include m128 and extend beyond decode"));
            assert!(message.contains(&format!("{capacities:?}")));
        }
    }

    #[test]
    fn fixed_once_activation_refuses_implicit_direct_segmented_and_reply_selection() {
        let mut w = words();
        w[0] = u32::from(FP8_MOE_ABI) | 1 << 8 | 6 << 16 | 1 << 24;
        w[1..8].copy_from_slice(&[4096, 640, 512, 8, 1280, 2, 7]);
        w[8] = 0;
        w[9] = 2;
        w[10] = 1;
        w[11] = 64;
        let once = Fp8MoeInfo::from_words(w).unwrap();
        let segments = [Fp8MoePrefill::Auto, Fp8MoePrefill::W8a16, Fp8MoePrefill::W8a8].map(|form|
            Fp8MoeSegment { form, maximum_rows: cuteafd_core::spark_executions::SEGMENT_MAX_ROWS,
                minimum_rows: 1, act_row_bytes: 4096 });
        // Metadata parser rejects even otherwise well-formed segment entries.
        assert!(once.validate_implicit_dispatch().is_err());
        for form in segments.map(|segment| segment.form) {
            // Both segmented launch entrypoints share this selection helper.
            assert!(selected_segment_recipe(&once, &segments, form).is_err());
            // Both direct and segmented reply layout requests are fail-closed.
            for segmented in [false, true] {
                assert!(reply_capacity(&once, &segments, form, 1, segmented).is_err());
            }
        }
        assert!(segment_scratch(&once, &segments, 1).is_err());
        // Nearest ordinary/core launches share implicit_capacity_for; the
        // explicitly preselected capacity remains usable for later owners.
        for rows in 1..=64 {
            assert!(once.implicit_capacity_for(rows).is_err());
            once.validate_launch_capacity(64, rows).unwrap();
        }
        // Preserve existing FP8 pre/post-product choices and traffic layout.
        for activation in [1, 2] {
            w[0] = u32::from(FP8_MOE_ABI) | 1 << 8 | activation << 16 | 1 << 24;
            w[8] = 10.0f32.to_bits();
            let control = Fp8MoeInfo::from_words(w).unwrap();
            control.validate_implicit_dispatch().unwrap();
            assert_eq!(control.implicit_capacity_for(1).unwrap(), 1);
            assert_eq!(control.implicit_capacity_for(2).unwrap(), 64);
            for recipe in segments {
                assert_eq!(selected_segment_recipe(&control, &segments, recipe.form).unwrap(), recipe);
                assert_eq!(reply_capacity(&control, &segments, recipe.form, 2, false).unwrap(), 64);
                assert_eq!(reply_capacity(&control, &segments, recipe.form, 2, true).unwrap(),
                    recipe.maximum_rows as usize);
            }
        }
    }

    #[test]
    fn oai_parameters_are_explicit_and_checked_before_workspace() {
        let mut w = words();
        w[0] = u32::from(FP8_MOE_ABI) | 4 << 8 | 3 << 16 | 1 << 24;
        w[8] = 7.0f32.to_bits();
        w[18] = 1.702f32.to_bits();
        w[19] = 1.0f32.to_bits();
        let requested = cuteafd_core::FfnActivation::SwigluOai { alpha: 1.702, beta: 1.0, limit: 7.0 };
        let info = Fp8MoeInfo::from_words(w).unwrap();
        info.validate_activation(requested, Fp8MoeProjection::Bf16).unwrap();
        for (field, value) in [(8, 0.0), (18, 0.0), (18, f32::NAN), (19, f32::INFINITY)] {
            let mut bad = w;
            bad[field] = value.to_bits();
            assert!(Fp8MoeMetadata::from_words_and_scratch(bad, |_| panic!("invalid params queried scratch")).is_err());
        }
        for (field, value) in [(8, 6.0f32), (18, 1.5), (19, 0.0)] {
            let mut other = w;
            other[field] = value.to_bits();
            assert!(Fp8MoeInfo::from_words(other).unwrap().validate_activation(requested, Fp8MoeProjection::Bf16).is_err());
        }
        let mut old = w;
        old[0] = (old[0] & !255) | 6;
        assert!(Fp8MoeMetadata::from_words_and_scratch(old, |_| panic!("old ABI queried scratch")).unwrap_err()
            .to_string().contains("expected ABI7"));
        let mut legacy = words();
        legacy[19] = 1.0f32.to_bits();
        assert!(Fp8MoeInfo::from_words(legacy).is_err());
    }

    #[test]
    fn exact_native_slices_follow_each_formats_balanced_unit_widths() {
        for input in [1, 7] {
            for (tp, width) in [(6, 256), (6, 320), (6, 352), (6, 384),
                (3, 640), (3, 672), (3, 704), (3, 768)] {
                let mut w = words();
                w[2] = width;
                w[3] = 384;
                w[6] = tp;
                w[7] = input;
                assert_eq!(Fp8MoeInfo::from_words(w).unwrap().slice, width as usize);
            }
            for (tp, width) in [(6, 0), (6, 288), (6, 336), (6, 368), (6, 416),
                (3, 656), (3, 688), (3, 736)] {
                let mut w = words();
                w[2] = width;
                w[6] = tp;
                w[7] = input;
                assert!(Fp8MoeMetadata::from_words_and_scratch(w, |_| {
                    panic!("invalid slice must not query workspace")
                }).is_err());
            }
        }
        for format in [1, 4, 5] {
            for (tp, width) in [(6, 320), (6, 352), (3, 672), (3, 704)] {
                let mut w = words();
                w[0] = u32::from(FP8_MOE_ABI) | format << 8 | 1 << 16 | 1 << 24;
                w[2] = width;
                w[6] = tp;
                let unit = cuteafd_core::tp_units::native_format_unit(if format == 4 { "nvfp4" } else { "fp8" });
                let blocks = w[5] / unit as u32;
                let valid = width == blocks / tp * unit as u32 || width == blocks.div_ceil(tp) * unit as u32;
                assert_eq!(Fp8MoeInfo::from_words(w).is_ok(), valid, "format{format} TP{tp} width{width}");
            }
        }
    }

    #[test]
    fn native_metadata_refuses_partial_microscale_slices() {
        for (format, activation, input, width) in [(2, 1, 1, 336), (4, 1, 1, 344),
            (6, 4, 7, 336), (7, 4, 1, 344)] {
            let mut w = words();
            w[0] = u32::from(FP8_MOE_ABI) | format << 8 | activation << 16 | 1 << 24;
            w[2] = width;
            w[6] = 6;
            w[7] = input;
            assert!(Fp8MoeMetadata::from_words_and_scratch(w, |_| panic!("partial native block queried scratch")).is_err(),
                "format{format} width{width}");
        }
    }

    #[test]
    fn metadata_validates_before_querying_workspace_extents() {
        let mut invalid = words();
        invalid[0] = 99;
        let error = Fp8MoeMetadata::from_words_and_scratch(invalid, |_| {
            panic!("invalid ABI must not query a workspace")
        }).unwrap_err();
        assert!(error.to_string().contains("unsupported FP8 expert package ABI"));
    }

    #[test]
    fn metadata_queries_every_program_and_selects_the_smallest_fitting_one() {
        let mut queried = Vec::new();
        let metadata = Fp8MoeMetadata::from_words_and_scratch(words(), |capacity| {
            queried.push(capacity);
            Ok((capacity * 1024) as u64)
        }).unwrap();
        assert_eq!(queried, [16, 4096]);
        assert_eq!(metadata.info.weights, Fp8MoeWeights::Mxfp4);
        assert_eq!(metadata.scratch_for(1).unwrap(), 16 * 1024);
        assert_eq!(metadata.scratch_for(16).unwrap(), 16 * 1024);
        assert_eq!(metadata.scratch_for(17).unwrap(), 4096 * 1024);
        assert_eq!(metadata.scratch_for(4096).unwrap(), 4096 * 1024);
        assert!(metadata.scratch_for(4097).is_err());
    }

    #[test]
    fn every_decode_capacity_must_state_the_recipe_of_m1() {
        let capacities = [1, 16, 80, 128, 256, 4096];
        let mut queried = Vec::new();
        check_decode_recipes(&capacities, |capacity| { queried.push(capacity); Ok("one".into()) }).unwrap();
        assert_eq!(queried, [1, 16, 80, 128], "no decode wave runs wider than m128 here");
        for bad in [16, 80, 128] {
            let error = format!("{:#}", check_decode_recipes(&capacities, |capacity|
                Ok(if capacity == bad { "other" } else { "one" }.into())).unwrap_err());
            assert!(error.contains(&format!("m{bad} computes")), "{error}");
        }
        let error = check_decode_recipes(&capacities, |capacity| {
            ensure!(capacity != 80, "no recipe for m80");
            Ok("one".into())
        }).unwrap_err();
        assert!(error.to_string().contains("m80"));
        check_decode_recipes(&[64], |_| Ok("fixed".into())).unwrap();
        assert!(check_decode_recipes(&[64], |_| anyhow::bail!("silent")).is_err());
        assert!(check_decode_recipes(&[16, 64], |_| Ok("one".into())).is_err(), "no m1");
    }

    #[test]
    fn every_capacity_a_decode_wave_can_run_in_is_compared() {
        // As the packager states them: decode capacities only. The same table is in
        // scripts/tests/test_decode_recipe.py.
        let stated = |capacity: usize| { ensure!(capacity <= 128, "no recipe for m{capacity}"); Ok("one".to_owned()) };
        for accepted in [&[1, 16, 80, 128, 256, 4096][..], &[256, 4096], &[2752], &[4096], &[64], &[1, 128]] {
            check_decode_recipes(accepted, stated).unwrap_or_else(|error| panic!("{accepted:?}: {error:#}"));
        }
        for (refused, first) in [(&[1, 16, 256][..], 17), (&[1, 256], 2), (&[16, 4096], 17)] {
            let error = format!("{:#}", check_decode_recipes(refused, stated).unwrap_err());
            assert!(error.contains(&format!("waves of {first} to 128 rows")) && error.contains("export m128"), "{error}");
        }
        // A wide one that states m1's recipe is as good as m128, another recipe is refused.
        check_decode_recipes(&[1, 16, 256], |_| Ok("one".into())).unwrap();
        let error = format!("{:#}", check_decode_recipes(&[1, 16, 256], |capacity|
            Ok(if capacity == 256 { "other" } else { "one" }.into())).unwrap_err());
        assert!(error.contains("m256 computes"), "{error}");
        assert!(check_decode_recipes(&[], stated).is_err());
    }

    #[test]
    fn metadata_propagates_a_missing_workspace_extent() {
        let error = Fp8MoeMetadata::from_words_and_scratch(words(), |capacity| {
            ensure!(capacity != 4096, "missing prefill workspace extent");
            Ok(0)
        }).unwrap_err();
        assert!(error.to_string().contains("missing prefill workspace extent"));
    }
}

#[cfg(test)]
mod inkling_tests {
    use super::*;
    fn native(format: u32, wire: bool) -> [u32; FP8_MOE_INFO_WORDS] {
        [u32::from(FP8_MOE_ABI) | format << 8 | 4 << 16 | 1 << 24, 4608, 2304, 384, 8, 2304, 1,
            if wire { 7 } else { 1 }, 0, 2, 16, 4096, 0, 0, 0, 0, 0, 0, 1f32.to_bits(), 0]
    }
    #[test]
    fn mixed_native_ingress_tracks_all_storage_input_contracts() {
        let dynamic = Fp8MoeInfo::from_words(native(7, false)).unwrap();
        let mxfp8 = Fp8MoeInfo::from_words(native(6, true)).unwrap();
        assert!([&dynamic, &mxfp8].iter().all(|info| info.supports_native_ingress()));
        for weights in [Fp8MoeWeights::Fp8, Fp8MoeWeights::Mxfp4, Fp8MoeWeights::Mxfp8,
            Fp8MoeWeights::Bf16, Fp8MoeWeights::Nvfp4, Fp8MoeWeights::Nvfp4Dynamic] {
            let mut info = dynamic.clone();
            info.weights = weights;
            info.wire_input = !weights.requires_bf16_input();
            assert!(info.supports_native_ingress(), "{weights:?}");
            info.wire_input = !info.wire_input;
            assert!(!info.supports_native_ingress(), "{weights:?} wrong input");
            info.nvfp4_input = true;
            assert!(!info.supports_native_ingress(), "prequantized rows require explicit endpoint");
        }
        assert!(dynamic.weights.is_nvfp4_family());
        assert!(!mxfp8.weights.is_nvfp4_family());
    }

    #[test]
    fn exact_native_tp4_widths_follow_shared_format_blocks() {
        for (storage, wire) in [(6, true), (7, false), (4, false)] {
            let mut words = native(storage, wire);
            if storage == 4 { words[0] = u32::from(FP8_MOE_ABI) | storage << 8 | 1 << 16 | 1 << 24; }
            words[2] = 576;
            words[6] = 4;
            let info = Fp8MoeInfo::from_words(words).unwrap();
            assert_eq!((info.slice, info.tp), (576, 4));
            for invalid in [575, 577] {
                let mut wrong = words;
                wrong[2] = invalid;
                assert!(Fp8MoeInfo::from_words(wrong).is_err(), "storage{storage} slice{invalid}");
            }
        }
    }

    #[test]
    fn inkling_storage_activation_and_input_are_one_native_contract() {
        for (storage, wire, expected) in [(6, true, Fp8MoeWeights::Mxfp8),
            (7, false, Fp8MoeWeights::Nvfp4Dynamic)] {
            let words = native(storage, wire);
            let info = Fp8MoeInfo::from_words(words).unwrap();
            assert_eq!(info.weights, expected);
            assert_eq!(info.activation, Fp8MoeActivation::Situ);
            info.validate_activation(cuteafd_core::FfnActivation::Situ {
                beta: 4., linear_beta: Some(25.) }, Fp8MoeProjection::Bf16).unwrap();
            for (gate, up) in [(5., Some(25.)), (4., None), (4., Some(20.))] {
                assert!(info.validate_activation(cuteafd_core::FfnActivation::Situ {
                    beta: gate, linear_beta: up }, Fp8MoeProjection::Bf16).is_err());
            }
            let mut wrong = words;
            wrong[7] = if wire { 1 } else { 7 };
            assert!(Fp8MoeInfo::from_words(wrong).is_err());
            for activation in [1, 2, 3] {
                let mut wrong = words;
                wrong[0] = u32::from(FP8_MOE_ABI) | storage << 8 | activation << 16 | 1 << 24;
                assert!(Fp8MoeInfo::from_words(wrong).is_err());
            }
        }
        for storage in [1, 2, 4, 5, 8] {
            assert!(Fp8MoeInfo::from_words(native(storage, false)).is_err());
        }
    }

    #[test]
    fn mxfp4_accepts_relu2_without_gate_or_limit() {
        let mut w = [u32::from(FP8_MOE_ABI) | 2 << 8 | 5 << 16 | 1 << 24, 8192, 672, 256, 8, 4096, 6, 7,
            0, 2, 16, 4096, 0, 0, 0, 0, 0, 0, 1.0f32.to_bits(), 0];
        let info = Fp8MoeInfo::from_words(w).unwrap();
        assert_eq!(info.activation, Fp8MoeActivation::Relu2);
        assert_eq!(info.weights, Fp8MoeWeights::Mxfp4);
        assert_eq!(info.slice, 672);
        info.validate_activation(cuteafd_core::FfnActivation::Relu2, Fp8MoeProjection::Bf16).unwrap();
        assert!(info.validate_activation(cuteafd_core::FfnActivation::SiluBf16Product { limit: None },
            Fp8MoeProjection::Bf16).is_err());
        // Nonzero limits and unsupported non-MXFP4/SiLU combinations are still refused.
        w[8] = 10.0f32.to_bits();
        assert!(Fp8MoeInfo::from_words(w).is_err());
        w[8] = 0;
        w[0] = u32::from(FP8_MOE_ABI) | 2 << 8 | 2 << 16 | 1 << 24;
        assert!(Fp8MoeInfo::from_words(w).is_err());
    }

    #[test]
    fn abi7_supports_seven_and_eight_capacities_including_m128() {
        let mut w = [u32::from(FP8_MOE_ABI) | 6 << 8 | 4 << 16 | 1 << 24, 2304, 1152, 128, 8, 1152, 1, 7,
            0, 7, 1, 16, 80, 128, 256, 1024, 4096, 0, 1.0f32.to_bits(), 0];
        let info = Fp8MoeInfo::from_words(w).unwrap();
        assert_eq!(info.capacities, [1, 16, 80, 128, 256, 1024, 4096]);
        assert_eq!(info.capacity_for(81), Some(128));
        assert_eq!(info.capacity_for(128), Some(128));
        assert_eq!(info.capacity_for(129), Some(256));
        w[9] = 8;
        w[17] = 8192;
        assert_eq!(Fp8MoeInfo::from_words(w).unwrap().capacities.len(), 8);
        w[9] = 9;
        assert!(Fp8MoeInfo::from_words(w).is_err());
    }

    #[test]
    fn mxfp4_clamped_relu2_contract_is_explicit_ungated_and_fail_closed() {
        use cuteafd_core::FfnActivation;
        // Nano (H=768, I=4096, TP1/TP2) and Flash (H=1536, I=7168, TP1/TP2/TP4).
        for (hidden, inter, tp, wire, expected_row, expected_align) in [
            (768u32, 4096u32, 1u32, false, 1536usize, 16usize),
            (768, 4096, 2, true, 792, 8),
            (1536, 7168, 1, false, 3072, 16),
            (1536, 7168, 4, true, 1584, 16),
        ] {
            let w = [
                u32::from(FP8_MOE_ABI) | 2 << 8 | 7 << 16 | 1 << 24,
                hidden, inter / tp, 512, 10, inter, tp, if wire { 7 } else { 1 },
                16.0f32.to_bits(), 7, 1, 16, 80, 128, 256, 1024, 4096, 0,
                1.0f32.to_bits(), 0,
            ];
            let info = Fp8MoeInfo::from_words(w).unwrap();
            assert_eq!(info.weights, Fp8MoeWeights::Mxfp4);
            assert_eq!(info.activation, Fp8MoeActivation::ClampedRelu2);
            assert!(!info.activation.is_gated());
            assert_eq!(info.activation.projection_count(), 2);
            assert_eq!(info.swiglu_limit, 16.0);
            assert_eq!(info.input_row_bytes(), expected_row);
            assert_eq!(info.input_row_align(), expected_align);
            info.validate_activation(FfnActivation::ClampedRelu2 { limit: 16.0 }, Fp8MoeProjection::Bf16).unwrap();
            assert!(info.validate_activation(FfnActivation::ClampedRelu2 { limit: 12.0 }, Fp8MoeProjection::Bf16).is_err());
            assert!(info.validate_activation(FfnActivation::Relu2, Fp8MoeProjection::Bf16).is_err());
            assert!(info.validate_activation(FfnActivation::SiluBf16Product { limit: Some(16.0) }, Fp8MoeProjection::Bf16).is_err());
        }
        // Fail closed on non-MXFP4 storage, non-positive/non-finite limit, or non-neutral alpha/beta.
        let base = [
            u32::from(FP8_MOE_ABI) | 2 << 8 | 7 << 16 | 1 << 24,
            768, 4096, 512, 10, 4096, 1, 7, 16.0f32.to_bits(), 2,
            1, 128, 0, 0, 0, 0, 0, 0, 1.0f32.to_bits(), 0,
        ];
        for storage in [1u32, 4, 5, 6, 7, 8] {
            let mut bad = base;
            bad[0] = u32::from(FP8_MOE_ABI) | storage << 8 | 7 << 16 | 1 << 24;
            assert!(Fp8MoeInfo::from_words(bad).is_err(), "storage {storage} must fail closed");
        }
        for limit in [0.0f32, -16.0, f32::NAN, f32::INFINITY] {
            let mut bad = base;
            bad[8] = limit.to_bits();
            assert!(Fp8MoeInfo::from_words(bad).is_err(), "limit {limit} must fail closed");
        }
        for (field, value) in [(18usize, 2.0f32), (19, 1.0)] {
            let mut bad = base;
            bad[field] = value.to_bits();
            assert!(Fp8MoeInfo::from_words(bad).is_err());
        }
    }
}
