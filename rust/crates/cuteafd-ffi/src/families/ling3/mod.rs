//! Typed FFI bindings, descriptors, and manifest ABI validation for Ling-3.2-flash
//! (`bailing_moe_v3_vl`) Gated MLA (`#503`), shared verbatim by the 9 target MLA layers
//! (7, 15, ..., 71) and NextN MTP layer 72.
//!
//! Contracts enforced fail-closed:
//! - Persistent quantized storage: `w_qkv_a [2176, 4096]` (`E4M3` + `[17, 32]` FP32 scales),
//!   `w_uk [H, 512, 128]` (`E4M3` + `[H, 512, 2]` FP32 scales), and `w_uv [H, 128, 512]`
//!   (`E4M3` + `[H, 128, 8]` FP32 scales) never expand into persistent dense BF16 caches.
//! - Frozen L1b (`#514`) + L8 (`#566`) numerics: `mla_norm_round = "f32"`, `norm_eps = 1e-6`,
//!   `mrope_layout = "video_rope"` (`mrope_section = [8, 12, 12]`, signed `int64` `positions[rows, 3]`),
//!   `rope_pairing = "interleaved"`, `rope_phase_round = "bf16"` (runtime trailing `rope_mscale: f32`
//!   validated finite normal in `[f32::MIN_POSITIVE, 4.0]`; `1.0` bit-identical to unscaled L1b,
//!   YaRN 1M `attention_factor` ~ `1.1386294`), `mla_softmax_scale = "qk_head_dim"` (`192^-0.5`,
//!   never modified by `rope_mscale`), `mla_gate_input = "normed"`, `mla_gate_round = "bf16"`
//!   (`g_logits` BF16 `[rows, H]`).
//! - All 8 KV cache formats (`bf16`, `fp8`, `i8:bf16`, `i8:i8`, `i4:bf16`, `i4:i8`, plus opt-in
//!   BMS `i4m:bf16` / `i4m:i8`): BMS decode strictly capped at `<= 64` rows (refuses `DECODE_ROWS=128`);
//!   rotated BMS (`i4mr*`) refused fail-closed.
//! - Strict `#1562` R1 scalar bounds: `1 <= active_splits <= num_splits` (and `active_splits == 1`
//!   for extend mode), exact operand order/dtypes, and 64-bit (`usize`) pool-scaled extent checks.

use crate::draft_projection::{ProjectionOutput, ProjectionSchedule};
use crate::native_attention::{self, Fp8Projections};
use crate::programs::{Program, ProgramSpec, Programs, Scalar};
use crate::shared::projected_buffers::validate_buffers;
use crate::CuteafdDeviceBuffer as Buffer;
use cuteafd_core::{MlaKvFormat, MlaKvLayout, PhysicalKvLayout};
use std::ffi::c_void;

pub const HIDDEN: usize = 4096;
pub const Q_LORA_RANK: usize = 1536;
pub const KV_LORA_RANK: usize = 512;
pub const QK_NOPE_DIM: usize = 128;
pub const QK_ROPE_DIM: usize = 64;
pub const QK_HEAD_DIM: usize = QK_NOPE_DIM + QK_ROPE_DIM;
pub const V_HEAD_DIM: usize = 128;
pub const LATENT_DIM: usize = KV_LORA_RANK + QK_ROPE_DIM;
pub const QKV_A_STRIDE: usize = 2176;
pub const QKV_A_LOGICAL_STRIDE: usize = Q_LORA_RANK + LATENT_DIM;
pub const QKV_A_SCALE_ROWS: usize = QKV_A_STRIDE / 128;
pub const QKV_A_SCALE_COLS: usize = HIDDEN / 128;
pub const PAGE_ROWS: usize = 64;
pub const BMS_MAX_DECODE_ROWS: usize = 64;
pub const MAX_DECODE_ROWS: usize = 128;
pub const MAX_PREFILL_ROWS: usize = 4096;

/// Ling's native FP8 projection schedule at a row-capacity stage. The decode/verify stages
/// (64, 128) keep the canonical GEMV through their rows. The prefill stage takes the static
/// W8A16 TMA route at every unit size, so a prefill row's bits do not depend on how many rows
/// share its unit (#1023).
pub fn fp8_schedule(capacity: usize) -> ProjectionSchedule {
    if capacity <= MAX_DECODE_ROWS { ProjectionSchedule::RowTiled } else { ProjectionSchedule::Static }
}
pub const MAX_CONTEXT: usize = 2_097_152;
pub const MROPE_SECTION: [u64; 3] = [8, 12, 12];
pub const NORM_EPS: f64 = 1.0e-6;
/// Minimum accepted runtime `rope_mscale` scalar (`2^-126`), rejecting `0.0`, negative, and subnormals.
pub const ROPE_MSCALE_MIN: f32 = f32::MIN_POSITIVE;
/// Maximum accepted runtime `rope_mscale` scalar (caps YaRN cos/sin `attention_scaling`).
pub const ROPE_MSCALE_MAX: f32 = 4.0;
/// Per-16-row BMS block header size in bytes (4 block headers per 64-row page = 1088 bytes).
pub const BMS_HEADER_BYTES: usize = 272;
pub const BMS_PAGE_HEADER_BYTES: usize = (PAGE_ROWS / 16) * BMS_HEADER_BYTES;
pub const BMS_PAGE_VERSION: u64 = 1;
pub const BMS_BLOCK_ROWS: u64 = 16;
pub const BMS_STAGING_CHANNELS: usize = 512;
pub const BMS_STAGING_SLOT_ELEMS: i64 = (PAGE_ROWS * BMS_STAGING_CHANNELS) as i64;
pub const TARGET_MLA_LAYERS: usize = 9;
pub const MTP_LAYER_INDEX: usize = 72;

#[derive(Debug, thiserror::Error)]
pub enum LingMlaError {
    #[error("invalid Ling Gated MLA: {0}")]
    Invalid(&'static str),
    #[error("rotated BMS KV format {0:?} (+RHT_128) is not supported for Ling MLA")]
    UnsupportedRotatedBms(String),
    #[error("Ling BMS MLA decode ({kv_cache}) requires max_rows <= {BMS_MAX_DECODE_ROWS}, got {max_rows}")]
    BmsDecodeRowsExceeded { kv_cache: &'static str, max_rows: usize },
    #[error("Ling dense MLA active_splits={active_splits} invalid for num_splits={num_splits} (extend={extend})")]
    InvalidActiveSplits {
        active_splits: usize,
        num_splits: usize,
        extend: bool,
    },
    #[error("Ling MLA rope_mscale={rope_mscale} invalid (must be finite normal f32 in [{ROPE_MSCALE_MIN:e}, {ROPE_MSCALE_MAX}])")]
    InvalidRopeMscale { rope_mscale: f32 },
    #[error("Ling Gated MLA native projection: {0}")]
    NativeProjection(#[from] native_attention::NativeProjectionError),
    #[error("Ling Gated MLA program: {0}")]
    Program(#[from] anyhow::Error),
}

pub type Result<T> = std::result::Result<T, LingMlaError>;

/// Whether this binding serves one of the 9 target MLA layers or NextN MTP layer 72.
///
/// Both roles reuse the exact same `ling3_*` AOT programs with zero MTP-specific attention cubins;
/// MTP layer 72 always runs full 64-head geometry with independent weight/KV/scratch arenas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LingMlaRole {
    Target,
    MtpLayer72,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LingMlaMode {
    Decode,
    Extend,
}

impl LingMlaMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Extend => "extend",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LingBatchedMode {
    Decode,
    Prefill,
}

impl LingBatchedMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Prefill => "prefill",
        }
    }

    pub const fn compute_warps(self) -> u64 {
        match self {
            Self::Decode => 4,
            Self::Prefill => 8,
        }
    }
}

/// Canonical `kv_cache` string emitted in Ling MLA `PROGRAMS.json` geometry.
pub const fn kv_cache_manifest_str(layout: MlaKvLayout) -> &'static str {
    match layout {
        MlaKvLayout::Bf16 => "bf16",
        MlaKvLayout::Fp8 => "fp8",
        MlaKvLayout::I8 => "i8:bf16",
        MlaKvLayout::I8RopeI8 => "i8:i8",
        MlaKvLayout::I4 => "i4:bf16",
        MlaKvLayout::I4RopeI8 => "i4:i8",
        MlaKvLayout::I4m => "i4m:bf16",
        MlaKvLayout::I4mRopeI8 => "i4m:i8",
    }
}

/// Parse one Ling MLA KV cache mode across all 8 formats, refusing `i4mr*` fail-closed.
pub fn parse_kv_mode(raw: &str) -> Result<MlaKvLayout> {
    let token = raw.trim().to_ascii_lowercase();
    if token.contains("i4mr") {
        return Err(LingMlaError::UnsupportedRotatedBms(raw.to_owned()));
    }
    let parsed: MlaKvFormat = token
        .parse()
        .map_err(|_| LingMlaError::Invalid("unknown Ling MLA kv_cache format"))?;
    MlaKvLayout::resolve_with_bms(parsed)
        .map_err(|_| LingMlaError::Invalid("unsupported Ling MLA kv_cache format"))
}

/// Map a symbol-safe `mla_kv_cache_tag` (`bf16`, `fp8`, `i8`, `i8_i8`, `i4`, `i4_i8`, `i4m`, `i4m_i8`).
pub fn kv_mode_from_tag(tag: &str) -> Result<MlaKvLayout> {
    if tag.to_ascii_lowercase().contains("i4mr") {
        return Err(LingMlaError::UnsupportedRotatedBms(tag.to_owned()));
    }
    match tag {
        "bf16" => Ok(MlaKvLayout::Bf16),
        "fp8" => Ok(MlaKvLayout::Fp8),
        "i8" => Ok(MlaKvLayout::I8),
        "i8_i8" => Ok(MlaKvLayout::I8RopeI8),
        "i4" => Ok(MlaKvLayout::I4),
        "i4_i8" => Ok(MlaKvLayout::I4RopeI8),
        "i4m" => Ok(MlaKvLayout::I4m),
        "i4m_i8" => Ok(MlaKvLayout::I4mRopeI8),
        _ => Err(LingMlaError::Invalid("unknown Ling MLA kv_cache tag")),
    }
}

/// Enforce the repo-wide BMS decode cap (`DECODE_ROWS <= 64`) and non-BMS `64 | 128` cap.
pub fn validate_kv_decode_rows(layout: MlaKvLayout, max_rows: usize) -> Result<()> {
    if layout.is_bms() && max_rows > BMS_MAX_DECODE_ROWS {
        return Err(LingMlaError::BmsDecodeRowsExceeded {
            kv_cache: kv_cache_manifest_str(layout),
            max_rows,
        });
    }
    if !matches!(max_rows, 64 | 128) {
        return Err(LingMlaError::Invalid("Ling MLA decode capacity must be 64 or 128"));
    }
    Ok(())
}

/// Fail-closed validation for the trailing `rope_mscale: f32` scalar on Ling MLA RoPE programs
/// (`rank_norm_pack`, `bms_latent`, `q_absorb_fp8`).
///
/// Requires a finite normal float32 in `[ROPE_MSCALE_MIN, ROPE_MSCALE_MAX]` (`[2^-126, 4.0]`):
/// rejects `0.0`, `-0.0`, negative values, subnormals, `NaN`, `+/-inf`, and values `> 4.0`.
pub fn validate_rope_mscale(rope_mscale: f32) -> Result<()> {
    if !rope_mscale.is_finite() || !(ROPE_MSCALE_MIN..=ROPE_MSCALE_MAX).contains(&rope_mscale) {
        return Err(LingMlaError::InvalidRopeMscale { rope_mscale });
    }
    Ok(())
}

pub const fn kv_page_stride_bytes(layout: MlaKvLayout) -> usize {
    layout.page_bytes(QK_ROPE_DIM, PAGE_ROWS)
}

pub const fn kv_record_bytes(layout: MlaKvLayout) -> usize {
    layout.record_bytes()
}

fn kv_cache_operand_contract(layout: MlaKvLayout) -> (&'static str, String) {
    if layout.is_bms() {
        ("uint8", format!("[pages,{}]", kv_page_stride_bytes(layout)))
    } else if layout == MlaKvLayout::Bf16 {
        ("bfloat16", "[pages,64,576]".into())
    } else {
        ("uint8", format!("[pages,64,{}]", kv_record_bytes(layout)))
    }
}

fn kv_rope_fmt(layout: MlaKvLayout) -> &'static str {
    match layout {
        MlaKvLayout::I8RopeI8 | MlaKvLayout::I4RopeI8 | MlaKvLayout::I4mRopeI8 => "i8",
        _ => "bf16",
    }
}

fn approx_eq(actual: Option<f64>, expected: f64, rel_tol: f64) -> bool {
    actual.is_some_and(|v| (v - expected).abs() <= expected.abs() * rel_tol + 1e-12)
}

fn align1024(v: usize) -> usize {
    v.div_ceil(1024) * 1024
}

fn check_live_rows_ptr(live_rows_ptr: *const u32) -> Result<*mut c_void> {
    if live_rows_ptr.is_null() || live_rows_ptr as usize % 4 != 0 {
        return Err(LingMlaError::Invalid("invalid live_rows_ptr"));
    }
    Ok(live_rows_ptr.cast_mut().cast())
}

fn validate_mrope_geometry(g: &serde_json::Value) -> Result<()> {
    let section_ok = g["mrope_section"]
        .as_array()
        .is_some_and(|arr| arr.len() == 3 && arr.iter().zip(MROPE_SECTION).all(|(a, b)| a.as_u64() == Some(b)));
    if !section_ok {
        return Err(LingMlaError::Invalid("mrope_section must be [8, 12, 12]"));
    }
    Ok(())
}

fn validate_bms_geometry_fields(g: &serde_json::Value, layout: MlaKvLayout, expected_mode: &str) -> Result<()> {
    if !layout.is_bms() {
        return Ok(());
    }
    let page_stride = kv_page_stride_bytes(layout) as u64;
    if g["kv_cache"].as_str() != Some(kv_cache_manifest_str(layout))
        || g["kv_cache_tag"].as_str() != Some(layout.program_tag())
        || g["bms_version"].as_u64() != Some(BMS_PAGE_VERSION)
        || g["kv_bms_page_version"].as_u64() != Some(BMS_PAGE_VERSION)
        || g["page_rows"].as_u64() != Some(PAGE_ROWS as u64)
        || g["record_bytes"].as_u64() != Some(kv_record_bytes(layout) as u64)
        || g["header_bytes"].as_u64() != Some(BMS_HEADER_BYTES as u64)
        || g["page_stride_bytes"].as_u64() != Some(page_stride)
        || g["rope_fmt"].as_str() != Some(kv_rope_fmt(layout))
        || g["mode"].as_str() != Some(expected_mode)
    {
        return Err(LingMlaError::Invalid("BMS manifest geometry mismatch"));
    }
    Ok(())
}

fn validate_pointer_entries(
    entry: &serde_json::Value,
    names: &[&str],
    contract: &[(&str, String, &str)],
) -> Result<()> {
    let pointers = entry["pointers"]
        .as_array()
        .ok_or(LingMlaError::Invalid("pointer metadata missing"))?;
    if pointers.len() != names.len()
        || pointers.len() != contract.len()
        || pointers.iter().zip(names).zip(contract).any(
            |((p, &name), (dtype, shape, role))| {
                p["name"].as_str() != Some(name)
                    || p["dtype"].as_str() != Some(*dtype)
                    || p["shape"].as_str() != Some(shape.as_str())
                    || p["role"].as_str() != Some(*role)
            },
        )
    {
        return Err(LingMlaError::Invalid("pointer dtype, shape, order or role mismatch"));
    }
    Ok(())
}

fn validate_scalar_entries(
    entry: &serde_json::Value,
    expected_op: &str,
    expected_scalars: &[(&str, &str)],
) -> Result<()> {
    let scalars = entry["scalars"]
        .as_array()
        .ok_or(LingMlaError::Invalid("scalar metadata missing"))?;
    if entry["op"].as_str() != Some(expected_op)
        || scalars.len() != expected_scalars.len()
        || scalars
            .iter()
            .zip(expected_scalars)
            .any(|(s, &(name, ty))| s["name"].as_str() != Some(name) || s["type"].as_str() != Some(ty))
    {
        return Err(LingMlaError::Invalid("scalar ABI or op mismatch"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Complete Layer Program Descriptor (Target 9L + MTP Layer 72 Verbatim Reuse)
// ---------------------------------------------------------------------------

/// Static program-name descriptor for one Ling-3.2-flash Gated MLA layer (target or MTP L72).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LingMlaDescriptor {
    pub role: LingMlaRole,
    pub heads: usize,
    pub kv_layout: MlaKvLayout,
    pub decode_rows: usize,
    pub prefill_rows: usize,
    pub max_context: usize,
    pub fused_gate_uv: bool,
}

impl LingMlaDescriptor {
    pub fn new(
        role: LingMlaRole,
        heads: usize,
        kv_layout: MlaKvLayout,
        decode_rows: usize,
        prefill_rows: usize,
        max_context: usize,
        fused_gate_uv: bool,
    ) -> Result<Self> {
        if !matches!(heads, 32 | 64) {
            return Err(LingMlaError::Invalid("Ling MLA heads must be 64 or 32"));
        }
        if role == LingMlaRole::MtpLayer72 && heads != 64 {
            return Err(LingMlaError::Invalid("MTP layer 72 requires full 64-head MLA geometry"));
        }
        validate_kv_decode_rows(kv_layout, decode_rows)?;
        if !(1..=MAX_PREFILL_ROWS).contains(&prefill_rows) {
            return Err(LingMlaError::Invalid("Ling MLA prefill_rows must be in 1..=4096"));
        }
        if !(1..=MAX_CONTEXT).contains(&max_context) {
            return Err(LingMlaError::Invalid("Ling MLA max_context must be in 1..=2097152"));
        }
        Ok(Self {
            role,
            heads,
            kv_layout,
            decode_rows,
            prefill_rows,
            max_context,
            fused_gate_uv,
        })
    }

    pub fn qkv_a_fp8_program(&self, decode: bool, live: bool) -> String {
        let cap = if decode { self.decode_rows } else { self.prefill_rows };
        LingQkvAFp8::program_name(cap, live)
    }

    pub fn rank_norm_pack_program(&self, live: bool) -> String {
        LingMlaRankNormPack::program_name(self.kv_layout, live)
    }

    pub fn bms_latent_program(&self, live: bool) -> Option<String> {
        self.kv_layout.is_bms().then(|| LingMlaBmsLatent::program_name(live))
    }

    pub fn bms_open_write_program(&self) -> Option<String> {
        self.kv_layout
            .is_bms()
            .then(|| LingMlaBmsOpenWrite::program_name(self.kv_layout))
    }

    pub fn bms_seal_program(&self) -> Option<String> {
        self.kv_layout
            .is_bms()
            .then(|| LingMlaBmsSeal::program_name(self.kv_layout))
    }

    pub fn bms_seal_from_program(&self) -> Option<String> {
        self.kv_layout
            .is_bms()
            .then(|| LingMlaBmsSealFromLaunchRows::program_name(self.kv_layout))
    }

    pub fn q_absorb_fp8_program(&self, mode: LingBatchedMode, live: bool) -> Result<String> {
        LingMlaQAbsorbFp8::program_name(self.heads, mode, live)
    }

    pub fn dense_mla_program(&self, mode: LingMlaMode, live: bool) -> Result<String> {
        let cap = match mode {
            LingMlaMode::Decode => self.decode_rows,
            LingMlaMode::Extend => self.prefill_rows,
        };
        LingDenseMla::program_name(self.heads, self.kv_layout, mode, cap, live)
    }

    pub fn output_uv_program(&self, mode: LingBatchedMode, live: bool) -> Result<String> {
        if self.fused_gate_uv {
            LingMlaGateUvFp8::program_name(self.heads, mode, live)
        } else {
            LingMlaUvFp8::program_name(self.heads, mode, live)
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 1: Native Block-128 FP8 Fused qkv_a Projection [2176, 4096]
// ---------------------------------------------------------------------------

/// Native block-128 E4M3 fused `w_qkv_a [2176, 4096]` (`concat(q_a [1536], pad64(kv_a [576]))`)
/// with FP32 scales `[17, 32]`. Zero persistent BF16 weight cache.
pub struct LingQkvAFp8<'a> {
    projections: Fp8Projections<'a>,
    capacity: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct QkvAFp8Batch {
    pub rows: usize,
    pub x: Buffer,
    pub w_qkv_a: Buffer,
    pub s_qkv_a: Buffer,
    pub qkv_a: Buffer,
    pub scratch: Buffer,
}

impl<'a> LingQkvAFp8<'a> {
    pub const WEIGHT_BYTES: usize = QKV_A_STRIDE * HIDDEN;
    pub const SCALE_BYTES: usize = QKV_A_SCALE_ROWS * QKV_A_SCALE_COLS * 4;

    pub fn program_name(capacity: usize, live: bool) -> String {
        let base = native_attention::name_scheduled(
            HIDDEN,
            QKV_A_STRIDE,
            capacity,
            ProjectionOutput::Bf16,
            fp8_schedule(capacity),
        );
        if live { format!("{base}_live") } else { base }
    }

    pub fn load_decode(programs: &'a Programs<'a>, decode_rows: usize) -> Result<Self> {
        let cap = native_attention::decode_capacity(decode_rows)?;
        let mut projections = Fp8Projections::load_decode_base_only(
            programs,
            &[(HIDDEN, QKV_A_STRIDE)],
            cap,
            ProjectionOutput::Bf16,
        )?;
        let _ = projections.bind_live(programs);
        Ok(Self {
            projections,
            capacity: cap,
        })
    }

    pub fn load_prefill(programs: &'a Programs<'a>) -> Result<Self> {
        let projections = Fp8Projections::load_scheduled_base_only(
            programs,
            &[(HIDDEN, QKV_A_STRIDE)],
            MAX_PREFILL_ROWS,
            ProjectionOutput::Bf16,
            fp8_schedule(MAX_PREFILL_ROWS),
        )?;
        Ok(Self {
            projections,
            capacity: MAX_PREFILL_ROWS,
        })
    }

    pub fn scratch_bytes(&self) -> Result<usize> {
        Ok(self.projections.scratch_bytes(HIDDEN, QKV_A_STRIDE)?)
    }

    pub fn has_live(&self) -> bool {
        self.projections.has_live()
    }

    fn validate_batch(&self, b: QkvAFp8Batch, scratch_req: usize) -> Result<()> {
        if b.rows == 0 || b.rows > self.capacity {
            return Err(LingMlaError::Invalid("qkv_a_fp8 rows out of capacity"));
        }
        let items = [
            (b.x, b.rows * HIDDEN * 2),
            (b.w_qkv_a, Self::WEIGHT_BYTES),
            (b.s_qkv_a, Self::SCALE_BYTES),
            (b.qkv_a, b.rows * QKV_A_STRIDE * 2),
            (b.scratch, scratch_req),
        ];
        validate_buffers(&items, &[16, 16, 16, 16, 16], &[3, 4]).map_err(LingMlaError::Invalid)
    }

    /// # Safety
    /// Device buffers must remain live on `stream`'s device through execution/graph replay.
    pub unsafe fn launch(&self, b: QkvAFp8Batch, stream: *mut c_void) -> Result<()> {
        self.validate_batch(b, self.scratch_bytes()?)?;
        unsafe {
            self.projections.launch(
                b.x.ptr.cast_const(),
                b.w_qkv_a.ptr.cast_const(),
                b.s_qkv_a.ptr.cast_const(),
                b.qkv_a,
                b.scratch,
                b.rows,
                HIDDEN,
                QKV_A_STRIDE,
                stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus a non-null `live_rows_ptr` points to a readable 4-byte aligned
    /// device `u32` live through graph replay.
    pub unsafe fn launch_live(
        &self,
        b: QkvAFp8Batch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        self.validate_batch(b, self.scratch_bytes()?)?;
        unsafe {
            self.projections.launch_live(
                b.x.ptr.cast_const(),
                b.w_qkv_a.ptr.cast_const(),
                b.s_qkv_a.ptr.cast_const(),
                b.qkv_a,
                b.scratch,
                b.rows,
                HIDDEN,
                QKV_A_STRIDE,
                live_rows_ptr,
                stream,
            )?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Stage 3a: Rank RMSNorm (F32) + video_rope M-RoPE (BF16 phase) + KV Pack (all 8 modes)
// ---------------------------------------------------------------------------

const RANK_PACK_BASE_PTRS: &[&str] = &[
    "qkv_a",
    "q_norm",
    "kv_norm",
    "slots",
    "positions",
    "inv_freq",
    "q_resid",
    "kv_cache",
];
const RANK_PACK_BASE_ALIGNS: [usize; 8] = [16, 16, 16, 8, 8, 4, 16, 16];

const RANK_PACK_BMS_PTRS: &[&str] = &[
    "qkv_a",
    "q_norm",
    "kv_norm",
    "slots",
    "positions",
    "inv_freq",
    "q_resid",
    "kv_cache",
    "staging",
    "staging_slots",
    "launch_rows",
];
const RANK_PACK_BMS_ALIGNS: [usize; 11] = [16, 16, 16, 8, 8, 4, 16, 16, 16, 4, 16];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankNormPackLayout {
    pub kv_layout: MlaKvLayout,
    pub qkv_a_stride: usize,
    pub capacity: usize,
    pub live_rows: bool,
}

impl RankNormPackLayout {
    pub fn expected_pointers(self) -> Vec<&'static str> {
        let mut ptrs = if self.kv_layout.is_bms() {
            RANK_PACK_BMS_PTRS.to_vec()
        } else {
            RANK_PACK_BASE_PTRS.to_vec()
        };
        if self.live_rows {
            ptrs.push("live_rows_ptr");
        }
        ptrs
    }

    pub fn pointer_contract(self) -> Vec<(&'static str, String, &'static str)> {
        let (cache_dtype, cache_shape) = kv_cache_operand_contract(self.kv_layout);
        let mut out = vec![
            ("bfloat16", format!("[rows,{}]", self.qkv_a_stride), "in"),
            ("bfloat16", "[1536]".into(), "in"),
            ("bfloat16", "[512]".into(), "in"),
            ("int64", "[rows]".into(), "in"),
            ("int64", "[rows,3]".into(), "in"),
            ("float32", "[32]".into(), "in"),
            ("bfloat16", "[rows,1536]".into(), "out"),
            (cache_dtype, cache_shape, "inout"),
        ];
        if self.kv_layout.is_bms() {
            out.extend([
                ("bfloat16", "[staging_slots,64,512]".into(), "inout"),
                ("int32", "[rows]".into(), "in"),
                ("bfloat16", "[rows,512]".into(), "out"),
            ]);
        }
        if self.live_rows {
            out.push(("int32", "[1]".into(), "in"));
        }
        out
    }

    fn validate_non_bms_batch(self, b: RankNormPackBatch) -> Result<[(Buffer, usize); 8]> {
        if self.kv_layout.is_bms() {
            return Err(LingMlaError::Invalid("BMS rank_norm_pack requires launch_bms"));
        }
        if b.rows == 0 || b.rows > self.capacity || b.cache_pages == 0 || b.cache_pages > i32::MAX as usize {
            return Err(LingMlaError::Invalid("rank_norm_pack rows or cache_pages invalid"));
        }
        validate_rope_mscale(b.rope_mscale)?;
        let cache_bytes = b
            .cache_pages
            .checked_mul(kv_page_stride_bytes(self.kv_layout))
            .ok_or(LingMlaError::Invalid("rank_norm_pack cache extent overflow"))?;
        let items = [
            (b.qkv_a, b.rows * self.qkv_a_stride * 2),
            (b.q_norm, Q_LORA_RANK * 2),
            (b.kv_norm, KV_LORA_RANK * 2),
            (b.slots, b.rows * 8),
            (b.positions, b.rows * 3 * 8),
            (b.inv_freq, 32 * 4),
            (b.q_resid, b.rows * Q_LORA_RANK * 2),
            (b.kv_cache, cache_bytes),
        ];
        validate_buffers(&items, &RANK_PACK_BASE_ALIGNS, &[6, 7]).map_err(LingMlaError::Invalid)?;
        Ok(items)
    }

    fn validate_bms_batch(self, b: RankNormPackBmsBatch) -> Result<[(Buffer, usize); 11]> {
        if !self.kv_layout.is_bms() {
            return Err(LingMlaError::Invalid("non-BMS rank_norm_pack cannot use launch_bms"));
        }
        if b.base.rows == 0
            || b.base.rows > self.capacity
            || b.base.cache_pages == 0
            || b.base.cache_pages > i32::MAX as usize
        {
            return Err(LingMlaError::Invalid("BMS rank_norm_pack rows or cache_pages invalid"));
        }
        if (b.launch_rows_stride == 0 || self.live_rows) && b.base.rows > BMS_MAX_DECODE_ROWS {
            return Err(LingMlaError::BmsDecodeRowsExceeded {
                kv_cache: kv_cache_manifest_str(self.kv_layout),
                max_rows: b.base.rows,
            });
        }
        validate_bms_writer_strides(b.staging_slot_stride, b.launch_rows_stride)?;
        validate_rope_mscale(b.base.rope_mscale)?;
        let cache_bytes = b
            .base
            .cache_pages
            .checked_mul(kv_page_stride_bytes(self.kv_layout))
            .ok_or(LingMlaError::Invalid("BMS cache extent overflow"))?;
        let staging_bytes = if b.staging_slot_stride == 0 {
            0
        } else {
            if b.staging_slots_count == 0 {
                return Err(LingMlaError::Invalid("staging_slots_count must be positive"));
            }
            b.staging_slots_count
                .checked_mul((b.staging_slot_stride as usize) * 2)
                .ok_or(LingMlaError::Invalid("BMS staging extent overflow"))?
        };
        let launch_bytes = if b.launch_rows_stride == 0 {
            0
        } else {
            b.base
                .rows
                .checked_mul(BMS_STAGING_CHANNELS * 2)
                .ok_or(LingMlaError::Invalid("BMS launch_rows extent overflow"))?
        };
        let items = [
            (b.base.qkv_a, b.base.rows * self.qkv_a_stride * 2),
            (b.base.q_norm, Q_LORA_RANK * 2),
            (b.base.kv_norm, KV_LORA_RANK * 2),
            (b.base.slots, b.base.rows * 8),
            (b.base.positions, b.base.rows * 3 * 8),
            (b.base.inv_freq, 32 * 4),
            (b.base.q_resid, b.base.rows * Q_LORA_RANK * 2),
            (b.base.kv_cache, cache_bytes),
            (b.staging, staging_bytes),
            (b.staging_slots, b.base.rows * 4),
            (b.launch_rows, launch_bytes),
        ];
        let mut writable = vec![6usize, 7];
        if staging_bytes > 0 {
            writable.push(8);
        }
        if launch_bytes > 0 {
            writable.push(10);
        }
        validate_buffers(&items, &RANK_PACK_BMS_ALIGNS, &writable).map_err(LingMlaError::Invalid)?;
        Ok(items)
    }
}

fn validate_bms_writer_strides(staging_slot_stride: i64, launch_rows_stride: i64) -> Result<()> {
    let staging_ok = staging_slot_stride == 0
        || (staging_slot_stride >= BMS_STAGING_SLOT_ELEMS && staging_slot_stride % 8 == 0);
    let launch_ok = launch_rows_stride == 0 || launch_rows_stride == BMS_STAGING_CHANNELS as i64;
    if !staging_ok || !launch_ok {
        return Err(LingMlaError::Invalid("invalid BMS writer stride scalar"));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub struct RankNormPackBatch {
    pub rows: usize,
    pub cache_pages: usize,
    pub rope_mscale: f32,
    pub qkv_a: Buffer,
    pub q_norm: Buffer,
    pub kv_norm: Buffer,
    pub slots: Buffer,
    pub positions: Buffer,
    pub inv_freq: Buffer,
    pub q_resid: Buffer,
    pub kv_cache: Buffer,
}

#[derive(Debug, Clone, Copy)]
pub struct RankNormPackBmsBatch {
    pub base: RankNormPackBatch,
    pub staging: Buffer,
    pub staging_slots: Buffer,
    pub launch_rows: Buffer,
    pub staging_slots_count: usize,
    pub staging_slot_stride: i64,
    pub launch_rows_stride: i64,
}

fn rank_norm_pack_layout(spec: &ProgramSpec) -> Result<RankNormPackLayout> {
    let rest = spec
        .name
        .strip_prefix("ling3_mla_rank_norm_pack_")
        .ok_or(LingMlaError::Invalid("unknown rank_norm_pack table"))?;
    let (tag, live_rows) = rest.strip_suffix("_live").map_or((rest, false), |s| (s, true));
    let kv_layout = kv_mode_from_tag(tag)?;
    let capacity = spec.capacity_rows as usize;
    if capacity == 0 || capacity > MAX_PREFILL_ROWS {
        return Err(LingMlaError::Invalid("rank_norm_pack capacity out of range"));
    }
    if live_rows && kv_layout.is_bms() && capacity > BMS_MAX_DECODE_ROWS {
        return Err(LingMlaError::BmsDecodeRowsExceeded {
            kv_cache: kv_cache_manifest_str(kv_layout),
            max_rows: capacity,
        });
    }
    if live_rows && capacity > MAX_DECODE_ROWS {
        return Err(LingMlaError::Invalid("live rank_norm_pack capacity exceeds 128"));
    }
    let g = &spec.geometry;
    let qkv_a_stride = g["qkv_a_stride"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| matches!(v, QKV_A_STRIDE | QKV_A_LOGICAL_STRIDE))
        .ok_or(LingMlaError::Invalid("invalid qkv_a_stride"))?;
    validate_mrope_geometry(g)?;
    if g["family"].as_str() != Some("ling3")
        || g["q_lora_rank"].as_u64() != Some(Q_LORA_RANK as u64)
        || g["kv_lora_rank"].as_u64() != Some(KV_LORA_RANK as u64)
        || g["qk_rope_dim"].as_u64() != Some(QK_ROPE_DIM as u64)
        || !approx_eq(g["norm_eps"].as_f64(), NORM_EPS, 1e-6)
        || g["mla_norm_round"].as_str() != Some("f32")
        || g["mrope_layout"].as_str() != Some("video_rope")
        || g["rope_pairing"].as_str() != Some("interleaved")
        || g["rope_phase_round"].as_str() != Some("bf16")
        || g["rope_mscale"].as_str() != Some("runtime_float32")
        || g["kv_cache"].as_str() != Some(kv_cache_manifest_str(kv_layout))
        || g["kv_cache_tag"].as_str() != Some(kv_layout.program_tag())
        || g["record_bytes"].as_u64() != Some(kv_record_bytes(kv_layout) as u64)
        || g["page_rows"].as_u64() != Some(PAGE_ROWS as u64)
        || g["page_stride_bytes"].as_u64() != Some(kv_page_stride_bytes(kv_layout) as u64)
        || g["live_rows"].as_bool().unwrap_or(false) != live_rows
        || !spec.scratch.is_empty()
    {
        return Err(LingMlaError::Invalid("rank_norm_pack geometry mismatch"));
    }
    if kv_layout.is_bms() {
        validate_bms_geometry_fields(g, kv_layout, "rank_norm_pack")?;
        if g["staging_channels"].as_u64() != Some(BMS_STAGING_CHANNELS as u64)
            || g["staging_row_bytes"].as_u64() != Some((BMS_STAGING_CHANNELS * 2) as u64)
            || spec.scalar_kinds != b"illf"
        {
            return Err(LingMlaError::Invalid("BMS rank_norm_pack scalar or staging ABI mismatch"));
        }
    } else if spec.scalar_kinds != b"if" {
        return Err(LingMlaError::Invalid("rank_norm_pack scalar ABI mismatch"));
    }
    let layout = RankNormPackLayout {
        kv_layout,
        qkv_a_stride,
        capacity,
        live_rows,
    };
    let expected_ptrs = layout.expected_pointers();
    if spec.pointers.iter().map(String::as_str).ne(expected_ptrs.iter().copied()) {
        return Err(LingMlaError::Invalid("rank_norm_pack pointer ABI mismatch"));
    }
    Ok(layout)
}

pub fn validate_rank_norm_pack_entry(
    spec: &ProgramSpec,
    entry: &serde_json::Value,
) -> Result<RankNormPackLayout> {
    let layout = rank_norm_pack_layout(spec)?;
    let scalars: &[(&str, &str)] = if layout.kv_layout.is_bms() {
        &[
            ("rows", "int32"),
            ("staging_slot_stride", "int64"),
            ("launch_rows_stride", "int64"),
            ("rope_mscale", "float32"),
        ]
    } else {
        &[("rows", "int32"), ("rope_mscale", "float32")]
    };
    validate_scalar_entries(entry, "mla_rank_norm_pack", scalars)?;
    let names = layout.expected_pointers();
    let contract = layout.pointer_contract();
    validate_pointer_entries(entry, &names, &contract)?;
    Ok(layout)
}

pub struct LingMlaRankNormPack<'a> {
    program: Program<'a>,
    pub layout: RankNormPackLayout,
}

impl<'a> LingMlaRankNormPack<'a> {
    pub fn program_name(kv_layout: MlaKvLayout, live: bool) -> String {
        let suffix = if live { "_live" } else { "" };
        format!("ling3_mla_rank_norm_pack_{}{suffix}", kv_layout.program_tag())
    }

    pub fn bind(programs: &'a Programs<'a>, name: &str) -> Result<Self> {
        let layout = rank_norm_pack_layout(programs.spec(name)?)?;
        let ptrs = layout.expected_pointers();
        Ok(Self {
            program: programs.program(name, &ptrs)?,
            layout,
        })
    }

    /// # Safety
    /// Device buffers must be valid and non-overlapping through execution/graph replay.
    pub unsafe fn launch(&self, b: RankNormPackBatch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(LingMlaError::Invalid("live rank_norm_pack requires launch_live"));
        }
        let items = self.layout.validate_non_bms_batch(b)?;
        unsafe {
            self.program.launch(
                &items.map(|(buf, _)| buf.ptr),
                &[Scalar::I32(b.rows as i32), Scalar::F32(b.rope_mscale)],
                stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` points to a readable 4-byte aligned device `u32`.
    pub unsafe fn launch_live(
        &self,
        b: RankNormPackBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return unsafe { self.launch(b, stream) };
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let items = self.layout.validate_non_bms_batch(b)?;
        let mut ptrs: Vec<*mut c_void> = items.iter().map(|(buf, _)| buf.ptr).collect();
        ptrs.push(live_ptr);
        unsafe {
            self.program.launch(
                &ptrs,
                &[Scalar::I32(b.rows as i32), Scalar::F32(b.rope_mscale)],
                stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// Caller owns BMS open-page scheduling invariants and retains all buffers through replay.
    pub unsafe fn launch_bms(&self, b: RankNormPackBmsBatch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(LingMlaError::Invalid("live BMS rank_norm_pack requires launch_bms_live"));
        }
        let items = self.layout.validate_bms_batch(b)?;
        unsafe {
            self.program.launch(
                &items.map(|(buf, _)| buf.ptr),
                &[
                    Scalar::I32(b.base.rows as i32),
                    Scalar::I64(b.staging_slot_stride),
                    Scalar::I64(b.launch_rows_stride),
                    Scalar::F32(b.base.rope_mscale),
                ],
                stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch_bms`], plus `live_rows_ptr` points to a readable 4-byte aligned device `u32`.
    pub unsafe fn launch_bms_live(
        &self,
        b: RankNormPackBmsBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return unsafe { self.launch_bms(b, stream) };
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let items = self.layout.validate_bms_batch(b)?;
        let mut ptrs: Vec<*mut c_void> = items.iter().map(|(buf, _)| buf.ptr).collect();
        ptrs.push(live_ptr);
        unsafe {
            self.program.launch(
                &ptrs,
                &[
                    Scalar::I32(b.base.rows as i32),
                    Scalar::I64(b.staging_slot_stride),
                    Scalar::I64(b.launch_rows_stride),
                    Scalar::F32(b.base.rope_mscale),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Stage 3b: Split BMS Latent Pre-Pass + Open Write + Staging Seal + Launch-Rows Seal
// ---------------------------------------------------------------------------

const BMS_LATENT_PTRS: &[&str] = &[
    "qkv_a", "q_norm", "kv_norm", "positions", "inv_freq", "q_resid", "latent", "rope",
];
const BMS_LATENT_ALIGNS: [usize; 8] = [16, 16, 16, 8, 4, 16, 16, 16];

const BMS_OPEN_WRITE_PTRS: &[&str] = &[
    "latent", "rope", "cache", "staging", "physical_slots", "staging_slots",
];
const BMS_OPEN_WRITE_ALIGNS: [usize; 6] = [16, 16, 16, 16, 8, 4];

const BMS_SEAL_PTRS: &[&str] = &["staging", "cache", "source_slots", "page_ids"];
const BMS_SEAL_ALIGNS: [usize; 4] = [16, 16, 4, 4];

const BMS_SEAL_FROM_PTRS: &[&str] = &["launch_rows", "cache", "token_starts", "page_ids"];
const BMS_SEAL_FROM_ALIGNS: [usize; 4] = [16, 16, 4, 4];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BmsLatentLayout {
    pub qkv_a_stride: usize,
    pub capacity: usize,
    pub live_rows: bool,
}

impl BmsLatentLayout {
    fn expected_pointers(self) -> Vec<&'static str> {
        let mut ptrs = BMS_LATENT_PTRS.to_vec();
        if self.live_rows {
            ptrs.push("live_rows_ptr");
        }
        ptrs
    }

    fn pointer_contract(self) -> Vec<(&'static str, String, &'static str)> {
        let mut out = vec![
            ("bfloat16", format!("[rows,{}]", self.qkv_a_stride), "in"),
            ("bfloat16", "[1536]".into(), "in"),
            ("bfloat16", "[512]".into(), "in"),
            ("int64", "[rows,3]".into(), "in"),
            ("float32", "[32]".into(), "in"),
            ("bfloat16", "[rows,1536]".into(), "out"),
            ("bfloat16", "[rows,512]".into(), "out"),
            ("bfloat16", "[rows,64]".into(), "out"),
        ];
        if self.live_rows {
            out.push(("int32", "[1]".into(), "in"));
        }
        out
    }

    fn validate_batch(self, b: BmsLatentBatch) -> Result<[(Buffer, usize); 8]> {
        if b.rows == 0 || b.rows > self.capacity {
            return Err(LingMlaError::Invalid("bms_latent rows out of range"));
        }
        if self.live_rows && b.rows > BMS_MAX_DECODE_ROWS {
            return Err(LingMlaError::BmsDecodeRowsExceeded {
                kv_cache: "i4m",
                max_rows: b.rows,
            });
        }
        validate_rope_mscale(b.rope_mscale)?;
        let items = [
            (b.qkv_a, b.rows * self.qkv_a_stride * 2),
            (b.q_norm, Q_LORA_RANK * 2),
            (b.kv_norm, KV_LORA_RANK * 2),
            (b.positions, b.rows * 3 * 8),
            (b.inv_freq, 32 * 4),
            (b.q_resid, b.rows * Q_LORA_RANK * 2),
            (b.latent, b.rows * KV_LORA_RANK * 2),
            (b.rope, b.rows * QK_ROPE_DIM * 2),
        ];
        validate_buffers(&items, &BMS_LATENT_ALIGNS, &[5, 6, 7]).map_err(LingMlaError::Invalid)?;
        Ok(items)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BmsLatentBatch {
    pub rows: usize,
    pub rope_mscale: f32,
    pub qkv_a: Buffer,
    pub q_norm: Buffer,
    pub kv_norm: Buffer,
    pub positions: Buffer,
    pub inv_freq: Buffer,
    pub q_resid: Buffer,
    pub latent: Buffer,
    pub rope: Buffer,
}

fn bms_latent_layout(spec: &ProgramSpec) -> Result<BmsLatentLayout> {
    let live_rows = match spec.name.as_str() {
        "ling3_mla_bms_latent" => false,
        "ling3_mla_bms_latent_live" => true,
        _ => return Err(LingMlaError::Invalid("unknown bms_latent table")),
    };
    let capacity = spec.capacity_rows as usize;
    if capacity == 0 || capacity > MAX_PREFILL_ROWS {
        return Err(LingMlaError::Invalid("bms_latent capacity out of range"));
    }
    if live_rows && capacity > BMS_MAX_DECODE_ROWS {
        return Err(LingMlaError::BmsDecodeRowsExceeded {
            kv_cache: "i4m",
            max_rows: capacity,
        });
    }
    let g = &spec.geometry;
    let qkv_a_stride = g["qkv_a_stride"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| matches!(v, QKV_A_STRIDE | QKV_A_LOGICAL_STRIDE))
        .ok_or(LingMlaError::Invalid("bms_latent qkv_a_stride invalid"))?;
    validate_mrope_geometry(g)?;
    if g["family"].as_str() != Some("ling3")
        || g["q_lora_rank"].as_u64() != Some(Q_LORA_RANK as u64)
        || g["kv_lora_rank"].as_u64() != Some(KV_LORA_RANK as u64)
        || g["qk_rope_dim"].as_u64() != Some(QK_ROPE_DIM as u64)
        || !approx_eq(g["norm_eps"].as_f64(), NORM_EPS, 1e-6)
        || g["mla_norm_round"].as_str() != Some("f32")
        || g["mrope_layout"].as_str() != Some("video_rope")
        || g["rope_pairing"].as_str() != Some("interleaved")
        || g["rope_phase_round"].as_str() != Some("bf16")
        || g["rope_mscale"].as_str() != Some("runtime_float32")
        || g["bms_version"].as_u64() != Some(BMS_PAGE_VERSION)
        || g["kv_bms_page_version"].as_u64() != Some(BMS_PAGE_VERSION)
        || g["page_rows"].as_u64() != Some(PAGE_ROWS as u64)
        || g["mode"].as_str() != Some("latent_prepass")
        || g["live_rows"].as_bool().unwrap_or(false) != live_rows
        || spec.scalar_kinds != b"if"
        || !spec.scratch.is_empty()
    {
        return Err(LingMlaError::Invalid("bms_latent geometry mismatch"));
    }
    let layout = BmsLatentLayout {
        qkv_a_stride,
        capacity,
        live_rows,
    };
    let expected = layout.expected_pointers();
    if spec.pointers.iter().map(String::as_str).ne(expected.iter().copied()) {
        return Err(LingMlaError::Invalid("bms_latent pointer ABI mismatch"));
    }
    Ok(layout)
}

pub fn validate_bms_latent_entry(
    spec: &ProgramSpec,
    entry: &serde_json::Value,
) -> Result<BmsLatentLayout> {
    let layout = bms_latent_layout(spec)?;
    validate_scalar_entries(
        entry,
        "mla_bms_latent",
        &[("rows", "int32"), ("rope_mscale", "float32")],
    )?;
    let names = layout.expected_pointers();
    let contract = layout.pointer_contract();
    validate_pointer_entries(entry, &names, &contract)?;
    Ok(layout)
}

pub struct LingMlaBmsLatent<'a> {
    program: Program<'a>,
    pub layout: BmsLatentLayout,
}

impl<'a> LingMlaBmsLatent<'a> {
    pub fn program_name(live: bool) -> String {
        if live {
            "ling3_mla_bms_latent_live".into()
        } else {
            "ling3_mla_bms_latent".into()
        }
    }

    pub fn bind(programs: &'a Programs<'a>, name: &str) -> Result<Self> {
        let layout = bms_latent_layout(programs.spec(name)?)?;
        let ptrs = layout.expected_pointers();
        Ok(Self {
            program: programs.program(name, &ptrs)?,
            layout,
        })
    }

    /// # Safety
    /// All buffers must remain live on `stream`'s device through execution/replay.
    pub unsafe fn launch(&self, b: BmsLatentBatch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(LingMlaError::Invalid("live bms_latent requires launch_live"));
        }
        let items = self.layout.validate_batch(b)?;
        unsafe {
            self.program.launch(
                &items.map(|(buf, _)| buf.ptr),
                &[Scalar::I32(b.rows as i32), Scalar::F32(b.rope_mscale)],
                stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` points to a readable 4-byte aligned device `u32`.
    pub unsafe fn launch_live(
        &self,
        b: BmsLatentBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return unsafe { self.launch(b, stream) };
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let items = self.layout.validate_batch(b)?;
        let mut ptrs: Vec<*mut c_void> = items.iter().map(|(buf, _)| buf.ptr).collect();
        ptrs.push(live_ptr);
        unsafe {
            self.program.launch(
                &ptrs,
                &[Scalar::I32(b.rows as i32), Scalar::F32(b.rope_mscale)],
                stream,
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BmsHelperLayout {
    pub kv_layout: MlaKvLayout,
    pub capacity: usize,
}

fn validate_bms_helper_common(
    spec: &ProgramSpec,
    prefix: &str,
    expected_mode: &str,
    expected_ptrs: &[&str],
    expected_scalars: &[u8],
) -> Result<BmsHelperLayout> {
    let tag = spec
        .name
        .strip_prefix(prefix)
        .ok_or(LingMlaError::Invalid("unknown BMS helper table"))?;
    let kv_layout = kv_mode_from_tag(tag)?;
    if !kv_layout.is_bms() {
        return Err(LingMlaError::Invalid("BMS helper requires i4m or i4m:i8"));
    }
    let g = &spec.geometry;
    validate_bms_geometry_fields(g, kv_layout, expected_mode)?;
    if g["family"].as_str() != Some("ling3")
        || g["block_rows"].as_u64() != Some(BMS_BLOCK_ROWS)
        || g["staging_channels"].as_u64() != Some(BMS_STAGING_CHANNELS as u64)
        || g["staging_row_bytes"].as_u64() != Some((BMS_STAGING_CHANNELS * 2) as u64)
        || spec.scalar_kinds != expected_scalars
        || !spec.scratch.is_empty()
        || spec.pointers.iter().map(String::as_str).ne(expected_ptrs.iter().copied())
    {
        return Err(LingMlaError::Invalid("BMS helper geometry or ABI mismatch"));
    }
    Ok(BmsHelperLayout {
        kv_layout,
        capacity: spec.capacity_rows as usize,
    })
}

pub fn validate_bms_open_write_entry(
    spec: &ProgramSpec,
    entry: &serde_json::Value,
) -> Result<BmsHelperLayout> {
    let layout = validate_bms_helper_common(
        spec,
        "ling3_mla_bms_open_write_",
        "open_write",
        BMS_OPEN_WRITE_PTRS,
        b"lli",
    )?;
    validate_scalar_entries(
        entry,
        "mla_bms_open_write",
        &[
            ("staging_slot_stride", "int64"),
            ("num_pages", "int64"),
            ("rows", "int32"),
        ],
    )?;
    let page_shape = format!("[pages,{}]", kv_page_stride_bytes(layout.kv_layout));
    let contract = [
        ("bfloat16", "[rows,512]".into(), "in"),
        ("bfloat16", "[rows,64]".into(), "in"),
        ("uint8", page_shape, "inout"),
        ("bfloat16", "[staging_slots,64,512]".into(), "inout"),
        ("int64", "[rows]".into(), "in"),
        ("int32", "[rows]".into(), "in"),
    ];
    validate_pointer_entries(entry, BMS_OPEN_WRITE_PTRS, &contract)?;
    Ok(layout)
}

pub fn validate_bms_seal_entry(
    spec: &ProgramSpec,
    entry: &serde_json::Value,
) -> Result<BmsHelperLayout> {
    let layout = validate_bms_helper_common(
        spec,
        "ling3_mla_bms_seal_",
        "staging",
        BMS_SEAL_PTRS,
        b"lli",
    )?;
    validate_scalar_entries(
        entry,
        "mla_bms_seal",
        &[
            ("staging_slot_stride", "int64"),
            ("num_pages", "int64"),
            ("count", "int32"),
        ],
    )?;
    let page_shape = format!("[pages,{}]", kv_page_stride_bytes(layout.kv_layout));
    let contract = [
        ("bfloat16", "[staging_slots,64,512]".into(), "in"),
        ("uint8", page_shape, "inout"),
        ("int32", "[count]".into(), "in"),
        ("int32", "[count]".into(), "in"),
    ];
    validate_pointer_entries(entry, BMS_SEAL_PTRS, &contract)?;
    Ok(layout)
}

pub fn validate_bms_seal_from_entry(
    spec: &ProgramSpec,
    entry: &serde_json::Value,
) -> Result<BmsHelperLayout> {
    let layout = validate_bms_helper_common(
        spec,
        "ling3_mla_bms_seal_from_",
        "launch_rows",
        BMS_SEAL_FROM_PTRS,
        b"li",
    )?;
    validate_scalar_entries(
        entry,
        "mla_bms_seal_from",
        &[("num_pages", "int64"), ("count", "int32")],
    )?;
    let page_shape = format!("[pages,{}]", kv_page_stride_bytes(layout.kv_layout));
    let contract = [
        ("bfloat16", "[rows,512]".into(), "in"),
        ("uint8", page_shape, "inout"),
        ("int32", "[count]".into(), "in"),
        ("int32", "[count]".into(), "in"),
    ];
    validate_pointer_entries(entry, BMS_SEAL_FROM_PTRS, &contract)?;
    Ok(layout)
}

#[derive(Debug, Clone, Copy)]
pub struct BmsOpenWriteBatch {
    pub rows: usize,
    pub num_pages: usize,
    pub staging_slots_count: usize,
    pub staging_slot_stride: i64,
    pub latent: Buffer,
    pub rope: Buffer,
    pub cache: Buffer,
    pub staging: Buffer,
    pub physical_slots: Buffer,
    pub staging_slots: Buffer,
}

pub struct LingMlaBmsOpenWrite<'a> {
    program: Program<'a>,
    pub layout: BmsHelperLayout,
}

impl<'a> LingMlaBmsOpenWrite<'a> {
    pub fn program_name(kv_layout: MlaKvLayout) -> String {
        format!("ling3_mla_bms_open_write_{}", kv_layout.program_tag())
    }

    pub fn bind(programs: &'a Programs<'a>, name: &str) -> Result<Self> {
        let layout = validate_bms_helper_common(
            programs.spec(name)?,
            "ling3_mla_bms_open_write_",
            "open_write",
            BMS_OPEN_WRITE_PTRS,
            b"lli",
        )?;
        Ok(Self {
            program: programs.program(name, BMS_OPEN_WRITE_PTRS)?,
            layout,
        })
    }

    fn validate_batch(&self, b: BmsOpenWriteBatch) -> Result<[(Buffer, usize); 6]> {
        if b.rows > self.layout.capacity
            || b.rows > i32::MAX as usize
            || b.num_pages > i32::MAX as usize
        {
            return Err(LingMlaError::Invalid("bms_open_write rows or num_pages overflow"));
        }
        validate_bms_writer_strides(b.staging_slot_stride, 0)?;
        let cache_bytes = b
            .num_pages
            .checked_mul(kv_page_stride_bytes(self.layout.kv_layout))
            .ok_or(LingMlaError::Invalid("bms_open_write cache overflow"))?;
        let staging_bytes = if b.staging_slot_stride == 0 {
            0
        } else {
            b.staging_slots_count
                .checked_mul((b.staging_slot_stride as usize) * 2)
                .ok_or(LingMlaError::Invalid("bms_open_write staging overflow"))?
        };
        let items = [
            (b.latent, b.rows * KV_LORA_RANK * 2),
            (b.rope, b.rows * QK_ROPE_DIM * 2),
            (b.cache, cache_bytes),
            (b.staging, staging_bytes),
            (b.physical_slots, b.rows * 8),
            (b.staging_slots, b.rows * 4),
        ];
        let writable: &[usize] = if staging_bytes > 0 { &[2, 3] } else { &[2] };
        validate_buffers(&items, &BMS_OPEN_WRITE_ALIGNS, writable).map_err(LingMlaError::Invalid)?;
        Ok(items)
    }

    /// # Safety
    /// Caller owns BMS open-page scheduling invariants (at most one page per active staging slot).
    pub unsafe fn launch(&self, b: BmsOpenWriteBatch, stream: *mut c_void) -> Result<()> {
        let items = self.validate_batch(b)?;
        unsafe {
            self.program.launch(
                &items.map(|(buf, _)| buf.ptr),
                &[
                    Scalar::I64(b.staging_slot_stride),
                    Scalar::I64(b.num_pages as i64),
                    Scalar::I32(b.rows as i32),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BmsSealBatch {
    pub count: usize,
    pub num_pages: usize,
    pub staging_slots_count: usize,
    pub staging_slot_stride: i64,
    pub staging: Buffer,
    pub cache: Buffer,
    pub source_slots: Buffer,
    pub page_ids: Buffer,
}

pub struct LingMlaBmsSeal<'a> {
    program: Program<'a>,
    pub layout: BmsHelperLayout,
}

impl<'a> LingMlaBmsSeal<'a> {
    pub fn program_name(kv_layout: MlaKvLayout) -> String {
        format!("ling3_mla_bms_seal_{}", kv_layout.program_tag())
    }

    pub fn bind(programs: &'a Programs<'a>, name: &str) -> Result<Self> {
        let layout = validate_bms_helper_common(
            programs.spec(name)?,
            "ling3_mla_bms_seal_",
            "staging",
            BMS_SEAL_PTRS,
            b"lli",
        )?;
        Ok(Self {
            program: programs.program(name, BMS_SEAL_PTRS)?,
            layout,
        })
    }

    fn validate_batch(&self, b: BmsSealBatch) -> Result<[(Buffer, usize); 4]> {
        if b.count > self.layout.capacity
            || b.count > i32::MAX as usize
            || b.num_pages > i32::MAX as usize
        {
            return Err(LingMlaError::Invalid("bms_seal count or num_pages overflow"));
        }
        let stride_ok = (b.count == 0 && b.staging_slot_stride == 0)
            || (b.staging_slot_stride >= BMS_STAGING_SLOT_ELEMS && b.staging_slot_stride % 8 == 0);
        if !stride_ok {
            return Err(LingMlaError::Invalid("bms_seal staging_slot_stride invalid"));
        }
        let cache_bytes = b
            .num_pages
            .checked_mul(kv_page_stride_bytes(self.layout.kv_layout))
            .ok_or(LingMlaError::Invalid("bms_seal cache overflow"))?;
        let staging_bytes = if b.count == 0 {
            0
        } else {
            b.staging_slots_count
                .checked_mul((b.staging_slot_stride as usize) * 2)
                .ok_or(LingMlaError::Invalid("bms_seal staging overflow"))?
        };
        let items = [
            (b.staging, staging_bytes),
            (b.cache, cache_bytes),
            (b.source_slots, b.count * 4),
            (b.page_ids, b.count * 4),
        ];
        validate_buffers(&items, &BMS_SEAL_ALIGNS, &[1]).map_err(LingMlaError::Invalid)?;
        Ok(items)
    }

    /// # Safety
    /// Caller guarantees valid staging slots/page IDs and retains buffers through stream drain.
    pub unsafe fn launch(&self, b: BmsSealBatch, stream: *mut c_void) -> Result<()> {
        let items = self.validate_batch(b)?;
        unsafe {
            self.program.launch(
                &items.map(|(buf, _)| buf.ptr),
                &[
                    Scalar::I64(b.staging_slot_stride),
                    Scalar::I64(b.num_pages as i64),
                    Scalar::I32(b.count as i32),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BmsSealFromBatch {
    pub count: usize,
    pub num_pages: usize,
    pub launch_rows_count: usize,
    pub launch_rows: Buffer,
    pub cache: Buffer,
    pub token_starts: Buffer,
    pub page_ids: Buffer,
}

pub struct LingMlaBmsSealFromLaunchRows<'a> {
    program: Program<'a>,
    pub layout: BmsHelperLayout,
}

impl<'a> LingMlaBmsSealFromLaunchRows<'a> {
    pub fn program_name(kv_layout: MlaKvLayout) -> String {
        format!("ling3_mla_bms_seal_from_{}", kv_layout.program_tag())
    }

    pub fn bind(programs: &'a Programs<'a>, name: &str) -> Result<Self> {
        let layout = validate_bms_helper_common(
            programs.spec(name)?,
            "ling3_mla_bms_seal_from_",
            "launch_rows",
            BMS_SEAL_FROM_PTRS,
            b"li",
        )?;
        Ok(Self {
            program: programs.program(name, BMS_SEAL_FROM_PTRS)?,
            layout,
        })
    }

    fn validate_batch(&self, b: BmsSealFromBatch) -> Result<[(Buffer, usize); 4]> {
        if b.count > self.layout.capacity
            || b.launch_rows_count > self.layout.capacity
            || b.count > i32::MAX as usize
            || b.num_pages > i32::MAX as usize
        {
            return Err(LingMlaError::Invalid(
                "bms_seal_from count, launch_rows_count, or num_pages overflow",
            ));
        }
        if b.count > 0 && b.launch_rows_count < PAGE_ROWS {
            return Err(LingMlaError::Invalid("bms_seal_from requires >= 64 launch_rows"));
        }
        let cache_bytes = b
            .num_pages
            .checked_mul(kv_page_stride_bytes(self.layout.kv_layout))
            .ok_or(LingMlaError::Invalid("bms_seal_from cache overflow"))?;
        let launch_bytes = b
            .launch_rows_count
            .checked_mul(BMS_STAGING_CHANNELS * 2)
            .ok_or(LingMlaError::Invalid("bms_seal_from launch_rows overflow"))?;
        let items = [
            (b.launch_rows, launch_bytes),
            (b.cache, cache_bytes),
            (b.token_starts, b.count * 4),
            (b.page_ids, b.count * 4),
        ];
        validate_buffers(&items, &BMS_SEAL_FROM_ALIGNS, &[1]).map_err(LingMlaError::Invalid)?;
        Ok(items)
    }

    /// # Safety
    /// For every non-negative `token_starts[i]`, caller guarantees `token_starts[i] + 64 <= launch_rows_count`.
    pub unsafe fn launch(&self, b: BmsSealFromBatch, stream: *mut c_void) -> Result<()> {
        let items = self.validate_batch(b)?;
        unsafe {
            self.program.launch(
                &items.map(|(buf, _)| buf.ptr),
                &[Scalar::I64(b.num_pages as i64), Scalar::I32(b.count as i32)],
                stream,
            )?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Stage 5: Native FP8 Q-Absorb (w_uk E4M3) + video_rope Query Tail
// ---------------------------------------------------------------------------

const Q_ABSORB_PTRS: &[&str] = &["q_raw", "w_uk", "s_uk", "positions", "inv_freq", "query"];
const Q_ABSORB_ALIGNS: [usize; 6] = [16, 16, 4, 8, 4, 16];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QAbsorbFp8Layout {
    pub heads: usize,
    pub mode: LingBatchedMode,
    pub capacity: usize,
    pub live_rows: bool,
}

impl QAbsorbFp8Layout {
    fn expected_pointers(self) -> Vec<&'static str> {
        let mut ptrs = Q_ABSORB_PTRS.to_vec();
        if self.live_rows {
            ptrs.push("live_rows_ptr");
        }
        ptrs
    }

    fn pointer_contract(self) -> Vec<(&'static str, String, &'static str)> {
        let h = self.heads;
        let mut out = vec![
            ("bfloat16", format!("[rows,{h},192]"), "in"),
            ("uint8", format!("[{h},512,128]"), "in"),
            ("float32", format!("[{h},512,2]"), "in"),
            ("int64", "[rows,3]".into(), "in"),
            ("float32", "[32]".into(), "in"),
            ("bfloat16", format!("[rows,{h},576]"), "out"),
        ];
        if self.live_rows {
            out.push(("int32", "[1]".into(), "in"));
        }
        out
    }

    fn validate_batch(self, b: QAbsorbFp8Batch) -> Result<[(Buffer, usize); 6]> {
        if b.rows == 0 || b.rows > self.capacity {
            return Err(LingMlaError::Invalid("q_absorb_fp8 rows out of capacity"));
        }
        validate_rope_mscale(b.rope_mscale)?;
        let h = self.heads;
        let items = [
            (b.q_raw, b.rows * h * QK_HEAD_DIM * 2),
            (b.w_uk, h * KV_LORA_RANK * QK_NOPE_DIM),
            (b.s_uk, h * KV_LORA_RANK * 2 * 4),
            (b.positions, b.rows * 3 * 8),
            (b.inv_freq, 32 * 4),
            (b.query, b.rows * h * LATENT_DIM * 2),
        ];
        validate_buffers(&items, &Q_ABSORB_ALIGNS, &[5]).map_err(LingMlaError::Invalid)?;
        Ok(items)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct QAbsorbFp8Batch {
    pub rows: usize,
    pub rope_mscale: f32,
    pub q_raw: Buffer,
    pub w_uk: Buffer,
    pub s_uk: Buffer,
    pub positions: Buffer,
    pub inv_freq: Buffer,
    pub query: Buffer,
}

fn parse_batched_stem(name: &str, prefix: &str) -> Result<(usize, LingBatchedMode, bool)> {
    let rest = name
        .strip_prefix(prefix)
        .ok_or(LingMlaError::Invalid("unknown batched FP8 MLA table"))?;
    let (rest, live_rows) = rest.strip_suffix("_live").map_or((rest, false), |s| (s, true));
    let (h_part, mode_str) = rest
        .rsplit_once('_')
        .ok_or(LingMlaError::Invalid("malformed batched FP8 MLA suffix"))?;
    let heads: usize = h_part
        .strip_prefix('h')
        .and_then(|s| s.parse().ok())
        .filter(|&h| matches!(h, 32 | 64))
        .ok_or(LingMlaError::Invalid("batched FP8 MLA heads must be 64 or 32"))?;
    let mode = match mode_str {
        "decode" => LingBatchedMode::Decode,
        "prefill" => LingBatchedMode::Prefill,
        _ => return Err(LingMlaError::Invalid("batched FP8 MLA mode must be decode or prefill")),
    };
    if live_rows && mode != LingBatchedMode::Decode {
        return Err(LingMlaError::Invalid("live_rows only applies to decode batched FP8 MLA"));
    }
    Ok((heads, mode, live_rows))
}

fn q_absorb_fp8_layout(spec: &ProgramSpec) -> Result<QAbsorbFp8Layout> {
    let (heads, mode, live_rows) = parse_batched_stem(&spec.name, "ling3_mla_q_absorb_fp8_")?;
    let capacity = spec.capacity_rows as usize;
    let valid_cap = match mode {
        LingBatchedMode::Decode => matches!(capacity, 64 | 128),
        LingBatchedMode::Prefill => (1..=MAX_PREFILL_ROWS).contains(&capacity),
    };
    if !valid_cap {
        return Err(LingMlaError::Invalid("q_absorb_fp8 capacity mismatch"));
    }
    let g = &spec.geometry;
    validate_mrope_geometry(g)?;
    if g["family"].as_str() != Some("ling3")
        || g["heads"].as_u64() != Some(heads as u64)
        || g["qk_nope_dim"].as_u64() != Some(QK_NOPE_DIM as u64)
        || g["qk_rope_dim"].as_u64() != Some(QK_ROPE_DIM as u64)
        || g["kv_lora_rank"].as_u64() != Some(KV_LORA_RANK as u64)
        || g["mode"].as_str() != Some(mode.as_str())
        || g["compute_warps"].as_u64() != Some(mode.compute_warps())
        || g["weight_dtype"].as_str() != Some("fp8")
        || g["batched_scale_k"].as_u64() != Some(64)
        || g["mrope_layout"].as_str() != Some("video_rope")
        || g["rope_pairing"].as_str() != Some("interleaved")
        || g["rope_phase_round"].as_str() != Some("bf16")
        || g["rope_mscale"].as_str() != Some("runtime_float32")
        || g["live_rows"].as_bool().unwrap_or(false) != live_rows
        || spec.scalar_kinds != b"if"
        || !spec.scratch.is_empty()
    {
        return Err(LingMlaError::Invalid("q_absorb_fp8 geometry or weight_dtype mismatch"));
    }
    let layout = QAbsorbFp8Layout {
        heads,
        mode,
        capacity,
        live_rows,
    };
    let expected = layout.expected_pointers();
    if spec.pointers.iter().map(String::as_str).ne(expected.iter().copied()) {
        return Err(LingMlaError::Invalid("q_absorb_fp8 pointer ABI mismatch"));
    }
    Ok(layout)
}

pub fn validate_q_absorb_fp8_entry(
    spec: &ProgramSpec,
    entry: &serde_json::Value,
) -> Result<QAbsorbFp8Layout> {
    let layout = q_absorb_fp8_layout(spec)?;
    validate_scalar_entries(
        entry,
        "mla_q_absorb_fp8",
        &[("rows", "int32"), ("rope_mscale", "float32")],
    )?;
    let names = layout.expected_pointers();
    let contract = layout.pointer_contract();
    validate_pointer_entries(entry, &names, &contract)?;
    Ok(layout)
}

pub struct LingMlaQAbsorbFp8<'a> {
    program: Program<'a>,
    pub layout: QAbsorbFp8Layout,
}

impl<'a> LingMlaQAbsorbFp8<'a> {
    pub fn program_name(heads: usize, mode: LingBatchedMode, live: bool) -> Result<String> {
        if !matches!(heads, 32 | 64) {
            return Err(LingMlaError::Invalid("Ling MLA heads must be 64 or 32"));
        }
        if live && mode != LingBatchedMode::Decode {
            return Err(LingMlaError::Invalid("live_rows only applies to decode Q-absorb"));
        }
        let suffix = if live { "_live" } else { "" };
        Ok(format!("ling3_mla_q_absorb_fp8_h{heads}_{}{suffix}", mode.as_str()))
    }

    pub fn bind(programs: &'a Programs<'a>, name: &str) -> Result<Self> {
        let layout = q_absorb_fp8_layout(programs.spec(name)?)?;
        let ptrs = layout.expected_pointers();
        Ok(Self {
            program: programs.program(name, &ptrs)?,
            layout,
        })
    }

    /// # Safety
    /// Buffers must remain live on `stream`'s device; `w_uk` is native E4M3 `[H, 512, 128]`.
    pub unsafe fn launch(&self, b: QAbsorbFp8Batch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(LingMlaError::Invalid("live q_absorb_fp8 requires launch_live"));
        }
        let items = self.layout.validate_batch(b)?;
        unsafe {
            self.program.launch(
                &items.map(|(buf, _)| buf.ptr),
                &[Scalar::I32(b.rows as i32), Scalar::F32(b.rope_mscale)],
                stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` points to a readable 4-byte aligned device `u32`.
    pub unsafe fn launch_live(
        &self,
        b: QAbsorbFp8Batch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return unsafe { self.launch(b, stream) };
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let items = self.layout.validate_batch(b)?;
        let mut ptrs: Vec<*mut c_void> = items.iter().map(|(buf, _)| buf.ptr).collect();
        ptrs.push(live_ptr);
        unsafe {
            self.program.launch(
                &ptrs,
                &[Scalar::I32(b.rows as i32), Scalar::F32(b.rope_mscale)],
                stream,
            )?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Stage 6: Full Causal Dense MLA Attention (all 8 KV modes, m64/m128/m4096, R1 bounds)
// ---------------------------------------------------------------------------

const DENSE_MLA_PTRS: &[&str] = &[
    "query",
    "kv_cache",
    "page_table",
    "cache_seqlens",
    "cu_seqlens_q",
    "attn",
    "lse",
    "scratch",
];
const DENSE_MLA_ALIGNS: [usize; 8] = [16, 16, 4, 4, 4, 16, 4, 16];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseMlaLayout {
    pub heads: usize,
    pub kv_layout: MlaKvLayout,
    pub mode: LingMlaMode,
    pub capacity: usize,
    pub max_context: usize,
    pub num_splits: usize,
    pub scratch: usize,
    pub live_rows: bool,
}

impl DenseMlaLayout {
    fn expected_pointers(self) -> Vec<&'static str> {
        let mut ptrs = DENSE_MLA_PTRS.to_vec();
        if self.live_rows {
            ptrs.push("live_rows_ptr");
        }
        ptrs
    }

    fn pointer_contract(self) -> Vec<(&'static str, String, &'static str)> {
        let h = self.heads;
        let (cache_dtype, cache_shape) = kv_cache_operand_contract(self.kv_layout);
        let mut out = vec![
            ("bfloat16", format!("[rows,{h},576]"), "in"),
            (cache_dtype, cache_shape, "in"),
            ("int32", "[batch,page_table_width]".into(), "in"),
            ("int32", "[batch]".into(), "in"),
            ("int32", "[batch+1]".into(), "in"),
            ("bfloat16", format!("[rows,{h},512]"), "out"),
            ("float32", format!("[rows,{h}]"), "out"),
            ("uint8", "[attention_scratch_bytes]".into(), "scratch"),
        ];
        if self.live_rows {
            out.push(("int32", "[1]".into(), "in"));
        }
        out
    }

    pub fn expected_scratch_bytes(heads: usize, rows: usize, num_splits: usize) -> usize {
        if num_splits <= 1 {
            0
        } else {
            align1024(rows * heads * num_splits * KV_LORA_RANK * 2)
                + align1024(rows * heads * num_splits * 4)
        }
    }

    /// Strict `#1562` R1 validation for `active_splits`: `1 <= active_splits <= num_splits`,
    /// and strictly `active_splits == 1` for extend mode.
    pub fn validate_active_splits(self, active_splits: usize) -> Result<()> {
        let extend = self.mode == LingMlaMode::Extend;
        if active_splits == 0 || active_splits > self.num_splits || (extend && active_splits != 1) {
            return Err(LingMlaError::InvalidActiveSplits {
                active_splits,
                num_splits: self.num_splits,
                extend,
            });
        }
        Ok(())
    }

    fn validate_batch(self, b: DenseMlaBatch) -> Result<[(Buffer, usize); 8]> {
        if b.rows == 0
            || b.rows > self.capacity
            || b.batch == 0
            || b.batch > b.rows
            || b.cache_pages == 0
            || b.cache_pages > i32::MAX as usize
            || b.page_table_width == 0
        {
            return Err(LingMlaError::Invalid("dense_mla batch or page_table geometry invalid"));
        }
        if self.kv_layout.is_bms() && self.mode == LingMlaMode::Decode && b.rows > BMS_MAX_DECODE_ROWS {
            return Err(LingMlaError::BmsDecodeRowsExceeded {
                kv_cache: kv_cache_manifest_str(self.kv_layout),
                max_rows: b.rows,
            });
        }
        self.validate_active_splits(b.active_splits)?;
        let cache_bytes = b
            .cache_pages
            .checked_mul(kv_page_stride_bytes(self.kv_layout))
            .ok_or(LingMlaError::Invalid("dense_mla cache extent overflow"))?;
        let table_bytes = b
            .batch
            .checked_mul(b.page_table_width)
            .and_then(|elems| elems.checked_mul(4))
            .ok_or(LingMlaError::Invalid("dense_mla page_table extent overflow"))?;
        let h = self.heads;
        let items = [
            (b.query, b.rows * h * LATENT_DIM * 2),
            (b.kv_cache, cache_bytes),
            (b.page_table, table_bytes),
            (b.cache_seqlens, b.batch * 4),
            (b.cu_seqlens_q, (b.batch + 1) * 4),
            (b.attn, b.rows * h * KV_LORA_RANK * 2),
            (b.lse, b.rows * h * 4),
            (b.scratch, self.scratch),
        ];
        let writable: &[usize] = if self.scratch > 0 { &[5, 6, 7] } else { &[5, 6] };
        validate_buffers(&items, &DENSE_MLA_ALIGNS, writable).map_err(LingMlaError::Invalid)?;
        Ok(items)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DenseMlaBatch {
    pub rows: usize,
    pub batch: usize,
    pub cache_pages: usize,
    pub page_table_width: usize,
    pub active_splits: usize,
    pub query: Buffer,
    pub kv_cache: Buffer,
    pub page_table: Buffer,
    pub cache_seqlens: Buffer,
    pub cu_seqlens_q: Buffer,
    pub attn: Buffer,
    pub lse: Buffer,
    pub scratch: Buffer,
}

fn dense_mla_layout(spec: &ProgramSpec) -> Result<DenseMlaLayout> {
    let (mode, rest) = if let Some(s) = spec.name.strip_prefix("ling3_dense_mla_decode_") {
        (LingMlaMode::Decode, s)
    } else if let Some(s) = spec.name.strip_prefix("ling3_dense_mla_extend_") {
        (LingMlaMode::Extend, s)
    } else {
        return Err(LingMlaError::Invalid("unknown dense_mla table"));
    };
    let (rest, live_rows) = rest.strip_suffix("_live").map_or((rest, false), |s| (s, true));
    if live_rows && mode == LingMlaMode::Extend {
        return Err(LingMlaError::Invalid("live_rows is forbidden on dense_mla extend"));
    }
    let (head_tag, m_str) = rest
        .rsplit_once("_m")
        .ok_or(LingMlaError::Invalid("missing dense_mla _m<cap> suffix"))?;
    let capacity: usize = m_str
        .parse()
        .map_err(|_| LingMlaError::Invalid("malformed dense_mla capacity"))?;
    let (h_str, kv_tag) = head_tag
        .split_once('_')
        .ok_or(LingMlaError::Invalid("malformed dense_mla head/kv tag"))?;
    let heads: usize = h_str
        .strip_prefix('h')
        .and_then(|s| s.parse().ok())
        .filter(|&h| matches!(h, 32 | 64))
        .ok_or(LingMlaError::Invalid("dense_mla heads must be 64 or 32"))?;
    let kv_layout = kv_mode_from_tag(kv_tag)?;
    if spec.capacity_rows as usize != capacity {
        return Err(LingMlaError::Invalid("dense_mla capacity_rows mismatch"));
    }
    match mode {
        LingMlaMode::Decode => validate_kv_decode_rows(kv_layout, capacity)?,
        LingMlaMode::Extend => {
            if !(1..=MAX_PREFILL_ROWS).contains(&capacity) {
                return Err(LingMlaError::Invalid("dense_mla extend capacity out of 1..=4096"));
            }
        }
    }

    let g = &spec.geometry;
    validate_mrope_geometry(g)?;
    let max_context = g["max_context"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| (1..=MAX_CONTEXT).contains(&v))
        .ok_or(LingMlaError::Invalid("dense_mla max_context out of 1..=2097152"))?;
    let num_splits = g["num_splits"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| (1..=16).contains(&v))
        .ok_or(LingMlaError::Invalid("dense_mla num_splits out of 1..=16"))?;
    if mode == LingMlaMode::Extend && num_splits != 1 {
        return Err(LingMlaError::Invalid("dense_mla extend requires num_splits == 1"));
    }
    let expected_scratch = DenseMlaLayout::expected_scratch_bytes(heads, capacity, num_splits);
    let scratch = spec
        .scratch
        .get("scratch")
        .and_then(|&v| usize::try_from(v).ok())
        .ok_or(LingMlaError::Invalid("dense_mla missing scratch"))?;
    let expected_scale = (QK_HEAD_DIM as f64).powf(-0.5);
    let stride_ok = g["qkv_a_stride"]
        .as_u64()
        .is_some_and(|v| matches!(v as usize, QKV_A_STRIDE | QKV_A_LOGICAL_STRIDE));
    if g["family"].as_str() != Some("ling3")
        || g["hidden"].as_u64() != Some(HIDDEN as u64)
        || g["heads"].as_u64() != Some(heads as u64)
        || g["q_lora_rank"].as_u64() != Some(Q_LORA_RANK as u64)
        || g["kv_lora_rank"].as_u64() != Some(KV_LORA_RANK as u64)
        || g["qk_nope_dim"].as_u64() != Some(QK_NOPE_DIM as u64)
        || g["qk_rope_dim"].as_u64() != Some(QK_ROPE_DIM as u64)
        || g["v_head_dim"].as_u64() != Some(V_HEAD_DIM as u64)
        || !stride_ok
        || !approx_eq(g["norm_eps"].as_f64(), NORM_EPS, 1e-6)
        || g["page_rows"].as_u64() != Some(PAGE_ROWS as u64)
        || g["kv_cache"].as_str() != Some(kv_cache_manifest_str(kv_layout))
        || g["kv_cache_tag"].as_str() != Some(kv_layout.program_tag())
        || g["record_bytes"].as_u64() != Some(kv_record_bytes(kv_layout) as u64)
        || g["page_stride_bytes"].as_u64() != Some(kv_page_stride_bytes(kv_layout) as u64)
        || g["mla_softmax_scale"].as_str() != Some("qk_head_dim")
        || !approx_eq(g["softmax_scale"].as_f64(), expected_scale, 1e-7)
        || g["mode"].as_str() != Some(mode.as_str())
        || g["max_rows"].as_u64() != Some(capacity as u64)
        || g["chunks_per_split"].as_u64().is_none_or(|c| c == 0)
        || g["scratch_bytes"].as_u64() != Some(expected_scratch as u64)
        || g["live_rows"].as_bool().unwrap_or(false) != live_rows
        || spec.scratch.len() != 1
        || scratch != expected_scratch
        || spec.scalar_kinds != b"iili"
    {
        return Err(LingMlaError::Invalid("dense_mla geometry, scratch or scalar ABI mismatch"));
    }
    validate_bms_geometry_fields(g, kv_layout, mode.as_str())?;
    let layout = DenseMlaLayout {
        heads,
        kv_layout,
        mode,
        capacity,
        max_context,
        num_splits,
        scratch,
        live_rows,
    };
    let expected = layout.expected_pointers();
    if spec.pointers.iter().map(String::as_str).ne(expected.iter().copied()) {
        return Err(LingMlaError::Invalid("dense_mla pointer ABI mismatch"));
    }
    Ok(layout)
}

pub fn validate_dense_mla_entry(
    spec: &ProgramSpec,
    entry: &serde_json::Value,
) -> Result<DenseMlaLayout> {
    let layout = dense_mla_layout(spec)?;
    let expected_op = match layout.mode {
        LingMlaMode::Decode => "dense_mla_decode",
        LingMlaMode::Extend => "dense_mla_extend",
    };
    validate_scalar_entries(
        entry,
        expected_op,
        &[
            ("rows", "int32"),
            ("batch", "int32"),
            ("page_table_width", "int64"),
            ("active_splits", "int32"),
        ],
    )?;
    let names = layout.expected_pointers();
    let contract = layout.pointer_contract();
    validate_pointer_entries(entry, &names, &contract)?;
    Ok(layout)
}

pub struct LingDenseMla<'a> {
    program: Program<'a>,
    pub layout: DenseMlaLayout,
}

impl<'a> LingDenseMla<'a> {
    pub fn program_name(
        heads: usize,
        kv_layout: MlaKvLayout,
        mode: LingMlaMode,
        capacity: usize,
        live: bool,
    ) -> Result<String> {
        if !matches!(heads, 32 | 64) {
            return Err(LingMlaError::Invalid("Ling MLA heads must be 64 or 32"));
        }
        if live && mode == LingMlaMode::Extend {
            return Err(LingMlaError::Invalid("live_rows is forbidden on dense_mla extend"));
        }
        match mode {
            LingMlaMode::Decode => validate_kv_decode_rows(kv_layout, capacity)?,
            LingMlaMode::Extend => {
                if !(1..=MAX_PREFILL_ROWS).contains(&capacity) {
                    return Err(LingMlaError::Invalid("dense_mla extend capacity out of 1..=4096"));
                }
            }
        }
        let suffix = if live { "_live" } else { "" };
        Ok(format!(
            "ling3_dense_mla_{}_h{heads}_{}_m{capacity}{suffix}",
            mode.as_str(),
            kv_layout.program_tag()
        ))
    }

    pub fn bind(programs: &'a Programs<'a>, name: &str) -> Result<Self> {
        let layout = dense_mla_layout(programs.spec(name)?)?;
        let ptrs = layout.expected_pointers();
        Ok(Self {
            program: programs.program(name, &ptrs)?,
            layout,
        })
    }

    /// # Safety
    /// Caller owns valid page tables, lengths, and lifetime of all buffers through graph replay.
    pub unsafe fn launch(&self, b: DenseMlaBatch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(LingMlaError::Invalid("live dense_mla requires launch_live"));
        }
        let items = self.layout.validate_batch(b)?;
        unsafe {
            self.program.launch(
                &items.map(|(buf, _)| buf.ptr),
                &[
                    Scalar::I32(b.rows as i32),
                    Scalar::I32(b.batch as i32),
                    Scalar::I64(b.page_table_width as i64),
                    Scalar::I32(b.active_splits as i32),
                ],
                stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` points to a readable 4-byte aligned device `u32`.
    pub unsafe fn launch_live(
        &self,
        b: DenseMlaBatch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return unsafe { self.launch(b, stream) };
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let items = self.layout.validate_batch(b)?;
        let mut ptrs: Vec<*mut c_void> = items.iter().map(|(buf, _)| buf.ptr).collect();
        ptrs.push(live_ptr);
        unsafe {
            self.program.launch(
                &ptrs,
                &[
                    Scalar::I32(b.rows as i32),
                    Scalar::I32(b.batch as i32),
                    Scalar::I64(b.page_table_width as i64),
                    Scalar::I32(b.active_splits as i32),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Stage 7a & 7b: Native FP8 UV (Unfused & Fused Scalar Head-Wise Sigmoid Gate)
// ---------------------------------------------------------------------------

const UV_FP8_PTRS: &[&str] = &["attn", "w_uv", "s_uv", "out"];
const UV_FP8_ALIGNS: [usize; 4] = [16, 16, 4, 16];

const GATE_UV_FP8_PTRS: &[&str] = &["attn", "w_uv", "s_uv", "g_logits", "out"];
const GATE_UV_FP8_ALIGNS: [usize; 5] = [16, 16, 4, 16, 16];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UvFp8Layout {
    pub heads: usize,
    pub mode: LingBatchedMode,
    pub capacity: usize,
    pub fused_gate: bool,
    pub live_rows: bool,
}

impl UvFp8Layout {
    fn expected_pointers(self) -> Vec<&'static str> {
        let mut ptrs = if self.fused_gate {
            GATE_UV_FP8_PTRS.to_vec()
        } else {
            UV_FP8_PTRS.to_vec()
        };
        if self.live_rows {
            ptrs.push("live_rows_ptr");
        }
        ptrs
    }

    fn pointer_contract(self) -> Vec<(&'static str, String, &'static str)> {
        let h = self.heads;
        let mut out = vec![
            ("bfloat16", format!("[rows,{h},512]"), "in"),
            ("uint8", format!("[{h},128,512]"), "in"),
            ("float32", format!("[{h},128,8]"), "in"),
        ];
        if self.fused_gate {
            out.push(("bfloat16", format!("[rows,{h}]"), "in"));
        }
        out.push(("bfloat16", format!("[rows,{h},128]"), "out"));
        if self.live_rows {
            out.push(("int32", "[1]".into(), "in"));
        }
        out
    }

    fn validate_unfused_batch(self, b: UvFp8Batch) -> Result<[(Buffer, usize); 4]> {
        if self.fused_gate {
            return Err(LingMlaError::Invalid("fused gate_uv_fp8 cannot use unfused UvFp8Batch"));
        }
        if b.rows == 0 || b.rows > self.capacity {
            return Err(LingMlaError::Invalid("uv_fp8 rows out of capacity"));
        }
        let h = self.heads;
        let items = [
            (b.attn, b.rows * h * KV_LORA_RANK * 2),
            (b.w_uv, h * V_HEAD_DIM * KV_LORA_RANK),
            (b.s_uv, h * V_HEAD_DIM * 8 * 4),
            (b.out, b.rows * h * V_HEAD_DIM * 2),
        ];
        validate_buffers(&items, &UV_FP8_ALIGNS, &[3]).map_err(LingMlaError::Invalid)?;
        Ok(items)
    }

    fn validate_gated_batch(self, b: GateUvFp8Batch) -> Result<[(Buffer, usize); 5]> {
        if !self.fused_gate {
            return Err(LingMlaError::Invalid("unfused uv_fp8 cannot use GateUvFp8Batch"));
        }
        if b.rows == 0 || b.rows > self.capacity {
            return Err(LingMlaError::Invalid("gate_uv_fp8 rows out of capacity"));
        }
        let h = self.heads;
        let items = [
            (b.attn, b.rows * h * KV_LORA_RANK * 2),
            (b.w_uv, h * V_HEAD_DIM * KV_LORA_RANK),
            (b.s_uv, h * V_HEAD_DIM * 8 * 4),
            (b.g_logits, b.rows * h * 2),
            (b.out, b.rows * h * V_HEAD_DIM * 2),
        ];
        validate_buffers(&items, &GATE_UV_FP8_ALIGNS, &[4]).map_err(LingMlaError::Invalid)?;
        Ok(items)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct UvFp8Batch {
    pub rows: usize,
    pub attn: Buffer,
    pub w_uv: Buffer,
    pub s_uv: Buffer,
    pub out: Buffer,
}

#[derive(Debug, Clone, Copy)]
pub struct GateUvFp8Batch {
    pub rows: usize,
    pub attn: Buffer,
    pub w_uv: Buffer,
    pub s_uv: Buffer,
    pub g_logits: Buffer,
    pub out: Buffer,
}

fn uv_fp8_layout(spec: &ProgramSpec, fused_gate: bool) -> Result<UvFp8Layout> {
    let prefix = if fused_gate {
        "ling3_mla_gate_uv_fp8_"
    } else {
        "ling3_mla_uv_fp8_"
    };
    let (heads, mode, live_rows) = parse_batched_stem(&spec.name, prefix)?;
    let capacity = spec.capacity_rows as usize;
    let valid_cap = match mode {
        LingBatchedMode::Decode => matches!(capacity, 64 | 128),
        LingBatchedMode::Prefill => (1..=MAX_PREFILL_ROWS).contains(&capacity),
    };
    if !valid_cap {
        return Err(LingMlaError::Invalid("uv_fp8 capacity mismatch"));
    }
    let g = &spec.geometry;
    if g["family"].as_str() != Some("ling3")
        || g["heads"].as_u64() != Some(heads as u64)
        || g["kv_lora_rank"].as_u64() != Some(KV_LORA_RANK as u64)
        || g["v_head_dim"].as_u64() != Some(V_HEAD_DIM as u64)
        || g["mode"].as_str() != Some(mode.as_str())
        || g["compute_warps"].as_u64() != Some(mode.compute_warps())
        || g["weight_dtype"].as_str() != Some("fp8")
        || g["batched_scale_k"].as_u64() != Some(64)
        || g["live_rows"].as_bool().unwrap_or(false) != live_rows
        || spec.scalar_kinds != b"i"
        || !spec.scratch.is_empty()
    {
        return Err(LingMlaError::Invalid("uv_fp8 geometry or weight_dtype mismatch"));
    }
    if fused_gate
        && (g["mla_gate_input"].as_str() != Some("normed")
            || g["mla_gate_round"].as_str() != Some("bf16")
            || g["gate_granularity"].as_str() != Some("head_wise"))
    {
        return Err(LingMlaError::Invalid("gate_uv_fp8 L1b gate metadata mismatch"));
    }
    let layout = UvFp8Layout {
        heads,
        mode,
        capacity,
        fused_gate,
        live_rows,
    };
    let expected = layout.expected_pointers();
    if spec.pointers.iter().map(String::as_str).ne(expected.iter().copied()) {
        return Err(LingMlaError::Invalid("uv_fp8 pointer ABI mismatch"));
    }
    Ok(layout)
}

pub fn validate_uv_fp8_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<UvFp8Layout> {
    let layout = uv_fp8_layout(spec, false)?;
    validate_scalar_entries(entry, "mla_uv_fp8", &[("rows", "int32")])?;
    let names = layout.expected_pointers();
    let contract = layout.pointer_contract();
    validate_pointer_entries(entry, &names, &contract)?;
    Ok(layout)
}

pub fn validate_gate_uv_fp8_entry(
    spec: &ProgramSpec,
    entry: &serde_json::Value,
) -> Result<UvFp8Layout> {
    let layout = uv_fp8_layout(spec, true)?;
    validate_scalar_entries(entry, "mla_gate_uv_fp8", &[("rows", "int32")])?;
    let names = layout.expected_pointers();
    let contract = layout.pointer_contract();
    validate_pointer_entries(entry, &names, &contract)?;
    Ok(layout)
}

pub struct LingMlaUvFp8<'a> {
    program: Program<'a>,
    pub layout: UvFp8Layout,
}

impl<'a> LingMlaUvFp8<'a> {
    pub fn program_name(heads: usize, mode: LingBatchedMode, live: bool) -> Result<String> {
        if !matches!(heads, 32 | 64) {
            return Err(LingMlaError::Invalid("Ling MLA heads must be 64 or 32"));
        }
        if live && mode != LingBatchedMode::Decode {
            return Err(LingMlaError::Invalid("live_rows only applies to decode UV"));
        }
        let suffix = if live { "_live" } else { "" };
        Ok(format!("ling3_mla_uv_fp8_h{heads}_{}{suffix}", mode.as_str()))
    }

    pub fn bind(programs: &'a Programs<'a>, name: &str) -> Result<Self> {
        let layout = uv_fp8_layout(programs.spec(name)?, false)?;
        let ptrs = layout.expected_pointers();
        Ok(Self {
            program: programs.program(name, &ptrs)?,
            layout,
        })
    }

    /// # Safety
    /// Buffers must remain live on `stream`'s device; `w_uv` is native E4M3 `[H, 128, 512]`.
    pub unsafe fn launch(&self, b: UvFp8Batch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(LingMlaError::Invalid("live uv_fp8 requires launch_live"));
        }
        let items = self.layout.validate_unfused_batch(b)?;
        unsafe {
            self.program
                .launch(&items.map(|(buf, _)| buf.ptr), &[Scalar::I32(b.rows as i32)], stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` points to a readable 4-byte aligned device `u32`.
    pub unsafe fn launch_live(
        &self,
        b: UvFp8Batch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return unsafe { self.launch(b, stream) };
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let items = self.layout.validate_unfused_batch(b)?;
        let mut ptrs: Vec<*mut c_void> = items.iter().map(|(buf, _)| buf.ptr).collect();
        ptrs.push(live_ptr);
        unsafe {
            self.program.launch(&ptrs, &[Scalar::I32(b.rows as i32)], stream)?;
        }
        Ok(())
    }
}

pub struct LingMlaGateUvFp8<'a> {
    program: Program<'a>,
    pub layout: UvFp8Layout,
}

impl<'a> LingMlaGateUvFp8<'a> {
    pub fn program_name(heads: usize, mode: LingBatchedMode, live: bool) -> Result<String> {
        if !matches!(heads, 32 | 64) {
            return Err(LingMlaError::Invalid("Ling MLA heads must be 64 or 32"));
        }
        if live && mode != LingBatchedMode::Decode {
            return Err(LingMlaError::Invalid("live_rows only applies to decode gated UV"));
        }
        let suffix = if live { "_live" } else { "" };
        Ok(format!(
            "ling3_mla_gate_uv_fp8_h{heads}_{}{suffix}",
            mode.as_str()
        ))
    }

    pub fn bind(programs: &'a Programs<'a>, name: &str) -> Result<Self> {
        let layout = uv_fp8_layout(programs.spec(name)?, true)?;
        let ptrs = layout.expected_pointers();
        Ok(Self {
            program: programs.program(name, &ptrs)?,
            layout,
        })
    }

    /// # Safety
    /// Buffers must remain live on `stream`'s device; `w_uv` is native E4M3 and `g_logits` BF16 `[rows, H]`.
    pub unsafe fn launch(&self, b: GateUvFp8Batch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(LingMlaError::Invalid("live gate_uv_fp8 requires launch_live"));
        }
        let items = self.layout.validate_gated_batch(b)?;
        unsafe {
            self.program
                .launch(&items.map(|(buf, _)| buf.ptr), &[Scalar::I32(b.rows as i32)], stream)?;
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` points to a readable 4-byte aligned device `u32`.
    pub unsafe fn launch_live(
        &self,
        b: GateUvFp8Batch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return unsafe { self.launch(b, stream) };
        }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let items = self.layout.validate_gated_batch(b)?;
        let mut ptrs: Vec<*mut c_void> = items.iter().map(|(buf, _)| buf.ptr).collect();
        ptrs.push(live_ptr);
        unsafe {
            self.program.launch(&ptrs, &[Scalar::I32(b.rows as i32)], stream)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Unified Manifest Entry Validator (hooked into shared/programs.rs)
// ---------------------------------------------------------------------------

/// Validate any `ling3_mla_*` or `ling3_dense_mla_*` manifest entry at program-table attachment.
pub fn validate_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<()> {
    let name = spec.name.as_str();
    if name.starts_with("ling3_mla_rank_norm_pack_") {
        validate_rank_norm_pack_entry(spec, entry)?;
    } else if name == "ling3_mla_bms_latent" || name == "ling3_mla_bms_latent_live" {
        validate_bms_latent_entry(spec, entry)?;
    } else if name.starts_with("ling3_mla_bms_open_write_") {
        validate_bms_open_write_entry(spec, entry)?;
    } else if name.starts_with("ling3_mla_bms_seal_from_") {
        validate_bms_seal_from_entry(spec, entry)?;
    } else if name.starts_with("ling3_mla_bms_seal_") {
        validate_bms_seal_entry(spec, entry)?;
    } else if name.starts_with("ling3_mla_q_absorb_fp8_") {
        validate_q_absorb_fp8_entry(spec, entry)?;
    } else if name.starts_with("ling3_dense_mla_") {
        validate_dense_mla_entry(spec, entry)?;
    } else if name.starts_with("ling3_mla_gate_uv_fp8_") {
        validate_gate_uv_fp8_entry(spec, entry)?;
    } else if name.starts_with("ling3_mla_uv_fp8_") {
        validate_uv_fp8_entry(spec, entry)?;
    } else {
        return Err(LingMlaError::Invalid("unknown Ling MLA program entry"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
