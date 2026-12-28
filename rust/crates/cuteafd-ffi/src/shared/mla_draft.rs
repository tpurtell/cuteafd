//! Checkpoint-native rotary MLA block drafting, independent of the target family.
//! Owners retain all storage and order cache/tap access on the supplied stream.
use crate::programs::{Program, ProgramSpec, Programs, Scalar};
use crate::CuteafdDeviceBuffer as Buffer;
use cuteafd_core::coordinator_programs::MlaDraftProgramLayout as Layout;
pub use cuteafd_core::coordinator_programs::MlaDraftKind;
use std::ffi::c_void;
use cuteafd_core::MlaKvLayout;
use thiserror::Error;

const ROWS: usize = Layout::ROWS;
const HEADS: usize = Layout::HEADS;
const PAGE: usize = Layout::PAGE;
const DFLASH_HIDDEN: usize = 7168;
const ML4_HIDDEN: usize = 6144;
const PRODUCER: &[&str] = &["x", "kv_slots", "positions", "inv_freq", "w_qkv_a", "q_a_norm",
    "kv_a_norm", "w_q_b", "w_uk", "kv_cache", "query", "q_resid", "scratch"];
const ATTENTION: &[&str] = &["query", "kv_cache", "page_table", "cache_seqlens", "cu_seqlens_q",
    "attn", "lse", "scratch"];
const OUTPUT: &[&str] = &["attn", "w_uv", "w_o", "out", "scratch"];
const PRODUCER_FP8: &[&str] = &["x", "kv_slots", "positions", "inv_freq", "w_qkv_a", "s_qkv_a",
    "q_a_norm", "kv_a_norm", "w_q_b", "s_q_b", "w_uk", "s_uk", "kv_cache", "query", "q_resid", "scratch"];
const OUTPUT_FP8: &[&str] = &["attn", "w_uv", "s_uv", "w_o", "s_o", "out", "scratch"];
const PARTIAL: &[&str] = &["query", "kv_cache", "page_table", "visible_intervals", "cu_seqlens_q",
    "attn", "lse", "scratch"];
/// Mistral Large 4's mtp_dspark producer (no q-LoRA; RoPE through a unit query scale).
const ML4_PRODUCER: &[&str] = &["x", "kv_slots", "positions", "cos_sin", "unit_s", "unit_b", "w_q", "w_kv_a",
    "kv_a_norm", "w_uk", "kv_cache", "query", "scratch"];

#[derive(Debug, Error)]
pub enum MlaDraftError {
    #[error("MLA draft invalid {0}")]
    Invalid(&'static str),
    #[error("MLA draft program: {0}")]
    Program(#[from] anyhow::Error),
}
type Result<T> = std::result::Result<T, MlaDraftError>;

/// ML4's five-tap context FC always uses canonical K16 TMA arithmetic.
/// cuBLAS default-algorithm GEMMs are not invariant to restore chunk sizes.
pub struct Ml4ContextProjection<'a> { program: Program<'a> }

impl<'a> Ml4ContextProjection<'a> {
    const NAME: &'static str = "ml4_draft_context_fc";
    const WIDTH: usize = 5 * 6144;
    const OUTPUTS: usize = 6144;
    const ROWS: usize = 2048;

    pub fn validate(programs: &Programs<'_>) -> Result<()> {
        validate_ml4_context_projection(programs.spec(Self::NAME)?)
    }

    pub fn load(programs: &'a Programs<'a>) -> Result<Self> {
        Self::validate(programs)?;
        Ok(Self { program: programs.program(Self::NAME, &["x", "w", "out"])? })
    }

    pub fn launch(&self, x: Buffer, weight: Buffer, out: Buffer, rows: usize,
        stream: *mut c_void) -> Result<()> {
        validate_ml4_context_buffers(x, weight, out, rows)?;
        // SAFETY: checked, nonoverlapping BF16 buffers stay owned on the caller's stream.
        unsafe { self.program.launch(&[x.ptr, weight.ptr, out.ptr], &[Scalar::I32(rows as i32)], stream)?; }
        Ok(())
    }
}

fn validate_ml4_context_projection(spec: &ProgramSpec) -> Result<()> {
    let g = &spec.geometry;
    if spec.name != Ml4ContextProjection::NAME
        || spec.capacity_rows as usize != Ml4ContextProjection::ROWS
        || spec.scalar_kinds != b"i" || !spec.scratch.is_empty()
        || !spec.pointers.iter().map(String::as_str).eq(["x", "w", "out"])
        || g["width"].as_u64() != Some(Ml4ContextProjection::WIDTH as u64)
        || g["outputs"].as_u64() != Some(Ml4ContextProjection::OUTPUTS as u64)
        || g["output_dtype"].as_str() != Some("torch.bfloat16")
        || g["skinny_rows"].as_u64() != Some(0)
        || g["exact_row_cap"].as_u64() != Some(i32::MAX as u64)
        || !g["compensated"].is_null() || !g["tiles_by_rows"].is_null() {
        return Err(MlaDraftError::Invalid("ML4 context FC canonical geometry/ABI/capacity"));
    }
    Ok(())
}

fn validate_ml4_context_buffers(x: Buffer, weight: Buffer, out: Buffer, rows: usize) -> Result<()> {
    if !(1..=Ml4ContextProjection::ROWS).contains(&rows) {
        return Err(MlaDraftError::Invalid("ML4 context FC rows"));
    }
    validate_buffers(&[(x, rows * Ml4ContextProjection::WIDTH * 2),
        (weight, Ml4ContextProjection::WIDTH * Ml4ContextProjection::OUTPUTS * 2),
        (out, rows * Ml4ContextProjection::OUTPUTS * 2)], x.device_id)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlaDraftWindow { Full, Sliding4096, CausalSliding1024, BlockAnchored2048 }

#[derive(Clone, Copy)]
struct DflashWindowSpec {
    kind: MlaDraftKind,
    heads: usize,
    causal: bool,
    geometry_suffix: &'static str,
    window_rows: Option<u64>,
    non_attention_window: Option<u64>,
}

impl MlaDraftWindow {
    fn suffix(self) -> &'static str {
        match self { Self::Full => "full", Self::Sliding4096 => "w4096", Self::CausalSliding1024 => "causal_w1024", Self::BlockAnchored2048 => "w2048b" }
    }
    fn rows(self) -> Option<u64> {
        match self { Self::Full => None, Self::Sliding4096 => Some(4096), Self::CausalSliding1024 => Some(1024), Self::BlockAnchored2048 => Some(2048) }
    }
    fn dflash_spec(self) -> Result<DflashWindowSpec> {
        match self {
            Self::Full => Ok(DflashWindowSpec { kind: MlaDraftKind::Dflash2, heads: 64, causal: false,
                geometry_suffix: "", window_rows: None, non_attention_window: None }),
            Self::Sliding4096 => Ok(DflashWindowSpec { kind: MlaDraftKind::Dflash2, heads: 64, causal: false,
                geometry_suffix: "", window_rows: Some(4096), non_attention_window: None }),
            Self::CausalSliding1024 => Ok(DflashWindowSpec { kind: MlaDraftKind::CausalDflash2, heads: 96, causal: true,
                geometry_suffix: "_causal_h96", window_rows: Some(1024), non_attention_window: Some(1024) }),
            Self::BlockAnchored2048 => Err(MlaDraftError::Invalid("manifest rotary/window/gate contract")),
        }
    }
}

/// Both normalized h64 partials already reside on the lead GPU. Their order is
/// physical GPU 0, then GPU 1; the no-sink base2 merge is checkpoint-independent.
#[derive(Clone, Copy, Debug)]
pub struct MlaDraftCombineBatch {
    pub rows: usize,
    pub partial: [Buffer; 2],
    pub lse: [Buffer; 2],
    pub sink: Buffer,
    pub output: Buffer,
}

pub struct MlaDraftCombine<'a> { program: Program<'a> }

impl<'a> MlaDraftCombine<'a> {
    pub fn load(programs: &'a Programs<'a>, namespace: &str) -> Result<Self> {
        let name = format!("{namespace}_mla_draft_lse_combine2");
        validate_combine_manifest(programs.spec(&name)?)?;
        Ok(Self { program: programs.program(&name, &["o0", "l0", "o1", "l1", "sink", "out"])? })
    }

    pub fn check(&self, batch: MlaDraftCombineBatch) -> Result<()> {
        validate_combine_batch(batch)
    }

    pub fn launch(&self, batch: MlaDraftCombineBatch, stream: *mut c_void) -> Result<()> {
        self.check(batch)?;
        // SAFETY: disjoint checked rank-local extents survive the ordered merge.
        unsafe { self.program.launch(&[batch.partial[0].ptr, batch.lse[0].ptr,
            batch.partial[1].ptr, batch.lse[1].ptr, batch.sink.ptr, batch.output.ptr],
            &[Scalar::I32(batch.rows as i32)], stream)?; }
        Ok(())
    }
}

fn validate_combine_manifest(spec: &ProgramSpec) -> Result<()> {
    if spec.scalar_kinds != b"i" || !spec.scratch.is_empty()
        || spec.geometry["heads"].as_u64() != Some(64)
        || spec.geometry["has_sink"].as_bool() != Some(false)
        || !spec.pointers.iter().map(String::as_str).eq(["o0", "l0", "o1", "l1", "sink", "out"]) {
        return Err(MlaDraftError::Invalid("h64 no-sink combine ABI"));
    }
    Ok(())
}

fn validate_combine_batch(batch: MlaDraftCombineBatch) -> Result<()> {
    if !(1..=ROWS).contains(&batch.rows) { return Err(MlaDraftError::Invalid("combine rows")); }
    let attention = batch.rows * HEADS * 512 * 2;
    let lse = batch.rows * HEADS * 4;
    validate_buffers(&[(batch.partial[0], attention), (batch.lse[0], lse),
        (batch.partial[1], attention), (batch.lse[1], lse), (batch.sink, HEADS * 4),
        (batch.output, attention)], batch.output.device_id)
}

/// DFlash2 MLA low-rank operands (BF16 or FP8 with scales). Unlike the target, draft output has no gate.
#[derive(Clone, Copy, Debug)]
pub struct MlaDraftWeights {
    pub qkv_a: Buffer, pub q_a_norm: Buffer, pub kv_a_norm: Buffer,
    pub q_b: Buffer, pub uk: Buffer, pub uv: Buffer, pub output: Buffer,
    pub fp8_scales: Option<MlaDraftScales>,
}

#[derive(Clone, Copy, Debug)]
pub struct MlaDraftScales {
    pub qkv_a: Buffer, pub q_b: Buffer, pub uk: Buffer, pub uv: Buffer, pub output: Buffer,
}

/// Mistral Large 4's bundled mtp_dspark MLA operands (BF16, no q-LoRA; `unit_scale` holds
/// `[heads]` zeros then `[heads]` ones for RoPE scaling).
#[derive(Clone, Copy, Debug)]
pub struct Ml4DraftWeights {
    pub wq: Buffer,
    pub unit_scale: Buffer,
    pub kv_a_norm: Buffer,
    pub wkv_a: Buffer,
    pub uk: Buffer,
    pub uv: Buffer,
    pub wo: Buffer,
}

/// Absolute I64 positions drive RoPE through the FP32 `cos_sin` table `[positions, 64]`;
/// I64 slots independently address physical cache rows (`-1` skips a write).
#[derive(Clone, Copy, Debug)]
pub struct Ml4DraftBatch {
    pub rows: usize, pub requests: usize, pub page_table_width: usize,
    pub cache_pages: usize, pub active_splits: usize, pub attention_scale: f32,
    pub x: Buffer, pub slots: Buffer, pub positions: Buffer, pub cos_sin: Buffer,
    pub cache: Buffer, pub page_table: Buffer, pub lengths: Buffer, pub query_offsets: Buffer,
    pub query: Buffer, pub attention: Buffer, pub lse: Buffer, pub output: Buffer,
    pub producer_scratch: Buffer, pub attention_scratch: Buffer, pub output_scratch: Buffer,
}

/// Absolute I64 positions drive RoPE; I64 slots independently address physical
/// cache rows (-1 skips a write). I32 virtual page tables may repeat a physical
/// page at their ends. The owner validates metadata contents before staging.
#[derive(Clone, Copy, Debug)]
pub struct MlaDraftBatch {
    pub rows: usize, pub requests: usize, pub page_table_width: usize,
    pub cache_pages: usize, pub active_splits: usize,
    pub rotary_factor: f32, pub attention_scale: f32,
    pub x: Buffer, pub slots: Buffer, pub positions: Buffer, pub inv_freq: Buffer,
    pub cache: Buffer, pub page_table: Buffer, pub lengths: Buffer, pub query_offsets: Buffer,
    pub query: Buffer, pub q_resid: Buffer, pub attention: Buffer, pub lse: Buffer,
    pub output: Buffer, pub producer_scratch: Buffer, pub attention_scratch: Buffer,
    pub output_scratch: Buffer,
}

/// One query per request, against a compact stream of context-owned latent pages.
/// The caller validates interval contents, page IDs and `[0, 1, ... rows]` offsets
/// before staging; global window masking precedes global-to-owned mapping.
#[derive(Clone, Copy, Debug)]
pub struct MlaDraftPartialBatch {
    pub rows: usize, pub page_table_width: usize, pub cache_pages: usize,
    pub active_splits: usize, pub attention_scale: f32,
    pub query: Buffer, pub cache: Buffer, pub page_table: Buffer,
    pub intervals: Buffer, pub query_offsets: Buffer,
    pub attention: Buffer, pub lse: Buffer, pub scratch: Buffer,
}

/// All h64 normalized partials with base2 LSE, not a target head shard.
pub struct MlaDraftPartial<'a> {
    program: Program<'a>, context: usize, cache_format: MlaKvLayout,
}

impl<'a> MlaDraftPartial<'a> {
    pub fn load(programs: &'a Programs<'a>, namespace: &str, window: MlaDraftWindow,
        cache_format: MlaKvLayout) -> Result<Self> {
        let program = programs.program(&format!("{namespace}_mla_draft_partial_{}{}_m64",
            window.suffix(), cache_format.program_suffix()), PARTIAL)?;
        let context = validate_partial_manifest(program.spec(), window, cache_format)?;
        Ok(Self { program, context, cache_format })
    }

    pub fn max_context(&self) -> usize { self.context }

    pub fn scratch_bytes(rows: usize) -> Result<usize> {
        if !(1..=ROWS).contains(&rows) { return Err(MlaDraftError::Invalid("partial rows")); }
        let entries = rows * HEADS * 16;
        Ok((entries * 512 * 2).next_multiple_of(1024) + entries * 4)
    }

    pub fn check(&self, batch: MlaDraftPartialBatch) -> Result<()> {
        validate_partial_batch(batch, self.context, self.cache_format)
    }

    pub fn launch(&self, b: MlaDraftPartialBatch, stream: *mut c_void) -> Result<()> {
        self.check(b)?;
        // SAFETY: checked disjoint, device-local live buffers and scalar bounds;
        // the owner stages validated metadata and retains storage through drain.
        unsafe {
            self.program.launch(&[b.query.ptr, b.cache.ptr, b.page_table.ptr, b.intervals.ptr,
                b.query_offsets.ptr, b.attention.ptr, b.lse.ptr, b.scratch.ptr],
                &[Scalar::I32(b.rows as i32), Scalar::I64(b.page_table_width as i64),
                  Scalar::I32(b.active_splits as i32), Scalar::F32(b.attention_scale)], stream)?;
        }
        Ok(())
    }
}

fn validate_partial_manifest(spec: &ProgramSpec, window: MlaDraftWindow,
    cache_format: MlaKvLayout) -> Result<usize> {
    let g = &spec.geometry;
    if !matches!(window, MlaDraftWindow::Full | MlaDraftWindow::Sliding4096)
        || spec.capacity_rows as usize != ROWS || spec.scalar_kinds != b"ilif"
        || !spec.pointers.iter().map(String::as_str).eq(PARTIAL.iter().copied())
        || g["name"].as_str() != Some("mla_block_draft")
        || g["kv_cache"].as_str() != Some(cache_format.kernel_kv_cache(true))
        || g["norm_eps"].as_f64() != Some(1e-5)
        || g["explicit_intervals"].as_bool() != Some(true)
        || g["runtime_attention_scale"].as_bool() != Some(true)
        || g["runtime_splits"].as_bool() != Some(true)
        || g["lse_base"].as_u64() != Some(2)
        || g["num_splits"].as_u64() != Some(16)
        || g["max_rows"].as_u64() != Some(ROWS as u64)
        || [ ("heads", 64), ("hidden", 7168), ("q_lora_rank", 1536), ("kv_lora_rank", 512),
            ("qk_nope_dim", 128), ("qk_rope_dim", 64), ("v_head_dim", 128), ("page_rows", 64)]
            .iter().any(|&(key, n)| g[key].as_u64() != Some(n))
        || match window.rows() { Some(n) => g["window_size"].as_u64() != Some(n),
            None => !g["window_size"].is_null() }
        || spec.scratch.len() != 1
        || spec.scratch.get("scratch").copied() != Some(MlaDraftPartial::scratch_bytes(ROWS)? as u64) {
        return Err(MlaDraftError::Invalid("partial manifest geometry/ABI/base2 contract"));
    }
    g["max_context"].as_u64().filter(|&n| n > 0 && n <= 1048576)
        .map(|n| n as usize).ok_or(MlaDraftError::Invalid("partial context"))
}

fn validate_partial_batch(b: MlaDraftPartialBatch, context: usize, cache_format: MlaKvLayout) -> Result<()> {
    let scratch = MlaDraftPartial::scratch_bytes(b.rows)?;
    if context == 0 || context > 1048576 || b.page_table_width == 0
        || b.page_table_width > context.div_ceil(PAGE) + 1
        || b.cache_pages == 0 || b.cache_pages > i32::MAX as usize
        || !(2..=16).contains(&b.active_splits) || !b.active_splits.is_power_of_two()
        || !b.attention_scale.is_finite() || b.attention_scale <= 0.0 {
        return Err(MlaDraftError::Invalid("partial context/splits/scale"));
    }
    let cache = b.cache_pages.checked_mul(PAGE * cache_format.record_bytes())
        .ok_or(MlaDraftError::Invalid("partial cache extent overflow"))?;
    validate_buffers(&[(b.query, b.rows * HEADS * 576 * 2), (b.cache, cache),
        (b.page_table, b.rows * b.page_table_width * 4), (b.intervals, b.rows * 2 * 4),
        (b.query_offsets, (b.rows + 1) * 4), (b.attention, b.rows * HEADS * 512 * 2),
        (b.lse, b.rows * HEADS * 4), (b.scratch, scratch)], b.query.device_id)
}

/// Native DFlash2 rotary MLA block attention with checkpoint-supplied YaRN scales.
/// Loading resolves every kernel before admission/capture, never on a request.
pub struct MlaDraft<'a> {
    producer: Program<'a>, attention: Program<'a>, output: Program<'a>,
    layout: Layout,
    cache_format: MlaKvLayout,
    heads: usize,
    fp8_weights: bool,
}

impl<'a> MlaDraft<'a> {
    pub fn load(programs: &'a Programs<'a>, program_namespace: &str, window: MlaDraftWindow, cache_format: MlaKvLayout) -> Result<Self> {
        Self::load_precision(programs, program_namespace, window, cache_format, false)
    }

    /// Complete single-copy FP8 body. Cache precision is independently selected.
    pub fn load_fp8_weights(programs: &'a Programs<'a>, namespace: &str, window: MlaDraftWindow,
        cache_format: MlaKvLayout) -> Result<Self> {
        Self::load_precision(programs, namespace, window, cache_format, true)
    }

    fn load_precision(programs: &'a Programs<'a>, namespace: &str, window: MlaDraftWindow,
        cache_format: MlaKvLayout, fp8_weights: bool) -> Result<Self> {
        let spec = window.dflash_spec()?;
        let cache = cache_format.program_suffix();
        let geometry = spec.geometry_suffix;
        let (weight_tag, producer_ptrs, output_ptrs) = if fp8_weights {
            ("_fp8_weights", PRODUCER_FP8, OUTPUT_FP8)
        } else { ("", PRODUCER, OUTPUT) };
        let producer = programs.program(&format!("{namespace}_mla_draft_producer{weight_tag}{geometry}{cache}_m64"), producer_ptrs)?;
        let attention = programs.program(&format!("{namespace}_mla_draft_attention_{}{cache}_m64", window.suffix()), ATTENTION)?;
        let output = programs.program(&format!("{namespace}_mla_draft_output{weight_tag}{geometry}_m64"), output_ptrs)?;
        let specs = [producer.spec(), attention.spec(), output.spec()];
        let layout = if fp8_weights {
            validate_fp8_manifest(specs, window, cache_format)?
        } else {
            validate_manifest(specs, window, cache_format)?
        };
        Ok(Self { producer, attention, output, layout, cache_format, heads: spec.heads, fp8_weights })
    }

    pub fn cache_format(&self) -> MlaKvLayout { self.cache_format }

    pub fn scratch_bytes(&self) -> [usize; 3] { self.layout.scratch }
    pub fn max_context(&self) -> usize { self.layout.context }
    pub fn splits(&self) -> usize { self.layout.splits }

    /// Preflight an entire multi-layer/chunk operation before its first cache write.
    pub fn check_produce(&self, w: MlaDraftWeights, b: MlaDraftBatch) -> Result<()> {
        self.check_weight_precision(w)?;
        validate_buffers(&producer_requirements(w, b, self.layout, self.cache_format, self.heads)?, b.x.device_id)
    }

    fn check_weight_precision(&self, w: MlaDraftWeights) -> Result<()> {
        if self.fp8_weights != w.fp8_scales.is_some() {
            return Err(MlaDraftError::Invalid("MLA weight precision differs from loaded ABI"));
        }
        Ok(())
    }

    pub fn check_launch(&self, w: MlaDraftWeights, b: MlaDraftBatch) -> Result<()> {
        self.check_weight_precision(w)?;
        validate_dflash_batch(w, b, self.layout, self.cache_format, self.heads)
    }

    /// Context-only projection uses the same producer, without attention or
    /// output. The owner chunks taps to at most 64 rows and joins their producer.
    pub fn produce(&self, w: MlaDraftWeights, b: MlaDraftBatch, stream: *mut c_void) -> Result<()> {
        self.check_produce(w, b)?;
        if let Some(scales) = w.fp8_scales {
            // SAFETY: the full FP8 geometry, scale extents and device ownership
            // are checked before launch; all operands survive the caller's stream.
            unsafe { self.producer.launch(&[b.x.ptr, b.slots.ptr, b.positions.ptr, b.inv_freq.ptr,
                w.qkv_a.ptr, scales.qkv_a.ptr, w.q_a_norm.ptr, w.kv_a_norm.ptr,
                w.q_b.ptr, scales.q_b.ptr, w.uk.ptr, scales.uk.ptr, b.cache.ptr,
                b.query.ptr, b.q_resid.ptr, b.producer_scratch.ptr],
                &[Scalar::F32(b.rotary_factor), Scalar::I32(b.rows as i32)], stream)?; }
        } else {
            // SAFETY: host extents/devices/scalars are validated. The owner retains
            // storage and stream, and stages checked positions and physical slots.
            unsafe {
                self.producer.launch(&[b.x.ptr, b.slots.ptr, b.positions.ptr, b.inv_freq.ptr,
                    w.qkv_a.ptr, w.q_a_norm.ptr, w.kv_a_norm.ptr, w.q_b.ptr, w.uk.ptr,
                    b.cache.ptr, b.query.ptr, b.q_resid.ptr, b.producer_scratch.ptr],
                    &[Scalar::F32(b.rotary_factor), Scalar::I32(b.rows as i32)], stream)?;
            }
        }
        Ok(())
    }

    /// Validate the final projection before a Context producer mutates cache.
    pub fn check_output(&self, w: MlaDraftWeights, b: MlaDraftBatch) -> Result<()> {
        self.check_weight_precision(w)?;
        if !(1..=ROWS).contains(&b.rows) { return Err(MlaDraftError::Invalid("output rows")); }
        let scalar_bytes = if w.fp8_scales.is_some() { 1 } else { 2 };
        let mut requirements = vec![(b.attention, b.rows * self.heads * 512 * 2),
            (w.uv, self.heads * 128 * 512 * scalar_bytes), (w.output, DFLASH_HIDDEN * self.heads * 128 * scalar_bytes),
            (b.output, b.rows * DFLASH_HIDDEN * 2), (b.output_scratch, self.layout.scratch[2])];
        if let Some(scales) = w.fp8_scales {
            requirements.extend([(scales.uv, self.heads * 128 * 512 / 64 * 4),
                (scales.output, DFLASH_HIDDEN * self.heads * 128 / 128 * 4)]);
        }
        validate_buffers(&requirements, b.output.device_id)
    }

    /// Apply the output projection after Context partials have been LSE-combined.
    pub fn output(&self, w: MlaDraftWeights, b: MlaDraftBatch, stream: *mut c_void) -> Result<()> {
        self.check_output(w, b)?;
        // SAFETY: checked rank-local live extents; caller orders the combined
        // attention producer before this projection and retains every owner.
        unsafe {
            if let Some(scales) = w.fp8_scales {
                self.output.launch(&[b.attention.ptr, w.uv.ptr, scales.uv.ptr, w.output.ptr, scales.output.ptr,
                    b.output.ptr, b.output_scratch.ptr], &[Scalar::I32(b.rows as i32)], stream)?;
            } else {
                self.output.launch(&[b.attention.ptr, w.uv.ptr, w.output.ptr, b.output.ptr,
                    b.output_scratch.ptr], &[Scalar::I32(b.rows as i32)], stream)?;
            }
        }
        Ok(())
    }

    /// Validate the entire operation before the producer can mutate cache.
    /// Scratch may overlap across these strictly ordered phases, not live data.
    pub fn launch(&self, w: MlaDraftWeights, b: MlaDraftBatch, stream: *mut c_void) -> Result<()> {
        self.check_launch(w, b)?;
        self.produce(w, b, stream)?;
        // SAFETY: the full batch was validated before any launch. Metadata,
        // buffers and stream remain owned and ordered through completion.
        unsafe {
            self.attention.launch(&[b.query.ptr, b.cache.ptr, b.page_table.ptr, b.lengths.ptr,
                b.query_offsets.ptr, b.attention.ptr, b.lse.ptr, b.attention_scratch.ptr],
                &[Scalar::I32(b.rows as i32), Scalar::I32(b.requests as i32),
                  Scalar::I64(b.page_table_width as i64), Scalar::I32(b.active_splits as i32),
                  Scalar::F32(b.attention_scale)], stream)?;
        }
        self.output(w, b, stream)?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Ml4Spec {
    name: &'static str,
    heads: usize,
    kind: MlaDraftKind,
}

const ML4_WHOLE: Ml4Spec = Ml4Spec { name: "ml4_draft", heads: 64, kind: MlaDraftKind::Ml4Dspark };
const ML4_TP2: Ml4Spec = Ml4Spec { name: "ml4_draft2", heads: 32, kind: MlaDraftKind::Ml4DsparkTp2 };

/// Mistral Large 4's bundled mtp_dspark MLA attention (`ml4_draft_*` whole 64 heads,
/// `ml4_draft2_*` TP2 32 heads/rank): no q-LoRA, hidden 6144, block-anchored window 2048.
pub struct Ml4Draft<'a> {
    producer: Program<'a>,
    attention: Program<'a>,
    output: Program<'a>,
    layout: Layout,
    cache_format: MlaKvLayout,
    heads: usize,
}

impl<'a> Ml4Draft<'a> {
    /// Whole 64-head mtp_dspark (`ml4_draft_*`).
    pub fn load(programs: &'a Programs<'a>, cache_format: MlaKvLayout) -> Result<Self> {
        Self::load_spec(programs, ML4_WHOLE, cache_format)
    }

    /// Two-GPU head-split mtp_dspark (`ml4_draft2_*`, 32 heads/rank).
    pub fn load_tp2(programs: &'a Programs<'a>, cache_format: MlaKvLayout) -> Result<Self> {
        Self::load_spec(programs, ML4_TP2, cache_format)
    }

    fn load_spec(programs: &'a Programs<'a>, spec: Ml4Spec, cache_format: MlaKvLayout) -> Result<Self> {
        // Shipped FP8 exports use the unsuffixed names; BF16 and the K1 integer records need
        // their own K2 exports (`_kvbf16`, `_kvi8`, ...) and fail closed until those programs
        // exist in the manifest.
        let suffix = cache_format.fp8_base_program_suffix(true);
        let producer = programs.program(&format!("{}_producer{suffix}_m64", spec.name), ML4_PRODUCER)?;
        let attention = programs.program(&format!("{}_attention{suffix}_m64", spec.name), ATTENTION)?;
        let output = programs.program(&format!("{}_output_m64", spec.name), OUTPUT)?;
        let layout = validate_ml4_manifest_spec([producer.spec(), attention.spec(), output.spec()], spec, cache_format)?;
        Ok(Self { producer, attention, output, layout, cache_format, heads: spec.heads })
    }

    pub fn cache_format(&self) -> MlaKvLayout { self.cache_format }
    pub fn scratch_bytes(&self) -> [usize; 3] { self.layout.scratch }
    pub fn max_context(&self) -> usize { self.layout.context }
    pub fn splits(&self) -> usize { self.layout.splits }

    pub fn check_produce(&self, w: Ml4DraftWeights, b: Ml4DraftBatch) -> Result<()> {
        validate_buffers(&ml4_producer_requirements(self.heads, w, b, self.layout, self.cache_format)?, b.x.device_id)
    }

    pub fn check_launch(&self, w: Ml4DraftWeights, b: Ml4DraftBatch) -> Result<()> {
        validate_ml4_batch(self.heads, w, b, self.layout, self.cache_format)
    }

    pub fn produce(&self, w: Ml4DraftWeights, b: Ml4DraftBatch, stream: *mut c_void) -> Result<()> {
        self.check_produce(w, b)?;
        // SAFETY: host extents/devices/scalars are validated. `cos_sin` holds the FP32
        // cos|sin table [positions, 64] and `unit_scale` holds [heads] zeros then [heads] ones.
        unsafe {
            let unit_b = w.unit_scale.ptr.cast::<u8>().add(self.heads * 2).cast();
            self.producer.launch(&[b.x.ptr, b.slots.ptr, b.positions.ptr, b.cos_sin.ptr,
                w.unit_scale.ptr, unit_b, w.wq.ptr, w.wkv_a.ptr, w.kv_a_norm.ptr, w.uk.ptr,
                b.cache.ptr, b.query.ptr, b.producer_scratch.ptr],
                &[Scalar::I32(b.rows as i32)], stream)?;
        }
        Ok(())
    }

    pub fn launch(&self, w: Ml4DraftWeights, b: Ml4DraftBatch, stream: *mut c_void) -> Result<()> {
        self.check_launch(w, b)?;
        self.produce(w, b, stream)?;
        // SAFETY: the full batch was validated before any launch. Metadata,
        // buffers and stream remain owned and ordered through completion.
        unsafe {
            self.attention.launch(&[b.query.ptr, b.cache.ptr, b.page_table.ptr, b.lengths.ptr,
                b.query_offsets.ptr, b.attention.ptr, b.lse.ptr, b.attention_scratch.ptr],
                &[Scalar::I32(b.rows as i32), Scalar::I32(b.requests as i32),
                  Scalar::I64(b.page_table_width as i64), Scalar::I32(b.active_splits as i32),
                  Scalar::F32(b.attention_scale)], stream)?;
            self.output.launch(&[b.attention.ptr, w.uv.ptr, w.wo.ptr, b.output.ptr,
                b.output_scratch.ptr], &[Scalar::I32(b.rows as i32)], stream)?;
        }
        Ok(())
    }
}

fn validate_manifest(specs: [&ProgramSpec; 3], window: MlaDraftWindow, cache_format: MlaKvLayout) -> Result<Layout> {
    let win = window.dflash_spec()?;
    for (i, spec) in specs.iter().enumerate() {
        let g = &spec.geometry;
        let pointers = [PRODUCER, ATTENTION, OUTPUT][i];
        let scalars: &[u8] = [b"fi".as_slice(), b"iilif".as_slice(), b"i".as_slice()][i];
        let expected_non_attn_win = match win.non_attention_window {
            Some(n) => g["window_size"].as_u64() == Some(n),
            None => g["window_size"].is_null(),
        };
        if (i != 2 && g["kv_cache"].as_str() != Some(cache_format.kernel_kv_cache(true)))
            || spec.capacity_rows as usize != ROWS || spec.scalar_kinds != scalars
            || !spec.pointers.iter().map(String::as_str).eq(pointers.iter().copied())
            || [("heads", win.heads as u64), ("hidden", DFLASH_HIDDEN as u64), ("q_lora_rank", 1536), ("kv_lora_rank", 512),
                ("qk_nope_dim", 128), ("qk_rope_dim", 64), ("v_head_dim", 128), ("page_rows", 64)]
                .iter().any(|&(key, n)| g[key].as_u64() != Some(n))
            || g["name"].as_str() != Some("mla_block_draft") || g["norm_eps"].as_f64() != Some(1e-5)
            || (i != 1 && !expected_non_attn_win) {
            return Err(MlaDraftError::Invalid("manifest geometry/pointers/scalars"));
        }
    }
    let p = &specs[0].geometry;
    let a = &specs[1].geometry;
    if p["rotary_style"].as_str() != Some("interleaved") || p["rotary_dim"].as_u64() != Some(64)
        || specs[2].geometry["output_gate"].as_bool() != Some(false)
        || a["noncausal_block"].as_bool() != Some(!win.causal)
        || match win.window_rows { Some(n) => a["window_size"].as_u64() != Some(n),
            None => !a["window_size"].is_null() } {
        return Err(MlaDraftError::Invalid("manifest rotary/window/gate contract"));
    }
    let context = a["max_context"].as_u64().filter(|&n| n > 0 && n <= 1048576)
        .ok_or(MlaDraftError::Invalid("manifest context"))? as usize;
    let layout = Layout::for_kind(win.kind, context).map_err(|_| MlaDraftError::Invalid("manifest context"))?;
    if [("num_splits", layout.splits), ("chunks_per_split", layout.chunks_per_split),
        ("partial_output_bytes", layout.partial_output_bytes), ("partial_lse_bytes", layout.partial_lse_bytes),
        ("scratch_bytes", layout.scratch[1])]
        .iter().any(|&(key, n)| a[key].as_u64() != Some(n as u64))
        || specs.iter().zip(layout.scratch).any(|(s, bytes)| s.scratch.len() != 1
            || s.scratch.get("scratch").copied() != Some(bytes as u64)) {
        return Err(MlaDraftError::Invalid("manifest traversal/scratch"));
    }
    Ok(layout)
}

fn validate_fp8_manifest(specs: [&ProgramSpec; 3], window: MlaDraftWindow,
    cache: MlaKvLayout) -> Result<Layout> {
    for (index, spec) in specs.iter().enumerate().filter(|(index, _)| *index != 1) {
        let pointers = if index == 0 { PRODUCER_FP8 } else { OUTPUT_FP8 };
        if !spec.pointers.iter().map(String::as_str).eq(pointers.iter().copied())
            || spec.geometry["weight_dtype"].as_str() != Some("fp8")
            || spec.geometry["projection_scale_k"].as_u64() != Some(128)
            || spec.geometry["batched_scale_k"].as_u64() != Some(64) {
            return Err(MlaDraftError::Invalid("FP8 MLA projection scales/ABI"));
        }
    }
    let mut normalized = specs.map(Clone::clone);
    normalized[0].pointers = PRODUCER.iter().map(|name| (*name).to_owned()).collect();
    normalized[2].pointers = OUTPUT.iter().map(|name| (*name).to_owned()).collect();
    validate_manifest(normalized.each_ref(), window, cache)
}

/// The ml4_draft_* / ml4_draft2_* manifest: Mistral Large 4's draft geometry
/// (hidden 6144, 64 or 32 heads, no q-LoRA, nope 64, v 128, block-anchored
/// window 2048, cache format matching `cache_format`).
#[cfg(test)]
fn validate_ml4_manifest(specs: [&ProgramSpec; 3], cache_format: MlaKvLayout) -> Result<Layout> {
    validate_ml4_manifest_spec(specs, ML4_WHOLE, cache_format)
}

fn validate_ml4_manifest_spec(specs: [&ProgramSpec; 3], ml4: Ml4Spec, cache_format: MlaKvLayout) -> Result<Layout> {
    let heads = ml4.heads as u64;
    let scalars: [&[u8]; 3] = [b"i", b"iilif", b"i"];
    for (i, spec) in specs.iter().enumerate() {
        let g = &spec.geometry;
        let pointers = [ML4_PRODUCER, ATTENTION, OUTPUT][i];
        // The output stage does not touch KV records, so it may carry the default manifest label
        // while producer and attention must match the requested `cache_format` strictly.
        // The manifest records sparkinfer's canonical spelling (`i8:bf16` for a launch's `i8`).
        let kernel = cache_format.kernel_kv_cache(true);
        let kv_ok = if i == 2 {
            g["kv_cache"].as_str().is_some_and(|label| label == kernel || label == "fp8")
        } else {
            g["kv_cache"].as_str() == Some(kernel)
        };
        if spec.capacity_rows as usize != ROWS || spec.scalar_kinds != scalars[i]
            || !spec.pointers.iter().map(String::as_str).eq(pointers.iter().copied())
            || [("heads", heads), ("hidden", ML4_HIDDEN as u64), ("q_lora_rank", 0), ("kv_lora_rank", 512),
                ("qk_nope_dim", 64), ("qk_rope_dim", 64), ("v_head_dim", 128), ("page_rows", 64),
                ("window_size", 2048)].iter().any(|&(key, n)| g[key].as_u64() != Some(n))
            || g["name"].as_str() != Some(ml4.name) || g["norm_eps"].as_f64() != Some(1e-5)
            || !kv_ok {
            return Err(MlaDraftError::Invalid("ML4 draft manifest geometry/pointers/scalars"));
        }
    }
    let a = &specs[1].geometry;
    if a["noncausal_block"].as_bool() != Some(true) || a["block_window"].as_bool() != Some(true)
        || specs[2].geometry["output_gate"].as_bool() != Some(false) {
        return Err(MlaDraftError::Invalid("ML4 draft manifest window/gate contract"));
    }
    let context = a["max_context"].as_u64().filter(|&n| n > 0 && n <= 1048576)
        .ok_or(MlaDraftError::Invalid("manifest context"))? as usize;
    let layout = Layout::for_kind(ml4.kind, context)
        .map_err(|_| MlaDraftError::Invalid("manifest context"))?;
    if [("num_splits", layout.splits), ("chunks_per_split", layout.chunks_per_split),
        ("partial_output_bytes", layout.partial_output_bytes), ("partial_lse_bytes", layout.partial_lse_bytes),
        ("scratch_bytes", layout.scratch[1])]
        .iter().any(|&(key, n)| a[key].as_u64() != Some(n as u64))
        || specs.iter().zip(layout.scratch).any(|(s, bytes)| s.scratch.len() != 1
            || s.scratch.get("scratch").copied() != Some(bytes as u64)) {
        return Err(MlaDraftError::Invalid("ML4 draft manifest traversal/scratch"));
    }
    Ok(layout)
}

fn ml4_producer_requirements(heads: usize, w: Ml4DraftWeights, b: Ml4DraftBatch, l: Layout,
    cache_format: MlaKvLayout) -> Result<Vec<(Buffer, usize)>> {
    if !(1..=ROWS).contains(&b.rows) || b.cache_pages == 0 || b.cache_pages > i32::MAX as usize {
        return Err(MlaDraftError::Invalid("producer geometry"));
    }
    let cache = b.cache_pages.checked_mul(PAGE * cache_format.record_bytes())
        .ok_or(MlaDraftError::Invalid("cache extent overflow"))?;
    // The cos|sin table covers every position the owner stages (checked by the owner);
    // here at least one row.
    Ok(vec![(b.x, b.rows * ML4_HIDDEN * 2), (b.slots, b.rows * 8), (b.positions, b.rows * 8),
        (b.cos_sin, 64 * 4), (w.unit_scale, 2 * heads * 2), (w.wq, heads * 128 * ML4_HIDDEN * 2),
        (w.wkv_a, 576 * ML4_HIDDEN * 2), (w.kv_a_norm, 512 * 2), (w.uk, heads * 512 * 64 * 2),
        (b.cache, cache), (b.query, b.rows * heads * 576 * 2), (b.producer_scratch, l.scratch[0])])
}

fn validate_ml4_batch(heads: usize, w: Ml4DraftWeights, b: Ml4DraftBatch, l: Layout,
    cache_format: MlaKvLayout) -> Result<()> {
    if b.requests == 0 || b.requests > b.rows || b.page_table_width == 0
        || b.page_table_width > l.context.div_ceil(PAGE) + 1
        || b.active_splits != l.splits || !b.attention_scale.is_finite() || b.attention_scale <= 0.0 {
        return Err(MlaDraftError::Invalid("batch/context/split/attention scale"));
    }
    let mut requirements = ml4_producer_requirements(heads, w, b, l, cache_format)?;
    let scratch = requirements.pop().ok_or(MlaDraftError::Invalid("producer scratch"))?;
    requirements.extend([(b.page_table, b.requests * b.page_table_width * 4),
        (b.lengths, b.requests * 4), (b.query_offsets, (b.requests + 1) * 4),
        (b.attention, b.rows * heads * 512 * 2), (b.lse, b.rows * heads * 4),
        (b.output, b.rows * ML4_HIDDEN * 2), (w.uv, heads * 128 * 512 * 2),
        (w.wo, ML4_HIDDEN * heads * 128 * 2)]);
    validate_buffers(&requirements, b.x.device_id)?;
    for plane in [scratch, (b.attention_scratch, l.scratch[1]), (b.output_scratch, l.scratch[2])] {
        let mut phase = requirements.clone();
        phase.push(plane);
        validate_buffers(&phase, b.x.device_id)?;
    }
    Ok(())
}

fn producer_requirements(w: MlaDraftWeights, b: MlaDraftBatch, l: Layout, cache_format: MlaKvLayout, heads: usize) -> Result<Vec<(Buffer, usize)>> {
    if !(1..=ROWS).contains(&b.rows) || b.cache_pages == 0 || b.cache_pages > i32::MAX as usize
        || !b.rotary_factor.is_finite() || b.rotary_factor <= 0.0 {
        return Err(MlaDraftError::Invalid("producer geometry/rotary scale"));
    }
    let cache = b.cache_pages.checked_mul(PAGE * cache_format.record_bytes())
        .ok_or(MlaDraftError::Invalid("cache extent overflow"))?;
    let scalar_bytes = if w.fp8_scales.is_some() { 1 } else { 2 };
    let mut requirements = vec![(b.x, b.rows * DFLASH_HIDDEN * 2), (b.slots, b.rows * 8), (b.positions, b.rows * 8),
        (b.inv_freq, 32 * 4), (w.qkv_a, 2112 * DFLASH_HIDDEN * scalar_bytes), (w.q_a_norm, 1536 * 2),
        (w.kv_a_norm, 512 * 2), (w.q_b, heads * 192 * 1536 * scalar_bytes), (w.uk, heads * 512 * 128 * scalar_bytes),
        (b.cache, cache), (b.query, b.rows * heads * 576 * 2), (b.q_resid, b.rows * 1536 * 2)];
    if let Some(scales) = w.fp8_scales {
        requirements.extend([(scales.qkv_a, 2112 * DFLASH_HIDDEN / 128 * 4),
            (scales.q_b, heads * 192 * 1536 / 128 * 4), (scales.uk, heads * 512 * 128 / 64 * 4)]);
    }
    requirements.push((b.producer_scratch, l.scratch[0]));
    Ok(requirements)
}

#[cfg(test)]
fn validate_producer(w: MlaDraftWeights, b: MlaDraftBatch, l: Layout, cache_format: MlaKvLayout) -> Result<()> {
    validate_buffers(&producer_requirements(w, b, l, cache_format, HEADS)?, b.x.device_id)
}

#[cfg(test)]
fn validate_batch(w: MlaDraftWeights, b: MlaDraftBatch, l: Layout, cache_format: MlaKvLayout) -> Result<()> {
    validate_dflash_batch(w, b, l, cache_format, HEADS)
}

fn validate_dflash_batch(w: MlaDraftWeights, b: MlaDraftBatch, l: Layout, cache_format: MlaKvLayout, heads: usize) -> Result<()> {
    if b.requests == 0 || b.requests > b.rows || b.page_table_width == 0
        || b.page_table_width > l.context.div_ceil(PAGE) + 1
        || b.active_splits != l.splits || !b.attention_scale.is_finite() || b.attention_scale <= 0.0 {
        return Err(MlaDraftError::Invalid("batch/context/split/attention scale"));
    }
    let mut requirements = producer_requirements(w, b, l, cache_format, heads)?;
    // Scratch planes may share a phase-disjoint allocation; remove them while
    // checking the cross-phase live set, then check each plane against that set.
    let scratch = requirements.pop().ok_or(MlaDraftError::Invalid("producer scratch"))?;
    requirements.extend([(b.page_table, b.requests * b.page_table_width * 4),
        (b.lengths, b.requests * 4), (b.query_offsets, (b.requests + 1) * 4),
        (b.attention, b.rows * heads * 512 * 2), (b.lse, b.rows * heads * 4),
        (b.output, b.rows * DFLASH_HIDDEN * 2), (w.uv, heads * 128 * 512 * if w.fp8_scales.is_some() { 1 } else { 2 }),
        (w.output, DFLASH_HIDDEN * heads * 128 * if w.fp8_scales.is_some() { 1 } else { 2 })]);
    if let Some(scales) = w.fp8_scales {
        requirements.extend([(scales.uv, heads * 128 * 512 / 64 * 4),
            (scales.output, DFLASH_HIDDEN * heads * 128 / 128 * 4)]);
    }
    validate_buffers(&requirements, b.x.device_id)?;
    for plane in [scratch, (b.attention_scratch, l.scratch[1]), (b.output_scratch, l.scratch[2])] {
        let mut phase = requirements.clone();
        phase.push(plane);
        validate_buffers(&phase, b.x.device_id)?;
    }
    Ok(())
}

fn validate_buffers(requirements: &[(Buffer, usize)], device: i32) -> Result<()> {
    if device < 0 { return Err(MlaDraftError::Invalid("device")); }
    for (i, (buffer, bytes)) in requirements.iter().enumerate() {
        if buffer.ptr.is_null() || buffer.bytes < *bytes || buffer.device_id != device
            || buffer.ptr as usize % 16 != 0 {
            return Err(MlaDraftError::Invalid("buffer extent/alignment/device"));
        }
        let start = buffer.ptr as usize;
        let end = start.checked_add(*bytes).ok_or(MlaDraftError::Invalid("buffer address overflow"))?;
        for (other, len) in &requirements[..i] {
            let other_start = other.ptr as usize;
            let other_end = other_start.checked_add(*len).ok_or(MlaDraftError::Invalid("buffer address overflow"))?;
            if *bytes > 0 && *len > 0 && start < other_end && other_start < end {
                return Err(MlaDraftError::Invalid("overlapping live buffers"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ml4_context_fc_rejects_noncanonical_routes_geometry_and_abi() {
        let good = ProgramSpec { name: "ml4_draft_context_fc".into(),
            pointers: ["x", "w", "out"].map(String::from).to_vec(), scalar_kinds: b"i".to_vec(),
            capacity_rows: 2048, scratch: Default::default(),
            geometry: serde_json::json!({"width": 30720, "outputs": 6144,
                "output_dtype": "torch.bfloat16", "skinny_rows": 0, "exact_row_cap": i32::MAX}) };
        validate_ml4_context_projection(&good).unwrap();
        for (key, value) in [("width", 6144.into()), ("outputs", 7168.into()),
            ("output_dtype", "torch.float32".into()), ("skinny_rows", 16.into()),
            ("exact_row_cap", 2048.into()), ("compensated", true.into()),
            ("tiles_by_rows", serde_json::json!([]))] {
            let mut bad = good.clone(); bad.geometry[key] = value;
            assert!(validate_ml4_context_projection(&bad).is_err(), "{key}");
        }
        for key in ["width", "outputs", "output_dtype", "skinny_rows", "exact_row_cap"] {
            let mut bad = good.clone(); bad.geometry.as_object_mut().unwrap().remove(key);
            assert!(validate_ml4_context_projection(&bad).is_err(), "missing {key}");
        }
        for defect in 0..5 {
            let mut bad = good.clone();
            match defect {
                0 => bad.name = "ml4_index_kw".into(), 1 => bad.capacity_rows = 4096,
                2 => bad.scalar_kinds = b"l".to_vec(), 3 => bad.pointers.swap(0, 1),
                _ => { bad.scratch.insert("scratch".into(), 256); }
            }
            assert!(validate_ml4_context_projection(&bad).is_err());
        }
    }

    #[test]
    fn ml4_context_fc_checks_live_extents_devices_and_aliases() {
        let x = Buffer { ptr: 0x10000000usize as *mut c_void, bytes: 2048 * 30720 * 2, device_id: 1, flags: 0 };
        let weight = Buffer { ptr: 0x30000000usize as *mut c_void, bytes: 30720 * 6144 * 2, ..x };
        let out = Buffer { ptr: 0x50000000usize as *mut c_void, bytes: 2048 * 6144 * 2, ..x };
        for rows in [1, 16, 64, 140, 2048] { validate_ml4_context_buffers(x, weight, out, rows).unwrap(); }
        for rows in [0, 2049, usize::MAX] { assert!(validate_ml4_context_buffers(x, weight, out, rows).is_err()); }
        for index in 0..3 {
            for defect in 0..4 {
                let mut buffers = [x, weight, out];
                match defect {
                    0 => buffers[index].bytes -= 1, 1 => buffers[index].device_id = 0,
                    2 => buffers[index].ptr = 1usize as *mut c_void,
                    _ => buffers[index].ptr = std::ptr::null_mut(),
                }
                assert!(validate_ml4_context_buffers(buffers[0], buffers[1], buffers[2], 2048).is_err());
            }
        }
        assert!(validate_ml4_context_buffers(x, weight, x, 1).is_err());
    }

    fn specs(window: MlaDraftWindow, context: usize) -> [ProgramSpec; 3] {
        let splits = context.div_ceil(PAGE).min(16);
        let align = |n: usize| n.div_ceil(1024) * 1024;
        let partial = if splits > 1 { align(ROWS * HEADS * splits * 512 * 2) } else { 0 };
        let lse = if splits > 1 { align(ROWS * HEADS * splits * 4) } else { 0 };
        let scratch = [align(ROWS * 2112 * 2) + align(ROWS * HEADS * 192 * 2),
            partial + lse, align(ROWS * HEADS * 128 * 2)];
        std::array::from_fn(|i| {
            let mut geometry = serde_json::json!({"name": "mla_block_draft", "heads": 64, "hidden": 7168,
                "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_dim": 128, "qk_rope_dim": 64,
                "v_head_dim": 128, "page_rows": 64, "norm_eps": 1e-5, "window_size": null, "kv_cache": "bf16"});
            match i {
                0 => { geometry["rotary_style"] = "interleaved".into(); geometry["rotary_dim"] = 64.into(); }
                1 => {
                    for (key, value) in [("max_context", context), ("num_splits", splits),
                        ("chunks_per_split", context.div_ceil(PAGE).div_ceil(splits)),
                        ("partial_output_bytes", partial), ("partial_lse_bytes", lse), ("scratch_bytes", scratch[1])] {
                        geometry[key] = value.into();
                    }
                    geometry["noncausal_block"] = true.into();
                    geometry["window_size"] = window.rows().into();
                }
                _ => geometry["output_gate"] = false.into(),
            }
            ProgramSpec { name: format!("test{i}"), capacity_rows: ROWS as u32, geometry,
                pointers: [PRODUCER, ATTENTION, OUTPUT][i].iter().map(|s| s.to_string()).collect(),
                scalar_kinds: [b"fi".as_slice(), b"iilif".as_slice(), b"i".as_slice()][i].to_vec(),
                scratch: [("scratch".into(), scratch[i] as u64)].into_iter().collect() }
        })
    }

    #[test]
    fn causal_manifest_checks_h96_causal_window_and_interleaved_rope() {
        let window = MlaDraftWindow::CausalSliding1024;
        let context = 1048576;
        let layout = Layout::for_kind(MlaDraftKind::CausalDflash2, context).unwrap();
        let mut native = specs(window, context);
        for (index, spec) in native.iter_mut().enumerate() {
            spec.geometry["heads"] = 96.into();
            spec.geometry["window_size"] = 1024.into();
            spec.scratch.insert("scratch".into(), layout.scratch[index] as u64);
        }
        native[1].geometry["noncausal_block"] = false.into();
        native[1].geometry["partial_output_bytes"] = layout.partial_output_bytes.into();
        native[1].geometry["partial_lse_bytes"] = layout.partial_lse_bytes.into();
        native[1].geometry["scratch_bytes"] = layout.scratch[1].into();
        assert_eq!(validate_manifest(native.each_ref(), window, MlaKvLayout::Bf16).unwrap(), layout);
        for (index, field, bad) in [(0, "heads", 64.into()), (1, "noncausal_block", true.into()),
            (1, "window_size", 4096.into()), (0, "rotary_style", "half".into())] {
            let mut broken = native.clone(); broken[index].geometry[field] = bad;
            assert!(validate_manifest(broken.each_ref(), window, MlaKvLayout::Bf16).is_err());
        }
        assert!(validate_manifest(native.each_ref(), MlaDraftWindow::Sliding4096, MlaKvLayout::Bf16).is_err());
    }

    #[test]
    fn draft_context_partial_checks_distinct_interval_and_base2_contract() {
        for window in [MlaDraftWindow::Full, MlaDraftWindow::Sliding4096] {
            for cache in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
                let mut spec = specs(window, 1048576)[1].clone();
                spec.pointers = PARTIAL.iter().map(|s| s.to_string()).collect();
                spec.scalar_kinds = b"ilif".to_vec();
                for (key, value) in [("explicit_intervals", true.into()), ("runtime_attention_scale", true.into()),
                    ("runtime_splits", true.into()), ("lse_base", 2.into()), ("max_rows", 64.into()),
                    ("kv_cache", cache.label().into())] { spec.geometry[key] = value; }
                spec.scratch.insert("scratch".into(), MlaDraftPartial::scratch_bytes(64).unwrap() as u64);
                assert_eq!(validate_partial_manifest(&spec, window, cache).unwrap(), 1048576);
                for (key, value) in [("explicit_intervals", false.into()), ("runtime_attention_scale", false.into()),
                    ("runtime_splits", false.into()), ("lse_base", 0.into()), ("heads", 48.into()),
                    ("max_context", 0.into()), ("num_splits", 8.into()), ("max_rows", 4096.into())] {
                    let mut bad = spec.clone(); bad.geometry[key] = value;
                    assert!(validate_partial_manifest(&bad, window, cache).is_err(), "{key}");
                }
                let mut bad = spec.clone(); bad.scalar_kinds = b"iilif".to_vec();
                assert!(validate_partial_manifest(&bad, window, cache).is_err());
                let mut bad = spec.clone(); bad.pointers[3] = "cache_seqlens".into();
                assert!(validate_partial_manifest(&bad, window, cache).is_err());
                let mut bad = spec.clone(); bad.scratch.insert("scratch".into(), 256);
                assert!(validate_partial_manifest(&bad, window, cache).is_err());
                assert!(validate_partial_manifest(&spec, MlaDraftWindow::BlockAnchored2048, cache).is_err());
            }
        }
    }

    #[test]
    fn draft_context_partial_checks_all_live_buffers_and_bounded_scalars() {
        let (_, b, _) = fixture();
        let good = MlaDraftPartialBatch { rows: 64, page_table_width: 66, cache_pages: 520,
            active_splits: 8, attention_scale: 0.037, query: b.query, cache: b.cache,
            page_table: b.page_table, intervals: b.lengths, query_offsets: b.query_offsets,
            attention: b.attention, lse: b.lse, scratch: b.attention_scratch };
        for cache in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
            validate_partial_batch(good, 1048576, cache).unwrap();
            for rows in [0, 65, usize::MAX] {
                assert!(validate_partial_batch(MlaDraftPartialBatch { rows, ..good }, 1048576, cache).is_err());
            }
            for splits in [0, 1, 3, 17, usize::MAX] {
                assert!(validate_partial_batch(MlaDraftPartialBatch { active_splits: splits, ..good }, 1048576, cache).is_err());
            }
            for scale in [0.0, -1.0, f32::INFINITY, f32::NAN] {
                assert!(validate_partial_batch(MlaDraftPartialBatch { attention_scale: scale, ..good }, 1048576, cache).is_err());
            }
            let fields: [fn(&mut MlaDraftPartialBatch) -> &mut Buffer; 8] = [|b| &mut b.query,
                |b| &mut b.cache, |b| &mut b.page_table, |b| &mut b.intervals,
                |b| &mut b.query_offsets, |b| &mut b.attention, |b| &mut b.lse, |b| &mut b.scratch];
            for field in fields {
                for defect in 0..5 {
                    let mut bad = good;
                    match defect { 0 => field(&mut bad).bytes = 0, 1 => field(&mut bad).device_id = 0,
                        2 => field(&mut bad).ptr = 1usize as *mut c_void,
                        3 => field(&mut bad).ptr = std::ptr::null_mut(),
                        _ => {
                            let pointer = field(&mut bad).ptr;
                            field(&mut bad).ptr = if pointer == good.query.ptr { good.scratch.ptr } else { good.query.ptr };
                        } }
                    assert!(validate_partial_batch(bad, 1048576, cache).is_err());
                }
            }
        }
        assert_eq!(MlaDraftPartial::scratch_bytes(64).unwrap(), 67371008);
    }

    #[test]
    fn compact_draft_manifest_rejects_mixed_records() {
        for window in [MlaDraftWindow::Full, MlaDraftWindow::Sliding4096] {
            let mut compact = specs(window, 524288);
            for spec in &mut compact[..2] { spec.geometry["kv_cache"] = "fp8".into(); }
            assert!(validate_manifest(compact.each_ref(), window, MlaKvLayout::Fp8).is_ok());
            for index in 0..2 {
                let mut wrong = compact.clone();
                wrong[index].geometry["kv_cache"] = "bf16".into();
                assert!(validate_manifest(wrong.each_ref(), window, MlaKvLayout::Fp8).is_err());
            }
        }
    }

    #[test]
    fn native_draft_manifest_rejects_target_geometry_and_stale_abi() {
        for window in [MlaDraftWindow::Full, MlaDraftWindow::Sliding4096] {
            for context in [64, 262144, 1048576] {
                let good = specs(window, context);
                let layout = validate_manifest(good.each_ref(), window, MlaKvLayout::Bf16).unwrap();
                assert_eq!(layout.context, context);
                assert_eq!(layout.scratch[2], 1048576, "ungated output has one value plane");
                for i in 0..3 {
                    for (key, bad) in [("heads", serde_json::json!(96)), ("hidden", 3584.into()),
                        ("norm_eps", serde_json::json!(1e-6)), ("page_rows", 128.into())] {
                        let mut wrong = good.clone(); wrong[i].geometry[key] = bad;
                        assert!(validate_manifest(wrong.each_ref(), window, MlaKvLayout::Bf16).is_err());
                    }
                    let mut wrong = good.clone(); wrong[i].pointers.swap(0, 1);
                    assert!(validate_manifest(wrong.each_ref(), window, MlaKvLayout::Bf16).is_err());
                    let mut wrong = good.clone(); wrong[i].scalar_kinds.push(b'i');
                    assert!(validate_manifest(wrong.each_ref(), window, MlaKvLayout::Bf16).is_err());
                    let mut wrong = good.clone(); wrong[i].capacity_rows = 4096;
                    assert!(validate_manifest(wrong.each_ref(), window, MlaKvLayout::Bf16).is_err());
                    let mut wrong = good.clone(); *wrong[i].scratch.get_mut("scratch").unwrap() += 1024;
                    assert!(validate_manifest(wrong.each_ref(), window, MlaKvLayout::Bf16).is_err());
                }
                for (i, key, bad) in [(0, "rotary_style", "neox".into()), (0, "rotary_dim", 32.into()),
                    (1, "noncausal_block", false.into()), (1, "max_context", 0.into()),
                    (1, "num_splits", 0.into()), (1, "chunks_per_split", 0.into()),
                    (1, "window_size", 2048.into()), (2, "output_gate", true.into())] {
                    let mut wrong = good.clone(); wrong[i].geometry[key] = bad;
                    assert!(validate_manifest(wrong.each_ref(), window, MlaKvLayout::Bf16).is_err());
                }
            }
        }
    }

    fn ml4_specs_spec(ml4: Ml4Spec, context: usize, cache_format: MlaKvLayout) -> [ProgramSpec; 3] {
        let layout = Layout::for_kind(ml4.kind, context).unwrap();
        let name = ml4.name;
        std::array::from_fn(|i| {
            let mut geometry = serde_json::json!({"name": name, "heads": ml4.heads, "hidden": 6144,
                "q_lora_rank": 0, "kv_lora_rank": 512, "qk_nope_dim": 64, "qk_rope_dim": 64,
                "v_head_dim": 128, "page_rows": 64, "norm_eps": 1e-5, "window_size": 2048,
                "kv_cache": cache_format.label()});
            match i {
                0 => geometry["max_rows"] = 64.into(),
                1 => {
                    for (key, value) in [("max_context", context), ("num_splits", layout.splits),
                        ("chunks_per_split", layout.chunks_per_split),
                        ("partial_output_bytes", layout.partial_output_bytes),
                        ("partial_lse_bytes", layout.partial_lse_bytes), ("scratch_bytes", layout.scratch[1])] {
                        geometry[key] = value.into();
                    }
                    geometry["noncausal_block"] = true.into();
                    geometry["block_window"] = true.into();
                }
                _ => geometry["output_gate"] = false.into(),
            }
            ProgramSpec { name: format!("{name}{i}"), capacity_rows: ROWS as u32, geometry,
                pointers: [ML4_PRODUCER, ATTENTION, OUTPUT][i].iter().map(|s| s.to_string()).collect(),
                scalar_kinds: [b"i".as_slice(), b"iilif".as_slice(), b"i".as_slice()][i].to_vec(),
                scratch: [("scratch".into(), layout.scratch[i] as u64)].into_iter().collect() }
        })
    }

    fn ml4_specs(context: usize) -> [ProgramSpec; 3] {
        ml4_specs_spec(ML4_WHOLE, context, MlaKvLayout::Fp8)
    }

    #[test]
    fn ml4_draft2_tp2_manifest_is_isolated_from_whole_and_halves_scratch() {
        let whole = ml4_specs(1048576);
        let tp2 = ml4_specs_spec(ML4_TP2, 1048576, MlaKvLayout::Fp8);
        let layout = validate_ml4_manifest_spec(tp2.each_ref(), ML4_TP2, MlaKvLayout::Fp8).unwrap();
        assert_eq!(layout.scratch[0], 64 * 32 * 128 * 2 + 73728);
        assert_eq!(layout.scratch[1], 33_685_504);
        assert_eq!(layout.scratch[2], 524_288);
        assert!(validate_ml4_manifest_spec(whole.each_ref(), ML4_TP2, MlaKvLayout::Fp8).is_err());
        assert!(validate_ml4_manifest_spec(tp2.each_ref(), ML4_WHOLE, MlaKvLayout::Fp8).is_err());
    }

    #[test]
    fn ml4_draft_manifest_is_its_own_contract_and_dflash2_is_unchanged() {
        let good = ml4_specs(1048576);
        let layout = validate_ml4_manifest(good.each_ref(), MlaKvLayout::Fp8).unwrap();
        // mtp_dspark producer: [64, 64, 128] q then [64, 576] kv_a; the other planes are DFlash2's.
        assert_eq!(layout.scratch[0], 64 * 64 * 128 * 2 + 73728);
        assert_eq!(layout.scratch[1..], Layout::new(1048576).unwrap().scratch[1..]);
        assert_eq!(Layout::new(1048576).unwrap(), Layout::for_kind(MlaDraftKind::Dflash2, 1048576).unwrap());
        // BF16 manifest passes for BF16 and fails closed against FP8 (and vice versa).
        let bf16 = ml4_specs_spec(ML4_WHOLE, 1048576, MlaKvLayout::Bf16);
        assert!(validate_ml4_manifest(bf16.each_ref(), MlaKvLayout::Bf16).is_ok());
        assert!(validate_ml4_manifest(bf16.each_ref(), MlaKvLayout::Fp8).is_err());
        assert!(validate_ml4_manifest(good.each_ref(), MlaKvLayout::Bf16).is_err());
        for (i, key, bad) in [(0, "hidden", serde_json::json!(7168)), (1, "block_window", false.into()),
            (1, "window_size", 4096.into()), (0, "q_lora_rank", 1536.into()), (0, "kv_cache", "bf16".into()),
            (1, "kv_cache", "bf16".into()), (1, "noncausal_block", false.into()), (2, "output_gate", true.into())] {
            let mut wrong = good.clone(); wrong[i].geometry[key] = bad;
            assert!(validate_ml4_manifest(wrong.each_ref(), MlaKvLayout::Fp8).is_err(), "{key}");
        }
        let mut wrong = good.clone(); wrong[0].pointers.swap(4, 5);
        assert!(validate_ml4_manifest(wrong.each_ref(), MlaKvLayout::Fp8).is_err());
        // Neither validator admits the other's programs.
        assert!(validate_manifest(good.each_ref(), MlaDraftWindow::BlockAnchored2048, MlaKvLayout::Fp8).is_err());
        let kimi = specs(MlaDraftWindow::Sliding4096, 1048576);
        assert!(validate_ml4_manifest(kimi.each_ref(), MlaKvLayout::Fp8).is_err());
    }

    #[test]
    fn ml4_draft_batch_checks_whole_and_tp2_extents_devices_and_aliases() {
        for spec in [ML4_WHOLE, ML4_TP2] {
            let l = Layout::for_kind(spec.kind, 1048576).unwrap();
            let mut next = 0x100000usize;
            let mut alloc = || { next += 0x10000000; Buffer { ptr: next as *mut c_void, bytes: 0x10000000, device_id: 1, flags: 0 } };
            let w = Ml4DraftWeights { wq: alloc(), unit_scale: alloc(), kv_a_norm: alloc(),
                wkv_a: alloc(), uk: alloc(), uv: alloc(), wo: alloc() };
            let good = Ml4DraftBatch { rows: 64, requests: 8, page_table_width: 66, cache_pages: 520,
                active_splits: l.splits, attention_scale: 0.2, x: alloc(), slots: alloc(),
                positions: alloc(), cos_sin: alloc(), cache: alloc(), page_table: alloc(),
                lengths: alloc(), query_offsets: alloc(), query: alloc(), attention: alloc(),
                lse: alloc(), output: alloc(), producer_scratch: alloc(),
                attention_scratch: alloc(), output_scratch: alloc() };
            validate_ml4_batch(spec.heads, w, good, l, MlaKvLayout::Fp8).unwrap();
            // Shared phase-disjoint scratch planes are valid.
            let mut shared = good;
            shared.attention_scratch = shared.producer_scratch;
            shared.output_scratch = shared.producer_scratch;
            validate_ml4_batch(spec.heads, w, shared, l, MlaKvLayout::Fp8).unwrap();
            // Overlapping live buffers and under-sized weights fail closed.
            let mut bad = good; bad.query = bad.cache;
            assert!(validate_ml4_batch(spec.heads, w, bad, l, MlaKvLayout::Fp8).is_err());
            let mut bad_w = w; bad_w.wq.bytes = spec.heads * 128 * ML4_HIDDEN * 2 - 1;
            assert!(validate_ml4_batch(spec.heads, bad_w, good, l, MlaKvLayout::Fp8).is_err());
            // Context-only producer does not require attention/output buffers.
            let mut ctx = good; ctx.page_table.ptr = std::ptr::null_mut();
            validate_buffers(&ml4_producer_requirements(spec.heads, w, ctx, l, MlaKvLayout::Fp8).unwrap(), ctx.x.device_id).unwrap();
        }
    }

    #[test]
    fn fp8_body_manifest_requires_explicit_scales_and_preserves_cache_contract() {
        for cache in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
            let mut native = specs(MlaDraftWindow::Full,1048576);
            for (index,spec) in native.iter_mut().enumerate() {
                spec.geometry["kv_cache"] = cache.label().into();
                if index != 1 {
                    spec.geometry["weight_dtype"] = "fp8".into();
                    spec.geometry["projection_scale_k"] = 128.into();
                    spec.geometry["batched_scale_k"] = 64.into();
                    spec.pointers = if index == 0 { PRODUCER_FP8 } else { OUTPUT_FP8 }.iter().map(|s|(*s).to_owned()).collect();
                }
            }
            assert!(validate_fp8_manifest(native.each_ref(),MlaDraftWindow::Full,cache).is_ok());
            assert!(validate_manifest(native.each_ref(),MlaDraftWindow::Full,cache).is_err());
            for (index,key,bad) in [(0,"projection_scale_k",64.into()),(2,"batched_scale_k",128.into()),
                (0,"weight_dtype","bf16".into())] {
                let mut broken=native.clone();broken[index].geometry[key]=bad;
                assert!(validate_fp8_manifest(broken.each_ref(),MlaDraftWindow::Full,cache).is_err());
            }
            let mut broken=native.clone();broken[0].pointers.retain(|p|p!="s_qkv_a");
            assert!(validate_fp8_manifest(broken.each_ref(),MlaDraftWindow::Full,cache).is_err());
        }
    }

    #[test]
    fn context_combine_checks_h64_no_sink_and_rank_local_disjoint_extents() {
        let spec = ProgramSpec { name: "kimik3_mla_draft_lse_combine2".into(),
            capacity_rows: 64, geometry: serde_json::json!({"heads":64,"has_sink":false}),
            pointers: ["o0", "l0", "o1", "l1", "sink", "out"].map(str::to_owned).to_vec(),
            scalar_kinds: b"i".to_vec(), scratch: Default::default() };
        validate_combine_manifest(&spec).unwrap();
        for (key, value) in [("heads", serde_json::json!(48)), ("has_sink", true.into())] {
            let mut wrong = spec.clone(); wrong.geometry[key] = value;
            assert!(validate_combine_manifest(&wrong).is_err());
        }
        let (_, b, _) = fixture();
        let good = MlaDraftCombineBatch { rows: 64, partial: [b.attention, b.query],
            lse: [b.lse, b.lengths], sink: b.slots, output: b.output };
        validate_combine_batch(good).unwrap();
        for rows in [0, 65, usize::MAX] {
            assert!(validate_combine_batch(MlaDraftCombineBatch { rows, ..good }).is_err());
        }
        let mut wrong = good; wrong.partial[0] = wrong.output;
        assert!(validate_combine_batch(wrong).is_err());
        let mut wrong = good; wrong.lse[1].device_id = 0;
        assert!(validate_combine_batch(wrong).is_err());
        let mut wrong = good; wrong.output.bytes = 64 * 64 * 512 * 2 - 1;
        assert!(validate_combine_batch(wrong).is_err());
    }

    fn fixture() -> (MlaDraftWeights, MlaDraftBatch, Layout) {
        let l = validate_manifest(specs(MlaDraftWindow::Sliding4096, 1048576).each_ref(), MlaDraftWindow::Sliding4096, MlaKvLayout::Bf16).unwrap();
        let mut next = 0x100000usize;
        let mut alloc = || { next += 0x10000000; Buffer { ptr: next as *mut c_void, bytes: 0x10000000, device_id: 1, flags: 0 } };
        let w = MlaDraftWeights { qkv_a: alloc(), q_a_norm: alloc(), kv_a_norm: alloc(), q_b: alloc(),
            uk: alloc(), uv: alloc(), output: alloc(), fp8_scales: None };
        let b = MlaDraftBatch { rows: 64, requests: 8, page_table_width: 66, cache_pages: 520,
            active_splits: l.splits, rotary_factor: 1.0, attention_scale: 0.2,
            x: alloc(), slots: alloc(), positions: alloc(), inv_freq: alloc(), cache: alloc(),
            page_table: alloc(), lengths: alloc(), query_offsets: alloc(), query: alloc(), q_resid: alloc(),
            attention: alloc(), lse: alloc(), output: alloc(), producer_scratch: alloc(),
            attention_scratch: alloc(), output_scratch: alloc() };
        (w, b, l)
    }

    #[test]
    fn batch_checks_all_extents_devices_aliases_and_runtime_scales_before_mutation() {
        let (w, good, l) = fixture();
        validate_batch(w, good, l, MlaKvLayout::Bf16).unwrap();
        let mut shared = good; shared.attention_scratch = shared.producer_scratch; shared.output_scratch = shared.producer_scratch;
        validate_batch(w, shared, l, MlaKvLayout::Bf16).unwrap();
        let fields: [fn(&mut MlaDraftBatch) -> &mut Buffer; 16] = [|b| &mut b.x, |b| &mut b.slots,
            |b| &mut b.positions, |b| &mut b.inv_freq, |b| &mut b.cache, |b| &mut b.page_table,
            |b| &mut b.lengths, |b| &mut b.query_offsets, |b| &mut b.query, |b| &mut b.q_resid,
            |b| &mut b.attention, |b| &mut b.lse, |b| &mut b.output, |b| &mut b.producer_scratch,
            |b| &mut b.attention_scratch, |b| &mut b.output_scratch];
        for field in fields {
            for defect in 0..4 {
                let mut bad = good;
                match defect { 0 => field(&mut bad).bytes = 0, 1 => field(&mut bad).device_id = 0,
                    2 => field(&mut bad).ptr = 1usize as *mut c_void,
                    _ => field(&mut bad).ptr = std::ptr::null_mut() }
                assert!(validate_batch(w, bad, l, MlaKvLayout::Bf16).is_err());
            }
        }
        for scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let mut bad = good; bad.rotary_factor = scale;
            assert!(validate_batch(w, bad, l, MlaKvLayout::Bf16).is_err());
            let mut bad = good; bad.attention_scale = scale;
            assert!(validate_batch(w, bad, l, MlaKvLayout::Bf16).is_err());
        }
        for (rows, requests, pages, width, splits) in [(0, 1, 1, 1, 16), (65, 1, 1, 1, 16),
            (8, 9, 1, 1, 16), (8, 0, 1, 1, 16), (8, 1, 0, 1, 16),
            (8, 1, usize::MAX, 1, 16), (8, 1, 1, usize::MAX, 16), (8, 1, 1, 66, 1)] {
            let mut bad = good; bad.rows = rows; bad.requests = requests; bad.cache_pages = pages;
            bad.page_table_width = width; bad.active_splits = splits;
            assert!(validate_batch(w, bad, l, MlaKvLayout::Bf16).is_err());
        }
        let mut bad = good; bad.query = bad.cache;
        assert!(validate_batch(w, bad, l, MlaKvLayout::Bf16).is_err());
        let mut bad = good; bad.attention_scratch = bad.query;
        assert!(validate_batch(w, bad, l, MlaKvLayout::Bf16).is_err());
        let mut bad = good; bad.positions.ptr = (usize::MAX - 15) as *mut c_void;
        assert!(validate_batch(w, bad, l, MlaKvLayout::Bf16).is_err());
        let mut bad_w = w; bad_w.q_b.bytes = 0;
        assert!(validate_batch(bad_w, good, l, MlaKvLayout::Bf16).is_err());
        // Context-only projection does not require attention/output operands.
        let mut context = good; context.page_table.ptr = std::ptr::null_mut();
        validate_producer(w, context, l, MlaKvLayout::Bf16).unwrap();
    }
}
