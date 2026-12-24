//! Already-projected Kimi seams. The original fused BF16 bindings are unchanged.
use super::kimi_k3::{check_live_rows_ptr, InvalidLiveRowsPtr, KimiKdaGeometry, MLA_PAGE_ROWS};
use cuteafd_core::MlaKvLayout;
use crate::{programs::{Program, ProgramSpec, Programs, Scalar}, CuteafdDeviceBuffer as Buffer};
use std::ffi::c_void;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum KimiSplitError {
    #[error("Kimi projected core invalid {0}")]
    Invalid(&'static str),
    #[error("Kimi projected core program: {0}")]
    Program(#[from] anyhow::Error),
}
type Result<T> = std::result::Result<T, KimiSplitError>;
const RANK_CAPACITY: usize = 4096;
const RANK: &[&str] = &["q_a", "kv_a", "q_a_norm", "kv_a_norm", "kv_slots", "q_resid", "kv_cache", "scratch"];
const RANK_LIVE: &[&str] = &["q_a", "kv_a", "q_a_norm", "kv_a_norm", "kv_slots", "q_resid", "kv_cache", "scratch", "live_rows_ptr"];
const QUERY: &[&str] = &["q", "w_uk", "query"];
const QUERY_LIVE: &[&str] = &["q", "w_uk", "query", "live_rows_ptr"];
const GATE: &[&str] = &["attn", "w_uv", "gates", "out"];
const GATE_LIVE: &[&str] = &["attn", "w_uv", "gates", "out", "live_rows_ptr"];
const KDA: &[&str] = &["x", "q", "k", "v", "gate", "w_fab", "w_f", "conv_w", "a_log", "dt_bias", "o_norm",
    "conv_state", "state", "slots", "seq_first", "out", "replay", "scratch"];
const KDA_LIVE: &[&str] = &["x", "q", "k", "v", "gate", "w_fab", "w_f", "conv_w", "a_log", "dt_bias", "o_norm",
    "conv_state", "state", "slots", "seq_first", "out", "replay", "scratch", "live_rows_ptr"];

impl From<InvalidLiveRowsPtr> for KimiSplitError {
    fn from(err: InvalidLiveRowsPtr) -> Self { Self::Invalid(err.0) }
}

pub struct KimiMlaSplit<'a> {
    rank: Program<'a>, query: Program<'a>, gate: Program<'a>,
    rank_live: Option<Program<'a>>, query_live: Option<Program<'a>>, gate_live: Option<Program<'a>>,
    live_names: Option<[String; 3]>,
    heads: usize, rows: usize, kv_stride: usize, scratch: usize, cache_format: MlaKvLayout,
}
impl<'a> KimiMlaSplit<'a> {
    pub fn rank_program_name(k31: bool, kv_stride: usize, cache_format: MlaKvLayout) -> String {
        let prefix = if k31 { "kimik31_" } else { "" };
        format!("{prefix}mla_rank_norm_kv{kv_stride}{}_m{RANK_CAPACITY}", cache_format.program_suffix())
    }

    pub fn query_program_name(k31: bool, heads: usize, rows: usize) -> String {
        let prefix = if k31 { "kimik31_" } else { "" };
        format!("{prefix}mla_query_h{heads}_m{rows}")
    }

    pub fn gate_output_program_name(k31: bool, heads: usize, rows: usize) -> String {
        let prefix = if k31 { "kimik31_" } else { "" };
        format!("{prefix}mla_gate_output_h{heads}_m{rows}")
    }

    pub fn load(programs: &'a Programs<'a>, names: [&str; 3], heads: usize, rows: usize,
        kv_stride: usize, cache_format: MlaKvLayout) -> Result<Self> {
        Self::load_variant(programs, names, heads, rows, kv_stride, cache_format, false)
    }

    pub fn load_k31(programs: &'a Programs<'a>, names: [&str; 3], heads: usize, rows: usize,
        kv_stride: usize, cache_format: MlaKvLayout) -> Result<Self> {
        Self::load_variant(programs, names, heads, rows, kv_stride, cache_format, true)
    }

    fn load_variant(programs: &'a Programs<'a>, names: [&str; 3], heads: usize, rows: usize,
        kv_stride: usize, cache_format: MlaKvLayout, k31: bool) -> Result<Self> {
        if cache_format.is_bms() || !matches!(heads, 48 | 96) || !(1..=4096).contains(&rows) || !matches!(kv_stride, 576 | 640) {
            return Err(KimiSplitError::Invalid("MLA geometry"));
        }
        let specs = [programs.spec(names[0])?, programs.spec(names[1])?, programs.spec(names[2])?];
        let scratch = validate_mla_variant_with_live(specs, heads, rows, kv_stride, cache_format, k31, false)?;
        let rank = programs.program(names[0], RANK)?;
        let query = programs.program(names[1], QUERY)?;
        let gate = programs.program(names[2], GATE)?;
        let (rank_live, query_live, gate_live, live_names) = if rows <= 128 {
            let live = [format!("{}_live", names[0]), format!("{}_live", names[1]), format!("{}_live", names[2])];
            let rank_l = if let Some(spec) = programs.spec_optional(&live[0])? {
                validate_mla_stage(spec, RANK_LIVE, RANK_CAPACITY, None, k31, true)?;
                let scratch_bytes = |r: usize| (r * 2112 * 2).div_ceil(1024) * 1024;
                if spec.geometry["kv_stride"].as_u64() != Some(kv_stride as u64)
                    || spec.geometry["kv_cache"].as_str() != Some(cache_format.kernel_kv_cache(true))
                    || spec.scratch.get("scratch").copied() != Some(scratch_bytes(RANK_CAPACITY) as u64)
                    || spec.scratch.len() != 1 {
                    return Err(KimiSplitError::Invalid("MLA rank norm *_live stride/scratch"));
                }
                Some(programs.program(&live[0], RANK_LIVE)?)
            } else { None };
            let query_l = if let Some(spec) = programs.spec_optional(&live[1])? {
                validate_mla_stage(spec, QUERY_LIVE, rows, Some(heads), k31, true)?;
                if !spec.scratch.is_empty() {
                    return Err(KimiSplitError::Invalid("MLA query *_live scratch"));
                }
                Some(programs.program(&live[1], QUERY_LIVE)?)
            } else { None };
            let gate_l = if let Some(spec) = programs.spec_optional(&live[2])? {
                validate_mla_stage(spec, GATE_LIVE, rows, Some(heads), k31, true)?;
                if !spec.scratch.is_empty() {
                    return Err(KimiSplitError::Invalid("MLA gate output *_live scratch"));
                }
                Some(programs.program(&live[2], GATE_LIVE)?)
            } else { None };
            (rank_l, query_l, gate_l, Some(live))
        } else { (None, None, None, None) };
        Ok(Self { rank, query, gate, rank_live, query_live, gate_live, live_names,
            heads, rows, kv_stride, scratch, cache_format })
    }
    pub fn scratch_bytes(&self) -> usize { self.scratch }
    pub fn has_live(&self) -> bool {
        self.rank_live.is_some() && self.query_live.is_some() && self.gate_live.is_some()
    }
    pub fn missing_live(&self) -> Vec<String> {
        let mut missing = Vec::new();
        if let Some(names) = &self.live_names {
            if self.rank_live.is_none() { missing.push(names[0].clone()); }
            if self.query_live.is_none() { missing.push(names[1].clone()); }
            if self.gate_live.is_none() { missing.push(names[2].clone()); }
        }
        missing
    }

    fn validate_rank_batch(&self, b: KimiMlaRankBatch) -> Result<()> {
        self.rows(b.rows)?;
        if b.cache_pages == 0 || b.cache_pages > i32::MAX as usize {
            return Err(KimiSplitError::Invalid("MLA cache pages"));
        }
        let cache = b.cache_pages.checked_mul(MLA_PAGE_ROWS*self.cache_format.record_bytes())
            .ok_or(KimiSplitError::Invalid("MLA cache overflow"))?;
        b.validate_buffers(self.kv_stride, cache, self.scratch)
    }

    /// The rank-norm stage packs only the logical kv_a prefix (576 channels),
    /// preserving the quantizer's complete stored H640 transform beforehand.
    pub fn rank_norm(&self, b: KimiMlaRankBatch, stream: *mut c_void) -> Result<()> {
        self.validate_rank_batch(b)?;
        // SAFETY: capacities/devices and disjoint writers checked; the engine
        // owns valid slots and retains cache and all operands through replay.
        unsafe { self.rank.launch(&[b.q_a.ptr,b.kv_a.ptr,b.q_norm.ptr,b.kv_norm.ptr,b.slots.ptr,
            b.q_resid.ptr,b.cache.ptr,b.scratch.ptr], &[Scalar::I32(b.rows as i32)], stream)?; }
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::rank_norm`].
    ///
    /// # Safety
    /// As [`Self::rank_norm`], plus when `live_rows_ptr` is non-null it must point to a readable
    /// 4-byte aligned device `u32` (at least 4 bytes, on the operands' CUDA device, disjoint from
    /// writable outputs/scratch) that remains valid through asynchronous execution and every CUDA
    /// graph replay referencing this launch.
    pub unsafe fn rank_norm_live(&self, b: KimiMlaRankBatch, live_rows_ptr: *const u32,
        stream: *mut c_void) -> Result<()> {
        if live_rows_ptr.is_null() { return self.rank_norm(b, stream); }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let rank = self.rank_live.as_ref().ok_or(KimiSplitError::Invalid("MLA rank_norm *_live missing"))?;
        self.validate_rank_batch(b)?;
        // SAFETY: validated live program, disjoint writers, and caller-guaranteed
        // live readable device `u32` storage for `live_rows_ptr` through replay.
        unsafe { rank.launch(&[b.q_a.ptr,b.kv_a.ptr,b.q_norm.ptr,b.kv_norm.ptr,b.slots.ptr,
            b.q_resid.ptr,b.cache.ptr,b.scratch.ptr,live_ptr], &[Scalar::I32(b.rows as i32)], stream)?; }
        Ok(())
    }

    pub fn query(&self, rows: usize, q_b: Buffer, uk: Buffer, query: Buffer,
        stream: *mut c_void) -> Result<()> {
        self.rows(rows)?;
        let h = self.heads;
        checked(&[(q_b,rows*h*192*2),(uk,h*512*128*2),(query,rows*h*576*2)], &[2])?;
        // SAFETY: complete projected q_b rows and UK/output extents checked;
        // caller keeps allocations and stream live through queued work/replay.
        unsafe { self.query.launch(&[q_b.ptr,uk.ptr,query.ptr], &[Scalar::I32(rows as i32)], stream)?; }
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::query`].
    ///
    /// # Safety
    /// As [`Self::query`], plus when `live_rows_ptr` is non-null it must point to a readable
    /// 4-byte aligned device `u32` (at least 4 bytes, on the operands' CUDA device, disjoint from
    /// `query`) that remains valid through asynchronous execution and every CUDA graph replay.
    pub unsafe fn query_live(&self, rows: usize, q_b: Buffer, uk: Buffer, query: Buffer,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        if live_rows_ptr.is_null() { return self.query(rows, q_b, uk, query, stream); }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let prog = self.query_live.as_ref().ok_or(KimiSplitError::Invalid("MLA query *_live missing"))?;
        self.rows(rows)?;
        let h = self.heads;
        checked(&[(q_b,rows*h*192*2),(uk,h*512*128*2),(query,rows*h*576*2)], &[2])?;
        // SAFETY: validated live program, disjoint extents, and caller-guaranteed
        // live readable device `u32` storage for `live_rows_ptr` through replay.
        unsafe { prog.launch(&[q_b.ptr,uk.ptr,query.ptr,live_ptr], &[Scalar::I32(rows as i32)], stream)?; }
        Ok(())
    }

    pub fn gate_output(&self, rows: usize, attention: Buffer, uv: Buffer, gates: Buffer,
        output: Buffer, stream: *mut c_void) -> Result<()> {
        self.rows(rows)?;
        let h = self.heads;
        checked(&[(attention,rows*h*512*2),(uv,h*128*512*2),(gates,rows*h*128*2),
            (output,rows*h*128*2)], &[3])?;
        // SAFETY: projected gates, UV and writable output extents/devices
        // checked; caller retains live storage through completion/replay.
        unsafe { self.gate.launch(&[attention.ptr,uv.ptr,gates.ptr,output.ptr],
            &[Scalar::I32(rows as i32)], stream)?; }
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::gate_output`].
    ///
    /// # Safety
    /// As [`Self::gate_output`], plus when `live_rows_ptr` is non-null it must point to a readable
    /// 4-byte aligned device `u32` (at least 4 bytes, on the operands' CUDA device, disjoint from
    /// `output`) that remains valid through asynchronous execution and every CUDA graph replay.
    pub unsafe fn gate_output_live(&self, rows: usize, attention: Buffer, uv: Buffer, gates: Buffer,
        output: Buffer, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        if live_rows_ptr.is_null() { return self.gate_output(rows, attention, uv, gates, output, stream); }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        let prog = self.gate_live.as_ref().ok_or(KimiSplitError::Invalid("MLA gate_output *_live missing"))?;
        self.rows(rows)?;
        let h = self.heads;
        checked(&[(attention,rows*h*512*2),(uv,h*128*512*2),(gates,rows*h*128*2),
            (output,rows*h*128*2)], &[3])?;
        // SAFETY: validated live program, disjoint extents, and caller-guaranteed
        // live readable device `u32` storage for `live_rows_ptr` through replay.
        unsafe { prog.launch(&[attention.ptr,uv.ptr,gates.ptr,output.ptr,live_ptr],
            &[Scalar::I32(rows as i32)], stream)?; }
        Ok(())
    }
    fn rows(&self, rows: usize) -> Result<()> {
        if rows == 0 || rows > self.rows { return Err(KimiSplitError::Invalid("MLA live rows")); }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct KimiMlaRankBatch {
    pub rows: usize, pub cache_pages: usize,
    pub q_a: Buffer, pub kv_a: Buffer, pub q_norm: Buffer, pub kv_norm: Buffer,
    pub slots: Buffer, pub q_resid: Buffer, pub cache: Buffer, pub scratch: Buffer,
}

impl KimiMlaRankBatch {
    /// Private ContextSplit uses full gathered pages including BMS headers.
    /// Validate the rank-norm inputs before either parity owner can write.
    pub fn validate_bms(&self, kv_stride: usize, format: MlaKvLayout) -> Result<()> {
        if !format.is_bms() || !matches!(kv_stride, 576 | 640)
            || !(1..=RANK_CAPACITY).contains(&self.rows)
            || !(self.rows.div_ceil(MLA_PAGE_ROWS)..=i32::MAX as usize).contains(&self.cache_pages) {
            return Err(KimiSplitError::Invalid("BMS rank norm geometry"));
        }
        let cache = self.cache_pages.checked_mul(format.page_bytes(64, MLA_PAGE_ROWS))
            .ok_or(KimiSplitError::Invalid("BMS cache overflow"))?;
        self.validate_buffers(kv_stride, cache, (RANK_CAPACITY * 2112 * 2).next_multiple_of(1024))
    }

    fn validate_buffers(&self, kv_stride: usize, cache: usize, scratch: usize) -> Result<()> {
        let b = self;
        checked(&[(b.q_a,b.rows*1536*2),(b.kv_a,b.rows*kv_stride*2),
            (b.q_norm,1536*2),(b.kv_norm,512*2),(b.slots,b.rows*8),
            (b.q_resid,b.rows*1536*2),(b.cache,cache),(b.scratch,scratch)], &[5,6,7])
    }
}

/// The small f_a/b projections, f_b and recurrence parameters remain BF16/F32;
/// q/k/v/g are separately calibrated BF16 projected rows. Output precedes o.
#[derive(Debug, Clone, Copy)]
pub struct KimiKdaCoreWeights {
    pub fab: Buffer, pub forget: Buffer, pub convolution: Buffer,
    pub a_log: Buffer, pub dt_bias: Buffer, pub norm: Buffer,
}
#[derive(Debug, Clone, Copy)]
pub struct KimiKdaCoreBatch {
    pub rows: usize, pub sequences: usize, pub state_slots: usize, pub speculative: bool,
    pub input: Buffer, pub q: Buffer, pub k: Buffer, pub v: Buffer, pub gate: Buffer,
    pub conv_state: Buffer, pub state: Buffer, pub slots: Buffer, pub first: Buffer,
    pub output: Buffer, pub replay: Buffer, pub scratch: Buffer,
}
pub struct KimiKdaCore<'a> {
    program: Program<'a>, live: Option<Program<'a>>, live_name: Option<String>,
    geometry: KimiKdaGeometry, rows: usize, decode: bool, scratch: usize,
}
impl<'a> KimiKdaCore<'a> {
    pub fn program_name(heads: usize, rows: usize) -> String {
        format!("kda_core_h{heads}_m{rows}")
    }

    pub fn load(programs: &'a Programs<'a>, name: &str, rows: usize, decode: bool) -> Result<Self> {
        let (geometry, scratch) = validate_kda_with_live(programs.spec(name)?, rows, decode, false)?;
        let program = programs.program(name, KDA)?;
        let (live, live_name) = if decode {
            let live_n = format!("{name}_live");
            let p = if let Some(spec) = programs.spec_optional(&live_n)? {
                let (l_geom, l_scratch) = validate_kda_with_live(spec, rows, decode, true)?;
                if l_geom != geometry || l_scratch != scratch {
                    return Err(KimiSplitError::Invalid("KDA core *_live geometry/scratch differs"));
                }
                Some(programs.program(&live_n, KDA_LIVE)?)
            } else { None };
            (p, Some(live_n))
        } else { (None, None) };
        Ok(Self { program, live, live_name, geometry, rows, decode, scratch })
    }
    pub fn scratch_bytes(&self) -> usize { self.scratch }
    pub fn has_live(&self) -> bool { self.live.is_some() }
    pub fn missing_live(&self) -> Vec<String> {
        self.live_name.iter().filter(|_| self.live.is_none()).cloned().collect()
    }

    fn validate_batch(&self, w: KimiKdaCoreWeights, b: KimiKdaCoreBatch) -> Result<()> {
        if b.rows == 0 || b.rows > self.rows || b.sequences == 0 || b.sequences > b.rows
            || b.sequences > b.state_slots || (!self.decode && (b.speculative || (b.rows > 64 && b.sequences != 1))) {
            return Err(KimiSplitError::Invalid("KDA batch/replay geometry"));
        }
        let g = self.geometry;
        checked(&[(b.input,b.rows*7168*2),(b.q,b.rows*g.width()*2),(b.k,b.rows*g.width()*2),
            (b.v,b.rows*g.width()*2),(b.gate,b.rows*g.width()*2),(w.fab,g.aux_width()*7168*2),(w.forget,g.width()*128*2),
            (w.convolution,3*g.width()*4*4),(w.a_log,g.heads()*4),(w.dt_bias,g.width()*4),(w.norm,128*4),
            (b.conv_state,g.conv_state_bytes(b.state_slots).map_err(|_|KimiSplitError::Invalid("KDA conv slots"))?),
            (b.state,g.state_bytes(b.state_slots).map_err(|_|KimiSplitError::Invalid("KDA state slots"))?),
            (b.slots,b.rows*4),(b.first,b.rows*4),(b.output,b.rows*g.width()*2),
            (b.replay,g.replay_bytes_for(if self.decode { self.rows } else { 64 })),
            (b.scratch,self.scratch)], &[11,12,15,16,17])
    }

    pub fn launch(&self, w: KimiKdaCoreWeights, b: KimiKdaCoreBatch, stream: *mut c_void) -> Result<()> {
        self.validate_batch(w, b)?;
        // SAFETY: all operand/state/replay extents checked with disjoint writes;
        // the engine owns valid sequence metadata and graph-safe lifetimes.
        unsafe { self.program.launch(&[b.input.ptr,b.q.ptr,b.k.ptr,b.v.ptr,b.gate.ptr,w.fab.ptr,w.forget.ptr,
            w.convolution.ptr,w.a_log.ptr,w.dt_bias.ptr,w.norm.ptr,b.conv_state.ptr,b.state.ptr,
            b.slots.ptr,b.first.ptr,b.output.ptr,b.replay.ptr,b.scratch.ptr],
            &[Scalar::I32(b.rows as i32), Scalar::I32(i32::from(b.speculative))], stream)?; }
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::launch`].
    ///
    /// # Safety
    /// As [`Self::launch`], plus when `live_rows_ptr` is non-null it must point to a readable
    /// 4-byte aligned device `u32` (at least 4 bytes, on the operands' CUDA device, disjoint from
    /// writable state/output/replay/scratch buffers) that remains valid through asynchronous
    /// execution and every CUDA graph replay referencing this launch.
    pub unsafe fn launch_live(&self, w: KimiKdaCoreWeights, b: KimiKdaCoreBatch,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        if live_rows_ptr.is_null() { return self.launch(w, b, stream); }
        let live_ptr = check_live_rows_ptr(live_rows_ptr)?;
        if !self.decode {
            return Err(KimiSplitError::Invalid("KDA core *_live requires decode program"));
        }
        let live = self.live.as_ref().ok_or(KimiSplitError::Invalid("KDA core *_live program missing"))?;
        self.validate_batch(w, b)?;
        // SAFETY: validated live program, disjoint writes, and caller-guaranteed
        // live readable device `u32` storage for `live_rows_ptr` through replay.
        unsafe { live.launch(&[b.input.ptr,b.q.ptr,b.k.ptr,b.v.ptr,b.gate.ptr,w.fab.ptr,w.forget.ptr,
            w.convolution.ptr,w.a_log.ptr,w.dt_bias.ptr,w.norm.ptr,b.conv_state.ptr,b.state.ptr,
            b.slots.ptr,b.first.ptr,b.output.ptr,b.replay.ptr,b.scratch.ptr,live_ptr],
            &[Scalar::I32(b.rows as i32), Scalar::I32(i32::from(b.speculative))], stream)?; }
        Ok(())
    }
}

fn schema(spec: &ProgramSpec, pointers: &[&str], scalars: &[u8], rows: usize, live: bool) -> Result<()> {
    if spec.capacity_rows as usize != rows || spec.scalar_kinds != scalars
        || spec.pointers.iter().map(String::as_str).ne(pointers.iter().copied())
        || spec.geometry["max_rows"].as_u64() != Some(rows as u64)
        || (live && spec.geometry["live_rows"].as_bool() != Some(true)) {
        return Err(KimiSplitError::Invalid("manifest capacity/pointers/scalars"));
    }
    Ok(())
}

fn validate_mla_stage(spec: &ProgramSpec, pointers: &[&str], capacity: usize,
    heads: Option<usize>, k31: bool, live: bool) -> Result<()> {
    schema(spec, pointers, b"i", capacity, live)?;
    if (heads.is_none() && !spec.geometry["heads"].is_null())
        || heads.is_some_and(|h| spec.geometry["heads"].as_u64() != Some(h as u64))
        || [("hidden",7168),("q_lora_rank",1536),("kv_lora_rank",512),
        ("qk_nope_dim",128),("qk_rope_dim",64),("v_head_dim",128),("page_rows",64)]
        .iter().any(|&(key,value)| spec.geometry[key].as_u64() != Some(value as u64))
        || spec.geometry["norm_eps"].as_f64() != Some(if k31 { 1e-5 } else { 1e-6 }) {
        return Err(KimiSplitError::Invalid("MLA manifest geometry"));
    }
    Ok(())
}

#[cfg(test)]
fn validate_mla(specs: [&ProgramSpec;3], heads: usize, rows: usize, kv_stride: usize,
    cache_format: MlaKvLayout) -> Result<usize> {
    validate_mla_variant_with_live(specs, heads, rows, kv_stride, cache_format, false, false)
}
#[cfg(test)]
fn validate_mla_variant(specs: [&ProgramSpec;3], heads: usize, rows: usize, kv_stride: usize,
    cache_format: MlaKvLayout, k31: bool) -> Result<usize> {
    validate_mla_variant_with_live(specs, heads, rows, kv_stride, cache_format, k31, false)
}
fn validate_mla_variant_with_live(specs: [&ProgramSpec;3], heads: usize, rows: usize, kv_stride: usize,
    cache_format: MlaKvLayout, k31: bool, live: bool) -> Result<usize> {
    let pointers = if live { [RANK_LIVE, QUERY_LIVE, GATE_LIVE] } else { [RANK, QUERY, GATE] };
    for (i, (spec, pointers)) in specs.iter().zip(pointers).enumerate() {
        validate_mla_stage(spec, pointers, if i == 0 { RANK_CAPACITY } else { rows },
            if i == 0 { None } else { Some(heads) }, k31, live)?;
    }
    let scratch_bytes = |rows: usize| (rows*2112*2).div_ceil(1024)*1024;
    if specs[0].geometry["kv_stride"].as_u64()!=Some(kv_stride as u64)
        || specs[0].geometry["kv_cache"].as_str()!=Some(cache_format.kernel_kv_cache(true))
        || specs[0].scratch.get("scratch").copied()!=Some(scratch_bytes(RANK_CAPACITY) as u64)
        || specs[0].scratch.len()!=1 || !specs[1].scratch.is_empty() || !specs[2].scratch.is_empty() {
        return Err(KimiSplitError::Invalid("MLA manifest stride/scratch"));
    }
    // Only the calling row bucket is admitted, not the shared export's maximum.
    Ok(scratch_bytes(rows))
}
#[cfg(test)]
fn validate_kda(spec: &ProgramSpec, rows: usize, decode: bool) -> Result<(KimiKdaGeometry, usize)> {
    validate_kda_with_live(spec, rows, decode, false)
}
fn validate_kda_with_live(spec: &ProgramSpec, rows: usize, decode: bool, live: bool) -> Result<(KimiKdaGeometry, usize)> {
    schema(spec, if live { KDA_LIVE } else { KDA }, b"ii", rows, live)?;
    let g = &spec.geometry;
    let heads = g["kda_heads"].as_u64().and_then(|n| usize::try_from(n).ok())
        .ok_or(KimiSplitError::Invalid("KDA manifest heads"))?;
    let geometry = KimiKdaGeometry::new(heads).map_err(|_|KimiSplitError::Invalid("KDA manifest heads"))?;
    let valid_rows = if decode { matches!(rows, 64 | 128) } else { rows == 4096 };
    let replay_ok = if decode && rows > 64 {
        g["replay_rows"].as_u64() == Some(rows as u64)
    } else {
        g["replay_rows"].is_null()
    };
    if !valid_rows
        || [("hidden",7168),("kda_head_dim",128),("conv_kernel",4)]
            .iter().any(|&(key,value)|g[key].as_u64()!=Some(value as u64))
        || g["gate_lower_bound"].as_f64()!=Some(-5.) || g["norm_eps"].as_f64()!=Some(1e-5)
        || g["output_gate"].as_str()!=Some("full_rank") || g["o_norm_dtype"].as_str()!=Some("float32")
        || g["output_kind"].as_str()!=Some("norm") || g["decode"].as_bool()!=Some(decode)
        || !g["state_dtype"].is_null() || !g["state_rounding"].is_null() || !replay_ok {
        return Err(KimiSplitError::Invalid("KDA manifest arithmetic/state"));
    }
    let base = spec.scratch.get("scratch").copied().and_then(|v|usize::try_from(v).ok())
        .ok_or(KimiSplitError::Invalid("KDA manifest scratch"))?;
    let fab = g["fab_offset"].as_u64().and_then(|v|usize::try_from(v).ok())
        .ok_or(KimiSplitError::Invalid("KDA manifest fab offset"))?;
    let align = |v: usize|v.div_ceil(1024)*1024;
    let d = geometry.width();
    let min = align(rows*geometry.input_width()*2)+align(rows*2*d*2)+align(rows*3*d*2)+2*align(rows*d*2);
    if fab < min || fab%1024!=0 || (decode && fab!=min) || (!decode && fab==min)
        || fab.checked_add(align(rows*geometry.aux_width()*2))!=Some(base) || spec.scratch.len()!=1 {
        return Err(KimiSplitError::Invalid("KDA manifest scratch layout"));
    }
    Ok((geometry, base))
}
fn checked(items: &[(Buffer,usize)], writers: &[usize]) -> Result<()> {
    let device = items[0].0.device_id;
    if device<0 || items.iter().any(|(b,n)|b.ptr.is_null() || b.bytes<*n || b.device_id!=device
        || b.flags!=0 || b.ptr as usize%16!=0 || (b.ptr as usize).checked_add(*n).is_none()) {
        return Err(KimiSplitError::Invalid("buffer extent/alignment/device"));
    }
    for &i in writers {
        let (a,na) = items[i];
        for (j,&(b,nb)) in items.iter().enumerate() {
            if i!=j && (a.ptr as usize)<b.ptr as usize+nb && (b.ptr as usize)<a.ptr as usize+na {
                return Err(KimiSplitError::Invalid("overlapping writable operands"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;
    fn spec(pointers: &[&str], rows: usize) -> ProgramSpec {
        ProgramSpec {name:"fixture".into(),pointers:pointers.iter().map(|s|s.to_string()).collect(),
            scalar_kinds:b"i".to_vec(),scratch:HashMap::new(),capacity_rows:rows as u32,
            geometry:json!({"hidden":7168,"heads":48,"q_lora_rank":1536,"kv_lora_rank":512,
                "qk_nope_dim":128,"qk_rope_dim":64,"v_head_dim":128,"page_rows":64,"norm_eps":1e-6,"max_rows":rows})}
    }
    #[test]
    fn mla_accepts_stored_h640_without_changing_logical_geometry() {
        let mut a = spec(RANK,RANK_CAPACITY);
        a.geometry.as_object_mut().unwrap().remove("heads");
        a.geometry["kv_stride"]=json!(640);
        a.geometry["kv_cache"]=json!("bf16");
        a.scratch.insert("scratch".into(),(RANK_CAPACITY*2112*2).div_ceil(1024) as u64*1024);
        let b=spec(QUERY,64); let c=spec(GATE,64);
        assert_eq!(validate_mla([&a,&b,&c],48,64,640,MlaKvLayout::Bf16).unwrap(),
            (64usize*2112*2).next_multiple_of(1024));
        let mut wide_b=spec(QUERY,128); let mut wide_c=spec(GATE,128);
        for spec in [&mut wide_b,&mut wide_c] { spec.geometry["heads"]=json!(96); }
        assert_eq!(validate_mla([&a,&wide_b,&wide_c],96,128,640,MlaKvLayout::Bf16).unwrap(),
            (128usize*2112*2).next_multiple_of(1024));
        assert!(validate_mla([&a,&b,&c],48,64,576,MlaKvLayout::Bf16).is_err());
        // Cache records are written by this stage: its format must match the target's.
        assert!(validate_mla([&a,&b,&c],48,64,640,MlaKvLayout::Fp8).is_err());
        a.geometry["kv_cache"]=json!("fp8");
        assert!(validate_mla([&a,&b,&c],48,64,640,MlaKvLayout::Fp8).is_ok());
        assert!(validate_mla([&a,&b,&c],48,64,640,MlaKvLayout::Bf16).is_err());
        a.pointers.swap(0,1);
        assert!(validate_mla([&a,&b,&c],48,64,640,MlaKvLayout::Fp8).is_err());
    }
    #[test]
    fn k31_projected_mla_requires_its_own_rank_norm_epsilon() {
        let mut a = spec(RANK,RANK_CAPACITY);
        a.geometry.as_object_mut().unwrap().remove("heads");
        a.geometry["kv_stride"]=json!(640);
        a.geometry["kv_cache"]=json!("bf16");
        a.scratch.insert("scratch".into(),(RANK_CAPACITY*2112*2).div_ceil(1024) as u64*1024);
        let mut b=spec(QUERY,64); let mut c=spec(GATE,64);
        assert!(validate_mla_variant([&a,&b,&c],48,64,640,MlaKvLayout::Bf16,true).is_err());
        for spec in [&mut a,&mut b,&mut c] { spec.geometry["norm_eps"]=json!(1e-5); }
        assert!(validate_mla_variant([&a,&b,&c],48,64,640,MlaKvLayout::Bf16,true).is_ok());
        assert!(validate_mla([&a,&b,&c],48,64,640,MlaKvLayout::Bf16).is_err());
        b.geometry["norm_eps"]=json!(1e-6);
        assert!(validate_mla_variant([&a,&b,&c],48,64,640,MlaKvLayout::Bf16,true).is_err());
    }

    #[test]
    fn whole_kda_manifest_requires_full_width_scratch() {
        let g = KimiKdaGeometry::new(96).unwrap();
        for (rows, decode) in [(64, true), (4096, false)] {
            let align = |v: usize| v.div_ceil(1024)*1024;
            let d = g.width();
            let fab = align(rows*g.input_width()*2)+align(rows*2*d*2)
                +align(rows*3*d*2)+2*align(rows*d*2)+if decode {0} else {1024};
            let scratch = fab+align(rows*g.aux_width()*2);
            let mut a = spec(KDA, rows);
            a.scalar_kinds = b"ii".to_vec();
            a.geometry = json!({"hidden":7168,"kda_heads":96,"kda_head_dim":128,"conv_kernel":4,
                "gate_lower_bound":-5.,"norm_eps":1e-5,"output_gate":"full_rank","o_norm_dtype":"float32",
                "output_kind":"norm","decode":decode,"max_rows":rows,"fab_offset":fab});
            a.scratch.insert("scratch".into(), scratch as u64);
            assert_eq!(validate_kda(&a, rows, decode).unwrap(), (g, scratch));
            a.geometry["kda_heads"] = json!(48);
            assert!(validate_kda(&a, rows, decode).is_err());
            a.geometry["kda_heads"] = json!(24);
            assert!(validate_kda(&a, rows, decode).is_err());
        }
    }

    #[test]
    fn kda_rejects_different_state_and_scratch_arithmetic() {
        let mut a=spec(KDA,64);
        a.scalar_kinds=b"ii".to_vec();
        let align=|v:usize|v.div_ceil(1024)*1024;
        let fab=align(64*24752*2)+align(64*2*6144*2)+align(64*3*6144*2)+2*align(64*6144*2);
        a.geometry=json!({"hidden":7168,"kda_heads":48,"kda_head_dim":128,"conv_kernel":4,
            "gate_lower_bound":-5.,"norm_eps":1e-5,"output_gate":"full_rank","o_norm_dtype":"float32",
            "output_kind":"norm","decode":true,"max_rows":64,"fab_offset":fab});
        a.scratch.insert("scratch".into(),(fab+align(64*176*2))as u64);
        assert!(validate_kda(&a,64,true).is_ok());
        a.geometry["state_dtype"]=json!("bfloat16");
        assert!(validate_kda(&a,64,true).is_err());
        a.geometry["state_dtype"]=serde_json::Value::Null;
        a.scratch.insert("scratch".into(),1);
        assert!(validate_kda(&a,64,true).is_err());
    }

    #[test]
    fn split_live_manifests_require_live_rows_flag_and_trailing_pointer() {
        let mut a = spec(RANK_LIVE, RANK_CAPACITY);
        a.geometry.as_object_mut().unwrap().remove("heads");
        a.geometry["kv_stride"] = json!(640);
        a.geometry["kv_cache"] = json!("fp8");
        a.geometry["live_rows"] = json!(true);
        a.scratch.insert("scratch".into(), (RANK_CAPACITY * 2112 * 2).div_ceil(1024) as u64 * 1024);
        let mut b = spec(QUERY_LIVE, 64);
        let mut c = spec(GATE_LIVE, 64);
        b.geometry["live_rows"] = json!(true);
        c.geometry["live_rows"] = json!(true);
        assert!(validate_mla_variant_with_live([&a, &b, &c], 48, 64, 640, MlaKvLayout::Fp8, false, true).is_ok());
        b.geometry["live_rows"] = json!(false);
        assert!(validate_mla_variant_with_live([&a, &b, &c], 48, 64, 640, MlaKvLayout::Fp8, false, true).is_err());
        b.geometry["live_rows"] = json!(true);
        c.pointers.pop();
        assert!(validate_mla_variant_with_live([&a, &b, &c], 48, 64, 640, MlaKvLayout::Fp8, false, true).is_err());

        let mut k = spec(KDA_LIVE, 64);
        k.scalar_kinds = b"ii".to_vec();
        let align = |v: usize| v.div_ceil(1024) * 1024;
        let fab = align(64 * 24752 * 2) + align(64 * 2 * 6144 * 2) + align(64 * 3 * 6144 * 2) + 2 * align(64 * 6144 * 2);
        k.geometry = json!({"hidden":7168,"kda_heads":48,"kda_head_dim":128,"conv_kernel":4,
            "gate_lower_bound":-5.,"norm_eps":1e-5,"output_gate":"full_rank","o_norm_dtype":"float32",
            "output_kind":"norm","decode":true,"max_rows":64,"fab_offset":fab,"live_rows":true});
        k.scratch.insert("scratch".into(), (fab + align(64 * 176 * 2)) as u64);
        assert!(validate_kda_with_live(&k, 64, true, true).is_ok());
        k.geometry["live_rows"] = json!(false);
        assert!(validate_kda_with_live(&k, 64, true, true).is_err());
        assert!(check_live_rows_ptr(std::ptr::null()).is_err());
        assert!(check_live_rows_ptr(0x1002usize as *const u32).is_err());
        assert!(check_live_rows_ptr(0x1004usize as *const u32).is_ok());
        assert!(matches!(KimiSplitError::from(check_live_rows_ptr(0x1002usize as *const u32).unwrap_err()),
            KimiSplitError::Invalid("unaligned or null live_rows_ptr")));
    }

    #[test]
    fn split_kda_live_propagates_corrupt_record_lookup_errors() {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        let align = |v: usize| v.div_ceil(1024) * 1024;
        let fab = align(64 * 24752 * 2) + align(64 * 2 * 6144 * 2) + align(64 * 3 * 6144 * 2) + 2 * align(64 * 6144 * 2);
        let scratch = (fab + align(64 * 176 * 2)) as u64;
        let entry = json!({
            "name": "kda_core_h48_m64",
            "capacity_rows": 64,
            "pointers": KDA.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
            "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {"scratch": scratch},
            "geometry": {
                "hidden": 7168, "kda_heads": 48, "kda_head_dim": 128, "conv_kernel": 4,
                "gate_lower_bound": -5.0, "norm_eps": 1e-5, "output_gate": "full_rank",
                "o_norm_dtype": "float32", "output_kind": "norm", "decode": true,
                "max_rows": 64, "fab_offset": fab,
            },
        });
        let entries = vec![entry];
        fixture.register_programs(&library, &entries).unwrap();
        let mut programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
        let loaded = KimiKdaCore::load(&programs, "kda_core_h48_m64", 64, true).unwrap();
        assert!(!loaded.has_live());
        assert_eq!(loaded.missing_live(), vec!["kda_core_h48_m64_live".to_string()]);
        programs.insert_record_abi_error_for_test("kda_core_h48_m64_live", "corrupt split live record");
        let err = match KimiKdaCore::load(&programs, "kda_core_h48_m64", 64, true) {
            Ok(_) => panic!("expected corrupt live lookup error to propagate"),
            Err(err) => err,
        };
        assert!(matches!(&err, KimiSplitError::Program(e) if e.to_string().contains("corrupt split live record")), "{err}");
    }
}
